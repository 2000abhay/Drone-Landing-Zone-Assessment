#include "landing_telemetry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace landing {

const char *toString(LandingState s) {
    switch (s) {
        case LandingState::SEARCHING: return "SEARCHING";
        case LandingState::CANDIDATE: return "CANDIDATE";
        case LandingState::LOCKED: return "LOCKED";
        case LandingState::ALIGNING: return "ALIGNING";
        case LandingState::DESCENDING: return "DESCENDING";
        case LandingState::FINAL: return "FINAL";
        case LandingState::HOLD: return "HOLD";
        case LandingState::ABORT: return "ABORT";
    }
    return "?";
}

std::string LandingTelemetry::statusLine() const {
    char buf[256];
    if (!target_valid) {
        std::snprintf(buf, sizeof(buf), "%s | no target | cand %d tracks %d", toString(state), n_candidates, n_tracks);
    } else if (metric_valid) {
        std::snprintf(buf, sizeof(buf), "%s | #%d %s %s %.2f | fwd %+.2f m right %+.2f m (%.2f m) alt %.1f",
                      toString(state), target_id, toString(target_source), toString(target_status),
                      target_score, forward_m, right_m, horizontal_m, altitude_m);
    } else {
        std::snprintf(buf, sizeof(buf), "%s | #%d %s %s %.2f | dx %+.0f px dy %+.0f px",
                      toString(state), target_id, toString(target_source), toString(target_status),
                      target_score, dx_px, dy_px);
    }
    return buf;
}

void LandingTelemetryGenerator::reset() {
    state_ = LandingState::SEARCHING;
    locked_target_ = 0;
    lock_count_ = 0;
    frames_without_target_ = 0;
    aligned_ = false;
}

bool LandingTelemetryGenerator::popStateChange(std::string &text) {
    if (!changed_) return false;
    changed_ = false;
    text = change_text_;
    return true;
}

LandingTelemetry LandingTelemetryGenerator::update(uint32_t frame, double time_s, const LandingTrack *target,
                                                   const LandingZoneTracker &tracker, int n_candidates,
                                                   const VehicleState &vehicle, bool paused, bool abort) {
    const CameraModel &cam = cfg_.camera;
    LandingTelemetry t;
    t.frame = frame;
    t.time_s = time_s;
    t.n_candidates = n_candidates;
    t.n_tracks = static_cast<int>(tracker.tracks().size());
    for (const auto &tr : tracker.tracks()) t.n_confirmed += tr.confirmed ? 1 : 0;
    t.altitude_valid = vehicle.altitude_valid && vehicle.altitude_m > 0.0;
    t.altitude_m = vehicle.altitude_m;
    t.yaw_valid = vehicle.yaw_valid;
    t.yaw_deg = vehicle.yaw_deg;
    const double gsd = t.altitude_valid ? cam.gsd(vehicle.altitude_m) : 0.0;

    // ---- displacement of the target from the camera nadir
    if (target) {
        t.target_valid = true;
        t.target_id = target->id;
        t.target_source = target->source;
        t.target_status = target->last.status;
        t.target_reasons = target->last.reasons;
        t.target_score = target->score_ema;
        t.target_coasting = !target->matched;
        t.dx_px = target->center.x - cam.cx();
        t.dy_px = target->center.y - cam.cy();
        t.angle_x_rad = std::atan(t.dx_px / cam.fx());
        t.angle_y_rad = std::atan(t.dy_px / cam.fy());
        t.size_x_rad = 2.0 * std::atan(0.5 * target->box.width / cam.fx());
        t.size_y_rad = 2.0 * std::atan(0.5 * target->box.height / cam.fy());
        if (gsd > 0.0) {
            t.metric_valid = true;
            // ray through the pixel hits flat ground at depth = altitude
            t.right_m = t.dx_px * gsd;
            t.forward_m = -t.dy_px * gsd;
            t.horizontal_m = std::hypot(t.forward_m, t.right_m);
            t.los_m = std::hypot(t.horizontal_m, vehicle.altitude_m);
            t.bearing_deg = std::atan2(t.right_m, t.forward_m) * 180.0 / M_PI;
            t.clear_radius_m = target->last.clear_radius_px * gsd;
            if (vehicle.yaw_valid) {
                const double y = vehicle.yaw_deg * M_PI / 180.0;
                t.ned_valid = true;
                t.north_m = t.forward_m * std::cos(y) - t.right_m * std::sin(y);
                t.east_m = t.forward_m * std::sin(y) + t.right_m * std::cos(y);
            }
        }
        // alignment with hysteresis (enter at tol, leave at 1.5 tol)
        double err, tol;
        if (t.metric_valid) {
            tol = std::max(cfg_.align_tol_m, cfg_.align_tol_alt_frac * vehicle.altitude_m);
            err = t.horizontal_m;
            t.align_tol_m = tol;
        } else {
            tol = cfg_.align_tol_px;
            err = std::hypot(t.dx_px, t.dy_px);
        }
        aligned_ = aligned_ ? err <= 1.5 * tol : err <= tol;
        t.aligned = aligned_;
    } else {
        aligned_ = false;
    }

    // ---- state machine
    LandingState next;
    if (abort) {
        next = LandingState::ABORT;
    } else if (paused) {
        next = LandingState::HOLD;
    } else if (!target) {
        ++frames_without_target_;
        locked_target_ = 0;
        const bool was_engaged = state_ == LandingState::LOCKED || state_ == LandingState::ALIGNING ||
                                 state_ == LandingState::DESCENDING || state_ == LandingState::FINAL ||
                                 state_ == LandingState::HOLD || state_ == LandingState::ABORT;
        if (was_engaged && frames_without_target_ <= cfg_.lost_frames_to_search)
            next = state_ == LandingState::ABORT ? LandingState::ABORT : LandingState::HOLD;
        else
            next = n_candidates > 0 || t.n_tracks > 0 ? LandingState::CANDIDATE : LandingState::SEARCHING;
    } else {
        frames_without_target_ = 0;
        if (target->id != locked_target_) { locked_target_ = target->id; lock_count_ = 0; }
        ++lock_count_;
        const bool fills_view = target->box.height >= cfg_.final_fill * cam.height ||
                                target->box.width >= cfg_.final_fill * cam.width;
        if (target->last.status == Suitability::UNSAFE && target->unsafe_streak >= cfg_.abort_unsafe_frames) {
            next = LandingState::ABORT;
        } else if (target->misses > cfg_.hold_after_misses &&
                   !(state_ == LandingState::FINAL && fills_view)) {
            next = LandingState::HOLD;
        } else if (lock_count_ <= cfg_.lock_frames) {
            next = LandingState::LOCKED;
        } else if (!aligned_) {
            next = LandingState::ALIGNING;
        } else if ((t.altitude_valid && vehicle.altitude_m <= cfg_.final_alt_m) || fills_view) {
            next = LandingState::FINAL;
        } else {
            // only descend onto a zone that is not UNSAFE; CAUTION zones are
            // descended on slowly (see vz below)
            next = LandingState::DESCENDING;
        }
    }
    if (next != state_) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "LZ %s->%s tgt %d", toString(state_), toString(next), t.target_id);
        change_text_ = buf;
        changed_ = true;
        state_ = next;
    }
    t.state = state_;

    // ---- advisory velocity (body frame)
    if (t.target_valid && t.metric_valid &&
        (state_ == LandingState::ALIGNING || state_ == LandingState::DESCENDING ||
         state_ == LandingState::LOCKED || state_ == LandingState::FINAL)) {
        double vx = cfg_.kp_xy * t.forward_m, vy = cfg_.kp_xy * t.right_m;
        const double n = std::hypot(vx, vy);
        if (n > cfg_.max_xy_mps) { vx *= cfg_.max_xy_mps / n; vy *= cfg_.max_xy_mps / n; }
        t.vx_mps = vx;
        t.vy_mps = vy;
        if (state_ == LandingState::DESCENDING || state_ == LandingState::FINAL)
            t.vz_mps = t.target_status == Suitability::SAFE ? cfg_.descent_mps : 0.5 * cfg_.descent_mps;
    } else if (state_ == LandingState::ABORT) {
        t.vz_mps = -1.0;   // climb
    }
    return t;
}

} // namespace landing
