#pragma once
// Landing telemetry: displacement of the selected landing zone from the
// camera nadir (image centre) and the landing status state machine.
//
// Frames (downward camera, image top = vehicle nose):
//   pixel   dx_px (+right), dy_px (+down) from the image centre
//   angle   angle_x/y_rad as in MAVLink LANDING_TARGET (atan(d/f))
//   body    forward_m (+nose), right_m (+right wing), down_m = altitude (FRD)
//   NED     north_m / east_m (needs yaw)
// Metric values assume flat ground, a nadir camera and a valid altitude.
#include "landing_types.hpp"
#include "landing_zone_tracker.hpp"

#include <cstdint>
#include <string>

namespace landing {

enum class LandingState : int32_t {
    SEARCHING = 0,    // no candidate
    CANDIDATE = 1,    // candidates seen, none confirmed/selectable
    LOCKED = 2,       // target just acquired
    ALIGNING = 3,     // target locked, moving over it
    DESCENDING = 4,   // aligned and safe: descend
    FINAL = 5,        // aligned below final_alt_m: hand over to rangefinder / land
    HOLD = 6,         // target lost (coasting) or guidance paused: hover
    ABORT = 7         // target became unsafe / operator abort: climb / go around
};
const char *toString(LandingState s);

struct TelemetryConfig {
    CameraModel camera;
    double align_tol_m = 1.0;           // horizontal error to allow descent ...
    double align_tol_alt_frac = 0.04;   // ... grows with altitude: tol = max(m, frac * alt)
    double align_tol_px = 40.0;         // used when altitude is unknown
    double final_alt_m = 15.0;          // below this the vision phase ends ...
    double final_fill = 0.85;           // ... or when the target fills this much of the frame height
    int abort_unsafe_frames = 3;        // target UNSAFE this many frames in a row -> ABORT
    int lock_frames = 5;                // LOCKED shown this many frames
    int hold_after_misses = 2;          // target coasting this long -> HOLD
    int lost_frames_to_search = 30;     // HOLD this long without target -> SEARCHING
    // Advisory velocity (P controller, clamped); NOT sent as setpoints.
    double kp_xy = 0.5, max_xy_mps = 3.0, descent_mps = 1.5;
};

struct LandingTelemetry {
    uint32_t frame = 0;
    double time_s = 0.0;
    LandingState state = LandingState::SEARCHING;
    bool target_valid = false;
    int target_id = 0;
    CandidateSource target_source = CandidateSource::SEGMENTATION;
    Suitability target_status = Suitability::UNKNOWN;
    uint32_t target_reasons = 0;
    float target_score = 0.f;
    bool target_coasting = false;
    int n_candidates = 0, n_tracks = 0, n_confirmed = 0;

    // displacement (valid when target_valid)
    double dx_px = 0.0, dy_px = 0.0;
    double angle_x_rad = 0.0, angle_y_rad = 0.0;
    double size_x_rad = 0.0, size_y_rad = 0.0;
    bool metric_valid = false;               // altitude known
    double forward_m = 0.0, right_m = 0.0;   // body frame
    double horizontal_m = 0.0;               // |(forward, right)|
    double los_m = 0.0;                      // line-of-sight distance
    double bearing_deg = 0.0;                // body bearing, 0 = nose, +CW
    bool ned_valid = false;                  // yaw known
    double north_m = 0.0, east_m = 0.0;
    double clear_radius_m = 0.0;
    bool aligned = false;
    double align_tol_m = 0.0;

    // vehicle state used
    bool altitude_valid = false;
    double altitude_m = 0.0;
    bool yaw_valid = false;
    double yaw_deg = 0.0;

    // advisory velocity, body frame (m/s): +forward, +right, +down
    double vx_mps = 0.0, vy_mps = 0.0, vz_mps = 0.0;

    // timing
    double seg_ms = 0.0, det_ms = 0.0, post_ms = 0.0, fps = 0.0;

    std::string statusLine() const;   // one-line human readable summary
};

class LandingTelemetryGenerator {
public:
    explicit LandingTelemetryGenerator(const TelemetryConfig &cfg = {}) : cfg_(cfg) {}
    const TelemetryConfig &config() const { return cfg_; }
    void setCamera(const CameraModel &cam) { cfg_.camera = cam; }

    // target may be nullptr. `paused`/`abort` come from operator commands.
    LandingTelemetry update(uint32_t frame, double time_s, const LandingTrack *target,
                            const LandingZoneTracker &tracker, int n_candidates,
                            const VehicleState &vehicle, bool paused, bool abort);

    // True once per state change (for STATUSTEXT), with the transition text.
    bool popStateChange(std::string &text);
    void reset();

private:
    TelemetryConfig cfg_;
    LandingState state_ = LandingState::SEARCHING;
    int locked_target_ = 0;
    int lock_count_ = 0;
    int frames_without_target_ = 0;
    bool aligned_ = false;
    bool changed_ = false;
    std::string change_text_;
};

} // namespace landing
