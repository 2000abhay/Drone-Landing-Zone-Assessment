#include "landing_zone_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace landing {

float LandingTrack::priority() const {
    float p = score_ema + 0.1f * stability();
    if (last.status == Suitability::UNSAFE) p -= 1.f;
    if (source == CandidateSource::SEGMENTATION) p -= 0.05f;   // prefer real detections on ties
    return p;
}

void LandingZoneTracker::reset() {
    tracks_.clear();
    target_id_ = 0;
    forced_id_ = 0;
    challenger_id_ = 0;
    challenger_frames_ = 0;
}

const LandingTrack *LandingZoneTracker::target() const {
    for (const auto &t : tracks_)
        if (t.id == target_id_) return &t;
    return nullptr;
}

const std::vector<LandingTrack> &LandingZoneTracker::update(const std::vector<LandingCandidate> &cands,
                                                            const cv::Size &frame_size) {
    // ---- predict
    for (auto &t : tracks_) {
        t.center += t.velocity;
        t.box.x += t.velocity.x;
        t.box.y += t.velocity.y;
        t.matched = false;
        ++t.age;
    }

    // ---- greedy association on normalised distance (best pairs first).
    // A segmentation-only area may not take over a detection track and vice
    // versa unless nothing else matches (cost penalty).
    struct Pair { float cost; int t, c; };
    std::vector<Pair> pairs;
    for (int ti = 0; ti < static_cast<int>(tracks_.size()); ++ti) {
        const auto &t = tracks_[ti];
        const float gate = cfg_.gate_min_px + cfg_.gate_size_factor * std::max(t.box.width, t.box.height);
        for (int ci = 0; ci < static_cast<int>(cands.size()); ++ci) {
            const auto &c = cands[ci];
            const cv::Point2f d = c.center - t.center;
            float cost = std::sqrt(d.dot(d)) / gate;
            if (cost > 1.f) continue;
            const bool t_seg = t.source == CandidateSource::SEGMENTATION;
            const bool c_seg = c.source == CandidateSource::SEGMENTATION;
            if (!t_seg && !c_seg && t.confirmed && c.box.area() < 0.25f * t.box.area() && t.box.contains(c.center)) {
                cost += 0.5f;   // part of a large pad: weak association (see below)
            } else if (t_seg != c_seg) {
                // A flat area may only stand in for a detected zone when it
                // lies on it (detector drop-out over the pad), and a
                // detection may take over a flat-area track the same way.
                const cv::Rect2f &zone = t_seg ? c.box : t.box;
                const cv::Point2f &p = t_seg ? t.center : c.center;
                const float gx = 0.1f * zone.width, gy = 0.1f * zone.height;
                if (!cv::Rect2f(zone.x - gx, zone.y - gy, zone.width + 2 * gx, zone.height + 2 * gy).contains(p))
                    continue;
                cost += 0.5f;
            }
            // size consistency (scale changes slowly between frames)
            const float sa = std::max(1.f, std::max(t.box.width, t.box.height));
            const float sb = std::max(1.f, std::max(c.box.width, c.box.height));
            cost += 0.3f * std::abs(std::log(sb / sa));
            pairs.push_back({cost, ti, ci});
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b) { return a.cost < b.cost; });
    std::vector<char> t_used(tracks_.size(), 0), c_used(cands.size(), 0);

    for (const auto &p : pairs) {
        if (t_used[p.t] || c_used[p.c]) continue;
        t_used[p.t] = c_used[p.c] = 1;
        auto &t = tracks_[p.t];
        const auto &c = cands[p.c];
        const cv::Point2f predicted = t.center;
        // A flat-area measurement on a detected zone only keeps it alive: its
        // peak is not the pad centre (e.g. pad larger than the view), so it
        // must not move the track.
        // Likewise a much smaller detection inside a confirmed pad is a part of
        // it (e.g. one arm of the marking once the pad overfills the view).
        const bool part_of_zone = t.confirmed && c.source != CandidateSource::SEGMENTATION &&
                                  t.source != CandidateSource::SEGMENTATION &&
                                  c.box.area() < 0.25f * t.box.area() && t.box.contains(c.center);
        const bool weak = part_of_zone ||
                          (c.source == CandidateSource::SEGMENTATION && t.source != CandidateSource::SEGMENTATION);
        const float a = weak ? 0.f : cfg_.pos_alpha;
        const cv::Point2f new_center = predicted + a * (c.center - predicted);
        // velocity from the corrected position change (innovation-driven)
        // A box clipped by the frame border (zone larger than / leaving the
        // view) has a biased centre: do not learn motion from it.
        if (c.touches_edge) t.velocity *= 0.5f;
        else t.velocity = t.velocity + (weak ? 0.f : cfg_.vel_alpha) * (c.center - predicted);
        t.center = new_center;
        const float sa = weak ? 0.f : a;   // keep the detected size
        const float w = t.box.width + sa * (c.box.width - t.box.width);
        const float h = t.box.height + sa * (c.box.height - t.box.height);
        t.box = cv::Rect2f(new_center.x - 0.5f * w, new_center.y - 0.5f * h, w, h);
        if (!weak) {
            t.score_ema += cfg_.score_alpha * (c.score - t.score_ema);
            t.det_score_ema += cfg_.score_alpha * (c.det_score - t.det_score_ema);
        }
        if (weak) {
            // keeps the detection's class and assessment; still a miss for
            // the detector, so the track expires if the pad is never re-seen
            ++t.misses;
            continue;
        }
        if (c.source == CandidateSource::HELIPAD) ++t.helipad_votes;
        else if (c.source == CandidateSource::LANDABLE) ++t.landable_votes;
        else ++t.seg_votes;
        // majority class, helipad wins ties (it is the more specific label)
        if (t.helipad_votes > 0 && t.helipad_votes >= t.landable_votes && t.helipad_votes * 2 >= t.seg_votes)
            t.source = CandidateSource::HELIPAD;
        else if (t.landable_votes > 0 && t.landable_votes * 2 >= t.seg_votes)
            t.source = CandidateSource::LANDABLE;
        else
            t.source = CandidateSource::SEGMENTATION;
        t.last = c;
        t.unsafe_streak = c.status == Suitability::UNSAFE ? t.unsafe_streak + 1 : 0;
        ++t.hits;
        t.misses = 0;
        t.matched = true;
        if (t.hits >= cfg_.confirm_hits) t.confirmed = true;
    }

    // ---- unmatched tracks coast; drop stale or out-of-frame ones
    const cv::Rect2f frame_rect(0.f, 0.f, static_cast<float>(frame_size.width), static_cast<float>(frame_size.height));
    for (size_t i = 0; i < tracks_.size(); ++i) {
        auto &t = tracks_[i];
        if (t_used[i]) continue;
        ++t.misses;
        t.velocity *= 0.8f;   // coast with decaying velocity
    }
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [&](const LandingTrack &t) {
        int allowed = t.confirmed
            ? std::min(cfg_.max_misses_cap, cfg_.max_misses + t.hits / std::max(1, cfg_.long_track_hits_per_miss))
            : 1;
        // the locked target coasts longer (detector drop-outs during final descent)
        if (t.id == target_id_ && t.hits >= cfg_.target_min_hits_for_hold) allowed = std::max(allowed, cfg_.target_max_misses);
        return t.misses > allowed || (t.box & frame_rect).area() < 0.05f * t.box.area();
    }), tracks_.end());

    // ---- new tentative tracks
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (c_used[ci]) continue;
        const auto &c = cands[ci];
        LandingTrack t;
        t.id = next_id_++;
        t.source = c.source;
        t.box = c.box;
        t.center = c.center;
        t.velocity = cv::Point2f(0.f, 0.f);
        t.hits = 1;
        t.age = 1;
        t.matched = true;
        t.score_ema = c.score;
        t.det_score_ema = c.det_score;
        t.helipad_votes = c.source == CandidateSource::HELIPAD;
        t.landable_votes = c.source == CandidateSource::LANDABLE;
        t.seg_votes = c.source == CandidateSource::SEGMENTATION;
        t.unsafe_streak = c.status == Suitability::UNSAFE;
        t.confirmed = cfg_.confirm_hits <= 1;
        t.last = c;
        tracks_.push_back(t);
    }
    return tracks_;
}

const LandingTrack *LandingZoneTracker::selectTarget() {
    // operator override
    if (forced_id_ > 0) {
        for (const auto &t : tracks_)
            if (t.id == forced_id_) { target_id_ = forced_id_; return &t; }
        forced_id_ = 0;   // the forced track is gone: back to automatic
    }

    const LandingTrack *best = nullptr;
    for (const auto &t : tracks_) {
        if (!t.confirmed || t.last.status == Suitability::UNSAFE) continue;
        if (!best || t.priority() > best->priority()) best = &t;
    }

    const LandingTrack *current = target();
    if (current && current->unsafe_streak >= cfg_.unsafe_frames_to_drop) current = nullptr;   // release
    if (!current) {
        target_id_ = best ? best->id : 0;
        challenger_id_ = 0;
        challenger_frames_ = 0;
        return best;
    }
    // hysteresis: switch only for a clearly better, persistent challenger
    if (best && best->id != current->id && best->priority() > current->priority() + cfg_.switch_margin) {
        if (challenger_id_ == best->id) ++challenger_frames_;
        else { challenger_id_ = best->id; challenger_frames_ = 1; }
        if (challenger_frames_ >= cfg_.switch_frames) {
            target_id_ = best->id;
            challenger_id_ = 0;
            challenger_frames_ = 0;
            return best;
        }
    } else {
        challenger_id_ = 0;
        challenger_frames_ = 0;
    }
    return current;
}

} // namespace landing
