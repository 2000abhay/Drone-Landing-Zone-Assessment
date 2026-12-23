#pragma once
// Landing-zone tracker: keeps a stable ID for each candidate across frames,
// smooths its position/size/score, and selects (and holds) the landing target.
//
//  * constant-velocity prediction in image space (the drone moves, so the
//    zones drift through the frame), greedy nearest-neighbour association with
//    a gate that scales with the zone size (zones grow during descent),
//  * TENTATIVE -> CONFIRMED after `confirm_hits`; tracks coast on prediction
//    for up to `max_misses` frames (detector drop-outs),
//  * target selection with hysteresis: the locked target is only replaced
//    when another confirmed zone is clearly better for several frames, or
//    when the target becomes UNSAFE or is lost.
#include "landing_types.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace landing {

struct TrackerConfig {
    int confirm_hits = 3;
    int max_misses = 8;              // coast this many frames, then delete ...
    int long_track_hits_per_miss = 4;  // ... plus 1 frame per this many hits
    int max_misses_cap = 40;           //     (a pad tracked for a long time survives
                                       //      detector drop-outs at low altitude)
    float gate_min_px = 60.f;        // association gate (full-frame px)
    float gate_size_factor = 0.8f;   // + factor * max(w, h) of the track box
    float pos_alpha = 0.6f;          // EMA weight of the new measurement
    float vel_alpha = 0.4f;
    float score_alpha = 0.3f;
    float switch_margin = 0.15f;     // challenger must beat the target by this
    int switch_frames = 8;           // ... for this many consecutive frames
    int unsafe_frames_to_drop = 5;   // target UNSAFE this long -> released
    int target_max_misses = 100;     // locked target with >= target_min_hits_for_hold
    int target_min_hits_for_hold = 30;   // hits coasts up to this many frames
};

struct LandingTrack {
    int id = 0;
    CandidateSource source = CandidateSource::SEGMENTATION;
    cv::Rect2f box;            // smoothed
    cv::Point2f center;        // smoothed
    cv::Point2f velocity;      // px / frame
    int hits = 0, misses = 0, age = 0;
    bool confirmed = false;
    bool matched = false;      // updated by a measurement this frame
    float score_ema = 0.f;     // smoothed suitability
    float det_score_ema = 0.f;
    int helipad_votes = 0, landable_votes = 0, seg_votes = 0;
    int unsafe_streak = 0;
    LandingCandidate last;     // most recent measurement (assessment, stats)

    float stability() const { return age > 0 ? static_cast<float>(hits) / static_cast<float>(age) : 0.f; }
    // Ranking used for target selection.
    float priority() const;
};

class LandingZoneTracker {
public:
    explicit LandingZoneTracker(const TrackerConfig &cfg = {}) : cfg_(cfg) {}
    const TrackerConfig &config() const { return cfg_; }

    // Associate this frame's (assessed) candidates; returns all live tracks.
    const std::vector<LandingTrack> &update(const std::vector<LandingCandidate> &candidates,
                                            const cv::Size &frame_size);
    // Re-evaluate the landing target (hysteresis). Returns nullptr if none.
    const LandingTrack *selectTarget();

    const std::vector<LandingTrack> &tracks() const { return tracks_; }
    const LandingTrack *target() const;
    int targetId() const { return target_id_; }

    // Operator override (MAVLink SELECT_TARGET): 0 = automatic.
    void forceTarget(int track_id) { forced_id_ = track_id; }
    void reset();

private:
    TrackerConfig cfg_;
    std::vector<LandingTrack> tracks_;
    int next_id_ = 1;
    int target_id_ = 0;
    int forced_id_ = 0;
    int challenger_id_ = 0;
    int challenger_frames_ = 0;
};

} // namespace landing
