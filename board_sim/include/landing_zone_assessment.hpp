#pragma once
// Landing suitability: turns each fused candidate into a 0..1 score plus a
// SAFE / CAUTION / UNSAFE verdict with the reasons that drove it.
//
// Hard vetoes (UNSAFE): moving objects (people, vehicles, animals) on or near
// the zone, hazardous surface inside the zone, clear radius far below the
// vehicle footprint.  Soft issues (CAUTION): obstacles in the buffer ring,
// rough surface, partial view at the image border, weak detection, no scale.
#include "landing_types.hpp"

#include <vector>

namespace landing {

struct AssessmentConfig {
    // Required obstacle-free radius = vehicle radius + safety margin.
    double vehicle_radius_m = 0.8;
    double safety_margin_m = 1.7;
    // Fallback (no altitude): required clear radius in pixels.
    double required_clear_px = 60.0;

    float dynamic_inner_veto = 0.01f;   // fraction of moving-object pixels in the zone
    float dynamic_ring_veto = 0.03f;    // ... in the buffer ring
    float hazard_inner_veto = 0.35f;    // static hazards inside the zone (seg/landable)
    float hazard_ring_caution = 0.25f;
    float rough_caution = 0.6f;
    float low_conf = 0.40f;             // detection score below which support is needed

    float safe_score = 0.60f;           // SAFE needs score >= this and no soft issue

    // Score weights (sum to 1). A helipad gets `helipad_bonus` on top.
    float w_size = 0.25f, w_surface = 0.25f, w_clearance = 0.20f, w_confidence = 0.30f;
    float helipad_bonus = 0.10f;

    double requiredClearM() const { return vehicle_radius_m + safety_margin_m; }
};

class LandingZoneAssessor {
public:
    explicit LandingZoneAssessor(const AssessmentConfig &cfg = {}) : cfg_(cfg) {}
    const AssessmentConfig &config() const { return cfg_; }

    // Fills score / status / reasons / clear_radius_m of every candidate.
    // gsd_m: metres per pixel (<= 0 if altitude unknown).
    void assess(std::vector<LandingCandidate> &candidates, double gsd_m) const;
    void assess(LandingCandidate &c, double gsd_m) const;

private:
    AssessmentConfig cfg_;
};

} // namespace landing
