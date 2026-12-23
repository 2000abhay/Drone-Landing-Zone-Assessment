#include "landing_zone_assessment.hpp"

#include <algorithm>

namespace landing {

void LandingZoneAssessor::assess(std::vector<LandingCandidate> &candidates, double gsd_m) const {
    for (auto &c : candidates) assess(c, gsd_m);
}

void LandingZoneAssessor::assess(LandingCandidate &c, double gsd_m) const {
    uint32_t reasons = REASON_NONE;
    bool veto = false;
    const bool detected = c.source != CandidateSource::SEGMENTATION;

    // ---- size: clear radius against the vehicle footprint
    double size_ratio;   // clear / required
    if (gsd_m > 0.0) {
        c.clear_radius_m = static_cast<float>(c.clear_radius_px * gsd_m);
        size_ratio = c.clear_radius_m / cfg_.requiredClearM();
    } else {
        c.clear_radius_m = 0.f;
        size_ratio = c.clear_radius_px / cfg_.required_clear_px;
        reasons |= REASON_NO_SCALE;
    }
    if (size_ratio < 1.0) {
        reasons |= REASON_TOO_SMALL;
        if (size_ratio < 0.6) veto = true;
    }
    const float s_size = static_cast<float>(std::clamp((size_ratio - 0.6) / (2.0 - 0.6), 0.0, 1.0));

    // ---- moving objects on / near the zone: always a veto
    if (c.inner.dynamic > cfg_.dynamic_inner_veto || c.ring.dynamic > cfg_.dynamic_ring_veto) {
        reasons |= REASON_DYNAMIC_OBSTACLE;
        veto = true;
    }

    // ---- surface inside the zone. Helipad markings are often segmented as
    // "construction"/"obstacle", so a confident pad detection relaxes the
    // static-hazard check (moving objects are still vetoed above).
    const float static_hazard_in = c.inner.hazard - c.inner.dynamic;
    const float hazard_limit = c.source == CandidateSource::HELIPAD ? 0.85f : cfg_.hazard_inner_veto;
    if (static_hazard_in > hazard_limit) {
        reasons |= REASON_HAZARD_SURFACE;
        veto = true;
    }
    if (c.inner.rough > cfg_.rough_caution && c.source != CandidateSource::HELIPAD)
        reasons |= REASON_ROUGH_SURFACE;
    const float surface = c.source == CandidateSource::HELIPAD
        ? 1.f - 0.5f * std::max(0.f, static_hazard_in - 0.3f)
        : std::clamp(c.inner.safe + 0.8f * c.inner.marginal + 0.3f * c.inner.rough - 1.5f * static_hazard_in, 0.f, 1.f);

    // ---- buffer ring: obstacles around the zone (approach / rotor wash)
    const float ring_static = c.ring.hazard - c.ring.dynamic;
    if (ring_static > cfg_.hazard_ring_caution) reasons |= REASON_OBSTACLE_NEAR;
    const float s_clear = std::clamp(1.f - ring_static / 0.5f - c.ring.invalid, 0.f, 1.f);

    // ---- view / confidence
    if (c.touches_edge) reasons |= REASON_PARTIAL_VIEW;
    float s_conf;
    if (detected) {
        s_conf = std::clamp((c.det_score - 0.2f) / 0.6f, 0.f, 1.f);
        if (c.seg_support) s_conf = std::min(1.f, s_conf + 0.15f);
        if (c.det_score < cfg_.low_conf && !c.seg_support) reasons |= REASON_LOW_CONFIDENCE;
    } else {
        // segmentation-only area: confidence grows with how clean the area is
        s_conf = 0.5f * std::clamp(c.inner.safe + c.inner.marginal, 0.f, 1.f);
    }

    float score = cfg_.w_size * s_size + cfg_.w_surface * surface + cfg_.w_clearance * s_clear +
                  cfg_.w_confidence * s_conf;
    if (c.source == CandidateSource::HELIPAD) score += cfg_.helipad_bonus;
    if (c.touches_edge) score *= 0.85f;
    if (veto) score *= 0.3f;
    c.score = std::clamp(score, 0.f, 1.f);
    c.reasons = reasons;

    const uint32_t soft = REASON_TOO_SMALL | REASON_OBSTACLE_NEAR | REASON_ROUGH_SURFACE |
                          REASON_PARTIAL_VIEW | REASON_LOW_CONFIDENCE | REASON_NO_SCALE;
    if (veto) c.status = Suitability::UNSAFE;
    else if (c.score >= cfg_.safe_score && !(reasons & soft)) c.status = Suitability::SAFE;
    else c.status = Suitability::CAUTION;
}

} // namespace landing
