#include "landing_types.hpp"

namespace landing {

const char *const kDetClassNames[kDetClasses] = {"Helipad", "Landable"};

const char *toString(CandidateSource s) {
    switch (s) {
        case CandidateSource::HELIPAD: return "HELIPAD";
        case CandidateSource::LANDABLE: return "LANDABLE";
        case CandidateSource::SEGMENTATION: return "SEG_AREA";
    }
    return "?";
}

const char *toString(Suitability s) {
    switch (s) {
        case Suitability::UNKNOWN: return "UNKNOWN";
        case Suitability::UNSAFE: return "UNSAFE";
        case Suitability::CAUTION: return "CAUTION";
        case Suitability::SAFE: return "SAFE";
    }
    return "?";
}

std::string reasonsToString(uint32_t r) {
    static const struct { uint32_t bit; const char *name; } kNames[] = {
        {REASON_TOO_SMALL, "too_small"},       {REASON_DYNAMIC_OBSTACLE, "moving_obstacle"},
        {REASON_OBSTACLE_NEAR, "obstacle_near"}, {REASON_HAZARD_SURFACE, "hazard_surface"},
        {REASON_ROUGH_SURFACE, "rough_surface"}, {REASON_PARTIAL_VIEW, "partial_view"},
        {REASON_LOW_CONFIDENCE, "low_conf"},     {REASON_NO_SCALE, "no_scale"},
        {REASON_UNSTABLE, "unconfirmed"}};
    std::string out;
    for (const auto &n : kNames)
        if (r & n.bit) {
            if (!out.empty()) out += '|';
            out += n.name;
        }
    return out.empty() ? "ok" : out;
}

} // namespace landing
