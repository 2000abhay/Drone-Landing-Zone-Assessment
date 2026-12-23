#pragma once
// Landing-zone fusion: combines detector boxes (Helipad / Landable) with the
// 12-class scene segmentation mask into one list of landing candidates.
//
//  * every detection becomes a candidate; its interior and a buffer ring
//    around it are measured on the mask (safe / marginal / hazard / moving),
//  * the mask alone yields extra candidates: centres of the largest
//    obstacle-free flat areas (distance transform = clear radius),
//  * a segmentation area that lies on a detection is merged into it
//    (detection keeps its class, gains "seg_support" and the clear radius),
//  * overlapping Helipad/Landable boxes are merged (Helipad wins).
#include "landing_types.hpp"

#include <opencv2/core.hpp>

#include <array>
#include <vector>

namespace landing {

// What each segmentation class (AeroScapes ids, see scene_seg.hpp) means for
// landing. Index = class id.
// ROUGH (vegetation) is neither flat nor an obstacle: segmentation-only
// candidates are never placed on it, but it does not block a detected pad.
enum class SurfaceClass : uint8_t { SAFE, MARGINAL, ROUGH, HAZARD, DYNAMIC, INVALID };

struct FusionConfig {
    // Mask analysis runs on a downscaled copy (nearest) of this width.
    int analysis_width = 320;
    // class id -> surface meaning
    std::array<SurfaceClass, 12> classes = {
        SurfaceClass::MARGINAL,  // 0 background (bare ground, grass, roofs ...)
        SurfaceClass::DYNAMIC,   // 1 person
        SurfaceClass::DYNAMIC,   // 2 bike
        SurfaceClass::DYNAMIC,   // 3 car
        SurfaceClass::DYNAMIC,   // 4 drone
        SurfaceClass::DYNAMIC,   // 5 boat
        SurfaceClass::DYNAMIC,   // 6 animal
        SurfaceClass::HAZARD,    // 7 obstacle
        SurfaceClass::HAZARD,    // 8 construction
        SurfaceClass::ROUGH,     // 9 vegetation
        SurfaceClass::SAFE,      // 10 road / paved
        SurfaceClass::INVALID};  // 11 sky
    // A flat area must be at least this clear (metres) to become a
    // segmentation candidate; used in pixels (min_clear_px) without altitude.
    double min_clear_radius_m = 3.0;
    double min_clear_radius_px = 40.0;   // full-frame px, fallback without altitude
    int max_seg_candidates = 3;
    // Buffer ring = box grown by this factor (width and height).
    double ring_scale = 1.6;
    float min_detection_score = 0.25f;
    float merge_iou = 0.4f;               // Helipad/Landable box merge
    // Join Helipad boxes that touch (gap <= frac x the smaller box side): the
    // detector can box each arm of a cross-shaped marking on its own. Off by
    // default (--merge-pad-parts).
    bool merge_pad_parts = false;
    float pad_part_gap_frac = 0.15f;
    // Appearance check on pixels the segmenter calls flat MARGINAL
    // (background): the segmenter labels dark tree canopy / deep shadow as
    // background, so such pixels are downgraded to ROUGH:
    //   deep shadow: max(B,G,R) < shadow_value_max  (surface not observable)
    //   vegetation colour: excess green (2G-R-B)/(R+G+B) > veg_exg_min
    bool appearance_check = true;
    int shadow_value_max = 50;
    float veg_exg_min = 0.08f;
};

struct FusionResult {
    std::vector<LandingCandidate> candidates;
    // Analysis-resolution maps for visualisation/debug.
    cv::Mat flat_mask;      // CV_8U 255 = flat (safe | marginal)
    cv::Mat hazard_mask;    // CV_8U 255 = hazard | dynamic | invalid
    cv::Mat dynamic_mask;   // CV_8U 255 = moving-object classes
    cv::Mat clearance_px;   // CV_32F clear radius in FULL-FRAME pixels
    double analysis_scale = 1.0;  // analysis px = full px * scale
};

class LandingZoneFusion {
public:
    explicit LandingZoneFusion(const FusionConfig &cfg = {}) : cfg_(cfg) {}
    const FusionConfig &config() const { return cfg_; }

    // labels: CV_8U class ids (frame size). gsd_m: metres per full-frame pixel
    // at the image centre, <= 0 if unknown.
    // bgr (optional, frame size): enables the appearance check.
    FusionResult fuse(const cv::Mat &labels, const std::vector<Detection> &detections,
                      double gsd_m, const cv::Mat &bgr = cv::Mat()) const;

private:
    FusionConfig cfg_;
};

} // namespace landing
