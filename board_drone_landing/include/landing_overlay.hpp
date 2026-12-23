#pragma once
// Annotated output frame: segmentation tint, detections, tracked landing
// zones (ID, class, score, verdict), the locked target with its displacement
// vector from the camera nadir, a HUD with the landing state / telemetry and
// a surface-map inset.
#include "landing_telemetry.hpp"
#include "landing_zone_fusion.hpp"
#include "landing_zone_tracker.hpp"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace landing {

struct OverlayInfo {
    std::string link_text;       // e.g. "MAVLink UDP -> 192.168.1.76:14550 | tx 123"
    std::string source_text;     // e.g. input file name
    bool show_detections = true;
    bool show_inset = true;
};

cv::Mat renderLandingOverlay(const cv::Mat &frame_bgr, const cv::Mat &labels,
                             const std::vector<Detection> &detections, const FusionResult &fusion,
                             const std::vector<LandingTrack> &tracks, const LandingTelemetry &telemetry,
                             const CameraModel &camera, const OverlayInfo &info);

cv::Scalar stateColor(LandingState s);
cv::Scalar suitabilityColor(Suitability s);

} // namespace landing
