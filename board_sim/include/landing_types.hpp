#pragma once
// Shared types for the landing-zone pipeline:
//   detector + segmentation -> fusion -> assessment -> tracker -> telemetry
#include <opencv2/core.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace landing {

// ---------------------------------------------------------------- camera
// Nadir (downward-looking) pinhole camera, square pixels, principal point at
// the image centre. Used to turn pixel offsets into angles and metres.
struct CameraModel {
    int width = 1280;
    int height = 720;
    double hfov_deg = 70.0;

    double fx() const { return 0.5 * width / std::tan(0.5 * hfov_deg * M_PI / 180.0); }
    double fy() const { return fx(); }
    double cx() const { return 0.5 * width; }
    double cy() const { return 0.5 * height; }
    double vfovDeg() const { return 2.0 * std::atan(0.5 * height / fy()) * 180.0 / M_PI; }
    // Ground sample distance (metres per pixel) at the image centre for a
    // flat ground plane `altitude_m` below the camera. <= 0 when unknown.
    double gsd(double altitude_m) const { return altitude_m > 0.0 ? altitude_m / fx() : 0.0; }
};

// Vehicle state that the pipeline needs for metric output. Comes from
// MAVLink (autopilot), a simulation truth file, or a fixed --alt.
struct VehicleState {
    bool altitude_valid = false;
    double altitude_m = 0.0;      // above ground
    bool yaw_valid = false;
    double yaw_deg = 0.0;         // 0 = north, clockwise
    std::string altitude_source = "none";
};

// ---------------------------------------------------------------- detector
enum DetClass : int { DET_HELIPAD = 0, DET_LANDABLE = 1 };
constexpr int kDetClasses = 2;
extern const char *const kDetClassNames[kDetClasses];

struct Detection {
    int class_id = -1;
    float score = 0.f;
    cv::Rect2f box;               // full-frame pixels
};

// ---------------------------------------------------------------- candidates
enum class CandidateSource : uint8_t {
    HELIPAD = 0,       // detector "Helipad" box (+ segmentation support)
    LANDABLE = 1,      // detector "Landable" box (+ segmentation support)
    SEGMENTATION = 2   // clear flat area found from the segmentation mask only
};
const char *toString(CandidateSource s);

enum class Suitability : uint8_t { UNKNOWN = 0, UNSAFE = 1, CAUTION = 2, SAFE = 3 };
const char *toString(Suitability s);

// Reasons attached by the assessment (bit mask).
enum AssessmentReason : uint32_t {
    REASON_NONE = 0,
    REASON_TOO_SMALL = 1u << 0,          // clear radius below the required footprint
    REASON_DYNAMIC_OBSTACLE = 1u << 1,   // person/vehicle/animal on or near the zone
    REASON_OBSTACLE_NEAR = 1u << 2,      // static obstacle / structure in the buffer ring
    REASON_HAZARD_SURFACE = 1u << 3,     // hazardous classes inside the zone
    REASON_ROUGH_SURFACE = 1u << 4,      // mostly vegetation / unknown surface
    REASON_PARTIAL_VIEW = 1u << 5,       // zone touches the image border
    REASON_LOW_CONFIDENCE = 1u << 6,     // weak detection without segmentation support
    REASON_NO_SCALE = 1u << 7,           // altitude unknown, metric checks skipped
    REASON_UNSTABLE = 1u << 8            // track not confirmed yet
};
std::string reasonsToString(uint32_t reasons);

// Class composition of an area of the segmentation mask (fractions 0..1).
struct SurfaceStats {
    float safe = 0.f;       // paved / road
    float marginal = 0.f;   // background / bare ground
    float rough = 0.f;      // vegetation (grass or trees: not separable)
    float hazard = 0.f;     // obstacles, structures, vehicles, people ...
    float dynamic = 0.f;    // subset of hazard that moves (person, car, ...)
    float invalid = 0.f;    // sky / unclassifiable
};

struct LandingCandidate {
    CandidateSource source = CandidateSource::SEGMENTATION;
    int det_class = -1;
    float det_score = 0.f;
    cv::Rect2f box;                 // full-frame pixels
    cv::Point2f center;             // full-frame pixels
    float clear_radius_px = 0.f;    // obstacle-free radius around the centre
    SurfaceStats inner;             // inside the zone
    SurfaceStats ring;              // buffer ring around the zone
    bool seg_support = false;       // segmentation agrees the area is flat/clear
    bool touches_edge = false;

    // filled by LandingZoneAssessor
    float score = 0.f;              // 0..1 suitability
    Suitability status = Suitability::UNKNOWN;
    uint32_t reasons = REASON_NONE;
    float clear_radius_m = 0.f;     // 0 when no scale
};

} // namespace landing
