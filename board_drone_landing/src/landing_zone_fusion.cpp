#include "landing_zone_fusion.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace landing {
namespace {

float iou(const cv::Rect2f &a, const cv::Rect2f &b) {
    const float inter = (a & b).area();
    const float uni = a.area() + b.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

cv::Rect2f grow(const cv::Rect2f &r, double factor) {
    const float w = static_cast<float>(r.width * factor), h = static_cast<float>(r.height * factor);
    return {r.x + 0.5f * (r.width - w), r.y + 0.5f * (r.height - h), w, h};
}

// Class composition of `cat` (surface categories, analysis resolution) over
// `outer` minus `hole` (hole may be empty). Rects are in analysis pixels.
SurfaceStats measure(const cv::Mat &cat, cv::Rect outer, cv::Rect hole = {}) {
    SurfaceStats s;
    outer &= cv::Rect(0, 0, cat.cols, cat.rows);
    if (outer.empty()) { s.invalid = 1.f; return s; }
    int n = 0, counts[6] = {0, 0, 0, 0, 0, 0};
    for (int y = outer.y; y < outer.y + outer.height; ++y) {
        const uint8_t *row = cat.ptr<uint8_t>(y);
        for (int x = outer.x; x < outer.x + outer.width; ++x) {
            if (!hole.empty() && hole.contains(cv::Point(x, y))) continue;
            ++counts[row[x]];
            ++n;
        }
    }
    if (n == 0) return s;
    const float inv = 1.f / static_cast<float>(n);
    s.safe = counts[static_cast<int>(SurfaceClass::SAFE)] * inv;
    s.marginal = counts[static_cast<int>(SurfaceClass::MARGINAL)] * inv;
    s.rough = counts[static_cast<int>(SurfaceClass::ROUGH)] * inv;
    s.dynamic = counts[static_cast<int>(SurfaceClass::DYNAMIC)] * inv;
    s.hazard = counts[static_cast<int>(SurfaceClass::HAZARD)] * inv + s.dynamic;
    s.invalid = counts[static_cast<int>(SurfaceClass::INVALID)] * inv;
    return s;
}

cv::Rect toAnalysis(const cv::Rect2f &r, double scale) {
    return cv::Rect(cv::Point(static_cast<int>(std::floor(r.x * scale)), static_cast<int>(std::floor(r.y * scale))),
                    cv::Point(static_cast<int>(std::ceil((r.x + r.width) * scale)),
                              static_cast<int>(std::ceil((r.y + r.height) * scale))));
}

} // namespace

FusionResult LandingZoneFusion::fuse(const cv::Mat &labels, const std::vector<Detection> &detections,
                                     double gsd_m, const cv::Mat &bgr) const {
    FusionResult out;
    if (labels.empty() || labels.type() != CV_8UC1) return out;
    const int W = labels.cols, H = labels.rows;
    const double scale = std::min(1.0, static_cast<double>(cfg_.analysis_width) / W);
    out.analysis_scale = scale;
    const cv::Size asz(std::max(1, static_cast<int>(std::lround(W * scale))),
                       std::max(1, static_cast<int>(std::lround(H * scale))));

    // ---- class ids -> surface categories (analysis resolution)
    cv::Mat small;
    cv::resize(labels, small, asz, 0, 0, cv::INTER_NEAREST);
    cv::Mat lut(1, 256, CV_8U, cv::Scalar(static_cast<int>(SurfaceClass::INVALID)));
    for (size_t c = 0; c < cfg_.classes.size(); ++c) lut.at<uint8_t>(static_cast<int>(c)) = static_cast<uint8_t>(cfg_.classes[c]);
    cv::Mat cat;
    cv::LUT(small, lut, cat);

    // ---- appearance check: dark canopy / shadow labelled "background"
    if (cfg_.appearance_check && !bgr.empty() && bgr.type() == CV_8UC3 && bgr.size() == labels.size()) {
        cv::Mat px;
        cv::resize(bgr, px, asz, 0, 0, cv::INTER_AREA);
        const uint8_t marginal = static_cast<uint8_t>(SurfaceClass::MARGINAL);
        const uint8_t rough = static_cast<uint8_t>(SurfaceClass::ROUGH);
        for (int y = 0; y < asz.height; ++y) {
            uint8_t *c = cat.ptr<uint8_t>(y);
            const cv::Vec3b *p = px.ptr<cv::Vec3b>(y);
            for (int x = 0; x < asz.width; ++x) {
                if (c[x] != marginal) continue;
                const int b = p[x][0], g = p[x][1], r = p[x][2];
                const int v = std::max(b, std::max(g, r));
                const float exg = static_cast<float>(2 * g - r - b) / static_cast<float>(r + g + b + 1);
                if (v < cfg_.shadow_value_max || exg > cfg_.veg_exg_min) c[x] = rough;
            }
        }
    }

    out.flat_mask = (cat == static_cast<int>(SurfaceClass::SAFE)) | (cat == static_cast<int>(SurfaceClass::MARGINAL));
    out.dynamic_mask = cat == static_cast<int>(SurfaceClass::DYNAMIC);
    out.hazard_mask = (cat == static_cast<int>(SurfaceClass::HAZARD)) | out.dynamic_mask |
                      (cat == static_cast<int>(SurfaceClass::INVALID));

    // ---- clearance: distance from each flat pixel to the nearest non-flat
    // pixel or to the image border (the area beyond the frame is unknown).
    cv::Mat flat_bordered = out.flat_mask.clone();
    cv::rectangle(flat_bordered, cv::Rect(0, 0, asz.width, asz.height), cv::Scalar(0), 1);
    cv::Mat dist;
    cv::distanceTransform(flat_bordered, dist, cv::DIST_L2, 3);
    out.clearance_px = dist * (1.0 / scale);   // -> full-frame pixels

    const auto clearanceAt = [&](const cv::Point2f &p) {
        const int x = std::clamp(static_cast<int>(p.x * scale), 0, asz.width - 1);
        const int y = std::clamp(static_cast<int>(p.y * scale), 0, asz.height - 1);
        return out.clearance_px.at<float>(y, x);
    };
    const auto edgeTouch = [&](const cv::Rect2f &b) {
        const float m = 2.f;
        return b.x <= m || b.y <= m || b.x + b.width >= W - 1 - m || b.y + b.height >= H - 1 - m;
    };

    // ---- detections: filter, then merge overlapping Helipad/Landable boxes
    std::vector<Detection> dets;
    for (const auto &d : detections)
        if (d.score >= cfg_.min_detection_score && d.class_id >= 0 && d.class_id < kDetClasses) dets.push_back(d);
    std::sort(dets.begin(), dets.end(), [](const Detection &a, const Detection &b) { return a.score > b.score; });
    std::vector<Detection> merged;
    for (const auto &d : dets) {
        bool absorbed = false;
        for (auto &m : merged) {
            if (iou(m.box, d.box) < cfg_.merge_iou) continue;
            if (d.class_id == DET_HELIPAD) m.class_id = DET_HELIPAD;   // a pad is also landable
            absorbed = true;
            break;
        }
        if (!absorbed) merged.push_back(d);
    }
    if (cfg_.merge_pad_parts) {
        const auto gap = [](float a0, float a1, float b0, float b1) { return std::max(0.f, std::max(a0, b0) - std::min(a1, b1)); };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t i = 0; i < merged.size() && !changed; ++i)
                for (size_t j = i + 1; j < merged.size() && !changed; ++j) {
                    Detection &a = merged[i];
                    const Detection &b = merged[j];
                    if (a.class_id != DET_HELIPAD || b.class_id != DET_HELIPAD) continue;
                    const float tol = cfg_.pad_part_gap_frac *
                                      std::min({a.box.width, a.box.height, b.box.width, b.box.height});
                    if (gap(a.box.x, a.box.x + a.box.width, b.box.x, b.box.x + b.box.width) > tol ||
                        gap(a.box.y, a.box.y + a.box.height, b.box.y, b.box.y + b.box.height) > tol)
                        continue;
                    a.box = a.box | b.box;
                    a.score = std::max(a.score, b.score);
                    merged.erase(merged.begin() + static_cast<long>(j));
                    changed = true;
                }
        }
    }

    for (const auto &d : merged) {
        LandingCandidate c;
        c.source = d.class_id == DET_HELIPAD ? CandidateSource::HELIPAD : CandidateSource::LANDABLE;
        c.det_class = d.class_id;
        c.det_score = d.score;
        c.box = d.box;
        c.center = cv::Point2f(d.box.x + 0.5f * d.box.width, d.box.y + 0.5f * d.box.height);
        const cv::Rect inner = toAnalysis(d.box, scale);
        c.inner = measure(cat, inner);
        c.ring = measure(cat, toAnalysis(grow(d.box, cfg_.ring_scale), scale), inner);
        // The detector asserts a flat pad of roughly the box size; segmentation
        // may extend it (open area around the pad).
        const float seg_clear = clearanceAt(c.center);
        c.clear_radius_px = std::max(0.5f * std::min(d.box.width, d.box.height), seg_clear);
        c.seg_support = (c.inner.safe + c.inner.marginal) >= 0.5f ||
                        seg_clear >= 0.3f * std::min(d.box.width, d.box.height);
        c.touches_edge = edgeTouch(d.box);
        out.candidates.push_back(c);
    }

    // ---- segmentation-only candidates: peaks of the clearance map
    const double min_clear_px = gsd_m > 0.0 ? cfg_.min_clear_radius_m / gsd_m : cfg_.min_clear_radius_px;
    cv::Mat work = out.clearance_px.clone();
    int added = 0;
    for (int iter = 0; iter < 4 * cfg_.max_seg_candidates && added < cfg_.max_seg_candidates; ++iter) {
        double max_val = 0.0;
        cv::Point max_loc;
        cv::minMaxLoc(work, nullptr, &max_val, nullptr, &max_loc);
        if (max_val < min_clear_px || max_val <= 0.0) break;
        const float r = static_cast<float>(max_val);
        const cv::Point2f center((max_loc.x + 0.5f) / static_cast<float>(scale),
                                 (max_loc.y + 0.5f) / static_cast<float>(scale));
        // suppress this peak (and its neighbourhood) for the next iteration
        cv::circle(work, max_loc, std::max(1, static_cast<int>(2.0 * r * scale)), cv::Scalar(0), cv::FILLED);

        // a flat area under a detection reinforces that detection instead
        bool on_detection = false;
        for (auto &c : out.candidates) {
            if (c.source == CandidateSource::SEGMENTATION) continue;
            if (grow(c.box, 1.2).contains(center)) {
                c.seg_support = true;
                c.clear_radius_px = std::max(c.clear_radius_px, std::min(r, 0.5f * std::max(c.box.width, c.box.height) * 1.5f));
                on_detection = true;
            }
        }
        if (on_detection) continue;

        LandingCandidate c;
        c.source = CandidateSource::SEGMENTATION;
        c.center = center;
        c.box = cv::Rect2f(center.x - r, center.y - r, 2.f * r, 2.f * r) & cv::Rect2f(0.f, 0.f, static_cast<float>(W), static_cast<float>(H));
        c.clear_radius_px = r;
        const cv::Rect inner = toAnalysis(c.box, scale);
        c.inner = measure(cat, inner);
        c.ring = measure(cat, toAnalysis(grow(c.box, cfg_.ring_scale), scale), inner);
        c.seg_support = true;
        c.touches_edge = edgeTouch(grow(c.box, 1.1));
        out.candidates.push_back(c);
        ++added;
    }
    return out;
}

} // namespace landing
