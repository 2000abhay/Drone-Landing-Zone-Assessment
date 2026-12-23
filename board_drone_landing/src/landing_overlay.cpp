#include "landing_overlay.hpp"

#include "scene_seg.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace landing {
namespace {

const cv::Scalar kWhite(255, 255, 255), kBlack(0, 0, 0), kGray(160, 160, 160);
const cv::Scalar kHelipadColor(255, 0, 255), kLandableColor(255, 255, 0);
constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;

void panel(cv::Mat &img, const cv::Rect &r, double alpha = 0.55) {
    const cv::Rect rr = r & cv::Rect(0, 0, img.cols, img.rows);
    if (rr.empty()) return;
    cv::Mat roi = img(rr);
    cv::Mat dark(roi.size(), roi.type(), kBlack);
    cv::addWeighted(roi, 1.0 - alpha, dark, alpha, 0.0, roi);
}

void text(cv::Mat &img, const std::string &s, cv::Point p, double scale, const cv::Scalar &c, int thick = 1) {
    cv::putText(img, s, p, kFont, scale, kBlack, thick + 2, cv::LINE_AA);
    cv::putText(img, s, p, kFont, scale, c, thick, cv::LINE_AA);
}

void corners(cv::Mat &img, const cv::Rect &r, const cv::Scalar &c, int thick) {
    const int l = std::max(8, std::min(r.width, r.height) / 4);
    const cv::Point tl = r.tl(), br = r.br();
    const cv::Point tr(br.x, tl.y), bl(tl.x, br.y);
    cv::line(img, tl, tl + cv::Point(l, 0), c, thick, cv::LINE_AA);
    cv::line(img, tl, tl + cv::Point(0, l), c, thick, cv::LINE_AA);
    cv::line(img, tr, tr + cv::Point(-l, 0), c, thick, cv::LINE_AA);
    cv::line(img, tr, tr + cv::Point(0, l), c, thick, cv::LINE_AA);
    cv::line(img, bl, bl + cv::Point(l, 0), c, thick, cv::LINE_AA);
    cv::line(img, bl, bl + cv::Point(0, -l), c, thick, cv::LINE_AA);
    cv::line(img, br, br + cv::Point(-l, 0), c, thick, cv::LINE_AA);
    cv::line(img, br, br + cv::Point(0, -l), c, thick, cv::LINE_AA);
}

cv::Rect toRect(const cv::Rect2f &r) {
    return cv::Rect(cv::Point(static_cast<int>(std::lround(r.x)), static_cast<int>(std::lround(r.y))),
                    cv::Point(static_cast<int>(std::lround(r.x + r.width)), static_cast<int>(std::lround(r.y + r.height))));
}

const char *shortSource(CandidateSource s) {
    switch (s) {
        case CandidateSource::HELIPAD: return "HELIPAD";
        case CandidateSource::LANDABLE: return "LANDABLE";
        case CandidateSource::SEGMENTATION: return "FLAT";
    }
    return "?";
}

} // namespace

cv::Scalar stateColor(LandingState s) {
    switch (s) {
        case LandingState::SEARCHING: return {170, 170, 170};
        case LandingState::CANDIDATE: return {255, 200, 120};
        case LandingState::LOCKED: return {255, 255, 0};
        case LandingState::ALIGNING: return {0, 230, 255};
        case LandingState::DESCENDING: return {0, 230, 0};
        case LandingState::FINAL: return {120, 255, 120};
        case LandingState::HOLD: return {0, 150, 255};
        case LandingState::ABORT: return {0, 0, 255};
    }
    return kWhite;
}

cv::Scalar suitabilityColor(Suitability s) {
    switch (s) {
        case Suitability::SAFE: return {0, 220, 0};
        case Suitability::CAUTION: return {0, 200, 255};
        case Suitability::UNSAFE: return {0, 0, 255};
        default: return kGray;
    }
}

cv::Mat renderLandingOverlay(const cv::Mat &frame, const cv::Mat &labels, const std::vector<Detection> &detections,
                             const FusionResult &/*fusion*/, const std::vector<LandingTrack> &tracks,
                             const LandingTelemetry &t, const CameraModel &camera, const OverlayInfo &info) {
    // main view: the plain camera image (segmentation is shown only in the inset)
    cv::Mat img = frame.clone();
    const double ui = img.cols / 1280.0;   // UI scale
    const int W = img.cols, H = img.rows;
    char buf[160];

    // ---- raw detector boxes (thin)
    if (info.show_detections)
        for (const auto &d : detections) {
            const cv::Scalar c = d.class_id == DET_HELIPAD ? kHelipadColor : kLandableColor;
            const cv::Rect r = toRect(d.box);
            cv::rectangle(img, r, c, 1, cv::LINE_AA);
            std::snprintf(buf, sizeof(buf), "%s %.2f", d.class_id == DET_HELIPAD ? "H" : "L", d.score);
            text(img, buf, cv::Point(r.x + 3, r.y + r.height - 5), 0.42 * ui, c, 1);
        }

    // ---- tracked zones
    for (const auto &tr : tracks) {
        const bool is_target = t.target_valid && tr.id == t.target_id;
        if (is_target) continue;   // drawn last, on top
        const cv::Scalar c = tr.confirmed ? suitabilityColor(tr.last.status) : kGray;
        const int thick = tr.confirmed ? 2 : 1;
        if (tr.source == CandidateSource::SEGMENTATION) {
            const int rad = static_cast<int>(std::max(tr.box.width, tr.box.height) * 0.5f);
            cv::circle(img, tr.center, rad, c, thick, cv::LINE_AA);
        } else {
            cv::rectangle(img, toRect(tr.box), c, thick, cv::LINE_AA);
        }
        cv::circle(img, tr.center, 3, c, cv::FILLED, cv::LINE_AA);
        if (tr.confirmed) {
            std::snprintf(buf, sizeof(buf), "#%d %s %.2f %s", tr.id, shortSource(tr.source), tr.score_ema,
                          toString(tr.last.status));
            text(img, buf, cv::Point(static_cast<int>(tr.box.x), std::max(14, static_cast<int>(tr.box.y) - 6)),
                 0.48 * ui, c, 1);
        }
    }

    // ---- camera nadir reticle + alignment tolerance
    const cv::Point2f nadir(static_cast<float>(camera.cx()), static_cast<float>(camera.cy()));
    const cv::Scalar sc = stateColor(t.state);
    cv::line(img, nadir + cv::Point2f(-18, 0), nadir + cv::Point2f(18, 0), kWhite, 1, cv::LINE_AA);
    cv::line(img, nadir + cv::Point2f(0, -18), nadir + cv::Point2f(0, 18), kWhite, 1, cv::LINE_AA);
    if (t.altitude_valid) {
        const double gsd = camera.gsd(t.altitude_m);
        const double tol_m = t.align_tol_m > 0 ? t.align_tol_m : 1.0;
        if (gsd > 0) cv::circle(img, nadir, static_cast<int>(tol_m / gsd), t.aligned ? cv::Scalar(0, 230, 0) : kWhite,
                                1, cv::LINE_AA);
    }

    // ---- locked target
    if (t.target_valid) {
        const LandingTrack *tgt = nullptr;
        for (const auto &tr : tracks) if (tr.id == t.target_id) tgt = &tr;
        if (tgt) {
            const cv::Scalar c = suitabilityColor(tgt->last.status);
            const cv::Rect r = toRect(tgt->box);
            if (tgt->source == CandidateSource::SEGMENTATION)
                cv::circle(img, tgt->center, static_cast<int>(0.5f * std::max(r.width, r.height)), c, 2, cv::LINE_AA);
            else
                cv::rectangle(img, r, c, 1, cv::LINE_AA);
            corners(img, r + cv::Size(0, 0), c, 4);
            cv::drawMarker(img, tgt->center, c, cv::MARKER_CROSS, 26, 2, cv::LINE_AA);
            // displacement vector nadir -> target
            cv::arrowedLine(img, nadir, tgt->center, sc, 2, cv::LINE_AA, 0, 0.04);
            const cv::Point2f mid = 0.5f * (nadir + tgt->center);
            if (t.metric_valid) std::snprintf(buf, sizeof(buf), "%.1f m", t.horizontal_m);
            else std::snprintf(buf, sizeof(buf), "%.0f px", std::hypot(t.dx_px, t.dy_px));
            text(img, buf, cv::Point(static_cast<int>(mid.x) + 8, static_cast<int>(mid.y) - 8), 0.6 * ui, sc, 2);
            std::snprintf(buf, sizeof(buf), "TARGET #%d %s %.2f %s%s", tgt->id, shortSource(tgt->source),
                          tgt->score_ema, toString(tgt->last.status), t.target_coasting ? " (coast)" : "");
            text(img, buf, cv::Point(r.x, std::max(16, r.y - 8)), 0.6 * ui, c, 2);
        }
    }

    // ---- top bar
    const int bar_h = static_cast<int>(46 * ui);
    panel(img, cv::Rect(0, 0, W, bar_h), 0.65);
    const std::string state = toString(t.state);
    int base = 0;
    const cv::Size ss = cv::getTextSize(state, kFont, 0.95 * ui, 2, &base);
    cv::rectangle(img, cv::Rect(6, 5, ss.width + 20, bar_h - 10), sc, cv::FILLED);
    cv::putText(img, state, cv::Point(16, bar_h - static_cast<int>(14 * ui)), kFont, 0.95 * ui, kBlack, 2, cv::LINE_AA);
    char alt[24] = "n/a", yaw[24] = "n/a";
    if (t.altitude_valid) std::snprintf(alt, sizeof(alt), "%.1f m", t.altitude_m);
    if (t.yaw_valid) std::snprintf(yaw, sizeof(yaw), "%.0f deg", t.yaw_deg);
    std::snprintf(buf, sizeof(buf), "frame %u   ALT %s   YAW %s   cand %d  tracks %d/%d   %.1f fps",
                  t.frame, alt, yaw, t.n_candidates, t.n_confirmed, t.n_tracks, t.fps);
    text(img, buf, cv::Point(ss.width + 40, bar_h - static_cast<int>(15 * ui)), 0.62 * ui, kWhite, 1);

    // ---- telemetry panel
    std::vector<std::pair<std::string, cv::Scalar>> lines;
    if (t.target_valid) {
        std::snprintf(buf, sizeof(buf), "Target #%d  %s", t.target_id, toString(t.target_source));
        lines.emplace_back(buf, kWhite);
        std::snprintf(buf, sizeof(buf), "Safety %s  score %.2f", toString(t.target_status), t.target_score);
        lines.emplace_back(buf, suitabilityColor(t.target_status));
        lines.emplace_back("  " + reasonsToString(t.target_reasons), kGray);
        std::snprintf(buf, sizeof(buf), "Offset px  dx %+5.0f  dy %+5.0f", t.dx_px, t.dy_px);
        lines.emplace_back(buf, kWhite);
        std::snprintf(buf, sizeof(buf), "Angle deg  x %+5.1f  y %+5.1f", t.angle_x_rad * 180 / M_PI, t.angle_y_rad * 180 / M_PI);
        lines.emplace_back(buf, kWhite);
        if (t.metric_valid) {
            std::snprintf(buf, sizeof(buf), "Body m   fwd %+6.2f  right %+6.2f", t.forward_m, t.right_m);
            lines.emplace_back(buf, kWhite);
            std::snprintf(buf, sizeof(buf), "Dist %.2f m  brg %+4.0f deg", t.horizontal_m, t.bearing_deg);
            lines.emplace_back(buf, kWhite);
            if (t.ned_valid) {
                std::snprintf(buf, sizeof(buf), "NED m    N %+6.2f  E %+6.2f", t.north_m, t.east_m);
                lines.emplace_back(buf, kWhite);
            }
            std::snprintf(buf, sizeof(buf), "Clear radius %.1f m", t.clear_radius_m);
            lines.emplace_back(buf, kWhite);
            std::snprintf(buf, sizeof(buf), "Cmd m/s  vx %+4.1f vy %+4.1f vz %+4.1f", t.vx_mps, t.vy_mps, t.vz_mps);
            lines.emplace_back(buf, sc);
            std::snprintf(buf, sizeof(buf), "Aligned %s (tol %.1f m)", t.aligned ? "YES" : "no", t.align_tol_m);
            lines.emplace_back(buf, t.aligned ? cv::Scalar(0, 230, 0) : kWhite);
        } else {
            lines.emplace_back("Altitude unknown: no metric offset", cv::Scalar(0, 200, 255));
        }
    } else {
        lines.emplace_back("No landing target", kGray);
    }
    std::snprintf(buf, sizeof(buf), "seg %.0f ms  det %.0f ms  post %.0f ms", t.seg_ms, t.det_ms, t.post_ms);
    lines.emplace_back(buf, kGray);

    const int lh = static_cast<int>(22 * ui);
    const int pw = static_cast<int>(370 * ui);
    const int py = bar_h + 8;
    panel(img, cv::Rect(6, py, pw, lh * static_cast<int>(lines.size()) + 12), 0.55);
    for (size_t i = 0; i < lines.size(); ++i)
        text(img, lines[i].first, cv::Point(14, py + 4 + lh * static_cast<int>(i + 1) - 4), 0.52 * ui, lines[i].second, 1);

    // ---- scene-segmentation inset (small window)
    if (info.show_inset && !labels.empty()) {
        const int iw = static_cast<int>(320 * ui);
        const int ih = static_cast<int>(std::lround(iw * static_cast<double>(H) / W));
        cv::Mat inset;
        cv::resize(geonav::colorizeLabels(labels), inset, cv::Size(iw, ih), 0, 0, cv::INTER_NEAREST);
        const double s = static_cast<double>(iw) / W;
        for (const auto &tr : tracks) {
            if (!tr.confirmed) continue;
            const bool is_target = t.target_valid && tr.id == t.target_id;
            cv::circle(inset, tr.center * s, std::max(2, static_cast<int>(tr.last.clear_radius_px * s)),
                       suitabilityColor(tr.last.status), is_target ? 2 : 1, cv::LINE_AA);
        }
        cv::drawMarker(inset, nadir * s, kWhite, cv::MARKER_CROSS, 10, 1);
        const cv::Rect dst(W - iw - 8, H - ih - static_cast<int>(30 * ui), iw, ih);
        inset.copyTo(img(dst));
        cv::rectangle(img, dst, kWhite, 1);
        text(img, "scene segmentation", cv::Point(dst.x, dst.y - 6), 0.45 * ui, kWhite, 1);
    }

    // ---- bottom line: link + source
    const int bl_h = static_cast<int>(24 * ui);
    panel(img, cv::Rect(0, H - bl_h, W, bl_h), 0.6);
    std::string bottom = info.link_text;
    if (!info.source_text.empty()) bottom += (bottom.empty() ? "" : "   |   ") + info.source_text;
    text(img, bottom, cv::Point(10, H - static_cast<int>(7 * ui)), 0.48 * ui, kWhite, 1);
    return img;
}

} // namespace landing
