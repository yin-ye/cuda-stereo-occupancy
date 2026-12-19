#include "io/io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace cso::io {

GrayImage loadGray(const std::string& path, float scale) {
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) throw std::runtime_error("cannot read image " + path);
    if (scale != 1.0f) cv::resize(img, img, cv::Size(), scale, scale, cv::INTER_AREA);
    if (!img.isContinuous()) img = img.clone();
    GrayImage out;
    out.width = img.cols;
    out.height = img.rows;
    out.pixels.assign(img.data, img.data + img.total());
    return out;
}

void saveDisparityColour(const std::string& path, const std::vector<float>& disp, int w, int h, float max_disp) {
    cv::Mat grey(h, w, CV_8UC1);
    cv::Mat invalid(h, w, CV_8UC1);
    for (int i = 0; i < w * h; ++i) {
        const float d = disp[static_cast<size_t>(i)];
        grey.data[i] = static_cast<uint8_t>(std::lround(std::clamp(d / max_disp, 0.0f, 1.0f) * 255.0f));
        invalid.data[i] = d < 0.0f ? 255 : 0;
    }
    cv::Mat colour;
    cv::applyColorMap(grey, colour, cv::COLORMAP_TURBO);
    colour.setTo(cv::Scalar(0, 0, 0), invalid);
    if (!cv::imwrite(path, colour)) throw std::runtime_error("cannot write " + path);
}

void saveDisparityKitti(const std::string& path, const std::vector<float>& disp, int w, int h) {
    cv::Mat out(h, w, CV_16UC1);
    for (int i = 0; i < w * h; ++i) {
        const float d = disp[static_cast<size_t>(i)];
        out.at<uint16_t>(i / w, i % w) = d > 0.0f ? static_cast<uint16_t>(std::min(d * 256.0f, 65535.0f)) : 0;
    }
    if (!cv::imwrite(path, out)) throw std::runtime_error("cannot write " + path);
}

std::vector<float> loadDisparityKitti(const std::string& path, int& w, int& h) {
    cv::Mat m = cv::imread(path, cv::IMREAD_ANYDEPTH);
    if (m.empty() || m.type() != CV_16UC1) throw std::runtime_error("not a 16-bit KITTI disparity map: " + path);
    w = m.cols;
    h = m.rows;
    std::vector<float> out(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint16_t v = m.at<uint16_t>(y, x);
            out[static_cast<size_t>(y) * w + x] = v == 0 ? kInvalidDisparity : static_cast<float>(v) / 256.0f;
        }
    }
    return out;
}

void saveOccupancy(const std::string& path, const std::vector<uint8_t>& cells, const OccupancyParams& g) {
    const int gw = g.width();
    const int gd = g.depth();
    const int scale = 2;
    cv::Mat img(gd * scale, gw * scale, CV_8UC3);
    for (int iz = 0; iz < gd; ++iz) {
        for (int ix = 0; ix < gw; ++ix) {
            const auto s = static_cast<CellState>(cells[static_cast<size_t>(iz) * gw + ix]);
            cv::Vec3b c = s == CellState::kOccupied ? cv::Vec3b(60, 40, 220)     // red-ish (BGR)
                          : s == CellState::kFree   ? cv::Vec3b(245, 245, 245)  // near white
                                                    : cv::Vec3b(70, 70, 70);    // unknown: dark grey
            // Row 0 of the image is the far edge of the grid.
            cv::rectangle(img, cv::Rect(ix * scale, (gd - 1 - iz) * scale, scale, scale), c, cv::FILLED);
        }
    }
    // Camera position and range rings.
    const cv::Point cam(static_cast<int>((0.0f - g.x_min) / g.resolution) * scale,
                        static_cast<int>((g.z_max - 0.0f) / g.resolution) * scale);
    for (int r = 10; r <= static_cast<int>(g.z_max); r += 10) {
        cv::circle(img, cam, static_cast<int>(static_cast<float>(r) / g.resolution) * scale, cv::Scalar(140, 140, 140),
                   1, cv::LINE_AA);
        cv::putText(img, std::to_string(r) + " m", cam + cv::Point(6, -static_cast<int>(r / g.resolution) * scale + 14),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(140, 140, 140), 1, cv::LINE_AA);
    }
    const std::vector<cv::Point> tri = {cam, cam + cv::Point(-10, 16), cam + cv::Point(10, 16)};
    cv::fillConvexPoly(img, tri, cv::Scalar(255, 160, 0), cv::LINE_AA);
    if (!cv::imwrite(path, img)) throw std::runtime_error("cannot write " + path);
}

void savePly(const std::string& path, const std::vector<float>& xyzi) {
    const size_t n = xyzi.size() / 4;
    size_t valid = 0;
    for (size_t i = 0; i < n; ++i) valid += xyzi[4 * i + 3] >= 0.0f;
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << "ply\nformat ascii 1.0\nelement vertex " << valid
        << "\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    for (size_t i = 0; i < n; ++i) {
        const float* p = &xyzi[4 * i];
        if (p[3] < 0.0f) continue;
        const int g = static_cast<int>(p[3]);
        out << p[0] << ' ' << p[1] << ' ' << p[2] << ' ' << g << ' ' << g << ' ' << g << '\n';
    }
}

StereoCamera loadKittiCalibration(const std::string& path, float camera_height) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read calibration " + path);
    std::vector<double> p2;
    std::vector<double> p3;
    std::string line;
    while (std::getline(in, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = line.substr(0, colon);
        std::istringstream values(line.substr(colon + 1));
        std::vector<double> v;
        double x = 0;
        while (values >> x) v.push_back(x);
        if (v.size() != 12) continue;
        if (key == "P_rect_02" || key == "P2") p2 = v;
        if (key == "P_rect_03" || key == "P3") p3 = v;
    }
    if (p2.empty() || p3.empty()) throw std::runtime_error("no P_rect_02/P_rect_03 (or P2/P3) in " + path);
    StereoCamera cam;
    cam.fx = static_cast<float>(p2[0]);
    cam.cx = static_cast<float>(p2[2]);
    cam.cy = static_cast<float>(p2[6]);
    // P[0][3] = -fx * t_x, so the baseline is the difference of the two, over fx.
    cam.baseline = static_cast<float>((p2[3] - p3[3]) / p2[0]);
    cam.height_above_ground = camera_height;
    return cam;
}

DisparityScore scoreDisparity(const std::vector<float>& est, const std::vector<float>& gt) {
    if (est.size() != gt.size()) throw std::invalid_argument("disparity size mismatch");
    DisparityScore s;
    long bad_all = 0;
    long bad_valid = 0;
    long have = 0;
    double abs_err = 0.0;
    for (size_t i = 0; i < gt.size(); ++i) {
        if (gt[i] <= 0.0f) continue;
        ++s.gt_pixels;
        if (est[i] < 0.0f) {
            ++bad_all;
            continue;
        }
        ++have;
        const float err = std::fabs(est[i] - gt[i]);
        abs_err += err;
        if (err > 3.0f && err > 0.05f * gt[i]) {
            ++bad_all;
            ++bad_valid;
        }
    }
    if (s.gt_pixels > 0) {
        s.d1_all = 100.0 * static_cast<double>(bad_all) / static_cast<double>(s.gt_pixels);
        s.density = 100.0 * static_cast<double>(have) / static_cast<double>(s.gt_pixels);
    }
    if (have > 0) {
        s.d1_valid = 100.0 * static_cast<double>(bad_valid) / static_cast<double>(have);
        s.mean_abs_error = abs_err / static_cast<double>(have);
    }
    return s;
}

}  // namespace cso::io
