// Runs one stereo pair through the selected backend and returns the
// disparity, occupancy and timings in a common form.
#pragma once

#include <chrono>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>

#include "apps/common_args.hpp"
#include "cpu_reference/cpu_reference.hpp"
#include "io/io.hpp"
#include "stereo_pipeline.hpp"

namespace cso {

struct RunResult {
    std::vector<float> disparity;
    std::vector<uint8_t> cells;
    std::vector<float> points_xyzi;  // GPU backend only
    StageTimes gpu_times;            // GPU backend only
    double wall_ms = 0.0;
};

class Runner {
public:
    Runner(const CommonOptions& options, const StereoCamera& camera) : opt_(options), cam_(camera) {}

    RunResult run(const io::GrayImage& left, const io::GrayImage& right, bool want_points = false) {
        RunResult r;
        const auto t0 = std::chrono::steady_clock::now();
        if (opt_.backend == Backend::kGpu) {
            StereoPipeline& p = pipelineFor(left.width, left.height);
            p.process(left.pixels.data(), right.pixels.data());
            r.gpu_times = p.times();
            r.disparity = p.downloadDisparity();
            r.cells = p.downloadOccupancy();
            if (want_points) {
                const auto pts = p.downloadPoints();
                r.points_xyzi.resize(pts.size() * 4);
                for (size_t i = 0; i < pts.size(); ++i) {
                    r.points_xyzi[4 * i] = pts[i].x;
                    r.points_xyzi[4 * i + 1] = pts[i].y;
                    r.points_xyzi[4 * i + 2] = pts[i].z;
                    r.points_xyzi[4 * i + 3] = pts[i].w;
                }
            }
        } else {
            if (opt_.backend == Backend::kCpu) {
                r.disparity = ref::computeDisparity(left.pixels.data(), right.pixels.data(), left.width,
                                                    left.height, opt_.sgm);
            } else {
                r.disparity = openCvSgbm(left, right);
            }
            r.cells = ref::occupancy(r.disparity, left.width, left.height, cam_, opt_.grid).cells;
        }
        r.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return r;
    }

private:
    StereoPipeline& pipelineFor(int w, int h) {
        // KITTI image sizes vary by a few pixels between sequences; keep one
        // pipeline (and its buffers) per size.
        auto key = std::make_pair(w, h);
        auto it = pipelines_.find(key);
        if (it == pipelines_.end()) {
            it = pipelines_.emplace(key, std::make_unique<StereoPipeline>(w, h, opt_.sgm, cam_, opt_.grid)).first;
        }
        return *it->second;
    }

    std::vector<float> openCvSgbm(const io::GrayImage& left, const io::GrayImage& right) const {
        const cv::Mat l(left.height, left.width, CV_8UC1, const_cast<uint8_t*>(left.pixels.data()));
        const cv::Mat r(right.height, right.width, CV_8UC1, const_cast<uint8_t*>(right.pixels.data()));
        const int block = 5;
        auto sgbm = cv::StereoSGBM::create(0, opt_.sgm.max_disparity, block, 8 * block * block, 32 * block * block,
                                           opt_.sgm.lr_check ? opt_.sgm.lr_max_diff : -1, 63, opt_.sgm.uniqueness, 0,
                                           0, opt_.sgm.paths == 8 ? cv::StereoSGBM::MODE_HH : cv::StereoSGBM::MODE_SGBM);
        cv::Mat d16;
        sgbm->compute(l, r, d16);
        std::vector<float> out(static_cast<size_t>(left.width) * left.height);
        for (int y = 0; y < d16.rows; ++y) {
            for (int x = 0; x < d16.cols; ++x) {
                const int16_t v = d16.at<int16_t>(y, x);
                out[static_cast<size_t>(y) * left.width + x] = v < 0 ? kInvalidDisparity : static_cast<float>(v) / 16.0f;
            }
        }
        return out;
    }

    CommonOptions opt_;
    StereoCamera cam_;
    std::map<std::pair<int, int>, std::unique_ptr<StereoPipeline>> pipelines_;
};

}  // namespace cso
