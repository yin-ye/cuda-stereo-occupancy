// cso_run: one stereo pair -> disparity map, point cloud and occupancy grid.
//
//   cso_run --left 000000_10_L.png --right 000000_10_R.png --calib calib.txt --gt disp.png --out out/
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "apps/backends.hpp"

namespace {

void usage() {
    std::printf(
        "usage: cso_run --left FILE --right FILE [options]\n\n"
        "  --gt FILE                 KITTI 16-bit ground-truth disparity, to report D1 error\n"
        "  --calib FILE              KITTI calibration (P_rect_02/P_rect_03 or P2/P3)\n"
        "  --fx F --cx F --cy F --baseline M   camera instead of --calib (defaults: KITTI)\n"
        "  --out DIR                 output folder (default out/)\n"
        "  --ply                     also write the point cloud as cloud.ply\n"
        "  --repeat N                run N times and report the average time (default 10)\n"
        "%s",
        cso::kCommonHelp);
}

double mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

}  // namespace

int main(int argc, char** argv) {
    cso::CommonOptions opt;
    std::string left_path, right_path, gt_path, calib_path, out_dir = "out";
    bool write_ply = false;
    int repeat = 10;
    cso::StereoCamera cam;
    for (int i = 1; i < argc; ++i) {
        if (cso::parseCommon(argc, argv, i, opt)) continue;
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--left") left_path = value();
        else if (a == "--right") right_path = value();
        else if (a == "--gt") gt_path = value();
        else if (a == "--calib") calib_path = value();
        else if (a == "--out") out_dir = value();
        else if (a == "--ply") write_ply = true;
        else if (a == "--repeat") repeat = std::max(1, std::stoi(value()));
        else if (a == "--fx") cam.fx = std::stof(value());
        else if (a == "--cx") cam.cx = std::stof(value());
        else if (a == "--cy") cam.cy = std::stof(value());
        else if (a == "--baseline") cam.baseline = std::stof(value());
        else {
            usage();
            return a == "-h" || a == "--help" ? 0 : 2;
        }
    }
    if (left_path.empty() || right_path.empty()) {
        usage();
        return 2;
    }

    try {
        if (!calib_path.empty()) cam = cso::io::loadKittiCalibration(calib_path, opt.camera_height);
        cam.height_above_ground = opt.camera_height;
        cam.fx *= opt.scale;
        cam.cx *= opt.scale;
        cam.cy *= opt.scale;

        const auto left = cso::io::loadGray(left_path, opt.scale);
        const auto right = cso::io::loadGray(right_path, opt.scale);
        if (left.width != right.width || left.height != right.height) {
            throw std::runtime_error("left and right images differ in size");
        }
        std::printf("%dx%d, %d disparities, %d paths, backend: %s\n", left.width, left.height,
                    opt.sgm.max_disparity, opt.sgm.paths, cso::backendName(opt.backend));

        cso::Runner runner(opt, cam);
        if (opt.backend == cso::Backend::kGpu) runner.run(left, right);  // warm-up: allocation, module load
        if (opt.backend != cso::Backend::kGpu) repeat = 1;               // the CPU paths are slow

        cso::RunResult result;
        std::vector<double> wall, total, census, cost, agg, disp, mapping, upload;
        for (int k = 0; k < repeat; ++k) {
            result = runner.run(left, right, write_ply && k == repeat - 1);
            wall.push_back(result.wall_ms);
            const auto& t = result.gpu_times;
            total.push_back(t.total);
            upload.push_back(t.upload);
            census.push_back(t.census);
            cost.push_back(t.cost);
            agg.push_back(t.aggregation);
            disp.push_back(t.disparity);
            mapping.push_back(t.mapping);
        }

        if (opt.backend == cso::Backend::kGpu) {
            std::printf("GPU time per pair (mean of %d runs, CUDA events):\n", repeat);
            std::printf("  upload            %7.3f ms\n", mean(upload));
            std::printf("  census (L+R)      %7.3f ms\n", mean(census));
            std::printf("  matching cost     %7.3f ms\n", mean(cost));
            std::printf("  SGM aggregation   %7.3f ms\n", mean(agg));
            std::printf("  WTA + LR + median %7.3f ms\n", mean(disp));
            std::printf("  points + grid     %7.3f ms\n", mean(mapping));
            std::printf("  total             %7.3f ms  (%.0f pairs/s)\n", mean(total), 1000.0 / mean(total));
        } else {
            std::printf("wall time: %.1f ms (includes occupancy on the CPU)\n", mean(wall));
        }

        if (!gt_path.empty()) {
            int gw = 0, gh = 0;
            auto gt = cso::io::loadDisparityKitti(gt_path, gw, gh);
            if (opt.scale != 1.0f) {
                std::fprintf(stderr, "note: skipping D1 because --scale changes the image size\n");
            } else if (gw != left.width || gh != left.height) {
                std::fprintf(stderr, "note: ground truth size differs from input, skipping D1\n");
            } else {
                const auto s = cso::io::scoreDisparity(result.disparity, gt);
                std::printf("D1-all %.2f%%   D1-valid %.2f%%   density %.1f%%   mean |error| %.2f px\n", s.d1_all,
                            s.d1_valid, s.density, s.mean_abs_error);
            }
        }

        std::filesystem::create_directories(out_dir);
        const std::string dir = out_dir + "/";
        cso::io::saveDisparityColour(dir + "disparity.png", result.disparity, left.width, left.height,
                                     static_cast<float>(opt.sgm.max_disparity));
        cso::io::saveDisparityKitti(dir + "disparity_kitti.png", result.disparity, left.width, left.height);
        cso::io::saveOccupancy(dir + "occupancy.png", result.cells, opt.grid);
        if (write_ply) {
            if (result.points_xyzi.empty()) {
                std::fprintf(stderr, "note: --ply is only available with the GPU backend\n");
            } else {
                cso::io::savePly(dir + "cloud.ply", result.points_xyzi);
            }
        }
        std::printf("wrote %sdisparity.png, disparity_kitti.png, occupancy.png%s\n", dir.c_str(),
                    write_ply && !result.points_xyzi.empty() ? ", cloud.ply" : "");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
