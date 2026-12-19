// cso_eval_kitti: accuracy and speed over the KITTI 2015 stereo training set.
//
//   cso_eval_kitti --root ~/data/kitti2015/training --count 200
//   cso_eval_kitti --root ~/data/kitti2015/training --count 20 --backend opencv
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "apps/backends.hpp"

namespace fs = std::filesystem;

namespace {

void usage() {
    std::printf(
        "usage: cso_eval_kitti --root KITTI2015/training [options]\n\n"
        "  --count N                 number of pairs (default 200, the whole training set)\n"
        "  --start N                 first index (default 0)\n"
        "  --gt-dir NAME             disp_occ_0 (default, all pixels) or disp_noc_0 (non-occluded)\n"
        "  --calib-root DIR          data_scene_flow_calib/training, for per-frame calibration\n"
        "  --csv FILE                per-frame results\n"
        "  --save-dir DIR            write disparity and occupancy images for each frame\n"
        "%s",
        cso::kCommonHelp);
}

std::string frameName(int i) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%06d_10.png", i);
    return buf;
}

}  // namespace

int main(int argc, char** argv) {
    cso::CommonOptions opt;
    std::string root, calib_root, csv_path, save_dir, gt_dir = "disp_occ_0";
    int count = 200, start = 0;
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
        if (a == "--root") root = value();
        else if (a == "--count") count = std::stoi(value());
        else if (a == "--start") start = std::stoi(value());
        else if (a == "--gt-dir") gt_dir = value();
        else if (a == "--calib-root") calib_root = value();
        else if (a == "--csv") csv_path = value();
        else if (a == "--save-dir") save_dir = value();
        else {
            usage();
            return a == "-h" || a == "--help" ? 0 : 2;
        }
    }
    if (root.empty()) {
        usage();
        return 2;
    }
    if (opt.scale != 1.0f) {
        std::fprintf(stderr, "--scale is not supported for evaluation (ground truth is full resolution)\n");
        return 2;
    }

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "frame,width,height,d1_all,d1_valid,density,mae,gpu_total_ms,wall_ms\n";
    }
    if (!save_dir.empty()) fs::create_directories(save_dir);

    double sum_d1 = 0, sum_d1v = 0, sum_density = 0, sum_gpu = 0, sum_wall = 0, sum_agg = 0;
    int n = 0;
    try {
        cso::StereoCamera cam;
        cam.height_above_ground = opt.camera_height;
        std::unique_ptr<cso::Runner> runner;
        for (int i = start; i < start + count; ++i) {
            const fs::path l = fs::path(root) / "image_2" / frameName(i);
            const fs::path r = fs::path(root) / "image_3" / frameName(i);
            const fs::path g = fs::path(root) / gt_dir / frameName(i);
            if (!fs::exists(l)) break;
            if (!calib_root.empty()) {
                char name[32];
                std::snprintf(name, sizeof(name), "%06d.txt", i);
                const cso::StereoCamera next = cso::io::loadKittiCalibration(
                    (fs::path(calib_root) / "calib_cam_to_cam" / name).string(), opt.camera_height);
                const bool changed = next.fx != cam.fx || next.cx != cam.cx || next.cy != cam.cy ||
                                     next.baseline != cam.baseline;
                cam = next;
                if (changed) runner.reset();  // buffers are rebuilt only when the camera really changes
            }
            if (!runner) {
                runner = std::make_unique<cso::Runner>(opt, cam);
            }
            const auto left = cso::io::loadGray(l.string());
            const auto right = cso::io::loadGray(r.string());
            int gw = 0, gh = 0;
            const auto gt = cso::io::loadDisparityKitti(g.string(), gw, gh);
            if (n == 0 && opt.backend == cso::Backend::kGpu) runner->run(left, right);  // warm-up

            const auto res = runner->run(left, right);
            const auto s = cso::io::scoreDisparity(res.disparity, gt);
            sum_d1 += s.d1_all;
            sum_d1v += s.d1_valid;
            sum_density += s.density;
            sum_gpu += res.gpu_times.total;
            sum_agg += res.gpu_times.aggregation;
            sum_wall += res.wall_ms;
            ++n;
            std::printf("%s  %4dx%-4d D1-all %6.2f%%  density %5.1f%%  %s %.2f ms\n", frameName(i).c_str(),
                        left.width, left.height, s.d1_all, s.density,
                        opt.backend == cso::Backend::kGpu ? "GPU" : "wall",
                        opt.backend == cso::Backend::kGpu ? res.gpu_times.total : res.wall_ms);
            if (csv.is_open()) {
                csv << i << ',' << left.width << ',' << left.height << ',' << s.d1_all << ',' << s.d1_valid << ','
                    << s.density << ',' << s.mean_abs_error << ',' << res.gpu_times.total << ',' << res.wall_ms
                    << '\n';
            }
            if (!save_dir.empty()) {
                const std::string stem = (fs::path(save_dir) / frameName(i).substr(0, 9)).string();
                cso::io::saveDisparityColour(stem + "_disparity.png", res.disparity, left.width, left.height,
                                             static_cast<float>(opt.sgm.max_disparity));
                cso::io::saveOccupancy(stem + "_occupancy.png", res.cells, opt.grid);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    if (n == 0) {
        std::fprintf(stderr, "no frames found under %s/image_2\n", root.c_str());
        return 1;
    }
    std::printf("\n%d pairs, backend %s, %d disparities, %d paths\n", n, cso::backendName(opt.backend),
                opt.sgm.max_disparity, opt.sgm.paths);
    std::printf("mean D1-all %.2f%%   D1-valid %.2f%%   density %.1f%%\n", sum_d1 / n, sum_d1v / n, sum_density / n);
    if (opt.backend == cso::Backend::kGpu) {
        std::printf("mean GPU time %.3f ms per pair (%.0f pairs/s), of which SGM aggregation %.3f ms\n", sum_gpu / n,
                    1000.0 * n / sum_gpu, sum_agg / n);
    } else {
        std::printf("mean wall time %.1f ms per pair\n", sum_wall / n);
    }
    return 0;
}
