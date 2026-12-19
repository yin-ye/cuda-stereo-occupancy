// Command-line handling shared by the two apps.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

#include "stereo/types.hpp"

namespace cso {

enum class Backend { kGpu, kCpu, kOpenCv };

struct CommonOptions {
    SgmParams sgm;
    OccupancyParams grid;
    Backend backend = Backend::kGpu;
    float scale = 1.0f;
    float camera_height = 1.65f;
};

inline const char* kCommonHelp =
    "  --backend gpu|cpu|opencv  gpu (default), the C++ reference, or OpenCV StereoSGBM\n"
    "  --max-disp N              64, 128 (default) or 256\n"
    "  --paths 4|8               SGM directions (default 8)\n"
    "  --p1 N --p2 N             SGM penalties (default 10, 120)\n"
    "  --uniqueness N            percent margin over the runner-up (default 5, 0 = off)\n"
    "  --no-lr                   skip the left-right consistency check\n"
    "  --no-median               skip the 3x3 median filter\n"
    "  --scale X                 resize inputs first (e.g. 0.5); intrinsics are scaled too\n"
    "  --camera-height M         camera height above the road (default 1.65, KITTI)\n"
    "  --grid-range M            occupancy grid reaches M metres forward and +/- M/2 sideways (default 40)\n"
    "  --cell M                  occupancy cell size in metres (default 0.1)\n";

// Returns true if argv[i] was a common option (and advances i past its value).
inline bool parseCommon(int argc, char** argv, int& i, CommonOptions& o) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", a.c_str());
            std::exit(2);
        }
        return argv[++i];
    };
    if (a == "--backend") {
        const std::string b = value();
        o.backend = b == "cpu" ? Backend::kCpu : b == "opencv" ? Backend::kOpenCv : Backend::kGpu;
        if (b != "cpu" && b != "opencv" && b != "gpu") {
            std::fprintf(stderr, "unknown backend %s\n", b.c_str());
            std::exit(2);
        }
    } else if (a == "--max-disp") {
        o.sgm.max_disparity = std::stoi(value());
    } else if (a == "--paths") {
        o.sgm.paths = std::stoi(value());
    } else if (a == "--p1") {
        o.sgm.p1 = std::stoi(value());
    } else if (a == "--p2") {
        o.sgm.p2 = std::stoi(value());
    } else if (a == "--uniqueness") {
        o.sgm.uniqueness = std::stoi(value());
    } else if (a == "--no-lr") {
        o.sgm.lr_check = false;
    } else if (a == "--no-median") {
        o.sgm.median = false;
    } else if (a == "--scale") {
        o.scale = std::stof(value());
    } else if (a == "--camera-height") {
        o.camera_height = std::stof(value());
    } else if (a == "--grid-range") {
        const float r = std::stof(value());
        o.grid.z_max = r;
        o.grid.x_min = -r / 2;
        o.grid.x_max = r / 2;
    } else if (a == "--cell") {
        o.grid.resolution = std::stof(value());
    } else {
        return false;
    }
    return true;
}

inline const char* backendName(Backend b) {
    return b == Backend::kGpu ? "GPU (CUDA)" : b == Backend::kCpu ? "CPU reference" : "OpenCV StereoSGBM (CPU)";
}

}  // namespace cso
