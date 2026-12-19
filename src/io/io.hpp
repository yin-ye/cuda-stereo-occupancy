// Image, point-cloud and calibration I/O, plus KITTI-style evaluation.
// Kept separate from the CUDA code so the core library has no OpenCV dependency.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "stereo/types.hpp"

namespace cso::io {

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels;
};

// Loads any image OpenCV can read as 8-bit grayscale; `scale` < 1 downsamples.
GrayImage loadGray(const std::string& path, float scale = 1.0f);

// Colour-mapped disparity (turbo); invalid pixels are black.
void saveDisparityColour(const std::string& path, const std::vector<float>& disparity, int w, int h,
                         float max_disparity);

// KITTI format: uint16 PNG, value = disparity * 256, 0 = invalid.
void saveDisparityKitti(const std::string& path, const std::vector<float>& disparity, int w, int h);
std::vector<float> loadDisparityKitti(const std::string& path, int& w, int& h);

// Bird's-eye occupancy picture with range rings every 10 m and the camera marked.
void saveOccupancy(const std::string& path, const std::vector<uint8_t>& cells, const OccupancyParams& grid);

// ASCII PLY of the valid points (x, y, z + grey colour). Points are float4 (x, y, z, intensity or -1).
void savePly(const std::string& path, const std::vector<float>& xyzi);

// Reads P_rect_02 / P_rect_03 (KITTI raw / scene flow) or P2 / P3 (KITTI odometry).
StereoCamera loadKittiCalibration(const std::string& path, float camera_height = 1.65f);

struct DisparityScore {
    double d1_all = 0.0;    // % of ground-truth pixels that are wrong or missing (KITTI "D1")
    double d1_valid = 0.0;  // % wrong among pixels we produced a disparity for
    double density = 0.0;   // % of ground-truth pixels we produced a disparity for
    double mean_abs_error = 0.0;
    long gt_pixels = 0;
};

// KITTI D1 rule: an estimate is wrong if |error| > 3 px and > 5% of the true disparity.
DisparityScore scoreDisparity(const std::vector<float>& estimate, const std::vector<float>& ground_truth);

}  // namespace cso::io
