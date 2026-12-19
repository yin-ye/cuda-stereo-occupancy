// Single-threaded C++ implementation of every stage, written for clarity.
// Integer stages and the float maths are defined identically to the CUDA
// kernels, so the GPU results must match these exactly (see tests/).
#pragma once

#include <cstdint>
#include <vector>

#include "stereo/types.hpp"

namespace cso::ref {

std::vector<uint64_t> census(const uint8_t* image, int w, int h);

std::vector<uint8_t> matchingCost(const std::vector<uint64_t>& census_left, const std::vector<uint64_t>& census_right,
                                  int w, int h, int max_disparity);

std::vector<uint16_t> aggregate(const std::vector<uint8_t>& cost, int w, int h, const SgmParams& params);

std::vector<float> winnerTakesAll(const std::vector<uint16_t>& sum, int w, int h, const SgmParams& params);

std::vector<int16_t> rightDisparity(const std::vector<uint16_t>& sum, int w, int h, int max_disparity);

void leftRightCheck(std::vector<float>& disparity, const std::vector<int16_t>& disparity_right, int w, int h,
                    int max_diff);

std::vector<float> median3x3(const std::vector<float>& in, int w, int h);

// The whole chain, census to median.
std::vector<float> computeDisparity(const uint8_t* left, const uint8_t* right, int w, int h, const SgmParams& params);

struct OccupancyResult {
    std::vector<uint32_t> ground_votes;
    std::vector<uint32_t> obstacle_votes;
    std::vector<uint8_t> cells;
};

OccupancyResult occupancy(const std::vector<float>& disparity, int w, int h, const StereoCamera& camera,
                          const OccupancyParams& grid);

}  // namespace cso::ref
