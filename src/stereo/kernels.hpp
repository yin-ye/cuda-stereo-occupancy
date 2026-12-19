// Host-side launchers for the stereo kernels. All are asynchronous.
//
// Memory layouts (W x H image, D disparities):
//   census      uint64  [H][W]
//   cost        uint8   [H][W][D]   (D contiguous: one warp reads a pixel's costs in one go)
//   aggregated  uint16  [H][W][D]
//   disparity   float   [H][W]      (kInvalidDisparity where rejected)
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "stereo/types.hpp"

namespace cso {

void launchCensus(const uint8_t* image, int width, int height, uint64_t* census, cudaStream_t stream);

void launchMatchingCost(const uint64_t* census_left, const uint64_t* census_right, int width, int height,
                        int max_disparity, uint8_t* cost, cudaStream_t stream);

// Sums the SGM path costs over 4 or 8 directions into `aggregated`.
// Directions run one after another on `stream`, each adding into the sum.
void launchSgmAggregation(const uint8_t* cost, int width, int height, const SgmParams& params,
                          uint16_t* aggregated, cudaStream_t stream);

// Winner-takes-all with uniqueness test and parabola sub-pixel refinement.
void launchWinnerTakesAll(const uint16_t* aggregated, int width, int height, const SgmParams& params,
                          float* disparity, cudaStream_t stream);

// Integer disparity of the right image, read from the same aggregated volume:
// dR(x) = argmin_d S(x + d, d).
void launchRightDisparity(const uint16_t* aggregated, int width, int height, int max_disparity,
                          int16_t* disparity_right, cudaStream_t stream);

void launchLeftRightCheck(float* disparity, const int16_t* disparity_right, int width, int height, int max_diff,
                          cudaStream_t stream);

void launchMedian3x3(const float* in, float* out, int width, int height, cudaStream_t stream);

}  // namespace cso
