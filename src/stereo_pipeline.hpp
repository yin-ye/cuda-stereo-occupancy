// Owns every device buffer and runs the full chain for one stereo pair:
//
//   upload -> census (L, R) -> matching cost -> SGM aggregation ->
//   WTA + right disparity + LR check + median -> 3D points + occupancy grid
//
// Buffers are allocated once for a fixed image size and reused for every pair.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "common/cuda_check.hpp"
#include "stereo/types.hpp"

namespace cso {

struct StageTimes {  // milliseconds of GPU time, from CUDA events
    float upload = 0;
    float census = 0;
    float cost = 0;
    float aggregation = 0;
    float disparity = 0;  // WTA, right disparity, LR check, median
    float mapping = 0;    // reprojection + occupancy
    float total = 0;
};

class StereoPipeline {
public:
    StereoPipeline(int width, int height, const SgmParams& sgm, const StereoCamera& camera,
                   const OccupancyParams& grid);

    // Runs everything on 8-bit grayscale images (row-major, no padding) and
    // waits for the result.
    void process(const uint8_t* left, const uint8_t* right);

    std::vector<float> downloadDisparity() const;
    std::vector<float4> downloadPoints() const;
    std::vector<uint8_t> downloadOccupancy() const;
    const StageTimes& times() const { return times_; }

    int width() const { return w_; }
    int height() const { return h_; }
    const SgmParams& sgmParams() const { return sgm_; }
    const OccupancyParams& gridParams() const { return grid_; }

    // Device pointers, for tests that check intermediate stages.
    const uint64_t* censusLeft() const { return census_l_.get(); }
    const uint8_t* costVolume() const { return cost_.get(); }
    const uint16_t* aggregatedVolume() const { return sum_.get(); }

private:
    int w_;
    int h_;
    SgmParams sgm_;
    StereoCamera camera_;
    OccupancyParams grid_;
    CudaStream stream_;
    CudaEvent ev_[7];
    StageTimes times_;

    DeviceBuffer<uint8_t> left_;
    DeviceBuffer<uint8_t> right_;
    DeviceBuffer<uint64_t> census_l_;
    DeviceBuffer<uint64_t> census_r_;
    DeviceBuffer<uint8_t> cost_;
    DeviceBuffer<uint16_t> sum_;
    DeviceBuffer<float> disp_raw_;
    DeviceBuffer<float> disp_;
    DeviceBuffer<int16_t> disp_right_;
    DeviceBuffer<float4> points_;
    DeviceBuffer<uint32_t> ground_votes_;
    DeviceBuffer<uint32_t> obstacle_votes_;
    DeviceBuffer<uint8_t> cells_;
};

}  // namespace cso
