#include "stereo_pipeline.hpp"

#include <stdexcept>

#include "mapping/occupancy.hpp"
#include "stereo/kernels.hpp"

namespace cso {

StereoPipeline::StereoPipeline(int width, int height, const SgmParams& sgm, const StereoCamera& camera,
                               const OccupancyParams& grid)
    : w_(width), h_(height), sgm_(sgm), camera_(camera), grid_(grid) {
    if (w_ <= 0 || h_ <= 0) throw std::invalid_argument("empty image");
    if (sgm_.max_disparity != 64 && sgm_.max_disparity != 128 && sgm_.max_disparity != 256) {
        throw std::invalid_argument("max_disparity must be 64, 128 or 256");
    }
    const size_t n = static_cast<size_t>(w_) * h_;
    const size_t vol = n * sgm_.max_disparity;
    left_.allocate(n);
    right_.allocate(n);
    census_l_.allocate(n);
    census_r_.allocate(n);
    cost_.allocate(vol);
    sum_.allocate(vol);
    disp_raw_.allocate(n);
    disp_.allocate(n);
    disp_right_.allocate(n);
    points_.allocate(n);
    const size_t cells = static_cast<size_t>(grid_.width()) * grid_.depth();
    ground_votes_.allocate(cells);
    obstacle_votes_.allocate(cells);
    cells_.allocate(cells);
}

void StereoPipeline::process(const uint8_t* left, const uint8_t* right) {
    cudaStream_t s = stream_.get();
    const size_t n = static_cast<size_t>(w_) * h_;

    ev_[0].record(s);
    CSO_CUDA_CHECK(cudaMemcpyAsync(left_.get(), left, n, cudaMemcpyHostToDevice, s));
    CSO_CUDA_CHECK(cudaMemcpyAsync(right_.get(), right, n, cudaMemcpyHostToDevice, s));
    ev_[1].record(s);

    launchCensus(left_.get(), w_, h_, census_l_.get(), s);
    launchCensus(right_.get(), w_, h_, census_r_.get(), s);
    ev_[2].record(s);

    launchMatchingCost(census_l_.get(), census_r_.get(), w_, h_, sgm_.max_disparity, cost_.get(), s);
    ev_[3].record(s);

    launchSgmAggregation(cost_.get(), w_, h_, sgm_, sum_.get(), s);
    ev_[4].record(s);

    launchWinnerTakesAll(sum_.get(), w_, h_, sgm_, disp_raw_.get(), s);
    if (sgm_.lr_check) {
        launchRightDisparity(sum_.get(), w_, h_, sgm_.max_disparity, disp_right_.get(), s);
        launchLeftRightCheck(disp_raw_.get(), disp_right_.get(), w_, h_, sgm_.lr_max_diff, s);
    }
    if (sgm_.median) {
        launchMedian3x3(disp_raw_.get(), disp_.get(), w_, h_, s);
    } else {
        CSO_CUDA_CHECK(cudaMemcpyAsync(disp_.get(), disp_raw_.get(), n * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    ev_[5].record(s);

    CSO_CUDA_CHECK(cudaMemsetAsync(ground_votes_.get(), 0, ground_votes_.bytes(), s));
    CSO_CUDA_CHECK(cudaMemsetAsync(obstacle_votes_.get(), 0, obstacle_votes_.bytes(), s));
    launchReprojectAndVote(disp_.get(), left_.get(), w_, h_, camera_, grid_, points_.get(), ground_votes_.get(),
                           obstacle_votes_.get(), s);
    launchClassifyCells(ground_votes_.get(), obstacle_votes_.get(), grid_, cells_.get(), s);
    ev_[6].record(s);

    CSO_CUDA_CHECK(cudaStreamSynchronize(s));
    times_.upload = CudaEvent::elapsedMs(ev_[0], ev_[1]);
    times_.census = CudaEvent::elapsedMs(ev_[1], ev_[2]);
    times_.cost = CudaEvent::elapsedMs(ev_[2], ev_[3]);
    times_.aggregation = CudaEvent::elapsedMs(ev_[3], ev_[4]);
    times_.disparity = CudaEvent::elapsedMs(ev_[4], ev_[5]);
    times_.mapping = CudaEvent::elapsedMs(ev_[5], ev_[6]);
    times_.total = CudaEvent::elapsedMs(ev_[0], ev_[6]);
}

std::vector<float> StereoPipeline::downloadDisparity() const {
    std::vector<float> out(static_cast<size_t>(w_) * h_);
    CSO_CUDA_CHECK(cudaMemcpy(out.data(), disp_.get(), disp_.bytes(), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float4> StereoPipeline::downloadPoints() const {
    std::vector<float4> out(static_cast<size_t>(w_) * h_);
    CSO_CUDA_CHECK(cudaMemcpy(out.data(), points_.get(), points_.bytes(), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<uint8_t> StereoPipeline::downloadOccupancy() const {
    std::vector<uint8_t> out(cells_.size());
    CSO_CUDA_CHECK(cudaMemcpy(out.data(), cells_.get(), cells_.bytes(), cudaMemcpyDeviceToHost));
    return out;
}

}  // namespace cso
