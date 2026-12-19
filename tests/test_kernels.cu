// GPU tests: every stage must match the CPU reference exactly.
// Skipped automatically when no CUDA device is present.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <string>

#include "cpu_reference/cpu_reference.hpp"
#include "mapping/occupancy.hpp"
#include "stereo_pipeline.hpp"
#include "synthetic.hpp"

namespace cso {
namespace {

template <typename T>
std::vector<T> download(const T* dev, size_t n) {
    std::vector<T> host(n);
    CSO_CUDA_CHECK(cudaMemcpy(host.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

struct Case {
    int max_disp;
    int paths;
    int w;
    int h;
};

class StereoGpuTest : public ::testing::TestWithParam<Case> {
protected:
    void SetUp() override {
        if (!cudaDeviceAvailable()) GTEST_SKIP() << "no CUDA device";
    }
};

// Bit-exact comparison of every stage on unrelated random images, which
// exercises arbitrary cost patterns, borders and the uniqueness test.
TEST_P(StereoGpuTest, EveryStageMatchesCpuExactly) {
    const Case c = GetParam();
    const auto pair = test::randomPair(c.w, c.h, 7);
    SgmParams p;
    p.max_disparity = c.max_disp;
    p.paths = c.paths;
    OccupancyParams grid;
    StereoCamera cam;
    StereoPipeline gpu(c.w, c.h, p, cam, grid);
    gpu.process(pair.left.data(), pair.right.data());

    const size_t n = static_cast<size_t>(c.w) * c.h;
    const auto cl = ref::census(pair.left.data(), c.w, c.h);
    const auto cr = ref::census(pair.right.data(), c.w, c.h);
    EXPECT_EQ(download(gpu.censusLeft(), n), cl);

    const auto cost = ref::matchingCost(cl, cr, c.w, c.h, c.max_disp);
    EXPECT_EQ(download(gpu.costVolume(), cost.size()), cost);

    const auto sum = ref::aggregate(cost, c.w, c.h, p);
    const auto gpu_sum = download(gpu.aggregatedVolume(), sum.size());
    size_t first_diff = sum.size();
    for (size_t i = 0; i < sum.size(); ++i) {
        if (sum[i] != gpu_sum[i]) {
            first_diff = i;
            break;
        }
    }
    ASSERT_EQ(first_diff, sum.size()) << "aggregated cost differs at pixel " << first_diff / c.max_disp << ", d "
                                      << first_diff % c.max_disp << ": cpu " << sum[first_diff] << " gpu "
                                      << gpu_sum[first_diff];

    const auto disp = ref::computeDisparity(pair.left.data(), pair.right.data(), c.w, c.h, p);
    const auto gpu_disp = gpu.downloadDisparity();
    ASSERT_EQ(gpu_disp.size(), disp.size());
    for (size_t i = 0; i < n; ++i) {
        ASSERT_EQ(std::memcmp(&gpu_disp[i], &disp[i], sizeof(float)), 0)
            << "pixel " << i << ": gpu " << gpu_disp[i] << " cpu " << disp[i];
    }

    const auto occ = ref::occupancy(disp, c.w, c.h, cam, grid);
    EXPECT_EQ(gpu.downloadOccupancy(), occ.cells);
}

INSTANTIATE_TEST_SUITE_P(Configs, StereoGpuTest,
                         ::testing::Values(Case{64, 4, 96, 48}, Case{64, 8, 131, 57},  // odd sizes
                                           Case{128, 8, 200, 64}, Case{256, 8, 300, 40}),
                         [](const ::testing::TestParamInfo<Case>& info) {
                             const Case& c = info.param;
                             return "D" + std::to_string(c.max_disp) + "_paths" + std::to_string(c.paths) + "_" +
                                    std::to_string(c.w) + "x" + std::to_string(c.h);
                         });

TEST(StereoGpu, RecoversShiftedPlane) {
    if (!cudaDeviceAvailable()) GTEST_SKIP() << "no CUDA device";
    const int d = 23;
    const auto pair = test::shiftedPlane(320, 96, d, 5);
    SgmParams p;
    StereoPipeline gpu(pair.w, pair.h, p, StereoCamera{}, OccupancyParams{});
    gpu.process(pair.left.data(), pair.right.data());
    const auto disp = gpu.downloadDisparity();
    int good = 0, total = 0;
    for (int y = 4; y < pair.h - 4; ++y) {
        for (int x = d + 8; x < pair.w - 8; ++x) {
            ++total;
            const float v = disp[static_cast<size_t>(y) * pair.w + x];
            if (v >= 0 && std::fabs(v - d) < 0.5f) ++good;
        }
    }
    EXPECT_GT(good, total * 98 / 100) << good << " of " << total;
}

TEST(StereoGpu, OccupancyFromKnownPlaneMatchesCpu) {
    if (!cudaDeviceAvailable()) GTEST_SKIP() << "no CUDA device";
    // A road-like disparity ramp: disparity grows towards the bottom of the image.
    const int w = 400, h = 150;
    StereoCamera cam;
    cam.fx = 400.0f;
    cam.cx = 200.0f;
    cam.cy = 60.0f;
    cam.baseline = 0.5f;
    std::vector<float> disp(static_cast<size_t>(w) * h, kInvalidDisparity);
    for (int y = 61; y < h; ++y) {
        for (int x = 0; x < w; ++x) disp[static_cast<size_t>(y) * w + x] = (y - 60) * cam.baseline / 1.65f;
    }
    OccupancyParams grid;
    const auto cpu = ref::occupancy(disp, w, h, cam, grid);

    // Feed the same disparity straight into the mapping kernels.
    DeviceBuffer<float> d_disp(disp.size());
    DeviceBuffer<uint8_t> d_left(disp.size());
    DeviceBuffer<float4> d_pts(disp.size());
    const size_t cells = static_cast<size_t>(grid.width()) * grid.depth();
    DeviceBuffer<uint32_t> g(cells), o(cells);
    DeviceBuffer<uint8_t> out(cells);
    CSO_CUDA_CHECK(cudaMemcpy(d_disp.get(), disp.data(), disp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CSO_CUDA_CHECK(cudaMemset(d_left.get(), 128, d_left.bytes()));
    CSO_CUDA_CHECK(cudaMemset(g.get(), 0, g.bytes()));
    CSO_CUDA_CHECK(cudaMemset(o.get(), 0, o.bytes()));
    launchReprojectAndVote(d_disp.get(), d_left.get(), w, h, cam, grid, d_pts.get(), g.get(), o.get(), nullptr);
    launchClassifyCells(g.get(), o.get(), grid, out.get(), nullptr);
    CSO_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(download(g.get(), cells), cpu.ground_votes);
    EXPECT_EQ(download(o.get(), cells), cpu.obstacle_votes);
    EXPECT_EQ(download(out.get(), cells), cpu.cells);
    // A flat road seen from 1.65 m should be almost entirely "free".
    size_t free_cells = 0;
    for (uint8_t s : cpu.cells) free_cells += s == static_cast<uint8_t>(CellState::kFree);
    EXPECT_GT(free_cells, 100u);
}

}  // namespace
}  // namespace cso
