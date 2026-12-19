// CPU reference and shared-maths tests. No GPU needed, so these run in CI.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "cpu_reference/cpu_reference.hpp"
#include "io/io.hpp"
#include "synthetic.hpp"

namespace cso {
namespace {

TEST(Census, FlatImageHasNoDarkerNeighbours) {
    std::vector<uint8_t> img(20 * 12, 77);
    for (uint64_t c : ref::census(img.data(), 20, 12)) EXPECT_EQ(c, 0u);
}

TEST(Census, SingleDarkNeighbourSetsItsBit) {
    const int w = 20, h = 12;
    std::vector<uint8_t> img(static_cast<size_t>(w) * h, 100);
    img[5 * w + 10] = 50;  // dark pixel at (10, 5)
    const auto c = ref::census(img.data(), w, h);
    // Seen from centre (9, 5) it is at dx = +1, dy = 0: after 3 full rows of 9,
    // then dx = -4..-1 (4 bits); the centre itself has no bit, so dx = +1 is bit 31.
    const int bit = 3 * kCensusW + kCensusRx + 1 - 1;
    EXPECT_EQ(c[5 * w + 9], 1ull << bit);
}

TEST(MatchingCost, IdenticalImagesCostZeroAtDisparityZero) {
    const auto img = test::texture(48, 24, 1);
    const auto c = ref::census(img.data(), 48, 24);
    const auto cost = ref::matchingCost(c, c, 48, 24, 64);
    for (size_t p = 0; p < 48 * 24; ++p) EXPECT_EQ(cost[p * 64], 0);
    EXPECT_EQ(cost[(5 * 48 + 3) * 64 + 10], kInvalidCost);  // x - d < 0
}

TEST(Subpixel, ParabolaVertex) {
    EXPECT_FLOAT_EQ(subpixelOffset(10, 0, 10), 0.0f);
    EXPECT_FLOAT_EQ(subpixelOffset(4, 0, 12), -0.25f);  // vertex leans towards the cheaper side
    EXPECT_FLOAT_EQ(subpixelOffset(5, 5, 5), 0.0f);     // flat: no refinement
}

TEST(Sgm, RecoversShiftedPlane) {
    const int d = 17;
    const auto pair = test::shiftedPlane(160, 64, d, 3);
    SgmParams p;
    p.max_disparity = 64;
    const auto disp = ref::computeDisparity(pair.left.data(), pair.right.data(), pair.w, pair.h, p);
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

TEST(LeftRightCheck, RejectsInconsistentPixels) {
    const int w = 8, h = 1;
    std::vector<float> disp = {kInvalidDisparity, 1, 2, 2, 2, 2, 2, 2};
    std::vector<int16_t> right = {2, 2, 2, 7, 2, 2, 2, 2};  // right(3) disagrees with left(5)
    ref::leftRightCheck(disp, right, w, h, 1);
    EXPECT_FLOAT_EQ(disp[1], 1.0f);  // xr = 0, right says 2: |1-2| = 1 is allowed
    EXPECT_FLOAT_EQ(disp[5], kInvalidDisparity);
    EXPECT_FLOAT_EQ(disp[6], 2.0f);
}

TEST(Median, IgnoresInvalidNeighbours) {
    const int w = 3, h = 3;
    std::vector<float> in = {1, 1, kInvalidDisparity, 1, 9, kInvalidDisparity, 1, 1, kInvalidDisparity};
    const auto out = ref::median3x3(in, w, h);
    EXPECT_FLOAT_EQ(out[4], 1.0f);  // the outlier 9 is removed
    EXPECT_FLOAT_EQ(out[2], kInvalidDisparity);
}

TEST(Occupancy, PointLandsInExpectedCell) {
    // One valid pixel straight ahead at the camera's height: X = 0, Y = 0, Z = fx*B/d.
    StereoCamera cam;
    cam.fx = 100.0f;
    cam.cx = 5.0f;
    cam.cy = 5.0f;
    cam.baseline = 0.5f;
    cam.height_above_ground = 1.0f;  // so Y = 0 is 1 m above the road: an obstacle
    OccupancyParams g;
    g.occupied_min_hits = 1;
    std::vector<float> disp(11 * 11, kInvalidDisparity);
    disp[5 * 11 + 5] = 5.0f;  // Z = 100 * 0.5 / 5 = 10 m
    const auto r = ref::occupancy(disp, 11, 11, cam, g);
    const int ix = static_cast<int>((0.0f - g.x_min) / g.resolution);
    const int iz = static_cast<int>((10.0f - g.z_min) / g.resolution);
    EXPECT_EQ(r.obstacle_votes[static_cast<size_t>(iz) * g.width() + ix], 1u);
    EXPECT_EQ(r.cells[static_cast<size_t>(iz) * g.width() + ix], static_cast<uint8_t>(CellState::kOccupied));
}

TEST(Calibration, ParsesKittiCamToCam) {
    const auto path = std::filesystem::temp_directory_path() / "cso_calib_test.txt";
    {
        std::ofstream f(path);
        f << "calib_time: 09-Jan-2012 13:57:47\n"
             "P_rect_02: 7.215377e+02 0.000000e+00 6.095593e+02 4.485728e+01 0.000000e+00 7.215377e+02 "
             "1.728540e+02 2.163791e-01 0.000000e+00 0.000000e+00 1.000000e+00 2.745884e-03\n"
             "P_rect_03: 7.215377e+02 0.000000e+00 6.095593e+02 -3.395242e+02 0.000000e+00 7.215377e+02 "
             "1.728540e+02 2.199936e+00 0.000000e+00 0.000000e+00 1.000000e+00 2.729905e-03\n";
    }
    const StereoCamera cam = io::loadKittiCalibration(path.string());
    EXPECT_NEAR(cam.fx, 721.5377f, 1e-3f);
    EXPECT_NEAR(cam.cx, 609.5593f, 1e-3f);
    EXPECT_NEAR(cam.cy, 172.854f, 1e-3f);
    EXPECT_NEAR(cam.baseline, 0.5327f, 1e-3f);
    std::filesystem::remove(path);
}

TEST(Score, KittiD1Rule) {
    // gt 100: error 4 is < 5% (fine); gt 10: error 4 is > 3 px and > 5% (bad); missing estimate is bad.
    const std::vector<float> gt = {100, 10, 50, kInvalidDisparity};
    const std::vector<float> est = {104, 14, kInvalidDisparity, 3};
    const auto s = io::scoreDisparity(est, gt);
    EXPECT_EQ(s.gt_pixels, 3);
    EXPECT_NEAR(s.d1_all, 200.0 / 3.0, 1e-9);
    EXPECT_NEAR(s.d1_valid, 50.0, 1e-9);
    EXPECT_NEAR(s.density, 200.0 / 3.0, 1e-9);
}

}  // namespace
}  // namespace cso
