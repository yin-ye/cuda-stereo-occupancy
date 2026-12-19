// Parameters and small helpers shared by the CUDA kernels and the CPU
// reference. The integer parts of the algorithm (census, matching cost, SGM
// aggregation, winner-takes-all) are defined so that GPU and CPU results are
// bit-for-bit identical, which is what the tests check.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define CSO_HD __host__ __device__ __forceinline__
#else
#define CSO_HD inline
#endif

namespace cso {

// Census window: 9 wide x 7 high. 62 neighbours (centre excluded) fit in a
// 64-bit word, so the matching cost is one popcount of an XOR.
constexpr int kCensusW = 9;
constexpr int kCensusH = 7;
constexpr int kCensusRx = kCensusW / 2;
constexpr int kCensusRy = kCensusH / 2;
constexpr int kCensusBits = kCensusW * kCensusH - 1;
// Cost used where the right-image pixel x - d falls outside the image.
constexpr uint8_t kInvalidCost = kCensusBits;

constexpr float kInvalidDisparity = -1.0f;

struct SgmParams {
    int max_disparity = 128;   // 64, 128 or 256 (multiple of 32: one warp covers all of them)
    int p1 = 10;               // penalty for a disparity change of 1 between neighbours
    int p2 = 120;              // penalty for larger jumps
    int paths = 8;             // 4 (horizontal + vertical) or 8 (+ diagonals)
    int uniqueness = 5;        // percent: best cost must beat the runner-up by this much (0 = off)
    bool lr_check = true;      // left-right consistency check
    int lr_max_diff = 1;       // allowed |dL - dR| in pixels
    bool median = true;        // 3x3 median on the final disparity
};

// Pinhole model of the rectified left camera, plus the stereo baseline.
struct StereoCamera {
    float fx = 721.5377f;  // KITTI 2015 defaults (pixels)
    float cx = 609.5593f;
    float cy = 172.854f;
    float baseline = 0.5327f;           // metres between the two cameras
    float height_above_ground = 1.65f;  // metres, KITTI camera mounting height
};

// Bird's-eye occupancy grid in the camera frame: X to the right, Z forward,
// Y down (so height above the road is camera_height - Y).
struct OccupancyParams {
    float x_min = -20.0f;
    float x_max = 20.0f;
    float z_min = 0.0f;
    float z_max = 40.0f;
    float resolution = 0.1f;       // metres per cell
    float ground_tolerance = 0.2f;  // |height| below this counts as road
    float obstacle_min = 0.3f;      // heights in [min, max] count as obstacles
    float obstacle_max = 2.5f;
    int occupied_min_hits = 3;      // points needed before a cell is "occupied"
    float min_disparity = 1.0f;     // ignore points further than fx*B/min_disparity

    int width() const { return static_cast<int>((x_max - x_min) / resolution + 0.5f); }
    int depth() const { return static_cast<int>((z_max - z_min) / resolution + 0.5f); }
};

enum class CellState : uint8_t { kUnknown = 0, kFree = 1, kOccupied = 2 };

CSO_HD int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Census descriptor of pixel (x, y). Bit k is set when neighbour k (raster
// order over the window, centre skipped) is darker than the centre. Borders
// are handled by clamping coordinates.
template <typename Fetch>
CSO_HD uint64_t censusAt(int x, int y, int w, int h, Fetch fetch) {
    const uint8_t c = fetch(x, y);
    uint64_t bits = 0;
    int k = 0;
    for (int dy = -kCensusRy; dy <= kCensusRy; ++dy) {
        for (int dx = -kCensusRx; dx <= kCensusRx; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const uint8_t n = fetch(clampi(x + dx, 0, w - 1), clampi(y + dy, 0, h - 1));
            bits |= static_cast<uint64_t>(n < c) << k;
            ++k;
        }
    }
    return bits;
}

// Parabola through (d-1, c0), (d, c1), (d+1, c2): sub-pixel offset in [-0.5, 0.5].
CSO_HD float subpixelOffset(int c0, int c1, int c2) {
    const int denom = c0 + c2 - 2 * c1;
    if (denom <= 0) return 0.0f;
    const float off = static_cast<float>(c0 - c2) / (2.0f * static_cast<float>(denom));
    return off < -0.5f ? -0.5f : (off > 0.5f ? 0.5f : off);
}

// Shared by the GPU kernel and the CPU reference so both bin points identically.
// Returns false if the point is outside the grid.
CSO_HD bool cellIndex(float X, float Z, const OccupancyParams& g, int grid_w, int grid_d, int& cell) {
    const float fx = (X - g.x_min) / g.resolution;
    const float fz = (Z - g.z_min) / g.resolution;
    if (fx < 0.0f || fz < 0.0f) return false;
    const int ix = static_cast<int>(fx);
    const int iz = static_cast<int>(fz);
    if (ix >= grid_w || iz >= grid_d) return false;
    cell = iz * grid_w + ix;
    return true;
}

}  // namespace cso
