#include "mapping/occupancy.hpp"

#include "common/cuda_check.hpp"

namespace cso {
namespace {

__global__ void reprojectAndVoteKernel(const float* __restrict__ disp, const uint8_t* __restrict__ left, int w, int h,
                                       StereoCamera cam, OccupancyParams g, int grid_w, int grid_d,
                                       float4* __restrict__ points, uint32_t* ground, uint32_t* obstacle) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int i = y * w + x;
    const float d = disp[i];
    if (d < g.min_disparity) {
        points[i] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        return;
    }
    const float Z = cam.fx * cam.baseline / d;
    const float X = (static_cast<float>(x) - cam.cx) * Z / cam.fx;
    const float Y = (static_cast<float>(y) - cam.cy) * Z / cam.fx;
    points[i] = make_float4(X, Y, Z, static_cast<float>(left[i]));

    int cell = 0;
    if (!cellIndex(X, Z, g, grid_w, grid_d, cell)) return;
    const float height = cam.height_above_ground - Y;  // camera Y axis points down
    if (fabsf(height) <= g.ground_tolerance) {
        atomicAdd(&ground[cell], 1u);
    } else if (height >= g.obstacle_min && height <= g.obstacle_max) {
        atomicAdd(&obstacle[cell], 1u);
    }
}

__global__ void classifyKernel(const uint32_t* __restrict__ ground, const uint32_t* __restrict__ obstacle, int cells,
                               int min_hits, uint8_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    CellState s = CellState::kUnknown;
    if (obstacle[i] >= static_cast<uint32_t>(min_hits)) {
        s = CellState::kOccupied;
    } else if (ground[i] > 0) {
        s = CellState::kFree;
    }
    out[i] = static_cast<uint8_t>(s);
}

}  // namespace

void launchReprojectAndVote(const float* disparity, const uint8_t* left, int width, int height,
                            const StereoCamera& camera, const OccupancyParams& grid, float4* points,
                            uint32_t* ground_votes, uint32_t* obstacle_votes, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 blocks((width + 31) / 32, (height + 7) / 8);
    reprojectAndVoteKernel<<<blocks, block, 0, stream>>>(disparity, left, width, height, camera, grid, grid.width(),
                                                         grid.depth(), points, ground_votes, obstacle_votes);
    CSO_CUDA_CHECK_LAUNCH();
}

void launchClassifyCells(const uint32_t* ground_votes, const uint32_t* obstacle_votes, const OccupancyParams& grid,
                         uint8_t* cells, cudaStream_t stream) {
    const int n = grid.width() * grid.depth();
    classifyKernel<<<(n + 255) / 256, 256, 0, stream>>>(ground_votes, obstacle_votes, n, grid.occupied_min_hits,
                                                       cells);
    CSO_CUDA_CHECK_LAUNCH();
}

}  // namespace cso
