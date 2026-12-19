// Disparity -> 3D points -> bird's-eye occupancy grid, on the GPU.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "stereo/types.hpp"

namespace cso {

// For every pixel with a valid disparity:
//   Z = fx * B / d,  X = (x - cx) * Z / fx,  Y = (y - cy) * Z / fx
// writes the point (x, y, z, intensity) to `points` (w = -1 for invalid pixels),
// and drops it into the occupancy grid: road-height points vote "free",
// obstacle-height points vote "occupied". Votes use atomicAdd, as many pixels
// can land in the same 10 cm cell.
void launchReprojectAndVote(const float* disparity, const uint8_t* left, int width, int height,
                            const StereoCamera& camera, const OccupancyParams& grid, float4* points,
                            uint32_t* ground_votes, uint32_t* obstacle_votes, cudaStream_t stream);

// Turns vote counts into CellState values, [depth][width] with row 0 nearest the camera.
void launchClassifyCells(const uint32_t* ground_votes, const uint32_t* obstacle_votes, const OccupancyParams& grid,
                         uint8_t* cells, cudaStream_t stream);

}  // namespace cso
