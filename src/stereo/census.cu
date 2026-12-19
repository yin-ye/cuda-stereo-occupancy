// Census transform (9x7) and Hamming matching cost.
#include "common/cuda_check.hpp"
#include "stereo/kernels.hpp"

namespace cso {
namespace {

constexpr int kBx = 32;
constexpr int kBy = 8;
constexpr int kTileW = kBx + 2 * kCensusRx;
constexpr int kTileH = kBy + 2 * kCensusRy;

// Each block stages its pixels plus a 4/3-pixel apron in shared memory, so
// every input byte is read from global memory once per block rather than up to
// 63 times (once per window that covers it).
__global__ void censusKernel(const uint8_t* __restrict__ image, int w, int h, uint64_t* __restrict__ census) {
    __shared__ uint8_t tile[kTileH][kTileW];
    const int bx0 = blockIdx.x * kBx - kCensusRx;
    const int by0 = blockIdx.y * kBy - kCensusRy;
    const int tid = threadIdx.y * kBx + threadIdx.x;
    for (int i = tid; i < kTileW * kTileH; i += kBx * kBy) {
        const int tx = i % kTileW;
        const int ty = i / kTileW;
        const int gx = clampi(bx0 + tx, 0, w - 1);
        const int gy = clampi(by0 + ty, 0, h - 1);
        tile[ty][tx] = image[gy * w + gx];
    }
    __syncthreads();

    const int x = blockIdx.x * kBx + threadIdx.x;
    const int y = blockIdx.y * kBy + threadIdx.y;
    if (x >= w || y >= h) return;
    // censusAt clamps to the image; clamped coordinates always land inside
    // this block's tile, and the tile itself was filled with clamped pixels.
    auto fetch = [&](int gx, int gy) { return tile[gy - by0][gx - bx0]; };
    census[y * w + x] = censusAt(x, y, w, h, fetch);
}

// One thread per (pixel, group of 4 disparities): each thread writes one
// 32-bit word, so a warp writes 128 contiguous bytes.
__global__ void matchingCostKernel(const uint64_t* __restrict__ cl, const uint64_t* __restrict__ cr, int w, int h,
                                   int max_disp, uint32_t* __restrict__ cost4) {
    const int groups = max_disp / 4;
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(w) * h * groups;
    if (idx >= total) return;
    const int g = static_cast<int>(idx % groups);
    const int pixel = static_cast<int>(idx / groups);
    const int x = pixel % w;
    const uint64_t left = cl[pixel];
    uint32_t packed = 0;
    for (int k = 0; k < 4; ++k) {
        const int d = g * 4 + k;
        uint32_t c = kInvalidCost;
        if (x - d >= 0) {
            c = static_cast<uint32_t>(__popcll(left ^ cr[pixel - d]));
        }
        packed |= c << (8 * k);
    }
    cost4[idx] = packed;
}

}  // namespace

void launchCensus(const uint8_t* image, int width, int height, uint64_t* census, cudaStream_t stream) {
    const dim3 block(kBx, kBy);
    const dim3 grid((width + kBx - 1) / kBx, (height + kBy - 1) / kBy);
    censusKernel<<<grid, block, 0, stream>>>(image, width, height, census);
    CSO_CUDA_CHECK_LAUNCH();
}

void launchMatchingCost(const uint64_t* census_left, const uint64_t* census_right, int width, int height,
                        int max_disparity, uint8_t* cost, cudaStream_t stream) {
    const long long total = static_cast<long long>(width) * height * (max_disparity / 4);
    const int threads = 256;
    const auto blocks = static_cast<unsigned>((total + threads - 1) / threads);
    matchingCostKernel<<<blocks, threads, 0, stream>>>(census_left, census_right, width, height, max_disparity,
                                                       reinterpret_cast<uint32_t*>(cost));
    CSO_CUDA_CHECK_LAUNCH();
}

}  // namespace cso
