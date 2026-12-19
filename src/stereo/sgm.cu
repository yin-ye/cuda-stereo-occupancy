// Semi-Global Matching cost aggregation.
//
// For each path direction r, SGM computes, pixel by pixel along the path:
//
//   L_r(p, d) = C(p, d) + min( L_r(p-r, d),
//                              L_r(p-r, d-1) + P1,
//                              L_r(p-r, d+1) + P1,
//                              min_k L_r(p-r, k) + P2 )  -  min_k L_r(p-r, k)
//
// and the final cost is S(p, d) = sum over directions of L_r(p, d).
//
// GPU mapping (after Hernandez-Juarez et al., 2016):
//   * one warp walks one path, e.g. one image row for the left-to-right pass;
//   * the warp's 32 lanes split the D disparities, D/32 each, in registers;
//   * the d-1 / d+1 neighbours at lane boundaries come from warp shuffles;
//   * min_k is a 5-step shuffle reduction, so no shared memory or __syncthreads.
// A pixel's D costs are contiguous, so every step is one coalesced load.
#include <climits>

#include "common/cuda_check.hpp"
#include "stereo/kernels.hpp"

namespace cso {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarpsPerBlock = 8;

__device__ __forceinline__ int warpMin(int v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = min(v, __shfl_xor_sync(kFullMask, v, offset));
    }
    return v;
}

// Loads DPT consecutive uint8 costs with a single vector load.
template <int DPT>
__device__ __forceinline__ void loadCosts(const uint8_t* p, int (&c)[DPT]) {
    if constexpr (DPT == 2) {
        const uint16_t v = *reinterpret_cast<const uint16_t*>(p);
        c[0] = v & 0xff;
        c[1] = v >> 8;
    } else if constexpr (DPT == 4) {
        const uint32_t v = *reinterpret_cast<const uint32_t*>(p);
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = (v >> (8 * k)) & 0xff;
    } else {
        static_assert(DPT == 8, "max_disparity must be 64, 128 or 256");
        const uint2 v = *reinterpret_cast<const uint2*>(p);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            c[k] = (v.x >> (8 * k)) & 0xff;
            c[k + 4] = (v.y >> (8 * k)) & 0xff;
        }
    }
}

// Adds (or, on the first pass, stores) DPT uint16 values with one vector access.
template <int DPT, bool kInit>
__device__ __forceinline__ void accumulate(uint16_t* p, const int (&l)[DPT]) {
    uint16_t tmp[DPT];
    if constexpr (!kInit) {
        if constexpr (DPT == 2) {
            *reinterpret_cast<uint32_t*>(tmp) = *reinterpret_cast<const uint32_t*>(p);
        } else if constexpr (DPT == 4) {
            *reinterpret_cast<uint2*>(tmp) = *reinterpret_cast<const uint2*>(p);
        } else {
            *reinterpret_cast<uint4*>(tmp) = *reinterpret_cast<const uint4*>(p);
        }
    }
#pragma unroll
    for (int k = 0; k < DPT; ++k) {
        tmp[k] = static_cast<uint16_t>((kInit ? 0 : tmp[k]) + l[k]);
    }
    if constexpr (DPT == 2) {
        *reinterpret_cast<uint32_t*>(p) = *reinterpret_cast<const uint32_t*>(tmp);
    } else if constexpr (DPT == 4) {
        *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(tmp);
    } else {
        *reinterpret_cast<uint4*>(p) = *reinterpret_cast<const uint4*>(tmp);
    }
}

// Number of independent paths for a direction, and where path `i` starts.
template <int DX, int DY>
__host__ __device__ int pathCount(int w, int h) {
    if (DY == 0) return h;          // one path per row
    if (DX == 0) return w;          // one path per column
    return w + h - 1;               // diagonals start on a row and a column
}

template <int DX, int DY>
__device__ void pathStart(int i, int w, int h, int& x, int& y) {
    if (DY == 0) {
        x = DX > 0 ? 0 : w - 1;
        y = i;
    } else if (DX == 0) {
        x = i;
        y = DY > 0 ? 0 : h - 1;
    } else if (i < w) {  // start on the first (or last) row
        x = DX > 0 ? i : w - 1 - i;
        y = DY > 0 ? 0 : h - 1;
    } else {  // start on the first (or last) column, skipping the shared corner
        const int k = i - w + 1;
        x = DX > 0 ? 0 : w - 1;
        y = DY > 0 ? k : h - 1 - k;
    }
}

template <int D, int DX, int DY, bool kInit>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    sgmPathKernel(const uint8_t* __restrict__ cost, uint16_t* __restrict__ sum, int w, int h, int p1, int p2) {
    constexpr int DPT = D / 32;
    const int path = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (path >= pathCount<DX, DY>(w, h)) return;  // whole warp exits together

    int x = 0;
    int y = 0;
    pathStart<DX, DY>(path, w, h, x, y);

    int prev[DPT];
    int prev_min = 0;
    bool first = true;
    while (x >= 0 && x < w && y >= 0 && y < h) {
        const size_t base = (static_cast<size_t>(y) * w + x) * D + lane * DPT;
        int c[DPT];
        loadCosts<DPT>(cost + base, c);

        int l[DPT];
        if (first) {
#pragma unroll
            for (int k = 0; k < DPT; ++k) l[k] = c[k];
            first = false;
        } else {
            // Neighbouring disparities owned by the lanes either side.
            const int big = INT_MAX / 2;
            int left = __shfl_up_sync(kFullMask, prev[DPT - 1], 1);
            int right = __shfl_down_sync(kFullMask, prev[0], 1);
            if (lane == 0) left = big;
            if (lane == 31) right = big;
            const int jump = prev_min + p2;
#pragma unroll
            for (int k = 0; k < DPT; ++k) {
                const int dm1 = k == 0 ? left : prev[k - 1];
                const int dp1 = k == DPT - 1 ? right : prev[k + 1];
                const int best = min(min(prev[k], jump), min(dm1, dp1) + p1);
                l[k] = c[k] + best - prev_min;
            }
        }

        int local_min = l[0];
#pragma unroll
        for (int k = 1; k < DPT; ++k) local_min = min(local_min, l[k]);
        prev_min = warpMin(local_min);
#pragma unroll
        for (int k = 0; k < DPT; ++k) prev[k] = l[k];

        accumulate<DPT, kInit>(sum + base, l);
        x += DX;
        y += DY;
    }
}

template <int D, int DX, int DY, bool kInit>
void launchPath(const uint8_t* cost, uint16_t* sum, int w, int h, const SgmParams& p, cudaStream_t stream) {
    const int paths = pathCount<DX, DY>(w, h);
    const int blocks = (paths + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sgmPathKernel<D, DX, DY, kInit><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(cost, sum, w, h, p.p1, p.p2);
    CSO_CUDA_CHECK_LAUNCH();
}

template <int D>
void aggregate(const uint8_t* cost, int w, int h, const SgmParams& p, uint16_t* sum, cudaStream_t stream) {
    // The first pass stores instead of adding, which saves clearing the buffer.
    launchPath<D, 1, 0, true>(cost, sum, w, h, p, stream);
    launchPath<D, -1, 0, false>(cost, sum, w, h, p, stream);
    launchPath<D, 0, 1, false>(cost, sum, w, h, p, stream);
    launchPath<D, 0, -1, false>(cost, sum, w, h, p, stream);
    if (p.paths == 8) {
        launchPath<D, 1, 1, false>(cost, sum, w, h, p, stream);
        launchPath<D, -1, -1, false>(cost, sum, w, h, p, stream);
        launchPath<D, 1, -1, false>(cost, sum, w, h, p, stream);
        launchPath<D, -1, 1, false>(cost, sum, w, h, p, stream);
    }
}

}  // namespace

void launchSgmAggregation(const uint8_t* cost, int width, int height, const SgmParams& params,
                          uint16_t* aggregated, cudaStream_t stream) {
    if (params.paths != 4 && params.paths != 8) {
        throw std::invalid_argument("paths must be 4 or 8");
    }
    switch (params.max_disparity) {
        case 64:
            aggregate<64>(cost, width, height, params, aggregated, stream);
            break;
        case 128:
            aggregate<128>(cost, width, height, params, aggregated, stream);
            break;
        case 256:
            aggregate<256>(cost, width, height, params, aggregated, stream);
            break;
        default:
            throw std::invalid_argument("max_disparity must be 64, 128 or 256");
    }
}

}  // namespace cso
