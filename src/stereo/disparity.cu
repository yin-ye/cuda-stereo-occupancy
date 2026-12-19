// Disparity selection and clean-up: winner-takes-all with uniqueness and
// sub-pixel refinement, right-image disparity, left-right check, 3x3 median.
#include "common/cuda_check.hpp"
#include "stereo/kernels.hpp"

namespace cso {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarpsPerBlock = 8;

__device__ __forceinline__ unsigned warpMinU(unsigned v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = min(v, __shfl_xor_sync(kFullMask, v, offset));
    }
    return v;
}

// One warp per pixel. The costs of a pixel are contiguous, so the 32 lanes
// read them in one coalesced transaction. (cost << 16 | d) packs the
// comparison so that ties go to the smaller disparity, matching the CPU.
template <int D>
__global__ void wtaKernel(const uint16_t* __restrict__ sum, int w, int h, int uniqueness, float* __restrict__ disp) {
    constexpr int DPT = D / 32;
    const int pixel = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (pixel >= w * h) return;
    const int x = pixel % w;
    const uint16_t* s = sum + static_cast<size_t>(pixel) * D;

    unsigned vals[DPT];
    unsigned best = 0xffffffffu;
#pragma unroll
    for (int k = 0; k < DPT; ++k) {
        const int d = lane * DPT + k;
        vals[k] = s[d];
        // Disparities that look past the left edge of the right image are not candidates.
        if (d <= x) best = min(best, (vals[k] << 16) | static_cast<unsigned>(d));
    }
    best = warpMinU(best);
    const int best_d = static_cast<int>(best & 0xffff);
    const unsigned best_cost = best >> 16;

    // Runner-up, ignoring the immediate neighbours of the winner.
    unsigned second = 0xffffffffu;
#pragma unroll
    for (int k = 0; k < DPT; ++k) {
        const int d = lane * DPT + k;
        if (d <= x && abs(d - best_d) > 1) second = min(second, vals[k]);
    }
    second = warpMinU(second);

    if (lane == 0) {
        bool valid = best_d <= x;
        if (valid && uniqueness > 0 && second != 0xffffffffu) {
            valid = static_cast<unsigned long long>(best_cost) * (100 + uniqueness) <=
                    static_cast<unsigned long long>(second) * 100;
        }
        float out = kInvalidDisparity;
        if (valid) {
            out = static_cast<float>(best_d);
            if (best_d > 0 && best_d < D - 1 && best_d + 1 <= x) {
                out += subpixelOffset(s[best_d - 1], static_cast<int>(best_cost), s[best_d + 1]);
            }
        }
        disp[pixel] = out;
    }
}

// dR(x) = argmin_d S(x + d, d): the right image's best match, from the same volume.
template <int D>
__global__ void rightDisparityKernel(const uint16_t* __restrict__ sum, int w, int h, int16_t* __restrict__ disp_r) {
    constexpr int DPT = D / 32;
    const int pixel = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (pixel >= w * h) return;
    const int x = pixel % w;
    unsigned best = 0xffffffffu;
#pragma unroll
    for (int k = 0; k < DPT; ++k) {
        const int d = lane * DPT + k;
        if (x + d < w) {
            const unsigned v = sum[(static_cast<size_t>(pixel) + d) * D + d];
            best = min(best, (v << 16) | static_cast<unsigned>(d));
        }
    }
    best = warpMinU(best);
    if (lane == 0) disp_r[pixel] = best == 0xffffffffu ? int16_t{-1} : static_cast<int16_t>(best & 0xffff);
}

__global__ void lrCheckKernel(float* __restrict__ disp, const int16_t* __restrict__ disp_r, int w, int h,
                              int max_diff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int i = y * w + x;
    const float d = disp[i];
    if (d < 0.0f) return;
    const int xr = x - __float2int_rn(d);
    const int dr = xr >= 0 ? disp_r[y * w + xr] : -1;
    if (dr < 0 || fabsf(d - static_cast<float>(dr)) > static_cast<float>(max_diff)) {
        disp[i] = kInvalidDisparity;
    }
}

// Median of the valid values in the 3x3 neighbourhood; invalid pixels stay invalid.
__global__ void median3x3Kernel(const float* __restrict__ in, float* __restrict__ out, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float centre = in[y * w + x];
    if (centre < 0.0f) {
        out[y * w + x] = kInvalidDisparity;
        return;
    }
    float v[9];
    int n = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = x + dx;
            const int yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
            const float d = in[yy * w + xx];
            if (d >= 0.0f) {
                // insertion sort into v[0..n]
                int j = n++;
                while (j > 0 && v[j - 1] > d) {
                    v[j] = v[j - 1];
                    --j;
                }
                v[j] = d;
            }
        }
    }
    out[y * w + x] = v[n / 2];
}

dim3 grid2d(int w, int h, dim3 block) { return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y); }

}  // namespace

void launchWinnerTakesAll(const uint16_t* aggregated, int width, int height, const SgmParams& params,
                          float* disparity, cudaStream_t stream) {
    const int blocks = (width * height + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const int threads = kWarpsPerBlock * 32;
    switch (params.max_disparity) {
        case 64:
            wtaKernel<64><<<blocks, threads, 0, stream>>>(aggregated, width, height, params.uniqueness, disparity);
            break;
        case 128:
            wtaKernel<128><<<blocks, threads, 0, stream>>>(aggregated, width, height, params.uniqueness, disparity);
            break;
        case 256:
            wtaKernel<256><<<blocks, threads, 0, stream>>>(aggregated, width, height, params.uniqueness, disparity);
            break;
        default:
            throw std::invalid_argument("max_disparity must be 64, 128 or 256");
    }
    CSO_CUDA_CHECK_LAUNCH();
}

void launchRightDisparity(const uint16_t* aggregated, int width, int height, int max_disparity,
                          int16_t* disparity_right, cudaStream_t stream) {
    const int blocks = (width * height + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const int threads = kWarpsPerBlock * 32;
    switch (max_disparity) {
        case 64:
            rightDisparityKernel<64><<<blocks, threads, 0, stream>>>(aggregated, width, height, disparity_right);
            break;
        case 128:
            rightDisparityKernel<128><<<blocks, threads, 0, stream>>>(aggregated, width, height, disparity_right);
            break;
        case 256:
            rightDisparityKernel<256><<<blocks, threads, 0, stream>>>(aggregated, width, height, disparity_right);
            break;
        default:
            throw std::invalid_argument("max_disparity must be 64, 128 or 256");
    }
    CSO_CUDA_CHECK_LAUNCH();
}

void launchLeftRightCheck(float* disparity, const int16_t* disparity_right, int width, int height, int max_diff,
                          cudaStream_t stream) {
    const dim3 block(32, 8);
    lrCheckKernel<<<grid2d(width, height, block), block, 0, stream>>>(disparity, disparity_right, width, height,
                                                                      max_diff);
    CSO_CUDA_CHECK_LAUNCH();
}

void launchMedian3x3(const float* in, float* out, int width, int height, cudaStream_t stream) {
    const dim3 block(32, 8);
    median3x3Kernel<<<grid2d(width, height, block), block, 0, stream>>>(in, out, width, height);
    CSO_CUDA_CHECK_LAUNCH();
}

}  // namespace cso
