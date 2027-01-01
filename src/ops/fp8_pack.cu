#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/rht128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace extensa::ops {
namespace {

constexpr float kFp8E4M3Max = 448.0f;

__global__ void bf16_to_fp8_rowwise_kernel(const __nv_bfloat16* __restrict__ src,
                                           uint8_t* __restrict__ dst,
                                           float* __restrict__ row_scales,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    uint8_t* row_out = dst + static_cast<uint64_t>(row) * cols;

    float max_abs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }

    // Warp + block reduction for row max_abs.
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset);
        if (other > max_abs) max_abs = other;
    }
    __shared__ float warp_max[8];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31;
    if (lane_id == 0) warp_max[warp_id] = max_abs;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < (blockDim.x >> 5)) ? warp_max[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
            if (other > v) v = other;
        }
        if (lane_id == 0) warp_max[0] = v;
    }
    __syncthreads();

    const float row_max = warp_max[0];
    const float scale = (row_max > 0.0f) ? fmaxf(row_max / kFp8E4M3Max, 1e-30f) : 1.0f;
    const float inv_scale = (row_max > 0.0f) ? (1.0f / scale) : 0.0f;
    if (threadIdx.x == 0) row_scales[row] = scale;

    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(row_in[c]) * inv_scale;
        const __nv_fp8_e4m3 q(v);
        row_out[c] = q.__x;
    }
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Block-32 OCP MXFP8 quantization: 1 warp (32 lanes) per 32-element block along K.
// Uses ceil power-of-two UE8M0 scale so |v * inv_sc| <= 448.0f with zero overflow clipping.
__global__ void bf16_to_mxfp8_block32_kernel(const __nv_bfloat16* __restrict__ src,
                                             uint8_t* __restrict__ dst_fp8,
                                             uint8_t* __restrict__ dst_scales,
                                             uint64_t total_blocks) {
    const uint64_t blk = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t idx = (blk << 5) + lane;

    const float v = __bfloat162float(src[idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    uint8_t e_byte = 127u;  // 2^0 = 1.0f for all-zero blocks
    uint8_t q = 0u;
    if (amax > 0.0f) {
        const float ratio = fmaxf(amax * (1.0f / kFp8E4M3Max), 1e-30f);
        const int e_i = max(1, min(253, static_cast<int>((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        e_byte = static_cast<uint8_t>(e_i);
        const float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }

    dst_fp8[idx] = q;
    if (lane == 0u) {
        dst_scales[blk] = e_byte;
    }
}

}  // namespace

bool quantize_bf16_to_fp8_rowwise(const void* src_bf16_dev,
                                  uint8_t* dst_fp8_dev,
                                  float* dst_scales_dev,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string& err,
                                  void* stream) {
    if (rows == 0 || cols == 0) return true;
    constexpr uint32_t kThreads = 256;
    bf16_to_fp8_rowwise_kernel<<<rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_fp8_dev, dst_scales_dev, rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_fp8_rowwise_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

bool quantize_bf16_to_mxfp8_block32(const void* src_bf16_dev,
                                    uint8_t* dst_fp8_dev,
                                    uint8_t* dst_scales_dev,
                                    uint32_t rows,
                                    uint32_t cols,
                                    std::string& err,
                                    void* stream) {
    if (rows == 0 || cols == 0) return true;
    if ((cols & 31u) != 0) {
        err = "quantize_bf16_to_mxfp8_block32 requires cols % 32 == 0";
        return false;
    }
    constexpr uint32_t kThreads = 256u;  // 8 warps = 8 blocks of 32 elements per CTA
    const uint64_t total_blocks = static_cast<uint64_t>(rows) * (cols >> 5);
    const uint32_t grid = static_cast<uint32_t>((total_blocks + 7ull) >> 3);
    bf16_to_mxfp8_block32_kernel<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_fp8_dev, dst_scales_dev, total_blocks);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_mxfp8_block32_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

namespace {

// Quantize one scalar x to nearest FP4 E2M1 nibble (sign bit 3, magnitude index 0..7 -> {0,0.5,1,1.5,2,3,4,6}).
__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float x, float& q_val) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag = 0u;
    float mval = 0.0f;
    if (ax < 0.25f) { mag = 0u; mval = 0.0f; }
    else if (ax < 0.75f) { mag = 1u; mval = 0.5f; }
    else if (ax < 1.25f) { mag = 2u; mval = 1.0f; }
    else if (ax < 1.75f) { mag = 3u; mval = 1.5f; }
    else if (ax < 2.50f) { mag = 4u; mval = 2.0f; }
    else if (ax < 3.50f) { mag = 5u; mval = 3.0f; }
    else if (ax < 5.00f) { mag = 6u; mval = 4.0f; }
    else { mag = 7u; mval = 6.0f; }
    q_val = sign ? -mval : mval;
    return sign | mag;
}

__global__ void bf16_to_nvfp4_46_kernel(const __nv_bfloat16* __restrict__ src,
                                        uint8_t* __restrict__ dst_data,
                                        uint8_t* __restrict__ dst_gscales,
                                        float* __restrict__ dst_rscales,
                                        uint32_t rows,
                                        uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    uint8_t* row_data = dst_data + static_cast<uint64_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gscales + static_cast<uint64_t>(row) * (cols >> 4);

    float max_abs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset));
    }
    __shared__ float warp_max[8];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    if (lane_id == 0) warp_max[warp_id] = max_abs;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane_id < (blockDim.x >> 5)) ? warp_max[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
        }
        if (lane_id == 0) warp_max[0] = v;
    }
    __syncthreads();

    // Scale row so max_abs maps to 6.0 * 240.0 = 1440.0 -> group FP8 scales sit cleanly in [0, 360] (no subnormals!).
    const float rmax = warp_max[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (threadIdx.x == 0) dst_rscales[row] = rscale;

    const uint32_t num_groups = cols >> 4;
    for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
        float v[16];
        float gamax = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            const float x = __bfloat162float(row_in[g * 16u + j]) * inv_rscale;
            v[j] = x;
            gamax = fmaxf(gamax, fabsf(x));
        }

        if (gamax == 0.0f) {
            row_gs[g] = 0u;
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) row_data[g * 8u + j] = 0u;
            continue;
        }

        // Four-over-Six scale search: compare FP8(amax / 6.0) vs FP8(amax / 4.0) by exact L2 MSE!
        const __nv_fp8_e4m3 s6_q(fminf(gamax / 6.0f, kFp8E4M3Max));
        const __nv_fp8_e4m3 s4_q(fminf(gamax / 4.0f, kFp8E4M3Max));
        const float s6 = static_cast<float>(s6_q);
        const float s4 = static_cast<float>(s4_q);
        const float inv6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f;
        const float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;

        uint8_t nib6[16], nib4[16];
        float mse6 = 0.0f, mse4 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            float qv6 = 0.0f, qv4 = 0.0f;
            nib6[j] = f32_to_e2m1_nibble(v[j] * inv6, qv6);
            nib4[j] = f32_to_e2m1_nibble(v[j] * inv4, qv4);
            const float e6 = qv6 * s6 - v[j];
            const float e4 = qv4 * s4 - v[j];
            mse6 = fmaf(e6, e6, mse6);
            mse4 = fmaf(e4, e4, mse4);
        }

        const bool use4 = (s4 > 0.0f) && (mse4 < mse6);
        row_gs[g] = use4 ? s4_q.__x : s6_q.__x;
        const uint8_t* win = use4 ? nib4 : nib6;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            row_data[g * 8u + j] = static_cast<uint8_t>(win[2u * j] | (win[2u * j + 1u] << 4));
        }
    }
}

// Fused RHT-128 + Four-over-Six NVFP4 packer (zero stack spills, zero chunk SMEM!).
// Each warp (32 lanes x 4 contiguous elements = 128 elements) executes the 7-stage register butterfly
// `rht128_warp_f4`, and each 4-lane sub-warp (16 elements = 1 NVFP4 group) runs exact Four-over-Six L2 MSE.
__global__ void __launch_bounds__(256)
bf16_to_nvfp4_46_rht128_kernel(const __nv_bfloat16* __restrict__ src,
                               uint8_t* __restrict__ dst_data,
                               uint8_t* __restrict__ dst_gscales,
                               float* __restrict__ dst_rscales,
                               uint32_t rows,
                               uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    uint8_t* row_data = dst_data + static_cast<uint64_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gscales + static_cast<uint64_t>(row) * (cols >> 4);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;       // 0..7
    const uint32_t lane = tid & 31u;     // 0..31
    const uint32_t sub = lane >> 2;      // 0..7 (NVFP4 group within 128-elem chunk)
    const uint32_t slane = lane & 3u;    // 0..3 (4 elements of group)
    const uint32_t n_chunks = cols >> 7; // cols / 128

    auto load_bf16x4 = [](const __nv_bfloat16* p) -> float4 {
        const uint2 raw = *reinterpret_cast<const uint2*>(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
#else
        return make_float4(__uint_as_float((raw.x & 0xFFFFu) << 16),
                           __uint_as_float(raw.x & 0xFFFF0000u),
                           __uint_as_float((raw.y & 0xFFFFu) << 16),
                           __uint_as_float(raw.y & 0xFFFF0000u));
#endif
    };

    // Pass 1: find exact row max_abs of the RHT-128 rotated weights.
    float max_abs = 0.0f;
    for (uint32_t ch = wid; ch < n_chunks; ch += 8u) {
        const uint32_t base = ch << 7;
        const float4 raw4 = load_bf16x4(row_in + base + (lane << 2));
        const float4 rot4 = rht128_warp_f4(raw4, base, lane);
        max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(rot4.x), fabsf(rot4.y)),
                                       fmaxf(fabsf(rot4.z), fabsf(rot4.w))));
    }
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, off));
    }
    __shared__ float warp_max[8];
    if (lane == 0u) warp_max[wid] = max_abs;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? warp_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) warp_max[0] = v;
    }
    __syncthreads();

    const float rmax = warp_max[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(__fdiv_rn(rmax, 6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? __fdiv_rn(1.0f, rscale) : 0.0f;
    if (tid == 0u) dst_rscales[row] = rscale;

    // Pass 2: rotate each 128-element chunk in registers and Four-over-Six pack per 4-lane sub-warp (16 elems).
    for (uint32_t ch = wid; ch < n_chunks; ch += 8u) {
        const uint32_t base = ch << 7;
        const float4 raw4 = load_bf16x4(row_in + base + (lane << 2));
        const float4 rot4 = rht128_warp_f4(raw4, base, lane);
        const float x0 = rot4.x * inv_rscale;
        const float x1 = rot4.y * inv_rscale;
        const float x2 = rot4.z * inv_rscale;
        const float x3 = rot4.w * inv_rscale;

        float gamax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        gamax = fmaxf(gamax, __shfl_xor_sync(0xFFFFFFFFu, gamax, 1, 32));
        gamax = fmaxf(gamax, __shfl_xor_sync(0xFFFFFFFFu, gamax, 2, 32));

        const uint32_t g = (ch << 3) + sub;
        const bool is_zero = (gamax == 0.0f);

        const __nv_fp8_e4m3 s6_q(fminf(__fdiv_rn(gamax, 6.0f), kFp8E4M3Max));
        const __nv_fp8_e4m3 s4_q(fminf(__fdiv_rn(gamax, 4.0f), kFp8E4M3Max));
        const float s6 = static_cast<float>(s6_q);
        const float s4 = static_cast<float>(s4_q);
        const float inv6 = (s6 > 0.0f) ? __fdiv_rn(1.0f, s6) : 0.0f;
        const float inv4 = (s4 > 0.0f) ? __fdiv_rn(1.0f, s4) : 0.0f;

        float q6_0, q6_1, q6_2, q6_3;
        float q4_0, q4_1, q4_2, q4_3;
        const uint8_t n6_0 = f32_to_e2m1_nibble(x0 * inv6, q6_0);
        const uint8_t n6_1 = f32_to_e2m1_nibble(x1 * inv6, q6_1);
        const uint8_t n6_2 = f32_to_e2m1_nibble(x2 * inv6, q6_2);
        const uint8_t n6_3 = f32_to_e2m1_nibble(x3 * inv6, q6_3);
        const uint8_t n4_0 = f32_to_e2m1_nibble(x0 * inv4, q4_0);
        const uint8_t n4_1 = f32_to_e2m1_nibble(x1 * inv4, q4_1);
        const uint8_t n4_2 = f32_to_e2m1_nibble(x2 * inv4, q4_2);
        const uint8_t n4_3 = f32_to_e2m1_nibble(x3 * inv4, q4_3);

        const float e6_0 = q6_0 * s6 - x0;
        const float e6_1 = q6_1 * s6 - x1;
        const float e6_2 = q6_2 * s6 - x2;
        const float e6_3 = q6_3 * s6 - x3;
        const float e4_0 = q4_0 * s4 - x0;
        const float e4_1 = q4_1 * s4 - x1;
        const float e4_2 = q4_2 * s4 - x2;
        const float e4_3 = q4_3 * s4 - x3;

        float mse6 = fmaf(e6_3, e6_3, fmaf(e6_2, e6_2, fmaf(e6_1, e6_1, e6_0 * e6_0)));
        float mse4 = fmaf(e4_3, e4_3, fmaf(e4_2, e4_2, fmaf(e4_1, e4_1, e4_0 * e4_0)));
        mse6 += __shfl_xor_sync(0xFFFFFFFFu, mse6, 1, 32);
        mse6 += __shfl_xor_sync(0xFFFFFFFFu, mse6, 2, 32);
        mse4 += __shfl_xor_sync(0xFFFFFFFFu, mse4, 1, 32);
        mse4 += __shfl_xor_sync(0xFFFFFFFFu, mse4, 2, 32);

        const bool use4 = (s4 > 0.0f) && (mse4 < mse6);
        if (slane == 0u) row_gs[g] = is_zero ? 0u : (use4 ? s4_q.__x : s6_q.__x);
        const uint8_t b0 = use4 ? static_cast<uint8_t>(n4_0 | (n4_1 << 4)) : static_cast<uint8_t>(n6_0 | (n6_1 << 4));
        const uint8_t b1 = use4 ? static_cast<uint8_t>(n4_2 | (n4_3 << 4)) : static_cast<uint8_t>(n6_2 | (n6_3 << 4));
        const uint16_t packed = is_zero
            ? 0u
            : static_cast<uint16_t>(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8));
        *reinterpret_cast<uint16_t*>(row_data + (g << 3) + (slane << 1)) = packed;
    }
}

// Exact MSE-optimal NVFP4 packer for lossless dense weights (shared_expert, QSA, HC):
// Evaluates 10 adjacent positive E4M3 group-scale codes [u0 - 2 .. u0 + 7] around fp8(amax / 6.0)
// (clamped to [1..126], strictly covering both amax/6 and amax/4 plus intermediate/clipping codes)
// and picks the exact L2-MSE minimizer per 16-element group.
__global__ void bf16_to_nvfp4_mse_kernel(const __nv_bfloat16* __restrict__ src,
                                         uint8_t* __restrict__ dst_data,
                                         uint8_t* __restrict__ dst_gscales,
                                         float* __restrict__ dst_rscales,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    uint8_t* row_data = dst_data + static_cast<uint64_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gscales + static_cast<uint64_t>(row) * (cols >> 4);

    float max_abs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset));
    }
    __shared__ float warp_max[8];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    if (lane_id == 0) warp_max[warp_id] = max_abs;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane_id < (blockDim.x >> 5)) ? warp_max[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
        }
        if (lane_id == 0) warp_max[0] = v;
    }
    __syncthreads();

    const float rmax = warp_max[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (threadIdx.x == 0) dst_rscales[row] = rscale;

    const uint32_t num_groups = cols >> 4;
    for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
        float v[16];
        float gamax = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            const float x = __bfloat162float(row_in[g * 16u + j]) * inv_rscale;
            v[j] = x;
            gamax = fmaxf(gamax, fabsf(x));
        }

        if (gamax == 0.0f) {
            row_gs[g] = 0u;
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) row_data[g * 8u + j] = 0u;
            continue;
        }

        const __nv_fp8_e4m3 s6_q(fminf(gamax / 6.0f, kFp8E4M3Max));
        const int u0 = static_cast<int>(s6_q.__x & 0x7Fu);
        const int lo_u = max(1, u0 - 2);
        const int hi_u = min(126, u0 + 7);

        int best_u = max(1, min(126, u0));
        float best_mse = FLT_MAX;
        for (int u = lo_u; u <= hi_u; ++u) {
            const float s = ue4m3_to_f32(static_cast<uint8_t>(u));
            const float inv_s = 1.0f / s;
            float mse = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                float qv = 0.0f;
                (void) f32_to_e2m1_nibble(v[j] * inv_s, qv);
                const float e = qv * s - v[j];
                mse = fmaf(e, e, mse);
            }
            if (mse < best_mse) {
                best_mse = mse;
                best_u = u;
            }
        }

        const float best_s = ue4m3_to_f32(static_cast<uint8_t>(best_u));
        const float inv_best = 1.0f / best_s;
        uint8_t nib[16];
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            float qv = 0.0f;
            nib[j] = f32_to_e2m1_nibble(v[j] * inv_best, qv);
        }

        row_gs[g] = static_cast<uint8_t>(best_u);
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            row_data[g * 8u + j] = static_cast<uint8_t>(nib[2u * j] | (nib[2u * j + 1u] << 4));
        }
    }
}

struct Q6Block1024 {
    uint2 lo[64];      // 512 B (16 x 32B sectors)
    uint2 hi_pair[32]; // 256 B (8 x 32B sectors): hi_pair[p*4 + c] = {hi(p*8+c), hi(p*8+4+c)}
    uint8_t gs[32];    //  32 B (1 x 32B sector)
};
static_assert(sizeof(Q6Block1024) == 800);

// Upward-ceil conversion to non-negative FP8 E4M3 (0x00..0x7E, never NaN 0x7F).
// Guarantees e4m3(code) >= x for all x in [0, 448], eliminating peak-weight clipping in Q6 blocks.
__device__ __forceinline__ uint8_t float_to_e4m3_ceil(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= kFp8E4M3Max) return 0x7Eu;
    uint8_t code = static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
    const float exact = __half2float(fp8_e4m3_to_halfraw(code));
    if (exact < x && code < 0x7Eu) {
        ++code;
    }
    return code;
}

template <bool CeilScale>
__global__ void bf16_to_q6_32_kernel(const __nv_bfloat16* __restrict__ src,
                                     uint8_t* __restrict__ dst_blocks,
                                     float* __restrict__ dst_rscales,
                                     uint32_t rows,
                                     uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    const uint32_t nblk = cols >> 10;
    auto* row_blks = reinterpret_cast<Q6Block1024*>(dst_blocks + static_cast<uint64_t>(row) * nblk * 800ull);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u; // 0..31

    float max_abs = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, off));
    }
    __shared__ float warp_max[8];
    if (lane == 0) warp_max[wid] = max_abs;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8u) ? warp_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();

    const float rmax = warp_max[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(__fdiv_rn(rmax, 31.0f * 256.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? __fdiv_rn(1.0f, rscale) : 0.0f;
    if (tid == 0) dst_rscales[row] = rscale;

    __shared__ uint32_t s_hi[64];

    for (uint32_t b = 0; b < nblk; ++b) {
        // 4 passes of 256 weights = 1024 weights (8 warps x 32 weights per pass)
        for (uint32_t q = 0; q < 4u; ++q) {
            const float val = __bfloat162float(row_in[b * 1024u + q * 256u + tid]) * inv_rscale;
            float gamax = fabsf(val);
            for (int off = 16; off > 0; off >>= 1) {
                gamax = fmaxf(gamax, __shfl_xor_sync(0xFFFFFFFFu, gamax, off));
            }
            uint8_t gs_fp8 = 0u;
            uint32_t u = 32u;
            if (gamax > 0.0f) {
                if constexpr (CeilScale) {
                    const float gs_raw = fminf(__fdiv_rn(gamax, 31.0f), kFp8E4M3Max);
                    gs_fp8 = float_to_e4m3_ceil(gs_raw);
                } else {
                    const float gs_raw = fminf(__fdiv_rn(gamax, 31.0f), 448.0f);
                    gs_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(gs_raw, __NV_SATFINITE, __NV_E4M3));
                }
                const float gs_exact = __half2float(fp8_e4m3_to_halfraw(gs_fp8));
                if (gs_exact > 0.0f) {
                    const int qi = max(-31, min(31, __float2int_rn(__fdiv_rn(val, gs_exact))));
                    u = static_cast<uint32_t>(qi + 32);
                }
            }
            const uint32_t half_id = lane >> 4;
            const uint32_t sub = lane & 15u;
            const uint32_t base_lane = half_id * 16u;
            uint32_t lox = 0u, loy = 0u, hiw = 0u;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t ue0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 2u * j);
                const uint32_t uo0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 2u * j + 1u);
                const uint32_t ue1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8u + 2u * j);
                const uint32_t uo1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8u + 2u * j + 1u);
                if (sub == 0u) {
                    lox |= ((ue0 & 0xFu) << (j * 4u)) | ((uo0 & 0xFu) << (16u + j * 4u));
                    hiw |= (((ue0 >> 4) & 3u) << (j * 2u)) | (((uo0 >> 4) & 3u) << (16u + j * 2u));
                    loy |= ((ue1 & 0xFu) << (j * 4u)) | ((uo1 & 0xFu) << (16u + j * 4u));
                    hiw |= (((ue1 >> 4) & 3u) << (8u + j * 2u)) | (((uo1 >> 4) & 3u) << (24u + j * 2u));
                }
            }
            if (sub == 0u) {
                const uint32_t chk = q * 16u + wid * 2u + half_id;
                row_blks[b].lo[chk] = make_uint2(lox, loy);
                s_hi[chk] = hiw;
            }
            if (lane == 0u) {
                row_blks[b].gs[q * 8u + wid] = gs_fp8;
            }
        }
        __syncthreads();
        if (tid < 32u) {
            const uint32_t p = tid >> 2;
            const uint32_t c = tid & 3u;
            row_blks[b].hi_pair[tid] = make_uint2(s_hi[p * 8u + c], s_hi[p * 8u + 4u + c]);
        }
        __syncthreads();
    }
}

struct Q6Block256 {
    uint8_t lo[128];  // lo[j] = lo4(2*j) | (lo4(2*j+1) << 4)
    uint8_t hi[64];   // hi[j] = hi2(4*j) | (hi2(4*j+1)<<2) | (hi2(4*j+2)<<4) | (hi2(4*j+3)<<6)
    uint8_t gs[8];    // 8 FP8-E4M3 group scales (1 per 32 weights)
};
static_assert(sizeof(Q6Block256) == 200);

__global__ void bf16_to_q6_256_kernel(const __nv_bfloat16* __restrict__ src,
                                      uint8_t* __restrict__ dst_blocks,
                                      float* __restrict__ dst_rscales,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    const uint32_t nblk = cols >> 8;
    auto* row_blks = reinterpret_cast<Q6Block256*>(dst_blocks + static_cast<uint64_t>(row) * nblk * 200ull);

    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7 (group within 256-col block)
    const uint32_t lane = tid & 31u;   // 0..31

    float max_abs = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, off));
    }
    __shared__ float warp_max[8];
    if (lane == 0u) warp_max[wid] = max_abs;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? warp_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) warp_max[0] = v;
    }
    __syncthreads();

    const float rmax = warp_max[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(__fdiv_rn(rmax, 31.0f * 256.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? __fdiv_rn(1.0f, rscale) : 0.0f;
    if (tid == 0u) dst_rscales[row] = rscale;

    __shared__ uint8_t s_q[256];
    for (uint32_t b = 0u; b < nblk; ++b) {
        const float val = __bfloat162float(row_in[b * 256u + tid]) * inv_rscale;
        float gamax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) {
            gamax = fmaxf(gamax, __shfl_xor_sync(0xFFFFFFFFu, gamax, off));
        }
        uint8_t gs_fp8 = 0u;
        uint32_t u = 32u;
        if (gamax > 0.0f) {
            const float gs_raw = fminf(__fdiv_rn(gamax, 31.0f), 448.0f);
            gs_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(gs_raw, __NV_SATFINITE, __NV_E4M3));
            const float gs_exact = __half2float(fp8_e4m3_to_halfraw(gs_fp8));
            if (gs_exact > 0.0f) {
                const int qi = max(-31, min(31, __float2int_rn(__fdiv_rn(val, gs_exact))));
                u = static_cast<uint32_t>(qi + 32);
            }
        }
        s_q[tid] = static_cast<uint8_t>(u);
        if (lane == 0u) row_blks[b].gs[wid] = gs_fp8;
        __syncthreads();

        if (tid < 128u) {
            row_blks[b].lo[tid] = static_cast<uint8_t>((s_q[2u * tid] & 0xFu) | ((s_q[2u * tid + 1u] & 0xFu) << 4));
        }
        if (tid < 64u) {
            const uint32_t h0 = (s_q[4u * tid + 0u] >> 4) & 3u;
            const uint32_t h1 = (s_q[4u * tid + 1u] >> 4) & 3u;
            const uint32_t h2 = (s_q[4u * tid + 2u] >> 4) & 3u;
            const uint32_t h3 = (s_q[4u * tid + 3u] >> 4) & 3u;
            row_blks[b].hi[tid] = static_cast<uint8_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
        }
        __syncthreads();
    }
}

}  // namespace

bool quantize_bf16_to_nvfp4_46(const void* src_bf16_dev,
                               uint8_t* dst_data_dev,
                               uint8_t* dst_group_scales_dev,
                               float* dst_row_scales_dev,
                               uint32_t rows,
                               uint32_t cols,
                               std::string& err) {
    if (rows == 0 || cols == 0) return true;
    if ((cols & 15u) != 0) {
        err = "quantize_bf16_to_nvfp4_46 requires cols % 16 == 0";
        return false;
    }
    bf16_to_nvfp4_46_kernel<<<rows, 256u>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_data_dev, dst_group_scales_dev, dst_row_scales_dev,
        rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_nvfp4_46_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

bool quantize_bf16_to_nvfp4_46_rht128(const void* src_bf16_dev,
                                      uint8_t* dst_data_dev,
                                      uint8_t* dst_group_scales_dev,
                                      float* dst_row_scales_dev,
                                      uint32_t rows,
                                      uint32_t cols,
                                      std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    if ((cols & 127u) != 0u) {
        err = "quantize_bf16_to_nvfp4_46_rht128 requires cols % 128 == 0";
        return false;
    }
    if (src_bf16_dev == nullptr || dst_data_dev == nullptr || dst_group_scales_dev == nullptr ||
        dst_row_scales_dev == nullptr) {
        err = "quantize_bf16_to_nvfp4_46_rht128: null pointer";
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(src_bf16_dev) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(dst_data_dev) & 1u) != 0u)) {
        err = "quantize_bf16_to_nvfp4_46_rht128 requires 8-byte aligned src and 2-byte aligned dst_data";
        return false;
    }
    bf16_to_nvfp4_46_rht128_kernel<<<rows, 256u>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_data_dev, dst_group_scales_dev, dst_row_scales_dev,
        rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_nvfp4_46_rht128_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

bool quantize_bf16_to_nvfp4_mse(const void* src_bf16_dev,
                                uint8_t* dst_data_dev,
                                uint8_t* dst_group_scales_dev,
                                float* dst_row_scales_dev,
                                uint32_t rows,
                                uint32_t cols,
                                std::string& err,
                                void* stream) {
    if (rows == 0 || cols == 0) return true;
    if ((cols & 15u) != 0) {
        err = "quantize_bf16_to_nvfp4_mse requires cols % 16 == 0";
        return false;
    }
    bf16_to_nvfp4_mse_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_data_dev, dst_group_scales_dev, dst_row_scales_dev,
        rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_nvfp4_mse_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

namespace {
std::mutex g_fp8_nvfp4_mu;
std::unordered_map<const void*, Fp8Nvfp4Desc> g_fp8_nvfp4_map;
std::atomic<bool> g_fp8_nvfp4_nonempty{false};
uint64_t g_fp8_nvfp4_gen{0};
}  // namespace

void fp8_nvfp4_register(const Fp8Matrix& w) {
    if (w.data == nullptr || (!w.is_nvfp4() && !w.is_q6_256())) return;
    std::lock_guard<std::mutex> lk(g_fp8_nvfp4_mu);
    const uint64_t gen = ++g_fp8_nvfp4_gen;
    g_fp8_nvfp4_map[w.data] = Fp8Nvfp4Desc{w.data, w.nvfp4_gscales, w.rows, w.cols, gen, w.is_q6_256()};
    g_fp8_nvfp4_nonempty.store(true, std::memory_order_release);
}

void fp8_nvfp4_unregister(const void* data_ptr) {
    if (data_ptr == nullptr) return;
    std::lock_guard<std::mutex> lk(g_fp8_nvfp4_mu);
    if (g_fp8_nvfp4_map.erase(data_ptr) > 0) {
        ++g_fp8_nvfp4_gen;
    }
    g_fp8_nvfp4_nonempty.store(!g_fp8_nvfp4_map.empty(), std::memory_order_release);
}

bool fp8_nvfp4_has_any() {
    return g_fp8_nvfp4_nonempty.load(std::memory_order_acquire);
}

bool fp8_nvfp4_lookup(const void* data_ptr, Fp8Nvfp4Desc& out) {
    if (data_ptr == nullptr || !fp8_nvfp4_has_any()) return false;
    std::lock_guard<std::mutex> lk(g_fp8_nvfp4_mu);
    auto it = g_fp8_nvfp4_map.find(data_ptr);
    if (it == g_fp8_nvfp4_map.end()) return false;
    out = it->second;
    return true;
}

bool quantize_bf16_to_q6_32(const void* src_bf16_dev,
                            uint8_t* dst_blocks_dev,
                            float* dst_row_scales_dev,
                            uint32_t rows,
                            uint32_t cols,
                            std::string& err,
                            void* stream) {
    if (rows == 0 || cols == 0) return true;
    if ((cols & 1023u) != 0) {
        err = "quantize_bf16_to_q6_32 requires cols % 1024 == 0";
        return false;
    }
    // Overwriting dst_blocks_dev with standard Q6Block1024Pod layout invalidates any stale bit-plane metadata.
    q6_unregister_bitplane(dst_blocks_dev);
    const char* ceil_env = std::getenv("EXTENSA_Q6_CEIL_SCALE");
    const bool ceil_scale = ceil_env && *ceil_env && std::atoi(ceil_env) != 0;
    auto cs = static_cast<cudaStream_t>(stream);
    if (ceil_scale) {
        bf16_to_q6_32_kernel<true><<<rows, 256u, 0, cs>>>(
            static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_blocks_dev, dst_row_scales_dev, rows, cols);
    } else {
        bf16_to_q6_32_kernel<false><<<rows, 256u, 0, cs>>>(
            static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_blocks_dev, dst_row_scales_dev, rows, cols);
    }
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_q6_32_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

bool quantize_bf16_to_q6_256(const void* src_bf16_dev,
                             uint8_t* dst_blocks_dev,
                             float* dst_row_scales_dev,
                             uint32_t rows,
                             uint32_t cols,
                             std::string& err,
                             void* stream) {
    if (rows == 0u || cols == 0u) return true;
    if ((cols & 255u) != 0u) {
        err = "quantize_bf16_to_q6_256 requires cols % 256 == 0";
        return false;
    }
    bf16_to_q6_256_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_blocks_dev, dst_row_scales_dev, rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_q6_256_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
