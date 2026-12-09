#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace extensa::ops {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    // GP104: branchless exact decode (see fp_unpack.cuh; NaN codes never occur in quantized data).
    return fp8_e4m3_to_f32_fast(static_cast<uint32_t>(b));
}
#endif

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>(pair >> 8)));
#else
    return __half22float2(__half2(fp8x2_e4m3_to_halfraw2(pair)));
#endif
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    const uint32_t u = static_cast<uint32_t>(byte);
    const uint32_t lo = u & 0xFu;
    const uint32_t hi = (u >> 4) & 0xFu;
    const uint32_t e0 = (lo >> 1) & 3u, m0 = lo & 1u;
    const uint32_t e1 = (hi >> 1) & 3u, m1 = hi & 1u;
    const uint32_t exp0 = e0 ? (126u + e0) : (m0 ? 126u : 0u);
    const uint32_t exp1 = e1 ? (126u + e1) : (m1 ? 126u : 0u);
    const uint32_t bits0 = ((lo & 8u) << 28) | (exp0 << 23) | (e0 ? (m0 << 22) : 0u);
    const uint32_t bits1 = ((hi & 8u) << 28) | (exp1 << 23) | (e1 ? (m1 << 22) : 0u);
    return make_float2(__uint_as_float(bits0), __uint_as_float(bits1));
#else
    return __half22float2(__half2(fp4x2_e2m1_to_halfraw2(byte)));
#endif
}

// Fast vectorized NVFP4 (group=16 FP8 scales + per-row scale) -> BF16 dequantizer for cuBLAS prefill.
__global__ void dequant_nvfp4_to_bf16_kernel(const uint8_t* __restrict__ src_data,
                                             const uint8_t* __restrict__ src_gscales,
                                             const float* __restrict__ row_scales,
                                             uint16_t* __restrict__ dst,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t ngroups = cols >> 4;
    const size_t total_g = static_cast<size_t>(rows) * ngroups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;

    const uint32_t row = static_cast<uint32_t>(idx / ngroups);
    const float sc = row_scales[row] * ue4m3_to_f32(src_gscales[idx]);
    const uint2 wb = reinterpret_cast<const uint2*>(src_data)[idx];

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

    auto pack4 = [&](uint32_t word, uint32_t* o32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = fp4x2_to_f32x2(static_cast<uint8_t>((word >> (j * 8)) & 0xFFu));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            o32[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
    };
    pack4(wb.x, o32_0);
    pack4(wb.y, o32_1);

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

// Fast vectorized FP8-E4M3 (with per-row scale) -> BF16 dequantizer for cuBLAS Tensor Core GEMM.
// Each thread converts 16 FP8 weights -> 16 BF16 weights (32 bytes = 2 x uint4) per iteration.
__global__ void dequant_fp8_to_bf16_kernel(const uint8_t* __restrict__ src,
                                           const float* __restrict__ row_scales,
                                           uint16_t* __restrict__ dst,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t nvec = cols >> 4;  // cols / 16
    const size_t total_vecs = static_cast<size_t>(rows) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const uint32_t row = static_cast<uint32_t>(idx / nvec);
    const float sc = row_scales[row];
    const uint4 wb = reinterpret_cast<const uint4*>(src)[idx];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_0[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_0[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_1[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_1[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Fast vectorized Block-32 MXFP8 (FP8-E4M3 + UE8M0 scale per 32 K elems) -> BF16 dequantizer for cuBLAS prefill.
// Each thread converts 16 contiguous FP8 weights (half of one 32-element block) -> 16 BF16 weights (2 x uint4).
// Requires cols % 32 == 0 so (idx >> 1) is the exact 32-element block index across all rows with zero divisions!
__global__ void dequant_mxfp8_to_bf16_kernel(const uint8_t* __restrict__ src,
                                             const uint8_t* __restrict__ scales,
                                             uint16_t* __restrict__ dst,
                                             size_t total_vecs) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const float sc = ue8m0_to_f32(scales[idx >> 1]);
    const uint4 wb = reinterpret_cast<const uint4*>(src)[idx];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_0[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_0[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_1[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_1[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

struct Q6Block1024Pod {
    uint2 lo[64];
    uint2 hi_pair[32];
    uint8_t gs[32];
};

// Fast vectorized Q6Block1024 (group=32 FP8 scales + per-row scale) -> BF16 dequantizer for cuBLAS prefill.
__global__ void dequant_q6_to_bf16_kernel(const uint8_t* __restrict__ src_blocks,
                                          const float* __restrict__ row_scales,
                                          uint16_t* __restrict__ dst,
                                          uint32_t rows,
                                          uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(rows) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(row) * n16);
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = row_scales[row] * ue4m3_to_f32(bp->gs[chk >> 1]);
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

    auto pack8 = [&](uint32_t lo_w, uint32_t hi_shift, uint32_t* o32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            const int q0 = static_cast<int>(e_lo | (e_hi << 4)) - 32;
            const int q1 = static_cast<int>(o_lo | (o_hi << 4)) - 32;
            const __nv_bfloat162 b = __floats2bfloat162_rn(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
            o32[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
    };
    pack8(lo.x, 0u, o32_0);
    pack8(lo.y, 8u, o32_1);

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i >= n) return;
    if (i + 3u < n) {
        const float4 f = *reinterpret_cast<const float4*>(src + i);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z, f.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + i) = u;
    } else {
        for (uint32_t k = i; k < n; ++k) {
            const __nv_bfloat16 b = __float2bfloat16(src[k]);
            dst[k] = *reinterpret_cast<const uint16_t*>(&b);
        }
    }
}

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kQ6ToFp8Scale = 448.0f / (31.0f * 256.0f);

__device__ __forceinline__ uint32_t pack_f32x4_to_fp8x4(float a, float b, float c, float d) {
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Fast vectorized Q6Block1024 -> FP8-E4M3 dequantizer for cublasLt FP8 Tensor Core prefill.
// Maps (q * gs) in [-7936, +7936] into [-448, +448]; caller passes w.row_scales + kQ6Fp8Alpha to gemm_fp8_raw.
// Writes 16 bytes (1 x uint4) per thread (2x less memory traffic than BF16 dequant, zero row_scales reads!).
__global__ void dequant_q6_to_fp8_kernel(const uint8_t* __restrict__ src_blocks,
                                         uint8_t* __restrict__ dst_fp8,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(rows) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(row) * n16);
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = ue4m3_to_f32(bp->gs[chk >> 1]) * kQ6ToFp8Scale;
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    auto pack8 = [&](uint32_t lo_w, uint32_t hi_shift, uint32_t& out_lo, uint32_t& out_hi) {
        uint16_t pairs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            const int q0 = static_cast<int>(e_lo | (e_hi << 4)) - 32;
            const int q1 = static_cast<int>(o_lo | (o_hi << 4)) - 32;
            pairs[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                make_float2(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc),
                __NV_SATFINITE, __NV_E4M3));
        }
        out_lo = static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16);
        out_hi = static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16);
    };

    uint4 out;
    pack8(lo.x, 0u, out.x, out.y);
    pack8(lo.y, 8u, out.z, out.w);
    reinterpret_cast<uint4*>(dst_fp8)[idx] = out;
}

// Convert Block-32 MXFP8 (FP8-E4M3 + UE8M0) -> per-row FP8-E4M3 + FP32 row scales for cublasLt FP8 TC.
// 1 block of 128 threads per row; requires cols % 32 == 0.
__global__ void dequant_mxfp8_to_fp8_kernel(const uint8_t* __restrict__ src_fp8,
                                            const uint8_t* __restrict__ src_scales,
                                            uint8_t* __restrict__ dst_fp8,
                                            float* __restrict__ dst_row_scales,
                                            uint32_t rows,
                                            uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t ng = cols >> 5;
    const uint32_t nvec = cols >> 4;
    const uint8_t* row_sc = src_scales + static_cast<size_t>(row) * ng;

    uint32_t local_max = 0u;
    for (uint32_t g = tid; g < ng; g += blockDim.x) {
        const uint32_t e = static_cast<uint32_t>(row_sc[g]);
        if (e > local_max) local_max = e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ uint32_t s_max[4];
    if ((tid & 31u) == 0u) s_max[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32u) {
        uint32_t v = (tid < 4u) ? s_max[tid] : 0u;
#pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (other > v) v = other;
        }
        if (tid == 0u) s_max[0] = v;
    }
    __syncthreads();

    const uint32_t max_e = s_max[0];
    if (tid == 0u) {
        dst_row_scales[row] = (max_e > 0u) ? ue8m0_to_f32(static_cast<uint8_t>(max_e)) : 1.0f;
    }

    const uint4* src4 = reinterpret_cast<const uint4*>(src_fp8) + static_cast<size_t>(row) * nvec;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_fp8) + static_cast<size_t>(row) * nvec;
    if (max_e == 0u) {
        for (uint32_t v = tid; v < nvec; v += blockDim.x) {
            dst4[v] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    for (uint32_t v = tid; v < nvec; v += blockDim.x) {
        const uint32_t e_g = static_cast<uint32_t>(row_sc[v >> 1]);
        if (e_g == max_e) {
            dst4[v] = src4[v];
            continue;
        }
        const int diff = static_cast<int>(e_g) - static_cast<int>(max_e);
        if (e_g == 0u || diff < -15) {
            dst4[v] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const float rel = ue8m0_to_f32(static_cast<uint8_t>(127 + diff));
        const uint4 wb = src4[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
        uint32_t out_w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
            out_w[j] = pack_f32x4_to_fp8x4(f01.x * rel, f01.y * rel, f23.x * rel, f23.y * rel);
        }
        dst4[v] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

// Single-pass 1-warp-per-row F32 -> FP8-E4M3 dynamic rowwise quantization (for cols == 256 or 512).
template <int kVecsPerLane, bool kApplySilu>
__global__ void quantize_f32_to_fp8_warp_kernel(const float* __restrict__ src,
                                                uint8_t* __restrict__ dst_fp8,
                                                float* __restrict__ dst_scales,
                                                uint32_t rows,
                                                uint32_t cols,
                                                float mul) {
    const uint32_t warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_global >= rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float4* row_in = reinterpret_cast<const float4*>(src + static_cast<size_t>(warp_global) * cols);
    uint32_t* row_out = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(warp_global) * cols);

    float4 vals[kVecsPerLane];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kVecsPerLane; ++i) {
        float4 f = row_in[i * 32 + lane];
        if constexpr (kApplySilu) {
            const float x0 = f.x * mul;
            const float x1 = f.y * mul;
            const float x2 = f.z * mul;
            const float x3 = f.w * mul;
            f.x = x0 / (1.0f + expf(-x0));
            f.y = x1 / (1.0f + expf(-x1));
            f.z = x2 / (1.0f + expf(-x2));
            f.w = x3 / (1.0f + expf(-x3));
        }
        vals[i] = f;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    amax = warp_max_f32(amax);
    const float scale = (amax > 0.0f) ? fmaxf(amax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (lane == 0u) dst_scales[warp_global] = scale;

#pragma unroll
    for (int i = 0; i < kVecsPerLane; ++i) {
        const float4 f = vals[i];
        row_out[i * 32 + lane] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
    }
}

// 1-block-per-row (256 threads) F32 -> FP8-E4M3 dynamic rowwise quantization (general + register-cached 2048/4096).
template <bool kApplySilu>
__global__ void quantize_f32_to_fp8_block_kernel(const float* __restrict__ src,
                                                 uint8_t* __restrict__ dst_fp8,
                                                 float* __restrict__ dst_scales,
                                                 uint32_t rows,
                                                 uint32_t cols,
                                                 float mul) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const float* row_in = src + static_cast<size_t>(row) * cols;
    uint8_t* row_out = dst_fp8 + static_cast<size_t>(row) * cols;

    const bool vec4 = ((cols & 3u) == 0u);
    const uint32_t n4 = cols >> 2;

    if (!kApplySilu && (cols == 2048u || cols == 4096u)) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        float4 v[4];
        const uint32_t iters = (cols == 2048u) ? 2u : 4u;
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = in4[i * 256u + tid];
                v[i] = f;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        }
        amax = warp_max_f32(amax);
        __shared__ float smem[8];
        if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = (tid < 8u) ? smem[tid] : 0.0f;
            m = warp_max_f32(m);
            if (tid == 0u) smem[0] = m;
        }
        __syncthreads();
        const float rmax = smem[0];
        const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0u) dst_scales[row] = scale;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = v[i];
                out4[i * 256u + tid] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
            }
        }
        return;
    }

    float amax = 0.0f;
    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 f = in4[i];
            if constexpr (kApplySilu) {
                const float x0 = f.x * mul, x1 = f.y * mul, x2 = f.z * mul, x3 = f.w * mul;
                f.x = x0 / (1.0f + expf(-x0));
                f.y = x1 / (1.0f + expf(-x1));
                f.z = x2 / (1.0f + expf(-x2));
                f.w = x3 / (1.0f + expf(-x3));
            }
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            float f = row_in[c];
            if constexpr (kApplySilu) {
                const float x = f * mul;
                f = x / (1.0f + expf(-x));
            }
            amax = fmaxf(amax, fabsf(f));
        }
    }
    amax = warp_max_f32(amax);
    __shared__ float smem[8];
    if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? smem[tid] : 0.0f;
        m = warp_max_f32(m);
        if (tid == 0u) smem[0] = m;
    }
    __syncthreads();

    const float rmax = smem[0];
    const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0u) dst_scales[row] = scale;

    if (vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            float4 f = in4[i];
            if constexpr (kApplySilu) {
                const float x0 = f.x * mul, x1 = f.y * mul, x2 = f.z * mul, x3 = f.w * mul;
                f.x = x0 / (1.0f + expf(-x0));
                f.y = x1 / (1.0f + expf(-x1));
                f.z = x2 / (1.0f + expf(-x2));
                f.w = x3 / (1.0f + expf(-x3));
            }
            out4[i] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            float f = row_in[c];
            if constexpr (kApplySilu) {
                const float x = f * mul;
                f = x / (1.0f + expf(-x));
            }
            row_out[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// 1-block-per-row (256 threads) BF16 -> FP8-E4M3 dynamic rowwise quantization (2x less read bandwidth than F32!).
__global__ void quantize_bf16_to_fp8_block_kernel(const uint16_t* __restrict__ src_bf16,
                                                  uint8_t* __restrict__ dst_fp8,
                                                  float* __restrict__ dst_scales,
                                                  uint32_t rows,
                                                  uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* row_in = src_bf16 + static_cast<size_t>(row) * cols;
    uint8_t* row_out = dst_fp8 + static_cast<size_t>(row) * cols;

    if (cols == 2048u || cols == 4096u) {
        const uint2* in4 = reinterpret_cast<const uint2*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        float4 v[4];
        const uint32_t iters = (cols == 2048u) ? 2u : 4u;
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const uint2 raw = in4[i * 256u + tid];
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                v[i] = make_float4(f01.x, f01.y, f23.x, f23.y);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
            }
        }
        amax = warp_max_f32(amax);
        __shared__ float smem[8];
        if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = (tid < 8u) ? smem[tid] : 0.0f;
            m = warp_max_f32(m);
            if (tid == 0u) smem[0] = m;
        }
        __syncthreads();
        const float rmax = smem[0];
        const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0u) dst_scales[row] = scale;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = v[i];
                out4[i * 256u + tid] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
            }
        }
        return;
    }

    const bool vec4 = ((cols & 3u) == 0u);
    const uint32_t n4 = cols >> 2;
    float amax = 0.0f;
    if (vec4) {
        const uint2* in4 = reinterpret_cast<const uint2*>(row_in);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            const uint2 raw = in4[i];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            const float f = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(row_in + c));
            amax = fmaxf(amax, fabsf(f));
        }
    }
    amax = warp_max_f32(amax);
    __shared__ float smem[8];
    if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? smem[tid] : 0.0f;
        m = warp_max_f32(m);
        if (tid == 0u) smem[0] = m;
    }
    __syncthreads();

    const float rmax = smem[0];
    const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0u) dst_scales[row] = scale;

    if (vec4) {
        const uint2* in4 = reinterpret_cast<const uint2*>(row_in);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(row_out);
        for (uint32_t i = tid; i < n4; i += blockDim.x) {
            const uint2 raw = in4[i];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            out4[i] = pack_f32x4_to_fp8x4(f01.x * inv, f01.y * inv, f23.x * inv, f23.y * inv);
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            const float f = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(row_in + c));
            row_out[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

__global__ void fill_f32_kernel(float* __restrict__ dst, float val, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = val;
}

// Post-scale kernel used when cublasLt OUTER_VEC_32F is unavailable (CUDA < 12.9, sm_89 fallback, or single scale).
__global__ void apply_outer_scales_f32_kernel(float* __restrict__ y,
                                              const float* __restrict__ w_scales,
                                              const float* __restrict__ x_scales,
                                              float alpha,
                                              uint32_t batch,
                                              uint32_t rows) {
    if ((rows & 3u) == 0u) {
        const uint32_t r4_cnt = rows >> 2;
        const size_t total4 = static_cast<size_t>(batch) * r4_cnt;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        const uint32_t t = static_cast<uint32_t>(idx / r4_cnt);
        const uint32_t r4 = static_cast<uint32_t>(idx - static_cast<size_t>(t) * r4_cnt) << 2;
        const float bs = alpha * (x_scales ? x_scales[t] : 1.0f);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4 v = y4[idx];
        if (w_scales) {
            const float4 ws = *reinterpret_cast<const float4*>(w_scales + r4);
            v.x *= bs * ws.x;
            v.y *= bs * ws.y;
            v.z *= bs * ws.z;
            v.w *= bs * ws.w;
        } else {
            v.x *= bs;
            v.y *= bs;
            v.z *= bs;
            v.w *= bs;
        }
        y4[idx] = v;
        return;
    }
    const size_t total = static_cast<size_t>(batch) * rows;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = static_cast<uint32_t>(idx / rows);
    const uint32_t r = static_cast<uint32_t>(idx - static_cast<size_t>(t) * rows);
    const float sc = alpha * (w_scales ? w_scales[r] : 1.0f) * (x_scales ? x_scales[t] : 1.0f);
    y[idx] *= sc;
}

__global__ void apply_outer_scales_bf16_kernel(uint16_t* __restrict__ y,
                                               const float* __restrict__ w_scales,
                                               const float* __restrict__ x_scales,
                                               float alpha,
                                               uint32_t batch,
                                               uint32_t rows) {
    if ((rows & 3u) == 0u) {
        const uint32_t r4_cnt = rows >> 2;
        const size_t total4 = static_cast<size_t>(batch) * r4_cnt;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        const uint32_t t = static_cast<uint32_t>(idx / r4_cnt);
        const uint32_t r4 = static_cast<uint32_t>(idx - static_cast<size_t>(t) * r4_cnt) << 2;
        const float bs = alpha * (x_scales ? x_scales[t] : 1.0f);
        uint2* y4 = reinterpret_cast<uint2*>(y);
        const uint2 raw = y4[idx];
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        if (w_scales) {
            const float4 ws = *reinterpret_cast<const float4*>(w_scales + r4);
            f01.x *= bs * ws.x;
            f01.y *= bs * ws.y;
            f23.x *= bs * ws.z;
            f23.y *= bs * ws.w;
        } else {
            f01.x *= bs;
            f01.y *= bs;
            f23.x *= bs;
            f23.y *= bs;
        }
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x, f01.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x, f23.y);
        y4[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        return;
    }
    const size_t total = static_cast<size_t>(batch) * rows;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = static_cast<uint32_t>(idx / rows);
    const uint32_t r = static_cast<uint32_t>(idx - static_cast<size_t>(t) * rows);
    const float sc = alpha * (w_scales ? w_scales[r] : 1.0f) * (x_scales ? x_scales[t] : 1.0f);
    const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(y + idx)) * sc;
    const __nv_bfloat16 bv = __float2bfloat16(v);
    y[idx] = *reinterpret_cast<const uint16_t*>(&bv);
}

// Tier-3 universal fallback kernel (1 warp per output element) for unaligned tail tiles or < sm_89.
template <bool kOutBf16>
__global__ void fp8_gemm_fallback_kernel(const uint8_t* __restrict__ w_fp8,
                                         const float* __restrict__ w_scales,
                                         const uint8_t* __restrict__ x_fp8,
                                         const float* __restrict__ x_scales,
                                         void* __restrict__ y_out,
                                         uint32_t batch,
                                         uint32_t rows,
                                         uint32_t cols,
                                         float alpha) {
    const uint32_t r = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (r >= rows || t >= batch) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint8_t* wr = w_fp8 + static_cast<size_t>(r) * cols;
    const uint8_t* xt = x_fp8 + static_cast<size_t>(t) * cols;

    float acc = 0.0f;
    if ((cols & 15u) == 0u &&
        ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(xt) & 15u) == 0u)) {
        const uint32_t nvec = cols >> 4;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const uint4* x4 = reinterpret_cast<const uint4*>(xt);
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint4 wv = w4[v];
            const uint4 xv = x4[v];
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf0 = fp8x2_to_f32x2(static_cast<uint16_t>(ww[j] & 0xFFFFu));
                const float2 xf0 = fp8x2_to_f32x2(static_cast<uint16_t>(xx[j] & 0xFFFFu));
                const float2 wf1 = fp8x2_to_f32x2(static_cast<uint16_t>(ww[j] >> 16));
                const float2 xf1 = fp8x2_to_f32x2(static_cast<uint16_t>(xx[j] >> 16));
                acc = fmaf(wf0.x, xf0.x, acc);
                acc = fmaf(wf0.y, xf0.y, acc);
                acc = fmaf(wf1.x, xf1.x, acc);
                acc = fmaf(wf1.y, xf1.y, acc);
            }
        }
    } else {
        for (uint32_t k = lane; k < cols; k += 32u) {
            const float wv = __half2float(fp8_e4m3_to_halfraw(wr[k]));
            const float xv = __half2float(fp8_e4m3_to_halfraw(xt[k]));
            acc = fmaf(wv, xv, acc);
        }
    }
    acc = warp_sum_f32(acc);
    if (lane == 0u) {
        const float sc = alpha * (w_scales ? w_scales[r] : 1.0f) * (x_scales ? x_scales[t] : 1.0f);
        const float out = acc * sc;
        const size_t oidx = static_cast<size_t>(t) * rows + r;
        if constexpr (kOutBf16) {
            const __nv_bfloat16 bv = __float2bfloat16(out);
            reinterpret_cast<uint16_t*>(y_out)[oidx] = *reinterpret_cast<const uint16_t*>(&bv);
        } else {
            reinterpret_cast<float*>(y_out)[oidx] = out;
        }
    }
}

enum class Fp8PlanMode : uint8_t {
    kOuterVec = 0,
    kScalar = 1,
    kScalarPostScale = 2,
    kFallback = 3,
};

struct Fp8PlanEntry {
    uint32_t m{0};
    uint32_t n{0};
    uint32_t k{0};
    uint8_t out_bf16{0};
    uint8_t scale_kind{0};  // 0 = none, 1 = both outer, 2 = single / unaligned scale
    uint64_t ws_bytes{0};
    Fp8PlanMode mode{Fp8PlanMode::kFallback};
    cublasLtMatmulDesc_t op_desc{nullptr};
    cublasLtMatrixLayout_t a_desc{nullptr};
    cublasLtMatrixLayout_t b_desc{nullptr};
    cublasLtMatrixLayout_t c_desc{nullptr};
    cublasLtMatmulAlgo_t algo{};
};

struct Fp8PlanCache {
    std::vector<Fp8PlanEntry> entries;
    ~Fp8PlanCache() {
        for (auto& e : entries) {
            if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
            if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
            if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
            if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
        }
    }
};

bool fp8_fast_accum_preferred() {
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP8_FAST_ACCUM"); env_v && env_v[0] != '\0') {
        return std::atoi(env_v) != 0;
    }
    return true;
}

bool try_create_lt_fp8_plan(cublasLtHandle_t lt_handle,
                            uint32_t m,
                            uint32_t n,
                            uint32_t k,
                            bool out_bf16,
                            bool use_outer_vec,
                            const float* a_scale_probe,
                            const float* b_scale_probe,
                            uint64_t ws_bytes,
                            Fp8PlanEntry& out_entry) {
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup_layouts = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    };

    const cudaDataType_t c_type = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c_desc, c_type, m, n, m) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        cleanup_layouts();
        return false;
    }
    const size_t max_ws = static_cast<size_t>(ws_bytes);
    if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
        cleanup_layouts();
        return false;
    }

    const int8_t pref_fast = fp8_fast_accum_preferred() ? 1 : 0;
    const int8_t fast_order[2] = {pref_fast, static_cast<int8_t>(1 - pref_fast)};

    for (int fi = 0; fi < 2; ++fi) {
        cublasLtMatmulDesc_t op_desc = nullptr;
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        const cublasOperation_t op_t = CUBLAS_OP_T;
        const cublasOperation_t op_n = CUBLAS_OP_N;
        const int8_t fast_acc = fast_order[fi];
        bool ok =
            (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) == CUBLAS_STATUS_SUCCESS) &&
            (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS) &&
            (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)) == CUBLAS_STATUS_SUCCESS);

        if (ok && use_outer_vec) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12090
            const int32_t smode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F);
            ok = (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS) &&
                 (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS) &&
                 (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_probe, sizeof(a_scale_probe)) == CUBLAS_STATUS_SUCCESS) &&
                 (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_probe, sizeof(b_scale_probe)) == CUBLAS_STATUS_SUCCESS);
#else
            (void) a_scale_probe;
            (void) b_scale_probe;
            ok = false;
#endif
        }

        if (ok) {
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && returned > 0 && res.state == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceDestroy(pref);
                out_entry.op_desc = op_desc;
                out_entry.a_desc = a_desc;
                out_entry.b_desc = b_desc;
                out_entry.c_desc = c_desc;
                out_entry.algo = res.algo;
                return true;
            }
        }
        cublasLtMatmulDescDestroy(op_desc);
    }

    cleanup_layouts();
    return false;
}

// sm_61 direct-to-FP32 tile unpackers for native 8.9 TFLOPS FP32 cublasSgemm prefill!
__global__ void bf16_to_f32_vec_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t numel) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (i >= numel) return;
    if (i + 3ull < numel) {
        const uint2 u = *reinterpret_cast<const uint2*>(src + i);
        float4 f;
        f.x = __uint_as_float((u.x & 0xFFFFu) << 16);
        f.y = __uint_as_float(u.x & 0xFFFF0000u);
        f.z = __uint_as_float((u.y & 0xFFFFu) << 16);
        f.w = __uint_as_float(u.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(dst + i) = f;
    } else {
        for (size_t k = i; k < numel; ++k) {
            dst[k] = __uint_as_float(static_cast<uint32_t>(src[k]) << 16);
        }
    }
}

__global__ void dequant_fp8_rows_to_f32_kernel(const uint8_t* __restrict__ src,
                                               const float* __restrict__ row_scales,
                                               float* __restrict__ dst,
                                               uint32_t r0,
                                               uint32_t r_cur,
                                               uint32_t cols) {
    const uint32_t nvec = cols >> 4;
    const size_t total_vecs = static_cast<size_t>(r_cur) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / nvec);
    const uint32_t col_vec = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * nvec);
    const uint32_t row = r0 + loc_row;
    const float sc = row_scales[row];
    const uint4 wb = reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * cols)[col_vec];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        dst4[j] = make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
    }
}

__global__ void dequant_mxfp8_rows_to_f32_kernel(const uint8_t* __restrict__ src,
                                                 const uint8_t* __restrict__ scales,
                                                 float* __restrict__ dst,
                                                 uint32_t r0,
                                                 uint32_t r_cur,
                                                 uint32_t cols) {
    const uint32_t nvec = cols >> 4;
    const size_t total_vecs = static_cast<size_t>(r_cur) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const size_t src_idx = static_cast<size_t>(r0) * nvec + idx;
    const float sc = ue8m0_to_f32(scales[src_idx >> 1]);
    const uint4 wb = reinterpret_cast<const uint4*>(src)[src_idx];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        dst4[j] = make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
    }
}

__global__ void dequant_nvfp4_rows_to_f32_kernel(const uint8_t* __restrict__ src_data,
                                                 const uint8_t* __restrict__ src_gscales,
                                                 const float* __restrict__ row_scales,
                                                 float* __restrict__ dst,
                                                 uint32_t r0,
                                                 uint32_t r_cur,
                                                 uint32_t cols) {
    const uint32_t ngroups = cols >> 4;
    const size_t total_g = static_cast<size_t>(r_cur) * ngroups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / ngroups);
    const uint32_t g = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * ngroups);
    const uint32_t row = r0 + loc_row;
    const size_t g_idx = static_cast<size_t>(row) * ngroups + g;
    const float sc = row_scales[row] * ue4m3_to_f32(src_gscales[g_idx]);
    const uint2 wb = reinterpret_cast<const uint2*>(src_data)[g_idx];
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.x & 0xFFu));
    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.x >> 8) & 0xFFu));
    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.x >> 16) & 0xFFu));
    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.x >> 24));
    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.y & 0xFFu));
    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.y >> 8) & 0xFFu));
    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.y >> 16) & 0xFFu));
    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.y >> 24));
    dst4[0] = make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc);
    dst4[1] = make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc);
    dst4[2] = make_float4(p4.x * sc, p4.y * sc, p5.x * sc, p5.y * sc);
    dst4[3] = make_float4(p6.x * sc, p6.y * sc, p7.x * sc, p7.y * sc);
}

__global__ void dequant_q6_rows_to_f32_kernel(const uint8_t* __restrict__ src_blocks,
                                              const float* __restrict__ row_scales,
                                              float* __restrict__ dst,
                                              uint32_t r0,
                                              uint32_t r_cur,
                                              uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(r_cur) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * n16);
    const uint32_t row = r0 + loc_row;
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = row_scales[row] * ue4m3_to_f32(bp->gs[chk >> 1]);
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
    auto unpack8 = [&](uint32_t lo_w, uint32_t hi_shift, float4* out4) {
        float vals[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            vals[j * 2 + 0] = static_cast<float>(static_cast<int>(e_lo | (e_hi << 4)) - 32) * sc;
            vals[j * 2 + 1] = static_cast<float>(static_cast<int>(o_lo | (o_hi << 4)) - 32) * sc;
        }
        out4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        out4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    };
    unpack8(lo.x, 0u, dst4);
    unpack8(lo.y, 8u, dst4 + 2);
}

}  // namespace

bool prefill_fp8_tc_enabled() {
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP8_TC"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
    }
    static int s_has_fp8_tc = -1;
    if (s_has_fp8_tc < 0) {
        int dev = 0;
        int major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            s_has_fp8_tc = (major > 8 || (major == 8 && minor >= 9)) ? 1 : 0;
        } else {
            s_has_fp8_tc = 0;
        }
    }
    return s_has_fp8_tc == 1;
}

BlasContext::~BlasContext() { release(); }

bool BlasContext::init(void* stream, std::string& err) {
    release();
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    st = cublasSetStream(h, static_cast<cudaStream_t>(stream));
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        err = "cublasSetStream failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    // Stage 4 R7: Disable cuBLAS's persistent 32 MiB default workspace; forward_prefill_gpu binds
    // a borrowed 32 MiB tail-slot workspace via set_workspace() only during GPU prefill!
    (void) cublasSetWorkspace(h, nullptr, 0);
    handle_ = static_cast<void*>(h);

    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cc_ = major * 10 + minor;
        is_sm61_ = (major < 7);
    }
    // sm_61: eagerly allocate the dp4a x-quantization slab BEFORE any CUDA graph capture
    // (draft graphs would otherwise hit cudaMalloc-inside-capture failures).
    if (is_sm61_ && !ensure_sm61_q8_scratch(err)) {
        release();
        return false;
    }

    if (!is_sm61_) {
        cublasLtHandle_t lth = nullptr;
        if (cublasLtCreate(&lth) == CUBLAS_STATUS_SUCCESS) {
            lt_handle_ = static_cast<void*>(lth);
            lt_cache_ = static_cast<void*>(new Fp8PlanCache());
        }
    }
    return true;
}

bool BlasContext::set_workspace(void* ws_dev, uint64_t bytes, std::string& err) {
    ws_dev_ = ws_dev;
    ws_bytes_ = ws_dev ? bytes : 0ull;
    if (!handle_) return true;
    if (is_sm61_) {
        // FP32 cublasSgemm needs 0 bytes of cuBLAS workspace; reserve ws_dev_ for FP32 weight/activation tiles!
        return true;
    }
    cublasStatus_t st = cublasSetWorkspace(static_cast<cublasHandle_t>(handle_), ws_dev, static_cast<size_t>(bytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasSetWorkspace failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::ensure_sm61_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err) {
    if (ws_dev_ != nullptr && ws_bytes_ >= (1ull << 20)) {
        ws_ptr = ws_dev_;
        ws_cap = ws_bytes_;
        return true;
    }
    if (fallback_ws_dev_ == nullptr) {
        constexpr uint64_t kFallbackBytes = 16ull << 20;
        const cudaError_t ce = cudaMalloc(&fallback_ws_dev_, static_cast<size_t>(kFallbackBytes));
        if (ce != cudaSuccess) {
            err = std::string("BlasContext sm61 fallback workspace alloc: ") + cudaGetErrorString(ce);
            return false;
        }
        fallback_ws_bytes_ = kFallbackBytes;
    }
    ws_ptr = fallback_ws_dev_;
    ws_cap = fallback_ws_bytes_;
    return true;
}

void BlasContext::release() {
    if (fallback_ws_dev_) {
        cudaFree(fallback_ws_dev_);
        fallback_ws_dev_ = nullptr;
        fallback_ws_bytes_ = 0;
    }
    if (lt_cache_) {
        delete static_cast<Fp8PlanCache*>(lt_cache_);
        lt_cache_ = nullptr;
    }
    if (lt_handle_) {
        cublasLtDestroy(static_cast<cublasLtHandle_t>(lt_handle_));
        lt_handle_ = nullptr;
    }
    if (handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(handle_));
        handle_ = nullptr;
    }
    ws_dev_ = nullptr;
    ws_bytes_ = 0;
    is_sm61_ = false;
    cc_ = 0;
}

bool BlasContext::gemm_bf16_batch(const uint16_t* w_bf16_dev,
                                  const float* x_f32_dev,
                                  float* y_f32_dev,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols,
                                  uint16_t* x_bf16_scratch,
                                  void* stream,
                                  std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
            const size_t numel = static_cast<size_t>(r_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, numel);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(cols),
                &alpha,
                w_f32, static_cast<int>(cols),
                x_f32_dev, static_cast<int>(cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(bf16_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const uint32_t x_numel = batch * cols;
    f32_to_bf16_kernel<<<(x_numel + 1023u) / 1024u, 256u, 0, cs>>>(x_f32_dev, x_bf16_scratch, x_numel);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("f32_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    // Row-major: Y[B, rows] = X[B, cols] @ W[rows, cols]^T
    // Equivalent Col-major: Y^T[rows, B] = W^T^T(=W_cm^T)[rows, cols] @ X^T[cols, B]
    // Specifically: A = W (stored row-major [rows, cols] -> col-major [cols, rows]), opA = T -> [rows, cols]
    //               B = X (stored row-major [B, cols]    -> col-major [cols, B]),    opB = N -> [cols, B]
    //               C = Y (stored row-major [B, rows]    -> col-major [rows, B]),    m = rows, n = B, k = cols!
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_scratch, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_f32_dev, CUDA_R_32F, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::gemm_fp8_batch(const Fp8Matrix& w,
                                 const float* x_f32_dev,
                                 float* y_f32_dev,
                                 uint32_t batch,
                                 uint16_t* w_bf16_scratch,
                                 uint16_t* x_bf16_scratch,
                                 void* stream,
                                 std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemm_fp8_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_vecs = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_fp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_fp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(fp8_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_mxfp8_batch(const MxFp8Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   uint16_t* w_bf16_scratch,
                                   uint16_t* x_bf16_scratch,
                                   void* stream,
                                   std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemm_bf16_batch(w.bf16_ref, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
    }
    if (is_sm61_) {
        if ((w.cols & 31u) != 0) {
            err = "gemm_mxfp8_batch requires cols % 32 == 0";
            return false;
        }
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_vecs = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_mxfp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_mxfp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(mxfp8_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    if (!dequant_mxfp8_to_bf16(w, w_bf16_scratch, stream, err)) return false;
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_nvfp4_batch(const Nvfp4Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   uint16_t* w_bf16_scratch,
                                   uint16_t* x_bf16_scratch,
                                   void* stream,
                                   std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemm_nvfp4_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_g = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_nvfp4_rows_to_f32_kernel<<<static_cast<uint32_t>((total_g + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_nvfp4_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(nvfp4_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_g + 255u) / 256u);
    dequant_nvfp4_to_bf16_kernel<<<grid, 256u, 0, cs>>>(
        w.data, w.group_scales, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_nvfp4_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_q6_batch(const Q6Matrix& w,
                                const float* x_f32_dev,
                                float* y_f32_dev,
                                uint32_t batch,
                                uint16_t* w_bf16_scratch,
                                uint16_t* x_bf16_scratch,
                                void* stream,
                                std::string& err) {
    if ((w.cols & 1023u) != 0) {
        err = "gemm_q6_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_16 = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_q6_rows_to_f32_kernel<<<static_cast<uint32_t>((total_16 + 255ull) / 256ull), 256u, 0, cs>>>(
                w.blocks, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_q6_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(q6_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_bf16_kernel<<<grid, 256u, 0, cs>>>(
        w.blocks, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::dequant_q6_to_bf16(const Q6Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    if ((w.cols & 1023u) != 0) {
        err = "dequant_q6_to_bf16 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_bf16_kernel<<<grid, 256u, 0, cs>>>(w.blocks, w.row_scales, dst_bf16, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_fp8_to_bf16(const Fp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "dequant_fp8_to_bf16 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.row_scales, dst_bf16, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_mxfp8_to_bf16(const MxFp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.bf16_ref != nullptr) {
        const cudaError_t ce = cudaMemcpyAsync(dst_bf16, w.bf16_ref, w.data_bytes() * 2ull, cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("dequant_mxfp8_to_bf16(bf16_ref): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 31u) != 0) {
        err = "dequant_mxfp8_to_bf16 requires cols % 32 == 0";
        return false;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    if (total_vecs == 0) return true;
    dequant_mxfp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.scales, dst_bf16, total_vecs);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_mxfp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::convert_f32_to_bf16(const float* src_f32, uint16_t* dst_bf16, uint32_t numel, void* stream, std::string& err) {
    if (numel == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    f32_to_bf16_kernel<<<(numel + 1023u) / 1024u, 256u, 0, cs>>>(src_f32, dst_bf16, numel);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("f32_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_bf16_raw(const uint16_t* w_bf16_dev,
                                const uint16_t* x_bf16_dev,
                                float* y_f32_dev,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols,
                                void* stream,
                                std::string& err) {
    if (is_sm61_) {
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        const uint64_t row_bytes_f32 = static_cast<uint64_t>(cols) * sizeof(float);
        const uint64_t x_need = ((static_cast<uint64_t>(batch) * row_bytes_f32) + 255ull) & ~255ull;
        const uint64_t x_cap = std::min<uint64_t>(x_need, std::max<uint64_t>(row_bytes_f32, ws_cap / 4ull));
        const uint32_t b_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(x_cap / row_bytes_f32));
        const uint64_t x_used = ((static_cast<uint64_t>(b_tile) * row_bytes_f32) + 255ull) & ~255ull;
        const uint64_t w_cap = (ws_cap > x_used) ? (ws_cap - x_used) : 0ull;
        if (w_cap < row_bytes_f32) {
            err = "BlasContext sm61 workspace too small for gemm_bf16_raw";
            return false;
        }
        auto* x_f32 = static_cast<float*>(ws_ptr);
        auto* w_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(w_cap / row_bytes_f32));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t b0 = 0; b0 < batch; b0 += b_tile) {
            const uint32_t b_cur = std::min<uint32_t>(b_tile, batch - b0);
            const size_t x_numel = static_cast<size_t>(b_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                x_bf16_dev + static_cast<size_t>(b0) * cols, x_f32, x_numel);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel(x): ") + cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
                const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
                const size_t w_numel = static_cast<size_t>(r_cur) * cols;
                bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                    w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, w_numel);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("bf16_to_f32_vec_kernel(w): ") + cudaGetErrorString(ce);
                    return false;
                }
                const cublasStatus_t st = cublasSgemm(
                    static_cast<cublasHandle_t>(handle_),
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(r_cur), static_cast<int>(b_cur), static_cast<int>(cols),
                    &alpha,
                    w_f32, static_cast<int>(cols),
                    x_f32, static_cast<int>(cols),
                    &beta,
                    y_f32_dev + static_cast<size_t>(b0) * rows + r0, static_cast<int>(rows));
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasSgemm(bf16_raw) failed: status " + std::to_string(static_cast<int>(st));
                    return false;
                }
            }
        }
        return true;
    }
    (void) stream;  // handle_ is bound to stream_ in init()
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_f32_dev, CUDA_R_32F, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16_raw) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::gemm_bf16_raw_to_bf16(const uint16_t* w_bf16_dev,
                                        const uint16_t* x_bf16_dev,
                                        uint16_t* y_bf16_dev,
                                        uint32_t batch,
                                        uint32_t rows,
                                        uint32_t cols,
                                        void* stream,
                                        std::string& err) {
    if (is_sm61_) {
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        const uint64_t x_row_b = static_cast<uint64_t>(cols) * sizeof(float);
        const uint64_t y_row_b = static_cast<uint64_t>(rows) * sizeof(float);
        const uint64_t per_b = x_row_b + y_row_b;
        const uint64_t xy_cap = std::max<uint64_t>(per_b + 512ull, ws_cap / 2ull);
        const uint32_t b_tile = std::max<uint32_t>(1u, static_cast<uint32_t>((xy_cap - 512ull) / per_b));
        const uint64_t x_used = ((static_cast<uint64_t>(b_tile) * x_row_b) + 255ull) & ~255ull;
        const uint64_t y_used = ((static_cast<uint64_t>(b_tile) * y_row_b) + 255ull) & ~255ull;
        const uint64_t w_cap = (ws_cap > x_used + y_used) ? (ws_cap - x_used - y_used) : 0ull;
        if (w_cap < x_row_b) {
            err = "BlasContext sm61 workspace too small for gemm_bf16_raw_to_bf16";
            return false;
        }
        auto* x_f32 = static_cast<float*>(ws_ptr);
        auto* y_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used);
        auto* w_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used + y_used);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(w_cap / x_row_b));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t b0 = 0; b0 < batch; b0 += b_tile) {
            const uint32_t b_cur = std::min<uint32_t>(b_tile, batch - b0);
            const size_t x_numel = static_cast<size_t>(b_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                x_bf16_dev + static_cast<size_t>(b0) * cols, x_f32, x_numel);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel(x): ") + cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
                const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
                const size_t w_numel = static_cast<size_t>(r_cur) * cols;
                bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                    w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, w_numel);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("bf16_to_f32_vec_kernel(w): ") + cudaGetErrorString(ce);
                    return false;
                }
                const cublasStatus_t st = cublasSgemm(
                    static_cast<cublasHandle_t>(handle_),
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(r_cur), static_cast<int>(b_cur), static_cast<int>(cols),
                    &alpha,
                    w_f32, static_cast<int>(cols),
                    x_f32, static_cast<int>(cols),
                    &beta,
                    y_f32 + r0, static_cast<int>(rows));
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasSgemm(bf16_raw_to_bf16) failed: status " + std::to_string(static_cast<int>(st));
                    return false;
                }
            }
            const uint32_t y_numel = b_cur * rows;
            f32_to_bf16_kernel<<<(y_numel + 1023u) / 1024u, 256u, 0, cs>>>(
                y_f32, y_bf16_dev + static_cast<size_t>(b0) * rows, y_numel);
            ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("f32_to_bf16_kernel(y): ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }
    (void) stream;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_bf16_dev, CUDA_R_16BF, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16_raw_to_bf16) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::dequant_q6_to_fp8(const Q6Matrix& w, uint8_t* dst_fp8, void* stream, std::string& err) {
    if (w.rows == 0u || w.cols == 0u) return true;
    if ((w.cols & 1023u) != 0u) {
        err = "dequant_q6_to_fp8 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_fp8_kernel<<<grid, 256u, 0, cs>>>(w.blocks, dst_fp8, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_fp8_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_mxfp8_to_fp8(const MxFp8Matrix& w,
                                       uint8_t* dst_fp8,
                                       float* dst_row_scales,
                                       void* stream,
                                       std::string& err) {
    if (w.rows == 0u || w.cols == 0u) return true;
    if (w.bf16_ref != nullptr) {
        return quantize_bf16_to_fp8_rowwise(w.bf16_ref, dst_fp8, dst_row_scales, w.rows, w.cols, stream, err);
    }
    if ((w.cols & 31u) != 0u) {
        err = "dequant_mxfp8_to_fp8 requires cols % 32 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    dequant_mxfp8_to_fp8_kernel<<<w.rows, 128u, 0, cs>>>(w.data, w.scales, dst_fp8, dst_row_scales, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_mxfp8_to_fp8_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::quantize_f32_to_fp8_rowwise(const float* src_f32,
                                              uint8_t* dst_fp8,
                                              float* dst_row_scales,
                                              uint32_t rows,
                                              uint32_t cols,
                                              void* stream,
                                              std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (cols == 256u) {
        quantize_f32_to_fp8_warp_kernel<2, false><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, 1.0f);
    } else if (cols == 512u) {
        quantize_f32_to_fp8_warp_kernel<4, false><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, 1.0f);
    } else {
        quantize_f32_to_fp8_block_kernel<false><<<rows, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, 1.0f);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("quantize_f32_to_fp8_rowwise: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

__global__ void quantize_f32_to_fp8_and_bf16_kernel(const float* __restrict__ src,
                                                    uint8_t* __restrict__ dst_fp8,
                                                    float* __restrict__ dst_scales,
                                                    uint16_t* __restrict__ dst_bf16,
                                                    uint32_t rows,
                                                    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const float* row_in = src + static_cast<size_t>(row) * cols;
    uint8_t* row_fp8 = dst_fp8 + static_cast<size_t>(row) * cols;
    uint16_t* row_bf16 = dst_bf16 + static_cast<size_t>(row) * cols;

    if (cols == 2048u || cols == 4096u) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        uint32_t* out_fp8 = reinterpret_cast<uint32_t*>(row_fp8);
        uint2* out_bf16 = reinterpret_cast<uint2*>(row_bf16);
        float4 v[4];
        const uint32_t iters = (cols == 2048u) ? 2u : 4u;
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = in4[i * 256u + tid];
                v[i] = f;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
                const __nv_bfloat162_raw r0 = __floats2bfloat162_rn(f.x, f.y);
                const __nv_bfloat162_raw r1 = __floats2bfloat162_rn(f.z, f.w);
                out_bf16[i * 256u + tid] = make_uint2(
                    static_cast<uint32_t>(r0.x) | (static_cast<uint32_t>(r0.y) << 16u),
                    static_cast<uint32_t>(r1.x) | (static_cast<uint32_t>(r1.y) << 16u));
            }
        }
        amax = warp_max_f32(amax);
        __shared__ float smem[8];
        if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = (tid < 8u) ? smem[tid] : 0.0f;
            m = warp_max_f32(m);
            if (tid == 0u) smem[0] = m;
        }
        __syncthreads();
        const float rmax = smem[0];
        const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0u) dst_scales[row] = scale;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < iters) {
                const float4 f = v[i];
                out_fp8[i * 256u + tid] = pack_f32x4_to_fp8x4(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
            }
        }
        return;
    }

    float amax = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float f = row_in[c];
        amax = fmaxf(amax, fabsf(f));
        const __nv_bfloat16 bv = __float2bfloat16(f);
        row_bf16[c] = *reinterpret_cast<const uint16_t*>(&bv);
    }
    amax = warp_max_f32(amax);
    __shared__ float smem[8];
    if ((tid & 31u) == 0u) smem[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? smem[tid] : 0.0f;
        m = warp_max_f32(m);
        if (tid == 0u) smem[0] = m;
    }
    __syncthreads();
    const float rmax = smem[0];
    const float scale = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / kFp8E4M3Max), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / scale) : 0.0f;
    if (tid == 0u) dst_scales[row] = scale;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        row_fp8[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(row_in[c] * inv, __NV_SATFINITE, __NV_E4M3));
    }
}

bool BlasContext::quantize_f32_to_fp8_and_bf16(const float* src_f32,
                                               uint8_t* dst_fp8,
                                               float* dst_row_scales,
                                               uint16_t* dst_bf16,
                                               uint32_t rows,
                                               uint32_t cols,
                                               void* stream,
                                               std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    quantize_f32_to_fp8_and_bf16_kernel<<<rows, 256u, 0, cs>>>(src_f32, dst_fp8, dst_row_scales, dst_bf16, rows, cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("quantize_f32_to_fp8_and_bf16: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16,
                                               uint8_t* dst_fp8,
                                               float* dst_row_scales,
                                               uint32_t rows,
                                               uint32_t cols,
                                               void* stream,
                                               std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    quantize_bf16_to_fp8_block_kernel<<<rows, 256u, 0, cs>>>(src_bf16, dst_fp8, dst_row_scales, rows, cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("quantize_bf16_to_fp8_rowwise: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::silu_scale_quantize_f32_to_fp8(const float* src_f32,
                                                 uint8_t* dst_fp8,
                                                 float* dst_row_scales,
                                                 uint32_t rows,
                                                 uint32_t cols,
                                                 float mul,
                                                 void* stream,
                                                 std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (cols == 256u) {
        quantize_f32_to_fp8_warp_kernel<2, true><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, mul);
    } else if (cols == 512u) {
        quantize_f32_to_fp8_warp_kernel<4, true><<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, mul);
    } else {
        quantize_f32_to_fp8_block_kernel<true><<<rows, 256u, 0, cs>>>(
            src_f32, dst_fp8, dst_row_scales, rows, cols, mul);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("silu_scale_quantize_f32_to_fp8: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::fill_f32(float* dst_f32, float value, uint32_t count, void* stream, std::string& err) {
    if (count == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    fill_f32_kernel<<<(count + 255u) / 256u, 256u, 0, cs>>>(dst_f32, value, count);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("fill_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_fp8_impl(const uint8_t* w_fp8_dev,
                                const float* w_row_scales_dev,
                                const uint8_t* x_fp8_dev,
                                const float* x_tok_scales_dev,
                                void* y_dev,
                                bool out_bf16,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols,
                                float alpha,
                                void* stream,
                                std::string& err) {
    if (batch == 0u || rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);

    const bool ptrs_16b =
        ((reinterpret_cast<uintptr_t>(w_fp8_dev) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_fp8_dev) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y_dev) & 15u) == 0u);
    const bool scales_16b =
        ((reinterpret_cast<uintptr_t>(w_row_scales_dev) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_tok_scales_dev) & 15u) == 0u);
    const bool has_w_sc = (w_row_scales_dev != nullptr);
    const bool has_x_sc = (x_tok_scales_dev != nullptr);

    const bool can_lt = fp8_tc_supported() && lt_cache_ != nullptr && ptrs_16b &&
                        ((rows & 15u) == 0u) && ((cols & 15u) == 0u);

    if (can_lt) {
        const uint8_t scale_kind = (!has_w_sc && !has_x_sc)
                                       ? 0u
                                       : ((has_w_sc && has_x_sc && scales_16b) ? 1u : 2u);
        auto* cache = static_cast<Fp8PlanCache*>(lt_cache_);
        Fp8PlanEntry* plan = nullptr;
        for (auto& e : cache->entries) {
            if (e.m == rows && e.n == batch && e.k == cols &&
                e.out_bf16 == static_cast<uint8_t>(out_bf16) &&
                e.scale_kind == scale_kind && e.ws_bytes == ws_bytes_) {
                plan = &e;
                break;
            }
        }
        if (plan == nullptr) {
            Fp8PlanEntry ne{};
            ne.m = rows;
            ne.n = batch;
            ne.k = cols;
            ne.out_bf16 = static_cast<uint8_t>(out_bf16);
            ne.scale_kind = scale_kind;
            ne.ws_bytes = ws_bytes_;
            auto lth = static_cast<cublasLtHandle_t>(lt_handle_);

            if (scale_kind == 1u &&
                try_create_lt_fp8_plan(lth, rows, batch, cols, out_bf16, /*use_outer_vec=*/true,
                                       w_row_scales_dev, x_tok_scales_dev, ws_bytes_, ne)) {
                ne.mode = Fp8PlanMode::kOuterVec;
            } else if (try_create_lt_fp8_plan(lth, rows, batch, cols, out_bf16, /*use_outer_vec=*/false,
                                              nullptr, nullptr, ws_bytes_, ne)) {
                ne.mode = (scale_kind == 0u) ? Fp8PlanMode::kScalar : Fp8PlanMode::kScalarPostScale;
            } else {
                ne.mode = Fp8PlanMode::kFallback;
            }
            cache->entries.push_back(ne);
            plan = &cache->entries.back();
        }

        if (plan->mode != Fp8PlanMode::kFallback) {
            auto lth = static_cast<cublasLtHandle_t>(lt_handle_);
            if (plan->mode == Fp8PlanMode::kOuterVec) {
                cublasStatus_t st_a = cublasLtMatmulDescSetAttribute(
                    plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_row_scales_dev, sizeof(w_row_scales_dev));
                cublasStatus_t st_b = cublasLtMatmulDescSetAttribute(
                    plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_tok_scales_dev, sizeof(x_tok_scales_dev));
                if (st_a != CUBLAS_STATUS_SUCCESS || st_b != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasLtMatmulDescSetAttribute(scale pointers) failed";
                    return false;
                }
            }
            const float lt_alpha = (plan->mode == Fp8PlanMode::kScalarPostScale) ? 1.0f : alpha;
            const float lt_beta = 0.0f;
            const cublasStatus_t st = cublasLtMatmul(
                lth, plan->op_desc,
                &lt_alpha,
                w_fp8_dev, plan->a_desc,
                x_fp8_dev, plan->b_desc,
                &lt_beta,
                y_dev, plan->c_desc,
                y_dev, plan->c_desc,
                &plan->algo,
                ws_dev_, static_cast<size_t>(ws_bytes_),
                cs);
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasLtMatmul(fp8) failed: status " + std::to_string(static_cast<int>(st)) +
                      " (m=" + std::to_string(rows) + ", n=" + std::to_string(batch) +
                      ", k=" + std::to_string(cols) + ", mode=" + std::to_string(static_cast<int>(plan->mode)) + ")";
                return false;
            }
            if (plan->mode == Fp8PlanMode::kScalarPostScale) {
                const size_t work = ((rows & 3u) == 0u)
                                        ? (static_cast<size_t>(batch) * (rows >> 2))
                                        : (static_cast<size_t>(batch) * rows);
                const uint32_t grid = static_cast<uint32_t>((work + 255u) / 256u);
                if (out_bf16) {
                    apply_outer_scales_bf16_kernel<<<grid, 256u, 0, cs>>>(
                        static_cast<uint16_t*>(y_dev), w_row_scales_dev, x_tok_scales_dev, alpha, batch, rows);
                } else {
                    apply_outer_scales_f32_kernel<<<grid, 256u, 0, cs>>>(
                        static_cast<float*>(y_dev), w_row_scales_dev, x_tok_scales_dev, alpha, batch, rows);
                }
                const cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("apply_outer_scales: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            return true;
        }
    }

    // Tier-3 universal fallback kernel (handles odd/unaligned tail tiles and < sm_89 GPUs cleanly).
    const dim3 grid((rows + 3u) / 4u, batch);
    if (out_bf16) {
        fp8_gemm_fallback_kernel<true><<<grid, 128u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    } else {
        fp8_gemm_fallback_kernel<false><<<grid, 128u, 0, cs>>>(
            w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev, y_dev, batch, rows, cols, alpha);
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("fp8_gemm_fallback_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_fp8_raw(const uint8_t* w_fp8_dev,
                               const float* w_row_scales_dev,
                               const uint8_t* x_fp8_dev,
                               const float* x_tok_scales_dev,
                               float* y_f32_dev,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols,
                               float alpha,
                               void* stream,
                               std::string& err) {
    return gemm_fp8_impl(w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev,
                         y_f32_dev, /*out_bf16=*/false, batch, rows, cols, alpha, stream, err);
}

bool BlasContext::gemm_fp8_raw_to_bf16(const uint8_t* w_fp8_dev,
                                       const float* w_row_scales_dev,
                                       const uint8_t* x_fp8_dev,
                                       const float* x_tok_scales_dev,
                                       uint16_t* y_bf16_dev,
                                       uint32_t batch,
                                       uint32_t rows,
                                       uint32_t cols,
                                       float alpha,
                                       void* stream,
                                       std::string& err) {
    return gemm_fp8_impl(w_fp8_dev, w_row_scales_dev, x_fp8_dev, x_tok_scales_dev,
                         y_bf16_dev, /*out_bf16=*/true, batch, rows, cols, alpha, stream, err);
}

bool BlasContext::dequant_q6_to_f32(const Q6Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if ((w.cols & 1023u) != 0) {
        err = "dequant_q6_to_f32 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n16 = w.cols >> 4;
    const size_t total_16 = static_cast<size_t>(w.rows) * n16;
    dequant_q6_rows_to_f32_kernel<<<static_cast<uint32_t>((total_16 + 255ull) / 256ull), 256u, 0, cs>>>(
        w.blocks, w.row_scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_fp8_to_f32(const Fp8Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "dequant_fp8_to_f32 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
        w.data, w.row_scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_mxfp8_to_f32(const MxFp8Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return convert_bf16_to_f32(w.bf16_ref, dst_f32, w.rows * w.cols, stream, err);
    }
    if ((w.cols & 31u) != 0) {
        err = "dequant_mxfp8_to_f32 requires cols % 32 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    if (total_vecs == 0) return true;
    dequant_mxfp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
        w.data, w.scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_mxfp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::convert_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, uint32_t numel, void* stream, std::string& err) {
    if (numel == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    bf16_to_f32_vec_kernel<<<(numel + 1023u) / 1024u, 256u, 0, cs>>>(src_bf16, dst_f32, numel);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("bf16_to_f32_vec_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_f32_raw(const float* w_f32_dev,
                               const float* x_f32_dev,
                               float* y_f32_dev,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols,
                               void* stream,
                               std::string& err) {
    (void) stream;  // handle_ is bound to the engine stream in init()
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasSgemm(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_f32_dev, static_cast<int>(cols),
        x_f32_dev, static_cast<int>(cols),
        &beta,
        y_f32_dev, static_cast<int>(rows));
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasSgemm(f32_raw) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

}  // namespace extensa::ops
