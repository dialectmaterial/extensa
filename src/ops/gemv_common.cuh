#pragma once

#include "extensa/core/pdl.cuh"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>


namespace extensa::ops {
namespace detail {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    return __half2float(fp8_e4m3_to_halfraw(b));
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
    const __half2 h2 = __half2(fp8x2_e4m3_to_halfraw2(pair));
    return __half22float2(h2);
}

// Native Blackwell sm_120a hardware cvt.rn.f16x2.e2m1x2 (>= sm_100) or branchless SWAR unpack (< sm_100).
// Low nibble -> .x (even index), high nibble -> .y (odd index).
__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
    const __half2 h2 = __half2(fp4x2_e2m1_to_halfraw2(byte));
    return __half22float2(h2);
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pair);
    return __bfloat1622float2(b2);
}

// Compute dot product of one NVFP4 group of 16 values (8 packed bytes + 1 FP8-E4M3 scale) with x[16]
// using Blackwell sm_120a native hardware cvt.rn.f16x2.e2m1x2 (zero LUT, zero bank conflicts!).
__device__ __forceinline__ float nvfp4_group16_dot_hw(const uint2 u, uint8_t scale_fp8, const float4* x4) {
    float s = 0.0f;

    const float4 a0 = x4[0];
    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
    s = fmaf(p0.x, a0.x, s);
    s = fmaf(p0.y, a0.y, s);
    s = fmaf(p1.x, a0.z, s);
    s = fmaf(p1.y, a0.w, s);

    const float4 a1 = x4[1];
    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 24) & 0xFFu));
    s = fmaf(p2.x, a1.x, s);
    s = fmaf(p2.y, a1.y, s);
    s = fmaf(p3.x, a1.z, s);
    s = fmaf(p3.y, a1.w, s);

    const float4 a2 = x4[2];
    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
    s = fmaf(p4.x, a2.x, s);
    s = fmaf(p4.y, a2.y, s);
    s = fmaf(p5.x, a2.z, s);
    s = fmaf(p5.y, a2.w, s);

    const float4 a3 = x4[3];
    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 24) & 0xFFu));
    s = fmaf(p6.x, a3.x, s);
    s = fmaf(p6.y, a3.y, s);
    s = fmaf(p7.x, a3.z, s);
    s = fmaf(p7.y, a3.w, s);

    return s * fp8_e4m3_to_f32(scale_fp8);
}

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

__device__ __forceinline__ float gated_swiglu_act(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (tanhf(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (tanhf(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

__device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t pair) {
    const __half2_raw h2 = fp8x2_e4m3_to_halfraw2(pair);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4],
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t f32_to_f16_clamped(float v) {
    const float vc = fmaxf(-65504.0f, fminf(65504.0f, v));
    const __half h = __float2half_rn(vc);
    return *reinterpret_cast<const uint16_t*>(&h);
}

// Blackwell FP16 Tensor Core batched FP8 GEMM for 2 <= B <= 8 (large rows >= 1024: 64 rows/block, 4 warps/block).

__device__ __forceinline__ void load_x_f16_16_clamped(const float* __restrict__ x_ptr, uint4& xv0, uint4& xv1) {
    const float4* xp = reinterpret_cast<const float4*>(x_ptr);
    const float4 f0 = xp[0], f1 = xp[1], f2 = xp[2], f3 = xp[3];
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
    const __half2 h1 = __floats2half2_rn(cl(f0.z), cl(f0.w));
    const __half2 h2 = __floats2half2_rn(cl(f1.x), cl(f1.y));
    const __half2 h3 = __floats2half2_rn(cl(f1.z), cl(f1.w));
    const __half2 h4 = __floats2half2_rn(cl(f2.x), cl(f2.y));
    const __half2 h5 = __floats2half2_rn(cl(f2.z), cl(f2.w));
    const __half2 h6 = __floats2half2_rn(cl(f3.x), cl(f3.y));
    const __half2 h7 = __floats2half2_rn(cl(f3.z), cl(f3.w));
    xv0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                     *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    xv1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                     *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
}

__device__ __forceinline__ uint32_t fp4x2_scaled_to_f16x2_u32(uint8_t byte, __half2 sc2) {
    const __half2 h2 = __hmul2(__half2(fp4x2_e2m1_to_halfraw2(byte)), sc2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}


void launch_f32_to_f16_vec(const float* src, uint16_t* dst, uint32_t n, cudaStream_t cs);

}  // namespace detail
}  // namespace extensa::ops
