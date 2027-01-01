// Module: Unified Blackwell sm_120a W4A4 batched GEMM primitives for C=16..32 concurrent steps.
// Supports:
//   - scale_vec::4X (NVFP4 group-16 UE4M3 + per-row FP32 scales, optional fused RHT-128) dense & grouped MoE
//   - scale_vec::2X (MXFP4 group-32 UE8M0 scales) dense GEMM
// Portable across sm_61/sm_75/sm_86/sm_89/sm_120a: non-sm_120a builds return false cleanly from
// w4a4_batched_gemm_supported() with zero warnings and zero register spills.

#include "extensa/ops/gemm_blackwell_batched.hpp"

#include "extensa/core/dispatch_counters.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/l2.cuh"
#include "extensa/ops/rht128.cuh"
#include "gemv_common.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>

namespace extensa::ops {

namespace {

constexpr float kFp8E4M3Max = 448.0f;

inline uint64_t align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

inline bool check_cuda_err(const char* what, std::string& err) {
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string(what) + ": " + cudaGetErrorString(st);
        return false;
    }
    return true;
}

__device__ __forceinline__ float batched_ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float batched_warp_max_abs_f32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t u = __float_as_uint(v) & 0x7FFFFFFFu;
    if (u > 0x7F800000u) u = 0u;
    uint32_t m;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(u));
    return __uint_as_float(m);
#else
    float a = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off, 32));
    }
    return a;
#endif
}

__device__ __forceinline__ float batched_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ uint8_t batched_f32_to_e2m1_signed(float x, float& q_val) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint32_t mag = 0u;
    float mval = 0.0f;
    if (ax >= 0.25f) { mag = 1u; mval = 0.5f; }
    if (ax >= 0.75f) { mag = 2u; mval = 1.0f; }
    if (ax >= 1.25f) { mag = 3u; mval = 1.5f; }
    if (ax >= 1.75f) { mag = 4u; mval = 2.0f; }
    if (ax >= 2.50f) { mag = 5u; mval = 3.0f; }
    if (ax >= 3.50f) { mag = 6u; mval = 4.0f; }
    if (ax >= 5.00f) { mag = 7u; mval = 6.0f; }
    q_val = sign ? -mval : mval;
    return static_cast<uint8_t>(sign | mag);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4

template <int Count, typename Fn>
__device__ __forceinline__ void batched_static_for(Fn&& fn) {
    [&]<int... Is>(std::integer_sequence<int, Is...>) {
        (fn(std::integral_constant<int, Is>{}), ...);
    }(std::make_integer_sequence<int, Count>{});
}

__device__ __forceinline__ uint32_t batched_opaque_u32(uint32_t v) {
    asm("" : "+r"(v));
    return v;
}

__device__ __forceinline__ unsigned batched_smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

// Swizzle<2, 4, 3> for 64-byte rows (zero shared-memory bank conflicts for ldmatrix.x4 and x2).
__device__ __forceinline__ int batched_swz64(int row, int seg16) {
    return row * 64 + ((seg16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ void batched_cp_async4(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :
                 : "r"(batched_smem_u32(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void batched_cp_async8(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(batched_smem_u32(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void batched_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void batched_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

__device__ __forceinline__ void batched_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                    unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void batched_ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

template <int TidA, int TidB>
__device__ __forceinline__ void batched_mma_nvfp4_4x(float& c0, float& c1, float& c2, float& c3,
                                                     unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                     unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, "
        "{%8,%9}, "
        "{%0,%1,%2,%3}, "
        "%10, {0, %12}, "
        "%11, {0, %13};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb),
          "n"(TidA), "n"(TidB));
}

template <int Bid, int TidA, int TidB>
__device__ __forceinline__ void batched_mma_mxfp4_2x(float& c0, float& c1, float& c2, float& c3,
                                                     unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                     unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, "
        "{%8,%9}, "
        "{%0,%1,%2,%3}, "
        "%10, {%12, %13}, "
        "%11, {%14, %15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb),
          "n"(Bid), "n"(TidA), "n"(Bid), "n"(TidB));
}

__device__ __forceinline__ uint8_t batched_cvt_e2m1_pair(float lo, float hi) {
    uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(packed & 0xffu);
}

__device__ __forceinline__ void batched_quant_block16_46(const float (&v)[16],
                                                         float bmax,
                                                         float s2,
                                                         uint8_t* dst_c,
                                                         uint8_t& out_s) {
    if (!(bmax > 0.0f) || !(s2 > 0.0f)) {
        out_s = 0u;
        *reinterpret_cast<uint2*>(dst_c) = make_uint2(0u, 0u);
        return;
    }
    const uint8_t sh6 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(bmax / (6.0f * s2), kFp8E4M3Max),
                                                                    __NV_SATFINITE, __NV_E4M3));
    const uint8_t sh4 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(bmax / (4.0f * s2), kFp8E4M3Max),
                                                                    __NV_SATFINITE, __NV_E4M3));
    __nv_fp8_e4m3 f6, f4;
    f6.__x = sh6;
    f4.__x = sh4;
    const float eff6 = static_cast<float>(f6) * s2;
    const float eff4 = static_cast<float>(f4) * s2;
    const float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
    const float inv4 = (eff4 > 0.0f) ? (1.0f / eff4) : 0.0f;

    float mse6 = 0.0f, mse4 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float q6 = 0.0f, q4 = 0.0f;
        (void)batched_f32_to_e2m1_signed(v[i] * inv6, q6);
        (void)batched_f32_to_e2m1_signed(v[i] * inv4, q4);
        const float e6 = q6 * eff6 - v[i];
        const float e4 = q4 * eff4 - v[i];
        mse6 = fmaf(e6, e6, mse6);
        mse4 = fmaf(e4, e4, mse4);
    }
    const bool use4 = (mse4 < mse6);
    out_s = use4 ? sh4 : sh6;
    const float inv = use4 ? inv4 : inv6;

    const uint32_t lo = static_cast<uint32_t>(batched_cvt_e2m1_pair(v[0] * inv, v[1] * inv))
                      | (static_cast<uint32_t>(batched_cvt_e2m1_pair(v[2] * inv, v[3] * inv)) << 8)
                      | (static_cast<uint32_t>(batched_cvt_e2m1_pair(v[4] * inv, v[5] * inv)) << 16)
                      | (static_cast<uint32_t>(batched_cvt_e2m1_pair(v[6] * inv, v[7] * inv)) << 24);
    const uint32_t hi = static_cast<uint32_t>(batched_cvt_e2m1_pair(v[8] * inv, v[9] * inv))
                      | (static_cast<uint32_t>(batched_cvt_e2m1_pair(v[10] * inv, v[11] * inv)) << 8)
                      | (static_cast<uint32_t>(batched_cvt_e2m1_pair(v[12] * inv, v[13] * inv)) << 16)
                      | (static_cast<uint32_t>(batched_cvt_e2m1_pair(v[14] * inv, v[15] * inv)) << 24);
    *reinterpret_cast<uint2*>(dst_c) = make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t batched_sc6_load_4_u32(const uint8_t* p3, uint32_t base_u8) {
    const uint32_t w24 = static_cast<uint32_t>(__ldg(p3))
                       | (static_cast<uint32_t>(__ldg(p3 + 1u)) << 8)
                       | (static_cast<uint32_t>(__ldg(p3 + 2u)) << 16);
    const uint32_t p = (w24 & 0x3Fu)
                     | (((w24 >> 6) & 0x3Fu) << 8)
                     | (((w24 >> 12) & 0x3Fu) << 16)
                     | (((w24 >> 18) & 0x3Fu) << 24);
    return p + base_u8 * 0x01010101u;
}

__device__ __forceinline__ uint2 batched_sc6_load_8_u2(const uint8_t* p6, uint32_t base_u8) {
    return make_uint2(batched_sc6_load_4_u32(p6, base_u8), batched_sc6_load_4_u32(p6 + 3u, base_u8));
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4

inline bool is_sc6_expert_layout(const Nvfp4ExpertLayout& layout) {
    if (((layout.hidden_size >> 4) & 3u) != 0u || ((layout.inter_size >> 4) & 3u) != 0u) return false;
    const uint64_t gu_u8 = static_cast<uint64_t>(layout.inter_size) * (layout.hidden_size >> 4);
    const uint64_t dn_u8 = static_cast<uint64_t>(layout.hidden_size) * (layout.inter_size >> 4);
    const uint64_t gu_sc6 = (gu_u8 * 3ull) >> 2;
    const uint64_t dn_sc6 = (dn_u8 * 3ull) >> 2;
    const uint64_t gu_sc6_aln = (gu_sc6 + 255ull) & ~255ull;
    const uint64_t dn_sc6_aln = (dn_sc6 + 255ull) & ~255ull;
    return (layout.up_data_off > layout.gate_scale_off) &&
           (layout.down_data_off > layout.up_scale_off) &&
           (layout.meta_off > layout.down_scale_off) &&
           ((layout.up_data_off - layout.gate_scale_off) < gu_u8) &&
           ((layout.up_data_off - layout.gate_scale_off) >= gu_sc6) &&
           ((layout.up_data_off - layout.gate_scale_off) <= gu_sc6_aln) &&
           ((layout.down_data_off - layout.up_scale_off) < gu_u8) &&
           ((layout.down_data_off - layout.up_scale_off) >= gu_sc6) &&
           ((layout.down_data_off - layout.up_scale_off) <= gu_sc6_aln) &&
           ((layout.meta_off - layout.down_scale_off) < dn_u8) &&
           ((layout.meta_off - layout.down_scale_off) >= dn_sc6) &&
           ((layout.meta_off - layout.down_scale_off) <= dn_sc6_aln);
}

// =============================================================================
// 1. Activation Quantizers (NVFP4 Four-over-Six + optional RHT-128; MXFP4 2-cand MSE)
// =============================================================================

__device__ __forceinline__ void batched_quant_nvfp4_group16_4lanes(float4 v,
                                                                   float inv_rscale,
                                                                   uint8_t* row_data,
                                                                   uint8_t* row_gs,
                                                                   uint32_t col_base,
                                                                   uint32_t lane) {
    const float x0 = v.x * inv_rscale;
    const float x1 = v.y * inv_rscale;
    const float x2 = v.z * inv_rscale;
    const float x3 = v.w * inv_rscale;

    float gamax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    gamax = fmaxf(gamax, __shfl_xor_sync(0xffffffffu, gamax, 1, 32));
    gamax = fmaxf(gamax, __shfl_xor_sync(0xffffffffu, gamax, 2, 32));

    const bool nz = (gamax > 0.0f);
    const __nv_fp8_e4m3 s6_q(nz ? fminf(gamax * (1.0f / 6.0f), kFp8E4M3Max) : 0.0f);
    const __nv_fp8_e4m3 s4_q(nz ? fminf(gamax * 0.25f, kFp8E4M3Max) : 0.0f);
    const float s6 = static_cast<float>(s6_q);
    const float s4 = static_cast<float>(s4_q);
    const float inv6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f;
    const float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;

    float q60, q61, q62, q63;
    const uint8_t c60 = batched_f32_to_e2m1_signed(x0 * inv6, q60);
    const uint8_t c61 = batched_f32_to_e2m1_signed(x1 * inv6, q61);
    const uint8_t c62 = batched_f32_to_e2m1_signed(x2 * inv6, q62);
    const uint8_t c63 = batched_f32_to_e2m1_signed(x3 * inv6, q63);
    const float e60 = q60 * s6 - x0, e61 = q61 * s6 - x1, e62 = q62 * s6 - x2, e63 = q63 * s6 - x3;
    float mse6 = e60 * e60 + e61 * e61 + e62 * e62 + e63 * e63;
    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 1, 32);
    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 2, 32);

    float q40, q41, q42, q43;
    const uint8_t c40 = batched_f32_to_e2m1_signed(x0 * inv4, q40);
    const uint8_t c41 = batched_f32_to_e2m1_signed(x1 * inv4, q41);
    const uint8_t c42 = batched_f32_to_e2m1_signed(x2 * inv4, q42);
    const uint8_t c43 = batched_f32_to_e2m1_signed(x3 * inv4, q43);
    const float e40 = q40 * s4 - x0, e41 = q41 * s4 - x1, e42 = q42 * s4 - x2, e43 = q43 * s4 - x3;
    float mse4 = e40 * e40 + e41 * e41 + e42 * e42 + e43 * e43;
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 1, 32);
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 2, 32);

    const bool use4 = nz && (mse4 < mse6);
    const uint8_t gs_byte = nz ? (use4 ? s4_q.__x : s6_q.__x) : 0u;
    const uint32_t n0 = nz ? static_cast<uint32_t>(use4 ? c40 : c60) : 0u;
    const uint32_t n1 = nz ? static_cast<uint32_t>(use4 ? c41 : c61) : 0u;
    const uint32_t n2 = nz ? static_cast<uint32_t>(use4 ? c42 : c62) : 0u;
    const uint32_t n3 = nz ? static_cast<uint32_t>(use4 ? c43 : c63) : 0u;

    const uint16_t packed2 = static_cast<uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));
    *reinterpret_cast<uint16_t*>(row_data + ((col_base + (lane << 2)) >> 1)) = packed2;
    if ((lane & 3u) == 0u) {
        row_gs[(col_base + (lane << 2)) >> 4] = gs_byte;
    }
}

template <bool ApplyRht128>
__global__ void __launch_bounds__(256)
batched_quantize_f32_to_nvfp4_fast_kernel(const float* __restrict__ src,
                                          uint8_t* __restrict__ dst_data,
                                          uint8_t* __restrict__ dst_gs,
                                          float* __restrict__ dst_rs,
                                          uint32_t batch,
                                          uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float4* row_in4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * cols);
    uint8_t* row_data = dst_data + static_cast<size_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gs + static_cast<size_t>(row) * (cols >> 4);

    float4 reg[4];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t col_base = (c * 8u + warp) * 128u;
        if (col_base < cols) {
            float4 v = row_in4[(col_base >> 2) + lane];
            if constexpr (ApplyRht128) {
                v = rht128_warp_f4(v, col_base, lane);
            }
            reg[c] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }

    __shared__ float wmax[8];
    amax = batched_warp_max_abs_f32(amax);
    if (lane == 0u) wmax[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        float mv = (lane < 8u) ? wmax[lane] : 0.0f;
        mv = batched_warp_max_abs_f32(mv);
        if (lane == 0u) wmax[0] = mv;
    }
    __syncthreads();

    const float rmax = wmax[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (tid == 0u) dst_rs[row] = rscale;

#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t col_base = (c * 8u + warp) * 128u;
        if (col_base < cols) {
            batched_quant_nvfp4_group16_4lanes(reg[c], inv_rscale, row_data, row_gs, col_base, lane);
        }
    }
}

template <bool ApplyRht128>
__global__ void __launch_bounds__(256)
batched_quantize_f32_to_nvfp4_stream_kernel(const float* __restrict__ src,
                                            uint8_t* __restrict__ dst_data,
                                            uint8_t* __restrict__ dst_gs,
                                            float* __restrict__ dst_rs,
                                            uint32_t batch,
                                            uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float4* row_in4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * cols);
    uint8_t* row_data = dst_data + static_cast<size_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gs + static_cast<size_t>(row) * (cols >> 4);

    float amax = 0.0f;
    for (uint32_t col_base = warp * 128u; col_base < cols; col_base += 1024u) {
        float4 v = row_in4[(col_base >> 2) + lane];
        if constexpr (ApplyRht128) {
            v = rht128_warp_f4(v, col_base, lane);
        }
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }

    __shared__ float wmax[8];
    amax = batched_warp_max_abs_f32(amax);
    if (lane == 0u) wmax[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        float mv = (lane < 8u) ? wmax[lane] : 0.0f;
        mv = batched_warp_max_abs_f32(mv);
        if (lane == 0u) wmax[0] = mv;
    }
    __syncthreads();

    const float rmax = wmax[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (tid == 0u) dst_rs[row] = rscale;

    for (uint32_t col_base = warp * 128u; col_base < cols; col_base += 1024u) {
        float4 v = row_in4[(col_base >> 2) + lane];
        if constexpr (ApplyRht128) {
            v = rht128_warp_f4(v, col_base, lane);
        }
        batched_quant_nvfp4_group16_4lanes(v, inv_rscale, row_data, row_gs, col_base, lane);
    }
}

__global__ void __launch_bounds__(256)
batched_quantize_f32_to_mxfp4_kernel(const float* __restrict__ src,
                                     uint8_t* __restrict__ dst_fp4,
                                     uint8_t* __restrict__ dst_sc,
                                     uint64_t total_blocks) {
    const uint64_t blk = (static_cast<uint64_t>(blockIdx.x) << 3) + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float v = src[(blk << 5) + lane];
    const float amax = batched_warp_max_abs_f32(v);

    uint8_t e_best = 127u;
    uint8_t nib = 0u;
    if (amax > 0.0f) {
        const float ratio = fmaxf(amax * (1.0f / 6.0f), 1e-30f);
        const int e0 = max(1, min(253, static_cast<int>((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        const int e1 = max(1, e0 - 1);
        const float s0 = batched_ue8m0_to_f32(static_cast<uint8_t>(e0));
        const float inv0 = batched_ue8m0_to_f32(static_cast<uint8_t>(254 - e0));
        float q0 = 0.0f;
        const uint8_t nib0 = batched_f32_to_e2m1_signed(v * inv0, q0);
        const float d0 = q0 * s0 - v;
        const float mse0 = batched_warp_sum_f32(d0 * d0);

        if (e1 != e0) {
            const float s1 = batched_ue8m0_to_f32(static_cast<uint8_t>(e1));
            const float inv1 = batched_ue8m0_to_f32(static_cast<uint8_t>(254 - e1));
            float q1 = 0.0f;
            const uint8_t nib1 = batched_f32_to_e2m1_signed(v * inv1, q1);
            const float d1 = q1 * s1 - v;
            const float mse1 = batched_warp_sum_f32(d1 * d1);
            if (mse1 < mse0) {
                e_best = static_cast<uint8_t>(e1);
                nib = nib1;
            } else {
                e_best = static_cast<uint8_t>(e0);
                nib = nib0;
            }
        } else {
            e_best = static_cast<uint8_t>(e0);
            nib = nib0;
        }
    }

    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(nib), 1, 32);
    const uint32_t byte_val = static_cast<uint32_t>(nib) | (pair_hi << 4);
    const uint32_t b0 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 0u, 32);
    const uint32_t b1 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 2u, 32);
    const uint32_t b2 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 4u, 32);
    const uint32_t b3 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 6u, 32);
    if (lane < 4u) {
        const uint32_t packed = (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
        reinterpret_cast<uint32_t*>(dst_fp4)[(blk << 2) + lane] = packed;
    }
    if (lane == 0u) {
        dst_sc[blk] = e_best;
    }
}

// =============================================================================
// 2. Blackwell sm_120a Batched Dense NVFP4 GEMM (scale_vec::4X, TM=32/64)
//    TM=32, BN=64 (128 threads, 2M x 2N warps) for batch <= 32
//    TM=64, BN=128 (256 threads, 2M x 4N warps) for batch > 32
// =============================================================================

template <int TM, int BN>
__global__ void __launch_bounds__((TM == 32) ? 128 : 256, (TM == 32) ? 4 : 2)
w4a4_batched_dense_nvfp4_kernel(const uint8_t* __restrict__ x_data,
                                const uint8_t* __restrict__ x_gs,
                                const uint8_t* __restrict__ w_data,
                                const uint8_t* __restrict__ w_gs,
                                const float* __restrict__ x_rs,
                                const float* __restrict__ w_rs,
                                float* __restrict__ y_out,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
    static_assert((TM == 32 && BN == 64) || (TM == 64 && BN == 128));
    constexpr int kMT = (TM == 32) ? 1 : 2;
    constexpr int kWN = BN / 32;  // 2 or 4

    const uint32_t bn0 = blockIdx.x * static_cast<uint32_t>(BN);
    const uint32_t bm0 = blockIdx.y * static_cast<uint32_t>(TM);
    if (bm0 >= batch || bn0 >= rows) return;

    struct alignas(128) Dense4XSmem {
        unsigned char a[2][TM * 64];
        unsigned char b[2][BN * 64];
        unsigned char sca[2][TM * 8];
        unsigned char scb[2][BN * 8];
    };
    __shared__ Dense4XSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = (TM == 32) ? (warp >> 1) : (warp >> 2);  // 0..1
    const int wn = warp & (kWN - 1);                         // 0..1 or 0..3

    const uint32_t code_row = batched_opaque_u32(cols >> 1);
    const uint32_t scale_row = batched_opaque_u32(cols >> 4);
    const int ks_total = static_cast<int>(cols >> 7);

    const int ar = tid >> 2;  // 0..31 (TM=32) or 0..63 (TM=64)
    const int ac = tid & 3;   // 0..3
    const uint32_t xr = bm0 + static_cast<uint32_t>(ar);
    const uint32_t wr0 = bn0 + static_cast<uint32_t>(ar);
    const uint32_t wr1 = bn0 + static_cast<uint32_t>(ar + TM);
    const int xb = (xr < batch) ? 16 : 0;
    const int wb0 = (wr0 < rows) ? 16 : 0;
    const int wb1 = (wr1 < rows) ? 16 : 0;
    const uint32_t x_sc_r = bm0 + static_cast<uint32_t>(tid);
    const int x_sc_b = (tid < TM && x_sc_r < batch) ? 8 : 0;
    const int w_sc_loc = tid - TM;
    const uint32_t w_sc_r = bn0 + static_cast<uint32_t>(w_sc_loc);
    const int w_sc_b = (w_sc_loc >= 0 && w_sc_loc < BN && w_sc_r < rows) ? 8 : 0;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto issue_stage = [&](int stage, int ks) {
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16_z<l2::Evict::none>(
            smem.a[stage] + batched_swz64(ar, ac),
            x_data + static_cast<size_t>((xr < batch) ? xr : 0u) * code_row + koff, xb, pol_none);
        l2::cp_async16_z<l2::Evict::first>(
            smem.b[stage] + batched_swz64(ar, ac),
            w_data + static_cast<size_t>((wr0 < rows) ? wr0 : 0u) * code_row + koff, wb0, pol_first);
        l2::cp_async16_z<l2::Evict::first>(
            smem.b[stage] + batched_swz64(ar + TM, ac),
            w_data + static_cast<size_t>((wr1 < rows) ? wr1 : 0u) * code_row + koff, wb1, pol_first);
        if (tid < TM) {
            const uint32_t sr = (x_sc_r < batch) ? x_sc_r : 0u;
            batched_cp_async8(smem.sca[stage] + tid * 8,
                              x_gs + static_cast<size_t>(sr) * scale_row + static_cast<size_t>(ks) * 8u, x_sc_b);
        } else if (w_sc_loc < BN) {
            const uint32_t sr = (w_sc_r < rows) ? w_sc_r : 0u;
            batched_cp_async8(smem.scb[stage] + w_sc_loc * 8,
                              w_gs + static_cast<size_t>(sr) * scale_row + static_cast<size_t>(ks) * 8u, w_sc_b);
        }
        batched_cp_commit();
    };

    issue_stage(0, 0);
    if (ks_total > 1) issue_stage(1, 1);

    float acc[kMT][4][4] = {};
    const int wm_base = wm * (kMT * 16);
    const int wn_base = wn * 32;
    const int sa_row = (kMT == 1)
                           ? (wm_base + mg + (mc & 1) * 8)
                           : (wm_base + (mc >> 1) * 16 + mg + (mc & 1) * 8);
    const int sb_row = wn_base + mc * 8 + mg;

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) batched_cp_wait<1>();
        else batched_cp_wait<0>();
        __syncthreads();

        const unsigned char* as_p = smem.a[stage];
        const unsigned char* bs_p = smem.b[stage];
        const unsigned char* scas = smem.sca[stage];
        const unsigned char* scbs = smem.scb[stage];

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(scas + sa_row * 8 + kk * 4);
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(scbs + sb_row * 8 + kk * 4);

            unsigned b_reg[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wn_base + nt * 8 + (lane & 7);
                const int bseg = kk * 2 + ((lane >> 3) & 1);
                batched_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1],
                                    batched_smem_u32(bs_p + batched_swz64(br, bseg)));
            }

            batched_static_for<kMT>([&](auto mt_c) {
                constexpr int mt = mt_c.value;
                unsigned a0, a1, a2, a3;
                const int r = wm_base + mt * 16 + (lane & 15);
                const int seg = kk * 2 + (lane >> 4);
                batched_ldmatrix_x4(a0, a1, a2, a3, batched_smem_u32(as_p + batched_swz64(r, seg)));
                batched_mma_nvfp4_4x<mt, 0>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                            a0, a1, a2, a3, b_reg[0][0], b_reg[0][1], sfa, sfb);
                batched_mma_nvfp4_4x<mt, 1>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                            a0, a1, a2, a3, b_reg[1][0], b_reg[1][1], sfa, sfb);
                batched_mma_nvfp4_4x<mt, 2>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                                            a0, a1, a2, a3, b_reg[2][0], b_reg[2][1], sfa, sfb);
                batched_mma_nvfp4_4x<mt, 3>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3],
                                            a0, a1, a2, a3, b_reg[3][0], b_reg[3][1], sfa, sfb);
            });
        }

        __syncthreads();
        if (ks + 2 < ks_total) {
            issue_stage(stage, ks + 2);
        }
    }

    float w_sc0[4], w_sc1[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const uint32_t col = bn0 + static_cast<uint32_t>(wn_base + nt * 8 + mc * 2);
        w_sc0[nt] = (col < rows) ? __ldg(w_rs + col) : 0.0f;
        w_sc1[nt] = (col + 1u < rows) ? __ldg(w_rs + col + 1u) : 0.0f;
    }

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const uint32_t t0 = bm0 + static_cast<uint32_t>(wm_base + mt * 16 + mg);
        const uint32_t t1 = t0 + 8u;
        const float x0 = (t0 < batch) ? __ldg(x_rs + t0) : 0.0f;
        const float x1 = (t1 < batch) ? __ldg(x_rs + t1) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t col = bn0 + static_cast<uint32_t>(wn_base + nt * 8 + mc * 2);
            if (col + 1u < rows && ((rows & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(y_out) & 7u) == 0u)) {
                if (t0 < batch) {
                    *reinterpret_cast<float2*>(y_out + static_cast<size_t>(t0) * rows + col) =
                        make_float2(acc[mt][nt][0] * x0 * w_sc0[nt], acc[mt][nt][1] * x0 * w_sc1[nt]);
                }
                if (t1 < batch) {
                    *reinterpret_cast<float2*>(y_out + static_cast<size_t>(t1) * rows + col) =
                        make_float2(acc[mt][nt][2] * x1 * w_sc0[nt], acc[mt][nt][3] * x1 * w_sc1[nt]);
                }
            } else {
                if (t0 < batch) {
                    if (col < rows) y_out[static_cast<size_t>(t0) * rows + col] = acc[mt][nt][0] * x0 * w_sc0[nt];
                    if (col + 1u < rows) y_out[static_cast<size_t>(t0) * rows + col + 1u] = acc[mt][nt][1] * x0 * w_sc1[nt];
                }
                if (t1 < batch) {
                    if (col < rows) y_out[static_cast<size_t>(t1) * rows + col] = acc[mt][nt][2] * x1 * w_sc0[nt];
                    if (col + 1u < rows) y_out[static_cast<size_t>(t1) * rows + col + 1u] = acc[mt][nt][3] * x1 * w_sc1[nt];
                }
            }
        }
    }
#else
    (void)x_data; (void)x_gs; (void)w_data; (void)w_gs; (void)x_rs; (void)w_rs;
    (void)y_out; (void)batch; (void)rows; (void)cols;
    __trap();
#endif
}

// =============================================================================
// 3. Blackwell sm_120a Batched Dense MXFP4 GEMM (scale_vec::2X, TM=32/64)
// =============================================================================

template <int TM, int BN>
__global__ void __launch_bounds__((TM == 32) ? 128 : 256, (TM == 32) ? 4 : 2)
w4a4_batched_dense_mxfp4_kernel(const uint8_t* __restrict__ x_fp4,
                                const uint8_t* __restrict__ x_sc,
                                const uint8_t* __restrict__ w_fp4,
                                const uint8_t* __restrict__ w_sc,
                                float* __restrict__ y_out,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
    static_assert((TM == 32 && BN == 64) || (TM == 64 && BN == 128));
    constexpr int kMT = (TM == 32) ? 1 : 2;
    constexpr int kWN = BN / 32;

    const uint32_t bn0 = blockIdx.x * static_cast<uint32_t>(BN);
    const uint32_t bm0 = blockIdx.y * static_cast<uint32_t>(TM);
    if (bm0 >= batch || bn0 >= rows) return;

    struct alignas(128) Dense2XSmem {
        unsigned char a[2][TM * 64];
        unsigned char b[2][BN * 64];
        unsigned char sca[2][TM * 4];
        unsigned char scb[2][BN * 4];
    };
    __shared__ Dense2XSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = (TM == 32) ? (warp >> 1) : (warp >> 2);
    const int wn = warp & (kWN - 1);

    const uint32_t code_row = batched_opaque_u32(cols >> 1);
    const uint32_t scale_row = batched_opaque_u32(cols >> 5);
    const int ks_total = static_cast<int>(cols >> 7);

    const int ar = tid >> 2;
    const int ac = tid & 3;
    const uint32_t xr = bm0 + static_cast<uint32_t>(ar);
    const uint32_t wr0 = bn0 + static_cast<uint32_t>(ar);
    const uint32_t wr1 = bn0 + static_cast<uint32_t>(ar + TM);
    const int xb = (xr < batch) ? 16 : 0;
    const int wb0 = (wr0 < rows) ? 16 : 0;
    const int wb1 = (wr1 < rows) ? 16 : 0;
    const uint32_t x_sc_r = bm0 + static_cast<uint32_t>(tid);
    const int x_sc_b = (tid < TM && x_sc_r < batch) ? 4 : 0;
    const int w_sc_loc = tid - TM;
    const uint32_t w_sc_r = bn0 + static_cast<uint32_t>(w_sc_loc);
    const int w_sc_b = (w_sc_loc >= 0 && w_sc_loc < BN && w_sc_r < rows) ? 4 : 0;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto issue_stage = [&](int stage, int ks) {
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16_z<l2::Evict::none>(
            smem.a[stage] + batched_swz64(ar, ac),
            x_fp4 + static_cast<size_t>((xr < batch) ? xr : 0u) * code_row + koff, xb, pol_none);
        l2::cp_async16_z<l2::Evict::first>(
            smem.b[stage] + batched_swz64(ar, ac),
            w_fp4 + static_cast<size_t>((wr0 < rows) ? wr0 : 0u) * code_row + koff, wb0, pol_first);
        l2::cp_async16_z<l2::Evict::first>(
            smem.b[stage] + batched_swz64(ar + TM, ac),
            w_fp4 + static_cast<size_t>((wr1 < rows) ? wr1 : 0u) * code_row + koff, wb1, pol_first);
        if (tid < TM) {
            const uint32_t sr = (x_sc_r < batch) ? x_sc_r : 0u;
            batched_cp_async4(smem.sca[stage] + tid * 4,
                              x_sc + static_cast<size_t>(sr) * scale_row + static_cast<size_t>(ks) * 4u, x_sc_b);
        } else if (w_sc_loc < BN) {
            const uint32_t sr = (w_sc_r < rows) ? w_sc_r : 0u;
            batched_cp_async4(smem.scb[stage] + w_sc_loc * 4,
                              w_sc + static_cast<size_t>(sr) * scale_row + static_cast<size_t>(ks) * 4u, w_sc_b);
        }
        batched_cp_commit();
    };

    issue_stage(0, 0);
    if (ks_total > 1) issue_stage(1, 1);

    float acc[kMT][4][4] = {};
    const int wm_base = wm * (kMT * 16);
    const int wn_base = wn * 32;
    const int sa_row = (kMT == 1)
                           ? (wm_base + mg + (mc & 1) * 8)
                           : (wm_base + (mc >> 1) * 16 + mg + (mc & 1) * 8);
    const int sb_row = wn_base + mc * 8 + mg;

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) batched_cp_wait<1>();
        else batched_cp_wait<0>();
        __syncthreads();

        const unsigned char* as_p = smem.a[stage];
        const unsigned char* bs_p = smem.b[stage];
        const uint32_t sfa = *reinterpret_cast<const uint32_t*>(smem.sca[stage] + sa_row * 4);
        const uint32_t sfb = *reinterpret_cast<const uint32_t*>(smem.scb[stage] + sb_row * 4);

        // kk = 0 (k = 0..63, Bid = 0)
        {
            unsigned b_reg[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wn_base + nt * 8 + (lane & 7);
                const int bseg = (lane >> 3) & 1;
                batched_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1],
                                    batched_smem_u32(bs_p + batched_swz64(br, bseg)));
            }
            batched_static_for<kMT>([&](auto mt_c) {
                constexpr int mt = mt_c.value;
                unsigned a0, a1, a2, a3;
                const int r = wm_base + mt * 16 + (lane & 15);
                const int seg = lane >> 4;
                batched_ldmatrix_x4(a0, a1, a2, a3, batched_smem_u32(as_p + batched_swz64(r, seg)));
                batched_mma_mxfp4_2x<0, mt, 0>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                               a0, a1, a2, a3, b_reg[0][0], b_reg[0][1], sfa, sfb);
                batched_mma_mxfp4_2x<0, mt, 1>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                               a0, a1, a2, a3, b_reg[1][0], b_reg[1][1], sfa, sfb);
                batched_mma_mxfp4_2x<0, mt, 2>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                                               a0, a1, a2, a3, b_reg[2][0], b_reg[2][1], sfa, sfb);
                batched_mma_mxfp4_2x<0, mt, 3>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3],
                                               a0, a1, a2, a3, b_reg[3][0], b_reg[3][1], sfa, sfb);
            });
        }
        // kk = 1 (k = 64..127, Bid = 2)
        {
            unsigned b_reg[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = wn_base + nt * 8 + (lane & 7);
                const int bseg = 2 + ((lane >> 3) & 1);
                batched_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1],
                                    batched_smem_u32(bs_p + batched_swz64(br, bseg)));
            }
            batched_static_for<kMT>([&](auto mt_c) {
                constexpr int mt = mt_c.value;
                unsigned a0, a1, a2, a3;
                const int r = wm_base + mt * 16 + (lane & 15);
                const int seg = 2 + (lane >> 4);
                batched_ldmatrix_x4(a0, a1, a2, a3, batched_smem_u32(as_p + batched_swz64(r, seg)));
                batched_mma_mxfp4_2x<2, mt, 0>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                               a0, a1, a2, a3, b_reg[0][0], b_reg[0][1], sfa, sfb);
                batched_mma_mxfp4_2x<2, mt, 1>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                               a0, a1, a2, a3, b_reg[1][0], b_reg[1][1], sfa, sfb);
                batched_mma_mxfp4_2x<2, mt, 2>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                                               a0, a1, a2, a3, b_reg[2][0], b_reg[2][1], sfa, sfb);
                batched_mma_mxfp4_2x<2, mt, 3>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3],
                                               a0, a1, a2, a3, b_reg[3][0], b_reg[3][1], sfa, sfb);
            });
        }

        __syncthreads();
        if (ks + 2 < ks_total) {
            issue_stage(stage, ks + 2);
        }
    }

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const uint32_t t0 = bm0 + static_cast<uint32_t>(wm_base + mt * 16 + mg);
        const uint32_t t1 = t0 + 8u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t col = bn0 + static_cast<uint32_t>(wn_base + nt * 8 + mc * 2);
            if (col + 1u < rows && ((rows & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(y_out) & 7u) == 0u)) {
                if (t0 < batch) {
                    *reinterpret_cast<float2*>(y_out + static_cast<size_t>(t0) * rows + col) =
                        make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                }
                if (t1 < batch) {
                    *reinterpret_cast<float2*>(y_out + static_cast<size_t>(t1) * rows + col) =
                        make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                }
            } else {
                if (t0 < batch) {
                    if (col < rows) y_out[static_cast<size_t>(t0) * rows + col] = acc[mt][nt][0];
                    if (col + 1u < rows) y_out[static_cast<size_t>(t0) * rows + col + 1u] = acc[mt][nt][1];
                }
                if (t1 < batch) {
                    if (col < rows) y_out[static_cast<size_t>(t1) * rows + col] = acc[mt][nt][2];
                    if (col + 1u < rows) y_out[static_cast<size_t>(t1) * rows + col + 1u] = acc[mt][nt][3];
                }
            }
        }
    }
#else
    (void)x_fp4; (void)x_sc; (void)w_fp4; (void)w_sc;
    (void)y_out; (void)batch; (void)rows; (void)cols;
    __trap();
#endif
}

// =============================================================================
// 4. Blackwell sm_120a Batched Grouped MoE NVFP4 GEMM (scale_vec::4X, TM=32)
// =============================================================================

__global__ void w4a4_batched_zero_f32_kernel(float* __restrict__ dst, uint32_t n) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (idx + 3u < n) {
        *reinterpret_cast<float4*>(dst + idx) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        for (uint32_t i = idx; i < n; ++i) dst[i] = 0.0f;
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256)
build_batched_moe_tile_table_t32_kernel(const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        uint32_t max_unique,
                                        const uint32_t* __restrict__ num_unique_dev,
                                        uint32_t max_tiles,
                                        int4* __restrict__ tiles_out,
                                        uint32_t* __restrict__ tiles_n_out) {
    ::extensa::pdl_wait();
    __shared__ uint32_t s_warp_sum[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nu = num_unique_dev ? min(detail::ld_coherent_u32(num_unique_dev), max_unique) : max_unique;

    uint32_t base_tile = 0u;
    for (uint32_t u_base = 0u; u_base < nu; u_base += 256u) {
        const uint32_t u = u_base + tid;
        const uint32_t cnt = (u < nu) ? detail::ld_coherent_u32(unique_cnt + u) : 0u;
        const uint32_t nt = (cnt + 31u) >> 5;

        uint32_t x = nt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, x, off, 32);
            if (lane >= static_cast<uint32_t>(off)) x += y;
        }
        if (lane == 31u) s_warp_sum[warp] = x;
        __syncthreads();

        if (warp == 0u) {
            uint32_t wv = (lane < 8u) ? s_warp_sum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, wv, off, 32);
                if (lane >= static_cast<uint32_t>(off)) wv += y;
            }
            if (lane < 8u) s_warp_sum[lane] = wv;
        }
        __syncthreads();

        const uint32_t warp_excl = (warp > 0u) ? s_warp_sum[warp - 1u] : 0u;
        const uint32_t excl = base_tile + warp_excl + (x - nt);
        if (nt > 0u) {
            const uint32_t off0 = detail::ld_coherent_u32(unique_off + u);
            for (uint32_t k = 0u; k < nt; ++k) {
                const uint32_t idx = excl + k;
                if (idx < max_tiles) {
                    const uint32_t rem = cnt - k * 32u;
                    const uint32_t tc = (rem < 32u) ? rem : 32u;
                    tiles_out[idx] = make_int4(static_cast<int>(u),
                                               static_cast<int>(off0 + k * 32u),
                                               static_cast<int>(tc), 0);
                }
            }
        }
        base_tile += s_warp_sum[7];
        __syncthreads();
    }

    if (tid == 0u) {
        *tiles_n_out = (base_tile < max_tiles) ? base_tile : max_tiles;
    }
    ::extensa::pdl_trigger();
}

template <bool HasSoftcap, bool Sc6>
__global__ void __launch_bounds__(256, 2)
w4a4_batched_moe_gate_up_t32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ pair_tok,
                                    const int4* __restrict__ tiles,
                                    const uint32_t* __restrict__ tiles_n,
                                    const uint8_t* __restrict__ x_c,
                                    const uint8_t* __restrict__ x_s,
                                    const float* __restrict__ x_rs,
                                    uint8_t* __restrict__ inter_c,
                                    uint8_t* __restrict__ inter_s,
                                    float* __restrict__ inter_s2_blk,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t meta_off,
                                    float gate_softcap,
                                    float up_softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
    ::extensa::pdl_wait();
    const uint32_t ntiles_n = inter_size >> 6;  // inter_size / 64
    const uint32_t total_work = detail::ld_coherent_u32(tiles_n) * ntiles_n;
    if (blockIdx.x >= total_work) {
        ::extensa::pdl_trigger();
        return;
    }

    struct PipeSmem {
        alignas(128) unsigned char a[2][32 * 64];     //  4096 B
        alignas(128) unsigned char w[2][128 * 64];    // 16384 B
        alignas(16) unsigned char sca[2][32 * 8];     //   512 B
        alignas(16) unsigned char scw[2][128 * 8];    //  2048 B -> 23040 B
    };
    struct EpiSmem {
        float gate[32][68];  // 8704 B
        float up[32][68];    // 8704 B -> 17408 B <= 23040 B
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "TM=32 Gate+Up epilogue fits in PipeSmem");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[32];
    __shared__ float s_a_rs[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 16 tokens/warp
    const int wn = warp & 3;   // 0..1 = Gate [0..63], 2..3 = Up [0..63]

    const uint32_t code_row = batched_opaque_u32(hidden_size >> 1);
    const uint32_t scale_row = batched_opaque_u32(hidden_size >> 4);
    const uint32_t scale_row_sc6 = batched_opaque_u32(((hidden_size >> 4) * 3u) >> 2);
    const int ks_total = static_cast<int>(hidden_size >> 7);

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;
    const int wm_base = wm * 16;
    const int wn_base = wn * 32;
    const int sa_row = wm_base + mg + (mc & 1) * 8;
    const int sb_row = wn_base + mc * 8 + mg;

#pragma unroll 1
    for (uint32_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const uint32_t tile_idx = work / ntiles_n;
        const uint32_t n_tile = work - tile_idx * ntiles_n;
        const int4 tile = tiles[tile_idx];
        const uint32_t u_idx = static_cast<uint32_t>(tile.x);
        const uint32_t pb = static_cast<uint32_t>(tile.y);
        const int n = tile.z;
        const uint32_t m0 = n_tile * 64u;

        if (tid < n) {
            const uint32_t tok = detail::ld_coherent_u32(pair_tok + pb + static_cast<uint32_t>(tid));
            s_tok[tid] = tok;
            s_a_rs[tid] = detail::ld_coherent_f32(x_rs + tok);
        }
        __syncthreads();

        const uint8_t* slot = unique_slots[u_idx];
        const uint32_t sc6_bases = Sc6 ? *reinterpret_cast<const uint32_t*>(slot + meta_off + 28u) : 0u;
        const uint32_t g_base = sc6_bases & 0xFFu;
        const uint32_t u_base = (sc6_bases >> 8) & 0xFFu;
        const uint8_t* wg_tile = slot + gate_data_off + static_cast<size_t>(m0) * code_row;
        const uint8_t* wu_tile = slot + up_data_off + static_cast<size_t>(m0) * code_row;
        const uint8_t* sg_tile = slot + gate_scale_off + static_cast<size_t>(m0) * (Sc6 ? scale_row_sc6 : scale_row);
        const uint8_t* su_tile = slot + up_scale_off + static_cast<size_t>(m0) * (Sc6 ? scale_row_sc6 : scale_row);

        const uint32_t src_a = (ar < n) ? s_tok[ar] : 0u;
        const int ab = (ar < n) ? 16 : 0;
        const uint32_t sc_a_src = (tid < 32 && tid < n) ? s_tok[tid] : 0u;
        const int sc_a_b = (tid < 32 && tid < n) ? 8 : 0;

        auto stage_tile = [&](int stage, int ks) {
            unsigned char* as_p = smem.pipe.a[stage];
            unsigned char* ws_p = smem.pipe.w[stage];
            unsigned char* scas = smem.pipe.sca[stage];
            unsigned char* scws = smem.pipe.scw[stage];
            const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
            if (ar < 32) {
                l2::cp_async16_z<l2::Evict::none>(
                    as_p + batched_swz64(ar, ac), x_c + static_cast<size_t>(src_a) * code_row + koff, ab, pol_none);
            }
            l2::cp_async16<l2::Evict::first>(
                ws_p + batched_swz64(ar, ac), wg_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
            l2::cp_async16<l2::Evict::first>(
                ws_p + batched_swz64(ar + 64, ac), wu_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
            if (tid < 32) {
                batched_cp_async8(scas + tid * 8,
                                  x_s + static_cast<size_t>(sc_a_src) * scale_row + static_cast<size_t>(ks) * 8u, sc_a_b);
            } else if (tid >= 128 && tid < 192) {
                const int r = tid - 128;
                if constexpr (Sc6) {
                    *reinterpret_cast<uint2*>(scws + r * 8) =
                        batched_sc6_load_8_u2(sg_tile + static_cast<size_t>(r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u,
                                              g_base);
                } else {
                    batched_cp_async8(scws + r * 8,
                                      sg_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
                }
            } else if (tid >= 192) {
                const int r = tid - 192;
                if constexpr (Sc6) {
                    *reinterpret_cast<uint2*>(scws + (r + 64) * 8) =
                        batched_sc6_load_8_u2(su_tile + static_cast<size_t>(r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u,
                                              u_base);
                } else {
                    batched_cp_async8(scws + (r + 64) * 8,
                                      su_tile + static_cast<size_t>(r) * scale_row + static_cast<size_t>(ks) * 8u, 8);
                }
            }
            batched_cp_commit();
        };

        stage_tile(0, 0);
        if (ks_total > 1) stage_tile(1, 1);

        float acc[4][4] = {};
        const bool m_valid = (wm_base < n);

#pragma unroll 1
        for (int ks = 0; ks < ks_total; ++ks) {
            const int stage = ks & 1;
            if (ks + 1 < ks_total) batched_cp_wait<1>();
            else batched_cp_wait<0>();
            __syncthreads();

            if (m_valid) {
                const unsigned char* as_p = smem.pipe.a[stage];
                const unsigned char* ws_p = smem.pipe.w[stage];
                const unsigned char* scas = smem.pipe.sca[stage];
                const unsigned char* scws = smem.pipe.scw[stage];
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const uint32_t sfa = *reinterpret_cast<const uint32_t*>(scas + sa_row * 8 + kk * 4);
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(scws + sb_row * 8 + kk * 4);
                    unsigned a0, a1, a2, a3;
                    batched_ldmatrix_x4(a0, a1, a2, a3,
                                        batched_smem_u32(as_p + batched_swz64(wm_base + (lane & 15), kk * 2 + (lane >> 4))));
                    unsigned b_reg[4][2];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        batched_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1],
                                            batched_smem_u32(ws_p + batched_swz64(br, bseg)));
                    }
                    batched_mma_nvfp4_4x<0, 0>(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                                               a0, a1, a2, a3, b_reg[0][0], b_reg[0][1], sfa, sfb);
                    batched_mma_nvfp4_4x<0, 1>(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                               a0, a1, a2, a3, b_reg[1][0], b_reg[1][1], sfa, sfb);
                    batched_mma_nvfp4_4x<0, 2>(acc[2][0], acc[2][1], acc[2][2], acc[2][3],
                                               a0, a1, a2, a3, b_reg[2][0], b_reg[2][1], sfa, sfb);
                    batched_mma_nvfp4_4x<0, 3>(acc[3][0], acc[3][1], acc[3][2], acc[3][3],
                                               a0, a1, a2, a3, b_reg[3][0], b_reg[3][1], sfa, sfb);
                }
            }

            __syncthreads();
            if (ks + 2 < ks_total) {
                stage_tile(stage, ks + 2);
            }
        }

        const auto* meta = reinterpret_cast<const detail::ExpertMetaPod*>(slot + meta_off);
        const bool is_up = (wn >= 2);
        const float w_s2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
        const int col_base = (wn & 1) * 32;
        float (*dst_mat)[68] = is_up ? smem.epi.up : smem.epi.gate;

        if (m_valid) {
#pragma unroll
            for (int rhalf = 0; rhalf < 2; ++rhalf) {
                const int loc_r = wm_base + mg + rhalf * 8;
                if (loc_r >= n) continue;
                const float sc = w_s2 * s_a_rs[loc_r];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl = col_base + nt * 8 + mc * 2;
                    dst_mat[loc_r][cl] = acc[nt][2 * rhalf] * sc;
                    dst_mat[loc_r][cl + 1] = acc[nt][2 * rhalf + 1] * sc;
                }
            }
        }
        __syncthreads();

        if (tid < 128) {
            const int q_row = tid >> 2;
            const int q_grp = tid & 3;
            float v[16];
            float bmax = 0.0f;
            if (q_row < n) {
                const float4* g4 = reinterpret_cast<const float4*>(&smem.epi.gate[q_row][q_grp * 16]);
                const float4* u4 = reinterpret_cast<const float4*>(&smem.epi.up[q_row][q_grp * 16]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 gf = g4[j];
                    const float4 uf = u4[j];
                    float r0, r1, r2, r3;
                    if constexpr (HasSoftcap) {
                        r0 = detail::gated_swiglu_act(gf.x, uf.x, gate_softcap, up_softcap);
                        r1 = detail::gated_swiglu_act(gf.y, uf.y, gate_softcap, up_softcap);
                        r2 = detail::gated_swiglu_act(gf.z, uf.z, gate_softcap, up_softcap);
                        r3 = detail::gated_swiglu_act(gf.w, uf.w, gate_softcap, up_softcap);
                    } else {
                        r0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
                        r1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
                        r2 = (gf.z / (1.0f + __expf(-gf.z))) * uf.z;
                        r3 = (gf.w / (1.0f + __expf(-gf.w))) * uf.w;
                    }
                    v[j * 4 + 0] = r0;
                    v[j * 4 + 1] = r1;
                    v[j * 4 + 2] = r2;
                    v[j * 4 + 3] = r3;
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
                }
            }
            float bmax64 = bmax;
            bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 1));
            bmax64 = fmaxf(bmax64, __shfl_xor_sync(0xffffffffu, bmax64, 2));
            const float s2_blk = (bmax64 > 0.0f) ? (bmax64 / (6.0f * 240.0f)) : 0.0f;

            uint8_t sh = 0u;
            if (q_row < n) {
                const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(q_row));
                const size_t coff = p * (inter_size >> 1) + (m0 >> 1) + static_cast<size_t>(q_grp) * 8u;
                batched_quant_block16_46(v, bmax, s2_blk, inter_c + coff, sh);
            }
            const uint32_t sh0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 0);
            const uint32_t sh1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 1);
            const uint32_t sh2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 2);
            const uint32_t sh3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh), (lane & ~3) | 3);
            if (q_row < n && q_grp == 0) {
                const size_t p = static_cast<size_t>(pb + static_cast<uint32_t>(q_row));
                const size_t soff = p * (inter_size >> 4) + (m0 >> 4);
                *reinterpret_cast<uint32_t*>(inter_s + soff) = sh0 | (sh1 << 8) | (sh2 << 16) | (sh3 << 24);
                inter_s2_blk[p * (inter_size >> 6) + n_tile] = s2_blk;
            }
        }
        if (work + gridDim.x < total_work) __syncthreads();
    }
    ::extensa::pdl_trigger();
#else
    (void)unique_slots; (void)pair_tok; (void)tiles; (void)tiles_n;
    (void)x_c; (void)x_s; (void)x_rs; (void)inter_c; (void)inter_s; (void)inter_s2_blk;
    (void)hidden_size; (void)inter_size;
    (void)gate_data_off; (void)gate_scale_off; (void)up_data_off; (void)up_scale_off; (void)meta_off;
    (void)gate_softcap; (void)up_softcap;
    __trap();
#endif
}

template <bool Sc6>
__global__ void __launch_bounds__(256, 2)
w4a4_batched_moe_down_accum_t32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const int4* __restrict__ tiles,
                                       const uint32_t* __restrict__ tiles_n,
                                       const uint8_t* __restrict__ inter_c,
                                       const uint8_t* __restrict__ inter_s,
                                       const float* __restrict__ inter_s2_blk,
                                       float* __restrict__ out,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
    ::extensa::pdl_wait();
    const uint32_t ntiles_n = hidden_size >> 7;  // hidden_size / 128
    const uint32_t total_work = detail::ld_coherent_u32(tiles_n) * ntiles_n;
    if (blockIdx.x >= total_work) {
        ::extensa::pdl_trigger();
        return;
    }

    struct PipeSmem {
        alignas(128) unsigned char a[2][32 * 64];     //  4096 B
        alignas(128) unsigned char w[2][128 * 64];    // 16384 B
        alignas(16) unsigned char sca[2][32 * 8];     //   512 B
        alignas(16) unsigned char scw[2][128 * 8];    //  2048 B
        alignas(16) float s2_blk[2][32][2];           //   512 B -> 23552 B
    };
    struct EpiSmem {
        float out_tile[32][132];                      // 16896 B <= 23552 B
    };
    static_assert(sizeof(EpiSmem) <= sizeof(PipeSmem), "TM=32 Down epilogue fits in PipeSmem");
    __shared__ union {
        PipeSmem pipe;
        EpiSmem epi;
    } smem;
    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 16 tokens/warp
    const int wn = warp & 3;   // 0..3 -> 32 hidden cols/warp

    const uint32_t code_row = batched_opaque_u32(inter_size >> 1);
    const uint32_t scale_row = batched_opaque_u32(inter_size >> 4);
    const uint32_t scale_row_sc6 = batched_opaque_u32(((inter_size >> 4) * 3u) >> 2);
    const uint32_t num_k64 = batched_opaque_u32(inter_size >> 6);
    const int ks_total = static_cast<int>(inter_size >> 7);

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const int sc_w_r = tid - 128;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;
    const int wm_base = wm * 16;
    const int wn_base = wn * 32;
    const int sa_row = wm_base + mg + (mc & 1) * 8;
    const int sb_row = wn_base + mc * 8 + mg;

#pragma unroll 1
    for (uint32_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const uint32_t tile_idx = work / ntiles_n;
        const uint32_t n_tile = work - tile_idx * ntiles_n;
        const int4 tile = tiles[tile_idx];
        const uint32_t u_idx = static_cast<uint32_t>(tile.x);
        const uint32_t pb = static_cast<uint32_t>(tile.y);
        const int n = tile.z;
        const uint32_t n0 = n_tile * 128u;

        const uint8_t* slot = unique_slots[u_idx];
        const auto* meta = reinterpret_cast<const detail::ExpertMetaPod*>(slot + meta_off);
        const float d_sc2 = meta->down_weight_scale2;
        if (tid < n) {
            const uint32_t p = pb + static_cast<uint32_t>(tid);
            s_tok[tid] = detail::ld_coherent_u32(pair_tok + p);
            s_w[tid] = detail::ld_coherent_f32(pair_w + p) * d_sc2;
        }
        __syncthreads();

        const uint32_t sc6_bases = Sc6 ? *reinterpret_cast<const uint32_t*>(slot + meta_off + 28u) : 0u;
        const uint32_t d_base = (sc6_bases >> 16) & 0xFFu;
        const uint8_t* w_code_tile = slot + down_data_off + static_cast<size_t>(n0) * code_row;
        const uint8_t* w_scale_tile = slot + down_scale_off + static_cast<size_t>(n0) * (Sc6 ? scale_row_sc6 : scale_row);

        const uint32_t src_p = (ar < n) ? (pb + static_cast<uint32_t>(ar)) : pb;
        const int ab = (ar < n) ? 16 : 0;
        const uint32_t sc_a_p = (tid < 32 && tid < n) ? (pb + static_cast<uint32_t>(tid)) : pb;
        const int sc_a_b = (tid < 32 && tid < n) ? 8 : 0;

        auto stage_tile = [&](int stage, int ks) {
            unsigned char* as_p = smem.pipe.a[stage];
            unsigned char* ws_p = smem.pipe.w[stage];
            unsigned char* scas = smem.pipe.sca[stage];
            unsigned char* scws = smem.pipe.scw[stage];
            const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
            if (ar < 32) {
                l2::cp_async16_z<l2::Evict::none>(
                    as_p + batched_swz64(ar, ac), inter_c + static_cast<size_t>(src_p) * code_row + koff, ab, pol_none);
            }
            l2::cp_async16<l2::Evict::first>(
                ws_p + batched_swz64(ar, ac), w_code_tile + static_cast<size_t>(ar) * code_row + koff, pol_first);
            l2::cp_async16<l2::Evict::first>(
                ws_p + batched_swz64(ar + 64, ac), w_code_tile + static_cast<size_t>(ar + 64) * code_row + koff, pol_first);
            if (tid < 32) {
                batched_cp_async8(scas + tid * 8,
                                  inter_s + static_cast<size_t>(sc_a_p) * scale_row + static_cast<size_t>(ks) * 8u, sc_a_b);
                batched_cp_async8(&smem.pipe.s2_blk[stage][tid][0],
                                  inter_s2_blk + static_cast<size_t>(sc_a_p) * num_k64 + static_cast<size_t>(ks) * 2u,
                                  sc_a_b);
            } else if (sc_w_r >= 0) {
                if constexpr (Sc6) {
                    *reinterpret_cast<uint2*>(scws + sc_w_r * 8) =
                        batched_sc6_load_8_u2(
                            w_scale_tile + static_cast<size_t>(sc_w_r) * scale_row_sc6 + static_cast<size_t>(ks) * 6u,
                            d_base);
                } else {
                    batched_cp_async8(scws + sc_w_r * 8,
                                      w_scale_tile + static_cast<size_t>(sc_w_r) * scale_row + static_cast<size_t>(ks) * 8u,
                                      8);
                }
            }
            batched_cp_commit();
        };

        stage_tile(0, 0);
        if (ks_total > 1) stage_tile(1, 1);

        float acc[4][4] = {};
        const bool m_valid = (wm_base < n);

#pragma unroll 1
        for (int ks = 0; ks < ks_total; ++ks) {
            const int stage = ks & 1;
            if (ks + 1 < ks_total) batched_cp_wait<1>();
            else batched_cp_wait<0>();
            __syncthreads();

            if (m_valid) {
                const unsigned char* as_p = smem.pipe.a[stage];
                const unsigned char* ws_p = smem.pipe.w[stage];
                const unsigned char* scas = smem.pipe.sca[stage];
                const unsigned char* scws = smem.pipe.scw[stage];
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const uint32_t sfa = *reinterpret_cast<const uint32_t*>(scas + sa_row * 8 + kk * 4);
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(scws + sb_row * 8 + kk * 4);
                    const float s2_0 = smem.pipe.s2_blk[stage][wm_base + mg][kk];
                    const float s2_1 = smem.pipe.s2_blk[stage][wm_base + mg + 8][kk];

                    unsigned a0, a1, a2, a3;
                    batched_ldmatrix_x4(a0, a1, a2, a3,
                                        batched_smem_u32(as_p + batched_swz64(wm_base + (lane & 15), kk * 2 + (lane >> 4))));
                    unsigned b_reg[4][2];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        batched_ldmatrix_x2(b_reg[nt][0], b_reg[nt][1],
                                            batched_smem_u32(ws_p + batched_swz64(br, bseg)));
                    }
                    batched_static_for<4>([&](auto nt_c) {
                        constexpr int nt = nt_c.value;
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        batched_mma_nvfp4_4x<0, nt>(t0, t1, t2, t3, a0, a1, a2, a3,
                                                    b_reg[nt][0], b_reg[nt][1], sfa, sfb);
                        acc[nt][0] = fmaf(t0, s2_0, acc[nt][0]);
                        acc[nt][1] = fmaf(t1, s2_0, acc[nt][1]);
                        acc[nt][2] = fmaf(t2, s2_1, acc[nt][2]);
                        acc[nt][3] = fmaf(t3, s2_1, acc[nt][3]);
                    });
                }
            }

            __syncthreads();
            if (ks + 2 < ks_total) {
                stage_tile(stage, ks + 2);
            }
        }

        if (m_valid) {
#pragma unroll
            for (int rhalf = 0; rhalf < 2; ++rhalf) {
                const int loc_r = wm_base + mg + rhalf * 8;
                if (loc_r >= n) continue;
                const float w = s_w[loc_r];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl = wn_base + nt * 8 + mc * 2;
                    smem.epi.out_tile[loc_r][cl] = acc[nt][2 * rhalf] * w;
                    smem.epi.out_tile[loc_r][cl + 1] = acc[nt][2 * rhalf + 1] * w;
                }
            }
        }
        __syncthreads();

        const uint32_t r2_off = (static_cast<uint32_t>(tid) & 63u) * 2u;  // 0, 2, ..., 126
        const int t_lane = tid >> 6;                                      // 0..3
        for (int lt = t_lane; lt < n; lt += 4) {
            const uint32_t tok = s_tok[lt];
            const float2 v = *reinterpret_cast<const float2*>(&smem.epi.out_tile[lt][r2_off]);
            detail::moe_out_add2(out, nullptr, static_cast<size_t>(tok) * hidden_size + n0 + r2_off, v.x, v.y);
        }
        if (work + gridDim.x < total_work) __syncthreads();
    }
    ::extensa::pdl_trigger();
#else
    (void)unique_slots; (void)pair_tok; (void)pair_w; (void)tiles; (void)tiles_n;
    (void)inter_c; (void)inter_s; (void)inter_s2_blk; (void)out;
    (void)hidden_size; (void)inter_size; (void)down_data_off; (void)down_scale_off; (void)meta_off;
    __trap();
#endif
}

bool launch_nvfp4_quant_act(const float* x_f32_dev,
                            uint8_t* dst_data_dev,
                            uint8_t* dst_gs_dev,
                            float* dst_rs_dev,
                            uint32_t batch,
                            uint32_t cols,
                            bool apply_rht128,
                            cudaStream_t cs,
                            std::string& err) {
    if (cols <= 4096u) {
        if (apply_rht128) {
            batched_quantize_f32_to_nvfp4_fast_kernel<true><<<batch, 256u, 0, cs>>>(
                x_f32_dev, dst_data_dev, dst_gs_dev, dst_rs_dev, batch, cols);
        } else {
            batched_quantize_f32_to_nvfp4_fast_kernel<false><<<batch, 256u, 0, cs>>>(
                x_f32_dev, dst_data_dev, dst_gs_dev, dst_rs_dev, batch, cols);
        }
        return check_cuda_err("batched_quantize_f32_to_nvfp4_fast_kernel", err);
    }
    if (apply_rht128) {
        batched_quantize_f32_to_nvfp4_stream_kernel<true><<<batch, 256u, 0, cs>>>(
            x_f32_dev, dst_data_dev, dst_gs_dev, dst_rs_dev, batch, cols);
    } else {
        batched_quantize_f32_to_nvfp4_stream_kernel<false><<<batch, 256u, 0, cs>>>(
            x_f32_dev, dst_data_dev, dst_gs_dev, dst_rs_dev, batch, cols);
    }
    return check_cuda_err("batched_quantize_f32_to_nvfp4_stream_kernel", err);
}

}  // namespace

// =============================================================================
// Public API
// =============================================================================

bool w4a4_batched_gemm_supported(W4A4ScaleMode mode) {
#if !EXTENSA_HAVE_CUDA_FP4
    (void)mode;
    return false;
#else
    // Cached once on first call so hot paths never invoke getenv().
    static const bool fp4_tc_enabled = extensa::env::parse_env_bool("EXTENSA_PREFILL_FP4_TC", true);
    if (!fp4_tc_enabled) return false;
    if (detail::current_device_cc() < 120) return false;
    if (mode == W4A4ScaleMode::Mxfp4_2X) {
        static const bool ok_2x = []() -> bool {
            cudaFuncAttributes attr{};
            if (cudaFuncGetAttributes(&attr, w4a4_batched_dense_mxfp4_kernel<32, 64>) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return attr.ptxVersion >= 120 && attr.binaryVersion >= 120;
        }();
        return ok_2x;
    }
    static const bool ok_4x = []() -> bool {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, w4a4_batched_dense_nvfp4_kernel<32, 64>) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return attr.ptxVersion >= 120 && attr.binaryVersion >= 120;
    }();
    return ok_4x;
#endif
}

uint64_t w4a4_batched_act_scratch_bytes(uint32_t batch, uint32_t cols, W4A4ScaleMode mode) {
    const uint64_t data_b = align256(static_cast<uint64_t>(batch) * (cols >> 1));
    if (mode == W4A4ScaleMode::Mxfp4_2X) {
        const uint64_t scale_b = align256(static_cast<uint64_t>(batch) * (cols >> 5));
        return data_b + scale_b;
    }
    const uint64_t gscale_b = align256(static_cast<uint64_t>(batch) * (cols >> 4));
    const uint64_t rscale_b = align256(static_cast<uint64_t>(batch) * sizeof(float));
    return data_b + gscale_b + rscale_b;
}

uint64_t w4a4_batched_moe_nvfp4_scratch_bytes(uint32_t batch,
                                              uint32_t total_pairs,
                                              uint32_t hidden_size,
                                              uint32_t inter_size) {
    const uint64_t act_b = w4a4_batched_act_scratch_bytes(batch, hidden_size, W4A4ScaleMode::Nvfp4_4X);
    const uint64_t inter_data_b = align256(static_cast<uint64_t>(total_pairs) * (inter_size >> 1));
    const uint64_t inter_gs_b = align256(static_cast<uint64_t>(total_pairs) * (inter_size >> 4));
    const uint64_t inter_s2_b = align256(static_cast<uint64_t>(total_pairs) * (inter_size >> 6) * sizeof(float));
    const uint64_t tile_tbl_b = align256(static_cast<uint64_t>(std::max<uint32_t>(total_pairs, 1u)) * sizeof(int4));
    const uint64_t tile_cnt_b = 256ull;
    return act_b + inter_data_b + inter_gs_b + inter_s2_b + tile_tbl_b + tile_cnt_b;
}

bool w4a4_batched_dense_nvfp4_gemm(const Nvfp4Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   void* act_scratch_dev,
                                   void* stream,
                                   std::string& err,
                                   bool apply_rht128) {
    if (batch == 0u || w.rows == 0u || w.cols == 0u) return true;
    if (!w4a4_batched_gemm_supported(W4A4ScaleMode::Nvfp4_4X)) {
        err = "w4a4_batched_dense_nvfp4_gemm: requires sm_120a GPU and binary with FP4 TC support";
        return false;
    }
    if (w.colmajor) {
        err = "w4a4_batched_dense_nvfp4_gemm: colmajor Nvfp4Matrix is not supported";
        return false;
    }
    if (!w.data || !w.group_scales || !w.row_scales || !x_f32_dev || !y_f32_dev || !act_scratch_dev) {
        err = "w4a4_batched_dense_nvfp4_gemm: null buffer";
        return false;
    }
    if ((w.cols & 127u) != 0u) {
        err = "w4a4_batched_dense_nvfp4_gemm: cols must be a multiple of 128";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(w.data) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(act_scratch_dev) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.group_scales) & 7u) != 0u) {
        err = "w4a4_batched_dense_nvfp4_gemm: w.data/act_scratch_dev must be 16-byte aligned and group_scales 8-byte aligned";
        return false;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(act_scratch_dev);
    const uint64_t data_b = align256(static_cast<uint64_t>(batch) * (w.cols >> 1));
    const uint64_t gscale_b = align256(static_cast<uint64_t>(batch) * (w.cols >> 4));
    uint8_t* x_data = base;
    uint8_t* x_gs = x_data + data_b;
    auto* x_rs = reinterpret_cast<float*>(x_gs + gscale_b);

    if (!launch_nvfp4_quant_act(x_f32_dev, x_data, x_gs, x_rs, batch, w.cols, apply_rht128, cs, err)) {
        return false;
    }

    if (batch <= 32u) {
        const dim3 grid((w.rows + 63u) >> 6, (batch + 31u) >> 5);
        w4a4_batched_dense_nvfp4_kernel<32, 64><<<grid, 128u, 0, cs>>>(
            x_data, x_gs, w.data, w.group_scales, x_rs, w.row_scales, y_f32_dev, batch, w.rows, w.cols);
        if (!check_cuda_err("w4a4_batched_dense_nvfp4_kernel<32,64>", err)) return false;
    } else {
        const dim3 grid((w.rows + 127u) >> 7, (batch + 63u) >> 6);
        w4a4_batched_dense_nvfp4_kernel<64, 128><<<grid, 256u, 0, cs>>>(
            x_data, x_gs, w.data, w.group_scales, x_rs, w.row_scales, y_f32_dev, batch, w.rows, w.cols);
        if (!check_cuda_err("w4a4_batched_dense_nvfp4_kernel<64,128>", err)) return false;
    }

    extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::w4a4_batched_gemm_4x);
    return true;
}

bool w4a4_batched_moe_nvfp4_gemm(const MoeRoutePlanView& plan,
                                 const Nvfp4ExpertLayout& layout,
                                 const float* x_f32_dev,
                                 float* out_f32_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 void* stream,
                                 std::string& err,
                                 bool zero_out) {
    if (batch == 0u) return true;
    if (!w4a4_batched_gemm_supported(W4A4ScaleMode::Nvfp4_4X)) {
        err = "w4a4_batched_moe_nvfp4_gemm: requires sm_120a GPU and binary with FP4 TC support";
        return false;
    }
    if ((layout.hidden_size & 127u) != 0u || (layout.inter_size & 127u) != 0u) {
        err = "w4a4_batched_moe_nvfp4_gemm: hidden_size and inter_size must be multiples of 128";
        return false;
    }
    if (!out_f32_dev) {
        err = "w4a4_batched_moe_nvfp4_gemm: null out_f32_dev";
        return false;
    }
    const bool has_work = (plan.total_pairs > 0u && plan.max_unique > 0u);
    if (has_work) {
        if (!plan.unique_slots || !plan.unique_off || !plan.unique_cnt || !plan.pair_tok || !plan.pair_w ||
            !x_f32_dev || !scratch_dev) {
            err = "w4a4_batched_moe_nvfp4_gemm: null buffer";
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(scratch_dev) & 15u) != 0u) {
            err = "w4a4_batched_moe_nvfp4_gemm: scratch_dev must be 16-byte aligned";
            return false;
        }
    }

    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out && layout.hidden_size > 0u) {
        const uint32_t total_out = batch * layout.hidden_size;
        if (!::extensa::pdl_launch("w4a4_batched_zero_f32", err, w4a4_batched_zero_f32_kernel,
                                   dim3((total_out + 1023u) / 1024u), dim3(256u), 0, cs,
                                   out_f32_dev, total_out)) {
            return false;
        }
    }
    if (!has_work) return true;

    auto* base = static_cast<uint8_t*>(scratch_dev);
    const uint64_t x_data_b = align256(static_cast<uint64_t>(batch) * (layout.hidden_size >> 1));
    const uint64_t x_gs_b = align256(static_cast<uint64_t>(batch) * (layout.hidden_size >> 4));
    const uint64_t x_rs_b = align256(static_cast<uint64_t>(batch) * sizeof(float));
    const uint64_t inter_data_b = align256(static_cast<uint64_t>(plan.total_pairs) * (layout.inter_size >> 1));
    const uint64_t inter_gs_b = align256(static_cast<uint64_t>(plan.total_pairs) * (layout.inter_size >> 4));
    const uint64_t inter_s2_b =
        align256(static_cast<uint64_t>(plan.total_pairs) * (layout.inter_size >> 6) * sizeof(float));
    const uint32_t max_tiles = plan.total_pairs;
    const uint64_t tile_tbl_b = align256(static_cast<uint64_t>(max_tiles) * sizeof(int4));

    uint8_t* x_c = base;
    uint8_t* x_s = x_c + x_data_b;
    auto* x_rs = reinterpret_cast<float*>(x_s + x_gs_b);
    uint8_t* inter_c = reinterpret_cast<uint8_t*>(x_rs) + x_rs_b;
    uint8_t* inter_s = inter_c + inter_data_b;
    auto* inter_s2_blk = reinterpret_cast<float*>(inter_s + inter_gs_b);
    auto* tiles_dev = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(inter_s2_blk) + inter_s2_b);
    auto* tiles_n_dev = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(tiles_dev) + tile_tbl_b);

    if (!launch_nvfp4_quant_act(x_f32_dev, x_c, x_s, x_rs, batch, layout.hidden_size, false, cs, err)) {
        return false;
    }

    if (!::extensa::pdl_launch("build_batched_moe_tile_table_t32", err, build_batched_moe_tile_table_t32_kernel,
                               dim3(1u), dim3(256u), 0, cs,
                               plan.unique_off, plan.unique_cnt, plan.max_unique, plan.num_unique_dev,
                               max_tiles, tiles_dev, tiles_n_dev)) {
        return false;
    }

    const uint32_t max_ctas = large_blackwell_decode() ? 340u : 128u;
    const uint32_t max_gu = (layout.inter_size >> 6) * max_tiles;
    const uint32_t grid_gu = (max_gu < max_ctas) ? max_gu : max_ctas;
    const bool has_softcap = (layout.gate_softcap > 0.0f || layout.up_softcap > 0.0f);
    const bool use_sc6 = is_sc6_expert_layout(layout);

    auto launch_gu = [&]<bool HS, bool SC6>() -> bool {
        return ::extensa::pdl_launch("w4a4_batched_moe_gate_up_t32", err,
                                     w4a4_batched_moe_gate_up_t32_kernel<HS, SC6>,
                                     dim3(grid_gu), dim3(256u), 0, cs,
                                     plan.unique_slots, plan.pair_tok, tiles_dev, tiles_n_dev,
                                     x_c, x_s, x_rs, inter_c, inter_s, inter_s2_blk,
                                     layout.hidden_size, layout.inter_size,
                                     layout.gate_data_off, layout.gate_scale_off,
                                     layout.up_data_off, layout.up_scale_off, layout.meta_off,
                                     HS ? layout.gate_softcap : 0.0f, HS ? layout.up_softcap : 0.0f);
    };
    bool ok_gu = false;
    if (use_sc6) {
        ok_gu = has_softcap ? launch_gu.template operator()<true, true>() : launch_gu.template operator()<false, true>();
    } else {
        ok_gu = has_softcap ? launch_gu.template operator()<true, false>() : launch_gu.template operator()<false, false>();
    }
    if (!ok_gu) return false;

    const uint32_t max_dn = (layout.hidden_size >> 7) * max_tiles;
    const uint32_t grid_dn = (max_dn < max_ctas) ? max_dn : max_ctas;
    if (use_sc6) {
        if (!::extensa::pdl_launch("w4a4_batched_moe_down_accum_t32", err,
                                   w4a4_batched_moe_down_accum_t32_kernel<true>,
                                   dim3(grid_dn), dim3(256u), 0, cs,
                                   plan.unique_slots, plan.pair_tok, plan.pair_w, tiles_dev, tiles_n_dev,
                                   inter_c, inter_s, inter_s2_blk, out_f32_dev,
                                   layout.hidden_size, layout.inter_size,
                                   layout.down_data_off, layout.down_scale_off, layout.meta_off)) {
            return false;
        }
    } else {
        if (!::extensa::pdl_launch("w4a4_batched_moe_down_accum_t32", err,
                                   w4a4_batched_moe_down_accum_t32_kernel<false>,
                                   dim3(grid_dn), dim3(256u), 0, cs,
                                   plan.unique_slots, plan.pair_tok, plan.pair_w, tiles_dev, tiles_n_dev,
                                   inter_c, inter_s, inter_s2_blk, out_f32_dev,
                                   layout.hidden_size, layout.inter_size,
                                   layout.down_data_off, layout.down_scale_off, layout.meta_off)) {
            return false;
        }
    }

    extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::w4a4_batched_gemm_4x);
    return true;
}

bool w4a4_batched_dense_mxfp4_gemm(const uint8_t* w_fp4_dev,
                                   const uint8_t* w_ue8m0_dev,
                                   uint32_t rows,
                                   uint32_t cols,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   void* act_scratch_dev,
                                   void* stream,
                                   std::string& err) {
    if (batch == 0u || rows == 0u || cols == 0u) return true;
    if (!w4a4_batched_gemm_supported(W4A4ScaleMode::Mxfp4_2X)) {
        err = "w4a4_batched_dense_mxfp4_gemm: requires sm_120a GPU and binary with FP4 TC support";
        return false;
    }
    if (!w_fp4_dev || !w_ue8m0_dev || !x_f32_dev || !y_f32_dev || !act_scratch_dev) {
        err = "w4a4_batched_dense_mxfp4_gemm: null buffer";
        return false;
    }
    if ((cols & 127u) != 0u) {
        err = "w4a4_batched_dense_mxfp4_gemm: cols must be a multiple of 128";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(w_fp4_dev) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(act_scratch_dev) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_ue8m0_dev) & 3u) != 0u) {
        err = "w4a4_batched_dense_mxfp4_gemm: w_fp4_dev/act_scratch_dev must be 16-byte aligned and w_ue8m0_dev 4-byte aligned";
        return false;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(act_scratch_dev);
    const uint64_t data_b = align256(static_cast<uint64_t>(batch) * (cols >> 1));
    uint8_t* x_fp4 = base;
    uint8_t* x_sc = base + data_b;

    const uint64_t total_blocks = static_cast<uint64_t>(batch) * (cols >> 5);
    const uint32_t q_grid = static_cast<uint32_t>((total_blocks + 7ull) >> 3);
    batched_quantize_f32_to_mxfp4_kernel<<<q_grid, 256u, 0, cs>>>(x_f32_dev, x_fp4, x_sc, total_blocks);
    if (!check_cuda_err("batched_quantize_f32_to_mxfp4_kernel", err)) return false;

    if (batch <= 32u) {
        const dim3 grid((rows + 63u) >> 6, (batch + 31u) >> 5);
        w4a4_batched_dense_mxfp4_kernel<32, 64><<<grid, 128u, 0, cs>>>(
            x_fp4, x_sc, w_fp4_dev, w_ue8m0_dev, y_f32_dev, batch, rows, cols);
        if (!check_cuda_err("w4a4_batched_dense_mxfp4_kernel<32,64>", err)) return false;
    } else {
        const dim3 grid((rows + 127u) >> 7, (batch + 63u) >> 6);
        w4a4_batched_dense_mxfp4_kernel<64, 128><<<grid, 256u, 0, cs>>>(
            x_fp4, x_sc, w_fp4_dev, w_ue8m0_dev, y_f32_dev, batch, rows, cols);
        if (!check_cuda_err("w4a4_batched_dense_mxfp4_kernel<64,128>", err)) return false;
    }

    extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::w4a4_batched_gemm_2x);
    return true;
}

}  // namespace extensa::ops
