#include "ops_common.cuh"
#include "extensa/models/qwen4_moe/dflash2_types.hpp"
#include "extensa/models/qwen4_moe/ops_hc_ple.hpp"
#include "extensa/models/qwen4_moe/ops_verify.hpp"
#include "../../ops/gemv_common.cuh"

#include <cooperative_groups.h>
#include <atomic>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {

size_t device_cache_slot_count() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0)
               ? static_cast<size_t>(count)
               : 0u;
}

__device__ __forceinline__ float4 ld_cs_f4(const float4* p) {
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__global__ void replicate_embed_kernel(const uint16_t* __restrict__ emb_bf16,
                                       float* __restrict__ R,
                                       uint32_t hidden,
                                       uint32_t hc) {
    const uint32_t b = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
        if (d4 >= hidden) return;
        const uint2 raw = *reinterpret_cast<const uint2*>(emb_bf16 + static_cast<size_t>(b) * hidden + d4);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float4 v = make_float4(f01.x, f01.y, f23.x, f23.y);
        float* Rb = R + static_cast<size_t>(b) * hc * hidden;
        for (uint32_t c = 0; c < hc; ++c) {
            st_cs_f4(reinterpret_cast<float4*>(Rb + static_cast<size_t>(c) * hidden + d4), v);
        }
        return;
    }
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const float v = bf16_to_f32(emb_bf16[static_cast<size_t>(b) * hidden + d]);
    float* Rb = R + static_cast<size_t>(b) * hc * hidden;
    for (uint32_t c = 0; c < hc; ++c) {
        Rb[static_cast<size_t>(c) * hidden + d] = v;
    }
}

__global__ void gr_down_silu_kernel(float* __restrict__ lo, uint32_t n, float inv_hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] * inv_hc;
    lo[i] = x * sigmoidf(x);
}

__global__ void gr_down_silu_to_bf16_kernel(const float* __restrict__ lo,
                                            uint16_t* __restrict__ out_bf16,
                                            uint32_t n,
                                            float inv_hc) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i >= n) return;
    if (i + 3u < n) {
        const float4 f = *reinterpret_cast<const float4*>(lo + i);
        const float x0 = f.x * inv_hc, x1 = f.y * inv_hc, x2 = f.z * inv_hc, x3 = f.w * inv_hc;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0 * sigmoidf(x0), x1 * sigmoidf(x1));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2 * sigmoidf(x2), x3 * sigmoidf(x3));
        *reinterpret_cast<uint2*>(out_bf16 + i) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    } else {
        for (uint32_t k = i; k < n; ++k) {
            const float x = lo[k] * inv_hc;
            const __nv_bfloat16 bv = __float2bfloat16(x * sigmoidf(x));
            out_bf16[k] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }
}

__global__ void gr_pre_gated_mix_kernel(const float* __restrict__ xn,
                                        const float* __restrict__ gate,
                                        float* __restrict__ mixed,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d >= hidden) return;
    pdl_wait();
    const size_t b_hc = static_cast<size_t>(b) * hc * hidden;
    float acc = 0.0f;
    for (uint32_t c = 0; c < hc; ++c) {
        const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d;
        acc += xn[idx] * sigmoidf(gate[idx]);
    }
    mixed[static_cast<size_t>(b) * hidden + d] = acc / static_cast<float>(hc);
    pdl_trigger();
}

__global__ void gr_pre_gated_mix_bf16_gate_kernel(const float* __restrict__ xn,
                                                  const uint16_t* __restrict__ gate_bf16,
                                                  float* __restrict__ mixed,
                                                  uint16_t* __restrict__ mixed_bf16,
                                                  uint32_t hidden,
                                                  uint32_t hc) {
    const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    const uint32_t b = blockIdx.y;
    if (d4 >= hidden) return;
    const size_t b_hc = static_cast<size_t>(b) * hc * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (d4 + 3u < hidden) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t c = 0; c < hc; ++c) {
            const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d4;
            const float4 xv = *reinterpret_cast<const float4*>(xn + idx);
            const uint2 gv = *reinterpret_cast<const uint2*>(gate_bf16 + idx);
            const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            a0 = fmaf(xv.x, sigmoidf(g01.x), a0);
            a1 = fmaf(xv.y, sigmoidf(g01.y), a1);
            a2 = fmaf(xv.z, sigmoidf(g23.x), a2);
            a3 = fmaf(xv.w, sigmoidf(g23.y), a3);
        }
        const float o0 = a0 * inv_hc, o1 = a1 * inv_hc, o2 = a2 * inv_hc, o3 = a3 * inv_hc;
        const size_t out_off = static_cast<size_t>(b) * hidden + d4;
        *reinterpret_cast<float4*>(mixed + out_off) = make_float4(o0, o1, o2, o3);
        if (mixed_bf16 != nullptr) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            *reinterpret_cast<uint2*>(mixed_bf16 + out_off) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
    } else {
        for (uint32_t d = d4; d < hidden; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < hc; ++c) {
                const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d;
                acc += xn[idx] * sigmoidf(bf16_to_f32(gate_bf16[idx]));
            }
            const float ov = acc * inv_hc;
            const size_t out_off = static_cast<size_t>(b) * hidden + d;
            mixed[out_off] = ov;
            if (mixed_bf16 != nullptr) {
                const __nv_bfloat16 bv = __float2bfloat16(ov);
                mixed_bf16[out_off] = *reinterpret_cast<const uint16_t*>(&bv);
            }
        }
    }
}

__global__ void gr_pre_gated_mix_bf16_xn_gate_kernel(const uint16_t* __restrict__ xn_bf16,
                                                     const uint16_t* __restrict__ gate_bf16,
                                                     float* __restrict__ mixed,
                                                     uint16_t* __restrict__ mixed_bf16,
                                                     uint32_t hidden,
                                                     uint32_t hc) {
    const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    const uint32_t b = blockIdx.y;
    if (d4 >= hidden) return;
    const size_t b_hc = static_cast<size_t>(b) * hc * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (d4 + 3u < hidden) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t c = 0; c < hc; ++c) {
            const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d4;
            const uint2 xv = *reinterpret_cast<const uint2*>(xn_bf16 + idx);
            const uint2 gv = *reinterpret_cast<const uint2*>(gate_bf16 + idx);
            const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            a0 = fmaf(x01.x, sigmoidf(g01.x), a0);
            a1 = fmaf(x01.y, sigmoidf(g01.y), a1);
            a2 = fmaf(x23.x, sigmoidf(g23.x), a2);
            a3 = fmaf(x23.y, sigmoidf(g23.y), a3);
        }
        const float o0 = a0 * inv_hc, o1 = a1 * inv_hc, o2 = a2 * inv_hc, o3 = a3 * inv_hc;
        const size_t out_off = static_cast<size_t>(b) * hidden + d4;
        *reinterpret_cast<float4*>(mixed + out_off) = make_float4(o0, o1, o2, o3);
        if (mixed_bf16 != nullptr) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
            *reinterpret_cast<uint2*>(mixed_bf16 + out_off) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
    } else {
        for (uint32_t d = d4; d < hidden; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < hc; ++c) {
                const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d;
                acc += bf16_to_f32(xn_bf16[idx]) * sigmoidf(bf16_to_f32(gate_bf16[idx]));
            }
            const float ov = acc * inv_hc;
            const size_t out_off = static_cast<size_t>(b) * hidden + d;
            mixed[out_off] = ov;
            if (mixed_bf16 != nullptr) {
                const __nv_bfloat16 bv = __float2bfloat16(ov);
                mixed_bf16[out_off] = *reinterpret_cast<const uint16_t*>(&bv);
            }
        }
    }
}

// Phase 14C: 1 CTA (256 threads) per token b for hidden==2048, hc==4.
// Computes mixed[b, 0..2047] in registers (2x float4/thread), streaming-stores optional F32,
// optional BF16, and optional rowwise dynamic FP8-E4M3 + scale in ONE pass (eliminates ~6.8 GB GDDR7!).
__global__ void __launch_bounds__(256, 4)
gr_pre_gated_mix_bf16_xn_gate_quant_kernel(const uint16_t* __restrict__ xn_bf16,
                                           const uint16_t* __restrict__ gate_bf16,
                                           float* __restrict__ mixed_f32,
                                           uint16_t* __restrict__ mixed_bf16,
                                           uint8_t* __restrict__ mixed_fp8,
                                           float* __restrict__ mixed_scales) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const size_t b_hc = static_cast<size_t>(b) * 8192u;
    const uint32_t d0 = tid * 4u;
    const uint32_t d1 = d0 + 1024u;

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const size_t base = b_hc + static_cast<size_t>(c) * 2048u;
        const uint2 xv0 = *reinterpret_cast<const uint2*>(xn_bf16 + base + d0);
        const uint2 gv0 = *reinterpret_cast<const uint2*>(gate_bf16 + base + d0);
        const uint2 xv1 = *reinterpret_cast<const uint2*>(xn_bf16 + base + d1);
        const uint2 gv1 = *reinterpret_cast<const uint2*>(gate_bf16 + base + d1);
        const float2 x00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.x));
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.y));
        const float2 g00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv0.x));
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv0.y));
        acc0.x = fmaf(x00.x, sigmoidf(g00.x), acc0.x);
        acc0.y = fmaf(x00.y, sigmoidf(g00.y), acc0.y);
        acc0.z = fmaf(x01.x, sigmoidf(g01.x), acc0.z);
        acc0.w = fmaf(x01.y, sigmoidf(g01.y), acc0.w);
        const float2 x10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.x));
        const float2 x11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.y));
        const float2 g10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv1.x));
        const float2 g11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv1.y));
        acc1.x = fmaf(x10.x, sigmoidf(g10.x), acc1.x);
        acc1.y = fmaf(x10.y, sigmoidf(g10.y), acc1.y);
        acc1.z = fmaf(x11.x, sigmoidf(g11.x), acc1.z);
        acc1.w = fmaf(x11.y, sigmoidf(g11.y), acc1.w);
    }

    acc0.x *= 0.25f; acc0.y *= 0.25f; acc0.z *= 0.25f; acc0.w *= 0.25f;
    acc1.x *= 0.25f; acc1.y *= 0.25f; acc1.z *= 0.25f; acc1.w *= 0.25f;

    const size_t out_base = static_cast<size_t>(b) * 2048u;
    if (mixed_f32 != nullptr) {
        st_cs_f4(reinterpret_cast<float4*>(mixed_f32 + out_base + d0), acc0);
        st_cs_f4(reinterpret_cast<float4*>(mixed_f32 + out_base + d1), acc1);
    }
    if (mixed_bf16 != nullptr) {
        const __nv_bfloat162 b00 = __floats2bfloat162_rn(acc0.x, acc0.y);
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(acc0.z, acc0.w);
        const __nv_bfloat162 b10 = __floats2bfloat162_rn(acc1.x, acc1.y);
        const __nv_bfloat162 b11 = __floats2bfloat162_rn(acc1.z, acc1.w);
        *reinterpret_cast<uint2*>(mixed_bf16 + out_base + d0) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
        *reinterpret_cast<uint2*>(mixed_bf16 + out_base + d1) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b10), *reinterpret_cast<const uint32_t*>(&b11));
    }
    if (mixed_fp8 != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(acc0.x), fabsf(acc0.y)), fmaxf(fabsf(acc0.z), fabsf(acc0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(acc1.x), fabsf(acc1.y)), fmaxf(fabsf(acc1.z), fabsf(acc1.w))));
        amax = ::extensa::ops::detail::warp_reduce_max_abs_f32(amax);
        __shared__ float sm[8];
        if ((tid & 31u) == 0u) sm[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            float m = ::extensa::ops::detail::warp_reduce_max_abs_f32((tid < 8u) ? sm[tid] : 0.0f);
            if (tid == 0u) sm[0] = m;
        }
        __syncthreads();
        const float rmax = sm[0];
        const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
        const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0u) mixed_scales[b] = sc;
        const uint16_t p00 = f32x2_to_fp8x2_u16(acc0.x * inv, acc0.y * inv);
        const uint16_t p01 = f32x2_to_fp8x2_u16(acc0.z * inv, acc0.w * inv);
        const uint16_t p10 = f32x2_to_fp8x2_u16(acc1.x * inv, acc1.y * inv);
        const uint16_t p11 = f32x2_to_fp8x2_u16(acc1.z * inv, acc1.w * inv);
        *reinterpret_cast<uint32_t*>(mixed_fp8 + out_base + d0) =
            static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p01) << 16);
        *reinterpret_cast<uint32_t*>(mixed_fp8 + out_base + d1) =
            static_cast<uint32_t>(p10) | (static_cast<uint32_t>(p11) << 16);
    }
}

// Phase 7C + 14C: 1 CTA of 512 threads (4 streams x 128 threads) per token (hidden==2048, hc==4).
// Fuses optional post-residual R update + per-stream RMSNorm + L2-compact xn_bf16 + token-wide FP8-E4M3 quant
// + L2-resident block_inject[4, 8192] dot product in ONE single read of R (eliminates ~100 GB/8K prefill!).
// kStreamR=true uses ld.global.cs / st.global.cs on R & block_out so 275 MiB R never evicts L2-resident xn/weights!
template <bool kPostRes, bool kHasInject, bool kStreamR>
__global__ void __launch_bounds__(512, 2)
gr_rmsnorm_fp8_inject_kernel(float* __restrict__ R,
                             const float* __restrict__ block_out,
                             const float* prev_inject,
                             const float* __restrict__ gamma,
                             uint16_t* __restrict__ xn_bf16_out,
                             uint8_t* __restrict__ x_fp8_out,
                             float* __restrict__ x_scales_out,
                             const uint16_t* __restrict__ block_inject_bf16,
                             float* next_inject_out,
                             float eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t c = tid >> 7;         // stream 0..3
    const uint32_t ltid = tid & 127u;    // 0..127 within stream
    const uint32_t wid = tid >> 5;       // 0..15
    const uint32_t sw = (tid >> 5) & 3u; // 0..3 warp within stream
    const uint32_t lane = tid & 31u;

    const size_t gamma_base = static_cast<size_t>(c) * 2048u;
    const size_t io_base = (static_cast<size_t>(b) * 4u + c) * 2048u;
    const size_t bo_base = static_cast<size_t>(b) * 2048u;

    const uint32_t d_off[4] = {ltid * 4u, ltid * 4u + 512u, ltid * 4u + 1024u, ltid * 4u + 1536u};
    float4 y[4];
    float sum_sq = 0.0f;

    if constexpr (kPostRes) {
        const float w = 2.0f * sigmoidf(prev_inject[static_cast<size_t>(b) * 4u + c] * 0.25f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 rv = kStreamR
                ? ld_cs_f4(reinterpret_cast<const float4*>(R + io_base + d_off[i]))
                : *reinterpret_cast<const float4*>(R + io_base + d_off[i]);
            const float4 bv = kStreamR
                ? ld_cs_f4(reinterpret_cast<const float4*>(block_out + bo_base + d_off[i]))
                : *reinterpret_cast<const float4*>(block_out + bo_base + d_off[i]);
            const float4 nv = make_float4(fmaf(bv.x, w, rv.x), fmaf(bv.y, w, rv.y),
                                          fmaf(bv.z, w, rv.z), fmaf(bv.w, w, rv.w));
            if constexpr (kStreamR) {
                st_cs_f4(reinterpret_cast<float4*>(R + io_base + d_off[i]), nv);
            } else {
                *reinterpret_cast<float4*>(R + io_base + d_off[i]) = nv;
            }
            y[i] = nv;
            sum_sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sum_sq))));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 rv = kStreamR
                ? ld_cs_f4(reinterpret_cast<const float4*>(R + io_base + d_off[i]))
                : *reinterpret_cast<const float4*>(R + io_base + d_off[i]);
            y[i] = rv;
            sum_sq = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, sum_sq))));
        }
    }

    __shared__ float sm_ss[4][4];
    __shared__ float sm_amax[16];
    __shared__ float sm_inj[4][16];

    sum_sq = warp_sum(sum_sq);
    if (lane == 0u) sm_ss[c][sw] = sum_sq;
    __syncthreads();

    const float total_c = sm_ss[c][0] + sm_ss[c][1] + sm_ss[c][2] + sm_ss[c][3];
    const float inv_rms = rsqrtf(total_c * (1.0f / 2048.0f) + eps);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 g = *reinterpret_cast<const float4*>(gamma + gamma_base + d_off[i]);
        const float4 nv = make_float4(y[i].x * inv_rms * g.x, y[i].y * inv_rms * g.y,
                                      y[i].z * inv_rms * g.z, y[i].w * inv_rms * g.w);
        y[i] = nv;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(nv.x, nv.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(nv.z, nv.w);
        *reinterpret_cast<uint2*>(xn_bf16_out + io_base + d_off[i]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }

    amax = ::extensa::ops::detail::warp_reduce_max_abs_f32(amax);
    if (lane == 0u) sm_amax[wid] = amax;

    if constexpr (kHasInject) {
        const size_t inj_col_base = static_cast<size_t>(c) * 2048u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint16_t* wj = block_inject_bf16 + static_cast<size_t>(j) * 8192u + inj_col_base;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint2 raw = *reinterpret_cast<const uint2*>(wj + d_off[i]);
                const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                dot = fmaf(y[i].x, f01.x, fmaf(y[i].y, f01.y, fmaf(y[i].z, f23.x, fmaf(y[i].w, f23.y, dot))));
            }
            dot = warp_sum(dot);
            if (lane == 0u) sm_inj[j][wid] = dot;
        }
    }
    __syncthreads();

    if (wid == 0u) {
        float m = (lane < 16u) ? sm_amax[lane] : 0.0f;
        m = ::extensa::ops::detail::warp_reduce_max_abs_f32(m);
        if (lane == 0u) sm_amax[0] = m;
    }
    if constexpr (kHasInject) {
        if (wid < 4u) {
            float v = (lane < 16u) ? sm_inj[wid][lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0u) next_inject_out[static_cast<size_t>(b) * 4u + wid] = v;
        }
    }
    __syncthreads();

    const float rmax = sm_amax[0];
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
    const float inv_sc = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) x_scales_out[b] = sc;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t p0 = f32x2_to_fp8x2_u16(y[i].x * inv_sc, y[i].y * inv_sc);
        const uint16_t p1 = f32x2_to_fp8x2_u16(y[i].z * inv_sc, y[i].w * inv_sc);
        *reinterpret_cast<uint32_t*>(x_fp8_out + io_base + d_off[i]) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
}

__global__ void gr_post_residual_kernel(float* __restrict__ R,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ inject,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t b = blockIdx.y;
    if ((hidden & 3u) == 0u) {
        const uint32_t h4 = hidden >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= h4 * hc) return;
        const uint32_t c = i4 / h4;
        const uint32_t d4 = (i4 - c * h4) << 2;
        const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));
        const size_t r_off = (static_cast<size_t>(b) * hc + c) * hidden + d4;
        const float4 rv = *reinterpret_cast<const float4*>(R + r_off);
        const float4 bv = *reinterpret_cast<const float4*>(block_out + static_cast<size_t>(b) * hidden + d4);
        *reinterpret_cast<float4*>(R + r_off) =
            make_float4(fmaf(bv.x, w, rv.x), fmaf(bv.y, w, rv.y), fmaf(bv.z, w, rv.z), fmaf(bv.w, w, rv.w));
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = hidden * hc;
    if (i >= total) return;
    const uint32_t c = i / hidden;
    const uint32_t d = i % hidden;
    const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));
    R[static_cast<size_t>(b) * total + i] += block_out[static_cast<size_t>(b) * hidden + d] * w;
}

// Fused residual write + next per-stream RMSNorm: Grid (hc, batch), Block 256.
// Fast register-cached float4 path for hidden==2048 reads R ONCE and optionally emits BF16 in-register!
template <bool Large>
__global__ void gr_post_residual_rmsnorm_kernel(float* __restrict__ R,
                                                const float* __restrict__ block_out,
                                                const float* __restrict__ inject,
                                                const float* __restrict__ next_gamma,
                                                float* __restrict__ xn_out,
                                                uint16_t* __restrict__ xn_bf16_out,
                                                uint32_t hidden,
                                                uint32_t hc,
                                                float eps,
                                                bool vectorized) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t r_base = (static_cast<size_t>(b) * hc + c) * hidden;
    const size_t bo_base = static_cast<size_t>(b) * hidden;
    const uint32_t d0 = tid * 4u;
    const uint32_t d1 = d0 + 1024u;
    using ::extensa::ops::detail::ld_coherent_f4;
    using ::extensa::ops::detail::ld_coherent_f32;
    using ::extensa::ops::detail::pdl_coherent;

    // W5A P4: strictly preload immutable next_gamma, residual R (r0/r1), and inject
    // BEFORE pdl_wait() so their latency hides behind the predecessor grid. block_out is
    // written by the immediate predecessor and is NEVER preloaded (read after the wait).
    // Astra review: guard the float4 preloads with (Large || vectorized) — the scalar
    // fallback (hidden != 2048 or unaligned) must never issue misaligned or out-of-bounds
    // float4 reads (d0/d1 assume hidden == 2048 and 16 B alignment).
    float4 g0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g1 = g0, r0 = g0, r1 = g0;
    if (Large || vectorized) {
        const float* gp = pdl_coherent(next_gamma + gamma_base);
        g0 = ld_coherent_f4(gp + d0);
        g1 = ld_coherent_f4(gp + d1);
        const float* rp = pdl_coherent(R + r_base + d0);
        r0 = ld_coherent_f4(rp);
        r1 = ld_coherent_f4(rp + 1024);
    }
    const float gate = ld_coherent_f32(pdl_coherent(inject + static_cast<size_t>(b) * hc + c));
    const float w = 2.0f * sigmoidf(gate / static_cast<float>(hc));

    pdl_wait();
    pdl_trigger();

    if (Large || vectorized) {
        const float* bo = pdl_coherent(block_out + bo_base + d0);
        const float4 bo0 = ld_coherent_f4(bo);
        const float4 bo1 = ld_coherent_f4(bo + 1024);
        const float4 rv0 = make_float4(fmaf(bo0.x, w, r0.x), fmaf(bo0.y, w, r0.y), fmaf(bo0.z, w, r0.z), fmaf(bo0.w, w, r0.w));
        const float4 rv1 = make_float4(fmaf(bo1.x, w, r1.x), fmaf(bo1.y, w, r1.y), fmaf(bo1.z, w, r1.z), fmaf(bo1.w, w, r1.w));
        *reinterpret_cast<float4*>(R + r_base + d0) = rv0;
        *reinterpret_cast<float4*>(R + r_base + d1) = rv1;
        float sum_sq = rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w +
                       rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
        __shared__ float smem[8];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float sc;
        if constexpr (Large) {
            // Replicate the same 4,2,1 XOR tree in every octet, avoiding a second CTA barrier.
            float total = smem[tid & 7u];
#pragma unroll
            for (int off = 4; off; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
            sc = rsqrtf(total * (1.0f / 2048.0f) + eps);
        } else {
            float total = (tid < 8u) ? smem[tid] : 0.0f;
            total = warp_sum(total);
            __shared__ float inv_rms;
            if (tid == 0u) inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
            __syncthreads();
            sc = inv_rms;
        }
        const float4 y0 = make_float4(rv0.x * sc * g0.x, rv0.y * sc * g0.y, rv0.z * sc * g0.z, rv0.w * sc * g0.w);
        const float4 y1 = make_float4(rv1.x * sc * g1.x, rv1.y * sc * g1.y, rv1.z * sc * g1.z, rv1.w * sc * g1.w);
        *reinterpret_cast<float4*>(xn_out + r_base + d0) = y0;
        *reinterpret_cast<float4*>(xn_out + r_base + d1) = y1;
        if (xn_bf16_out != nullptr) {
            const __nv_bfloat162 b00 = __floats2bfloat162_rn(y0.x, y0.y);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(y0.z, y0.w);
            const __nv_bfloat162 b10 = __floats2bfloat162_rn(y1.x, y1.y);
            const __nv_bfloat162 b11 = __floats2bfloat162_rn(y1.z, y1.w);
            *reinterpret_cast<uint2*>(xn_bf16_out + r_base + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
            *reinterpret_cast<uint2*>(xn_bf16_out + r_base + d1) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b10), *reinterpret_cast<const uint32_t*>(&b11));
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float rv = fmaf(block_out[bo_base + d], w, R[r_base + d]);
        R[r_base + d] = rv;
        sum_sq = fmaf(rv, rv, sum_sq);
    }
    __shared__ float smem[8];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float sc = inv_rms;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float y = R[r_base + d] * sc * next_gamma[gamma_base + d];
        xn_out[r_base + d] = y;
        if (xn_bf16_out != nullptr) {
            const __nv_bfloat16 bv = __float2bfloat16(y);
            xn_bf16_out[r_base + d] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }
}

__global__ void ple_dequant_fp8_kernel(const uint8_t* __restrict__ raw,
                                       float scale,
                                       float* __restrict__ out,
                                       uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    // PDL-v2 (W5A P7): raw was produced by the preceding PLE prep grid.
    ::extensa::pdl_wait();
    if (i < n) out[i] = fp8_e4m3_to_f32(raw[i]) * scale;
    ::extensa::pdl_trigger();
}

// 1 block of 256 threads per (stream c = 0..hc-1, token b = 0..batch-1).
__global__ void ple_gate_broadcast_kernel(const float* __restrict__ key,
                                          const float* __restrict__ query,
                                          const float* __restrict__ val,
                                          float* __restrict__ gated,
                                          uint32_t hidden,
                                          uint32_t hc) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(b) * hc + c) * hidden;
    const float* val_b = val + static_cast<size_t>(b) * hidden;
    // PDL-v2 (W5A P7): key/query/val were produced by the preceding projection grids.
    ::extensa::pdl_wait();
    float dot = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        dot += key[base + d] * query[base + d];
    }
    __shared__ float smem[8];
    dot = warp_sum(dot);
    if ((tid & 31u) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float s_gate;
    if (tid == 0) {
        const float s = total * rsqrtf(static_cast<float>(hidden));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_gate = sigmoidf(sgn * mag);
    }
    __syncthreads();
    const float g = s_gate;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        gated[base + d] = val_b[d] * g;
    }
    ::extensa::pdl_trigger();
}

// Phase 8C: 1 block of 256 threads per (stream c = blockIdx.x, token b = blockIdx.y).
// Fuses rmsnorm(key_raw) + rmsnorm(R) + signed-sqrt gate dot + rmsnorm(val * g) in registers!
// Eliminates 3 kernel launches and ~2.2 GB of DRAM R/W per 8.4K prefill!
__global__ void ple_norm_gate_conv_norm_kernel(const float* __restrict__ key_raw,
                                               const float* __restrict__ R,
                                               const float* __restrict__ val,
                                               const float* __restrict__ norm_key,
                                               const float* __restrict__ norm_query,
                                               const float* __restrict__ norm_conv,
                                               float* __restrict__ norm_out,
                                               float* __restrict__ gate_scalars_out,
                                               uint32_t hidden,
                                               uint32_t hc,
                                               float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t io_base = (static_cast<size_t>(b) * hc + c) * hidden;
    const size_t val_base = static_cast<size_t>(b) * hidden;

    __shared__ float sm_a[8];
    __shared__ float sm_b[8];
    __shared__ float s_scalars[3];

    // PDL-v2 (W5A P7): key_raw/R/val were produced by the preceding projection grids.
    ::extensa::pdl_wait();
    if (hidden == 2048u) {
        const uint32_t d0 = tid * 4u;
        const uint32_t d1 = d0 + 1024u;
        const float4 k0 = *reinterpret_cast<const float4*>(key_raw + io_base + d0);
        const float4 k1 = *reinterpret_cast<const float4*>(key_raw + io_base + d1);
        const float4 q0 = *reinterpret_cast<const float4*>(R + io_base + d0);
        const float4 q1 = *reinterpret_cast<const float4*>(R + io_base + d1);

        float ssk = k0.x * k0.x + k0.y * k0.y + k0.z * k0.z + k0.w * k0.w +
                    k1.x * k1.x + k1.y * k1.y + k1.z * k1.z + k1.w * k1.w;
        float ssq = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w +
                    q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        ssk = warp_sum(ssk);
        ssq = warp_sum(ssq);
        if (lane == 0u) {
            sm_a[wid] = ssk;
            sm_b[wid] = ssq;
        }
        __syncthreads();
        if (wid == 0u) {
            float tk = (lane < 8u) ? sm_a[lane] : 0.0f;
            float tq = (lane < 8u) ? sm_b[lane] : 0.0f;
            tk = warp_sum(tk);
            tq = warp_sum(tq);
            if (lane == 0u) {
                s_scalars[0] = rsqrtf(tk * (1.0f / 2048.0f) + eps);
                s_scalars[1] = rsqrtf(tq * (1.0f / 2048.0f) + eps);
            }
        }
        __syncthreads();

        const float inv_k = s_scalars[0];
        const float inv_q = s_scalars[1];
        const float4 gk0 = *reinterpret_cast<const float4*>(norm_key + gamma_base + d0);
        const float4 gk1 = *reinterpret_cast<const float4*>(norm_key + gamma_base + d1);
        const float4 gq0 = *reinterpret_cast<const float4*>(norm_query + gamma_base + d0);
        const float4 gq1 = *reinterpret_cast<const float4*>(norm_query + gamma_base + d1);

        float dot = (k0.x * inv_k * gk0.x) * (q0.x * inv_q * gq0.x) +
                    (k0.y * inv_k * gk0.y) * (q0.y * inv_q * gq0.y) +
                    (k0.z * inv_k * gk0.z) * (q0.z * inv_q * gq0.z) +
                    (k0.w * inv_k * gk0.w) * (q0.w * inv_q * gq0.w) +
                    (k1.x * inv_k * gk1.x) * (q1.x * inv_q * gq1.x) +
                    (k1.y * inv_k * gk1.y) * (q1.y * inv_q * gq1.y) +
                    (k1.z * inv_k * gk1.z) * (q1.z * inv_q * gq1.z) +
                    (k1.w * inv_k * gk1.w) * (q1.w * inv_q * gq1.w);

        const float4 v0 = *reinterpret_cast<const float4*>(val + val_base + d0);
        const float4 v1 = *reinterpret_cast<const float4*>(val + val_base + d1);
        float ssv = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
                    v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;

        dot = warp_sum(dot);
        ssv = warp_sum(ssv);
        if (lane == 0u) {
            sm_a[wid] = dot;
            sm_b[wid] = ssv;
        }
        __syncthreads();
        if (wid == 0u) {
            float td = (lane < 8u) ? sm_a[lane] : 0.0f;
            float tv = (lane < 8u) ? sm_b[lane] : 0.0f;
            td = warp_sum(td);
            tv = warp_sum(tv);
            if (lane == 0u) {
                const float s = td * rsqrtf(2048.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                const float g = sigmoidf(sgn * mag);
                gate_scalars_out[static_cast<size_t>(b) * hc + c] = g;
                s_scalars[2] = g * rsqrtf((tv * (g * g)) * (1.0f / 2048.0f) + eps);
            }
        }
        __syncthreads();

        const float sc = s_scalars[2];
        const float4 gc0 = *reinterpret_cast<const float4*>(norm_conv + gamma_base + d0);
        const float4 gc1 = *reinterpret_cast<const float4*>(norm_conv + gamma_base + d1);
        *reinterpret_cast<float4*>(norm_out + io_base + d0) =
            make_float4(v0.x * sc * gc0.x, v0.y * sc * gc0.y, v0.z * sc * gc0.z, v0.w * sc * gc0.w);
        *reinterpret_cast<float4*>(norm_out + io_base + d1) =
            make_float4(v1.x * sc * gc1.x, v1.y * sc * gc1.y, v1.z * sc * gc1.z, v1.w * sc * gc1.w);
        ::extensa::pdl_trigger();
        return;
    }

    float ssk = 0.0f, ssq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float kv = key_raw[io_base + d];
        const float qv = R[io_base + d];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    ssk = warp_sum(ssk);
    ssq = warp_sum(ssq);
    if (lane == 0u) {
        sm_a[wid] = ssk;
        sm_b[wid] = ssq;
    }
    __syncthreads();
    if (wid == 0u) {
        float tk = warp_sum((lane < 8u) ? sm_a[lane] : 0.0f);
        float tq = warp_sum((lane < 8u) ? sm_b[lane] : 0.0f);
        if (lane == 0u) {
            s_scalars[0] = rsqrtf(tk / static_cast<float>(hidden) + eps);
            s_scalars[1] = rsqrtf(tq / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    const float inv_k = s_scalars[0];
    const float inv_q = s_scalars[1];
    float dot = 0.0f, ssv = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float kn = key_raw[io_base + d] * inv_k * norm_key[gamma_base + d];
        const float qn = R[io_base + d] * inv_q * norm_query[gamma_base + d];
        dot += kn * qn;
        const float vv = val[val_base + d];
        ssv += vv * vv;
    }
    dot = warp_sum(dot);
    ssv = warp_sum(ssv);
    if (lane == 0u) {
        sm_a[wid] = dot;
        sm_b[wid] = ssv;
    }
    __syncthreads();
    if (wid == 0u) {
        float td = warp_sum((lane < 8u) ? sm_a[lane] : 0.0f);
        float tv = warp_sum((lane < 8u) ? sm_b[lane] : 0.0f);
        if (lane == 0u) {
            const float s = td * rsqrtf(static_cast<float>(hidden));
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float g = sigmoidf(sgn * mag);
            gate_scalars_out[static_cast<size_t>(b) * hc + c] = g;
            s_scalars[2] = g * rsqrtf((tv * (g * g)) / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    const float sc = s_scalars[2];
    for (uint32_t d = tid; d < hidden; d += 256u) {
        norm_out[io_base + d] = val[val_base + d] * sc * norm_conv[gamma_base + d];
    }
    ::extensa::pdl_trigger();
}

template <bool HasBranch>
__global__ void ple_dilated_conv_residual_gated_window_kernel(float* __restrict__ hist,
                                                              const float* __restrict__ norm,
                                                              const float* __restrict__ conv_w,
                                                              const float* __restrict__ val,
                                                              const float* __restrict__ gate_scalars,
                                                              float* __restrict__ R,
                                                              uint32_t hidden,
                                                              uint32_t hc,
                                                              uint32_t batch,
                                                              bool write_hist,
                                                              uint8_t save0_mask,
                                                              uint8_t save1_mask,
                                                              uint8_t load0_mask,
                                                              uint8_t load1_mask,
                                                              uint32_t branch_split) {
    const uint32_t hc_dim = hidden * hc;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint32_t stream_c = c / hidden;
    const uint32_t d = c - stream_c * hidden;
    // PDL-v2 (W5A P7): norm/gate_scalars come from ple_norm_gate_conv_norm, val from the
    // projection grid; hist/conv_w are persistent/static. Wait before any of these reads.
    ::extensa::pdl_wait();
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f, f0_4 = 0.0f, f0_5 = 0.0f, f0_6 = 0.0f, f0_7 = 0.0f, f0_8 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f, f1_4 = 0.0f, f1_5 = 0.0f, f1_6 = 0.0f, f1_7 = 0.0f, f1_8 = 0.0f;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((load0_mask & bit) != 0u || (load0_mask == 0u && branch_split > 0u && t == branch_split)) {
                r0 = f0_0; r1 = f0_1; r2 = f0_2; r3 = f0_3; r4 = f0_4; r5 = f0_5; r6 = f0_6; r7 = f0_7; r8 = f0_8;
            } else if ((load1_mask & bit) != 0u) {
                r0 = f1_0; r1 = f1_1; r2 = f1_2; r3 = f1_3; r4 = f1_4; r5 = f1_5; r6 = f1_6; r7 = f1_7; r8 = f1_8;
            }
        }
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        const float g = gate_scalars[static_cast<size_t>(t) * hc + stream_c];
        const float gated_v = val[static_cast<size_t>(t) * hidden + d] * g;
        R[idx] += gated_v + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((save0_mask & bit) != 0u || (save0_mask == 0u && branch_split > 0u && t == 0u)) {
                f0_0 = r0; f0_1 = r1; f0_2 = r2; f0_3 = r3; f0_4 = r4; f0_5 = r5; f0_6 = r6; f0_7 = r7; f0_8 = r8;
            }
            if ((save1_mask & bit) != 0u) {
                f1_0 = r0; f1_1 = r1; f1_2 = r2; f1_3 = r3; f1_4 = r4; f1_5 = r5; f1_6 = r6; f1_7 = r7; f1_8 = r8;
            }
        }
    }
    if (write_hist) {
        h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    }
    ::extensa::pdl_trigger();
}

// Ragged per-slot twin of ple_dilated_conv_residual_gated_window_kernel<false> (same op order -> bit-exact).
__global__ void ple_dilated_conv_residual_gated_ragged_kernel(float* const* __restrict__ hist_ptrs,
                                                              const uint32_t* __restrict__ slot_tok_off,
                                                              const uint32_t* __restrict__ slot_tok_cnt,
                                                              const float* __restrict__ norm,
                                                              const float* __restrict__ conv_w,
                                                              const float* __restrict__ val,
                                                              const float* __restrict__ gate_scalars,
                                                              float* __restrict__ R,
                                                              uint32_t hidden,
                                                              uint32_t hc) {
    const uint32_t hc_dim = hidden * hc;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t slot = blockIdx.y;
    ::extensa::pdl_wait();
    const uint32_t cnt = slot_tok_cnt[slot];
    float* hist = hist_ptrs[slot];
    if (c >= hc_dim || cnt == 0u || hist == nullptr) {
        ::extensa::pdl_trigger();
        return;
    }
    const uint32_t off = slot_tok_off[slot];
    const uint32_t stream_c = c / hidden;
    const uint32_t d = c - stream_c * hidden;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t t = off + i;
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        const float g = gate_scalars[static_cast<size_t>(t) * hc + stream_c];
        const float gated_v = val[static_cast<size_t>(t) * hidden + d] * g;
        R[idx] += gated_v + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
    }
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    ::extensa::pdl_trigger();
}

__global__ void ple_dilated_conv_residual_kernel(float* __restrict__ hist,
                                                 const float* __restrict__ norm,
                                                 const float* __restrict__ conv_w,
                                                 const float* __restrict__ gated,
                                                 float* __restrict__ R,
                                                 uint32_t hc_dim) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    const float cur = norm[c];
    const float x0 = h[0];  // t - 9
    const float x1 = h[3];  // t - 6
    const float x2 = h[6];  // t - 3
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = x0 * w[0] + x1 * w[1] + x2 * w[2] + cur * w[3];
    const float act = sum * sigmoidf(sum);
    R[c] += gated[c] + act;

    // Shift 9-slot history ring forward by 1
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
    h[8] = cur;
}

// Batched PLE dilated conv1d across `batch` tokens in ONE launch: keeps 9-slot history + 4 weights in registers!
// When snap_base != nullptr, writes post-step-t 9-slot history directly into verify small snapshot slots (0 D2D copies!).
template <bool HasBranch>
__global__ void ple_dilated_conv_residual_window_kernel(float* __restrict__ hist,
                                                        const float* __restrict__ norm,
                                                        const float* __restrict__ conv_w,
                                                        const float* __restrict__ gated,
                                                        float* __restrict__ R,
                                                        uint32_t hc_dim,
                                                        uint32_t batch,
                                                        uint8_t* __restrict__ snap_base,
                                                        uint64_t snap_stride_bytes,
                                                        uint64_t ple_small_off_bytes,
                                                        bool write_hist,
                                                        uint32_t branch_split,
                                                        uint8_t save0_mask,
                                                        uint8_t save1_mask,
                                                        uint8_t load0_mask,
                                                        uint8_t load1_mask) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f, f8 = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f, g8 = 0.0f;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((load0_mask & bit) != 0u || (load0_mask == 0u && branch_split > 0u && t == branch_split)) {
                r0 = f0; r1 = f1; r2 = f2; r3 = f3; r4 = f4; r5 = f5; r6 = f6; r7 = f7; r8 = f8;
            } else if ((load1_mask & bit) != 0u) {
                r0 = g0; r1 = g1; r2 = g2; r3 = g3; r4 = g4; r5 = g5; r6 = g6; r7 = g7; r8 = g8;
            }
        }
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        R[idx] += gated[idx] + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
        if constexpr (HasBranch) {
            const uint32_t bit = (t < 8u) ? (1u << t) : 0u;
            if ((save0_mask & bit) != 0u || (save0_mask == 0u && branch_split > 0u && t == 0u)) {
                f0 = r0; f1 = r1; f2 = r2; f3 = r3; f4 = r4; f5 = r5; f6 = r6; f7 = r7; f8 = r8;
            }
            if ((save1_mask & bit) != 0u) {
                g0 = r0; g1 = r1; g2 = r2; g3 = r3; g4 = r4; g5 = r5; g6 = r6; g7 = r7; g8 = r8;
            }
        }
        if (snap_base != nullptr && (t + 1u) < batch) {
            float* sh = reinterpret_cast<float*>(
                            snap_base + static_cast<size_t>(t) * snap_stride_bytes + ple_small_off_bytes) +
                        static_cast<size_t>(c) * 9u;
            sh[0] = r0; sh[1] = r1; sh[2] = r2; sh[3] = r3; sh[4] = r4;
            sh[5] = r5; sh[6] = r6; sh[7] = r7; sh[8] = r8;
        }
    }
    if (write_hist) {
        h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    }
}

__global__ void ple_commit_hist_window_kernel(float* __restrict__ hist,
                                              const float* __restrict__ verify_ple_norm,
                                              uint32_t accepted,
                                              uint32_t hc_dim,
                                              uint32_t branch_b_start,
                                              uint64_t path_packed) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (path_packed != 0ull && t < 8u)
                                 ? static_cast<uint32_t>((path_packed >> (8u * t)) & 0xFFu)
                                 : ((t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u));
        const float cur = verify_ple_norm[static_cast<size_t>(row) * hc_dim + c];
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
    }
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
}

// Monotonic uint64 order key: higher float wins; on equal float, lower ID wins (SPEC-09 C3/C6/B).
__device__ __forceinline__ uint64_t f32_id_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}
__device__ __forceinline__ float order_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}
__device__ __forceinline__ int32_t order_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

__global__ void add_gated_shared_kernel(float* __restrict__ routed_out,
                                        const float* __restrict__ shared_out,
                                        const float* __restrict__ shared_gate_scalar,
                                        const float* __restrict__ cpu_out,
                                        bool has_gpu_hits,
                                        uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden) {
        float v = has_gpu_hits ? routed_out[d] : 0.0f;
        if (cpu_out != nullptr) v += cpu_out[d];
        v += shared_out[d] * sigmoidf(shared_gate_scalar[0]);
        routed_out[d] = v;
    }
}

__global__ void add_gated_shared_batch_kernel(float* __restrict__ routed_out,
                                              const float* __restrict__ shared_out,
                                              const float* __restrict__ shared_gate_scalars,
                                              const float* __restrict__ cpu_out,
                                              uint32_t has_gpu_mask,
                                              uint32_t has_cpu_mask,
                                              uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_gpu_mask >> b) & 1u));
    const bool has_cpu = (cpu_out != nullptr) &&
                         ((has_cpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_cpu_mask >> b) & 1u)));
    const float sg = sigmoidf(shared_gate_scalars[b]);
    if ((hidden & 3u) == 0u) {
        const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
        if (d4 >= hidden) return;
        const size_t idx = static_cast<size_t>(b) * hidden + d4;
        float4 v = has_gpu ? *reinterpret_cast<const float4*>(routed_out + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_cpu) {
            const float4 cv = *reinterpret_cast<const float4*>(cpu_out + idx);
            v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        const float4 sv = *reinterpret_cast<const float4*>(shared_out + idx);
        *reinterpret_cast<float4*>(routed_out + idx) =
            make_float4(fmaf(sv.x, sg, v.x), fmaf(sv.y, sg, v.y), fmaf(sv.z, sg, v.z), fmaf(sv.w, sg, v.w));
        return;
    }
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden) {
        const size_t idx = static_cast<size_t>(b) * hidden + d;
        float v = has_gpu ? routed_out[idx] : 0.0f;
        if (has_cpu) v += cpu_out[idx];
        v += shared_out[idx] * sg;
        routed_out[idx] = v;
    }
}

__global__ void add_gated_shared_batch_f16_cpu_kernel(float* __restrict__ routed_out,
                                                      const float* __restrict__ shared_out,
                                                      const float* __restrict__ shared_gate_scalars,
                                                      const uint16_t* __restrict__ cpu_out_f16,
                                                      uint32_t has_gpu_mask,
                                                      uint32_t has_cpu_mask,
                                                      uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d < hidden) {
        const size_t idx = static_cast<size_t>(b) * hidden + d;
        const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_gpu_mask >> b) & 1u));
        const bool has_cpu = (cpu_out_f16 != nullptr) &&
                             ((has_cpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_cpu_mask >> b) & 1u)));
        float v = has_gpu ? routed_out[idx] : 0.0f;
        if (has_cpu) v += f16_to_f32(cpu_out_f16[idx]);
        v += shared_out[idx] * sigmoidf(shared_gate_scalars[b]);
        routed_out[idx] = v;
    }
}

// B7: On-GPU interleaved Q8_16 quantizer matching cpu_nvfp4::quantize_split_q8_16_interleaved.
// 16 threads per 16-element group, 16 groups per 256-thread CTA (< 3 us for B=8, H=2048).
__global__ void __launch_bounds__(256)
quantize_f32_to_q8_16_interleaved_kernel(const float* __restrict__ x,
                                         int8_t* __restrict__ q_even,
                                         int8_t* __restrict__ q_odd,
                                         int32_t* __restrict__ bias12,
                                         float* __restrict__ scales,
                                         uint32_t hidden) {
    const uint32_t ng = hidden >> 4;
    const uint32_t g = blockIdx.x * 16u + (threadIdx.x >> 4);
    if (g >= ng) return;
    const uint32_t b = blockIdx.y;
    const uint32_t lane = threadIdx.x & 15u;

    const float v = x[static_cast<size_t>(b) * hidden + g * 16u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
    }
    const bool nz = (amax > 1e-30f);
    const float sc = nz ? (amax / 127.0f) : 0.0f;
    const float inv = nz ? (127.0f / amax) : 0.0f;
    const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
    const int32_t q = __float2int_rn(scaled);

    int32_t sum_q = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off, 16);
    }

    const size_t bg = static_cast<size_t>(b) * ng + g;
    if ((lane & 1u) == 0u) {
        q_even[bg * 8u + (lane >> 1)] = static_cast<int8_t>(q);
    } else {
        q_odd[bg * 8u + (lane >> 1)] = static_cast<int8_t>(q);
    }

    if (lane == 0u) {
        const uint32_t base = g & ~7u;
        const uint32_t slot = (base + 8u > ng) ? g : (base | ((g & 3u) << 1) | ((g >> 2) & 1u));
        const size_t bs = static_cast<size_t>(b) * ng + slot;
        bias12[bs] = sum_q * 12;
        scales[bs] = sc * 0.5f;
    }
}

// Wave 2 Deliverable 3: Low-Register (REG <= 48) Sister-Op Fusions
// =============================================================================
// Fusion 3A: Single-launch sister-op fusion at the 40x/round MoE boundary:
//   - CTA 0 (256t): router top-8 (8 warps = 1 warp/token, B<=8) + optional inline GPU-hit route planner
//   - CTAs 1..batch (256t each, parallel!): single coalesced read of mixed[b, 0..hidden-1] producing:
//       * optional shared_expert_gate BF16 dot product -> shared_gate_scalar[b]
//       * optional interleaved Q8_16 activation quantizer (bit-exact with quantize_f32_to_q8_16_interleaved)
//       * optional clamped FP16 pre-convert -> out_mixed_f16[b, 0..hidden-1]
__global__ void __launch_bounds__(256, 4)
moe_router_top8_gate_q8_plan_batch_kernel(const float* __restrict__ router_logits,
                                          const float* __restrict__ mixed,
                                          const uint16_t* __restrict__ shared_expert_gate_bf16,
                                          int32_t* __restrict__ router_ids,
                                          float* __restrict__ router_weights,
                                          float* __restrict__ shared_gate_scalar,
                                          uint32_t hidden,
                                          uint32_t batch,
                                          const int32_t* __restrict__ layer_expert_to_slot,
                                          const uint8_t* cache_base,
                                          uint64_t slot_bytes,
                                          const uint8_t** __restrict__ out_unique_slots,
                                          uint32_t* __restrict__ out_unique_off,
                                          uint32_t* __restrict__ out_unique_cnt,
                                          uint32_t* __restrict__ out_pair_tok,
                                          float* __restrict__ out_pair_w,
                                          uint32_t* __restrict__ out_num_unique_hits,
                                          int8_t* __restrict__ q_even,
                                          int8_t* __restrict__ q_odd,
                                          int32_t* __restrict__ bias12,
                                          float* __restrict__ q8_scales,
                                          uint16_t* __restrict__ out_mixed_f16) {
    const uint32_t tid = threadIdx.x;
    pdl_wait();

    if (blockIdx.x == 0u) {
        __shared__ int32_t s_ids[64];
        __shared__ float s_w[64];
        __shared__ uint32_t s_num_u;
        __shared__ uint32_t s_tot_p;

        const uint32_t b = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (b < batch) {
            const float* lr = router_logits + static_cast<size_t>(b) * 256u;
            int32_t* id_out = router_ids + static_cast<size_t>(b) * 8u;
            float* w_out = router_weights + static_cast<size_t>(b) * 8u;
            uint64_t keys[8];
            uint64_t lane_best = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float v = lr[lane + i * 32u];
                if (isnan(v)) v = -FLT_MAX;
                keys[i] = f32_id_order_key(v, lane + i * 32u);
                if (keys[i] > lane_best) lane_best = keys[i];
            }
            float sel_logit = -FLT_MAX;
            for (uint32_t rank = 0u; rank < 8u; ++rank) {
                uint64_t best_k = lane_best;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
                    if (ok > best_k) best_k = ok;
                }
                const int32_t best_id = order_key_to_id(best_k);
                const float best_v = order_key_to_f32(best_k);
                if ((best_id & 31) == static_cast<int32_t>(lane)) {
                    const uint32_t win_slot = static_cast<uint32_t>(best_id >> 5);
                    lane_best = 0ull;
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (i == win_slot) keys[i] = 0ull;
                        if (keys[i] > lane_best) lane_best = keys[i];
                    }
                    id_out[rank] = best_id;
                    s_ids[b * 8u + rank] = best_id;
                }
                if (rank == lane) sel_logit = best_v;
            }
            const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
            const float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
            float sel_sum = sel_w;
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
            sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
            if (lane < 8u) {
                const float wn = sel_w / sel_sum;
                w_out[lane] = wn;
                s_w[b * 8u + lane] = wn;
            }
        }

        if (layer_expert_to_slot != nullptr) {
            if (tid == 0u) {
                s_num_u = 0u;
                s_tot_p = 0u;
            }
            const int32_t slot = layer_expert_to_slot[tid];
            __syncthreads();
            const uint32_t total_pairs = batch * 8u;
            if (slot >= 0) {
                uint32_t cnt = 0u;
                for (uint32_t i = 0u; i < total_pairs; ++i) {
                    if (s_ids[i] == static_cast<int32_t>(tid)) ++cnt;
                }
                if (cnt > 0u) {
                    const uint32_t u = atomicAdd(&s_num_u, 1u);
                    uint32_t base = atomicAdd(&s_tot_p, cnt);
                    out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
                    out_unique_off[u] = base;
                    out_unique_cnt[u] = cnt;
                    for (uint32_t i = 0u; i < total_pairs; ++i) {
                        if (s_ids[i] == static_cast<int32_t>(tid)) {
                            out_pair_tok[base] = i >> 3;
                            out_pair_w[base] = s_w[i];
                            ++base;
                        }
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) *out_num_unique_hits = s_num_u;
        }
        pdl_trigger();
        return;
    }

    // CTAs 1..batch: process token b = blockIdx.x - 1 with ONE coalesced pass over mixed[b, 0..hidden-1].
    const uint32_t b = blockIdx.x - 1u;
    if (b >= batch) {
        pdl_trigger();
        return;
    }
    const uint32_t ng = hidden >> 4;
    const uint32_t lane16 = tid & 15u;
    const uint32_t g_base = tid >> 4;  // 0..15 (16 groups processed per iteration)
    const bool do_gate = (shared_expert_gate_bf16 != nullptr && shared_gate_scalar != nullptr);
    const bool do_q8 = (q_even != nullptr && q_odd != nullptr && bias12 != nullptr && q8_scales != nullptr);
    const bool do_f16 = (out_mixed_f16 != nullptr);

    const float* x_row = mixed + static_cast<size_t>(b) * hidden;
    float gate_acc = 0.0f;

    for (uint32_t g = g_base; g < ng; g += 16u) {
        const uint32_t col = g * 16u + lane16;
        const float v = x_row[col];
        if (do_gate) {
            gate_acc = fmaf(bf16_to_f32(shared_expert_gate_bf16[col]), v, gate_acc);
        }
        if (do_f16) {
            const float vc = fmaxf(-65504.0f, fminf(65504.0f, v));
            const __half h = __float2half_rn(vc);
            out_mixed_f16[static_cast<size_t>(b) * hidden + col] = *reinterpret_cast<const uint16_t*>(&h);
        }
        if (do_q8) {
            float amax = fabsf(v);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
            }
            const bool nz = (amax > 1e-30f);
            const float sc = nz ? (amax / 127.0f) : 0.0f;
            const float inv = nz ? (127.0f / amax) : 0.0f;
            const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
            const int32_t q = __float2int_rn(scaled);
            int32_t sum_q = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off, 16);
            }
            const size_t bg = static_cast<size_t>(b) * ng + g;
            if ((lane16 & 1u) == 0u) {
                q_even[bg * 8u + (lane16 >> 1)] = static_cast<int8_t>(q);
            } else {
                q_odd[bg * 8u + (lane16 >> 1)] = static_cast<int8_t>(q);
            }
            if (lane16 == 0u) {
                const uint32_t base = g & ~7u;
                const uint32_t slot = (base + 8u > ng) ? g : (base | ((g & 3u) << 1) | ((g >> 2) & 1u));
                const size_t bs = static_cast<size_t>(b) * ng + slot;
                bias12[bs] = sum_q * 12;
                q8_scales[bs] = sc * 0.5f;
            }
        }
    }

    if (do_gate) {
        gate_acc = warp_sum(gate_acc);
        __shared__ float s_gsum[8];
        if ((tid & 31u) == 0u) s_gsum[tid >> 5] = gate_acc;
        __syncthreads();
        if (tid < 32u) {
            float tot = warp_sum((tid < 8u) ? s_gsum[tid] : 0.0f);
            if (tid == 0u) shared_gate_scalar[b] = tot;
        }
    }
    pdl_trigger();
}

// Standalone low-register fallback helper for shared_expert_gate BF16 dot product (1 CTA/token, 256t).
__global__ void __launch_bounds__(256, 4)
shared_expert_gate_bf16_batch_kernel(const uint16_t* __restrict__ w_bf16,
                                     const float* __restrict__ x,
                                     float* __restrict__ out,
                                     uint32_t hidden) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(b) * hidden;
    float acc = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        acc = fmaf(bf16_to_f32(w_bf16[d]), xr[d], acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        const float tot = warp_sum((tid < 8u) ? sm[tid] : 0.0f);
        if (tid == 0u) out[b] = tot;
    }
}

// Fusion 3B: Low-register (REG <= 48) post-residual + per-stream RMSNorm + inline HC block_inject [4, 8192]
// using 4-CTA DSMEM cluster reduction on sm_90+ (grid = (4, batch), cluster = (4, 1, 1), 256t/CTA).
// Keeps xn[b, c, d] in registers while dotting against block_inject[j, c*2048 + d], eliminating re-read of xn!
__global__ void __launch_bounds__(256, 4)
gr_post_residual_rmsnorm_inject_cluster_kernel(float* __restrict__ R,
                                               const float* __restrict__ block_out,
                                               const float* __restrict__ prev_inject,
                                               const float* __restrict__ next_gamma,
                                               float* __restrict__ xn_out,
                                               const uint16_t* __restrict__ next_block_inject_bf16,
                                               float* __restrict__ next_inject_out,
                                               float eps) {
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t gamma_base = static_cast<size_t>(c) * kHidden;
    const size_t r_base = (static_cast<size_t>(b) * kHc + c) * kHidden;
    const size_t bo_base = static_cast<size_t>(b) * kHidden;

    pdl_wait();
    const float w = 2.0f * sigmoidf(prev_inject[static_cast<size_t>(b) * kHc + c] * 0.25f);

    const uint32_t d0 = tid * 4u;
    const uint32_t d1 = d0 + 1024u;
    const float4 r0 = *reinterpret_cast<const float4*>(R + r_base + d0);
    const float4 r1 = *reinterpret_cast<const float4*>(R + r_base + d1);
    const float4 bo0 = *reinterpret_cast<const float4*>(block_out + bo_base + d0);
    const float4 bo1 = *reinterpret_cast<const float4*>(block_out + bo_base + d1);
    const float4 rv0 = make_float4(fmaf(bo0.x, w, r0.x), fmaf(bo0.y, w, r0.y), fmaf(bo0.z, w, r0.z), fmaf(bo0.w, w, r0.w));
    const float4 rv1 = make_float4(fmaf(bo1.x, w, r1.x), fmaf(bo1.y, w, r1.y), fmaf(bo1.z, w, r1.z), fmaf(bo1.w, w, r1.w));
    *reinterpret_cast<float4*>(R + r_base + d0) = rv0;
    *reinterpret_cast<float4*>(R + r_base + d1) = rv1;

    float sum_sq = rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w +
                   rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
    __shared__ float smem[8];
    __shared__ float s_inv_rms;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ float s_inj_w[4][8];
    __shared__ float s_inj_c[4];
#endif
    sum_sq = warp_sum(sum_sq);
    if (lane == 0u) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0u) {
        const float tot = warp_sum((lane < 8u) ? smem[lane] : 0.0f);
        if (lane == 0u) s_inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float sc = s_inv_rms;
    const float4 g0 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0);
    const float4 g1 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d1);
    const float4 y0 = make_float4(rv0.x * sc * g0.x, rv0.y * sc * g0.y, rv0.z * sc * g0.z, rv0.w * sc * g0.w);
    const float4 y1 = make_float4(rv1.x * sc * g1.x, rv1.y * sc * g1.y, rv1.z * sc * g1.z, rv1.w * sc * g1.w);
    *reinterpret_cast<float4*>(xn_out + r_base + d0) = y0;
    *reinterpret_cast<float4*>(xn_out + r_base + d1) = y1;
    // Trigger PDL early so downstream hc_down CTAs launch & preload static Q6 weights
    // concurrently with the block_inject dot + cluster sync tail!
    pdl_trigger();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint16_t* wj = next_block_inject_bf16 + static_cast<size_t>(j) * 8192u + gamma_base;
        const uint2 raw0 = *reinterpret_cast<const uint2*>(wj + d0);
        const uint2 raw1 = *reinterpret_cast<const uint2*>(wj + d1);
        const float2 f00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0.x));
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0.y));
        const float2 f10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1.x));
        const float2 f11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1.y));
        float dot = fmaf(y0.x, f00.x, fmaf(y0.y, f00.y, fmaf(y0.z, f01.x, y0.w * f01.y)));
        dot = fmaf(y1.x, f10.x, fmaf(y1.y, f10.y, fmaf(y1.z, f11.x, fmaf(y1.w, f11.y, dot))));
        dot = warp_sum(dot);
        if (lane == 0u) s_inj_w[j][wid] = dot;
    }
    __syncthreads();
    if (wid < 4u) {
        const float tot = warp_sum((lane < 8u) ? s_inj_w[wid][lane] : 0.0f);
        if (lane == 0u) s_inj_c[wid] = tot;
    }
    __syncthreads();

    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();
    if (c == 0u && tid < 4u) {
        float acc = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* remote = cl.map_shared_rank(s_inj_c, r);
            acc += remote[tid];
        }
        next_inject_out[static_cast<size_t>(b) * 4u + tid] = acc;
    }
    cl.sync();
#else
    (void)next_block_inject_bf16;
    (void)next_inject_out;
#endif
}

// Fallback BF16 block_inject [4, hc*hidden] dot xn [batch, hc*hidden] (4 CTAs/token, 128t).
__global__ void __launch_bounds__(128, 4)
hc_block_inject_bf16_batch_kernel(const uint16_t* __restrict__ block_inject_bf16,
                                  const float* __restrict__ xn,
                                  float* __restrict__ out,
                                  uint32_t hc_dim) {
    const uint32_t j = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint16_t* wj = block_inject_bf16 + static_cast<size_t>(j) * hc_dim;
    const float* xr = xn + static_cast<size_t>(b) * hc_dim;
    float acc = 0.0f;
    for (uint32_t d = tid; d < hc_dim; d += 128u) {
        acc = fmaf(bf16_to_f32(wj[d]), xr[d], acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        const float tot = warp_sum((tid < 4u) ? sm[tid] : 0.0f);
        if (tid == 0u) out[static_cast<size_t>(b) * 4u + j] = tot;
    }
}

std::atomic<int> g_fuse_router_hc_override{-1};

// =============================================================================
// Wave 3B q4x-join: Direct Mapped Publication + Zero-Copy Mapped Combine Kernels
// =============================================================================
__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ void atom_release_sys_add_u32(uint32_t* ptr, uint32_t inc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" :: "l"(ptr), "r"(inc) : "memory");
#else
    // Never executed before Volta (device_join_gpu_supported() requires cc >= 7.0). A system-scope
    // atomic here makes the Windows driver reject the whole module on Pascal (error 801).
    __threadfence_system();
    atomicAdd(ptr, inc);
#endif
}

__device__ __forceinline__ uint2 ld_cv_u2(const uint2* ptr) {
    uint2 r;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint16_t ld_cv_u16(const uint16_t* ptr) {
    uint16_t r;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(r) : "l"(ptr));
    return r;
}

// Single-launch fused router top-8 + device hit route planner + coalesced 128-bit PCIe publication
// of router IDs/weights (CTA 0) and interleaved Q8_16 activations (CTAs 1..batch) directly to
// GPU-mapped pinned host memory with system-scope release doorbells (0 D2H DMAs, 0 ev_router_!).
__global__ void __launch_bounds__(256, 4)
moe_router_top8_q8_plan_publish_kernel(const float* __restrict__ router_logits,
                                       const float* __restrict__ mixed,
                                       const int32_t* __restrict__ layer_expert_to_slot,
                                       const uint8_t* cache_base,
                                       uint64_t slot_bytes,
                                       uint32_t batch,
                                       const uint8_t** __restrict__ out_unique_slots,
                                       uint32_t* __restrict__ out_unique_off,
                                       uint32_t* __restrict__ out_unique_cnt,
                                       uint32_t* __restrict__ out_pair_tok,
                                       float* __restrict__ out_pair_w,
                                       uint32_t* __restrict__ out_num_unique_hits,
                                       int32_t* __restrict__ mapped_router_ids,
                                       float* __restrict__ mapped_router_weights,
                                       int8_t* __restrict__ mapped_q8_even,
                                       int8_t* __restrict__ mapped_q8_odd,
                                       int32_t* __restrict__ mapped_q8_bias12,
                                       float* __restrict__ mapped_q8_scales,
                                       uint32_t* __restrict__ mapped_gpu_router_seq,
                                       uint32_t* __restrict__ mapped_gpu_q8_done,
                                       uint32_t publish_seq) {
    const uint32_t tid = threadIdx.x;
    pdl_wait();

    if (blockIdx.x == 0u) {
        __shared__ alignas(16) int32_t s_ids[64];
        __shared__ alignas(16) float s_w[64];
        __shared__ uint32_t s_num_u;
        __shared__ uint32_t s_tot_p;

        if (tid == 0u) {
            s_num_u = 0u;
            s_tot_p = 0u;
        }
        const int32_t slot = layer_expert_to_slot[tid];

        const uint32_t b = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (b < batch) {
            const float* lr = router_logits + static_cast<size_t>(b) * 256u;
            uint64_t keys[8];
            uint64_t lane_best = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float v = lr[lane + i * 32u];
                if (isnan(v)) v = -FLT_MAX;
                keys[i] = f32_id_order_key(v, lane + i * 32u);
                if (keys[i] > lane_best) lane_best = keys[i];
            }
            float sel_logit = -FLT_MAX;
            for (uint32_t rank = 0u; rank < 8u; ++rank) {
                uint64_t best_k = lane_best;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
                    if (ok > best_k) best_k = ok;
                }
                const int32_t best_id = order_key_to_id(best_k);
                const float best_v = order_key_to_f32(best_k);
                if ((best_id & 31) == static_cast<int32_t>(lane)) {
                    const uint32_t win_slot = static_cast<uint32_t>(best_id >> 5);
                    lane_best = 0ull;
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (i == win_slot) keys[i] = 0ull;
                        if (keys[i] > lane_best) lane_best = keys[i];
                    }
                    s_ids[b * 8u + rank] = best_id;
                }
                if (rank == lane) sel_logit = best_v;
            }
            const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
            const float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
            float sel_sum = sel_w;
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
            sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
            sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
            if (lane < 8u) {
                s_w[b * 8u + lane] = sel_w / sel_sum;
            }
        }
        __syncthreads();

        // Blast packed router IDs & weights as coalesced 128-bit PCIe stores (overlaps with Phase 2 hit plan!)
        const uint32_t n_vec = batch * 2u;  // 8 int32/float per token = 2 uint4s
        if (tid < n_vec) {
            reinterpret_cast<uint4*>(mapped_router_ids)[tid] = reinterpret_cast<const uint4*>(s_ids)[tid];
            reinterpret_cast<uint4*>(mapped_router_weights)[tid] = reinterpret_cast<const uint4*>(s_w)[tid];
        }

        // Phase 2: Exact device route planner directly over s_ids/s_w in SMEM
        const uint32_t total_pairs = batch * 8u;
        if (slot >= 0) {
            uint32_t cnt = 0u;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(tid)) ++cnt;
            }
            if (cnt > 0u) {
                const uint32_t u = atomicAdd(&s_num_u, 1u);
                uint32_t base = atomicAdd(&s_tot_p, cnt);
                out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
                out_unique_off[u] = base;
                out_unique_cnt[u] = cnt;
                for (uint32_t i = 0u; i < total_pairs; ++i) {
                    if (s_ids[i] == static_cast<int32_t>(tid)) {
                        out_pair_tok[base] = i >> 3;
                        out_pair_w[base] = s_w[i];
                        ++base;
                    }
                }
            }
        }
        if (tid < n_vec) {
            __threadfence_system();
        }
        __syncthreads();
        if (tid == 0u) {
            *out_num_unique_hits = s_num_u;
            st_release_sys_u32(mapped_gpu_router_seq, publish_seq);
        }
        pdl_trigger();
        return;
    }

    // CTAs 1..batch: quantize mixed[b, 0..2047] -> 3 KB SMEM -> single coalesced 128-bit PCIe blast (24 cache lines!)
    const uint32_t b = blockIdx.x - 1u;
    if (b >= batch) {
        pdl_trigger();
        return;
    }
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kNg = 128u;
    __shared__ alignas(16) int8_t s_even[1024];
    __shared__ alignas(16) int8_t s_odd[1024];
    __shared__ alignas(16) int32_t s_bias[128];
    __shared__ alignas(16) float s_sc[128];

    const uint32_t lane16 = tid & 15u;
    const uint32_t g_base = tid >> 4;
    const float* x_row = mixed + static_cast<size_t>(b) * kHidden;

#pragma unroll
    for (uint32_t g = g_base; g < kNg; g += 16u) {
        const float v = x_row[g * 16u + lane16];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 16));
        }
        const bool nz = (amax > 1e-30f);
        const float sc = nz ? (amax / 127.0f) : 0.0f;
        const float inv = nz ? (127.0f / amax) : 0.0f;
        const float scaled = fminf(127.0f, fmaxf(-127.0f, v * inv));
        const int32_t q = __float2int_rn(scaled);
        int32_t sum_q = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off, 16);
        }
        if ((lane16 & 1u) == 0u) {
            s_even[g * 8u + (lane16 >> 1)] = static_cast<int8_t>(q);
        } else {
            s_odd[g * 8u + (lane16 >> 1)] = static_cast<int8_t>(q);
        }
        if (lane16 == 0u) {
            const uint32_t base = g & ~7u;
            const uint32_t slot = base | ((g & 3u) << 1) | ((g >> 2) & 1u);
            s_bias[slot] = sum_q * 12;
            s_sc[slot] = sc * 0.5f;
        }
    }
    __syncthreads();

    // 192 coalesced 16-byte stores = 3,072 B per token = 24 full 128B PCIe cache lines!
    if (tid < 64u) {
        reinterpret_cast<uint4*>(mapped_q8_even + static_cast<size_t>(b) * 1024u)[tid] =
            reinterpret_cast<const uint4*>(s_even)[tid];
    } else if (tid < 128u) {
        const uint32_t idx = tid - 64u;
        reinterpret_cast<uint4*>(mapped_q8_odd + static_cast<size_t>(b) * 1024u)[idx] =
            reinterpret_cast<const uint4*>(s_odd)[idx];
    } else if (tid < 160u) {
        const uint32_t idx = tid - 128u;
        reinterpret_cast<uint4*>(mapped_q8_bias12 + static_cast<size_t>(b) * 128u)[idx] =
            reinterpret_cast<const uint4*>(s_bias)[idx];
    } else if (tid < 192u) {
        const uint32_t idx = tid - 160u;
        reinterpret_cast<uint4*>(mapped_q8_scales + static_cast<size_t>(b) * 128u)[idx] =
            reinterpret_cast<const uint4*>(s_sc)[idx];
    }
    if (tid < 192u) {
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0u) {
        atom_release_sys_add_u32(mapped_gpu_q8_done, 1u);
    }
    pdl_trigger();
}

// 1 CTA (256 threads) per token b: reads routed_out, shared_out, and mapped FP16 cpu_out ONCE
// (4x less PCIe read traffic: 32 KB vs 128 KB!), updates all 4 HC residual streams R[b, 0..3],
// computes bit-exact next per-stream RMSNorm xn_out[b, 0..3] in registers, and (when DoInject=true)
// fuses next layer's attn_hc.block_inject [4, 8192] dot product directly from registers with 0 DSMEM!
template <bool DoInject>
__global__ void __launch_bounds__(256, 4)
moe_combine_mapped_post_residual_rmsnorm_kernel(float* __restrict__ R,
                                                const float* __restrict__ routed_out,
                                                const float* __restrict__ shared_out,
                                                const float* __restrict__ shared_gate_scalars,
                                                const uint16_t* __restrict__ mapped_cpu_out_f16,
                                                uint32_t has_gpu_mask,
                                                uint32_t has_cpu_mask,
                                                const float* inject,
                                                const float* __restrict__ next_gamma,
                                                float* __restrict__ xn_out,
                                                const uint16_t* __restrict__ next_block_inject_bf16,
                                                float* next_inject_out,
                                                float eps) {
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t bo_base = static_cast<size_t>(b) * kHidden;
    const uint32_t d0 = tid * 4u;
    const uint32_t d1 = d0 + 1024u;
    const bool do_norm = (next_gamma != nullptr && xn_out != nullptr);
    const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (((has_gpu_mask >> b) & 1u) != 0u);
    const bool has_cpu = (mapped_cpu_out_f16 != nullptr) &&
                         ((has_cpu_mask == 0xFFFFFFFFu) || (((has_cpu_mask >> b) & 1u) != 0u));

    pdl_wait();
    __shared__ float smem[4][8];
    __shared__ float s_inv_rms[4];
    __shared__ float s_inj_w[DoInject ? 4 : 1][DoInject ? 8 : 1];

    float4 v0 = has_gpu ? *reinterpret_cast<const float4*>(routed_out + bo_base + d0)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = has_gpu ? *reinterpret_cast<const float4*>(routed_out + bo_base + d1)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (has_cpu) {
        const uint2 u0 = ld_cv_u2(reinterpret_cast<const uint2*>(mapped_cpu_out_f16 + bo_base + d0));
        const uint2 u1 = ld_cv_u2(reinterpret_cast<const uint2*>(mapped_cpu_out_f16 + bo_base + d1));
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
        const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
        const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
        v0.x += a0.x; v0.y += a0.y; v0.z += b0.x; v0.w += b0.y;
        v1.x += a1.x; v1.y += a1.y; v1.z += b1.x; v1.w += b1.y;
    }
    const float sg = sigmoidf(shared_gate_scalars[b]);
    const float4 s0 = *reinterpret_cast<const float4*>(shared_out + bo_base + d0);
    const float4 s1 = *reinterpret_cast<const float4*>(shared_out + bo_base + d1);
    const float4 bo0 = make_float4(fmaf(s0.x, sg, v0.x), fmaf(s0.y, sg, v0.y), fmaf(s0.z, sg, v0.z), fmaf(s0.w, sg, v0.w));
    const float4 bo1 = make_float4(fmaf(s1.x, sg, v1.x), fmaf(s1.y, sg, v1.y), fmaf(s1.z, sg, v1.z), fmaf(s1.w, sg, v1.w));

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

#pragma unroll
    for (uint32_t c = 0u; c < kHc; ++c) {
        const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * kHc + c] * 0.25f);
        const size_t r_base = (static_cast<size_t>(b) * kHc + c) * kHidden;
        const float4 r0 = *reinterpret_cast<const float4*>(R + r_base + d0);
        const float4 r1 = *reinterpret_cast<const float4*>(R + r_base + d1);
        const float4 rv0 = make_float4(fmaf(bo0.x, w, r0.x), fmaf(bo0.y, w, r0.y), fmaf(bo0.z, w, r0.z), fmaf(bo0.w, w, r0.w));
        const float4 rv1 = make_float4(fmaf(bo1.x, w, r1.x), fmaf(bo1.y, w, r1.y), fmaf(bo1.z, w, r1.z), fmaf(bo1.w, w, r1.w));
        *reinterpret_cast<float4*>(R + r_base + d0) = rv0;
        *reinterpret_cast<float4*>(R + r_base + d1) = rv1;
        if (do_norm) {
            float sum_sq = rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w +
                           rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
            sum_sq = warp_sum(sum_sq);
            if (lane == 0u) smem[c][wid] = sum_sq;
            __syncthreads();
            if (wid == 0u) {
                const float tot = warp_sum((lane < 8u) ? smem[c][lane] : 0.0f);
                if (lane == 0u) s_inv_rms[c] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float sc = s_inv_rms[c];
            const size_t gamma_base = static_cast<size_t>(c) * kHidden;
            const float4 g0 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0);
            const float4 g1 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d1);
            const float4 y0 = make_float4(rv0.x * sc * g0.x, rv0.y * sc * g0.y, rv0.z * sc * g0.z, rv0.w * sc * g0.w);
            const float4 y1 = make_float4(rv1.x * sc * g1.x, rv1.y * sc * g1.y, rv1.z * sc * g1.z, rv1.w * sc * g1.w);
            *reinterpret_cast<float4*>(xn_out + r_base + d0) = y0;
            *reinterpret_cast<float4*>(xn_out + r_base + d1) = y1;
            if constexpr (DoInject) {
                auto accum_inj = [&](uint32_t j, float& acc) {
                    const uint16_t* wj = next_block_inject_bf16 + static_cast<size_t>(j) * 8192u + gamma_base;
                    const uint2 raw0 = *reinterpret_cast<const uint2*>(wj + d0);
                    const uint2 raw1 = *reinterpret_cast<const uint2*>(wj + d1);
                    const float2 f00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0.x));
                    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw0.y));
                    const float2 f10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1.x));
                    const float2 f11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw1.y));
                    acc = fmaf(y0.x, f00.x, fmaf(y0.y, f00.y, fmaf(y0.z, f01.x, fmaf(y0.w, f01.y, acc))));
                    acc = fmaf(y1.x, f10.x, fmaf(y1.y, f10.y, fmaf(y1.z, f11.x, fmaf(y1.w, f11.y, acc))));
                };
                accum_inj(0u, inj0);
                accum_inj(1u, inj1);
                accum_inj(2u, inj2);
                accum_inj(3u, inj3);
            }
        }
    }

    pdl_trigger();
    if constexpr (DoInject) {
        if (do_norm) {
            inj0 = warp_sum(inj0);
            inj1 = warp_sum(inj1);
            inj2 = warp_sum(inj2);
            inj3 = warp_sum(inj3);
            if (lane == 0u) {
                s_inj_w[0][wid] = inj0;
                s_inj_w[1][wid] = inj1;
                s_inj_w[2][wid] = inj2;
                s_inj_w[3][wid] = inj3;
            }
            __syncthreads();
            if (wid < 4u) {
                const float tot = warp_sum((lane < 8u) ? s_inj_w[wid][lane] : 0.0f);
                if (lane == 0u) next_inject_out[static_cast<size_t>(b) * 4u + wid] = tot;
            }
        }
    } else {
        (void) next_block_inject_bf16;
        (void) next_inject_out;
        (void) s_inj_w;
    }
}

// Coherent zero-copy mapped FP16 CPU partial combine (used in --profile join mode).
__global__ void add_gated_shared_batch_f16_cpu_mapped_kernel(float* __restrict__ routed_out,
                                                             const float* __restrict__ shared_out,
                                                             const float* __restrict__ shared_gate_scalars,
                                                             const uint16_t* __restrict__ mapped_cpu_out_f16,
                                                             uint32_t has_gpu_mask,
                                                             uint32_t has_cpu_mask,
                                                             uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_gpu_mask >> b) & 1u));
    const bool has_cpu = (mapped_cpu_out_f16 != nullptr) &&
                         ((has_cpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_cpu_mask >> b) & 1u)));
    const float sg = sigmoidf(shared_gate_scalars[b]);
    if ((hidden & 3u) == 0u) {
        const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
        if (d4 >= hidden) return;
        const size_t idx = static_cast<size_t>(b) * hidden + d4;
        float4 v = has_gpu ? *reinterpret_cast<const float4*>(routed_out + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_cpu) {
            const uint2 u = ld_cv_u2(reinterpret_cast<const uint2*>(mapped_cpu_out_f16 + idx));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            v.x += f01.x; v.y += f01.y; v.z += f23.x; v.w += f23.y;
        }
        const float4 sv = *reinterpret_cast<const float4*>(shared_out + idx);
        *reinterpret_cast<float4*>(routed_out + idx) =
            make_float4(fmaf(sv.x, sg, v.x), fmaf(sv.y, sg, v.y), fmaf(sv.z, sg, v.z), fmaf(sv.w, sg, v.w));
        return;
    }
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden) {
        const size_t idx = static_cast<size_t>(b) * hidden + d;
        float v = has_gpu ? routed_out[idx] : 0.0f;
        if (has_cpu) v += f16_to_f32(ld_cv_u16(mapped_cpu_out_f16 + idx));
        v += shared_out[idx] * sg;
        routed_out[idx] = v;
    }
}

bool hc_cluster4_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    static std::vector<std::atomic<int>> cached(device_cache_slot_count());
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0) return false;
    const size_t index = static_cast<size_t>(dev);
    std::atomic<int>* slot = index < cached.size() ? &cached[index] : nullptr;
    int result = slot != nullptr ? slot->load(std::memory_order_acquire) : 0;
    if (result == 0) {
        int major = 0, cl_ok = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cl_ok, cudaDevAttrClusterLaunch, dev);
        cudaFuncAttributes fa{};
        const void* fn = reinterpret_cast<const void*>(gr_post_residual_rmsnorm_inject_cluster_kernel);
        if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
            result = (major >= 9 && cl_ok != 0 && fa.binaryVersion >= 90) ? 1 : -1;
        } else {
            (void) cudaGetLastError();
            result = -1;
        }
        if (slot != nullptr) {
            int expected = 0;
            slot->compare_exchange_strong(expected, result, std::memory_order_release,
                                          std::memory_order_relaxed);
            result = (expected == 0) ? result : expected;
        }
    }
    return result > 0;
#else
    return false;
#endif
}


// Phase 14B Decode Fusion #3: Fused MoE Combine (GPU hits + optional CPU misses [FP32 or FP16] + gated shared expert)
// + HC Post-Residual + Optional Next Per-Stream RMSNorm (eliminates 40 launches & d_b_block_out_ R/W!).
template <bool CpuF16>
__global__ void __launch_bounds__(256)
moe_combine_post_residual_rmsnorm_kernel(float* __restrict__ R,
                                         const float* __restrict__ routed_out,
                                         const float* __restrict__ shared_out,
                                         const float* __restrict__ shared_gate_scalars,
                                         const void* __restrict__ cpu_out_raw,
                                         uint32_t has_gpu_mask,
                                         uint32_t has_cpu_mask,
                                         const float* __restrict__ inject,
                                         const float* __restrict__ next_gamma,
                                         float* __restrict__ xn_out,
                                         uint32_t hidden,
                                         uint32_t hc,
                                         float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t r_base = (static_cast<size_t>(b) * hc + c) * hidden;
    const size_t bo_base = static_cast<size_t>(b) * hidden;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_gpu_mask >> b) & 1u));
    const bool has_cpu = (cpu_out_raw != nullptr) &&
                         ((has_cpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_cpu_mask >> b) & 1u)));
    const bool do_norm = (next_gamma != nullptr && xn_out != nullptr);

    // W5A P2: strictly preload immutable R (r0/r1), inject (gate w), and next_gamma
    // (g0/g1) BEFORE pdl_wait(). routed_out/shared_out/shared_gate_scalars are written
    // by the immediate predecessor and are NEVER preloaded.
    const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = r0;
    float4 g0 = r0;
    float4 g1 = r0;
    if (hidden == 2048u) {
        const uint32_t d0p = tid * 4u;
        r0 = *reinterpret_cast<const float4*>(R + r_base + d0p);
        r1 = *reinterpret_cast<const float4*>(R + r_base + d0p + 1024u);
        if (do_norm) {
            g0 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0p);
            g1 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0p + 1024u);
        }
    }

    ::extensa::pdl_wait();
    ::extensa::pdl_trigger();
    const float sg = sigmoidf(shared_gate_scalars[b]);

    if (hidden == 2048u) {
        const uint32_t d0 = tid * 4u;
        const uint32_t d1 = d0 + 1024u;

        float4 v0 = has_gpu ? *reinterpret_cast<const float4*>(routed_out + bo_base + d0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = has_gpu ? *reinterpret_cast<const float4*>(routed_out + bo_base + d1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_cpu) {
            if constexpr (CpuF16) {
                const auto* cpu_h = static_cast<const __half*>(cpu_out_raw);
                const uint2 u0 = *reinterpret_cast<const uint2*>(cpu_h + bo_base + d0);
                const uint2 u1 = *reinterpret_cast<const uint2*>(cpu_h + bo_base + d1);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
                v0.x += a0.x; v0.y += a0.y; v0.z += b0.x; v0.w += b0.y;
                v1.x += a1.x; v1.y += a1.y; v1.z += b1.x; v1.w += b1.y;
            } else {
                const auto* cpu_f = static_cast<const float*>(cpu_out_raw);
                const float4 c0 = *reinterpret_cast<const float4*>(cpu_f + bo_base + d0);
                const float4 c1 = *reinterpret_cast<const float4*>(cpu_f + bo_base + d1);
                v0.x += c0.x; v0.y += c0.y; v0.z += c0.z; v0.w += c0.w;
                v1.x += c1.x; v1.y += c1.y; v1.z += c1.z; v1.w += c1.w;
            }
        }
        const float4 s0 = *reinterpret_cast<const float4*>(shared_out + bo_base + d0);
        const float4 s1 = *reinterpret_cast<const float4*>(shared_out + bo_base + d1);
        const float4 bo0 = make_float4(fmaf(s0.x, sg, v0.x), fmaf(s0.y, sg, v0.y), fmaf(s0.z, sg, v0.z), fmaf(s0.w, sg, v0.w));
        const float4 bo1 = make_float4(fmaf(s1.x, sg, v1.x), fmaf(s1.y, sg, v1.y), fmaf(s1.z, sg, v1.z), fmaf(s1.w, sg, v1.w));

        // r0/r1 were preloaded before pdl_wait() (immutable residual).
        const float4 rv0 = make_float4(fmaf(bo0.x, w, r0.x), fmaf(bo0.y, w, r0.y), fmaf(bo0.z, w, r0.z), fmaf(bo0.w, w, r0.w));
        const float4 rv1 = make_float4(fmaf(bo1.x, w, r1.x), fmaf(bo1.y, w, r1.y), fmaf(bo1.z, w, r1.z), fmaf(bo1.w, w, r1.w));
        *reinterpret_cast<float4*>(R + r_base + d0) = rv0;
        *reinterpret_cast<float4*>(R + r_base + d1) = rv1;

        if (do_norm) {
            float sum_sq = rv0.x * rv0.x + rv0.y * rv0.y + rv0.z * rv0.z + rv0.w * rv0.w +
                           rv1.x * rv1.x + rv1.y * rv1.y + rv1.z * rv1.z + rv1.w * rv1.w;
            __shared__ float smem[8];
            sum_sq = warp_sum(sum_sq);
            if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
            __syncthreads();
            float total = (tid < 8u) ? smem[tid] : 0.0f;
            total = warp_sum(total);
            __shared__ float inv_rms;
            if (tid == 0u) inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
            __syncthreads();
            const float sc = inv_rms;
            // g0/g1 were preloaded before pdl_wait() (immutable next_gamma).
            *reinterpret_cast<float4*>(xn_out + r_base + d0) =
                make_float4(rv0.x * sc * g0.x, rv0.y * sc * g0.y, rv0.z * sc * g0.z, rv0.w * sc * g0.w);
            *reinterpret_cast<float4*>(xn_out + r_base + d1) =
                make_float4(rv1.x * sc * g1.x, rv1.y * sc * g1.y, rv1.z * sc * g1.z, rv1.w * sc * g1.w);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        float v = has_gpu ? routed_out[bo_base + d] : 0.0f;
        if (has_cpu) {
            if constexpr (CpuF16) {
                v += __half2float(static_cast<const __half*>(cpu_out_raw)[bo_base + d]);
            } else {
                v += static_cast<const float*>(cpu_out_raw)[bo_base + d];
            }
        }
        const float bo = fmaf(shared_out[bo_base + d], sg, v);
        const float rv = fmaf(bo, w, R[r_base + d]);
        R[r_base + d] = rv;
        sum_sq = fmaf(rv, rv, sum_sq);
    }
    if (do_norm) {
        __shared__ float smem[8];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0u) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
        __syncthreads();
        const float sc = inv_rms;
        for (uint32_t d = tid; d < hidden; d += 256u) {
            xn_out[r_base + d] = R[r_base + d] * sc * next_gamma[gamma_base + d];
        }
    }
}


}  // namespace

bool fuse_router_hc_enabled() {
    const int ov = g_fuse_router_hc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return true;
}

void fuse_router_hc_set_override(int mode) {
    g_fuse_router_hc_override.store(mode, std::memory_order_relaxed);
}

bool moe_router_top8_gate_q8_plan_batch(const float* router_logits_dev,
                                        const float* mixed_dev,
                                        const uint16_t* shared_expert_gate_bf16_dev,
                                        int32_t* router_ids_dev,
                                        float* router_weights_dev,
                                        float* shared_gate_scalar_dev,
                                        uint32_t hidden,
                                        uint32_t batch,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* layer_expert_to_slot_dev,
                                        const uint8_t* cache_base_dev,
                                        uint64_t slot_bytes,
                                        const uint8_t** out_unique_slots_dev,
                                        uint32_t* out_unique_off_dev,
                                        uint32_t* out_unique_cnt_dev,
                                        uint32_t* out_pair_tok_dev,
                                        float* out_pair_w_dev,
                                        uint32_t* out_num_unique_hits_dev,
                                        int8_t* q_even_dev,
                                        int8_t* q_odd_dev,
                                        int32_t* bias12_dev,
                                        float* q8_scales_dev,
                                        uint16_t* out_mixed_f16_dev) {
    if (batch == 0u) return true;
    if (batch > 8u || (hidden & 15u) != 0u) {
        err = "moe_router_top8_gate_q8_plan_batch requires 1 <= batch <= 8 and hidden % 16 == 0";
        return false;
    }
    const bool do_gate = (shared_expert_gate_bf16_dev != nullptr && shared_gate_scalar_dev != nullptr);
    const bool do_q8 = (q_even_dev != nullptr && q_odd_dev != nullptr && bias12_dev != nullptr && q8_scales_dev != nullptr);
    const bool do_f16 = (out_mixed_f16_dev != nullptr);
    const bool do_plan = (layer_expert_to_slot_dev != nullptr && out_unique_slots_dev != nullptr &&
                          out_unique_off_dev != nullptr && out_unique_cnt_dev != nullptr &&
                          out_pair_tok_dev != nullptr && out_pair_w_dev != nullptr &&
                          out_num_unique_hits_dev != nullptr);
    const bool has_mixed_ops = (mixed_dev != nullptr) && (do_gate || do_q8 || do_f16);
    auto cs = static_cast<cudaStream_t>(stream);

    if (!fuse_router_hc_enabled()) {
        if (!moe_router_top8(router_logits_dev, router_ids_dev, router_weights_dev, stream, err, batch)) return false;
        if (do_plan) {
            if (!moe_plan_route_batch(router_ids_dev, router_weights_dev, layer_expert_to_slot_dev,
                                      cache_base_dev, slot_bytes, batch,
                                      out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                                      out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev, stream, err)) {
                return false;
            }
        }
        if (do_gate && mixed_dev != nullptr) {
            shared_expert_gate_bf16_batch_kernel<<<batch, 256u, 0, cs>>>(
                shared_expert_gate_bf16_dev, mixed_dev, shared_gate_scalar_dev, hidden);
            if (!check_launch("shared_expert_gate_bf16_batch", err)) return false;
        }
        if (do_q8 && mixed_dev != nullptr) {
            if (!quantize_f32_to_q8_16_interleaved(mixed_dev, q_even_dev, q_odd_dev, bias12_dev, q8_scales_dev,
                                                   hidden, batch, stream, err)) {
                return false;
            }
        }
        if (do_f16 && mixed_dev != nullptr) {
            ::extensa::ops::detail::launch_f32_to_f16_vec(mixed_dev, out_mixed_f16_dev, batch * hidden, cs);
            if (!check_launch("moe_router_f32_to_f16_fallback", err)) return false;
        }
        return true;
    }

    const uint32_t grid_x = has_mixed_ops ? (1u + batch) : 1u;
    return pdl_launch("moe_router_top8_gate_q8_plan_batch", err,
                      moe_router_top8_gate_q8_plan_batch_kernel,
                      dim3(grid_x), dim3(256u), 0, cs,
                      router_logits_dev, mixed_dev,
                      do_gate ? shared_expert_gate_bf16_dev : nullptr,
                      router_ids_dev, router_weights_dev,
                      do_gate ? shared_gate_scalar_dev : nullptr,
                      hidden, batch,
                      do_plan ? layer_expert_to_slot_dev : nullptr,
                      cache_base_dev, slot_bytes,
                      out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                      out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev,
                      do_q8 ? q_even_dev : nullptr,
                      do_q8 ? q_odd_dev : nullptr,
                      do_q8 ? bias12_dev : nullptr,
                      do_q8 ? q8_scales_dev : nullptr,
                      do_f16 ? out_mixed_f16_dev : nullptr);
}

bool gr_post_residual_rmsnorm_inject(float* R_dev,
                                     const float* block_out_dev,
                                     const float* prev_inject_dev,
                                     const float* next_gamma_dev,
                                     float* xn_out_dev,
                                     const uint16_t* next_block_inject_bf16_dev,
                                     float* next_inject_out_dev,
                                     uint32_t hidden,
                                     uint32_t hc,
                                     float eps,
                                     void* stream,
                                     std::string& err,
                                     uint32_t batch) {
    if (batch == 0u) return true;
    const bool do_inject = (next_block_inject_bf16_dev != nullptr && next_inject_out_dev != nullptr);
    auto cs = static_cast<cudaStream_t>(stream);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (do_inject && hidden == 2048u && hc == 4u && fuse_router_hc_enabled() && hc_cluster4_supported()) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim = {4u, 1u, 1u};
        int num_attrs = 1;
        if (::extensa::pdl_enabled()) {
            attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[1].val.programmaticStreamSerializationAllowed = 1;
            num_attrs = 2;
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(4u, batch);
        cfg.blockDim = dim3(256u);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cs;
        cfg.attrs = attrs;
        cfg.numAttrs = num_attrs;
        const cudaError_t e = cudaLaunchKernelEx(&cfg, gr_post_residual_rmsnorm_inject_cluster_kernel,
                                                 R_dev, block_out_dev, prev_inject_dev, next_gamma_dev,
                                                 xn_out_dev, next_block_inject_bf16_dev, next_inject_out_dev, eps);
        if (e != cudaSuccess) {
            err = std::string("gr_post_residual_rmsnorm_inject cluster launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
#endif
    if (!gr_post_residual_rmsnorm(R_dev, block_out_dev, prev_inject_dev, next_gamma_dev, xn_out_dev,
                                  hidden, hc, eps, stream, err, batch)) {
        return false;
    }
    if (do_inject) {
        hc_block_inject_bf16_batch_kernel<<<dim3(hc, batch), 128u, 0, cs>>>(
            next_block_inject_bf16_dev, xn_out_dev, next_inject_out_dev, hc * hidden);
        return check_launch("hc_block_inject_bf16_batch", err);
    }
    return true;
}

bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev, float* R_dev, uint32_t hidden, uint32_t hc,
                                void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    const uint32_t n = ((hidden & 3u) == 0u) ? (hidden >> 2) : hidden;
    replicate_embed_kernel<<<dim3((n + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_bf16_dev, R_dev, hidden, hc);
    return check_launch("replicate_embed", err);
}

bool gr_down_silu(float* lo_dev, uint32_t hc_lr, uint32_t hc, void* stream, std::string& err) {
    gr_down_silu_kernel<<<(hc_lr + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        lo_dev, hc_lr, 1.0f / static_cast<float>(hc));
    return check_launch("gr_down_silu", err);
}

bool gr_down_silu_to_bf16(const float* lo_dev, uint16_t* out_bf16_dev, uint32_t count, uint32_t hc,
                          void* stream, std::string& err) {
    if (count == 0u) return true;
    const uint32_t n4 = (count + 3u) >> 2;
    gr_down_silu_to_bf16_kernel<<<(n4 + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        lo_dev, out_bf16_dev, count, 1.0f / static_cast<float>(hc));
    return check_launch("gr_down_silu_to_bf16", err);
}

bool gr_pre_gated_mix(const float* xn_dev, const float* gate_dev, float* mixed_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    return pdl_launch("gr_pre_gated_mix", err, gr_pre_gated_mix_kernel,
                      dim3((hidden + 255u) / 256u, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      xn_dev, gate_dev, mixed_dev, hidden, hc);
}

bool gr_pre_gated_mix_bf16_gate(const float* xn_dev, const uint16_t* gate_bf16_dev, float* mixed_dev,
                                uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch,
                                uint16_t* mixed_bf16_dev) {
    if (batch == 0u) return true;
    const uint32_t h4 = (hidden + 3u) >> 2;
    gr_pre_gated_mix_bf16_gate_kernel<<<dim3((h4 + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_dev, gate_bf16_dev, mixed_dev, mixed_bf16_dev, hidden, hc);
    return check_launch("gr_pre_gated_mix_bf16_gate", err);
}

bool gr_pre_gated_mix_bf16_xn_gate(const uint16_t* xn_bf16_dev, const uint16_t* gate_bf16_dev, float* mixed_dev,
                                   uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch,
                                   uint16_t* mixed_bf16_dev) {
    if (batch == 0u) return true;
    const uint32_t h4 = (hidden + 3u) >> 2;
    gr_pre_gated_mix_bf16_xn_gate_kernel<<<dim3((h4 + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_bf16_dev, gate_bf16_dev, mixed_dev, mixed_bf16_dev, hidden, hc);
    return check_launch("gr_pre_gated_mix_bf16_xn_gate", err);
}

bool gr_pre_gated_mix_bf16_xn_gate_quant(const uint16_t* xn_bf16_dev,
                                         const uint16_t* gate_bf16_dev,
                                         float* mixed_f32_dev,
                                         uint16_t* mixed_bf16_dev,
                                         uint8_t* mixed_fp8_dev,
                                         float* mixed_scales_dev,
                                         uint32_t hidden,
                                         uint32_t hc,
                                         void* stream,
                                         std::string& err,
                                         uint32_t batch) {
    if (batch == 0u) return true;
    if (hidden != 2048u || hc != 4u) {
        err = "gr_pre_gated_mix_bf16_xn_gate_quant requires hidden==2048 and hc==4";
        return false;
    }
    if (mixed_fp8_dev != nullptr && mixed_scales_dev == nullptr) {
        err = "gr_pre_gated_mix_bf16_xn_gate_quant requires mixed_scales_dev when mixed_fp8_dev != nullptr";
        return false;
    }
    gr_pre_gated_mix_bf16_xn_gate_quant_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_bf16_dev, gate_bf16_dev, mixed_f32_dev, mixed_bf16_dev, mixed_fp8_dev, mixed_scales_dev);
    return check_launch("gr_pre_gated_mix_bf16_xn_gate_quant", err);
}

bool gr_rmsnorm_fp8_inject(float* R_dev,
                           const float* block_out_dev,
                           const float* prev_inject_dev,
                           const float* gamma_dev,
                           uint16_t* xn_bf16_out_dev,
                           uint8_t* x_fp8_out_dev,
                           float* x_scales_out_dev,
                           const uint16_t* block_inject_bf16_dev,
                           float* next_inject_out_dev,
                           uint32_t hidden,
                           uint32_t hc,
                           float eps,
                           void* stream,
                           std::string& err,
                           uint32_t batch,
                           bool streaming_r) {
    if (batch == 0u) return true;
    if (hidden != 2048u || hc != 4u) {
        err = "gr_rmsnorm_fp8_inject requires hidden==2048 and hc==4";
        return false;
    }
    const bool post_res = (block_out_dev != nullptr && prev_inject_dev != nullptr);
    const bool has_inj = (block_inject_bf16_dev != nullptr && next_inject_out_dev != nullptr);
    auto cs = static_cast<cudaStream_t>(stream);
    auto launch = [&](auto post_tag, auto inj_tag, auto stream_tag) {
        gr_rmsnorm_fp8_inject_kernel<decltype(post_tag)::value, decltype(inj_tag)::value,
                                     decltype(stream_tag)::value><<<batch, 512u, 0, cs>>>(
            R_dev,
            decltype(post_tag)::value ? block_out_dev : nullptr,
            decltype(post_tag)::value ? prev_inject_dev : nullptr,
            gamma_dev, xn_bf16_out_dev, x_fp8_out_dev, x_scales_out_dev,
            decltype(inj_tag)::value ? block_inject_bf16_dev : nullptr,
            decltype(inj_tag)::value ? next_inject_out_dev : nullptr,
            eps);
    };
    const uint32_t key = (post_res ? 4u : 0u) | (has_inj ? 2u : 0u) | (streaming_r ? 1u : 0u);
    switch (key) {
        case 0u: launch(std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 1u: launch(std::false_type{}, std::false_type{}, std::true_type{}); break;
        case 2u: launch(std::false_type{}, std::true_type{}, std::false_type{}); break;
        case 3u: launch(std::false_type{}, std::true_type{}, std::true_type{}); break;
        case 4u: launch(std::true_type{}, std::false_type{}, std::false_type{}); break;
        case 5u: launch(std::true_type{}, std::false_type{}, std::true_type{}); break;
        case 6u: launch(std::true_type{}, std::true_type{}, std::false_type{}); break;
        default: launch(std::true_type{}, std::true_type{}, std::true_type{}); break;
    }
    return check_launch("gr_rmsnorm_fp8_inject", err);
}

bool gr_post_residual(float* R_dev, const float* block_out_dev, const float* inject_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    const uint32_t total = ((hidden & 3u) == 0u) ? ((hidden >> 2) * hc) : (hidden * hc);
    gr_post_residual_kernel<<<dim3((total + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, block_out_dev, inject_dev, hidden, hc);
    return check_launch("gr_post_residual", err);
}

bool gr_post_residual_rmsnorm(float* R_dev, const float* block_out_dev, const float* inject_dev,
                              const float* next_gamma_dev, float* xn_out_dev,
                              uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch,
                              uint16_t* xn_bf16_out_dev) {
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(R_dev) | reinterpret_cast<uintptr_t>(block_out_dev) |
                                reinterpret_cast<uintptr_t>(next_gamma_dev) | reinterpret_cast<uintptr_t>(xn_out_dev);
    const bool vectorized = hidden == 2048u && !(addresses & 15u) && !(reinterpret_cast<uintptr_t>(xn_bf16_out_dev) & 7u);
    const bool large = vectorized && batch <= 8u && ops::large_blackwell_decode();
    const auto kernel = large ? gr_post_residual_rmsnorm_kernel<true> : gr_post_residual_rmsnorm_kernel<false>;
    return pdl_launch("gr_post_residual_rmsnorm", err, kernel,
                      dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      R_dev, block_out_dev, inject_dev, next_gamma_dev, xn_out_dev, xn_bf16_out_dev, hidden, hc, eps, vectorized);
}

bool ple_dequant_fp8(const uint8_t* raw_fp8_dev, float weight_scale, float* out_f32_dev,
                     uint32_t count, void* stream, std::string& err) {
    return pdl_launch("ple_dequant_fp8", err, ple_dequant_fp8_kernel,
                      dim3((count + 255u) / 256u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      raw_fp8_dev, weight_scale, out_f32_dev, count);
}

bool ple_gate_broadcast(const float* key_dev, const float* query_dev, const float* val_dev,
                        float* gated_dev, uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    return pdl_launch("ple_gate_broadcast", err, ple_gate_broadcast_kernel,
                      dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      key_dev, query_dev, val_dev, gated_dev, hidden, hc);
}

bool ple_norm_gate_conv_norm(const float* key_raw_dev, const float* R_dev, const float* val_dev,
                             const float* norm_key_dev, const float* norm_query_dev, const float* norm_conv_dev,
                             float* norm_out_dev, float* gate_scalars_dev,
                             uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    return pdl_launch("ple_norm_gate_conv_norm", err, ple_norm_gate_conv_norm_kernel,
                      dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      key_raw_dev, R_dev, val_dev, norm_key_dev, norm_query_dev, norm_conv_dev,
                      norm_out_dev, gate_scalars_dev, hidden, hc, eps);
}

// W5A PLE-2: one PDL-v2 launch fuses ple_norm_gate_conv_norm + the 9-tap dilated conv
// residual (updates R in place, history ring written back canonical) + the Layer-1
// attn_hc.hc_norm RMSNorm into xn (replaces 3 launches). Decode path; gamma_l1_dev is
// the Layer-1 attn_hc.hc_norm [hc, hidden]; hist_dev is [hc*hidden, 9].
bool ple_dilated_conv_residual_gated_window(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                                            const float* val_dev, const float* gate_scalars_dev, float* R_dev,
                                            uint32_t hidden, uint32_t hc, uint32_t batch,
                                            void* stream, std::string& err, bool write_hist,
                                            uint32_t branch_split, TreeSpecDesc tree) {
    if (batch == 0u) return true;
    const uint32_t hc_dim = hidden * hc;
    const bool has_branch = tree.has_branch() || (branch_split > 0u);
    if (has_branch) {
        return pdl_launch("ple_dilated_conv_residual_gated_window", err, ple_dilated_conv_residual_gated_window_kernel<true>,
                          dim3((hc_dim + 255u) / 256u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                          hist_dev, norm_dev, conv_w_dev, val_dev, gate_scalars_dev, R_dev, hidden, hc, batch, write_hist,
                          tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask, branch_split);
    }
    return pdl_launch("ple_dilated_conv_residual_gated_window", err, ple_dilated_conv_residual_gated_window_kernel<false>,
                      dim3((hc_dim + 255u) / 256u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      hist_dev, norm_dev, conv_w_dev, val_dev, gate_scalars_dev, R_dev, hidden, hc, batch, write_hist,
                      0u, 0u, 0u, 0u, 0u);
}

bool ple_dilated_conv_residual_gated_ragged(float* const* hist_ptrs_dev, const uint32_t* slot_tok_off_dev,
                                            const uint32_t* slot_tok_cnt_dev, uint32_t num_slots,
                                            const float* norm_dev, const float* conv_w_dev, const float* val_dev,
                                            const float* gate_scalars_dev, float* R_dev, uint32_t hidden,
                                            uint32_t hc, void* stream, std::string& err) {
    if (num_slots == 0u) return true;
    if (hist_ptrs_dev == nullptr || slot_tok_off_dev == nullptr || slot_tok_cnt_dev == nullptr) {
        err = "ple_dilated_conv_residual_gated_ragged: null slot table";
        return false;
    }
    const uint32_t hc_dim = hidden * hc;
    return pdl_launch("ple_dilated_conv_residual_gated_ragged", err, ple_dilated_conv_residual_gated_ragged_kernel,
                      dim3((hc_dim + 255u) / 256u, num_slots), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      hist_ptrs_dev, slot_tok_off_dev, slot_tok_cnt_dev, norm_dev, conv_w_dev, val_dev,
                      gate_scalars_dev, R_dev, hidden, hc);
}

bool ple_dilated_conv_residual(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                               const float* gated_dev, float* R_dev, uint32_t hc_dim,
                               void* stream, std::string& err) {
    ple_dilated_conv_residual_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim);
    return check_launch("ple_dilated_conv_residual", err);
}

bool ple_dilated_conv_residual_window(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                                      const float* gated_dev, float* R_dev, uint32_t hc_dim, uint32_t batch,
                                      void* stream, std::string& err,
                                      uint8_t* snap_base_dev, uint64_t snap_stride_bytes, uint64_t ple_small_off_bytes,
                                      bool write_hist, uint32_t branch_split, TreeSpecDesc tree) {
    if (batch == 0u) return true;
    const bool has_branch = tree.has_branch() || (branch_split > 0u);
    if (has_branch) {
        ple_dilated_conv_residual_window_kernel<true><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, branch_split,
            tree.save_slot0_mask, tree.save_slot1_mask, tree.load_slot0_mask, tree.load_slot1_mask);
    } else {
        ple_dilated_conv_residual_window_kernel<false><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, 0u, 0u, 0u, 0u, 0u);
    }
    return check_launch("ple_dilated_conv_residual_window", err);
}

bool ple_commit_hist_window(float* hist_dev, const float* verify_ple_norm_dev,
                            uint32_t accepted, uint32_t hc_dim, void* stream, std::string& err,
                            uint32_t branch_b_start, uint64_t path_packed) {
    if (accepted == 0u) return true;
    ple_commit_hist_window_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, verify_ple_norm_dev, accepted, hc_dim, branch_b_start, path_packed);
    return check_launch("ple_commit_hist_window", err);
}


bool add_gated_shared(float* routed_out_dev, const float* shared_out_dev, const float* shared_gate_scalar_dev,
                      uint32_t hidden, void* stream, std::string& err, const float* cpu_out_dev, bool has_gpu_hits) {
    add_gated_shared_kernel<<<(hidden + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalar_dev, cpu_out_dev, has_gpu_hits, hidden);
    return check_launch("add_gated_shared", err);
}

bool add_gated_shared_batch(float* routed_out_dev, const float* shared_out_dev,
                            const float* shared_gate_scalars_dev, const float* cpu_out_dev,
                            uint32_t has_gpu_mask, uint32_t has_cpu_mask,
                            uint32_t hidden, uint32_t batch, void* stream, std::string& err) {
    if (batch == 0) return true;
    const uint32_t n = ((hidden & 3u) == 0u) ? (hidden >> 2) : hidden;
    add_gated_shared_batch_kernel<<<dim3((n + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalars_dev, cpu_out_dev, has_gpu_mask, has_cpu_mask, hidden);
    return check_launch("add_gated_shared_batch", err);
}

bool add_gated_shared_batch_f16_cpu(float* routed_out_dev, const float* shared_out_dev,
                                    const float* shared_gate_scalars_dev, const uint16_t* cpu_out_f16_dev,
                                    uint32_t has_gpu_mask, uint32_t has_cpu_mask,
                                    uint32_t hidden, uint32_t batch, void* stream, std::string& err) {
    if (batch == 0) return true;
    add_gated_shared_batch_f16_cpu_kernel<<<dim3((hidden + 255u) / 256u, batch), 256u, 0,
                                            static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalars_dev, cpu_out_f16_dev, has_gpu_mask, has_cpu_mask, hidden);
    return check_launch("add_gated_shared_batch_f16_cpu", err);
}

bool quantize_f32_to_q8_16_interleaved(const float* x_dev,
                                       int8_t* q_even_dev,
                                       int8_t* q_odd_dev,
                                       int32_t* bias12_dev,
                                       float* scales_dev,
                                       uint32_t hidden,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err) {
    if (batch == 0u || hidden == 0u) return true;
    if ((hidden & 15u) != 0u) {
        err = "quantize_f32_to_q8_16_interleaved requires hidden % 16 == 0";
        return false;
    }
    const uint32_t ng = hidden >> 4;
    const dim3 grid((ng + 15u) / 16u, batch);
    quantize_f32_to_q8_16_interleaved_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, q_even_dev, q_odd_dev, bias12_dev, scales_dev, hidden);
    return check_launch("quantize_f32_to_q8_16_interleaved", err);
}

bool device_join_gpu_supported() {
    static std::vector<std::atomic<int>> cached(device_cache_slot_count());
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0) return false;
    const size_t index = static_cast<size_t>(dev);
    std::atomic<int>* slot = index < cached.size() ? &cached[index] : nullptr;
    int result = slot != nullptr ? slot->load(std::memory_order_acquire) : 0;
    if (result == 0) {
        int major = 0, can_map = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) == cudaSuccess) {
            result = (major >= 7 && can_map != 0) ? 1 : -1;
        } else {
            (void) cudaGetLastError();
            result = -1;
        }
        if (slot != nullptr) {
            int expected = 0;
            slot->compare_exchange_strong(expected, result, std::memory_order_release,
                                          std::memory_order_relaxed);
            result = (expected == 0) ? result : expected;
        }
    }
    return result > 0;
}

bool device_join_kick_stream(void* stream, std::string& err) {
    const cudaError_t st = cudaStreamQuery(static_cast<cudaStream_t>(stream));
    if (st == cudaSuccess || st == cudaErrorNotReady) return true;
    err = std::string("device_join_kick_stream: ") + cudaGetErrorString(st);
    return false;
}

bool moe_router_top8_q8_plan_publish(const float* router_logits_dev,
                                     const float* mixed_dev,
                                     const int32_t* layer_expert_to_slot_dev,
                                     const uint8_t* cache_base_dev,
                                     uint64_t slot_bytes,
                                     uint32_t hidden,
                                     uint32_t batch,
                                     const uint8_t** out_unique_slots_dev,
                                     uint32_t* out_unique_off_dev,
                                     uint32_t* out_unique_cnt_dev,
                                     uint32_t* out_pair_tok_dev,
                                     float* out_pair_w_dev,
                                     uint32_t* out_num_unique_hits_dev,
                                     int32_t* mapped_router_ids_dev,
                                     float* mapped_router_weights_dev,
                                     int8_t* mapped_q8_even_dev,
                                     int8_t* mapped_q8_odd_dev,
                                     int32_t* mapped_q8_bias12_dev,
                                     float* mapped_q8_scales_dev,
                                     uint32_t* mapped_gpu_router_seq_dev,
                                     uint32_t* mapped_gpu_q8_done_dev,
                                     uint32_t publish_seq,
                                     void* stream,
                                     std::string& err) {
    if (batch == 0u) return true;
    if (batch > 8u || hidden != 2048u) {
        err = "moe_router_top8_q8_plan_publish requires 1 <= batch <= 8 and hidden == 2048";
        return false;
    }
    return pdl_launch("moe_router_top8_q8_plan_publish", err,
                      moe_router_top8_q8_plan_publish_kernel,
                      dim3(1u + batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      router_logits_dev, mixed_dev, layer_expert_to_slot_dev, cache_base_dev, slot_bytes,
                      batch, out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                      out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev,
                      mapped_router_ids_dev, mapped_router_weights_dev,
                      mapped_q8_even_dev, mapped_q8_odd_dev, mapped_q8_bias12_dev, mapped_q8_scales_dev,
                      mapped_gpu_router_seq_dev, mapped_gpu_q8_done_dev, publish_seq);
}

bool moe_combine_mapped_post_residual_rmsnorm(float* R_dev,
                                              const float* routed_out_dev,
                                              const float* shared_out_dev,
                                              const float* shared_gate_scalars_dev,
                                              const uint16_t* mapped_cpu_out_f16_dev,
                                              uint32_t has_gpu_mask,
                                              uint32_t has_cpu_mask,
                                              const float* inject_dev,
                                              const float* next_gamma_dev,
                                              float* xn_out_dev,
                                              uint32_t hidden,
                                              uint32_t hc,
                                              float eps,
                                              uint32_t batch,
                                              void* stream,
                                              std::string& err,
                                              const uint16_t* next_block_inject_bf16_dev,
                                              float* next_inject_out_dev) {
    if (batch == 0u) return true;
    if (hidden != 2048u || hc != 4u) {
        err = "moe_combine_mapped_post_residual_rmsnorm requires hidden == 2048 and hc == 4";
        return false;
    }
    const bool do_inject = (next_gamma_dev != nullptr && xn_out_dev != nullptr &&
                            next_block_inject_bf16_dev != nullptr && next_inject_out_dev != nullptr);
    if (do_inject) {
        return pdl_launch("moe_combine_mapped_post_residual_rmsnorm_inject", err,
                          moe_combine_mapped_post_residual_rmsnorm_kernel<true>,
                          dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                          R_dev, routed_out_dev, shared_out_dev, shared_gate_scalars_dev,
                          mapped_cpu_out_f16_dev, has_gpu_mask, has_cpu_mask, inject_dev,
                          next_gamma_dev, xn_out_dev, next_block_inject_bf16_dev, next_inject_out_dev, eps);
    }
    return pdl_launch("moe_combine_mapped_post_residual_rmsnorm", err,
                      moe_combine_mapped_post_residual_rmsnorm_kernel<false>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      R_dev, routed_out_dev, shared_out_dev, shared_gate_scalars_dev,
                      mapped_cpu_out_f16_dev, has_gpu_mask, has_cpu_mask, inject_dev,
                      next_gamma_dev, xn_out_dev, nullptr, nullptr, eps);
}

bool add_gated_shared_batch_f16_cpu_mapped(float* routed_out_dev,
                                           const float* shared_out_dev,
                                           const float* shared_gate_scalars_dev,
                                           const uint16_t* mapped_cpu_out_f16_dev,
                                           uint32_t has_gpu_mask,
                                           uint32_t has_cpu_mask,
                                           uint32_t hidden,
                                           uint32_t batch,
                                           void* stream,
                                           std::string& err) {
    if (batch == 0u) return true;
    const uint32_t n = ((hidden & 3u) == 0u) ? (hidden >> 2) : hidden;
    add_gated_shared_batch_f16_cpu_mapped_kernel<<<dim3((n + 255u) / 256u, batch), 256u, 0,
                                                   static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalars_dev, mapped_cpu_out_f16_dev,
        has_gpu_mask, has_cpu_mask, hidden);
    return check_launch("add_gated_shared_batch_f16_cpu_mapped", err);
}


bool moe_combine_post_residual_rmsnorm(float* R_dev,
                                       const float* routed_out_dev,
                                       const float* shared_out_dev,
                                       const float* shared_gate_scalars_dev,
                                       const void* cpu_out_dev,
                                       uint32_t has_gpu_mask,
                                       uint32_t has_cpu_mask,
                                       const float* inject_dev,
                                       const float* next_gamma_dev,
                                       float* xn_out_dev,
                                       uint32_t hidden,
                                       uint32_t hc,
                                       float eps,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err,
                                       bool cpu_out_f16) {
    if (batch == 0u) return true;
    if (cpu_out_f16) {
        return ::extensa::pdl_launch("moe_combine_post_residual_rmsnorm_f16", err,
                                     moe_combine_post_residual_rmsnorm_kernel<true>,
                                     dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                     R_dev, routed_out_dev, shared_out_dev, shared_gate_scalars_dev, cpu_out_dev,
                                     has_gpu_mask, has_cpu_mask, inject_dev, next_gamma_dev, xn_out_dev,
                                     hidden, hc, eps);
    }
    return ::extensa::pdl_launch("moe_combine_post_residual_rmsnorm", err,
                                 moe_combine_post_residual_rmsnorm_kernel<false>,
                                 dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 R_dev, routed_out_dev, shared_out_dev, shared_gate_scalars_dev, cpu_out_dev,
                                 has_gpu_mask, has_cpu_mask, inject_dev, next_gamma_dev, xn_out_dev,
                                 hidden, hc, eps);
}


}  // namespace extensa::models::qwen4_moe::kernels
