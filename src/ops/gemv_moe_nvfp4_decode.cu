// Module: NVFP4 MoE decode kernels (single-token, stream8, router top-8), fallbacks, and dense gemv_nvfp4*.
// Siblings: gemv_moe_nvfp4_prefill.cu (prefill + grouped dispatch); shared header: gemv_moe_nvfp4_internal.cuh.
// Entry points: nvfp4_experts_topk, moe_router_top8_fast, {set_moe_stream8_override,moe_stream8_enabled},
//   gemv_nvfp4{,_batch,_gate_up_swiglu_batch}, moe_internal::launch_grouped_{stream8,f16_tc,tc_fallback,scalar_fallback}.
// Targets: sm_120a stream8 decode (batch 1..8), sm_75-sm_89 F16-TC fallback, and non-64-aligned scalar fallback.

#include "gemv_moe_nvfp4_internal.cuh"

#include <atomic>

namespace extensa::ops {
using namespace detail;
using namespace moe_internal;

namespace {

// Grid: (ceil(inter_size / 8), topk), Block: (32, 8) = 256 threads (8 rows per block).
// Caches x[hidden_size] in shared memory ONCE per block, loads 16B (2 groups = 32 FP4 weights) via uint4!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void nvfp4_gate_up_swiglu_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                            const float* __restrict__ x,
                                            float* __restrict__ inter,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t gate_data_off,
                                            uint64_t gate_scale_off,
                                            uint64_t up_data_off,
                                            uint64_t up_scale_off,
                                            uint64_t meta_off,
                                            float gate_softcap = 0.0f,
                                            float up_softcap = 0.0f) {
    extern __shared__ float s_x[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const float4* x_g4 = reinterpret_cast<const float4*>(x);
    float4* x_s4 = reinterpret_cast<float4*>(s_x);
    const uint32_t n_f4 = hidden_size >> 2;
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        x_s4[i] = x_g4[i];
    }
    __syncthreads();

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= inter_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * sc_stride;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * sc_stride;
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const uint32_t g_base = Sc6 ? (meta->sc6_bases & 0xFFu) : 0u;
    const uint32_t u_base = Sc6 ? ((meta->sc6_bases >> 8) & 0xFFu) : 0u;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((num_groups & 1u) == 0 && (num_groups >= 64u)) {
        // Coalesced 16-byte (uint4 = 2 groups = 32 weights) vector loads!
        const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
        const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
        const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
        const uint32_t num_pairs = num_groups >> 1;
        for (uint32_t p = lane; p < num_pairs; p += 32u) {
            const uint4 gv = g_v4[p];
            const uint4 uv = u_v4[p];
            const uint16_t gs = Sc6 ? sc6_load_pair(g_scale, p, g_base) : g_s2[p];
            const uint16_t us = Sc6 ? sc6_load_pair(u_scale, p, u_base) : u_s2[p];
            const float4* xp0 = x_s4 + p * 8u;
            const float4* xp1 = xp0 + 4u;
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.x, gv.y), static_cast<uint8_t>(gs & 0xFFu), xp0);
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.z, gv.w), static_cast<uint8_t>(gs >> 8), xp1);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.x, uv.y), static_cast<uint8_t>(us & 0xFFu), xp0);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.z, uv.w), static_cast<uint8_t>(us >> 8), xp1);
        }
    } else {
        const uint2* g_v2 = reinterpret_cast<const uint2*>(g_data);
        const uint2* u_v2 = reinterpret_cast<const uint2*>(u_data);
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const float4* xg = x_s4 + g * 4u;
            const uint8_t gs = Sc6 ? sc6_load_1(g_scale, g, g_base) : g_scale[g];
            const uint8_t us = Sc6 ? sc6_load_1(u_scale, g, u_base) : u_scale[g];
            g_acc += nvfp4_group16_dot_hw(g_v2[g], gs, xg);
            u_acc += nvfp4_group16_dot_hw(u_v2[g], us, xg);
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
        const float gv = g_acc * meta->gate_weight_scale2;
        const float uv = u_acc * meta->up_weight_scale2;
        if constexpr (HasSoftcap) {
            inter[static_cast<size_t>(k_idx) * inter_size + row] = gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
        } else {
            const float silu_g = gv / (1.0f + expf(-gv));
            inter[static_cast<size_t>(k_idx) * inter_size + row] = silu_g * uv;
        }
    }
}

// Grid: (ceil(hidden_size / 8), 1), Block: (32, 8) = 256 threads (8 output rows per block).
// Caches ALL topk * inter_size floats in shared memory ONCE per block (16 KB for topk=8, inter=512)!
template <bool Sc6 = false>
__global__ void nvfp4_down_reduce_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ inter,
                                         float* __restrict__ out,
                                         uint32_t topk,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off) {
    extern __shared__ float s_inter[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t total_f4 = (topk * inter_size) >> 2;
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);
    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    for (uint32_t i = tid; i < total_f4; i += 256u) {
        sh_f4[i] = in_f4[i];
    }
    __shared__ const uint8_t* s_ptrs[16];
    __shared__ float s_wscale[16];
    __shared__ uint32_t s_dbase[16];
    if (tid < topk) {
        const uint8_t* sp = slot_ptrs[tid];
        s_ptrs[tid] = sp;
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sp + meta_off);
        s_wscale[tid] = meta->down_weight_scale2 * weights[tid];
        s_dbase[tid] = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= hidden_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = inter_size >> 4;  // 512 / 16 = 32 -> 1 group per lane!
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;

    float total = 0.0f;
    for (uint32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const uint8_t* slot = s_ptrs[k_idx];
        const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
        const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * sc_stride;
        const float4* h4 = sh_f4 + (static_cast<size_t>(k_idx) * inter_size >> 2);
        const uint32_t d_base = Sc6 ? s_dbase[k_idx] : 0u;

        float acc = 0.0f;
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const uint8_t ds = Sc6 ? sc6_load_1(d_scale, g, d_base) : d_scale[g];
            acc += nvfp4_group16_dot_hw(d_v2[g], ds, h4 + g * 4u);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, s_wscale[k_idx], total);
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// =============================================================================
// qwengine 2.0 Blackwell sm_120a 8-CTA/SM Streaming NVFP4 MoE Decode +
// Bank-Conflict-Free part[4][32] & 4-Way Warp-Parallel ybuf Combine +
// Native cvt.rn.bf16x2.e4m3x2 / cvt.rn.f16x2.e2m1x2 + Top-8-Before-Softmax Router
// =============================================================================

template <bool StreamHints>
__device__ __forceinline__ uint4 stream8_ld_w_v4(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(CUDART_VERSION) && CUDART_VERSION >= 13040
    if constexpr (StreamHints) {
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
        return v;
    }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) pol;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint16_t stream8_ld_scale2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(p);
#endif
}

__device__ __forceinline__ const uint8_t* stream8_ld_coherent_ptr(const uint8_t* const* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return reinterpret_cast<const uint8_t*>(v);
#else
    return *p;
#endif
}

// Cooperative 4-lane PAIRED SC6 scale unpack for stream8 (packs both tensors' 16-bit loads into one 32-bit word:
// 2 __shfl_sync TOTAL instead of 4, AND allows all 4 global loads to issue back-to-back before any shuffle stall!).
__device__ __forceinline__ void sc6_stream8_unpack_dual_pairs(uint16_t raw_a,
                                                              uint16_t raw_b,
                                                              uint32_t g,
                                                              uint32_t t,
                                                              uint32_t base_a,
                                                              uint32_t base_b,
                                                              uint16_t& out_a,
                                                              uint16_t& out_b) {
    const uint32_t packed = static_cast<uint32_t>(raw_a) | (static_cast<uint32_t>(raw_b) << 16);
    const uint32_t base_lane = g << 2;
    const uint32_t p0 = __shfl_sync(0xffffffffu, packed, base_lane | (t >> 1));
    const uint32_t p1 = __shfl_sync(0xffffffffu, packed, base_lane | ((t >> 1) + 1u));
    const uint32_t sh = ((t & 1u) ? 12u : 0u) + ((t >> 1) ? 8u : 0u);
    const uint32_t va = ((p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16)) >> sh;
    const uint32_t vb = ((p0 >> 16) | (p1 & 0xFFFF0000u)) >> sh;
    out_a = static_cast<uint16_t>(((va & 0x3Fu) + base_a) | ((((va >> 6) & 0x3Fu) + base_a) << 8));
    out_b = static_cast<uint16_t>(((vb & 0x3Fu) + base_b) | ((((vb >> 6) & 0x3Fu) + base_b) << 8));
}

// Native Blackwell sm_120a E4M3x2 -> BF16x2 conversion (qwengine 2.0 commit 8f50fa4).
[[maybe_unused]] __device__ __forceinline__ uint32_t stream8_e4m3x2_to_bf16x2_u32(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
#else
    const __half2 h2 = __half2(fp8x2_e4m3_to_halfraw2(pair));
    const float2 f2 = __half22float2(h2);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
#endif
}

// Decode 1x32-bit NVFP4 word (8 E2M1 weights -> 4 packed FP16x2 registers).
// On Blackwell (>= sm_100), uses a single mov.b32 unpack + 4 hardware cvt.rn.f16x2.e2m1x2 instructions.
__device__ __forceinline__ void stream8_f16x2_from_e2m1x4(uint32_t w, uint32_t (&o)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
        : "r"(w));
#else
    const __half2_raw h0 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w & 0xFFu));
    const __half2_raw h1 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 8) & 0xFFu));
    const __half2_raw h2 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 16) & 0xFFu));
    const __half2_raw h3 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w >> 24));
    o[0] = *reinterpret_cast<const uint32_t*>(&h0);
    o[1] = *reinterpret_cast<const uint32_t*>(&h1);
    o[2] = *reinterpret_cast<const uint32_t*>(&h2);
    o[3] = *reinterpret_cast<const uint32_t*>(&h3);
#endif
}

// Stream one 32-bit NVFP4 word (8 weights = 2 MMAs) at a time for a 128-K chunk (32 weights/lane).
// Keeps only 8 decoded FP16x2 registers live (down from 32), enabling 8 CTAs/SM on sm_120a!
template <bool PdlV2>
__device__ __forceinline__ void stream8_mma_chunk128(
    float (&d)[4],
    const uint4& q0, uint16_t s0_pair,
    const uint4& q1, uint16_t s1_pair,
    const uint16_t* x_ptr) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        stream8_f16x2_from_e2m1x4(w0[w], a);
        stream8_f16x2_from_e2m1x4(w1[w], b);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
        const __half2 sc1 = (w < 2) ? __low2half2(s1_h2) : __high2half2(s1_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_ptr != nullptr) {
            xv = PdlV2 ? ld_coherent_u4(x_ptr + w * 8u) : *reinterpret_cast<const uint4*>(x_ptr + w * 8u);
        }
        mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], xv.x, xv.y);
        mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], xv.z, xv.w);
    }
}

// 8-row variant of stream8_mma_chunk128: MMA rows 8..15 are constant zero (no second-row load or
// unpack). Row g sees exactly the MMA sequence of the 16-row helper, so its result is bit-identical.
template <bool PdlV2>
__device__ __forceinline__ void stream8_mma_chunk128_r8(float (&d)[4], const uint4& q0, uint16_t s0_pair,
                                                        const uint16_t* x_ptr) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4];
        stream8_f16x2_from_e2m1x4(w0[w], a);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
        }
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_ptr != nullptr) {
            xv = PdlV2 ? ld_coherent_u4(x_ptr + w * 8u) : *reinterpret_cast<const uint4*>(x_ptr + w * 8u);
        }
        mma_m16n8k16_f16(d, a[0], 0u, a[1], 0u, xv.x, xv.y);
        mma_m16n8k16_f16(d, a[2], 0u, a[3], 0u, xv.z, xv.w);
    }
}

// 8-CTA/SM Streaming NVFP4 Grouped Gate+Up+SwiGLU Decode Kernel (batch <= 8, hidden_size % 128 == 0):
// - Grid: (ceil(inter_size / 8), num_unique), Block: 128 (4 warps splitting K across 128-col chunks).
// - MMA rows 0..7 = Gate[tile*8..+7], MMA rows 8..15 = Up[tile*8..+7]: zero cross-warp up exchange!
// - Single 64-bit `slot` + 32-bit offsets keeps BOTH PdlV2=1 and Sc6=1 at <= 64 regs & 0 stack spills (8 CTAs/SM)!
// - Bank-conflict-free s_red[4][4][32] warp reduction + L2::evict_first + Blackwell PDL v2 + SC6 6-bit scales!
template <bool HasSoftcap, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 8)
nvfp4_grouped_gate_up_stream8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     const uint32_t* __restrict__ pair_tok,
                                     const uint16_t* __restrict__ x_f16,
                                     uint16_t* __restrict__ inter_f16,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint64_t gate_data_off,
                                     uint64_t gate_scale_off,
                                     uint64_t up_data_off,
                                     uint64_t up_scale_off,
                                     uint64_t meta_off,
                                     const uint32_t* __restrict__ num_unique_dev = nullptr,
                                     float gate_softcap = 0.0f,
                                     float up_softcap = 0.0f) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev) {
        if (u_idx >= (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev)) {
            if constexpr (PdlV2) ::extensa::pdl_trigger();
            return;
        }
    }
    const uint32_t off = PdlV2 ? ld_coherent_u32(unique_off + u_idx) : unique_off[u_idx];
    const uint32_t cnt = PdlV2 ? ld_coherent_u32(unique_cnt + u_idx) : unique_cnt[u_idx];
    if (cnt == 0u) {
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row = blockIdx.x * 8u + g;
    const bool row_ok = (row < inter_size);
    const uint32_t row_s = row_ok ? row : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_off = row_s * (hidden_size >> 1);
    const uint32_t row_scale_off = row_s * row_scale_bytes;
    const uint32_t n_kchunks = hidden_size >> 7;  // K / 128

    const uint8_t* slot = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u_idx) : unique_slots[u_idx];

    __shared__ uint32_t s_tok[8];
    __shared__ float s_red[4][4][32];
    __shared__ float s_sc2[2];
    __shared__ uint32_t s_sc6_bases;
    if (tid == 0u) {
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
        s_sc2[0] = meta->gate_weight_scale2;
        s_sc2[1] = meta->up_weight_scale2;
        if constexpr (Sc6) s_sc6_bases = meta->sc6_bases;
    }

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = PdlV2 ? ld_coherent_u32(pair_tok + off + t0 + tid) : pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        const uint32_t bases = Sc6 ? s_sc6_bases : 0u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
            const uint32_t c = (kc << 2) + t;  // 32-element block index
            const uint32_t w_off = row_data_off + (c << 4);
            const uint32_t sc_off = row_scale_off + (Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1));
            const uint4 qg = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(gate_data_off) + w_off), pol);
            const uint4 qu = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(up_data_off) + w_off), pol);
            uint16_t sg = stream8_ld_scale2(slot + (static_cast<uint32_t>(gate_scale_off) + sc_off));
            uint16_t su = stream8_ld_scale2(slot + (static_cast<uint32_t>(up_scale_off) + sc_off));
            if constexpr (Sc6) {
                sc6_stream8_unpack_dual_pairs(sg, su, g, t, bases & 0xFFu, (bases >> 8) & 0xFFu, sg, su);
            }
            const uint16_t* xp = x_g ? (x_g + (c << 5)) : nullptr;
            stream8_mma_chunk128<PdlV2>(d, qg, sg, qu, su, xp);
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_red[warp][v][lane] = d[v];
        }
        __syncthreads();

        if (warp == 0u && row_ok) {
            const float g_sc2 = s_sc2[0];
            const float u_sc2 = s_sc2[1];
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    s[v] += s_red[ww][v][lane];
                }
            }
            const uint32_t col0 = 2u * t;
            const uint32_t col1 = col0 + 1u;
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (col0 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + row] =
                    sw_f16(s[0] * g_sc2, s[2] * u_sc2);
            }
            if (col1 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + row] =
                    sw_f16(s[1] * g_sc2, s[3] * u_sc2);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// Bank-Conflict-Free part[2][kDownWarps][4][32] + Wave-Aligned DownPar={1,2,4} NVFP4 Down Decode Kernel:
// - Grid: (ceil(hidden_size / 16)), Block: 4 * DownPar * 32 (4 K-groups x DownPar experts in flight).
// - DownPar=4 (default): 512 thr @ 2 CTAs/SM (4 K-groups x 4 experts in flight).
//   DownPar=1/2 wave-align modes were rejected on A/B/B/A testing.
// - ZERO global atomicAdd contention, ZERO cudaMemsetAsync when ZeroOut == true, L2::evict_first, PDL v2, SC6!
template <bool ZeroOut, uint32_t DownPar = 4u, bool StreamHints = true, bool PdlV2 = true, bool Sc6 = false>
__global__ void __launch_bounds__(4u * DownPar * 32u, (DownPar == 1u) ? 8 : ((DownPar == 2u) ? 4 : 2))
nvfp4_grouped_down_stream8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                  const uint32_t* __restrict__ unique_off,
                                  const uint32_t* __restrict__ unique_cnt,
                                  uint32_t max_unique,
                                  const uint32_t* __restrict__ pair_tok,
                                  const float* __restrict__ pair_w,
                                  const uint16_t* __restrict__ inter_f16,
                                  float* __restrict__ out,
                                  uint32_t batch,
                                  uint32_t hidden_size,
                                  uint32_t inter_size,
                                  uint64_t down_data_off,
                                  uint64_t down_scale_off,
                                  uint64_t meta_off,
                                  const uint32_t* __restrict__ num_unique_dev = nullptr) {
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * DownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kYbufStride = kTile + 2u;  // 18 floats -> 0 bank conflicts on epilogue reads
    constexpr uint32_t kMaxCachedU = 64u;

    __shared__ float s_part[2][kDownWarps][4][32];
    __shared__ float s_ybuf[DownPar][kMaxM][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Zero-init s_ybuf BEFORE pdl_wait() so SMEM init overlaps with gate_up_stream8 epilogue!
    constexpr uint32_t kYbufElems = DownPar * kMaxM * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < kYbufElems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;

    // Preload all unique expert headers into SMEM once (up to 64 unique experts for batch <= 8, topk = 8).
    if (tid < U && tid < kMaxCachedU) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    }
    __syncthreads();

    const uint32_t p = (DownPar == 1u) ? 0u : (warp / kDownGroups);
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < hidden_size) ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = (r1 < hidden_size) ? r1 : (hidden_size - 1u);
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t r0_data_off = r0_s * (inter_size >> 1);
    const uint32_t r1_data_off = r1_s * (inter_size >> 1);
    const uint32_t r0_scale_off = r0_s * row_scale_bytes;
    const uint32_t r1_scale_off = r1_s * row_scale_bytes;

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += DownPar) {
        const uint32_t st = stage;
        const uint32_t u = base + p;
        const uint32_t cnt = (u < U) ? ((u < kMaxCachedU) ? s_cnt[u] : (PdlV2 ? ld_coherent_u32(unique_cnt + u) : unique_cnt[u])) : 0u;
        const uint32_t off = (cnt > 0u) ? ((u < kMaxCachedU) ? s_off[u] : (PdlV2 ? ld_coherent_u32(unique_off + u) : unique_off[u])) : 0u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cnt > 0u) {
            const uint8_t* slot = (u < kMaxCachedU) ? s_slot[u] : (PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]);
            const uint8_t* dw_base = slot + down_data_off;
            const uint8_t* ds_base = slot + down_scale_off;
            const uint32_t d_base = Sc6 ? ((u < kMaxCachedU)
                                               ? static_cast<uint32_t>(s_dbase[u])
                                               : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases >> 16) & 0xFFu))
                                        : 0u;
            const uint16_t* x_g = (g < cnt) ? (inter_f16 + static_cast<size_t>(off + g) * inter_size) : nullptr;
            const uint32_t n_kchunks = inter_size >> 7;
#pragma unroll 1
            for (uint32_t kc = j_warp; kc < n_kchunks; kc += kDownGroups) {
                const uint32_t c = (kc << 2) + t;
                const uint32_t c16 = c << 4;
                const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                const uint4 q0 = stream8_ld_w_v4<StreamHints>(dw_base + (r0_data_off + c16), pol);
                const uint4 q1 = stream8_ld_w_v4<StreamHints>(dw_base + (r1_data_off + c16), pol);
                uint16_t sc0 = stream8_ld_scale2(ds_base + (r0_scale_off + sc_step));
                uint16_t sc1 = stream8_ld_scale2(ds_base + (r1_scale_off + sc_step));
                if constexpr (Sc6) {
                    sc6_stream8_unpack_dual_pairs(sc0, sc1, g, t, d_base, d_base, sc0, sc1);
                }
                const uint16_t* xp = x_g ? (x_g + (c << 5)) : nullptr;
                stream8_mma_chunk128<PdlV2>(d, q0, sc0, q1, sc1, xp);
            }
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_part[st][warp][v][lane] = d[v];
        }
        __syncthreads();

        if (cnt > 0u) {
            const uint32_t col = 2u * t + (j_warp & 1u);
            if (col < cnt && col < kMaxM) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                    sum += s_part[st][p * kDownGroups + grp][j_warp][lane];
                }
                const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + off + col) : pair_tok[off + col];
                const float sc2 = (u < kMaxCachedU)
                    ? s_sc2[u]
                    : reinterpret_cast<const ExpertMetaSc6Pod*>((PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]) + meta_off)->down_weight_scale2;
                const float w_eff = (PdlV2 ? ld_coherent_f32(pair_w + off + col) : pair_w[off + col]) * sc2;
                const uint32_t ch = g + ((j_warp >> 1) << 3);
                if (tok < batch) {
                    s_ybuf[p][tok][ch] = fmaf(sum, w_eff, s_ybuf[p][tok][ch]);
                }
            }
        }
        stage ^= 1u;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
    __syncthreads();

    for (uint32_t idx = tid; idx < kTile * batch; idx += kThreads) {
        const uint32_t r = idx & (kTile - 1u);
        const uint32_t n = idx >> 4;
        const uint32_t row = tile * kTile + r;
        if (row < hidden_size) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t pp = 0u; pp < DownPar; ++pp) {
                acc += s_ybuf[pp][n][r];
            }
            const size_t dst_idx = static_cast<size_t>(n) * hidden_size + row;
            if constexpr (ZeroOut) {
                out[dst_idx] = acc;
            } else {
                out[dst_idx] += acc;
            }
        }
    }
}

// Large-Blackwell 8-row NVFP4 Down Decode Kernel (170-SM RTX 5090: 256 CTAs instead of 128):
// - Grid: (ceil(hidden_size / 8)), Block: 512 (4 K-groups x DownPar=4 expert slots), 2 CTAs/SM.
// - Each warp streams TWO experts per iteration (slot p handles u = base + p and u = base + p + 4),
//   so every CTA keeps the 16-row kernel's bytes in flight while halving the serial expert loop.
// - Slot p still accumulates experts p, p+4, p+8, ... in the same order with the same fmaf chain,
//   and each row's MMA sequence is unchanged: output is bit-identical to the 16-row kernel.
// - ZERO global atomics, ZERO memset, CUDA-graph safe via num_unique_dev.
template <bool ZeroOut, bool StreamHints = false, bool PdlV2 = true, bool Sc6 = false>
__global__ void __launch_bounds__(512, 2)
nvfp4_grouped_down_stream8_r8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     uint32_t max_unique,
                                     const uint32_t* __restrict__ pair_tok,
                                     const float* __restrict__ pair_w,
                                     const uint16_t* __restrict__ inter_f16,
                                     float* __restrict__ out,
                                     uint32_t batch,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint64_t down_data_off,
                                     uint64_t down_scale_off,
                                     uint64_t meta_off,
                                     const uint32_t* __restrict__ num_unique_dev = nullptr) {
    constexpr uint32_t DownPar = 4u;
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * DownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 8u;
    constexpr uint32_t kYbufStride = kTile + 2u;
    constexpr uint32_t kMaxCachedU = 64u;
    constexpr uint32_t kExpPerWarp = 2u;
    constexpr uint32_t kUStep = DownPar * kExpPerWarp;

    __shared__ float s_part[2][kDownWarps][kExpPerWarp][2][32];
    __shared__ float s_ybuf[DownPar][kMaxM][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    constexpr uint32_t kYbufElems = DownPar * kMaxM * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < kYbufElems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;

    if (tid < U && tid < kMaxCachedU) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    }
    __syncthreads();

    const uint32_t p = warp / kDownGroups;
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r0_s = (r0 < hidden_size) ? r0 : (hidden_size - 1u);
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t r0_data_off = r0_s * (inter_size >> 1);
    const uint32_t r0_scale_off = r0_s * row_scale_bytes;
    const uint32_t n_kchunks = inter_size >> 7;

    const auto ld_cnt = [&](uint32_t u) -> uint32_t {
        return (u < U) ? ((u < kMaxCachedU) ? s_cnt[u] : (PdlV2 ? ld_coherent_u32(unique_cnt + u) : unique_cnt[u])) : 0u;
    };
    const auto ld_off = [&](uint32_t u) -> uint32_t {
        return (u < kMaxCachedU) ? s_off[u] : (PdlV2 ? ld_coherent_u32(unique_off + u) : unique_off[u]);
    };
    const auto ld_slot = [&](uint32_t u) -> const uint8_t* {
        return (u < kMaxCachedU) ? s_slot[u] : (PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]);
    };

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += kUStep) {
        const uint32_t st = stage;
        const uint32_t ua = base + p;
        const uint32_t ub = ua + DownPar;
        const uint32_t cnt_a = ld_cnt(ua);
        const uint32_t cnt_b = ld_cnt(ub);
        const uint32_t off_a = (cnt_a > 0u) ? ld_off(ua) : 0u;
        const uint32_t off_b = (cnt_b > 0u) ? ld_off(ub) : 0u;
        float da[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cnt_a > 0u || cnt_b > 0u) {
            // Warp-uniform: cnt_a/cnt_b depend only on (base, p).
            const uint8_t* slot_a = (cnt_a > 0u) ? ld_slot(ua) : nullptr;
            const uint8_t* slot_b = (cnt_b > 0u) ? ld_slot(ub) : nullptr;
            uint32_t dbase_a = 0u, dbase_b = 0u;
            if constexpr (Sc6) {
                if (cnt_a > 0u) {
                    dbase_a = (ua < kMaxCachedU) ? static_cast<uint32_t>(s_dbase[ua])
                                                 : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot_a + meta_off)->sc6_bases >> 16) & 0xFFu);
                }
                if (cnt_b > 0u) {
                    dbase_b = (ub < kMaxCachedU) ? static_cast<uint32_t>(s_dbase[ub])
                                                 : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot_b + meta_off)->sc6_bases >> 16) & 0xFFu);
                }
            }
            const uint16_t* x_a = (g < cnt_a) ? (inter_f16 + static_cast<size_t>(off_a + g) * inter_size) : nullptr;
            const uint16_t* x_b = (g < cnt_b) ? (inter_f16 + static_cast<size_t>(off_b + g) * inter_size) : nullptr;
#pragma unroll 1
            for (uint32_t kc = j_warp; kc < n_kchunks; kc += kDownGroups) {
                const uint32_t c = (kc << 2) + t;
                const uint32_t c16 = c << 4;
                const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                // Issue both experts' weight + scale loads before any MMA.
                uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sa = 0u, sb = 0u;
                if (cnt_a > 0u) {
                    qa = stream8_ld_w_v4<StreamHints>(slot_a + down_data_off + (r0_data_off + c16), pol);
                    sa = stream8_ld_scale2(slot_a + down_scale_off + (r0_scale_off + sc_step));
                }
                if (cnt_b > 0u) {
                    qb = stream8_ld_w_v4<StreamHints>(slot_b + down_data_off + (r0_data_off + c16), pol);
                    sb = stream8_ld_scale2(slot_b + down_scale_off + (r0_scale_off + sc_step));
                }
                if constexpr (Sc6) {
                    sc6_stream8_unpack_dual_pairs(sa, sb, g, t, dbase_a, dbase_b, sa, sb);
                }
                if (cnt_a > 0u) stream8_mma_chunk128_r8<PdlV2>(da, qa, sa, x_a ? (x_a + (c << 5)) : nullptr);
                if (cnt_b > 0u) stream8_mma_chunk128_r8<PdlV2>(db, qb, sb, x_b ? (x_b + (c << 5)) : nullptr);
            }
        }

        s_part[st][warp][0][0][lane] = da[0];
        s_part[st][warp][0][1][lane] = da[1];
        s_part[st][warp][1][0][lane] = db[0];
        s_part[st][warp][1][1][lane] = db[1];
        __syncthreads();

        // j_warp 0/1 own output column parity v; expert a is applied before expert b so slot p
        // sees experts in ascending u order, exactly as the 16-row kernel.
        if (j_warp < 2u) {
            const uint32_t v = j_warp;
            const uint32_t col = 2u * t + v;
#pragma unroll
            for (uint32_t e = 0u; e < kExpPerWarp; ++e) {
                const uint32_t cnt = e ? cnt_b : cnt_a;
                if (cnt > 0u && col < cnt && col < kMaxM) {
                    const uint32_t u = e ? ub : ua;
                    const uint32_t off = e ? off_b : off_a;
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                        sum += s_part[st][p * kDownGroups + grp][e][v][lane];
                    }
                    const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + off + col) : pair_tok[off + col];
                    const float sc2 = (u < kMaxCachedU)
                        ? s_sc2[u]
                        : reinterpret_cast<const ExpertMetaSc6Pod*>(ld_slot(u) + meta_off)->down_weight_scale2;
                    const float w_eff = (PdlV2 ? ld_coherent_f32(pair_w + off + col) : pair_w[off + col]) * sc2;
                    if (tok < batch) {
                        s_ybuf[p][tok][g] = fmaf(sum, w_eff, s_ybuf[p][tok][g]);
                    }
                }
            }
        }
        stage ^= 1u;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
    __syncthreads();

    for (uint32_t idx = tid; idx < kTile * batch; idx += kThreads) {
        const uint32_t r = idx & (kTile - 1u);
        const uint32_t n = idx >> 3;
        const uint32_t row = tile * kTile + r;
        if (row < hidden_size) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t pp = 0u; pp < DownPar; ++pp) {
                acc += s_ybuf[pp][n][r];
            }
            const size_t dst_idx = static_cast<size_t>(n) * hidden_size + row;
            if constexpr (ZeroOut) {
                out[dst_idx] = acc;
            } else {
                out[dst_idx] += acc;
            }
        }
    }
}

// qwengine 2.0 commit f7fd539: Select top-8 raw logits BEFORE softmax (256 -> 8 expf calls!).
// Softmax is strictly monotone and top-8 weights are renormalized, so the full-256 denominator cancels
// identically while preserving exact tie-breaking (lower expert id wins via q6_lmhead_order_key).
__global__ void __launch_bounds__(32)
moe_router_top8_first_kernel(const float* __restrict__ logits,
                             int32_t* __restrict__ ids,
                             float* __restrict__ weights,
                             uint32_t batch) {
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (t >= batch) return;
    const float* row = logits + static_cast<size_t>(t) * 256u;

    uint64_t keys[8];
    uint64_t my_best = 0ull;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint64_t key = q6_lmhead_order_key(row[lane + i * 32u], lane + i * 32u);
        keys[i] = key;
        if (key > my_best) my_best = key;
    }

    int32_t my_sel_e = 0;
    float my_sel_v = 0.0f;
    float vmax = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint64_t win = my_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, win, off);
            if (other > win) win = other;
        }
        if (k == 0u) vmax = q6_lmhead_key_to_f32(win);
        if (lane == k) {
            my_sel_e = q6_lmhead_key_to_id(win);
            my_sel_v = q6_lmhead_key_to_f32(win);
        }
        if (my_best == win) {
            uint64_t next = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane < 8u) {
        const float w_raw = expf(my_sel_v - vmax);
        float wsum = w_raw;
        wsum += __shfl_xor_sync(0xffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffu, wsum, 1);
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        ids[static_cast<size_t>(t) * 8u + lane] = my_sel_e;
        weights[static_cast<size_t>(t) * 8u + lane] = w_raw * inv_w;
    }
}

// Hardware FP8-E4M3x2 -> packed FP16x2 (sm_89+ / sm_120a) or branchless SWAR unpack (sm_86) for mma.sync.m16n8k16.f16.

template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const uint16_t* __restrict__ x_f16,
                                    uint16_t* __restrict__ inter_f16,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t meta_off,
                                    const uint32_t* __restrict__ num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 32u >= inter_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (321 GB/s on GDDR7!).
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const uint16_t* __restrict__ inter_f16,
                                       float* __restrict__ out,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       const uint32_t* __restrict__ num_unique_dev = nullptr) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 64u >= hidden_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + g) * inter_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Gate + Up + SwiGLU kernel!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                const uint32_t* __restrict__ unique_off,
                                const uint32_t* __restrict__ unique_cnt,
                                const uint32_t* __restrict__ pair_tok,
                                const float* __restrict__ x,
                                float* __restrict__ inter,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t meta_off,
                                float gate_softcap = 0.0f,
                                float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 32u >= inter_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(x[static_cast<size_t>(s_tok[b]) * hidden_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto swiglu_val = [&](float gv, float uv) -> float {
                if constexpr (HasSoftcap) {
                    return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                } else {
                    return (gv / (1.0f + expf(-gv))) * uv;
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = swiglu_val(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = swiglu_val(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = swiglu_val(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = swiglu_val(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Down + Atomic Accumulate kernel!
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                   const uint32_t* __restrict__ unique_off,
                                   const uint32_t* __restrict__ unique_cnt,
                                   const uint32_t* __restrict__ pair_tok,
                                   const float* __restrict__ pair_w,
                                   const float* __restrict__ inter,
                                   float* __restrict__ out,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 64u >= hidden_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(inter[static_cast<size_t>(off + t0 + b) * inter_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        __syncthreads();
    }
}

// Grouped NVFP4 gate/up + SwiGLU kernel:
// Grid: (ceil(inter_size / 8), num_unique), Block: (32, 8).
// Reads gate+up NVFP4 weights ONCE per tile of up to 4 tokens routed to the same expert!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void nvfp4_grouped_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                             const uint32_t* __restrict__ unique_off,
                                             const uint32_t* __restrict__ unique_cnt,
                                             const uint32_t* __restrict__ pair_tok,
                                             const float* __restrict__ x,
                                             float* __restrict__ inter,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap = 0.0f,
                                             float up_softcap = 0.0f) {
    extern __shared__ float s_x[];  // 4 * hidden_size floats (32 KB for H=2048)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = hidden_size >> 2;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t g_base = Sc6 ? (meta->sc6_bases & 0xFFu) : 0u;
    const uint32_t u_base = Sc6 ? ((meta->sc6_bases >> 8) & 0xFFu) : 0u;

    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * sc_stride;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * sc_stride;

    const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
    const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
    const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
    const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
    const uint32_t num_pairs = num_groups >> 1;

    float4* s_x4 = reinterpret_cast<float4*>(s_x);
    const float4* x_g4 = reinterpret_cast<const float4*>(x);

    for (uint32_t t0 = 0; t0 < cnt; t0 += 4u) {
        const uint32_t tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        for (uint32_t j = 0; j < tc; ++j) {
            const uint32_t tok = pair_tok[off + t0 + j];
            const float4* src = x_g4 + static_cast<size_t>(tok) * n_f4;
            float4* dst = s_x4 + static_cast<size_t>(j) * n_f4;
            for (uint32_t i = tid; i < n_f4; i += 256u) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        if (row < inter_size) {
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t p = lane; p < num_pairs; p += 32u) {
                const uint4 gv = g_v4[p];
                const uint4 uv = u_v4[p];
                const uint16_t gs = Sc6 ? sc6_load_pair(g_scale, p, g_base) : g_s2[p];
                const uint16_t us = Sc6 ? sc6_load_pair(u_scale, p, u_base) : u_s2[p];
                const uint2 g0 = make_uint2(gv.x, gv.y);
                const uint2 g1 = make_uint2(gv.z, gv.w);
                const uint2 u0 = make_uint2(uv.x, uv.y);
                const uint2 u1 = make_uint2(uv.z, uv.w);
                const uint8_t gs0 = static_cast<uint8_t>(gs & 0xFFu);
                const uint8_t gs1 = static_cast<uint8_t>(gs >> 8);
                const uint8_t us0 = static_cast<uint8_t>(us & 0xFFu);
                const uint8_t us1 = static_cast<uint8_t>(us >> 8);

                for (uint32_t j = 0; j < tc; ++j) {
                    const float4* xp0 = s_x4 + static_cast<size_t>(j) * n_f4 + p * 8u;
                    const float4* xp1 = xp0 + 4u;
                    g_acc[j] += nvfp4_group16_dot_hw(g0, gs0, xp0);
                    g_acc[j] += nvfp4_group16_dot_hw(g1, gs1, xp1);
                    u_acc[j] += nvfp4_group16_dot_hw(u0, us0, xp0);
                    u_acc[j] += nvfp4_group16_dot_hw(u1, us1, xp1);
                }
            }

            for (uint32_t j = 0; j < tc; ++j) {
                const float gsum = warp_sum(g_acc[j]);
                const float usum = warp_sum(u_acc[j]);
                if (lane == 0) {
                    const float gv = gsum * g_sc2;
                    const float uv = usum * u_sc2;
                    if constexpr (HasSoftcap) {
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] =
                            gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                    } else {
                        const float silu_g = gv / (1.0f + expf(-gv));
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] = silu_g * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Grouped NVFP4 down projection + atomic accumulate into out[tok, row]:
// Grid: (ceil(hidden_size / 8), num_unique), Block: (32, 8).
// Reads down NVFP4 weights ONCE per tile of up to 8 tokens routed to the same expert!
template <bool Sc6 = false>
__global__ void nvfp4_grouped_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                                const uint32_t* __restrict__ unique_off,
                                                const uint32_t* __restrict__ unique_cnt,
                                                const uint32_t* __restrict__ pair_tok,
                                                const float* __restrict__ pair_w,
                                                const float* __restrict__ inter,
                                                float* __restrict__ out,
                                                uint32_t hidden_size,
                                                uint32_t inter_size,
                                                uint64_t down_data_off,
                                                uint64_t down_scale_off,
                                                uint64_t meta_off) {
    extern __shared__ float s_inter[];  // 8 * inter_size floats (16 KB for inter=512)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = inter_size >> 2;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t d_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;
    const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
    const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * sc_stride;

    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        const uint32_t total_f4 = tc * n_f4;
        const float4* src_base = in_f4 + static_cast<size_t>(off + t0) * n_f4;
        for (uint32_t i = tid; i < total_f4; i += 256u) {
            sh_f4[i] = src_base[i];
        }
        __syncthreads();

        if (row < hidden_size) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint2 dv = d_v2[g];
                const uint8_t ds = Sc6 ? sc6_load_1(d_scale, g, d_base) : d_scale[g];
                for (uint32_t j = 0; j < tc; ++j) {
                    acc[j] += nvfp4_group16_dot_hw(dv, ds, sh_f4 + static_cast<size_t>(j) * n_f4 + g * 4u);
                }
            }
            for (uint32_t j = 0; j < tc; ++j) {
                const float sum = warp_sum(acc[j]);
                if (lane == 0) {
                    atomicAdd(&out[static_cast<size_t>(s_tok[j]) * hidden_size + row], sum * s_w[j]);
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// NVFP4 Four-over-Six dense GEMV & Blackwell FP16 Tensor Core batched GEMV
// -----------------------------------------------------------------------------
__global__ void gemv_nvfp4_warp_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ g_scales,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const uint2* w_v2 = reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(row) * (cols >> 1));
    const uint8_t* gs = g_scales + static_cast<size_t>(row) * num_groups;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        acc += nvfp4_group16_dot_hw(w_v2[g], gs[g], x4 + g * 4u);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * r_scales[row];
    }
}

// Blackwell W4A16 FP16 Tensor Core batched NVFP4 GEMM (exact FP16 activations + Four-over-Six NVFP4 weights!).
// Uses coalesced 16B (4x uint32) scale prefetch across 4 K-tiles + native cvt.rn.f16x2.e2m1x2 -> ~6% RMSE (2x cleaner than W4A4!).
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_large_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
                                  const float* __restrict__ r_scales,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t warp_row0 = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = warp_row0 + g;
    const uint32_t r1 = warp_row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t stage = 0;

    uint32_t sc0_pack = 0u, sc1_pack = 0u;
    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        const uint32_t sub = (k0 >> 6) & 3u;
        if (sub == 0u) {
            const uint32_t gbase = k0 >> 4;
            const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
            sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
            sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
        }
        for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t j = idx & 63u;
            s_x[stage][b][j] = (b < batch) ? f32_to_f16_clamped(x[static_cast<size_t>(b) * cols + k0 + j]) : 0u;
        }
        __syncthreads();

        const uint32_t src_lane = (g << 2) | sub;
        const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
        const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
        stage ^= 1u;
    }

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    if (r0_ok) {
        const float sc0 = r_scales[r0];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = d[0] * sc0;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = d[1] * sc0;
    }
    if (r1_ok) {
        const float sc1 = r_scales[r1];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = d[2] * sc1;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = d[3] * sc1;
    }
}

__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
                                  const float* __restrict__ r_scales,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
    };

    if ((cols & 255u) == 0u) {
        // Coalesced 16B scale prefetch: 4 lanes c=0..3 load 16 contiguous group scales once per 256 cols!
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
            const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
                const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
                run_k64(k0 + sub * 64u, s0_word, s1_word);
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// Fused NVFP4 (4/6) Gate + Up + SwiGLU TC GEMV (1 <= batch <= 8, 16 rows/block, 4-warp Split-K, coalesced 16B scales):
// Reads x ONCE for both gate and up, eliminates 2 extra launches & 384 KB intermediate R/W per DFlash2 MLP layer!
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_gate_up_swiglu_kernel(const uint8_t* __restrict__ g_data,
                                    const uint8_t* __restrict__ g_gscales,
                                    const float* __restrict__ g_rscales,
                                    const uint8_t* __restrict__ u_data,
                                    const uint8_t* __restrict__ u_gscales,
                                    const float* __restrict__ u_rscales,
                                    const float* __restrict__ x,
                                    float* __restrict__ out,
                                    uint32_t batch,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* gw_r0 = g_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* gw_r1 = g_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* gs_r0 = g_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* gs_r1 = g_gscales + static_cast<size_t>(r1_s) * num_groups;
    const uint8_t* uw_r0 = u_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* uw_r1 = u_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* us_r0 = u_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* us_r1 = u_gscales + static_cast<size_t>(r1_s) * num_groups;

    float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t gs0_w, uint32_t gs1_w, uint32_t us0_w, uint32_t us1_w) {
        const uint32_t grp = (k0 >> 4) + c;
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        {
            const uint2 u0 = reinterpret_cast<const uint2*>(gw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(gw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
        {
            const uint2 u0 = reinterpret_cast<const uint2*>(uw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(uw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
    };

    if ((cols & 255u) == 0u) {
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t gs0_c = reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4))[c];
            const uint32_t gs1_c = reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4))[c];
            const uint32_t us0_c = reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4))[c];
            const uint32_t us1_c = reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                run_k64(k0 + sub * 64u,
                        __shfl_sync(0xffffffffu, gs0_c, src_lane),
                        __shfl_sync(0xffffffffu, gs1_c, src_lane),
                        __shfl_sync(0xffffffffu, us0_c, src_lane),
                        __shfl_sync(0xffffffffu, us1_c, src_lane));
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            run_k64(k0,
                    *reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4)));
        }
    }

    __shared__ float s_g[4][16][8];
    __shared__ float s_u[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_g[warp][g][col0] = dg[0];
    s_g[warp][g][col1] = dg[1];
    s_g[warp][g + 8u][col0] = dg[2];
    s_g[warp][g + 8u][col1] = dg[3];
    s_u[warp][g][col0] = du[0];
    s_u[warp][g][col1] = du[1];
    s_u[warp][g + 8u][col0] = du[2];
    s_u[warp][g + 8u][col1] = du[3];
    __syncthreads();

    if (warp == 0) {
        auto swiglu_val = [](float gv, float uv) -> float {
            return (gv / (1.0f + expf(-gv))) * uv;
        };
        if (r0_ok) {
            const float gsc = g_rscales[r0];
            const float usc = u_rscales[r0];
            if (col0 < batch) {
                const float gv = (s_g[0][g][col0] + s_g[1][g][col0] + s_g[2][g][col0] + s_g[3][g][col0]) * gsc;
                const float uv = (s_u[0][g][col0] + s_u[1][g][col0] + s_u[2][g][col0] + s_u[3][g][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r0] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g][col1] + s_g[1][g][col1] + s_g[2][g][col1] + s_g[3][g][col1]) * gsc;
                const float uv = (s_u[0][g][col1] + s_u[1][g][col1] + s_u[2][g][col1] + s_u[3][g][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r0] = swiglu_val(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = g_rscales[r1];
            const float usc = u_rscales[r1];
            if (col0 < batch) {
                const float gv = (s_g[0][g + 8u][col0] + s_g[1][g + 8u][col0] + s_g[2][g + 8u][col0] + s_g[3][g + 8u][col0]) * gsc;
                const float uv = (s_u[0][g + 8u][col0] + s_u[1][g + 8u][col0] + s_u[2][g + 8u][col0] + s_u[3][g + 8u][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r1] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g + 8u][col1] + s_g[1][g + 8u][col1] + s_g[2][g + 8u][col1] + s_g[3][g + 8u][col1]) * gsc;
                const float uv = (s_u[0][g + 8u][col1] + s_u[1][g + 8u][col1] + s_u[2][g + 8u][col1] + s_u[3][g + 8u][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r1] = swiglu_val(gv, uv);
            }
        }
    }
    ::extensa::pdl_trigger();
}




}  // namespace

bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err,
                        float gate_softcap,
                        float up_softcap) {
    if (topk == 0) return true;
    if ((hidden_size & 15u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_topk requires hidden/inter % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_sc6 = is_sc6_scale_layout(hidden_size, inter_size,
                                             gate_scale_off, up_data_off, up_scale_off,
                                             down_data_off, down_scale_off, meta_off);
    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, topk);
    const size_t smem_gu = static_cast<size_t>(hidden_size) * sizeof(float);
    const dim3 grid_d((hidden_size + 7u) / 8u);
    const size_t smem_d = static_cast<size_t>(topk) * inter_size * sizeof(float);
    auto run_topk = [&](auto sc6_tag) -> bool {
        constexpr bool Sc6 = decltype(sc6_tag)::value;
        if (gate_softcap > 0.0f || up_softcap > 0.0f) {
            nvfp4_gate_up_swiglu_kernel<true, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_gate_up_swiglu_kernel<false, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_gate_up_swiglu launch: ") + cudaGetErrorString(e);
            return false;
        }
        nvfp4_down_reduce_kernel<Sc6><<<grid_d, block, smem_d, cs>>>(
            slot_ptrs_dev, weights_dev, inter_dev, out_dev, topk, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_down_reduce launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    return use_sc6 ? run_topk(std::true_type{}) : run_topk(std::false_type{});
}

namespace {
std::atomic<int> g_moe_stream8_override{-1};

bool is_ada_or_newer_gpu_cached() {
    return detail::current_device_cc() >= 89;
}
}  // namespace

void set_moe_stream8_override(int mode) {
    g_moe_stream8_override.store(mode, std::memory_order_relaxed);
}

bool moe_stream8_enabled() {
    const int ov = g_moe_stream8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env_v = std::getenv("EXTENSA_MOE_STREAM8");
    if (env_v != nullptr && env_v[0] != '\0') {
        return std::atoi(env_v) != 0;
    }
    return is_ada_or_newer_gpu_cached();
}

bool moe_router_top8_fast(const float* logits_dev,
                          int32_t* ids_dev,
                          float* weights_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    moe_router_top8_first_kernel<<<batch, 32u, 0, cs>>>(logits_dev, ids_dev, weights_dev, batch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("moe_router_top8_fast launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

namespace moe_internal {

template <bool Sc6>
bool launch_grouped_stream8(const uint8_t* const* unique_slots_dev,
                            const uint32_t* unique_off_dev,
                            const uint32_t* unique_cnt_dev,
                            uint32_t num_unique,
                            const uint32_t* pair_tok_dev,
                            const float* pair_w_dev,
                            const uint16_t* x_f16_dev,
                            uint16_t* inter_f16,
                            float* out_dev,
                            uint32_t batch,
                            uint32_t hidden_size,
                            uint32_t inter_size,
                            uint64_t gate_data_off,
                            uint64_t gate_scale_off,
                            uint64_t up_data_off,
                            uint64_t up_scale_off,
                            uint64_t down_data_off,
                            uint64_t down_scale_off,
                            uint64_t meta_off,
                            const uint32_t* num_unique_dev,
                            bool has_softcap,
                            bool zero_out,
                            float gate_softcap,
                            float up_softcap,
                            cudaStream_t cs,
                            std::string& err) {
                    const dim3 grid_gu_s8((inter_size + 7u) / 8u, num_unique);
                    // Large Blackwell (>= 128 SMs): 8-row down tiles -> 256 CTAs (2 resident/SM) instead of 128.
                    const bool down_r8 = large_blackwell_decode();
                    const dim3 grid_d_s8(down_r8 ? (hidden_size + 7u) / 8u : (hidden_size + 15u) / 16u);
                    const bool use_pdl_v2 = pdl_v2_enabled();
                    auto launch_down = [&](auto pdl_tag) -> bool {
                        constexpr bool PDL = decltype(pdl_tag)::value;
                        constexpr uint32_t DownPar = 4u;
                        constexpr uint32_t kDownThr = 4u * DownPar * 32u;
                        if (down_r8) {
                            const auto kernel = zero_out ? nvfp4_grouped_down_stream8_r8_kernel<true, false, PDL, Sc6>
                                                         : nvfp4_grouped_down_stream8_r8_kernel<false, false, PDL, Sc6>;
                            if constexpr (PDL) {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8_r8", err, kernel,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                kernel<<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                                const cudaError_t ce = cudaGetLastError();
                                if (ce != cudaSuccess) {
                                    err = std::string("nvfp4_grouped_down_stream8_r8 launch: ") + cudaGetErrorString(ce);
                                    return false;
                                }
                                return true;
                            }
                        }
                        if constexpr (PDL) {
                            if (zero_out) {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8", err,
                                                             nvfp4_grouped_down_stream8_kernel<true, DownPar, false, true, Sc6>,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8", err,
                                                             nvfp4_grouped_down_stream8_kernel<false, DownPar, false, true, Sc6>,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            }
                        } else {
                            if (zero_out) {
                                nvfp4_grouped_down_stream8_kernel<true, DownPar, false, false, Sc6><<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                nvfp4_grouped_down_stream8_kernel<false, DownPar, false, false, Sc6><<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                            }
                            cudaError_t ce = cudaGetLastError();
                            if (ce != cudaSuccess) {
                                err = std::string("nvfp4_grouped_down_stream8 launch: ") + cudaGetErrorString(ce);
                                return false;
                            }
                            return true;
                        }
                    };
                    auto launch_s8 = [&](auto pdl_tag) -> bool {
                        constexpr bool PDL = decltype(pdl_tag)::value;
                        if constexpr (PDL) {
                            if (has_softcap) {
                                if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                           nvfp4_grouped_gate_up_stream8_kernel<true, false, true, Sc6>,
                                                           grid_gu_s8, dim3(128u), 0, cs,
                                                           unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                           x_f16_dev, inter_f16, hidden_size, inter_size,
                                                           gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                           num_unique_dev, gate_softcap, up_softcap)) return false;
                            } else {
                                if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                           nvfp4_grouped_gate_up_stream8_kernel<false, false, true, Sc6>,
                                                           grid_gu_s8, dim3(128u), 0, cs,
                                                           unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                           x_f16_dev, inter_f16, hidden_size, inter_size,
                                                           gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                           num_unique_dev, 0.0f, 0.0f)) return false;
                            }
                        } else {
                            if (has_softcap) {
                                nvfp4_grouped_gate_up_stream8_kernel<true, false, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                                    gate_softcap, up_softcap);
                            } else {
                                nvfp4_grouped_gate_up_stream8_kernel<false, false, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
                            }
                            cudaError_t ce = cudaGetLastError();
                            if (ce != cudaSuccess) {
                                err = std::string("nvfp4_grouped_gate_up_stream8 launch: ") + cudaGetErrorString(ce);
                                return false;
                            }
                        }
                        return launch_down(pdl_tag);
                    };
                    if (use_pdl_v2) return launch_s8(std::true_type{});
                    return launch_s8(std::false_type{});
}

template <bool Sc6>
bool launch_grouped_f16_tc(const uint8_t* const* unique_slots_dev,
                           const uint32_t* unique_off_dev,
                           const uint32_t* unique_cnt_dev,
                           uint32_t num_unique,
                           const uint32_t* pair_tok_dev,
                           const float* pair_w_dev,
                           const uint16_t* x_f16_dev,
                           uint16_t* inter_f16,
                           float* out_dev,
                           uint32_t hidden_size,
                           uint32_t inter_size,
                           uint64_t gate_data_off,
                           uint64_t gate_scale_off,
                           uint64_t up_data_off,
                           uint64_t up_scale_off,
                           uint64_t down_data_off,
                           uint64_t down_scale_off,
                           uint64_t meta_off,
                           const uint32_t* num_unique_dev,
                           bool has_softcap,
                           float gate_softcap,
                           float up_softcap,
                           cudaStream_t cs,
                           std::string& err) {
    const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
    const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
    cudaError_t e;
                if (has_softcap) {
                    nvfp4_grouped_gate_up_f16_tc_kernel<true, Sc6><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                        gate_softcap, up_softcap);
                } else {
                    nvfp4_grouped_gate_up_f16_tc_kernel<false, Sc6><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_gate_up_f16_tc launch: ") + cudaGetErrorString(e);
                    return false;
                }
                nvfp4_grouped_down_accum_f16_tc_kernel<Sc6><<<grid_d, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                    inter_f16, out_dev, hidden_size, inter_size,
                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_down_accum_f16_tc launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
}

template <bool Sc6>
bool launch_grouped_tc_fallback(const uint8_t* const* unique_slots_dev,
                                const uint32_t* unique_off_dev,
                                const uint32_t* unique_cnt_dev,
                                uint32_t num_unique,
                                const uint32_t* pair_tok_dev,
                                const float* pair_w_dev,
                                const float* x_dev,
                                float* inter_dev,
                                float* out_dev,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t down_data_off,
                                uint64_t down_scale_off,
                                uint64_t meta_off,
                                bool has_softcap,
                                float gate_softcap,
                                float up_softcap,
                                cudaStream_t cs,
                                std::string& err) {
    const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
    const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
    cudaError_t e;
            if (has_softcap) {
                nvfp4_grouped_gate_up_tc_kernel<true, Sc6><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_dev, inter_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                    gate_softcap, up_softcap);
            } else {
                nvfp4_grouped_gate_up_tc_kernel<false, Sc6><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_dev, inter_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_gate_up_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            nvfp4_grouped_down_accum_tc_kernel<Sc6><<<grid_d, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_dev, out_dev, hidden_size, inter_size,
                down_data_off, down_scale_off, meta_off);
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_down_accum_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
}

template <bool Sc6>
bool launch_grouped_scalar_fallback(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    float* inter_dev,
                                    float* out_dev,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    bool has_softcap,
                                    float gate_softcap,
                                    float up_softcap,
                                    cudaStream_t cs,
                                    std::string& err) {
    cudaError_t e;
        const dim3 block(32u, 8u);
        const dim3 grid_gu((inter_size + 7u) / 8u, num_unique);
        const size_t smem_gu = 4ull * hidden_size * sizeof(float);  // 32 KB for H=2048
        if (has_softcap) {
            nvfp4_grouped_gate_up_kernel<true, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_kernel<false, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_gate_up launch: ") + cudaGetErrorString(e);
            return false;
        }

        const dim3 grid_d((hidden_size + 7u) / 8u, num_unique);
        const size_t smem_d = 8ull * inter_size * sizeof(float);  // 16 KB for inter=512
        nvfp4_grouped_down_accum_kernel<Sc6><<<grid_d, block, smem_d, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_dev, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_accum launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
}

template bool launch_grouped_stream8<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_stream8<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_f16_tc<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_f16_tc<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_tc_fallback<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_tc_fallback<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_scalar_fallback<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_scalar_fallback<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);

}  // namespace moe_internal

bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemv_nvfp4 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_nvfp4_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.group_scales, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_nvfp4(w, x_dev, y_dev, stream, err);
    if ((w.cols & 63u) != 0) {
        err = "gemv_nvfp4_batch requires cols % 64 == 0";
        return false;
    }
    if (detail::sm61_device()) {
        return detail::gemv_nvfp4_batch_sm61(w, x_dev, y_dev, batch, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_nvfp4(w, xb, yb, stream, err)) return false;
        } else if (w.rows <= 8192u && w.cols >= 256u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_nvfp4_batch", err, gemv_nvfp4_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_nvfp4_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_nvfp4_batch launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        off += b;
    }
    return true;
}

bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err) {
    if (batch == 0) return true;
    if (gate_w.rows != up_w.rows || gate_w.cols != up_w.cols) {
        err = "gemv_nvfp4_gate_up_swiglu_batch shape mismatch";
        return false;
    }
    if ((gate_w.cols & 63u) != 0) {
        err = "gemv_nvfp4_gate_up_swiglu_batch requires cols % 64 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::gemv_nvfp4_gate_up_swiglu_batch_sm61(gate_w, up_w, x_dev, out_dev, batch, cs, err);
    }
    const uint32_t grid = (gate_w.rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * gate_w.cols;
        float* ob = out_dev + static_cast<size_t>(off) * gate_w.rows;
        if (!::extensa::pdl_launch("gemv_nvfp4_gate_up_swiglu_batch", err, gemv_nvfp4_tc_gate_up_swiglu_kernel,
                                   dim3(grid), dim3(128u), 0, cs,
                                   gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                   up_w.data, up_w.group_scales, up_w.row_scales,
                                   xb, ob, b, gate_w.rows, gate_w.cols)) {
            return false;
        }
        off += b;
    }
    return true;
}


}  // namespace extensa::ops
