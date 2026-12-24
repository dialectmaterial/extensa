// Module: Dense, GDN, QSA, and Hyper-Connection Q6_32 GEMV kernels and launchers.
// Siblings: gemv_q6_lmhead.cu (bitplane registry + lm_head); shared header: gemv_q6_internal.cuh.
// Entry points: gemv_q6, gemv_q6_batch, gemv_q6_{gdn,qsa}_inputs_fused, gemv_q6_gather_batch,
//   hc_read_fused_q6_fp8_batch, q6_fuse_inputs_{enabled,set_override}, pdl_v2_{enabled,set_override}.
// Targets: sm_75+ FP16/FP8-TC decode & batch<=8 (PDL v2 on sm_120a; sm_61 falls back to gemv_sm61.cu).

#include "gemv_q6_internal.cuh"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/l2.cuh"

#include <algorithm>
#include <atomic>

namespace extensa::ops {
using namespace detail;
using q6_internal::q6_h2_unpack;
using q6_internal::mma_q6_chunk16;

namespace {

// HalfTile helper: the same 4 x m16n8k16 FP16 MMAs as mma_q6_chunk16, but MMA rows 8..15 are
// constant zero (no r1 loads, no r1 unpack). Each output row is an independent dot product,
// so rows 0..7 are bit-identical to the 16-row path.
__device__ __forceinline__ void mma_q6_chunk8(float (&d)[4], uint2 lo0, uint32_t hi0, __half2 sc0,
                                              uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.x, hi0 << 4, sc0), 0u,
                     q6_h2_unpack(lo0.x >> 4, hi0 << 2, sc0), 0u, xv0.x, xv0.y);
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.x >> 8, hi0, sc0), 0u,
                     q6_h2_unpack(lo0.x >> 12, hi0 >> 2, sc0), 0u, xv0.z, xv0.w);
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.y, hi0 >> 4, sc0), 0u,
                     q6_h2_unpack(lo0.y >> 4, hi0 >> 6, sc0), 0u, xv1.x, xv1.y);
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.y >> 8, hi0 >> 8, sc0), 0u,
                     q6_h2_unpack(lo0.y >> 12, hi0 >> 10, sc0), 0u, xv1.z, xv1.w);
}

// Second-row (r1) weight load: compile-time zero for HalfTile tiles (no load issued).
template <bool HalfTile, bool StreamHints>
__device__ __forceinline__ uint2 ld_w_u2_r1(const uint2* ptr, uint64_t pol) {
    if constexpr (HalfTile) {
        (void) ptr;
        (void) pol;
        return make_uint2(0u, 0u);
    } else {
        return ld_w_u2<StreamHints>(ptr, pol);
    }
}

template <bool HalfTile>
__device__ __forceinline__ void mma_q6_tile(float (&d)[4], uint2 lo0, uint32_t hi0, __half2 sc0,
                                            uint2 lo1, uint32_t hi1, __half2 sc1, uint4 xv0, uint4 xv1) {
    if constexpr (HalfTile) {
        (void) lo1;
        (void) hi1;
        (void) sc1;
        mma_q6_chunk8(d, lo0, hi0, sc0, xv0, xv1);
    } else {
        mma_q6_chunk16(d, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
    }
}

// -----------------------------------------------------------------------------
// Q6_32 Sector-Aligned Q6Block1024 (800 B = exact 25 x 32-B GDDR7 sectors!) TC GEMV
// (Q6Block1024Pod is defined in gemv_common.cuh)
// -----------------------------------------------------------------------------

// Single-token Q6Block1024 GEMV: 4 warps/block = 4 rows/block, 100% sector-coalesced!
__global__ void gemv_q6_warp_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto dot4 = [](uint32_t lo_w, uint32_t hi_w, uint32_t j0, uint32_t hi_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp = row_blks + blk;
        const uint32_t p = lane >> 2;  // 0..7
        const uint32_t c = lane & 3u;  // 0..3
        const uint2 hi01 = bp->hi_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

        const uint2 lo0 = bp->lo[p * 8u + c];
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        float d0 = dot4(lo0.x, hi01.x, 0u, 0u, x4[xb0 + 0u]) + dot4(lo0.x, hi01.x, 2u, 0u, x4[xb0 + 1u]) +
                   dot4(lo0.y, hi01.x, 0u, 8u, x4[xb0 + 2u]) + dot4(lo0.y, hi01.x, 2u, 8u, x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);

        const uint2 lo1 = bp->lo[p * 8u + 4u + c];
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4(lo1.x, hi01.y, 0u, 0u, x4[xb1 + 0u]) + dot4(lo1.x, hi01.y, 2u, 0u, x4[xb1 + 1u]) +
                   dot4(lo1.y, hi01.y, 0u, 8u, x4[xb1 + 2u]) + dot4(lo1.y, hi01.y, 2u, 8u, x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
}

// Batched Q6Block1024 Blackwell FP16 TC GEMV (large rows: 64 rows/block, ZERO smem, ZERO __syncthreads(), ZERO sector amplification!).
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_large_kernel(const uint8_t* __restrict__ blocks,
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

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        // 4 lanes c=0..3 load 4 x 8B = 32B (EXACT 1 GDDR7 sector!) for all 32 group scales!
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = 0; p < 8u; ++p) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            // Issue ALL 3 sector loads (hi_pair + lo_even + lo_odd) up front to hide GDDR7 latency!
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            // Even K=64 sub-tile: direct L1 float4 -> clamped half2 -> TC MMA (ZERO smem, ZERO barrier!)
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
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

// Batched Q6Block1024 Blackwell FP16 TC GEMV (Split-K 4-warp: 16 rows/block, ZERO sector amplification & ZERO __syncthreads() in K-loop!).
// Supports optional pre-converted FP16 `x_f16` (UseXF16), L1::no_allocate.L2::evict_first weight streaming (StreamHints),
// and PDL v2 weight-preload-before-wait + coherent activation loads + early epilogue trigger (PdlV2).
// Shared peeled-preload Q6_32 TC tile body (16 rows/CTA, batch <= 8):
// Peeling blk=0, p=warp before the loop keeps PDL weight-preload registers out of the main loop
// so ptxas stays <= 64-72 regs/thread (6-8 CTAs/SM) with 0 stack spills!
template <bool UseXF16, bool StreamHints, bool PdlV2, bool HalfTile = false>
__device__ __forceinline__ void gemv_q6_tc_batch8_tile_body(const uint8_t* __restrict__ blocks,
                                                            const float* __restrict__ r_scales,
                                                            const float* __restrict__ x,
                                                            const uint16_t* __restrict__ x_f16,
                                                            float* __restrict__ y,
                                                            uint32_t row0,
                                                            uint32_t batch,
                                                            uint32_t rows,
                                                            uint32_t cols,
                                                            uint64_t pol) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = !HalfTile && (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto load_x16 = [&](size_t x_off, uint4& xv0, uint4& xv1) {
        if constexpr (UseXF16) {
            if constexpr (PdlV2) {
                xv0 = ld_coherent_u4(x_f16 + x_off);
                xv1 = ld_coherent_u4(x_f16 + x_off + 8u);
            } else {
                const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + x_off);
                xv0 = xp[0];
                xv1 = xp[1];
            }
        } else {
            if constexpr (PdlV2) {
                load_x_f16_16_clamped_coherent(x + x_off, xv0, xv1);
            } else {
                load_x_f16_16_clamped(x + x_off, xv0, xv1);
            }
        }
    };

    uint32_t blk_start = 0u;
    if constexpr (PdlV2) {
        if (nblk > 0u) {
            // Issue first K=64 constant-weight loads BEFORE griddepcontrol.wait to hide GDDR7 latency!
            const uint2 gs0_0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r0->gs) + c, pol);
            const uint2 gs1_0 = ld_w_u2_r1<HalfTile, StreamHints>(reinterpret_cast<const uint2*>(blk_r1->gs) + c, pol);
            const uint2 hi0_0 = ld_w_u2<StreamHints>(blk_r0->hi_pair + warp * 4u + c, pol);
            const uint2 hi1_0 = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->hi_pair + warp * 4u + c, pol);
            const uint2 lo0_a0 = ld_w_u2<StreamHints>(blk_r0->lo + warp * 8u + c, pol);
            const uint2 lo1_a0 = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + warp * 8u + c, pol);

            ::extensa::pdl_wait();

            // Immediately consume preloaded K=0..63 sub-tile (frees 12 regs before the main loop!).
            const uint32_t src_lane0 = (g << 2) | (warp >> 1);
            const uint32_t gs0_p0 = __shfl_sync(0xffffffffu, (warp & 1u) ? gs0_0.y : gs0_0.x, src_lane0);
            const uint32_t gs1_p0 = __shfl_sync(0xffffffffu, (warp & 1u) ? gs1_0.y : gs1_0.x, src_lane0);
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + warp * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p0 >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p0 >> sh) & 0xFFu))));
                mma_q6_tile<HalfTile>(d, lo0_a0, hi0_0.x, sc0, lo1_a0, hi1_0.x, sc1, xv0, xv1);
            }
            {
                const uint2 lo0_b0 = ld_w_u2<StreamHints>(blk_r0->lo + warp * 8u + 4u + c, pol);
                const uint2 lo1_b0 = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + warp * 8u + 4u + c, pol);
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + warp * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p0 >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p0 >> sh) & 0xFFu))));
                mma_q6_tile<HalfTile>(d, lo0_b0, hi0_0.y, sc0, lo1_b0, hi1_0.y, sc1, xv0, xv1);
            }
            // Second pair of blk 0: p = warp + 4
            {
                const uint32_t p = warp + 4u;
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_0.y : gs0_0.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_0.y : gs1_0.x, src_lane);
                const uint2 hi0_ab = ld_w_u2<StreamHints>(blk_r0->hi_pair + p * 4u + c, pol);
                const uint2 hi1_ab = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->hi_pair + p * 4u + c, pol);
                {
                    const uint2 lo0_a = ld_w_u2<StreamHints>(blk_r0->lo + p * 8u + c, pol);
                    const uint2 lo1_a = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + p * 8u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + p * 128u + c * 16u, xv0, xv1);
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    const uint2 lo0_b = ld_w_u2<StreamHints>(blk_r0->lo + p * 8u + 4u + c, pol);
                    const uint2 lo1_b = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + p * 8u + 4u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + p * 128u + 64u + c * 16u, xv0, xv1);
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
            blk_start = 1u;
        } else {
            ::extensa::pdl_wait();
        }
    } else {
        ::extensa::pdl_wait();
    }

    // HalfTile: half the per-step loads, so unroll 2 K-blocks per trip and let ptxas fully unroll
    // the 2 chunk steps (warp < 4) for 4 steps of weight loads in flight per warp.
    // kBlkUnroll = 1 keeps the 16-row loop exactly as before.
    constexpr uint32_t kBlkUnroll = HalfTile ? 2u : 1u;
#if defined(__CUDA_ARCH__)
    if constexpr (HalfTile) __builtin_assume(warp < 4u);
#endif
    for (uint32_t blk_base = blk_start; blk_base < nblk; blk_base += kBlkUnroll) {
#pragma unroll
        for (uint32_t ui = 0; ui < kBlkUnroll; ++ui) {
            const uint32_t blk = blk_base + ui;
            if (kBlkUnroll > 1u && blk >= nblk) break;
            const Q6Block1024Pod* bp0 = blk_r0 + blk;
            const Q6Block1024Pod* bp1 = blk_r1 + blk;
            const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
            const uint2 gs1_lane = ld_w_u2_r1<HalfTile, StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_ab = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
                const uint2 hi1_ab = ld_w_u2_r1<HalfTile, StreamHints>(bp1->hi_pair + p * 4u + c, pol);
                {
                    const uint2 lo0_a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
                    const uint2 lo1_a = ld_w_u2_r1<HalfTile, StreamHints>(bp1->lo + p * 8u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    const uint2 lo0_b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
                    const uint2 lo1_b = ld_w_u2_r1<HalfTile, StreamHints>(bp1->lo + p * 8u + 4u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
        }
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_trigger();
    }

    __shared__ float s_red[4][HalfTile ? 8 : 16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    if constexpr (!HalfTile) {
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
    }
    __syncthreads();

    if (warp == 0u) {
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if constexpr (!HalfTile) {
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
    }
    if constexpr (!PdlV2) {
        ::extensa::pdl_trigger();
    }
}

template <bool UseXF16, bool StreamHints, bool PdlV2, bool HalfTile = false>
__global__ void __launch_bounds__(128, 6)
gemv_q6_tc_batch8_small_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               const uint16_t* __restrict__ x_f16,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2, HalfTile>(
        blocks, r_scales, x, x_f16, y, blockIdx.x * (HalfTile ? 8u : 16u), batch, rows, cols, pol);
}

// =============================================================================
// Fused Multi-Projection GDN & QSA Decode Input GEMVs (-90 launches/round!)
// =============================================================================
// GDN: fuses gdn_qkv (Q6) + gdn_z (Q6) + gdn_in_a/b (BF16 tail CTAs, 4 rows/CTA = 1 warp/row, 0 barriers!)
template <bool UseXF16, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_gdn_inputs_fused_kernel(const uint8_t* __restrict__ qkv_blocks,
                                const float* __restrict__ qkv_scales,
                                uint32_t qkv_rows,
                                uint32_t qkv_ctas,
                                const uint8_t* __restrict__ z_blocks,
                                const float* __restrict__ z_scales,
                                uint32_t z_rows,
                                uint32_t z_ctas,
                                const uint16_t* __restrict__ w_in_a,
                                const uint16_t* __restrict__ w_in_b,
                                uint32_t ab_rows,
                                uint32_t a_ctas,
                                const float* __restrict__ x,
                                const uint16_t* __restrict__ x_f16,
                                float* __restrict__ y_qkv,
                                float* __restrict__ y_z,
                                float* __restrict__ y_a,
                                float* __restrict__ y_b,
                                uint32_t batch,
                                uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    const uint32_t q6_total_ctas = qkv_ctas + z_ctas;

    // Tail CTAs compute BF16 gdn_in_a and gdn_in_b (4 rows/CTA, 1 warp/row, ZERO barriers!).
    if (blockIdx.x >= q6_total_ctas) {
        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t ab_cta = blockIdx.x - q6_total_ctas;
        const bool is_b = (ab_cta >= a_ctas);
        const uint32_t local_cta = is_b ? (ab_cta - a_ctas) : ab_cta;
        const uint32_t row = local_cta * 4u + warp;
        const uint16_t* w_bf16 = is_b ? w_in_b : w_in_a;
        float* y_out = is_b ? y_b : y_a;
        const uint32_t nvec = cols >> 3;
        const uint32_t x_stride4 = cols >> 2;
        const bool row_ok = (row < ab_rows);
        const uint32_t row_s = row_ok ? row : (ab_rows - 1u);
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row_s) * cols);

        uint4 pre_wb = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (PdlV2) {
            if (row_ok && lane < nvec) {
                pre_wb = ld_w_u4<StreamHints>(w_vec + lane, pol);
            }
        }
        ::extensa::pdl_wait();
        if (!row_ok) {
            ::extensa::pdl_trigger();
            return;
        }
        const float4* x_base4 = reinterpret_cast<const float4*>(x);

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint4 wb = (PdlV2 && v == lane) ? pre_wb : ld_w_u4<StreamHints>(w_vec + v, pol);
            const float2 a0 = bf16x2_to_f32x2(wb.x);
            const float2 a1 = bf16x2_to_f32x2(wb.y);
            const float2 a2 = bf16x2_to_f32x2(wb.z);
            const float2 a3 = bf16x2_to_f32x2(wb.w);
            const uint32_t xoff = v * 2u;
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < batch) {
                    const float* xp = reinterpret_cast<const float*>(x_base4 + static_cast<size_t>(b) * x_stride4 + xoff);
                    const float4 x0 = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
                    float s = acc[b];
                    s = fmaf(a0.x, x0.x, s);
                    s = fmaf(a0.y, x0.y, s);
                    s = fmaf(a1.x, x0.z, s);
                    s = fmaf(a1.y, x0.w, s);
                    s = fmaf(a2.x, x1.x, s);
                    s = fmaf(a2.y, x1.y, s);
                    s = fmaf(a3.x, x1.z, s);
                    s = fmaf(a3.y, x1.w, s);
                    acc[b] = s;
                }
            }
        }
        ::extensa::pdl_trigger();
#pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (b < batch) {
                const float tot = warp_sum(acc[b]);
                if (lane == 0u) y_out[static_cast<size_t>(b) * ab_rows + row] = tot;
            }
        }
        return;
    }

    const bool is_z = (blockIdx.x >= qkv_ctas);
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2>(
        is_z ? z_blocks : qkv_blocks,
        is_z ? z_scales : qkv_scales,
        x, x_f16,
        is_z ? y_z : y_qkv,
        (is_z ? (blockIdx.x - qkv_ctas) : blockIdx.x) * 16u,
        batch,
        is_z ? z_rows : qkv_rows,
        cols, pol);
}

// QSA: fuses qsa_q + qsa_k + qsa_v + idx_qk (all Q6_32) into 1 launch (-30 launches/round, eliminates 32/40-CTA tail waves!).
template <bool UseXF16, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_qsa_inputs_fused_kernel(const uint8_t* __restrict__ q_blocks,
                                const float* __restrict__ q_scales,
                                uint32_t q_rows,
                                uint32_t c_q,
                                const uint8_t* __restrict__ k_blocks,
                                const float* __restrict__ k_scales,
                                uint32_t k_rows,
                                uint32_t c_qk,
                                const uint8_t* __restrict__ v_blocks,
                                const float* __restrict__ v_scales,
                                uint32_t v_rows,
                                uint32_t c_qkv,
                                const uint8_t* __restrict__ idx_blocks,
                                const float* __restrict__ idx_scales,
                                uint32_t idx_rows,
                                const float* __restrict__ x,
                                const uint16_t* __restrict__ x_f16,
                                float* __restrict__ y_q,
                                float* __restrict__ y_k,
                                float* __restrict__ y_v,
                                float* __restrict__ y_idx,
                                uint32_t batch,
                                uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    const uint8_t* blocks;
    const float* r_scales;
    float* y;
    uint32_t rows;
    uint32_t row0;
    if (blockIdx.x < c_q) {
        blocks = q_blocks; r_scales = q_scales; y = y_q; rows = q_rows; row0 = blockIdx.x * 16u;
    } else if (blockIdx.x < c_qk) {
        blocks = k_blocks; r_scales = k_scales; y = y_k; rows = k_rows; row0 = (blockIdx.x - c_q) * 16u;
    } else if (blockIdx.x < c_qkv) {
        blocks = v_blocks; r_scales = v_scales; y = y_v; rows = v_rows; row0 = (blockIdx.x - c_qk) * 16u;
    } else {
        blocks = idx_blocks; r_scales = idx_scales; y = y_idx; rows = idx_rows; row0 = (blockIdx.x - c_qkv) * 16u;
    }
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2>(
        blocks, r_scales, x, x_f16, y, row0, batch, rows, cols, pol);
}

// CUDA-Graph-safe indirect-row Q6Block1024 Blackwell FP16 TC GEMV (16 gathered rows/block, 4-warp Split-K).
// Reads *n_rows_dev at runtime so the grid is fixed to ceil(max_rows / 16) and unused tail blocks exit immediately.
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_gather_kernel(const uint8_t* __restrict__ blocks,
                                const float* __restrict__ r_scales,
                                const int32_t* __restrict__ row_ids,
                                const uint32_t* __restrict__ n_rows_dev,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t max_rows,
                                uint32_t total_rows,
                                uint32_t cols) {
    ::extensa::pdl_wait();
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= n_rows) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < n_rows);
    const bool r1_ok = (r1 < n_rows);
    const int32_t id0 = r0_ok ? row_ids[r0] : 0;
    const int32_t id1 = r1_ok ? row_ids[r1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < total_rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < total_rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = r_scales[r0_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// =============================================================================
// Fused 4-way Split-K Q6_32 hc.down + 52-CTA QMMA.SF / 64-CTA FP16-TC hc.up
// =============================================================================
// HalfTile=true (large Blackwell only): 8 rows/CTA -> 32 row tiles x SplitK=4 = 128 Q6 CTAs (+4 inject).
// Same partial[sk][b][256] layout and per-row arithmetic as the 16-row path (bit-identical output).
template <bool StreamHints, bool PdlV2, uint32_t SplitK = 4u, bool HalfTile = false>
__global__ void __launch_bounds__(128)
hc_down_splitk_q6_tc_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            float* __restrict__ partial,
                            uint32_t batch,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;  // 8192 / 1024
    constexpr uint32_t kBlksPerSlice = kNblk / SplitK;
    constexpr uint32_t kTileRows = HalfTile ? 8u : 16u;
    constexpr uint32_t kRowTiles = kRows / kTileRows;
    constexpr uint32_t kQ6Ctas = kRowTiles * SplitK;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Fused tail blocks kQ6Ctas..kQ6Ctas+3 compute block_inject [4, 8192] BF16 dot xn [B, 8192]
    if (blockIdx.x >= kQ6Ctas) {
        const uint32_t r = blockIdx.x - kQ6Ctas;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        uint2 pre_wb = make_uint2(0u, 0u);
        if constexpr (PdlV2) {
            pre_wb = ld_w_u2<StreamHints>(wr + tid * 4u, pol);
            ::extensa::pdl_wait();
        }
        const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = (PdlV2 && k == tid * 4u) ? pre_wb : ld_w_u2<StreamHints>(wr + k, pol);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float* xp = xn_coh + static_cast<size_t>(b) * kCols + k;
                    const float4 xv = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = (blockIdx.x % kRowTiles) * kTileRows;
    const uint32_t sk = blockIdx.x / kRowTiles;  // 0..3 (each slice = 2 Q6Block1024 blocks = 2048 cols!)
    const uint32_t r0 = row0 + g;

    if constexpr (HalfTile) {
        // One row per lane group: a warp's whole K slice (kSteps x 3 uint2 + group scales = 32 regs)
        // is issued before pdl_wait(), so each warp pays a single GDDR7 round trip.
        constexpr uint32_t kSteps = kBlksPerSlice * 2u;
        const auto* blk_r = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0) * kNblk * 800ull);
        const uint32_t blk0 = sk * kBlksPerSlice;
        uint2 hi[kSteps], loa[kSteps], lob[kSteps], gsl[kBlksPerSlice];
#pragma unroll
        for (uint32_t bi = 0; bi < kBlksPerSlice; ++bi) {
            gsl[bi] = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r[blk0 + bi].gs) + c, pol);
        }
#pragma unroll
        for (uint32_t step = 0; step < kSteps; ++step) {
            const uint32_t p = warp + 4u * (step & 1u);
            const Q6Block1024Pod* bp = blk_r + blk0 + (step >> 1);
            hi[step] = ld_w_u2<StreamHints>(bp->hi_pair + p * 4u + c, pol);
            loa[step] = ld_w_u2<StreamHints>(bp->lo + p * 8u + c, pol);
            lob[step] = ld_w_u2<StreamHints>(bp->lo + p * 8u + 4u + c, pol);
        }
        if constexpr (PdlV2) ::extensa::pdl_wait();
        const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t step = 0; step < kSteps; ++step) {
            const uint32_t blk = blk0 + (step >> 1);
            const uint32_t p = warp + 4u * (step & 1u);
            const uint2 gs_lane = gsl[step >> 1];
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs_lane.y : gs_lane.x, src_lane);
#pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t k0 = blk * 1024u + p * 128u + half * 64u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    if constexpr (PdlV2) {
                        load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    } else {
                        load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    }
                }
                const uint32_t sh = (2u * half + (c >> 1)) * 8u;
                const __half2 sc = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs_p >> sh) & 0xFFu))));
                mma_q6_chunk8(d, half ? lob[step] : loa[step], half ? hi[step].y : hi[step].x, sc, xv0, xv1);
            }
        }

        if constexpr (PdlV2) ::extensa::pdl_trigger();

        __shared__ float s_red_h[4][8][8];
        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        s_red_h[warp][g][col0] = d[0];
        s_red_h[warp][g][col1] = d[1];
        __syncthreads();
        if (warp == 0) {
            const float sc0 = r_scales[r0];
            const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
            if (col0 < batch) {
                partial[sk_base + static_cast<size_t>(col0) * kRows + r0] =
                    (s_red_h[0][g][col0] + s_red_h[1][g][col0] + s_red_h[2][g][col0] + s_red_h[3][g][col0]) * sc0;
            }
            if (col1 < batch) {
                partial[sk_base + static_cast<size_t>(col1) * kRows + r0] =
                    (s_red_h[0][g][col1] + s_red_h[1][g][col1] + s_red_h[2][g][col1] + s_red_h[3][g][col1]) * sc0;
            }
        }
        return;
    }

    const uint32_t r1 = row0 + g + 8u;

    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0) * kNblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1) * kNblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t blk0 = sk * kBlksPerSlice;

    // 2-stage register double buffer over the per-warp K steps: step = (bi, pi) walks
    // Q6Block1024 blk0+bi, 128-col chunk p = warp + 4*pi. Step s+1's weight loads are
    // issued before step s's MMAs so GDDR7 latency overlaps tensor-core work. Weights
    // are static, so step 0 (and its group scales) is issued before pdl_wait().
    constexpr uint32_t kSteps = kBlksPerSlice * 2u;
    struct HcDownStage { uint2 hi0, hi1, lo0a, lo1a, lo0b, lo1b; };
    const auto load_stage = [&](uint32_t step, HcDownStage& st) {
        const uint32_t p = warp + 4u * (step & 1u);
        const Q6Block1024Pod* bp0 = blk_r0 + blk0 + (step >> 1);
        const Q6Block1024Pod* bp1 = blk_r1 + blk0 + (step >> 1);
        st.hi0 = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
        st.hi1 = ld_w_u2<StreamHints>(bp1->hi_pair + p * 4u + c, pol);
        st.lo0a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
        st.lo1a = ld_w_u2<StreamHints>(bp1->lo + p * 8u + c, pol);
        st.lo0b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
        st.lo1b = ld_w_u2<StreamHints>(bp1->lo + p * 8u + 4u + c, pol);
    };
    const auto load_gs = [&](uint32_t bi, uint2& g0, uint2& g1) {
        g0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r0[blk0 + bi].gs) + c, pol);
        g1 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r1[blk0 + bi].gs) + c, pol);
    };

    HcDownStage cur;
    uint2 gs0_lane, gs1_lane;
    load_stage(0u, cur);
    load_gs(0u, gs0_lane, gs1_lane);
    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

#pragma unroll
    for (uint32_t step = 0; step < kSteps; ++step) {
        const uint32_t blk = blk0 + (step >> 1);
        const uint32_t p = warp + 4u * (step & 1u);

        // Stage 2: issue the next step's weight loads before consuming the current ones.
        HcDownStage nxt = cur;
        uint2 gs0_nxt = gs0_lane, gs1_nxt = gs1_lane;
        if (step + 1u < kSteps) {
            load_stage(step + 1u, nxt);
            if (((step + 1u) & 1u) == 0u) load_gs((step + 1u) >> 1, gs0_nxt, gs1_nxt);
        }

        const uint32_t src_lane = (g << 2) | (p >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);

        // Even K=64 sub-tile: zero-smem direct L1 float4 -> clamped half2 -> TC MMA
        {
            const uint32_t k0 = blk * 1024u + p * 128u;
            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) {
                if constexpr (PdlV2) {
                    load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                } else {
                    load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                }
            }
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_chunk16(d, cur.lo0a, cur.hi0.x, sc0, cur.lo1a, cur.hi1.x, sc1, xv0, xv1);
        }
        // Odd K=64 sub-tile
        {
            const uint32_t k0 = blk * 1024u + p * 128u + 64u;
            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) {
                if constexpr (PdlV2) {
                    load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                } else {
                    load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                }
            }
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_chunk16(d, cur.lo0b, cur.hi0.y, sc0, cur.lo1b, cur.hi1.y, sc1, xv0, xv1);
        }

        cur = nxt;
        gs0_lane = gs0_nxt;
        gs1_lane = gs1_nxt;
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        const float sc0 = r_scales[r0];
        const float sc1 = r_scales[r1];
        const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
        if (col0 < batch) {
            partial[sk_base + static_cast<size_t>(col0) * kRows + r0] =
                (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            partial[sk_base + static_cast<size_t>(col0) * kRows + r1] =
                (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
        }
        if (col1 < batch) {
            partial[sk_base + static_cast<size_t>(col1) * kRows + r0] =
                (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            partial[sk_base + static_cast<size_t>(col1) * kRows + r1] =
                (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// 4-SHFL branchless 4x4 word transpose across 4 contiguous lanes (c = 0..3):
// Turns one coalesced 16B uint4 load of 64 consecutive FP8 weights across lanes c=0..3
// into two exact m16n8k32 A-operand halves: (o0, o1) for k=0..31 and (o2, o3) for k=32..63!
[[maybe_unused]] __device__ __forceinline__ void transpose_4x4_u32_c4(uint4 w, uint32_t c,
                                                     uint32_t& o0, uint32_t& o1,
                                                     uint32_t& o2, uint32_t& o3) {
    constexpr uint32_t mask = 0xffffffffu;
    const uint32_t s0 = __shfl_xor_sync(mask, (c & 1u) ? w.x : w.y, 1);
    const uint32_t s1 = __shfl_xor_sync(mask, (c & 1u) ? w.z : w.w, 1);
    const uint32_t p0 = (c & 1u) ? s0 : w.x;
    const uint32_t p1 = (c & 1u) ? w.y : s0;
    const uint32_t p2 = (c & 1u) ? s1 : w.z;
    const uint32_t p3 = (c & 1u) ? w.w : s1;
    const uint32_t q0 = __shfl_xor_sync(mask, (c & 2u) ? p0 : p2, 2);
    const uint32_t q1 = __shfl_xor_sync(mask, (c & 2u) ? p1 : p3, 2);
    o0 = (c & 2u) ? q0 : p0;
    o1 = (c & 2u) ? q1 : p1;
    o2 = (c & 2u) ? p2 : q0;
    o3 = (c & 2u) ? p3 : q1;
}


// One or two tiles per CTA: hc.up + silu(x/4) + pre_gated_mix.
// HalfTile=true (large Blackwell only): one 8-dim tile per CTA (256 CTAs); MMA rows 8..15 are zero,
// so every hidden dim sees the same arithmetic as the 16-dim tiles (bit-identical output).
template <bool StreamHints, bool PdlV2, bool WaveAlign = false, bool HalfTile = false>
__global__ void __launch_bounds__(128)
hc_up_silu_mix_4sk_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                                 const float* __restrict__ up_scales,
                                 const float* __restrict__ partial,
                                 const float* __restrict__ xn,
                                 float* __restrict__ mixed,
                                 uint16_t* __restrict__ mixed_f16,
                                 uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // 2-stage register double buffer over 16-row tiles: a tile's 2 x 256 FP8 weight rows per
    // lane group (8 x uint4) are issued one stage ahead. Weights are static, so the first
    // tile is issued before pdl_wait() and the Split-K reduce, and tile t+1 before tile t's MMAs.
    // A compile-time trip count eliminates the second register stage on the 128-CTA grid.
    constexpr uint32_t kTiles = (WaveAlign || HalfTile) ? 1u : 2u;
    constexpr uint32_t kTileRows = HalfTile ? 8u : 16u;
    const uint32_t t_beg = blockIdx.x * kTiles;
    const uint32_t t_end = t_beg + kTiles;
    struct HcUpStage { uint4 w0[4], w1[4]; };
    const auto load_tile = [&](uint32_t tile_idx, HcUpStage& st) {
        const uint32_t r0 = warp * kHidden + tile_idx * kTileRows + g;
        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo + c * 16u;
        const uint8_t* w_r1 = w_r0 + 8u * kLo;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            st.w0[i] = ld_w_u4<StreamHints>(w_r0 + i * 64u, pol);
            if constexpr (HalfTile) {
                st.w1[i] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                st.w1[i] = ld_w_u4<StreamHints>(w_r1 + i * 64u, pol);
            }
        }
    };
    HcUpStage cur;
    load_tile(t_beg, cur);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* partial_coh = PdlV2 ? pdl_coherent(partial) : partial;
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    // 1. Vectorized float4 (LDG.128) + STS.64 Split-K reduce + silu(x/4) -> FP16 ONCE per CTA.
    alignas(16) __shared__ uint16_t s_lo[8][264];
    auto silu_clamped = [](float sum) -> float {
        const float v = sum * 0.25f;
        const float y = v / (1.0f + __expf(-v));
        return fminf(fmaxf(y, -65504.0f), 65504.0f);
    };
#pragma unroll
    for (uint32_t idx = tid; idx < 8u * (kLo >> 2); idx += 128u) {
        const uint32_t b = idx >> 6;
        const uint32_t k4 = (idx & 63u) << 2;
        if (b < batch) {
            const float* p0p = &partial_coh[(static_cast<size_t>(0) * batch + b) * kLo + k4];
            const float* p1p = &partial_coh[(static_cast<size_t>(1) * batch + b) * kLo + k4];
            const float* p2p = &partial_coh[(static_cast<size_t>(2) * batch + b) * kLo + k4];
            const float* p3p = &partial_coh[(static_cast<size_t>(3) * batch + b) * kLo + k4];
            const float4 p0 = PdlV2 ? ld_coherent_f4(p0p) : *reinterpret_cast<const float4*>(p0p);
            const float4 p1 = PdlV2 ? ld_coherent_f4(p1p) : *reinterpret_cast<const float4*>(p1p);
            const float4 p2 = PdlV2 ? ld_coherent_f4(p2p) : *reinterpret_cast<const float4*>(p2p);
            const float4 p3 = PdlV2 ? ld_coherent_f4(p3p) : *reinterpret_cast<const float4*>(p3p);
            const __half2 h01 = __floats2half2_rn(silu_clamped(p0.x + p1.x + p2.x + p3.x),
                                                  silu_clamped(p0.y + p1.y + p2.y + p3.y));
            const __half2 h23 = __floats2half2_rn(silu_clamped(p0.z + p1.z + p2.z + p3.z),
                                                  silu_clamped(p0.w + p1.w + p2.w + p3.w));
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        } else {
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    __shared__ float s_mix[4][kTileRows][9];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };

    // 2. WaveAlign=true: one 16-row tile per CTA (128 CTAs).
    //    WaveAlign=false: legacy 2 consecutive 16-row tiles per CTA (64 CTAs).
    for (uint32_t tile_idx = t_beg; tile_idx < t_end; ++tile_idx) {
        const uint32_t d_tile = tile_idx * kTileRows;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        // Stage 2: issue the next tile's weight loads before consuming the current tile.
        HcUpStage nxt = cur;
        if (tile_idx + 1u < t_end) load_tile(tile_idx + 1u, nxt);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
            const uint4 w0 = cur.w0[k0 >> 6];
            const uint4 w1 = cur.w1[k0 >> 6];
            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k0 + c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
                xv1.z, xv1.w);
        }

        if constexpr (HalfTile) {
            (void) d1;
            (void) r1;
            const float sc0 = up_scales[r0];
            if (col0 < batch) {
                const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                s_mix[warp][g][col0] = x0 * sig(d[0] * sc0);
            }
            if (col1 < batch) {
                const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                s_mix[warp][g][col1] = x0 * sig(d[1] * sc0);
            }
            __syncthreads();
            if (warp == 0) {
                if (col0 < batch) {
                    const float m0 = 0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                    mixed[static_cast<size_t>(col0) * kHidden + d0] = m0;
                    if (mixed_f16 != nullptr) mixed_f16[static_cast<size_t>(col0) * kHidden + d0] = f32_to_f16_clamped(m0);
                }
                if (col1 < batch) {
                    const float m0 = 0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                    mixed[static_cast<size_t>(col1) * kHidden + d0] = m0;
                    if (mixed_f16 != nullptr) mixed_f16[static_cast<size_t>(col1) * kHidden + d0] = f32_to_f16_clamped(m0);
                }
            }
        } else {
            const float sc0 = up_scales[r0];
            const float sc1 = up_scales[r1];
            if (col0 < batch) {
                const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
                s_mix[warp][g][col0] = x0 * sig(d[0] * sc0);
                s_mix[warp][g + 8u][col0] = x1 * sig(d[2] * sc1);
            }
            if (col1 < batch) {
                const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
                s_mix[warp][g][col1] = x0 * sig(d[1] * sc0);
                s_mix[warp][g + 8u][col1] = x1 * sig(d[3] * sc1);
            }
            __syncthreads();

            if (warp == 0) {
                if (col0 < batch) {
                    const float m0 = 0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                    const float m1 = 0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
                    mixed[static_cast<size_t>(col0) * kHidden + d0] = m0;
                    mixed[static_cast<size_t>(col0) * kHidden + d1] = m1;
                    if (mixed_f16 != nullptr) {
                        mixed_f16[static_cast<size_t>(col0) * kHidden + d0] = f32_to_f16_clamped(m0);
                        mixed_f16[static_cast<size_t>(col0) * kHidden + d1] = f32_to_f16_clamped(m1);
                    }
                }
                if (col1 < batch) {
                    const float m0 = 0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                    const float m1 = 0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
                    mixed[static_cast<size_t>(col1) * kHidden + d0] = m0;
                    mixed[static_cast<size_t>(col1) * kHidden + d1] = m1;
                    if (mixed_f16 != nullptr) {
                        mixed_f16[static_cast<size_t>(col1) * kHidden + d0] = f32_to_f16_clamped(m0);
                        mixed_f16[static_cast<size_t>(col1) * kHidden + d1] = f32_to_f16_clamped(m1);
                    }
                }
            }
        }
        if (tile_idx + 1u < t_end) __syncthreads();
        cur = nxt;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}


std::atomic<int> g_q6_fuse_inputs_override{-1};
std::atomic<int> g_pdl_v2_override{-1};

// Device attributes are immutable. Publish only the derived hint, shared by
// model loading and decode threads. No property queries during graph capture.
std::atomic<uint64_t> g_large_blackwell_devices{0};

}  // namespace

void cache_decode_grid_hint() {
    int dev = 0, sm_count = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    if (detail::current_device_cc() >= 120 &&
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count >= 128) {
        // A single visible GPU needs no cudaGetDevice calls during decode.
        int count = 0;
        const bool single = cudaGetDeviceCount(&count) == cudaSuccess && count == 1;
        g_large_blackwell_devices.fetch_or(single ? UINT64_MAX : (1ull << dev), std::memory_order_relaxed);
    }
}

bool large_blackwell_decode() {
    const uint64_t devices = g_large_blackwell_devices.load(std::memory_order_relaxed);
    if (devices == 0) return false;
    if (devices == UINT64_MAX) return true;
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && (devices & (1ull << dev)) != 0;
}

bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4(w.as_nvfp4(), x_dev, y_dev, stream, err);
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    if (!q6_internal::try_launch_bp_warp(w, x_dev, y_dev, grid, block, cs)) {
        gemv_q6_warp_kernel<<<grid, block, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   const uint16_t* x_f16_dev) {
    if (batch == 0) return true;
    if (w.bf16_ref != nullptr) {
        return gemv_bf16_batch(w.bf16_ref, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4_batch(w.as_nvfp4(), x_dev, y_dev, batch, stream, err);
    }
    if (batch == 1) return gemv_q6(w, x_dev, y_dev, stream, err);
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_batch requires cols % 1024 == 0";
        return false;
    }
    if (detail::sm61_device()) {
        return detail::gemv_q6_batch_sm61(w, x_dev, y_dev, batch, stream, err);
    }
    const bool is_bp = q6_is_bitplane(w);
    const bool use_pdl_v2 = pdl_v2_enabled();
    const bool half_tile_rows = !is_bp && w.rows >= 1024u && w.rows <= 2048u && large_blackwell_decode();
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * w.cols) : nullptr;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else if (is_bp) {
            bool launched = false;
            if (!q6_internal::try_launch_bp_batch8(w, xb, yb, b, cs, err, launched)) {
                return false;
            }
        } else if (w.cols >= 1024u) {
            // gdn_out / qsa_o ([2048, 4096]): 16-row tiles give 128 CTAs, leaving 42 of 170 SMs idle.
            // On large Blackwell use 8-row tiles (256 CTAs); per-row arithmetic is unchanged.
            const bool half_tile = half_tile_rows && w.cols >= 4096u;
            const uint32_t grid = half_tile ? (w.rows + 7u) / 8u : (w.rows + 15u) / 16u;
            auto launch_small = [&](auto xf16_tag, auto pdl_tag) -> bool {
                constexpr bool XF16 = decltype(xf16_tag)::value;
                constexpr bool PDL = decltype(pdl_tag)::value;
                const auto kernel = half_tile ? gemv_q6_tc_batch8_small_kernel<XF16, false, PDL, true>
                                              : gemv_q6_tc_batch8_small_kernel<XF16, false, PDL, false>;
                return ::extensa::pdl_launch("gemv_q6_batch", err, kernel,
                                             dim3(grid), dim3(128u), 0, cs,
                                             w.blocks, w.row_scales, xb, xf16_b, yb, b, w.rows, w.cols);
            };
            const bool xf = (xf16_b != nullptr);
            bool ok = false;
            if (xf) {
                ok = use_pdl_v2 ? launch_small(std::true_type{}, std::true_type{})
                                : launch_small(std::true_type{}, std::false_type{});
            } else {
                ok = use_pdl_v2 ? launch_small(std::false_type{}, std::true_type{})
                                : launch_small(std::false_type{}, std::false_type{});
            }
            if (!ok) return false;
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_q6_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_q6_batch launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        off += b;
    }
    return true;
}

bool gemv_q6_gdn_inputs_fused(const Q6Matrix& w_qkv,
                              const Q6Matrix& w_z,
                              const uint16_t* w_in_a_bf16,
                              const uint16_t* w_in_b_bf16,
                              uint32_t ab_rows,
                              const float* x_dev,
                              float* y_qkv_dev,
                              float* y_z_dev,
                              float* y_a_dev,
                              float* y_b_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev) {
    if (batch == 0u) return true;
    const uint32_t cols = w_qkv.cols;
    if (w_z.cols != cols || (cols & 1023u) != 0u || ab_rows == 0u) {
        err = "gemv_q6_gdn_inputs_fused: invalid dimensions";
        return false;
    }
    const bool can_fuse = q6_fuse_inputs_enabled() && !detail::sm61_device() &&
                          w_qkv.bf16_ref == nullptr && w_z.bf16_ref == nullptr &&
                          !w_qkv.is_nvfp4() && !w_z.is_nvfp4() &&
                          !q6_is_bitplane(w_qkv) && !q6_is_bitplane(w_z) &&
                          w_in_a_bf16 != nullptr && w_in_b_bf16 != nullptr;
    if (!can_fuse) {
        if (!gemv_q6_batch(w_qkv, x_dev, y_qkv_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_z, x_dev, y_z_dev, batch, stream, err, x_f16_dev)) return false;
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_bf16_pair_batch(w_in_a_bf16, w_in_b_bf16,
                                      x_dev + static_cast<size_t>(off) * cols,
                                      y_a_dev + static_cast<size_t>(off) * ab_rows,
                                      y_b_dev + static_cast<size_t>(off) * ab_rows,
                                      b, ab_rows, cols, stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t qkv_ctas = (w_qkv.rows + 15u) / 16u;
    const uint32_t z_ctas = (w_z.rows + 15u) / 16u;
    const uint32_t a_ctas = (ab_rows + 3u) / 4u;
    const uint32_t total_grid = qkv_ctas + z_ctas + 2u * a_ctas;
    const bool use_pdl_v2 = pdl_v2_enabled();

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * cols) : nullptr;
        float* yqkv_b = y_qkv_dev + static_cast<size_t>(off) * w_qkv.rows;
        float* yz_b = y_z_dev + static_cast<size_t>(off) * w_z.rows;
        float* ya_b = y_a_dev + static_cast<size_t>(off) * ab_rows;
        float* yb_b = y_b_dev + static_cast<size_t>(off) * ab_rows;
        auto launch = [&](auto xf_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            return ::extensa::pdl_launch("gemv_q6_gdn_inputs_fused", err,
                                         gemv_q6_gdn_inputs_fused_kernel<XF, false, PDL>,
                                         dim3(total_grid), dim3(128u), 0, cs,
                                         w_qkv.blocks, w_qkv.row_scales, w_qkv.rows, qkv_ctas,
                                         w_z.blocks, w_z.row_scales, w_z.rows, z_ctas,
                                         w_in_a_bf16, w_in_b_bf16, ab_rows, a_ctas,
                                         xb, xf16_b, yqkv_b, yz_b, ya_b, yb_b, b, cols);
        };
        const bool xf = (xf16_b != nullptr);
        bool ok = false;
        if (xf) {
            ok = use_pdl_v2 ? launch(std::true_type{}, std::true_type{})
                            : launch(std::true_type{}, std::false_type{});
        } else {
            ok = use_pdl_v2 ? launch(std::false_type{}, std::true_type{})
                            : launch(std::false_type{}, std::false_type{});
        }
        if (!ok) return false;
    }
    return true;
}

bool gemv_q6_qsa_inputs_fused(const Q6Matrix& w_q,
                              const Q6Matrix& w_k,
                              const Q6Matrix& w_v,
                              const Q6Matrix& w_idx,
                              const float* x_dev,
                              float* y_q_dev,
                              float* y_k_dev,
                              float* y_v_dev,
                              float* y_idx_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev) {
    if (batch == 0u) return true;
    const uint32_t cols = w_q.cols;
    if (w_k.cols != cols || w_v.cols != cols || w_idx.cols != cols || (cols & 1023u) != 0u) {
        err = "gemv_q6_qsa_inputs_fused: invalid dimensions";
        return false;
    }
    const bool can_fuse = q6_fuse_inputs_enabled() && !detail::sm61_device() &&
                          w_q.bf16_ref == nullptr && w_k.bf16_ref == nullptr &&
                          w_v.bf16_ref == nullptr && w_idx.bf16_ref == nullptr &&
                          !w_q.is_nvfp4() && !w_k.is_nvfp4() && !w_v.is_nvfp4() && !w_idx.is_nvfp4() &&
                          !q6_is_bitplane(w_q) && !q6_is_bitplane(w_k) && !q6_is_bitplane(w_v) && !q6_is_bitplane(w_idx);
    if (!can_fuse) {
        if (!gemv_q6_batch(w_q, x_dev, y_q_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_k, x_dev, y_k_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_v, x_dev, y_v_dev, batch, stream, err, x_f16_dev)) return false;
        return gemv_q6_batch(w_idx, x_dev, y_idx_dev, batch, stream, err, x_f16_dev);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t c_q = (w_q.rows + 15u) / 16u;
    const uint32_t c_qk = c_q + (w_k.rows + 15u) / 16u;
    const uint32_t c_qkv = c_qk + (w_v.rows + 15u) / 16u;
    const uint32_t total_grid = c_qkv + (w_idx.rows + 15u) / 16u;
    const bool use_pdl_v2 = pdl_v2_enabled();

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * cols) : nullptr;
        float* yq_b = y_q_dev + static_cast<size_t>(off) * w_q.rows;
        float* yk_b = y_k_dev + static_cast<size_t>(off) * w_k.rows;
        float* yv_b = y_v_dev + static_cast<size_t>(off) * w_v.rows;
        float* yidx_b = y_idx_dev + static_cast<size_t>(off) * w_idx.rows;
        auto launch = [&](auto xf_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            return ::extensa::pdl_launch("gemv_q6_qsa_inputs_fused", err,
                                         gemv_q6_qsa_inputs_fused_kernel<XF, false, PDL>,
                                         dim3(total_grid), dim3(128u), 0, cs,
                                         w_q.blocks, w_q.row_scales, w_q.rows, c_q,
                                         w_k.blocks, w_k.row_scales, w_k.rows, c_qk,
                                         w_v.blocks, w_v.row_scales, w_v.rows, c_qkv,
                                         w_idx.blocks, w_idx.row_scales, w_idx.rows,
                                         xb, xf16_b, yq_b, yk_b, yv_b, yidx_b, b, cols);
        };
        const bool xf = (xf16_b != nullptr);
        bool ok = false;
        if (xf) {
            ok = use_pdl_v2 ? launch(std::true_type{}, std::true_type{})
                            : launch(std::true_type{}, std::false_type{});
        } else {
            ok = use_pdl_v2 ? launch(std::false_type{}, std::true_type{})
                            : launch(std::false_type{}, std::false_type{});
        }
        if (!ok) return false;
    }
    return true;
}

bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0 || max_rows == 0) return true;
    if (w.bf16_ref != nullptr || w.blocks == nullptr || w.row_scales == nullptr) {
        err = "gemv_q6_gather_batch requires packed Q6_32 weights (not BF16 reference)";
        return false;
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_gather_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::gemv_q6_gather_batch_sm61(w, row_ids_dev, n_rows_dev, max_rows, x_dev, y_dev, batch, cs, err);
    }
    const bool is_bp = q6_is_bitplane(w);
    const uint32_t grid = (max_rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * max_rows;
        if (is_bp) {
            bool launched = false;
            if (!q6_internal::try_launch_bp_gather(w, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, cs, err, launched)) {
                return false;
            }
        } else if (!::extensa::pdl_launch("gemv_q6_gather_batch", err, gemv_q6_tc_batch8_gather_kernel,
                                          dim3(grid), dim3(128u), 0, cs,
                                          w.blocks, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols)) {
            return false;
        }
        off += b;
    }
    return true;
}

bool q6_fuse_inputs_enabled() {
    const int ov = g_q6_fuse_inputs_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return true;
}

void q6_fuse_inputs_set_override(int mode) {
    g_q6_fuse_inputs_override.store(mode, std::memory_order_relaxed);
}

bool pdl_v2_enabled() {
    if (!::extensa::pdl_enabled()) return false;
    const int ov = g_pdl_v2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return current_device_cc() >= 120;
}

void pdl_v2_set_override(int mode) {
    g_pdl_v2_override.store(mode, std::memory_order_relaxed);
}


bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16,
                                float* inject_out_dev,
                                uint16_t* mixed_f16_dev) {
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_q6_fp8_batch: invalid dimensions or batch";
        return false;
    }
    if (down.bf16_ref != nullptr || up.bf16_ref != nullptr ||
        (!down.is_nvfp4() && (down.blocks == nullptr || down.row_scales == nullptr)) ||
        (!up.is_nvfp4() && !up.is_q6_256() && (up.data == nullptr || up.row_scales == nullptr))) {
        err = "hc_read_fused_q6_fp8_batch requires packed weights (not BF16 reference)";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device() && !down.is_nvfp4() && !up.is_nvfp4() && !up.is_q6_256()) {
        if (!detail::hc_read_fused_q6_fp8_batch_sm61(
                down, up, xn_dev, partial_dev, mixed_dev, batch, cs, err, block_inject_bf16, inject_out_dev)) {
            return false;
        }
        if (mixed_f16_dev != nullptr) {
            launch_f32_to_f16_vec(mixed_dev, mixed_f16_dev, batch * 2048u, cs);
        }
        return true;
    }
    const bool use_pdl_v2 = pdl_v2_enabled();
    if (down.is_nvfp4()) {
        if (!detail::launch_hc_down_splitk_nvfp4(
                down.as_nvfp4(), xn_dev, partial_dev, batch, cs, err, block_inject_bf16, inject_out_dev, use_pdl_v2)) {
            return false;
        }
    } else {
        // Large Blackwell: 8-row tiles -> 128 Q6 CTAs (+4 inject) instead of 64 (+4) on 170 SMs.
        const bool half_tile = large_blackwell_decode();
        const uint32_t q6_ctas = half_tile ? 128u : 64u;
        const uint32_t grid_down = q6_ctas + ((block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 4u : 0u);
        if (use_pdl_v2) {
            const auto kernel = half_tile ? hc_down_splitk_q6_tc_kernel<false, true, 4u, true>
                                          : hc_down_splitk_q6_tc_kernel<false, true, 4u, false>;
            if (!::extensa::pdl_launch("hc_down_splitk_q6", err, kernel,
                                       dim3(grid_down), dim3(128u), 0, cs,
                                       down.blocks, down.row_scales, xn_dev, partial_dev, batch,
                                       block_inject_bf16, inject_out_dev)) {
                return false;
            }
        } else {
            const auto kernel = half_tile ? hc_down_splitk_q6_tc_kernel<false, false, 4u, true>
                                          : hc_down_splitk_q6_tc_kernel<false, false, 4u, false>;
            kernel<<<grid_down, 128u, 0, cs>>>(
                down.blocks, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("hc_down_splitk_q6 launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
    }
    if (up.is_nvfp4()) {
        return detail::launch_hc_up_silu_mix_4sk_nvfp4(
            up.as_nvfp4(), partial_dev, xn_dev, mixed_dev, batch, cs, err, mixed_f16_dev, use_pdl_v2);
    }
    if (up.is_q6_256()) {
        if (!detail::launch_hc_up_silu_mix_4sk_q6_256(up, partial_dev, xn_dev, mixed_dev, batch, cs, err)) return false;
        if (mixed_f16_dev != nullptr) launch_f32_to_f16_vec(mixed_dev, mixed_f16_dev, batch * 2048u, cs);
        return true;
    }
    // Large Blackwell: one 8-dim tile per CTA (256 CTAs over 170 SMs); otherwise 2 x 16-dim tiles (64 CTAs).
    const bool half_tile = large_blackwell_decode();
    const uint32_t grid_up = half_tile ? 256u : 64u;
    if (use_pdl_v2) {
        const auto kernel = half_tile ? hc_up_silu_mix_4sk_fp8_tc_kernel<false, true, true, true>
                                      : hc_up_silu_mix_4sk_fp8_tc_kernel<false, true, false, false>;
        return ::extensa::pdl_launch("hc_up_silu_mix_4sk", err, kernel, dim3(grid_up), dim3(128u), 0, cs,
                                     up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch);
    }
    const auto kernel = half_tile ? hc_up_silu_mix_4sk_fp8_tc_kernel<false, false, true, true>
                                  : hc_up_silu_mix_4sk_fp8_tc_kernel<false, false, false, false>;
    kernel<<<grid_up, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_4sk launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool convert_f32_to_f16(const float* src_dev,
                        uint16_t* dst_dev,
                        uint32_t n,
                        void* stream,
                        std::string& err) {
    if (n == 0u) return true;
    if (src_dev == nullptr || dst_dev == nullptr) {
        err = "convert_f32_to_f16: null pointer";
        return false;
    }
    detail::launch_f32_to_f16_vec(src_dev, dst_dev, n, static_cast<cudaStream_t>(stream));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("convert_f32_to_f16 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
