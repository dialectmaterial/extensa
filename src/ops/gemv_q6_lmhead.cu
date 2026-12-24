// Module: Q6_32 bitplane (hi4/lo2) registry and lm_head argmax, top-K, and greedy screened kernels.
// Siblings: gemv_q6.cu (dense/GDN/QSA/HC); shared header: gemv_q6_internal.cuh.
// Entry points: q6_repack_bitplane_inplace, q6_is_bitplane{,_hi4}, q6_{unregister_bitplane,clear_bitplane_registry},
//   screened_lmhead_enabled, gemv_q6_lmhead_{screen_scratch_bytes,screened_argmax_batch,argmax_batch,topk_batch}.
// Internal: owns sole g_q6_bp_entries registry + q6_internal::try_launch_bp_{warp,batch8,gather}.
// Targets: sm_75+ bit-exact greedy T==0 screening & persistent T>0 top-K (PDL v2 on sm_120a; sm_61 fallback).

#include "gemv_q6_internal.cuh"
#include "extensa/ops/l2.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace extensa::ops {
using namespace detail;
using q6_internal::mma_q6_chunk16;

namespace {

// Zero-loop 16-rows/CTA 4-warp Split-K fused Q6_32 lm_head + exact argmax:
// Identical inner loop & occupancy to gemv_q6_tc_batch8_small_kernel, except warp 0 reduces its 16 rows
// via 3 warp shuffles and writes 1 uint64_t order key per batch column (16x less DRAM traffic than FP32 logits!).
__global__ void __launch_bounds__(128)
gemv_q6_lmhead_argmax_tile16_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ x,
                                    uint64_t* __restrict__ cta_best,
                                    uint32_t batch,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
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
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        uint64_t best0 = 0ull;
        uint64_t best1 = 0ull;
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch) {
                best0 = q6_lmhead_order_key(
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0);
            }
            if (col1 < batch) {
                best1 = q6_lmhead_order_key(
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0);
            }
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1);
                if (k > best0) best0 = k;
            }
            if (col1 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1);
                if (k > best1) best1 = k;
            }
        }
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_argmax_finalize_kernel(const uint64_t* __restrict__ cta_best,
                                      uint32_t num_ctas,
                                      int32_t* __restrict__ out_ids) {
    ::extensa::pdl_wait();
    const uint64_t* cta_best_c = pdl_coherent(cta_best);
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t* row = cta_best_c + static_cast<size_t>(b) * num_ctas;
    uint64_t best = 0ull;
    for (uint32_t i = tid; i < num_ctas; i += 256u) {
        const uint64_t k = row[i];
        if (k > best) best = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off, 32);
        if (o > best) best = o;
    }
    __shared__ uint64_t s_w[8];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = best;
    __syncthreads();
    if (tid < 32u) {
        uint64_t wb = (tid < 8u) ? s_w[tid] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, wb, off, 32);
            if (o > wb) wb = o;
        }
        if (tid == 0u) out_ids[b] = q6_lmhead_key_to_id(wb);
    }
    ::extensa::pdl_trigger();
}

// Two-stage register staging for the persistent top-K kernels (Pipe=true, EXTENSA_LMHEAD_TOPK_PIPE):
// one stage = everything a warp reads from one 1024-col K-block for its two row tiles (r0, r1) and its two
// p-slices (p = warp, warp + 4): 14 x uint2 = 28 registers. Both weight layouts share the shape:
//   Q6Block1024Pod:       a = lo[64],  pr = hi_pair[32], gs[32]
//   Q6 bit-plane (p0/p1): a = hi4[64], pr = lo2_pair[32], gs[32]
// The next stage (next K-block, or block 0 of the next persistent row step) is issued before the current
// stage's MMAs, so its DRAM latency hides behind the MMAs and the top-K epilogue. MMA order is unchanged
// (p = warp then warp + 4; chunk a then b), so results stay bit-exact with Pipe=false.
struct LmheadStage {
    uint2 gs0, gs1;
    uint2 pr0[2], pr1[2];
    uint2 a0[2], a1[2];
    uint2 b0[2], b1[2];
};

struct LmheadMmaQ6 {
    __device__ __forceinline__ void operator()(float (&d)[4], uint2 a0, uint32_t pr0, __half2 sc0,
                                               uint2 a1, uint32_t pr1, __half2 sc1, uint4 xv0, uint4 xv1) const {
        mma_q6_chunk16(d, a0, pr0, sc0, a1, pr1, sc1, xv0, xv1);
    }
};

template <bool StreamHints>
__device__ __forceinline__ void lmhead_load_stage(LmheadStage& s,
                                                  const uint8_t* gs0, const uint8_t* gs1,
                                                  const uint2* a0, const uint2* a1,
                                                  const uint2* pr0, const uint2* pr1,
                                                  uint32_t warp, uint32_t c, uint64_t pol) {
    s.gs0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(gs0) + c, pol);
    s.gs1 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(gs1) + c, pol);
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t p = warp + 4u * i;
        s.pr0[i] = ld_w_u2<StreamHints>(pr0 + p * 4u + c, pol);
        s.pr1[i] = ld_w_u2<StreamHints>(pr1 + p * 4u + c, pol);
        s.a0[i] = ld_w_u2<StreamHints>(a0 + p * 8u + c, pol);
        s.a1[i] = ld_w_u2<StreamHints>(a1 + p * 8u + c, pol);
        s.b0[i] = ld_w_u2<StreamHints>(a0 + p * 8u + 4u + c, pol);
        s.b1[i] = ld_w_u2<StreamHints>(a1 + p * 8u + 4u + c, pol);
    }
}

template <class Mma, bool PdlV2>
__device__ __forceinline__ void lmhead_stage_mma(float (&d)[4], const LmheadStage& s,
                                                 const uint16_t* __restrict__ xf16,
                                                 uint32_t warp, uint32_t g, uint32_t c,
                                                 uint32_t batch, uint32_t cols, uint32_t blk) {
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t p = warp + 4u * i;
        const uint32_t src_lane = (g << 2) | (p >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? s.gs0.y : s.gs0.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? s.gs1.y : s.gs1.x, src_lane);
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) {
                const uint16_t* xp = xf16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + h * 64u + c * 16u;
                xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
            }
            const uint32_t sh = (2u * h + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            if (h == 0u) {
                Mma{}(d, s.a0[i], s.pr0[i].x, sc0, s.a1[i], s.pr1[i].x, sc1, xv0, xv1);
            } else {
                Mma{}(d, s.b0[i], s.pr0[i].y, sc0, s.b1[i], s.pr1[i].y, sc1, xv0, xv1);
            }
        }
    }
}

// Next stage coordinates for the flattened (row step, K-block) pipeline: the next K-block of the same rows,
// else block 0 of the next persistent step, else (last stage of this CTA) a harmless reload of the current block.
__device__ __forceinline__ void lmhead_next_stage_coords(uint32_t blk, uint32_t nblk, uint32_t step, uint32_t my_steps,
                                                         uint32_t row0, uint32_t row_stride, uint32_t g, uint32_t rows,
                                                         uint32_t r0_s, uint32_t r1_s,
                                                         uint32_t& n_r0, uint32_t& n_r1, uint32_t& n_blk) {
    n_r0 = r0_s;
    n_r1 = r1_s;
    n_blk = blk + 1u;
    if (n_blk == nblk) {
        n_blk = blk;
        if (step + 1u < my_steps) {
            const uint32_t nrow0 = row0 + row_stride;
            n_r0 = min(nrow0 + g, rows - 1u);
            n_r1 = min(nrow0 + g + 8u, rows - 1u);
            n_blk = 0u;
        }
    }
}

// Persistent 4-warp Split-K fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64):
// Exact 16-rows/CTA 4-warp Split-K DRAM burst pattern + ballot-filtered warp-0-only candidate collection (8 KB smem)!
template <bool StreamHints, bool PdlV2, bool Pipe>
__global__ void __launch_bounds__(128, 4)
gemv_q6_lmhead_topk_persistent_kernel(const uint8_t* __restrict__ blocks,
                                      const float* __restrict__ r_scales,
                                      const uint16_t* __restrict__ x_f16,
                                      uint64_t* __restrict__ cta_topk,
                                      uint32_t batch,
                                      uint32_t top_k,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_stride = gridDim.x * 16u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;

    // Pipe prologue: stage 0 reads only static weights, so it is issued before the PDL wait on x_f16.
    LmheadStage stage{};
    if constexpr (Pipe) {
        if (my_steps > 0u) {
            const auto* sb0 = reinterpret_cast<const Q6Block1024Pod*>(
                blocks + static_cast<size_t>(min(start_row + g, rows - 1u)) * nblk * 800ull);
            const auto* sb1 = reinterpret_cast<const Q6Block1024Pod*>(
                blocks + static_cast<size_t>(min(start_row + g + 8u, rows - 1u)) * nblk * 800ull);
            lmhead_load_stage<StreamHints>(stage, sb0->gs, sb1->gs, sb0->lo, sb1->lo, sb0->hi_pair, sb1->hi_pair,
                                           warp, c, pol);
        }
    }

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    __syncthreads();

    // Bitmask of the 8 lanes in warp 0 sharing the same `c` (lanes c, c+4, c+8, c+12, c+16, c+20, c+24, c+28)
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
        const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (Pipe) {
            for (uint32_t blk = 0; blk < nblk; ++blk) {
                uint32_t n_r0, n_r1, n_blk;
                lmhead_next_stage_coords(blk, nblk, step, my_steps, row0, row_stride, g, rows, r0_s, r1_s,
                                         n_r0, n_r1, n_blk);
                const auto* nb0 = reinterpret_cast<const Q6Block1024Pod*>(
                    blocks + (static_cast<size_t>(n_r0) * nblk + n_blk) * 800ull);
                const auto* nb1 = reinterpret_cast<const Q6Block1024Pod*>(
                    blocks + (static_cast<size_t>(n_r1) * nblk + n_blk) * 800ull);
                LmheadStage next;
                lmhead_load_stage<StreamHints>(next, nb0->gs, nb1->gs, nb0->lo, nb1->lo, nb0->hi_pair, nb1->hi_pair,
                                               warp, c, pol);
                lmhead_stage_mma<LmheadMmaQ6, PdlV2>(d, stage, xf16_coh, warp, g, c, batch, cols, blk);
                stage = next;
            }
        } else {
            for (uint32_t blk = 0; blk < nblk; ++blk) {
                const Q6Block1024Pod* bp0 = blk_r0 + blk;
                const Q6Block1024Pod* bp1 = blk_r1 + blk;
                const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
                const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

                for (uint32_t p = warp; p < 8u; p += 4u) {
                    const uint32_t src_lane = (g << 2) | (p >> 1);
                    const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                    const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                    const uint2 hi0_ab = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
                    const uint2 hi1_ab = ld_w_u2<StreamHints>(bp1->hi_pair + p * 4u + c, pol);
                    const uint2 lo0_a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
                    const uint2 lo1_a = ld_w_u2<StreamHints>(bp1->lo + p * 8u + c, pol);
                    const uint2 lo0_b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
                    const uint2 lo1_b = ld_w_u2<StreamHints>(bp1->lo + p * 8u + 4u + c, pol);

                    {
                        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                        if (g < batch) {
                            const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u;
                            xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                            xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                        }
                        const uint32_t sh = (c >> 1) * 8u;
                        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                        mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                    }
                    {
                        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                        if (g < batch) {
                            const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u;
                            xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                            xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                        }
                        const uint32_t sh = (2u + (c >> 1)) * 8u;
                        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                        mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                    }
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1);
                    p11 = (k11 > th1);
                }
            }

            // Fast ballot-filtered append (zero atomics! zero writes when no row beats threshold!)
            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        // Compact only when any column reaches >= 112 (at most 16 added per step -> <= 128 guaranteed!)
        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_topk_finalize_kernel(const uint64_t* __restrict__ cta_topk,
                                    uint32_t num_ctas,
                                    uint32_t top_k,
                                    int32_t* __restrict__ out_ids,
                                    float* __restrict__ out_vals) {
    ::extensa::pdl_wait();
    const uint64_t* cta_topk_c = pdl_coherent(cta_topk);
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t total = num_ctas * top_k;
    const uint64_t* in = cta_topk_c + static_cast<size_t>(b) * total;

    __shared__ uint64_t s_buf[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_thresh;

    s_buf[tid] = (tid < total) ? ld_coherent_u64(&in[tid]) : 0ull;
    __syncthreads();
    if (tid < 128u) {
        // Inline 256-elem bitonic sort (all 256 threads must participate in __syncthreads!)
    }
    for (uint32_t k_len = 2u; k_len <= 256u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 128u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const bool desc = ((lo & k_len) == 0u);
                const uint64_t a = s_buf[lo];
                const uint64_t bv = s_buf[hi];
                if (desc ? (a < bv) : (a > bv)) {
                    s_buf[lo] = bv;
                    s_buf[hi] = a;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0u) {
        const uint32_t nc = (total < top_k) ? total : top_k;
        s_cnt = nc;
        s_thresh = (nc >= top_k) ? s_buf[top_k - 1u] : 0ull;
    }
    __syncthreads();

    for (uint32_t base = 256u; base < total; base += 192u) {
        const uint64_t th = s_thresh;
        if (tid < 192u && (base + tid) < total) {
            const uint64_t k = ld_coherent_u64(&in[base + tid]);
            if (k > th) {
                s_buf[atomicAdd(&s_cnt, 1u)] = k;
            }
        }
        __syncthreads();
        const uint32_t cnt = s_cnt;
        if (cnt > top_k) {
            if (tid >= cnt) s_buf[tid] = 0ull;
            __syncthreads();
            for (uint32_t k_len = 2u; k_len <= 256u; k_len <<= 1) {
                for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
                    if (tid < 128u) {
                        const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                        const uint32_t hi = lo | j_step;
                        const bool desc = ((lo & k_len) == 0u);
                        const uint64_t a = s_buf[lo];
                        const uint64_t bv = s_buf[hi];
                        if (desc ? (a < bv) : (a > bv)) {
                            s_buf[lo] = bv;
                            s_buf[hi] = a;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) {
                s_cnt = top_k;
                s_thresh = s_buf[top_k - 1u];
            }
            __syncthreads();
        }
    }

    if (tid < top_k) {
        const uint64_t k = s_buf[tid];
        out_ids[static_cast<size_t>(b) * top_k + tid] = q6_lmhead_key_to_id(k);
        out_vals[static_cast<size_t>(b) * top_k + tid] = q6_lmhead_key_to_f32(k);
    }
    ::extensa::pdl_trigger();
}

// =============================================================================
// Phase 9A: Zero-Extra-VRAM Split-Plane Q6_32 & Bit-Exact Screened lm_head
// =============================================================================
// Repacks Q6Block1024Pod (800 B/blk) in-place into two contiguous planes (EXACT same 800 B/blk!):
//   Plane 0 (68%): rows * nblk * 544 B = Q6ScreenBlock1024Pod { uint2 hi4[64]; uint8_t gs[32]; }
//   Plane 1 (32%): rows * nblk * 256 B = Q6Lo2Block1024Pod    { uint2 lo2_pair[32]; }

struct Q6ScreenBlock1024Pod {
    uint2 hi4[64];   // 512 B: 16 exact 32-B sectors (half2-interleaved bits 5..2)
    uint8_t gs[32];  //  32 B:  1 exact 32-B sector  (32 FP8-E4M3 group scales)
};
static_assert(sizeof(Q6ScreenBlock1024Pod) == 544);

struct Q6Lo2Block1024Pod {
    uint2 lo2_pair[32];  // 256 B: 8 exact 32-B sectors (paired K=64 even/odd bits 1..0)
};
static_assert(sizeof(Q6Lo2Block1024Pod) == 256);

struct Q6BitPlaneEntry {
    const void* blocks{nullptr};
    uint32_t total_rows{0};
    uint32_t cols{0};
};


std::mutex g_q6_bp_mu;
std::vector<Q6BitPlaneEntry> g_q6_bp_entries;

bool lookup_q6_bitplane(const Q6Matrix& w, uint32_t& out_total_rows) {
    if (w.blocks == nullptr || w.bf16_ref != nullptr) return false;
    std::lock_guard<std::mutex> lk(g_q6_bp_mu);
    for (const auto& e : g_q6_bp_entries) {
        if (e.blocks == static_cast<const void*>(w.blocks) && e.cols == w.cols && w.rows <= e.total_rows) {
            out_total_rows = e.total_rows;
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ uint32_t q6_bp_h2_unpack(uint32_t hi4_s, uint32_t lo2_s, __half2 sc) {
    const uint32_t raw = (((hi4_s & 0x000F000Fu) << 2) | (lo2_s & 0x00030003u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ uint32_t q6_hi4_only_h2_unpack(uint32_t hi4_s, __half2 sc) {
    const uint32_t raw = ((hi4_s & 0x000F000Fu) << 2) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ void mma_q6_bp_chunk16(float (&d)[4],
                                                  uint2 hi4_0, uint32_t lo2_0, __half2 sc0,
                                                  uint2 hi4_1, uint32_t lo2_1, __half2 sc1,
                                                  uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.x,       lo2_0,       sc0),
        q6_bp_h2_unpack(hi4_1.x,       lo2_1,       sc1),
        q6_bp_h2_unpack(hi4_0.x >> 4,  lo2_0 >> 2,  sc0),
        q6_bp_h2_unpack(hi4_1.x >> 4,  lo2_1 >> 2,  sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.x >> 8,  lo2_0 >> 4,  sc0),
        q6_bp_h2_unpack(hi4_1.x >> 8,  lo2_1 >> 4,  sc1),
        q6_bp_h2_unpack(hi4_0.x >> 12, lo2_0 >> 6,  sc0),
        q6_bp_h2_unpack(hi4_1.x >> 12, lo2_1 >> 6,  sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.y,       lo2_0 >> 8,  sc0),
        q6_bp_h2_unpack(hi4_1.y,       lo2_1 >> 8,  sc1),
        q6_bp_h2_unpack(hi4_0.y >> 4,  lo2_0 >> 10, sc0),
        q6_bp_h2_unpack(hi4_1.y >> 4,  lo2_1 >> 10, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_bp_h2_unpack(hi4_0.y >> 8,  lo2_0 >> 12, sc0),
        q6_bp_h2_unpack(hi4_1.y >> 8,  lo2_1 >> 12, sc1),
        q6_bp_h2_unpack(hi4_0.y >> 12, lo2_0 >> 14, sc0),
        q6_bp_h2_unpack(hi4_1.y >> 12, lo2_1 >> 14, sc1),
        xv1.z, xv1.w);
}

__device__ __forceinline__ void mma_q6_hi4_chunk16(float (&d)[4],
                                                   uint2 hi4_0, __half2 sc0,
                                                   uint2 hi4_1, __half2 sc1,
                                                   uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.x,       sc0),
        q6_hi4_only_h2_unpack(hi4_1.x,       sc1),
        q6_hi4_only_h2_unpack(hi4_0.x >> 4,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.x >> 4,  sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.x >> 8,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.x >> 8,  sc1),
        q6_hi4_only_h2_unpack(hi4_0.x >> 12, sc0),
        q6_hi4_only_h2_unpack(hi4_1.x >> 12, sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.y,       sc0),
        q6_hi4_only_h2_unpack(hi4_1.y,       sc1),
        q6_hi4_only_h2_unpack(hi4_0.y >> 4,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.y >> 4,  sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_hi4_only_h2_unpack(hi4_0.y >> 8,  sc0),
        q6_hi4_only_h2_unpack(hi4_1.y >> 8,  sc1),
        q6_hi4_only_h2_unpack(hi4_0.y >> 12, sc0),
        q6_hi4_only_h2_unpack(hi4_1.y >> 12, sc1),
        xv1.z, xv1.w);
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up_safe(float v) {
    if (isnan(v) || v > 65504.0f) return 0x7C00u;  // +inf: always survives
    if (v < -65504.0f) {
        const __half h = __float2half_rn(-65504.0f);
        return *reinterpret_cast<const uint16_t*>(&h);
    }
    const __half h = __float2half_ru(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}

// Repack chunk of Q6Block1024Pod -> Q6ScreenBlock1024Pod (hi4+gs) + Q6Lo2Block1024Pod (lo2_pair).
// Grid: (chunk_rows, nblk), Block: 64 threads (1 thread per 16-weight chunk).
__global__ void q6_repack_chunk_kernel(const Q6Block1024Pod* __restrict__ src_blks,
                                       Q6ScreenBlock1024Pod* __restrict__ dst_p0,
                                       Q6Lo2Block1024Pod* __restrict__ dst_p1,
                                       uint32_t chunk_rows,
                                       uint32_t nblk) {
    const uint32_t r = blockIdx.x;
    const uint32_t blk = blockIdx.y;
    if (r >= chunk_rows || blk >= nblk) return;
    const uint32_t chk = threadIdx.x;  // 0..63
    const size_t bidx = static_cast<size_t>(r) * nblk + blk;
    const Q6Block1024Pod* sp = src_blks + bidx;
    Q6ScreenBlock1024Pod* p0 = dst_p0 + bidx;
    Q6Lo2Block1024Pod* p1 = dst_p1 + bidx;

    const uint32_t p = chk >> 3;
    const uint32_t q_half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 lo = sp->lo[chk];
    const uint2 hi_pair = sp->hi_pair[p * 4u + c];
    const uint32_t hi_w = q_half ? hi_pair.y : hi_pair.x;

    uint32_t hi4_x = 0u, hi4_y = 0u, lo2_w = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t ue0 = ((lo.x >> (j * 4u)) & 0xFu) | (((hi_w >> (j * 2u)) & 3u) << 4);
        const uint32_t uo0 = ((lo.x >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (16u + j * 2u)) & 3u) << 4);
        const uint32_t ue1 = ((lo.y >> (j * 4u)) & 0xFu) | (((hi_w >> (8u + j * 2u)) & 3u) << 4);
        const uint32_t uo1 = ((lo.y >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (24u + j * 2u)) & 3u) << 4);
        hi4_x |= (((ue0 >> 2) & 0xFu) << (j * 4u)) | (((uo0 >> 2) & 0xFu) << (16u + j * 4u));
        hi4_y |= (((ue1 >> 2) & 0xFu) << (j * 4u)) | (((uo1 >> 2) & 0xFu) << (16u + j * 4u));
        lo2_w |= ((ue0 & 3u) << (j * 2u)) | ((uo0 & 3u) << (16u + j * 2u)) |
                 ((ue1 & 3u) << (8u + j * 2u)) | ((uo1 & 3u) << (24u + j * 2u));
    }

    p0->hi4[chk] = make_uint2(hi4_x, hi4_y);
    __shared__ uint32_t s_lo2[64];
    s_lo2[chk] = lo2_w;
    __syncthreads();

    if (chk < 32u) {
        p0->gs[chk] = sp->gs[chk];
        const uint32_t p2 = chk >> 2;
        const uint32_t c2 = chk & 3u;
        p1->lo2_pair[chk] = make_uint2(s_lo2[p2 * 8u + c2], s_lo2[p2 * 8u + 4u + c2]);
    }
}

// Single-token bit-plane Q6 GEMV (exact fallback for forward_token / prefill / copy_logits).
__global__ void gemv_q6_bp_warp_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                       const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* row_p0 = p0_base + static_cast<size_t>(row) * nblk;
    const Q6Lo2Block1024Pod* row_p1 = p1_base + static_cast<size_t>(row) * nblk;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto dot4_bp = [](uint32_t hi4_w, uint32_t lo2_w, uint32_t j0, uint32_t lo_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>((((hi4_w >> (j0 * 4u)) & 0xFu) << 2) | ((lo2_w >> (lo_base + j0 * 2u)) & 3u)) - 32);
        const float q1 = static_cast<float>(static_cast<int>((((hi4_w >> (16u + j0 * 4u)) & 0xFu) << 2) | ((lo2_w >> (16u + lo_base + j0 * 2u)) & 3u)) - 32);
        const float q2 = static_cast<float>(static_cast<int>((((hi4_w >> ((j0 + 1u) * 4u)) & 0xFu) << 2) | ((lo2_w >> (lo_base + (j0 + 1u) * 2u)) & 3u)) - 32);
        const float q3 = static_cast<float>(static_cast<int>((((hi4_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) << 2) | ((lo2_w >> (16u + lo_base + (j0 + 1u) * 2u)) & 3u)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = row_p0 + blk;
        const Q6Lo2Block1024Pod* bp1 = row_p1 + blk;
        const uint32_t p = lane >> 2;
        const uint32_t c = lane & 3u;
        const uint2 lo01 = bp1->lo2_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp0->gs)[p];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

        const uint2 h0 = bp0->hi4[p * 8u + c];
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        float d0 = dot4_bp(h0.x, lo01.x, 0u, 0u, x4[xb0 + 0u]) + dot4_bp(h0.x, lo01.x, 2u, 0u, x4[xb0 + 1u]) +
                   dot4_bp(h0.y, lo01.x, 0u, 8u, x4[xb0 + 2u]) + dot4_bp(h0.y, lo01.x, 2u, 8u, x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);

        const uint2 h1 = bp0->hi4[p * 8u + 4u + c];
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4_bp(h1.x, lo01.y, 0u, 0u, x4[xb1 + 0u]) + dot4_bp(h1.x, lo01.y, 2u, 0u, x4[xb1 + 1u]) +
                   dot4_bp(h1.y, lo01.y, 0u, 8u, x4[xb1 + 2u]) + dot4_bp(h1.y, lo01.y, 2u, 8u, x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
}

// Batched bit-plane Q6 FP16 TC GEMV (0-ULP identical to gemv_q6_tc_batch8_small_kernel).
__global__ void __launch_bounds__(128)
gemv_q6_bp_tc_batch8_small_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                  const Q6Lo2Block1024Pod* __restrict__ p1_base,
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

    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi1_a = bp1->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
            const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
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

// Gather bit-plane Q6 FP16 TC GEMV (for DFlash2 dynamic supplement inside draft_graph_exec_).
__global__ void __launch_bounds__(128)
gemv_q6_bp_tc_batch8_gather_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                   const Q6Lo2Block1024Pod* __restrict__ p1_base,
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
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi1_a = bp1->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
            const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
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

// Full unscreened bit-plane Q6 lm_head argmax (fallback & parity testing).
__global__ void __launch_bounds__(128)
gemv_q6_bp_lmhead_argmax_tile16_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                       const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       uint64_t* __restrict__ cta_best,
                                       uint32_t batch,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi1_a = bp1->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
            const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        uint64_t best0 = 0ull;
        uint64_t best1 = 0ull;
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch) {
                best0 = q6_lmhead_order_key(
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0);
            }
            if (col1 < batch) {
                best1 = q6_lmhead_order_key(
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0);
            }
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1);
                if (k > best0) best0 = k;
            }
            if (col1 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1);
                if (k > best1) best1 = k;
            }
        }
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

struct LmheadMmaQ6Bp {
    __device__ __forceinline__ void operator()(float (&d)[4], uint2 a0, uint32_t pr0, __half2 sc0,
                                               uint2 a1, uint32_t pr1, __half2 sc1, uint4 xv0, uint4 xv1) const {
        mma_q6_bp_chunk16(d, a0, pr0, sc0, a1, pr1, sc1, xv0, xv1);
    }
};

// Full unscreened bit-plane Q6 lm_head top-K (active T>0 path).
template <bool StreamHints, bool PdlV2, bool Pipe>
__global__ void __launch_bounds__(128, 4)
gemv_q6_bp_lmhead_topk_persistent_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                         const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                         const float* __restrict__ r_scales,
                                         const uint16_t* __restrict__ x_f16,
                                         uint64_t* __restrict__ cta_topk,
                                         uint32_t batch,
                                         uint32_t top_k,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_stride = gridDim.x * 16u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;

    // Pipe prologue: stage 0 reads only static weights, so it is issued before the PDL wait on x_f16.
    LmheadStage stage{};
    if constexpr (Pipe) {
        if (my_steps > 0u) {
            const size_t sr0 = static_cast<size_t>(min(start_row + g, rows - 1u)) * nblk;
            const size_t sr1 = static_cast<size_t>(min(start_row + g + 8u, rows - 1u)) * nblk;
            const Q6ScreenBlock1024Pod* sb0 = p0_base + sr0;
            const Q6ScreenBlock1024Pod* sb1 = p0_base + sr1;
            lmhead_load_stage<StreamHints>(stage, sb0->gs, sb1->gs, sb0->hi4, sb1->hi4,
                                           p1_base[sr0].lo2_pair, p1_base[sr1].lo2_pair, warp, c, pol);
        }
    }

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    __syncthreads();
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (Pipe) {
            for (uint32_t blk = 0; blk < nblk; ++blk) {
                uint32_t n_r0, n_r1, n_blk;
                lmhead_next_stage_coords(blk, nblk, step, my_steps, row0, row_stride, g, rows, r0_s, r1_s,
                                         n_r0, n_r1, n_blk);
                const size_t ni0 = static_cast<size_t>(n_r0) * nblk + n_blk;
                const size_t ni1 = static_cast<size_t>(n_r1) * nblk + n_blk;
                LmheadStage next;
                lmhead_load_stage<StreamHints>(next, p0_base[ni0].gs, p0_base[ni1].gs, p0_base[ni0].hi4, p0_base[ni1].hi4,
                                               p1_base[ni0].lo2_pair, p1_base[ni1].lo2_pair, warp, c, pol);
                lmhead_stage_mma<LmheadMmaQ6Bp, PdlV2>(d, stage, xf16_coh, warp, g, c, batch, cols, blk);
                stage = next;
            }
        } else {
            for (uint32_t blk = 0; blk < nblk; ++blk) {
                const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
                const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
                const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
                const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
                const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
                const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

                for (uint32_t p = warp; p < 8u; p += 4u) {
                    const uint32_t src_lane = (g << 2) | (p >> 1);
                    const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                    const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                    const uint2 lo0_ab = ld_w_u2<StreamHints>(lp0->lo2_pair + p * 4u + c, pol);
                    const uint2 lo1_ab = ld_w_u2<StreamHints>(lp1->lo2_pair + p * 4u + c, pol);
                    const uint2 hi0_a = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + c, pol);
                    const uint2 hi1_a = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + c, pol);
                    const uint2 hi0_b = ld_w_u2<StreamHints>(bp0->hi4 + p * 8u + 4u + c, pol);
                    const uint2 hi1_b = ld_w_u2<StreamHints>(bp1->hi4 + p * 8u + 4u + c, pol);

                    {
                        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                        if (g < batch) {
                            const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u;
                            xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                            xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                        }
                        const uint32_t sh = (c >> 1) * 8u;
                        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                        mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
                    }
                    {
                        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                        if (g < batch) {
                            const uint16_t* xp = xf16_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u;
                            xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                            xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
                        }
                        const uint32_t sh = (2u + (c >> 1)) * 8u;
                        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                        mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
                    }
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// -----------------------------------------------------------------------------
// Stage 0: Pre-convert x[B, cols] -> clamped FP16 x_f16 and per-32-group sum/abs_sum
// Grid: batch, Block: 128 threads (4 warps, each warp handles 1 exact 32-element group/iter).
// -----------------------------------------------------------------------------
__global__ void q6_screen_prep_x_kernel(const float* __restrict__ x,
                                        uint16_t* __restrict__ x_f16,
                                        float* __restrict__ x_gsum,
                                        float* __restrict__ x_gabs,
                                        uint32_t* __restrict__ n_union_dev,
                                        uint32_t cols) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ngrp = cols >> 5;

    if (b == 0u && tid == 0u) *n_union_dev = 0u;

    for (uint32_t gr = warp; gr < ngrp; gr += 4u) {
        const uint32_t k = gr * 32u + lane;
        const float val = x[static_cast<size_t>(b) * cols + k];
        const float vc = fminf(fmaxf(val, -65504.0f), 65504.0f);
        const __half h = __float2half_rn(vc);
        x_f16[static_cast<size_t>(b) * cols + k] = *reinterpret_cast<const uint16_t*>(&h);
        const float vh = __half2float(h);
        const float gs = warp_sum(vh);
        const float ga = warp_sum(fabsf(vh));
        if (lane == 0u) {
            x_gsum[static_cast<size_t>(b) * ngrp + gr] = 1.5f * gs;
            // 1.5625 = 1.5 (exact 2-bit residual half-width) + 0.0625 (provable bound on FP16 unpack + FP32 accum error)
            x_gabs[static_cast<size_t>(b) * ngrp + gr] = 1.5625f * ga;
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 1A: Pass 1 Screened Greedy Argmax (reads ONLY Plane 0: hi4 + gs = 68% of bytes!)
// Writes sector-coalesced ub_f16[b, r] (rounded UP) and tracks per-CTA best centre & best lower bound.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_pass1_argmax_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                              const float* __restrict__ r_scales,
                              const uint16_t* __restrict__ x_f16,
                              const float* __restrict__ x_gsum,
                              const float* __restrict__ x_gabs,
                              uint16_t* __restrict__ ub_f16,
                              uint64_t* __restrict__ cta_best_c,
                              uint64_t* __restrict__ cta_best_lb,
                              uint32_t batch,
                              uint32_t rows,
                              uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t ngrp = cols >> 5;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_xgsum[8][64];
    __shared__ float s_xgabs[8][64];
    __shared__ float s_red_c[4][16][8];
    __shared__ float s_red_m[4][16][8];

    const bool use_smem_g = (ngrp <= 64u);
    if (use_smem_g) {
        const uint32_t tot = batch * ngrp;
        for (uint32_t idx = tid; idx < tot; idx += 128u) {
            const uint32_t b = idx / ngrp;
            const uint32_t gr = idx - b * ngrp;
            s_xgsum[b][gr] = x_gsum[idx];
            s_xgabs[b][gr] = x_gabs[idx];
        }
        __syncthreads();
    }

    uint64_t best_c0 = 0ull, best_c1 = 0ull;
    uint64_t best_lb0 = 0ull, best_lb1 = 0ull;

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_a = bp0->hi4[p * 8u + c];
                const uint2 hi1_a = bp1->hi4[p * 8u + c];
                const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
                const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi4_chunk16(d, hi0_a, sc0, hi1_a, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_hi4_chunk16(d, hi0_b, sc0, hi1_b, sc1, xv0, xv1);
                }

                // Accumulate exact 4-group bias into d[0..3] and margin into m[0..3]
                const uint32_t gbase = blk * 32u + p * 4u;
                const float g0_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs0_p & 0xFFu));
                const float g0_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 8) & 0xFFu));
                const float g0_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 16) & 0xFFu));
                const float g0_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs0_p >> 24) & 0xFFu));
                const float g1_0 = fp8_e4m3_to_f32(static_cast<uint8_t>(gs1_p & 0xFFu));
                const float g1_1 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 8) & 0xFFu));
                const float g1_2 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 16) & 0xFFu));
                const float g1_3 = fp8_e4m3_to_f32(static_cast<uint8_t>((gs1_p >> 24) & 0xFFu));

                if (col0 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col0] + gbase) : (x_gsum + static_cast<size_t>(col0) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col0] + gbase) : (x_gabs + static_cast<size_t>(col0) * ngrp + gbase);
                    const float s0 = gs_p[0], s1 = gs_p[1], s2 = gs_p[2], s3 = gs_p[3];
                    const float a0 = ga_p[0], a1 = ga_p[1], a2 = ga_p[2], a3 = ga_p[3];
                    d[0] = fmaf(g0_0, s0, fmaf(g0_1, s1, fmaf(g0_2, s2, fmaf(g0_3, s3, d[0]))));
                    d[2] = fmaf(g1_0, s0, fmaf(g1_1, s1, fmaf(g1_2, s2, fmaf(g1_3, s3, d[2]))));
                    m[0] = fmaf(fabsf(g0_0), a0, fmaf(fabsf(g0_1), a1, fmaf(fabsf(g0_2), a2, fmaf(fabsf(g0_3), a3, m[0]))));
                    m[2] = fmaf(fabsf(g1_0), a0, fmaf(fabsf(g1_1), a1, fmaf(fabsf(g1_2), a2, fmaf(fabsf(g1_3), a3, m[2]))));
                }
                if (col1 < batch) {
                    const float* gs_p = use_smem_g ? (s_xgsum[col1] + gbase) : (x_gsum + static_cast<size_t>(col1) * ngrp + gbase);
                    const float* ga_p = use_smem_g ? (s_xgabs[col1] + gbase) : (x_gabs + static_cast<size_t>(col1) * ngrp + gbase);
                    const float s0 = gs_p[0], s1 = gs_p[1], s2 = gs_p[2], s3 = gs_p[3];
                    const float a0 = ga_p[0], a1 = ga_p[1], a2 = ga_p[2], a3 = ga_p[3];
                    d[1] = fmaf(g0_0, s0, fmaf(g0_1, s1, fmaf(g0_2, s2, fmaf(g0_3, s3, d[1]))));
                    d[3] = fmaf(g1_0, s0, fmaf(g1_1, s1, fmaf(g1_2, s2, fmaf(g1_3, s3, d[3]))));
                    m[1] = fmaf(fabsf(g0_0), a0, fmaf(fabsf(g0_1), a1, fmaf(fabsf(g0_2), a2, fmaf(fabsf(g0_3), a3, m[1]))));
                    m[3] = fmaf(fabsf(g1_0), a0, fmaf(fabsf(g1_1), a1, fmaf(fabsf(g1_2), a2, fmaf(fabsf(g1_3), a3, m[3]))));
                }
            }
        }

        s_red_c[warp][g][col0] = d[0];
        s_red_c[warp][g][col1] = d[1];
        s_red_c[warp][g + 8u][col0] = d[2];
        s_red_c[warp][g + 8u][col1] = d[3];
        s_red_m[warp][g][col0] = m[0];
        s_red_m[warp][g][col1] = m[1];
        s_red_m[warp][g + 8u][col0] = m[2];
        s_red_m[warp][g + 8u][col1] = m[3];
        __syncthreads();

        if (warp == 0u) {
            if (r0_ok) {
                const float sc0 = r_scales[r0];
                const float asc0 = fabsf(sc0);
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g][col0] + s_red_c[1][g][col0] + s_red_c[2][g][col0] + s_red_c[3][g][col0]) * sc0;
                    const float mv = (s_red_m[0][g][col0] + s_red_m[1][g][col0] + s_red_m[2][g][col0] + s_red_m[3][g][col0]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r0);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r0);
                    if (kc > best_c0) best_c0 = kc;
                    if (kl > best_lb0) best_lb0 = kl;
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g][col1] + s_red_c[1][g][col1] + s_red_c[2][g][col1] + s_red_c[3][g][col1]) * sc0;
                    const float mv = (s_red_m[0][g][col1] + s_red_m[1][g][col1] + s_red_m[2][g][col1] + s_red_m[3][g][col1]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r0);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r0);
                    if (kc > best_c1) best_c1 = kc;
                    if (kl > best_lb1) best_lb1 = kl;
                }
            }
            if (r1_ok) {
                const float sc1 = r_scales[r1];
                const float asc1 = fabsf(sc1);
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col0] + s_red_c[1][g + 8u][col0] + s_red_c[2][g + 8u][col0] + s_red_c[3][g + 8u][col0]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col0] + s_red_m[1][g + 8u][col0] + s_red_m[2][g + 8u][col0] + s_red_m[3][g + 8u][col0]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r1);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r1);
                    if (kc > best_c0) best_c0 = kc;
                    if (kl > best_lb0) best_lb0 = kl;
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col1] + s_red_c[1][g + 8u][col1] + s_red_c[2][g + 8u][col1] + s_red_c[3][g + 8u][col1]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col1] + s_red_m[1][g + 8u][col1] + s_red_m[2][g + 8u][col1] + s_red_m[3][g + 8u][col1]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    const uint64_t kc = q6_lmhead_order_key(cv, r1);
                    const uint64_t kl = q6_lmhead_order_key(cv - mv, r1);
                    if (kc > best_c1) best_c1 = kc;
                    if (kl > best_lb1) best_lb1 = kl;
                }
            }
        }
        if (step + 1u < my_steps) __syncthreads();
    }

    if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t oc0 = __shfl_xor_sync(0xffffffffu, best_c0, off, 32);
            const uint64_t oc1 = __shfl_xor_sync(0xffffffffu, best_c1, off, 32);
            const uint64_t ol0 = __shfl_xor_sync(0xffffffffu, best_lb0, off, 32);
            const uint64_t ol1 = __shfl_xor_sync(0xffffffffu, best_lb1, off, 32);
            if (oc0 > best_c0) best_c0 = oc0;
            if (oc1 > best_c1) best_c1 = oc1;
            if (ol0 > best_lb0) best_lb0 = ol0;
            if (ol1 > best_lb1) best_lb1 = ol1;
        }
        if (g == 0u) {
            if (col0 < batch) {
                cta_best_c[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best_c0;
                cta_best_lb[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best_lb0;
            }
            if (col1 < batch) {
                cta_best_c[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best_c1;
                cta_best_lb[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best_lb1;
            }
        }
    }
}


// -----------------------------------------------------------------------------
// Stage 2: Exact Seed Threshold Evaluation (1..24 CTAs, ~4 us total!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
q6_screen_argmax_seed_merge_kernel(const uint64_t* __restrict__ cta_best_c,
                                   const uint64_t* __restrict__ cta_best_lb,
                                   uint32_t num_ctas,
                                   int32_t* __restrict__ seed_ids,
                                   float* __restrict__ thr_f32) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t* rc = cta_best_c + static_cast<size_t>(b) * num_ctas;
    const uint64_t* rl = cta_best_lb + static_cast<size_t>(b) * num_ctas;
    uint64_t bc = 0ull, bl = 0ull;
    for (uint32_t i = tid; i < num_ctas; i += 256u) {
        const uint64_t kc = rc[i];
        const uint64_t kl = rl[i];
        if (kc > bc) bc = kc;
        if (kl > bl) bl = kl;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t oc = __shfl_xor_sync(0xffffffffu, bc, off, 32);
        const uint64_t ol = __shfl_xor_sync(0xffffffffu, bl, off, 32);
        if (oc > bc) bc = oc;
        if (ol > bl) bl = ol;
    }
    __shared__ uint64_t s_c[8], s_l[8];
    if ((tid & 31u) == 0u) {
        s_c[tid >> 5] = bc;
        s_l[tid >> 5] = bl;
    }
    __syncthreads();
    if (tid < 32u) {
        uint64_t wc = (tid < 8u) ? s_c[tid] : 0ull;
        uint64_t wl = (tid < 8u) ? s_l[tid] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t oc = __shfl_xor_sync(0xffffffffu, wc, off, 32);
            const uint64_t ol = __shfl_xor_sync(0xffffffffu, wl, off, 32);
            if (oc > wc) wc = oc;
            if (ol > wl) wl = ol;
        }
        if (tid == 0u) {
            seed_ids[b] = q6_lmhead_key_to_id(wc);
            thr_f32[b] = (wl != 0ull) ? q6_lmhead_key_to_f32(wl) : -FLT_MAX;
        }
    }
}

// Evaluate exact Q6 dot product of the 1 best-centre seed row per batch element (1 CTA total for all B<=8!).
__global__ void __launch_bounds__(128)
q6_screen_eval_seeds_argmax_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                   const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                   const float* __restrict__ r_scales,
                                   const uint16_t* __restrict__ x_f16,
                                   const int32_t* __restrict__ seed_ids,
                                   float* __restrict__ thr_f32,
                                   uint32_t batch,
                                   uint32_t rows,
                                   uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const int32_t sid = (g < batch) ? seed_ids[g] : 0;
    const uint32_t r0_s = (sid >= 0 && static_cast<uint32_t>(sid) < rows) ? static_cast<uint32_t>(sid) : 0u;
    const uint32_t nblk = cols >> 10;
    const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
    const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
        const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
            const uint2 hi0_a = bp0->hi4[p * 8u + c];
            const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi0_a, lo0_ab.x, sc0, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi0_b, lo0_ab.y, sc0, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][8][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    __syncthreads();

    if (warp == 0u && c == 0u && g < batch) {
        const float exact_v = (s_red[0][g][g] + s_red[1][g][g] + s_red[2][g][g] + s_red[3][g][g]) * r_scales[r0_s];
        const float best_t = fmaxf(thr_f32[g], exact_v);
        thr_f32[g] = (isfinite(best_t) && best_t > -65504.0f) ? nextafterf(best_t, -FLT_MAX) : -INFINITY;
    }
}


// -----------------------------------------------------------------------------
// Stage 3: Warp-Aggregated Coalesced Survivor Compaction (union across batch!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
q6_screen_compact_survivors_kernel(const uint16_t* __restrict__ ub_f16,
                                   const float* __restrict__ thr_f32,
                                   int32_t* __restrict__ union_surv_ids,
                                   uint32_t* __restrict__ n_union_dev,
                                   uint32_t batch,
                                   uint32_t rows) {
    float thr[8];
#pragma unroll
    for (uint32_t b = 0u; b < 8u; ++b) {
        thr[b] = (b < batch) ? thr_f32[b] : INFINITY;
    }
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lower_mask = (1u << lane) - 1u;

    for (uint32_t r = tid; r < rows; r += stride) {
        bool surv = false;
        for (uint32_t b = 0u; b < batch; ++b) {
            const uint16_t bits = ub_f16[static_cast<size_t>(b) * rows + r];
            const float uv = __half2float(__ushort_as_half(bits));
            if (uv >= thr[b] || isnan(uv)) {
                surv = true;
                break;
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, surv);
        if (mask != 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(n_union_dev, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (surv) {
                union_surv_ids[base + __popc(mask & lower_mask)] = static_cast<int32_t>(r);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 4A: Exact Pass 2 Survivor Rescore for Argmax (identical FP16-TC FP32 order!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_rescore_argmax_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                const float* __restrict__ r_scales,
                                const uint16_t* __restrict__ x_f16,
                                const int32_t* __restrict__ surv_ids,
                                const uint32_t* __restrict__ n_surv_dev,
                                uint64_t* __restrict__ cta_best,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n_surv = *n_surv_dev;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_red[4][16][8];
    uint64_t best0 = 0ull, best1 = 0ull;

    const uint32_t start = blockIdx.x * 16u;
    const uint32_t my_steps = (start < n_surv) ? ((n_surv - start + row_stride - 1u) / row_stride) : 0u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t idx0 = start + step * row_stride;
        const uint32_t i0 = idx0 + g;
        const uint32_t i1 = idx0 + g + 8u;
        const bool ok0 = (i0 < n_surv);
        const bool ok1 = (i1 < n_surv);
        const uint32_t r0 = ok0 ? static_cast<uint32_t>(surv_ids[i0]) : 0u;
        const uint32_t r1 = ok1 ? static_cast<uint32_t>(surv_ids[i1]) : 0u;
        const uint32_t r0_s = (r0 < rows) ? r0 : 0u;
        const uint32_t r1_s = (r1 < rows) ? r1 : 0u;

        const Q6ScreenBlock1024Pod* p0_r0 = p0_base + static_cast<size_t>(r0_s) * nblk;
        const Q6ScreenBlock1024Pod* p0_r1 = p0_base + static_cast<size_t>(r1_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r0 = p1_base + static_cast<size_t>(r0_s) * nblk;
        const Q6Lo2Block1024Pod* p1_r1 = p1_base + static_cast<size_t>(r1_s) * nblk;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6ScreenBlock1024Pod* bp0 = p0_r0 + blk;
            const Q6ScreenBlock1024Pod* bp1 = p0_r1 + blk;
            const Q6Lo2Block1024Pod* lp0 = p1_r0 + blk;
            const Q6Lo2Block1024Pod* lp1 = p1_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 lo0_ab = lp0->lo2_pair[p * 4u + c];
                const uint2 lo1_ab = lp1->lo2_pair[p * 4u + c];
                const uint2 hi0_a = bp0->hi4[p * 8u + c];
                const uint2 hi1_a = bp1->hi4[p * 8u + c];
                const uint2 hi0_b = bp0->hi4[p * 8u + 4u + c];
                const uint2 hi1_b = bp1->hi4[p * 8u + 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_a, lo0_ab.x, sc0, hi1_a, lo1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_bp_chunk16(d, hi0_b, lo0_ab.y, sc0, hi1_b, lo1_ab.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            if (ok0) {
                const float sc0 = r_scales[r0_s];
                if (col0 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0_s);
                    if (k > best0) best0 = k;
                }
                if (col1 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0_s);
                    if (k > best1) best1 = k;
                }
            }
            if (ok1) {
                const float sc1 = r_scales[r1_s];
                if (col0 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1_s);
                    if (k > best0) best0 = k;
                }
                if (col1 < batch) {
                    const uint64_t k = q6_lmhead_order_key(
                        (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1_s);
                    if (k > best1) best1 = k;
                }
            }
        }
        if (step + 1u < my_steps) __syncthreads();
    }

    if (warp == 0u) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}



}  // namespace

namespace q6_internal {

bool try_launch_bp_warp(const Q6Matrix& w,
                        const float* x_dev,
                        float* y_dev,
                        dim3 grid,
                        dim3 block,
                        cudaStream_t cs) {
    uint32_t total_rows = 0u;
    if (!lookup_q6_bitplane(w, total_rows)) return false;
    const uint32_t nblk = w.cols >> 10;
    const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    gemv_q6_bp_warp_kernel<<<grid, block, 0, cs>>>(p0, p1, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    return true;
}

bool try_launch_bp_batch8(const Q6Matrix& w,
                          const float* xb,
                          float* yb,
                          uint32_t b,
                          cudaStream_t cs,
                          std::string& err,
                          bool& launched) {
    uint32_t total_rows = 0u;
    if (!lookup_q6_bitplane(w, total_rows)) {
        launched = false;
        return true;
    }
    launched = true;
    const uint32_t nblk = w.cols >> 10;
    const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    const uint32_t grid = (w.rows + 15u) / 16u;
    return ::extensa::pdl_launch("gemv_q6_bp_batch", err, gemv_q6_bp_tc_batch8_small_kernel,
                                 dim3(grid), dim3(128u), 0, cs,
                                 p0, p1, w.row_scales, xb, yb, b, w.rows, w.cols);
}

bool try_launch_bp_gather(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          const float* xb,
                          float* yb,
                          uint32_t b,
                          uint32_t max_rows,
                          cudaStream_t cs,
                          std::string& err,
                          bool& launched) {
    uint32_t total_rows = 0u;
    if (!lookup_q6_bitplane(w, total_rows)) {
        launched = false;
        return true;
    }
    launched = true;
    const uint32_t nblk = w.cols >> 10;
    const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    const uint32_t grid = (max_rows + 15u) / 16u;
    return ::extensa::pdl_launch("gemv_q6_bp_gather_batch", err, gemv_q6_bp_tc_batch8_gather_kernel,
                                 dim3(grid), dim3(128u), 0, cs,
                                 p0, p1, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols);
}

}  // namespace q6_internal

bool screened_lmhead_enabled() {
    return true;
}

namespace {
std::atomic<int> g_lmhead_topk_pipe_override{-1};
}  // namespace

bool lmhead_topk_pipe_enabled() {
    const int ov = g_lmhead_topk_pipe_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* env_v = std::getenv("EXTENSA_LMHEAD_TOPK_PIPE");
        return !(env_v && env_v[0] != '\0' && std::atoi(env_v) == 0);
    }();
    return env_on;
}

void lmhead_topk_pipe_set_override(int mode) {
    g_lmhead_topk_pipe_override.store(mode, std::memory_order_relaxed);
}


bool q6_is_bitplane(const Q6Matrix& w) {
    uint32_t total_rows = 0u;
    return lookup_q6_bitplane(w, total_rows);
}

bool q6_is_bitplane_hi4(const Q6Matrix& w) {
    return q6_is_bitplane(w);
}


void q6_unregister_bitplane(const void* blocks_ptr) {
    if (!blocks_ptr) return;
    std::lock_guard<std::mutex> lk(g_q6_bp_mu);
    for (auto it = g_q6_bp_entries.begin(); it != g_q6_bp_entries.end();) {
        if (it->blocks == blocks_ptr) {
            it = g_q6_bp_entries.erase(it);
        } else {
            ++it;
        }
    }
}

void q6_clear_bitplane_registry(bool /*free_device_mem*/) {
    std::lock_guard<std::mutex> lk(g_q6_bp_mu);
    g_q6_bp_entries.clear();
}

bool q6_repack_bitplane_inplace(const Q6Matrix& w, void* stream, std::string& err) {
    if (w.rows == 0u || w.cols == 0u || w.blocks == nullptr || w.bf16_ref != nullptr) return true;
    if ((w.cols & 1023u) != 0u) {
        err = "q6_repack_bitplane_inplace requires cols % 1024 == 0";
        return false;
    }
    if (detail::sm61_device()) return true;  // Keep Q6Block1024Pod intact for sm_61 kernels.
    cache_decode_grid_hint();
    {
        uint32_t existing_rows = 0u;
        if (lookup_q6_bitplane(w, existing_rows) && existing_rows == w.rows) {
            return true;  // Idempotent!
        }
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t nblk = w.cols >> 10;
    const uint32_t chunk_rows = (w.rows < 4096u) ? w.rows : 4096u;
    const size_t lo2_total_bytes = static_cast<size_t>(w.rows) * nblk * sizeof(Q6Lo2Block1024Pod);
    const size_t hi4_chunk_bytes = static_cast<size_t>(chunk_rows) * nblk * sizeof(Q6ScreenBlock1024Pod);

    void* tmp_lo2_raw = nullptr;
    void* tmp_hi4_raw = nullptr;
    if (cudaMalloc(&tmp_lo2_raw, lo2_total_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // Graceful fallback on ultra-tight VRAM: stay standard Q6Block1024Pod.
    }
    if (cudaMalloc(&tmp_hi4_raw, hi4_chunk_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(tmp_lo2_raw);
        return true;
    }

    auto* src_all = reinterpret_cast<const Q6Block1024Pod*>(w.blocks);
    auto* dst_p0_all = reinterpret_cast<Q6ScreenBlock1024Pod*>(w.blocks);
    auto* tmp_hi4 = static_cast<Q6ScreenBlock1024Pod*>(tmp_hi4_raw);
    auto* tmp_lo2 = static_cast<Q6Lo2Block1024Pod*>(tmp_lo2_raw);

    cudaError_t ce = cudaSuccess;
    for (uint32_t r0 = 0u; r0 < w.rows; r0 += chunk_rows) {
        const uint32_t cur = ((w.rows - r0) < chunk_rows) ? (w.rows - r0) : chunk_rows;
        q6_repack_chunk_kernel<<<dim3(cur, nblk), 64u, 0, cs>>>(
            src_all + static_cast<size_t>(r0) * nblk,
            tmp_hi4,
            tmp_lo2 + static_cast<size_t>(r0) * nblk,
            cur,
            nblk);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) break;
        // Write range [r0*544, (r0+cur)*544) is strictly < (r0+cur)*800, so unread source rows >= r0+cur are untouched!
        ce = cudaMemcpyAsync(dst_p0_all + static_cast<size_t>(r0) * nblk,
                             tmp_hi4,
                             static_cast<size_t>(cur) * nblk * sizeof(Q6ScreenBlock1024Pod),
                             cudaMemcpyDeviceToDevice,
                             cs);
        if (ce != cudaSuccess) break;
    }
    if (ce == cudaSuccess) {
        auto* dst_p1_all = reinterpret_cast<Q6Lo2Block1024Pod*>(
            w.blocks + static_cast<size_t>(w.rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
        ce = cudaMemcpyAsync(dst_p1_all, tmp_lo2, lo2_total_bytes, cudaMemcpyDeviceToDevice, cs);
    }
    if (ce == cudaSuccess) {
        ce = cudaStreamSynchronize(cs);
    }
    (void) cudaFree(tmp_hi4_raw);
    (void) cudaFree(tmp_lo2_raw);
    if (ce != cudaSuccess) {
        err = std::string("q6_repack_bitplane_inplace failed: ") + cudaGetErrorString(ce);
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(g_q6_bp_mu);
        bool updated = false;
        for (auto& e : g_q6_bp_entries) {
            if (e.blocks == static_cast<const void*>(w.blocks)) {
                e.total_rows = w.rows;
                e.cols = w.cols;
                updated = true;
                break;
            }
        }
        if (!updated) {
            g_q6_bp_entries.push_back(Q6BitPlaneEntry{
                static_cast<const void*>(w.blocks), w.rows, w.cols});
        }
    }
    return true;
}

uint64_t gemv_q6_lmhead_screen_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_batch, uint32_t max_top_k) {
    const uint32_t b = (max_batch > 8u) ? 8u : ((max_batch == 0u) ? 1u : max_batch);
    const uint32_t k = (max_top_k > 64u) ? 64u : ((max_top_k == 0u) ? 1u : max_top_k);
    const uint32_t max_tiles = (rows + 15u) / 16u;
    const uint32_t num_ctas = std::min(std::max(max_tiles, 1u), lmhead_screen_ctas());
    const uint32_t ngrp = cols >> 5;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    uint64_t total = 0ull;
    total += a256(static_cast<uint64_t>(b) * cols * sizeof(uint16_t));           // x_f16
    total += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));              // x_gsum
    total += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));              // x_gabs
    total += a256(static_cast<uint64_t>(num_ctas) * b * k * sizeof(uint64_t));   // cta_cand / final cta_topk
    total += a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));       // cta_lb
    total += a256(static_cast<uint64_t>(b) * k * sizeof(int32_t));               // seed_ids
    total += a256(static_cast<uint64_t>(b) * k * sizeof(float));                 // seed_vals
    total += a256(8ull * sizeof(float));                                         // thr_f32
    total += a256(sizeof(uint32_t));                                             // n_union
    total += a256(static_cast<uint64_t>(b) * rows * sizeof(uint16_t));           // ub_f16
    total += a256(static_cast<uint64_t>(rows) * sizeof(int32_t));                // union_surv_ids
    return total;
}

bool gemv_q6_lmhead_screened_argmax_batch(const Q6Matrix& w,
                                          const float* x_dev,
                                          uint32_t batch,
                                          void* scratch_dev,
                                          int32_t* out_ids_dev,
                                          void* stream,
                                          std::string& err,
                                          uint32_t* out_survivors_dev) {
    if (batch == 0u || w.rows == 0u) return true;
    if ((w.cols & 1023u) != 0u || !scratch_dev || !out_ids_dev) {
        err = "gemv_q6_lmhead_screened_argmax_batch invalid args";
        return false;
    }
    uint32_t total_rows = 0u;
    if (detail::sm61_device() || w.bf16_ref != nullptr || !lookup_q6_bitplane(w, total_rows)) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_q6_lmhead_argmax_batch(w, x_dev + static_cast<size_t>(off) * w.cols, b,
                                             scratch_dev, out_ids_dev + off, stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t nblk = w.cols >> 10;
    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = std::min(max_tiles, lmhead_screen_ctas());
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    const uint32_t ngrp = w.cols >> 5;
    const auto* p0_base = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1_base = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    const uint32_t compact_ctas = std::min((w.rows + 255u) / 256u, large_blackwell_decode() ? 680u : 520u);

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        int32_t* out_b = out_ids_dev + off;

        auto* base = static_cast<uint8_t*>(scratch_dev);
        uint64_t pos = 0ull;
        auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
        auto* x_gsum = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* x_gabs = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* cta_cand = reinterpret_cast<uint64_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));
        auto* cta_lb = reinterpret_cast<uint64_t*>(base + pos);
        const uint64_t cta_lb_bytes = a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));
        pos += cta_lb_bytes;
        auto* seed_ids = reinterpret_cast<int32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * sizeof(int32_t));
        auto* thr_f32 = reinterpret_cast<float*>(base + pos);
        pos += a256(8ull * sizeof(float));
        auto* n_union = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(sizeof(uint32_t));
        auto* ub_f16 = reinterpret_cast<uint16_t*>(base + pos);
        const uint64_t ub_buf_bytes = a256(static_cast<uint64_t>(b) * w.rows * sizeof(uint16_t));
        pos += ub_buf_bytes;
        auto* union_surv_ids = reinterpret_cast<int32_t*>(base + pos);

        q6_screen_prep_x_kernel<<<b, 128u, 0, cs>>>(xb, x_f16, x_gsum, x_gabs, n_union, w.cols);
        q6_screen_pass1_argmax_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, w.row_scales, x_f16, x_gsum, x_gabs, ub_f16, cta_cand, cta_lb, b, w.rows, w.cols);
        q6_screen_argmax_seed_merge_kernel<<<b, 256u, 0, cs>>>(cta_cand, cta_lb, num_ctas, seed_ids, thr_f32);
        q6_screen_eval_seeds_argmax_kernel<<<1u, 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, seed_ids, thr_f32, b, w.rows, w.cols);
        q6_screen_compact_survivors_kernel<<<compact_ctas, 256u, 0, cs>>>(
            ub_f16, thr_f32, union_surv_ids, n_union, b, w.rows);
        q6_screen_rescore_argmax_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, n_union, cta_cand, b, w.rows, w.cols);
        gemv_q6_lmhead_argmax_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, out_b);
        if (out_survivors_dev != nullptr && off == 0u) {
            const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_union, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
            if (mc != cudaSuccess) {
                err = std::string("gemv_q6_lmhead_screened_argmax_batch surv copy: ") + cudaGetErrorString(mc);
                return false;
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_lmhead_screened_argmax_batch launch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}



bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0) return true;
    if (w.bf16_ref != nullptr || w.blocks == nullptr || w.row_scales == nullptr) {
        err = "gemv_q6_lmhead_argmax_batch requires packed Q6_32 weights (not BF16 reference)";
        return false;
    }
    if (batch > 8u || (w.cols & 1023u) != 0 || !scratch_dev) {
        err = "gemv_q6_lmhead_argmax_batch invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* cta_best = static_cast<uint64_t*>(scratch_dev);
    const uint32_t num_ctas = (w.rows + 15u) / 16u;
    uint32_t total_rows = 0u;
    if (detail::sm61_device()) {
        if (!detail::gemv_q6_lmhead_argmax_tile16_sm61(w, x_dev, batch, cta_best, num_ctas, cs, err)) return false;
    } else if (lookup_q6_bitplane(w, total_rows)) {
        const uint32_t nblk = w.cols >> 10;
        const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
        const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
            w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
        gemv_q6_bp_lmhead_argmax_tile16_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0, p1, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
    } else {
        gemv_q6_lmhead_argmax_tile16_kernel<<<num_ctas, 128u, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
    }
    gemv_q6_lmhead_argmax_finalize_kernel<<<batch, 256u, 0, cs>>>(cta_best, num_ctas, out_ids_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_argmax_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

namespace {
// Persistent top-K launch: PDL v2 attribute when enabled, else a plain launch (matches the pre-Pipe dispatch).
template <typename KernelFn, typename... Args>
bool launch_lmhead_topk_persistent(bool use_pdl_v2, const char* name, std::string& err, KernelFn kernel,
                                   uint32_t num_ctas, cudaStream_t cs, Args... args) {
    if (use_pdl_v2) return ::extensa::pdl_launch(name, err, kernel, dim3(num_ctas), dim3(128u), 0, cs, args...);
    kernel<<<num_ctas, 128u, 0, cs>>>(args...);
    return true;
}

constexpr uint64_t topk_x_bytes(uint32_t cols, uint32_t batch) {
    return (static_cast<uint64_t>(batch) * cols * sizeof(uint16_t) + 255ull) & ~255ull;
}

// Keep the Qwen4 verify workspace within d_b_tmp8192_ (1 MiB).
constexpr uint32_t topk_ctas(bool large, uint32_t batch, uint32_t top_k) {
    return large ? (batch * top_k <= 256u ? 336u : 240u) : 104u;
}

constexpr uint64_t topk_bytes(bool large, uint32_t cols, uint32_t batch, uint32_t top_k) {
    return topk_x_bytes(cols, batch) + sizeof(uint64_t) * topk_ctas(large, batch, top_k) * batch * top_k;
}

static_assert(topk_bytes(true, 2048, 8, 32) <= (1u << 20));
static_assert(topk_bytes(true, 2048, 8, 64) <= (1u << 20));
}  // namespace

uint64_t gemv_q6_lmhead_topk_scratch_bytes(uint32_t cols, uint32_t batch, uint32_t top_k) {
    return topk_bytes(large_blackwell_decode(), cols, batch, top_k);
}

bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err) {
    if (batch == 0) return true;
    if (w.bf16_ref != nullptr || w.blocks == nullptr || w.row_scales == nullptr) {
        err = "gemv_q6_lmhead_topk_batch requires packed Q6_32 weights (not BF16 reference)";
        return false;
    }
    if (batch > 8u || top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0 || !scratch_dev) {
        err = "gemv_q6_lmhead_topk_batch invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* x_f16 = static_cast<uint16_t*>(scratch_dev);
    const size_t x_f16_bytes = topk_x_bytes(w.cols, batch);
    auto* cta_topk = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch_dev) + x_f16_bytes);

    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = std::min(max_tiles, topk_ctas(large_blackwell_decode(), batch, top_k));
    uint32_t total_rows = 0u;
    if (detail::sm61_device()) {
        if (!detail::gemv_q6_lmhead_topk_persistent_sm61(w, x_dev, cta_topk, batch, top_k, num_ctas, cs, err)) {
            return false;
        }
    } else {
        const uint32_t total_x = batch * w.cols;
        launch_f32_to_f16_vec(x_dev, x_f16, total_x, cs);
        const bool use_pdl_v2 = pdl_v2_enabled();
        const bool use_pipe = lmhead_topk_pipe_enabled();
        if (lookup_q6_bitplane(w, total_rows)) {
            const uint32_t nblk = w.cols >> 10;
            const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
            const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
            const auto kernel =
                use_pdl_v2 ? (use_pipe ? gemv_q6_bp_lmhead_topk_persistent_kernel<false, true, true>
                                       : gemv_q6_bp_lmhead_topk_persistent_kernel<false, true, false>)
                           : (use_pipe ? gemv_q6_bp_lmhead_topk_persistent_kernel<false, false, true>
                                       : gemv_q6_bp_lmhead_topk_persistent_kernel<false, false, false>);
            if (!launch_lmhead_topk_persistent(use_pdl_v2, "gemv_q6_bp_lmhead_topk_persistent", err, kernel, num_ctas, cs,
                                               p0, p1, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols)) {
                return false;
            }
        } else {
            const auto kernel =
                use_pdl_v2 ? (use_pipe ? gemv_q6_lmhead_topk_persistent_kernel<false, true, true>
                                       : gemv_q6_lmhead_topk_persistent_kernel<false, true, false>)
                           : (use_pipe ? gemv_q6_lmhead_topk_persistent_kernel<false, false, true>
                                       : gemv_q6_lmhead_topk_persistent_kernel<false, false, false>);
            if (!launch_lmhead_topk_persistent(use_pdl_v2, "gemv_q6_lmhead_topk_persistent", err, kernel, num_ctas, cs,
                                               w.blocks, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols)) {
                return false;
            }
        }
    }
    if (pdl_v2_enabled() && !detail::sm61_device()) {
        return ::extensa::pdl_launch("gemv_q6_lmhead_topk_finalize", err, gemv_q6_lmhead_topk_finalize_kernel,
                                     dim3(batch), dim3(256u), 0, cs, cta_topk, num_ctas, top_k, out_ids_dev, out_vals_dev);
    }
    gemv_q6_lmhead_topk_finalize_kernel<<<batch, 256u, 0, cs>>>(cta_topk, num_ctas, top_k, out_ids_dev, out_vals_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_topk_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}



}  // namespace extensa::ops
