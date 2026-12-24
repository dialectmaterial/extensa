// Module: QSA Tensor Core prefill attention (dense 4q, sparse 2q_v2/4q_bn64, INT8-KV 2q) and fused prefill indexer kernels.
// Siblings: ops_qsa_indexer.cu (scoring/radix top-K), ops_qsa_decode.cu (GQA decode); shared header: ops_qsa_common.cuh.
// Entry points: qsa_prefill_i4_tc_fp8q_bf16_window, qsa_prefill_i8_tc_window (declared in ops.hpp),
//   qsa_internal::launch_{indexer_append_k_prefill,
//   indexer_score_fp8tc_prefill,indexer_radix12_prefill,prefill_i4_tc_f32_window}.
// Targets: sm_75/sm_86 (2q_v2 qmma_sf=false), sm_89 (4q/4q_bn64), sm_120a (QMMA.SF; owns prefill/radix12 SMEM carveouts).

#include "ops_qsa_common.cuh"

#include <atomic>
#include <mutex>

namespace extensa::models::qwen4_moe::kernels {
using namespace qsa_internal;

namespace {

// Parallel prefill QSA MQA Indexer key pooler: 1 block of 128 threads per completed 4-token block (64x parallelism!).
__global__ void qsa_indexer_append_k_prefill_par_kernel(const float* __restrict__ idx_qk,
                                                        uint32_t idx_qk_stride,
                                                        uint32_t idx_k_off,
                                                        const float* __restrict__ k_ln,
                                                        const float* __restrict__ tail,
                                                        float* __restrict__ pooled_k,
                                                        int32_t base_pos,
                                                        uint32_t idx_dim,
                                                        uint32_t n_rot,
                                                        float eps,
                                                        float theta_scale,
                                                        QsaKvView kv,
                                                        int32_t rope_delta,
                                                        const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const uint32_t first_b = static_cast<uint32_t>(base_pos) >> 2;
    const uint32_t b = first_b + blockIdx.x;
    const uint32_t grp_start = b << 2;
    const uint32_t ubase = static_cast<uint32_t>(base_pos);

    auto load_k = [&](uint32_t j) -> float {
        const uint32_t p = grp_start + j;
        if (p < ubase) return tail[static_cast<size_t>(j) * idx_dim + d];
        return idx_qk[static_cast<size_t>(p - ubase) * idx_qk_stride + idx_k_off + d];
    };
    const float mean = 0.25f * (load_k(0u) + load_k(1u) + load_k(2u) + load_k(3u));

    __shared__ float smem[4];
    __shared__ float normed[128];
    const float ss = warp_sum(mean * mean);
    if ((d & 31u) == 0u) smem[d >> 5] = ss;
    __syncthreads();
    const float total = smem[0] + smem[1] + smem[2] + smem[3];
    const float inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    normed[d] = mean * inv_rms * k_ln[d];
    __syncthreads();

    const uint32_t half_rot = n_rot >> 1;
    float y = normed[d];
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                   ? mrope_pos_3d_all[static_cast<size_t>(grp_start) * 3u + (pair % 3u)]
                                   : (static_cast<int32_t>(grp_start) + rope_delta);
        float s_ang, c_ang;
        qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    if (kv.idx_fp8) {
        __syncthreads();
        const float am = warp_max(fabsf(y));
        if ((d & 31u) == 0u) smem[d >> 5] = am;
        __syncthreads();
        const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
        const float sc = fmaxf(__half2float(h_sc), 1e-6f);
        const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
        uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
        const uint32_t lb = b & QsaKvView::kPageIdxMask;
        ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
        if (d == 0u) {
            reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                *reinterpret_cast<const uint16_t*>(&h_sc);
        }
    } else if (kv.pages != nullptr) {
        float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
        pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
    } else {
        pooled_k[static_cast<size_t>(b) * idx_dim + d] = y;
    }
}

__global__ void qsa_indexer_update_tail_prefill_kernel(const float* __restrict__ idx_qk,
                                                       uint32_t idx_qk_stride,
                                                       uint32_t idx_k_off,
                                                       float* __restrict__ tail,
                                                       uint32_t base_pos,
                                                       uint32_t batch,
                                                       uint32_t idx_dim) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const uint32_t end_pos = base_pos + batch;
    const uint32_t tail_start = end_pos & ~3u;
    const uint32_t rem = end_pos & 3u;
    for (uint32_t j = 0u; j < rem; ++j) {
        const uint32_t p = tail_start + j;
        if (p >= base_pos) {
            tail[static_cast<size_t>(j) * idx_dim + d] =
                idx_qk[static_cast<size_t>(p - base_pos) * idx_qk_stride + idx_k_off + d];
        }
    }
}

// Phase 8A: 16-query x 64-block FP8-TC Batched Prefill QSA Indexer Scorer (q4x/qfnx pattern).
// Shares each decoded 64-block FP8 K_idx tile across 16 queries x 4 heads = 64 rows (2x less K_idx traffic,
// 4x MMAs/tile vs 8x32 kernel, 17.9 KiB SMEM -> up to 5 CTAs/SM, early-exits dense groups!).
// Grid: (n_splits, (batch + 15) / 16), Block: 256 (8 warps = 2 M-groups x 4 N-warps).
template <bool UseQmmaSf = true>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_score_fp8tc_prefill_kernel(const float* __restrict__ idx_qk_batch,
                                       uint32_t idx_qk_stride,
                                       const float* __restrict__ q_ln,
                                       float* __restrict__ block_scores_batch,
                                       uint32_t scores_stride,
                                       int32_t orig_base_pos,
                                       uint32_t batch,
                                       int32_t budget,
                                       uint32_t idx_heads,
                                       uint32_t idx_dim,
                                       uint32_t n_rot,
                                       float eps,
                                       float theta_scale,
                                       QsaKvView kv,
                                       int32_t rope_delta,
                                       const int32_t* __restrict__ mrope_pos_3d_all) {
    struct IdxFp8Tc16x64Smem {
        alignas(16) uint8_t s_q[16][4][128];  //  8,192 B
        alignas(16) float s_qsc[16][4];       //    256 B
        alignas(16) uint8_t s_k[64][144];     //  9,216 B (36 words/row -> 0 bank conflicts on LDS.32!)
        alignas(16) float s_ksc[64];          //    256 B
    };
    static_assert(sizeof(IdxFp8Tc16x64Smem) <= 18432u, "IdxFp8Tc16x64Smem must fit <= 18 KiB");
    __shared__ IdxFp8Tc16x64Smem sm;

    const uint32_t y_off = blockIdx.y * 16u;
    if (y_off >= batch || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;
    const uint32_t local_batch = min(16u, batch - y_off);
    const int32_t max_seq_signed = orig_base_pos + static_cast<int32_t>(y_off + local_batch);
    if (max_seq_signed <= budget) return;  // Entire 16-token group is dense -> zero work!

    const uint32_t max_blocks = static_cast<uint32_t>(max_seq_signed) >> 2;
    const uint32_t n_tiles = (max_blocks + 63u) >> 6;
    if (blockIdx.x >= n_tiles) return;

    const float* q_chunk = idx_qk_batch + static_cast<size_t>(y_off) * idx_qk_stride;
    float* scores_chunk = block_scores_batch + static_cast<size_t>(y_off) * scores_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t half_rot = n_rot >> 1;

    // Only missing heads need zero fragments; active heads are written by Q prep.
    for (uint32_t i = tid; i < 16u * (4u - idx_heads) * 32u; i += 256u) {
        const uint32_t word = i & 31u;
        const uint32_t row = i >> 5;
        const uint32_t step = row / (4u - idx_heads);
        const uint32_t h = idx_heads + row % (4u - idx_heads);
        reinterpret_cast<uint32_t*>(&sm.s_q[step][h][0])[word] = 0u;
    }
    const float qln0 = q_ln[lane];
    const float qln1 = q_ln[lane + 32u];
    const float qln2 = q_ln[lane + 64u];
    const float qln3 = q_ln[lane + 96u];

    // 1. 8-warp-parallel in-register RMSNorm + RoPE + FP8-E4M3 Q-prep for 16 tokens x 4 heads.
    const uint32_t total_qh = local_batch * idx_heads;
    for (uint32_t q_idx = wid; q_idx < total_qh; q_idx += 8u) {
        const uint32_t step = q_idx / idx_heads;
        const uint32_t h = q_idx - step * idx_heads;
        const int32_t cur_pos = orig_base_pos + static_cast<int32_t>(y_off + step);
        if (cur_pos + 1 <= budget) continue;

        const float* qr = q_chunk + static_cast<size_t>(step) * idx_qk_stride + static_cast<size_t>(h) * 128u;
        const float x0 = qr[lane];
        const float x1 = qr[lane + 32u];
        const float x2 = qr[lane + 64u];
        const float x3 = qr[lane + 96u];
        const float ss = warp_sum(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float y0 = x0 * inv_rms * qln0;
        float y1 = x1 * inv_rms * qln1;
        float y2 = x2 * inv_rms * qln2;
        float y3 = x3 * inv_rms * qln3;

        if (n_rot == 64u) {
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (lane % 3u)]
                                       : (cur_pos + rope_delta);
            float s_ang, c_ang;
            qsa_rope_sincos(p_axis, lane, theta_scale, s_ang, c_ang);
            const float r0 = y0 * c_ang - y1 * s_ang;
            const float r1 = y0 * s_ang + y1 * c_ang;
            y0 = r0;
            y1 = r1;
        } else if (n_rot > 0u) {
            auto pick_seg = [&](uint32_t seg_idx) -> float {
                return (seg_idx == 0u) ? y0 : ((seg_idx == 1u) ? y1 : ((seg_idx == 2u) ? y2 : y3));
            };
            float ny0 = y0, ny1 = y1, ny2 = y2, ny3 = y3;
#pragma unroll
            for (uint32_t seg = 0u; seg < 4u; ++seg) {
                const uint32_t d = seg * 32u + lane;
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const uint32_t p_seg = pair >> 5;
                    const uint32_t p_lane = pair & 31u;
                    const uint32_t q_seg = (pair + half_rot) >> 5;
                    const uint32_t q_lane = (pair + half_rot) & 31u;
                    const float a = __shfl_sync(0xffffffffu, pick_seg(p_seg), p_lane);
                    const float z = __shfl_sync(0xffffffffu, pick_seg(q_seg), q_lane);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    float s_ang, c_ang;
                    qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                    const float rv = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                    if (seg == 0u) ny0 = rv;
                    else if (seg == 1u) ny1 = rv;
                    else if (seg == 2u) ny2 = rv;
                    else ny3 = rv;
                }
            }
            y0 = ny0; y1 = ny1; y2 = ny2; y3 = ny3;
        }

        const float am = warp_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        const float qsc = fmaxf(am * (1.0f / 448.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        sm.s_q[step][h][lane + 0u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y0 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 32u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y1 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 64u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y2 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        sm.s_q[step][h][lane + 96u] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y3 * inv_qsc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0u) sm.s_qsc[step][h] = qsc;
    }
    __syncthreads();

    // 2. 8 warps = 2 M-groups (8 tokens = 2 M=16 tiles each) x 4 N-warps (16 K-blocks = 2 N=8 tiles each -> 64/tile).
    const uint32_t m_grp = wid >> 2;
    const uint32_t nw = wid & 3u;
    const uint32_t h_loc = grp & 3u;

    uint32_t bl_lo[2], bl_hi[2];
    bool valid_lo[2], valid_hi[2];
    uint32_t row_blocks_lo[2], row_blocks_hi[2];
    float qsc_lo[2], qsc_hi[2];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        const uint32_t tbase = m_grp * 8u + mt * 4u;
        bl_lo[mt] = tbase + (grp >> 2);
        bl_hi[mt] = tbase + 2u + (grp >> 2);
        valid_lo[mt] = false;
        valid_hi[mt] = false;
        row_blocks_lo[mt] = 0u;
        row_blocks_hi[mt] = 0u;
        if (bl_lo[mt] < local_batch) {
            const uint32_t sl = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(y_off + bl_lo[mt]) + 1);
            valid_lo[mt] = (static_cast<int32_t>(sl) > budget);
            row_blocks_lo[mt] = sl >> 2;
        }
        if (bl_hi[mt] < local_batch) {
            const uint32_t sl = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(y_off + bl_hi[mt]) + 1);
            valid_hi[mt] = (static_cast<int32_t>(sl) > budget);
            row_blocks_hi[mt] = sl >> 2;
        }
        qsc_lo[mt] = (valid_lo[mt] && h_loc < idx_heads) ? sm.s_qsc[bl_lo[mt]][h_loc] : 0.0f;
        qsc_hi[mt] = (valid_hi[mt] && h_loc < idx_heads) ? sm.s_qsc[bl_hi[mt]][h_loc] : 0.0f;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            qa[mt][ki][0] = valid_lo[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + t4 * 4u]) : 0u;
            qa[mt][ki][1] = valid_hi[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + t4 * 4u]) : 0u;
            qa[mt][ki][2] = valid_lo[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + 16u + t4 * 4u]) : 0u;
            qa[mt][ki][3] = valid_hi[mt] ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + 16u + t4 * 4u]) : 0u;
        }
    }
#endif

    // 3. Tile-strided loop over 64-block FP8 K_idx tiles (shared across all 16 queries x 4 heads!).
    for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const uint32_t gb = tile * 64u;
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t gl = wid + r * 8u;
            const uint32_t g = gb + gl;
            if (g < max_blocks) {
                const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                const uint32_t lb = g & QsaKvView::kPageIdxMask;
                reinterpret_cast<uint32_t*>(&sm.s_k[gl][0])[lane] =
                    reinterpret_cast<const uint32_t*>(ip + static_cast<size_t>(lb) * 128u)[lane];
                if (lane == 0u) {
                    sm.s_ksc[gl] = f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb]);
                }
            } else {
                reinterpret_cast<uint32_t*>(&sm.s_k[gl][0])[lane] = 0u;
                if (lane == 0u) sm.s_ksc[gl] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t kr = nw * 16u + nt * 8u + grp;
            const uint32_t c0 = nw * 16u + nt * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ksc0 = sm.s_ksc[c0];
            const float ksc1 = sm.s_ksc[c1];
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;

            float d0[2] = {0.0f, 0.0f};
            float d1[2] = {0.0f, 0.0f};
            float d2[2] = {0.0f, 0.0f};
            float d3[2] = {0.0f, 0.0f};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = ki * 32u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(d0[0], d1[0], d2[0], d3[0],
                                            qa[0][ki][0], qa[0][ki][1], qa[0][ki][2], qa[0][ki][3], b0, b1);
                mma_m16n8k32_fp8<UseQmmaSf>(d0[1], d1[1], d2[1], d3[1],
                                            qa[1][ki][0], qa[1][ki][1], qa[1][ki][2], qa[1][ki][3], b0, b1);
            }
#else
#pragma unroll
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                const uint32_t ko = ki * 16u;
                const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + t4 * 2u]));
                const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + 8u + t4 * 2u]));
#pragma unroll
                for (uint32_t mt = 0u; mt < 2u; ++mt) {
                    const uint32_t a0 = valid_lo[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + t4 * 2u])) : 0u;
                    const uint32_t a1 = valid_hi[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + t4 * 2u])) : 0u;
                    const uint32_t a2 = valid_lo[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo[mt]][h_loc][ko + 8u + t4 * 2u])) : 0u;
                    const uint32_t a3 = valid_hi[mt] ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi[mt]][h_loc][ko + 8u + t4 * 2u])) : 0u;
                    mma_m16n8k16_f16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                }
            }
#endif

#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                float r0 = fmaxf(0.0f, d0[mt] * qsc_lo[mt] * ksc0);
                float r1 = fmaxf(0.0f, d1[mt] * qsc_lo[mt] * ksc1);
                r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
                r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
                r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
                r1 += __shfl_xor_sync(0xffffffffu, r1, 8);

                float r2 = fmaxf(0.0f, d2[mt] * qsc_hi[mt] * ksc0);
                float r3 = fmaxf(0.0f, d3[mt] * qsc_hi[mt] * ksc1);
                r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
                r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
                r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
                r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

                if (valid_lo[mt] && h_loc == 0u) {
                    if (g0 < row_blocks_lo[mt] && g0 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_lo[mt]) * scores_stride + g0] = r0;
                    }
                    if (g1 < row_blocks_lo[mt] && g1 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_lo[mt]) * scores_stride + g1] = r1;
                    }
                }
                if (valid_hi[mt] && h_loc == 0u) {
                    if (g0 < row_blocks_hi[mt] && g0 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_hi[mt]) * scores_stride + g0] = r2;
                    }
                    if (g1 < row_blocks_hi[mt] && g1 < scores_stride) {
                        scores_chunk[static_cast<size_t>(bl_hi[mt]) * scores_stride + g1] = r3;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Phase 8B / v0.8 (inspired by qwengine 2.0 commit d134098, tuned for sm_120a 6-CTA/SM occupancy):
// Fused 12-bit + 10-bit + 10-bit Register-Cached Radix Top-K (256 threads = 8 warps, 1 CTA/row).
// Keeps all keys in warp-contiguous registers (reg_k[12], covers n_blocks <= 3072 / L <= 12,288)
// with ONLY 16.2 KiB SMEM -> 6 CTAs/SM = 1,536 threads/SM (100% occupancy on RTX 5060!).
// Fuses the 12-bit MSB histogram (4096 bins) directly into the single float4 load, runs at most
// two 10-bit refinement passes in registers (22-bit early exit), and compacts via 1-barrier
// warp-segment prefix sums!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EXTENSA_RADIX12_MIN_BLOCKS 6
#else
#define EXTENSA_RADIX12_MIN_BLOCKS 4
#endif

template <bool CompactBlocks>
__global__ void __launch_bounds__(256, EXTENSA_RADIX12_MIN_BLOCKS)
qsa_indexer_radix12_fused_kernel(const float* __restrict__ block_scores_batch,
                                 uint32_t scores_stride,
                                 int32_t* __restrict__ out_batch,
                                 int32_t orig_base_pos,
                                 int32_t budget) {
    const uint32_t step = blockIdx.x;
    const uint32_t seq_len = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step) + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (need_blocks == 0u) {
        if constexpr (!CompactBlocks) {
            if (tid < tail_len) {
                out_cells[tid] = static_cast<int32_t>((n_blocks << 2) + tid);
            }
        }
        return;
    }

    struct alignas(16) Radix12Smem {
        uint32_t hist[4096];   // 16,384 B (fits 6 CTAs/SM in 99 KiB SMEM!)
        uint32_t warp_cnt[8];  //     32 B
        uint32_t warp_gt[8];   //     32 B
        uint32_t warp_eq[8];   //     32 B
        uint32_t digit[3];     //     12 B
    };
    static_assert(sizeof(Radix12Smem) <= 16640u, "Radix12Smem must fit 6 CTAs/SM in 99 KiB SMEM");
    __shared__ Radix12Smem sh;

    // 1. Clear 4096 histogram bins via 4 uint4 stores/thread across 256 threads.
    auto* hist4 = reinterpret_cast<uint4*>(sh.hist);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        hist4[tid + i * 256u] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 2. Partition [0, n_blocks) into 8 warp-contiguous segments (aligned to 128 elements = 32 float4s).
    const uint32_t seg = (((n_blocks + 7u) >> 3) + 127u) & ~127u;
    const uint32_t seg_begin = wid * seg;
    const uint32_t seg_end = min(n_blocks, seg_begin + seg);
    const uint32_t n_seg = (seg_end > seg_begin) ? (seg_end - seg_begin) : 0u;
    const uint32_t n_chunks = (n_seg + 127u) >> 7;  // 0..3
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(block_scores) & 15u) == 0u);

    uint32_t reg_k[3][4];
#pragma unroll
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (ci < n_chunks) {
            const uint32_t base = seg_begin + ci * 128u + lane * 4u;
            if (aligned16 && base + 4u <= seg_end) {
                const float4 v4 = *reinterpret_cast<const float4*>(block_scores + base);
                const uint32_t k0 = f32_to_order_key(v4.x);
                const uint32_t k1 = f32_to_order_key(v4.y);
                const uint32_t k2 = f32_to_order_key(v4.z);
                const uint32_t k3 = f32_to_order_key(v4.w);
                reg_k[ci][0] = k0; reg_k[ci][1] = k1; reg_k[ci][2] = k2; reg_k[ci][3] = k3;
                atomicAdd(&sh.hist[k0 >> 20], 1u);
                atomicAdd(&sh.hist[k1 >> 20], 1u);
                atomicAdd(&sh.hist[k2 >> 20], 1u);
                atomicAdd(&sh.hist[k3 >> 20], 1u);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t idx = base + static_cast<uint32_t>(e);
                    if (idx < seg_end) {
                        const uint32_t k = f32_to_order_key(block_scores[idx]);
                        reg_k[ci][e] = k;
                        atomicAdd(&sh.hist[k >> 20], 1u);
                    } else {
                        reg_k[ci][e] = 0u;
                    }
                }
            }
        }
    }
    __syncthreads();

    // 3. 8-warp descending prefix scan over 4096 bins (zero h[16] register array -> <= 40 regs -> 6 CTAs/SM!).
    uint32_t rem_need = need_blocks;
    uint32_t bucket = 0u;
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    {
        const uint32_t grp_base = (255u - tid) * 4u;
        uint32_t local = 0u;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint4 v = hist4[grp_base + (3u - q)];
            local += (v.w + v.z) + (v.y + v.x);
        }
        uint32_t inclusive = local;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, inclusive, off);
            if (lane >= static_cast<uint32_t>(off)) inclusive += prev;
        }
        if (lane == 31u) sh.warp_cnt[wid] = inclusive;
        if (tid == 0u) { sh.digit[0] = 0u; sh.digit[1] = 0u; sh.digit[2] = 0u; }
        __syncthreads();
        uint32_t greater = inclusive - local;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) greater += sh.warp_cnt[w];
        }
        // Only the 1 winning thread (where greater < rem_need <= greater + local) inspects its 16 bins!
        if (greater < rem_need && greater + local >= rem_need) {
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint4 v = hist4[grp_base + (3u - q)];
                const uint32_t vals[4] = {v.w, v.z, v.y, v.x};
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (greater < rem_need && greater + vals[b] >= rem_need) {
                        sh.digit[0] = 4095u - (tid * 16u + q * 4u + b);
                        sh.digit[1] = greater;
                        sh.digit[2] = vals[b];
                    }
                    greater += vals[b];
                }
            }
        }
        __syncthreads();
        // Clear lower 1024 bins via 1 uint4 store/thread for upcoming 10-bit pass(es).
        hist4[tid] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        rem_need -= sh.digit[1];
        bucket = sh.digit[2];
        prefix = sh.digit[0] << 20;
        mask = 0xFFF00000u;
    }

    // 4. At most two 10-bit refinement passes in registers (direct atomicAdd on rare matches!).
    if (bucket != rem_need) {
        for (int shift = 10; shift >= 0; shift -= 10) {
#pragma unroll
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                if (ci < n_chunks) {
                    const uint32_t base = seg_begin + ci * 128u + lane * 4u;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t k = reg_k[ci][e];
                        if ((base + static_cast<uint32_t>(e)) < seg_end && ((k & mask) == prefix)) {
                            atomicAdd(&sh.hist[(k >> shift) & 1023u], 1u);
                        }
                    }
                }
            }
            __syncthreads();
            const uint4 v = hist4[255u - tid];
            const uint32_t local = (v.w + v.z) + (v.y + v.x);
            uint32_t inclusive = local;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, inclusive, off);
                if (lane >= static_cast<uint32_t>(off)) inclusive += prev;
            }
            if (lane == 31u) sh.warp_cnt[wid] = inclusive;
            if (tid == 0u) { sh.digit[0] = 0u; sh.digit[1] = 0u; sh.digit[2] = 0u; }
            __syncthreads();
            uint32_t greater = inclusive - local;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) greater += sh.warp_cnt[w];
            }
            if (greater < rem_need && greater + local >= rem_need) {
                const uint32_t b_base = 1023u - tid * 4u;
                const uint32_t hs[4] = {v.w, v.z, v.y, v.x};
#pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (greater < rem_need && greater + hs[b] >= rem_need) {
                        sh.digit[0] = b_base - b;
                        sh.digit[1] = greater;
                        sh.digit[2] = hs[b];
                    }
                    greater += hs[b];
                }
            }
            hist4[tid] = make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
            rem_need -= sh.digit[1];
            bucket = sh.digit[2];
            prefix |= sh.digit[0] << shift;
            mask |= 1023u << shift;
            if (bucket == rem_need) break;
        }
    }

    // 5. 8-warp register-bitmask segment compaction (strictly ascending, ONLY 1 barrier total!).
    uint32_t gt_mask = 0u;
    uint32_t eq_mask = 0u;
    uint32_t lane_gt = 0u;
    uint32_t lane_eq = 0u;
#pragma unroll
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (ci < n_chunks) {
            const uint32_t base = seg_begin + ci * 128u + lane * 4u;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const bool ok = (base + e) < seg_end;
                const uint32_t k = ok ? (reg_k[ci][e] & mask) : 0u;
                const bool is_gt = ok && (k > prefix);
                const bool is_eq = ok && (k == prefix);
                if (is_gt) { gt_mask |= (1u << (ci * 4u + e)); ++lane_gt; }
                if (is_eq) { eq_mask |= (1u << (ci * 4u + e)); ++lane_eq; }
            }
        }
    }
    uint32_t w_gt = lane_gt;
    uint32_t w_eq = lane_eq;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_gt += __shfl_xor_sync(0xffffffffu, w_gt, off);
        w_eq += __shfl_xor_sync(0xffffffffu, w_eq, off);
    }
    if (lane == 0u) {
        sh.warp_gt[wid] = w_gt;
        sh.warp_eq[wid] = w_eq;
    }
    __syncthreads();

    uint32_t eq_rank = 0u;
    uint32_t slot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wid) {
            const uint32_t we = sh.warp_eq[w];
            const uint32_t eq_left = (rem_need > eq_rank) ? (rem_need - eq_rank) : 0u;
            slot += sh.warp_gt[w] + min(we, eq_left);
            eq_rank += we;
        }
    }

#pragma unroll
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (ci < n_chunks) {
            const uint32_t g4 = (gt_mask >> (ci * 4u)) & 0xFu;
            const uint32_t e4 = (eq_mask >> (ci * 4u)) & 0xFu;
            const uint32_t my_eq = static_cast<uint32_t>(__popc(e4));
            uint32_t eq_inc = my_eq;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, eq_inc, off);
                if (lane >= static_cast<uint32_t>(off)) eq_inc += prev;
            }
            uint32_t cur_eq = eq_rank + (eq_inc - my_eq);
            uint32_t take4 = g4;
            if (e4 != 0u && cur_eq < rem_need) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if ((e4 >> e) & 1u) {
                        if (cur_eq < rem_need) take4 |= (1u << e);
                        ++cur_eq;
                    }
                }
            }
            const uint32_t my_tk = static_cast<uint32_t>(__popc(take4));
            uint32_t tk_inc = my_tk;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, tk_inc, off);
                if (lane >= static_cast<uint32_t>(off)) tk_inc += prev;
            }
            uint32_t dst_blk = slot + (tk_inc - my_tk);
            if (take4 != 0u) {
                const uint32_t base = seg_begin + ci * 128u + lane * 4u;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    if ((take4 >> e) & 1u) {
                        const int32_t c0 = static_cast<int32_t>((base + e) << 2);
                        if constexpr (CompactBlocks) {
                            out_cells[dst_blk++] = c0;
                        } else {
                            const uint32_t dst = (dst_blk++) << 2;
                            *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
                        }
                    }
                }
            }
            slot += __shfl_sync(0xffffffffu, tk_inc, 31);
            eq_rank += __shfl_sync(0xffffffffu, eq_inc, 31);
        }
    }

    if constexpr (!CompactBlocks) {
        if (tid < tail_len) {
            out_cells[(need_blocks << 2) + tid] = static_cast<int32_t>((n_blocks << 2) + tid);
        }
    }
}

#undef EXTENSA_RADIX12_MIN_BLOCKS

// Phase 8A: 4-Query-per-CTA Dense INT4-KV FP8-TC Attention + Fused Sigmoid Output Gate!
// 256 threads = 8 warps = 2 Q-groups (2 tokens = 16 Q rows each) x 4 D-warps (64 dims each).
// Shares ONE unioned s_k/s_vt tile across 4 consecutive queries (32 Q heads = 2x less KV load & dequant vs 2Q/CTA!),
// 1 block per warp (no inner step_b loop), 1 LDG.128 scale load/block, software-pipelined K & V prefetch,
// 8-warp parallel softmax (exp2f), and chunk-size-independent [0, 32, 64, ...] tiling!
// Grid: (h_kv, (batch + 3) / 4), Block: 256.
template <bool Fp8Q, bool Bf16GateOut, bool UseQmmaSf = true>
__global__ void __launch_bounds__(256, 2)
qsa_prefill_dense_i4_tc_4q_kernel(const void* __restrict__ q_in,
                                  const float* __restrict__ q_sc_in,
                                  const int8_t* __restrict__ k_cache,
                                  const uint16_t* __restrict__ k_scales,
                                  const int8_t* __restrict__ v_cache,
                                  const uint16_t* __restrict__ v_scales,
                                  const void* __restrict__ q_full_in,
                                  void* __restrict__ out_in,
                                  int32_t base_pos,
                                  uint32_t batch,
                                  uint32_t h_q,
                                  uint32_t h_kv,
                                  QsaKvView kv) {
    union QsaDense4QSmem {
        alignas(16) uint8_t s_q_init[32][256];      //  8,192 B (only used if !Fp8Q)
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];   //  8,704 B (0-way bank conflicts!)
                alignas(16) uint32_t s_vt[4][520];  //  8,320 B (0-way bank-conflict swizzled V^T!)
            } kv_tile;                              //  8,704 B
            alignas(16) float s_sp[2][4][16][33];   // 16,896 B (2 Q-groups x 4 D-warps x 16 rows x 33)
            alignas(16) float s_al[32];             //    128 B
            alignas(16) uint16_t s_ksc[32][8];      //    512 B (FP16 scales -> 16B aligned rows!)
            alignas(16) uint16_t s_vsc[32][8];      //    512 B
        } kv;                                       // 26,752 B
        alignas(16) float s_out[16][256];           // 16,384 B (two sequential 16-row epilogue passes)
    };
    static_assert(sizeof(QsaDense4QSmem) <= 27648u, "QsaDense4QSmem must fit 3 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaDense4QSmem sm;
    __shared__ float s_qsc[32];
    __shared__ float s_inv_l[32];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step_base = blockIdx.y * 4u;
    if (step_base >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;       // 0..7
    const uint32_t q_grp = wid >> 2;     // 0 or 1
    const uint32_t d_grp = wid & 3u;     // 0..3 (64 dims each)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;      // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;
    const uint32_t h_sub = lane >> 3;    // 0..3 (4-warp softmax head)
    const uint32_t t8 = lane & 7u;       // 0..7 (4-warp softmax col)

    const uint32_t step_a = step_base + q_grp * 2u;
    const uint32_t step_b = step_a + 1u;
    const bool has_a = (step_a < batch);
    const bool has_b = (step_b < batch);

    const int32_t seq_len_a = has_a ? (base_pos + static_cast<int32_t>(step_a) + 1) : 0;
    const int32_t seq_len_b = has_b ? (base_pos + static_cast<int32_t>(step_b) + 1) : 0;
    const uint32_t last_step = min(batch - 1u, step_base + 3u);
    const int32_t n_toks = base_pos + static_cast<int32_t>(last_step) + 1;
    if (n_toks <= 0) return;

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;  // log2(e) / sqrt(256)

    // 0. Load pre-quantized FP8 Q directly into registers (0 SMEM/barriers!) or quantize FP32 Q.
    const uint32_t sm_row = d_grp * 4u + h_sub;  // 0..15 within q_grp
    const bool sm_is_b = (d_grp >= 2u);
    const uint32_t sm_step = sm_is_b ? step_b : step_a;
    const bool sm_has = sm_is_b ? has_b : has_a;
    const uint32_t sm_h_abs = kvh * 8u + (d_grp & 1u) * 4u + h_sub;
    const int32_t sm_seq_len = sm_is_b ? seq_len_b : seq_len_a;
    float sm_qsc = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#else
    uint32_t qa16[4][4];
#endif

    if constexpr (Fp8Q) {
        const auto* q_fp8_all = static_cast<const uint8_t*>(q_in);
        const uint32_t h_abs = kvh * 8u + grp;
        const uint8_t* qp_a = has_a ? (q_fp8_all + (static_cast<size_t>(step_a) * h_q + h_abs) * 256u) : nullptr;
        const uint8_t* qp_b = has_b ? (q_fp8_all + (static_cast<size_t>(step_b) * h_q + h_abs) * 256u) : nullptr;
        sm_qsc = sm_has ? (q_sc_in[static_cast<size_t>(sm_step) * h_q + sm_h_abs] * kAttnScaleLog2) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = has_a ? *reinterpret_cast<const uint32_t*>(qp_a + ko + t4 * 4u) : 0u;
            qa[ki][1] = has_b ? *reinterpret_cast<const uint32_t*>(qp_b + ko + t4 * 4u) : 0u;
            qa[ki][2] = has_a ? *reinterpret_cast<const uint32_t*>(qp_a + ko + 16u + t4 * 4u) : 0u;
            qa[ki][3] = has_b ? *reinterpret_cast<const uint32_t*>(qp_b + ko + 16u + t4 * 4u) : 0u;
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = has_a ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_a + ko + t4 * 2u)) : 0u;
            qa16[ki][1] = has_b ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_b + ko + t4 * 2u)) : 0u;
            qa16[ki][2] = has_a ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_a + ko + 8u + t4 * 2u)) : 0u;
            qa16[ki][3] = has_b ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp_b + ko + 8u + t4 * 2u)) : 0u;
        }
#endif
    } else {
        const auto* q_all = static_cast<const float*>(q_in);
        for (uint32_t r = wid; r < 32u; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = step_base + q_slot;
            if (st < batch) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
                const float4 q0 = *reinterpret_cast<const float4*>(qp);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
                float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                qm = warp_max(qm);
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                const float inv = 1.0f / qsc;
                const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
                const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
                const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
                const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) =
                    make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                               static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if (lane == 0u) s_qsc[r] = qsc;
            } else {
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) = make_uint2(0u, 0u);
                if (lane == 0u) s_qsc[r] = 0.0f;
            }
        }
        __syncthreads();
        sm_qsc = s_qsc[q_grp * 16u + sm_row] * kAttnScaleLog2;
        const uint32_t r_a = q_grp * 16u + grp;
        const uint32_t r_b = q_grp * 16u + 8u + grp;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_a][ko + t4 * 4u]);
            qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_b][ko + t4 * 4u]);
            qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_a][ko + 16u + t4 * 4u]);
            qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[r_b][ko + 16u + t4 * 4u]);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_a][ko + t4 * 2u]));
            qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_b][ko + t4 * 2u]));
            qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_a][ko + 8u + t4 * 2u]));
            qa16[ki][3] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[r_b][ko + 8u + t4 * 2u]));
        }
#endif
        __syncthreads();
    }

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.kv_tile.s_vt[d_w4][0];
    const uint32_t b_idx = wid;
    const int32_t t_base = static_cast<int32_t>(b_idx * 4u);

    auto load_k_blk = [&](int32_t off_tile, uint32_t pk_out[4], uint4& ksc_out) {
        const int32_t abs_base = off_tile + t_base;
        if (abs_base < n_toks) {
            const uint8_t* pg = (kv.pages != nullptr)
                                    ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                    : nullptr;
            const uint8_t* k_base = pg ? (pg + QsaKvView::kQ4KDataOff) : reinterpret_cast<const uint8_t*>(k_cache);
            const uint16_t* ks_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) : k_scales;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t t = abs_base + j;
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    pk_out[j] = reinterpret_cast<const uint32_t*>(k_base + ridx * 128u)[lane];
                } else {
                    pk_out[j] = 0u;
                }
            }
            if (lane < 4u) {
                const int32_t t = abs_base + static_cast<int32_t>(lane);
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    ksc_out = *reinterpret_cast<const uint4*>(ks_base + ridx * 8u);
                } else {
                    ksc_out = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            pk_out[0] = 0u; pk_out[1] = 0u; pk_out[2] = 0u; pk_out[3] = 0u;
            if (lane < 4u) ksc_out = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_v_blk = [&](int32_t off_tile, uint32_t pv_out[4], uint4& vsc_out) {
        const int32_t abs_base = off_tile + t_base;
        if (abs_base < n_toks) {
            const uint8_t* pg = (kv.pages != nullptr)
                                    ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                    : nullptr;
            const uint8_t* v_base = pg ? (pg + QsaKvView::kQ4VDataOff) : reinterpret_cast<const uint8_t*>(v_cache);
            const uint16_t* vs_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) : v_scales;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t t = abs_base + j;
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    pv_out[j] = reinterpret_cast<const uint32_t*>(v_base + ridx * 128u)[lane];
                } else {
                    pv_out[j] = 0u;
                }
            }
            if (lane < 4u) {
                const int32_t t = abs_base + static_cast<int32_t>(lane);
                if (t < n_toks) {
                    const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                               : static_cast<uint32_t>(t)) * h_kv + kvh;
                    vsc_out = *reinterpret_cast<const uint4*>(vs_base + ridx * 8u);
                } else {
                    vsc_out = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            pv_out[0] = 0u; pv_out[1] = 0u; pv_out[2] = 0u; pv_out[3] = 0u;
            if (lane < 4u) vsc_out = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    // Prologue: load tile 0 K -> s_k/s_ksc, issue tile 0 V -> kv_reg/sc_reg.
    uint32_t kv_reg[4];
    uint4 sc_reg = make_uint4(0u, 0u, 0u, 0u);
    load_k_blk(0, kv_reg, sc_reg);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
            make_uint2(int4x4_to_fp8x4(kv_reg[j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[j] >> 16));
    }
    if (lane < 4u) {
        *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + static_cast<int32_t>(lane)][0]) = sc_reg;
    }
    load_v_blk(0, kv_reg, sc_reg);
    __syncthreads();

    // 1. Software-pipelined CTA-uniform loop over 32-token dense KV tiles [0, 32, 64, ...].
    for (int32_t off = 0; off < n_toks; off += 32) {
        // Step 1: QK^T (overlapped with in-flight V prefetch in kv_reg/sc_reg!).
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = f16_to_f32(sm.kv.s_ksc[c0][g]);
                const float ksc1 = f16_to_f32(sm.kv.s_ksc[c1][g]);
                ps0[nb][0] = fmaf(t0, ksc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, ksc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, ksc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, ksc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[q_grp][d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[q_grp][d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[q_grp][d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[q_grp][d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        __syncthreads();  // s_k is dead -> safe to write s_vt; s_sp ready for softmax!

        // Step 2: All 8 warps run parallel softmax (4 heads/warp) + transpose V into unioned s_vt + store s_vsc!
        {
            const int32_t n_t_q = min(32, max(0, sm_seq_len - off));
            float sv[4];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float s = (sm.kv.s_sp[q_grp][0][sm_row][c] + sm.kv.s_sp[q_grp][1][sm_row][c] +
                                 sm.kv.s_sp[q_grp][2][sm_row][c] + sm.kv.s_sp[q_grp][3][sm_row][c]) * sm_qsc;
                sv[j] = (static_cast<int32_t>(c) < n_t_q) ? s : -1e30f;
                rmax = fmaxf(rmax, sv[j]);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float e = (has && static_cast<int32_t>(c) < n_t_q) ? exp2f(sv[j] - nm) : 0.0f;
                rsum += e;
                sm.kv.s_sp[q_grp][0][sm_row][c] = e;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t8 == 0u) sm.kv.s_al[q_grp * 16u + sm_row] = alpha;
        }
        qsa_store_vt_blk4(vt_dst, d_loc0, b_idx, kv_reg[0], kv_reg[1], kv_reg[2], kv_reg[3]);
        if (lane < 4u) {
            *reinterpret_cast<uint4*>(&sm.kv.s_vsc[t_base + static_cast<int32_t>(lane)][0]) = sc_reg;
        }
        __syncthreads();  // s_vt, s_vsc, s_sp[q_grp][0], s_al all ready!

        // Step 3: Prefetch NEXT tile's K into kv_reg/sc_reg BEFORE PV so L2/DRAM latency hides behind PV MMAs!
        const int32_t next_off = off + 32;
        if (next_off < n_toks) {
            load_k_blk(next_off, kv_reg, sc_reg);
        }

        const float alpha0 = sm.kv.s_al[q_grp * 16u + grp];
        const float alpha1 = sm.kv.s_al[q_grp * 16u + 8u + grp];
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = f16_to_f32(sm.kv.s_vsc[k0 + j][g]);
                const float vsc1 = f16_to_f32(sm.kv.s_vsc[k1 + j][g]);
                p0a[j] = sm.kv.s_sp[q_grp][0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[q_grp][0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[q_grp][0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[q_grp][0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = f16_to_f32(sm.kv.s_vsc[ka + 0u][g]);
                const float va1 = f16_to_f32(sm.kv.s_vsc[ka + 1u][g]);
                const float vb0 = f16_to_f32(sm.kv.s_vsc[kb + 0u][g]);
                const float vb1 = f16_to_f32(sm.kv.s_vsc[kb + 1u][g]);
                pv0[sk][0] = sm.kv.s_sp[q_grp][0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[q_grp][0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[q_grp][0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[q_grp][0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[q_grp][0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[q_grp][0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[q_grp][0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[q_grp][0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t w_lo = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }
        __syncthreads();  // PV done reading s_vt!

        // Step 4: Convert prefetched next K -> s_k/s_ksc and issue next V prefetch -> kv_reg/sc_reg!
        if (next_off < n_toks) {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(kv_reg[j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[j] >> 16));
            }
            if (lane < 4u) {
                *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + static_cast<int32_t>(lane)][0]) = sc_reg;
            }
            load_v_blk(next_off, kv_reg, sc_reg);
            __syncthreads();
        }
    }

    // 2. Direct fused normalization + sigmoid output gate into out (2 passes of 16 rows reusing s_out[16][256]).
    if (t8 == 0u) {
        s_inv_l[q_grp * 16u + sm_row] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = s_inv_l[q_grp * 16u + grp];
    const float inv_l1 = s_inv_l[q_grp * 16u + 8u + grp];

#pragma unroll
    for (uint32_t qg = 0u; qg < 2u; ++qg) {
        const uint32_t qg_step0 = step_base + qg * 2u;
        if (qg_step0 >= batch) break;
        const bool qg_has1 = (qg_step0 + 1u < batch);
        if (q_grp == qg) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
                sm.s_out[grp][d0 + 0u] = o0[dt][0] * inv_l0;
                sm.s_out[grp][d0 + 1u] = o0[dt][1] * inv_l0;
                if (qg_has1) {
                    sm.s_out[8u + grp][d0 + 0u] = o1[dt][0] * inv_l1;
                    sm.s_out[8u + grp][d0 + 1u] = o1[dt][1] * inv_l1;
                }
            }
        }
        __syncthreads();
        const uint32_t n_rows = qg_has1 ? 16u : 8u;
        for (uint32_t r = wid; r < n_rows; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = qg_step0 + q_slot;
            const uint32_t h_abs = kvh * 8u + h_loc;
            if constexpr (Bf16GateOut) {
                const uint16_t* gate_ptr = static_cast<const uint16_t*>(q_full_in) +
                                           (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
                uint16_t* dst = static_cast<uint16_t*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = qsa_f32_to_bf16(sm.s_out[r][d] * qsa_fast_sigmoidf(bf16_to_f32(gate_ptr[d])));
                }
            } else {
                const float* gate_ptr = static_cast<const float*>(q_full_in) +
                                        (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
                float* dst = static_cast<float*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t d = j * 32u + lane;
                    dst[d] = sm.s_out[r][d] * qsa_fast_sigmoidf(gate_ptr[d]);
                }
            }
        }
        if (qg == 0u) __syncthreads();
    }
}

// Phase 8A: Pipelined 2-Query-per-CTA Sparse/Mixed INT4-KV FP8-TC Attention + Fused Sigmoid Gate!
// Upgrades over Phase 7C 2Q kernel:
//   1. Unioned s_k / s_vt + FP16 s_ksc / s_vsc -> SMEM 27.6 KB -> 18.8 KB (__launch_bounds__(128, 4) -> 4 CTAs/SM!)
//   2. Coalesced 64-block SMEM staging (s_sel0/s_sel1) + overlapped next-tile merge (eliminates thread-0 stall & 1 barrier!)
//   3. Software-pipelined K (overlapped with PV) & V (overlapped with QK^T) + 1 LDG.128 scale load per block!
//   4. 4-warp parallel softmax (all 4 warps active, exp2f with folded log2(e))!
//   5. Optional pre-quantized FP8 Q, BF16 gate/output, and compact block-base input (4x less block-list traffic)!
// Grid: (h_kv, (batch + 1) / 2), Block: 128.
template <bool Fp8Q, bool Bf16GateOut, bool CompactBlocks, bool UseQmmaSf = true>
__global__ void __launch_bounds__(128, 4)
qsa_prefill_sparse_i4_tc_2q_v2_kernel(const void* __restrict__ q_in,
                                      const float* __restrict__ q_sc_in,
                                      const int8_t* __restrict__ k_cache,
                                      const uint16_t* __restrict__ k_scales,
                                      const int8_t* __restrict__ v_cache,
                                      const uint16_t* __restrict__ v_scales,
                                      const void* __restrict__ q_full_in,
                                      void* __restrict__ out_in,
                                      int32_t base_pos,
                                      uint32_t batch,
                                      uint32_t h_q,
                                      uint32_t h_kv,
                                      const int32_t* __restrict__ selected_batch,
                                      int32_t budget,
                                      QsaKvView kv) {
    union QsaSparse2QV2Smem {
        alignas(16) uint8_t s_q_init[16][256];      //  4,096 B (only used if !Fp8Q)
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];   //  8,704 B (0-way bank conflicts!)
                alignas(16) uint32_t s_vt[4][520];  //  8,320 B (0-way bank-conflict swizzled V^T!)
            } kv_tile;                              //  8,704 B
            alignas(16) float s_sp[4][16][33];      //  8,448 B
            alignas(16) float s_al[16];             //     64 B
            alignas(16) uint16_t s_ksc[32][8];      //    512 B
            alignas(16) uint16_t s_vsc[32][8];      //    512 B
            alignas(16) int32_t s_blk[2][8];        //     64 B (double-buffered block schedule)
            uint32_t s_m0[2];                       //      8 B
            uint32_t s_m1[2];                       //      8 B
            int32_t s_nb[2];                        //      8 B
            alignas(16) int32_t s_sel0[64];         //    256 B (coalesced 64-block SMEM cache)
            alignas(16) int32_t s_sel1[64];         //    256 B
            int32_t s_i0;                           //      4 B
            int32_t s_i1;                           //      4 B
            int32_t s_tail_pending;                 //      4 B
        } kv;                                       // 18,856 B
        alignas(16) float s_out[16][256];           // 16,384 B
    };
    static_assert(sizeof(QsaSparse2QV2Smem) <= 20480u, "QsaSparse2QV2Smem must fit 4 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaSparse2QV2Smem sm;
    __shared__ float s_qsc[16];
    __shared__ float s_inv_l[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step0 = blockIdx.y * 2u;
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t h_sub = lane >> 3;
    const uint32_t t8 = lane & 7u;

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = has_q1 ? (seq_len0 + 1) : 0;
    const int32_t max_valid_tok = has_q1 ? seq_len1 : seq_len0;
    if (max_valid_tok <= 0) return;

    const bool use_sp0 = (selected_batch != nullptr && budget > 0 && seq_len0 > budget);
    const bool use_sp1 = (has_q1 && selected_batch != nullptr && budget > 0 && seq_len1 > budget);
    const size_t sel_stride = CompactBlocks ? static_cast<size_t>(static_cast<uint32_t>(budget) >> 2)
                                            : static_cast<size_t>(static_cast<uint32_t>(budget));
    const int32_t* sel0 = use_sp0 ? (selected_batch + static_cast<size_t>(step0) * sel_stride) : nullptr;
    const int32_t* sel1 = use_sp1 ? (selected_batch + static_cast<size_t>(step1) * sel_stride) : nullptr;

    const int32_t tail0 = seq_len0 & 3;
    const int32_t tail1 = has_q1 ? (seq_len1 & 3) : 0;
    const int32_t n_blk0 = use_sp0 ? ((budget - tail0) >> 2) : (seq_len0 >> 2);
    const int32_t n_blk1 = has_q1 ? (use_sp1 ? ((budget - tail1) >> 2) : (seq_len1 >> 2)) : 0;
    const int32_t tail_blk = (tail0 > 0) ? (seq_len0 & ~3) : ((tail1 > 0) ? (seq_len1 & ~3) : -1);

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;
    const uint32_t sm_row = d_grp * 4u + h_sub;  // 0..15 (d_grp<2 -> step0, d_grp>=2 -> step1)
    const bool sm_is_q1 = (d_grp >= 2u);
    const uint32_t sm_step = sm_is_q1 ? step1 : step0;
    const bool sm_has = sm_is_q1 ? has_q1 : true;
    const uint32_t sm_h_abs = kvh * 8u + (d_grp & 1u) * 4u + h_sub;
    float sm_qsc = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#else
    uint32_t qa16[4][4];
#endif

    if constexpr (Fp8Q) {
        const auto* q_fp8_all = static_cast<const uint8_t*>(q_in);
        const uint32_t h_abs = kvh * 8u + grp;
        const uint8_t* qp0 = q_fp8_all + (static_cast<size_t>(step0) * h_q + h_abs) * 256u;
        const uint8_t* qp1 = has_q1 ? (q_fp8_all + (static_cast<size_t>(step1) * h_q + h_abs) * 256u) : nullptr;
        sm_qsc = sm_has ? (q_sc_in[static_cast<size_t>(sm_step) * h_q + sm_h_abs] * kAttnScaleLog2) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = *reinterpret_cast<const uint32_t*>(qp0 + ko + t4 * 4u);
            qa[ki][1] = has_q1 ? *reinterpret_cast<const uint32_t*>(qp1 + ko + t4 * 4u) : 0u;
            qa[ki][2] = *reinterpret_cast<const uint32_t*>(qp0 + ko + 16u + t4 * 4u);
            qa[ki][3] = has_q1 ? *reinterpret_cast<const uint32_t*>(qp1 + ko + 16u + t4 * 4u) : 0u;
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp0 + ko + t4 * 2u));
            qa16[ki][1] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp1 + ko + t4 * 2u)) : 0u;
            qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp0 + ko + 8u + t4 * 2u));
            qa16[ki][3] = has_q1 ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(qp1 + ko + 8u + t4 * 2u)) : 0u;
        }
#endif
    } else {
        const auto* q_all = static_cast<const float*>(q_in);
        for (uint32_t r = d_grp; r < 16u; r += 4u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            if (q_slot == 0u || has_q1) {
                const uint32_t st = step0 + q_slot;
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
                const float4 q0 = *reinterpret_cast<const float4*>(qp);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
                float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                qm = warp_max(qm);
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                const float inv = 1.0f / qsc;
                const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
                const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
                const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
                const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) =
                    make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                               static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if (lane == 0u) s_qsc[r] = qsc;
            } else {
                *reinterpret_cast<uint2*>(&sm.s_q_init[r][lane * 8u]) = make_uint2(0u, 0u);
                if (lane == 0u) s_qsc[r] = 0.0f;
            }
        }
        __syncthreads();
        sm_qsc = s_qsc[sm_row] * kAttnScaleLog2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
            qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + t4 * 4u]);
            qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
            qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + 16u + t4 * 4u]);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 16u;
            qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
            qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + t4 * 2u]));
            qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
            qa16[ki][3] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + 8u + t4 * 2u]));
        }
#endif
        __syncthreads();
    }

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.kv_tile.s_vt[d_w4][0];

    int32_t base0 = 0;
    int32_t base1 = 0;

    auto merge_next_tile = [&](uint32_t dst_buf) {
        const int32_t i0_in = sm.kv.s_i0;
        const int32_t i1_in = sm.kv.s_i1;
        const bool tail_pend_in = (sm.kv.s_tail_pending != 0);
        {
            const int32_t off0 = i0_in - base0;
            const int32_t off1 = i1_in - base1;
            const bool can_merge16 =
                (i0_in + 8 <= n_blk0) && (i1_in + 8 <= n_blk1) &&
                (off0 >= 0 && off0 + 8 <= 64) && (off1 >= 0 && off1 + 8 <= 64) &&
                (!tail_pend_in || (sm.kv.s_sel0[off0 + 7] < tail_blk && sm.kv.s_sel1[off1 + 7] < tail_blk));
            if (can_merge16) {
                // Parallel 16-lane sorted-union merge (ported from qwengine 2.0 commit 356106b).
                // Inclusion-exclusion rank in A u B: rank(A[i]) = i + |B < A[i]| - |A n B < A[i]|.
                if (tid < 16u) {
                    const uint32_t is_b = tid >> 3;
                    const uint32_t idx = tid & 7u;
                    const int32_t* mine = is_b ? (sm.kv.s_sel1 + off1) : (sm.kv.s_sel0 + off0);
                    const int32_t* other = is_b ? (sm.kv.s_sel0 + off0) : (sm.kv.s_sel1 + off1);
                    const int32_t val = mine[idx];
                    int32_t lo = 0;
                    if (other[lo + 4] < val) lo += 4;
                    if (other[lo + 2] < val) lo += 2;
                    if (other[lo + 1] < val) lo += 1;
                    if (other[lo] < val) lo += 1;
                    const bool has_eq = (lo < 8) && (other[lo] == val);
                    const uint32_t eq_ballot = __ballot_sync(0xFFFFu, has_eq);
                    const uint32_t my_eq_mask = is_b ? (eq_ballot >> 8) : (eq_ballot & 0xFFu);
                    const int32_t dups_before = __popc(my_eq_mask & ((1u << idx) - 1u));
                    const int32_t rank = static_cast<int32_t>(idx) + lo - dups_before;
                    const uint32_t cons = __ballot_sync(0xFFFFu, rank < 8);
                    if (rank < 8 && (!is_b || !has_eq)) {
                        sm.kv.s_blk[dst_buf][rank] = val;
                    }
                    uint32_t m0_lane = (!is_b && rank < 8) ? (0xFu << (rank * 4)) : 0u;
                    uint32_t m1_lane = (is_b && rank < 8) ? (0xFu << (rank * 4)) : 0u;
#pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        m0_lane |= __shfl_xor_sync(0xFFFFu, m0_lane, sh);
                        m1_lane |= __shfl_xor_sync(0xFFFFu, m1_lane, sh);
                    }
                    if (tid == 0u) {
                        sm.kv.s_i0 = i0_in + __popc(cons & 0xFFu);
                        sm.kv.s_i1 = i1_in + __popc(cons >> 8);
                        sm.kv.s_m0[dst_buf] = m0_lane;
                        sm.kv.s_m1[dst_buf] = m1_lane;
                        sm.kv.s_nb[dst_buf] = 8;
                    }
                }
                return;
            }
        }
        if (tid == 0u) {
            int32_t i0 = i0_in;
            int32_t i1 = i1_in;
            bool tail_pend = tail_pend_in;
            uint32_t m0 = 0u;
            uint32_t m1 = 0u;
            int32_t nb_tile = 0;
            while (nb_tile < 8 && (i0 < n_blk0 || i1 < n_blk1)) {
                const int32_t b0 = (i0 < n_blk0) ? sm.kv.s_sel0[i0 - base0] : 0x7FFFFFFF;
                const int32_t b1 = (i1 < n_blk1) ? sm.kv.s_sel1[i1 - base1] : 0x7FFFFFFF;
                const int32_t bm = (b0 < b1) ? b0 : b1;
                sm.kv.s_blk[dst_buf][nb_tile] = bm;
                if (b0 == bm) {
                    m0 |= (0xFu << (nb_tile * 4));
                    ++i0;
                }
                if (b1 == bm) {
                    m1 |= (0xFu << (nb_tile * 4));
                    ++i1;
                }
                if (tail_pend && bm == tail_blk) {
                    if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                    tail_pend = false;
                }
                ++nb_tile;
            }
            if (nb_tile < 8 && tail_pend) {
                sm.kv.s_blk[dst_buf][nb_tile] = tail_blk;
                if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                if (tail1 > 0) m1 |= (((1u << tail1) - 1u) << (nb_tile * 4));
                tail_pend = false;
                ++nb_tile;
            }
            sm.kv.s_i0 = i0;
            sm.kv.s_i1 = i1;
            sm.kv.s_tail_pending = tail_pend ? 1 : 0;
            sm.kv.s_m0[dst_buf] = m0;
            sm.kv.s_m1[dst_buf] = m1;
            sm.kv.s_nb[dst_buf] = nb_tile;
        }
    };

    auto load_k_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pk_out[2][4], uint4 ksc_out[2]) {
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* k_base = pg ? (pg + QsaKvView::kQ4KDataOff) : reinterpret_cast<const uint8_t*>(k_cache);
                const uint16_t* ks_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) : k_scales;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t = abs_base + j;
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        pk_out[step_b][j] = reinterpret_cast<const uint32_t*>(k_base + ridx * 128u)[lane];
                    } else {
                        pk_out[step_b][j] = 0u;
                    }
                }
                if (lane < 4u) {
                    const int32_t t = abs_base + static_cast<int32_t>(lane);
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        ksc_out[step_b] = *reinterpret_cast<const uint4*>(ks_base + ridx * 8u);
                    } else {
                        ksc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                pk_out[step_b][0] = 0u; pk_out[step_b][1] = 0u; pk_out[step_b][2] = 0u; pk_out[step_b][3] = 0u;
                if (lane < 4u) ksc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_v_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pv_out[2][4], uint4 vsc_out[2]) {
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* v_base = pg ? (pg + QsaKvView::kQ4VDataOff) : reinterpret_cast<const uint8_t*>(v_cache);
                const uint16_t* vs_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) : v_scales;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t = abs_base + j;
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        pv_out[step_b][j] = reinterpret_cast<const uint32_t*>(v_base + ridx * 128u)[lane];
                    } else {
                        pv_out[step_b][j] = 0u;
                    }
                }
                if (lane < 4u) {
                    const int32_t t = abs_base + static_cast<int32_t>(lane);
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        vsc_out[step_b] = *reinterpret_cast<const uint4*>(vs_base + ridx * 8u);
                    } else {
                        vsc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                pv_out[step_b][0] = 0u; pv_out[step_b][1] = 0u; pv_out[step_b][2] = 0u; pv_out[step_b][3] = 0u;
                if (lane < 4u) vsc_out[step_b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Prologue: stage first 64 blocks of sel0/sel1 into SMEM, merge tile 0, load tile 0 K -> s_k, prefetch tile 0 V.
    if (tid < 64u) {
        const int32_t idx = static_cast<int32_t>(tid);
        if (idx < n_blk0) {
            sm.kv.s_sel0[tid] = sel0 ? (CompactBlocks ? sel0[idx] : sel0[idx * 4]) : (idx * 4);
        }
    } else {
        const int32_t idx = static_cast<int32_t>(tid - 64u);
        if (idx < n_blk1) {
            sm.kv.s_sel1[tid - 64u] = sel1 ? (CompactBlocks ? sel1[idx] : sel1[idx * 4]) : (idx * 4);
        }
    }
    if (tid == 0u) {
        sm.kv.s_i0 = 0;
        sm.kv.s_i1 = 0;
        sm.kv.s_tail_pending = (tail_blk >= 0) ? 1 : 0;
    }
    __syncthreads();
    merge_next_tile(0u);
    __syncthreads();

    uint32_t kv_reg[2][4];
    uint4 sc_reg[2];
    sc_reg[0] = make_uint4(0u, 0u, 0u, 0u);
    sc_reg[1] = make_uint4(0u, 0u, 0u, 0u);
    uint32_t cur_buf = 0u;
    int32_t cur_nb = sm.kv.s_nb[0];
    if (cur_nb > 0) {
        load_k_tile(0u, cur_nb, kv_reg, sc_reg);
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t t_base = (d_grp + step_b * 4u) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(kv_reg[step_b][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[step_b][j] >> 16));
            }
            if (lane < 4u) {
                *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + lane][0]) = sc_reg[step_b];
            }
        }
        load_v_tile(0u, cur_nb, kv_reg, sc_reg);
        __syncthreads();
    }

    // 1. Software-pipelined sorted-union 32-token tile loop.
    while (cur_nb > 0) {
        const uint32_t next_buf = cur_buf ^ 1u;

        // Step 1: QK^T (overlapped with in-flight V prefetch in kv_reg/sc_reg) + coalesced s_sel refill if needed!
        float ps0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.kv_tile.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.kv_tile.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = f16_to_f32(sm.kv.s_ksc[c0][g]);
                const float ksc1 = f16_to_f32(sm.kv.s_ksc[c1][g]);
                ps0[nb][0] = fmaf(t0, ksc0, ps0[nb][0]);
                ps0[nb][1] = fmaf(t1, ksc1, ps0[nb][1]);
                ps1[nb][0] = fmaf(t2, ksc0, ps1[nb][0]);
                ps1[nb][1] = fmaf(t3, ksc1, ps1[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps0[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps0[nb][1];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 0u] = ps1[nb][0];
            sm.kv.s_sp[d_grp][8u + grp][c0 + 1u] = ps1[nb][1];
        }
        // Coalesced refill of s_sel0 / s_sel1 before Barrier #1 (only ~1 in 10 tiles!).
        // base0/base1 are CTA-uniform registers so all 4 warps agree on refill without racing on SMEM!
        const int32_t cur_i0 = sm.kv.s_i0;
        const int32_t cur_i1 = sm.kv.s_i1;
        if (base0 + 64 < n_blk0 && cur_i0 + 8 > base0 + 64) {
            if (tid < 64u) {
                const int32_t idx = cur_i0 + static_cast<int32_t>(tid);
                if (idx < n_blk0) {
                    sm.kv.s_sel0[tid] = sel0 ? (CompactBlocks ? sel0[idx] : sel0[idx * 4]) : (idx * 4);
                }
            }
            base0 = cur_i0;
        }
        if (base1 + 64 < n_blk1 && cur_i1 + 8 > base1 + 64) {
            if (tid >= 64u) {
                const int32_t idx = cur_i1 + static_cast<int32_t>(tid - 64u);
                if (idx < n_blk1) {
                    sm.kv.s_sel1[tid - 64u] = sel1 ? (CompactBlocks ? sel1[idx] : sel1[idx * 4]) : (idx * 4);
                }
            }
            base1 = cur_i1;
        }
        __syncthreads();  // s_k is dead -> safe to write s_vt; s_sp & s_sel ready!

        // Step 2: 4-warp parallel softmax + write V -> unioned s_vt/s_vsc + merge NEXT tile into next_buf!
        {
            const uint32_t mq = sm_is_q1 ? sm.kv.s_m1[cur_buf] : sm.kv.s_m0[cur_buf];
            float sv[4];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float s = (sm.kv.s_sp[0][sm_row][c] + sm.kv.s_sp[1][sm_row][c] +
                                 sm.kv.s_sp[2][sm_row][c] + sm.kv.s_sp[3][sm_row][c]) * sm_qsc;
                sv[j] = ((mq >> c) & 1u) ? s : -1e30f;
                rmax = fmaxf(rmax, sv[j]);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float e = (has && ((mq >> c) & 1u)) ? exp2f(sv[j] - nm) : 0.0f;
                rsum += e;
                sm.kv.s_sp[0][sm_row][c] = e;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t8 == 0u) sm.kv.s_al[sm_row] = alpha;
        }
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            qsa_store_vt_blk4(vt_dst, d_loc0, b_idx,
                              kv_reg[step_b][0], kv_reg[step_b][1], kv_reg[step_b][2], kv_reg[step_b][3]);
            if (lane < 4u) {
                *reinterpret_cast<uint4*>(&sm.kv.s_vsc[b_idx * 4u + lane][0]) = sc_reg[step_b];
            }
        }
        merge_next_tile(next_buf);
        __syncthreads();  // s_vt, s_vsc, s_sp[0], s_al, and s_blk[next_buf] all ready!

        // Step 3: Prefetch NEXT tile's K into kv_reg/sc_reg BEFORE PV so L2/DRAM latency hides behind PV MMAs!
        const int32_t next_nb = sm.kv.s_nb[next_buf];
        if (next_nb > 0) {
            load_k_tile(next_buf, next_nb, kv_reg, sc_reg);
        }

        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0a[4], p0b[4], p1a[4], p1b[4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float vsc0 = f16_to_f32(sm.kv.s_vsc[k0 + j][g]);
                const float vsc1 = f16_to_f32(sm.kv.s_vsc[k1 + j][g]);
                p0a[j] = sm.kv.s_sp[0][grp][k0 + j] * vsc0;
                p0b[j] = sm.kv.s_sp[0][grp][k1 + j] * vsc1;
                p1a[j] = sm.kv.s_sp[0][8u + grp][k0 + j] * vsc0;
                p1b[j] = sm.kv.s_sp[0][8u + grp][k1 + j] * vsc1;
                pmax0 = fmaxf(pmax0, fmaxf(p0a[j], p0b[j]));
                pmax1 = fmaxf(pmax1, fmaxf(p1a[j], p1b[j]));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[0] * inv_p0, p0a[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0a[2] * inv_p0, p0a[3] * inv_p0)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[0] * inv_p0, p0b[1] * inv_p0)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0b[2] * inv_p0, p0b[3] * inv_p0)) << 16);
            const uint32_t pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[0] * inv_p1, p1a[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1a[2] * inv_p1, p1a[3] * inv_p1)) << 16);
            const uint32_t pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[0] * inv_p1, p1b[1] * inv_p1)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1b[2] * inv_p1, p1b[3] * inv_p1)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = f16_to_f32(sm.kv.s_vsc[ka + 0u][g]);
                const float va1 = f16_to_f32(sm.kv.s_vsc[ka + 1u][g]);
                const float vb0 = f16_to_f32(sm.kv.s_vsc[kb + 0u][g]);
                const float vb1 = f16_to_f32(sm.kv.s_vsc[kb + 1u][g]);
                pv0[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t w_lo = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.kv_tile.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }
        __syncthreads();  // PV done reading s_vt!

        cur_buf = next_buf;
        cur_nb = next_nb;
        if (cur_nb > 0) {
            // Step 4: Convert prefetched K -> s_k/s_ksc and issue next V prefetch -> kv_reg/sc_reg!
#pragma unroll
            for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
                const uint32_t t_base = (d_grp + step_b * 4u) * 4u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint2*>(&sm.kv.kv_tile.s_k[t_base + j][lane * 8u]) =
                        make_uint2(int4x4_to_fp8x4(kv_reg[step_b][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[step_b][j] >> 16));
                }
                if (lane < 4u) {
                    *reinterpret_cast<uint4*>(&sm.kv.s_ksc[t_base + lane][0]) = sc_reg[step_b];
                }
            }
            load_v_tile(cur_buf, cur_nb, kv_reg, sc_reg);
            __syncthreads();
        }
    }

    // 2. Direct fused normalization + sigmoid output gate into out_in.
    if (t8 == 0u) {
        s_inv_l[sm_row] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = s_inv_l[grp];
    const float inv_l1 = s_inv_l[8u + grp];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o0[dt][0] * inv_l0;
        sm.s_out[grp][d0 + 1u] = o0[dt][1] * inv_l0;
        if (has_q1) {
            sm.s_out[8u + grp][d0 + 0u] = o1[dt][0] * inv_l1;
            sm.s_out[8u + grp][d0 + 1u] = o1[dt][1] * inv_l1;
        }
    }
    __syncthreads();
    const uint32_t n_rows = has_q1 ? 16u : 8u;
    for (uint32_t r = d_grp; r < n_rows; r += 4u) {
        const uint32_t q_slot = r >> 3;
        const uint32_t h_loc = r & 7u;
        const uint32_t st = step0 + q_slot;
        const uint32_t h_abs = kvh * 8u + h_loc;
        if constexpr (Bf16GateOut) {
            const uint16_t* gate_ptr = static_cast<const uint16_t*>(q_full_in) +
                                       (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
            uint16_t* dst = static_cast<uint16_t*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t d = j * 32u + lane;
                dst[d] = qsa_f32_to_bf16(sm.s_out[r][d] * qsa_fast_sigmoidf(bf16_to_f32(gate_ptr[d])));
            }
        } else {
            const float* gate_ptr = static_cast<const float*>(q_full_in) +
                                    (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
            float* dst = static_cast<float*>(out_in) + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t d = j * 32u + lane;
                dst[d] = sm.s_out[r][d] * qsa_fast_sigmoidf(gate_ptr[d]);
            }
        }
    }
}

// Track D2 / v0.8 (combining qwengine 2.0 native FP8 QK^T swz256_b + ldmatrix.x4 + parallel union merge):
// 4-Query-per-CTA, BN=64 (16 blocks = 64 tokens/tile) Sparse INT4-KV FP8-TC Attention!
// Key upgrades over 2Q BN=32 v2:
//   1. 4Q/CTA (32 Q rows = 2 M=16 pairs) shares KV loads, INT4->FP8 unpacks, and V transposes 2x!
//   2. BN=64 (16 blocks/tile) cuts tile loop iterations, barriers, alpha rescales, and PV fdivs 2x!
//   3. Swizzled 256B FP8 s_q[32][256] + s_k[64][256] with ldmatrix.x4 native FP8 QK^T (0 bank conflicts,
//      0 cross-warp QK^T reduction!).
//   4. Two-level 32-lane warp-parallel 4-way sorted block union merge (zero __syncthreads()!).
//   5. Exact <= 32 KiB SMEM (31.0 KiB -> 3 CTAs/SM = 24 warps/SM on sm_120a!).
__device__ __forceinline__ uint32_t qsa_swz256_b(uint32_t row, uint32_t seg16) {
    return row * 256u + ((seg16 ^ (row & 7u)) << 4);
}

__device__ __forceinline__ uint32_t qsa_vt_col_swiz_bn64(uint32_t dv, uint32_t col) {
    return col ^ ((dv & 6u) << 1) ^ ((dv >> 3) & 3u);
}

__device__ __forceinline__ uint32_t qsa_p_swiz_bn64(uint32_t r, uint32_t chunk4) {
    return (chunk4 ^ ((r & 3u) << 2)) << 2;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void qsa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
#endif

__device__ __forceinline__ void qsa_store_vt_blk4_bn64(uint32_t* __restrict__ s_vt_slice,
                                                       uint32_t d_loc0,
                                                       uint32_t b_idx,
                                                       uint32_t pv0,
                                                       uint32_t pv1,
                                                       uint32_t pv2,
                                                       uint32_t pv3) {
    const uint32_t u0 = int4x4_to_fp8x4(pv0 & 0xFFFFu);
    const uint32_t u1 = int4x4_to_fp8x4(pv1 & 0xFFFFu);
    const uint32_t u2 = int4x4_to_fp8x4(pv2 & 0xFFFFu);
    const uint32_t u3 = int4x4_to_fp8x4(pv3 & 0xFFFFu);
    const uint32_t a01 = __byte_perm(u0, u1, 0x5140u);
    const uint32_t a23 = __byte_perm(u2, u3, 0x5140u);
    const uint32_t b01 = __byte_perm(u0, u1, 0x7362u);
    const uint32_t b23 = __byte_perm(u2, u3, 0x7362u);
    s_vt_slice[(d_loc0 + 0u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 0u, b_idx)] = __byte_perm(a01, a23, 0x5410u);
    s_vt_slice[(d_loc0 + 1u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 1u, b_idx)] = __byte_perm(a01, a23, 0x7632u);
    s_vt_slice[(d_loc0 + 2u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 2u, b_idx)] = __byte_perm(b01, b23, 0x5410u);
    s_vt_slice[(d_loc0 + 3u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 3u, b_idx)] = __byte_perm(b01, b23, 0x7632u);

    const uint32_t h0 = int4x4_to_fp8x4(pv0 >> 16);
    const uint32_t h1 = int4x4_to_fp8x4(pv1 >> 16);
    const uint32_t h2 = int4x4_to_fp8x4(pv2 >> 16);
    const uint32_t h3 = int4x4_to_fp8x4(pv3 >> 16);
    const uint32_t c01 = __byte_perm(h0, h1, 0x5140u);
    const uint32_t c23 = __byte_perm(h2, h3, 0x5140u);
    const uint32_t d01 = __byte_perm(h0, h1, 0x7362u);
    const uint32_t d23 = __byte_perm(h2, h3, 0x7362u);
    s_vt_slice[(d_loc0 + 4u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 4u, b_idx)] = __byte_perm(c01, c23, 0x5410u);
    s_vt_slice[(d_loc0 + 5u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 5u, b_idx)] = __byte_perm(c01, c23, 0x7632u);
    s_vt_slice[(d_loc0 + 6u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 6u, b_idx)] = __byte_perm(d01, d23, 0x5410u);
    s_vt_slice[(d_loc0 + 7u) * 16u + qsa_vt_col_swiz_bn64(d_loc0 + 7u, b_idx)] = __byte_perm(d01, d23, 0x7632u);
}

// Warp-parallel 32-lane sorted union of two strictly increasing 16-element arrays A[0..15] & B[0..15]
// with accompanying bitmasks ma/mb -> top 16 unique ascending elements in dst_val[0..15] & dst_m[0..15].
__device__ __forceinline__ void qsa_warp_merge16_pair(const int32_t* __restrict__ a_val,
                                                      const uint8_t* __restrict__ a_m,
                                                      const int32_t* __restrict__ b_val,
                                                      const uint8_t* __restrict__ b_m,
                                                      uint8_t fixed_ma,
                                                      uint8_t fixed_mb,
                                                      int32_t* __restrict__ dst_val,
                                                      uint8_t* __restrict__ dst_m,
                                                      uint32_t lane) {
    const uint32_t is_b = lane >> 4;
    const uint32_t idx = lane & 15u;
    const int32_t* mine = is_b ? b_val : a_val;
    const int32_t* other = is_b ? a_val : b_val;
    const int32_t val = mine[idx];
    int32_t lo = 0;
    if (other[lo + 8] < val) lo += 8;
    if (other[lo + 4] < val) lo += 4;
    if (other[lo + 2] < val) lo += 2;
    if (other[lo + 1] < val) lo += 1;
    if (other[lo] < val) lo += 1;
    const bool has_eq = (lo < 16) && (other[lo] == val);
    const uint32_t eq_ballot = __ballot_sync(0xffffffffu, has_eq);
    const uint32_t my_eq_mask = is_b ? (eq_ballot >> 16) : (eq_ballot & 0xFFFFu);
    const int32_t dups_before = __popc(my_eq_mask & ((1u << idx) - 1u));
    const int32_t rank = static_cast<int32_t>(idx) + lo - dups_before;
    if (rank < 16 && (!is_b || !has_eq)) {
        const uint8_t my_m = is_b ? (b_m ? b_m[idx] : fixed_mb) : (a_m ? a_m[idx] : fixed_ma);
        uint8_t om = 0u;
        if (has_eq) {
            om = is_b ? (a_m ? a_m[lo] : fixed_ma) : (b_m ? b_m[lo] : fixed_mb);
        }
        dst_val[rank] = val;
        dst_m[rank] = static_cast<uint8_t>(my_m | om);
    }
    __syncwarp();
}

template <bool Fp8Q, bool Bf16GateOut, bool CompactBlocks, bool UseQmmaSf = true>
__global__ void __launch_bounds__(256, 2)
qsa_prefill_sparse_i4_tc_4q_bn64_kernel(const void* __restrict__ q_in,
                                        const float* __restrict__ q_sc_in,
                                        const int8_t* __restrict__ k_cache,
                                        const uint16_t* __restrict__ k_scales,
                                        const int8_t* __restrict__ v_cache,
                                        const uint16_t* __restrict__ v_scales,
                                        const void* __restrict__ q_full_in,
                                        void* __restrict__ out_in,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        const int32_t* __restrict__ selected_batch,
                                        int32_t budget,
                                        QsaKvView kv) {
    union QsaSparse4QBn64Smem {
        struct {
            alignas(16) uint8_t s_q[32][256];       //  8,192 B (swizzled FP8 Q: 4 queries x 8 heads)
            union {
                alignas(16) uint8_t s_k[64][256];   // 16,384 B (disjoint swizzled FP8 K -> 3 barriers/tile!)
                struct {
                    alignas(16) float s_qsc[32];    //    128 B (init only, before first K load)
                    alignas(16) int32_t s_mval[32]; //    128 B (merge only, while s_k is dead!)
                    alignas(16) uint8_t s_mmask[48];//     48 B (merge only, while s_k is dead!)
                } tmp;
            } u_k;                                  // 16,384 B
            alignas(16) uint32_t s_vt[4][1024];     // 16,384 B (disjoint swizzled FP8 V^T)
            alignas(16) uint16_t s_ksc[8][64];      //  1,024 B (transposed FP16 K scales [g][tok] -> LDS.32!)
            alignas(16) uint16_t s_vsc[8][64];      //  1,024 B (transposed FP16 V scales [g][tok] -> LDS.64!)
            alignas(16) uint16_t s_p[32][64];       //  4,096 B (swizzled FP16 softmax probs)
            alignas(16) float s_rmax[2][4][16];     //    512 B (per-N-warp row max)
            alignas(16) float s_rsum[2][4][16];     //    512 B (per-N-warp row sum)
            alignas(16) int32_t s_sel[4][32];       //    512 B (32-block staging x 4 queries)
            alignas(16) int32_t s_blk[2][16];       //    128 B (double-buffered 16-block schedule)
            alignas(16) uint64_t s_mask[2][4];      //     64 B (64-token bitmasks x 4 queries)
            int32_t s_nb[2];                        //      8 B
            int32_t s_i[4];                         //     16 B
            int32_t s_base[4];                      //     16 B
            int32_t s_nblk[4];                      //     16 B
            int32_t s_totblk[4];                    //     16 B
            int32_t s_tblk[4];                      //     16 B
            int32_t s_tlen[4];                      //     16 B
            const int32_t* s_sel_ptr[4];            //     32 B
            int32_t s_min_tblk;                     //      4 B
            uint32_t s_has_q_mask;                  //      4 B
        } kv;                                       // 48,976 B <= 49,152 B (48 KiB static SMEM!)
        alignas(16) float s_out[32][264];           // Both query pairs fit after PV; offset banks by 8 words/row.
    };
    static_assert(sizeof(QsaSparse4QBn64Smem) <= 49152u, "QsaSparse4QBn64Smem must fit <= 48 KiB static SMEM");
    __shared__ QsaSparse4QBn64Smem sm;

    const uint32_t kvh = blockIdx.x;
    const uint32_t step_base = blockIdx.y * 4u;
    if (step_base >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;       // 0..7
    const uint32_t qp = wid >> 2;        // 0 or 1 (Q-pair: {q0,q1} or {q2,q3})
    const uint32_t nw = wid & 3u;        // 0..3 (N-warp in QK^T, D-warp in PV!)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;      // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;

    const uint32_t last_step = min(batch - 1u, step_base + 3u);
    const int32_t max_valid_tok = base_pos + static_cast<int32_t>(last_step) + 1;
    if (max_valid_tok <= 0) return;

    // Initialize CTA-uniform 4-query metadata in SMEM (0 per-thread stack/register arrays!).
    if (tid == 0u) {
        const size_t sel_stride = CompactBlocks ? static_cast<size_t>(static_cast<uint32_t>(budget) >> 2)
                                                : static_cast<size_t>(static_cast<uint32_t>(budget));
        int32_t mt = 0x7FFFFFFF;
        uint32_t hmask = 0u;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t st = step_base + q;
            const bool hq = (st < batch);
            if (hq) hmask |= (1u << q);
            const int32_t sl = hq ? (base_pos + static_cast<int32_t>(st) + 1) : 0;
            const bool use_sp = hq && (selected_batch != nullptr) && (budget > 0) && (sl > budget);
            sm.kv.s_sel_ptr[q] = use_sp ? (selected_batch + static_cast<size_t>(st) * sel_stride) : nullptr;
            const int32_t tl = hq ? (sl & 3) : 0;
            const int32_t nb = hq ? (use_sp ? ((budget - tl) >> 2) : (sl >> 2)) : 0;
            const int32_t tb = (tl > 0) ? (sl & ~3) : -1;
            sm.kv.s_tlen[q] = tl;
            sm.kv.s_nblk[q] = nb;
            sm.kv.s_tblk[q] = tb;
            sm.kv.s_totblk[q] = nb + ((tl > 0) ? 1 : 0);
            sm.kv.s_i[q] = 0;
            sm.kv.s_base[q] = 0;
            if (tb >= 0 && tb < mt) mt = tb;
        }
        sm.kv.s_min_tblk = mt;
        sm.kv.s_has_q_mask = hmask;
    }

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;

    // 0. Load pre-quantized FP8 Q or quantize FP32 Q -> swizzled sm.kv.s_q[32][256].
    if constexpr (Fp8Q) {
        const auto* q_fp8_all = static_cast<const uint8_t*>(q_in);
        for (uint32_t r = wid; r < 32u; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = step_base + q_slot;
            uint2 v = make_uint2(0u, 0u);
            if (st < batch) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                v = *reinterpret_cast<const uint2*>(q_fp8_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u);
                if (lane == 0u) sm.kv.u_k.tmp.s_qsc[r] = q_sc_in[static_cast<size_t>(st) * h_q + h_abs] * kAttnScaleLog2;
            } else if (lane == 0u) {
                sm.kv.u_k.tmp.s_qsc[r] = 0.0f;
            }
            *reinterpret_cast<uint2*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r, lane >> 1) + ((lane & 1u) << 3)) = v;
        }
    } else {
        const auto* q_all = static_cast<const float*>(q_in);
        for (uint32_t r = wid; r < 32u; r += 8u) {
            const uint32_t q_slot = r >> 3;
            const uint32_t h_loc = r & 7u;
            const uint32_t st = step_base + q_slot;
            uint2 packed = make_uint2(0u, 0u);
            if (st < batch) {
                const uint32_t h_abs = kvh * 8u + h_loc;
                const float* qp_ptr = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
                const float4 q0 = *reinterpret_cast<const float4*>(qp_ptr);
                const float4 q1 = *reinterpret_cast<const float4*>(qp_ptr + 4u);
                float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                qm = warp_max(qm);
                const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
                const float inv = 1.0f / qsc;
                const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
                const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
                const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
                const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
                packed = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                    static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if (lane == 0u) sm.kv.u_k.tmp.s_qsc[r] = qsc * kAttnScaleLog2;
            } else if (lane == 0u) {
                sm.kv.u_k.tmp.s_qsc[r] = 0.0f;
            }
            *reinterpret_cast<uint2*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r, lane >> 1) + ((lane & 1u) << 3)) = packed;
        }
    }
    __syncthreads();

    // Stage first 32 blocks of sel[0..3] into sm.kv.s_sel[0..3][0..31] (warps 0..3).
    if (wid < 4u) {
        const int32_t idx = static_cast<int32_t>(lane);
        if (idx < sm.kv.s_nblk[wid]) {
            const int32_t* sp = sm.kv.s_sel_ptr[wid];
            sm.kv.s_sel[wid][lane] = sp ? (CompactBlocks ? sp[idx] : sp[idx * 4]) : (idx * 4);
        }
    }
    __syncthreads();

    const float qsc0 = sm.kv.u_k.tmp.s_qsc[qp * 16u + grp];
    const float qsc1 = sm.kv.u_k.tmp.s_qsc[qp * 16u + 8u + grp];

    float m_cur0 = -1e30f;
    float m_cur1 = -1e30f;
    float l_cur0 = 0.0f;
    float l_cur1 = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.s_vt[d_w4][0];

    // Two-level 32-lane warp-parallel 4-way merge (in Warp 0) with exact scalar fallback near list end.
    auto merge_next_tile_4q = [&](uint32_t dst_buf) {
        if (wid != 0u) return;
        const int32_t ci0 = sm.kv.s_i[0];
        const int32_t ci1 = sm.kv.s_i[1];
        const int32_t ci2 = sm.kv.s_i[2];
        const int32_t ci3 = sm.kv.s_i[3];
        const int32_t o_0 = ci0 - sm.kv.s_base[0];
        const int32_t o_1 = ci1 - sm.kv.s_base[1];
        const int32_t o_2 = ci2 - sm.kv.s_base[2];
        const int32_t o_3 = ci3 - sm.kv.s_base[3];
        const int32_t mt = sm.kv.s_min_tblk;
        const bool can_par =
            ((sm.kv.s_has_q_mask & 8u) != 0u) &&
            (ci0 + 16 <= sm.kv.s_nblk[0]) && (ci1 + 16 <= sm.kv.s_nblk[1]) &&
            (ci2 + 16 <= sm.kv.s_nblk[2]) && (ci3 + 16 <= sm.kv.s_nblk[3]) &&
            (o_0 >= 0 && o_0 + 16 <= 32) && (o_1 >= 0 && o_1 + 16 <= 32) &&
            (o_2 >= 0 && o_2 + 16 <= 32) && (o_3 >= 0 && o_3 + 16 <= 32) &&
            (sm.kv.s_sel[0][o_0 + 15] < mt) && (sm.kv.s_sel[1][o_1 + 15] < mt) &&
            (sm.kv.s_sel[2][o_2 + 15] < mt) && (sm.kv.s_sel[3][o_3 + 15] < mt);
        if (can_par) {
            qsa_warp_merge16_pair(sm.kv.s_sel[0] + o_0, nullptr, sm.kv.s_sel[1] + o_1, nullptr,
                                  1u, 2u, &sm.kv.u_k.tmp.s_mval[0], &sm.kv.u_k.tmp.s_mmask[0], lane);
            qsa_warp_merge16_pair(sm.kv.s_sel[2] + o_2, nullptr, sm.kv.s_sel[3] + o_3, nullptr,
                                  4u, 8u, &sm.kv.u_k.tmp.s_mval[16], &sm.kv.u_k.tmp.s_mmask[16], lane);
            qsa_warp_merge16_pair(&sm.kv.u_k.tmp.s_mval[0], &sm.kv.u_k.tmp.s_mmask[0], &sm.kv.u_k.tmp.s_mval[16], &sm.kv.u_k.tmp.s_mmask[16],
                                  0u, 0u, &sm.kv.s_blk[dst_buf][0], &sm.kv.u_k.tmp.s_mmask[32], lane);
            const uint8_t fm = (lane < 16u) ? sm.kv.u_k.tmp.s_mmask[32u + lane] : 0u;
            const uint32_t b0 = __ballot_sync(0xffffffffu, (fm & 1u) != 0u);
            const uint32_t b1 = __ballot_sync(0xffffffffu, (fm & 2u) != 0u);
            const uint32_t b2 = __ballot_sync(0xffffffffu, (fm & 4u) != 0u);
            const uint32_t b3 = __ballot_sync(0xffffffffu, (fm & 8u) != 0u);
            if (lane < 4u) {
                const uint32_t bm16 = (lane == 0u) ? b0 : ((lane == 1u) ? b1 : ((lane == 2u) ? b2 : b3));
                uint64_t m64 = 0ull;
#pragma unroll
                for (uint32_t r = 0u; r < 16u; ++r) {
                    if ((bm16 >> r) & 1u) m64 |= (0xFull << (r * 4u));
                }
                sm.kv.s_mask[dst_buf][lane] = m64;
                sm.kv.s_i[lane] += __popc(bm16);
                if (lane == 0u) sm.kv.s_nb[dst_buf] = 16;
            }
            return;
        }
        if (lane == 0u) {
            int32_t ci[4] = {ci0, ci1, ci2, ci3};
            uint64_t mq[4] = {0ull, 0ull, 0ull, 0ull};
            int32_t nb_tile = 0;
            while (nb_tile < 16) {
                int32_t bv[4];
                int32_t bm = 0x7FFFFFFF;
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (ci[q] < sm.kv.s_nblk[q]) {
                        bv[q] = sm.kv.s_sel[q][ci[q] - sm.kv.s_base[q]];
                    } else if (ci[q] < sm.kv.s_totblk[q]) {
                        bv[q] = sm.kv.s_tblk[q];
                    } else {
                        bv[q] = 0x7FFFFFFF;
                    }
                    if (bv[q] < bm) bm = bv[q];
                }
                if (bm == 0x7FFFFFFF) break;
                sm.kv.s_blk[dst_buf][nb_tile] = bm;
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (bv[q] == bm) {
                        const uint64_t nib = (ci[q] < sm.kv.s_nblk[q]) ? 0xFull
                                                                       : ((1ull << sm.kv.s_tlen[q]) - 1ull);
                        mq[q] |= (nib << (nb_tile * 4));
                        ++ci[q];
                    }
                }
                ++nb_tile;
            }
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                sm.kv.s_i[q] = ci[q];
                sm.kv.s_mask[dst_buf][q] = mq[q];
            }
            sm.kv.s_nb[dst_buf] = nb_tile;
        }
    };

    // 8 warps load 16 blocks (2 blocks = 8 tokens/warp). Writes K scales directly to disjoint transposed s_ksc!
    auto load_k_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pk_out[2][4]) {
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t b_idx = wid + sb * 8u;
            uint4 ks = make_uint4(0u, 0u, 0u, 0u);
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* k_base = pg ? (pg + QsaKvView::kQ4KDataOff) : reinterpret_cast<const uint8_t*>(k_cache);
                const uint16_t* ks_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) : k_scales;
                const uint32_t loc_base = pg ? (static_cast<uint32_t>(abs_base) & QsaKvView::kPageMask)
                                             : static_cast<uint32_t>(abs_base);
                if (abs_base + 3 < max_valid_tok) {
                    const size_t r0 = static_cast<size_t>(loc_base) * h_kv + kvh;
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(k_base + r0 * 128u) + lane;
                    const size_t step_u32 = static_cast<size_t>(h_kv) * 32u;
                    pk_out[sb][0] = kp[0u];
                    pk_out[sb][1] = kp[step_u32];
                    pk_out[sb][2] = kp[step_u32 * 2u];
                    pk_out[sb][3] = kp[step_u32 * 3u];
                    if (lane < 4u) {
                        const size_t rs = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                        ks = *reinterpret_cast<const uint4*>(ks_base + rs * 8u);
                    }
                } else {
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const int32_t t = abs_base + j;
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + static_cast<uint32_t>(j)) * h_kv + kvh;
                            pk_out[sb][j] = reinterpret_cast<const uint32_t*>(k_base + ridx * 128u)[lane];
                        } else {
                            pk_out[sb][j] = 0u;
                        }
                    }
                    if (lane < 4u) {
                        const int32_t t = abs_base + static_cast<int32_t>(lane);
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                            ks = *reinterpret_cast<const uint4*>(ks_base + ridx * 8u);
                        }
                    }
                }
            } else {
                pk_out[sb][0] = 0u; pk_out[sb][1] = 0u; pk_out[sb][2] = 0u; pk_out[sb][3] = 0u;
            }
            if (lane < 4u) {
                const uint32_t tok = b_idx * 4u + lane;
                sm.kv.s_ksc[0][tok] = static_cast<uint16_t>(ks.x & 0xFFFFu);
                sm.kv.s_ksc[1][tok] = static_cast<uint16_t>(ks.x >> 16);
                sm.kv.s_ksc[2][tok] = static_cast<uint16_t>(ks.y & 0xFFFFu);
                sm.kv.s_ksc[3][tok] = static_cast<uint16_t>(ks.y >> 16);
                sm.kv.s_ksc[4][tok] = static_cast<uint16_t>(ks.z & 0xFFFFu);
                sm.kv.s_ksc[5][tok] = static_cast<uint16_t>(ks.z >> 16);
                sm.kv.s_ksc[6][tok] = static_cast<uint16_t>(ks.w & 0xFFFFu);
                sm.kv.s_ksc[7][tok] = static_cast<uint16_t>(ks.w >> 16);
            }
        }
    };

    auto load_v_tile = [&](uint32_t src_buf, int32_t nb_t, uint32_t pv_out[2][4], uint4 vsc_out[2]) {
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t b_idx = wid + sb * 8u;
            if (static_cast<int32_t>(b_idx) < nb_t) {
                const int32_t abs_base = sm.kv.s_blk[src_buf][b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const uint8_t* v_base = pg ? (pg + QsaKvView::kQ4VDataOff) : reinterpret_cast<const uint8_t*>(v_cache);
                const uint16_t* vs_base = pg ? reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) : v_scales;
                const uint32_t loc_base = pg ? (static_cast<uint32_t>(abs_base) & QsaKvView::kPageMask)
                                             : static_cast<uint32_t>(abs_base);
                if (abs_base + 3 < max_valid_tok) {
                    const size_t r0 = static_cast<size_t>(loc_base) * h_kv + kvh;
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(v_base + r0 * 128u) + lane;
                    const size_t step_u32 = static_cast<size_t>(h_kv) * 32u;
                    pv_out[sb][0] = vp[0u];
                    pv_out[sb][1] = vp[step_u32];
                    pv_out[sb][2] = vp[step_u32 * 2u];
                    pv_out[sb][3] = vp[step_u32 * 3u];
                    if (lane < 4u) {
                        const size_t rs = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                        vsc_out[sb] = *reinterpret_cast<const uint4*>(vs_base + rs * 8u);
                    }
                } else {
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const int32_t t = abs_base + j;
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + static_cast<uint32_t>(j)) * h_kv + kvh;
                            pv_out[sb][j] = reinterpret_cast<const uint32_t*>(v_base + ridx * 128u)[lane];
                        } else {
                            pv_out[sb][j] = 0u;
                        }
                    }
                    if (lane < 4u) {
                        const int32_t t = abs_base + static_cast<int32_t>(lane);
                        if (t < max_valid_tok) {
                            const size_t ridx = static_cast<size_t>(loc_base + lane) * h_kv + kvh;
                            vsc_out[sb] = *reinterpret_cast<const uint4*>(vs_base + ridx * 8u);
                        } else {
                            vsc_out[sb] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else {
                pv_out[sb][0] = 0u; pv_out[sb][1] = 0u; pv_out[sb][2] = 0u; pv_out[sb][3] = 0u;
                if (lane < 4u) vsc_out[sb] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Prologue: merge tile 0, load tile 0 K -> swizzled s_k/s_ksc, issue tile 0 V prefetch.
    merge_next_tile_4q(0u);
    __syncthreads();

    uint32_t kv_reg[2][4];
    uint4 vsc_reg[2];
    vsc_reg[0] = make_uint4(0u, 0u, 0u, 0u);
    vsc_reg[1] = make_uint4(0u, 0u, 0u, 0u);
    uint32_t cur_buf = 0u;
    int32_t cur_nb = sm.kv.s_nb[0];
    if (cur_nb > 0) {
        load_k_tile(0u, cur_nb, kv_reg);
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t t_base = (wid + sb * 8u) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                *reinterpret_cast<uint2*>(&sm.kv.u_k.s_k[0][0] +
                                          qsa_swz256_b(t_base + j, lane >> 1) + ((lane & 1u) << 3)) =
                    make_uint2(int4x4_to_fp8x4(kv_reg[sb][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[sb][j] >> 16));
            }
        }
        load_v_tile(0u, cur_nb, kv_reg, vsc_reg);
        __syncthreads();
    }

    // 1. Main software-pipelined 64-token (16-block) sparse tile loop (ONLY 3 barriers/tile!).
    while (cur_nb > 0) {
        const uint32_t next_buf = cur_buf ^ 1u;

        // Step 1: Full-D native FP8 QK^T + write V -> disjoint s_vt/s_vsc!
        float ps0[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        float ps1[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        const uint32_t c_base = nw * 16u + t4 * 2u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const uint32_t a_mat = lane >> 3;
        const uint32_t a_row = qp * 16u + (lane & 7u) + ((a_mat & 1u) << 3);
        const uint32_t a_half = a_mat >> 1;
        const uint32_t b_mat = lane >> 3;
        const uint32_t b_row = nw * 16u + (lane & 7u) + ((b_mat & 2u) << 2);
        const uint32_t b_half = b_mat & 1u;
#pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint32_t qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
            qsa_ldmatrix_x4(qa0, qa1, qa2, qa3, &sm.kv.s_q[0][0] + qsa_swz256_b(a_row, g * 2u + a_half));
            qsa_ldmatrix_x4(kb0, kb1, kb2, kb3, &sm.kv.u_k.s_k[0][0] + qsa_swz256_b(b_row, g * 2u + b_half));
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, qa0, qa1, qa2, qa3, kb0, kb1);
            mma_m16n8k32_fp8<UseQmmaSf>(u0, u1, u2, u3, qa0, qa1, qa2, qa3, kb2, kb3);
            const float2 ks0 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base]));
            const float2 ks1 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base + 8u]));
            ps0[0][0] = fmaf(t0, ks0.x, ps0[0][0]);
            ps0[0][1] = fmaf(t1, ks0.y, ps0[0][1]);
            ps1[0][0] = fmaf(t2, ks0.x, ps1[0][0]);
            ps1[0][1] = fmaf(t3, ks0.y, ps1[0][1]);
            ps0[1][0] = fmaf(u0, ks1.x, ps0[1][0]);
            ps0[1][1] = fmaf(u1, ks1.y, ps0[1][1]);
            ps1[1][0] = fmaf(u2, ks1.x, ps1[1][0]);
            ps1[1][1] = fmaf(u3, ks1.y, ps1[1][1]);
        }
#else
        const uint32_t r_a = qp * 16u + grp;
        const uint32_t r_b = qp * 16u + 8u + grp;
#pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t seg = g * 2u + sub;
                const uint32_t a0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_a, seg) + t4 * 2u));
                const uint32_t a1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_b, seg) + t4 * 2u));
                const uint32_t a2 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_a, seg) + 8u + t4 * 2u));
                const uint32_t a3 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_q[0][0] + qsa_swz256_b(r_b, seg) + 8u + t4 * 2u));
                const uint32_t kr0 = nw * 16u + grp;
                const uint32_t kr1 = nw * 16u + 8u + grp;
                const uint32_t b00 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr0, seg) + t4 * 2u));
                const uint32_t b01 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr0, seg) + 8u + t4 * 2u));
                const uint32_t b10 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr1, seg) + t4 * 2u));
                const uint32_t b11 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.u_k.s_k[0][0] + qsa_swz256_b(kr1, seg) + 8u + t4 * 2u));
                mma_m16n8k16_f16(t0, t1, t2, t3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f16(u0, u1, u2, u3, a0, a1, a2, a3, b10, b11);
            }
            const float2 ks0 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base]));
            const float2 ks1 = __half22float2(*reinterpret_cast<const __half2*>(&sm.kv.s_ksc[g][c_base + 8u]));
            ps0[0][0] = fmaf(t0, ks0.x, ps0[0][0]);
            ps0[0][1] = fmaf(t1, ks0.y, ps0[0][1]);
            ps1[0][0] = fmaf(t2, ks0.x, ps1[0][0]);
            ps1[0][1] = fmaf(t3, ks0.y, ps1[0][1]);
            ps0[1][0] = fmaf(u0, ks1.x, ps0[1][0]);
            ps0[1][1] = fmaf(u1, ks1.y, ps0[1][1]);
            ps1[1][0] = fmaf(u2, ks1.x, ps1[1][0]);
            ps1[1][1] = fmaf(u3, ks1.y, ps1[1][1]);
        }
#endif
        const uint64_t mq0 = sm.kv.s_mask[cur_buf][qp * 2u + 0u];
        const uint64_t mq1 = sm.kv.s_mask[cur_buf][qp * 2u + 1u];
        ps0[0][0] = ((mq0 >> (c_base + 0u)) & 1ull) ? (ps0[0][0] * qsc0) : -1e30f;
        ps0[0][1] = ((mq0 >> (c_base + 1u)) & 1ull) ? (ps0[0][1] * qsc0) : -1e30f;
        ps0[1][0] = ((mq0 >> (c_base + 8u)) & 1ull) ? (ps0[1][0] * qsc0) : -1e30f;
        ps0[1][1] = ((mq0 >> (c_base + 9u)) & 1ull) ? (ps0[1][1] * qsc0) : -1e30f;
        ps1[0][0] = ((mq1 >> (c_base + 0u)) & 1ull) ? (ps1[0][0] * qsc1) : -1e30f;
        ps1[0][1] = ((mq1 >> (c_base + 1u)) & 1ull) ? (ps1[0][1] * qsc1) : -1e30f;
        ps1[1][0] = ((mq1 >> (c_base + 8u)) & 1ull) ? (ps1[1][0] * qsc1) : -1e30f;
        ps1[1][1] = ((mq1 >> (c_base + 9u)) & 1ull) ? (ps1[1][1] * qsc1) : -1e30f;

        float rm0 = fmaxf(fmaxf(ps0[0][0], ps0[0][1]), fmaxf(ps0[1][0], ps0[1][1]));
        float rm1 = fmaxf(fmaxf(ps1[0][0], ps1[0][1]), fmaxf(ps1[1][0], ps1[1][1]));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        if (t4 == 0u) {
            sm.kv.s_rmax[qp][nw][grp] = rm0;
            sm.kv.s_rmax[qp][nw][8u + grp] = rm1;
        }

        // Write V -> disjoint s_vt & s_vsc BEFORE Barrier #1 (kills vsc_reg before softmax/PV!).
#pragma unroll
        for (uint32_t sb = 0u; sb < 2u; ++sb) {
            const uint32_t b_idx = wid + sb * 8u;
            qsa_store_vt_blk4_bn64(vt_dst, d_loc0, b_idx,
                                   kv_reg[sb][0], kv_reg[sb][1], kv_reg[sb][2], kv_reg[sb][3]);
            if (lane < 4u) {
                const uint32_t tok = b_idx * 4u + lane;
                const uint4 vs = vsc_reg[sb];
                sm.kv.s_vsc[0][tok] = static_cast<uint16_t>(vs.x & 0xFFFFu);
                sm.kv.s_vsc[1][tok] = static_cast<uint16_t>(vs.x >> 16);
                sm.kv.s_vsc[2][tok] = static_cast<uint16_t>(vs.y & 0xFFFFu);
                sm.kv.s_vsc[3][tok] = static_cast<uint16_t>(vs.y >> 16);
                sm.kv.s_vsc[4][tok] = static_cast<uint16_t>(vs.z & 0xFFFFu);
                sm.kv.s_vsc[5][tok] = static_cast<uint16_t>(vs.z >> 16);
                sm.kv.s_vsc[6][tok] = static_cast<uint16_t>(vs.w & 0xFFFFu);
                sm.kv.s_vsc[7][tok] = static_cast<uint16_t>(vs.w >> 16);
            }
        }

        // Coalesced refill of s_sel[0..3][0..31] before Barrier #1 (warps 0..3).
        if (wid < 4u) {
            const int32_t ci = sm.kv.s_i[wid];
            const int32_t nb_q = sm.kv.s_nblk[wid];
            if (sm.kv.s_base[wid] + 32 < nb_q && ci + 16 > sm.kv.s_base[wid] + 32) {
                const int32_t idx = ci + static_cast<int32_t>(lane);
                if (idx < nb_q) {
                    const int32_t* sp = sm.kv.s_sel_ptr[wid];
                    sm.kv.s_sel[wid][lane] = sp ? (CompactBlocks ? sp[idx] : sp[idx * 4]) : (idx * 4);
                }
                if (lane == 0u) sm.kv.s_base[wid] = ci;
            }
        }
        __syncthreads();  // Barrier #1: s_k/s_ksc DEAD; s_rmax, s_vt, s_vsc & s_sel READY!

        // Step 2: Register softmax (ps stays in registers!) + store swizzled FP16 s_p + merge next!
        const float gmax0 = fmaxf(fmaxf(sm.kv.s_rmax[qp][0][grp], sm.kv.s_rmax[qp][1][grp]),
                                  fmaxf(sm.kv.s_rmax[qp][2][grp], sm.kv.s_rmax[qp][3][grp]));
        const float gmax1 = fmaxf(fmaxf(sm.kv.s_rmax[qp][0][8u + grp], sm.kv.s_rmax[qp][1][8u + grp]),
                                  fmaxf(sm.kv.s_rmax[qp][2][8u + grp], sm.kv.s_rmax[qp][3][8u + grp]));
        const bool has0 = (gmax0 > -1e29f);
        const bool has1 = (gmax1 > -1e29f);
        const float nm0 = has0 ? fmaxf(m_cur0, gmax0) : m_cur0;
        const float nm1 = has1 ? fmaxf(m_cur1, gmax1) : m_cur1;
        const float alpha0 = has0 ? ((l_cur0 > 0.0f) ? exp2f(m_cur0 - nm0) : 0.0f) : 1.0f;
        const float alpha1 = has1 ? ((l_cur1 > 0.0f) ? exp2f(m_cur1 - nm1) : 0.0f) : 1.0f;
        {
            const float e00 = (has0 && ((mq0 >> (c_base + 0u)) & 1ull)) ? exp2f(ps0[0][0] - nm0) : 0.0f;
            const float e01 = (has0 && ((mq0 >> (c_base + 1u)) & 1ull)) ? exp2f(ps0[0][1] - nm0) : 0.0f;
            const float e02 = (has0 && ((mq0 >> (c_base + 8u)) & 1ull)) ? exp2f(ps0[1][0] - nm0) : 0.0f;
            const float e03 = (has0 && ((mq0 >> (c_base + 9u)) & 1ull)) ? exp2f(ps0[1][1] - nm0) : 0.0f;
            const float e10 = (has1 && ((mq1 >> (c_base + 0u)) & 1ull)) ? exp2f(ps1[0][0] - nm1) : 0.0f;
            const float e11 = (has1 && ((mq1 >> (c_base + 1u)) & 1ull)) ? exp2f(ps1[0][1] - nm1) : 0.0f;
            const float e12 = (has1 && ((mq1 >> (c_base + 8u)) & 1ull)) ? exp2f(ps1[1][0] - nm1) : 0.0f;
            const float e13 = (has1 && ((mq1 >> (c_base + 9u)) & 1ull)) ? exp2f(ps1[1][1] - nm1) : 0.0f;
            const uint32_t r0 = qp * 16u + grp;
            const uint32_t r1 = qp * 16u + 8u + grp;
            const uint32_t c_lo = c_base;
            const uint32_t c_hi = c_base + 8u;
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c_lo >> 2) + (c_lo & 3u)]) =
                pack_f32x2_f16x2_u32(e00, e01);
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c_hi >> 2) + (c_hi & 3u)]) =
                pack_f32x2_f16x2_u32(e02, e03);
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c_lo >> 2) + (c_lo & 3u)]) =
                pack_f32x2_f16x2_u32(e10, e11);
            *reinterpret_cast<uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c_hi >> 2) + (c_hi & 3u)]) =
                pack_f32x2_f16x2_u32(e12, e13);
            float rs0 = (e00 + e01) + (e02 + e03);
            float rs1 = (e10 + e11) + (e12 + e13);
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
            rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
            rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
            if (t4 == 0u) {
                sm.kv.s_rsum[qp][nw][grp] = rs0;
                sm.kv.s_rsum[qp][nw][8u + grp] = rs1;
            }
        }
        merge_next_tile_4q(next_buf);
        __syncthreads();  // Barrier #2: s_p, s_rsum, and s_blk[next_buf] ready!

        // Update register-resident online softmax state directly.
        if (has0) {
            const float gsum0 = (sm.kv.s_rsum[qp][0][grp] + sm.kv.s_rsum[qp][1][grp]) +
                                (sm.kv.s_rsum[qp][2][grp] + sm.kv.s_rsum[qp][3][grp]);
            l_cur0 = fmaf(l_cur0, alpha0, gsum0);
            m_cur0 = nm0;
        }
        if (has1) {
            const float gsum1 = (sm.kv.s_rsum[qp][0][8u + grp] + sm.kv.s_rsum[qp][1][8u + grp]) +
                                (sm.kv.s_rsum[qp][2][8u + grp] + sm.kv.s_rsum[qp][3][8u + grp]);
            l_cur1 = fmaf(l_cur1, alpha1, gsum1);
            m_cur1 = nm1;
        }

        // Step 3: Prefetch NEXT tile's K BEFORE PV (writes disjoint s_ksc directly -> ZERO sc_reg live across PV!).
        const int32_t next_nb = sm.kv.s_nb[next_buf];
        if (next_nb > 0) {
            load_k_tile(next_buf, next_nb, kv_reg);
        }

        // PV across all 64 keys (d_grp = nw in 0..3 owns 64 dims = 2 group-32 slices!).
        // Conditional __any_sync O-rescale skip: avoids 32 FMULs whenever no row max grew (bit-exact!).
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
        const uint32_t r0 = qp * 16u + grp;
        const uint32_t r1 = qp * 16u + 8u + grp;
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = nw * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                const uint32_t c4_a = kh * 8u + t4;
                const uint32_t c4_b = kh * 8u + 4u + t4;
                const uint2 vsa_u = *reinterpret_cast<const uint2*>(&sm.kv.s_vsc[g][c4_a * 4u]);
                const uint2 vsb_u = *reinterpret_cast<const uint2*>(&sm.kv.s_vsc[g][c4_b * 4u]);
                const __half2 vs01 = *reinterpret_cast<const __half2*>(&vsa_u.x);
                const __half2 vs23 = *reinterpret_cast<const __half2*>(&vsa_u.y);
                const __half2 vs45 = *reinterpret_cast<const __half2*>(&vsb_u.x);
                const __half2 vs67 = *reinterpret_cast<const __half2*>(&vsb_u.y);
                uint32_t pa0, pa2, pa1, pa3;
                float psc0, psc1;
                {
                    const uint2 p0a_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c4_a)]);
                    const uint2 p0b_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, c4_b)]);
                    const __half2 h0a = __hmul2(*reinterpret_cast<const __half2*>(&p0a_u.x), vs01);
                    const __half2 h0b = __hmul2(*reinterpret_cast<const __half2*>(&p0a_u.y), vs23);
                    const __half2 h0c = __hmul2(*reinterpret_cast<const __half2*>(&p0b_u.x), vs45);
                    const __half2 h0d = __hmul2(*reinterpret_cast<const __half2*>(&p0b_u.y), vs67);
                    const float2 fm0 = __half22float2(__hmax2(__hmax2(h0a, h0b), __hmax2(h0c, h0d)));
                    float pmax0 = fmaxf(fm0.x, fm0.y);
                    pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
                    pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
                    psc0 = fmaxf(pmax0 * (1.0f / 448.0f), 1e-12f);
                    const float inv_p0 = (pmax0 > 0.0f) ? __fdividef(1.0f, psc0) : 0.0f;
                    const float2 f0a = __half22float2(h0a), f0b = __half22float2(h0b);
                    const float2 f0c = __half22float2(h0c), f0d = __half22float2(h0d);
                    pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0a.x * inv_p0, f0a.y * inv_p0)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0b.x * inv_p0, f0b.y * inv_p0)) << 16);
                    pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0c.x * inv_p0, f0c.y * inv_p0)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f0d.x * inv_p0, f0d.y * inv_p0)) << 16);
                }
                {
                    const uint2 p1a_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c4_a)]);
                    const uint2 p1b_u = *reinterpret_cast<const uint2*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, c4_b)]);
                    const __half2 h1a = __hmul2(*reinterpret_cast<const __half2*>(&p1a_u.x), vs01);
                    const __half2 h1b = __hmul2(*reinterpret_cast<const __half2*>(&p1a_u.y), vs23);
                    const __half2 h1c = __hmul2(*reinterpret_cast<const __half2*>(&p1b_u.x), vs45);
                    const __half2 h1d = __hmul2(*reinterpret_cast<const __half2*>(&p1b_u.y), vs67);
                    const float2 fm1 = __half22float2(__hmax2(__hmax2(h1a, h1b), __hmax2(h1c, h1d)));
                    float pmax1 = fmaxf(fm1.x, fm1.y);
                    pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
                    pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
                    psc1 = fmaxf(pmax1 * (1.0f / 448.0f), 1e-12f);
                    const float inv_p1 = (pmax1 > 0.0f) ? __fdividef(1.0f, psc1) : 0.0f;
                    const float2 f1a = __half22float2(h1a), f1b = __half22float2(h1b);
                    const float2 f1c = __half22float2(h1c), f1d = __half22float2(h1d);
                    pa1 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1a.x * inv_p1, f1a.y * inv_p1)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1b.x * inv_p1, f1b.y * inv_p1)) << 16);
                    pa3 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1c.x * inv_p1, f1c.y * inv_p1)) |
                          (static_cast<uint32_t>(f32x2_to_fp8x2_u16(f1d.x * inv_p1, f1d.y * inv_p1)) << 16);
                }
                const uint32_t col_lo = kh * 8u + t4;
                const uint32_t col_hi = kh * 8u + 4u + t4;
#pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t dt = g2 * 4u + sub;
                    const uint32_t dv = dt * 8u + grp;
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    const uint32_t b0 = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, col_lo)];
                    const uint32_t b1 = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, col_hi)];
                    mma_m16n8k32_fp8<UseQmmaSf>(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                    o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                    o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                    o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
                }
            }
#else
            float pv0[4][4], pv1[4][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 4u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const uint32_t p0a = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, ka >> 2) + (ka & 3u)]);
                const uint32_t p0b = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r0][qsa_p_swiz_bn64(r0, kb >> 2) + (kb & 3u)]);
                const uint32_t p1a = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, ka >> 2) + (ka & 3u)]);
                const uint32_t p1b = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[r1][qsa_p_swiz_bn64(r1, kb >> 2) + (kb & 3u)]);
                const float2 f0a = __half22float2(*reinterpret_cast<const __half2*>(&p0a));
                const float2 f0b = __half22float2(*reinterpret_cast<const __half2*>(&p0b));
                const float2 f1a = __half22float2(*reinterpret_cast<const __half2*>(&p1a));
                const float2 f1b = __half22float2(*reinterpret_cast<const __half2*>(&p1b));
                const float va0 = f16_to_f32(sm.kv.s_vsc[g][ka + 0u]);
                const float va1 = f16_to_f32(sm.kv.s_vsc[g][ka + 1u]);
                const float vb0 = f16_to_f32(sm.kv.s_vsc[g][kb + 0u]);
                const float vb1 = f16_to_f32(sm.kv.s_vsc[g][kb + 1u]);
                pv0[sk][0] = f0a.x * va0; pv0[sk][1] = f0a.y * va1;
                pv0[sk][2] = f0b.x * vb0; pv0[sk][3] = f0b.y * vb1;
                pv1[sk][0] = f1a.x * va0; pv1[sk][1] = f1a.y * va1;
                pv1[sk][2] = f1b.x * vb0; pv1[sk][3] = f1b.y * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[4][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 4u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 4u; ++sk) {
                    const uint32_t w_lo = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.s_vt[nw][dv * 16u + qsa_vt_col_swiz_bn64(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0]);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1]);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0]);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1]);
            }
#endif
        }

        // Step 4: Write prefetched K -> disjoint s_k (NO barrier needed before writing s_k!) + prefetch V!
        cur_buf = next_buf;
        cur_nb = next_nb;
        if (cur_nb > 0) {
#pragma unroll
            for (uint32_t sb = 0u; sb < 2u; ++sb) {
                const uint32_t t_base = (wid + sb * 8u) * 4u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    *reinterpret_cast<uint2*>(&sm.kv.u_k.s_k[0][0] +
                                              qsa_swz256_b(t_base + j, lane >> 1) + ((lane & 1u) << 3)) =
                        make_uint2(int4x4_to_fp8x4(kv_reg[sb][j] & 0xFFFFu), int4x4_to_fp8x4(kv_reg[sb][j] >> 16));
                }
            }
            load_v_tile(cur_buf, cur_nb, kv_reg, vsc_reg);
            __syncthreads();  // Barrier #3: PV done on s_vt/s_vsc AND next s_k/s_ksc ready!
        } else {
            __syncthreads();  // Ensure PV finished before epilogue reuses sm.s_out!
        }
    }

    // All eight warps retire their accumulators together, then read contiguous rows.
    const float inv_l0 = (l_cur0 > 0.0f) ? (1.0f / l_cur0) : 0.0f;
    const float inv_l1 = (l_cur1 > 0.0f) ? (1.0f / l_cur1) : 0.0f;
    const uint32_t row = qp * 16u + grp;
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d = nw * 64u + dt * 8u + t4 * 2u;
        *reinterpret_cast<float2*>(&sm.s_out[row][d]) = make_float2(o0[dt][0] * inv_l0, o0[dt][1] * inv_l0);
        *reinterpret_cast<float2*>(&sm.s_out[row + 8u][d]) = make_float2(o1[dt][0] * inv_l1, o1[dt][1] * inv_l1);
    }
    __syncthreads();
    for (uint32_t st = step_base; st <= last_step; ++st) {
        const uint32_t r = (st - step_base) * 8u + wid;
        const size_t head = static_cast<size_t>(st) * h_q + kvh * 8u + wid;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            const size_t gate = head * 512u + 256u + d;
            const size_t dst = head * 256u + d;
            if constexpr (Bf16GateOut) {
                const float g = bf16_to_f32(static_cast<const uint16_t*>(q_full_in)[gate]);
                static_cast<uint16_t*>(out_in)[dst] = qsa_f32_to_bf16(sm.s_out[r][d] * qsa_fast_sigmoidf(g));
            } else {
                const float g = static_cast<const float*>(q_full_in)[gate];
                static_cast<float*>(out_in)[dst] = sm.s_out[r][d] * qsa_fast_sigmoidf(g);
            }
        }
    }
}

// Wave 1: 2-Query-per-CTA sorted-union Sparse/Dense INT8-KV FP16 Tensor-Core prefill attention + fused sigmoid gate.
// Replaces the per-token decode split-KV kernel (qsa_sparse_splitkv_i8_tc + reduce) on the INT8-KV prefill path:
//   1. M=16 MMA rows = 2 adjacent queries x 8 GQA heads (the decode kernel leaves 8 of 16 rows empty).
//   2. One KV tile load per sorted block union serves both queries (adjacent queries share most blocks).
//   3. Register-prefetched K/V pipeline (K load hidden behind PV, V load hidden behind QK^T).
//   4. Fused 1/l normalization + sigmoid gate (no split scratch round trip, no reduce kernel).
// INT8 [-127, 127] -> FP16 is exact; Q uses the same per-(token, head) FP16 scaling (amax / 256) as the decode path,
// and every warp owns exactly one group-64 K/V scale (64 dims), so numerics match the decode kernel up to
// FP32 summation order.
// Grid: (h_kv, (batch + 1) / 2), Block: 128. Requires sm_80+ (mma.m16n8k16 + ldmatrix.trans), head_dim 256,
// h_q 16, h_kv 2.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t qsa_i8x2_to_f16x2(uint32_t biased, uint32_t sel) {
    // biased = int8 bytes ^ 0x80 -> 0x64XX f16 bit pattern = 1024 + (x + 128) exactly; subtract 1152.
    const uint32_t r = __byte_perm(biased, 0x64646464u, sel);
    __half2 h = *reinterpret_cast<const __half2*>(&r);
    h = __hsub2(h, __halves2half2(__ushort_as_half(static_cast<unsigned short>(0x6480u)),
                                  __ushort_as_half(static_cast<unsigned short>(0x6480u))));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 qsa_i8x8_to_f16x8(uint2 w) {
    const uint32_t a = w.x ^ 0x80808080u;
    const uint32_t b = w.y ^ 0x80808080u;
    return make_uint4(qsa_i8x2_to_f16x2(a, 0x4140u), qsa_i8x2_to_f16x2(a, 0x4342u),
                      qsa_i8x2_to_f16x2(b, 0x4140u), qsa_i8x2_to_f16x2(b, 0x4342u));
}
#endif  // __CUDA_ARCH__ >= 800

template <bool CompactBlocks>
__global__ void __launch_bounds__(128, 3)
qsa_prefill_sparse_i8_tc_2q_kernel(const float* __restrict__ q_all,
                                   const int8_t* __restrict__ k_cache,
                                   const uint16_t* __restrict__ k_scales,
                                   const int8_t* __restrict__ v_cache,
                                   const uint16_t* __restrict__ v_scales,
                                   const float* __restrict__ q_full_all,
                                   float* __restrict__ out_all,
                                   int32_t base_pos,
                                   uint32_t batch,
                                   uint32_t h_q,
                                   uint32_t h_kv,
                                   const int32_t* __restrict__ selected_batch,
                                   int32_t budget,
                                   QsaKvView kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union QsaI8Prefill2QSmem {
        alignas(16) uint16_t s_q_init[16][264];     //  8,448 B (__half)
        struct {
            union {
                alignas(16) uint16_t s_k[32][264];  // 16,896 B (__half, 0-way bank conflicts on B-fragment reads)
                alignas(16) uint16_t s_v[32][264];  // 16,896 B (__half, row-major V read via ldmatrix.trans)
            } kv_tile;
            alignas(16) float s_sp[4][16][33];      //  8,448 B
            alignas(16) float s_al[16];             //     64 B
            alignas(16) uint16_t s_ksc[32][4];      //    256 B
            alignas(16) uint16_t s_vsc[32][4];      //    256 B
            alignas(16) int32_t s_blk[2][8];        //     64 B
            uint32_t s_m0[2];
            uint32_t s_m1[2];
            int32_t s_nb[2];
            alignas(16) int32_t s_sel0[64];         //    256 B
            alignas(16) int32_t s_sel1[64];         //    256 B
            int32_t s_i0;
            int32_t s_i1;
            int32_t s_tail_pending;
        } kv;                                       // ~26.6 KiB
        alignas(16) float s_out[16][256];
    };
    // Static smem budget includes s_qsc + s_inv_l (2 x 16 floats = 128 B) below.
    static_assert(sizeof(QsaI8Prefill2QSmem) + 2u * 16u * sizeof(float) <= 28672u,
                  "QsaI8Prefill2QSmem + s_qsc + s_inv_l must fit 3 CTAs/SM");
    __shared__ QsaI8Prefill2QSmem sm;
    __shared__ float s_qsc[16];
    __shared__ float s_inv_l[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step0 = blockIdx.y * 2u;
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // warp = 64 dims = exactly one INT8 group-64 scale
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t h_sub = lane >> 3;
    const uint32_t t8 = lane & 7u;

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = has_q1 ? (seq_len0 + 1) : 0;
    const int32_t max_valid_tok = has_q1 ? seq_len1 : seq_len0;
    if (max_valid_tok <= 0) return;

    const bool use_sp0 = (selected_batch != nullptr && budget > 0 && seq_len0 > budget);
    const bool use_sp1 = (has_q1 && selected_batch != nullptr && budget > 0 && seq_len1 > budget);
    const size_t sel_stride = static_cast<size_t>(static_cast<uint32_t>(budget)) >> (CompactBlocks ? 2u : 0u);
    const int32_t* sel0 = use_sp0 ? (selected_batch + static_cast<size_t>(step0) * sel_stride) : nullptr;
    const int32_t* sel1 = use_sp1 ? (selected_batch + static_cast<size_t>(step1) * sel_stride) : nullptr;

    const int32_t tail0 = seq_len0 & 3;
    const int32_t tail1 = has_q1 ? (seq_len1 & 3) : 0;
    const int32_t n_blk0 = use_sp0 ? ((budget - tail0) >> 2) : (seq_len0 >> 2);
    const int32_t n_blk1 = has_q1 ? (use_sp1 ? ((budget - tail1) >> 2) : (seq_len1 >> 2)) : 0;
    const int32_t tail_blk = (tail0 > 0) ? (seq_len0 & ~3) : ((tail1 > 0) ? (seq_len1 & ~3) : -1);

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;  // log2(e) / sqrt(256)
    const uint32_t sm_row = d_grp * 4u + h_sub;  // 0..15 (rows 0..7 -> step0, 8..15 -> step1)
    const bool sm_is_q1 = (d_grp >= 2u);

    // 0. Q -> FP16 with per-(token, head) scale amax / 256 (identical to the decode INT8 TC path).
    for (uint32_t r = d_grp; r < 16u; r += 4u) {
        const uint32_t q_slot = r >> 3;
        const uint32_t h_loc = r & 7u;
        if (q_slot == 0u || has_q1) {
            const uint32_t st = step0 + q_slot;
            const uint32_t h_abs = kvh * 8u + h_loc;
            const float* qp = q_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u + lane * 8u;
            const float4 q0 = *reinterpret_cast<const float4*>(qp);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
            float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            qm = warp_max(qm);
            const float qsc = fmaxf(qm * (1.0f / 256.0f), 1e-12f);
            const float inv = 1.0f / qsc;
            uint4 out4;
            out4.x = pack_f32x2_f16x2_u32(q0.x * inv, q0.y * inv);
            out4.y = pack_f32x2_f16x2_u32(q0.z * inv, q0.w * inv);
            out4.z = pack_f32x2_f16x2_u32(q1.x * inv, q1.y * inv);
            out4.w = pack_f32x2_f16x2_u32(q1.z * inv, q1.w * inv);
            *reinterpret_cast<uint4*>(&sm.s_q_init[r][lane * 8u]) = out4;
            if (lane == 0u) s_qsc[r] = qsc;
        } else {
            *reinterpret_cast<uint4*>(&sm.s_q_init[r][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0u) s_qsc[r] = 0.0f;
        }
    }
    __syncthreads();
    const float sm_qsc = s_qsc[sm_row] * kAttnScaleLog2;
    uint32_t qa16[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 2u]);
        qa16[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + t4 * 2u]);
        qa16[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]);
        qa16[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + 8u + t4 * 2u]);
    }
    __syncthreads();  // s_q_init is dead -> reuse as sm.kv

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f; o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f; o1[dt][1] = 0.0f;
    }

    int32_t base0 = 0;
    int32_t base1 = 0;

    // Sorted-union block scheduler (identical to qsa_prefill_sparse_i4_tc_2q_v2_kernel).
    auto merge_next_tile = [&](uint32_t dst_buf) {
        const int32_t i0_in = sm.kv.s_i0;
        const int32_t i1_in = sm.kv.s_i1;
        const bool tail_pend_in = (sm.kv.s_tail_pending != 0);
        {
            const int32_t off0 = i0_in - base0;
            const int32_t off1 = i1_in - base1;
            const bool can_merge16 =
                (i0_in + 8 <= n_blk0) && (i1_in + 8 <= n_blk1) &&
                (off0 >= 0 && off0 + 8 <= 64) && (off1 >= 0 && off1 + 8 <= 64) &&
                (!tail_pend_in || (sm.kv.s_sel0[off0 + 7] < tail_blk && sm.kv.s_sel1[off1 + 7] < tail_blk));
            if (can_merge16) {
                if (tid < 16u) {
                    const uint32_t is_b = tid >> 3;
                    const uint32_t idx = tid & 7u;
                    const int32_t* mine = is_b ? (sm.kv.s_sel1 + off1) : (sm.kv.s_sel0 + off0);
                    const int32_t* other = is_b ? (sm.kv.s_sel0 + off0) : (sm.kv.s_sel1 + off1);
                    const int32_t val = mine[idx];
                    int32_t lo = 0;
                    if (other[lo + 4] < val) lo += 4;
                    if (other[lo + 2] < val) lo += 2;
                    if (other[lo + 1] < val) lo += 1;
                    if (other[lo] < val) lo += 1;
                    const bool has_eq = (lo < 8) && (other[lo] == val);
                    const uint32_t eq_ballot = __ballot_sync(0xFFFFu, has_eq);
                    const uint32_t my_eq_mask = is_b ? (eq_ballot >> 8) : (eq_ballot & 0xFFu);
                    const int32_t dups_before = __popc(my_eq_mask & ((1u << idx) - 1u));
                    const int32_t rank = static_cast<int32_t>(idx) + lo - dups_before;
                    const uint32_t cons = __ballot_sync(0xFFFFu, rank < 8);
                    if (rank < 8 && (!is_b || !has_eq)) {
                        sm.kv.s_blk[dst_buf][rank] = val;
                    }
                    uint32_t m0_lane = (!is_b && rank < 8) ? (0xFu << (rank * 4)) : 0u;
                    uint32_t m1_lane = (is_b && rank < 8) ? (0xFu << (rank * 4)) : 0u;
#pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        m0_lane |= __shfl_xor_sync(0xFFFFu, m0_lane, sh);
                        m1_lane |= __shfl_xor_sync(0xFFFFu, m1_lane, sh);
                    }
                    if (tid == 0u) {
                        sm.kv.s_i0 = i0_in + __popc(cons & 0xFFu);
                        sm.kv.s_i1 = i1_in + __popc(cons >> 8);
                        sm.kv.s_m0[dst_buf] = m0_lane;
                        sm.kv.s_m1[dst_buf] = m1_lane;
                        sm.kv.s_nb[dst_buf] = 8;
                    }
                }
                return;
            }
        }
        if (tid == 0u) {
            int32_t i0 = i0_in;
            int32_t i1 = i1_in;
            bool tail_pend = tail_pend_in;
            uint32_t m0 = 0u;
            uint32_t m1 = 0u;
            int32_t nb_tile = 0;
            while (nb_tile < 8 && (i0 < n_blk0 || i1 < n_blk1)) {
                const int32_t b0 = (i0 < n_blk0) ? sm.kv.s_sel0[i0 - base0] : 0x7FFFFFFF;
                const int32_t b1 = (i1 < n_blk1) ? sm.kv.s_sel1[i1 - base1] : 0x7FFFFFFF;
                const int32_t bm = (b0 < b1) ? b0 : b1;
                sm.kv.s_blk[dst_buf][nb_tile] = bm;
                if (b0 == bm) {
                    m0 |= (0xFu << (nb_tile * 4));
                    ++i0;
                }
                if (b1 == bm) {
                    m1 |= (0xFu << (nb_tile * 4));
                    ++i1;
                }
                if (tail_pend && bm == tail_blk) {
                    if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                    if (tail1 > 0) m1 |= (((1u << tail1) - 1u) << (nb_tile * 4));
                    tail_pend = false;
                }
                ++nb_tile;
            }
            if (nb_tile < 8 && tail_pend) {
                sm.kv.s_blk[dst_buf][nb_tile] = tail_blk;
                if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                if (tail1 > 0) m1 |= (((1u << tail1) - 1u) << (nb_tile * 4));
                tail_pend = false;
                ++nb_tile;
            }
            sm.kv.s_i0 = i0;
            sm.kv.s_i1 = i1;
            sm.kv.s_tail_pending = tail_pend ? 1 : 0;
            sm.kv.s_m0[dst_buf] = m0;
            sm.kv.s_m1[dst_buf] = m1;
            sm.kv.s_nb[dst_buf] = nb_tile;
        }
    };

    // Each warp loads 2 blocks (8 tokens): 8 B per lane per 256-dim INT8 row + one 8 B group-64 scale row.
    auto load_tile = [&](bool is_v, uint32_t src_buf, int32_t nb_t, uint2 reg[2][4], uint2 sc[2]) {
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            const int32_t abs_base = (static_cast<int32_t>(b_idx) < nb_t) ? sm.kv.s_blk[src_buf][b_idx] : -1;
            // abs_base < 0 (empty slot or invalid selection) loads zeros instead of indexing out of bounds.
            if (abs_base >= 0) {
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                const int8_t* d_base = pg ? reinterpret_cast<const int8_t*>(
                                                pg + (is_v ? QsaKvView::kVDataOff : QsaKvView::kKDataOff))
                                          : (is_v ? v_cache : k_cache);
                const uint16_t* s_base = pg ? reinterpret_cast<const uint16_t*>(
                                                  pg + (is_v ? QsaKvView::kVScaleOff : QsaKvView::kKScaleOff))
                                            : (is_v ? v_scales : k_scales);
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t = abs_base + j;
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        reg[step_b][j] = *reinterpret_cast<const uint2*>(d_base + ridx * 256u + lane * 8u);
                    } else {
                        reg[step_b][j] = make_uint2(0u, 0u);
                    }
                }
                if (lane < 4u) {
                    const int32_t t = abs_base + static_cast<int32_t>(lane);
                    if (t < max_valid_tok) {
                        const size_t ridx = static_cast<size_t>(pg ? (static_cast<uint32_t>(t) & QsaKvView::kPageMask)
                                                                   : static_cast<uint32_t>(t)) * h_kv + kvh;
                        sc[step_b] = *reinterpret_cast<const uint2*>(s_base + ridx * 4u);
                    } else {
                        sc[step_b] = make_uint2(0u, 0u);
                    }
                }
            } else {
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) reg[step_b][j] = make_uint2(0u, 0u);
                if (lane < 4u) sc[step_b] = make_uint2(0u, 0u);
            }
        }
    };

    auto store_tile = [&](uint16_t (*dst)[264], uint16_t (*dst_sc)[4], uint2 reg[2][4], uint2 sc[2]) {
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t t_base = (d_grp + step_b * 4u) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                *reinterpret_cast<uint4*>(&dst[t_base + j][lane * 8u]) = qsa_i8x8_to_f16x8(reg[step_b][j]);
            }
            if (lane < 4u) {
                *reinterpret_cast<uint2*>(&dst_sc[t_base + lane][0]) = sc[step_b];
            }
        }
    };

    // Prologue: stage first 64 blocks of sel0/sel1, merge tile 0, K tile 0 -> s_k, prefetch V tile 0.
    if (tid < 64u) {
        const int32_t idx = static_cast<int32_t>(tid);
        if (idx < n_blk0) {
            sm.kv.s_sel0[tid] = sel0 ? sel0[CompactBlocks ? idx : idx * 4] : (idx * 4);
        }
    } else {
        const int32_t idx = static_cast<int32_t>(tid - 64u);
        if (idx < n_blk1) {
            sm.kv.s_sel1[tid - 64u] = sel1 ? sel1[CompactBlocks ? idx : idx * 4] : (idx * 4);
        }
    }
    if (tid == 0u) {
        sm.kv.s_i0 = 0;
        sm.kv.s_i1 = 0;
        sm.kv.s_tail_pending = (tail_blk >= 0) ? 1 : 0;
    }
    __syncthreads();
    merge_next_tile(0u);
    __syncthreads();

    uint2 kv_reg[2][4];
    uint2 sc_reg[2];
    sc_reg[0] = make_uint2(0u, 0u);
    sc_reg[1] = make_uint2(0u, 0u);
    uint32_t cur_buf = 0u;
    int32_t cur_nb = sm.kv.s_nb[0];
    if (cur_nb > 0) {
        load_tile(false, 0u, cur_nb, kv_reg, sc_reg);
        store_tile(sm.kv.kv_tile.s_k, sm.kv.s_ksc, kv_reg, sc_reg);
        load_tile(true, 0u, cur_nb, kv_reg, sc_reg);
        __syncthreads();
    }

    while (cur_nb > 0) {
        const uint32_t next_buf = cur_buf ^ 1u;

        // Step 1: QK^T (V tile in flight in kv_reg) -> per-warp group-64 partial scores.
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; nb += 2u) {
            float t[2][4] = {};
#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = d_grp * 64u + ki * 16u;
                const uint16_t* kp = &sm.kv.kv_tile.s_k[nb * 8u + (lane & 15u)]
                                                            [ko + (lane >> 4) * 8u];
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(kp));
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma_m16n8k16_f16(t[0][0], t[0][1], t[0][2], t[0][3],
                                 qa16[ki][0], qa16[ki][1], qa16[ki][2], qa16[ki][3], b0, b2);
                mma_m16n8k16_f16(t[1][0], t[1][1], t[1][2], t[1][3],
                                 qa16[ki][0], qa16[ki][1], qa16[ki][2], qa16[ki][3], b1, b3);
            }
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n) {
                const uint32_t c0 = (nb + n) * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float ksc0 = f16_to_f32(sm.kv.s_ksc[c0][d_grp]);
                const float ksc1 = f16_to_f32(sm.kv.s_ksc[c1][d_grp]);
                sm.kv.s_sp[d_grp][grp][c0] = t[n][0] * ksc0;
                sm.kv.s_sp[d_grp][grp][c1] = t[n][1] * ksc1;
                sm.kv.s_sp[d_grp][8u + grp][c0] = t[n][2] * ksc0;
                sm.kv.s_sp[d_grp][8u + grp][c1] = t[n][3] * ksc1;
            }
        }
        // Coalesced refill of s_sel0 / s_sel1 (CTA-uniform base registers).
        const int32_t cur_i0 = sm.kv.s_i0;
        const int32_t cur_i1 = sm.kv.s_i1;
        if (base0 + 64 < n_blk0 && cur_i0 + 8 > base0 + 64) {
            if (tid < 64u) {
                const int32_t idx = cur_i0 + static_cast<int32_t>(tid);
                if (idx < n_blk0) {
                    sm.kv.s_sel0[tid] = sel0 ? sel0[CompactBlocks ? idx : idx * 4] : (idx * 4);
                }
            }
            base0 = cur_i0;
        }
        if (base1 + 64 < n_blk1 && cur_i1 + 8 > base1 + 64) {
            if (tid >= 64u) {
                const int32_t idx = cur_i1 + static_cast<int32_t>(tid - 64u);
                if (idx < n_blk1) {
                    sm.kv.s_sel1[tid - 64u] = sel1 ? sel1[CompactBlocks ? idx : idx * 4] : (idx * 4);
                }
            }
            base1 = cur_i1;
        }
        __syncthreads();  // s_k dead, s_sp / s_sel ready

        // Step 2: 4-warp online softmax + V -> s_v / s_vsc + merge NEXT tile.
        {
            const uint32_t mq = sm_is_q1 ? sm.kv.s_m1[cur_buf] : sm.kv.s_m0[cur_buf];
            float sv[4];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float s = (sm.kv.s_sp[0][sm_row][c] + sm.kv.s_sp[1][sm_row][c] +
                                 sm.kv.s_sp[2][sm_row][c] + sm.kv.s_sp[3][sm_row][c]) * sm_qsc;
                sv[j] = ((mq >> c) & 1u) ? s : -1e30f;
                rmax = fmaxf(rmax, sv[j]);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t c = t8 + j * 8u;
                const float e = (has && ((mq >> c) & 1u)) ? exp2f(sv[j] - nm) : 0.0f;
                rsum += e;
                sm.kv.s_sp[0][sm_row][c] = e;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 4);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t8 == 0u) sm.kv.s_al[sm_row] = alpha;
        }
        store_tile(sm.kv.kv_tile.s_v, sm.kv.s_vsc, kv_reg, sc_reg);
        merge_next_tile(next_buf);
        __syncthreads();  // s_v, s_vsc, s_sp[0], s_al, s_blk[next_buf] ready

        // Step 3: prefetch NEXT K tile into registers, then PV (hides K latency).
        const int32_t next_nb = sm.kv.s_nb[next_buf];
        if (next_nb > 0) {
            load_tile(false, next_buf, next_nb, kv_reg, sc_reg);
        }

        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
        if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o0[dt][0] *= alpha0;
                o0[dt][1] *= alpha0;
            }
        }
        if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                o1[dt][0] *= alpha1;
                o1[dt][1] *= alpha1;
            }
        }
        {
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = ka + 8u;
                const float va0 = f16_to_f32(sm.kv.s_vsc[ka + 0u][d_grp]);
                const float va1 = f16_to_f32(sm.kv.s_vsc[ka + 1u][d_grp]);
                const float vb0 = f16_to_f32(sm.kv.s_vsc[kb + 0u][d_grp]);
                const float vb1 = f16_to_f32(sm.kv.s_vsc[kb + 1u][d_grp]);
                pv0[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * va0;
                pv0[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * va1;
                pv0[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * vb0;
                pv0[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * vb1;
                pv1[sk][0] = sm.kv.s_sp[0][8u + grp][ka + 0u] * va0;
                pv1[sk][1] = sm.kv.s_sp[0][8u + grp][ka + 1u] * va1;
                pv1[sk][2] = sm.kv.s_sp[0][8u + grp][kb + 0u] * vb0;
                pv1[sk][3] = sm.kv.s_sp[0][8u + grp][kb + 1u] * vb1;
                pmax0 = fmaxf(pmax0, fmaxf(fmaxf(pv0[sk][0], pv0[sk][1]), fmaxf(pv0[sk][2], pv0[sk][3])));
                pmax1 = fmaxf(pmax1, fmaxf(fmaxf(pv1[sk][0], pv1[sk][1]), fmaxf(pv1[sk][2], pv1[sk][3])));
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 1));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xffffffffu, pmax0, 2));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 1));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xffffffffu, pmax1, 2));
            const float psc0 = fmaxf(pmax0 * (1.0f / 256.0f), 1e-12f);
            const float inv_p0 = (pmax0 > 0.0f) ? (1.0f / psc0) : 0.0f;
            const float psc1 = fmaxf(pmax1 * (1.0f / 256.0f), 1e-12f);
            const float inv_p1 = (pmax1 > 0.0f) ? (1.0f / psc1) : 0.0f;
            uint32_t pa16[2][4];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv0[sk][0] * inv_p0, pv0[sk][1] * inv_p0);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv1[sk][0] * inv_p1, pv1[sk][1] * inv_p1);
                pa16[sk][2] = pack_f32x2_f16x2_u32(pv0[sk][2] * inv_p0, pv0[sk][3] * inv_p0);
                pa16[sk][3] = pack_f32x2_f16x2_u32(pv1[sk][2] * inv_p1, pv1[sk][3] * inv_p1);
            }
#pragma unroll
            for (uint32_t np = 0u; np < 4u; ++np) {
                const uint32_t n0 = d_grp * 64u + np * 16u;
                float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint16_t* vp = &sm.kv.kv_tile.s_v[sk * 16u + (lane & 15u)][n0 + (lane >> 4) * 8u];
                    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(vp));
                    uint32_t r0, r1, r2, r3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                                 : "r"(saddr));
                    mma_m16n8k16_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                                     pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], r0, r1);
                    mma_m16n8k16_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                     pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], r2, r3);
                }
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t dt = np * 2u + h;
                    o0[dt][0] = fmaf(acc[h][0], psc0, o0[dt][0]);
                    o0[dt][1] = fmaf(acc[h][1], psc0, o0[dt][1]);
                    o1[dt][0] = fmaf(acc[h][2], psc1, o1[dt][0]);
                    o1[dt][1] = fmaf(acc[h][3], psc1, o1[dt][1]);
                }
            }
        }
        __syncthreads();  // PV done reading s_v / s_sp[0]

        cur_buf = next_buf;
        cur_nb = next_nb;
        if (cur_nb > 0) {
            // Step 4: prefetched K -> s_k / s_ksc, issue V prefetch for the same tile.
            store_tile(sm.kv.kv_tile.s_k, sm.kv.s_ksc, kv_reg, sc_reg);
            load_tile(true, cur_buf, cur_nb, kv_reg, sc_reg);
            __syncthreads();
        }
    }

    // Fused 1/l normalization + exact sigmoid output gate (FP32 out [step][h_q][256]).
    if (t8 == 0u) {
        s_inv_l[sm_row] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = s_inv_l[grp];
    const float inv_l1 = s_inv_l[8u + grp];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        // Each 16-lane float2 transaction spans four heads; XOR their 8-word
        // segments to cover all 32 banks without changing global lane order.
        const uint32_t d = (d_grp * 64u + dt * 8u + t4 * 2u) ^ ((grp & 3u) << 3);
        *reinterpret_cast<float2*>(&sm.s_out[grp][d]) = make_float2(o0[dt][0] * inv_l0, o0[dt][1] * inv_l0);
        if (has_q1)
            *reinterpret_cast<float2*>(&sm.s_out[8u + grp][d]) = make_float2(o1[dt][0] * inv_l1, o1[dt][1] * inv_l1);
    }
    __syncthreads();
    const uint32_t n_rows = has_q1 ? 16u : 8u;
    for (uint32_t r = d_grp; r < n_rows; r += 4u) {
        const uint32_t st = step0 + (r >> 3);
        const uint32_t h_abs = kvh * 8u + (r & 7u);
        const float* gate = q_full_all + (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
        float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            dst[d] = sm.s_out[r][d ^ ((r & 3u) << 3)] * sigmoidf(gate[d]);
        }
    }
#endif
}

}  // namespace

static void ensure_qsa_prefill_tc_smem_carveout() {
    static std::once_flag once;
    std::call_once(once, [] {
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<false, false, true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<false, false, false>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<true, true, true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_dense_i4_tc_4q_kernel<true, true, false>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, false>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, false>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, false>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, false>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, false>));
    });
}

static void ensure_qsa_radix12_smem_carveout() {
    static std::once_flag once;
    std::call_once(once, [] {
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_indexer_radix12_fused_kernel<true>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_indexer_radix12_fused_kernel<false>));
    });
}

namespace qsa_internal {

bool launch_indexer_append_k_prefill(const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off,
                                     const float* idx_k_ln_dev, float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                                     int32_t base_pos, uint32_t batch, uint32_t idx_dim, uint32_t n_rot,
                                     float eps, float theta_scale, QsaKvView kv,
                                     int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                     cudaStream_t cs, std::string& err) {
    const uint32_t ubase = static_cast<uint32_t>(base_pos);
    const uint32_t first_b = ubase >> 2;
    const uint32_t end_b = (ubase + batch) >> 2;
    const uint32_t n_blocks = (end_b > first_b) ? (end_b - first_b) : 0u;
    if (n_blocks > 0u) {
        qsa_indexer_append_k_prefill_par_kernel<<<n_blocks, idx_dim, 0, cs>>>(
            idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
            base_pos, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
        if (!check_launch("qsa_indexer_append_k_prefill_par", err)) return false;
    }
    qsa_indexer_update_tail_prefill_kernel<<<1u, idx_dim, 0, cs>>>(
        idx_qk_dev, idx_qk_stride, idx_k_off, idx_tail_3x128_dev, ubase, batch, idx_dim);
    return check_launch("qsa_indexer_update_tail_prefill", err);
}

bool launch_indexer_score_fp8tc_prefill(bool qmma_sf, uint32_t n_splits, uint32_t n_groups,
                                        const float* idx_qk_batch_dev, uint32_t idx_qk_stride,
                                        const float* idx_q_ln_dev, float* block_scores_batch_dev,
                                        uint32_t scores_stride, int32_t base_pos, uint32_t batch,
                                        int32_t budget, uint32_t idx_heads, uint32_t idx_dim,
                                        uint32_t n_rot, float eps, float theta_scale, QsaKvView kv,
                                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                        cudaStream_t cs, std::string& err) {
    // Each split writes disjoint 64-block score tiles (no cross-CTA reduction).
    // The small-device grid typically has just 64 CTAs. Aim for two per SM
    // without duplicating Q prep for fewer than four K tiles per split.
    static std::atomic<int> sm_counts[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        int sms = sm_counts[dev].load(std::memory_order_relaxed);
        if (sms == 0 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
            sm_counts[dev].store(sms, std::memory_order_relaxed);
        if (sms >= 128) {
            const uint32_t target = (2u * static_cast<uint32_t>(sms) + n_groups - 1u) / n_groups;
            const uint32_t tiles = ((static_cast<uint32_t>(base_pos) + batch) / 4u + 63u) / 64u;
            n_splits = std::max(n_splits, std::min(target, tiles / 4u));
        }
    }
    if (qmma_sf) {
        qsa_indexer_score_fp8tc_prefill_kernel<true><<<dim3(n_splits, n_groups), 256u, 0, cs>>>(
            idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
            block_scores_batch_dev, scores_stride, base_pos, batch, budget,
            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
    } else {
        qsa_indexer_score_fp8tc_prefill_kernel<false><<<dim3(n_splits, n_groups), 256u, 0, cs>>>(
            idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
            block_scores_batch_dev, scores_stride, base_pos, batch, budget,
            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev);
    }
    return check_launch("qsa_indexer_score_fp8tc_prefill", err);
}

bool launch_indexer_radix12_prefill(bool compact_blocks, const float* block_scores_batch_dev,
                                    uint32_t scores_stride, int32_t* out_batch_dev,
                                    int32_t base_pos, uint32_t batch, int32_t budget,
                                    cudaStream_t cs, std::string& err) {
    ensure_qsa_radix12_smem_carveout();
    if (compact_blocks) {
        qsa_indexer_radix12_fused_kernel<true><<<batch, 256u, 0, cs>>>(
            block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
        return check_launch("qsa_indexer_radix12_fused_blocks", err);
    }
    qsa_indexer_radix12_fused_kernel<false><<<batch, 256u, 0, cs>>>(
        block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
    return check_launch("qsa_indexer_radix12_fused_full", err);
}

bool launch_prefill_i4_tc_f32_window(bool qmma_sf, bool all_dense,
                                     const float* q_dev, const int8_t* k_cache_i8_dev,
                                     const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                                     const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                                     float* out_dev, int32_t base_pos, uint32_t batch,
                                     uint32_t h_q, uint32_t h_kv,
                                     const int32_t* selected_cells_batch, int32_t budget,
                                     QsaKvView kv, cudaStream_t cs, std::string& err) {
    ensure_qsa_prefill_tc_smem_carveout();
    if (all_dense) {
        if (qmma_sf) {
            qsa_prefill_dense_i4_tc_4q_kernel<false, false, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_dev, out_dev, base_pos, batch, h_q, h_kv, kv);
        } else {
            qsa_prefill_dense_i4_tc_4q_kernel<false, false, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_dev, out_dev, base_pos, batch, h_q, h_kv, kv);
        }
        return check_launch("qsa_prefill_dense_i4_tc_4q", err);
    }
    if (qmma_sf) {
        qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
    } else {
        qsa_prefill_sparse_i4_tc_2q_v2_kernel<false, false, false, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_dev, nullptr, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
    }
    return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_m16", err);
}

}  // namespace qsa_internal

bool qsa_prefill_i4_tc_fp8q_bf16_window(const uint8_t* q_fp8_dev,
                                        const float* q_sc_dev,
                                        const int8_t* k_cache_i8_dev,
                                        const uint16_t* k_scales_f16_dev,
                                        const int8_t* v_cache_i8_dev,
                                        const uint16_t* v_scales_f16_dev,
                                        const uint16_t* q_full_bf16_dev,
                                        uint16_t* out_bf16_dev,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        uint32_t head_dim,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* selected_blocks_batch,
                                        int32_t budget,
                                        QsaKvView kv,
                                        bool compact_blocks) {
    if (batch == 0u) return true;
    EXTENSA_ASSERT(!is_sm61_qsa() && kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u);
    ensure_qsa_prefill_tc_smem_carveout();
    auto cs = static_cast<cudaStream_t>(stream);
    const bool qmma_sf = use_qsa_qmma_sf();
    const bool all_dense =
        (selected_blocks_batch == nullptr) || (budget <= 0) ||
        (base_pos + static_cast<int32_t>(batch) <= budget);
    if (all_dense) {
        if (qmma_sf) {
            qsa_prefill_dense_i4_tc_4q_kernel<true, true, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, kv);
        } else {
            qsa_prefill_dense_i4_tc_4q_kernel<true, true, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, kv);
        }
        return check_launch("qsa_prefill_dense_i4_tc_4q_fp8q", err);
    }
    if (use_qsa_prefill_v2()) {
        if (compact_blocks) {
            if (qmma_sf) {
                qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                    q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
            } else {
                qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, true, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                    q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
            }
            return check_launch("qsa_prefill_sparse_i4_tc_4q_bn64_fp8q_blk", err);
        }
        if (qmma_sf) {
            qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, true><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        } else {
            qsa_prefill_sparse_i4_tc_4q_bn64_kernel<true, true, false, false><<<dim3(h_kv, (batch + 3u) >> 2), 256u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        }
        return check_launch("qsa_prefill_sparse_i4_tc_4q_bn64_fp8q", err);
    }
    if (compact_blocks) {
        if (qmma_sf) {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        } else {
            qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, true, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
        }
        return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_fp8q_blk_m16", err);
    }
    if (qmma_sf) {
        qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
    } else {
        qsa_prefill_sparse_i4_tc_2q_v2_kernel<true, true, false, false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_fp8_dev, q_sc_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_bf16_dev, out_bf16_dev, base_pos, batch, h_q, h_kv, selected_blocks_batch, budget, kv);
    }
    return check_launch("qsa_prefill_sparse_i4_tc_2q_v2_fp8q_m16", err);
}

bool qsa_prefill_i8_tc_window_supported(uint32_t h_q, uint32_t h_kv, uint32_t head_dim, QsaKvView kv) {
    return !kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u && qsa_device_sm() >= 80;
}

namespace qsa_internal {
static bool qsa_prefill_i8_tc_window_impl(const float* q_dev,
                              const int8_t* k_cache_i8_dev,
                              const uint16_t* k_scales_f16_dev,
                              const int8_t* v_cache_i8_dev,
                              const uint16_t* v_scales_f16_dev,
                              const float* q_full_dev,
                              float* out_dev,
                              int32_t base_pos,
                              uint32_t batch,
                              uint32_t h_q,
                              uint32_t h_kv,
                              uint32_t head_dim,
                              void* stream,
                              std::string& err,
                              const int32_t* selected_cells_batch,
                              int32_t budget,
                              QsaKvView kv, bool compact_blocks) {
    if (batch == 0u) return true;
    EXTENSA_ASSERT(qsa_prefill_i8_tc_window_supported(h_q, h_kv, head_dim, kv));
    // Sparse selections are block bases, either compact or in every fourth cell.
    EXTENSA_ASSERT(selected_cells_batch == nullptr || budget <= 0 || (budget & 3) == 0);
    // cudaFuncSetAttribute is per device: track configured devices in a bitmask (multi-GPU safe).
    static std::atomic<uint64_t> smem_configured_devices{0ull};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        err = "qsa_prefill_i8_tc_window: cudaGetDevice failed";
        return false;
    }
    EXTENSA_ASSERT(dev >= 0 && dev < 64);
    const uint64_t dev_bit = 1ull << static_cast<uint32_t>(dev);
    if ((smem_configured_devices.load(std::memory_order_acquire) & dev_bit) == 0ull) {
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i8_tc_2q_kernel<false>));
        qsa_set_max_smem(reinterpret_cast<const void*>(qsa_prefill_sparse_i8_tc_2q_kernel<true>));
        smem_configured_devices.fetch_or(dev_bit, std::memory_order_acq_rel);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (compact_blocks) {
        qsa_prefill_sparse_i8_tc_2q_kernel<true><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
    } else {
        qsa_prefill_sparse_i8_tc_2q_kernel<false><<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
    }
    return check_launch("qsa_prefill_sparse_i8_tc_2q", err);
}

bool qsa_prefill_i8_tc_compact_window(const float* q, const int8_t* k, const uint16_t* ks,
                                      const int8_t* v, const uint16_t* vs, const float* q_full,
                                      float* out, int32_t base_pos, uint32_t batch, uint32_t h_q,
                                      uint32_t h_kv, uint32_t head_dim, void* stream, std::string& err,
                                      const int32_t* selected, int32_t budget, QsaKvView kv) {
    return qsa_prefill_i8_tc_window_impl(q, k, ks, v, vs, q_full, out, base_pos, batch, h_q,
                                         h_kv, head_dim, stream, err, selected, budget, kv, true);
}
}  // namespace qsa_internal

bool qsa_prefill_i8_tc_window(const float* q, const int8_t* k, const uint16_t* ks,
                              const int8_t* v, const uint16_t* vs, const float* q_full,
                              float* out, int32_t base_pos, uint32_t batch, uint32_t h_q,
                              uint32_t h_kv, uint32_t head_dim, void* stream, std::string& err,
                              const int32_t* selected, int32_t budget, QsaKvView kv) {
    return qsa_internal::qsa_prefill_i8_tc_window_impl(q, k, ks, v, vs, q_full, out, base_pos, batch,
                                                        h_q, h_kv, head_dim, stream, err, selected,
                                                        budget, kv, false);
}

}  // namespace extensa::models::qwen4_moe::kernels
