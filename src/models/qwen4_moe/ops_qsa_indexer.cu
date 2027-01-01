// Module: QSA indexer K append, FP8/tiled scoring, and radix/GVR top-K token selection kernels.
// Siblings: ops_qsa_decode.cu (GQA decode), ops_qsa_prefill.cu (TC prefill); shared header: ops_qsa_common.cuh.
// Entry points: qsa_indexer_append_k{,_window}, qsa_indexer_score_fp8_prefill,
//   qsa_indexer_radix_topk_window, qsa_indexer_topk_prefill, qsa_indexer_select{,_window}.
// Targets: sm_61/sm_75/sm_86/sm_89/sm_120a (routes prefill radix12/FP8-TC launches via qsa_internal).

#include "ops_qsa_common.cuh"
#include "extensa/ops/gemv.hpp"

#include <mutex>
#include <unordered_map>

namespace extensa::models::qwen4_moe::kernels {
using namespace qsa_internal;

namespace {

// Batched QSA MQA indexer key append across `batch` tokens + inline verify tail snapshot (1 launch, 0 D2D copies!).
__global__ void qsa_indexer_append_k_window_kernel(const float* __restrict__ idx_qk,
                                                   uint32_t idx_qk_stride,
                                                   uint32_t idx_k_off,
                                                   const float* __restrict__ k_ln,
                                                   float* __restrict__ tail,
                                                   float* __restrict__ pooled_k,
                                                   int32_t base_pos,
                                                   uint32_t batch,
                                                   uint32_t idx_dim,
                                                   uint32_t n_rot,
                                                   float eps,
                                                   float theta_scale,
                                                   uint8_t* __restrict__ snap_base,
                                                   uint64_t snap_stride_bytes,
                                                   uint64_t idx_tail_small_off_bytes,
                                                   QsaKvView kv,
                                                   uint32_t branch_split,
                                                   float* __restrict__ save_k_raw,
                                                   int32_t rope_delta,
                                                   const int32_t* __restrict__ mrope_pos_3d_all,
                                                   TreeSpecDesc tree,
                                                   uint64_t path_packed,
                                                   const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) base_pos = *base_pos_dev;
    const uint32_t d = threadIdx.x;
    // pdl_wait BEFORE the early return (steer/Opus review round 2): a PDL-launched kernel that exits without
    // synchronizing lets a downstream pdl_wait observe this kernel's completion while the predecessor is
    // still writing. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (d >= idx_dim) return;
    qsa_indexer_append_k_window_body(d, idx_qk, idx_qk_stride, idx_k_off, k_ln, tail, pooled_k,
                                     base_pos, batch, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                     save_k_raw, rope_delta, mrope_pos_3d_all, tree, path_packed,
                                     snap_base, snap_stride_bytes, idx_tail_small_off_bytes);
    pdl_trigger();
}

// Single-block (128 threads) QSA MQA indexer key append (compress_ratio=4, idx_dim=128).
__global__ void qsa_indexer_append_k_kernel(const float* __restrict__ k_raw,
                                            const float* __restrict__ k_ln,
                                            float* __restrict__ tail,
                                            float* __restrict__ pooled_k,
                                            int32_t pos,
                                            uint32_t idx_dim,
                                            uint32_t n_rot,
                                            float eps,
                                            float theta_scale,
                                            QsaKvView kv,
                                            int32_t rope_delta) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
    const float incoming = k_raw[d];
    if (slot < 3u) {
        tail[static_cast<size_t>(slot) * idx_dim + d] = incoming;
        return;
    }
    const float mean = 0.25f * (tail[d] + tail[idx_dim + d] + tail[2u * idx_dim + d] + incoming);
    float ss = warp_sum(mean * mean);
    __shared__ float smem[4];
    if ((d & 31u) == 0) smem[d >> 5] = ss;
    __syncthreads();
    float total = (d < 4u) ? smem[d] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    __syncthreads();

    __shared__ float normed[128];
    normed[d] = mean * inv_rms * k_ln[d];
    __syncthreads();

    const uint32_t b = static_cast<uint32_t>(pos) >> 2;
    const int32_t rope_pos = static_cast<int32_t>(b << 2) + rope_delta;
    float y = normed[d];
    const uint32_t half_rot = n_rot >> 1;
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        float s_ang, c_ang;
        qsa_rope_sincos(rope_pos, pair, theta_scale, s_ang, c_ang);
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

// Normalize idx_q [4, 128] + RoPE(pos) and compute ReLU-sum scores across all n_blocks completed blocks.
// Grid: n_blocks, Block: 128 (4 warps = 4 indexer query heads).
__global__ void qsa_indexer_score_kernel(const float* __restrict__ q_raw,
                                         const float* __restrict__ q_ln,
                                         const float* __restrict__ pooled_k,
                                         float* __restrict__ block_scores,
                                         int32_t pos,
                                         uint32_t n_blocks,
                                         uint32_t idx_dim,
                                         uint32_t n_rot,
                                         float eps,
                                         float theta_scale,
                                         QsaKvView kv) {
    const uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    const uint32_t wid = threadIdx.x >> 5;  // 0..3 = indexer query head
    const uint32_t lane = threadIdx.x & 31u;
    const float* pk = (kv.pages != nullptr)
        ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
           static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
        : (pooled_k + static_cast<size_t>(b) * idx_dim);
    const float* qh = q_raw + static_cast<size_t>(wid) * idx_dim;  // already normed+rotated!

    float acc = 0.0f;
    for (uint32_t d = lane; d < idx_dim; d += 32u) {
        acc = fmaf(pk[d], qh[d], acc);
    }
    acc = warp_sum(acc);
    __shared__ float h_dots[4];
    if (lane == 0) h_dots[wid] = fmaxf(acc, 0.0f);
    __syncthreads();
    if (threadIdx.x == 0) {
        block_scores[b] = h_dots[0] + h_dots[1] + h_dots[2] + h_dots[3];
    }
}

__global__ void qsa_indexer_prep_q_kernel(const float* __restrict__ q_raw,
                                          const float* __restrict__ q_ln,
                                          float* __restrict__ q_rot,
                                          int32_t pos,
                                          uint32_t idx_dim,
                                          uint32_t n_rot,
                                          float eps,
                                          float theta_scale,
                                          int32_t rope_delta,
                                          const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const float x = q_raw[static_cast<size_t>(h) * idx_dim + d];
    float ss = warp_sum(x * x);
    __shared__ float smem[4];
    if ((d & 31u) == 0) smem[d >> 5] = ss;
    __syncthreads();
    float total = (d < 4u) ? smem[d] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    __syncthreads();

    __shared__ float normed[128];
    normed[d] = x * inv_rms * q_ln[d];
    __syncthreads();

    float y = normed[d];
    const uint32_t half_rot = n_rot >> 1;
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                   ? mrope_pos_3d_all[static_cast<size_t>(pos) * 3u + (pair % 3u)]
                                   : (pos + rope_delta);
        float s_ang, c_ang;
        qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    q_rot[static_cast<size_t>(h) * idx_dim + d] = y;
}

// Single-block (256 threads) exact 32-bit binary-search threshold top-K block selector + expansion to cells.
// Selects the exact `need_blocks` highest-scoring blocks (ties broken by lower block index) + all tail cells.
__global__ void qsa_indexer_topk_cells_kernel(const float* __restrict__ block_scores,
                                              uint32_t n_blocks,
                                              uint32_t need_blocks,
                                              uint32_t seq_len,
                                              int32_t* __restrict__ out_cells) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt;

    // 32-bit binary search for threshold key T such that count(key >= T) >= need_blocks and count(key > T) < need_blocks.
    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        uint32_t local_ge = 0u;
        for (uint32_t b = tid; b < n_blocks; b += 256u) {
            if (f32_to_order_key(block_scores[b]) >= mid) ++local_ge;
        }
        // Block sum of local_ge
        uint32_t sum = local_ge;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 32);
        __shared__ uint32_t warp_sums[8];
        if ((tid & 31u) == 0) warp_sums[tid >> 5] = sum;
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
            for (int w = 0; w < 8; ++w) tot += warp_sums[w];
            s_cnt = tot;
        }
        __syncthreads();
        if (s_cnt >= need_blocks) lo = mid;
    }
    const uint32_t thresh = lo;

    // Count strictly greater than thresh so we know how many equal-to-thresh ties to include.
    uint32_t local_gt = 0u;
    for (uint32_t b = tid; b < n_blocks; b += 256u) {
        if (f32_to_order_key(block_scores[b]) > thresh) ++local_gt;
    }
    uint32_t sum_gt = local_gt;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_gt += __shfl_xor_sync(0xffffffffu, sum_gt, off, 32);
    __shared__ uint32_t warp_gt[8];
    if ((tid & 31u) == 0) warp_gt[tid >> 5] = sum_gt;
    __syncthreads();
    __shared__ uint32_t s_eq_quota;
    if (tid == 0) {
        uint32_t tot_gt = 0u;
        for (int w = 0; w < 8; ++w) tot_gt += warp_gt[w];
        s_eq_quota = (need_blocks > tot_gt) ? (need_blocks - tot_gt) : 0u;
    }
    __syncthreads();

    // Thread 0 writes selected cells in ascending block order (deterministic, fast: n_blocks <= 16K takes ~10 us).
    if (tid == 0) {
        uint32_t out_n = 0u;
        uint32_t eq_left = s_eq_quota;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t k = f32_to_order_key(block_scores[b]);
            bool take = false;
            if (k > thresh) {
                take = true;
            } else if (k == thresh && eq_left > 0u) {
                take = true;
                --eq_left;
            }
            if (take) {
                const int32_t c0 = static_cast<int32_t>(b << 2);
                out_cells[out_n++] = c0;
                out_cells[out_n++] = c0 + 1;
                out_cells[out_n++] = c0 + 2;
                out_cells[out_n++] = c0 + 3;
            }
        }
        for (uint32_t c = n_blocks << 2; c < seq_len; ++c) {
            out_cells[out_n++] = static_cast<int32_t>(c);
        }
    }
}

// 4-pass 8-bit radix threshold + 256-thread parallel ascending compaction (SPEC-05 A0 + Phase 8A).
// Phase 8A upgrades: warp-aggregated SMEM histogram (__match_any_sync on sm_70+), exact early-exit when
// incl == rem_need (skips redundant passes + tie-scan!), and optional CompactBlocks mode (writes 512 int32
// block bases b<<2 instead of 2,048 expanded cell IDs -> 4x less memory traffic!).
template <bool CompactBlocks = false>
__device__ __forceinline__ void radix_select_and_compact_256(const float* __restrict__ block_scores,
                                                             uint32_t n_blocks,
                                                             uint32_t need_blocks,
                                                             uint32_t seq_len,
                                                             int32_t* __restrict__ out_cells,
                                                             uint32_t tid,
                                                             uint32_t wid,
                                                             uint32_t lane,
                                                             uint32_t* s_hist,
                                                             uint32_t* s_meta) {
    uint32_t prefix = 0u;
    uint32_t rem_need = need_blocks;
    bool exact_done = false;
    if (n_blocks <= 2560u) {
        // Phase 7C: Single-pass register cache for <=10K context (eliminates 4x redundant block_scores loads + key conversions!).
        constexpr uint32_t kMaxRegChunks = 10u;
        uint32_t reg_k[kMaxRegChunks];
        const uint32_t n_chunks = (n_blocks + 255u) >> 8;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t b = ci * 256u + tid;
            reg_k[ci] = (b < n_blocks) ? f32_to_order_key(block_scores[b]) : 0u;
        }
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
            s_hist[tid] = 0u;
            __syncthreads();
            for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
                const uint32_t b = ci * 256u + tid;
                const uint32_t k = reg_k[ci];
                const bool active = (b < n_blocks) && ((k & mask) == prefix);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    const uint32_t bin = (k >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active_mask, bin);
                    if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
                        atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
#else
                if (active) {
                    atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                }
#endif
            }
            __syncthreads();
            const uint32_t b_rev = 255u - tid;
            const uint32_t cnt = s_hist[b_rev];
            uint32_t scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= static_cast<uint32_t>(off)) scan += up;
            }
            if (lane == 31u) s_meta[wid] = scan;
            if (tid == 0u) {
                s_meta[8] = 0u;
                s_meta[9] = 0u;
                s_meta[10] = 0u;
            }
            __syncthreads();
            uint32_t warp_off = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) warp_off += s_meta[w];
            }
            const uint32_t incl = warp_off + scan;
            const uint32_t excl = incl - cnt;
            if (excl < rem_need && incl >= rem_need) {
                s_meta[8] = b_rev;
                s_meta[9] = rem_need - excl;
                s_meta[10] = (incl == rem_need) ? 1u : 0u;
            }
            __syncthreads();
            prefix |= (s_meta[8] << shift);
            rem_need = s_meta[9];
            if (s_meta[10] != 0u) {
                exact_done = true;
                break;
            }
        }
        const uint32_t thresh = prefix;
        const uint32_t eq_quota = rem_need;

        uint32_t out_blocks = 0u;
        uint32_t eq_so_far = 0u;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t b = ci * 256u + tid;
            const bool valid = (b < n_blocks);
            const uint32_t k = valid ? reg_k[ci] : 0u;
            bool take = false;
            if (exact_done) {
                take = valid && (k >= thresh);
            } else {
                const bool is_gt = valid && (k > thresh);
                const bool is_eq = valid && (k == thresh);
                uint32_t chunk_eq = 0u;
                const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
                take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
                eq_so_far += chunk_eq;
            }

            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take) {
                const int32_t c0 = static_cast<int32_t>(b << 2);
                if constexpr (CompactBlocks) {
                    out_cells[out_blocks + take_rank] = c0;
                } else {
                    const uint32_t dst = (out_blocks + take_rank) << 2;
                    *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
                }
            }
            out_blocks += chunk_take;
        }
        if constexpr (!CompactBlocks) {
            const uint32_t tail_start = n_blocks << 2;
            const uint32_t tail_len = seq_len - tail_start;
            if (tid < tail_len) {
                out_cells[(out_blocks << 2) + tid] = static_cast<int32_t>(tail_start + tid);
            }
        }
        return;
    }

    const uint32_t n_chunks = (n_blocks + 255u) >> 8;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t b = ci * 256u + tid;
            const uint32_t k = (b < n_blocks) ? f32_to_order_key(block_scores[b]) : 0u;
            const bool active = (b < n_blocks) && ((k & mask) == prefix);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                const uint32_t bin = (k >> shift) & 0xFFu;
                const uint32_t peers = __match_any_sync(active_mask, bin);
                if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
                    atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
#else
            if (active) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
#endif
        }
        __syncthreads();
        // 256-thread parallel reversed-bucket suffix scan (replaces 256-step serial loop on thread 0!).
        const uint32_t b_rev = 255u - tid;
        const uint32_t cnt = s_hist[b_rev];
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= static_cast<uint32_t>(off)) scan += up;
        }
        if (lane == 31u) s_meta[wid] = scan;
        if (tid == 0u) {
            s_meta[8] = 0u;
            s_meta[9] = 0u;
            s_meta[10] = 0u;
        }
        __syncthreads();
        uint32_t warp_off = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_meta[w];
        }
        const uint32_t incl = warp_off + scan;
        const uint32_t excl = incl - cnt;
        if (excl < rem_need && incl >= rem_need) {
            s_meta[8] = b_rev;
            s_meta[9] = rem_need - excl;
            s_meta[10] = (incl == rem_need) ? 1u : 0u;
        }
        __syncthreads();
        prefix |= (s_meta[8] << shift);
        rem_need = s_meta[9];
        if (s_meta[10] != 0u) {
            exact_done = true;
            break;
        }
    }
    const uint32_t thresh = prefix;
    const uint32_t eq_quota = rem_need;

    uint32_t out_blocks = 0u;
    uint32_t eq_so_far = 0u;
    for (uint32_t base = 0u; base < n_blocks; base += 256u) {
        const uint32_t b = base + tid;
        const bool valid = (b < n_blocks);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        bool take = false;
        if (exact_done) {
            take = valid && (k >= thresh);
        } else {
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
            take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
            eq_so_far += chunk_eq;
        }

        uint32_t chunk_take = 0u;
        const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
        if (take) {
            const int32_t c0 = static_cast<int32_t>(b << 2);
            if constexpr (CompactBlocks) {
                out_cells[out_blocks + take_rank] = c0;
            } else {
                const uint32_t dst = (out_blocks + take_rank) << 2;
                out_cells[dst + 0u] = c0;
                out_cells[dst + 1u] = c0 + 1;
                out_cells[dst + 2u] = c0 + 2;
                out_cells[dst + 3u] = c0 + 3;
            }
        }
        out_blocks += chunk_take;
    }
    if constexpr (!CompactBlocks) {
        const uint32_t tail_start = n_blocks << 2;
        const uint32_t tail_len = seq_len - tail_start;
        if (tid < tail_len) {
            out_cells[(out_blocks << 2) + tid] = static_cast<int32_t>(tail_start + tid);
        }
    }
}

// SPEC-05 A0 Kernel 1 (batch <= 8): Multi-CTA tiled block scoring across ALL SMs!
// Loads each pooled_k block ONCE across all `batch` verify rows (8x less memory traffic!) with bit-exact dot order!
__global__ void qsa_indexer_score_tiled_window_kernel(const float* __restrict__ idx_qk_batch,
                                                      uint32_t idx_qk_stride,
                                                      const float* __restrict__ q_ln,
                                                      const float* __restrict__ pooled_k,
                                                      float* __restrict__ block_scores_batch,
                                                      uint32_t scores_stride,
                                                      int32_t orig_base_pos,
                                                      uint32_t step_off,
                                                      uint32_t batch,
                                                      int32_t budget,
                                                      uint32_t idx_heads,
                                                      uint32_t idx_dim,
                                                      uint32_t n_rot,
                                                      float eps,
                                                      float theta_scale,
                                                      QsaKvView kv,
                                                      uint32_t branch_split,
                                                      int32_t rope_delta,
                                                      const int32_t* __restrict__ mrope_pos_3d_all,
                                                      TreeSpecDesc tree) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;
    const uint32_t d = tid & 127u;

    __shared__ float s_q[8][4][128];  // 16 KB (fits up to 6 CTAs/SM)
    __shared__ float s_norm[2][128];
    __shared__ float s_red[8];
    pdl_wait();

    // 1. Prepare RMSNorm + RoPE queries for all active sparse verify rows (<= 8)
    for (uint32_t step = 0u; step < batch; ++step) {
        const uint32_t gstep = step_off + step;
        const int32_t seq_i = qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree);
        const int32_t cur_pos = seq_i - 1;
        const uint32_t seq_len = static_cast<uint32_t>(seq_i);
        if (static_cast<int32_t>(seq_len) <= budget) continue;
        const float* q_raw = idx_qk_batch + static_cast<size_t>(step) * idx_qk_stride;
        for (uint32_t h0 = 0u; h0 < idx_heads; h0 += 2u) {
            const uint32_t h = h0 + half_blk;
            const float x = (h < idx_heads && d < idx_dim) ? q_raw[static_cast<size_t>(h) * idx_dim + d] : 0.0f;
            const float ss = warp_sum(x * x);
            if (lane == 0u) s_red[wid] = ss;
            __syncthreads();
            if (h < idx_heads && d < idx_dim) {
                const uint32_t wbase = half_blk * 4u;
                const float tot = s_red[wbase] + s_red[wbase + 1u] + s_red[wbase + 2u] + s_red[wbase + 3u];
                const float inv_rms = rsqrtf(tot / static_cast<float>(idx_dim) + eps);
                s_norm[half_blk][d] = x * inv_rms * q_ln[d];
            }
            __syncthreads();
            if (h < idx_heads && d < idx_dim) {
                float y = s_norm[half_blk][d];
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    float s_ang, c_ang;
                    qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                    const float a = s_norm[half_blk][pair];
                    const float z = s_norm[half_blk][pair + half_rot];
                    y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                }
                s_q[step][h][d] = y;
            }
            __syncthreads();
        }
    }

    // 2. Multi-CTA tiled scoring: each warp loads each pooled key ONCE into 4 registers for all active rows!
    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + batch));
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t comm_blocks = static_cast<uint32_t>(orig_base_pos + 1) >> 2;
    const uint32_t stride_b = gridDim.x * 8u;
    for (uint32_t b = blockIdx.x * 8u + wid; b < max_blocks; b += stride_b) {
        const float* pk = (kv.pages != nullptr)
            ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
               static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
            : (pooled_k + static_cast<size_t>(b) * idx_dim);
        const float kv0 = pk[lane];
        const float kv1 = pk[lane + 32u];
        const float kv2 = pk[lane + 64u];
        const float kv3 = pk[lane + 96u];

        for (uint32_t step = 0u; step < batch; ++step) {
            const uint32_t gstep = step_off + step;
            const bool is_b = (branch_split > 0u && gstep >= branch_split);
            const uint32_t seq_len = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree));
            if (static_cast<int32_t>(seq_len) <= budget) continue;
            const uint32_t row_blocks = (tree.has_branch() || is_b) ? comm_blocks : (seq_len >> 2);
            if (b >= row_blocks) continue;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            a0 = fmaf(kv0, s_q[step][0][lane], a0);
            a0 = fmaf(kv1, s_q[step][0][lane + 32u], a0);
            a0 = fmaf(kv2, s_q[step][0][lane + 64u], a0);
            a0 = fmaf(kv3, s_q[step][0][lane + 96u], a0);
            if (idx_heads > 1u) {
                a1 = fmaf(kv0, s_q[step][1][lane], a1);
                a1 = fmaf(kv1, s_q[step][1][lane + 32u], a1);
                a1 = fmaf(kv2, s_q[step][1][lane + 64u], a1);
                a1 = fmaf(kv3, s_q[step][1][lane + 96u], a1);
            }
            if (idx_heads > 2u) {
                a2 = fmaf(kv0, s_q[step][2][lane], a2);
                a2 = fmaf(kv1, s_q[step][2][lane + 32u], a2);
                a2 = fmaf(kv2, s_q[step][2][lane + 64u], a2);
                a2 = fmaf(kv3, s_q[step][2][lane + 96u], a2);
            }
            if (idx_heads > 3u) {
                a3 = fmaf(kv0, s_q[step][3][lane], a3);
                a3 = fmaf(kv1, s_q[step][3][lane + 32u], a3);
                a3 = fmaf(kv2, s_q[step][3][lane + 64u], a3);
                a3 = fmaf(kv3, s_q[step][3][lane + 96u], a3);
            }
            a0 = warp_sum(a0);
            if (idx_heads > 1u) a1 = warp_sum(a1);
            if (idx_heads > 2u) a2 = warp_sum(a2);
            if (idx_heads > 3u) a3 = warp_sum(a3);
            if (lane == 0u) {
                block_scores_batch[static_cast<size_t>(step) * scores_stride + b] =
                    fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f) + fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
            }
        }
    }
    pdl_trigger();
}

// 26/52-CTA FP8-TC QSA Indexer Scorer for compressed group-4 FP8-E4M3 + FP16 scale K_idx (batch <= 8).
// Loads each 32-block FP8 K_idx tile ONCE for up to 8 verify tokens (2 M-groups x 4 N-warps = 8 warps).
// 1-barrier 8-warp-parallel in-register RoPE/RMSNorm Q-prep, 0-bank-conflict s_k[2][32][144] with cp.async
// double-buffering (sm_80+), full-rate QMMA.SF (sm_120a), balanced tile stride, PDL.
template <bool UseQmmaSf = true, bool UseCpAsync = true>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_score_fp8tc_window_kernel(const float* __restrict__ idx_qk_batch,
                                      uint32_t idx_qk_stride,
                                      const float* __restrict__ q_ln,
                                      float* __restrict__ block_scores_batch,
                                      uint32_t scores_stride,
                                      int32_t orig_base_pos,
                                      uint32_t step_off,
                                      uint32_t batch,
                                      int32_t budget,
                                      uint32_t idx_heads,
                                      uint32_t idx_dim,
                                      uint32_t n_rot,
                                      float eps,
                                      float theta_scale,
                                      QsaKvView kv,
                                      uint32_t branch_split,
                                      int32_t rope_delta,
                                      const int32_t* __restrict__ mrope_pos_3d_all,
                                      TreeSpecDesc tree,
                                      const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) orig_base_pos = *base_pos_dev;
    constexpr uint32_t kStages = UseCpAsync ? 2u : 1u;
    struct IdxFp8TcSmem {
        alignas(16) uint8_t s_q[8][4][128];         // 4,096 B
        alignas(16) float s_qsc[8][4];              //   128 B
        alignas(16) uint8_t s_k[kStages][32][144];  // 4,608 or 9,216 B (36 words/row -> 0 bank conflicts!)
        alignas(16) float s_ksc[kStages][32];       //   128 or   256 B
    };
    static_assert(sizeof(IdxFp8TcSmem) <= 15360u, "IdxFp8TcSmem must fit well within 48 KiB");
    __shared__ IdxFp8TcSmem sm;

    const uint32_t y_off = blockIdx.y * 8u;
    // NOTE (steer/Opus review round 2): the y_off/n_tiles guards moved AFTER pdl_wait() below -- a PDL-launched
    // kernel must not return without synchronizing. Everything up to the wait is pure arithmetic/pointers.
    const uint32_t local_batch = min(8u, batch - y_off);
    const float* q_chunk = idx_qk_batch + static_cast<size_t>(y_off) * idx_qk_stride;
    float* scores_chunk = block_scores_batch + static_cast<size_t>(y_off) * scores_stride;
    const uint32_t eff_step_off = step_off + y_off;

    // A tree can only score complete blocks through the anchor. Its descendants
    // live in physical slots, not in the linear pooled-key sequence.
    const bool full_tree = tree.has_branch() && eff_step_off + local_batch <= tree.n_nodes;
    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos) + (full_tree ? 1u : eff_step_off + local_batch);
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t n_tiles = (max_blocks + 31u) >> 5;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t half_rot = n_rot >> 1;

    // Zero s_q and s_qsc + prefetch read-only q_ln BEFORE pdl_wait() to hide launch/tail latency!
    for (uint32_t i = tid; i < 8u * 4u * 32u; i += 256u) {
        reinterpret_cast<uint32_t*>(&sm.s_q[0][0][0])[i] = 0u;
    }
    if (tid < 32u) {
        (&sm.s_qsc[0][0])[tid] = 0.0f;
    }
    const float qln0 = q_ln[lane];
    const float qln1 = q_ln[lane + 32u];
    const float qln2 = q_ln[lane + 64u];
    const float qln3 = q_ln[lane + 96u];
    // pdl_wait BEFORE the early returns (steer/Opus review round 2): a PDL-launched kernel that returns
    // without synchronizing lets a downstream pdl_wait observe this kernel's completion while the
    // predecessor is still writing block_scores. The zero+prefetch above still overlaps the wait.
    pdl_wait();
    if (y_off >= batch || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;
    if (blockIdx.x >= n_tiles) return;
    __syncthreads();

    // 1. 8-warp-parallel in-register RMSNorm + RoPE + FP8-E4M3 Q-prep (1 barrier total vs 64!).
    const uint32_t total_qh = local_batch * idx_heads;
    for (uint32_t q_idx = wid; q_idx < total_qh; q_idx += 8u) {
        const uint32_t step = q_idx / idx_heads;
        const uint32_t h = q_idx - step * idx_heads;
        const uint32_t gstep = eff_step_off + step;
        const int32_t seq_i = qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree);
        const int32_t cur_pos = seq_i - 1;
        const uint32_t seq_len = static_cast<uint32_t>(seq_i);
        if (static_cast<int32_t>(seq_len) <= budget) continue;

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
            // General fallback for arbitrary even n_rot <= 128 via warp shuffles (0 stack frame!).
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

    // 2. Map 8 warps = 2 M-groups (4 tokens x 4 heads = 16 rows each) x 4 N-warps (8 K-blocks each = 32/tile).
    const uint32_t m_grp = wid >> 2;
    const uint32_t nw = wid & 3u;
    const uint32_t bl_lo = m_grp * 4u + (grp >> 2);
    const uint32_t bl_hi = m_grp * 4u + 2u + (grp >> 2);
    const uint32_t h_loc = grp & 3u;

    const uint32_t comm_blocks = static_cast<uint32_t>(orig_base_pos + 1) >> 2;
    bool valid_lo = false, valid_hi = false;
    uint32_t row_blocks_lo = 0u, row_blocks_hi = 0u;
    if (bl_lo < local_batch) {
        const uint32_t gs = eff_step_off + bl_lo;
        const bool is_b = (branch_split > 0u && gs >= branch_split);
        const uint32_t sl = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gs, branch_split, tree));
        valid_lo = (static_cast<int32_t>(sl) > budget);
        row_blocks_lo = ((tree.has_branch() && gs < tree.n_nodes) || is_b) ? comm_blocks : (sl >> 2);
    }
    if (bl_hi < local_batch) {
        const uint32_t gs = eff_step_off + bl_hi;
        const bool is_b = (branch_split > 0u && gs >= branch_split);
        const uint32_t sl = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gs, branch_split, tree));
        valid_hi = (static_cast<int32_t>(sl) > budget);
        row_blocks_hi = ((tree.has_branch() && gs < tree.n_nodes) || is_b) ? comm_blocks : (sl >> 2);
    }
    const float qsc_lo = (valid_lo && h_loc < idx_heads) ? sm.s_qsc[bl_lo][h_loc] : 0.0f;
    const float qsc_hi = (valid_hi && h_loc < idx_heads) ? sm.s_qsc[bl_hi][h_loc] : 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = ki * 32u;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + 16u + t4 * 4u]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + 16u + t4 * 4u]) : 0u;
    }
#else
    uint32_t qa16[8][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 8u; ++ki) {
        const uint32_t ko = ki * 16u;
        qa16[ki][0] = valid_lo ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo][h_loc][ko + t4 * 2u])) : 0u;
        qa16[ki][1] = valid_hi ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi][h_loc][ko + t4 * 2u])) : 0u;
        qa16[ki][2] = valid_lo ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo][h_loc][ko + 8u + t4 * 2u])) : 0u;
        qa16[ki][3] = valid_hi ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi][h_loc][ko + 8u + t4 * 2u])) : 0u;
    }
#endif

    // 3. Balanced tile-strided CTA-uniform loop over 32-block compressed FP8 K_idx tiles (0 idle CTAs!).
    auto compute_tile = [&](uint32_t tile_idx, uint32_t buf) {
        const uint32_t gb = tile_idx * 32u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint32_t kr = nw * 8u + grp;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_k[buf][kr][ko + t4 * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_k[buf][kr][ko + 16u + t4 * 4u]);
            mma_m16n8k32_fp8<UseQmmaSf>(d0, d1, d2, d3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t ko = ki * 16u;
            const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[buf][kr][ko + t4 * 2u]));
            const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[buf][kr][ko + 8u + t4 * 2u]));
            mma_m16n8k16_f16(d0, d1, d2, d3, qa16[ki][0], qa16[ki][1], qa16[ki][2], qa16[ki][3], b0, b1);
        }
#endif

        const uint32_t c0 = nw * 8u + t4 * 2u;
        const uint32_t c1 = c0 + 1u;
        const float ksc0 = sm.s_ksc[buf][c0];
        const float ksc1 = sm.s_ksc[buf][c1];

        // Exact ReLU per head + unconditional warp-wide sum across all 4 heads (lane ^ 4, lane ^ 8).
        float r0 = fmaxf(0.0f, d0 * qsc_lo * ksc0);
        float r1 = fmaxf(0.0f, d1 * qsc_lo * ksc1);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 8);

        float r2 = fmaxf(0.0f, d2 * qsc_hi * ksc0);
        float r3 = fmaxf(0.0f, d3 * qsc_hi * ksc1);
        r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
        r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

        if (valid_lo && h_loc == 0u) {
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;
            if (g0 < row_blocks_lo && g0 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_lo) * scores_stride + g0] = r0;
            }
            if (g1 < row_blocks_lo && g1 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_lo) * scores_stride + g1] = r1;
            }
        }
        if (valid_hi && h_loc == 0u) {
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;
            if (g0 < row_blocks_hi && g0 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_hi) * scores_stride + g0] = r2;
            }
            if (g1 < row_blocks_hi && g1 < scores_stride) {
                scores_chunk[static_cast<size_t>(bl_hi) * scores_stride + g1] = r3;
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (UseCpAsync) {
        const uint32_t gl_async = tid >> 3;  // 0..31 (1 block/8 threads)
        const uint32_t ch_async = tid & 7u;  // 0..7 (16 B/thread -> 128 B/block)
        auto issue_async_tile = [&](uint32_t tile_idx, uint32_t buf) {
            const uint32_t g = tile_idx * 32u + gl_async;
            uint8_t* dst = &sm.s_k[buf][gl_async][ch_async * 16u];
            if (g < max_blocks) {
                const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                const uint32_t lb = g & QsaKvView::kPageIdxMask;
                qsa_cp_async_16b_cg(dst, ip + static_cast<size_t>(lb) * 128u + ch_async * 16u);
                if (ch_async == 0u) {
                    sm.s_ksc[buf][gl_async] =
                        f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb]);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                if (ch_async == 0u) sm.s_ksc[buf][gl_async] = 0.0f;
            }
            qsa_cp_async_commit();
        };

        issue_async_tile(blockIdx.x, 0u);
        qsa_cp_async_wait0();
        __syncthreads();

        uint32_t buf = 0u;
        for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x, buf ^= 1u) {
            const uint32_t next_tile = tile + gridDim.x;
            if (next_tile < n_tiles) {
                issue_async_tile(next_tile, buf ^ 1u);
            }
            compute_tile(tile, buf);
            if (next_tile < n_tiles) {
                qsa_cp_async_wait0();
                __syncthreads();
            }
        }
    } else
#endif
    {
        for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
            const uint32_t gb = tile * 32u;
            for (uint32_t gl = wid; gl < 32u; gl += 8u) {
                const uint32_t g = gb + gl;
                if (g < max_blocks) {
                    const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                    const uint32_t lb = g & QsaKvView::kPageIdxMask;
                    reinterpret_cast<uint32_t*>(&sm.s_k[0][gl][0])[lane] =
                        reinterpret_cast<const uint32_t*>(ip + static_cast<size_t>(lb) * 128u)[lane];
                    if (lane == 0u) {
                        sm.s_ksc[0][gl] = f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb]);
                    }
                } else {
                    reinterpret_cast<uint32_t*>(&sm.s_k[0][gl][0])[lane] = 0u;
                    if (lane == 0u) sm.s_ksc[0][gl] = 0.0f;
                }
            }
            __syncthreads();
            compute_tile(tile, 0u);
            __syncthreads();
        }
    }
    pdl_trigger();
}

// SPEC-05 A0 Kernel 2: Per-row 4-pass 8-bit radix selection + 256-thread parallel ascending compaction!
__global__ void qsa_indexer_radix_compact_window_kernel(const float* __restrict__ block_scores_batch,
                                                        uint32_t scores_stride,
                                                        int32_t* __restrict__ out_cells_batch,
                                                        int32_t orig_base_pos,
                                                        uint32_t step_off,
                                                        int32_t budget,
                                                        uint32_t branch_split,
                                                        TreeSpecDesc tree,
                                                        const int32_t* __restrict__ base_pos_dev = nullptr) {
    if (base_pos_dev != nullptr) orig_base_pos = *base_pos_dev;
    const uint32_t step = blockIdx.x;
    const uint32_t gstep = step_off + step;
    const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
    const bool is_b = !is_tree && (branch_split > 0u && gstep >= branch_split);
    const uint32_t seq_len = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree));
    // pdl_wait BEFORE the early return (steer/Opus review round 2): same transitive-dependency rationale as
    // the radix compact blocks kernel below -- a PDL-launched kernel that returns without synchronizing lets
    // a downstream pdl_wait observe THIS kernel's completion while the predecessor is still writing
    // block_scores. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (budget <= 0 || static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[11];
    // No radix threshold exists for rank zero. For tiny budgets discard
    // complete groups from the oldest end, matching decode's cell count.
    const int32_t tail = qsa_tree_total_tail(orig_base_pos, gstep, branch_split, tree);
    if (budget - tail < 4) {
        const int32_t count = ((budget - tail) & ~3) + tail;
        if (static_cast<int32_t>(tid) < count) {
            const int32_t idx = static_cast<int32_t>(seq_len) - count + static_cast<int32_t>(tid);
            out_cells[tid] = qsa_tree_dense_slot(orig_base_pos, gstep, idx, branch_split, tree);
        }
        pdl_trigger();
        return;
    }
    if (!is_tree && !is_b) {
        const uint32_t n_blocks = seq_len >> 2;
        const uint32_t tail_len = seq_len & 3u;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
        radix_select_and_compact_256<false>(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
    } else {
        const uint32_t comm_seq = static_cast<uint32_t>(orig_base_pos + 1);
        const uint32_t n_blocks = comm_seq >> 2;
        const uint32_t comm_tail_len = comm_seq & 3u;
        const uint32_t b_tail_len = is_tree ? static_cast<uint32_t>(tree.depth[gstep]) : (gstep - branch_split + 1u);
        const uint32_t total_tail = comm_tail_len + b_tail_len;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - total_tail) >> 2;
        radix_select_and_compact_256<false>(block_scores, n_blocks, need_blocks, comm_seq, out_cells, tid, wid, lane, s_hist, s_meta);
        if (tid < b_tail_len) {
            out_cells[(need_blocks << 2) + comm_tail_len + tid] = is_tree
                ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
        }
    }
    pdl_trigger();
}

// Phase 8A: Compact block-base radix selector (writes budget >> 2 int32s per token -> 4x less DRAM traffic!).
__global__ void qsa_indexer_radix_compact_blocks_kernel(const float* __restrict__ block_scores_batch,
                                                        uint32_t scores_stride,
                                                        int32_t* __restrict__ out_blocks_batch,
                                                        int32_t orig_base_pos,
                                                        int32_t budget) {
    const uint32_t step = blockIdx.x;
    const uint32_t seq_len = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step) + 1);
    // pdl_wait BEFORE the early return (steer/Opus review): a kernel launched with programmatic stream
    // serialization that returns without synchronizing lets a downstream pdl_wait observe THIS kernel's
    // completion while the predecessor is still writing block_scores, breaking the transitive dependency
    // when seq_len <= budget. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
    const uint32_t out_stride = static_cast<uint32_t>(budget) >> 2;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_blocks = out_blocks_batch + static_cast<size_t>(step) * out_stride;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[11];
    radix_select_and_compact_256<true>(block_scores, n_blocks, need_blocks, seq_len, out_blocks, tid, wid, lane, s_hist, s_meta);
    pdl_trigger();
}

// =================================================================================================
// Phase 13B: 100% Bit-Exact Multi-CTA Parallel 11+11+10-Bit Radix Top-K (activated ONLY > 128K!)
// Saturates all 26 SMs on decode (b=1..8) and cuts prefill passes from 4-5 down to 3 with float4!
// =================================================================================================
static constexpr uint32_t kRadixParMaxP = 32u;
static constexpr uint32_t kRadixParBins = 2048u;
static constexpr uint32_t kRadixParMinBlocks = 32768u;  // seq_len > 128K only (0.00% tax <= 128K!)

struct alignas(256) QsaRadixParRowState {
    uint32_t hist[kRadixParBins];          // 8,192 B (cleared on reduce via atomicExch)
    uint32_t part_gt[kRadixParMaxP];       //   128 B
    uint32_t part_eq[kRadixParMaxP];       //   128 B
    uint32_t part_out_off[kRadixParMaxP];  //   128 B
    uint32_t part_eq_take[kRadixParMaxP];  //   128 B
    uint32_t prefix;
    uint32_t rem_need;
    uint32_t exact_done;
    uint32_t done_cnt;
    uint32_t _pad[60];
};
static_assert(sizeof(QsaRadixParRowState) == 8960u, "QsaRadixParRowState must match qsa_radix_par_scratch_bytes");

struct RadixRowGeom {
    bool active;
    bool is_b;
    uint32_t n_blocks;
    uint32_t need_blocks;
    uint32_t comm_tail_len;
    uint32_t b_tail_len;
};

__device__ __forceinline__ RadixRowGeom compute_radix_row_geom(int32_t orig_base_pos,
                                                               uint32_t gstep,
                                                               int32_t budget,
                                                               uint32_t branch_split,
                                                               const TreeSpecDesc& tree = {}) {
    RadixRowGeom g{};
    const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
    g.is_b = is_tree || (branch_split > 0u && gstep >= branch_split);
    const uint32_t seq_len = static_cast<uint32_t>(qsa_tree_seq_len(orig_base_pos, gstep, branch_split, tree));
    if (static_cast<int32_t>(seq_len) <= budget) {
        g.active = false;
        return g;
    }
    g.active = true;
    if (!g.is_b) {
        g.n_blocks = seq_len >> 2;
        g.comm_tail_len = seq_len & 3u;
        g.b_tail_len = 0u;
    } else {
        const uint32_t comm_seq = static_cast<uint32_t>(orig_base_pos + 1);
        g.n_blocks = comm_seq >> 2;
        g.comm_tail_len = comm_seq & 3u;
        g.b_tail_len = is_tree ? static_cast<uint32_t>(tree.depth[gstep]) : (gstep - branch_split + 1u);
    }
    const int32_t tail = static_cast<int32_t>(g.comm_tail_len + g.b_tail_len);
    g.need_blocks = (budget <= tail || budget - tail < 4) ? 0u : static_cast<uint32_t>(budget - tail) >> 2;
    return g;
}

__device__ __forceinline__ void hist_add_bin_warp(uint32_t* s_hist, bool active, uint32_t bin, uint32_t lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    if (active) {
        const uint32_t peers = __match_any_sync(active_mask, bin);
        if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
            atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
        }
    }
#else
    (void) lane;
    if (active) {
        atomicAdd(&s_hist[bin], 1u);
    }
#endif
}

__device__ __forceinline__ void compute_aligned_f4_bounds(const float* base_ptr,
                                                          uint32_t start_p,
                                                          uint32_t end_p,
                                                          uint32_t& a_start,
                                                          uint32_t& a_end) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base_ptr);
    const uint32_t mis = static_cast<uint32_t>((addr >> 2) & 3u);
    const uint32_t lead_rem = (4u - ((mis + start_p) & 3u)) & 3u;
    a_start = min(end_p, start_p + lead_rem);
    const uint32_t tail_rem = (mis + end_p) & 3u;
    a_end = (end_p >= a_start + tail_rem) ? (end_p - tail_rem) : a_start;
}

// Exclusive CTA scan. Each half-word can also carry a separate count: a row
// has at most 32768 blocks, so neither the warp nor CTA sum can carry across.
__device__ __forceinline__ uint32_t wide_scan(uint32_t value, uint32_t* warp_totals) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    uint32_t sum = value;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= static_cast<uint32_t>(d)) sum += prev;
    }
    if (lane == 31u) warp_totals[warp] = sum;
    __syncthreads();
#pragma unroll
    for (uint32_t w = 0; w < 8; ++w) {
        if (w < warp) sum += warp_totals[w];
    }
    return sum - value;
}

struct WidePivot {
    uint32_t key, need, count;
};

template <int Shift, int Bins>
__device__ __forceinline__ void wide_refine(const uint32_t* hist, WidePivot& pivot, uint32_t* totals) {
    __syncthreads();
    constexpr uint32_t group = Bins / 256;
    const uint32_t end = Bins - threadIdx.x * group;
    uint32_t count = 0;
#pragma unroll
    for (uint32_t i = 1; i <= group; ++i) count += hist[end - i];
    const uint32_t before = wide_scan(count, totals);
    const uint32_t rank = pivot.need;
    __syncthreads();
    if (before < rank && rank <= before + count) {
        uint32_t left = rank - before;
        for (uint32_t b = end - 1; ; --b) {
            if (left <= hist[b]) {
                pivot.key |= b << Shift;
                pivot.need = left;
                pivot.count = hist[b];
                break;
            }
            left -= hist[b];
        }
    }
    __syncthreads();
}

// Even an odd score pitch has only two scalar fringes per row.
template <class Visit>
__device__ __forceinline__ void wide_scores(const float* scores, uint32_t n, Visit visit) {
    uint32_t begin, end;
    compute_aligned_f4_bounds(scores, 0u, n, begin, end);
    const uint32_t t = threadIdx.x;
    if (t < begin) visit(t, f32_to_order_key(scores[t]));
    for (uint32_t i = begin + 4u * t; i < end; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(scores + i);
        visit(i, f32_to_order_key(v.x));
        visit(i + 1, f32_to_order_key(v.y));
        visit(i + 2, f32_to_order_key(v.z));
        visit(i + 3, f32_to_order_key(v.w));
    }
    if (end + t < n) visit(end + t, f32_to_order_key(scores[end + t]));
}

template <bool CompactBlocks>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_radix12_wide_prefill_kernel(const float* __restrict__ scores_batch, uint32_t pitch,
                                         int32_t* __restrict__ output, int32_t base, int32_t budget) {
    const uint32_t row = blockIdx.x, t = threadIdx.x;
    const uint32_t len = static_cast<uint32_t>(base) + row + 1u;
    const uint32_t tail = len & 3u, n = len >> 2;
    if (budget < static_cast<int32_t>(tail) || static_cast<int32_t>(len) <= budget) return;
    const uint32_t k = (static_cast<uint32_t>(budget) - tail) >> 2;
    int32_t* out = output + static_cast<size_t>(row) * (CompactBlocks ? budget >> 2 : budget);
    if constexpr (!CompactBlocks) {
        if (t < tail) out[4 * k + t] = static_cast<int32_t>(4 * n + t);
    }
    if (!k) return;

    static_assert(kRadixParMinBlocks == 1024u * 32u);
    __shared__ uint32_t hist[4096], totals[8], used;
    __shared__ WidePivot pivot;
    const float* scores = scores_batch + static_cast<size_t>(row) * pitch;
    for (uint32_t i = t; i < 4096; i += 256) hist[i] = 0;
    if (!t) {
        pivot = {0u, k, 0u};
        used = 0;
    }
    __syncthreads();
    wide_scores(scores, n, [&](uint32_t, uint32_t key) { atomicAdd(hist + (key >> 20), 1u); });
    wide_refine<20, 4096>(hist, pivot, totals);

    // Recycle the coarse histogram: fine histogram (later equality bitmap),
    // winners bitmap, and up to 1024 unordered key/index pairs.
    uint32_t* gt = hist + 1024;
    uint32_t* keys = hist + 2048;
    uint32_t* ids = hist + 3072;
    for (uint32_t i = t; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    const uint32_t coarse = pivot.key;
    const uint32_t candidates = pivot.count;
    const bool cached = candidates <= 1024;
    const bool take_bin = candidates == pivot.need;
    wide_scores(scores, n, [&](uint32_t i, uint32_t key) {
        const uint32_t bin = key & 0xfff00000u;
        if (bin > coarse || (take_bin && bin == coarse)) {
            atomicOr(gt + (i >> 5), 1u << (i & 31));
        } else if (bin == coarse) {
            if (cached) {
                const uint32_t slot = atomicAdd(&used, 1u);
                keys[slot] = key;
                ids[slot] = i;
            } else {
                atomicAdd(hist + ((key >> 10) & 1023u), 1u);
            }
        }
    });
    __syncthreads();
    if (!take_bin) {
        auto visit_candidates = [&](auto visit) {
            if (cached) {
                for (uint32_t j = t; j < candidates; j += 256) visit(ids[j], keys[j]);
            } else {
                wide_scores(scores, n, [&](uint32_t i, uint32_t key) {
                    if ((key & 0xfff00000u) == coarse) visit(i, key);
                });
            }
        };
        if (cached) {
            for (uint32_t j = t; j < candidates; j += 256)
                atomicAdd(hist + ((keys[j] >> 10) & 1023u), 1u);
        }
        wide_refine<10, 1024>(hist, pivot, totals);
        for (uint32_t i = t; i < 1024; i += 256) hist[i] = 0;
        __syncthreads();
        visit_candidates([&](uint32_t, uint32_t key) {
            if ((key & ~1023u) == pivot.key) atomicAdd(hist + (key & 1023u), 1u);
        });
        wide_refine<0, 1024>(hist, pivot, totals);
        for (uint32_t i = t; i < 1024; i += 256) hist[i] = 0;
        __syncthreads();
        visit_candidates([&](uint32_t i, uint32_t key) {
            if (key >= pivot.key) atomicOr((key == pivot.key ? hist : gt) + (i >> 5), 1u << (i & 31));
        });
        __syncthreads();
    }

    // One contiguous 128-block segment per thread. Scan strict and equal
    // populations together; only the earliest pivot.need equal bits survive.
    uint32_t counts = 0;
#pragma unroll
    for (uint32_t j = 4 * t; j < 4 * t + 4; ++j)
        counts += __popc(gt[j]) + (static_cast<uint32_t>(__popc(hist[j])) << 16);
    const uint32_t before = wide_scan(counts, totals);
    const uint32_t earlier = min(before >> 16, pivot.need);
    uint32_t quota = pivot.need - earlier;
    uint32_t dst = (before & 65535u) + earlier;
    for (uint32_t j = 4 * t; j < 4 * t + 4 && j * 32 < n; ++j) {
        uint32_t bits = gt[j], eq = hist[j];
        while (eq && quota) {
            bits |= eq & -eq;
            eq &= eq - 1;
            --quota;
        }
        while (bits) {
            const int32_t cell = static_cast<int32_t>((32 * j + __ffs(bits) - 1) * 4);
            if constexpr (CompactBlocks) out[dst] = cell;
            else {
#pragma unroll
                for (int a = 0; a < 4; ++a) out[4 * dst + a] = cell + a;
            }
            ++dst;
            bits &= bits - 1;
        }
    }
}

__global__ void qsa_radix_par_init_kernel(QsaRadixParRowState* __restrict__ states) {
    QsaRadixParRowState* st = states + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    pdl_wait();
    auto* h4 = reinterpret_cast<uint4*>(st->hist);
    h4[tid] = make_uint4(0u, 0u, 0u, 0u);
    h4[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0u) {
        st->prefix = 0u;
        st->rem_need = 0u;
        st->exact_done = 0u;
        st->done_cnt = 0u;
    }
    pdl_trigger();
}

template <int Pass>
__global__ void __launch_bounds__(256, 2)
qsa_radix_par_hist_kernel(const float* __restrict__ block_scores_batch,
                          uint32_t scores_stride,
                          QsaRadixParRowState* __restrict__ states,
                          int32_t orig_base_pos,
                          uint32_t step_off,
                          int32_t budget,
                          uint32_t branch_split,
                          TreeSpecDesc tree) {
    constexpr uint32_t kShift = (Pass == 0) ? 21u : ((Pass == 1) ? 10u : 0u);
    constexpr uint32_t kBins = (Pass == 2) ? 1024u : 2048u;
    constexpr uint32_t kMask = (Pass == 0) ? 0u : ((Pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    constexpr uint32_t kBinMask = kBins - 1u;

    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split, tree);
    // pdl_wait BEFORE the early return (steer/Opus review round 2): a PDL-launched kernel that exits without
    // synchronizing lets a downstream pdl_wait observe this kernel's completion while the predecessor (the
    // prior radix pass) is still writing row state. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (!g.active || g.need_blocks == 0u) return;

    QsaRadixParRowState* st = states + step;

    uint32_t prefix = 0u;
    uint32_t rem_need = g.need_blocks;
    if constexpr (Pass > 0) {
        if (st->exact_done != 0u) {
            pdl_trigger();
            return;
        }
        prefix = st->prefix;
        rem_need = st->rem_need;
    }

    __shared__ uint32_t s_hist[kBins];
    __shared__ uint32_t s_meta[11];
    __shared__ uint32_t s_is_last;

    for (uint32_t i = tid; i < kBins; i += 256u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    if (start_p < end_p) {
        uint32_t a_start = 0u, a_end = 0u;
        compute_aligned_f4_bounds(block_scores, start_p, end_p, a_start, a_end);

        if (start_p + tid < a_start) {
            const uint32_t k = f32_to_order_key(block_scores[start_p + tid]);
            if (Pass == 0 || ((k & kMask) == prefix)) {
                atomicAdd(&s_hist[(k >> kShift) & kBinMask], 1u);
            }
        }
        if (a_end + tid < end_p) {
            const uint32_t k = f32_to_order_key(block_scores[a_end + tid]);
            if (Pass == 0 || ((k & kMask) == prefix)) {
                atomicAdd(&s_hist[(k >> kShift) & kBinMask], 1u);
            }
        }

        const uint32_t n_vec = (a_end - a_start) >> 2;
        const uint32_t n_iters = (n_vec + 255u) >> 8;
        const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);
        for (uint32_t ci = 0u; ci < n_iters; ++ci) {
            const uint32_t vi = ci * 256u + tid;
            const bool valid = (vi < n_vec);
            const float4 v4 = valid ? ptr4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t k = valid ? f32_to_order_key(vals[j]) : 0u;
                const bool active = valid && (Pass == 0 || ((k & kMask) == prefix));
                hist_add_bin_warp(s_hist, active, (k >> kShift) & kBinMask, lane);
            }
        }
    }
    __syncthreads();

    for (uint32_t i = tid; i < kBins; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&st->hist[i], c);
    }
    __syncthreads();
    __threadfence();

    if (tid == 0u) {
        const uint32_t done = atomicAdd(&st->done_cnt, 1u) + 1u;
        s_is_last = (done == P) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        pdl_trigger();
        return;
    }

    // Last CTA: reverse suffix scan across kBins (reading + zeroing st->hist via atomicExch for L2 coherence!).
    if (tid == 0u) {
        s_meta[8] = 0u;
        s_meta[9] = 0u;
        s_meta[10] = 0u;
    }
    __syncthreads();

    uint32_t running = 0u;
    constexpr uint32_t kChunks = kBins >> 8;
    for (uint32_t c = 0u; c < kChunks; ++c) {
        const uint32_t b_rev = (kBins - 1u) - (c * 256u + tid);
        const uint32_t cnt = atomicExch(&st->hist[b_rev], 0u);
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= static_cast<uint32_t>(off)) scan += up;
        }
        if (lane == 31u) s_meta[wid] = scan;
        __syncthreads();
        uint32_t warp_off = 0u;
        uint32_t chunk_tot = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_meta[w];
            chunk_tot += s_meta[w];
        }
        const uint32_t incl = running + warp_off + scan;
        const uint32_t excl = incl - cnt;
        if (excl < rem_need && incl >= rem_need) {
            s_meta[8] = b_rev;
            s_meta[9] = rem_need - excl;
            s_meta[10] = (incl == rem_need) ? 1u : 0u;
        }
        running += chunk_tot;
        __syncthreads();
    }

    if (tid == 0u) {
        st->prefix = prefix | (s_meta[8] << kShift);
        st->rem_need = s_meta[9];
        st->exact_done = s_meta[10];
        atomicExch(&st->done_cnt, 0u);
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256, 2)
qsa_radix_par_count_kernel(const float* __restrict__ block_scores_batch,
                           uint32_t scores_stride,
                           QsaRadixParRowState* __restrict__ states,
                           int32_t orig_base_pos,
                           uint32_t step_off,
                           int32_t budget,
                           uint32_t branch_split,
                           TreeSpecDesc tree) {
    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split, tree);
    // pdl_wait BEFORE the early return (steer/Opus review round 2): a PDL-launched kernel that exits without
    // synchronizing lets a downstream pdl_wait observe this kernel's completion while the predecessor (the
    // histogram pass) is still writing row state. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (!g.active || g.need_blocks == 0u) return;

    QsaRadixParRowState* st = states + step;

    const uint32_t thresh = st->prefix;
    const uint32_t eq_quota = st->rem_need;
    const uint32_t exact_done = st->exact_done;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    uint32_t loc_gt = 0u;
    uint32_t loc_eq = 0u;
    if (start_p < end_p) {
        uint32_t a_start = 0u, a_end = 0u;
        compute_aligned_f4_bounds(block_scores, start_p, end_p, a_start, a_end);

        auto tally = [&](float v) {
            const uint32_t k = f32_to_order_key(v);
            if (exact_done != 0u) {
                if (k >= thresh) ++loc_gt;
            } else {
                if (k > thresh) ++loc_gt;
                else if (k == thresh) ++loc_eq;
            }
        };
        if (start_p + tid < a_start) tally(block_scores[start_p + tid]);
        if (a_end + tid < end_p) tally(block_scores[a_end + tid]);

        const uint32_t n_vec = (a_end - a_start) >> 2;
        const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);
        for (uint32_t vi = tid; vi < n_vec; vi += 256u) {
            const float4 v4 = ptr4[vi];
            tally(v4.x);
            tally(v4.y);
            tally(v4.z);
            tally(v4.w);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_gt += __shfl_xor_sync(0xffffffffu, loc_gt, off);
        loc_eq += __shfl_xor_sync(0xffffffffu, loc_eq, off);
    }
    __shared__ uint32_t s_gt[8];
    __shared__ uint32_t s_eq[8];
    __shared__ uint32_t s_is_last;
    if (lane == 0u) {
        s_gt[wid] = loc_gt;
        s_eq[wid] = loc_eq;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t b_gt = 0u, b_eq = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            b_gt += s_gt[w];
            b_eq += s_eq[w];
        }
        st->part_gt[p] = b_gt;
        st->part_eq[p] = b_eq;
        __threadfence();
        const uint32_t done = atomicAdd(&st->done_cnt, 1u) + 1u;
        s_is_last = (done == P) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last != 0u && tid < 32u) {
        const uint32_t gt_c = (tid < P) ? __ldcg(&st->part_gt[tid]) : 0u;
        const uint32_t eq_c = (tid < P) ? __ldcg(&st->part_eq[tid]) : 0u;
        uint32_t eq_scan = eq_c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, eq_scan, off);
            if (tid >= static_cast<uint32_t>(off)) eq_scan += up;
        }
        const uint32_t eq_off = eq_scan - eq_c;
        uint32_t eq_take = 0u;
        if (exact_done == 0u && tid < P && eq_off < eq_quota) {
            const uint32_t rem = eq_quota - eq_off;
            eq_take = (eq_c < rem) ? eq_c : rem;
        }
        const uint32_t tot_c = gt_c + eq_take;
        uint32_t out_scan = tot_c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, out_scan, off);
            if (tid >= static_cast<uint32_t>(off)) out_scan += up;
        }
        const uint32_t out_off = out_scan - tot_c;
        if (tid < P) {
            st->part_out_off[tid] = out_off;
            st->part_eq_take[tid] = eq_take;
        }
        if (tid == 0u) {
            atomicExch(&st->done_cnt, 0u);
        }
    }
    pdl_trigger();
}

template <bool CompactBlocks>
__global__ void __launch_bounds__(256, 2)
qsa_radix_par_compact_kernel(const float* __restrict__ block_scores_batch,
                             uint32_t scores_stride,
                             const QsaRadixParRowState* __restrict__ states,
                             int32_t* __restrict__ out_batch,
                             int32_t orig_base_pos,
                             uint32_t step_off,
                             int32_t budget,
                             uint32_t branch_split,
                             TreeSpecDesc tree) {
    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t gstep = step_off + step;
    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, gstep, budget, branch_split, tree);
    // pdl_wait BEFORE the early return (steer/Opus review round 2): a PDL-launched kernel that exits without
    // synchronizing lets a downstream pdl_wait observe this kernel's completion while the predecessor (the
    // count pass) is still writing row state. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (!g.active) return;

    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    if constexpr (!CompactBlocks) {
        if (p == 0u) {
            if (tid < g.comm_tail_len) {
                out_cells[(g.need_blocks << 2) + tid] = static_cast<int32_t>((g.n_blocks << 2) + tid);
            }
            if (g.is_b && tid < g.b_tail_len) {
                const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
                out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] = is_tree
                    ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                    : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
            }
        }
    }
    if (g.need_blocks == 0u) {
        pdl_trigger();
        return;
    }

    const QsaRadixParRowState* st = states + step;
    const uint32_t gt_cnt = st->part_gt[p];
    const uint32_t eq_cnt = st->part_eq[p];
    const uint32_t eq_take = st->part_eq_take[p];
    const uint32_t total_take = gt_cnt + eq_take;
    if (total_take == 0u) {
        pdl_trigger();
        return;
    }

    const uint32_t thresh = st->prefix;
    const uint32_t exact_done = st->exact_done;
    const uint32_t mode = (exact_done != 0u || eq_take == eq_cnt) ? 0u : ((eq_take == 0u) ? 1u : 2u);

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    __shared__ uint32_t s_meta[24];  // [0..7] & [8..15]: ping-pong take counts; [16..23]: eq scan
    uint32_t out_blocks = st->part_out_off[p];
    uint32_t written = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t chunk_idx = 0u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (uint32_t base = start_p; base < end_p && written < total_take; base += 256u, ++chunk_idx) {
        const uint32_t b = base + tid;
        const bool valid = (b < end_p);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        bool take = false;
        if (mode == 0u) {
            take = valid && (k >= thresh);
        } else if (mode == 1u) {
            take = valid && (k > thresh);
        } else {
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, &s_meta[16], chunk_eq);
            take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_take));
            eq_so_far += chunk_eq;
        }

        uint32_t* s_w = &s_meta[(chunk_idx & 1u) << 3];
        const uint32_t take_mask = __ballot_sync(0xffffffffu, take);
        if (lane == 0u) s_w[wid] = __popc(take_mask);
        __syncthreads();
        uint32_t warp_off = 0u;
        uint32_t chunk_take = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_w[w];
            chunk_take += s_w[w];
        }
        if (take) {
            const uint32_t intra = __popc(take_mask & lane_mask);
            const uint32_t idx = out_blocks + warp_off + intra;
            const int32_t c0 = static_cast<int32_t>(b << 2);
            if constexpr (CompactBlocks) {
                out_cells[idx] = c0;
            } else {
                const uint32_t dst = idx << 2;
                out_cells[dst + 0u] = c0;
                out_cells[dst + 1u] = c0 + 1;
                out_cells[dst + 2u] = c0 + 2;
                out_cells[dst + 3u] = c0 + 3;
            }
        }
        out_blocks += chunk_take;
        written += chunk_take;
    }
    pdl_trigger();
}

// =================================================================================================
// NVIDIA GVR (Guess-Verify-Refine, arXiv:2604.22312) 100% Bit-Exact Top-K Indexer (0 MiB extra VRAM)
// Replaces 6-launch qsa_radix_par_* (60 launches/r) AND 5-pass single-CTA radix for ctx > 10K with
// 2 PDL launches (Guess + Multi-CTA Collect & SMEM Exact Refine), 1 full pass over block_scores,
// 0/N block-ID diffs vs radix (including exact smallest-index tie-breaking and ascending order!).
// =================================================================================================
static constexpr uint32_t kGvrCandCap = 2048u;
static constexpr uint32_t kGvrMinBlocks = 2560u;

struct alignas(256) QsaGvrRowState {
    uint32_t cand_idx[kGvrCandCap];  // 8,192 B (collected candidate block indices where key >= t0_key)
    uint32_t t0_key;
    uint32_t gt_cnt;
    uint32_t cand_cnt;
    uint32_t done_cnt;
    uint32_t _pad[188];
};
static_assert(sizeof(QsaGvrRowState) == sizeof(QsaRadixParRowState),
              "QsaGvrRowState must fit inside QsaRadixParRowState (0 extra VRAM!)");

__device__ uint32_t g_qsa_gvr_warm_t[16] = {0u};

template <uint32_t MaxChunks>
__device__ __forceinline__ void gvr_radix_select_reg_256(const uint32_t (&reg_k)[MaxChunks],
                                                         const bool (&reg_v)[MaxChunks],
                                                         uint32_t n_chunks,
                                                         uint32_t target_k,
                                                         uint32_t tid,
                                                         uint32_t wid,
                                                         uint32_t lane,
                                                         uint32_t* s_hist,
                                                         uint32_t* s_meta,
                                                         uint32_t& out_thresh,
                                                         uint32_t& out_eq_quota,
                                                         bool& out_exact_done) {
    uint32_t prefix = 0u;
    uint32_t rem_need = target_k;
    bool exact_done = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t k = reg_k[ci];
            const bool active = reg_v[ci] && ((k & mask) == prefix);
            hist_add_bin_warp(s_hist, active, (k >> shift) & 0xFFu, lane);
        }
        __syncthreads();
        const uint32_t b_rev = 255u - tid;
        const uint32_t cnt = s_hist[b_rev];
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= static_cast<uint32_t>(off)) scan += up;
        }
        if (lane == 31u) s_meta[wid] = scan;
        if (tid == 0u) {
            s_meta[8] = 0u;
            s_meta[9] = 0u;
            s_meta[10] = 0u;
        }
        __syncthreads();
        uint32_t warp_off = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_meta[w];
        }
        const uint32_t incl = warp_off + scan;
        const uint32_t excl = incl - cnt;
        if (excl < rem_need && incl >= rem_need) {
            s_meta[8] = b_rev;
            s_meta[9] = rem_need - excl;
            s_meta[10] = (incl == rem_need) ? 1u : 0u;
        }
        __syncthreads();
        prefix |= (s_meta[8] << shift);
        rem_need = s_meta[9];
        if (s_meta[10] != 0u) {
            exact_done = true;
            break;
        }
    }
    out_thresh = prefix;
    out_eq_quota = rem_need;
    out_exact_done = exact_done;
}

// Launch 1: Warm-start verify + coalesced float4-chunk sample lower-bound threshold guess (~1.5 us).
__global__ void __launch_bounds__(256, 2)
qsa_gvr_guess_kernel(const float* __restrict__ block_scores_batch,
                     uint32_t scores_stride,
                     QsaGvrRowState* __restrict__ states,
                     int32_t orig_base_pos,
                     uint32_t step_off,
                     int32_t budget,
                     uint32_t branch_split,
                     TreeSpecDesc tree,
                     uint32_t warm_slot) {
    const uint32_t step = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split, tree);
    QsaGvrRowState* st = states + step;
    pdl_wait();

    if (!g.active || g.need_blocks == 0u || g.n_blocks == 0u) {
        if (tid == 0u) {
            st->t0_key = 0u;
            st->gt_cnt = 0u;
            st->cand_cnt = 0u;
            st->done_cnt = 0u;
        }
        pdl_trigger();
        return;
    }

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    const bool full_sample = (g.n_blocks <= 4096u);
    const bool use_1k = (!full_sample && g.n_blocks <= 65536u);
    const uint32_t n_samp = full_sample ? g.n_blocks : (use_1k ? 1024u : 4096u);
    const uint32_t n_chunks = (n_samp + 255u) >> 8;

    uint32_t sk[16];
    bool sv[16];
    const uint32_t t_warm = g_qsa_gvr_warm_t[warm_slot & 15u];
    uint32_t loc_warm_ge = 0u;
    if (full_sample) {
        for (uint32_t ci = 0u; ci < 16u; ++ci) {
            const uint32_t s = ci * 256u + tid;
            if (s < n_samp) {
                const uint32_t k = f32_to_order_key(block_scores[s]);
                sk[ci] = k;
                sv[ci] = true;
            } else {
                sk[ci] = 0u;
                sv[ci] = false;
            }
        }
    } else {
        // Sample n_samp/4 stratified 4-float blocks with coprime intra-bucket jitter (zero power-of-2 aliasing!).
        const uint32_t n_grp4 = n_samp >> 2;  // 256 (1K) or 1024 (4K)
        const uint32_t n_blk4 = g.n_blocks >> 2;
        const uint32_t grp_iters = n_grp4 >> 8;  // 1 or 4
        const uint32_t grp_shift = use_1k ? 8u : 10u;
        for (uint32_t gi = 0u; gi < grp_iters; ++gi) {
            const uint32_t s4 = gi * 256u + tid;
            const uint32_t bucket_lo = static_cast<uint32_t>((static_cast<uint64_t>(s4) * n_blk4) >> grp_shift);
            const uint32_t bucket_hi = static_cast<uint32_t>((static_cast<uint64_t>(s4 + 1u) * n_blk4) >> grp_shift);
            const uint32_t span = (bucket_hi > bucket_lo) ? (bucket_hi - bucket_lo) : 1u;
            const uint32_t jitter = ((s4 * 2654435761u) >> 16) % span;
            const uint32_t b_base = (bucket_lo + jitter) << 2;
            const float* p = block_scores + b_base;
            const float v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
            const uint32_t k0 = f32_to_order_key(v0);
            const uint32_t k1 = f32_to_order_key(v1);
            const uint32_t k2 = f32_to_order_key(v2);
            const uint32_t k3 = f32_to_order_key(v3);
            sk[gi * 4u + 0u] = k0; sv[gi * 4u + 0u] = true;
            sk[gi * 4u + 1u] = k1; sv[gi * 4u + 1u] = true;
            sk[gi * 4u + 2u] = k2; sv[gi * 4u + 2u] = true;
            sk[gi * 4u + 3u] = k3; sv[gi * 4u + 3u] = true;
            if (t_warm != 0u) {
                loc_warm_ge += static_cast<uint32_t>(k0 >= t_warm) + static_cast<uint32_t>(k1 >= t_warm) +
                               static_cast<uint32_t>(k2 >= t_warm) + static_cast<uint32_t>(k3 >= t_warm);
            }
        }
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[16];

    // Check if warm-start T_warm lands cleanly inside the safe single-pass acceptance window!
    uint32_t chosen_t0 = 0u;
    bool warm_hit = false;
    const float samp_f = static_cast<float>(n_samp);
    if (!full_sample && t_warm != 0u) {
        uint32_t wg = loc_warm_ge;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) wg += __shfl_xor_sync(0xffffffffu, wg, off);
        if (lane == 0u) s_meta[wid] = wg;
        __syncthreads();
        uint32_t tot_warm = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot_warm += s_meta[w];
        const float mu = (static_cast<float>(g.need_blocks) * samp_f) / static_cast<float>(g.n_blocks);
        const float sigma = sqrtf(fmaxf(mu, 1.0f));
        const uint32_t lo_c = static_cast<uint32_t>(ceilf(mu + 3.0f * sigma + 3.0f));
        const uint32_t hi_c = static_cast<uint32_t>(floorf((1650.0f * samp_f) / static_cast<float>(g.n_blocks)));
        if (hi_c >= lo_c && tot_warm >= lo_c && tot_warm <= hi_c) {
            chosen_t0 = t_warm;
            warm_hit = true;
        }
    }

    if (!warm_hit) {
        uint32_t r_target = g.need_blocks;
        if (!full_sample) {
            const float mu = (static_cast<float>(g.need_blocks) * samp_f) / static_cast<float>(g.n_blocks);
            const float sigma = sqrtf(fmaxf(mu, 1.0f));
            const uint32_t lo_c = static_cast<uint32_t>(ceilf(mu + 3.0f * sigma + 3.0f));
            const uint32_t hi_c = static_cast<uint32_t>(floorf((1650.0f * samp_f) / static_cast<float>(g.n_blocks)));
            uint32_t ideal = static_cast<uint32_t>(ceilf(mu + 3.5f * sigma + 5.0f));
            if (hi_c > 0u && ideal > hi_c) {
                ideal = (lo_c <= hi_c) ? ((lo_c + hi_c) >> 1) : hi_c;
            }
            const uint32_t min_r = static_cast<uint32_t>(ceilf(mu)) + 2u;
            if (ideal < min_r) ideal = min_r;
            if (ideal >= n_samp) ideal = n_samp - 1u;
            if (ideal == 0u) ideal = 1u;
            r_target = ideal;
        }
        uint32_t dummy_eq = 0u;
        bool dummy_done = false;
        gvr_radix_select_reg_256<16>(sk, sv, n_chunks, r_target, tid, wid, lane,
                                     s_hist, s_meta, chosen_t0, dummy_eq, dummy_done);
    }

    if (tid == 0u) {
        st->t0_key = chosen_t0;
        st->gt_cnt = 0u;
        st->cand_cnt = 0u;
        st->done_cnt = 0u;
    }
    pdl_trigger();
}

// Launch 2: Multi-CTA single-pass float4 SMEM-buffered collector (1 global atomic/CTA!) + Last-CTA SMEM exact refine!
template <bool CompactBlocks>
__global__ void __launch_bounds__(256, 2)
qsa_gvr_collect_refine_kernel(const float* __restrict__ block_scores_batch,
                              uint32_t scores_stride,
                              QsaGvrRowState* __restrict__ states,
                              int32_t* __restrict__ out_batch,
                              int32_t orig_base_pos,
                              uint32_t step_off,
                              int32_t budget,
                              uint32_t branch_split,
                              TreeSpecDesc tree,
                              uint32_t warm_slot) {
    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const uint32_t gstep = step_off + step;
    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, gstep, budget, branch_split, tree);
    // pdl_wait BEFORE the early return (steer/Opus review round 2): a PDL-launched kernel that exits without
    // synchronizing lets a downstream pdl_wait observe this kernel's completion while the predecessor (the
    // GVR guess pass) is still writing row state. Waiting first keeps the chain ordered on every path.
    pdl_wait();
    if (!g.active) return;

    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    auto write_tails = [&]() {
        if constexpr (!CompactBlocks) {
            if (tid < g.comm_tail_len) {
                out_cells[(g.need_blocks << 2) + tid] = static_cast<int32_t>((g.n_blocks << 2) + tid);
            }
            if (g.is_b && tid < g.b_tail_len) {
                const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
                out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] = is_tree
                    ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                    : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
            }
        }
    };

    if (g.need_blocks == 0u) {
        if (p == 0u) write_tails();
        pdl_trigger();
        return;
    }

    QsaGvrRowState* st = states + step;
    const uint32_t t0 = st->t0_key;
    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;

    const uint32_t part_size = (g.n_blocks + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < g.n_blocks) ? min(g.n_blocks, start_p + part_size) : start_p;

    __shared__ uint32_t s_sel[1024];  // 4,096 B (Phase 1: CTA-local cand buf; Phase 2: sorted selected IDs!)
    __shared__ uint32_t s_hist[256];  // 1,024 B
    __shared__ uint32_t s_meta[16];   //    64 B
    __shared__ uint32_t s_loc_cnt;
    __shared__ uint32_t s_g_base;
    __shared__ uint32_t s_is_last;

    if (tid == 0u) s_loc_cnt = 0u;
    __syncthreads();

    // CTA-local SMEM collector: ZERO global atomics inside the scan loop (flushed once at end of CTA)!
    auto push_smem = [&](bool ge, uint32_t b_idx) {
        const uint32_t m = __ballot_sync(0xffffffffu, ge);
        if (m != 0u) {
            const uint32_t cnt = __popc(m);
            uint32_t base_off = 0u;
            if (lane == 0u) {
                base_off = atomicAdd(&s_loc_cnt, cnt);
            }
            base_off = __shfl_sync(0xffffffffu, base_off, 0);
            if (ge) {
                const uint32_t pos = base_off + __popc(m & lane_mask);
                if (pos < 1024u) {
                    s_sel[pos] = b_idx;
                }
            }
        }
    };

    uint32_t loc_gt = 0u;
    if (start_p < end_p) {
        uint32_t a_start = 0u, a_end = 0u;
        compute_aligned_f4_bounds(block_scores, start_p, end_p, a_start, a_end);

        {
            const uint32_t b_lo = start_p + tid;
            const bool v_lo = (b_lo < a_start);
            const uint32_t k_lo = v_lo ? f32_to_order_key(block_scores[b_lo]) : 0u;
            if (v_lo && k_lo > t0) ++loc_gt;
            push_smem(v_lo && (k_lo >= t0), b_lo);
        }
        {
            const uint32_t b_hi = a_end + tid;
            const bool v_hi = (b_hi < end_p);
            const uint32_t k_hi = v_hi ? f32_to_order_key(block_scores[b_hi]) : 0u;
            if (v_hi && k_hi > t0) ++loc_gt;
            push_smem(v_hi && (k_hi >= t0), b_hi);
        }

        const uint32_t n_vec = (a_end - a_start) >> 2;
        const uint32_t n_iters = (n_vec + 255u) >> 8;
        const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);
        for (uint32_t ci = 0u; ci < n_iters; ++ci) {
            const uint32_t vi = ci * 256u + tid;
            const bool valid = (vi < n_vec);
            const float4 v4 = valid ? ptr4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t b0 = a_start + (vi << 2);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t k = valid ? f32_to_order_key(vals[j]) : 0u;
                if (valid && (k > t0)) ++loc_gt;
                push_smem(valid && (k >= t0), b0 + j);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_gt += __shfl_xor_sync(0xffffffffu, loc_gt, off);
    if (lane == 0u) s_meta[wid] = loc_gt;
    __syncthreads();

    const uint32_t cta_ge = s_loc_cnt;
    if (tid == 0u) {
        uint32_t b_gt = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) b_gt += s_meta[w];
        if (b_gt != 0u) atomicAdd(&st->gt_cnt, b_gt);
        // If a single CTA overflowed its 1024-entry SMEM buffer, mark cand_cnt > kGvrCandCap so Case 2/3 handles it!
        const uint32_t add_ge = (cta_ge <= 1024u) ? cta_ge : (kGvrCandCap + 1u);
        s_g_base = (add_ge != 0u) ? atomicAdd(&st->cand_cnt, add_ge) : 0u;
    }
    __syncthreads();

    if (cta_ge > 0u && cta_ge <= 1024u) {
        const uint32_t g_base = s_g_base;
        if (g_base < kGvrCandCap) {
            const uint32_t copy_n = min(cta_ge, kGvrCandCap - g_base);
            for (uint32_t i = tid; i < copy_n; i += 256u) {
                st->cand_idx[g_base + i] = s_sel[i];
            }
        }
    }
    __syncthreads();
    __threadfence();

    if (tid == 0u) {
        const uint32_t done = atomicAdd(&st->done_cnt, 1u) + 1u;
        s_is_last = (done == P) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        pdl_trigger();
        return;
    }

    // Last CTA: read L2-coherent counts and execute exact Case 1 / Case 2 / Case 3!
    const uint32_t total_ge = __ldcg(&st->cand_cnt);
    const uint32_t total_gt = __ldcg(&st->gt_cnt);

    // Case 1 (Fast Path, 99.9%+): all Top-K candidates + ties reside in st->cand_idx[0 .. total_ge-1]!
    if (total_ge >= g.need_blocks && total_ge <= kGvrCandCap) {
        const uint32_t n_chunks = (total_ge + 255u) >> 8;
        uint32_t c_idx[8];
        uint32_t c_key[8];
        bool c_valid[8];
        for (uint32_t ci = 0u; ci < 8u; ++ci) {
            const uint32_t pos = ci * 256u + tid;
            if (pos < total_ge) {
                const uint32_t b = __ldcg(&st->cand_idx[pos]);
                c_idx[ci] = b;
                c_key[ci] = f32_to_order_key(block_scores[b]);
                c_valid[ci] = true;
            } else {
                c_idx[ci] = 0u;
                c_key[ci] = 0u;
                c_valid[ci] = false;
            }
        }

        uint32_t thresh = 0u;
        uint32_t eq_quota = 0u;
        bool exact_done = false;
        gvr_radix_select_reg_256<8>(c_key, c_valid, n_chunks, g.need_blocks, tid, wid, lane,
                                    s_hist, s_meta, thresh, eq_quota, exact_done);

        // Update warm-start cache on step 0 (keep t0 if already in sweet spot, else store thresh).
        if (step == 0u && tid == 0u) {
            if (total_ge >= g.need_blocks + 64u && total_ge <= 1650u) {
                g_qsa_gvr_warm_t[warm_slot & 15u] = t0;
            } else {
                g_qsa_gvr_warm_t[warm_slot & 15u] = thresh;
            }
        }

        // Exact smallest-index tie-breaking when multiple candidates tie at thresh!
        uint32_t b_cut = 0xFFFFFFFFu;
        if (!exact_done) {
            uint32_t eq_inv_idx[8];
            bool eq_v[8];
            for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
                const bool is_eq = c_valid[ci] && (c_key[ci] == thresh);
                eq_v[ci] = is_eq;
                eq_inv_idx[ci] = is_eq ? (~c_idx[ci]) : 0u;
            }
            uint32_t inv_cut = 0u;
            uint32_t dummy_eq = 0u;
            bool dummy_done = false;
            gvr_radix_select_reg_256<8>(eq_inv_idx, eq_v, n_chunks, eq_quota, tid, wid, lane,
                                        s_hist, s_meta, inv_cut, dummy_eq, dummy_done);
            b_cut = ~inv_cut;
        }

        const uint32_t P2 = (g.need_blocks <= 512u) ? 512u : 1024u;
        for (uint32_t i = tid; i < P2; i += 256u) s_sel[i] = 0xFFFFFFFFu;
        __syncthreads();

        uint32_t sel_off = 0u;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const bool take = c_valid[ci] &&
                ((c_key[ci] > thresh) || (c_key[ci] == thresh && (exact_done || c_idx[ci] <= b_cut)));
            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take && (sel_off + take_rank) < P2) {
                s_sel[sel_off + take_rank] = c_idx[ci];
            }
            sel_off += chunk_take;
        }
        __syncthreads();

        // Bitonic sort s_sel[0 .. P2 - 1] ascending in SMEM (~1 us for P2 = 512!).
        for (uint32_t k = 2u; k <= P2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid; i < (P2 >> 1); i += 256u) {
                    const uint32_t lo = ((i & ~(j - 1u)) << 1) | (i & (j - 1u));
                    const uint32_t hi = lo | j;
                    const bool dir_asc = ((lo & k) == 0u);
                    const uint32_t a = s_sel[lo];
                    const uint32_t b = s_sel[hi];
                    if ((a > b) == dir_asc) {
                        s_sel[lo] = b;
                        s_sel[hi] = a;
                    }
                }
                __syncthreads();
            }
        }

        for (uint32_t i = tid; i < g.need_blocks; i += 256u) {
            const int32_t c0 = static_cast<int32_t>(s_sel[i] << 2);
            if constexpr (CompactBlocks) {
                out_cells[i] = c0;
            } else {
                const uint32_t dst = i << 2;
                *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
            }
        }
        write_tails();
        pdl_trigger();
        return;
    }

    // Case 2 (Exact Massive-Tie Fast Path): total_gt < K <= total_ge -> t0 IS exact T*!
    if (total_gt < g.need_blocks && total_ge >= g.need_blocks) {
        const uint32_t eq_quota = g.need_blocks - total_gt;
        uint32_t out_blocks = 0u;
        uint32_t eq_so_far = 0u;
        for (uint32_t base = 0u; base < g.n_blocks && out_blocks < g.need_blocks; base += 256u) {
            const uint32_t b = base + tid;
            const bool valid = (b < g.n_blocks);
            const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
            const bool is_gt = valid && (k > t0);
            const bool is_eq = valid && (k == t0);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
            const bool take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
            eq_so_far += chunk_eq;
            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take) {
                const int32_t c0 = static_cast<int32_t>(b << 2);
                if constexpr (CompactBlocks) {
                    out_cells[out_blocks + take_rank] = c0;
                } else {
                    const uint32_t dst = (out_blocks + take_rank) << 2;
                    *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
                }
            }
            out_blocks += chunk_take;
        }
        write_tails();
        pdl_trigger();
        return;
    }

    // Case 3 (Ultra-rare exact fallback on adversarial distributions): in-place exact radix select!
    const uint32_t seq_for_radix = (g.n_blocks << 2) + g.comm_tail_len;
    radix_select_and_compact_256<CompactBlocks>(block_scores, g.n_blocks, g.need_blocks, seq_for_radix,
                                                out_cells, tid, wid, lane, s_hist, s_meta);
    if constexpr (!CompactBlocks) {
        if (g.is_b && tid < g.b_tail_len) {
            const bool is_tree = (tree.has_branch() && gstep < tree.n_nodes);
            out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] = is_tree
                ? (orig_base_pos + static_cast<int32_t>(tree.anc(gstep, tid + 1u)))
                : (orig_base_pos + static_cast<int32_t>(branch_split + tid));
        }
    }
    pdl_trigger();
}

// Phase 13B: 1-CTA-per-row 11+11+10-bit vectorized float4 radix top-k for large-batch prefill (> 128K).
// Cuts memory passes from 4-5 down to 3 (22-bit early-exit + single-barrier ping-pong compaction).
template <bool CompactBlocks>
__global__ void __launch_bounds__(256, 2)
qsa_indexer_radix11_compact_kernel(const float* __restrict__ block_scores_batch,
                                   uint32_t scores_stride,
                                   int32_t* __restrict__ out_batch,
                                   int32_t orig_base_pos,
                                   uint32_t step_off,
                                   int32_t budget,
                                   uint32_t branch_split) {
    const uint32_t step = blockIdx.x;
    const RadixRowGeom g = compute_radix_row_geom(orig_base_pos, step_off + step, budget, branch_split);
    if (!g.active) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t out_stride = CompactBlocks ? (static_cast<uint32_t>(budget) >> 2)
                                              : static_cast<uint32_t>(budget);
    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_batch + static_cast<size_t>(step) * out_stride;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_meta[24];

    uint32_t a_start = 0u, a_end = 0u;
    compute_aligned_f4_bounds(block_scores, 0u, g.n_blocks, a_start, a_end);
    const uint32_t n_vec = (a_end - a_start) >> 2;
    const uint32_t n_iters = (n_vec + 255u) >> 8;
    const float4* ptr4 = reinterpret_cast<const float4*>(block_scores + a_start);

    uint32_t prefix = 0u;
    uint32_t rem_need = g.need_blocks;
    bool exact_done = false;

    for (int pass = 0; pass < 3 && rem_need > 0u; ++pass) {
        const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
        const uint32_t nbins = (pass == 2) ? 1024u : 2048u;
        const uint32_t mask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
        const uint32_t bin_mask = nbins - 1u;

        for (uint32_t i = tid; i < nbins; i += 256u) s_hist[i] = 0u;
        __syncthreads();

        if (tid < a_start) {
            const uint32_t k = f32_to_order_key(block_scores[tid]);
            if (pass == 0 || ((k & mask) == prefix)) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
        if (a_end + tid < g.n_blocks) {
            const uint32_t k = f32_to_order_key(block_scores[a_end + tid]);
            if (pass == 0 || ((k & mask) == prefix)) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
        for (uint32_t ci = 0u; ci < n_iters; ++ci) {
            const uint32_t vi = ci * 256u + tid;
            const bool valid = (vi < n_vec);
            const float4 v4 = valid ? ptr4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t k = valid ? f32_to_order_key(vals[j]) : 0u;
                const bool active = valid && (pass == 0 || ((k & mask) == prefix));
                hist_add_bin_warp(s_hist, active, (k >> shift) & bin_mask, lane);
            }
        }
        __syncthreads();

        if (tid == 0u) { s_meta[8] = 0u; s_meta[9] = 0u; s_meta[10] = 0u; }
        __syncthreads();

        uint32_t running = 0u;
        const uint32_t n_chunks = nbins >> 8;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t b_rev = (nbins - 1u) - (c * 256u + tid);
            const uint32_t cnt = s_hist[b_rev];
            uint32_t scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= static_cast<uint32_t>(off)) scan += up;
            }
            if (lane == 31u) s_meta[wid] = scan;
            __syncthreads();
            uint32_t warp_off = 0u;
            uint32_t chunk_tot = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) warp_off += s_meta[w];
                chunk_tot += s_meta[w];
            }
            const uint32_t incl = running + warp_off + scan;
            const uint32_t excl = incl - cnt;
            if (excl < rem_need && incl >= rem_need) {
                s_meta[8] = b_rev;
                s_meta[9] = rem_need - excl;
                s_meta[10] = (incl == rem_need) ? 1u : 0u;
            }
            running += chunk_tot;
            __syncthreads();
        }
        prefix |= (s_meta[8] << shift);
        rem_need = s_meta[9];
        if (s_meta[10] != 0u) {
            exact_done = true;
            break;
        }
    }

    const uint32_t thresh = prefix;
    const uint32_t eq_quota = rem_need;
    uint32_t out_blocks = 0u;
    uint32_t eq_so_far = 0u;
    uint32_t chunk_idx = 0u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (uint32_t base = 0u; base < g.n_blocks && out_blocks < g.need_blocks; base += 256u, ++chunk_idx) {
        const uint32_t b = base + tid;
        const bool valid = (b < g.n_blocks);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        bool take = false;
        if (exact_done) {
            take = valid && (k >= thresh);
        } else {
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, &s_meta[16], chunk_eq);
            take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
            eq_so_far += chunk_eq;
        }

        uint32_t* s_w = &s_meta[(chunk_idx & 1u) << 3];
        const uint32_t take_mask = __ballot_sync(0xffffffffu, take);
        if (lane == 0u) s_w[wid] = __popc(take_mask);
        __syncthreads();
        uint32_t warp_off = 0u;
        uint32_t chunk_take = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < wid) warp_off += s_w[w];
            chunk_take += s_w[w];
        }
        if (take) {
            const uint32_t intra = __popc(take_mask & lane_mask);
            const uint32_t idx = out_blocks + warp_off + intra;
            const int32_t c0 = static_cast<int32_t>(b << 2);
            if constexpr (CompactBlocks) {
                out_cells[idx] = c0;
            } else {
                const uint32_t dst = idx << 2;
                out_cells[dst + 0u] = c0;
                out_cells[dst + 1u] = c0 + 1;
                out_cells[dst + 2u] = c0 + 2;
                out_cells[dst + 3u] = c0 + 3;
            }
        }
        out_blocks += chunk_take;
    }

    if constexpr (!CompactBlocks) {
        if (tid < g.comm_tail_len) {
            out_cells[(g.need_blocks << 2) + tid] = static_cast<int32_t>((g.n_blocks << 2) + tid);
        }
        if (g.is_b && tid < g.b_tail_len) {
            out_cells[(g.need_blocks << 2) + g.comm_tail_len + tid] =
                orig_base_pos + static_cast<int32_t>(branch_split + tid);
        }
    }
}

// Batched QSA MQA Indexer for large prefill tiles (batch > 8): Grid = batch blocks, Block = 256 threads.
// Uses the same 4-pass 8-bit radix threshold + 256-thread parallel ascending compaction!
__global__ void qsa_indexer_select_window_kernel(const float* __restrict__ idx_qk_batch,
                                                 uint32_t idx_qk_stride,
                                                 const float* __restrict__ q_ln,
                                                 const float* __restrict__ pooled_k,
                                                 float* __restrict__ block_scores_batch,
                                                 uint32_t scores_stride,
                                                 int32_t* __restrict__ out_cells_batch,
                                                 int32_t base_pos,
                                                 int32_t budget,
                                                 uint32_t idx_heads,
                                                 uint32_t idx_dim,
                                                 uint32_t n_rot,
                                                 float eps,
                                                 float theta_scale,
                                                 QsaKvView kv,
                                                 int32_t rope_delta,
                                                 const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t step = blockIdx.x;
    const int32_t cur_pos = base_pos + static_cast<int32_t>(step);
    const uint32_t seq_len = static_cast<uint32_t>(cur_pos + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;

    const float* q_raw = idx_qk_batch + static_cast<size_t>(step) * idx_qk_stride;
    float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget);

    // 1. RMSNorm + RoPE all `idx_heads` (4) heads into shared memory s_q[4][128] (2 KB)
    __shared__ float s_q[4][128];
    __shared__ float s_norm[2][128];
    __shared__ float s_red[8];
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;    // 0 or 1 (2 heads in parallel!)
    const uint32_t d = tid & 127u;         // 0..127
    for (uint32_t h0 = 0; h0 < idx_heads; h0 += 2u) {
        const uint32_t h = h0 + half_blk;
        float x = (h < idx_heads && d < idx_dim) ? q_raw[static_cast<size_t>(h) * idx_dim + d] : 0.0f;
        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (h < idx_heads && d < idx_dim) {
            const uint32_t wbase = half_blk * 4u;
            const float tot = s_red[wbase] + s_red[wbase + 1u] + s_red[wbase + 2u] + s_red[wbase + 3u];
            const float inv_rms = rsqrtf(tot / static_cast<float>(idx_dim) + eps);
            s_norm[half_blk][d] = x * inv_rms * q_ln[d];
        }
        __syncthreads();
        if (h < idx_heads && d < idx_dim) {
            float y = s_norm[half_blk][d];
            if (d < n_rot) {
                const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                           ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                           : (cur_pos + rope_delta);
                float s_ang, c_ang;
                qsa_rope_sincos(p_axis, pair, theta_scale, s_ang, c_ang);
                const float a = s_norm[half_blk][pair];
                const float z = s_norm[half_blk][pair + half_rot];
                y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
            }
            s_q[h][d] = y;
        }
        __syncthreads();
    }

    // 2. Score all `n_blocks` pooled keys across 8 warps (reads pooled_k ONCE per block for all 4 Q heads!)
    for (uint32_t b = wid; b < n_blocks; b += 8u) {
        const float* pk = (kv.pages != nullptr)
            ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
               static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
            : (pooled_k + static_cast<size_t>(b) * idx_dim);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t k = lane; k < idx_dim; k += 32u) {
            const float kv = pk[k];
            a0 = fmaf(kv, s_q[0][k], a0);
            if (idx_heads > 1u) a1 = fmaf(kv, s_q[1][k], a1);
            if (idx_heads > 2u) a2 = fmaf(kv, s_q[2][k], a2);
            if (idx_heads > 3u) a3 = fmaf(kv, s_q[3][k], a3);
        }
        a0 = warp_sum(a0);
        if (idx_heads > 1u) a1 = warp_sum(a1);
        if (idx_heads > 2u) a2 = warp_sum(a2);
        if (idx_heads > 3u) a3 = warp_sum(a3);
        if (lane == 0) {
            block_scores[b] = fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f) + fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
        }
    }
    __syncthreads();

    // 3. 4-pass 8-bit radix selection + 256-thread parallel ascending compaction!
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[11];
    radix_select_and_compact_256<false>(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
}

}  // namespace

bool qsa_indexer_append_k(const float* idx_k_raw_dev, const float* idx_k_ln_dev,
                          float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                          int32_t pos, uint32_t idx_dim, uint32_t n_rot,
                          float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                          int32_t rope_delta) {
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_indexer_append_k_kernel<<<1u, idx_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_dev, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
        pos, idx_dim, n_rot, eps, theta_scale, kv, rope_delta);
    return check_launch("qsa_indexer_append_k", err);
}

bool qsa_indexer_select(const float* idx_q_raw_dev, const float* idx_q_ln_dev,
                        const float* idx_pooled_k_dev, float* block_scores_dev,
                        int32_t* out_cells_dev, int32_t pos, int32_t budget,
                        uint32_t idx_heads, uint32_t idx_dim, uint32_t n_rot,
                        float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                        void* par_radix_scratch_dev) {
    // Stage 6B / Upgrade #5: Route single-token sparse decode through fast FP8-TC or tiled + radix-compact path!
    if (idx_heads <= 4u && idx_dim == 128u && pos + 1 > budget) {
        const uint32_t n_blocks = static_cast<uint32_t>(pos + 1) >> 2;
        return qsa_indexer_select_window(idx_q_raw_dev, idx_heads * idx_dim, idx_q_ln_dev, idx_pooled_k_dev,
                                         block_scores_dev, n_blocks + 16u, out_cells_dev, pos, 1u, budget,
                                         idx_heads, idx_dim, n_rot, eps, rope_theta, stream, err, kv, 0u,
                                         rope_delta, mrope_pos_3d_all_dev, false, false, par_radix_scratch_dev);
    }
    EXTENSA_ASSERT(!kv.idx_fp8);
    const uint32_t seq_len = static_cast<uint32_t>(pos + 1);
    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = static_cast<uint32_t>(budget - static_cast<int32_t>(tail_len)) >> 2;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);

    float* q_rot_dev = block_scores_dev + ((n_blocks + 63u) & ~63u);
    qsa_indexer_prep_q_kernel<<<idx_heads, idx_dim, 0, cs>>>(
        idx_q_raw_dev, idx_q_ln_dev, q_rot_dev, pos, idx_dim, n_rot, eps, theta_scale,
        rope_delta, mrope_pos_3d_all_dev);
    if (!check_launch("qsa_indexer_prep_q", err)) return false;

    qsa_indexer_score_kernel<<<n_blocks, 128u, 0, cs>>>(
        q_rot_dev, idx_q_ln_dev, idx_pooled_k_dev, block_scores_dev,
        pos, n_blocks, idx_dim, n_rot, eps, theta_scale, kv);
    if (!check_launch("qsa_indexer_score", err)) return false;

    qsa_indexer_topk_cells_kernel<<<1u, 256u, 0, cs>>>(
        block_scores_dev, n_blocks, need_blocks, seq_len, out_cells_dev);
    return check_launch("qsa_indexer_topk_cells", err);
}

static uint32_t choose_gvr_p(uint32_t b, uint32_t max_blocks) {
    uint32_t p = 13u;
    if (b <= 2u) p = 26u;
    else if (b == 3u) p = 18u;
    else p = 13u;
    const uint32_t max_useful = std::max<uint32_t>(1u, max_blocks >> 9);
    return std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(p, kRadixParMaxP), max_useful));
}

static uint32_t choose_radix_par_p(uint32_t b, uint32_t max_blocks) {
    uint32_t p = 13u;
    if (b <= 2u) p = 26u;
    else if (b == 3u) p = 18u;
    else p = 13u;
    const uint32_t max_useful = std::max<uint32_t>(1u, max_blocks >> 10);
    return std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(p, kRadixParMaxP), max_useful));
}

// Fallback device scratch (~70 KiB) allocated ONLY if caller passed par_radix_scratch_dev == nullptr
// AND max_blocks > 32768 (seq_len > 128K). Zero bytes allocated on <= 128K or when engine passes qsa_split_buf!
static QsaRadixParRowState* get_lazy_radix_par_scratch(uint32_t rows) {
    if (rows > 8u) return nullptr;
    static std::mutex mu;
    static uint64_t cached_epoch = 0;
    static std::unordered_map<int, QsaRadixParRowState*> cached;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const uint64_t epoch = extensa::cuda_context_epoch();
    std::lock_guard<std::mutex> lk(mu);
    if (cached_epoch != epoch) {
        // Primary CUDA context was reset; drop dead device pointers without calling cudaFree.
        cached.clear();
        cached_epoch = epoch;
    }
    if (const auto it = cached.find(dev); it != cached.end()) return it->second;
    QsaRadixParRowState* ptr = nullptr;
    if (cudaMalloc(&ptr, 8u * sizeof(QsaRadixParRowState)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    cached.emplace(dev, ptr);
    return ptr;
}

static bool launch_radix_par_window_chunk(const float* block_scores_batch_dev,
                                          uint32_t scores_stride,
                                          int32_t* out_batch_dev,
                                          int32_t orig_base_pos,
                                          uint32_t step_off,
                                          uint32_t b,
                                          int32_t budget,
                                          uint32_t branch_split,
                                          bool compact_blocks,
                                          void* par_radix_scratch_dev,
                                          cudaStream_t cs,
                                          std::string& err,
                                          TreeSpecDesc tree = {}) {
    EXTENSA_ASSERT(b >= 1u && b <= 8u);
    auto* states = static_cast<QsaRadixParRowState*>(par_radix_scratch_dev);
    if (states == nullptr) {
        states = get_lazy_radix_par_scratch(b);
    }
    if (states == nullptr) {
        if (compact_blocks) {
            return pdl_launch("qsa_indexer_radix_compact_blocks_fb", err, qsa_indexer_radix_compact_blocks_kernel,
                              dim3(b), dim3(256u), 0, cs,
                              block_scores_batch_dev, scores_stride, out_batch_dev,
                              orig_base_pos + static_cast<int32_t>(step_off), budget);
        }
        return pdl_launch("qsa_indexer_radix_compact_window_fb", err, qsa_indexer_radix_compact_window_kernel,
                          dim3(b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree, static_cast<const int32_t*>(nullptr));
    }

    const uint32_t max_blocks = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + b)) >> 2;
    const uint32_t P = choose_radix_par_p(b, max_blocks);

    if (!pdl_launch("qsa_radix_par_init", err, qsa_radix_par_init_kernel,
                    dim3(b), dim3(256u), 0, cs, states)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_hist0", err, qsa_radix_par_hist_kernel<0>,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_hist1", err, qsa_radix_par_hist_kernel<1>,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_hist2", err, qsa_radix_par_hist_kernel<2>,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (!pdl_launch("qsa_radix_par_count", err, qsa_radix_par_count_kernel,
                    dim3(P, b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off, budget, branch_split, tree)) {
        return false;
    }
    if (compact_blocks) {
        return pdl_launch("qsa_radix_par_compact_blk", err, qsa_radix_par_compact_kernel<true>,
                          dim3(P, b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, states, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree);
    }
    return pdl_launch("qsa_radix_par_compact", err, qsa_radix_par_compact_kernel<false>,
                      dim3(P, b), dim3(256u), 0, cs,
                      block_scores_batch_dev, scores_stride, states, out_batch_dev,
                      orig_base_pos, step_off, budget, branch_split, tree);
}

static bool launch_gvr_window_chunk(const float* block_scores_batch_dev,
                                    uint32_t scores_stride,
                                    int32_t* out_batch_dev,
                                    int32_t orig_base_pos,
                                    uint32_t step_off,
                                    uint32_t b,
                                    int32_t budget,
                                    uint32_t branch_split,
                                    bool compact_blocks,
                                    void* par_radix_scratch_dev,
                                    cudaStream_t cs,
                                    std::string& err,
                                    TreeSpecDesc tree = {},
                                    uint32_t warm_slot = 15u) {
    EXTENSA_ASSERT(b >= 1u && b <= 8u);
    auto* states = static_cast<QsaGvrRowState*>(par_radix_scratch_dev);
    if (states == nullptr) {
        states = reinterpret_cast<QsaGvrRowState*>(get_lazy_radix_par_scratch(b));
    }
    if (states == nullptr) {
        if (compact_blocks) {
            return pdl_launch("qsa_indexer_radix_compact_blocks_fb", err, qsa_indexer_radix_compact_blocks_kernel,
                              dim3(b), dim3(256u), 0, cs,
                              block_scores_batch_dev, scores_stride, out_batch_dev,
                              orig_base_pos + static_cast<int32_t>(step_off), budget);
        }
        return pdl_launch("qsa_indexer_radix_compact_window_fb", err, qsa_indexer_radix_compact_window_kernel,
                          dim3(b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree, static_cast<const int32_t*>(nullptr));
    }

    const uint32_t max_blocks = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + b)) >> 2;
    const uint32_t P = choose_gvr_p(b, max_blocks);

    if (!pdl_launch("qsa_gvr_guess", err, qsa_gvr_guess_kernel,
                    dim3(b), dim3(256u), 0, cs,
                    block_scores_batch_dev, scores_stride, states, orig_base_pos, step_off,
                    budget, branch_split, tree, warm_slot)) {
        return false;
    }
    if (compact_blocks) {
        return pdl_launch("qsa_gvr_collect_refine_blk", err, qsa_gvr_collect_refine_kernel<true>,
                          dim3(P, b), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, states, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, tree, warm_slot);
    }
    return pdl_launch("qsa_gvr_collect_refine", err, qsa_gvr_collect_refine_kernel<false>,
                      dim3(P, b), dim3(256u), 0, cs,
                      block_scores_batch_dev, scores_stride, states, out_batch_dev,
                      orig_base_pos, step_off, budget, branch_split, tree, warm_slot);
}

static bool launch_idx_score_fp8tc_window(bool use_pdl,
                                          const char* name,
                                          dim3 grid,
                                          cudaStream_t cs,
                                          std::string& err,
                                          bool qmma_sf,
                                          bool use_cp_async,
                                          const float* idx_qk_batch_dev,
                                          uint32_t idx_qk_stride,
                                          const float* idx_q_ln_dev,
                                          float* block_scores_batch_dev,
                                          uint32_t scores_stride,
                                          int32_t orig_base_pos,
                                          uint32_t step_off,
                                          uint32_t batch,
                                          int32_t budget,
                                          uint32_t idx_heads,
                                          uint32_t idx_dim,
                                          uint32_t n_rot,
                                          float eps,
                                          float theta_scale,
                                          QsaKvView kv,
                                          uint32_t branch_split,
                                          int32_t rope_delta,
                                          const int32_t* mrope_pos_3d_all_dev,
                                          TreeSpecDesc tree,
                                          const int32_t* base_pos_dev) {
    auto dispatch = [&](auto fn) -> bool {
        if (use_pdl) {
            return pdl_launch(name, err, fn, grid, dim3(256u), 0, cs,
                              idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                              block_scores_batch_dev, scores_stride, orig_base_pos, step_off, batch, budget,
                              idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                              rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev);
        }
        fn<<<grid, 256u, 0, cs>>>(
            idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
            block_scores_batch_dev, scores_stride, orig_base_pos, step_off, batch, budget,
            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
            rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev);
        return check_launch(name, err);
    };
    if (qmma_sf) {
        return use_cp_async ? dispatch(qsa_indexer_score_fp8tc_window_kernel<true, true>)
                            : dispatch(qsa_indexer_score_fp8tc_window_kernel<true, false>);
    }
    return use_cp_async ? dispatch(qsa_indexer_score_fp8tc_window_kernel<false, true>)
                        : dispatch(qsa_indexer_score_fp8tc_window_kernel<false, false>);
}

bool qsa_indexer_append_k_window(const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off,
                                 const float* idx_k_ln_dev, float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t idx_dim, uint32_t n_rot,
                                 float eps, double rope_theta, uint8_t* snap_base_dev,
                                 uint64_t snap_stride_bytes, uint64_t idx_tail_small_off_bytes,
                                 void* stream, std::string& err, QsaKvView kv,
                                 uint32_t branch_split, float* save_k_raw_dev,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev,
                                 TreeSpecDesc tree, uint64_t path_packed, const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    if (base_pos_dev == nullptr && batch >= 16u && snap_base_dev == nullptr && save_k_raw_dev == nullptr && branch_split == 0u &&
        !tree.has_branch() && path_packed == 0ull && base_pos >= 0 && idx_dim == 128u) {
        return launch_indexer_append_k_prefill(
            idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
            base_pos, batch, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev, cs, err);
    }
    return pdl_launch("qsa_indexer_append_k_window", err, qsa_indexer_append_k_window_kernel,
                      dim3(1u), dim3(idx_dim), 0, cs,
                      idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
                      base_pos, batch, idx_dim, n_rot, eps, theta_scale,
                      snap_base_dev, snap_stride_bytes, idx_tail_small_off_bytes, kv, branch_split, save_k_raw_dev,
                      rope_delta, mrope_pos_3d_all_dev, tree, path_packed, base_pos_dev);
}

bool qsa_indexer_score_fp8_prefill(const float* idx_qk_batch_dev,
                                   uint32_t idx_qk_stride,
                                   const float* idx_q_ln_dev,
                                   float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t base_pos,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t idx_heads,
                                   uint32_t idx_dim,
                                   uint32_t n_rot,
                                   float eps,
                                   double rope_theta,
                                   void* stream,
                                   std::string& err,
                                   QsaKvView kv,
                                   int32_t rope_delta,
                                   const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0u) return true;
    EXTENSA_ASSERT(kv.idx_fp8 && idx_heads >= 1u && idx_heads <= 4u && idx_dim == 128u && kv.pages != nullptr);
    if (base_pos + static_cast<int32_t>(batch) <= budget) return true;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    const bool qmma_sf = use_qsa_qmma_sf();
    if (batch >= 16u) {
        const uint32_t n_groups = (batch + 31u) >> 5;
        const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
        const uint32_t target_splits = (n_groups >= 32u) ? 4u : ((n_groups >= 16u) ? 8u : 16u);
        const uint32_t n_splits =
            std::max<uint32_t>(1u, std::min<uint32_t>(target_splits, (max_blocks + 63u) >> 6));
        return launch_indexer_score_fp8tc_prefill(
            qmma_sf, n_splits, n_groups,
            idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
            block_scores_batch_dev, scores_stride, base_pos, batch, budget,
            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, rope_delta, mrope_pos_3d_all_dev, cs, err);
    }
    const uint32_t n_groups = (batch + 7u) >> 3;
    const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
    const uint32_t target_splits = (n_groups >= 16u) ? 4u : 8u;
    const uint32_t n_splits =
        std::max<uint32_t>(1u, std::min<uint32_t>(target_splits, (max_blocks + 31u) >> 5));
    return launch_idx_score_fp8tc_window(false, "qsa_indexer_score_fp8tc_window_2d",
                                         dim3(n_splits, n_groups), cs, err, qmma_sf, true,
                                         idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                         block_scores_batch_dev, scores_stride, base_pos, 0u, batch, budget,
                                         idx_heads, idx_dim, n_rot, eps, theta_scale, kv, 0u,
                                         rope_delta, mrope_pos_3d_all_dev, TreeSpecDesc{}, nullptr);
}

bool qsa_indexer_radix_topk_window(const float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t* out_batch_dev,
                                   int32_t orig_base_pos,
                                   uint32_t step_off,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t branch_split,
                                   bool compact_blocks,
                                   bool force_parallel,
                                   void* par_radix_scratch_dev,
                                   void* stream,
                                   std::string& err) {
    if (batch == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (!force_parallel) {
        if (compact_blocks) {
            EXTENSA_ASSERT(branch_split == 0u);
            qsa_indexer_radix_compact_blocks_kernel<<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev,
                orig_base_pos + static_cast<int32_t>(step_off), budget);
            return check_launch("qsa_indexer_radix_compact_blocks", err);
        }
        return pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                          dim3(batch), dim3(256u), 0, cs,
                          block_scores_batch_dev, scores_stride, out_batch_dev,
                          orig_base_pos, step_off, budget, branch_split, TreeSpecDesc{}, static_cast<const int32_t*>(nullptr));
    }
    if (batch >= 16u) {
        if (compact_blocks) {
            qsa_indexer_radix11_compact_kernel<true><<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev,
                orig_base_pos, step_off, budget, branch_split);
            return check_launch("qsa_indexer_radix11_compact_blocks", err);
        }
        qsa_indexer_radix11_compact_kernel<false><<<batch, 256u, 0, cs>>>(
            block_scores_batch_dev, scores_stride, out_batch_dev,
            orig_base_pos, step_off, budget, branch_split);
        return check_launch("qsa_indexer_radix11_compact_window", err);
    }
    const uint32_t out_stride = compact_blocks ? (static_cast<uint32_t>(budget) >> 2)
                                               : static_cast<uint32_t>(budget);
    const bool allow_gvr = (budget > 0) && ((budget >> 2) <= 1024);
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const uint32_t chunk_max_blocks = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + off + b)) >> 2;
        if (allow_gvr && chunk_max_blocks > kGvrMinBlocks) {
            if (!launch_gvr_window_chunk(
                    block_scores_batch_dev + static_cast<size_t>(off) * scores_stride,
                    scores_stride,
                    out_batch_dev + static_cast<size_t>(off) * out_stride,
                    orig_base_pos, step_off + off, b, budget, branch_split,
                    compact_blocks, par_radix_scratch_dev, cs, err)) {
                return false;
            }
        } else {
            if (!launch_radix_par_window_chunk(
                    block_scores_batch_dev + static_cast<size_t>(off) * scores_stride,
                    scores_stride,
                    out_batch_dev + static_cast<size_t>(off) * out_stride,
                    orig_base_pos, step_off + off, b, budget, branch_split,
                    compact_blocks, par_radix_scratch_dev, cs, err)) {
                return false;
            }
        }
    }
    return true;
}

bool qsa_indexer_topk_prefill(const float* block_scores_batch_dev,
                              uint32_t scores_stride,
                              int32_t* out_batch_dev,
                              int32_t base_pos,
                              uint32_t batch,
                              int32_t budget,
                              bool compact_blocks,
                              void* stream,
                              std::string& err,
                              void* par_radix_scratch_dev) {
    if (batch == 0u || base_pos + static_cast<int32_t>(batch) <= budget) return true;
    const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
    if (max_blocks > kRadixParMinBlocks) {
        return qsa_indexer_radix_topk_window(block_scores_batch_dev, scores_stride, out_batch_dev,
                                             base_pos, 0u, batch, budget, 0u, compact_blocks,
                                             /*force_parallel=*/true, par_radix_scratch_dev, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (use_qsa_prefill_v2()) {
        if (max_blocks <= kRadix12MaxBlocks) {
            return launch_indexer_radix12_prefill(
                compact_blocks, block_scores_batch_dev, scores_stride, out_batch_dev,
                base_pos, batch, budget, cs, err);
        }
        if (compact_blocks) {
            qsa_indexer_radix12_wide_prefill_kernel<true><<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
        } else {
            qsa_indexer_radix12_wide_prefill_kernel<false><<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
        }
        return check_launch("qsa_indexer_radix12_wide_prefill", err);
    }
    if (compact_blocks) {
        qsa_indexer_radix_compact_blocks_kernel<<<batch, 256u, 0, cs>>>(
            block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, budget);
        return check_launch("qsa_indexer_radix_compact_blocks", err);
    }
    qsa_indexer_radix_compact_window_kernel<<<batch, 256u, 0, cs>>>(
        block_scores_batch_dev, scores_stride, out_batch_dev, base_pos, 0u, budget, 0u, TreeSpecDesc{});
    return check_launch("qsa_indexer_radix_compact_window_full", err);
}

bool qsa_indexer_select_window(const float* idx_qk_batch_dev,
                               uint32_t idx_qk_stride,
                               const float* idx_q_ln_dev,
                               const float* idx_pooled_k_dev,
                               float* block_scores_batch_dev,
                               uint32_t scores_stride,
                               int32_t* out_cells_batch_dev,
                               int32_t base_pos,
                               uint32_t batch,
                               int32_t budget,
                               uint32_t idx_heads,
                               uint32_t idx_dim,
                               uint32_t n_rot,
                               float eps,
                               double rope_theta,
                               void* stream,
                               std::string& err,
                               QsaKvView kv,
                               uint32_t branch_split,
                               int32_t rope_delta,
                               const int32_t* mrope_pos_3d_all_dev,
                               bool scores_full_batch,
                               bool compact_blocks,
                               void* par_radix_scratch_dev,
                               TreeSpecDesc tree,
                               const int32_t* base_pos_dev) {
    if (batch == 0) return true;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    if (kv.idx_fp8) {
        EXTENSA_ASSERT(idx_heads >= 1u && idx_heads <= 4u && idx_dim == 128u && kv.pages != nullptr);
        const bool qmma_sf = use_qsa_qmma_sf();
        const uint32_t idx_target_splits = ops::large_blackwell_decode() ? 168u : 52u;
        if (base_pos_dev != nullptr) {
            // Replay uses the device position for both scoring and per-node compaction.
            // When full-batch score rows are available (all-VRAM wide verify), score & compact all
            // tokens in ONE 2D pass (eliminates 3x redundant FP8 indexer K-cache scans at V=32!).
            if (scores_full_batch && batch > 8u) {
                const uint32_t n_groups = (batch + 7u) >> 3;
                const uint32_t n_splits = std::max<uint32_t>(1u, idx_target_splits / n_groups);
                if (!launch_idx_score_fp8tc_window(true, "qsa_indexer_score_fp8tc_window_2d_dev",
                                                   dim3(n_splits, n_groups), cs, err, qmma_sf, true,
                                                   idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                                   block_scores_batch_dev, scores_stride, base_pos, 0u, batch, budget,
                                                   idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                                   rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev)) {
                    return false;
                }
                return pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                                  dim3(batch), dim3(256u), 0, cs,
                                  block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                                  base_pos, 0u, budget, branch_split, tree, base_pos_dev);
            }
            for (uint32_t off = 0u; off < batch; off += 8u) {
                const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
                if (!launch_idx_score_fp8tc_window(true, "qsa_indexer_score_fp8tc_window",
                                                   dim3(idx_target_splits), cs, err, qmma_sf, true,
                                                   idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride,
                                                   idx_qk_stride, idx_q_ln_dev,
                                                   block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                                                   idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                                   rope_delta, mrope_pos_3d_all_dev, tree, base_pos_dev)) {
                    return false;
                }
                if (!pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                                dim3(b), dim3(256u), 0, cs,
                                block_scores_batch_dev, scores_stride,
                                out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                                base_pos, off, budget, branch_split, tree, base_pos_dev)) {
                    return false;
                }
            }
            return true;
        }
        if (scores_full_batch && batch > 8u && branch_split == 0u && !tree.has_branch()) {
            if (!qsa_indexer_score_fp8_prefill(idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                               block_scores_batch_dev, scores_stride, base_pos, batch, budget,
                                               idx_heads, idx_dim, n_rot, eps, rope_theta, stream, err, kv,
                                               rope_delta, mrope_pos_3d_all_dev)) {
                return false;
            }
            return qsa_indexer_topk_prefill(block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                                            base_pos, batch, budget, compact_blocks, stream, err,
                                            par_radix_scratch_dev);
        }
        if (scores_full_batch && batch > 8u) {
            const uint32_t n_groups = (batch + 7u) >> 3;
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
            const uint32_t target_splits = (n_groups >= 16u) ? 4u : 8u;
            const uint32_t n_splits =
                std::max<uint32_t>(1u, std::min<uint32_t>(target_splits, (max_blocks + 31u) >> 5));
            if (!launch_idx_score_fp8tc_window(false, "qsa_indexer_score_fp8tc_window_2d",
                                               dim3(n_splits, n_groups), cs, err, qmma_sf, true,
                                               idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                                               block_scores_batch_dev, scores_stride, base_pos, 0u, batch, budget,
                                               idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                               rope_delta, mrope_pos_3d_all_dev, tree, nullptr)) {
                return false;
            }
            if (max_blocks > kRadixParMinBlocks) {
                return qsa_indexer_radix_topk_window(block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                                                     base_pos, 0u, batch, budget, branch_split, false,
                                                     /*force_parallel=*/true, par_radix_scratch_dev, stream, err);
            }
            qsa_indexer_radix_compact_window_kernel<<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                base_pos, 0u, budget, branch_split, tree);
            return check_launch("qsa_indexer_radix_compact_window_full", err);
        }
        const bool allow_gvr = (budget > 0) && ((budget >> 2) <= 1024);
        const uint32_t warm_slot = kv.layer_idx & 15u;
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_splits =
                std::max<uint32_t>(1u, std::min<uint32_t>(idx_target_splits, (max_blocks + 31u) >> 5));
            if (!launch_idx_score_fp8tc_window(true, "qsa_indexer_score_fp8tc_window",
                                               dim3(n_splits), cs, err, qmma_sf, true,
                                               idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev,
                                               block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                                               idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                                               rope_delta, mrope_pos_3d_all_dev, tree, nullptr)) {
                return false;
            }
            if (allow_gvr && max_blocks > kGvrMinBlocks) {
                if (!launch_gvr_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree, warm_slot)) {
                    return false;
                }
            } else if (max_blocks > kRadixParMinBlocks) {
                if (!launch_radix_par_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree)) {
                    return false;
                }
            } else {
                if (!pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                                dim3(b), dim3(256u), 0, cs,
                                block_scores_batch_dev, scores_stride,
                                out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                                base_pos, off, budget, branch_split, tree, static_cast<const int32_t*>(nullptr))) {
                    return false;
                }
            }
        }
        return true;
    }
    if (batch <= 16u && idx_heads <= 4u && idx_dim == 128u) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_tiles = std::max<uint32_t>(1u, std::min<uint32_t>(128u, (max_blocks + 7u) >> 3));
            if (!pdl_launch("qsa_indexer_score_tiled_window", err, qsa_indexer_score_tiled_window_kernel,
                            dim3(n_tiles), dim3(256u), 0, cs,
                            idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev, idx_pooled_k_dev,
                            block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                            rope_delta, mrope_pos_3d_all_dev, tree)) return false;
            if ((budget > 0) && ((budget >> 2) <= 1024) && max_blocks > kGvrMinBlocks) {
                if (!launch_gvr_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree, kv.layer_idx & 15u)) {
                    return false;
                }
            } else if (max_blocks > kRadixParMinBlocks) {
                if (!launch_radix_par_window_chunk(
                        block_scores_batch_dev, scores_stride,
                        out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                        base_pos, off, b, budget, branch_split, /*compact_blocks=*/false,
                        par_radix_scratch_dev, cs, err, tree)) {
                    return false;
                }
            } else {
                if (!pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                                dim3(b), dim3(256u), 0, cs,
                                block_scores_batch_dev, scores_stride,
                                out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                                base_pos, off, budget, branch_split, tree, static_cast<const int32_t*>(nullptr))) return false;
            }
        }
        return true;
    }
    qsa_indexer_select_window_kernel<<<batch, 256u, 0, cs>>>(
        idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev, idx_pooled_k_dev,
        block_scores_batch_dev, scores_stride, out_cells_batch_dev,
        base_pos, budget, idx_heads, idx_dim, n_rot, eps, theta_scale, kv,
        rope_delta, mrope_pos_3d_all_dev);
    return check_launch("qsa_indexer_select_window", err);
}

bool qsa_indexer_cascade_select_ragged(const float* /*idx_qk_batch_dev*/,
                                       uint32_t /*idx_qk_stride*/,
                                       const float* /*idx_q_ln_dev*/,
                                       const RaggedQsaSlotDesc& /*slots*/,
                                       float* /*block_scores_batch_dev*/,
                                       uint32_t /*scores_stride*/,
                                       int32_t* /*out_cells_batch_dev*/,
                                       int32_t /*budget*/,
                                       uint32_t /*idx_heads*/,
                                       uint32_t /*idx_dim*/,
                                       uint32_t /*n_rot*/,
                                       float /*eps*/,
                                       double /*rope_theta*/,
                                       void* /*par_radix_scratch_dev*/,
                                       void* /*stream*/,
                                       std::string& err) {
    err = "qsa_indexer_cascade_select_ragged: not yet implemented";
    return false;
}

}  // namespace extensa::models::qwen4_moe::kernels
