#include "gemv_common.cuh"

#include <mutex>
#include <vector>

namespace extensa::ops {
using namespace detail;

namespace {

// -----------------------------------------------------------------------------
// 2-Bit Lloyd-Max __dp4a Screening + Exact FP8 Rescore for 248K lm_head
// -----------------------------------------------------------------------------
constexpr uint32_t kScreenBlocks = 128u;
constexpr uint32_t kScreenWarps = kScreenBlocks * 4u;  // 512 strided warps

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

// Stage 0: Per-64-element group quantization of x[b, 0..cols-1] -> int8 x_q8[b, cols],
// float x_gsc[b, cols/64], float x_gbias[b, cols/64] (= -3.0 * group_sum * group_scale).
// Immune to transformer activation outlier channels!
// Grid: (cols/64, batch), Block: 64 threads (1 block per 64-element group).
__global__ void screen_quant_x_kernel(const float* __restrict__ x,
                                      int8_t* __restrict__ x_q8,
                                      float* __restrict__ x_gsc,
                                      float* __restrict__ x_gbias,
                                      uint32_t cols) {
    const uint32_t grp = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63
    const uint32_t ngroups = cols >> 6;
    const size_t base = static_cast<size_t>(b) * cols + static_cast<size_t>(grp) * 64u;
    const float val = x[base + tid];

    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
    __shared__ float s_max[2];
    if ((tid & 31u) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    const float gmax = fmaxf(s_max[0], s_max[1]);
    const bool g_nz = (gmax > 1e-30f);
    const float sc = g_nz ? (gmax / 127.0f) : 1.0f;
    const float inv = g_nz ? (127.0f / gmax) : 0.0f;

    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[base + tid] = static_cast<int8_t>(q);

    int sp = warp_sum_i32(q);
    __shared__ int s_sum[2];
    if ((tid & 31u) == 0) s_sum[tid >> 5] = sp;
    __syncthreads();
    if (tid == 0) {
        const size_t goff = static_cast<size_t>(b) * ngroups + grp;
        x_gsc[goff] = 2.0f * sc;  // pre-multiplied by 2.0f!
        x_gbias[goff] = -3.0f * static_cast<float>(s_sum[0] + s_sum[1]) * sc;
    }
}

// Stage 1: Low-register (<48 regs -> high occupancy!), outlier-immune per-64-group 2-bit __dp4a screen!
// Processes one uint32 (16 weights) at a time so only 4 live weight regs; keeps top-K in shared memory!
template <int B, int TOPK_PER_WARP>
__global__ void __launch_bounds__(128, 4)
screen_2bit_stage1_kernel(const uint32_t* __restrict__ w_data,
                          const float* __restrict__ w_scales,
                          const int8_t* __restrict__ x_q8,
                          const float* __restrict__ x_gsc,
                          const float* __restrict__ x_gbias,
                          int32_t* __restrict__ out_cand_ids,
                          uint32_t rows,
                          uint32_t cols) {
    extern __shared__ int8_t s_xq_raw[];  // B * cols bytes (max 16 KiB)
    __shared__ float s_best0_v[4][B];
    __shared__ int32_t s_best0_r[4][B];
    __shared__ float s_best1_v[4][B];
    __shared__ int32_t s_best1_r[4][B];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_gid = blockIdx.x * 4u + warp;

    const uint32_t total_u4 = (static_cast<uint32_t>(B) * cols) >> 4;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_q8);
    uint4* dst_u4 = reinterpret_cast<uint4*>(s_xq_raw);
    for (uint32_t i = tid; i < total_u4; i += 128u) {
        dst_u4[i] = src_u4[i];
    }
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            s_best0_v[warp][b] = -1e30f;
            s_best0_r[warp][b] = 0;
            s_best1_v[warp][b] = -1e30f;
            s_best1_r[warp][b] = 0;
        }
    }
    __syncthreads();

    const uint32_t nwords = cols >> 4;    // cols / 16
    const uint32_t ngroups = cols >> 6;   // cols / 64 (32 for cols=2048!)
    const uint32_t x_stride_u4 = cols >> 4;

    // Fast path for cols == 2048 (ngroups == 32): each lane owns 1 exact 64-element group!
    float gsc_lane[B];
    float gbias_lane[B];
    if (lane < ngroups) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            gsc_lane[b] = x_gsc[static_cast<size_t>(b) * ngroups + lane];
            gbias_lane[b] = x_gbias[static_cast<size_t>(b) * ngroups + lane];
        }
    } else {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            gsc_lane[b] = 0.0f;
            gbias_lane[b] = 0.0f;
        }
    }

    for (uint32_t r = warp_gid; r < rows; r += kScreenWarps) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(r) * nwords);
        float acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0.0f;

        if (lane < ngroups) {
            const uint4 wb = row_u4[lane];
            const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
            const uint32_t xoff = lane * 4u;
            int dot[B];
#pragma unroll
            for (int b = 0; b < B; ++b) dot[b] = 0;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = words[j];
                const int w0 = static_cast<int>(u & 0x03030303u);
                const int w1 = static_cast<int>((u >> 2) & 0x03030303u);
                const int w2 = static_cast<int>((u >> 4) & 0x03030303u);
                const int w3 = static_cast<int>((u >> 6) & 0x03030303u);
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const uint4 xv = dst_u4[static_cast<size_t>(b) * x_stride_u4 + xoff + j];
                    int d = dot[b];
                    d = __dp4a(w0, static_cast<int>(xv.x), d);
                    d = __dp4a(w1, static_cast<int>(xv.y), d);
                    d = __dp4a(w2, static_cast<int>(xv.z), d);
                    d = __dp4a(w3, static_cast<int>(xv.w), d);
                    dot[b] = d;
                }
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                acc[b] = fmaf(static_cast<float>(dot[b]), gsc_lane[b], gbias_lane[b]);
            }
        }

        const float r_sc = w_scales[r];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float tot = warp_sum(acc[b]) * r_sc;
            if (lane == 0) {
                if (tot > s_best0_v[warp][b]) {
                    if constexpr (TOPK_PER_WARP >= 2) {
                        s_best1_v[warp][b] = s_best0_v[warp][b];
                        s_best1_r[warp][b] = s_best0_r[warp][b];
                    }
                    s_best0_v[warp][b] = tot;
                    s_best0_r[warp][b] = static_cast<int32_t>(r);
                } else if constexpr (TOPK_PER_WARP >= 2) {
                    if (tot > s_best1_v[warp][b]) {
                        s_best1_v[warp][b] = tot;
                        s_best1_r[warp][b] = static_cast<int32_t>(r);
                    }
                }
            }
        }
    }

    if (lane == 0) {
        constexpr uint32_t n_cand = kScreenWarps * TOPK_PER_WARP;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            out_cand_ids[static_cast<size_t>(b) * n_cand + warp_gid * TOPK_PER_WARP] = s_best0_r[warp][b];
            if constexpr (TOPK_PER_WARP >= 2) {
                out_cand_ids[static_cast<size_t>(b) * n_cand + warp_gid * TOPK_PER_WARP + 1u] = s_best1_r[warp][b];
            }
        }
    }
}

// Stage 2: Exact FP8 rescore of `n_cand` candidate rows for each token in `batch`.
// Grid: (n_cand / 4, batch), Block: (32, 4).
__global__ void screen_rescore_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                          const float* __restrict__ w_scales,
                                          const float* __restrict__ x,
                                          const int32_t* __restrict__ cand_ids,
                                          float* __restrict__ cand_logits,
                                          uint32_t n_cand,
                                          uint32_t cols) {
    const uint32_t cidx = blockIdx.x * 4u + threadIdx.y;
    const uint32_t b = blockIdx.y;
    if (cidx >= n_cand) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = static_cast<uint32_t>(cand_ids[static_cast<size_t>(b) * n_cand + cidx]);
    const uint32_t nvec = cols >> 4;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * cols);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        cand_logits[static_cast<size_t>(b) * n_cand + cidx] = acc * w_scales[row];
    }
}

// Stage 3a: Exact argmax over `n_cand` rescored logits (1 block/token, 256 threads).
__global__ void screen_argmax_final_kernel(const int32_t* __restrict__ cand_ids,
                                           const float* __restrict__ cand_logits,
                                           int32_t* __restrict__ out_ids,
                                           uint32_t n_cand) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int32_t* ids = cand_ids + static_cast<size_t>(b) * n_cand;
    const float* lg = cand_logits + static_cast<size_t>(b) * n_cand;

    float bv = -1e30f;
    int32_t bi = 0;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        const float v = lg[i];
        const int32_t id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31u) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        out_ids[b] = fi;
    }
}

// Stage 3b: Exact top-K (id, log_prob) over `n_cand` (<= 1024) rescored logits (1 block/token, 256 threads).
__global__ void screen_topk_lp_final_kernel(const int32_t* __restrict__ cand_ids,
                                            const float* __restrict__ cand_logits,
                                            int32_t* __restrict__ out_ids,
                                            float* __restrict__ out_lp,
                                            uint32_t n_cand,
                                            uint32_t top_k) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int32_t* ids = cand_ids + static_cast<size_t>(b) * n_cand;
    const float* lg = cand_logits + static_cast<size_t>(b) * n_cand;

    __shared__ float s_val[1024];
    __shared__ int32_t s_id[1024];
    float local_max = -1e30f;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        const float v = lg[i];
        s_val[i] = v;
        s_id[i] = ids[i];
        local_max = fmaxf(local_max, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 32));
    __shared__ float s_red[8];
    if ((tid & 31u) == 0) s_red[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? s_red[tid] : -1e30f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 32));
        if (tid == 0) s_red[0] = m;
    }
    __syncthreads();
    const float max_v = s_red[0];

    float sum_exp = 0.0f;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        sum_exp += expf(s_val[i] - max_v);
    }
    sum_exp = warp_sum(sum_exp);
    if ((tid & 31u) == 0) s_red[tid >> 5] = sum_exp;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = max_v + logf(fmaxf(tot, 1e-30f));
    }
    __syncthreads();
    const float lse = s_red[0];

    // Select exact top_k (<= 16) in shared memory
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    __shared__ uint32_t wp[8];
    for (uint32_t k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int32_t bi = 0;
        uint32_t bp = 0;
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const float v = s_val[i];
            if (v > bv || (v == bv && s_id[i] < bi)) {
                bv = v;
                bi = s_id[i];
                bp = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
            const uint32_t op = __shfl_xor_sync(0xffffffffu, bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if ((tid & 31u) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
            wp[tid >> 5] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0];
            int32_t fi = wi[0];
            uint32_t fp = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) {
                    fv = wv[w];
                    fi = wi[w];
                    fp = wp[w];
                }
            }
            out_ids[static_cast<size_t>(b) * top_k + k] = fi;
            out_lp[static_cast<size_t>(b) * top_k + k] = fv - lse;
            s_val[fp] = -1e30f;
        }
        __syncthreads();
    }
}

template <int TOPK_PER_WARP>
void launch_screen_stage1(uint32_t batch,
                          const Screen2BitMatrix& screen,
                          const int8_t* x_q8,
                          const float* x_gsc,
                          const float* x_gbias,
                          int32_t* cand_ids,
                          cudaStream_t cs) {
    const size_t smem = static_cast<size_t>(batch) * screen.cols;
    switch (batch) {
        case 1: screen_2bit_stage1_kernel<1, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 2: screen_2bit_stage1_kernel<2, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 3: screen_2bit_stage1_kernel<3, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 4: screen_2bit_stage1_kernel<4, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 5: screen_2bit_stage1_kernel<5, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 6: screen_2bit_stage1_kernel<6, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 7: screen_2bit_stage1_kernel<7, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 8: screen_2bit_stage1_kernel<8, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        default: break;
    }
}

// -----------------------------------------------------------------------------
// Q6_32 Sector-Aligned Q6Block1024 (800 B = exact 25 x 32-B GDDR7 sectors!) TC GEMV
// (Q6Block1024Pod is defined in gemv_common.cuh)
// -----------------------------------------------------------------------------

// Parallel 3-instruction half2 Q6 unpack: unpacks (even, odd) 6-bit weights simultaneously!
// (Reverted q6_h2_unpack_fma: extra nb0/nb1 registers regressed hc/gdn/qsa by +2.4-4.8% on sm_120a.)
__device__ __forceinline__ uint32_t q6_h2_unpack(uint32_t lo_s, uint32_t hi_s, __half2 sc) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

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

// Helper: execute 4 x m16n8k16 FP16 MMA instructions for 16 Q6 weights from (lo0, hi0, sc0) & (lo1, hi1, sc1)!
__device__ __forceinline__ void mma_q6_chunk16(float (&d)[4],
                                               uint2 lo0, uint32_t hi0, __half2 sc0,
                                               uint2 lo1, uint32_t hi1, __half2 sc1,
                                               uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x,       hi0 << 4, sc0),
        q6_h2_unpack(lo1.x,       hi1 << 4, sc1),
        q6_h2_unpack(lo0.x >> 4,  hi0 << 2, sc0),
        q6_h2_unpack(lo1.x >> 4,  hi1 << 2, sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x >> 8,  hi0,      sc0),
        q6_h2_unpack(lo1.x >> 8,  hi1,      sc1),
        q6_h2_unpack(lo0.x >> 12, hi0 >> 2, sc0),
        q6_h2_unpack(lo1.x >> 12, hi1 >> 2, sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y,       hi0 >> 4, sc0),
        q6_h2_unpack(lo1.y,       hi1 >> 4, sc1),
        q6_h2_unpack(lo0.y >> 4,  hi0 >> 6, sc0),
        q6_h2_unpack(lo1.y >> 4,  hi1 >> 6, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y >> 8,  hi0 >> 8,  sc0),
        q6_h2_unpack(lo1.y >> 8,  hi1 >> 8,  sc1),
        q6_h2_unpack(lo0.y >> 12, hi0 >> 10, sc0),
        q6_h2_unpack(lo1.y >> 12, hi1 >> 10, sc1),
        xv1.z, xv1.w);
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
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_small_kernel(const uint8_t* __restrict__ blocks,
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
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        // Each warp processes 2 of the 8 K=128 pairs (warp 0 -> p=0,4; warp 1 -> p=1,5; etc.)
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

            // Even K=64 sub-tile: direct L1 float4 -> clamped half2 -> TC MMA (ZERO shared memory, ZERO barrier!)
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
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t* row = cta_best + static_cast<size_t>(b) * num_ctas;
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
}

// Persistent 104-CTA 4-warp Split-K fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64):
// Exact 16-rows/CTA 4-warp Split-K DRAM burst pattern + ballot-filtered warp-0-only candidate collection (8 KB smem)!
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
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;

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
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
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
                    mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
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
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_topk_finalize_kernel(const uint64_t* __restrict__ cta_topk,
                                    uint32_t num_ctas,
                                    uint32_t top_k,
                                    int32_t* __restrict__ out_ids,
                                    float* __restrict__ out_vals) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t total = num_ctas * top_k;
    const uint64_t* in = cta_topk + static_cast<size_t>(b) * total;

    __shared__ uint64_t s_buf[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_thresh;

    s_buf[tid] = (tid < total) ? in[tid] : 0ull;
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
            const uint64_t k = in[base + tid];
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
}


// =============================================================================
// Fused 4-way Split-K Q6_32 hc.down + 2-tile 64-block FP8 hc.up (68 + 64 blocks!)
// =============================================================================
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

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Fused tail blocks 64..67 compute block_inject [4, 8192] BF16 dot xn [B, 8192]
    if (blockIdx.x >= 64u) {
        const uint32_t r = blockIdx.x - 64u;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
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
    const uint32_t row0 = (blockIdx.x & 15u) * 16u;
    const uint32_t sk = blockIdx.x >> 4;  // 0..3 (each slice = 2 Q6Block1024 blocks = 2048 cols!)
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0) * kNblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1) * kNblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t blk0 = sk * 2u;
#pragma unroll
    for (uint32_t bi = 0; bi < 2u; ++bi) {
        const uint32_t blk = blk0 + bi;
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

            // Even K=64 sub-tile: zero-smem direct L1 float4 -> clamped half2 -> TC MMA
            {
                const uint32_t k0 = blk * 1024u + p * 128u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                const uint32_t k0 = blk * 1024u + p * 128u + 64u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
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

// 2-tile 64-block hc.up + silu(x/4) + pre_gated_mix (4-way Split-K -> 4x less partial reduction + expf overhead!)
__global__ void __launch_bounds__(128)
hc_up_silu_mix_4sk_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                                 const float* __restrict__ up_scales,
                                 const float* __restrict__ partial,
                                 const float* __restrict__ xn,
                                 float* __restrict__ mixed,
                                 uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    // 1. Reduce 4 Split-K slices + silu(x/4) -> FP16 in shared memory ONCE for 2 tiles (32 hidden dims)!
    __shared__ uint16_t s_lo[8][264];
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            const float sum = partial[(static_cast<size_t>(0) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(1) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(2) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(3) * batch + b) * kLo + k];
            const float v = sum * 0.25f;
            s_lo[b][k] = f32_to_f16_clamped(v / (1.0f + expf(-v)));
        } else {
            s_lo[b][k] = 0u;
        }
    }
    __syncthreads();

    __shared__ float s_mix[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    // 2. Process 2 consecutive 16-row tiles (32 hidden dims per block -> 64 blocks = 2.46 waves on 26 SMs!)
    for (uint32_t tile = 0; tile < 2u; ++tile) {
        const uint32_t d_tile = (blockIdx.x * 2u + tile) * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo;
        const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k0 + c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
                xv1.z, xv1.w);
        }

        const float sc0 = up_scales[r0];
        const float sc1 = up_scales[r1];
        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            s_mix[warp][g][col0] = xn[xbase + d0] * sig(d[0] * sc0);
            s_mix[warp][g + 8u][col0] = xn[xbase + d1] * sig(d[2] * sc1);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            s_mix[warp][g][col1] = xn[xbase + d0] * sig(d[1] * sc0);
            s_mix[warp][g + 8u][col1] = xn[xbase + d1] * sig(d[3] * sc1);
        }
        __syncthreads();

        if (warp == 0) {
            if (col0 < batch) {
                mixed[static_cast<size_t>(col0) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
            }
            if (col1 < batch) {
                mixed[static_cast<size_t>(col1) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
            }
        }
        if (tile == 0) __syncthreads();
    }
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

// Full unscreened bit-plane Q6 lm_head argmax (for EXTENSA_SCREENED_LMHEAD=0 parity & A/B testing).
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

// Full unscreened bit-plane Q6 lm_head top-K (for EXTENSA_SCREENED_LMHEAD=0 parity & A/B testing).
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
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;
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
// Stage 1B: Pass 1 Screened Top-K (reads ONLY Plane 0: hi4 + gs = 68% of bytes!)
// Writes ub_f16[b, r] (rounded UP) and collects per-CTA top-K highest-centre rows as seeds.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_pass1_topk_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                            const float* __restrict__ r_scales,
                            const uint16_t* __restrict__ x_f16,
                            const float* __restrict__ x_gsum,
                            const float* __restrict__ x_gabs,
                            uint16_t* __restrict__ ub_f16,
                            uint64_t* __restrict__ cta_topk_c,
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
    const uint32_t ngrp = cols >> 5;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_xgsum[8][64];
    __shared__ float s_xgabs[8][64];
    __shared__ float s_red_c[4][16][8];
    __shared__ float s_red_m[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;

    const bool use_smem_g = (ngrp <= 64u);
    if (use_smem_g) {
        const uint32_t tot = batch * ngrp;
        for (uint32_t idx = tid; idx < tot; idx += 128u) {
            const uint32_t b = idx / ngrp;
            const uint32_t gr = idx - b * ngrp;
            s_xgsum[b][gr] = x_gsum[idx];
            s_xgabs[b][gr] = x_gabs[idx];
        }
    }
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;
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
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float asc0 = fabsf(sc0);
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const float asc1 = fabsf(sc1);
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g][col0] + s_red_c[1][g][col0] + s_red_c[2][g][col0] + s_red_c[3][g][col0]) * sc0;
                    const float mv = (s_red_m[0][g][col0] + s_red_m[1][g][col0] + s_red_m[2][g][col0] + s_red_m[3][g][col0]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    k00 = q6_lmhead_order_key(cv, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g][col1] + s_red_c[1][g][col1] + s_red_c[2][g][col1] + s_red_c[3][g][col1]) * sc0;
                    const float mv = (s_red_m[0][g][col1] + s_red_m[1][g][col1] + s_red_m[2][g][col1] + s_red_m[3][g][col1]) * asc0 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r0] = f32_to_f16_round_up_safe(cv + mv);
                    k01 = q6_lmhead_order_key(cv, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col0] + s_red_c[1][g + 8u][col0] + s_red_c[2][g + 8u][col0] + s_red_c[3][g + 8u][col0]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col0] + s_red_m[1][g + 8u][col0] + s_red_m[2][g + 8u][col0] + s_red_m[3][g + 8u][col0]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col0) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    k10 = q6_lmhead_order_key(cv, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float cv = (s_red_c[0][g + 8u][col1] + s_red_c[1][g + 8u][col1] + s_red_c[2][g + 8u][col1] + s_red_c[3][g + 8u][col1]) * sc1;
                    const float mv = (s_red_m[0][g + 8u][col1] + s_red_m[1][g + 8u][col1] + s_red_m[2][g + 8u][col1] + s_red_m[3][g + 8u][col1]) * asc1 + 1e-4f + 1e-5f * fabsf(cv);
                    ub_f16[static_cast<size_t>(col1) * rows + r1] = f32_to_f16_round_up_safe(cv + mv);
                    k11 = q6_lmhead_order_key(cv, r1);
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
            cta_topk_c[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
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

// Evaluate exact Q6 dot product of the top-K seed rows for each batch element (Grid: (ceil(top_k/16), batch)).
__global__ void __launch_bounds__(128)
q6_screen_eval_seeds_topk_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                                 const Q6Lo2Block1024Pod* __restrict__ p1_base,
                                 const float* __restrict__ r_scales,
                                 const uint16_t* __restrict__ x_f16,
                                 const int32_t* __restrict__ seed_ids,
                                 float* __restrict__ seed_vals,
                                 uint32_t top_k,
                                 uint32_t rows,
                                 uint32_t cols) {
    const uint32_t b_idx = blockIdx.y;
    const uint32_t s_base = blockIdx.x * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t s0 = s_base + g;
    const uint32_t s1 = s_base + g + 8u;
    const bool s0_ok = (s0 < top_k);
    const bool s1_ok = (s1 < top_k);
    const int32_t id0 = s0_ok ? seed_ids[static_cast<size_t>(b_idx) * top_k + s0] : 0;
    const int32_t id1 = s1_ok ? seed_ids[static_cast<size_t>(b_idx) * top_k + s1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < rows) ? static_cast<uint32_t>(id1) : 0u;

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
                if (g == 0u) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b_idx) * cols + blk * 1024u + p * 128u + c * 16u);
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
                if (g == 0u) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b_idx) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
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

    __shared__ float s_red[4][16];
    if (c == 0u) {
        s_red[warp][g] = d[0];
        s_red[warp][g + 8u] = d[2];
    }
    __syncthreads();

    if (warp == 0u && c == 0u) {
        if (s0_ok) {
            seed_vals[static_cast<size_t>(b_idx) * top_k + s0] =
                (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g]) * r_scales[r0_s];
        }
        if (s1_ok) {
            seed_vals[static_cast<size_t>(b_idx) * top_k + s1] =
                (s_red[0][g + 8u] + s_red[1][g + 8u] + s_red[2][g + 8u] + s_red[3][g + 8u]) * r_scales[r1_s];
        }
    }
}

__global__ void __launch_bounds__(64)
q6_screen_topk_min_thr_kernel(const int32_t* __restrict__ seed_ids,
                              const float* __restrict__ seed_vals,
                              float* __restrict__ thr_f32,
                              uint32_t top_k,
                              uint32_t rows) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (rows < top_k) {
        if (tid == 0u) thr_f32[b] = -INFINITY;
        return;
    }
    float v = FLT_MAX;
    bool valid = true;
    if (tid < top_k) {
        const int32_t id = seed_ids[static_cast<size_t>(b) * top_k + tid];
        v = seed_vals[static_cast<size_t>(b) * top_k + tid];
        if (id < 0 || static_cast<uint32_t>(id) >= rows || !isfinite(v)) valid = false;
    }
    __shared__ float s_min[64];
    __shared__ uint32_t s_ok;
    if (tid == 0u) s_ok = 1u;
    s_min[tid] = v;
    __syncthreads();
    if (!valid) atomicAnd(&s_ok, 0u);
    __syncthreads();
    if (tid == 0u) {
        if (!s_ok) {
            thr_f32[b] = -INFINITY;
            return;
        }
        float mv = s_min[0];
        for (uint32_t i = 1u; i < top_k; ++i) mv = fminf(mv, s_min[i]);
        thr_f32[b] = (isfinite(mv) && mv > -65504.0f) ? nextafterf(mv, -FLT_MAX) : -INFINITY;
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

// -----------------------------------------------------------------------------
// Stage 4B: Exact Pass 2 Survivor Rescore for Top-K (identical FP16-TC FP32 order!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
q6_screen_rescore_topk_kernel(const Q6ScreenBlock1024Pod* __restrict__ p0_base,
                              const Q6Lo2Block1024Pod* __restrict__ p1_base,
                              const float* __restrict__ r_scales,
                              const uint16_t* __restrict__ x_f16,
                              const int32_t* __restrict__ surv_ids,
                              const uint32_t* __restrict__ n_surv_dev,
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
    const uint32_t n_surv = *n_surv_dev;
    const uint32_t row_stride = gridDim.x * 16u;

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
    __syncthreads();

    const uint32_t start = blockIdx.x * 16u;
    const uint32_t my_steps = (start < n_surv) ? ((n_surv - start + row_stride - 1u) / row_stride) : 0u;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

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
            const float sc0 = ok0 ? r_scales[r0_s] : 0.0f;
            const float sc1 = ok1 ? r_scales[r1_s] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (ok0) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0_s);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0_s);
                    p01 = (k01 > th1);
                }
            }
            if (ok1) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1_s);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1_s);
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
}

}  // namespace

bool screened_lmhead_enabled() {
    const char* env = std::getenv("EXTENSA_SCREENED_LMHEAD");
    if (env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

bool q6_is_bitplane(const Q6Matrix& w) {
    uint32_t total_rows = 0u;
    return lookup_q6_bitplane(w, total_rows);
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

bool q6_repack_bitplane_inplace(const Q6Matrix& w, void* stream, std::string& err) {
    if (w.rows == 0u || w.cols == 0u || w.blocks == nullptr || w.bf16_ref != nullptr) return true;
    if ((w.cols & 1023u) != 0u) {
        err = "q6_repack_bitplane_inplace requires cols % 1024 == 0";
        return false;
    }
    if (detail::sm61_device()) return true;  // Keep Q6Block1024Pod intact for sm_61 kernels.
    {
        uint32_t existing_rows = 0u;
        if (lookup_q6_bitplane(w, existing_rows) && existing_rows == w.rows) {
            return true;  // Idempotent!
        }
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t nblk = w.cols >> 10;
    const size_t lo2_total_bytes = static_cast<size_t>(w.rows) * nblk * sizeof(Q6Lo2Block1024Pod);
    const uint32_t chunk_rows = (w.rows < 4096u) ? w.rows : 4096u;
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
            g_q6_bp_entries.push_back(Q6BitPlaneEntry{static_cast<const void*>(w.blocks), w.rows, w.cols});
        }
    }
    return true;
}

uint64_t gemv_q6_lmhead_screen_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_batch, uint32_t max_top_k) {
    const uint32_t b = (max_batch > 8u) ? 8u : ((max_batch == 0u) ? 1u : max_batch);
    const uint32_t k = (max_top_k > 64u) ? 64u : ((max_top_k == 0u) ? 1u : max_top_k);
    const uint32_t max_tiles = (rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? ((max_tiles == 0u) ? 1u : max_tiles) : 104u;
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
    const uint32_t ngrp = w.cols >> 5;
    const auto* p0_base = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1_base = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    const uint32_t compact_ctas = ((w.rows + 255u) / 256u < 520u) ? ((w.rows + 255u) / 256u) : 520u;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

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
        pos += a256(static_cast<uint64_t>(num_ctas) * b * sizeof(uint64_t));
        auto* seed_ids = reinterpret_cast<int32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * sizeof(int32_t));
        auto* thr_f32 = reinterpret_cast<float*>(base + pos);
        pos += a256(8ull * sizeof(float));
        auto* n_union = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(sizeof(uint32_t));
        auto* ub_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.rows * sizeof(uint16_t));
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

bool gemv_q6_lmhead_screened_topk_batch(const Q6Matrix& w,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        void* scratch_dev,
                                        int32_t* out_ids_dev,
                                        float* out_vals_dev,
                                        void* stream,
                                        std::string& err,
                                        uint32_t* out_survivors_dev) {
    if (batch == 0u || w.rows == 0u) return true;
    if (top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0u || !scratch_dev || !out_ids_dev || !out_vals_dev) {
        err = "gemv_q6_lmhead_screened_topk_batch invalid args";
        return false;
    }
    uint32_t total_rows = 0u;
    if (detail::sm61_device() || w.bf16_ref != nullptr || !lookup_q6_bitplane(w, total_rows)) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_q6_lmhead_topk_batch(w, x_dev + static_cast<size_t>(off) * w.cols, b, top_k,
                                           scratch_dev,
                                           out_ids_dev + static_cast<size_t>(off) * top_k,
                                           out_vals_dev + static_cast<size_t>(off) * top_k,
                                           stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t nblk = w.cols >> 10;
    const uint32_t ngrp = w.cols >> 5;
    const auto* p0_base = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
    const auto* p1_base = reinterpret_cast<const Q6Lo2Block1024Pod*>(
        w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    const uint32_t compact_ctas = ((w.rows + 255u) / 256u < 520u) ? ((w.rows + 255u) / 256u) : 520u;
    const uint32_t seed_tiles = (top_k + 15u) / 16u;
    auto a256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        int32_t* ids_b = out_ids_dev + static_cast<size_t>(off) * top_k;
        float* vals_b = out_vals_dev + static_cast<size_t>(off) * top_k;

        auto* base = static_cast<uint8_t*>(scratch_dev);
        uint64_t pos = 0ull;
        auto* x_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.cols * sizeof(uint16_t));
        auto* x_gsum = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* x_gabs = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * ngrp * sizeof(float));
        auto* cta_cand = reinterpret_cast<uint64_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(num_ctas) * b * top_k * sizeof(uint64_t));
        auto* seed_ids = reinterpret_cast<int32_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(int32_t));
        auto* seed_vals = reinterpret_cast<float*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * top_k * sizeof(float));
        auto* thr_f32 = reinterpret_cast<float*>(base + pos);
        pos += a256(8ull * sizeof(float));
        auto* n_union = reinterpret_cast<uint32_t*>(base + pos);
        pos += a256(sizeof(uint32_t));
        auto* ub_f16 = reinterpret_cast<uint16_t*>(base + pos);
        pos += a256(static_cast<uint64_t>(b) * w.rows * sizeof(uint16_t));
        auto* union_surv_ids = reinterpret_cast<int32_t*>(base + pos);

        q6_screen_prep_x_kernel<<<b, 128u, 0, cs>>>(xb, x_f16, x_gsum, x_gabs, n_union, w.cols);
        q6_screen_pass1_topk_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, w.row_scales, x_f16, x_gsum, x_gabs, ub_f16, cta_cand, b, top_k, w.rows, w.cols);
        gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, seed_ids, seed_vals);
        q6_screen_eval_seeds_topk_kernel<<<dim3(seed_tiles, b), 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, seed_ids, seed_vals, top_k, w.rows, w.cols);
        q6_screen_topk_min_thr_kernel<<<b, 64u, 0, cs>>>(seed_ids, seed_vals, thr_f32, top_k, w.rows);
        q6_screen_compact_survivors_kernel<<<compact_ctas, 256u, 0, cs>>>(
            ub_f16, thr_f32, union_surv_ids, n_union, b, w.rows);
        q6_screen_rescore_topk_kernel<<<num_ctas, 128u, 0, cs>>>(
            p0_base, p1_base, w.row_scales, x_f16, union_surv_ids, n_union, cta_cand, b, top_k, w.rows, w.cols);
        gemv_q6_lmhead_topk_finalize_kernel<<<b, 256u, 0, cs>>>(cta_cand, num_ctas, top_k, ids_b, vals_b);
        if (out_survivors_dev != nullptr && off == 0u) {
            const cudaError_t mc = cudaMemcpyAsync(out_survivors_dev, n_union, sizeof(uint32_t), cudaMemcpyDeviceToDevice, cs);
            if (mc != cudaSuccess) {
                err = std::string("gemv_q6_lmhead_screened_topk_batch surv copy: ") + cudaGetErrorString(mc);
                return false;
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_lmhead_screened_topk_batch launch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    uint32_t total_rows = 0u;
    if (lookup_q6_bitplane(w, total_rows)) {
        const uint32_t nblk = w.cols >> 10;
        const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
        const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
            w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
        gemv_q6_bp_warp_kernel<<<grid, block, 0, cs>>>(p0, p1, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    } else {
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
                   std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_q6(w, x_dev, y_dev, stream, err);
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_batch requires cols % 1024 == 0";
        return false;
    }
    if (detail::sm61_device()) {
        return detail::gemv_q6_batch_sm61(w, x_dev, y_dev, batch, stream, err);
    }
    uint32_t total_rows = 0u;
    const bool is_bp = lookup_q6_bitplane(w, total_rows);
    const uint32_t nblk = w.cols >> 10;
    const auto* p0 = is_bp ? reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks) : nullptr;
    const auto* p1 = is_bp ? reinterpret_cast<const Q6Lo2Block1024Pod*>(
                                 w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod))
                           : nullptr;
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else if (is_bp) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_q6_bp_batch", err, gemv_q6_bp_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       p0, p1, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
        } else if (w.cols >= 1024u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_q6_batch", err, gemv_q6_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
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
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_gather_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::gemv_q6_gather_batch_sm61(w, row_ids_dev, n_rows_dev, max_rows, x_dev, y_dev, batch, cs, err);
    }
    uint32_t total_rows = 0u;
    const bool is_bp = lookup_q6_bitplane(w, total_rows);
    const uint32_t nblk = w.cols >> 10;
    const auto* p0 = is_bp ? reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks) : nullptr;
    const auto* p1 = is_bp ? reinterpret_cast<const Q6Lo2Block1024Pod*>(
                                 w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod))
                           : nullptr;
    const uint32_t grid = (max_rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * max_rows;
        if (is_bp) {
            if (!::extensa::pdl_launch("gemv_q6_bp_gather_batch", err, gemv_q6_bp_tc_batch8_gather_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       p0, p1, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols)) {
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

bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0) return true;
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
    if (batch > 8u || top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0 || !scratch_dev) {
        err = "gemv_q6_lmhead_topk_batch invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* x_f16 = static_cast<uint16_t*>(scratch_dev);
    const size_t x_f16_bytes = (static_cast<size_t>(batch) * w.cols * sizeof(uint16_t) + 255ull) & ~255ull;
    auto* cta_topk = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch_dev) + x_f16_bytes);

    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    uint32_t total_rows = 0u;
    if (detail::sm61_device()) {
        if (!detail::gemv_q6_lmhead_topk_persistent_sm61(w, x_dev, cta_topk, batch, top_k, num_ctas, cs, err)) {
            return false;
        }
    } else {
        const uint32_t total_x = batch * w.cols;
        launch_f32_to_f16_vec(x_dev, x_f16, total_x, cs);
        if (lookup_q6_bitplane(w, total_rows)) {
            const uint32_t nblk = w.cols >> 10;
            const auto* p0 = reinterpret_cast<const Q6ScreenBlock1024Pod*>(w.blocks);
            const auto* p1 = reinterpret_cast<const Q6Lo2Block1024Pod*>(
                w.blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024Pod));
            gemv_q6_bp_lmhead_topk_persistent_kernel<<<num_ctas, 128u, 0, cs>>>(
                p0, p1, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
        } else {
            gemv_q6_lmhead_topk_persistent_kernel<<<num_ctas, 128u, 0, cs>>>(
                w.blocks, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
        }
    }
    gemv_q6_lmhead_topk_finalize_kernel<<<batch, 256u, 0, cs>>>(cta_topk, num_ctas, top_k, out_ids_dev, out_vals_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_topk_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

uint64_t lm_head_screen_scratch_bytes(uint32_t max_batch, uint32_t cols) {
    // x_q8 [B, cols] + x_gsc [B, cols/64] + x_gbias [B, cols/64] + cand_ids [B, 1024] + cand_logits [B, 1024]
    return static_cast<uint64_t>(max_batch) * (cols + 512u + 1024u * 8u) + 4096u;
}

bool lm_head_screen_argmax_batch(const Screen2BitMatrix& screen,
                                 const Fp8Matrix& exact_fp8,
                                 const float* x_dev,
                                 uint32_t batch,
                                 int32_t* out_ids_dev,
                                 void* scratch_dev,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0 || batch > 8u || (screen.cols & 63u) != 0 || screen.cols > 2048u) {
        err = "lm_head_screen_argmax_batch: invalid batch or cols";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* x_q8 = reinterpret_cast<int8_t*>(base);
    uint64_t off = (static_cast<uint64_t>(batch) * screen.cols + 255ull) & ~255ull;
    const uint32_t ngroups = screen.cols >> 6;
    auto* x_gsc = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* x_gbias = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* cand_ids = reinterpret_cast<int32_t*>(base + off);
    constexpr uint32_t n_cand = kScreenWarps;
    off += (static_cast<uint64_t>(batch) * n_cand * sizeof(int32_t) + 255ull) & ~255ull;
    auto* cand_logits = reinterpret_cast<float*>(base + off);

    screen_quant_x_kernel<<<dim3(ngroups, batch), 64u, 0, cs>>>(x_dev, x_q8, x_gsc, x_gbias, screen.cols);
    launch_screen_stage1<1>(batch, screen, x_q8, x_gsc, x_gbias, cand_ids, cs);
    screen_rescore_fp8_kernel<<<dim3(n_cand / 4u, batch), dim3(32u, 4u), 0, cs>>>(
        exact_fp8.data, exact_fp8.row_scales, x_dev, cand_ids, cand_logits, n_cand, screen.cols);
    screen_argmax_final_kernel<<<batch, 256u, 0, cs>>>(cand_ids, cand_logits, out_ids_dev, n_cand);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("lm_head_screen_argmax_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool lm_head_screen_topk_logprobs_batch(const Screen2BitMatrix& screen,
                                        const Fp8Matrix& exact_fp8,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        int32_t* out_ids_dev,
                                        float* out_lp_dev,
                                        void* scratch_dev,
                                        void* stream,
                                        std::string& err) {
    if (batch == 0 || batch > 8u || top_k == 0 || top_k > 32u || (screen.cols & 63u) != 0 || screen.cols > 2048u) {
        err = "lm_head_screen_topk_logprobs_batch: invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* x_q8 = reinterpret_cast<int8_t*>(base);
    uint64_t off = (static_cast<uint64_t>(batch) * screen.cols + 255ull) & ~255ull;
    const uint32_t ngroups = screen.cols >> 6;
    auto* x_gsc = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* x_gbias = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* cand_ids = reinterpret_cast<int32_t*>(base + off);
    constexpr uint32_t n_cand = kScreenWarps * 2u;  // 1024 strided candidates/token!
    off += (static_cast<uint64_t>(batch) * n_cand * sizeof(int32_t) + 255ull) & ~255ull;
    auto* cand_logits = reinterpret_cast<float*>(base + off);

    screen_quant_x_kernel<<<dim3(ngroups, batch), 64u, 0, cs>>>(x_dev, x_q8, x_gsc, x_gbias, screen.cols);
    launch_screen_stage1<2>(batch, screen, x_q8, x_gsc, x_gbias, cand_ids, cs);
    screen_rescore_fp8_kernel<<<dim3(n_cand / 4u, batch), dim3(32u, 4u), 0, cs>>>(
        exact_fp8.data, exact_fp8.row_scales, x_dev, cand_ids, cand_logits, n_cand, screen.cols);
    screen_topk_lp_final_kernel<<<batch, 256u, 0, cs>>>(
        cand_ids, cand_logits, out_ids_dev, out_lp_dev, n_cand, top_k);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("lm_head_screen_topk_logprobs_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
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
                                float* inject_out_dev) {
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_q6_fp8_batch: invalid dimensions or batch";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::hc_read_fused_q6_fp8_batch_sm61(
            down, up, xn_dev, partial_dev, mixed_dev, batch, cs, err, block_inject_bf16, inject_out_dev);
    }
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 68u : 64u;
    hc_down_splitk_q6_tc_kernel<<<grid_down, 128u, 0, cs>>>(
        down.blocks, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_splitk_q6 launch: ") + cudaGetErrorString(e);
        return false;
    }
    hc_up_silu_mix_4sk_fp8_tc_kernel<<<64u, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_4sk launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}



}  // namespace extensa::ops
