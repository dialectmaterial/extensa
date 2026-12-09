#include "gemv_common.cuh"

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
// -----------------------------------------------------------------------------
struct Q6Block1024Pod {
    uint2 lo[64];      // 512 B: 16 exact 32-B sectors (half2-interleaved low-4-bits)
    uint2 hi_pair[32]; // 256 B: 8 exact 32-B sectors (paired K=64 even/odd high-2-bits)
    uint8_t gs[32];    //  32 B: 1 exact 32-B sector (32 FP8-E4M3 group scales)
};
static_assert(sizeof(Q6Block1024Pod) == 800);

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

// Monotonic uint64 order key for fused lm_head argmax/top-K (bit-exact with ops.cu f32_id_order_key).
__device__ __forceinline__ uint64_t q6_lmhead_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}
__device__ __forceinline__ float q6_lmhead_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}
__device__ __forceinline__ int32_t q6_lmhead_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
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

// Helper: in-place descending bitonic sort of 128 uint64_t keys in shared memory using 128 threads (64 active pairs).
__device__ __forceinline__ void bitonic_sort_128_desc_128t(uint64_t* s_arr, uint32_t tid) {
    for (uint32_t k_len = 2u; k_len <= 128u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 64u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const bool desc = ((lo & k_len) == 0u);
                const uint64_t a = s_arr[lo];
                const uint64_t b = s_arr[hi];
                if (desc ? (a < b) : (a > b)) {
                    s_arr[lo] = b;
                    s_arr[hi] = a;
                }
            }
            __syncthreads();
        }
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



}  // namespace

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
    gemv_q6_warp_kernel<<<grid, block, 0, cs>>>(
        w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols);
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
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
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
    const uint32_t grid = (max_rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * max_rows;
        if (!::extensa::pdl_launch("gemv_q6_gather_batch", err, gemv_q6_tc_batch8_gather_kernel,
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
    gemv_q6_lmhead_argmax_tile16_kernel<<<num_ctas, 128u, 0, cs>>>(
        w.blocks, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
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

    const uint32_t total_x = batch * w.cols;
    launch_f32_to_f16_vec(x_dev, x_f16, total_x, cs);
    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    gemv_q6_lmhead_topk_persistent_kernel<<<num_ctas, 128u, 0, cs>>>(
        w.blocks, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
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
