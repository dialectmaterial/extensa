#include "ops_common.cuh"

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {


__global__ void gdn_conv_silu_kernel(float* __restrict__ hist,
                                     const float* __restrict__ qkv_in,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ qkv_out,
                                     uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    const float v0 = h[0], v1 = h[1], v2 = h[2], v3 = qkv_in[c];
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    qkv_out[c] = sum * sigmoidf(sum);
    h[0] = v1;
    h[1] = v2;
    h[2] = v3;
}

__global__ void gdn_conv_silu_window_kernel(float* __restrict__ hist,
                                            const float* __restrict__ qkv_in,
                                            const float* __restrict__ conv_w,
                                            float* __restrict__ qkv_out,
                                            uint32_t batch,
                                            uint32_t channels,
                                            uint8_t* __restrict__ snap_base,
                                            uint64_t snap_stride_bytes,
                                            uint64_t conv_small_off_bytes,
                                            bool write_hist,
                                            uint32_t branch_split) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    pdl_wait();
    float* h = hist + static_cast<size_t>(c) * 3u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    for (uint32_t t = 0; t < batch; ++t) {
        if (branch_split > 0u && t == branch_split) {
            h0 = f0; h1 = f1; h2 = f2;
        }
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = qkv_in[idx];
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        qkv_out[idx] = sum * sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
        if (branch_split > 0u && t == 0u) {
            f0 = h0; f1 = h1; f2 = h2;
        }
        if (snap_base != nullptr && (t + 1u) < batch) {
            float* sh = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(t) * snap_stride_bytes + conv_small_off_bytes)
                + static_cast<size_t>(c) * 3u;
            sh[0] = h0;
            sh[1] = h1;
            sh[2] = h2;
        }
    }
    if (write_hist) {
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
    pdl_trigger();
}

constexpr uint32_t kGdnConvParChunkT = 32u;

// 2D-parallel 4-tap causal conv1d + SiLU for prefill (out-of-place qkv_in != qkv_out).
// Grid: dim3((channels + 255) / 256, n_chunks), Block: 256.
// Bit-exact with gdn_conv_silu_window_kernel! When n_chunks == 1 && update_hist_inline, updates hist inline;
// otherwise gdn_conv_update_hist_tail_kernel commits the final 3 raw rows race-free in a tiny 2nd launch.
template <bool kBf16In>
__device__ __forceinline__ float gdn_load_qkv_elem(const void* qkv_in, size_t idx) {
    if constexpr (kBf16In) {
        return bf16_to_f32(static_cast<const uint16_t*>(qkv_in)[idx]);
    } else {
        return static_cast<const float*>(qkv_in)[idx];
    }
}

template <bool kBf16In>
__global__ void gdn_conv_silu_prefill_par_kernel(float* __restrict__ hist,
                                                 const void* __restrict__ qkv_in,
                                                 const float* __restrict__ conv_w,
                                                 float* __restrict__ qkv_out,
                                                 uint32_t batch,
                                                 uint32_t channels,
                                                 bool update_hist_inline) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const uint32_t ch = blockIdx.y;
    const uint32_t b0 = ch * kGdnConvParChunkT;
    if (b0 >= batch) return;
    const uint32_t b1 = (b0 + kGdnConvParChunkT < batch) ? (b0 + kGdnConvParChunkT) : batch;

    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float h0, h1, h2;
    if (ch == 0u) {
        const float* h = hist + static_cast<size_t>(c) * 3u;
        h0 = h[0];
        h1 = h[1];
        h2 = h[2];
    } else {
        // ch >= 1 => b0 >= 32 >= 3, so reading the 3 preceding raw rows is always in bounds & coalesced!
        h0 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 3u) * channels + c);
        h1 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 2u) * channels + c);
        h2 = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(b0 - 1u) * channels + c);
    }

    for (uint32_t t = b0; t < b1; ++t) {
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = gdn_load_qkv_elem<kBf16In>(qkv_in, idx);
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        qkv_out[idx] = sum * sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
    }

    if (update_hist_inline) {
        float* h = hist + static_cast<size_t>(c) * 3u;
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
}

template <bool kBf16In>
__global__ void gdn_conv_update_hist_tail_kernel(float* __restrict__ hist,
                                                 const void* __restrict__ qkv_in,
                                                 uint32_t batch,
                                                 uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    h[0] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 3u) * channels + c);
    h[1] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 2u) * channels + c);
    h[2] = gdn_load_qkv_elem<kBf16In>(qkv_in, static_cast<size_t>(batch - 1u) * channels + c);
}

__global__ void gdn_commit_conv_hist_all_layers_kernel(float* __restrict__ hist_base,
                                                       uint64_t hist_layer_stride_floats,
                                                       const float* __restrict__ verify_conv_in,
                                                       uint32_t max_window,
                                                       uint32_t accepted,
                                                       uint32_t channels,
                                                       uint32_t branch_b_start) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t g = blockIdx.y;
    if (c >= channels) return;
    float* h = hist_base + static_cast<size_t>(g) * hist_layer_stride_floats + static_cast<size_t>(c) * 3u;
    const float* in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * channels;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float v = in_layer[static_cast<size_t>(row) * channels + c];
        h0 = h1;
        h1 = h2;
        h2 = v;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// Blocks 0..h_k-1 normalize Q heads; blocks h_k..2*h_k-1 normalize K heads; block 2*h_k computes gate & beta.
__global__ void gdn_preprocess_kernel(float* __restrict__ q,
                                      float* __restrict__ k,
                                      const float* __restrict__ alpha,
                                      const float* __restrict__ beta_in,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ a_negexp,
                                      float* __restrict__ gate_out,
                                      float* __restrict__ beta_out,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      uint32_t head_dim,
                                      float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bid < 2u * h_k) {
        float* row = (bid < h_k) ? (q + static_cast<size_t>(bid) * head_dim)
                                 : (k + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_norm;
        if (tid == 0) inv_norm = rsqrtf(total + eps);
        __syncthreads();
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        beta_out[tid] = sigmoidf(beta_in[tid]);
        const float v = alpha[tid] + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[tid] = sp * a_negexp[tid];
    }
}

__global__ void gdn_preprocess_window_kernel(float* __restrict__ qkv,
                                             const float* __restrict__ alpha,
                                             const float* __restrict__ beta_in,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_negexp,
                                             float* __restrict__ gate_out,
                                             float* __restrict__ beta_out,
                                             uint32_t qkv_stride,
                                             uint32_t key_dim,
                                             uint32_t h_k,
                                             uint32_t h_v,
                                             uint32_t head_dim,
                                             float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    pdl_wait();
    if (bid < 2u * h_k) {
        float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        float* row = (bid < h_k) ? (qt + static_cast<size_t>(bid) * head_dim)
                                 : (qt + key_dim + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        const float total = smem[0] + smem[1] + smem[2] + smem[3];
        const float inv_norm = rsqrtf(total + eps);
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        const size_t off = static_cast<size_t>(t) * h_v + tid;
        const float a = alpha[off];
        const float b = beta_in[off];
        beta_out[off] = sigmoidf(b);
        const float v = a + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[off] = sp * a_negexp[tid];
    }
    pdl_trigger();
}

// Coalesced 1-block-per-head GDN recurrent step (dim3(128, 4) = 512 threads):
// State layout: [h_v, 128(row), 128(col)]. Adjacent threads (col=0..127) access contiguous floats
// -> 100% coalesced 128-byte GDDR7 cache lines (8x less memory traffic than strided col-per-warp!).
__global__ __launch_bounds__(512, 2) void gdn_recurrent_step_kernel(float* __restrict__ state,
                                                                    const float* __restrict__ q,
                                                                    const float* __restrict__ k,
                                                                    const float* __restrict__ v,
                                                                    const float* __restrict__ gate,
                                                                    const float* __restrict__ beta,
                                                                    float* __restrict__ attn_out,
                                                                    uint32_t ratio_v_per_k) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];

    if (rg == 0) smem_q[col] = q[static_cast<size_t>(qh) * S + col];
    else if (rg == 1) smem_k[col] = k[static_cast<size_t>(qh) * S + col];
    else if (rg == 2) smem_v[col] = v[static_cast<size_t>(head) * S + col];
    __syncthreads();

    float* head_state = state + static_cast<size_t>(head) * S * S;
    float s_reg[32];
    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float sv = head_state[static_cast<size_t>(row_base + r) * S + col];
        s_reg[r] = sv;
        kv_part = fmaf(sv, smem_k[row_base + r], kv_part);
    }
    smem_kv[rg][col] = kv_part;
    __syncthreads();

    const float g_val = expf(gate[head]);
    const float b_val = beta[head];
    const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
    const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

    float attn_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        head_state[static_cast<size_t>(row_base + r) * S + col] = nv;
        attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
    }
    smem_attn[rg][col] = attn_part;
    __syncthreads();

    if (rg == 0) {
        const float attn_col = smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col];
        attn_out[static_cast<size_t>(head) * S + col] = attn_col * 0.08838834764831844f;
    }
}

// Coalesced + Fused-RMSNorm-Gate Batched GDN Recurrent Window:
// Grid: (h_v), Block: (128, 4) = 512 threads/block.
// 1. Loads state[head][0..127][col] ONCE with 100% coalesced 128B GDDR7 cache lines into 32 registers/thread.
// 2. Runs all `batch` recurrent steps in registers (with smem Q/K/V reuse).
// 3. When z != nullptr && gamma != nullptr, fuses RMSNorm(o)*gamma*sigmoid(z) directly into `out` (zero intermediate traffic!).
// 4. Stores state back ONCE with 100% coalesced 128B writes.
__global__ __launch_bounds__(512, 2) void gdn_recurrent_window_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ qkv,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ out,
                                                                      const float* __restrict__ z,
                                                                      const float* __restrict__ gamma,
                                                                      float eps,
                                                                      uint32_t batch,
                                                                      uint32_t qkv_stride,
                                                                      uint32_t key_dim,
                                                                      uint32_t h_v,
                                                                      uint32_t ratio_v_per_k,
                                                                      bool write_state) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];
    __shared__ float smem_norm[4];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    pdl_wait();
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const bool fuse_norm_gate = (out != nullptr && z != nullptr && gamma != nullptr);
    const float gamma_col = fuse_norm_gate ? gamma[col] : 0.0f;

    for (uint32_t t = 0; t < batch; ++t) {
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (rg == 0) smem_q[col] = qt[static_cast<size_t>(qh) * S + col];
        else if (rg == 1) smem_k[col] = qt[key_dim + static_cast<size_t>(qh) * S + col];
        else if (rg == 2) smem_v[col] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][col] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
        const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }

        if (out != nullptr) {
            smem_attn[rg][col] = attn_part;
            __syncthreads();
            float o_col = 0.0f;
            if (rg == 0) {
                o_col = (smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col])
                        * 0.08838834764831844f;
                if (fuse_norm_gate) {
                    const float sq = warp_sum(o_col * o_col);
                    if ((col & 31u) == 0) smem_norm[col >> 5] = sq;
                } else {
                    out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
                }
            }
            if (fuse_norm_gate) {
                __syncthreads();
                if (rg == 0) {
                    const float total = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
                    const float inv_rms = rsqrtf(total * (1.0f / 128.0f) + eps);
                    const size_t base = (static_cast<size_t>(t) * h_v + head) * S + col;
                    out[base] = (o_col * inv_rms * gamma_col) * sigmoidf(z[base]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
    pdl_trigger();
}

// Stage 3B + Top-3 Branching Tree: 4-CTA/head Batched GDN Recurrent Window.
// Templated on HasBranch so linear verify (HasBranch=false) keeps exact 2 KB smem & zero overhead,
// while 2-branch tree verify (HasBranch=true) forks at t==0 using 16 KB smem_fork (still 4 blocks/SM!).
template <bool HasBranch>
__global__ __launch_bounds__(128, 4) void gdn_recurrent_window_4cta_kernel(float* __restrict__ state,
                                                                           const float* __restrict__ qkv,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           float* __restrict__ raw_out,
                                                                           uint32_t batch,
                                                                           uint32_t qkv_stride,
                                                                           uint32_t key_dim,
                                                                           uint32_t h_v,
                                                                           uint32_t ratio_v_per_k,
                                                                           bool write_state,
                                                                           uint32_t branch_split) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];
    __shared__ float smem_attn[4][32];
    __shared__ float smem_fork[HasBranch ? 32 : 1][HasBranch ? 4 : 1][HasBranch ? 32 : 1];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    pdl_wait();
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    for (uint32_t t = 0; t < batch; ++t) {
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == branch_split) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    s_reg[r] = smem_fork[r][rg][c_local];
                }
            }
        }
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (raw_out != nullptr) {
            smem_q[row_base + c_local] = qt[static_cast<size_t>(qh) * S + row_base + c_local];
        }
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (raw_out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == 0u) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    smem_fork[r][rg][c_local] = s_reg[r];
                }
            }
        }

        if (raw_out != nullptr) {
            smem_attn[rg][c_local] = attn_part;
            __syncthreads();
            if (rg == 0) {
                const float o_col = (smem_attn[0][c_local] + smem_attn[1][c_local] +
                                     smem_attn[2][c_local] + smem_attn[3][c_local]) * 0.08838834764831844f;
                raw_out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
            }
        }
        if (t + 1u < batch) __syncthreads();
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
    pdl_trigger();
}

// Single-launch 4-CTA/head ReplaySSM deferred commit across all 30 GDN layers!
// Grid: (4 * h_v, num_gdn_layers), Block: (32, 4) = 128 threads (4 blocks/SM, 100% coalesced 128B warp R/W!).
__global__ __launch_bounds__(128, 4) void gdn_commit_all_layers_kernel(float* __restrict__ state_base,
                                                                       uint64_t state_layer_stride_floats,
                                                                       const float* __restrict__ verify_qkv,
                                                                       const float* __restrict__ verify_gate,
                                                                       const float* __restrict__ verify_beta,
                                                                       uint32_t max_window,
                                                                       uint32_t accepted,
                                                                       uint32_t qkv_stride,
                                                                       uint32_t key_dim,
                                                                       uint32_t h_v,
                                                                       uint32_t ratio_v_per_k,
                                                                       uint32_t branch_b_start) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];

    float* head_state = state_base + static_cast<size_t>(g) * state_layer_stride_floats
                      + static_cast<size_t>(head) * S * S;
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const float* qkv_layer = verify_qkv + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    for (uint32_t t = 0; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float* qt = qkv_layer + static_cast<size_t>(row) * qkv_stride;
        // All 128 threads cooperatively load the 128-element K vector (4 warps x 32!)
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = beta_layer[static_cast<size_t>(row) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            s_reg[r] = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        }
        if (t + 1u < accepted) __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
    }
}

// 1 block of 128 threads per (value head h = blockIdx.x, token b = blockIdx.y).
__global__ void gdn_out_norm_gate_kernel(const float* __restrict__ attn,
                                         const float* __restrict__ z,
                                         const float* __restrict__ gamma,
                                         float* __restrict__ out,
                                         uint32_t h_v,
                                         uint32_t head_dim,
                                         float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(b) * h_v + h) * head_dim;
    const float g_w = (tid < head_dim) ? gamma[tid] : 0.0f;
    pdl_wait();
    const float x = (tid < head_dim) ? attn[base + tid] : 0.0f;
    float sum_sq = x * x;
    __shared__ float smem[4];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 4u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();
    if (tid < head_dim) {
        const float norm_x = x * inv_rms * g_w;
        out[base + tid] = norm_x * sigmoidf(z[base + tid]);
    }
    pdl_trigger();
}

// Phase 7C: Fused GDN output RMSNorm * sigmoid(z) -> per-token FP8-E4M3 + scale.
// 1 CTA of 256 threads (8 warps) per token b = blockIdx.x; handles head_dim == 128, h_v <= 32.
// Keeps gamma[128] and all gated outputs in registers (0 SMEM spills, 100% coalesced loads + uint32 stores).
template <bool kBf16Z>
__global__ void __launch_bounds__(256, 4)
gdn_out_norm_gate_to_fp8_kernel(const float* __restrict__ attn,
                                const void* __restrict__ z,
                                const float* __restrict__ gamma,
                                uint8_t* __restrict__ dst_fp8,
                                float* __restrict__ dst_scales,
                                uint32_t h_v,
                                float eps) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float4 g = reinterpret_cast<const float4*>(gamma)[lane];
    const size_t tok_base = static_cast<size_t>(b) * h_v * 128u;

    pdl_wait();
    float4 v_reg[4];
    float tmax = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t h = warp + k * 8u;
        if (h < h_v) {
            const size_t h_base = tok_base + static_cast<size_t>(h) * 128u;
            const float4 a = reinterpret_cast<const float4*>(attn + h_base)[lane];
            float4 zv;
            if constexpr (kBf16Z) {
                const uint2 zr = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(z) + h_base)[lane];
                const float2 z01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.x));
                const float2 z23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zr.y));
                zv = make_float4(z01.x, z01.y, z23.x, z23.y);
            } else {
                zv = reinterpret_cast<const float4*>(static_cast<const float*>(z) + h_base)[lane];
            }
            float sum_sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            sum_sq = warp_sum(sum_sq);
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
            float4 outv;
            outv.x = a.x * inv_rms * g.x * sigmoidf(zv.x);
            outv.y = a.y * inv_rms * g.y * sigmoidf(zv.y);
            outv.z = a.z * inv_rms * g.z * sigmoidf(zv.z);
            outv.w = a.w * inv_rms * g.w * sigmoidf(zv.w);
            v_reg[k] = outv;
            tmax = fmaxf(tmax, fmaxf(fmaxf(fabsf(outv.x), fabsf(outv.y)),
                                     fmaxf(fabsf(outv.z), fabsf(outv.w))));
        }
    }

    tmax = warp_max(tmax);
    __shared__ float s_wmax[8];
    __shared__ float s_inv_scale;
    if (lane == 0u) s_wmax[warp] = tmax;
    __syncthreads();
    if (warp == 0u) {
        float bm = (lane < 8u) ? s_wmax[lane] : 0.0f;
        bm = warp_max(bm);
        if (lane == 0u) {
            const float scale = fmaxf(bm * (1.0f / 448.0f), 1e-30f);
            dst_scales[b] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();
    const float inv_s = s_inv_scale;

#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t h = warp + k * 8u;
        if (h < h_v) {
            const size_t h_base = tok_base + static_cast<size_t>(h) * 128u;
            const float4 outv = v_reg[k];
            const uint16_t lo = f32x2_to_fp8x2_u16(outv.x * inv_s, outv.y * inv_s);
            const uint16_t hi = f32x2_to_fp8x2_u16(outv.z * inv_s, outv.w * inv_s);
            reinterpret_cast<uint32_t*>(dst_fp8 + h_base)[lane] =
                static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
        }
    }
    pdl_trigger();
}

// ============================================================================
// Chunk-64 32x32 Schur-Complement WY GDN Prefill (Blackwell / Ampere / Ada)
//   - gdn_wy_prep_kernel:          Grid (h_v, n_chunks), Block 128, 33.5 KiB SMEM, 0 spills
//   - gdn_wy_state_and_out_kernel: Grid (h_v, 4),        Block 256, 28.9 KiB SMEM, 0 spills
// Preserves Extensa's global FP32 state layout [h_v, K=128, V=128] via coalesced SMEM
// transpose once on load and once on store per prefill tile.
// ============================================================================
struct GdnWyScratchLayout {
    uint32_t n_chunks{0};
    uint32_t c_pad{0};
    uint64_t off_W{0};
    uint64_t off_U{0};
    uint64_t off_Q{0};
    uint64_t off_K{0};
    uint64_t off_M{0};
    uint64_t off_G{0};
    uint64_t total_bytes{0};

    static GdnWyScratchLayout compute(uint32_t batch, uint32_t h_v) {
        GdnWyScratchLayout L{};
        if (batch == 0u || h_v == 0u) return L;
        L.n_chunks = (batch + 63u) / 64u;
        L.c_pad = L.n_chunks * 64u;
        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        const uint64_t mat_bytes = static_cast<uint64_t>(h_v) * L.c_pad * 128ull * sizeof(__nv_bfloat16);
        const uint64_t mqk_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * 64ull * 64ull * sizeof(__nv_bfloat16);
        const uint64_t gl_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * sizeof(float);
        uint64_t off = 0;
        L.off_W = off; off = align256(off + mat_bytes);
        L.off_U = off; off = align256(off + mat_bytes);
        L.off_Q = off; off = align256(off + mat_bytes);
        L.off_K = off; off = align256(off + mat_bytes);
        L.off_M = off; off = align256(off + mqk_bytes);
        L.off_G = off; off = align256(off + gl_bytes);
        L.total_bytes = off;
        return L;
    }
};

union GdnWyPrepSmem {
    struct QkView {
        alignas(16) __nv_bfloat16 s_q[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k[64][132];   // 16,896 B (offset 16,896)
    } qk;
    struct AkView {
        alignas(16) float         s_A[64][66];    // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k2[64][132];  // 16,896 B (offset 16,896)
    } ak;
    struct InvView {
        alignas(16) float         s_A2[64][66];   // 16,896 B (offset 0)
        alignas(16) float         s_T[64][66];    // 16,896 B (offset 16,896)
    } inv;
    struct SchurView {
        alignas(16) __nv_bfloat16 s_T00t[32][34]; //  2,176 B
        alignas(16) __nv_bfloat16 s_T11[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_A10[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_Bt[32][34];   //  2,176 B (8,704 B total <= 16,896 B)
        alignas(16) uint8_t       pad_to_16896[16896 - 8704];
        alignas(16) float         s_T_keep[64][66]; // EXACT offset 16,896!
    } schur;
    struct MmView {
        alignas(16) __nv_bfloat16 s_x[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_Tbf[64][68];  //  8,704 B (offset 16,896)
    } mm;
};

static_assert(sizeof(GdnWyPrepSmem) == 33792u, "GdnWyPrepSmem must stay 33,792 B");
static_assert(offsetof(GdnWyPrepSmem::QkView, s_k) == 16896u, "QkView::s_k offset");
static_assert(offsetof(GdnWyPrepSmem::AkView, s_k2) == 16896u, "AkView::s_k2 offset");
static_assert(offsetof(GdnWyPrepSmem::InvView, s_T) == 16896u, "InvView::s_T offset");
static_assert(offsetof(GdnWyPrepSmem::SchurView, s_T_keep) == 16896u, "SchurView::s_T_keep offset");
static_assert(offsetof(GdnWyPrepSmem::MmView, s_Tbf) == 16896u, "MmView::s_Tbf offset");

__global__ __launch_bounds__(128, 2) void gdn_wy_prep_kernel(
    const float* __restrict__ qkv,         // [batch, qkv_stride] (post-conv FP32, pre-L2-norm)
    const float* __restrict__ alpha,       // [batch, h_v] (raw a)
    const float* __restrict__ beta_in,     // [batch, h_v] (raw b)
    const float* __restrict__ dt_bias,     // [h_v]
    const float* __restrict__ a_negexp,    // [h_v] (-exp(A_log))
    __nv_bfloat16* __restrict__ W_chunk,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ U_tilde,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ Q_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ K_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ M_qk,      // [h_v, n_chunks, 64, 64]
    float* __restrict__ G_last,            // [h_v, n_chunks]
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps
) {
    __shared__ GdnWyPrepSmem sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const uint32_t vh = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    const uint32_t kh = vh / ratio_v_per_k;
    const uint32_t b0 = ch * 64u;
    if (b0 >= batch) return;
    const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const float nA = a_negexp[vh];
    const float dtb = dt_bias[vh];
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load FP32 Q, K from post-conv qkv, L2-normalize (+ kQScale on Q), compute beta & g_t.
    for (int t = wid; t < 64; t += 4) {
        if (t < nb) {
            const float* row = qkv + static_cast<size_t>(b0 + t) * qkv_stride;
            const float4 qv = reinterpret_cast<const float4*>(row + static_cast<size_t>(kh) * 128u)[lane];
            const float4 kv = reinterpret_cast<const float4*>(row + key_dim + static_cast<size_t>(kh) * 128u)[lane];
            float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
            qsq = warp_sum(qsq);
            ksq = warp_sum(ksq);
            const float qi = rsqrtf(qsq + eps) * kQScale;
            const float ki = rsqrtf(ksq + eps);
            const __nv_bfloat162 qout0 = __floats2bfloat162_rn(qv.x * qi, qv.y * qi);
            const __nv_bfloat162 qout1 = __floats2bfloat162_rn(qv.z * qi, qv.w * qi);
            const __nv_bfloat162 kout0 = __floats2bfloat162_rn(kv.x * ki, kv.y * ki);
            const __nv_bfloat162 kout1 = __floats2bfloat162_rn(kv.z * ki, kv.w * ki);
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&qout0), *reinterpret_cast<const uint32_t*>(&qout1));
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kout0), *reinterpret_cast<const uint32_t*>(&kout1));
            if (lane == 0) {
                const size_t off = static_cast<size_t>(b0 + t) * h_v + vh;
                const float b_raw = beta_in[off];
                const float a_raw = alpha[off];
                s_beta[t] = sigmoidf(b_raw);
                const float sp_in = a_raw + dtb;
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                s_G[t] = nA * sp;
            }
        } else {
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(0u, 0u);
            if (lane == 0) {
                s_beta[t] = 0.0f;
                s_G[t] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nb; ++t) {
            acc += s_G[t];
            s_G[t] = acc;
        }
        const float gl = acc;
        for (int t = nb; t < 64; ++t) s_G[t] = gl;
        G_last[static_cast<size_t>(vh) * n_chunks + ch] = expf(gl);
    }
    __syncthreads();

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = static_cast<size_t>(vh) * c_pad + b0;

    // 2. Write Q_scaled, K_scaled, and K_be (staged into W_chunk).
    for (int t = wid; t < 64; t += 4) {
        const float eg = (t < nb) ? expf(s_G[t]) : 0.0f;
        const float egl = (t < nb) ? expf(G_end - s_G[t]) : 0.0f;
        const float be = (t < nb) ? (s_beta[t] * eg) : 0.0f;
        const uint2 q2 = reinterpret_cast<const uint2*>(&sm.qk.s_q[t][0])[lane];
        const uint2 k2 = reinterpret_cast<const uint2*>(&sm.qk.s_k[t][0])[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        const float2 qf0 = __bfloat1622float2(qp[0]);
        const float2 qf1 = __bfloat1622float2(qp[1]);
        const float2 kf0 = __bfloat1622float2(kp[0]);
        const float2 kf1 = __bfloat1622float2(kp[1]);
        const __nv_bfloat162 qs0 = __floats2bfloat162_rn(qf0.x * eg, qf0.y * eg);
        const __nv_bfloat162 qs1 = __floats2bfloat162_rn(qf1.x * eg, qf1.y * eg);
        const __nv_bfloat162 ks0 = __floats2bfloat162_rn(kf0.x * egl, kf0.y * egl);
        const __nv_bfloat162 ks1 = __floats2bfloat162_rn(kf1.x * egl, kf1.y * egl);
        const __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * be, kf0.y * be);
        const __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * be, kf1.y * be);
        reinterpret_cast<uint2*>(Q_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&qs0), *reinterpret_cast<const uint32_t*>(&qs1));
        reinterpret_cast<uint2*>(K_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&ks0), *reinterpret_cast<const uint32_t*>(&ks1));
        reinterpret_cast<uint2*>(W_chunk + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
    }

    // 3. Causal intra-chunk attention matrix M_qk[64, 64] = (Q @ K^T) * exp(G[r] - G[c]) for c <= r.
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            const float v0 = (r_lo < nb && col0 <= r_lo) ? (d0 * expf(G_lo - s_G[col0])) : 0.0f;
            const float v1 = (r_lo < nb && col1 <= r_lo) ? (d1 * expf(G_lo - s_G[col1])) : 0.0f;
            const float v2 = (r_hi < nb && col0 <= r_hi) ? (d2 * expf(G_hi - s_G[col0])) : 0.0f;
            const float v3 = (r_hi < nb && col1 <= r_hi) ? (d3 * expf(G_hi - s_G[col1])) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_lo * 64 + col0) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_hi * 64 + col0) = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads();

    // 4. Strictly lower-triangular A[64, 64] into sm.ak.s_A (reuses s_q slot while s_k2 aliases s_k).
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        const float B_lo = s_beta[r_lo];
        const float B_hi = s_beta[r_hi];
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 < r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.ak.s_A[r_lo][col0] = (r_lo < nb && col0 < r_lo) ? (B_lo * expf(G_lo - s_G[col0]) * d0) : 0.0f;
            sm.ak.s_A[r_lo][col1] = (r_lo < nb && col1 < r_lo) ? (B_lo * expf(G_lo - s_G[col1]) * d1) : 0.0f;
            sm.ak.s_A[r_hi][col0] = (r_hi < nb && col0 < r_hi) ? (B_hi * expf(G_hi - s_G[col0]) * d2) : 0.0f;
            sm.ak.s_A[r_hi][col1] = (r_hi < nb && col1 < r_hi) ? (B_hi * expf(G_hi - s_G[col1]) * d3) : 0.0f;
        }
    }
    __syncthreads();

    // 5. Parallel 32x32 Schur-Complement inversion T = (I + A)^-1.
    //    Step 5a: Invert T_00 (threads 0..31) & T_11 (threads 32..63) in parallel; zero T_01 (threads 64..127).
    if (tid < 32) {
        const int s = tid;
        const int nb0 = (nb < 32) ? nb : 32;
        for (int t = 0; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb0) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb0; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb0 ? s + 1 : nb0); t < 32; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else if (tid < 64) {
        const int s = tid;
        for (int t = 32; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb ? s + 1 : nb); t < 64; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else {
        const int idx0 = tid - 64;
        for (int i = idx0; i < 32 * 32; i += 64) {
            sm.inv.s_T[i >> 5][32 + (i & 31)] = 0.0f;
        }
    }
    __syncthreads();

    // Step 5b: Stage A_10[32, 32] in registers before reusing s_A2 as sm.schur (s_T_keep untouched!).
    float a10_reg[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        a10_reg[k] = sm.inv.s_A2[32 + (idx >> 5)][idx & 31];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        const int r = idx >> 5;
        const int c = idx & 31;
        sm.schur.s_A10[r][c] = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(sm.schur.s_T_keep[r][c]);
        sm.schur.s_T11[r][c] = __float2bfloat16(sm.schur.s_T_keep[32 + r][32 + c]);
    }
    __syncthreads();

    // Step 5c: B = A_10 @ T_00 via Tensor Cores -> store B^T into sm.schur.s_Bt.
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0);
            sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2);
            sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

    // Step 5d: T_10 = -T_11 @ B -> write into s_T_keep[32..63][0..31].
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_T_keep[32 + r_lo][col0] = (32 + r_lo < nb) ? -d0 : 0.0f;
            sm.schur.s_T_keep[32 + r_lo][col1] = (32 + r_lo < nb) ? -d1 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col0] = (32 + r_hi < nb) ? -d2 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col1] = (32 + r_hi < nb) ? -d3 : 0.0f;
        }
    }
    __syncthreads();

    // Compact FP32 s_T -> BF16 sm.mm.s_Tbf (via sm.mm.s_x so offset-16896 copy is race-free).
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_x[r][c2]) =
            __floats2bfloat162_rn(sm.inv.s_T[r][c2], sm.inv.s_T[r][c2 + 1]);
    }
    __syncthreads();
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_Tbf[r][c2]) =
            *reinterpret_cast<const __nv_bfloat162*>(&sm.mm.s_x[r][c2]);
    }
    __syncthreads();

    // 6. WY Factors: W_chunk = T @ K_be (pass=0), U_tilde = T @ (beta * V) (pass=1).
    for (int pass = 0; pass < 2; ++pass) {
        for (int dh = 0; dh < 2; ++dh) {
            for (int t = wid; t < 64; t += 4) {
                if (pass == 0) {
                    const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162*>(
                        W_chunk + (head_tok_off + t) * 128u + dh * 64)[lane];
                    sm.mm.s_x[lane * 2 + 0][t] = v2.x;
                    sm.mm.s_x[lane * 2 + 1][t] = v2.y;
                } else if (t < nb) {
                    const float* vrow = qkv + static_cast<size_t>(b0 + t) * qkv_stride
                                      + 2u * key_dim + static_cast<size_t>(vh) * 128u + dh * 64;
                    const float bt = s_beta[t];
                    const float2 vf = *reinterpret_cast<const float2*>(vrow + lane * 2);
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(vf.x * bt);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(vf.y * bt);
                } else {
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(0.0f);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            const int r0 = wid * 16;
            const int r_lo = r0 + grp;
            const int r_hi = r0 + grp + 8;
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                const int d0 = nc * 8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int ko = ki * 16;
                    if (ko > r0 + 15) break;
                    const uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + t4 * 2]);
                    const uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + t4 * 2]);
                    const uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + t4 * 2]);
                    const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(a0, a1, a2, a3, ta0, ta1, ta2, ta3, xb0, xb1);
                }
                const int col = dh * 64 + d0 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_lo) * 128u + col) =
                    __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_hi) * 128u + col) =
                    __floats2bfloat162_rn(a2, a3);
            }
            __syncthreads();
        }
    }
}

// Stage 2: V_TILE=32 WY State Carry & Output.
// Grid: dim3(h_v, 4), Block: 256 (8 warps = 2 V-halves of 16 dims x 4 warps).
// SMEM: 8,448 + 4,224 + 16,896 = 29,568 B (28.9 KiB <= 48 KiB; 3 CTAs/SM on RTX 5060).
__global__ __launch_bounds__(256, 3) void gdn_wy_state_and_out_kernel(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    float* __restrict__ state,          // [h_v, K=128, V=128] (Extensa layout!)
    float* __restrict__ out,            // [batch, h_v * 128] FP32 (optional; nullptr for state-only)
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t h_v,
    bool write_state
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];   //  8,448 B
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];   //  4,224 B
    union {
        alignas(16) __nv_bfloat16 s_Kt[128][66];            // 16,896 B
        alignas(16) float         s_trans[128][33];         // 16,896 B (coalesced [K,V] <-> [V,K] transpose)
    } __shared__ u_kt;

    if (n_chunks == 0u) return;

    const uint32_t vh = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int vh_loc = wid >> 2;  // 0..1
    const int wid4 = wid & 3;     // 0..3
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int v_tile_base = static_cast<int>(blockIdx.y) * 32;
    const int v0 = v_tile_base + vh_loc * 16;
    const int v_lo_loc = vh_loc * 16 + grp;
    const int v_hi_loc = v_lo_loc + 8;

    // 1. Coalesced load of Extensa state[vh, K=0..127, V=v_tile_base..v_tile_base+31] -> transposed S[4][4]
    float* head_state = state + static_cast<size_t>(vh) * 128u * 128u + v_tile_base;
#pragma unroll
    for (int k = wid; k < 128; k += 8) {
        u_kt.s_trans[k][lane] = head_state[static_cast<size_t>(k) * 128u + lane];
    }
    __syncthreads();

    float S[4][4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int kc = wid4 * 32 + kt * 8 + t4 * 2;
        S[kt][0] = u_kt.s_trans[kc][v_lo_loc];
        S[kt][1] = u_kt.s_trans[kc + 1][v_lo_loc];
        S[kt][2] = u_kt.s_trans[kc][v_hi_loc];
        S[kt][3] = u_kt.s_trans[kc + 1][v_hi_loc];
    }
    __syncthreads();

    const size_t head_tok_base = static_cast<size_t>(vh) * c_pad;
    const int r0 = wid4 * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r0 + grp + 8;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t b0 = ch * 64u;
        const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

        // Stage BF16 copy of S[V_half=16, K=128] into s_S and cooperatively preload K_scaled^T[128, 64].
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][kc]) = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        for (int t = wid; t < 64; t += 8) {
            const uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128u)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            u_kt.s_Kt[lane * 4 + 0][t] = kp[0];
            u_kt.s_Kt[lane * 4 + 1][t] = kp[1];
            u_kt.s_Kt[lane * 4 + 2][t] = kp[2];
            u_kt.s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        // U = U_tilde - W_chunk @ S^T -> store transposed into s_Ut[vh_loc][16][66].
        {
            const __nv_bfloat16* w_lo = W_chunk + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* w_hi = W_chunk + (head_tok_base + b0 + r_hi) * 128u;
            float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128u + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128u + v0;
            const float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2));
            const float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2));
            const float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2));
            const float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2));
            const float mlo = (r_lo < nb) ? 1.0f : 0.0f;
            const float mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[vh_loc][t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        // O = Q_scaled @ S^T + M_qk @ U -> write FP32 out[batch, h_v * 128].
        if (out != nullptr) {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128u;
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* m_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
            const __nv_bfloat16* m_lo = m_base + r_lo * 64;
            const __nv_bfloat16* m_hi = m_base + r_hi * 64;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int to = ti * 16;
                if (to > r0 + 15) break;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(m_lo + to + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(m_hi + to + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(m_lo + to + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(m_hi + to + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                float* out_lo = out + (static_cast<size_t>(b0 + r_lo) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_lo + t4 * 2) = make_float2(o0[0], o0[1]);
                *reinterpret_cast<float2*>(out_lo + 8 + t4 * 2) = make_float2(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                float* out_hi = out + (static_cast<size_t>(b0 + r_hi) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_hi + t4 * 2) = make_float2(o0[2], o0[3]);
                *reinterpret_cast<float2*>(out_hi + 8 + t4 * 2) = make_float2(o1[2], o1[3]);
            }
        }

        // S = G_last * S + U^T @ K_scaled (FP32 accumulation in registers!).
        const float gl = G_last[static_cast<size_t>(vh) * n_chunks + ch];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] *= gl;
            S[kt][1] *= gl;
            S[kt][2] *= gl;
            S[kt][3] *= gl;
        }
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int to = ti * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kr = wid4 * 32 + kt * 8 + grp;
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0m, b1m);
            }
        }
        __syncthreads();
    }

    // 2. Transpose final FP32 S[4][4] back to Extensa's [h_v, K=128, V=128] with 100% coalesced stores.
    if (write_state) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            u_kt.s_trans[kc][v_lo_loc] = S[kt][0];
            u_kt.s_trans[kc + 1][v_lo_loc] = S[kt][1];
            u_kt.s_trans[kc][v_hi_loc] = S[kt][2];
            u_kt.s_trans[kc + 1][v_hi_loc] = S[kt][3];
        }
        __syncthreads();
#pragma unroll
        for (int k = wid; k < 128; k += 8) {
            head_state[static_cast<size_t>(k) * 128u + lane] = u_kt.s_trans[k][lane];
        }
    }
}



}  // namespace

bool gdn_conv_silu(float* hist_dev, const float* qkv_in_dev, const float* conv_w_dev,
                   float* qkv_out_dev, uint32_t channels, void* stream, std::string& err) {
    gdn_conv_silu_kernel<<<(channels + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, channels);
    return check_launch("gdn_conv_silu", err);
}

bool gdn_conv_silu_window(float* hist_dev,
                          const float* qkv_in_dev,
                          const float* conv_w_dev,
                          float* qkv_out_dev,
                          uint32_t batch,
                          uint32_t channels,
                          uint8_t* snap_base_dev,
                          uint64_t snap_stride_bytes,
                          uint64_t conv_small_off_bytes,
                          void* stream,
                          std::string& err,
                          bool write_hist,
                          uint32_t branch_split) {
    if (batch == 0) return true;
    return pdl_launch("gdn_conv_silu_window", err, gdn_conv_silu_window_kernel,
                      dim3((channels + 255u) / 256u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels,
                      snap_base_dev, snap_stride_bytes, conv_small_off_bytes, write_hist, branch_split);
}

bool gdn_conv_silu_prefill_par(float* hist_dev,
                               const float* qkv_in_dev,
                               const float* conv_w_dev,
                               float* qkv_out_dev,
                               uint32_t batch,
                               uint32_t channels,
                               void* stream,
                               std::string& err,
                               bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    if (qkv_in_dev == qkv_out_dev) {
        return gdn_conv_silu_window(hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev,
                                    batch, channels, nullptr, 0, 0, stream, err, write_hist, 0u);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<false><<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<false><<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail", err)) return false;
    }
    return true;
}

bool gdn_conv_silu_prefill_par_bf16in(float* hist_dev,
                                      const uint16_t* qkv_in_bf16_dev,
                                      const float* conv_w_dev,
                                      float* qkv_out_dev,
                                      uint32_t batch,
                                      uint32_t channels,
                                      void* stream,
                                      std::string& err,
                                      bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    EXTENSA_ASSERT(static_cast<const void*>(qkv_in_bf16_dev) != static_cast<const void*>(qkv_out_dev));
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<true><<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_bf16_dev, conv_w_dev, qkv_out_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par_bf16in", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<true><<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_bf16_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail_bf16in", err)) return false;
    }
    return true;
}

bool gdn_commit_conv_hist_all_layers(float* hist_base_dev,
                                     uint64_t hist_layer_stride_floats,
                                     const float* verify_conv_in_dev,
                                     uint32_t num_gdn_layers,
                                     uint32_t max_window,
                                     uint32_t accepted,
                                     uint32_t channels,
                                     void* stream,
                                     std::string& err,
                                     uint32_t branch_b_start) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid((channels + 255u) / 256u, num_gdn_layers);
    gdn_commit_conv_hist_all_layers_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_base_dev, hist_layer_stride_floats, verify_conv_in_dev, max_window, accepted, channels, branch_b_start);
    return check_launch("gdn_commit_conv_hist_all_layers", err);
}

bool gdn_preprocess(float* q_dev, float* k_dev, const float* alpha_dev, const float* beta_in_dev,
                    const float* dt_bias_dev, const float* a_negexp_dev, float* gate_out_dev,
                    float* beta_out_dev, uint32_t h_k, uint32_t h_v, uint32_t head_dim,
                    float eps, void* stream, std::string& err) {
    gdn_preprocess_kernel<<<2u * h_k + 1u, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        q_dev, k_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        gate_out_dev, beta_out_dev, h_k, h_v, head_dim, eps);
    return check_launch("gdn_preprocess", err);
}

bool gdn_preprocess_window(float* qkv_dev,
                           const float* alpha_dev,
                           const float* beta_in_dev,
                           const float* dt_bias_dev,
                           const float* a_negexp_dev,
                           float* gate_out_dev,
                           float* beta_out_dev,
                           uint32_t batch,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           uint32_t head_dim,
                           float eps,
                           void* stream,
                           std::string& err) {
    if (batch == 0) return true;
    return pdl_launch("gdn_preprocess_window", err, gdn_preprocess_window_kernel,
                      dim3(2u * h_k + 1u, batch), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                      qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev, gate_out_dev, beta_out_dev,
                      qkv_stride, key_dim, h_k, h_v, head_dim, eps);
}

bool gdn_recurrent_step(float* state_dev, const float* q_dev, const float* k_dev, const float* v_dev,
                        const float* gate_dev, const float* beta_dev, float* attn_out_dev,
                        uint32_t h_k, uint32_t h_v, void* stream, std::string& err) {
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    gdn_recurrent_step_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, q_dev, k_dev, v_dev, gate_dev, beta_dev, attn_out_dev, h_v / h_k);
    return check_launch("gdn_recurrent_step", err);
}

bool gdn_recurrent_window(float* state_dev,
                          const float* qkv_dev,
                          const float* gate_dev,
                          const float* beta_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          const float* z_dev,
                          const float* gamma_dev,
                          float eps,
                          bool write_state,
                          float* raw_out_scratch_dev,
                          uint32_t branch_split) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (raw_out_scratch_dev != nullptr && out_dev != nullptr) {
        const bool fuse_norm_gate = (z_dev != nullptr && gamma_dev != nullptr);
        float* raw_dst = fuse_norm_gate ? raw_out_scratch_dev : out_dev;
        if (branch_split > 0u) {
            if (!pdl_launch("gdn_recurrent_window_4cta", err, gdn_recurrent_window_4cta_kernel<true>,
                            dim3(4u * h_v), dim3(32u, 4u), 0, cs,
                            state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                            batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split)) {
                return false;
            }
        } else {
            if (!pdl_launch("gdn_recurrent_window_4cta", err, gdn_recurrent_window_4cta_kernel<false>,
                            dim3(4u * h_v), dim3(32u, 4u), 0, cs,
                            state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                            batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, 0u)) {
                return false;
            }
        }
        if (fuse_norm_gate) {
            return pdl_launch("gdn_out_norm_gate_4cta", err, gdn_out_norm_gate_kernel,
                              dim3(h_v, batch), dim3(128u), 0, cs,
                              raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps);
        }
        return true;
    }
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    return pdl_launch("gdn_recurrent_window", err, gdn_recurrent_window_kernel,
                      grid, block, 0, cs,
                      state_dev, qkv_dev, gate_dev, beta_dev, out_dev, z_dev, gamma_dev, eps,
                      batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state);
}

bool gdn_commit_all_layers(float* state_base_dev,
                           uint64_t state_layer_stride_floats,
                           const float* verify_qkv_dev,
                           const float* verify_gate_dev,
                           const float* verify_beta_dev,
                           uint32_t num_gdn_layers,
                           uint32_t max_window,
                           uint32_t accepted,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           void* stream,
                           std::string& err,
                           uint32_t branch_b_start) {
    if (accepted == 0 || num_gdn_layers == 0) return true;
    const dim3 grid(4u * h_v, num_gdn_layers);
    const dim3 block(32u, 4u);
    gdn_commit_all_layers_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_dev, state_layer_stride_floats, verify_qkv_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, branch_b_start);
    return check_launch("gdn_commit_all_layers", err);
}

bool gdn_out_norm_gate(const float* attn_dev, const float* z_dev, const float* gamma_dev,
                       float* out_dev, uint32_t h_v, uint32_t head_dim, float eps,
                       void* stream, std::string& err, uint32_t batch) {
    return pdl_launch("gdn_out_norm_gate", err, gdn_out_norm_gate_kernel,
                      dim3(h_v, batch), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                      attn_dev, z_dev, gamma_dev, out_dev, h_v, head_dim, eps);
}

bool gdn_out_norm_gate_to_fp8(const float* attn_dev,
                              const float* z_dev,
                              const float* gamma_dev,
                              uint8_t* dst_fp8_dev,
                              float* dst_scales_dev,
                              uint32_t h_v,
                              uint32_t head_dim,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch) {
    if (batch == 0u || h_v == 0u) return true;
    EXTENSA_ASSERT(head_dim == 128u);
    EXTENSA_ASSERT(h_v <= 32u);
    EXTENSA_ASSERT(attn_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    EXTENSA_ASSERT(dst_fp8_dev != nullptr && dst_scales_dev != nullptr);
    return pdl_launch("gdn_out_norm_gate_to_fp8", err, gdn_out_norm_gate_to_fp8_kernel<false>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      attn_dev, static_cast<const void*>(z_dev), gamma_dev, dst_fp8_dev, dst_scales_dev, h_v, eps);
}

bool gdn_out_norm_gate_bf16z_to_fp8(const float* attn_dev,
                                    const uint16_t* z_bf16_dev,
                                    const float* gamma_dev,
                                    uint8_t* dst_fp8_dev,
                                    float* dst_scales_dev,
                                    uint32_t h_v,
                                    uint32_t head_dim,
                                    float eps,
                                    void* stream,
                                    std::string& err,
                                    uint32_t batch) {
    if (batch == 0u || h_v == 0u) return true;
    EXTENSA_ASSERT(head_dim == 128u);
    EXTENSA_ASSERT(h_v <= 32u);
    EXTENSA_ASSERT(attn_dev != nullptr && z_bf16_dev != nullptr && gamma_dev != nullptr);
    EXTENSA_ASSERT(dst_fp8_dev != nullptr && dst_scales_dev != nullptr);
    return pdl_launch("gdn_out_norm_gate_bf16z_to_fp8", err, gdn_out_norm_gate_to_fp8_kernel<true>,
                      dim3(batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      attn_dev, static_cast<const void*>(z_bf16_dev), gamma_dev, dst_fp8_dev, dst_scales_dev, h_v, eps);
}

uint64_t gdn_wy_prefill_scratch_bytes(uint32_t batch, uint32_t h_v) {
    return GdnWyScratchLayout::compute(batch, h_v).total_bytes;
}

bool gdn_wy_prep(const float* qkv_dev,
                 const float* alpha_dev,
                 const float* beta_in_dev,
                 const float* dt_bias_dev,
                 const float* a_negexp_dev,
                 void* scratch_dev,
                 uint32_t batch,
                 uint32_t qkv_stride,
                 uint32_t key_dim,
                 uint32_t h_k,
                 uint32_t h_v,
                 float eps,
                 void* stream,
                 std::string& err) {
    if (batch == 0u || h_v == 0u) return true;
    if (h_k == 0u || (h_v % h_k) != 0u) {
        err = "gdn_wy_prep: invalid h_k/h_v ratio";
        return false;
    }
    if ((qkv_stride & 3u) != 0u || (key_dim & 3u) != 0u) {
        err = "gdn_wy_prep: qkv_stride and key_dim must be multiples of 4";
        return false;
    }
    if (scratch_dev == nullptr) {
        err = "gdn_wy_prep: null scratch_dev";
        return false;
    }
    const auto L = GdnWyScratchLayout::compute(batch, h_v);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* W_chunk = reinterpret_cast<__nv_bfloat16*>(base + L.off_W);
    auto* U_tilde = reinterpret_cast<__nv_bfloat16*>(base + L.off_U);
    auto* Q_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_Q);
    auto* K_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_K);
    auto* M_qk = reinterpret_cast<__nv_bfloat16*>(base + L.off_M);
    auto* G_last = reinterpret_cast<float*>(base + L.off_G);
    auto cs = static_cast<cudaStream_t>(stream);
    static bool prep_carveout_set = false;
    if (!prep_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_prep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        prep_carveout_set = true;
    }
    gdn_wy_prep_kernel<<<dim3(h_v, L.n_chunks), 128u, 0, cs>>>(
        qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
        batch, L.c_pad, L.n_chunks, qkv_stride, key_dim, h_v, h_v / h_k, eps);
    return check_launch("gdn_wy_prep", err);
}

bool gdn_wy_state_and_out(float* state_dev,
                          const void* scratch_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          bool write_state) {
    if (batch == 0u || h_v == 0u) return true;
    if (scratch_dev == nullptr) {
        err = "gdn_wy_state_and_out: null scratch_dev";
        return false;
    }
    const auto L = GdnWyScratchLayout::compute(batch, h_v);
    const auto* base = static_cast<const uint8_t*>(scratch_dev);
    const auto* W_chunk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_W);
    const auto* U_tilde = reinterpret_cast<const __nv_bfloat16*>(base + L.off_U);
    const auto* Q_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_Q);
    const auto* K_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_K);
    const auto* M_qk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_M);
    const auto* G_last = reinterpret_cast<const float*>(base + L.off_G);
    auto cs = static_cast<cudaStream_t>(stream);
    static bool so_carveout_set = false;
    if (!so_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_state_and_out_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        so_carveout_set = true;
    }
    gdn_wy_state_and_out_kernel<<<dim3(h_v, 4u), 256u, 0, cs>>>(
        W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
        state_dev, out_dev, batch, L.c_pad, L.n_chunks, h_v, write_state);
    return check_launch("gdn_wy_state_and_out", err);
}

bool gdn_wy_prefill(float* state_dev,
                    const float* qkv_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* out_dev,
                    void* scratch_dev,
                    uint32_t batch,
                    uint32_t qkv_stride,
                    uint32_t key_dim,
                    uint32_t h_k,
                    uint32_t h_v,
                    void* stream,
                    std::string& err,
                    const float* z_dev,
                    const float* gamma_dev,
                    float eps,
                    bool write_state,
                    float* raw_out_scratch_dev) {
    if (batch == 0u || h_v == 0u) return true;
    if (!gdn_wy_prep(qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
                     scratch_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err)) {
        return false;
    }
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_wy_prefill: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    if (!gdn_wy_state_and_out(state_dev, scratch_dev, raw_dst, batch, h_v, stream, err, write_state)) {
        return false;
    }
    if (apply_norm_gate) {
        return gdn_out_norm_gate(raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps, stream, err, batch);
    }
    return true;
}



}  // namespace extensa::models::qwen4_moe::kernels
