#include "ops_common.cuh"

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {


__global__ void replicate_embed_kernel(const uint16_t* __restrict__ emb_bf16,
                                       float* __restrict__ R,
                                       uint32_t hidden,
                                       uint32_t hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d >= hidden) return;
    const float v = bf16_to_f32(emb_bf16[static_cast<size_t>(b) * hidden + d]);
    float* Rb = R + static_cast<size_t>(b) * hc * hidden;
    for (uint32_t c = 0; c < hc; ++c) {
        Rb[static_cast<size_t>(c) * hidden + d] = v;
    }
}

// 1 block of 256 threads per (stream c = blockIdx.x, token b = blockIdx.y).
// Fast register-cached float4 path for hidden==2048 reads R ONCE (2x less bandwidth) and optionally emits BF16 in-register!
__global__ void rmsnorm_per_stream_kernel(const float* __restrict__ in,
                                          const float* __restrict__ gamma,
                                          float* __restrict__ out,
                                          uint16_t* __restrict__ out_bf16,
                                          uint32_t hidden,
                                          uint32_t hc,
                                          float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t io_base = (static_cast<size_t>(b) * hc + c) * hidden;
    pdl_wait();

    if (hidden == 2048u) {
        const uint32_t d0 = tid * 4u;
        const uint32_t d1 = d0 + 1024u;
        const float4 x0 = *reinterpret_cast<const float4*>(in + io_base + d0);
        const float4 x1 = *reinterpret_cast<const float4*>(in + io_base + d1);
        float sum_sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w +
                       x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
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
        const float4 g0 = *reinterpret_cast<const float4*>(gamma + gamma_base + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(gamma + gamma_base + d1);
        const float4 y0 = make_float4(x0.x * sc * g0.x, x0.y * sc * g0.y, x0.z * sc * g0.z, x0.w * sc * g0.w);
        const float4 y1 = make_float4(x1.x * sc * g1.x, x1.y * sc * g1.y, x1.z * sc * g1.z, x1.w * sc * g1.w);
        *reinterpret_cast<float4*>(out + io_base + d0) = y0;
        *reinterpret_cast<float4*>(out + io_base + d1) = y1;
        if (out_bf16 != nullptr) {
            const __nv_bfloat162 b00 = __floats2bfloat162_rn(y0.x, y0.y);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(y0.z, y0.w);
            const __nv_bfloat162 b10 = __floats2bfloat162_rn(y1.x, y1.y);
            const __nv_bfloat162 b11 = __floats2bfloat162_rn(y1.z, y1.w);
            *reinterpret_cast<uint2*>(out_bf16 + io_base + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
            *reinterpret_cast<uint2*>(out_bf16 + io_base + d1) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b10), *reinterpret_cast<const uint32_t*>(&b11));
        }
        pdl_trigger();
        return;
    }
    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float x = in[io_base + d];
        sum_sq += x * x;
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
        const float y = in[io_base + d] * sc * gamma[gamma_base + d];
        out[io_base + d] = y;
        if (out_bf16 != nullptr) {
            const __nv_bfloat16 bv = __float2bfloat16(y);
            out_bf16[io_base + d] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }
    pdl_trigger();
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

// Phase 7C: 1 CTA of 512 threads (4 streams x 128 threads) per token (hidden==2048, hc==4).
// Fuses optional post-residual R update + per-stream RMSNorm + L2-compact xn_bf16 + token-wide FP8-E4M3 quant
// + L2-resident block_inject[4, 8192] dot product in ONE single read of R (eliminates ~100 GB/8K prefill!).
template <bool kPostRes, bool kHasInject>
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
            const float4 rv = *reinterpret_cast<const float4*>(R + io_base + d_off[i]);
            const float4 bv = *reinterpret_cast<const float4*>(block_out + bo_base + d_off[i]);
            const float4 nv = make_float4(fmaf(bv.x, w, rv.x), fmaf(bv.y, w, rv.y),
                                          fmaf(bv.z, w, rv.z), fmaf(bv.w, w, rv.w));
            *reinterpret_cast<float4*>(R + io_base + d_off[i]) = nv;
            y[i] = nv;
            sum_sq = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, sum_sq))));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 rv = *reinterpret_cast<const float4*>(R + io_base + d_off[i]);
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

    amax = warp_max(amax);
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
        m = warp_max(m);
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
__global__ void gr_post_residual_rmsnorm_kernel(float* __restrict__ R,
                                                const float* __restrict__ block_out,
                                                const float* __restrict__ inject,
                                                const float* __restrict__ next_gamma,
                                                float* __restrict__ xn_out,
                                                uint16_t* __restrict__ xn_bf16_out,
                                                uint32_t hidden,
                                                uint32_t hc,
                                                float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t r_base = (static_cast<size_t>(b) * hc + c) * hidden;
    const size_t bo_base = static_cast<size_t>(b) * hidden;
    pdl_wait();
    const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));

    if (hidden == 2048u) {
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
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0u) inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float sc = inv_rms;
        const float4 g0 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d1);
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
        pdl_trigger();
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
    pdl_trigger();
}

__global__ void ple_dequant_fp8_kernel(const uint8_t* __restrict__ raw,
                                       float scale,
                                       float* __restrict__ out,
                                       uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fp8_e4m3_to_f32(raw[i]) * scale;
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
}

__global__ void ple_dilated_conv_residual_gated_window_kernel(float* __restrict__ hist,
                                                              const float* __restrict__ norm,
                                                              const float* __restrict__ conv_w,
                                                              const float* __restrict__ val,
                                                              const float* __restrict__ gate_scalars,
                                                              float* __restrict__ R,
                                                              uint32_t hidden,
                                                              uint32_t hc,
                                                              uint32_t batch,
                                                              bool write_hist) {
    const uint32_t hc_dim = hidden * hc;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const uint32_t stream_c = c / hidden;
    const uint32_t d = c - stream_c * hidden;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < batch; ++t) {
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        const float g = gate_scalars[static_cast<size_t>(t) * hc + stream_c];
        const float gated_v = val[static_cast<size_t>(t) * hidden + d] * g;
        R[idx] += gated_v + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
    }
    if (write_hist) {
        h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    }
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
                                                        uint32_t branch_split) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f, f8 = 0.0f;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == branch_split) {
                r0 = f0; r1 = f1; r2 = f2; r3 = f3; r4 = f4; r5 = f5; r6 = f6; r7 = f7; r8 = f8;
            }
        }
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        R[idx] += gated[idx] + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == 0u) {
                f0 = r0; f1 = r1; f2 = r2; f3 = r3; f4 = r4; f5 = r5; f6 = r6; f7 = r7; f8 = r8;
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
                                              uint32_t branch_b_start) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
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

// 1 warp (32 threads) per token b = blockIdx.x, 256 experts -> 8 experts per lane, order-key top-8 + renormalize (SPEC-09 C6).
__global__ void moe_router_top8_kernel(const float* __restrict__ logits,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ weights) {
    const uint32_t b = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(b) * 256u;
    int32_t* id_out = ids + static_cast<size_t>(b) * 8u;
    float* w_out = weights + static_cast<size_t>(b) * 8u;
    const uint32_t lane = threadIdx.x;
    float vals[8];
    float mx = -FLT_MAX;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] = lr[lane + i * 32u];
        mx = fmaxf(mx, vals[i]);
    }
    mx = warp_max(mx);

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] = expf(vals[i] - mx);
        sum += vals[i];
    }
    const float inv_sum = 1.0f / warp_sum(sum);
    uint64_t keys[8];
    uint64_t lane_best = 0ull;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] *= inv_sum;
        if (isnan(vals[i])) vals[i] = -FLT_MAX;
        keys[i] = f32_id_order_key(vals[i], lane + i * 32u);
        if (keys[i] > lane_best) lane_best = keys[i];
    }

    float sel_w = 0.0f;
    float sel_sum = 0.0f;
    for (uint32_t rank = 0; rank < 8u; ++rank) {
        uint64_t best_k = lane_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
            if (ok > best_k) best_k = ok;
        }
        const int32_t best_id = order_key_to_id(best_k);
        const float best_v = order_key_to_f32(best_k);
        if ((best_id & 31) == static_cast<int32_t>(lane)) {
            keys[best_id >> 5] = 0ull;
            // Only the winning lane recomputes its local max!
            lane_best = keys[0];
#pragma unroll
            for (uint32_t i = 1; i < 8u; ++i) {
                if (keys[i] > lane_best) lane_best = keys[i];
            }
            id_out[rank] = best_id;
            sel_sum += best_v;
        }
        if (rank == lane) sel_w = best_v;
    }
    sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
    if (lane < 8u) {
        w_out[lane] = sel_w / sel_sum;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g * sigmoidf(g)) * up[i];
    }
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

// Single-block parallel argmax over vocab logits (256 threads).
__global__ void argmax_f32_kernel(const float* __restrict__ logits, uint32_t n, int32_t* __restrict__ out_idx) {
    const uint32_t tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if ((tid & 31u) == 0) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *out_idx = fi;
    }
}

// SPEC-09 C3: Multi-CTA Batched Argmax (64 tiles/row across all SMs, ~25 us for 8 x 248,320!)
constexpr uint32_t kArgmaxTiles = 64u;

__global__ void argmax_batch_stage1_kernel(const float* __restrict__ logits,
                                           uint32_t vocab,
                                           uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t best_k = 0ull;
    for (uint32_t i = i0 + tid; i < i1; i += 256u) {
        const uint64_t k = f32_id_order_key(lr[i], i);
        if (k > best_k) best_k = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
        if (ok > best_k) best_k = ok;
    }
    __shared__ uint64_t s_k[8];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = best_k;
    __syncthreads();
    if (tid == 0u) {
        uint64_t fk = s_k[0];
        for (int w = 1; w < 8; ++w) {
            if (s_k[w] > fk) fk = s_k[w];
        }
        partials[static_cast<size_t>(row) * kArgmaxTiles + tile] = fk;
    }
}

__global__ void argmax_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                           int32_t* __restrict__ out_ids) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..63
    uint64_t k = partials[static_cast<size_t>(row) * kArgmaxTiles + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, k, off, 32);
        if (ok > k) k = ok;
    }
    __shared__ uint64_t s_k[2];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = k;
    __syncthreads();
    if (tid == 0u) {
        const uint64_t fk = (s_k[1] > s_k[0]) ? s_k[1] : s_k[0];
        out_ids[row] = order_key_to_id(fk);
    }
}

// SPEC-09 B: Warp-bitonic ballot-filtered top-64 extraction (64 tiles/row -> 4 KB D2H instead of 8 MB!).
__device__ __forceinline__ uint64_t warp_bitonic_merge32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off, 32);
        const bool upper = (lane & static_cast<uint32_t>(off)) != 0u;
        v = upper ? min(v, o) : max(v, o);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_bitonic_sort32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t size = 2u; size <= 32u; size <<= 1) {
        const bool dir_asc = (lane & size) != 0u;  // alternating directions for bitonic build
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride), 32);
            const bool upper = (lane & stride) != 0u;
            const bool take_max = (size == 32u) ? !upper : (dir_asc ? upper : !upper);
            v = take_max ? max(v, o) : min(v, o);
        }
    }
    return v;
}

// Merge sorted descending 64-element list (a[0..31], b[32..63]) with sorted descending 32-element list c.
__device__ __forceinline__ void warp_merge_top64_with_32(uint64_t& a, uint64_t& b, uint64_t c_sorted, uint32_t lane) {
    // 1. Merge b (32..63) with c_sorted -> keep top-32 as b_new
    const uint64_t c_rev = __shfl_xor_sync(0xffffffffu, c_sorted, 31, 32);
    uint64_t b_new = warp_bitonic_merge32_desc(max(b, c_rev), lane);
    // 2. Merge a (0..31) with b_new -> hi (new 0..31) and lo (new 32..63)
    const uint64_t b_rev = __shfl_xor_sync(0xffffffffu, b_new, 31, 32);
    const uint64_t hi = max(a, b_rev);
    const uint64_t lo = min(a, b_rev);
    a = warp_bitonic_merge32_desc(hi, lane);
    b = warp_bitonic_merge32_desc(lo, lane);
}

__global__ void topk_batch_stage1_kernel(const float* __restrict__ logits,
                                         uint32_t vocab,
                                         uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t top_a = 0ull;
    uint64_t top_b = 0ull;

    for (uint32_t base = i0 + wid * 32u; base < i1; base += 256u) {
        const uint32_t idx = base + lane;
        const uint64_t k = (idx < i1) ? f32_id_order_key(lr[idx], idx) : 0ull;
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, k > thr)) {
            const uint64_t c_sorted = warp_bitonic_sort32_desc(k, lane);
            warp_merge_top64_with_32(top_a, top_b, c_sorted, lane);
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        uint64_t* dst = partials + (static_cast<size_t>(row) * kArgmaxTiles + tile) * 64u;
        dst[lane] = top_a;
        dst[32u + lane] = top_b;
    }
}

__global__ void topk_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                         uint32_t top_k,
                                         int32_t* __restrict__ out_ids,
                                         float* __restrict__ out_vals) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t* row_p = partials + static_cast<size_t>(row) * kArgmaxTiles * 64u;

    uint64_t top_a = row_p[wid * 64u + lane];
    uint64_t top_b = row_p[wid * 64u + 32u + lane];
    for (uint32_t t = wid + 8u; t < kArgmaxTiles; t += 8u) {
        const uint64_t ka = row_p[t * 64u + lane];
        const uint64_t kb = row_p[t * 64u + 32u + lane];
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, ka > thr)) {
            warp_merge_top64_with_32(top_a, top_b, ka, lane);
            if (__any_sync(0xffffffffu, kb > __shfl_sync(0xffffffffu, top_b, 31))) {
                warp_merge_top64_with_32(top_a, top_b, kb, lane);
            }
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        int32_t* id_dst = out_ids + static_cast<size_t>(row) * top_k;
        float* val_dst = out_vals + static_cast<size_t>(row) * top_k;
        if (lane < top_k) {
            id_dst[lane] = order_key_to_id(top_a);
            val_dst[lane] = order_key_to_f32(top_a);
        }
        if (32u + lane < top_k) {
            id_dst[32u + lane] = order_key_to_id(top_b);
            val_dst[32u + lane] = order_key_to_f32(top_b);
        }
    }
}

// SPEC-09 §3.2: Exact sequential-equivalent on-GPU repetition penalty across `batch` rows.
// Grid: (ceil(n_pen / 128), batch), Block: 128. Unique pen_ids guarantee zero write-write races.
__global__ void apply_repetition_penalty_batch_kernel(float* __restrict__ logits,
                                                      uint32_t vocab,
                                                      const int32_t* __restrict__ pen_ids,
                                                      const uint32_t* __restrict__ pen_counts,
                                                      uint32_t n_pen,
                                                      const int32_t* __restrict__ draft_ids,
                                                      uint32_t n_draft,
                                                      float rp) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (idx >= n_pen) return;
    const int32_t tok = pen_ids[idx];
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) return;
    uint32_t c = pen_counts[idx];
    if (draft_ids != nullptr && row > 0u) {
        const uint32_t lim = (row < n_draft) ? row : n_draft;
        for (uint32_t j = 0u; j < lim; ++j) {
            if (draft_ids[j] == tok) ++c;
        }
    }
    if (c == 0u) return;
    float* slot = logits + static_cast<size_t>(row) * vocab + static_cast<uint32_t>(tok);
    float x = *slot;
    for (uint32_t k = 0u; k < c; ++k) {
        x = (x > 0.0f) ? __fdiv_rn(x, rp) : __fmul_rn(x, rp);
    }
    *slot = x;
}

__global__ void test_philox_u01_kernel(uint64_t seed,
                                       const uint32_t* __restrict__ pos,
                                       const uint32_t* __restrict__ purpose,
                                       uint32_t count,
                                       float* __restrict__ out_u01) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out_u01[idx] = ops::philox_u01(seed, pos[idx], purpose[idx]);
}

__device__ __forceinline__ double lookup_q_sum_dev(const DraftPosDist* __restrict__ draft_dists,
                                                   const int32_t* __restrict__ draft_ids,
                                                   bool has_stoch_draft,
                                                   uint32_t r,
                                                   int32_t tok_id) {
    if (!has_stoch_draft) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    const DraftPosDist& qd = draft_dists[r];
    double s = 0.0;
    const uint32_t cnt = min(qd.count, DraftPosDist::kMaxK);
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (qd.ids[i] == tok_id) s += static_cast<double>(qd.probs[i]);
    }
    return s;
}

__global__ void verify_accept_stochastic_kernel(const int32_t* __restrict__ tk_ids,
                                                const float* __restrict__ tk_vals,
                                                uint32_t V,
                                                uint32_t eff_k,
                                                const int32_t* __restrict__ draft_ids,
                                                const DraftPosDist* __restrict__ draft_dists,
                                                bool has_stoch_draft,
                                                bool use_block_verify,
                                                float temperature,
                                                float top_p,
                                                uint64_t seed,
                                                int32_t base_pos,
                                                int32_t eos_id,
                                                int32_t eot_id,
                                                VerifyAcceptResult* __restrict__ out_res) {
    constexpr uint32_t kMaxV = 16u;
    constexpr uint32_t kMaxK = 64u;
    __shared__ int32_t s_p_ids[kMaxV][kMaxK];
    __shared__ float s_p_probs[kMaxV][kMaxK];
    __shared__ uint32_t s_p_cnt[kMaxV];

    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7
    const uint32_t lane = tid & 31u;   // 0..31
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);

    // 1. All 8 warps build exact normalized target distributions p_0 .. p_{V-1} in parallel
    for (uint32_t r = wid; r < V; r += 8u) {
        if (lane == 0u) {
            const size_t base = static_cast<size_t>(r) * eff_k;
            const float ml = tk_vals[base];
            float sum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                s_p_ids[r][i] = tk_ids[base + i];
                const float ex = expf((tk_vals[base + i] - ml) * inv_t);
                s_p_probs[r][i] = ex;
                sum += ex;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
            for (uint32_t i = 0u; i < eff_k; ++i) s_p_probs[r][i] *= inv_sum;

            uint32_t cut = eff_k;
            if (top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += s_p_probs[r][i];
                    if (cum >= top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += s_p_probs[r][i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) s_p_probs[r][i] *= inv_n;
                }
            }
            s_p_cnt[r] = cut;
        }
    }
    __syncthreads();

    const uint32_t n_draft = (V > 0u) ? (V - 1u) : 0u;

    // 2. Warps 1..6 compute 6-grid counterfactual overlap at position 0 in parallel with Warp 0's accept/reject!
    if (wid >= 1u && wid <= 6u && lane == 0u) {
        static constexpr float kBetaGrid[6] = {0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.95f};
        const uint32_t m = wid - 1u;
        float ov = 0.0f;
        if (has_stoch_draft && n_draft > 0u && draft_dists != nullptr) {
            const DraftPosDist& q0 = draft_dists[0];
            const uint32_t rk = min(q0.raw_count, kMaxK);
            if (rk > 0u) {
                const float inv_dt = 1.0f / fmaxf(kBetaGrid[m] * temperature, 1e-4f);
                const float max_s = q0.raw_scores[0];
                float qp[kMaxK];
                float qsum = 0.0f;
                for (uint32_t i = 0u; i < rk; ++i) {
                    qp[i] = expf((q0.raw_scores[i] - max_s) * inv_dt);
                    qsum += qp[i];
                }
                const float inv_qs = (qsum > 0.0f) ? (1.0f / qsum) : (1.0f / static_cast<float>(rk));
                for (uint32_t i = 0u; i < rk; ++i) qp[i] *= inv_qs;
                uint32_t qcut = rk;
                if (top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t i = 0u; i < rk; ++i) {
                        cum += qp[i];
                        if (cum >= top_p) {
                            qcut = i + 1u;
                            break;
                        }
                    }
                    float nsum = 0.0f;
                    for (uint32_t i = 0u; i < qcut; ++i) nsum += qp[i];
                    if (nsum > 0.0f) {
                        const float inv_n = 1.0f / nsum;
                        for (uint32_t i = 0u; i < qcut; ++i) qp[i] *= inv_n;
                    }
                }
                const uint32_t pc = s_p_cnt[0];
                for (uint32_t i = 0u; i < pc; ++i) {
                    const int32_t pid = s_p_ids[0][i];
                    float qx = 0.0f;
                    for (uint32_t j = 0u; j < qcut; ++j) {
                        if (q0.raw_ids[j] == pid) qx += qp[j];
                    }
                    ov += fminf(s_p_probs[0][i], qx);
                }
            }
        }
        out_res->ov_grid[m] = ov;
    }

    // 3. Thread 0 runs exact Token-Level Leviathan-Chen OR Sun et al. Block Verification (in FP64 for zero drift)
    if (tid == 0u) {
        auto lookup_p = [&](uint32_t r, int32_t tok_id) -> double {
            const uint32_t pc = s_p_cnt[r];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_p_ids[r][i] == tok_id) return static_cast<double>(s_p_probs[r][i]);
            }
            return 0.0;
        };

        auto sample_from_p = [&](uint32_t r, uint32_t sample_pos, uint32_t purpose) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose));
            int32_t pick = s_p_ids[r][pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(s_p_probs[r][i]);
                if (draw <= 0.0) {
                    pick = s_p_ids[r][i];
                    break;
                }
            }
            return pick;
        };

        auto sample_residual = [&](uint32_t r, double rho_scale, int32_t fallback_tok, uint32_t sample_pos) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double rem = 0.0;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff > 0.0) rem += diff;
            }
            if (rem <= 0.0) return fallback_tok;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxCorrect)) * rem;
            int32_t chosen = fallback_tok;  // overwritten by last positive-mass token (Opus P2 #8)
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= diff;
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        uint32_t matched = 0u;
        int32_t bonus_tok = -1;

        if (n_draft == 0u) {
            bonus_tok = sample_from_p(0u, static_cast<uint32_t>(base_pos + 1), ops::kPhiloxBonus);
        } else if (use_block_verify && has_stoch_draft) {
            // Exact Block Verification (Sun et al., NeurIPS 2024, Algorithm 4)
            double rho[kMaxV + 1u];
            rho[0] = 1.0;
            for (uint32_t j = 0u; j < n_draft; ++j) {
                const int32_t d = draft_ids[j];
                const double pd = lookup_p(j, d);
                const double qd = lookup_q_sum_dev(draft_dists, draft_ids, true, j, d);
                rho[j + 1u] = (qd > 0.0) ? fmin(1.0, rho[j] * (pd / qd)) : 0.0;
            }

            bool resolved = false;
            // Full-block test i = n_draft
            const double u_full = static_cast<double>(
                ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(n_draft)),
                                ops::kPhiloxAccept, 1u));
            if (u_full < rho[n_draft]) {
                matched = n_draft;
                bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                          ops::kPhiloxBonus);
                resolved = true;
            }

            // Backward sub-block scan i = n_draft - 1 down to 1
            if (!resolved) {
                for (int i = static_cast<int>(n_draft) - 1; i >= 1; --i) {
                    const uint32_t iu = static_cast<uint32_t>(i);
                    const double ri = rho[iu];
                    if (ri <= 0.0) continue;
                    const uint32_t pc = s_p_cnt[iu];
                    double z = 0.0;
                    for (uint32_t k = 0u; k < pc; ++k) {
                        const double qx = lookup_q_sum_dev(draft_dists, draft_ids, true, iu, s_p_ids[iu][k]);
                        const double diff = ri * static_cast<double>(s_p_probs[iu][k]) - qx;
                        if (diff > 0.0) z += diff;
                    }
                    // Exact identity: Zbar = sum_y max(0, q(y) - rho_i * p(y)) = Z + (1 - rho_i)
                    const double zbar = z + (1.0 - ri);
                    const double u_i = static_cast<double>(
                        ops::philox_u01(seed, static_cast<uint32_t>(base_pos + i), ops::kPhiloxAccept, 1u));
                    if (z > 0.0 && (zbar <= 0.0 || u_i < (z / zbar))) {
                        matched = iu;
                        bonus_tok = sample_residual(iu, ri, draft_ids[iu],
                                                    static_cast<uint32_t>(base_pos + 1 + i));
                        resolved = true;
                        break;
                    }
                }
            }

            // Zero-match fallback i = 0
            if (!resolved) {
                matched = 0u;
                bonus_tok = sample_residual(0u, 1.0, draft_ids[0], static_cast<uint32_t>(base_pos + 1));
            }
        } else {
            // Exact Token-Level Leviathan-Chen rejection sampling
            for (uint32_t r = 0u; r < n_draft; ++r) {
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                const int32_t d = draft_ids[r];
                const double pd = lookup_p(r, d);
                const double qd = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, d);
                const double accept_prob = (qd > 0.0) ? fmin(1.0, pd / qd) : pd;
                if (static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxAccept)) < accept_prob) {
                    ++matched;
                } else {
                    bonus_tok = sample_residual(r, 1.0, d, sample_pos);
                    break;
                }
            }
            if (bonus_tok < 0) {
                bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                          ops::kPhiloxBonus);
            }
        }

        // Exact EOS/EOT stopping semantics (engine.cpp:2458-2471)
        uint32_t accepted = matched + 1u;
        uint32_t stopped_on_eos = 0u;
        for (uint32_t i = 0u; i < matched; ++i) {
            const int32_t dt = draft_ids[i];
            if (dt == eos_id || dt == eot_id) {
                accepted = i + 1u;
                stopped_on_eos = 1u;
                bonus_tok = -1;
                break;
            }
        }

        out_res->matched_drafts = matched;
        out_res->accepted = accepted;
        out_res->bonus_tok = bonus_tok;
        out_res->stopped_on_eos = stopped_on_eos;
        out_res->pos0_entropy = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr)
                                    ? draft_dists[0].entropy
                                    : 0.0f;
        out_res->has_ov_grid = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr &&
                                draft_dists[0].raw_count > 0u)
                                   ? 1u
                                   : 0u;
    }
}


// Stage 5B: 1-CTA x 256-thread device MoE GPU-hit planner (~2 us, zero host sync!).
// Thread e in [0..255] owns expert e, checks layer_expert_to_slot[e], counts its routed tokens in batch*8,
// and emits contiguous grouped metadata directly into VRAM for immediate indirect NVFP4 launch!
__global__ void __launch_bounds__(256)
moe_plan_route_batch_kernel(const int32_t* __restrict__ router_ids,
                            const float* __restrict__ router_weights,
                            const int32_t* __restrict__ layer_expert_to_slot,
                            const uint8_t* cache_base,
                            uint64_t slot_bytes,
                            uint32_t batch,
                            const uint8_t** __restrict__ out_unique_slots,
                            uint32_t* __restrict__ out_unique_off,
                            uint32_t* __restrict__ out_unique_cnt,
                            uint32_t* __restrict__ out_pair_tok,
                            float* __restrict__ out_pair_w,
                            uint32_t* __restrict__ out_num_unique_hits) {
    __shared__ int32_t s_ids[128];
    __shared__ float s_w[128];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t e = threadIdx.x;
    const uint32_t total_pairs = batch * 8u;
    if (e < total_pairs) {
        s_ids[e] = router_ids[e];
        s_w[e] = router_weights[e];
    }
    if (e == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }
    const int32_t slot = layer_expert_to_slot[e];
    __syncthreads();

    if (slot >= 0) {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < total_pairs; ++i) {
            if (s_ids[i] == static_cast<int32_t>(e)) ++cnt;
        }
        if (cnt > 0u) {
            const uint32_t u = atomicAdd(&s_num_u, 1u);
            uint32_t base = atomicAdd(&s_tot_p, cnt);
            out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
            out_unique_off[u] = base;
            out_unique_cnt[u] = cnt;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(e)) {
                    out_pair_tok[base] = i >> 3;
                    out_pair_w[base] = s_w[i];
                    ++base;
                }
            }
        }
    }
    __syncthreads();
    if (e == 0u) {
        *out_num_unique_hits = s_num_u;
    }
}



}  // namespace

bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev, float* R_dev, uint32_t hidden, uint32_t hc,
                                void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    replicate_embed_kernel<<<dim3((hidden + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_bf16_dev, R_dev, hidden, hc);
    return check_launch("replicate_embed", err);
}

bool rmsnorm_per_stream(const float* in_dev, const float* gamma_dev, float* out_dev,
                        uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch,
                        uint16_t* out_bf16_dev) {
    return pdl_launch("rmsnorm_per_stream", err, rmsnorm_per_stream_kernel,
                      dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      in_dev, gamma_dev, out_dev, out_bf16_dev, hidden, hc, eps);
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
                           uint32_t batch) {
    if (batch == 0u) return true;
    if (hidden != 2048u || hc != 4u) {
        err = "gr_rmsnorm_fp8_inject requires hidden==2048 and hc==4";
        return false;
    }
    const bool post_res = (block_out_dev != nullptr && prev_inject_dev != nullptr);
    const bool has_inj = (block_inject_bf16_dev != nullptr && next_inject_out_dev != nullptr);
    auto cs = static_cast<cudaStream_t>(stream);
    if (post_res && has_inj) {
        gr_rmsnorm_fp8_inject_kernel<true, true><<<batch, 512u, 0, cs>>>(
            R_dev, block_out_dev, prev_inject_dev, gamma_dev, xn_bf16_out_dev, x_fp8_out_dev, x_scales_out_dev,
            block_inject_bf16_dev, next_inject_out_dev, eps);
    } else if (post_res && !has_inj) {
        gr_rmsnorm_fp8_inject_kernel<true, false><<<batch, 512u, 0, cs>>>(
            R_dev, block_out_dev, prev_inject_dev, gamma_dev, xn_bf16_out_dev, x_fp8_out_dev, x_scales_out_dev,
            nullptr, nullptr, eps);
    } else if (!post_res && has_inj) {
        gr_rmsnorm_fp8_inject_kernel<false, true><<<batch, 512u, 0, cs>>>(
            R_dev, nullptr, nullptr, gamma_dev, xn_bf16_out_dev, x_fp8_out_dev, x_scales_out_dev,
            block_inject_bf16_dev, next_inject_out_dev, eps);
    } else {
        gr_rmsnorm_fp8_inject_kernel<false, false><<<batch, 512u, 0, cs>>>(
            R_dev, nullptr, nullptr, gamma_dev, xn_bf16_out_dev, x_fp8_out_dev, x_scales_out_dev,
            nullptr, nullptr, eps);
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
    return pdl_launch("gr_post_residual_rmsnorm", err, gr_post_residual_rmsnorm_kernel,
                      dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                      R_dev, block_out_dev, inject_dev, next_gamma_dev, xn_out_dev, xn_bf16_out_dev, hidden, hc, eps);
}

bool ple_dequant_fp8(const uint8_t* raw_fp8_dev, float weight_scale, float* out_f32_dev,
                     uint32_t count, void* stream, std::string& err) {
    ple_dequant_fp8_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        raw_fp8_dev, weight_scale, out_f32_dev, count);
    return check_launch("ple_dequant_fp8", err);
}

bool ple_gate_broadcast(const float* key_dev, const float* query_dev, const float* val_dev,
                        float* gated_dev, uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    ple_gate_broadcast_kernel<<<dim3(hc, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        key_dev, query_dev, val_dev, gated_dev, hidden, hc);
    return check_launch("ple_gate_broadcast", err);
}

bool ple_norm_gate_conv_norm(const float* key_raw_dev, const float* R_dev, const float* val_dev,
                             const float* norm_key_dev, const float* norm_query_dev, const float* norm_conv_dev,
                             float* norm_out_dev, float* gate_scalars_dev,
                             uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    ple_norm_gate_conv_norm_kernel<<<dim3(hc, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        key_raw_dev, R_dev, val_dev, norm_key_dev, norm_query_dev, norm_conv_dev,
        norm_out_dev, gate_scalars_dev, hidden, hc, eps);
    return check_launch("ple_norm_gate_conv_norm", err);
}

bool ple_dilated_conv_residual_gated_window(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                                            const float* val_dev, const float* gate_scalars_dev, float* R_dev,
                                            uint32_t hidden, uint32_t hc, uint32_t batch,
                                            void* stream, std::string& err, bool write_hist) {
    if (batch == 0u) return true;
    const uint32_t hc_dim = hidden * hc;
    ple_dilated_conv_residual_gated_window_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, norm_dev, conv_w_dev, val_dev, gate_scalars_dev, R_dev, hidden, hc, batch, write_hist);
    return check_launch("ple_dilated_conv_residual_gated_window", err);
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
                                      bool write_hist, uint32_t branch_split) {
    if (batch == 0u) return true;
    if (branch_split > 0u) {
        ple_dilated_conv_residual_window_kernel<true><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, branch_split);
    } else {
        ple_dilated_conv_residual_window_kernel<false><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, 0u);
    }
    return check_launch("ple_dilated_conv_residual_window", err);
}

bool ple_commit_hist_window(float* hist_dev, const float* verify_ple_norm_dev,
                            uint32_t accepted, uint32_t hc_dim, void* stream, std::string& err,
                            uint32_t branch_b_start) {
    if (accepted == 0u) return true;
    ple_commit_hist_window_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, verify_ple_norm_dev, accepted, hc_dim, branch_b_start);
    return check_launch("ple_commit_hist_window", err);
}


bool moe_router_top8(const float* logits_dev, int32_t* ids_dev, float* weights_dev,
                     void* stream, std::string& err, uint32_t batch) {
    moe_router_top8_kernel<<<batch, 32u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, ids_dev, weights_dev);
    return check_launch("moe_router_top8", err);
}

bool moe_plan_route_batch(const int32_t* router_ids_dev,
                          const float* router_weights_dev,
                          const int32_t* layer_expert_to_slot_dev,
                          const uint8_t* cache_base_dev,
                          uint64_t slot_bytes,
                          uint32_t batch,
                          const uint8_t** out_unique_slots_dev,
                          uint32_t* out_unique_off_dev,
                          uint32_t* out_unique_cnt_dev,
                          uint32_t* out_pair_tok_dev,
                          float* out_pair_w_dev,
                          uint32_t* out_num_unique_hits_dev,
                          void* stream,
                          std::string& err) {
    if (batch == 0u || batch > 16u) {
        err = "moe_plan_route_batch requires 1 <= batch <= 16";
        return false;
    }
    moe_plan_route_batch_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        router_ids_dev, router_weights_dev, layer_expert_to_slot_dev, cache_base_dev, slot_bytes, batch,
        out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev, out_pair_tok_dev, out_pair_w_dev,
        out_num_unique_hits_dev);
    return check_launch("moe_plan_route_batch", err);
}

bool swiglu(const float* gate_dev, const float* up_dev, float* out_dev, uint32_t n,
            void* stream, std::string& err) {
    swiglu_kernel<<<(n + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(gate_dev, up_dev, out_dev, n);
    return check_launch("swiglu", err);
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

bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err) {
    argmax_f32_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, n, out_idx_dev);
    return check_launch("argmax_f32", err);
}

bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    argmax_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_launch("argmax_batch_stage1", err)) return false;
    argmax_batch_stage2_kernel<<<batch, kArgmaxTiles, 0, cs>>>(partials, out_ids_dev);
    return check_launch("argmax_batch_stage2", err);
}

bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    if (top_k == 0u || top_k > 64u) {
        err = "topk_batch_f32 requires 1 <= top_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    topk_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_launch("topk_batch_stage1", err)) return false;
    topk_batch_stage2_kernel<<<batch, 256u, 0, cs>>>(partials, top_k, out_ids_dev, out_vals_dev);
    return check_launch("topk_batch_stage2", err);
}

bool apply_repetition_penalty_batch(float* logits_dev,
                                    uint32_t batch,
                                    uint32_t vocab,
                                    const int32_t* pen_ids_dev,
                                    const uint32_t* pen_counts_dev,
                                    uint32_t n_pen,
                                    const int32_t* draft_ids_dev,
                                    uint32_t n_draft,
                                    float repetition_penalty,
                                    void* stream,
                                    std::string& err) {
    if (batch == 0u || vocab == 0u || n_pen == 0u || repetition_penalty == 1.0f) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    apply_repetition_penalty_batch_kernel<<<dim3((n_pen + 127u) / 128u, batch), 128u, 0, cs>>>(
        logits_dev, vocab, pen_ids_dev, pen_counts_dev, n_pen, draft_ids_dev, n_draft, repetition_penalty);
    return check_launch("apply_repetition_penalty_batch", err);
}

bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const DraftPosDist* draft_dists_dev,
                                    bool has_stoch_draft,
                                    bool use_block_verify,
                                    float temperature,
                                    float top_p,
                                    uint64_t seed,
                                    int32_t base_pos,
                                    int32_t eos_id,
                                    int32_t eot_id,
                                    VerifyAcceptResult* out_res_dev,
                                    void* stream,
                                    std::string& err) {
    if (V == 0u || V > 16u || eff_k == 0u || eff_k > 64u) {
        err = "verify_accept_stochastic_batch requires 1 <= V <= 16 and 1 <= eff_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    verify_accept_stochastic_kernel<<<1u, 256u, 0, cs>>>(
        tk_ids_dev, tk_vals_dev, V, eff_k, draft_ids_dev, draft_dists_dev,
        has_stoch_draft, use_block_verify, temperature, top_p, seed, base_pos,
        eos_id, eot_id, out_res_dev);
    return check_launch("verify_accept_stochastic_batch", err);
}

bool test_philox_u01_gpu(uint64_t seed,
                         const uint32_t* pos_dev,
                         const uint32_t* purpose_dev,
                         uint32_t count,
                         float* out_u01_dev,
                         void* stream,
                         std::string& err) {
    if (count == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    test_philox_u01_kernel<<<(count + 255u) / 256u, 256u, 0, cs>>>(seed, pos_dev, purpose_dev, count, out_u01_dev);
    return check_launch("test_philox_u01_gpu", err);
}



}  // namespace extensa::models::qwen4_moe::kernels
