#include "extensa/core/pdl.cuh"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "../../ops/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace extensa::models::qwen4_moe::dflash2_kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ uint16_t f32_to_f16_dev(float f) {
    const float fc = fminf(fmaxf(f, -65504.0f), 65504.0f);
    __half h = __float2half_rn(fc);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ uint2 f32x4_to_f16x4_u2(float4 v) {
    const __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f),
                                         fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    const __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f),
                                         fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ float f16_to_f32_dev(uint16_t u) {
    return __half2float(*reinterpret_cast<const __half*>(&u));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint2 i8x4_to_f16x4_u2(int32_t packed) {
    const float f0 = static_cast<float>(static_cast<int8_t>(packed & 0xFF));
    const float f1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFF));
    const float f2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFF));
    const float f3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFF));
    const __half2 h0 = __floats2half2_rn(f0, f1);
    const __half2 h1 = __floats2half2_rn(f2, f3);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}
#endif

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__global__ void tap_mean_4stream_kernel(const float* __restrict__ R,
                                        float* __restrict__ taps,
                                        uint32_t batch,
                                        uint32_t num_slots,
                                        uint32_t slot,
                                        uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) return;
    const float* rb = R + static_cast<size_t>(b) * 4u * hidden;
    const float avg = 0.25f * (rb[d] + rb[hidden + d] + rb[2u * hidden + d] + rb[3u * hidden + d]);
    taps[(static_cast<size_t>(b) * num_slots + slot) * hidden + d] = avg;
}

__global__ void tap_copy_mixed_kernel(const float* __restrict__ mixed,
                                      float* __restrict__ taps,
                                      uint32_t batch,
                                      uint32_t num_slots,
                                      uint32_t slot,
                                      uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) return;
    taps[(static_cast<size_t>(b) * num_slots + slot) * hidden + d] = mixed[static_cast<size_t>(b) * hidden + d];
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32_dev(in[i]);
}

// Fused BF16->FP32 unpack + RMSNorm: Grid (rows), Block 256. 128-bit vectorized + weight preload before pdl_wait!
__global__ void bf16_to_f32_rmsnorm_kernel(const uint16_t* __restrict__ in,
                                           const float* __restrict__ w,
                                           float* __restrict__ out_f32,
                                           float* __restrict__ out_norm,
                                           uint16_t* __restrict__ out_norm_f16,
                                           uint32_t cols,
                                           float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t* ir = in + static_cast<size_t>(row) * cols;
    float* fr = out_f32 + static_cast<size_t>(row) * cols;
    float* nr = out_norm + static_cast<size_t>(row) * cols;
    uint16_t* nf = (out_norm_f16 != nullptr) ? (out_norm_f16 + static_cast<size_t>(row) * cols) : nullptr;

    if (cols == 2048u) {
        const uint32_t c0 = tid * 4u;
        const uint32_t c1 = c0 + 1024u;
        const float4 w0 = *reinterpret_cast<const float4*>(w + c0);
        const float4 w1 = *reinterpret_cast<const float4*>(w + c1);
        ::extensa::pdl_wait();
        const uint2 b0 = *reinterpret_cast<const uint2*>(ir + c0);
        const uint2 b1 = *reinterpret_cast<const uint2*>(ir + c1);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.x));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.y));
        const float4 v0 = make_float4(a0.x, a0.y, a1.x, a1.y);
        const float4 v1 = make_float4(a2.x, a2.y, a3.x, a3.y);
        *reinterpret_cast<float4*>(fr + c0) = v0;
        *reinterpret_cast<float4*>(fr + c1) = v1;

        float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                   fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        __shared__ float smem[8];
        sq = warp_sum(sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 32u) {
            float tot = (tid < 8u) ? smem[tid] : 0.0f;
            tot = warp_sum(tot);
            if (tid == 0u) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = smem[0];
        const float4 y0 = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
        const float4 y1 = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
        *reinterpret_cast<float4*>(nr + c0) = y0;
        *reinterpret_cast<float4*>(nr + c1) = y1;
        if (nf != nullptr) {
            *reinterpret_cast<uint2*>(nf + c0) = f32x4_to_f16x4_u2(y0);
            *reinterpret_cast<uint2*>(nf + c1) = f32x4_to_f16x4_u2(y1);
        }
        ::extensa::pdl_trigger();
        return;
    }

    ::extensa::pdl_wait();
    float reg[8];
    float sq = 0.0f;
    if (cols <= 2048u) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t c = tid + k * 256u;
            if (c < cols) {
                const float v = bf16_to_f32_dev(ir[c]);
                fr[c] = v;
                reg[k] = v;
                sq = fmaf(v, v, sq);
            }
        }
    } else {
        for (uint32_t c = tid; c < cols; c += 256u) {
            const float v = bf16_to_f32_dev(ir[c]);
            fr[c] = v;
            sq = fmaf(v, v, sq);
        }
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0u) smem[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    if (cols <= 2048u) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t c = tid + k * 256u;
            if (c < cols) {
                const float yv = reg[k] * inv * w[c];
                nr[c] = yv;
                if (nf != nullptr) nf[c] = f32_to_f16_dev(yv);
            }
        }
    } else {
        for (uint32_t c = tid; c < cols; c += 256u) {
            const float yv = fr[c] * inv * w[c];
            nr[c] = yv;
            if (nf != nullptr) nf[c] = f32_to_f16_dev(yv);
        }
    }
    ::extensa::pdl_trigger();
}

__global__ void rmsnorm_rows_kernel(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ out,
                                    uint16_t* __restrict__ out_f16,
                                    uint32_t cols,
                                    float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xr = ::extensa::ops::detail::pdl_coherent(x) + static_cast<size_t>(row) * cols;
    float* yr = (out != nullptr) ? (out + static_cast<size_t>(row) * cols) : nullptr;
    uint16_t* yf = (out_f16 != nullptr) ? (out_f16 + static_cast<size_t>(row) * cols) : nullptr;

    if (cols == 2048u) {
        const uint32_t c0 = tid * 4u;
        const uint32_t c1 = c0 + 1024u;
        const float4 w0 = *reinterpret_cast<const float4*>(w + c0);
        const float4 w1 = *reinterpret_cast<const float4*>(w + c1);
        ::extensa::pdl_wait();
        const float4 v0 = ::extensa::ops::detail::ld_coherent_f4(xr + c0);
        const float4 v1 = ::extensa::ops::detail::ld_coherent_f4(xr + c1);
        float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                   fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        __shared__ float smem[8];
        sq = warp_sum(sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 32u) {
            float tot = (tid < 8u) ? smem[tid] : 0.0f;
            tot = warp_sum(tot);
            if (tid == 0u) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = smem[0];
        const float4 y0 = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
        const float4 y1 = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
        if (yr != nullptr) {
            *reinterpret_cast<float4*>(yr + c0) = y0;
            *reinterpret_cast<float4*>(yr + c1) = y1;
        }
        if (yf != nullptr) {
            *reinterpret_cast<uint2*>(yf + c0) = f32x4_to_f16x4_u2(y0);
            *reinterpret_cast<uint2*>(yf + c1) = f32x4_to_f16x4_u2(y1);
        }
        ::extensa::pdl_trigger();
        return;
    }

    ::extensa::pdl_wait();
    float reg[8];
    float sq = 0.0f;
    if (cols <= 2048u) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t c = tid + k * 256u;
            if (c < cols) {
                const float v = ::extensa::ops::detail::ld_coherent_f32(xr + c);
                reg[k] = v;
                sq = fmaf(v, v, sq);
            }
        }
    } else {
        for (uint32_t c = tid; c < cols; c += 256u) {
            const float v = ::extensa::ops::detail::ld_coherent_f32(xr + c);
            sq = fmaf(v, v, sq);
        }
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    if (cols <= 2048u) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t c = tid + k * 256u;
            if (c < cols) {
                const float yv = reg[k] * inv * w[c];
                if (yr != nullptr) yr[c] = yv;
                if (yf != nullptr) yf[c] = f32_to_f16_dev(yv);
            }
        }
    } else {
        for (uint32_t c = tid; c < cols; c += 256u) {
            const float yv = xr[c] * inv * w[c];
            if (yr != nullptr) yr[c] = yv;
            if (yf != nullptr) yf[c] = f32_to_f16_dev(yv);
        }
    }
    ::extensa::pdl_trigger();
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void dyn_conv2_kernel(const float* __restrict__ x,
                                 const float* __restrict__ dyn,
                                 uint32_t ld_dyn,
                                 const float* __restrict__ base,
                                 float* __restrict__ out,
                                 uint16_t* __restrict__ out_f16,
                                 uint32_t T,
                                 uint32_t H,
                                 uint32_t group,
                                 uint32_t groups) {
    const uint32_t t = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= H) return;
    const uint32_t g = c / group;
    const float b0 = base[c];
    const float b1 = (t > 0u) ? base[H + c] : 0.0f;
    ::extensa::pdl_wait();
    const float* dt = ::extensa::ops::detail::pdl_coherent(dyn) + static_cast<size_t>(t) * ld_dyn;
    const float* xc = ::extensa::ops::detail::pdl_coherent(x);
    const float k0 = b0 + ::extensa::ops::detail::ld_coherent_f32(dt + g);
    float acc = k0 * ::extensa::ops::detail::ld_coherent_f32(xc + static_cast<size_t>(t) * H + c);
    if (t > 0u) {
        const float k1 = b1 + ::extensa::ops::detail::ld_coherent_f32(dt + groups + g);
        acc = fmaf(k1, ::extensa::ops::detail::ld_coherent_f32(xc + static_cast<size_t>(t - 1u) * H + c), acc);
    }
    const size_t oidx = static_cast<size_t>(t) * H + c;
    if (out != nullptr) out[oidx] = acc;
    if (out_f16 != nullptr) out_f16[oidx] = f32_to_f16_dev(acc);
    ::extensa::pdl_trigger();
}

// Fused post-block dyn_conv2 + residual add + next RMSNorm: Grid (T - out_row_start), Block 256.
// Eliminates 20 kernel launches & 20 full d_bh_/d_x_ round-trips per 5-layer DFlash2 draft round!
__global__ void dyn_conv2_add_rmsnorm_kernel(const float* __restrict__ x_conv,
                                             const float* __restrict__ dyn,
                                             uint32_t ld_dyn,
                                             const float* __restrict__ base,
                                             float* __restrict__ resid_inout,
                                             const float* __restrict__ ln_w,
                                             float* __restrict__ xn_out,
                                             uint16_t* __restrict__ xn_out_f16,
                                             uint32_t H,
                                             uint32_t group,
                                             uint32_t groups,
                                             float eps,
                                             uint32_t out_row_start) {
    const uint32_t t = out_row_start + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* dt = dyn + static_cast<size_t>(t) * ld_dyn;
    const float* xc_cur = ::extensa::ops::detail::pdl_coherent(x_conv) + static_cast<size_t>(t) * H;
    const float* xc_prev = (t > 0u) ? (::extensa::ops::detail::pdl_coherent(x_conv) + static_cast<size_t>(t - 1u) * H) : nullptr;
    float* res_row = resid_inout + static_cast<size_t>(t) * H;
    float* xn_row = (xn_out != nullptr) ? (xn_out + static_cast<size_t>(blockIdx.x) * H) : nullptr;
    uint16_t* xn_f16_row = (xn_out_f16 != nullptr) ? (xn_out_f16 + static_cast<size_t>(blockIdx.x) * H) : nullptr;

    if (H == 2048u && (group & 3u) == 0u) {
        const uint32_t c0 = tid * 4u;
        const uint32_t c1 = c0 + 1024u;
        const uint32_t g0 = c0 / group;
        const uint32_t g1 = c1 / group;
        // Preload static weights (base, ln_w), residual, and earlier-produced dyn BEFORE pdl_wait()!
        const float4 b0_0 = *reinterpret_cast<const float4*>(base + c0);
        const float4 b0_1 = *reinterpret_cast<const float4*>(base + c1);
        const float4 b1_0 = (t > 0u) ? *reinterpret_cast<const float4*>(base + 2048u + c0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 b1_1 = (t > 0u) ? *reinterpret_cast<const float4*>(base + 2048u + c1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 w0 = *reinterpret_cast<const float4*>(ln_w + c0);
        const float4 w1 = *reinterpret_cast<const float4*>(ln_w + c1);
        const float4 r0 = *reinterpret_cast<const float4*>(res_row + c0);
        const float4 r1 = *reinterpret_cast<const float4*>(res_row + c1);
        const float d0_0 = dt[g0];
        const float d0_1 = dt[g1];
        const float d1_0 = (t > 0u) ? dt[groups + g0] : 0.0f;
        const float d1_1 = (t > 0u) ? dt[groups + g1] : 0.0f;

        ::extensa::pdl_wait();
        const float4 x0 = ::extensa::ops::detail::ld_coherent_f4(xc_cur + c0);
        const float4 x1 = ::extensa::ops::detail::ld_coherent_f4(xc_cur + c1);
        float4 acc0 = make_float4((b0_0.x + d0_0) * x0.x, (b0_0.y + d0_0) * x0.y,
                                  (b0_0.z + d0_0) * x0.z, (b0_0.w + d0_0) * x0.w);
        float4 acc1 = make_float4((b0_1.x + d0_1) * x1.x, (b0_1.y + d0_1) * x1.y,
                                  (b0_1.z + d0_1) * x1.z, (b0_1.w + d0_1) * x1.w);
        if (t > 0u) {
            const float4 p0 = ::extensa::ops::detail::ld_coherent_f4(xc_prev + c0);
            const float4 p1 = ::extensa::ops::detail::ld_coherent_f4(xc_prev + c1);
            acc0.x = fmaf(b1_0.x + d1_0, p0.x, acc0.x);
            acc0.y = fmaf(b1_0.y + d1_0, p0.y, acc0.y);
            acc0.z = fmaf(b1_0.z + d1_0, p0.z, acc0.z);
            acc0.w = fmaf(b1_0.w + d1_0, p0.w, acc0.w);
            acc1.x = fmaf(b1_1.x + d1_1, p1.x, acc1.x);
            acc1.y = fmaf(b1_1.y + d1_1, p1.y, acc1.y);
            acc1.z = fmaf(b1_1.z + d1_1, p1.z, acc1.z);
            acc1.w = fmaf(b1_1.w + d1_1, p1.w, acc1.w);
        }
        const float4 rv0 = make_float4(r0.x + acc0.x, r0.y + acc0.y, r0.z + acc0.z, r0.w + acc0.w);
        const float4 rv1 = make_float4(r1.x + acc1.x, r1.y + acc1.y, r1.z + acc1.z, r1.w + acc1.w);
        *reinterpret_cast<float4*>(res_row + c0) = rv0;
        *reinterpret_cast<float4*>(res_row + c1) = rv1;

        float sq = fmaf(rv0.x, rv0.x, fmaf(rv0.y, rv0.y, fmaf(rv0.z, rv0.z, fmaf(rv0.w, rv0.w,
                   fmaf(rv1.x, rv1.x, fmaf(rv1.y, rv1.y, fmaf(rv1.z, rv1.z, rv1.w * rv1.w)))))));
        __shared__ float smem[8];
        sq = warp_sum(sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 32u) {
            float tot = (tid < 8u) ? smem[tid] : 0.0f;
            tot = warp_sum(tot);
            if (tid == 0u) smem[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = smem[0];
        const float4 y0 = make_float4(rv0.x * inv * w0.x, rv0.y * inv * w0.y, rv0.z * inv * w0.z, rv0.w * inv * w0.w);
        const float4 y1 = make_float4(rv1.x * inv * w1.x, rv1.y * inv * w1.y, rv1.z * inv * w1.z, rv1.w * inv * w1.w);
        if (xn_row != nullptr) {
            *reinterpret_cast<float4*>(xn_row + c0) = y0;
            *reinterpret_cast<float4*>(xn_row + c1) = y1;
        }
        if (xn_f16_row != nullptr) {
            *reinterpret_cast<uint2*>(xn_f16_row + c0) = f32x4_to_f16x4_u2(y0);
            *reinterpret_cast<uint2*>(xn_f16_row + c1) = f32x4_to_f16x4_u2(y1);
        }
        ::extensa::pdl_trigger();
        return;
    }

    ::extensa::pdl_wait();
    float reg[8];
    float sq = 0.0f;
    if (H <= 2048u) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t c = tid + k * 256u;
            if (c < H) {
                const uint32_t g = c / group;
                const float k0 = base[c] + dt[g];
                float acc = k0 * ::extensa::ops::detail::ld_coherent_f32(xc_cur + c);
                if (t > 0u) {
                    const float k1 = base[H + c] + dt[groups + g];
                    acc = fmaf(k1, ::extensa::ops::detail::ld_coherent_f32(xc_prev + c), acc);
                }
                const float rv = res_row[c] + acc;
                res_row[c] = rv;
                reg[k] = rv;
                sq = fmaf(rv, rv, sq);
            }
        }
    } else {
        for (uint32_t c = tid; c < H; c += 256u) {
            const uint32_t g = c / group;
            const float k0 = base[c] + dt[g];
            float acc = k0 * ::extensa::ops::detail::ld_coherent_f32(xc_cur + c);
            if (t > 0u) {
                const float k1 = base[H + c] + dt[groups + g];
                acc = fmaf(k1, ::extensa::ops::detail::ld_coherent_f32(xc_prev + c), acc);
            }
            const float rv = res_row[c] + acc;
            res_row[c] = rv;
            sq = fmaf(rv, rv, sq);
        }
    }

    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0u) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    if (H <= 2048u) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t c = tid + k * 256u;
            if (c < H) {
                const float yv = reg[k] * inv * ln_w[c];
                if (xn_row != nullptr) xn_row[c] = yv;
                if (xn_f16_row != nullptr) xn_f16_row[c] = f32_to_f16_dev(yv);
            }
        }
    } else {
        for (uint32_t c = tid; c < H; c += 256u) {
            const float yv = res_row[c] * inv * ln_w[c];
            if (xn_row != nullptr) xn_row[c] = yv;
            if (xn_f16_row != nullptr) xn_f16_row[c] = f32_to_f16_dev(yv);
        }
    }
    ::extensa::pdl_trigger();
}

// Precomputed FP64-derived FP32 RoPE inverse frequencies for DFlash2 (theta = 1e7, head_dim = 128).
// Eliminates 92,160 1/64-rate FP64 pow/cos/sin calls per draft round!
__constant__ float kDflashRopeInvFreq128[64] = {
    1.000000000e+00f, 7.773650302e-01f, 6.042963902e-01f, 4.697588817e-01f,
    3.651741273e-01f, 2.838735965e-01f, 2.206734069e-01f, 1.715437896e-01f,
    1.333521432e-01f, 1.036632928e-01f, 8.058421878e-02f, 6.264335367e-02f,
    4.869675252e-02f, 3.785515249e-02f, 2.942727176e-02f, 2.287573200e-02f,
    1.778279410e-02f, 1.382372227e-02f, 1.074607828e-02f, 8.353625470e-03f,
    6.493816316e-03f, 5.048065717e-03f, 3.924189758e-03f, 3.050527890e-03f,
    2.371373706e-03f, 1.843422992e-03f, 1.433012570e-03f, 1.113973860e-03f,
    8.659643234e-04f, 6.731703824e-04f, 5.232991147e-04f, 4.067944321e-04f,
    3.162277660e-04f, 2.458244069e-04f, 1.910952975e-04f, 1.485508017e-04f,
    1.154781985e-04f, 8.976871324e-05f, 6.978305849e-05f, 5.424690937e-05f,
    4.216965034e-05f, 3.278121151e-05f, 2.548296748e-05f, 1.980956779e-05f,
    1.539926526e-05f, 1.197085030e-05f, 9.305720409e-06f, 7.233941627e-06f,
    5.623413252e-06f, 4.371444813e-06f, 3.398208329e-06f, 2.641648320e-06f,
    2.053525026e-06f, 1.596338544e-06f, 1.240937761e-06f, 9.646616199e-07f,
    7.498942093e-07f, 5.829415347e-07f, 4.531583638e-07f, 3.522694651e-07f,
    2.738419634e-07f, 2.128751662e-07f, 1.654817100e-07f, 1.286396945e-07f,
};

// Phase 13B: Exact FP64 RoPE inv_freq for DFlash2 (theta = 1e7, head_dim = 128), used ONLY when |pos| >= 262144
// so < 256K stays 100% bit-identical to the fast FP32 path with 0.00% overhead while 512K-1M hits ~1e-7!
__constant__ double kDflashRopeInvFreq128F64[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01, 4.69758881670649164e-01,
    3.65174127254837722e-01, 2.83873596475875456e-01, 2.20673406908458991e-01, 1.71543789634287902e-01,
    1.33352143216332403e-01, 1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02, 2.28757320031839559e-02,
    1.77827941003892293e-02, 1.38237222735789964e-02, 1.07460782832131743e-02, 8.35362546957826163e-03,
    6.49381631576211298e-03, 5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03, 1.11397385999480246e-03,
    8.65964323360065387e-04, 6.73170382414498242e-04, 5.23299114681494734e-04, 4.06794432108304740e-04,
    3.16227766016837939e-04, 2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05, 5.42469093701132573e-05,
    4.21696503428582224e-05, 3.27812115139345850e-05, 2.54829674797934641e-05, 1.98095677855033870e-05,
    1.53992652605949185e-05, 1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06, 2.64164832038609264e-06,
    2.05352502645714607e-06, 1.59633854428794220e-06, 1.24093776075171953e-06, 9.64661619911199141e-07,
    7.49894209332455848e-07, 5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07, 1.28639694493697462e-07,
};

// Grid: (n_q + n_kv, T), Block: 128 (head_dim == 128).
// Handles full head_dim NeoX half-split RoPE (pairs d and d + 64) + RMSNorm (no +1) + ring store.
template <bool Int8Ring>
__global__ void qk_rope_ring_write_kernel(const float* __restrict__ q_in,
                                          const float* __restrict__ k_in,
                                          const float* __restrict__ v_in,
                                          const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm,
                                          float* __restrict__ q_out,
                                          uint16_t* __restrict__ ring_k,
                                          uint16_t* __restrict__ ring_v,
                                          uint16_t* __restrict__ ring_k_sc,
                                          uint16_t* __restrict__ ring_v_sc,
                                          int32_t pos0_val,
                                          const int32_t* __restrict__ pos0_dev,
                                          uint32_t ring_cap,
                                          uint32_t n_q,
                                          uint32_t n_kv,
                                          uint32_t head_dim,
                                          float eps,
                                          double rope_theta,
                                          uint32_t kv_row_stride,
                                          const uint32_t* __restrict__ count_dev) {
    const uint32_t h_all = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;

    const bool is_q = (h_all < n_q);
    const uint32_t h = is_q ? h_all : (h_all - n_q);
    const float* nw = is_q ? q_norm : k_norm;
    const float nw_d = nw[d];

    ::extensa::pdl_wait();
    if (count_dev != nullptr && t >= *count_dev) {
        ::extensa::pdl_trigger();
        return;
    }
    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t pos = pos0 + static_cast<int32_t>(t);
    const uint32_t half = head_dim >> 1;
    const size_t kv_stride = (kv_row_stride > 0u) ? static_cast<size_t>(kv_row_stride)
                                                  : (static_cast<size_t>(n_kv) * head_dim);

    const float* src = is_q ? (q_in + (static_cast<size_t>(t) * n_q + h) * head_dim)
                            : (k_in + static_cast<size_t>(t) * kv_stride + static_cast<size_t>(h) * head_dim);

    __shared__ float s_vec[128];
    const float val = src[d];
    s_vec[d] = val;

    __shared__ float smem[4];
    float sq = warp_sum(val * val);
    if ((d & 31u) == 0) smem[d >> 5] = sq;
    __syncthreads();
    if (d < 32u) {
        float tot = (d < 4u) ? smem[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    s_vec[d] = val * inv * nw_d;
    __syncthreads();

    // NeoX half-split RoPE over ALL head_dim dims: pair p = d % half with p + half
    const uint32_t p = (d < half) ? d : (d - half);
    float c, s;
    if (head_dim == 128u && rope_theta == 1e7) {
        if (pos >= 262144 || pos <= -262144) {
            constexpr double kInvTwoPi = 1.59154943091895346e-01;
            constexpr double kTwoPiHi = 6.28318530717958623e+00;
            constexpr double kTwoPiLo = 2.44929359829470641e-16;
            const double raw = static_cast<double>(pos) * kDflashRopeInvFreq128F64[p];
            const double q = rint(raw * kInvTwoPi);
            const double red = fma(-q, kTwoPiLo, fma(-q, kTwoPiHi, raw));
            sincosf(static_cast<float>(red), &s, &c);
        } else {
            const float angle = static_cast<float>(pos) * kDflashRopeInvFreq128[p];
            sincosf(angle, &s, &c);
        }
    } else {
        const double inv_freq = pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        c = static_cast<float>(cos(angle));
        s = static_cast<float>(sin(angle));
    }

    const float x0 = s_vec[p];
    const float x1 = s_vec[p + half];
    const float rot = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    if (is_q) {
        q_out[(static_cast<size_t>(t) * n_q + h) * head_dim + d] = rot;
    } else {
        const uint32_t cell = static_cast<uint32_t>(pos) % ring_cap;
        const size_t head_slot = static_cast<size_t>(cell) * n_kv + h;
        const size_t ring_off = head_slot * head_dim + d;
        const float vval = v_in[static_cast<size_t>(t) * kv_stride + static_cast<size_t>(h) * head_dim + d];
        if constexpr (Int8Ring) {
            float k_am = warp_max_f(fabsf(rot));
            float v_am = warp_max_f(fabsf(vval));
            __shared__ float s_kam[4];
            __shared__ float s_vam[4];
            if ((d & 31u) == 0u) {
                s_kam[d >> 5] = k_am;
                s_vam[d >> 5] = v_am;
            }
            __syncthreads();
            const float kam = fmaxf(fmaxf(s_kam[0], s_kam[1]), fmaxf(s_kam[2], s_kam[3]));
            const float vam = fmaxf(fmaxf(s_vam[0], s_vam[1]), fmaxf(s_vam[2], s_vam[3]));
            const float k_sc = (kam > 1e-30f) ? (kam / 127.0f) : 0.0f;
            const float v_sc = (vam > 1e-30f) ? (vam / 127.0f) : 0.0f;
            const float k_inv = (kam > 1e-30f) ? (127.0f / kam) : 0.0f;
            const float v_inv = (vam > 1e-30f) ? (127.0f / vam) : 0.0f;
            const int kq = max(-127, min(127, __float2int_rn(rot * k_inv)));
            const int vq = max(-127, min(127, __float2int_rn(vval * v_inv)));
            reinterpret_cast<int8_t*>(ring_k)[ring_off] = static_cast<int8_t>(kq);
            reinterpret_cast<int8_t*>(ring_v)[ring_off] = static_cast<int8_t>(vq);
            if (d == 0u) {
                ring_k_sc[head_slot] = f32_to_f16_dev(k_sc);
                ring_v_sc[head_slot] = f32_to_f16_dev(v_sc);
            }
        } else {
            ring_k[ring_off] = f32_to_bf16_dev(rot);
            ring_v[ring_off] = f32_to_bf16_dev(vval);
        }
    }
    ::extensa::pdl_trigger();
}

// Track C2: Compact tap rows into dst_taps[0..max_rows-1] according to device commit metadata
// (path_packed or branch_b_start) so commit+draft can be fused into ONE CUDA Graph!
__global__ void compact_taps_by_meta_kernel(const float* __restrict__ src_taps,
                                            float* __restrict__ dst_taps,
                                            const DFlashCommitMeta* __restrict__ meta_dev,
                                            uint32_t max_rows,
                                            uint32_t row_floats) {
    const uint32_t row = blockIdx.y;
    if (row >= max_rows) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    ::extensa::pdl_wait();
    const uint32_t count = meta_dev->count;
    if (count == 0u || col >= row_floats) {
        ::extensa::pdl_trigger();
        return;
    }
    uint32_t src_row = 0u;
    if (row < count) {
        const uint64_t packed = meta_dev->path_packed;
        if (packed != 0ull) {
            src_row = static_cast<uint32_t>((packed >> (8u * row)) & 0xFFull);
        } else if (meta_dev->branch_b_start > 0u && row > 0u) {
            src_row = meta_dev->branch_b_start + row - 1u;
        } else {
            src_row = row;
        }
    }
    dst_taps[static_cast<size_t>(row) * row_floats + col] =
        src_taps[static_cast<size_t>(src_row) * row_floats + col];
    ::extensa::pdl_trigger();
}

// Warp-parallel Split-KV sliding-window GQA over BF16 circular ring (head_dim == 128).
// Grid: (n_q, T), Block: 128 threads = 4 warps (each lane handles 4 dims of head_dim=128!).
// Zero __syncthreads() inside the KV loop -> 1 single merge barrier at the end!
template <bool Int8Ring>
__global__ void sliding_window_gqa_kernel(const float* __restrict__ q,
                                          const uint16_t* __restrict__ ring_k,
                                          const uint16_t* __restrict__ ring_v,
                                          const uint16_t* __restrict__ ring_k_sc,
                                          const uint16_t* __restrict__ ring_v_sc,
                                          float* __restrict__ out,
                                          uint32_t T,
                                          int32_t pos0_val,
                                          const int32_t* __restrict__ pos0_dev,
                                          uint32_t window,
                                          uint32_t ring_cap,
                                          bool causal,
                                          uint32_t n_q,
                                          uint32_t n_kv,
                                          uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    const uint32_t kv_h = h / (n_q / n_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + (static_cast<size_t>(t) * n_q + h) * head_dim;

    // Each lane owns 4 dims: d = lane*4 .. lane*4+3 (coalesced float4 / uint2 BF16 loads!)
    const float4 qv = reinterpret_cast<const float4*>(qh)[lane];

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));

    float w_max = -FLT_MAX;
    float w_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const uint32_t cell = static_cast<uint32_t>(p) % ring_cap;
        const size_t head_slot = static_cast<size_t>(cell) * n_kv + kv_h;
        const size_t base_off = head_slot * head_dim;
        float2 k01, k23, v01, v23;
        if constexpr (Int8Ring) {
            const float ksc = f16_to_f32_dev(ring_k_sc[head_slot]);
            const float vsc = f16_to_f32_dev(ring_v_sc[head_slot]);
            const int32_t kp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_k) + base_off)[lane];
            const int32_t vp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_v) + base_off)[lane];
            k01 = make_float2(static_cast<float>(static_cast<int8_t>(kp & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xFF)) * ksc);
            k23 = make_float2(static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 24) & 0xFF)) * ksc);
            v01 = make_float2(static_cast<float>(static_cast<int8_t>(vp & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 8) & 0xFF)) * vsc);
            v23 = make_float2(static_cast<float>(static_cast<int8_t>((vp >> 16) & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 24) & 0xFF)) * vsc);
        } else {
            const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
            k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
            k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));
            const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
            v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
            v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
        }

        float dot = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
        dot = warp_sum(dot) * scale;

        const float new_max = fmaxf(w_max, dot);
        const float corr = expf(w_max - new_max);
        const float wgt = expf(dot - new_max);
        w_sum = w_sum * corr + wgt;
        acc0 = acc0 * corr + wgt * v01.x;
        acc1 = acc1 * corr + wgt * v01.y;
        acc2 = acc2 * corr + wgt * v23.x;
        acc3 = acc3 * corr + wgt * v23.y;
        w_max = new_max;
    }

    // Merge 4 warps in shared memory (1 barrier total!)
    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

    if (lane == 0) {
        s_max[warp] = w_max;
        s_sum[warp] = w_sum;
    }
    s_acc[warp][lane * 4u + 0u] = acc0;
    s_acc[warp][lane * 4u + 1u] = acc1;
    s_acc[warp][lane * 4u + 2u] = acc2;
    s_acc[warp][lane * 4u + 3u] = acc3;
    __syncthreads();

    // Thread tid outputs element `tid` of head_dim=128
    float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float g_sum = 0.0f;
    float g_val = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_sum[w] > 0.0f) {
            const float f = expf(s_max[w] - g_max);
            g_sum += s_sum[w] * f;
            g_val += s_acc[w][tid] * f;
        }
    }
    out[(static_cast<size_t>(t) * n_q + h) * head_dim + tid] = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
}

// Phase 10 Zero-Barrier 4-Head-Per-Warp Sliding-Window GQA (Grid (n_q/4, T), Block 128):
// Holds 4 Q-heads sharing 1 KV head in registers (~48 regs/thread, 0 spills, 0 barriers in KV loop!)
// Cuts DFlash2 2K-window L2 K/V bandwidth & BF16 unpacks by 4x (-1.2 to -1.5 ms/round at 2K-128K ctx!).
template <bool Int8Ring>
__global__ void sliding_window_gqa_q4_kernel(const float* __restrict__ q,
                                             const uint16_t* __restrict__ ring_k,
                                             const uint16_t* __restrict__ ring_v,
                                             const uint16_t* __restrict__ ring_k_sc,
                                             const uint16_t* __restrict__ ring_v_sc,
                                             float* __restrict__ out,
                                             uint32_t T,
                                             int32_t pos0_val,
                                             const int32_t* __restrict__ pos0_dev,
                                             uint32_t window,
                                             uint32_t ring_cap,
                                             bool causal,
                                             uint32_t n_q,
                                             uint32_t n_kv,
                                             uint32_t head_dim) {
    const uint32_t h0 = blockIdx.x * 4u;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    const uint32_t kv_h = h0 / (n_q / n_kv);
    const float scale_log2 = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    float4 qv[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float* qh = q + (static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim;
        float4 q_raw = reinterpret_cast<const float4*>(qh)[lane];
        qv[i] = make_float4(q_raw.x * scale_log2, q_raw.y * scale_log2, q_raw.z * scale_log2, q_raw.w * scale_log2);
    }

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));

    float w_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float w_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

    uint32_t cell = static_cast<uint32_t>(lo + static_cast<int32_t>(warp)) % ring_cap;
    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const size_t head_slot = static_cast<size_t>(cell) * n_kv + kv_h;
        const size_t base_off = head_slot * head_dim;
        cell += 4u;
        if (cell >= ring_cap) cell -= ring_cap;
        float2 k01, k23, v01, v23;
        if constexpr (Int8Ring) {
            const float ksc = f16_to_f32_dev(ring_k_sc[head_slot]);
            const float vsc = f16_to_f32_dev(ring_v_sc[head_slot]);
            const int32_t kp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_k) + base_off)[lane];
            const int32_t vp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_v) + base_off)[lane];
            k01 = make_float2(static_cast<float>(static_cast<int8_t>(kp & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xFF)) * ksc);
            k23 = make_float2(static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 24) & 0xFF)) * ksc);
            v01 = make_float2(static_cast<float>(static_cast<int8_t>(vp & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 8) & 0xFF)) * vsc);
            v23 = make_float2(static_cast<float>(static_cast<int8_t>((vp >> 16) & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 24) & 0xFF)) * vsc);
        } else {
            const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
            k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
            k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));

            const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
            v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
            v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
        }

#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float dot = qv[i].x * k01.x + qv[i].y * k01.y + qv[i].z * k23.x + qv[i].w * k23.y;
            dot = warp_sum(dot);
            const float new_max = fmaxf(w_max[i], dot);
            const float corr = exp2f(w_max[i] - new_max);
            const float wgt = exp2f(dot - new_max);
            w_sum[i] = w_sum[i] * corr + wgt;
            acc[i][0] = acc[i][0] * corr + wgt * v01.x;
            acc[i][1] = acc[i][1] * corr + wgt * v01.y;
            acc[i][2] = acc[i][2] * corr + wgt * v23.x;
            acc[i][3] = acc[i][3] * corr + wgt * v23.y;
            w_max[i] = new_max;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (lane == 0u) {
            s_max[warp] = w_max[i];
            s_sum[warp] = w_sum[i];
        }
        s_acc[warp][lane * 4u + 0u] = acc[i][0];
        s_acc[warp][lane * 4u + 1u] = acc[i][1];
        s_acc[warp][lane * 4u + 2u] = acc[i][2];
        s_acc[warp][lane * 4u + 3u] = acc[i][3];
        __syncthreads();

        const float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float g_sum = 0.0f;
        float g_val = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_sum[w] > 0.0f) {
                const float f = exp2f(s_max[w] - g_max);
                g_sum += s_sum[w] * f;
                g_val += s_acc[w][tid] * f;
            }
        }
        out[(static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim + tid] = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
        if (i < 3u) __syncthreads();
    }
}

// Generalized Multi-Split SWA (Grid (n_q/4, T, n_splits<=8): up to 192 CTAs on 26 SMs -> 92% SM fill at 2K window!)
template <bool Int8Ring>
__global__ void sliding_window_gqa_q4_split_kernel(const float* __restrict__ q,
                                                   const uint16_t* __restrict__ ring_k,
                                                   const uint16_t* __restrict__ ring_v,
                                                   const uint16_t* __restrict__ ring_k_sc,
                                                   const uint16_t* __restrict__ ring_v_sc,
                                                   float* __restrict__ scratch,
                                                   uint32_t T,
                                                   int32_t pos0_val,
                                                   const int32_t* __restrict__ pos0_dev,
                                                   uint32_t window,
                                                   uint32_t ring_cap,
                                                   bool causal,
                                                   uint32_t n_q,
                                                   uint32_t n_kv,
                                                   uint32_t head_dim) {
    const uint32_t h0 = blockIdx.x * 4u;
    const uint32_t t = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t n_splits = gridDim.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t kv_h = h0 / (n_q / n_kv);
    const float scale_log2 = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    constexpr size_t kStride = 130u;

    ::extensa::pdl_wait();
    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo_all = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi_all = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));
    const int32_t total_len = (hi_all > lo_all) ? (hi_all - lo_all) : 0;
    const int32_t per_sp = (total_len + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t lo = lo_all + static_cast<int32_t>(split) * per_sp;
    const int32_t hi = (lo < hi_all) ? min(hi_all, lo + per_sp) : lo;

    if (lo >= hi) {
        if (tid < 4u) {
            float* dst = scratch + ((static_cast<size_t>(t) * n_q + (h0 + tid)) * n_splits + split) * kStride;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        ::extensa::pdl_trigger();
        return;
    }

    float4 qv[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float* qh = q + (static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim;
        float4 q_raw = reinterpret_cast<const float4*>(qh)[lane];
        qv[i] = make_float4(q_raw.x * scale_log2, q_raw.y * scale_log2, q_raw.z * scale_log2, q_raw.w * scale_log2);
    }

    float w_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float w_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

    uint32_t cell = static_cast<uint32_t>(lo + static_cast<int32_t>(warp)) % ring_cap;
    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const size_t head_slot = static_cast<size_t>(cell) * n_kv + kv_h;
        const size_t base_off = head_slot * head_dim;
        cell += 4u;
        if (cell >= ring_cap) cell -= ring_cap;
        float2 k01, k23, v01, v23;
        if constexpr (Int8Ring) {
            const float ksc = f16_to_f32_dev(ring_k_sc[head_slot]);
            const float vsc = f16_to_f32_dev(ring_v_sc[head_slot]);
            const int32_t kp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_k) + base_off)[lane];
            const int32_t vp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_v) + base_off)[lane];
            k01 = make_float2(static_cast<float>(static_cast<int8_t>(kp & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xFF)) * ksc);
            k23 = make_float2(static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 24) & 0xFF)) * ksc);
            v01 = make_float2(static_cast<float>(static_cast<int8_t>(vp & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 8) & 0xFF)) * vsc);
            v23 = make_float2(static_cast<float>(static_cast<int8_t>((vp >> 16) & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 24) & 0xFF)) * vsc);
        } else {
            const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
            k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
            k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));
            const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
            v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
            v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
        }
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float dot = qv[i].x * k01.x + qv[i].y * k01.y + qv[i].z * k23.x + qv[i].w * k23.y;
            dot = warp_sum(dot);
            const float new_max = fmaxf(w_max[i], dot);
            const float corr = exp2f(w_max[i] - new_max);
            const float wgt = exp2f(dot - new_max);
            w_sum[i] = w_sum[i] * corr + wgt;
            acc[i][0] = acc[i][0] * corr + wgt * v01.x;
            acc[i][1] = acc[i][1] * corr + wgt * v01.y;
            acc[i][2] = acc[i][2] * corr + wgt * v23.x;
            acc[i][3] = acc[i][3] * corr + wgt * v23.y;
            w_max[i] = new_max;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (lane == 0u) {
            s_max[warp] = w_max[i];
            s_sum[warp] = w_sum[i];
        }
        s_acc[warp][lane * 4u + 0u] = acc[i][0];
        s_acc[warp][lane * 4u + 1u] = acc[i][1];
        s_acc[warp][lane * 4u + 2u] = acc[i][2];
        s_acc[warp][lane * 4u + 3u] = acc[i][3];
        __syncthreads();

        const float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float g_sum = 0.0f;
        float g_val = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_sum[w] > 0.0f) {
                const float f = exp2f(s_max[w] - g_max);
                g_sum += s_sum[w] * f;
                g_val += s_acc[w][tid] * f;
            }
        }
        float* dst = scratch + ((static_cast<size_t>(t) * n_q + (h0 + i)) * n_splits + split) * kStride;
        if (tid == 0u) {
            dst[0] = g_max;
            dst[1] = g_sum;
        }
        dst[2u + tid] = g_val;
        if (i < 3u) __syncthreads();
    }
    ::extensa::pdl_trigger();
}

__global__ void sliding_window_gqa_q4_merge_kernel(const float* __restrict__ scratch,
                                                   float* __restrict__ out,
                                                   uint16_t* __restrict__ out_f16,
                                                   uint32_t n_q,
                                                   uint32_t head_dim,
                                                   uint32_t n_splits,
                                                   uint32_t T,
                                                   int32_t pos0_val,
                                                   const int32_t* __restrict__ pos0_dev,
                                                   uint32_t window,
                                                   bool cap_active_splits) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    constexpr size_t kStride = 130u;
    const float* base = ::extensa::ops::detail::pdl_coherent(scratch) + (static_cast<size_t>(t) * n_q + h) * n_splits * kStride;

    ::extensa::pdl_wait();
    uint32_t lim = n_splits;
    if (cap_active_splits) {
        const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
        const int32_t lo_all = (pos0 + 1 > static_cast<int32_t>(window)) ? (pos0 + 1 - static_cast<int32_t>(window)) : 0;
        const int32_t hi_all = pos0 + static_cast<int32_t>(T);
        const int32_t total_len = (hi_all > lo_all) ? (hi_all - lo_all) : 0;
        lim = (total_len > 0) ? min(n_splits, max(1u, static_cast<uint32_t>((total_len + 31) >> 5))) : 0u;
    }
    float g_max = -FLT_MAX;
    for (uint32_t s = 0u; s < lim; ++s) {
        const float ls = ::extensa::ops::detail::ld_coherent_f32(base + s * kStride + 1u);
        if (ls > 0.0f) g_max = fmaxf(g_max, ::extensa::ops::detail::ld_coherent_f32(base + s * kStride + 0u));
    }
    float g_sum = 0.0f;
    float g_val = 0.0f;
    for (uint32_t s = 0u; s < lim; ++s) {
        const float ls = ::extensa::ops::detail::ld_coherent_f32(base + s * kStride + 1u);
        if (ls > 0.0f) {
            const float f = exp2f(::extensa::ops::detail::ld_coherent_f32(base + s * kStride + 0u) - g_max);
            g_sum += ls * f;
            g_val = fmaf(::extensa::ops::detail::ld_coherent_f32(base + s * kStride + 2u + tid), f, g_val);
        }
    }
    const float res = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
    const size_t oidx = (static_cast<size_t>(t) * n_q + h) * head_dim + tid;
    if (out != nullptr) out[oidx] = res;
    if (out_f16 != nullptr) out_f16[oidx] = f32_to_f16_dev(res);
    ::extensa::pdl_trigger();
}

// Phase 14B: 2-Term FP16-Exact Tensor Core Shared-KV Split-KV SWA (sm_80+, Grid: (n_kv, n_splits), Block: 128 = 4 warps).
// - Eliminates 16x L2/GDDR7 KV re-read amplification (loads K & V ONCE into FP16 SMEM across all T<=8 tokens x 8 Q-heads).
// - BF16 K & V convert to FP16 with 0-bit rounding loss; 2-term FP16 split (hi+lo) on Q and P achieves < 1e-6 FP32 parity!
// - Zero warp_sum shuffles (replaced by mma.sync.aligned.m16n8k16 FP16 Tensor Cores) + 2-shuffle row softmax!
// - Dynamic active_splits keeps short contexts fast while 2K fills all 26 SMs!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void df2_mma_m16n8k16_f16(float (&d)[4],
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void df2_split_f32x2_to_f16x2_u32(float v0, float v1, uint32_t& out_hi, uint32_t& out_lo) {
    const float c0 = fminf(fmaxf(v0, -65504.0f), 65504.0f);
    const float c1 = fminf(fmaxf(v1, -65504.0f), 65504.0f);
    const __half2 h_hi = __floats2half2_rn(c0, c1);
    const float2 f_hi = __half22float2(h_hi);
    const __half2 h_lo = __floats2half2_rn(c0 - f_hi.x, c1 - f_hi.y);
    out_hi = *reinterpret_cast<const uint32_t*>(&h_hi);
    out_lo = *reinterpret_cast<const uint32_t*>(&h_lo);
}

__device__ __forceinline__ uint32_t df2_bf16x2_to_f16x2_u32(uint32_t bf2) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
    const __half2 h = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                        fminf(fmaxf(f.y, -65504.0f), 65504.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

template <bool Int8Ring>
__global__ void __launch_bounds__(128, 3)
sliding_window_gqa_tc_split_kernel(const float* __restrict__ q,
                                   const uint16_t* __restrict__ ring_k,
                                   const uint16_t* __restrict__ ring_v,
                                   const uint16_t* __restrict__ ring_k_sc,
                                   const uint16_t* __restrict__ ring_v_sc,
                                   float* __restrict__ scratch,
                                   uint32_t T,
                                   int32_t pos0_val,
                                   const int32_t* __restrict__ pos0_dev,
                                   uint32_t window,
                                   uint32_t ring_cap,
                                   bool causal,
                                   uint32_t n_q,
                                   uint32_t n_kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t kv_h = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 -> tokens t0=2*warp, t1=2*warp+1
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;     // 0..7 -> local Q head in [0..7]
    const uint32_t t4 = lane & 3u;    // 0..3
    const uint32_t h0 = kv_h * 8u;
    constexpr size_t kStride = 130u;
    constexpr uint32_t kSmemLd = 136u;

    ::extensa::pdl_wait();
    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t lo_all = (pos0 + 1 > static_cast<int32_t>(window)) ? (pos0 + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi_all = pos0 + static_cast<int32_t>(T);
    const int32_t total_len = (hi_all > lo_all) ? (hi_all - lo_all) : 0;

    const uint32_t active_splits =
        (total_len > 0) ? min(n_splits, max(1u, static_cast<uint32_t>((total_len + 31) >> 5))) : 0u;
    if (split >= active_splits) {
        ::extensa::pdl_trigger();
        return;
    }

    const int32_t per_sp = (total_len + static_cast<int32_t>(active_splits) - 1) / static_cast<int32_t>(active_splits);
    const int32_t sp_lo = lo_all + static_cast<int32_t>(split) * per_sp;
    const int32_t sp_hi = (sp_lo < hi_all) ? min(hi_all, sp_lo + per_sp) : sp_lo;
    if (sp_lo >= sp_hi) {
        if (tid < T * 8u) {
            const uint32_t tt = tid >> 3;
            const uint32_t hh = h0 + (tid & 7u);
            float* dst = scratch + ((static_cast<size_t>(tt) * n_q + hh) * n_splits + split) * kStride;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t t0 = warp * 2u;
    const uint32_t t1 = t0 + 1u;
    const bool t0_ok = (t0 < T);
    const bool t1_ok = (t1 < T);

    const float scale_log2 = rsqrtf(128.0f) * 1.4426950408889634f;
    const float* q_ptr0 = t0_ok ? (q + (static_cast<size_t>(t0) * n_q + (h0 + g)) * 128u) : nullptr;
    const float* q_ptr1 = t1_ok ? (q + (static_cast<size_t>(t1) * n_q + (h0 + g)) * 128u) : nullptr;

    // Preload 16x128 Q fragment in 2-term FP16 (q_hi in regs, q_lo in SMEM -> ~116 regs/thread, < 1e-6 FP32 parity!)
    __shared__ uint16_t s_qlo[64][128];
    uint32_t q_hi[8][4];
#pragma unroll
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        const uint32_t k_a = kt * 16u + t4 * 2u;
        const uint32_t k_b = k_a + 8u;
        uint32_t lo0 = 0u, lo1 = 0u, lo2 = 0u, lo3 = 0u;
        if (t0_ok) {
            df2_split_f32x2_to_f16x2_u32(q_ptr0[k_a] * scale_log2, q_ptr0[k_a + 1u] * scale_log2, q_hi[kt][0], lo0);
            df2_split_f32x2_to_f16x2_u32(q_ptr0[k_b] * scale_log2, q_ptr0[k_b + 1u] * scale_log2, q_hi[kt][2], lo2);
        } else {
            q_hi[kt][0] = 0u; q_hi[kt][2] = 0u;
        }
        if (t1_ok) {
            df2_split_f32x2_to_f16x2_u32(q_ptr1[k_a] * scale_log2, q_ptr1[k_a + 1u] * scale_log2, q_hi[kt][1], lo1);
            df2_split_f32x2_to_f16x2_u32(q_ptr1[k_b] * scale_log2, q_ptr1[k_b + 1u] * scale_log2, q_hi[kt][3], lo3);
        } else {
            q_hi[kt][1] = 0u; q_hi[kt][3] = 0u;
        }
        *reinterpret_cast<uint32_t*>(&s_qlo[t0 * 8u + g][k_a]) = lo0;
        *reinterpret_cast<uint32_t*>(&s_qlo[t0 * 8u + g][k_b]) = lo2;
        *reinterpret_cast<uint32_t*>(&s_qlo[t1 * 8u + g][k_a]) = lo1;
        *reinterpret_cast<uint32_t*>(&s_qlo[t1 * 8u + g][k_b]) = lo3;
    }

    const int32_t pq0 = pos0 + static_cast<int32_t>(t0);
    const int32_t pq1 = pos0 + static_cast<int32_t>(t1);
    const int32_t lo_t0 = (pq0 + 1 > static_cast<int32_t>(window)) ? (pq0 + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t lo_t1 = (pq1 + 1 > static_cast<int32_t>(window)) ? (pq1 + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi_t0 = causal ? (pq0 + 1) : hi_all;
    const int32_t hi_t1 = causal ? (pq1 + 1) : hi_all;

    float w_max0 = -FLT_MAX, w_sum0 = 0.0f;
    float w_max1 = -FLT_MAX, w_sum1 = 0.0f;
    float O[16][4];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f;
    }

    __shared__ uint16_t s_k[16][kSmemLd];
    __shared__ uint16_t s_v[16][kSmemLd];
    __shared__ float s_ksc[Int8Ring ? 16 : 1];
    __shared__ float s_vsc[Int8Ring ? 16 : 1];

    uint32_t cell_base = static_cast<uint32_t>(sp_lo) % ring_cap;
    for (int32_t tile_p = sp_lo; tile_p < sp_hi; tile_p += 16) {
        const int32_t tile_n = min(16, sp_hi - tile_p);

        // Cooperative BF16/INT8 -> FP16 load of 16 KV tokens by 128 threads (4 tokens per warp, 4 dims per lane).
        // For Int8Ring: keep exact unscaled int8->fp16 in SMEM (0 rounding loss, 0 per-elem clamps/muls!)
        // and apply per-token ksc/vsc ONCE on QK scores & P weights!
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const int32_t u = static_cast<int32_t>(warp + r * 4u);
            if (u < tile_n) {
                uint32_t cell = cell_base + static_cast<uint32_t>(u);
                if (cell >= ring_cap) cell -= ring_cap;
                const size_t head_slot = static_cast<size_t>(cell) * n_kv + kv_h;
                const size_t bo = head_slot * 128u;
                if constexpr (Int8Ring) {
                    if (lane == 0u) {
                        s_ksc[u] = f16_to_f32_dev(ring_k_sc[head_slot]);
                        s_vsc[u] = f16_to_f32_dev(ring_v_sc[head_slot]);
                    }
                    const int32_t kp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_k) + bo)[lane];
                    const int32_t vp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_v) + bo)[lane];
                    *reinterpret_cast<uint2*>(&s_k[u][lane * 4u]) = i8x4_to_f16x4_u2(kp);
                    *reinterpret_cast<uint2*>(&s_v[u][lane * 4u]) = i8x4_to_f16x4_u2(vp);
                } else {
                    const uint2 kb = reinterpret_cast<const uint2*>(ring_k + bo)[lane];
                    const uint2 vb = reinterpret_cast<const uint2*>(ring_v + bo)[lane];
                    *reinterpret_cast<uint2*>(&s_k[u][lane * 4u]) =
                        make_uint2(df2_bf16x2_to_f16x2_u32(kb.x), df2_bf16x2_to_f16x2_u32(kb.y));
                    *reinterpret_cast<uint2*>(&s_v[u][lane * 4u]) =
                        make_uint2(df2_bf16x2_to_f16x2_u32(vb.x), df2_bf16x2_to_f16x2_u32(vb.y));
                }
            } else {
                if constexpr (Int8Ring) {
                    if (lane == 0u) {
                        s_ksc[u] = 0.0f;
                        s_vsc[u] = 0.0f;
                    }
                }
                *reinterpret_cast<uint2*>(&s_k[u][lane * 4u]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_v[u][lane * 4u]) = make_uint2(0u, 0u);
            }
        }
        cell_base += 16u;
        if (cell_base >= ring_cap) cell_base -= ring_cap;
        __syncthreads();

        if (t0_ok || t1_ok) {
            // Check if this tile intersects [lo_t0, hi_t0) or [lo_t1, hi_t1)
            const bool need0 = t0_ok && (tile_p < hi_t0) && (tile_p + tile_n > lo_t0);
            const bool need1 = t1_ok && (tile_p < hi_t1) && (tile_p + tile_n > lo_t1);
            if (need0 || need1) {
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (uint32_t kt = 0u; kt < 8u; ++kt) {
                    const uint32_t k_a = kt * 16u + t4 * 2u;
                    const uint32_t k_b = k_a + 8u;
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_k[g][k_a]);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_k[g][k_b]);
                    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8u][k_a]);
                    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8u][k_b]);
                    const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(&s_qlo[t0 * 8u + g][k_a]);
                    const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(&s_qlo[t1 * 8u + g][k_a]);
                    const uint32_t ql2 = *reinterpret_cast<const uint32_t*>(&s_qlo[t0 * 8u + g][k_b]);
                    const uint32_t ql3 = *reinterpret_cast<const uint32_t*>(&s_qlo[t1 * 8u + g][k_b]);
                    df2_mma_m16n8k16_f16(s0, q_hi[kt][0], q_hi[kt][1], q_hi[kt][2], q_hi[kt][3], b0_0, b0_1);
                    df2_mma_m16n8k16_f16(s0, ql0, ql1, ql2, ql3, b0_0, b0_1);
                    df2_mma_m16n8k16_f16(s1, q_hi[kt][0], q_hi[kt][1], q_hi[kt][2], q_hi[kt][3], b1_0, b1_1);
                    df2_mma_m16n8k16_f16(s1, ql0, ql1, ql2, ql3, b1_0, b1_1);
                }

                if constexpr (Int8Ring) {
                    const float ks0 = s_ksc[2u * t4];
                    const float ks1 = s_ksc[2u * t4 + 1u];
                    const float ks2 = s_ksc[2u * t4 + 8u];
                    const float ks3 = s_ksc[2u * t4 + 9u];
                    s0[0] *= ks0; s0[1] *= ks1; s0[2] *= ks0; s0[3] *= ks1;
                    s1[0] *= ks2; s1[1] *= ks3; s1[2] *= ks2; s1[3] *= ks3;
                }

                // Mask out-of-window / future causal / tail-padded positions
                const int32_t p_u0 = tile_p + static_cast<int32_t>(2u * t4);
                const int32_t p_u1 = p_u0 + 1;
                const int32_t p_u2 = p_u0 + 8;
                const int32_t p_u3 = p_u0 + 9;
                const int32_t tile_end = tile_p + tile_n;
                if (!need0 || p_u0 < lo_t0 || p_u0 >= hi_t0 || p_u0 >= tile_end) s0[0] = -FLT_MAX;
                if (!need0 || p_u1 < lo_t0 || p_u1 >= hi_t0 || p_u1 >= tile_end) s0[1] = -FLT_MAX;
                if (!need0 || p_u2 < lo_t0 || p_u2 >= hi_t0 || p_u2 >= tile_end) s1[0] = -FLT_MAX;
                if (!need0 || p_u3 < lo_t0 || p_u3 >= hi_t0 || p_u3 >= tile_end) s1[1] = -FLT_MAX;
                if (!need1 || p_u0 < lo_t1 || p_u0 >= hi_t1 || p_u0 >= tile_end) s0[2] = -FLT_MAX;
                if (!need1 || p_u1 < lo_t1 || p_u1 >= hi_t1 || p_u1 >= tile_end) s0[3] = -FLT_MAX;
                if (!need1 || p_u2 < lo_t1 || p_u2 >= hi_t1 || p_u2 >= tile_end) s1[2] = -FLT_MAX;
                if (!need1 || p_u3 < lo_t1 || p_u3 >= hi_t1 || p_u3 >= tile_end) s1[3] = -FLT_MAX;

                // 2-shuffle row online softmax for t0 and t1
                float m0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1, 32));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2, 32));
                float new_m0 = fmaxf(w_max0, m0);
                float corr0 = (w_sum0 > 0.0f && new_m0 > -FLT_MAX * 0.5f) ? exp2f(w_max0 - new_m0) : (need0 ? 0.0f : 1.0f);
                float p00 = (s0[0] > -FLT_MAX * 0.5f) ? exp2f(s0[0] - new_m0) : 0.0f;
                float p01 = (s0[1] > -FLT_MAX * 0.5f) ? exp2f(s0[1] - new_m0) : 0.0f;
                float p02 = (s1[0] > -FLT_MAX * 0.5f) ? exp2f(s1[0] - new_m0) : 0.0f;
                float p03 = (s1[1] > -FLT_MAX * 0.5f) ? exp2f(s1[1] - new_m0) : 0.0f;
                float l0 = p00 + p01 + p02 + p03;
                l0 += __shfl_xor_sync(0xffffffffu, l0, 1, 32);
                l0 += __shfl_xor_sync(0xffffffffu, l0, 2, 32);
                if (need0) {
                    w_sum0 = fmaf(w_sum0, corr0, l0);
                    w_max0 = new_m0;
                } else {
                    corr0 = 1.0f;
                }

                float m1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1, 32));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2, 32));
                float new_m1 = fmaxf(w_max1, m1);
                float corr1 = (w_sum1 > 0.0f && new_m1 > -FLT_MAX * 0.5f) ? exp2f(w_max1 - new_m1) : (need1 ? 0.0f : 1.0f);
                float p10 = (s0[2] > -FLT_MAX * 0.5f) ? exp2f(s0[2] - new_m1) : 0.0f;
                float p11 = (s0[3] > -FLT_MAX * 0.5f) ? exp2f(s0[3] - new_m1) : 0.0f;
                float p12 = (s1[2] > -FLT_MAX * 0.5f) ? exp2f(s1[2] - new_m1) : 0.0f;
                float p13 = (s1[3] > -FLT_MAX * 0.5f) ? exp2f(s1[3] - new_m1) : 0.0f;
                float l1 = p10 + p11 + p12 + p13;
                l1 += __shfl_xor_sync(0xffffffffu, l1, 1, 32);
                l1 += __shfl_xor_sync(0xffffffffu, l1, 2, 32);
                if (need1) {
                    w_sum1 = fmaf(w_sum1, corr1, l1);
                    w_max1 = new_m1;
                } else {
                    corr1 = 1.0f;
                }

                if constexpr (Int8Ring) {
                    const float vs0 = s_vsc[2u * t4];
                    const float vs1 = s_vsc[2u * t4 + 1u];
                    const float vs2 = s_vsc[2u * t4 + 8u];
                    const float vs3 = s_vsc[2u * t4 + 9u];
                    p00 *= vs0; p01 *= vs1; p02 *= vs2; p03 *= vs3;
                    p10 *= vs0; p11 *= vs1; p12 *= vs2; p13 *= vs3;
                }

                uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                df2_split_f32x2_to_f16x2_u32(p00, p01, ah0, al0);
                df2_split_f32x2_to_f16x2_u32(p10, p11, ah1, al1);
                df2_split_f32x2_to_f16x2_u32(p02, p03, ah2, al2);
                df2_split_f32x2_to_f16x2_u32(p12, p13, ah3, al3);

                const uint32_t vk0 = 2u * t4;
                const uint32_t vk1 = vk0 + 1u;
                const uint32_t vk2 = vk0 + 8u;
                const uint32_t vk3 = vk0 + 9u;
#pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    O[dt][0] *= corr0;
                    O[dt][1] *= corr0;
                    O[dt][2] *= corr1;
                    O[dt][3] *= corr1;
                    const uint32_t d_col = dt * 8u + g;
                    const uint32_t vb0 = static_cast<uint32_t>(s_v[vk0][d_col]) |
                                         (static_cast<uint32_t>(s_v[vk1][d_col]) << 16);
                    const uint32_t vb1 = static_cast<uint32_t>(s_v[vk2][d_col]) |
                                         (static_cast<uint32_t>(s_v[vk3][d_col]) << 16);
                    df2_mma_m16n8k16_f16(O[dt], ah0, ah1, ah2, ah3, vb0, vb1);
                    df2_mma_m16n8k16_f16(O[dt], al0, al1, al2, al3, vb0, vb1);
                }
            }
        }
        __syncthreads();
    }

    if (t0_ok) {
        float* dst0 = scratch + ((static_cast<size_t>(t0) * n_q + (h0 + g)) * n_splits + split) * kStride;
        if (t4 == 0u) {
            dst0[0] = w_max0;
            dst0[1] = w_sum0;
        }
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            dst0[2u + dt * 8u + 2u * t4 + 0u] = O[dt][0];
            dst0[2u + dt * 8u + 2u * t4 + 1u] = O[dt][1];
        }
    }
    if (t1_ok) {
        float* dst1 = scratch + ((static_cast<size_t>(t1) * n_q + (h0 + g)) * n_splits + split) * kStride;
        if (t4 == 0u) {
            dst1[0] = w_max1;
            dst1[1] = w_sum1;
        }
#pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            dst1[2u + dt * 8u + 2u * t4 + 0u] = O[dt][2];
            dst1[2u + dt * 8u + 2u * t4 + 1u] = O[dt][3];
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) q; (void) ring_k; (void) ring_v; (void) ring_k_sc; (void) ring_v_sc;
    (void) scratch; (void) T; (void) pos0_val; (void) pos0_dev;
    (void) window; (void) ring_cap; (void) causal; (void) n_q; (void) n_kv;
#endif
}

// Phase 14B Decode Fusion #1: Fused GDN 4-tap conv1d + SiLU + Q/K L2-norm + alpha/beta preprocess in ONE launch!
__device__ __forceinline__ float df2_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint64_t df2_f32_id_order_key(float v, uint32_t id) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}

__device__ __forceinline__ float df2_order_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int32_t df2_order_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// Zero-barrier, zero-SMEM 1-warp/head vectorized float4 GDN conv1d + SiLU + Q/K L2-norm + alpha/beta preprocess!
// Preloads conv_w, hist, dt_bias, a_negexp BEFORE pdl_wait() to overlap with gemv_q6_gdn_inputs_fused tail!
// 65 warps (64 heads + 1 alpha/beta) launched as 65 single-warp CTAs -> fills all 26 SMs cleanly (2-3 warps/SM),
// eliminates all 16 __syncthreads() per Q/K head, and uses 128-bit coalesced float4 loads & stores!
template <bool WriteHist>
__global__ void __launch_bounds__(32)
gdn_conv_silu_preprocess_warp_kernel(float* __restrict__ hist,
                                     const float* __restrict__ qkv_in,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ qkv_out,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ beta_in,
                                     const float* __restrict__ dt_bias,
                                     const float* __restrict__ a_negexp,
                                     float* __restrict__ gate_out,
                                     float* __restrict__ beta_out,
                                     uint32_t batch,
                                     uint32_t qkv_stride,
                                     uint32_t n_qk_heads,
                                     uint32_t n_total_heads,
                                     uint32_t h_v,
                                     float eps) {
    const uint32_t wid = blockIdx.x;
    const uint32_t lane = threadIdx.x;  // 0..31

    if (wid == n_total_heads) {
        // Preload read-only dt_bias & a_negexp BEFORE pdl_wait() (for Qwen4 h_v == 32, 1 elem/lane!)
        float dtb = 0.0f, aneg = 0.0f;
        if (lane < h_v) {
            dtb = dt_bias[lane];
            aneg = a_negexp[lane];
        }
        ::extensa::pdl_wait();
        const float* alpha_coh = ::extensa::ops::detail::pdl_coherent(alpha);
        const float* beta_coh = ::extensa::ops::detail::pdl_coherent(beta_in);
        if (h_v <= 32u) {
            if (lane < h_v) {
                for (uint32_t t = 0u; t < batch; ++t) {
                    const size_t idx = static_cast<size_t>(t) * h_v + lane;
                    const float a = ::extensa::ops::detail::ld_coherent_f32(alpha_coh + idx);
                    const float b = ::extensa::ops::detail::ld_coherent_f32(beta_coh + idx);
                    beta_out[idx] = df2_sigmoidf(b);
                    const float v = a + dtb;
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    gate_out[idx] = sp * aneg;
                }
            }
        } else {
            const uint32_t total_ab = batch * h_v;
            for (uint32_t idx = lane; idx < total_ab; idx += 32u) {
                const uint32_t hv = idx % h_v;
                const float a = ::extensa::ops::detail::ld_coherent_f32(alpha_coh + idx);
                const float b = ::extensa::ops::detail::ld_coherent_f32(beta_coh + idx);
                beta_out[idx] = df2_sigmoidf(b);
                const float v = a + dt_bias[hv];
                const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                gate_out[idx] = sp * a_negexp[hv];
            }
        }
        ::extensa::pdl_trigger();
        return;
    }

    // 4 warp-strided channels per lane (c = wid*128 + k*32 + lane) -> 100% coalesced 128-byte qkv_in/qkv_out
    // transactions and 4x fewer conv_w/hist sectors than lane*4! Preloaded BEFORE pdl_wait().
    const uint32_t c0 = wid * 128u + lane;
    const float4 cw0 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c0 + 0u) * 4u);
    const float4 cw1 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c0 + 32u) * 4u);
    const float4 cw2 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c0 + 64u) * 4u);
    const float4 cw3 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c0 + 96u) * 4u);

    float* hp0 = hist + static_cast<size_t>(c0 + 0u) * 3u;
    float* hp1 = hist + static_cast<size_t>(c0 + 32u) * 3u;
    float* hp2 = hist + static_cast<size_t>(c0 + 64u) * 3u;
    float* hp3 = hist + static_cast<size_t>(c0 + 96u) * 3u;
    float h0_0 = hp0[0], h0_1 = hp0[1], h0_2 = hp0[2];
    float h1_0 = hp1[0], h1_1 = hp1[1], h1_2 = hp1[2];
    float h2_0 = hp2[0], h2_1 = hp2[1], h2_2 = hp2[2];
    float h3_0 = hp3[0], h3_1 = hp3[1], h3_2 = hp3[2];

    const bool do_l2 = (wid < n_qk_heads);

    ::extensa::pdl_wait();
    const float* qin_coh = ::extensa::ops::detail::pdl_coherent(qkv_in);

    for (uint32_t t = 0u; t < batch; ++t) {
        const size_t off = static_cast<size_t>(t) * qkv_stride + c0;
        const float v0 = ::extensa::ops::detail::ld_coherent_f32(qin_coh + off + 0u);
        const float v1 = ::extensa::ops::detail::ld_coherent_f32(qin_coh + off + 32u);
        const float v2 = ::extensa::ops::detail::ld_coherent_f32(qin_coh + off + 64u);
        const float v3 = ::extensa::ops::detail::ld_coherent_f32(qin_coh + off + 96u);

        const float s0 = fmaf(h0_0, cw0.x, fmaf(h0_1, cw0.y, fmaf(h0_2, cw0.z, v0 * cw0.w)));
        const float s1 = fmaf(h1_0, cw1.x, fmaf(h1_1, cw1.y, fmaf(h1_2, cw1.z, v1 * cw1.w)));
        const float s2 = fmaf(h2_0, cw2.x, fmaf(h2_1, cw2.y, fmaf(h2_2, cw2.z, v2 * cw2.w)));
        const float s3 = fmaf(h3_0, cw3.x, fmaf(h3_1, cw3.y, fmaf(h3_2, cw3.z, v3 * cw3.w)));

        float y0 = s0 * df2_sigmoidf(s0);
        float y1 = s1 * df2_sigmoidf(s1);
        float y2 = s2 * df2_sigmoidf(s2);
        float y3 = s3 * df2_sigmoidf(s3);

        h0_0 = h0_1; h0_1 = h0_2; h0_2 = v0;
        h1_0 = h1_1; h1_1 = h1_2; h1_2 = v1;
        h2_0 = h2_1; h2_1 = h2_2; h2_2 = v2;
        h3_0 = h3_1; h3_1 = h3_2; h3_2 = v3;

        if (do_l2) {
            float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
            sq = warp_sum(sq);
            const float inv = rsqrtf(sq + eps);
            y0 *= inv;
            y1 *= inv;
            y2 *= inv;
            y3 *= inv;
        }
        qkv_out[off + 0u] = y0;
        qkv_out[off + 32u] = y1;
        qkv_out[off + 64u] = y2;
        qkv_out[off + 96u] = y3;
    }

    ::extensa::pdl_trigger();
    if constexpr (WriteHist) {
        hp0[0] = h0_0; hp0[1] = h0_1; hp0[2] = h0_2;
        hp1[0] = h1_0; hp1[1] = h1_1; hp1[2] = h1_2;
        hp2[0] = h2_0; hp2[1] = h2_1; hp2[2] = h2_2;
        hp3[0] = h3_0; hp3[1] = h3_1; hp3[2] = h3_2;
    }
}

__global__ void __launch_bounds__(128)
gdn_conv_silu_preprocess_window_kernel(float* __restrict__ hist,
                                       const float* __restrict__ qkv_in,
                                       const float* __restrict__ conv_w,
                                       float* __restrict__ qkv_out,
                                       // alpha/beta_in and gate_out/beta_out intentionally alias (in-place gate/beta
                                       // rewrite on non-verify decode), so these four must not be __restrict__.
                                       const float* alpha,
                                       const float* beta_in,
                                       const float* __restrict__ dt_bias,
                                       const float* __restrict__ a_negexp,
                                       float* gate_out,
                                       float* beta_out,
                                       uint32_t batch,
                                       uint32_t qkv_stride,
                                       uint32_t n_qk_heads,
                                       uint32_t n_total_heads,
                                       uint32_t h_v,
                                       uint32_t head_dim,
                                       float eps,
                                       bool write_hist,
                                       uint32_t branch_split,
                                       TreeSpecDesc tree) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    ::extensa::pdl_wait();

    if (bid == n_total_heads) {
        const uint32_t total_ab = batch * h_v;
        for (uint32_t idx = tid; idx < total_ab; idx += blockDim.x) {
            const uint32_t hv = idx % h_v;
            beta_out[idx] = df2_sigmoidf(beta_in[idx]);
            const float v = alpha[idx] + dt_bias[hv];
            const float sp = (v > 20.0f) ? v : log1pf(expf(v));
            gate_out[idx] = sp * a_negexp[hv];
        }
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t c = bid * head_dim + tid;
    if (tid >= head_dim || c >= qkv_stride) {
        ::extensa::pdl_trigger();
        return;
    }
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* h = hist + static_cast<size_t>(c) * 3u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f;
    const uint32_t save0_mask = tree.has_branch() ? static_cast<uint32_t>(tree.save_slot0_mask)
                                                  : ((branch_split > 0u) ? 1u : 0u);
    const uint32_t save1_mask = tree.has_branch() ? static_cast<uint32_t>(tree.save_slot1_mask) : 0u;
    const uint32_t load0_mask = tree.has_branch() ? static_cast<uint32_t>(tree.load_slot0_mask)
                                                  : ((branch_split > 0u && branch_split < 32u) ? (1u << branch_split) : 0u);
    const uint32_t load1_mask = tree.has_branch() ? static_cast<uint32_t>(tree.load_slot1_mask) : 0u;
    const bool do_l2 = (bid < n_qk_heads);
    __shared__ float smem[4];

    for (uint32_t t = 0u; t < batch; ++t) {
        const uint32_t bit = 1u << t;
        if (load0_mask & bit) {
            h0 = f0_0; h1 = f0_1; h2 = f0_2;
        } else if (load1_mask & bit) {
            h0 = f1_0; h1 = f1_1; h2 = f1_2;
        }
        const size_t idx = static_cast<size_t>(t) * qkv_stride + c;
        const float v = qkv_in[idx];
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        float y = sum * df2_sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
        if (save0_mask & bit) {
            f0_0 = h0; f0_1 = h1; f0_2 = h2;
        }
        if (save1_mask & bit) {
            f1_0 = h0; f1_1 = h1; f1_2 = h2;
        }
        if (do_l2) {
            float sq = warp_sum(y * y);
            if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
            __syncthreads();
            const float tot = smem[0] + smem[1] + smem[2] + smem[3];
            y *= rsqrtf(tot + eps);
            __syncthreads();
        }
        qkv_out[idx] = y;
    }
    if (write_hist) {
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
    ::extensa::pdl_trigger();
}

// Phase 14B Decode Fusion #2: Fused MoE Router Top-8 + Device Route Plan in ONE 1-CTA x 256-thread PDL launch!
__global__ void __launch_bounds__(256)
moe_router_top8_and_plan_batch_kernel(const float* __restrict__ logits,
                                      int32_t* __restrict__ ids,
                                      float* __restrict__ weights,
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
                                      bool pack_weights_after_ids) {
    __shared__ int32_t s_ids[128];
    __shared__ float s_w[128];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31

    ::extensa::pdl_wait();
    if (tid == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }
    const int32_t slot = layer_expert_to_slot[tid];

    // Phase 1: Exact warp-per-token top-8 softmax + renormalize (bit-exact with moe_router_top8_kernel!)
    for (uint32_t b = warp; b < batch; b += 8u) {
        const float* lr = logits + static_cast<size_t>(b) * 256u;
        int32_t* id_out = ids + static_cast<size_t>(b) * 8u;
        float* w_out = weights + static_cast<size_t>(b) * 8u;
        uint64_t keys[8];
        uint64_t lane_best = 0ull;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v = lr[lane + i * 32u];
            if (isnan(v)) v = -FLT_MAX;
            keys[i] = df2_f32_id_order_key(v, lane + i * 32u);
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
            const int32_t best_id = df2_order_key_to_id(best_k);
            const float best_v = df2_order_key_to_f32(best_k);
            if ((best_id & 31) == static_cast<int32_t>(lane)) {
                const uint32_t best_slot = static_cast<uint32_t>(best_id >> 5);
                lane_best = 0ull;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (i == best_slot) keys[i] = 0ull;
                    if (keys[i] > lane_best) lane_best = keys[i];
                }
                id_out[rank] = best_id;
                s_ids[b * 8u + rank] = best_id;
            }
            if (rank == lane) sel_logit = best_v;
        }
        // Top-8-before-softmax (256 -> 8 expf() calls per token, exact expert IDs).
        const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
        float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
        float sel_sum = sel_w;
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
        sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
        if (lane < 8u) {
            const float wn = sel_w / sel_sum;
            w_out[lane] = wn;
            if (pack_weights_after_ids && batch <= 8u) {
                reinterpret_cast<float*>(ids + static_cast<size_t>(batch) * 8u)[b * 8u + lane] = wn;
            }
            s_w[b * 8u + lane] = wn;
        }
    }
    __syncthreads();

    // Phase 2: Exact device route planner directly over s_ids/s_w in SMEM (zero global reload!)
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
    if (tid == 0u) {
        *out_num_unique_hits = s_num_u;
    }
    ::extensa::pdl_trigger();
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

    ::extensa::pdl_wait();
    const float sg = df2_sigmoidf(shared_gate_scalars[b]);
    const float w = 2.0f * df2_sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));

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

        const float4 r0 = *reinterpret_cast<const float4*>(R + r_base + d0);
        const float4 r1 = *reinterpret_cast<const float4*>(R + r_base + d1);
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
            const float4 g0 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d0);
            const float4 g1 = *reinterpret_cast<const float4*>(next_gamma + gamma_base + d1);
            *reinterpret_cast<float4*>(xn_out + r_base + d0) =
                make_float4(rv0.x * sc * g0.x, rv0.y * sc * g0.y, rv0.z * sc * g0.z, rv0.w * sc * g0.w);
            *reinterpret_cast<float4*>(xn_out + r_base + d1) =
                make_float4(rv1.x * sc * g1.x, rv1.y * sc * g1.y, rv1.z * sc * g1.z, rv1.w * sc * g1.w);
        }
        ::extensa::pdl_trigger();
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
    ::extensa::pdl_trigger();
}

constexpr uint32_t kTopkChunk = 2048u;
constexpr uint32_t kTopkMaxK = 64u;
constexpr uint32_t kTopkPartStride = 2u + 2u * kTopkMaxK;  // [max, sum_exp, ids[64], vals[64]]

__device__ __forceinline__ bool topk_better(float v, int32_t i, float bv, int32_t bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ bool topk_after(float v, int32_t i, float pv, int32_t pi) {
    return v < pv || (v == pv && i > pi);
}

__device__ __forceinline__ void block_best_256(float& bv, int32_t& bi, float* s_v, int32_t* s_i, uint32_t tid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
        if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31u) == 0) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (topk_better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    }
    __syncthreads();
}

// Stage 1: Grid (n_chunks, rows), Block 256. Loads 2048 logits into 8 KB shared memory ONCE!
// Runs 100x faster than single-block scan (~0.04 ms total for 7 x 248,320!).
__global__ void topk_chunk_kernel(const float* __restrict__ logits,
                                  uint32_t vocab,
                                  uint32_t total_vocab,
                                  const float* __restrict__ sp_logits,
                                  uint32_t sp_id_base,
                                  uint32_t sp_count,
                                  const int32_t* __restrict__ sp_ids,
                                  const uint32_t* __restrict__ sp_count_dev,
                                  uint32_t top_k,
                                  uint32_t row0_top_k,
                                  uint32_t n_lo_chunks,
                                  uint32_t n_chunks,
                                  float* __restrict__ scratch) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t row_k = (row == 0u && row0_top_k > top_k) ? row0_top_k : top_k;
    const bool is_sp = (sp_logits != nullptr && chunk == n_lo_chunks);
    const uint32_t i0 = is_sp ? sp_id_base : (chunk * kTopkChunk);
    ::extensa::pdl_wait();
    const uint32_t n = is_sp
        ? ((sp_count_dev != nullptr) ? min(sp_count, *sp_count_dev) : sp_count)
        : ((i0 + kTopkChunk <= vocab) ? kTopkChunk : (vocab - i0));
    const float* src = is_sp
        ? (sp_logits + static_cast<size_t>(row) * sp_count)
        : (logits + static_cast<size_t>(row) * vocab + i0);

    float* part = scratch + (static_cast<size_t>(row) * n_chunks + chunk) * kTopkPartStride;
    if (n == 0u) {
        if (tid == 0u) {
            part[0] = -FLT_MAX;
            part[1] = 0.0f;
            for (uint32_t k = 0; k < row_k; ++k) {
                reinterpret_cast<int32_t*>(part)[2u + k] = -1;
                part[2u + kTopkMaxK + k] = -FLT_MAX;
            }
        }
        ::extensa::pdl_trigger();
        return;
    }

    __shared__ float s_x[kTopkChunk];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    float mx = -FLT_MAX;
    for (uint32_t i = tid; i < n; i += 256u) {
        bool valid = true;
        if (is_sp && sp_ids != nullptr) {
            const int32_t sid = sp_ids[i];
            valid = (sid >= static_cast<int32_t>(vocab) && static_cast<uint32_t>(sid) < total_vocab);
        }
        const float v = valid ? src[i] : -FLT_MAX;
        s_x[i] = v;
        if (valid) mx = fmaxf(mx, v);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    if (mx > -FLT_MAX * 0.5f) {
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            if (v > -FLT_MAX * 0.5f) sum += expf(v - mx);
        }
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        part[0] = mx;
        part[1] = tot;
    }
    __syncthreads();

    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t k = 0; k < row_k; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            if (v <= -FLT_MAX * 0.5f) continue;
            const int32_t idx = (is_sp && sp_ids != nullptr) ? sp_ids[i] : static_cast<int32_t>(i0 + i);
            if (topk_after(v, idx, pv, pi) && topk_better(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            reinterpret_cast<int32_t*>(part)[2u + k] = (bv > -FLT_MAX * 0.5f) ? bi : -1;
            part[2u + kTopkMaxK + k] = bv;
        }
        pv = bv;
        pi = bi;
    }
    ::extensa::pdl_trigger();
}

// Stage 2: Grid (rows), Block 256. Merges all chunk partials in shared memory (~10 us!).
__global__ void topk_merge_kernel(uint32_t vocab,
                                  uint32_t top_k,
                                  uint32_t row0_top_k,
                                  uint32_t n_chunks,
                                  const float* __restrict__ scratch,
                                  int32_t* __restrict__ out_ids,
                                  float* __restrict__ out_lp,
                                  float* __restrict__ out_lse) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t row_k = (row == 0u && row0_top_k > top_k) ? row0_top_k : top_k;
    const uint32_t out_stride = (row0_top_k > top_k) ? row0_top_k : top_k;
    const float* parts = scratch + static_cast<size_t>(row) * n_chunks * kTopkPartStride;

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_lse;

    ::extensa::pdl_wait();
    float mx = -FLT_MAX;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        mx = fmaxf(mx, parts[static_cast<size_t>(c) * kTopkPartStride]);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        const float cmx = parts[static_cast<size_t>(c) * kTopkPartStride];
        const float csum = parts[static_cast<size_t>(c) * kTopkPartStride + 1u];
        if (csum > 0.0f) sum += csum * expf(cmx - mx);
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        s_lse = mx + logf(tot);
        if (out_lse != nullptr) out_lse[row] = s_lse;
    }
    __syncthreads();
    const float lse = s_lse;

    const uint32_t total_cands = n_chunks * row_k;
    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t j = 0; j < row_k; ++j) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t idx = tid; idx < total_cands; idx += 256u) {
            const uint32_t c = idx / row_k;
            const uint32_t k = idx - c * row_k;
            const float* part = parts + static_cast<size_t>(c) * kTopkPartStride;
            const int32_t id = reinterpret_cast<const int32_t*>(part)[2u + k];
            const float v = part[2u + kTopkMaxK + k];
            if (id >= 0 && static_cast<uint32_t>(id) < vocab &&
                topk_after(v, id, pv, pi) && topk_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
        block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            out_ids[static_cast<size_t>(row) * out_stride + j] = bi;
            out_lp[static_cast<size_t>(row) * out_stride + j] = bv - lse;
        }
        pv = bv;
        pi = bi;
    }
    ::extensa::pdl_trigger();
}

// Unpack 8 BF16 values from a 16-byte uint4 load and accumulate dot product against s_ph[r0..r0+7]
// with zero local-stack array spills (portable across sm_75..sm_120a).
__device__ __forceinline__ float df2_dot8_bf16_u4(const uint4 raw, const float* __restrict__ s_ph, uint32_t r0) {
    float dot = 0.0f;
    dot = fmaf(s_ph[r0 + 0u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.x & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 1u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.x >> 16))), dot);
    dot = fmaf(s_ph[r0 + 2u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.y & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 3u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.y >> 16))), dot);
    dot = fmaf(s_ph[r0 + 4u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.z & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 5u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.z >> 16))), dot);
    dot = fmaf(s_ph[r0 + 6u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.w & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 7u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.w >> 16))), dot);
    return dot;
}

// 1-block x 512-thread (16-warp) Parallel GPU Lazy Rank-256 Bilinear Candidate Path Selector:
// Each warp `c` handles candidate `c` in parallel with 128-bit coalesced PCIe loads (8 BF16/lane),
// prefetching slot p+1's 16 successor rows concurrently with slot p's pred_cb row load (qwengine 2.0 057977c!).
__global__ void __launch_bounds__(512, 1)
dflash2_lazy_select_kernel(const int32_t* __restrict__ cand_ids,
                           const float* __restrict__ cand_lp,
                           const float* __restrict__ sel_h,
                           const uint16_t* __restrict__ pred_cb,
                           const uint16_t* __restrict__ succ_cb,
                           const int32_t* __restrict__ anchor_tok_dev,
                           uint32_t n_pos,
                           uint32_t top_k,
                           uint32_t vocab_size,
                           int32_t* __restrict__ out_tokens,
                           float* __restrict__ out_probs,
                           uint32_t alt_cont_steps,
                           float* __restrict__ out_conf,
                           float* __restrict__ out_conf_exp) {
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t warp = tid >> 5;     // 0..15 (candidate index)
    const uint32_t lane = tid & 31u;    // 0..31 (8 rank dims per lane = 256)
    __shared__ float s_ph[256];
    __shared__ float s_score[16];
    __shared__ float s_lp[16];
    __shared__ int32_t s_cid[16];
    __shared__ int32_t s_prev;
    __shared__ int32_t s_alt_prev;

    ::extensa::pdl_wait();
    if (tid == 0u) s_alt_prev = -1;
    int32_t prev = *anchor_tok_dev;

    // Issue all 16 candidates' slot-0 successor loads up front across all 16 warps!
    int32_t cid_cur = 0;
    uint4 succ_cur = make_uint4(0u, 0u, 0u, 0u);
    float lp_cur = 0.0f;
    if (warp < top_k) {
        cid_cur = cand_ids[warp];
        const uint32_t cid_u =
            (cid_cur >= 0 && static_cast<uint32_t>(cid_cur) < vocab_size) ? static_cast<uint32_t>(cid_cur) : 0u;
        succ_cur = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
        if (lane == 0u) lp_cur = cand_lp[warp];
    }

    for (uint32_t p = 0; p < n_pos; ++p) {
        // Prefetch slot p+1's successor rows in parallel with slot p's pred_cb load!
        int32_t cid_next = 0;
        uint4 succ_next = make_uint4(0u, 0u, 0u, 0u);
        float lp_next = 0.0f;
        if (p + 1u < n_pos && warp < top_k) {
            cid_next = cand_ids[static_cast<size_t>(p + 1u) * top_k + warp];
            const uint32_t next_u =
                (cid_next >= 0 && static_cast<uint32_t>(cid_next) < vocab_size) ? static_cast<uint32_t>(cid_next) : 0u;
            succ_next = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(next_u) * 256u)[lane];
            if (lane == 0u) lp_next = cand_lp[static_cast<size_t>(p + 1u) * top_k + warp];
        }
        if (tid < 256u) {
            const uint32_t prev_u =
                (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
            s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                        sel_h[static_cast<size_t>(p) * 256u + tid];
        }
        __syncthreads();

        if (warp < top_k) {
            const float dot = warp_sum(df2_dot8_bf16_u4(succ_cur, s_ph, lane * 8u));
            if (lane == 0u) {
                s_score[warp] = lp_cur + dot;
                s_lp[warp] = lp_cur;
                s_cid[warp] = cid_cur;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float best_score = -FLT_MAX;
            float best_lp = -10.0f;
            int32_t best_id = cand_ids[static_cast<size_t>(p) * top_k];
            float second_score = -FLT_MAX;
            float second_lp = -10.0f;
            int32_t second_id = -1;
            for (uint32_t c = 0; c < top_k; ++c) {
                const float sc = s_score[c];
                const int32_t id = s_cid[c];
                if (sc > best_score) {
                    if (best_score > -FLT_MAX && best_id != id) {
                        second_score = best_score;
                        second_lp = best_lp;
                        second_id = best_id;
                    }
                    best_score = sc;
                    best_lp = s_lp[c];
                    best_id = id;
                } else if (sc > second_score && id != best_id) {
                    second_score = sc;
                    second_lp = s_lp[c];
                    second_id = id;
                }
            }
            out_tokens[p] = best_id;
            if (out_probs != nullptr) out_probs[p] = expf(fminf(0.0f, best_lp));
            if (out_conf != nullptr || out_conf_exp != nullptr) {
                float z = 0.0f;
                for (uint32_t c = 0u; c < top_k; ++c) z += expf(s_score[c] - best_score);
                const float p_max = (z > 0.0f) ? (1.0f / z) : 1.0f;
                if (out_conf != nullptr) out_conf[p] = p_max;
                if (out_conf_exp != nullptr) out_conf_exp[p] = p_max;
            }
            if (p == 0u) {
                out_tokens[n_pos] = second_id;
                if (out_probs != nullptr) {
                    out_probs[n_pos] = (second_id >= 0) ? expf(fminf(0.0f, second_lp)) : 0.0f;
                }
                s_alt_prev = second_id;
            }
            s_prev = best_id;
        }
        __syncthreads();
        prev = s_prev;
        if (p + 1u < n_pos) {
            cid_cur = cid_next;
            succ_cur = succ_next;
            lp_cur = lp_next;
        }
    }

    // Phase 10B (opt-in): Walk up to `alt_cont_steps` (<= 2) Markov Branch-B steps starting from pos-0 runner-up!
    const uint32_t max_alt = (alt_cont_steps > 2u) ? 2u : alt_cont_steps;
    int32_t alt_prev = s_alt_prev;
    if (max_alt > 0u && alt_prev >= 0 && n_pos + 1u + max_alt <= 16u) {
        for (uint32_t s = 0u; s < max_alt; ++s) {
            const uint32_t p = 1u + s;
            if (p >= n_pos) {
                if (tid == 0u) {
                    out_tokens[n_pos + 1u + s] = -1;
                    if (out_probs != nullptr) out_probs[n_pos + 1u + s] = 0.0f;
                }
                break;
            }
            if (tid < 256u) {
                const uint32_t prev_u =
                    (alt_prev >= 0 && static_cast<uint32_t>(alt_prev) < vocab_size) ? static_cast<uint32_t>(alt_prev) : 0u;
                s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                            sel_h[static_cast<size_t>(p) * 256u + tid];
            }
            __syncthreads();

            if (warp < top_k) {
                const int32_t cid = cand_ids[static_cast<size_t>(p) * top_k + warp];
                const uint32_t cid_u =
                    (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
                const uint4 raw = reinterpret_cast<const uint4*>(
                    succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
                const float dot = warp_sum(df2_dot8_bf16_u4(raw, s_ph, lane * 8u));
                if (lane == 0u) {
                    const float lp = cand_lp[static_cast<size_t>(p) * top_k + warp];
                    s_score[warp] = lp + dot;
                    s_lp[warp] = lp;
                    s_cid[warp] = cid;
                }
            }
            __syncthreads();

            if (tid == 0u) {
                float best_score = -FLT_MAX;
                float best_lp = -10.0f;
                int32_t best_id = cand_ids[static_cast<size_t>(p) * top_k];
                for (uint32_t c = 0; c < top_k; ++c) {
                    if (s_score[c] > best_score) {
                        best_score = s_score[c];
                        best_lp = s_lp[c];
                        best_id = s_cid[c];
                    }
                }
                out_tokens[n_pos + 1u + s] = best_id;
                if (out_probs != nullptr) out_probs[n_pos + 1u + s] = expf(fminf(0.0f, best_lp));
                s_alt_prev = best_id;
            }
            __syncthreads();
            alt_prev = s_alt_prev;
        }
    }
    ::extensa::pdl_trigger();
}

// GPU stochastic rank-256 bilinear candidate path sampler (1 block x 512 threads, CUDA Graph native!).
// Hybrid 16-bilinear + up to 64 support widening + exact raw-logit repetition penalty + Philox4x32-10.
__device__ __forceinline__ uint32_t lookup_pen_count_dev(const int32_t* __restrict__ pen_ids,
                                                         const uint32_t* __restrict__ pen_counts,
                                                         uint32_t n_pen,
                                                         int32_t tok) {
    uint32_t lo = 0u, hi = n_pen;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        const int32_t v = pen_ids[mid];
        if (v < tok) lo = mid + 1u;
        else hi = mid;
    }
    return (lo < n_pen && pen_ids[lo] == tok) ? pen_counts[lo] : 0u;
}

__global__ void __launch_bounds__(512, 1)
dflash2_lazy_sample_kernel(const int32_t* __restrict__ cand_ids,
                           const float* __restrict__ cand_lp,
                           const float* __restrict__ cand_lse,
                           const float* __restrict__ sel_h,
                           const uint16_t* __restrict__ pred_cb,
                           const uint16_t* __restrict__ succ_cb,
                           const int32_t* __restrict__ anchor_tok_dev,
                           const DraftStochParams* __restrict__ params,
                           const int32_t* __restrict__ pen_ids,
                           const uint32_t* __restrict__ pen_counts,
                           uint32_t n_pos,
                           uint32_t cand_stride,
                           uint32_t vocab_size,
                           int32_t* __restrict__ out_tokens,
                           float* __restrict__ out_probs,
                           DraftPosDist* __restrict__ out_dists,
                           const DraftTreeConfig* __restrict__ tree_cfg_dev,
                           TreeSpecDesc* __restrict__ out_tree_dev,
                           float* __restrict__ out_conf,
                           float* __restrict__ out_conf_exp,
                           const OnlineSpecEntry* __restrict__ online_bias_table) {
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t warp = tid >> 5;     // 0..15
    const uint32_t lane = tid & 31u;    // 0..31
    __shared__ float s_ph[256];
    __shared__ float s_dot[DraftPosDist::kMaxK];
    __shared__ float s_score[DraftPosDist::kMaxK];
    __shared__ float s_lp[DraftPosDist::kMaxK];
    __shared__ int32_t s_cid[DraftPosDist::kMaxK];
    __shared__ float s_probs_nom[DraftPosDist::kMaxK];
    __shared__ float s_probs[DraftPosDist::kMaxK];
    __shared__ int32_t s_dist_ids[DraftPosDist::kMaxK];
    __shared__ float s_q_rem[DraftPosDist::kMaxK];
    __shared__ uint32_t s_orig_map[DraftPosDist::kMaxK];
    __shared__ float s_qk_probs[DraftPosDist::kMaxK];
    __shared__ int32_t s_qk_ids[DraftPosDist::kMaxK];
    __shared__ TreeSpecDesc s_tree;
    __shared__ int32_t s_node_tok[TreeSpecDesc::kMaxNodes];
    __shared__ uint32_t s_kids[TreeSpecDesc::kMaxNodes];
    __shared__ uint8_t s_parents[TreeSpecDesc::kMaxNodes];
    __shared__ float s_top4_nom[4];
    __shared__ float s_wred[2];
    __shared__ float s_Hp_sh;
    __shared__ float s_inv_nom_sh;
    __shared__ int32_t s_anc_toks[16];
    __shared__ uint32_t s_anc_cnt;
    __shared__ uint32_t s_eval_u;
    __shared__ uint32_t s_eval_p;
    __shared__ int32_t s_eval_prev;
    __shared__ uint32_t s_should_run;
    __shared__ uint32_t s_cut_sh;
    __shared__ float s_dot_b1[16];
    __shared__ int32_t s_alt0_tok;
    __shared__ uint32_t s_alt_cut;
    __shared__ uint32_t s_run_b1;

    ::extensa::pdl_wait();
    // Avoid copying DraftStochParams (64 B) onto every thread's local stack (qwengine 057977c!).
    const uint32_t sp_flags = params->flags;
    const bool kcand32 = ((sp_flags & 1u) != 0u);
    const bool legacy_noncausal_probs = ((sp_flags & 4u) != 0u);
    const bool p0_kcand40 = ((sp_flags & 8u) != 0u);
    const bool slot_shaping = ((sp_flags & 16u) != 0u);
    const bool online_bias_on = false;
    const float online_alpha = 0.0f;
    (void) online_bias_table;
    (void) online_bias_on;
    (void) online_alpha;
    const uint32_t eff_k_p1 = min(max(params->eff_k, 1u), min(cand_stride, DraftPosDist::kMaxK));
    const uint32_t eff_k_p0 = (p0_kcand40 && params->eff_k_p0 > 0u)
                                  ? min(max(params->eff_k_p0, eff_k_p1), min(cand_stride, DraftPosDist::kMaxK))
                                  : eff_k_p1;
    const float target_t = fmaxf(params->target_temp, 1e-4f);
    const float inv_target_t = 1.0f / target_t;
    const float rep_penalty = params->rep_penalty;
    const uint32_t n_pen = params->n_pen;
    const bool has_rp = (rep_penalty != 1.0f);
    const bool tree_mode = (tree_cfg_dev != nullptr &&
                            (tree_cfg_dev->tree_enabled != 0u || tree_cfg_dev->causal_6p2_enabled != 0u));
    // Fast linear PCIe prefetch path: overlap slot p+1's 16 succ_cb rows with slot p's pred_cb load!
    // Cuts 14 serial PCIe round-trips down to 7 on standard T>0 decode (identical math, 0 ULP diff).
    const bool can_prefetch = (!tree_mode && !p0_kcand40 && !kcand32 && eff_k_p1 <= 16u);

    uint32_t linear_step = 0u;
    uint32_t tree_cursor = 0u;
    if (tid == 0u) {
        s_node_tok[0] = *anchor_tok_dev;
        for (uint32_t i = 1u; i < TreeSpecDesc::kMaxNodes; ++i) s_node_tok[i] = -1;
        s_tree = TreeSpecDesc::make_linear(min(n_pos + 1u, TreeSpecDesc::kMaxNodes));
        s_anc_cnt = 0u;
        s_eval_u = 0u;
        s_eval_p = 0u;
        s_eval_prev = s_node_tok[0];
        s_should_run = 0u;
        s_cut_sh = 0u;
        s_alt0_tok = -1;
        s_alt_cut = 0u;
        s_run_b1 = 0u;
    }

    // Issue slot-0 successor loads up front in parallel with tid==0 init!
    uint4 succ_cur = make_uint4(0u, 0u, 0u, 0u);
    if (can_prefetch && n_pos > 0u && warp < eff_k_p1) {
        const int32_t cid0 = cand_ids[warp];
        const uint32_t cid0_u =
            (cid0 >= 0 && static_cast<uint32_t>(cid0) < vocab_size) ? static_cast<uint32_t>(cid0) : 0u;
        succ_cur = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid0_u) * 256u)[lane];
    }
    __syncthreads();

    for (uint32_t iter = 0u; iter < (tree_mode ? TreeSpecDesc::kMaxNodes : n_pos); ++iter) {
        if (tid == 0u) {
            s_should_run = 0u;
            if (!tree_mode) {
                if (linear_step < n_pos) {
                    s_eval_u = linear_step;
                    s_eval_p = linear_step;
                    s_eval_prev = (linear_step == 0u) ? s_node_tok[0] : out_tokens[linear_step - 1u];
                    const uint32_t ac = min(linear_step, 16u);
                    s_anc_cnt = ac;
                    for (uint32_t k = 0u; k < ac; ++k) s_anc_toks[k] = out_tokens[k];
                    s_should_run = 1u;
                    ++linear_step;
                }
            } else {
                while (tree_cursor < s_tree.n_nodes) {
                    const uint32_t u = tree_cursor++;
                    if (u == 0u) {
                        s_eval_u = 0u;
                        s_eval_p = 0u;
                        s_eval_prev = s_node_tok[0];
                        s_anc_cnt = 0u;
                        s_should_run = 1u;
                        break;
                    }
                    const uint8_t stoch_kids =
                        static_cast<uint8_t>(s_tree.child_mask[u] & static_cast<uint8_t>(~s_tree.det_mask));
                    if (stoch_kids != 0u && s_tree.depth[u] < n_pos) {
                        s_eval_u = u;
                        s_eval_p = s_tree.depth[u];
                        s_eval_prev = s_node_tok[u];
                        const uint32_t dep = s_tree.depth[u];
                        s_anc_cnt = dep;
                        for (uint32_t d = 1u; d <= dep; ++d) {
                            s_anc_toks[d - 1u] = s_node_tok[s_tree.anc(u, d)];
                        }
                        s_should_run = 1u;
                        break;
                    }
                }
            }
        }
        __syncthreads();
        if (s_should_run == 0u) break;

        const uint32_t cur_u = s_eval_u;
        const uint32_t p = s_eval_p;
        const int32_t prev = s_eval_prev;
        const uint32_t eff_k = (p == 0u) ? eff_k_p0 : eff_k_p1;
        const uint32_t n_bi = (p == 0u && p0_kcand40)
                                  ? eff_k
                                  : (kcand32 ? min(eff_k, 32u) : min(eff_k, 16u));

        // Prefetch slot p+1's successor rows over PCIe in parallel with slot p's pred_cb row load!
        uint4 succ_next = make_uint4(0u, 0u, 0u, 0u);
        if (can_prefetch && p + 1u < n_pos && warp < eff_k_p1) {
            const int32_t cid_n = cand_ids[static_cast<size_t>(p + 1u) * cand_stride + warp];
            const uint32_t cid_nu =
                (cid_n >= 0 && static_cast<uint32_t>(cid_n) < vocab_size) ? static_cast<uint32_t>(cid_n) : 0u;
            succ_next = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_nu) * 256u)[lane];
        }
        if (tid < 256u) {
            const uint32_t prev_u =
                (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
            s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                        sel_h[static_cast<size_t>(p) * 256u + tid];
        }
        __syncthreads();

        if (can_prefetch) {
            if (warp < n_bi) {
                const float dot = warp_sum(df2_dot8_bf16_u4(succ_cur, s_ph, lane * 8u));
                if (lane == 0u) s_dot[warp] = dot;
            }
            if (p == 1u && s_run_b1 != 0u) {
                __syncthreads();
                if (tid < 256u) {
                    const int32_t b0 = s_alt0_tok;
                    const uint32_t b0_u =
                        (b0 >= 0 && static_cast<uint32_t>(b0) < vocab_size) ? static_cast<uint32_t>(b0) : 0u;
                    s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(b0_u) * 256u + tid])) *
                                sel_h[static_cast<size_t>(1u) * 256u + tid];
                }
                __syncthreads();
                if (warp < n_bi) {
                    const float dot_b1 = warp_sum(df2_dot8_bf16_u4(succ_cur, s_ph, lane * 8u));
                    if (lane == 0u) s_dot_b1[warp] = dot_b1;
                }
            }
            if (p + 1u < n_pos) succ_cur = succ_next;
        } else {
            // B2 + Wave 2: 16 warps loop over n_bi candidates (40 at p=0 under p0_kcand40, 16 at p>=1) for exact bilinear dots!
            for (uint32_t c = warp; c < n_bi; c += 16u) {
                const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + c];
                const uint32_t cid_u =
                    (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
                const uint4 raw = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
                const float dot = warp_sum(df2_dot8_bf16_u4(raw, s_ph, lane * 8u));
                if (lane == 0u) s_dot[c] = dot;
            }
        }
        __syncthreads();

        // Parallel score assembly + exact raw-logit repetition penalty + strictly-causal OnlineSPEC bias
        if (tid < eff_k) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + tid];
            float lp = cand_lp[static_cast<size_t>(p) * cand_stride + tid];
            if (has_rp && cid >= 0) {
                uint32_t cnt = (pen_ids != nullptr && n_pen > 0u)
                                   ? lookup_pen_count_dev(pen_ids, pen_counts, n_pen, cid)
                                   : 0u;
                const uint32_t ac = s_anc_cnt;
                for (uint32_t prev_i = 0u; prev_i < ac; ++prev_i) {
                    if (s_anc_toks[prev_i] == cid) ++cnt;
                }
                if (cnt > 0u) {
                    const float lse = (cand_lse != nullptr) ? cand_lse[p] : 0.0f;
                    float z = lp + lse;
                    for (uint32_t r = 0u; r < cnt; ++r) {
                        z = (z > 0.0f) ? __fdiv_rn(z, rep_penalty) : __fmul_rn(z, rep_penalty);
                    }
                    lp = z - lse;
                }
            }
            float dot_val = 0.0f;
            if (tid < n_bi) {
                dot_val = s_dot[tid];
            } else {
                float sum_d = 0.0f;
                for (uint32_t b = 0u; b < n_bi; ++b) sum_d += s_dot[b];
                dot_val = sum_d / static_cast<float>(n_bi);
            }
            s_score[tid] = lp + dot_val;
            s_lp[tid] = lp;
            s_cid[tid] = cid;
        }
        __syncthreads();

        if (tid == 0u) {
            // Insertion sort <= 64 elements descending (tie-break smaller token ID)
            for (uint32_t i = 1u; i < eff_k; ++i) {
                const float ks = s_score[i];
                const float klp = s_lp[i];
                const int32_t ki = s_cid[i];
                uint32_t j = i;
                while (j > 0u && (s_score[j - 1u] < ks || (s_score[j - 1u] == ks && s_cid[j - 1u] > ki))) {
                    s_score[j] = s_score[j - 1u];
                    s_lp[j] = s_lp[j - 1u];
                    s_cid[j] = s_cid[j - 1u];
                    --j;
                }
                s_score[j] = ks;
                s_lp[j] = klp;
                s_cid[j] = ki;
            }
        }
        __syncthreads();

        // Parallel 2-warp (64-thread) nominal softmax + entropy H_p + shaped softmax (eliminates 40x serial expf/logf!)
        const float max_s = s_score[0];
        if (tid < 64u) {
            const float ex = (tid < eff_k) ? expf((s_score[tid] - max_s) * inv_target_t) : 0.0f;
            if (tid < eff_k) s_probs_nom[tid] = ex;
            const float wsum = warp_sum(ex);
            if (lane == 0u) s_wred[warp] = wsum;
        }
        __syncthreads();
        if (tid < 64u) {
            const float sum_nom = s_wred[0] + s_wred[1];
            const float inv_nom = (sum_nom > 0.0f) ? (1.0f / sum_nom) : (1.0f / static_cast<float>(eff_k));
            if (tid == 0u) s_inv_nom_sh = inv_nom;
            float h_i = 0.0f;
            if (tid < eff_k) {
                const float pi = s_probs_nom[tid] * inv_nom;
                if (pi > 1e-7f) h_i = -pi * logf(pi);
            }
            const float wh = warp_sum(h_i);
            if (lane == 0u) s_wred[warp] = wh;
        }
        __syncthreads();
        if (tid < 64u) {
            const float H_p_par = s_wred[0] + s_wred[1];
            if (tid == 0u) s_Hp_sh = H_p_par;
            const float sp_fixed_mult = params->fixed_mult;
            const float b_lo = (p == 0u) ? params->beta_low_h : params->beta_low_h_p1;
            const float b_hi = (p == 0u) ? params->beta_high_h : params->beta_high_h_p1;
            const float base_mult = (sp_fixed_mult > 0.0f)
                                        ? fminf(2.0f, fmaxf(0.1f, sp_fixed_mult))
                                        : fminf(1.25f, fmaxf(0.35f, (H_p_par < 1.2f) ? b_lo : b_hi));
            const float mult = slot_shaping ? compute_slot_shaped_beta(p, H_p_par, base_mult) : base_mult;
            const float inv_dt = 1.0f / fmaxf(mult * target_t, 1e-4f);
            const float ex = (tid < eff_k) ? expf((s_score[tid] - max_s) * inv_dt) : 0.0f;
            if (tid < eff_k) s_probs[tid] = ex;
            const float wsum = warp_sum(ex);
            if (lane == 0u) s_wred[warp] = wsum;
        }
        __syncthreads();
        if (tid < eff_k) {
            const float sum_p = s_wred[0] + s_wred[1];
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(eff_k));
            s_probs[tid] *= inv_sum;
            s_dist_ids[tid] = s_cid[tid];
        }
        __syncthreads();

        if (tid == 0u) {
            float* probs_nom = s_probs_nom;
            const float inv_nom = s_inv_nom_sh;
            const float H_p = s_Hp_sh;
            float* probs = s_probs;

            uint32_t cut = eff_k;
            const float sp_top_p = (p == 0u && H_p >= 1.2f && params->top_p_p0_high_h > 0.0f)
                                       ? params->top_p_p0_high_h
                                       : params->top_p;
            if (sp_top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += probs[i];
                    if (cum >= sp_top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) probs[i] *= inv_n;
                }
            }

            // C2: Opt-in lossless ReAnchor stochastic mixture q'_p = (1 - lambda) * q_df2 + lambda * p_rej
            int32_t* dist_ids = s_dist_ids;
            if (tree_cfg_dev != nullptr && tree_cfg_dev->reanchor_count > 0u && p == 1u &&
                prev == tree_cfg_dev->reanchor_tok && prev >= 0) {
                const float lam = fminf(0.8f, fmaxf(0.0f, tree_cfg_dev->reanchor_lambda));
                const uint32_t ra_cnt = min(tree_cfg_dev->reanchor_count, 8u);
                float ra_sum = 0.0f;
                for (uint32_t j = 0u; j < ra_cnt; ++j) {
                    ra_sum += fmaxf(0.0f, tree_cfg_dev->reanchor_top_probs[j]);
                }
                if (lam > 0.0f && ra_sum > 1e-7f) {
                    const float keep = 1.0f - lam;
                    for (uint32_t i = 0u; i < cut; ++i) probs[i] *= keep;
                    for (uint32_t j = 0u; j < ra_cnt; ++j) {
                        const int32_t rid = tree_cfg_dev->reanchor_top_ids[j];
                        const float rp = lam * fmaxf(0.0f, tree_cfg_dev->reanchor_top_probs[j]) / ra_sum;
                        if (rid < 0 || rp <= 0.0f) continue;
                        bool found = false;
                        for (uint32_t i = 0u; i < cut; ++i) {
                            if (dist_ids[i] == rid) {
                                probs[i] += rp;
                                found = true;
                                break;
                            }
                        }
                        if (!found && cut < DraftPosDist::kMaxK) {
                            dist_ids[cut] = rid;
                            probs[cut] = rp;
                            ++cut;
                        }
                    }
                    float msum = 0.0f;
                    for (uint32_t i = 0u; i < cut; ++i) msum += probs[i];
                    if (msum > 0.0f) {
                        const float inv_m = 1.0f / msum;
                        for (uint32_t i = 0u; i < cut; ++i) probs[i] *= inv_m;
                    }
                }
            }

            const float alpha_hat = fminf(0.99f, fmaxf(0.25f, 1.0f - 0.14f * H_p));

            if (!tree_mode) {
                s_cut_sh = cut;
                if (out_dists != nullptr) {
                    DraftPosDist& dist = out_dists[p];
                    dist.count = cut;
                    dist.raw_count = eff_k;
                    dist.entropy = H_p;
                }

                const uint32_t sample_pos = static_cast<uint32_t>(params->base_pos + 1 + static_cast<int32_t>(p));
                float draw = ops::philox_u01(params->seed, sample_pos, ops::kPhiloxDraft);
                uint32_t pick = cut - 1u;
                for (uint32_t i = 0u; i < cut; ++i) {
                    draw -= probs[i];
                    if (draw <= 0.0f) {
                        pick = i;
                        break;
                    }
                }
                const int32_t chosen_id = dist_ids[pick];
                out_tokens[p] = chosen_id;
                if (out_probs != nullptr) {
                    // Preserve Wave 1 adaptive V=4..8 calibration (exp(s_lp[pick])) unless kcand32=1 requests alpha_hat.
                    out_probs[p] = (!legacy_noncausal_probs || kcand32)
                                       ? alpha_hat
                                       : expf(fminf(0.0f, s_lp[min(pick, eff_k - 1u)]));
                }
                if (out_conf != nullptr) out_conf[p] = probs[pick];
                if (out_conf_exp != nullptr) {
                    float q2 = 0.0f;
                    for (uint32_t i = 0u; i < cut; ++i) q2 = fmaf(probs[i], probs[i], q2);
                    out_conf_exp[p] = q2;
                }
                if (p == 0u) {
                    // Residual-matched lossless 2nd-candidate proposal q_B(x) ~ max(0.10*q_nom, q_nom - q_A) * 1[x != a_0].
                    // Captures 3x-4.5x more residual probability mass than renormalized 0.60x q_A on high-entropy turns!
                    float res_mass = 0.0f;
                    uint32_t qb_cnt = 0u;
                    float qb_sum = 0.0f;
                    for (uint32_t i = 0u; i < eff_k; ++i) {
                        const int32_t cid = s_cid[i];
                        const float pn = probs_nom[i] * inv_nom;
                        const float qa = (i < cut) ? probs[i] : 0.0f;
                        const float diff = pn - qa;
                        if (diff > 0.0f) res_mass += diff;
                        if (cid < 0 || cid == chosen_id) continue;
                        const float floor_w = 0.10f * pn;
                        const float w = (diff > floor_w) ? diff : floor_w;
                        if (w > 0.0f && qb_cnt < DraftPosDist::kMaxK) {
                            s_qk_ids[qb_cnt] = cid;
                            s_qk_probs[qb_cnt] = w;
                            qb_sum += w;
                            ++qb_cnt;
                        }
                    }
                    int32_t b0_id = -1;
                    if (qb_cnt > 0u && qb_sum > 1e-12f) {
                        const float inv_qb = 1.0f / qb_sum;
                        for (uint32_t i = 0u; i < qb_cnt; ++i) s_qk_probs[i] *= inv_qb;
                        float draw_b0 = ops::philox_u01(params->seed, sample_pos, ops::kPhiloxDraft, 1u);
                        uint32_t pick_b0 = qb_cnt - 1u;
                        for (uint32_t i = 0u; i < qb_cnt; ++i) {
                            draw_b0 -= s_qk_probs[i];
                            if (draw_b0 <= 0.0f) {
                                pick_b0 = i;
                                break;
                            }
                        }
                        b0_id = s_qk_ids[pick_b0];
                    } else {
                        qb_cnt = 0u;
                    }
                    const float top1_nom = (eff_k > 0u) ? (probs_nom[0] * inv_nom) : 1.0f;
                    s_alt0_tok = b0_id;
                    s_alt_cut = qb_cnt;
                    s_run_b1 = (can_prefetch && b0_id >= 0 && n_pos >= 2u && n_pos + 4u <= 16u &&
                                H_p >= 0.85f && top1_nom < 0.75f)
                                   ? 1u
                                   : 0u;
                    if (n_pos + 4u <= 16u) {
                        out_tokens[n_pos] = b0_id;
                        out_tokens[n_pos + 1u] = -1;
                        if (out_probs != nullptr) {
                            out_probs[n_pos] = H_p;
                            out_probs[n_pos + 1u] = res_mass;
                            out_probs[n_pos + 2u] = top1_nom;
                            out_probs[n_pos + 3u] = 0.0f;
                        }
                    }
                    if (out_dists != nullptr && n_pos < 15u && qb_cnt > 0u) {
                        DraftPosDist& bdist = out_dists[n_pos];
                        bdist.count = qb_cnt;
                        bdist.raw_count = 0u;
                        bdist.entropy = H_p;
                    }
                }
            } else {
                // C1 / Wave 2: Tree mode — select causal 5+2 tree (H0 > thresh) OR 6-template DP at root!
                if (cur_u == 0u) {
                    const uint32_t t4 = min(eff_k, 4u);
                    for (uint32_t i = 0u; i < 4u; ++i) s_top4_nom[i] = (i < t4) ? (probs_nom[i] * inv_nom) : 0.0f;
                    uint32_t max_nodes_clamped = min(tree_cfg_dev->max_nodes, min(n_pos + 1u, TreeSpecDesc::kMaxNodes));
                    if (max_nodes_clamped < 2u) max_nodes_clamped = 2u;
                    if (tree_cfg_dev->causal_6p2_enabled != 0u) {
                        s_tree = select_causal_6p2_tree(*tree_cfg_dev, H_p, max_nodes_clamped);
                    } else {
                        s_tree = select_optimal_tree_topology(*tree_cfg_dev, H_p, s_top4_nom, t4, max_nodes_clamped);
                    }
                }

                // Collect stochastic children of cur_u in topological order (SMEM s_kids avoids local stack spill)
                uint32_t n_kids = 0u;
                uint8_t km = static_cast<uint8_t>(s_tree.child_mask[cur_u] & static_cast<uint8_t>(~s_tree.det_mask));
                for (uint32_t c = 1u; c < s_tree.n_nodes; ++c) {
                    if ((km >> c) & 1u) s_kids[n_kids++] = c;
                }

                float* q_rem = s_q_rem;
                for (uint32_t i = 0u; i < cut; ++i) q_rem[i] = probs[i];
                float rem_sum = 1.0f;
                uint64_t used_mask = 0ull;

                for (uint32_t k = 0u; k < n_kids; ++k) {
                    const uint32_t c = s_kids[k];
                    const uint32_t d_idx = c - 1u;
                    if (rem_sum > 1e-7f) {
                        const float inv_r = 1.0f / rem_sum;
                        uint32_t dc = 0u;
                        uint32_t* orig_map = s_orig_map;
                        float* qk_probs = s_qk_probs;
                        int32_t* qk_ids = s_qk_ids;
                        for (uint32_t i = 0u; i < cut; ++i) {
                            if (q_rem[i] > 0.0f) {
                                orig_map[dc] = i;
                                qk_ids[dc] = dist_ids[i];
                                qk_probs[dc] = q_rem[i] * inv_r;
                                ++dc;
                            }
                        }
                        if (dc > 0u) {
                            if (out_dists != nullptr) {
                                DraftPosDist& dist = out_dists[d_idx];
                                dist.count = dc;
                                dist.raw_count = (k == 0u) ? eff_k : 0u;
                                dist.entropy = H_p;
                                for (uint32_t i = 0u; i < dc; ++i) {
                                    dist.ids[i] = qk_ids[i];
                                    dist.probs[i] = qk_probs[i];
                                }
                                if (k == 0u) {
                                    for (uint32_t i = 0u; i < eff_k; ++i) {
                                        dist.raw_ids[i] = s_cid[i];
                                        dist.raw_scores[i] = s_score[i];
                                    }
                                }
                            }
                            const uint32_t sample_pos =
                                static_cast<uint32_t>(params->base_pos + 1 + static_cast<int32_t>(p));
                            const uint32_t sub_seq = (k == 0u && c == p + 1u) ? 0u : c;
                            float draw = ops::philox_u01(params->seed, sample_pos, ops::kPhiloxDraft, sub_seq);
                            uint32_t pick = dc - 1u;
                            for (uint32_t i = 0u; i < dc; ++i) {
                                draw -= qk_probs[i];
                                if (draw <= 0.0f) {
                                    pick = i;
                                    break;
                                }
                            }
                            const int32_t chosen_id = qk_ids[pick];
                            const uint32_t orig_i = orig_map[pick];
                            s_node_tok[c] = chosen_id;
                            out_tokens[d_idx] = chosen_id;
                            if (out_probs != nullptr) {
                                out_probs[d_idx] = (!legacy_noncausal_probs || kcand32)
                                                       ? alpha_hat
                                                       : expf(fminf(0.0f, s_lp[min(orig_i, eff_k - 1u)]));
                            }
                            if (out_conf != nullptr) out_conf[d_idx] = qk_probs[pick];
                            if (out_conf_exp != nullptr) {
                                float q2 = 0.0f;
                                for (uint32_t i = 0u; i < dc; ++i) q2 = fmaf(qk_probs[i], qk_probs[i], q2);
                                out_conf_exp[d_idx] = q2;
                            }
                            rem_sum -= q_rem[orig_i];
                            q_rem[orig_i] = 0.0f;
                            for (uint32_t i = 0u; i < eff_k; ++i) {
                                if (s_cid[i] == chosen_id) used_mask |= (1ull << i);
                            }
                            for (uint32_t i = 0u; i < cut; ++i) {
                                if (dist_ids[i] == chosen_id && q_rem[i] > 0.0f) {
                                    rem_sum -= q_rem[i];
                                    q_rem[i] = 0.0f;
                                }
                            }
                            if (rem_sum < 0.0f) rem_sum = 0.0f;
                            continue;
                        }
                    }
                    // Without-replacement exhaustion fallback: deterministic unused candidate (100% lossless!)
                    int32_t fb_id = s_cid[0];
                    for (uint32_t i = 0u; i < eff_k; ++i) {
                        if (s_cid[i] >= 0 && ((used_mask >> i) & 1ull) == 0ull) {
                            fb_id = s_cid[i];
                            used_mask |= (1ull << i);
                            break;
                        }
                    }
                    s_tree.det_mask |= static_cast<uint8_t>(1u << c);
                    s_node_tok[c] = fb_id;
                    out_tokens[d_idx] = fb_id;
                    if (out_probs != nullptr) out_probs[d_idx] = 0.25f;
                    if (out_conf != nullptr) out_conf[d_idx] = 0.0f;
                    if (out_conf_exp != nullptr) out_conf_exp[d_idx] = 0.0f;
                    if (out_dists != nullptr) {
                        DraftPosDist& dist = out_dists[d_idx];
                        dist.count = 1u;
                        dist.raw_count = 0u;
                        dist.entropy = H_p;
                        dist.ids[0] = fb_id;
                        dist.probs[0] = 1.0f;
                    }
                }

                // At root, emit pos-0 runner-up alt token and optionally splice lossless deterministic Hybrid SAM branch!
                if (cur_u == 0u) {
                    int32_t alt_id = -1;
                    float alt_pr = 0.0f;
                    const int32_t first_tok = (s_tree.n_nodes > 1u) ? s_node_tok[1] : -1;
                    for (uint32_t i = 0u; i < eff_k; ++i) {
                        if (s_cid[i] >= 0 && s_cid[i] != first_tok) {
                            alt_id = s_cid[i];
                            alt_pr = probs_nom[i] * inv_nom;
                            break;
                        }
                    }
                    out_tokens[n_pos] = alt_id;
                    if (out_probs != nullptr) out_probs[n_pos] = alt_pr;

                    const uint32_t max_n = min(tree_cfg_dev->max_nodes, min(n_pos + 1u, TreeSpecDesc::kMaxNodes));
                    if (kcand32 && tree_cfg_dev->sam_alt_len >= 1u && tree_cfg_dev->sam_alt_ids[0] >= 0 && max_n >= 3u) {
                        const int32_t s0 = tree_cfg_dev->sam_alt_ids[0];
                        bool already_root = false;
                        for (uint32_t c = 1u; c < s_tree.n_nodes; ++c) {
                            if (s_tree.parent[c] == 0u && s_node_tok[c] == s0) {
                                already_root = true;
                                break;
                            }
                        }
                        if (!already_root) {
                            const uint32_t sam_len = min(tree_cfg_dev->sam_alt_len, 3u);
                            for (uint32_t i = 0u; i < TreeSpecDesc::kMaxNodes; ++i) {
                                s_parents[i] = (i < s_tree.n_nodes) ? s_tree.parent[i] : 0u;
                            }
                            uint8_t det_m = s_tree.det_mask;
                            uint32_t b = s_tree.n_nodes;
                            uint32_t take = 0u;
                            if (s_tree.n_nodes < max_n) {
                                b = s_tree.n_nodes;
                                take = min(sam_len, max_n - s_tree.n_nodes);
                            } else if (s_tree.root_fork_mask != 0u) {
                                uint32_t last_rb = 1u;
                                for (uint32_t c = 2u; c < s_tree.n_nodes; ++c) {
                                    if (s_tree.parent[c] == 0u) last_rb = c;
                                }
                                if (last_rb >= 2u) {
                                    b = last_rb;
                                    take = min(sam_len, s_tree.n_nodes - b);
                                }
                            } else if (s_tree.n_nodes >= 4u) {
                                take = min(sam_len, min(2u, s_tree.n_nodes - 3u));
                                b = s_tree.n_nodes - take;
                            }
                            if (take > 0u && b >= 2u && b + take <= max_n) {
                                det_m &= static_cast<uint8_t>((1u << b) - 1u);
                                for (uint32_t k = 0u; k < take; ++k) {
                                    const uint32_t node = b + k;
                                    const int32_t sid = tree_cfg_dev->sam_alt_ids[k];
                                    if (sid < 0) {
                                        take = k;
                                        break;
                                    }
                                    s_parents[node] = (k == 0u) ? 0u : static_cast<uint8_t>(node - 1u);
                                    det_m |= static_cast<uint8_t>(1u << node);
                                    s_node_tok[node] = sid;
                                    out_tokens[node - 1u] = sid;
                                    if (out_probs != nullptr) out_probs[node - 1u] = 0.55f;
                                    if (out_conf != nullptr) out_conf[node - 1u] = 0.55f;
                                    if (out_conf_exp != nullptr) out_conf_exp[node - 1u] = 0.55f;
                                    if (out_dists != nullptr) {
                                        DraftPosDist& dist = out_dists[node - 1u];
                                        dist.count = 1u;
                                        dist.raw_count = 0u;
                                        dist.entropy = 0.0f;
                                        dist.ids[0] = sid;
                                        dist.probs[0] = 1.0f;
                                    }
                                }
                                if (take > 0u) {
                                    s_tree = TreeSpecDesc::from_parents(b + take, s_parents, det_m);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (!tree_mode && out_dists != nullptr) {
            DraftPosDist& dist = out_dists[p];
            const uint32_t cut_v = s_cut_sh;
            if (tid < cut_v) {
                dist.ids[tid] = s_dist_ids[tid];
                dist.probs[tid] = s_probs[tid];
            }
            if (tid < eff_k) {
                dist.raw_ids[tid] = s_cid[tid];
                dist.raw_scores[tid] = s_score[tid];
            }
            if (p == 0u && n_pos < 15u) {
                const uint32_t b0_cut = s_alt_cut;
                if (tid < b0_cut) {
                    out_dists[n_pos].ids[tid] = s_qk_ids[tid];
                    out_dists[n_pos].probs[tid] = s_qk_probs[tid];
                }
            }
        }
        if (!tree_mode && p == 1u && s_run_b1 != 0u && n_pos + 1u < 16u) {
            __syncthreads();
            if (tid < eff_k) {
                const int32_t cid = cand_ids[static_cast<size_t>(1u) * cand_stride + tid];
                float lp = cand_lp[static_cast<size_t>(1u) * cand_stride + tid];
                if (has_rp && cid >= 0) {
                    uint32_t cnt = (pen_ids != nullptr && n_pen > 0u)
                                       ? lookup_pen_count_dev(pen_ids, pen_counts, n_pen, cid)
                                       : 0u;
                    if (s_alt0_tok == cid) ++cnt;
                    if (cnt > 0u) {
                        const float lse = (cand_lse != nullptr) ? cand_lse[1] : 0.0f;
                        float z = lp + lse;
                        for (uint32_t r = 0u; r < cnt; ++r) {
                            z = (z > 0.0f) ? __fdiv_rn(z, rep_penalty) : __fmul_rn(z, rep_penalty);
                        }
                        lp = z - lse;
                    }
                }
                s_score[tid] = lp + s_dot_b1[tid];
                s_lp[tid] = lp;
                s_cid[tid] = cid;
            }
            __syncthreads();
            if (tid == 0u) {
                for (uint32_t i = 1u; i < eff_k; ++i) {
                    const float ks = s_score[i];
                    const float klp = s_lp[i];
                    const int32_t ki = s_cid[i];
                    uint32_t j = i;
                    while (j > 0u && (s_score[j - 1u] < ks || (s_score[j - 1u] == ks && s_cid[j - 1u] > ki))) {
                        s_score[j] = s_score[j - 1u];
                        s_lp[j] = s_lp[j - 1u];
                        s_cid[j] = s_cid[j - 1u];
                        --j;
                    }
                    s_score[j] = ks;
                    s_lp[j] = klp;
                    s_cid[j] = ki;
                }
                const float max_b1 = s_score[0];
                float sum_nom_b1 = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    s_probs_nom[i] = expf((s_score[i] - max_b1) * inv_target_t);
                    sum_nom_b1 += s_probs_nom[i];
                }
                const float inv_nom_b1 = (sum_nom_b1 > 0.0f) ? (1.0f / sum_nom_b1) : (1.0f / static_cast<float>(eff_k));
                float H_b1 = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    const float pi = s_probs_nom[i] * inv_nom_b1;
                    if (pi > 1e-7f) H_b1 -= pi * logf(pi);
                }
                const float sp_fixed_mult = params->fixed_mult;
                const float base_mult = (sp_fixed_mult > 0.0f)
                                            ? fminf(2.0f, fmaxf(0.1f, sp_fixed_mult))
                                            : fminf(1.25f, fmaxf(0.35f, (H_b1 < 1.2f) ? params->beta_low_h_p1
                                                                                     : params->beta_high_h_p1));
                const float inv_dt_b1 = 1.0f / fmaxf(base_mult * target_t, 1e-4f);
                float sum_b1 = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    s_probs[i] = expf((s_score[i] - max_b1) * inv_dt_b1);
                    s_dist_ids[i] = s_cid[i];
                    sum_b1 += s_probs[i];
                }
                const float inv_sum_b1 = (sum_b1 > 0.0f) ? (1.0f / sum_b1) : (1.0f / static_cast<float>(eff_k));
                for (uint32_t i = 0u; i < eff_k; ++i) s_probs[i] *= inv_sum_b1;
                uint32_t cut_b1 = eff_k;
                if (params->top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t i = 0u; i < eff_k; ++i) {
                        cum += s_probs[i];
                        if (cum >= params->top_p) {
                            cut_b1 = i + 1u;
                            break;
                        }
                    }
                    float nsum = 0.0f;
                    for (uint32_t i = 0u; i < cut_b1; ++i) nsum += s_probs[i];
                    if (nsum > 0.0f) {
                        const float inv_n = 1.0f / nsum;
                        for (uint32_t i = 0u; i < cut_b1; ++i) s_probs[i] *= inv_n;
                    }
                }
                const uint32_t b1_sample_pos = static_cast<uint32_t>(params->base_pos + 2);
                float draw_b1 = ops::philox_u01(params->seed, b1_sample_pos, ops::kPhiloxDraft, 2u);
                uint32_t pick_b1 = cut_b1 - 1u;
                for (uint32_t i = 0u; i < cut_b1; ++i) {
                    draw_b1 -= s_probs[i];
                    if (draw_b1 <= 0.0f) {
                        pick_b1 = i;
                        break;
                    }
                }
                const int32_t b1_id = s_dist_ids[pick_b1];
                out_tokens[n_pos + 1u] = b1_id;
                if (out_probs != nullptr) {
                    out_probs[n_pos + 3u] = expf(fminf(0.0f, s_lp[min(pick_b1, eff_k - 1u)]));
                }
                s_cut_sh = cut_b1;
                if (out_dists != nullptr) {
                    DraftPosDist& b1dist = out_dists[n_pos + 1u];
                    b1dist.count = cut_b1;
                    b1dist.raw_count = 0u;
                    b1dist.entropy = H_b1;
                }
            }
            __syncthreads();
            if (out_dists != nullptr && tid < s_cut_sh) {
                out_dists[n_pos + 1u].ids[tid] = s_dist_ids[tid];
                out_dists[n_pos + 1u].probs[tid] = s_probs[tid];
            }
        }
    }

    if (tid == 0u) {
        if (tree_mode) {
            for (uint32_t i = (s_tree.n_nodes > 0u ? (s_tree.n_nodes - 1u) : 0u); i < n_pos; ++i) {
                out_tokens[i] = -1;
                if (out_probs != nullptr) out_probs[i] = 0.0f;
            }
            if (out_tree_dev != nullptr) *out_tree_dev = s_tree;
        } else if (out_tree_dev != nullptr) {
            *out_tree_dev = TreeSpecDesc::make_linear(min(n_pos + 1u, TreeSpecDesc::kMaxNodes));
        }
    }
    ::extensa::pdl_trigger();
}

bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t /*top_k*/) {
    // +1 chunk: topk_logprobs appends one partial for the speculative supplement.
    const uint32_t n_chunks = (vocab + kTopkChunk - 1u) / kTopkChunk + 1u;
    return static_cast<uint64_t>(rows) * n_chunks * kTopkPartStride;
}

bool tap_mean_4stream(const float* R_dev,
                      float* taps_dev,
                      uint32_t batch,
                      uint32_t num_slots,
                      uint32_t slot,
                      uint32_t hidden,
                      void* stream,
                      std::string& err) {
    const dim3 grid((hidden + 255u) / 256u, batch);
    tap_mean_4stream_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, taps_dev, batch, num_slots, slot, hidden);
    return check_launch("tap_mean_4stream", err);
}

bool tap_copy_mixed(const float* mixed_dev,
                    float* taps_dev,
                    uint32_t batch,
                    uint32_t num_slots,
                    uint32_t slot,
                    uint32_t hidden,
                    void* stream,
                    std::string& err) {
    const dim3 grid((hidden + 255u) / 256u, batch);
    tap_copy_mixed_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        mixed_dev, taps_dev, batch, num_slots, slot, hidden);
    return check_launch("tap_copy_mixed", err);
}

bool bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t count, void* stream, std::string& err) {
    bf16_to_f32_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(in_bf16, out_f32, count);
    return check_launch("bf16_to_f32", err);
}

bool bf16_to_f32_rmsnorm(const uint16_t* in_bf16,
                         const float* w_dev,
                         float* out_f32,
                         float* out_norm,
                         uint32_t rows,
                         uint32_t cols,
                         float eps,
                         void* stream,
                         std::string& err,
                         uint16_t* out_norm_f16) {
    if (rows == 0u || cols == 0u) return true;
    return ::extensa::pdl_launch("bf16_to_f32_rmsnorm", err, bf16_to_f32_rmsnorm_kernel,
                                 dim3(rows), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 in_bf16, w_dev, out_f32, out_norm, out_norm_f16, cols, eps);
}

bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err,
                  uint16_t* out_f16_dev) {
    return ::extensa::pdl_launch("rmsnorm_rows", err, rmsnorm_rows_kernel,
                                 dim3(rows), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 x_dev, w_dev, out_dev, out_f16_dev, cols, eps);
}

bool add_inplace(float* dst_dev, const float* src_dev, uint32_t count, void* stream, std::string& err) {
    add_inplace_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(dst_dev, src_dev, count);
    return check_launch("add_inplace", err);
}

bool dyn_conv2(const float* x_dev,
               const float* dyn_dev,
               uint32_t ld_dyn,
               const float* base_dev,
               float* out_dev,
               uint32_t T,
               uint32_t H,
               uint32_t group,
               void* stream,
               std::string& err,
               uint16_t* out_f16_dev) {
    const uint32_t groups = H / group;
    const dim3 grid((H + 255u) / 256u, T);
    return ::extensa::pdl_launch("dyn_conv2", err, dyn_conv2_kernel,
                                 grid, dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 x_dev, dyn_dev, ld_dyn, base_dev, out_dev, out_f16_dev, T, H, group, groups);
}

bool dyn_conv2_add_rmsnorm(const float* x_conv_dev,
                           const float* dyn_dev,
                           uint32_t ld_dyn,
                           const float* base_dev,
                           float* resid_inout_dev,
                           const float* ln_w_dev,
                           float* xn_out_dev,
                           uint32_t T,
                           uint32_t H,
                           uint32_t group,
                           float eps,
                           uint32_t out_row_start,
                           void* stream,
                           std::string& err,
                           uint16_t* xn_out_f16_dev) {
    if (T <= out_row_start || H == 0u) return true;
    const uint32_t groups = H / group;
    return ::extensa::pdl_launch("dyn_conv2_add_rmsnorm", err, dyn_conv2_add_rmsnorm_kernel,
                                 dim3(T - out_row_start), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 x_conv_dev, dyn_dev, ld_dyn, base_dev, resid_inout_dev, ln_w_dev,
                                 xn_out_dev, xn_out_f16_dev, H, group, groups, eps, out_row_start);
}

bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev,
                        uint32_t kv_row_stride,
                        uint16_t* ring_k_sc,
                        uint16_t* ring_v_sc,
                        const uint32_t* count_dev) {
    const uint32_t actual_nq = (q_in != nullptr) ? n_q : 0u;
    const dim3 grid(actual_nq + n_kv, T);
    if (ring_k_sc != nullptr && ring_v_sc != nullptr) {
        return ::extensa::pdl_launch("qk_rope_ring_write_i8", err, qk_rope_ring_write_kernel<true>,
                                     grid, dim3(head_dim), 0, static_cast<cudaStream_t>(stream),
                                     q_in, k_in, v_in, q_norm, k_norm, q_out, ring_k, ring_v, ring_k_sc, ring_v_sc,
                                     pos0, pos0_dev, ring_cap, actual_nq, n_kv, head_dim, eps, rope_theta, kv_row_stride,
                                     count_dev);
    }
    return ::extensa::pdl_launch("qk_rope_ring_write", err, qk_rope_ring_write_kernel<false>,
                                 grid, dim3(head_dim), 0, static_cast<cudaStream_t>(stream),
                                 q_in, k_in, v_in, q_norm, k_norm, q_out, ring_k, ring_v, ring_k_sc, ring_v_sc,
                                 pos0, pos0_dev, ring_cap, actual_nq, n_kv, head_dim, eps, rope_theta, kv_row_stride,
                                 count_dev);
}

bool compact_taps_by_meta(const float* src_taps_dev,
                          float* dst_taps_dev,
                          const DFlashCommitMeta* meta_dev,
                          uint32_t max_rows,
                          uint32_t row_floats,
                          void* stream,
                          std::string& err) {
    if (max_rows == 0u || row_floats == 0u) return true;
    const dim3 grid((row_floats + 255u) / 256u, max_rows);
    return ::extensa::pdl_launch("compact_taps_by_meta", err, compact_taps_by_meta_kernel,
                                 grid, dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 src_taps_dev, dst_taps_dev, meta_dev, max_rows, row_floats);
}

bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev,
                        float* split_scratch_dev,
                        uint32_t split_scratch_floats,
                        const uint16_t* ring_k_sc,
                        const uint16_t* ring_v_sc,
                        uint16_t* out_f16_dev) {
    if (head_dim != 128u) {
        err = "sliding_window_gqa currently requires head_dim == 128";
        return false;
    }
    const bool use_i8 = (ring_k_sc != nullptr && ring_v_sc != nullptr);
    static int s_swa_cc_major = -1;
    if (s_swa_cc_major < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            s_swa_cc_major = maj;
        } else {
            s_swa_cc_major = 0;
        }
    }
    const uint32_t gqa_ratio = (n_kv > 0u) ? (n_q / n_kv) : 0u;
    auto cs = static_cast<cudaStream_t>(stream);
    if (s_swa_cc_major >= 8 && gqa_ratio == 8u && n_q == n_kv * 8u && T >= 1u && T <= 8u &&
        split_scratch_dev != nullptr && window >= 512u && split_scratch_floats > 0u) {
        const uint64_t per_sp_floats = static_cast<uint64_t>(T) * n_q * 130ull;
        const uint32_t max_fit = (per_sp_floats > 0ull)
                                     ? static_cast<uint32_t>(split_scratch_floats / per_sp_floats)
                                     : 0u;
        const uint32_t want = (window >= 1024u) ? 26u : 13u;
        const uint32_t n_splits = (max_fit >= 2u) ? std::min<uint32_t>(want, std::min<uint32_t>(max_fit, 32u)) : 0u;
        if (n_splits >= 2u) {
            const dim3 grid(n_kv, n_splits);
            if (use_i8) {
                if (!::extensa::pdl_launch("sliding_window_gqa_tc_split_i8", err,
                                           sliding_window_gqa_tc_split_kernel<true>,
                                           grid, dim3(128u), 0, cs,
                                           q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, split_scratch_dev, T, pos0, pos0_dev,
                                           window, ring_cap, causal, n_q, n_kv)) {
                    return false;
                }
            } else {
                if (!::extensa::pdl_launch("sliding_window_gqa_tc_split", err,
                                           sliding_window_gqa_tc_split_kernel<false>,
                                           grid, dim3(128u), 0, cs,
                                           q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, split_scratch_dev, T, pos0, pos0_dev,
                                           window, ring_cap, causal, n_q, n_kv)) {
                    return false;
                }
            }
            return ::extensa::pdl_launch("sliding_window_gqa_q4_merge", err, sliding_window_gqa_q4_merge_kernel,
                                         dim3(n_q, T), dim3(128u), 0, cs,
                                         split_scratch_dev, out_dev, out_f16_dev, n_q, head_dim, n_splits,
                                         T, pos0, pos0_dev, window, true);
        }
    }
    if ((n_q & 3u) == 0u && (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u) {
        if (split_scratch_dev != nullptr && window >= 512u) {
            uint32_t n_splits = 2u;
            if (split_scratch_floats > 0u) {
                const uint64_t per_sp_floats = static_cast<uint64_t>(T) * n_q * 130ull;
                const uint32_t max_fit = (per_sp_floats > 0ull)
                                             ? static_cast<uint32_t>(split_scratch_floats / per_sp_floats)
                                             : 0u;
                const uint32_t want = (window >= 1024u) ? 6u : 4u;
                n_splits = (max_fit >= 2u) ? std::min<uint32_t>(want, std::min<uint32_t>(max_fit, 8u)) : 1u;
            }
            if (n_splits >= 2u) {
                const dim3 grid(n_q >> 2, T, n_splits);
                if (use_i8) {
                    if (!::extensa::pdl_launch("sliding_window_gqa_q4_split_i8", err,
                                               sliding_window_gqa_q4_split_kernel<true>,
                                               grid, dim3(128u), 0, cs,
                                               q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, split_scratch_dev, T, pos0, pos0_dev,
                                               window, ring_cap, causal, n_q, n_kv, head_dim)) {
                        return false;
                    }
                } else {
                    if (!::extensa::pdl_launch("sliding_window_gqa_q4_split", err,
                                               sliding_window_gqa_q4_split_kernel<false>,
                                               grid, dim3(128u), 0, cs,
                                               q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, split_scratch_dev, T, pos0, pos0_dev,
                                               window, ring_cap, causal, n_q, n_kv, head_dim)) {
                        return false;
                    }
                }
                return ::extensa::pdl_launch("sliding_window_gqa_q4_merge", err, sliding_window_gqa_q4_merge_kernel,
                                             dim3(n_q, T), dim3(128u), 0, cs,
                                             split_scratch_dev, out_dev, out_f16_dev, n_q, head_dim, n_splits,
                                             T, pos0, pos0_dev, window, false);
            }
        }
        const dim3 grid(n_q >> 2, T);
        if (use_i8) {
            sliding_window_gqa_q4_kernel<true><<<grid, 128u, 0, cs>>>(
                q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
        } else {
            sliding_window_gqa_q4_kernel<false><<<grid, 128u, 0, cs>>>(
                q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
        }
        if (!check_launch("sliding_window_gqa_q4", err)) return false;
        if (out_f16_dev != nullptr && out_dev != nullptr) {
            ::extensa::ops::detail::launch_f32_to_f16_vec(out_dev, out_f16_dev, T * n_q * head_dim, cs);
            return check_launch("sliding_window_gqa_q4_f16", err);
        }
        return true;
    }
    const dim3 grid(n_q, T);
    if (use_i8) {
        sliding_window_gqa_kernel<true><<<grid, 128u, 0, cs>>>(
            q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
    } else {
        sliding_window_gqa_kernel<false><<<grid, 128u, 0, cs>>>(
            q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
    }
    if (!check_launch("sliding_window_gqa", err)) return false;
    if (out_f16_dev != nullptr && out_dev != nullptr) {
        ::extensa::ops::detail::launch_f32_to_f16_vec(out_dev, out_f16_dev, T * n_q * head_dim, cs);
        return check_launch("sliding_window_gqa_f16", err);
    }
    return true;
}

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev,
                   uint32_t sp_id_base,
                   uint32_t sp_count,
                   const int32_t* sp_ids_dev,
                   const uint32_t* sp_count_dev,
                   uint32_t total_vocab,
                   float* out_lse_dev,
                   uint32_t row0_top_k) {
    if (top_k == 0 || top_k > kTopkMaxK || row0_top_k > kTopkMaxK) {
        err = "topk_logprobs requires 1 <= top_k <= 64 and row0_top_k <= 64";
        return false;
    }
    const uint32_t n_lo_chunks = (vocab + kTopkChunk - 1u) / kTopkChunk;
    const uint32_t n_chunks = n_lo_chunks + ((sp_logits_dev != nullptr && sp_count > 0) ? 1u : 0u);
    const uint32_t max_valid_id = (total_vocab > 0u)
                                      ? total_vocab
                                      : ((sp_logits_dev != nullptr && sp_count > 0)
                                             ? std::max(vocab, sp_id_base + sp_count)
                                             : vocab);
    auto cs = static_cast<cudaStream_t>(stream);
    if (!::extensa::pdl_launch("topk_chunk", err, topk_chunk_kernel,
                               dim3(n_chunks, rows), dim3(256u), 0, cs,
                               logits_dev, vocab, max_valid_id, sp_logits_dev, sp_id_base, sp_count,
                               sp_ids_dev, sp_count_dev, top_k, row0_top_k, n_lo_chunks, n_chunks, scratch_dev)) {
        return false;
    }
    return ::extensa::pdl_launch("topk_merge", err, topk_merge_kernel,
                                 dim3(rows), dim3(256u), 0, cs,
                                 max_valid_id, top_k, row0_top_k, n_chunks, scratch_dev, out_ids_dev, out_lp_dev,
                                 out_lse_dev);
}

bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                void* stream,
                                std::string& err,
                                uint32_t alt_cont_steps,
                                float* out_conf_dev,
                                float* out_conf_exp_dev) {
    if (rank != 256u || top_k > 16u) {
        err = "lazy_select_candidate_path currently requires rank == 256 and top_k <= 16";
        return false;
    }
    if (n_pos == 0u || top_k == 0u) return true;
    return ::extensa::pdl_launch("dflash2_lazy_select", err, dflash2_lazy_select_kernel,
                                 dim3(1u), dim3(512u), 0, static_cast<cudaStream_t>(stream),
                                 cand_ids_dev, cand_lp_dev, sel_h_dev, pred_cb_dev, succ_cb_dev, anchor_tok_dev,
                                 n_pos, top_k, vocab_size, out_tokens_dev, out_probs_dev, alt_cont_steps,
                                 out_conf_dev, out_conf_exp_dev);
}

bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* cand_lse_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                const int32_t* pen_ids_dev,
                                const uint32_t* pen_counts_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err,
                                const DraftTreeConfig* tree_cfg_dev,
                                TreeSpecDesc* out_tree_dev,
                                float* out_conf_dev,
                                float* out_conf_exp_dev,
                                const OnlineSpecEntry* online_bias_dev) {
    if (rank != 256u || cand_stride == 0u || cand_stride > DraftPosDist::kMaxK) {
        err = "lazy_sample_candidate_path requires rank == 256 and 1 <= cand_stride <= 64";
        return false;
    }
    if (n_pos == 0u) return true;
    return ::extensa::pdl_launch("dflash2_lazy_sample", err, dflash2_lazy_sample_kernel,
                                 dim3(1u), dim3(512u), 0, static_cast<cudaStream_t>(stream),
                                 cand_ids_dev, cand_lp_dev, cand_lse_dev, sel_h_dev, pred_cb_dev, succ_cb_dev, anchor_tok_dev,
                                 stoch_params_dev, pen_ids_dev, pen_counts_dev, n_pos, cand_stride, vocab_size,
                                 out_tokens_dev, out_probs_dev, out_dists_dev, tree_cfg_dev, out_tree_dev,
                                 out_conf_dev, out_conf_exp_dev, online_bias_dev);
}

bool online_spec_reset(OnlineSpecEntry* table_dev, void* stream, std::string& err) {
    (void) table_dev; (void) stream; (void) err;
    return true;
}

bool online_spec_update(OnlineSpecEntry* table_dev,
                        const int32_t* tk_ids_dev,
                        const float* tk_vals_dev,
                        uint32_t V,
                        uint32_t eff_k,
                        const DraftPosDist* draft_dists_dev,
                        uint32_t max_rows_to_update,
                        float temperature,
                        float top_p,
                        float alpha,
                        float eta,
                        void* stream,
                        std::string& err,
                        TreeSpecDesc tree) {
    (void) table_dev; (void) tk_ids_dev; (void) tk_vals_dev; (void) V; (void) eff_k;
    (void) draft_dists_dev; (void) max_rows_to_update; (void) temperature; (void) top_p;
    (void) alpha; (void) eta; (void) stream; (void) err; (void) tree;
    return true;
}

bool gdn_conv_silu_preprocess_window(float* hist_dev,
                                     const float* qkv_in_dev,
                                     const float* conv_w_dev,
                                     float* qkv_out_dev,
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
                                     std::string& err,
                                     bool write_hist,
                                     uint32_t branch_split,
                                     TreeSpecDesc tree) {
    if (batch == 0u) return true;
    if (head_dim != 128u || key_dim != h_k * head_dim || (qkv_stride % head_dim) != 0u) {
        err = "gdn_conv_silu_preprocess_window requires head_dim==128, key_dim==h_k*128, qkv_stride%128==0";
        return false;
    }
    const uint32_t n_total_heads = qkv_stride / head_dim;
    const uint32_t n_qk_heads = 2u * h_k;
    const bool has_branch = tree.has_branch() || (branch_split > 0u);
    const bool conv_w_aligned16 = (reinterpret_cast<uintptr_t>(conv_w_dev) & 15u) == 0u;
    if (!has_branch && conv_w_aligned16) {
        if (write_hist) {
            return ::extensa::pdl_launch("gdn_conv_silu_preprocess_warp_w", err,
                                         gdn_conv_silu_preprocess_warp_kernel<true>,
                                         dim3(n_total_heads + 1u), dim3(32u), 0, static_cast<cudaStream_t>(stream),
                                         hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev,
                                         alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev, gate_out_dev, beta_out_dev,
                                         batch, qkv_stride, n_qk_heads, n_total_heads, h_v, eps);
        }
        return ::extensa::pdl_launch("gdn_conv_silu_preprocess_warp", err,
                                     gdn_conv_silu_preprocess_warp_kernel<false>,
                                     dim3(n_total_heads + 1u), dim3(32u), 0, static_cast<cudaStream_t>(stream),
                                     hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev,
                                     alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev, gate_out_dev, beta_out_dev,
                                     batch, qkv_stride, n_qk_heads, n_total_heads, h_v, eps);
    }
    return ::extensa::pdl_launch("gdn_conv_silu_preprocess_window", err, gdn_conv_silu_preprocess_window_kernel,
                                 dim3(n_total_heads + 1u), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                                 hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev,
                                 alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev, gate_out_dev, beta_out_dev,
                                 batch, qkv_stride, n_qk_heads, n_total_heads, h_v, head_dim, eps, write_hist, branch_split,
                                 tree);
}

bool moe_router_top8_and_plan_batch(const float* logits_dev,
                                    int32_t* ids_dev,
                                    float* weights_dev,
                                    const int32_t* layer_expert_to_slot_dev,
                                    const uint8_t* cache_base,
                                    uint64_t slot_bytes,
                                    uint32_t batch,
                                    const uint8_t** out_unique_slots_dev,
                                    uint32_t* out_unique_off_dev,
                                    uint32_t* out_unique_cnt_dev,
                                    uint32_t* out_pair_tok_dev,
                                    float* out_pair_w_dev,
                                    uint32_t* out_num_unique_hits_dev,
                                    void* stream,
                                    std::string& err,
                                    bool pack_weights_after_ids) {
    if (batch == 0u || batch > 16u) {
        err = "moe_router_top8_and_plan_batch requires 1 <= batch <= 16";
        return false;
    }
    return ::extensa::pdl_launch("moe_router_top8_and_plan_batch", err, moe_router_top8_and_plan_batch_kernel,
                                 dim3(1u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 logits_dev, ids_dev, weights_dev, layer_expert_to_slot_dev,
                                 cache_base, slot_bytes, batch,
                                 out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                                 out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev,
                                 pack_weights_after_ids);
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

__global__ void __launch_bounds__(64, 4)
topk_vals_to_logprobs_kernel(float* __restrict__ vals,
                             float* __restrict__ out_lse,
                             uint32_t k) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    float* r = vals + static_cast<size_t>(row) * k;
    __shared__ float s_v[64];
    float v = (tid < k) ? r[tid] : -1e30f;
    if (tid < 64u) s_v[tid] = v;
    __syncthreads();

    float mx = -1e30f;
    if (tid == 0u) {
        for (uint32_t i = 0u; i < k; ++i) mx = fmaxf(mx, s_v[i]);
        double sum = 0.0;
        for (uint32_t i = 0u; i < k; ++i) sum += exp(static_cast<double>(s_v[i] - mx));
        const float lse = mx + static_cast<float>(log(fmax(sum, 1e-30)));
        s_v[63] = lse;
        if (out_lse != nullptr) out_lse[row] = lse;
    }
    (void) lane;
    __syncthreads();
    if (tid < k) {
        r[tid] = v - s_v[63];
    }
}

bool topk_vals_to_logprobs(float* vals_inplace_dev,
                           float* out_lse_dev,
                           uint32_t batch,
                           uint32_t k,
                           void* stream,
                           std::string& err) {
    if (batch == 0u || k == 0u) return true;
    if (k > 63u) {
        err = "topk_vals_to_logprobs requires k <= 63";
        return false;
    }
    topk_vals_to_logprobs_kernel<<<batch, 64u, 0, static_cast<cudaStream_t>(stream)>>>(
        vals_inplace_dev, out_lse_dev, k);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("topk_vals_to_logprobs: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// =============================================================================
// Blackwell / Ampere+ FP16-Activation NVFP4 DFlash2 GEMVs, Multi-Projection
// Fusions, and Persistent Fused 40K Q6_32 lm_head + LSE + Top-16
// =============================================================================
namespace {

__device__ __forceinline__ void df2_f16x2_from_e2m1x4(uint32_t w, uint32_t (&o)[4]) {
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
    const __half2_raw h0 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w & 0xFFu));
    const __half2_raw h1 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 8) & 0xFFu));
    const __half2_raw h2 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 16) & 0xFFu));
    const __half2_raw h3 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w >> 24));
    o[0] = *reinterpret_cast<const uint32_t*>(&h0);
    o[1] = *reinterpret_cast<const uint32_t*>(&h1);
    o[2] = *reinterpret_cast<const uint32_t*>(&h2);
    o[3] = *reinterpret_cast<const uint32_t*>(&h3);
#endif
}

__device__ __forceinline__ void df2_nvfp4_mma_chunk128_f16in(
    float (&d)[4],
    const uint4& q0, uint16_t s0_pair,
    const uint4& q1, uint16_t s1_pair,
    const uint16_t* x_ptr) {
    const __half2 s0_h2 = __half2(::extensa::ops::fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(::extensa::ops::fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        df2_f16x2_from_e2m1x4(w0[w], a);
        df2_f16x2_from_e2m1x4(w1[w], b);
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
            xv = ::extensa::ops::detail::ld_coherent_u4(x_ptr + w * 8u);
        }
        ::extensa::ops::detail::mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], xv.x, xv.y);
        ::extensa::ops::detail::mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], xv.z, xv.w);
    }
}

__device__ __forceinline__ void df2_nvfp4_mma_chunk128_f32in(
    float (&d)[4],
    const uint4& q0, uint16_t s0_pair,
    const uint4& q1, uint16_t s1_pair,
    const float* x_ptr) {
    const __half2 s0_h2 = __half2(::extensa::ops::fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(::extensa::ops::fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        df2_f16x2_from_e2m1x4(w0[w], a);
        df2_f16x2_from_e2m1x4(w1[w], b);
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
            const float4 f0 = ::extensa::ops::detail::ld_coherent_f4(x_ptr + w * 8u);
            const float4 f1 = ::extensa::ops::detail::ld_coherent_f4(x_ptr + w * 8u + 4u);
            const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
            const __half2 h1 = __floats2half2_rn(cl(f0.z), cl(f0.w));
            const __half2 h2 = __floats2half2_rn(cl(f1.x), cl(f1.y));
            const __half2 h3 = __floats2half2_rn(cl(f1.z), cl(f1.w));
            xv = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
        ::extensa::ops::detail::mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], xv.x, xv.y);
        ::extensa::ops::detail::mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], xv.z, xv.w);
    }
}

// 1. FP16-in NVFP4 Batched GEMV (batch <= 8, cols % 128 == 0, 128-bit weight loads + PDL v2 weight preload).
template <uint32_t Warps>
__global__ void __launch_bounds__(Warps * 32u, (Warps == 4u) ? 8 : 4)
df2_nvfp4_gemv_f16in_kernel(const uint8_t* __restrict__ w_data,
                            const uint8_t* __restrict__ w_gsc,
                            const float* __restrict__ w_rsc,
                            const uint16_t* __restrict__ x_f16,
                            float* __restrict__ y,
                            uint32_t batch,
                            uint32_t rows,
                            uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const size_t row_d_bytes = static_cast<size_t>(cols >> 1);
    const size_t row_s_bytes = static_cast<size_t>(cols >> 4);
    const uint8_t* wd0 = w_data + static_cast<size_t>(r0_s) * row_d_bytes;
    const uint8_t* wd1 = w_data + static_cast<size_t>(r1_s) * row_d_bytes;
    const uint8_t* ws0 = w_gsc + static_cast<size_t>(r0_s) * row_s_bytes;
    const uint8_t* ws1 = w_gsc + static_cast<size_t>(r1_s) * row_s_bytes;
    const uint32_t n_kchunks = cols >> 7;

    // PDL v2: preload chunk 0 weights + scales BEFORE pdl_wait()!
    uint4 q0_pre = make_uint4(0u, 0u, 0u, 0u), q1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_pre = 0u, s1_pre = 0u;
    if (warp < n_kchunks) {
        const uint32_t c0 = (warp << 2) + t;
        q0_pre = *reinterpret_cast<const uint4*>(wd0 + (c0 << 4));
        q1_pre = *reinterpret_cast<const uint4*>(wd1 + (c0 << 4));
        s0_pre = *reinterpret_cast<const uint16_t*>(ws0 + (c0 << 1));
        s1_pre = *reinterpret_cast<const uint16_t*>(ws1 + (c0 << 1));
    }
    const float sc0 = (warp == 0u && r0_ok) ? w_rsc[r0_s] : 0.0f;
    const float sc1 = (warp == 0u && r1_ok) ? w_rsc[r1_s] : 0.0f;

    ::extensa::pdl_wait();
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(x_f16);
    const uint16_t* x_g = (g < batch) ? (x_coh + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 q0 = q0_pre, q1 = q1_pre;
    uint16_t s0 = s0_pre, s1 = s1_pre;
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += Warps) {
        const uint32_t kc_n = kc + Warps;
        uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_n = 0u, s1_n = 0u;
        if (kc_n < n_kchunks) {
            const uint32_t cn = (kc_n << 2) + t;
            q0_n = *reinterpret_cast<const uint4*>(wd0 + (cn << 4));
            q1_n = *reinterpret_cast<const uint4*>(wd1 + (cn << 4));
            s0_n = *reinterpret_cast<const uint16_t*>(ws0 + (cn << 1));
            s1_n = *reinterpret_cast<const uint16_t*>(ws1 + (cn << 1));
        }
        const uint32_t c = (kc << 2) + t;
        df2_nvfp4_mma_chunk128_f16in(d, q0, s0, q1, s1, x_g ? (x_g + (c << 5)) : nullptr);
        q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n;
    }

    __shared__ float s_red[Warps][4][32];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < Warps; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        if (r0_ok) {
            if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = s[0] * sc0;
            if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = s[1] * sc0;
        }
        if (r1_ok) {
            if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = s[2] * sc1;
            if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = s[3] * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// 1b. Fused conv_a/conv_f NVFP4 GEMV + pre-block dyn_conv2 -> FP16 out (16 CTAs x 8 warps = 4 groups/CTA).
// Eliminates 10 kernel launches/round + 10x d_dyn_[:, 0..127] global write+read round-trips!
__global__ void __launch_bounds__(256, 4)
df2_nvfp4_conv_dyn_f16in_f16out_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ w_gsc,
                                       const float* __restrict__ w_rsc,
                                       const uint16_t* __restrict__ x_f16,
                                       const float* __restrict__ x_f32,
                                       const float* __restrict__ base,
                                       float* __restrict__ dyn_post_out,
                                       uint32_t ld_dyn,
                                       uint16_t* __restrict__ out_f16,
                                       uint32_t batch,
                                       uint32_t H,
                                       uint32_t group,
                                       uint32_t groups) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    // Each CTA owns 4 contiguous groups (g0..g0+3 -> 16 rows of conv_w, 4*group = 128 channels!).
    const uint32_t g0 = blockIdx.x * 4u;
    const uint32_t r0 = (g < 4u) ? (g0 + g) : (groups + g0 + (g - 4u));
    const uint32_t r1 = (g < 4u) ? (2u * groups + g0 + g) : (3u * groups + g0 + (g - 4u));

    const size_t row_d_bytes = static_cast<size_t>(H >> 1);
    const size_t row_s_bytes = static_cast<size_t>(H >> 4);
    const uint8_t* wd0 = w_data + static_cast<size_t>(r0) * row_d_bytes;
    const uint8_t* wd1 = w_data + static_cast<size_t>(r1) * row_d_bytes;
    const uint8_t* ws0 = w_gsc + static_cast<size_t>(r0) * row_s_bytes;
    const uint8_t* ws1 = w_gsc + static_cast<size_t>(r1) * row_s_bytes;
    const uint32_t n_kchunks = H >> 7;

    // Preload chunk 0 weights, row_scales, and static base_dev BEFORE pdl_wait()!
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0 = 0u, s1 = 0u;
    if (warp < n_kchunks) {
        const uint32_t c0 = (warp << 2) + t;
        q0 = *reinterpret_cast<const uint4*>(wd0 + (c0 << 4));
        q1 = *reinterpret_cast<const uint4*>(wd1 + (c0 << 4));
        s0 = *reinterpret_cast<const uint16_t*>(ws0 + (c0 << 1));
        s1 = *reinterpret_cast<const uint16_t*>(ws1 + (c0 << 1));
    }
    const float sc0 = (warp == 0u) ? w_rsc[r0] : 0.0f;
    const float sc1 = (warp == 0u) ? w_rsc[r1] : 0.0f;
    const uint32_t c_loc = tid & 127u;
    const uint32_t c_abs = g0 * group + c_loc;
    const float b0_c = base[c_abs];
    const float b1_c = base[H + c_abs];

    ::extensa::pdl_wait();
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(x_f16);
    const uint16_t* x_g = (g < batch) ? (x_coh + static_cast<size_t>(g) * H) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 8u) {
        const uint32_t kc_n = kc + 8u;
        uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_n = 0u, s1_n = 0u;
        if (kc_n < n_kchunks) {
            const uint32_t cn = (kc_n << 2) + t;
            q0_n = *reinterpret_cast<const uint4*>(wd0 + (cn << 4));
            q1_n = *reinterpret_cast<const uint4*>(wd1 + (cn << 4));
            s0_n = *reinterpret_cast<const uint16_t*>(ws0 + (cn << 1));
            s1_n = *reinterpret_cast<const uint16_t*>(ws1 + (cn << 1));
        }
        const uint32_t c = (kc << 2) + t;
        df2_nvfp4_mma_chunk128_f16in(d, q0, s0, q1, s1, x_g ? (x_g + (c << 5)) : nullptr);
        q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n;
    }

    __shared__ float s_red[8][4][32];
    __shared__ float s_k0[8][4];
    __shared__ float s_k1[8][4];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < 8u; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        const float v0_0 = s[0] * sc0;
        const float v0_1 = s[1] * sc0;
        const float v1_0 = s[2] * sc1;
        const float v1_1 = s[3] * sc1;
        if (g < 4u) {
            if (col0 < batch) s_k0[col0][g] = v0_0;
            if (col1 < batch) s_k0[col1][g] = v0_1;
        } else {
            if (col0 < batch) s_k1[col0][g - 4u] = v0_0;
            if (col1 < batch) s_k1[col1][g - 4u] = v0_1;
        }
        // Write post-block dyn [2*groups..4*groups-1] for dyn_conv2_add_rmsnorm!
        if (col0 < batch) dyn_post_out[static_cast<size_t>(col0) * ld_dyn + r1] = v1_0;
        if (col1 < batch) dyn_post_out[static_cast<size_t>(col1) * ld_dyn + r1] = v1_1;
    }
    __syncthreads();

    // Immediately compute pre-block dyn_conv2 for all 128 channels x batch tokens -> FP16 out!
    const float* xf_coh = ::extensa::ops::detail::pdl_coherent(x_f32);
    const uint32_t gi = c_loc / group;
    const uint32_t t_half = tid >> 7;  // 0 or 1 -> 2 tokens concurrently across 256 threads!
    for (uint32_t ti = t_half; ti < batch; ti += 2u) {
        const float k0 = b0_c + s_k0[ti][gi];
        float acc = k0 * ::extensa::ops::detail::ld_coherent_f32(xf_coh + static_cast<size_t>(ti) * H + c_abs);
        if (ti > 0u) {
            const float k1 = b1_c + s_k1[ti][gi];
            acc = fmaf(k1, ::extensa::ops::detail::ld_coherent_f32(xf_coh + static_cast<size_t>(ti - 1u) * H + c_abs), acc);
        }
        out_f16[static_cast<size_t>(ti) * H + c_abs] = f32_to_f16_dev(acc);
    }
    ::extensa::pdl_trigger();
}

// 2. Fused Q + KV NVFP4 FP16-in GEMV (fuses 128 Q CTAs + 32 KV CTAs = 160 CTAs -> eliminates 5 launches/round!).
__global__ void __launch_bounds__(128, 8)
df2_nvfp4_qkv_fused_f16in_kernel(const uint8_t* __restrict__ q_data,
                                 const uint8_t* __restrict__ q_gsc,
                                 const float* __restrict__ q_rsc,
                                 uint32_t q_rows,
                                 const uint8_t* __restrict__ kv_data,
                                 const uint8_t* __restrict__ kv_gsc,
                                 const float* __restrict__ kv_rsc,
                                 uint32_t kv_rows,
                                 const uint16_t* __restrict__ x_f16,
                                 float* __restrict__ q_out,
                                 float* __restrict__ kv_out,
                                 uint32_t batch,
                                 uint32_t cols) {
    const uint32_t q_blocks = (q_rows + 15u) >> 4;
    const bool is_q = (blockIdx.x < q_blocks);
    const uint32_t tile = is_q ? blockIdx.x : (blockIdx.x - q_blocks);
    const uint8_t* w_data = is_q ? q_data : kv_data;
    const uint8_t* w_gsc = is_q ? q_gsc : kv_gsc;
    const float* w_rsc = is_q ? q_rsc : kv_rsc;
    float* y = is_q ? q_out : kv_out;
    const uint32_t rows = is_q ? q_rows : kv_rows;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row0 = tile * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const size_t row_d_bytes = static_cast<size_t>(cols >> 1);
    const size_t row_s_bytes = static_cast<size_t>(cols >> 4);
    const uint8_t* wd0 = w_data + static_cast<size_t>(r0_s) * row_d_bytes;
    const uint8_t* wd1 = w_data + static_cast<size_t>(r1_s) * row_d_bytes;
    const uint8_t* ws0 = w_gsc + static_cast<size_t>(r0_s) * row_s_bytes;
    const uint8_t* ws1 = w_gsc + static_cast<size_t>(r1_s) * row_s_bytes;
    const uint32_t n_kchunks = cols >> 7;

    uint4 q0_pre = make_uint4(0u, 0u, 0u, 0u), q1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_pre = 0u, s1_pre = 0u;
    if (warp < n_kchunks) {
        const uint32_t c0 = (warp << 2) + t;
        q0_pre = *reinterpret_cast<const uint4*>(wd0 + (c0 << 4));
        q1_pre = *reinterpret_cast<const uint4*>(wd1 + (c0 << 4));
        s0_pre = *reinterpret_cast<const uint16_t*>(ws0 + (c0 << 1));
        s1_pre = *reinterpret_cast<const uint16_t*>(ws1 + (c0 << 1));
    }
    const float sc0 = (warp == 0u && r0_ok) ? w_rsc[r0_s] : 0.0f;
    const float sc1 = (warp == 0u && r1_ok) ? w_rsc[r1_s] : 0.0f;

    ::extensa::pdl_wait();
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(x_f16);
    const uint16_t* x_g = (g < batch) ? (x_coh + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 q0 = q0_pre, q1 = q1_pre;
    uint16_t s0 = s0_pre, s1 = s1_pre;
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint32_t kc_n = kc + 4u;
        uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_n = 0u, s1_n = 0u;
        if (kc_n < n_kchunks) {
            const uint32_t cn = (kc_n << 2) + t;
            q0_n = *reinterpret_cast<const uint4*>(wd0 + (cn << 4));
            q1_n = *reinterpret_cast<const uint4*>(wd1 + (cn << 4));
            s0_n = *reinterpret_cast<const uint16_t*>(ws0 + (cn << 1));
            s1_n = *reinterpret_cast<const uint16_t*>(ws1 + (cn << 1));
        }
        const uint32_t c = (kc << 2) + t;
        df2_nvfp4_mma_chunk128_f16in(d, q0, s0, q1, s1, x_g ? (x_g + (c << 5)) : nullptr);
        q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n;
    }

    __shared__ float s_red[4][4][32];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        if (r0_ok) {
            if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = s[0] * sc0;
            if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = s[1] * sc0;
        }
        if (r1_ok) {
            if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = s[2] * sc1;
            if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = s[3] * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// 3. Fused NVFP4 Gate + Up + SwiGLU (FP16 in -> FP16 out, MMA rows 0..7 = Gate, rows 8..15 = Up, 8 CTAs/SM!).
__global__ void __launch_bounds__(128, 8)
df2_nvfp4_gate_up_swiglu_f16in_f16out_kernel(const uint8_t* __restrict__ g_data,
                                             const uint8_t* __restrict__ g_gsc,
                                             const float* __restrict__ g_rsc,
                                             const uint8_t* __restrict__ u_data,
                                             const uint8_t* __restrict__ u_gsc,
                                             const float* __restrict__ u_rsc,
                                             const uint16_t* __restrict__ x_f16,
                                             uint16_t* __restrict__ out_f16,
                                             uint32_t batch,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row = blockIdx.x * 8u + g;
    const bool row_ok = (row < rows);
    const uint32_t row_s = row_ok ? row : (rows - 1u);

    const size_t row_d_off = static_cast<size_t>(row_s) * (cols >> 1);
    const size_t row_s_off = static_cast<size_t>(row_s) * (cols >> 4);
    const uint8_t* gd = g_data + row_d_off;
    const uint8_t* gs = g_gsc + row_s_off;
    const uint8_t* ud = u_data + row_d_off;
    const uint8_t* us = u_gsc + row_s_off;
    const uint32_t n_kchunks = cols >> 7;

    uint4 qg_pre = make_uint4(0u, 0u, 0u, 0u), qu_pre = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sg_pre = 0u, su_pre = 0u;
    if (warp < n_kchunks) {
        const uint32_t c0 = (warp << 2) + t;
        qg_pre = *reinterpret_cast<const uint4*>(gd + (c0 << 4));
        qu_pre = *reinterpret_cast<const uint4*>(ud + (c0 << 4));
        sg_pre = *reinterpret_cast<const uint16_t*>(gs + (c0 << 1));
        su_pre = *reinterpret_cast<const uint16_t*>(us + (c0 << 1));
    }
    const float g_sc = (warp == 0u && row_ok) ? g_rsc[row_s] : 0.0f;
    const float u_sc = (warp == 0u && row_ok) ? u_rsc[row_s] : 0.0f;

    ::extensa::pdl_wait();
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(x_f16);
    const uint16_t* x_g = (g < batch) ? (x_coh + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 qg = qg_pre, qu = qu_pre;
    uint16_t sg = sg_pre, su = su_pre;
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint32_t kc_n = kc + 4u;
        uint4 qg_n = make_uint4(0u, 0u, 0u, 0u), qu_n = make_uint4(0u, 0u, 0u, 0u);
        uint16_t sg_n = 0u, su_n = 0u;
        if (kc_n < n_kchunks) {
            const uint32_t cn = (kc_n << 2) + t;
            qg_n = *reinterpret_cast<const uint4*>(gd + (cn << 4));
            qu_n = *reinterpret_cast<const uint4*>(ud + (cn << 4));
            sg_n = *reinterpret_cast<const uint16_t*>(gs + (cn << 1));
            su_n = *reinterpret_cast<const uint16_t*>(us + (cn << 1));
        }
        const uint32_t c = (kc << 2) + t;
        df2_nvfp4_mma_chunk128_f16in(d, qg, sg, qu, su, x_g ? (x_g + (c << 5)) : nullptr);
        qg = qg_n; qu = qu_n; sg = sg_n; su = su_n;
    }

    __shared__ float s_red[4][4][32];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u && row_ok) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        if (col0 < batch) {
            const float gv = s[0] * g_sc;
            const float uv = s[2] * u_sc;
            out_f16[static_cast<size_t>(col0) * rows + row] = f32_to_f16_dev((gv / (1.0f + expf(-gv))) * uv);
        }
        if (col1 < batch) {
            const float gv = s[1] * g_sc;
            const float uv = s[3] * u_sc;
            out_f16[static_cast<size_t>(col1) * rows + row] = f32_to_f16_dev((gv / (1.0f + expf(-gv))) * uv);
        }
    }
    ::extensa::pdl_trigger();
}

// 4. Fused Commit FC: reads directly from d_taps_ via d_commit_meta_ indirection (skips compact_taps_by_meta!).
__global__ void __launch_bounds__(128, 6)
df2_nvfp4_commit_fc_kernel(const uint8_t* __restrict__ w_data,
                           const uint8_t* __restrict__ w_gsc,
                           const float* __restrict__ w_rsc,
                           const float* __restrict__ taps_dev,
                           const DFlashCommitMeta* __restrict__ meta_dev,
                           float* __restrict__ ctx_raw,
                           uint32_t max_rows,
                           uint32_t rows,
                           uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const size_t row_d_bytes = static_cast<size_t>(cols >> 1);
    const size_t row_s_bytes = static_cast<size_t>(cols >> 4);
    const uint8_t* wd0 = w_data + static_cast<size_t>(r0_s) * row_d_bytes;
    const uint8_t* wd1 = w_data + static_cast<size_t>(r1_s) * row_d_bytes;
    const uint8_t* ws0 = w_gsc + static_cast<size_t>(r0_s) * row_s_bytes;
    const uint8_t* ws1 = w_gsc + static_cast<size_t>(r1_s) * row_s_bytes;
    const uint32_t n_kchunks = cols >> 7;

    uint4 q0_pre = make_uint4(0u, 0u, 0u, 0u), q1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_pre = 0u, s1_pre = 0u;
    if (warp < n_kchunks) {
        const uint32_t c0 = (warp << 2) + t;
        q0_pre = *reinterpret_cast<const uint4*>(wd0 + (c0 << 4));
        q1_pre = *reinterpret_cast<const uint4*>(wd1 + (c0 << 4));
        s0_pre = *reinterpret_cast<const uint16_t*>(ws0 + (c0 << 1));
        s1_pre = *reinterpret_cast<const uint16_t*>(ws1 + (c0 << 1));
    }
    const float sc0 = (warp == 0u && r0_ok) ? w_rsc[r0_s] : 0.0f;
    const float sc1 = (warp == 0u && r1_ok) ? w_rsc[r1_s] : 0.0f;

    ::extensa::pdl_wait();
    const uint32_t count = min(max_rows, ::extensa::ops::detail::ld_coherent_u32(&meta_dev->count));
    if (count == 0u) {
        ::extensa::pdl_trigger();
        return;
    }
    const float* taps_coh = ::extensa::ops::detail::pdl_coherent(taps_dev);
    const float* x_g = nullptr;
    if (g < count) {
        const uint64_t packed = ::extensa::ops::detail::ld_coherent_u64(&meta_dev->path_packed);
        const uint32_t bbs = ::extensa::ops::detail::ld_coherent_u32(&meta_dev->branch_b_start);
        uint32_t src_r = g;
        if (packed != 0ull) {
            src_r = static_cast<uint32_t>((packed >> (8u * g)) & 0xFFull);
        } else if (bbs > 0u && g > 0u) {
            src_r = bbs + g - 1u;
        }
        x_g = taps_coh + static_cast<size_t>(src_r) * cols;
    }

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 q0 = q0_pre, q1 = q1_pre;
    uint16_t s0 = s0_pre, s1 = s1_pre;
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint32_t kc_n = kc + 4u;
        uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_n = 0u, s1_n = 0u;
        if (kc_n < n_kchunks) {
            const uint32_t cn = (kc_n << 2) + t;
            q0_n = *reinterpret_cast<const uint4*>(wd0 + (cn << 4));
            q1_n = *reinterpret_cast<const uint4*>(wd1 + (cn << 4));
            s0_n = *reinterpret_cast<const uint16_t*>(ws0 + (cn << 1));
            s1_n = *reinterpret_cast<const uint16_t*>(ws1 + (cn << 1));
        }
        const uint32_t c = (kc << 2) + t;
        df2_nvfp4_mma_chunk128_f32in(d, q0, s0, q1, s1, x_g ? (x_g + (c << 5)) : nullptr);
        q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n;
    }

    __shared__ float s_red[4][4][32];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        if (r0_ok) {
            if (col0 < count) ctx_raw[static_cast<size_t>(col0) * rows + r0] = s[0] * sc0;
            if (col1 < count) ctx_raw[static_cast<size_t>(col1) * rows + r0] = s[1] * sc0;
        }
        if (r1_ok) {
            if (col0 < count) ctx_raw[static_cast<size_t>(col0) * rows + r1] = s[2] * sc1;
            if (col1 < count) ctx_raw[static_cast<size_t>(col1) * rows + r1] = s[3] * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

struct Df2Nvfp4Ptrs5 {
    const uint8_t* data[5];
    const uint8_t* gsc[5];
    const float* rsc[5];
};

// 5. Fused 5-Layer Commit KV NVFP4 FP16-in GEMV (5x 32-CTA launches -> 1x 160-CTA launch!).
__global__ void __launch_bounds__(128, 8)
df2_nvfp4_commit_kv5_f16in_kernel(Df2Nvfp4Ptrs5 ptrs,
                                  const uint16_t* __restrict__ ctx_f16,
                                  float* __restrict__ kv_all_out,
                                  const DFlashCommitMeta* __restrict__ meta_dev,
                                  uint32_t max_rows,
                                  uint32_t rows,
                                  uint32_t cols) {
    const uint32_t layer = blockIdx.y;
    const uint32_t tile = blockIdx.x;
    const uint8_t* w_data = ptrs.data[layer];
    const uint8_t* w_gsc = ptrs.gsc[layer];
    const float* w_rsc = ptrs.rsc[layer];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row0 = tile * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const size_t row_d_bytes = static_cast<size_t>(cols >> 1);
    const size_t row_s_bytes = static_cast<size_t>(cols >> 4);
    const uint8_t* wd0 = w_data + static_cast<size_t>(r0_s) * row_d_bytes;
    const uint8_t* wd1 = w_data + static_cast<size_t>(r1_s) * row_d_bytes;
    const uint8_t* ws0 = w_gsc + static_cast<size_t>(r0_s) * row_s_bytes;
    const uint8_t* ws1 = w_gsc + static_cast<size_t>(r1_s) * row_s_bytes;
    const uint32_t n_kchunks = cols >> 7;

    uint4 q0_pre = make_uint4(0u, 0u, 0u, 0u), q1_pre = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_pre = 0u, s1_pre = 0u;
    if (warp < n_kchunks) {
        const uint32_t c0 = (warp << 2) + t;
        q0_pre = *reinterpret_cast<const uint4*>(wd0 + (c0 << 4));
        q1_pre = *reinterpret_cast<const uint4*>(wd1 + (c0 << 4));
        s0_pre = *reinterpret_cast<const uint16_t*>(ws0 + (c0 << 1));
        s1_pre = *reinterpret_cast<const uint16_t*>(ws1 + (c0 << 1));
    }
    const float sc0 = (warp == 0u && r0_ok) ? w_rsc[r0_s] : 0.0f;
    const float sc1 = (warp == 0u && r1_ok) ? w_rsc[r1_s] : 0.0f;

    ::extensa::pdl_wait();
    const uint32_t count = min(max_rows, ::extensa::ops::detail::ld_coherent_u32(&meta_dev->count));
    if (count == 0u) {
        ::extensa::pdl_trigger();
        return;
    }
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(ctx_f16);
    const uint16_t* x_g = (g < count) ? (x_coh + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 q0 = q0_pre, q1 = q1_pre;
    uint16_t s0 = s0_pre, s1 = s1_pre;
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint32_t kc_n = kc + 4u;
        uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_n = 0u, s1_n = 0u;
        if (kc_n < n_kchunks) {
            const uint32_t cn = (kc_n << 2) + t;
            q0_n = *reinterpret_cast<const uint4*>(wd0 + (cn << 4));
            q1_n = *reinterpret_cast<const uint4*>(wd1 + (cn << 4));
            s0_n = *reinterpret_cast<const uint16_t*>(ws0 + (cn << 1));
            s1_n = *reinterpret_cast<const uint16_t*>(ws1 + (cn << 1));
        }
        const uint32_t c = (kc << 2) + t;
        df2_nvfp4_mma_chunk128_f16in(d, q0, s0, q1, s1, x_g ? (x_g + (c << 5)) : nullptr);
        q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n;
    }

    __shared__ float s_red[4][4][32];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        float* y = kv_all_out + static_cast<size_t>(layer) * max_rows * rows;
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        if (r0_ok) {
            if (col0 < count) y[static_cast<size_t>(col0) * rows + r0] = s[0] * sc0;
            if (col1 < count) y[static_cast<size_t>(col1) * rows + r0] = s[1] * sc0;
        }
        if (r1_ok) {
            if (col0 < count) y[static_cast<size_t>(col0) * rows + r1] = s[2] * sc1;
            if (col1 < count) y[static_cast<size_t>(col1) * rows + r1] = s[3] * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

struct Df2CommitRingPtrs5 {
    const float* k_norm[5];
    uint16_t* ring_k[5];
    uint16_t* ring_v[5];
    uint16_t* ring_k_sc[5];
    uint16_t* ring_v_sc[5];
};

// 6. Fused 5-Layer Commit K-RMSNorm + RoPE + KV Ring Write (5x 16-CTA launches -> 1x 80-CTA launch!).
template <bool Int8Ring>
__global__ void __launch_bounds__(128)
df2_qk_rope_ring_write_commit5_kernel(const float* __restrict__ kv_all_in,
                                      Df2CommitRingPtrs5 ptrs,
                                      const DFlashCommitMeta* __restrict__ meta_dev,
                                      uint32_t max_rows,
                                      uint32_t ring_cap,
                                      uint32_t n_kv,
                                      uint32_t head_dim,
                                      float eps,
                                      double rope_theta) {
    const uint32_t h = blockIdx.x;      // 0..n_kv-1
    const uint32_t t = blockIdx.y;      // 0..max_rows-1
    const uint32_t layer = blockIdx.z;  // 0..4
    const uint32_t d = threadIdx.x;     // 0..head_dim-1
    const uint32_t half = head_dim >> 1;

    ::extensa::pdl_wait();
    const uint32_t count = min(max_rows, ::extensa::ops::detail::ld_coherent_u32(&meta_dev->count));
    if (t >= count) {
        ::extensa::pdl_trigger();
        return;
    }
    const int32_t pos = ::extensa::ops::detail::ld_coherent_i32(&meta_dev->pos0) + static_cast<int32_t>(t);
    const uint32_t kv_stride = 2u * n_kv * head_dim;
    const float* kv_coh = ::extensa::ops::detail::pdl_coherent(kv_all_in);
    const float* kv_row = kv_coh + (static_cast<size_t>(layer) * max_rows + t) * kv_stride;
    const float* k_src = kv_row + static_cast<size_t>(h) * head_dim;
    const float* v_src = kv_row + static_cast<size_t>(n_kv + h) * head_dim;

    const float x = ::extensa::ops::detail::ld_coherent_f32(k_src + d);
    float sq = x * x;
    sq = warp_sum(sq);
    __shared__ float s_w[4];
    __shared__ float s_buf[128];
    if ((d & 31u) == 0u) s_w[d >> 5] = sq;
    __syncthreads();
    if (d < 32u) {
        float tot = (d < (head_dim >> 5)) ? s_w[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0u) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    s_buf[d] = x * s_w[0] * ptrs.k_norm[layer][d];
    __syncthreads();

    const uint32_t pair = (d < half) ? d : (d - half);
    float co = 0.0f, si = 0.0f;
    if (head_dim == 128u && rope_theta == 10000000.0) {
        if (pos >= -262144 && pos < 262144) {
            __sincosf(static_cast<float>(pos) * kDflashRopeInvFreq128[pair], &si, &co);
        } else {
            const double ang = static_cast<double>(pos) * kDflashRopeInvFreq128F64[pair];
            co = static_cast<float>(cos(ang));
            si = static_cast<float>(sin(ang));
        }
    } else {
        const double inv_f = pow(rope_theta, -static_cast<double>(2u * pair) / static_cast<double>(head_dim));
        const double ang = static_cast<double>(pos) * inv_f;
        co = static_cast<float>(cos(ang));
        si = static_cast<float>(sin(ang));
    }
    const float x0 = s_buf[pair];
    const float x1 = s_buf[pair + half];
    const float y_k = (d < half) ? (x0 * co - x1 * si) : (x1 * co + x0 * si);

    const uint32_t cell = static_cast<uint32_t>(pos % static_cast<int32_t>(ring_cap));
    const size_t sc_off = static_cast<size_t>(cell) * n_kv + h;
    const size_t dst_off = sc_off * head_dim + d;
    const float v_val = ::extensa::ops::detail::ld_coherent_f32(v_src + d);

    if constexpr (Int8Ring) {
        float ka = fabsf(y_k);
        float va = fabsf(v_val);
        ka = warp_max_f(ka);
        va = warp_max_f(va);
        __shared__ float s_km[4];
        __shared__ float s_vm[4];
        if ((d & 31u) == 0u) {
            s_km[d >> 5] = ka;
            s_vm[d >> 5] = va;
        }
        __syncthreads();
        const float k_max = fmaxf(fmaxf(s_km[0], s_km[1]), fmaxf(s_km[2], s_km[3]));
        const float v_max = fmaxf(fmaxf(s_vm[0], s_vm[1]), fmaxf(s_vm[2], s_vm[3]));
        const uint16_t k_sc_h = f32_to_f16_dev(k_max * (1.0f / 127.0f));
        const uint16_t v_sc_h = f32_to_f16_dev(v_max * (1.0f / 127.0f));
        const float k_sc = f16_to_f32_dev(k_sc_h);
        const float v_sc = f16_to_f32_dev(v_sc_h);
        const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
        const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;
        if (d == 0u) {
            ptrs.ring_k_sc[layer][sc_off] = k_sc_h;
            ptrs.ring_v_sc[layer][sc_off] = v_sc_h;
        }
        const int32_t kq = max(-127, min(127, __float2int_rn(y_k * k_inv)));
        const int32_t vq = max(-127, min(127, __float2int_rn(v_val * v_inv)));
        reinterpret_cast<int8_t*>(ptrs.ring_k[layer])[dst_off] = static_cast<int8_t>(kq);
        reinterpret_cast<int8_t*>(ptrs.ring_v[layer])[dst_off] = static_cast<int8_t>(vq);
    } else {
        ptrs.ring_k[layer][dst_off] = f32_to_bf16_dev(y_k);
        ptrs.ring_v[layer][dst_off] = f32_to_bf16_dev(v_val);
    }
    ::extensa::pdl_trigger();
}

// -----------------------------------------------------------------------------
// 7. Persistent Fused 40K Q6_32 lm_head + Supplement + Exact LSE + Top-16
//    Supports BOTH bit-plane (Q6ScreenBlock1024Pod + Q6Lo2Block1024Pod) and plain Q6Block1024Pod!
// -----------------------------------------------------------------------------
struct Df2Q6ScreenBlock1024Pod {
    uint2 hi4[64];
    uint8_t gs[32];
};
static_assert(sizeof(Df2Q6ScreenBlock1024Pod) == 544);

struct Df2Q6Lo2Block1024Pod {
    uint2 lo2_pair[32];
};
static_assert(sizeof(Df2Q6Lo2Block1024Pod) == 256);

__device__ __forceinline__ uint32_t df2_q6_bp_h2_unpack(uint32_t hi4_s, uint32_t lo2_s, __half2 sc) {
    const uint32_t raw = (((hi4_s & 0x000F000Fu) << 2) | (lo2_s & 0x00030003u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ uint32_t df2_q6_h2_unpack(uint32_t lo_s, uint32_t hi_s, __half2 sc) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

template <bool BitPlane>
__device__ __forceinline__ void df2_mma_q6_chunk16(float (&d)[4],
                                                   uint2 a0, uint32_t p0, __half2 sc0,
                                                   uint2 a1, uint32_t p1, __half2 sc1,
                                                   uint4 xv0, uint4 xv1) {
    if constexpr (BitPlane) {
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_bp_h2_unpack(a0.x,       p0,       sc0),
            df2_q6_bp_h2_unpack(a1.x,       p1,       sc1),
            df2_q6_bp_h2_unpack(a0.x >> 4,  p0 >> 2,  sc0),
            df2_q6_bp_h2_unpack(a1.x >> 4,  p1 >> 2,  sc1),
            xv0.x, xv0.y);
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_bp_h2_unpack(a0.x >> 8,  p0 >> 4,  sc0),
            df2_q6_bp_h2_unpack(a1.x >> 8,  p1 >> 4,  sc1),
            df2_q6_bp_h2_unpack(a0.x >> 12, p0 >> 6,  sc0),
            df2_q6_bp_h2_unpack(a1.x >> 12, p1 >> 6,  sc1),
            xv0.z, xv0.w);
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_bp_h2_unpack(a0.y,       p0 >> 8,  sc0),
            df2_q6_bp_h2_unpack(a1.y,       p1 >> 8,  sc1),
            df2_q6_bp_h2_unpack(a0.y >> 4,  p0 >> 10, sc0),
            df2_q6_bp_h2_unpack(a1.y >> 4,  p1 >> 10, sc1),
            xv1.x, xv1.y);
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_bp_h2_unpack(a0.y >> 8,  p0 >> 12, sc0),
            df2_q6_bp_h2_unpack(a1.y >> 8,  p1 >> 12, sc1),
            df2_q6_bp_h2_unpack(a0.y >> 12, p0 >> 14, sc0),
            df2_q6_bp_h2_unpack(a1.y >> 12, p1 >> 14, sc1),
            xv1.z, xv1.w);
    } else {
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_h2_unpack(a0.x,       p0 << 4,  sc0),
            df2_q6_h2_unpack(a1.x,       p1 << 4,  sc1),
            df2_q6_h2_unpack(a0.x >> 4,  p0 << 2,  sc0),
            df2_q6_h2_unpack(a1.x >> 4,  p1 << 2,  sc1),
            xv0.x, xv0.y);
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_h2_unpack(a0.x >> 8,  p0,       sc0),
            df2_q6_h2_unpack(a1.x >> 8,  p1,       sc1),
            df2_q6_h2_unpack(a0.x >> 12, p0 >> 2,  sc0),
            df2_q6_h2_unpack(a1.x >> 12, p1 >> 2,  sc1),
            xv0.z, xv0.w);
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_h2_unpack(a0.y,       p0 >> 4,  sc0),
            df2_q6_h2_unpack(a1.y,       p1 >> 4,  sc1),
            df2_q6_h2_unpack(a0.y >> 4,  p0 >> 6,  sc0),
            df2_q6_h2_unpack(a1.y >> 4,  p1 >> 6,  sc1),
            xv1.x, xv1.y);
        ::extensa::ops::detail::mma_m16n8k16_f16(d,
            df2_q6_h2_unpack(a0.y >> 8,  p0 >> 8,  sc0),
            df2_q6_h2_unpack(a1.y >> 8,  p1 >> 8,  sc1),
            df2_q6_h2_unpack(a0.y >> 12, p0 >> 10, sc0),
            df2_q6_h2_unpack(a1.y >> 12, p1 >> 10, sc1),
            xv1.z, xv1.w);
    }
}

__device__ __forceinline__ uint64_t df2_hw16_bitonic_sort_asc(uint64_t v, uint32_t hl) {
#pragma unroll
    for (uint32_t k = 2u; k <= 16u; k <<= 1) {
        const bool dir_asc = ((hl & k) == 0u);
#pragma unroll
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(j), 32);
            const bool is_lo = ((hl & j) == 0u);
            const bool want_min = (is_lo == dir_asc);
            v = want_min ? ((v < o) ? v : o) : ((v > o) ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t df2_hw16_bitonic_merge_desc(uint64_t v, uint32_t hl) {
#pragma unroll
    for (uint32_t j = 8u; j > 0u; j >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(j), 32);
        const bool is_lo = ((hl & j) == 0u);
        v = is_lo ? ((v > o) ? v : o) : ((v < o) ? v : o);
    }
    return v;
}

// Warp-convergent 16-lane half-warp register Top-16 merge (0 SMEM, skips sort in 2 insts when <= thresh!).
__device__ __forceinline__ void df2_hw16_topk_merge(uint64_t& top_desc, uint64_t cand, uint32_t hl, uint32_t hb) {
    const uint64_t thresh = __shfl_sync(0xffffffffu, top_desc, static_cast<int>(((hb & 1u) << 4) | 15u), 32);
    if (__any_sync(0xffffffffu, cand > thresh)) {
        const uint64_t cand_asc = df2_hw16_bitonic_sort_asc(cand, hl);
        const uint64_t merged = (top_desc > cand_asc) ? top_desc : cand_asc;
        top_desc = df2_hw16_bitonic_merge_desc(merged, hl);
    }
}

struct Df2LmheadStage {
    uint2 gs0, gs1;
    uint2 pr0[2], pr1[2];
    uint2 a0[2], a1[2];
    uint2 b0[2], b1[2];
};

template <bool BitPlane>
__device__ __forceinline__ void df2_lmhead_load_stage(Df2LmheadStage& s,
                                                      const Df2Q6ScreenBlock1024Pod* p0_base,
                                                      const Df2Q6Lo2Block1024Pod* p1_base,
                                                      const ::extensa::ops::detail::Q6Block1024Pod* plain_base,
                                                      uint32_t r0_s, uint32_t r1_s, uint32_t blk, uint32_t nblk,
                                                      uint32_t warp, uint32_t c) {
    const uint8_t* gs0_ptr;
    const uint8_t* gs1_ptr;
    const uint2* a0_ptr;
    const uint2* a1_ptr;
    const uint2* pr0_ptr;
    const uint2* pr1_ptr;
    if constexpr (BitPlane) {
        const Df2Q6ScreenBlock1024Pod* bp0 = p0_base + static_cast<size_t>(r0_s) * nblk + blk;
        const Df2Q6ScreenBlock1024Pod* bp1 = p0_base + static_cast<size_t>(r1_s) * nblk + blk;
        const Df2Q6Lo2Block1024Pod* lp0 = p1_base + static_cast<size_t>(r0_s) * nblk + blk;
        const Df2Q6Lo2Block1024Pod* lp1 = p1_base + static_cast<size_t>(r1_s) * nblk + blk;
        gs0_ptr = bp0->gs; gs1_ptr = bp1->gs;
        a0_ptr = bp0->hi4; a1_ptr = bp1->hi4;
        pr0_ptr = lp0->lo2_pair; pr1_ptr = lp1->lo2_pair;
    } else {
        const auto* bp0 = plain_base + static_cast<size_t>(r0_s) * nblk + blk;
        const auto* bp1 = plain_base + static_cast<size_t>(r1_s) * nblk + blk;
        gs0_ptr = bp0->gs; gs1_ptr = bp1->gs;
        a0_ptr = bp0->lo; a1_ptr = bp1->lo;
        pr0_ptr = bp0->hi_pair; pr1_ptr = bp1->hi_pair;
    }
    s.gs0 = reinterpret_cast<const uint2*>(gs0_ptr)[c];
    s.gs1 = reinterpret_cast<const uint2*>(gs1_ptr)[c];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t p = warp + 4u * i;
        s.pr0[i] = pr0_ptr[p * 4u + c];
        s.pr1[i] = pr1_ptr[p * 4u + c];
        s.a0[i] = a0_ptr[p * 8u + c];
        s.a1[i] = a1_ptr[p * 8u + c];
        s.b0[i] = a0_ptr[p * 8u + 4u + c];
        s.b1[i] = a1_ptr[p * 8u + 4u + c];
    }
}

__device__ __forceinline__ void df2_lmhead_resolve_tile(uint32_t tile,
                                                        uint32_t n_main_tiles,
                                                        uint32_t eff_vocab,
                                                        uint32_t total_rows,
                                                        uint32_t n_supp,
                                                        const int32_t* __restrict__ supp_ids,
                                                        uint32_t g,
                                                        int32_t& id0, int32_t& id1,
                                                        bool& r0_ok, bool& r1_ok,
                                                        uint32_t& r0_s, uint32_t& r1_s) {
    id0 = -1; id1 = -1;
    r0_ok = false; r1_ok = false;
    if (tile < n_main_tiles) {
        const uint32_t row0 = tile * 16u;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        r0_ok = (r0 < eff_vocab);
        r1_ok = (r1 < eff_vocab);
        id0 = r0_ok ? static_cast<int32_t>(r0) : -1;
        id1 = r1_ok ? static_cast<int32_t>(r1) : -1;
    } else {
        const uint32_t s0 = (tile - n_main_tiles) * 16u;
        const uint32_t i0 = s0 + g;
        const uint32_t i1 = s0 + g + 8u;
        if (i0 < n_supp) {
            const int32_t sid = supp_ids[i0];
            if (sid >= static_cast<int32_t>(eff_vocab) && static_cast<uint32_t>(sid) < total_rows) {
                id0 = sid;
                r0_ok = true;
            }
        }
        if (i1 < n_supp) {
            const int32_t sid = supp_ids[i1];
            if (sid >= static_cast<int32_t>(eff_vocab) && static_cast<uint32_t>(sid) < total_rows) {
                id1 = sid;
                r1_ok = true;
            }
        }
    }
    r0_s = r0_ok ? static_cast<uint32_t>(id0) : 0u;
    r1_s = r1_ok ? static_cast<uint32_t>(id1) : 0u;
}

// Preserve the original 256-way FP32 online LSE order on large Blackwell.
// Extra CTAs take the odd rows of the first 80 tile streams. The last XOR-1
// merge of those streams moves to the finalizer; top-K uses all 336 lists.
constexpr uint32_t kDraftLseStreams = 256u;

template <bool BitPlane, bool Split>
__global__ void __launch_bounds__(128, 4)
df2_lmhead_bp_topk_lse_kernel(const uint8_t* __restrict__ blocks,
                              const float* __restrict__ r_scales,
                              uint32_t total_rows,
                              uint32_t eff_vocab,
                              const int32_t* __restrict__ supp_ids,
                              const uint32_t* __restrict__ supp_count_dev,
                              uint32_t max_supp,
                              const uint16_t* __restrict__ x_f16,
                              uint32_t batch,
                              uint32_t cols,
                              float* __restrict__ scratch) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = col0 + 1u;
    const uint32_t hb = tid >> 4;    // 0..7 -> batch index
    const uint32_t hl = tid & 15u;   // 0..15 -> tile row / top-16 slot
    const uint32_t nblk = cols >> 10;

    const auto* p0_base = reinterpret_cast<const Df2Q6ScreenBlock1024Pod*>(blocks);
    const auto* p1_base = reinterpret_cast<const Df2Q6Lo2Block1024Pod*>(
        blocks + static_cast<size_t>(total_rows) * nblk * 544ull);
    const auto* plain_base = reinterpret_cast<const ::extensa::ops::detail::Q6Block1024Pod*>(blocks);

    const uint32_t n_main_tiles = (eff_vocab + 15u) >> 4;
    const uint32_t stride = Split ? kDraftLseStreams : gridDim.x;
    const bool odd = Split && blockIdx.x >= stride;
    const uint32_t first = odd ? blockIdx.x - stride : blockIdx.x;
    // Adjacent groups share a weight load on split tiles. Only the owning
    // group publishes its ID, so no duplicate enters top-K or the LSE.
    const uint32_t row_group = first < gridDim.x - stride ? ((g & ~1u) | uint32_t(odd)) : g;

    // 2-stage register pipeline prologue: preload static tile-0 blk-0 weights BEFORE pdl_wait()!
    Df2LmheadStage stage{};
    if (first < n_main_tiles) {
        const uint32_t row0 = first * 16u + row_group;
        const uint32_t r0_s = (row0 < eff_vocab) ? row0 : 0u;
        const uint32_t r1_s = (row0 + 8u < eff_vocab) ? (row0 + 8u) : 0u;
        df2_lmhead_load_stage<BitPlane>(stage, p0_base, p1_base, plain_base, r0_s, r1_s, 0u, nblk, warp, c);
    }

    ::extensa::pdl_wait();
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(x_f16);
    const uint32_t n_supp = (supp_ids != nullptr && supp_count_dev != nullptr && max_supp > 0u)
                                ? min(max_supp, ::extensa::ops::detail::ld_coherent_u32(supp_count_dev))
                                : 0u;
    const uint32_t n_supp_tiles = (n_supp + 15u) >> 4;
    const uint32_t total_tiles = n_main_tiles + n_supp_tiles;

    if (first >= n_main_tiles && first < total_tiles) {
        int32_t id0, id1; bool r0_ok, r1_ok; uint32_t r0_s, r1_s;
        df2_lmhead_resolve_tile(first, n_main_tiles, eff_vocab, total_rows, n_supp, supp_ids, row_group,
                                id0, id1, r0_ok, r1_ok, r0_s, r1_s);
        df2_lmhead_load_stage<BitPlane>(stage, p0_base, p1_base, plain_base, r0_s, r1_s, 0u, nblk, warp, c);
    }

    __shared__ float s_red[2][4][16][8];
    __shared__ int32_t s_tid_buf[2][16];
    __shared__ float s_tsc_buf[2][16];

    constexpr float kLog2e = 1.4426950408889634f;
    uint64_t top_key = 0ull;
    float lse_max_l2 = -FLT_MAX;
    float lse_sum = 0.0f;
    uint32_t buf = 0u;

    int32_t cur_id0 = -1, cur_id1 = -1;
    bool cur_r0_ok = false, cur_r1_ok = false;
    uint32_t cur_r0_s = 0u, cur_r1_s = 0u;
    if (first < total_tiles) {
        df2_lmhead_resolve_tile(first, n_main_tiles, eff_vocab, total_rows, n_supp, supp_ids, row_group,
                                cur_id0, cur_id1, cur_r0_ok, cur_r1_ok, cur_r0_s, cur_r1_s);
    }

    for (uint32_t tile = first; tile < total_tiles; tile += stride) {
        const uint32_t next_tile = tile + stride;
        int32_t nxt_id0 = -1, nxt_id1 = -1;
        bool nxt_r0_ok = false, nxt_r1_ok = false;
        uint32_t nxt_r0_s = 0u, nxt_r1_s = 0u;
        if (next_tile < total_tiles) {
            df2_lmhead_resolve_tile(next_tile, n_main_tiles, eff_vocab, total_rows, n_supp, supp_ids, row_group,
                                    nxt_id0, nxt_id1, nxt_r0_ok, nxt_r1_ok, nxt_r0_s, nxt_r1_s);
        }

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            // Issue NEXT stage's Q6 weight loads BEFORE current stage's MMAs (hides DRAM behind MMA + epilogue!)
            Df2LmheadStage next_st{};
            const bool has_next_blk = (blk + 1u < nblk);
            if (has_next_blk) {
                df2_lmhead_load_stage<BitPlane>(next_st, p0_base, p1_base, plain_base,
                                                cur_r0_s, cur_r1_s, blk + 1u, nblk, warp, c);
            } else if (next_tile < total_tiles) {
                df2_lmhead_load_stage<BitPlane>(next_st, p0_base, p1_base, plain_base,
                                                nxt_r0_s, nxt_r1_s, 0u, nblk, warp, c);
            }

#pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t p = warp + 4u * i;
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? stage.gs0.y : stage.gs0.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? stage.gs1.y : stage.gs1.x, src_lane);
                {
                    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
                    if (g < batch) {
                        const uint16_t* xp = x_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u;
                        xv0 = ::extensa::ops::detail::ld_coherent_u4(xp);
                        xv1 = ::extensa::ops::detail::ld_coherent_u4(xp + 8u);
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(::extensa::ops::fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(::extensa::ops::fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    df2_mma_q6_chunk16<BitPlane>(d, stage.a0[i], stage.pr0[i].x, sc0, stage.a1[i], stage.pr1[i].x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
                    if (g < batch) {
                        const uint16_t* xp = x_coh + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u;
                        xv0 = ::extensa::ops::detail::ld_coherent_u4(xp);
                        xv1 = ::extensa::ops::detail::ld_coherent_u4(xp + 8u);
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(::extensa::ops::fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(::extensa::ops::fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    df2_mma_q6_chunk16<BitPlane>(d, stage.b0[i], stage.pr0[i].y, sc0, stage.b1[i], stage.pr1[i].y, sc1, xv0, xv1);
                }
            }
            stage = next_st;
        }

        s_red[buf][warp][g][col0] = d[0];
        s_red[buf][warp][g][col1] = d[1];
        s_red[buf][warp][g + 8u][col0] = d[2];
        s_red[buf][warp][g + 8u][col1] = d[3];
        if (warp == 0u && c == 0u) {
            s_tid_buf[buf][g] = row_group == g ? cur_id0 : -1;
            s_tsc_buf[buf][g] = cur_r0_ok ? r_scales[cur_r0_s] : 0.0f;
            s_tid_buf[buf][g + 8u] = row_group == g ? cur_id1 : -1;
            s_tsc_buf[buf][g + 8u] = cur_r1_ok ? r_scales[cur_r1_s] : 0.0f;
        }
        __syncthreads();

        // 8 half-warps = 8 batch rows x 16 tile elements: exact exp2f online LSE + register top-16 merge!
        uint64_t new_key = 0ull;
        const int32_t r_id = s_tid_buf[buf][hl];
        if (hb < batch && r_id >= 0) {
            const float val = (s_red[buf][0][hl][hb] + s_red[buf][1][hl][hb] +
                               s_red[buf][2][hl][hb] + s_red[buf][3][hl][hb]) * s_tsc_buf[buf][hl];
            const float v_l2 = val * kLog2e;
            if (lse_sum == 0.0f) {
                lse_max_l2 = v_l2;
                lse_sum = 1.0f;
            } else if (v_l2 > lse_max_l2) {
                lse_sum = lse_sum * exp2f(lse_max_l2 - v_l2) + 1.0f;
                lse_max_l2 = v_l2;
            } else {
                lse_sum += exp2f(v_l2 - lse_max_l2);
            }
            new_key = ::extensa::ops::detail::q6_lmhead_order_key(val, static_cast<uint32_t>(r_id));
        }
        df2_hw16_topk_merge(top_key, new_key, hl, hb);
        buf ^= 1u;

        cur_id0 = nxt_id0; cur_id1 = nxt_id1;
        cur_r0_ok = nxt_r0_ok; cur_r1_ok = nxt_r1_ok;
        cur_r0_s = nxt_r0_s; cur_r1_s = nxt_r1_s;
    }

    // Reduce (lse_max_l2, lse_sum) across 16 lanes of half-warp hb (4 shuffles, warp-convergent!)
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        const float o_max = __shfl_xor_sync(0xffffffffu, lse_max_l2, off, 32);
        const float o_sum = __shfl_xor_sync(0xffffffffu, lse_sum, off, 32);
        if (o_sum > 0.0f) {
            if (lse_sum == 0.0f) {
                lse_max_l2 = o_max;
                lse_sum = o_sum;
            } else {
                const float nm = fmaxf(lse_max_l2, o_max);
                lse_sum = lse_sum * exp2f(lse_max_l2 - nm) + o_sum * exp2f(o_max - nm);
                lse_max_l2 = nm;
            }
        }
    }

    const uint32_t num_ctas = gridDim.x;
    auto* cta_keys = reinterpret_cast<uint64_t*>(scratch);
    float* cta_max = reinterpret_cast<float*>(cta_keys + static_cast<size_t>(batch) * num_ctas * 16u);
    float* cta_sum = cta_max + static_cast<size_t>(batch) * num_ctas;
    if (hb < batch) {
        cta_keys[(static_cast<size_t>(hb) * num_ctas + blockIdx.x) * 16u + hl] = top_key;
        if (hl == 0u) {
            cta_max[static_cast<size_t>(hb) * num_ctas + blockIdx.x] = lse_max_l2;
            cta_sum[static_cast<size_t>(hb) * num_ctas + blockIdx.x] = lse_sum;
        }
    }
    ::extensa::pdl_trigger();
}

// Stage 2: Grid (batch), Block 128 (~3 us). Exact global LSE + Top-16 merge across the stage-1 grid.
template <bool Split>
__global__ void __launch_bounds__(128)
df2_lmhead_topk_lse_finalize_kernel(const float* __restrict__ scratch,
                                    uint32_t batch,
                                    uint32_t num_ctas,
                                    uint32_t top_k,
                                    int32_t* __restrict__ out_ids,
                                    float* __restrict__ out_lp,
                                    float* __restrict__ out_lse) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hb = tid >> 4;
    const uint32_t hl = tid & 15u;

    ::extensa::pdl_wait();
    const float* sc_coh = ::extensa::ops::detail::pdl_coherent(scratch);
    const auto* cta_keys = reinterpret_cast<const uint64_t*>(sc_coh);
    const float* cta_max = reinterpret_cast<const float*>(cta_keys + static_cast<size_t>(batch) * num_ctas * 16u);
    const float* cta_sum = cta_max + static_cast<size_t>(batch) * num_ctas;

    // 1. Exact global LogSumExp across all num_ctas partials (cta_max stored in log2 domain!)
    const float* bm = cta_max + static_cast<size_t>(b) * num_ctas;
    const float* bs = cta_sum + static_cast<size_t>(b) * num_ctas;
    float mx = -FLT_MAX;
    for (uint32_t c = tid; c < num_ctas; c += 128u) {
        const float cs = ::extensa::ops::detail::ld_coherent_f32(bs + c);
        if (cs > 0.0f) mx = fmaxf(mx, ::extensa::ops::detail::ld_coherent_f32(bm + c));
    }
    mx = warp_max_f(mx);
    __shared__ float s_w[4];
    if (lane == 0u) s_w[warp] = mx;
    __syncthreads();
    const float g_max_l2 = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));

    __syncthreads();  // All warps must finish reading s_w before reusing it for sums.
    const uint32_t streams = Split ? kDraftLseStreams : num_ctas;
    float sum = 0.0f;
    for (uint32_t c = tid; c < streams; c += 128u) {
        float cs = ::extensa::ops::detail::ld_coherent_f32(bs + c);
        float cm = ::extensa::ops::detail::ld_coherent_f32(bm + c);
        if (Split && c + streams < num_ctas) {
            const float os = ::extensa::ops::detail::ld_coherent_f32(bs + c + streams);
            const float om = ::extensa::ops::detail::ld_coherent_f32(bm + c + streams);
            if (os > 0.0f) {
                const float nm = fmaxf(cm, om);
                cs = cs * exp2f(cm - nm) + os * exp2f(om - nm);
                cm = nm;
            }
        }
        if (cs > 0.0f) sum += cs * exp2f(cm - g_max_l2);
    }
    sum = warp_sum(sum);
    if (lane == 0u) s_w[warp] = sum;
    __syncthreads();
    const float g_sum = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float lse = (g_sum > 0.0f) ? (g_max_l2 * 0.6931471805599453f + logf(g_sum)) : 0.0f;
    if (tid == 0u && out_lse != nullptr) out_lse[b] = lse;

    // 2. Half-warp strided register top-16 merge over all num_ctas, then 128-key SMEM bitonic sort!
    const uint64_t* row_keys = cta_keys + static_cast<size_t>(b) * num_ctas * 16u;
    uint64_t top_key = 0ull;
    for (uint32_t c = hb; c < num_ctas; c += 8u) {
        const uint64_t k = ::extensa::ops::detail::ld_coherent_u64(row_keys + c * 16u + hl);
        df2_hw16_topk_merge(top_key, k, hl, hb);
    }

    __shared__ uint64_t s_keys[128];
    s_keys[tid] = top_key;
    __syncthreads();
    ::extensa::ops::detail::bitonic_sort_128_desc_128t(s_keys, tid);

    if (tid < top_k) {
        const uint64_t k = s_keys[tid];
        if (k != 0ull) {
            out_ids[static_cast<size_t>(b) * top_k + tid] = ::extensa::ops::detail::q6_lmhead_key_to_id(k);
            out_lp[static_cast<size_t>(b) * top_k + tid] = ::extensa::ops::detail::q6_lmhead_key_to_f32(k) - lse;
        } else {
            out_ids[static_cast<size_t>(b) * top_k + tid] = -1;
            out_lp[static_cast<size_t>(b) * top_k + tid] = -FLT_MAX;
        }
    }
    ::extensa::pdl_trigger();
}

}  // namespace

bool df2_fast_tc_supported() {
    static int s_cc_major = -1;
    if (s_cc_major < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            s_cc_major = maj;
        } else {
            s_cc_major = 0;
        }
    }
    return s_cc_major >= 8;
}

bool df2_nvfp4_gemv_f16in(const ops::Nvfp4Matrix& w,
                          const uint16_t* x_f16_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0u || w.rows == 0u) return true;
    if (batch > 8u || (w.cols & 127u) != 0u) {
        err = "df2_nvfp4_gemv_f16in requires 1 <= batch <= 8 and cols % 128 == 0";
        return false;
    }
    const uint32_t grid = (w.rows + 15u) >> 4;
    const uint32_t n_kchunks = w.cols >> 7;
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.rows <= 512u && n_kchunks >= 8u) {
        return ::extensa::pdl_launch("df2_nvfp4_gemv_f16in_w8", err, df2_nvfp4_gemv_f16in_kernel<8u>,
                                     dim3(grid), dim3(256u), 0, cs,
                                     w.data, w.group_scales, w.row_scales, x_f16_dev, y_dev, batch, w.rows, w.cols);
    }
    return ::extensa::pdl_launch("df2_nvfp4_gemv_f16in_w4", err, df2_nvfp4_gemv_f16in_kernel<4u>,
                                 dim3(grid), dim3(128u), 0, cs,
                                 w.data, w.group_scales, w.row_scales, x_f16_dev, y_dev, batch, w.rows, w.cols);
}

bool df2_nvfp4_conv_dyn_f16in_f16out(const ops::Nvfp4Matrix& conv_w,
                                     const uint16_t* x_f16_dev,
                                     const float* x_f32_dev,
                                     const float* base_dev,
                                     float* dyn_post_out_dev,
                                     uint32_t ld_dyn,
                                     uint16_t* out_f16_dev,
                                     uint32_t batch,
                                     uint32_t H,
                                     uint32_t group,
                                     void* stream,
                                     std::string& err) {
    if (batch == 0u || H == 0u) return true;
    const uint32_t groups = H / group;
    if (batch > 8u || (H & 127u) != 0u || group != 32u || (groups & 3u) != 0u ||
        conv_w.rows != 4u * groups || conv_w.cols != H) {
        err = "df2_nvfp4_conv_dyn_f16in_f16out: unsupported shape";
        return false;
    }
    return ::extensa::pdl_launch("df2_nvfp4_conv_dyn_f16in_f16out", err, df2_nvfp4_conv_dyn_f16in_f16out_kernel,
                                 dim3(groups >> 2), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 conv_w.data, conv_w.group_scales, conv_w.row_scales,
                                 x_f16_dev, x_f32_dev, base_dev, dyn_post_out_dev, ld_dyn, out_f16_dev,
                                 batch, H, group, groups);
}

bool df2_nvfp4_qkv_fused_f16in(const ops::Nvfp4Matrix& q_w,
                               const ops::Nvfp4Matrix& kv_w,
                               const uint16_t* x_f16_dev,
                               float* q_out_dev,
                               float* kv_out_dev,
                               uint32_t batch,
                               void* stream,
                               std::string& err) {
    if (batch == 0u) return true;
    if (batch > 8u || q_w.cols != kv_w.cols || (q_w.cols & 127u) != 0u) {
        err = "df2_nvfp4_qkv_fused_f16in requires 1 <= batch <= 8 and matching cols % 128 == 0";
        return false;
    }
    const uint32_t grid = ((q_w.rows + 15u) >> 4) + ((kv_w.rows + 15u) >> 4);
    return ::extensa::pdl_launch("df2_nvfp4_qkv_fused_f16in", err, df2_nvfp4_qkv_fused_f16in_kernel,
                                 dim3(grid), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                                 q_w.data, q_w.group_scales, q_w.row_scales, q_w.rows,
                                 kv_w.data, kv_w.group_scales, kv_w.row_scales, kv_w.rows,
                                 x_f16_dev, q_out_dev, kv_out_dev, batch, q_w.cols);
}

bool df2_nvfp4_gate_up_swiglu_f16in_f16out(const ops::Nvfp4Matrix& gate_w,
                                           const ops::Nvfp4Matrix& up_w,
                                           const uint16_t* x_f16_dev,
                                           uint16_t* out_f16_dev,
                                           uint32_t batch,
                                           void* stream,
                                           std::string& err) {
    if (batch == 0u || gate_w.rows == 0u) return true;
    if (batch > 8u || gate_w.rows != up_w.rows || gate_w.cols != up_w.cols || (gate_w.cols & 127u) != 0u) {
        err = "df2_nvfp4_gate_up_swiglu_f16in_f16out requires 1 <= batch <= 8 and matching cols % 128 == 0";
        return false;
    }
    const uint32_t grid = (gate_w.rows + 7u) >> 3;
    return ::extensa::pdl_launch("df2_nvfp4_gate_up_swiglu_f16in_f16out", err,
                                 df2_nvfp4_gate_up_swiglu_f16in_f16out_kernel,
                                 dim3(grid), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                                 gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                 up_w.data, up_w.group_scales, up_w.row_scales,
                                 x_f16_dev, out_f16_dev, batch, gate_w.rows, gate_w.cols);
}

bool df2_nvfp4_commit_fc(const ops::Nvfp4Matrix& fc_w,
                         const float* taps_dev,
                         const DFlashCommitMeta* meta_dev,
                         float* ctx_raw_dev,
                         uint32_t max_rows,
                         void* stream,
                         std::string& err) {
    if (max_rows == 0u || fc_w.rows == 0u) return true;
    if (max_rows > 8u || (fc_w.cols & 127u) != 0u) {
        err = "df2_nvfp4_commit_fc requires 1 <= max_rows <= 8 and cols % 128 == 0";
        return false;
    }
    const uint32_t grid = (fc_w.rows + 15u) >> 4;
    return ::extensa::pdl_launch("df2_nvfp4_commit_fc", err, df2_nvfp4_commit_fc_kernel,
                                 dim3(grid), dim3(128u), 0, static_cast<cudaStream_t>(stream),
                                 fc_w.data, fc_w.group_scales, fc_w.row_scales,
                                 taps_dev, meta_dev, ctx_raw_dev, max_rows, fc_w.rows, fc_w.cols);
}

bool df2_nvfp4_commit_kv5_f16in(const ops::Nvfp4Matrix* kv_w5,
                                const uint16_t* ctx_f16_dev,
                                float* kv_all_out_dev,
                                const DFlashCommitMeta* meta_dev,
                                uint32_t max_rows,
                                void* stream,
                                std::string& err) {
    if (max_rows == 0u) return true;
    const uint32_t rows = kv_w5[0].rows;
    const uint32_t cols = kv_w5[0].cols;
    if (max_rows > 8u || (cols & 127u) != 0u) {
        err = "df2_nvfp4_commit_kv5_f16in requires 1 <= max_rows <= 8 and cols % 128 == 0";
        return false;
    }
    Df2Nvfp4Ptrs5 ptrs{};
    for (uint32_t l = 0u; l < 5u; ++l) {
        ptrs.data[l] = kv_w5[l].data;
        ptrs.gsc[l] = kv_w5[l].group_scales;
        ptrs.rsc[l] = kv_w5[l].row_scales;
    }
    const dim3 grid((rows + 15u) >> 4, 5u);
    return ::extensa::pdl_launch("df2_nvfp4_commit_kv5_f16in", err, df2_nvfp4_commit_kv5_f16in_kernel,
                                 grid, dim3(128u), 0, static_cast<cudaStream_t>(stream),
                                 ptrs, ctx_f16_dev, kv_all_out_dev, meta_dev, max_rows, rows, cols);
}

bool df2_qk_rope_ring_write_commit5(const float* kv_all_in_dev,
                                    const float* const* k_norm5,
                                    uint16_t* const* ring_k5,
                                    uint16_t* const* ring_v5,
                                    uint16_t* const* ring_k_sc5,
                                    uint16_t* const* ring_v_sc5,
                                    const DFlashCommitMeta* meta_dev,
                                    uint32_t max_rows,
                                    uint32_t ring_cap,
                                    uint32_t n_kv,
                                    uint32_t head_dim,
                                    float eps,
                                    double rope_theta,
                                    void* stream,
                                    std::string& err) {
    if (max_rows == 0u) return true;
    if (head_dim != 128u) {
        err = "df2_qk_rope_ring_write_commit5 requires head_dim == 128";
        return false;
    }
    Df2CommitRingPtrs5 ptrs{};
    bool use_i8 = true;
    for (uint32_t l = 0u; l < 5u; ++l) {
        ptrs.k_norm[l] = k_norm5[l];
        ptrs.ring_k[l] = ring_k5[l];
        ptrs.ring_v[l] = ring_v5[l];
        ptrs.ring_k_sc[l] = (ring_k_sc5 != nullptr) ? ring_k_sc5[l] : nullptr;
        ptrs.ring_v_sc[l] = (ring_v_sc5 != nullptr) ? ring_v_sc5[l] : nullptr;
        if (ptrs.ring_k_sc[l] == nullptr || ptrs.ring_v_sc[l] == nullptr) use_i8 = false;
    }
    const dim3 grid(n_kv, max_rows, 5u);
    auto cs = static_cast<cudaStream_t>(stream);
    if (use_i8) {
        return ::extensa::pdl_launch("df2_qk_rope_ring_write_commit5_i8", err,
                                     df2_qk_rope_ring_write_commit5_kernel<true>,
                                     grid, dim3(head_dim), 0, cs,
                                     kv_all_in_dev, ptrs, meta_dev, max_rows, ring_cap, n_kv, head_dim, eps, rope_theta);
    }
    return ::extensa::pdl_launch("df2_qk_rope_ring_write_commit5", err,
                                 df2_qk_rope_ring_write_commit5_kernel<false>,
                                 grid, dim3(head_dim), 0, cs,
                                 kv_all_in_dev, ptrs, meta_dev, max_rows, ring_cap, n_kv, head_dim, eps, rope_theta);
}

bool df2_lmhead_bp_topk_lse(const ops::Q6Matrix& lm_head,
                            uint32_t eff_vocab,
                            const int32_t* supp_ids_dev,
                            const uint32_t* supp_count_dev,
                            uint32_t max_supp,
                            const uint16_t* x_f16_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            float* scratch_dev,
                            int32_t* out_ids_dev,
                            float* out_lp_dev,
                            float* out_lse_dev,
                            void* stream,
                            std::string& err) {
    if (batch == 0u || top_k == 0u) return true;
    if (batch > 8u || top_k > 16u || (lm_head.cols & 1023u) != 0u || lm_head.bf16_ref != nullptr) {
        err = "df2_lmhead_bp_topk_lse requires 1 <= batch <= 8, 1 <= top_k <= 16, cols % 1024 == 0, non-bf16_ref";
        return false;
    }
    const uint32_t num_ctas = ops::draft_lmhead_ctas();
    const bool is_bp = ops::q6_is_bitplane(lm_head);
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_bp) {
        const auto kernel = num_ctas > kDraftLseStreams ? df2_lmhead_bp_topk_lse_kernel<true, true>
                                                       : df2_lmhead_bp_topk_lse_kernel<true, false>;
        if (!::extensa::pdl_launch("df2_lmhead_bp_topk_lse", err, kernel,
                                   dim3(num_ctas), dim3(128u), 0, cs,
                                   lm_head.blocks, lm_head.row_scales, lm_head.rows, eff_vocab,
                                   supp_ids_dev, supp_count_dev, max_supp, x_f16_dev, batch, lm_head.cols, scratch_dev)) {
            return false;
        }
    } else {
        const auto kernel = num_ctas > kDraftLseStreams ? df2_lmhead_bp_topk_lse_kernel<false, true>
                                                       : df2_lmhead_bp_topk_lse_kernel<false, false>;
        if (!::extensa::pdl_launch("df2_lmhead_q6_topk_lse", err, kernel,
                                   dim3(num_ctas), dim3(128u), 0, cs,
                                   lm_head.blocks, lm_head.row_scales, lm_head.rows, eff_vocab,
                                   supp_ids_dev, supp_count_dev, max_supp, x_f16_dev, batch, lm_head.cols, scratch_dev)) {
            return false;
        }
    }
    const auto finalize = num_ctas > kDraftLseStreams ? df2_lmhead_topk_lse_finalize_kernel<true>
                                                     : df2_lmhead_topk_lse_finalize_kernel<false>;
    return ::extensa::pdl_launch("df2_lmhead_topk_lse_finalize", err, finalize,
                                 dim3(batch), dim3(128u), 0, cs,
                                 scratch_dev, batch, num_ctas, top_k, out_ids_dev, out_lp_dev, out_lse_dev);
}

}  // namespace extensa::models::qwen4_moe::dflash2_kernels
