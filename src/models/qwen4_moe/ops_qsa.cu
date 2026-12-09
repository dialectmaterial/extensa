#include "ops_common.cuh"

namespace extensa::models::qwen4_moe::kernels {
using namespace detail;

namespace {

// Quantize 256 floats in shared memory into int8_t[256] + 4 FP16 scales (1 scale per 64 dims).
__device__ __forceinline__ void quantize_256_i8_group64(const float val,
                                                        uint32_t tid,
                                                        int8_t* dst_i8,
                                                        uint16_t* dst_sc) {
    const uint32_t grp = tid >> 6;  // 0..3 (each group = 64 threads = 2 warps)
    const uint32_t lane = tid & 31u;
    const uint32_t subwarp = (tid >> 5) & 1u;
    float amax = warp_max(fabsf(val));
    __shared__ float g_max[8];
    if (lane == 0) g_max[grp * 2u + subwarp] = amax;
    __syncthreads();
    const float grp_amax = fmaxf(g_max[grp * 2u], g_max[grp * 2u + 1u]);
    const bool grp_nz = (grp_amax > 1e-30f);
    const float sc = grp_nz ? (grp_amax / 127.0f) : 1.0f;
    const float inv = grp_nz ? (127.0f / grp_amax) : 0.0f;
    const int q = __float2int_rn(val * inv);
    dst_i8[tid] = static_cast<int8_t>(max(-127, min(127, q)));
    if ((tid & 63u) == 0) {
        dst_sc[grp] = f32_to_f16(sc);
    }
}

// Sign-Magnitude Group-32 INT4 quantization: 256 threads = 8 warps = 8 groups of 32 dims!
// Bit 3 = sign, bits 0..2 = |q| in 0..7; packed 2 nibbles/byte -> 128 B + 8 FP16 scales.
// Zero __syncthreads() required (each group-32 is exactly one warp).
__device__ __forceinline__ void quantize_256_i4_group32(const float val,
                                                        uint32_t tid,
                                                        uint8_t* dst_q4,
                                                        uint16_t* dst_sc) {
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float amax = warp_max(fabsf(val));
    const __half h_sc = __float2half(fmaxf(amax * (1.0f / 7.0f), 1e-6f));
    const float sc = fmaxf(__half2float(h_sc), 1e-6f);
    if (lane == 0u) {
        dst_sc[wid] = *reinterpret_cast<const uint16_t*>(&h_sc);
    }
    const int q_s = max(-7, min(7, __float2int_rn(val / sc)));
    const uint32_t nib = static_cast<uint32_t>((q_s < 0) ? (8 | (-q_s)) : q_s);
    const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
    if ((tid & 1u) == 0u) {
        dst_q4[tid >> 1] = static_cast<uint8_t>((nib_hi << 4) | (nib & 0xFu));
    }
}

__device__ __forceinline__ const uint8_t* kv_layer_page_ro(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ uint8_t* kv_layer_page_rw(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ const float* kv_layer_idx_pool_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<const float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<const float*>(kv_layer_page_ro(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ float* kv_layer_idx_pool_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<float*>(kv_layer_page_rw(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ const uint8_t* kv_layer_idx_fp8_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_ro(kv, page_id) + kv.idx_pool_off();
}
__device__ __forceinline__ uint8_t* kv_layer_idx_fp8_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_rw(kv, page_id) + kv.idx_pool_off();
}

// Grid: (h_q + h_kv + h_kv), Block: 256.
// Blocks 0..h_q-1: Q extract + RMSNorm + partial RoPE -> q_out[h, d].
// Blocks h_q..h_q+h_kv-1: K RMSNorm + partial RoPE -> INT8 k_cache[pos, kh].
// Blocks h_q+h_kv..h_q+2*h_kv-1: V -> INT8 v_cache[pos, kh].
__global__ void qsa_prep_qkv_rope_i8_kernel(const float* __restrict__ q_full,
                                            const float* __restrict__ k_in,
                                            const float* __restrict__ v_in,
                                            const float* __restrict__ q_norm,
                                            const float* __restrict__ k_norm,
                                            float* __restrict__ q_out,
                                            int8_t* __restrict__ k_cache,
                                            uint16_t* __restrict__ k_scales,
                                            int8_t* __restrict__ v_cache,
                                            uint16_t* __restrict__ v_scales,
                                            int32_t pos,
                                            uint32_t h_q,
                                            uint32_t h_kv,
                                            uint32_t head_dim,
                                            uint32_t n_rot,
                                            float eps,
                                            float theta_scale,
                                            QsaKvView kv,
                                            int32_t rope_delta) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = x * x;
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        const float* gamma = is_q ? q_norm : k_norm;
        buf[tid] = x * inv_rms * gamma[tid];
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const float angle = static_cast<float>(pos + rope_delta) * qsa_rope_inv_freq(pair, theta_scale);
            float s_ang, c_ang;
            sincosf(angle, &s_ang, &c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Batched QSA prep across `batch` tokens in ONE launch: Grid (h_q + 2*h_kv, batch), Block 256.
__global__ void qsa_prep_qkv_rope_i8_window_kernel(const float* __restrict__ q_full_all,
                                                   const float* __restrict__ k_in_all,
                                                   const float* __restrict__ v_in_all,
                                                   const float* __restrict__ q_norm,
                                                   const float* __restrict__ k_norm,
                                                   float* __restrict__ q_out_all,
                                                   int8_t* __restrict__ k_cache,
                                                   uint16_t* __restrict__ k_scales,
                                                   int8_t* __restrict__ v_cache,
                                                   uint16_t* __restrict__ v_scales,
                                                   int32_t base_pos,
                                                   uint32_t h_q,
                                                   uint32_t h_kv,
                                                   uint32_t head_dim,
                                                   uint32_t n_rot,
                                                   float eps,
                                                   float theta_scale,
                                                   QsaKvView kv,
                                                   uint32_t branch_split,
                                                   int32_t rope_delta,
                                                   const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int32_t pos = base_pos + static_cast<int32_t>(t);
    const int32_t rope_pos = (branch_split > 0u && t >= branch_split)
                                 ? (base_pos + 1 + static_cast<int32_t>(t - branch_split))
                                 : pos;
    const float* q_full = q_full_all + static_cast<size_t>(t) * h_q * 2u * head_dim;
    const float* k_in = k_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    const float* v_in = v_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    float* q_out = q_out_all + static_cast<size_t>(t) * h_q * head_dim;

    __shared__ float buf[256];
    __shared__ float smem[8];
    const float* gamma = (bid < h_q) ? q_norm : ((bid < h_q + h_kv) ? k_norm : nullptr);
    const float g_val = (gamma != nullptr) ? gamma[tid] : 0.0f;
    pdl_wait();

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = warp_sum(x * x);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        buf[tid] = x * inv_rms * g_val;
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(rope_pos) * 3u + (pair % 3u)]
                                       : (rope_pos + rope_delta);
            const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
            float s_ang, c_ang;
            sincosf(angle, &s_ang, &c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
    pdl_trigger();
}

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
                                                   const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const float k_ln_d = k_ln[d];
    pdl_wait();
    float t0 = tail[d];
    float t1 = tail[idx_dim + d];
    float t2 = tail[2u * idx_dim + d];
    __shared__ float smem[4];
    __shared__ float normed[128];
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t step = 0; step < batch; ++step) {
        const float incoming = idx_qk[static_cast<size_t>(step) * idx_qk_stride + idx_k_off + d];
        if (save_k_raw != nullptr) {
            save_k_raw[static_cast<size_t>(step) * idx_dim + d] = incoming;
        }
        if (branch_split > 0u && step >= branch_split) continue;
        const int32_t pos = base_pos + static_cast<int32_t>(step);
        const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
        if (slot == 0u) t0 = incoming;
        else if (slot == 1u) t1 = incoming;
        else if (slot == 2u) t2 = incoming;
        else {
            const float mean = 0.25f * (t0 + t1 + t2 + incoming);
            float ss = warp_sum(mean * mean);
            if ((d & 31u) == 0) smem[d >> 5] = ss;
            __syncthreads();
            const float total = smem[0] + smem[1] + smem[2] + smem[3];
            const float inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
            normed[d] = mean * inv_rms * k_ln_d;
            __syncthreads();

            const uint32_t b = static_cast<uint32_t>(pos) >> 2;
            const uint32_t grp_start = b << 2;
            float y = normed[d];
            if (d < n_rot) {
                const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                           ? mrope_pos_3d_all[static_cast<size_t>(grp_start) * 3u + (pair % 3u)]
                                           : (static_cast<int32_t>(grp_start) + rope_delta);
                const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                float s_ang, c_ang;
                sincosf(angle, &s_ang, &c_ang);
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
            __syncthreads();
        }
        if (snap_base != nullptr && (step + 1u) < batch) {
            float* st = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(step) * snap_stride_bytes + idx_tail_small_off_bytes);
            st[d] = t0;
            st[idx_dim + d] = t1;
            st[2u * idx_dim + d] = t2;
        }
    }
    tail[d] = t0;
    tail[idx_dim + d] = t1;
    tail[2u * idx_dim + d] = t2;
    pdl_trigger();
}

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
        const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
        float s_ang, c_ang;
        sincosf(angle, &s_ang, &c_ang);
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

// Overlap-safe sequential compaction of winning Branch B INT8 K/V + scales:
// Moves slots [base_pos + branch_b_start + k] -> [base_pos + 1 + k] for k = 0..n_move-1 (dst < src always!).
// Grid: (2 * h_kv), Block: head_dim (256).
__global__ void qsa_compact_branch_b_kv_kernel(int8_t* __restrict__ k_cache,
                                               uint16_t* __restrict__ k_scales,
                                               int8_t* __restrict__ v_cache,
                                               uint16_t* __restrict__ v_scales,
                                               int32_t base_pos,
                                               uint32_t branch_b_start,
                                               uint32_t n_move,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv) {
    const uint32_t bid = blockIdx.x;
    const bool is_k = (bid < h_kv);
    const uint32_t h = is_k ? bid : (bid - h_kv);
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;
    for (uint32_t k = 0u; k < n_move; ++k) {
        const uint32_t src_pos = static_cast<uint32_t>(base_pos) + branch_b_start + k;
        const uint32_t dst_pos = static_cast<uint32_t>(base_pos) + 1u + k;
        if (kv.pages != nullptr) {
            const uint8_t* spg = kv_layer_page_ro(kv, src_pos >> QsaKvView::kPageShift);
            uint8_t* dpg = kv_layer_page_rw(kv, dst_pos >> QsaKvView::kPageShift);
            const size_t srow = static_cast<size_t>(src_pos & QsaKvView::kPageMask) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                const uint64_t data_off = is_k ? QsaKvView::kQ4KDataOff : QsaKvView::kQ4VDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kQ4KScaleOff : QsaKvView::kQ4VScaleOff;
                const uint32_t half_dim = head_dim >> 1;
                if (d < half_dim) {
                    (dpg + data_off)[drow * half_dim + d] = (spg + data_off)[srow * half_dim + d];
                }
                if (d < 8u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 8u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 8u + d];
                }
            } else {
                const uint64_t data_off = is_k ? QsaKvView::kKDataOff : QsaKvView::kVDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kKScaleOff : QsaKvView::kVScaleOff;
                reinterpret_cast<int8_t*>(dpg + data_off)[drow * head_dim + d] =
                    reinterpret_cast<const int8_t*>(spg + data_off)[srow * head_dim + d];
                if (d < 4u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 4u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 4u + d];
                }
            }
        } else {
            const size_t srow = static_cast<size_t>(src_pos) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos) * h_kv + h;
            int8_t* dc = is_k ? k_cache : v_cache;
            uint16_t* ds = is_k ? k_scales : v_scales;
            if (kv.q4_kv) {
                const uint32_t half_dim = head_dim >> 1;
                auto* du8 = reinterpret_cast<uint8_t*>(dc);
                if (d < half_dim) du8[drow * half_dim + d] = du8[srow * half_dim + d];
                if (d < 8u) ds[drow * 8u + d] = ds[srow * 8u + d];
            } else {
                dc[drow * head_dim + d] = dc[srow * head_dim + d];
                if (d < 4u) ds[drow * 4u + d] = ds[srow * 4u + d];
            }
        }
    }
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
        const float angle = static_cast<float>(rope_pos) * qsa_rope_inv_freq(pair, theta_scale);
        float s_ang, c_ang;
        sincosf(angle, &s_ang, &c_ang);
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
        const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
        float s_ang, c_ang;
        sincosf(angle, &s_ang, &c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    q_rot[static_cast<size_t>(h) * idx_dim + d] = y;
}

__device__ __forceinline__ uint32_t f32_to_order_key(float s) {
    const float v = s + 0.0f;
    if (isnan(v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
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

// Shared 256-thread exclusive prefix sum of a boolean flag across 8 warps using __ballot_sync + __popc.
__device__ __forceinline__ uint32_t block_exclusive_scan_bool_256(bool flag,
                                                                  uint32_t wid,
                                                                  uint32_t lane,
                                                                  uint32_t* s_warp_tot,
                                                                  uint32_t& out_total) {
    const uint32_t mask = __ballot_sync(0xffffffffu, flag);
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint32_t intra = __popc(mask & lane_mask);
    if (lane == 0u) s_warp_tot[wid] = __popc(mask);
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wid) warp_off += s_warp_tot[w];
        tot += s_warp_tot[w];
    }
    __syncthreads();
    out_total = tot;
    return warp_off + intra;
}

// 4-pass 8-bit radix threshold + 256-thread parallel ascending compaction (SPEC-05 A0).
// Bit-exact match with 32-bit binary search + ascending tie-breaking, ~8-20x faster at 8K-256K!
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
                if (b < n_blocks) {
                    const uint32_t k = reg_k[ci];
                    if ((k & mask) == prefix) {
                        atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                    }
                }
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
            }
            __syncthreads();
            prefix |= (s_meta[8] << shift);
            rem_need = s_meta[9];
        }
        const uint32_t thresh = prefix;
        const uint32_t eq_quota = rem_need;

        uint32_t out_blocks = 0u;
        uint32_t eq_so_far = 0u;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t b = ci * 256u + tid;
            const bool valid = (b < n_blocks);
            const uint32_t k = valid ? reg_k[ci] : 0u;
            const bool is_gt = valid && (k > thresh);
            const bool is_eq = valid && (k == thresh);

            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
            const bool take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));

            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take) {
                const uint32_t dst = (out_blocks + take_rank) << 2;
                const int32_t c0 = static_cast<int32_t>(b << 2);
                *reinterpret_cast<int4*>(out_cells + dst) = make_int4(c0, c0 + 1, c0 + 2, c0 + 3);
            }
            out_blocks += chunk_take;
            eq_so_far += chunk_eq;
        }
        const uint32_t tail_start = n_blocks << 2;
        const uint32_t tail_len = seq_len - tail_start;
        if (tid < tail_len) {
            out_cells[(out_blocks << 2) + tid] = static_cast<int32_t>(tail_start + tid);
        }
        return;
    }

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t b = tid; b < n_blocks; b += 256u) {
            const uint32_t k = f32_to_order_key(block_scores[b]);
            if ((k & mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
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
        }
        __syncthreads();
        prefix |= (s_meta[8] << shift);
        rem_need = s_meta[9];
    }
    const uint32_t thresh = prefix;
    const uint32_t eq_quota = rem_need;

    uint32_t out_blocks = 0u;
    uint32_t eq_so_far = 0u;
    for (uint32_t base = 0u; base < n_blocks; base += 256u) {
        const uint32_t b = base + tid;
        const bool valid = (b < n_blocks);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        const bool is_gt = valid && (k > thresh);
        const bool is_eq = valid && (k == thresh);

        uint32_t chunk_eq = 0u;
        const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
        const bool take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));

        uint32_t chunk_take = 0u;
        const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
        if (take) {
            const uint32_t dst = (out_blocks + take_rank) << 2;
            const int32_t c0 = static_cast<int32_t>(b << 2);
            out_cells[dst + 0u] = c0;
            out_cells[dst + 1u] = c0 + 1;
            out_cells[dst + 2u] = c0 + 2;
            out_cells[dst + 3u] = c0 + 3;
        }
        out_blocks += chunk_take;
        eq_so_far += chunk_eq;
    }
    const uint32_t tail_start = n_blocks << 2;
    const uint32_t tail_len = seq_len - tail_start;
    if (tid < tail_len) {
        out_cells[(out_blocks << 2) + tid] = static_cast<int32_t>(tail_start + tid);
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
                                                      const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;
    const uint32_t d = tid & 127u;

    __shared__ float s_q[8][4][128];  // 16 KB (fits up to 6 CTAs/SM)
    __shared__ float s_norm[2][128];
    __shared__ float s_red[8];

    // 1. Prepare RMSNorm + RoPE queries for all active sparse verify rows (<= 8)
    for (uint32_t step = 0u; step < batch; ++step) {
        const uint32_t gstep = step_off + step;
        const bool is_b = (branch_split > 0u && gstep >= branch_split);
        const int32_t cur_pos = is_b ? (orig_base_pos + 1 + static_cast<int32_t>(gstep - branch_split))
                                     : (orig_base_pos + static_cast<int32_t>(gstep));
        const uint32_t seq_len = static_cast<uint32_t>(cur_pos + 1);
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
                    const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                    float s_ang, c_ang;
                    sincosf(angle, &s_ang, &c_ang);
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
            const uint32_t seq_len = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                                          : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gstep) + 1);
            if (static_cast<int32_t>(seq_len) <= budget) continue;
            const uint32_t row_blocks = is_b ? comm_blocks : (seq_len >> 2);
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
}

// 26-SM FP8-TC QSA Indexer Scorer for compressed group-4 FP8-E4M3 + FP16 scale K_idx (batch <= 8).
// Loads each 32-block FP8 K_idx tile ONCE for up to 8 verify tokens (2 M-groups x 4 N-warps = 8 warps).
// 1-barrier 8-warp-parallel in-register RoPE/RMSNorm Q-prep, 0-bank-conflict s_k[32][144], balanced tile stride, PDL.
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
                                      const int32_t* __restrict__ mrope_pos_3d_all) {
    struct IdxFp8TcSmem {
        alignas(16) uint8_t s_q[8][4][128];   // 4,096 B
        alignas(16) float s_qsc[8][4];        //   128 B
        alignas(16) uint8_t s_k[32][144];     // 4,608 B (36 words/row: 36%32==4 -> 0 bank conflicts on LDS.32!)
        alignas(16) float s_ksc[32];          //   128 B
    };
    static_assert(sizeof(IdxFp8TcSmem) <= 10240u, "IdxFp8TcSmem must fit well within 48 KiB");
    __shared__ IdxFp8TcSmem sm;

    const uint32_t y_off = blockIdx.y * 8u;
    if (y_off >= batch || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;
    const uint32_t local_batch = min(8u, batch - y_off);
    const float* q_chunk = idx_qk_batch + static_cast<size_t>(y_off) * idx_qk_stride;
    float* scores_chunk = block_scores_batch + static_cast<size_t>(y_off) * scores_stride;
    const uint32_t eff_step_off = step_off + y_off;

    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(eff_step_off + local_batch));
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t n_tiles = (max_blocks + 31u) >> 5;
    if (blockIdx.x >= n_tiles) return;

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
    pdl_wait();
    __syncthreads();

    // 1. 8-warp-parallel in-register RMSNorm + RoPE + FP8-E4M3 Q-prep (1 barrier total vs 64!).
    const uint32_t total_qh = local_batch * idx_heads;
    for (uint32_t q_idx = wid; q_idx < total_qh; q_idx += 8u) {
        const uint32_t step = q_idx / idx_heads;
        const uint32_t h = q_idx - step * idx_heads;
        const uint32_t gstep = eff_step_off + step;
        const bool is_b = (branch_split > 0u && gstep >= branch_split);
        const int32_t cur_pos = is_b ? (orig_base_pos + 1 + static_cast<int32_t>(gstep - branch_split))
                                     : (orig_base_pos + static_cast<int32_t>(gstep));
        const uint32_t seq_len = static_cast<uint32_t>(cur_pos + 1);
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
            const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(lane, theta_scale);
            float s_ang, c_ang;
            sincosf(angle, &s_ang, &c_ang);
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
                    const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                    float s_ang, c_ang;
                    sincosf(angle, &s_ang, &c_ang);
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
        const uint32_t sl = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gs - branch_split))
                                 : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gs) + 1);
        valid_lo = (static_cast<int32_t>(sl) > budget);
        row_blocks_lo = is_b ? comm_blocks : (sl >> 2);
    }
    if (bl_hi < local_batch) {
        const uint32_t gs = eff_step_off + bl_hi;
        const bool is_b = (branch_split > 0u && gs >= branch_split);
        const uint32_t sl = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gs - branch_split))
                                 : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gs) + 1);
        valid_hi = (static_cast<int32_t>(sl) > budget);
        row_blocks_hi = is_b ? comm_blocks : (sl >> 2);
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
    for (uint32_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const uint32_t gb = tile * 32u;
        for (uint32_t gl = wid; gl < 32u; gl += 8u) {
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

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint32_t kr = nw * 8u + grp;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + t4 * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + 16u + t4 * 4u]);
            mma_m16n8k32_fp8(d0, d1, d2, d3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t ko = ki * 16u;
            const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + t4 * 2u]));
            const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + 8u + t4 * 2u]));
            mma_m16n8k16_f16(d0, d1, d2, d3, qa16[ki][0], qa16[ki][1], qa16[ki][2], qa16[ki][3], b0, b1);
        }
#endif

        const uint32_t c0 = nw * 8u + t4 * 2u;
        const uint32_t c1 = c0 + 1u;
        const float ksc0 = sm.s_ksc[c0];
        const float ksc1 = sm.s_ksc[c1];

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
        __syncthreads();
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
                                                        uint32_t branch_split) {
    const uint32_t step = blockIdx.x;
    const uint32_t gstep = step_off + step;
    const bool is_b = (branch_split > 0u && gstep >= branch_split);
    const uint32_t seq_len = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                                  : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gstep) + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[10];
    pdl_wait();
    if (!is_b) {
        const uint32_t n_blocks = seq_len >> 2;
        const uint32_t tail_len = seq_len & 3u;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
        radix_select_and_compact_256(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
    } else {
        const uint32_t comm_seq = static_cast<uint32_t>(orig_base_pos + 1);
        const uint32_t n_blocks = comm_seq >> 2;
        const uint32_t comm_tail_len = comm_seq & 3u;
        const uint32_t b_tail_len = gstep - branch_split + 1u;
        const uint32_t total_tail = comm_tail_len + b_tail_len;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - total_tail) >> 2;
        radix_select_and_compact_256(block_scores, n_blocks, need_blocks, comm_seq, out_cells, tid, wid, lane, s_hist, s_meta);
        if (tid < b_tail_len) {
            out_cells[(need_blocks << 2) + comm_tail_len + tid] =
                orig_base_pos + static_cast<int32_t>(branch_split + tid);
        }
    }
    pdl_trigger();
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
                const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                float s_ang, c_ang;
                sincosf(angle, &s_ang, &c_ang);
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
    __shared__ uint32_t s_meta[10];
    radix_select_and_compact_256(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
}

// High-throughput Warp-Parallel Split-KV online-softmax GQA decode over lossless INT8 KV cache
// (dense or sparse selected_cells), fused with sigmoid output gate from q_full[h, 1, d].
// Grid: h_q (16 blocks), Block: 256 (8 warps per head).
// Each warp processes 1/8 of the KV cells with ZERO __syncthreads() inside the KV loop!
// Each lane owns 8 contiguous dims [lane*8 .. lane*8+7] -> single 64-bit (int2) coalesced load per cell!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
// sm_61 only helper: pack 4 pre-scaled floats into one int8x4 word (per-64-dim amax quantization for
// the dp4a QSA Q*K dot). Values are quantized AFTER the log2(e)/sqrt(d) pre-scale fold.
__device__ __forceinline__ int32_t pack_i8x4_f32(float a, float b, float c, float d, float inv) {
    auto q1 = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    return static_cast<int32_t>(q1(a) | (q1(b) << 8) | (q1(c) << 16) | (q1(d) << 24));
}
#endif

__global__ void qsa_gqa_decode_i8_gated_kernel(const float* __restrict__ q,
                                               const int8_t* __restrict__ k_cache,
                                               const uint16_t* __restrict__ k_scales,
                                               const int8_t* __restrict__ v_cache,
                                               const uint16_t* __restrict__ v_scales,
                                               const float* __restrict__ q_full,
                                               const int32_t* __restrict__ selected_cells,
                                               float* __restrict__ out,
                                               int32_t n_cells,
                                               uint32_t h_q,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv) {
    const uint32_t qh = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;    // 0..7 (8 warps split the KV sequence!)
    const uint32_t lane = tid & 31u;  // 0..31 (each lane owns 8 contiguous dims: lane*8 .. lane*8+7)
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;     // 0..3 (all 8 dims lie inside ONE 64-element scale group!)
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    const float* q_ptr = q + static_cast<size_t>(qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    // sm_61: per-64-dim-group q8 quantization on the SAME log2(e)/sqrt(d)-pre-scaled values as the
    // window/split2 kernels (bit-identical words -> exact cross-kernel parity); ln2 folds back into
    // q_sc so this kernel's natural-log expf softmax below stays domain-correct.
    const float q_pre = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const float4 qp0 = make_float4(q0.x * q_pre, q0.y * q_pre, q0.z * q_pre, q0.w * q_pre);
    const float4 qp1 = make_float4(q1.x * q_pre, q1.y * q_pre, q1.z * q_pre, q1.w * q_pre);
    float q_am = fmaxf(fmaxf(fabsf(qp0.x), fabsf(qp0.y)), fmaxf(fabsf(qp0.z), fabsf(qp0.w)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.x), fabsf(qp1.y)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.z), fabsf(qp1.w)));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 4));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 2));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 1));
    const bool q_nz = (q_am > 1e-30f);
    const float q_inv = q_nz ? (127.0f / q_am) : 0.0f;
    const int32_t q_i8_0 = pack_i8x4_f32(qp0.x, qp0.y, qp0.z, qp0.w, q_inv);
    const int32_t q_i8_1 = pack_i8x4_f32(qp1.x, qp1.y, qp1.z, qp1.w, q_inv);
    const float q_sc = q_nz ? ((q_am * (1.0f / 127.0f)) * (1.0f / 1.4426950408889634f)) : 0.0f;
#endif

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    // ZERO __syncthreads() inside this entire loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (selected_cells != nullptr) ? selected_cells[idx] : idx;
        float score = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            float dot = 0.0f;
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
            int32_t d = __dp4a(q_i8_0, kb.x, 0);
            d = __dp4a(q_i8_1, kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            score = static_cast<float>(d) * (q_sc * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            float dot = 0.0f;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
#endif
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    // Merge the 8 warps' partial softmax accumulators in ONE single __syncthreads()!
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    // Thread tid (0..255) merges dim `tid` across all 8 warps and applies sigmoid output gate!
    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out[static_cast<size_t>(qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Batched exact causal GQA decode over INT8 KV cache + fused sigmoid gate: Grid (h_q, batch), Block 256!
// Runs all `batch` tokens in parallel (96 blocks saturating all 26 SMs, sharing prefix KV cache in L2!).
__global__ void qsa_gqa_decode_i8_gated_window_kernel(const float* __restrict__ q_all,
                                                      const int8_t* __restrict__ k_cache,
                                                      const uint16_t* __restrict__ k_scales,
                                                      const int8_t* __restrict__ v_cache,
                                                      const uint16_t* __restrict__ v_scales,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      int32_t base_pos,
                                                      uint32_t h_q,
                                                      uint32_t h_kv,
                                                      uint32_t head_dim,
                                                      const int32_t* __restrict__ selected_cells_batch,
                                                      int32_t budget,
                                                      QsaKvView kv,
                                                      uint32_t branch_split) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    const float* q_ptr = q_all + (static_cast<size_t>(step) * h_q + qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    // sm_61: same per-64-dim-group q8 quantization as qsa_gqa_decode_i8_gated_kernel (bit-identical
    // words -> exact parity); ln2 folds back for this kernel's natural-log expf softmax.
    const float q_pre = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const float4 qp0 = make_float4(q0.x * q_pre, q0.y * q_pre, q0.z * q_pre, q0.w * q_pre);
    const float4 qp1 = make_float4(q1.x * q_pre, q1.y * q_pre, q1.z * q_pre, q1.w * q_pre);
    float q_am = fmaxf(fmaxf(fabsf(qp0.x), fabsf(qp0.y)), fmaxf(fabsf(qp0.z), fabsf(qp0.w)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.x), fabsf(qp1.y)));
    q_am = fmaxf(q_am, fmaxf(fabsf(qp1.z), fabsf(qp1.w)));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 4));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 2));
    q_am = fmaxf(q_am, __shfl_xor_sync(0xffffffffu, q_am, 1));
    const bool q_nz = (q_am > 1e-30f);
    const float q_inv = q_nz ? (127.0f / q_am) : 0.0f;
    const int32_t q_i8_0 = pack_i8x4_f32(qp0.x, qp0.y, qp0.z, qp0.w, q_inv);
    const int32_t q_i8_1 = pack_i8x4_f32(qp1.x, qp1.y, qp1.z, qp1.w, q_inv);
    const float q_sc = q_nz ? ((q_am * (1.0f / 127.0f)) * (1.0f / 1.4426950408889634f)) : 0.0f;
#endif

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx]
                          : ((is_b && idx > base_pos) ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1)) : idx);
        float score = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            float dot = 0.0f;
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
            int32_t d = __dp4a(q_i8_0, kb.x, 0);
            d = __dp4a(q_i8_1, kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            score = static_cast<float>(d) * (q_sc * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            float dot = 0.0f;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            score = warp_sum(dot) * inv_sqrt_d;
#endif
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Phase 10 Zero-Barrier 4-Head-Per-Warp Split-KV QSA Attention (Grid (h_q/4, batch), Block 256):
// All 8 warps split n_cells in parallel with ZERO __syncthreads() in the K/V loop!
// Each thread holds 4 Q-heads sharing 1 KV head in registers -> 4x LESS L2/GDDR7 K/V traffic AND 4x fewer int8->f32 unpacks!
// Works identically for BOTH dense AND sparse QSA (all 4 Q-heads of token `step` share the exact same selected_cells)!
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_window_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         const float* __restrict__ q_full_all,
                                         float* __restrict__ out_all,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    // Load 4 Q-heads into registers (32 floats) and pre-scale by log2(e)/sqrt(d) ONCE!
    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    // sm_61: quantize each Q-head per 64-dim group (8 lanes = exactly one K scale group) so the
    // Q*K dot becomes 2 __dp4a per (cell, head) instead of 8 FP32 fmaf + full-warp reduce.
    int32_t q_i8_0[4], q_i8_1[4];
    float q_sc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float am = fmaxf(fmaxf(fabsf(q0[h].x), fabsf(q0[h].y)),
                         fmaxf(fabsf(q0[h].z), fabsf(q0[h].w)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].x), fabsf(q1[h].y)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].z), fabsf(q1[h].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(q0[h].x, q0[h].y, q0[h].z, q0[h].w, inv);
        q_i8_1[h] = pack_i8x4_f32(q1[h].x, q1[h].y, q1[h].z, q1[h].w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;  // q_scale is already folded into the values
    }
#endif

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    // ZERO __syncthreads() in the entire K/V loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx]
                          : ((is_b && idx > base_pos) ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1)) : idx);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        // Unpack K ONCE and reuse across all 4 Q-heads! (sm_61: raw int8 words feed __dp4a.)
        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 610)
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));
#endif

        // Unpack V ONCE into 8 floats and reuse across all 4 Q-heads!
        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
            // sm_61: int8 Q x int8 K via 2 __dp4a + 8-lane group reduce; the 4 per-group partials
            // merge with 2 more shuffles (equivalent to the FP32 warp_sum below).
            int32_t d = __dp4a(q_i8_0[h], kb.x, 0);
            d = __dp4a(q_i8_1[h], kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            float score = static_cast<float>(d) * (q_sc[h] * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
#endif
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    // Reuse ONE 8 KB shared-memory slab sequentially across the 4 Q-heads (only 4 tiny merges total!)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        const uint32_t qh = qh0 + h;
        const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
        out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
        if (h < 3u) __syncthreads();
    }
}

// Stage 3B: Split-KV=2 4-Head-Per-Warp QSA Attention (Grid (h_q/4, batch, 2) = 40..64 CTAs on 26 SMs!).
// Eliminates SM under-fill at batch=4..6 and wave tail at batch=7..8, writing 258-float partials per (step, qh, split).
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_split2_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         float* __restrict__ split_scratch,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t split = blockIdx.z;  // 0 or 1
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    // sm_61: quantize each Q-head per 64-dim group (8 lanes = exactly one K scale group) so the
    // Q*K dot becomes 2 __dp4a per (cell, head) instead of 8 FP32 fmaf + full-warp reduce.
    int32_t q_i8_0[4], q_i8_1[4];
    float q_sc[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float am = fmaxf(fmaxf(fabsf(q0[h].x), fabsf(q0[h].y)),
                         fmaxf(fabsf(q0[h].z), fabsf(q0[h].w)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].x), fabsf(q1[h].y)));
        am = fmaxf(am, fmaxf(fabsf(q1[h].z), fabsf(q1[h].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (127.0f / am) : 0.0f;
        q_i8_0[h] = pack_i8x4_f32(q0[h].x, q0[h].y, q0[h].z, q0[h].w, inv);
        q_i8_1[h] = pack_i8x4_f32(q1[h].x, q1[h].y, q1[h].z, q1[h].w, inv);
        q_sc[h] = nz ? (am * (1.0f / 127.0f)) : 0.0f;  // q_scale is already folded into the values
    }
#endif

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    for (int32_t idx = static_cast<int32_t>(split * 8u + wid); idx < n_cells; idx += 16) {
        const int32_t t = (sel != nullptr) ? sel[idx]
                          : ((is_b && idx > base_pos) ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1)) : idx);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 610)
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));
#endif

        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
            // sm_61: int8 Q x int8 K via 2 __dp4a + 8-lane group reduce; the 4 per-group partials
            // merge with 2 more shuffles (equivalent to the FP32 warp_sum below).
            int32_t d = __dp4a(q_i8_0[h], kb.x, 0);
            d = __dp4a(q_i8_1[h], kb.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            float score = static_cast<float>(d) * (q_sc[h] * k_sc);
            score += __shfl_xor_sync(0xffffffffu, score, 8);
            score += __shfl_xor_sync(0xffffffffu, score, 16);
#else
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
#endif
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const uint32_t qh = qh0 + h;
        float* sp = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + split) * 258u;
        if (tid == 0u) {
            sp[0] = g_max;
            sp[1] = g_l;
        }
        sp[2u + tid] = g_o;
        if (h < 3u) __syncthreads();
    }
}

__global__ void qsa_gqa_decode_i8_gated_merge2_kernel(const float* __restrict__ split_scratch,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      uint32_t h_q,
                                                      uint32_t head_dim) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* s0 = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + 0u) * 258u;
    const float* s1 = s0 + 258u;
    const float m0 = s0[0], l0 = s0[1];
    const float m1 = s1[0], l1 = s1[1];
    const float g_max = fmaxf(m0, m1);
    const float w0 = (l0 > 0.0f) ? exp2f(m0 - g_max) : 0.0f;
    const float w1 = (l1 > 0.0f) ? exp2f(m1 - g_max) : 0.0f;
    const float g_l = l0 * w0 + l1 * w1;
    const float g_o = s0[2u + tid] * w0 + s1[2u + tid] * w1;
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Unified Sparse + Dense Split-KV Tensor-Core Attention for Sign-Magnitude Group-32 INT4 KV!
// Unpacks 4 INT4 nibbles -> 4 FP8-E4M3 bytes in 6 instructions via __byte_perm (int4x4_to_fp8x4).
// Phase 5 cleanup:
//   - Unions s_k[32][272] & XOR-swizzled s_vt_u32[4][64][8] + shared s_sc[8][33] (24 KB -> 14.1 KiB SMEM -> 4+ CTAs/SM!)
//   - Zero SMEM bank conflicts on s_k (68 words/row: 68%32==4), s_vt_u32 (t4^grp), and s_sc[8][33]
//   - 4-token __byte_perm register transpose (16 STS.32 vs 64 bank-conflicted STS.U8!)
//   - 4-warp parallel online softmax (2 Q-heads/warp, 0 idle warps, log2(e) exp2f) overlapped with V loads + PDL!
// Grid: dim3(h_kv=2, n_splits<=32, batch), Block: 128 (4 warps x 64 dims/warp = 2 Group-32 scales/warp).
__global__ void __launch_bounds__(128, 4)
qsa_sparse_splitkv_i4_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split) {
    union QsaI4TcSmem {
        alignas(16) uint8_t s_q_init[8][256];              //  2,048 B
        struct {
            union {
                alignas(16) uint8_t s_k[32][272];          //  8,704 B (68 words/row -> 0 bank conflicts!)
                alignas(16) uint32_t s_vt_u32[4][64][8];   //  8,192 B (XOR-swizzled -> 0 read bank conflicts!)
            } buf;                                         //  8,704 B
            alignas(16) float s_sp[4][8][33];              //  4,224 B
            alignas(16) float s_sc[8][33];                 //  1,056 B (reused for K scales then V scales!)
            alignas(16) int32_t s_tok[32];                 //    128 B (cached cell indices for current tile)
            alignas(16) float s_al[8];                     //     32 B
        } kv;                                              // 14,144 B TOTAL (was 23,968 B!)
        alignas(16) float s_out[8][256];                   //  8,192 B
    };
    static_assert(sizeof(QsaI4TcSmem) <= 15360u, "QsaI4TcSmem must stay <= 15 KiB for >= 4 CTAs/SM");
    __shared__ QsaI4TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 2 group-32 scales)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;

    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail =
        is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    pdl_wait();

    if (n_toks <= 0) {
        if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // 0. Quantize all 8 GQA Q heads for this (step, kvh) to FP8-E4M3 (pre-scaled by log2(e)/sqrt(256) for exp2f!).
    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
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
        *reinterpret_cast<uint2*>(&sm.s_q_init[h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[h_loc] = qsc * kAttnScaleLog2;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
    }
#endif
    const float qsc_sm0 = s_qsc[d_grp * 2u + 0u];
    const float qsc_sm1 = s_qsc[d_grp * 2u + 1u];
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    // Each warp owns 2 Q-heads for 4-warp parallel online softmax (0 idle warps!).
    float m_cur[2] = {-1e30f, -1e30f};
    float l_cur[2] = {0.0f, 0.0f};
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;           // 0..3 (64 dims each)
    const uint32_t d_loc0 = (lane & 7u) * 8u;  // 0, 8, ..., 56 (multiple of 8 -> (d_loc0 + j) & 7 == j!)

    // 1. CTA-uniform loop over 32-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
        // Phase A: Load K + K-scales for 8 consecutive tokens/warp (t_base = d_grp * 8 + 0..7) and cache s_tok[32].
        const int32_t t_base = static_cast<int32_t>(d_grp * 8u);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx]
                                  : ((is_b && idx > base_pos)
                                         ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1))
                                         : idx);
                if (lane == 0u) sm.kv.s_tok[t_loc] = t;
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                if (lane < 8u) {
                    sm.kv.s_sc[lane][t_loc] = f16_to_f32(ks_ptr[lane]);
                }
            } else {
                if (lane == 0u) sm.kv.s_tok[t_loc] = -1;
                *reinterpret_cast<uint2*>(&sm.kv.buf.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                if (lane < 8u) sm.kv.s_sc[lane][t_loc] = 0.0f;
            }
        }
        __syncthreads();

        // Phase B: QK^T via Tensor Cores (0 bank conflicts on s_k[32][272] and s_sc[8][33]!).
        float ps[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.buf.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8(t0, t1, d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.buf.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki * 2u + sub][0], 0u, qa16[ki * 2u + sub][1], 0u, b0, b1);
                }
#endif
                ps[nb][0] = fmaf(t0, sm.kv.s_sc[g][c0], ps[nb][0]);
                ps[nb][1] = fmaf(t1, sm.kv.s_sc[g][c1], ps[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps[nb][1];
        }
        __syncthreads();  // s_k & K-scales are now DEAD -> reuse buf for s_vt_u32 & s_sc for V-scales!

        // Phase C1: Issue global V & V-scale loads for our 8 consecutive tokens BEFORE softmax to hide GDDR7/L2 latency!
        uint32_t pv[8];
        uint16_t vs_raw[8];
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
            const int32_t t_loc = t_base + k;
            const int32_t t = sm.kv.s_tok[t_loc];
            if (t >= 0) {
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                pv[k] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                vs_raw[k] = (lane < 8u) ? vs_ptr[lane] : 0u;
            } else {
                pv[k] = 0u;
                vs_raw[k] = 0u;
            }
        }

        // Phase C2: 4-warp parallel online softmax (2 Q-heads/warp, 32 lanes = 32 tokens, ZERO idle warps!).
        const float qsc_pair[2] = {qsc_sm0, qsc_sm1};
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h = d_grp * 2u + hi;
            const bool valid_t = (static_cast<int32_t>(lane) < n_t);
            const float s = valid_t
                ? ((sm.kv.s_sp[0][h][lane] + sm.kv.s_sp[1][h][lane] +
                    sm.kv.s_sp[2][h][lane] + sm.kv.s_sp[3][h][lane]) * qsc_pair[hi])
                : -1e30f;
            const float rmax = warp_max(s);
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur[hi], rmax) : m_cur[hi];
            const float alpha = has ? ((l_cur[hi] > 0.0f) ? exp2f(m_cur[hi] - nm) : 0.0f) : 1.0f;
            const float e = (has && valid_t) ? exp2f(s - nm) : 0.0f;
            const float rsum = warp_sum(e);
            if (has) {
                l_cur[hi] = fmaf(l_cur[hi], alpha, rsum);
                m_cur[hi] = nm;
            }
            sm.kv.s_sp[0][h][lane] = e;
            if (lane == 0u) sm.kv.s_al[h] = alpha;
        }

        // Phase C3: 4x4 in-register __byte_perm V transpose -> 16 coalesced STS.32 into XOR-swizzled s_vt_u32!
#pragma unroll
        for (uint32_t g4 = 0u; g4 < 2u; ++g4) {
            const uint32_t t4_col = d_grp * 2u + g4;
            const uint32_t p0 = pv[g4 * 4u + 0u];
            const uint32_t p1 = pv[g4 * 4u + 1u];
            const uint32_t p2 = pv[g4 * 4u + 2u];
            const uint32_t p3 = pv[g4 * 4u + 3u];
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 & 0xFFFFu);
                const uint32_t a1 = int4x4_to_fp8x4(p1 & 0xFFFFu);
                const uint32_t a2 = int4x4_to_fp8x4(p2 & 0xFFFFu);
                const uint32_t a3 = int4x4_to_fp8x4(p3 & 0xFFFFu);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 0u][t4_col ^ 0u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 1u][t4_col ^ 1u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 2u][t4_col ^ 2u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 3u][t4_col ^ 3u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
            {
                const uint32_t a0 = int4x4_to_fp8x4(p0 >> 16);
                const uint32_t a1 = int4x4_to_fp8x4(p1 >> 16);
                const uint32_t a2 = int4x4_to_fp8x4(p2 >> 16);
                const uint32_t a3 = int4x4_to_fp8x4(p3 >> 16);
                const uint32_t t01_lo = __byte_perm(a0, a1, 0x5140u);
                const uint32_t t23_lo = __byte_perm(a2, a3, 0x5140u);
                const uint32_t t01_hi = __byte_perm(a0, a1, 0x7362u);
                const uint32_t t23_hi = __byte_perm(a2, a3, 0x7362u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 4u][t4_col ^ 4u] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 5u][t4_col ^ 5u] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 6u][t4_col ^ 6u] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                sm.kv.buf.s_vt_u32[d_w4][d_loc0 + 7u][t4_col ^ 7u] = __byte_perm(t01_hi, t23_hi, 0x7632u);
            }
        }
        if (lane < 8u) {
#pragma unroll
            for (int32_t k = 0; k < 8; ++k) {
                sm.kv.s_sc[lane][t_base + k] = (vs_raw[k] != 0u) ? f16_to_f32(vs_raw[k]) : 0.0f;
            }
        }
        __syncthreads();

        // Phase D: PV via Tensor Cores (0 bank conflicts on s_vt_u32 & s_sc[8][33]!).
        const float alpha = sm.kv.s_al[grp];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0[4], p1[4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = sm.kv.s_sp[0][grp][k0 + j] * sm.kv.s_sc[g][k0 + j];
                p1[j] = sm.kv.s_sp[0][grp][k1 + j] * sm.kv.s_sc[g][k1 + j];
                pmax = fmaxf(pmax, fmaxf(p0[j], p1[j]));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[0] * inv_p, p0[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[2] * inv_p, p0[3] * inv_p)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[0] * inv_p, p1[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[2] * inv_p, p1[3] * inv_p)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = sm.kv.buf.s_vt_u32[d_grp][dv][t4 ^ grp];
                const uint32_t b1 = sm.kv.buf.s_vt_u32[d_grp][dv][(4u + t4) ^ grp];
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k32_fp8(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#else
            float pv_f[2][4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                pv_f[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_sc[g][ka + 0u];
                pv_f[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_sc[g][ka + 1u];
                pv_f[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_sc[g][kb + 0u];
                pv_f[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_sc[g][kb + 1u];
                pmax = fmaxf(pmax, fmaxf(fmaxf(pv_f[sk][0], pv_f[sk][1]), fmaxf(pv_f[sk][2], pv_f[sk][3])));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            uint32_t pa16[2][2];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv_f[sk][0] * inv_p, pv_f[sk][1] * inv_p);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv_f[sk][2] * inv_p, pv_f[sk][3] * inv_p);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t wa = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + (t4 >> 1)) ^ grp];
                    const uint32_t wb = sm.kv.buf.s_vt_u32[d_grp][dv][(sk * 4u + 2u + (t4 >> 1)) ^ grp];
                    const uint16_t ha = static_cast<uint16_t>((t4 & 1u) ? (wa >> 16) : (wa & 0xFFFFu));
                    const uint16_t hb = static_cast<uint16_t>((t4 & 1u) ? (wb >> 16) : (wb & 0xFFFFu));
                    const uint32_t b0 = fp8x2_to_f16x2_u32(ha);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(hb);
                    mma_m16n8k16_f16(t0, t1, d2, d3, pa16[sk][0], 0u, pa16[sk][1], 0u, b0, b1);
                }
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Write split partial (m, l, o[256]) to split_scratch with 100% coalesced 128B warp stores.
    if (lane == 0u) {
#pragma unroll
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            const uint32_t h_abs = kvh * 8u + d_grp * 2u + hi;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u;
            dst[0] = m_cur[hi];
            dst[1] = l_cur[hi];
        }
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
    pdl_trigger();
}

// Unified Sparse + Dense Split-KV FP16 Tensor-Core Attention for lossless Group-64 INT8 KV!
// Works identically on sm_86, sm_89, sm_120a, and sm_121a (int8 [-127..127] -> FP16 is 100% lossless!).
// Each warp owns 64 dims = exactly ONE INT8 scale group -> 21.4 KiB SMEM, 0 spills, up to 16 splits!
__global__ void __launch_bounds__(128, 3)
qsa_sparse_splitkv_i8_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split) {
    union QsaI8TcSmem {
        alignas(16) uint16_t s_q_init[8][256];      //  4,096 B (__half)
        struct {
            alignas(16) uint16_t s_k[16][264];      //  8,448 B (__half, 16-byte aligned rows)
            alignas(16) uint16_t s_vt[4][64][20];   // 10,240 B (__half, 4-byte aligned rows)
            alignas(16) float s_sp[4][8][17];       //  2,176 B
            alignas(16) float s_al[8];              //     32 B
            alignas(16) float s_ksc[16][4];         //    256 B
            alignas(16) float s_vsc[16][4];         //    256 B
        } kv;                                       // 21,408 B
        alignas(16) float s_out[8][256];            //  8,192 B
    };
    static_assert(sizeof(QsaI8TcSmem) <= 24576u, "QsaI8TcSmem must fit well within 48 KiB");
    __shared__ QsaI8TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 1 exact INT8 group-64!)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;
    const uint32_t qh = kvh * 8u + grp;

    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail =
        is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    pdl_wait();

    if (n_toks <= 0) {
        if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // 0. Normalize and convert all 8 GQA Q heads to FP16 (immune to FP16 overflow/underflow).
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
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
        *reinterpret_cast<uint4*>(&sm.s_q_init[h_loc][lane * 8u]) = out4;
        if (lane == 0u) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float kAttnScaleLog2 = 0.0625f * 1.4426950408889634f;  // log2(e) / sqrt(256)
    const float qsc = s_qsc[grp] * kAttnScaleLog2;

    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 2u]);
        qa16[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]);
    }
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;

    // 1. CTA-uniform loop over 16-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 16) {
        const int32_t n_t = min(16, n_toks - off);
#pragma unroll
        for (int32_t step_l = 0; step_l < 4; ++step_l) {
            const int32_t t_loc = static_cast<int32_t>(d_grp) + step_l * 4;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx]
                                  : ((is_b && idx > base_pos)
                                         ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1))
                                         : idx);
                const int8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const int8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * 256u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                    v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * 256u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = k_cache + row_idx * 256u;
                    ks_ptr = k_scales + row_idx * 4u;
                    v_row_ptr = v_cache + row_idx * 256u;
                    vs_ptr = v_scales + row_idx * 4u;
                }
                const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + lane * 8u);
                uint4 kh4;
                kh4.x = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.x & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF)));
                kh4.y = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF)));
                kh4.z = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.y & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF)));
                kh4.w = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF)));
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = kh4;

                const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + lane * 8u);
                sm.kv.s_vt[d_w4][d_loc0 + 0u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.x & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 1u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 2u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 3u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 4u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.y & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 5u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 6u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 7u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF)));
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                    sm.kv.s_vsc[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                }
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = 0.0f;
                    sm.kv.s_vsc[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        // QK^T via FP16 Tensor Cores (all 4 K=16 steps share ONE group-64 scale s_ksc[c][d_grp]).
#pragma unroll
        for (uint32_t nb = 0u; nb < 2u; ++nb) {
            const uint32_t kr = nb * 8u + grp;
            const uint32_t c0 = nb * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = d_grp * 64u + ki * 16u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 8u + t4 * 2u]);
                mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki][0], 0u, qa16[ki][1], 0u, b0, b1);
            }
            sm.kv.s_sp[d_grp][grp][c0] = t0 * sm.kv.s_ksc[c0][d_grp];
            sm.kv.s_sp[d_grp][grp][c1] = t1 * sm.kv.s_ksc[c1][d_grp];
        }
        __syncthreads();

        // Online softmax on warp 0 (d_grp == 0 is warp-uniform).
        if (d_grp == 0u) {
            float sv[2][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] +
                                  sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                const float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] +
                                  sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? exp2f(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t) ? exp2f(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t) ? exp2f(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][grp][c0] = e0;
                sm.kv.s_sp[0][grp][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[grp] = alpha;
        }
        __syncthreads();

        // PV via FP16 Tensor Cores (1 Group-64 V scale per warp = 64 output dims).
        const float alpha = sm.kv.s_al[grp];
        const uint32_t ka = t4 * 2u;
        const uint32_t kb = 8u + t4 * 2u;
        const float p0 = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_vsc[ka + 0u][d_grp];
        const float p1 = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_vsc[ka + 1u][d_grp];
        const float p2 = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_vsc[kb + 0u][d_grp];
        const float p3 = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_vsc[kb + 1u][d_grp];
        float pmax = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
        const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
        const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
        const uint32_t pa0 = pack_f32x2_f16x2_u32(p0 * inv_p, p1 * inv_p);
        const uint32_t pa2 = pack_f32x2_f16x2_u32(p2 * inv_p, p3 * inv_p);
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t dv = dt * 8u + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][ka]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][kb]);
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
            o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
            o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
        }
        __syncthreads();
    }

    // 2. Write split partial (m, l, o[256]) to split_scratch.
    if (d_grp == 0u && t4 == 0u) {
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * n_splits + sp) * 258u;
        dst[0] = m_cur;
        dst[1] = l_cur;
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
    pdl_trigger();
}

// Generalized Split-KV Reduce + Fused Sigmoid Gate for n_splits in [1..32] (Grid: (h_q, batch), Block: 256).
__global__ void qsa_sparse_splitkv_reduce_kernel(const float* __restrict__ split_scratch,
                                                 const float* __restrict__ q_full_all,
                                                 float* __restrict__ out_all,
                                                 uint32_t h_q,
                                                 uint32_t head_dim,
                                                 uint32_t n_splits) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tid >= head_dim || n_splits == 0u || n_splits > 32u) return;

    __shared__ float s_fac[32];
    __shared__ float s_inv_gl;

    const float* base = split_scratch + (static_cast<size_t>(step) * h_q + qh) * n_splits * 258u;
    pdl_wait();
    // Warp 0 only (tid < 32 is strictly warp-uniform!).
    if (tid < 32u) {
        const bool valid = (tid < n_splits);
        const float m_s = valid ? base[static_cast<size_t>(tid) * 258u + 0u] : -FLT_MAX;
        const float l_s = valid ? base[static_cast<size_t>(tid) * 258u + 1u] : 0.0f;
        const float gm = warp_max((l_s > 0.0f) ? m_s : -FLT_MAX);
        const float f = (valid && l_s > 0.0f) ? exp2f(m_s - gm) : 0.0f;
        s_fac[tid] = f;
        const float gl = warp_sum(l_s * f);
        if (tid == 0u) s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float go = 0.0f;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const float fac = s_fac[sp];
        if (fac > 0.0f) {
            go = fmaf(base[static_cast<size_t>(sp) * 258u + 2u + tid], fac, go);
        }
    }
    const float attn_d = go * s_inv_gl;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
    pdl_trigger();
}

// Phase 7C: Zero-bank-conflict swizzle for transposed V tile s_vt[4][520] (64 dims x 8 4-token blocks + 8-word pad).
// Guarantees 0-way SMEM bank conflicts on BOTH 4-token STS.32 writes and PV MMA LDS.32 reads!
__device__ __forceinline__ uint32_t qsa_vt_col_swiz(uint32_t dv, uint32_t col) {
    return col ^ (dv & 4u) ^ ((dv >> 3) & 7u);
}

// Transpose 4 tokens x 8 FP8-E4M3 V elements (packed as 4 x uint32 INT4) into 8 x uint32 (each = 4 tokens for 1 dim)
// and store into s_vt[d_w4] with 0-way SMEM bank conflicts (4x fewer SMEM stores than scalar STS.U8!).
__device__ __forceinline__ void qsa_store_vt_blk4(uint32_t* __restrict__ s_vt_slice,
                                                  uint32_t d_loc0,
                                                  uint32_t b_idx,
                                                  uint32_t pv0,
                                                  uint32_t pv1,
                                                  uint32_t pv2,
                                                  uint32_t pv3) {
    // Low 4 dims (d_loc0 + 0..3)
    const uint32_t u0 = int4x4_to_fp8x4(pv0 & 0xFFFFu);
    const uint32_t u1 = int4x4_to_fp8x4(pv1 & 0xFFFFu);
    const uint32_t u2 = int4x4_to_fp8x4(pv2 & 0xFFFFu);
    const uint32_t u3 = int4x4_to_fp8x4(pv3 & 0xFFFFu);
    const uint32_t a01 = __byte_perm(u0, u1, 0x5140u);
    const uint32_t a23 = __byte_perm(u2, u3, 0x5140u);
    const uint32_t b01 = __byte_perm(u0, u1, 0x7362u);
    const uint32_t b23 = __byte_perm(u2, u3, 0x7362u);
    s_vt_slice[(d_loc0 + 0u) * 8u + qsa_vt_col_swiz(d_loc0 + 0u, b_idx)] = __byte_perm(a01, a23, 0x5410u);
    s_vt_slice[(d_loc0 + 1u) * 8u + qsa_vt_col_swiz(d_loc0 + 1u, b_idx)] = __byte_perm(a01, a23, 0x7632u);
    s_vt_slice[(d_loc0 + 2u) * 8u + qsa_vt_col_swiz(d_loc0 + 2u, b_idx)] = __byte_perm(b01, b23, 0x5410u);
    s_vt_slice[(d_loc0 + 3u) * 8u + qsa_vt_col_swiz(d_loc0 + 3u, b_idx)] = __byte_perm(b01, b23, 0x7632u);

    // High 4 dims (d_loc0 + 4..7)
    const uint32_t h0 = int4x4_to_fp8x4(pv0 >> 16);
    const uint32_t h1 = int4x4_to_fp8x4(pv1 >> 16);
    const uint32_t h2 = int4x4_to_fp8x4(pv2 >> 16);
    const uint32_t h3 = int4x4_to_fp8x4(pv3 >> 16);
    const uint32_t c01 = __byte_perm(h0, h1, 0x5140u);
    const uint32_t c23 = __byte_perm(h2, h3, 0x5140u);
    const uint32_t d01 = __byte_perm(h0, h1, 0x7362u);
    const uint32_t d23 = __byte_perm(h2, h3, 0x7362u);
    s_vt_slice[(d_loc0 + 4u) * 8u + qsa_vt_col_swiz(d_loc0 + 4u, b_idx)] = __byte_perm(c01, c23, 0x5410u);
    s_vt_slice[(d_loc0 + 5u) * 8u + qsa_vt_col_swiz(d_loc0 + 5u, b_idx)] = __byte_perm(c01, c23, 0x7632u);
    s_vt_slice[(d_loc0 + 6u) * 8u + qsa_vt_col_swiz(d_loc0 + 6u, b_idx)] = __byte_perm(d01, d23, 0x5410u);
    s_vt_slice[(d_loc0 + 7u) * 8u + qsa_vt_col_swiz(d_loc0 + 7u, b_idx)] = __byte_perm(d01, d23, 0x7632u);
}

// Prefill 2-Query-per-CTA Dense INT4 Tensor-Core Attention + Fused Sigmoid Output Gate!
// Processes 2 consecutive query tokens (16 GQA heads) per CTA -> 100% M=16 TC utilization, 2x KV reuse,
// 0-bank-conflict s_k[32][272] & swizzled STS.32 s_vt[4][520], 4-token-block page lookup, and ZERO split_scratch!
// Grid: (h_kv, (batch + 1) / 2), Block: 128 (4 warps x 64 dims each = 2 group-32 scales).
__global__ void __launch_bounds__(128, 3)
qsa_prefill_dense_i4_tc_2q_kernel(const float* __restrict__ q_all,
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
                                  QsaKvView kv) {
    union QsaDense2QSmem {
        alignas(16) uint8_t s_q_init[16][256];      //  4,096 B (2 queries x 8 heads x 256 FP8)
        struct {
            alignas(16) uint8_t s_k[32][272];       //  8,704 B (stride 272B = 68W -> 0-way bank conflicts!)
            alignas(16) uint32_t s_vt[4][520];      //  8,320 B (0-way bank-conflict swizzled 4-token V^T!)
            alignas(16) float s_sp[4][16][33];      //  8,448 B (4 warps x 16 rows x 33 floats)
            alignas(16) float s_al[16];             //     64 B
            alignas(16) float s_ksc4[32][8];        //  1,024 B
            alignas(16) float s_vsc4[32][8];        //  1,024 B
        } kv;                                       // 27,584 B
        alignas(16) float s_out[16][256];           // 16,384 B
    };
    static_assert(sizeof(QsaDense2QSmem) <= 28672u, "QsaDense2QSmem must fit 3 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaDense2QSmem sm;
    __shared__ float s_qsc[16];
    __shared__ float s_inv_l[16];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step0 = blockIdx.y * 2u;
    if (step0 >= batch) return;
    const uint32_t step1 = step0 + 1u;
    const bool has_q1 = (step1 < batch);

    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 2 group-32 scales)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = has_q1 ? (seq_len0 + 1) : 0;
    const int32_t n_toks = has_q1 ? seq_len1 : seq_len0;
    if (n_toks <= 0) return;

    // 0. Quantize 2x8 = 16 GQA Q heads to FP8-E4M3.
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

    constexpr float kAttnScale = 0.0625f;  // 1 / sqrt(256)
    const float qsc0 = s_qsc[grp] * kAttnScale;
    const float qsc1 = s_qsc[8u + grp] * kAttnScale;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + t4 * 4u]);
        qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
        qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + t4 * 2u]));
        qa16[ki][2] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
        qa16[ki][3] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[8u + grp][ko + 8u + t4 * 2u]));
    }
#endif
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    // Warp 0 tracks online softmax state for step0; Warp 1 tracks online softmax state for step1 (parallel!).
    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f;
        o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f;
        o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.s_vt[d_w4][0];

    // 1. CTA-uniform loop over 32-token dense KV tiles (8 contiguous 4-token blocks) shared across step0 & step1.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            const int32_t t_base = static_cast<int32_t>(b_idx * 4u);
            const int32_t abs_base = off + t_base;
            uint32_t pv[4] = {0u, 0u, 0u, 0u};
            if (t_base < n_t) {
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    if (t_loc < n_t) {
                        const int32_t t = abs_base + j;
                        const uint8_t* k_row_ptr;
                        const uint16_t* ks_ptr;
                        const uint8_t* v_row_ptr;
                        const uint16_t* vs_ptr;
                        if (pg != nullptr) {
                            const size_t row_idx = static_cast<size_t>(static_cast<uint32_t>(t) & QsaKvView::kPageMask) * h_kv + kvh;
                            k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                            v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                        } else {
                            const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                            k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                            ks_ptr = k_scales + row_idx * 8u;
                            v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                            vs_ptr = v_scales + row_idx * 8u;
                        }
                        const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) =
                            make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                        pv[j] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                            sm.kv.s_vsc4[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                        }
                    } else {
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                            sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                        }
                    }
                }
                qsa_store_vt_blk4(vt_dst, d_loc0, b_idx, pv[0], pv[1], pv[2], pv[3]);
            } else {
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                    if (lane < 8u) {
                        sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                        sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    vt_dst[(d_loc0 + j) * 8u + qsa_vt_col_swiz(d_loc0 + j, b_idx)] = 0u;
                }
            }
        }
        __syncthreads();

        // QK^T via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_k bank conflicts!).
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
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = sm.kv.s_ksc4[c0][g];
                const float ksc1 = sm.kv.s_ksc4[c1][g];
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
        __syncthreads();

        // Parallel online softmax: warp 0 handles step0, warp 1 handles step1 (strictly warp-uniform).
        if (d_grp < 2u) {
            const uint32_t q_slot = d_grp;
            const uint32_t row = q_slot * 8u + grp;
            const float qsc_w = (q_slot == 0u) ? qsc0 : qsc1;
            const int32_t n_t_q = (q_slot == 0u) ? min(32, max(0, seq_len0 - off))
                                                 : (has_q1 ? min(32, max(0, seq_len1 - off)) : 0);
            float sv[4][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][row][c0] + sm.kv.s_sp[1][row][c0] +
                                  sm.kv.s_sp[2][row][c0] + sm.kv.s_sp[3][row][c0]) * qsc_w;
                const float s1 = (sm.kv.s_sp[0][row][c1] + sm.kv.s_sp[1][row][c1] +
                                  sm.kv.s_sp[2][row][c1] + sm.kv.s_sp[3][row][c1]) * qsc_w;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t_q) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t_q) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t_q) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t_q) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][row][c0] = e0;
                sm.kv.s_sp[0][row][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[row] = alpha;
        }
        __syncthreads();

        // PV via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_vt bank conflicts!).
        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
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
                const float vsc0 = sm.kv.s_vsc4[k0 + j][g];
                const float vsc1 = sm.kv.s_vsc4[k1 + j][g];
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
                const uint32_t b0 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = sm.kv.s_vsc4[ka + 0u][g];
                const float va1 = sm.kv.s_vsc4[ka + 1u][g];
                const float vb0 = sm.kv.s_vsc4[kb + 0u][g];
                const float vb1 = sm.kv.s_vsc4[kb + 1u][g];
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
                    const uint32_t w_lo = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Direct fused normalization + sigmoid gate into out_all (zero split_scratch!).
    if (d_grp < 2u && t4 == 0u) {
        s_inv_l[d_grp * 8u + grp] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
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
        const float* gate_ptr = q_full_all + (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
        float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            dst[d] = sm.s_out[r][d] * sigmoidf(gate_ptr[d]);
        }
    }
}

// Phase 7C: 2-Query-per-CTA Exact Sorted-Union Sparse/Mixed INT4 Tensor-Core Attention + Direct Fused Sigmoid Gate!
// Merges 2 consecutive queries' sorted 4-token block lists into shared 32-token KV tiles with exact per-query
// bitmasks -> 100% M=16 FP8 TC utilization, ~1.7-1.9x fewer KV loads/unpacks/MMAs, 0-bank-conflict s_k[32][272]
// and swizzled STS.32 s_vt[4][520], 4x fewer KV page lookups, and parallel 2-warp softmax with ZERO KLD loss!
// Grid: (h_kv, (batch + 1) / 2), Block: 128 (3 CTAs/SM in 99 KiB SMEM).
__global__ void __launch_bounds__(128, 3)
qsa_prefill_sparse_i4_tc_2q_kernel(const float* __restrict__ q_all,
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
                                   const int32_t* __restrict__ selected_cells_batch,
                                   int32_t budget,
                                   QsaKvView kv) {
    union QsaSparse2QSmem {
        alignas(16) uint8_t s_q_init[16][256];      //  4,096 B
        struct {
            alignas(16) uint8_t s_k[32][272];       //  8,704 B (0-way bank conflicts!)
            alignas(16) uint32_t s_vt[4][520];      //  8,320 B (0-way bank-conflict swizzled 4-token V^T!)
            alignas(16) float s_sp[4][16][33];      //  8,448 B
            alignas(16) float s_al[16];             //     64 B
            alignas(16) float s_ksc4[32][8];        //  1,024 B
            alignas(16) float s_vsc4[32][8];        //  1,024 B
            alignas(16) int32_t s_blk[8];           //     32 B
            uint32_t s_m0;                          //      4 B
            uint32_t s_m1;                          //      4 B
            int32_t s_nb_tile;                      //      4 B
        } kv;                                       // 27,628 B
        alignas(16) float s_out[16][256];           // 16,384 B
    };
    static_assert(sizeof(QsaSparse2QSmem) <= 28672u, "QsaSparse2QSmem must fit 3 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaSparse2QSmem sm;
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

    const int32_t seq_len0 = base_pos + static_cast<int32_t>(step0) + 1;
    const int32_t seq_len1 = has_q1 ? (seq_len0 + 1) : 0;
    const int32_t max_valid_tok = has_q1 ? seq_len1 : seq_len0;
    if (max_valid_tok <= 0) return;

    const bool use_sp0 = (selected_cells_batch != nullptr && budget > 0 && seq_len0 > budget);
    const bool use_sp1 = (has_q1 && selected_cells_batch != nullptr && budget > 0 && seq_len1 > budget);
    const int32_t* sel0 = use_sp0 ? (selected_cells_batch + static_cast<size_t>(step0) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t* sel1 = use_sp1 ? (selected_cells_batch + static_cast<size_t>(step1) * static_cast<uint32_t>(budget)) : nullptr;

    const int32_t tail0 = seq_len0 & 3;
    const int32_t tail1 = has_q1 ? (seq_len1 & 3) : 0;
    const int32_t n_blk0 = use_sp0 ? ((budget - tail0) >> 2) : (seq_len0 >> 2);
    const int32_t n_blk1 = has_q1 ? (use_sp1 ? ((budget - tail1) >> 2) : (seq_len1 >> 2)) : 0;
    const int32_t tail_blk = (tail0 > 0) ? (seq_len0 & ~3) : ((tail1 > 0) ? (seq_len1 & ~3) : -1);

    // 0. Quantize 2x8 = 16 GQA Q heads to FP8-E4M3.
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

    constexpr float kAttnScale = 0.0625f;
    const float qsc0 = s_qsc[grp] * kAttnScale;
    const float qsc1 = s_qsc[8u + grp] * kAttnScale;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + t4 * 4u]);
        qa[ki][2] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
        qa[ki][3] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[8u + grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][4];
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

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o0[8][2];
    float o1[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o0[dt][0] = 0.0f;
        o0[dt][1] = 0.0f;
        o1[dt][0] = 0.0f;
        o1[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;
    uint32_t* vt_dst = &sm.kv.s_vt[d_w4][0];

    int32_t i0 = 0;
    int32_t i1 = 0;
    bool tail_pending = (tail_blk >= 0);

    // 1. Exact sorted-union 32-token tile loop (up to 8 unique 4-token blocks/tile + shared tail block).
    for (;;) {
        if (tid == 0u) {
            uint32_t m0 = 0u;
            uint32_t m1 = 0u;
            int32_t nb_tile = 0;
            while (nb_tile < 8 && (i0 < n_blk0 || i1 < n_blk1)) {
                const int32_t b0 = (i0 < n_blk0) ? (sel0 ? sel0[i0 * 4] : (i0 * 4)) : 0x7FFFFFFF;
                const int32_t b1 = (i1 < n_blk1) ? (sel1 ? sel1[i1 * 4] : (i1 * 4)) : 0x7FFFFFFF;
                const int32_t bm = (b0 < b1) ? b0 : b1;
                sm.kv.s_blk[nb_tile] = bm;
                if (b0 == bm) {
                    m0 |= (0xFu << (nb_tile * 4));
                    ++i0;
                }
                if (b1 == bm) {
                    m1 |= (0xFu << (nb_tile * 4));
                    ++i1;
                }
                if (tail_pending && bm == tail_blk) {
                    if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                    tail_pending = false;
                }
                ++nb_tile;
            }
            if (nb_tile < 8 && tail_pending) {
                sm.kv.s_blk[nb_tile] = tail_blk;
                if (tail0 > 0) m0 |= (((1u << tail0) - 1u) << (nb_tile * 4));
                if (tail1 > 0) m1 |= (((1u << tail1) - 1u) << (nb_tile * 4));
                tail_pending = false;
                ++nb_tile;
            }
            sm.kv.s_m0 = m0;
            sm.kv.s_m1 = m1;
            sm.kv.s_nb_tile = nb_tile;
        }
        __syncthreads();

        const int32_t nb_tile = sm.kv.s_nb_tile;
        if (nb_tile == 0) break;

#pragma unroll
        for (uint32_t step_b = 0u; step_b < 2u; ++step_b) {
            const uint32_t b_idx = d_grp + step_b * 4u;
            const int32_t t_base = static_cast<int32_t>(b_idx * 4u);
            if (static_cast<int32_t>(b_idx) < nb_tile) {
                const int32_t abs_base = sm.kv.s_blk[b_idx];
                const uint8_t* pg = (kv.pages != nullptr)
                                        ? kv_layer_page_ro(kv, static_cast<uint32_t>(abs_base) >> QsaKvView::kPageShift)
                                        : nullptr;
                uint32_t pv[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    const int32_t t = abs_base + j;
                    if (t < max_valid_tok) {
                        const uint8_t* k_row_ptr;
                        const uint16_t* ks_ptr;
                        const uint8_t* v_row_ptr;
                        const uint16_t* vs_ptr;
                        if (pg != nullptr) {
                            const size_t row_idx = static_cast<size_t>(static_cast<uint32_t>(t) & QsaKvView::kPageMask) * h_kv + kvh;
                            k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                            v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                        } else {
                            const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                            k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                            ks_ptr = k_scales + row_idx * 8u;
                            v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                            vs_ptr = v_scales + row_idx * 8u;
                        }
                        const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) =
                            make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                        pv[j] = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                            sm.kv.s_vsc4[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                        }
                    } else {
                        *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                        if (lane < 8u) {
                            sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                            sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                        }
                    }
                }
                qsa_store_vt_blk4(vt_dst, d_loc0, b_idx, pv[0], pv[1], pv[2], pv[3]);
            } else {
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    const int32_t t_loc = t_base + j;
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
                    if (lane < 8u) {
                        sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                        sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    vt_dst[(d_loc0 + j) * 8u + qsa_vt_col_swiz(d_loc0 + j, b_idx)] = 0u;
                }
            }
        }
        __syncthreads();

        // QK^T via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_k bank conflicts!).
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
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + 8u + t4 * 2u]));
                    const uint32_t qi = ki * 2u + sub;
                    mma_m16n8k16_f16(t0, t1, t2, t3, qa16[qi][0], qa16[qi][1], qa16[qi][2], qa16[qi][3], b0, b1);
                }
#endif
                const float ksc0 = sm.kv.s_ksc4[c0][g];
                const float ksc1 = sm.kv.s_ksc4[c1][g];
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
        __syncthreads();

        // Parallel online softmax with exact per-query membership bitmasks s_m0 / s_m1!
        if (d_grp < 2u) {
            const uint32_t q_slot = d_grp;
            const uint32_t row = q_slot * 8u + grp;
            const float qsc_w = (q_slot == 0u) ? qsc0 : qsc1;
            const uint32_t mq = (q_slot == 0u) ? sm.kv.s_m0 : sm.kv.s_m1;
            float sv[4][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][row][c0] + sm.kv.s_sp[1][row][c0] +
                                  sm.kv.s_sp[2][row][c0] + sm.kv.s_sp[3][row][c0]) * qsc_w;
                const float s1 = (sm.kv.s_sp[0][row][c1] + sm.kv.s_sp[1][row][c1] +
                                  sm.kv.s_sp[2][row][c1] + sm.kv.s_sp[3][row][c1]) * qsc_w;
                sv[nb][0] = ((mq >> c0) & 1u) ? s0 : -1e30f;
                sv[nb][1] = ((mq >> c1) & 1u) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && ((mq >> c0) & 1u)) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && ((mq >> c1) & 1u)) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][row][c0] = e0;
                sm.kv.s_sp[0][row][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[row] = alpha;
        }
        __syncthreads();

        // PV via full 16x8x32 FP8 Tensor Cores (both step0 and step1 simultaneously, 0-way s_vt bank conflicts!).
        const float alpha0 = sm.kv.s_al[grp];
        const float alpha1 = sm.kv.s_al[8u + grp];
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
                const float vsc0 = sm.kv.s_vsc4[k0 + j][g];
                const float vsc1 = sm.kv.s_vsc4[k1 + j][g];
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
                const uint32_t b0 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, t4)];
                const uint32_t b1 = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, 4u + t4)];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#else
            float pv0[2][4], pv1[2][4];
            float pmax0 = 0.0f, pmax1 = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                const float va0 = sm.kv.s_vsc4[ka + 0u][g];
                const float va1 = sm.kv.s_vsc4[ka + 1u][g];
                const float vb0 = sm.kv.s_vsc4[kb + 0u][g];
                const float vb1 = sm.kv.s_vsc4[kb + 1u][g];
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
                    const uint32_t w_lo = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + (t4 >> 1))];
                    const uint32_t w_hi = sm.kv.s_vt[d_grp][dv * 8u + qsa_vt_col_swiz(dv, sk * 4u + 2u + (t4 >> 1))];
                    const uint16_t h_lo = (t4 & 1u) ? static_cast<uint16_t>(w_lo >> 16) : static_cast<uint16_t>(w_lo & 0xFFFFu);
                    const uint16_t h_hi = (t4 & 1u) ? static_cast<uint16_t>(w_hi >> 16) : static_cast<uint16_t>(w_hi & 0xFFFFu);
                    const uint32_t b0 = fp8x2_to_f16x2_u32(h_lo);
                    const uint32_t b1 = fp8x2_to_f16x2_u32(h_hi);
                    mma_m16n8k16_f16(t0, t1, t2, t3, pa16[sk][0], pa16[sk][1], pa16[sk][2], pa16[sk][3], b0, b1);
                }
                o0[dt][0] = fmaf(t0, psc0, o0[dt][0] * alpha0);
                o0[dt][1] = fmaf(t1, psc0, o0[dt][1] * alpha0);
                o1[dt][0] = fmaf(t2, psc1, o1[dt][0] * alpha1);
                o1[dt][1] = fmaf(t3, psc1, o1[dt][1] * alpha1);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Direct fused normalization + sigmoid gate into out_all.
    if (d_grp < 2u && t4 == 0u) {
        s_inv_l[d_grp * 8u + grp] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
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
        const float* gate_ptr = q_full_all + (static_cast<size_t>(st) * h_q + h_abs) * 512u + 256u;
        float* dst = out_all + (static_cast<size_t>(st) * h_q + h_abs) * 256u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            dst[d] = sm.s_out[r][d] * sigmoidf(gate_ptr[d]);
        }
    }
}

// Prefill Sparse/Mixed INT4 Tensor-Core Attention + Direct Fused Sigmoid Gate!
// Eliminates split_scratch write+read (1.38 GB saved per 8.4K prompt) and reduce launch,
// removes V transpose local-memory spill, and runs at 4 CTAs/SM (__launch_bounds__(128, 4)).
// Grid: (h_kv, batch), Block: 128.
__global__ void __launch_bounds__(128, 4)
qsa_prefill_sparse_i4_tc_fused_kernel(const float* __restrict__ q_all,
                                      const int8_t* __restrict__ k_cache,
                                      const uint16_t* __restrict__ k_scales,
                                      const int8_t* __restrict__ v_cache,
                                      const uint16_t* __restrict__ v_scales,
                                      const float* __restrict__ q_full_all,
                                      float* __restrict__ out_all,
                                      int32_t base_pos,
                                      uint32_t h_q,
                                      uint32_t h_kv,
                                      const int32_t* __restrict__ selected_cells_batch,
                                      int32_t budget,
                                      QsaKvView kv) {
    union QsaSparseFusedSmem {
        alignas(16) uint8_t s_q_init[8][256];      //  2,048 B
        struct {
            alignas(16) uint8_t s_k[32][256];      //  8,192 B
            alignas(16) uint8_t s_vt[4][64][36];   //  9,216 B
            alignas(16) float s_sp[4][8][33];      //  4,224 B
            alignas(16) float s_al[8];             //     32 B
            alignas(16) float s_ksc4[32][8];       //  1,024 B
            alignas(16) float s_vsc4[32][8];       //  1,024 B
        } kv;                                      // 23,712 B
        alignas(16) float s_out[8][256];           //  8,192 B
    };
    static_assert(sizeof(QsaSparseFusedSmem) <= 24576u, "QsaSparseFusedSmem must fit 4 CTAs/SM in 99 KiB SMEM");
    __shared__ QsaSparseFusedSmem sm;
    __shared__ float s_qsc[8];
    __shared__ float s_inv_l[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;

    const int32_t seq_len = base_pos + static_cast<int32_t>(step) + 1;
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget))
                                    : nullptr;
    const int32_t total_tail = seq_len & 3;
    const int32_t n_toks = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;
    if (n_toks <= 0) return;

    // 0. Quantize all 8 GQA Q heads for this (step, kvh) to FP8-E4M3.
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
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
        *reinterpret_cast<uint2*>(&sm.s_q_init[h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float kAttnScale = 0.0625f;
    const float qsc = s_qsc[grp] * kAttnScale;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
    }
#endif
    __syncthreads();

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;

    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
#pragma unroll
        for (int32_t step_l = 0; step_l < 8; ++step_l) {
            const int32_t t_loc = static_cast<int32_t>(d_grp) + step_l * 4;
            if (t_loc < n_t) {
                const int32_t idx = off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx] : idx;
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                const uint32_t v0 = int4x4_to_fp8x4(pv & 0xFFFFu);
                const uint32_t v1 = int4x4_to_fp8x4(pv >> 16);
                sm.kv.s_vt[d_w4][d_loc0 + 0u][t_loc] = static_cast<uint8_t>(v0 & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 1u][t_loc] = static_cast<uint8_t>((v0 >> 8) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 2u][t_loc] = static_cast<uint8_t>((v0 >> 16) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 3u][t_loc] = static_cast<uint8_t>(v0 >> 24);
                sm.kv.s_vt[d_w4][d_loc0 + 4u][t_loc] = static_cast<uint8_t>(v1 & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 5u][t_loc] = static_cast<uint8_t>((v1 >> 8) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 6u][t_loc] = static_cast<uint8_t>((v1 >> 16) & 0xFFu);
                sm.kv.s_vt[d_w4][d_loc0 + 7u][t_loc] = static_cast<uint8_t>(v1 >> 24);
                if (lane < 8u) {
                    sm.kv.s_ksc4[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                    sm.kv.s_vsc4[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                }
                if (lane < 8u) {
                    sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                    sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        float ps[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8(t0, t1, d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki * 2u + sub][0], 0u, qa16[ki * 2u + sub][1], 0u, b0, b1);
                }
#endif
                ps[nb][0] = fmaf(t0, sm.kv.s_ksc4[c0][g], ps[nb][0]);
                ps[nb][1] = fmaf(t1, sm.kv.s_ksc4[c1][g], ps[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps[nb][1];
        }
        __syncthreads();

        if (d_grp == 0u) {
            float sv[4][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] +
                                  sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                const float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] +
                                  sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][grp][c0] = e0;
                sm.kv.s_sp[0][grp][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[grp] = alpha;
        }
        __syncthreads();

        const float alpha = sm.kv.s_al[grp];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0[4], p1[4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = sm.kv.s_sp[0][grp][k0 + j] * sm.kv.s_vsc4[k0 + j][g];
                p1[j] = sm.kv.s_sp[0][grp][k1 + j] * sm.kv.s_vsc4[k1 + j][g];
                pmax = fmaxf(pmax, fmaxf(p0[j], p1[j]));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[0] * inv_p, p0[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[2] * inv_p, p0[3] * inv_p)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[0] * inv_p, p1[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[2] * inv_p, p1[3] * inv_p)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][16u + t4 * 4u]);
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k32_fp8(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#else
            float pv_f[2][4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                pv_f[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_vsc4[ka + 0u][g];
                pv_f[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_vsc4[ka + 1u][g];
                pv_f[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_vsc4[kb + 0u][g];
                pv_f[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_vsc4[kb + 1u][g];
                pmax = fmaxf(pmax, fmaxf(fmaxf(pv_f[sk][0], pv_f[sk][1]), fmaxf(pv_f[sk][2], pv_f[sk][3])));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            uint32_t pa16[2][2];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv_f[sk][0] * inv_p, pv_f[sk][1] * inv_p);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv_f[sk][2] * inv_p, pv_f[sk][3] * inv_p);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t ka = sk * 16u + t4 * 2u;
                    const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_vt[d_grp][dv][ka]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_vt[d_grp][dv][kb]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, pa16[sk][0], 0u, pa16[sk][1], 0u, b0, b1);
                }
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#endif
        }
        __syncthreads();
    }

    if (d_grp == 0u && t4 == 0u) {
        s_inv_l[grp] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_inv_l[grp];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0] * inv_l;
        sm.s_out[grp][d0 + 1u] = o[dt][1] * inv_l;
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* gate_ptr = q_full_all + (static_cast<size_t>(step) * h_q + h_abs) * 512u + 256u;
        float* dst = out_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = j * 32u + lane;
            dst[d] = sm.s_out[h_loc][d] * sigmoidf(gate_ptr[d]);
        }
    }
}



}  // namespace

bool qsa_prep_qkv_rope_i8(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                          const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                          int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                          int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev, int32_t pos,
                          uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
                          float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                          int32_t rope_delta) {
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_prep_qkv_rope_i8_kernel<<<h_q + 2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, rope_delta);
    return check_launch("qsa_prep_qkv_rope_i8", err);
}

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
                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    // Stage 6B / Upgrade #5: Route single-token sparse decode through fast FP8-TC or tiled + radix-compact path!
    if (idx_heads <= 4u && idx_dim == 128u && pos + 1 > budget) {
        const uint32_t n_blocks = static_cast<uint32_t>(pos + 1) >> 2;
        return qsa_indexer_select_window(idx_q_raw_dev, idx_heads * idx_dim, idx_q_ln_dev, idx_pooled_k_dev,
                                         block_scores_dev, n_blocks + 16u, out_cells_dev, pos, 1u, budget,
                                         idx_heads, idx_dim, n_rot, eps, rope_theta, stream, err, kv, 0u,
                                         rope_delta, mrope_pos_3d_all_dev);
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

static uint32_t choose_qsa_tc_splits(uint32_t batch, uint32_t h_q, uint32_t max_cells, uint32_t split_scratch_floats) {
    const uint64_t per_split_floats = static_cast<uint64_t>(batch) * h_q * QsaKvView::kSplitStrideFloats;
    if (per_split_floats == 0ull || split_scratch_floats < per_split_floats) return 0u;
    const uint32_t max_fit = static_cast<uint32_t>(split_scratch_floats / per_split_floats);
    uint32_t want = 1u;
    if (batch == 1u) want = 26u;         // 52 CTAs = exact 2 CTAs/SM across 26 SMs
    else if (batch == 2u) want = 20u;    // 80 CTAs (~3 CTAs/SM)
    else if (batch <= 4u) want = 12u;    // 72..96 CTAs (<= 104, 1 wave at 4 CTAs/SM!)
    else if (batch <= 8u) want = 6u;     // 60..96 CTAs (<= 104, 1 wave at 4 CTAs/SM!)
    else if (batch <= 12u) want = 4u;    // 72..96 CTAs (1 wave!)
    else if (batch <= 16u) want = 3u;    // 78..96 CTAs (1 wave!)
    else want = 1u;                      // prefill already saturates 26 SMs
    const uint32_t useful = std::max<uint32_t>(1u, (max_cells + 31u) / 32u);
    const uint32_t capped = std::min<uint32_t>(std::min<uint32_t>(want, max_fit),
                                               std::min<uint32_t>(useful, 32u));
    return std::max<uint32_t>(1u, capped);
}

static void ensure_qsa_tc_smem_carveout(bool q4_kv) {
    static bool i4_set = false;
    static bool i8_set = false;
    if (q4_kv && !i4_set) {
        (void) cudaFuncSetAttribute(qsa_sparse_splitkv_i4_tc_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(qsa_prefill_dense_i4_tc_2q_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(qsa_prefill_sparse_i4_tc_2q_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(qsa_prefill_sparse_i4_tc_fused_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        i4_set = true;
    } else if (!q4_kv && !i8_set) {
        (void) cudaFuncSetAttribute(qsa_sparse_splitkv_i8_tc_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        i8_set = true;
    }
}

static bool is_sm61_qsa() {
    static const bool cached = []() -> bool {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
        return prop.major < 7;
    }();
    return cached;
}

bool qsa_gqa_decode_i8_gated(const float* q_dev, const int8_t* k_cache_i8_dev,
                             const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                             const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                             const int32_t* selected_cells_dev, float* out_dev, int32_t n_cells,
                             uint32_t h_q, uint32_t h_kv, uint32_t head_dim, void* stream, std::string& err,
                             QsaKvView kv, float* split_scratch_dev, uint32_t split_scratch_floats) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (!is_sm61_qsa() && split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u && n_cells > 0) {
        const uint32_t n_splits = choose_qsa_tc_splits(1u, h_q, static_cast<uint32_t>(n_cells), split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(h_q) * n_splits * QsaKvView::kSplitStrideFloats <= split_scratch_floats);
            ensure_qsa_tc_smem_carveout(kv.q4_kv);
            if (kv.q4_kv) {
                if (!pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel,
                                dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u)) {
                    return false;
                }
            } else {
                if (!pdl_launch("qsa_sparse_splitkv_i8_tc", err, qsa_sparse_splitkv_i8_tc_kernel,
                                dim3(h_kv, n_splits, 1u), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u)) {
                    return false;
                }
            }
            return pdl_launch("qsa_sparse_splitkv_reduce", err, qsa_sparse_splitkv_reduce_kernel,
                              dim3(h_q, 1u), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    qsa_gqa_decode_i8_gated_kernel<<<h_q, head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, selected_cells_dev, out_dev, n_cells, h_q, h_kv, head_dim, kv);
    return check_launch("qsa_gqa_decode_i8_gated", err);
}

bool qsa_prep_qkv_rope_i8_window(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                                 const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                                 int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                                 int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv,
                                 uint32_t head_dim, uint32_t n_rot, float eps, double rope_theta,
                                 void* stream, std::string& err, QsaKvView kv, uint32_t branch_split,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    return pdl_launch("qsa_prep_qkv_rope_i8_window", err, qsa_prep_qkv_rope_i8_window_kernel,
                      dim3(h_q + 2u * h_kv, batch), dim3(head_dim), 0, static_cast<cudaStream_t>(stream),
                      q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
                      k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                      base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, branch_split,
                      rope_delta, mrope_pos_3d_all_dev);
}

bool qsa_indexer_append_k_window(const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off,
                                 const float* idx_k_ln_dev, float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t idx_dim, uint32_t n_rot,
                                 float eps, double rope_theta, uint8_t* snap_base_dev,
                                 uint64_t snap_stride_bytes, uint64_t idx_tail_small_off_bytes,
                                 void* stream, std::string& err, QsaKvView kv,
                                 uint32_t branch_split, float* save_k_raw_dev,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    if (batch >= 16u && snap_base_dev == nullptr && save_k_raw_dev == nullptr && branch_split == 0u &&
        base_pos >= 0 && idx_dim == 128u) {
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
    return pdl_launch("qsa_indexer_append_k_window", err, qsa_indexer_append_k_window_kernel,
                      dim3(1u), dim3(idx_dim), 0, cs,
                      idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
                      base_pos, batch, idx_dim, n_rot, eps, theta_scale,
                      snap_base_dev, snap_stride_bytes, idx_tail_small_off_bytes, kv, branch_split, save_k_raw_dev,
                      rope_delta, mrope_pos_3d_all_dev);
}

bool qsa_compact_branch_b_kv(int8_t* k_cache_i8_dev,
                             uint16_t* k_scales_f16_dev,
                             int8_t* v_cache_i8_dev,
                             uint16_t* v_scales_f16_dev,
                             int32_t base_pos,
                             uint32_t branch_b_start,
                             uint32_t n_move,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv) {
    if (n_move == 0u || branch_b_start <= 1u) return true;
    qsa_compact_branch_b_kv_kernel<<<2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        base_pos, branch_b_start, n_move, h_kv, head_dim, kv);
    return check_launch("qsa_compact_branch_b_kv", err);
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
                               bool scores_full_batch) {
    if (batch == 0) return true;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    if (kv.idx_fp8) {
        EXTENSA_ASSERT(idx_heads >= 1u && idx_heads <= 4u && idx_dim == 128u && kv.pages != nullptr);
        if (scores_full_batch && batch > 8u) {
            const uint32_t n_groups = (batch + 7u) >> 3;
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch)) >> 2;
            const uint32_t target_splits = (n_groups >= 16u) ? 4u : 8u;
            const uint32_t n_splits =
                std::max<uint32_t>(1u, std::min<uint32_t>(target_splits, (max_blocks + 31u) >> 5));
            qsa_indexer_score_fp8tc_window_kernel<<<dim3(n_splits, n_groups), 256u, 0, cs>>>(
                idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev,
                block_scores_batch_dev, scores_stride, base_pos, 0u, batch, budget,
                idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                rope_delta, mrope_pos_3d_all_dev);
            if (!check_launch("qsa_indexer_score_fp8tc_window_2d", err)) return false;
            qsa_indexer_radix_compact_window_kernel<<<batch, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride, out_cells_batch_dev,
                base_pos, 0u, budget, branch_split);
            return check_launch("qsa_indexer_radix_compact_window_full", err);
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_splits =
                std::max<uint32_t>(1u, std::min<uint32_t>(QsaKvView::kIdxSplits, (max_blocks + 31u) >> 5));
            if (!pdl_launch("qsa_indexer_score_fp8tc_window", err, qsa_indexer_score_fp8tc_window_kernel,
                            dim3(n_splits), dim3(256u), 0, cs,
                            idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev,
                            block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                            idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                            rope_delta, mrope_pos_3d_all_dev)) {
                return false;
            }
            if (!pdl_launch("qsa_indexer_radix_compact_window", err, qsa_indexer_radix_compact_window_kernel,
                            dim3(b), dim3(256u), 0, cs,
                            block_scores_batch_dev, scores_stride,
                            out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                            base_pos, off, budget, branch_split)) {
                return false;
            }
        }
        return true;
    }
    if (batch <= 16u && idx_heads <= 4u && idx_dim == 128u) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_tiles = std::max<uint32_t>(1u, std::min<uint32_t>(128u, (max_blocks + 7u) >> 3));
            qsa_indexer_score_tiled_window_kernel<<<n_tiles, 256u, 0, cs>>>(
                idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev, idx_pooled_k_dev,
                block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                rope_delta, mrope_pos_3d_all_dev);
            if (!check_launch("qsa_indexer_score_tiled_window", err)) return false;
            qsa_indexer_radix_compact_window_kernel<<<b, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride,
                out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                base_pos, off, budget, branch_split);
            if (!check_launch("qsa_indexer_radix_compact_window", err)) return false;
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

bool qsa_gqa_decode_i8_gated_window(const float* q_dev, const int8_t* k_cache_i8_dev,
                                    const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                                    const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                                    float* out_dev, int32_t base_pos, uint32_t batch,
                                    uint32_t h_q, uint32_t h_kv, uint32_t head_dim,
                                    void* stream, std::string& err,
                                    const int32_t* selected_cells_batch, int32_t budget,
                                    QsaKvView kv,
                                    float* split_scratch_dev,
                                    uint32_t branch_split,
                                    uint32_t split_scratch_floats) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    // Prefill fast paths for INT4 KV: 2-query-per-CTA dense TC (100% M=16, 2x KV reuse) & fused sparse TC (zero split_scratch!).
    if (!is_sm61_qsa() && batch >= 16u && branch_split == 0u && kv.q4_kv && head_dim == 256u && h_q == 16u && h_kv == 2u) {
        ensure_qsa_tc_smem_carveout(true);
        const bool all_dense =
            (selected_cells_batch == nullptr) || (budget <= 0) ||
            (base_pos + static_cast<int32_t>(batch) <= budget);
        if (all_dense) {
            qsa_prefill_dense_i4_tc_2q_kernel<<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                q_full_dev, out_dev, base_pos, batch, h_q, h_kv, kv);
            return check_launch("qsa_prefill_dense_i4_tc_2q", err);
        }
        qsa_prefill_sparse_i4_tc_2q_kernel<<<dim3(h_kv, (batch + 1u) >> 1), 128u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, batch, h_q, h_kv, selected_cells_batch, budget, kv);
        return check_launch("qsa_prefill_sparse_i4_tc_2q", err);
    }
    if (!is_sm61_qsa() && split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u) {
        const uint32_t max_seq = static_cast<uint32_t>(std::max<int32_t>(1, base_pos + static_cast<int32_t>(batch)));
        const uint32_t max_cells = (selected_cells_batch != nullptr && budget > 0)
                                       ? std::min<uint32_t>(max_seq, static_cast<uint32_t>(budget))
                                       : max_seq;
        const uint32_t n_splits = choose_qsa_tc_splits(batch, h_q, max_cells, split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(batch) * h_q * n_splits * QsaKvView::kSplitStrideFloats <=
                           split_scratch_floats);
            ensure_qsa_tc_smem_carveout(kv.q4_kv);
            if (kv.q4_kv) {
                if (!pdl_launch("qsa_sparse_splitkv_i4_tc", err, qsa_sparse_splitkv_i4_tc_kernel,
                                dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split)) {
                    return false;
                }
            } else {
                if (!pdl_launch("qsa_sparse_splitkv_i8_tc", err, qsa_sparse_splitkv_i8_tc_kernel,
                                dim3(h_kv, n_splits, batch), dim3(128u), 0, cs,
                                q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                                split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split)) {
                    return false;
                }
            }
            return pdl_launch("qsa_sparse_splitkv_reduce", err, qsa_sparse_splitkv_reduce_kernel,
                              dim3(h_q, batch), dim3(head_dim), 0, cs,
                              split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
        }
    }
    if (kv.q4_kv) {
        qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
        return check_launch("qsa_gqa_decode_i8_gated_window", err);
    }
    const uint32_t gqa_ratio = (h_kv > 0u) ? (h_q / h_kv) : 0u;
    if (split_scratch_dev != nullptr && head_dim == 256u && (h_q & 3u) == 0u &&
        (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u && batch >= 2u && batch <= 8u && base_pos >= 256) {
        qsa_gqa_decode_i8_gated_q4_split2_kernel<<<dim3(h_q >> 2, batch, 2u), 256u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            split_scratch_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
        if (!check_launch("qsa_gqa_decode_i8_gated_q4_split2", err)) return false;
        qsa_gqa_decode_i8_gated_merge2_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            split_scratch_dev, q_full_dev, out_dev, h_q, head_dim);
        return check_launch("qsa_gqa_decode_i8_gated_merge2", err);
    }
    if (head_dim == 256u && (h_q & 3u) == 0u && (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u &&
        (batch >= 16u || (batch >= 2u && base_pos >= 256))) {
        qsa_gqa_decode_i8_gated_q4_window_kernel<<<dim3(h_q >> 2, batch), 256u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
        return check_launch("qsa_gqa_decode_i8_gated_q4_window", err);
    }
    qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
    return check_launch("qsa_gqa_decode_i8_gated_window", err);
}



}  // namespace extensa::models::qwen4_moe::kernels
