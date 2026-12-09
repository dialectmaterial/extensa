#include "gemv_common.cuh"

namespace extensa::ops {
using namespace detail;

namespace {

// Grid: (ceil(inter_size / 8), topk), Block: (32, 8) = 256 threads (8 rows per block).
// Caches x[hidden_size] in shared memory ONCE per block, loads 16B (2 groups = 32 FP4 weights) via uint4!
template <bool HasSoftcap>
__global__ void nvfp4_gate_up_swiglu_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                            const float* __restrict__ x,
                                            float* __restrict__ inter,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t gate_data_off,
                                            uint64_t gate_scale_off,
                                            uint64_t up_data_off,
                                            uint64_t up_scale_off,
                                            uint64_t meta_off,
                                            float gate_softcap = 0.0f,
                                            float up_softcap = 0.0f) {
    extern __shared__ float s_x[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const float4* x_g4 = reinterpret_cast<const float4*>(x);
    float4* x_s4 = reinterpret_cast<float4*>(s_x);
    const uint32_t n_f4 = hidden_size >> 2;
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        x_s4[i] = x_g4[i];
    }
    __syncthreads();

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= inter_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * num_groups;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * num_groups;
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((num_groups & 1u) == 0 && (num_groups >= 64u)) {
        // Coalesced 16-byte (uint4 = 2 groups = 32 weights) vector loads!
        const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
        const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
        const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
        const uint32_t num_pairs = num_groups >> 1;
        for (uint32_t p = lane; p < num_pairs; p += 32u) {
            const uint4 gv = g_v4[p];
            const uint4 uv = u_v4[p];
            const uint16_t gs = g_s2[p];
            const uint16_t us = u_s2[p];
            const float4* xp0 = x_s4 + p * 8u;
            const float4* xp1 = xp0 + 4u;
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.x, gv.y), static_cast<uint8_t>(gs & 0xFFu), xp0);
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.z, gv.w), static_cast<uint8_t>(gs >> 8), xp1);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.x, uv.y), static_cast<uint8_t>(us & 0xFFu), xp0);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.z, uv.w), static_cast<uint8_t>(us >> 8), xp1);
        }
    } else {
        const uint2* g_v2 = reinterpret_cast<const uint2*>(g_data);
        const uint2* u_v2 = reinterpret_cast<const uint2*>(u_data);
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const float4* xg = x_s4 + g * 4u;
            g_acc += nvfp4_group16_dot_hw(g_v2[g], g_scale[g], xg);
            u_acc += nvfp4_group16_dot_hw(u_v2[g], u_scale[g], xg);
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
        const float gv = g_acc * meta->gate_weight_scale2;
        const float uv = u_acc * meta->up_weight_scale2;
        if constexpr (HasSoftcap) {
            inter[static_cast<size_t>(k_idx) * inter_size + row] = gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
        } else {
            const float silu_g = gv / (1.0f + expf(-gv));
            inter[static_cast<size_t>(k_idx) * inter_size + row] = silu_g * uv;
        }
    }
}

// Grid: (ceil(hidden_size / 8), 1), Block: (32, 8) = 256 threads (8 output rows per block).
// Caches ALL topk * inter_size floats in shared memory ONCE per block (16 KB for topk=8, inter=512)!
__global__ void nvfp4_down_reduce_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ inter,
                                         float* __restrict__ out,
                                         uint32_t topk,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off) {
    extern __shared__ float s_inter[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t total_f4 = (topk * inter_size) >> 2;
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);
    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    for (uint32_t i = tid; i < total_f4; i += 256u) {
        sh_f4[i] = in_f4[i];
    }
    __shared__ const uint8_t* s_ptrs[16];
    __shared__ float s_wscale[16];
    if (tid < topk) {
        const uint8_t* sp = slot_ptrs[tid];
        s_ptrs[tid] = sp;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(sp + meta_off);
        s_wscale[tid] = meta->down_weight_scale2 * weights[tid];
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= hidden_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = inter_size >> 4;  // 512 / 16 = 32 -> 1 group per lane!
    const uint32_t row_data_bytes = inter_size >> 1;

    float total = 0.0f;
    for (uint32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const uint8_t* slot = s_ptrs[k_idx];
        const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
        const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * num_groups;
        const float4* h4 = sh_f4 + (static_cast<size_t>(k_idx) * inter_size >> 2);

        float acc = 0.0f;
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            acc += nvfp4_group16_dot_hw(d_v2[g], d_scale[g], h4 + g * 4u);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, s_wscale[k_idx], total);
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// Hardware FP8-E4M3x2 -> packed FP16x2 (sm_89+ / sm_120a) or branchless SWAR unpack (sm_86) for mma.sync.m16n8k16.f16.

template <bool HasSoftcap>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const uint16_t* __restrict__ x_f16,
                                    uint16_t* __restrict__ inter_f16,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t meta_off,
                                    const uint32_t* __restrict__ num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (321 GB/s on GDDR7!).
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const uint16_t* __restrict__ inter_f16,
                                       float* __restrict__ out,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       const uint32_t* __restrict__ num_unique_dev = nullptr) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + g) * inter_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Gate + Up + SwiGLU kernel:
// Reuses every NVFP4 weight load + FP4->FP16 unpack across 4 x 8 = 32 tokens (4x less GDDR7 traffic & unpack!)
template <bool HasSoftcap, bool OnlySmallCnt = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint16_t* __restrict__ x_f16,
                                        uint16_t* __restrict__ inter_f16,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    if constexpr (OnlySmallCnt) {
        if (cnt >= 32u) return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_up_out[32][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (x_f16 + static_cast<size_t>(s_tok[tg]) * hidden_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            // Unpack all 4 K=16 weight fragments ONCE and reuse across all 4 x 8-token slices!
            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                s_up_out[lr0][col0] = d[s][0] * sc2;
                s_up_out[lr0][col1] = d[s][1] * sc2;
                s_up_out[lr1][col0] = d[s][2] * sc2;
                s_up_out[lr1][col1] = d[s][3] * sc2;
            }
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                if (r0_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[s][0] * sc2, s_up_out[lr0][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[s][1] * sc2, s_up_out[lr0][col1]);
                }
                if (r1_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[s][2] * sc2, s_up_out[lr1][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[s][3] * sc2, s_up_out[lr1][col1]);
                }
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (4x less weight reads!).
template <bool OnlySmallCnt = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ out,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    if constexpr (OnlySmallCnt) {
        if (cnt >= 32u) return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + tg) * inter_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[s][0] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[s][2] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[s][3] * s_w[col1]);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Native Blackwell sm_100+/sm_120a W4A4 NVFP4 Tensor Core prefill MoE kernels
// -----------------------------------------------------------------------------
template <int TidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4_tidb(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (TidB == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else if constexpr (TidB == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 1};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else if constexpr (TidB == 2) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 2};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
    }
#else
    (void) d;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) sA; (void) sB;
    __trap();
#endif
}

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
    mma_m16n8k64_nvfp4_tidb<0>(d, a0, a1, a2, a3, b0, b1, sA, sB);
}

// Quantize one group of 16 floats (already scaled by inv_row_scale so |v| <= 1536) -> 8 packed NVFP4 bytes + 1 ue4m3 scale.
// Uses native Blackwell hardware cvt.rn.satfinite.e2m1x2.f32 (8 instructions for 16 floats!).
[[maybe_unused]] __device__ __forceinline__ void quantize_f32_group16_to_nvfp4_hw(const float* __restrict__ src16,
                                                                 float inv_row_scale,
                                                                 uint32_t* dst_u32_2,
                                                                 uint8_t& dst_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const float4 v0 = reinterpret_cast<const float4*>(src16)[0];
    const float4 v1 = reinterpret_cast<const float4*>(src16)[1];
    const float4 v2 = reinterpret_cast<const float4*>(src16)[2];
    const float4 v3 = reinterpret_cast<const float4*>(src16)[3];
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    const float gamax = amax * inv_row_scale;
    if (gamax == 0.0f) {
        dst_u32_2[0] = 0u;
        dst_u32_2[1] = 0u;
        dst_scale = 0u;
        return;
    }
    const __nv_fp8_e4m3 sc_q(fminf(gamax * (1.0f / 6.0f), 448.0f));
    const float sc = static_cast<float>(sc_q);
    const float inv = (sc > 0.0f) ? (inv_row_scale / sc) : 0.0f;
    dst_scale = sc_q.__x;
    const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.x * inv, v0.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.z * inv, v0.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.x * inv, v1.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.z * inv, v1.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b4 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.x * inv, v2.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b5 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.z * inv, v2.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b6 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.x * inv, v3.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b7 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.z * inv, v3.w * inv), __NV_E2M1, cudaRoundNearest));
    dst_u32_2[0] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
                 | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    dst_u32_2[1] = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 8)
                 | (static_cast<uint32_t>(b6) << 16) | (static_cast<uint32_t>(b7) << 24);
#else
    (void) src16;
    (void) inv_row_scale;
    dst_u32_2[0] = 0u;
    dst_u32_2[1] = 0u;
    dst_scale = 0u;
    __trap();
#endif
}

// Quantize [n_rows, cols] FP32 activations -> packed NVFP4 (data + UE4M3 group-16 scales + FP32 row_scale).
// 1 block of 128 threads per row (for cols=2048 -> 128 groups = 1 group/thread!).
__global__ void __launch_bounds__(128)
quantize_f32_rows_to_nvfp4_kernel(const float* __restrict__ src,
                                  uint8_t* __restrict__ dst_data,
                                  uint8_t* __restrict__ dst_scales,
                                  float* __restrict__ dst_row_scales,
                                  uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const float* row_src = src + static_cast<size_t>(row) * cols;

    float amax = 0.0f;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        const float4* p = reinterpret_cast<const float4*>(row_src + g * 16u);
        const float4 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    }
    __shared__ float s_max[4];
    amax = warp_max(amax);
    if ((tid & 31u) == 0u) s_max[tid >> 5] = amax;
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
    const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
    if (tid == 0u) dst_row_scales[row] = row_sc;

    uint32_t* row_dst_u32 = reinterpret_cast<uint32_t*>(dst_data + static_cast<size_t>(row) * (cols >> 1));
    uint8_t* row_dst_sc = dst_scales + static_cast<size_t>(row) * num_groups;
    for (uint32_t g = tid; g < num_groups; g += 128u) {
        uint8_t sc_b = 0u;
        quantize_f32_group16_to_nvfp4_hw(row_src + g * 16u, inv_row_sc, row_dst_u32 + g * 2u, sc_b);
        row_dst_sc[g] = sc_b;
    }
}

// Quantize [n_rows, cols] FP16 intermediate activations -> packed NVFP4 (4 warps = 4 rows/block for cols=512!).
__global__ void __launch_bounds__(128)
quantize_f16_rows_to_nvfp4_kernel(const uint16_t* __restrict__ src_f16,
                                  uint8_t* __restrict__ dst_data,
                                  uint8_t* __restrict__ dst_scales,
                                  float* __restrict__ dst_row_scales,
                                  uint32_t n_rows,
                                  uint32_t cols) {
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + wid;
    if (row >= n_rows) return;
    const uint32_t num_groups = cols >> 4;
    const uint16_t* row_src = src_f16 + static_cast<size_t>(row) * cols;

    float amax = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const uint4 v0 = reinterpret_cast<const uint4*>(row_src + g * 16u)[0];
        const uint4 v1 = reinterpret_cast<const uint4*>(row_src + g * 16u)[1];
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[j]));
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    const float row_amax = warp_max(amax);
    const float row_sc = (row_amax > 1e-30f) ? (row_amax * (1.0f / 1536.0f)) : 1.0f;
    const float inv_row_sc = (row_amax > 1e-30f) ? (1536.0f / row_amax) : 0.0f;
    if (lane == 0u) dst_row_scales[row] = row_sc;

    uint32_t* row_dst_u32 = reinterpret_cast<uint32_t*>(dst_data + static_cast<size_t>(row) * (cols >> 1));
    uint8_t* row_dst_sc = dst_scales + static_cast<size_t>(row) * num_groups;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const uint4 v0 = reinterpret_cast<const uint4*>(row_src + g * 16u)[0];
        const uint4 v1 = reinterpret_cast<const uint4*>(row_src + g * 16u)[1];
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        alignas(16) float buf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[j]));
            buf[j * 2] = f.x;
            buf[j * 2 + 1] = f.y;
        }
        uint8_t sc_b = 0u;
        quantize_f32_group16_to_nvfp4_hw(buf, inv_row_sc, row_dst_u32 + g * 2u, sc_b);
        row_dst_sc[g] = sc_b;
    }
}

// Native Blackwell sm_120a W4A4 FP4 Tensor Core Gate+Up+SwiGLU kernel for high-multiplicity prefill experts (cnt >= 32)!
// Zero FP4->FP16 weight unpacking, zero scale shuffles, 4x fewer MMA instructions & 4x less activation bandwidth!
template <bool HasSoftcap>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_fp4_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint8_t* __restrict__ x_fp4_data,
                                        const uint8_t* __restrict__ x_fp4_scales,
                                        const float* __restrict__ x_row_scales,
                                        uint16_t* __restrict__ inter_f16,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 32u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes);
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(slot + s_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(slot + s_off + static_cast<size_t>(r1_s) * num_groups);

    __shared__ uint32_t s_tok[32];
    __shared__ float s_x_rsc[32];
    __shared__ float s_up_out[32][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            const uint32_t tok = pair_tok[off + t0 + tid];
            s_tok[tid] = tok;
            s_x_rsc[tid] = x_row_scales[tok];
        }
        __syncthreads();

        const uint32_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                    x_fp4_data + static_cast<size_t>(s_tok[tg]) * row_data_bytes)
                              : nullptr;
        }
        const uint32_t tok_sc_idx = c * 8u + g;
        const uint32_t* xs_ptr = (tok_sc_idx < tc)
            ? reinterpret_cast<const uint32_t*>(x_fp4_scales + static_cast<size_t>(s_tok[tok_sc_idx]) * num_groups)
            : nullptr;

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t u32_off = (k0 >> 3) + c;
            const uint32_t k_sf4 = k0 >> 6;
            const uint32_t a0 = w_r0[u32_off];
            const uint32_t a1 = w_r1[u32_off];
            const uint32_t a2 = w_r0[u32_off + 4u];
            const uint32_t a3 = w_r1[u32_off + 4u];
            const uint32_t sA = (c == 0u) ? s_r0[k_sf4] : ((c == 1u) ? s_r1[k_sf4] : 0u);
            const uint32_t sB = xs_ptr ? xs_ptr[k_sf4] : 0u;

            {
                const uint32_t b0 = xg[0] ? xg[0][u32_off] : 0u;
                const uint32_t b1 = xg[0] ? xg[0][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<0>(d[0], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (8u < tc) {
                const uint32_t b0 = xg[1] ? xg[1][u32_off] : 0u;
                const uint32_t b1 = xg[1] ? xg[1][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<1>(d[1], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (16u < tc) {
                const uint32_t b0 = xg[2] ? xg[2][u32_off] : 0u;
                const uint32_t b1 = xg[2] ? xg[2][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<2>(d[2], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (24u < tc) {
                const uint32_t b0 = xg[3] ? xg[3][u32_off] : 0u;
                const uint32_t b1 = xg[3] ? xg[3][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<3>(d[3], a0, a1, a2, a3, b0, b1, sA, sB);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                const float rsc0 = (col0 < tc) ? (s_x_rsc[col0] * sc2) : 0.0f;
                const float rsc1 = (col1 < tc) ? (s_x_rsc[col1] * sc2) : 0.0f;
                s_up_out[lr0][col0] = d[s][0] * rsc0;
                s_up_out[lr0][col1] = d[s][1] * rsc1;
                s_up_out[lr1][col0] = d[s][2] * rsc0;
                s_up_out[lr1][col1] = d[s][3] * rsc1;
            }
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                const float rsc0 = (col0 < tc) ? (s_x_rsc[col0] * sc2) : 0.0f;
                const float rsc1 = (col1 < tc) ? (s_x_rsc[col1] * sc2) : 0.0f;
                if (r0_ok) {
                    if (col0 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] =
                            sw_f16(d[s][0] * rsc0, s_up_out[lr0][col0]);
                    }
                    if (col1 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] =
                            sw_f16(d[s][1] * rsc1, s_up_out[lr0][col1]);
                    }
                }
                if (r1_ok) {
                    if (col0 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] =
                            sw_f16(d[s][2] * rsc0, s_up_out[lr1][col0]);
                    }
                    if (col1 < tc) {
                        inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] =
                            sw_f16(d[s][3] * rsc1, s_up_out[lr1][col1]);
                    }
                }
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Native Blackwell sm_120a W4A4 FP4 Tensor Core Down + Atomic Accumulate kernel for cnt >= 32!
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_fp4_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint8_t* __restrict__ inter_fp4_data,
                                           const uint8_t* __restrict__ inter_fp4_scales,
                                           const float* __restrict__ inter_row_scales,
                                           float* __restrict__ out,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt < 32u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes);
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(slot + down_scale_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(slot + down_scale_off + static_cast<size_t>(r1_s) * num_groups);

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p] * d_sc2 * inter_row_scales[p];
        }
        __syncthreads();

        const uint32_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                    inter_fp4_data + static_cast<size_t>(off + t0 + tg) * row_data_bytes)
                              : nullptr;
        }
        const uint32_t tok_sc_idx = c * 8u + g;
        const uint32_t* xs_ptr = (tok_sc_idx < tc)
            ? reinterpret_cast<const uint32_t*>(
                  inter_fp4_scales + static_cast<size_t>(off + t0 + tok_sc_idx) * num_groups)
            : nullptr;

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t u32_off = (k0 >> 3) + c;
            const uint32_t k_sf4 = k0 >> 6;
            const uint32_t a0 = w_r0[u32_off];
            const uint32_t a1 = w_r1[u32_off];
            const uint32_t a2 = w_r0[u32_off + 4u];
            const uint32_t a3 = w_r1[u32_off + 4u];
            const uint32_t sA = (c == 0u) ? s_r0[k_sf4] : ((c == 1u) ? s_r1[k_sf4] : 0u);
            const uint32_t sB = xs_ptr ? xs_ptr[k_sf4] : 0u;

            {
                const uint32_t b0 = xg[0] ? xg[0][u32_off] : 0u;
                const uint32_t b1 = xg[0] ? xg[0][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<0>(d[0], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (8u < tc) {
                const uint32_t b0 = xg[1] ? xg[1][u32_off] : 0u;
                const uint32_t b1 = xg[1] ? xg[1][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<1>(d[1], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (16u < tc) {
                const uint32_t b0 = xg[2] ? xg[2][u32_off] : 0u;
                const uint32_t b1 = xg[2] ? xg[2][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<2>(d[2], a0, a1, a2, a3, b0, b1, sA, sB);
            }
            if (24u < tc) {
                const uint32_t b0 = xg[3] ? xg[3][u32_off] : 0u;
                const uint32_t b1 = xg[3] ? xg[3][u32_off + 4u] : 0u;
                mma_m16n8k64_nvfp4_tidb<3>(d[3], a0, a1, a2, a3, b0, b1, sA, sB);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[s][0] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[s][2] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[s][3] * s_w[col1]);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Gate + Up + SwiGLU kernel!
template <bool HasSoftcap>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                const uint32_t* __restrict__ unique_off,
                                const uint32_t* __restrict__ unique_cnt,
                                const uint32_t* __restrict__ pair_tok,
                                const float* __restrict__ x,
                                float* __restrict__ inter,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t meta_off,
                                float gate_softcap = 0.0f,
                                float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(x[static_cast<size_t>(s_tok[b]) * hidden_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto swiglu_val = [&](float gv, float uv) -> float {
                if constexpr (HasSoftcap) {
                    return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                } else {
                    return (gv / (1.0f + expf(-gv))) * uv;
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = swiglu_val(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = swiglu_val(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = swiglu_val(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = swiglu_val(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Down + Atomic Accumulate kernel!
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                   const uint32_t* __restrict__ unique_off,
                                   const uint32_t* __restrict__ unique_cnt,
                                   const uint32_t* __restrict__ pair_tok,
                                   const float* __restrict__ pair_w,
                                   const float* __restrict__ inter,
                                   float* __restrict__ out,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(inter[static_cast<size_t>(off + t0 + b) * inter_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        __syncthreads();
    }
}

// Grouped NVFP4 gate/up + SwiGLU kernel:
// Grid: (ceil(inter_size / 8), num_unique), Block: (32, 8).
// Reads gate+up NVFP4 weights ONCE per tile of up to 4 tokens routed to the same expert!
template <bool HasSoftcap>
__global__ void nvfp4_grouped_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                             const uint32_t* __restrict__ unique_off,
                                             const uint32_t* __restrict__ unique_cnt,
                                             const uint32_t* __restrict__ pair_tok,
                                             const float* __restrict__ x,
                                             float* __restrict__ inter,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap = 0.0f,
                                             float up_softcap = 0.0f) {
    extern __shared__ float s_x[];  // 4 * hidden_size floats (32 KB for H=2048)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = hidden_size >> 2;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;

    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * num_groups;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * num_groups;

    const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
    const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
    const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
    const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
    const uint32_t num_pairs = num_groups >> 1;

    float4* s_x4 = reinterpret_cast<float4*>(s_x);
    const float4* x_g4 = reinterpret_cast<const float4*>(x);

    for (uint32_t t0 = 0; t0 < cnt; t0 += 4u) {
        const uint32_t tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        for (uint32_t j = 0; j < tc; ++j) {
            const uint32_t tok = pair_tok[off + t0 + j];
            const float4* src = x_g4 + static_cast<size_t>(tok) * n_f4;
            float4* dst = s_x4 + static_cast<size_t>(j) * n_f4;
            for (uint32_t i = tid; i < n_f4; i += 256u) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        if (row < inter_size) {
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t p = lane; p < num_pairs; p += 32u) {
                const uint4 gv = g_v4[p];
                const uint4 uv = u_v4[p];
                const uint16_t gs = g_s2[p];
                const uint16_t us = u_s2[p];
                const uint2 g0 = make_uint2(gv.x, gv.y);
                const uint2 g1 = make_uint2(gv.z, gv.w);
                const uint2 u0 = make_uint2(uv.x, uv.y);
                const uint2 u1 = make_uint2(uv.z, uv.w);
                const uint8_t gs0 = static_cast<uint8_t>(gs & 0xFFu);
                const uint8_t gs1 = static_cast<uint8_t>(gs >> 8);
                const uint8_t us0 = static_cast<uint8_t>(us & 0xFFu);
                const uint8_t us1 = static_cast<uint8_t>(us >> 8);

                for (uint32_t j = 0; j < tc; ++j) {
                    const float4* xp0 = s_x4 + static_cast<size_t>(j) * n_f4 + p * 8u;
                    const float4* xp1 = xp0 + 4u;
                    g_acc[j] += nvfp4_group16_dot_hw(g0, gs0, xp0);
                    g_acc[j] += nvfp4_group16_dot_hw(g1, gs1, xp1);
                    u_acc[j] += nvfp4_group16_dot_hw(u0, us0, xp0);
                    u_acc[j] += nvfp4_group16_dot_hw(u1, us1, xp1);
                }
            }

            for (uint32_t j = 0; j < tc; ++j) {
                const float gsum = warp_sum(g_acc[j]);
                const float usum = warp_sum(u_acc[j]);
                if (lane == 0) {
                    const float gv = gsum * g_sc2;
                    const float uv = usum * u_sc2;
                    if constexpr (HasSoftcap) {
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] =
                            gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                    } else {
                        const float silu_g = gv / (1.0f + expf(-gv));
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] = silu_g * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Grouped NVFP4 down projection + atomic accumulate into out[tok, row]:
// Grid: (ceil(hidden_size / 8), num_unique), Block: (32, 8).
// Reads down NVFP4 weights ONCE per tile of up to 8 tokens routed to the same expert!
__global__ void nvfp4_grouped_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                                const uint32_t* __restrict__ unique_off,
                                                const uint32_t* __restrict__ unique_cnt,
                                                const uint32_t* __restrict__ pair_tok,
                                                const float* __restrict__ pair_w,
                                                const float* __restrict__ inter,
                                                float* __restrict__ out,
                                                uint32_t hidden_size,
                                                uint32_t inter_size,
                                                uint64_t down_data_off,
                                                uint64_t down_scale_off,
                                                uint64_t meta_off) {
    extern __shared__ float s_inter[];  // 8 * inter_size floats (16 KB for inter=512)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = inter_size >> 2;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
    const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * num_groups;

    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        const uint32_t total_f4 = tc * n_f4;
        const float4* src_base = in_f4 + static_cast<size_t>(off + t0) * n_f4;
        for (uint32_t i = tid; i < total_f4; i += 256u) {
            sh_f4[i] = src_base[i];
        }
        __syncthreads();

        if (row < hidden_size) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint2 dv = d_v2[g];
                const uint8_t ds = d_scale[g];
                for (uint32_t j = 0; j < tc; ++j) {
                    acc[j] += nvfp4_group16_dot_hw(dv, ds, sh_f4 + static_cast<size_t>(j) * n_f4 + g * 4u);
                }
            }
            for (uint32_t j = 0; j < tc; ++j) {
                const float sum = warp_sum(acc[j]);
                if (lane == 0) {
                    atomicAdd(&out[static_cast<size_t>(s_tok[j]) * hidden_size + row], sum * s_w[j]);
                }
            }
        }
        __syncthreads();
    }
}


// -----------------------------------------------------------------------------
// NVFP4 Four-over-Six dense GEMV & Blackwell FP16 Tensor Core batched GEMV
// -----------------------------------------------------------------------------
__global__ void gemv_nvfp4_warp_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ g_scales,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const uint2* w_v2 = reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(row) * (cols >> 1));
    const uint8_t* gs = g_scales + static_cast<size_t>(row) * num_groups;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        acc += nvfp4_group16_dot_hw(w_v2[g], gs[g], x4 + g * 4u);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * r_scales[row];
    }
}

// Blackwell W4A16 FP16 Tensor Core batched NVFP4 GEMM (exact FP16 activations + Four-over-Six NVFP4 weights!).
// Uses coalesced 16B (4x uint32) scale prefetch across 4 K-tiles + native cvt.rn.f16x2.e2m1x2 -> ~6% RMSE (2x cleaner than W4A4!).
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_large_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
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

    const uint32_t warp_row0 = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = warp_row0 + g;
    const uint32_t r1 = warp_row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t stage = 0;

    uint32_t sc0_pack = 0u, sc1_pack = 0u;
    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        const uint32_t sub = (k0 >> 6) & 3u;
        if (sub == 0u) {
            const uint32_t gbase = k0 >> 4;
            const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
            sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
            sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
        }
        for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t j = idx & 63u;
            s_x[stage][b][j] = (b < batch) ? f32_to_f16_clamped(x[static_cast<size_t>(b) * cols + k0 + j]) : 0u;
        }
        __syncthreads();

        const uint32_t src_lane = (g << 2) | sub;
        const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
        const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
        stage ^= 1u;
    }

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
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

__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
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

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
    };

    if ((cols & 255u) == 0u) {
        // Coalesced 16B scale prefetch: 4 lanes c=0..3 load 16 contiguous group scales once per 256 cols!
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
            const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
                const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
                run_k64(k0 + sub * 64u, s0_word, s1_word);
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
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

// Fused NVFP4 (4/6) Gate + Up + SwiGLU TC GEMV (1 <= batch <= 8, 16 rows/block, 4-warp Split-K, coalesced 16B scales):
// Reads x ONCE for both gate and up, eliminates 2 extra launches & 384 KB intermediate R/W per DFlash2 MLP layer!
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_gate_up_swiglu_kernel(const uint8_t* __restrict__ g_data,
                                    const uint8_t* __restrict__ g_gscales,
                                    const float* __restrict__ g_rscales,
                                    const uint8_t* __restrict__ u_data,
                                    const uint8_t* __restrict__ u_gscales,
                                    const float* __restrict__ u_rscales,
                                    const float* __restrict__ x,
                                    float* __restrict__ out,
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

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* gw_r0 = g_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* gw_r1 = g_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* gs_r0 = g_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* gs_r1 = g_gscales + static_cast<size_t>(r1_s) * num_groups;
    const uint8_t* uw_r0 = u_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* uw_r1 = u_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* us_r0 = u_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* us_r1 = u_gscales + static_cast<size_t>(r1_s) * num_groups;

    float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t gs0_w, uint32_t gs1_w, uint32_t us0_w, uint32_t us1_w) {
        const uint32_t grp = (k0 >> 4) + c;
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        {
            const uint2 u0 = reinterpret_cast<const uint2*>(gw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(gw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
        {
            const uint2 u0 = reinterpret_cast<const uint2*>(uw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(uw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
    };

    if ((cols & 255u) == 0u) {
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t gs0_c = reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4))[c];
            const uint32_t gs1_c = reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4))[c];
            const uint32_t us0_c = reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4))[c];
            const uint32_t us1_c = reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                run_k64(k0 + sub * 64u,
                        __shfl_sync(0xffffffffu, gs0_c, src_lane),
                        __shfl_sync(0xffffffffu, gs1_c, src_lane),
                        __shfl_sync(0xffffffffu, us0_c, src_lane),
                        __shfl_sync(0xffffffffu, us1_c, src_lane));
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            run_k64(k0,
                    *reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4)));
        }
    }

    __shared__ float s_g[4][16][8];
    __shared__ float s_u[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_g[warp][g][col0] = dg[0];
    s_g[warp][g][col1] = dg[1];
    s_g[warp][g + 8u][col0] = dg[2];
    s_g[warp][g + 8u][col1] = dg[3];
    s_u[warp][g][col0] = du[0];
    s_u[warp][g][col1] = du[1];
    s_u[warp][g + 8u][col0] = du[2];
    s_u[warp][g + 8u][col1] = du[3];
    __syncthreads();

    if (warp == 0) {
        auto swiglu_val = [](float gv, float uv) -> float {
            return (gv / (1.0f + expf(-gv))) * uv;
        };
        if (r0_ok) {
            const float gsc = g_rscales[r0];
            const float usc = u_rscales[r0];
            if (col0 < batch) {
                const float gv = (s_g[0][g][col0] + s_g[1][g][col0] + s_g[2][g][col0] + s_g[3][g][col0]) * gsc;
                const float uv = (s_u[0][g][col0] + s_u[1][g][col0] + s_u[2][g][col0] + s_u[3][g][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r0] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g][col1] + s_g[1][g][col1] + s_g[2][g][col1] + s_g[3][g][col1]) * gsc;
                const float uv = (s_u[0][g][col1] + s_u[1][g][col1] + s_u[2][g][col1] + s_u[3][g][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r0] = swiglu_val(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = g_rscales[r1];
            const float usc = u_rscales[r1];
            if (col0 < batch) {
                const float gv = (s_g[0][g + 8u][col0] + s_g[1][g + 8u][col0] + s_g[2][g + 8u][col0] + s_g[3][g + 8u][col0]) * gsc;
                const float uv = (s_u[0][g + 8u][col0] + s_u[1][g + 8u][col0] + s_u[2][g + 8u][col0] + s_u[3][g + 8u][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r1] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g + 8u][col1] + s_g[1][g + 8u][col1] + s_g[2][g + 8u][col1] + s_g[3][g + 8u][col1]) * gsc;
                const float uv = (s_u[0][g + 8u][col1] + s_u[1][g + 8u][col1] + s_u[2][g + 8u][col1] + s_u[3][g + 8u][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r1] = swiglu_val(gv, uv);
            }
        }
    }
    ::extensa::pdl_trigger();
}



}  // namespace

bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err,
                        float gate_softcap,
                        float up_softcap) {
    if (topk == 0) return true;
    if ((hidden_size & 15u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_topk requires hidden/inter % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, topk);
    const size_t smem_gu = static_cast<size_t>(hidden_size) * sizeof(float);
    if (gate_softcap > 0.0f || up_softcap > 0.0f) {
        nvfp4_gate_up_swiglu_kernel<true><<<grid_gu, block, smem_gu, cs>>>(
            slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            gate_softcap, up_softcap);
    } else {
        nvfp4_gate_up_swiglu_kernel<false><<<grid_gu, block, smem_gu, cs>>>(
            slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_gate_up_swiglu launch: ") + cudaGetErrorString(e);
        return false;
    }
    const dim3 grid_d((hidden_size + 7u) / 8u);
    const size_t smem_d = static_cast<size_t>(topk) * inter_size * sizeof(float);
    nvfp4_down_reduce_kernel<<<grid_d, block, smem_d, cs>>>(
        slot_ptrs_dev, weights_dev, inter_dev, out_dev, topk, hidden_size, inter_size,
        down_data_off, down_scale_off, meta_off);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_down_reduce launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool prefill_fp4_tc_enabled() {
#if !EXTENSA_HAVE_CUDA_FP4
    return false;
#else
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP4_TC"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
    }
    static int s_is_blackwell = -1;
    if (s_is_blackwell < 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            s_is_blackwell = (prop.major >= 10) ? 1 : 0;
        } else {
            s_is_blackwell = 0;
        }
    }
    return s_is_blackwell == 1;
#endif
}

bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
                                 const uint32_t* unique_off_dev,
                                 const uint32_t* unique_cnt_dev,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok_dev,
                                 const float* pair_w_dev,
                                 const float* x_dev,
                                 float* inter_dev,
                                 float* out_dev,
                                 uint32_t batch,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t down_data_off,
                                 uint64_t down_scale_off,
                                 uint64_t meta_off,
                                 void* stream,
                                 std::string& err,
                                 bool zero_out,
                                 uint16_t* x_f16_dev,
                                 bool x_f16_ready,
                                 const uint32_t* num_unique_dev,
                                 float gate_softcap,
                                 float up_softcap,
                                 uint8_t* x_fp4_scratch_dev,
                                 bool x_fp4_ready,
                                 uint8_t* inter_fp4_scratch_dev,
                                 uint32_t wave_total_pairs,
                                 bool wave_has_small_cnt,
                                 bool force_fp4_tc) {
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaSuccess;
    if (zero_out) {
        e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (num_unique == 0 || batch == 0) return true;
    if ((hidden_size & 31u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_batch_grouped requires hidden % 32 == 0 and inter % 16 == 0";
        return false;
    }
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);

    if ((hidden_size & 63u) == 0 && (inter_size & 63u) == 0) {
        const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
        const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
        if (x_f16_dev != nullptr) {
            auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);
            const bool use_fp4_tc =
                (x_fp4_scratch_dev != nullptr && inter_fp4_scratch_dev != nullptr && wave_total_pairs > 0u) &&
                (force_fp4_tc || (batch >= 1024u && prefill_fp4_tc_enabled()));
            if (use_fp4_tc) {
                // Native Blackwell sm_120a W4A4 FP4 Tensor Core path for high-multiplicity prefill experts (cnt >= 32),
                // falling back seamlessly to lossless W4A16 for any cnt < 32 experts in the same wave!
                const uint64_t x_data_b = (static_cast<uint64_t>(batch) * (hidden_size >> 1) + 255ull) & ~255ull;
                const uint64_t x_sc_b = (static_cast<uint64_t>(batch) * (hidden_size >> 4) + 255ull) & ~255ull;
                uint8_t* x_fp4_data = x_fp4_scratch_dev;
                uint8_t* x_fp4_sc = x_fp4_scratch_dev + x_data_b;
                auto* x_fp4_rsc = reinterpret_cast<float*>(x_fp4_scratch_dev + x_data_b + x_sc_b);
                if (!x_fp4_ready) {
                    quantize_f32_rows_to_nvfp4_kernel<<<batch, 128u, 0, cs>>>(
                        x_dev, x_fp4_data, x_fp4_sc, x_fp4_rsc, hidden_size);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("quantize_f32_rows_to_nvfp4 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                }
                if (wave_has_small_cnt && !x_f16_ready) {
                    const uint32_t total_x = batch * hidden_size;
                    launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
                }

                // 1. Gate + Up + SwiGLU: W4A4 FP4 TC for cnt >= 32, W4A16 for cnt < 32 (if any)
                if (has_softcap) {
                    nvfp4_grouped_gate_up_fp4_tc_n32_kernel<true><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_fp4_data, x_fp4_sc, x_fp4_rsc, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                        gate_softcap, up_softcap);
                } else {
                    nvfp4_grouped_gate_up_fp4_tc_n32_kernel<false><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_fp4_data, x_fp4_sc, x_fp4_rsc, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_gate_up_fp4_tc_n32 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                if (wave_has_small_cnt) {
                    if (has_softcap) {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, true><<<grid_gu, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                            gate_softcap, up_softcap);
                    } else {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, true><<<grid_gu, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                    }
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_f16_tc_n32(small) launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                }

                // 2. Quantize wave intermediate activations [wave_total_pairs, inter_size] FP16 -> NVFP4
                const uint64_t i_data_b = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
                const uint64_t i_sc_b = (static_cast<uint64_t>(wave_total_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
                uint8_t* inter_fp4_data = inter_fp4_scratch_dev;
                uint8_t* inter_fp4_sc = inter_fp4_scratch_dev + i_data_b;
                auto* inter_fp4_rsc = reinterpret_cast<float*>(inter_fp4_scratch_dev + i_data_b + i_sc_b);
                quantize_f16_rows_to_nvfp4_kernel<<<(wave_total_pairs + 3u) / 4u, 128u, 0, cs>>>(
                    inter_f16, inter_fp4_data, inter_fp4_sc, inter_fp4_rsc, wave_total_pairs, inter_size);
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("quantize_f16_rows_to_nvfp4 launch: ") + cudaGetErrorString(e);
                    return false;
                }

                // 3. Down + Atomic Accumulate: W4A4 FP4 TC for cnt >= 32, W4A16 for cnt < 32 (if any)
                nvfp4_grouped_down_accum_fp4_tc_n32_kernel<<<grid_d, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                    inter_fp4_data, inter_fp4_sc, inter_fp4_rsc, out_dev, hidden_size, inter_size,
                    down_data_off, down_scale_off, meta_off);
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_down_accum_fp4_tc_n32 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                if (wave_has_small_cnt) {
                    nvfp4_grouped_down_accum_f16_tc_n32_kernel<true><<<grid_d, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                        inter_f16, out_dev, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_down_accum_f16_tc_n32(small) launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                }
                return true;
            }

            // Zero-barrier Direct-FP16 Blackwell TC path (~275+ GB/s, 87% GDDR7 roof!)
            if (!x_f16_ready) {
                const uint32_t total_x = batch * hidden_size;
                launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
            }
            if (batch >= 64u) {
                // Prefill N=32 path: 4x fewer GDDR7 weight reads & FP4 unpacks per expert!
                if (has_softcap) {
                    nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, false><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                        gate_softcap, up_softcap);
                } else {
                    nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, false><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_gate_up_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                nvfp4_grouped_down_accum_f16_tc_n32_kernel<false><<<grid_d, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                    inter_f16, out_dev, hidden_size, inter_size,
                    down_data_off, down_scale_off, meta_off);
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_down_accum_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
            }
            if (has_softcap) {
                nvfp4_grouped_gate_up_f16_tc_kernel<true><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_f16_dev, inter_f16, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                    gate_softcap, up_softcap);
            } else {
                nvfp4_grouped_gate_up_f16_tc_kernel<false><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_f16_dev, inter_f16, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_gate_up_f16_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            nvfp4_grouped_down_accum_f16_tc_kernel<<<grid_d, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_f16, out_dev, hidden_size, inter_size,
                down_data_off, down_scale_off, meta_off, num_unique_dev);
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_down_accum_f16_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
        }
        // Fallback TC path (when no x_f16 scratch is provided)
        if (has_softcap) {
            nvfp4_grouped_gate_up_tc_kernel<true><<<grid_gu, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_tc_kernel<false><<<grid_gu, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_gate_up_tc launch: ") + cudaGetErrorString(e);
            return false;
        }
        nvfp4_grouped_down_accum_tc_kernel<<<grid_d, 128u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_dev, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_accum_tc launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, num_unique);
    const size_t smem_gu = 4ull * hidden_size * sizeof(float);  // 32 KB for H=2048
    if (has_softcap) {
        nvfp4_grouped_gate_up_kernel<true><<<grid_gu, block, smem_gu, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            gate_softcap, up_softcap);
    } else {
        nvfp4_grouped_gate_up_kernel<false><<<grid_gu, block, smem_gu, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_gate_up launch: ") + cudaGetErrorString(e);
        return false;
    }

    const dim3 grid_d((hidden_size + 7u) / 8u, num_unique);
    const size_t smem_d = 8ull * inter_size * sizeof(float);  // 16 KB for inter=512
    nvfp4_grouped_down_accum_kernel<<<grid_d, block, smem_d, cs>>>(
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
        inter_dev, out_dev, hidden_size, inter_size,
        down_data_off, down_scale_off, meta_off);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_down_accum launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemv_nvfp4 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_nvfp4_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.group_scales, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_nvfp4(w, x_dev, y_dev, stream, err);
    if ((w.cols & 63u) != 0) {
        err = "gemv_nvfp4_batch requires cols % 64 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_nvfp4(w, xb, yb, stream, err)) return false;
        } else if (w.rows <= 8192u && w.cols >= 256u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_nvfp4_batch", err, gemv_nvfp4_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_nvfp4_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_nvfp4_batch launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        off += b;
    }
    return true;
}

bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err) {
    if (batch == 0) return true;
    if (gate_w.rows != up_w.rows || gate_w.cols != up_w.cols) {
        err = "gemv_nvfp4_gate_up_swiglu_batch shape mismatch";
        return false;
    }
    if ((gate_w.cols & 63u) != 0) {
        err = "gemv_nvfp4_gate_up_swiglu_batch requires cols % 64 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = (gate_w.rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * gate_w.cols;
        float* ob = out_dev + static_cast<size_t>(off) * gate_w.rows;
        if (!::extensa::pdl_launch("gemv_nvfp4_gate_up_swiglu_batch", err, gemv_nvfp4_tc_gate_up_swiglu_kernel,
                                   dim3(grid), dim3(128u), 0, cs,
                                   gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                   up_w.data, up_w.group_scales, up_w.row_scales,
                                   xb, ob, b, gate_w.rows, gate_w.cols)) {
            return false;
        }
        off += b;
    }
    return true;
}


}  // namespace extensa::ops
