#pragma once

// Track D3 / v0.8: Chunk-64 Schur-TC + 5-Barrier Zero-Spill GDN WY V4 Prefill
// (strict 2-pass prep + scan; header-only for zero-conflict merge).
//
// Architecture tuned specifically for 26-SM RTX 5060 (sm_120a, 32 MiB L2, 5.00 MiB scratch cap):
//   1. Single-Launch Compact Lower-Triangular Records (`GdnWyV4ChunkRec`, 9,600 B / 64-tok chunk):
//      - Packs only lower-triangular T and P (align4: 4,352 B each, eliminating upper-tri zeros).
//      - Total scratch for T=1024, h_v=32, h_k=16 is 4.81 MiB <= 5.00 MiB (fits existing
//        engine_prefill d_wy_scratch_super buffer in ONE single launch with ZERO striping /
//        ZERO state reload! For T > 1024, loops in 1024-token stripes capping scratch at 4.81 MiB).
//   2. Pass 1 (`gdn_wy_prep_v4_kernel`, Grid (chunks, h_k), Block 256, 46.3 KiB SMEM -> 2 CTAs/SM):
//      - Fuses Q/K L2-norm + warp-parallel G/beta prefix sums for both value heads simultaneously.
//      - Computes lower-tri QK and KK ONCE per key head via FP16 TC MMA (FP32 acc).
//      - Packs normalized P = exp(G_r - G_c)*(q_r.k_c) (|P| <= 1, zero scale pass!) directly from regs.
//      - Solves 64x64 T = (I + L)^-1 via 4-warp parallel Block-2x2 Schur complement:
//        warps 0..3 solve all four 32x32 diagonal blocks (gh=0/1 T00 & T11) concurrently in pure FP32,
//        then all 8 warps compute off-diagonal T10 = -T11 @ (A10 @ T00) via FP16 TC MMA (FP32 acc)!
//   3. Pass 2 (`gdn_wy_scan_v4_kernel`): 32-value tiles on smaller GPUs;
//      16-value tiles on devices with at least 128 SMs.
//      - EXACT 5 barriers per 64 tokens (HALF of Chunk-32 V3's 10 barriers/64 tokens!).
//      - HALF of V3's S FP32->FP16 SMEM staging and state decays; S[4][4] = only 16 FP32 regs/thread!
//      - 128-reg budget -> ZERO register spills; 100% coalesced LDG.64 for Q, K, and prefetched T, P!
//      - Clean sm_75 / sm_80 / sm_86 / sm_89 / sm_120a portability with 0 warnings.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <atomic>
#include <string>

namespace extensa::models::qwen4_moe::kernels::gdn_v4 {

static constexpr uint32_t kChunk = 64u;
static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kMaxChunksPerStripe = 16u;  // 1024 tokens -> 4.81 MiB <= 5.00 MiB (single launch!)
static constexpr uint32_t kMaxTokensPerStripe = kMaxChunksPerStripe * kChunk;
static constexpr uint32_t kTri4Elems = 2176u;         // sum_{r=0..63} ((r + 4) & ~3)

__device__ __host__ __forceinline__ int folded4_off(int r, int col) {
    const int p = (r < 32) ? r : (63 - r);
    const int n_lo = (p + 4) >> 2;
    const int q = (r < 32) ? (col >> 2) : (n_lo + (col >> 2));
    return ((p * 17 + q) << 2) | (col & 3);
}

struct alignas(16) GdnWyV4QkNorm {
    float inv_norm_q[64];  // 256 B
    float inv_norm_k[64];  // 256 B
};
static_assert(sizeof(GdnWyV4QkNorm) == 512u, "GdnWyV4QkNorm must be 512 B");

struct alignas(128) GdnWyV4ChunkRec {
    __half t_tri4[kTri4Elems];  // 4,352 B (scaled lower-tri T = (I+L)^-1, align4 rows)
    __half p_tri4[kTri4Elems];  // 4,352 B (unscaled lower-tri P = exp(G_r-G_c)*(q.k), |P| <= 1)
    float  beta[64];            //   256 B
    float  exp_G[64];           //   256 B
    float  exp_Glast_m_G[64];   //   256 B
    float  G_last;              //     4 B
    float  t_inv_scale;         //     4 B
    int32_t nb;                 //     4 B
    uint32_t pad[29];           //   116 B
};
static_assert(sizeof(GdnWyV4ChunkRec) == 9600u, "GdnWyV4ChunkRec must be 9,600 B (128B aligned)");

struct GdnWyV4Buffers {
    GdnWyV4ChunkRec* recs;   // [h_v][n_chunks]
    GdnWyV4QkNorm* qknorms;  // [h_k][n_chunks]
};

struct GdnWyV4ScratchLayout {
    uint32_t max_chunks{0};
    uint64_t off_recs{0};
    uint64_t off_qknorms{0};
    uint64_t total_bytes{0};

    static GdnWyV4ScratchLayout compute(uint32_t batch, uint32_t h_k, uint32_t h_v) {
        GdnWyV4ScratchLayout L{};
        if (batch == 0u || h_v == 0u) return L;
        const uint32_t hk_eff = (h_k > 0u) ? h_k : ((h_v >= 2u) ? (h_v >> 1) : 1u);
        const uint32_t total_chunks = (batch + kChunk - 1u) / kChunk;
        L.max_chunks = (total_chunks < kMaxChunksPerStripe) ? total_chunks : kMaxChunksPerStripe;
        const uint64_t rec_bytes = static_cast<uint64_t>(h_v) * L.max_chunks * sizeof(GdnWyV4ChunkRec);
        const uint64_t qk_bytes = static_cast<uint64_t>(hk_eff) * L.max_chunks * sizeof(GdnWyV4QkNorm);
        L.off_recs = 0ull;
        L.off_qknorms = (L.off_recs + rec_bytes + 255ull) & ~255ull;
        L.total_bytes = (L.off_qknorms + qk_bytes + 255ull) & ~255ull;
        return L;
    }

    GdnWyV4Buffers bind(void* scratch_dev) const {
        auto* base = static_cast<uint8_t*>(scratch_dev);
        GdnWyV4Buffers b{};
        b.recs = reinterpret_cast<GdnWyV4ChunkRec*>(base + off_recs);
        b.qknorms = reinterpret_cast<GdnWyV4QkNorm*>(base + off_qknorms);
        return b;
    }
};

namespace detail {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    return v;
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ void pow2_scale(float max_abs, float& out_scale, float& out_inv_scale) {
    if (max_abs <= 1e-30f) {
        out_scale = 1.0f;
        out_inv_scale = 1.0f;
        return;
    }
    const int bits = __float_as_int(max_abs);
    const int true_exp = ((bits >> 23) & 0xFF) - 127;
    int shift = 2 - true_exp;  // scale max_abs into [4.0, 8.0)
    if (shift > 100) shift = 100;
    if (shift < -100) shift = -100;
    out_scale = __int_as_float((shift + 127) << 23);
    out_inv_scale = __int_as_float((-shift + 127) << 23);
}

__device__ __forceinline__ uint32_t pack_f32x2_f16x2_u32(float a, float b) {
    const __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint2 pack_f32x4_f16x4_u2(float4 v) {
    return make_uint2(pack_f32x2_f16x2_u32(v.x, v.y), pack_f32x2_f16x2_u32(v.z, v.w));
}

__device__ __forceinline__ float4 unpack_f16x4_u2_f32x4(uint2 u) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ float2 ld_global_nc_f2(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float2 v;
    asm volatile("ld.global.nc.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float2*>(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_global_nc_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t ld_global_nc_u1(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

template <bool kF16Qkv>
__device__ __forceinline__ float4 load_qkv_vec4(const void* qkv_base, size_t elem_off) {
    if constexpr (kF16Qkv) {
        return unpack_f16x4_u2_f32x4(ld_global_nc_u2(static_cast<const uint16_t*>(qkv_base) + elem_off));
    } else {
        return ld_global_nc_f4(static_cast<const float*>(qkv_base) + elem_off);
    }
}

template <bool kF16Qkv>
__device__ __forceinline__ float2 load_qkv_vec2(const void* qkv_base, size_t elem_off) {
    if constexpr (kF16Qkv) {
        const uint32_t raw = ld_global_nc_u1(static_cast<const uint16_t*>(qkv_base) + elem_off);
        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
    } else {
        return ld_global_nc_f2(static_cast<const float*>(qkv_base) + elem_off);
    }
}

__device__ __forceinline__ void mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1)
    );
#else
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t c0 = 2u * t;
    const uint32_t c1 = c0 + 1u;
#pragma unroll
    for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
        const uint32_t a_lo = (k_half == 0u) ? a0 : a2;
        const uint32_t a_hi = (k_half == 0u) ? a1 : a3;
        const uint32_t b_cur = (k_half == 0u) ? b0 : b1;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t av0 = __shfl_sync(0xffffffffu, a_lo, static_cast<int>((g << 2) | s));
            const uint32_t av1 = __shfl_sync(0xffffffffu, a_hi, static_cast<int>((g << 2) | s));
            const uint32_t bv0 = __shfl_sync(0xffffffffu, b_cur, static_cast<int>((c0 << 2) | s));
            const uint32_t bv1 = __shfl_sync(0xffffffffu, b_cur, static_cast<int>((c1 << 2) | s));
            const float2 a0f = __half22float2(*reinterpret_cast<const __half2*>(&av0));
            const float2 a1f = __half22float2(*reinterpret_cast<const __half2*>(&av1));
            const float2 b0f = __half22float2(*reinterpret_cast<const __half2*>(&bv0));
            const float2 b1f = __half22float2(*reinterpret_cast<const __half2*>(&bv1));
            d0 = fmaf(a0f.x, b0f.x, fmaf(a0f.y, b0f.y, d0));
            d1 = fmaf(a0f.x, b1f.x, fmaf(a0f.y, b1f.y, d1));
            d2 = fmaf(a1f.x, b0f.x, fmaf(a1f.y, b0f.y, d2));
            d3 = fmaf(a1f.x, b1f.x, fmaf(a1f.y, b1f.y, d3));
        }
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    const uint32_t addr = smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}
#endif

__device__ __forceinline__ int swiz128(int r, int c) {
    return (c & 7) | (((c >> 3) ^ (r & 7)) << 3);
}

__device__ __forceinline__ int swiz64(int r, int c) {
    return (c & 7) | (((c >> 3) ^ (r & 7)) << 3);
}

__device__ __forceinline__ int swiz32(int r, int c) {
    return (c & 7) | (((c >> 3) ^ ((r >> 1) & 3)) << 3);
}

template <int Rows>
__device__ __forceinline__ void load_a_128(
    const __half (&tile)[Rows][128], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    ldmatrix_x4(a0, a1, a2, a3, &tile[lr][swiz128(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    a0 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz128(r0 + grp, ko + t4 * 2)]);
    a1 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz128(r0 + grp + 8, ko + t4 * 2)]);
    a2 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz128(r0 + grp, ko + 8 + t4 * 2)]);
    a3 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz128(r0 + grp + 8, ko + 8 + t4 * 2)]);
#endif
}

template <int Rows>
__device__ __forceinline__ void load_b_128(
    const __half (&tile)[Rows][128], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    ldmatrix_x2(b0, b1, &tile[lr][swiz128(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    b0 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz128(c0 + grp, ko + t4 * 2)]);
    b1 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz128(c0 + grp, ko + 8 + t4 * 2)]);
#endif
}

template <int Rows>
__device__ __forceinline__ void load_b_128_trans(
    const __half (&tile)[Rows][128], int to, int kc, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = to + (lane & 15);
    ldmatrix_x2_trans(b0, b1, &tile[lr][swiz128(lr, kc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const __half h00 = tile[to + t4 * 2][swiz128(to + t4 * 2, kc + grp)];
    const __half h01 = tile[to + t4 * 2 + 1][swiz128(to + t4 * 2 + 1, kc + grp)];
    const __half h10 = tile[to + 8 + t4 * 2][swiz128(to + 8 + t4 * 2, kc + grp)];
    const __half h11 = tile[to + 8 + t4 * 2 + 1][swiz128(to + 8 + t4 * 2 + 1, kc + grp)];
    const __half2 p0 = __halves2half2(h00, h01);
    const __half2 p1 = __halves2half2(h10, h11);
    b0 = *reinterpret_cast<const uint32_t*>(&p0);
    b1 = *reinterpret_cast<const uint32_t*>(&p1);
#endif
}

template <int Rows>
__device__ __forceinline__ void load_a_64(
    const __half (&tile)[Rows][64], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    ldmatrix_x4(a0, a1, a2, a3, &tile[lr][swiz64(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    a0 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz64(r0 + grp, ko + t4 * 2)]);
    a1 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz64(r0 + grp + 8, ko + t4 * 2)]);
    a2 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz64(r0 + grp, ko + 8 + t4 * 2)]);
    a3 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz64(r0 + grp + 8, ko + 8 + t4 * 2)]);
#endif
}

template <int Rows>
__device__ __forceinline__ void load_b_64(
    const __half (&tile)[Rows][64], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    ldmatrix_x2(b0, b1, &tile[lr][swiz64(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    b0 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz64(c0 + grp, ko + t4 * 2)]);
    b1 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz64(c0 + grp, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_a_32(
    const __half (&tile)[32][32], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    ldmatrix_x4(a0, a1, a2, a3, &tile[lr][swiz32(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    a0 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz32(r0 + grp, ko + t4 * 2)]);
    a1 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz32(r0 + grp + 8, ko + t4 * 2)]);
    a2 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp][swiz32(r0 + grp, ko + 8 + t4 * 2)]);
    a3 = *reinterpret_cast<const uint32_t*>(&tile[r0 + grp + 8][swiz32(r0 + grp + 8, ko + 8 + t4 * 2)]);
#endif
}

__device__ __forceinline__ void load_b_32(
    const __half (&tile)[32][32], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    ldmatrix_x2(b0, b1, &tile[lr][swiz32(lr, lc)]);
#else
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    b0 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz32(c0 + grp, ko + t4 * 2)]);
    b1 = *reinterpret_cast<const uint32_t*>(&tile[c0 + grp][swiz32(c0 + grp, ko + 8 + t4 * 2)]);
#endif
}

// =================================================================================================
// Pass 1: Chunk-64 Parallel Schur-TC WY Prep (Grid (n_chunks, h_k), Block 256, 46.3 KiB -> 2 CTAs/SM).
//   - Solves ALL four 32x32 diagonal blocks (gh=0/1 T00 & T11) concurrently across 4 warps (0 barriers!)
//   - Computes off-diagonal T10 = -T11 @ (A10 @ T00) for both value heads concurrently on FP16 TCs!
//   - Packs P directly from QK MMA registers (|P| <= 1, zero scale pass!) and T into compact align4 tri!
// =================================================================================================
struct alignas(16) GdnWyPrepV4Smem {
    union {
        struct {
            alignas(16) __half q[64][128];  // 16,384 B
            alignas(16) __half k[64][128];  // 16,384 B
        } qk;  // 32,768 B
        struct {
            alignas(16) float T00[2][32][33];    //  8,448 B
            alignas(16) float T11[2][32][33];    //  8,448 B
            alignas(16) __half A10[2][32][32];   //  4,096 B (swizzled swiz32)
            union {
                struct {
                    alignas(16) float A00[2][32][33];  //  8,448 B
                    alignas(16) float A11[2][32][33];  //  8,448 B
                } a_diag;  // 16,896 B
                struct {
                    alignas(16) __half T00t[2][32][32];  // 4,096 B (T00^T scaled, swiz32)
                    alignas(16) __half T11h[2][32][32];  // 4,096 B (T11 scaled, swiz32)
                    alignas(16) __half M10t[2][32][32];  // 4,096 B (M10^T scaled, swiz32)
                } tc;  // 12,288 B
            } w;  // 16,896 B
            alignas(16) float T10[2][32][32];    //  8,192 B
        } s;  // 46,080 B
    } u;
    alignas(16) float G[2][64];    // 512 B
    alignas(16) float Bt[2][64];   // 512 B
    float t_sc[2][2];              //  16 B (per-gh, per-diag-block pow2 scale)
    float t_inv[2][2];             //  16 B
    float t_max[2][2];             //  16 B
    float t10_wmax[2][4];          //  32 B
    float t_glob_sc[2];            //   8 B
};
static_assert(sizeof(GdnWyPrepV4Smem) <= 48128u, "GdnWyPrepV4Smem must fit <= 47 KiB (2 CTAs/SM)");

template <bool kF16Qkv>
__global__ __launch_bounds__(256, 2) void gdn_wy_prep_v4_kernel(
    const void* __restrict__ qkv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_in,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_negexp,
    GdnWyV4Buffers ws,
    uint32_t stripe_off,
    uint32_t stripe_tokens,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps
) {
    __shared__ GdnWyPrepV4Smem sm;

    const uint32_t ch = blockIdx.x;
    const uint32_t kh = blockIdx.y;
    const uint32_t b0_loc = ch * kChunk;
    if (b0_loc >= stripe_tokens) return;
    const int nb = (stripe_tokens - b0_loc < kChunk)
                       ? static_cast<int>(stripe_tokens - b0_loc)
                       : static_cast<int>(kChunk);
    const uint32_t b0 = stripe_off + b0_loc;
    const uint32_t grp_cnt = (ratio_v_per_k <= 2u) ? ratio_v_per_k : 2u;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    GdnWyV4QkNorm* qkn = ws.qknorms + static_cast<size_t>(kh) * n_chunks + ch;

    // 1. Load & L2-normalize Q[64][128] and K[64][128] ONCE per key head (all 8 warps).
    for (int t = wid; t < 64; t += 8) {
        const int col = lane * 4;
        const int sw = swiz128(t, col);
        if (t < nb) {
            const size_t row_off = static_cast<size_t>(b0 + t) * qkv_stride;
            const float4 qv = load_qkv_vec4<kF16Qkv>(qkv, row_off + static_cast<size_t>(kh) * 128u + col);
            const float4 kv = load_qkv_vec4<kF16Qkv>(qkv, row_off + key_dim + static_cast<size_t>(kh) * 128u + col);
            const float qsq = warp_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
            const float ksq = warp_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
            const float qi = rsqrtf(qsq + eps);
            const float ki = rsqrtf(ksq + eps);
            if (lane == 0) {
                qkn->inv_norm_q[t] = qi;
                qkn->inv_norm_k[t] = ki;
            }
            *reinterpret_cast<uint2*>(&sm.u.qk.q[t][sw]) =
                pack_f32x4_f16x4_u2(make_float4(qv.x * qi, qv.y * qi, qv.z * qi, qv.w * qi));
            *reinterpret_cast<uint2*>(&sm.u.qk.k[t][sw]) =
                pack_f32x4_f16x4_u2(make_float4(kv.x * ki, kv.y * ki, kv.z * ki, kv.w * ki));
        } else {
            if (lane == 0) {
                qkn->inv_norm_q[t] = 0.0f;
                qkn->inv_norm_k[t] = 0.0f;
            }
            *reinterpret_cast<uint2*>(&sm.u.qk.q[t][sw]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sm.u.qk.k[t][sw]) = make_uint2(0u, 0u);
        }
    }

    // Parallel prefix sum of G & beta for both value heads (4 warps = 128 threads, ZERO serial tid==0!).
    if (tid < static_cast<int>(grp_cnt * 64u)) {
        const int gh = tid >> 6;
        const int tt = tid & 63;
        const uint32_t vh = kh * ratio_v_per_k + static_cast<uint32_t>(gh);
        float gv = 0.0f;
        if (tt < nb) {
            const size_t off = static_cast<size_t>(b0 + tt) * h_v + vh;
            sm.Bt[gh][tt] = sigmoidf_fast(beta_in[off]);
            const float sp_in = alpha[off] + dt_bias[vh];
            const float sp = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
            gv = a_negexp[vh] * sp;
        } else {
            sm.Bt[gh][tt] = 0.0f;
        }
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, gv, off);
            if (lane >= off) gv += prev;
        }
        sm.G[gh][tt] = gv;
    }
    __syncthreads();  // Barrier #1: sm.u.qk.{q,k} ready, G half-scans ready!

    if (tid < static_cast<int>(grp_cnt * 64u)) {
        const int gh = tid >> 6;
        const int tt = tid & 63;
        if (tt >= 32) sm.G[gh][tt] += sm.G[gh][31];
    }

    // 2. Lower-triangular QK = Q@K^T and KK = K@K^T ONCE per key head via FP16 TC MMA (all 8 warps!).
    const int tm = wid >> 1;
    const int cn = wid & 1;
    const int r0 = tm * 16;
    const int c0 = cn * 32;
    float qk[4][4] = {};
    float kk[4][4] = {};
    if (c0 <= r0 + 15) {
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int ko = ki * 16;
            uint32_t qa0, qa1, qa2, qa3, ka0, ka1, ka2, ka3;
            load_a_128(sm.u.qk.q, r0, ko, lane, qa0, qa1, qa2, qa3);
            load_a_128(sm.u.qk.k, r0, ko, lane, ka0, ka1, ka2, ka3);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cc = c0 + nt * 8;
                if (cc > r0 + 15) break;
                uint32_t kb0, kb1;
                load_b_128(sm.u.qk.k, cc, ko, lane, kb0, kb1);
                mma_f16_f32(qk[nt][0], qk[nt][1], qk[nt][2], qk[nt][3], qa0, qa1, qa2, qa3, kb0, kb1);
                mma_f16_f32(kk[nt][0], kk[nt][1], kk[nt][2], kk[nt][3], ka0, ka1, ka2, ka3, kb0, kb1);
            }
        }
    }
    __syncthreads();  // Barrier #2: sm.u.qk is now DEAD -> aliased by sm.u.s; G prefix sum complete!

    // Clamp G[nb..63] and emit beta, exp_G, exp_Glast_m_G, G_last, nb to global records.
    if (tid < static_cast<int>(grp_cnt * 64u)) {
        const int gh = tid >> 6;
        const int tt = tid & 63;
        const uint32_t vh = kh * ratio_v_per_k + static_cast<uint32_t>(gh);
        const float gend = sm.G[gh][nb - 1];
        const float gv = (tt < nb) ? sm.G[gh][tt] : gend;
        if (tt >= nb) sm.G[gh][tt] = gend;
        GdnWyV4ChunkRec* rec = ws.recs + static_cast<size_t>(vh) * n_chunks + ch;
        rec->beta[tt] = sm.Bt[gh][tt];
        rec->exp_G[tt] = (tt < nb) ? __expf(gv) : 0.0f;
        rec->exp_Glast_m_G[tt] = (tt < nb) ? __expf(gend - gv) : 0.0f;
        if (tt == 0) {
            rec->G_last = __expf(gend);
            rec->nb = nb;
        }
    }

    // 3. From QK/KK registers: pack folded P_tri4 directly to global AND populate A00, A11 (FP32) & A10 (FP16 swiz32)!
    if (c0 <= r0 + 15) {
        const int r_lo = r0 + grp;
        const int r_hi = r_lo + 8;
        const int len_lo = (r_lo + 4) & ~3;
        const int len_hi = (r_hi + 4) & ~3;
        for (uint32_t gh = 0u; gh < grp_cnt; ++gh) {
            const uint32_t vh = kh * ratio_v_per_k + gh;
            const float* G = sm.G[gh];
            const float* Bt = sm.Bt[gh];
            __half* p_dst = (ws.recs + static_cast<size_t>(vh) * n_chunks + ch)->p_tri4;
            const float gr0 = G[r_lo], gr1 = G[r_hi];
            const float br0 = Bt[r_lo], br1 = Bt[r_hi];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j0 = c0 + nt * 8 + t4 * 2;
                const int j1 = j0 + 1;
                const float gj0 = G[j0], gj1 = G[j1];
                const float d00 = (r_lo < nb && r_lo >= j0) ? __expf(gr0 - gj0) : 0.0f;
                const float d01 = (r_lo < nb && r_lo >= j1) ? __expf(gr0 - gj1) : 0.0f;
                const float d10 = (r_hi < nb && r_hi >= j0) ? __expf(gr1 - gj0) : 0.0f;
                const float d11 = (r_hi < nb && r_hi >= j1) ? __expf(gr1 - gj1) : 0.0f;

                if (j0 < len_lo) {
                    *reinterpret_cast<uint32_t*>(p_dst + folded4_off(r_lo, j0)) =
                        pack_f32x2_f16x2_u32(qk[nt][0] * d00, qk[nt][1] * d01);
                }
                if (j0 < len_hi) {
                    *reinterpret_cast<uint32_t*>(p_dst + folded4_off(r_hi, j0)) =
                        pack_f32x2_f16x2_u32(qk[nt][2] * d10, qk[nt][3] * d11);
                }

                const float a00 = (r_lo < nb && r_lo > j0) ? (br0 * kk[nt][0] * d00) : 0.0f;
                const float a01 = (r_lo < nb && r_lo > j1) ? (br0 * kk[nt][1] * d01) : 0.0f;
                const float a10 = (r_hi < nb && r_hi > j0) ? (br1 * kk[nt][2] * d10) : 0.0f;
                const float a11 = (r_hi < nb && r_hi > j1) ? (br1 * kk[nt][3] * d11) : 0.0f;

                if (tm < 2) {
                    // Upper-left 32x32 block -> A00[gh]
                    sm.u.s.w.a_diag.A00[gh][r_lo][j0] = a00;
                    sm.u.s.w.a_diag.A00[gh][r_lo][j1] = a01;
                    sm.u.s.w.a_diag.A00[gh][r_hi][j0] = a10;
                    sm.u.s.w.a_diag.A00[gh][r_hi][j1] = a11;
                } else if (cn == 0) {
                    // Lower-left 32x32 dense block -> A10[gh] (FP16 swiz32, |A10| <= 1!)
                    const int rl = r_lo - 32;
                    const int rh = r_hi - 32;
                    *reinterpret_cast<uint32_t*>(&sm.u.s.A10[gh][rl][swiz32(rl, j0)]) = pack_f32x2_f16x2_u32(a00, a01);
                    *reinterpret_cast<uint32_t*>(&sm.u.s.A10[gh][rh][swiz32(rh, j0)]) = pack_f32x2_f16x2_u32(a10, a11);
                } else {
                    // Lower-right 32x32 block -> A11[gh]
                    const int rl = r_lo - 32;
                    const int rh = r_hi - 32;
                    const int c_loc = j0 - 32;
                    sm.u.s.w.a_diag.A11[gh][rl][c_loc] = a00;
                    sm.u.s.w.a_diag.A11[gh][rl][c_loc + 1] = a01;
                    sm.u.s.w.a_diag.A11[gh][rh][c_loc] = a10;
                    sm.u.s.w.a_diag.A11[gh][rh][c_loc + 1] = a11;
                }
            }
        }
    }
    __syncthreads();  // Barrier #3: A00, A11, A10 ready!

    // 4. 4-Warp Parallel exact FP32 32x32 triangular solves (wid 0..3: gh0 T00, gh0 T11, gh1 T00, gh1 T11)!
    if (wid < static_cast<int>(grp_cnt * 2u)) {
        const int gh = wid >> 1;
        const int blk = wid & 1;
        const int s = lane;
        const int nb_blk = max(0, min(32, nb - blk * 32));
        const auto& A_blk = (blk == 0) ? sm.u.s.w.a_diag.A00[gh] : sm.u.s.w.a_diag.A11[gh];
        auto& T_blk = (blk == 0) ? sm.u.s.T00[gh] : sm.u.s.T11[gh];
        for (int r = 0; r < s; ++r) T_blk[r][s] = 0.0f;
        const float diag = (s < nb_blk) ? 1.0f : 0.0f;
        T_blk[s][s] = diag;
        float t_max_loc = diag;
        for (int r = s + 1; r < nb_blk; ++r) {
            float acc = 0.0f;
            for (int j = s; j < r; ++j) {
                acc = fmaf(A_blk[r][j], T_blk[j][s], acc);
            }
            const float tv = -acc;
            T_blk[r][s] = tv;
            t_max_loc = fmaxf(t_max_loc, fabsf(tv));
        }
        for (int r = (s + 1 > nb_blk ? s + 1 : nb_blk); r < 32; ++r) T_blk[r][s] = 0.0f;
        const float tmax = warp_max(t_max_loc);
        if (lane == 0) {
            float sc, isc;
            pow2_scale(tmax, sc, isc);
            sm.t_sc[gh][blk] = sc;
            sm.t_inv[gh][blk] = isc;
            sm.t_max[gh][blk] = tmax;
        }
    }
    __syncthreads();  // Barrier #4: T00, T11 ready; A00 & A11 are DEAD -> aliased by sm.u.s.w.tc!

    // Stage scaled FP16 T00^T and T11 into sm.u.s.w.tc (all 8 warps in parallel!).
    for (uint32_t gh = 0u; gh < grp_cnt; ++gh) {
        const float sc0 = sm.t_sc[gh][0];
        const float sc1 = sm.t_sc[gh][1];
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r = idx >> 4;
            const int c2 = (idx & 15) * 2;
            // T11 (row-major swiz32)
            *reinterpret_cast<uint32_t*>(&sm.u.s.w.tc.T11h[gh][r][swiz32(r, c2)]) =
                pack_f32x2_f16x2_u32(sm.u.s.T11[gh][r][c2] * sc1, sm.u.s.T11[gh][r][c2 + 1] * sc1);
            // T00^T (row=col_of_T00, col=row_of_T00, swiz32) for B operand of A10 @ T00
            *reinterpret_cast<uint32_t*>(&sm.u.s.w.tc.T00t[gh][r][swiz32(r, c2)]) =
                pack_f32x2_f16x2_u32(sm.u.s.T00[gh][c2][r] * sc0, sm.u.s.T00[gh][c2 + 1][r] * sc0);
        }
    }
    __syncthreads();  // Barrier #5: T00t & T11h ready!

    // 5. Off-diagonal Schur Step 1: M10 = A10 @ (s00 * T00) via FP16 TC MMA (4 warps per gh!).
    //    Since |A10| <= 1 and |s00*T00| < 8, |M10| < 256 fits FP16 directly -> store M10^T straight from regs!
    {
        const uint32_t gh = static_cast<uint32_t>(wid >> 2);
        const int lw = wid & 3;
        const int mr = (lw >> 1) * 16;
        const int mc = (lw & 1) * 16;
        if (gh < grp_cnt) {
            float m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                load_a_32(sm.u.s.A10[gh], mr, ko, lane, a0, a1, a2, a3);
                load_b_32(sm.u.s.w.tc.T00t[gh], mc, ko, lane, b00, b01);
                load_b_32(sm.u.s.w.tc.T00t[gh], mc + 8, ko, lane, b10, b11);
                mma_f16_f32(m0[0], m0[1], m0[2], m0[3], a0, a1, a2, a3, b00, b01);
                mma_f16_f32(m1[0], m1[1], m1[2], m1[3], a0, a1, a2, a3, b10, b11);
            }
            const int rl = mr + grp;
            const int rh = rl + 8;
            const int c0l = mc + t4 * 2;
            const int c2l = mc + 8 + t4 * 2;
            sm.u.s.w.tc.M10t[gh][c0l][swiz32(c0l, rl)] = __float2half(m0[0]);
            sm.u.s.w.tc.M10t[gh][c0l + 1][swiz32(c0l + 1, rl)] = __float2half(m0[1]);
            sm.u.s.w.tc.M10t[gh][c0l][swiz32(c0l, rh)] = __float2half(m0[2]);
            sm.u.s.w.tc.M10t[gh][c0l + 1][swiz32(c0l + 1, rh)] = __float2half(m0[3]);
            sm.u.s.w.tc.M10t[gh][c2l][swiz32(c2l, rl)] = __float2half(m1[0]);
            sm.u.s.w.tc.M10t[gh][c2l + 1][swiz32(c2l + 1, rl)] = __float2half(m1[1]);
            sm.u.s.w.tc.M10t[gh][c2l][swiz32(c2l, rh)] = __float2half(m1[2]);
            sm.u.s.w.tc.M10t[gh][c2l + 1][swiz32(c2l + 1, rh)] = __float2half(m1[3]);
        }
    }
    __syncthreads();  // Barrier #6: M10t ready!

    // 6. Off-diagonal Schur Step 2: T10 = -(T11 @ M10) via FP16 TC MMA -> write exact FP32 into sm.u.s.T10!
    {
        const uint32_t gh = static_cast<uint32_t>(wid >> 2);
        const int lw = wid & 3;
        const int mr = (lw >> 1) * 16;
        const int mc = (lw & 1) * 16;
        if (gh < grp_cnt) {
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                if (ko > mr + 15) break;  // T11 is lower triangular!
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                load_a_32(sm.u.s.w.tc.T11h[gh], mr, ko, lane, a0, a1, a2, a3);
                load_b_32(sm.u.s.w.tc.M10t[gh], mc, ko, lane, b00, b01);
                load_b_32(sm.u.s.w.tc.M10t[gh], mc + 8, ko, lane, b10, b11);
                mma_f16_f32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
                mma_f16_f32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
            }
            const float unscale = -(sm.t_inv[gh][0] * sm.t_inv[gh][1]);
            const int rl = mr + grp;
            const int rh = rl + 8;
            const int c0l = mc + t4 * 2;
            const int c2l = mc + 8 + t4 * 2;
            const float v00 = (32 + rl < nb) ? (d0[0] * unscale) : 0.0f;
            const float v01 = (32 + rl < nb) ? (d0[1] * unscale) : 0.0f;
            const float v02 = (32 + rh < nb) ? (d0[2] * unscale) : 0.0f;
            const float v03 = (32 + rh < nb) ? (d0[3] * unscale) : 0.0f;
            const float v10 = (32 + rl < nb) ? (d1[0] * unscale) : 0.0f;
            const float v11 = (32 + rl < nb) ? (d1[1] * unscale) : 0.0f;
            const float v12 = (32 + rh < nb) ? (d1[2] * unscale) : 0.0f;
            const float v13 = (32 + rh < nb) ? (d1[3] * unscale) : 0.0f;
            sm.u.s.T10[gh][rl][c0l] = v00;
            sm.u.s.T10[gh][rl][c0l + 1] = v01;
            sm.u.s.T10[gh][rh][c0l] = v02;
            sm.u.s.T10[gh][rh][c0l + 1] = v03;
            sm.u.s.T10[gh][rl][c2l] = v10;
            sm.u.s.T10[gh][rl][c2l + 1] = v11;
            sm.u.s.T10[gh][rh][c2l] = v12;
            sm.u.s.T10[gh][rh][c2l + 1] = v13;
            const float mx = warp_max(fmaxf(
                fmaxf(fmaxf(fabsf(v00), fabsf(v01)), fmaxf(fabsf(v02), fabsf(v03))),
                fmaxf(fmaxf(fabsf(v10), fabsf(v11)), fmaxf(fabsf(v12), fabsf(v13)))));
            if (lane == 0) sm.t10_wmax[gh][lw] = mx;
        }
    }
    __syncthreads();  // Barrier #7: T10 & t10_wmax ready!

    if (tid < static_cast<int>(grp_cnt)) {
        const uint32_t vh = kh * ratio_v_per_k + static_cast<uint32_t>(tid);
        const float t10m = fmaxf(fmaxf(sm.t10_wmax[tid][0], sm.t10_wmax[tid][1]),
                                 fmaxf(sm.t10_wmax[tid][2], sm.t10_wmax[tid][3]));
        const float tm_all = fmaxf(fmaxf(sm.t_max[tid][0], sm.t_max[tid][1]), t10m);
        float sc, isc;
        pow2_scale(tm_all, sc, isc);
        sm.t_glob_sc[tid] = sc;
        (ws.recs + static_cast<size_t>(vh) * n_chunks + ch)->t_inv_scale = isc;
    }
    __syncthreads();  // Barrier #8: t_glob_sc ready!

    // 7. Pack folded align4 lower-triangular T -> global rec->t_tri4 (100% coalesced linear uint2 writes!).
    for (uint32_t gh = 0u; gh < grp_cnt; ++gh) {
        const uint32_t vh = kh * ratio_v_per_k + gh;
        uint2* t_dst = reinterpret_cast<uint2*>((ws.recs + static_cast<size_t>(vh) * n_chunks + ch)->t_tri4);
        const float tsc = sm.t_glob_sc[gh];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            if (idx < 544) {
                const int p = idx / 17;
                const int q = idx - p * 17;
                const int n_lo = (p + 4) >> 2;
                const int r = (q < n_lo) ? p : (63 - p);
                const int c = ((q < n_lo) ? q : (q - n_lo)) << 2;
                float v0, v1, v2, v3;
                if (r < 32) {
                    v0 = sm.u.s.T00[gh][r][c + 0];
                    v1 = sm.u.s.T00[gh][r][c + 1];
                    v2 = sm.u.s.T00[gh][r][c + 2];
                    v3 = sm.u.s.T00[gh][r][c + 3];
                } else if (c < 32) {
                    v0 = sm.u.s.T10[gh][r - 32][c + 0];
                    v1 = sm.u.s.T10[gh][r - 32][c + 1];
                    v2 = sm.u.s.T10[gh][r - 32][c + 2];
                    v3 = sm.u.s.T10[gh][r - 32][c + 3];
                } else {
                    v0 = sm.u.s.T11[gh][r - 32][c - 32 + 0];
                    v1 = sm.u.s.T11[gh][r - 32][c - 32 + 1];
                    v2 = sm.u.s.T11[gh][r - 32][c - 32 + 2];
                    v3 = sm.u.s.T11[gh][r - 32][c - 32 + 3];
                }
                t_dst[idx] = pack_f32x4_f16x4_u2(make_float4(v0 * tsc, v1 * tsc, v2 * tsc, v3 * tsc));
            }
        }
    }
}

// =================================================================================================
// Pass 2: Chunk-64 WY scan, with 32- or 16-value tiles.
// =================================================================================================
template <int kTile>
union GdnWyScanV4Smem {
    struct MainView {
        alignas(16) __half s_k[64][128];   // 16,384 B (offset 0, live whole chunk!)
        union {
            alignas(16) __half s_q[64][128];  // 16,384 B (live Phase A+B)
            struct {
                alignas(16) __half s_t[64][64];  // 8,192 B (live Phase C)
                alignas(16) __half s_p[64][64];  // 8,192 B (live Phase D)
            } tp;
        } u_q;  // 16,384 B (offset 16,384)
        union {
            alignas(16) __half s_s[kTile][128];
            struct {
                alignas(16) __half d_t[kTile][64];
                alignas(16) __half ds_t[kTile][64];
            } dt;
        } u_s;
        alignas(16) __half s_rhs_t[kTile][64];
    } m;
    struct TransF32View {
        alignas(16) float s_trans[128][kTile + 1];
    } tr;
};
static_assert(sizeof(GdnWyScanV4Smem<32>) == 45056u, "GdnWyScanV4Smem must be exact 45,056 B");

template <bool kFp16TransposedState, bool kF16Qkv, bool kF16Out, int kTile>
__global__ __launch_bounds__(256, 2) void gdn_wy_scan_v4_kernel(
    const void* __restrict__ qkv,
    GdnWyV4Buffers ws,
    void* __restrict__ state_void,
    void* __restrict__ out_void,
    uint32_t stripe_off,
    uint32_t stripe_tokens,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    bool write_state
) {
    static_assert(kTile == 16 || kTile == 32, "unsupported value tile");
    constexpr int kThreads = kTile == 16 ? 128 : 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ GdnWyScanV4Smem<kTile> sm;
    if (n_chunks == 0u) return;

    const int v_tile = static_cast<int>(blockIdx.x);
    const uint32_t vh = blockIdx.y;
    const uint32_t kh = vh / ratio_v_per_k;
    const int v_base = v_tile * kTile;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    // S[32][128]: 2 V-warps (16 rows) x 4 K-warps (32 cols = 4 N=8 tiles -> ONLY 16 FP32 regs/thread!).
    const int wv = wid >> 2;
    const int wk = wid & 3;
    const int v_lo_s = wv * 16 + grp;
    const int v_hi_s = v_lo_s + 8;

    // Token/V phases: 4 token warps per 16-value tile.
    const int wt = kTile == 16 ? wid : wid >> 1;
    const int wvp = kTile == 16 ? 0 : wid & 1;
    const int r0 = wt * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r_lo + 8;
    const int c0 = wvp * 16;
    const int vcol0 = c0 + t4 * 2;
    const int vcol1 = vcol0 + 1;
    const int vcol2 = c0 + 8 + t4 * 2;
    const int vcol3 = vcol2 + 1;

    // Precompute folded tri4 (544 uint2) and complement upper-tri zero (480 uint2) SMEM offsets ONCE!
    int lo_off[(544 + kThreads - 1) / kThreads];
#pragma unroll
    for (int k = 0; k < (544 + kThreads - 1) / kThreads; ++k) {
        const int idx = tid + k * kThreads;
        if (idx < 544) {
            const int p = idx / 17;
            const int q = idx - p * 17;
            const int n_lo = (p + 4) >> 2;
            const int r = (q < n_lo) ? p : (63 - p);
            const int c = ((q < n_lo) ? q : (q - n_lo)) << 2;
            lo_off[k] = (r << 6) + swiz64(r, c);
        } else {
            lo_off[k] = -1;
        }
    }
    int hi_off[(480 + kThreads - 1) / kThreads];
#pragma unroll
    for (int k = 0; k < (480 + kThreads - 1) / kThreads; ++k) {
        const int u = tid + k * kThreads;
        if (u < 480) {
            const int p = u / 15;
            const int q = u - p * 15;
            const int n_lo = (p + 4) >> 2;
            const int u_lo = 16 - n_lo;
            const int r = (q < u_lo) ? p : (63 - p);
            const int c = ((q < u_lo) ? (n_lo + q) : (17 - n_lo + (q - u_lo))) << 2;
            hi_off[k] = (r << 6) + swiz64(r, c);
        } else {
            hi_off[k] = -1;
        }
    }
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load initial state into FP32 MMA accumulators S[4][4].
    float S[4][4];
    if constexpr (kFp16TransposedState) {
        const uint16_t* st_f16 = static_cast<const uint16_t*>(state_void)
                               + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base)) * 128u;
#pragma unroll
        for (int r = wid; r < kTile; r += kWarps) {
            const uint2 raw = reinterpret_cast<const uint2*>(st_f16 + static_cast<size_t>(r) * 128u)[lane];
            *reinterpret_cast<uint2*>(&sm.m.u_s.s_s[r][swiz128(r, lane * 4)]) = raw;
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wk * 32 + kt * 8 + t4 * 2;
            const float2 f01 = __half22float2(
                *reinterpret_cast<const __half2*>(&sm.m.u_s.s_s[v_lo_s][swiz128(v_lo_s, kc)]));
            const float2 f23 = __half22float2(
                *reinterpret_cast<const __half2*>(&sm.m.u_s.s_s[v_hi_s][swiz128(v_hi_s, kc)]));
            S[kt][0] = f01.x; S[kt][1] = f01.y; S[kt][2] = f23.x; S[kt][3] = f23.y;
        }
        __syncthreads();
    } else {
        const float* st_f32 = static_cast<const float*>(state_void)
                            + static_cast<size_t>(vh) * 128u * 128u + v_base;
#pragma unroll
        for (int k = wid; k < 128; k += kWarps) {
            if (lane < kTile) sm.tr.s_trans[k][lane] = st_f32[static_cast<size_t>(k) * 128u + lane];
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wk * 32 + kt * 8 + t4 * 2;
            S[kt][0] = sm.tr.s_trans[kc][v_lo_s];
            S[kt][1] = sm.tr.s_trans[kc + 1][v_lo_s];
            S[kt][2] = sm.tr.s_trans[kc][v_hi_s];
            S[kt][3] = sm.tr.s_trans[kc + 1][v_hi_s];
        }
        __syncthreads();
    }

    const GdnWyV4ChunkRec* head_recs = ws.recs + static_cast<size_t>(vh) * n_chunks;
    const GdnWyV4QkNorm* head_qkn = ws.qknorms + static_cast<size_t>(kh) * n_chunks;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const GdnWyV4ChunkRec* rec = head_recs + ch;
        const GdnWyV4QkNorm* qkn = head_qkn + ch;
        const uint32_t b0_loc = ch * kChunk;
        const uint32_t b0 = stripe_off + b0_loc;
        const int nb = (stripe_tokens - b0_loc < kChunk)
                           ? static_cast<int>(stripe_tokens - b0_loc)
                           : static_cast<int>(kChunk);

        // Stage FP16 S -> s_s + load coalesced K -> s_k + load coalesced Q -> s_q ALL before Barrier #1!
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wk * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_lo_s][swiz128(v_lo_s, kc)]) =
                pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
            *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_hi_s][swiz128(v_hi_s, kc)]) =
                pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
        }
#pragma unroll
        for (int t = wid; t < 64; t += kWarps) {
            const int col = lane * 4;
            const int sw = swiz128(t, col);
            if (t < nb) {
                const size_t row_off = static_cast<size_t>(b0 + t) * qkv_stride;
                if constexpr (kF16Qkv) {
                    const uint2 kv_raw = ld_global_nc_u2(static_cast<const uint16_t*>(qkv) + row_off + key_dim + static_cast<size_t>(kh) * 128u + col);
                    const __half2 ik2 = __float2half2_rn(qkn->inv_norm_k[t]);
                    const __half2 k01 = __hmul2(*reinterpret_cast<const __half2*>(&kv_raw.x), ik2);
                    const __half2 k23 = __hmul2(*reinterpret_cast<const __half2*>(&kv_raw.y), ik2);
                    *reinterpret_cast<uint2*>(&sm.m.s_k[t][sw]) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&k01), *reinterpret_cast<const uint32_t*>(&k23));
                    if (out_void != nullptr) {
                        const uint2 qv_raw = ld_global_nc_u2(static_cast<const uint16_t*>(qkv) + row_off + static_cast<size_t>(kh) * 128u + col);
                        const __half2 iq2 = __float2half2_rn(qkn->inv_norm_q[t]);
                        const __half2 q01 = __hmul2(*reinterpret_cast<const __half2*>(&qv_raw.x), iq2);
                        const __half2 q23 = __hmul2(*reinterpret_cast<const __half2*>(&qv_raw.y), iq2);
                        *reinterpret_cast<uint2*>(&sm.m.u_q.s_q[t][sw]) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&q01), *reinterpret_cast<const uint32_t*>(&q23));
                    }
                } else {
                    const float4 kv = load_qkv_vec4<false>(qkv, row_off + key_dim + static_cast<size_t>(kh) * 128u + col);
                    const float ik = qkn->inv_norm_k[t];
                    *reinterpret_cast<uint2*>(&sm.m.s_k[t][sw]) =
                        pack_f32x4_f16x4_u2(make_float4(kv.x * ik, kv.y * ik, kv.z * ik, kv.w * ik));
                    if (out_void != nullptr) {
                        const float4 qv = load_qkv_vec4<false>(qkv, row_off + static_cast<size_t>(kh) * 128u + col);
                        const float iq = qkn->inv_norm_q[t];
                        *reinterpret_cast<uint2*>(&sm.m.u_q.s_q[t][sw]) =
                            pack_f32x4_f16x4_u2(make_float4(qv.x * iq, qv.y * iq, qv.z * iq, qv.w * iq));
                    }
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.m.s_k[t][sw]) = make_uint2(0u, 0u);
                if (out_void != nullptr) {
                    *reinterpret_cast<uint2*>(&sm.m.u_q.s_q[t][sw]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();  // Barrier #1: s_s, s_k, s_q ready!

        // Prefetch V + 100%-coalesced folded T/P records into registers so L2 latency hides behind QS0 & KS0 MMAs!
        float2 v_lo0 = make_float2(0.0f, 0.0f), v_lo1 = make_float2(0.0f, 0.0f);
        float2 v_hi0 = make_float2(0.0f, 0.0f), v_hi1 = make_float2(0.0f, 0.0f);
        if (r_lo < nb) {
            const size_t vlo = static_cast<size_t>(b0 + r_lo) * qkv_stride + 2u * key_dim
                             + static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base);
            v_lo0 = load_qkv_vec2<kF16Qkv>(qkv, vlo + static_cast<size_t>(vcol0));
            v_lo1 = load_qkv_vec2<kF16Qkv>(qkv, vlo + static_cast<size_t>(vcol2));
        }
        if (r_hi < nb) {
            const size_t vhi = static_cast<size_t>(b0 + r_hi) * qkv_stride + 2u * key_dim
                             + static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base);
            v_hi0 = load_qkv_vec2<kF16Qkv>(qkv, vhi + static_cast<size_t>(vcol0));
            v_hi1 = load_qkv_vec2<kF16Qkv>(qkv, vhi + static_cast<size_t>(vcol2));
        }
        const uint2* t_src = reinterpret_cast<const uint2*>(rec->t_tri4);
        const uint2* p_src = reinterpret_cast<const uint2*>(rec->p_tri4);
        uint2 t_reg[(544 + kThreads - 1) / kThreads];
        uint2 p_reg[(544 + kThreads - 1) / kThreads];
#pragma unroll
        for (int k = 0; k < (544 + kThreads - 1) / kThreads; ++k) {
            const int idx = tid + k * kThreads;
            if (idx < 544) {
                t_reg[k] = ld_global_nc_u2(t_src + idx);
                if (out_void != nullptr) p_reg[k] = ld_global_nc_u2(p_src + idx);
            }
        }

        // Phase A+B FUSED: KS0 = K @ S^T and QS0 = Q @ S^T sharing s_s loads!
        float qs0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qs1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ks0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ks1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int ko = ki * 16;
            uint32_t b00, b01, b10, b11;
            load_b_128(sm.m.u_s.s_s, c0, ko, lane, b00, b01);
            load_b_128(sm.m.u_s.s_s, c0 + 8, ko, lane, b10, b11);
            uint32_t ka0, ka1, ka2, ka3;
            load_a_128(sm.m.s_k, r0, ko, lane, ka0, ka1, ka2, ka3);
            mma_f16_f32(ks0[0], ks0[1], ks0[2], ks0[3], ka0, ka1, ka2, ka3, b00, b01);
            mma_f16_f32(ks1[0], ks1[1], ks1[2], ks1[3], ka0, ka1, ka2, ka3, b10, b11);
            if (out_void != nullptr) {
                uint32_t qa0, qa1, qa2, qa3;
                load_a_128(sm.m.u_q.s_q, r0, ko, lane, qa0, qa1, qa2, qa3);
                mma_f16_f32(qs0[0], qs0[1], qs0[2], qs0[3], qa0, qa1, qa2, qa3, b00, b01);
                mma_f16_f32(qs1[0], qs1[1], qs1[2], qs1[3], qa0, qa1, qa2, qa3, b10, b11);
            }
        }
        const float eg_lo = rec->exp_G[r_lo];
        const float eg_hi = rec->exp_G[r_hi];
        if (out_void != nullptr) {
            qs0[0] *= eg_lo; qs0[1] *= eg_lo; qs0[2] *= eg_hi; qs0[3] *= eg_hi;
            qs1[0] *= eg_lo; qs1[1] *= eg_lo; qs1[2] *= eg_hi; qs1[3] *= eg_hi;
        }
        const float b_lo = rec->beta[r_lo];
        const float b_hi = rec->beta[r_hi];
        const float rhs0_0 = (r_lo < nb) ? (b_lo * (v_lo0.x - eg_lo * ks0[0])) : 0.0f;
        const float rhs0_1 = (r_lo < nb) ? (b_lo * (v_lo0.y - eg_lo * ks0[1])) : 0.0f;
        const float rhs0_2 = (r_hi < nb) ? (b_hi * (v_hi0.x - eg_hi * ks0[2])) : 0.0f;
        const float rhs0_3 = (r_hi < nb) ? (b_hi * (v_hi0.y - eg_hi * ks0[3])) : 0.0f;
        const float rhs1_0 = (r_lo < nb) ? (b_lo * (v_lo1.x - eg_lo * ks1[0])) : 0.0f;
        const float rhs1_1 = (r_lo < nb) ? (b_lo * (v_lo1.y - eg_lo * ks1[1])) : 0.0f;
        const float rhs1_2 = (r_hi < nb) ? (b_hi * (v_hi1.x - eg_hi * ks1[2])) : 0.0f;
        const float rhs1_3 = (r_hi < nb) ? (b_hi * (v_hi1.y - eg_hi * ks1[3])) : 0.0f;
        __syncthreads();  // Barrier #2: u_s.s_s and u_q.s_q are BOTH DEAD!

        // Stage T, P -> u_q.tp (using precomputed SMEM offsets!) AND RHS^T -> s_rhs_t in parallel!
        __half* st_flat = &sm.m.u_q.tp.s_t[0][0];
        __half* sp_flat = &sm.m.u_q.tp.s_p[0][0];
#pragma unroll
        for (int k = 0; k < (544 + kThreads - 1) / kThreads; ++k) {
            if (lo_off[k] >= 0) {
                *reinterpret_cast<uint2*>(st_flat + lo_off[k]) = t_reg[k];
                if (out_void != nullptr) *reinterpret_cast<uint2*>(sp_flat + lo_off[k]) = p_reg[k];
            }
        }
#pragma unroll
        for (int k = 0; k < (480 + kThreads - 1) / kThreads; ++k) {
            if (hi_off[k] >= 0) {
                *reinterpret_cast<uint2*>(st_flat + hi_off[k]) = make_uint2(0u, 0u);
                if (out_void != nullptr) *reinterpret_cast<uint2*>(sp_flat + hi_off[k]) = make_uint2(0u, 0u);
            }
        }
        sm.m.s_rhs_t[vcol0][swiz64(vcol0, r_lo)] = __float2half(rhs0_0);
        sm.m.s_rhs_t[vcol1][swiz64(vcol1, r_lo)] = __float2half(rhs0_1);
        sm.m.s_rhs_t[vcol0][swiz64(vcol0, r_hi)] = __float2half(rhs0_2);
        sm.m.s_rhs_t[vcol1][swiz64(vcol1, r_hi)] = __float2half(rhs0_3);
        sm.m.s_rhs_t[vcol2][swiz64(vcol2, r_lo)] = __float2half(rhs1_0);
        sm.m.s_rhs_t[vcol3][swiz64(vcol3, r_lo)] = __float2half(rhs1_1);
        sm.m.s_rhs_t[vcol2][swiz64(vcol2, r_hi)] = __float2half(rhs1_2);
        sm.m.s_rhs_t[vcol3][swiz64(vcol3, r_hi)] = __float2half(rhs1_3);
        __syncthreads();  // Barrier #3: s_t, s_p, s_rhs_t ready!

        // Phase C: D = T @ RHS (lower-tri skip!) -> stage D^T & Ds^T into u_s.dt!
        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int to = ti * 16;
            if (to > r0 + 15) break;
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            load_a_64(sm.m.u_q.tp.s_t, r0, to, lane, a0, a1, a2, a3);
            load_b_64(sm.m.s_rhs_t, c0, to, lane, b00, b01);
            load_b_64(sm.m.s_rhs_t, c0 + 8, to, lane, b10, b11);
            mma_f16_f32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
            mma_f16_f32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
        }
        const float t_inv_lo = (r_lo < nb) ? rec->t_inv_scale : 0.0f;
        const float t_inv_hi = (r_hi < nb) ? rec->t_inv_scale : 0.0f;
        d0[0] *= t_inv_lo; d0[1] *= t_inv_lo; d0[2] *= t_inv_hi; d0[3] *= t_inv_hi;
        d1[0] *= t_inv_lo; d1[1] *= t_inv_lo; d1[2] *= t_inv_hi; d1[3] *= t_inv_hi;
        const float egl_lo = rec->exp_Glast_m_G[r_lo];
        const float egl_hi = rec->exp_Glast_m_G[r_hi];
        if (out_void != nullptr) {
            sm.m.u_s.dt.d_t[vcol0][swiz64(vcol0, r_lo)] = __float2half(d0[0]);
            sm.m.u_s.dt.d_t[vcol1][swiz64(vcol1, r_lo)] = __float2half(d0[1]);
            sm.m.u_s.dt.d_t[vcol0][swiz64(vcol0, r_hi)] = __float2half(d0[2]);
            sm.m.u_s.dt.d_t[vcol1][swiz64(vcol1, r_hi)] = __float2half(d0[3]);
            sm.m.u_s.dt.d_t[vcol2][swiz64(vcol2, r_lo)] = __float2half(d1[0]);
            sm.m.u_s.dt.d_t[vcol3][swiz64(vcol3, r_lo)] = __float2half(d1[1]);
            sm.m.u_s.dt.d_t[vcol2][swiz64(vcol2, r_hi)] = __float2half(d1[2]);
            sm.m.u_s.dt.d_t[vcol3][swiz64(vcol3, r_hi)] = __float2half(d1[3]);
        }
        sm.m.u_s.dt.ds_t[vcol0][swiz64(vcol0, r_lo)] = __float2half(d0[0] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol1][swiz64(vcol1, r_lo)] = __float2half(d0[1] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol0][swiz64(vcol0, r_hi)] = __float2half(d0[2] * egl_hi);
        sm.m.u_s.dt.ds_t[vcol1][swiz64(vcol1, r_hi)] = __float2half(d0[3] * egl_hi);
        sm.m.u_s.dt.ds_t[vcol2][swiz64(vcol2, r_lo)] = __float2half(d1[0] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol3][swiz64(vcol3, r_lo)] = __float2half(d1[1] * egl_lo);
        sm.m.u_s.dt.ds_t[vcol2][swiz64(vcol2, r_hi)] = __float2half(d1[2] * egl_hi);
        sm.m.u_s.dt.ds_t[vcol3][swiz64(vcol3, r_hi)] = __float2half(d1[3] * egl_hi);
        __syncthreads();  // Barrier #4: d_t & ds_t ready!

        // Phase D: Output O = kQScale * (QS0 + P @ D) (lower-tri skip!) -> write FP16 or FP32 out!
        if (out_void != nullptr) {
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int to = ti * 16;
                if (to > r0 + 15) break;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                load_a_64(sm.m.u_q.tp.s_p, r0, to, lane, a0, a1, a2, a3);
                load_b_64(sm.m.u_s.dt.d_t, c0, to, lane, b00, b01);
                load_b_64(sm.m.u_s.dt.d_t, c0 + 8, to, lane, b10, b11);
                mma_f16_f32(qs0[0], qs0[1], qs0[2], qs0[3], a0, a1, a2, a3, b00, b01);
                mma_f16_f32(qs1[0], qs1[1], qs1[2], qs1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                const size_t o_lo = (static_cast<size_t>(b0 + r_lo) * h_v + vh) * 128u + static_cast<size_t>(v_base);
                const float y0 = qs0[0] * kQScale, y1 = qs0[1] * kQScale;
                const float y2 = qs1[0] * kQScale, y3 = qs1[1] * kQScale;
                if constexpr (kF16Out) {
                    auto* dst = static_cast<uint16_t*>(out_void) + o_lo;
                    *reinterpret_cast<uint32_t*>(dst + vcol0) = pack_f32x2_f16x2_u32(y0, y1);
                    *reinterpret_cast<uint32_t*>(dst + vcol2) = pack_f32x2_f16x2_u32(y2, y3);
                } else {
                    auto* dst = static_cast<float*>(out_void) + o_lo;
                    *reinterpret_cast<float2*>(dst + vcol0) = make_float2(y0, y1);
                    *reinterpret_cast<float2*>(dst + vcol2) = make_float2(y2, y3);
                }
            }
            if (r_hi < nb) {
                const size_t o_hi = (static_cast<size_t>(b0 + r_hi) * h_v + vh) * 128u + static_cast<size_t>(v_base);
                const float y0 = qs0[2] * kQScale, y1 = qs0[3] * kQScale;
                const float y2 = qs1[2] * kQScale, y3 = qs1[3] * kQScale;
                if constexpr (kF16Out) {
                    auto* dst = static_cast<uint16_t*>(out_void) + o_hi;
                    *reinterpret_cast<uint32_t*>(dst + vcol0) = pack_f32x2_f16x2_u32(y0, y1);
                    *reinterpret_cast<uint32_t*>(dst + vcol2) = pack_f32x2_f16x2_u32(y2, y3);
                } else {
                    auto* dst = static_cast<float*>(out_void) + o_hi;
                    *reinterpret_cast<float2*>(dst + vcol0) = make_float2(y0, y1);
                    *reinterpret_cast<float2*>(dst + vcol2) = make_float2(y2, y3);
                }
            }
        }

        // Phase E: State Update S = G_last * S + Ds^T @ K directly into FP32 S[4][4] registers!
        const float gl = rec->G_last;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] *= gl; S[kt][1] *= gl; S[kt][2] *= gl; S[kt][3] *= gl;
        }
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int to = ti * 16;
            uint32_t a0, a1, a2, a3;
            load_a_64(sm.m.u_s.dt.ds_t, wv * 16, to, lane, a0, a1, a2, a3);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kc = wk * 32 + kt * 8;
                uint32_t b0m, b1m;
                load_b_128_trans(sm.m.s_k, to, kc, lane, b0m, b1m);
                mma_f16_f32(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0m, b1m);
            }
        }
        if (ch + 1u < n_chunks) __syncthreads();  // Barrier #5 before next chunk!
    }

    // 2. Store final FP32 S[4][4] back to global state (FP16 transposed [vh][v][k] or legacy FP32 [vh][k][v]).
    if (write_state) {
        if constexpr (kFp16TransposedState) {
            __syncthreads();
            uint16_t* st_f16 = static_cast<uint16_t*>(state_void)
                             + (static_cast<size_t>(vh) * 128u + static_cast<size_t>(v_base)) * 128u;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kc = wk * 32 + kt * 8 + t4 * 2;
                *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_lo_s][swiz128(v_lo_s, kc)]) =
                    pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
                *reinterpret_cast<uint32_t*>(&sm.m.u_s.s_s[v_hi_s][swiz128(v_hi_s, kc)]) =
                    pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
            }
            __syncthreads();
#pragma unroll
            for (int r = wid; r < kTile; r += kWarps) {
                reinterpret_cast<uint2*>(st_f16 + static_cast<size_t>(r) * 128u)[lane] =
                    *reinterpret_cast<const uint2*>(&sm.m.u_s.s_s[r][swiz128(r, lane * 4)]);
            }
        } else {
            __syncthreads();
            float* st_f32 = static_cast<float*>(state_void)
                          + static_cast<size_t>(vh) * 128u * 128u + v_base;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kc = wk * 32 + kt * 8 + t4 * 2;
                sm.tr.s_trans[kc][v_lo_s] = S[kt][0];
                sm.tr.s_trans[kc + 1][v_lo_s] = S[kt][1];
                sm.tr.s_trans[kc][v_hi_s] = S[kt][2];
                sm.tr.s_trans[kc + 1][v_hi_s] = S[kt][3];
            }
            __syncthreads();
#pragma unroll
            for (int k = wid; k < 128; k += kWarps) {
                if (lane < kTile) st_f32[static_cast<size_t>(k) * 128u + lane] = sm.tr.s_trans[k][lane];
            }
        }
    }
}

inline bool check_launch_v4(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// Device ordinal may change between calls; cache attributes by ordinal, not globally.
inline int device_sm_count(int dev) {
    static std::atomic<int> counts[64]{};
    int count = counts[dev].load(std::memory_order_relaxed);
    if (count == 0) {
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        counts[dev].store(count, std::memory_order_relaxed);
    }
    return count;
}

inline int device_sm() {
    static const int cached = []() -> int {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
        return prop.major * 10 + prop.minor;
    }();
    return cached;
}

}  // namespace detail

// Toggle: EXTENSA_GDN_WY_V4=1 default on sm_120a (pre-sm_120a uses V3 fallback).
inline bool gdn_wy_use_v4() {
    if (const char* env = std::getenv("EXTENSA_GDN_WY_V4"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return detail::device_sm() >= 120;
}

// Constant <= 4.81 MiB for any batch size (single launch for batch <= 1024).
inline uint64_t gdn_wy_v4_scratch_bytes(uint32_t batch, uint32_t h_v, uint32_t h_k = 0u) {
    return GdnWyV4ScratchLayout::compute(batch, h_k, h_v).total_bytes;
}

template <bool kFp16TransposedState, bool kF16Qkv, bool kF16Out>
inline bool gdn_wy_v4_prefill_impl(void* state_dev,
                                   const void* qkv_dev,
                                   const float* alpha_dev,
                                   const float* beta_in_dev,
                                   const float* dt_bias_dev,
                                   const float* a_negexp_dev,
                                   void* scratch_dev,
                                   void* out_dev,
                                   uint32_t batch,
                                   uint32_t qkv_stride,
                                   uint32_t key_dim,
                                   uint32_t h_k,
                                   uint32_t h_v,
                                   float eps,
                                   void* stream,
                                   std::string& err,
                                   bool write_state) {
    if (batch == 0u || h_v == 0u) return true;
    if (h_k == 0u || (h_v % h_k) != 0u || (h_v / h_k) > 2u ||
        (qkv_stride & 3u) != 0u || (key_dim & 3u) != 0u || scratch_dev == nullptr) {
        err = "gdn_wy_v4_prefill: invalid arguments";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const auto L = GdnWyV4ScratchLayout::compute(batch, h_k, h_v);
    const GdnWyV4Buffers ws = L.bind(scratch_dev);

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        err = "gdn_wy_v4_prefill: invalid CUDA device";
        return false;
    }
    const uint64_t bit = 1ull << dev;
    static std::atomic<uint64_t> configured{0};
    if (!(configured.load(std::memory_order_acquire) & bit)) {
        (void) cudaFuncSetAttribute(detail::gdn_wy_prep_v4_kernel<kF16Qkv>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(detail::gdn_wy_scan_v4_kernel<kFp16TransposedState, kF16Qkv, kF16Out, 32>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(detail::gdn_wy_scan_v4_kernel<kFp16TransposedState, kF16Qkv, kF16Out, 16>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        configured.fetch_or(bit, std::memory_order_release);
    }

    const uint32_t ratio = h_v / h_k;
    const bool narrow_scan = detail::device_sm_count(dev) >= 128;
    for (uint32_t off = 0u; off < batch; off += kMaxTokensPerStripe) {
        const uint32_t st_tok = std::min<uint32_t>(kMaxTokensPerStripe, batch - off);
        const uint32_t n_ch = (st_tok + kChunk - 1u) / kChunk;
        const bool is_last = (off + st_tok >= batch);
        detail::gdn_wy_prep_v4_kernel<kF16Qkv><<<dim3(n_ch, h_k), 256u, 0, cs>>>(
            qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
            ws, off, st_tok, n_ch, qkv_stride, key_dim, h_k, h_v, ratio, eps);
        if (!detail::check_launch_v4("gdn_wy_prep_v4", err)) return false;

        if (narrow_scan) {
            detail::gdn_wy_scan_v4_kernel<kFp16TransposedState, kF16Qkv, kF16Out, 16><<<dim3(8u, h_v), 128u, 0, cs>>>(
                qkv_dev, ws, state_dev, out_dev,
                off, st_tok, n_ch, qkv_stride, key_dim, h_v, ratio,
                write_state || !is_last);
        } else {
            detail::gdn_wy_scan_v4_kernel<kFp16TransposedState, kF16Qkv, kF16Out, 32><<<dim3(4u, h_v), 256u, 0, cs>>>(
                qkv_dev, ws, state_dev, out_dev,
                off, st_tok, n_ch, qkv_stride, key_dim, h_v, ratio,
                write_state || !is_last);
        }
        if (!detail::check_launch_v4("gdn_wy_scan_v4", err)) return false;
    }
    return true;
}

inline bool gdn_wy_v4_prefill_f16io(void* state_dev,
                                    bool state_is_fp16,
                                    const uint16_t* qkv_f16_dev,
                                    const float* alpha_dev,
                                    const float* beta_in_dev,
                                    const float* dt_bias_dev,
                                    const float* a_negexp_dev,
                                    void* scratch_dev,
                                    uint16_t* out_f16_dev,
                                    uint32_t batch,
                                    uint32_t qkv_stride,
                                    uint32_t key_dim,
                                    uint32_t h_k,
                                    uint32_t h_v,
                                    float eps,
                                    void* stream,
                                    std::string& err,
                                    bool write_state = true) {
    if (state_is_fp16) {
        return gdn_wy_v4_prefill_impl<true, true, true>(
            state_dev, qkv_f16_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
            scratch_dev, out_f16_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, write_state);
    }
    return gdn_wy_v4_prefill_impl<false, true, true>(
        state_dev, qkv_f16_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        scratch_dev, out_f16_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, write_state);
}

inline bool gdn_wy_v4_prefill_f32io(void* state_dev,
                                    bool state_is_fp16,
                                    const float* qkv_f32_dev,
                                    const float* alpha_dev,
                                    const float* beta_in_dev,
                                    const float* dt_bias_dev,
                                    const float* a_negexp_dev,
                                    void* scratch_dev,
                                    float* out_f32_dev,
                                    uint32_t batch,
                                    uint32_t qkv_stride,
                                    uint32_t key_dim,
                                    uint32_t h_k,
                                    uint32_t h_v,
                                    float eps,
                                    void* stream,
                                    std::string& err,
                                    bool write_state = true) {
    if (state_is_fp16) {
        return gdn_wy_v4_prefill_impl<true, false, false>(
            state_dev, qkv_f32_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
            scratch_dev, out_f32_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, write_state);
    }
    return gdn_wy_v4_prefill_impl<false, false, false>(
        state_dev, qkv_f32_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        scratch_dev, out_f32_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err, write_state);
}

}  // namespace extensa::models::qwen4_moe::kernels::gdn_v4
