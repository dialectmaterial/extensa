#pragma once

// Standalone GPU accuracy + micro-benchmark verification for v0.8 Part A prefill kernels:
//   1. l2.cuh + discard_l2_buffer (safety & canary preservation)
//   2. 2-Term Residual NVFP4 MoE Prefill (accuracy vs W4A16 & 1-term FP4 + Zipf wave micro-timing)
//   3. Track D1 Fused FP8-TC HC Prefill (parity vs existing cublasLt HC + micro-timing + q6_256 guard)

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace extensa::test_prefill_moe {

struct MetricSummary {
    double cosine{0.0};
    double rms_rel{0.0};
    double max_abs{0.0};
    double max_rel{0.0};
};

inline MetricSummary compare_f32_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    EXTENSA_ASSERT(ref.size() == got.size());
    double dot = 0.0, nr = 0.0, ng = 0.0, diff_sq = 0.0;
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        EXTENSA_ASSERT_MSG(std::isfinite(g), "non-finite output detected");
        dot += r * g;
        nr += r * r;
        ng += g * g;
        const double d = std::abs(r - g);
        diff_sq += d * d;
        if (d > max_abs) max_abs = d;
        if (std::abs(r) > max_ref) max_ref = std::abs(r);
    }
    MetricSummary m{};
    m.cosine = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    m.rms_rel = (nr > 0.0) ? std::sqrt(diff_sq / nr) : 0.0;
    m.max_abs = max_abs;
    m.max_rel = (max_ref > 0.0) ? (max_abs / max_ref) : 0.0;
    return m;
}

inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float host_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
    float v = 0.0f;
    if (exp == 0u) {
        v = static_cast<float>(man) * (1.0f / 512.0f);
    } else if (exp == 15u && man == 7u) {
        v = 0.0f;
    } else {
        const float m = 1.0f + static_cast<float>(man) * 0.125f;
        v = std::ldexp(m, static_cast<int>(exp) - 7);
    }
    return sign ? -v : v;
}

template <typename Fn>
inline double bench_median_ms(void* stream, Fn&& fn, int warmup = 5, int iters = 20) {
    std::string err;
    for (int i = 0; i < warmup; ++i) {
        EXTENSA_ASSERT_MSG(fn(), "warmup iteration failed");
    }
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        EXTENSA_ASSERT_MSG(fn(), "timed iteration failed");
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

// -----------------------------------------------------------------------------
// Test 1: l2.cuh + discard_l2_buffer safety (exact 128B interior boundary check)
// -----------------------------------------------------------------------------
inline void test_l2_discard_safety(void* stream) {
    std::string err;
    constexpr size_t kTotalBytes = 4096u;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(kTotalBytes, err), err.c_str());

    std::vector<uint8_t> h_init(kTotalBytes);
    for (size_t i = 0; i < kTotalBytes; ++i) h_init[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(arena.base(), h_init.data(), kTotalBytes, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    // Discard an unaligned interior slice [100, 3900): interior 128B lines are [128, 3840).
    // Bytes [0..127] and [3840..4095] MUST remain 100% intact!
    EXTENSA_ASSERT_MSG(ops::discard_l2_buffer(arena.base() + 100, 3800, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<uint8_t> h_after(kTotalBytes, 0);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_after.data(), arena.base(), kTotalBytes, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    for (size_t i = 0; i < 128u; ++i) {
        EXTENSA_ASSERT_MSG(h_after[i] == h_init[i], "l2 discard corrupted leading canary byte");
    }
    for (size_t i = 3840u; i < kTotalBytes; ++i) {
        EXTENSA_ASSERT_MSG(h_after[i] == h_init[i], "l2 discard corrupted trailing canary byte");
    }
    std::printf("[PASS] l2_discard_buffer safety (enabled=%d, canaries 100%% intact)\n",
                ops::prefill_l2_discard_enabled() ? 1 : 0);
}

// -----------------------------------------------------------------------------
// Test 2: 2-Term Residual NVFP4 MoE Prefill accuracy + Zipf microbenchmark
// -----------------------------------------------------------------------------
inline void test_moe_prefill_fp4_2term(void* stream) {
    using S = models::qwen4_moe::Qwen4A3BShape;
    std::string err;
    if (!ops::moe_prefill_fp4_2term_enabled()) {
        std::printf("[SKIP] test_moe_prefill_fp4_2term (not sm_100+ or disabled)\n");
        return;
    }

    constexpr uint32_t kH = S::kHiddenSize;       // 2048
    constexpr uint32_t kI = S::kMoeInter;         // 512
    constexpr uint32_t kDistinctExperts = 4u;     // 4 * 1.69 MiB = 6.75 MiB VRAM!
    constexpr uint32_t kNumUnique = 16u;          // Zipf wave across 16 experts (aliased over 4 slots)
    constexpr uint32_t kBatch = 512u;

    // Realistic Zipf token multiplicities covering small tails (1, 3, 7), boundary (16, 32, 64), and heavy (192, 320)!
    const uint32_t counts[kNumUnique] = {
        320u, 210u, 160u, 128u, 96u, 73u, 64u, 49u, 32u, 23u, 16u, 11u, 7u, 5u, 3u, 1u
    };
    uint32_t total_pairs = 0u;
    std::vector<uint32_t> h_uoff(kNumUnique), h_ucnt(kNumUnique);
    for (uint32_t u = 0; u < kNumUnique; ++u) {
        h_uoff[u] = total_pairs;
        h_ucnt[u] = counts[u];
        total_pairs += counts[u];
    }

    std::mt19937 rng(4242);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::uniform_int_distribution<uint32_t> tok_dist(0u, kBatch - 1u);
    std::uniform_real_distribution<float> w_dist(0.05f, 0.35f);

    std::vector<uint32_t> h_ptok(total_pairs);
    std::vector<float> h_pw(total_pairs);
    for (uint32_t p = 0; p < total_pairs; ++p) {
        h_ptok[p] = tok_dist(rng);
        h_pw[p] = w_dist(rng);
    }

    // Generate realistic activations with mild outlier channels (stress-testing 2-term vs 1-term!)
    std::vector<float> h_x(static_cast<size_t>(kBatch) * kH);
    for (uint32_t t = 0; t < kBatch; ++t) {
        for (uint32_t d = 0; d < kH; ++d) {
            float v = ndist(rng) * 0.6f;
            if ((d & 63u) == 7u) v *= 6.0f;  // realistic transformer outlier channel!
            h_x[static_cast<size_t>(t) * kH + d] = v;
        }
    }

    // Build 4 realistic packed NVFP4 expert slots
    struct MetaPod {
        float gate_in, gate_w2, up_in, up_w2, down_in, down_w2;
    };
    std::vector<uint8_t> h_slots_blob(static_cast<size_t>(kDistinctExperts) * S::kExpertSlotBytes, 0u);
    std::uniform_int_distribution<int> e2m1_dist(0, 15);
    std::uniform_int_distribution<int> ue4m3_dist(24, 88);  // finite positive scales in [0.125, 4.0]
    for (uint32_t e = 0; e < kDistinctExperts; ++e) {
        uint8_t* sp = h_slots_blob.data() + static_cast<size_t>(e) * S::kExpertSlotBytes;
        auto fill_mat = [&](uint64_t d_off, uint64_t d_bytes, uint64_t s_off, uint64_t s_bytes) {
            for (uint64_t i = 0; i < d_bytes; ++i) {
                const uint8_t lo = static_cast<uint8_t>(e2m1_dist(rng));
                const uint8_t hi = static_cast<uint8_t>(e2m1_dist(rng));
                sp[d_off + i] = static_cast<uint8_t>(lo | (hi << 4));
            }
            for (uint64_t i = 0; i < s_bytes; ++i) {
                sp[s_off + i] = static_cast<uint8_t>(ue4m3_dist(rng));
            }
        };
        fill_mat(S::kGateDataOff, S::kGateDataBytes, S::kGateScaleOff, S::kGateScaleBytes);
        fill_mat(S::kUpDataOff, S::kUpDataBytes, S::kUpScaleOff, S::kUpScaleBytes);
        fill_mat(S::kDownDataOff, S::kDownDataBytes, S::kDownScaleOff, S::kDownScaleBytes);
        MetaPod mp{1.0f, 0.008f, 1.0f, 0.008f, 1.0f, 0.012f};
        std::memcpy(sp + S::kMetaOff, &mp, sizeof(mp));
    }

    // Single compact VRAM arena (~24 MiB total — safe even with 7.6 GiB server active!)
    uint64_t off = 0;
    auto bump = [&](uint64_t n) -> uint64_t {
        off = (off + 255ull) & ~255ull;
        const uint64_t r = off;
        off += n;
        return r;
    };
    const uint64_t off_slots = bump(h_slots_blob.size());
    const uint64_t off_slot_ptrs = bump(kNumUnique * sizeof(const uint8_t*));
    const uint64_t off_uoff = bump(kNumUnique * sizeof(uint32_t));
    const uint64_t off_ucnt = bump(kNumUnique * sizeof(uint32_t));
    const uint64_t off_ptok = bump(total_pairs * sizeof(uint32_t));
    const uint64_t off_pw = bump(total_pairs * sizeof(float));
    const uint64_t off_x = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(float));
    const uint64_t off_x_f16 = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(uint16_t));
    const uint64_t off_inter = bump(static_cast<uint64_t>(total_pairs) * kI * sizeof(uint16_t));
    const uint64_t off_out_ref = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(float));
    const uint64_t off_out_1t = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(float));
    const uint64_t off_out_2t = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(float));
    const uint64_t off_x_sc = bump(ops::nvfp4_2term_act_scratch_bytes(kBatch, kH));
    const uint64_t off_i_sc = bump(ops::nvfp4_2term_inter_scratch_bytes(total_pairs, kI, 1024u));

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(off, err), err.c_str());
    uint8_t* base = arena.base();

    std::vector<const uint8_t*> h_slot_ptrs(kNumUnique);
    for (uint32_t u = 0; u < kNumUnique; ++u) {
        h_slot_ptrs[u] = base + off_slots + static_cast<size_t>(u % kDistinctExperts) * S::kExpertSlotBytes;
    }

    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_slots, h_slots_blob.data(), h_slots_blob.size(), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_slot_ptrs, h_slot_ptrs.data(), kNumUnique * sizeof(const uint8_t*), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_uoff, h_uoff.data(), kNumUnique * sizeof(uint32_t), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_ucnt, h_ucnt.data(), kNumUnique * sizeof(uint32_t), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_ptok, h_ptok.data(), total_pairs * sizeof(uint32_t), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_pw, h_pw.data(), total_pairs * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_x, h_x.data(), h_x.size() * sizeof(float), stream, err), err.c_str());

    auto* d_slots = reinterpret_cast<const uint8_t* const*>(base + off_slot_ptrs);
    auto* d_uoff = reinterpret_cast<const uint32_t*>(base + off_uoff);
    auto* d_ucnt = reinterpret_cast<const uint32_t*>(base + off_ucnt);
    auto* d_ptok = reinterpret_cast<const uint32_t*>(base + off_ptok);
    auto* d_pw = reinterpret_cast<const float*>(base + off_pw);
    auto* d_x = reinterpret_cast<const float*>(base + off_x);
    auto* d_x_f16 = reinterpret_cast<uint16_t*>(base + off_x_f16);
    auto* d_inter = reinterpret_cast<float*>(base + off_inter);
    auto* d_out_ref = reinterpret_cast<float*>(base + off_out_ref);
    auto* d_out_1t = reinterpret_cast<float*>(base + off_out_1t);
    auto* d_out_2t = reinterpret_cast<float*>(base + off_out_2t);
    uint8_t* d_x_sc = base + off_x_sc;
    uint8_t* d_i_sc = base + off_i_sc;

    // 1. Reference W4A16 (FP16-TC, exact unquantized activations)
    auto run_w4a16 = [&]() -> bool {
        return ops::nvfp4_experts_batch_grouped(
            d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_inter, d_out_ref,
            kBatch, kH, kI,
            S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            stream, err, /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/false, nullptr, 0.0f, 0.0f,
            nullptr, false, nullptr, 0u, true, /*force_fp4_tc=*/false);
    };
    // 2. Existing 1-term FP4-TC
    auto run_1term = [&]() -> bool {
        return ops::nvfp4_experts_batch_grouped(
            d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_inter, d_out_1t,
            kBatch, kH, kI,
            S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            stream, err, /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/false, nullptr, 0.0f, 0.0f,
            d_x_sc, /*x_fp4_ready=*/false, d_i_sc, total_pairs, /*wave_has_small_cnt=*/true, /*force_fp4_tc=*/true);
    };
    // 3. New 2-term Residual NVFP4-TC
    auto run_2term = [&]() -> bool {
        return ops::nvfp4_experts_batch_grouped_2term(
            d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_out_2t,
            kBatch, kH, kI,
            S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            stream, err, /*zero_out=*/true, 0.0f, 0.0f,
            d_x_sc, /*x_2term_ready=*/false, d_i_sc, total_pairs);
    };

    EXTENSA_ASSERT_MSG(run_w4a16(), err.c_str());
    EXTENSA_ASSERT_MSG(run_1term(), err.c_str());
    EXTENSA_ASSERT_MSG(run_2term(), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<float> h_ref(h_x.size()), h_1t(h_x.size()), h_2t(h_x.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_1t.data(), d_out_1t, h_1t.size() * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_2t.data(), d_out_2t, h_2t.size() * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    const MetricSummary m1 = compare_f32_vecs(h_ref, h_1t);
    const MetricSummary m2 = compare_f32_vecs(h_ref, h_2t);

    std::printf("[ACC ] MoE 1-term FP4 vs W4A16: cosine=%.6f rms_rel=%.5f max_rel=%.5f\n",
                m1.cosine, m1.rms_rel, m1.max_rel);
    std::printf("[ACC ] MoE 2-term FP4 vs W4A16: cosine=%.6f rms_rel=%.5f max_rel=%.5f (%.1fx tighter RMS!)\n",
                m2.cosine, m2.rms_rel, m2.max_rel, (m2.rms_rel > 0.0) ? (m1.rms_rel / m2.rms_rel) : 0.0);

    // Theoretical floor of 2-term NVFP4 across a 2-stage SwiGLU MLP (gate*up -> down) with independent random weights is
    // cosine=0.999899, rms_rel=0.01421 (single GEMM: cosine=0.999964, rms_rel=0.00845); 1-term is ~0.151 RMS (~10.6x worse).
    EXTENSA_ASSERT_MSG(m2.cosine >= 0.99985, "2-term FP4 MoE cosine similarity below 0.99985!");
    EXTENSA_ASSERT_MSG(m2.rms_rel < 0.016, "2-term FP4 MoE RMS relative error >= 0.016!");
    EXTENSA_ASSERT_MSG(m2.max_rel < 0.025, "2-term FP4 MoE max relative error >= 0.025!");
    EXTENSA_ASSERT_MSG(m2.rms_rel < m1.rms_rel * 0.15, "2-term FP4 MoE did not beat 1-term RMS by >6.7x!");

    // Verify x_2term_ready=true reuse matches x_2term_ready=false bit-identically
    std::vector<float> h_2t_reuse(h_x.size());
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_2term(
                           d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_out_2t,
                           kBatch, kH, kI,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
                           stream, err, /*zero_out=*/true, 0.0f, 0.0f,
                           d_x_sc, /*x_2term_ready=*/true, d_i_sc, total_pairs),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_2t_reuse.data(), d_out_2t, h_2t_reuse.size() * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
    const MetricSummary mre = compare_f32_vecs(h_2t, h_2t_reuse);
    EXTENSA_ASSERT_MSG(mre.max_abs < 1e-4, "x_2term_ready=true reuse mismatch");

    // Verify HasSoftcap=true path (gate_softcap=10.0, up_softcap=10.0) matches W4A16 softcap reference!
    std::vector<float> h_ref_sc(h_x.size()), h_2t_sc(h_x.size());
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                           d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_inter, d_out_ref,
                           kBatch, kH, kI,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
                           stream, err, true, d_x_f16, /*x_f16_ready=*/true, nullptr, 10.0f, 10.0f,
                           nullptr, false, nullptr, 0u, true, false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_2term(
                           d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_out_2t,
                           kBatch, kH, kI,
                           S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
                           stream, err, true, 10.0f, 10.0f,
                           d_x_sc, /*x_2term_ready=*/true, d_i_sc, total_pairs),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_ref_sc.data(), d_out_ref, h_ref_sc.size() * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_2t_sc.data(), d_out_2t, h_2t_sc.size() * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
    const MetricSummary msc = compare_f32_vecs(h_ref_sc, h_2t_sc);
    std::printf("[ACC ] MoE 2-term FP4 (softcap=10) vs W4A16: cosine=%.6f rms_rel=%.5f max_rel=%.5f\n",
                msc.cosine, msc.rms_rel, msc.max_rel);
    EXTENSA_ASSERT_MSG(msc.cosine >= 0.99985 && msc.rms_rel < 0.016, "2-term FP4 MoE softcap accuracy mismatch!");

    // Microbenchmark steady-state wave latency (with x already quantized once per layer, matching multi-wave prefill!)
    auto run_w4a16_steady = [&]() -> bool {
        return ops::nvfp4_experts_batch_grouped(
            d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_inter, d_out_ref,
            kBatch, kH, kI,
            S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            stream, err, true, d_x_f16, /*x_f16_ready=*/true, nullptr, 0.0f, 0.0f,
            nullptr, false, nullptr, 0u, true, false);
    };
    auto run_1term_steady = [&]() -> bool {
        return ops::nvfp4_experts_batch_grouped(
            d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_inter, d_out_1t,
            kBatch, kH, kI,
            S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            stream, err, true, d_x_f16, /*x_f16_ready=*/true, nullptr, 0.0f, 0.0f,
            d_x_sc, /*x_fp4_ready=*/true, d_i_sc, total_pairs, /*wave_has_small_cnt=*/true, /*force_fp4_tc=*/true);
    };
    auto run_2term_steady = [&]() -> bool {
        return ops::nvfp4_experts_batch_grouped_2term(
            d_slots, d_uoff, d_ucnt, kNumUnique, d_ptok, d_pw, d_x, d_out_2t,
            kBatch, kH, kI,
            S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            stream, err, true, 0.0f, 0.0f,
            d_x_sc, /*x_2term_ready=*/true, d_i_sc, total_pairs);
    };

    const double ms_w4a16 = bench_median_ms(stream, run_w4a16_steady);
    // Re-quantize 1-term x before timing 1-term steady
    EXTENSA_ASSERT_MSG(run_1term(), err.c_str());
    const double ms_1term = bench_median_ms(stream, run_1term_steady);
    // Re-quantize 2-term x before timing 2-term steady
    EXTENSA_ASSERT_MSG(run_2term(), err.c_str());
    const double ms_2term = bench_median_ms(stream, run_2term_steady);

    std::printf("[PERF] MoE Zipf wave (E=%u, pairs=%u, B=%u): W4A16=%.3fms | 1-term=%.3fms | 2-term=%.3fms (%.2fx vs W4A16, %.2fx vs 1-term)\n",
                kNumUnique, total_pairs, kBatch, ms_w4a16, ms_1term, ms_2term,
                ms_w4a16 / ms_2term, ms_1term / ms_2term);
    std::printf("[PASS] test_moe_prefill_fp4_2term\n");
}

// -----------------------------------------------------------------------------
// Test 3: Track D1 Fused FP8-TC HC Prefill accuracy + microbenchmark + guards
// -----------------------------------------------------------------------------
inline void test_hc_prefill_fp8tc(void* stream) {
    std::string err;
    if (!ops::prefill_hc_fp8tc_enabled()) {
        std::printf("[SKIP] test_hc_prefill_fp8tc (not sm_89+/sm_120a or disabled)\n");
        return;
    }

    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kDim = kH * kHc;  // 8192
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kBatch = 512u;

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(stream, err), err.c_str());

    std::mt19937 rng(1337);
    std::normal_distribution<float> ndist(0.0f, 0.75f);

    // Build native FP8 up [8192, 256] via quantize_bf16_to_fp8_rowwise
    std::vector<uint16_t> h_up_bf16(static_cast<size_t>(kDim) * kLo);
    for (auto& v : h_up_bf16) v = host_f32_to_bf16(ndist(rng) * 0.25f);
    std::vector<float> h_lo(static_cast<size_t>(kBatch) * kLo);
    for (auto& v : h_lo) v = ndist(rng) * 1.5f;
    std::vector<uint16_t> h_xn(static_cast<size_t>(kBatch) * kDim);
    for (auto& v : h_xn) v = host_f32_to_bf16(ndist(rng));

    // Compact VRAM layout (~24 MiB total)
    uint64_t off = 0;
    auto bump = [&](uint64_t n) -> uint64_t {
        off = (off + 255ull) & ~255ull;
        const uint64_t r = off;
        off += n;
        return r;
    };
    const uint64_t off_up_bf16 = bump(h_up_bf16.size() * sizeof(uint16_t));
    const uint64_t off_up_fp8 = bump(static_cast<uint64_t>(kDim) * kLo);
    const uint64_t off_up_sc = bump(static_cast<uint64_t>(kDim) * sizeof(float));
    const uint64_t off_lo = bump(h_lo.size() * sizeof(float));
    const uint64_t off_lo_fp8 = bump(static_cast<uint64_t>(kBatch) * kLo);
    const uint64_t off_lo_sc = bump(static_cast<uint64_t>(kBatch) * sizeof(float));
    const uint64_t off_xn = bump(h_xn.size() * sizeof(uint16_t));
    const uint64_t off_gate_bf16 = bump(static_cast<uint64_t>(kBatch) * kDim * sizeof(uint16_t));
    const uint64_t off_mix_ref = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(float));
    const uint64_t off_mix_ref_bf16 = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(uint16_t));
    const uint64_t off_mix_ref_fp8 = bump(static_cast<uint64_t>(kBatch) * kH);
    const uint64_t off_mix_ref_sc = bump(static_cast<uint64_t>(kBatch) * sizeof(float));
    const uint64_t off_mix_new = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(float));
    const uint64_t off_mix_new_bf16 = bump(static_cast<uint64_t>(kBatch) * kH * sizeof(uint16_t));
    const uint64_t off_mix_new_fp8 = bump(static_cast<uint64_t>(kBatch) * kH);
    const uint64_t off_mix_new_sc = bump(static_cast<uint64_t>(kBatch) * sizeof(float));
    const uint64_t off_blas_ws = bump(4ull << 20);

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(off, err), err.c_str());
    uint8_t* base = arena.base();
    EXTENSA_ASSERT_MSG(blas.set_workspace(base + off_blas_ws, 4ull << 20, err), err.c_str());

    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_up_bf16, h_up_bf16.data(), h_up_bf16.size() * sizeof(uint16_t), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_lo, h_lo.data(), h_lo.size() * sizeof(float), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(base + off_xn, h_xn.data(), h_xn.size() * sizeof(uint16_t), stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    ops::Fp8Matrix up{};
    up.data = base + off_up_fp8;
    up.row_scales = reinterpret_cast<float*>(base + off_up_sc);
    up.rows = kDim;
    up.cols = kLo;
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(base + off_up_bf16, up.data, up.row_scales, kDim, kLo, err), err.c_str());

    // Guard check: q6_256 and nvfp4 formats MUST be cleanly rejected by fused FP8-TC kernel!
    {
        ops::Fp8Matrix up_q6 = up;
        up_q6.q6_256 = true;
        std::string gerr;
        EXTENSA_ASSERT_MSG(!ops::hc_up_silu_mix_quant_prefill_fp8_tc(
                               up_q6, reinterpret_cast<const float*>(base + off_lo),
                               reinterpret_cast<const uint16_t*>(base + off_xn),
                               reinterpret_cast<float*>(base + off_mix_new), nullptr, nullptr, nullptr, nullptr,
                               64u, kH, kHc, stream, gerr, false),
                           "q6_256 guard failed!");
    }

    auto* d_lo = reinterpret_cast<const float*>(base + off_lo);
    auto* d_lo_fp8 = base + off_lo_fp8;
    auto* d_lo_sc = reinterpret_cast<float*>(base + off_lo_sc);
    auto* d_xn = reinterpret_cast<const uint16_t*>(base + off_xn);
    auto* d_gate_bf16 = reinterpret_cast<uint16_t*>(base + off_gate_bf16);
    auto* d_mix_ref = reinterpret_cast<float*>(base + off_mix_ref);
    auto* d_mix_ref_bf16 = reinterpret_cast<uint16_t*>(base + off_mix_ref_bf16);
    auto* d_mix_ref_fp8 = base + off_mix_ref_fp8;
    auto* d_mix_ref_sc = reinterpret_cast<float*>(base + off_mix_ref_sc);
    auto* d_mix_new = reinterpret_cast<float*>(base + off_mix_new);
    auto* d_mix_new_bf16 = reinterpret_cast<uint16_t*>(base + off_mix_new_bf16);
    auto* d_mix_new_fp8 = base + off_mix_new_fp8;
    auto* d_mix_new_sc = reinterpret_cast<float*>(base + off_mix_new_sc);

    // Existing 3-kernel path (2x256 tiles matching current T_hc=256)
    auto run_old_hc = [&](uint32_t B_cur, uint32_t tile_sz) -> bool {
        for (uint32_t t0 = 0; t0 < B_cur; t0 += tile_sz) {
            const uint32_t tc = std::min<uint32_t>(tile_sz, B_cur - t0);
            if (!blas.silu_scale_quantize_f32_to_fp8(d_lo + static_cast<size_t>(t0) * kLo,
                                                      d_lo_fp8, d_lo_sc, tc, kLo, 0.25f, stream, err))
                return false;
            if (!blas.gemm_fp8_raw_to_bf16(up.data, up.row_scales, d_lo_fp8, d_lo_sc,
                                           d_gate_bf16, tc, kDim, kLo, 1.0f, stream, err))
                return false;
            if (!models::qwen4_moe::kernels::gr_pre_gated_mix_bf16_xn_gate_quant(
                    d_xn + static_cast<size_t>(t0) * kDim, d_gate_bf16,
                    d_mix_ref + static_cast<size_t>(t0) * kH,
                    d_mix_ref_bf16 + static_cast<size_t>(t0) * kH,
                    d_mix_ref_fp8 + static_cast<size_t>(t0) * kH,
                    d_mix_ref_sc + t0, kH, kHc, stream, err, tc))
                return false;
        }
        return true;
    };

    // New Track D1 Fused FP8-TC HC Prefill (full 512 tokens in 1 call!)
    auto run_new_hc = [&](uint32_t B_cur, bool discard_l2) -> bool {
        return ops::hc_up_silu_mix_quant_prefill_fp8_tc(
            up, d_lo, d_xn, d_mix_new, d_mix_new_bf16, d_mix_new_fp8, d_mix_new_sc,
            d_gate_bf16, B_cur, kH, kHc, stream, err, discard_l2);
    };

    // Test both aligned B=512 and non-multiple-of-64 tail B=137!
    for (uint32_t B_test : {137u, kBatch}) {
        EXTENSA_ASSERT_MSG(run_old_hc(B_test, 256u), err.c_str());
        EXTENSA_ASSERT_MSG(run_new_hc(B_test, false), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_ref(static_cast<size_t>(B_test) * kH);
        std::vector<float> h_new(static_cast<size_t>(B_test) * kH);
        std::vector<uint8_t> h_rfp8(h_ref.size()), h_nfp8(h_ref.size());
        std::vector<float> h_rsc(B_test), h_nsc(B_test);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_ref.data(), d_mix_ref, h_ref.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_new.data(), d_mix_new, h_new.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_rfp8.data(), d_mix_ref_fp8, h_rfp8.size(), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_nfp8.data(), d_mix_new_fp8, h_nfp8.size(), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_rsc.data(), d_mix_ref_sc, B_test * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(h_nsc.data(), d_mix_new_sc, B_test * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        const MetricSummary mf = compare_f32_vecs(h_ref, h_new);
        std::vector<float> h_rfp8_deq(h_ref.size()), h_nfp8_deq(h_ref.size());
        for (uint32_t t = 0; t < B_test; ++t) {
            for (uint32_t d = 0; d < kH; ++d) {
                const size_t idx = static_cast<size_t>(t) * kH + d;
                h_rfp8_deq[idx] = host_fp8_e4m3_to_f32(h_rfp8[idx]) * h_rsc[t];
                h_nfp8_deq[idx] = host_fp8_e4m3_to_f32(h_nfp8[idx]) * h_nsc[t];
            }
        }
        const MetricSummary m8 = compare_f32_vecs(h_rfp8_deq, h_nfp8_deq);
        std::printf("[ACC ] HC Prefill FP8-TC (B=%u): f32 max_abs=%.2e cosine=%.7f | fp8_deq cosine=%.6f rms_rel=%.5f\n",
                    B_test, mf.max_abs, mf.cosine, m8.cosine, m8.rms_rel);
        EXTENSA_ASSERT_MSG(mf.max_abs < 2e-3, "HC Prefill FP8-TC f32 max_abs >= 2e-3!");
        EXTENSA_ASSERT_MSG(mf.cosine >= 0.99999, "HC Prefill FP8-TC cosine < 0.99999!");
        EXTENSA_ASSERT_MSG(m8.cosine >= 0.9999, "HC Prefill FP8-TC fp8_deq cosine < 0.9999!");
    }

    // Microbenchmark B=512: old 2x256 cublasLt 3-kernel path vs new fused Track D1 FP8-TC path!
    const double ms_old_2x256 = bench_median_ms(stream, [&]() { return run_old_hc(kBatch, 256u); });
    const double ms_old_1x512 = bench_median_ms(stream, [&]() { return run_old_hc(kBatch, 512u); });
    const double ms_new_512_hot = bench_median_ms(stream, [&]() { return run_new_hc(kBatch, false); });
    const double ms_new_512_disc = bench_median_ms(stream, [&]() { return run_new_hc(kBatch, true); });
    const double ms_new_512_nofp8 = bench_median_ms(stream, [&]() {
        return ops::hc_up_silu_mix_quant_prefill_fp8_tc(
            up, d_lo, d_xn, d_mix_new, d_mix_new_bf16, nullptr, nullptr, nullptr,
            kBatch, kH, kHc, stream, err, false);
    });

    std::printf("[PERF] HC Prefill up+silu+mix+quant (B=%u): old_2x256=%.3fms | old_1x512=%.3fms | new_hot=%.3fms (%.2fx vs 2x256) | new_l2disc=%.3fms | new_nofp8=%.3fms\n",
                kBatch, ms_old_2x256, ms_old_1x512, ms_new_512_hot, ms_old_2x256 / ms_new_512_hot, ms_new_512_disc, ms_new_512_nofp8);
    std::printf("[PASS] test_hc_prefill_fp8tc\n");
}

inline void run_all_prefill_moe_tests() {
    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());
    test_l2_discard_safety(stream);
    const char* prev_2t = std::getenv("EXTENSA_MOE_PREFILL_FP4_2TERM");
    const bool had_2t = prev_2t != nullptr;
    const std::string prev_2t_s = prev_2t ? prev_2t : "";

    const char* prev_hc = std::getenv("EXTENSA_PREFILL_HC_FP8TC");
    const bool had_hc = prev_hc != nullptr;
    const std::string prev_hc_s = prev_hc ? prev_hc : "";

    compat::set_env("EXTENSA_MOE_PREFILL_FP4_2TERM", "1");
    compat::set_env("EXTENSA_PREFILL_HC_FP8TC", "1");

    test_moe_prefill_fp4_2term(stream);
    test_hc_prefill_fp8tc(stream);

    if (had_2t) compat::set_env("EXTENSA_MOE_PREFILL_FP4_2TERM", prev_2t_s.c_str());
    else compat::unset_env("EXTENSA_MOE_PREFILL_FP4_2TERM");

    if (had_hc) compat::set_env("EXTENSA_PREFILL_HC_FP8TC", prev_hc_s.c_str());
    else compat::unset_env("EXTENSA_PREFILL_HC_FP8TC");
    cuda_stream_destroy(stream);
}

}  // namespace extensa::test_prefill_moe
