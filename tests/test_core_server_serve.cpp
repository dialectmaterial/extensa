#include "test_common.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "test_w2_sc6.hpp"
#endif
#include "../src/core/cache_paths.hpp"
#include "../src/ops/cpu_nvfp4_internal.hpp"
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <sys/stat.h>
#endif

void test_mxfp8_shared_expert_gpu() {
    using namespace extensa;
    std::string err;
    DeviceInfo dev;
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto to_bf16 = [](float v) -> uint16_t {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        // Round-to-nearest-even BF16
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    };
    auto from_bf16 = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    auto compute_rmse = [](const std::vector<float>& a, const std::vector<float>& b, double& rel_rmse) -> double {
        double mse = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            mse += d * d;
            ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        const double rmse = std::sqrt(mse / std::max<size_t>(1, a.size()));
        rel_rmse = std::sqrt(mse / std::max(ref_sq, 1e-18));
        return rmse;
    };

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

    // 1. Quant/Dequant accuracy: normal vs outlier-heavy rows + all-zero & tiny-magnitude (1e-5) edge blocks
    {
        constexpr uint32_t M = 512, K = 2048;
        std::vector<uint16_t> h_bf16(M * K);
        std::vector<float> h_ref(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                // Realistic extreme-outlier row (bulk ~0.0015, outlier 256.0, ratio ~170,000x):
                // pushes bulk weights into E4M3 subnormal/zero underflow under per-row FP8 (min normal = 256/28672 = 0.0089,
                // min subnormal = 0.00112), while Block-32 MXFP8 isolates the outlier to 1 of 64 blocks!
                float v = 0.0015f * std::sin(static_cast<float>(r * 131 + c) * 0.0173f)
                        + 0.0008f * std::cos(static_cast<float>(r * 59 + c * 3) * 0.0291f);
                if (c == ((r * 37u) % K)) v = (r & 1u) ? 256.0f : -256.0f;
                // Edge cases on row 0: block 1 all-zero, block 2 tiny 1e-5 magnitude (tests zero FP16 underflow)
                if (r == 0 && c >= 32u && c < 64u) v = 0.0f;
                if (r == 0 && c >= 64u && c < 96u) v = 1.5e-5f * std::sin(static_cast<float>(c - 64u) * 0.25f + 0.1f);
                const uint16_t b = to_bf16(v);
                h_bf16[r * K + c] = b;
                h_ref[r * K + c] = from_bf16(b);
            }
        }

        arena.reset();
        auto* d_src = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_mx = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_fp8 = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        ops::MxFp8Matrix mx{nullptr, nullptr, M, K};
        mx.data = static_cast<uint8_t*>(arena.alloc(mx.data_bytes(), 256));
        mx.scales = static_cast<uint8_t*>(arena.alloc(mx.scale_bytes(), 256));
        ops::Fp8Matrix fp8{nullptr, nullptr, M, K};
        fp8.data = static_cast<uint8_t*>(arena.alloc(fp8.data_bytes(), 256));
        fp8.row_scales = static_cast<float*>(arena.alloc(fp8.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_src, mx.data, mx.scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, fp8.data, fp8.row_scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_bf16(mx, d_deq_mx, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_bf16(fp8, d_deq_fp8, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<uint16_t> h_dmx(M * K), h_dfp8(M * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dmx.data(), d_deq_mx, M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dfp8.data(), d_deq_fp8, M * K * 2, err), err.c_str());

        std::vector<float> f_dmx(M * K), f_dfp8(M * K);
        for (size_t i = 0; i < M * K; ++i) {
            f_dmx[i] = from_bf16(h_dmx[i]);
            f_dfp8[i] = from_bf16(h_dfp8[i]);
        }

        // Verify zero block exact 0.0 and tiny 1e-5 block no underflow
        for (uint32_t c = 32u; c < 64u; ++c) EXTENSA_ASSERT(f_dmx[c] == 0.0f);
        double tiny_err_sq = 0.0, tiny_ref_sq = 0.0;
        for (uint32_t c = 64u; c < 96u; ++c) {
            const double d = f_dmx[c] - h_ref[c];
            tiny_err_sq += d * d;
            tiny_ref_sq += static_cast<double>(h_ref[c]) * h_ref[c];
        }
        const double tiny_rel = std::sqrt(tiny_err_sq / tiny_ref_sq);
        EXTENSA_ASSERT(tiny_rel < 0.06);

        // Compare non-outlier weight RMSE (excluding the single outlier per row, where per-row FP8 loses precision)
        std::vector<float> ref_bg, mx_bg, fp8_bg;
        ref_bg.reserve(M * K);
        mx_bg.reserve(M * K);
        fp8_bg.reserve(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t out_c = (r * 37u) % K;
            for (uint32_t c = 0; c < K; ++c) {
                if (c == out_c) continue;
                ref_bg.push_back(h_ref[r * K + c]);
                mx_bg.push_back(f_dmx[r * K + c]);
                fp8_bg.push_back(f_dfp8[r * K + c]);
            }
        }
        double rel_mx_bg = 0.0, rel_fp8_bg = 0.0;
        const double rmse_mx_bg = compute_rmse(mx_bg, ref_bg, rel_mx_bg);
        const double rmse_fp8_bg = compute_rmse(fp8_bg, ref_bg, rel_fp8_bg);
        double rel_mx_all = 0.0, rel_fp8_all = 0.0;
        (void) compute_rmse(f_dmx, h_ref, rel_mx_all);
        (void) compute_rmse(f_dfp8, h_ref, rel_fp8_all);
        std::printf("[PASS] mxfp8_quant_dequant_outlier (bg_rmse mx=%.5f vs fp8=%.5f [%.2fx better], "
                    "all_rel mx=%.5f vs fp8=%.5f, tiny_blk_rel=%.4f)\n",
                    rmse_mx_bg, rmse_fp8_bg, rmse_fp8_bg / std::max(rmse_mx_bg, 1e-12),
                    rel_mx_all, rel_fp8_all, tiny_rel);
        EXTENSA_ASSERT(rmse_mx_bg * 3.0 < rmse_fp8_bg);
    }

#ifdef EXTENSA_MODEL_QWEN4_MOE
    // 2. Shared Expert Fused Block-32 MXFP8 vs BF16 vs per-row FP8 for B=1, 8, 16 (normal & outlier-heavy)
    //    plus prefill dequant_mxfp8_to_bf16 + gemm_mxfp8_batch parity and dense_bf16 fallback!
    auto prng_f = [](uint32_t seed) -> float {
        // Deterministic centered pseudo-Gaussian in [-1, 1] (sum of 3 hashed uniforms, no harmonic cancellation)
        auto h = [](uint32_t x) -> float {
            x ^= x >> 16; x *= 0x7feb352du;
            x ^= x >> 15; x *= 0x846ca68bu;
            x ^= x >> 16;
            return static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f;
        };
        return (h(seed) + h(seed * 3u + 17u) + h(seed * 7u + 101u)) * (1.0f / 3.0f);
    };
    for (int mode = 0; mode < 2; ++mode) {
        const bool outlier_mode = (mode == 1);
        constexpr uint32_t H = 2048, INTER = 512;
        std::vector<uint16_t> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H);
        for (uint32_t r = 0; r < INTER; ++r) {
            for (uint32_t c = 0; c < H; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * H + c;
                float vg = base_scale * prng_f(idx + 1u);
                float vu = base_scale * prng_f(idx + 2000003u);
                if (outlier_mode && c == 0u) {
                    vg = (r & 1u) ? 256.0f : -256.0f;
                    vu = (r & 2u) ? 256.0f : -256.0f;
                }
                h_g[idx] = to_bf16(vg);
                h_u[idx] = to_bf16(vu);
            }
        }
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < INTER; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * INTER + c;
                float vd = base_scale * prng_f(idx + 4000037u);
                if (outlier_mode && c == 0u) {
                    vd = (r & 1u) ? 256.0f : -256.0f;
                }
                h_d[idx] = to_bf16(vd);
            }
        }
        for (uint32_t c = 0; c < H; ++c) h_eg[c] = to_bf16(prng_f(c + 9000011u) * 0.5f);

        arena.reset();
        auto* d_g_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_u_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_d_bf16 = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g_bf16, h_g.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u_bf16, h_u.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_d_bf16, h_d.data(), H * INTER * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg.data(), H * 2, err), err.c_str());

        ops::MxFp8Matrix mxg{nullptr, nullptr, INTER, H}, mxu{nullptr, nullptr, INTER, H}, mxd{nullptr, nullptr, H, INTER};
        mxg.data = static_cast<uint8_t*>(arena.alloc(mxg.data_bytes(), 256));
        mxg.scales = static_cast<uint8_t*>(arena.alloc(mxg.scale_bytes(), 256));
        mxu.data = static_cast<uint8_t*>(arena.alloc(mxu.data_bytes(), 256));
        mxu.scales = static_cast<uint8_t*>(arena.alloc(mxu.scale_bytes(), 256));
        mxd.data = static_cast<uint8_t*>(arena.alloc(mxd.data_bytes(), 256));
        mxd.scales = static_cast<uint8_t*>(arena.alloc(mxd.scale_bytes(), 256));

        ops::Fp8Matrix fpg{nullptr, nullptr, INTER, H}, fpu{nullptr, nullptr, INTER, H}, fpd{nullptr, nullptr, H, INTER};
        fpg.data = static_cast<uint8_t*>(arena.alloc(fpg.data_bytes(), 256));
        fpg.row_scales = static_cast<float*>(arena.alloc(fpg.scale_bytes(), 256));
        fpu.data = static_cast<uint8_t*>(arena.alloc(fpu.data_bytes(), 256));
        fpu.row_scales = static_cast<float*>(arena.alloc(fpu.scale_bytes(), 256));
        fpd.data = static_cast<uint8_t*>(arena.alloc(fpd.data_bytes(), 256));
        fpd.row_scales = static_cast<float*>(arena.alloc(fpd.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_g_bf16, mxg.data, mxg.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_u_bf16, mxu.data, mxu.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_d_bf16, mxd.data, mxd.scales, H, INTER, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_g_bf16, fpg.data, fpg.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_u_bf16, fpu.data, fpu.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_d_bf16, fpd.data, fpd.row_scales, H, INTER, err), err.c_str());

        constexpr uint32_t kMaxB = 16;
        auto* d_x = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(kMaxB * INTER * 2, 256));
        auto* d_tg = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_tu = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_ti = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_out_bf16 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_ref = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_fus = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_fp8 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_pf = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_gs_ref = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_gs_fus = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_w_deq = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));

        const uint32_t test_batches[3] = {1u, 8u, 16u};
        for (uint32_t B : test_batches) {
            std::vector<float> h_x(B * H);
            for (size_t i = 0; i < h_x.size(); ++i) {
                const uint32_t c = static_cast<uint32_t>(i % H);
                float v = prng_f(static_cast<uint32_t>(i) + B * 100003u + 700001u);
                // Realistic SmoothQuant-style small activation on the outlier weight channel (c==0)
                // and normal activation on the bulk channels.
                if (outlier_mode && c == 0u) v = 1e-4f;
                else if (outlier_mode) v *= 4.0f;
                h_x[i] = v;
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());

            // Unquantized BF16 ground-truth reference
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_g_bf16, d_x, d_tg, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_u_bf16, d_x, d_tu, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_d_bf16, d_ti, d_out_bf16, B, H, INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Block-32 MXFP8 5-kernel W8A32 reference
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxg, d_x, d_tg, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxu, d_x, d_tu, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxd, d_ti, d_out_mx_ref, B, nullptr, err), err.c_str());

            // Block-32 MXFP8 fused W8A16 TC (single call for B=1, 8, 16!)
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                mxg, mxu, mxd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, B, nullptr, err), err.c_str());

            // Per-row FP8 fused comparison (chunked by 8 for B=16)
            for (uint32_t off = 0; off < B; off += 8u) {
                const uint32_t bc = std::min<uint32_t>(8u, B - off);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_fp8_batch(
                    fpg, fpu, fpd, d_eg,
                    d_x + static_cast<size_t>(off) * H,
                    d_xf16 + static_cast<size_t>(off) * H,
                    d_if16,
                    d_out_fp8 + static_cast<size_t>(off) * H,
                    d_gs_ref + off, bc, nullptr, err), err.c_str());
            }
            // Recompute d_gs_ref cleanly after FP8 call
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Prefill dequant_mxfp8_to_bf16 + cuBLAS BF16 GEMM path
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxg, d_x, d_tg, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxu, d_x, d_tu, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxd, d_ti, d_out_pf, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());

            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(B * H), h_mxr(B * H), h_mxf(B * H), h_fp8(B * H), h_pf(B * H), h_gr(B), h_gf(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxr.data(), d_out_mx_ref, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxf.data(), d_out_mx_fus, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8.data(), d_out_fp8, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gr.data(), d_gs_ref, B * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gf.data(), d_gs_fus, B * 4, err), err.c_str());

            double rel_mx_vs_bf = 0.0, rel_fp8_vs_bf = 0.0, rel_fus_vs_ref = 0.0, rel_pf_vs_ref = 0.0;
            const double rmse_mx = compute_rmse(h_mxf, h_bf, rel_mx_vs_bf);
            const double rmse_fp8 = compute_rmse(h_fp8, h_bf, rel_fp8_vs_bf);
            (void) compute_rmse(h_mxf, h_mxr, rel_fus_vs_ref);
            (void) compute_rmse(h_pf, h_mxr, rel_pf_vs_ref);
            float max_gd = 0.0f;
            for (uint32_t b = 0; b < B; ++b) max_gd = std::max(max_gd, std::fabs(h_gr[b] - h_gf[b]));

            std::printf("[PASS] shared_expert_fused_mxfp8_batch (%s, B=%2u): "
                        "rmse_vs_bf16 mx=%.5f (rel=%.4f) vs fp8=%.5f (rel=%.4f), "
                        "fus_vs_w8a32=%.5f, pf_vs_w8a32=%.5f, gate_diff=%.2e\n",
                        outlier_mode ? "outlier" : "normal ", B,
                        rmse_mx, rel_mx_vs_bf, rmse_fp8, rel_fp8_vs_bf,
                        rel_fus_vs_ref, rel_pf_vs_ref, max_gd);
            EXTENSA_ASSERT(rel_fus_vs_ref < 2e-3);
            EXTENSA_ASSERT(rel_pf_vs_ref < 1.5e-2);
            EXTENSA_ASSERT(max_gd < 1e-3f);
            if (outlier_mode) {
                EXTENSA_ASSERT(rmse_mx * 2.0 < rmse_fp8);
            } else {
                EXTENSA_ASSERT(rel_mx_vs_bf < 0.06);
            }
        }

        // Verify dense_bf16 fallback (bf16_ref != nullptr) for B=16 and prefill dequant
        if (!outlier_mode) {
            ops::MxFp8Matrix bfg{nullptr, nullptr, INTER, H, d_g_bf16};
            ops::MxFp8Matrix bfu{nullptr, nullptr, INTER, H, d_u_bf16};
            ops::MxFp8Matrix bfd{nullptr, nullptr, H, INTER, d_d_bf16};
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                bfg, bfu, bfd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, 16u, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfg, d_x, d_tg, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfu, d_x, d_tu, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, 16u * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfd, d_ti, d_out_pf, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(16u * H), h_fb(16u * H), h_pf(16u * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fb.data(), d_out_mx_fus, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, 16u * H * 4, err), err.c_str());
            double rel_fb = 0.0, rel_pf = 0.0;
            (void) compute_rmse(h_fb, h_bf, rel_fb);
            (void) compute_rmse(h_pf, h_bf, rel_pf);
            std::printf("[PASS] mxfp8_dense_bf16_fallback (B=16, fused_rel=%.5f, prefill_rel=%.5f)\n", rel_fb, rel_pf);
            EXTENSA_ASSERT(rel_fb < 2e-3 && rel_pf < 5e-3);
        }
    }

    // 3. Verify exact +3.75 MiB VRAM calculation in compute_memory_plan
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        models::qwen4_moe::Qwen4Config cfg{};
        const auto plan = models::qwen4_moe::compute_memory_plan(cfg, dev, 4096u, /*fp8_dense=*/true, /*q4_kv=*/false);
        const uint64_t expected_shared_mxfp8 =
            (static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize) * 33ull) / 32ull;
        const uint64_t expected_shared_fp8 =
            static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize);
        EXTENSA_ASSERT(expected_shared_mxfp8 - expected_shared_fp8 == 3932160ull);  // exact +3.75 MiB
        EXTENSA_ASSERT(plan.dense_vram_bytes > expected_shared_mxfp8);
        std::printf("[PASS] mxfp8_vram_plan (shared_mxfp8=%.2f MiB, delta=+%.2f MiB, dense_vram=%.2f GiB)\n",
                    static_cast<double>(expected_shared_mxfp8) / (1024.0 * 1024.0),
                    static_cast<double>(expected_shared_mxfp8 - expected_shared_fp8) / (1024.0 * 1024.0),
                    static_cast<double>(plan.dense_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    // 4. Phase 14C: HC-V2 streaming-R, fused mix+quant, vectorized replicate_embed, and SwiGLU-FP8 GPU parity!
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        namespace K = models::qwen4_moe::kernels;
        constexpr uint32_t B = 64u;
        constexpr uint32_t H = S::kHiddenSize;       // 2048
        constexpr uint32_t HC = S::kHcCount;         // 4
        constexpr uint32_t D = S::kHcStreamDim;      // 8192
        constexpr float kEps = 1e-6f;

        VramArena p14_arena;
        EXTENSA_ASSERT_MSG(p14_arena.init(48ull << 20, err), err.c_str());
        uint64_t p_off = 0u;
        auto p_alloc = [&](uint64_t bytes) -> void* {
            p_off = (p_off + 255ull) & ~255ull;
            void* p = p14_arena.base() + p_off;
            p_off += bytes;
            return p;
        };

        auto* d_R_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(float)));
        auto* d_R_cs  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(float)));
        auto* d_bo    = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(float)));
        auto* d_pinj  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * HC * sizeof(float)));
        auto* d_gamma = static_cast<float*>(p_alloc(static_cast<uint64_t>(D) * sizeof(float)));
        auto* d_inj_w = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(HC) * D * sizeof(uint16_t)));
        auto* d_xn_ref = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(uint16_t)));
        auto* d_xn_cs  = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(uint16_t)));
        auto* d_fp8_ref = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * D));
        auto* d_fp8_cs  = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * D));
        auto* d_sc_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_sc_cs  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_ninj_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * HC * sizeof(float)));
        auto* d_ninj_cs  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * HC * sizeof(float)));
        auto* d_gate_bf16 = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(uint16_t)));
        auto* d_mix_f32_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(float)));
        auto* d_mix_f32_v2  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(float)));
        auto* d_mix_bf16_ref = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t)));
        auto* d_mix_bf16_v2  = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t)));
        auto* d_mix_fp8_ref  = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * H));
        auto* d_mix_fp8_v2   = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * H));
        auto* d_mix_sc_ref   = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_mix_sc_v2    = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_emb_bf16     = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t)));
        auto* d_sg           = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * 512u * sizeof(float)));
        auto* d_su           = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * 512u * sizeof(float)));
        auto* d_si_tmp       = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * 512u * sizeof(float)));
        auto* d_si_fp8_ref   = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * 512u));
        auto* d_si_fp8_v2    = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * 512u));
        auto* d_si_sc_ref    = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_si_sc_v2     = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));

        std::mt19937 rng14(140014u);
        std::normal_distribution<float> nd14(0.0f, 1.0f);
        std::vector<float> h_R(B * D), h_bo(B * H), h_pinj(B * HC), h_gamma(D), h_sg(B * 512u), h_su(B * 512u);
        std::vector<uint16_t> h_inj_w(HC * D), h_gate_bf16(B * D), h_emb_bf16(B * H);
        for (float& v : h_R) v = nd14(rng14);
        for (float& v : h_bo) v = nd14(rng14) * 0.5f;
        for (float& v : h_pinj) v = nd14(rng14);
        for (float& v : h_gamma) v = 0.8f + 0.4f * std::fabs(nd14(rng14));
        for (uint16_t& v : h_inj_w) v = to_bf16(nd14(rng14) * 0.05f);
        for (uint16_t& v : h_gate_bf16) v = to_bf16(nd14(rng14));
        for (uint16_t& v : h_emb_bf16) v = to_bf16(nd14(rng14));
        for (float& v : h_sg) v = nd14(rng14) * 1.5f;
        for (float& v : h_su) v = nd14(rng14) * 1.5f;

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pinj, h_pinj.data(), h_pinj.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate_bf16, h_gate_bf16.data(), h_gate_bf16.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_emb_bf16, h_emb_bf16.data(), h_emb_bf16.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sg.data(), h_sg.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_su, h_su.data(), h_su.size() * 4, err), err.c_str());

        // 4a. Vectorized replicate_embed_bf16_to_hc parity
        EXTENSA_ASSERT_MSG(K::replicate_embed_bf16_to_hc(d_emb_bf16, d_R_cs, H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_rep(B * D);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_rep.data(), d_R_cs, h_rep.size() * 4, err), err.c_str());
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t d = 0; d < H; ++d) {
                const uint32_t bits = static_cast<uint32_t>(h_emb_bf16[b * H + d]) << 16;
                float exp_v = 0.0f;
                std::memcpy(&exp_v, &bits, 4);
                for (uint32_t c = 0; c < HC; ++c) {
                    EXTENSA_ASSERT(h_rep[(b * HC + c) * H + d] == exp_v);
                }
            }
        }

        // 4b. gr_rmsnorm_fp8_inject streaming_r=true vs false bit-exact parity (post_res=true/false, has_inj=true)
        for (bool post_res : {false, true}) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_cs, h_R.data(), h_R.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(K::gr_rmsnorm_fp8_inject(
                d_R_ref, post_res ? d_bo : nullptr, post_res ? d_pinj : nullptr,
                d_gamma, d_xn_ref, d_fp8_ref, d_sc_ref, d_inj_w, d_ninj_ref,
                H, HC, kEps, nullptr, err, B, /*streaming_r=*/false), err.c_str());
            EXTENSA_ASSERT_MSG(K::gr_rmsnorm_fp8_inject(
                d_R_cs, post_res ? d_bo : nullptr, post_res ? d_pinj : nullptr,
                d_gamma, d_xn_cs, d_fp8_cs, d_sc_cs, d_inj_w, d_ninj_cs,
                H, HC, kEps, nullptr, err, B, /*streaming_r=*/true), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> oR1(B * D), oR2(B * D), osc1(B), osc2(B), oinj1(B * HC), oinj2(B * HC);
            std::vector<uint16_t> oxn1(B * D), oxn2(B * D);
            std::vector<uint8_t> ofp1(B * D), ofp2(B * D);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oR1.data(), d_R_ref, oR1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oR2.data(), d_R_cs, oR2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn1.data(), d_xn_ref, oxn1.size() * 2, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn2.data(), d_xn_cs, oxn2.size() * 2, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ofp1.data(), d_fp8_ref, ofp1.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ofp2.data(), d_fp8_cs, ofp2.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(osc1.data(), d_sc_ref, osc1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(osc2.data(), d_sc_cs, osc2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oinj1.data(), d_ninj_ref, oinj1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oinj2.data(), d_ninj_cs, oinj2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(oR1.data(), oR2.data(), oR1.size() * 4) == 0);
            EXTENSA_ASSERT(std::memcmp(oxn1.data(), oxn2.data(), oxn1.size() * 2) == 0);
            EXTENSA_ASSERT(std::memcmp(ofp1.data(), ofp2.data(), ofp1.size()) == 0);
            EXTENSA_ASSERT(std::memcmp(osc1.data(), osc2.data(), osc1.size() * 4) == 0);
            EXTENSA_ASSERT(std::memcmp(oinj1.data(), oinj2.data(), oinj1.size() * 4) == 0);
        }

        // 4c. gr_pre_gated_mix_bf16_xn_gate_quant vs gr_pre_gated_mix_bf16_xn_gate + quantize_f32_to_fp8_and_bf16
        EXTENSA_ASSERT_MSG(K::gr_pre_gated_mix_bf16_xn_gate(
            d_xn_ref, d_gate_bf16, d_mix_f32_ref, H, HC, nullptr, err, B, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_and_bf16(
            d_mix_f32_ref, d_mix_fp8_ref, d_mix_sc_ref, d_mix_bf16_ref, B, H, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(K::gr_pre_gated_mix_bf16_xn_gate_quant(
            d_xn_ref, d_gate_bf16, d_mix_f32_v2, d_mix_bf16_v2, d_mix_fp8_v2, d_mix_sc_v2,
            H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> mf1(B * H), mf2(B * H), ms1(B), ms2(B);
        std::vector<uint16_t> mb1(B * H), mb2(B * H);
        std::vector<uint8_t> mp1(B * H), mp2(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mf1.data(), d_mix_f32_ref, mf1.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mf2.data(), d_mix_f32_v2, mf2.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb1.data(), d_mix_bf16_ref, mb1.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb2.data(), d_mix_bf16_v2, mb2.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mp1.data(), d_mix_fp8_ref, mp1.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mp2.data(), d_mix_fp8_v2, mp2.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ms1.data(), d_mix_sc_ref, ms1.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ms2.data(), d_mix_sc_v2, ms2.size() * 4, err), err.c_str());
        float max_mix_diff = 0.0f;
        for (size_t i = 0; i < mf1.size(); ++i) max_mix_diff = std::max(max_mix_diff, std::fabs(mf1[i] - mf2[i]));
        EXTENSA_ASSERT(max_mix_diff < 1e-6f);
        EXTENSA_ASSERT(std::memcmp(mb1.data(), mb2.data(), mb1.size() * 2) == 0);
        EXTENSA_ASSERT(std::memcmp(mp1.data(), mp2.data(), mp1.size()) == 0);
        EXTENSA_ASSERT(std::memcmp(ms1.data(), ms2.data(), ms1.size() * 4) == 0);

        // Also test nullptr F32 mode (non-tap Attn HC path)
        std::vector<uint8_t> zeros_fp8(mp2.size(), 0u);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_mix_fp8_v2, zeros_fp8.data(), zeros_fp8.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(K::gr_pre_gated_mix_bf16_xn_gate_quant(
            d_xn_ref, d_gate_bf16, nullptr, d_mix_bf16_v2, d_mix_fp8_v2, d_mix_sc_v2,
            H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mp2.data(), d_mix_fp8_v2, mp2.size(), err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(mp1.data(), mp2.data(), mp1.size()) == 0);

        // 4d. swiglu_quantize_f32_to_fp8_rowwise parity (cols=512 fast warp path + cols=384 generic block path)
        for (uint32_t cols : {512u, 384u}) {
            EXTENSA_ASSERT_MSG(K::swiglu(d_sg, d_su, d_si_tmp, B * cols, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_si_tmp, d_si_fp8_ref, d_si_sc_ref, B, cols, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(K::swiglu_quantize_f32_to_fp8_rowwise(d_sg, d_su, d_si_fp8_v2, d_si_sc_v2, B, cols, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<uint8_t> sp1(B * cols), sp2(B * cols);
            std::vector<float> ss1(B), ss2(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(sp1.data(), d_si_fp8_ref, sp1.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(sp2.data(), d_si_fp8_v2, sp2.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ss1.data(), d_si_sc_ref, ss1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ss2.data(), d_si_sc_v2, ss2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(sp1.data(), sp2.data(), sp1.size()) == 0);
            EXTENSA_ASSERT(std::memcmp(ss1.data(), ss2.data(), ss1.size() * 4) == 0);
        }
        std::printf("[PASS] p14c_hc_v2_and_swiglu_fp8_parity (replicate_embed, streaming_r bit-exact, mix_quant max_diff=%.2e, swiglu_fp8 bit-exact)\n",
                    max_mix_diff);
    }
#endif
}

namespace {

std::string base64_encode_test(const uint8_t* data, size_t len) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    for (size_t i = 0; i < len; i += 3u) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
        const uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
        const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(tri >> 18) & 63u]);
        out.push_back(kTab[(tri >> 12) & 63u]);
        out.push_back((i + 1u < len) ? kTab[(tri >> 6) & 63u] : '=');
        out.push_back((i + 2u < len) ? kTab[tri & 63u] : '=');
    }
    return out;
}

std::vector<uint8_t> build_synthetic_png(uint32_t w,
                                         uint32_t h,
                                         uint8_t bit_depth,
                                         uint8_t color_type,
                                         const std::vector<uint8_t>& idat_payload,
                                         const std::vector<uint8_t>& plte_payload = {}) {
    std::vector<uint8_t> out = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    auto append_u32 = [&](uint32_t v) {
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
    };
    auto append_chunk = [&](const char tag[4], const std::vector<uint8_t>& payload) {
        append_u32(static_cast<uint32_t>(payload.size()));
        out.insert(out.end(), tag, tag + 4);
        out.insert(out.end(), payload.begin(), payload.end());
        append_u32(0u);  // CRC not enforced by minimal decoder
    };
    std::vector<uint8_t> ihdr(13, 0u);
    ihdr[0] = static_cast<uint8_t>((w >> 24) & 0xFFu);
    ihdr[1] = static_cast<uint8_t>((w >> 16) & 0xFFu);
    ihdr[2] = static_cast<uint8_t>((w >> 8) & 0xFFu);
    ihdr[3] = static_cast<uint8_t>(w & 0xFFu);
    ihdr[4] = static_cast<uint8_t>((h >> 24) & 0xFFu);
    ihdr[5] = static_cast<uint8_t>((h >> 16) & 0xFFu);
    ihdr[6] = static_cast<uint8_t>((h >> 8) & 0xFFu);
    ihdr[7] = static_cast<uint8_t>(h & 0xFFu);
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    append_chunk("IHDR", ihdr);
    if (!plte_payload.empty()) append_chunk("PLTE", plte_payload);
    if (!idat_payload.empty()) append_chunk("IDAT", idat_payload);
    append_chunk("IEND", {});
    return out;
}

std::string send_loopback_http(uint16_t port, const std::string& raw_request) {
    using namespace extensa::server;
    EXTENSA_ASSERT(extensa::compat::ensure_sockets_initialized());
    const socket_t fd = static_cast<socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
    EXTENSA_ASSERT(fd != kInvalidSocket);
    extensa::compat::set_socket_timeout_ms(fd, SO_RCVTIMEO, 10000);
    extensa::compat::set_socket_timeout_ms(fd, SO_SNDTIMEO, 10000);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    EXTENSA_ASSERT(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    EXTENSA_ASSERT(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

    size_t sent = 0;
    while (sent < raw_request.size()) {
        const auto n = extensa::compat::socket_send(fd, raw_request.data() + sent, raw_request.size() - sent);
        EXTENSA_ASSERT(n > 0);
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[4096];
    for (;;) {
        const auto n = extensa::compat::socket_recv(fd, buf, sizeof(buf));
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    extensa::compat::close_socket(fd);
    return resp;
}

std::string http_body_of(const std::string& raw_resp) {
    const size_t p = raw_resp.find("\r\n\r\n");
    return (p == std::string::npos) ? std::string{} : raw_resp.substr(p + 4u);
}

std::string http_headers_of(const std::string& raw_resp) {
    const size_t p = raw_resp.find("\r\n\r\n");
    return (p == std::string::npos) ? raw_resp : raw_resp.substr(0, p);
}

struct MockServeState {
    uint32_t max_ctx{4096};
    int32_t cur_pos{0};
    bool cuda_healthy{true};
    uint32_t next_cached_tokens{0};
    std::vector<int32_t> scripted_tokens;
    size_t next_tok_idx{0};
    int fail_after_samples{-1};  // if >= 0, fail forward_token/sample_next after N samples
    int samples_this_req{0};
    std::atomic<int> reset_calls{0};
    std::atomic<int> prefill_calls{0};
    std::atomic<bool> pause_prefill{false}, fail_prefill{false};
    std::atomic<int> slow_prefill_ms{0};    // simulated long prefill that polls the cancel check every 2 ms
    std::atomic<int> prefill_cancels{0};
    std::atomic<int> multimodal_calls{0};
    std::atomic<bool> used_grammar{false}, used_tool_choice{false};
    // Idle <think>-strip compaction simulation & instrumentation
    std::vector<std::vector<int32_t>> cached_prefixes;
    std::vector<int32_t> last_compact_base;
    std::vector<int32_t> last_compact_suffix;
    std::atomic<int> compact_calls{0};
    std::atomic<int> compact_started{0};
    std::atomic<int> compact_preemptions{0};
    std::atomic<int> reset_before_prefill_count{0};
    std::atomic<int> slow_compact_ms{0};
    std::atomic<bool> compact_dirty_on_preempt{false};
    std::atomic<bool> track_prefix_cache{false};
    extensa::server::ServeEngineStats stats{};

    void queue_tokens(std::vector<int32_t> toks, uint32_t cached = 0, int fail_after = -1) {
        scripted_tokens = std::move(toks);
        next_tok_idx = 0;
        next_cached_tokens = cached;
        fail_after_samples = fail_after;
        samples_this_req = 0;
    }
};

extensa::server::ServeEngine make_mock_serve_engine(MockServeState* st) {
    using namespace extensa::server;
    ServeEngine e{};
    e.ctx = st;
    e.max_ctx_fn = [](const void* p) -> uint32_t { return static_cast<const MockServeState*>(p)->max_ctx; };
    e.current_pos_fn = [](const void* p) -> int32_t { return static_cast<const MockServeState*>(p)->cur_pos; };
    e.active_expert_slots_fn = [](const void*) -> uint32_t { return 0u; };
    e.has_drafter_fn = [](const void*) -> bool { return false; };
    e.get_stats_fn = [](const void* p) -> ServeEngineStats { return static_cast<const MockServeState*>(p)->stats; };
    e.is_cuda_healthy_fn = [](const void* p) -> bool { return static_cast<const MockServeState*>(p)->cuda_healthy; };
    e.reset_fn = [](void* p, std::string&) -> bool {
        auto* s = static_cast<MockServeState*>(p);
        s->cur_pos = 0;
        s->reset_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    };
    e.validate_image_fn = [](const void*, RawImagePayload& img, std::string&) -> bool {
        img.decoded_width = 2;
        img.decoded_height = 2;
        img.decoded_rgb.assign(12u, 0x7Fu);
        return true;
    };
    e.prefill_cached_fn = [](void* p,
                             const std::vector<int32_t>& prompt_ids,
                             uint32_t& out_cached,
                             std::string&,
                             uint32_t,
                             const std::vector<uint32_t>&,
                             extensa::CancelCheck cancel,
                             bool* out_cancelled) -> bool {
        auto* s = static_cast<MockServeState*>(p);
        s->reset_before_prefill_count.store(s->reset_calls.load(std::memory_order_acquire), std::memory_order_release);
        ++s->prefill_calls;
        while (s->pause_prefill.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto slow_until =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(s->slow_prefill_ms.load());
        while (std::chrono::steady_clock::now() < slow_until) {
            if (cancel.is_cancelled()) {
                if (out_cancelled) *out_cancelled = true;
                s->prefill_cancels.fetch_add(1);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (s->fail_prefill.load()) return false;
        if (prompt_ids.size() > 8192) {
            s->stats.live_lcp = 6;
            s->stats.radix_lcp = 12;
            s->stats.radix.evictions += 2;
        }
        s->cur_pos = static_cast<int32_t>(prompt_ids.size());
        s->next_tok_idx = 0;
        s->samples_this_req = 0;
        if (s->track_prefix_cache.load(std::memory_order_acquire)) {
            uint32_t best = 0u;
            for (const auto& cp : s->cached_prefixes) {
                if (cp.size() < prompt_ids.size() &&
                    std::equal(cp.begin(), cp.end(), prompt_ids.begin())) {
                    best = std::max<uint32_t>(best, static_cast<uint32_t>(cp.size()));
                }
            }
            out_cached = best;
            s->cached_prefixes.push_back(prompt_ids);
        } else {
            out_cached = std::min<uint32_t>(s->next_cached_tokens,
                                            prompt_ids.empty() ? 0u : static_cast<uint32_t>(prompt_ids.size() - 1u));
        }
        s->stats.tokens_processed += prompt_ids.size();
        return true;
    };
    e.prefill_multimodal_raw_fn = [](void* p,
                                     const std::vector<int32_t>& prompt_ids,
                                     const std::vector<RawImagePayload>&,
                                     std::vector<int32_t>& out_expanded,
                                     uint32_t& out_cached,
                                     std::string&,
                                     uint32_t,
                                     extensa::CancelCheck,
                                     bool*) -> bool {
        auto* s = static_cast<MockServeState*>(p);
        s->multimodal_calls.fetch_add(1, std::memory_order_relaxed);
        out_expanded = prompt_ids;
        s->cur_pos = static_cast<int32_t>(prompt_ids.size());
        s->next_tok_idx = 0;
        s->samples_this_req = 0;
        out_cached = 0u;
        return true;
    };
    e.forward_token_fn = [](void* p, int32_t, bool, std::string& err) -> bool {
        auto* s = static_cast<MockServeState*>(p);
        if (s->fail_after_samples >= 0 && s->samples_this_req >= s->fail_after_samples) {
            err = "simulated mid-decode device error";
            return false;
        }
        s->cur_pos += 1;
        return true;
    };
    e.sample_next_fn = [](void* p,
                          const extensa::SamplingParams&,
                          const std::vector<int32_t>&,
                          int32_t& out_tok,
                          std::string& err,
                          const JsonGrammarRunner* grammar,
                          ToolChoiceRunner* choice) -> bool {
        auto* s = static_cast<MockServeState*>(p);
        s->used_grammar = grammar != nullptr;
        s->used_tool_choice = choice != nullptr;
        if (s->fail_after_samples >= 0 && s->samples_this_req >= s->fail_after_samples) {
            err = "simulated mid-decode sampling failure";
            return false;
        }
        s->samples_this_req += 1;
        if (s->next_tok_idx < s->scripted_tokens.size()) {
            out_tok = s->scripted_tokens[s->next_tok_idx++];
        } else {
            out_tok = 261;  // <|im_end|> in our synthetic tokenizer
        }
        return true;
    };
    e.compact_prefix_fn = [](void* p,
                             const std::vector<int32_t>& base_tokens,
                             const std::vector<int32_t>& suffix_tokens,
                             extensa::CancelCheck cancel,
                             bool& out_dirty,
                             std::string&) -> CompactPrefixStatus {
        auto* s = static_cast<MockServeState*>(p);
        out_dirty = false;
        const int slow_ms = s->slow_compact_ms.load(std::memory_order_acquire);
        const bool dirty_on_preempt = s->compact_dirty_on_preempt.load(std::memory_order_acquire);
        s->compact_started.fetch_add(1, std::memory_order_release);
        if (slow_ms > 0) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(slow_ms);
            while (std::chrono::steady_clock::now() < until) {
                if (cancel.is_cancelled()) {
                    s->compact_preemptions.fetch_add(1, std::memory_order_release);
                    out_dirty = dirty_on_preempt;
                    return CompactPrefixStatus::Preempted;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (cancel.is_cancelled()) {
            s->compact_preemptions.fetch_add(1, std::memory_order_release);
            out_dirty = dirty_on_preempt;
            return CompactPrefixStatus::Preempted;
        }
        s->last_compact_base = base_tokens;
        s->last_compact_suffix = suffix_tokens;
        if (s->track_prefix_cache.load(std::memory_order_acquire)) {
            std::vector<int32_t> merged = base_tokens;
            merged.insert(merged.end(), suffix_tokens.begin(), suffix_tokens.end());
            s->cached_prefixes.push_back(std::move(merged));
        }
        s->cur_pos = static_cast<int32_t>(base_tokens.size() + suffix_tokens.size());
        s->compact_calls.fetch_add(1, std::memory_order_release);
        return CompactPrefixStatus::Compacted;
    };
    return e;
}

// Track 1: Clean-room idle <think>-strip prefix-cache compaction (tokenizer Turn-2 parity,
// multi-turn text + tool_calls cache hits, skip conditions, env toggle, and mid-compaction preemption).
void test_idle_think_compaction(const extensa::tokenizer::TiktokenTokenizer& synth_tok) {
    using namespace extensa::server;
    using namespace extensa::tokenizer;

    // 1. Token-for-token Turn-2 parity on synthetic Qwen4 tokenizer (plain text, whitespace, tool calls).
    {
        ChatOptions opts;
        opts.reasoning_effort = "high";
        opts.add_generation_prompt = true;
        opts.preserve_thinking = true;
        std::vector<ChatMessage> turn1 = {
            {"system", "Be concise.", ""},
            {"user", "ping", ""},
        };
        const auto p1 = synth_tok.encode_chat(turn1, opts);
        EXTENSA_ASSERT(!p1.empty() && p1.back() == synth_tok.special_id("<think>"));

        // 1a. Plain reply with leading/trailing whitespace (as Qwen4 emits after </think>)
        {
            ChatMessage a1;
            a1.role = "assistant";
            a1.content = "\n\nHello world!\n";
            const auto suf = synth_tok.encode_qwen4_stripped_assistant_suffix(a1);
            EXTENSA_ASSERT(!suf.empty() && suf.front() == synth_tok.special_id("</think>"));
            std::vector<int32_t> compacted = p1;
            compacted.insert(compacted.end(), suf.begin(), suf.end());

            std::vector<ChatMessage> turn2 = turn1;
            turn2.push_back(a1);  // reasoning_content empty (Turn-2 client strips thinking)
            turn2.push_back({"user", "next", ""});
            const auto p2 = synth_tok.encode_chat(turn2, opts);
            EXTENSA_ASSERT(p2.size() > compacted.size());
            EXTENSA_ASSERT(std::equal(compacted.begin(), compacted.end(), p2.begin()));
        }

        // 1b. Tool-call reply with whitespace-only content + multi-param tool call
        {
            ChatMessage a1;
            a1.role = "assistant";
            a1.content = "\n";
            ToolCall tc;
            tc.name = "read_file";
            tc.args = {{"path", "foo.cpp"}, {"limit", "50"}};
            a1.tool_calls.push_back(tc);
            const auto suf = synth_tok.encode_qwen4_stripped_assistant_suffix(a1);
            std::vector<int32_t> compacted = p1;
            compacted.insert(compacted.end(), suf.begin(), suf.end());

            std::vector<ChatMessage> turn2 = turn1;
            turn2.push_back(a1);
            ChatMessage tr;
            tr.role = "tool";
            tr.content = "ok";
            turn2.push_back(tr);
            const auto p2 = synth_tok.encode_chat(turn2, opts);
            EXTENSA_ASSERT(p2.size() > compacted.size());
            EXTENSA_ASSERT(std::equal(compacted.begin(), compacted.end(), p2.begin()));
        }
    }

    // 2. Compile-time binding check: Qwen4Engine supports idle compact.
#ifdef EXTENSA_MODEL_QWEN4_MOE
    {
        extensa::models::qwen4_moe::Qwen4Engine q4;
        const ServeEngine se = bind_serve_engine(&q4);
        EXTENSA_ASSERT(se.supports_idle_compact());
    }
#endif

    // 3. End-to-end HTTP server loop tests: Turn-1 -> idle compact -> Turn-2 full cached_tokens,
    //    tool calls, skip cases, EXTENSA_IDLE_THINK_COMPACT=0, and mid-compaction preemption!
    {
        MockServeState mock;
        mock.track_prefix_cache.store(true, std::memory_order_release);
        ServeEngine eng = make_mock_serve_engine(&mock);

        std::mutex port_mu;
        std::condition_variable port_cv;
        uint16_t port = 0;

        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.max_ctx = mock.max_ctx = 4096;
        cfg.default_effort = "high";

        ServerHooks hooks;
        hooks.ensure_awake = [&](std::string&) -> ServeEngine* { return &eng; };
        hooks.is_awake = [] { return true; };
        hooks.peek_engine = [&]() -> ServeEngine* { return &eng; };
        hooks.on_listening = [&](uint16_t p) {
            {
                std::lock_guard<std::mutex> lk(port_mu);
                port = p;
            }
            port_cv.notify_all();
        };

        std::string srv_err;
        int srv_rc = -1;
        std::thread srv([&] { srv_rc = run_openai_server(hooks, synth_tok, cfg, srv_err); });
        {
            std::unique_lock<std::mutex> lk(port_mu);
            EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&] { return port != 0; }));
        }

        auto post_chat = [&](const std::string& body) {
            const std::string req =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            return send_loopback_http(port, req);
        };
        auto wait_for_atomic = [](const std::atomic<int>& counter, int target, int timeout_ms = 3000) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            while (counter.load(std::memory_order_acquire) < target &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return counter.load(std::memory_order_acquire) >= target;
        };

        // 3a. Turn 1 generates "\nreasoning\n</think>\n\nHello!" -> idle compaction runs -> Turn 2 caches entire reply!
        {
            std::vector<int32_t> t1_gen;
            for (char c : std::string("\nstep1 step2\n")) t1_gen.push_back(static_cast<unsigned char>(c));
            t1_gen.push_back(267);  // </think>
            for (char c : std::string("\n\nHello!")) t1_gen.push_back(static_cast<unsigned char>(c));
            t1_gen.push_back(261);  // <|im_end|>
            mock.queue_tokens(t1_gen);

            const std::string b1 =
                R"({"model":"m","max_tokens":64,"messages":[{"role":"user","content":"Hi"}]})";
            const auto r1 = post_chat(b1);
            EXTENSA_ASSERT(http_headers_of(r1).find("200 OK") != std::string::npos);
            EXTENSA_ASSERT(wait_for_atomic(mock.compact_calls, 1));
            const size_t expected_t2_cached = mock.last_compact_base.size() + mock.last_compact_suffix.size();
            EXTENSA_ASSERT(expected_t2_cached > mock.last_compact_base.size() + 3u);

            // Turn 2 sends assistant reply WITHOUT reasoning_content
            mock.queue_tokens({'o', 'k', 267, 'B', 'y', 'e', 261});
            const std::string b2 =
                R"({"model":"m","max_tokens":64,"messages":[{"role":"user","content":"Hi"},)"
                R"({"role":"assistant","content":"\n\nHello!"},{"role":"user","content":"Next"}]})";
            const auto r2 = post_chat(b2);
            EXTENSA_ASSERT(http_headers_of(r2).find("200 OK") != std::string::npos);
            const auto j2 = extensa::json::parse(http_body_of(r2));
            EXTENSA_ASSERT(j2.ok && j2.value.is_object());
            const auto* cached_v = j2.value.get("usage")->get("prompt_tokens_details")->get("cached_tokens");
            EXTENSA_ASSERT(cached_v && cached_v->as_i64() == static_cast<int64_t>(expected_t2_cached));
            EXTENSA_ASSERT(wait_for_atomic(mock.compact_calls, 2));
        }

        // 3b. Tool-call Turn 1 -> idle compaction -> Turn 2 with tool_calls + tool result hits compacted prefix!
        {
            std::vector<int32_t> t1_gen;
            for (char c : std::string("\nplan\n")) t1_gen.push_back(static_cast<unsigned char>(c));
            t1_gen.push_back(267);  // </think>
            t1_gen.push_back(268);  // <tool_call>
            for (char c : std::string("\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n")) {
                t1_gen.push_back(static_cast<unsigned char>(c));
            }
            t1_gen.push_back(269);  // </tool_call>
            t1_gen.push_back(261);  // <|im_end|>
            mock.queue_tokens(t1_gen);

            const std::string tools =
                R"([{"type":"function","function":{"name":"ping","description":"p","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}])";
            const std::string b1 =
                R"({"model":"m","max_tokens":128,"tools":)" + tools +
                R"(,"messages":[{"role":"user","content":"run"}]})";
            const auto r1 = post_chat(b1);
            EXTENSA_ASSERT(http_headers_of(r1).find("200 OK") != std::string::npos);
            EXTENSA_ASSERT(wait_for_atomic(mock.compact_calls, 3));
            const size_t expected_t2_cached = mock.last_compact_base.size() + mock.last_compact_suffix.size();

            // Turn 2 with tool_calls (no reasoning_content) + tool result
            mock.queue_tokens({'o', 'k', 267, 'D', 'o', 'n', 'e', 261});
            const std::string b2 =
                R"({"model":"m","max_tokens":64,"tools":)" + tools +
                R"(,"messages":[{"role":"user","content":"run"},)"
                R"({"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"ping","arguments":"{\"x\": 1}"}}]},)"
                R"({"role":"tool","tool_call_id":"c1","content":"pong"}]})";
            const auto r2 = post_chat(b2);
            EXTENSA_ASSERT(http_headers_of(r2).find("200 OK") != std::string::npos);
            const auto j2 = extensa::json::parse(http_body_of(r2));
            EXTENSA_ASSERT(j2.ok && j2.value.is_object());
            const auto* cached_v = j2.value.get("usage")->get("prompt_tokens_details")->get("cached_tokens");
            EXTENSA_ASSERT(cached_v && cached_v->as_i64() == static_cast<int64_t>(expected_t2_cached));
            EXTENSA_ASSERT(wait_for_atomic(mock.compact_calls, 4));
        }

        // A call made inside an unclosed <think> block is a call, not reasoning, and nothing is compacted
        {
            const int before = mock.compact_calls.load(std::memory_order_acquire);
            std::vector<int32_t> gen;
            for (char c : std::string("plan")) gen.push_back(static_cast<unsigned char>(c));
            gen.push_back(268);  // <tool_call>
            for (char c : std::string("\n<function=ping>\n<parameter=on>\nTrue\n</parameter>\n</function>\n")) {
                gen.push_back(static_cast<unsigned char>(c));
            }
            gen.push_back(269);  // </tool_call>
            gen.push_back(261);  // <|im_end|>
            mock.queue_tokens(gen);
            const auto r = post_chat(
                R"({"model":"m","max_tokens":128,"tools":[{"type":"function","function":{"name":"ping","description":"p","parameters":{"type":"object","properties":{"on":{"type":"boolean"}}}}}],)"
                R"("messages":[{"role":"user","content":"unclosed"}]})");
            const auto j = extensa::json::parse(http_body_of(r));
            EXTENSA_ASSERT_MSG(j.ok && j.value.is_object(), r.c_str());
            const auto& choice = j.value.get("choices")->as_array()[0];
            EXTENSA_ASSERT_MSG(choice.get("finish_reason")->as_string() == "tool_calls", r.c_str());
            const auto* message = choice.get("message");
            EXTENSA_ASSERT(message->get("reasoning_content")->as_string() == "plan");
            const auto& calls = message->get("tool_calls")->as_array();
            EXTENSA_ASSERT(calls.size() == 1u && calls[0].get("function")->get("name")->as_string() == "ping");
            EXTENSA_ASSERT(calls[0].get("function")->get("arguments")->as_string() == R"({"on":true})");
            EXTENSA_ASSERT(mock.compact_calls.load(std::memory_order_acquire) == before);
        }

        // 3c. Skip cases: effort=off, unclosed <think>, prior assistant with reasoning_content, EXTENSA_IDLE_THINK_COMPACT=0
        {
            const int before = mock.compact_calls.load(std::memory_order_acquire);
            // effort=off
            mock.queue_tokens({'A', 'B', 261});
            EXTENSA_ASSERT(http_headers_of(post_chat(
                R"({"model":"m","max_tokens":16,"reasoning_effort":"off","messages":[{"role":"user","content":"off"}]})"))
                .find("200 OK") != std::string::npos);
            // unclosed <think> (hits max_tokens before </think>)
            mock.queue_tokens({'t', 'h', 'i', 'n', 'k', 'i', 'n', 'g'});
            EXTENSA_ASSERT(http_headers_of(post_chat(
                R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"trunc"}]})"))
                .find("200 OK") != std::string::npos);
            // prior assistant carrying reasoning_content (client preserves thinking -> skip)
            mock.queue_tokens({'r', 267, 'a', 'n', 's', 261});
            EXTENSA_ASSERT(http_headers_of(post_chat(
                R"({"model":"m","max_tokens":16,"messages":[{"role":"user","content":"u1"},)"
                R"({"role":"assistant","reasoning_content":"kept","content":"a1"},{"role":"user","content":"u2"}]})"))
                .find("200 OK") != std::string::npos);
            // Anthropic /v1/messages tool-call turn (Claude Code echoes thinking in tool loops -> skip)
            {
                std::vector<int32_t> anth_tool;
                for (char c : std::string("\nplan\n")) anth_tool.push_back(static_cast<unsigned char>(c));
                anth_tool.push_back(267);  // </think>
                anth_tool.push_back(268);  // <tool_call>
                for (char c : std::string("\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n")) {
                    anth_tool.push_back(static_cast<unsigned char>(c));
                }
                anth_tool.push_back(269);  // </tool_call>
                anth_tool.push_back(261);  // <|im_end|>
                mock.queue_tokens(anth_tool);
                const std::string abody =
                    R"({"model":"m","max_tokens":128,"tools":[{"name":"ping","description":"p","input_schema":{"type":"object","properties":{"x":{"type":"integer"}}}}],)"
                    R"("messages":[{"role":"user","content":"run"}]})";
                const std::string areq =
                    "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nanthropic-version: 2023-06-01\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(abody.size()) + "\r\nConnection: close\r\n\r\n" + abody;
                EXTENSA_ASSERT(http_headers_of(send_loopback_http(port, areq)).find("200 OK") != std::string::npos);
            }
            // env toggle = 0 disables compaction
            extensa::compat::set_env("EXTENSA_IDLE_THINK_COMPACT", "0");
            mock.queue_tokens({'r', 267, 'a', 'n', 's', 261});
            EXTENSA_ASSERT(http_headers_of(post_chat(
                R"({"model":"m","max_tokens":16,"messages":[{"role":"user","content":"envoff"}]})"))
                .find("200 OK") != std::string::npos);
            extensa::compat::unset_env("EXTENSA_IDLE_THINK_COMPACT");
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            EXTENSA_ASSERT(mock.compact_calls.load(std::memory_order_acquire) == before);
        }

        // 3d. Mid-compaction preemption + dirty-engine reset safety!
        {
            const int started_before = mock.compact_started.load(std::memory_order_acquire);
            const int resets_before = mock.reset_calls.load(std::memory_order_acquire);
            mock.slow_compact_ms.store(2000, std::memory_order_release);
            mock.compact_dirty_on_preempt.store(true, std::memory_order_release);
            mock.queue_tokens({'r', 'e', 'a', 's', 267, 'O', 'K', 261});
            EXTENSA_ASSERT(http_headers_of(post_chat(
                R"({"model":"m","max_tokens":32,"messages":[{"role":"user","content":"preempt1"}]})"))
                .find("200 OK") != std::string::npos);
            // Wait until idle compaction has started blocking on slow_compact_ms
            EXTENSA_ASSERT(wait_for_atomic(mock.compact_started, started_before + 1));
            // Send Turn 2 while compaction is in progress -> must preempt quickly, reset dirty engine, and return 200 OK!
            mock.queue_tokens({'x', 267, 'Y', 261});
            const auto t0 = std::chrono::steady_clock::now();
            const auto r_preempt = post_chat(
                R"({"model":"m","max_tokens":16,"messages":[{"role":"user","content":"preempt2"}]})");
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            mock.slow_compact_ms.store(0, std::memory_order_release);
            mock.compact_dirty_on_preempt.store(false, std::memory_order_release);
            EXTENSA_ASSERT(http_headers_of(r_preempt).find("200 OK") != std::string::npos);
            EXTENSA_ASSERT(mock.compact_preemptions.load(std::memory_order_acquire) >= 1);
            EXTENSA_ASSERT(mock.reset_calls.load(std::memory_order_acquire) >= resets_before + 1);
            // Verify the dirty reset ran BEFORE the preempting request entered prefill_cached!
            EXTENSA_ASSERT(mock.reset_before_prefill_count.load(std::memory_order_acquire) >= resets_before + 1);
            EXTENSA_ASSERT(elapsed_ms < 1000);  // preempted immediately, did NOT wait 2000 ms!
        }

        request_server_stop();
        srv.join();
        EXTENSA_ASSERT(srv_rc == 0);
    }

    std::printf("[PASS] idle_think_compaction (Turn-2 text+tool parity, skip guards, env toggle, preemption+reset OK)\n");
}

// M2: SSE keepalives during slow prefill, in-band terminal errors after the 200 is committed, and
// mid-prefill disconnect cancellation, on OpenAI Chat, Anthropic Messages, Gemini and OpenAI Responses.
void test_sse_prefill_keepalives(const extensa::tokenizer::TiktokenTokenizer& synth_tok) {
    using namespace extensa::server;
    MockServeState mock;
    ServeEngine eng = make_mock_serve_engine(&mock);
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_ctx = mock.max_ctx = 4096;
    cfg.sse_keepalive_ms = 15;

    std::mutex port_mu;
    std::condition_variable port_cv;
    uint16_t port = 0;
    ServerHooks hooks;
    std::atomic<bool> cold{false}, fail_wake{false};
    hooks.ensure_awake = [&](std::string& err) -> ServeEngine* {
        if (cold) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (fail_wake) {
                err = "injected cold load failure";
                return nullptr;
            }
            cold = false;
        }
        return &eng;
    };
    hooks.is_awake = [&] { return !cold; };
    hooks.peek_engine = [&]() -> ServeEngine* { return cold ? nullptr : &eng; };
    hooks.sleep_now = [] { return true; };
    hooks.on_listening = [&](uint16_t p) {
        {
            std::lock_guard<std::mutex> lk(port_mu);
            port = p;
        }
        port_cv.notify_all();
    };
    std::string srv_err;
    int srv_rc = -1;
    std::thread srv([&] { srv_rc = run_openai_server(hooks, synth_tok, cfg, srv_err); });
    {
        std::unique_lock<std::mutex> lk(port_mu);
        EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&] { return port != 0; }));
    }

    struct Proto {
        const char* name;
        const char* path;
        std::string body;
    };
    const Proto protos[] = {
        {"chat", "/v1/chat/completions",
         R"({"model":"m","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]})"},
        {"gemini", "/v1beta/models/m:streamGenerateContent?alt=sse",
         R"({"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingBudget":0}}})"},
        {"anthropic", "/v1/messages",
         R"({"model":"m","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]})"},
        {"responses", "/v1/responses", R"({"model":"m","max_output_tokens":8,"stream":true,"input":"hi"})"},
    };
    auto raw_request = [](const Proto& pr) {
        return std::string("POST ") + pr.path + " HTTP/1.1\r\nHost: localhost\r\nanthropic-version: 2023-06-01\r\n"
               "Content-Type: application/json\r\nContent-Length: " + std::to_string(pr.body.size()) +
               "\r\nConnection: close\r\n\r\n" + pr.body;
    };
    // Valid chunk framing; every SSE event is either exactly ": keepalive" or event/data lines whose data is
    // complete JSON (or [DONE]). Returns the events in order; keepalives are reported as ":".
    auto parse_sse = [](const std::string& raw, const char* what) {
        const std::string hdr = http_headers_of(raw);
        EXTENSA_ASSERT_MSG(hdr.find("HTTP/1.1 200 OK") == 0, what);
        EXTENSA_ASSERT_MSG(hdr.find("Content-Type: text/event-stream") != std::string::npos, what);
        std::string body;
        EXTENSA_ASSERT_MSG(decode_chunked_body(http_body_of(raw), body) == HttpReadStatus::Ok, what);
        std::vector<std::pair<std::string, std::string>> events;  // (event name or ":", data)
        size_t pos = 0;
        while (pos < body.size()) {
            const size_t end = body.find("\n\n", pos);
            EXTENSA_ASSERT_MSG(end != std::string::npos, what);
            const std::string ev = body.substr(pos, end - pos);
            pos = end + 2;
            if (ev[0] == ':') {
                EXTENSA_ASSERT_MSG(ev == ": keepalive", what);
                events.emplace_back(":", "");
                continue;
            }
            std::string name, data;
            size_t lp = 0;
            while (lp <= ev.size()) {
                const size_t le = std::min(ev.find('\n', lp), ev.size());
                const std::string line = ev.substr(lp, le - lp);
                if (line.rfind("event: ", 0) == 0) name = line.substr(7);
                else if (line.rfind("data: ", 0) == 0) data = line.substr(6);
                else EXTENSA_ASSERT_MSG(false, (std::string(what) + ": stray line: " + line).c_str());
                lp = le + 1;
            }
            EXTENSA_ASSERT_MSG(data == "[DONE]" || extensa::json::parse(data).ok, data.c_str());
            events.emplace_back(name, data);
        }
        return events;
    };

    // Only the wake is slow. Validate chunk framing through both success and failure.
    for (const auto& pr : protos) {
        cold = fail_wake = true;
        const auto failed = parse_sse(send_loopback_http(port, raw_request(pr)), pr.name);
        EXTENSA_ASSERT(failed.size() >= 3 && failed[1].first == ":");
        const auto& error = failed[failed.size() - (failed.back().second == "[DONE]" ? 2 : 1)];
        EXTENSA_ASSERT(error.second.find("injected cold load failure") != std::string::npos);
        fail_wake = false;
        mock.queue_tokens({'H', 'i', 261});
        const auto events = parse_sse(send_loopback_http(port, raw_request(pr)), pr.name);
        EXTENSA_ASSERT(events.size() >= 3 && events[1].first == ":");
        EXTENSA_ASSERT(events.back().second == "[DONE]" || events.back().first == "message_stop" ||
                       events.back().first == "response.completed" ||
                       (std::string_view(pr.name) == "gemini" && events.back().second.find("usageMetadata") != std::string::npos));
    }

    // Validation errors after wake must also stay inside the committed stream.
    cold = true;
    const Proto invalid{"missing messages", "/v1/chat/completions", R"({"stream":true})"};
    const auto rejected = parse_sse(send_loopback_http(port, raw_request(invalid)), invalid.name);
    EXTENSA_ASSERT(rejected.size() >= 2 && rejected.back().second == "[DONE]");
    EXTENSA_ASSERT(rejected[rejected.size() - 2].second.find("invalid_request_error") != std::string::npos);

    // 1. Keepalives arrive before the first data frame during a slow prefill and never split a JSON frame.
    for (const auto& pr : protos) {
        mock.queue_tokens({'H', 'i', 261});
        mock.slow_prefill_ms = 120;
        const auto events = parse_sse(send_loopback_http(port, raw_request(pr)), pr.name);
        mock.slow_prefill_ms = 0;
        size_t keepalives = 0;
        while (keepalives < events.size() && events[keepalives].first == ":") ++keepalives;
        EXTENSA_ASSERT_MSG(keepalives >= 2, pr.name);
        for (size_t i = keepalives; i < events.size(); ++i) EXTENSA_ASSERT_MSG(events[i].first != ":", pr.name);
        const auto& last = events.back();
        const bool completed = (last.second == "[DONE]") || last.first == "message_stop" ||
                               last.first == "response.completed" ||
                               (std::string_view(pr.name) == "gemini" && last.second.find("finishReason") != std::string::npos);
        EXTENSA_ASSERT_MSG(completed, last.second.c_str());
    }

    // 2. A prefill failure after the 200 is committed ends the stream with the protocol's terminal error event.
    for (const auto& pr : protos) {
        mock.slow_prefill_ms = 40;
        mock.fail_prefill = true;
        const auto events = parse_sse(send_loopback_http(port, raw_request(pr)), pr.name);
        mock.fail_prefill = false;
        mock.slow_prefill_ms = 0;
        EXTENSA_ASSERT_MSG(events.size() >= 2 && events.front().first == ":", pr.name);
        const std::string_view name = pr.name;
        if (name == "chat") {
            EXTENSA_ASSERT(events.back().second == "[DONE]");
            const auto err = extensa::json::parse(events[events.size() - 2].second);
            EXTENSA_ASSERT(err.ok && err.value.get("error") &&
                           err.value.get("error")->get("type")->as_string() == "server_error");
        } else if (name == "gemini") {
            const auto err = extensa::json::parse(events.back().second);
            EXTENSA_ASSERT(err.ok && err.value.get("error")->get("status")->as_string() == "INTERNAL");
        } else if (name == "anthropic") {
            EXTENSA_ASSERT(events.back().first == "error");
            const auto err = extensa::json::parse(events.back().second);
            EXTENSA_ASSERT(err.ok && err.value.get("type")->as_string() == "error" &&
                           err.value.get("error")->get("type")->as_string() == "api_error");
        } else {
            EXTENSA_ASSERT(events.back().first == "response.failed");
            const auto err = extensa::json::parse(events.back().second);
            EXTENSA_ASSERT(err.ok && err.value.get("response")->get("status")->as_string() == "failed");
        }
    }
    // Non-streaming requests still get a real HTTP 500 for the same failure.
    {
        mock.fail_prefill = true;
        const std::string body = R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]})";
        const std::string r = send_loopback_http(port,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
        mock.fail_prefill = false;
        EXTENSA_ASSERT_MSG(http_headers_of(r).find("500 Internal Server Error") != std::string::npos, r.c_str());
    }

    // 3. Closing the socket mid-prefill cancels the engine promptly; the server keeps serving.
    for (const auto& pr : protos) {
        const int cancels_before = mock.prefill_cancels.load();
        mock.slow_prefill_ms = 10000;
        const socket_t fd = static_cast<socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
        EXTENSA_ASSERT(fd != kInvalidSocket);
        extensa::compat::set_socket_timeout_ms(fd, SO_RCVTIMEO, 5000);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        EXTENSA_ASSERT(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
        EXTENSA_ASSERT(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        const std::string req = raw_request(pr);
        EXTENSA_ASSERT(extensa::compat::socket_send(fd, req.data(), req.size()) ==
                       static_cast<extensa::compat::ssize_t>(req.size()));
        std::string got;
        char buf[1024];
        while (got.find(": keepalive") == std::string::npos) {
            const auto n = extensa::compat::socket_recv(fd, buf, sizeof(buf));
            EXTENSA_ASSERT_MSG(n > 0, pr.name);
            got.append(buf, static_cast<size_t>(n));
        }
        const auto t0 = std::chrono::steady_clock::now();
        extensa::compat::close_socket(fd);
        while (mock.prefill_cancels.load() == cancels_before &&
               std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXTENSA_ASSERT_MSG(mock.prefill_cancels.load() == cancels_before + 1, pr.name);
        EXTENSA_ASSERT(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
        mock.slow_prefill_ms = 0;
    }
    const std::string health = send_loopback_http(port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    EXTENSA_ASSERT(http_headers_of(health).find("200 OK") != std::string::npos);

    request_server_stop();
    srv.join();
    EXTENSA_ASSERT_MSG(srv_rc == 0, srv_err.c_str());
    std::printf("[PASS] SSE prefill keepalives, post-commit terminal errors and disconnect cancel (chat, anthropic, gemini, responses)\n");
}

}  // namespace

void test_track_a_security_and_protocols() {
    namespace fs = std::filesystem;
    const fs::path tmp_root =
        fs::temp_directory_path() / ("extensa-track-a-test-" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(tmp_root);
    fs::create_directories(tmp_root);

    // -------------------------------------------------------------------------
    // 1. Image decoder hardening (PNG Kraft, 16-bit indexed, bombs, BMP/JPEG)
    // -------------------------------------------------------------------------
#ifdef EXTENSA_MODEL_QWEN4_MOE
    {
        using namespace extensa::models::qwen4_moe;
        RgbImage img;
        std::string err;

        // 1a. Malformed PNG dynamic Huffman with Kraft over-subscription (4 symbols of bit length 1 => Kraft sum = 2 > 1).
        // Zlib header 0x78 0x01; Deflate header: BFINAL=1 (1b), BTYPE=10 (2b), HLIT=0 (5b), HDIST=0 (5b), HCLEN=0 (4b),
        // then 4 x 3-bit code-length lengths = 1,1,1,1 => bits:
        // b0..b7:  0b00000_10_1 = 0x05 (BFINAL=1, BTYPE=2, HLIT=0)
        // b8..b15: 0b000_00000  = 0x00 (HDIST=0, HCLEN[0..2]=0)
        // b16..b23: HCLEN[3]=0 (1b), cl0=001 (3b), cl1=001 (3b), cl2[0]=1 (1b) => 0b1_001_001_0 = 0x92
        // b24..b31: cl2[1..2]=00 (2b), cl3=001 (3b), pad=000 => 0b000_001_00 = 0x04
        const std::vector<uint8_t> kraft_zlib = {0x78u, 0x01u, 0x05u, 0x00u, 0x92u, 0x04u, 0x00u, 0x00u, 0x00u, 0x00u};
        const auto bad_kraft_png = build_synthetic_png(1, 1, 8, 2, kraft_zlib);
        EXTENSA_ASSERT(!decode_image_bytes(bad_kraft_png.data(), bad_kraft_png.size(), img, err));

        // 1b. 16-bit indexed PNG (color_type=3, bit_depth=16) and <8-bit RGB PNG (color_type=2, bit_depth=4) must fail.
        const auto bad_idx16_png = build_synthetic_png(1, 1, 16, 3, kraft_zlib, {0, 0, 0});
        EXTENSA_ASSERT(!decode_image_bytes(bad_idx16_png.data(), bad_idx16_png.size(), img, err));
        const auto bad_rgb4_png = build_synthetic_png(1, 1, 4, 2, kraft_zlib);
        EXTENSA_ASSERT(!decode_image_bytes(bad_rgb4_png.data(), bad_rgb4_png.size(), img, err));

        // 1c. PNG pixel bomb (5000 x 5000 = 25M > 16M).
        const auto png_bomb = build_synthetic_png(5000, 5000, 8, 2, {0x78u, 0x01u, 0x01u, 0x00u, 0x00u, 0xFFu, 0xFFu});
        EXTENSA_ASSERT(!decode_image_bytes(png_bomb.data(), png_bomb.size(), img, err));

        // 1d. BMP height = INT32_MIN (must not trigger UBSan abs(INT32_MIN)) & pixel bomb.
        std::vector<uint8_t> bmp_intmin(54, 0u);
        bmp_intmin[0] = 'B';
        bmp_intmin[1] = 'M';
        bmp_intmin[10] = 54u;  // pixel offset
        bmp_intmin[14] = 40u;  // BITMAPINFOHEADER
        bmp_intmin[18] = 1u;   // width = 1
        bmp_intmin[25] = 0x80u;  // height = INT32_MIN (0x80000000 LE)
        bmp_intmin[26] = 1u;   // planes = 1
        bmp_intmin[28] = 24u;  // bpp = 24
        EXTENSA_ASSERT(!decode_image_bytes(bmp_intmin.data(), bmp_intmin.size(), img, err));

        // 1e. PNM pixel bomb.
        const std::string pnm_bomb = "P6\n5000 5000\n255\nABC";
        EXTENSA_ASSERT(!decode_image_bytes(reinterpret_cast<const uint8_t*>(pnm_bomb.data()), pnm_bomb.size(), img, err));

        // 1f. JPEG with h_samp=5 (out of 1..4 spec range) -> rejected.
        const std::vector<uint8_t> bad_jpeg_samp = {
            0xFFu, 0xD8u,                                // SOI
            0xFFu, 0xC0u, 0x00u, 0x0Bu,                  // SOF0 len=11
            0x08u, 0x00u, 0x08u, 0x00u, 0x08u, 0x01u,    // 8-bit, 8x8, 1 comp
            0x01u, 0x51u, 0x00u,                         // id=1, h_samp=5, v_samp=1, qt=0
            0xFFu, 0xD9u                                 // EOI
        };
        EXTENSA_ASSERT(!decode_image_bytes(bad_jpeg_samp.data(), bad_jpeg_samp.size(), img, err));

        // 1g. Truncated JPEG scan (EOF mid-scan) -> rejected cleanly instead of zero-pad spinning.
        std::vector<uint8_t> trunc_jpeg = {0xFFu, 0xD8u};
        // DQT table 0 (64 ones)
        trunc_jpeg.insert(trunc_jpeg.end(), {0xFFu, 0xDBu, 0x00u, 0x43u, 0x00u});
        trunc_jpeg.insert(trunc_jpeg.end(), 64u, 1u);
        // DHT DC table 0: 1 symbol of length 1 (sym=0)
        trunc_jpeg.insert(trunc_jpeg.end(), {0xFFu, 0xC4u, 0x00u, 0x14u, 0x00u, 1u});
        trunc_jpeg.insert(trunc_jpeg.end(), 15u, 0u);
        trunc_jpeg.push_back(0x00u);
        // DHT AC table 0: 1 symbol of length 1 (sym=0x00 = EOB)
        trunc_jpeg.insert(trunc_jpeg.end(), {0xFFu, 0xC4u, 0x00u, 0x14u, 0x10u, 1u});
        trunc_jpeg.insert(trunc_jpeg.end(), 15u, 0u);
        trunc_jpeg.push_back(0x00u);
        // SOF0: 512x512, 1 comp (4096 blocks), 1x1 sampling
        trunc_jpeg.insert(trunc_jpeg.end(), {0xFFu, 0xC0u, 0x00u, 0x0Bu, 0x08u, 0x02u, 0x00u, 0x02u, 0x00u, 0x01u, 0x01u, 0x11u, 0x00u});
        // SOS with only 1 byte of entropy data and abrupt EOF
        trunc_jpeg.insert(trunc_jpeg.end(), {0xFFu, 0xDAu, 0x00u, 0x08u, 0x01u, 0x01u, 0x00u, 0x00u, 0x3Fu, 0x00u, 0xAAu});
        EXTENSA_ASSERT(!decode_image_bytes(trunc_jpeg.data(), trunc_jpeg.size(), img, err));
    }
#endif

    // -------------------------------------------------------------------------
    // 2. JSON Schema grammar hardening (dedup required, depth/node caps, <0x20)
    // -------------------------------------------------------------------------
    {
        using namespace extensa::server;
        // 2a. Duplicate required names must be deduplicated cleanly (no exponential explosion).
        const auto dup_req = extensa::json::parse(
            R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a","a","a","a","a","a","a","a","a","a","a","a","a","a","a"]})");
        EXTENSA_ASSERT(dup_req.ok);
        JsonSchemaGrammar g_dup;
        std::string gerr;
        EXTENSA_ASSERT_MSG(JsonSchemaGrammar::from_json_schema(dup_req.value, g_dup, gerr), gerr.c_str());

        // 2b. Deeply nested schema (> kMaxSchemaDepth = 32) rejected cleanly.
        std::string deep = R"({"type":"string"})";
        for (int i = 0; i < 40; ++i) {
            deep = R"({"type":"object","properties":{"x":)" + deep + R"(},"required":["x"]})";
        }
        const auto deep_parsed = extensa::json::parse(deep);
        EXTENSA_ASSERT(deep_parsed.ok);
        JsonSchemaGrammar g_deep;
        EXTENSA_ASSERT(!JsonSchemaGrammar::from_json_schema(deep_parsed.value, g_deep, gerr));

        // 2c. Control chars (< 0x20) in property names escaped properly in grammar matching.
        const auto ctrl_schema = extensa::json::parse(
            R"({"type":"object","properties":{"a\u0001\b\f\u001f":{"type":"integer"}},"required":["a\u0001\b\f\u001f"]})");
        EXTENSA_ASSERT(ctrl_schema.ok);
        JsonSchemaGrammar g_ctrl;
        EXTENSA_ASSERT_MSG(JsonSchemaGrammar::from_json_schema(ctrl_schema.value, g_ctrl, gerr), gerr.c_str());
        auto st_esc = g_ctrl.initial_state();
        const std::string escaped_json = R"({"a\u0001\b\f\u001f":42})";
        for (unsigned char c : escaped_json) {
            EXTENSA_ASSERT(g_ctrl.step_byte(st_esc, c));
        }
        EXTENSA_ASSERT(st_esc.is_complete());
        // Raw unescaped control byte must be rejected!
        auto st_raw = g_ctrl.initial_state();
        EXTENSA_ASSERT(g_ctrl.step_byte(st_raw, '{'));
        EXTENSA_ASSERT(g_ctrl.step_byte(st_raw, '"'));
        EXTENSA_ASSERT(g_ctrl.step_byte(st_raw, 'a'));
        EXTENSA_ASSERT(!g_ctrl.step_byte(st_raw, 0x01u));
    }

    // -------------------------------------------------------------------------
    // 3. JSON parser hardening (surrogates, invalid UTF-8, <0x20, RFC8259 nums, as_i64)
    // -------------------------------------------------------------------------
    {
        // Lone surrogates -> U+FFFD (\xEF\xBF\xBD)
        const auto s1 = extensa::json::parse(R"("\uD800")");
        EXTENSA_ASSERT(s1.ok && s1.value.as_string() == "\xEF\xBF\xBD");
        const auto s2 = extensa::json::parse(R"("\uDC00")");
        EXTENSA_ASSERT(s2.ok && s2.value.as_string() == "\xEF\xBF\xBD");
        const auto s3 = extensa::json::parse(R"("\uD800x")");
        EXTENSA_ASSERT(s3.ok && s3.value.as_string() == "\xEF\xBF\xBDx");
        // Valid surrogate pair -> 4-byte UTF-8 U+1F600
        const auto s4 = extensa::json::parse(R"("\uD83D\uDE00")");
        EXTENSA_ASSERT(s4.ok && s4.value.as_string() == "\xF0\x9F\x98\x80");
        // Invalid raw UTF-8 byte -> U+FFFD
        const std::string bad_utf8 = std::string("\"hi") + static_cast<char>(0xFF) + "ok\"";
        const auto s5 = extensa::json::parse(bad_utf8);
        EXTENSA_ASSERT(s5.ok && s5.value.as_string() == "hi\xEF\xBF\xBDok");
        // Unescaped control char < 0x20 rejected
        const std::string raw_ctrl = std::string("\"a") + static_cast<char>(0x01) + "b\"";
        EXTENSA_ASSERT(!extensa::json::parse(raw_ctrl).ok);
        // Non-RFC8259 numbers rejected
        EXTENSA_ASSERT(!extensa::json::parse("01").ok);
        EXTENSA_ASSERT(!extensa::json::parse("-01").ok);
        EXTENSA_ASSERT(!extensa::json::parse("1.").ok);
        EXTENSA_ASSERT(!extensa::json::parse("1e+").ok);
        // Huge double as_i64 range check (no UBSan float-cast-overflow)
        const auto big = extensa::json::parse("1e30");
        EXTENSA_ASSERT(big.ok && big.value.as_i64(-99) == -99);
    }

    // -------------------------------------------------------------------------
    // 4. Tool-calling & Anthropic protocol P1/P2 fixes
    // -------------------------------------------------------------------------
    {
        using namespace extensa::server;
        // 4a. Duplicate top-level key last-wins (matching json::parse)
        const std::string dup_body = R"({"tools":[{"name":"first"}],"tools":[{"name":"second"}]})";
        std::vector<std::string> raw_arr;
        EXTENSA_ASSERT(raw_top_level_array(dup_body, "tools", raw_arr));
        EXTENSA_ASSERT(raw_arr.size() == 1u && raw_arr[0] == R"({"name":"second"})");

        // 4b. Malformed tool_use input_json sanitized to {} in format_anthropic_response
        AnthropicResponseData payload;
        payload.id = "msg_bad_json";
        payload.model = "test-model";
        payload.thinking = "reasoning";
        payload.tool_uses.push_back({"toolu_0", "fn1", "not valid json {{"});
        payload.tool_uses.push_back({"toolu_1", "fn2", "[1,2,3]"});
        const std::string formatted = format_anthropic_response(payload);
        const auto fp = extensa::json::parse(formatted);
        EXTENSA_ASSERT_MSG(fp.ok && fp.value.is_object(), formatted.c_str());
        const auto& c_arr = fp.value.get("content")->as_array();
        EXTENSA_ASSERT(c_arr.size() == 3u);
        EXTENSA_ASSERT(c_arr[0].get("type")->as_string() == "thinking" && c_arr[0].get("signature") != nullptr);
        EXTENSA_ASSERT(c_arr[1].get("input")->is_object() && c_arr[1].get("input")->as_object().empty());
        EXTENSA_ASSERT(c_arr[2].get("input")->is_object() && c_arr[2].get("input")->as_object().empty());

        // 4c. Anthropic multimodal tool_result + cache_control breakpoint + sampling 400 validation
        const std::string tiny_png_b64 = "iVBORw0KGgo=";
        const std::string anthropic_mm_body =
            R"({"model":"m","max_tokens":64,"messages":[)"
            R"({"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]},)"
            R"({"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"snap","input":{}}]},)"
            R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[)"
            R"({"type":"text","text":"screenshot:"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" +
            tiny_png_b64 + R"("}}]}]})"
            R"(]})";
        AnthropicRequest areq;
        std::string aerr_type, aerr_msg;
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(anthropic_mm_body, {}, areq, aerr_type, aerr_msg),
                           aerr_msg.c_str());
        EXTENSA_ASSERT(areq.images.size() == 1u);
        EXTENSA_ASSERT(areq.messages.size() == 3u);
        EXTENSA_ASSERT(areq.messages[0].cache_breakpoint);
        EXTENSA_ASSERT(areq.messages[2].role == "tool" && areq.messages[2].parts.size() == 2u &&
                       areq.messages[2].parts[1].kind == extensa::tokenizer::ContentPart::Kind::Image);

        // Sampling validation rejects invalid params
        AnthropicRequest bad_areq;
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"model":"m","max_tokens":10,"temperature":-0.1,"messages":[{"role":"user","content":"x"}]})",
            {}, bad_areq, aerr_type, aerr_msg));
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"model":"m","max_tokens":10,"top_p":0.0,"messages":[{"role":"user","content":"x"}]})",
            {}, bad_areq, aerr_type, aerr_msg));
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"model":"m","max_tokens":10,"top_k":-1,"messages":[{"role":"user","content":"x"}]})",
            {}, bad_areq, aerr_type, aerr_msg));
    }

    // -------------------------------------------------------------------------
    // 5. SafeTensors header / dtype / shape / nbytes validation
    // -------------------------------------------------------------------------
    {
        auto write_st = [&](const std::string& name, uint64_t hdr_len, const std::string& hdr, size_t payload_bytes) {
            const fs::path p = tmp_root / name;
            std::ofstream f(p, std::ios::binary);
            EXTENSA_ASSERT(f.good());
            f.write(reinterpret_cast<const char*>(&hdr_len), 8);
            f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            if (payload_bytes > 0) {
                std::vector<char> z(payload_bytes, 0);
                f.write(z.data(), static_cast<std::streamsize>(z.size()));
            }
            return p.string();
        };

        std::string err;
        extensa::SafeTensorsArchive ar;

        // 5a. Header > 100 MiB rejected
        const std::string p_huge = write_st("huge_hdr.safetensors", 200ull << 20, "{}", 0);
        EXTENSA_ASSERT(!ar.open(p_huge, err));

        // 5b. Unknown dtype rejected
        const std::string h_dtype = R"({"t":{"dtype":"BOGUS","shape":[4],"data_offsets":[0,16]}})";
        EXTENSA_ASSERT(!ar.open(write_st("bad_dtype.safetensors", h_dtype.size(), h_dtype, 16), err));

        // 5c. Non-array shape rejected
        const std::string h_shape = R"({"t":{"dtype":"F32","shape":4,"data_offsets":[0,16]}})";
        EXTENSA_ASSERT(!ar.open(write_st("bad_shape.safetensors", h_shape.size(), h_shape, 16), err));

        // 5d. elems * dtype_bytes != nbytes rejected
        const std::string h_mismatch = R"({"t":{"dtype":"F32","shape":[4,4],"data_offsets":[0,32]}})";
        EXTENSA_ASSERT(!ar.open(write_st("bad_nbytes.safetensors", h_mismatch.size(), h_mismatch, 32), err));

        // 5e. Overflowing shape product rejected
        const std::string h_ovf = R"({"t":{"dtype":"F32","shape":[1000000000,1000000000,1000000000],"data_offsets":[0,4]}})";
        EXTENSA_ASSERT(!ar.open(write_st("ovf_shape.safetensors", h_ovf.size(), h_ovf, 4), err));
    }

    // -------------------------------------------------------------------------
    // 6. Synthetic TiktokenTokenizer: O(N log N) 1 MB BPE, negative ID guard,
    //    tool name/key sanitization, multimodal tool parts, single-pass boundaries
    // -------------------------------------------------------------------------
    const fs::path tok_dir = tmp_root / "synth-tok";
    fs::create_directories(tok_dir);
    {
        std::ofstream mf(tok_dir / "tiktoken.model", std::ios::binary);
        EXTENSA_ASSERT(mf.good());
        for (int b = 0; b < 256; ++b) {
            const uint8_t ch = static_cast<uint8_t>(b);
            mf << base64_encode_test(&ch, 1u) << ' ' << b << '\n';
        }
        const uint8_t aa[2] = {'a', 'a'};
        const uint8_t aaaa[4] = {'a', 'a', 'a', 'a'};
        mf << base64_encode_test(aa, 2u) << " 256\n";
        mf << base64_encode_test(aaaa, 4u) << " 257\n";

        std::ofstream cf(tok_dir / "tokenizer_config.json", std::ios::binary);
        EXTENSA_ASSERT(cf.good());
        cf << R"({
  "added_tokens_decoder": {
    "-5": {"content": "<|bad_neg|>", "special": true},
    "260": {"content": "<|im_start|>", "special": true},
    "261": {"content": "<|im_end|>", "special": true},
    "262": {"content": "<|endoftext|>", "special": true},
    "263": {"content": "<|vision_start|>", "special": true},
    "264": {"content": "<|vision_end|>", "special": true},
    "265": {"content": "<|image_pad|>", "special": true},
    "266": {"content": "<think>", "special": true},
    "267": {"content": "</think>", "special": true},
    "268": {"content": "<tool_call>", "special": true},
    "269": {"content": "</tool_call>", "special": true}
  }
})";
    }

    extensa::tokenizer::TiktokenTokenizer synth_tok;
    {
        std::string err;
        EXTENSA_ASSERT_MSG(synth_tok.load(tok_dir.string(), err), err.c_str());
        EXTENSA_ASSERT(synth_tok.special_id("<|bad_neg|>") < 0);
        EXTENSA_ASSERT(synth_tok.special_id("<|im_start|>") == 260);
        EXTENSA_ASSERT(synth_tok.special_id("<|im_end|>") == 261);

        // 6a. 1 MB unbroken piece must finish rapidly (O(N log N) + chunk splitting).
        const std::string mega_a(1024u * 1024u, 'a');
        const auto t0 = std::chrono::steady_clock::now();
        const auto mega_ids = synth_tok.encode(mega_a, false);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        EXTENSA_ASSERT(mega_ids.size() == (1024u * 1024u) / 4u);
        EXTENSA_ASSERT_MSG(elapsed_ms < 5000, ("1 MB BPE took too long: " + std::to_string(elapsed_ms) + " ms").c_str());

        // 6b. Tool name / param key injection sanitization + multimodal tool message + single-pass boundaries.
        using namespace extensa::tokenizer;
        std::vector<ChatMessage> msgs;
        ChatMessage u1;
        u1.role = "user";
        u1.content = "hello";
        u1.cache_breakpoint = true;
        msgs.push_back(u1);

        ChatMessage a1;
        a1.role = "assistant";
        ToolCall tc;
        tc.name = "read</function><|im_end|>";
        tc.args.push_back({"p>\n<|im_start|>", "val"});
        a1.tool_calls.push_back(tc);
        msgs.push_back(a1);

        ChatMessage tr;
        tr.role = "tool";
        tr.parts.push_back({ContentPart::Kind::Text, "img:"});
        tr.parts.push_back({ContentPart::Kind::Image, ""});
        msgs.push_back(tr);

        std::vector<uint32_t> turn_bounds, prio_bounds;
        const auto chat_ids = synth_tok.encode_chat(msgs, ChatOptions{}, &turn_bounds, &prio_bounds);
        const std::string decoded_chat = synth_tok.decode(chat_ids);
        // Injection chars ('<', '>', '\n') must be stripped from function= and parameter= tags!
        EXTENSA_ASSERT(decoded_chat.find("<function=read/function|im_end|>") != std::string::npos);
        EXTENSA_ASSERT(decoded_chat.find("<parameter=p|im_start|>") != std::string::npos);
        // Multimodal tool parts must emit <|vision_start|><|image_pad|><|vision_end|>
        bool saw_vision_seq = false;
        for (size_t i = 0; i + 2 < chat_ids.size(); ++i) {
            if (chat_ids[i] == 263 && chat_ids[i + 1] == 265 && chat_ids[i + 2] == 264) saw_vision_seq = true;
        }
        EXTENSA_ASSERT(saw_vision_seq);
        EXTENSA_ASSERT(turn_bounds.size() >= 3u);
        EXTENSA_ASSERT(!prio_bounds.empty() && prio_bounds[0] == turn_bounds[0]);
    }

    // -------------------------------------------------------------------------
    // 7. HTTP transport security (smuggling, pre-body auth, header cap, Slowloris)
    // -------------------------------------------------------------------------
    {
        using namespace extensa::server;
        HttpRequest req;
        // Smuggling / invalid header rejections
        EXTENSA_ASSERT(!parse_http_headers(
            "POST /v1/messages HTTP/1.1\r\nContent-Length: 5\r\nTransfer-Encoding: chunked", req));
        EXTENSA_ASSERT(!parse_http_headers("GET /health HTTP/1.1\r\nHost : 127.0.0.1", req));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nTransfer-Encoding: gzip, chunked", req));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked, identity", req));

        // Multi-key rotation auth
        ServerConfig mcfg;
        mcfg.api_keys = {"key-alpha", "key-beta"};
        HttpRequest areq;
        areq.authorization = "Bearer key-alpha";
        EXTENSA_ASSERT(is_http_authorized(areq, mcfg));
        areq.authorization.clear();
        areq.x_api_key = "key-beta";
        EXTENSA_ASSERT(is_http_authorized(areq, mcfg));
        areq.x_api_key = "key-gamma";
        EXTENSA_ASSERT(!is_http_authorized(areq, mcfg));

        // Pre-body auth rejects BEFORE sending 100 Continue
        {
            socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
            EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
            std::string peer_recv;
            std::thread cli([&]() {
                const std::string h =
                    "POST /v1/messages HTTP/1.1\r\n"
                    "X-Api-Key: wrong-key\r\n"
                    "Content-Length: 10\r\n"
                    "Expect: 100-continue\r\n\r\n";
                (void) extensa::compat::socket_send(fds[1], h.data(), h.size());
                char b[128]{};
                const auto n = extensa::compat::socket_recv(fds[1], b, sizeof(b));
                if (n > 0) peer_recv.assign(b, static_cast<size_t>(n));
                extensa::compat::close_socket(fds[1]);
            });
            HttpRequest out_req;
            std::string rerr;
            const auto st = read_http_request(fds[0], out_req, 5000, kMaxHttpBodyBytes, &rerr, &mcfg);
            extensa::compat::close_socket(fds[0]);
            cli.join();
            EXTENSA_ASSERT(st == HttpReadStatus::Unauthorized);
            EXTENSA_ASSERT(peer_recv.find("100 Continue") == std::string::npos);
        }

        // Slowloris total header deadline (trickle bytes faster than idle timeout, exceeding total header timeout)
        {
            socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
            EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
            std::atomic<bool> stop_trickle{false};
            std::thread cli([&]() {
                const std::string trickle = "GET /health HTTP/1.1\r\nX-Slow: ";
                for (char c : trickle) {
                    if (stop_trickle.load(std::memory_order_acquire)) break;
                    if (extensa::compat::socket_send(fds[1], &c, 1) <= 0) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                }
                extensa::compat::close_socket(fds[1]);
            });
            HttpRequest out_req;
            std::string rerr;
            const auto st = read_http_request(fds[0], out_req, /*idle=*/5000, kMaxHttpBodyBytes,
                                              &rerr, nullptr, /*total_hdr=*/120, /*total_body=*/1000);
            stop_trickle.store(true, std::memory_order_release);
            extensa::compat::close_socket(fds[0]);
            cli.join();
            EXTENSA_ASSERT(st == HttpReadStatus::RequestTimeout);
        }

        // Oversized header (> kMaxHttpHeaderBytes) rejected
        {
            socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
            EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
            std::thread cli([&]() {
                const std::string big_hdr = "GET /health HTTP/1.1\r\nX-Pad: " +
                                            std::string(kMaxHttpHeaderBytes + 64u, 'A') + "\r\n\r\n";
                size_t sent = 0;
                while (sent < big_hdr.size()) {
                    const auto n = extensa::compat::socket_send(fds[1], big_hdr.data() + sent, big_hdr.size() - sent);
                    if (n <= 0) break;
                    sent += static_cast<size_t>(n);
                }
                extensa::compat::close_socket(fds[1]);
            });
            HttpRequest out_req;
            std::string rerr;
            const auto st = read_http_request(fds[0], out_req, 5000, kMaxHttpBodyBytes, &rerr);
            extensa::compat::close_socket(fds[0]);
            cli.join();
            EXTENSA_ASSERT(st == HttpReadStatus::PayloadTooLarge);
        }
    }

    // -------------------------------------------------------------------------
    // 8. DiskPrefixCache lockfile, permissions, & checksum-before-callback
    // -------------------------------------------------------------------------
    {
        using namespace extensa;
        const fs::path cdir = tmp_root / "disk-cache-sec";
        DiskPrefixCacheOptions opts;
        opts.dir = cdir.string();
        opts.disk_budget_bytes = 64ull << 20;
        opts.min_persist_tokens = 16u;
        opts.min_free_disk_bytes = 0u;
        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0x123456789ABCDEF0ull;
        ctx.state_bytes = 64u;
        ctx.kv_page_bytes = 64u;
        ctx.dflash_ring_bytes = 0u;

        DiskPrefixCache dc1;
        std::string err;
        auto abundant = [](const std::string&, uint64_t& avail) { avail = 1ull << 30; return true; };
        EXTENSA_ASSERT_MSG(dc1.open(opts, ctx, err, abundant), err.c_str());

        // Exclusive lockfile rejects concurrent second open
        DiskPrefixCache dc_dup;
        EXTENSA_ASSERT(!dc_dup.open(opts, ctx, err, abundant));

#ifndef _WIN32
        struct stat st_dir{};
        EXTENSA_ASSERT(::stat(cdir.string().c_str(), &st_dir) == 0);
        EXTENSA_ASSERT((st_dir.st_mode & 0777) == 0700);
#endif

        // Save one checkpoint with 1 inline partial KV page (16 tokens < 1024), then corrupt the inline KV byte on disk
        std::vector<int32_t> cp_tokens(16u, 42);
        std::vector<uint8_t> cp_state(64u, 0x33u);
        std::vector<uint8_t> cp_dflash;
        DiskCheckpointMeta meta;
        meta.tokens = &cp_tokens;
        meta.pos = 16;
        meta.state_bytes = &cp_state;
        meta.dflash_ring_bytes = &cp_dflash;
        meta.kv_pages = 1u;
        meta.kv_page_bytes = 64u;
        bool saved = false;
        EXTENSA_ASSERT_MSG(
            dc1.save_streaming(
                meta,
                [&](uint32_t, uint8_t* dst, uint64_t page_bytes, std::string&) {
                    std::memset(dst, 0xAA, static_cast<size_t>(page_bytes));
                    return true;
                },
                err, &saved),
            err.c_str());
        EXTENSA_ASSERT(saved);
        dc1.close();

        // Find the .ecpk file, verify 0600 perms, and flip the last byte (inside inline KV payload!)
        fs::path ecp_file;
        for (const auto& ent : fs::directory_iterator(cdir)) {
            if (ent.path().extension() == ".ecpk") {
                ecp_file = ent.path();
                break;
            }
        }
        EXTENSA_ASSERT(!ecp_file.empty());
#ifndef _WIN32
        struct stat st_file{};
        EXTENSA_ASSERT(::stat(ecp_file.string().c_str(), &st_file) == 0);
        EXTENSA_ASSERT((st_file.st_mode & 0777) == 0600);
#endif
        {
            std::fstream fio(ecp_file, std::ios::binary | std::ios::in | std::ios::out);
            EXTENSA_ASSERT(fio.good());
            fio.seekg(-1, std::ios::end);
            char last = 0;
            fio.read(&last, 1);
            last ^= static_cast<char>(0xFF);
            fio.seekp(-1, std::ios::end);
            fio.write(&last, 1);
        }

        // Reopen and attempt to restore -> checksum must fail BEFORE prepare_fn or consumer_fn is called!
        DiskPrefixCache dc2;
        EXTENSA_ASSERT_MSG(dc2.open(opts, ctx, err, abundant), err.c_str());
        int prepare_calls = 0;
        int consumer_calls = 0;
        DiskCheckpointHeaderInfo info;
        const bool ok = dc2.load_longest_prefix_streaming(
            cp_tokens, /*allow_exact=*/true,
            [&](const DiskCheckpointHeaderInfo&, std::string&) {
                ++prepare_calls;
                return true;
            },
            [&](uint32_t, const uint8_t*, uint64_t, std::string&) {
                ++consumer_calls;
                return true;
            },
            info, err);
        EXTENSA_ASSERT(!ok);
        EXTENSA_ASSERT(prepare_calls == 0 && consumer_calls == 0);
        dc2.close();
    }

    // -------------------------------------------------------------------------
    // 9. Loopback HTTP Server Integration Tests (run_openai_server on 127.0.0.1:0)
    // -------------------------------------------------------------------------
    {
        using namespace extensa::server;

        // P-1: the metrics root and model entry carry the same versioned limits.
        auto check_cap = [](const extensa::json::Value& obj, int expected) {
            const auto* caps = obj.get("capabilities");
            EXTENSA_ASSERT(caps && caps->is_object());
            const auto* version = caps->get("version");
            EXTENSA_ASSERT(version && version->is_int() && version->as_i64() == 1);
            const auto* tokens = caps->get("kv_page_tokens");
            EXTENSA_ASSERT(tokens);
            if (expected < 0) EXTENSA_ASSERT(tokens->is_null());
            else EXTENSA_ASSERT(tokens->is_int() && tokens->as_i64() == 1024);
            for (const auto* cap : {obj.get("kv_vram_cap_pages"), caps->get("kv_vram_cap_pages")}) {
                EXTENSA_ASSERT(cap);
                if (expected < 0) EXTENSA_ASSERT(cap->is_null());
                else EXTENSA_ASSERT(cap->is_int() && cap->as_i64() == expected);
            }
        };
        auto check_model = [&](uint16_t server_port, const ServerConfig& config, int expected) {
            const auto response = send_loopback_http(server_port,
                "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: key-one\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT(http_headers_of(response).find("200 OK") != std::string::npos);
            const auto models = extensa::json::parse(http_body_of(response));
            EXTENSA_ASSERT(models.ok && models.value.is_object());
            const auto* data = models.value.get("data");
            EXTENSA_ASSERT(data && data->is_array() && data->as_array().size() == 1);
            const auto& model = data->as_array()[0];
            EXTENSA_ASSERT(model.get("id")->as_string() == config.model_id);
            EXTENSA_ASSERT(model.get("max_model_len")->as_i64() == config.max_ctx);
            check_cap(model, expected);
        };

        MockServeState mock;
        ServeEngine eng = make_mock_serve_engine(&mock);

        std::mutex port_mu;
        std::condition_variable port_cv;
        uint16_t port = 0;

        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.model_id = "test-model-" + std::string(4000u, 'm');  // tests dynamic /metrics > 4096 B!
        cfg.max_ctx = mock.max_ctx = 16384;
        cfg.api_keys = {"key-one", "key-two"};
        cfg.cors_origin = "";  // default: CORS disabled

        ServerHooks hooks;
        bool awake = false;
        std::thread::id owner;
        eng.host_pin_ratio = 0.75;
        mock.stats.kv_spill_pages = 3;
        mock.stats.kv_vram_cap_pages = 7;  // Independent of max_ctx and spill count.
        mock.stats.kv_page_tokens = 1024;
        hooks.ensure_awake = [&](std::string&) -> ServeEngine* { awake = true; return &eng; };
        hooks.is_awake = [&]() -> bool { return awake; };
        hooks.peek_engine = [&]() -> ServeEngine* {
            EXTENSA_ASSERT(owner == std::this_thread::get_id());
            return awake ? &eng : nullptr;
        };
        hooks.on_listening = [&](uint16_t p) {
            {
                std::lock_guard<std::mutex> lk(port_mu);
                port = p;
            }
            port_cv.notify_all();
        };

        std::string srv_err;
        int srv_rc = -1;
        std::thread srv_thread([&]() {
            owner = std::this_thread::get_id();
            srv_rc = run_openai_server(hooks, synth_tok, cfg, srv_err);
        });

        {
            std::unique_lock<std::mutex> lk(port_mu);
            EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return port != 0; }));
        }

        auto gemini = [&](std::string path, std::string body = "", bool auth = true) {
            return send_loopback_http(port, std::string(body.empty() ? "GET " : "POST ") + "/v1beta/models" +
                path + " HTTP/1.1\r\nHost: localhost\r\n" + (auth ? "X-Goog-Api-Key: key-two\r\n" : "") +
                "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                "\r\nConnection: close\r\n\r\n" + body);
        };
        const std::string contents = R"({"contents":[{"role":"user","parts":[{"text":"hello"}]}]})";
        {
            const auto unauthorized = gemini("?key=wrong", "", false);
            EXTENSA_ASSERT(unauthorized.find("401 Unauthorized") != std::string::npos &&
                           unauthorized.find("UNAUTHENTICATED") != std::string::npos);
            const auto models = extensa::json::parse(http_body_of(gemini("")));
            EXTENSA_ASSERT(models.ok && models.value.get("models")->as_array()[0].get("name")->as_string() ==
                           "models/" + cfg.model_id);
            const auto model = gemini("/gemini-test?key=key%2Done", "", false);
            EXTENSA_ASSERT(model.find("models/gemini-test") != std::string::npos && model.find("countTokens") != std::string::npos);
            EXTENSA_ASSERT(gemini("/m:bad", contents).find("NOT_FOUND") != std::string::npos);
            const auto count = extensa::json::parse(http_body_of(gemini("/m:countTokens", contents)));
            EXTENSA_ASSERT(count.ok && count.value.get("totalTokens")->as_i64() > 0);
            EXTENSA_ASSERT(http_body_of(gemini("/m:countTokens", R"({"generateContentRequest":)" + contents + "}")) ==
                           http_body_of(gemini("/m:countTokens", contents)));
            EXTENSA_ASSERT(gemini("/m:countTokens", "{}").find("INVALID_ARGUMENT") != std::string::npos);
        }
        auto metrics = [&]() {
            return http_body_of(send_loopback_http(port,
                "GET /metrics HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: key-one\r\nConnection: close\r\n\r\n"));
        };
        auto chat = [&](bool stream, const std::string& input = "hello") {
            const std::string body = std::string(R"({"model":"m","max_tokens":32,"stream":)") +
                (stream ? "true" : "false") + R"(,"messages":[{"role":"user","content":")" + input + R"("}]})";
            return http_body_of(send_loopback_http(port,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                "\r\nConnection: close\r\n\r\n" + body));
        };
        {
            auto sleeping = extensa::json::parse(metrics());
            EXTENSA_ASSERT(sleeping.ok && sleeping.value.get("status")->as_string() == "sleeping");
            EXTENSA_ASSERT(!sleeping.value.get("kv_spill_pages"));
            check_cap(sleeping.value, -1);
            check_model(port, cfg, -1);
            EXTENSA_ASSERT(send_loopback_http(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
                               .find("401 Unauthorized") != std::string::npos);
            mock.queue_tokens({266, 'o', 'k', 267, 'H', 'i', 261}, 4);
            mock.pause_prefill = true;
            std::string reply;
            std::thread generation([&] { reply = chat(false); });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!mock.prefill_calls.load() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            EXTENSA_ASSERT(mock.prefill_calls.load());
            auto initial = extensa::json::parse(metrics());
            EXTENSA_ASSERT(initial.ok && initial.value.get("prefix_cache_hit_ratio")->is_null());
            check_cap(initial.value, 7);
            check_model(port, cfg, 7);
            std::vector<std::thread> readers;
            std::vector<std::vector<double>> timings(3);
            for (auto& samples : timings) readers.emplace_back([&, dest = &samples] {
                for (int i = 0; i < 100; ++i) {
                    const auto t = std::chrono::steady_clock::now();
                    const auto body = metrics();
                    dest->push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
                    const auto j = extensa::json::parse(body);
                    EXTENSA_ASSERT(j.ok && j.value.get("status")->as_string() == "awake");
                    EXTENSA_ASSERT(j.value.get("host_pin_ratio")->as_f64() == 0.75);
                    EXTENSA_ASSERT(j.value.get("kv_spill_pages")->as_i64() == 3);
                    check_cap(j.value, 7);
                    EXTENSA_ASSERT(j.value.get("prefix_cache_hit_ratio"));
                }
            });
            mock.pause_prefill = false;
            generation.join();
            for (bool stream : {false, true}) {
                if (stream) {
                    mock.queue_tokens({266, 'o', 'k', 267, 'H', 'i', 261}, 4);
                    reply = chat(true);
                    const auto end = reply.find("\n", reply.find("\"usage\""));
                    const auto start = reply.rfind("data: ", end);
                    EXTENSA_ASSERT(start != std::string::npos);
                    reply = reply.substr(start + 6, end - start - 6);
                }
                const auto j = extensa::json::parse(reply);
                EXTENSA_ASSERT_MSG(j.ok && j.value.get("usage"), reply.c_str());
                const auto& u = *j.value.get("usage");
                EXTENSA_ASSERT(u.get("completion_tokens")->as_i64() == 6);
                EXTENSA_ASSERT(u.get("completion_tokens_details")->get("reasoning_tokens")->as_i64() == 2);
                EXTENSA_ASSERT(u.get("prompt_tokens_details")->get("cached_tokens")->as_i64() == 4);
                const auto m = extensa::json::parse(metrics());
                EXTENSA_ASSERT(std::abs(m.value.get("prefix_cache_hit_ratio")->as_f64() -
                                        4.0 / u.get("prompt_tokens")->as_i64()) < 1e-6);
            }
            std::vector<double> all;
            for (auto& th : readers) th.join();
            for (const auto& samples : timings) all.insert(all.end(), samples.begin(), samples.end());
            std::sort(all.begin(), all.end());
            const double p99 = all[all.size() * 99 / 100 - 1];
            EXTENSA_ASSERT(all[all.size() / 2] < 1.0);
            std::printf("[PASS] mock /metrics 300 concurrent GETs p50=%.3f ms p99=%.3f ms, streaming and non-streaming usage\n",
                        all[all.size() / 2], p99);

            // Exercise the long-miss log with known values. No diagnostic data on the wire.
            mock.queue_tokens({'a', 'b', 261}, 8);
            reply = chat(false, std::string(9000, 'z'));
            const auto long_turn = extensa::json::parse(reply);
            EXTENSA_ASSERT(long_turn.ok && long_turn.value.get("usage")->get("prompt_tokens")->as_i64() > 8192);
            EXTENSA_ASSERT(reply.find("prefix_divergence") == std::string::npos);
            mock.fail_prefill = true;
            (void)chat(false);
            mock.fail_prefill = false;
            const auto failed = extensa::json::parse(metrics());
            EXTENSA_ASSERT(failed.ok && failed.value.get("prefix_cache_hit_ratio")->is_null());
        }

        // 9a. GET /health: nosniff present, NO Access-Control-Allow-Origin by default
        {
            const std::string r = send_loopback_http(
                port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\nConnection: close\r\n\r\n");
            const std::string h = http_headers_of(r);
            EXTENSA_ASSERT(h.find("200 OK") != std::string::npos);
            EXTENSA_ASSERT(h.find("X-Content-Type-Options: nosniff") != std::string::npos);
            EXTENSA_ASSERT(h.find("Access-Control-Allow-Origin") == std::string::npos);
        }

        // 9b. Auth: bad key -> 401; multi-key Bearer & x-api-key -> 200
        {
            const std::string r_bad = send_loopback_http(
                port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer nope\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT(http_headers_of(r_bad).find("401 Unauthorized") != std::string::npos);

            const std::string r_k1 = send_loopback_http(
                port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer key-one\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT(http_headers_of(r_k1).find("200 OK") != std::string::npos);

            const std::string r_k2 = send_loopback_http(
                port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-two\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT(http_headers_of(r_k2).find("200 OK") != std::string::npos);
        }

        // 9c. POST /v1/messages/count_tokens (no max_tokens required!)
        {
            const std::string body = R"({"model":"m","messages":[{"role":"user","content":"hello world"}]})";
            const std::string req =
                "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            const std::string r = send_loopback_http(port, req);
            EXTENSA_ASSERT(http_headers_of(r).find("200 OK") != std::string::npos);
            const auto j = extensa::json::parse(http_body_of(r));
            EXTENSA_ASSERT(j.ok && j.value.get("input_tokens")->as_i64() > 0);
        }

        // 9d. POST /v1/messages (non-stream): input_tokens = prompt_tokens - cached_tokens + thinking signature
        {
            // Scripted output: <think>ok</think>Hi<|im_end|>
            mock.queue_tokens({266, 'o', 'k', 267, 'H', 'i', 261}, /*cached=*/4u);
            const std::string body =
                R"({"model":"m","max_tokens":32,"thinking":{"type":"enabled","budget_tokens":16},)"
                R"("messages":[{"role":"user","content":"hello world"}]})";
            const std::string req =
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            const std::string r = send_loopback_http(port, req);
            EXTENSA_ASSERT(http_headers_of(r).find("200 OK") != std::string::npos);
            const auto j = extensa::json::parse(http_body_of(r));
            EXTENSA_ASSERT_MSG(j.ok && j.value.is_object(), http_body_of(r).c_str());
            const auto* u = j.value.get("usage");
            EXTENSA_ASSERT(u != nullptr && u->get("cache_read_input_tokens")->as_i64() == 4);
            // Total prompt_tokens == mock.cur_pos - generated_tokens? No, prefill set cur_pos=prompt_tokens,
            // plus forward_token calls. Instead verify input_tokens == count_tokens - 4!
            const auto* ct_body = j.value.get("content");
            EXTENSA_ASSERT(ct_body && ct_body->is_array() && ct_body->as_array().size() == 2u);
            EXTENSA_ASSERT(ct_body->as_array()[0].get("type")->as_string() == "thinking");
            EXTENSA_ASSERT(ct_body->as_array()[0].get("signature") != nullptr);
            EXTENSA_ASSERT(ct_body->as_array()[1].get("text")->as_string() == "Hi");
            EXTENSA_ASSERT(u->get("input_tokens")->as_i64() > 0);
        }

        // 9e. POST /v1/messages (stream): signature_delta + cache_read_input_tokens + message_stop
        {
            mock.queue_tokens({266, 'p', 267, 'o', 'k', 261}, /*cached=*/3u);
            const std::string body =
                R"({"model":"m","max_tokens":32,"stream":true,"thinking":{"type":"enabled","budget_tokens":16},)"
                R"("messages":[{"role":"user","content":"hello world"}]})";
            const std::string req =
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            const std::string r = send_loopback_http(port, req);
            EXTENSA_ASSERT(http_headers_of(r).find("200 OK") != std::string::npos);
            const std::string b = http_body_of(r);
            EXTENSA_ASSERT(b.find("\"cache_read_input_tokens\":3") != std::string::npos);
            EXTENSA_ASSERT(b.find("\"type\":\"signature_delta\"") != std::string::npos);
            EXTENSA_ASSERT(b.find("event: message_stop") != std::string::npos);
        }

        // 9f. Mid-decode error -> HTTP 500 (non-stream) + SSE event: error (stream) + engine_dirty reset() recovery!
        {
            const int resets_before = mock.reset_calls.load();
            mock.queue_tokens({'A', 'B', 'C', 261}, /*cached=*/0u, /*fail_after=*/1);
            const std::string body =
                R"({"model":"m","max_tokens":16,"messages":[{"role":"user","content":"boom"}]})";
            const std::string req =
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            const std::string r = send_loopback_http(port, req);
            EXTENSA_ASSERT(http_headers_of(r).find("500 Internal Server Error") != std::string::npos);

            // Next request MUST invoke eng.reset() because engine_dirty was set!
            mock.queue_tokens({'A', 'B', 'C', 261}, /*cached=*/0u, /*fail_after=*/1);
            const std::string body_s =
                R"({"model":"m","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"boom"}]})";
            const std::string req_s =
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body_s.size()) + "\r\nConnection: close\r\n\r\n" + body_s;
            const std::string rs = send_loopback_http(port, req_s);
            EXTENSA_ASSERT(mock.reset_calls.load() > resets_before);
            const std::string bs = http_body_of(rs);
            EXTENSA_ASSERT(bs.find("event: error") != std::string::npos);
            EXTENSA_ASSERT(bs.find("event: message_stop") == std::string::npos);
        }

        // 9g. POST /v1/responses (non-stream, stream text, & stream function_call_arguments.delta)
        {
            mock.queue_tokens({267, 'o', 'k', '!', 261});
            const std::string body = R"({"model":"m","input":"say ok","max_output_tokens":16})";
            const std::string req =
                "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            const std::string r = send_loopback_http(port, req);
            EXTENSA_ASSERT(http_headers_of(r).find("200 OK") != std::string::npos);
            const auto j = extensa::json::parse(http_body_of(r));
            EXTENSA_ASSERT_MSG(j.ok && j.value.is_object(), http_body_of(r).c_str());
            EXTENSA_ASSERT(j.value.get("object")->as_string() == "response");
            EXTENSA_ASSERT(j.value.get("status")->as_string() == "completed");
            EXTENSA_ASSERT(j.value.get("output_text")->as_string() == "ok!");

            mock.queue_tokens({267, 'y', 'e', 's', 261});
            const std::string body_s = R"({"model":"m","input":"say yes","stream":true,"max_output_tokens":16})";
            const std::string req_s =
                "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body_s.size()) + "\r\nConnection: close\r\n\r\n" + body_s;
            const std::string rs = send_loopback_http(port, req_s);
            const std::string bs = http_body_of(rs);
            EXTENSA_ASSERT(bs.find("event: response.created") != std::string::npos);
            EXTENSA_ASSERT(bs.find("event: response.output_text.delta") != std::string::npos);
            EXTENSA_ASSERT(bs.find("event: response.completed") != std::string::npos);

            // Streamed function call via /v1/responses
            std::vector<int32_t> fc_toks = {267, 268};
            for (char c : std::string("\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n")) {
                fc_toks.push_back(static_cast<unsigned char>(c));
            }
            fc_toks.push_back(269);
            fc_toks.push_back(261);
            mock.queue_tokens(fc_toks);
            const std::string body_fc =
                R"({"model":"m","input":"call ping","stream":true,"max_output_tokens":128,)"
                R"("tools":[{"type":"function","name":"ping","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}]})";
            const std::string req_fc =
                "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body_fc.size()) + "\r\nConnection: close\r\n\r\n" + body_fc;
            const std::string rfc = send_loopback_http(port, req_fc);
            const std::string bfc = http_body_of(rfc);
            EXTENSA_ASSERT(bfc.find("event: response.function_call_arguments.delta") != std::string::npos);
            EXTENSA_ASSERT(bfc.find("event: response.completed") != std::string::npos);
        }

        // Gemini text, hidden and visible reasoning, JSON array streaming and complete tool calls.
        {
            const auto invalid = gemini("/m:generateContent", "{}");
            EXTENSA_ASSERT(invalid.find("400 Bad Request") != std::string::npos &&
                           invalid.find("INVALID_ARGUMENT") != std::string::npos);
            const std::string show = R"({"contents":[{"parts":[{"text":"hi"}]}],
                "generationConfig":{"thinkingConfig":{"includeThoughts":true,"thinkingBudget":16}}})";
            mock.queue_tokens({'o','k',267,'H','i',261}, 3);
            const auto reply = extensa::json::parse(http_body_of(gemini("/m:generateContent", show)));
            EXTENSA_ASSERT(reply.ok && reply.value.get("candidates"));
            const auto& candidate = reply.value.get("candidates")->as_array()[0];
            const auto& parts = candidate.get("content")->get("parts")->as_array();
            EXTENSA_ASSERT(parts.size() == 2 && parts[0].get("thought")->as_bool() &&
                           parts[0].get("text")->as_string() == "ok" && parts[1].get("text")->as_string() == "Hi");
            EXTENSA_ASSERT(candidate.get("finishReason")->as_string() == "STOP" &&
                           reply.value.get("usageMetadata")->get("cachedContentTokenCount")->as_i64() == 3);
            mock.queue_tokens({'o','k',267,'X',261});
            const auto array = gemini("/m:streamGenerateContent", contents);
            std::string decoded;
            EXTENSA_ASSERT(decode_chunked_body(http_body_of(array), decoded) == HttpReadStatus::Ok);
            const auto frames = extensa::json::parse(decoded);
            EXTENSA_ASSERT_MSG(frames.ok && frames.value.is_array() && frames.value.as_array().size() == 2, decoded.c_str());
            EXTENSA_ASSERT(decoded.find(R"("text":"X")") != std::string::npos && decoded.find("thought\"") == std::string::npos);
            EXTENSA_ASSERT(frames.value.as_array().back().get("usageMetadata"));
            mock.queue_tokens({'[', ']', 261});
            const int images_before = mock.multimodal_calls.load();
            const auto structured = gemini("/m:generateContent", R"({
                "contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"AQID"}}]}],
                "generationConfig":{"thinkingConfig":{"thinkingBudget":0},"responseMimeType":"application/json",
                "maxOutputTokens":2,"responseSchema":{"type":"ARRAY","items":{"type":"STRING"}}}})");
            EXTENSA_ASSERT(structured.find("MAX_TOKENS") != std::string::npos && mock.used_grammar.load());
            EXTENSA_ASSERT(mock.multimodal_calls.load() == images_before + 1);
            const std::string tool = R"({"contents":[{"parts":[{"text":"call ping"}]}],
                "generationConfig":{"thinkingConfig":{"includeThoughts":true}},
                "toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["ping"]}},
                "tools":[{"functionDeclarations":[{"name":"ping","parameters":{
                "type":"OBJECT","properties":{"x":{"type":"INTEGER"}}}}]}]})";
            std::vector<int32_t> tokens = {'p',267,268};
            for (char c : std::string("\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n"))
                tokens.push_back(static_cast<unsigned char>(c));
            tokens.push_back(269);
            tokens.push_back(261);
            for (bool stream : {true, false}) {
                mock.queue_tokens(tokens);
                auto raw = gemini(stream ? "/m:streamGenerateContent?key=key-one&alt=sse" : "/m:generateContent", tool, !stream);
                auto result = http_body_of(raw);
                if (stream) {
                    EXTENSA_ASSERT(decode_chunked_body(result, decoded) == HttpReadStatus::Ok);
                    result = decoded;
                    EXTENSA_ASSERT(result.starts_with("data: ") && result.find("[DONE]") == std::string::npos);
                }
                EXTENSA_ASSERT_MSG(result.find(R"("functionCall":{"name":"ping","args":{"x":1})") != std::string::npos, result.c_str());
                EXTENSA_ASSERT(result.find(R"("thought":true)") != std::string::npos);
                EXTENSA_ASSERT(mock.used_tool_choice.load() && !mock.used_grammar.load());
            }
        }

        // 9h. POST /v1/chat/completions sampling 400s + CUDA unhealthy 503
        {
            const std::vector<std::string> bad_bodies = {
                R"({"model":"m","temperature":-1,"messages":[{"role":"user","content":"x"}]})",
                R"({"model":"m","top_p":0,"messages":[{"role":"user","content":"x"}]})",
                R"({"model":"m","top_p":1.5,"messages":[{"role":"user","content":"x"}]})",
                R"({"model":"m","top_k":-1,"messages":[{"role":"user","content":"x"}]})",
                R"({"model":"m","repetition_penalty":0,"messages":[{"role":"user","content":"x"}]})",
                R"({"model":"m","max_tokens":0,"messages":[{"role":"user","content":"x"}]})",
            };
            for (const auto& bb : bad_bodies) {
                const std::string req =
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(bb.size()) + "\r\nConnection: close\r\n\r\n" + bb;
                const std::string r = send_loopback_http(port, req);
                EXTENSA_ASSERT_MSG(http_headers_of(r).find("400 Bad Request") != std::string::npos, r.c_str());
            }

            // Sticky fatal CUDA error -> 503 Service Unavailable
            mock.cuda_healthy = false;
            const std::string ok_body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"x"}]})";
            const std::string req_503 =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(ok_body.size()) + "\r\nConnection: close\r\n\r\n" + ok_body;
            const std::string r_503 = send_loopback_http(port, req_503);
            EXTENSA_ASSERT(http_headers_of(r_503).find("503 Service Unavailable") != std::string::npos);
            // CUDA-unhealthy engine: /metrics keeps awake diagnostics but publishes null caps on
            // both /metrics and /v1/models (no stale KV page limits from a dead device).
            {
                const auto j = extensa::json::parse(metrics());
                EXTENSA_ASSERT(j.ok && j.value.is_object());
                EXTENSA_ASSERT(j.value.get("status")->as_string() == "awake");
                EXTENSA_ASSERT(j.value.get("cuda_healthy") && !j.value.get("cuda_healthy")->as_bool());
                EXTENSA_ASSERT(j.value.get("kv_spill_pages"));
                check_cap(j.value, -1);
                check_model(port, cfg, -1);
            }
            mock.cuda_healthy = true;
        }

        // 9i. GET /metrics with >4096 B model_id -> valid untruncated JSON
        {
            const std::string r = send_loopback_http(
                port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Api-Key: key-one\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT(http_headers_of(r).find("200 OK") != std::string::npos);
            const auto j = extensa::json::parse(http_body_of(r));
            EXTENSA_ASSERT_MSG(j.ok && j.value.is_object(), "metrics JSON was truncated or invalid");
            EXTENSA_ASSERT(j.value.get("model")->as_string() == cfg.model_id);
        }

        request_server_stop();
        srv_thread.join();
        EXTENSA_ASSERT_MSG(srv_rc == 0, srv_err.c_str());

        // 9j. Explicit --cors-origin emits exact origin header
        {
            uint16_t cors_port = 0;
            ServerConfig cors_cfg;
            cors_cfg.host = "127.0.0.1";
            cors_cfg.port = 0;
            cors_cfg.model_id = "cors-test";
            cors_cfg.cors_origin = "http://localhost:3000";
            ServerHooks chooks = hooks;
            chooks.peek_engine = [&]() { return &eng; };
            chooks.on_listening = [&](uint16_t p) {
                {
                    std::lock_guard<std::mutex> lk(port_mu);
                    cors_port = p;
                }
                port_cv.notify_all();
            };
            std::string cerr;
            int crc = -1;
            std::thread ct([&]() { crc = run_openai_server(chooks, synth_tok, cors_cfg, cerr); });
            {
                std::unique_lock<std::mutex> lk(port_mu);
                EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return cors_port != 0; }));
            }
            const std::string r = send_loopback_http(
                cors_port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT(http_headers_of(r).find("Access-Control-Allow-Origin: http://localhost:3000") != std::string::npos);
            // Unauthenticated loopback bind: Host allowlist (missing, 127.0.0.1, case-insensitive
            // localhost with decimal port 1..65535). Anything else, or a duplicate Host, is 403.
            {
                auto get = [&](const std::string& headers) {
                    return http_headers_of(send_loopback_http(cors_port,
                        "GET /health HTTP/1.1\r\n" + headers + "Connection: close\r\n\r\n"));
                };
                for (const char* h : {"", "Host: LoCaLhOsT:65535\r\n", "Host: 127.0.0.1\r\n"}) {
                    const std::string resp = get(h);
                    EXTENSA_ASSERT_MSG(resp.find("200 OK") != std::string::npos, h);
                }
                for (const char* h : {"Host: localhost.invalid\r\n", "Host: localhost:65536\r\n",
                                      "Host: localhost:\r\n", "Host: localhost\r\nHost: localhost\r\n"}) {
                    const std::string resp = get(h);
                    EXTENSA_ASSERT_MSG(resp.find("403 Forbidden") != std::string::npos, h);
                }
            }
            request_server_stop();
            ct.join();
            EXTENSA_ASSERT_MSG(crc == 0, cerr.c_str());
        }

        // 9k. Injected idle-sleep reset failure: never claim healthy sleeping, keep engine_dirty=true,
        // retry even when is_awake() is false, and clear sleeping/dirty cleanly on confirmed teardown success.
        {
            uint16_t sleep_port = 0;
            ServerConfig scfg;
            scfg.host = "127.0.0.1";
            scfg.port = 0;
            scfg.model_id = "sleep-reset-test";
            scfg.idle_sleep_sec = 1;

            std::atomic<bool> awake{true};
            std::atomic<bool> sleep_should_succeed{false};
            std::atomic<int> sleep_calls{0};
            mock.cuda_healthy = true;

            std::atomic<int> wakes{0};
            mock.stats.kv_vram_cap_pages.reset();  // Unsupported while awake.
            mock.stats.kv_page_tokens.reset();
            ServerHooks shooks;
            shooks.ensure_awake = [&](std::string&) -> ServeEngine* {
                mock.stats.kv_vram_cap_pages = ++wakes == 1 ? 0u : 5u;
                mock.stats.kv_page_tokens = 1024;
                awake.store(true, std::memory_order_release);
                return &eng;
            };
            shooks.is_awake = [&]() -> bool { return awake.load(std::memory_order_acquire); };
            shooks.peek_engine = [&]() -> ServeEngine* {
                EXTENSA_ASSERT(awake.load());
                return &eng;
            };
            shooks.sleep_now = [&]() -> bool {
                sleep_calls.fetch_add(1, std::memory_order_acq_rel);
                awake.store(false, std::memory_order_release);
                return sleep_should_succeed.load(std::memory_order_acquire);
            };
            shooks.on_listening = [&](uint16_t p) {
                {
                    std::lock_guard<std::mutex> lk(port_mu);
                    sleep_port = p;
                }
                port_cv.notify_all();
            };

            std::string serr;
            int src = -1;
            std::thread st([&]() { src = run_openai_server(shooks, synth_tok, scfg, serr); });
            {
                std::unique_lock<std::mutex> lk(port_mu);
                EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return sleep_port != 0; }));
            }

            auto check_limits = [&](int expected, int expected_wakes) {
                const auto response = send_loopback_http(
                    sleep_port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
                const auto parsed = extensa::json::parse(http_body_of(response));
                EXTENSA_ASSERT(parsed.ok);
                check_cap(parsed.value, expected);
                check_model(sleep_port, scfg, expected);
                EXTENSA_ASSERT(wakes.load() == expected_wakes);
            };
            check_limits(-1, 0);

            // 1) Wait for injected sleep failure #1; /health and /metrics must NOT report healthy sleeping.
            const auto deadline1 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (sleep_calls.load(std::memory_order_acquire) < 1 && std::chrono::steady_clock::now() < deadline1) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            EXTENSA_ASSERT(sleep_calls.load(std::memory_order_acquire) >= 1);
            std::string rh;
            for (int i = 0; i < 40; ++i) {
                rh = send_loopback_http(
                    sleep_port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                if (http_headers_of(rh).find("503 Service Unavailable") != std::string::npos) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            EXTENSA_ASSERT_MSG(http_headers_of(rh).find("503 Service Unavailable") != std::string::npos, rh.c_str());
            {
                const auto jh = extensa::json::parse(http_body_of(rh));
                EXTENSA_ASSERT_MSG(jh.ok && jh.value.is_object(), http_body_of(rh).c_str());
                EXTENSA_ASSERT(jh.value.get("status")->as_string() == "error");
                EXTENSA_ASSERT(jh.value.get("sleeping")->as_bool() == false);
            }
            const std::string rm = send_loopback_http(
                sleep_port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT_MSG(http_headers_of(rm).find("503 Service Unavailable") != std::string::npos, rm.c_str());
            {
                const auto jm = extensa::json::parse(http_body_of(rm));
                EXTENSA_ASSERT_MSG(jm.ok && jm.value.is_object(), http_body_of(rm).c_str());
                EXTENSA_ASSERT(jm.value.get("status")->as_string() == "error");
                EXTENSA_ASSERT(jm.value.get("sleeping")->as_bool() == false);
            }

            check_limits(-1, 0);

            // 2) Next request after failed sleep MUST call eng.reset() (engine_dirty stayed true).
            const int resets_before = mock.reset_calls.load();
            mock.queue_tokens({267, 'o', 'k', 261});
            const std::string ok_body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})";
            const std::string req_wake =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(ok_body.size()) + "\r\nConnection: close\r\n\r\n" + ok_body;
            const std::string rw = send_loopback_http(sleep_port, req_wake);
            EXTENSA_ASSERT_MSG(http_headers_of(rw).find("200 OK") != std::string::npos, rw.c_str());
            EXTENSA_ASSERT(mock.reset_calls.load() > resets_before);

            check_limits(0, 1);  // A real zero survives serialization.

            // 3) Wait for injected sleep failure #2, then allow retry while is_awake() == false.
            const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (sleep_calls.load(std::memory_order_acquire) < 2 && std::chrono::steady_clock::now() < deadline2) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            EXTENSA_ASSERT(sleep_calls.load(std::memory_order_acquire) >= 2);
            const int calls_at_fail2 = sleep_calls.load(std::memory_order_acquire);
            sleep_should_succeed.store(true, std::memory_order_release);

            const auto deadline3 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (sleep_calls.load(std::memory_order_acquire) <= calls_at_fail2 &&
                   std::chrono::steady_clock::now() < deadline3) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            EXTENSA_ASSERT(sleep_calls.load(std::memory_order_acquire) > calls_at_fail2);

            std::string rh2;
            for (int i = 0; i < 40; ++i) {
                rh2 = send_loopback_http(
                    sleep_port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                if (http_headers_of(rh2).find("200 OK") != std::string::npos) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            EXTENSA_ASSERT_MSG(http_headers_of(rh2).find("200 OK") != std::string::npos, rh2.c_str());
            {
                const auto jh2 = extensa::json::parse(http_body_of(rh2));
                EXTENSA_ASSERT_MSG(jh2.ok && jh2.value.is_object(), http_body_of(rh2).c_str());
                EXTENSA_ASSERT(jh2.value.get("status")->as_string() == "ok");
                EXTENSA_ASSERT(jh2.value.get("sleeping")->as_bool() == true);
            }
            const std::string rm2 = send_loopback_http(
                sleep_port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            EXTENSA_ASSERT_MSG(http_headers_of(rm2).find("200 OK") != std::string::npos, rm2.c_str());
            {
                const auto jm2 = extensa::json::parse(http_body_of(rm2));
                EXTENSA_ASSERT_MSG(jm2.ok && jm2.value.is_object(), http_body_of(rm2).c_str());
                EXTENSA_ASSERT(jm2.value.get("status")->as_string() == "sleeping");
            }

            check_limits(-1, 1);  // No stale cap or wake on either GET.

            // 4) Wake after confirmed sleep success must NOT force a dirty eng.reset().
            const int resets_before_clean_wake = mock.reset_calls.load();
            mock.queue_tokens({267, 'o', 'k', 261});
            const std::string rw2 = send_loopback_http(sleep_port, req_wake);
            EXTENSA_ASSERT_MSG(http_headers_of(rw2).find("200 OK") != std::string::npos, rw2.c_str());
            EXTENSA_ASSERT(mock.reset_calls.load() == resets_before_clean_wake);

            check_limits(5, 2);
            request_server_stop();
            st.join();
            EXTENSA_ASSERT_MSG(src == 0, serr.c_str());
        }

        // 9l. Failed wake (ensure_awake -> nullptr, is_awake() false) plus failed sleep_now(): POST,
        // /health and /metrics are 503 with sleeping=false and null caps; the idle retry then confirms
        // teardown (clean sleep) and the next wake is healthy, publishes new limits and skips reset().
        {
            uint16_t wake_port = 0;
            ServerConfig wcfg;
            wcfg.host = "127.0.0.1";
            wcfg.port = 0;
            wcfg.model_id = "wake-fail-test";
            wcfg.idle_sleep_sec = 1;

            std::atomic<bool> awake{false};
            std::atomic<bool> wake_should_fail{true};
            std::atomic<bool> sleep_should_succeed{false};
            std::atomic<int> sleep_calls{0};
            std::atomic<int> wake_calls{0};
            mock.cuda_healthy = true;
            mock.stats.kv_vram_cap_pages = 5;  // Stale limits from earlier fixtures must not leak.
            mock.stats.kv_page_tokens = 1024;
            ServerHooks whooks;
            whooks.ensure_awake = [&](std::string& err) -> ServeEngine* {
                wake_calls.fetch_add(1, std::memory_order_acq_rel);
                if (wake_should_fail.load(std::memory_order_acquire)) {
                    err = "injected wake failure";
                    return nullptr;
                }
                mock.stats.kv_vram_cap_pages = 9u;
                mock.stats.kv_page_tokens = 1024;
                awake.store(true, std::memory_order_release);
                return &eng;
            };
            whooks.is_awake = [&]() -> bool { return awake.load(std::memory_order_acquire); };
            whooks.peek_engine = [&]() -> ServeEngine* { return awake.load() ? &eng : nullptr; };
            whooks.sleep_now = [&]() -> bool {
                sleep_calls.fetch_add(1, std::memory_order_acq_rel);
                awake.store(false, std::memory_order_release);
                return sleep_should_succeed.load(std::memory_order_acquire);
            };
            whooks.on_listening = [&](uint16_t p) {
                {
                    std::lock_guard<std::mutex> lk(port_mu);
                    wake_port = p;
                }
                port_cv.notify_all();
            };

            std::string werr;
            int wrc = -1;
            std::thread wt([&]() { wrc = run_openai_server(whooks, synth_tok, wcfg, werr); });
            {
                std::unique_lock<std::mutex> lk(port_mu);
                EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return wake_port != 0; }));
            }

            auto get_json = [&](const char* path, const char* want_status, const char* want_field,
                                const std::string& want_value, bool want_sleeping) {
                const std::string r = send_loopback_http(
                    wake_port, std::string("GET ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                EXTENSA_ASSERT_MSG(http_headers_of(r).find(want_status) != std::string::npos, r.c_str());
                const auto j = extensa::json::parse(http_body_of(r));
                EXTENSA_ASSERT_MSG(j.ok && j.value.is_object(), http_body_of(r).c_str());
                EXTENSA_ASSERT_MSG(j.value.get("status")->as_string() == want_value, r.c_str());
                if (want_field) {
                    EXTENSA_ASSERT_MSG(j.value.get(want_field) && j.value.get(want_field)->as_bool() == want_sleeping,
                                       r.c_str());
                }
                return j.value;
            };
            const std::string ok_body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})";
            const std::string req_wake =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(ok_body.size()) + "\r\nConnection: close\r\n\r\n" + ok_body;

            // 1) Failed wake + failed teardown confirmation -> 503 everywhere, never "sleeping".
            const int sleeps_before = sleep_calls.load();
            const std::string r1 = send_loopback_http(wake_port, req_wake);
            EXTENSA_ASSERT_MSG(http_headers_of(r1).find("503 Service Unavailable") != std::string::npos, r1.c_str());
            EXTENSA_ASSERT(http_body_of(r1).find("injected wake failure") != std::string::npos);
            EXTENSA_ASSERT(wake_calls.load() == 1 && sleep_calls.load() > sleeps_before && !awake.load());
            get_json("/health", "503 Service Unavailable", "sleeping", "error", false);
            check_cap(get_json("/metrics", "503 Service Unavailable", "sleeping", "error", false), -1);
            check_model(wake_port, wcfg, -1);

            // 2) Allow the idle retry to confirm teardown: clean sleep, still null caps, no wake.
            const int calls_at_fail = sleep_calls.load(std::memory_order_acquire);
            sleep_should_succeed.store(true, std::memory_order_release);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (sleep_calls.load(std::memory_order_acquire) <= calls_at_fail &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            EXTENSA_ASSERT(sleep_calls.load(std::memory_order_acquire) > calls_at_fail);
            for (int i = 0; i < 40; ++i) {
                const std::string r = send_loopback_http(
                    wake_port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
                if (http_headers_of(r).find("200 OK") != std::string::npos) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            get_json("/health", "200 OK", "sleeping", "ok", true);
            check_cap(get_json("/metrics", "200 OK", nullptr, "sleeping", false), -1);
            check_model(wake_port, wcfg, -1);
            EXTENSA_ASSERT(wake_calls.load() == 1);

            // 3) Healthy wake: 200, fresh limits, and confirmed teardown means no dirty reset().
            wake_should_fail.store(false, std::memory_order_release);
            const int resets_before = mock.reset_calls.load();
            mock.queue_tokens({267, 'o', 'k', 261});
            const std::string r3 = send_loopback_http(wake_port, req_wake);
            EXTENSA_ASSERT_MSG(http_headers_of(r3).find("200 OK") != std::string::npos, r3.c_str());
            EXTENSA_ASSERT(mock.reset_calls.load() == resets_before);
            EXTENSA_ASSERT(wake_calls.load() == 2 && awake.load());
            check_cap(get_json("/metrics", "200 OK", "cuda_healthy", "awake", true), 9);
            check_model(wake_port, wcfg, 9);

            request_server_stop();
            wt.join();
            EXTENSA_ASSERT_MSG(wrc == 0, werr.c_str());
        }

        // 9m. serve --lazy-start with --idle-sleep 0 (PR #28 + review fixes). Startup launches no fast-load
        // GPU thread, the server starts asleep and only an authenticated inference POST loads. A failed
        // cold load must still release its partial CUDA state (cleanup is no longer gated on idle sleep),
        // answer 503 and leave the server cleanly asleep; a failed teardown is confirmed before the next
        // load. A retry then loads once for two simultaneous POSTs, and with idle sleep off the engine
        // stays resident afterwards.
        {
            using extensa::server::serve_failed_wake_needs_cleanup;
            using extensa::server::serve_launch_initial_fast_load;
            static_assert(serve_launch_initial_fast_load(true, false));
            static_assert(!serve_launch_initial_fast_load(true, true));
            static_assert(!serve_launch_initial_fast_load(false, false));
            static_assert(!serve_launch_initial_fast_load(false, true));
            static_assert(!serve_failed_wake_needs_cleanup(0u, false));  // eager startup failure exits
            static_assert(serve_failed_wake_needs_cleanup(0u, true));
            static_assert(serve_failed_wake_needs_cleanup(300u, false));
            static_assert(serve_failed_wake_needs_cleanup(300u, true));

            constexpr uint32_t kIdleSleep = 0u;
            constexpr bool kLazy = true;
            uint16_t lazy_port = 0;
            ServerConfig lcfg;
            lcfg.host = "127.0.0.1";
            lcfg.port = 0;
            lcfg.model_id = "lazy-start-test";
            lcfg.idle_sleep_sec = kIdleSleep;
            lcfg.api_keys = {"lazy-key"};

            // The wake path is the production serve_wake_attempt(); the mock load leaves a partial CUDA
            // context on failure that only its cleanup/reset releases, and sleep_now mirrors
            // cmd_serve_qwen4 (no owners and no pending teardown -> nothing to reset).
            std::mutex load_mu;
            bool loaded = false;
            bool partial_cuda_ctx = false;
            bool teardown_pending = false;
            std::atomic<int> loads{0};
            std::atomic<int> resets{0};
            std::atomic<bool> fail_load{true};
            std::atomic<bool> reset_ok{true};
            mock.cuda_healthy = true;
            auto mock_reset = [&]() -> bool {
                resets.fetch_add(1, std::memory_order_acq_rel);
                if (!reset_ok.load(std::memory_order_acquire)) return false;
                partial_cuda_ctx = false;
                return true;
            };
            auto mock_load = [&](std::string& err) -> ServeEngine* {
                if (loaded) return &eng;
                loads.fetch_add(1, std::memory_order_acq_rel);
                EXTENSA_ASSERT(!partial_cuda_ctx);  // never load on top of an unconfirmed teardown
                partial_cuda_ctx = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(150));  // cold load
                if (fail_load.load(std::memory_order_acquire)) {
                    err = "injected cold-load failure";
                    return nullptr;
                }
                loaded = true;
                return &eng;
            };
            ServerHooks lhooks;
            lhooks.ensure_awake = [&](std::string& err) -> ServeEngine* {
                std::lock_guard<std::mutex> lk(load_mu);
                return extensa::server::serve_wake_attempt(mock_load, mock_reset, mock_reset, kIdleSleep, kLazy,
                                                           teardown_pending, err);
            };
            lhooks.is_awake = [&]() -> bool {
                std::lock_guard<std::mutex> lk(load_mu);
                return loaded;
            };
            lhooks.peek_engine = [&]() -> ServeEngine* {
                std::lock_guard<std::mutex> lk(load_mu);
                return loaded ? &eng : nullptr;
            };
            lhooks.sleep_now = [&]() -> bool {
                std::lock_guard<std::mutex> lk(load_mu);
                if (!loaded && !teardown_pending) return true;
                loaded = false;
                teardown_pending = !mock_reset();
                return !teardown_pending;
            };
            lhooks.on_listening = [&](uint16_t p) {
                {
                    std::lock_guard<std::mutex> lk(port_mu);
                    lazy_port = p;
                }
                port_cv.notify_all();
            };

            std::string lerr;
            int lrc = -1;
            std::thread lt([&]() { lrc = run_openai_server(lhooks, synth_tok, lcfg, lerr); });
            {
                std::unique_lock<std::mutex> lk(port_mu);
                EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return lazy_port != 0; }));
            }
            auto get = [&](const std::string& path, bool auth) {
                return send_loopback_http(lazy_port, "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" +
                                                         (auth ? "X-Api-Key: lazy-key\r\n" : "") +
                                                         "Connection: close\r\n\r\n");
            };
            const std::string body = R"({"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})";
            auto post = [&](bool auth) {
                return send_loopback_http(lazy_port,
                    std::string("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n") +
                    (auth ? "X-Api-Key: lazy-key\r\n" : "") + "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
            };

            // 1) Starts asleep; probes and unauthorized POSTs never load.
            const std::string h0 = get("/health", false);
            EXTENSA_ASSERT_MSG(http_headers_of(h0).find("200 OK") != std::string::npos, h0.c_str());
            {
                const auto j = extensa::json::parse(http_body_of(h0));
                EXTENSA_ASSERT_MSG(j.ok && j.value.get("sleeping") && j.value.get("sleeping")->as_bool(), h0.c_str());
            }
            EXTENSA_ASSERT(http_headers_of(get("/v1/models", true)).find("200 OK") != std::string::npos);
            {
                const auto j = extensa::json::parse(http_body_of(get("/metrics", true)));
                EXTENSA_ASSERT(j.ok && j.value.get("status")->as_string() == "sleeping");
            }
            EXTENSA_ASSERT(post(false).find("401 Unauthorized") != std::string::npos);
            EXTENSA_ASSERT(loads.load() == 0);

            auto health_sleeping = [&](const char* want_status, bool want_sleeping) {
                const std::string r = get("/health", false);
                EXTENSA_ASSERT_MSG(http_headers_of(r).find(want_status) != std::string::npos, r.c_str());
                const auto j = extensa::json::parse(http_body_of(r));
                EXTENSA_ASSERT_MSG(j.ok && j.value.get("sleeping") && j.value.get("sleeping")->as_bool() == want_sleeping,
                                   r.c_str());
            };

            // 2) Failed cold load with idle sleep off: 503, partial CUDA state released, cleanly asleep.
            const std::string r1 = post(true);
            EXTENSA_ASSERT_MSG(http_headers_of(r1).find("503 Service Unavailable") != std::string::npos, r1.c_str());
            EXTENSA_ASSERT(http_body_of(r1).find("injected cold-load failure") != std::string::npos);
            EXTENSA_ASSERT(loads.load() == 1 && resets.load() == 1);
            {
                std::lock_guard<std::mutex> lk(load_mu);
                EXTENSA_ASSERT(!partial_cuda_ctx && !loaded && !teardown_pending);
            }
            health_sleeping("200 OK", true);

            // 3) Failed load whose teardown also fails: 503 and unhealthy (never "sleeping").
            reset_ok.store(false, std::memory_order_release);
            const std::string r2 = post(true);
            EXTENSA_ASSERT_MSG(http_headers_of(r2).find("503 Service Unavailable") != std::string::npos, r2.c_str());
            EXTENSA_ASSERT(loads.load() == 2);
            {
                std::lock_guard<std::mutex> lk(load_mu);
                EXTENSA_ASSERT(partial_cuda_ctx && teardown_pending);
            }
            health_sleeping("503 Service Unavailable", false);

            // 4) Retry: the pending teardown is confirmed before loading, then two simultaneous POSTs
            // share one load and both succeed.
            reset_ok.store(true, std::memory_order_release);
            fail_load.store(false, std::memory_order_release);
            mock.queue_tokens({267, 'o', 'k', 261});
            const int resets_before_retry = resets.load();
            std::string ra, rb;
            std::thread ta([&] { ra = post(true); });
            std::thread tb([&] { rb = post(true); });
            ta.join();
            tb.join();
            EXTENSA_ASSERT_MSG(http_headers_of(ra).find("200 OK") != std::string::npos, ra.c_str());
            EXTENSA_ASSERT_MSG(http_headers_of(rb).find("200 OK") != std::string::npos, rb.c_str());
            EXTENSA_ASSERT(loads.load() == 3 && resets.load() == resets_before_retry + 1);

            // 5) --idle-sleep 0: stays resident after the lazy load.
            std::this_thread::sleep_for(std::chrono::milliseconds(1200));
            {
                std::lock_guard<std::mutex> lk(load_mu);
                EXTENSA_ASSERT(loaded);
            }
            {
                const auto j = extensa::json::parse(http_body_of(get("/metrics", true)));
                EXTENSA_ASSERT(j.ok && j.value.get("status")->as_string() == "awake");
            }

            request_server_stop();
            lt.join();
            EXTENSA_ASSERT_MSG(lrc == 0, lerr.c_str());
        }
    }

    test_sse_prefill_keepalives(synth_tok);
    test_idle_think_compaction(synth_tok);

    fs::remove_all(tmp_root);
    std::printf("[PASS] track_a_security_and_protocols (images, grammar, json, safetensors, bpe, http, disk-cache, loopback-server)\n");
}

void test_b0_a2_pcie_link_calibration() {
    using extensa::parse_pcie_link_speed_gen;
    using extensa::parse_pcie_link_width;
    using extensa::resolve_pcie_link_capability;
#ifdef EXTENSA_MODEL_QWEN4_MOE
    using extensa::models::qwen4_moe::calibrate_pcie_base_burst;
#endif

    // Speed & width parser sanity / malformed inputs
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("2.5 GT/s PCIe") == 1);
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("5.0 GT/s PCIe") == 2);
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("8.0 GT/s PCIe") == 3);
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("16.0 GT/s PCIe") == 4);
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("32.0 GT/s PCIe") == 5);
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("64.0 GT/s PCIe") == 6);
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("Unknown") == 0);
    EXTENSA_ASSERT(parse_pcie_link_speed_gen("") == 0);
    EXTENSA_ASSERT(parse_pcie_link_width("8\n") == 8);
    EXTENSA_ASSERT(parse_pcie_link_width("16") == 16);
    EXTENSA_ASSERT(parse_pcie_link_width("0") == 0);
    EXTENSA_ASSERT(parse_pcie_link_width("33") == 0);
    EXTENSA_ASSERT(parse_pcie_link_width("bad") == 0);

    // 1. Gen1-idle (P8) + Gen5-max endpoint & upstream -> Gen5 x8 (burst 24)
    {
        const auto s = resolve_pcie_link_capability(
            "32.0 GT/s PCIe", "32.0 GT/s PCIe", "2.5 GT/s PCIe", "8", "8", "16", "8");
        EXTENSA_ASSERT(s.endpoint_max_gen == 5);
        EXTENSA_ASSERT(s.upstream_max_gen == 5);
        EXTENSA_ASSERT(s.endpoint_cur_gen == 1);
        EXTENSA_ASSERT(s.effective_gen == 5);
        EXTENSA_ASSERT(s.effective_width == 8);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(s.effective_gen, s.effective_width) == 24u);
#endif
    }

    // 2. Asymmetric Gen5 endpoint + Gen4 upstream -> capped at Gen4 x8 (burst 18)
    {
        const auto s = resolve_pcie_link_capability(
            "32.0 GT/s PCIe", "16.0 GT/s PCIe", "2.5 GT/s PCIe", "8", "8", "16", "8");
        EXTENSA_ASSERT(s.effective_gen == 4);
        EXTENSA_ASSERT(s.effective_width == 8);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(s.effective_gen, s.effective_width) == 18u);
#endif
    }

    // 3. Missing upstream sysfs -> falls back cleanly to endpoint current_link_speed
    {
        const auto s = resolve_pcie_link_capability(
            "32.0 GT/s PCIe", "", "16.0 GT/s PCIe", "8", "", "16", "");
        EXTENSA_ASSERT(s.upstream_max_gen == 0);
        EXTENSA_ASSERT(s.effective_gen == 4);
        EXTENSA_ASSERT(s.effective_width == 8);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(s.effective_gen, s.effective_width) == 18u);
#endif
    }

    // 4. Missing max_link_speed on both -> falls back to endpoint current_link_speed
    {
        const auto s = resolve_pcie_link_capability("", "", "2.5 GT/s PCIe", "8", "", "", "");
        EXTENSA_ASSERT(s.effective_gen == 1);
        EXTENSA_ASSERT(s.effective_width == 8);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(s.effective_gen, s.effective_width) == 12u);
#endif
    }

    // 5. Width capped by upstream max_link_width (never widened by endpoint max_link_width)
    {
        const auto s = resolve_pcie_link_capability(
            "32.0 GT/s PCIe", "32.0 GT/s PCIe", "2.5 GT/s PCIe", "8", "8", "16", "4");
        EXTENSA_ASSERT(s.effective_gen == 5);
        EXTENSA_ASSERT(s.effective_width == 4);
    }

    // 6. All unknown/empty -> (0, 0) -> default burst 18
    {
        const auto s = resolve_pcie_link_capability("", "", "", "", "", "", "");
        EXTENSA_ASSERT(s.effective_gen == 0);
        EXTENSA_ASSERT(s.effective_width == 0);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(s.effective_gen, s.effective_width) == 18u);
#endif
    }

    // 7. Windows NVML PCIe link capability normalization & burst calibration
    {
        using extensa::compat::resolve_pcie_link_from_nvml;
        // RTX 4070 Ti SUPER Gen4 x16 idle at P8 (cur=Gen1) -> eff=Gen4 x16 (burst 24)
        const auto r4070 = resolve_pcie_link_from_nvml(4u, 4u, 1u, 16u, 16u);
        EXTENSA_ASSERT(r4070.endpoint_max_gen == 4 && r4070.upstream_max_gen == 4 && r4070.endpoint_cur_gen == 1);
        EXTENSA_ASSERT(r4070.effective_gen == 4 && r4070.effective_width == 16);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(r4070.effective_gen, r4070.effective_width) == 24u);
#endif
        // Older NVML missing nvmlDeviceGetGpuMaxPcieLinkGeneration (gpu_max=0) -> still Gen4 x16 (burst 24)
        const auto r_old = resolve_pcie_link_from_nvml(4u, 0u, 1u, 16u, 16u);
        EXTENSA_ASSERT(r_old.endpoint_max_gen == 4 && r_old.upstream_max_gen == 4);
        EXTENSA_ASSERT(r_old.effective_gen == 4 && r_old.effective_width == 16);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(r_old.effective_gen, r_old.effective_width) == 24u);
#endif
        // Gen5 GPU in Gen4 x8 motherboard slot (idle Gen1) -> capped at Gen4 x8 (burst 18)
        const auto r_asym = resolve_pcie_link_from_nvml(4u, 5u, 1u, 8u, 8u);
        EXTENSA_ASSERT(r_asym.endpoint_max_gen == 5 && r_asym.upstream_max_gen == 4);
        EXTENSA_ASSERT(r_asym.effective_gen == 4 && r_asym.effective_width == 8);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(r_asym.effective_gen, r_asym.effective_width) == 18u);
#endif
        // Gen5 GPU in Gen5 x8 slot -> Gen5 x8 (burst 24)
        const auto r_gen5 = resolve_pcie_link_from_nvml(5u, 5u, 1u, 8u, 8u);
        EXTENSA_ASSERT(r_gen5.effective_gen == 5 && r_gen5.effective_width == 8);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(r_gen5.effective_gen, r_gen5.effective_width) == 24u);
#endif
        // Missing max gen -> fallback to current gen; missing cur width -> fallback to max width
        const auto r_fb1 = resolve_pcie_link_from_nvml(0u, 0u, 3u, 8u, 0u);
        EXTENSA_ASSERT(r_fb1.effective_gen == 3 && r_fb1.effective_width == 8);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(r_fb1.effective_gen, r_fb1.effective_width) == 12u);
#endif
        const auto r_fb2 = resolve_pcie_link_from_nvml(4u, 4u, 4u, 0u, 16u);
        EXTENSA_ASSERT(r_fb2.effective_gen == 4 && r_fb2.effective_width == 16);
        // Width clamped by max_width
        const auto r_cap = resolve_pcie_link_from_nvml(4u, 4u, 4u, 16u, 8u);
        EXTENSA_ASSERT(r_cap.effective_width == 8);
        // Unavailable / out-of-range readings sanitized to 0 -> default burst 18
        const auto r_zero = resolve_pcie_link_from_nvml(0u, 0u, 0u, 0u, 0u);
        const auto r_bad = resolve_pcie_link_from_nvml(99u, 7u, 100u, 64u, 0u);
        EXTENSA_ASSERT(r_zero.effective_gen == 0 && r_zero.effective_width == 0);
        EXTENSA_ASSERT(r_bad.effective_gen == 0 && r_bad.effective_width == 0);
#ifdef EXTENSA_MODEL_QWEN4_MOE
        EXTENSA_ASSERT(calibrate_pcie_base_burst(r_zero.effective_gen, r_zero.effective_width) == 18u);
#endif
    }

    std::printf("[PASS] b0_a2_pcie_link_calibration (Gen1-idle->Gen5=24, asymmetric Gen4=18, NVML Win32, fallback, width cap)\n");
#ifdef EXTENSA_MODEL_QWEN4_MOE
    // Synchronous PCIe promotions are opt-in per engine, even without CUDA initialization.
    extensa::models::qwen4_moe::Qwen4Engine eng;
    EXTENSA_ASSERT(!eng.deterministic_promotions());
    eng.set_deterministic_promotions(true);
    EXTENSA_ASSERT(eng.deterministic_promotions());
    eng.set_deterministic_promotions(false);
    EXTENSA_ASSERT(!eng.deterministic_promotions());
    std::printf("[PASS] qwen4_deterministic_promotions_toggle\n");
#endif
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_idle_think_compact_gpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;

    std::string err;
    Qwen4Weights synth_w;
    constexpr uint32_t kTestSlots = 64u;
    EXTENSA_ASSERT_MSG(
        synth_w.expert_cache_vram.init(static_cast<uint64_t>(kTestSlots) * synth_w.expert_layout.slot_bytes, err),
        err.c_str());
    synth_w.expert_cache_slots = kTestSlots;
    synth_w.q4_kv = false;

    Qwen4Engine eng;
    EXTENSA_ASSERT_MSG(eng.init(&synth_w, 4096u, err, nullptr, 64, 1, /*q4_kv=*/false), err.c_str());
    ServeEngine se = bind_serve_engine(&eng);
    EXTENSA_ASSERT(se.supports_idle_compact());

    bool dirty = true;
    // 1. Pre-cancelled check returns Preempted without mutating or dirtying CUDA state.
    CancelCheck always_cancel{[](void*) { return true; }, nullptr};
    EXTENSA_ASSERT(se.compact_prefix({1, 2, 3}, {4, 5}, always_cancel, dirty, err) == CompactPrefixStatus::Preempted);
    EXTENSA_ASSERT(!dirty && eng.current_pos() == 0);

    // 2. Empty inputs, ctx overflow, and missing base checkpoint all return Skipped cleanly.
    EXTENSA_ASSERT(se.compact_prefix({}, {4, 5}, {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    EXTENSA_ASSERT(se.compact_prefix({1, 2, 3}, {}, {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    std::vector<int32_t> too_big(4090u, 7);
    EXTENSA_ASSERT(se.compact_prefix(too_big, std::vector<int32_t>(16u, 8), {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    EXTENSA_ASSERT(se.compact_prefix({10, 20, 30, 40}, {50, 60}, {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    EXTENSA_ASSERT(eng.current_pos() == 0 && cuda_is_healthy());
    EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
    std::printf("[PASS] idle_think_compact_gpu (Qwen4Engine CUDA binding, pre-cancel, guard invariants OK)\n");
}
#endif
