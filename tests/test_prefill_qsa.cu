#include "test_common.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "test_prefill_qsa.hpp"

#include <cuda_fp8.h>
#include <limits>
#include <type_traits>

namespace extensa::models::qwen4_moe::kernels::qsa_internal {
decltype(qsa_prefill_i8_tc_window) qsa_prefill_i8_tc_compact_window;
}

namespace {

using namespace extensa::tests::prefill_qsa_detail;
namespace K = extensa::models::qwen4_moe::kernels;

static uint8_t pack_i4_pair_host(int q0, int q1) {
    const uint8_t n0 = static_cast<uint8_t>((q0 < 0) ? (8 | (-q0)) : q0);
    const uint8_t n1 = static_cast<uint8_t>((q1 < 0) ? (8 | (-q1)) : q1);
    return static_cast<uint8_t>((n1 << 4) | (n0 & 0xFu));
}

// -----------------------------------------------------------------------------------------------
// W1-1. QMMA.SF (EXTENSA_QSA_QMMA_SF=1 vs 0): bit-exact parity + micro-timing on 8.4K prefill!
// -----------------------------------------------------------------------------------------------
static void test_w1_qmma_sf(cudaStream_t stream) {
    std::string err;
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kD = 256u;
    constexpr uint32_t kBudget = 2048u;
    constexpr uint32_t kBatch = 512u;
    constexpr int32_t kBasePos = 7888;
    constexpr uint32_t kSeqMax = static_cast<uint32_t>(kBasePos) + kBatch;  // 8400
    constexpr uint32_t kNeedBlocks = kBudget >> 2;

    Rng rng(0x51a773a001ull);
    std::vector<uint8_t> h_q_fp8(static_cast<size_t>(kBatch) * kHq * kD);
    std::vector<float> h_q_sc(static_cast<size_t>(kBatch) * kHq);
    std::vector<uint16_t> h_qfull_bf16(static_cast<size_t>(kBatch) * kHq * 512u);
    std::vector<int8_t> h_k(static_cast<size_t>(kSeqMax) * kHkv * 128u);
    std::vector<int8_t> h_v(static_cast<size_t>(kSeqMax) * kHkv * 128u);
    std::vector<uint16_t> h_ksc(static_cast<size_t>(kSeqMax) * kHkv * 8u);
    std::vector<uint16_t> h_vsc(static_cast<size_t>(kSeqMax) * kHkv * 8u);
    std::vector<int32_t> h_sel_blk(static_cast<size_t>(kBatch) * kNeedBlocks);

    for (size_t i = 0; i < h_q_fp8.size(); ++i) {
        const float v = rng.uniform(-2.0f, 2.0f);
        h_q_fp8[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
    for (size_t i = 0; i < h_q_sc.size(); ++i) h_q_sc[i] = rng.uniform(0.01f, 0.08f);
    for (size_t i = 0; i < h_qfull_bf16.size(); ++i) h_qfull_bf16[i] = f32_to_bf16_host(rng.uniform(-2.0f, 2.0f));
    for (size_t i = 0; i < h_k.size(); ++i) {
        const int a = static_cast<int>(rng.next_u32() % 15u) - 7;
        const int b = static_cast<int>(rng.next_u32() % 15u) - 7;
        h_k[i] = static_cast<int8_t>(pack_i4_pair_host(a, b));
        const int c = static_cast<int>(rng.next_u32() % 15u) - 7;
        const int d = static_cast<int>(rng.next_u32() % 15u) - 7;
        h_v[i] = static_cast<int8_t>(pack_i4_pair_host(c, d));
    }
    for (size_t i = 0; i < h_ksc.size(); ++i) {
        h_ksc[i] = f32_to_f16_host(rng.uniform(0.05f, 0.25f));
        h_vsc[i] = f32_to_f16_host(rng.uniform(0.05f, 0.25f));
    }
    for (uint32_t t = 0; t < kBatch; ++t) {
        const uint32_t nb = (static_cast<uint32_t>(kBasePos) + t + 1u) >> 2;
        // Realistic QSA sparse pattern: shared anchors + local window across adjacent queries (~75% overlap)!
        const uint32_t grp_base = (t >> 2) * 3u;
        for (uint32_t j = 0; j < kNeedBlocks; ++j) {
            const uint32_t blk = (j < 256u)
                ? (j * 2u)
                : ((j < 448u) ? ((grp_base + (j - 256u) * 5u + (t & 3u)) % (nb - 64u))
                              : (nb - 64u + (j - 448u)));
            h_sel_blk[static_cast<size_t>(t) * kNeedBlocks + j] = static_cast<int32_t>(blk << 2);
        }
        std::sort(h_sel_blk.begin() + static_cast<size_t>(t) * kNeedBlocks,
                  h_sel_blk.begin() + static_cast<size_t>(t + 1u) * kNeedBlocks);
        for (uint32_t j = 1; j < kNeedBlocks; ++j) {
            int32_t& cur = h_sel_blk[static_cast<size_t>(t) * kNeedBlocks + j];
            const int32_t prev = h_sel_blk[static_cast<size_t>(t) * kNeedBlocks + j - 1u];
            if (cur <= prev) cur = prev + 4;
        }
    }

    uint8_t* d_q_fp8 = nullptr;
    float* d_q_sc = nullptr;
    uint16_t *d_qfull = nullptr, *d_out_plain = nullptr, *d_out_sf = nullptr;
    int8_t *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t* d_sel = nullptr;
    const size_t out_elems = static_cast<size_t>(kBatch) * kHq * kD;

    EXTENSA_ASSERT(cudaMalloc(&d_q_fp8, h_q_fp8.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_q_sc, h_q_sc.size() * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_qfull, h_qfull_bf16.size() * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_plain, out_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_sf, out_elems * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_k, h_k.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_v, h_v.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_ksc, h_ksc.size() * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_vsc, h_vsc.size() * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_sel, h_sel_blk.size() * sizeof(int32_t)) == cudaSuccess);

    EXTENSA_ASSERT(cudaMemcpy(d_q_fp8, h_q_fp8.data(), h_q_fp8.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_q_sc, h_q_sc.data(), h_q_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_qfull, h_qfull_bf16.data(), h_qfull_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_sel, h_sel_blk.data(), h_sel_blk.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    K::QsaKvView kv{};
    kv.q4_kv = true;

    set_env_val("EXTENSA_QSA_QMMA_SF", "0");
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                             d_qfull, d_out_plain, kBasePos, kBatch,
                                                             kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                       err.c_str());
    set_env_val("EXTENSA_QSA_QMMA_SF", "1");
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                             d_qfull, d_out_sf, kBasePos, kBatch,
                                                             kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                       err.c_str());
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<uint16_t> h_p(out_elems), h_s(out_elems);
    EXTENSA_ASSERT(cudaMemcpy(h_p.data(), d_out_plain, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(h_s.data(), d_out_sf, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    std::vector<float> fp(out_elems), fs(out_elems);
    for (size_t i = 0; i < out_elems; ++i) {
        fp[i] = bf16_to_f32_host(h_p[i]);
        fs[i] = bf16_to_f32_host(h_s[i]);
    }
    const ErrStats st = compare_f32(fp, fs);
    EXTENSA_ASSERT_MSG(st.max_abs <= 1e-6, "QMMA.SF vs plain QMMA must be bit-exact!");

    set_env_val("EXTENSA_QSA_QMMA_SF", "0");
    const float ms_plain = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                                 d_qfull, d_out_plain, kBasePos, kBatch,
                                                                 kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                           err.c_str());
    });
    set_env_val("EXTENSA_QSA_QMMA_SF", "1");
    const float ms_sf = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                                 d_qfull, d_out_sf, kBasePos, kBatch,
                                                                 kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                           err.c_str());
    });
    set_env_val("EXTENSA_QSA_QMMA_SF", nullptr);

    std::printf("[PASS] w1_qmma_sf_prefill_4q_bn64 (max_abs=%.2e rel_l2=%.2e | plain=%.3f ms -> QMMA.SF=%.3f ms [%.2fx])\n",
                st.max_abs, st.rel_l2, ms_plain, ms_sf, ms_plain / std::max(1e-4f, ms_sf));

    // Also verify QMMA.SF bit-exact parity + TC-bound speedup on 8.4K FP8-TC prefill indexer (16Q x 64B)!
    {
        constexpr uint32_t kIdxPages = 9u;  // 9,216 tokens (>= 8,400)
        constexpr uint32_t kIdxStride = 640u;
        constexpr uint32_t kIdxDim = 128u;
        constexpr uint32_t kScStride = 2112u;
        const size_t pg_bytes = K::QsaKvView::kIdxFp8LayerStride;
        uint8_t* d_pool = nullptr;
        uint8_t** d_ptrs = nullptr;
        float *d_qk = nullptr, *d_ln = nullptr, *d_sc_p = nullptr, *d_sc_s = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_pool, kIdxPages * pg_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_ptrs, kIdxPages * sizeof(uint8_t*)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_qk, static_cast<size_t>(kBatch) * kIdxStride * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_ln, kIdxDim * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sc_p, static_cast<size_t>(kBatch) * kScStride * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sc_s, static_cast<size_t>(kBatch) * kScStride * sizeof(float)) == cudaSuccess);

        std::vector<uint8_t> h_pg(pg_bytes);
        std::vector<uint8_t*> h_ptrs(kIdxPages);
        for (uint32_t p = 0u; p < kIdxPages; ++p) {
            for (uint32_t i = 0u; i < K::QsaKvView::kIdxFp8DataBytes; ++i) {
                h_pg[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rng.uniform(-1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3));
            }
            auto* sc = reinterpret_cast<uint16_t*>(h_pg.data() + K::QsaKvView::kIdxFp8ScaleOff);
            for (uint32_t b = 0u; b < 256u; ++b) sc[b] = f32_to_f16_host(rng.uniform(0.05f, 0.35f));
            uint8_t* dst = d_pool + static_cast<size_t>(p) * pg_bytes;
            EXTENSA_ASSERT(cudaMemcpy(dst, h_pg.data(), pg_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            h_ptrs[p] = dst;
        }
        EXTENSA_ASSERT(cudaMemcpy(d_ptrs, h_ptrs.data(), kIdxPages * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
        std::vector<float> h_qk(static_cast<size_t>(kBatch) * kIdxStride), h_ln(kIdxDim);
        for (auto& x : h_qk) x = rng.uniform(-1.5f, 1.5f);
        for (auto& x : h_ln) x = rng.uniform(0.6f, 1.4f);
        EXTENSA_ASSERT(cudaMemcpy(d_qk, h_qk.data(), h_qk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_ln, h_ln.data(), h_ln.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_sc_p, 0, static_cast<size_t>(kBatch) * kScStride * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_sc_s, 0, static_cast<size_t>(kBatch) * kScStride * sizeof(float)) == cudaSuccess);

        K::QsaKvView kv_idx{};
        kv_idx.pages = d_ptrs;
        kv_idx.idx_pages = d_ptrs;
        kv_idx.idx_fp8 = true;
        kv_idx.q4_kv = true;

        set_env_val("EXTENSA_QSA_QMMA_SF", "0");
        EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_p, kScStride,
                                                            kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                            1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        set_env_val("EXTENSA_QSA_QMMA_SF", "1");
        EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_s, kScStride,
                                                            kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                            1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<float> hsp(static_cast<size_t>(kBatch) * kScStride), hss(static_cast<size_t>(kBatch) * kScStride);
        EXTENSA_ASSERT(cudaMemcpy(hsp.data(), d_sc_p, hsp.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(hss.data(), d_sc_s, hss.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const ErrStats sti = compare_f32(hsp, hss);
        EXTENSA_ASSERT_MSG(sti.max_abs <= 1e-6, "QMMA.SF prefill indexer parity failed!");

        set_env_val("EXTENSA_QSA_QMMA_SF", "0");
        const float ms_idx_p = time_cuda_ms(stream, 4, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_p, kScStride,
                                                                kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                                1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        });
        set_env_val("EXTENSA_QSA_QMMA_SF", "1");
        const float ms_idx_s = time_cuda_ms(stream, 4, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_s, kScStride,
                                                                kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                                1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        });
        set_env_val("EXTENSA_QSA_QMMA_SF", nullptr);
        std::printf("[PASS] w1_qmma_sf_prefill_indexer (max_abs=%.2e rel_l2=%.2e | plain=%.3f ms -> QMMA.SF=%.3f ms [%.2fx])\n",
                    sti.max_abs, sti.rel_l2, ms_idx_p, ms_idx_s, ms_idx_p / std::max(1e-4f, ms_idx_s));

        (void) cudaFree(d_pool);
        (void) cudaFree(d_ptrs);
        (void) cudaFree(d_qk);
        (void) cudaFree(d_ln);
        (void) cudaFree(d_sc_p);
        (void) cudaFree(d_sc_s);
    }

    (void) cudaFree(d_q_fp8);
    (void) cudaFree(d_q_sc);
    (void) cudaFree(d_qfull);
    (void) cudaFree(d_out_plain);
    (void) cudaFree(d_out_sf);
    (void) cudaFree(d_k);
    (void) cudaFree(d_v);
    (void) cudaFree(d_ksc);
    (void) cudaFree(d_vsc);
    (void) cudaFree(d_sel);
}

// -----------------------------------------------------------------------------------------------
// W1-2 & W1-3. 2-Token Packed Dense QSA Verify + Single-Split Reduce Skip + __any_sync O-Rescale
// -----------------------------------------------------------------------------------------------
static void test_w1_dense_2tok_and_orescale(cudaStream_t stream) {
    std::string err;
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kD = 256u;
    constexpr uint32_t kMaxSeq = 2048u;
    constexpr uint32_t kMaxBatch = 8u;
    constexpr uint32_t kSplitFloats = kMaxBatch * kHq * 32u * K::QsaKvView::kSplitStrideFloats;

    Rng rng(0x51a773a002ull);
    std::vector<float> h_q(static_cast<size_t>(kMaxBatch) * kHq * kD);
    std::vector<float> h_qfull(static_cast<size_t>(kMaxBatch) * kHq * 512u);
    std::vector<int8_t> h_k(static_cast<size_t>(kMaxSeq) * kHkv * 128u);
    std::vector<int8_t> h_v(static_cast<size_t>(kMaxSeq) * kHkv * 128u);
    std::vector<uint16_t> h_ksc(static_cast<size_t>(kMaxSeq) * kHkv * 8u);
    std::vector<uint16_t> h_vsc(static_cast<size_t>(kMaxSeq) * kHkv * 8u);

    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = rng.uniform(-1.5f, 1.5f);
    for (size_t i = 0; i < h_qfull.size(); ++i) h_qfull[i] = rng.uniform(-2.0f, 2.0f);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = static_cast<int8_t>(pack_i4_pair_host(static_cast<int>(rng.next_u32() % 15u) - 7,
                                                       static_cast<int>(rng.next_u32() % 15u) - 7));
        h_v[i] = static_cast<int8_t>(pack_i4_pair_host(static_cast<int>(rng.next_u32() % 15u) - 7,
                                                       static_cast<int>(rng.next_u32() % 15u) - 7));
    }
    for (size_t i = 0; i < h_ksc.size(); ++i) {
        h_ksc[i] = f32_to_f16_host(rng.uniform(0.05f, 0.25f));
        h_vsc[i] = f32_to_f16_host(rng.uniform(0.05f, 0.25f));
    }
    // Inject strong sink at token 0 so 90%+ of later tiles have alpha == 1.0f (exercises __any_sync skip!).
    for (uint32_t kh = 0; kh < kHkv; ++kh) {
        for (uint32_t g = 0; g < 8u; ++g) {
            h_ksc[kh * 8u + g] = f32_to_f16_host(1.5f);
        }
    }

    float *d_q = nullptr, *d_qfull = nullptr, *d_out_ref = nullptr, *d_out_2tok = nullptr, *d_split = nullptr;
    int8_t *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_ksc = nullptr, *d_vsc = nullptr;
    const size_t out_bytes = static_cast<size_t>(kMaxBatch) * kHq * kD * sizeof(float);

    EXTENSA_ASSERT(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_qfull, h_qfull.size() * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_ref, out_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_2tok, out_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_split, static_cast<size_t>(kSplitFloats) * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_k, h_k.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_v, h_v.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_ksc, h_ksc.size() * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_vsc, h_vsc.size() * sizeof(uint16_t)) == cudaSuccess);

    EXTENSA_ASSERT(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_qfull, h_qfull.data(), h_qfull.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    K::QsaKvView kv{};
    kv.q4_kv = true;

    struct Case { int32_t base_pos; uint32_t batch; uint32_t split_floats; double max_tol; double min_cos; };
    const Case cases[] = {
        {24, 1u, kSplitFloats, 1e-6, 0.9999999},                          // Single-split reduce skip on B=1 (bit-exact!)
        {48, 8u, kHq * 8u * K::QsaKvView::kSplitStrideFloats, 1e-6, 0.9999999},  // 1-split bit-exact 2-tok + reduce skip!
        {48, 8u, kSplitFloats, 2e-2, 0.9999},                             // 1-split vs 2-split cross-boundary FP8 P-quant
        {500, 7u, kHq * 7u * K::QsaKvView::kSplitStrideFloats, 1e-6, 0.9999999}, // 1-split bit-exact odd batch (has_q1=false tail!)
        {1024, 8u, kHq * 8u * K::QsaKvView::kSplitStrideFloats, 1e-6, 0.9999999},// 1-split bit-exact 2-tok vs 1-tok at 1K!
        {1024, 8u, kSplitFloats, 2e-2, 0.9999},                           // Multi-split 2-tok vs 1-tok at 1K
        {2040, 8u, kSplitFloats, 2e-2, 0.9999},                           // Max dense 2048 multi-split 2-tok vs 1-tok
    };

    for (const auto& c : cases) {
        const size_t n_out = static_cast<size_t>(c.batch) * kHq * kD;
        // A single query cannot enter the packed two-token kernel.
        for (uint32_t t = 0; t < c.batch; ++t) {
            const size_t off = static_cast<size_t>(t) * kHq * kD;
            EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(
                d_q + off, d_k, d_ksc, d_v, d_vsc, d_qfull + 2u * off, d_out_ref + off,
                c.base_pos + static_cast<int32_t>(t), 1u, kHq, kHkv, kD, stream, err,
                nullptr, 2048, kv, d_split, 0u, c.split_floats / c.batch), err.c_str());
        }
        EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(d_q, d_k, d_ksc, d_v, d_vsc, d_qfull, d_out_2tok,
                                                             c.base_pos, c.batch, kHq, kHkv, kD, stream, err,
                                                             nullptr, 2048, kv, d_split, 0u, c.split_floats),
                           err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<float> href(n_out), h2t(n_out);
        EXTENSA_ASSERT(cudaMemcpy(href.data(), d_out_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h2t.data(), d_out_2tok, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const ErrStats st = compare_f32(href, h2t);
        EXTENSA_ASSERT_MSG(st.max_abs <= c.max_tol && st.cosine >= c.min_cos,
                           "2-tok dense QSA verify parity check failed!");
        if (c.max_tol <= 1e-6) {
            std::printf("[PASS] w1_dense_2tok_exact (pos=%d B=%u: max_abs=%.2e rel_l2=%.2e)\n",
                        c.base_pos, c.batch, st.max_abs, st.rel_l2);
        }
    }

    // Micro-timing at pos=24 (single-split reduce skip), pos=48, pos=1024, pos=2040 (10 QSA layers/round)
    for (int32_t pos : {24, 48, 1024, 2040}) {
        const float ms_new_10L = time_cuda_ms(stream, 10, 50, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(d_q, d_k, d_ksc, d_v, d_vsc, d_qfull, d_out_2tok,
                                                                 pos, 8u, kHq, kHkv, kD, stream, err,
                                                                 nullptr, 2048, kv, d_split, 0u, kSplitFloats),
                               err.c_str());
        }) * 10.0f;
        std::printf("[PASS] w1_dense_2tok_bench (pos=%d B=8 10L: %.3f ms)\n", pos, ms_new_10L);
    }

    (void) cudaFree(d_q);
    (void) cudaFree(d_qfull);
    (void) cudaFree(d_out_ref);
    (void) cudaFree(d_out_2tok);
    (void) cudaFree(d_split);
    (void) cudaFree(d_k);
    (void) cudaFree(d_v);
    (void) cudaFree(d_ksc);
    (void) cudaFree(d_vsc);
}

// -----------------------------------------------------------------------------------------------
// W1-4. Vectorized Zero-Barrier gdn_out_norm_gate
// -----------------------------------------------------------------------------------------------
static void test_w1_gdn_norm_v2(cudaStream_t stream) {
    std::string err;
    constexpr uint32_t kHv = 32u;
    constexpr uint32_t kHd = 128u;
    constexpr uint32_t kBatch = 8u;
    constexpr float kEps = 1e-6f;
    const size_t n_elems = static_cast<size_t>(kBatch) * kHv * kHd;

    Rng rng(0x51a773a004ull);
    std::vector<float> h_attn(n_elems), h_z(n_elems), h_gamma(kHd);
    for (size_t i = 0; i < n_elems; ++i) {
        h_attn[i] = rng.uniform(-3.0f, 3.0f);
        h_z[i] = rng.uniform(-4.0f, 4.0f);
    }
    for (uint32_t i = 0; i < kHd; ++i) h_gamma[i] = rng.uniform(0.5f, 1.5f);

    float *d_attn = nullptr, *d_z = nullptr, *d_gamma = nullptr, *d_out_v2 = nullptr;
    EXTENSA_ASSERT(cudaMalloc(&d_attn, n_elems * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_z, n_elems * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_gamma, kHd * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_v2, n_elems * sizeof(float)) == cudaSuccess);

    EXTENSA_ASSERT(cudaMemcpy(d_attn, h_attn.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_z, h_z.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_gamma, h_gamma.data(), kHd * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    for (uint32_t b : {1u, 8u}) {
        const size_t cnt = static_cast<size_t>(b) * kHv * kHd;
        EXTENSA_ASSERT_MSG(K::gdn_out_norm_gate(d_attn, d_z, d_gamma, d_out_v2, kHv, kHd, kEps, stream, err, b), err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<float> h1(cnt), h2(cnt);
        for (size_t off = 0; off < cnt; off += kHd) {
            double sum_sq = 0.0;
            for (size_t i = off; i < off + kHd; ++i) sum_sq += static_cast<double>(h_attn[i]) * h_attn[i];
            const double rms = std::sqrt(sum_sq / kHd + kEps);
            for (size_t i = off; i < off + kHd; ++i) {
                h1[i] = static_cast<float>(h_attn[i] * h_gamma[i - off] / (rms * (1.0 + std::exp(-h_z[i]))));
            }
        }
        EXTENSA_ASSERT(cudaMemcpy(h2.data(), d_out_v2, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const ErrStats st = compare_f32(h1, h2);
        EXTENSA_ASSERT_MSG(st.max_abs <= 1e-5 && st.rel_l2 <= 1e-6, "gdn_out_norm_gate V2 parity failed!");

        const float ms_v2_30L = time_cuda_ms(stream, 10, 100, [&]() {
            EXTENSA_ASSERT_MSG(K::gdn_out_norm_gate(d_attn, d_z, d_gamma, d_out_v2, kHv, kHd, kEps, stream, err, b), err.c_str());
        }) * 30.0f;
        std::printf("[PASS] w1_gdn_norm_v2 (B=%u 30L: max_abs=%.2e | %.3f ms)\n", b, st.max_abs, ms_v2_30L);
    }

    (void) cudaFree(d_attn);
    (void) cudaFree(d_z);
    (void) cudaFree(d_gamma);
    (void) cudaFree(d_out_v2);
}

// -----------------------------------------------------------------------------------------------
// W1-5. NVIDIA GVR Exact Top-K + 52-CTA cp.async Indexer
// -----------------------------------------------------------------------------------------------
static void test_w1_gvr_topk_and_52cta_indexer(cudaStream_t stream) {
    std::string err;
    constexpr int32_t kBudget = 2048;
    constexpr uint32_t kBatch = 8u;
    constexpr uint32_t kMaxBlocks = 35000u;  // 140K context (exercises BOTH 64K and >128K radix_par!)
    constexpr uint32_t kStride = kMaxBlocks + 19u;  // Intentionally non-4-aligned!

    Rng rng(0x51a773a005ull);
    std::vector<float> h_scores(static_cast<size_t>(kBatch) * kStride, 0.0f);
    for (uint32_t r = 0u; r < kBatch; ++r) {
        float* row = h_scores.data() + static_cast<size_t>(r) * kStride;
        if (r == 1u) {
            // All-equal scores (stress Case 2 massive-tie exact fast path!)
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) row[b] = -3.25f;
        } else if (r == 2u) {
            // Heavy partial ties + negatives + -0.0f + NaNs!
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                const uint32_t m = b % 17u;
                if (m == 0u) row[b] = 4.25f;
                else if (m == 1u) row[b] = -0.0f;
                else if (m == 2u) row[b] = -1.5f;
                else if (m == 3u) row[b] = std::numeric_limits<float>::quiet_NaN();
                else row[b] = static_cast<float>(m) * 0.25f;
            }
            for (uint32_t k = 0u; k < 300u; ++k) row[(k * 997u) % kMaxBlocks] = 9.5f;
        } else if (r == 3u) {
            // Near-equal mantissas (stress full 32-bit refinement!)
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) row[b] = 1.0f + static_cast<float>(b) * 1e-6f;
        } else {
            // Realistic QSA ReLU-sum scores (zeros + exponential tail + exact boundary ties)
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                const float u = rng.uniform(0.0f, 1.0f);
                row[b] = (u < 0.35f) ? 0.0f : (-std::log(std::max(1e-7f, 1.0f - u)) * 2.5f);
            }
            for (uint32_t k = 0u; k < 150u; ++k) row[(k * 211u + r * 17u) % kMaxBlocks] = 12.25f;
        }
    }

    float* d_scores = nullptr;
    int32_t *d_out_ref = nullptr, *d_out_gvr = nullptr;
    void* d_scratch = nullptr;
    const size_t sc_bytes = h_scores.size() * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(kBatch) * static_cast<uint32_t>(kBudget) * sizeof(int32_t);
    const size_t scratch_bytes = K::qsa_radix_par_scratch_bytes(kBatch);

    EXTENSA_ASSERT(cudaMalloc(&d_scores, sc_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_ref, out_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_gvr, out_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_scratch, scratch_bytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_scores, h_scores.data(), sc_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    // 5a. Bit-exact 0/N block-ID parity across 32K, 64K, and 140K (>128K!) for compact=false & true
    for (int32_t base_pos : {32760, 65528, 139990}) {
        for (int compact = 0; compact < 2; ++compact) {
            const bool is_compact = (compact == 1);
            const uint32_t out_stride = is_compact ? (static_cast<uint32_t>(kBudget) >> 2)
                                                   : static_cast<uint32_t>(kBudget);
            const size_t elems = static_cast<size_t>(kBatch) * out_stride;

            EXTENSA_ASSERT(cudaMemset(d_out_ref, 0xAA, elems * sizeof(int32_t)) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemset(d_out_gvr, 0xBB, elems * sizeof(int32_t)) == cudaSuccess);

            // Reference: single-CTA exact radix (force_parallel = false)
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_ref, base_pos, 0u,
                                                                kBatch, kBudget, 0u, is_compact,
                                                                /*force_parallel=*/false, nullptr, stream, err),
                               err.c_str());
            // GVR exact Top-K (run twice to verify BOTH cold-start and warm-start!)
            for (int rep = 0; rep < 2; ++rep) {
                EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_gvr, base_pos, 0u,
                                                                    kBatch, kBudget, 0u, is_compact,
                                                                    /*force_parallel=*/true, d_scratch, stream, err),
                                   err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            std::vector<int32_t> href(elems), hgvr(elems);
            EXTENSA_ASSERT(cudaMemcpy(href.data(), d_out_ref, elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(hgvr.data(), d_out_gvr, elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

            size_t diffs = 0;
            for (uint32_t r = 0u; r < kBatch; ++r) {
                const uint32_t seq_len = static_cast<uint32_t>(base_pos + static_cast<int32_t>(r) + 1);
                const uint32_t tail_len = seq_len & 3u;
                const uint32_t need_blocks = (static_cast<uint32_t>(kBudget) - tail_len) >> 2;
                const uint32_t valid_len = is_compact ? need_blocks : ((need_blocks << 2) + tail_len);
                for (uint32_t i = 0u; i < valid_len; ++i) {
                    if (href[static_cast<size_t>(r) * out_stride + i] !=
                        hgvr[static_cast<size_t>(r) * out_stride + i]) {
                        ++diffs;
                    }
                }
            }
            EXTENSA_ASSERT_MSG(diffs == 0, "GVR Exact Top-K produced block-ID diff vs radix!");
        }
    }

    // 5b. Isolated Top-K micro-timing at 64K (vs 1-CTA radix) and 140K (vs single-CTA radix) on realistic rows!
    // Overwrite rows 1..3 with realistic scores for fair benchmark timing (not all-NaN adversarial rows).
    for (uint32_t r = 1u; r <= 3u; ++r) {
        float* row = h_scores.data() + static_cast<size_t>(r) * kStride;
        for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
            const float u = rng.uniform(0.0f, 1.0f);
            row[b] = (u < 0.35f) ? 0.0f : (-std::log(std::max(1e-7f, 1.0f - u)) * 2.5f);
        }
    }
    EXTENSA_ASSERT(cudaMemcpy(d_scores, h_scores.data(), sc_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    {
        // 64K: GVR vs single-CTA radix (10 layers/round)
        const float ms_radix_64k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_ref, 65528, 0u,
                                                                kBatch, kBudget, 0u, false, false, nullptr, stream, err),
                               err.c_str());
        }) * 10.0f;
        const float ms_gvr_64k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_gvr, 65528, 0u,
                                                                kBatch, kBudget, 0u, false, true, d_scratch, stream, err),
                               err.c_str());
        }) * 10.0f;

        // 140K (>128K): GVR (2 launches) vs single-CTA radix (10 layers/round)
        const float ms_radix_140k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_ref, 139990, 0u,
                                                                kBatch, kBudget, 0u, false, false, nullptr, stream, err),
                               err.c_str());
        }) * 10.0f;
        const float ms_gvr_140k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_gvr, 139990, 0u,
                                                                kBatch, kBudget, 0u, false, true, d_scratch, stream, err),
                               err.c_str());
        }) * 10.0f;

        std::printf("[PASS] w1_gvr_topk_exact (0/N diffs @ 32K/64K/140K | 64K 10L: radix=%.3f ms -> GVR=%.3f ms [%.2fx]; "
                    "140K 10L: radix=%.3f ms -> GVR=%.3f ms [%.2fx])\n",
                    ms_radix_64k_10L, ms_gvr_64k_10L, ms_radix_64k_10L / std::max(1e-4f, ms_gvr_64k_10L),
                    ms_radix_140k_10L, ms_gvr_140k_10L, ms_radix_140k_10L / std::max(1e-4f, ms_gvr_140k_10L));
    }

    // 5c. Full end-to-end 52-CTA cp.async FP8-TC Indexer + GVR Top-K at 64K & 131K (0/N diffs + speedup!)
    {
        constexpr uint32_t kPages = 132u;  // 135,168 tokens (> 131K!)
        constexpr uint32_t kIdxHeads = 4u;
        constexpr uint32_t kIdxDim = 128u;
        constexpr uint32_t kIdxStride = 640u;
        const size_t idx_page_bytes = K::QsaKvView::kIdxFp8LayerStride;  // 33,280 B/page (single test layer 0)

        uint8_t* d_idx_pool = nullptr;
        uint8_t** d_idx_ptrs = nullptr;
        float *d_idx_qk = nullptr, *d_q_ln = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_idx_pool, static_cast<size_t>(kPages) * idx_page_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_idx_ptrs, kPages * sizeof(uint8_t*)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_idx_qk, static_cast<size_t>(kBatch) * kIdxStride * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_q_ln, kIdxDim * sizeof(float)) == cudaSuccess);

        std::vector<uint8_t> h_page(idx_page_bytes);
        for (uint32_t b = 0u; b < 256u; ++b) {
            for (uint32_t d = 0u; d < 128u; ++d) {
                h_page[b * 128u + d] = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(rng.uniform(-1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3));
            }
            reinterpret_cast<uint16_t*>(h_page.data() + K::QsaKvView::kIdxFp8ScaleOff)[b] =
                f32_to_f16_host(rng.uniform(0.05f, 0.35f));
        }
        std::vector<uint8_t*> h_ptrs(kPages);
        for (uint32_t p = 0u; p < kPages; ++p) {
            auto* sc_p = reinterpret_cast<uint16_t*>(h_page.data() + K::QsaKvView::kIdxFp8ScaleOff);
            for (uint32_t b = 0u; b < 256u; ++b) {
                sc_p[b] = f32_to_f16_host(rng.uniform(0.05f, 0.45f));
            }
            uint8_t* dst = d_idx_pool + static_cast<size_t>(p) * idx_page_bytes;
            EXTENSA_ASSERT(cudaMemcpy(dst, h_page.data(), idx_page_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            h_ptrs[p] = dst;
        }
        EXTENSA_ASSERT(cudaMemcpy(d_idx_ptrs, h_ptrs.data(), kPages * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);

        std::vector<float> h_qk(static_cast<size_t>(kBatch) * kIdxStride);
        std::vector<float> h_ln(kIdxDim);
        for (size_t i = 0; i < h_qk.size(); ++i) h_qk[i] = rng.uniform(-1.5f, 1.5f);
        for (size_t i = 0; i < h_ln.size(); ++i) h_ln[i] = rng.uniform(0.6f, 1.4f);
        EXTENSA_ASSERT(cudaMemcpy(d_idx_qk, h_qk.data(), h_qk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_q_ln, h_ln.data(), h_ln.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        K::QsaKvView kv{};
        kv.pages = d_idx_ptrs;  // non-null assertion guard
        kv.idx_pages = d_idx_ptrs;
        kv.layer_idx = 0u;
        kv.idx_fp8 = true;
        kv.q4_kv = true;

        // Compare the 16-query split grid with the independent 8-query scorer.
        // Leave the final query group and the final K tile partially filled.
        constexpr uint32_t rows = 33u, pitch = 8224u;
        constexpr int32_t base = 32769;
        float *queries = nullptr, *scores16 = nullptr, *scores8 = nullptr;
        constexpr size_t bytes = rows * pitch * sizeof(float);
        EXTENSA_ASSERT(cudaMalloc(&queries, rows * kIdxStride * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&scores16, bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&scores8, bytes) == cudaSuccess);
        h_qk.resize(rows * kIdxStride);
        for (auto& x : h_qk) x = rng.uniform(-1.5f, 1.5f);
        EXTENSA_ASSERT(cudaMemcpy(queries, h_qk.data(), h_qk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        for (uint32_t heads : {3u, 4u}) {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(
                queries, kIdxStride, d_q_ln, scores16, pitch, base, rows, kBudget,
                heads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv, 0, nullptr), err.c_str());
            for (uint32_t off = 0; off < rows; off += kBatch) {
                EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(
                    queries + off * kIdxStride, kIdxStride, d_q_ln, scores8 + off * pitch, pitch,
                    base + static_cast<int32_t>(off), std::min(kBatch, rows - off), kBudget,
                    heads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv, 0, nullptr), err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            std::vector<float> a(rows * pitch), b(rows * pitch);
            EXTENSA_ASSERT(cudaMemcpy(a.data(), scores16, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(b.data(), scores8, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t valid = (base + r + 1u) / 4u;
                EXTENSA_ASSERT(std::memcmp(a.data() + r * pitch, b.data() + r * pitch, valid * sizeof(float)) == 0);
            }
        }
        (void) cudaFree(queries);
        (void) cudaFree(scores16);
        (void) cudaFree(scores8);

        for (int32_t ctx_pos : {65528, 134000}) {
            const uint32_t sc_stride = (static_cast<uint32_t>(ctx_pos) + kBatch) / 4u + 16u;
            EXTENSA_ASSERT_MSG(K::qsa_indexer_select_window(d_idx_qk, kIdxStride, d_q_ln, nullptr,
                                                            d_scores, sc_stride, d_out_gvr, ctx_pos, kBatch, kBudget,
                                                            kIdxHeads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv,
                                                            0u, 0, nullptr, false, false, d_scratch),
                               err.c_str());
            // Run single-CTA radix over the same scores to check the selected cells independently.
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(
                d_scores, sc_stride, d_out_ref, ctx_pos, 0u, kBatch, kBudget, 0u, false, false, nullptr, stream, err),
                err.c_str());
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            const size_t elems = static_cast<size_t>(kBatch) * static_cast<uint32_t>(kBudget);
            std::vector<int32_t> href(elems), hgvr(elems);
            EXTENSA_ASSERT(cudaMemcpy(href.data(), d_out_ref, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(hgvr.data(), d_out_gvr, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            size_t diffs = 0;
            for (uint32_t r = 0u; r < kBatch; ++r) {
                const uint32_t seq_len = static_cast<uint32_t>(ctx_pos + static_cast<int32_t>(r) + 1);
                const uint32_t tail_len = seq_len & 3u;
                const uint32_t need_blocks = (static_cast<uint32_t>(kBudget) - tail_len) >> 2;
                const uint32_t valid_len = (need_blocks << 2) + tail_len;
                for (uint32_t i = 0u; i < valid_len; ++i) {
                    if (href[static_cast<size_t>(r) * static_cast<uint32_t>(kBudget) + i] !=
                        hgvr[static_cast<size_t>(r) * static_cast<uint32_t>(kBudget) + i]) {
                        ++diffs;
                    }
                }
            }
            EXTENSA_ASSERT_MSG(diffs == 0, "52-CTA cp.async Indexer + GVR produced cell-ID diff vs baseline!");

            const float ms_new_10L = time_cuda_ms(stream, 5, 25, [&]() {
                EXTENSA_ASSERT_MSG(K::qsa_indexer_select_window(d_idx_qk, kIdxStride, d_q_ln, nullptr,
                                                                d_scores, sc_stride, d_out_gvr, ctx_pos, kBatch, kBudget,
                                                                kIdxHeads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv,
                                                                0u, 0, nullptr, false, false, d_scratch),
                                   err.c_str());
            }) * 10.0f;
            std::printf("[PASS] w1_52cta_idx_gvr_e2e (ctx=%d B=8 10L: 0/N diffs | %.3f ms)\n",
                        ctx_pos + static_cast<int32_t>(kBatch), ms_new_10L);
        }

        (void) cudaFree(d_idx_pool);
        (void) cudaFree(d_idx_ptrs);
        (void) cudaFree(d_idx_qk);
        (void) cudaFree(d_q_ln);
    }

    (void) cudaFree(d_scores);
    (void) cudaFree(d_out_ref);
    (void) cudaFree(d_out_gvr);
    (void) cudaFree(d_scratch);
}

template <class T>
static T* upload_prefill(extensa::VramArena& arena, const std::vector<T>& data) {
    const size_t bytes = data.size() * sizeof(T);
    auto* dst = static_cast<T*>(arena.alloc(bytes));
    EXTENSA_ASSERT(cudaMemcpy(dst, data.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    return dst;
}

static void test_i8_compact_prefill(cudaStream_t stream) {
    using KV = K::QsaKvView;
    if (!K::qsa_prefill_i8_tc_window_supported(16u, 2u, 256u, {})) return;
    constexpr uint32_t heads = 16, dim = 256, batch = 512, budget = 2048, base = 2047, pitch = 640;
    constexpr size_t elems = batch * heads * dim;
    std::string err;
    extensa::VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
    Rng rng(0x17175e21ull);
    KV kv{};
    kv.idx_fp8 = true;
    std::vector<uint8_t*> pages;
    std::vector<int8_t> k(3 * KV::kPageTokens * 2 * dim), v(k.size());
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255) - 127);
        v[i] = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255) - 127);
    }
    for (uint32_t p = 0; p < 3; ++p) {
        std::vector<uint8_t> page(kv.layer_stride());
        constexpr size_t plane = KV::kPageTokens * 2 * dim;
        std::memcpy(page.data() + KV::kKDataOff, k.data() + p * plane, plane);
        std::memcpy(page.data() + KV::kVDataOff, v.data() + p * plane, plane);
        for (size_t j = 0; j < plane / 64; ++j) {
            const uint16_t scale = f32_to_f16_host(1.0f / 128);
            std::memcpy(page.data() + KV::kKScaleOff + 2 * j, &scale, 2);
            std::memcpy(page.data() + KV::kVScaleOff + 2 * j, &scale, 2);
        }
        pages.push_back(upload_prefill(arena, page));
    }
    kv.pages = upload_prefill(arena, pages);
    std::vector<float> q(elems), gates(2 * elems), scores(batch * pitch);
    for (auto& x : q) x = (static_cast<int>(rng.next_u32() % 33) - 16) / 16.0f;
    for (size_t i = 0; i < elems; i += dim) q[i] = 1.0f;
    for (auto& x : gates) x = rng.uniform(-2.0f, 2.0f);
    for (uint32_t r = 0; r < batch; ++r)
        for (uint32_t b = 0; b < pitch; ++b) scores[r * pitch + b] = float((b * 373 + r * 71) % 1024);
    auto* dq = upload_prefill(arena, q);
    auto* dg = upload_prefill(arena, gates);
    auto* ds = upload_prefill(arena, scores);
    auto* cells = static_cast<int32_t*>(arena.alloc(batch * budget * sizeof(int32_t)));
    auto* blocks = static_cast<int32_t*>(arena.alloc(batch * (budget / 4) * sizeof(int32_t)));
    auto* out = static_cast<float*>(arena.alloc(elems * sizeof(float)));
    std::vector<float> ref(elems), got(elems);
    for (uint32_t n : {17u, batch}) {
        const size_t bytes = n * heads * dim * sizeof(float);
        for (bool compact : {false, true}) {
            auto* selection = compact ? blocks : cells;
            EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(ds, pitch, selection, base, n, budget,
                                                           compact, stream, err, nullptr), err.c_str());
            auto launch = compact ? K::qsa_internal::qsa_prefill_i8_tc_compact_window : K::qsa_prefill_i8_tc_window;
            EXTENSA_ASSERT(cudaMemsetAsync(out, 0xff, bytes, stream) == cudaSuccess);
            EXTENSA_ASSERT_MSG(launch(dq, nullptr, nullptr, nullptr, nullptr, dg, out, base, n, heads, 2u, dim,
                                      stream, err, selection, budget, kv), err.c_str());
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(compact ? got.data() : ref.data(), out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            if (compact) EXTENSA_ASSERT(std::memcmp(ref.data(), got.data(), bytes) == 0);
        }
    }
    // Independent FP64 oracle across the mixed dense/sparse CTA and all tail lengths.
    for (uint32_t r : {0u, 1u, 2u, 3u, 16u, batch - 1u}) {
        const uint32_t len = base + r + 1u;
        std::vector<uint32_t> ids(len / 4);
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
        std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
            return scores[r * pitch + a] > scores[r * pitch + b];
        });
        ids.resize((budget - len % 4) / 4);
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t row = r * heads + h;
            double sum = 0, acc[dim]{};
            auto add = [&](uint32_t t) {
                const size_t off = (t * 2 + h / 8) * dim;
                double dot = 0;
                for (uint32_t d = 0; d < dim; ++d) dot += double(q[row * dim + d]) * k[off + d];
                const double w = std::exp(dot / (128.0 * 16));
                sum += w;
                for (uint32_t d = 0; d < dim; ++d) acc[d] += w * v[off + d];
            };
            for (auto id : ids) for (uint32_t j = 0; j < 4; ++j) add(4 * id + j);
            for (uint32_t t = len - len % 4; t < len; ++t) add(t);
            for (uint32_t d = 0; d < dim; ++d) {
                const double gate = gates[(2 * row + 1) * dim + d];
                const double y = acc[d] / (128 * sum * (1 + std::exp(-gate)));
                EXTENSA_ASSERT(std::abs(y - got[row * dim + d]) < 5e-5);
            }
        }
    }
    std::printf("[PASS] INT8 compact prefill vs cells and FP64\n");
}

template <bool HalfState>
static void test_gdn_scan_tiles(cudaStream_t stream) {
    namespace V4 = K::gdn_v4;
    using State = std::conditional_t<HalfState, uint16_t, float>;
    constexpr uint32_t hv = 32, hk = 16, key = hk * 128, stride = 2 * key + hv * 128;
    constexpr uint32_t batch = 129, chunks = (batch + 63) / 64;
    std::string err;
    extensa::VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    Rng rng(0xf421561ull);
    std::vector<uint16_t> qkv(batch * stride);
    std::vector<State> initial(hv * 128 * 128);
    std::vector<float> alpha(batch * hv), beta(batch * hv), bias(hv), decay(hv);
    for (auto& x : qkv) x = f32_to_f16_host(rng.uniform(-1, 1));
    for (auto& x : initial) {
        const float v = rng.uniform(-0.15f, 0.15f);
        if constexpr (HalfState) x = f32_to_f16_host(v);
        else x = v;
    }
    for (auto& x : alpha) x = rng.uniform(-1, 1);
    for (auto& x : beta) x = rng.uniform(-2, 2);
    for (auto& x : bias) x = rng.uniform(-1, 1);
    for (auto& x : decay) x = rng.uniform(-0.4f, -0.05f);
    auto* dq = upload_prefill(arena, qkv);
    auto* da = upload_prefill(arena, alpha);
    auto* db = upload_prefill(arena, beta);
    auto* dt = upload_prefill(arena, bias);
    auto* dn = upload_prefill(arena, decay);
    auto* state = upload_prefill(arena, initial);
    const auto layout = V4::GdnWyV4ScratchLayout::compute(batch, hk, hv);
    const auto ws = layout.bind(arena.alloc(layout.total_bytes));
    V4::detail::gdn_wy_prep_v4_kernel<true><<<dim3(chunks, hk), 256, 0, stream>>>(
        dq, da, db, dt, dn, ws, 0, batch, chunks, stride, key, hk, hv, 2, 1e-6f);
    EXTENSA_ASSERT(cudaGetLastError() == cudaSuccess);
    const size_t state_bytes = initial.size() * sizeof(State);
    const size_t out_bytes = batch * hv * 128 * sizeof(uint16_t);
    auto* out = arena.alloc(out_bytes);
    std::vector<State> final_state(initial.size()), reference(initial.size());
    std::vector<uint16_t> y(batch * hv * 128), expected(y.size());
    for (bool narrow : {false, true}) {
        EXTENSA_ASSERT(cudaMemcpyAsync(state, initial.data(), state_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemsetAsync(out, narrow ? 0xff : 0, out_bytes, stream) == cudaSuccess);
        if (narrow) {
            V4::detail::gdn_wy_scan_v4_kernel<HalfState, true, true, 16><<<dim3(8, hv), 128, 0, stream>>>(
                dq, ws, state, out, 0, batch, chunks, stride, key, hv, 2, true);
        } else {
            V4::detail::gdn_wy_scan_v4_kernel<HalfState, true, true, 32><<<dim3(4, hv), 256, 0, stream>>>(
                dq, ws, state, out, 0, batch, chunks, stride, key, hv, 2, true);
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(final_state.data(), state, state_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(y.data(), out, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        if (!narrow) {
            expected = y;
            reference = final_state;
        } else {
            EXTENSA_ASSERT(y == expected && final_state == reference && final_state != initial);
        }
    }
    std::printf("[PASS] GDN V4 256 vs 128 CTAs (%s state)\n", HalfState ? "FP16" : "FP32");
}

static void run_w1_qsa_gdn_suite() {
    cudaStream_t stream = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);
    test_w1_qmma_sf(stream);
    test_w1_dense_2tok_and_orescale(stream);
    test_w1_gdn_norm_v2(stream);
    test_w1_gvr_topk_and_52cta_indexer(stream);
    test_i8_compact_prefill(stream);
    test_gdn_scan_tiles<true>(stream);
    test_gdn_scan_tiles<false>(stream);
    (void) cudaStreamDestroy(stream);
    std::printf("ALL W1 QSA/GDN SHATTERHORIZON KERNEL TESTS PASSED!\n");
}

}  // namespace

void test_prefill_qsa_gdn_v4() {
    extensa::DeviceInfo dev{};
    std::string err;
    EXTENSA_ASSERT_MSG(extensa::query_device_info(0, dev, err), err.c_str());
    if (dev.cc_major == 6 && dev.cc_minor == 1) {
        std::printf("[SKIP] prefill_qsa_gdn_v4 (sm_61: qsa_prefill_i4_tc_fp8q_bf16_window asserts !is_sm61_qsa())\n");
        return;
    }
    extensa::tests::run_prefill_qsa_gdn_v4_suite();
    run_w1_qsa_gdn_suite();
}
#endif
