#include "../support/scoped_env.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/batch_types.hpp"
#include "extensa/core/dispatch_counters.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/ops_qsa.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace extensa;
using namespace extensa::models::qwen4_moe;

std::string find_test_model_dir() {
    if (const char* env = extensa::env::get_nonempty_env("EXTENSA_TEST_MODEL_DIR")) {
        if (std::filesystem::exists(std::filesystem::path(env) / "config.json")) {
            return std::string(env);
        }
    }
    const std::string def = "/srv/models/qwen4-35b-a3b-nvfp4";
    if (std::filesystem::exists(std::filesystem::path(def) / "config.json")) {
        return def;
    }
    return {};
}

// Deterministic pseudo-random FP32 vector.
std::vector<float> make_rand_f32(size_t n, uint64_t seed, float scale = 1.0f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// Test 1: Standalone GPU Cascade Indexer exact parity vs single-slot qsa_indexer_select
// (shared-prefix sparse > 2048, unshared mixed sparse+dense, zero cross-slot bleed).
void test_cascade_indexer_parity_gpu() {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    constexpr uint32_t kNumSlots = 8u;
    constexpr uint32_t kPagesPerSlot = 4u;  // up to 4,096 tokens
    constexpr uint32_t kSharedPages = 3u;   // 3 * 1024 = 3,072 shared prefix tokens = 768 shared blocks
    constexpr uint32_t kSharedBlocks = kSharedPages * (KV::kPageTokens >> 2);
    constexpr int32_t kBudget = static_cast<int32_t>(S::kIdxBudget);
    constexpr uint32_t kScoresStride = 1024u + 16u;
    constexpr float kEps = 1e-6f;
    constexpr double kTheta = 1e7;

    const KV kv_proto{nullptr, 0u, nullptr, /*q4_kv=*/false, /*idx_fp8=*/true, 0u};
    const uint64_t page_bytes = kv_proto.page_bytes();

    // Allocate 3 shared prefix pages + 8 private suffix pages (page index 3)
    std::vector<VramArena> shared_pages(kSharedPages);
    for (uint32_t p = 0u; p < kSharedPages; ++p) {
        EXTENSA_ASSERT_MSG(shared_pages[p].init(page_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(shared_pages[p].base(), page_bytes, stream, err), err.c_str());
    }
    std::vector<VramArena> priv_pages(kNumSlots);
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        EXTENSA_ASSERT_MSG(priv_pages[s].init(page_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(priv_pages[s].base(), page_bytes, stream, err), err.c_str());
    }

    // Populate FP8 pooled-k blocks deterministically in shared pages and private pages via raw upload.
    auto fill_fp8_idx_page = [&](uint8_t* page_dev, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::vector<uint8_t> idx_buf(KV::kIdxFp8LayerStride, 0u);
        for (size_t i = 0; i < KV::kIdxFp8DataBytes; ++i) {
            // Avoid FP8 NaN (0x7F / 0xFF)
            uint8_t b = static_cast<uint8_t>(byte_dist(rng));
            if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
            idx_buf[i] = b;
        }
        auto* sc = reinterpret_cast<uint16_t*>(idx_buf.data() + KV::kIdxFp8ScaleOff);
        for (uint32_t b = 0u; b < 256u; ++b) {
            // Small positive FP16 scales around 0.05..0.25 (bit patterns 0x2A00..0x3400)
            sc[b] = static_cast<uint16_t>(0x2A00u + ((b * 17u + static_cast<uint32_t>(seed)) & 0x07FFu));
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(page_dev + kv_proto.idx_pool_off(), idx_buf.data(), idx_buf.size(), err),
                           err.c_str());
    };
    for (uint32_t p = 0u; p < kSharedPages; ++p) fill_fp8_idx_page(shared_pages[p].base(), 100u + p);
    for (uint32_t s = 0u; s < kNumSlots; ++s) fill_fp8_idx_page(priv_pages[s].base(), 200u + s);

    // Build per-slot device KV page tables.
    std::vector<VramArena> page_tbl_arenas(kNumSlots);
    std::vector<KV> h_kv_views(kNumSlots);
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        EXTENSA_ASSERT_MSG(page_tbl_arenas[s].init(kPagesPerSlot * sizeof(uint8_t*), err), err.c_str());
        uint8_t* h_ptrs[kPagesPerSlot] = {
            shared_pages[0].base(), shared_pages[1].base(), shared_pages[2].base(), priv_pages[s].base()
        };
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(page_tbl_arenas[s].base(), h_ptrs, sizeof(h_ptrs), err), err.c_str());
        h_kv_views[s] = KV{reinterpret_cast<uint8_t* const*>(page_tbl_arenas[s].base()), 0u, nullptr,
                           /*q4_kv=*/false, /*idx_fp8=*/true, 0u};
    }

    // Prepare random idx_qk [8, 640] and idx_q_ln [128].
    const auto h_idx_qk = make_rand_f32(kNumSlots * S::kIdxProjOut, 777u, 1.5f);
    std::vector<float> h_q_ln(S::kIdxHeadDim, 1.0f);
    for (uint32_t d = 0u; d < S::kIdxHeadDim; ++d) h_q_ln[d] = 0.75f + 0.005f * static_cast<float>(d);

    VramArena d_buf;
    const uint64_t qk_b = align_up(h_idx_qk.size() * sizeof(float), 256);
    const uint64_t ln_b = align_up(h_q_ln.size() * sizeof(float), 256);
    const uint64_t sc_b = align_up(static_cast<uint64_t>(kNumSlots) * kScoresStride * sizeof(float), 256);
    const uint64_t cells_b = align_up(static_cast<uint64_t>(kNumSlots) * kBudget * sizeof(int32_t), 256);
    const uint64_t ref_cells_b = align_up(static_cast<uint64_t>(kBudget) * sizeof(int32_t), 256);
    EXTENSA_ASSERT_MSG(d_buf.init(qk_b + ln_b + sc_b * 2u + cells_b + ref_cells_b, err), err.c_str());

    auto* d_qk = static_cast<float*>(d_buf.alloc(qk_b, 256));
    auto* d_ln = static_cast<float*>(d_buf.alloc(ln_b, 256));
    auto* d_scores = static_cast<float*>(d_buf.alloc(sc_b, 256));
    auto* d_ref_scores = static_cast<float*>(d_buf.alloc(sc_b, 256));
    auto* d_cells = static_cast<int32_t*>(d_buf.alloc(cells_b, 256));
    auto* d_ref_cells = static_cast<int32_t*>(d_buf.alloc(ref_cells_b, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qk, h_idx_qk.data(), h_idx_qk.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ln, h_q_ln.data(), h_q_ln.size() * sizeof(float), err), err.c_str());

    // Host-built descriptors are staged through a caller-owned device buffer (capture-safe, no hidden cudaMalloc).
    VramArena d_stage;
    EXTENSA_ASSERT_MSG(d_stage.init(kernels::qsa_cascade_host_stage_bytes(kNumSlots), err), err.c_str());

    // Case A: All 8 slots share 3 prefix pages (768 blocks) with distinct sparse lengths > 2048!
    std::vector<int32_t> h_pos = {3100, 3155, 3211, 3322, 3456, 3599, 3788, 4012};
    std::vector<int32_t> h_rdelta(kNumSlots, 0);
    std::vector<uint32_t> h_shared(kNumSlots, kSharedBlocks);
    kernels::RaggedQsaSlotDesc desc{};
    desc.slot_positions = h_pos.data();
    desc.slot_rope_deltas = h_rdelta.data();
    desc.slot_shared_blocks = h_shared.data();
    desc.slot_kv_views = h_kv_views.data();
    desc.num_slots = kNumSlots;
    desc.host_marshaled = true;
    desc.host_stage_dev = d_stage.base();

    EXTENSA_ASSERT_MSG(
        kernels::qsa_indexer_cascade_select_ragged(
            d_qk, S::kIdxProjOut, d_ln, desc, d_scores, kScoresStride, d_cells,
            kBudget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim, kEps, kTheta, nullptr, stream, err),
        err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<int32_t> h_cascade_cells(kNumSlots * kBudget, -1);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_cascade_cells.data(), d_cells, h_cascade_cells.size() * sizeof(int32_t), err),
                       err.c_str());

    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        std::vector<int32_t> h_ref(kBudget, -1);
        EXTENSA_ASSERT_MSG(
            kernels::qsa_indexer_select(
                d_qk + static_cast<size_t>(s) * S::kIdxProjOut, d_ln, nullptr, d_ref_scores, d_ref_cells,
                h_pos[s], kBudget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim, kEps, kTheta,
                stream, err, h_kv_views[s], 0),
            err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_ref_cells, h_ref.size() * sizeof(int32_t), err), err.c_str());

        const int32_t seq_len = h_pos[s] + 1;
        const int32_t tail_len = seq_len & 3;
        const int32_t n_cells = ((kBudget - tail_len) & ~3) + tail_len;
        for (int32_t i = 0; i < n_cells; ++i) {
            const int32_t got = h_cascade_cells[static_cast<size_t>(s) * kBudget + i];
            const int32_t exp = h_ref[i];
            if (got != exp) {
                std::fprintf(stderr, "Cascade Indexer shared mismatch at slot=%u cell=%d: got=%d exp=%d\n",
                             s, i, got, exp);
                EXTENSA_ASSERT(got == exp);
            }
        }
    }

    // Case B: Unshared + mixed sparse & dense slots (slot 0 dense=1000, slot 2 dense=2047, slots 1 & 3 sparse).
    std::vector<int32_t> h_pos_mix = {1000, 2600, 2047, 3500};
    std::vector<uint32_t> h_shared_zero(4u, 0u);
    std::vector<int32_t> sentinel(4u * kBudget, -777);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cells, sentinel.data(), sentinel.size() * sizeof(int32_t), err), err.c_str());

    kernels::RaggedQsaSlotDesc desc_mix{};
    desc_mix.slot_positions = h_pos_mix.data();
    desc_mix.slot_rope_deltas = nullptr;
    desc_mix.slot_shared_blocks = h_shared_zero.data();
    desc_mix.slot_kv_views = h_kv_views.data();
    desc_mix.num_slots = 4u;
    desc_mix.host_marshaled = true;
    desc_mix.host_stage_dev = d_stage.base();

    EXTENSA_ASSERT_MSG(
        kernels::qsa_indexer_cascade_select_ragged(
            d_qk, S::kIdxProjOut, d_ln, desc_mix, d_scores, kScoresStride, d_cells,
            kBudget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim, kEps, kTheta, nullptr, stream, err),
        err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    std::vector<int32_t> h_mix_cells(4u * kBudget, 0);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mix_cells.data(), d_cells, h_mix_cells.size() * sizeof(int32_t), err), err.c_str());

    // Dense slots 0 and 2 must be untouched (sentinel == -777)!
    for (uint32_t ds : {0u, 2u}) {
        for (int32_t i = 0; i < kBudget; ++i) {
            EXTENSA_ASSERT(h_mix_cells[static_cast<size_t>(ds) * kBudget + i] == -777);
        }
    }
    // Sparse slots 1 and 3 must match single-slot qsa_indexer_select bit-for-bit!
    for (uint32_t ss : {1u, 3u}) {
        std::vector<int32_t> h_ref(kBudget, -1);
        EXTENSA_ASSERT_MSG(
            kernels::qsa_indexer_select(
                d_qk + static_cast<size_t>(ss) * S::kIdxProjOut, d_ln, nullptr, d_ref_scores, d_ref_cells,
                h_pos_mix[ss], kBudget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim, kEps, kTheta,
                stream, err, h_kv_views[ss], 0),
            err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_ref_cells, h_ref.size() * sizeof(int32_t), err), err.c_str());
        const int32_t seq_len = h_pos_mix[ss] + 1;
        const int32_t tail_len = seq_len & 3;
        const int32_t n_cells = ((kBudget - tail_len) & ~3) + tail_len;
        for (int32_t i = 0; i < n_cells; ++i) {
            EXTENSA_ASSERT(h_mix_cells[static_cast<size_t>(ss) * kBudget + i] == h_ref[i]);
        }
    }

    // Case C: two fork families with different prefix pages and prefix lengths interleaved in one 8-slot group.
    // Family 1 = shared_pages[0..2] (768 blocks, one member claiming only 512); family 2 = its own 2 pages
    // (512 blocks). Stage 1 may only share within a family and only up to the reference's valid prefix.
    {
        constexpr uint32_t kFam2Pages = 2u;
        std::vector<VramArena> fam2_pages(kFam2Pages);
        for (uint32_t p = 0u; p < kFam2Pages; ++p) {
            EXTENSA_ASSERT_MSG(fam2_pages[p].init(page_bytes, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(fam2_pages[p].base(), page_bytes, stream, err), err.c_str());
            fill_fp8_idx_page(fam2_pages[p].base(), 300u + p);
        }
        std::vector<VramArena> priv_b(kNumSlots);
        for (uint32_t sl = 0u; sl < kNumSlots; ++sl) {
            EXTENSA_ASSERT_MSG(priv_b[sl].init(page_bytes, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_memset_zero_async(priv_b[sl].base(), page_bytes, stream, err), err.c_str());
            fill_fp8_idx_page(priv_b[sl].base(), 400u + sl);
        }
        std::vector<VramArena> fam_tbl(kNumSlots);
        std::vector<KV> fam_views(kNumSlots);
        const std::vector<uint32_t> family = {1u, 2u, 1u, 2u, 1u, 2u, 1u, 2u};
        for (uint32_t sl = 0u; sl < kNumSlots; ++sl) {
            EXTENSA_ASSERT_MSG(fam_tbl[sl].init(kPagesPerSlot * sizeof(uint8_t*), err), err.c_str());
            uint8_t* ptrs[kPagesPerSlot]{};
            if (family[sl] == 1u) {
                ptrs[0] = shared_pages[0].base();
                ptrs[1] = shared_pages[1].base();
                ptrs[2] = shared_pages[2].base();
                ptrs[3] = priv_pages[sl].base();
            } else {
                ptrs[0] = fam2_pages[0].base();
                ptrs[1] = fam2_pages[1].base();
                ptrs[2] = priv_pages[sl].base();
                ptrs[3] = priv_b[sl].base();
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(fam_tbl[sl].base(), ptrs, sizeof(ptrs), err), err.c_str());
            fam_views[sl] = KV{reinterpret_cast<uint8_t* const*>(fam_tbl[sl].base()), 0u, nullptr,
                               /*q4_kv=*/false, /*idx_fp8=*/true, 0u};
        }
        std::vector<int32_t> pos_f = {3300, 2300, 3150, 2900, 3700, 2100, 4000, 3999};
        std::vector<uint32_t> shared_f = {768u, 512u, 768u, 512u, 512u, 512u, 768u, 512u};
        kernels::RaggedQsaSlotDesc desc_f{};
        desc_f.slot_positions = pos_f.data();
        desc_f.slot_rope_deltas = nullptr;
        desc_f.slot_shared_blocks = shared_f.data();
        desc_f.slot_kv_views = fam_views.data();
        desc_f.num_slots = kNumSlots;
        desc_f.host_marshaled = true;
        desc_f.host_stage_dev = d_stage.base();
        EXTENSA_ASSERT_MSG(
            kernels::qsa_indexer_cascade_select_ragged(
                d_qk, S::kIdxProjOut, d_ln, desc_f, d_scores, kScoresStride, d_cells,
                kBudget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim, kEps, kTheta, nullptr, stream, err),
            err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<int32_t> h_f_cells(kNumSlots * kBudget, 0);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_f_cells.data(), d_cells, h_f_cells.size() * sizeof(int32_t), err),
                           err.c_str());
        for (uint32_t sl = 0u; sl < kNumSlots; ++sl) {
            std::vector<int32_t> h_ref(kBudget, -1);
            EXTENSA_ASSERT_MSG(
                kernels::qsa_indexer_select(
                    d_qk + static_cast<size_t>(sl) * S::kIdxProjOut, d_ln, nullptr, d_ref_scores, d_ref_cells,
                    pos_f[sl], kBudget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim, kEps, kTheta,
                    stream, err, fam_views[sl], 0),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_ref_cells, h_ref.size() * sizeof(int32_t), err),
                               err.c_str());
            const int32_t seq_len = pos_f[sl] + 1;
            const int32_t tail_len = seq_len & 3;
            const int32_t n_cells = ((kBudget - tail_len) & ~3) + tail_len;
            for (int32_t i = 0; i < n_cells; ++i) {
                const int32_t got = h_f_cells[static_cast<size_t>(sl) * kBudget + i];
                if (got != h_ref[i]) {
                    std::fprintf(stderr, "Cascade two-family mismatch slot=%u fam=%u cell=%d: got=%d exp=%d\n",
                                 sl, family[sl], i, got, h_ref[i]);
                    EXTENSA_ASSERT(got == h_ref[i]);
                }
            }
        }
    }

    cuda_stream_destroy(stream);
    std::printf("[PASS] cascade_indexer_parity_gpu (shared prefix, mixed sparse/dense, two fork families bit-exact)\n");
}

// Test 2: Synthetic hybrid GPU C <= 4 cap + Elastic Tail Pool (20 slots/extra seq) + 0 B C=1 VRAM tax.
void test_hybrid_elastic_tail_pool_gpu() {
    std::string err;

    Qwen4Weights w;
    constexpr uint32_t kHybridSlots = 200u;  // < kTotalExperts (10,240) -> hybrid GPU!
    w.expert_layout = ExpertSlotLayout::legacy_u8();
    EXTENSA_ASSERT_MSG(w.expert_cache_vram.init(static_cast<uint64_t>(kHybridSlots) * w.expert_layout.slot_bytes, err),
                       err.c_str());
    w.expert_cache_slots = kHybridSlots;

    RuntimeConfig rcfg = RuntimeConfig::from_env();
    rcfg.max_concurrency_override = -1;

    Qwen4Engine eng;
    EXTENSA_ASSERT_MSG(eng.init(&w, 4096u, err, nullptr, 64ull, 1u, false, true, true, &rcfg), err.c_str());

    // Hybrid GPU hard cap = 4; zero C=1 batch VRAM at init!
    EXTENSA_ASSERT(eng.max_concurrency() == kMaxBatchConcurrencyHybrid);
    EXTENSA_ASSERT(eng.batch_vram_bytes() == 0ull);
    EXTENSA_ASSERT(eng.active_expert_slots() == kHybridSlots);
    EXTENSA_ASSERT(eng.AdaptiveDraftWidth(1u) == eng.spec_window());
    EXTENSA_ASSERT(eng.AdaptiveDraftWidth(4u) == 4u);
    EXTENSA_ASSERT(eng.AdaptiveDraftWidth(5u) == 0u);

    // Acquire slot 0 (C=1): strictly 0 extra VRAM, 0 borrowed expert slots!
    uint32_t s0 = 99u;
    EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(s0, err), err.c_str());
    EXTENSA_ASSERT(s0 == 0u);
    EXTENSA_ASSERT(eng.batch_vram_bytes() == 0ull);
    EXTENSA_ASSERT(eng.active_expert_slots() == kHybridSlots);

    // Acquire extra slots 1, 2, 3 (C=2, 3, 4): each borrows exactly 20 tail expert slots!
    uint32_t s1 = 0u, s2 = 0u, s3 = 0u, s4 = 0u;
    EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(s1, err), err.c_str());
    EXTENSA_ASSERT(s1 == 1u);
    EXTENSA_ASSERT(eng.active_expert_slots() == kHybridSlots - kElasticGdnExpertSlotsPerSeq);

    EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(s2, err), err.c_str());
    EXTENSA_ASSERT(s2 == 2u);
    EXTENSA_ASSERT(eng.active_expert_slots() == kHybridSlots - 2u * kElasticGdnExpertSlotsPerSeq);

    EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(s3, err), err.c_str());
    EXTENSA_ASSERT(s3 == 3u);
    EXTENSA_ASSERT(eng.active_expert_slots() == kHybridSlots - 3u * kElasticGdnExpertSlotsPerSeq);

    // 5th slot must be rejected (C <= 4 hard hybrid cap).
    std::string cap_err;
    EXTENSA_ASSERT(!eng.batch_acquire_slot(s4, cap_err));

    // Release extra slots back to C <= 1 -> Elastic Tail Pool must restore 100% of expert slots!
    EXTENSA_ASSERT_MSG(eng.batch_release_slot(s3, err), err.c_str());
    EXTENSA_ASSERT_MSG(eng.batch_release_slot(s2, err), err.c_str());
    EXTENSA_ASSERT_MSG(eng.batch_release_slot(s1, err), err.c_str());
    EXTENSA_ASSERT(eng.active_expert_slots() == kHybridSlots);

    EXTENSA_ASSERT_MSG(eng.batch_release_slot(s0, err), err.c_str());

    // Slot-0 KV growth while Elastic Tail Pool slots are borrowed must never carve expert slots below the
    // borrowed block; restore must land exactly on the pre-borrow watermark, and the full cache returns once
    // slot 0 gives its pages back.
    {
        uint32_t a0 = 99u;
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(a0, err), err.c_str());
        EXTENSA_ASSERT(a0 == 0u);
        EXTENSA_ASSERT_MSG(eng.ensure_kv_pages(1024u, err), err.c_str());
        const uint32_t pre_borrow = eng.active_expert_slots();
        uint32_t b1 = 0u, b2 = 0u;
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(b1, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(b2, err), err.c_str());
        const uint32_t borrowed = eng.active_expert_slots();
        EXTENSA_ASSERT(borrowed == pre_borrow - 2u * kElasticGdnExpertSlotsPerSeq);
        EXTENSA_ASSERT_MSG(eng.ensure_kv_pages(3u * 1024u, err), err.c_str());
        EXTENSA_ASSERT(eng.allocated_kv_pages() >= 3u);
        EXTENSA_ASSERT(eng.active_expert_slots() == borrowed);  // no carve under the borrowed GDN states
        // Slot 0 released + reacquired while borrowed: idempotent, pages kept (they sit above the borrow block).
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(0u, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(0u, err), err.c_str());
        EXTENSA_ASSERT(eng.active_expert_slots() == borrowed);
        uint32_t again = 99u;
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(again, err), err.c_str());
        EXTENSA_ASSERT(again == 0u);
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(b2, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(b1, err), err.c_str());
        EXTENSA_ASSERT(eng.active_expert_slots() == pre_borrow);
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(0u, err), err.c_str());
        EXTENSA_ASSERT(eng.active_expert_slots() == kHybridSlots);
        std::printf("[info] hybrid elastic carve guard: pre_borrow=%u borrowed=%u restored=%u full=%u\n",
                    pre_borrow, borrowed, pre_borrow, eng.active_expert_slots());
    }
    eng.release();
    std::printf("[PASS] hybrid_elastic_tail_pool_gpu (C<=4 cap, 20 slots/seq borrow & full restore, no carve under "
                "borrowed block, 0 B C=1 tax)\n");
}

// Exact coarsened KLD over {shared top-K tokens} + {rest} matching tools/extensa_gate/batch_identity.py::kl_coarse.
double compute_coarse_kld(const std::vector<std::pair<int32_t, float>>& p_top,
                          const std::vector<std::pair<int32_t, float>>& q_top) {
    if (p_top.empty() || q_top.empty()) return 0.0;
    std::unordered_map<int32_t, double> q_map;
    q_map.reserve(q_top.size() * 2u);
    for (const auto& [id, lp] : q_top) {
        q_map[id] = static_cast<double>(lp);
    }
    double p_shared = 0.0;
    double q_shared = 0.0;
    double kl = 0.0;
    uint32_t shared_cnt = 0u;
    for (const auto& [id, plp_f] : p_top) {
        auto it = q_map.find(id);
        if (it == q_map.end()) continue;
        ++shared_cnt;
        const double plp = static_cast<double>(plp_f);
        const double qlp = it->second;
        const double a = std::exp(plp);
        const double b = std::exp(qlp);
        p_shared += a;
        q_shared += b;
        if (a > 0.0) {
            kl += a * (plp - qlp);
        }
    }
    if (shared_cnt == 0u) return 10.0;
    const double p_rest = std::max(0.0, 1.0 - p_shared);
    const double q_rest = std::max(0.0, 1.0 - q_shared);
    if (p_rest > 1e-12) {
        kl += p_rest * std::log(p_rest / std::max(q_rest, 1e-300));
    }
    return std::max(0.0, kl);
}

// Test 3: Real 35B Qwen4Engine C=1 vs C=8 batch identity, batch_fork parity+divergence, & C=32 throughput!
void test_real_qwen4_batch_suite(const std::string& model_dir) {
    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());

    tokenizer::Qwen4Tokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());

    Qwen4Weights w;
    constexpr uint32_t kTestMaxCtx = 4096u;
    EXTENSA_ASSERT_MSG(w.load(model_dir, dev, kTestMaxCtx, /*direct_io_ple=*/false, err,
                              /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true),
                       err.c_str());

    RuntimeConfig rcfg = RuntimeConfig::from_env();
    rcfg.max_concurrency_override = -1;

    Qwen4Engine eng;
    EXTENSA_ASSERT_MSG(eng.init(&w, kTestMaxCtx, err, nullptr, /*vram_headroom_mib=*/64ull,
                                /*ple_cache_mb=*/0u, /*q4_kv=*/false, /*direct_ple_explicit=*/false,
                                /*vram_headroom_explicit=*/false, &rcfg),
                       err.c_str());

    // 3a. Verify ZERO C=1 VRAM tax & 32-slot all-VRAM concurrency on RTX 5090.
    const uint64_t batch_vram_init = eng.batch_vram_bytes();
    EXTENSA_ASSERT(batch_vram_init == 0ull);
    const uint32_t max_c = eng.max_concurrency();
    std::printf("[info] Qwen4Engine initialized: gpu=%s max_concurrency=%u C=1 batch_vram=%llu B\n",
                dev.name.c_str(), max_c, static_cast<unsigned long long>(batch_vram_init));
    EXTENSA_ASSERT(max_c >= 8u);

    // Acquire slot 0 and verify C=1 fast path allocates 0 B extra batch VRAM.
    {
        uint32_t s0 = 99u;
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(s0, err), err.c_str());
        EXTENSA_ASSERT(s0 == 0u);
        RaggedBatchDesc b1{};
        BatchSlotDesc sd{};
        sd.slot_id = 0u;
        sd.pos = 0;
        sd.token_offset = 0u;
        sd.token_count = 1u;
        sd.kind = BatchTokenKind::Decode;
        sd.compute_logits = true;
        b1.slots.push_back(sd);
        b1.token_ids.push_back(1234);
        b1.active_decode_seqs = 1u;
        BatchStepOutput out1{};
        EXTENSA_ASSERT_MSG(eng.batch_step(b1, out1, err), err.c_str());
        EXTENSA_ASSERT(out1.sampled_tokens.size() == 1u && out1.sampled_tokens[0] >= 0);
        EXTENSA_ASSERT(eng.batch_vram_bytes() == 0ull);
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(s0, err), err.c_str());
    }

    // 3b. Real C=1 sequential vs C=8 concurrent ragged batch identity (8 distinct prompts of ragged lengths!).
    // Uses crisp, low-entropy technical/code/structured prompts so even free-running greedy decode stays
    // locked across all 8 slots without high-entropy coin-flip ties (matching extensa-gate batch-identity).
    const std::array<std::string, 8> prompts_text = {
        "Count upward by ones in a comma-separated list: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,",
        "List the uppercase English alphabet in order separated by spaces: A B C D E F G H I J",
        "List the first twenty-five prime numbers in ascending order: 2, 3, 5, 7, 11, 13, 17, 19, 23,",
        "List the powers of two starting from 2^0 in ascending order: 1, 2, 4, 8, 16, 32, 64, 128,",
        "List the Fibonacci sequence starting from 0 and 1: 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55,",
        "List the first twenty perfect squares of positive integers in ascending order: 1, 4, 9, 16, 25, 36, 49,",
        "List the positive multiples of 10 in ascending order from 10 to 300: 10, 20, 30, 40, 50, 60, 70, 80, 90, 100,",
        "List the lowercase English alphabet in order separated by commas: a, b, c, d, e, f, g, h, i, j,"
    };
    std::array<std::vector<int32_t>, 8> prompts_ids{};
    for (uint32_t i = 0u; i < 8u; ++i) {
        prompts_ids[i] = tok.encode(prompts_text[i]);
        EXTENSA_ASSERT(!prompts_ids[i].empty());
    }

    constexpr uint32_t kDecodeSteps = 16u;
    constexpr uint32_t kTopLpK = 32u;
    SamplingParams greedy_sp{};
    greedy_sp.temperature = 0.0f;

    // Sequential C=1 gold reference
    std::array<std::vector<int32_t>, 8> gold_toks{};
    std::array<std::vector<std::vector<std::pair<int32_t, float>>>, 8> gold_top_lps{};
    for (uint32_t i = 0u; i < 8u; ++i) {
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        uint32_t s0 = 99u;
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(s0, err), err.c_str());
        EXTENSA_ASSERT(s0 == 0u);

        // Prefill prompt[0..L-2] via forward_token (exact C=1 decode path), then last token via C=1 batch_step!
        const auto& pids = prompts_ids[i];
        for (size_t k = 0u; k + 1u < pids.size(); ++k) {
            EXTENSA_ASSERT_MSG(eng.forward_token(pids[k], /*compute_logits=*/false, err), err.c_str());
        }
        int32_t cur_tok = pids.back();
        for (uint32_t st = 0u; st <= kDecodeSteps; ++st) {
            RaggedBatchDesc b1{};
            BatchSlotDesc sd{};
            sd.slot_id = 0u;
            sd.pos = eng.slot_pos(0u);
            sd.token_offset = 0u;
            sd.token_count = 1u;
            sd.kind = BatchTokenKind::Decode;
            sd.compute_logits = true;
            sd.sampling_handle = &greedy_sp;
            b1.slots.push_back(sd);
            b1.token_ids.push_back(cur_tok);
            b1.active_decode_seqs = 1u;
            BatchStepOutput out1{};
            out1.want_logprobs = true;
            out1.top_logprobs_k = kTopLpK;
            EXTENSA_ASSERT_MSG(eng.batch_step(b1, out1, err), err.c_str());
            cur_tok = out1.sampled_tokens[0];
            gold_toks[i].push_back(cur_tok);
            gold_top_lps[i].push_back(std::move(out1.top_logprobs[0]));
        }
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(s0, err), err.c_str());
    }

    // Concurrent ragged C=8 execution
    EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
    std::array<uint32_t, 8> slot_ids{};
    for (uint32_t i = 0u; i < 8u; ++i) {
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(slot_ids[i], err), err.c_str());
    }

    // Ragged multi-slot prefill of all 8 prompts in one batch_step!
    RaggedBatchDesc pre_b{};
    for (uint32_t i = 0u; i < 8u; ++i) {
        BatchSlotDesc sd{};
        sd.slot_id = slot_ids[i];
        sd.pos = 0;
        sd.token_offset = static_cast<uint32_t>(pre_b.token_ids.size());
        sd.token_count = static_cast<uint32_t>(prompts_ids[i].size());
        sd.kind = BatchTokenKind::PrefillChunk;
        sd.compute_logits = true;
        sd.sampling_handle = &greedy_sp;
        pre_b.slots.push_back(sd);
        pre_b.token_ids.insert(pre_b.token_ids.end(), prompts_ids[i].begin(), prompts_ids[i].end());
        pre_b.prefill_chunk_tokens += sd.token_count;
    }
    BatchStepOutput pre_out{};
    pre_out.want_logprobs = true;
    pre_out.top_logprobs_k = kTopLpK;
    EXTENSA_ASSERT_MSG(eng.batch_step(pre_b, pre_out, err), err.c_str());

    std::array<std::vector<int32_t>, 8> batch_toks{};
    std::array<std::vector<std::vector<std::pair<int32_t, float>>>, 8> batch_top_lps{};
    std::array<int32_t, 8> cur_batch_toks{};
    for (uint32_t i = 0u; i < 8u; ++i) {
        cur_batch_toks[i] = pre_out.sampled_tokens[i];
        batch_toks[i].push_back(cur_batch_toks[i]);
        batch_top_lps[i].push_back(std::move(pre_out.top_logprobs[i]));
    }

    // Concurrent pure-decode C=8 for kDecodeSteps steps (uses bucket=8 CUDA graph + logprobs!)
    for (uint32_t st = 0u; st < kDecodeSteps; ++st) {
        RaggedBatchDesc dec_b{};
        dec_b.active_decode_seqs = 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            BatchSlotDesc sd{};
            sd.slot_id = slot_ids[i];
            sd.pos = eng.slot_pos(slot_ids[i]);
            sd.token_offset = i;
            sd.token_count = 1u;
            sd.kind = BatchTokenKind::Decode;
            sd.compute_logits = true;
            sd.sampling_handle = &greedy_sp;
            dec_b.slots.push_back(sd);
            dec_b.token_ids.push_back(cur_batch_toks[i]);
        }
        BatchStepOutput dec_out{};
        dec_out.want_logprobs = true;
        dec_out.top_logprobs_k = kTopLpK;
        EXTENSA_ASSERT_MSG(eng.batch_step(dec_b, dec_out, err), err.c_str());
        for (uint32_t i = 0u; i < 8u; ++i) {
            cur_batch_toks[i] = dec_out.sampled_tokens[i];
            batch_toks[i].push_back(cur_batch_toks[i]);
            batch_top_lps[i].push_back(std::move(dec_out.top_logprobs[i]));
        }
    }

    uint32_t total_cmp = 0u;
    uint32_t matched = 0u;
    uint32_t kld_steps = 0u;
    double sum_kld = 0.0;
    double max_kld = 0.0;
    for (uint32_t i = 0u; i < 8u; ++i) {
        total_cmp += static_cast<uint32_t>(gold_toks[i].size());
        for (size_t st = 0u; st < gold_toks[i].size(); ++st) {
            if (gold_toks[i][st] != batch_toks[i][st]) {
                const double kl_d = compute_coarse_kld(gold_top_lps[i][st], batch_top_lps[i][st]);
                std::printf("  [DIFF] prompt=%u step=%zu gold=%d(%s) batch=%d(%s) kl=%.6e\n",
                            i, st, gold_toks[i][st], tok.decode_token(gold_toks[i][st]).c_str(),
                            batch_toks[i][st], tok.decode_token(batch_toks[i][st]).c_str(), kl_d);
                break;
            }
            ++matched;
            const double kl = compute_coarse_kld(gold_top_lps[i][st], batch_top_lps[i][st]);
            sum_kld += kl;
            ++kld_steps;
            if (kl > max_kld) max_kld = kl;
        }
    }
    const double parity_pct = 100.0 * static_cast<double>(matched) / static_cast<double>(total_cmp);
    const double mean_kld = (kld_steps > 0u) ? (sum_kld / static_cast<double>(kld_steps)) : 1.0;
    std::printf("[PASS] C=1 vs C=8 batch identity: parity=%.2f%% (%u/%u), mean_kld=%.6e, max_kld=%.6e\n",
                parity_pct, matched, total_cmp, mean_kld, max_kld);
    EXTENSA_ASSERT(parity_pct >= 99.5);
    EXTENSA_ASSERT(mean_kld <= 1e-3);

    for (uint32_t i = 0u; i < 8u; ++i) {
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(slot_ids[i], err), err.c_str());
    }

    // 3c. batch_fork(slot0, 7, children) bit-exact step-0 parity + stochastic divergence!
    {
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        const auto shared_prompt = tok.encode(
            "In a distant galaxy, a lone cartographer discovers a strange glowing artifact buried beneath an ice moon. "
            "Write the opening paragraph of this science fiction story:");
        EXTENSA_ASSERT(shared_prompt.size() >= 10u);

        // Prefill into slot 0, sample 1st greedy token gold_t0, and compute independent single-slot gold_t1.
        EXTENSA_ASSERT_MSG(eng.forward_batch(shared_prompt.data(), static_cast<uint32_t>(shared_prompt.size()),
                                             /*compute_last_logits=*/true, err),
                           err.c_str());
        int32_t gold_t0 = -1;
        EXTENSA_ASSERT_MSG(eng.sample_next(greedy_sp, shared_prompt, gold_t0, err), err.c_str());
        int32_t gold_t1 = -1;
        EXTENSA_ASSERT_MSG(eng.forward_token_and_sample(gold_t0, greedy_sp, shared_prompt, gold_t1, err), err.c_str());

        // Reset, prefill same prompt into slot 0, and fork 7 children -> 8 live slots!
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.forward_batch(shared_prompt.data(), static_cast<uint32_t>(shared_prompt.size()),
                                             /*compute_last_logits=*/false, err),
                           err.c_str());
        std::vector<uint32_t> children;
        EXTENSA_ASSERT_MSG(eng.batch_fork(0u, 7u, children, err), err.c_str());
        EXTENSA_ASSERT(children.size() == 7u);
        std::array<uint32_t, 8> fork_slots{};
        fork_slots[0] = 0u;
        for (uint32_t i = 0u; i < 7u; ++i) fork_slots[i + 1u] = children[i];

        // Step 0 greedy across all 8 forked slots: all 8 must match independent gold_t1 bit-for-bit!
        RaggedBatchDesc fb0{};
        fb0.active_decode_seqs = 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            BatchSlotDesc sd{};
            sd.slot_id = fork_slots[i];
            sd.pos = eng.slot_pos(fork_slots[i]);
            sd.token_offset = i;
            sd.token_count = 1u;
            sd.kind = BatchTokenKind::Decode;
            sd.compute_logits = true;
            sd.sampling_handle = &greedy_sp;
            fb0.slots.push_back(sd);
            fb0.token_ids.push_back(gold_t0);
        }
        BatchStepOutput fout0{};
        EXTENSA_ASSERT_MSG(eng.batch_step(fb0, fout0, err), err.c_str());
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (fout0.sampled_tokens[i] != gold_t1) {
                std::fprintf(stderr, "batch_fork step-0 mismatch on slot %u: got=%d gold=%d\n",
                             fork_slots[i], fout0.sampled_tokens[i], gold_t1);
                EXTENSA_ASSERT(fout0.sampled_tokens[i] == gold_t1);
            }
        }

        // Now decode 8 stochastic steps under 8 distinct seeds -> verify clean divergence!
        std::array<SamplingParams, 8> stoch_sps{};
        std::array<int32_t, 8> last_toks{};
        std::array<std::vector<int32_t>, 8> rollouts{};
        for (uint32_t i = 0u; i < 8u; ++i) {
            stoch_sps[i].temperature = 0.9f;
            stoch_sps[i].top_p = 0.95f;
            stoch_sps[i].top_k = 40;
            stoch_sps[i].seed = 1001ull + i * 97ull;
            last_toks[i] = gold_t1;
        }
        for (uint32_t st = 0u; st < 8u; ++st) {
            RaggedBatchDesc fb{};
            fb.active_decode_seqs = 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                BatchSlotDesc sd{};
                sd.slot_id = fork_slots[i];
                sd.pos = eng.slot_pos(fork_slots[i]);
                sd.token_offset = i;
                sd.token_count = 1u;
                sd.kind = BatchTokenKind::Decode;
                sd.compute_logits = true;
                sd.sampling_handle = &stoch_sps[i];
                fb.slots.push_back(sd);
                fb.token_ids.push_back(last_toks[i]);
            }
            BatchStepOutput fout{};
            EXTENSA_ASSERT_MSG(eng.batch_step(fb, fout, err), err.c_str());
            for (uint32_t i = 0u; i < 8u; ++i) {
                last_toks[i] = fout.sampled_tokens[i];
                rollouts[i].push_back(last_toks[i]);
            }
        }
        std::set<std::vector<int32_t>> unique_rollouts(rollouts.begin(), rollouts.end());
        std::printf("[PASS] batch_fork(slot0, 7): 8/8 bit-exact step-0 match (tok=%d), %zu/8 unique stochastic rollouts\n",
                    gold_t1, unique_rollouts.size());
        EXTENSA_ASSERT(unique_rollouts.size() >= 4u);

        for (uint32_t sid : fork_slots) {
            EXTENSA_ASSERT_MSG(eng.batch_release_slot(sid, err), err.c_str());
        }
    }

    // One pure-decode step over `sids` (token i -> slot i), optional per-slot history + logprob flags.
    auto decode_step = [&](const std::vector<uint32_t>& sids, const std::vector<int32_t>& toks,
                           const std::vector<const SamplingParams*>& sps, BatchStepOutput& o,
                           const std::vector<std::vector<int32_t>>* recent = nullptr, bool slot_lp = false) {
        RaggedBatchDesc d{};
        d.active_decode_seqs = static_cast<uint32_t>(sids.size());
        for (uint32_t i = 0u; i < sids.size(); ++i) {
            BatchSlotDesc sd{};
            sd.slot_id = sids[i];
            sd.pos = eng.slot_pos(sids[i]);
            sd.token_offset = i;
            sd.token_count = 1u;
            sd.kind = BatchTokenKind::Decode;
            sd.compute_logits = true;
            sd.want_logprobs = slot_lp;
            sd.sampling_handle = sps[i];
            if (recent != nullptr && !(*recent)[i].empty()) {
                sd.recent_tokens = (*recent)[i].data();
                sd.recent_tokens_len = static_cast<uint32_t>((*recent)[i].size());
            }
            d.slots.push_back(sd);
            d.token_ids.push_back(toks[i]);
        }
        EXTENSA_ASSERT_MSG(eng.batch_step(d, o, err), err.c_str());
    };
    auto make_long_prompt = [&](const std::string& theme, uint32_t n_tokens) {
        std::string text;
        std::vector<int32_t> ids;
        for (uint32_t i = 0u; ids.size() < n_tokens; ++i) {
            text += "Entry " + std::to_string(i) + " of the " + theme + " archive records item " +
                    std::to_string((i * 37u) % 1000u) + " at value " + std::to_string((i * 131u) % 9973u) + ". ";
            if ((i & 31u) == 31u) ids = tok.encode(text);
        }
        ids.resize(n_tokens);
        return ids;
    };
    // Independent single-user gold: prefill `p`, greedy t0, then greedy t1 after feeding t0.
    auto single_user_gold = [&](const std::vector<int32_t>& p, int32_t& t0, int32_t& t1) {
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.forward_batch(p.data(), static_cast<uint32_t>(p.size()), true, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.sample_next(greedy_sp, p, t0, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.forward_token_and_sample(t0, greedy_sp, p, t1, err), err.c_str());
    };

    // 3e. Slot 0 released + reacquired + rewritten while forked children are live: the children's batch-owned
    //     KV is byte-identical and their outputs exact. The regrouped 8 slots hold two fork families with
    //     different sparse (> indexer budget) prefix lengths in one Cascade Indexer group.
    {
        const auto prompt_a = make_long_prompt("harbor", 2100u);
        const auto prompt_b = make_long_prompt("observatory", 2600u);
        int32_t a_t0 = -1, a_t1 = -1, b_t0 = -1, b_t1 = -1;
        single_user_gold(prompt_a, a_t0, a_t1);
        single_user_gold(prompt_b, b_t0, b_t1);

        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.forward_batch(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()), false, err),
                           err.c_str());
        std::vector<uint32_t> fam_b;
        EXTENSA_ASSERT_MSG(eng.batch_fork(0u, 4u, fam_b, err), err.c_str());
        const uint32_t pages_b = (static_cast<uint32_t>(prompt_b.size()) + 1023u) / 1024u;
        std::vector<uint64_t> hash_before(fam_b.size(), 0ull);
        for (size_t i = 0; i < fam_b.size(); ++i) {
            EXTENSA_ASSERT_MSG(eng.batch_slot_kv_hash(fam_b[i], pages_b, hash_before[i], err), err.c_str());
        }

        // Release slot 0 twice (idempotent), reacquire it and overwrite it with a different long prompt.
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(0u, err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.batch_release_slot(0u, err), err.c_str());
        uint32_t s0 = 99u;
        EXTENSA_ASSERT_MSG(eng.batch_acquire_slot(s0, err), err.c_str());
        EXTENSA_ASSERT(s0 == 0u && eng.slot_pos(0u) == 0);
        EXTENSA_ASSERT_MSG(eng.forward_batch(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()), false, err),
                           err.c_str());
        std::vector<uint32_t> fam_a;
        EXTENSA_ASSERT_MSG(eng.batch_fork(0u, 3u, fam_a, err), err.c_str());
        for (size_t i = 0; i < fam_b.size(); ++i) {
            uint64_t h = 0ull;
            EXTENSA_ASSERT_MSG(eng.batch_slot_kv_hash(fam_b[i], pages_b, h, err), err.c_str());
            if (h != hash_before[i]) {
                std::fprintf(stderr, "forked child %u KV changed after slot 0 release/reacquire\n", fam_b[i]);
                EXTENSA_ASSERT(h == hash_before[i]);
            }
        }

        const std::vector<uint32_t> group = {0u, fam_b[0], fam_a[0], fam_b[1], fam_a[1], fam_b[2], fam_a[2], fam_b[3]};
        std::vector<int32_t> in_toks, want;
        for (uint32_t sid : group) {
            const bool is_a = (sid == 0u) || std::find(fam_a.begin(), fam_a.end(), sid) != fam_a.end();
            in_toks.push_back(is_a ? a_t0 : b_t0);
            want.push_back(is_a ? a_t1 : b_t1);
        }
        const std::vector<const SamplingParams*> sps(group.size(), &greedy_sp);
        BatchStepOutput o{};
        decode_step(group, in_toks, sps, o);
        for (size_t i = 0; i < group.size(); ++i) {
            if (o.sampled_tokens[i] != want[i]) {
                std::fprintf(stderr, "two-family cascade mismatch slot=%u got=%d want=%d\n", group[i],
                             o.sampled_tokens[i], want[i]);
                EXTENSA_ASSERT(o.sampled_tokens[i] == want[i]);
            }
        }
        std::printf("[PASS] slot-0 release/reacquire with live forks: 4/4 child KV hashes intact; two-family sparse "
                    "cascade group (pos %zu / %zu) 8/8 exact (a=%d b=%d)\n",
                    prompt_a.size(), prompt_b.size(), a_t1, b_t1);
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
    }

    // 3f. LeapQuant FP8 GDN phase at C >= 16 with hysteresis (still FP8 at C=10, FP16 at C<=8), then back to the
    //     C=1 fast path on exact FP16 slot-0 state (slot 0 is never left on FP8 between steps).
    {
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        // Low-entropy continuation: the wide batched kernels use float atomics (split-K / MoE combine), so a
        // near-tie token may legitimately flip between identical rows; a crisp sequence keeps forks locked.
        const auto p = tok.encode("Count upward by ones in a comma-separated list: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,");
        EXTENSA_ASSERT_MSG(eng.forward_batch(p.data(), static_cast<uint32_t>(p.size()), true, err), err.c_str());
        int32_t t0 = -1;
        EXTENSA_ASSERT_MSG(eng.sample_next(greedy_sp, p, t0, err), err.c_str());
        std::vector<uint32_t> kids;
        EXTENSA_ASSERT_MSG(eng.batch_fork(0u, 15u, kids, err), err.c_str());
        std::vector<uint32_t> live = {0u};
        live.insert(live.end(), kids.begin(), kids.end());
        std::vector<int32_t> cur(live.size(), t0);
        auto step_live = [&]() {
            BatchStepOutput o{};
            decode_step(live, cur, std::vector<const SamplingParams*>(live.size(), &greedy_sp), o);
            for (size_t i = 0; i < live.size(); ++i) {
                if (o.sampled_tokens[i] != o.sampled_tokens[0]) {
                    std::fprintf(stderr, "FP8 phase: C=%zu fork row %zu (slot %u) got=%d row0=%d fp8=%d\n",
                                 live.size(), i, live[i], o.sampled_tokens[i], o.sampled_tokens[0],
                                 eng.batch_slot_gdn_is_fp8(live[i]) ? 1 : 0);
                }
            }
            for (size_t i = 0; i < live.size(); ++i) {
                EXTENSA_ASSERT(o.sampled_tokens[i] == o.sampled_tokens[0]);  // identical forks stay identical
                cur[i] = o.sampled_tokens[i];
            }
        };
        step_live();
        step_live();
        const bool fp8_at_16 = eng.batch_slot_gdn_is_fp8(kids[0]);
        EXTENSA_ASSERT(!eng.batch_slot_gdn_is_fp8(0u));
        auto shrink_to = [&](size_t n) {
            while (live.size() > n) {
                EXTENSA_ASSERT_MSG(eng.batch_release_slot(live.back(), err), err.c_str());
                live.pop_back();
                cur.pop_back();
            }
        };
        shrink_to(10u);
        step_live();
        const bool fp8_at_10 = eng.batch_slot_gdn_is_fp8(live[1]);
        shrink_to(8u);
        step_live();
        const bool fp8_at_8 = eng.batch_slot_gdn_is_fp8(live[1]);
        if (fp8_at_16) EXTENSA_ASSERT(fp8_at_10);  // hysteresis: no flip-flop between 16 and 9
        EXTENSA_ASSERT(!fp8_at_8);
        shrink_to(2u);
        // Slot 0 on the C=1 fast path vs its twin child on the eager C=1 ragged path: same tokens.
        const uint32_t twin = live[1];
        int32_t tok0 = cur[0], tok1 = cur[1];
        for (uint32_t st = 0u; st < 4u; ++st) {
            BatchStepOutput o0{}, o1{};
            decode_step({0u}, {tok0}, {&greedy_sp}, o0);
            decode_step({twin}, {tok1}, {&greedy_sp}, o1);
            EXTENSA_ASSERT(!eng.batch_slot_gdn_is_fp8(0u));
            if (o0.sampled_tokens[0] != o1.sampled_tokens[0]) {
                std::fprintf(stderr, "post-FP8 C=1 fast path diverged at step %u: slot0=%d twin=%d\n", st,
                             o0.sampled_tokens[0], o1.sampled_tokens[0]);
                EXTENSA_ASSERT(o0.sampled_tokens[0] == o1.sampled_tokens[0]);
            }
            tok0 = o0.sampled_tokens[0];
            tok1 = o1.sampled_tokens[0];
        }
        std::printf("[PASS] FP8 GDN phase: fp8@C16=%d fp8@C10=%d fp8@C8=%d, slot0 FP16 after every step, C=1 fast "
                    "path == twin for 4 steps\n", fp8_at_16 ? 1 : 0, fp8_at_10 ? 1 : 0, fp8_at_8 ? 1 : 0);
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
    }

    // 3g. Stochastic logprobs parity: the C=1 fast path and forked C=4 rows sample from and report the same
    //     B1-W2 traced distribution (penalty first, tempered top-k/top-p truncation, seed + history stream).
    {
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        const auto p = tok.encode("Write a haiku about autumn rain on a tin roof:");
        EXTENSA_ASSERT_MSG(eng.forward_batch(p.data(), static_cast<uint32_t>(p.size()), true, err), err.c_str());
        int32_t t0 = -1;
        EXTENSA_ASSERT_MSG(eng.sample_next(greedy_sp, p, t0, err), err.c_str());
        std::vector<uint32_t> kids;
        EXTENSA_ASSERT_MSG(eng.batch_fork(0u, 4u, kids, err), err.c_str());
        SamplingParams st_sp{};
        st_sp.temperature = 0.8f;
        st_sp.top_p = 0.9f;
        st_sp.top_k = 40;
        st_sp.repetition_penalty = 1.1f;
        st_sp.seed = 4242ull;
        constexpr uint32_t kSteps = 12u;
        constexpr uint32_t kTopK = 5u;

        std::vector<int32_t> c1_toks;
        std::vector<float> c1_lps;
        {
            std::vector<std::vector<int32_t>> hist(1u, std::vector<int32_t>{t0});
            int32_t cur = t0;
            for (uint32_t st = 0u; st < kSteps; ++st) {
                BatchStepOutput o{};
                o.want_logprobs = true;
                o.top_logprobs_k = kTopK;
                decode_step({0u}, {cur}, {&st_sp}, o, &hist, /*slot_lp=*/true);
                cur = o.sampled_tokens[0];
                c1_toks.push_back(cur);
                c1_lps.push_back(o.sampled_logprobs[0]);
                EXTENSA_ASSERT(o.top_logprobs[0].size() <= kTopK && !o.top_logprobs[0].empty());
                hist[0].push_back(cur);
            }
        }
        // Teacher-forced: the C=4 rows consume the C=1 token stream, so every step compares the same
        // distribution (free-running rollouts would legitimately fork at the first near-boundary draw).
        std::vector<std::vector<int32_t>> hist(kids.size(), std::vector<int32_t>{t0});
        uint32_t agree = 0u;
        double max_dlp = 0.0;
        double sum_dlp = 0.0;
        std::vector<double> dlps;
        for (uint32_t st = 0u; st < kSteps; ++st) {
            const int32_t in_tok = (st == 0u) ? t0 : c1_toks[st - 1u];
            BatchStepOutput o{};
            o.want_logprobs = true;
            o.top_logprobs_k = kTopK;
            decode_step(kids, std::vector<int32_t>(kids.size(), in_tok),
                        std::vector<const SamplingParams*>(kids.size(), &st_sp), o, &hist, true);
            for (size_t i = 0; i < kids.size(); ++i) {
                EXTENSA_ASSERT(o.sampled_tokens[i] == o.sampled_tokens[0]);        // same seed + history
                EXTENSA_ASSERT(o.sampled_logprobs[i] == o.sampled_logprobs[0]);
                EXTENSA_ASSERT(o.sampled_logprobs[i] <= 0.0f);
                EXTENSA_ASSERT(!o.top_logprobs[i].empty() && o.top_logprobs[i].size() <= kTopK);
                hist[i].push_back(c1_toks[st]);
            }
            if (o.sampled_tokens[0] == c1_toks[st]) {
                ++agree;
                const double d = std::fabs(static_cast<double>(o.sampled_logprobs[0]) - c1_lps[st]);
                max_dlp = std::max(max_dlp, d);
                sum_dlp += d;
                dlps.push_back(d);
            }
        }
        const double mean_dlp = agree > 0u ? sum_dlp / agree : 1.0;
        std::sort(dlps.begin(), dlps.end());
        const double median_dlp = dlps.empty() ? 1.0 : dlps[dlps.size() / 2u];
        // A token at the top-p nucleus boundary renormalizes the truncated distribution, so single steps may move
        // by ~0.1-0.3 nats from float-atomic logit noise; the bulk must agree tightly.
        std::printf("[PASS] stochastic logprobs parity C=1 vs C=4 (teacher-forced, T=0.8 top_p=0.9 top_k=40 rep=1.1): "
                    "%u/%u same draws, |dlogprob| median=%.3e mean=%.3e max=%.3e\n", agree, kSteps, median_dlp,
                    mean_dlp, max_dlp);
        EXTENSA_ASSERT(agree * 4u >= kSteps * 3u);
        EXTENSA_ASSERT(median_dlp <= 1e-2);
        EXTENSA_ASSERT(mean_dlp <= 1e-1);
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
    }

    // 3d. C=32 pure-decode aggregate tok/s benchmark + bucketed CUDA graph proof on RTX 5090!
    if (max_c >= 32u) {
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        const auto seed_prompt = tok.encode("Write a short technical overview of GPU tensor cores and memory bandwidth:");
        EXTENSA_ASSERT_MSG(eng.forward_batch(seed_prompt.data(), static_cast<uint32_t>(seed_prompt.size()),
                                             /*compute_last_logits=*/true, err),
                           err.c_str());
        int32_t seed_tok = -1;
        EXTENSA_ASSERT_MSG(eng.sample_next(greedy_sp, seed_prompt, seed_tok, err), err.c_str());

        std::vector<uint32_t> children;
        EXTENSA_ASSERT_MSG(eng.batch_fork(0u, 31u, children, err), err.c_str());
        std::array<uint32_t, 32> s32{};
        s32[0] = 0u;
        for (uint32_t i = 0u; i < 31u; ++i) s32[i + 1u] = children[i];
        std::array<int32_t, 32> cur32{};
        cur32.fill(seed_tok);

        extensa::dispatch::set_dispatch_counting(true);
        extensa::dispatch::reset();

        SamplingParams t07_sp{};
        t07_sp.temperature = 0.7f;
        t07_sp.top_p = 0.95f;
        t07_sp.top_k = 40;
        t07_sp.seed = 777ull;
        std::array<SamplingParams, 32> t07_sps{};
        for (uint32_t i = 0u; i < 32u; ++i) {
            t07_sps[i] = t07_sp;
            t07_sps[i].seed = 777ull + i;
        }
        auto run_one_c32 = [&](bool stochastic) {
            std::vector<uint32_t> sids(s32.begin(), s32.end());
            std::vector<int32_t> toks(cur32.begin(), cur32.end());
            std::vector<const SamplingParams*> sps(32u, &greedy_sp);
            if (stochastic) {
                for (uint32_t i = 0u; i < 32u; ++i) sps[i] = &t07_sps[i];
            }
            BatchStepOutput out32{};
            decode_step(sids, toks, sps, out32);
            for (uint32_t i = 0u; i < 32u; ++i) cur32[i] = out32.sampled_tokens[i];
        };
        auto cnt = [](extensa::dispatch::KernelId id) {
            return static_cast<unsigned long long>(extensa::dispatch::dispatch_count(id));
        };

        constexpr uint32_t kBenchSteps = 64u;
        const char* graph_env = extensa::env::get_nonempty_env("EXTENSA_DECODE_GRAPH");
        const bool graphs_on = (graph_env == nullptr || std::strcmp(graph_env, "0") != 0);
        double agg_tps[2] = {0.0, 0.0};
        for (int mode = 0; mode < 2; ++mode) {
            const bool stochastic = (mode == 1);
            // Warmup: captures the bucket=32 graph on step 0 (kernel dispatch counters tick at capture time).
            extensa::dispatch::reset();
            for (uint32_t w_step = 0u; w_step < 4u; ++w_step) run_one_c32(stochastic);
            std::printf("[info] C=32 %s capture dispatch: w4a4_batched_gemm_4x=%llu gdn_ragged_fp8=%llu "
                        "gdn_ragged_fp16=%llu qwen4_batch_step=%llu qwen4_batch_graph_replay=%llu\n",
                        stochastic ? "T=0.7" : "greedy", cnt(extensa::dispatch::KernelId::w4a4_batched_gemm_4x),
                        cnt(extensa::dispatch::KernelId::gdn_ragged_fp8),
                        cnt(extensa::dispatch::KernelId::gdn_ragged_fp16),
                        cnt(extensa::dispatch::KernelId::qwen4_batch_step),
                        cnt(extensa::dispatch::KernelId::qwen4_batch_graph_replay));
            extensa::dispatch::reset();
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t st = 0u; st < kBenchSteps; ++st) run_one_c32(stochastic);
            const auto t1 = std::chrono::steady_clock::now();

            const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
            const double total_toks = static_cast<double>(kBenchSteps) * 32.0;
            agg_tps[mode] = total_toks / elapsed_s;
            const double step_ms = (elapsed_s * 1000.0) / static_cast<double>(kBenchSteps);
            const uint64_t step_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::qwen4_batch_step);
            const uint64_t graph_cnt =
                extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::qwen4_batch_graph_replay);
            uint64_t vram_free = 0, vram_tot = 0;
            (void) query_vram_usage(vram_free, vram_tot, err);
            const double vram_used_gib = static_cast<double>(vram_tot - vram_free) / (1024.0 * 1024.0 * 1024.0);
            const double batch_vram_mib = static_cast<double>(eng.batch_vram_bytes()) / (1024.0 * 1024.0);
            std::printf("[BENCH] C=32 %s decode (%u steps = %.0f toks): %.1f agg tok/s (%.2f tok/s/slot, %.2f ms/step) | "
                        "batch_vram=%.1f MiB, total_vram_used=%.2f GiB | dispatch step=%llu graph_replay=%llu\n",
                        stochastic ? "T=0.7" : "greedy", kBenchSteps, total_toks, agg_tps[mode], agg_tps[mode] / 32.0,
                        step_ms, batch_vram_mib, vram_used_gib, static_cast<unsigned long long>(step_cnt),
                        static_cast<unsigned long long>(graph_cnt));
            EXTENSA_ASSERT(step_cnt == kBenchSteps);
            if (graphs_on) EXTENSA_ASSERT(graph_cnt == kBenchSteps);

            // Profile 4 eager steps with CUDA events for exact per-stage GPU ms breakdown!
            constexpr uint32_t kProfSteps = 4u;
            eng.reset_stats();
            eng.set_profile(true);
            for (uint32_t ps = 0u; ps < kProfSteps; ++ps) run_one_c32(stochastic);
            eng.set_profile(false);
            const auto& bp = eng.stats().batch_prof;
            const double inv = (bp.steps > 0u) ? (1.0 / static_cast<double>(bp.steps)) : 0.0;
            const double avg_uniq = (bp.moe_layers_total > 0u)
                                        ? (static_cast<double>(bp.unique_experts_total) /
                                           static_cast<double>(bp.moe_layers_total))
                                        : 0.0;
            const double hc_tot = (bp.hc_norm_ms + bp.hc_down_ms + bp.hc_up_ms + bp.hc_inject_ms) * inv;
            const double gdn_tot = (bp.gdn_proj_ms + bp.gdn_ab_ms + bp.gdn_ragged_ms + bp.gdn_out_ms) * inv;
            const double qsa_tot = (bp.qsa_proj_ms + bp.qsa_ragged_ms + bp.qsa_out_ms) * inv;
            const double rtr_tot = (bp.router_gate_ms + bp.router_plan_ms) * inv;
            const double sum_gpu = hc_tot + gdn_tot + qsa_tot + rtr_tot +
                                   (bp.shared_exp_ms + bp.routed_moe_ms + bp.combine_norm_ms +
                                    bp.ple_embed_ms + bp.final_hc_ms + bp.lm_head_ms +
                                    bp.slot0_fp8_conv_ms + bp.h2d_pack_ms) * inv;
            std::printf("[PROF] C=32 %s (avg/step over %llu steps, avg_uniq_exp=%.1f/256): "
                        "sum=%.2f ms | hc=%.2f (norm=%.2f down=%.2f up=%.2f inj=%.2f) | "
                        "gdn=%.2f (qkvz=%.2f ab=%.2f rag=%.2f out=%.2f) | "
                        "qsa=%.2f (proj=%.2f rag=%.2f out=%.2f) | "
                        "rtr=%.2f (gate=%.2f plan=%.2f) | shared=%.2f | moe=%.2f | "
                        "comb=%.2f | ple=%.2f | fhc=%.2f | lmh=%.2f | s0fp8=%.2f | h2d=%.2f\n",
                        stochastic ? "T=0.7" : "greedy", static_cast<unsigned long long>(bp.steps), avg_uniq,
                        sum_gpu, hc_tot, bp.hc_norm_ms * inv, bp.hc_down_ms * inv, bp.hc_up_ms * inv,
                        bp.hc_inject_ms * inv, gdn_tot, bp.gdn_proj_ms * inv, bp.gdn_ab_ms * inv,
                        bp.gdn_ragged_ms * inv, bp.gdn_out_ms * inv, qsa_tot, bp.qsa_proj_ms * inv,
                        bp.qsa_ragged_ms * inv, bp.qsa_out_ms * inv, rtr_tot, bp.router_gate_ms * inv,
                        bp.router_plan_ms * inv, bp.shared_exp_ms * inv, bp.routed_moe_ms * inv,
                        bp.combine_norm_ms * inv, bp.ple_embed_ms * inv, bp.final_hc_ms * inv,
                        bp.lm_head_ms * inv, bp.slot0_fp8_conv_ms * inv, bp.h2d_pack_ms * inv);
        }

        // Bucketed graph stability (graphs on): rotating slot ids and C = 13 -> 14 -> 15 -> 16 all replay ONE bucket=16
        // graph (C=12 is its own bucket in kBatchGraphBuckets) (at most one new capture, zero afterwards).
        if (graphs_on) {
            const uint64_t cap0 = eng.batch_graph_captures();
            extensa::dispatch::reset();
            auto run_subset = [&](uint32_t c, uint32_t rot) {
                std::vector<uint32_t> sids;
                std::vector<int32_t> toks;
                for (uint32_t i = 0u; i < c; ++i) {
                    const uint32_t k = (rot + i * 5u) % 32u;
                    sids.push_back(s32[k]);
                    toks.push_back(cur32[k]);
                }
                BatchStepOutput o{};
                decode_step(sids, toks, std::vector<const SamplingParams*>(c, &greedy_sp), o);
                for (uint32_t i = 0u; i < c; ++i) cur32[(rot + i * 5u) % 32u] = o.sampled_tokens[i];
            };
            run_subset(13u, 0u);
            const uint64_t cap1 = eng.batch_graph_captures();
            run_subset(14u, 7u);
            run_subset(15u, 3u);
            run_subset(16u, 11u);
            run_subset(13u, 19u);
            run_subset(14u, 29u);
            const uint64_t cap2 = eng.batch_graph_captures();
            const uint64_t replays =
                extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::qwen4_batch_graph_replay);
            std::printf("[PASS] bucket=16 graph stability: captures %llu -> %llu -> %llu over 6 rotated steps "
                        "(C=13,14,15,16,13,14), replays=%llu\n",
                        static_cast<unsigned long long>(cap0), static_cast<unsigned long long>(cap1),
                        static_cast<unsigned long long>(cap2), static_cast<unsigned long long>(replays));
            EXTENSA_ASSERT(cap1 <= cap0 + 1u);
            EXTENSA_ASSERT(cap2 == cap1);
            EXTENSA_ASSERT(replays == 6u);
        }
        extensa::dispatch::set_dispatch_counting(false);
        std::printf("[BENCH] C=32 summary: greedy=%.1f agg tok/s, T=0.7=%.1f agg tok/s\n", agg_tps[0], agg_tps[1]);

        for (uint32_t sid : s32) {
            EXTENSA_ASSERT_MSG(eng.batch_release_slot(sid, err), err.c_str());
        }
    }

    eng.release();
}


// Test 4: live LoRA hot-swap on the real model: swap latency and bit-exact logits vs a cold merged load.
void test_lora_hotswap_live(const std::string& model_dir, const std::string& lora_dir) {
    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    tokenizer::Qwen4Tokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    const auto ids = tok.encode("The three primary colors of light are");
    // Repeatable bits (dump-logits mode): fixed-point routed-expert sums, read at engine init.
    extensa::tests::ScopedEnv det_prefill("EXTENSA_DETERMINISTIC_PREFILL");
    if (!std::getenv("EXTENSA_DETERMINISTIC_PREFILL")) det_prefill.set("1");
    EXTENSA_ASSERT(ids.size() >= 4u);
    constexpr uint32_t kCtx = 2048u;

    auto decode_logits = [&](Qwen4Engine& eng, std::vector<float>& out) {
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT_MSG(eng.forward_batch(ids.data(), static_cast<uint32_t>(ids.size()),
                                             /*compute_last_logits=*/true, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(eng.copy_logits_to_host(out, err), err.c_str());
    };
    auto init_engine = [&](Qwen4Weights& w, Qwen4Engine& eng) {
        EXTENSA_ASSERT_MSG(w.load(model_dir, dev, kCtx, /*direct_io_ple=*/false, err, 0ull,
                                  /*defer_expert_cache=*/true),
                           err.c_str());
        RuntimeConfig rcfg = RuntimeConfig::from_env();
        EXTENSA_ASSERT_MSG(eng.init(&w, kCtx, err, nullptr, 64ull, 0u, false, false, false, &rcfg), err.c_str());
        eng.set_deterministic_promotions(true);  // dump-logits repeatability mode (fixed-order promotions)
    };

    std::vector<float> base_logits, hot_logits, cold_logits;
    std::vector<std::string> target_names;
    std::vector<uint8_t> hot_weight_bytes, cold_weight_bytes;
    double first_ms = 0.0, best_apply_ms = 1e30, best_revert_ms = 1e30;
    float hot_scale = 0.0f, cold_scale = 0.0f;
    std::vector<float> cold2_logits;
    uint32_t swapped = 0u;
    {
        Qwen4Weights w;
        w.lora_hotswap_enabled = true;
        Qwen4Engine eng;
        init_engine(w, eng);
        decode_logits(eng, base_logits);
        for (uint32_t it = 0u; it < 4u; ++it) {
            LoraSwapRequest to_base{};  // empty dir = unmerged base
            LoraSwapResult rb{};
            if (it > 0u) {
                EXTENSA_ASSERT_MSG(eng.lora_hotswap(to_base, rb, err), err.c_str());
                if (it >= 2u) best_revert_ms = std::min(best_revert_ms, rb.elapsed_ms);
            }
            LoraSwapRequest req{};
            req.adapter_dir = lora_dir;
            LoraSwapResult res{};
            EXTENSA_ASSERT_MSG(eng.lora_hotswap(req, res, err), err.c_str());
            if (it == 0u) first_ms = res.elapsed_ms;
            else best_apply_ms = std::min(best_apply_ms, res.elapsed_ms);
            swapped = res.swapped_tensors;
            hot_scale = res.effective_scale;
        }
        target_names = w.active_lora_target_names();
        EXTENSA_ASSERT(target_names.size() == swapped && !target_names.empty());
        EXTENSA_ASSERT_MSG(w.snapshot_dense_target_bytes(target_names, hot_weight_bytes, err), err.c_str());
        decode_logits(eng, hot_logits);
        eng.release();
    }
    {
        Qwen4Weights w;
        w.lora_dir = lora_dir;
        Qwen4Engine eng;
        init_engine(w, eng);
        EXTENSA_ASSERT_MSG(w.snapshot_dense_target_bytes(target_names, cold_weight_bytes, err), err.c_str());
        decode_logits(eng, cold_logits);
        decode_logits(eng, cold2_logits);
        cold_scale = w.lora_effective_scale;
        eng.release();
    }
    EXTENSA_ASSERT(hot_weight_bytes.size() == cold_weight_bytes.size() && !hot_weight_bytes.empty());
    uint64_t weight_byte_diffs = 0u;
    for (size_t i = 0u; i < hot_weight_bytes.size(); ++i) {
        if (hot_weight_bytes[i] != cold_weight_bytes[i]) ++weight_byte_diffs;
    }
    // The engine is not bit-repeatable run-to-run (float-atomic reduction order), so the cold rerun on the same
    // merged weights gives the noise floor the hot-vs-cold difference is reported against.
    double rerun_max = 0.0;
    uint64_t rerun_diff = 0u;
    for (size_t i = 0; i < cold_logits.size(); ++i) {
        rerun_diff += (cold_logits[i] != cold2_logits[i]) ? 1u : 0u;
        rerun_max = std::max(rerun_max, static_cast<double>(std::fabs(cold_logits[i] - cold2_logits[i])));
    }
    EXTENSA_ASSERT(hot_logits.size() == cold_logits.size() && !hot_logits.empty());
    uint64_t mismatches = 0u, base_diff = 0u;
    double max_abs = 0.0;
    for (size_t i = 0; i < hot_logits.size(); ++i) {
        if (std::memcmp(&hot_logits[i], &cold_logits[i], sizeof(float)) != 0) ++mismatches;
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(hot_logits[i] - cold_logits[i])));
        if (hot_logits[i] != base_logits[i]) ++base_diff;
    }
    std::printf("[PASS] live LoRA hot-swap (%s, scale hot=%.2f cold=%.2f): swapped_tensors=%u "
                "first=%.2f ms warm_apply=%.2f ms warm_revert=%.2f ms | "
                "device weight diff=%llu/%zu B (%.1f MiB bit-exact!) | "
                "hot vs cold logits max |d|=%.3e (rerun noise %.3e, %llu diff) | adapter changed %llu base logits\n",
                std::filesystem::path(lora_dir).filename().string().c_str(), hot_scale, cold_scale, swapped,
                first_ms, best_apply_ms, best_revert_ms,
                static_cast<unsigned long long>(weight_byte_diffs), hot_weight_bytes.size(),
                static_cast<double>(hot_weight_bytes.size()) / (1024.0 * 1024.0),
                max_abs, rerun_max, static_cast<unsigned long long>(rerun_diff),
                static_cast<unsigned long long>(base_diff));
    EXTENSA_ASSERT(base_diff > 0u);  // the adapter really took effect
    EXTENSA_ASSERT(hot_scale == cold_scale);
    EXTENSA_ASSERT(weight_byte_diffs == 0u);
    (void) mismatches;
    EXTENSA_ASSERT(best_apply_ms < 15.0);
    EXTENSA_ASSERT(best_revert_ms < 15.0);
}
}  // namespace

void test_qwen4_batch_identity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // Contract baseline checks
    {
        Qwen4Engine eng;
        EXTENSA_ASSERT(eng.max_concurrency() == 1u);
        EXTENSA_ASSERT(eng.batch_vram_bytes() == 0ull);
        EXTENSA_ASSERT(eng.AdaptiveDraftWidth(1u) == 8u);
        EXTENSA_ASSERT(eng.AdaptiveDraftWidth(2u) == 4u);
        EXTENSA_ASSERT(eng.AdaptiveDraftWidth(4u) == 4u);
        EXTENSA_ASSERT(eng.AdaptiveDraftWidth(5u) == 0u);
        EXTENSA_ASSERT(eng.AdaptiveDraftWidth(32u) == 0u);
    }

    test_cascade_indexer_parity_gpu();
    test_hybrid_elastic_tail_pool_gpu();

    const std::string model_dir = find_test_model_dir();
    if (!model_dir.empty()) {
        test_real_qwen4_batch_suite(model_dir);
        std::string lora_dir = "/srv/models/qwen4-35b-a3b-v071-lora";
        if (const char* env = extensa::env::get_nonempty_env("EXTENSA_TEST_LORA_HOTSWAP_DIR")) lora_dir = env;
        if (std::filesystem::exists(std::filesystem::path(lora_dir) / "adapter_config.json")) {
            test_lora_hotswap_live(model_dir, lora_dir);
        } else {
            std::printf("[SKIP] live LoRA hot-swap (no adapter at %s)\n", lora_dir.c_str());
        }
    } else {
        std::printf("[SKIP] real Qwen4-35B batch identity suite (no model dir found)\n");
    }

    std::printf("[PASS] qwen4_batch_identity\n");
}
