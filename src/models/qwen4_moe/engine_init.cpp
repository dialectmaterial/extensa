#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {

void compute_ple_row_ids(int32_t tok,
                         int32_t prev1,
                         int32_t prev2,
                         const PleTableStore& ple,
                         uint64_t out_rows[Qwen4A3BShape::kPleNumHeads]) {
    constexpr int32_t kEos = Qwen4A3BShape::kEotTokenId;  // 248044 (<|endoftext|>)
    int64_t ctx[3];
    ctx[0] = tok;
    bool cut = (prev1 < 0 || prev1 == kEos);
    ctx[1] = cut ? kEos : prev1;
    cut = cut || (prev2 < 0 || prev2 == kEos);
    ctx[2] = cut ? kEos : prev2;

    const uint64_t m0 = static_cast<uint64_t>(ple.layer_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(ple.layer_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(ple.layer_multipliers[2]);

    const uint64_t mix2 = (static_cast<uint64_t>(ctx[0]) * m0) ^ (static_cast<uint64_t>(ctx[1]) * m1);
    const uint64_t mix3 = mix2 ^ (static_cast<uint64_t>(ctx[2]) * m2);

    for (uint32_t g = 0; g < 8; ++g) {
        const uint64_t v2 = static_cast<uint64_t>(ple.head_vocab_sizes[g]);
        const uint64_t o2 = static_cast<uint64_t>(ple.head_offsets[g]);
        out_rows[g] = (mix2 % v2) + o2;

        const uint64_t v3 = static_cast<uint64_t>(ple.head_vocab_sizes[8 + g]);
        const uint64_t o3 = static_cast<uint64_t>(ple.head_offsets[8 + g]);
        out_rows[8 + g] = (mix3 % v3) + o3;
    }
}

PleCacheLayout compute_ple_cache_layout(uint32_t requested_mb) {
    const uint32_t clamped = std::clamp(requested_mb, PleCacheLayout::kMinMb, PleCacheLayout::kMaxMb);
    uint32_t pow2_mb = 1u;
    while ((pow2_mb << 1) <= clamped) pow2_mb <<= 1;

    constexpr uint32_t kRowsPerMib = (1024u * 1024u) / Qwen4A3BShape::kPleRowDim;
    const uint32_t entries = pow2_mb * kRowsPerMib;
    uint32_t log2_entries = 0u;
    for (uint32_t v = entries; v > 1u; v >>= 1) ++log2_entries;

    PleCacheLayout layout;
    layout.cache_mb = pow2_mb;
    layout.entries = entries;
    layout.mask = entries - 1u;
    layout.hash_shift = 64u - log2_entries;
    return layout;
}

uint32_t compute_dynamic_verify_window(const float* draft_probs,
                                       uint32_t max_V,
                                       float conf_thresh,
                                       uint32_t min_V) {
    if (max_V <= 1u) return max_V;
    const uint32_t eff_min = std::min<uint32_t>(std::max<uint32_t>(min_V, 1u), max_V);
    if (draft_probs == nullptr || conf_thresh <= 0.0f || max_V <= eff_min) {
        return max_V;
    }
    float cum = 1.0f;
    uint32_t adapt_V = 1u;
    for (uint32_t p = 0u; p + 1u < max_V; ++p) {
        const float pr = std::clamp(draft_probs[p], 0.0f, 1.0f);
        cum *= pr;
        const uint32_t next_V = p + 2u;
        if (next_V <= eff_min) {
            adapt_V = next_V;
            continue;
        }
        if (cum < conf_thresh) break;
        adapt_V = next_V;
    }
    return adapt_V;
}

uint32_t compute_stochastic_verify_window(const float* draft_probs, uint32_t max_V) {
    if (draft_probs == nullptr || max_V <= 3u) return max_V;
    float cum = 1.0f;
    uint32_t adapt_V = 1u;
    const uint32_t min_V = (draft_probs[0] >= 0.35f) ? 4u : 3u;
    for (uint32_t p = 0u; p + 1u < max_V; ++p) {
        const float pr = draft_probs[p];
        cum *= pr;
        ++adapt_V;
        if (adapt_V >= min_V && (cum < 0.015f || pr < 0.14f)) break;
    }
    return adapt_V;
}

uint32_t compute_promo_burst_limit(float round_miss_rate,
                                   float miss_ema,
                                   uint32_t rounds_since_prefill,
                                   uint32_t base_burst,
                                   uint32_t max_burst) {
    if (max_burst == 0u) return 0u;
    const uint32_t base = std::min<uint32_t>(std::max<uint32_t>(base_burst, 1u), max_burst);
    const float rm = std::clamp(round_miss_rate, 0.0f, 1.0f);
    const float em = std::clamp(miss_ema, 0.0f, 1.0f);
    const float eff_miss = std::max(rm, em);
    const bool sudden_spike = (rm >= em + 0.08f && rm >= 0.35f);
    const bool post_prefill = (rounds_since_prefill <= 6u);

    // Steady-state burst fits inside the ~2.9 ms lm_head + DFlash2 draft overlap window (0 PCIe spillover);
    // burst 3x-4x ONLY during transient cold-start warm-up, sudden topic spikes, or severe (>42%) miss rates.
    uint32_t target = base;
    if (em >= 0.42f || (post_prefill && eff_miss >= 0.35f) || (sudden_spike && rm >= 0.45f)) {
        target = base * 4u;  // 4x burst on severe cold spike (e.g. 72/round)
    } else if ((post_prefill && eff_miss >= 0.22f) || sudden_spike) {
        target = base * 3u;  // 3x burst on post-prefill cold warm-up or sudden topic switch (e.g. 54/round)
    } else if (eff_miss >= 0.30f) {
        target = (base * 4u) / 3u;  // mild 1.33x bump (e.g. 24/round, stays within overlap window)
    }
    return std::min<uint32_t>(target, max_burst);
}

uint32_t default_ple_cache_mb_for_host_ram(uint64_t total_host_ram_bytes) {
    return (total_host_ram_bytes >= PleCacheLayout::kHighRamThresholdBytes)
               ? PleCacheLayout::kHighRamDefaultMb
               : PleCacheLayout::kDefaultMb;
}


Qwen4Engine::~Qwen4Engine() { release(); }

void Qwen4Engine::release() {
    if (commit_stream_) {
        std::string ignore_err;
        (void) cuda_stream_sync(commit_stream_, ignore_err);
    }
    commit_pending_ = false;
    vision_.release();
    cpu_pool_.shutdown();
    blas_.release();
    deferred_active_slots_ = 0xFFFFFFFFu;
    if (ev_a_) { cuda_event_destroy(ev_a_); ev_a_ = nullptr; }
    if (ev_b_) { cuda_event_destroy(ev_b_); ev_b_ = nullptr; }
    if (ev_gpu_done_) { cuda_event_destroy(ev_gpu_done_); ev_gpu_done_ = nullptr; }
    if (ev_pre_h2d_) { cuda_event_destroy(ev_pre_h2d_); ev_pre_h2d_ = nullptr; }
    if (ev_combine_done_) { cuda_event_destroy(ev_combine_done_); ev_combine_done_ = nullptr; }
    if (ev_promo_wait_) { cuda_event_destroy(ev_promo_wait_); ev_promo_wait_ = nullptr; }
    if (ev_promo_batch_done_) { cuda_event_destroy(ev_promo_batch_done_); ev_promo_batch_done_ = nullptr; }
    if (ev_pcie_dma_done_) { cuda_event_destroy(ev_pcie_dma_done_); ev_pcie_dma_done_ = nullptr; }
    if (ev_commit_fork_) { cuda_event_destroy(ev_commit_fork_); ev_commit_fork_ = nullptr; }
    if (ev_commit_done_) { cuda_event_destroy(ev_commit_done_); ev_commit_done_ = nullptr; }
    if (ev_router_) { cuda_event_destroy(ev_router_); ev_router_ = nullptr; }
    for (auto& ps : promo_ring_) {
        if (ps.ev_wait) { cuda_event_destroy(ps.ev_wait); ps.ev_wait = nullptr; }
        if (ps.ev_done) { cuda_event_destroy(ps.ev_done); ps.ev_done = nullptr; }
        ps.active = false;
    }
    if (commit_stream_) { cuda_stream_destroy(commit_stream_); commit_stream_ = nullptr; }
    if (copy_stream_) { cuda_stream_destroy(copy_stream_); copy_stream_ = nullptr; }
    if (stream_) {
        cuda_stream_destroy(stream_);
        stream_ = nullptr;
    }
    if (h_pinned_block_) {
        cuda_free_pinned_small(h_pinned_block_);
        h_pinned_block_ = nullptr;
    }
    if (h_mega_pinned_) {
        cuda_free_pinned_small(h_mega_pinned_);
        h_mega_pinned_ = nullptr;
        h_mega_pinned_bytes_ = 0;
    }
    if (h_prefill_cpu_mixed_) {
        cuda_free_pinned_small(h_prefill_cpu_mixed_);
        h_prefill_cpu_mixed_ = nullptr;
    }
    if (h_prefill_cpu_out_) {
        cuda_free_pinned_small(h_prefill_cpu_out_);
        h_prefill_cpu_out_ = nullptr;
    }
    h_prefill_cpu_cap_toks_ = 0;
    for (auto& pm : kv_pages_) {
        if (pm.host_ptr) {
            cuda_free_pinned_small(pm.host_ptr);
            pm.host_ptr = nullptr;
        }
    }
    kv_pages_.clear();
    for (auto& pr : free_host_kv_pool_) {
        if (pr.first) cuda_free_pinned_small(pr.first);
    }
    free_host_kv_pool_.clear();
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = 0;
    radix_cache_.clear();
    disk_cache_.close();
    in_place_round_promos_.clear();
    d_decode_pcie_stage_ = nullptr;
    d_p_unique_slots_ = nullptr;
    runtime_vram_.release();
    vk_igpu_.release();
    w_ = nullptr;
    drafter_ = nullptr;
}

bool Qwen4Engine::init(Qwen4Weights* weights,
                       uint32_t max_ctx,
                       std::string& err,
                       DFlash2Drafter* drafter,
                       uint64_t vram_headroom_mib,
                       uint32_t ple_cache_mb,
                       bool q4_kv) {
    using S = Qwen4A3BShape;
    release();
    w_ = weights;
    drafter_ = (drafter && drafter->is_loaded()) ? drafter : nullptr;
    max_ctx_ = max_ctx;
    q4_kv_ = q4_kv || (w_ != nullptr && w_->q4_kv);

    if (!cuda_stream_create(stream_, err)) return false;
    if (!cuda_stream_create(copy_stream_, err)) return false;
    if (!cuda_stream_create(commit_stream_, err)) return false;
    if (!cuda_event_create(ev_router_, err)) return false;
    if (!cuda_event_create(ev_a_, err)) return false;
    if (!cuda_event_create(ev_b_, err)) return false;
    if (!cuda_event_create(ev_gpu_done_, err)) return false;
    if (!cuda_event_create(ev_pre_h2d_, err)) return false;
    if (!cuda_event_create(ev_combine_done_, err)) return false;
    if (!cuda_event_create(ev_promo_wait_, err)) return false;
    if (!cuda_event_create(ev_promo_batch_done_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_pcie_dma_done_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_commit_fork_, err)) return false;
    if (!cuda_event_create_disable_timing(ev_commit_done_, err)) return false;
    commit_pending_ = false;
    if (!blas_.init(stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (!cuda_event_create(ps.ev_wait, err)) return false;
        if (!cuda_event_create(ps.ev_done, err)) return false;
        ps.active = false;
    }
    const uint32_t hw_threads = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    uint32_t cpu_threads = 0u;  // 0 = auto physical-core default via discover_cpu_topology()
    if (const char* env_t = std::getenv("EXTENSA_CPU_THREADS")) {
        const int v = std::atoi(env_t);
        if (v >= 1) {
            cpu_threads = std::clamp(static_cast<uint32_t>(v), 1u, hw_threads);
        }
    }
    cpu_pool_.init(cpu_threads);

    // Compute exact runtime VRAM requirement (Stage 4 R2+R3+R4+R5: ~93.8 MiB @ 128K vs 151.0 MiB!).
    const uint64_t gdn_state_per_layer =
        static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * sizeof(float);
    const uint64_t gdn_hist_per_layer = static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float);
    const uint64_t idx_tail_per_layer = 3ull * S::kIdxHeadDim * sizeof(float);

    const uint64_t max_blocks = (static_cast<uint64_t>(max_ctx_) + S::kIdxCompressRatio - 1u) / S::kIdxCompressRatio + 2u;
    max_kv_pages_ = std::max<uint32_t>(1u, (max_ctx_ + kernels::QsaKvView::kPageTokens - 1u) / kernels::QsaKvView::kPageTokens);
    if (max_kv_pages_ > 480u) {
        err = "max_ctx exceeds elastic page table capacity (max 480K tokens)";
        return false;
    }

    const uint64_t gdn_state_total = S::kNumGdnLayers * align_up(gdn_state_per_layer, 256);
    const uint64_t idx_tail_total = S::kNumQsaLayers * align_up(idx_tail_per_layer, 256);
    const uint64_t small_state_total =
        S::kNumGdnLayers * align_up(gdn_hist_per_layer, 256) +
        align_up(ple_hist_bytes, 256) +
        idx_tail_total;
    const uint64_t total_state_bytes = gdn_state_total + small_state_total;
    const uint64_t idx_scores_bytes =
        align_up(static_cast<uint64_t>(kMaxLogitsRows) * (max_blocks + 1024u) * sizeof(float), 256);
    decode_pcie_min_cnt_ = 4u;
    if (const char* env_pm = std::getenv("EXTENSA_DECODE_PCIE_MIN_CNT"); env_pm && env_pm[0] != '\0') {
        const int v = std::atoi(env_pm);
        if (v >= 0 && v <= static_cast<int>(kMaxVerifyWindow)) {
            decode_pcie_min_cnt_ = static_cast<uint32_t>(v);
        }
    }
    const uint64_t pcie_stage_bytes = (drafter_ && decode_pcie_min_cnt_ > 0u)
        ? (align_up(static_cast<uint64_t>(kDecodePcieStageSlots) * S::kExpertSlotBytes, 256) + 6144u)
        : 0ull;
    // Stage 4 R4 + Stage 6A: Immutable conv/PLE verify replay allows V=16 without 46.6 MiB snapshot blowup,
    // and SAM V=9..16 uses fused argmax so d_logits_ stays capped at kMaxLogitsRows=8 rows!
    const uint64_t verify_extra_bytes = drafter_ ? (
        (kMaxVerifyWindow - 1u) * align_up(idx_tail_total, 256) +
        align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(kMaxVerifyWindow) * S::kHcStreamDim * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256) +
        2u * align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(kMaxLogitsRows) * S::kVocabSize * sizeof(float), 256) +
        pcie_stage_bytes +
        (512ull << 10)) : align_up(static_cast<uint64_t>(S::kVocabSize) * sizeof(float), 256);
    // Stage 4 R2+R3+R5: Exact scratch sizing (no permanent 32 MiB d_w_bf16_scratch_, B=16 d_b_* -> ~4.6 MiB used, 6.5 MiB cap)
    const uint64_t scratch_bytes = (6656ull << 10) + idx_scores_bytes + verify_extra_bytes;
    const uint64_t total_runtime = total_state_bytes + scratch_bytes;

    if (!runtime_vram_.init(total_runtime, err)) return false;

    // 1. Recurrent states: contiguous GDN states, then contiguous small states (conv_hist[0..29], ple_hist, idx_tail[0..9]).
    d_state_base_ = runtime_vram_.base();
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_state_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_state_per_layer, 256));
    }
    gdn_state_layer_stride_floats_ = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(d_gdn_state_[1] - d_gdn_state_[0])
        : (gdn_state_per_layer / sizeof(float));
    gdn_state_total_bytes_ = align_up(runtime_vram_.used(), 256);
    d_small_state_base_ = d_state_base_ + gdn_state_total_bytes_;
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_conv_hist_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_hist_per_layer, 256));
    }
    gdn_conv_layer_stride_floats_ = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(d_gdn_conv_hist_[1] - d_gdn_conv_hist_[0])
        : (gdn_hist_per_layer / sizeof(float));
    d_ple_hist_ = static_cast<float*>(runtime_vram_.alloc(ple_hist_bytes, 256));
    const uint64_t idx_tail_begin = align_up(runtime_vram_.used(), 256);
    d_idx_tail_base_ = d_state_base_ + idx_tail_begin;
    for (uint32_t i = 0; i < S::kNumQsaLayers; ++i) {
        d_idx_tail_[i] = static_cast<float*>(runtime_vram_.alloc(idx_tail_per_layer, 256));
        idx_tail_off_[i] = reinterpret_cast<uint8_t*>(d_idx_tail_[i]) - d_idx_tail_base_;
    }
    state_zero_bytes_ = align_up(runtime_vram_.used(), 256);
    small_state_bytes_ = state_zero_bytes_ - gdn_state_total_bytes_;
    idx_tail_total_bytes_ = state_zero_bytes_ - idx_tail_begin;

    // 1b. Phase 9A: Zero-extra-VRAM split-plane Q6_32 repack for bit-exact screened lm_head (before expert_cache_vram alloc!).
    //     Uses transient ~125 MiB scratch while free VRAM is ample, then frees immediately (0 bytes permanent overhead!).
    if (w_ != nullptr && w_->lm_head.blocks != nullptr && w_->lm_head.bf16_ref == nullptr &&
        ops::screened_lmhead_enabled() && !blas_.is_sm61()) {
        if (!ops::q6_repack_bitplane_inplace(w_->lm_head, stream_, err)) return false;
    }

    // 2. Stage 4 R1: Allocate Unified VRAM Expert Cache AFTER runtime_vram_ and blas_ are allocated!
    if (w_->expert_cache_vram.base() == nullptr && w_->pinned_experts.host_base() != nullptr) {
        uint64_t hm_mib = vram_headroom_mib;
        if (const char* env_hm = std::getenv("EXTENSA_VRAM_HEADROOM_MIB")) {
            const int v = std::atoi(env_hm);
            if (v >= 16 && v <= 1024) hm_mib = static_cast<uint64_t>(v);
        }
        if (!w_->allocate_expert_cache(max_ctx_, hm_mib << 20, err, q4_kv_)) return false;
    }

    // 2b. Elastic Demand-Paged QSA KV + Compressed FP8 VRAM-resident pooled-indexer page tables
    d_kv_page_ptrs_ = static_cast<uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(max_kv_pages_) * sizeof(uint8_t*), 256));
    d_idx_page_ptrs_ = static_cast<uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(max_kv_pages_) * sizeof(uint8_t*), 256));
    kv_pages_.assign(max_kv_pages_, KvPageMeta{});
    free_idx_vram_pool_.clear();
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = w_->expert_cache_slots;
    {
        // Universal multi-GPU hot VRAM KV cap:
        // - Surplus slots above kTotalExperts (e.g. 24-32 GB RTX 5090) give 100% free VRAM KV with 0 expert evictions.
        // - On 8-16 GB cards, allow ~10% of expert pool (~38K INT8 / ~66K INT4 on 8 GB) for hot VRAM KV
        //   (preserving 2K attention sinks + most recent tokens), spilling cold middle pages to mapped pinned RAM.
        const uint32_t slots_pp = kv_slots_per_page();
        const uint32_t surplus_pages = (w_->expert_cache_slots > S::kTotalExperts)
            ? ((w_->expert_cache_slots - S::kTotalExperts) / slots_pp)
            : 0u;
        const uint32_t borrow_cap_pages = std::max<uint32_t>(
            4u, (std::min<uint32_t>(w_->expert_cache_slots, S::kTotalExperts) / 10u) / slots_pp);
        vram_kv_page_cap_ = std::min<uint32_t>(max_kv_pages_, surplus_pages + borrow_cap_pages);
        if (const char* env_vp = std::getenv("EXTENSA_VRAM_KV_PAGES")) {
            const int v = std::atoi(env_vp);
            if (v >= 0) vram_kv_page_cap_ = std::min<uint32_t>(max_kv_pages_, static_cast<uint32_t>(v));
        }
    }

    // 3. Activation & logits scratch
    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(S::kHiddenSize * sizeof(uint16_t), 256));
    d_R_ = alloc_f32(S::kHcStreamDim);
    d_xn_ = alloc_f32(S::kHcStreamDim);
    d_hc_lo_ = alloc_f32(S::kHcLowRank);
    d_hc_gate_ = alloc_f32(S::kHcStreamDim);
    d_hc_inject_ = alloc_f32(S::kHcCount);
    d_mixed_ = alloc_f32(S::kHiddenSize);
    d_block_out_ = alloc_f32(S::kHiddenSize);

    d_ple_raw_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(S::kPleEmbedDim, 256));
    d_ple_emb_ = alloc_f32(S::kPleEmbedDim);
    d_ple_key_raw_ = alloc_f32(S::kHcStreamDim);
    d_ple_key_ = alloc_f32(S::kHcStreamDim);
    d_ple_val_ = alloc_f32(S::kHiddenSize);
    d_ple_query_ = alloc_f32(S::kHcStreamDim);
    d_ple_gated_ = alloc_f32(S::kHcStreamDim);
    d_ple_norm_ = alloc_f32(S::kHcStreamDim);

    d_gdn_qkv_in_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_qkv_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_z_ = alloc_f32(S::kGdnValDim);
    d_gdn_alpha_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_in_ = alloc_f32(S::kGdnValHeads);
    d_gdn_gate_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_ = alloc_f32(S::kGdnValHeads);
    d_gdn_attn_ = alloc_f32(S::kGdnValDim);
    d_gdn_out_ = alloc_f32(S::kGdnValDim);

    d_qsa_qfull_ = alloc_f32(S::kQsaQProjOut);
    d_qsa_k_ = alloc_f32(S::kQsaKvDim);
    d_qsa_v_ = alloc_f32(S::kQsaKvDim);
    d_qsa_q_ = alloc_f32(S::kQsaQDim);
    d_qsa_attn_ = alloc_f32(S::kQsaQDim);
    d_idx_qk_ = alloc_f32(S::kIdxProjOut);
    d_idx_scores_ = alloc_f32(static_cast<uint64_t>(kMaxLogitsRows) * (max_blocks + 1024u));
    d_idx_cells_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxVerifyWindow) * (S::kIdxBudget + 16u) * sizeof(int32_t), 256));

    d_router_logits_ = alloc_f32(S::kNumExperts);
    d_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(S::kTopK * sizeof(int32_t), 256));
    d_router_weights_ = alloc_f32(S::kTopK);
    d_shared_gate_ = alloc_f32(S::kSharedInter);
    d_shared_up_ = alloc_f32(S::kSharedInter);
    d_shared_inter_ = alloc_f32(S::kSharedInter);
    d_shared_out_ = alloc_f32(S::kHiddenSize);
    d_shared_gate_scalar_ = alloc_f32(4);
    d_moe_inter_ = alloc_f32(S::kTopK * S::kMoeInter);
    d_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(S::kTopK * sizeof(const uint8_t*), 256));
    d_hit_weights_ = alloc_f32(S::kTopK);
    d_cpu_moe_out_ = alloc_f32(S::kHiddenSize);
    d_miss_staging_ = nullptr;

    d_logits_ = alloc_f32(static_cast<uint64_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize);
    d_argmax_id_ = static_cast<int32_t*>(runtime_vram_.alloc(sizeof(int32_t), 256));

    // Grouped GPU MoE scratch (B <= 16, topk=8 -> max 128 pairs).
    // Pack all 5 metadata arrays contiguously (6,144 B) + Stage 5B device expert map (40 KB) & hit count!
    d_b_moe_inter_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * S::kMoeInter);
    auto* d_g_meta = static_cast<uint8_t*>(runtime_vram_.alloc(6144u, 256));
    d_g_unique_slots_ = reinterpret_cast<const uint8_t**>(d_g_meta);
    d_g_unique_off_ = reinterpret_cast<uint32_t*>(d_g_meta + 2048u);
    d_g_unique_cnt_ = reinterpret_cast<uint32_t*>(d_g_meta + 3072u);
    d_g_pair_tok_ = reinterpret_cast<uint32_t*>(d_g_meta + 4096u);
    d_g_pair_w_ = reinterpret_cast<float*>(d_g_meta + 5120u);
    d_expert_to_slot_ = static_cast<int32_t*>(runtime_vram_.alloc(S::kTotalExperts * sizeof(int32_t), 256));
    d_num_unique_hits_ = static_cast<uint32_t*>(runtime_vram_.alloc(sizeof(uint32_t), 256));
    device_expert_map_dirty_ = true;

    // DFlash2 verify rollback buffers (Stage 4 R4: immutable GDN state + immutable conv_hist + immutable ple_hist!)
    if (drafter_) {
        idx_tail_snap_stride_bytes_ = (idx_tail_total_bytes_ + 255ull) & ~255ull;
        auto* idx_snap_base = static_cast<uint8_t*>(
            runtime_vram_.alloc(idx_tail_snap_stride_bytes_ * (kMaxVerifyWindow - 1u), 256));
        for (uint32_t t = 0; t < kMaxVerifyWindow - 1u; ++t) {
            d_verify_idx_tail_snaps_[t] = idx_snap_base + static_cast<size_t>(t) * idx_tail_snap_stride_bytes_;
        }
        d_verify_gdn_conv_in_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim);
        d_verify_ple_norm_ = alloc_f32(static_cast<uint64_t>(kMaxVerifyWindow) * S::kHcStreamDim);
        d_verify_gdn_qkv_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim);
        d_verify_gdn_gate_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_gdn_beta_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_qsa_idx_k_ = alloc_f32(static_cast<uint64_t>(S::kNumQsaLayers) * kMaxVerifyWindow * S::kIdxHeadDim);
        d_verify_argmax_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxVerifyWindow * sizeof(int32_t), 256));
        d_verify_res_ = static_cast<kernels::VerifyAcceptResult*>(runtime_vram_.alloc(sizeof(kernels::VerifyAcceptResult), 256));
        d_verify_draft_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxDraftRows * sizeof(int32_t), 256));
        d_pen_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(16384ull * sizeof(int32_t), 256));
        d_pen_counts_ = static_cast<uint32_t*>(runtime_vram_.alloc(16384ull * sizeof(uint32_t), 256));
        if (decode_pcie_min_cnt_ > 0u) {
            d_decode_pcie_stage_ = static_cast<uint8_t*>(
                runtime_vram_.alloc(static_cast<uint64_t>(kDecodePcieStageSlots) * S::kExpertSlotBytes, 256));
            auto* d_p_meta = static_cast<uint8_t*>(runtime_vram_.alloc(6144u, 256));
            d_p_unique_slots_ = reinterpret_cast<const uint8_t**>(d_p_meta);
            d_p_unique_off_ = reinterpret_cast<uint32_t*>(d_p_meta + 2048u);
            d_p_unique_cnt_ = reinterpret_cast<uint32_t*>(d_p_meta + 3072u);
            d_p_pair_tok_ = reinterpret_cast<uint32_t*>(d_p_meta + 4096u);
            d_p_pair_w_ = reinterpret_cast<float*>(d_p_meta + 5120u);
        } else {
            d_decode_pcie_stage_ = nullptr;
            d_p_unique_slots_ = nullptr;
            d_p_unique_off_ = nullptr;
            d_p_unique_cnt_ = nullptr;
            d_p_pair_tok_ = nullptr;
            d_p_pair_w_ = nullptr;
        }
    } else {
        idx_tail_snap_stride_bytes_ = 0;
        d_verify_idx_tail_snaps_.fill(nullptr);
        d_verify_gdn_conv_in_ = nullptr;
        d_verify_ple_norm_ = nullptr;
        d_verify_gdn_qkv_ = nullptr;
        d_verify_gdn_gate_ = nullptr;
        d_verify_gdn_beta_ = nullptr;
        d_verify_qsa_idx_k_ = nullptr;
        d_verify_argmax_ids_ = nullptr;
        d_verify_res_ = nullptr;
        d_verify_draft_ids_ = nullptr;
        d_pen_ids_ = nullptr;
        d_pen_counts_ = nullptr;
        d_decode_pcie_stage_ = nullptr;
        d_p_unique_slots_ = nullptr;
        d_p_unique_off_ = nullptr;
        d_p_unique_cnt_ = nullptr;
        d_p_pair_tok_ = nullptr;
        d_p_pair_w_ = nullptr;
    }

    // Batched chunk/verify scratch (Stage 4 R2+R5: NO permanent 32 MiB d_w_bf16_scratch_; B=16 activations!)
    d_x_bf16_scratch_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim * 2u, 256));
    d_b_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize * 2u, 256));
    d_b_ple_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kPleEmbedDim, 256));
    d_b_R_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_xn_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_lo_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcLowRank);
    d_b_hc_gate_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_inject_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcCount);
    d_b_mixed_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    d_b_block_out_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    // Keep >= 1 MiB for gemv_q6_lmhead_argmax_batch (970 KB) and topk_batch_f32 (256 KB)!
    d_b_tmp8192_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim, 262144ull));
    d_b_tmp4096_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValDim);
    d_b_tmp2048_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    // Keep >= 16,384 floats (64 KB) each for GPU repetition penalty scratch!
    d_b_tmp512_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kIdxProjOut, 16384ull));
    d_b_tmp512_b_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kQsaKvDim, 16384ull));
    d_b_tmp512_c_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kSharedInter, 16384ull));
    d_b_small_a_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kNumExperts);
    d_b_small_b_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValHeads);
    d_b_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(int32_t), 256));
    d_b_router_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);
    d_b_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(const uint8_t*), 256));
    d_b_hit_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);
    if (!d_b_hit_weights_) {
        err = "runtime_vram_ arena exhausted during init (used=" + std::to_string(runtime_vram_.used()) +
              ", cap=" + std::to_string(runtime_vram_.capacity()) + ")";
        return false;
    }

    // 4. Small pinned host block (decode + B=32 batch buffers + 4-slot async LRFU promo ring = ~7.8 MiB)
    const uint64_t pinned_total = (1ull << 20) + kPromoRing * S::kExpertSlotBytes;
    if (!cuda_alloc_pinned_small(h_pinned_block_, pinned_total, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_block_);
    h_router_ids_ = reinterpret_cast<int32_t*>(hb);
    h_router_weights_ = reinterpret_cast<float*>(hb + 256);
    h_argmax_id_ = reinterpret_cast<int32_t*>(hb + 512);
    h_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 768);
    h_hit_weights_ = reinterpret_cast<float*>(hb + 1024);
    h_ple_fp8_ = hb + 2048;
    h_mixed_ = reinterpret_cast<float*>(hb + 4096);
    h_cpu_moe_out_ = reinterpret_cast<float*>(hb + 4096 + S::kHiddenSize * 4u);

    h_b_ids_ = reinterpret_cast<int32_t*>(hb + 32768);
    h_b_weights_ = reinterpret_cast<float*>(hb + 36864);
    h_b_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 40960);
    h_b_hit_weights_ = reinterpret_cast<float*>(hb + 45056);
    // Contiguous 6,144 B layout matching d_g_meta (1 single H2D copy per layer!)
    h_g_unique_slots_ = reinterpret_cast<const uint8_t**>(hb + 49152);                  // +0    (2048 B)
    h_g_unique_off_ = reinterpret_cast<uint32_t*>(hb + 51200);                          // +2048 (1024 B)
    h_g_unique_cnt_ = reinterpret_cast<uint32_t*>(hb + 52224);                          // +3072 (1024 B)
    h_g_pair_tok_ = reinterpret_cast<uint32_t*>(hb + 53248);                            // +4096 (1024 B)
    h_g_pair_w_ = reinterpret_cast<float*>(hb + 54272);                                 // +5120 (1024 B)
    h_verify_res_ = reinterpret_cast<kernels::VerifyAcceptResult*>(hb + 61184);          // 256 B
    h_verify_argmax_ids_ = reinterpret_cast<int32_t*>(hb + 61440);                      // 64 B
    h_verify_draft_ids_ = reinterpret_cast<int32_t*>(hb + 61568);                       // 64 B
    h_kv_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 61696);                          // up to 480 page ptrs (3840 B)
    h_b_ple_fp8_ = hb + 65536;                                                          // 32 KB (16 * 2048)
    h_idx_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 102400);                        // up to 480 idx ptrs (3840 B)
    h_b_emb_ = reinterpret_cast<uint16_t*>(hb + 131072);                                // 128 KB
    h_b_mixed_ = reinterpret_cast<float*>(hb + 262144);                                 // 256 KB
    h_b_cpu_out_ = reinterpret_cast<float*>(hb + 524288);                               // 256 KB
    // Contiguous 6,144 B Phase 4 PCIe-split metadata block (inside free [786432..1048576) region!)
    h_p_unique_slots_ = reinterpret_cast<const uint8_t**>(hb + 786432);                 // +0    (2048 B)
    h_p_unique_off_ = reinterpret_cast<uint32_t*>(hb + 788480);                         // +2048 (1024 B)
    h_p_unique_cnt_ = reinterpret_cast<uint32_t*>(hb + 789504);                         // +3072 (1024 B)
    h_p_pair_tok_ = reinterpret_cast<uint32_t*>(hb + 790528);                           // +4096 (1024 B)
    h_p_pair_w_ = reinterpret_cast<float*>(hb + 791552);                                // +5120 (1024 B)

    h_promo_bounce_ = hb + (1ull << 20);
    for (uint32_t p = 0; p < kPromoRing; ++p) {
        promo_ring_[p].h_bounce = h_promo_bounce_ + static_cast<uint64_t>(p) * S::kExpertSlotBytes;
    }

    // 5. Initialize VRAM expert cache (Stage 4 C1+C5+C6: indexed binary min-heap + idle-DDR5 burst, no dead slot_ref_bit_)
    expert_to_slot_.assign(S::kTotalExperts, -1);
    slot_to_expert_.assign(w_->expert_cache_slots, -1);
    miss_seen_bit_.assign(S::kTotalExperts, 0);
    expert_lrfu_.assign(S::kTotalExperts, 0.0f);
    expert_session_hits_.assign(S::kTotalExperts, 0.0);
    lrfu_inv_decay_ = 1.0;
    lrfu_step_counter_ = 0;
    free_slot_cursor_ = 0;
    rounds_since_prefill_ = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    spec_conf_thresh_ = 0.18f;
    spec_conf_override_ = false;
    if (const char* env_sc = std::getenv("EXTENSA_SPEC_CONF"); env_sc && env_sc[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(env_sc, &end);
        if (end != env_sc && std::isfinite(v)) {
            spec_conf_thresh_ = std::clamp(v, 0.0f, 0.99f);
            spec_conf_override_ = true;
        }
    }
    promo_max_burst_ = 72u;
    if (const char* env_pb = std::getenv("EXTENSA_PROMO_BURST"); env_pb && env_pb[0] != '\0') {
        const int v = std::atoi(env_pb);
        if (v >= 0 && v <= 256) promo_max_burst_ = static_cast<uint32_t>(v);
    }
    slot_heap_pos_.assign(w_->expert_cache_slots, -1);
    heap_slot_.clear();
    heap_slot_.reserve(w_->expert_cache_slots);
    promo_queue_.clear();
    promo_queue_.reserve(160);
    promo_queued_bit_.assign(S::kTotalExperts, 0);
    pending_round_promos_.clear();
    in_place_round_promos_.clear();
    in_place_round_promos_.reserve(64);

    if (w_->expert_cache_slots >= S::kTotalExperts && w_->pinned_experts.host_base() != nullptr) {
        const uint64_t total_exp_bytes = static_cast<uint64_t>(S::kTotalExperts) * S::kExpertSlotBytes;
        if (w_->pinned_experts.is_file_backed()) {
            // Chunked readahead + upload so a 24+ GB GPU + 16 GB RAM host avoids 4 KiB MADV_RANDOM faults.
            const uint64_t chunk_bytes = 32ull * S::kExpertSlotBytes;
            for (uint64_t off = 0; off < total_exp_bytes; off += chunk_bytes) {
                const uint64_t cur = std::min(chunk_bytes, total_exp_bytes - off);
                w_->pinned_experts.advise_willneed(off, cur);
                if (off + cur < total_exp_bytes) {
                    w_->pinned_experts.advise_willneed(off + cur, std::min(chunk_bytes, total_exp_bytes - (off + cur)));
                }
                if (!cuda_copy_h2d(w_->expert_cache_vram.base() + off, w_->pinned_experts.host_base() + off, cur, err)) {
                    return false;
                }
            }
        } else if (!w_->pinned_experts.copy_h2d(w_->expert_cache_vram.base(), 0ull, total_exp_bytes, err)) {
            return false;
        }
        for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
            expert_to_slot_[gid] = static_cast<int32_t>(gid);
            slot_to_expert_[gid] = static_cast<int32_t>(gid);
        }
        free_slot_cursor_ = S::kTotalExperts;
        heap_rebuild();
    }

    // 5b. Initialize Stage 6A Zero-VRAM O(1) Online Suffix Automaton (SAM)
    ngram_clear();

    // 5c. Opt-in zero-copy Vulkan iGPU co-processor (EXTENSA_IGPU=1) sharing pinned_experts DDR5.
    //     Default OFF: on Arrow Lake 255H + 2 MiB THP, Stage 5 14-core AVX-VNNI runs ~178 us/layer
    //     vs Vulkan's ~158 us submit RTT + shared package TDP + 16.88 GiB iGPU TLB walk; kept opt-in
    //     for low-CPU-load mode (EXTENSA_IGPU=1 EXTENSA_IGPU_FRAC=1.0) and larger unified iGPUs (e.g. Strix Halo).
    igpu_enabled_ = false;
    igpu_min_u_ = 8u;
    igpu_frac_ = 0.45f;
    {
        bool want_igpu = false;
        if (const char* env_ig = std::getenv("EXTENSA_IGPU")) {
            want_igpu = (std::atoi(env_ig) != 0);
        }
        if (const char* env_mu = std::getenv("EXTENSA_IGPU_MIN_U")) {
            const int v = std::atoi(env_mu);
            if (v >= 2 && v <= 64) igpu_min_u_ = static_cast<uint32_t>(v);
        }
        if (const char* env_fr = std::getenv("EXTENSA_IGPU_FRAC")) {
            const float f = static_cast<float>(std::atof(env_fr));
            if (f > 0.05f && f <= 1.0f) igpu_frac_ = f;
        }
        // VK_EXT_external_memory_host imports anonymous host RAM; a file-backed expert store cannot be imported.
        if (want_igpu && w_->pinned_experts.is_file_backed()) {
            std::fprintf(stderr, "[extensa] iGPU MoE co-processor disabled: not supported with --expert-store mmap\n");
            want_igpu = false;
        }
        if (want_igpu && w_->pinned_experts.host_base() != nullptr && w_->expert_cache_slots < S::kTotalExperts) {
            std::string igpu_info;
            if (vk_igpu_.init(w_->pinned_experts.host_base(), w_->pinned_experts.capacity(), igpu_info)) {
                igpu_enabled_ = true;
                std::fprintf(stderr, "[extensa] iGPU MoE co-processor: %s (min_u=%u, frac=%.2f)\n",
                             igpu_info.c_str(), igpu_min_u_, igpu_frac_);
            }
        }
    }

    // 6. Initialize direct-mapped in-RAM PLE row cache (64 MiB default on >= 24 GiB RAM, else 8 MiB; 1..256 MiB power-of-2)
    uint32_t req_ple_mb = ple_cache_mb;
    if (req_ple_mb == 0u) {
        uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
        compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
        req_ple_mb = default_ple_cache_mb_for_host_ram(mem_tot);
        if (const char* env_ple = std::getenv("EXTENSA_PLE_CACHE_MB"); env_ple && env_ple[0] != '\0') {
            char* end = nullptr;
            const unsigned long v = std::strtoul(env_ple, &end, 10);
            if (end != env_ple && *end == '\0' && v >= 1ul) {
                req_ple_mb = static_cast<uint32_t>(std::min<unsigned long>(v, PleCacheLayout::kMaxMb));
            }
        }
    }
    ple_cache_layout_ = compute_ple_cache_layout(req_ple_mb);
    ple_cache_tags_.assign(ple_cache_layout_.entries, UINT64_MAX);
    ple_cache_data_.resize(static_cast<size_t>(ple_cache_layout_.entries) * S::kPleRowDim);

    // 7. Initialize Vision config metadata (0 VRAM / 0 weight RAM until first image is processed)
    if (!w_->model_dir.empty()) {
        std::string verr;
        if (!vision_.init(w_->model_dir, verr)) {
            std::fprintf(stderr, "[extensa] vision config warning: %s\n", verr.c_str());
        }
    }

    return reset(err);
}

bool Qwen4Engine::wait_commit_on_stream(std::string& err) {
    if (!commit_pending_) return true;
    if (!cuda_stream_wait_event(stream_, ev_commit_done_, err)) return false;
    commit_pending_ = false;
    return true;
}

bool Qwen4Engine::sync_commit_stream(std::string& err) {
    if (!commit_stream_) {
        commit_pending_ = false;
        return true;
    }
    if (!cuda_stream_sync(commit_stream_, err)) return false;
    commit_pending_ = false;
    return true;
}

bool Qwen4Engine::ensure_kv_pages(uint32_t needed_tokens, std::string& err) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint32_t needed_pages = std::max<uint32_t>(1u, (needed_tokens + KV::kPageTokens - 1u) / KV::kPageTokens);
    if (needed_pages <= allocated_kv_pages_) return true;
    if (needed_pages > max_kv_pages_) {
        err = "KV page request exceeds max_ctx";
        return false;
    }

    // Drain any in-flight overlapped state commit & LRFU promotions before mutating KV pages or tail expert slots!
    if (!sync_commit_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }

    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint32_t slots_per_page = kv_slots_per_page();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const uint64_t idx_page_bytes = kv_idx_page_bytes();
    const uint32_t idx_pages_per_chunk = kv_idx_pages_per_chunk();
    const uint32_t idx_slots_per_chunk = kv_idx_slots_per_chunk();

    // Demand-paged compact VRAM pooled-indexer page allocator (1 slot -> 5 x 0.32 MiB FP8 idx pages!).
    // Only carves VRAM when a cold KV page spills past vram_kv_page_cap_, keeping 100% of indexer scans in GDDR7!
    auto alloc_vram_idx_page = [&]() -> uint8_t* {
        if (!free_idx_vram_pool_.empty()) {
            uint8_t* ptr = free_idx_vram_pool_.back();
            free_idx_vram_pool_.pop_back();
            return ptr;
        }
        const uint32_t min_keep = (w_->expert_cache_slots >= 2600u) ? 2400u : 64u;
        if (active_expert_slots_ < min_keep + idx_slots_per_chunk) return nullptr;
        const uint32_t new_active = active_expert_slots_ - idx_slots_per_chunk;
        for (uint32_t s = new_active; s < active_expert_slots_; ++s) {
            heap_remove(s);
            const int32_t old_gid = slot_to_expert_[s];
            if (old_gid >= 0) {
                expert_to_slot_[old_gid] = -1;
                slot_to_expert_[s] = -1;
                device_expert_map_dirty_ = true;
            }
        }
        active_expert_slots_ = new_active;
        if (free_slot_cursor_ > active_expert_slots_) free_slot_cursor_ = active_expert_slots_;
        uint8_t* chunk_base = cache_base + static_cast<uint64_t>(new_active) * S::kExpertSlotBytes;
        for (uint32_t k = idx_pages_per_chunk - 1u; k >= 1u; --k) {
            free_idx_vram_pool_.push_back(chunk_base + static_cast<uint64_t>(k) * idx_page_bytes);
        }
        return chunk_base;
    };

    while (allocated_kv_pages_ < needed_pages) {
        const uint32_t p = allocated_kv_pages_;
        if (vram_kv_pages_ < vram_kv_page_cap_ && active_expert_slots_ >= slots_per_page + 16u) {
            const uint32_t new_active = active_expert_slots_ - slots_per_page;
            for (uint32_t s = new_active; s < active_expert_slots_; ++s) {
                heap_remove(s);
                const int32_t old_gid = slot_to_expert_[s];
                if (old_gid >= 0) {
                    expert_to_slot_[old_gid] = -1;
                    slot_to_expert_[s] = -1;
                    device_expert_map_dirty_ = true;
                }
            }
            active_expert_slots_ = new_active;
            if (free_slot_cursor_ > active_expert_slots_) free_slot_cursor_ = active_expert_slots_;

            uint8_t* dev_p = cache_base + static_cast<uint64_t>(new_active) * S::kExpertSlotBytes;
            kv_pages_[p] = KvPageMeta{true, vram_kv_pages_, nullptr, dev_p, nullptr};
            ++vram_kv_pages_;
            h_kv_page_ptrs_[p] = dev_p;
            h_idx_page_ptrs_[p] = nullptr;
        } else {
            // Sliding hot VRAM KV window: spill the oldest non-sink VRAM page (preserving pages 0..1 = first 2K
            // attention sinks + most recent tokens in GDDR7!) to GPU-mapped pinned host RAM and reuse its VRAM slab,
            // while keeping its ~0.32 MiB compressed FP8 pooled QSA indexer keys resident in GDDR7 VRAM!
            int32_t cold = -1;
            const uint32_t start_idx = (vram_kv_page_cap_ > 2u) ? 2u : 0u;
            for (uint32_t i = start_idx; i < allocated_kv_pages_; ++i) {
                if (kv_pages_[i].in_vram) {
                    cold = static_cast<int32_t>(i);
                    break;
                }
            }

            void* host_p = nullptr;
            uint8_t* host_dev_p = nullptr;
            if (!free_host_kv_pool_.empty()) {
                host_p = free_host_kv_pool_.back().first;
                host_dev_p = free_host_kv_pool_.back().second;
                free_host_kv_pool_.pop_back();
            } else {
                void* dp = nullptr;
                if (!cuda_alloc_pinned_mapped(host_p, dp, page_bytes, err)) return false;
                host_dev_p = static_cast<uint8_t*>(dp);
            }

            if (cold >= 0) {
                if (!cuda_stream_sync(stream_, err)) {
                    free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                    return false;
                }
                uint8_t* idx_vp = alloc_vram_idx_page();
                if (idx_vp != nullptr) {
                    for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                        const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                 static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                        uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * idx_layer_stride;
                        if (!cuda_copy_d2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                            free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                            return false;
                        }
                    }
                }
                if (!cuda_copy_d2h_async(host_p, kv_pages_[cold].dev_ptr, page_bytes, stream_, err) ||
                    !cuda_stream_sync(stream_, err)) {
                    free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                    return false;
                }
                uint8_t* reused_vram = kv_pages_[cold].dev_ptr;
                const uint32_t reused_slab = kv_pages_[cold].vram_slab;
                kv_pages_[cold] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp};
                h_kv_page_ptrs_[cold] = host_dev_p;
                h_idx_page_ptrs_[cold] = idx_vp;
                kv_pages_[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr};
                h_kv_page_ptrs_[p] = reused_vram;
                h_idx_page_ptrs_[p] = nullptr;
            } else {
                uint8_t* idx_vp = alloc_vram_idx_page();
                kv_pages_[p] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp};
                h_kv_page_ptrs_[p] = host_dev_p;
                h_idx_page_ptrs_[p] = idx_vp;
            }
        }
        ++allocated_kv_pages_;
    }

    if (!cuda_copy_h2d_async(d_idx_page_ptrs_, h_idx_page_ptrs_,
                             static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err)) {
        return false;
    }
    return cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                               static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err);
}

bool Qwen4Engine::release_kv_pages(std::string& err) {
    if (allocated_kv_pages_ == 0u) return true;
    if (!sync_commit_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;
    for (uint32_t i = 0; i < allocated_kv_pages_; ++i) {
        if (kv_pages_[i].host_ptr) {
            free_host_kv_pool_.emplace_back(kv_pages_[i].host_ptr, kv_pages_[i].dev_ptr);
        }
        kv_pages_[i] = KvPageMeta{};
        h_kv_page_ptrs_[i] = nullptr;
        h_idx_page_ptrs_[i] = nullptr;
    }
    free_idx_vram_pool_.clear();
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = w_->expert_cache_slots;
    device_expert_map_dirty_ = true;
    heap_rebuild();
    return true;
}

int32_t Qwen4Engine::sam_find_edge(int32_t state, int32_t tok) const {
    const auto& st = sam_nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok) return st.v0;
    if (st.k1 == tok) return st.v1;
    if (st.overflow >= 0) {
        for (const auto& kv : sam_overflow_[static_cast<size_t>(st.overflow)]) {
            if (kv.first == tok) return kv.second;
        }
    }
    return -1;
}

void Qwen4Engine::sam_set_edge(int32_t state, int32_t tok, int32_t dst) {
    auto& st = sam_nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok || st.k0 < 0) {
        st.k0 = tok;
        st.v0 = dst;
        return;
    }
    if (st.k1 == tok || st.k1 < 0) {
        st.k1 = tok;
        st.v1 = dst;
        return;
    }
    if (st.overflow < 0) {
        st.overflow = static_cast<int32_t>(sam_overflow_.size());
        sam_overflow_.emplace_back();
    }
    auto& ov = sam_overflow_[static_cast<size_t>(st.overflow)];
    for (auto& kv : ov) {
        if (kv.first == tok) {
            kv.second = dst;
            return;
        }
    }
    ov.emplace_back(tok, dst);
}

void Qwen4Engine::sam_extend(int32_t tok, int32_t pos) {
    const int32_t cur = static_cast<int32_t>(sam_nodes_.size());
    sam_nodes_.emplace_back();
    sam_nodes_[static_cast<size_t>(cur)].len = sam_nodes_[static_cast<size_t>(sam_last_)].len + 1;
    sam_nodes_[static_cast<size_t>(cur)].last_pos = pos;

    int32_t p = sam_last_;
    while (p >= 0 && sam_find_edge(p, tok) < 0) {
        sam_set_edge(p, tok, cur);
        p = sam_nodes_[static_cast<size_t>(p)].link;
    }
    if (p < 0) {
        sam_nodes_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = sam_find_edge(p, tok);
        if (sam_nodes_[static_cast<size_t>(p)].len + 1 == sam_nodes_[static_cast<size_t>(q)].len) {
            sam_nodes_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = static_cast<int32_t>(sam_nodes_.size());
            SamState cl = sam_nodes_[static_cast<size_t>(q)];
            cl.len = sam_nodes_[static_cast<size_t>(p)].len + 1;
            if (cl.overflow >= 0) {
                const int32_t new_ov = static_cast<int32_t>(sam_overflow_.size());
                sam_overflow_.push_back(sam_overflow_[static_cast<size_t>(cl.overflow)]);
                cl.overflow = new_ov;
            }
            sam_nodes_.push_back(cl);
            while (p >= 0 && sam_find_edge(p, tok) == q) {
                sam_set_edge(p, tok, clone);
                p = sam_nodes_[static_cast<size_t>(p)].link;
            }
            sam_nodes_[static_cast<size_t>(q)].link = clone;
            sam_nodes_[static_cast<size_t>(cur)].link = clone;
        }
    }
    // Propagate most-recent occurrence `pos` up the top 16 suffix links (O(1) bounded) so recency stays fresh!
    int32_t up = sam_nodes_[static_cast<size_t>(cur)].link;
    for (int hop = 0; hop < 16 && up > 0; ++hop) {
        auto& ust = sam_nodes_[static_cast<size_t>(up)];
        if (ust.last_pos == pos) break;
        ust.last_pos = pos;
        up = ust.link;
    }
    sam_last_ = cur;
}

bool Qwen4Engine::sam_query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (sam_nodes_.size() <= 1u) return false;
    int32_t q = sam_last_;
    while (q >= 0) {
        const int32_t nxt = sam_find_edge(q, anchor_tok);
        if (nxt >= 0) {
            const auto& ns = sam_nodes_[static_cast<size_t>(nxt)];
            out_match_pos = ns.last_pos;
            out_match_len = static_cast<uint32_t>(sam_nodes_[static_cast<size_t>(q)].len + 1);
            return (out_match_pos >= 0 && out_match_len > 0u);
        }
        q = sam_nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

bool Qwen4Engine::sam_query_suffix_after(int32_t anchor_tok, int32_t next_tok,
                                         int32_t& out_match_pos, uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (sam_nodes_.size() <= 1u) return false;
    int32_t q = sam_last_;
    while (q >= 0) {
        const int32_t nxt = sam_find_edge(q, anchor_tok);
        if (nxt >= 0) {
            int32_t u = nxt;
            while (u >= 0) {
                const int32_t nxt2 = sam_find_edge(u, next_tok);
                if (nxt2 >= 0) {
                    const auto& ns = sam_nodes_[static_cast<size_t>(nxt2)];
                    out_match_pos = ns.last_pos;
                    out_match_len = static_cast<uint32_t>(sam_nodes_[static_cast<size_t>(u)].len + 1);
                    return (out_match_pos >= 0 && out_match_len >= 2u);
                }
                u = sam_nodes_[static_cast<size_t>(u)].link;
            }
            return false;
        }
        q = sam_nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

void Qwen4Engine::ngram_clear() {
    sam_nodes_.clear();
    sam_overflow_.clear();
    sam_nodes_.emplace_back();  // root state 0: link=-1, len=0
    sam_last_ = 0;
}

void Qwen4Engine::ngram_index_range(size_t begin_idx, size_t end_idx) {
    if (sam_nodes_.empty()) ngram_clear();
    const size_t n = std::min(end_idx, history_tokens_.size());
    for (size_t i = begin_idx; i < n; ++i) {
        sam_extend(history_tokens_[i], static_cast<int32_t>(i));
    }
}

void Qwen4Engine::ngram_rebuild() {
    ngram_clear();
    sam_nodes_.reserve(history_tokens_.size() * 2u + 16u);
    ngram_index_range(0u, history_tokens_.size());
}

bool Qwen4Engine::reset(std::string& err) {
    if (!sync_commit_stream(err)) return false;
    if (!flush_deferred_borrowed_slots(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    pos_ = 0;
    rope_delta_ = 0;
    has_multimodal_history_ = false;
    prev_tok1_ = -1;
    prev_tok2_ = -1;
    draft_oov_rej_ = 0;
    draft_oov_rounds_ = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    stoch_beta_ema_[0].fill(0.0f);
    stoch_beta_ema_[1].fill(0.0f);
    stoch_beta_low_ = 0.45f;
    stoch_beta_high_ = 0.45f;
    history_tokens_.clear();
    ngram_clear();
    if (!release_kv_pages(err)) return false;
    if (!cuda_memset_zero_async(d_state_base_, state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->reset(stream_, err)) return false;
    }
    return cuda_stream_sync(stream_, err);
}


bool Qwen4Engine::copy_logits_to_host(std::vector<float>& out_logits, std::string& err) {
    out_logits.resize(Qwen4A3BShape::kVocabSize);
    if (!cuda_copy_d2h_async(out_logits.data(), d_logits_, out_logits.size() * sizeof(float), stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::sample_next(const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens,
                              int32_t& out_token,
                              std::string& err,
                              const server::JsonGrammarRunner* grammar,
                              server::ToolChoiceRunner* tool_choice) {
    using S = Qwen4A3BShape;
    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    if (grammar_active && grammar->is_complete()) {
        out_token = S::kEosTokenId;
        return true;
    }
    if (tc_active) {
        const auto forced = tool_choice->forced_draft_tokens(1u);
        if (!forced.empty()) {
            out_token = forced[0];
            ++stats_.grammar_forced_tokens;
            tool_choice->add_forced_tokens_emitted(1u);
            return true;
        }
    }
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    bool gpu_rep_pen_applied = false;
    if (has_rep_pen) {
        std::vector<int32_t> sorted_rec;
        sorted_rec.reserve(recent_tokens.size());
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) sorted_rec.push_back(t);
        }
        std::sort(sorted_rec.begin(), sorted_rec.end());
        std::vector<int32_t> pen_ids;
        std::vector<uint32_t> pen_counts;
        pen_ids.reserve(sorted_rec.size());
        pen_counts.reserve(sorted_rec.size());
        for (size_t i = 0; i < sorted_rec.size();) {
            const int32_t tok = sorted_rec[i];
            uint32_t cnt = 1u;
            while (i + cnt < sorted_rec.size() && sorted_rec[i + cnt] == tok) ++cnt;
            pen_ids.push_back(tok);
            pen_counts.push_back(cnt);
            i += cnt;
        }
        constexpr size_t kMaxGpuPenUnique = static_cast<size_t>(kMaxPrefillBatch) * S::kQsaKvDim;  // 16,384
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp512_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp512_b_);
                if (!cuda_copy_h2d_async(d_pen_ids, pen_ids.data(), pen_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_h2d_async(d_pen_cnt, pen_counts.data(), pen_counts.size() * sizeof(uint32_t), stream_, err))
                    return false;
                if (!kernels::apply_repetition_penalty_batch(
                        d_logits_, 1u, S::kVocabSize, d_pen_ids, d_pen_cnt, static_cast<uint32_t>(pen_ids.size()),
                        nullptr, 0u, params.repetition_penalty, stream_, err)) {
                    return false;
                }
            }
            gpu_rep_pen_applied = true;
        }
    }

    if (grammar_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), stream_, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (grammar->is_token_allowed(grammar->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = grammar->select_best_allowed_full_vocab(h_logits_.data(), S::kVocabSize);
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (tc_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), stream_, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (tool_choice->is_token_allowed(tool_choice->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = tool_choice->select_best_allowed_full_vocab_state(
                tool_choice->state(), h_logits_.data(), S::kVocabSize);
            if (out_token < 0) out_token = S::kEosTokenId;
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (params.temperature <= 0.0f && (!has_rep_pen || gpu_rep_pen_applied)) {
        if (!kernels::argmax_batch_f32(d_logits_, 1u, S::kVocabSize, d_b_tmp8192_, d_argmax_id_, stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        out_token = *h_argmax_id_;
        return true;
    }

    const uint32_t k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                           ? static_cast<uint32_t>(params.top_k)
                           : 64u;
    std::vector<std::pair<float, int32_t>> top;
    if (params.temperature > 0.0f && (!has_rep_pen || gpu_rep_pen_applied) && k <= 64u) {
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + k;
        if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, k, d_b_tmp8192_, d_tk_ids, d_tk_vals, stream_, err))
            return false;
        std::vector<int32_t> h_ids(k);
        std::vector<float> h_vals(k);
        if (!cuda_copy_d2h_async(h_ids.data(), d_tk_ids, k * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_vals.data(), d_tk_vals, k * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        top.resize(k);
        for (uint32_t i = 0; i < k; ++i) top[i] = {h_vals[i], h_ids[i]};
    } else {
        if (!copy_logits_to_host(h_logits_, err)) return false;

        if (has_rep_pen && !gpu_rep_pen_applied) {
            const float rp = params.repetition_penalty;
            for (int32_t t : recent_tokens) {
                if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                    float& v = h_logits_[t];
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                }
            }
        }

        if (params.temperature <= 0.0f) {
            out_token = static_cast<int32_t>(
                std::max_element(h_logits_.begin(), h_logits_.end()) - h_logits_.begin());
            return true;
        }

        top.reserve(S::kVocabSize);
        for (uint32_t i = 0; i < S::kVocabSize; ++i) top.emplace_back(h_logits_[i], static_cast<int32_t>(i));
        std::nth_element(top.begin(), top.begin() + k, top.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        top.resize(k);
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float inv_t = 1.0f / params.temperature;
    const float max_l = top[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp((top[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    // Top-p nucleus cutoff
    uint32_t cut = k;
    if (params.top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= params.top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float norm_sum = 0.0f;
    for (uint32_t i = 0; i < cut; ++i) norm_sum += probs[i];
    float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
    for (uint32_t i = 0; i < cut; ++i) {
        r -= probs[i];
        if (r <= 0.0f) {
            out_token = top[i].second;
            return true;
        }
    }
    out_token = top[cut - 1].second;
    return true;
}


}  // namespace extensa::models::qwen4_moe
