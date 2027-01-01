#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/w5_fusions.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/gemv.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <thread>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::models::qwen4_moe {

bool Qwen4Engine::alloc_kv_pinned_mapped(void*& out_host,
                                         void*& out_dev,
                                         uint64_t bytes,
                                         std::string& err,
                                         bool* out_oom) {
    if (out_oom) *out_oom = false;
    bool oom = false;
    if (cuda_alloc_pinned_mapped(out_host, out_dev, bytes, err, &oom)) return true;
#if defined(_WIN32)
    // Engine-local WDDM lock-page pressure relief: when pinned KV allocation hits recoverable OOM,
    // release trailing expert registration slabs belonging to THIS engine and retry. Preserves all
    // fatal/non-OOM CUDA error reporting and avoids any process-global callback state.
    if (oom && shared_.w != nullptr && !shared_.w->pinned_experts.is_file_backed() && shared_.w->pinned_experts.pinned_bytes() > 0) {
        auto& arena = shared_.w->pinned_experts;
        const uint64_t min_keep = std::min<uint64_t>(
            arena.pinned_bytes(), std::max<uint64_t>(3ull << 30, arena.capacity() / 6ull));
        for (int attempt = 0; attempt < 8 && oom && arena.pinned_bytes() > min_keep; ++attempt) {
            const uint64_t want = (bytes > UINT64_MAX - (256ull << 20)) ? bytes : (bytes + (256ull << 20));
            const uint64_t freed = arena.release_trailing_pinned_slabs(want, min_keep);
            if (freed == 0) break;
            if (profile_) {
                std::fprintf(stderr,
                             "[extensa] adaptive pin pressure relief: unpinned %llu MiB expert tail, expert pin now %.2f GiB\n",
                             static_cast<unsigned long long>(freed >> 20),
                             static_cast<double>(arena.pinned_bytes()) / (1024.0 * 1024.0 * 1024.0));
            }
            err.clear();
            oom = false;
            if (cuda_alloc_pinned_mapped(out_host, out_dev, bytes, err, &oom)) return true;
        }
    }
#endif
    if (out_oom) *out_oom = oom;
    return false;
}

bool unified_spec_graph_enabled() {
    static const bool enabled = extensa::env::parse_env_bool("EXTENSA_UNIFIED_SPEC_GRAPH", false);
    return enabled;
}

void unified_spec_graph_init() {
    (void) unified_spec_graph_enabled();
}

// Wave 5C eligibility: one comment per condition. Every condition mirrors a guard the legacy
// accept path already enforces, so a unified round can never accept differently from legacy.
bool unified_spec_graph_eligible(const UnifiedSpecGraphInputs& in) {
    // all_vram large-Blackwell decode: the same guard the flat decode/verify graphs use; hybrid
    // (8 GB RTX 5060) and small-GPU setups keep the legacy path bit-identically.
    if (!in.all_vram_large_blackwell) return false;
    // DFlash2 drafter active: the unified tail reseeds the drafter's commit meta / anchor pos /
    // stochastic base_pos device slots; without a drafter there is nothing to reseed.
    if (!in.drafter_active) return false;
    // No grammar / tool_choice constraint: constrained rounds run the host top-64 selectors.
    if (in.constrained) return false;
    // No host repetition penalty: a GPU-applied penalty (gpu_rep_pen_applied) is already folded
    // into d_logits_ before accept, but a host-side penalty cannot be expressed device-indirectly.
    if (in.host_rep_pen) return false;
    // Not EXTENSA_SPEC_RELAXED: the entropy-gated relaxed greedy path has its own accept kernel.
    if (in.greedy_relaxed) return false;
    // The GPU accept verify slots (result + draft ids) must be allocated (drafter builds only).
    if (!in.gpu_accept_ready) return false;
    // A stochastic draft's proposal distributions must be on-device (GPU selector ran); a CPU
    // fallback draft keeps the legacy host rejection sampler.
    if (!in.stoch_dists_ready) return false;
    // FP16 GDN state only: the spec-fold GDN commit variants are the f16 / f16_inline pair.
    if (!in.gdn_fp16_state) return false;
    // The QSA launcher captures rope_delta by value. Only zero is replay-safe across requests.
    if (in.dynamic_rope) return false;
    // eff_k <= 64: the GPU top-k target rows fit the V x eff_k scratch the fold kernels read.
    if (in.eff_k == 0u || in.eff_k > 64u) return false;
    // V <= 16: VerifyAcceptParams.verify_ids holds exactly kMaxVerifyWindow (16) rows.
    if (in.V == 0u || in.V > 16u) return false;
    return true;
}

// Wave 5C: pure-host fill of one host-pinned VerifyAcceptParams. Field-for-field the scalars the
// legacy greedy host loop and verify_accept_stochastic_batch_ex receive, so the spec-fold kernels
// reproduce the legacy accept math bit-exactly (same Philox counters, same clamps).
void unified_spec_fill_params(kernels::VerifyAcceptParams& p,
                              uint64_t seed,
                              int32_t base_pos,
                              uint32_t V,
                              uint32_t V_A,
                              uint32_t V_B,
                              uint32_t eff_k,
                              uint32_t max_accept,
                              uint32_t branch_split,
                              bool has_stoch_draft,
                              bool use_block_verify,
                              float temperature,
                              float top_p,
                              float spec_relaxed_tau,
                              float spec_relaxed_entropy,
                              int32_t eos_id,
                              int32_t eot_id,
                              int32_t stop_tool_close_id,
                              const int32_t* verify_ids,
                              const TreeSpecDesc& tree) {
    p = kernels::VerifyAcceptParams{};
    p.seed = seed;
    p.base_pos = base_pos;
    p.V = V;
    p.V_A = V_A;
    p.V_B = V_B;
    p.eff_k = eff_k;
    p.max_accept = max_accept;
    p.branch_split = branch_split;
    p.has_stoch_draft = has_stoch_draft ? 1u : 0u;
    p.use_block_verify = use_block_verify ? 1u : 0u;
    p.greedy_relaxed = 0u;  // eligibility excludes the relaxed path
    p.branch_b_dist_src = 0u;  // Branch-B q lookup uses the c-1 slot offset (legacy default)
    p.temperature = temperature;
    p.top_p = top_p;
    p.spec_relaxed_tau = spec_relaxed_tau;
    p.spec_relaxed_entropy = spec_relaxed_entropy;
    p.eos_id = eos_id;
    p.eot_id = eot_id;
    p.stop_tool_close_id = stop_tool_close_id;
    p.flags = 1u;  // also publish DFlashCommitMeta + anchor_pos + stoch base_pos (device slots)
    for (uint32_t i = 0; i < 16; ++i) p.verify_ids[i] = verify_ids[i];
    p.tree = tree;
}

// Host-side mirror of kernels::detail::qsa_rope_theta_scale_arg (ops_common.cuh): the QSA RoPE
// theta scale spec_fold_qsa_compact_and_append_all_layers_dev must receive (NOT raw rope_theta).
float unified_spec_qsa_theta_scale(double rope_theta, uint32_t n_rot) {
    if (n_rot == 64u && std::fabs(rope_theta - 1e7) < 1e-3) return -1.0f;
    return static_cast<float>(std::pow(rope_theta, -2.0 / static_cast<double>(n_rot)));
}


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

// High-RAM PLE policy: hosts with >= 48 GiB total RAM (and >= 32 GiB currently available) and RAM-resident
// (non-mmap) experts read the 19 GiB PLE table through the OS page cache (buffered io_uring) and use a 256 MiB
// direct-mapped row cache. Smaller or memory-pressured hosts (16-32 GiB laptops) and file-backed mmap expert stores
// keep O_DIRECT + the 8/64 MiB defaults so page cache never competes with expert pages. Called by main.cpp (PLE open
// mode) and Qwen4Engine::init (row cache size).
bool high_ram_ple_host(bool experts_file_backed) {
    if (experts_file_backed) return false;
    uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
    compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
    return high_ram_ple_policy(mem_tot, mem_avail, experts_file_backed);
}

uint32_t default_ple_cache_mb_for_host_ram(uint64_t total_host_ram_bytes) {
    return (total_host_ram_bytes >= PleCacheLayout::kHighRamThresholdBytes)
               ? PleCacheLayout::kHighRamDefaultMb
               : PleCacheLayout::kDefaultMb;
}


Qwen4Engine::~Qwen4Engine() { release(); }

void Qwen4Engine::release_mega_host() {
    if (h_mega_pinned_is_pageable_) {
        compat::aligned_free_bytes(h_mega_pinned_);
    } else {
        cuda_free_pinned_small(h_mega_pinned_);
    }
    h_mega_pinned_ = nullptr;
    h_mega_pinned_bytes_ = 0;
    h_mega_pinned_is_pageable_ = false;
}

void Qwen4Engine::release() {
    if (dev_.commit_stream) {
        std::string ignore_err;
        (void) cuda_stream_sync(dev_.commit_stream, ignore_err);
    }
    if (dev_.stream) {
        std::string ignore_err;
        (void) cuda_stream_sync(dev_.stream, ignore_err);
    }
    if (dev_.moe_aux_stream) {
        std::string ignore_err;
        (void) cuda_stream_sync(dev_.moe_aux_stream, ignore_err);
    }
    release_batch_pool();
    // Wave 5C unified spec graph teardown: destroy cached tail graphs + free the switch-only slots.
    if (unified_spec_graph_enabled() && (w5c_unified_rounds_ != 0u || w5c_graph_captures_ != 0u)) {
        std::fprintf(stderr, "[extensa] unified spec graph: rounds=%llu captures=%llu\n",
                     static_cast<unsigned long long>(w5c_unified_rounds_),
                     static_cast<unsigned long long>(w5c_graph_captures_));
    }
    w5c_unified_rounds_ = 0;
    for (auto& slot : w5c_graph_slots_) {
        if (slot.exec) { cuda_graph_exec_destroy(slot.exec); slot.exec = nullptr; }
        slot.capture_failed = false;
    }
    w5c_graph_captures_ = 0;
    w5c_unified_ready_ = false;
    d_w5c_params_ = nullptr;
    d_w5c_qsa_descs_ = nullptr;
    if (w5c_emb_mapped_) {
        (void) cudaHostUnregister(w5c_emb_mapped_);
        w5c_emb_mapped_ = nullptr;
    }
    if (h_w5c_params_ && shared_.drafter != nullptr) {
        shared_.drafter->disarm_unified_reseed();
        shared_.drafter->set_unified_embed_table(nullptr);
    }
    if (h_w5c_params_) { cuda_free_pinned_small(h_w5c_params_); h_w5c_params_ = nullptr; }
    dev_.commit_pending = false;
    dev_.decode_graphs.release();
    vision_.release();
    dev_.cpu_pool.shutdown();
    dev_.blas.release();
    deferred_active_slots_ = 0xFFFFFFFFu;
    if (dev_.ev_a) { cuda_event_destroy(dev_.ev_a); dev_.ev_a = nullptr; }
    if (dev_.ev_b) { cuda_event_destroy(dev_.ev_b); dev_.ev_b = nullptr; }
    if (dev_.ev_gpu_done) { cuda_event_destroy(dev_.ev_gpu_done); dev_.ev_gpu_done = nullptr; }
    if (dev_.ev_pre_h2d) { cuda_event_destroy(dev_.ev_pre_h2d); dev_.ev_pre_h2d = nullptr; }
    if (dev_.ev_combine_done) { cuda_event_destroy(dev_.ev_combine_done); dev_.ev_combine_done = nullptr; }
    if (dev_.ev_promo_wait) { cuda_event_destroy(dev_.ev_promo_wait); dev_.ev_promo_wait = nullptr; }
    if (dev_.ev_promo_batch_done) { cuda_event_destroy(dev_.ev_promo_batch_done); dev_.ev_promo_batch_done = nullptr; }
    if (dev_.ev_pcie_dma_done) { cuda_event_destroy(dev_.ev_pcie_dma_done); dev_.ev_pcie_dma_done = nullptr; }
    if (dev_.ev_commit_fork) { cuda_event_destroy(dev_.ev_commit_fork); dev_.ev_commit_fork = nullptr; }
    if (dev_.ev_commit_done) { cuda_event_destroy(dev_.ev_commit_done); dev_.ev_commit_done = nullptr; }
    if (dev_.ev_moe_fork) { cuda_event_destroy(dev_.ev_moe_fork); dev_.ev_moe_fork = nullptr; }
    if (dev_.ev_moe_join) { cuda_event_destroy(dev_.ev_moe_join); dev_.ev_moe_join = nullptr; }
    if (dev_.ev_ple_h2d) { cuda_event_destroy(dev_.ev_ple_h2d); dev_.ev_ple_h2d = nullptr; }
    dev_.ple_h2d_recorded = false;  // stream_ was synced above: no H2D from h_b_ple_fp8_ is in flight
    if (dev_.ev_arm_start) { cuda_event_destroy(dev_.ev_arm_start); dev_.ev_arm_start = nullptr; }
    if (dev_.ev_arm_end) { cuda_event_destroy(dev_.ev_arm_end); dev_.ev_arm_end = nullptr; }
    dev_.arm_probe_pending = false;
    dev_.arm_probe_hits = 0u;
    if (dev_.ev_router) { cuda_event_destroy(dev_.ev_router); dev_.ev_router = nullptr; }
    for (auto& ps : promo_ring_) {
        if (ps.ev_wait) { cuda_event_destroy(ps.ev_wait); ps.ev_wait = nullptr; }
        if (ps.ev_done) { cuda_event_destroy(ps.ev_done); ps.ev_done = nullptr; }
        ps.active = false;
    }
    if (dev_.moe_aux_stream) { cuda_stream_destroy(dev_.moe_aux_stream); dev_.moe_aux_stream = nullptr; }
    if (dev_.commit_stream) { cuda_stream_destroy(dev_.commit_stream); dev_.commit_stream = nullptr; }
    if (dev_.copy_stream) { cuda_stream_destroy(dev_.copy_stream); dev_.copy_stream = nullptr; }
    if (dev_.stream) {
        cuda_stream_destroy(dev_.stream);
        dev_.stream = nullptr;
    }
    if (h_pinned_block_) {
        cuda_free_pinned_small(h_pinned_block_);
        h_pinned_block_ = nullptr;
    }
    seq_.h_kv_page_ptrs = nullptr;
    seq_.h_idx_page_ptrs = nullptr;
    h_b_ids_ = nullptr;
    h_b_weights_ = nullptr;
    h_b_slot_ptrs_ = nullptr;
    h_b_hit_weights_ = nullptr;
    h_g_unique_slots_ = nullptr;
    h_g_unique_off_ = nullptr;
    h_g_unique_cnt_ = nullptr;
    h_g_pair_tok_ = nullptr;
    h_g_pair_w_ = nullptr;
    h_p_unique_slots_ = nullptr;
    h_p_unique_off_ = nullptr;
    h_p_unique_cnt_ = nullptr;
    h_p_pair_tok_ = nullptr;
    h_p_pair_w_ = nullptr;
    h_verify_argmax_ids_ = nullptr;
    h_verify_res_ = nullptr;
    h_verify_draft_ids_ = nullptr;
    h_b_mixed_ = nullptr;
    h_b_cpu_out_ = nullptr;
    h_b_q8_pkt_ = nullptr;
    h_b_cpu_out_f16_ = nullptr;
    h_b_emb_ = nullptr;
    h_b_ple_fp8_ = nullptr;
    h_router_ids_ = nullptr;
    h_router_weights_ = nullptr;
    h_argmax_id_ = nullptr;
    h_slot_ptrs_ = nullptr;
    h_hit_weights_ = nullptr;
    h_mixed_ = nullptr;
    h_cpu_moe_out_ = nullptr;
    h_ple_fp8_ = nullptr;
    h_promo_bounce_ = nullptr;
    for (auto& ps : promo_ring_) ps.h_bounce = nullptr;
    release_mega_host();
    if (h_prefill_cpu_mixed_) {
        cuda_free_pinned_small(h_prefill_cpu_mixed_);
        h_prefill_cpu_mixed_ = nullptr;
    }
    if (h_prefill_cpu_out_) {
        cuda_free_pinned_small(h_prefill_cpu_out_);
        h_prefill_cpu_out_ = nullptr;
    }
    h_prefill_cpu_cap_toks_ = 0;
    for (auto& pm : seq_.kv_pages) {
        if (pm.host_ptr) {
            cuda_free_pinned_small(pm.host_ptr);
            pm.host_ptr = nullptr;
        }
        if (pm.idx_host_ptr) {
            cuda_free_pinned_small(pm.idx_host_ptr);
            pm.idx_host_ptr = nullptr;
        }
    }
    seq_.kv_pages.clear();
    trim_host_kv_pool(0u);
    close_nvme_spill_file();
    release_nvme_stage_chunks();
    nvme_page_layer_to_slot_.clear();
    h_nvme_cells_buf_.clear();
    h_nvme_spill_bounce_.clear();
    nvme_page_mask_.fill(0ull);
    seq_.nvme_spilled_pages = 0;
    nvme_next_slot_ = 0;
    seq_.host_kv_pages = 0;
    seq_.allocated_kv_pages = 0;
    seq_.vram_kv_pages = 0;
    active_expert_slots_ = 0;
    idx_scores_dyn_vram_.release();
    d_idx_scores_ = nullptr;
    d_idx_scores_static_ = nullptr;
    d_idx_scores_static_cap_blocks_ = 0;
    d_idx_scores_cap_blocks_ = 0;
    d_idx_scores_borrowed_slots_ = 0;
    radix_cache_.clear();
    disk_cache_.close();
    disk_cache_dir_.clear();
    disk_cache_fingerprint_ = 0ull;
    disk_cache_kv_mode_ = 0u;
    has_stream_saved_ = false;
    last_stream_save_tokens_ = 0u;
    multimodal_checkpoints_.clear();
    multimodal_prompt_.reset();
    vision_emb_cache_.clear();
    vision_emb_lru_seq_ = 0;
    prefix_logit_cache_.clear();
    seq_.suffix_req_buf.clear();
    seq_.suffix_req_last_pos = -1;
    decode_ple_.reset();
    dev_.device_join.release();
    promo_wait_recorded_ = false;
    round_log_has_pending_ = false;
    for (auto& log : round_layer_log_) log.valid = 0u;
    in_place_round_promos_.clear();
    d_decode_pcie_stage_ = nullptr;
    d_p_unique_slots_ = nullptr;
    d_p_unique_off_ = nullptr;
    d_p_unique_cnt_ = nullptr;
    d_p_pair_tok_ = nullptr;
    d_p_pair_w_ = nullptr;
    d_expert_to_slot_ = nullptr;
    d_num_unique_hits_ = nullptr;
    seq_.d_state_base = nullptr;
    seq_.d_small_state_base = nullptr;
    seq_.d_idx_tail_base = nullptr;
    seq_.d_gdn_state.fill(nullptr);
    seq_.d_gdn_conv_hist.fill(nullptr);
    seq_.d_ple_hist = nullptr;
    seq_.d_idx_tail.fill(nullptr);
    seq_.d_kv_page_ptrs = nullptr;
    seq_.d_idx_page_ptrs = nullptr;
    d_emb_bf16_ = nullptr;
    d_R_ = nullptr;
    d_xn_ = nullptr;
    d_hc_lo_ = nullptr;
    d_hc_gate_ = nullptr;
    d_hc_inject_ = nullptr;
    d_mixed_ = nullptr;
    d_block_out_ = nullptr;
    d_ple_raw_fp8_ = nullptr;
    d_ple_emb_ = nullptr;
    d_ple_key_raw_ = nullptr;
    d_ple_key_ = nullptr;
    d_ple_val_ = nullptr;
    d_ple_query_ = nullptr;
    d_ple_gated_ = nullptr;
    d_ple_norm_ = nullptr;
    d_gdn_qkv_in_ = nullptr;
    d_gdn_qkv_ = nullptr;
    d_gdn_z_ = nullptr;
    d_gdn_alpha_ = nullptr;
    d_gdn_beta_in_ = nullptr;
    d_gdn_gate_ = nullptr;
    d_gdn_beta_ = nullptr;
    d_gdn_attn_ = nullptr;
    d_gdn_out_ = nullptr;
    d_qsa_qfull_ = nullptr;
    d_qsa_k_ = nullptr;
    d_qsa_v_ = nullptr;
    d_qsa_q_ = nullptr;
    d_qsa_attn_ = nullptr;
    d_idx_qk_ = nullptr;
    d_idx_cells_ = nullptr;
    d_router_logits_ = nullptr;
    d_router_ids_ = nullptr;
    d_router_weights_ = nullptr;
    d_shared_gate_ = nullptr;
    d_shared_up_ = nullptr;
    d_shared_inter_ = nullptr;
    d_shared_out_ = nullptr;
    d_shared_gate_scalar_ = nullptr;
    d_moe_inter_ = nullptr;
    d_slot_ptrs_ = nullptr;
    d_hit_weights_ = nullptr;
    d_cpu_moe_out_ = nullptr;
    d_miss_staging_ = nullptr;
    d_logits_ = nullptr;
    logits_alloc_bytes_ = 0;
    d_argmax_id_ = nullptr;
    d_verify_idx_tail_snaps_.fill(nullptr);
    d_verify_gdn_conv_in_ = nullptr;
    d_verify_ple_norm_ = nullptr;
    d_verify_gdn_qkv_ = nullptr;
    d_gdn_conv_w_ptrs_ = nullptr;
    d_verify_gdn_gate_ = nullptr;
    d_verify_gdn_beta_ = nullptr;
    d_verify_qsa_idx_k_ = nullptr;
    d_verify_argmax_ids_ = nullptr;
    d_verify_res_ = nullptr;
    d_verify_draft_ids_ = nullptr;
    d_pen_ids_ = nullptr;
    d_pen_counts_ = nullptr;
    d_b_moe_inter_ = nullptr;
    d_g_unique_slots_ = nullptr;
    d_g_unique_off_ = nullptr;
    d_g_unique_cnt_ = nullptr;
    d_g_pair_tok_ = nullptr;
    d_g_pair_w_ = nullptr;
    d_x_bf16_scratch_ = nullptr;
    d_b_emb_bf16_ = nullptr;
    d_b_ple_fp8_ = nullptr;
    d_b_R_ = nullptr;
    d_b_xn_ = nullptr;
    d_b_hc_lo_ = nullptr;
    d_b_hc_gate_ = nullptr;
    d_b_hc_inject_ = nullptr;
    d_b_mixed_ = nullptr;
    d_b_block_out_ = nullptr;
    d_b_tmp8192_ = nullptr;
    d_b_tmp4096_ = nullptr;
    d_b_tmp2048_ = nullptr;
    d_b_tmp512_ = nullptr;
    d_b_tmp512_b_ = nullptr;
    d_b_tmp512_c_ = nullptr;
    d_b_small_a_ = nullptr;
    d_b_small_b_ = nullptr;
    d_b_router_ids_ = nullptr;
    d_b_router_weights_ = nullptr;
    d_b_slot_ptrs_ = nullptr;
    d_b_hit_weights_ = nullptr;
    d_b_q8_pkt_ = nullptr;
    seq_.state_zero_bytes = 0;
    seq_.gdn_state_total_bytes = 0;
    seq_.small_state_bytes = 0;
    seq_.idx_tail_total_bytes = 0;
    dev_.runtime_vram.release();
    dev_.vk_igpu.release();
    // Join the PLE page-cache warmer and drop its mappings before releasing the weights: idle-sleep teardown/wake
    // never races a thread, and a Qwen4Weights reused with direct_ple_explicit=true never keeps stale RAM mappings
    // (init() re-opens and re-probes them when the RAM-resident policy still applies).
    if (shared_.w != nullptr) shared_.w->ple.close_ram_mappings();
    // Persist the cross-request suffix cache on clean shutdown / idle-sleep teardown.
    flush_suffix_cache();
    shared_.w = nullptr;
    shared_.drafter = nullptr;
    seq_.engine_state = EngineState::Uninitialized;
    dev_.gpu_owner_tid = std::thread::id{};
    EXTENSA_ASSERT(shared_.w == nullptr && seq_.engine_state == EngineState::Uninitialized &&
                   multimodal_checkpoints_.empty() && vision_emb_cache_.empty() &&
                   seq_.suffix_req_buf.empty() && disk_cache_dir_.empty() &&
                   dev_.device_join.h_arena == nullptr);
}

uint64_t resolve_vram_headroom_mib(uint64_t cli_headroom_mib,
                                   bool cli_explicit,
                                   const char* env_val) {
    if (cli_explicit) return cli_headroom_mib;
    if (env_val != nullptr && env_val[0] != '\0') {
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(env_val, &end, 10);
        if (errno == 0 && end != env_val && *end == '\0' && v >= 16ll && v <= 1024ll) {
            return static_cast<uint64_t>(v);
        }
    }
    return cli_headroom_mib;
}

bool Qwen4Engine::has_drafter() const {
    return shared_.drafter != nullptr && shared_.drafter->is_loaded();
}

bool Qwen4Engine::init(Qwen4Weights* weights,
                       uint32_t max_ctx,
                       std::string& err,
                       DFlash2Drafter* drafter,
                       uint64_t vram_headroom_mib,
                       uint32_t ple_cache_mb,
                       bool q4_kv,
                       bool direct_ple_explicit,
                       bool vram_headroom_explicit,
                       const RuntimeConfig* runtime_cfg) {
    using S = Qwen4A3BShape;
    release();
    shared_.cfg = (runtime_cfg != nullptr) ? *runtime_cfg : RuntimeConfig::from_env();
    shared_.w = weights;
    shared_.drafter = (drafter && drafter->is_loaded()) ? drafter : nullptr;
    shared_.max_ctx = max_ctx;
    shared_.q4_kv = q4_kv || (shared_.w != nullptr && shared_.w->q4_kv);
    {
        const int64_t fmt = extensa::env::parse_env_i64("EXTENSA_KV_Q4_FMT", 2, 0, 2, /*clamp=*/true);
        shared_.q4_kv_fmt = static_cast<uint8_t>(fmt);
    }
    // Read EXTENSA_UNIFIED_SPEC_GRAPH and EXTENSA_WIDE_VERIFY_MAX once here; never in the token loop.
    unified_spec_graph_init();
    wide_verify_max_ = static_cast<uint32_t>(
        extensa::env::parse_env_i64("EXTENSA_WIDE_VERIFY_MAX", kMaxVerifyWindow, 8, kMaxVerifyWindow, /*clamp=*/true));

    // Prime the shared draft settings before either cost model runs.
    sam_skip_on_ = SamSkipController::env_enabled();
    sam_min_match_ = SamSkipController::env_min_match();
    sam_min_explicit_ = SamSkipController::env_min_match_explicit();
    if (!spec_relaxed_override_) spec_relaxed_ = spec_relaxed_from_env();
    draft_vocab_explicit_ = shared_.cfg.draft_vocab_explicit;
    if (shared_.cfg.deterministic_prefill_explicit) {
        deterministic_prefill_ = shared_.cfg.deterministic_prefill;
    }

    if (!cuda_stream_create(dev_.stream, err)) return false;
    if (!cuda_stream_create(dev_.copy_stream, err)) return false;
    if (!cuda_stream_create(dev_.commit_stream, err)) return false;
    // Prime the per-device large-Blackwell grid hint unconditionally (the drafter and screened lm_head paths also
    // prime it, but no-drafter + unscreened runs would otherwise keep the small HC grid on RTX 5090-class GPUs).
    ops::cache_decode_grid_hint();
    suffix_cache_.cache_env_setting();
    {
        const std::string env_path = CrossRequestSuffixCache::env_cache_path();
        if (!env_path.empty()) {
            suffix_cache_path_ = env_path;
            suffix_cache_save_interval_ = CrossRequestSuffixCache::env_save_interval();
        }
    }
    (void) device_join_spin_us();
    (void) ops::moe_stream8_enabled();
    if (!cuda_event_create(dev_.ev_router, err)) return false;
    if (!cuda_event_create(dev_.ev_a, err)) return false;
    if (!cuda_event_create(dev_.ev_b, err)) return false;
    if (!cuda_event_create(dev_.ev_gpu_done, err)) return false;
    if (!cuda_event_create(dev_.ev_pre_h2d, err)) return false;
    if (!cuda_event_create(dev_.ev_combine_done, err)) return false;
    if (!cuda_event_create(dev_.ev_promo_wait, err)) return false;
    if (!cuda_event_create(dev_.ev_promo_batch_done, err)) return false;
    if (!cuda_event_create_disable_timing(dev_.ev_pcie_dma_done, err)) return false;
    if (!cuda_event_create_disable_timing(dev_.ev_commit_fork, err)) return false;
    if (!cuda_event_create_disable_timing(dev_.ev_commit_done, err)) return false;
    // Shared-expert graph branch stream/events: large Blackwell only (never created on 8 GB hybrid GPUs).
    if (ops::large_blackwell_decode()) {
        if (!cuda_stream_create(dev_.moe_aux_stream, err)) return false;
        if (!cuda_event_create_disable_timing(dev_.ev_moe_fork, err)) return false;
        if (!cuda_event_create_disable_timing(dev_.ev_moe_join, err)) return false;
    }
    if (!cuda_event_create_disable_timing(dev_.ev_ple_h2d, err)) return false;
    dev_.ple_h2d_recorded = false;
    if (!cuda_event_create(dev_.ev_arm_start, err)) return false;
    if (!cuda_event_create(dev_.ev_arm_end, err)) return false;
    dev_.arm_probe_pending = false;
    dev_.arm_probe_hits = 0u;
    dev_.commit_pending = false;
    if (!dev_.decode_graphs.init(err)) return false;
    if (!dev_.blas.init(dev_.stream, err)) return false;
    for (auto& ps : promo_ring_) {
        if (!cuda_event_create(ps.ev_wait, err)) return false;
        if (!cuda_event_create(ps.ev_done, err)) return false;
        ps.active = false;
    }
    dev_.cpu_pool.init(shared_.cfg.cpu_threads);
    const uint64_t slot_bytes = (shared_.w != nullptr) ? shared_.w->expert_layout.slot_bytes : S::kExpertSlotBytes;
    // Deliverable 3: Best-effort 2 MiB Transparent Hugepages (EXTENSA_CPU_THP=1 default) on RAM expert arena.
    if (shared_.w != nullptr && shared_.w->pinned_experts.host_base() != nullptr && !shared_.w->pinned_experts.is_file_backed()) {
        (void) shared_.w->pinned_experts.apply_cpu_thp(cpu_thp_enabled());
    }
    // Load-verified 1-bit no_subnorm_scales fast F16C scale decode stamp (~15 ms across 10,240 experts in RAM).
    // Skipped for read-only file-backed mmap expert stores AND for SC6 arenas (already scanned/stamped during SC6 pack!).
    if (shared_.w != nullptr && shared_.w->pinned_experts.host_base() != nullptr && !shared_.w->pinned_experts.is_file_backed() &&
        !shared_.w->expert_layout.sc6 &&
        shared_.w->pinned_experts.capacity() >= static_cast<uint64_t>(S::kTotalExperts) * slot_bytes &&
        dev_.cpu_pool.fast_scales_enabled()) {
        ops::stamp_all_expert_scale_flags(
            shared_.w->pinned_experts.host_base(), slot_bytes, S::kTotalExperts,
            shared_.w->expert_layout.gate_scale_off, shared_.w->expert_layout.gate_scale_bytes,
            shared_.w->expert_layout.up_scale_off, shared_.w->expert_layout.up_scale_bytes,
            shared_.w->expert_layout.down_scale_off, shared_.w->expert_layout.down_scale_bytes,
            shared_.w->expert_layout.meta_off, dev_.cpu_pool.active_threads());
    }

    // Compute exact runtime VRAM requirement (Phase 9B FP16 transposed GDN state halves 60 -> 30 MiB!).
    shared_.gdn_state_fp16 = true;
    const uint64_t gdn_state_elem_bytes = shared_.gdn_state_fp16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t gdn_state_per_layer =
        static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * gdn_state_elem_bytes;
    const uint64_t gdn_hist_per_layer = static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float);
    const uint64_t idx_tail_per_layer = 3ull * S::kIdxHeadDim * sizeof(float);

    seq_.max_kv_pages = std::max<uint32_t>(1u, (shared_.max_ctx + kernels::QsaKvView::kPageTokens - 1u) / kernels::QsaKvView::kPageTokens);
    if (seq_.max_kv_pages > kMaxKvPages) {
        err = "max_ctx exceeds elastic page table capacity (max 1M tokens)";
        return false;
    }

    const uint64_t gdn_state_total = S::kNumGdnLayers * align_up(gdn_state_per_layer, 256);
    const uint64_t idx_tail_total = S::kNumQsaLayers * align_up(idx_tail_per_layer, 256);
    const uint64_t small_state_total =
        S::kNumGdnLayers * align_up(gdn_hist_per_layer, 256) +
        align_up(ple_hist_bytes, 256) +
        idx_tail_total;
    const uint64_t total_state_bytes = gdn_state_total + small_state_total;
    // Phase 13A: Cap static d_idx_scores_ at <= 128K (1.03 MiB) so --ctx 524288 / 1048576 loses 0 VRAM slots on small jobs!
    // Past 128K live tokens, ensure_kv_pages() grows d_idx_scores_ lazily and reset() reclaims 100% back to static.
    const uint32_t static_idx_ctx = std::min<uint32_t>(shared_.max_ctx, kStaticIdxScoresMaxCtx);
    const uint64_t static_idx_blocks =
        (static_cast<uint64_t>(static_idx_ctx) + S::kIdxCompressRatio - 1u) / S::kIdxCompressRatio + 2u;
    d_idx_scores_static_cap_blocks_ = static_idx_blocks + 1024u;
    vram_reclaim_ = vram_reclaim_enabled();
    decode_pcie_min_cnt_ = 4u;
    bool will_all_vram = (shared_.w->expert_cache_slots >= S::kTotalExperts);
    if (!will_all_vram && shared_.w->expert_cache_vram.base() == nullptr) {
        uint64_t free_b = 0, tot_b = 0;
        std::string qerr;
        if (query_vram_usage(free_b, tot_b, qerr)) {
            const uint64_t need_all = static_cast<uint64_t>(S::kTotalExperts) * slot_bytes + (192ull << 20);
            if (free_b >= need_all) will_all_vram = true;
        }
    }
    // d_logits_ doubles as the screened greedy lm_head scratch. Drafter builds (8 rows, 7.58 MiB) always fit it;
    // the 1-row no-drafter buffer (993 KB) is widened to the B=1 screen scratch (~1.5 MiB) ONLY on large-Blackwell
    // all_vram GPUs, so hybrid / 8 GB plans (RTX 5060 Laptop) allocate exactly the same bytes as before.
    const uint64_t base_logits_bytes =
        static_cast<uint64_t>(shared_.drafter ? kMaxLogitsRows : 1u) * S::kVocabSize * sizeof(float);
    const bool widen_logits_for_b1_screen = (ops::large_blackwell_decode() && shared_.drafter == nullptr &&
                                             will_all_vram && ops::screened_lmhead_enabled() && !dev_.blas.is_sm61());
    logits_alloc_bytes_ = static_cast<size_t>(
        widen_logits_for_b1_screen
            ? std::max<uint64_t>(base_logits_bytes,
                                 ops::gemv_q6_lmhead_screen_scratch_bytes(S::kVocabSize, S::kHiddenSize, 1u))
            : base_logits_bytes);
    const uint64_t logits_bytes = align_up(static_cast<uint64_t>(logits_alloc_bytes_), 256);
    const bool want_decode_pcie_stage = (shared_.drafter != nullptr && decode_pcie_min_cnt_ > 0u && !will_all_vram);
    const uint32_t max_aliased_stage_slots = static_cast<uint32_t>(logits_bytes / slot_bytes);
    // Reclaim V2: alias d_decode_pcie_stage_ inside lifetime-disjoint d_logits_ (7.58 MiB when drafter active).
    // Guaranteed disjoint from QSA Split-KV (finishes before ev_router_ sync) and lm_head (runs after L39 MoE).
    // Frees 3.38 MiB (+2 VRAM slots) AND expands decode_pcie_stage_slots_ from 2 -> 4 for free!
    const bool alias_pcie_stage_in_logits =
        want_decode_pcie_stage && vram_reclaim_ && (max_aliased_stage_slots >= 2u);
    decode_pcie_stage_slots_ = !want_decode_pcie_stage
                                   ? 0u
                                   : (alias_pcie_stage_in_logits
                                          ? std::min<uint32_t>(kDecodePcieStageSlots, max_aliased_stage_slots)
                                          : (vram_reclaim_ ? 2u : kDecodePcieStageSlots));
    const uint64_t pcie_stage_bytes = (decode_pcie_stage_slots_ > 0u)
        ? ((alias_pcie_stage_in_logits
                ? 0ull
                : align_up(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes, 256)) +
           6144u)
        : 0ull;
    // Linear wide verify allocates 32-token scratch ONLY on all-VRAM GPUs with a drafter;
    // hybrid / 8 GB GPUs stay at 16-token stride (0 bytes extra VRAM!).
    verify_window_cap_ = (shared_.drafter != nullptr && will_all_vram) ? kMaxVerifyWindow : 16u;
    idx_scores_rows_ = (shared_.drafter != nullptr && will_all_vram) ? verify_window_cap_ : kMaxLogitsRows;
    const uint64_t idx_scores_bytes =
        align_up(static_cast<uint64_t>(idx_scores_rows_) * d_idx_scores_static_cap_blocks_ * sizeof(float), 256);
    const uint32_t chunk_batch_cap = std::max<uint32_t>(kMaxPrefillBatch, verify_window_cap_);
    const uint64_t verify_gdn_qkv_bytes = vram_reclaim_
        ? 0ull
        : align_up(static_cast<uint64_t>(S::kNumGdnLayers) * verify_window_cap_ * S::kGdnQkvDim * sizeof(float), 256);
    const uint64_t verify_qsa_idx_k_extra = (verify_window_cap_ > 16u)
        ? (align_up(static_cast<uint64_t>(S::kNumQsaLayers) * (verify_window_cap_ - 16u) * S::kIdxHeadDim * sizeof(float), 256) +
           align_up(static_cast<uint64_t>(verify_window_cap_ - 16u) * sizeof(int32_t), 256))
        : 0ull;
    const uint64_t verify_misc_bytes = (vram_reclaim_ ? (640ull << 10) : (512ull << 10)) + verify_qsa_idx_k_extra;
    const uint64_t verify_extra_bytes = shared_.drafter ? (
        (verify_window_cap_ - 1u) * align_up(idx_tail_total, 256) +
        align_up(static_cast<uint64_t>(S::kNumGdnLayers) * verify_window_cap_ * S::kGdnQkvDim * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(verify_window_cap_) * S::kHcStreamDim * sizeof(float), 256) +
        verify_gdn_qkv_bytes +
        2u * align_up(static_cast<uint64_t>(S::kNumGdnLayers) * verify_window_cap_ * S::kGdnValHeads * sizeof(float), 256) +
        logits_bytes +
        pcie_stage_bytes +
        verify_misc_bytes) : logits_bytes;
    // Exact B>16 chunk scratch delta (0 bytes on hybrid / 8 GB GPUs where chunk_batch_cap == 16):
    // sums every allocation that scales with chunk_batch_cap plus 64 KiB alignment margin.
    uint64_t wide_b_extra = 0ull;
    if (chunk_batch_cap > 16u) {
        const uint64_t d = chunk_batch_cap - 16u;
        wide_b_extra += align_up(d * (S::kIdxBudget + 16u) * sizeof(int32_t), 256);   // d_idx_cells_
        wide_b_extra += align_up(d * S::kTopK * S::kMoeInter * sizeof(float), 256);   // d_b_moe_inter_
        wide_b_extra += align_up(d * S::kHcStreamDim * sizeof(uint16_t), 256);        // d_x_bf16_scratch_
        wide_b_extra += align_up(d * S::kHiddenSize * sizeof(uint16_t), 256);         // d_b_emb_bf16_
        wide_b_extra += align_up(d * S::kPleEmbedDim, 256);                           // d_b_ple_fp8_
        wide_b_extra += 3u * align_up(d * S::kHcStreamDim * sizeof(float), 256);      // d_b_{R,xn,hc_gate}_
        wide_b_extra += align_up(d * S::kHcLowRank * sizeof(float), 256);             // d_b_hc_lo_
        wide_b_extra += align_up(d * S::kHcCount * sizeof(float), 256);               // d_b_hc_inject_
        wide_b_extra += 3u * align_up(d * S::kHiddenSize * sizeof(float), 256);       // d_b_{mixed,block_out,tmp2048}_
        wide_b_extra += align_up(d * S::kGdnValDim * sizeof(float), 256);             // d_b_tmp4096_
        const uint64_t tmp8_new = std::max<uint64_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kHcStreamDim, 262144ull);
        const uint64_t tmp8_old = std::max<uint64_t>(16ull * S::kHcStreamDim, 262144ull);
        wide_b_extra += align_up((tmp8_new - tmp8_old) * sizeof(float), 256);
        const uint64_t tmp5_new = std::max<uint64_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kIdxProjOut, 16384ull);
        const uint64_t tmp5_old = std::max<uint64_t>(16ull * S::kIdxProjOut, 16384ull);
        wide_b_extra += align_up((tmp5_new - tmp5_old) * sizeof(float), 256);
        wide_b_extra += align_up(d * S::kNumExperts * sizeof(float), 256);            // d_b_small_a_
        wide_b_extra += align_up(d * S::kGdnValHeads * sizeof(float), 256);           // d_b_small_b_
        wide_b_extra += 4u * align_up(d * S::kTopK * sizeof(const uint8_t*), 256);    // router ids/weights/slots/hits
        wide_b_extra += (64ull << 10);                                                // alignment headroom
    }
    const uint64_t base_scratch_bytes = (vram_reclaim_ ? (4992ull << 10) : (6656ull << 10)) + wide_b_extra;
    // The expert cache is sized after the runtime arena. Budget from the same
    // estimate as the flat path, then require actual capacity before allocating.
    const bool budget_w5c = unified_spec_graph_enabled() && shared_.drafter && will_all_vram &&
                            shared_.gdn_state_fp16 && !shared_.w->sc6_outlier_count && ops::large_blackwell_decode();
    const uint64_t w5_scratch_bytes =
        // Wave 5C: persistent VerifyAcceptParams slot + per-QSA-layer commit descriptors, allocated
        // ONLY when EXTENSA_UNIFIED_SPEC_GRAPH is on (zero VRAM delta when off).
        (budget_w5c
             ? (align_up(static_cast<uint64_t>(sizeof(kernels::VerifyAcceptParams)), 256) +
                align_up(static_cast<uint64_t>(S::kNumQsaLayers) * sizeof(kernels::QsaLayerCommitDesc), 256))
             : 0ull);
    const uint64_t scratch_bytes = base_scratch_bytes + idx_scores_bytes + verify_extra_bytes + w5_scratch_bytes;
    const uint64_t total_runtime = total_state_bytes + scratch_bytes;

    if (!dev_.runtime_vram.init(total_runtime, err)) return false;

    // 1. Recurrent states: contiguous GDN states, then contiguous small states (conv_hist[0..29], ple_hist, idx_tail[0..9]).
    seq_.d_state_base = dev_.runtime_vram.base();
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        seq_.d_gdn_state[i] = dev_.runtime_vram.alloc(gdn_state_per_layer, 256);
    }
    const uint64_t gdn_layer_stride_bytes = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(static_cast<uint8_t*>(seq_.d_gdn_state[1]) - static_cast<uint8_t*>(seq_.d_gdn_state[0]))
        : gdn_state_per_layer;
    gdn_state_layer_stride_elems_ = gdn_layer_stride_bytes / gdn_state_elem_bytes;
    seq_.gdn_state_total_bytes = align_up(dev_.runtime_vram.used(), 256);
    seq_.d_small_state_base = seq_.d_state_base + seq_.gdn_state_total_bytes;
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        seq_.d_gdn_conv_hist[i] = static_cast<float*>(dev_.runtime_vram.alloc(gdn_hist_per_layer, 256));
    }
    seq_.gdn_conv_layer_stride_floats = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(seq_.d_gdn_conv_hist[1] - seq_.d_gdn_conv_hist[0])
        : (gdn_hist_per_layer / sizeof(float));
    seq_.d_ple_hist = static_cast<float*>(dev_.runtime_vram.alloc(ple_hist_bytes, 256));
    const uint64_t idx_tail_begin = align_up(dev_.runtime_vram.used(), 256);
    seq_.d_idx_tail_base = seq_.d_state_base + idx_tail_begin;
    for (uint32_t i = 0; i < S::kNumQsaLayers; ++i) {
        seq_.d_idx_tail[i] = static_cast<float*>(dev_.runtime_vram.alloc(idx_tail_per_layer, 256));
        seq_.idx_tail_off[i] = reinterpret_cast<uint8_t*>(seq_.d_idx_tail[i]) - seq_.d_idx_tail_base;
    }
    seq_.state_zero_bytes = align_up(dev_.runtime_vram.used(), 256);
    seq_.small_state_bytes = seq_.state_zero_bytes - seq_.gdn_state_total_bytes;
    seq_.idx_tail_total_bytes = seq_.state_zero_bytes - idx_tail_begin;

    // 1b. Phase 9A: Zero-extra-VRAM split-plane Q6_32 repack for bit-exact screened lm_head (before expert_cache_vram alloc!).
    //     Uses transient ~125 MiB scratch while free VRAM is ample, then frees immediately (0 bytes permanent overhead!).
    if (shared_.w != nullptr && shared_.w->lm_head.blocks != nullptr && shared_.w->lm_head.bf16_ref == nullptr &&
        ops::screened_lmhead_enabled() && !dev_.blas.is_sm61()) {
        if (!ops::q6_repack_bitplane_inplace(shared_.w->lm_head, dev_.stream, err)) return false;
    }

    // 2. Stage 4 R1: Allocate Unified VRAM Expert Cache AFTER runtime_vram_ and blas_ are allocated!
    if (shared_.w->expert_cache_vram.base() == nullptr && shared_.w->pinned_experts.host_base() != nullptr) {
        const uint64_t hm_mib = resolve_vram_headroom_mib(
            vram_headroom_mib, vram_headroom_explicit, extensa::env::get_nonempty_env("EXTENSA_VRAM_HEADROOM_MIB"));
        if (!shared_.w->allocate_expert_cache(shared_.max_ctx, hm_mib << 20, err, shared_.q4_kv)) return false;
    }

    // 2b. Elastic Demand-Paged QSA KV + Compressed FP8 VRAM-resident pooled-indexer page tables
    seq_.d_kv_page_ptrs = static_cast<uint8_t**>(dev_.runtime_vram.alloc(static_cast<uint64_t>(seq_.max_kv_pages) * sizeof(uint8_t*), 256));
    seq_.d_idx_page_ptrs = static_cast<uint8_t**>(dev_.runtime_vram.alloc(static_cast<uint64_t>(seq_.max_kv_pages) * sizeof(uint8_t*), 256));
    seq_.kv_pages.assign(seq_.max_kv_pages, KvPageMeta{});
    free_idx_vram_pool_.clear();
    seq_.allocated_kv_pages = 0;
    seq_.vram_kv_pages = 0;
    active_expert_slots_ = shared_.w->expert_cache_slots;
    {
        // Universal multi-GPU hot VRAM KV cap:
        // - Surplus slots above kTotalExperts (e.g. 24-32 GB RTX 5090) give 100% free VRAM KV with 0 expert evictions.
        // - On 8-16 GB cards, allow ~10% of expert pool (~38K INT8 / ~66K INT4 on 8 GB) for hot VRAM KV
        //   (preserving 2K attention sinks + most recent tokens), spilling cold middle pages to mapped pinned RAM.
        const uint32_t slots_pp = kv_slots_per_page();
        const uint32_t surplus_pages = (shared_.w->expert_cache_slots > S::kTotalExperts)
            ? ((shared_.w->expert_cache_slots - S::kTotalExperts) / slots_pp)
            : 0u;
        const uint32_t borrow_cap_pages = std::max<uint32_t>(
            4u, (std::min<uint32_t>(shared_.w->expert_cache_slots, S::kTotalExperts) / 10u) / slots_pp);
        vram_kv_page_cap_ = std::min<uint32_t>(seq_.max_kv_pages, surplus_pages + borrow_cap_pages);
        if (shared_.cfg.vram_kv_pages_override >= 0) {
            vram_kv_page_cap_ = std::min<uint32_t>(seq_.max_kv_pages, static_cast<uint32_t>(shared_.cfg.vram_kv_pages_override));
        }
        nvme_spill_enabled_ = shared_.cfg.kv_nvme_spill;
        expert_pin_initial_cap_bytes_ = (shared_.w->pinned_experts.host_base() != nullptr)
                                            ? shared_.w->pinned_experts.pinned_bytes()
                                            : 0ull;
        host_kv_page_cap_ = shared_.cfg.kv_host_cap_pages;  // UINT32_MAX = auto: spill only when MemAvailable < 4 GiB headroom
        seq_.host_kv_pages = 0;
        seq_.nvme_spilled_pages = 0;
        nvme_next_slot_ = 0;
        nvme_page_mask_.fill(0ull);
    }

    // 3. Activation & logits scratch
    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(dev_.runtime_vram.alloc(n * sizeof(float), 256));
    };
    d_emb_bf16_ = static_cast<uint16_t*>(dev_.runtime_vram.alloc(S::kHiddenSize * sizeof(uint16_t), 256));
    d_R_ = alloc_f32(S::kHcStreamDim);
    d_xn_ = alloc_f32(S::kHcStreamDim);
    d_hc_lo_ = alloc_f32(S::kHcLowRank);
    d_hc_gate_ = alloc_f32(S::kHcStreamDim);
    d_hc_inject_ = alloc_f32(S::kHcCount);
    d_mixed_ = alloc_f32(S::kHiddenSize);
    d_block_out_ = alloc_f32(S::kHiddenSize);

    d_ple_raw_fp8_ = static_cast<uint8_t*>(dev_.runtime_vram.alloc(S::kPleEmbedDim, 256));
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
    d_idx_scores_static_ = alloc_f32(static_cast<uint64_t>(idx_scores_rows_) * d_idx_scores_static_cap_blocks_);
    d_idx_scores_ = d_idx_scores_static_;
    d_idx_scores_cap_blocks_ = d_idx_scores_static_cap_blocks_;
    d_idx_scores_borrowed_slots_ = 0u;
    d_idx_cells_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(chunk_batch_cap) * (S::kIdxBudget + 16u) * sizeof(int32_t), 256));

    d_router_logits_ = alloc_f32(S::kNumExperts);
    d_router_ids_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(S::kTopK * sizeof(int32_t), 256));
    d_router_weights_ = alloc_f32(S::kTopK);
    d_shared_gate_ = alloc_f32(S::kSharedInter);
    d_shared_up_ = alloc_f32(S::kSharedInter);
    d_shared_inter_ = alloc_f32(S::kSharedInter);
    d_shared_out_ = alloc_f32(S::kHiddenSize);
    d_shared_gate_scalar_ = alloc_f32(4);
    d_moe_inter_ = alloc_f32(S::kTopK * S::kMoeInter);
    d_slot_ptrs_ = static_cast<const uint8_t**>(dev_.runtime_vram.alloc(S::kTopK * sizeof(const uint8_t*), 256));
    d_hit_weights_ = alloc_f32(S::kTopK);
    d_cpu_moe_out_ = alloc_f32(S::kHiddenSize);
    d_miss_staging_ = nullptr;

    d_logits_ = static_cast<float*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(logits_alloc_bytes_), 256));
    d_argmax_id_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(sizeof(int32_t), 256));

    // Grouped GPU MoE scratch (B <= chunk_batch_cap, topk=8 -> max 256 pairs at B=32).
    // Pack all 5 metadata arrays contiguously (6,144 B = 256 entries each!) + device expert map (40 KB) & hit count!
    d_b_moe_inter_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK * S::kMoeInter);
    auto* d_g_meta = static_cast<uint8_t*>(dev_.runtime_vram.alloc(6144u, 256));
    d_g_unique_slots_ = reinterpret_cast<const uint8_t**>(d_g_meta);
    d_g_unique_off_ = reinterpret_cast<uint32_t*>(d_g_meta + 2048u);
    d_g_unique_cnt_ = reinterpret_cast<uint32_t*>(d_g_meta + 3072u);
    d_g_pair_tok_ = reinterpret_cast<uint32_t*>(d_g_meta + 4096u);
    d_g_pair_w_ = reinterpret_cast<float*>(d_g_meta + 5120u);
    d_expert_to_slot_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(S::kTotalExperts * sizeof(int32_t), 256));
    d_num_unique_hits_ = static_cast<uint32_t*>(dev_.runtime_vram.alloc(sizeof(uint32_t), 256));
    device_expert_map_dirty_ = true;

    // DFlash2 verify rollback buffers (immutable GDN state + immutable conv_hist + immutable ple_hist!)
    if (shared_.drafter) {
        seq_.idx_tail_snap_stride_bytes = (seq_.idx_tail_total_bytes + 255ull) & ~255ull;
        auto* idx_snap_base = static_cast<uint8_t*>(
            dev_.runtime_vram.alloc(seq_.idx_tail_snap_stride_bytes * (verify_window_cap_ - 1u), 256));
        d_verify_idx_tail_snaps_.fill(nullptr);
        for (uint32_t t = 0; t < verify_window_cap_ - 1u; ++t) {
            d_verify_idx_tail_snaps_[t] = idx_snap_base + static_cast<size_t>(t) * seq_.idx_tail_snap_stride_bytes;
        }
        d_verify_gdn_conv_in_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * verify_window_cap_ * S::kGdnQkvDim);
        d_verify_ple_norm_ = alloc_f32(static_cast<uint64_t>(verify_window_cap_) * S::kHcStreamDim);
        d_verify_gdn_qkv_ = vram_reclaim_
            ? nullptr
            : alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * verify_window_cap_ * S::kGdnQkvDim);
        d_gdn_conv_w_ptrs_ = static_cast<const float**>(
            dev_.runtime_vram.alloc(static_cast<uint64_t>(S::kNumGdnLayers) * sizeof(const float*), 256));
        {
            std::array<const float*, S::kNumGdnLayers> h_conv_ptrs{};
            uint32_t gi = 0u;
            for (uint32_t l = 0u; l < S::kNumLayers && gi < S::kNumGdnLayers; ++l) {
                if (!shared_.w->layers[l].is_qsa) h_conv_ptrs[gi++] = shared_.w->layers[l].gdn_conv1d;
            }
            if (!cuda_copy_h2d(d_gdn_conv_w_ptrs_, h_conv_ptrs.data(), h_conv_ptrs.size() * sizeof(const float*), err)) {
                return false;
            }
        }
        d_verify_gdn_gate_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * verify_window_cap_ * S::kGdnValHeads);
        d_verify_gdn_beta_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * verify_window_cap_ * S::kGdnValHeads);
        d_verify_qsa_idx_k_ = alloc_f32(static_cast<uint64_t>(S::kNumQsaLayers) * verify_window_cap_ * S::kIdxHeadDim);
        d_verify_argmax_ids_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(verify_window_cap_ * sizeof(int32_t), 256));
        d_verify_res_ = static_cast<kernels::VerifyAcceptResult*>(dev_.runtime_vram.alloc(sizeof(kernels::VerifyAcceptResult), 256));
        d_verify_draft_ids_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(kMaxDraftRows * sizeof(int32_t), 256));
        d_pen_ids_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(kMaxGpuPenUnique) * sizeof(int32_t), 256));
        d_pen_counts_ = static_cast<uint32_t*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(kMaxGpuPenUnique) * sizeof(uint32_t), 256));
        if (decode_pcie_stage_slots_ > 0u) {
            if (alias_pcie_stage_in_logits) {
                EXTENSA_ASSERT(d_logits_ != nullptr);
                EXTENSA_ASSERT(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes <= logits_bytes);
                d_decode_pcie_stage_ = reinterpret_cast<uint8_t*>(d_logits_);
            } else {
                d_decode_pcie_stage_ = static_cast<uint8_t*>(
                    dev_.runtime_vram.alloc(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes, 256));
            }
            auto* d_p_meta = static_cast<uint8_t*>(dev_.runtime_vram.alloc(6144u, 256));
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
        seq_.idx_tail_snap_stride_bytes = 0;
        d_verify_idx_tail_snaps_.fill(nullptr);
        d_verify_gdn_conv_in_ = nullptr;
        d_verify_ple_norm_ = nullptr;
        d_verify_gdn_qkv_ = nullptr;
        d_gdn_conv_w_ptrs_ = nullptr;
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

    // Batched chunk/verify scratch (B=chunk_batch_cap: 32 on all-VRAM with drafter, 16 on hybrid!)
    d_x_bf16_scratch_ = static_cast<uint16_t*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(chunk_batch_cap) * S::kHcStreamDim * 2u, 256));
    d_b_emb_bf16_ = static_cast<uint16_t*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(chunk_batch_cap) * S::kHiddenSize * 2u, 256));
    d_b_ple_fp8_ = static_cast<uint8_t*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(chunk_batch_cap) * S::kPleEmbedDim, 256));
    d_b_R_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHcStreamDim);
    d_b_xn_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHcStreamDim);
    d_b_hc_lo_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHcLowRank);
    d_b_hc_gate_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHcStreamDim);
    d_b_hc_inject_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHcCount);
    {
        if (budget_w5c && active_expert_slots_ >= S::kTotalExperts) {
            // Wave 5C unified spec graph: persistent device params slot (ONE H2D per round) +
            // per-QSA-layer commit descriptors for spec_fold_qsa_compact_and_append_all_layers_dev.
            d_w5c_params_ = static_cast<kernels::VerifyAcceptParams*>(
                dev_.runtime_vram.alloc(sizeof(kernels::VerifyAcceptParams), 256));
            d_w5c_qsa_descs_ = static_cast<kernels::QsaLayerCommitDesc*>(dev_.runtime_vram.alloc(
                static_cast<uint64_t>(S::kNumQsaLayers) * sizeof(kernels::QsaLayerCommitDesc), 256));
            if (d_w5c_params_ == nullptr || d_w5c_qsa_descs_ == nullptr) {
                err = "runtime_vram_ arena exhausted during init (used=" + std::to_string(dev_.runtime_vram.used()) +
                      ", cap=" + std::to_string(dev_.runtime_vram.capacity()) + ")";
                return false;
            }
            {
                EXTENSA_ASSERT(d_verify_qsa_idx_k_ != nullptr);
                std::array<kernels::QsaLayerCommitDesc, S::kNumQsaLayers> descs{};
                // Fill once: KV page views, indexer K RMSNorm gammas, idx tails and saved verify
                // indexer-K rows are stable for the session (same mapping the legacy per-layer loop uses).
                uint32_t qsa_i = 0u;
                for (uint32_t l = 0u; l < S::kNumLayers && qsa_i < S::kNumQsaLayers; ++l) {
                    if (!shared_.w->layers[l].is_qsa) continue;
                    kernels::QsaLayerCommitDesc desc{};
                    desc.kv = kv_view(qsa_i);
                    desc.idx_k_ln = shared_.w->layers[l].idx_k_ln;
                    desc.idx_tail = reinterpret_cast<uint8_t*>(seq_.d_idx_tail[qsa_i]);
                    desc.saved_idx_k =
                        d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_i) * verify_window_cap_ * S::kIdxHeadDim;
                    descs[qsa_i] = desc;
                    ++qsa_i;
                }
                EXTENSA_ASSERT(qsa_i == S::kNumQsaLayers);
                if (!cuda_copy_h2d(d_w5c_qsa_descs_, descs.data(), sizeof(descs), err)) return false;
            }
        }
    }
    d_b_mixed_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHiddenSize);
    d_b_block_out_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHiddenSize);
    // Keep >= 1 MiB for gemv_q6_lmhead_argmax_batch (970 KB) and topk_batch_f32 (256 KB)!
    d_b_tmp8192_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kHcStreamDim, 262144ull));
    d_b_tmp4096_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kGdnValDim);
    d_b_tmp2048_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kHiddenSize);
    // Keep >= 16,384 floats (64 KB) each for GPU repetition penalty scratch!
    d_b_tmp512_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kIdxProjOut, 16384ull));
    d_b_tmp512_b_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kQsaKvDim, 16384ull));
    d_b_tmp512_c_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kSharedInter, 16384ull));
    d_b_small_a_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kNumExperts);
    d_b_small_b_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kGdnValHeads);
    d_b_router_ids_ = static_cast<int32_t*>(dev_.runtime_vram.alloc(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK * sizeof(int32_t), 256));
    d_b_router_weights_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK);
    d_b_slot_ptrs_ = static_cast<const uint8_t**>(dev_.runtime_vram.alloc(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK * sizeof(const uint8_t*), 256));
    d_b_hit_weights_ = alloc_f32(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK);
    d_b_q8_pkt_ = static_cast<uint8_t*>(
        dev_.runtime_vram.alloc(static_cast<uint64_t>(kMaxDecodeChunk) * (S::kHiddenSize >> 4) * 24u, 256));
    if (!d_b_q8_pkt_ || !d_b_hit_weights_ || !d_b_slot_ptrs_ || !d_b_router_weights_ || !d_b_router_ids_ ||
        !d_b_small_b_ || !d_b_small_a_ || !d_b_tmp512_c_ || !d_b_tmp512_b_ || !d_b_tmp512_ ||
        !d_b_tmp2048_ || !d_b_tmp4096_ || !d_b_tmp8192_ || !d_b_block_out_ || !d_b_mixed_ ||
        !d_b_hc_inject_ || !d_b_hc_gate_ || !d_b_hc_lo_ || !d_b_xn_ || !d_b_R_ ||
        !d_b_ple_fp8_ || !d_b_emb_bf16_ || !d_x_bf16_scratch_ || !d_idx_cells_ || !d_idx_scores_static_ ||
        dev_.runtime_vram.used() > dev_.runtime_vram.capacity()) {
        err = "runtime_vram_ arena exhausted during init (used=" + std::to_string(dev_.runtime_vram.used()) +
              ", cap=" + std::to_string(dev_.runtime_vram.capacity()) + ")";
        return false;
    }
    EXTENSA_ASSERT(dev_.runtime_vram.used() <= dev_.runtime_vram.capacity());

    // 4. Small pinned host block (decode + B=32 batch buffers + 4-slot async LRFU promo ring = ~7.8 MiB)
    constexpr uint64_t kPinnedScratchBytes = 1ull << 20;
    const uint64_t pinned_total = kPinnedScratchBytes + kPromoRing * slot_bytes;
    if (!cuda_alloc_pinned_small(h_pinned_block_, pinned_total, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_block_);
    BumpLayout pinned(hb, kPinnedScratchBytes);
    h_router_ids_ = pinned.alloc<int32_t>(S::kTopK, 256u);
    h_router_weights_ = pinned.alloc<float>(S::kTopK, 256u);
    h_argmax_id_ = pinned.alloc<int32_t>(1u, 256u);
    h_slot_ptrs_ = pinned.alloc<const uint8_t*>(S::kTopK, 256u);
    h_hit_weights_ = pinned.alloc<float>(S::kTopK, 256u);
    h_ple_fp8_ = pinned.alloc_bytes(S::kPleEmbedDim, 256u);
    h_mixed_ = pinned.alloc<float>(S::kHiddenSize, 256u);
    h_cpu_moe_out_ = pinned.alloc<float>(S::kHiddenSize, 256u);

    h_b_ids_ = pinned.alloc<int32_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK, 256u);
    h_b_weights_ = pinned.alloc<float>(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK, 256u);
    h_b_slot_ptrs_ = pinned.alloc<const uint8_t*>(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK, 256u);
    h_b_hit_weights_ = pinned.alloc<float>(static_cast<uint64_t>(chunk_batch_cap) * S::kTopK, 256u);
    // Contiguous 6,144 B layout matching d_g_meta (1 single H2D copy per layer!)
    {
        constexpr uint64_t kMetaBytes = 6144u;
        BumpLayout g_meta(pinned.alloc_bytes(kMetaBytes, 256u), kMetaBytes);
        h_g_unique_slots_ = g_meta.alloc<const uint8_t*>(256u, 8u);
        h_g_unique_off_ = g_meta.alloc<uint32_t>(256u, 4u);
        h_g_unique_cnt_ = g_meta.alloc<uint32_t>(256u, 4u);
        h_g_pair_tok_ = g_meta.alloc<uint32_t>(256u, 4u);
        h_g_pair_w_ = g_meta.alloc<float>(256u, 4u);
        EXTENSA_ASSERT(g_meta.used() == kMetaBytes);
    }
    h_verify_res_ = pinned.alloc<kernels::VerifyAcceptResult>(1u, 256u);
    h_verify_argmax_ids_ = pinned.alloc<int32_t>(verify_window_cap_, 64u);
    if (d_w5c_params_) {
        void* w5c_hp = nullptr;
        if (!cuda_alloc_pinned_small(w5c_hp, sizeof(kernels::VerifyAcceptParams), err)) return false;
        h_w5c_params_ = static_cast<kernels::VerifyAcceptParams*>(w5c_hp);
        // The immutable BF16 weights outlive the engine. Map them in place instead of
        // duplicating 970 MiB. Keep the legacy row upload if registration is unavailable.
        auto& table = shared_.w->host_embed_tokens;
        if (table.size() == static_cast<size_t>(S::kVocabSize) * S::kHiddenSize) {
            void* device = nullptr;
            if (cudaHostRegister(table.data(), table.size() * sizeof(uint16_t), cudaHostRegisterMapped) == cudaSuccess) {
                if (cudaHostGetDevicePointer(&device, table.data(), 0) == cudaSuccess) {
                    w5c_emb_mapped_ = table.data();
                } else {
                    (void) cudaHostUnregister(table.data());
                    device = nullptr;
                }
            }
            if (!device) (void) cudaGetLastError();
            shared_.drafter->set_unified_embed_table(static_cast<const uint16_t*>(device));
        }
        w5c_unified_ready_ = true;
    }
    h_verify_draft_ids_ = pinned.alloc<int32_t>(verify_window_cap_, 64u);
    h_b_ple_fp8_ = pinned.alloc_bytes(static_cast<uint64_t>(chunk_batch_cap) * S::kPleEmbedDim, 256u);
    h_b_emb_ = pinned.alloc<uint16_t>(static_cast<uint64_t>(chunk_batch_cap) * S::kHiddenSize, 256u);
    h_b_mixed_ = pinned.alloc<float>(static_cast<uint64_t>(chunk_batch_cap) * S::kHiddenSize, 256u);
    h_b_cpu_out_ = pinned.alloc<float>(static_cast<uint64_t>(chunk_batch_cap) * S::kHiddenSize, 256u);
    // Contiguous 6,144 B Phase 4 PCIe-split metadata block (1 single H2D copy per layer!)
    {
        constexpr uint64_t kMetaBytes = 6144u;
        BumpLayout p_meta(pinned.alloc_bytes(kMetaBytes, 256u), kMetaBytes);
        h_p_unique_slots_ = p_meta.alloc<const uint8_t*>(256u, 8u);
        h_p_unique_off_ = p_meta.alloc<uint32_t>(256u, 4u);
        h_p_unique_cnt_ = p_meta.alloc<uint32_t>(256u, 4u);
        h_p_pair_tok_ = p_meta.alloc<uint32_t>(256u, 4u);
        h_p_pair_w_ = p_meta.alloc<float>(256u, 4u);
        EXTENSA_ASSERT(p_meta.used() == kMetaBytes);
    }
    seq_.h_kv_page_ptrs = pinned.alloc<uint8_t*>(kMaxKvPages, 256u);
    seq_.h_idx_page_ptrs = pinned.alloc<uint8_t*>(kMaxKvPages, 256u);
    h_b_q8_pkt_ = pinned.alloc_bytes(static_cast<uint64_t>(kMaxDecodeChunk) * (S::kHiddenSize >> 4) * 24u, 256u);
    h_b_cpu_out_f16_ = pinned.alloc<uint16_t>(static_cast<uint64_t>(kMaxDecodeChunk) * S::kHiddenSize, 256u);
    EXTENSA_ASSERT(pinned.used() <= kPinnedScratchBytes);

    h_promo_bounce_ = hb + kPinnedScratchBytes;
    for (uint32_t p = 0; p < kPromoRing; ++p) {
        promo_ring_[p].h_bounce = h_promo_bounce_ + static_cast<uint64_t>(p) * slot_bytes;
    }

    // 5. Initialize VRAM expert cache (Stage 4 C1+C5+C6: indexed binary min-heap + idle-DDR5 burst, no dead slot_ref_bit_)
    expert_to_slot_.assign(S::kTotalExperts, -1);
    slot_to_expert_.assign(shared_.w->expert_cache_slots, -1);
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
    promo_max_burst_ = 72u;
    lrfu_policy_.reset(S::kTotalExperts, shared_.w->expert_cache_slots);
    promo_queue_.clear();
    promo_queue_.reserve(160);
    promo_backlog_.clear();
    promo_backlog_.reserve(kMaxPromoBacklog);
    promo_queued_bit_.assign(S::kTotalExperts, 0);
    expert_last_miss_step_.assign(S::kTotalExperts, 0u);
    for (auto& log : round_layer_log_) log.valid = 0u;
    round_log_has_pending_ = false;
    round_bookkeep_counter_ = 0u;
    {
        DeviceInfo dev{};
        std::string derr;
        if (query_device_info(0, dev, derr)) {
            pcie_base_burst_ = calibrate_pcie_base_burst(dev.pcie_gen, dev.pcie_width);
            std::fprintf(stderr,
                         "[extensa] pcie calibration: ep_max=Gen%d up_max=Gen%d cur=Gen%d -> eff=Gen%d x%d base_burst=%u\n",
                         dev.pcie_ep_max_gen, dev.pcie_up_max_gen, dev.pcie_cur_gen,
                         dev.pcie_gen, dev.pcie_width, pcie_base_burst_);
            const double sm_ratio = 26.0 / static_cast<double>(std::max(8, dev.sm_count));
            gpu_base_ms_ = 0.025;
            gpu_per_hit_ms_ = std::clamp(0.0065 * sm_ratio, 0.002, 0.025);
        } else {
            pcie_base_burst_ = 18u;
            gpu_base_ms_ = 0.025;
            gpu_per_hit_ms_ = 0.0065;
        }
    }
    pending_round_promos_.clear();
    in_place_round_promos_.clear();
    // Upper bound per round: kMaxDecodePciePerLayer in-place promotions per layer, so push_back never reallocates.
    in_place_round_promos_.reserve(static_cast<size_t>(kMaxDecodePciePerLayer) * Qwen4A3BShape::kNumLayers);

    if (shared_.w->expert_cache_slots >= S::kTotalExperts && shared_.w->pinned_experts.host_base() != nullptr) {
        const uint64_t total_exp_bytes = static_cast<uint64_t>(S::kTotalExperts) * slot_bytes;
        const bool was_file_backed = shared_.w->pinned_experts.is_file_backed();
        if (was_file_backed) {
            // Chunked readahead + upload so a 24+ GB GPU + 16 GB RAM host avoids 4 KiB MADV_RANDOM faults.
            const uint64_t chunk_bytes = 32ull * slot_bytes;
            for (uint64_t off = 0; off < total_exp_bytes; off += chunk_bytes) {
                const uint64_t cur = std::min(chunk_bytes, total_exp_bytes - off);
                shared_.w->pinned_experts.advise_willneed(off, cur);
                if (off + cur < total_exp_bytes) {
                    shared_.w->pinned_experts.advise_willneed(off + cur, std::min(chunk_bytes, total_exp_bytes - (off + cur)));
                }
                if (!cuda_copy_h2d(shared_.w->expert_cache_vram.base() + off, shared_.w->pinned_experts.host_base() + off, cur, err)) {
                    return false;
                }
            }
            // Drop duplicate OS page cache for all VRAM-resident experts.
            shared_.w->pinned_experts.advise_dontneed(0ull, total_exp_bytes);
        } else if (!shared_.w->pinned_experts.copy_h2d(shared_.w->expert_cache_vram.base(), 0ull, total_exp_bytes, err)) {
            return false;
        }
        for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
            if (shared_.w->is_expert_cpu_only(gid)) {
                // Rare SC6 outlier expert (span > 63): keep CPU-only with full 8-bit side table (0.0000 KLD).
                expert_to_slot_[gid] = -1;
                slot_to_expert_[gid] = -1;
            } else {
                expert_to_slot_[gid] = static_cast<int32_t>(gid);
                slot_to_expert_[gid] = static_cast<int32_t>(gid);
            }
        }
        free_slot_cursor_ = S::kTotalExperts;
        if (d_expert_to_slot_ != nullptr) {
            if (!cuda_copy_h2d(d_expert_to_slot_, expert_to_slot_.data(), S::kTotalExperts * sizeof(int32_t), err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        heap_rebuild();
        // B3: On 24+ GB GPUs with zero SC6 outliers and >= reserve surplus slots above all 10,240 experts,
        // release the 16.88 GiB host expert arena immediately after VRAM upload and cap VRAM KV pages to
        // (surplus - reserve) so the reserve stays free for GPU mega-batch prefill and vision encoding
        // and resident experts are never evicted without host backing.
        const uint32_t slots_pp = kv_slots_per_page();
        // Release only at all_vram_host_release_min_slots() (10,240 experts + 1,024 reserve + >= 1 KV page), the same
        // boundary config.cpp uses for the SC6 auto-off, so kv_vram_cap_pages() >= 1 whenever the host arena is gone.
        const uint32_t reserve = all_vram_prefill_reserve_slots();
        if (shared_.w->expert_cache_slots >= all_vram_host_release_min_slots(slots_pp) && shared_.w->sc6_outlier_count == 0u) {
            const uint32_t surplus_slots = shared_.w->expert_cache_slots - S::kTotalExperts;
            const uint32_t kv_surplus_pages = (surplus_slots - reserve) / slots_pp;
            EXTENSA_ASSERT(kv_surplus_pages >= kMinAllVramKvPages);
            vram_kv_page_cap_ = std::min<uint32_t>(vram_kv_page_cap_, kv_surplus_pages);
            if (kv_surplus_pages >= kMinAllVramKvPages && vram_kv_page_cap_ >= kMinAllVramKvPages) {
                shared_.w->pinned_experts.release();
            }
        }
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
#ifdef ENABLE_EXPERIMENTAL_VK_IGPU
    {
        bool want_igpu = shared_.cfg.igpu_enabled;
        igpu_min_u_ = shared_.cfg.igpu_min_u;
        igpu_frac_ = shared_.cfg.igpu_frac;
        // VK_EXT_external_memory_host imports anonymous host RAM; a file-backed expert store cannot be imported.
        if (want_igpu && shared_.w->pinned_experts.is_file_backed()) {
            std::fprintf(stderr, "[extensa] iGPU MoE co-processor disabled: not supported with --expert-store mmap\n");
            want_igpu = false;
        }
        if (want_igpu && shared_.w->pinned_experts.host_base() != nullptr && shared_.w->expert_cache_slots < S::kTotalExperts) {
            std::string igpu_info;
            if (dev_.vk_igpu.init(shared_.w->pinned_experts.host_base(), shared_.w->pinned_experts.capacity(), igpu_info)) {
                igpu_enabled_ = true;
                std::fprintf(stderr, "[extensa] iGPU MoE co-processor: %s (min_u=%u, frac=%.2f)\n",
                             igpu_info.c_str(), igpu_min_u_, igpu_frac_);
            }
        }
    }
#endif  // ENABLE_EXPERIMENTAL_VK_IGPU

    // 6. Initialize direct-mapped in-RAM PLE row cache (256 MiB on >= 48 GiB RAM with RAM experts unless --direct-ple,
    //    64 MiB on >= 24 GiB, else 8 MiB; 1..256 MiB power-of-2)
    uint32_t req_ple_mb = ple_cache_mb;
    if (req_ple_mb == 0u) {
        uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
        compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
        req_ple_mb = (!direct_ple_explicit && high_ram_ple_host(shared_.w->expert_store.mode == ExpertStoreMode::Mmap))
                         ? PleCacheLayout::kMaxMb
                         : default_ple_cache_mb_for_host_ram(mem_tot);
        if (shared_.cfg.ple_cache_mb_explicit && shared_.cfg.ple_cache_mb_override >= 1u) {
            req_ple_mb = std::min<uint32_t>(shared_.cfg.ple_cache_mb_override, PleCacheLayout::kMaxMb);
        }
    }
    ple_cache_layout_ = compute_ple_cache_layout(req_ple_mb);
#ifndef _WIN32
    // 6b. RAM-resident PLE on high-RAM hosts (buffered PLE only; never --direct-ple / dump-logits / mmap experts).
    //     Runs after the optional 16.88 GiB host expert arena release above, so the page-cache warmer never contends
    //     with weight load. Fetches stay on io_uring until the warmer (or the mincore probe) marks the table resident.
    if (!direct_ple_explicit && !shared_.w->ple.direct_io_requested && !shared_.w->ple.paths.empty() &&
        high_ram_ple_host(shared_.w->expert_store.mode == ExpertStoreMode::Mmap)) {
        std::string map_err;
        if (shared_.w->ple.open_ram_mappings(shared_.w->ple.paths, map_err)) {
            shared_.w->ple.start_ram_warm();
        } else {
            std::fprintf(stderr, "[extensa] PLE: RAM mapping unavailable (%s); using io_uring reads\n", map_err.c_str());
        }
    }
#endif
    ple_cache_tags_.assign(ple_cache_layout_.entries, UINT64_MAX);
    ple_cache_data_.resize(static_cast<size_t>(ple_cache_layout_.entries) * S::kPleRowDim);
#ifndef _WIN32
    decode_ple_ = std::make_unique<DecodePleBatch>();
#endif

    // 7. Initialize Vision config metadata (0 VRAM / 0 weight RAM until first image is processed)
    if (!shared_.w->model_dir.empty()) {
        std::string verr;
        if (!vision_.init(shared_.w->model_dir, verr)) {
            std::fprintf(stderr, "[extensa] vision config warning: %s\n", verr.c_str());
        }
    }

    bind_owner_thread();
    return reset(err);
}

bool Qwen4Engine::wait_commit_on_stream(std::string& err) {
    if (!dev_.commit_pending) return true;
    if (!cuda_stream_wait_event(dev_.stream, dev_.ev_commit_done, err)) return false;
    dev_.commit_pending = false;
    return true;
}

bool Qwen4Engine::sync_commit_stream(std::string& err) {
    if (!dev_.commit_stream) {
        dev_.commit_pending = false;
        return true;
    }
    if (!cuda_stream_sync(dev_.commit_stream, err)) return false;
    dev_.commit_pending = false;
    return true;
}

bool Qwen4Engine::sam_query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const {
    return seq_.online_sam.query_longest_suffix(anchor_tok, out_match_pos, out_match_len);
}

bool Qwen4Engine::sam_query_suffix_after(int32_t anchor_tok, int32_t next_tok,
                                         int32_t& out_match_pos, uint32_t& out_match_len) const {
    return seq_.online_sam.query_suffix_after(anchor_tok, next_tok, out_match_pos, out_match_len);
}

void Qwen4Engine::ngram_clear() {
    seq_.online_sam.clear();
}

void Qwen4Engine::ngram_index_range(size_t begin_idx, size_t end_idx) {
    seq_.online_sam.index_range(seq_.history_tokens, begin_idx, end_idx);
}

void Qwen4Engine::ngram_rebuild() {
    seq_.online_sam.rebuild(seq_.history_tokens);
}

bool Qwen4Engine::salvage_decode_abort(const std::vector<int32_t>& prompt, const std::vector<int32_t>& generated,
                                      std::string& err) {
    assert_gpu_owner_thread();
    if (seq_.engine_state != EngineState::Clean || seq_.has_multimodal_history || !cuda_is_healthy() ||
        !matches_decode_history(seq_.history_tokens, prompt, generated) ||
        seq_.pos <= 0 || static_cast<size_t>(seq_.pos) != seq_.history_tokens.size() || seq_.history_tokens.size() > shared_.max_ctx ||
        seq_.prev_tok1 != seq_.history_tokens.back() ||
        (seq_.history_tokens.size() >= 2u && seq_.prev_tok2 != seq_.history_tokens[seq_.history_tokens.size() - 2]) ||
        (has_drafter() && !shared_.drafter->ring_matches_position(seq_.pos))) return false;
    const uint32_t pages = 1u + (static_cast<uint32_t>(seq_.pos) - 1u) / kernels::QsaKvView::kPageTokens;
    if (pages > seq_.allocated_kv_pages || pages > seq_.kv_pages.size()) return false;
    for (uint32_t p = 0; p < pages; ++p) {
        if (!seq_.kv_pages[p].dev_ptr && seq_.kv_pages[p].nvme_slot < 0) return false;
    }
    if (!sync_commit_stream(err) || (has_drafter() && !shared_.drafter->flush_pending_commit(dev_.stream, err)) ||
        !drain_round_promotions(true, err) || !cuda_stream_sync(dev_.copy_stream, err) ||
        !cuda_stream_sync(dev_.stream, err) || !cuda_is_healthy()) return false;
    seq_.engine_state = EngineState::SalvagedAbort;
    return true;
}

bool Qwen4Engine::reset(std::string& err) {
    assert_gpu_owner_thread();
    MutationGuard guard(seq_.engine_state, EngineState::Clean);
    if (!sync_commit_stream(err)) return false;
    if (!release_all_batch_slots(err)) return false;
    if (!flush_deferred_borrowed_slots(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    promo_wait_recorded_ = false;
    dev_.arm_probe_pending = false;
    dev_.arm_probe_hits = 0u;
    round_log_has_pending_ = false;
    for (auto& log : round_layer_log_) log.valid = 0u;
    in_place_round_promos_.clear();
    seq_.suffix_req_buf.clear();
    seq_.suffix_req_last_pos = -1;
    seq_.pos = 0;
    seq_.rope_delta = 0;
    seq_.has_multimodal_history = false;
    seq_.history_image_spans.clear();
    seq_.prev_tok1 = -1;
    seq_.prev_tok2 = -1;
    seq_.draft_oov_rej = 0;
    seq_.draft_oov_rounds = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    seq_.history_tokens.clear();
    ngram_clear();
    // Phase 13A: Reclaim oversized SAM / history vectors after long 256K-1M runs (without churning small chats).
    if (seq_.history_tokens.capacity() > 32768u) {
        std::vector<int32_t>().swap(seq_.history_tokens);
    }
    seq_.online_sam.shrink_if_large();
    if (!release_kv_pages(err, /*reclaim_host_pool=*/true)) return false;
    if (seq_.d_state_base != nullptr && seq_.state_zero_bytes > 0u) {
        if (!cuda_memset_zero_async(seq_.d_state_base, seq_.state_zero_bytes, dev_.stream, err)) return false;
    }
    if (shared_.drafter) {
        if (!shared_.drafter->reset(dev_.stream, err)) return false;
    }
    if (dev_.stream != nullptr || seq_.d_state_base != nullptr || shared_.drafter != nullptr) {
        if (!cuda_stream_sync(dev_.stream, err)) return false;
    }
    if (dev_.device_join.h_arena != nullptr) {
        for (int i = 0; i < 2; ++i) {
            dev_.device_join.h_arena->slots[i].gpu_router_seq = 0u;
            dev_.device_join.h_arena->slots[i].gpu_q8_done = 0u;
            dev_.device_join.slot_seq[i] = 0u;
            dev_.device_join.slot_q8_target[i] = 0u;
        }
    }
    guard.commit();
    EXTENSA_ASSERT(seq_.pos == 0 && seq_.history_tokens.empty() && seq_.engine_state == EngineState::Clean);
    return true;
}

}  // namespace extensa::models::qwen4_moe
