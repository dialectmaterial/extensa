#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/w5_fusions.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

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
#include <numeric>
#include <thread>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::models::qwen4_moe {

// Wave 5B: EXTENSA_W5_F1..F6 switches -- parsed EXACTLY ONCE by w5_fusions_init() (called from
// Qwen4Engine::init); the token loop only reads the cached struct. unset/empty = off, "0" = off.
namespace {
bool read_w5_env(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}
}  // namespace

const W5FusionSwitches& w5_fusion_switches() {
    static const W5FusionSwitches switches{
        read_w5_env("EXTENSA_W5_F1"), read_w5_env("EXTENSA_W5_F2"),
        read_w5_env("EXTENSA_W5_F3"), read_w5_env("EXTENSA_W5_F4"),
        read_w5_env("EXTENSA_W5_F5"), read_w5_env("EXTENSA_W5_F6"),
    };
    return switches;
}

void w5_fusions_init() {
    (void) w5_fusion_switches();
}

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
    if (oom && w_ != nullptr && !w_->pinned_experts.is_file_backed() && w_->pinned_experts.pinned_bytes() > 0) {
        auto& arena = w_->pinned_experts;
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
    static const bool enabled = read_w5_env("EXTENSA_UNIFIED_SPEC_GRAPH");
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
    // Greedy + ReAnchor conflict: the legacy greedy ReAnchor recorder reads the host argmax D2H,
    // which the unified path does not perform; those rounds stay legacy.
    if (in.greedy_reanchor_conflict) return false;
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
    if (commit_stream_) {
        std::string ignore_err;
        (void) cuda_stream_sync(commit_stream_, ignore_err);
    }
    if (stream_) {
        std::string ignore_err;
        (void) cuda_stream_sync(stream_, ignore_err);
    }
    if (moe_aux_stream_) {
        std::string ignore_err;
        (void) cuda_stream_sync(moe_aux_stream_, ignore_err);
    }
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
    if (h_w5c_params_ && drafter_ != nullptr) {
        drafter_->disarm_unified_reseed();
        drafter_->set_unified_embed_table(nullptr);
    }
    if (h_w5c_params_) { cuda_free_pinned_small(h_w5c_params_); h_w5c_params_ = nullptr; }
    commit_pending_ = false;
    decode_graphs_.release();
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
    if (ev_moe_fork_) { cuda_event_destroy(ev_moe_fork_); ev_moe_fork_ = nullptr; }
    if (ev_moe_join_) { cuda_event_destroy(ev_moe_join_); ev_moe_join_ = nullptr; }
    if (ev_ple_h2d_) { cuda_event_destroy(ev_ple_h2d_); ev_ple_h2d_ = nullptr; }
    ple_h2d_recorded_ = false;  // stream_ was synced above: no H2D from h_b_ple_fp8_ is in flight
    if (ev_arm_start_) { cuda_event_destroy(ev_arm_start_); ev_arm_start_ = nullptr; }
    if (ev_arm_end_) { cuda_event_destroy(ev_arm_end_); ev_arm_end_ = nullptr; }
    arm_probe_pending_ = false;
    arm_probe_hits_ = 0u;
    if (ev_router_) { cuda_event_destroy(ev_router_); ev_router_ = nullptr; }
    for (auto& ps : promo_ring_) {
        if (ps.ev_wait) { cuda_event_destroy(ps.ev_wait); ps.ev_wait = nullptr; }
        if (ps.ev_done) { cuda_event_destroy(ps.ev_done); ps.ev_done = nullptr; }
        ps.active = false;
    }
    if (moe_aux_stream_) { cuda_stream_destroy(moe_aux_stream_); moe_aux_stream_ = nullptr; }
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
    h_kv_page_ptrs_ = nullptr;
    h_idx_page_ptrs_ = nullptr;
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
    for (auto& pm : kv_pages_) {
        if (pm.host_ptr) {
            cuda_free_pinned_small(pm.host_ptr);
            pm.host_ptr = nullptr;
        }
        if (pm.idx_host_ptr) {
            cuda_free_pinned_small(pm.idx_host_ptr);
            pm.idx_host_ptr = nullptr;
        }
    }
    kv_pages_.clear();
    trim_host_kv_pool(0u);
    release_nvme_stage_chunks();
    close_nvme_spill_file();
    nvme_page_layer_to_slot_.clear();
    h_nvme_cells_buf_.clear();
    h_nvme_spill_bounce_.clear();
    nvme_page_mask_.fill(0ull);
    nvme_spilled_pages_ = 0;
    nvme_next_slot_ = 0;
    host_kv_pages_ = 0;
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = 0;
    idx_scores_dyn_vram_.release();
    d_idx_scores_ = nullptr;
    d_idx_scores_static_ = nullptr;
    d_idx_scores_static_cap_blocks_ = 0;
    d_idx_scores_cap_blocks_ = 0;
    d_idx_scores_borrowed_slots_ = 0;
    radix_cache_.clear();
    disk_cache_.close();
    in_place_round_promos_.clear();
    d_decode_pcie_stage_ = nullptr;
    d_p_unique_slots_ = nullptr;
    d_p_unique_off_ = nullptr;
    d_p_unique_cnt_ = nullptr;
    d_p_pair_tok_ = nullptr;
    d_p_pair_w_ = nullptr;
    d_expert_to_slot_ = nullptr;
    d_num_unique_hits_ = nullptr;
    d_state_base_ = nullptr;
    d_small_state_base_ = nullptr;
    d_idx_tail_base_ = nullptr;
    d_gdn_state_.fill(nullptr);
    d_gdn_conv_hist_.fill(nullptr);
    d_ple_hist_ = nullptr;
    d_idx_tail_.fill(nullptr);
    d_kv_page_ptrs_ = nullptr;
    d_idx_page_ptrs_ = nullptr;
    d_emb_bf16_ = nullptr;
    d_R_ = nullptr;
    d_xn_ = nullptr;
    d_hc_lo_ = nullptr;
    d_hc_gate_ = nullptr;
    d_hc_inject_ = nullptr;
    d_mixed_ = nullptr;
    d_block_out_ = nullptr;
    d_w5_f1_r_ = nullptr;
    d_w5_f1_inj_ = nullptr;
    d_w5_router_done_ = nullptr;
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
    d_b_w5_f1_r_ = nullptr;
    d_b_w5_f1_inj_ = nullptr;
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
    state_zero_bytes_ = 0;
    gdn_state_total_bytes_ = 0;
    small_state_bytes_ = 0;
    idx_tail_total_bytes_ = 0;
    runtime_vram_.release();
    vk_igpu_.release();
    // Join the PLE page-cache warmer and drop its mappings before releasing the weights: idle-sleep teardown/wake
    // never races a thread, and a Qwen4Weights reused with direct_ple_explicit=true never keeps stale RAM mappings
    // (init() re-opens and re-probes them when the RAM-resident policy still applies).
    if (w_ != nullptr) w_->ple.close_ram_mappings();
    w_ = nullptr;
    drafter_ = nullptr;
}

bool Qwen4Engine::init(Qwen4Weights* weights,
                       uint32_t max_ctx,
                       std::string& err,
                       DFlash2Drafter* drafter,
                       uint64_t vram_headroom_mib,
                       uint32_t ple_cache_mb,
                       bool q4_kv,
                       bool direct_ple_explicit) {
    using S = Qwen4A3BShape;
    release();
    w_ = weights;
    drafter_ = (drafter && drafter->is_loaded()) ? drafter : nullptr;
    max_ctx_ = max_ctx;
    q4_kv_ = q4_kv || (w_ != nullptr && w_->q4_kv);
    // Wave 5B: read EXTENSA_W5_F1..F6 once here (before any W5 scratch allocation); never in the loop.
    w5_fusions_init();
    // Wave 5C: read EXTENSA_UNIFIED_SPEC_GRAPH once here (same discipline); never in the loop.
    unified_spec_graph_init();

    // Prime the shared draft settings before either cost model runs.
    adaptive_v_mode_ = SpecCostModel::adaptive_v_mode();
    draft_scale_ = draft_shaping_scale();
    draft_top_p_ = draft_shaping_top_p();
    trim_override_ = all_vram_trim_override();
    (void) ReAnchorState::enabled();
    sam_skip_on_ = SamSkipController::env_enabled();
    sam_min_match_ = SamSkipController::env_min_match();
    sam_min_explicit_ = SamSkipController::env_min_match_explicit();
    if (!spec_relaxed_override_) spec_relaxed_ = spec_relaxed_from_env();
    // Even an empty override disables automatic vocabulary expansion.
    draft_vocab_explicit_ = std::getenv("EXTENSA_DRAFT_VOCAB") != nullptr;
    if (const char* e = std::getenv("EXTENSA_DETERMINISTIC_PREFILL"); e && e[0] != '\0') {
        deterministic_prefill_ = std::atoi(e) != 0;
    }

    if (!cuda_stream_create(stream_, err)) return false;
    if (!cuda_stream_create(copy_stream_, err)) return false;
    if (!cuda_stream_create(commit_stream_, err)) return false;
    // Prime the per-device large-Blackwell grid hint unconditionally (the drafter and screened lm_head paths also
    // prime it, but no-drafter + unscreened runs would otherwise keep the small HC grid on RTX 5090-class GPUs).
    ops::cache_decode_grid_hint();
    suffix_cache_.cache_env_setting();
    (void) device_join_spin_us();
    (void) ops::moe_stream8_enabled();
    (void) ops::pdl_early_trigger_enabled();
    (void) ops::lmhead_topk_pipe_enabled();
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
    // Shared-expert graph branch stream/events: large Blackwell only (never created on 8 GB hybrid GPUs).
    if (ops::large_blackwell_decode()) {
        if (!cuda_stream_create(moe_aux_stream_, err)) return false;
        if (!cuda_event_create_disable_timing(ev_moe_fork_, err)) return false;
        if (!cuda_event_create_disable_timing(ev_moe_join_, err)) return false;
    }
    if (!cuda_event_create_disable_timing(ev_ple_h2d_, err)) return false;
    ple_h2d_recorded_ = false;
    if (!cuda_event_create(ev_arm_start_, err)) return false;
    if (!cuda_event_create(ev_arm_end_, err)) return false;
    arm_probe_pending_ = false;
    arm_probe_hits_ = 0u;
    commit_pending_ = false;
    if (!decode_graphs_.init(err)) return false;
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
    const uint64_t slot_bytes = (w_ != nullptr) ? w_->expert_layout.slot_bytes : S::kExpertSlotBytes;
    // Deliverable 3: Best-effort 2 MiB Transparent Hugepages (EXTENSA_CPU_THP=1 default) on RAM expert arena.
    if (w_ != nullptr && w_->pinned_experts.host_base() != nullptr && !w_->pinned_experts.is_file_backed()) {
        (void) w_->pinned_experts.apply_cpu_thp(cpu_thp_enabled());
    }
    // Load-verified 1-bit no_subnorm_scales fast F16C scale decode stamp (~15 ms across 10,240 experts in RAM).
    // Skipped for read-only file-backed mmap expert stores AND for SC6 arenas (already scanned/stamped during SC6 pack!).
    if (w_ != nullptr && w_->pinned_experts.host_base() != nullptr && !w_->pinned_experts.is_file_backed() &&
        !w_->expert_layout.sc6 &&
        w_->pinned_experts.capacity() >= static_cast<uint64_t>(S::kTotalExperts) * slot_bytes &&
        cpu_pool_.fast_scales_enabled()) {
        ops::stamp_all_expert_scale_flags(
            w_->pinned_experts.host_base(), slot_bytes, S::kTotalExperts,
            w_->expert_layout.gate_scale_off, w_->expert_layout.gate_scale_bytes,
            w_->expert_layout.up_scale_off, w_->expert_layout.up_scale_bytes,
            w_->expert_layout.down_scale_off, w_->expert_layout.down_scale_bytes,
            w_->expert_layout.meta_off, cpu_pool_.active_threads());
    }

    // Compute exact runtime VRAM requirement (Phase 9B FP16 transposed GDN state halves 60 -> 30 MiB!).
    gdn_state_fp16_ = true;
    const uint64_t gdn_state_elem_bytes = gdn_state_fp16_ ? sizeof(uint16_t) : sizeof(float);
    const uint64_t gdn_state_per_layer =
        static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * gdn_state_elem_bytes;
    const uint64_t gdn_hist_per_layer = static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float);
    const uint64_t idx_tail_per_layer = 3ull * S::kIdxHeadDim * sizeof(float);

    max_kv_pages_ = std::max<uint32_t>(1u, (max_ctx_ + kernels::QsaKvView::kPageTokens - 1u) / kernels::QsaKvView::kPageTokens);
    if (max_kv_pages_ > kMaxKvPages) {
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
    const uint32_t static_idx_ctx = std::min<uint32_t>(max_ctx_, kStaticIdxScoresMaxCtx);
    const uint64_t static_idx_blocks =
        (static_cast<uint64_t>(static_idx_ctx) + S::kIdxCompressRatio - 1u) / S::kIdxCompressRatio + 2u;
    d_idx_scores_static_cap_blocks_ = static_idx_blocks + 1024u;
    const uint64_t idx_scores_bytes =
        align_up(static_cast<uint64_t>(kMaxLogitsRows) * d_idx_scores_static_cap_blocks_ * sizeof(float), 256);
    vram_reclaim_ = vram_reclaim_enabled();
    decode_pcie_min_cnt_ = 4u;
    bool will_all_vram = (w_->expert_cache_slots >= S::kTotalExperts);
    if (!will_all_vram && w_->expert_cache_vram.base() == nullptr) {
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
        static_cast<uint64_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize * sizeof(float);
    const bool widen_logits_for_b1_screen = (ops::large_blackwell_decode() && drafter_ == nullptr &&
                                             will_all_vram && ops::screened_lmhead_enabled() && !blas_.is_sm61());
    logits_alloc_bytes_ = static_cast<size_t>(
        widen_logits_for_b1_screen
            ? std::max<uint64_t>(base_logits_bytes,
                                 ops::gemv_q6_lmhead_screen_scratch_bytes(S::kVocabSize, S::kHiddenSize, 1u))
            : base_logits_bytes);
    const uint64_t logits_bytes = align_up(static_cast<uint64_t>(logits_alloc_bytes_), 256);
    const bool want_decode_pcie_stage = (drafter_ != nullptr && decode_pcie_min_cnt_ > 0u && !will_all_vram);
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
    // Stage 4 R4 + Stage 6A: Immutable conv/PLE verify replay allows V=16 without 46.6 MiB snapshot blowup,
    // and SAM V=9..16 uses fused argmax so d_logits_ stays capped at kMaxLogitsRows=8 rows!
    // Note: d_verify_gdn_conv_in_ stays sized at kMaxVerifyWindow (16) until engine_decode.cpp adopts a
    // dynamic conv stride + rare SAM V=9..16 tail-slot borrow (never risk OOB write!).
    const uint64_t verify_gdn_qkv_bytes = vram_reclaim_
        ? 0ull
        : align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256);
    const uint64_t verify_misc_bytes = vram_reclaim_ ? (640ull << 10) : (512ull << 10);
    const uint64_t verify_extra_bytes = drafter_ ? (
        (kMaxVerifyWindow - 1u) * align_up(idx_tail_total, 256) +
        align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(kMaxVerifyWindow) * S::kHcStreamDim * sizeof(float), 256) +
        verify_gdn_qkv_bytes +
        2u * align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads * sizeof(float), 256) +
        logits_bytes +
        pcie_stage_bytes +
        verify_misc_bytes) : logits_bytes;
    // Stage 4 R2+R3+R5 + Reclaim V2: Exact scratch sizing (~4.68 MiB non-verify scratch used -> 4.875 MiB cap with >=240 KiB margin).
    const uint64_t base_scratch_bytes = vram_reclaim_ ? (4992ull << 10) : (6656ull << 10);
    // Wave 5B Gate-1 B1: budget the W5 scratch buffers that section 3 allocates from runtime_vram_
    // ONLY when their switch is on (F1 ping-pong R/inject pair at kHcStreamDim/kHcCount, F2 router
    // retirement counter). Each goes through runtime_vram_.alloc(..., 256) / alloc_f32, so budget
    // every buffer with align_up(..., 256). All switches off -> 0 B delta (byte-identical budget).
    // F3..F6 reuse existing decode scratch buffers and need no dedicated allocation (see
    // w5_fusions.hpp); the F6 screened lm_head chain fits the already-sized d_logits_ screen scratch.
    const auto& w5sw = w5_fusion_switches();
    const bool budget_f1 = w5sw.f1 && ops::large_blackwell_decode();
    const bool budget_f2 = w5sw.f2 && ops::large_blackwell_decode();
    // The expert cache is sized after the runtime arena. Budget from the same
    // estimate as the flat path, then require actual capacity before allocating.
    const bool budget_w5c = unified_spec_graph_enabled() && drafter_ && will_all_vram &&
                            gdn_state_fp16_ && !w_->sc6_outlier_count && ops::large_blackwell_decode();
    const uint64_t w5_scratch_bytes =
        (budget_f1
             ? (align_up(static_cast<uint64_t>(S::kHcStreamDim) * sizeof(float), 256) +
                align_up(static_cast<uint64_t>(S::kHcCount) * sizeof(float), 256) +
                align_up(8ull * S::kHcStreamDim * sizeof(float), 256) +
                align_up(8ull * S::kHcCount * sizeof(float), 256))
             : 0ull) +
        (budget_f2 ? align_up(static_cast<uint64_t>(4), 256) : 0ull) +
        // Wave 5C: persistent VerifyAcceptParams slot + per-QSA-layer commit descriptors, allocated
        // ONLY when EXTENSA_UNIFIED_SPEC_GRAPH is on (zero VRAM delta when off).
        (budget_w5c
             ? (align_up(static_cast<uint64_t>(sizeof(kernels::VerifyAcceptParams)), 256) +
                align_up(static_cast<uint64_t>(S::kNumQsaLayers) * sizeof(kernels::QsaLayerCommitDesc), 256))
             : 0ull);
    const uint64_t scratch_bytes = base_scratch_bytes + idx_scores_bytes + verify_extra_bytes + w5_scratch_bytes;
    const uint64_t total_runtime = total_state_bytes + scratch_bytes;

    if (!runtime_vram_.init(total_runtime, err)) return false;

    // 1. Recurrent states: contiguous GDN states, then contiguous small states (conv_hist[0..29], ple_hist, idx_tail[0..9]).
    d_state_base_ = runtime_vram_.base();
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_state_[i] = runtime_vram_.alloc(gdn_state_per_layer, 256);
    }
    const uint64_t gdn_layer_stride_bytes = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(static_cast<uint8_t*>(d_gdn_state_[1]) - static_cast<uint8_t*>(d_gdn_state_[0]))
        : gdn_state_per_layer;
    gdn_state_layer_stride_elems_ = gdn_layer_stride_bytes / gdn_state_elem_bytes;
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
        nvme_spill_enabled_ = true;
        if (const char* env_ns = std::getenv("EXTENSA_KV_NVME_SPILL")) {
            if (env_ns[0] == '0' && env_ns[1] == '\0') nvme_spill_enabled_ = false;
        }
        expert_pin_initial_cap_bytes_ = (w_->pinned_experts.host_base() != nullptr)
                                            ? w_->pinned_experts.pinned_bytes()
                                            : 0ull;
        host_kv_page_cap_ = UINT32_MAX;  // auto: spill only when MemAvailable < 4 GiB headroom
        if (const char* env_hc = std::getenv("EXTENSA_KV_HOST_CAP_PAGES"); env_hc && env_hc[0] != '\0') {
            const int v = std::atoi(env_hc);
            if (v >= 0) host_kv_page_cap_ = static_cast<uint32_t>(v);
        }
        host_kv_pages_ = 0;
        nvme_spilled_pages_ = 0;
        nvme_next_slot_ = 0;
        nvme_page_mask_.fill(0ull);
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
    d_idx_scores_static_ = alloc_f32(static_cast<uint64_t>(kMaxLogitsRows) * d_idx_scores_static_cap_blocks_);
    d_idx_scores_ = d_idx_scores_static_;
    d_idx_scores_cap_blocks_ = d_idx_scores_static_cap_blocks_;
    d_idx_scores_borrowed_slots_ = 0u;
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

    d_logits_ = static_cast<float*>(runtime_vram_.alloc(static_cast<uint64_t>(logits_alloc_bytes_), 256));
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
        d_verify_gdn_qkv_ = vram_reclaim_
            ? nullptr
            : alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim);
        d_gdn_conv_w_ptrs_ = static_cast<const float**>(
            runtime_vram_.alloc(static_cast<uint64_t>(S::kNumGdnLayers) * sizeof(const float*), 256));
        {
            std::array<const float*, S::kNumGdnLayers> h_conv_ptrs{};
            uint32_t gi = 0u;
            for (uint32_t l = 0u; l < S::kNumLayers && gi < S::kNumGdnLayers; ++l) {
                if (!w_->layers[l].is_qsa) h_conv_ptrs[gi++] = w_->layers[l].gdn_conv1d;
            }
            if (!cuda_copy_h2d(d_gdn_conv_w_ptrs_, h_conv_ptrs.data(), h_conv_ptrs.size() * sizeof(const float*), err)) {
                return false;
            }
        }
        d_verify_gdn_gate_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_gdn_beta_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_qsa_idx_k_ = alloc_f32(static_cast<uint64_t>(S::kNumQsaLayers) * kMaxVerifyWindow * S::kIdxHeadDim);
        d_verify_argmax_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxVerifyWindow * sizeof(int32_t), 256));
        d_verify_res_ = static_cast<kernels::VerifyAcceptResult*>(runtime_vram_.alloc(sizeof(kernels::VerifyAcceptResult), 256));
        d_verify_draft_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxDraftRows * sizeof(int32_t), 256));
        d_pen_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxGpuPenUnique) * sizeof(int32_t), 256));
        d_pen_counts_ = static_cast<uint32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxGpuPenUnique) * sizeof(uint32_t), 256));
        if (decode_pcie_stage_slots_ > 0u) {
            if (alias_pcie_stage_in_logits) {
                EXTENSA_ASSERT(d_logits_ != nullptr);
                EXTENSA_ASSERT(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes <= logits_bytes);
                d_decode_pcie_stage_ = reinterpret_cast<uint8_t*>(d_logits_);
            } else {
                d_decode_pcie_stage_ = static_cast<uint8_t*>(
                    runtime_vram_.alloc(static_cast<uint64_t>(decode_pcie_stage_slots_) * slot_bytes, 256));
            }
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

    // Batched chunk/verify scratch (Stage 4 R2+R5: NO permanent 32 MiB d_w_bf16_scratch_; B=16 activations!)
    d_x_bf16_scratch_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim * 2u, 256));
    d_b_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize * 2u, 256));
    d_b_ple_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kPleEmbedDim, 256));
    d_b_R_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_xn_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_lo_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcLowRank);
    d_b_hc_gate_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_inject_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcCount);
    // Wave 5B W5 scratch: allocated ONLY when the matching switch is on (zero VRAM delta when all off).
    {
        if (budget_f1) {
            d_w5_f1_r_ = alloc_f32(S::kHcStreamDim);
            d_w5_f1_inj_ = alloc_f32(S::kHcCount);
            d_b_w5_f1_r_ = alloc_f32(8ull * S::kHcStreamDim);
            d_b_w5_f1_inj_ = alloc_f32(8ull * S::kHcCount);
        }
        if (budget_f2) {
            // Fused BF16 router retirement counter: the last CTA self-resets it to 0 (graph-replay
            // safe), so it only needs to start at 0. Zero it once at alloc.
            d_w5_router_done_ = static_cast<uint32_t*>(runtime_vram_.alloc(4, 256));
            const uint32_t zero = 0;
            if (!cuda_copy_h2d_async(d_w5_router_done_, &zero, sizeof(uint32_t), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
        }
        if (budget_w5c && active_expert_slots_ >= S::kTotalExperts) {
            // Wave 5C unified spec graph: persistent device params slot (ONE H2D per round) +
            // per-QSA-layer commit descriptors for spec_fold_qsa_compact_and_append_all_layers_dev.
            d_w5c_params_ = static_cast<kernels::VerifyAcceptParams*>(
                runtime_vram_.alloc(sizeof(kernels::VerifyAcceptParams), 256));
            d_w5c_qsa_descs_ = static_cast<kernels::QsaLayerCommitDesc*>(runtime_vram_.alloc(
                static_cast<uint64_t>(S::kNumQsaLayers) * sizeof(kernels::QsaLayerCommitDesc), 256));
            if (d_w5c_params_ == nullptr || d_w5c_qsa_descs_ == nullptr) {
                err = "runtime_vram_ arena exhausted during init (used=" + std::to_string(runtime_vram_.used()) +
                      ", cap=" + std::to_string(runtime_vram_.capacity()) + ")";
                return false;
            }
            {
                EXTENSA_ASSERT(d_verify_qsa_idx_k_ != nullptr);
                std::array<kernels::QsaLayerCommitDesc, S::kNumQsaLayers> descs{};
                // Fill once: KV page views, indexer K RMSNorm gammas, idx tails and saved verify
                // indexer-K rows are stable for the session (same mapping the legacy per-layer loop uses).
                uint32_t qsa_i = 0u;
                for (uint32_t l = 0u; l < S::kNumLayers && qsa_i < S::kNumQsaLayers; ++l) {
                    if (!w_->layers[l].is_qsa) continue;
                    kernels::QsaLayerCommitDesc desc{};
                    desc.kv = kv_view(qsa_i);
                    desc.idx_k_ln = w_->layers[l].idx_k_ln;
                    desc.idx_tail = reinterpret_cast<uint8_t*>(d_idx_tail_[qsa_i]);
                    desc.saved_idx_k =
                        d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_i) * kMaxVerifyWindow * S::kIdxHeadDim;
                    descs[qsa_i] = desc;
                    ++qsa_i;
                }
                EXTENSA_ASSERT(qsa_i == S::kNumQsaLayers);
                if (!cuda_copy_h2d(d_w5c_qsa_descs_, descs.data(), sizeof(descs), err)) return false;
            }
        }
    }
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
    d_b_q8_pkt_ = static_cast<uint8_t*>(
        runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * (S::kHiddenSize >> 4) * 24u, 256));
    if (!d_b_q8_pkt_) {
        err = "runtime_vram_ arena exhausted during init (used=" + std::to_string(runtime_vram_.used()) +
              ", cap=" + std::to_string(runtime_vram_.capacity()) + ")";
        return false;
    }

    // 4. Small pinned host block (decode + B=32 batch buffers + 4-slot async LRFU promo ring = ~7.8 MiB)
    const uint64_t pinned_total = (1ull << 20) + kPromoRing * slot_bytes;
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
    if (d_w5c_params_) {
        void* w5c_hp = nullptr;
        if (!cuda_alloc_pinned_small(w5c_hp, sizeof(kernels::VerifyAcceptParams), err)) return false;
        h_w5c_params_ = static_cast<kernels::VerifyAcceptParams*>(w5c_hp);
        // The immutable BF16 weights outlive the engine. Map them in place instead of
        // duplicating 970 MiB. Keep the legacy row upload if registration is unavailable.
        auto& table = w_->host_embed_tokens;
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
            drafter_->set_unified_embed_table(static_cast<const uint16_t*>(device));
        }
        w5c_reanchor_ = ReAnchorState::enabled();
        w5c_unified_ready_ = true;
    }
    h_verify_draft_ids_ = reinterpret_cast<int32_t*>(hb + 61568);                       // 64 B
    h_b_ple_fp8_ = hb + 65536;                                                          // 32 KB (16 * 2048)
    h_b_emb_ = reinterpret_cast<uint16_t*>(hb + 131072);                                // 128 KB
    h_b_mixed_ = reinterpret_cast<float*>(hb + 262144);                                 // 256 KB
    h_b_cpu_out_ = reinterpret_cast<float*>(hb + 524288);                               // 256 KB
    // Contiguous 6,144 B Phase 4 PCIe-split metadata block (inside free [786432..1048576) region!)
    h_p_unique_slots_ = reinterpret_cast<const uint8_t**>(hb + 786432);                 // +0    (2048 B)
    h_p_unique_off_ = reinterpret_cast<uint32_t*>(hb + 788480);                         // +2048 (1024 B)
    h_p_unique_cnt_ = reinterpret_cast<uint32_t*>(hb + 789504);                         // +3072 (1024 B)
    h_p_pair_tok_ = reinterpret_cast<uint32_t*>(hb + 790528);                           // +4096 (1024 B)
    h_p_pair_w_ = reinterpret_cast<float*>(hb + 791552);                                // +5120 (1024 B)
    // Phase 13A: Relocate 1,024-entry page pointer tables into free [792576..1048576) tail (0 extra pinned RAM!)
    h_kv_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 792576);                         // up to 1024 page ptrs (8192 B)
    h_idx_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 800768);                        // up to 1024 idx ptrs  (8192 B)
    // B7: GPU-quantized Q8_16 D2H packet (48 KB) + FP16 CPU partial return (64 KB) inside free [811008..925696) tail!
    h_b_q8_pkt_ = hb + 811008;                                                          // 48 KB (16 * 128 * 24 B)
    h_b_cpu_out_f16_ = reinterpret_cast<uint16_t*>(hb + 860160);                        // 64 KB (16 * 2048 * 2 B)

    h_promo_bounce_ = hb + (1ull << 20);
    for (uint32_t p = 0; p < kPromoRing; ++p) {
        promo_ring_[p].h_bounce = h_promo_bounce_ + static_cast<uint64_t>(p) * slot_bytes;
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
    promo_max_burst_ = 72u;
    slot_heap_pos_.assign(w_->expert_cache_slots, -1);
    slot_last_hit_round_.assign(w_->expert_cache_slots, 0u);
    heap_slot_.clear();
    heap_slot_.reserve(w_->expert_cache_slots);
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

    if (w_->expert_cache_slots >= S::kTotalExperts && w_->pinned_experts.host_base() != nullptr) {
        const uint64_t total_exp_bytes = static_cast<uint64_t>(S::kTotalExperts) * slot_bytes;
        const bool was_file_backed = w_->pinned_experts.is_file_backed();
        if (was_file_backed) {
            // Chunked readahead + upload so a 24+ GB GPU + 16 GB RAM host avoids 4 KiB MADV_RANDOM faults.
            const uint64_t chunk_bytes = 32ull * slot_bytes;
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
            // Drop duplicate OS page cache for all VRAM-resident experts.
            w_->pinned_experts.advise_dontneed(0ull, total_exp_bytes);
        } else if (!w_->pinned_experts.copy_h2d(w_->expert_cache_vram.base(), 0ull, total_exp_bytes, err)) {
            return false;
        }
        for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
            if (w_->is_expert_cpu_only(gid)) {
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
        if (w_->expert_cache_slots >= all_vram_host_release_min_slots(slots_pp) && w_->sc6_outlier_count == 0u) {
            const uint32_t surplus_slots = w_->expert_cache_slots - S::kTotalExperts;
            const uint32_t kv_surplus_pages = (surplus_slots - reserve) / slots_pp;
            EXTENSA_ASSERT(kv_surplus_pages >= kMinAllVramKvPages);
            vram_kv_page_cap_ = std::min<uint32_t>(vram_kv_page_cap_, kv_surplus_pages);
            if (kv_surplus_pages >= kMinAllVramKvPages && vram_kv_page_cap_ >= kMinAllVramKvPages) {
                w_->pinned_experts.release();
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
#endif  // ENABLE_EXPERIMENTAL_VK_IGPU

    // 6. Initialize direct-mapped in-RAM PLE row cache (256 MiB on >= 48 GiB RAM with RAM experts unless --direct-ple,
    //    64 MiB on >= 24 GiB, else 8 MiB; 1..256 MiB power-of-2)
    uint32_t req_ple_mb = ple_cache_mb;
    if (req_ple_mb == 0u) {
        uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
        compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
        req_ple_mb = (!direct_ple_explicit && high_ram_ple_host(w_->expert_store.mode == ExpertStoreMode::Mmap))
                         ? PleCacheLayout::kMaxMb
                         : default_ple_cache_mb_for_host_ram(mem_tot);
        if (const char* env_ple = std::getenv("EXTENSA_PLE_CACHE_MB"); env_ple && env_ple[0] != '\0') {
            char* end = nullptr;
            const unsigned long v = std::strtoul(env_ple, &end, 10);
            if (end != env_ple && *end == '\0' && v >= 1ul) {
                req_ple_mb = static_cast<uint32_t>(std::min<unsigned long>(v, PleCacheLayout::kMaxMb));
            }
        }
    }
    ple_cache_layout_ = compute_ple_cache_layout(req_ple_mb);
#ifndef _WIN32
    // 6b. RAM-resident PLE on high-RAM hosts (buffered PLE only; never --direct-ple / dump-logits / mmap experts).
    //     Runs after the optional 16.88 GiB host expert arena release above, so the page-cache warmer never contends
    //     with weight load. Fetches stay on io_uring until the warmer (or the mincore probe) marks the table resident.
    if (!direct_ple_explicit && !w_->ple.direct_io_requested && !w_->ple.paths.empty() &&
        high_ram_ple_host(w_->expert_store.mode == ExpertStoreMode::Mmap)) {
        std::string map_err;
        if (w_->ple.open_ram_mappings(w_->ple.paths, map_err)) {
            w_->ple.start_ram_warm();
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

void Qwen4Engine::trim_host_kv_pool(uint32_t keep_pages) {
    while (free_host_kv_pool_.size() > keep_pages) {
        if (free_host_kv_pool_.back().first) {
            cuda_free_pinned_small(free_host_kv_pool_.back().first);
        }
        free_host_kv_pool_.pop_back();
    }
}

bool Qwen4Engine::open_nvme_spill_file(std::string& err) {
#ifdef _WIN32
    if (nvme_spill_handle_ != nullptr) return true;
#else
    if (nvme_spill_fd_ >= 0) return true;
#endif
    std::string dir;
    if (const char* env_dir = std::getenv("EXTENSA_KV_SPILL_DIR"); env_dir && env_dir[0] != '\0') {
        dir = env_dir;
    } else if (disk_cache_.enabled() && !disk_cache_.cache_dir().empty()) {
        dir = disk_cache_.cache_dir();
    } else {
        const std::string pcd = default_prefix_cache_dir();
        if (!pcd.empty()) {
            dir = (std::filesystem::path(pcd).parent_path() / "kv-spill").string();
        } else {
            std::error_code ec;
#ifdef _WIN32
            dir = (std::filesystem::temp_directory_path(ec) / "extensa-kv-spill").string();
#else
            dir = (std::filesystem::temp_directory_path(ec) /
                   ("extensa-kv-spill-" + std::to_string(::geteuid()))).string();
#endif
        }
    }
    if (dir.empty()) {
        err = "cannot resolve NVMe KV spill directory (set EXTENSA_KV_SPILL_DIR)";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err = "cannot create NVMe KV spill directory '" + dir + "': " + ec.message();
        return false;
    }
#ifndef _WIN32
    {
        struct stat dst{};
        if (::lstat(dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
            err = "NVMe KV spill directory '" + dir + "' is not a directory owned by current user";
            return false;
        }
        (void) ::chmod(dir.c_str(), 0700);
    }
#endif
    uint64_t avail_disk = 0;
    if (query_free_disk_bytes_for_path(dir, avail_disk) &&
        avail_disk < kNvmeKvSpillMinFreeDiskBytes + kv_page_bytes()) {
        err = "insufficient free disk space for NVMe cold-KV spill (need >= 4 GiB headroom in " + dir + ")";
        return false;
    }

    static std::atomic<uint64_t> s_spill_seq{0};
    const uint64_t seq = ++s_spill_seq;
    const std::string fname =
        "extensa-kv-spill-" + std::to_string(compat::current_pid()) + "-" + std::to_string(seq) + ".tmp";
    const std::string path = (std::filesystem::path(dir) / fname).string();

#ifdef _WIN32
    // True asynchronous handle (previous code passed OVERLAPPED on a synchronous handle, serializing I/O).
    // Keep OS buffering + RANDOM_ACCESS (avoids sequential readahead bloating page cache) rather than
    // NO_BUFFERING because layer_stride and stage slot addresses are not 4 KiB aligned.
    HANDLE h = ::CreateFileA(path.c_str(),
                             GENERIC_READ | GENERIC_WRITE,
                             0,
                             nullptr,
                             CREATE_NEW,
                             FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE |
                                 FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot create NVMe KV spill file '" + path + "': " + compat::win32_error_string(::GetLastError());
        return false;
    }
    nvme_spill_handle_ = static_cast<void*>(h);
#else
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create NVMe KV spill file '" + path + "': " + std::strerror(errno);
        return false;
    }
    (void) ::unlink(path.c_str());  // Crash-safe: OS reclaims space automatically on close or process exit.
    nvme_spill_fd_ = fd;
#endif
    nvme_spill_dir_ = dir;
    return true;
}

void Qwen4Engine::close_nvme_spill_file() {
#ifdef _WIN32
    if (nvme_spill_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(nvme_spill_handle_));
        nvme_spill_handle_ = nullptr;
    }
#else
    if (nvme_spill_fd_ >= 0) {
        ::close(nvme_spill_fd_);
        nvme_spill_fd_ = -1;
    }
#endif
    nvme_spill_dir_.clear();
}

bool Qwen4Engine::write_nvme_spill_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
    const auto* p = static_cast<const uint8_t*>(src);
    uint64_t done = 0u;
#ifdef _WIN32
    if (nvme_spill_handle_ == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(nvme_spill_handle_);
    HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "NVMe KV spill CreateEvent failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    bool ok = true;
    while (done < nbytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(nbytes - done, 1ull << 30));
        OVERLAPPED ov{};
        ov.hEvent = ev;
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        ::ResetEvent(ev);
        DWORD written = 0;
        const BOOL started = ::WriteFile(h, p + done, chunk, &written, &ov);
        if (!started && ::GetLastError() != ERROR_IO_PENDING) {
            err = "NVMe KV spill WriteFile failed: " + compat::win32_error_string(::GetLastError());
            ok = false;
            break;
        }
        DWORD transferred = 0;
        if (!::GetOverlappedResult(h, &ov, &transferred, TRUE)) {
            err = "NVMe KV spill WriteFile wait failed: " + compat::win32_error_string(::GetLastError());
            ok = false;
            break;
        }
        if (transferred == 0) {
            err = "NVMe KV spill WriteFile transferred 0 bytes";
            ok = false;
            break;
        }
        done += transferred;
    }
    ::CloseHandle(ev);
    if (!ok) return false;
#else
    if (nvme_spill_fd_ < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    while (done < nbytes) {
        const ssize_t w = ::pwrite(nvme_spill_fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            err = std::string("NVMe KV spill pwrite failed: ") + std::strerror(w < 0 ? errno : EIO);
            return false;
        }
        done += static_cast<uint64_t>(w);
    }
#endif
    return true;
}

bool Qwen4Engine::read_nvme_spill_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
#ifdef _WIN32
    if (nvme_spill_handle_ == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(nvme_spill_handle_);
    HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "NVMe KV spill CreateEvent failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    bool ok = true;
    while (done < nbytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(nbytes - done, 1ull << 30));
        OVERLAPPED ov{};
        ov.hEvent = ev;
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        ::ResetEvent(ev);
        DWORD rd = 0;
        const BOOL started = ::ReadFile(h, p + done, chunk, &rd, &ov);
        if (!started && ::GetLastError() != ERROR_IO_PENDING) {
            err = "NVMe KV spill ReadFile failed: " + compat::win32_error_string(::GetLastError());
            ok = false;
            break;
        }
        DWORD transferred = 0;
        if (!::GetOverlappedResult(h, &ov, &transferred, TRUE)) {
            err = "NVMe KV spill ReadFile wait failed: " + compat::win32_error_string(::GetLastError());
            ok = false;
            break;
        }
        if (transferred == 0) {
            err = "NVMe KV spill ReadFile returned unexpected EOF (0 bytes)";
            ok = false;
            break;
        }
        done += transferred;
    }
    ::CloseHandle(ev);
    if (!ok) return false;
#else
    if (nvme_spill_fd_ < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    while (done < nbytes) {
        const ssize_t r = ::pread(nvme_spill_fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            err = std::string("NVMe KV spill pread failed: ") + std::strerror(r < 0 ? errno : EIO);
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
#endif
    return true;
}

bool Qwen4Engine::alloc_nvme_stage_chunk(std::string& err) {
    using S = Qwen4A3BShape;
    const uint64_t layer_stride = kv_layer_stride();
    constexpr uint32_t kPadLayers = S::kNumQsaLayers - 1u;
    const uint64_t chunk_bytes = static_cast<uint64_t>(kPadLayers + kNvmeStageChunkSlots) * layer_stride;
    void* hp = nullptr;
    void* dp = nullptr;
    if (!alloc_kv_pinned_mapped(hp, dp, chunk_bytes, err)) return false;
    auto* h_base = static_cast<uint8_t*>(hp);
    auto* d_base = static_cast<uint8_t*>(dp);
    nvme_stage_chunks_.push_back(NvmeStageChunk{hp, d_base, layer_stride});
    nvme_stage_slots_.reserve(nvme_stage_slots_.size() + kNvmeStageChunkSlots);
    for (uint32_t i = 0u; i < kNvmeStageChunkSlots; ++i) {
        NvmeStageSlot sl;
        sl.host_ptr = h_base + static_cast<size_t>(kPadLayers + i) * layer_stride;
        sl.chunk_dev_base = d_base;
        sl.local_idx = i;
        nvme_stage_slots_.push_back(sl);
    }
    return true;
}

void Qwen4Engine::release_nvme_stage_chunks() {
    for (auto& ch : nvme_stage_chunks_) {
        if (ch.host_ptr) {
            cuda_free_pinned_small(ch.host_ptr);
            ch.host_ptr = nullptr;
        }
    }
    nvme_stage_chunks_.clear();
    nvme_stage_slots_.clear();
    std::fill(nvme_page_layer_to_slot_.begin(), nvme_page_layer_to_slot_.end(), -1);
    nvme_lru_tick_ = 0;
    nvme_stage_gen_ = 0;
}

bool Qwen4Engine::stage_nvme_kv_pages(uint32_t qsa_layer,
                                      const int32_t* d_cells,
                                      uint32_t count,
                                      bool /*compact_blocks*/,
                                      uint32_t max_token_pos,
                                      std::string& err) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    if (nvme_spilled_pages_ == 0u) return true;
    EXTENSA_ASSERT(qsa_layer < S::kNumQsaLayers);

    uint64_t needed_mask[16]{};
    if (d_cells != nullptr && count > 0u) {
        if (h_nvme_cells_buf_.size() < count) h_nvme_cells_buf_.resize(count);
        if (!cuda_copy_d2h_async(h_nvme_cells_buf_.data(), d_cells,
                                 static_cast<uint64_t>(count) * sizeof(int32_t), stream_, err)) {
            return false;
        }
        if (!cuda_stream_sync(stream_, err)) return false;
        for (uint32_t i = 0u; i < count; ++i) {
            const int32_t cell = h_nvme_cells_buf_[i];
            if (cell < 0) continue;
            const uint32_t tok = static_cast<uint32_t>(cell);
            if (tok > max_token_pos) continue;
            const uint32_t pid = tok >> KV::kPageShift;
            if (pid < allocated_kv_pages_) {
                needed_mask[pid >> 6] |= (1ull << (pid & 63u));
            }
        }
        // Always include the causal tail page in case sparse attention attends directly to trailing tokens.
        const uint32_t tail_pid = max_token_pos >> KV::kPageShift;
        if (tail_pid < allocated_kv_pages_) {
            needed_mask[tail_pid >> 6] |= (1ull << (tail_pid & 63u));
        }
    } else {
        if (!cuda_stream_sync(stream_, err)) return false;
        const uint32_t max_pid = std::min<uint32_t>(allocated_kv_pages_, (max_token_pos >> KV::kPageShift) + 1u);
        for (uint32_t pid = 0u; pid < max_pid; ++pid) {
            needed_mask[pid >> 6] |= (1ull << (pid & 63u));
        }
    }

    uint32_t needed_pages[kMaxKvPages];
    uint32_t n_needed = 0u;
    for (uint32_t w = 0u; w < 16u; ++w) {
        uint64_t m = needed_mask[w] & nvme_page_mask_[w];
        while (m != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
            const uint32_t pid = (w << 6) + bit;
            if (pid < allocated_kv_pages_) {
                needed_pages[n_needed++] = pid;
            }
            m &= (m - 1ull);
        }
    }
    if (n_needed == 0u) return true;

    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    constexpr uint32_t kPadLayers = S::kNumQsaLayers - 1u;
    const size_t map_size = static_cast<size_t>(max_kv_pages_) * S::kNumQsaLayers;
    if (nvme_page_layer_to_slot_.size() != map_size) {
        nvme_page_layer_to_slot_.assign(map_size, -1);
    }

    ++nvme_stage_gen_;
    uint32_t miss_pages[kMaxKvPages];
    uint32_t n_miss = 0u;
    for (uint32_t i = 0u; i < n_needed; ++i) {
        const uint32_t pid = needed_pages[i];
        const size_t key = static_cast<size_t>(pid) * S::kNumQsaLayers + qsa_layer;
        const int32_t s_idx = nvme_page_layer_to_slot_[key];
        if (s_idx >= 0) {
            auto& sl = nvme_stage_slots_[static_cast<size_t>(s_idx)];
            sl.pinned_gen = nvme_stage_gen_;
            sl.last_used = ++nvme_lru_tick_;
            h_kv_page_ptrs_[pid] =
                sl.chunk_dev_base + static_cast<size_t>(kPadLayers + sl.local_idx - qsa_layer) * layer_stride;
        } else {
            miss_pages[n_miss++] = pid;
        }
    }

    while (nvme_stage_slots_.size() < n_needed) {
        if (!alloc_nvme_stage_chunk(err)) return false;
    }

#if defined(_WIN32)
    // Phase A: reserve distinct victim stage slots and evict their OLD mappings only.
    // Do NOT publish new page_id / reverse-map / h_kv_page_ptrs_ until Phase B reads are verified,
    // so a failed or partial batch never turns uninitialized staging memory into a valid cache hit.
    struct PendingStageRead {
        int32_t victim_idx{-1};
        uint32_t pid{0};
        uint64_t file_off{0};
        void* dst_ptr{nullptr};
    };
    PendingStageRead pending[kMaxKvPages];
    uint32_t n_read_miss = 0u;
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t pid = miss_pages[m];
        int32_t victim_idx = -1;
        uint64_t best_tick = UINT64_MAX;
        for (size_t s = 0u; s < nvme_stage_slots_.size(); ++s) {
            const auto& sl = nvme_stage_slots_[s];
            if (sl.pinned_gen == nvme_stage_gen_) continue;
            if (sl.page_id < 0) {
                victim_idx = static_cast<int32_t>(s);
                break;
            }
            if (sl.last_used < best_tick) {
                best_tick = sl.last_used;
                victim_idx = static_cast<int32_t>(s);
            }
        }
        EXTENSA_ASSERT(victim_idx >= 0);
        auto& sl = nvme_stage_slots_[static_cast<size_t>(victim_idx)];
        if (sl.page_id >= 0) {
            const size_t old_key =
                static_cast<size_t>(sl.page_id) * S::kNumQsaLayers + static_cast<size_t>(sl.qsa_layer);
            nvme_page_layer_to_slot_[old_key] = -1;
            if (sl.qsa_layer == static_cast<int32_t>(qsa_layer) &&
                static_cast<uint32_t>(sl.page_id) < allocated_kv_pages_ &&
                kv_pages_[static_cast<size_t>(sl.page_id)].nvme_slot >= 0) {
                h_kv_page_ptrs_[sl.page_id] = nullptr;
            }
            sl.page_id = -1;
            sl.qsa_layer = -1;
        }
        // Mark reserved for this staging generation without publishing a valid page_id yet.
        sl.pinned_gen = nvme_stage_gen_;
        const int32_t nvme_slot = kv_pages_[pid].nvme_slot;
        EXTENSA_ASSERT(nvme_slot >= 0);
        pending[n_read_miss++] = PendingStageRead{
            victim_idx,
            pid,
            static_cast<uint64_t>(nvme_slot) * page_bytes + static_cast<uint64_t>(qsa_layer) * layer_stride,
            sl.host_ptr,
        };
    }
    if (n_read_miss > 0u) {
        HANDLE hfile = static_cast<HANDLE>(nvme_spill_handle_);
        constexpr uint32_t kBatch = 32u;
        const uint32_t ev_need = std::min<uint32_t>(kBatch, n_read_miss);
        HANDLE evs[kBatch]{};
        uint32_t ev_created = 0u;
        for (uint32_t i = 0u; i < ev_need; ++i) {
            evs[i] = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (evs[i] == nullptr) break;
            ++ev_created;
        }
        if (ev_created != ev_need) {
            const DWORD ev_err = ::GetLastError();
            for (uint32_t i = 0u; i < ev_created; ++i) ::CloseHandle(evs[i]);
            err = "NVMe KV spill batch CreateEvent failed: " + compat::win32_error_string(ev_err);
            return false;
        }
        bool all_ok = true;
        std::string batch_err;
        for (uint32_t base = 0u; base < n_read_miss && all_ok; base += kBatch) {
            const uint32_t cnt = std::min<uint32_t>(kBatch, n_read_miss - base);
            OVERLAPPED ovs[kBatch]{};
            uint32_t started_cnt = 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                ::ResetEvent(evs[i]);
                ovs[i].hEvent = evs[i];
                const uint64_t off = pending[base + i].file_off;
                ovs[i].Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
                ovs[i].OffsetHigh = static_cast<DWORD>(off >> 32);
                DWORD rd_now = 0;
                const BOOL started = ::ReadFile(hfile, pending[base + i].dst_ptr,
                                                static_cast<DWORD>(layer_stride), &rd_now, &ovs[i]);
                if (!started && ::GetLastError() != ERROR_IO_PENDING) {
                    all_ok = false;
                    batch_err = "NVMe KV spill batch ReadFile failed: " + compat::win32_error_string(::GetLastError());
                    break;
                }
                ++started_cnt;
            }
            // Always drain every submitted request BEFORE closing/reusing events or returning.
            for (uint32_t i = 0u; i < started_cnt; ++i) {
                DWORD transferred = 0;
                if (!::GetOverlappedResult(hfile, &ovs[i], &transferred, TRUE)) {
                    if (all_ok) {
                        batch_err =
                            "NVMe KV spill batch GetOverlappedResult failed: " +
                            compat::win32_error_string(::GetLastError());
                    }
                    all_ok = false;
                } else if (transferred != static_cast<DWORD>(layer_stride)) {
                    if (all_ok) {
                        batch_err = "NVMe KV spill batch short read (" + std::to_string(transferred) +
                                    " / " + std::to_string(layer_stride) + " bytes)";
                    }
                    all_ok = false;
                }
            }
        }
        for (uint32_t i = 0u; i < ev_created; ++i) ::CloseHandle(evs[i]);
        if (!all_ok) {
            // Every reserved slot still has page_id == -1 and no reverse-map entry; safe to fail cleanly.
            err = batch_err.empty() ? "NVMe KV spill batch ReadFile failed" : batch_err;
            return false;
        }
        // Phase C: publish verified staging slots only after every read in the staging call succeeded.
        for (uint32_t i = 0u; i < n_read_miss; ++i) {
            const auto& pr = pending[i];
            auto& sl = nvme_stage_slots_[static_cast<size_t>(pr.victim_idx)];
            sl.page_id = static_cast<int32_t>(pr.pid);
            sl.qsa_layer = static_cast<int32_t>(qsa_layer);
            sl.pinned_gen = nvme_stage_gen_;
            sl.last_used = ++nvme_lru_tick_;
            nvme_page_layer_to_slot_[static_cast<size_t>(pr.pid) * S::kNumQsaLayers + qsa_layer] = pr.victim_idx;
            h_kv_page_ptrs_[pr.pid] =
                sl.chunk_dev_base + static_cast<size_t>(kPadLayers + sl.local_idx - qsa_layer) * layer_stride;
            ++stats_.nvme_kv_page_reads;
        }
    }
#else
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t pid = miss_pages[m];
        int32_t victim_idx = -1;
        uint64_t best_tick = UINT64_MAX;
        for (size_t s = 0u; s < nvme_stage_slots_.size(); ++s) {
            const auto& sl = nvme_stage_slots_[s];
            if (sl.page_id < 0) {
                victim_idx = static_cast<int32_t>(s);
                break;
            }
            if (sl.pinned_gen != nvme_stage_gen_ && sl.last_used < best_tick) {
                best_tick = sl.last_used;
                victim_idx = static_cast<int32_t>(s);
            }
        }
        EXTENSA_ASSERT(victim_idx >= 0);
        auto& sl = nvme_stage_slots_[static_cast<size_t>(victim_idx)];
        if (sl.page_id >= 0) {
            const size_t old_key =
                static_cast<size_t>(sl.page_id) * S::kNumQsaLayers + static_cast<size_t>(sl.qsa_layer);
            nvme_page_layer_to_slot_[old_key] = -1;
            if (sl.qsa_layer == static_cast<int32_t>(qsa_layer) &&
                static_cast<uint32_t>(sl.page_id) < allocated_kv_pages_ &&
                kv_pages_[static_cast<size_t>(sl.page_id)].nvme_slot >= 0) {
                h_kv_page_ptrs_[sl.page_id] = nullptr;
            }
        }
        const int32_t nvme_slot = kv_pages_[pid].nvme_slot;
        EXTENSA_ASSERT(nvme_slot >= 0);
        const uint64_t file_off =
            static_cast<uint64_t>(nvme_slot) * page_bytes + static_cast<uint64_t>(qsa_layer) * layer_stride;
        if (!read_nvme_spill_bytes(file_off, sl.host_ptr, layer_stride, err)) return false;
        sl.page_id = static_cast<int32_t>(pid);
        sl.qsa_layer = static_cast<int32_t>(qsa_layer);
        sl.pinned_gen = nvme_stage_gen_;
        sl.last_used = ++nvme_lru_tick_;
        nvme_page_layer_to_slot_[static_cast<size_t>(pid) * S::kNumQsaLayers + qsa_layer] = victim_idx;
        h_kv_page_ptrs_[pid] =
            sl.chunk_dev_base + static_cast<size_t>(kPadLayers + sl.local_idx - qsa_layer) * layer_stride;
        ++stats_.nvme_kv_page_reads;
    }
#endif

    return cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                               static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err);
}

bool Qwen4Engine::read_live_kv_page(uint32_t page_idx, uint8_t* dst, std::string& err) {
    using S = Qwen4A3BShape;
    EXTENSA_ASSERT(page_idx < allocated_kv_pages_);
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const auto& pm = kv_pages_[page_idx];
    if (pm.in_vram) {
        if (!cuda_copy_d2h_async(dst, pm.dev_ptr, page_bytes, stream_, err)) return false;
        return cuda_stream_sync(stream_, err);
    }
    if (pm.host_ptr != nullptr) {
        std::memcpy(dst, pm.host_ptr, static_cast<size_t>(page_bytes));
    } else if (pm.nvme_slot >= 0) {
        if (!read_nvme_spill_bytes(static_cast<uint64_t>(pm.nvme_slot) * page_bytes, dst, page_bytes, err)) {
            return false;
        }
    } else {
        err = "live KV page has no backing storage";
        return false;
    }
    if (pm.idx_vram_ptr != nullptr) {
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            const uint8_t* src_idx = pm.idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
            uint8_t* dst_idx = dst + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
            if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) return false;
        }
        return cuda_stream_sync(stream_, err);
    }
    if (pm.idx_host_ptr != nullptr) {
        const auto* idx_src = static_cast<const uint8_t*>(pm.idx_host_ptr);
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            std::memcpy(dst + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                        idx_src + static_cast<size_t>(ql) * idx_layer_stride,
                        static_cast<size_t>(idx_layer_stride));
        }
    }
    return true;
}

bool Qwen4Engine::write_live_kv_page(uint32_t page_idx, const uint8_t* src, std::string& err) {
    using S = Qwen4A3BShape;
    EXTENSA_ASSERT(page_idx < allocated_kv_pages_);
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const auto& pm = kv_pages_[page_idx];
    if (pm.in_vram) {
        if (!cuda_copy_h2d_async(pm.dev_ptr, src, page_bytes, stream_, err)) return false;
        return cuda_stream_sync(stream_, err);
    }
    if (pm.host_ptr != nullptr) {
        std::memcpy(pm.host_ptr, src, static_cast<size_t>(page_bytes));
    } else if (pm.nvme_slot >= 0) {
        if (!nvme_spill_dir_.empty()) {
            uint64_t avail_disk = 0;
            if (query_free_disk_bytes_for_path(nvme_spill_dir_, avail_disk) &&
                avail_disk < kNvmeKvSpillMinFreeDiskBytes + page_bytes) {
                err = "insufficient free disk space for NVMe cold-KV write (< 4 GiB headroom in " + nvme_spill_dir_ + ")";
                return false;
            }
        }
        if (!write_nvme_spill_bytes(static_cast<uint64_t>(pm.nvme_slot) * page_bytes, src, page_bytes, err)) {
            return false;
        }
        // Invalidate any cached staging slots for this page
        if (nvme_page_layer_to_slot_.size() == static_cast<size_t>(max_kv_pages_) * S::kNumQsaLayers) {
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                const size_t key = static_cast<size_t>(page_idx) * S::kNumQsaLayers + ql;
                const int32_t s = nvme_page_layer_to_slot_[key];
                if (s >= 0) {
                    nvme_stage_slots_[static_cast<size_t>(s)].page_id = -1;
                    nvme_stage_slots_[static_cast<size_t>(s)].qsa_layer = -1;
                    nvme_page_layer_to_slot_[key] = -1;
                }
            }
        }
    } else {
        err = "live KV page has no backing storage";
        return false;
    }
    if (pm.idx_vram_ptr != nullptr) {
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            const uint8_t* src_idx = src + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
            uint8_t* dst_idx = pm.idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
            if (!cuda_copy_h2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) return false;
        }
        return cuda_stream_sync(stream_, err);
    }
    if (pm.idx_host_ptr != nullptr) {
        auto* idx_dst = static_cast<uint8_t*>(pm.idx_host_ptr);
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            std::memcpy(idx_dst + static_cast<size_t>(ql) * idx_layer_stride,
                        src + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                        static_cast<size_t>(idx_layer_stride));
        }
    }
    return true;
}

uint32_t Qwen4Engine::estimate_active_slots_after_kv(uint32_t needed_tokens) const {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint32_t needed_pages = std::max<uint32_t>(1u, (needed_tokens + KV::kPageTokens - 1u) / KV::kPageTokens);
    uint32_t active = active_expert_slots_;
    if (needed_pages <= allocated_kv_pages_ || w_ == nullptr || w_->expert_cache_vram.base() == nullptr) return active;
    const uint32_t slots_per_page = kv_slots_per_page();
    // Same floor as ensure_kv_pages: hostless all-VRAM never carves into the resident experts + prefill reserve.
    const uint32_t expert_floor =
        (w_->pinned_experts.host_base() == nullptr && w_->expert_cache_slots >= S::kTotalExperts)
            ? std::min<uint32_t>(w_->expert_cache_slots, S::kTotalExperts + all_vram_prefill_reserve_slots())
            : 0u;
    uint32_t vram_pages = vram_kv_pages_;
    for (uint32_t p = allocated_kv_pages_; p < needed_pages; ++p) {
        if (vram_pages < vram_kv_page_cap_ && active >= std::max<uint32_t>(16u, expert_floor) + slots_per_page) {
            active -= slots_per_page;
            ++vram_pages;
        }
    }
    return active;
}

bool Qwen4Engine::ensure_kv_pages(uint32_t needed_tokens,
                                  std::string& err,
                                  bool allow_spill_unwritten,
                                  bool for_full_restore) {
    // Full-restore fast path: ONLY valid when starting from an empty page table right after release_kv_pages,
    // when the restore caller immediately overwrites every allocated page 0..needed_pages-1 and its indexer
    // slices before any kernel reads them. Incremental callers (including tests with allow_spill_unwritten=true)
    // keep full eviction copies so existing page contents are never discarded.
    EXTENSA_ASSERT(!for_full_restore || allocated_kv_pages_ == 0u);
    const bool fast_ensure = for_full_restore && allow_spill_unwritten && (allocated_kv_pages_ == 0u);
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint32_t needed_pages = std::max<uint32_t>(1u, (needed_tokens + KV::kPageTokens - 1u) / KV::kPageTokens);
    if (needed_pages <= allocated_kv_pages_) return true;
    if (needed_pages > max_kv_pages_) {
        err = "KV page request exceeds max_ctx";
        return false;
    }

    // Captured decode/verify graphs bake in d_idx_scores_ and the all-experts-resident (zero-miss) assumption.
    // On every exit path, if growth moved d_idx_scores_ or carved resident experts below kTotalExperts, drain the
    // stream and drop the cached graphs so the next round recaptures against the new layout.
    struct KvGraphResidencyGuard {
        Qwen4Engine* self;
        uint32_t slots_before;
        const float* idx_scores_before;
        ~KvGraphResidencyGuard() {
            const bool lost_residency = slots_before >= Qwen4A3BShape::kTotalExperts &&
                                        self->active_expert_slots_ < Qwen4A3BShape::kTotalExperts;
            if (!lost_residency && self->d_idx_scores_ == idx_scores_before) return;
            std::string sync_err;
            if (!cuda_stream_sync(self->stream_, sync_err)) {
                std::fprintf(stderr, "[extensa] warning: stream sync before graph invalidation failed: %s\n",
                             sync_err.c_str());
            }
            self->decode_graphs_.invalidate_graphs();
        }
    } kv_graph_guard{this, active_expert_slots_, d_idx_scores_};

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

    // Host arena released (24 GB+ all-VRAM): never carve KV / idx_scores / idx pages out of the 10,240 resident
    // experts OR the prefill scratch reserve above them (otherwise prefill silently degrades to 16-token chunks).
    const uint32_t expert_floor =
        (w_ != nullptr && w_->pinned_experts.host_base() == nullptr &&
         w_->expert_cache_slots >= S::kTotalExperts)
            ? std::min<uint32_t>(w_->expert_cache_slots, S::kTotalExperts + all_vram_prefill_reserve_slots())
            : 0u;

    // Phase 13A: Lazy d_idx_scores_ growth ONLY when live context crosses static 128K cap (0 small-job VRAM tax!).
    const uint64_t needed_score_blocks =
        static_cast<uint64_t>(needed_pages) * (KV::kPageTokens / S::kIdxCompressRatio) + 1024u;
    if (needed_score_blocks > d_idx_scores_cap_blocks_) {
        if (!cuda_stream_sync(stream_, err)) return false;
        const uint64_t full_blocks =
            static_cast<uint64_t>(max_kv_pages_) * (KV::kPageTokens / S::kIdxCompressRatio) + 1024u;
        const uint64_t need_bytes =
            align_up(static_cast<uint64_t>(kMaxLogitsRows) * full_blocks * sizeof(float), 256);
        const uint64_t slot_bytes = (w_ != nullptr) ? w_->expert_layout.slot_bytes : S::kExpertSlotBytes;
        const uint32_t need_slots =
            static_cast<uint32_t>((need_bytes + slot_bytes - 1ull) / slot_bytes);
        const uint32_t min_keep = std::max<uint32_t>((w_->expert_cache_slots >= 2600u) ? 2400u : 64u, expert_floor);
        if (cache_base != nullptr && active_expert_slots_ >= min_keep + need_slots) {
            const uint32_t new_active = active_expert_slots_ - need_slots;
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
            if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ >= active_expert_slots_) {
                deferred_active_slots_ = 0xFFFFFFFFu;
            }
            d_idx_scores_ =
                reinterpret_cast<float*>(cache_base + static_cast<uint64_t>(new_active) * slot_bytes);
            d_idx_scores_cap_blocks_ = full_blocks;
            d_idx_scores_borrowed_slots_ = need_slots;
        } else {
            idx_scores_dyn_vram_.release();
            if (!idx_scores_dyn_vram_.init(need_bytes, err)) return false;
            d_idx_scores_ = reinterpret_cast<float*>(idx_scores_dyn_vram_.base());
            d_idx_scores_cap_blocks_ = full_blocks;
            d_idx_scores_borrowed_slots_ = 0u;
        }
    }

    // Demand-paged compact VRAM pooled-indexer page allocator (1 slot -> 5 x 0.32 MiB FP8 idx pages!).
    // Only carves VRAM when a cold KV page spills past vram_kv_page_cap_, keeping 100% of indexer scans in GDDR7!
    auto alloc_vram_idx_page = [&]() -> uint8_t* {
        if (!free_idx_vram_pool_.empty()) {
            uint8_t* ptr = free_idx_vram_pool_.back();
            free_idx_vram_pool_.pop_back();
            return ptr;
        }
        const uint32_t min_keep = std::max<uint32_t>((w_->expert_cache_slots >= 2600u) ? 2400u : 64u, expert_floor);
        if (cache_base == nullptr || active_expert_slots_ < min_keep + idx_slots_per_chunk) return nullptr;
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
        if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ >= active_expert_slots_) {
            deferred_active_slots_ = 0xFFFFFFFFu;
        }
        uint8_t* chunk_base = cache_base + static_cast<uint64_t>(new_active) * w_->expert_layout.slot_bytes;
        for (uint32_t k = idx_pages_per_chunk - 1u; k >= 1u; --k) {
            free_idx_vram_pool_.push_back(chunk_base + static_cast<uint64_t>(k) * idx_page_bytes);
        }
        return chunk_base;
    };

    uint64_t deferred_nvme_bytes = 0ull;
    auto check_nvme_disk_headroom = [&]() -> bool {
        if (nvme_spill_dir_.empty()) return true;
        uint64_t avail_disk = 0;
        const uint64_t need_bytes = kNvmeKvSpillMinFreeDiskBytes + page_bytes + deferred_nvme_bytes;
        if (query_free_disk_bytes_for_path(nvme_spill_dir_, avail_disk) && avail_disk < need_bytes) {
            err = "insufficient free disk space for NVMe cold-KV spill (< 4 GiB headroom in " + nvme_spill_dir_ + ")";
            return false;
        }
        return true;
    };

    // Ensure device page pointer tables stay synchronized even if a later iteration fails mid-loop.
    bool ptrs_dirty = false;
    auto sync_ptrs_best_effort = [&]() {
        if (!ptrs_dirty || allocated_kv_pages_ == 0u) return;
        std::string ignore_err;
        (void) cuda_copy_h2d_async(d_idx_page_ptrs_, h_idx_page_ptrs_,
                                   static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, ignore_err);
        (void) cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                                   static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, ignore_err);
        ptrs_dirty = false;
    };
    struct PtrSyncGuard {
        decltype(sync_ptrs_best_effort)& fn;
        ~PtrSyncGuard() { fn(); }
    } ptr_sync_guard{sync_ptrs_best_effort};

    // Adaptive lock-page budget (Windows WDDM): cudaHostAlloc and cudaHostRegister share a
    // ~total_RAM/2 lock-page quota, so an expert arena pinned to ~14.5 GiB leaves too little room
    // for long-context KV host pages (causing cudaHostAlloc OOM -> HTTP 500 on 150K-400K prefills).
    // Size expert pin retention and host KV page budget jointly for THIS prefill's size.
    uint32_t adaptive_host_kv_cap = UINT32_MAX;
#if defined(_WIN32)
    if (host_kv_page_cap_ == UINT32_MAX && nvme_spill_enabled_ && w_ != nullptr &&
        !w_->pinned_experts.is_file_backed() && w_->pinned_experts.pinned_bytes() > 0) {
        auto& arena = w_->pinned_experts;
        if (expert_pin_initial_cap_bytes_ == 0) expert_pin_initial_cap_bytes_ = arena.pinned_bytes();
        const HostMemInfo hmem = query_host_mem_info();
        const uint64_t wddm_ceiling = compute_wddm_pin_ceiling(hmem.total_bytes);
        const uint64_t pin_floor = std::min<uint64_t>(
            expert_pin_initial_cap_bytes_,
            std::max<uint64_t>(5ull << 30, (expert_pin_initial_cap_bytes_ * 40ull) / 100ull));
        constexpr uint32_t kPadLayers = S::kNumQsaLayers - 1u;
        const uint64_t stage_bytes =
            static_cast<uint64_t>(nvme_stage_chunks_.size()) *
            static_cast<uint64_t>(kPadLayers + kNvmeStageChunkSlots) * layer_stride;
        const uint64_t stage_misc_pin = std::max<uint64_t>(768ull << 20, stage_bytes + (256ull << 20));
        const AdaptivePinBudget plan = compute_adaptive_pin_budget(
            needed_tokens, KV::kPageTokens, page_bytes, vram_kv_page_cap_, host_kv_pages_,
            arena.pinned_bytes(), expert_pin_initial_cap_bytes_, pin_floor, wddm_ceiling,
            hmem.available_bytes, static_cast<uint32_t>(free_host_kv_pool_.size()), stage_misc_pin);
        adaptive_host_kv_cap = plan.max_host_kv_pages;
        if (arena.pinned_bytes() > plan.target_expert_pin_bytes + (192ull << 20)) {
            const uint64_t before = arena.pinned_bytes();
            const uint64_t released =
                arena.release_trailing_pinned_slabs(before - plan.target_expert_pin_bytes, pin_floor);
            if (released > 0 && profile_) {
                std::fprintf(stderr,
                             "[extensa] adaptive lock budget for %u tokens: released %llu MiB expert pin "
                             "(host KV cap %u pages, expert pin %.2f -> %.2f GiB)\n",
                             needed_tokens, static_cast<unsigned long long>(released >> 20),
                             adaptive_host_kv_cap, static_cast<double>(before) / (1024.0 * 1024.0 * 1024.0),
                             static_cast<double>(arena.pinned_bytes()) / (1024.0 * 1024.0 * 1024.0));
            }
        } else if (arena.pinned_bytes() + (1536ull << 20) < plan.target_expert_pin_bytes) {
            const uint64_t before = arena.pinned_bytes();
            const uint64_t restored = arena.restore_trailing_pinned_slabs(plan.target_expert_pin_bytes);
            if (restored > 0 && profile_) {
                std::fprintf(stderr,
                             "[extensa] adaptive lock budget for %u tokens: restored %llu MiB expert pin "
                             "(expert pin %.2f -> %.2f GiB)\n",
                             needed_tokens, static_cast<unsigned long long>(restored >> 20),
                             static_cast<double>(before) / (1024.0 * 1024.0 * 1024.0),
                             static_cast<double>(arena.pinned_bytes()) / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }
#endif

    while (allocated_kv_pages_ < needed_pages) {
        const uint32_t p = allocated_kv_pages_;
        if (cache_base != nullptr && vram_kv_pages_ < vram_kv_page_cap_ &&
            active_expert_slots_ >= std::max<uint32_t>(16u, expert_floor) + slots_per_page) {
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
            if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ >= active_expert_slots_) {
                deferred_active_slots_ = 0xFFFFFFFFu;
            }

            uint8_t* dev_p = cache_base + static_cast<uint64_t>(new_active) * w_->expert_layout.slot_bytes;
            kv_pages_[p] = KvPageMeta{true, vram_kv_pages_, nullptr, dev_p, nullptr, nullptr, -1};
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

            // Phase 13A: Cold-KV NVMe spill tier (ONLY activates when host_kv_pages_ hits explicit cap or
            // MemAvailable drops below 4 GiB headroom — never triggered on <= 512K INT4 jobs on 32 GB hosts!).
            const uint64_t mem_avail =
                (host_kv_page_cap_ == UINT32_MAX && nvme_spill_enabled_ && free_host_kv_pool_.empty())
                    ? query_host_mem_available()
                    : 0ull;
            bool want_nvme_spill = should_spill_kv_page_to_nvme(
                host_kv_pages_, host_kv_page_cap_, mem_avail, page_bytes,
                nvme_spill_enabled_, kNvmeKvSpillMinFreeRamBytes);
            if (!want_nvme_spill && adaptive_host_kv_cap != UINT32_MAX &&
                host_kv_pages_ >= adaptive_host_kv_cap) {
                want_nvme_spill = true;
            }

            void* host_p = nullptr;
            uint8_t* host_dev_p = nullptr;
            bool placed_direct_to_nvme = false;

            enum class SpillOutcome : uint8_t {
                None = 0,
                ReusedHost,
                DirectVramToNvme,
                Failed,
            };

            auto run_nvme_spill = [&]() -> SpillOutcome {
                if (!nvme_spill_enabled_) return SpillOutcome::None;
                // Defense-in-depth: NEVER spill any page >= write_start_page (max(pos_, 0) / 1024) to NVMe during
                // live prefill/decode, because upcoming qsa_prep_qkv_rope_* kernels will write directly into
                // d_kv_page_ptrs_[write_start_page .. needed_pages - 1]!
                // Only checkpoint restore (allow_spill_unwritten=true) may pre-assign NVMe slots to unwritten pages.
                const uint32_t write_start_page =
                    static_cast<uint32_t>(std::max<int32_t>(pos_, 0)) / KV::kPageTokens;
                const uint32_t spill_limit =
                    allow_spill_unwritten ? allocated_kv_pages_ : std::min<uint32_t>(allocated_kv_pages_, write_start_page);

                // Find the oldest immutable host-resident page (< spill_limit) to spill to NVMe and reuse its pinned host buffer!
                int32_t host_victim = -1;
                auto find_host_victim = [&](uint32_t lo, uint32_t hi) -> int32_t {
                    for (uint32_t i = lo; i < hi; ++i) {
                        if (!kv_pages_[i].in_vram && kv_pages_[i].host_ptr != nullptr && kv_pages_[i].nvme_slot < 0) {
                            return static_cast<int32_t>(i);
                        }
                    }
                    return -1;
                };
                if (spill_limit > start_idx) {
                    host_victim = find_host_victim(start_idx, spill_limit);
                }
                if (host_victim < 0 && spill_limit > 0u) {
                    host_victim = find_host_victim(0u, std::min<uint32_t>(start_idx, spill_limit));
                }

                if (host_victim >= 0) {
                    if (!fast_ensure && !cuda_stream_sync(stream_, err)) return SpillOutcome::Failed;
                    if (!open_nvme_spill_file(err)) return SpillOutcome::Failed;
                    if ((nvme_next_slot_ & 15u) == 0u && !check_nvme_disk_headroom()) return SpillOutcome::Failed;
                    auto& vm = kv_pages_[static_cast<size_t>(host_victim)];
                    // Guarantee qsa_indexer NEVER touches kv.pages[host_victim] after NVMe spill!
                    if (vm.idx_vram_ptr == nullptr && vm.idx_host_ptr == nullptr) {
                        void* idx_hp = nullptr;
                        void* idx_dp = nullptr;
                        if (!alloc_kv_pinned_mapped(idx_hp, idx_dp, idx_page_bytes, err)) return SpillOutcome::Failed;
                        if (!fast_ensure) {
                            const auto* h_src = static_cast<const uint8_t*>(vm.host_ptr);
                            auto* idx_dst = static_cast<uint8_t*>(idx_hp);
                            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                                std::memcpy(idx_dst + static_cast<size_t>(ql) * idx_layer_stride,
                                            h_src + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                                            static_cast<size_t>(idx_layer_stride));
                            }
                        }
                        vm.idx_host_ptr = idx_hp;
                        h_idx_page_ptrs_[host_victim] = static_cast<uint8_t*>(idx_dp);
                    }
                    const uint32_t slot = nvme_next_slot_;
                    // fast_ensure: slot bytes are unwritten placeholder content and restore will overwrite
                    // this exact slot with real snapshot data right after -> skip garbage write, but account
                    // for the deferred disk footprint in headroom checks.
                    if (!fast_ensure) {
                        if (!write_nvme_spill_bytes(static_cast<uint64_t>(slot) * page_bytes, vm.host_ptr, page_bytes, err)) {
                            return SpillOutcome::Failed;
                        }
                    } else {
                        deferred_nvme_bytes += page_bytes;
                    }
                    ++nvme_next_slot_;
                    host_p = vm.host_ptr;
                    host_dev_p = vm.dev_ptr;
                    vm.host_ptr = nullptr;
                    vm.dev_ptr = nullptr;
                    vm.nvme_slot = static_cast<int32_t>(slot);
                    h_kv_page_ptrs_[host_victim] = nullptr;
                    if (host_kv_pages_ > 0u) --host_kv_pages_;
                    ++nvme_spilled_pages_;
                    nvme_page_mask_[static_cast<uint32_t>(host_victim) >> 6] |=
                        (1ull << (static_cast<uint32_t>(host_victim) & 63u));
                    ++stats_.nvme_kv_page_spills;
                    return SpillOutcome::ReusedHost;
                }
                if (cold >= 0 && static_cast<uint32_t>(cold) < spill_limit) {
                    // Direct VRAM -> NVMe spill (e.g. EXTENSA_KV_HOST_CAP_PAGES=0): keep 0 resident host pages!
                    if (!fast_ensure && !cuda_stream_sync(stream_, err)) return SpillOutcome::Failed;
                    if (!open_nvme_spill_file(err)) return SpillOutcome::Failed;
                    if ((nvme_next_slot_ & 15u) == 0u && !check_nvme_disk_headroom()) return SpillOutcome::Failed;
                    uint8_t* idx_vp = alloc_vram_idx_page();
                    void* idx_hp = nullptr;
                    uint8_t* idx_dev_p = idx_vp;
                    auto rollback_idx_vp = [&]() {
                        if (idx_vp != nullptr) free_idx_vram_pool_.push_back(idx_vp);
                        if (idx_hp != nullptr) cuda_free_pinned_small(idx_hp);
                    };
                    if (idx_vp != nullptr) {
                        if (!fast_ensure) {
                            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                                const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                         static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                                uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * idx_layer_stride;
                                if (!cuda_copy_d2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                                    rollback_idx_vp();
                                    return SpillOutcome::Failed;
                                }
                            }
                        }
                    } else {
                        void* idx_dp = nullptr;
                        if (!alloc_kv_pinned_mapped(idx_hp, idx_dp, idx_page_bytes, err)) return SpillOutcome::Failed;
                        idx_dev_p = static_cast<uint8_t*>(idx_dp);
                        if (!fast_ensure) {
                            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                                const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                         static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                                uint8_t* dst_idx = static_cast<uint8_t*>(idx_hp) + static_cast<size_t>(ql) * idx_layer_stride;
                                if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                                    rollback_idx_vp();
                                    return SpillOutcome::Failed;
                                }
                            }
                        }
                    }
                    const uint32_t slot = nvme_next_slot_;
                    if (!fast_ensure) {
                        if (h_nvme_spill_bounce_.size() < page_bytes) {
                            h_nvme_spill_bounce_.resize(static_cast<size_t>(page_bytes));
                        }
                        if (!cuda_copy_d2h_async(h_nvme_spill_bounce_.data(), kv_pages_[cold].dev_ptr, page_bytes, stream_, err) ||
                            !cuda_stream_sync(stream_, err)) {
                            rollback_idx_vp();
                            return SpillOutcome::Failed;
                        }
                        if (!write_nvme_spill_bytes(static_cast<uint64_t>(slot) * page_bytes,
                                                    h_nvme_spill_bounce_.data(), page_bytes, err)) {
                            rollback_idx_vp();
                            return SpillOutcome::Failed;
                        }
                    } else {
                        deferred_nvme_bytes += page_bytes;
                    }
                    ++nvme_next_slot_;
                    uint8_t* reused_vram = kv_pages_[cold].dev_ptr;
                    const uint32_t reused_slab = kv_pages_[cold].vram_slab;
                    kv_pages_[cold] = KvPageMeta{false, 0u, nullptr, nullptr, idx_vp, idx_hp, static_cast<int32_t>(slot)};
                    h_kv_page_ptrs_[cold] = nullptr;
                    h_idx_page_ptrs_[cold] = idx_dev_p;
                    ++nvme_spilled_pages_;
                    nvme_page_mask_[static_cast<uint32_t>(cold) >> 6] |=
                        (1ull << (static_cast<uint32_t>(cold) & 63u));
                    ++stats_.nvme_kv_page_spills;
                    kv_pages_[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr, nullptr, -1};
                    h_kv_page_ptrs_[p] = reused_vram;
                    h_idx_page_ptrs_[p] = nullptr;
                    return SpillOutcome::DirectVramToNvme;
                }
                return SpillOutcome::None;
            };

            if (want_nvme_spill) {
                const SpillOutcome sp = run_nvme_spill();
                if (sp == SpillOutcome::Failed) return false;
                if (sp == SpillOutcome::DirectVramToNvme) placed_direct_to_nvme = true;
            }

            if (!placed_direct_to_nvme && host_p == nullptr) {
                if (!free_host_kv_pool_.empty()) {
                    host_p = free_host_kv_pool_.back().first;
                    host_dev_p = free_host_kv_pool_.back().second;
                    free_host_kv_pool_.pop_back();
                } else {
                    void* dp = nullptr;
                    bool alloc_oom = false;
                    if (!alloc_kv_pinned_mapped(host_p, dp, page_bytes, err, &alloc_oom)) {
                        // Only attempt NVMe spill fallback on a confirmed recoverable allocation OOM when
                        // NVMe spill is enabled. Preserve non-OOM/fatal CUDA errors and explicit opt-outs.
                        if (!alloc_oom || !nvme_spill_enabled_) return false;
                        const std::string alloc_err = err;
                        err.clear();
                        host_p = nullptr;
                        host_dev_p = nullptr;
                        const SpillOutcome fb = run_nvme_spill();
                        if (fb == SpillOutcome::DirectVramToNvme) {
                            placed_direct_to_nvme = true;
                        } else if (fb != SpillOutcome::ReusedHost) {
                            if (err.empty()) {
                                err = alloc_err + "; no written cold page available for NVMe spill fallback";
                            }
                            return false;
                        }
                    } else {
                        host_dev_p = static_cast<uint8_t*>(dp);
                    }
                }
            }

            if (!placed_direct_to_nvme) {
                EXTENSA_ASSERT(host_p != nullptr && host_dev_p != nullptr);
                if (cold >= 0) {
                    if (!fast_ensure && !cuda_stream_sync(stream_, err)) {
                        free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                        return false;
                    }
                    uint8_t* idx_vp = alloc_vram_idx_page();
                    if (idx_vp != nullptr && !fast_ensure) {
                        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                            const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                     static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                            uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * idx_layer_stride;
                            if (!cuda_copy_d2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                                free_idx_vram_pool_.push_back(idx_vp);
                                free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                                return false;
                            }
                        }
                    }
                    if (!fast_ensure &&
                        (!cuda_copy_d2h_async(host_p, kv_pages_[cold].dev_ptr, page_bytes, stream_, err) ||
                         !cuda_stream_sync(stream_, err))) {
                        if (idx_vp != nullptr) free_idx_vram_pool_.push_back(idx_vp);
                        free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                        return false;
                    }
                    uint8_t* reused_vram = kv_pages_[cold].dev_ptr;
                    const uint32_t reused_slab = kv_pages_[cold].vram_slab;
                    kv_pages_[cold] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp, nullptr, -1};
                    ++host_kv_pages_;
                    h_kv_page_ptrs_[cold] = host_dev_p;
                    h_idx_page_ptrs_[cold] = idx_vp;
                    kv_pages_[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr, nullptr, -1};
                    h_kv_page_ptrs_[p] = reused_vram;
                    h_idx_page_ptrs_[p] = nullptr;
                } else {
                    uint8_t* idx_vp = alloc_vram_idx_page();
                    kv_pages_[p] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp, nullptr, -1};
                    ++host_kv_pages_;
                    h_kv_page_ptrs_[p] = host_dev_p;
                    h_idx_page_ptrs_[p] = idx_vp;
                }
            }
        }
        ++allocated_kv_pages_;
        ptrs_dirty = true;
    }

    ptrs_dirty = false;
    if (!cuda_copy_h2d_async(d_idx_page_ptrs_, h_idx_page_ptrs_,
                             static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err)) {
        return false;
    }
    if (!cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                             static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err)) {
        return false;
    }
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::release_kv_pages(std::string& err, bool reclaim_host_pool) {
    const bool has_work = (allocated_kv_pages_ > 0u) || (nvme_spilled_pages_ > 0u) ||
                          (d_idx_scores_ != d_idx_scores_static_) ||
                          (reclaim_host_pool && (!free_host_kv_pool_.empty() || !nvme_stage_chunks_.empty()));
    if (!has_work) return true;
    if (!sync_commit_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;
    // Captured decode/verify graphs bake in d_idx_scores_ and the expert-slot residency; both are about to be reset.
    if (d_idx_scores_ != d_idx_scores_static_ || (w_ != nullptr && active_expert_slots_ != w_->expert_cache_slots)) {
        decode_graphs_.invalidate_graphs();
    }
    for (uint32_t i = 0; i < allocated_kv_pages_; ++i) {
        if (kv_pages_[i].host_ptr) {
            if (reclaim_host_pool) {
                cuda_free_pinned_small(kv_pages_[i].host_ptr);
            } else {
                free_host_kv_pool_.emplace_back(kv_pages_[i].host_ptr, kv_pages_[i].dev_ptr);
            }
        }
        if (kv_pages_[i].idx_host_ptr) {
            cuda_free_pinned_small(kv_pages_[i].idx_host_ptr);
        }
        kv_pages_[i] = KvPageMeta{};
        h_kv_page_ptrs_[i] = nullptr;
        h_idx_page_ptrs_[i] = nullptr;
    }
    free_idx_vram_pool_.clear();
    nvme_page_mask_.fill(0ull);
    nvme_spilled_pages_ = 0;
    nvme_next_slot_ = 0;
    host_kv_pages_ = 0;
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    close_nvme_spill_file();
    if (reclaim_host_pool) {
        trim_host_kv_pool(0u);
        release_nvme_stage_chunks();
        h_nvme_cells_buf_.clear();
        h_nvme_cells_buf_.shrink_to_fit();
        h_nvme_spill_bounce_.clear();
        h_nvme_spill_bounce_.shrink_to_fit();
    } else {
        for (auto& sl : nvme_stage_slots_) {
            sl.page_id = -1;
            sl.qsa_layer = -1;
            sl.last_used = 0;
            sl.pinned_gen = 0;
        }
        std::fill(nvme_page_layer_to_slot_.begin(), nvme_page_layer_to_slot_.end(), -1);
    }
    d_idx_scores_ = d_idx_scores_static_;
    d_idx_scores_cap_blocks_ = d_idx_scores_static_cap_blocks_;
    d_idx_scores_borrowed_slots_ = 0u;
    idx_scores_dyn_vram_.release();
    if (w_ != nullptr) {
        active_expert_slots_ = w_->expert_cache_slots;
    }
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

bool Qwen4Engine::salvage_decode_abort(const std::vector<int32_t>& prompt, const std::vector<int32_t>& generated,
                                      std::string& err) {
    if (!has_drafter() || has_multimodal_history_ || !cuda_is_healthy() ||
        !matches_decode_history(history_tokens_, prompt, generated) ||
        pos_ <= 0 || static_cast<size_t>(pos_) != history_tokens_.size() || history_tokens_.size() > max_ctx_ ||
        prev_tok1_ != history_tokens_.back() || prev_tok2_ != history_tokens_[history_tokens_.size() - 2] ||
        !drafter_->ring_matches_position(pos_)) return false;
    const uint32_t pages = 1u + (static_cast<uint32_t>(pos_) - 1u) / kernels::QsaKvView::kPageTokens;
    if (pages > allocated_kv_pages_ || pages > kv_pages_.size()) return false;
    for (uint32_t p = 0; p < pages; ++p) {
        if (!kv_pages_[p].dev_ptr && kv_pages_[p].nvme_slot < 0) return false;
    }
    if (!sync_commit_stream(err) || !drafter_->flush_pending_commit(stream_, err) ||
        !drain_round_promotions(true, err) || !cuda_stream_sync(copy_stream_, err) ||
        !cuda_stream_sync(stream_, err) || !cuda_is_healthy()) return false;
    last_req_aborted_ = true;
    return true;
}

bool Qwen4Engine::reset(std::string& err) {
    last_req_aborted_ = false;
    if (!sync_commit_stream(err)) return false;
    if (!flush_deferred_borrowed_slots(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    pos_ = 0;
    rope_delta_ = 0;
    has_multimodal_history_ = false;
    history_image_spans_.clear();
    prev_tok1_ = -1;
    prev_tok2_ = -1;
    draft_oov_rej_ = 0;
    draft_oov_rounds_ = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    history_tokens_.clear();
    ngram_clear();
    // Phase 13A: Reclaim oversized SAM / history vectors after long 256K-1M runs (without churning small chats).
    if (history_tokens_.capacity() > 32768u) {
        std::vector<int32_t>().swap(history_tokens_);
    }
    if (sam_nodes_.capacity() > 65536u) {
        sam_nodes_.shrink_to_fit();
    }
    if (sam_overflow_.capacity() > 16384u) {
        std::vector<std::vector<std::pair<int32_t, int32_t>>>().swap(sam_overflow_);
    }
    if (!release_kv_pages(err, /*reclaim_host_pool=*/true)) return false;
    if (d_state_base_ != nullptr && state_zero_bytes_ > 0u) {
        if (!cuda_memset_zero_async(d_state_base_, state_zero_bytes_, stream_, err)) return false;
    }
    if (drafter_) {
        if (!drafter_->reset(stream_, err)) return false;
    }
    if (!cuda_stream_sync(stream_, err)) return false;
    if (device_join_.h_arena != nullptr) {
        for (int i = 0; i < 2; ++i) {
            device_join_.h_arena->slots[i].gpu_router_seq = 0u;
            device_join_.h_arena->slots[i].gpu_q8_done = 0u;
            device_join_.slot_seq[i] = 0u;
            device_join_.slot_q8_target[i] = 0u;
        }
    }
    return true;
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
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                // Phase 13A: Use d_b_tmp8192_ (262,144 floats = 1 MiB, free before topk/argmax!) for up to 65,536 unique tokens.
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp8192_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp8192_ + kMaxGpuPenUnique);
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
