#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/kit/moe_cache.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

struct PleTableStore;

struct LayerJoinStats {
    uint64_t calls{0};
    uint64_t hit_pairs{0};
    uint64_t miss_pairs{0};
    uint64_t unique_hits{0};
    uint64_t unique_misses{0};
    uint64_t cpu_bound_calls{0};
    double gpu_arm_ms{0.0};        // GPU shared + hit experts elapsed from ev_router_
    double cpu_arm_ms{0.0};        // Host classify + CPU misses wall from ev_router_ sync
    double cpu_compute_ms{0.0};    // Pure run_grouped_misses wall
    double join_max_ms{0.0};       // sum of max(G, C)
    double join_gpu_ms{0.0};       // GPU elapsed from ev_router_ to pre-H2D event
    double cpu_bubble_ms{0.0};     // GPU-idle bubble waiting for CPU (ev_gpu_done_ -> ev_pre_h2d_)
    double gpu_excess_ms{0.0};     // sum of max(0, G - C)
    double return_combine_ms{0.0}; // GPU elapsed from ev_pre_h2d_ to ev_combine_done_
};

struct EngineStats {
    uint64_t tokens_processed{0};
    // Prompt-path coverage: tokens that ran a forward_prefill_gpu leaf batch vs tokens that entered forward_chunk.
    uint64_t prefill_gpu_tokens{0};
    uint64_t chunk_forward_tokens{0};
    uint64_t expert_cache_hits{0};
    uint64_t expert_cache_misses{0};
    uint64_t decode_expert_hits{0};
    uint64_t decode_expert_misses{0};
    uint64_t decode_pcie_split_experts{0};
    uint64_t decode_pcie_inplace_promos{0};
    uint64_t ple_ram_hits{0};
    uint64_t ple_ssd_reads{0};
    uint64_t nvme_kv_page_spills{0};
    uint64_t nvme_kv_page_reads{0};
    uint64_t nvme_kv_stage_calls{0};
    uint64_t nvme_kv_stage_hits{0};
    double nvme_kv_stage_ms{0.0};
    double ple_io_ms{0.0};
    double miss_h2d_ms{0.0};
    // Optional fine-grained GPU profile breakdown (populated when set_profile(true))
    double prof_ple_gpu_ms{0.0};
    double prof_hc_ms{0.0};
    double prof_gdn_ms{0.0};
    double prof_qsa_ms{0.0};
    double prof_router_shared_ms{0.0};
    double prof_miss_dma_ms{0.0};
    double prof_moe_gpu_ms{0.0};
    double prof_lm_head_ms{0.0};
    // Fine-grained multi-slot batch stage profile (populated only when set_profile(true))
    struct BatchStageProfile {
        uint64_t steps{0};
        uint64_t unique_experts_total{0};
        uint64_t moe_layers_total{0};
        double h2d_pack_ms{0.0};
        double slot0_fp8_conv_ms{0.0};
        double ple_embed_ms{0.0};
        double hc_norm_ms{0.0};
        double hc_down_ms{0.0};
        double hc_up_ms{0.0};
        double hc_inject_ms{0.0};
        double gdn_proj_ms{0.0};
        double gdn_ab_ms{0.0};
        double gdn_ragged_ms{0.0};
        double gdn_out_ms{0.0};
        double qsa_proj_ms{0.0};
        double qsa_ragged_ms{0.0};
        double qsa_out_ms{0.0};
        double router_gate_ms{0.0};
        double router_plan_ms{0.0};
        double shared_exp_ms{0.0};
        double routed_moe_ms{0.0};
        double combine_norm_ms{0.0};
        double final_hc_ms{0.0};
        double lm_head_ms{0.0};
    } batch_prof{};
    // DFlash2 speculative decoding counters
    uint64_t spec_rounds{0};
    uint64_t spec_drafted{0};
    uint64_t spec_accepted{0};
    uint64_t spec_branch_b_wins{0};
    uint64_t grammar_forced_tokens{0};
    double prof_dflash_draft_ms{0.0};
    double prof_dflash_verify_ms{0.0};
    double prof_dflash_rollback_ms{0.0};
    double prof_dflash_commit_ms{0.0};
    // Unprofiled host wall timers (always populated via std::chrono, zero extra CUDA syncs)
    double wall_target_fwd_ms{0.0};
    double wall_accept_ms{0.0};
    // Per-layer GPU/CPU join timeline & CPU sub-stage profile (zero overhead when profile_ == false)
    std::array<LayerJoinStats, Qwen4A3BShape::kNumLayers> layer_join{};
    ops::CpuStageProfile cpu_prof{};
};

// Compute the 16 global PLE table row IDs for token `tok` with predecessors `prev1` (t-1) and `prev2` (t-2).
// Exported for unit testing against exact Qwen4 PLE n-gram hash semantics.
void compute_ple_row_ids(int32_t tok,
                         int32_t prev1,
                         int32_t prev2,
                         const PleTableStore& ple,
                         uint64_t out_rows[Qwen4A3BShape::kPleNumHeads]);

struct PleCacheLayout {
    static constexpr uint32_t kDefaultMb = 8u;
    static constexpr uint32_t kHighRamDefaultMb = 64u;
    static constexpr uint64_t kHighRamThresholdBytes = 24ull << 30;  // 24 GiB
    static constexpr uint32_t kMinMb = 1u;
    static constexpr uint32_t kMaxMb = 256u;

    uint32_t cache_mb{kDefaultMb};
    uint32_t entries{65536u};
    uint32_t mask{65535u};
    uint32_t hash_shift{48u};

    uint32_t index(uint64_t gid) const {
        return static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> hash_shift) & mask;
    }
};

// Compute power-of-2 PLE row cache layout from requested MiB (clamped to [1, 256], rounded down to power of 2).
PleCacheLayout compute_ple_cache_layout(uint32_t requested_mb);

// Miss-spike-aware round-boundary expert promotion burst budget:
// Steady-state `base_burst` (default 18) fits inside the lm_head + DFlash2 draft overlap window;
// bursts 3x-4x up to `max_burst` (default 72) ONLY during transient cold-start or sudden miss spikes.
uint32_t compute_promo_burst_limit(float round_miss_rate,
                                   float miss_ema,
                                   uint32_t rounds_since_prefill,
                                   uint32_t base_burst = 18u,
                                   uint32_t max_burst = 72u);

// Phase 9C reuse-gated admission helper:
// Prevents transient burst misses from evicting hot resident VRAM slots unless the candidate
// demonstrates multi-token demand or recent repeat demand AND clears the hysteresis margin.
inline bool should_admit_expert_swap(float cand_score,
                                     float victim_score,
                                     uint32_t miss_cnt,
                                     uint32_t steps_since_last_miss,
                                     bool severe_spike,
                                     float steady_hyst = 1.15f,
                                     float spike_hyst = 1.06f,
                                     uint32_t max_recency_steps = 32u) {
    if (victim_score < 0.0f) return true;
    const bool proven_reuse =
        (miss_cnt >= 2u) || (steps_since_last_miss > 0u && steps_since_last_miss <= max_recency_steps);
    if (!proven_reuse) return false;
    const float hyst = severe_spike ? spike_hyst : steady_hyst;
    return cand_score >= victim_score * hyst;
}

// B7: Sublinear LRFU multiplicity weight (prevents an 8-token verify burst from over-weighting 8x vs cross-round reuse).
inline float lrfu_sublinear_weight(uint32_t cnt) {
    if (cnt == 0u) return 0.0f;
    return 1.0f + 0.15f * static_cast<float>(cnt - 1u);
}

// B7: Tightened cross-round reuse filter (single-round bypass only for cnt >= 3; cross-round repeat within 32 steps).
inline bool should_admit_expert_swap_v2(float cand_score,
                                        float victim_score,
                                        uint32_t miss_cnt,
                                        uint32_t steps_since_last_miss,
                                        bool severe_spike,
                                        float steady_hyst = 1.15f,
                                        float spike_hyst = 1.06f,
                                        uint32_t max_recency_steps = 32u) {
    if (victim_score < 0.0f) return true;
    const bool proven_reuse =
        (miss_cnt >= 3u) || (steps_since_last_miss > 0u && steps_since_last_miss <= max_recency_steps);
    if (!proven_reuse) return false;
    const float hyst = severe_spike ? spike_hyst : steady_hyst;
    return cand_score >= victim_score * hyst;
}

// Anti-thrashing victim lock — delegates to extensa::kit::is_slot_victim_locked.
inline bool is_victim_slot_locked(uint32_t slot_last_hit_round,
                                  uint32_t current_round,
                                  uint32_t lock_rounds = 4u) {
    return ::extensa::kit::is_slot_victim_locked(slot_last_hit_round, current_round, lock_rounds);
}

// B7: Calibrate steady-state idle-DDR5 promotion burst from PCIe link gen & width.
inline uint32_t calibrate_pcie_base_burst(int pcie_gen, int pcie_width) {
    if (pcie_gen <= 0 || pcie_width <= 0) return 18u;
    const int gen_mult = (pcie_gen >= 5) ? 4 : ((pcie_gen == 4) ? 2 : 1);
    const int score = gen_mult * pcie_width;
    if (score >= 32) return 24u;  // Gen5 x8 / Gen4 x16+
    if (score >= 16) return 18u;  // Gen4 x8 / Gen3 x16
    return 12u;                   // Gen3 x8 / Gen4 x4 or slower
}

// B7: Smooth exposed-criticality multiplier (1.0 -> 1.8x) scaled by measured CPU bubble above GPU arm.
inline double compute_exp_mult_v2(double cpu_compute_ms, double est_gpu_ms) {
    if (cpu_compute_ms <= est_gpu_ms) return 1.0;
    const double bubble_ms = cpu_compute_ms - est_gpu_ms;
    const double bonus = bubble_ms * 2.0;
    return 1.0 + (bonus > 0.80 ? 0.80 : bonus);
}

// B7: Online per-device EMA update of (gpu_base_ms, gpu_per_hit_ms) replacing hardcoded RTX 5060 constants.
inline void update_gpu_arm_ema(double& base_ms, double& per_hit_ms, uint32_t n_hits, double measured_gpu_ms) {
    if (!(measured_gpu_ms > 0.002 && measured_gpu_ms < 25.0)) return;
    const double pred = base_ms + per_hit_ms * static_cast<double>(n_hits);
    const double err = measured_gpu_ms - pred;
    if (n_hits == 0u) {
        base_ms += 0.08 * err;
    } else {
        base_ms += 0.02 * err;
        per_hit_ms += 0.05 * (err / static_cast<double>(n_hits));
    }
    if (base_ms < 0.005) base_ms = 0.005;
    if (base_ms > 1.0) base_ms = 1.0;
    if (per_hit_ms < 0.001) per_hit_ms = 0.001;
    if (per_hit_ms > 0.25) per_hit_ms = 0.25;
}

// Phase 4 selective multi-token PCIe miss-splitting gate for decode verification:
// Streams a missed expert once over copy_stream_ to Blackwell when routed by >= min_cnt tokens
// on pinned host memory and a promote-in-place victim slot or staging slot is available.
inline bool should_pcie_split_decode_miss(uint32_t miss_cnt,
                                          uint32_t min_cnt,
                                          bool range_pinned,
                                          bool has_target_slot) {
    return (min_cnt > 0u) && (miss_cnt >= min_cnt) && range_pinned && has_target_slot;
}

// Choose smart default PLE cache size (64 MiB when host RAM >= 24 GiB, else 8 MiB).
uint32_t default_ple_cache_mb_for_host_ram(uint64_t total_host_ram_bytes);

inline bool should_auto_park(size_t live_tokens, bool last_req_aborted) {
    return live_tokens >= 16u && !last_req_aborted;
}

// The last emitted token is the next anchor, not yet in the committed KV.
inline bool matches_decode_history(const std::vector<int32_t>& history, const std::vector<int32_t>& prompt,
                                   const std::vector<int32_t>& generated) {
    return !prompt.empty() && generated.size() > 1 && history.size() == prompt.size() + generated.size() - 1 &&
           std::equal(prompt.begin(), prompt.end(), history.begin()) &&
           std::equal(generated.begin(), generated.end() - 1, history.begin() + prompt.size());
}

// Phase 13A: Decide whether allocating another pinned host KV page should spill the oldest
// cold host KV page to NVMe to preserve OS RAM headroom (>= 2.5 GiB + 1 page by default).
// Never triggers below 512K on 32 GB hosts unless EXTENSA_KV_HOST_CAP_PAGES forces a tighter cap.
inline bool should_spill_kv_page_to_nvme(uint32_t current_host_pages,
                                         uint32_t explicit_host_cap,
                                         uint64_t mem_avail_bytes,
                                         uint64_t page_bytes,
                                         bool nvme_spill_enabled = true,
                                         uint64_t min_free_ram_bytes = (2560ull << 20)) {
    if (!nvme_spill_enabled) return false;
    if (explicit_host_cap != UINT32_MAX) {
        return current_host_pages >= explicit_host_cap;
    }
    if (mem_avail_bytes == 0ull) return false;
    return mem_avail_bytes < (min_free_ram_bytes + page_bytes);
}

struct AdaptivePinBudget {
    uint64_t target_expert_pin_bytes{0};  // desired trailing expert pin after rebalance
    uint32_t max_host_kv_pages{0};        // cap on concurrent host-resident KV pages within lock budget
};

// Jointly size expert lock-page retention and host KV page residency for a prefill reaching
// `needed_tokens` on Windows WDDM hosts (where cudaHostAlloc and cudaHostRegister share one
// lock-page quota of ~total_RAM/2). Accounts for total resident host KV pages, retained free-pool
// pages, staging/misc pinned reserves, and expert pinning under one ceiling so repeated calls
// during a prefill do not oscillate.
inline AdaptivePinBudget compute_adaptive_pin_budget(
    uint64_t needed_tokens,
    uint64_t page_tokens,
    uint64_t page_bytes,
    uint32_t vram_kv_page_cap,
    uint32_t current_host_kv_pages,
    uint64_t current_expert_pin_bytes,
    uint64_t max_expert_pin_target_bytes,
    uint64_t expert_pin_floor_bytes,
    uint64_t wddm_pin_ceiling_bytes,
    uint64_t mem_avail_bytes,
    uint32_t free_host_pool_pages = 0u,
    uint64_t stage_misc_pin_bytes = (768ull << 20)) {
    AdaptivePinBudget out{};
    out.target_expert_pin_bytes = current_expert_pin_bytes;
    out.max_host_kv_pages = UINT32_MAX;
    if (page_tokens == 0 || page_bytes == 0 || wddm_pin_ceiling_bytes == 0) return out;

    auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
        return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
    };
    auto sat_mul = [](uint64_t a, uint64_t b) -> uint64_t {
        return (a != 0 && b > UINT64_MAX / a) ? UINT64_MAX : (a * b);
    };

    constexpr uint64_t kMiB = 1ull << 20;
    const uint64_t needed_pages =
        (needed_tokens == 0) ? 0ull : ((needed_tokens - 1ull) / page_tokens + 1ull);
    const uint64_t overflow_pages =
        needed_pages > vram_kv_page_cap ? (needed_pages - vram_kv_page_cap) : 0ull;

    // Keep >= 3 GiB physical RAM free for OS/runtime. Credit already-allocated host KV pages
    // (both resident and retained free-pool buffers) against physical RAM so they are not double-charged.
    constexpr uint64_t kOsPhysReserve = 3072ull * kMiB;
    const uint64_t retained_host_pages =
        static_cast<uint64_t>(current_host_kv_pages) + static_cast<uint64_t>(free_host_pool_pages);
    const uint64_t retained_host_bytes = sat_mul(retained_host_pages, page_bytes);
    const uint64_t avail_for_kv_ram =
        (mem_avail_bytes > kOsPhysReserve)
            ? sat_add(mem_avail_bytes - kOsPhysReserve, retained_host_bytes)
            : retained_host_bytes;
    const uint64_t ram_kv_page_allowance = avail_for_kv_ram / page_bytes;
    const uint64_t kv_pages_by_ram = std::min<uint64_t>(overflow_pages, ram_kv_page_allowance);

    // Reserve lock-page quota for ALL desired concurrent host KV pages (plus retained pool pages),
    // not just incremental new pages, so the target stays invariant as pages are allocated mid-prefill.
    const uint64_t total_kv_lock_pages = std::max<uint64_t>(kv_pages_by_ram, retained_host_pages);
    const uint64_t kv_lock_want =
        (total_kv_lock_pages > 0) ? sat_add(sat_mul(total_kv_lock_pages, page_bytes), 96ull * kMiB) : 0ull;

    const uint64_t reserve_sum = sat_add(stage_misc_pin_bytes, kv_lock_want);
    const uint64_t ideal_expert_target =
        (wddm_pin_ceiling_bytes > reserve_sum) ? (wddm_pin_ceiling_bytes - reserve_sum) : 0ull;
    const uint64_t ceiling_target = std::min<uint64_t>(max_expert_pin_target_bytes, wddm_pin_ceiling_bytes);
    const uint64_t safe_floor = std::min<uint64_t>(expert_pin_floor_bytes, ceiling_target);
    out.target_expert_pin_bytes = std::clamp<uint64_t>(ideal_expert_target, safe_floor, ceiling_target);

    const uint64_t expert_and_stage = sat_add(out.target_expert_pin_bytes, sat_add(stage_misc_pin_bytes, 64ull * kMiB));
    const uint64_t kv_lock_avail =
        (wddm_pin_ceiling_bytes > expert_and_stage) ? (wddm_pin_ceiling_bytes - expert_and_stage) : 0ull;
    const uint64_t pages_fitting_lock = kv_lock_avail / page_bytes;
    const uint64_t final_pages = std::min<uint64_t>(kv_pages_by_ram, pages_fitting_lock);
    out.max_host_kv_pages = static_cast<uint32_t>(std::min<uint64_t>(final_pages, UINT32_MAX));
    return out;
}

struct PrefillMegaBatchPlan {
    static constexpr uint32_t kHardMaxBatch = 16384u;
    static constexpr uint32_t kDenseTile = 256u;
    static constexpr uint32_t kStageHalf = 32u;
    static constexpr uint32_t kMaxStageBufs = 6u;
    static constexpr uint32_t kMaxWavePairs = 16384u;

    uint32_t mega_batch{0u};       // Chosen batch size <= requested_batch (0 if VRAM pool too small)
    uint32_t dense_tile{kDenseTile};
    uint32_t n_stage_bufs{2u};
    uint32_t n_borrow_slots{0u};
    uint64_t borrow_bytes{0u};
};

// Dynamically size a prefill mega-batch (up to 16384 tokens) to available borrowable VRAM slots
// while preserving resident expert cache headroom and keeping dense sub-tiles compact (T=256).
PrefillMegaBatchPlan compute_prefill_megabatch_plan(uint32_t requested_batch,
                                                    uint32_t active_expert_slots,
                                                    uint32_t cur_pos,
                                                    uint32_t indexer_budget,
                                                    uint32_t drafter_window,
                                                    uint32_t drafter_num_taps,
                                                    bool hybrid_cpu_enabled = false,
                                                    uint32_t max_batch_cap = PrefillMegaBatchPlan::kHardMaxBatch,
                                                    bool pf_f32 = false,
                                                    uint64_t expert_slot_bytes = Qwen4A3BShape::kExpertSlotBytes,
                                                    bool host_released = false,
                                                    bool deterministic_prefill = false);

// Slot count to hand compute_prefill_megabatch_plan(): once the host expert arena is released (24 GB+ all-VRAM)
// only slots above the 10,240 resident experts are borrowable, so the planner sees exactly that budget (+64).
uint32_t prefill_plan_slots(uint32_t active_expert_slots, bool host_released);
// One-shot stderr warning when a GPU-eligible prefill degrades to 16-token chunks.
void warn_chunked_prefill_fallback_once(uint32_t active_expert_slots, uint32_t batch);
// True on >= 48 GiB RAM hosts (with >= 32 GiB available) whose experts are RAM-resident (not mmap/file-backed):
// selects buffered PLE reads and the 256 MiB PLE row cache by default.
bool high_ram_ple_host(bool experts_file_backed);

struct PrefillMoeSplit {
    uint32_t cpu_experts{0u};
    uint32_t gpu_experts{0u};
    uint32_t cpu_pairs{0u};
    uint32_t gpu_pairs{0u};
};

// Split active missed experts (sorted ascending by token count) between CPU pool and GPU streaming.
// env_cpu_share < 0 enables balanced auto-tuning (calibrated to pinned vs pageable PCIe and FP4 TC speed);
// env_cpu_share == 0 disables CPU offload; (0, 1] enforces an explicit fraction of missed experts on CPU.
// s57_cpu_pace (Stage 57 closed-loop pacing multiplier, default 1.0) scales the CPU budget dynamically
// using observed t_cpu_ms / t_gpu_ms from previous layers so CPU misses finish in lockstep with GPU waves.
PrefillMoeSplit plan_prefill_moe_split(const uint32_t* sorted_miss_cnts,
                                       uint32_t n_miss,
                                       uint32_t batch,
                                       uint32_t resident_pairs,
                                       float env_cpu_share,
                                       bool fp4_tc_active = false,
                                       bool experts_pinned = true,
                                       float s57_cpu_pace = 1.0f);

// Minimum forward_prefill_gpu batch that enables hybrid CPU+GPU MoE overlap. Matches the default
// gpu_prefill_min (96) in engine_prefill_cache.cpp, so the megabatch planner (which assumes hybrid whenever
// the CPU share is non-zero) and forward_prefill_gpu agree for 96-255 token agent turns.
// Wave 3C: the auto (env_cpu_share < 0) threshold was 256; it now matches the explicit-share value.
constexpr uint32_t kPrefillHybridMinBatch = 96u;
constexpr uint32_t prefill_hybrid_min_batch(float /*env_cpu_share*/) { return kPrefillHybridMinBatch; }

bool prefix_logit_cache_enabled();

// Compact intermediate checkpoint boundaries to prevent cold multi-turn over-splitting:
// Always keep at most one intermediate boundary. The bool remains for caller compatibility.
// Prefer the deepest valid boundary or sys_prefix_hint so a cold multi-turn prefill
// executes in <= 2 contiguous forward_batch() calls instead of streaming 13 GB of experts per turn!
std::vector<uint32_t> compact_prefill_ckpt_bounds(uint32_t start_off,
                                                  uint32_t prompt_len,
                                                  uint32_t sys_prefix_hint,
                                                  const std::vector<uint32_t>& sorted_unique_bounds,
                                                  bool no_oversplit = true);

// Closed-loop prefill CPU/GPU expert split pacer (shared via extensa::kit::PrefillHybridPacer).
using PrefillS57Pacer = ::extensa::kit::PrefillHybridPacer;

// Host-RAM (+ optional NVMe disk sidecar) exact-retry raw FP32 boundary logit cache (0 B VRAM!).
// Stores 248,320 * 4 B = 993,280 B (~992 KB) bit-exact FP32 logits keyed by exact token sequence,
// enabling <5 ms TTFT exact-retry / regeneration / multi-sample prefix cache hits with 0.00e+00 diff.
class PrefixLogitCache {
public:
    static constexpr size_t kDefaultMaxEntries = 64u;

    struct Entry {
        uint64_t token_hash{0u};
        std::vector<int32_t> tokens;
        std::vector<float> logits;
        uint64_t last_used_seq{0u};
    };

    explicit PrefixLogitCache(size_t max_entries = kDefaultMaxEntries) : max_entries_(max_entries) {}

    void clear();
    void store(const std::vector<int32_t>& tokens, const float* logits, size_t vocab_size);
    const std::vector<float>* find_exact(const std::vector<int32_t>& tokens);

    bool save_to_disk(const std::string& dir,
                      uint64_t fingerprint,
                      const std::vector<int32_t>& tokens,
                      const float* logits,
                      size_t vocab_size,
                      std::string& err,
                      uint32_t kv_mode = 0u) const;
    bool load_from_disk(const std::string& dir,
                        uint64_t fingerprint,
                        const std::vector<int32_t>& tokens,
                        size_t expected_vocab,
                        std::vector<float>& out_logits,
                        uint32_t kv_mode = 0u) const;

    size_t size() const { return entries_.size(); }
    uint64_t ram_bytes() const;
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    const std::vector<Entry>& entries() const { return entries_; }

private:
    size_t max_entries_{kDefaultMaxEntries};
    uint64_t lru_seq_{0u};
    uint64_t hits_{0u};
    uint64_t misses_{0u};
    std::vector<Entry> entries_;
};

// Explicit engine live-state lifecycle (replaces overloaded last_req_aborted_ and [T,T] live_clean heuristic).
enum class EngineState : uint8_t {
    Uninitialized = 0,
    Clean,          // Live GDN/QSA/KV state matches history_tokens_[0..pos_) exactly
    Mutating,       // Mid-mutation (forward/restore/reset in progress)
    SalvagedAbort,  // Cleanly salvaged after client disconnect (skip auto-park, valid for live reuse)
    Dirty,          // Partial/failed mutation — MUST reset() before reuse or checkpointing
};

// Nested-safe RAII guard for GPU/KV state mutations. Any early/error return before commit() leaves state Dirty.
class MutationGuard {
public:
    explicit MutationGuard(EngineState& state, EngineState success_state = EngineState::Clean) noexcept
        : state_(&state), success_state_(success_state), owned_(state != EngineState::Mutating) {
        if (owned_) *state_ = EngineState::Mutating;
    }
    MutationGuard(const MutationGuard&) = delete;
    MutationGuard& operator=(const MutationGuard&) = delete;
    ~MutationGuard() {
        if (state_ != nullptr) *state_ = EngineState::Dirty;
    }

    void commit() noexcept {
        if (state_ != nullptr) {
            if (owned_ && *state_ == EngineState::Mutating) *state_ = success_state_;
            state_ = nullptr;
        }
    }

    void commit_as(EngineState s) noexcept {
        if (state_ != nullptr) {
            if (owned_) *state_ = s;
            state_ = nullptr;
        }
    }

private:
    EngineState* state_{nullptr};
    EngineState success_state_{EngineState::Clean};
    bool owned_{true};
};

// Checked byte-arena bump allocator for contiguous pinned/device scratch blocks.
struct BumpLayout {
    uint8_t* base{nullptr};
    uint64_t capacity{0};
    uint64_t offset{0};

    BumpLayout() = default;
    BumpLayout(uint8_t* ptr, uint64_t cap) noexcept : base(ptr), capacity(cap), offset(0) {}

    template <typename T>
    T* alloc(uint64_t count, uint64_t alignment = alignof(T)) {
        EXTENSA_ASSERT(alignment != 0u && (alignment & (alignment - 1u)) == 0u);
        const uint64_t aligned = (offset + alignment - 1ull) & ~(alignment - 1ull);
        const uint64_t bytes = count * sizeof(T);
        EXTENSA_ASSERT_MSG(aligned <= capacity && bytes <= capacity - aligned, "BumpLayout capacity exceeded");
        offset = aligned + bytes;
        if (base == nullptr) return nullptr;
        return reinterpret_cast<T*>(base + aligned);
    }

    uint8_t* alloc_bytes(uint64_t bytes, uint64_t alignment = 64u) {
        return alloc<uint8_t>(bytes, alignment);
    }

    uint64_t used() const noexcept { return offset; }
    uint64_t remaining() const noexcept { return capacity - offset; }
};

// Thread-local-free stats delta for background PLE prefill fetch (merged on GPU owner thread after join).
struct PleFetchStatsDelta {
    uint64_t ram_hits{0};
    uint64_t ssd_reads{0};
    double io_ms{0.0};
};

}  // namespace extensa::models::qwen4_moe
