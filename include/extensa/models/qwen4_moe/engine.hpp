#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/suffix_cache.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/gemm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace extensa::server {
enum class CompactPrefixStatus : uint8_t;
class JsonGrammarRunner;
class ToolChoiceRunner;
}

namespace extensa::models::qwen4_moe {

using ::extensa::CancelCheck;
using ::extensa::SamplingParams;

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

// B7: Anti-thrashing victim lock — never evict a VRAM slot hit in the last `lock_rounds` (default 4) rounds.
inline bool is_victim_slot_locked(uint32_t slot_last_hit_round,
                                  uint32_t current_round,
                                  uint32_t lock_rounds = 4u) {
    return slot_last_hit_round > 0u && current_round >= slot_last_hit_round &&
           (current_round - slot_last_hit_round) <= lock_rounds;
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

// Stage 57 Prefill CPU-Share Closed-Loop Pacing Controller:
// Dynamically adjusts the CPU vs GPU expert split multiplier from previous layers' measured
// (t_cpu_ms, t_gpu_ms) so CPU misses complete ~8% ahead of GPU waves (zero tail stall!).
struct PrefillS57Pacer {
    static constexpr float kTargetRatio = 0.92f;
    static constexpr float kMinScale = 0.20f;
    static constexpr float kMaxScale = 2.50f;

    float pace_scale{1.0f};
    double ema_cpu_ms{0.0};
    double ema_gpu_ms{0.0};
    uint32_t samples{0u};

    void reset() {
        pace_scale = 1.0f;
        ema_cpu_ms = 0.0;
        ema_gpu_ms = 0.0;
        samples = 0u;
    }

    float observe(double cpu_ms, double gpu_ms) {
        if (!(cpu_ms > 0.005 && gpu_ms > 0.05)) return pace_scale;
        if (samples == 0u) {
            ema_cpu_ms = cpu_ms;
            ema_gpu_ms = gpu_ms;
        } else {
            ema_cpu_ms = 0.65 * ema_cpu_ms + 0.35 * cpu_ms;
            ema_gpu_ms = 0.65 * ema_gpu_ms + 0.35 * gpu_ms;
        }
        ++samples;
        const double ratio = std::clamp(cpu_ms / gpu_ms, 0.15, 4.0);
        const double gain = (ratio > static_cast<double>(kTargetRatio)) ? 0.55 : 0.30;
        const double mult = std::pow(static_cast<double>(kTargetRatio) / ratio, gain);
        pace_scale = std::clamp(static_cast<float>(static_cast<double>(pace_scale) * mult), kMinScale, kMaxScale);
        return pace_scale;
    }
};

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

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Extra VRAM needed in Qwen4Engine when DFlash2 verification + ReplaySSM deferred commit + Phase 4 PCIe staging are enabled
    static constexpr uint64_t kDFlashVerifyReserveBytes = 51ull << 20;
    // Phase 13A: Native 1M elastic KV page table (1,024 x 1,024-token pages), zero small-job static VRAM tax (<= 128K cap),
    // and 65,536-unique GPU repetition penalty capacity (zero extra VRAM bytes).
    static constexpr uint32_t kMaxKvPages = 1024u;
    static constexpr uint32_t kStaticIdxScoresMaxCtx = 131072u;
    static constexpr size_t kMaxGpuPenUnique = 65536u;
    static constexpr uint32_t kNvmeStageChunkSlots = 64u;
    static constexpr uint64_t kNvmeKvSpillMinFreeRamBytes = 2560ull << 20;  // 2.5 GiB OS headroom (matches PinnedArena)
    static constexpr uint64_t kNvmeKvSpillMinFreeDiskBytes = 4ull << 30;

    bool init(Qwen4Weights* weights,
              uint32_t max_ctx,
              std::string& err,
              DFlash2Drafter* drafter = nullptr,
              uint64_t vram_headroom_mib = 64,
              uint32_t ple_cache_mb = 0,
              bool q4_kv = false,
              bool direct_ple_explicit = false);
    void release();
    bool has_drafter() const { return drafter_ != nullptr && drafter_->is_loaded(); }

    // Reset all recurrent states (GDN states, conv histories, PLE history, KV cache position, n-gram predecessors).
    bool reset(std::string& err);
    bool salvage_decode_abort(const std::vector<int32_t>& prompt, const std::vector<int32_t>& generated,
                              std::string& err);

    // Idle <think>-strip prefix compaction: restores the pre-<think> RAM checkpoint (`base_tokens`),
    // prefills only the Turn-2 stripped assistant tail (`suffix_tokens`) with preemptible cancellation,
    // and checkpoints the compacted state into the Radix Prefix Cache (leaving it live in VRAM).
    server::CompactPrefixStatus compact_prefix(const std::vector<int32_t>& base_tokens,
                                               const std::vector<int32_t>& suffix_tokens,
                                               CancelCheck cancel,
                                               bool& out_engine_dirty,
                                               std::string& err);

    // Run one token through all 40 layers at position `pos` (advances internal state & n-gram history).
    // When `compute_logits` is true, runs final_hc_mixer + lm_head into device logits buffer.
    bool forward_token(int32_t token_id, bool compute_logits, std::string& err);

    // Batched prefill (chunked via cuBLAS Tensor Cores): reads dense weights ONCE per 32 tokens!
    // Advances internal state for all `count` tokens and optionally computes logits for the last token.
    bool forward_batch(const int32_t* token_ids,
                       uint32_t count,
                       bool compute_last_logits,
                       std::string& err,
                       CancelCheck cancel = {},
                       bool* out_cancelled = nullptr);

    // Smart prefix-cached prefill for multi-turn chat servers:
    // Reuses live engine state on exact continuation or restores system-prompt / turn RAM checkpoints,
    // returning how many prefix tokens were skipped (`out_cached_tokens`).
    // Optional `sys_prefix_hint` marks the end of all leading system turns for system-prompt checkpointing.
    bool prefill_cached(const std::vector<int32_t>& prompt_ids,
                        uint32_t& out_cached_tokens,
                        std::string& err,
                        uint32_t sys_prefix_hint = 0,
                        const std::vector<uint32_t>& extra_ckpt_hints = {},
                        CancelCheck cancel = {},
                        bool* out_cancelled = nullptr);

    // Multimodal vision support (on-demand host RAM weights + borrowed-VRAM GPU ViT, 0 VRAM cost for text-only).
    bool has_vision() const { return vision_.is_available(); }
    const VisionConfig& vision_config() const { return vision_.config(); }

    bool encode_images(const std::vector<PreprocessedImage>& images,
                       VisionEmbeddingBatch& out,
                       std::string& err,
                       bool allow_npu = true);

    bool forward_multimodal_batch(const int32_t* token_ids,
                                  uint32_t count,
                                  const uint16_t* vision_embs_bf16,
                                  uint32_t vision_emb_count,
                                  const std::vector<RopePos3D>& full_pos3d,
                                  int32_t rope_delta_after,
                                  bool compute_last_logits,
                                  std::string& err,
                                  CancelCheck cancel = {},
                                  bool* out_cancelled = nullptr);

    bool prefill_multimodal_cached(const std::vector<int32_t>& unexpanded_prompt_ids,
                                   const std::vector<RgbImage>& images,
                                   std::vector<int32_t>& out_expanded_ids,
                                   uint32_t& out_cached_tokens,
                                   std::string& err,
                                   uint32_t sys_prefix_hint = 0,
                                   CancelCheck cancel = {},
                                   bool* out_cancelled = nullptr);

    // Snapshot / restore recurrent state (~63 MiB) to host RAM for instant system-prompt reuse.
    bool save_checkpoint(std::string& err);
    bool restore_checkpoint(std::string& err);

    // Optional NVMe-backed disk persistence for Radix Prefix Cache checkpoints (>= 2,048 tokens).
    bool configure_disk_prefix_cache(const DiskPrefixCacheOptions& opts,
                                     uint64_t model_fingerprint,
                                     std::string& err);
    bool disk_prefix_cache_enabled() const { return disk_cache_.enabled(); }
    // Flush active live state + all leaf (deepest, non-superseded) RAM checkpoints >= min_persist_tokens to disk.
    // Called on --idle-sleep, clean shutdown (SIGTERM/SIGINT), and end of CLI generate when disk cache is enabled.
    bool flush_disk_prefix_cache(std::string& err, uint32_t* out_flushed = nullptr);

    // Sample next token from the current logits buffer (optionally constrained by JSON Schema grammar or tool_choice).
    bool sample_next(const SamplingParams& params,
                     const std::vector<int32_t>& recent_tokens,
                     int32_t& out_token,
                     std::string& err,
                     const server::JsonGrammarRunner* grammar = nullptr,
                     server::ToolChoiceRunner* tool_choice = nullptr);

    // forward_token(token_id, true) + sample_next(...) in one call (non-speculative B=1 decode loops).
    // Plain greedy requests (T <= 0, repetition_penalty == 1, no active grammar / constraining tool_choice) on the
    // all_vram B=1 graph run final_hc_mixer + a fused (screened) lm_head argmax inside the flat 40-layer graph and
    // copy back only the 4-byte token id; d_logits_ is then scratch, NOT logits. Everything else is exactly
    // forward_token() + sample_next(). Callers that read d_logits_ (dump-logits) must use forward_token().
    bool forward_token_and_sample(int32_t token_id,
                                  const SamplingParams& params,
                                  const std::vector<int32_t>& recent_tokens,
                                  int32_t& out_token,
                                  std::string& err,
                                  const server::JsonGrammarRunner* grammar = nullptr,
                                  server::ToolChoiceRunner* tool_choice = nullptr);

    // Run one lossless DFlash2 draft + target verify + fast GPU rollback + commit round.
    // `anchor_tok` is the already-sampled token sitting at `pos_` (not yet forwarded through target).
    // Appends 1..min(block_size, max_new_tokens) newly emitted tokens to `out_tokens` (stopping at EOS/EOT).
    // When `grammar` or `tool_choice` is non-null and active, uses forced-token speculation + valid-token masking.
    bool speculative_step(int32_t anchor_tok,
                          uint32_t max_new_tokens,
                          const SamplingParams& params,
                          const std::vector<int32_t>& recent_tokens,
                          std::vector<int32_t>& out_tokens,
                          std::string& err,
                          server::JsonGrammarRunner* grammar = nullptr,
                          server::ToolChoiceRunner* tool_choice = nullptr);

    // Read current logits [vocab_size] to host (for diagnostics/tests).
    bool copy_logits_to_host(std::vector<float>& out_logits, std::string& err);

    int32_t live_lcp() const { return live_lcp_; }
    int32_t radix_lcp() const { return radix_lcp_; }
    uint32_t kv_spill_pages() const;
    int32_t current_pos() const { return pos_; }
    uint32_t max_ctx() const { return max_ctx_; }
    bool q4_kv() const { return q4_kv_; }
    bool gdn_state_fp16() const { return gdn_state_fp16_; }
    uint32_t active_expert_slots() const { return active_expert_slots_; }
    uint32_t max_kv_pages() const { return max_kv_pages_; }
    uint32_t allocated_kv_pages() const { return allocated_kv_pages_; }
    uint32_t kv_vram_cap_pages() const { return vram_kv_page_cap_; }
    static constexpr uint32_t kv_page_tokens() { return kernels::QsaKvView::kPageTokens; }
    uint32_t vram_kv_pages() const { return vram_kv_pages_; }
    uint32_t host_kv_pages() const { return host_kv_pages_; }
    uint32_t free_host_kv_pool_pages() const { return static_cast<uint32_t>(free_host_kv_pool_.size()); }
    uint32_t nvme_spilled_pages() const { return nvme_spilled_pages_; }
    uint32_t nvme_stage_slot_count() const { return static_cast<uint32_t>(nvme_stage_slots_.size()); }
    uint64_t runtime_vram_bytes() const { return runtime_vram_.capacity(); }
    uint64_t idx_scores_cap_blocks() const { return d_idx_scores_cap_blocks_; }
    bool has_nvme_spilled_kv() const { return nvme_spilled_pages_ > 0u; }
    // Demand page-in of NVMe-spilled cold KV layer slices selected by QSA indexer top-k.
    // Fast-path no-op (single untaken branch) when nvme_spilled_pages_ == 0.
    // When d_cells == nullptr, stages all NVMe-spilled pages <= (max_token_pos >> 10).
    bool stage_nvme_kv_pages(uint32_t qsa_layer,
                             const int32_t* d_cells,
                             uint32_t count,
                             bool compact_blocks,
                             uint32_t max_token_pos,
                             std::string& err);
    bool ensure_kv_pages(uint32_t needed_tokens,
                         std::string& err,
                         bool allow_spill_unwritten = false,
                         bool for_full_restore = false);
    bool release_kv_pages(std::string& err, bool reclaim_host_pool = true);
    bool read_live_kv_page(uint32_t page_idx, uint8_t* dst, std::string& err);
    bool write_live_kv_page(uint32_t page_idx, const uint8_t* src, std::string& err);
    kernels::QsaKvView kv_view(uint32_t qsa_layer) const {
        return kernels::QsaKvView{d_kv_page_ptrs_, qsa_layer, d_idx_page_ptrs_, q4_kv_, /*idx_fp8=*/true};
    }
    uint64_t kv_page_bytes() const { return kv_view(0u).page_bytes(); }
    uint64_t kv_layer_stride() const { return kv_view(0u).layer_stride(); }
    uint64_t kv_idx_pool_off() const { return kv_view(0u).idx_pool_off(); }
    uint32_t kv_slots_per_page() const { return kv_view(0u).slots_per_page(); }
    uint64_t kv_idx_layer_stride() const { return kv_view(0u).idx_layer_stride(); }
    uint64_t kv_idx_page_bytes() const { return kv_view(0u).idx_page_bytes(); }
    uint32_t kv_idx_pages_per_chunk() const { return kv_view(0u).idx_pages_per_chunk(); }
    uint32_t kv_idx_slots_per_chunk() const { return kv_view(0u).idx_slots_per_chunk(); }
    uint32_t ple_cache_entries() const { return ple_cache_layout_.entries; }
    uint32_t ple_cache_mb() const { return ple_cache_layout_.cache_mb; }
    RadixCacheStats radix_cache_stats() const {
        RadixCacheStats st = radix_cache_.stats();
        disk_cache_.fill_stats(st);
        return st;
    }
    const PrefixLogitCache& prefix_logit_cache() const { return prefix_logit_cache_; }
    const EngineStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }
    void set_profile(bool enabled) { profile_ = enabled; }
    void set_deterministic_promotions(bool enabled) { deterministic_promotions_ = enabled; }
    bool deterministic_promotions() const { return deterministic_promotions_; }
    // All-VRAM batched prefill sums routed experts exactly, so repeat runs give identical bits (costs prefill speed).
    void set_deterministic_prefill(bool enabled) { deterministic_prefill_ = enabled; }
    bool deterministic_prefill() const { return deterministic_prefill_; }
    void set_spec_window(uint32_t w) { spec_window_ = std::clamp(w, 2u, kMaxVerifyWindow); }
    uint32_t spec_window() const { return spec_window_; }
    void set_spec_relaxed(float tau, float min_entropy = 1.2f) {
        spec_relaxed_.tau = (tau > 0.0f) ? tau : 0.0f;
        spec_relaxed_.min_entropy = (min_entropy >= 0.0f) ? min_entropy : 0.0f;
        spec_relaxed_override_ = true;
    }
    SpecRelaxedConfig spec_relaxed() const {
        return spec_relaxed_;
    }
    CrossRequestSuffixCache& suffix_cache() { return suffix_cache_; }
    const CrossRequestSuffixCache& suffix_cache() const { return suffix_cache_; }
    void record_suffix_cache_output(const int32_t* tokens, size_t count) {
        suffix_cache_.record_output(tokens, count);
    }

    // Pre-warm the Unified VRAM Expert Cache from a saved 40x256 hot-expert profile (.extensa-warm-cache.bin).
    // Returns false only on CUDA error (missing file returns true with *out_loaded = 0).
    bool load_warm_profile(const std::string& path, std::string& err, uint32_t* out_loaded = nullptr);
    // Blend observed session expert frequencies into `path` (atomic write via .tmp + rename).
    bool save_warm_profile(const std::string& path, std::string& err) const;

private:
    bool fetch_ple_with_cache(const uint64_t row_ids[Qwen4A3BShape::kPleNumHeads],
                              uint8_t* dst_2048,
                              std::string& err);
    bool fetch_ple_batch_with_cache(const uint64_t* row_ids,
                                    uint32_t n_tok,
                                    uint8_t* dst_fp8,
                                    std::string& err);
    bool submit_decode_ple(const uint64_t* rows, uint32_t tokens, uint8_t* dst, std::string& err);
    bool finish_decode_ple(uint8_t* dst, std::string& err);
    bool run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err, bool xn_ready = false);
    bool run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready = false,
                                   uint16_t* mixed_f16_out = nullptr, bool inject_ready = false);
    bool resolve_and_run_moe(uint32_t layer_idx, std::string& err);
    bool resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode = false,
                                   bool pre_moe_graphed = false, bool mlp_x_f16_ready = false);
    bool forward_chunk(const int32_t* token_ids,
                       uint32_t batch,
                       bool compute_last_logits,
                       std::string& err,
                       bool verify_mode = false,
                       bool greedy_verify = false,
                       int32_t* verify_argmax_out_dev = nullptr,
                       int32_t* verify_topk_ids_dev = nullptr,
                       float* verify_topk_vals_dev = nullptr,
                       uint32_t verify_topk_k = 0,
                       uint32_t branch_split = 0u,
                       const uint16_t* vision_embs_bf16 = nullptr,
                       uint32_t* vision_cursor = nullptr,
                       uint32_t vision_emb_count = 0u,
                       const int32_t* d_mrope_pos3d_all = nullptr,
                       TreeSpecDesc tree = {});
    bool forward_prefill_gpu(const int32_t* token_ids,
                             uint32_t batch,
                             bool compute_last_logits,
                             std::string& err,
                             CancelCheck cancel = {},
                             bool* out_cancelled = nullptr,
                             const uint16_t* vision_embs_bf16 = nullptr,
                             uint32_t* vision_cursor = nullptr,
                             uint32_t vision_emb_count = 0u,
                             const int32_t* d_mrope_pos3d_all = nullptr,
                             bool defer_restore = false);
    // forward_prefill_gpu body; the public wrapper flushes deferred borrowed slots on every failed exit.
    bool forward_prefill_gpu_impl(const int32_t* token_ids,
                                  uint32_t batch,
                                  bool compute_last_logits,
                                  std::string& err,
                                  CancelCheck cancel,
                                  bool* out_cancelled,
                                  const uint16_t* vision_embs_bf16,
                                  uint32_t* vision_cursor,
                                  uint32_t vision_emb_count,
                                  const int32_t* d_mrope_pos3d_all,
                                  bool defer_restore);
    // Expert slots that would remain active after ensure_kv_pages(needed_tokens) carves new VRAM KV pages
    // (simulates the VRAM page branch only; idx_scores growth is re-checked after the real allocation).
    uint32_t estimate_active_slots_after_kv(uint32_t needed_tokens) const;
    // Safety net for >4K chunked prefill: restores any deferred low-water tail slots from host
    // so cancellation, error, reset, or tiny-VRAM fallback exits never leave corrupted resident experts.
    bool flush_deferred_borrowed_slots(std::string& err);
    bool rollback_verify_state(uint32_t accepted,
                               int32_t base_pos,
                               int32_t base_prev1,
                               int32_t base_prev2,
                               size_t base_hist_size,
                               const int32_t* verify_ids,
                               void* target_stream,
                               std::string& err);
    bool wait_commit_on_stream(std::string& err);
    bool sync_commit_stream(std::string& err);

    Qwen4Weights* w_{nullptr};
    DFlash2Drafter* drafter_{nullptr};
    Qwen4VisionEncoder vision_;
    uint32_t max_ctx_{4096};
    int32_t pos_{0};
    int32_t rope_delta_{0};
    bool has_multimodal_history_{false};
    std::vector<ImageSpanKey> history_image_spans_;
    int32_t prev_tok1_{-1};
    int32_t prev_tok2_{-1};
    bool last_req_aborted_{false};
    std::vector<int32_t> history_tokens_;

    // Stage 6A: Zero-VRAM O(1) Online Suffix Automaton (SAM) over full committed history (up to 256K tokens!)
    // Finds the EXACT longest repeated suffix of arbitrary length (not just 4/6-gram!) in O(1) amortized time!
    struct SamState {
        int32_t link{-1};
        int32_t len{0};
        int32_t last_pos{-1};
        int32_t k0{-1}, v0{-1};
        int32_t k1{-1}, v1{-1};
        int32_t overflow{-1};
    };
    std::vector<SamState> sam_nodes_;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> sam_overflow_;
    int32_t sam_last_{0};
    int32_t sam_find_edge(int32_t state, int32_t tok) const;
    void sam_set_edge(int32_t state, int32_t tok, int32_t dst);
    void sam_extend(int32_t tok, int32_t pos);
    bool sam_query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const;
    bool sam_query_suffix_after(int32_t anchor_tok, int32_t next_tok, int32_t& out_match_pos, uint32_t& out_match_len) const;
    void ngram_clear();
    void ngram_index_range(size_t begin_idx, size_t end_idx);
    void ngram_rebuild();

    // Phase 8/13A Elastic Demand-Paged KV + Compressed FP8 Pooled QSA Indexer + NVMe Cold-KV Spill
    bool open_nvme_spill_file(std::string& err);
    void close_nvme_spill_file();
    bool write_nvme_spill_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err);
    bool read_nvme_spill_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err);
    bool alloc_nvme_stage_chunk(std::string& err);
    void release_nvme_stage_chunks();
    void trim_host_kv_pool(uint32_t keep_pages = 0u);

    // Multi-branch deduplicated Radix Tree prefix cache (shares immutable 1,024-token KV pages across branches!)
    bool save_checkpoint_entry(std::string& err, bool force_streaming_flush = false, bool* out_stream_saved = nullptr,
                               RadixPrefixCache::Role role = RadixPrefixCache::Role::Optional,
                               bool skip_disk_save = false);
    bool restore_checkpoint_entry(PrefixCheckpoint& cp, std::string& err);
    bool try_restore_disk_prefix(const std::vector<int32_t>& prompt,
                                 bool allow_exact,
                                 uint32_t min_len_exclusive,
                                 uint32_t& out_restored_tokens,
                                 std::string& err,
                                 uint32_t sys_hint,
                                 bool full_prompt);
    bool save_multimodal_checkpoint_entry(std::string& err, bool prompt_end = false);
    PrefixCheckpoint* find_longest_multimodal_checkpoint(const std::vector<int32_t>& prompt,
                                                         const std::vector<ImageSpanKey>& prompt_spans,
                                                         bool allow_exact = false);
    static constexpr uint32_t kMaxCheckpoints = 64;
    static constexpr uint32_t kMaxMultimodalCheckpoints = 4;
    static constexpr uint32_t kMaxVisionEmbCacheEntries = 64;
    static constexpr uint64_t kMaxVisionEmbCacheBytes = 256ull << 20;  // 256 MiB RAM cap for BF16 vision embeddings
    static constexpr uint64_t kMaxCheckpointRamBytes = 1536ull << 20;      // 1.5 GiB default cap (laptop-safe)
    static constexpr uint64_t kMaxHighMemCheckpointRamBytes = 8192ull << 20;  // up to 8 GiB on 64 GB+ servers
    static uint64_t checkpoint_ram_cap_for(const HostMemInfo& hmem) {
        if (hmem.available_bytes > 0 && hmem.available_bytes < (3ull << 30)) {
            return RadixPrefixCache::kLowMemoryCap;
        }
        if (hmem.available_bytes == 0) {
            return kMaxCheckpointRamBytes;
        }
        // Continuous elastic base budget: 40% of currently available physical RAM, bounded
        // [1.5 GiB, 8 GiB] (was a flat 1.5 GiB below 16 GiB available RAM). Single large snapshots
        // can still be admitted case-by-case in save_checkpoint_entry with an OS RAM reserve.
        return std::clamp<uint64_t>(hmem.available_bytes * 2ull / 5ull,
                                    kMaxCheckpointRamBytes,
                                    kMaxHighMemCheckpointRamBytes);
    }
    static constexpr uint32_t kLazyStreamMinNewTokens = 16384u;
    static constexpr int64_t kLazyStreamMinIntervalSec = 60;
    struct VisionEmbCacheEntry {
        ImageGridTHW grid;
        uint64_t hash_lo{0};
        uint64_t hash_hi{0};
        uint32_t token_count{0};
        std::vector<uint16_t> embeddings_bf16;
        uint64_t last_used_seq{0};
    };
    int32_t live_lcp_{-1}, radix_lcp_{-1};
    void begin_prefix_lookup(const std::vector<int32_t>& ids, uint32_t hint);
    RadixPrefixCache radix_cache_;
    std::vector<std::unique_ptr<PrefixCheckpoint>> multimodal_checkpoints_;
    const PrefixCheckpoint* multimodal_prompt_{nullptr};
    std::vector<VisionEmbCacheEntry> vision_emb_cache_;
    uint64_t vision_emb_lru_seq_{0};
    DiskPrefixCache disk_cache_;
    PrefixLogitCache prefix_logit_cache_{kMaxCheckpoints};
    std::string disk_cache_dir_;
    uint64_t disk_cache_fingerprint_{0ull};
    uint32_t disk_cache_kv_mode_{0u};
    bool has_stream_saved_{false};
    uint32_t last_stream_save_tokens_{0u};
    std::chrono::steady_clock::time_point last_stream_save_time_{};

    void* stream_{nullptr};
    void* copy_stream_{nullptr};
    void* commit_stream_{nullptr};
    void* ev_router_{nullptr};
    void* ev_a_{nullptr};
    void* ev_b_{nullptr};
    void* ev_gpu_done_{nullptr};
    void* ev_pre_h2d_{nullptr};
    void* ev_combine_done_{nullptr};
    void* ev_promo_wait_{nullptr};
    void* ev_promo_batch_done_{nullptr};
    void* ev_pcie_dma_done_{nullptr};
    void* ev_commit_fork_{nullptr};
    void* ev_commit_done_{nullptr};
    // Large-Blackwell all_vram only (created iff ops::large_blackwell_decode(); 0 arena VRAM): parallel CUDA graph
    // branch running the shared expert concurrently with router -> plan -> grouped experts (fork/join per layer).
    void* moe_aux_stream_{nullptr};
    void* ev_moe_fork_{nullptr};
    void* ev_moe_join_{nullptr};
    // Fences the pinned h_b_ple_fp8_ staging buffer: recorded on stream_ after its H2D copy, synced before the next
    // round overwrites it. Cleared only after a sync of that event or a full stream sync in release().
    void* ev_ple_h2d_{nullptr};
    bool ple_h2d_recorded_{false};
    void* ev_arm_start_{nullptr};
    void* ev_arm_end_{nullptr};
    bool arm_probe_pending_{false};
    uint32_t arm_probe_hits_{0u};
    bool commit_pending_{false};
    bool profile_{false};
    bool deterministic_promotions_{false};
    bool deterministic_prefill_{false};  // EXTENSA_DETERMINISTIC_PREFILL at init; dump-logits turns it on
    uint32_t spec_window_{8};
    SpecRelaxedConfig spec_relaxed_{};
    bool spec_relaxed_override_{false};
    int adaptive_v_mode_{0};
    float draft_scale_{0.6f};
    float draft_top_p_{0.9f};
    float trim_override_{0.0f};
    bool sam_skip_on_{true};
    uint32_t sam_min_match_{5};
    bool sam_min_explicit_{false};
    bool draft_vocab_explicit_{false};
    CrossRequestSuffixCache suffix_cache_{};
    std::vector<int32_t> suffix_req_buf_;
    int32_t suffix_req_last_pos_{-1};
    bool vram_reclaim_{true};
    uint32_t decode_pcie_stage_slots_{0u};
    uint32_t promo_max_burst_{72u};
    uint32_t decode_pcie_min_cnt_{4u};
    uint64_t round_decode_hits_{0};
    uint64_t round_decode_misses_{0};
    float decode_miss_ema_{0.25f};
    uint32_t draft_oov_rej_{0};
    uint32_t draft_oov_rounds_{0};
    std::mt19937_64 rng_{42};
    EngineStats stats_{};
    ops::CpuNvfp4Pool cpu_pool_;
    ops::VkIgpuNvfp4 vk_igpu_;
    bool igpu_enabled_{false};
    uint32_t igpu_min_u_{8};
    float igpu_frac_{0.45f};
    ops::BlasContext blas_;
    DecodeGraphManager decode_graphs_;

    VramArena runtime_vram_;

    // Recurrent & KV state buffers (zeroed on reset())
    // Layout: [d_gdn_state_[0..29]] followed contiguously by [d_small_state_base_: conv_hist, ple_hist, idx_tail].
    uint64_t state_zero_bytes_{0};
    uint64_t gdn_state_total_bytes_{0};
    uint64_t small_state_bytes_{0};
    uint64_t gdn_conv_layer_stride_floats_{0};
    uint64_t idx_tail_total_bytes_{0};
    uint64_t idx_tail_snap_stride_bytes_{0};
    uint8_t* d_state_base_{nullptr};
    uint8_t* d_small_state_base_{nullptr};
    uint8_t* d_idx_tail_base_{nullptr};
    bool gdn_state_fp16_{true};
    std::array<void*, Qwen4A3BShape::kNumGdnLayers> d_gdn_state_{};
    std::array<float*, Qwen4A3BShape::kNumGdnLayers> d_gdn_conv_hist_{};
    float* d_ple_hist_{nullptr};
    std::array<float*, Qwen4A3BShape::kNumQsaLayers> d_idx_tail_{};
    std::array<uint64_t, Qwen4A3BShape::kNumQsaLayers> idx_tail_off_{};
    // Phase 8/13A Elastic Demand-Paged KV + Stage 6B VRAM-Resident Pooled QSA Indexer + NVMe Cold-KV Spill
    struct KvPageMeta {
        bool in_vram{false};
        uint32_t vram_slab{0};           // 0-based slab index from top of expert_cache_vram
        void* host_ptr{nullptr};         // non-null when backed by GPU-mapped pinned host RAM
        uint8_t* dev_ptr{nullptr};
        uint8_t* idx_vram_ptr{nullptr};  // non-null compact 0.32 MiB VRAM pooled-k page when KV page spilled!
        void* idx_host_ptr{nullptr};     // rare pinned-mapped idx fallback when VRAM idx pool is exhausted
        int32_t nvme_slot{-1};           // >= 0 when cold KV page is spilled to unlinked NVMe temp file
    };
    struct NvmeStageChunk {
        void* host_ptr{nullptr};         // (kNumQsaLayers - 1 + kNvmeStageChunkSlots) * layer_stride, pinned+mapped
        uint8_t* dev_ptr{nullptr};
        uint64_t layer_stride{0};
    };
    struct NvmeStageSlot {
        uint8_t* host_ptr{nullptr};      // chunk.host_ptr + (kNumQsaLayers - 1 + local_idx) * layer_stride
        uint8_t* chunk_dev_base{nullptr};
        uint32_t local_idx{0};
        int32_t page_id{-1};
        int32_t qsa_layer{-1};
        uint64_t last_used{0};
        uint64_t pinned_gen{0};
    };
    uint32_t max_kv_pages_{0};
    uint32_t allocated_kv_pages_{0};
    uint32_t vram_kv_pages_{0};
    uint32_t vram_kv_page_cap_{32};
    bool nvme_spill_enabled_{true};
    uint32_t host_kv_page_cap_{UINT32_MAX};  // UINT32_MAX = auto (>= 4 GiB MemAvailable headroom)
    uint64_t expert_pin_initial_cap_bytes_{0};  // initial expert pin cap for elastic rebalance
    bool alloc_kv_pinned_mapped(void*& out_host,
                                void*& out_dev,
                                uint64_t bytes,
                                std::string& err,
                                bool* out_oom = nullptr);
    uint32_t host_kv_pages_{0};
    uint32_t nvme_spilled_pages_{0};
    uint32_t nvme_next_slot_{0};
    std::array<uint64_t, 16> nvme_page_mask_{};
#ifdef _WIN32
    void* nvme_spill_handle_{nullptr};
#else
    int nvme_spill_fd_{-1};
#endif
    std::vector<NvmeStageChunk> nvme_stage_chunks_;
    std::vector<NvmeStageSlot> nvme_stage_slots_;
    std::vector<int32_t> nvme_page_layer_to_slot_;
    uint64_t nvme_lru_tick_{0};
    uint64_t nvme_stage_gen_{0};
    std::string nvme_spill_dir_;
    std::vector<int32_t> h_nvme_cells_buf_;
    std::vector<uint8_t> h_nvme_spill_bounce_;
    bool q4_kv_{false};
    uint32_t active_expert_slots_{0};
    // >4K chunked prefill low-water mark: while restore is deferred between 4K chunks, slots
    // [deferred_active_slots_ .. active_expert_slots_-1] hold scratch; 0xFFFFFFFF = clean.
    uint32_t deferred_active_slots_{0xFFFFFFFFu};
    uint8_t** d_kv_page_ptrs_{nullptr};
    uint8_t** h_kv_page_ptrs_{nullptr};
    uint8_t** d_idx_page_ptrs_{nullptr};
    uint8_t** h_idx_page_ptrs_{nullptr};
    std::vector<KvPageMeta> kv_pages_;
    std::vector<std::pair<void*, uint8_t*>> free_host_kv_pool_;
    std::vector<uint8_t*> free_idx_vram_pool_;
    float* d_idx_scores_static_{nullptr};
    uint64_t d_idx_scores_static_cap_blocks_{0};
    uint64_t d_idx_scores_cap_blocks_{0};
    uint32_t d_idx_scores_borrowed_slots_{0};
    VramArena idx_scores_dyn_vram_;

    // Scratch activation buffers
    uint16_t* d_emb_bf16_{nullptr};
    float* d_R_{nullptr};
    float* d_xn_{nullptr};
    float* d_hc_lo_{nullptr};
    float* d_hc_gate_{nullptr};
    float* d_hc_inject_{nullptr};
    float* d_mixed_{nullptr};
    float* d_block_out_{nullptr};

    // Wave 5B W5 scratch: allocated ONLY when the matching EXTENSA_W5_F* switch is on at init
    // (zero VRAM delta when every switch is off). F1 ping-pong R/inject outputs: the fused
    // hc_read_fused_q6_fp8_batch_with_residual kernel forbids R_in == R_out (designated writer
    // CTAs publish R_new while other CTAs still stream R_in), so R_out lands in this scratch and
    // the updated residual/inject are copied back to d_R_/d_hc_inject_ once per HC read.
    // Partial R overlap is unsupported. Graph-capture safe (fixed pointers, D2D copies only).
    float* d_w5_f1_r_{nullptr};             // kHcStreamDim floats (single-token path)
    float* d_w5_f1_inj_{nullptr};           // kHcCount floats (single-token path)
    uint32_t* d_w5_router_done_{nullptr};   // F2: 4-byte self-resetting router retirement counter (zero at alloc)

    // Wave 5C unified spec graph (EXTENSA_UNIFIED_SPEC_GRAPH, default OFF): device-indirect
    // accept + state-commit tail. Allocated ONLY when the switch is on at init (zero VRAM delta
    // when off). Per round: ONE H2D of the pinned h_w5c_params_ into d_w5c_params_, ONE graph
    // replay of the accept -> GDN/PLE/QSA commit -> DFlash2 reseed tail, ONE D2H of the result
    // (reuses the existing d_verify_res_/h_verify_res_ slots) + ONE stream sync.
    bool w5c_unified_ready_{false};
    bool w5c_reanchor_{false};
    kernels::VerifyAcceptParams* d_w5c_params_{nullptr};
    kernels::VerifyAcceptParams* h_w5c_params_{nullptr};  // pinned host fill slot
    kernels::QsaLayerCommitDesc* d_w5c_qsa_descs_{nullptr};  // filled once at init (stable views)
    // Registered host BF16 embedding table: device-readable rows for the DFlash2
    // anchor-embed reseed kernel (spec_fold_df2_load_anchor_embed_dev). nullptr when off.
    uint16_t* w5c_emb_mapped_{nullptr};
    // Unified spec-tail graph cache: <= 8 keys (bit0 greedy, bit1 GDN f16_inline, bit2 tree).
    // Everything round-varying flows through the params/result device slots, never recapture.
    struct W5cSpecGraphSlot {
        bool capture_failed{false};  // Eager until release for this key.
        void* exec{nullptr};
    };
    std::array<W5cSpecGraphSlot, 8> w5c_graph_slots_{};
    uint64_t w5c_graph_captures_{0};
    uint64_t w5c_unified_rounds_{0};

    uint8_t* d_ple_raw_fp8_{nullptr};
    float* d_ple_emb_{nullptr};
    float* d_ple_key_raw_{nullptr};
    float* d_ple_key_{nullptr};
    float* d_ple_val_{nullptr};
    float* d_ple_query_{nullptr};
    float* d_ple_gated_{nullptr};
    float* d_ple_norm_{nullptr};

    float* d_gdn_qkv_in_{nullptr};
    float* d_gdn_qkv_{nullptr};
    float* d_gdn_z_{nullptr};
    float* d_gdn_alpha_{nullptr};
    float* d_gdn_beta_in_{nullptr};
    float* d_gdn_gate_{nullptr};
    float* d_gdn_beta_{nullptr};
    float* d_gdn_attn_{nullptr};
    float* d_gdn_out_{nullptr};

    float* d_qsa_qfull_{nullptr};
    float* d_qsa_k_{nullptr};
    float* d_qsa_v_{nullptr};
    float* d_qsa_q_{nullptr};
    float* d_qsa_attn_{nullptr};
    float* d_idx_qk_{nullptr};
    float* d_idx_scores_{nullptr};
    int32_t* d_idx_cells_{nullptr};

    float* d_router_logits_{nullptr};
    int32_t* d_router_ids_{nullptr};
    float* d_router_weights_{nullptr};
    float* d_shared_gate_{nullptr};
    float* d_shared_up_{nullptr};
    float* d_shared_inter_{nullptr};
    float* d_shared_out_{nullptr};
    float* d_shared_gate_scalar_{nullptr};
    float* d_moe_inter_{nullptr};
    const uint8_t** d_slot_ptrs_{nullptr};
    float* d_hit_weights_{nullptr};
    float* d_cpu_moe_out_{nullptr};
    uint8_t* d_miss_staging_{nullptr};  // fallback if cache_slots < 8

    float* d_logits_{nullptr};
    // Bytes actually reserved for d_logits_ (>= rows * kVocabSize * 4). Large-Blackwell all_vram no-drafter builds
    // widen the 1-row buffer to the B=1 screened lm_head scratch; every other configuration keeps the exact size.
    size_t logits_alloc_bytes_{0};
    int32_t* d_argmax_id_{nullptr};

    // DFlash2 + Stage 6A SAM verify rollback buffers (Stage 4 R4 immutable GDN state/conv/PLE -> V=16 fits cleanly!)
    static constexpr uint32_t kMaxVerifyWindow = 16;
    static constexpr uint32_t kMaxLogitsRows = 8;  // SAM V=9..16 uses fused argmax (never touches d_logits_!)
    static constexpr uint32_t kMaxDraftRows = 16;  // >= DFlash2 block_size-1 upper bound (dflash2.cpp:69)
    uint64_t gdn_state_layer_stride_elems_{0};
    std::array<uint8_t*, kMaxVerifyWindow - 1> d_verify_idx_tail_snaps_{};
    float* d_verify_gdn_conv_in_{nullptr};  // [30, 8, 8192] raw pre-conv QKV inputs (7.5 MiB)
    float* d_verify_ple_norm_{nullptr};     // [8, 8192] raw pre-conv PLE norm inputs (0.25 MiB)
    float* d_verify_gdn_qkv_{nullptr};      // [30, 8, 8192] (nullptr when EXTENSA_VRAM_RECLAIM=1 -> -15 MiB!)
    const float** d_gdn_conv_w_ptrs_{nullptr};  // [30] device pointers to lw.gdn_conv1d for inline GDN commit
    float* d_verify_gdn_gate_{nullptr};     // [30, 8, 32]
    float* d_verify_gdn_beta_{nullptr};     // [30, 16, 32]
    float* d_verify_qsa_idx_k_{nullptr};    // [10, 16, 128] raw indexer keys for exact Branch B commit (80 KB)
    int32_t* d_verify_argmax_ids_{nullptr};
    kernels::VerifyAcceptResult* d_verify_res_{nullptr};
    int32_t* d_verify_draft_ids_{nullptr};
    int32_t* d_pen_ids_{nullptr};
    uint32_t* d_pen_counts_{nullptr};

    // Grouped GPU MoE scratch (Stage 4 R2+R5: kMaxPrefillBatch 32->16, d_w_bf16_scratch_ borrowed during GPU prefill!)
    float* d_b_moe_inter_{nullptr};         // [16 * 8, 512]
    const uint8_t** d_g_unique_slots_{nullptr};
    uint32_t* d_g_unique_off_{nullptr};
    uint32_t* d_g_unique_cnt_{nullptr};
    uint32_t* d_g_pair_tok_{nullptr};
    float* d_g_pair_w_{nullptr};
    // Phase 4: Selective decode PCIe miss-splitting staging slots + dedicated 6 KB grouped metadata
    static constexpr uint32_t kDecodePcieStageSlots = 4u;
    static constexpr uint32_t kMaxDecodePciePerLayer = 8u;
    uint8_t* d_decode_pcie_stage_{nullptr};
    const uint8_t** d_p_unique_slots_{nullptr};
    uint32_t* d_p_unique_off_{nullptr};
    uint32_t* d_p_unique_cnt_{nullptr};
    uint32_t* d_p_pair_tok_{nullptr};
    float* d_p_pair_w_{nullptr};
    // Stage 5B: Device-side MoE route planner mirror (40 KB, synced only at round boundaries!)
    int32_t* d_expert_to_slot_{nullptr};
    uint32_t* d_num_unique_hits_{nullptr};
    bool device_expert_map_dirty_{true};

    // Batched chunk/verify scratch (allocated inside runtime_vram_, up to kMaxPrefillBatch=16 tokens)
    static constexpr uint32_t kMaxPrefillBatch = 16;
    // Non-verify chunked prefill/decode width (forward_chunk callers in engine_prefill*.cpp only).
    // Wave 3C audit (8 -> 16): every forward_chunk buffer is sized by kMaxPrefillBatch (d_b_*, d_b_moe_inter_,
    // h_b_* pinned slices, resolve_and_run_moe_batch hit/miss tables) or kMaxVerifyWindow (d_idx_cells_), both 16.
    // Kernels with a hard B <= 8 limit (Q6 TC GEMV tiles, hc_read_fused_q6_fp8_batch, QSA radix/GVR selects,
    // moe_router_top8_gate_q8_plan_batch, decode graphs) are either tiled in 8-row slices by forward_chunk or
    // gated on batch <= 8 with a generic fallback; this is the same path the 16-token verify window already runs.
    // Non-verify forward_chunk only computes last-row logits, so kMaxLogitsRows (8) and the B <= 8
    // gemv_q6_lmhead_topk_batch cap (verify-only) are untouched. kMaxVerifyWindow stays independent.
    static constexpr uint32_t kMaxDecodeChunk = 16;
    static_assert(kMaxDecodeChunk <= kMaxPrefillBatch, "forward_chunk scratch is sized by kMaxPrefillBatch");
    uint16_t* d_x_bf16_scratch_{nullptr};  // 16 x 8192 BF16 (also reused for NVFP4 x_f16)
    uint16_t* d_b_emb_bf16_{nullptr};      // 32 x 2048 BF16
    uint8_t* d_b_ple_fp8_{nullptr};        // 32 x 2048 FP8
    float* d_b_R_{nullptr};                // 32 x 8192
    float* d_b_xn_{nullptr};               // 32 x 8192
    float* d_b_hc_lo_{nullptr};            // 32 x 256
    float* d_b_hc_gate_{nullptr};          // 32 x 8192
    float* d_b_hc_inject_{nullptr};        // 32 x 4
    // Wave 5B F1 batched ping-pong scratch (chunk path; the fused launcher caps at 8 tokens/call):
    float* d_b_w5_f1_r_{nullptr};          // 8 x kHcStreamDim
    float* d_b_w5_f1_inj_{nullptr};        // 8 x kHcCount
    float* d_b_mixed_{nullptr};            // 32 x 2048
    float* d_b_block_out_{nullptr};        // 32 x 2048
    float* d_b_tmp8192_{nullptr};          // 32 x 8192 (reused for ple_key/query/gated/norm, gdn_qkv, qsa_qfull)
    float* d_b_tmp4096_{nullptr};          // 32 x 4096 (reused for gdn_z, gdn_attn, gdn_out, qsa_attn)
    float* d_b_tmp2048_{nullptr};          // 32 x 2048 (reused for ple_emb, ple_val, shared_out, cpu_moe_out)
    float* d_b_tmp512_{nullptr};           // 32 x 640  (reused for qsa_k, qsa_v, idx_qk, shared_gate/up/inter)
    float* d_b_tmp512_b_{nullptr};         // 32 x 512  (second 512-wide slot for qsa_v / shared_up)
    float* d_b_tmp512_c_{nullptr};         // 32 x 512  (third 512-wide slot for shared_inter)
    float* d_b_small_a_{nullptr};          // 32 x 256  (reused for gdn_alpha, router_logits)
    float* d_b_small_b_{nullptr};          // 32 x 32   (reused for gdn_beta, shared_gate_scalar)
    int32_t* d_b_router_ids_{nullptr};     // 32 x 8
    float* d_b_router_weights_{nullptr};   // 32 x 8
    const uint8_t** d_b_slot_ptrs_{nullptr}; // 32 x 8
    float* d_b_hit_weights_{nullptr};        // 32 x 8
    uint8_t* d_b_q8_pkt_{nullptr};           // B7: 16 x (128 * 24B) contiguous GPU-quantized Q8_16 D2H packet (48 KB)

    // Persistent pinned host batch buffers (for safe async H2D/D2H during forward_batch)
    int32_t* h_b_ids_{nullptr};            // 32 x 8
    float* h_b_weights_{nullptr};          // 32 x 8
    const uint8_t** h_b_slot_ptrs_{nullptr}; // 32 x 8
    float* h_b_hit_weights_{nullptr};      // 32 x 8
    const uint8_t** h_g_unique_slots_{nullptr};
    uint32_t* h_g_unique_off_{nullptr};
    uint32_t* h_g_unique_cnt_{nullptr};
    uint32_t* h_g_pair_tok_{nullptr};
    float* h_g_pair_w_{nullptr};
    const uint8_t** h_p_unique_slots_{nullptr};
    uint32_t* h_p_unique_off_{nullptr};
    uint32_t* h_p_unique_cnt_{nullptr};
    uint32_t* h_p_pair_tok_{nullptr};
    float* h_p_pair_w_{nullptr};
    int32_t* h_verify_argmax_ids_{nullptr};
    kernels::VerifyAcceptResult* h_verify_res_{nullptr};
    int32_t* h_verify_draft_ids_{nullptr};
    float* h_b_mixed_{nullptr};            // 32 x 2048 (256 KB)
    float* h_b_cpu_out_{nullptr};          // 32 x 2048 (256 KB)
    uint8_t* h_b_q8_pkt_{nullptr};         // B7: 16 x 3072B contiguous pinned Q8_16 activation packet (48 KB)
    uint16_t* h_b_cpu_out_f16_{nullptr};   // B7: 16 x 2048 FP16 CPU partial output return (64 KB)
    uint16_t* h_b_emb_{nullptr};           // 32 x 2048 (128 KB)
    uint8_t* h_b_ple_fp8_{nullptr};        // 32 x 2048 (64 KB)

    // Small pinned host buffers for fast async transfers
    void* h_pinned_block_{nullptr};
    void release_mega_host();
    bool h_mega_pinned_is_pageable_{false};
    void* h_mega_pinned_{nullptr};  // Lazy host block for layerwise GPU prefill (grows up to 16K mega-batch)
    uint64_t h_mega_pinned_bytes_{0};
    uint16_t* h_prefill_cpu_mixed_{nullptr};  // Lazy pinned [cap_toks, 2048] BF16 activations for hybrid CPU prefill MoE
    uint16_t* h_prefill_cpu_out_{nullptr};    // Lazy pinned [cap_toks, 2048] FP16 partial outputs for hybrid CPU prefill MoE
    uint32_t h_prefill_cpu_cap_toks_{0};
    int32_t* h_router_ids_{nullptr};
    float* h_router_weights_{nullptr};
    int32_t* h_argmax_id_{nullptr};
    const uint8_t** h_slot_ptrs_{nullptr};
    float* h_hit_weights_{nullptr};
    float* h_mixed_{nullptr};
    float* h_cpu_moe_out_{nullptr};
    uint8_t* h_ple_fp8_{nullptr};
    uint8_t* h_promo_bounce_{nullptr};  // 1 x kExpertSlotBytes (~1.7 MiB) for async LRFU promotion

    // 8-slot race-free async LRFU background promotion ring on copy_stream_
    static constexpr uint32_t kPromoRing = 8;
    struct PromoSlot {
        void* ev_wait{nullptr};
        void* ev_done{nullptr};
        uint8_t* h_bounce{nullptr};
        uint32_t vram_slot{0};
        uint32_t expert_gid{0};
        bool active{false};
    };
    std::array<PromoSlot, kPromoRing> promo_ring_{};
    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<uint8_t> miss_seen_bit_;   // 2-hit admission filter once cache is full
    std::vector<float> expert_lrfu_;       // Stage 4 C3/C4: unique-round exposed-criticality LRFU score
    std::vector<double> expert_session_hits_;  // Cumulative session hits for warm-profile learning
    double lrfu_inv_decay_{1.0};           // Stage 4 C1: O(1) lazy global decay multiplier
    uint64_t lrfu_step_counter_{0};
    uint32_t free_slot_cursor_{0};
    uint32_t rounds_since_prefill_{0};

    // Stage 4 C1: O(log N) L1-resident indexed binary min-heap over resident VRAM slots
    std::vector<uint32_t> heap_slot_;
    std::vector<int32_t> slot_heap_pos_;
    void heap_clear();
    void heap_rebuild();
    void heap_sift_up(size_t pos);
    void heap_sift_down(size_t pos);
    void heap_push(uint32_t slot);
    void heap_remove(uint32_t slot);
    void heap_update(uint32_t slot);
    int32_t heap_pop_min();
    float heap_min_score() const;
    void maybe_rescale_lrfu();

    // Stage 4 C5 + B7: Idle-DDR5 inter-round promotion burst + off-critical-path bookkeeping + 256-entry backlog
    struct PendingPromo {
        uint32_t vram_slot{0};
        uint32_t expert_gid{0};
    };
    static constexpr uint32_t kRoundLogMaxEntries = 128u;
    static constexpr uint32_t kMaxPromoBacklog = 256u;
    struct RoundLayerLog {
        uint8_t valid{0};
        uint8_t n_hits{0};
        uint8_t n_misses{0};
        uint8_t pad{0};
        float cpu_compute_ms{0.0f};
        uint8_t hit_exp[kRoundLogMaxEntries]{};
        uint8_t hit_cnt[kRoundLogMaxEntries]{};
        uint8_t miss_exp[kRoundLogMaxEntries]{};
        uint8_t miss_cnt[kRoundLogMaxEntries]{};
    };
    std::array<RoundLayerLog, Qwen4A3BShape::kNumLayers> round_layer_log_{};
    bool round_log_has_pending_{false};
    uint32_t round_bookkeep_counter_{0u};
    uint32_t pcie_base_burst_{18u};
    double gpu_base_ms_{0.025};
    double gpu_per_hit_ms_{0.0065};
    std::vector<uint32_t> slot_last_hit_round_;
    std::vector<uint32_t> promo_queue_;
    std::vector<uint32_t> promo_backlog_;
    std::vector<uint8_t> promo_queued_bit_;
    std::vector<uint32_t> expert_last_miss_step_;
    std::vector<PendingPromo> pending_round_promos_;
    std::vector<PendingPromo> in_place_round_promos_;
    bool promo_wait_recorded_{false};
    int32_t try_claim_inplace_victim(uint32_t layer_idx, float proj_score, float hyst);
    void apply_deferred_round_bookkeeping();
    void seed_promo_backlog(const std::vector<float>& prompt_hits);
    void publish_in_place_promos();
    bool drain_promo_ring(bool blocking, bool update_device_map, std::string& err);
    bool drain_round_promotions(bool blocking, std::string& err);
    bool flush_round_promotions(std::string& err);

    // Direct-mapped in-RAM PLE row cache (default 8 MiB = 65,536 rows x 128 B, runtime power-of-2 1..256 MiB)
    PleCacheLayout ple_cache_layout_{};
    std::vector<uint64_t> ple_cache_tags_;
    std::vector<uint8_t> ple_cache_data_;
    // One decode round. Each coalesced row adds at most a page gap plus its bytes.
    struct DecodePleBatch {
        static constexpr size_t kRows = kMaxVerifyWindow * Qwen4A3BShape::kPleNumHeads;
        uint32_t positions[kRows];
        uint64_t rows[kRows];
        size_t offsets[kRows];
        IoReadReq reads[kRows];
        uint8_t data[kRows * (4096 + Qwen4A3BShape::kPleRowDim)];
        size_t misses;
        size_t count;
    };
    std::unique_ptr<DecodePleBatch> decode_ple_;
    std::vector<uint8_t> ple_mega_buf_;

    // Reusable host logits buffer (only used when temperature > 0)
    std::vector<float> h_logits_;

    // Wave 3B q4x-join: Zero-VRAM GPU-mapped pinned host arena for direct router+Q8 publication
    // and zero-copy mapped FP16 CPU partial return (eliminates 40x cross-stream Q8 syncs,
    // 80x D2H DMAs, 40x ev_router_ syncs, and 40x CPU->GPU H2D DMAs while preserving pcie_split!).
    struct alignas(128) DeviceJoinSlot {
        int32_t router_ids[64];         // [8, 8] (256 B)
        float router_weights[64];       // [8, 8] (256 B)
        int8_t q8_even[8 * 1024];       // [8, 128, 8] (8192 B)
        int8_t q8_odd[8 * 1024];        // [8, 128, 8] (8192 B)
        int32_t q8_bias12[8 * 128];     // [8, 128] (4096 B)
        float q8_scales[8 * 128];       // [8, 128] (4096 B)
        uint16_t cpu_out_f16[8 * 2048]; // [8, 2048] FP16 CPU partial return (32768 B)
        alignas(64) uint32_t gpu_router_seq;
        alignas(64) uint32_t gpu_q8_done;
    };
    struct alignas(128) DeviceJoinArena {
        DeviceJoinSlot slots[2];
    };
    struct DeviceJoinState {
        DeviceJoinArena* h_arena{nullptr};
        DeviceJoinArena* d_arena{nullptr};
        uint32_t slot_seq[2]{0u, 0u};
        uint32_t slot_q8_target[2]{0u, 0u};
        bool init_failed{false};

        ~DeviceJoinState() {
            if (h_arena != nullptr) {
                cuda_free_pinned_small(h_arena);
                h_arena = nullptr;
                d_arena = nullptr;
            }
        }
    };
    DeviceJoinState device_join_{};
    bool ensure_device_join_arena(std::string& err);
};

// Wave 3B q4x-join device publication & zero-copy mapped combine kernels (implemented in src/models/qwen4_moe/ops_hc_ple.cu).
namespace kernels {

bool device_join_gpu_supported();
bool device_join_kick_stream(void* stream, std::string& err);

bool moe_router_top8_q8_plan_publish(const float* router_logits_dev,
                                     const float* mixed_dev,
                                     const int32_t* layer_expert_to_slot_dev,
                                     const uint8_t* cache_base_dev,
                                     uint64_t slot_bytes,
                                     uint32_t hidden,
                                     uint32_t batch,
                                     const uint8_t** out_unique_slots_dev,
                                     uint32_t* out_unique_off_dev,
                                     uint32_t* out_unique_cnt_dev,
                                     uint32_t* out_pair_tok_dev,
                                     float* out_pair_w_dev,
                                     uint32_t* out_num_unique_hits_dev,
                                     int32_t* mapped_router_ids_dev,
                                     float* mapped_router_weights_dev,
                                     int8_t* mapped_q8_even_dev,
                                     int8_t* mapped_q8_odd_dev,
                                     int32_t* mapped_q8_bias12_dev,
                                     float* mapped_q8_scales_dev,
                                     uint32_t* mapped_gpu_router_seq_dev,
                                     uint32_t* mapped_gpu_q8_done_dev,
                                     uint32_t publish_seq,
                                     void* stream,
                                     std::string& err);

bool moe_combine_mapped_post_residual_rmsnorm(float* R_dev,
                                              const float* routed_out_dev,
                                              const float* shared_out_dev,
                                              const float* shared_gate_scalars_dev,
                                              const uint16_t* mapped_cpu_out_f16_dev,
                                              uint32_t has_gpu_mask,
                                              uint32_t has_cpu_mask,
                                              const float* inject_dev,
                                              const float* next_gamma_dev,
                                              float* xn_out_dev,
                                              uint32_t hidden,
                                              uint32_t hc,
                                              float eps,
                                              uint32_t batch,
                                              void* stream,
                                              std::string& err,
                                              const uint16_t* next_block_inject_bf16_dev = nullptr,
                                              float* next_inject_out_dev = nullptr);

bool add_gated_shared_batch_f16_cpu_mapped(float* routed_out_dev,
                                           const float* shared_out_dev,
                                           const float* shared_gate_scalars_dev,
                                           const uint16_t* mapped_cpu_out_f16_dev,
                                           uint32_t has_gpu_mask,
                                           uint32_t has_cpu_mask,
                                           uint32_t hidden,
                                           uint32_t batch,
                                           void* stream,
                                           std::string& err);

}  // namespace kernels

}  // namespace extensa::models::qwen4_moe

// Wave 2 Blackwell prefill accelerator entrypoints (implemented in src/ops/gemm.cu & src/ops/gemv_dense_nvfp4.cu).
namespace extensa::ops {

// Toggle for Wave 2 Blackwell sm_120a optimized prefill MoE (1-term mxf4nvf4 exact tile table +
// ldmatrix + L2 Evict::first + redux.sync.max.abs.f32 + opaque register pin) & dense QMMA.SF GEMM
// (EXTENSA_PREFILL_MOE_OPT=1 default on sm_120a, 0 on older GPUs).
bool prefill_moe_opt_enabled();

inline uint64_t nvfp4_opt_act_scratch_bytes(uint32_t n_rows, uint32_t cols) {
    const uint64_t c_b = (static_cast<uint64_t>(n_rows) * (cols >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(n_rows) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t r_b = (static_cast<uint64_t>(n_rows) * sizeof(float) + 255ull) & ~255ull;
    return c_b + s_b + r_b;
}

inline uint64_t nvfp4_opt_inter_scratch_bytes(uint32_t max_pairs,
                                              uint32_t inter_size,
                                              uint32_t max_tiles = 2048u) {
    const uint64_t c_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
    const uint64_t b_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 6) * sizeof(float) + 255ull) & ~255ull;
    const uint64_t t_b = (static_cast<uint64_t>(max_tiles) * 16ull + 256ull + 255ull) & ~255ull;
    return c_b + s_b + b_b + t_b;
}

// Compute-bound 1-term Blackwell sm_120a mxf4nvf4 grouped MoE prefill kernel:
// Exact GPU tile table (0 empty CTAs, handles ALL cnt >= 1 uniformly with 0 F16 fallback),
// ldmatrix.x4/x2, L2 Evict::first weights, redux.sync.max.abs.f32 quantization, opaque() pin,
// and coalesced float2 relaxed atomicAdd epilogue. fixed_acc_dev has the nvfp4_experts_batch_grouped contract.
bool nvfp4_experts_batch_grouped_opt(const uint8_t* const* unique_slots_dev,
                                     const uint32_t* unique_off_dev,
                                     const uint32_t* unique_cnt_dev,
                                     uint32_t num_unique,
                                     const uint32_t* pair_tok_dev,
                                     const float* pair_w_dev,
                                     const float* x_dev,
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
                                     float gate_softcap,
                                     float up_softcap,
                                     uint8_t* x_opt_scratch_dev,
                                     bool x_opt_ready,
                                     uint8_t* inter_opt_scratch_dev,
                                     uint32_t wave_total_pairs,
                                     float* fixed_acc_dev = nullptr);

// Full-rate QMMA.SF (2.0x FP8-TC) dense prefill GEMM (M >= 64, long-K, zero-softmax, fused outer-vec scales):
// Y[batch, rows] = alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_row_scales[rows] * x_tok_scales[batch].
bool gemm_fp8_qmma_sf_dense(const uint8_t* w_fp8_dev,
                            const float* w_row_scales_dev,
                            const uint8_t* x_fp8_dev,
                            const float* x_tok_scales_dev,
                            void* y_dev,
                            bool out_bf16,
                            uint32_t batch,
                            uint32_t rows,
                            uint32_t cols,
                            float alpha,
                            void* stream,
                            std::string& err);

// Compute-bound Blackwell sm_120a mxf4nvf4 dense NVFP4 prefill GEMM (M >= 64, K % 128 == 0, N % 64 == 0).
bool gemm_nvfp4_prefill_tc(const Nvfp4Matrix& w,
                           const float* x_f32_dev,
                           float* y_f32_dev,
                           uint32_t batch,
                           uint8_t* x_fp4_scratch_dev,
                           void* stream,
                           std::string& err);

}  // namespace extensa::ops
