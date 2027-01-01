#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace extensa {

namespace env {

// Returns nullptr if the environment variable is unset or empty ("").
// Enforces the docs/ENV.md contract: "Unset or empty keeps the default."
const char* get_nonempty_env(const char* name);

// Pure value parsers (used by the env wrappers below and unit tests).
// Booleans accept case-insensitive 0/false/off/no -> false, 1/true/on/yes -> true,
// or strict base-10 integer (nonzero -> true). Unset/empty/invalid -> nullopt.
std::optional<bool> parse_bool_value(std::string_view raw);
std::optional<int64_t> parse_i64_value(std::string_view raw);
std::optional<uint64_t> parse_u64_value(std::string_view raw);
std::optional<float> parse_f32_value(std::string_view raw);

// Uniform environment variable parsers (name contains "_env" for check_env_docs.py).
bool parse_env_bool(const char* name, bool default_val);
std::optional<bool> parse_env_opt_bool(const char* name);
int64_t parse_env_i64(const char* name, int64_t default_val, int64_t min_val, int64_t max_val, bool clamp = true);
uint64_t parse_env_u64(const char* name, uint64_t default_val, uint64_t min_val, uint64_t max_val, bool clamp = true);
float parse_env_f32(const char* name, float default_val, float min_val, float max_val, bool clamp = true);
std::string parse_env_string(const char* name, const char* default_val = "");

// Unified multi-site parsers (single source of truth across core/ops/models).
uint32_t read_pcore_spin_us_env();
uint32_t read_iouring_timeout_ms_env(uint32_t default_ms = 10000u);
uint32_t read_iouring_workers_env(uint32_t default_workers);

struct PinnedArenaEnvConfig {
    uint64_t headroom_bytes{0};
    uint64_t slab_bytes{0};
    uint64_t max_pin_bytes{UINT64_MAX};
    bool disable_thp_pin{false};
};

PinnedArenaEnvConfig read_pinned_arena_env(uint64_t default_headroom_bytes,
                                           uint64_t default_slab_bytes,
                                           uint64_t default_max_pin_bytes);

}  // namespace env

// Compact POD flags threaded into CUDA ops/kernel paths without per-call getenv overhead.
struct OpsFlags {
    bool pdl{true};
    bool moe_stream8{true};
    bool qsa_qmma_sf{true};
    bool gdn_wy_v4{true};
    bool prefill_fp4_tc{true};
    bool prefill_fp8_tc{true};
    bool prefill_fp8_fast_accum{true};
    bool q6_dp4a{false};
    uint32_t w4a4_batch_min_m{64u};
    int gdn_fp8_batch_mode{-1};  // -1 = auto (C >= 16), 0 = off (FP16), 1 = on (FP8)
};

// Startup-parsed immutable runtime configuration.
// Populated once via RuntimeConfig::from_env() at engine/server initialization so hot paths
// (prefill, decode, per-request handlers) never call std::getenv().
struct RuntimeConfig {
    // --- Core / CUDA / Memory ---
    uint64_t cuda_sync_timeout_ms{120000ull};
    bool pdl_enabled{true};
    bool cpu_thp_enabled{true};
    bool pcie_sysfs_probe{true};
    uint64_t pin_headroom_bytes{2560ull << 20};
    uint64_t pin_slab_bytes{512ull << 20};
    uint64_t pin_max_bytes{UINT64_MAX};
    bool disable_thp_pin{false};

    // --- I/O (PLE & NVMe KV Spill) ---
    uint32_t iouring_timeout_ms{10000u};
    uint32_t iouring_workers{0u};  // 0 = auto
    uint32_t ple_cache_mb_override{0u};  // 0 = unset/auto
    bool ple_cache_mb_explicit{false};
    std::string kv_spill_dir;

    // --- Engine / KV / Prefill / Decode ---
    int32_t vram_kv_pages_override{-1};  // <0 = auto
    bool kv_nvme_spill{true};
    uint32_t kv_host_cap_pages{UINT32_MAX};  // UINT32_MAX = auto
    int32_t max_vram_slots_override{-1};  // <0 = auto
    uint32_t cpu_threads{0u};  // 0 = auto physical cores
    uint32_t pcore_spin_us{35u};
    uint32_t max_prefill_batch{16384u};
    float prefill_cpu_share{-1.0f};  // <0 = auto
    bool deterministic_prefill{false};
    bool deterministic_prefill_explicit{false};
    bool dense_bf16{false};
    bool prefix_logit_cache{true};
    bool multimodal_cache{true};
    int decode_graph_mode{-1};  // -1 = auto, 0 = off, 1 = on
    bool sleep_retain_ram{true};
    bool load_profile{false};

    // --- Speculation / DFlash2 ---
    int32_t draft_vocab_override{-1};  // <0 = auto, 0 = full 248K, >0 = explicit cap
    bool draft_vocab_explicit{false};

    // --- Experimental iGPU ---
    bool igpu_enabled{false};
    uint32_t igpu_min_u{8u};
    float igpu_frac{0.45f};

    // --- Server ---
    bool idle_think_compact{true};

    // --- Continuous Batching & Rollout Engine (Experimental) ---
    int32_t max_concurrency_override{-1};  // -1 = auto, 0 = auto, 1..32 explicit cap
    uint32_t prefill_chunk_tokens{512u};   // 128..8192, default 512
    int gdn_fp8_batch_mode{-1};            // -1 = auto (C >= 16), 0 = off (FP16), 1 = on
    uint32_t w4a4_batch_min_m{64u};        // 2..64, default 64 (C<=32 uses faster persistent FP16-TC MoE)
    bool lora_hotswap{false};              // opt-in pinned host base shadow
    bool xgrammar_async{true};             // 1-step-ahead background bitmask prep

    // --- Diagnostics ---
    bool moe_subprofile{false};
    bool qsa_subprofile{false};

    // --- Compact CUDA ops flags ---
    OpsFlags ops{};

    static RuntimeConfig from_env();
};

}  // namespace extensa
