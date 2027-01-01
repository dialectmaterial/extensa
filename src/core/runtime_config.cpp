#include "extensa/core/runtime_config.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <thread>

namespace extensa {
namespace env {

namespace {

std::string to_lower_trimmed(std::string_view raw) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    return out;
}

}  // namespace

const char* get_nonempty_env(const char* name) {
    if (name == nullptr || name[0] == '\0') return nullptr;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return nullptr;
    return v;
}

std::optional<bool> parse_bool_value(std::string_view raw) {
    const std::string s = to_lower_trimmed(raw);
    if (s.empty()) return std::nullopt;
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    const auto iv = parse_i64_value(s);
    if (iv.has_value()) return (*iv != 0);
    return std::nullopt;
}

std::optional<int64_t> parse_i64_value(std::string_view raw) {
    const std::string s = to_lower_trimmed(raw);
    if (s.empty()) return std::nullopt;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return std::nullopt;
    return static_cast<int64_t>(v);
}

std::optional<uint64_t> parse_u64_value(std::string_view raw) {
    const std::string s = to_lower_trimmed(raw);
    if (s.empty() || s[0] == '-') return std::nullopt;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return std::nullopt;
    return static_cast<uint64_t>(v);
}

std::optional<float> parse_f32_value(std::string_view raw) {
    const std::string s = to_lower_trimmed(raw);
    if (s.empty()) return std::nullopt;
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return std::nullopt;
    return v;
}

bool parse_env_bool(const char* name, bool default_val) {
    const char* raw = get_nonempty_env(name);
    if (raw == nullptr) return default_val;
    const auto parsed = parse_bool_value(raw);
    return parsed.value_or(default_val);
}

std::optional<bool> parse_env_opt_bool(const char* name) {
    const char* raw = get_nonempty_env(name);
    if (raw == nullptr) return std::nullopt;
    return parse_bool_value(raw);
}

int64_t parse_env_i64(const char* name, int64_t default_val, int64_t min_val, int64_t max_val, bool clamp) {
    const char* raw = get_nonempty_env(name);
    if (raw == nullptr) return default_val;
    const auto parsed = parse_i64_value(raw);
    if (!parsed.has_value()) return default_val;
    if (*parsed < min_val || *parsed > max_val) {
        return clamp ? std::clamp(*parsed, min_val, max_val) : default_val;
    }
    return *parsed;
}

uint64_t parse_env_u64(const char* name, uint64_t default_val, uint64_t min_val, uint64_t max_val, bool clamp) {
    const char* raw = get_nonempty_env(name);
    if (raw == nullptr) return default_val;
    const auto parsed = parse_u64_value(raw);
    if (!parsed.has_value()) return default_val;
    if (*parsed < min_val || *parsed > max_val) {
        return clamp ? std::clamp(*parsed, min_val, max_val) : default_val;
    }
    return *parsed;
}

float parse_env_f32(const char* name, float default_val, float min_val, float max_val, bool clamp) {
    const char* raw = get_nonempty_env(name);
    if (raw == nullptr) return default_val;
    const auto parsed = parse_f32_value(raw);
    if (!parsed.has_value()) return default_val;
    if (*parsed < min_val || *parsed > max_val) {
        return clamp ? std::clamp(*parsed, min_val, max_val) : default_val;
    }
    return *parsed;
}

std::string parse_env_string(const char* name, const char* default_val) {
    const char* raw = get_nonempty_env(name);
    if (raw == nullptr) return default_val ? std::string(default_val) : std::string();
    return std::string(raw);
}

uint32_t read_pcore_spin_us_env() {
    return static_cast<uint32_t>(parse_env_i64("EXTENSA_PCORE_SPIN_US", 35, 0, 500, /*clamp=*/true));
}

uint32_t read_iouring_timeout_ms_env(uint32_t default_ms) {
    return static_cast<uint32_t>(
        parse_env_u64("EXTENSA_IOURING_TIMEOUT_MS", default_ms, 0ull, 600000ull, /*clamp=*/true));
}

uint32_t read_iouring_workers_env(uint32_t default_workers) {
    const char* raw = get_nonempty_env("EXTENSA_IOURING_WORKERS");
    if (raw == nullptr) return default_workers;
    const auto parsed = parse_i64_value(raw);
    if (!parsed.has_value() || *parsed < 1) return default_workers;
    return static_cast<uint32_t>(std::clamp<int64_t>(*parsed, 1, 32));
}

PinnedArenaEnvConfig read_pinned_arena_env(uint64_t default_headroom_bytes,
                                           uint64_t default_slab_bytes,
                                           uint64_t default_max_pin_bytes) {
    PinnedArenaEnvConfig out{};
    out.headroom_bytes = default_headroom_bytes;
    out.slab_bytes = default_slab_bytes;
    out.max_pin_bytes = default_max_pin_bytes;
    out.disable_thp_pin = parse_env_bool("EXTENSA_DISABLE_THP_PIN", false);

    if (default_max_pin_bytes == UINT64_MAX) {
        if (const char* raw = get_nonempty_env("EXTENSA_PIN_HEADROOM_MIB")) {
            const auto v = parse_i64_value(raw);
            if (v.has_value() && *v >= 256 && *v <= 16384) {
                out.headroom_bytes = static_cast<uint64_t>(*v) << 20;
            }
        }
        if (const char* raw = get_nonempty_env("EXTENSA_PIN_SLAB_MIB")) {
            const auto v = parse_i64_value(raw);
            if (v.has_value() && *v >= 2 && *v <= 4096) {
                out.slab_bytes = static_cast<uint64_t>(*v) << 20;
            }
        }
        if (const char* raw = get_nonempty_env("EXTENSA_PIN_MAX_MIB")) {
            const auto v = parse_i64_value(raw);
            if (v.has_value() && *v >= 0) {
                const uint64_t cap = static_cast<uint64_t>(*v) << 20;
                out.max_pin_bytes = std::min(out.max_pin_bytes, cap);
            }
        }
    }
    return out;
}

}  // namespace env

RuntimeConfig RuntimeConfig::from_env() {
    RuntimeConfig cfg{};

    // Core / CUDA / Memory
    cfg.cuda_sync_timeout_ms = env::parse_env_u64(
        "EXTENSA_CUDA_SYNC_TIMEOUT_MS", 120000ull, 0ull, std::numeric_limits<uint64_t>::max(), /*clamp=*/false);
    cfg.pdl_enabled = env::parse_env_bool("EXTENSA_PDL", true);
    cfg.cpu_thp_enabled = env::parse_env_bool("EXTENSA_CPU_THP", true);
    cfg.pcie_sysfs_probe = env::parse_env_bool("EXTENSA_PCIE_SYSFS", true);
    {
        const auto pin = env::read_pinned_arena_env(cfg.pin_headroom_bytes, cfg.pin_slab_bytes, cfg.pin_max_bytes);
        cfg.pin_headroom_bytes = pin.headroom_bytes;
        cfg.pin_slab_bytes = pin.slab_bytes;
        cfg.pin_max_bytes = pin.max_pin_bytes;
        cfg.disable_thp_pin = pin.disable_thp_pin;
    }

    // I/O
    cfg.iouring_timeout_ms = env::read_iouring_timeout_ms_env(10000u);
    cfg.iouring_workers = env::read_iouring_workers_env(0u);
    if (const char* raw = env::get_nonempty_env("EXTENSA_PLE_CACHE_MB")) {
        const auto v = env::parse_u64_value(raw);
        if (v.has_value() && *v >= 1ull) {
            cfg.ple_cache_mb_override = static_cast<uint32_t>(std::min<uint64_t>(*v, 256ull));
            cfg.ple_cache_mb_explicit = true;
        }
    }
    cfg.kv_spill_dir = env::parse_env_string("EXTENSA_KV_SPILL_DIR");

    // Engine / KV / Prefill / Decode
    if (const char* raw = env::get_nonempty_env("EXTENSA_VRAM_KV_PAGES")) {
        const auto v = env::parse_i64_value(raw);
        if (v.has_value() && *v >= 0 && *v <= std::numeric_limits<int32_t>::max()) {
            cfg.vram_kv_pages_override = static_cast<int32_t>(*v);
        }
    }
    cfg.kv_nvme_spill = env::parse_env_bool("EXTENSA_KV_NVME_SPILL", true);
    if (const char* raw = env::get_nonempty_env("EXTENSA_KV_HOST_CAP_PAGES")) {
        const auto v = env::parse_i64_value(raw);
        if (v.has_value() && *v >= 0 && *v <= std::numeric_limits<int32_t>::max()) {
            cfg.kv_host_cap_pages = static_cast<uint32_t>(*v);
        }
    }
    if (const char* raw = env::get_nonempty_env("EXTENSA_MAX_VRAM_SLOTS")) {
        const auto v = env::parse_i64_value(raw);
        if (v.has_value() && *v >= 0 && *v <= std::numeric_limits<int32_t>::max()) {
            cfg.max_vram_slots_override = static_cast<int32_t>(*v);
        }
    }
    {
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        if (const char* raw = env::get_nonempty_env("EXTENSA_CPU_THREADS")) {
            const auto v = env::parse_i64_value(raw);
            if (v.has_value() && *v >= 1) {
                cfg.cpu_threads = static_cast<uint32_t>(std::clamp<int64_t>(*v, 1, static_cast<int64_t>(hw)));
            }
        }
    }
    cfg.pcore_spin_us = env::read_pcore_spin_us_env();
    {
        const int64_t mb = env::parse_env_i64("EXTENSA_MAX_PREFILL_BATCH", 16384, 256, 16384, /*clamp=*/false);
        if (mb >= 256) {
            cfg.max_prefill_batch = static_cast<uint32_t>(std::min<int64_t>(mb, 16384));
        }
    }
    if (const char* raw = env::get_nonempty_env("EXTENSA_PREFILL_CPU_SHARE")) {
        const auto v = env::parse_f32_value(raw);
        if (v.has_value()) {
            cfg.prefill_cpu_share = std::clamp(*v, 0.0f, 1.0f);
        }
    }
    if (const auto dp = env::parse_env_opt_bool("EXTENSA_DETERMINISTIC_PREFILL"); dp.has_value()) {
        cfg.deterministic_prefill = *dp;
        cfg.deterministic_prefill_explicit = true;
    }
    cfg.dense_bf16 = env::parse_env_bool("EXTENSA_DENSE_BF16", false);
    cfg.prefix_logit_cache = env::parse_env_bool("EXTENSA_PREFIX_LOGIT_CACHE", true);
    cfg.multimodal_cache = env::parse_env_bool("EXTENSA_MULTIMODAL_CACHE", true);
    if (const auto dg = env::parse_env_opt_bool("EXTENSA_DECODE_GRAPH"); dg.has_value()) {
        cfg.decode_graph_mode = *dg ? 1 : 0;
    }
    cfg.sleep_retain_ram = env::parse_env_bool("EXTENSA_SLEEP_RETAIN_RAM", true);
    cfg.load_profile = env::parse_env_bool("EXTENSA_LOAD_PROFILE", false);

    // Speculation / DFlash2
    if (const char* raw = env::get_nonempty_env("EXTENSA_DRAFT_VOCAB")) {
        const auto v = env::parse_i64_value(raw);
        if (v.has_value() && *v >= 0 && *v <= 248320) {
            cfg.draft_vocab_override = static_cast<int32_t>(*v);
            cfg.draft_vocab_explicit = true;
        }
    }

    // Experimental iGPU
    cfg.igpu_enabled = env::parse_env_bool("EXTENSA_IGPU", false);
    cfg.igpu_min_u = static_cast<uint32_t>(env::parse_env_i64("EXTENSA_IGPU_MIN_U", 8, 2, 64, /*clamp=*/false));
    {
        const float f = env::parse_env_f32("EXTENSA_IGPU_FRAC", 0.45f, 0.050001f, 1.0f, /*clamp=*/false);
        if (f > 0.05f && f <= 1.0f) cfg.igpu_frac = f;
    }

    // Server & Diagnostics
    cfg.idle_think_compact = env::parse_env_bool("EXTENSA_IDLE_THINK_COMPACT", true);
    cfg.moe_subprofile = env::parse_env_bool("EXTENSA_MOE_SUBPROFILE", false);
    cfg.qsa_subprofile = env::parse_env_bool("EXTENSA_QSA_SUBPROFILE", false);

    // Continuous Batching & Rollout Engine (Experimental)
    if (const char* raw = env::get_nonempty_env("EXTENSA_MAX_CONCURRENCY")) {
        const auto v = env::parse_i64_value(raw);
        if (v.has_value() && *v >= 0 && *v <= 32) {
            cfg.max_concurrency_override = static_cast<int32_t>(*v);
        }
    }
    cfg.prefill_chunk_tokens = static_cast<uint32_t>(
        env::parse_env_i64("EXTENSA_PREFILL_CHUNK_TOKENS", 512, 128, 8192, /*clamp=*/true));
    if (const char* raw = env::get_nonempty_env("EXTENSA_GDN_FP8_BATCH")) {
        std::string s(raw);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "auto") {
            cfg.gdn_fp8_batch_mode = -1;
        } else if (const auto b = env::parse_bool_value(s); b.has_value()) {
            cfg.gdn_fp8_batch_mode = *b ? 1 : 0;
        }
    }
    cfg.w4a4_batch_min_m = static_cast<uint32_t>(
        env::parse_env_i64("EXTENSA_W4A4_BATCH_MIN_M", 16, 2, 64, /*clamp=*/true));
    cfg.lora_hotswap = env::parse_env_bool("EXTENSA_LORA_HOTSWAP", false);
    cfg.xgrammar_async = env::parse_env_bool("EXTENSA_XGRAMMAR_ASYNC", true);

    // Compact CUDA ops flags
    cfg.ops.pdl = cfg.pdl_enabled;
    cfg.ops.moe_stream8 = env::parse_env_bool("EXTENSA_MOE_STREAM8", true);
    cfg.ops.qsa_qmma_sf = env::parse_env_bool("EXTENSA_QSA_QMMA_SF", true);
    cfg.ops.gdn_wy_v4 = env::parse_env_bool("EXTENSA_GDN_WY_V4", true);
    cfg.ops.prefill_fp4_tc = env::parse_env_bool("EXTENSA_PREFILL_FP4_TC", true);
    cfg.ops.prefill_fp8_tc = env::parse_env_bool("EXTENSA_PREFILL_FP8_TC", true);
    cfg.ops.prefill_fp8_fast_accum = env::parse_env_bool("EXTENSA_PREFILL_FP8_FAST_ACCUM", true);
    cfg.ops.q6_dp4a = env::parse_env_bool("EXTENSA_Q6_DP4A", false);
    cfg.ops.w4a4_batch_min_m = cfg.w4a4_batch_min_m;
    cfg.ops.gdn_fp8_batch_mode = cfg.gdn_fp8_batch_mode;

    return cfg;
}

}  // namespace extensa
