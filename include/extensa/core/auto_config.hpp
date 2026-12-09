#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace extensa {

// Hardware-aware zero-flag startup defaults (Phase 11).
// Never overrides explicit user CLI flags or environment variables.
struct AutoConfigPolicy {
    static constexpr uint64_t kLowVramThresholdBytes = 10ull << 30;       // <= 10 GiB VRAM
    static constexpr uint32_t kInt4AutoCtxThreshold = 32768u;             // >= 32K ctx
    static constexpr uint64_t kDiskPrefixMinFreeBytes = 16ull << 30;      // >= 16 GiB free disk
    static constexpr uint64_t kDiskPrefixAutoBudgetMib = 2048ull;         // 2 GiB disk budget
};

struct KvModeSelection {
    bool q4_kv{false};
    bool auto_selected{false};
};

struct DiskPrefixAutoSelection {
    uint64_t disk_budget_mib{0};
    bool auto_selected{false};
};

// Choose QSA KV quantization mode (`int8` vs `int4`) for qwen4_moe `serve`/`generate`.
// - Explicit `--kv-mode int8|int4` always wins.
// - Otherwise, on <= 10 GiB VRAM GPUs with ctx >= 32,768, auto-selects `int4`
//   (4 expert slots/1K page vs 7 for int8) while keeping default 16K runs on `int8`.
inline KvModeSelection auto_select_kv_mode(bool kv_mode_explicit,
                                           bool explicit_q4_kv,
                                           uint64_t vram_total_bytes,
                                           uint32_t ctx_tokens) {
    if (kv_mode_explicit) {
        return {explicit_q4_kv, false};
    }
    if (vram_total_bytes > 0 &&
        vram_total_bytes <= AutoConfigPolicy::kLowVramThresholdBytes &&
        ctx_tokens >= AutoConfigPolicy::kInt4AutoCtxThreshold) {
        return {true, true};
    }
    return {false, false};
}

// Choose persistent NVMe Radix Prefix Cache budget (MiB) for qwen4_moe.
// - Explicit `--prefix-cache-disk-mib` or `EXTENSA_PREFIX_CACHE_DISK_MIB` (including 0) always wins.
// - Otherwise, in `serve` mode when the target filesystem has >= 16 GiB free, auto-enables 2048 MiB.
// - One-shot subcommands (`generate`, `dump-logits`, etc.) remain 0 unless explicitly enabled.
inline DiskPrefixAutoSelection auto_select_prefix_cache_disk_mib(bool disk_mib_explicit,
                                                                 uint64_t explicit_disk_mib,
                                                                 bool is_serve_cmd,
                                                                 uint64_t free_disk_bytes) {
    if (disk_mib_explicit) {
        return {explicit_disk_mib, false};
    }
    if (is_serve_cmd && free_disk_bytes >= AutoConfigPolicy::kDiskPrefixMinFreeBytes) {
        return {AutoConfigPolicy::kDiskPrefixAutoBudgetMib, true};
    }
    return {0ull, false};
}

// Cross-platform free-space query for `path` (walks up to the nearest existing parent directory
// so a not-yet-created cache directory like `$XDG_CACHE_HOME/extensa/prefix-cache` succeeds).
inline bool query_free_disk_bytes_for_path(const std::string& path, uint64_t& out_avail_bytes) {
    out_avail_bytes = 0;
    if (path.empty()) return false;
    std::error_code ec;
    std::filesystem::path probe(path);
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        const std::filesystem::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
        ec.clear();
    }
    if (probe.empty() || !std::filesystem::exists(probe, ec)) {
        return false;
    }
    const auto sp = std::filesystem::space(probe, ec);
    if (ec || sp.available == static_cast<uintmax_t>(-1)) {
        return false;
    }
    out_avail_bytes = static_cast<uint64_t>(sp.available);
    return true;
}

}  // namespace extensa
