#pragma once

#include "extensa/core/disk_prefix_format.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <deque>
#include <vector>

namespace extensa {

class RadixPrefixCache;
struct PrefixCheckpoint;
struct RadixCacheStats;

// Disk write-back policy for NVMe Prefix Cache (EXTENSA_PREFIX_CACHE_WRITE_MODE=lazy|eager).
enum class DiskPrefixCacheWriteMode : uint8_t {
    Lazy = 0,   // Default: RAM-only during active turns; flush leaves on idle-sleep/shutdown/RAM-evict; throttled streaming
    Eager = 1,  // Legacy immediate per-turn persistence (for testing/rollback)
};

// Configuration for optional NVMe-backed persistent disk Radix Prefix Cache.
struct DiskPrefixCacheOptions {
    static constexpr uint32_t kDefaultMinPersistTokens = 2048u;
    static constexpr uint64_t kDefaultMinFreeDiskBytes = 4ull << 30;  // always leave >= 4 GiB free

    std::string dir;
    uint64_t disk_budget_bytes{0};  // 0 = disabled
    uint64_t min_free_disk_bytes{kDefaultMinFreeDiskBytes};
    uint32_t min_persist_tokens{kDefaultMinPersistTokens};
    DiskPrefixCacheWriteMode write_mode{DiskPrefixCacheWriteMode::Lazy};

    bool enabled() const { return disk_budget_bytes > 0 && !dir.empty(); }
};

// Runtime model/KV context used to validate disk checkpoints before restore.
struct DiskPrefixCacheContext {
    uint64_t model_fingerprint{0};
    uint32_t kv_mode{0};            // 0 = int8, 1 = int4
    uint64_t state_bytes{0};        // 0 = accept any (unit tests); non-zero = exact match required
    uint64_t kv_page_bytes{0};      // 0 = accept any (unit tests); non-zero = exact match required
    uint64_t dflash_ring_bytes{0};  // exact expected dflash ring byte size when check_dflash_bytes is true
    bool check_dflash_bytes{true};
};

// Default persistent prefix cache directory ($XDG_CACHE_HOME/extensa/prefix-cache or ~/.cache/extensa/prefix-cache).
std::string default_prefix_cache_dir();

// Resolves EXTENSA_PREFIX_CACHE_DIR / EXTENSA_PREFIX_CACHE_DISK_MIB with CLI overrides (non-empty CLI wins).
// When resolved budget > 0 and dir is empty, populates `out.dir` with default_prefix_cache_dir().
bool resolve_prefix_cache_options(const std::string& cli_dir,
                                  const std::string& cli_disk_mib,
                                  DiskPrefixCacheOptions& out,
                                  std::string& err);

// Lightweight metadata view for direct-to-disk streaming checkpoint saves (> 1.5 GiB without doubling RAM).
struct DiskCheckpointMeta {
    const std::vector<int32_t>* tokens{nullptr};
    int32_t pos{0};
    int32_t prev_tok1{-1};
    int32_t prev_tok2{-1};
    const std::vector<uint8_t>* state_bytes{nullptr};
    const std::vector<uint8_t>* dflash_ring_bytes{nullptr};
    uint32_t kv_pages{0};
    uint64_t kv_page_bytes{0};
};

// Header + recurrent state loaded during streaming restore (KV pages streamed one-by-one via callback).
struct DiskCheckpointHeaderInfo {
    std::vector<int32_t> tokens;
    int32_t pos{0};
    int32_t prev_tok1{-1};
    int32_t prev_tok2{-1};
    std::vector<uint8_t> state_bytes;
    std::vector<uint8_t> dflash_ring_bytes;
    uint32_t kv_pages{0};
    uint64_t kv_page_bytes{0};
};

// NVMe-backed atomic disk persistence layer for Radix Prefix Cache checkpoints (v3 content-addressed KV pages).
// - Stores completed 1,024-token KV pages ONCE under <dir>/pages/<hash16>-<bytes>.kvpg (skipping writes if present).
// - Manifest .ecpk (v3) stores header + tokens + GDN/small state + DFlash2 ring + page hashes + trailing partial page.
// - Persists atomically via .tmp.<pid>.<seq> + fdatasync + rename; validates header, payload, and per-page hashes.
// - Auto-purges stale v1/v2 manifests, orphan .tmp/.kvpg files on open(), and GCs unreferenced .kvpg files on eviction.
// - Enforces total disk budget across manifests + pages via LRU eviction and always leaves >= 4 GiB free.
class DiskPrefixCache {
public:
    static constexpr uint32_t kKvPageTokens = 1024u;

    using FreeSpaceFn = std::function<bool(const std::string& dir, uint64_t& out_avail_bytes)>;
    using PageProducerFn = std::function<bool(uint32_t page_idx, uint8_t* dst, uint64_t page_bytes, std::string& err)>;
    using PreparePagesFn = std::function<bool(const DiskCheckpointHeaderInfo& info, std::string& err)>;
    using PageConsumerFn = std::function<bool(uint32_t page_idx, const uint8_t* src, uint64_t page_bytes, std::string& err)>;

    DiskPrefixCache() = default;
    ~DiskPrefixCache() { close(); }
    DiskPrefixCache(const DiskPrefixCache&) = delete;
    DiskPrefixCache& operator=(const DiskPrefixCache&) = delete;

    bool open(const DiskPrefixCacheOptions& opts,
              const DiskPrefixCacheContext& ctx,
              std::string& err,
              FreeSpaceFn free_space_fn = {});

    void close();

    // Remove all cached manifests, logit sidecars, and .kvpg page files while keeping the cache directory
    // open and usable. Unrelated files are preserved; symlinked cache or pages directories are rejected.
    bool clear(std::string* err = nullptr);

    // Remove recognized Extensa disk prefix-cache files under `dir` (.ecpk, .exlg) and `dir/pages` (.kvpg),
    // preserving unrelated files, refusing symlinked cache or pages directories, and verifying no recognized
    // cache files remain. Returns false with `err` on inspection, symlink, deletion, or residual failure.
    static bool clear_directory_recognized_files(const std::string& dir,
                                                 std::string& err,
                                                 uint64_t* out_pages_removed = nullptr);

    bool enabled() const { return enabled_; }
    uint32_t min_persist_tokens() const { return opts_.min_persist_tokens; }
    uint64_t disk_budget_bytes() const { return opts_.disk_budget_bytes; }
    uint64_t total_disk_bytes() const { return total_disk_bytes_; }
    uint64_t manifest_disk_bytes() const { return manifest_disk_bytes_; }
    uint64_t page_disk_bytes() const { return page_disk_bytes_; }
    uint64_t min_free_disk_bytes() const { return opts_.min_free_disk_bytes; }
    DiskPrefixCacheWriteMode write_mode() const { return opts_.write_mode; }
    bool is_lazy_write_mode() const { return opts_.write_mode == DiskPrefixCacheWriteMode::Lazy; }
    const std::string& cache_dir() const { return opts_.dir; }

    // Atomically persist `cp` if enabled and tokens.size() >= min_persist_tokens.
    // Completed 1,024-token KV pages are content-addressed in pages/*.kvpg and never rewritten if already present.
    // Clean skips (too short, exceeds total budget, already present, or < min_free_disk_bytes) return true
    // with `*out_saved = false`. Unexpected filesystem/I/O errors return false with `err`.
    bool save(const PrefixCheckpoint& cp, std::string& err, bool* out_saved = nullptr);

    // Stream a v3 checkpoint directly from live engine KV pages to NVMe using 1 reusable page buffer,
    // deduplicating completed 1,024-token pages in pages/*.kvpg with zero RAM doubling.
    bool save_streaming(const DiskCheckpointMeta& meta,
                        const PageProducerFn& producer,
                        std::string& err,
                        bool* out_saved = nullptr);

    // If an exact checkpoint for `tokens` is indexed on disk, refresh its LRU / mtime and return true.
    bool touch_if_present(const std::vector<int32_t>& tokens);

    // Returns true if an exact checkpoint or a longer descendant checkpoint matching `tokens` as a prefix
    // is already indexed on disk for the active context (touches LRU on exact match).
    bool has_exact_or_longer_descendant(const std::vector<int32_t>& tokens);

    // Prune matching-context ancestor .ecpk entries that are strict prefixes of `leaf_tokens` and are NOT
    // strict prefixes of any other indexed disk checkpoint (collapsing single-session lineage while keeping
    // shared multi-branch roots), and garbage-collect any newly unreferenced pages/*.kvpg.
    size_t prune_superseded_ancestors(const std::vector<int32_t>& leaf_tokens);

    // Return the token length of the longest matching on-disk checkpoint for `prompt`, or 0 if none.
    uint32_t find_longest_prefix_len(const std::vector<int32_t>& prompt, bool allow_exact = false) const;

    // Return the total logical checkpoint bytes (manifest + referenced external KV pages) of the longest
    // matching on-disk checkpoint for `prompt`, or 0 if none.
    uint64_t find_longest_prefix_file_bytes(const std::vector<int32_t>& prompt, bool allow_exact = false) const;

    // Find and load the longest valid matching on-disk checkpoint for `prompt`.
    // Corrupted manifest or missing/corrupt .kvpg files encountered are deleted automatically and skipped.
    bool load_longest_prefix(const std::vector<int32_t>& prompt,
                             bool allow_exact,
                             std::unique_ptr<PrefixCheckpoint>& out_cp,
                             std::string& err,
                             uint64_t* out_file_bytes = nullptr);

    // Stream the longest valid matching v3 checkpoint directly into live KV pages
    // using 1 reusable page buffer (0 RAM doubling). Verifies manifest + per-page hashes before returning true.
    bool load_longest_prefix_streaming(const std::vector<int32_t>& prompt,
                                       bool allow_exact,
                                       const PreparePagesFn& prepare_fn,
                                       const PageConsumerFn& consumer_fn,
                                       DiskCheckpointHeaderInfo& out_info,
                                       std::string& err,
                                       uint64_t* out_file_bytes = nullptr);

    // Directly load and validate a checkpoint file (and its referenced pages/*.kvpg) against the active context.
    // When `out_transient_error` is non-null, sets it to true iff failure was a transient I/O/system error
    // (the manifest, index entry, and page files remain intact and may succeed on retry).
    bool load_file(const std::string& path,
                   std::unique_ptr<PrefixCheckpoint>& out_cp,
                   std::string& err,
                   bool delete_if_corrupt = true,
                   bool* out_transient_error = nullptr);

    bool load_file_streaming(const std::string& path,
                             const PreparePagesFn& prepare_fn,
                             const PageConsumerFn& consumer_fn,
                             DiskCheckpointHeaderInfo& out_info,
                             std::string& err,
                             bool delete_if_corrupt = true,
                             bool* out_transient_error = nullptr);

    // The latest eligible completed text prompt stays reusable for a replay that
    // drops generated reasoning, so LRU eviction and ancestor pruning skip it. `track_prompt` protects a
    // prompt that is already reusable (in RAM or on disk). `track_pending_prompt` protects a prompt whose
    // admission is still undecided without releasing the committed one; it is committed by a successful
    // save/touch or by `commit_prompt`, and `drop_pending_prompt` keeps the prior prompt on failure.
    // Prompts shorter than min_persist_tokens() are ignored. close() clears both.
    void track_prompt(const std::vector<int32_t>& tokens);
    void track_pending_prompt(const std::vector<int32_t>& tokens);
    void commit_prompt(const std::vector<int32_t>& tokens);
    void drop_pending_prompt(const std::vector<int32_t>& tokens);
    bool is_protected_prompt(const std::vector<int32_t>& tokens) const;
    const std::vector<int32_t>& committed_prompt() const { return committed_prompt_; }
    const std::vector<int32_t>& pending_prompt() const { return pending_prompt_; }

    void fill_stats(RadixCacheStats& st) const;
    uint32_t matching_checkpoint_count() const;
    uint32_t total_file_count() const { return static_cast<uint32_t>(entries_.size()); }
    uint64_t unique_page_count() const { return static_cast<uint64_t>(page_refcounts_.size()); }
    uint64_t saves_count() const { return saves_; }
    uint64_t hits_count() const { return hits_; }
    uint64_t evictions_count() const { return evictions_; }
    uint64_t corrupt_deleted_count() const { return corrupt_deleted_; }
    uint64_t legacy_deleted_count() const { return legacy_deleted_; }
    uint64_t skipped_low_space_count() const { return skipped_low_space_; }
    uint64_t skipped_floor_blocked_count() const { return skipped_floor_blocked_; }
    uint64_t pages_written_count() const { return pages_written_; }
    uint64_t bytes_written_total() const { return bytes_written_; }
    uint64_t pages_gc_deleted_count() const { return pages_gc_deleted_; }

private:
    struct PageKey {
        uint64_t hash{0};
        uint64_t bytes{0};
        bool operator==(const PageKey& o) const { return hash == o.hash && bytes == o.bytes; }
    };
    struct PageKeyHash {
        size_t operator()(const PageKey& k) const {
            return static_cast<size_t>(k.hash ^ (k.bytes * 0x9E3779B97F4A7C15ull));
        }
    };

    struct DiskEntry {
        std::string path;
        uint64_t file_size{0};      // .ecpk manifest size on disk
        uint64_t logical_bytes{0};  // manifest size + external_kv_pages * kv_page_bytes
        uint64_t lru_seq{0};
        int64_t mtime_ns{0};
        uint64_t token_prefix_hash{0};
        uint32_t token_count{0};
        bool matches_ctx{false};
        std::vector<int32_t> tokens;
        std::vector<PageKey> page_keys;  // deduplicated unique external .kvpg keys referenced by this .ecpk
    };

    bool query_free_space(uint64_t& out_avail_bytes) const;
    bool evict_one_lru(const std::string& exclude_path);
    // Ring buffer of recently committed prompts. Protects the previous turns' prompt-length
    // checkpoints from LRU eviction so a client history-rewrite that diverges at an earlier LCP can
    // still restore the nearest checkpoint <= LCP instead of re-prefilling ~the whole context.
    void push_recent_prompt(const std::vector<int32_t>& tokens);
    // Trim the oldest ring members while the ring's persisted floor exceeds half the disk budget.
    // Called at prompt rotation and when a save is floor-blocked: lazy prompts persisted after the
    // last rotation can push the ring floor above the cap and starve new saves until the next rotation.
    void trim_ring_to_budget();
    // Bytes LRU eviction can never free: protected prompt manifests plus the unique pages they or
    // `pinned` reference. Eviction is pointless when this plus the incoming delta exceeds the budget.
    uint64_t retained_floor_bytes(const std::vector<PageKey>& pinned, const std::string& exclude_path) const;
    // Bytes the recent-prompt ring alone pins: manifests + unique pages of ring members that are
    // actually persisted. Used to bound the ring's floor so it cannot starve new saves under a tight budget.
    uint64_t ring_floor_bytes() const;
    void remove_entry_at(size_t idx, bool unlink_file);
    void add_page_ref(const PageKey& key);
    void release_page_ref(const PageKey& key);
    bool verify_entry_pages_present(const DiskEntry& e) const;
    bool write_page_file_atomic(const PageKey& key, const uint8_t* data, std::string& err);
    void sync_pages_dir() const;
    std::string pages_dir() const;
    std::string make_ckpt_path(uint32_t token_count, uint64_t token_hash) const;
    std::string make_page_path(const PageKey& key) const;

    DiskPrefixCacheOptions opts_{};
    DiskPrefixCacheContext ctx_{};
    FreeSpaceFn free_space_fn_{};
    bool enabled_{false};
    std::vector<DiskEntry> entries_;
    std::unordered_map<PageKey, uint32_t, PageKeyHash> page_refcounts_;
    uint64_t manifest_disk_bytes_{0};
    uint64_t page_disk_bytes_{0};
    uint64_t total_disk_bytes_{0};
    uint64_t lru_seq_{0};
    uint64_t tmp_seq_{0};
    uint64_t saves_{0};
    uint64_t hits_{0};
    uint64_t evictions_{0};
    uint64_t corrupt_deleted_{0};
    uint64_t legacy_deleted_{0};
    uint64_t skipped_low_space_{0};
    uint64_t skipped_floor_blocked_{0};
    uint64_t pages_written_{0};
    uint64_t bytes_written_{0};
    uint64_t pages_gc_deleted_{0};
    std::vector<int32_t> committed_prompt_;
    std::vector<int32_t> pending_prompt_;
    std::deque<std::vector<int32_t>> recent_prompts_;
#ifdef _WIN32
    void* lock_handle_{nullptr};
#else
    int lock_fd_{-1};
#endif
};

// Protect `tokens` as the reusable prompt (same as disk.track_prompt).
void track_disk_prompt(DiskPrefixCache& disk, const std::vector<int32_t>& tokens);

// Persist the pending and committed protected prompts from RAM if they are not on disk yet.
bool flush_disk_prompt(RadixPrefixCache& ram, DiskPrefixCache& disk, std::string& err, bool& saved);

// Flush all leaf (deepest, non-superseded) RAM checkpoints in `radix` meeting `disk.min_persist_tokens()`
// that are not already persisted or superseded by a longer descendant on disk.
bool flush_radix_leaves_to_disk(const RadixPrefixCache& radix,
                                DiskPrefixCache& disk,
                                std::string& err,
                                uint32_t* out_flushed = nullptr,
                                bool prune_superseded_ancestors = true);

// Persist an evicted RAM leaf checkpoint if it meets `disk.min_persist_tokens()` and is not superseded
// by `pending_tokens` (currently being inserted into RAM) or by an exact/longer checkpoint on disk.
bool persist_evicted_ram_leaf(const PrefixCheckpoint& evicted,
                              bool is_leaf,
                              const std::vector<int32_t>* pending_tokens,
                              DiskPrefixCache& disk,
                              std::string& err,
                              bool* out_saved = nullptr);

// Decide whether an oversized (!fits_ram) streaming disk save should be throttled in lazy mode.
// In lazy mode (when !force_flush), throttles after the first save unless BOTH
// `>= min_new_tokens` (16,384) AND `>= min_interval_sec` (60s) have elapsed.
bool should_throttle_streaming_disk_save(DiskPrefixCacheWriteMode mode,
                                         bool force_flush,
                                         bool has_prev_save,
                                         uint32_t cur_tokens,
                                         uint32_t prev_tokens,
                                         int64_t elapsed_sec,
                                         uint32_t min_new_tokens = 16384u,
                                         int64_t min_interval_sec = 60);

}  // namespace extensa
