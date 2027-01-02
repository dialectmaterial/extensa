#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace extensa {

// Deduplicated Multi-Branch Radix Prefix Cache (SGLang-style) for hybrid GDN + QSA engines.
// - Compresses shared token prefixes into a Radix Tree for O(prompt_len) longest-prefix lookup.
// - Deduplicates completed 1,024-token KV pages across sibling/child branches via shared_ptr
//   (10 branches sharing a 32K repo prompt store those 32 KV pages ONCE instead of 10x!).
// - Evicts stale LRU leaf checkpoints first so hot shared ancestor prompts stay resident.
// Content-addressed span describing a single expanded image inside a multimodal prompt.
struct ImageSpanKey {
    uint32_t start_pos{0};     // index of first image_token_id in expanded token sequence
    uint32_t token_count{0};   // number of image_token_id tokens for this image
    uint64_t hash_lo{0};       // 128-bit FastHash64 over (grid.t, grid.h, grid.w, preprocessed patches)
    uint64_t hash_hi{0};

    bool operator==(const ImageSpanKey& o) const {
        return start_pos == o.start_pos && token_count == o.token_count &&
               hash_lo == o.hash_lo && hash_hi == o.hash_hi;
    }
    bool operator!=(const ImageSpanKey& o) const { return !(*this == o); }
};

// Returns true iff `cached_spans` matches the exact prefix of `prompt_spans` lying strictly inside
// [0, prefix_len) and no image in `prompt_spans` straddles `prefix_len`.
inline bool image_spans_match_prefix(const std::vector<ImageSpanKey>& cached_spans,
                                     const std::vector<ImageSpanKey>& prompt_spans,
                                     size_t prefix_len) {
    size_t matched = 0u;
    for (const auto& sp : prompt_spans) {
        if (sp.start_pos >= prefix_len) break;
        if (static_cast<size_t>(sp.start_pos) + sp.token_count > prefix_len) return false;
        if (matched >= cached_spans.size() || cached_spans[matched] != sp) return false;
        ++matched;
    }
    return matched == cached_spans.size();
}

enum class CheckpointPinRole : uint8_t {
    Normal = 0,
    Root = 1,        // System + tools anchor (protected from eviction)
    TurnAnchor = 2,  // Recent pre-gen turn anchor (3 freshest protected; LIFO-safe)
    Fork = 3,        // Branch divergence point
};

struct PrefixCheckpoint {
    std::vector<int32_t> tokens;
    int32_t pos{0};
    int32_t rope_delta{0};
    int32_t prev_tok1{-1};
    int32_t prev_tok2{-1};
    std::vector<ImageSpanKey> image_spans;  // empty for pure-text checkpoints
    std::vector<uint8_t> state_bytes;
    std::vector<uint8_t> dflash_ring_bytes;
    uint32_t kv_pages{0};
    std::vector<std::shared_ptr<std::vector<uint8_t>>> kv_page_data;
    uint64_t last_used_seq{0};
    // True for lightweight recurrent-state-only turn anchors (e.g. 30.19 MiB FP32 GDP state,
    // 0 B duplicated KV) that remain valid only while live KV still matches `live_kv_epoch`.
    bool state_only_live_kv{false};
    uint64_t live_kv_epoch{0};
    CheckpointPinRole pin_role{CheckpointPinRole::Normal};

    uint64_t metadata_bytes() const {
        return state_bytes.size() + dflash_ring_bytes.size() + tokens.size() * sizeof(int32_t);
    }

    uint64_t logical_bytes() const {
        uint64_t b = state_bytes.size() + dflash_ring_bytes.size();
        for (const auto& p : kv_page_data) {
            if (p) b += p->size();
        }
        return b;
    }
};

struct RadixCacheStats {
    uint32_t checkpoints{0};
    uint32_t radix_nodes{0};
    uint32_t unique_kv_pages{0};
    uint32_t logical_kv_pages{0};
    uint64_t unique_ram_bytes{0};
    uint64_t logical_ram_bytes{0};
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t cached_tokens_total{0};
    uint64_t evictions{0};
    // Optional NVMe-backed disk persistence stats
    bool disk_enabled{false};
    uint32_t disk_checkpoints{0};
    uint64_t disk_bytes{0};
    uint64_t disk_budget_bytes{0};
    uint64_t disk_saves{0};
    uint64_t disk_hits{0};
    uint64_t disk_evictions{0};
    uint64_t disk_corrupt_deleted{0};
    uint64_t disk_skipped_low_space{0};
    uint64_t disk_skipped_floor_blocked{0};
};

class RadixPrefixCache {
public:
    struct Node {
        std::vector<int32_t> edge;
        std::shared_ptr<PrefixCheckpoint> ckpt;
        std::vector<std::unique_ptr<Node>> children;
    };

    // RAII rollback guard for transactional reserve(): restores still-resident prior pins_
    // automatically if D2H/NVMe checkpoint capture fails before commit().
    class ReserveGuard {
    public:
        ReserveGuard() = default;
        ReserveGuard(RadixPrefixCache* cache, std::array<std::weak_ptr<const PrefixCheckpoint>, 2> saved_pins) noexcept
            : cache_(cache), saved_pins_(std::move(saved_pins)), active_(cache != nullptr) {}
        ReserveGuard(const ReserveGuard&) = delete;
        ReserveGuard& operator=(const ReserveGuard&) = delete;
        ReserveGuard(ReserveGuard&& other) noexcept
            : cache_(other.cache_), saved_pins_(std::move(other.saved_pins_)), active_(other.active_) {
            other.cache_ = nullptr;
            other.active_ = false;
        }
        ReserveGuard& operator=(ReserveGuard&& other) noexcept {
            if (this != &other) {
                rollback();
                cache_ = other.cache_;
                saved_pins_ = std::move(other.saved_pins_);
                active_ = other.active_;
                other.cache_ = nullptr;
                other.active_ = false;
            }
            return *this;
        }
        ~ReserveGuard() { rollback(); }

        explicit operator bool() const noexcept { return active_; }
        bool ok() const noexcept { return active_; }
        void commit() noexcept {
            active_ = false;
            cache_ = nullptr;
        }
        void rollback() noexcept;

    private:
        RadixPrefixCache* cache_{nullptr};
        std::array<std::weak_ptr<const PrefixCheckpoint>, 2> saved_pins_{};
        bool active_{false};
    };

    RadixPrefixCache() : root_(std::make_unique<Node>()) {}

    void clear();

    uint64_t next_lru() { return ++lru_seq_; }
    void record_hit(uint32_t cached_tokens) {
        ++hits_;
        cached_tokens_total_ += cached_tokens;
    }
    void record_miss() { ++misses_; }

    // Unlike lookup, count a partial compressed edge and never alter LRU order.
    int32_t common_prefix(const std::vector<int32_t>& ids) const;

    enum class Role { System, Prompt, Optional };
    static constexpr size_t kFreshTurnAnchorKeep = 3u;
    static constexpr uint64_t kLowMemoryCap = 384ull << 20;
    static constexpr uint64_t protect_cap_for(uint64_t ram_cap) {
        const uint64_t half = ram_cap / 2u;
        const uint64_t floor_cap = half > kLowMemoryCap ? half : kLowMemoryCap;
        return floor_cap < ram_cap ? floor_cap : ram_cap;
    }
    using Protected = std::array<const PrefixCheckpoint*, 4>;
    void protect(Role role, const PrefixCheckpoint* cp, uint64_t protect_cap = kLowMemoryCap);
    const PrefixCheckpoint* pinned(Role role) const;
    // Find the deepest checkpoint whose token sequence is a strict prefix of `prompt` (or exact match if allow_exact).
    PrefixCheckpoint* find_longest_prefix(const std::vector<int32_t>& prompt, bool allow_exact = false);

    // Epoch-aware lookup: skips `state_only_live_kv` checkpoints whose `live_kv_epoch != active_kv_epoch`
    // (or `pos > live_kv_valid_pos`), while always allowing full materialized checkpoints.
    PrefixCheckpoint* find_longest_prefix_valid(const std::vector<int32_t>& prompt,
                                                bool allow_exact,
                                                uint64_t active_kv_epoch,
                                                int32_t live_kv_valid_pos = std::numeric_limits<int32_t>::max());

    // Owning epoch- and image-span-aware lookup: holds a shared_ptr to the deepest usable checkpoint
    // whose `image_spans` match `prompt_image_spans` (falling back to earlier matching ancestors on mismatch).
    std::shared_ptr<PrefixCheckpoint> find_longest_prefix_valid_shared(
        const std::vector<int32_t>& prompt,
        bool allow_exact,
        uint64_t active_kv_epoch,
        int32_t live_kv_valid_pos = std::numeric_limits<int32_t>::max(),
        const std::vector<ImageSpanKey>* prompt_image_spans = nullptr);

    // Remove all `state_only_live_kv` checkpoints tied to `stale_epoch` (or all epochs when `all_epochs` is true).
    size_t invalidate_state_only_for_epoch(uint64_t stale_epoch, bool all_epochs = false);

    // Remove all `state_only_live_kv` checkpoints on `epoch` whose tokens are NOT a prefix of `kept_prefix`
    // (e.g. deeper or sibling dead-branch anchors invalidated after rewinding live KV to `kept_prefix`).
    size_t prune_state_only_not_prefix_of(uint64_t epoch, const std::vector<int32_t>& kept_prefix);

    // Count currently resident `state_only_live_kv` turn anchors.
    uint32_t count_state_only_anchors() const;

    // Evict the single oldest `state_only_live_kv` turn anchor (returns true if one was evicted).
    bool evict_oldest_state_only_anchor();

    // Find exact checkpoint for `tokens` if already present, else nullptr.
    PrefixCheckpoint* find_exact(const std::vector<int32_t>& tokens);

    // Insert or overwrite a checkpoint at `cp->tokens` in the compressed Radix Tree.
    // Returns raw pointer to the stored checkpoint.
    PrefixCheckpoint* insert(std::unique_ptr<PrefixCheckpoint> cp);

    // Evict stale checkpoints until checkpoints <= max_ckpts AND unique_ram_bytes <= max_ram_bytes.
    // Prefers evicting leaf checkpoints before internal ancestor checkpoints (keeping shared repo prompts alive!),
    // never evicting `protect`. If `on_evict` is set, invokes `on_evict(*victim_ckpt, is_leaf)` right before removal.
    using EvictCallback = std::function<void(const PrefixCheckpoint& evicted, bool is_leaf)>;

    // Pending already owns its shared pages. Charge their union with resident
    // pages plus all bytes yet to be allocated, even if the parent is evicted.
    // Leaves pins_ unchanged when budget trimming fails.
    bool reserve(const PrefixCheckpoint& pending, uint64_t unallocated, Role role,
                 uint32_t max_ckpts, uint64_t cap, const EvictCallback& on_evict = {});

    // Transactional reserve(): returns an active ReserveGuard on success. If the caller exits before
    // calling guard.commit() (e.g. D2H/NVMe copy failure), any still-resident prior pins_ are restored.
    // Optional `extra_protect` shields an additional checkpoint (e.g. an incoming restore target) from eviction.
    [[nodiscard]] ReserveGuard reserve_transaction(const PrefixCheckpoint& pending, uint64_t unallocated, Role role,
                                                   uint32_t max_ckpts, uint64_t cap,
                                                   const EvictCallback& on_evict = {},
                                                   const PrefixCheckpoint* extra_protect = nullptr);

    bool evict_to_budget(uint32_t max_ckpts, uint64_t max_ram_bytes,
                         const PrefixCheckpoint* transient = nullptr,
                         const EvictCallback& on_evict = {},
                         const PrefixCheckpoint* second = nullptr);

private:
    std::array<std::weak_ptr<const PrefixCheckpoint>, 2> pins_{};
    std::shared_ptr<PrefixCheckpoint> find_exact_shared(const std::vector<int32_t>& tokens) const;
    bool reserve_impl(const PrefixCheckpoint& pending, uint64_t unallocated, Role role,
                      uint32_t max_ckpts, uint64_t cap, const EvictCallback& on_evict,
                      std::array<std::weak_ptr<const PrefixCheckpoint>, 2>* out_prev_pins,
                      const PrefixCheckpoint* extra_protect = nullptr);
    bool trim(uint32_t max_ckpts, uint64_t max_ram_bytes, const Protected& protect,
              const EvictCallback& on_evict, const PrefixCheckpoint* pending = nullptr);

public:
    // Collect all leaf checkpoints (checkpoints with no descendant checkpoint in the Radix Tree),
    // ordered by `last_used_seq` ascending (oldest leaf first, newest leaf last).
    std::vector<const PrefixCheckpoint*> collect_leaf_checkpoints() const;

    PrefixCheckpoint* find_most_recent();

    RadixCacheStats stats() const;

private:
    static void find_newest(Node* n, PrefixCheckpoint*& best, uint64_t& best_seq);

    static bool has_descendant_ckpt(const Node* n);

    static bool has_descendant_materialized_ckpt(const Node* n);

    static void collect_leaves(const Node* n, std::vector<const PrefixCheckpoint*>& out);

    static void collect_fresh_turn_anchors(const Node* n,
                                           std::array<const PrefixCheckpoint*, kFreshTurnAnchorKeep>& out);

    static void collect_roles_present(const Node* n, bool& has_special_role);

    static void find_victim_tiered(Node* n,
                                   const Protected& protect,
                                   const std::array<const PrefixCheckpoint*, kFreshTurnAnchorKeep>& fresh_anchors,
                                   Node*& best_tier0_chain,
                                   uint64_t& best_tier0_seq,
                                   Node*& best_tier1_leaf,
                                   uint64_t& best_tier1_seq,
                                   Node*& best_tier2_old_anchor,
                                   uint64_t& best_tier2_seq,
                                   Node*& best_tier3_fork_or_other,
                                   uint64_t& best_tier3_seq,
                                   Node*& best_tier4_fresh_anchor,
                                   uint64_t& best_tier4_seq,
                                   Node*& best_tier5_root,
                                   uint64_t& best_tier5_seq);

    static void find_victim(Node* n,
                            const Protected& protect,
                            Node*& best_leaf,
                            uint64_t& best_leaf_seq,
                            Node*& best_any,
                            uint64_t& best_any_seq);

    // Prune empty leaf nodes and re-compress single-child internal nodes without checkpoints!
    static bool prune_empty(Node* n);

    static void collect_stats(const Node* n, RadixCacheStats& st, std::unordered_set<const void*>& seen_pages);

    std::unique_ptr<Node> root_;
    uint64_t lru_seq_{0};
    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t cached_tokens_total_{0};
    uint64_t evictions_{0};
};

}  // namespace extensa

// Preserve the historical RAM and disk cache include.
#include "extensa/core/disk_prefix_cache.hpp"
