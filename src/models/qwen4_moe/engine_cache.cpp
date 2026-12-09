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
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {

bool Qwen4Engine::configure_disk_prefix_cache(const DiskPrefixCacheOptions& opts,
                                              uint64_t model_fingerprint,
                                              std::string& err) {
    disk_cache_.close();
    if (!opts.enabled()) return true;
    DiskPrefixCacheContext ctx;
    ctx.model_fingerprint = model_fingerprint;
    ctx.kv_mode = q4_kv_ ? 1u : 0u;
    ctx.state_bytes = state_zero_bytes_;
    ctx.kv_page_bytes = kv_page_bytes();
    ctx.dflash_ring_bytes = drafter_ ? drafter_->ring_checkpoint_bytes() : 0ull;
    ctx.check_dflash_bytes = true;
    return disk_cache_.open(opts, ctx, err);
}

bool Qwen4Engine::save_checkpoint_entry(std::string& err) {
    using KV = kernels::QsaKvView;
    if (has_multimodal_history_ || history_tokens_.empty() || pos_ <= 0) return true;
    if (!sync_commit_stream(err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;

    const uint32_t n_pages = (static_cast<uint32_t>(pos_) + KV::kPageTokens - 1u) / KV::kPageTokens;
    if (n_pages > allocated_kv_pages_) return true;

    // If this exact token sequence is already checkpointed in the Radix Tree, just bump its LRU!
    if (PrefixCheckpoint* existing = radix_cache_.find_exact(history_tokens_)) {
        existing->last_used_seq = radix_cache_.next_lru();
        if (disk_cache_.enabled() && existing->tokens.size() >= disk_cache_.min_persist_tokens()) {
            if (!disk_cache_.touch_if_present(existing->tokens)) {
                std::string derr;
                if (!disk_cache_.save(*existing, derr)) {
                    std::fprintf(stderr, "[extensa] prefix-cache disk save warning: %s\n", derr.c_str());
                }
            }
        }
        return true;
    }

    // Deduplicate all completed 1,024-token KV pages against the deepest ancestor checkpoint in the Radix Tree!
    // Every full page p with (p + 1) * 1024 <= parent->pos is 100% immutable -> zero PCIe D2H and zero extra RAM!
    PrefixCheckpoint* parent_cp = radix_cache_.find_longest_prefix(history_tokens_, /*allow_exact=*/false);
    uint32_t shared_full_pages = 0u;
    if (parent_cp && parent_cp->pos > 0) {
        shared_full_pages = std::min<uint32_t>(
            n_pages, std::min<uint32_t>(static_cast<uint32_t>(parent_cp->pos) / KV::kPageTokens,
                                        static_cast<uint32_t>(parent_cp->kv_page_data.size())));
    }
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const uint32_t new_pages = n_pages - shared_full_pages;
    const uint64_t new_bytes = state_zero_bytes_ + static_cast<uint64_t>(new_pages) * page_bytes;

    const HostMemInfo hmem = query_host_mem_info();
    const uint64_t ram_cap =
        (hmem.available_bytes > 0 && hmem.available_bytes < (4ull << 30)) ? (384ull << 20) : kMaxCheckpointRamBytes;
    if (new_bytes > ram_cap) return true;

    // Evict stale leaf checkpoints upfront so peak unique RAM stays bounded on 32 GB laptops!
    if (ram_cap > new_bytes) {
        radix_cache_.evict_to_budget(kMaxCheckpoints - 1u, ram_cap - new_bytes, parent_cp);
    }
    if (hmem.total_bytes > 0 && hmem.available_bytes + hmem.swap_free_bytes < new_bytes + (512ull << 20)) {
        return true;  // Avoid OOM when both RAM and swap are nearly exhausted
    }

    auto cp = std::make_unique<PrefixCheckpoint>();
    cp->tokens = history_tokens_;
    cp->pos = pos_;
    cp->prev_tok1 = prev_tok1_;
    cp->prev_tok2 = prev_tok2_;
    cp->last_used_seq = radix_cache_.next_lru();
    cp->state_bytes.resize(state_zero_bytes_);
    if (!cuda_copy_d2h_async(cp->state_bytes.data(), d_state_base_, state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->save_ring_checkpoint(cp->dflash_ring_bytes, stream_, err)) return false;
    }
    cp->kv_pages = n_pages;
    cp->kv_page_data.resize(n_pages);
    for (uint32_t p = 0; p < shared_full_pages; ++p) {
        cp->kv_page_data[p] = parent_cp->kv_page_data[p];  // ZERO copy, ZERO extra RAM!
    }
    for (uint32_t p = shared_full_pages; p < n_pages; ++p) {
        auto pg = std::make_shared<std::vector<uint8_t>>(page_bytes);
        if (kv_pages_[p].in_vram) {
            if (!cuda_copy_d2h_async(pg->data(), kv_pages_[p].dev_ptr, page_bytes, stream_, err))
                return false;
        } else if (kv_pages_[p].host_ptr) {
            std::memcpy(pg->data(), kv_pages_[p].host_ptr, page_bytes);
            if (kv_pages_[p].idx_vram_ptr != nullptr) {
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    const uint8_t* src_idx = kv_pages_[p].idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
                    uint8_t* dst_idx = pg->data() + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                    if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) return false;
                }
            }
        }
        cp->kv_page_data[p] = std::move(pg);
    }
    if (!cuda_stream_sync(stream_, err)) return false;

    PrefixCheckpoint* stored = radix_cache_.insert(std::move(cp));
    radix_cache_.evict_to_budget(kMaxCheckpoints, ram_cap, stored);
    if (stored && disk_cache_.enabled() && stored->tokens.size() >= disk_cache_.min_persist_tokens()) {
        std::string derr;
        if (!disk_cache_.save(*stored, derr)) {
            std::fprintf(stderr, "[extensa] prefix-cache disk save warning: %s\n", derr.c_str());
        }
    }
    return true;
}

bool Qwen4Engine::try_restore_disk_prefix(const std::vector<int32_t>& prompt,
                                          bool allow_exact,
                                          uint32_t min_len_exclusive,
                                          uint32_t& out_restored_tokens,
                                          std::string& err) {
    using KV = kernels::QsaKvView;
    out_restored_tokens = 0u;
    if (!disk_cache_.enabled() || prompt.empty()) return false;
    if (disk_cache_.find_longest_prefix_len(prompt, allow_exact) <= min_len_exclusive) return false;

    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<PrefixCheckpoint> disk_cp;
    std::string derr;
    uint64_t file_bytes = 0;
    if (!disk_cache_.load_longest_prefix(prompt, allow_exact, disk_cp, derr, &file_bytes) || !disk_cp) {
        return false;
    }
    if (disk_cp->tokens.size() <= min_len_exclusive) return false;

    // Deduplicate completed 1,024-token KV pages against any RAM ancestor before inserting into Radix Tree.
    PrefixCheckpoint* parent_cp = radix_cache_.find_longest_prefix(disk_cp->tokens, /*allow_exact=*/false);
    uint32_t shared_full_pages = 0u;
    if (parent_cp && parent_cp->pos > 0) {
        shared_full_pages = std::min<uint32_t>(
            disk_cp->kv_pages,
            std::min<uint32_t>(static_cast<uint32_t>(parent_cp->pos) / KV::kPageTokens,
                               static_cast<uint32_t>(parent_cp->kv_page_data.size())));
    }
    for (uint32_t p = 0; p < shared_full_pages; ++p) {
        disk_cp->kv_page_data[p] = parent_cp->kv_page_data[p];
    }

    const uint64_t new_bytes =
        state_zero_bytes_ + static_cast<uint64_t>(disk_cp->kv_pages - shared_full_pages) * kv_page_bytes();
    const HostMemInfo hmem = query_host_mem_info();
    const uint64_t ram_cap =
        (hmem.available_bytes > 0 && hmem.available_bytes < (4ull << 30)) ? (384ull << 20) : kMaxCheckpointRamBytes;

    // Restore GPU/KV state first; keep in RAM Radix Tree when it fits within the RAM cap.
    if (!restore_checkpoint_entry(*disk_cp, err)) {
        return false;
    }

    out_restored_tokens = static_cast<uint32_t>(disk_cp->tokens.size());
    const double restore_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[extensa] prefix-cache: restored %u tokens from disk (%.1f MiB in %.1f ms)\n",
                 out_restored_tokens, static_cast<double>(file_bytes) / (1024.0 * 1024.0), restore_ms);

    if (new_bytes <= ram_cap &&
        (hmem.total_bytes == 0 || hmem.available_bytes + hmem.swap_free_bytes >= new_bytes + (512ull << 20))) {
        if (ram_cap > new_bytes) {
            radix_cache_.evict_to_budget(kMaxCheckpoints - 1u, ram_cap - new_bytes, parent_cp);
        }
        disk_cp->last_used_seq = radix_cache_.next_lru();
        PrefixCheckpoint* stored = radix_cache_.insert(std::move(disk_cp));
        radix_cache_.evict_to_budget(kMaxCheckpoints, ram_cap, stored);
    }
    return true;
}

bool Qwen4Engine::restore_checkpoint_entry(PrefixCheckpoint& cp, std::string& err) {
    if (cp.state_bytes.size() != state_zero_bytes_ || cp.kv_page_data.size() != cp.kv_pages) {
        err = "invalid checkpoint entry";
        return false;
    }
    if (!sync_commit_stream(err)) return false;
    if (!flush_deferred_borrowed_slots(err)) return false;
    if (!release_kv_pages(err)) return false;
    if (cp.pos > 0) {
        if (!ensure_kv_pages(static_cast<uint32_t>(cp.pos), err)) return false;
    }
    history_tokens_ = cp.tokens;
    ngram_rebuild();
    pos_ = cp.pos;
    rope_delta_ = 0;
    has_multimodal_history_ = false;
    prev_tok1_ = cp.prev_tok1;
    prev_tok2_ = cp.prev_tok2;
    cp.last_used_seq = radix_cache_.next_lru();

    if (!cuda_copy_h2d_async(d_state_base_, cp.state_bytes.data(), state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->restore_ring_checkpoint(cp.dflash_ring_bytes, stream_, err)) return false;
        drafter_->reset_supplement();
        drafter_->add_supplement_tokens(history_tokens_.data(), static_cast<uint32_t>(history_tokens_.size()));
    }
    draft_oov_rej_ = 0;
    draft_oov_rounds_ = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    stoch_beta_ema_[0].fill(0.0f);
    stoch_beta_ema_[1].fill(0.0f);
    stoch_beta_low_ = 0.45f;
    stoch_beta_high_ = 0.45f;
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        if (!cp.kv_page_data[p] || cp.kv_page_data[p]->size() != page_bytes) {
            err = "corrupted checkpoint KV page";
            return false;
        }
        const uint8_t* page_src = cp.kv_page_data[p]->data();
        if (kv_pages_[p].in_vram) {
            if (!cuda_copy_h2d_async(kv_pages_[p].dev_ptr, page_src, page_bytes, stream_, err))
                return false;
        } else if (kv_pages_[p].host_ptr) {
            std::memcpy(kv_pages_[p].host_ptr, page_src, page_bytes);
            if (kv_pages_[p].idx_vram_ptr != nullptr) {
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    const uint8_t* src_idx = page_src +
                                             static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                    uint8_t* dst_idx = kv_pages_[p].idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
                    if (!cuda_copy_h2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) return false;
                }
            }
        }
    }
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::save_checkpoint(std::string& err) {
    return save_checkpoint_entry(err);
}

bool Qwen4Engine::restore_checkpoint(std::string& err) {
    PrefixCheckpoint* newest = radix_cache_.find_most_recent();
    if (!newest) {
        err = "no valid checkpoint saved";
        return false;
    }
    return restore_checkpoint_entry(*newest, err);
}

bool Qwen4Engine::load_warm_profile(const std::string& path, std::string& err, uint32_t* out_loaded) {
    using S = Qwen4A3BShape;
    if (out_loaded) *out_loaded = 0;
    if (path.empty() || !w_ || w_->expert_cache_slots == 0) return true;
    if (free_slot_cursor_ >= S::kTotalExperts) {
        if (out_loaded) *out_loaded = S::kTotalExperts;
        return true;  // All 10,240 experts already resident in VRAM (24-128 GB GPU fast path!)
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return true;  // No saved profile yet -> cold start gracefully

    char magic[8]{};
    uint32_t n_exp = 0;
    uint64_t total_samples = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&n_exp), sizeof(n_exp));
    ifs.read(reinterpret_cast<char*>(&total_samples), sizeof(total_samples));
    if (!ifs || std::memcmp(magic, "EXWP0001", 8) != 0 || n_exp != S::kTotalExperts) {
        return true;  // Ignore corrupted/stale profile gracefully
    }
    std::vector<float> scores(S::kTotalExperts, 0.0f);
    ifs.read(reinterpret_cast<char*>(scores.data()), static_cast<std::streamsize>(scores.size() * sizeof(float)));
    if (!ifs) return true;

    // Sort all 10,240 experts by descending historical frequency
    std::vector<uint32_t> order(S::kTotalExperts);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

    const uint32_t n_slots = active_expert_slots_;
    uint32_t to_load = 0;
    while (to_load < n_slots && to_load < S::kTotalExperts && scores[order[to_load]] > 0.0f) ++to_load;
    if (to_load == 0) return true;

    const float max_sc = scores[order[0]];
    if (max_sc > 0.0f) {
        // Seed warm LRFU priors (capped at 12.0 to match per-token hit-count LRFU scale:
        // protects the hot global core while letting genuine domain experts beat the cold tail in 1-2 rounds!)
        for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
            expert_lrfu_[gid] = 12.0f * (scores[gid] / max_sc);
        }
    }

    // Drain any active promotions first
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) ps.active = false;

    lrfu_inv_decay_ = 1.0;
    lrfu_step_counter_ = 0;
    rounds_since_prefill_ = 0;
    std::fill(expert_to_slot_.begin(), expert_to_slot_.end(), -1);
    std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), -1);
    free_slot_cursor_ = 0;

    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    // --expert-store mmap (MADV_RANDOM): pipeline readahead with a bounded sliding window (~54 MiB)
    // so large warm caches do not over-prefetch and evict early pages before the copy loop reaches them.
    const bool file_backed = w_->pinned_experts.is_file_backed();
    constexpr uint32_t kWarmLookahead = 32u;
    if (file_backed) {
        const uint32_t init_n = std::min(to_load, kWarmLookahead);
        for (uint32_t slot = 0; slot < init_n; ++slot) {
            w_->pinned_experts.advise_willneed(static_cast<uint64_t>(order[slot]) * S::kExpertSlotBytes,
                                               S::kExpertSlotBytes);
        }
    }

    // Bulk-DMA top `to_load` hot experts over copy_stream_ (~0.25s for 3,200+ experts on PCIe Gen4!)
    // Uses direct pinned DMA on pinned slabs and ring-bounces only unpinned tail / boundary-straddling slots.
    uint32_t bounce_seq = 0u;
    for (uint32_t slot = 0; slot < to_load; ++slot) {
        if (file_backed && slot + kWarmLookahead < to_load) {
            w_->pinned_experts.advise_willneed(static_cast<uint64_t>(order[slot + kWarmLookahead]) * S::kExpertSlotBytes,
                                               S::kExpertSlotBytes);
        }
        const uint32_t gid = order[slot];
        const uint64_t exp_off = static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
        const uint8_t* src_host = host_base + exp_off;
        uint8_t* dst_vram = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
        if (w_->pinned_experts.is_range_fully_pinned(exp_off, S::kExpertSlotBytes)) {
            if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, S::kExpertSlotBytes, copy_stream_, err)) return false;
        } else {
            auto& ps = promo_ring_[bounce_seq % kPromoRing];
            if (bounce_seq >= kPromoRing) {
                if (!cuda_event_sync(ps.ev_done, err)) return false;
            }
            std::memcpy(ps.h_bounce, src_host, S::kExpertSlotBytes);
            if (!cuda_copy_h2d_async(dst_vram, ps.h_bounce, S::kExpertSlotBytes, copy_stream_, err)) return false;
            if (!cuda_event_record(ps.ev_done, copy_stream_, err)) return false;
            ++bounce_seq;
        }
        expert_to_slot_[gid] = static_cast<int32_t>(slot);
        slot_to_expert_[slot] = static_cast<int32_t>(gid);
    }
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    free_slot_cursor_ = to_load;
    device_expert_map_dirty_ = true;
    heap_rebuild();
    if (out_loaded) *out_loaded = to_load;
    return true;
}

// -----------------------------------------------------------------------------
// Stage 4 C1 + C5: L1-Resident Indexed Binary Min-Heap & Idle-DDR5 Round Burst
// -----------------------------------------------------------------------------
void Qwen4Engine::heap_clear() {
    heap_slot_.clear();
    std::fill(slot_heap_pos_.begin(), slot_heap_pos_.end(), -1);
}

void Qwen4Engine::heap_sift_up(size_t pos) {
    while (pos > 0u) {
        const size_t parent = (pos - 1u) >> 1;
        const uint32_t s_cur = heap_slot_[pos];
        const uint32_t s_par = heap_slot_[parent];
        const int32_t g_cur = slot_to_expert_[s_cur];
        const int32_t g_par = slot_to_expert_[s_par];
        const float k_cur = (g_cur >= 0) ? expert_lrfu_[g_cur] : -1.0f;
        const float k_par = (g_par >= 0) ? expert_lrfu_[g_par] : -1.0f;
        if (k_cur >= k_par) break;
        heap_slot_[pos] = s_par;
        heap_slot_[parent] = s_cur;
        slot_heap_pos_[s_par] = static_cast<int32_t>(pos);
        slot_heap_pos_[s_cur] = static_cast<int32_t>(parent);
        pos = parent;
    }
}

void Qwen4Engine::heap_sift_down(size_t pos) {
    const size_t n = heap_slot_.size();
    while (true) {
        const size_t left = (pos << 1) + 1u;
        if (left >= n) break;
        size_t best = left;
        const size_t right = left + 1u;
        const int32_t gl = slot_to_expert_[heap_slot_[left]];
        float kl = (gl >= 0) ? expert_lrfu_[gl] : -1.0f;
        if (right < n) {
            const int32_t gr = slot_to_expert_[heap_slot_[right]];
            const float kr = (gr >= 0) ? expert_lrfu_[gr] : -1.0f;
            if (kr < kl) {
                best = right;
                kl = kr;
            }
        }
        const uint32_t s_cur = heap_slot_[pos];
        const int32_t g_cur = slot_to_expert_[s_cur];
        const float k_cur = (g_cur >= 0) ? expert_lrfu_[g_cur] : -1.0f;
        if (k_cur <= kl) break;
        const uint32_t s_best = heap_slot_[best];
        heap_slot_[pos] = s_best;
        heap_slot_[best] = s_cur;
        slot_heap_pos_[s_best] = static_cast<int32_t>(pos);
        slot_heap_pos_[s_cur] = static_cast<int32_t>(best);
        pos = best;
    }
}

void Qwen4Engine::heap_push(uint32_t slot) {
    if (slot >= slot_heap_pos_.size()) return;
    if (slot_heap_pos_[slot] >= 0) {
        heap_update(slot);
        return;
    }
    const size_t pos = heap_slot_.size();
    heap_slot_.push_back(slot);
    slot_heap_pos_[slot] = static_cast<int32_t>(pos);
    heap_sift_up(pos);
}

void Qwen4Engine::heap_remove(uint32_t slot) {
    if (slot >= slot_heap_pos_.size()) return;
    const int32_t ipos = slot_heap_pos_[slot];
    if (ipos < 0) return;
    const size_t pos = static_cast<size_t>(ipos);
    const size_t last = heap_slot_.size() - 1u;
    slot_heap_pos_[slot] = -1;
    if (pos == last) {
        heap_slot_.pop_back();
        return;
    }
    const uint32_t moved = heap_slot_[last];
    heap_slot_[pos] = moved;
    slot_heap_pos_[moved] = static_cast<int32_t>(pos);
    heap_slot_.pop_back();
    heap_sift_up(pos);
    heap_sift_down(static_cast<size_t>(slot_heap_pos_[moved]));
}

void Qwen4Engine::heap_update(uint32_t slot) {
    if (slot >= slot_heap_pos_.size()) return;
    const int32_t ipos = slot_heap_pos_[slot];
    if (ipos < 0) return;
    heap_sift_up(static_cast<size_t>(ipos));
    heap_sift_down(static_cast<size_t>(slot_heap_pos_[slot]));
}

int32_t Qwen4Engine::heap_pop_min() {
    if (heap_slot_.empty()) return -1;
    const uint32_t s = heap_slot_[0];
    heap_remove(s);
    return static_cast<int32_t>(s);
}

float Qwen4Engine::heap_min_score() const {
    if (heap_slot_.empty()) return 1e30f;
    const int32_t g = slot_to_expert_[heap_slot_[0]];
    return (g >= 0) ? expert_lrfu_[g] : -1.0f;
}

void Qwen4Engine::heap_rebuild() {
    heap_clear();
    for (uint32_t s = 0; s < active_expert_slots_; ++s) {
        if (slot_to_expert_[s] >= 0) {
            slot_heap_pos_[s] = static_cast<int32_t>(heap_slot_.size());
            heap_slot_.push_back(s);
        }
    }
    for (size_t i = heap_slot_.size() / 2u; i > 0u; --i) {
        heap_sift_down(i - 1u);
    }
}

void Qwen4Engine::maybe_rescale_lrfu() {
    if (lrfu_inv_decay_ > 1e12) {
        const float inv = static_cast<float>(1.0 / lrfu_inv_decay_);
        for (float& s : expert_lrfu_) s *= inv;
        lrfu_inv_decay_ = 1.0;
    }
}

int32_t Qwen4Engine::try_claim_inplace_victim(uint32_t layer_idx, float proj_score, float hyst) {
    using S = Qwen4A3BShape;
    if (free_slot_cursor_ < active_expert_slots_) {
        return static_cast<int32_t>(free_slot_cursor_++);
    }
    if (heap_slot_.empty() || layer_idx == 0u) return -1;
    if (proj_score < heap_min_score() * hyst) return -1;

    // Scan up to 32 lowest-LRFU resident slots for a slot holding an expert from an earlier layer
    // (old_layer < layer_idx): guaranteed finished on stream_ before ev_router_ and never read again
    // by layers [layer_idx..39] in this round even with a frozen GPU expert_to_slot_ map!
    constexpr size_t kMaxScan = 32u;
    uint32_t skipped[kMaxScan];
    size_t n_skipped = 0u;
    int32_t victim = -1;
    while (!heap_slot_.empty() && n_skipped < kMaxScan) {
        const int32_t cand = heap_pop_min();
        if (cand < 0) break;
        const int32_t old_gid = slot_to_expert_[cand];
        if (old_gid < 0) {
            victim = cand;
            break;
        }
        const float old_sc = expert_lrfu_[old_gid];
        if (proj_score < old_sc * hyst) {
            skipped[n_skipped++] = static_cast<uint32_t>(cand);
            break;  // Heap is min-ordered: remaining resident slots have score >= old_sc.
        }
        const uint32_t old_layer = static_cast<uint32_t>(old_gid) / S::kNumExperts;
        if (old_layer < layer_idx) {
            victim = cand;
            break;
        }
        skipped[n_skipped++] = static_cast<uint32_t>(cand);
    }
    for (size_t i = 0u; i < n_skipped; ++i) {
        heap_push(skipped[i]);
    }
    if (victim >= 0) {
        const int32_t old_gid = slot_to_expert_[victim];
        if (old_gid >= 0) expert_to_slot_[old_gid] = -1;
        slot_to_expert_[victim] = -1;
        device_expert_map_dirty_ = true;
    }
    return victim;
}

void Qwen4Engine::publish_in_place_promos() {
    if (in_place_round_promos_.empty()) return;
    for (const auto& pp : in_place_round_promos_) {
        promo_queued_bit_[pp.expert_gid] = 0;
        miss_seen_bit_[pp.expert_gid] = 0;
        if (pp.vram_slot < active_expert_slots_) {
            slot_to_expert_[pp.vram_slot] = static_cast<int32_t>(pp.expert_gid);
            expert_to_slot_[pp.expert_gid] = static_cast<int32_t>(pp.vram_slot);
            heap_push(pp.vram_slot);
            device_expert_map_dirty_ = true;
        }
    }
    in_place_round_promos_.clear();
}

bool Qwen4Engine::drain_round_promotions(bool blocking, std::string& err) {
    if (!in_place_round_promos_.empty()) {
        if (blocking && copy_stream_ != nullptr) {
            if (!cuda_stream_sync(copy_stream_, err)) return false;
        }
        publish_in_place_promos();
    }
    if (pending_round_promos_.empty()) return true;
    if (blocking) {
        if (!cuda_event_sync(ev_promo_batch_done_, err)) return false;
    } else if (!cuda_event_query_ready(ev_promo_batch_done_)) {
        return true;
    }
    for (const auto& pp : pending_round_promos_) {
        if (pp.vram_slot < active_expert_slots_) {
            slot_to_expert_[pp.vram_slot] = static_cast<int32_t>(pp.expert_gid);
            expert_to_slot_[pp.expert_gid] = static_cast<int32_t>(pp.vram_slot);
            heap_push(pp.vram_slot);
            device_expert_map_dirty_ = true;
        }
    }
    pending_round_promos_.clear();
    return true;
}

bool Qwen4Engine::flush_round_promotions(std::string& err) {
    using S = Qwen4A3BShape;
    ++rounds_since_prefill_;
    const bool pre_recorded_wait = promo_wait_recorded_;
    promo_wait_recorded_ = false;

    // Publish any Phase 4 promote-in-place experts already DMA'd into victim VRAM slots during this round!
    publish_in_place_promos();

    // Update round miss rate EMA for miss-spike-aware burst adaptation.
    const uint64_t round_total = round_decode_hits_ + round_decode_misses_;
    const float round_miss_rate =
        (round_total > 0u) ? (static_cast<float>(round_decode_misses_) / static_cast<float>(round_total)) : decode_miss_ema_;
    decode_miss_ema_ = 0.70f * decode_miss_ema_ + 0.30f * round_miss_rate;

    if (promo_queue_.empty()) return true;
    auto clear_queue = [&]() {
        for (uint32_t gid : promo_queue_) promo_queued_bit_[gid] = 0;
        promo_queue_.clear();
    };
    if (!drain_round_promotions(/*blocking=*/false, err)) {
        clear_queue();
        return false;
    }
    if (!pending_round_promos_.empty() || active_expert_slots_ < S::kTopK || !w_ ||
        !w_->expert_cache_vram.base() || !w_->pinned_experts.host_base()) {
        clear_queue();
        return true;
    }

    std::sort(promo_queue_.begin(), promo_queue_.end(), [&](uint32_t a, uint32_t b) {
        return expert_lrfu_[a] > expert_lrfu_[b];
    });

    // Miss-spike-aware round-boundary burst promoter:
    // Steady-state 18-24/round fits inside the lm_head + DFlash2 draft overlap window (0 DDR5/PCIe spillover);
    // bursts up to 54-72/round transiently during post-prefill cold warm-up or sudden miss spikes!
    const uint32_t max_burst = compute_promo_burst_limit(
        round_miss_rate, decode_miss_ema_, rounds_since_prefill_, /*base_burst=*/18u, promo_max_burst_);
    if (max_burst == 0u) {
        clear_queue();
        return true;
    }
    static const bool reuse_gate_enabled = []() {
        const char* env = std::getenv("EXTENSA_CACHE_REUSE_GATE");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    const bool severe_spike = (decode_miss_ema_ >= 0.42f ||
                               (rounds_since_prefill_ <= 4u && round_miss_rate >= 0.30f) ||
                               (round_miss_rate >= decode_miss_ema_ + 0.08f && round_miss_rate >= 0.35f));
    const float hyst = reuse_gate_enabled ? (severe_spike ? 1.06f : 1.15f)
                                          : (severe_spike ? 1.02f : 1.05f);
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    bool waited_stream = false;
    uint32_t launched = 0u;
    uint32_t bounce_cursor = 0u;
    std::vector<PinnedArena::H2DBatchCopy> pinned_batch;
    pinned_batch.reserve(std::min<size_t>(promo_queue_.size(), max_burst));
    for (uint32_t gid : promo_queue_) {
        if (launched >= max_burst) break;
        if (expert_to_slot_[gid] >= 0) continue;

        const uint64_t exp_off = static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
        const bool exp_pinned = w_->pinned_experts.is_range_fully_pinned(exp_off, S::kExpertSlotBytes);
        uint8_t* bounce_buf = nullptr;
        if (!exp_pinned) {
            while (bounce_cursor < kPromoRing && promo_ring_[bounce_cursor].active) ++bounce_cursor;
            if (bounce_cursor >= kPromoRing) continue;  // Bounce ring full; still allow remaining pinned candidates!
            bounce_buf = promo_ring_[bounce_cursor].h_bounce;
        }

        int32_t victim = -1;
        if (free_slot_cursor_ < active_expert_slots_) {
            victim = static_cast<int32_t>(free_slot_cursor_++);
        } else if (!heap_slot_.empty()) {
            const float min_sc = heap_min_score();
            if (expert_lrfu_[gid] < min_sc * hyst) {
                break;
            }
            victim = heap_pop_min();
            if (victim >= 0) {
                const int32_t old_exp = slot_to_expert_[victim];
                if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
                slot_to_expert_[victim] = -1;
                device_expert_map_dirty_ = true;
            }
        }
        if (victim < 0) break;

        if (!waited_stream) {
            if (!pre_recorded_wait) {
                if (!cuda_event_record(ev_promo_wait_, stream_, err)) { clear_queue(); return false; }
            }
            if (!cuda_stream_wait_event(copy_stream_, ev_promo_wait_, err)) { clear_queue(); return false; }
            waited_stream = true;
        }
        uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
        if (exp_pinned) {
            pinned_batch.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, S::kExpertSlotBytes});
        } else {
            std::memcpy(bounce_buf, host_base + exp_off, S::kExpertSlotBytes);
            ++bounce_cursor;
            if (!cuda_copy_h2d_async(dst_vram, bounce_buf, S::kExpertSlotBytes, copy_stream_, err)) {
                clear_queue();
                return false;
            }
        }
        miss_seen_bit_[gid] = 0;
        pending_round_promos_.push_back(PendingPromo{static_cast<uint32_t>(victim), gid});
        ++launched;
    }
    if (!pinned_batch.empty()) {
        if (!w_->pinned_experts.copy_h2d_batch_async(pinned_batch.data(), pinned_batch.size(), copy_stream_, err)) {
            clear_queue();
            return false;
        }
    }
    if (!pending_round_promos_.empty()) {
        if (!cuda_event_record(ev_promo_batch_done_, copy_stream_, err)) { clear_queue(); return false; }
    }
    clear_queue();
    return true;
}

bool Qwen4Engine::save_warm_profile(const std::string& path, std::string& err) const {
    using S = Qwen4A3BShape;
    if (path.empty() || expert_session_hits_.size() != S::kTotalExperts) return true;

    double session_sum = 0.0;
    for (double h : expert_session_hits_) session_sum += h;
    if (session_sum < 100.0) return true;  // Too few samples to bother writing

    std::vector<float> scores(S::kTotalExperts, 0.0f);
    uint64_t total_samples = 0;
    {
        std::ifstream ifs(path, std::ios::binary);
        char magic[8]{};
        uint32_t n_exp = 0;
        if (ifs.is_open()) {
            ifs.read(magic, 8);
            ifs.read(reinterpret_cast<char*>(&n_exp), sizeof(n_exp));
            ifs.read(reinterpret_cast<char*>(&total_samples), sizeof(total_samples));
            if (ifs && std::memcmp(magic, "EXWP0001", 8) == 0 && n_exp == S::kTotalExperts) {
                ifs.read(reinterpret_cast<char*>(scores.data()),
                         static_cast<std::streamsize>(scores.size() * sizeof(float)));
            } else {
                total_samples = 0;
            }
        }
    }

    // Exponentially decay old history slightly (0.90x) so long-term hot profile stays fresh across workloads
    const float decay = (total_samples > 0) ? 0.90f : 0.0f;
    for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
        scores[gid] = scores[gid] * decay + static_cast<float>(expert_session_hits_[gid]);
    }
    total_samples += static_cast<uint64_t>(session_sum);

    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        err = "failed to open warm profile for write: " + tmp_path;
        return false;
    }
    const char magic[8] = {'E', 'X', 'W', 'P', '0', '0', '0', '1'};
    const uint32_t n_exp = S::kTotalExperts;
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&n_exp), sizeof(n_exp));
    ofs.write(reinterpret_cast<const char*>(&total_samples), sizeof(total_samples));
    ofs.write(reinterpret_cast<const char*>(scores.data()),
              static_cast<std::streamsize>(scores.size() * sizeof(float)));
    ofs.close();
    if (!ofs) {
        err = "failed to write warm profile: " + tmp_path;
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        err = "failed to rename warm profile into place: " + path;
        return false;
    }
    return true;
}

bool Qwen4Engine::fetch_ple_batch_with_cache(const uint64_t* row_ids,
                                             uint32_t n_tok,
                                             uint8_t* dst_fp8,
                                             std::string& err) {
    using S = Qwen4A3BShape;
    const uint32_t total = n_tok * S::kPleNumHeads;
    std::vector<uint64_t> miss_rows;
    std::vector<uint32_t> miss_pos;
    miss_rows.reserve(total);
    miss_pos.reserve(total);

    for (uint32_t i = 0; i < total; ++i) {
        const uint64_t gid = row_ids[i];
        const uint32_t idx = ple_cache_layout_.index(gid);
        if (ple_cache_tags_[idx] == gid) {
            std::memcpy(dst_fp8 + static_cast<size_t>(i) * S::kPleRowDim,
                        ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim,
                        S::kPleRowDim);
            ++stats_.ple_ram_hits;
        } else {
            miss_rows.push_back(gid);
            miss_pos.push_back(i);
        }
    }

    if (!miss_rows.empty()) {
        // Deduplicate miss_rows by global row ID so repeated tokens/words only trigger ONE 4 KiB NVMe O_DIRECT read!
        // Pack (gid << 20) | pos into uint64_t when bounds fit (faster 8-byte sort vs 16-byte std::pair).
        std::vector<uint64_t> uniq_rows;
        std::vector<uint32_t> sorted_pos;
        std::vector<uint32_t> sorted_uidx;
        const bool can_pack = (total < (1u << 20)) && (w_->ple.total_rows < (1ull << 44));
        if (can_pack) {
            std::vector<uint64_t> packed(miss_rows.size());
            for (size_t i = 0; i < miss_rows.size(); ++i) {
                packed[i] = (miss_rows[i] << 20) | static_cast<uint64_t>(miss_pos[i]);
            }
            std::sort(packed.begin(), packed.end());
            uniq_rows.reserve(packed.size());
            sorted_pos.resize(packed.size());
            sorted_uidx.resize(packed.size());
            for (size_t i = 0; i < packed.size(); ++i) {
                const uint64_t gid = packed[i] >> 20;
                if (uniq_rows.empty() || uniq_rows.back() != gid) uniq_rows.push_back(gid);
                sorted_pos[i] = static_cast<uint32_t>(packed[i] & ((1ull << 20) - 1ull));
                sorted_uidx[i] = static_cast<uint32_t>(uniq_rows.size() - 1u);
            }
        } else {
            std::vector<std::pair<uint64_t, uint32_t>> sorted_misses(miss_rows.size());
            for (size_t i = 0; i < miss_rows.size(); ++i) {
                sorted_misses[i] = {miss_rows[i], miss_pos[i]};
            }
            std::sort(sorted_misses.begin(), sorted_misses.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            uniq_rows.reserve(sorted_misses.size());
            sorted_pos.resize(sorted_misses.size());
            sorted_uidx.resize(sorted_misses.size());
            for (size_t i = 0; i < sorted_misses.size(); ++i) {
                const uint64_t gid = sorted_misses[i].first;
                if (uniq_rows.empty() || uniq_rows.back() != gid) uniq_rows.push_back(gid);
                sorted_pos[i] = sorted_misses[i].second;
                sorted_uidx[i] = static_cast<uint32_t>(uniq_rows.size() - 1u);
            }
        }

        static const bool ple_coalesce = []() {
            const char* env = std::getenv("EXTENSA_PLE_COALESCE");
            return !(env != nullptr && env[0] == '0' && env[1] == '\0');
        }();
        const bool can_coalesce = ple_coalesce && (w_->ple.rows_per_shard > 0u) && (uniq_rows.size() > 1u);

        const auto t0 = std::chrono::steady_clock::now();
        if (can_coalesce) {
            // Coalesce sorted unique rows sharing the same 4 KiB page or adjacent touched pages (<= 12 KiB aligned
            // span <= IoUringStore::kMaxBounceBytes = 16 KiB) into ONE batched io_uring read_batch call!
            constexpr uint64_t kPageMask = ~4095ull;
            constexpr uint64_t kMaxAlignedSpan = 16384ull;  // 4 x 4 KiB pages == IoUringStore::kMaxBounceBytes
            struct CoalRun {
                uint32_t file_index{0};
                uint64_t file_offset{0};
                uint32_t nbytes{0};
                size_t buf_off{0};
            };
            std::vector<CoalRun> runs;
            runs.reserve(uniq_rows.size());
            std::vector<size_t> uniq_buf_off(uniq_rows.size());
            size_t total_coal_bytes = 0u;

            size_t u = 0u;
            while (u < uniq_rows.size()) {
                const uint64_t gid0 = uniq_rows[u];
                const uint32_t shard0 = static_cast<uint32_t>(gid0 / w_->ple.rows_per_shard);
                const uint64_t local0 = gid0 - static_cast<uint64_t>(shard0) * w_->ple.rows_per_shard;
                const auto& sl0 = w_->ple.shards[shard0];
                const uint64_t off0 = sl0.file_offset + local0 * S::kPleRowDim;
                const uint64_t aligned0 = off0 & kPageMask;

                uint64_t cur_end = off0 + S::kPleRowDim;
                size_t run_end_u = u + 1u;
                while (run_end_u < uniq_rows.size()) {
                    const uint64_t gid_n = uniq_rows[run_end_u];
                    const uint32_t shard_n = static_cast<uint32_t>(gid_n / w_->ple.rows_per_shard);
                    if (shard_n != shard0) break;
                    const uint64_t local_n = gid_n - static_cast<uint64_t>(shard_n) * w_->ple.rows_per_shard;
                    const uint64_t off_n = sl0.file_offset + local_n * S::kPleRowDim;
                    // Only coalesce rows in the same or immediately adjacent 4 KiB page (0 wasted blocks!).
                    if (off_n > cur_end + 4096ull) break;
                    const uint64_t next_end = off_n + S::kPleRowDim;
                    const uint64_t aligned_end = (next_end + 4095ull) & kPageMask;
                    if (aligned_end - aligned0 > kMaxAlignedSpan) break;
                    cur_end = next_end;
                    ++run_end_u;
                }
                const uint32_t run_bytes = static_cast<uint32_t>(cur_end - off0);
                const size_t base_buf_off = total_coal_bytes;
                runs.push_back(CoalRun{sl0.io_file_index, off0, run_bytes, base_buf_off});
                for (size_t k = u; k < run_end_u; ++k) {
                    const uint64_t local_k = uniq_rows[k] - static_cast<uint64_t>(shard0) * w_->ple.rows_per_shard;
                    const uint64_t off_k = sl0.file_offset + local_k * S::kPleRowDim;
                    uniq_buf_off[k] = base_buf_off + static_cast<size_t>(off_k - off0);
                }
                total_coal_bytes += run_bytes;
                u = run_end_u;
            }

            std::vector<uint8_t> coal_buf(total_coal_bytes);
            std::vector<IoReadReq> reqs(runs.size());
            for (size_t r = 0u; r < runs.size(); ++r) {
                reqs[r].file_index = runs[r].file_index;
                reqs[r].file_offset = runs[r].file_offset;
                reqs[r].nbytes = runs[r].nbytes;
                reqs[r].dst = coal_buf.data() + runs[r].buf_off;
            }
            if (!w_->ple.io.read_batch(reqs.data(), reqs.size(), err)) return false;
            stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats_.ple_ssd_reads += runs.size();

            for (size_t i = 0; i < sorted_pos.size(); ++i) {
                const uint32_t u_idx = sorted_uidx[i];
                const uint64_t gid = uniq_rows[u_idx];
                const uint32_t dst_idx = sorted_pos[i];
                const uint8_t* src = coal_buf.data() + uniq_buf_off[u_idx];
                std::memcpy(dst_fp8 + static_cast<size_t>(dst_idx) * S::kPleRowDim, src, S::kPleRowDim);
                if (i == 0 || sorted_uidx[i - 1] != u_idx) {
                    const uint32_t idx = ple_cache_layout_.index(gid);
                    ple_cache_tags_[idx] = gid;
                    std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
                }
            }
        } else {
            std::vector<uint8_t> tmp(uniq_rows.size() * S::kPleRowDim);
            // Submit in batches of up to 128 unique rows (matches IoUringStore queue_depth=128)
            for (size_t off = 0; off < uniq_rows.size(); off += 128u) {
                const size_t cnt = std::min<size_t>(128u, uniq_rows.size() - off);
                if (!w_->ple.fetch_rows(uniq_rows.data() + off, cnt, tmp.data() + off * S::kPleRowDim, err)) return false;
            }
            stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats_.ple_ssd_reads += uniq_rows.size();

            for (size_t i = 0; i < sorted_pos.size(); ++i) {
                const uint32_t u_idx = sorted_uidx[i];
                const uint64_t gid = uniq_rows[u_idx];
                const uint32_t dst_idx = sorted_pos[i];
                const uint8_t* src = tmp.data() + static_cast<size_t>(u_idx) * S::kPleRowDim;
                std::memcpy(dst_fp8 + static_cast<size_t>(dst_idx) * S::kPleRowDim, src, S::kPleRowDim);
                if (i == 0 || sorted_uidx[i - 1] != u_idx) {
                    const uint32_t idx = ple_cache_layout_.index(gid);
                    ple_cache_tags_[idx] = gid;
                    std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
                }
            }
        }
    }
    return true;
}

bool Qwen4Engine::fetch_ple_with_cache(const uint64_t row_ids[Qwen4A3BShape::kPleNumHeads],
                                       uint8_t* dst_2048,
                                       std::string& err) {
    using S = Qwen4A3BShape;
    uint64_t miss_rows[S::kPleNumHeads];
    uint32_t miss_heads[S::kPleNumHeads];
    uint32_t n_miss = 0;

    for (uint32_t h = 0; h < S::kPleNumHeads; ++h) {
        const uint64_t gid = row_ids[h];
        const uint32_t idx = ple_cache_layout_.index(gid);
        if (ple_cache_tags_[idx] == gid) {
            std::memcpy(dst_2048 + h * S::kPleRowDim, ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim,
                        S::kPleRowDim);
            ++stats_.ple_ram_hits;
        } else {
            miss_rows[n_miss] = gid;
            miss_heads[n_miss] = h;
            ++n_miss;
        }
    }

    if (n_miss > 0) {
        uint8_t tmp[S::kPleNumHeads * S::kPleRowDim];
        const auto t0 = std::chrono::steady_clock::now();
        if (!w_->ple.fetch_rows(miss_rows, n_miss, tmp, err)) return false;
        stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ple_ssd_reads += n_miss;

        for (uint32_t i = 0; i < n_miss; ++i) {
            const uint64_t gid = miss_rows[i];
            const uint32_t h = miss_heads[i];
            const uint8_t* src = tmp + i * S::kPleRowDim;
            std::memcpy(dst_2048 + h * S::kPleRowDim, src, S::kPleRowDim);
            const uint32_t idx = ple_cache_layout_.index(gid);
            ple_cache_tags_[idx] = gid;
            std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
        }
    }
    return true;
}


}  // namespace extensa::models::qwen4_moe
