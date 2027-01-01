#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace extensa::models::qwen4_moe {

struct Qwen4Engine::KvGrowth {
    uint32_t expert_floor;
    uint32_t adaptive_host_cap;
    bool allow_spill_unwritten;
    bool fast_restore;
    uint64_t deferred_nvme_bytes{0};
};

void Qwen4Engine::trim_host_kv_pool(uint32_t keep_pages) {
    while (free_host_kv_pool_.size() > keep_pages) {
        if (free_host_kv_pool_.back().first) {
            cuda_free_pinned_small(free_host_kv_pool_.back().first);
        }
        free_host_kv_pool_.pop_back();
    }
}

uint32_t Qwen4Engine::estimate_active_slots_after_kv(uint32_t needed_tokens) const {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint32_t needed_pages = std::max<uint32_t>(1u, (needed_tokens + KV::kPageTokens - 1u) / KV::kPageTokens);
    uint32_t active = active_expert_slots_;
    if (needed_pages <= seq_.allocated_kv_pages || shared_.w == nullptr || shared_.w->expert_cache_vram.base() == nullptr) return active;
    if (kv_carve_blocked()) return active;  // Elastic Tail Pool borrowed: growth goes to host pages
    const uint32_t slots_per_page = kv_slots_per_page();
    // Same floor as ensure_kv_pages: hostless all-VRAM never carves into the resident experts + prefill reserve.
    const uint32_t expert_floor =
        (shared_.w->pinned_experts.host_base() == nullptr && shared_.w->expert_cache_slots >= S::kTotalExperts)
            ? std::min<uint32_t>(shared_.w->expert_cache_slots, S::kTotalExperts + all_vram_prefill_reserve_slots())
            : 0u;
    uint32_t vram_pages = seq_.vram_kv_pages;
    for (uint32_t p = seq_.allocated_kv_pages; p < needed_pages; ++p) {
        if (vram_pages < vram_kv_page_cap_ && active >= std::max<uint32_t>(16u, expert_floor) + slots_per_page) {
            active -= slots_per_page;
            ++vram_pages;
        }
    }
    return active;
}

bool Qwen4Engine::drain_kv_growth_transfers(std::string& err) {
    // Drain any in-flight overlapped state commit & LRFU promotions before mutating KV pages or tail expert slots!
    if (!sync_commit_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(dev_.copy_stream, err)) return false;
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
    return true;
}

uint8_t* Qwen4Engine::carve_kv_expert_slots(uint32_t slots) {
    const uint32_t new_active = active_expert_slots_ - slots;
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
    return shared_.w->expert_cache_vram.base() + static_cast<uint64_t>(new_active) * shared_.w->expert_layout.slot_bytes;
}

bool Qwen4Engine::grow_kv_index_scores(uint32_t needed_pages, uint32_t expert_floor, std::string& err) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const auto* cache_base = shared_.w->expert_cache_vram.base();
    // Phase 13A: Lazy d_idx_scores_ growth ONLY when live context crosses static 128K cap (0 small-job VRAM tax!).
    const uint64_t needed_score_blocks =
        static_cast<uint64_t>(needed_pages) * (KV::kPageTokens / S::kIdxCompressRatio) + 1024u;
    if (needed_score_blocks > d_idx_scores_cap_blocks_) {
        if (!cuda_stream_sync(dev_.stream, err)) return false;
        const uint64_t full_blocks =
            static_cast<uint64_t>(seq_.max_kv_pages) * (KV::kPageTokens / S::kIdxCompressRatio) + 1024u;
        const uint64_t need_bytes =
            align_up(static_cast<uint64_t>(kMaxLogitsRows) * full_blocks * sizeof(float), 256);
        const uint64_t slot_bytes = (shared_.w != nullptr) ? shared_.w->expert_layout.slot_bytes : S::kExpertSlotBytes;
        const uint32_t need_slots =
            static_cast<uint32_t>((need_bytes + slot_bytes - 1ull) / slot_bytes);
        const uint32_t min_keep = std::max<uint32_t>((shared_.w->expert_cache_slots >= 2600u) ? 2400u : 64u, expert_floor);
        if (cache_base != nullptr && !kv_carve_blocked() && active_expert_slots_ >= min_keep + need_slots) {
            d_idx_scores_ = reinterpret_cast<float*>(carve_kv_expert_slots(need_slots));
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
    return true;
}

// Demand-paged compact VRAM pooled-indexer page allocator (1 slot -> 5 x 0.32 MiB FP8 idx pages!).
// Only carves VRAM when a cold KV page spills past vram_kv_page_cap_, keeping 100% of indexer scans in GDDR7!
uint8_t* Qwen4Engine::alloc_kv_index_page(uint32_t expert_floor) {
    const uint32_t idx_slots_per_chunk = kv_idx_slots_per_chunk();
    const uint32_t idx_pages_per_chunk = kv_idx_pages_per_chunk();
    const uint64_t idx_page_bytes = kv_idx_page_bytes();
    const auto* cache_base = shared_.w->expert_cache_vram.base();
    if (!free_idx_vram_pool_.empty()) {
        uint8_t* ptr = free_idx_vram_pool_.back();
        free_idx_vram_pool_.pop_back();
        return ptr;
    }
    const uint32_t min_keep = std::max<uint32_t>((shared_.w->expert_cache_slots >= 2600u) ? 2400u : 64u, expert_floor);
    if (cache_base == nullptr || kv_carve_blocked() || active_expert_slots_ < min_keep + idx_slots_per_chunk) return nullptr;
    uint8_t* chunk_base = carve_kv_expert_slots(idx_slots_per_chunk);
    for (uint32_t k = idx_pages_per_chunk - 1u; k >= 1u; --k) {
        free_idx_vram_pool_.push_back(chunk_base + static_cast<uint64_t>(k) * idx_page_bytes);
    }
    return chunk_base;
}

bool Qwen4Engine::prepare_kv_spill(const KvGrowth& growth, std::string& err) {
    if (!growth.fast_restore && !cuda_stream_sync(dev_.stream, err)) return false;
    if (!open_nvme_spill_file(err)) return false;
    if ((nvme_next_slot_ & 15u) != 0u || nvme_spill_dir_.empty()) return true;
    uint64_t avail_disk = 0;
    const uint64_t need_bytes = kNvmeKvSpillMinFreeDiskBytes + kv_page_bytes() + growth.deferred_nvme_bytes;
    if (query_free_disk_bytes_for_path(nvme_spill_dir_, avail_disk) && avail_disk < need_bytes) {
        err = "insufficient free disk space for NVMe cold-KV spill (< 4 GiB headroom in " + nvme_spill_dir_ + ")";
        return false;
    }
    return true;
}

// Adaptive lock-page budget (Windows WDDM): cudaHostAlloc and cudaHostRegister share a
// ~total_RAM/2 lock-page quota, so an expert arena pinned to ~14.5 GiB leaves too little room
// for long-context KV host pages (causing cudaHostAlloc OOM -> HTTP 500 on 150K-400K prefills).
// Size expert pin retention and host KV page budget jointly for THIS prefill's size.
uint32_t Qwen4Engine::adaptive_kv_host_cap([[maybe_unused]] uint32_t needed_tokens) {
    uint32_t adaptive_host_kv_cap = UINT32_MAX;
#if defined(_WIN32)
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    if (host_kv_page_cap_ == UINT32_MAX && nvme_spill_enabled_ && shared_.w != nullptr &&
        !shared_.w->pinned_experts.is_file_backed() && shared_.w->pinned_experts.pinned_bytes() > 0) {
        auto& arena = shared_.w->pinned_experts;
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
            needed_tokens, KV::kPageTokens, page_bytes, vram_kv_page_cap_, seq_.host_kv_pages,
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
    return adaptive_host_kv_cap;
}

bool Qwen4Engine::spill_host_kv_page(int32_t host_victim, KvGrowth& growth,
                                    void*& host_p, uint8_t*& host_dev_p, std::string& err) {
    using S = Qwen4A3BShape;
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const uint64_t idx_page_bytes = kv_idx_page_bytes();
    if (!prepare_kv_spill(growth, err)) return false;
    auto& vm = seq_.kv_pages[static_cast<size_t>(host_victim)];
    // Guarantee qsa_indexer NEVER touches kv.pages[host_victim] after NVMe spill!
    if (vm.idx_vram_ptr == nullptr && vm.idx_host_ptr == nullptr) {
        void* idx_hp = nullptr;
        void* idx_dp = nullptr;
        if (!alloc_kv_pinned_mapped(idx_hp, idx_dp, idx_page_bytes, err)) return false;
        if (!growth.fast_restore) {
            const auto* h_src = static_cast<const uint8_t*>(vm.host_ptr);
            auto* idx_dst = static_cast<uint8_t*>(idx_hp);
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                std::memcpy(idx_dst + static_cast<size_t>(ql) * idx_layer_stride,
                            h_src + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                            static_cast<size_t>(idx_layer_stride));
            }
        }
        vm.idx_host_ptr = idx_hp;
        seq_.h_idx_page_ptrs[host_victim] = static_cast<uint8_t*>(idx_dp);
    }
    const uint32_t slot = nvme_next_slot_;
    // growth.fast_restore: slot bytes are unwritten placeholder content and restore will overwrite
    // this exact slot with real snapshot data right after -> skip garbage write, but account
    // for the deferred disk footprint in headroom checks.
    if (!growth.fast_restore) {
        if (!write_nvme_spill_bytes(static_cast<uint64_t>(slot) * page_bytes, vm.host_ptr, page_bytes, err)) {
            return false;
        }
    } else {
        growth.deferred_nvme_bytes += page_bytes;
    }
    ++nvme_next_slot_;
    host_p = vm.host_ptr;
    host_dev_p = vm.dev_ptr;
    vm.host_ptr = nullptr;
    vm.dev_ptr = nullptr;
    vm.nvme_slot = static_cast<int32_t>(slot);
    seq_.h_kv_page_ptrs[host_victim] = nullptr;
    if (seq_.host_kv_pages > 0u) --seq_.host_kv_pages;
    ++seq_.nvme_spilled_pages;
    nvme_page_mask_[static_cast<uint32_t>(host_victim) >> 6] |=
        (1ull << (static_cast<uint32_t>(host_victim) & 63u));
    ++stats_.nvme_kv_page_spills;
    return true;
}

bool Qwen4Engine::spill_vram_kv_page(uint32_t p, int32_t cold, KvGrowth& growth, std::string& err) {
    using S = Qwen4A3BShape;
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const uint64_t idx_page_bytes = kv_idx_page_bytes();
    if (!prepare_kv_spill(growth, err)) return false;
    uint8_t* idx_vp = alloc_kv_index_page(growth.expert_floor);
    void* idx_hp = nullptr;
    uint8_t* idx_dev_p = idx_vp;
    auto rollback_idx_vp = [&]() {
        if (idx_vp != nullptr) free_idx_vram_pool_.push_back(idx_vp);
        if (idx_hp != nullptr) cuda_free_pinned_small(idx_hp);
    };
    if (idx_vp != nullptr) {
        if (!growth.fast_restore) {
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                const uint8_t* src_idx = seq_.kv_pages[cold].dev_ptr +
                                         static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * idx_layer_stride;
                if (!cuda_copy_d2d_async(dst_idx, src_idx, idx_layer_stride, dev_.stream, err)) {
                    rollback_idx_vp();
                    return false;
                }
            }
        }
    } else {
        void* idx_dp = nullptr;
        if (!alloc_kv_pinned_mapped(idx_hp, idx_dp, idx_page_bytes, err)) return false;
        idx_dev_p = static_cast<uint8_t*>(idx_dp);
        if (!growth.fast_restore) {
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                const uint8_t* src_idx = seq_.kv_pages[cold].dev_ptr +
                                         static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                uint8_t* dst_idx = static_cast<uint8_t*>(idx_hp) + static_cast<size_t>(ql) * idx_layer_stride;
                if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, dev_.stream, err)) {
                    rollback_idx_vp();
                    return false;
                }
            }
        }
    }
    const uint32_t slot = nvme_next_slot_;
    if (!growth.fast_restore) {
        if (h_nvme_spill_bounce_.size() < page_bytes) {
            h_nvme_spill_bounce_.resize(static_cast<size_t>(page_bytes));
        }
        if (!cuda_copy_d2h_async(h_nvme_spill_bounce_.data(), seq_.kv_pages[cold].dev_ptr, page_bytes, dev_.stream, err) ||
            !cuda_stream_sync(dev_.stream, err)) {
            rollback_idx_vp();
            return false;
        }
        if (!write_nvme_spill_bytes(static_cast<uint64_t>(slot) * page_bytes,
                                    h_nvme_spill_bounce_.data(), page_bytes, err)) {
            rollback_idx_vp();
            return false;
        }
    } else {
        growth.deferred_nvme_bytes += page_bytes;
    }
    ++nvme_next_slot_;
    uint8_t* reused_vram = seq_.kv_pages[cold].dev_ptr;
    const uint32_t reused_slab = seq_.kv_pages[cold].vram_slab;
    seq_.kv_pages[cold] = KvPageMeta{false, 0u, nullptr, nullptr, idx_vp, idx_hp, static_cast<int32_t>(slot)};
    seq_.h_kv_page_ptrs[cold] = nullptr;
    seq_.h_idx_page_ptrs[cold] = idx_dev_p;
    ++seq_.nvme_spilled_pages;
    nvme_page_mask_[static_cast<uint32_t>(cold) >> 6] |=
        (1ull << (static_cast<uint32_t>(cold) & 63u));
    ++stats_.nvme_kv_page_spills;
    seq_.kv_pages[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr, nullptr, -1};
    seq_.h_kv_page_ptrs[p] = reused_vram;
    seq_.h_idx_page_ptrs[p] = nullptr;
    return true;
}

Qwen4Engine::KvSpillOutcome Qwen4Engine::spill_kv_page(uint32_t p, int32_t cold, uint32_t start_idx,
                                                       KvGrowth& growth, void*& host_p,
                                                       uint8_t*& host_dev_p, std::string& err) {
    using KV = kernels::QsaKvView;
    if (!nvme_spill_enabled_) return KvSpillOutcome::None;
    // Defense-in-depth: NEVER spill any page >= write_start_page (max(pos_, 0) / 1024) to NVMe during
    // live prefill/decode, because upcoming qsa_prep_qkv_rope_* kernels will write directly into
    // d_kv_page_ptrs_[write_start_page .. needed_pages - 1]!
    // Only checkpoint restore (allow_spill_unwritten=true) may pre-assign NVMe slots to unwritten pages.
    const uint32_t write_start_page =
        static_cast<uint32_t>(std::max<int32_t>(seq_.pos, 0)) / KV::kPageTokens;
    const uint32_t spill_limit =
        growth.allow_spill_unwritten ? seq_.allocated_kv_pages : std::min<uint32_t>(seq_.allocated_kv_pages, write_start_page);

    // Find the oldest immutable host-resident page (< spill_limit) to spill to NVMe and reuse its pinned host buffer!
    int32_t host_victim = -1;
    auto find_host_victim = [&](uint32_t lo, uint32_t hi) -> int32_t {
        for (uint32_t i = lo; i < hi; ++i) {
            if (!seq_.kv_pages[i].in_vram && seq_.kv_pages[i].host_ptr != nullptr && seq_.kv_pages[i].nvme_slot < 0) {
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
        return spill_host_kv_page(host_victim, growth, host_p, host_dev_p, err)
                   ? KvSpillOutcome::ReusedHost : KvSpillOutcome::Failed;
    }
    if (cold >= 0 && static_cast<uint32_t>(cold) < spill_limit) {
        return spill_vram_kv_page(p, cold, growth, err)
                   ? KvSpillOutcome::DirectVramToNvme : KvSpillOutcome::Failed;
    }
    return KvSpillOutcome::None;
}

bool Qwen4Engine::place_kv_page_in_host(uint32_t p, int32_t cold, void* host_p, uint8_t* host_dev_p,
                                       const KvGrowth& growth, std::string& err) {
    using S = Qwen4A3BShape;
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    EXTENSA_ASSERT(host_p != nullptr && host_dev_p != nullptr);
    if (cold >= 0) {
        if (!growth.fast_restore && !cuda_stream_sync(dev_.stream, err)) {
            free_host_kv_pool_.emplace_back(host_p, host_dev_p);
            return false;
        }
        uint8_t* idx_vp = alloc_kv_index_page(growth.expert_floor);
        if (idx_vp != nullptr && !growth.fast_restore) {
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                const uint8_t* src_idx = seq_.kv_pages[cold].dev_ptr +
                                         static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * idx_layer_stride;
                if (!cuda_copy_d2d_async(dst_idx, src_idx, idx_layer_stride, dev_.stream, err)) {
                    free_idx_vram_pool_.push_back(idx_vp);
                    free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                    return false;
                }
            }
        }
        if (!growth.fast_restore &&
            (!cuda_copy_d2h_async(host_p, seq_.kv_pages[cold].dev_ptr, page_bytes, dev_.stream, err) ||
             !cuda_stream_sync(dev_.stream, err))) {
            if (idx_vp != nullptr) free_idx_vram_pool_.push_back(idx_vp);
            free_host_kv_pool_.emplace_back(host_p, host_dev_p);
            return false;
        }
        uint8_t* reused_vram = seq_.kv_pages[cold].dev_ptr;
        const uint32_t reused_slab = seq_.kv_pages[cold].vram_slab;
        seq_.kv_pages[cold] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp, nullptr, -1};
        ++seq_.host_kv_pages;
        seq_.h_kv_page_ptrs[cold] = host_dev_p;
        seq_.h_idx_page_ptrs[cold] = idx_vp;
        seq_.kv_pages[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr, nullptr, -1};
        seq_.h_kv_page_ptrs[p] = reused_vram;
        seq_.h_idx_page_ptrs[p] = nullptr;
    } else {
        uint8_t* idx_vp = alloc_kv_index_page(growth.expert_floor);
        seq_.kv_pages[p] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp, nullptr, -1};
        ++seq_.host_kv_pages;
        seq_.h_kv_page_ptrs[p] = host_dev_p;
        seq_.h_idx_page_ptrs[p] = idx_vp;
    }
    return true;
}

bool Qwen4Engine::grow_kv_page(KvGrowth& growth, std::string& err) {
    const uint32_t p = seq_.allocated_kv_pages;
    const uint32_t slots_per_page = kv_slots_per_page();
    const uint64_t page_bytes = kv_page_bytes();
    // While Elastic Tail Pool slots are borrowed, a carve would land BELOW the borrowed block and be handed
    // back to the expert cache on restore (live KV overwritten by promotions): place the page on host instead.
    if (shared_.w->expert_cache_vram.base() != nullptr && seq_.vram_kv_pages < vram_kv_page_cap_ &&
        !kv_carve_blocked() &&
        active_expert_slots_ >= std::max<uint32_t>(16u, growth.expert_floor) + slots_per_page) {
        uint8_t* dev_p = carve_kv_expert_slots(slots_per_page);
        seq_.kv_pages[p] = KvPageMeta{true, seq_.vram_kv_pages, nullptr, dev_p, nullptr, nullptr, -1};
        ++seq_.vram_kv_pages;
        seq_.h_kv_page_ptrs[p] = dev_p;
        seq_.h_idx_page_ptrs[p] = nullptr;
        return true;
    }

    // Sliding hot VRAM KV window: spill the oldest non-sink VRAM page (preserving pages 0..1 = first 2K
    // attention sinks + most recent tokens in GDDR7!) to GPU-mapped pinned host RAM and reuse its VRAM slab,
    // while keeping its ~0.32 MiB compressed FP8 pooled QSA indexer keys resident in GDDR7 VRAM!
    int32_t cold = -1;
    const uint32_t start_idx = (vram_kv_page_cap_ > 2u) ? 2u : 0u;
    for (uint32_t i = start_idx; i < seq_.allocated_kv_pages; ++i) {
        if (seq_.kv_pages[i].in_vram) {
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
        seq_.host_kv_pages, host_kv_page_cap_, mem_avail, page_bytes,
        nvme_spill_enabled_, kNvmeKvSpillMinFreeRamBytes);
    if (!want_nvme_spill && growth.adaptive_host_cap != UINT32_MAX &&
        seq_.host_kv_pages >= growth.adaptive_host_cap) {
        want_nvme_spill = true;
    }

    void* host_p = nullptr;
    uint8_t* host_dev_p = nullptr;
    bool placed_direct_to_nvme = false;

    if (want_nvme_spill) {
        const KvSpillOutcome sp = spill_kv_page(p, cold, start_idx, growth, host_p, host_dev_p, err);
        if (sp == KvSpillOutcome::Failed) return false;
        if (sp == KvSpillOutcome::DirectVramToNvme) placed_direct_to_nvme = true;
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
                const KvSpillOutcome fb = spill_kv_page(p, cold, start_idx, growth, host_p, host_dev_p, err);
                if (fb == KvSpillOutcome::DirectVramToNvme) {
                    placed_direct_to_nvme = true;
                } else if (fb != KvSpillOutcome::ReusedHost) {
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
    return placed_direct_to_nvme || place_kv_page_in_host(p, cold, host_p, host_dev_p, growth, err);
}

bool Qwen4Engine::ensure_kv_pages(uint32_t needed_tokens,
                                  std::string& err,
                                  bool allow_spill_unwritten,
                                  bool for_full_restore) {
    // Full-restore fast path: ONLY valid when starting from an empty page table right after release_kv_pages,
    // when the restore caller immediately overwrites every allocated page 0..needed_pages-1 and its indexer
    // slices before any kernel reads them. Incremental callers (including tests with allow_spill_unwritten=true)
    // keep full eviction copies so existing page contents are never discarded.
    EXTENSA_ASSERT(!for_full_restore || seq_.allocated_kv_pages == 0u);
    const bool fast_ensure = for_full_restore && allow_spill_unwritten && (seq_.allocated_kv_pages == 0u);
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint32_t needed_pages = std::max<uint32_t>(1u, (needed_tokens + KV::kPageTokens - 1u) / KV::kPageTokens);
    if (needed_pages <= seq_.allocated_kv_pages) return true;
    if (needed_pages > seq_.max_kv_pages) {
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
            if (!cuda_stream_sync(self->dev_.stream, sync_err)) {
                std::fprintf(stderr, "[extensa] warning: stream sync before graph invalidation failed: %s\n",
                             sync_err.c_str());
            }
            self->dev_.decode_graphs.invalidate_graphs();
        }
    } kv_graph_guard{this, active_expert_slots_, d_idx_scores_};

    if (!drain_kv_growth_transfers(err)) return false;

    // Host arena released (24 GB+ all-VRAM): never carve KV / idx_scores / idx pages out of the 10,240 resident
    // experts OR the prefill scratch reserve above them (otherwise prefill silently degrades to 16-token chunks).
    const uint32_t expert_floor =
        (shared_.w != nullptr && shared_.w->pinned_experts.host_base() == nullptr &&
         shared_.w->expert_cache_slots >= S::kTotalExperts)
            ? std::min<uint32_t>(shared_.w->expert_cache_slots, S::kTotalExperts + all_vram_prefill_reserve_slots())
            : 0u;

    if (!grow_kv_index_scores(needed_pages, expert_floor, err)) return false;

    // Ensure device page pointer tables stay synchronized even if a later iteration fails mid-loop.
    bool ptrs_dirty = false;
    auto sync_ptrs_best_effort = [&]() {
        if (!ptrs_dirty || seq_.allocated_kv_pages == 0u) return;
        std::string ignore_err;
        (void) cuda_copy_h2d_async(seq_.d_idx_page_ptrs, seq_.h_idx_page_ptrs,
                                   static_cast<uint64_t>(seq_.allocated_kv_pages) * sizeof(uint8_t*), dev_.stream, ignore_err);
        (void) cuda_copy_h2d_async(seq_.d_kv_page_ptrs, seq_.h_kv_page_ptrs,
                                   static_cast<uint64_t>(seq_.allocated_kv_pages) * sizeof(uint8_t*), dev_.stream, ignore_err);
        ptrs_dirty = false;
    };
    struct PtrSyncGuard {
        decltype(sync_ptrs_best_effort)& fn;
        ~PtrSyncGuard() { fn(); }
    } ptr_sync_guard{sync_ptrs_best_effort};

    KvGrowth growth{expert_floor, adaptive_kv_host_cap(needed_tokens), allow_spill_unwritten, fast_ensure};
    while (seq_.allocated_kv_pages < needed_pages) {
        if (!grow_kv_page(growth, err)) return false;
        ++seq_.allocated_kv_pages;
        ptrs_dirty = true;
    }

    ptrs_dirty = false;
    if (!cuda_copy_h2d_async(seq_.d_idx_page_ptrs, seq_.h_idx_page_ptrs,
                             static_cast<uint64_t>(seq_.allocated_kv_pages) * sizeof(uint8_t*), dev_.stream, err)) {
        return false;
    }
    if (!cuda_copy_h2d_async(seq_.d_kv_page_ptrs, seq_.h_kv_page_ptrs,
                             static_cast<uint64_t>(seq_.allocated_kv_pages) * sizeof(uint8_t*), dev_.stream, err)) {
        return false;
    }
    return cuda_stream_sync(dev_.stream, err);
}

bool Qwen4Engine::release_kv_pages(std::string& err, bool reclaim_host_pool) {
    const bool has_work = (seq_.allocated_kv_pages > 0u) || (seq_.nvme_spilled_pages > 0u) ||
                          (d_idx_scores_ != d_idx_scores_static_) ||
                          (reclaim_host_pool && (!free_host_kv_pool_.empty() || !nvme_stage_chunks_.empty()));
    if (!has_work) return true;
    if (!sync_commit_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(dev_.stream, err)) return false;
    // Captured decode/verify graphs bake in d_idx_scores_ and the expert-slot residency; both are about to be reset.
    if (d_idx_scores_ != d_idx_scores_static_ || (shared_.w != nullptr && active_expert_slots_ != shared_.w->expert_cache_slots)) {
        dev_.decode_graphs.invalidate_graphs();
    }
    for (uint32_t i = 0; i < seq_.allocated_kv_pages; ++i) {
        if (seq_.kv_pages[i].host_ptr) {
            if (reclaim_host_pool) {
                cuda_free_pinned_small(seq_.kv_pages[i].host_ptr);
            } else {
                free_host_kv_pool_.emplace_back(seq_.kv_pages[i].host_ptr, seq_.kv_pages[i].dev_ptr);
            }
        }
        if (seq_.kv_pages[i].idx_host_ptr) {
            cuda_free_pinned_small(seq_.kv_pages[i].idx_host_ptr);
        }
        seq_.kv_pages[i] = KvPageMeta{};
        seq_.h_kv_page_ptrs[i] = nullptr;
        seq_.h_idx_page_ptrs[i] = nullptr;
    }
    free_idx_vram_pool_.clear();
    nvme_page_mask_.fill(0ull);
    seq_.nvme_spilled_pages = 0;
    nvme_next_slot_ = 0;
    seq_.host_kv_pages = 0;
    seq_.allocated_kv_pages = 0;
    seq_.vram_kv_pages = 0;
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
    // Borrowed Elastic Tail Pool slots sit at [active_expert_slots_, ...): nothing was carved below them, so
    // keep the watermark; restore_elastic_tail_pool() returns everything once the extra slots are idle.
    if (shared_.w != nullptr && !kv_carve_blocked()) {
        active_expert_slots_ = shared_.w->expert_cache_slots;
    }
    device_expert_map_dirty_ = true;
    heap_rebuild();
    return true;
}

}  // namespace extensa::models::qwen4_moe
