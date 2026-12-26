// Module: Qwen4Engine high-level prefill entry points, prefix-cache lookup/reuse, and multimodal vision prefill.
// Siblings: engine_prefill.cpp (GPU/hybrid prefill loop); shared header: engine_internal.hpp.
// Entry points: read_prefill_max_batch_env, Qwen4Engine::{forward_batch,begin_prefix_lookup,prefill_cached,
//   encode_images,forward_multimodal_batch,prefill_multimodal_cached}.
// Targets: host orchestration (text & multimodal prefill; NPU vision gated by ENABLE_EXPERIMENTAL_NPU_VISION).

#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"

#include <future>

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
#include <thread>
#include <utility>

#include "engine_internal.hpp"

namespace extensa::models::qwen4_moe {

namespace {

uint32_t read_prefill_max_batch_env() {
    if (const char* env_mb = std::getenv("EXTENSA_MAX_PREFILL_BATCH"); env_mb && env_mb[0] != '\0') {
        const int v = std::atoi(env_mb);
        if (v >= 256) {
            return std::min<uint32_t>(static_cast<uint32_t>(v), PrefillMegaBatchPlan::kHardMaxBatch);
        }
    }
    return PrefillMegaBatchPlan::kHardMaxBatch;
}

}  // namespace

bool Qwen4Engine::forward_batch(const int32_t* token_ids,
                                uint32_t count,
                                bool compute_last_logits,
                                std::string& err,
                                CancelCheck cancel,
                                bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    auto check_cancelled = [&]() -> bool {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return true;
        }
        return false;
    };
    if (check_cancelled()) return false;
    if (static_cast<uint64_t>(pos_) + count > static_cast<uint64_t>(max_ctx_)) {
        err = "KV cache context limit (" + std::to_string(max_ctx_) + ") exceeded";
        return false;
    }

    // Auto-select full 248K draft vocab for non-ASCII / multilingual prompts, 40960 + dynamic 1024-token supplement otherwise!
    if (drafter_) {
        uint32_t high_toks = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (token_ids[i] >= 81920 && token_ids[i] < 248044) ++high_toks;
        }
        if (const char* env_v = std::getenv("EXTENSA_DRAFT_VOCAB")) {
            const int v = std::atoi(env_v);
            if (v >= 0 && v <= 248320) drafter_->set_draft_vocab_limit(static_cast<uint32_t>(v));
        } else if (high_toks >= 48u && high_toks * 10u >= count) {
            drafter_->set_draft_vocab_limit(0u);  // full 248K for genuinely non-ASCII / multilingual prompts
        } else if (pos_ == 0) {
            drafter_->set_draft_vocab_limit(DFlash2Drafter::kDefaultDraftVocabLimit);
        }
        drafter_->add_supplement_tokens(token_ids, count);
    }

    // Layerwise PCIe streaming GPU prefill for prompts >= 96 tokens (1,000-2,500+ tok/s vs ~220 tok/s!)
    constexpr uint32_t gpu_prefill_min = 96u;
    const bool all_vram_prefill_ok =
        (w_->pinned_experts.host_base() == nullptr &&
         active_expert_slots_ > Qwen4A3BShape::kTotalExperts &&
         free_slot_cursor_ >= Qwen4A3BShape::kTotalExperts);
    if (count >= gpu_prefill_min && (w_->pinned_experts.host_base() != nullptr || all_vram_prefill_ok) && active_expert_slots_ >= 320u) {
        // Phase 13B: Allocate KV pages per chunk inside forward_prefill_gpu() / forward_chunk() rather than
        // upfront for all `count` tokens so 512K-1M prefills never trigger NVMe spill on empty future pages!
        const uint32_t max_mega_cap = read_prefill_max_batch_env();
        const float env_cpu_share = read_prefill_cpu_share_env();
        const bool pinned_fp4_tc = !blas_.is_sm61() && w_->pinned_experts.is_pinned() && ops::prefill_fp4_tc_enabled();
        const uint32_t nt = drafter_ ? static_cast<uint32_t>(drafter_->config().target_layer_ids.size()) : 0u;
        const uint32_t dwin = drafter_ ? drafter_->config().sliding_window : 0u;
        uint32_t off = 0;
        while (off < count) {
            if (check_cancelled()) {
                std::string ferr;
                (void) flush_deferred_borrowed_slots(ferr);
                return false;
            }
            const uint32_t rem = count - off;
            const bool hybrid_cpu = (env_cpu_share != 0.0f) && (cpu_pool_.num_threads() > 0u) &&
                                    !(env_cpu_share < 0.0f && pinned_fp4_tc && rem >= 1024u);
            const PrefillMegaBatchPlan plan = compute_prefill_megabatch_plan(
                rem, prefill_plan_slots(active_expert_slots_, w_->pinned_experts.host_base() == nullptr),
                static_cast<uint32_t>(pos_), w_->config.indexer_budget,
                dwin, nt, hybrid_cpu, max_mega_cap, blas_.is_sm61(), w_->expert_layout.slot_bytes,
                w_->pinned_experts.host_base() == nullptr);
            const uint32_t chunk = (plan.mega_batch >= gpu_prefill_min) ? plan.mega_batch : rem;
            const bool is_last = (off + chunk == count);
            const bool next_uses_gpu_pf = (!is_last && (rem - chunk) >= gpu_prefill_min);
            if (plan.mega_batch >= gpu_prefill_min && chunk >= gpu_prefill_min) {
                if (!forward_prefill_gpu(token_ids + off, chunk, is_last && compute_last_logits, err,
                                         cancel, out_cancelled, nullptr, nullptr, 0u, nullptr,
                                         /*defer_restore=*/next_uses_gpu_pf)) {
                    return false;
                }
            } else {
                warn_chunked_prefill_fallback_once(active_expert_slots_, chunk);
                // forward_chunk reuses the expert slots a deferred GPU sub-batch left as scratch: restore them first.
                if (!flush_deferred_borrowed_slots(err)) return false;
                uint32_t sub = 0;
                while (sub < chunk) {
                    if (check_cancelled()) return false;
                    const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, chunk - sub);
                    if (!forward_chunk(token_ids + off + sub, c, is_last && (sub + c == chunk) && compute_last_logits, err))
                        return false;
                    sub += c;
                }
            }
            off += chunk;
        }
        return true;
    }

    if (count >= gpu_prefill_min && w_->pinned_experts.host_base() == nullptr && w_->expert_cache_slots > 0u) {
        warn_chunked_prefill_fallback_once(active_expert_slots_, count);
    }
    if (!flush_deferred_borrowed_slots(err)) return false;  // no-op unless a GPU prefill left a deferred tail
    uint32_t off = 0;
    while (off < count) {
        if (check_cancelled()) return false;
        const uint32_t chunk = std::min<uint32_t>(kMaxDecodeChunk, count - off);
        const bool is_last = (off + chunk == count);
        if (!forward_chunk(token_ids + off, chunk, is_last && compute_last_logits, err)) return false;
        off += chunk;
    }
    return true;
}

void Qwen4Engine::begin_prefix_lookup(const std::vector<int32_t>& ids, uint32_t hint) {
    if (ids.size() > 8192) {
        live_lcp_ = history_tokens_.empty() ? -1 : static_cast<int32_t>(
            std::mismatch(ids.begin(), ids.end(), history_tokens_.begin(), history_tokens_.end()).first - ids.begin());
        radix_lcp_ = radix_cache_.common_prefix(ids);
    }
    if (hint >= 8 && hint < ids.size()) {
        const std::vector<int32_t> head(ids.begin(), ids.begin() + hint);
        const uint64_t protect_cap = RadixPrefixCache::protect_cap_for(checkpoint_ram_cap_for(query_host_mem_info()));
        radix_cache_.protect(RadixPrefixCache::Role::System, radix_cache_.find_exact(head), protect_cap);
    }
}

bool Qwen4Engine::prefill_cached(const std::vector<int32_t>& prompt_ids,
                                 uint32_t& out_cached_tokens,
                                 std::string& err,
                                 uint32_t sys_prefix_hint,
                                 const std::vector<uint32_t>& extra_ckpt_hints,
                                 CancelCheck cancel,
                                 bool* out_cancelled) {
    prompt_undo_.reset();
    out_cached_tokens = 0;
    if (out_cancelled) *out_cancelled = false;
    if (prompt_ids.empty()) {
        err = "empty prompt";
        return false;
    }
    if (cancel.is_cancelled()) {
        if (out_cancelled) *out_cancelled = true;
        err = "cancelled";
        return false;
    }

    begin_prefix_lookup(prompt_ids, sys_prefix_hint);
    using Role = RadixPrefixCache::Role;
    auto save_prompt = [&]() { return save_checkpoint_entry(err, false, nullptr, Role::Prompt); };
    const bool use_logit_cache = prefix_logit_cache_enabled();

    // Build sorted unique intermediate checkpoint boundaries (system prompt + multi-turn boundaries)
    std::vector<uint32_t> ckpt_bounds;
    if (sys_prefix_hint >= 8u && sys_prefix_hint < prompt_ids.size()) {
        ckpt_bounds.push_back(sys_prefix_hint);
    }
    for (uint32_t h : extra_ckpt_hints) {
        if (h >= 32u && h < prompt_ids.size()) ckpt_bounds.push_back(h);
    }
    std::sort(ckpt_bounds.begin(), ckpt_bounds.end());
    ckpt_bounds.erase(std::unique(ckpt_bounds.begin(), ckpt_bounds.end()), ckpt_bounds.end());

    auto upload_cached_logits = [&](const float* logits_host) -> bool {
        const size_t vocab = Qwen4A3BShape::kVocabSize;
        const size_t nbytes = vocab * sizeof(float);
        if (h_logits_.size() != vocab) h_logits_.resize(vocab);
        std::memcpy(h_logits_.data(), logits_host, nbytes);
        if (!cuda_copy_h2d_async(d_logits_, logits_host, nbytes, stream_, err)) return false;
        return cuda_stream_sync(stream_, err);
    };

    auto capture_boundary_logits = [&]() -> bool {
        if (!use_logit_cache || has_multimodal_history_ || prompt_ids.size() < 16u || d_logits_ == nullptr) {
            return true;
        }
        const size_t vocab = Qwen4A3BShape::kVocabSize;
        if (h_logits_.size() != vocab) h_logits_.resize(vocab);
        if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_, vocab * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        prefix_logit_cache_.store(prompt_ids, h_logits_.data(), vocab);
        if (disk_cache_.enabled() && !disk_cache_.is_lazy_write_mode() &&
            !disk_cache_dir_.empty() && prompt_ids.size() >= disk_cache_.min_persist_tokens()) {
            std::string lerr;
            if (!prefix_logit_cache_.save_to_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                  prompt_ids, h_logits_.data(), vocab, lerr,
                                                  disk_cache_kv_mode_)) {
                std::fprintf(stderr, "[extensa] prefix-cache logit sidecar save warning: %s\n", lerr.c_str());
            }
        }
        return true;
    };

    auto prefill_tail_with_checkpoints = [&](size_t start_off) -> bool {
        // Compact multi-turn boundaries to <= 1 intermediate split
        // (<= 2 contiguous forward_batch calls total!) so cold multi-turn prompts never re-stream 13 GB per turn.
        auto planned_bounds = compact_prefill_ckpt_bounds(
            static_cast<uint32_t>(start_off), static_cast<uint32_t>(prompt_ids.size()),
            sys_prefix_hint, ckpt_bounds);
        if (sys_prefix_hint >= 8 && start_off < sys_prefix_hint && sys_prefix_hint < prompt_ids.size() &&
            std::find(planned_bounds.begin(), planned_bounds.end(), sys_prefix_hint) == planned_bounds.end()) {
            planned_bounds.assign(1u, sys_prefix_hint);
        }
        for (uint32_t bound : planned_bounds) {
            if (bound <= start_off || bound >= prompt_ids.size()) continue;
            if (cancel.is_cancelled()) {
                if (out_cancelled) *out_cancelled = true;
                err = "cancelled";
                return false;
            }
            if (!forward_batch(prompt_ids.data() + start_off,
                               static_cast<uint32_t>(bound - start_off),
                               /*compute_last_logits=*/false, err, cancel, out_cancelled)) {
                return false;
            }
            if (!save_checkpoint_entry(err, false, nullptr, bound == sys_prefix_hint ? Role::System : Role::Optional))
                return false;
            start_off = bound;
        }
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return false;
        }
        const uint32_t rem = static_cast<uint32_t>(prompt_ids.size() - start_off);
        if (!forward_batch(prompt_ids.data() + start_off, rem, /*compute_last_logits=*/true, err,
                           cancel, out_cancelled)) {
            return false;
        }
        // Snapshot the completed prompt + compact 992 KB raw FP32 logits BEFORE generation tokens diverge!
        if (!capture_boundary_logits()) return false;
        return save_prompt();
    };

    const bool park_live = should_auto_park(history_tokens_.size(), std::exchange(last_req_aborted_, false));
    // 1a. Wave 2 Exact-Retry Live Hit (0 tokens prefilled, bit-exact 992 KB raw FP32 logits restored in <0.1 ms!)
    if (use_logit_cache && !has_multimodal_history_ && !history_tokens_.empty() &&
        prompt_ids.size() == history_tokens_.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), prompt_ids.begin())) {
        if (const std::vector<float>* cached_logits = prefix_logit_cache_.find_exact(prompt_ids);
            cached_logits != nullptr && cached_logits->size() == Qwen4A3BShape::kVocabSize) {
            if (!upload_cached_logits(cached_logits->data())) return false;
            out_cached_tokens = static_cast<uint32_t>(prompt_ids.size());
            radix_cache_.record_hit(out_cached_tokens);
            return save_prompt();
        }
        if (disk_cache_.enabled() && !disk_cache_dir_.empty()) {
            std::vector<float> disk_logits;
            if (prefix_logit_cache_.load_from_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                   prompt_ids, Qwen4A3BShape::kVocabSize, disk_logits,
                                                   disk_cache_kv_mode_)) {
                prefix_logit_cache_.store(prompt_ids, disk_logits.data(), disk_logits.size());
                if (!upload_cached_logits(disk_logits.data())) return false;
                out_cached_tokens = static_cast<uint32_t>(prompt_ids.size());
                radix_cache_.record_hit(out_cached_tokens);
                return save_prompt();
            }
        }
    }

    // 1b. Check exact live continuation (zero-copy instant continuation!)
    if (!has_multimodal_history_ && !history_tokens_.empty() && prompt_ids.size() > history_tokens_.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), prompt_ids.begin())) {
        out_cached_tokens = static_cast<uint32_t>(history_tokens_.size());
        radix_cache_.record_hit(out_cached_tokens);
        return prefill_tail_with_checkpoints(out_cached_tokens);
    }

    // 2. Auto-park the current live chat into the Radix Tree before switching away (~1-5 ms with KV page dedup!)
    if (!has_multimodal_history_ && park_live) {
        if (!save_checkpoint_entry(err)) return false;
    } else if (has_multimodal_history_ && park_live) {
        if (!save_multimodal_checkpoint_entry(err)) return false;
    }

    // 3a. Wave 2 Exact-Retry Radix RAM / Disk Hit (<5 ms TTFT, 0 prefill, bit-exact 0.00e+00 logits!)
    if (use_logit_cache) {
        if (PrefixCheckpoint* exact_cp = radix_cache_.find_exact(prompt_ids)) {
            const std::vector<float>* cached_logits = prefix_logit_cache_.find_exact(prompt_ids);
            std::vector<float> disk_logits;
            if (cached_logits == nullptr && disk_cache_.enabled() && !disk_cache_dir_.empty()) {
                if (prefix_logit_cache_.load_from_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                       prompt_ids, Qwen4A3BShape::kVocabSize, disk_logits,
                                                       disk_cache_kv_mode_)) {
                    prefix_logit_cache_.store(prompt_ids, disk_logits.data(), disk_logits.size());
                    cached_logits = &disk_logits;
                }
            }
            if (cached_logits != nullptr && cached_logits->size() == Qwen4A3BShape::kVocabSize) {
                if (!restore_checkpoint_entry(*exact_cp, err)) return false;
                track_disk_prompt(disk_cache_, prompt_ids);
                const uint64_t protect_cap = RadixPrefixCache::protect_cap_for(checkpoint_ram_cap_for(query_host_mem_info()));
                radix_cache_.protect(Role::Prompt, exact_cp, protect_cap);
                if (!upload_cached_logits(cached_logits->data())) return false;
                out_cached_tokens = static_cast<uint32_t>(prompt_ids.size());
                radix_cache_.record_hit(out_cached_tokens);
                return true;
            }
        } else if (disk_cache_.enabled() && !disk_cache_dir_.empty() &&
                   disk_cache_.find_longest_prefix_len(prompt_ids, /*allow_exact=*/true) == prompt_ids.size()) {
            std::vector<float> disk_logits;
            if (prefix_logit_cache_.load_from_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                   prompt_ids, Qwen4A3BShape::kVocabSize, disk_logits,
                                                   disk_cache_kv_mode_)) {
                uint32_t disk_toks = 0u;
                err.clear();
                const uint32_t min_excl = (prompt_ids.size() > 0u) ? static_cast<uint32_t>(prompt_ids.size() - 1u) : 0u;
                if (try_restore_disk_prefix(prompt_ids, /*allow_exact=*/true, min_excl, disk_toks, err, sys_prefix_hint, true) &&
                    disk_toks == prompt_ids.size()) {
                    prefix_logit_cache_.store(prompt_ids, disk_logits.data(), disk_logits.size());
                    if (!upload_cached_logits(disk_logits.data())) return false;
                    out_cached_tokens = disk_toks;
                    radix_cache_.record_hit(out_cached_tokens);
                    return true;
                }
                if (!err.empty()) return false;
            }
        }
    }

    // 3b. O(prompt_len) Radix Tree longest-prefix lookup across RAM and optional persistent NVMe disk cache!
    {
        PrefixCheckpoint* best = radix_cache_.find_longest_prefix(prompt_ids, /*allow_exact=*/false);
        const uint32_t ram_len = best ? static_cast<uint32_t>(best->tokens.size()) : 0u;
        uint32_t disk_toks = 0u;
        err.clear();
        if (try_restore_disk_prefix(prompt_ids, /*allow_exact=*/false, ram_len, disk_toks, err, sys_prefix_hint, true)) {
            out_cached_tokens = disk_toks;
            radix_cache_.record_hit(out_cached_tokens);
            return prefill_tail_with_checkpoints(out_cached_tokens);
        }
        if (!err.empty()) return false;
        if (best) {
            if (!restore_checkpoint_entry(*best, err)) return false;
            out_cached_tokens = static_cast<uint32_t>(best->tokens.size());
            radix_cache_.record_hit(out_cached_tokens);
            return prefill_tail_with_checkpoints(out_cached_tokens);
        }
    }

    // 4. Cold start: reset, infer system boundary if omitted, and prefill into Radix Tree!
    radix_cache_.record_miss();
    if (!reset(err)) return false;
    if (sys_prefix_hint == 0) {
        for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == Qwen4A3BShape::kEosTokenId) {
                sys_prefix_hint = static_cast<uint32_t>(i + 1);
                ckpt_bounds.insert(ckpt_bounds.begin(), sys_prefix_hint);
                break;
            }
        }
    }
    return prefill_tail_with_checkpoints(0);
}

bool Qwen4Engine::encode_images(const std::vector<PreprocessedImage>& images,
                                VisionEmbeddingBatch& out,
                                std::string& err,
                                bool allow_npu) {
    out = VisionEmbeddingBatch{};
    if (images.empty()) return true;
    if (!vision_.is_available()) {
        err = "this checkpoint does not include Qwen4 vision weights";
        return false;
    }

    // Opt-in zero-VRAM Intel NPU path (EXTENSA_NPU_VISION=1): 0 MiB borrowed, 0 expert evictions.
    if (allow_npu && vision_.can_encode_on_npu(images)) {
        std::string nerr;
        if (vision_.encode_images_npu(images, out, nullptr, nerr)) {
            return true;
        }
        std::fprintf(stderr, "[extensa] npu-vision warning (%s); falling back to CUDA GPU vision\n", nerr.c_str());
        out = VisionEmbeddingBatch{};
    }

    const uint64_t slot_bytes = w_->expert_layout.slot_bytes;
    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    const uint64_t avail_borrow_bytes = (cache_base != nullptr && host_base != nullptr && n_slots > 64u)
                                            ? (static_cast<uint64_t>(n_slots - 64u) * slot_bytes)
                                            : (256ull << 20);
    const uint64_t usable_act = (avail_borrow_bytes > (180ull << 20)) ? (avail_borrow_bytes - (180ull << 20))
                                                                      : (64ull << 20);
    const uint32_t max_batch_patches =
        static_cast<uint32_t>(std::clamp<uint64_t>(usable_act / 43008ull, 256ull, 16384ull));

    std::vector<uint32_t> img_patches;
    img_patches.reserve(images.size());
    for (const auto& im : images) img_patches.push_back(im.grid.num_patches());
    const auto chunks = plan_vision_gpu_chunks(img_patches, max_batch_patches);

    uint64_t max_chunk_need_bytes = 0ull;
    for (const auto& ch : chunks) {
        max_chunk_need_bytes = std::max(max_chunk_need_bytes, vision_.estimate_workspace_bytes(ch.total_patches));
    }
    const uint32_t n_borrow = static_cast<uint32_t>((max_chunk_need_bytes + slot_bytes - 1ull) / slot_bytes);

    auto run_chunks = [&](uint8_t* borrow_base, uint64_t borrow_bytes) -> bool {
        if (chunks.size() == 1u) {
            return vision_.encode_images(images, out, &blas_, stream_, copy_stream_, borrow_base, borrow_bytes, err);
        }
        out = VisionEmbeddingBatch{};
        out.grids.reserve(images.size());
        for (const auto& ch : chunks) {
            std::vector<PreprocessedImage> sub(
                images.begin() + static_cast<ptrdiff_t>(ch.start),
                images.begin() + static_cast<ptrdiff_t>(ch.start + ch.count));
            VisionEmbeddingBatch sub_out;
            if (!vision_.encode_images(sub, sub_out, &blas_, stream_, copy_stream_, borrow_base, borrow_bytes, err)) {
                return false;
            }
            out.grids.insert(out.grids.end(), sub_out.grids.begin(), sub_out.grids.end());
            out.total_tokens += sub_out.total_tokens;
            out.embeddings_bf16.insert(out.embeddings_bf16.end(),
                                       sub_out.embeddings_bf16.begin(), sub_out.embeddings_bf16.end());
        }
        return true;
    };

    // Drain any in-flight promotions before touching tail expert slots!
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
                device_expert_map_dirty_ = true;
            }
            ps.active = false;
        }
    }
    if (!cuda_stream_sync(stream_, err)) return false;
    arm_probe_pending_ = false;  // stream_ synced; ev_arm_start_/end_ free for Stage 57 prefill pacing

    const bool can_borrow_with_host = (host_base != nullptr && n_borrow + 64u <= n_slots);
    const bool can_borrow_surplus =
        (host_base == nullptr && n_slots >= Qwen4A3BShape::kTotalExperts &&
         n_borrow <= n_slots - Qwen4A3BShape::kTotalExperts);
    if (cache_base != nullptr && (can_borrow_with_host || can_borrow_surplus)) {
        const uint32_t active_slots = n_slots - n_borrow;
        uint8_t* borrow_base = cache_base + static_cast<uint64_t>(active_slots) * slot_bytes;
        const uint64_t borrow_bytes = static_cast<uint64_t>(n_borrow) * slot_bytes;

        const bool ok = run_chunks(borrow_base, borrow_bytes);
        if (host_base == nullptr) return ok;

        // Always restore borrowed tail expert slots so text-only/decode VRAM expert cache is 100% preserved!
        std::string rerr;
        bool restore_ok = true;
        if (w_->pinned_experts.is_file_backed()) {
            for (uint32_t s = active_slots; s < n_slots; ++s) {
                const int32_t gid = slot_to_expert_[s];
                if (gid >= 0) {
                    w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * slot_bytes,
                                                       slot_bytes);
                }
            }
        }
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t gid = slot_to_expert_[s];
            if (gid >= 0) {
                const uint64_t exp_off = static_cast<uint64_t>(gid) * slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * slot_bytes;
                if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, slot_bytes, copy_stream_, rerr)) {
                    restore_ok = false;
                    break;
                }
            }
        }
        if (restore_ok) restore_ok = cuda_stream_sync(copy_stream_, rerr);
        if (!ok) return false;
        if (!restore_ok) {
            err = rerr;
            return false;
        }
        return true;
    }

    // Fallback: transient VRAM allocation (e.g. when expert cache is tiny or disabled).
    return run_chunks(nullptr, 0);
}

bool Qwen4Engine::forward_multimodal_batch(const int32_t* token_ids,
                                           uint32_t count,
                                           const uint16_t* vision_embs_bf16,
                                           uint32_t vision_emb_count,
                                           const std::vector<RopePos3D>& full_pos3d,
                                           int32_t rope_delta_after,
                                           bool compute_last_logits,
                                           std::string& err,
                                           CancelCheck cancel,
                                           bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    auto check_cancelled = [&]() -> bool {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return true;
        }
        return false;
    };
    if (check_cancelled()) return false;
    if (count == 0u) return true;
    if (static_cast<uint64_t>(pos_) + count > static_cast<uint64_t>(max_ctx_)) {
        err = "KV cache context limit (" + std::to_string(max_ctx_) + ") exceeded";
        return false;
    }
    if (full_pos3d.size() < static_cast<size_t>(pos_) + count) {
        err = "full_pos3d shorter than target KV range";
        return false;
    }

    // Upload compact 3D mRoPE table [total_len, 3] (48 KiB for 4K tokens) into a transient VRAM buffer.
    std::vector<int32_t> flat_pos3d(full_pos3d.size() * 3u);
    for (size_t i = 0; i < full_pos3d.size(); ++i) {
        flat_pos3d[i * 3u + 0u] = full_pos3d[i].t;
        flat_pos3d[i * 3u + 1u] = full_pos3d[i].h;
        flat_pos3d[i * 3u + 2u] = full_pos3d[i].w;
    }
    VramArena mrope_arena;
    const uint64_t pos_bytes = static_cast<uint64_t>(flat_pos3d.size()) * sizeof(int32_t);
    if (!mrope_arena.init(align_up(pos_bytes, 256ull), err)) return false;
    auto* d_pos3d = reinterpret_cast<int32_t*>(mrope_arena.base());
    if (!cuda_copy_h2d_async(d_pos3d, flat_pos3d.data(), pos_bytes, stream_, err)) return false;

    // Mark multimodal history BEFORE mutating any KV/GDN state so even a cancelled or failed
    // multimodal prefill can never be parked into the text-only radix_cache_ by a later request.
    has_multimodal_history_ = true;

    if (drafter_) {
        drafter_->add_supplement_tokens(token_ids, count);
    }

    uint32_t vision_cursor = 0;
    constexpr uint32_t gpu_prefill_min = 96u;

    bool ok = true;
    const bool all_vram_prefill_ok =
        (w_->pinned_experts.host_base() == nullptr &&
         active_expert_slots_ > Qwen4A3BShape::kTotalExperts &&
         free_slot_cursor_ >= Qwen4A3BShape::kTotalExperts);
    if (count >= gpu_prefill_min && (w_->pinned_experts.host_base() != nullptr || all_vram_prefill_ok) && active_expert_slots_ >= 320u) {
        // Phase 13B: Allocate KV pages per chunk inside forward_prefill_gpu() / forward_chunk()!
        const uint32_t max_mega_cap = read_prefill_max_batch_env();
        const float env_cpu_share = read_prefill_cpu_share_env();
        const bool pinned_fp4_tc = !blas_.is_sm61() && w_->pinned_experts.is_pinned() && ops::prefill_fp4_tc_enabled();
        const uint32_t nt = drafter_ ? static_cast<uint32_t>(drafter_->config().target_layer_ids.size()) : 0u;
        const uint32_t dwin = drafter_ ? drafter_->config().sliding_window : 0u;
        uint32_t off = 0;
        while (ok && off < count) {
            if (check_cancelled()) {
                std::string ferr;
                (void) flush_deferred_borrowed_slots(ferr);
                ok = false;
                break;
            }
            const uint32_t rem = count - off;
            const bool hybrid_cpu = (env_cpu_share != 0.0f) && (cpu_pool_.num_threads() > 0u) &&
                                    !(env_cpu_share < 0.0f && pinned_fp4_tc && rem >= 1024u);
            const PrefillMegaBatchPlan plan = compute_prefill_megabatch_plan(
                rem, prefill_plan_slots(active_expert_slots_, w_->pinned_experts.host_base() == nullptr),
                static_cast<uint32_t>(pos_), w_->config.indexer_budget,
                dwin, nt, hybrid_cpu, max_mega_cap, blas_.is_sm61(), w_->expert_layout.slot_bytes,
                w_->pinned_experts.host_base() == nullptr);
            const uint32_t chunk = (plan.mega_batch >= gpu_prefill_min) ? plan.mega_batch : rem;
            const bool is_last = (off + chunk == count);
            const bool next_uses_gpu_pf = (!is_last && (rem - chunk) >= gpu_prefill_min);
            if (plan.mega_batch >= gpu_prefill_min && chunk >= gpu_prefill_min) {
                if (!forward_prefill_gpu(token_ids + off, chunk, is_last && compute_last_logits, err,
                                         cancel, out_cancelled,
                                         vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d,
                                         /*defer_restore=*/next_uses_gpu_pf)) {
                    ok = false;
                    break;
                }
            } else {
                warn_chunked_prefill_fallback_once(active_expert_slots_, chunk);
                // forward_chunk reuses the expert slots a deferred GPU sub-batch left as scratch: restore them first.
                if (!flush_deferred_borrowed_slots(err)) { ok = false; break; }
                uint32_t sub = 0;
                while (sub < chunk) {
                    if (check_cancelled()) { ok = false; break; }
                    const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, chunk - sub);
                    if (!forward_chunk(token_ids + off + sub, c, is_last && (sub + c == chunk) && compute_last_logits,
                                       err, false, false, nullptr, nullptr, nullptr, 0u, 0u,
                                       vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d)) {
                        ok = false;
                        break;
                    }
                    sub += c;
                }
                if (!ok) break;
            }
            off += chunk;
        }
    } else {
        if (count >= gpu_prefill_min && w_->pinned_experts.host_base() == nullptr && w_->expert_cache_slots > 0u) {
            warn_chunked_prefill_fallback_once(active_expert_slots_, count);
        }
        if (!flush_deferred_borrowed_slots(err)) ok = false;  // no-op unless a GPU prefill left a deferred tail
        uint32_t off = 0;
        while (ok && off < count) {
            if (check_cancelled()) { ok = false; break; }
            const uint32_t chunk = std::min<uint32_t>(kMaxDecodeChunk, count - off);
            const bool is_last = (off + chunk == count);
            if (!forward_chunk(token_ids + off, chunk, is_last && compute_last_logits, err,
                               false, false, nullptr, nullptr, nullptr, 0u, 0u,
                               vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d)) {
                ok = false;
                break;
            }
            off += chunk;
        }
    }

    // Sync before mrope_arena goes out of scope so no kernel reads freed d_pos3d.
    std::string serr;
    if (!cuda_stream_sync(stream_, serr)) {
        if (ok) { err = serr; ok = false; }
    }
    if (!ok) return false;

    if (vision_cursor != vision_emb_count) {
        err = "vision embedding count mismatch: consumed " + std::to_string(vision_cursor) + " of " +
              std::to_string(vision_emb_count);
        return false;
    }
    rope_delta_ = rope_delta_after;
    has_multimodal_history_ = true;
    return true;
}

bool Qwen4Engine::prefill_multimodal_cached(const std::vector<int32_t>& unexpanded_prompt_ids,
                                            const std::vector<RgbImage>& images,
                                            std::vector<int32_t>& out_expanded_ids,
                                            uint32_t& out_cached_tokens,
                                            std::string& err,
                                            uint32_t sys_prefix_hint,
                                            CancelCheck cancel,
                                            bool* out_cancelled) {
    prompt_undo_.reset();
    out_cached_tokens = 0;
    if (out_cancelled) *out_cancelled = false;
    if (images.empty()) {
        out_expanded_ids = unexpanded_prompt_ids;
        return prefill_cached(out_expanded_ids, out_cached_tokens, err, sys_prefix_hint, {}, cancel, out_cancelled);
    }
    if (!vision_.is_available()) {
        err = "this checkpoint does not include Qwen4 vision weights";
        return false;
    }

    bool mm_cache_on = true;
    if (const char* env_mm = std::getenv("EXTENSA_MULTIMODAL_CACHE")) {
        if (std::string(env_mm) == "0" || std::string(env_mm) == "false" || std::string(env_mm) == "off") {
            mm_cache_on = false;
        }
    }

    // Compute a deterministic, conversation-length-invariant per-image max_pixels cap.
    // Using initial expert_cache_slots and NOT dividing by images.size() ensures earlier images
    // keep identical grids and 128-bit ImageSpanKeys across 6, 10, 50+ screenshots (preserving
    // both KV prefix cache and per-image RAM vision embedding cache). Both NPU (per-image) and
    // CUDA GPU (chunked in encode_images) bound peak ViT workspace independently of total image count.
    const auto& vcfg = vision_.config();
    const uint64_t ms = vcfg.spatial_merge_size;
    const uint64_t px_per_tok = static_cast<uint64_t>(vcfg.patch_size) * vcfg.patch_size * ms * ms;  // 1024
    const uint32_t init_slots = (w_ != nullptr && w_->expert_cache_slots > 0u)
                                    ? w_->expert_cache_slots
                                    : active_expert_slots_;
    const uint64_t init_avail_vram = (init_slots > 128u)
        ? (static_cast<uint64_t>(init_slots - 64u) * w_->expert_layout.slot_bytes)
        : (256ull << 20);
    const uint64_t stable_px_cap = compute_stable_image_max_pixels(vcfg, max_ctx_, init_avail_vram);

    std::vector<PreprocessedImage> preproc(images.size());
    std::vector<ImageGridTHW> grids(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (!preprocess_image(images[i], vcfg, preproc[i], err, stable_px_cap)) return false;
        grids[i] = preproc[i].grid;
    }

    out_expanded_ids = unexpanded_prompt_ids;
    if (!expand_image_pads(out_expanded_ids, grids, vcfg, err)) return false;
    // Overflow safety fallback (only when a small --ctx genuinely overflows with full-resolution images).
    if (out_expanded_ids.size() >= max_ctx_) {
        const uint64_t ctx_tok_budget =
            std::max<uint64_t>(64ull, (static_cast<uint64_t>(max_ctx_) / 2ull) / images.size());
        const uint64_t fallback_px_cap = std::max<uint64_t>(
            vcfg.min_pixels, std::min<uint64_t>(stable_px_cap, ctx_tok_budget * px_per_tok));
        if (fallback_px_cap < stable_px_cap) {
            for (size_t i = 0; i < images.size(); ++i) {
                if (!preprocess_image(images[i], vcfg, preproc[i], err, fallback_px_cap)) return false;
                grids[i] = preproc[i].grid;
            }
            out_expanded_ids = unexpanded_prompt_ids;
            if (!expand_image_pads(out_expanded_ids, grids, vcfg, err)) return false;
        }
    }
    if (out_expanded_ids.empty() || out_expanded_ids.size() >= max_ctx_) {
        err = "multimodal prompt empty or exceeds context length (" + std::to_string(out_expanded_ids.size()) +
              " >= " + std::to_string(max_ctx_) + ")";
        return false;
    }

    std::vector<RopePos3D> full_pos3d;
    int32_t rope_delta = 0;
    if (!compute_mrope_positions(out_expanded_ids, grids, vcfg, full_pos3d, rope_delta, err)) return false;

    // Build deterministic 128-bit content-addressed spans for every image in `out_expanded_ids`.
    // Hashing post-preprocess `preproc[i]` ensures any resolution/max_px_cap change invalidates cleanly.
    std::vector<ImageSpanKey> cur_spans;
    cur_spans.reserve(images.size());
    {
        size_t scan = 0u;
        for (size_t i = 0; i < images.size(); ++i) {
            const uint32_t cnt = grids[i].merged_tokens(vcfg.spatial_merge_size);
            while (scan < out_expanded_ids.size() && out_expanded_ids[scan] != vcfg.image_token_id) ++scan;
            if (scan + cnt > out_expanded_ids.size()) {
                err = "expanded image token span out of bounds";
                return false;
            }
            FastHash64 h1(0x9E3779B97F4A7C15ull);
            FastHash64 h2(0xD1B54A32D192ED03ull);
            h1.update_pod(grids[i].t);
            h1.update_pod(grids[i].h);
            h1.update_pod(grids[i].w);
            h2.update_pod(grids[i].t);
            h2.update_pod(grids[i].h);
            h2.update_pod(grids[i].w);
            if (!preproc[i].patches.empty()) {
                const size_t pbytes = preproc[i].patches.size() * sizeof(float);
                h1.update(preproc[i].patches.data(), pbytes);
                h2.update(preproc[i].patches.data(), pbytes);
            }
            ImageSpanKey sp;
            sp.start_pos = static_cast<uint32_t>(scan);
            sp.token_count = cnt;
            sp.hash_lo = h1.finish();
            sp.hash_hi = h2.finish();
            cur_spans.push_back(sp);
            scan += cnt;
        }
    }

    size_t first_vision_idx = out_expanded_ids.size();
    for (size_t i = 0; i < out_expanded_ids.size(); ++i) {
        if (out_expanded_ids[i] == vcfg.vision_start_token_id || out_expanded_ids[i] == vcfg.image_token_id) {
            first_vision_idx = i;
            break;
        }
    }

    if (sys_prefix_hint > first_vision_idx) sys_prefix_hint = 0;
    begin_prefix_lookup(out_expanded_ids, sys_prefix_hint);
    const bool park_live = should_auto_park(history_tokens_.size(), std::exchange(last_req_aborted_, false));
    // 1. Prefix-cache lookup BEFORE touching NPU/GPU vision (skips vision completely for cached images!).
    size_t start_off = 0u;
    if (mm_cache_on && has_multimodal_history_ && !history_tokens_.empty() &&
        history_tokens_.size() < out_expanded_ids.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), out_expanded_ids.begin()) &&
        image_spans_match_prefix(history_image_spans_, cur_spans, history_tokens_.size())) {
        // Direct live multimodal continuation: 0 ms restore, 0 ms vision for cached images!
        start_off = history_tokens_.size();
        out_cached_tokens = static_cast<uint32_t>(start_off);
        radix_cache_.record_hit(out_cached_tokens);
    } else if (!has_multimodal_history_ && !history_tokens_.empty() &&
               history_tokens_.size() <= first_vision_idx &&
               std::equal(history_tokens_.begin(), history_tokens_.end(), out_expanded_ids.begin())) {
        // Direct live pure-text continuation right up to the first image!
        start_off = history_tokens_.size();
        out_cached_tokens = static_cast<uint32_t>(start_off);
        radix_cache_.record_hit(out_cached_tokens);
    } else {
        // Park active live state (text or multimodal) before restoring another prefix.
        if (!has_multimodal_history_ && park_live) {
            if (!save_checkpoint_entry(err)) return false;
        } else if (mm_cache_on && has_multimodal_history_ && park_live) {
            if (!save_multimodal_checkpoint_entry(err)) return false;
        }

        PrefixCheckpoint* mm_best =
            mm_cache_on ? find_longest_multimodal_checkpoint(out_expanded_ids, cur_spans, /*allow_exact=*/false)
                        : nullptr;
        std::vector<int32_t> text_prefix;
        PrefixCheckpoint* text_best = nullptr;
        if (first_vision_idx > 0u) {
            text_prefix.assign(out_expanded_ids.begin(),
                               out_expanded_ids.begin() + static_cast<ptrdiff_t>(first_vision_idx));
            text_best = radix_cache_.find_longest_prefix(text_prefix, /*allow_exact=*/true);
        }

        const uint32_t mm_len = mm_best ? static_cast<uint32_t>(mm_best->tokens.size()) : 0u;
        const uint32_t text_len = text_best ? static_cast<uint32_t>(text_best->tokens.size()) : 0u;
        const uint32_t best_ram_len = std::max(mm_len, text_len);

        uint32_t disk_toks = 0u;
        err.clear();
        if (!text_prefix.empty() && mm_len < first_vision_idx &&
            try_restore_disk_prefix(text_prefix, /*allow_exact=*/true, best_ram_len, disk_toks, err, sys_prefix_hint, false)) {
            start_off = disk_toks;
            out_cached_tokens = disk_toks;
            radix_cache_.record_hit(out_cached_tokens);
        } else if (!err.empty()) {
            return false;
        } else if (mm_best && mm_len >= text_len) {
            if (!restore_checkpoint_entry(*mm_best, err)) return false;
            start_off = mm_best->tokens.size();
            out_cached_tokens = static_cast<uint32_t>(start_off);
            radix_cache_.record_hit(out_cached_tokens);
        } else if (text_best) {
            if (!restore_checkpoint_entry(*text_best, err)) return false;
            start_off = text_best->tokens.size();
            out_cached_tokens = static_cast<uint32_t>(start_off);
            radix_cache_.record_hit(out_cached_tokens);
        } else {
            radix_cache_.record_miss();
            if (!reset(err)) return false;
        }
    }
    if (sys_prefix_hint >= 8 && start_off < sys_prefix_hint) {
        if (!forward_batch(out_expanded_ids.data() + start_off, sys_prefix_hint - start_off, false,
                           err, cancel, out_cancelled)) return false;
        if (!save_checkpoint_entry(err, false, nullptr, RadixPrefixCache::Role::System)) return false;
        start_off = sys_prefix_hint;
    }

    // 2. Identify only the images strictly at/after `start_off`, and check RAM embedding LRU cache!
    std::vector<size_t> needed_indices;
    std::vector<size_t> miss_indices;
    std::vector<const VisionEmbCacheEntry*> cached_emb_ptrs(images.size(), nullptr);
    uint32_t needed_vision_tokens = 0u;
    for (size_t i = 0; i < cur_spans.size(); ++i) {
        if (cur_spans[i].start_pos < start_off) continue;
        needed_indices.push_back(i);
        needed_vision_tokens += cur_spans[i].token_count;
        const VisionEmbCacheEntry* hit = nullptr;
        if (mm_cache_on) {
            for (auto& e : vision_emb_cache_) {
                if (e.grid.t == grids[i].t && e.grid.h == grids[i].h && e.grid.w == grids[i].w &&
                    e.hash_lo == cur_spans[i].hash_lo && e.hash_hi == cur_spans[i].hash_hi &&
                    e.token_count == cur_spans[i].token_count) {
                    e.last_used_seq = ++vision_emb_lru_seq_;
                    hit = &e;
                    break;
                }
            }
        }
        if (hit) {
            cached_emb_ptrs[i] = hit;
        } else {
            miss_indices.push_back(i);
        }
    }

    std::vector<PreprocessedImage> miss_preproc;
    miss_preproc.reserve(miss_indices.size());
    for (size_t idx : miss_indices) miss_preproc.push_back(preproc[idx]);

    // Launch async Intel NPU Vision ONLY for uncached images (0 ms when all images are already cached!).
    const bool launch_npu_async = !miss_preproc.empty() && vision_.can_encode_on_npu(miss_preproc);
    VisionEmbeddingBatch miss_vbatch;
    NpuVisionStats npu_stats{};
    std::string npu_err;
    const auto tv0 = std::chrono::steady_clock::now();
    struct NpuAsyncGuard {
        std::future<bool> fut;
        ~NpuAsyncGuard() {
            if (fut.valid()) fut.wait();
        }
    } npu_async;
    if (launch_npu_async) {
        npu_async.fut = std::async(std::launch::async, [&]() {
            return vision_.encode_images_npu(miss_preproc, miss_vbatch, &npu_stats, npu_err);
        });
    }

    // 3. Prefill any remaining pure-text prefix before `first_vision_idx` (overlapping async NPU when active)
    // and checkpoint at `first_vision_idx` so pre-image conversation history is NEVER lost on thinking switches!
    if (first_vision_idx > start_off) {
        const size_t text_rem = first_vision_idx - start_off;
        if (!forward_batch(out_expanded_ids.data() + start_off, static_cast<uint32_t>(text_rem),
                           /*compute_last_logits=*/false, err, cancel, out_cancelled)) {
            return false;
        }
        start_off = first_vision_idx;
        if (first_vision_idx >= 32u) {
            if (!save_checkpoint_entry(err)) return false;
        }
    }

    // 4. Finish vision encoding for any uncached images and store them in the per-image RAM LRU cache.
    if (!miss_preproc.empty()) {
        if (launch_npu_async) {
            const auto tw0 = std::chrono::steady_clock::now();
            const bool npu_ok = npu_async.fut.get();
            const double wait_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            if (npu_ok) {
                const double tv_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
                const char* cache_tag = npu_stats.cache_hit_mem
                                            ? "mem"
                                            : (npu_stats.cache_hit_disk ? "blob" : "compiled");
                std::fprintf(stderr,
                             "[extensa] vision: %zu/%zu image(s), %u vision tokens encoded on NPU (%s, bucket=%u, %s) "
                             "in %.2fs (infer=%.0fms, wait=%.0fms, 0 MiB VRAM)\n",
                             miss_preproc.size(), images.size(), miss_vbatch.total_tokens,
                             (npu_stats.precision == NpuVisionPrecision::FP16) ? "fp16" : "w8a16",
                             npu_stats.last_bucket, cache_tag, tv_sec, npu_stats.infer_ms, wait_ms);
            } else {
                std::fprintf(stderr, "[extensa] npu-vision fallback (%s); encoding on CUDA GPU\n", npu_err.c_str());
                const auto tg0 = std::chrono::steady_clock::now();
                if (!encode_images(miss_preproc, miss_vbatch, err, /*allow_npu=*/false)) return false;
                const double tg_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                std::fprintf(stderr, "[extensa] vision: %zu/%zu image(s), %u vision tokens encoded on GPU in %.2fs\n",
                             miss_preproc.size(), images.size(), miss_vbatch.total_tokens, tg_sec);
            }
        } else {
            const auto tg0 = std::chrono::steady_clock::now();
            if (!encode_images(miss_preproc, miss_vbatch, err, /*allow_npu=*/false)) return false;
            const double tg_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
            std::fprintf(stderr, "[extensa] vision: %zu/%zu image(s), %u vision tokens encoded on GPU in %.2fs\n",
                         miss_preproc.size(), images.size(), miss_vbatch.total_tokens, tg_sec);
        }

        const size_t hidden = Qwen4A3BShape::kHiddenSize;
        size_t expected_miss_tokens = 0u;
        for (size_t idx : miss_indices) expected_miss_tokens += cur_spans[idx].token_count;
        if (expected_miss_tokens * hidden > miss_vbatch.embeddings_bf16.size()) {
            err = "encoded vision batch smaller than expected image tokens";
            return false;
        }
    } else if (!needed_indices.empty()) {
        std::fprintf(stderr,
                     "[extensa] vision: 0/%zu image(s) encoded (%zu needed served from RAM embedding cache, 0 ms)\n",
                     images.size(), needed_indices.size());
    }

    // 5. Assemble contiguous vision embeddings BEFORE mutating `vision_emb_cache_` so LRU eviction
    // during insertion can never invalidate a cached entry needed by the current request.
    std::vector<uint16_t> needed_embs_bf16;
    if (needed_vision_tokens > 0u) {
        const size_t hidden = Qwen4A3BShape::kHiddenSize;
        needed_embs_bf16.reserve(static_cast<size_t>(needed_vision_tokens) * hidden);
        size_t miss_tok_off = 0u;
        size_t miss_cursor = 0u;
        for (size_t idx : needed_indices) {
            const uint32_t cnt = cur_spans[idx].token_count;
            const bool was_miss = (miss_cursor < miss_indices.size() && miss_indices[miss_cursor] == idx);
            if (was_miss) {
                needed_embs_bf16.insert(
                    needed_embs_bf16.end(),
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>(miss_tok_off * hidden),
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>((miss_tok_off + cnt) * hidden));
                miss_tok_off += cnt;
                ++miss_cursor;
            } else {
                const VisionEmbCacheEntry* hit = cached_emb_ptrs[idx];
                if (!hit) {
                    err = "vision embedding cache entry missing during assembly";
                    return false;
                }
                needed_embs_bf16.insert(needed_embs_bf16.end(),
                                        hit->embeddings_bf16.begin(), hit->embeddings_bf16.end());
            }
        }
    }

    // 6. Populate per-image RAM embedding LRU cache (bounded by both entry count and byte budget).
    if (mm_cache_on && !miss_indices.empty()) {
        const size_t hidden = Qwen4A3BShape::kHiddenSize;
        auto current_cache_bytes = [&]() -> uint64_t {
            uint64_t total = 0ull;
            for (const auto& e : vision_emb_cache_) {
                total += static_cast<uint64_t>(e.embeddings_bf16.size()) * sizeof(uint16_t);
            }
            return total;
        };
        size_t tok_off = 0u;
        for (size_t mi = 0; mi < miss_indices.size(); ++mi) {
            const size_t idx = miss_indices[mi];
            const uint32_t cnt = cur_spans[idx].token_count;
            const uint64_t entry_bytes = static_cast<uint64_t>(cnt) * hidden * sizeof(uint16_t);
            bool already_cached = false;
            for (auto& e : vision_emb_cache_) {
                if (e.grid.t == grids[idx].t && e.grid.h == grids[idx].h && e.grid.w == grids[idx].w &&
                    e.hash_lo == cur_spans[idx].hash_lo && e.hash_hi == cur_spans[idx].hash_hi &&
                    e.token_count == cnt) {
                    e.last_used_seq = ++vision_emb_lru_seq_;
                    already_cached = true;
                    break;
                }
            }
            if (!already_cached && entry_bytes <= kMaxVisionEmbCacheBytes) {
                while (!vision_emb_cache_.empty() &&
                       (vision_emb_cache_.size() >= kMaxVisionEmbCacheEntries ||
                        current_cache_bytes() + entry_bytes > kMaxVisionEmbCacheBytes)) {
                    auto oldest = std::min_element(
                        vision_emb_cache_.begin(), vision_emb_cache_.end(),
                        [](const VisionEmbCacheEntry& a, const VisionEmbCacheEntry& b) {
                            return a.last_used_seq < b.last_used_seq;
                        });
                    vision_emb_cache_.erase(oldest);
                }
                VisionEmbCacheEntry entry;
                entry.grid = grids[idx];
                entry.hash_lo = cur_spans[idx].hash_lo;
                entry.hash_hi = cur_spans[idx].hash_hi;
                entry.token_count = cnt;
                entry.last_used_seq = ++vision_emb_lru_seq_;
                entry.embeddings_bf16.assign(
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>(tok_off * hidden),
                    miss_vbatch.embeddings_bf16.begin() + static_cast<ptrdiff_t>((tok_off + cnt) * hidden));
                vision_emb_cache_.push_back(std::move(entry));
            }
            tok_off += cnt;
        }
    }

    const uint32_t rem = static_cast<uint32_t>(out_expanded_ids.size() - start_off);
    if (!forward_multimodal_batch(out_expanded_ids.data() + start_off, rem,
                                  needed_embs_bf16.empty() ? nullptr : needed_embs_bf16.data(),
                                  needed_vision_tokens, full_pos3d, rope_delta,
                                  /*compute_last_logits=*/true, err, cancel, out_cancelled)) {
        return false;
    }

    history_image_spans_ = std::move(cur_spans);
    if (mm_cache_on && !save_multimodal_checkpoint_entry(err, /*prompt_end=*/true)) return false;
    return true;
}

}  // namespace extensa::models::qwen4_moe
