#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/engine_iface.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {

bool prefix_logit_cache_enabled() {
    if (const char* env = std::getenv("EXTENSA_PREFIX_LOGIT_CACHE"); env && env[0] != '\0') {
        return !(env[0] == '0' && env[1] == '\0');
    }
    return true;
}

std::vector<uint32_t> compact_prefill_ckpt_bounds(uint32_t start_off,
                                                  uint32_t prompt_len,
                                                  uint32_t sys_prefix_hint,
                                                  const std::vector<uint32_t>& sorted_unique_bounds,
                                                  bool /*no_oversplit*/) {
    std::vector<uint32_t> out;
    if (start_off >= prompt_len || sorted_unique_bounds.empty()) return out;

    // Cold/multi-turn no-oversplit compaction:
    // Keep AT MOST ONE high-value intermediate boundary strictly inside (start_off, prompt_len),
    // preferring the deepest meaningful boundary (pre-last-user-message / near-tail checkpoint)
    // so multi-turn cold prompts execute in <= 2 contiguous forward_batch() calls instead of
    // streaming 13 GB of PCIe experts per historical turn!
    uint32_t best_bound = 0u;
    for (uint32_t b : sorted_unique_bounds) {
        if (b <= start_off || b >= prompt_len) continue;
        const bool is_sys = (b == sys_prefix_hint);
        const uint32_t min_prefix_delta = is_sys ? 8u : 64u;
        if ((b - start_off) < min_prefix_delta) continue;
        if ((prompt_len - b) < 8u) continue;
        best_bound = b;  // sorted ascending -> deepest valid boundary wins
    }
    if (best_bound > start_off && best_bound < prompt_len) {
        out.push_back(best_bound);
    }
    return out;
}

namespace {

std::string logit_sidecar_path(const std::string& dir,
                               uint64_t fingerprint,
                               uint32_t kv_mode,
                               uint64_t token_hash,
                               size_t token_len) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "logits_%016llx_%08x_%016llx_%zu.exlg",
                  static_cast<unsigned long long>(fingerprint),
                  static_cast<unsigned int>(kv_mode),
                  static_cast<unsigned long long>(token_hash),
                  token_len);
    if (dir.empty()) return std::string(buf);
    const char last = dir.back();
    if (last == '/' || last == '\\') return dir + buf;
    return dir + "/" + buf;
}

}  // namespace

void PrefixLogitCache::clear() {
    entries_.clear();
    lru_seq_ = 0u;
    hits_ = 0u;
    misses_ = 0u;
}

void PrefixLogitCache::store(const std::vector<int32_t>& tokens, const float* logits, size_t vocab_size) {
    if (tokens.empty() || logits == nullptr || vocab_size == 0u || max_entries_ == 0u) return;
    const uint64_t h = hash_token_prefix(tokens.data(), tokens.size());
    for (auto& e : entries_) {
        if (e.token_hash == h && e.tokens == tokens) {
            e.logits.assign(logits, logits + vocab_size);
            e.last_used_seq = ++lru_seq_;
            return;
        }
    }
    if (entries_.size() >= max_entries_) {
        auto victim = std::min_element(entries_.begin(), entries_.end(),
                                       [](const Entry& a, const Entry& b) { return a.last_used_seq < b.last_used_seq; });
        if (victim != entries_.end()) {
            victim->token_hash = h;
            victim->tokens = tokens;
            victim->logits.assign(logits, logits + vocab_size);
            victim->last_used_seq = ++lru_seq_;
            return;
        }
    }
    Entry ne;
    ne.token_hash = h;
    ne.tokens = tokens;
    ne.logits.assign(logits, logits + vocab_size);
    ne.last_used_seq = ++lru_seq_;
    entries_.push_back(std::move(ne));
}

const std::vector<float>* PrefixLogitCache::find_exact(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) {
        ++misses_;
        return nullptr;
    }
    const uint64_t h = hash_token_prefix(tokens.data(), tokens.size());
    for (auto& e : entries_) {
        if (e.token_hash == h && e.tokens == tokens) {
            e.last_used_seq = ++lru_seq_;
            ++hits_;
            return &e.logits;
        }
    }
    ++misses_;
    return nullptr;
}

uint64_t PrefixLogitCache::ram_bytes() const {
    uint64_t b = 0u;
    for (const auto& e : entries_) {
        b += e.tokens.size() * sizeof(int32_t) + e.logits.size() * sizeof(float);
    }
    return b;
}

bool PrefixLogitCache::save_to_disk(const std::string& dir,
                                    uint64_t fingerprint,
                                    const std::vector<int32_t>& tokens,
                                    const float* logits,
                                    size_t vocab_size,
                                    std::string& err,
                                    uint32_t kv_mode) const {
    if (dir.empty() || tokens.empty() || logits == nullptr || vocab_size == 0u) return true;
    const uint64_t h = hash_token_prefix(tokens.data(), tokens.size());
    const std::string final_path = logit_sidecar_path(dir, fingerprint, kv_mode, h, tokens.size());
    const std::string tmp_path = final_path + ".tmp";

    FastHash64 csum(0x517cc1b727220a95ull);
    csum.update_pod(fingerprint);
    csum.update_pod(kv_mode);
    csum.update(tokens.data(), tokens.size() * sizeof(int32_t));
    csum.update(logits, vocab_size * sizeof(float));
    const uint64_t checksum = csum.finish();

    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        err = "failed to open logit sidecar for write: " + tmp_path;
        return false;
    }
    const char magic[8] = {'E', 'X', 'L', 'G', '0', '0', '0', '2'};
    const uint32_t tok_cnt = static_cast<uint32_t>(tokens.size());
    const uint32_t voc_cnt = static_cast<uint32_t>(vocab_size);
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&fingerprint), sizeof(fingerprint));
    ofs.write(reinterpret_cast<const char*>(&kv_mode), sizeof(kv_mode));
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
    ofs.write(reinterpret_cast<const char*>(&tok_cnt), sizeof(tok_cnt));
    ofs.write(reinterpret_cast<const char*>(&voc_cnt), sizeof(voc_cnt));
    ofs.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
    ofs.write(reinterpret_cast<const char*>(tokens.data()),
              static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(logits),
              static_cast<std::streamsize>(vocab_size * sizeof(float)));
    ofs.close();
    if (!ofs) {
        std::remove(tmp_path.c_str());
        err = "failed to write logit sidecar: " + tmp_path;
        return false;
    }
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        err = "failed to rename logit sidecar into place: " + final_path;
        return false;
    }
    return true;
}

bool PrefixLogitCache::load_from_disk(const std::string& dir,
                                      uint64_t fingerprint,
                                      const std::vector<int32_t>& tokens,
                                      size_t expected_vocab,
                                      std::vector<float>& out_logits,
                                      uint32_t kv_mode) const {
    out_logits.clear();
    if (dir.empty() || tokens.empty() || expected_vocab == 0u) return false;
    const uint64_t h = hash_token_prefix(tokens.data(), tokens.size());
    const std::string path = logit_sidecar_path(dir, fingerprint, kv_mode, h, tokens.size());
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;

    char magic[8]{};
    uint64_t file_fp = 0u, file_h = 0u, file_csum = 0u;
    uint32_t file_kv_mode = 0u, tok_cnt = 0u, voc_cnt = 0u;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&file_fp), sizeof(file_fp));
    ifs.read(reinterpret_cast<char*>(&file_kv_mode), sizeof(file_kv_mode));
    ifs.read(reinterpret_cast<char*>(&file_h), sizeof(file_h));
    ifs.read(reinterpret_cast<char*>(&tok_cnt), sizeof(tok_cnt));
    ifs.read(reinterpret_cast<char*>(&voc_cnt), sizeof(voc_cnt));
    ifs.read(reinterpret_cast<char*>(&file_csum), sizeof(file_csum));
    if (!ifs || std::memcmp(magic, "EXLG0002", 8) != 0 || file_fp != fingerprint || file_kv_mode != kv_mode ||
        file_h != h || tok_cnt != tokens.size() || voc_cnt != expected_vocab) {
        return false;
    }
    std::vector<int32_t> file_toks(tok_cnt);
    ifs.read(reinterpret_cast<char*>(file_toks.data()),
             static_cast<std::streamsize>(file_toks.size() * sizeof(int32_t)));
    if (!ifs || file_toks != tokens) return false;

    out_logits.resize(expected_vocab);
    ifs.read(reinterpret_cast<char*>(out_logits.data()),
             static_cast<std::streamsize>(out_logits.size() * sizeof(float)));
    if (!ifs) {
        out_logits.clear();
        return false;
    }
    FastHash64 csum(0x517cc1b727220a95ull);
    csum.update_pod(file_fp);
    csum.update_pod(file_kv_mode);
    csum.update(file_toks.data(), file_toks.size() * sizeof(int32_t));
    csum.update(out_logits.data(), out_logits.size() * sizeof(float));
    if (csum.finish() != file_csum) {
        out_logits.clear();
        return false;
    }
    return true;
}

bool Qwen4Engine::configure_disk_prefix_cache(const DiskPrefixCacheOptions& opts,
                                              uint64_t model_fingerprint,
                                              std::string& err) {
    disk_cache_.close();
    disk_cache_dir_.clear();
    disk_cache_fingerprint_ = 0ull;
    disk_cache_kv_mode_ = 0u;
    has_stream_saved_ = false;
    last_stream_save_tokens_ = 0u;
    if (!opts.enabled()) return true;
    DiskPrefixCacheContext ctx;
    ctx.model_fingerprint = model_fingerprint;
    // Tag bit 0x100 for Phase 9B FP16 transposed GDN state so legacy FP32 disk entries never corrupt FP16 state!
    ctx.kv_mode = (q4_kv_ ? 1u : 0u) | (gdn_state_fp16_ ? 0x100u : 0u);
    ctx.state_bytes = state_zero_bytes_;
    ctx.kv_page_bytes = kv_page_bytes();
    ctx.dflash_ring_bytes = drafter_ ? drafter_->ring_checkpoint_bytes() : 0ull;
    ctx.check_dflash_bytes = true;
    if (!disk_cache_.open(opts, ctx, err)) return false;
    disk_cache_dir_ = opts.dir;
    disk_cache_fingerprint_ = model_fingerprint;
    disk_cache_kv_mode_ = ctx.kv_mode;
    return true;
}

bool Qwen4Engine::flush_disk_prefix_cache(std::string& err, uint32_t* out_flushed) {
    if (out_flushed) *out_flushed = 0u;
    if (!disk_cache_.enabled()) return true;

    uint32_t flushed = 0u;

    // 1. Capture live engine state into RAM (or force-flush streaming directly to disk above the elastic RAM budget).
    // Sleep and stop can run right after a failed request, before the next-request reset. Every forward
    // path commits prev_tok1_/prev_tok2_ before touching layer state and advances pos_/history only on
    // success, so a partial layer failure breaks this invariant: skip capture of such dirty live state.
    const size_t n_hist = history_tokens_.size();
    const bool live_clean = n_hist >= 2u && static_cast<size_t>(pos_) == n_hist &&
                            prev_tok1_ == history_tokens_[n_hist - 1u] &&
                            prev_tok2_ == history_tokens_[n_hist - 2u] && cuda_is_healthy();
    std::string live_err;
    bool live_ok = true;
    if (!last_req_aborted_ && !has_multimodal_history_ && !history_tokens_.empty() &&
        pos_ >= static_cast<int32_t>(disk_cache_.min_persist_tokens())) {
        bool stream_saved = false;
        if (!live_clean) {
            std::fprintf(stderr, "[extensa] prefix-cache: live state is not checkpoint-consistent, skipping capture\n");
        } else if (!save_checkpoint_entry(live_err, /*force_streaming_flush=*/true, &stream_saved)) {
            // Keep going: completed RAM checkpoints and logits are still valid and worth persisting.
            live_ok = false;
        }
        if (stream_saved) {
            ++flushed;
        }
    }

    // A replay without generated reasoning can only reuse the pre-decode boundary.
    // Save it before leaves so the prompt wins when the disk budget fits just one.
    bool prompt_saved = false;
    std::string prompt_err;
    const bool prompt_ok = flush_disk_prompt(radix_cache_, disk_cache_, prompt_err, prompt_saved);
    if (prompt_saved) ++flushed;

    // Persist the remaining non-superseded leaves.
    uint32_t leaf_flushed = 0u;
    std::string ferr;
    const bool ok = flush_radix_leaves_to_disk(radix_cache_, disk_cache_, ferr, &leaf_flushed,
                                               /*prune_superseded_ancestors=*/true);
    flushed += leaf_flushed;
    // Also persist raw 992 KB boundary logit sidecars for cached leaf checkpoints on disk!
    if (prefix_logit_cache_enabled() && !disk_cache_dir_.empty()) {
        for (const auto& le : prefix_logit_cache_.entries()) {
            if (le.tokens.size() >= disk_cache_.min_persist_tokens() && !le.logits.empty()) {
                std::string lerr;
                (void) prefix_logit_cache_.save_to_disk(disk_cache_dir_, disk_cache_fingerprint_,
                                                        le.tokens, le.logits.data(), le.logits.size(), lerr,
                                                        disk_cache_kv_mode_);
            }
        }
    }
    if (out_flushed) *out_flushed = flushed;
    if (flushed > 0u) {
        const auto rc = radix_cache_stats();
        std::fprintf(stderr,
                     "[extensa] prefix-cache: flushed %u checkpoint(s) to disk (%.1f / %.0f MiB used)\n",
                     flushed,
                     static_cast<double>(rc.disk_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(rc.disk_budget_bytes) / (1024.0 * 1024.0));
    }
    if (!live_ok || !prompt_ok || !ok) {
        err = !live_ok ? live_err : (prompt_ok ? ferr : prompt_err);
        return false;
    }
    return true;
}

uint32_t Qwen4Engine::kv_spill_pages() const {
    constexpr uint32_t page = kernels::QsaKvView::kPageTokens;
    const auto live = std::min(allocated_kv_pages_, (static_cast<uint32_t>(std::max(0, pos_)) + page - 1) / page);
    uint32_t spilled = 0;
    for (uint32_t i = 0; i < live; ++i) {
        const auto& p = kv_pages_[i];
        if (!p.in_vram && (p.host_ptr || p.nvme_slot >= 0)) ++spilled;
    }
    return spilled;
}

bool Qwen4Engine::save_checkpoint_entry(std::string& err, bool force_streaming_flush, bool* out_stream_saved,
                                        RadixPrefixCache::Role role, bool skip_disk_save) {
    using KV = kernels::QsaKvView;
    if (out_stream_saved) *out_stream_saved = false;
    if (has_multimodal_history_ || history_tokens_.empty() || pos_ <= 0) return true;
    if (!sync_commit_stream(err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;

    const uint32_t n_pages = (static_cast<uint32_t>(pos_) + KV::kPageTokens - 1u) / KV::kPageTokens;
    if (n_pages > allocated_kv_pages_) return true;

    const bool prompt = role == RadixPrefixCache::Role::Prompt;
    // Protect the new prompt as pending: if neither RAM nor disk admits it, the previous reusable
    // prompt keeps its protection. Successful disk saves/touches commit it inside DiskPrefixCache.
    struct PendingPrompt {
        DiskPrefixCache* disk;
        std::vector<int32_t> tokens;
        ~PendingPrompt() {
            if (disk) disk->drop_pending_prompt(tokens);
        }
    } pending{prompt && disk_cache_.enabled() ? &disk_cache_ : nullptr, {}};
    if (pending.disk) {
        pending.tokens = history_tokens_;
        disk_cache_.track_pending_prompt(pending.tokens);
    }

    auto make_ram_evict_cb = [&](const std::vector<int32_t>* pending_toks) {
        return [this, pending_toks](const PrefixCheckpoint& evicted, bool is_leaf) {
            std::string derr;
            if (!persist_evicted_ram_leaf(evicted, is_leaf, pending_toks, disk_cache_, derr)) {
                std::fprintf(stderr, "[extensa] prefix-cache eviction disk save warning: %s\n", derr.c_str());
            }
        };
    };

    const HostMemInfo hmem = query_host_mem_info();
    const uint64_t ram_cap = checkpoint_ram_cap_for(hmem);
    const uint64_t protect_cap = RadixPrefixCache::protect_cap_for(ram_cap);
    radix_cache_.evict_to_budget(kMaxCheckpoints, ram_cap, nullptr, make_ram_evict_cb(nullptr));
    // If this exact token sequence is already checkpointed in the Radix Tree, just bump its LRU!
    if (PrefixCheckpoint* existing = radix_cache_.find_exact(history_tokens_)) {
        if (prompt) disk_cache_.commit_prompt(history_tokens_);
        radix_cache_.protect(role, existing, protect_cap);
        existing->last_used_seq = radix_cache_.next_lru();
        if (!skip_disk_save && disk_cache_.enabled() && !disk_cache_.is_lazy_write_mode() &&
            existing->tokens.size() >= disk_cache_.min_persist_tokens()) {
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
    const uint64_t new_bytes = state_zero_bytes_ + static_cast<uint64_t>(new_pages) * page_bytes +
                               (drafter_ ? drafter_->ring_checkpoint_bytes() : 0ull);

    uint64_t reserve_cap = ram_cap;
    bool fits_ram =
        (new_bytes <= ram_cap) &&
        (hmem.total_bytes == 0 || hmem.available_bytes + hmem.swap_free_bytes >= new_bytes + (512ull << 20));
    bool elastic_admitted = false;
    uint64_t elastic_min_os_reserve = 0ull;
    if (!fits_ram && new_bytes > ram_cap && hmem.total_bytes > 0) {
        // Elastic per-snapshot admission: admit a large KV snapshot (e.g. 200K INT8 ~2 GiB) above
        // the steady-state budget iff physical RAM holds it plus a strict OS reserve, capped at
        // kMaxHighMemCheckpointRamBytes. Do NOT evict before acquiring shared ancestor pages into `cp`;
        // radix_cache_.reserve() will evict only what is needed using the true retained-byte union.
        elastic_min_os_reserve =
            std::max<uint64_t>(2ull << 30, (hmem.total_bytes * 6ull) / 100ull);
        if (hmem.available_bytes >= new_bytes + elastic_min_os_reserve &&
            hmem.available_bytes + hmem.swap_free_bytes >= new_bytes + (1ull << 30)) {
            const uint64_t avail_above_reserve = hmem.available_bytes - elastic_min_os_reserve;
            const uint64_t bounded_elastic_cap =
                std::min<uint64_t>(kMaxHighMemCheckpointRamBytes, std::max<uint64_t>(ram_cap, avail_above_reserve));
            if (new_bytes <= bounded_elastic_cap) {
                reserve_cap = bounded_elastic_cap;
                fits_ram = true;
                elastic_admitted = true;
            }
        }
    }
    const uint64_t eff_protect_cap = RadixPrefixCache::protect_cap_for(reserve_cap);
    auto stream_live = [&]() -> bool {
        if (skip_disk_save) return true;
        if (role != RadixPrefixCache::Role::Optional)
            std::fprintf(stderr, "[extensa] prefix-cache: no RAM admission for checkpoint at %d\n", pos_);
        // Phase 13A + v3: Stream large checkpoints (above the elastic RAM budget, e.g. 256K-1M) directly from live
        // kv_pages_ to NVMe DiskPrefixCache using 1 reusable page buffer (0 RAM doubling!).
        // In lazy mode, throttle active streaming saves to at most once per >= 16,384 new tokens AND >= 60s
        // (bypassed on --idle-sleep/shutdown via force_streaming_flush=true).
        if (disk_cache_.enabled() && history_tokens_.size() >= disk_cache_.min_persist_tokens()) {
            const auto now = std::chrono::steady_clock::now();
            const int64_t elapsed_sec =
                has_stream_saved_
                    ? std::chrono::duration_cast<std::chrono::seconds>(now - last_stream_save_time_).count()
                    : 0;
            if (!prompt && should_throttle_streaming_disk_save(disk_cache_.write_mode(), force_streaming_flush, has_stream_saved_,
                                                    static_cast<uint32_t>(history_tokens_.size()),
                                                    last_stream_save_tokens_, elapsed_sec, kLazyStreamMinNewTokens,
                                                    kLazyStreamMinIntervalSec)) {
                return true;
            }
            if (!disk_cache_.touch_if_present(history_tokens_)) {
                const uint32_t ext_pages =
                    std::min<uint32_t>(n_pages, static_cast<uint32_t>(history_tokens_.size() / KV::kPageTokens));
                const uint64_t est_file_bytes =
                    128ull + static_cast<uint64_t>(history_tokens_.size()) * sizeof(int32_t) + state_zero_bytes_ +
                    (drafter_ ? drafter_->ring_checkpoint_bytes() : 0ull) +
                    static_cast<uint64_t>(ext_pages) * sizeof(uint64_t) +
                    static_cast<uint64_t>(n_pages) * page_bytes;
                if (est_file_bytes <= disk_cache_.disk_budget_bytes()) {
                    std::vector<uint8_t> state_buf(state_zero_bytes_);
                    if (!cuda_copy_d2h_async(state_buf.data(), d_state_base_, state_zero_bytes_, stream_, err)) {
                        return false;
                    }
                    std::vector<uint8_t> dflash_buf;
                    if (drafter_) {
                        if (!drafter_->flush_pending_commit(stream_, err)) return false;
                        if (!drafter_->save_ring_checkpoint(dflash_buf, stream_, err)) return false;
                    }
                    if (!cuda_stream_sync(stream_, err)) return false;

                    DiskCheckpointMeta meta;
                    meta.tokens = &history_tokens_;
                    meta.pos = pos_;
                    meta.prev_tok1 = prev_tok1_;
                    meta.prev_tok2 = prev_tok2_;
                    meta.state_bytes = &state_buf;
                    meta.dflash_ring_bytes = &dflash_buf;
                    meta.kv_pages = n_pages;
                    meta.kv_page_bytes = page_bytes;

                    std::string derr;
                    bool saved = false;
                    if (!disk_cache_.save_streaming(
                            meta,
                            [&](uint32_t p, uint8_t* dst, uint64_t /*pbytes*/, std::string& perr) -> bool {
                                return read_live_kv_page(p, dst, perr);
                            },
                            derr, &saved)) {
                        std::fprintf(stderr, "[extensa] prefix-cache streaming disk save warning: %s\n", derr.c_str());
                    } else if (saved) {
                        has_stream_saved_ = true;
                        last_stream_save_tokens_ = static_cast<uint32_t>(history_tokens_.size());
                        last_stream_save_time_ = now;
                        (void) disk_cache_.prune_superseded_ancestors(history_tokens_);
                        if (out_stream_saved) *out_stream_saved = true;
                    }
                }
            }
        }
        return true;
    };
    if (!fits_ram) return stream_live();

    auto cp = std::make_unique<PrefixCheckpoint>();
    cp->tokens = history_tokens_;
    cp->pos = pos_;
    cp->prev_tok1 = prev_tok1_;
    cp->prev_tok2 = prev_tok2_;
    cp->last_used_seq = radix_cache_.next_lru();
    cp->rope_delta = rope_delta_;
    cp->kv_pages = n_pages;
    cp->kv_page_data.resize(n_pages);
    for (uint32_t p = 0; p < shared_full_pages; ++p) {
        cp->kv_page_data[p] = parent_cp->kv_page_data[p];  // ZERO copy, ZERO extra RAM!
    }
    if (!radix_cache_.reserve(*cp, new_bytes, role, kMaxCheckpoints, reserve_cap, make_ram_evict_cb(&history_tokens_))) {
        if (prompt) return stream_live();
        if (role != RadixPrefixCache::Role::Optional)
            std::fprintf(stderr, "[extensa] prefix-cache: insufficient RAM for protected checkpoint at %d\n", pos_);
        return true;
    }
    if (elastic_admitted && profile_) {
        std::fprintf(stderr,
                     "[extensa] prefix-cache: elastic RAM admission for %.0f MiB checkpoint "
                     "(cap %.0f MiB, avail phys %.0f MiB, reserve floor %.0f MiB)\n",
                     static_cast<double>(new_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(reserve_cap) / (1024.0 * 1024.0),
                     static_cast<double>(hmem.available_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(elastic_min_os_reserve) / (1024.0 * 1024.0));
    }
    cp->state_bytes.resize(state_zero_bytes_);
    if (!cuda_copy_d2h_async(cp->state_bytes.data(), d_state_base_, state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->flush_pending_commit(stream_, err)) return false;
        if (!drafter_->save_ring_checkpoint(cp->dflash_ring_bytes, stream_, err)) return false;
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
            } else if (kv_pages_[p].idx_host_ptr != nullptr) {
                const auto* idx_src = static_cast<const uint8_t*>(kv_pages_[p].idx_host_ptr);
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    std::memcpy(pg->data() + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                                idx_src + static_cast<size_t>(ql) * idx_layer_stride,
                                static_cast<size_t>(idx_layer_stride));
                }
            }
        } else if (kv_pages_[p].nvme_slot >= 0) {
            if (!read_live_kv_page(p, pg->data(), err)) return false;
        } else {
            err = "KV page missing backing store during checkpoint save";
            return false;
        }
        cp->kv_page_data[p] = std::move(pg);
    }
    if (!cuda_stream_sync(stream_, err)) return false;

    PrefixCheckpoint* stored = radix_cache_.insert(std::move(cp));
    if (prompt && stored) disk_cache_.commit_prompt(stored->tokens);
    radix_cache_.protect(role, stored, eff_protect_cap);
    // Lazy write-back (default): keep in RAM only during active turns (0 SSD writes!).
    // Eager mode (EXTENSA_PREFIX_CACHE_WRITE_MODE=eager): persist immediately per turn for testing/rollback.
    if (!skip_disk_save && stored && disk_cache_.enabled() && !disk_cache_.is_lazy_write_mode() &&
        stored->tokens.size() >= disk_cache_.min_persist_tokens()) {
        std::string derr;
        if (!disk_cache_.save(*stored, derr)) {
            std::fprintf(stderr, "[extensa] prefix-cache disk save warning: %s\n", derr.c_str());
        }
    }
    return true;
}

PrefixCheckpoint* Qwen4Engine::find_longest_multimodal_checkpoint(const std::vector<int32_t>& prompt,
                                                                  const std::vector<ImageSpanKey>& prompt_spans,
                                                                  bool allow_exact) {
    if (prompt.empty() || multimodal_checkpoints_.empty()) return nullptr;
    PrefixCheckpoint* best = nullptr;
    for (auto& cp : multimodal_checkpoints_) {
        if (!cp || cp->tokens.empty() || cp->image_spans.empty()) continue;
        const size_t len = cp->tokens.size();
        if (len > prompt.size() || (!allow_exact && len == prompt.size())) continue;
        if (best && len <= best->tokens.size()) continue;
        if (!std::equal(cp->tokens.begin(), cp->tokens.end(), prompt.begin())) continue;
        if (!image_spans_match_prefix(cp->image_spans, prompt_spans, len)) continue;
        best = cp.get();
    }
    if (best) {
        best->last_used_seq = radix_cache_.next_lru();
    }
    return best;
}

bool Qwen4Engine::save_multimodal_checkpoint_entry(std::string& err, bool prompt_end) {
    using KV = kernels::QsaKvView;
    if (!has_multimodal_history_ || history_tokens_.empty() || pos_ <= 0 || history_image_spans_.empty()) {
        return true;
    }
    if (!sync_commit_stream(err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;

    const uint32_t n_pages = (static_cast<uint32_t>(pos_) + KV::kPageTokens - 1u) / KV::kPageTokens;
    if (n_pages > allocated_kv_pages_) return true;

    // If this exact multimodal prefix is already checkpointed, just bump its LRU!
    for (auto& existing : multimodal_checkpoints_) {
        if (existing && existing->tokens.size() == history_tokens_.size() &&
            existing->image_spans == history_image_spans_ &&
            std::equal(existing->tokens.begin(), existing->tokens.end(), history_tokens_.begin())) {
            existing->last_used_seq = radix_cache_.next_lru();
            if (prompt_end) multimodal_prompt_ = existing.get();
            return true;
        }
    }

    // Deduplicate completed 1,024-token KV pages against the deepest matching ancestor checkpoint
    // in either multimodal_checkpoints_ or pure-text radix_cache_ (strictly before first vision token).
    PrefixCheckpoint* parent_cp = find_longest_multimodal_checkpoint(history_tokens_, history_image_spans_, false);
    const size_t first_img = history_image_spans_.front().start_pos;
    if (first_img > 0u) {
        std::vector<int32_t> text_prefix(history_tokens_.begin(),
                                         history_tokens_.begin() + static_cast<ptrdiff_t>(first_img));
        PrefixCheckpoint* text_parent = radix_cache_.find_longest_prefix(text_prefix, /*allow_exact=*/true);
        if (text_parent && (!parent_cp || text_parent->tokens.size() > parent_cp->tokens.size())) {
            parent_cp = text_parent;
        }
    }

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
        (hmem.available_bytes > 0 && hmem.available_bytes < (4ull << 30))
            ? RadixPrefixCache::kLowMemoryCap : kMaxCheckpointRamBytes;
    const bool fits_ram =
        (new_bytes <= ram_cap) &&
        (hmem.total_bytes == 0 || hmem.available_bytes + hmem.swap_free_bytes >= new_bytes + (512ull << 20));
    if (!fits_ram) return true;

    // Enforce small multimodal RAM cap (evict oldest multimodal entry when full, never touching parent_cp).
    while (multimodal_checkpoints_.size() >= kMaxMultimodalCheckpoints) {
        size_t victim = multimodal_checkpoints_.size();
        uint64_t oldest_seq = UINT64_MAX;
        for (size_t i = 0; i < multimodal_checkpoints_.size(); ++i) {
            auto& c = multimodal_checkpoints_[i];
            if (!c || c.get() == parent_cp || c.get() == multimodal_prompt_) continue;
            if (c->last_used_seq < oldest_seq) {
                oldest_seq = c->last_used_seq;
                victim = i;
            }
        }
        if (victim >= multimodal_checkpoints_.size()) break;
        multimodal_checkpoints_.erase(multimodal_checkpoints_.begin() + static_cast<ptrdiff_t>(victim));
    }

    auto cp = std::make_unique<PrefixCheckpoint>();
    cp->tokens = history_tokens_;
    cp->pos = pos_;
    cp->rope_delta = rope_delta_;
    cp->prev_tok1 = prev_tok1_;
    cp->prev_tok2 = prev_tok2_;
    cp->image_spans = history_image_spans_;
    cp->last_used_seq = radix_cache_.next_lru();
    cp->state_bytes.resize(state_zero_bytes_);
    if (!cuda_copy_d2h_async(cp->state_bytes.data(), d_state_base_, state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->flush_pending_commit(stream_, err)) return false;
        if (!drafter_->save_ring_checkpoint(cp->dflash_ring_bytes, stream_, err)) return false;
    }
    cp->kv_pages = n_pages;
    cp->kv_page_data.resize(n_pages);
    for (uint32_t p = 0; p < shared_full_pages; ++p) {
        cp->kv_page_data[p] = parent_cp->kv_page_data[p];
    }
    for (uint32_t p = shared_full_pages; p < n_pages; ++p) {
        auto pg = std::make_shared<std::vector<uint8_t>>(page_bytes);
        if (kv_pages_[p].in_vram) {
            if (!cuda_copy_d2h_async(pg->data(), kv_pages_[p].dev_ptr, page_bytes, stream_, err)) return false;
        } else if (kv_pages_[p].host_ptr) {
            std::memcpy(pg->data(), kv_pages_[p].host_ptr, page_bytes);
            if (kv_pages_[p].idx_vram_ptr != nullptr) {
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    const uint8_t* src_idx = kv_pages_[p].idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
                    uint8_t* dst_idx = pg->data() + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                    if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) return false;
                }
            } else if (kv_pages_[p].idx_host_ptr != nullptr) {
                const auto* idx_src = static_cast<const uint8_t*>(kv_pages_[p].idx_host_ptr);
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    std::memcpy(pg->data() + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                                idx_src + static_cast<size_t>(ql) * idx_layer_stride,
                                static_cast<size_t>(idx_layer_stride));
                }
            }
        } else if (kv_pages_[p].nvme_slot >= 0) {
            if (!read_live_kv_page(p, pg->data(), err)) return false;
        } else {
            err = "KV page missing backing store during checkpoint save";
            return false;
        }
        cp->kv_page_data[p] = std::move(pg);
    }
    if (!cuda_stream_sync(stream_, err)) return false;

    if (prompt_end) multimodal_prompt_ = cp.get();
    multimodal_checkpoints_.push_back(std::move(cp));
    return true;
}

bool Qwen4Engine::try_restore_disk_prefix(const std::vector<int32_t>& prompt,
                                          bool allow_exact,
                                          uint32_t min_len_exclusive,
                                          uint32_t& out_restored_tokens,
                                          std::string& err,
                                          uint32_t sys_hint,
                                          bool full_prompt) {
    using KV = kernels::QsaKvView;
    out_restored_tokens = 0u;
    if (!disk_cache_.enabled() || prompt.empty()) return false;
    const size_t longest_disk_n = disk_cache_.find_longest_prefix_len(prompt, allow_exact);
    if (longest_disk_n <= min_len_exclusive) {
        if (profile_) {
            std::fprintf(stderr, "[extensa] disk restore skip: longest manifest prefix=%zu (min_excl=%u, prompt=%zu)\n",
                         longest_disk_n, min_len_exclusive, prompt.size());
        }
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const HostMemInfo hmem = query_host_mem_info();
    const uint64_t ram_cap = checkpoint_ram_cap_for(hmem);
    const uint64_t protect_cap = RadixPrefixCache::protect_cap_for(ram_cap);
    const uint64_t cand_file_bytes = disk_cache_.find_longest_prefix_file_bytes(prompt, allow_exact);
    const bool use_streaming =
        (cand_file_bytes > ram_cap) ||
        (hmem.total_bytes > 0 && hmem.available_bytes + hmem.swap_free_bytes < cand_file_bytes + (512ull << 20));

    if (use_streaming) {
        // Phase 13A: Stream large disk checkpoints (above the RAM budget) directly into live kv_pages_ (0 RAM doubling!).
        DiskCheckpointHeaderInfo info{};
        std::string derr;
        uint64_t file_bytes = 0;
        bool touched_live = false;
        double prep_ms = 0.0, cons_total_ms = 0.0, cons_vram_ms = 0.0, cons_host_ms = 0.0, cons_nvme_ms = 0.0;
        uint32_t n_vram = 0u, n_host = 0u, n_nvme = 0u;
        uint32_t expected_stream_pages = 0u;
        uint32_t written_stream_pages = 0u;
        std::vector<uint8_t> stream_page_seen;
        const auto t_load0 = std::chrono::steady_clock::now();
        const bool ok = disk_cache_.load_longest_prefix_streaming(
            prompt, allow_exact,
            [&](const DiskCheckpointHeaderInfo& hdr_info, std::string& perr) -> bool {
                auto now_tp = []() { return std::chrono::steady_clock::now(); };
                auto elapsed_ms = [](auto b, auto e) {
                    return std::chrono::duration<double, std::milli>(e - b).count();
                };
                const auto tp_start = now_tp();
                struct PrepGuard {
                    std::chrono::steady_clock::time_point b;
                    double& out;
                    ~PrepGuard() {
                        out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b).count();
                    }
                } pg{tp_start, prep_ms};
                const uint32_t need_pages =
                    hdr_info.pos > 0 ? ((static_cast<uint32_t>(hdr_info.pos) + KV::kPageTokens - 1u) / KV::kPageTokens)
                                     : 0u;
                if (hdr_info.tokens.size() <= min_len_exclusive || hdr_info.pos <= 0 ||
                    hdr_info.state_bytes.size() != state_zero_bytes_ || hdr_info.kv_pages != need_pages ||
                    (need_pages > 0u && hdr_info.kv_page_bytes != kv_page_bytes())) {
                    perr = "invalid streaming checkpoint metadata";
                    return false;
                }
                expected_stream_pages = need_pages;
                written_stream_pages = 0u;
                stream_page_seen.assign(need_pages, 0u);
                touched_live = true;
                if (!sync_commit_stream(perr)) return false;
                if (!flush_deferred_borrowed_slots(perr)) return false;
                const auto t1 = now_tp();
                if (!release_kv_pages(perr, /*reclaim_host_pool=*/false)) return false;
                const auto t2 = now_tp();
                if (hdr_info.pos > 0) {
                    if (!ensure_kv_pages(static_cast<uint32_t>(hdr_info.pos), perr,
                                         /*allow_spill_unwritten=*/true, /*for_full_restore=*/true)) {
                        return false;
                    }
                }
                const auto t3 = now_tp();
                trim_host_kv_pool(0u);
                const auto t4 = now_tp();
                if (!cuda_copy_h2d_async(d_state_base_, hdr_info.state_bytes.data(), state_zero_bytes_, stream_, perr)) {
                    return false;
                }
                if (drafter_) {
                    if (!drafter_->restore_ring_checkpoint(hdr_info.dflash_ring_bytes, stream_, perr)) return false;
                }
                if (!cuda_stream_sync(stream_, perr)) return false;
                if (profile_) {
                    const auto t5 = now_tp();
                    std::fprintf(stderr,
                                 "[extensa] prepare breakdown: sync_borrow=%.1f release_kv=%.1f ensure_kv=%.1f "
                                 "trim_host_pool=%.1f state+draft=%.1f ms\n",
                                 elapsed_ms(tp_start, t1), elapsed_ms(t1, t2), elapsed_ms(t2, t3),
                                 elapsed_ms(t3, t4), elapsed_ms(t4, t5));
                }
                return true;
            },
            [&](uint32_t p, const uint8_t* src, uint64_t pbytes, std::string& cerr) -> bool {
                if (p >= expected_stream_pages || pbytes != kv_page_bytes() || stream_page_seen[p] != 0u) {
                    cerr = "streaming checkpoint page index or size mismatch";
                    return false;
                }
                if (!profile_) {
                    if (!write_live_kv_page(p, src, cerr)) return false;
                    stream_page_seen[p] = 1u;
                    ++written_stream_pages;
                    return true;
                }
                const auto tcb = std::chrono::steady_clock::now();
                int kind = 1;  // 0=vram, 1=host, 2=nvme
                if (p < kv_pages_.size()) {
                    if (kv_pages_[p].in_vram) kind = 0;
                    else if (kv_pages_[p].host_ptr == nullptr && kv_pages_[p].nvme_slot >= 0) kind = 2;
                }
                const bool wok = write_live_kv_page(p, src, cerr);
                const double c_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcb).count();
                cons_total_ms += c_ms;
                if (kind == 0) { cons_vram_ms += c_ms; ++n_vram; }
                else if (kind == 2) { cons_nvme_ms += c_ms; ++n_nvme; }
                else { cons_host_ms += c_ms; ++n_host; }
                if (wok) {
                    stream_page_seen[p] = 1u;
                    ++written_stream_pages;
                }
                return wok;
            },
            info, derr, &file_bytes);
        const double load_call_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

        if (!ok || info.tokens.size() <= min_len_exclusive || written_stream_pages != expected_stream_pages) {
            if (ok && written_stream_pages != expected_stream_pages) {
                derr = "incomplete streaming checkpoint restore";
            }
            if (!derr.empty()) {
                std::fprintf(stderr, "[extensa] disk restore streaming failed: %s\n", derr.c_str());
            } else if (!err.empty()) {
                std::fprintf(stderr, "[extensa] disk restore consumer failed: %s\n", err.c_str());
            }
            if (touched_live) {
                std::string reset_err;
                if (!reset(reset_err) && err.empty()) err = reset_err;
            }
            return false;
        }

        history_tokens_ = std::move(info.tokens);
        ngram_rebuild();
        pos_ = info.pos;
        rope_delta_ = 0;
        has_multimodal_history_ = false;
        history_image_spans_.clear();
        prev_tok1_ = info.prev_tok1;
        prev_tok2_ = info.prev_tok2;
        if (drafter_) {
            drafter_->reset_supplement();
            drafter_->add_supplement_tokens(history_tokens_.data(), static_cast<uint32_t>(history_tokens_.size()));
        }
        draft_oov_rej_ = 0;
        draft_oov_rounds_ = 0;
        round_decode_hits_ = 0;
        round_decode_misses_ = 0;
        decode_miss_ema_ = 0.25f;

        if (full_prompt && history_tokens_ == prompt) track_disk_prompt(disk_cache_, prompt);
        out_restored_tokens = static_cast<uint32_t>(history_tokens_.size());
        const double restore_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[extensa] prefix-cache: streamed %u tokens from disk (%.1f MiB in %.1f ms)\n",
                     out_restored_tokens, static_cast<double>(file_bytes) / (1024.0 * 1024.0), restore_ms);
        if (profile_) {
            std::fprintf(stderr,
                         "[extensa] restore breakdown: prepare=%.1f ms, consumer_write=%.1f ms "
                         "(vram %u pages=%.1f ms, host %u pages=%.1f ms, nvme %u pages=%.1f ms), "
                         "load_call=%.1f ms, prefetch_wait_overhead=%.1f ms\n",
                         prep_ms, cons_total_ms, n_vram, cons_vram_ms, n_host, cons_host_ms, n_nvme, cons_nvme_ms,
                         load_call_ms, load_call_ms - prep_ms - cons_total_ms);
        }
        return true;
    }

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

    // Restore GPU/KV state first; keep in RAM Radix Tree when it fits within the RAM cap.
    if (!restore_checkpoint_entry(*disk_cp, err)) {
        return false;
    }

    if (full_prompt && disk_cp->tokens == prompt) track_disk_prompt(disk_cache_, prompt);
    out_restored_tokens = static_cast<uint32_t>(disk_cp->tokens.size());
    const double restore_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[extensa] prefix-cache: restored %u tokens from disk (%.1f MiB in %.1f ms)\n",
                 out_restored_tokens, static_cast<double>(file_bytes) / (1024.0 * 1024.0), restore_ms);

    if (new_bytes <= ram_cap &&
        (hmem.total_bytes == 0 || hmem.available_bytes + hmem.swap_free_bytes >= new_bytes + (512ull << 20))) {
        auto on_ram_evict = [this](const PrefixCheckpoint& evicted, bool is_leaf) {
            std::string ederr;
            if (!persist_evicted_ram_leaf(evicted, is_leaf, nullptr, disk_cache_, ederr)) {
                std::fprintf(stderr, "[extensa] prefix-cache eviction disk save warning: %s\n", ederr.c_str());
            }
        };
        using Role = RadixPrefixCache::Role;
        const auto role = full_prompt && disk_cp->tokens.size() == prompt.size() ? Role::Prompt
                        : disk_cp->tokens.size() == sys_hint ? Role::System : Role::Optional;
        radix_cache_.evict_to_budget(kMaxCheckpoints, ram_cap, nullptr, on_ram_evict);
        if (radix_cache_.reserve(*disk_cp, 0, role, kMaxCheckpoints, ram_cap, on_ram_evict)) {
            disk_cp->last_used_seq = radix_cache_.next_lru();
            radix_cache_.protect(role, radix_cache_.insert(std::move(disk_cp)), protect_cap);
        }
    }
    return true;
}

bool Qwen4Engine::restore_checkpoint_entry(PrefixCheckpoint& cp, std::string& err) {
    using KV = kernels::QsaKvView;
    const uint64_t page_bytes = kv_page_bytes();
    const uint32_t expected_pages =
        cp.pos > 0 ? ((static_cast<uint32_t>(cp.pos) + KV::kPageTokens - 1u) / KV::kPageTokens) : 0u;
    if (cp.pos < 0 || cp.state_bytes.size() != state_zero_bytes_ || cp.kv_pages != expected_pages ||
        cp.kv_page_data.size() != cp.kv_pages) {
        err = "invalid checkpoint entry";
        return false;
    }
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        if (!cp.kv_page_data[p] || cp.kv_page_data[p]->size() != page_bytes) {
            err = "corrupted checkpoint KV page";
            return false;
        }
    }
    if (!sync_commit_stream(err)) return false;
    if (!flush_deferred_borrowed_slots(err)) return false;

    auto fail_and_reset = [&]() -> bool {
        std::string reset_err;
        if (!reset(reset_err) && !reset_err.empty()) {
            err += "; reset failed: " + reset_err;
        }
        return false;
    };

    if (!release_kv_pages(err, /*reclaim_host_pool=*/false)) return fail_and_reset();
    if (cp.pos > 0) {
        if (!ensure_kv_pages(static_cast<uint32_t>(cp.pos), err,
                             /*allow_spill_unwritten=*/true, /*for_full_restore=*/true)) {
            return fail_and_reset();
        }
        if (allocated_kv_pages_ < cp.kv_pages) {
            err = "checkpoint restore allocated fewer KV pages than expected";
            return fail_and_reset();
        }
    }
    // Phase 13A: Immediately return any excess pinned host KV pages left over from a longer previous run!
    trim_host_kv_pool(0u);

    if (!cuda_copy_h2d_async(d_state_base_, cp.state_bytes.data(), state_zero_bytes_, stream_, err)) {
        return fail_and_reset();
    }
    if (drafter_) {
        if (!drafter_->restore_ring_checkpoint(cp.dflash_ring_bytes, stream_, err)) return fail_and_reset();
    }
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        const uint8_t* page_src = cp.kv_page_data[p]->data();
        if (kv_pages_[p].in_vram) {
            if (!cuda_copy_h2d_async(kv_pages_[p].dev_ptr, page_src, page_bytes, stream_, err)) {
                return fail_and_reset();
            }
        } else if (kv_pages_[p].host_ptr) {
            std::memcpy(kv_pages_[p].host_ptr, page_src, page_bytes);
            if (kv_pages_[p].idx_vram_ptr != nullptr) {
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    const uint8_t* src_idx = page_src +
                                             static_cast<size_t>(ql) * layer_stride + idx_pool_off;
                    uint8_t* dst_idx = kv_pages_[p].idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
                    if (!cuda_copy_h2d_async(dst_idx, src_idx, idx_layer_stride, stream_, err)) {
                        return fail_and_reset();
                    }
                }
            } else if (kv_pages_[p].idx_host_ptr != nullptr) {
                auto* idx_dst = static_cast<uint8_t*>(kv_pages_[p].idx_host_ptr);
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    std::memcpy(idx_dst + static_cast<size_t>(ql) * idx_layer_stride,
                                page_src + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                                static_cast<size_t>(idx_layer_stride));
                }
            }
        } else if (kv_pages_[p].nvme_slot >= 0) {
            if (!write_live_kv_page(p, page_src, err)) return fail_and_reset();
        } else {
            err = "live KV page has no backing storage during checkpoint restore";
            return fail_and_reset();
        }
    }
    if (!cuda_stream_sync(stream_, err)) return fail_and_reset();

    // Commit live logical history ONLY after all state, KV pages, and indexer slices are fully restored.
    history_tokens_ = cp.tokens;
    ngram_rebuild();
    pos_ = cp.pos;
    rope_delta_ = cp.rope_delta;
    has_multimodal_history_ = !cp.image_spans.empty();
    history_image_spans_ = cp.image_spans;
    prev_tok1_ = cp.prev_tok1;
    prev_tok2_ = cp.prev_tok2;
    cp.last_used_seq = radix_cache_.next_lru();
    if (drafter_) {
        drafter_->reset_supplement();
        drafter_->add_supplement_tokens(history_tokens_.data(), static_cast<uint32_t>(history_tokens_.size()));
    }
    draft_oov_rej_ = 0;
    draft_oov_rounds_ = 0;
    round_decode_hits_ = 0;
    round_decode_misses_ = 0;
    decode_miss_ema_ = 0.25f;
    return true;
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

server::CompactPrefixStatus Qwen4Engine::compact_prefix(const std::vector<int32_t>& base_tokens,
                                                        const std::vector<int32_t>& suffix_tokens,
                                                        CancelCheck cancel,
                                                        bool& out_engine_dirty,
                                                        std::string& err) {
    using Status = server::CompactPrefixStatus;
    out_engine_dirty = false;
    err.clear();

    if (cancel.is_cancelled()) return Status::Preempted;
    if (has_multimodal_history_ || !cuda_is_healthy() || base_tokens.empty() || suffix_tokens.empty()) {
        return Status::Skipped;
    }
    if (base_tokens.size() >= max_ctx_ || suffix_tokens.size() >= max_ctx_ - base_tokens.size()) {
        return Status::Skipped;
    }

    std::vector<int32_t> target_tokens;
    target_tokens.reserve(base_tokens.size() + suffix_tokens.size());
    target_tokens.insert(target_tokens.end(), base_tokens.begin(), base_tokens.end());
    target_tokens.insert(target_tokens.end(), suffix_tokens.begin(), suffix_tokens.end());

    // Already compacted in RAM radix cache or already live at the exact compacted prefix.
    if (radix_cache_.find_exact(target_tokens) != nullptr) {
        return Status::Skipped;
    }
    if (history_tokens_.size() == target_tokens.size() &&
        static_cast<size_t>(pos_) == target_tokens.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), target_tokens.begin())) {
        return Status::Skipped;
    }

    PrefixCheckpoint* base_cp = radix_cache_.find_exact(base_tokens);
    if (!base_cp) {
        return Status::Skipped;
    }

    // Park the uncompacted live branch in RAM (deduped against base_cp, ~3 ms, 0 disk writes)
    // before restoring base_cp so clients that resend reasoning on Turn 2 keep fast radix restore
    // instead of replaying Turn 1 from base_cp!
    const bool already_at_base =
        (history_tokens_.size() == base_tokens.size() &&
         static_cast<size_t>(pos_) == base_tokens.size() &&
         std::equal(history_tokens_.begin(), history_tokens_.end(), base_tokens.begin()));
    if (!already_at_base) {
        if (!last_req_aborted_ && history_tokens_.size() > base_tokens.size() &&
            static_cast<size_t>(pos_) == history_tokens_.size()) {
            std::string perr;
            if (!save_checkpoint_entry(perr, /*force_streaming_flush=*/false, nullptr,
                                       RadixPrefixCache::Role::Optional, /*skip_disk_save=*/true)) {
                err = perr.empty() ? "failed to park live branch before compaction" : perr;
                last_req_aborted_ = true;
                out_engine_dirty = true;
                return Status::Error;
            }
            if (cancel.is_cancelled()) {
                return Status::Preempted;
            }
            // If RAM admission declined parking the uncompacted live branch (e.g. low host memory),
            // keep the live branch intact rather than overwriting it without a RAM fallback.
            if (radix_cache_.find_exact(history_tokens_) == nullptr) {
                return Status::Skipped;
            }
            base_cp = radix_cache_.find_exact(base_tokens);
            if (!base_cp) {
                return Status::Skipped;
            }
        }
        if (!restore_checkpoint_entry(*base_cp, err)) {
            last_req_aborted_ = true;
            out_engine_dirty = true;
            return Status::Error;
        }
        last_req_aborted_ = false;
    }

    // If preempted right after restore, live state is 100% clean at base_tokens (ready for instant continuation!).
    if (cancel.is_cancelled()) {
        return Status::Preempted;
    }

    // Forward ONLY the stripped Turn-2 assistant suffix (exact GDN/QSA/DFlash2 state, no lm_head needed).
    bool cancelled = false;
    if (!forward_batch(suffix_tokens.data(), static_cast<uint32_t>(suffix_tokens.size()),
                       /*compute_last_logits=*/false, err, cancel, &cancelled)) {
        // Live state may have been partially mutated mid-layer; reset cleanly so no partial state can leak.
        // The pre-<think> base_cp remains intact and protected in radix_cache_.
        std::string rerr;
        if (!reset(rerr)) {
            last_req_aborted_ = true;
            out_engine_dirty = true;
            err = rerr.empty() ? "post-cancel engine reset failed" : ("post-cancel engine reset failed: " + rerr);
            return Status::Error;
        }
        return cancelled ? Status::Preempted : Status::Error;
    }

    // If a new request arrived just as forward_batch finished, keep the completed live state in VRAM
    // (Turn 2 gets instant zero-copy live continuation!) and skip D2H checkpointing to minimize latency.
    if (cancel.is_cancelled()) {
        return Status::Compacted;
    }

    // Store as Optional leaf so base_cp stays Role::Prompt-protected while sharing all completed KV pages!
    if (!save_checkpoint_entry(err, /*force_streaming_flush=*/false, nullptr, RadixPrefixCache::Role::Optional)) {
        last_req_aborted_ = true;
        out_engine_dirty = true;
        return Status::Error;
    }
    return Status::Compacted;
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

    // Guard untrusted profile scores against NaN/Inf/negative before sorting (P1 #12).
    for (float& s : scores) {
        if (!std::isfinite(s) || s < 0.0f) s = 0.0f;
    }

    // Sort all 10,240 experts by descending historical frequency (skipping rare SC6 CPU-only outliers!)
    std::vector<uint32_t> order;
    order.reserve(S::kTotalExperts);
    for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
        if (!w_->is_expert_cpu_only(gid)) order.push_back(gid);
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

    const uint32_t n_slots = active_expert_slots_;
    uint32_t to_load = 0;
    while (to_load < n_slots && to_load < order.size() && scores[order[to_load]] > 0.0f) ++to_load;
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
    const uint64_t slot_bytes = w_->expert_layout.slot_bytes;

    // --expert-store mmap (MADV_RANDOM): pipeline readahead with a bounded sliding window (~54 MiB)
    // so large warm caches do not over-prefetch and evict early pages before the copy loop reaches them.
    const bool file_backed = w_->pinned_experts.is_file_backed();
    constexpr uint32_t kWarmLookahead = 32u;
    if (file_backed) {
        const uint32_t init_n = std::min(to_load, kWarmLookahead);
        for (uint32_t slot = 0; slot < init_n; ++slot) {
            w_->pinned_experts.advise_willneed(static_cast<uint64_t>(order[slot]) * slot_bytes,
                                               slot_bytes);
        }
    }

    // Bulk-DMA top `to_load` hot experts over copy_stream_ (~0.25s for 3,200+ experts on PCIe Gen4!)
    // Uses direct pinned DMA on pinned slabs and ring-bounces only unpinned tail / boundary-straddling slots.
    uint32_t bounce_seq = 0u;
    for (uint32_t slot = 0; slot < to_load; ++slot) {
        if (file_backed && slot + kWarmLookahead < to_load) {
            w_->pinned_experts.advise_willneed(static_cast<uint64_t>(order[slot + kWarmLookahead]) * slot_bytes,
                                               slot_bytes);
        }
        const uint32_t gid = order[slot];
        const uint64_t exp_off = static_cast<uint64_t>(gid) * slot_bytes;
        const uint8_t* src_host = host_base + exp_off;
        uint8_t* dst_vram = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
        if (w_->pinned_experts.is_range_fully_pinned(exp_off, slot_bytes)) {
            if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, slot_bytes, copy_stream_, err)) return false;
        } else {
            auto& ps = promo_ring_[bounce_seq % kPromoRing];
            if (bounce_seq >= kPromoRing) {
                if (!cuda_event_sync(ps.ev_done, err)) return false;
            }
            std::memcpy(ps.h_bounce, src_host, slot_bytes);
            if (!cuda_copy_h2d_async(dst_vram, ps.h_bounce, slot_bytes, copy_stream_, err)) return false;
            if (!cuda_event_record(ps.ev_done, copy_stream_, err)) return false;
            ++bounce_seq;
        }
        expert_to_slot_[gid] = static_cast<int32_t>(slot);
        slot_to_expert_[slot] = static_cast<int32_t>(gid);
    }
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    // B5: Free duplicate OS page cache for all VRAM-resident experts (~5.45 GiB on 16 GB laptops).
    if (file_backed) {
        for (uint32_t slot = 0; slot < to_load; ++slot) {
            w_->pinned_experts.advise_dontneed(static_cast<uint64_t>(order[slot]) * slot_bytes,
                                               slot_bytes);
        }
    }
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
        if (static_cast<size_t>(cand) < slot_last_hit_round_.size() &&
            is_victim_slot_locked(slot_last_hit_round_[cand], round_bookkeep_counter_, 4u)) {
            skipped[n_skipped++] = static_cast<uint32_t>(cand);
            continue;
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

void Qwen4Engine::apply_deferred_round_bookkeeping() {
    using S = Qwen4A3BShape;
    // Harvest asynchronous online GPU-arm probe if ready (zero stream sync!).
    if (arm_probe_pending_ && ev_arm_start_ != nullptr && ev_arm_end_ != nullptr &&
        cuda_event_query_ready(ev_arm_end_)) {
        const double g_ms = static_cast<double>(cuda_event_elapsed_ms(ev_arm_start_, ev_arm_end_));
        update_gpu_arm_ema(gpu_base_ms_, gpu_per_hit_ms_, arm_probe_hits_, g_ms);
        arm_probe_pending_ = false;
    }
    if (!round_log_has_pending_) return;

    ++round_bookkeep_counter_;
    if (slot_last_hit_round_.size() < slot_to_expert_.size()) {
        slot_last_hit_round_.resize(slot_to_expert_.size(), 0u);
    }
    if (expert_last_miss_step_.size() != S::kTotalExperts) {
        expert_last_miss_step_.assign(S::kTotalExperts, 0u);
    }

    const uint32_t cur_step = static_cast<uint32_t>(lrfu_step_counter_);
    const bool cache_full = (free_slot_cursor_ >= active_expert_slots_);
    const bool severe_spike = (decode_miss_ema_ >= 0.42f ||
                               (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));

    for (uint32_t layer_idx = 0u; layer_idx < S::kNumLayers; ++layer_idx) {
        auto& log = round_layer_log_[layer_idx];
        if (!log.valid) continue;

        const double est_gpu_ms = gpu_base_ms_ + gpu_per_hit_ms_ * static_cast<double>(log.n_hits);
        const double exp_mult = (log.n_misses > 0u)
                                    ? compute_exp_mult_v2(static_cast<double>(log.cpu_compute_ms), est_gpu_ms)
                                    : 1.0;
        const double scale = exp_mult * lrfu_inv_decay_;

        for (uint32_t i = 0u; i < log.n_hits; ++i) {
            const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(log.hit_exp[i]);
            expert_lrfu_[gid] +=
                static_cast<float>(static_cast<double>(lrfu_sublinear_weight(log.hit_cnt[i])) * scale);
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) {
                if (static_cast<size_t>(slot) < slot_last_hit_round_.size()) {
                    slot_last_hit_round_[slot] = round_bookkeep_counter_;
                }
                heap_update(static_cast<uint32_t>(slot));
            }
        }

        const float min_victim_sc = cache_full ? heap_min_score() : -1.0f;
        constexpr uint32_t kMaxLayerPromoCand = 2u;
        uint32_t cand_gids[kMaxLayerPromoCand]{};
        float cand_scores[kMaxLayerPromoCand]{};
        uint32_t n_cand = 0u;

        for (uint32_t i = 0u; i < log.n_misses; ++i) {
            const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(log.miss_exp[i]);
            const uint32_t cnt = static_cast<uint32_t>(log.miss_cnt[i]);
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(lrfu_sublinear_weight(cnt)) * scale);

            if (active_expert_slots_ < S::kTopK || expert_to_slot_[gid] >= 0 || (w_ && w_->is_expert_cpu_only(gid))) continue;
            const uint32_t prev_step = expert_last_miss_step_[gid];
            expert_last_miss_step_[gid] = cur_step;
            const uint32_t steps_since =
                (prev_step > 0u && cur_step >= prev_step) ? (cur_step - prev_step) : 0xFFFFFFFFu;
            const float sc = expert_lrfu_[gid];
            if (promo_queued_bit_[gid] != 0u) continue;

            if (cache_full) {
                if (!should_admit_expert_swap_v2(sc, min_victim_sc, cnt, steps_since, severe_spike)) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
            }

            if (n_cand < kMaxLayerPromoCand) {
                uint32_t pos = n_cand++;
                while (pos > 0u && cand_scores[pos - 1u] < sc) {
                    cand_scores[pos] = cand_scores[pos - 1u];
                    cand_gids[pos] = cand_gids[pos - 1u];
                    --pos;
                }
                cand_scores[pos] = sc;
                cand_gids[pos] = gid;
            } else if (sc > cand_scores[kMaxLayerPromoCand - 1u]) {
                uint32_t pos = kMaxLayerPromoCand - 1u;
                while (pos > 0u && cand_scores[pos - 1u] < sc) {
                    cand_scores[pos] = cand_scores[pos - 1u];
                    cand_gids[pos] = cand_gids[pos - 1u];
                    --pos;
                }
                cand_scores[pos] = sc;
                cand_gids[pos] = gid;
            }
        }

        for (uint32_t ci = 0u; ci < n_cand; ++ci) {
            const uint32_t gid = cand_gids[ci];
            promo_queued_bit_[gid] = 1;
            promo_backlog_.push_back(gid);
        }

        log.valid = 0u;
    }
    round_log_has_pending_ = false;

    // Prune already-resident entries and bound persistent backlog to top-256 by descending LRFU score.
    if (!promo_backlog_.empty()) {
        size_t wr = 0u;
        for (size_t i = 0u; i < promo_backlog_.size(); ++i) {
            const uint32_t g = promo_backlog_[i];
            if (expert_to_slot_[g] >= 0) {
                promo_queued_bit_[g] = 0;
            } else {
                promo_backlog_[wr++] = g;
            }
        }
        promo_backlog_.resize(wr);
        std::sort(promo_backlog_.begin(), promo_backlog_.end(), [&](uint32_t a, uint32_t b) {
            return expert_lrfu_[a] > expert_lrfu_[b];
        });
        if (promo_backlog_.size() > kMaxPromoBacklog) {
            for (size_t i = kMaxPromoBacklog; i < promo_backlog_.size(); ++i) {
                promo_queued_bit_[promo_backlog_[i]] = 0;
            }
            promo_backlog_.resize(kMaxPromoBacklog);
        }
    }
}

void Qwen4Engine::seed_promo_backlog(const std::vector<float>& prompt_hits) {
    using S = Qwen4A3BShape;
    for (uint32_t g : promo_backlog_) {
        if (g < promo_queued_bit_.size()) promo_queued_bit_[g] = 0;
    }
    promo_backlog_.clear();
    if (active_expert_slots_ < S::kTopK || active_expert_slots_ >= S::kTotalExperts) return;

    std::vector<uint32_t> cand;
    cand.reserve(512u);
    for (uint32_t g = 0u; g < S::kTotalExperts; ++g) {
        if (expert_to_slot_[g] < 0 && !(w_ && w_->is_expert_cpu_only(g)) &&
            g < prompt_hits.size() && prompt_hits[g] > 0.0f && expert_lrfu_[g] > 0.0f) {
            cand.push_back(g);
        }
    }
    if (cand.empty()) return;
    const size_t keep = std::min<size_t>(cand.size(), kMaxPromoBacklog);
    std::partial_sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep), cand.end(),
                      [&](uint32_t a, uint32_t b) { return expert_lrfu_[a] > expert_lrfu_[b]; });
    promo_backlog_.assign(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep));
    for (uint32_t g : promo_backlog_) {
        promo_queued_bit_[g] = 1;
    }
}

void Qwen4Engine::publish_in_place_promos() {
    using S = Qwen4A3BShape;
    if (in_place_round_promos_.empty()) return;
    const bool file_backed = (w_ != nullptr && w_->pinned_experts.is_file_backed());
    const uint64_t slot_bytes = (w_ != nullptr) ? w_->expert_layout.slot_bytes : S::kExpertSlotBytes;
    for (const auto& pp : in_place_round_promos_) {
        promo_queued_bit_[pp.expert_gid] = 0;
        miss_seen_bit_[pp.expert_gid] = 0;
        if (pp.vram_slot < active_expert_slots_) {
            slot_to_expert_[pp.vram_slot] = static_cast<int32_t>(pp.expert_gid);
            expert_to_slot_[pp.expert_gid] = static_cast<int32_t>(pp.vram_slot);
            if (pp.vram_slot < slot_last_hit_round_.size()) {
                slot_last_hit_round_[pp.vram_slot] = round_bookkeep_counter_;
            }
            heap_push(pp.vram_slot);
            device_expert_map_dirty_ = true;
            if (file_backed) {
                w_->pinned_experts.advise_dontneed(static_cast<uint64_t>(pp.expert_gid) * slot_bytes,
                                                   slot_bytes);
            }
        }
    }
    in_place_round_promos_.clear();
}

bool Qwen4Engine::drain_round_promotions(bool blocking, std::string& err) {
    using S = Qwen4A3BShape;
    if (blocking && round_log_has_pending_) {
        apply_deferred_round_bookkeeping();
    }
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
    const bool file_backed = (w_ != nullptr && w_->pinned_experts.is_file_backed());
    const uint64_t slot_bytes = (w_ != nullptr) ? w_->expert_layout.slot_bytes : S::kExpertSlotBytes;
    for (const auto& pp : pending_round_promos_) {
        if (pp.vram_slot < active_expert_slots_) {
            slot_to_expert_[pp.vram_slot] = static_cast<int32_t>(pp.expert_gid);
            expert_to_slot_[pp.expert_gid] = static_cast<int32_t>(pp.vram_slot);
            if (pp.vram_slot < slot_last_hit_round_.size()) {
                slot_last_hit_round_[pp.vram_slot] = round_bookkeep_counter_;
            }
            heap_push(pp.vram_slot);
            device_expert_map_dirty_ = true;
            if (file_backed) {
                w_->pinned_experts.advise_dontneed(static_cast<uint64_t>(pp.expert_gid) * slot_bytes,
                                                   slot_bytes);
            }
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

    // B7: Apply deferred off-critical-path LRFU + heap updates + backlog admission during idle-DDR5 window!
    apply_deferred_round_bookkeeping();
    for (uint32_t gid : promo_queue_) {
        if (expert_to_slot_[gid] < 0) promo_backlog_.push_back(gid);
        else promo_queued_bit_[gid] = 0;
    }
    promo_queue_.clear();

    auto& active_q = promo_backlog_;
    if (active_q.empty()) return true;
    auto finalize_queue = [&](bool clear_all) {
        if (clear_all) {
            for (uint32_t gid : active_q) promo_queued_bit_[gid] = 0;
            active_q.clear();
            return;
        }
        // B7 persistent backlog: remove resident/launched entries, retain high-priority overflow up to 256!
        size_t wr = 0u;
        for (size_t i = 0u; i < active_q.size(); ++i) {
            const uint32_t g = active_q[i];
            if (promo_queued_bit_[g] == 0u || expert_to_slot_[g] >= 0) {
                promo_queued_bit_[g] = 0;
            } else {
                active_q[wr++] = g;
            }
        }
        active_q.resize(wr);
        if (active_q.size() > kMaxPromoBacklog) {
            for (size_t i = kMaxPromoBacklog; i < active_q.size(); ++i) {
                promo_queued_bit_[active_q[i]] = 0;
            }
            active_q.resize(kMaxPromoBacklog);
        }
    };
    if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) {
        finalize_queue(/*clear_all=*/false);
        return false;
    }
    if (!pending_round_promos_.empty() || active_expert_slots_ < S::kTopK || !w_ ||
        !w_->expert_cache_vram.base() || !w_->pinned_experts.host_base()) {
        finalize_queue(/*clear_all=*/false);
        return true;
    }

    std::sort(active_q.begin(), active_q.end(), [&](uint32_t a, uint32_t b) {
        if (expert_lrfu_[a] != expert_lrfu_[b]) return expert_lrfu_[a] > expert_lrfu_[b];
        return a < b;
    });

    // Miss-spike-aware round-boundary burst promoter (PCIe-BW-calibrated under B7):
    // Steady-state 12-24/round fits inside the lm_head + DFlash2 draft overlap window (0 DDR5/PCIe spillover);
    // bursts up to 54-72/round transiently during post-prefill cold warm-up or sudden miss spikes!
    const uint32_t base_burst = pcie_base_burst_;
    const uint32_t max_burst = compute_promo_burst_limit(
        round_miss_rate, decode_miss_ema_, rounds_since_prefill_, base_burst, promo_max_burst_);
    if (max_burst == 0u) {
        finalize_queue(/*clear_all=*/false);
        return true;
    }
    const bool severe_spike = (decode_miss_ema_ >= 0.42f ||
                               (rounds_since_prefill_ <= 4u && round_miss_rate >= 0.30f) ||
                               (round_miss_rate >= decode_miss_ema_ + 0.08f && round_miss_rate >= 0.35f));
    const float hyst = severe_spike ? 1.06f : 1.15f;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    const uint64_t slot_bytes = w_->expert_layout.slot_bytes;

    bool waited_stream = false;
    uint32_t launched = 0u;
    uint32_t bounce_seq = 0u;
    const bool file_backed = w_->pinned_experts.is_file_backed();
    // B5: Pipeline advise_willneed 4 slots ahead for mmap / unpinned candidates & recycle promo_ring_
    // with CUDA event waits so mmap promotions are NOT capped at kPromoRing=8!
    constexpr size_t kMmapLookahead = 4u;
    if (file_backed) {
        size_t adv_n = 0u;
        for (size_t qi = 0; qi < active_q.size() && adv_n < kMmapLookahead; ++qi) {
            const uint32_t g = active_q[qi];
            if (expert_to_slot_[g] < 0 && !w_->is_expert_cpu_only(g)) {
                w_->pinned_experts.advise_willneed_if_cold(static_cast<uint64_t>(g) * slot_bytes,
                                                           slot_bytes);
                ++adv_n;
            }
        }
    }
    std::vector<PinnedArena::H2DBatchCopy> pinned_batch;
    pinned_batch.reserve(std::min<size_t>(active_q.size(), max_burst));
    for (size_t qi = 0; qi < active_q.size(); ++qi) {
        const uint32_t gid = active_q[qi];
        if (launched >= max_burst) break;
        if (expert_to_slot_[gid] >= 0 || w_->is_expert_cpu_only(gid)) {
            promo_queued_bit_[gid] = 0;
            continue;
        }

        if (file_backed && qi + kMmapLookahead < active_q.size()) {
            const uint32_t fg = active_q[qi + kMmapLookahead];
            if (expert_to_slot_[fg] < 0 && !w_->is_expert_cpu_only(fg)) {
                w_->pinned_experts.advise_willneed_if_cold(static_cast<uint64_t>(fg) * slot_bytes,
                                                           slot_bytes);
            }
        }

        const uint64_t exp_off = static_cast<uint64_t>(gid) * slot_bytes;
        const bool exp_pinned = w_->pinned_experts.is_range_fully_pinned(exp_off, slot_bytes);
        uint32_t ring_idx = 0u;
        if (!exp_pinned) {
            bool found_ring = false;
            for (uint32_t tries = 0u; tries < kPromoRing; ++tries) {
                const uint32_t cand_r = (bounce_seq + tries) % kPromoRing;
                if (!promo_ring_[cand_r].active) {
                    ring_idx = cand_r;
                    found_ring = true;
                    break;
                }
            }
            if (!found_ring) continue;
        }

        int32_t victim = -1;
        if (free_slot_cursor_ < active_expert_slots_) {
            victim = static_cast<int32_t>(free_slot_cursor_++);
        } else if (!heap_slot_.empty()) {
            // B7 anti-thrashing victim lock: scan up to 64 coldest slots, never evicting a slot hit in the last 4 rounds.
            constexpr size_t kMaxVictimScan = 64u;
            uint32_t skipped[kMaxVictimScan];
            size_t n_skipped = 0u;
            const float cand_sc = expert_lrfu_[gid];
            while (!heap_slot_.empty() && n_skipped < kMaxVictimScan) {
                const int32_t cand = heap_pop_min();
                if (cand < 0) break;
                const int32_t old_g = slot_to_expert_[cand];
                if (old_g < 0) {
                    victim = cand;
                    break;
                }
                if (cand_sc < expert_lrfu_[old_g] * hyst) {
                    skipped[n_skipped++] = static_cast<uint32_t>(cand);
                    break;
                }
                if (static_cast<size_t>(cand) < slot_last_hit_round_.size() &&
                    is_victim_slot_locked(slot_last_hit_round_[cand], round_bookkeep_counter_, 4u)) {
                    skipped[n_skipped++] = static_cast<uint32_t>(cand);
                    continue;
                }
                victim = cand;
                break;
            }
            for (size_t si = 0u; si < n_skipped; ++si) {
                heap_push(skipped[si]);
            }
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
                if (!cuda_event_record(ev_promo_wait_, stream_, err)) { finalize_queue(true); return false; }
            }
            if (!cuda_stream_wait_event(copy_stream_, ev_promo_wait_, err)) { finalize_queue(true); return false; }
            waited_stream = true;
        }
        uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * slot_bytes;
        if (exp_pinned) {
            pinned_batch.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, slot_bytes});
        } else {
            auto& ps = promo_ring_[ring_idx];
            if (bounce_seq >= kPromoRing) {
                if (!cuda_event_sync(ps.ev_done, err)) { finalize_queue(true); return false; }
            }
            std::memcpy(ps.h_bounce, host_base + exp_off, slot_bytes);
            if (!cuda_copy_h2d_async(dst_vram, ps.h_bounce, slot_bytes, copy_stream_, err)) {
                finalize_queue(true);
                return false;
            }
            if (!cuda_event_record(ps.ev_done, copy_stream_, err)) {
                finalize_queue(true);
                return false;
            }
            ++bounce_seq;
        }
        miss_seen_bit_[gid] = 0;
        promo_queued_bit_[gid] = 0;
        pending_round_promos_.push_back(PendingPromo{static_cast<uint32_t>(victim), gid});
        ++launched;
    }
    if (!pinned_batch.empty()) {
        if (!w_->pinned_experts.copy_h2d_batch_async(pinned_batch.data(), pinned_batch.size(), copy_stream_, err)) {
            finalize_queue(true);
            return false;
        }
    }
    if (!pending_round_promos_.empty()) {
        if (!cuda_event_record(ev_promo_batch_done_, copy_stream_, err)) { finalize_queue(true); return false; }
    }
    finalize_queue(/*clear_all=*/false);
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
            }
            // A torn or foreign file must not poison the merged history.
            const bool valid = ifs && std::memcmp(magic, "EXWP0001", 8) == 0 && n_exp == S::kTotalExperts &&
                               std::all_of(scores.begin(), scores.end(),
                                           [](float v) { return std::isfinite(v) && v >= 0.0f; });
            if (!valid) {
                total_samples = 0;
                std::fill(scores.begin(), scores.end(), 0.0f);
            }
        }
    }

    // Exponentially decay old history slightly (0.90x) so long-term hot profile stays fresh across workloads
    const float decay = (total_samples > 0) ? 0.90f : 0.0f;
    for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
        scores[gid] = scores[gid] * decay + static_cast<float>(expert_session_hits_[gid]);
    }
    total_samples += static_cast<uint64_t>(session_sum);

    // Callers ignore the result, so report failures here. A per-process sibling temp keeps two services
    // that sleep or stop together from interleaving writes; rename then replaces the profile atomically.
    const auto fail = [&](const std::string& msg) {
        err = msg;
        std::fprintf(stderr, "[extensa] warm profile save warning: %s\n", msg.c_str());
        return false;
    };
    const std::string tmp_path = path + ".tmp." + std::to_string(compat::current_pid());
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return fail("failed to open warm profile for write: " + tmp_path);
    const char magic[8] = {'E', 'X', 'W', 'P', '0', '0', '0', '1'};
    const uint32_t n_exp = S::kTotalExperts;
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&n_exp), sizeof(n_exp));
    ofs.write(reinterpret_cast<const char*>(&total_samples), sizeof(total_samples));
    ofs.write(reinterpret_cast<const char*>(scores.data()),
              static_cast<std::streamsize>(scores.size() * sizeof(float)));
    ofs.close();
    std::error_code ec;
    if (!ofs) {
        std::filesystem::remove(tmp_path, ec);
        return fail("failed to write warm profile: " + tmp_path);
    }
    // Unlike CRT rename on Windows, std::filesystem::rename replaces an existing profile on every platform.
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::error_code rec;
        std::filesystem::remove(tmp_path, rec);
        return fail("failed to replace warm profile " + path + ": " + ec.message());
    }
    return true;
}

namespace {

// Rows may repeat. Keep the same page-gap and aligned bounce-slot limits for
// decode and prefill, and map duplicates to the same bytes in the read buffer.
IoReadReq plan_ple_run(const PleTableStore& ple, const uint64_t* rows, size_t count,
                       size_t& next, size_t& bytes, size_t* offsets) {
    using S = Qwen4A3BShape;
    constexpr uint64_t kPageMask = ~4095ull;
    const uint64_t first = rows[next];
    EXTENSA_ASSERT(first < ple.total_rows && ple.rows_per_shard != 0);
    const uint64_t shard = first / ple.rows_per_shard;
    EXTENSA_ASSERT(shard < ple.shards.size());
    const auto& sl = ple.shards[shard];
    const uint64_t base = shard * ple.rows_per_shard;
    const uint64_t start = sl.file_offset + (first - base) * S::kPleRowDim;
    uint64_t end = start;
    do {
        const uint64_t local = rows[next] - base;
        if (local >= ple.rows_per_shard) break;
        EXTENSA_ASSERT(local < sl.rows);
        const uint64_t off = sl.file_offset + local * S::kPleRowDim;
        const uint64_t row_end = off + S::kPleRowDim;
        if (off > end + 4096ull || ((row_end + 4095ull) & kPageMask) - (start & kPageMask) > 16384ull) break;
        offsets[next++] = bytes + static_cast<size_t>(off - start);
        end = row_end;
    } while (next < count);
    bytes += static_cast<size_t>(end - start);
    return {sl.io_file_index, start, static_cast<uint32_t>(end - start), nullptr};
}

}  // namespace

bool Qwen4Engine::submit_decode_ple(const uint64_t* rows, uint32_t tokens, uint8_t* dst, std::string& err) {
    using S = Qwen4A3BShape;
    auto& batch = *decode_ple_;
    EXTENSA_ASSERT(tokens <= kMaxVerifyWindow);
    batch.misses = 0;
    batch.count = 0;
    if (w_->ple.is_ram_resident()) {
        // Page-cache resident table: copy straight from the mapping (0 io_uring syscalls; finish is a no-op).
        const uint32_t n = tokens * S::kPleNumHeads;
        w_->ple.fetch_rows_ram(rows, n, dst);
        stats_.ple_ram_hits += n;
        return true;
    }
    for (uint32_t i = 0; i < tokens * S::kPleNumHeads; ++i) {
        const uint32_t idx = ple_cache_layout_.index(rows[i]);
        if (ple_cache_tags_[idx] == rows[i]) {
            std::memcpy(dst + i * S::kPleRowDim,
                        ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, S::kPleRowDim);
            ++stats_.ple_ram_hits;
        } else {
            batch.positions[batch.misses++] = i;
        }
    }
    if (!batch.misses) return true;
    // The single-token path fills cache slots in head order. Batched fetches
    // fill in sorted row order, which matters for direct-mapped collisions.
    if (tokens > 1) {
        std::sort(batch.positions, batch.positions + batch.misses,
                  [rows](uint32_t a, uint32_t b) { return rows[a] < rows[b]; });
    }
    for (size_t i = 0; i < batch.misses; ++i) batch.rows[i] = rows[batch.positions[i]];

    const auto t0 = std::chrono::steady_clock::now();
    size_t bytes = 0;
    size_t next = 0;
    while (next < batch.misses) {
        const size_t start = bytes;
        const size_t limit = tokens == 1 ? next + 1 : batch.misses;
        auto& read = batch.reads[batch.count++];
        read = plan_ple_run(w_->ple, batch.rows, limit, next, bytes, batch.offsets);
        EXTENSA_ASSERT(bytes <= sizeof(batch.data));
        read.dst = batch.data + start;
    }
    if (!w_->ple.io.submit_batch(batch.reads, batch.count, err)) return false;
    stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Qwen4Engine::finish_decode_ple(uint8_t* dst, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& batch = *decode_ple_;
    // RAM-resident rounds (and all-hit rounds) were completed in submit_decode_ple.
    if (!batch.count) return true;
    // Charge only the time on the host critical path, excluding overlapped work.
    const auto t0 = std::chrono::steady_clock::now();
    if (!w_->ple.io.wait_batch(err)) return false;
    stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats_.ple_ssd_reads += batch.count;
    for (size_t i = 0; i < batch.misses; ++i) {
        const uint8_t* src = batch.data + batch.offsets[i];
        std::memcpy(dst + batch.positions[i] * S::kPleRowDim, src, S::kPleRowDim);
        if (i && batch.rows[i] == batch.rows[i - 1]) continue;
        const uint32_t idx = ple_cache_layout_.index(batch.rows[i]);
        ple_cache_tags_[idx] = batch.rows[i];
        std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
    }
    return true;
}

bool Qwen4Engine::fetch_ple_batch_with_cache(const uint64_t* row_ids,
                                             uint32_t n_tok,
                                             uint8_t* dst_fp8,
                                             std::string& err) {
    using S = Qwen4A3BShape;
    const uint32_t total = n_tok * S::kPleNumHeads;
    if (w_->ple.is_ram_resident()) {
        w_->ple.fetch_rows_ram(row_ids, total, dst_fp8);
        stats_.ple_ram_hits += total;
        return true;
    }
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

        const bool can_coalesce = (w_->ple.rows_per_shard > 0u) && (uniq_rows.size() > 1u);

        const auto t0 = std::chrono::steady_clock::now();
        if (can_coalesce) {
            // Coalesce sorted unique rows sharing the same 4 KiB page or adjacent touched pages (<= 12 KiB aligned
            // span <= IoUringStore::kMaxBounceBytes = 16 KiB) into ONE batched io_uring read_batch call!
            std::vector<IoReadReq> reqs;
            reqs.reserve(uniq_rows.size());
            std::vector<size_t> uniq_buf_off(uniq_rows.size());
            size_t total_coal_bytes = 0u;
            size_t u = 0u;
            while (u < uniq_rows.size()) {
                reqs.push_back(plan_ple_run(w_->ple, uniq_rows.data(), uniq_rows.size(), u,
                                            total_coal_bytes, uniq_buf_off.data()));
            }
            std::vector<uint8_t> coal_buf(total_coal_bytes);
            size_t offset = 0;
            for (auto& req : reqs) {
                req.dst = coal_buf.data() + offset;
                offset += req.nbytes;
            }
            if (!w_->ple.io.read_batch(reqs.data(), reqs.size(), err)) return false;
            stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats_.ple_ssd_reads += reqs.size();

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
    if (w_->ple.is_ram_resident()) {
        w_->ple.fetch_rows_ram(row_ids, S::kPleNumHeads, dst_2048);
        stats_.ple_ram_hits += S::kPleNumHeads;
        return true;
    }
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
