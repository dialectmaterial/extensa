#pragma once

#include "extensa/core/batch_types.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace extensa::server {

class JsonGrammarRunner;
class ToolChoiceRunner;

struct RawImagePayload {
    std::string media_type;
    std::vector<uint8_t> bytes;
    // Cached decoded RGB8 image populated during validation to avoid decoding every HTTP image twice.
    uint32_t decoded_width{0};
    uint32_t decoded_height{0};
    std::vector<uint8_t> decoded_rgb;
};

struct VisionMetricsStats {
    bool enabled{false};
    std::string device_mode;
    std::string last_device;
    uint64_t images_encoded{0};
    uint64_t cache_hits{0};
    double last_encode_ms{0.0};
    uint32_t lru_entries{0};
    uint64_t lru_bytes{0};
};

struct KvPagerMetricsStats {
    uint32_t vram_kv_pages{0};
    uint32_t host_kv_pages{0};
    uint32_t nvme_kv_pages{0};
    uint32_t vram_idx_pages{0};
    uint64_t vram_kv_bytes{0};
    uint64_t host_kv_bytes{0};
};

struct ServeEngineStats {
    uint64_t tokens_processed{0};
    uint64_t expert_cache_hits{0};
    uint64_t expert_cache_misses{0};
    uint64_t decode_expert_hits{0};
    uint64_t decode_expert_misses{0};
    uint64_t spec_rounds{0};
    uint64_t spec_drafted{0};
    uint64_t spec_accepted{0};
    uint64_t spec_branch_b_wins{0};
    uint64_t grammar_forced_tokens{0};
    uint32_t kv_spill_pages{0};
    int32_t live_lcp{-1}, radix_lcp{-1};
    RadixCacheStats radix{};
    VisionMetricsStats vision{};
    KvPagerMetricsStats kv_pager{};
    // Zero is a valid effective cap. Engines without paged KV leave both unset.
    std::optional<uint32_t> kv_vram_cap_pages;
    std::optional<uint32_t> kv_page_tokens;
};

enum class CompactPrefixStatus : uint8_t {
    Compacted = 0,  // Stripped suffix prefilled & checkpointed (or left clean live on late cancel)
    Skipped,        // Not eligible (base checkpoint missing, already cached, ctx limit, etc.)
    Preempted,      // Preempted by incoming request / stop signal
    Error,          // Engine / CUDA error
};

// Token filter for one sampling step: a function pointer plus context, like CancelCheck. Empty allows everything.
struct TokenAllowFn {
    bool (*fn)(const void*, int32_t){nullptr};
    const void* ctx{nullptr};
    bool operator()(int32_t id) const { return fn == nullptr || fn(ctx, id); }
};

// Samples from the allowed tokens only: repetition penalty, temperature, top-k and top-p all see the masked
// distribution. Returns -1 when no allowed token has a finite logit. Meant for the few constrained steps of a
// reply, where the allowed set is small.
inline int32_t sample_allowed_logits(const std::vector<float>& logits,
                                     const SamplingParams& params,
                                     const std::vector<int32_t>& recent_tokens,
                                     TokenAllowFn allow) {
    std::vector<std::pair<float, int32_t>> cand;
    for (size_t i = 0; i < logits.size(); ++i) {
        const auto id = static_cast<int32_t>(i);
        if (std::isfinite(logits[i]) && allow(id)) cand.emplace_back(logits[i], id);
    }
    if (cand.empty()) return -1;
    if (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) {
        for (auto& [v, id] : cand) {
            // Once per occurrence, as the engines' own samplers do.
            const auto n = std::count(recent_tokens.begin(), recent_tokens.end(), id);
            const float factor = std::pow(params.repetition_penalty, static_cast<float>(n));
            v = v < 0.0f ? v * factor : v / factor;
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (params.temperature <= 0.0f) return cand.front().second;

    if (params.top_k > 0) cand.resize(std::min(cand.size(), static_cast<size_t>(params.top_k)));
    const double peak = cand.front().first;
    double total = 0.0;
    std::vector<double> mass;  // cumulative
    mass.reserve(cand.size());
    for (const auto& c : cand) mass.push_back(total += std::exp((c.first - peak) / params.temperature));
    size_t keep = 0;
    while (keep + 1 < cand.size() && mass[keep] < params.top_p * total) ++keep;
    std::mt19937_64 rng(params.seed + recent_tokens.size());
    const double draw = std::generate_canonical<double, 53>(rng) * mass[keep];
    size_t pick = 0;
    while (pick < keep && mass[pick] <= draw) ++pick;
    return cand[pick].second;
}

// Lightweight request-boundary engine facade (plain function pointers, zero virtual tables,
// zero dispatch inside any model's forward/layer/token kernels).
struct ServeEngine {
    void* ctx{nullptr};
    const char* spec_label{"dflash2"};
    double host_pin_ratio{-1};
    uint32_t (*max_ctx_fn)(const void*){nullptr};
    int32_t (*current_pos_fn)(const void*){nullptr};
    uint32_t (*active_expert_slots_fn)(const void*){nullptr};
    bool (*has_drafter_fn)(const void*){nullptr};
    ServeEngineStats (*get_stats_fn)(const void*){nullptr};
    bool (*prefill_cached_fn)(void*,
                              const std::vector<int32_t>&,
                              uint32_t&,
                              std::string&,
                              uint32_t,
                              const std::vector<uint32_t>&,
                              CancelCheck,
                              bool*){nullptr};
    bool (*salvage_fn)(void*, const std::vector<int32_t>&, const std::vector<int32_t>&, std::string&){nullptr};
    CompactPrefixStatus (*compact_prefix_fn)(void*,
                                             const std::vector<int32_t>&,
                                             const std::vector<int32_t>&,
                                             CancelCheck,
                                             bool&,
                                             std::string&){nullptr};
    bool (*reset_fn)(void*, std::string&){nullptr};
    bool (*is_cuda_healthy_fn)(const void*){nullptr};
    bool (*validate_image_fn)(const void*, RawImagePayload&, std::string&){nullptr};
    bool (*prefill_multimodal_raw_fn)(void*,
                                      const std::vector<int32_t>&,
                                      const std::vector<RawImagePayload>&,
                                      std::vector<int32_t>&,
                                      uint32_t&,
                                      std::string&,
                                      uint32_t,
                                      CancelCheck,
                                      bool*){nullptr};
    bool (*forward_token_fn)(void*, int32_t, bool, std::string&){nullptr};
    // Optional fused forward and sample for non-speculative decode.
    bool (*forward_token_and_sample_fn)(void*,
                                        int32_t,
                                        const SamplingParams&,
                                        const std::vector<int32_t>&,
                                        int32_t&,
                                        std::string&,
                                        const JsonGrammarRunner*,
                                        ToolChoiceRunner*){nullptr};
    bool (*sample_next_fn)(void*,
                           const SamplingParams&,
                           const std::vector<int32_t>&,
                           int32_t&,
                           std::string&,
                           const JsonGrammarRunner*,
                           ToolChoiceRunner*){nullptr};
    // Optional: samples the current logits (after a prefill or forward_token(.., true)) under a token constraint.
    // Sets out to -1 when no token is allowed; returns false only on an engine error. When null, callers must
    // redraw through sample_next().
    bool (*sample_allowed_fn)(void*,
                              const SamplingParams&,
                              const std::vector<int32_t>&,
                              TokenAllowFn,
                              int32_t&,
                              std::string&){nullptr};
    bool (*speculative_step_fn)(void*,
                                int32_t,
                                uint32_t,
                                const SamplingParams&,
                                const std::vector<int32_t>&,
                                std::vector<int32_t>&,
                                std::string&,
                                JsonGrammarRunner*,
                                ToolChoiceRunner*){nullptr};
    // Optional continuous-batching and zero-restart LoRA hot-swap hooks (null on C=1 / Vulkan / Mistral 5).
    uint32_t (*max_concurrency_fn)(const void*){nullptr};
    bool (*batch_acquire_slot_fn)(void*, uint32_t&, std::string&){nullptr};
    bool (*batch_fork_fn)(void*, uint32_t, uint32_t, std::vector<uint32_t>&, std::string&){nullptr};
    bool (*batch_step_fn)(void*, const RaggedBatchDesc&, BatchStepOutput&, std::string&){nullptr};
    bool (*batch_release_slot_fn)(void*, uint32_t, std::string&){nullptr};
    bool (*lora_hotswap_fn)(void*, const LoraSwapRequest&, LoraSwapResult&, std::string&){nullptr};

    bool valid() const { return ctx != nullptr; }
    uint32_t max_ctx() const { return max_ctx_fn(ctx); }
    int32_t current_pos() const { return current_pos_fn(ctx); }
    uint32_t active_expert_slots() const { return active_expert_slots_fn(ctx); }
    bool has_drafter() const { return has_drafter_fn && has_drafter_fn(ctx); }
    bool supports_fused_decode_step() const { return forward_token_and_sample_fn != nullptr; }
    bool supports_vision() const { return prefill_multimodal_raw_fn != nullptr; }
    bool supports_idle_compact() const { return compact_prefix_fn != nullptr; }
    bool supports_continuous_batch() const {
        return batch_step_fn != nullptr && batch_acquire_slot_fn != nullptr && batch_release_slot_fn != nullptr;
    }
    bool supports_batch_fork() const { return batch_fork_fn != nullptr; }
    bool supports_lora_hotswap() const { return lora_hotswap_fn != nullptr; }
    uint32_t max_concurrency() const { return max_concurrency_fn ? max_concurrency_fn(ctx) : 1u; }
    bool is_cuda_healthy() const { return is_cuda_healthy_fn ? is_cuda_healthy_fn(ctx) : true; }
    bool reset(std::string& err) { return reset_fn ? reset_fn(ctx, err) : true; }
    ServeEngineStats stats() const { return get_stats_fn(ctx); }

    bool batch_acquire_slot(uint32_t& out_slot_id, std::string& err) {
        if (!batch_acquire_slot_fn) {
            err = "continuous batching not supported by active model backend";
            return false;
        }
        return batch_acquire_slot_fn(ctx, out_slot_id, err);
    }

    bool batch_fork(uint32_t src_slot_id, uint32_t count, std::vector<uint32_t>& out_slot_ids, std::string& err) {
        if (!batch_fork_fn) {
            err = "batch fork not supported by active model backend";
            return false;
        }
        return batch_fork_fn(ctx, src_slot_id, count, out_slot_ids, err);
    }

    bool batch_step(const RaggedBatchDesc& batch, BatchStepOutput& out, std::string& err) {
        if (!batch_step_fn) {
            err = "continuous batching not supported by active model backend";
            return false;
        }
        return batch_step_fn(ctx, batch, out, err);
    }

    bool batch_release_slot(uint32_t slot_id, std::string& err) {
        if (!batch_release_slot_fn) {
            err = "continuous batching not supported by active model backend";
            return false;
        }
        return batch_release_slot_fn(ctx, slot_id, err);
    }

    bool lora_hotswap(const LoraSwapRequest& req, LoraSwapResult& out, std::string& err) {
        if (!lora_hotswap_fn) {
            err = "LoRA hot-swap not supported by active model backend";
            return false;
        }
        return lora_hotswap_fn(ctx, req, out, err);
    }

    CompactPrefixStatus compact_prefix(const std::vector<int32_t>& base_tokens,
                                       const std::vector<int32_t>& suffix_tokens,
                                       CancelCheck cancel,
                                       bool& out_engine_dirty,
                                       std::string& err) {
        out_engine_dirty = false;
        if (!compact_prefix_fn) return CompactPrefixStatus::Skipped;
        return compact_prefix_fn(ctx, base_tokens, suffix_tokens, cancel, out_engine_dirty, err);
    }

    bool validate_image(RawImagePayload& img, std::string& err) const {
        if (!validate_image_fn) {
            err = "active model backend does not support image inputs";
            return false;
        }
        return validate_image_fn(ctx, img, err);
    }

    bool prefill_multimodal_raw(const std::vector<int32_t>& prompt_ids,
                                const std::vector<RawImagePayload>& images,
                                std::vector<int32_t>& out_expanded_ids,
                                uint32_t& out_cached_tokens,
                                std::string& err,
                                uint32_t sys_prefix_hint = 0,
                                CancelCheck cancel = {},
                                bool* out_cancelled = nullptr) {
        if (!prefill_multimodal_raw_fn) {
            err = "active model backend does not support image inputs";
            return false;
        }
        return prefill_multimodal_raw_fn(ctx, prompt_ids, images, out_expanded_ids, out_cached_tokens,
                                         err, sys_prefix_hint, cancel, out_cancelled);
    }

    bool prefill_cached(const std::vector<int32_t>& prompt_ids,
                        uint32_t& out_cached_tokens,
                        std::string& err,
                        uint32_t sys_prefix_hint = 0,
                        const std::vector<uint32_t>& extra_ckpt_hints = {},
                        CancelCheck cancel = {},
                        bool* out_cancelled = nullptr) {
        return prefill_cached_fn(ctx, prompt_ids, out_cached_tokens, err,
                                 sys_prefix_hint, extra_ckpt_hints, cancel, out_cancelled);
    }

    bool forward_token(int32_t token_id, bool compute_logits, std::string& err) {
        return forward_token_fn(ctx, token_id, compute_logits, err);
    }

    bool forward_token_and_sample(int32_t token_id,
                                  const SamplingParams& params,
                                  const std::vector<int32_t>& recent_tokens,
                                  int32_t& out_token,
                                  std::string& err,
                                  const JsonGrammarRunner* grammar = nullptr,
                                  ToolChoiceRunner* tool_choice = nullptr) {
        if (forward_token_and_sample_fn) {
            return forward_token_and_sample_fn(ctx, token_id, params, recent_tokens, out_token, err, grammar, tool_choice);
        }
        if (!forward_token(token_id, /*compute_logits=*/true, err)) return false;
        return sample_next(params, recent_tokens, out_token, err, grammar, tool_choice);
    }

    bool sample_next(const SamplingParams& params,
                     const std::vector<int32_t>& recent_tokens,
                     int32_t& out_token,
                     std::string& err,
                     const JsonGrammarRunner* grammar = nullptr,
                     ToolChoiceRunner* tool_choice = nullptr) {
        return sample_next_fn(ctx, params, recent_tokens, out_token, err, grammar, tool_choice);
    }

    bool speculative_step(int32_t anchor_tok,
                          uint32_t max_new_tokens,
                          const SamplingParams& params,
                          const std::vector<int32_t>& recent_tokens,
                          std::vector<int32_t>& out_tokens,
                          std::string& err,
                          JsonGrammarRunner* grammar = nullptr,
                          ToolChoiceRunner* tool_choice = nullptr) {
        if (!speculative_step_fn) {
            err = "speculative decoding not supported by active model backend";
            return false;
        }
        return speculative_step_fn(ctx, anchor_tok, max_new_tokens, params, recent_tokens,
                                   out_tokens, err, grammar, tool_choice);
    }
};

// Compile-time binder for any concrete Extensa model engine (Qwen4Engine, ...).
template <typename EngineT>
inline ServeEngine bind_serve_engine(EngineT* engine) {
    ServeEngine se;
    se.ctx = engine;
    se.max_ctx_fn = [](const void* p) { return static_cast<const EngineT*>(p)->max_ctx(); };
    se.current_pos_fn = [](const void* p) { return static_cast<const EngineT*>(p)->current_pos(); };
    se.active_expert_slots_fn = [](const void* p) { return static_cast<const EngineT*>(p)->active_expert_slots(); };
    se.has_drafter_fn = [](const void* p) { return static_cast<const EngineT*>(p)->has_drafter(); };
    se.reset_fn = [](void* p, std::string& err) { return static_cast<EngineT*>(p)->reset(err); };
    if constexpr (requires(EngineT& e, const std::vector<int32_t>& ids, std::string& err) {
        e.salvage_decode_abort(ids, ids, err);
    }) {
        se.salvage_fn = [](void* p, const auto& prompt, const auto& generated, std::string& err) {
            return static_cast<EngineT*>(p)->salvage_decode_abort(prompt, generated, err);
        };
    }
    if constexpr (requires(EngineT& e, const std::vector<int32_t>& ids, CancelCheck c, bool& dirty, std::string& err) {
        e.compact_prefix(ids, ids, c, dirty, err);
    }) {
        se.compact_prefix_fn = [](void* p,
                                  const std::vector<int32_t>& base,
                                  const std::vector<int32_t>& suffix,
                                  CancelCheck cancel,
                                  bool& dirty,
                                  std::string& err) {
            return static_cast<EngineT*>(p)->compact_prefix(base, suffix, cancel, dirty, err);
        };
    }
    se.is_cuda_healthy_fn = [](const void* p) {
        if constexpr (requires(const EngineT& e) { e.healthy(); }) {
            return static_cast<const EngineT*>(p)->healthy();
        } else {
            (void) p;
            return extensa::cuda_is_healthy();
        }
    };
    se.get_stats_fn = [](const void* p) -> ServeEngineStats {
        const auto* e = static_cast<const EngineT*>(p);
        const auto& s = e->stats();
        ServeEngineStats out;
        out.tokens_processed = s.tokens_processed;
        out.expert_cache_hits = s.expert_cache_hits;
        out.expert_cache_misses = s.expert_cache_misses;
        out.decode_expert_hits = s.decode_expert_hits;
        out.decode_expert_misses = s.decode_expert_misses;
        out.spec_rounds = s.spec_rounds;
        out.spec_drafted = s.spec_drafted;
        out.spec_accepted = s.spec_accepted;
        out.spec_branch_b_wins = s.spec_branch_b_wins;
        out.grammar_forced_tokens = s.grammar_forced_tokens;
        out.radix = e->radix_cache_stats();
        if constexpr (requires { e->kv_spill_pages(); }) out.kv_spill_pages = e->kv_spill_pages();
        if constexpr (requires { e->kv_vram_cap_pages(); }) out.kv_vram_cap_pages = e->kv_vram_cap_pages();
        if constexpr (requires { e->kv_page_tokens(); }) out.kv_page_tokens = e->kv_page_tokens();
        if constexpr (requires { e->live_lcp(); }) out.live_lcp = e->live_lcp();
        if constexpr (requires { e->radix_lcp(); }) out.radix_lcp = e->radix_lcp();
        if constexpr (requires { e->vision_stats(); }) {
            const auto vs = e->vision_stats();
            out.vision.enabled = vs.enabled;
            out.vision.device_mode = vision_device_mode_name(vs.configured_mode);
            out.vision.last_device = vs.last_device;
            out.vision.images_encoded = vs.images_encoded;
            out.vision.cache_hits = vs.cache_hits;
            out.vision.last_encode_ms = vs.last_encode_ms;
            out.vision.lru_entries = vs.lru_entries;
            out.vision.lru_bytes = vs.lru_bytes;
        }
        if constexpr (requires { e->kv_pager_stats(); }) {
            const auto ks = e->kv_pager_stats();
            out.kv_pager.vram_kv_pages = ks.vram_kv_pages;
            out.kv_pager.host_kv_pages = ks.host_kv_pages;
            out.kv_pager.nvme_kv_pages = ks.nvme_kv_pages;
            out.kv_pager.vram_idx_pages = ks.vram_idx_pages;
            out.kv_pager.vram_kv_bytes = ks.vram_kv_bytes;
            out.kv_pager.host_kv_bytes = ks.host_kv_bytes;
        }
        return out;
    };
    se.prefill_cached_fn = [](void* p,
                              const std::vector<int32_t>& ids,
                              uint32_t& cached,
                              std::string& err,
                              uint32_t sys_hint,
                              const std::vector<uint32_t>& extra_hints,
                              CancelCheck cancel,
                              bool* out_cancelled) {
        return static_cast<EngineT*>(p)->prefill_cached(ids, cached, err, sys_hint, extra_hints, cancel, out_cancelled);
    };
    se.forward_token_fn = [](void* p, int32_t tok, bool logits, std::string& err) {
        return static_cast<EngineT*>(p)->forward_token(tok, logits, err);
    };
    if constexpr (requires(EngineT& e, int32_t tok, const SamplingParams& sp, const std::vector<int32_t>& recent,
                           std::string& err, const JsonGrammarRunner* gram, ToolChoiceRunner* tc) {
        e.forward_token_and_sample(tok, sp, recent, tok, err, gram, tc);
    }) {
        se.forward_token_and_sample_fn = [](void* p, int32_t tok, const SamplingParams& sp,
                                            const std::vector<int32_t>& recent, int32_t& out_tok, std::string& err,
                                            const JsonGrammarRunner* gram, ToolChoiceRunner* tc) {
            return static_cast<EngineT*>(p)->forward_token_and_sample(tok, sp, recent, out_tok, err, gram, tc);
        };
    }
    se.sample_next_fn = [](void* p,
                           const SamplingParams& sp,
                           const std::vector<int32_t>& recent,
                           int32_t& out_tok,
                           std::string& err,
                           const JsonGrammarRunner* gram,
                           ToolChoiceRunner* tc) {
        return static_cast<EngineT*>(p)->sample_next(sp, recent, out_tok, err, gram, tc);
    };
    if constexpr (requires(EngineT& e, std::vector<float>& row, std::string& err) {
        e.copy_logits_to_host(row, err);
    }) {
        se.sample_allowed_fn = [](void* p,
                                  const SamplingParams& sp,
                                  const std::vector<int32_t>& recent,
                                  TokenAllowFn allow,
                                  int32_t& out_tok,
                                  std::string& err) {
            std::vector<float> logits;
            if (!static_cast<EngineT*>(p)->copy_logits_to_host(logits, err)) return false;
            out_tok = sample_allowed_logits(logits, sp, recent, allow);
            return true;
        };
    }
    if constexpr (requires { &EngineT::speculative_step; }) {
        se.speculative_step_fn = [](void* p,
                                    int32_t anchor,
                                    uint32_t max_new,
                                    const SamplingParams& sp,
                                    const std::vector<int32_t>& recent,
                                    std::vector<int32_t>& out_toks,
                                    std::string& err,
                                    JsonGrammarRunner* gram,
                                    ToolChoiceRunner* tc) {
            return static_cast<EngineT*>(p)->speculative_step(anchor, max_new, sp, recent, out_toks, err, gram, tc);
        };
    }
    if constexpr (requires(const EngineT& e) { e.max_concurrency(); }) {
        se.max_concurrency_fn = [](const void* p) { return static_cast<const EngineT*>(p)->max_concurrency(); };
    }
    if constexpr (requires(EngineT& e, uint32_t& slot_id, std::string& err) { e.batch_acquire_slot(slot_id, err); }) {
        se.batch_acquire_slot_fn = [](void* p, uint32_t& slot_id, std::string& err) {
            return static_cast<EngineT*>(p)->batch_acquire_slot(slot_id, err);
        };
    }
    if constexpr (requires(EngineT& e, uint32_t src, uint32_t cnt, std::vector<uint32_t>& out, std::string& err) {
        e.batch_fork(src, cnt, out, err);
    }) {
        se.batch_fork_fn = [](void* p, uint32_t src, uint32_t cnt, std::vector<uint32_t>& out, std::string& err) {
            return static_cast<EngineT*>(p)->batch_fork(src, cnt, out, err);
        };
    }
    if constexpr (requires(EngineT& e, const RaggedBatchDesc& b, BatchStepOutput& out, std::string& err) {
        e.batch_step(b, out, err);
    }) {
        se.batch_step_fn = [](void* p, const RaggedBatchDesc& b, BatchStepOutput& out, std::string& err) {
            return static_cast<EngineT*>(p)->batch_step(b, out, err);
        };
    }
    if constexpr (requires(EngineT& e, uint32_t slot_id, std::string& err) { e.batch_release_slot(slot_id, err); }) {
        se.batch_release_slot_fn = [](void* p, uint32_t slot_id, std::string& err) {
            return static_cast<EngineT*>(p)->batch_release_slot(slot_id, err);
        };
    }
    if constexpr (requires(EngineT& e, const LoraSwapRequest& req, LoraSwapResult& out, std::string& err) {
        e.lora_hotswap(req, out, err);
    }) {
        se.lora_hotswap_fn = [](void* p, const LoraSwapRequest& req, LoraSwapResult& out, std::string& err) {
            return static_cast<EngineT*>(p)->lora_hotswap(req, out, err);
        };
    }
    return se;
}

}  // namespace extensa::server
