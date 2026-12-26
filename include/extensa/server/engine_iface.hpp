#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/sampling.hpp"

#include <cstdint>
#include <optional>
#include <string>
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

// Lightweight request-boundary engine facade (plain function pointers, zero virtual tables,
// zero dispatch inside any model's forward/layer/token kernels).
struct ServeEngine {
    void* ctx{nullptr};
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
    // No value means no undo record. Failed restoration must override a previous live salvage.
    std::optional<bool> (*finish_undo_fn)(void*, const std::vector<int32_t>&, bool, std::string&){nullptr};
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
    bool (*sample_next_fn)(void*,
                           const SamplingParams&,
                           const std::vector<int32_t>&,
                           int32_t&,
                           std::string&,
                           const JsonGrammarRunner*,
                           ToolChoiceRunner*){nullptr};
    bool (*speculative_step_fn)(void*,
                                int32_t,
                                uint32_t,
                                const SamplingParams&,
                                const std::vector<int32_t>&,
                                std::vector<int32_t>&,
                                std::string&,
                                JsonGrammarRunner*,
                                ToolChoiceRunner*){nullptr};

    bool valid() const { return ctx != nullptr; }
    uint32_t max_ctx() const { return max_ctx_fn(ctx); }
    int32_t current_pos() const { return current_pos_fn(ctx); }
    uint32_t active_expert_slots() const { return active_expert_slots_fn(ctx); }
    bool has_drafter() const { return has_drafter_fn && has_drafter_fn(ctx); }
    bool supports_vision() const { return prefill_multimodal_raw_fn != nullptr; }
    bool supports_idle_compact() const { return compact_prefix_fn != nullptr; }
    bool is_cuda_healthy() const { return is_cuda_healthy_fn ? is_cuda_healthy_fn(ctx) : true; }
    bool reset(std::string& err) { return reset_fn ? reset_fn(ctx, err) : true; }
    ServeEngineStats stats() const { return get_stats_fn(ctx); }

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
    if constexpr (requires(EngineT& e, const std::vector<int32_t>& ids, std::string& err) {
        e.finish_prompt_undo(ids, false, err);
    }) {
        se.finish_undo_fn = [](void* p, const auto& prompt, bool cancelled, std::string& err) {
            return static_cast<EngineT*>(p)->finish_prompt_undo(prompt, cancelled, err);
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
    se.is_cuda_healthy_fn = [](const void*) { return extensa::cuda_is_healthy(); };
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
    se.sample_next_fn = [](void* p,
                           const SamplingParams& sp,
                           const std::vector<int32_t>& recent,
                           int32_t& out_tok,
                           std::string& err,
                           const JsonGrammarRunner* gram,
                           ToolChoiceRunner* tc) {
        return static_cast<EngineT*>(p)->sample_next(sp, recent, out_tok, err, gram, tc);
    };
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
    return se;
}

}  // namespace extensa::server
