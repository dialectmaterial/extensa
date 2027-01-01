#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/batch_scheduler.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/spec_rej_log.hpp"
#include "extensa/core/traced_sampler.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/server/stop_filter.hpp"
#include "generation_runner.hpp"
#include "http_codec.hpp"
#include "openai_handlers.hpp"

#ifdef EXTENSA_MODEL_MISTRAL5
#include "extensa/models/mistral5/engine.hpp"
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/engine.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace extensa::server {

// Sample and score from the very same distribution, including any truncation. The sampled
// logprob and the top_k list (when top_out is set) are both read from that one distribution:
// post-penalty logits, tempered and truncated when sampling, untempered when greedy. The engine
// batch paths (C=1 and C>1) call the same extensa::sample_traced_logprobs, so a traced request
// samples and scores identically at every concurrency.
std::pair<int32_t, double> sample_with_top_logprobs(std::vector<float>& logits, const SamplingParams& sp,
                                                    const std::vector<int32_t>& history, int32_t blocked,
                                                    std::vector<int32_t>& ids, std::vector<double>& mass,
                                                    uint32_t top_k,
                                                    std::vector<std::pair<int32_t, double>>* top_out) {
    return sample_traced_logprobs(logits, sp, history.data(), history.size(), blocked, ids, mass, top_k, top_out);
}

std::pair<int32_t, double> sample_with_logprob(std::vector<float>& logits, const SamplingParams& sp,
                                              const std::vector<int32_t>& history, int32_t blocked,
                                              std::vector<int32_t>& ids, std::vector<double>& mass) {
    return sample_with_top_logprobs(logits, sp, history, blocked, ids, mass, 0, nullptr);
}

namespace {

// Match the actual typed binder callback, never a user-controlled model name.
using CopyLogits = bool (*)(void*, std::vector<float>&, std::string&);
template <class Engine>
CopyLogits logits_for(const ServeEngine& engine) {
    if (engine.sample_allowed_fn != bind_serve_engine<Engine>(nullptr).sample_allowed_fn) return nullptr;
    return [](void* ctx, std::vector<float>& row, std::string& err) {
        return static_cast<Engine*>(ctx)->copy_logits_to_host(row, err);
    };
}

CopyLogits resolve_logits(const ServeEngine& engine) {
#ifdef EXTENSA_MODEL_MISTRAL5
    if (auto fn = logits_for<models::mistral5::Mistral5Engine>(engine)) return fn;
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
    if (auto fn = logits_for<models::qwen4_moe::Qwen4Engine>(engine)) return fn;
#endif
    (void) engine;
    return nullptr;
}

// Single-pass O(T) prefix hint extraction directly from encode_chat turn boundaries
// (eliminates O(T^2) repeated full-history re-tokenization and supports Anthropic cache_control breakpoints).
void compute_prefix_hints_from_boundaries(const std::vector<tokenizer::ChatMessage>& msgs,
                                          bool tools_enabled,
                                          tokenizer::ToolSyntax syntax,
                                          uint32_t prompt_len,
                                          const std::vector<uint32_t>& turn_boundaries,
                                          const std::vector<uint32_t>& priority_boundaries,
                                          uint32_t& sys_prefix_hint,
                                          std::vector<uint32_t>& extra_ckpt_hints) {
    sys_prefix_hint = 0;
    extra_ckpt_hints.clear();
    if (prompt_len == 0 || turn_boundaries.empty()) return;

    size_t leading_sys = 0;
    while (leading_sys < msgs.size() && (msgs[leading_sys].role == "system" || msgs[leading_sys].role == "developer")) {
        ++leading_sys;
    }

    // In Qwen4, turn_boundaries has an optional entry at index 0 for the tools block
    // followed by one boundary per message in order. Tekken puts the tools boundary right after the
    // leading system messages, so the same index is the end of its system + tools head.
    const size_t tools_offset = tools_enabled ? 1u : 0u;
    if ((leading_sys > 0 || tools_enabled) && leading_sys < msgs.size()) {
        const size_t sys_bidx = tools_offset + leading_sys - 1u;
        if (sys_bidx < turn_boundaries.size() && turn_boundaries[sys_bidx] < prompt_len) {
            sys_prefix_hint = turn_boundaries[sys_bidx];
        }
    }

    std::unordered_set<uint32_t> seen;
    if (sys_prefix_hint > 0) seen.insert(sys_prefix_hint);

    // Explicit Anthropic cache_control breakpoints first
    for (uint32_t b : priority_boundaries) {
        if (b >= 64u && b < prompt_len && seen.insert(b).second) {
            extra_ckpt_hints.push_back(b);
        }
    }

    // Assistant turn boundaries for multi-turn conversation branching.
    // Emitting EVERY historical assistant boundary forces prefill_cached() to split a cold multi-turn
    // prompt into 5-20 separate forward_batch() calls, re-streaming 13 GB of PCIe MoE experts PER TURN!
    // Instead, emit ONLY the single highest-value pre-last-message boundary (immediately preceding the
    // final user/tool turn) so editing/regenerating the last turn hits the cache immediately while a
    // cold multi-turn conversation executes in <= 2 contiguous prefill passes!
    if (msgs.size() > leading_sys + 1u) {
        // Pre-last-message boundary: end of message (msgs.size() - 2) right before the final message.
        // Tekken merges consecutive same-role messages, so count from the end (its last boundary is the prompt end).
        const size_t pre_last_bidx = syntax == tokenizer::ToolSyntax::MistralTekken
                                         ? std::max<size_t>(turn_boundaries.size(), 2u) - 2u
                                         : tools_offset + (msgs.size() - 2u);
        if (pre_last_bidx < turn_boundaries.size()) {
            const uint32_t pos = turn_boundaries[pre_last_bidx];
            if (pos > sys_prefix_hint + 64u && pos < prompt_len && seen.insert(pos).second) {
                extra_ckpt_hints.push_back(pos);
            }
        }
        // After tool calls, the next question leaves out their results and goes on from before the last user message.
        size_t asked = msgs.size() - 1u;
        while (asked > leading_sys && msgs[asked].role != "user") --asked;
        if (asked > leading_sys && asked + 1u < msgs.size() && tools_offset + asked - 1u < turn_boundaries.size()) {
            const uint32_t pos = turn_boundaries[tools_offset + asked - 1u];
            if (pos > sys_prefix_hint + 64u && pos < prompt_len && seen.insert(pos).second) {
                extra_ckpt_hints.push_back(pos);
            }
        }
    }
    std::sort(extra_ckpt_hints.begin(), extra_ckpt_hints.end());
}

// Decodes the tokens MistralToolChoicePrefix constrains, one per call. Tokens with a single legal value are
// emitted without computing logits. The rest are sampled under the constraint when the engine supports it
// (ServeEngine::sample_allowed_fn). Otherwise an illegal sample is replaced by the only sensible control token
// or, inside a name, sampled again. Reasoning is always sampled freely: only ending it early needs a fix-up.
class MistralForcedDecoder {
public:
    MistralForcedDecoder(ServeEngine& engine, const tokenizer::TiktokenTokenizer& tok, const GenerationParams& params)
        : engine_(engine), tok_(tok), params_(params) {}

    // `prev` is the last emitted token, not yet forwarded; -1 right after prefill.
    bool next(int32_t prev, const std::vector<int32_t>& generated, int32_t& out, std::string& err) {
        using Phase = MistralToolChoicePrefix::Phase;
        const auto& prefix = *params_.mistral_tool_prefix;
        const auto& fmt = tok_.chat_format();
        if (pos_ == queue_.size()) set_queue(prefix.forced_tokens(kMaxForced));
        if (pos_ < queue_.size()) {
            if (prev >= 0 && !engine_.forward_token(prev, /*compute_logits=*/false, err)) return false;
            out = queue_[pos_++];
            return true;
        }

        const Phase phase = prefix.state().phase;
        const bool masked = phase != Phase::Thinking && engine_.sample_allowed_fn != nullptr;
        if (phase == Phase::Thinking && engine_.supports_fused_decode_step()) {
            if (!engine_.forward_token_and_sample(prev, params_.sampling, generated, out, err)) {
                return false;
            }
        } else {
            if (prev >= 0 && !engine_.forward_token(prev, /*compute_logits=*/true, err)) return false;
            if (masked) {
                const TokenAllowFn allow{[](const void* p, int32_t id) {
                                             const auto& c = *static_cast<const MistralToolChoicePrefix*>(p);
                                             return c.is_token_allowed(c.state(), id);
                                         },
                                         &prefix};
                if (!engine_.sample_allowed_fn(engine_.ctx, params_.sampling, generated, allow, out, err)) return false;
            } else if (!engine_.sample_next(params_.sampling, generated, out, err)) {
                return false;
            }
        }
        if (prefix.is_token_allowed(prefix.state(), out)) return true;
        if (phase == Phase::Thinking) {
            out = fmt.think_close_id;  // it tried to end the turn or call a tool from inside its reasoning
            return true;
        }
        if (phase != Phase::Name) {
            out = fmt.tool_open_id;
            return true;
        }

        SamplingParams retry = params_.sampling;
        retry.temperature = std::max(1.0f, retry.temperature);
        retry.top_p = 1.0f;
        retry.top_k = 0;
        for (uint32_t i = 0; !masked && i < kNameRetries; ++i) {
            retry.seed += 0x9E3779B97F4A7C15ull;
            if (!engine_.sample_next(retry, generated, out, err)) return false;
            if (prefix.is_token_allowed(prefix.state(), out)) return true;
        }
        // The model does not want any declared name: end the current one if complete, else take the first match.
        const std::string& so_far = prefix.state().name;
        std::vector<int32_t> rest;
        if (!prefix.is_token_allowed(prefix.state(), fmt.tool_args_id)) {
            for (const auto& name : params_.mistral_tool_names) {
                if (!name.starts_with(so_far)) continue;
                rest = tok_.encode(std::string_view(name).substr(so_far.size()), /*allow_special=*/false);
                break;
            }
        }
        rest.push_back(fmt.tool_args_id);
        set_queue(std::move(rest));
        out = queue_[pos_++];
        return true;
    }

private:
    static constexpr uint32_t kMaxForced = 256;
    static constexpr uint32_t kNameRetries = 16;

    void set_queue(std::vector<int32_t> ids) {
        queue_ = std::move(ids);
        pos_ = 0;
    }

    ServeEngine& engine_;
    const tokenizer::TiktokenTokenizer& tok_;
    const GenerationParams& params_;
    std::vector<int32_t> queue_;
    size_t pos_{0};
};

bool idle_think_compact_enabled() {
    return extensa::env::parse_env_bool("EXTENSA_IDLE_THINK_COMPACT", true);
}

uint32_t default_max_thinking_tokens() {
    return static_cast<uint32_t>(extensa::env::parse_env_u64(
        "EXTENSA_MAX_THINKING_TOKENS", 0ull, 0ull,
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()), /*clamp=*/true));
}

constexpr uint32_t kThinkWrapGraceTokens = 64u;
constexpr uint32_t kThinkOffRetries = 16u;
constexpr std::string_view kThinkWrapCue =
    "\nI have enough information; I will now produce the final response or tool call.\n";
constexpr std::string_view kThinkWrapCueShort = "\nNow answering.\n";

const char* stop_reason_log_label(StopReasonKind k) {
    switch (k) {
        case StopReasonKind::Eos: return "stop";
        case StopReasonKind::MaxTokens: return "length";
        case StopReasonKind::StopSequence: return "stop_sequence";
        case StopReasonKind::ToolCalls: return "tool_calls";
        case StopReasonKind::Cancelled: return "cancelled";
        case StopReasonKind::Error: return "error";
    }
    return "unknown";
}

constexpr uint64_t kMaxRequestDecodedImageBytes = 64ull * 1024ull * 1024ull;  // 64 MiB RGB budget per request

}  // namespace

bool is_thinking_wrap_boundary(std::string_view piece) noexcept {
    if (piece.empty()) return false;
    if (piece.find('\n') != std::string_view::npos) return true;
    size_t end = piece.size();
    while (end > 0u && (piece[end - 1u] == ' ' || piece[end - 1u] == '\t' || piece[end - 1u] == '\r')) {
        --end;
    }
    if (end == 0u) return false;
    const char last = piece[end - 1u];
    if (last == '.' || last == '?' || last == '!') return true;
    if (end >= 3u) {
        const std::string_view tail = piece.substr(end - 3u, 3u);
        if (tail == "\xE3\x80\x82" || tail == "\xEF\xBC\x9F" || tail == "\xEF\xBC\x81") return true;
    }
    return false;
}

bool is_tekken(const tokenizer::TiktokenTokenizer& tok) {
    return tok.chat_format().tool_syntax == tokenizer::ToolSyntax::MistralTekken;
}

bool render_tools_for_format(const tokenizer::TiktokenTokenizer& tok, std::vector<std::string>& tools,
                             std::string& err) {
    if (!is_tekken(tok)) return true;
    for (size_t i = 0; i < tools.size(); ++i) {
        std::string rendered;
        if (!mistral_tool_json(tools[i], rendered)) {
            err = "tools[" + std::to_string(i) +
                  "] is invalid: description must be a string and the parameter schema an object";
            return false;
        }
        tools[i] = std::move(rendered);
    }
    return true;
}

bool apply_tool_choice(const tokenizer::TiktokenTokenizer& tok, ToolChoiceSpec spec, GenerationParams& gen) {
    if (!gen.tools_enabled) return false;
    const bool forced = spec.mode == ToolChoiceMode::Required || spec.mode == ToolChoiceMode::Named;
    const auto& fmt = tok.chat_format();
    if (is_tekken(tok)) {
        gen.stop_after_first_tool = spec.disable_parallel;
        if (forced) {
            gen.mistral_tool_names = spec.allowed_names;
            const bool allow_thinking =
                tokenizer::normalize_reasoning_effort(gen.chat_opts.reasoning_effort) != "off";
            gen.mistral_tool_prefix =
                std::make_unique<MistralToolChoicePrefix>(std::move(spec), tok, allow_thinking);
        }
    } else if (forced || spec.disable_parallel) {
        gen.tool_choice_runner =
            std::make_unique<ToolChoiceRunner>(std::move(spec), &tok, fmt.tool_open_id, fmt.tool_close_id);
    }
    return forced;
}

bool validate_request_images(std::vector<RawImagePayload>& images,
                             const ServeEngine& engine,
                             std::string& err) {
    if (images.empty()) return true;
    if (!engine.supports_vision()) {
        err = "active model backend does not support image inputs";
        return false;
    }
    uint64_t total_rgb_bytes = 0;
    for (auto& img : images) {
        std::string img_err;
        if (!engine.validate_image(img, img_err)) {
            err = "failed to decode image (" + img.media_type + "): " + img_err;
            return false;
        }
        const uint64_t rgb_bytes =
            !img.decoded_rgb.empty()
                ? static_cast<uint64_t>(img.decoded_rgb.size())
                : (static_cast<uint64_t>(img.decoded_width) * img.decoded_height * 3ull);
        if (rgb_bytes > kMaxRequestDecodedImageBytes ||
            total_rgb_bytes > kMaxRequestDecodedImageBytes - rgb_bytes) {
            err = "total decoded image memory exceeds 64 MiB per-request limit";
            return false;
        }
        total_rgb_bytes += rgb_bytes;
    }
    return true;
}

void run_generation(socket_t fd,
                    GenerationParams& params,
                    ServeEngine& engine,
                    const tokenizer::TiktokenTokenizer& tok,
                    const GenerationCallbacks& cb,
                    GenerationResult& res,
                    Metrics& metrics) {
    res = GenerationResult{};
    const auto copy_logits = params.trace ? resolve_logits(engine) : nullptr;
    if (params.trace && !copy_logits) {
        res.prompt_invalid = true;
        res.err = "logprobs unavailable for this engine";
        return;
    }

    std::vector<int32_t> prompt_ids;
    uint32_t sys_prefix_hint = 0;
    std::vector<uint32_t> extra_ckpt_hints;
    std::vector<uint32_t> priority_bounds;
    if (params.continuation_tracker != nullptr && params.trace == nullptr && params.images.empty()) {
        ContinuationMatch cm = params.continuation_tracker->match_and_build(
            params.messages, params.chat_opts, params.tools_enabled, tok);
        if (cm.kind != ContinuationKind::None && !cm.prompt_ids.empty() && cm.prompt_ids.size() < engine.max_ctx()) {
            res.continuation_kind = cm.kind;
            prompt_ids = std::move(cm.prompt_ids);
            sys_prefix_hint = cm.sys_prefix_hint;
            extra_ckpt_hints = std::move(cm.extra_ckpt_hints);
            priority_bounds = std::move(cm.priority_ckpt_hints);
        }
    }
    if (prompt_ids.empty()) {
        std::vector<uint32_t> turn_bounds;
        prompt_ids = tok.encode_chat(params.messages, params.chat_opts, &turn_bounds, &priority_bounds);
        if (prompt_ids.empty() || prompt_ids.size() >= engine.max_ctx()) {
            res.prompt_invalid = true;
            res.err = "prompt empty or exceeds context length";
            return;
        }
        compute_prefix_hints_from_boundaries(params.messages, params.tools_enabled, tok.chat_format().tool_syntax,
                                             static_cast<uint32_t>(prompt_ids.size()),
                                             turn_bounds, priority_bounds,
                                             sys_prefix_hint, extra_ckpt_hints);
    }

    std::optional<SseKeepalive> keepalive;
    if (cb.on_stream_open) {
        if (!cb.on_stream_open()) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            return;
        }
        if (cb.keepalive_ms) {
            compat::set_socket_timeout_ms(fd, SO_SNDTIMEO, 5000);
            keepalive.emplace(fd, cb.keepalive_ms);
        }
    }

    struct SocketCancelCtx {
        socket_t fd;
        SseKeepalive* keepalive;
        bool disconnected{false};
    };
    SocketCancelCtx cancel_ctx{fd, keepalive ? &*keepalive : nullptr};
    CancelCheck cancel_check{
        [](void* p) -> bool {
            if (server_stop_requested()) return true;
            auto* c = static_cast<SocketCancelCtx*>(p);
            if (!c->disconnected)
                c->disconnected = c->keepalive ? c->keepalive->client_gone() : is_client_disconnected(c->fd);
            return c->disconnected;
        },
        &cancel_ctx,
    };

    // Let each protocol terminate a live stream with its normal error frame.
    auto shutting_down = [&]() {
        if (cancel_ctx.disconnected || !server_stop_requested()) return false;
        res.stop_reason = StopReasonKind::Error;
        res.err = "server shutting down";
        return true;
    };

    // Batched + Radix Tree prefix-cached prefill with mid-prefill disconnect cancellation.
    const auto t_pf0 = std::chrono::steady_clock::now();
    std::vector<int32_t> expanded_ids;
    bool pf_ok = false;
    if (!params.images.empty()) {
        pf_ok = engine.prefill_multimodal_raw(prompt_ids, params.images, expanded_ids, res.cached_tokens, res.err,
                                              sys_prefix_hint, cancel_check, &res.prefill_cancelled);
        res.prompt_tokens = static_cast<uint32_t>(expanded_ids.empty() ? prompt_ids.size() : expanded_ids.size());
    } else {
        res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        pf_ok = engine.prefill_cached(prompt_ids, res.cached_tokens, res.err,
                                      sys_prefix_hint, extra_ckpt_hints,
                                      cancel_check, &res.prefill_cancelled);
    }
    // A partial heartbeat can fail after the final poll, even on prefill error.
    if (keepalive) {
        if (!keepalive->finish()) cancel_ctx.disconnected = true;
        compat::set_socket_timeout_ms(fd, SO_SNDTIMEO, 30000);
    }
    res.client_alive = !cancel_ctx.disconnected;
    const uint32_t max_tokens = (res.prompt_tokens < engine.max_ctx())
                                    ? std::min<uint32_t>(params.max_tokens, engine.max_ctx() - res.prompt_tokens)
                                    : 0u;
    res.prefill_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    metrics.hit_ratio = pf_ok && res.prompt_tokens ? double(res.cached_tokens) / res.prompt_tokens : -1;
    metrics.publish();
    const auto& st = metrics.stats;
    const auto evictions = st.radix.evictions - std::min(st.radix.evictions, metrics.previous_evictions);
    metrics.previous_evictions = st.radix.evictions;
    if (pf_ok && res.prompt_tokens > 8192 && 2ull * res.cached_tokens < res.prompt_tokens) {
        const auto& ids = expanded_ids.empty() ? prompt_ids : expanded_ids;
        uint64_t hash = 14695981039346656037ull;
        for (size_t i = 0; i < std::min<size_t>(sys_prefix_hint, ids.size()); ++i)
            hash = (hash ^ static_cast<uint32_t>(ids[i])) * 1099511628211ull;
        std::fprintf(stderr, "[extensa-srv] prefix_divergence req=%s prompt=%u cached=%u live_idx=%d radix_idx=%d "
                     "head_hash=%016llx reasoning_effort=%s tools=%zu ram_evictions_delta=%llu host_mem_available_mib=%llu\n",
                     params.req_id.c_str(), res.prompt_tokens, res.cached_tokens, st.live_lcp, st.radix_lcp,
                     static_cast<unsigned long long>(hash), params.chat_opts.reasoning_effort.c_str(),
                     params.chat_opts.tools.size(), static_cast<unsigned long long>(evictions),
                     static_cast<unsigned long long>(query_host_mem_info().available_bytes >> 20));
    }
    if (!pf_ok) {
        if (res.prefill_cancelled && shutting_down()) return;
        if (res.prefill_cancelled) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            std::fprintf(stderr, "[extensa-srv] req=%s prompt=%u/%uc cancelled during prefill (%.2fs)\n",
                         params.req_id.c_str(), res.prompt_tokens, res.cached_tokens, res.prefill_sec);
        } else if (!params.images.empty() && res.prompt_tokens >= engine.max_ctx()) {
            // Engine rejected multimodal expansion before mutating KV state; return 400 (or stream error) cleanly.
            if (res.err.empty()) res.err = "prompt exceeds context length after image expansion";
            if (cb.on_stream_open) {
                res.stop_reason = StopReasonKind::Error;
            } else {
                res.prompt_invalid = true;
            }
        } else {
            res.prefill_failed = true;
            res.stop_reason = StopReasonKind::Error;
        }
        return;
    }

    if (res.prompt_tokens >= engine.max_ctx()) {
        res.err = "prompt exceeds context length after image expansion";
        if (cb.on_stream_open) {
            res.stop_reason = StopReasonKind::Error;
        } else {
            res.prompt_invalid = true;
        }
        return;
    }

    if (cancel_check.is_cancelled()) {
        if (shutting_down()) return;
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
        std::fprintf(stderr, "[extensa-srv] req=%s prompt=%u/%uc cancelled after prefill\n",
                     params.req_id.c_str(), res.prompt_tokens, res.cached_tokens);
        return;
    }

    if (cb.on_prefill_done && !cb.on_prefill_done(res.prompt_tokens, res.cached_tokens)) {
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
        return;
    }

    if (params.trace) {
        params.trace->samples.reserve(max_tokens);
        if (params.trace->include_prompt) params.trace->prompt = expanded_ids.empty() ? prompt_ids : expanded_ids;
    }
    const int32_t eos_id = tok.eos_token_id();
    const int32_t eot_id = tok.eot_token_id();
    const tokenizer::ChatFormatSpec& fmt = tok.chat_format();
    const bool tekken = is_tekken(tok);
    const int32_t think_start_id = fmt.think_open_id;
    const int32_t think_end_id = fmt.think_close_id;
    const bool thinking_off = (tokenizer::normalize_reasoning_effort(params.chat_opts.reasoning_effort) == "off");
    // Qwen4's prompt already opens <think>. A Tekken model opens [THINK] itself, tracked by mistral_parser.
    bool in_think = (!tekken && !thinking_off && think_start_id >= 0);
    bool saw_think_end = false;
    uint32_t think_span_tokens = 0;

    // Soft-to-hard thinking budget-forcing with an always-on answer reserve.
    const uint32_t explicit_think_budget =
        params.max_thinking_tokens.has_value() ? *params.max_thinking_tokens : default_max_thinking_tokens();
    const uint32_t answer_reserve =
        thinking_off ? 0u : compute_thinking_answer_reserve(max_tokens, params.thinking_answer_reserve);
    const bool budget_forcing_active =
        !thinking_off && think_end_id >= 0 && (explicit_think_budget > 0u || answer_reserve > 0u);
    const uint32_t hard_close_rem_floor =
        (answer_reserve > 0u)
            ? std::max<uint32_t>(2u, answer_reserve - std::min<uint32_t>(kThinkWrapGraceTokens, answer_reserve / 2u))
            : 2u;
    bool think_wrap_waiting = false;
    bool think_budget_enforced = false;
    uint32_t think_wrap_wait_tokens = 0u;

    // Keep <think>...</think> unconstrained; activate grammar / tool_choice on first token after </think>.
    if (params.grammar_runner) {
        params.grammar_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }
    if (params.tool_choice_runner) {
        params.tool_choice_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }

    const int32_t tool_call_open_id =
        params.tools_enabled ? fmt.tool_open_id : -1;
    const int32_t tool_call_close_id =
        params.tools_enabled ? fmt.tool_close_id : -1;
    StreamingToolCallParser tool_parser(params.tools_enabled ? &params.tool_schemas : nullptr);
    StopSequenceFilter stop_filter(std::move(params.stop_sequences));
    std::vector<ToolStreamEvent> tool_events;
    std::optional<MistralToolCallParser> mistral_parser;
    if (tekken) mistral_parser.emplace(fmt);
    std::vector<MistralStreamEvent> mistral_events;
    MistralForcedDecoder forced_decoder(engine, tok, params);
    bool in_tool = false;
    bool saw_any_tool_open = false;
    bool stopped_by_disable_parallel = false;
    std::string utf8_pending;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    res.stop_reason = StopReasonKind::MaxTokens;

    // Opt-in rejection-trace logging (EXTENSA_SPEC_LOG_PATH): reset this thread's round buffer so an
    // aborted previous request can never leak rounds into this request's trace.
    core::SpecRejLog::begin_request();

    const auto t_dec0 = std::chrono::steady_clock::now();
    const uint64_t spec_rounds_before = engine.stats().spec_rounds;
    const uint64_t spec_acc_before = engine.stats().spec_accepted;

    auto dispatch_tool_events = [&]() -> bool {
        for (const auto& ev : tool_events) {
            if (cb.on_tool_event && !cb.on_tool_event(ev)) {
                res.client_alive = false;
                res.stop_reason = StopReasonKind::Cancelled;
                tool_events.clear();
                return false;
            }
        }
        tool_events.clear();
        return true;
    };

    auto emit_delta_text = [&](bool is_reasoning, std::string_view text) -> bool {
        if (text.empty()) return true;
        if (is_reasoning) res.full_reasoning.append(text.data(), text.size());
        else res.full_content.append(text.data(), text.size());
        if (cb.on_text_delta && !cb.on_text_delta(is_reasoning, text)) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            return false;
        }
        return true;
    };

    // Visible text goes through the stop-sequence filter. Returns false when generation must end.
    auto emit_visible_text = [&](std::string_view text) -> bool {
        std::string safe_out;
        const bool matched_stop = stop_filter.push(text, safe_out);
        if (!safe_out.empty() && !emit_delta_text(/*is_reasoning=*/false, safe_out)) return false;
        if (matched_stop) {
            res.stop_reason = StopReasonKind::StopSequence;
            res.matched_stop_sequence = stop_filter.matched_stop();
            res.has_matched_stop = true;
            return false;
        }
        return true;
    };

    // Forwards mistral_events to the protocol callbacks. With parallel calls disabled, anything after the
    // first finished call is dropped and `first_tool_done` is set.
    bool first_tool_done = false;
    auto dispatch_mistral_events = [&]() -> bool {
        bool ok = true;
        for (auto& ev : mistral_events) {
            using Kind = MistralStreamEvent::Kind;
            if (ev.kind == Kind::ReasoningDelta) {
                ok = emit_delta_text(/*is_reasoning=*/true, ev.text);
            } else if (ev.kind == Kind::ContentDelta) {
                ok = emit_visible_text(ev.text);
            } else {
                ToolStreamEvent out;
                out.index = ev.index;
                if (ev.kind == Kind::ToolStart) {
                    std::string held;
                    stop_filter.flush(held);
                    ok = emit_delta_text(/*is_reasoning=*/false, held);
                    out.kind = ToolStreamEvent::Kind::ToolStart;
                    out.name = std::move(ev.name);
                } else if (ev.kind == Kind::ArgsDelta) {
                    out.kind = ToolStreamEvent::Kind::ArgsDelta;
                    out.json_delta = std::move(ev.text);
                } else {
                    out.kind = ToolStreamEvent::Kind::ToolEnd;
                    first_tool_done = params.stop_after_first_tool;
                }
                if (ok) {
                    tool_events.push_back(std::move(out));
                    ok = dispatch_tool_events();
                }
            }
            if (!ok || first_tool_done) break;
        }
        mistral_events.clear();
        return ok;
    };

    auto emit_mistral_tok = [&](int32_t next_tok) -> bool {
        MistralToolCallParser& parser = *mistral_parser;
        const bool was_reasoning = parser.in_reasoning();
        const bool special = next_tok < fmt.num_leading_specials;
        if (was_reasoning && !special) ++res.reasoning_tokens;
        const bool call_token =
            next_tok == fmt.tool_open_id || next_tok == fmt.tool_args_id || next_tok == fmt.tool_call_id_id;
        if (call_token && !params.tools_enabled) {
            parser.on_text(tok.decode_token(next_tok), mistral_events);  // no tools declared: plain text, as for Qwen4
        } else {
            parser.on_token(next_tok, special ? std::string{} : tok.decode_token(next_tok), mistral_events);
        }
        if (was_reasoning && !parser.in_reasoning() && think_end_id >= 0 && next_tok == think_end_id &&
            !saw_think_end) {
            saw_think_end = true;
            think_span_tokens = res.reasoning_tokens;
        }
        if (!dispatch_mistral_events()) return false;
        if (first_tool_done) {
            res.stop_reason = StopReasonKind::ToolCalls;
            return false;
        }
        return true;
    };

    auto emit_generated_tok = [&](int32_t next_tok) -> bool {
        generated.push_back(next_tok);
        if (params.grammar_runner) {
            (void) params.grammar_runner->accept_token(next_tok);
        }
        if (params.tool_choice_runner) {
            (void) params.tool_choice_runner->accept_token(next_tok);
        }
        if (params.mistral_tool_prefix) {
            (void) params.mistral_tool_prefix->accept(next_tok);
        }
        if (tekken) return emit_mistral_tok(next_tok);
        if (!in_tool && think_end_id >= 0 && next_tok == think_end_id) {
            if (in_think && !saw_think_end) {
                saw_think_end = true;
                think_span_tokens = static_cast<uint32_t>(generated.size() - 1u);
            }
            if (!utf8_pending.empty()) {
                if (!emit_delta_text(/*is_reasoning=*/true, utf8_pending)) return false;
                utf8_pending.clear();
            }
            in_think = false;
            return true;
        }
        if (!in_tool && think_start_id >= 0 && next_tok == think_start_id) {
            in_think = true;
            return true;
        }
        if (in_think && !in_tool && tool_call_open_id >= 0 && next_tok == tool_call_open_id &&
            !params.grammar_runner && !params.tool_choice_runner) {
            // The model sometimes calls a tool without closing its <think> block: the call ends it. Kept as reasoning,
            // it would be lost, with an empty answer. The runners above wait for </think>.
            if (!utf8_pending.empty()) {
                if (!emit_delta_text(/*is_reasoning=*/true, utf8_pending)) return false;
                utf8_pending.clear();
            }
            in_think = false;
        }
        if (!in_think && tool_call_open_id >= 0 && next_tok == tool_call_open_id) {
            if (!in_tool) {
                if (!utf8_pending.empty()) {
                    const std::string pending = std::exchange(utf8_pending, {});
                    if (!emit_visible_text(pending)) return false;
                }
                std::string held;
                stop_filter.flush(held);
                if (!held.empty() && !emit_delta_text(/*is_reasoning=*/false, held)) return false;
                in_tool = true;
                saw_any_tool_open = true;
            }
            tool_parser.on_tool_open(tool_events);
            return dispatch_tool_events();
        }
        if (in_tool && tool_call_close_id >= 0 && next_tok == tool_call_close_id) {
            if (!utf8_pending.empty()) {
                tool_parser.on_text(utf8_pending, tool_events);
                utf8_pending.clear();
            }
            tool_parser.on_tool_close(tool_events);
            in_tool = false;
            if (!dispatch_tool_events()) return false;
            if (params.tool_choice_runner && params.tool_choice_runner->should_stop_after_tool()) {
                stopped_by_disable_parallel = true;
                res.stop_reason = StopReasonKind::ToolCalls;
                return false;
            }
            return true;
        }

        const auto piece = tok.decode_token(next_tok);
        if (in_think && !in_tool && !piece.empty() && tok.special_id(piece) != next_tok) ++res.reasoning_tokens;
        utf8_pending += piece;
        const std::string ready = drain_valid_utf8(utf8_pending);
        if (!ready.empty()) {
            if (in_think) {
                return emit_delta_text(/*is_reasoning=*/true, ready);
            }
            if (in_tool) {
                tool_parser.on_text(ready, tool_events);
                return dispatch_tool_events();
            }
            return emit_visible_text(ready);
        }
        return true;
    };

    auto is_currently_thinking = [&]() -> bool {
        return tekken ? mistral_parser->in_reasoning() : (in_think && !in_tool);
    };

    auto sample_traced = [&](int32_t& out) {
        auto& trace = *params.trace;
        if (!copy_logits(engine.ctx, trace.logits, res.err)) return false;
        const int32_t blocked = generated.empty() && tekken && thinking_off ? think_start_id : -1;
        auto* top = trace.top_k > 0 ? &trace.top.emplace_back() : nullptr;
        const auto sample = sample_with_top_logprobs(trace.logits, params.sampling, generated, blocked,
                                                      trace.candidates, trace.mass, trace.top_k, top);
        if (sample.first < 0) {
            res.err = "no finite logits";
            return false;
        }
        trace.samples.push_back(sample);
        out = sample.first;
        return true;
    };

    // First token after prefill.
    auto sample_first_tok = [&](int32_t& out) -> bool {
        if (params.mistral_tool_prefix && params.mistral_tool_prefix->is_constraining()) {
            return forced_decoder.next(-1, generated, out, res.err);
        }
        if (tekken && params.grammar_runner) {
            if (thinking_off) {
                params.grammar_runner->set_activate_after(-1);
                return engine.sample_next(params.sampling, generated, out, res.err,
                                          params.grammar_runner.get(), params.tool_choice_runner.get());
            }
            // The model decides whether to reason first. If it does, the grammar starts after [/THINK];
            // otherwise the same logits are sampled again under the grammar.
            if (!engine.sample_next(params.sampling, generated, out, res.err)) return false;
            const bool thinks = out == think_start_id;
            params.grammar_runner->set_activate_after(thinks ? think_end_id : -1);
            if (thinks) return true;
        }
        if (tekken && thinking_off && think_start_id >= 0 && !params.grammar_runner) {
            if (engine.sample_allowed_fn != nullptr) {
                const int32_t blocked = think_start_id;
                const TokenAllowFn allow{[](const void* p, int32_t id) {
                                             return id != *static_cast<const int32_t*>(p);
                                         },
                                         &blocked};
                if (!engine.sample_allowed_fn(engine.ctx, params.sampling, generated, allow, out, res.err)) {
                    return false;
                }
                if (out >= 0) return true;
            }
            if (!engine.sample_next(params.sampling, generated, out, res.err)) return false;
            if (out != think_start_id) return true;
            SamplingParams retry = params.sampling;
            retry.temperature = std::max(1.0f, retry.temperature);
            retry.top_p = 1.0f;
            retry.top_k = 0;
            for (uint32_t i = 0; i < kThinkOffRetries; ++i) {
                retry.seed += 0x9E3779B97F4A7C15ull;
                if (!engine.sample_next(retry, generated, out, res.err)) return false;
                if (out != think_start_id) return true;
            }
            return true;
        }
        return engine.sample_next(params.sampling, generated, out, res.err, params.grammar_runner.get(),
                                  params.tool_choice_runner.get());
    };

    bool hit_natural_eos = false;
    if (max_tokens > 0 && !cancel_check.is_cancelled()) {
        int32_t cur_tok = -1;
        if (!(params.trace ? sample_traced(cur_tok) : sample_first_tok(cur_tok))) {
            res.stop_reason = StopReasonKind::Error;
        } else if (cur_tok == eos_id || cur_tok == eot_id) {
            hit_natural_eos = true;
            res.stop_reason = StopReasonKind::Eos;
        } else if (emit_generated_tok(cur_tok)) {
            std::vector<int32_t> step_toks;
            bool complete_round = false;

            auto force_close_thinking = [&]() -> bool {
                const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                if (rem < 2u) return true;
                complete_round = false;
                if (!engine.forward_token(cur_tok, /*compute_logits=*/false, res.err)) {
                    res.stop_reason = StopReasonKind::Error;
                    return false;
                }
                const uint32_t min_answer_left =
                    (answer_reserve > 0u) ? std::max<uint32_t>(1u, answer_reserve / 4u) : 1u;
                const uint32_t max_cue_tokens =
                    (rem > min_answer_left + 1u) ? (rem - min_answer_left - 1u) : 0u;
                std::vector<int32_t> inject_ids;
                if (max_cue_tokens > 0u) {
                    auto full_cue = tok.encode(kThinkWrapCue, /*allow_special=*/false);
                    if (!full_cue.empty() && full_cue.size() <= max_cue_tokens) {
                        inject_ids = std::move(full_cue);
                    } else {
                        auto short_cue = tok.encode(kThinkWrapCueShort, /*allow_special=*/false);
                        if (!short_cue.empty() && short_cue.size() <= max_cue_tokens) {
                            inject_ids = std::move(short_cue);
                        }
                    }
                }
                inject_ids.push_back(think_end_id);
                for (size_t i = 0; i < inject_ids.size(); ++i) {
                    const int32_t t = inject_ids[i];
                    if (!emit_generated_tok(t)) return false;
                    cur_tok = t;
                    if (i + 1u < inject_ids.size()) {
                        if (!engine.forward_token(t, /*compute_logits=*/false, res.err)) {
                            res.stop_reason = StopReasonKind::Error;
                            return false;
                        }
                    }
                }
                think_wrap_waiting = false;
                think_budget_enforced = true;
                complete_round = true;
                return true;
            };

            while (generated.size() < max_tokens && res.client_alive) {
                if (std::chrono::steady_clock::now() >= metrics.next_update) metrics.publish();
                if (cancel_check.is_cancelled()) {
                    if (shutting_down()) return;
                    // Only the poll after a fully emitted step qualifies (both speculative and non-speculative).
                    // A failed send exits the loop.
                    res.cancel_decode(engine, complete_round && params.images.empty() && !server_stop_requested(),
                                      prompt_ids, generated, res.err);
                    break;
                }
                if (!is_currently_thinking()) {
                    think_wrap_waiting = false;
                } else if (budget_forcing_active && !think_budget_enforced) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    const bool hit_explicit =
                        (explicit_think_budget > 0u && res.reasoning_tokens >= explicit_think_budget);
                    const bool hit_reserve = (answer_reserve > 0u && rem <= answer_reserve);
                    if (!think_wrap_waiting && (hit_explicit || hit_reserve)) {
                        think_wrap_waiting = true;
                        think_wrap_wait_tokens =
                            (hit_explicit && res.reasoning_tokens > explicit_think_budget)
                                ? (res.reasoning_tokens - explicit_think_budget)
                                : 0u;
                    }
                    if (think_wrap_waiting) {
                        const bool is_special_tok =
                            tekken ? (cur_tok < fmt.num_leading_specials)
                                   : (cur_tok == think_start_id || cur_tok == think_end_id ||
                                      cur_tok == tool_call_open_id || cur_tok == tool_call_close_id);
                        const bool at_boundary =
                            !is_special_tok && is_thinking_wrap_boundary(tok.decode_token(cur_tok));
                        if (rem >= 2u &&
                            (at_boundary || think_wrap_wait_tokens >= kThinkWrapGraceTokens ||
                             rem <= hard_close_rem_floor)) {
                            if (!force_close_thinking()) break;
                            if (generated.size() >= max_tokens) break;
                        }
                    }
                }
                complete_round = false;
                if (params.mistral_tool_prefix && params.mistral_tool_prefix->is_constraining()) {
                    if (!forced_decoder.next(cur_tok, generated, cur_tok, res.err)) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                    if (think_wrap_waiting && is_currently_thinking()) ++think_wrap_wait_tokens;
                    complete_round = true;
                } else if (!params.trace && engine.has_drafter() && !think_wrap_waiting) {
                    uint32_t spec_rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (budget_forcing_active && !think_budget_enforced && is_currently_thinking()) {
                        uint32_t dist = spec_rem;
                        if (explicit_think_budget > 0u) {
                            dist = std::min(dist, (res.reasoning_tokens < explicit_think_budget)
                                                      ? (explicit_think_budget - res.reasoning_tokens)
                                                      : 1u);
                        }
                        if (answer_reserve > 0u) {
                            dist = std::min(dist, (spec_rem > answer_reserve) ? (spec_rem - answer_reserve) : 1u);
                        }
                        spec_rem = std::min(spec_rem, std::max<uint32_t>(1u, dist));
                    }
                    if (!engine.speculative_step(cur_tok, spec_rem, params.sampling, generated, step_toks, res.err,
                                                 params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    bool stop_now = false;
                    for (int32_t t : step_toks) {
                        if (t == eos_id || t == eot_id) {
                            hit_natural_eos = true;
                            res.stop_reason = StopReasonKind::Eos;
                            stop_now = true;
                            break;
                        }
                        if (!emit_generated_tok(t)) {
                            stop_now = true;
                            break;
                        }
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (stop_now) break;
                    complete_round = !step_toks.empty();
                } else {
                    if (params.trace) {
                        if (!engine.forward_token(cur_tok, true, res.err) || !sample_traced(cur_tok)) {
                            res.stop_reason = StopReasonKind::Error;
                            break;
                        }
                    } else if (!engine.forward_token_and_sample(cur_tok, params.sampling, generated, cur_tok, res.err,
                                                         params.grammar_runner.get(),
                                                         params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (cur_tok == eos_id || cur_tok == eot_id) {
                        hit_natural_eos = true;
                        res.stop_reason = StopReasonKind::Eos;
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                    if (think_wrap_waiting && is_currently_thinking()) ++think_wrap_wait_tokens;
                    complete_round = true;
                }
            }
        }
    } else if (max_tokens > 0) {
        if (shutting_down()) return;
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
    }

    if (mistral_parser && res.client_alive && !res.has_matched_stop && res.stop_reason != StopReasonKind::Error &&
        !first_tool_done) {
        mistral_parser->finish(mistral_events);
        (void) dispatch_mistral_events();
        if (mistral_parser->calls().empty() && !mistral_parser->all_valid()) {
            std::fprintf(stderr, "[extensa-srv] req=%s dropped a tool call without name or arguments\n",
                         params.req_id.c_str());
        }
    }

    // Flush any held-back stop-filter suffix when generation ended without hitting a stop sequence or error.
    if (res.client_alive && !in_tool && !res.has_matched_stop && res.stop_reason != StopReasonKind::Error) {
        if (!utf8_pending.empty()) {
            const std::string sanitized_tail = sanitize_utf8_for_json(utf8_pending);
            if (in_think) {
                emit_delta_text(/*is_reasoning=*/true, sanitized_tail);
            } else {
                std::string safe_out;
                const bool matched_stop = stop_filter.push(sanitized_tail, safe_out);
                if (!safe_out.empty()) emit_delta_text(/*is_reasoning=*/false, safe_out);
                if (matched_stop) {
                    res.stop_reason = StopReasonKind::StopSequence;
                    res.matched_stop_sequence = stop_filter.matched_stop();
                    res.has_matched_stop = true;
                }
            }
            utf8_pending.clear();
        }
        if (res.client_alive && !res.has_matched_stop) {
            std::string tail;
            stop_filter.flush(tail);
            if (!tail.empty()) {
                emit_delta_text(/*is_reasoning=*/false, tail);
            }
        }
    }

    if (in_tool || saw_any_tool_open) {
        if (in_tool && !utf8_pending.empty()) {
            tool_parser.on_text(sanitize_utf8_for_json(utf8_pending), tool_events);
            utf8_pending.clear();
            if (res.client_alive) dispatch_tool_events();
            else tool_events.clear();
        }
        tool_parser.finish(tool_events);
        if (res.client_alive) dispatch_tool_events();
        else tool_events.clear();

        if (tool_parser.emitted_any_tool()) {
            res.tool_calls = tool_parser.completed_calls();
            if (res.stop_reason == StopReasonKind::Eos || stopped_by_disable_parallel ||
                (res.stop_reason == StopReasonKind::MaxTokens && tool_parser.all_valid())) {
                res.stop_reason = StopReasonKind::ToolCalls;
            }
        } else if (res.client_alive && res.stop_reason != StopReasonKind::Error) {
            // Malformed before any tool started: fall back cleanly to plain content.
            emit_delta_text(/*is_reasoning=*/false, tool_parser.raw_text());
        }
    }

    if (mistral_parser && !mistral_parser->calls().empty()) {
        for (const auto& call : mistral_parser->calls()) res.tool_calls.push_back({call.name, call.arguments_json});
        if (res.stop_reason == StopReasonKind::Eos ||
            (res.stop_reason == StopReasonKind::MaxTokens && mistral_parser->all_valid())) {
            res.stop_reason = StopReasonKind::ToolCalls;
        }
    }

    res.completion_tokens = static_cast<uint32_t>(params.trace ? params.trace->samples.size() : generated.size());
    res.decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    res.spec_rounds = engine.stats().spec_rounds - spec_rounds_before;
    res.spec_accepted = engine.stats().spec_accepted - spec_acc_before;

    // Opt-in rejection-trace flush (EXTENSA_SPEC_LOG_PATH): ONE compact JSONL line per request, joining
    // on params.req_id (the same chatcmpl-... id returned in the HTTP response). token_ids is the full
    // sequence (effective prompt + generated) that anchor_pos indexes into.
    if (core::SpecRejLog::enabled()) {
        const auto& full_prompt = expanded_ids.empty() ? prompt_ids : expanded_ids;
        std::vector<int32_t> token_ids;
        token_ids.reserve(full_prompt.size() + generated.size());
        token_ids.insert(token_ids.end(), full_prompt.begin(), full_prompt.end());
        token_ids.insert(token_ids.end(), generated.begin(), generated.end());
        core::SpecRejLog::flush_request(params.req_id, static_cast<uint32_t>(full_prompt.size()),
                                        params.sampling.temperature, token_ids);
    }

    // Prepare idle <think>/[THINK]-strip prefix compaction candidate when the model generated a non-empty
    // thinking block followed by visible output (and client history doesn't preserve thinking).
    const bool clean_finish =
        res.client_alive && !is_result_dirty(res) &&
        (res.stop_reason == StopReasonKind::Eos || res.stop_reason == StopReasonKind::ToolCalls ||
         res.stop_reason == StopReasonKind::MaxTokens || res.stop_reason == StopReasonKind::StopSequence);
    if (params.continuation_tracker != nullptr && clean_finish && params.images.empty()) {
        ConversationTurnSnapshot snap;
        snap.protocol = params.protocol;
        snap.messages = params.messages;
        snap.tools_canonical = params.chat_opts.tools;
        snap.effort = params.chat_opts.reasoning_effort;
        snap.tools_enabled = params.tools_enabled;
        snap.preserve_thinking = params.chat_opts.preserve_thinking;
        snap.pre_gen_pos = static_cast<uint32_t>(prompt_ids.size());
        snap.post_gen_pos = static_cast<uint32_t>(prompt_ids.size() + generated.size());
        snap.sys_prefix_hint = sys_prefix_hint;
        for (uint32_t b : priority_bounds) {
            if (b > 0u && b < snap.pre_gen_pos) snap.priority_ckpt_hints.push_back(b);
        }
        snap.prompt_tokens = prompt_ids;
        snap.generated_tokens = generated;
        snap.emitted_content = res.full_content;
        snap.emitted_reasoning = res.full_reasoning;
        snap.emitted_tool_calls = res.tool_calls;
        snap.hit_eos = hit_natural_eos;
        params.continuation_tracker->record_turn(std::move(snap));
    }

    const bool preserve_tool_loop = params.preserve_tool_thinking && !res.tool_calls.empty();
    const bool compact_format_ok =
        fmt.supports_idle_think_compact &&
        (tekken ? (think_start_id >= 0 && think_end_id >= 0 && !prompt_ids.empty() && !is_currently_thinking())
                : (think_start_id >= 0 && !prompt_ids.empty() && prompt_ids.back() == think_start_id && !in_think));
    const bool compact_effort_ok =
        tekken ? (tokenizer::normalize_reasoning_effort(params.chat_opts.reasoning_effort) != "off")
               : (tokenizer::qwen4_template_effort(params.chat_opts.reasoning_effort) != "off");
    if (compact_format_ok && idle_think_compact_enabled() && engine.supports_idle_compact() &&
        params.images.empty() && params.chat_opts.add_generation_prompt &&
        compact_effort_ok && clean_finish && saw_think_end && think_span_tokens > 0u &&
        !preserve_tool_loop &&
        (!trim_ws(res.full_content).empty() || !res.tool_calls.empty())) {
        bool client_preserves_thinking = false;
        if (params.chat_opts.preserve_thinking) {
            for (const auto& m : params.messages) {
                if (m.role == "assistant" && !trim_ws(m.reasoning_content).empty()) {
                    client_preserves_thinking = true;
                    break;
                }
            }
        }
        if (!client_preserves_thinking) {
            // Defer tool-arg parsing and suffix BPE encoding until after the HTTP response socket closes.
            PendingThinkCompact job;
            job.base_tokens = prompt_ids;
            job.raw_content = res.full_content;
            job.raw_tool_calls = res.tool_calls;
            job.think_tokens = think_span_tokens;
            res.pending_compact = std::move(job);
        }
    }

    const uint32_t new_pf_tokens =
        (res.prompt_tokens >= res.cached_tokens) ? (res.prompt_tokens - res.cached_tokens) : 0u;
    {
        RecentRequestRecord rec;
        rec.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
        rec.protocol = params.protocol;
        rec.prompt_toks = res.prompt_tokens;
        rec.cached_toks = res.cached_tokens;
        switch (res.continuation_kind) {
            case ContinuationKind::MsgContinue: rec.cache_mode = "msg-continue"; break;
            case ContinuationKind::TurnRewind: rec.cache_mode = "turn-rewind"; break;
            default: rec.cache_mode = (res.cached_tokens > 0u) ? "prefix-hit" : "cold"; break;
        }
        rec.gen_toks = res.completion_tokens;
        rec.ttft_ms = res.prefill_sec * 1000.0;
        rec.decode_tps = (res.decode_sec > 1e-6 && res.completion_tokens > 0u)
                             ? (static_cast<double>(res.completion_tokens) / res.decode_sec)
                             : 0.0;
        metrics.record_request(std::move(rec));
    }
    std::fprintf(stderr,
                 "[extensa-srv] req=%s prompt=%u/%uc (%.1f tok/s) gen=%u (%.2f tok/s%s) finish=%s\n",
                 params.req_id.c_str(), res.prompt_tokens, res.cached_tokens,
                 new_pf_tokens / std::max(res.prefill_sec, 1e-6),
                 res.completion_tokens, res.completion_tokens / std::max(res.decode_sec, 1e-6),
                 res.spec_rounds > 0
                     ? (std::string(", ") + (engine.spec_label ? engine.spec_label : "dflash2") + "=" +
                        std::to_string(1.0 + static_cast<double>(res.spec_accepted) / res.spec_rounds).substr(0, 4) +
                        "/r")
                           .c_str()
                     : "",
                 stop_reason_log_label(res.stop_reason));
}

void LingeringCloser::finish(socket_t fd) {
    compat::socket_shutdown_send(fd);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!stop_ && lingering_ < kMaxLingering) {
            ++lingering_;
            const auto now = Clock::now();
            incoming_.push_back({fd, now + kMaxTotal, now + kMaxSilence});
            cv_.notify_one();
            return;
        }
    }
    compat::close_socket(fd);
}

void LingeringCloser::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_one();
    if (thread_.joinable()) thread_.join();
}

// Drops what has arrived. Returns false once the connection can be closed.
bool LingeringCloser::drain(Lingering& conn, std::vector<char>& scrap, bool& busy) {
    for (int i = 0; i < 16; ++i) {
        const int ready = compat::socket_poll_read(conn.fd, 0);
        if (ready == 0) break;
        const compat::ssize_t n = ready < 0 ? -1 : compat::socket_recv(conn.fd, scrap.data(), scrap.size());
        if (n == 0) return false;
        if (n < 0) {
            const int serr = compat::socket_last_error();
            if (compat::socket_err_is_eintr(serr) || compat::socket_err_is_wouldblock(serr)) break;
            return false;
        }
        busy = true;
        conn.silent_end = Clock::now() + kMaxSilence;
    }
    const auto now = Clock::now();
    return now < conn.end && now < conn.silent_end;
}

void LingeringCloser::run() {
    std::vector<Lingering> conns;
    std::vector<char> scrap(65536);
    bool stopping = false;
    bool busy = false;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (conns.empty()) {
                cv_.wait(lk, [&] { return stop_ || !incoming_.empty(); });
            } else if (!busy) {
                cv_.wait_for(lk, kPollInterval, [&] { return !incoming_.empty() || (stop_ && !stopping); });
            }
            conns.insert(conns.end(), incoming_.begin(), incoming_.end());
            incoming_.clear();
            if (stop_ && !stopping) {
                stopping = true;
                const auto end = Clock::now() + kMaxAtStop;
                for (auto& conn : conns) conn.end = std::min(conn.end, end);
            }
            if (stop_ && conns.empty()) return;
        }
        busy = false;
        const size_t before = conns.size();
        for (size_t i = 0; i < conns.size();) {
            if (drain(conns[i], scrap, busy)) {
                ++i;
                continue;
            }
            compat::close_socket(conns[i].fd);
            conns[i] = conns.back();
            conns.pop_back();
        }
        if (conns.size() != before) {
            std::lock_guard<std::mutex> lk(mu_);
            lingering_ -= before - conns.size();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Loopback-only POST /internal/lora/swap helpers.

bool is_loopback_ipv4(uint32_t addr_host_order) noexcept {
    return (addr_host_order >> 24) == 127u;
}

bool is_loopback_ipv6(const uint8_t (&addr)[16]) noexcept {
    static constexpr uint8_t kLoopback[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    if (std::equal(std::begin(addr), std::end(addr), std::begin(kLoopback))) return true;
    // IPv4-mapped ::ffff:127.x.y.z
    for (int i = 0; i < 10; ++i) {
        if (addr[i] != 0) return false;
    }
    return addr[10] == 0xFF && addr[11] == 0xFF && addr[12] == 127u;
}

bool is_loopback_peer(socket_t fd) {
    sockaddr_storage peer{};
    socklen_t len = sizeof(peer);
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &len) != 0) return false;
    if (peer.ss_family == AF_INET) {
        const auto* in4 = reinterpret_cast<const sockaddr_in*>(&peer);
        return is_loopback_ipv4(ntohl(in4->sin_addr.s_addr));
    }
    if (peer.ss_family == AF_INET6) {
        const auto* in6 = reinterpret_cast<const sockaddr_in6*>(&peer);
        uint8_t bytes[16];
        std::memcpy(bytes, &in6->sin6_addr, sizeof(bytes));
        return is_loopback_ipv6(bytes);
    }
    return false;
}

bool parse_lora_swap_body(std::string_view body, LoraSwapRequest& out, std::string& err) {
    out = {};
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "invalid JSON body";
        return false;
    }
    const auto& root = parsed.value;
    const auto* dir = root.get("adapter_dir");
    if (!dir || !dir->is_string()) {
        err = "adapter_dir must be a string (\"\" restores the base weights)";
        return false;
    }
    out.adapter_dir = dir->as_string();
    if (const auto* sc = root.get("scale"); sc && !sc->is_null()) {
        const double v = sc->is_number() ? sc->as_f64(-1.0) : -1.0;
        if (!(v > 0.0) || !std::isfinite(v) || v > 1.0e6) {
            err = "scale must be a positive number";
            return false;
        }
        out.scale = static_cast<float>(v);
    }
    if (const auto* au = root.get("allow_unapplied"); au && !au->is_null()) {
        if (!au->is_bool()) {
            err = "allow_unapplied must be a boolean";
            return false;
        }
        out.allow_unapplied = au->as_bool();
    }
    return true;
}

std::string lora_swap_result_json(const LoraSwapResult& res) {
    char ms[64];
    std::snprintf(ms, sizeof(ms), "%.3f", res.elapsed_ms);
    char scale[64];
    std::snprintf(scale, sizeof(scale), "%.6g", static_cast<double>(res.effective_scale));
    return "{\"ok\":true,\"swapped_tensors\":" + std::to_string(res.swapped_tensors) +
           ",\"rank\":" + std::to_string(res.rank) + ",\"effective_scale\":" + scale + ",\"elapsed_ms\":" + ms +
           ",\"active_adapter_dir\":\"" + json_escape(res.active_adapter_dir) + "\"}";
}

// ---------------------------------------------------------------------------------------------
// Continuous batching for OpenAI chat completions.

uint32_t chat_batch_concurrency(const ServeEngine& engine, const ServerConfig& cfg) {
    if (!engine.supports_continuous_batch()) return 1u;
    BatchPolicy policy;
    policy.max_concurrency = cfg.max_concurrency;
    return std::max(1u, std::min(policy.effective_max_concurrency(), engine.max_concurrency()));
}

namespace {

bool is_chat_completions(const HttpRequest& req) {
    return req.method == "POST" && req.path == "/v1/chat/completions";
}

}  // namespace

bool chat_batch_wanted(const ServeEngine& engine, const ServerConfig& cfg, const HttpRequest& first,
                       BoundedQueue<ParsedWorkItem>& gpu_queue, bool batch_unavailable) {
    if (batch_unavailable || chat_batch_concurrency(engine, cfg) <= 1u) {
        return false;
    }
    // A lone short n = 1 request keeps the single-user path (speculation, prefix reuse): a waiting
    // peer, n > 1, or a multi-chunk long prompt (so arriving short turns preempt at chunk boundaries
    // instead of waiting behind a full monolithic prefill) starts a batch session.
    if (gpu_queue.front_matches([](const ParsedWorkItem& it) { return !it.serial_only && is_chat_completions(it.req); })) {
        return true;
    }
    const uint32_t chunk_cap = cfg.prefill_chunk_tokens ? cfg.prefill_chunk_tokens : kDefaultPrefillChunkTokens;
    if (first.body.size() >= static_cast<size_t>(chunk_cap) * 8u &&
        engine.max_concurrency() > kMaxBatchConcurrencyHybrid) {
        // Only auto-batch a lone long prompt on all-VRAM GPUs when resident VRAM KV can hold it
        // (verified against exact prompt+gen token count in ChatBatchSession::add before stepping);
        // very long NVMe-spilled contexts stay on the serial path.
        const ServeEngineStats st = engine.get_stats_fn ? engine.get_stats_fn(engine.ctx) : ServeEngineStats{};
        if (!st.kv_vram_cap_pages.has_value() || *st.kv_vram_cap_pages > 0u) {
            return true;
        }
    }
    const auto parsed = json::parse(first.body);
    const auto* n = parsed.ok && parsed.value.is_object() ? parsed.value.get("n") : nullptr;
    return n && n->is_int() && n->as_i64(1) > 1;
}

namespace {

using BatchClock = std::chrono::steady_clock;

struct BatchChoice {
    uint32_t sched_id{0};
    SamplingParams sampling{};
    bool in_think{false};
    bool opened{false};
    bool done{false};
    std::string finish_reason;
    std::string utf8;  // bytes of a token piece that do not yet form whole characters
    StopSequenceFilter stop;
    std::string content;
    std::string reasoning;
    uint32_t completion_tokens{0};
    uint32_t reasoning_tokens{0};
    std::vector<std::pair<int32_t, double>> samples;
    std::vector<std::vector<std::pair<int32_t, double>>> top;
};

struct BatchJob {
    InferenceSocket fd{};
    std::unique_ptr<ChatRequest> req;
    std::vector<int32_t> prompt;
    std::vector<BatchChoice> choices;  // sized once: schedulers hold &choices[i].sampling
    bool want_logprobs{false};
    uint32_t top_k{0};
    bool closed{false};
    BatchClock::time_point t0{};
    double ttft_ms{-1.0};
};

struct BatchOwner {
    BatchJob* job{nullptr};
    uint32_t choice{0};
};

class ChatBatchSession {
public:
    ChatBatchSession(ServeEngine& engine, const ChatBatchContext& ctx, std::deque<ParsedWorkItem>& deferred)
        : engine_(engine), ctx_(ctx), deferred_(deferred), tok_(ctx.tok), cfg_(ctx.cfg) {
        BatchPolicy policy;
        policy.max_concurrency = chat_batch_concurrency(engine, cfg_);
        policy.prefill_chunk_cap = cfg_.prefill_chunk_tokens ? cfg_.prefill_chunk_tokens : kDefaultPrefillChunkTokens;
        policy.token_budget = std::max(policy.token_budget, policy.prefill_chunk_cap + policy.max_concurrency);
        // Hybrid engines report the 8 GB cap; their expert cache pays for each extra sequence.
        policy.is_hybrid_gpu = engine.max_concurrency() <= kMaxBatchConcurrencyHybrid;
        sched_.set_policy(policy);

        ops_.acquire_slot = [this](uint32_t& slot, std::string& err) { return engine_.batch_acquire_slot(slot, err); };
        if (engine.supports_batch_fork()) {
            ops_.fork_slots = [this](uint32_t src, uint32_t count, std::vector<uint32_t>& out, std::string& err) {
                return engine_.batch_fork(src, count, out, err);
            };
        }
        ops_.release_slot = [this](uint32_t slot, std::string& err) { return engine_.batch_release_slot(slot, err); };

        const auto& fmt = tok_.chat_format();
        think_open_ = fmt.think_open_id;
        think_close_ = fmt.think_close_id;
        eos_ = tok_.eos_token_id();
        eot_ = tok_.eot_token_id();
    }

    void add(ParsedWorkItem item) {
        InferenceSocket fd{item.fd, false, false, false};
        if (is_client_disconnected(fd)) {
            compat::close_socket(fd);
            return;
        }
        compat::set_socket_timeout_ms(fd, SO_SNDTIMEO, 30000);
        auto req = parse_chat_request(fd, item.req.body, engine_, tok_, cfg_, ctx_.tracker);
        if (!req) {
            ctx_.closer.finish(fd);
            return;
        }
        if (!chat_request_batch_eligible(*req, tok_)) {
            // Tools, images and constrained decoding stay on the serial path, after this batch.
            item.serial_only = true;
            deferred_.push_back(std::move(item));
            return;
        }
        auto job = std::make_unique<BatchJob>();
        job->fd = fd;
        job->t0 = BatchClock::now();
        GenerationParams& gen = req->gen;
        job->prompt = tok_.encode_chat(gen.messages, gen.chat_opts);
        const uint32_t max_ctx = engine_.max_ctx();
        if (job->prompt.empty() || job->prompt.size() >= max_ctx) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "prompt empty or exceeds context length", cfg_.cors_origin);
            ctx_.closer.finish(fd);
            return;
        }
        const uint32_t max_new_toks =
            std::min<uint32_t>(gen.max_tokens, max_ctx - static_cast<uint32_t>(job->prompt.size()));
        // Keep requests whose prompt + completion could exceed resident KV (and risk NVMe spill)
        // on the serial NVMe-spill-capable path; batch_step requires resident KV pages. Checked
        // unconditionally before admission regardless of queue occupancy or prompt length.
        {
            const ServeEngineStats st = engine_.get_stats_fn ? engine_.get_stats_fn(engine_.ctx) : ServeEngineStats{};
            if (st.kv_vram_cap_pages.has_value()) {
                const uint64_t page_toks = st.kv_page_tokens.value_or(1024u);
                uint64_t resident_pages = *st.kv_vram_cap_pages;
                if (engine_.max_concurrency() <= kMaxBatchConcurrencyHybrid) {
                    // Hybrid GPUs keep a small VRAM KV cap and spill overflow to pinned host RAM
                    // before NVMe (which triggers near <= 4 GiB available RAM); allow pinned-RAM
                    // pages above a conservative 6 GiB headroom at 16 MiB/page.
                    const uint64_t avail = query_host_mem_info().available_bytes;
                    constexpr uint64_t kSafeHostHeadroom = 6ull << 30;
                    constexpr uint64_t kConservativeKvPageBytes = 16ull << 20;
                    if (avail > kSafeHostHeadroom) {
                        resident_pages += (avail - kSafeHostHeadroom) / kConservativeKvPageBytes;
                    }
                }
                const uint64_t resident_kv_toks = resident_pages * page_toks;
                if (static_cast<uint64_t>(job->prompt.size()) + max_new_toks > resident_kv_toks) {
                    item.serial_only = true;
                    deferred_.push_back(std::move(item));
                    return;
                }
            }
        }
        if (req->stream) {
            if (!send_str(fd, sse_response_headers(cfg_.cors_origin))) {
                compat::close_socket(fd);
                return;
            }
            job->fd.sse_open = true;
        }
        job->want_logprobs = req->trace.has_value();
        job->top_k = req->trace ? req->trace->top_k : 0u;
        const bool thinking_off = tokenizer::normalize_reasoning_effort(gen.chat_opts.reasoning_effort) == "off";
        job->choices.resize(req->n);
        for (uint32_t i = 0; i < req->n; ++i) {
            auto& c = job->choices[i];
            c.sampling = gen.sampling;
            c.sampling.seed = gen.sampling.seed + i;  // the serial path's per-choice seeds
            c.in_think = !thinking_off && think_open_ >= 0;  // the Qwen4 prompt opens <think>
            c.stop = StopSequenceFilter(gen.stop_sequences);
        }

        ScheduledRequest sr;
        sr.prompt_tokens = job->prompt;
        sr.max_new_tokens = max_new_toks;
        sr.priority_short = job->prompt.size() <= sched_.policy().prefill_chunk_cap;
        sr.want_logprobs = job->want_logprobs;
        sr.top_logprobs_k = job->top_k;
        sr.sampling_handle = &job->choices[0].sampling;
        job->req = std::move(req);
        const auto ids = sched_.enqueue_group(std::move(sr), job->req->n);
        for (uint32_t i = 0; i < ids.size(); ++i) {
            job->choices[i].sched_id = ids[i];
            sched_.find_mut(ids[i])->sampling_handle = &job->choices[i].sampling;
            owners_[ids[i]] = BatchOwner{job.get(), i};
        }
        jobs_.push_back(std::move(job));
    }

    // Returns false when a step failed; the engine state is then untrusted.
    bool run() {
        bool ok = true;
        bool stepped = false;
        while (true) {
            intake();
            if (sched_.empty()) break;
            if (server_stop_requested()) {
                fail_all("server shutting down");
                break;
            }
            drop_disconnected();
            std::string err;
            if (!sched_.admit_and_fork(ops_, engine_.active_expert_slots(), err)) {
                if (!stepped && sched_.active_count() == 0) {
                    // The engine cannot batch at all: serve everything serially from now on.
                    std::fprintf(stderr, "[extensa-srv] continuous batching unavailable (%s); serving serially\n",
                                 err.c_str());
                    ctx_.batch_unavailable = true;
                    fall_back_to_serial();
                    break;
                }
                fail_all("batch admission failed: " + err);
                ok = false;
                break;
            }
            const SchedulerStepPlan plan = sched_.build_next_step();
            if (plan.batch.empty()) {
                if (sched_.empty()) break;
                fail_all("batch scheduler stalled");
                ok = false;
                break;
            }
            BatchStepOutput out;
            for (const uint32_t id : plan.req_ids) {
                const auto& owner = owners_.at(id);
                out.want_logprobs = out.want_logprobs || owner.job->want_logprobs;
                out.top_logprobs_k = std::max(out.top_logprobs_k, owner.job->top_k);
            }
            stepped = true;
            stepped_any_ = true;
            if (!engine_.batch_step(plan.batch, out, err) ||
                !sched_.commit_step(plan, out, ops_, eos_, eot_, err)) {
                fail_all(err.empty() ? "batch step failed" : err);
                ok = false;
                break;
            }
            for (size_t i = 0; i < plan.batch.slots.size(); ++i) {
                if (!plan.batch.slots[i].compute_logits) continue;
                const uint32_t id = plan.req_ids[i];
                const auto& owner = owners_.at(id);
                const double lp = i < out.sampled_logprobs.size() ? out.sampled_logprobs[i] : 0.0;
                const auto* top = i < out.top_logprobs.size() ? &out.top_logprobs[i] : nullptr;
                on_token(*owner.job, owner.choice, out.sampled_tokens[i], lp, top);
            }
            finish_jobs();
            if (!release_err_.empty()) {
                // The engine still owns a slot it would not give back: stop batching on it. The
                // caller resets the engine (out_engine_dirty) before anything else runs on it.
                fail_all("batch slot release failed: " + release_err_);
                ok = false;
                break;
            }
        }
        if (release_err_.empty()) finish_jobs();
        run_serial_fallbacks();
        return ok && release_err_.empty();
    }

    bool stepped_any() const noexcept { return stepped_any_; }

private:
    void intake() {
        ParsedWorkItem item;
        while (deferred_.empty() && ctx_.gpu_queue.try_pop(item)) {
            if (!item.serial_only && is_chat_completions(item.req)) {
                add(std::move(item));
            } else {
                deferred_.push_back(std::move(item));
            }
            item = ParsedWorkItem{};
        }
    }

    bool send_chunk(BatchJob& job, const std::string& payload) {
        if (job.closed) return false;
        if (send_sse_chunk(job.fd, payload)) return true;
        abandon(job);
        return false;
    }

    // Client gone: free its slots and drop the socket.
    void abandon(BatchJob& job) {
        if (job.closed) return;
        for (auto& c : job.choices) {
            if (!c.done) (void) sched_.cancel(c.sched_id);
            c.done = true;
        }
        compat::close_socket(job.fd);
        job.closed = true;
    }

    void drop_disconnected() {
        for (auto& job : jobs_) {
            if (!job->closed && is_client_disconnected(job->fd)) abandon(*job);
        }
    }

    void emit_text(BatchJob& job, BatchChoice& c, uint32_t index, bool reasoning, std::string_view text) {
        if (text.empty()) return;
        (reasoning ? c.reasoning : c.content).append(text);
        if (!job.req->stream) return;
        const std::string delta = std::string("{\"") + (reasoning ? "reasoning_content" : "content") + "\":\"" +
                                  json_escape(text) + "\"}";
        (void) send_chunk(job, chat_chunk_json(*job.req, cfg_, index, delta));
    }

    // Pushes content through the stop filter. Returns true when a stop sequence matched.
    bool emit_content(BatchJob& job, BatchChoice& c, uint32_t index, std::string_view text) {
        std::string safe;
        const bool matched = c.stop.push(text, safe);
        emit_text(job, c, index, false, safe);
        return matched;
    }

    void flush_utf8(BatchJob& job, BatchChoice& c, uint32_t index, bool end) {
        std::string text = drain_valid_utf8(c.utf8);
        if (end && !c.utf8.empty()) {
            text += sanitize_utf8_for_json(c.utf8);
            c.utf8.clear();
        }
        if (text.empty()) return;
        if (c.in_think) {
            emit_text(job, c, index, true, text);
        } else if (emit_content(job, c, index, text)) {
            (void) sched_.finish(c.sched_id);
            close_choice(job, c, index, "stop", /*stop_matched=*/true);
        }
    }

    void close_choice(BatchJob& job, BatchChoice& c, uint32_t index, std::string_view reason, bool stop_matched) {
        if (c.done) return;
        if (!stop_matched) {
            std::string rest;
            c.stop.flush(rest);
            emit_text(job, c, index, false, rest);
        }
        c.done = true;
        c.finish_reason = std::string(reason);
        if (job.req->stream && job.req->n > 1) {
            (void) send_chunk(job, chat_chunk_json(*job.req, cfg_, index, "{}", c.finish_reason));
        }
    }

    void on_token(BatchJob& job, uint32_t index, int32_t tok, double lp,
                  const std::vector<std::pair<int32_t, float>>* top) {
        auto& c = job.choices[index];
        if (job.closed || c.done) return;
        if (!c.opened) {
            c.opened = true;
            if (job.ttft_ms < 0) {
                job.ttft_ms = std::chrono::duration<double, std::milli>(BatchClock::now() - job.t0).count();
            }
            if (job.req->stream) {
                if (!send_chunk(job, chat_chunk_json(*job.req, cfg_, index, "{\"role\":\"assistant\"}"))) return;
            }
        }
        if (job.want_logprobs) {
            c.samples.emplace_back(tok, lp);
            auto& row = c.top.emplace_back();
            if (top) {
                const size_t k = std::min<size_t>(top->size(), job.top_k);
                row.reserve(k);
                for (size_t j = 0; j < k; ++j) row.emplace_back((*top)[j].first, static_cast<double>((*top)[j].second));
            }
        }
        const auto* r = sched_.find(c.sched_id);
        const bool out_of_budget = r && r->state == ScheduledReqState::Finished;
        if (tok == eos_ || tok == eot_) {
            flush_utf8(job, c, index, true);
            close_choice(job, c, index, "stop", false);
            return;
        }
        c.completion_tokens += 1;
        if (tok == think_close_ && c.in_think) {
            flush_utf8(job, c, index, true);
            c.reasoning_tokens += 1;
            c.in_think = false;
        } else if (tok == think_open_ && think_open_ >= 0) {
            flush_utf8(job, c, index, true);
            c.in_think = true;
        } else {
            if (c.in_think) c.reasoning_tokens += 1;
            c.utf8 += tok_.decode_token(tok);
            flush_utf8(job, c, index, false);
        }
        if (out_of_budget && !c.done) {
            flush_utf8(job, c, index, true);
            close_choice(job, c, index, "length", false);
        }
    }

    void finish_jobs() {
        for (auto& job : jobs_) {
            if (job->closed) continue;
            const bool all_done = std::all_of(job->choices.begin(), job->choices.end(),
                                              [](const BatchChoice& c) { return c.done; });
            if (!all_done) continue;
            respond(*job);
        }
        for (auto& job : jobs_) {
            if (!job->closed) continue;
            for (const auto& c : job->choices) {
                const auto* r = sched_.find(c.sched_id);
                if (r && (r->state == ScheduledReqState::Queued || r->state == ScheduledReqState::Prefilling ||
                          r->state == ScheduledReqState::Decoding)) {
                    (void) sched_.cancel(c.sched_id);
                }
            }
        }
        // Forget requests whose slots are released; a failed release keeps its request tracked.
        release_slots();
        std::erase_if(jobs_, [&](const std::unique_ptr<BatchJob>& job) {
            if (!job->closed) return false;
            bool forgotten = true;
            for (const auto& c : job->choices) {
                if (sched_.forget(c.sched_id)) {
                    owners_.erase(c.sched_id);
                } else if (sched_.find(c.sched_id) != nullptr) {
                    forgotten = false;
                }
            }
            return forgotten;
        });
    }

    void respond(BatchJob& job) {
        const ChatRequest& req = *job.req;
        uint32_t completion = 0, reasoning = 0;
        for (const auto& c : job.choices) {
            completion += job.want_logprobs ? static_cast<uint32_t>(c.samples.size()) : c.completion_tokens;
            reasoning += c.reasoning_tokens;
        }
        const auto prompt_tokens = static_cast<uint32_t>(job.prompt.size());
        const std::string usage = chat_usage_json(prompt_tokens, completion, reasoning, 0u);
        if (req.stream) {
            const std::string head = "{\"id\":\"" + req.req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                     std::to_string(req.created) + ",\"model\":\"" + json_escape(cfg_.model_id) +
                                     "\",\"system_fingerprint\":\"seed-" + std::to_string(req.seed_used) + "\"";
            std::string last;
            if (req.n == 1) {
                last = head + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                       job.choices[0].finish_reason + "\"}]";
                if (req.include_stream_usage) last += ",\"usage\":" + usage;
                last += "}";
            } else if (req.include_stream_usage) {
                last = head + ",\"choices\":[],\"usage\":" + usage + "}";
            }
            if ((last.empty() || send_chunk(job, last)) && !job.closed) send_sse_done(job.fd);
        } else {
            std::vector<ChatChoiceOut> outs(job.choices.size());
            for (uint32_t i = 0; i < job.choices.size(); ++i) {
                auto& c = job.choices[i];
                outs[i].index = i;
                outs[i].content = std::move(c.content);
                outs[i].reasoning = std::move(c.reasoning);
                outs[i].finish_reason = c.finish_reason;
                if (job.want_logprobs) {
                    outs[i].samples = &c.samples;
                    outs[i].top = &c.top;
                }
            }
            send_json_response(job.fd, 200, "OK", chat_completion_json(req, cfg_, tok_, outs, usage, nullptr),
                               cfg_.cors_origin);
        }
        const double total_ms = std::chrono::duration<double, std::milli>(BatchClock::now() - job.t0).count();
        RecentRequestRecord rec;
        rec.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
        rec.protocol = "openai-batch";
        rec.prompt_toks = prompt_tokens;
        rec.cache_mode = "batch";
        rec.gen_toks = completion;
        rec.ttft_ms = std::max(0.0, job.ttft_ms);
        const double decode_ms = total_ms - rec.ttft_ms;
        rec.decode_tps = decode_ms > 1e-3 && completion ? completion / (decode_ms / 1000.0) : 0.0;
        ctx_.metrics.record_request(rec);
        std::fprintf(stderr, "[extensa-srv] req=%s batch n=%u prompt=%u gen=%u ttft=%.1f ms total=%.1f ms\n",
                     req.req_id.c_str(), req.n, prompt_tokens, completion, rec.ttft_ms, total_ms);
        if (!job.closed) {
            ctx_.closer.finish(job.fd);
            job.closed = true;
        }
    }

    void fail_job(BatchJob& job, const std::string& msg) {
        if (job.closed) return;
        for (auto& c : job.choices) {
            if (!c.done) (void) sched_.cancel(c.sched_id);
            c.done = true;
        }
        if (job.fd.sse_open) {
            const std::string chunk =
                "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"server_error\"}}";
            if (send_sse_chunk(job.fd, chunk)) send_sse_done(job.fd);
        } else {
            send_error_response(job.fd, false, 500, "Internal Server Error", "server_error", msg, cfg_.cors_origin);
        }
        ctx_.closer.finish(job.fd);
        job.closed = true;
    }

    void fail_all(const std::string& msg) {
        std::fprintf(stderr, "[extensa-srv] batch session error: %s\n", msg.c_str());
        for (auto& job : jobs_) fail_job(*job, msg);
        release_slots();
    }

    // One release attempt per call; the first failure is kept so run() stops instead of retrying.
    void release_slots() {
        std::string err;
        if (sched_.release_finished(ops_, err)) return;
        if (release_err_.empty()) {
            release_err_ = err.empty() ? "slot release failed" : err;
            std::fprintf(stderr, "[extensa-srv] batch slot release failed: %s\n", release_err_.c_str());
        }
    }

    // Nothing was admitted yet: hand every request to the single-user path unchanged.
    void fall_back_to_serial() {
        for (auto& job : jobs_) {
            if (job->closed) continue;
            for (const auto& c : job->choices) (void) sched_.cancel(c.sched_id);
            serial_.push_back(std::move(job));
        }
        jobs_.clear();
        owners_.clear();
    }

    void run_serial_fallbacks() {
        for (auto& job : serial_) {
            run_chat_request_serial(job->fd, *job->req, engine_, tok_, cfg_, serial_dirty_, ctx_.metrics,
                                    serial_pending_);
            ctx_.closer.finish(job->fd);
        }
        serial_.clear();
    }

public:
    bool serial_dirty_{false};
    std::optional<PendingThinkCompact> serial_pending_;

private:
    ServeEngine& engine_;
    const ChatBatchContext& ctx_;
    std::deque<ParsedWorkItem>& deferred_;
    const tokenizer::TiktokenTokenizer& tok_;
    const ServerConfig& cfg_;
    BatchScheduler sched_;
    BatchScheduler::SlotOps ops_;
    std::vector<std::unique_ptr<BatchJob>> jobs_;
    std::vector<std::unique_ptr<BatchJob>> serial_;
    std::unordered_map<uint32_t, BatchOwner> owners_;
    int32_t think_open_{-1};
    int32_t think_close_{-1};
    int32_t eos_{-1};
    int32_t eot_{-1};
    bool stepped_any_{false};
    std::string release_err_;  // first slot release failure; ends the session and dirties the engine
};

}  // namespace

void run_chat_batch_session(ParsedWorkItem first, ServeEngine& engine, const ChatBatchContext& ctx,
                            std::deque<ParsedWorkItem>& deferred, bool& out_engine_dirty,
                            std::optional<PendingThinkCompact>& out_pending_compact) {
    ChatBatchSession session(engine, ctx, deferred);
    session.add(std::move(first));
    const bool ok = session.run();
    // Batch slots share the engine with the single-user resident state. Reset it before the next
    // serial request rather than trust the live prefix; radix checkpoints survive the reset.
    if (!ok || session.stepped_any()) out_engine_dirty = true;
    if (session.serial_dirty_) out_engine_dirty = true;
    if (session.serial_pending_ && !out_engine_dirty) out_pending_compact = std::move(session.serial_pending_);
    ctx.metrics.publish();
}

bool run_gpu_worker_loop(const ServerHooks& hooks,
                         const tokenizer::TiktokenTokenizer& tokenizer,
                         const ServerConfig& cfg,
                         BoundedQueue<ParsedWorkItem>& gpu_queue,
                         Metrics& metrics,
                         ServerPowerStateMachine& power_state,
                         LingeringCloser& closer,
                         void (*on_stopping)()) {
    using Clock = std::chrono::steady_clock;
    auto last_activity = Clock::now();
    auto last_sleep_attempt = Clock::time_point::min();
    bool engine_dirty = false;
    std::optional<PendingThinkCompact> pending_compact;
    TurnContinuationTracker turn_tracker;
    bool idle_work = bool(hooks.idle_step);
    // Work a batch session popped but could not serve; it runs before anything newer.
    std::deque<ParsedWorkItem> deferred;
    bool batch_unavailable = false;
    bool lora_mixed_weights = false;

    // Both sleep_now and the caller after return flush the live prefix. Reset
    // invalid history first, leaving completed radix checkpoints available.
    auto prepare_teardown = [&]() {
        pending_compact.reset();
        turn_tracker.clear();
        if (!engine_dirty || (hooks.is_awake && !hooks.is_awake())) return true;
        auto* eng = hooks.peek_engine ? hooks.peek_engine() : nullptr;
        if (!eng) return true;
        std::string reset_err;
        if (!eng->reset_fn || !eng->reset(reset_err)) {
            std::fprintf(stderr, "[extensa-srv] dirty engine reset before teardown failed: %s\n",
                         reset_err.c_str());
            return false;
        }
        engine_dirty = false;
        return true;
    };

    // Releases the engine until the next request. Returns whether it did.
    auto fall_asleep = [&]() {
        const bool asleep = prepare_teardown() && hooks.sleep_now();
        metrics.hit_ratio = -1;
        metrics.stats = {};
        metrics.previous_evictions = 0;
        metrics.publish(/*sleep_failed=*/!asleep);
        engine_dirty = !asleep;
        if (asleep) lora_mixed_weights = false;
        power_state.transition(asleep ? ServerPowerState::Sleeping : ServerPowerState::SleepFailed);
        last_sleep_attempt = asleep ? Clock::time_point::min() : Clock::now();
        if (!asleep) {
            std::fprintf(stderr,
                         "[extensa-srv] idle-sleep teardown failed; engine remains dirty and not sleeping\n");
        }
        return asleep;
    };

    while (!server_stop_requested()) {
        // Run pending idle <think>-strip compaction immediately after the prior response socket
        // closes, as long as no new GPU request is queued. Preempts cleanly on incoming traffic.
        if (pending_compact.has_value()) {
            auto job = std::move(*pending_compact);
            pending_compact.reset();
            if (!engine_dirty && gpu_queue.empty_approx() && !server_stop_requested()) {
                ServeEngine* eng = hooks.peek_engine ? hooks.peek_engine() : nullptr;
                if (eng && eng->valid() && eng->is_cuda_healthy() && eng->supports_idle_compact()) {
                    tokenizer::ChatMessage assistant_msg;
                    assistant_msg.role = "assistant";
                    assistant_msg.content = std::move(job.raw_content);
                    bool tools_ok = true;
                    assistant_msg.tool_calls.reserve(job.raw_tool_calls.size());
                    for (const auto& tc : job.raw_tool_calls) {
                        tokenizer::ToolCall call;
                        call.name = tc.name;
                        call.raw_arguments = tc.arguments_json;
                        if (!is_tekken(tokenizer) && !tool_call_prompt_args(tc.arguments_json, call.args)) {
                            tools_ok = false;
                            break;
                        }
                        assistant_msg.tool_calls.push_back(std::move(call));
                    }
                    std::vector<int32_t> suffix_ids;
                    if (tools_ok) {
                        suffix_ids = is_tekken(tokenizer)
                                         ? encode_tekken_stripped_assistant_suffix(tokenizer, assistant_msg)
                                         : tokenizer.encode_qwen4_stripped_assistant_suffix(assistant_msg);
                    }
                    if (!suffix_ids.empty() &&
                        job.base_tokens.size() < eng->max_ctx() &&
                        suffix_ids.size() < eng->max_ctx() - job.base_tokens.size() &&
                        gpu_queue.empty_approx() && !server_stop_requested()) {
                        CancelCheck compact_cancel{
                            [](void* p) -> bool {
                                if (server_stop_requested()) return true;
                                const auto* q = static_cast<const BoundedQueue<ParsedWorkItem>*>(p);
                                return !q->empty_approx();
                            },
                            &gpu_queue,
                        };
                        const auto tc0 = Clock::now();
                        bool compact_dirty = false;
                        std::string cerr;
                        const CompactPrefixStatus cst =
                            eng->compact_prefix(job.base_tokens, suffix_ids, compact_cancel, compact_dirty, cerr);
                        if (compact_dirty) engine_dirty = true;
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        if (cst == CompactPrefixStatus::Compacted) {
                            turn_tracker.on_idle_compacted(job.base_tokens, suffix_ids);
                            metrics.publish();
                            std::fprintf(stderr,
                                         "[extensa-srv] idle-compact: base=%zu +suffix=%zu (dropped %u think tok) in %.1f ms\n",
                                         job.base_tokens.size(), suffix_ids.size(), job.think_tokens, ms);
                        } else if (cst == CompactPrefixStatus::Preempted) {
                            std::fprintf(stderr,
                                         "[extensa-srv] idle-compact: preempted by incoming request after %.1f ms\n", ms);
                        } else if (cst == CompactPrefixStatus::Error) {
                            std::fprintf(stderr, "[extensa-srv] idle-compact warning: %s\n", cerr.c_str());
                        }
                    }
                }
            }
        }

        const uint64_t idle_sleep_ms = cfg.idle_sleep_ms_override > 0
                                           ? static_cast<uint64_t>(cfg.idle_sleep_ms_override)
                                           : static_cast<uint64_t>(cfg.idle_sleep_sec) * 1000ull;
        const bool idle_sleep_on = idle_sleep_ms > 0;
        const int pop_timeout_ms = (idle_sleep_on && idle_sleep_ms < 500ull)
                                       ? static_cast<int>(std::max<uint64_t>(10ull, idle_sleep_ms / 4ull))
                                       : 500;
        ParsedWorkItem item;
        auto pop_st = BoundedQueue<ParsedWorkItem>::PopStatus::Ok;
        if (!deferred.empty()) {
            item = std::move(deferred.front());
            deferred.pop_front();
        } else {
            pop_st = gpu_queue.pop_wait(item, idle_work ? 0 : pop_timeout_ms, &server_stop_flag());
        }
        if (pop_st == BoundedQueue<ParsedWorkItem>::PopStatus::Timeout) {
            if (hooks.idle_maintenance) hooks.idle_maintenance();
            idle_work = hooks.idle_step && hooks.idle_step();
            const bool retry_failed = power_state.is_sleep_failed();
            // Without idle sleep (e.g. --lazy-start alone) a failed wake's unconfirmed teardown is
            // still retried, every kTeardownRetrySec, so partial GPU state is not held indefinitely.
            constexpr uint32_t kTeardownRetrySec = 30;
            const bool awake_now = hooks.is_awake && hooks.is_awake();
            const uint64_t retry_ms =
                idle_sleep_on ? idle_sleep_ms : static_cast<uint64_t>(kTeardownRetrySec) * 1000ull;
            if (hooks.is_awake && hooks.sleep_now &&
                (idle_sleep_on ? (awake_now || retry_failed) : (retry_failed && !awake_now))) {
                const auto now = Clock::now();
                const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_activity).count();
                const bool retry_due =
                    !retry_failed ||
                    last_sleep_attempt == Clock::time_point::min() ||
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sleep_attempt).count() >=
                        static_cast<int64_t>(retry_ms);
                if ((!idle_sleep_on || idle_ms >= static_cast<int64_t>(idle_sleep_ms)) && retry_due) fall_asleep();
            }
            continue;
        }
        if (pop_st == BoundedQueue<ParsedWorkItem>::PopStatus::Closed) break;

        const HttpRequest& req = item.req;
        const auto route = gemini_route(req);
        InferenceSocket cfd{item.fd, false, req.path == "/v1/responses",
                            route == GeminiRoute::Generate || route == GeminiRoute::Stream};
        const bool is_anthropic_path = (req.path == "/v1/messages");

        if (is_client_disconnected(cfd)) {
            compat::close_socket(cfd);
            continue;
        }

        compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 30000);

        // POST /v1/cache/flush: flush dirty Radix leaves to NVMe v3 disk cache.
        if (req.method == "POST" && req.path == "/v1/cache/flush") {
            const auto t0 = Clock::now();
            uint32_t flushed = 0u;
            std::string ferr;
            bool ok = true;
            if (hooks.flush_cache) {
                ok = hooks.flush_cache(flushed, ferr);
            }
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            metrics.publish();
            if (!ok) {
                send_error_response(cfd, false, 500, "Internal Server Error", "server_error",
                                    ferr.empty() ? "cache flush failed" : ferr, cfg.cors_origin);
            } else {
                char buf[128];
                std::snprintf(buf, sizeof(buf),
                              "{\"ok\":true,\"flushed_checkpoints\":%u,\"elapsed_ms\":%.2f}",
                              flushed, elapsed_ms);
                send_json_response(cfd, 200, "OK", buf, cfg.cors_origin);
            }
            closer.finish(cfd);
            continue;
        }

        // POST /v1/cache/clear: clear Radix RAM cache (and optionally disk cache via {"disk": true}).
        if (req.method == "POST" && req.path == "/v1/cache/clear") {
            bool clear_disk = false;
            if (!req.body.empty()) {
                const auto parsed = json::parse(req.body);
                if (!parsed.ok || !parsed.value.is_object()) {
                    send_error_response(cfd, false, 400, "Bad Request", "invalid_request_error",
                                        "invalid JSON body for /v1/cache/clear", cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }
                if (const auto* dv = parsed.value.get("disk"); dv && !dv->is_null()) {
                    if (!dv->is_bool()) {
                        send_error_response(cfd, false, 400, "Bad Request", "invalid_request_error",
                                            "'disk' must be a boolean", cfg.cors_origin, "disk");
                        closer.finish(cfd);
                        continue;
                    }
                    clear_disk = dv->as_bool();
                }
            }
            if (!hooks.clear_cache) {
                send_error_response(cfd, false, 501, "Not Implemented", "not_implemented_error",
                                    "cache clear is not supported for this backend", cfg.cors_origin);
                closer.finish(cfd);
                continue;
            }
            turn_tracker.clear();
            pending_compact.reset();
            std::string cerr;
            const bool ok = hooks.clear_cache(clear_disk, cerr);
            if (!ok) {
                engine_dirty = true;
            }
            metrics.publish();
            if (!ok) {
                send_error_response(cfd, false, 500, "Internal Server Error", "server_error",
                                    cerr.empty() ? "cache clear failed" : cerr, cfg.cors_origin);
            } else {
                send_json_response(cfd, 200, "OK",
                                   std::string("{\"ok\":true,\"cleared\":true,\"disk\":") +
                                       (clear_disk ? "true}" : "false}"),
                                   cfg.cors_origin);
            }
            closer.finish(cfd);
            continue;
        }

        // POST /internal/lora/swap: loopback-only (checked on the reader thread) zero-restart adapter swap.
        // It runs here, between requests, so it never races a prefill, decode or batch step.
        if (req.method == "POST" && req.path == "/internal/lora/swap") {
            LoraSwapRequest swap;
            LoraSwapResult swapped;
            std::string serr;
            if (!hooks.hotswap_lora) {
                send_error_response(cfd, false, 501, "Not Implemented", "not_implemented_error",
                                    "LoRA hot-swap is off; start serve with --lora-hotswap", cfg.cors_origin);
            } else if (!parse_lora_swap_body(req.body, swap, serr)) {
                send_error_response(cfd, false, 400, "Bad Request", "invalid_request_error", serr, cfg.cors_origin);
            } else if (hooks.is_awake && !hooks.is_awake()) {
                send_error_response(cfd, false, 409, "Conflict", "invalid_request_error",
                                    "engine is asleep; the swap rewrites loaded weights, so wake it with a request first",
                                    cfg.cors_origin);
            } else {
                last_activity = Clock::now();
                const bool ok = hooks.hotswap_lora(swap, swapped, serr);
                // Cached prefixes and the live turn were computed with the previous weights.
                turn_tracker.clear();
                pending_compact.reset();
                metrics.publish();
                if (ok) {
                    lora_mixed_weights = false;
                    std::fprintf(stderr, "[extensa-srv] LoRA hot-swap: adapter=%s tensors=%u rank=%u in %.2f ms\n",
                                 swapped.active_adapter_dir.empty() ? "(base)" : swapped.active_adapter_dir.c_str(),
                                 swapped.swapped_tensors, swapped.rank, swapped.elapsed_ms);
                    send_json_response(cfd, 200, "OK", lora_swap_result_json(swapped), cfg.cors_origin);
                } else {
                    // A rejected adapter leaves the weights untouched; only a failure mid-rewrite is a 500
                    // and blocks inference until a subsequent /internal/lora/swap cleanly recovers weights.
                    const bool mid_rewrite = serr.find("mid-rewrite") != std::string::npos;
                    if (mid_rewrite) {
                        lora_mixed_weights = true;
                        engine_dirty = true;
                    }
                    auto* eng = hooks.peek_engine ? hooks.peek_engine() : nullptr;
                    const bool server_fault = mid_rewrite || (eng && !eng->is_cuda_healthy());
                    send_error_response(cfd, false, server_fault ? 500 : 400,
                                        server_fault ? "Internal Server Error" : "Bad Request",
                                        server_fault ? "server_error" : "invalid_request_error",
                                        serr.empty() ? "LoRA hot-swap failed" : serr, cfg.cors_origin);
                }
            }
            closer.finish(cfd);
            continue;
        }

        // {"lend_mib": N}: another program is about to use N MiB of the GPU, or has finished when N is 0.
        // An engine that cannot spare as much goes to sleep, and wakes with the next request.
        if (req.path == "/v1/memory") {
            const auto parsed = json::parse(req.body);
            const auto* mib = parsed.ok && parsed.value.is_object() ? parsed.value.get("lend_mib") : nullptr;
            const double asked = mib ? mib->as_f64(-1) : -1;
            if (!(asked >= 0 && asked <= 1 << 20)) {
                send_error_response(cfd, false, 400, "Bad Request", "invalid_request_error",
                                    "lend_mib must be a number of MiB", cfg.cors_origin, "lend_mib");
            } else {
                last_activity = Clock::now();
                const uint64_t bytes = static_cast<uint64_t>(asked) << 20;
                uint64_t lent = hooks.lend_memory(bytes);
                if (lent < bytes && hooks.is_awake && hooks.is_awake() && hooks.sleep_now && fall_asleep()) lent = bytes;
                send_json_response(cfd, 200, "OK",
                                   "{\"lent_mib\":" + std::to_string(lent >> 20) + ",\"sleeping\":" +
                                       (power_state.is_sleeping() ? "true" : "false") + "}",
                                   cfg.cors_origin);
            }
            closer.finish(cfd);
            continue;
        }

        if (req.method == "POST" &&
            (cfd.gemini || req.path == "/v1/chat/completions" || req.path == "/v1/messages" || req.path == "/v1/responses")) {
            last_activity = Clock::now();
            // Authentication and routing have completed on the parser thread.
            std::optional<SseKeepalive> wake_keepalive;
            if (hooks.is_awake && !hooks.is_awake()) {
                const auto parsed = cfd.gemini ? json::ParseResult{} : json::parse(req.body);
                const auto* stream = parsed.ok && parsed.value.is_object() ? parsed.value.get("stream") : nullptr;
                if ((route == GeminiRoute::Stream && req.gemini_sse) || (stream && stream->as_bool(false))) {
                    if (!send_str(cfd, sse_response_headers(cfg.cors_origin))) {
                        compat::close_socket(cfd);
                        continue;
                    }
                    cfd.sse_open = true;
                    if (cfg.sse_keepalive_ms) wake_keepalive.emplace(cfd.fd, cfg.sse_keepalive_ms);
                }
            }
            // Report not-sleeping while the (slow) cold load runs.
            const bool had_sleep_failed = power_state.is_sleep_failed();
            if (power_state.state() != ServerPowerState::Active || (hooks.is_awake && !hooks.is_awake())) {
                power_state.transition(ServerPowerState::Waking);
            }
            std::string wake_err;
            ServeEngine* eng = hooks.ensure_awake ? hooks.ensure_awake(wake_err) : nullptr;
            const bool connected = !wake_keepalive || wake_keepalive->finish();
            const bool awake = hooks.is_awake ? hooks.is_awake() : (eng != nullptr);
            bool teardown_failed = had_sleep_failed;
            if (!eng) {
                // is_awake() is false both after a clean failed load and with
                // teardown pending. The idempotent sleep hook confirms or retries reset.
                teardown_failed = awake || !hooks.sleep_now || !hooks.sleep_now();
                engine_dirty = teardown_failed;
                last_sleep_attempt = Clock::now();
            } else if (eng->is_cuda_healthy()) {
                teardown_failed = false;
                last_sleep_attempt = Clock::time_point::min();
            }
            // A cold load can take longer than --idle-sleep; restart the idle interval once awake.
            if (eng) last_activity = Clock::now();
            metrics.publish(teardown_failed);
            if (teardown_failed) {
                power_state.transition(ServerPowerState::SleepFailed);
            } else if (!awake) {
                power_state.transition(ServerPowerState::Sleeping);
            } else {
                power_state.transition(ServerPowerState::Active);
            }
            if (!connected) {
                compat::close_socket(cfd);
                continue;
            }
            if (!eng) {
                send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                    is_anthropic_path ? "overloaded_error" : "server_error",
                                    wake_err.empty() ? "engine unavailable" : wake_err, cfg.cors_origin);
            } else if (!eng->is_cuda_healthy()) {
                send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                    is_anthropic_path ? "overloaded_error" : "server_error",
                                    "GPU device entered fatal CUDA error state; service unavailable",
                                    cfg.cors_origin);
            } else if (lora_mixed_weights) {
                send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                    is_anthropic_path ? "overloaded_error" : "server_error",
                                    "LoRA hot-swap failed mid-rewrite; weights are mixed (issue a successful /internal/lora/swap to recover or restart)",
                                    cfg.cors_origin);
            } else {
                bool ready = true;
                if (engine_dirty) {
                    turn_tracker.clear();
                    std::string rerr;
                    if (!eng->reset(rerr)) {
                        ready = false;
                        send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                            is_anthropic_path ? "overloaded_error" : "server_error",
                                            "engine state recovery reset failed: " + rerr, cfg.cors_origin);
                    } else {
                        engine_dirty = false;
                    }
                }
                if (ready && !is_client_disconnected(cfd)) {
                    if (hooks.on_guardrails) {
                        const auto gs = global_guardrail_monitor().sample();
                        if (gs.decision.ram_state != PressureLevel::Ok ||
                            gs.decision.vram_state == PressureLevel::Hard) {
                            hooks.on_guardrails(gs.decision);
                        }
                    }
                    pending_compact.reset();
                    if (cfd.gemini) {
                        handle_gemini(cfd, req, route == GeminiRoute::Stream, *eng, tokenizer, cfg,
                                      engine_dirty, metrics, pending_compact, &turn_tracker);
                    } else if (req.path == "/v1/messages") {
                        handle_anthropic_messages(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics,
                                                  pending_compact, &turn_tracker);
                    } else if (req.path == "/v1/responses") {
                        handle_openai_responses(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics,
                                                pending_compact, &turn_tracker);
                    } else if (!item.serial_only && !cfd.sse_open &&
                               chat_batch_wanted(*eng, cfg, req, gpu_queue, batch_unavailable)) {
                        // Concurrent peers or n > 1: serve them together. The session owns and closes the
                        // sockets; a lone n = 1 request keeps the untouched single-user path below.
                        turn_tracker.clear();
                        const ChatBatchContext bctx{tokenizer, cfg,           gpu_queue,         metrics,
                                                    closer,    &turn_tracker, batch_unavailable};
                        run_chat_batch_session(std::move(item), *eng, bctx, deferred, engine_dirty, pending_compact);
                        last_activity = Clock::now();
                        continue;
                    } else {
                        handle_chat_completions(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics,
                                                pending_compact, &turn_tracker);
                    }
                    metrics.publish();
                    last_activity = Clock::now();
                }
            }
        }
        closer.finish(cfd);
    }

    power_state.transition(ServerPowerState::Stopping);
    if (on_stopping) on_stopping();
    return prepare_teardown();
}

}  // namespace extensa::server
