#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/batch_types.hpp"
#include "extensa/core/guardrails.hpp"
#include "extensa/core/image_codec.hpp"
#include "extensa/core/json.hpp"
#include "extensa/server/engine_iface.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::server {

inline constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
inline constexpr size_t kMaxHttpBodyBytes = 32u << 20;  // 32 MiB

#ifdef _WIN32
using socket_t = uintptr_t;
inline constexpr socket_t kInvalidSocket = ~static_cast<socket_t>(0);
#else
using socket_t = int;
inline constexpr socket_t kInvalidSocket = -1;
#endif

enum class StopReasonKind : uint8_t {
    Eos = 0,
    MaxTokens,
    StopSequence,
    ToolCalls,
    Cancelled,
    Error,
};

struct GenerationStatus {
    StopReasonKind stop_reason{StopReasonKind::MaxTokens};
    bool client_alive{true};
    bool prefill_failed{false};
    bool prefill_cancelled{false};
    bool decode_salvaged{false};

    void cancel_decode(ServeEngine& engine, bool complete_round, const std::vector<int32_t>& prompt,
                       const std::vector<int32_t>& generated, std::string& err) {
        client_alive = false;
        stop_reason = StopReasonKind::Cancelled;
        decode_salvaged = complete_round && !prefill_cancelled && !prefill_failed && engine.salvage_fn &&
                          engine.is_cuda_healthy() && engine.salvage_fn(engine.ctx, prompt, generated, err);
    }
};

inline bool is_result_dirty(const GenerationStatus& res) {
    if (res.prefill_failed || res.prefill_cancelled || res.stop_reason == StopReasonKind::Error) return true;
    if (res.stop_reason == StopReasonKind::Cancelled) return !res.decode_salvaged;
    return !res.client_alive;
}

// Explicit server power lifecycle replacing split sleeping/sleep_failed booleans.
enum class ServerPowerState : uint8_t {
    Active = 0,     // Engine awake and serving
    Sleeping,       // GPU teardown confirmed; weights released until next inference request
    Waking,         // Cold load (ensure_awake) in progress
    SleepFailed,    // GPU teardown failed / unconfirmed; /health and /metrics return 503
    Stopping,       // Server shutting down (terminal)
};

constexpr bool is_valid_power_transition(ServerPowerState from, ServerPowerState to) {
    if (to == ServerPowerState::Stopping) return true;
    switch (from) {
        case ServerPowerState::Active:
            return to == ServerPowerState::Active || to == ServerPowerState::Sleeping ||
                   to == ServerPowerState::Waking || to == ServerPowerState::SleepFailed;
        case ServerPowerState::Sleeping:
            return to == ServerPowerState::Sleeping || to == ServerPowerState::Waking;
        case ServerPowerState::Waking:
            return to == ServerPowerState::Active || to == ServerPowerState::Sleeping ||
                   to == ServerPowerState::SleepFailed;
        case ServerPowerState::SleepFailed:
            return to == ServerPowerState::Sleeping || to == ServerPowerState::Waking ||
                   to == ServerPowerState::SleepFailed;
        case ServerPowerState::Stopping:
            return false;
    }
    return false;
}

class ServerPowerStateMachine {
public:
    explicit ServerPowerStateMachine(ServerPowerState initial = ServerPowerState::Active) noexcept
        : state_(initial) {}

    ServerPowerState state() const noexcept { return state_.load(std::memory_order_acquire); }
    bool is_active() const noexcept { return state() == ServerPowerState::Active; }
    bool is_sleeping() const noexcept { return state() == ServerPowerState::Sleeping; }
    bool is_waking() const noexcept { return state() == ServerPowerState::Waking; }
    bool is_sleep_failed() const noexcept { return state() == ServerPowerState::SleepFailed; }
    bool is_stopping() const noexcept { return state() == ServerPowerState::Stopping; }

    void transition(ServerPowerState next) noexcept {
        const ServerPowerState cur = state_.load(std::memory_order_acquire);
        EXTENSA_ASSERT_MSG(is_valid_power_transition(cur, next), "invalid ServerPowerState transition");
        state_.store(next, std::memory_order_release);
    }

private:
    std::atomic<ServerPowerState> state_{ServerPowerState::Active};
};

struct ServerConfig {
    std::string host{"127.0.0.1"};
    uint16_t port{8087};
    std::string model_id{"qwen4-35b-a3b"};
    std::string default_effort{"low"};
    uint32_t default_max_tokens{4096};
    uint32_t max_ctx{16384};
    uint32_t idle_sleep_sec{0};       // 0 = stay loaded forever
    uint32_t idle_sleep_ms_override{0};  // test-only sub-second idle-sleep override (0 = use idle_sleep_sec * 1000)
    float default_temperature{0.7f};
    float default_top_p{0.95f};
    int32_t default_top_k{40};
    std::string api_key;              // empty = no Bearer/x-api-key auth required (single-key legacy)
    std::vector<std::string> api_keys;  // optional multi-key list (rotation); combined with api_key if non-empty
    std::string cors_origin;          // empty = CORS disabled (no wildcard Access-Control-Allow-Origin)
    uint32_t sse_keepalive_ms{15000};  // SSE ": keepalive" comment period during cold load and streaming prefill; 0 = off
    uint32_t max_concurrency{0};       // 0 = auto (32 all-VRAM / 4 hybrid), 1 = strict serial C=1
    uint32_t prefill_chunk_tokens{kDefaultPrefillChunkTokens};  // chunk size for prefill yielding (<0.2s short TTFT)
    bool lora_hotswap{false};          // opt-in pinned host base shadow for <15 ms loopback POST /internal/lora/swap
};

struct ServerHooks {
    // Returns active engine (reloading from disk if asleep), or nullptr with err on failure.
    std::function<ServeEngine*(std::string& err)> ensure_awake;
    // Releases GPU state while keeping the HTTP socket open.
    // Returns true only after confirmed GPU teardown; false leaves server unhealthy/not sleeping.
    std::function<bool()> sleep_now;
    // Returns true if weights & engine are currently loaded in VRAM.
    std::function<bool()> is_awake;
    // Returns active engine pointer if currently awake, or nullptr if sleeping (never wakes).
    std::function<ServeEngine*()> peek_engine;
    // Optional callback invoked once listening socket is bound (receives actual port, useful for port=0 tests).
    std::function<void(uint16_t bound_port)> on_listening;
    // GPU owner thread only. Must not initialize CUDA while asleep.
    std::function<void()> idle_maintenance;
    // GPU owner thread only. One short step of background work, repeated while no request waits.
    // Returns false when nothing is left, then runs again after the next idle wait.
    std::function<bool()> idle_step;
    // GPU owner thread only. Leaves at least this many bytes of GPU memory to another program, or takes
    // them back when zero. Returns what the other program has: less than asked if the engine needs the rest.
    // Without it, POST /v1/memory does not exist.
    std::function<uint64_t(uint64_t bytes)> lend_memory;
    // GPU owner thread only. Flushes dirty Radix leaves to disk cache (POST /v1/cache/flush).
    std::function<bool(uint32_t& out_flushed, std::string& err)> flush_cache;
    // GPU owner thread only. Clears Radix RAM cache and optionally disk cache (POST /v1/cache/clear).
    std::function<bool(bool clear_disk, std::string& err)> clear_cache;
    // GPU owner thread only. Invoked at request boundaries when RAM/VRAM guardrails report pressure.
    std::function<void(const GuardrailDecision& decision)> on_guardrails;
    // GPU owner thread only. Loopback-only zero-restart LoRA hot-swap (POST /internal/lora/swap).
    std::function<bool(const LoraSwapRequest& req, LoraSwapResult& out, std::string& err)> hotswap_lora;
};

// `serve --lazy-start` policy, kept pure so the CLI boundary is unit-testable.
// The startup async GPU wake (CUDA device query) and DFlash prefetch run only for an eager
// first load: a lazily started server must hold no CUDA context until the first inference POST.
constexpr bool serve_launch_initial_fast_load(bool use_fast_load, bool lazy_start) {
    return use_fast_load && !lazy_start;
}
// A failed wake must reset partial CUDA state whenever the server keeps running asleep
// afterwards: with idle sleep, or with lazy start (a failed first load no longer exits the process).
constexpr bool serve_failed_wake_needs_cleanup(uint32_t idle_sleep_sec, bool lazy_start) {
    return idle_sleep_sec != 0 || lazy_start;
}
// One wake attempt of `serve`, shared by cmd_serve_qwen4 and its tests. An unconfirmed earlier
// teardown is retried with `reset()` before loading, so a reload never stacks on a half-reset
// device. A failed load runs `cleanup()` (returns true once teardown is confirmed) whenever the
// server keeps running asleep. `teardown_pending` tracks an unconfirmed teardown.
template <class Load, class Reset, class Cleanup>
ServeEngine* serve_wake_attempt(Load&& load, Reset&& reset, Cleanup&& cleanup, uint32_t idle_sleep_sec,
                                bool lazy_start, bool& teardown_pending, std::string& err) {
    if (teardown_pending) {
        if (!reset()) {
            err = "previous GPU teardown is not confirmed; retry later";
            return nullptr;
        }
        teardown_pending = false;
    }
    ServeEngine* result = load(err);
    if (!result && serve_failed_wake_needs_cleanup(idle_sleep_sec, lazy_start)) {
        teardown_pending = !cleanup();
    } else if (result) {
        teardown_pending = false;
    }
    return result;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string http_version;
    std::string authorization;
    std::string x_api_key;
    std::string x_goog_api_key;
    std::string query_key;
    bool gemini_sse{false};
    std::string anthropic_version;
    std::string anthropic_beta;
    std::string content_type;
    size_t content_length{0};
    bool has_content_length{false};
    bool chunked{false};
    bool expect_continue{false};
    std::string body;
    bool loopback_host_allowed{true};  // Missing Host is allowed.
};

enum class HttpReadStatus : uint8_t {
    Ok = 0,
    Incomplete,
    BadRequest,
    PayloadTooLarge,
    Unauthorized,
    RequestTimeout,
    IoError,
    Forbidden,
};

// Parses HTTP/1.1 request line + headers (raw text before the terminating "\r\n\r\n").
bool parse_http_headers(std::string_view raw_headers, HttpRequest& req, std::string* err = nullptr);

// Decodes an RFC 9112 Transfer-Encoding: chunked payload up to `max_bytes`.
// Returns Ok when complete, Incomplete when more bytes are required, BadRequest on syntax error,
// or PayloadTooLarge if the decoded payload exceeds `max_bytes`.
HttpReadStatus decode_chunked_body(std::string_view raw,
                                   std::string& out_body,
                                   size_t max_bytes = kMaxHttpBodyBytes,
                                   size_t* bytes_consumed = nullptr,
                                   std::string* err = nullptr);

// Reads an HTTP/1.1 request from a socket, handling Content-Length, Transfer-Encoding: chunked,
// Expect: 100-continue, pre-body auth check (when auth_cfg != nullptr), total header/body deadlines,
// and 32 MiB max body size (PayloadTooLarge).
HttpReadStatus read_http_request(socket_t fd,
                                 HttpRequest& req,
                                 int idle_timeout_ms = 30000,
                                 size_t max_body_bytes = kMaxHttpBodyBytes,
                                 std::string* err = nullptr,
                                 const ServerConfig* auth_cfg = nullptr,
                                 int total_header_timeout_ms = 10000,
                                 int total_body_timeout_ms = 60000);

// Securely wipes secret key buffers in memory (explicit_bzero / SecureZeroMemory).
void secure_wipe_string(std::string& s);

// Request clean shutdown of a running run_openai_server() instance (useful for tests/embedding).
void request_server_stop();

// Constant-time auth check accepting `Authorization: Bearer <key>` or `x-api-key: <key>`.
bool is_http_authorized(const HttpRequest& req, const ServerConfig& cfg);

// Non-blocking peer disconnect check using poll/WSAPoll + non-blocking MSG_PEEK.
bool is_client_disconnected(socket_t fd);

// Parse an OpenAI message `content` array (supporting `{"type":"text",...}` and `{"type":"image_url",...}`
// with `data:image/...;base64,...` URIs) into ordered ChatMessage parts and raw encoded image payloads.
bool parse_openai_content_array_raw(const json::Value& content_arr,
                                    tokenizer::ChatMessage& out_msg,
                                    std::vector<RawImagePayload>& out_images,
                                    std::string& err);

// Parse an OpenAI message `content` array into ordered ChatMessage parts and decoded RGB images.
bool parse_openai_content_array(const json::Value& content_arr,
                                tokenizer::ChatMessage& out_msg,
                                std::vector<RgbImage>& out_images,
                                std::string& err);

// Default answer reserve when thinking is active: min(2048, max_tokens / 4),
// or clamped `override_reserve` (0 disables the reserve).
constexpr uint32_t compute_thinking_answer_reserve(uint32_t max_tokens,
                                                   std::optional<uint32_t> override_reserve = std::nullopt) noexcept {
    if (override_reserve.has_value()) {
        return *override_reserve < max_tokens ? *override_reserve : max_tokens;
    }
    const uint32_t quarter = max_tokens / 4u;
    return quarter < 2048u ? quarter : 2048u;
}

// Returns true when a decoded thinking token ends cleanly on a paragraph/newline or sentence boundary.
bool is_thinking_wrap_boundary(std::string_view piece) noexcept;

// Blocking OpenAI + Anthropic-compatible HTTP/1.1 + SSE server
// (/health, /metrics, /v1/models, /v1/chat/completions, /v1/messages).
// Returns 0 on clean shutdown (SIGINT/SIGTERM), non-zero on startup error.
int run_openai_server(const ServerHooks& hooks,
                      const tokenizer::TiktokenTokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err);

}  // namespace extensa::server
