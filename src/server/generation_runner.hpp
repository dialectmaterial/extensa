#pragma once

// Internal GPU queue worker, generation/speculation/stream dispatch, and sleep/wake lifecycle.

#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/mistral_protocol.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/server/tool_json_canon.hpp"
#include "http_codec.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace extensa::server {

template <typename T>
class BoundedQueue {
public:
    enum class PushStatus { Ok, Full, Closed };
    enum class PopStatus { Ok, Timeout, Closed };

    explicit BoundedQueue(size_t cap) : cap_(cap) {}

    PushStatus push(T item) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) return PushStatus::Closed;
            if (q_.size() >= cap_) return PushStatus::Full;
            q_.push_back(std::move(item));
            approx_size_.store(q_.size(), std::memory_order_release);
        }
        cv_.notify_one();
        return PushStatus::Ok;
    }

    PopStatus pop_wait(T& out, int timeout_ms, const std::atomic<bool>* stop = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool woke = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
            return !q_.empty() || closed_ || (stop && stop->load(std::memory_order_acquire));
        });
        if (!q_.empty()) {
            out = std::move(q_.front());
            q_.pop_front();
            approx_size_.store(q_.size(), std::memory_order_release);
            return PopStatus::Ok;
        }
        if (closed_ || (stop && stop->load(std::memory_order_acquire))) return PopStatus::Closed;
        return woke ? PopStatus::Closed : PopStatus::Timeout;
    }

    // Non-blocking pop for the batch loop, which must never stall a running step on an empty queue.
    bool try_pop(T& out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        approx_size_.store(q_.size(), std::memory_order_release);
        return true;
    }

    // Tests the oldest queued item without removing it (false when empty).
    template <typename Fn>
    bool front_matches(Fn&& fn) {
        std::lock_guard<std::mutex> lk(mu_);
        return !q_.empty() && fn(q_.front());
    }

    void notify_all() {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }

    bool empty_approx() const {
        return approx_size_.load(std::memory_order_acquire) == 0u;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    template <typename Fn>
    void drain(Fn&& fn) {
        std::lock_guard<std::mutex> lk(mu_);
        while (!q_.empty()) {
            fn(q_.front());
            q_.pop_front();
        }
        approx_size_.store(0u, std::memory_order_release);
    }

private:
    size_t cap_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<T> q_;
    std::atomic<size_t> approx_size_{0};
    bool closed_{false};
};

// Closes answered connections without losing the response. Closing a socket while bytes from the client are
// still unread resets the connection, and Windows then discards response data that the client has received but
// not read yet. So finish() half-closes, and one thread reads and drops whatever still arrives until the client
// closes too, for a bounded time. Callers never block on a slow client.
class LingeringCloser {
public:
    LingeringCloser() : thread_([this] { run(); }) {}
    ~LingeringCloser() { stop(); }
    LingeringCloser(const LingeringCloser&) = delete;
    LingeringCloser& operator=(const LingeringCloser&) = delete;

    // Takes ownership of fd.
    void finish(socket_t fd);
    // Gives the remaining clients a moment to close, then joins the thread. Later finish() calls close at once.
    void stop();

private:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t kMaxLingering = 64;
    static constexpr std::chrono::milliseconds kMaxTotal{10000};
    static constexpr std::chrono::milliseconds kMaxSilence{2000};
    static constexpr std::chrono::milliseconds kMaxAtStop{250};
    static constexpr std::chrono::milliseconds kPollInterval{5};

    struct Lingering {
        socket_t fd;
        Clock::time_point end;
        Clock::time_point silent_end;
    };

    static bool drain(Lingering& conn, std::vector<char>& scrap, bool& busy);
    void run();

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Lingering> incoming_;
    size_t lingering_{0};  // incoming_ plus the connections held by the thread
    bool stop_{false};
    std::thread thread_;  // last: it uses the members above
};

struct ParsedWorkItem {
    socket_t fd{kInvalidSocket};
    HttpRequest req;
    bool serial_only{false};  // set when a batch session hands the request back to the serial path
};

struct MetricsSnapshot {
    int status{200};
    const char* reason{"OK"};
    std::string body;
    std::string models;
};

struct RecentRequestRecord {
    int64_t ts_ms{0};
    std::string protocol;
    uint32_t prompt_toks{0};
    uint32_t cached_toks{0};
    std::string cache_mode;
    uint32_t gen_toks{0};
    double ttft_ms{0.0};
    double decode_tps{0.0};
};

// Only the GPU owner formats snapshots or touches engine state. Readers hold a
// reference through send, so slow clients cannot block the next publication.
struct Metrics {
    static constexpr size_t kMaxRecentRequests = 20u;

    Metrics(const ServerHooks& h, const ServerConfig& c);
    ~Metrics();

    const ServerHooks& hooks;
    const ServerConfig& cfg;
    std::atomic<std::shared_ptr<const MetricsSnapshot>> snapshot{};
    double hit_ratio{-1};
    ServeEngineStats stats{};
    uint64_t previous_evictions{0};
    std::deque<RecentRequestRecord> recent_requests{};
    std::chrono::steady_clock::time_point next_update{};

    void record_request(RecentRequestRecord rec) {
        if (recent_requests.size() >= kMaxRecentRequests) {
            recent_requests.pop_front();
        }
        recent_requests.push_back(std::move(rec));
    }

    void publish(bool sleep_failed = false);
};

struct SampleTrace {
    bool include_prompt{false};
    std::vector<int32_t> prompt;
    std::vector<std::pair<int32_t, double>> samples;
    // OpenAI top_logprobs: the top_k most likely tokens of the distribution each token was sampled from.
    uint32_t top_k{0};
    std::vector<std::vector<std::pair<int32_t, double>>> top;
    // Reuse the host row and sampling workspace across decode steps.
    std::vector<float> logits;
    std::vector<int32_t> candidates;
    std::vector<double> mass;
};

struct GenerationParams {
    SampleTrace* trace{nullptr};
    std::string req_id;
    std::string protocol{"openai"};
    TurnContinuationTracker* continuation_tracker{nullptr};
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<RawImagePayload> images;
    tokenizer::ChatOptions chat_opts;
    ToolParamSchemas tool_schemas;
    bool tools_enabled{false};
    bool preserve_tool_thinking{false};
    uint32_t max_tokens{4096};
    // Optional thinking budget override: nullopt = inherit EXTENSA_MAX_THINKING_TOKENS (0 = unlimited explicit cap).
    std::optional<uint32_t> max_thinking_tokens;
    // Optional answer reserve override: nullopt = min(2048, max_tokens / 4); 0 = disable reserve.
    std::optional<uint32_t> thinking_answer_reserve;
    SamplingParams sampling;
    std::vector<std::string> stop_sequences;
    std::unique_ptr<JsonGrammarRunner> grammar_runner;
    std::unique_ptr<ToolChoiceRunner> tool_choice_runner;  // Qwen4 XML only
    // Tekken only. Applied by MistralForcedDecoder.
    std::unique_ptr<MistralToolChoicePrefix> mistral_tool_prefix;
    std::vector<std::string> mistral_tool_names;  // names mistral_tool_prefix accepts
    bool stop_after_first_tool{false};            // Tekken only: parallel calls are disabled
};

struct GenerationCallbacks {
    // Streaming only: commits the 200 + text/event-stream headers once the prompt is valid, before prefill.
    // After it returns true every failure must be reported in-band as a terminal SSE event.
    std::function<bool()> on_stream_open;
    uint32_t keepalive_ms{0};  // keepalive comment period during prefill after on_stream_open; 0 = off
    std::function<bool(uint32_t prompt_tokens, uint32_t cached_tokens)> on_prefill_done;
    std::function<bool(bool is_reasoning, std::string_view text)> on_text_delta;
    std::function<bool(const ToolStreamEvent& ev)> on_tool_event;
};

struct PendingThinkCompact {
    std::vector<int32_t> base_tokens;
    std::string raw_content;
    std::vector<ParsedToolCall> raw_tool_calls;
    uint32_t think_tokens{0};
};

struct GenerationResult : GenerationStatus {
    uint32_t prompt_tokens{0};
    uint32_t cached_tokens{0};
    uint32_t completion_tokens{0};
    uint32_t reasoning_tokens{0};
    double prefill_sec{0.0};
    double decode_sec{0.0};
    uint64_t spec_rounds{0};
    uint64_t spec_accepted{0};
    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> tool_calls;
    std::string matched_stop_sequence;
    bool has_matched_stop{false};
    bool prompt_invalid{false};
    ContinuationKind continuation_kind{ContinuationKind::None};
    std::string err;
    std::optional<PendingThinkCompact> pending_compact;
};

bool is_tekken(const tokenizer::TiktokenTokenizer& tok);
bool render_tools_for_format(const tokenizer::TiktokenTokenizer& tok, std::vector<std::string>& tools,
                             std::string& err);
bool apply_tool_choice(const tokenizer::TiktokenTokenizer& tok, ToolChoiceSpec spec, GenerationParams& gen);
bool validate_request_images(std::vector<RawImagePayload>& images, const ServeEngine& engine, std::string& err);

// Shared prefill + speculative/token decode + cancellation + stop-filter + incremental tool-call core.
void run_generation(socket_t fd,
                    GenerationParams& params,
                    ServeEngine& engine,
                    const tokenizer::TiktokenTokenizer& tok,
                    const GenerationCallbacks& cb,
                    GenerationResult& res,
                    Metrics& metrics);

// Applies the repetition penalty to `logits` in place, samples one token and scores it. The
// sampled logprob and, when top_out is set, the top_k most likely tokens (ties to the lower id)
// come from the same distribution: tempered and truncated when sampling, the plain post-penalty
// softmax when greedy. So the sampled token's entry in top_out equals its logprob, and the listed
// probabilities sum to at most 1.
std::pair<int32_t, double> sample_with_top_logprobs(std::vector<float>& logits, const SamplingParams& sp,
                                                    const std::vector<int32_t>& history, int32_t blocked,
                                                    std::vector<int32_t>& ids, std::vector<double>& mass,
                                                    uint32_t top_k,
                                                    std::vector<std::pair<int32_t, double>>* top_out);

// ---------------------------------------------------------------------------------------------
// OpenAI /v1/chat/completions, split so the continuous-batching loop and the serial path share one
// parser and one response format (implemented in openai_handlers.cpp).
inline constexpr uint32_t kMaxChatCompletionsN = 32u;
inline constexpr uint32_t kMaxTopLogprobs = 20u;

struct ChatRequest {
    GenerationParams gen;
    std::optional<SampleTrace> trace;  // set when "logprobs": true; gen.trace points here
    bool stream{false};
    bool include_stream_usage{true};
    uint32_t n{1};
    int64_t created{0};
    uint64_t seq_no{0};
    std::string req_id;
    uint64_t seed_used{0};
};

// One finished choice, in either path.
struct ChatChoiceOut {
    uint32_t index{0};
    std::string content;
    std::string reasoning;
    std::vector<ParsedToolCall> tool_calls;
    std::string finish_reason;
    const std::vector<std::pair<int32_t, double>>* samples{nullptr};            // non-null = logprobs
    const std::vector<std::vector<std::pair<int32_t, double>>>* top{nullptr};  // parallel to samples
};

// Parses and validates a chat request. Returns nullptr after sending the error response.
std::unique_ptr<ChatRequest> parse_chat_request(InferenceSocket fd,
                                                const std::string& body,
                                                const ServeEngine& engine,
                                                const tokenizer::TiktokenTokenizer& tok,
                                                const ServerConfig& cfg,
                                                TurnContinuationTracker* tracker);
// Runs a parsed request on the single-user path (n > 1 runs the choices one after another).
void run_chat_request_serial(InferenceSocket fd,
                             ChatRequest& req,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact);
// Plain text chat with no images, tools, grammar or forced decoding can join a batch.
bool chat_request_batch_eligible(const ChatRequest& req, const tokenizer::TiktokenTokenizer& tok);
std::string chat_usage_json(uint32_t prompt_tokens, uint32_t completion_tokens, uint32_t reasoning_tokens,
                            uint32_t cached_tokens);
// One streaming chunk for choice `index`: `delta_json` is the delta object; finish_reason may be empty.
std::string chat_chunk_json(const ChatRequest& req, const ServerConfig& cfg, uint32_t index,
                            std::string_view delta_json, std::string_view finish_reason = {});
std::string chat_completion_json(const ChatRequest& req, const ServerConfig& cfg,
                                 const tokenizer::TiktokenTokenizer& tok, const std::vector<ChatChoiceOut>& choices,
                                 const std::string& usage_json, const std::vector<int32_t>* prompt_ids);
// OpenAI logprobs.content entry: token, token_id, logprob, bytes, top_logprobs.
std::string chat_logprob_entry_json(const tokenizer::TiktokenTokenizer& tok, int32_t id, double logprob,
                                    const std::vector<std::pair<int32_t, double>>* top);

// Continuous batching: serves `first` (a /v1/chat/completions item) together with every chat
// request that arrives while it runs, through BatchScheduler and the engine's batch hooks on this
// (GPU owner) thread. Other work popped meanwhile lands in `deferred`, and the session stops taking
// new requests once something waits there, so nothing starves.
struct ChatBatchContext {
    const tokenizer::TiktokenTokenizer& tok;
    const ServerConfig& cfg;
    BoundedQueue<ParsedWorkItem>& gpu_queue;
    Metrics& metrics;
    LingeringCloser& closer;
    TurnContinuationTracker* tracker;
    // Set when the engine refuses its first slot: this server loop then stays serial.
    bool& batch_unavailable;
};
// Effective batch width for this engine and config; <= 1 means serial.
uint32_t chat_batch_concurrency(const ServeEngine& engine, const ServerConfig& cfg);
// Whether `first` should start a batch session rather than the untouched single-user path.
bool chat_batch_wanted(const ServeEngine& engine, const ServerConfig& cfg, const HttpRequest& first,
                       BoundedQueue<ParsedWorkItem>& gpu_queue, bool batch_unavailable);
void run_chat_batch_session(ParsedWorkItem first, ServeEngine& engine, const ChatBatchContext& ctx,
                            std::deque<ParsedWorkItem>& deferred, bool& out_engine_dirty,
                            std::optional<PendingThinkCompact>& out_pending_compact);

// ---------------------------------------------------------------------------------------------
// Loopback-only POST /internal/lora/swap.
bool is_loopback_ipv4(uint32_t addr_host_order) noexcept;
bool is_loopback_ipv6(const uint8_t (&addr)[16]) noexcept;  // ::1 and ::ffff:127.0.0.0/104
bool is_loopback_peer(socket_t fd);
bool parse_lora_swap_body(std::string_view body, LoraSwapRequest& out, std::string& err);
std::string lora_swap_result_json(const LoraSwapResult& res);

// Protocol HTTP handler entrypoints implemented in anthropic_protocol.cpp and gemini_protocol.cpp.
enum class GeminiRoute : uint8_t { Other, Invalid, List, Get, Count, Generate, Stream };
GeminiRoute gemini_route(const HttpRequest& req);
void handle_gemini_models(socket_t fd, GeminiRoute route, const HttpRequest& req, const ServerConfig& cfg);
void handle_gemini_count(socket_t fd, const std::string& body, const tokenizer::TiktokenTokenizer& tok,
                         const ServerConfig& cfg);
void handle_gemini(InferenceSocket fd, const HttpRequest& req, bool stream, ServeEngine& engine,
                   const tokenizer::TiktokenTokenizer& tok, const ServerConfig& cfg, bool& dirty,
                   Metrics& metrics, std::optional<PendingThinkCompact>& pending,
                   TurnContinuationTracker* tracker = nullptr);

void handle_anthropic_count_tokens(socket_t fd,
                                   const std::string& body,
                                   const tokenizer::TiktokenTokenizer& tok,
                                   const ServerConfig& cfg);
void handle_anthropic_messages(InferenceSocket fd,
                               const std::string& body,
                               ServeEngine& engine,
                               const tokenizer::TiktokenTokenizer& tok,
                               const ServerConfig& cfg,
                               bool& out_engine_dirty,
                               Metrics& metrics,
                               std::optional<PendingThinkCompact>& out_pending_compact,
                               TurnContinuationTracker* tracker = nullptr);

// GPU owner loop: drains gpu_queue, manages idle compaction, idle sleep/teardown retry, /v1/memory,
// cold wake keepalives, and protocol handler dispatch. Runs `on_stopping` before final teardown.
// Returns true if teardown succeeded cleanly.
bool run_gpu_worker_loop(const ServerHooks& hooks,
                         const tokenizer::TiktokenTokenizer& tokenizer,
                         const ServerConfig& cfg,
                         BoundedQueue<ParsedWorkItem>& gpu_queue,
                         Metrics& metrics,
                         ServerPowerStateMachine& power_state,
                         LingeringCloser& closer,
                         void (*on_stopping)());

}  // namespace extensa::server
