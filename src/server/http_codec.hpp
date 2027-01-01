#pragma once

// Internal HTTP/1.1 request/response framing, UTF-8/JSON escaping, SSE framing, and keepalives.

#include "extensa/server/http_server.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

namespace extensa::server {

// Shared server lifecycle / sequence accessors defined in http_server.cpp.
bool server_stop_requested();
const std::atomic<bool>& server_stop_flag();
uint64_t next_request_seq();
uint64_t total_requests_count();
uint64_t next_random_seed();

// UTF-8 & JSON string utilities.
std::string sanitize_utf8_for_json(std::string_view s);
std::string json_escape(std::string_view s);
std::string drain_valid_utf8(std::string& buf);
std::string trim_ws(std::string_view sv);
bool parse_decimal_size(std::string_view sv, size_t& out);
bool parse_hex_size(std::string_view sv, size_t& out);

// A cold streaming request may have committed HTTP 200 before request validation.
struct InferenceSocket {
    socket_t fd;
    bool sse_open{false};
    bool responses{false};
    bool gemini{false};
    operator socket_t() const { return fd; }
};

bool send_all(socket_t fd, const void* data, size_t len);
bool send_str(socket_t fd, std::string_view s);

void send_json_response(socket_t fd, int status, const char* status_text, const std::string& body,
                        std::string_view cors_origin = {});

void send_html_response(socket_t fd, int status, const char* status_text, std::string_view body,
                        std::string_view cors_origin = {});

// `param`/`code` are OpenAI-only structured error fields (empty = JSON null).
// Anthropic, Gemini, and Responses `response.failed` shapes ignore them.
void send_error_response(socket_t fd,
                         bool anthropic_format,
                         int status,
                         const char* status_text,
                         std::string_view err_type,
                         std::string_view msg,
                         std::string_view cors_origin,
                         std::string_view param = {},
                         std::string_view code = {});

void send_error_response(InferenceSocket client,
                         bool anthropic,
                         int status,
                         const char* status_text,
                         std::string_view type,
                         std::string_view msg,
                         std::string_view cors_origin,
                         std::string_view param = {},
                         std::string_view code = {});

std::string sse_response_headers(std::string_view cors_origin);
bool send_chunked_frame(socket_t fd, std::string_view payload);
bool send_chunked_eof(socket_t fd);
bool send_sse_chunk(socket_t fd, const std::string& json_payload);
bool send_sse_done(socket_t fd);

// Sends SSE comment keepalives while prefill or cold-load blocks the GPU owner thread, so clients and
// proxies with idle timeouts do not drop a long stream. The worker is the only socket writer until
// finish() joins it; its mutex also serializes the owner's disconnect probes (the Windows probe toggles
// FIONBIO), so two threads never touch the fd at once. A failed keepalive send reports the client gone.
class SseKeepalive {
public:
    SseKeepalive(socket_t fd, uint32_t interval_ms);
    SseKeepalive(const SseKeepalive&) = delete;
    SseKeepalive& operator=(const SseKeepalive&) = delete;
    ~SseKeepalive();

    bool finish();
    bool client_gone();

private:
    void run();

    socket_t fd_;
    std::chrono::milliseconds interval_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_{false};
    std::atomic<bool> send_failed_{false};
    std::thread worker_;
};

}  // namespace extensa::server
