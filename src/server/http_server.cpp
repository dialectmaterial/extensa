#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/gemini_protocol.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"

#include "extensa/core/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
static_assert(sizeof(extensa::server::socket_t) == sizeof(SOCKET), "socket_t must match Winsock2 SOCKET");
#else
#include <strings.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace extensa::server {

// Fused non-speculative decode step: forward `token` + sample the next token in one engine call (Qwen4:
// forward_token_and_sample, which keeps greedy lm_head argmax inside the B=1 CUDA graph). ServeEngine has no
// slot for it, so main.cpp registers it per bound engine ctx; run_generation() falls back to
// forward_token() + sample_next() for any other engine.
using DecodeStepFn = bool (*)(void* ctx, int32_t token, const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens, int32_t& out_token, std::string& err,
                              const JsonGrammarRunner* grammar, ToolChoiceRunner* tool_choice);
void set_decode_step_hook(const void* ctx, DecodeStepFn fn);

namespace {

std::mutex g_decode_step_mu;
const void* g_decode_step_ctx = nullptr;
DecodeStepFn g_decode_step_fn = nullptr;

DecodeStepFn decode_step_hook_for(const void* ctx) {
    std::lock_guard<std::mutex> lk(g_decode_step_mu);
    return (ctx != nullptr && ctx == g_decode_step_ctx) ? g_decode_step_fn : nullptr;
}

}  // namespace

void set_decode_step_hook(const void* ctx, DecodeStepFn fn) {
    std::lock_guard<std::mutex> lk(g_decode_step_mu);
    g_decode_step_ctx = (fn != nullptr) ? ctx : nullptr;
    g_decode_step_fn = (ctx != nullptr) ? fn : nullptr;
}

namespace {

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_req_seq{0};

void on_stop_signal() {
    g_stop.store(true, std::memory_order_relaxed);
}

// Zero-dependency systemd Type=notify helper (writes e.g. "READY=1" to $NOTIFY_SOCKET).
void sd_notify_state(const char* state) {
#ifndef _WIN32
    if (!state || state[0] == '\0') return;
    const char* sock_path = std::getenv("NOTIFY_SOCKET");
    if (!sock_path || sock_path[0] == '\0') return;
    const size_t path_len = std::strlen(sock_path);
    struct sockaddr_un addr{};
    if (path_len == 0 || path_len >= sizeof(addr.sun_path)) return;
    if (sock_path[0] != '/' && sock_path[0] != '@') return;
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path, path_len);
    socklen_t addr_len = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + path_len);
    if (sock_path[0] == '@') {
        addr.sun_path[0] = '\0';
    } else {
        addr.sun_path[path_len] = '\0';
        addr_len += 1;
    }
    const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    (void) ::sendto(fd, state, std::strlen(state), MSG_NOSIGNAL,
                    reinterpret_cast<const struct sockaddr*>(&addr), addr_len);
    ::close(fd);
#else
    (void) state;
#endif
}

std::string sanitize_utf8_for_json(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t len = 0;
        uint32_t cp = 0;
        uint32_t min_cp = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            len = 2; cp = b0 & 0x1Fu; min_cp = 0x80u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            len = 3; cp = b0 & 0x0Fu; min_cp = 0x800u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            len = 4; cp = b0 & 0x07u; min_cp = 0x10000u;
        }
        bool ok = (len >= 2u && i + len <= n);
        if (ok) {
            for (size_t k = 1; k < len; ++k) {
                const unsigned char cb = static_cast<unsigned char>(s[i + k]);
                if ((cb & 0xC0u) != 0x80u) { ok = false; break; }
                cp = (cp << 6) | (cb & 0x3Fu);
            }
            if (ok && (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))) {
                ok = false;
            }
        }
        if (ok) {
            out.append(s.data() + i, len);
            i += len;
        } else {
            out.append("\xEF\xBF\xBD", 3);  // U+FFFD
            ++i;
        }
    }
    return out;
}

std::string json_escape(std::string_view s) {
    const std::string clean = sanitize_utf8_for_json(s);
    std::string out;
    out.reserve(clean.size() + 8);
    for (unsigned char c : clean) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        if (ch >= 'A' && ch <= 'Z') out.push_back(static_cast<char>(ch - 'A' + 'a'));
        else out.push_back(ch);
    }
    return out;
}

bool iequals_ascii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

// Length-hiding constant-time comparison (never early-returns on length mismatch).
bool constant_time_eq(std::string_view a, std::string_view b) {
    const size_t max_len = std::max(a.size(), b.size());
    volatile uint32_t diff = static_cast<uint32_t>(a.size() ^ b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0u;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0u;
        diff = diff | static_cast<uint32_t>(ca ^ cb);
    }
    return diff == 0u;
}

bool has_configured_auth(const ServerConfig& cfg) {
    if (!cfg.api_key.empty()) return true;
    for (const auto& k : cfg.api_keys) {
        if (!k.empty()) return true;
    }
    return false;
}

std::string sanitize_header_value(std::string_view v) {
    std::string out;
    out.reserve(v.size());
    for (char c : v) {
        if (c == '\r' || c == '\n' || c == '\0') continue;
        out.push_back(c);
    }
    return out;
}

std::string build_security_and_cors_headers(std::string_view cors_origin) {
    std::string out = "X-Content-Type-Options: nosniff\r\n";
    if (!cors_origin.empty()) {
        const std::string safe_origin = sanitize_header_value(cors_origin);
        if (!safe_origin.empty()) {
            out += "Access-Control-Allow-Origin: " + safe_origin + "\r\n";
            if (safe_origin != "*") {
                out += "Vary: Origin\r\n";
            }
            out += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, x-goog-api-key, x-goog-api-client\r\n"
                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
        }
    }
    return out;
}

bool send_all(socket_t fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const compat::ssize_t n = compat::socket_send(fd, p, len);
        if (n < 0) {
            if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_str(socket_t fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_response(socket_t fd, int status, const char* status_text, const std::string& body,
                        std::string_view cors_origin = {}) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text +
                      "\r\nContent-Type: application/json\r\n" +
                      build_security_and_cors_headers(cors_origin) +
                      "Connection: close\r\n"
                      "Content-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n";
    send_str(fd, hdr);
    send_str(fd, body);
}

void send_error_response(socket_t fd,
                         bool anthropic_format,
                         int status,
                         const char* status_text,
                         std::string_view err_type,
                         std::string_view msg,
                         std::string_view cors_origin) {
    if (anthropic_format) {
        send_json_response(fd, status, status_text, format_anthropic_error(err_type, msg), cors_origin);
    } else {
        const std::string body =
            "{\"error\":{\"message\":\"" + json_escape(msg) +
            "\",\"type\":\"" + json_escape(err_type) + "\"}}";
        send_json_response(fd, status, status_text, body, cors_origin);
    }
}

std::string sse_response_headers(std::string_view cors_origin) {
    return "HTTP/1.1 200 OK\r\n"
           "Content-Type: text/event-stream\r\n"
           "Cache-Control: no-cache\r\n" +
           build_security_and_cors_headers(cors_origin) +
           "Transfer-Encoding: chunked\r\n"
           "Connection: close\r\n\r\n";
}

bool send_chunked_frame(socket_t fd, std::string_view payload) {
    if (payload.empty()) return true;
    char hex_len[32];
    std::snprintf(hex_len, sizeof(hex_len), "%zx\r\n", payload.size());
    if (!send_str(fd, hex_len)) return false;
    if (!send_str(fd, payload)) return false;
    return send_str(fd, "\r\n");
}

bool send_chunked_eof(socket_t fd) {
    return send_str(fd, "0\r\n\r\n");
}

bool send_sse_chunk(socket_t fd, const std::string& json_payload) {
    std::string line = "data: " + json_payload + "\n\n";
    return send_chunked_frame(fd, line);
}

bool send_sse_done(socket_t fd) {
    if (!send_chunked_frame(fd, "data: [DONE]\n\n")) return false;
    return send_chunked_eof(fd);
}

// A cold streaming request may have committed HTTP 200 before request validation.
struct InferenceSocket {
    socket_t fd;
    bool sse_open{false};
    bool responses{false};
    bool gemini{false};
    operator socket_t() const { return fd; }
};

void send_error_response(InferenceSocket client, bool anthropic, int status, const char* status_text,
                         std::string_view type, std::string_view msg, std::string_view cors_origin) {
    if (client.gemini) {
        const auto body = format_gemini_error(status, msg);
        if (!client.sse_open) send_json_response(client.fd, status, status_text, body, cors_origin);
        else if (send_chunked_frame(client, format_gemini_sse(body))) send_chunked_eof(client);
        return;
    }
    if (!client.sse_open) {
        send_error_response(client.fd, anthropic, status, status_text, type, msg, cors_origin);
        return;
    }
    if (anthropic) {
        send_chunked_frame(client, "event: error\ndata: " + format_anthropic_error(type, msg) + "\n\n");
    } else if (client.responses) {
        send_chunked_frame(client, "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":"
                                   "{\"object\":\"response\",\"status\":\"failed\",\"error\":{\"code\":\"" +
                                   json_escape(type) + "\",\"message\":\"" + json_escape(msg) + "\"}}}\n\n");
    } else {
        send_sse_chunk(client, "{\"error\":{\"message\":\"" + json_escape(msg) +
                               "\",\"type\":\"" + json_escape(type) + "\"}}");
        send_sse_done(client);
        return;
    }
    send_chunked_eof(client);
}

// Extract the longest complete valid UTF-8 prefix of `buf`, replacing any invalid UTF-8 bytes
// with U+FFFD and leaving only genuinely incomplete valid multi-byte prefixes in `buf`.
std::string drain_valid_utf8(std::string& buf) {
    std::string out;
    out.reserve(buf.size());
    size_t i = 0;
    const size_t n = buf.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(buf[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        uint32_t min_cp = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2; cp = b0 & 0x1Fu; min_cp = 0x80u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3; cp = b0 & 0x0Fu; min_cp = 0x800u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4; cp = b0 & 0x07u; min_cp = 0x10000u;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        // Check available continuation bytes so far to distinguish truncated-valid vs malformed.
        const size_t avail = std::min(need, n - i);
        bool prefix_valid = true;
        for (size_t k = 1; k < avail; ++k) {
            const unsigned char cb = static_cast<unsigned char>(buf[i + k]);
            if ((cb & 0xC0u) != 0x80u) { prefix_valid = false; break; }
            if (k == 1) {
                if (b0 == 0xE0u && cb < 0xA0u) { prefix_valid = false; break; }
                if (b0 == 0xEDu && cb > 0x9Fu) { prefix_valid = false; break; }
                if (b0 == 0xF0u && cb < 0x90u) { prefix_valid = false; break; }
                if (b0 == 0xF4u && cb > 0x8Fu) { prefix_valid = false; break; }
            }
            cp = (cp << 6) | (cb & 0x3Fu);
        }
        if (!prefix_valid) {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        if (avail < need) {
            break;  // genuinely incomplete valid UTF-8 codepoint at end of buffer
        }
        if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        out.append(buf.data() + i, need);
        i += need;
    }
    buf.erase(0, i);
    return out;
}

std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

bool parse_decimal_size(std::string_view sv, size_t& out) {
    const std::string trimmed = trim_ws(sv);
    if (trimmed.empty()) return false;
    size_t val = 0;
    for (char c : trimmed) {
        if (c < '0' || c > '9') return false;
        const size_t d = static_cast<size_t>(c - '0');
        if (val > (std::numeric_limits<size_t>::max() - d) / 10u) return false;
        val = val * 10u + d;
    }
    out = val;
    return true;
}

bool allowed_loopback_host(std::string_view value) {
    const auto colon = value.find(':');
    const auto name = value.substr(0, colon);
    if (name != "127.0.0.1" && to_lower_ascii(name) != "localhost") return false;
    if (colon == std::string_view::npos) return true;
    const auto digits = value.substr(colon + 1);
    size_t port = 0;
    return digits.find_first_not_of("0123456789") == std::string_view::npos &&
           parse_decimal_size(digits, port) && port > 0 && port <= 65535;
}

bool parse_hex_size(std::string_view sv, size_t& out) {
    const std::string trimmed = trim_ws(sv);
    if (trimmed.empty()) return false;
    size_t val = 0;
    for (char c : trimmed) {
        size_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<size_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<size_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<size_t>(10 + (c - 'A'));
        else return false;
        if (val > (std::numeric_limits<size_t>::max() - d) / 16u) return false;
        val = (val << 4u) | d;
    }
    out = val;
    return true;
}

struct ChunkedDecoder {
    enum class State : uint8_t { SizeLine, Data, DataCrlf, Trailers, Done };
    State state{State::SizeLine};
    size_t current_chunk_rem{0};
    size_t trailer_bytes{0};
    size_t max_bytes{kMaxHttpBodyBytes};

    HttpReadStatus feed(std::string_view in, size_t& consumed, std::string& out_body, std::string* err) {
        consumed = 0;
        while (state != State::Done) {
            if (state == State::SizeLine) {
                const std::string_view rem = in.substr(consumed);
                const size_t crlf = rem.find("\r\n");
                if (crlf == std::string_view::npos) {
                    if (rem.size() > 4096u) {
                        if (err) *err = "chunk size line too long";
                        return HttpReadStatus::BadRequest;
                    }
                    return HttpReadStatus::Incomplete;
                }
                const std::string_view line = rem.substr(0, crlf);
                const size_t semi = line.find(';');
                const std::string_view size_part = (semi == std::string_view::npos) ? line : line.substr(0, semi);
                size_t chunk_size = 0;
                if (!parse_hex_size(size_part, chunk_size)) {
                    if (err) *err = "invalid chunk size";
                    return HttpReadStatus::BadRequest;
                }
                consumed += crlf + 2u;
                if (chunk_size == 0) {
                    trailer_bytes = 0;
                    state = State::Trailers;
                } else {
                    if (chunk_size > max_bytes || out_body.size() > max_bytes - chunk_size) {
                        if (err) *err = "request body exceeds maximum allowed size";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                    current_chunk_rem = chunk_size;
                    state = State::Data;
                }
            } else if (state == State::Data) {
                const size_t avail = in.size() - consumed;
                if (avail == 0) return HttpReadStatus::Incomplete;
                const size_t take = std::min(avail, current_chunk_rem);
                out_body.append(in.data() + consumed, take);
                consumed += take;
                current_chunk_rem -= take;
                if (current_chunk_rem == 0) {
                    state = State::DataCrlf;
                }
            } else if (state == State::DataCrlf) {
                const size_t avail = in.size() - consumed;
                if (avail < 2u) {
                    if (avail == 1u && in[consumed] != '\r') {
                        if (err) *err = "missing CRLF after chunk payload";
                        return HttpReadStatus::BadRequest;
                    }
                    return HttpReadStatus::Incomplete;
                }
                if (in[consumed] != '\r' || in[consumed + 1u] != '\n') {
                    if (err) *err = "missing CRLF after chunk payload";
                    return HttpReadStatus::BadRequest;
                }
                consumed += 2u;
                state = State::SizeLine;
            } else if (state == State::Trailers) {
                const std::string_view rem = in.substr(consumed);
                const size_t crlf = rem.find("\r\n");
                if (crlf == std::string_view::npos) {
                    if (trailer_bytes + rem.size() > kMaxHttpHeaderBytes) {
                        if (err) *err = "chunked trailers too large";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                    return HttpReadStatus::Incomplete;
                }
                consumed += crlf + 2u;
                if (crlf == 0) {
                    state = State::Done;
                } else {
                    trailer_bytes += crlf + 2u;
                    if (trailer_bytes > kMaxHttpHeaderBytes) {
                        if (err) *err = "chunked trailers too large";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                }
            }
        }
        return HttpReadStatus::Ok;
    }
};

compat::ssize_t recv_with_timeout(socket_t fd,
                                  char* buf,
                                  size_t cap,
                                  int idle_timeout_ms,
                                  std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max(),
                                  bool* out_timed_out = nullptr) {
    using Clock = std::chrono::steady_clock;
    if (out_timed_out) *out_timed_out = false;
    const auto start = Clock::now();
    while (!g_stop.load(std::memory_order_acquire)) {
        const auto now = Clock::now();
        int wait_ms = 250;
        if (idle_timeout_ms > 0) {
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
            if (elapsed_ms >= idle_timeout_ms) {
                if (out_timed_out) *out_timed_out = true;
                errno = ETIMEDOUT;
                return -1;
            }
            const int rem = static_cast<int>(idle_timeout_ms - elapsed_ms);
            wait_ms = std::min(wait_ms, std::max(1, rem));
        }
        if (deadline != Clock::time_point::max()) {
            if (now >= deadline) {
                if (out_timed_out) *out_timed_out = true;
                errno = ETIMEDOUT;
                return -1;
            }
            const auto rem_d = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            wait_ms = std::min(wait_ms, std::max(1, static_cast<int>(std::min<int64_t>(rem_d, 60000))));
        }
        const int prc = compat::socket_poll_read(fd, wait_ms);
        if (prc == 0) continue;
        if (prc < 0) {
            if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
            return -1;
        }
        const compat::ssize_t n = compat::socket_recv(fd, buf, cap, 0);
        if (n < 0) {
            const int serr = compat::socket_last_error();
            if (compat::socket_err_is_eintr(serr)) continue;
            if (compat::socket_err_is_wouldblock(serr)) continue;
            return -1;
        }
        return n;
    }
    errno = EINTR;
    return -1;
}

// Single-pass O(T) prefix hint extraction directly from encode_chat turn boundaries
// (eliminates O(T^2) repeated full-history re-tokenization and supports Anthropic cache_control breakpoints).
void compute_prefix_hints_from_boundaries(const std::vector<tokenizer::ChatMessage>& msgs,
                                          bool tools_enabled,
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
    // followed by one boundary per message in order.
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
        const size_t pre_last_bidx = tools_offset + (msgs.size() - 2u);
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

bool is_valid_http_header_name(std::string_view name) {
    if (name.empty()) return false;
    for (unsigned char c : name) {
        // RFC 9110 token characters (strictly rejects space, tab, CR, LF, CTLs, separators)
        if (c <= 0x20u || c >= 0x7Fu || c == '(' || c == ')' || c == '<' || c == '>' ||
            c == '@' || c == ',' || c == ';' || c == ':' || c == '\\' || c == '"' ||
            c == '/' || c == '[' || c == ']' || c == '?' || c == '=' || c == '{' || c == '}') {
            return false;
        }
    }
    return true;
}

enum class GeminiRoute : uint8_t { Other, Invalid, List, Get, Count, Generate, Stream };

GeminiRoute gemini_route(const HttpRequest& req) {
    std::string_view path = req.path;
    constexpr std::string_view prefix = "/v1beta/models";
    if (path == prefix && req.method == "GET") return GeminiRoute::List;
    if (!path.starts_with("/v1beta/")) return GeminiRoute::Other;
    if (!path.starts_with("/v1beta/models/")) return GeminiRoute::Invalid;
    path.remove_prefix(prefix.size() + 1);
    const auto colon = path.find(':');
    const auto model = path.substr(0, colon);
    if (model.empty() || model.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") != path.npos)
        return GeminiRoute::Invalid;
    if (colon == path.npos) return req.method == "GET" ? GeminiRoute::Get : GeminiRoute::Invalid;
    if (req.method != "POST") return GeminiRoute::Invalid;
    const auto action = path.substr(colon + 1);
    if (action == "generateContent") return GeminiRoute::Generate;
    if (action == "streamGenerateContent") return GeminiRoute::Stream;
    if (action == "countTokens") return GeminiRoute::Count;
    return GeminiRoute::Invalid;
}

bool parse_gemini_query(std::string_view query, HttpRequest& req) {
    while (!query.empty()) {
        const auto amp = query.find('&');
        const auto pair = query.substr(0, amp);
        if (pair == "alt=sse") req.gemini_sse = true;
        if (pair.starts_with("key=")) {
            req.query_key.clear();
            for (size_t i = 4; i < pair.size(); ++i) {
                if (pair[i] == '%') {
                    if (i + 2 >= pair.size()) return false;
                    unsigned byte = 0;
                    const char* end = pair.data() + i + 3;
                    const auto parsed = std::from_chars(end - 2, end, byte, 16);
                    if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
                    req.query_key.push_back(static_cast<char>(byte));
                    i += 2;
                } else {
                    req.query_key.push_back(pair[i] == '+' ? ' ' : pair[i]);
                }
            }
        }
        if (amp == query.npos) break;
        query.remove_prefix(amp + 1);
    }
    return true;
}

bool is_public_unauthenticated_endpoint(const HttpRequest& req) {
    if (req.method == "OPTIONS") return true;
    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) return true;
    return false;
}

}  // namespace

bool parse_http_headers(std::string_view raw_headers, HttpRequest& req, std::string* err) {
    req = HttpRequest{};
    if (raw_headers.empty()) {
        if (err) *err = "empty HTTP request";
        return false;
    }

    const size_t line_end = raw_headers.find("\r\n");
    const std::string_view req_line =
        (line_end == std::string_view::npos) ? raw_headers : raw_headers.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) {
        if (err) *err = "malformed HTTP request line";
        return false;
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1u);
    if (sp2 == std::string_view::npos || sp2 <= sp1 + 1u) {
        if (err) *err = "malformed HTTP request line";
        return false;
    }
    const std::string_view version = req_line.substr(sp2 + 1u);
    if (version.size() < 5u || version.substr(0, 5u) != "HTTP/" || version.find(' ') != std::string_view::npos) {
        if (err) *err = "invalid HTTP version";
        return false;
    }

    req.method = std::string(req_line.substr(0, sp1));
    req.path = std::string(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
    if (const size_t q = req.path.find('?'); q != std::string::npos) {
        const bool valid = !req.path.starts_with("/v1beta/") ||
                           parse_gemini_query(std::string_view(req.path).substr(q + 1), req);
        req.path.resize(q);
        if (!valid) {
            if (err) *err = "invalid query encoding";
            return false;
        }
    }
    req.http_version = std::string(version);

    bool has_host = false;
    bool has_transfer_encoding = false;
    size_t pos = (line_end == std::string_view::npos) ? raw_headers.size() : line_end + 2u;
    while (pos < raw_headers.size()) {
        size_t next = raw_headers.find("\r\n", pos);
        if (next == std::string_view::npos) next = raw_headers.size();
        const std::string_view line = raw_headers.substr(pos, next - pos);
        pos = (next == raw_headers.size()) ? raw_headers.size() : next + 2u;
        if (line.empty()) break;

        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            if (err) *err = "malformed HTTP header line";
            return false;
        }
        const std::string_view raw_key = line.substr(0, colon);
        if (!is_valid_http_header_name(raw_key)) {
            if (err) *err = "invalid HTTP header name (whitespace or illegal character before ':')";
            return false;
        }
        const std::string key = to_lower_ascii(raw_key);
        const std::string val = trim_ws(line.substr(colon + 1u));

        if (key == "host") {
            req.loopback_host_allowed = !has_host && allowed_loopback_host(val);
            has_host = true;
        } else if (key == "content-length") {
            size_t cl = 0;
            if (!parse_decimal_size(val, cl)) {
                if (err) *err = "invalid Content-Length header";
                return false;
            }
            if (req.has_content_length && req.content_length != cl) {
                if (err) *err = "conflicting Content-Length headers";
                return false;
            }
            req.has_content_length = true;
            req.content_length = cl;
        } else if (key == "transfer-encoding") {
            if (has_transfer_encoding) {
                if (err) *err = "duplicate Transfer-Encoding header not allowed";
                return false;
            }
            has_transfer_encoding = true;
            // Strictly accept only single coding `chunked` (reject unknown/non-final TE codings).
            const std::string te_tok = to_lower_ascii(val);
            if (te_tok != "chunked") {
                if (err) *err = "unsupported or non-final Transfer-Encoding (only 'chunked' is supported)";
                return false;
            }
            req.chunked = true;
        } else if (key == "expect") {
            if (iequals_ascii(val, "100-continue")) {
                req.expect_continue = true;
            }
        } else if (key == "authorization") {
            req.authorization = val;
        } else if (key == "x-api-key") {
            req.x_api_key = val;
        } else if (key == "x-goog-api-key") {
            req.x_goog_api_key = val;
        } else if (key == "anthropic-version") {
            req.anthropic_version = val;
        } else if (key == "anthropic-beta") {
            req.anthropic_beta = val;
        } else if (key == "content-type") {
            req.content_type = val;
        }
    }

    // RFC 9112 §6.3: reject requests carrying both Content-Length and Transfer-Encoding (smuggling).
    if (req.has_content_length && has_transfer_encoding) {
        if (err) *err = "conflicting Content-Length and Transfer-Encoding headers";
        return false;
    }

    return true;
}

HttpReadStatus decode_chunked_body(std::string_view raw,
                                   std::string& out_body,
                                   size_t max_bytes,
                                   size_t* bytes_consumed,
                                   std::string* err) {
    out_body.clear();
    ChunkedDecoder dec;
    dec.max_bytes = max_bytes;
    size_t consumed = 0;
    const HttpReadStatus st = dec.feed(raw, consumed, out_body, err);
    if (bytes_consumed) *bytes_consumed = consumed;
    return st;
}

HttpReadStatus read_http_request(socket_t fd,
                                 HttpRequest& req,
                                 int idle_timeout_ms,
                                 size_t max_body_bytes,
                                 std::string* err,
                                 const ServerConfig* auth_cfg,
                                 int total_header_timeout_ms,
                                 int total_body_timeout_ms) {
    using Clock = std::chrono::steady_clock;
    req = HttpRequest{};
    std::string raw;
    raw.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;

    const auto hdr_deadline = (total_header_timeout_ms > 0)
                                  ? (Clock::now() + std::chrono::milliseconds(total_header_timeout_ms))
                                  : Clock::time_point::max();

    while (hdr_end == std::string::npos) {
        bool timed_out = false;
        const compat::ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), idle_timeout_ms, hdr_deadline, &timed_out);
        if (n <= 0) {
            if (timed_out) {
                if (err) *err = "timed out reading HTTP headers";
                return HttpReadStatus::RequestTimeout;
            }
            if (err) *err = "connection closed reading headers";
            return HttpReadStatus::IoError;
        }
        raw.append(tmp, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHttpHeaderBytes) {
            if (err) *err = "HTTP headers too large";
            return HttpReadStatus::PayloadTooLarge;
        }
    }
    if (hdr_end > kMaxHttpHeaderBytes) {
        if (err) *err = "HTTP headers too large";
        return HttpReadStatus::PayloadTooLarge;
    }

    if (!parse_http_headers(std::string_view(raw.data(), hdr_end), req, err)) {
        return HttpReadStatus::BadRequest;
    }

    // The listener accepts only validated IPv4 literals. Protect all unauthenticated
    // loopback routes from DNS rebinding, including public health checks.
    if (auth_cfg && !req.loopback_host_allowed && auth_cfg->host.starts_with("127.") &&
        !has_configured_auth(*auth_cfg)) {
        return HttpReadStatus::Forbidden;
    }

    // Enforce authentication right after headers — BEFORE sending 100 Continue or reserving body RAM!
    if (auth_cfg != nullptr && !is_public_unauthenticated_endpoint(req) && !is_http_authorized(req, *auth_cfg)) {
        if (err) *err = "invalid or missing API key";
        return HttpReadStatus::Unauthorized;
    }

    if (!req.chunked && req.has_content_length && req.content_length > max_body_bytes) {
        if (err) *err = "request body exceeds maximum allowed size";
        return HttpReadStatus::PayloadTooLarge;
    }

    std::string leftover = raw.substr(hdr_end + 4u);

    if (req.expect_continue) {
        const bool need_more_body =
            req.chunked || (req.has_content_length && leftover.size() < req.content_length);
        if (need_more_body) {
            if (!send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
                if (err) *err = "failed sending 100 Continue";
                return HttpReadStatus::IoError;
            }
        }
    }

    const auto body_deadline = (total_body_timeout_ms > 0)
                                   ? (Clock::now() + std::chrono::milliseconds(total_body_timeout_ms))
                                   : Clock::time_point::max();

    if (req.chunked) {
        ChunkedDecoder dec;
        dec.max_bytes = max_body_bytes;
        req.body.clear();
        std::string buf = std::move(leftover);
        while (true) {
            size_t consumed = 0;
            const HttpReadStatus st = dec.feed(buf, consumed, req.body, err);
            if (consumed > 0) buf.erase(0, consumed);
            if (st != HttpReadStatus::Incomplete) return st;
            bool timed_out = false;
            const compat::ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), idle_timeout_ms, body_deadline, &timed_out);
            if (n <= 0) {
                if (timed_out) {
                    if (err) *err = "timed out reading chunked request body";
                    return HttpReadStatus::RequestTimeout;
                }
                if (err) *err = "connection closed reading chunked body";
                return HttpReadStatus::IoError;
            }
            buf.append(tmp, static_cast<size_t>(n));
        }
    }

    if (req.has_content_length && req.content_length > 0) {
        req.body = std::move(leftover);
        // Cap initial reserve to 64 KiB so a slow/untrusted Content-Length header cannot immediately commit 32 MiB.
        req.body.reserve(std::min<size_t>(req.content_length, 65536u));
        while (req.body.size() < req.content_length) {
            const size_t need = req.content_length - req.body.size();
            bool timed_out = false;
            const compat::ssize_t n =
                recv_with_timeout(fd, tmp, std::min(sizeof(tmp), need), idle_timeout_ms, body_deadline, &timed_out);
            if (n <= 0) {
                if (timed_out) {
                    if (err) *err = "timed out reading request body";
                    return HttpReadStatus::RequestTimeout;
                }
                if (err) *err = "connection closed reading request body";
                return HttpReadStatus::IoError;
            }
            req.body.append(tmp, static_cast<size_t>(n));
        }
        if (req.body.size() > req.content_length) {
            req.body.resize(req.content_length);
        }
    } else {
        req.body.clear();
    }
    return HttpReadStatus::Ok;
}

void secure_wipe_string(std::string& s) {
    if (!s.empty()) {
#ifdef _WIN32
        ::SecureZeroMemory(s.data(), s.size());
#elif defined(__GLIBC__) || defined(__linux__) || defined(__FreeBSD__) || defined(__OpenBSD__)
        ::explicit_bzero(s.data(), s.size());
#else
        volatile char* p = const_cast<volatile char*>(s.data());
        for (size_t i = 0; i < s.size(); ++i) p[i] = 0;
#endif
    }
    s.clear();
}

void request_server_stop() {
    g_stop.store(true, std::memory_order_release);
}

bool is_http_authorized(const HttpRequest& req, const ServerConfig& cfg) {
    if (!has_configured_auth(cfg)) return true;

    std::string_view bearer_tok;
    bool has_bearer = false;
    if (req.authorization.size() > 7u &&
        iequals_ascii(std::string_view(req.authorization).substr(0, 7u), "Bearer ")) {
        bearer_tok = std::string_view(req.authorization).substr(7u);
        has_bearer = true;
    }

    bool matched = false;
    auto check_key = [&](std::string_view key) {
        if (key.empty()) return;
        if (has_bearer && constant_time_eq(bearer_tok, key)) matched = true;
        if (req.path.starts_with("/v1beta/")) {
            if (!req.x_goog_api_key.empty() && constant_time_eq(req.x_goog_api_key, key)) matched = true;
            if (!req.query_key.empty() && constant_time_eq(req.query_key, key)) matched = true;
        }
        if (!req.x_api_key.empty() && constant_time_eq(req.x_api_key, key)) matched = true;
    };
    check_key(cfg.api_key);
    for (const auto& k : cfg.api_keys) {
        check_key(k);
    }
    return matched;
}

bool is_client_disconnected(socket_t fd) {
    return compat::socket_is_disconnected(fd);
}

namespace {

struct GenerationParams {
    std::string req_id;
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<RawImagePayload> images;
    tokenizer::ChatOptions chat_opts;
    ToolParamSchemas tool_schemas;
    bool tools_enabled{false};
    bool preserve_tool_thinking{false};
    uint32_t max_tokens{4096};
    SamplingParams sampling;
    std::vector<std::string> stop_sequences;
    std::unique_ptr<JsonGrammarRunner> grammar_runner;
    std::unique_ptr<ToolChoiceRunner> tool_choice_runner;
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

bool idle_think_compact_enabled() {
    if (const char* env = std::getenv("EXTENSA_IDLE_THINK_COMPACT"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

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
    std::string err;
    std::optional<PendingThinkCompact> pending_compact;
};

uint64_t next_random_seed() {
    static thread_local std::mt19937_64 seed_rng{std::random_device{}()};
    return seed_rng() ^ (g_req_seq.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
}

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

std::string format_metrics_json(const ServeEngine*, const ServerConfig&, double, const ServeEngineStats&,
                                bool sleep_failed, const std::string& capabilities);

std::string capability_fields(const ServeEngineStats& stats) {
    const auto number = [](std::optional<uint32_t> value) {
        return value ? std::to_string(*value) : std::string("null");
    };
    const auto cap = number(stats.kv_vram_cap_pages);
    return R"(,"kv_vram_cap_pages":)" + cap +
           R"(,"capabilities":{"version":1,"kv_vram_cap_pages":)" + cap +
           R"(,"kv_page_tokens":)" + number(stats.kv_page_tokens) + "}";
}

struct MetricsSnapshot {
    int status{200};
    const char* reason{"OK"};
    std::string body;
    std::string models;
};

// Only the GPU owner formats snapshots or touches engine state. Readers hold a
// reference through send, so slow clients cannot block the next publication.
struct Metrics {
    const ServerHooks& hooks;
    const ServerConfig& cfg;
    std::atomic<std::shared_ptr<const MetricsSnapshot>> snapshot{};
    double hit_ratio{-1};
    ServeEngineStats stats{};
    uint64_t previous_evictions{0};
    std::chrono::steady_clock::time_point next_update{};

    void publish(bool sleep_failed = false) {
        // A subsequent wake can choose a different cap. Never reuse stale stats.
        const bool available = !sleep_failed && (!hooks.is_awake || hooks.is_awake());
        const ServeEngine* eng = available && hooks.peek_engine ? hooks.peek_engine() : nullptr;
        if (eng && !eng->valid()) eng = nullptr;
        stats = eng ? eng->stats() : ServeEngineStats{};
        const auto capabilities = capability_fields(eng && eng->is_cuda_healthy() ? stats : ServeEngineStats{});
        auto next = std::make_shared<MetricsSnapshot>(MetricsSnapshot{
            sleep_failed ? 503 : 200,
            sleep_failed ? "Service Unavailable" : "OK",
            format_metrics_json(eng, cfg, hit_ratio, stats, sleep_failed, capabilities),
            R"({"object":"list","data":[{"id":")" + json_escape(cfg.model_id) +
                R"(","object":"model","owned_by":"extensa","max_model_len":)" +
                std::to_string(cfg.max_ctx) + capabilities + "}]}",
        });
        snapshot.store(std::move(next), std::memory_order_release);
        next_update = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    }
};

// Sends SSE comment keepalives while prefill blocks the GPU owner thread, so clients and proxies with
// idle timeouts do not drop a long-prefill stream. The worker is the only socket writer until finish()
// joins it; its mutex also serializes the owner's disconnect probes (the Windows probe toggles FIONBIO),
// so two threads never touch the fd at once. A failed keepalive send reports the client as gone.
class SseKeepalive {
public:
    SseKeepalive(socket_t fd, uint32_t interval_ms) : fd_(fd), interval_(interval_ms) {
        if (!interval_ms) return;
        try {
            worker_ = std::thread([this] { run(); });
        } catch (...) {
            // HTTP 200 is committed. Prefill can continue without heartbeats.
            std::fprintf(stderr, "[extensa-srv] could not start SSE keepalive worker\n");
        }
    }
    SseKeepalive(const SseKeepalive&) = delete;
    SseKeepalive& operator=(const SseKeepalive&) = delete;
    ~SseKeepalive() { finish(); }

    bool finish() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        return !send_failed_;
    }

    bool client_gone() {
        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        return lk.owns_lock() && (send_failed_ || is_client_disconnected(fd_));
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!cv_.wait_for(lk, interval_, [this] { return stop_; })) {
            if (g_stop.load(std::memory_order_acquire)) return;
            if (!send_chunked_frame(fd_, ": keepalive\n\n")) {
                send_failed_ = true;
                return;
            }
        }
    }

    socket_t fd_;
    std::chrono::milliseconds interval_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_{false};
    bool send_failed_{false};
    std::thread worker_;
};

// Shared prefill + speculative/token decode + cancellation + stop-filter + incremental tool-call core.
void run_generation(socket_t fd,
                    GenerationParams& params,
                    ServeEngine& engine,
                    const tokenizer::TiktokenTokenizer& tok,
                    const GenerationCallbacks& cb,
                    GenerationResult& res, Metrics& metrics) {
    res = GenerationResult{};

    std::vector<uint32_t> turn_bounds;
    std::vector<uint32_t> priority_bounds;
    const auto prompt_ids = tok.encode_chat(params.messages, params.chat_opts, &turn_bounds, &priority_bounds);
    if (prompt_ids.empty() || prompt_ids.size() >= engine.max_ctx()) {
        res.prompt_invalid = true;
        res.err = "prompt empty or exceeds context length";
        return;
    }

    uint32_t sys_prefix_hint = 0;
    std::vector<uint32_t> extra_ckpt_hints;
    compute_prefix_hints_from_boundaries(params.messages, params.tools_enabled,
                                         static_cast<uint32_t>(prompt_ids.size()),
                                         turn_bounds, priority_bounds,
                                         sys_prefix_hint, extra_ckpt_hints);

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
            if (g_stop.load(std::memory_order_acquire)) return true;
            auto* c = static_cast<SocketCancelCtx*>(p);
            if (!c->disconnected)
                c->disconnected = c->keepalive ? c->keepalive->client_gone() : is_client_disconnected(c->fd);
            return c->disconnected;
        },
        &cancel_ctx,
    };

    // Let each protocol terminate a live stream with its normal error frame.
    auto shutting_down = [&]() {
        if (cancel_ctx.disconnected || !g_stop.load(std::memory_order_acquire)) return false;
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

    const int32_t eos_id = tok.eos_token_id();
    const int32_t eot_id = tok.eot_token_id();
    const int32_t think_start_id = tok.special_id("<think>");
    const int32_t think_end_id = tok.special_id("</think>");
    bool in_think = (params.chat_opts.reasoning_effort != "off" && think_start_id >= 0);
    bool saw_think_end = false;
    uint32_t think_span_tokens = 0;

    // Keep <think>...</think> unconstrained; activate grammar / tool_choice on first token after </think>.
    if (params.grammar_runner) {
        params.grammar_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }
    if (params.tool_choice_runner) {
        params.tool_choice_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }

    const int32_t tool_call_open_id =
        params.tools_enabled ? tok.special_id("<tool_call>") : -1;
    const int32_t tool_call_close_id =
        params.tools_enabled ? tok.special_id("</tool_call>") : -1;
    StreamingToolCallParser tool_parser(params.tools_enabled ? &params.tool_schemas : nullptr);
    StopSequenceFilter stop_filter(std::move(params.stop_sequences));
    std::vector<ToolStreamEvent> tool_events;
    bool in_tool = false;
    bool saw_any_tool_open = false;
    bool stopped_by_disable_parallel = false;
    std::string utf8_pending;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    res.stop_reason = StopReasonKind::MaxTokens;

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

    auto emit_generated_tok = [&](int32_t next_tok) -> bool {
        generated.push_back(next_tok);
        if (params.grammar_runner) {
            (void) params.grammar_runner->accept_token(next_tok);
        }
        if (params.tool_choice_runner) {
            (void) params.tool_choice_runner->accept_token(next_tok);
        }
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
                    std::string safe_out;
                    const bool matched_stop = stop_filter.push(utf8_pending, safe_out);
                    utf8_pending.clear();
                    if (!safe_out.empty() && !emit_delta_text(/*is_reasoning=*/false, safe_out)) return false;
                    if (matched_stop) {
                        res.stop_reason = StopReasonKind::StopSequence;
                        res.matched_stop_sequence = stop_filter.matched_stop();
                        res.has_matched_stop = true;
                        return false;
                    }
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
            std::string safe_out;
            const bool matched_stop = stop_filter.push(ready, safe_out);
            if (!safe_out.empty() && !emit_delta_text(/*is_reasoning=*/false, safe_out)) {
                return false;
            }
            if (matched_stop) {
                res.stop_reason = StopReasonKind::StopSequence;
                res.matched_stop_sequence = stop_filter.matched_stop();
                res.has_matched_stop = true;
                return false;
            }
        }
        return true;
    };

    if (max_tokens > 0 && !cancel_check.is_cancelled()) {
        int32_t cur_tok = -1;
        if (!engine.sample_next(params.sampling, generated, cur_tok, res.err,
                                params.grammar_runner.get(), params.tool_choice_runner.get())) {
            res.stop_reason = StopReasonKind::Error;
        } else if (cur_tok == eos_id || cur_tok == eot_id) {
            res.stop_reason = StopReasonKind::Eos;
        } else if (emit_generated_tok(cur_tok)) {
            std::vector<int32_t> step_toks;
            const DecodeStepFn decode_step = decode_step_hook_for(engine.ctx);
            while (generated.size() < max_tokens && res.client_alive) {
                if (std::chrono::steady_clock::now() >= metrics.next_update) metrics.publish();
                if (cancel_check.is_cancelled()) {
                    if (shutting_down()) return;
                    // Only the poll after a fully emitted step qualifies. A failed send exits the loop.
                    res.cancel_decode(engine, !step_toks.empty() && params.images.empty() && !g_stop.load(),
                                      prompt_ids, generated, res.err);
                    break;
                }
                if (engine.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!engine.speculative_step(cur_tok, rem, params.sampling, generated, step_toks, res.err,
                                                 params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    bool stop_now = false;
                    for (int32_t t : step_toks) {
                        if (t == eos_id || t == eot_id) {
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
                } else if (decode_step != nullptr) {
                    if (!decode_step(engine.ctx, cur_tok, params.sampling, generated, cur_tok, res.err,
                                     params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (cur_tok == eos_id || cur_tok == eot_id) {
                        res.stop_reason = StopReasonKind::Eos;
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                } else {
                    if (!engine.forward_token(cur_tok, /*compute_logits=*/true, res.err)) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (!engine.sample_next(params.sampling, generated, cur_tok, res.err,
                                            params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (cur_tok == eos_id || cur_tok == eot_id) {
                        res.stop_reason = StopReasonKind::Eos;
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                }
            }
        }
    } else if (max_tokens > 0) {
        if (shutting_down()) return;
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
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

    res.completion_tokens = static_cast<uint32_t>(generated.size());
    res.decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    res.spec_rounds = engine.stats().spec_rounds - spec_rounds_before;
    res.spec_accepted = engine.stats().spec_accepted - spec_acc_before;

    // Prepare idle <think>-strip prefix compaction candidate when Qwen4 generated a non-empty
    // <think>...</think> block followed by visible output (and client history doesn't preserve thinking).
    const bool clean_finish =
        res.client_alive && !is_result_dirty(res) &&
        (res.stop_reason == StopReasonKind::Eos || res.stop_reason == StopReasonKind::ToolCalls ||
         res.stop_reason == StopReasonKind::MaxTokens || res.stop_reason == StopReasonKind::StopSequence);
    const bool preserve_tool_loop = params.preserve_tool_thinking && !res.tool_calls.empty();
    if (idle_think_compact_enabled() && engine.supports_idle_compact() &&
        params.images.empty() && params.chat_opts.add_generation_prompt &&
        tokenizer::qwen4_template_effort(params.chat_opts.reasoning_effort) != "off" &&
        clean_finish && saw_think_end && !in_think && think_span_tokens > 0u &&
        !preserve_tool_loop &&
        think_start_id >= 0 && !prompt_ids.empty() && prompt_ids.back() == think_start_id &&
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
    std::fprintf(stderr,
                 "[extensa-srv] req=%s prompt=%u/%uc (%.1f tok/s) gen=%u (%.2f tok/s%s) finish=%s\n",
                 params.req_id.c_str(), res.prompt_tokens, res.cached_tokens,
                 new_pf_tokens / std::max(res.prefill_sec, 1e-6),
                 res.completion_tokens, res.completion_tokens / std::max(res.decode_sec, 1e-6),
                 res.spec_rounds > 0
                     ? (", dflash2=" +
                        std::to_string(1.0 + static_cast<double>(res.spec_accepted) / res.spec_rounds).substr(0, 4) +
                        "/r")
                           .c_str()
                     : "",
                 stop_reason_log_label(res.stop_reason));
}

bool parse_data_uri_base64_raw(std::string_view uri,
                               std::string& out_mime,
                               std::vector<uint8_t>& out_bytes,
                               std::string& err);

constexpr uint64_t kMaxRequestDecodedImageBytes = 64ull * 1024ull * 1024ull;  // 64 MiB RGB budget per request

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

bool parse_and_validate_openai_sampling(const json::Value& root,
                                        const ServerConfig& cfg,
                                        bool use_max_output_tokens_key,
                                        uint32_t& out_max_tokens,
                                        SamplingParams& out_sampling,
                                        std::string& err) {
    out_max_tokens = cfg.default_max_tokens;
    const json::Value* mt = nullptr;
    if (use_max_output_tokens_key) {
        mt = root.get("max_output_tokens");
        if (!mt || mt->is_null()) mt = root.get("max_tokens");
    } else {
        mt = root.get("max_completion_tokens");
        if (!mt || mt->is_null()) mt = root.get("max_tokens");
    }
    if (mt && !mt->is_null()) {
        if (!mt->is_int()) {
            err = "max_tokens must be a positive integer";
            return false;
        }
        const int64_t v = mt->as_i64(-1);
        if (v <= 0) {
            err = "max_tokens must be a positive integer";
            return false;
        }
        out_max_tokens = static_cast<uint32_t>(
            std::min<int64_t>(v, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));
    }

    out_sampling.seed = next_random_seed();
    out_sampling.temperature = cfg.default_temperature;
    out_sampling.top_p = cfg.default_top_p;
    out_sampling.top_k = cfg.default_top_k;
    out_sampling.repetition_penalty = 1.0f;

    if (const auto* t = root.get("temperature"); t && !t->is_null()) {
        if (!t->is_number()) { err = "temperature must be a number"; return false; }
        const double tv = t->as_f64(-1.0);
        if (!std::isfinite(tv) || tv < 0.0) {
            err = "temperature must be a finite number >= 0";
            return false;
        }
        out_sampling.temperature = static_cast<float>(tv);
    }
    if (const auto* tp = root.get("top_p"); tp && !tp->is_null()) {
        if (!tp->is_number()) { err = "top_p must be a number"; return false; }
        const double tpv = tp->as_f64(-1.0);
        if (!std::isfinite(tpv) || tpv <= 0.0 || tpv > 1.0) {
            err = "top_p must be a finite number in (0, 1]";
            return false;
        }
        out_sampling.top_p = static_cast<float>(tpv);
    }
    if (const auto* tk = root.get("top_k"); tk && !tk->is_null()) {
        if (!tk->is_number()) { err = "top_k must be a number"; return false; }
        const int64_t tkv = tk->as_i64(-1);
        if (tkv < 0 || tkv > std::numeric_limits<int32_t>::max()) {
            err = "top_k must be a non-negative integer";
            return false;
        }
        out_sampling.top_k = static_cast<int32_t>(tkv);
    }
    if (const auto* rp = root.get("repetition_penalty"); rp && !rp->is_null()) {
        if (!rp->is_number()) { err = "repetition_penalty must be a number"; return false; }
        const double rpv = rp->as_f64(-1.0);
        if (!std::isfinite(rpv) || rpv <= 0.0) {
            err = "repetition_penalty must be a finite number > 0";
            return false;
        }
        out_sampling.repetition_penalty = static_cast<float>(rpv);
    }
    if (const auto* sd = root.get("seed"); sd && !sd->is_null()) {
        if (!sd->is_number()) { err = "seed must be an integer"; return false; }
        out_sampling.seed = static_cast<uint64_t>(sd->as_i64(0));
    }
    return true;
}

void handle_chat_completions(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact) {
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "invalid JSON body", cfg.cors_origin);
        return;
    }
    const auto& root = parsed.value;
    const auto* msgs_val = root.get("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "messages array is required", cfg.cors_origin);
        return;
    }

    auto json_id_to_string = [](const json::Value* v, std::string& out) -> bool {
        if (!v || v->is_null()) return false;
        if (v->is_string()) {
            out = v->as_string();
            return true;
        }
        if (v->is_int()) {
            out = std::to_string(v->as_i64());
            return true;
        }
        if (v->is_double()) {
            out = std::to_string(v->as_f64());
            return true;
        }
        return false;
    };

    GenerationParams gen;
    for (const auto& m : msgs_val->as_array()) {
        if (!m.is_object()) continue;
        tokenizer::ChatMessage cm;
        cm.role = m.get("role") ? m.get("role")->as_string_or("user") : "user";
        if (cm.role == "developer") cm.role = "system";
        if (const auto* c = m.get("content")) {
            if (c->is_string()) {
                cm.content = c->as_string();
            } else if (c->is_array()) {
                std::string img_err;
                if (!parse_openai_content_array_raw(*c, cm, gen.images, img_err)) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", img_err, cfg.cors_origin);
                    return;
                }
            }
        }
        if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->as_string();
        } else if (const auto* r = m.get("reasoning"); r && r->is_string()) {
            cm.reasoning_content = r->as_string();
        }
        if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->as_array()) {
                const auto* fn = tc.is_object() ? tc.get("function") : nullptr;
                const auto* name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                const auto* args = (fn && fn->is_object()) ? fn->get("arguments") : nullptr;
                const bool args_present = args && !args->is_null();
                tokenizer::ToolCall call;
                if (!name || !name->is_string() || (args_present && !args->is_string()) ||
                    !tool_call_prompt_args(args_present ? args->as_string() : std::string_view{}, call.args)) {
                    send_error_response(
                        fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                        "invalid tool_calls entry: function.name and a JSON-object string function.arguments are required",
                        cfg.cors_origin);
                    return;
                }
                call.name = name->as_string();
                call.has_id = json_id_to_string(tc.get("id"), call.id);
                cm.tool_calls.push_back(std::move(call));
            }
        }
        if (cm.role == "tool") {
            if (const auto* tcid = m.get("tool_call_id")) {
                cm.has_tool_call_id = json_id_to_string(tcid, cm.tool_call_id);
            } else if (const auto* legacy_id = m.get("id")) {
                cm.has_tool_call_id = json_id_to_string(legacy_id, cm.tool_call_id);
            }
        }
        gen.messages.push_back(std::move(cm));
    }

    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }

    const bool stream = root.get("stream") ? root.get("stream")->as_bool(false) : false;
    {
        std::string samp_err;
        if (!parse_and_validate_openai_sampling(root, cfg, /*use_max_output_tokens_key=*/false,
                                                gen.max_tokens, gen.sampling, samp_err)) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", samp_err, cfg.cors_origin);
            return;
        }
    }

    bool include_stream_usage = true;
    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) {
            include_stream_usage = iu->as_bool(true);
        }
    }

    if (const auto* st = root.get("stop")) {
        if (st->is_string() && !st->as_string().empty()) {
            gen.stop_sequences.push_back(st->as_string());
        } else if (st->is_array()) {
            for (const auto& s : st->as_array()) {
                if (s.is_string() && !s.as_string().empty()) gen.stop_sequences.push_back(s.as_string());
            }
        }
    }

    gen.chat_opts.reasoning_effort = tokenizer::normalize_reasoning_effort(cfg.default_effort);
    if (gen.chat_opts.reasoning_effort.empty()) gen.chat_opts.reasoning_effort = "low";
    if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        if (auto e = tokenizer::normalize_reasoning_effort(re->as_string()); !e.empty()) {
            gen.chat_opts.reasoning_effort = std::move(e);
        }
    }
    if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->get("enable_thinking"); et && !et->as_bool(true)) {
            gen.chat_opts.reasoning_effort = "off";
        }
    }

    // Parse OpenAI `tools`, `tool_choice` ("none"|"auto"|"required"|{"type":"function","function":{"name":...}}),
    // and `parallel_tool_calls`.
    std::vector<std::string> parsed_tools_py;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_tool_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tools must be an array", cfg.cors_origin);
            return;
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw;
            bool ok = raw_top_level_array(body, "tools", raw) && raw.size() == tl->as_array().size();
            for (size_t i = 0; ok && i < raw.size(); ++i) {
                const auto& t = tl->as_array()[i];
                const auto* ty = t.is_object() ? t.get("type") : nullptr;
                const auto* fn = t.is_object() ? t.get("function") : nullptr;
                const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                ok = ty && ty->is_string() && ty->as_string() == "function" &&
                     fn && fn->is_object() && fn_name && fn_name->is_string() && !fn_name->as_string().empty();
                if (ok) {
                    parsed_tools_py.push_back(py_json(raw[i]));
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                }
            }
            if (!ok) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "each tools entry must be {\"type\":\"function\",\"function\":{\"name\":...}}",
                                    cfg.cors_origin);
                return;
            }
            parsed_tool_schemas = extract_tool_param_schemas(*tl);
        }
    }

    ToolChoiceSpec tc_spec;
    if (const auto* choice = root.get("tool_choice"); choice && !choice->is_null()) {
        if (choice->is_string()) {
            const std::string& cs = choice->as_string();
            if (cs == "auto") {
                tc_spec.mode = ToolChoiceMode::Auto;
            } else if (cs == "none") {
                tc_spec.mode = ToolChoiceMode::None;
            } else if (cs == "required") {
                if (declared_tool_names.empty()) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", "tool_choice \"required\" requires non-empty tools",
                                        cfg.cors_origin);
                    return;
                }
                tc_spec.mode = ToolChoiceMode::Required;
                tc_spec.allowed_names = declared_tool_names;
            } else {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "invalid tool_choice (expected \"none\", \"auto\", \"required\", or function object)",
                                    cfg.cors_origin);
                return;
            }
        } else if (choice->is_object()) {
            const auto* ty = choice->get("type");
            const auto* fn = choice->get("function");
            const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
            if (!ty || !ty->is_string() || ty->as_string() != "function" ||
                !fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
                    cfg.cors_origin);
                return;
            }
            if (declared_tool_names.empty() || declared_tool_set.find(fn_name->as_string()) == declared_tool_set.end()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice function \"" + fn_name->as_string() + "\" is not present in tools",
                    cfg.cors_origin);
                return;
            }
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = fn_name->as_string();
            tc_spec.allowed_names = {tc_spec.forced_name};
        } else {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tool_choice must be a string or object",
                                cfg.cors_origin);
            return;
        }
    }

    if (const auto* ptc = root.get("parallel_tool_calls"); ptc && !ptc->is_null()) {
        if (!ptc->is_bool()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "parallel_tool_calls must be a boolean",
                                cfg.cors_origin);
            return;
        }
        tc_spec.disable_parallel = !ptc->as_bool();
    }

    if (tc_spec.mode != ToolChoiceMode::None && !parsed_tools_py.empty()) {
        gen.chat_opts.tools = std::move(parsed_tools_py);
        gen.tool_schemas = std::move(parsed_tool_schemas);
        gen.tools_enabled = true;
    }

    const bool forcing_tool =
        gen.tools_enabled && (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named);
    if (gen.tools_enabled && (forcing_tool || tc_spec.disable_parallel)) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    // Parse OpenAI `response_format` (`json_object` or `json_schema`) for grammar-guided speculation.
    // Note: when `tool_choice` forces a tool call, tool_choice takes precedence so constraints never conflict.
    if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
        const std::string rf_type = rf->get("type") ? rf->get("type")->as_string_or("text") : "text";
        if (rf_type == "json_object") {
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    JsonSchemaGrammar::make_json_object(), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type == "json_schema") {
            const json::Value* schema_val = nullptr;
            if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
                schema_val = js->get("schema");
                if (!schema_val) schema_val = js;
            } else {
                schema_val = rf->get("schema");
            }
            if (!schema_val || !schema_val->is_object()) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "response_format.json_schema.schema object is required",
                                    cfg.cors_origin);
                return;
            }
            JsonSchemaGrammar gram;
            std::string gerr;
            if (!JsonSchemaGrammar::from_json_schema(*schema_val, gram, gerr)) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "invalid json_schema: " + gerr, cfg.cors_origin);
                return;
            }
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    std::move(gram), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type != "text") {
            send_error_response(
                fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                "unsupported response_format.type (expected text, json_object, or json_schema)",
                cfg.cors_origin);
            return;
        }
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    gen.req_id = "chatcmpl-extensa-" + std::to_string(created) + "-" + std::to_string(seq_no);
    const std::string req_id = gen.req_id;
    const uint64_t seed_used = gen.sampling.seed;

    auto make_call_id = [&](size_t idx) {
        return "call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };

    GenerationCallbacks cb;
    bool stream_committed = false;
    if (stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t, uint32_t) -> bool {
            const std::string role_chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, role_chunk);
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            const char* field = is_reasoning ? "reasoning_content" : "content";
            const std::string chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field) + "\":\"" +
                json_escape(text) + "\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, chunk);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"id\":\"" + make_call_id(ev.index) +
                    "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(ev.name) +
                    "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"function\":{\"arguments\":\"" +
                    json_escape(ev.json_delta) + "\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, /*anthropic_format=*/false, 500, "Internal Server Error",
                            "server_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        if (stream) {
            const std::string err_chunk =
                "{\"error\":{\"message\":\"" + json_escape(res.err.empty() ? "generation error" : res.err) +
                "\",\"type\":\"server_error\"}}";
            if (send_sse_chunk(fd, err_chunk)) send_sse_done(fd);
        } else {
            send_error_response(fd, /*anthropic_format=*/false, 500, "Internal Server Error",
                                "server_error", res.err.empty() ? "generation error" : res.err, cfg.cors_origin);
        }
        return;
    }

    std::string finish_reason = "length";
    switch (res.stop_reason) {
        case StopReasonKind::Eos:
        case StopReasonKind::StopSequence: finish_reason = "stop"; break;
        case StopReasonKind::ToolCalls: finish_reason = "tool_calls"; break;
        case StopReasonKind::MaxTokens: finish_reason = "length"; break;
        case StopReasonKind::Error: finish_reason = "error"; break;
        case StopReasonKind::Cancelled: return;
    }

    const std::string usage_json =
        "{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(res.completion_tokens) +
        ",\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(res.reasoning_tokens) + "}" +
        ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(res.cached_tokens) + "}}";
    const std::string sys_fp = "seed-" + std::to_string(seed_used);

    if (stream) {
        std::string final_chunk =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"system_fingerprint\":\"" + sys_fp +
            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]";
        if (include_stream_usage) {
            final_chunk += ",\"usage\":" + usage_json;
        }
        final_chunk += "}";
        send_sse_chunk(fd, final_chunk);
        send_sse_done(fd);
    } else {
        std::string msg_json =
            "{\"role\":\"assistant\",\"content\":" +
            ((res.tool_calls.empty() || !res.full_content.empty()) ? "\"" + json_escape(res.full_content) + "\""
                                                                   : std::string("null"));
        if (!res.tool_calls.empty()) {
            msg_json += ",\"tool_calls\":[";
            for (size_t i = 0; i < res.tool_calls.size(); ++i) {
                if (i > 0) msg_json += ",";
                msg_json += "{\"id\":\"" + make_call_id(i) +
                            "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                            json_escape(res.tool_calls[i].name) + "\",\"arguments\":\"" +
                            json_escape(res.tool_calls[i].arguments_json) + "\"}}";
            }
            msg_json += "]";
        }
        if (!res.full_reasoning.empty()) {
            msg_json += ",\"reasoning_content\":\"" + json_escape(res.full_reasoning) + "\"";
        }
        msg_json += "}";

        const std::string resp =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"system_fingerprint\":\"" + sys_fp +
            "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
            ",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":" + usage_json + "}";
        send_json_response(fd, 200, "OK", resp, cfg.cors_origin);
    }
}

GeminiDefaults gemini_defaults(const ServerConfig& cfg) {
    return {cfg.default_effort, cfg.default_temperature, cfg.default_top_p, cfg.default_top_k, cfg.default_max_tokens};
}

void handle_gemini_count(socket_t fd, const std::string& body, const tokenizer::TiktokenTokenizer& tok,
                         const ServerConfig& cfg) {
    GeminiRequest request;
    std::string err;
    if (!parse_gemini_request(body, gemini_defaults(cfg), request, err, true)) {
        send_json_response(fd, 400, "Bad Request", format_gemini_error(400, err), cfg.cors_origin);
        return;
    }
    const auto ids = tok.encode_chat(request.messages, request.chat_opts);
    send_json_response(fd, 200, "OK", "{\"totalTokens\":" + std::to_string(ids.size()) + "}", cfg.cors_origin);
}

void handle_gemini(InferenceSocket fd, const HttpRequest& req, bool stream, ServeEngine& engine,
                   const tokenizer::TiktokenTokenizer& tok, const ServerConfig& cfg, bool& dirty,
                   Metrics& metrics, std::optional<PendingThinkCompact>& pending) {
    GeminiRequest request;
    std::string err;
    auto bad_request = [&] {
        send_error_response(fd, false, 400, "Bad Request", "", err, cfg.cors_origin);
    };
    if (!parse_gemini_request(req.body, gemini_defaults(cfg), request, err)) return bad_request();

    GenerationParams gen;
    gen.req_id = "gemini-" + std::to_string(g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1);
    gen.preserve_tool_thinking = request.include_thoughts;
    gen.messages = std::move(request.messages);
    gen.images.reserve(request.images.size());
    for (auto& image : request.images) {
        auto& payload = gen.images.emplace_back();
        payload.media_type = std::move(image.media_type);
        payload.bytes = std::move(image.bytes);
    }
    if (!gen.images.empty() && !validate_request_images(gen.images, engine, err)) return bad_request();
    gen.chat_opts = std::move(request.chat_opts);
    gen.tool_schemas = std::move(request.tool_schemas);
    gen.tools_enabled = !gen.chat_opts.tools.empty();
    gen.max_tokens = request.generation.max_tokens;
    gen.sampling.seed = next_random_seed();
    gen.sampling.temperature = request.generation.temperature;
    gen.sampling.top_p = request.generation.top_p;
    gen.sampling.top_k = request.generation.top_k;
    gen.stop_sequences = std::move(request.stop_sequences);
    if (!request.required_names.empty()) {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Required;
        spec.allowed_names = std::move(request.required_names);
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    } else if (request.json_output) {
        JsonSchemaGrammar gram;
        if (request.schema) {
            if (!JsonSchemaGrammar::from_json_schema(*request.schema, gram, err)) return bad_request();
        } else {
            gram = JsonSchemaGrammar::make_json_object();
        }
        gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
            std::move(gram), &tok, tok.eos_token_id(), tok.eot_token_id());
    }

    const bool sse = stream && req.gemini_sse;
    bool array_open = false;
    bool first = true;
    auto emit = [&](const std::string& json, bool final) {
        if (!stream) {
            send_json_response(fd, 200, "OK", json, cfg.cors_origin);
            return true;
        }
        const auto frame = sse ? format_gemini_sse(json) : (first ? "" : ",") + json + (final ? "]" : "");
        first = false;
        return send_chunked_frame(fd, frame) && (!final || send_chunked_eof(fd));
    };
    GenerationCallbacks cb;
    if (stream) {
        cb.on_stream_open = [&] {
            if (sse) {
                if (!fd.sse_open) fd.sse_open = send_str(fd, sse_response_headers(cfg.cors_origin));
                return fd.sse_open;
            }
            array_open = send_str(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" +
                build_security_and_cors_headers(cfg.cors_origin) +
                "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n") && send_chunked_frame(fd, "[");
            return array_open;
        };
        if (sse) cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_text_delta = [&](bool thought, std::string_view delta) {
            if (thought && !request.include_thoughts) return true;
            return emit(format_gemini_response(cfg.model_id, thought ? delta : "", thought ? "" : delta, {}), false);
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) dirty = true;
    else if (res.pending_compact) pending = std::move(res.pending_compact);
    if (res.prompt_invalid) {
        err = res.err;
        return bad_request();
    }
    if (!res.client_alive || res.stop_reason == StopReasonKind::Cancelled) return;
    if (res.prefill_failed || res.stop_reason == StopReasonKind::Error) {
        if (res.err.empty()) res.err = "generation error";
        if (array_open) emit(format_gemini_error(500, res.err), true);
        else send_error_response(fd, false, 500, "Internal Server Error", "", res.err, cfg.cors_origin);
        return;
    }
    // Gemini functionCall.args is a complete Struct, never a partial JSON string.
    const std::string_view thought = !stream && request.include_thoughts ? std::string_view(res.full_reasoning) : "";
    const std::string_view text = stream ? "" : std::string_view(res.full_content);
    emit(format_gemini_response(cfg.model_id, thought, text, res.tool_calls,
        res.stop_reason == StopReasonKind::MaxTokens ? "MAX_TOKENS" : "STOP",
        {res.prompt_tokens, res.completion_tokens, res.cached_tokens, res.reasoning_tokens}), true);
}

void handle_anthropic_count_tokens(socket_t fd,
                                   const std::string& body,
                                   const tokenizer::TiktokenTokenizer& tok,
                                   const ServerConfig& cfg) {
    AnthropicDefaults defaults;
    defaults.model_id = cfg.model_id;
    defaults.reasoning_effort = cfg.default_effort;
    defaults.temperature = cfg.default_temperature;
    defaults.top_p = cfg.default_top_p;
    defaults.top_k = cfg.default_top_k;

    AnthropicRequest areq;
    std::string err_type;
    std::string err_msg;
    if (!parse_anthropic_messages_request(body, defaults, areq, err_type, err_msg, /*require_max_tokens=*/false)) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            err_type.empty() ? "invalid_request_error" : err_type, err_msg, cfg.cors_origin);
        return;
    }
    const auto prompt_ids = tok.encode_chat(areq.messages, areq.chat_opts);
    send_json_response(fd, 200, "OK",
                       "{\"input_tokens\":" + std::to_string(prompt_ids.size()) + "}",
                       cfg.cors_origin);
}

void handle_anthropic_messages(InferenceSocket fd,
                               const std::string& body,
                               ServeEngine& engine,
                               const tokenizer::TiktokenTokenizer& tok,
                               const ServerConfig& cfg,
                               bool& out_engine_dirty,
                               Metrics& metrics,
                               std::optional<PendingThinkCompact>& out_pending_compact) {
    AnthropicDefaults defaults;
    defaults.model_id = cfg.model_id;
    defaults.reasoning_effort = cfg.default_effort;
    defaults.temperature = cfg.default_temperature;
    defaults.top_p = cfg.default_top_p;
    defaults.top_k = cfg.default_top_k;

    AnthropicRequest areq;
    std::string err_type;
    std::string err_msg;
    if (!parse_anthropic_messages_request(body, defaults, areq, err_type, err_msg)) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            err_type.empty() ? "invalid_request_error" : err_type, err_msg, cfg.cors_origin);
        return;
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string msg_id = "msg_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);

    GenerationParams gen;
    gen.req_id = msg_id;
    gen.preserve_tool_thinking = true;
    gen.messages = std::move(areq.messages);
    gen.images.reserve(areq.images.size());
    for (auto& ib : areq.images) {
        RawImagePayload rip;
        rip.media_type = std::move(ib.media_type);
        rip.bytes = std::move(ib.bytes);
        gen.images.push_back(std::move(rip));
    }
    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                                "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }
    gen.chat_opts = std::move(areq.chat_opts);
    gen.tool_schemas = std::move(areq.tool_schemas);
    gen.tools_enabled = !gen.chat_opts.tools.empty();
    gen.max_tokens = areq.max_tokens;
    gen.sampling.seed = next_random_seed();
    gen.sampling.temperature = areq.temperature;
    gen.sampling.top_p = areq.top_p;
    gen.sampling.top_k = areq.top_k;
    gen.stop_sequences = std::move(areq.stop_sequences);

    ToolChoiceSpec tc_spec;
    tc_spec.disable_parallel = areq.tool_choice.disable_parallel_tool_use;
    switch (areq.tool_choice.type) {
        case AnthropicToolChoiceType::Auto:
            tc_spec.mode = ToolChoiceMode::Auto;
            break;
        case AnthropicToolChoiceType::None:
            tc_spec.mode = ToolChoiceMode::None;
            break;
        case AnthropicToolChoiceType::Any:
            tc_spec.mode = ToolChoiceMode::Required;
            tc_spec.allowed_names = areq.tool_names;
            break;
        case AnthropicToolChoiceType::Tool:
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = areq.tool_choice.name;
            tc_spec.allowed_names = {areq.tool_choice.name};
            break;
    }
    const bool need_tc_runner =
        gen.tools_enabled &&
        (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named || tc_spec.disable_parallel);
    if (need_tc_runner) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    auto make_tool_use_id = [&](size_t idx) {
        return "toolu_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };

    AnthropicSseFormatter sse;
    GenerationCallbacks cb;
    bool stream_committed = false;
    if (areq.stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t prompt_tokens, uint32_t cached_tokens) -> bool {
            AnthropicUsage init_usage;
            init_usage.input_tokens = (prompt_tokens >= cached_tokens) ? (prompt_tokens - cached_tokens) : 0u;
            init_usage.output_tokens = 0;
            init_usage.cache_read_input_tokens = cached_tokens;
            init_usage.cache_creation_input_tokens = 0;
            return send_chunked_frame(fd, sse.message_start(msg_id, areq.model, init_usage));
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            const std::string frame = is_reasoning ? sse.thinking_delta(text) : sse.text_delta(text);
            return frame.empty() ? true : send_chunked_frame(fd, frame);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                return send_chunked_frame(fd, sse.tool_use_start(make_tool_use_id(ev.index), ev.name));
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                return send_chunked_frame(fd, sse.tool_use_delta(ev.json_delta));
            }
            if (ev.kind == ToolStreamEvent::Kind::ToolEnd) {
                const std::string frame = sse.close_current_block();
                return frame.empty() ? true : send_chunked_frame(fd, frame);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, /*anthropic_format=*/true, 500, "Internal Server Error",
                            "api_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        const std::string emsg = res.err.empty() ? "generation error" : res.err;
        if (areq.stream) {
            std::string frame = sse.close_current_block();
            frame += "event: error\ndata: " + format_anthropic_error("api_error", emsg) + "\n\n";
            if (send_chunked_frame(fd, frame)) {
                send_chunked_eof(fd);
            }
        } else {
            send_error_response(fd, /*anthropic_format=*/true, 500, "Internal Server Error",
                                "api_error", emsg, cfg.cors_origin);
        }
        return;
    }

    std::string stop_reason = "end_turn";
    switch (res.stop_reason) {
        case StopReasonKind::ToolCalls: stop_reason = "tool_use"; break;
        case StopReasonKind::StopSequence: stop_reason = "stop_sequence"; break;
        case StopReasonKind::MaxTokens: stop_reason = "max_tokens"; break;
        case StopReasonKind::Eos:
        case StopReasonKind::Error:
            stop_reason = "end_turn";
            break;
        case StopReasonKind::Cancelled: return;
    }

    AnthropicUsage final_usage;
    final_usage.input_tokens =
        (res.prompt_tokens >= res.cached_tokens) ? (res.prompt_tokens - res.cached_tokens) : 0u;
    final_usage.output_tokens = res.completion_tokens;
    final_usage.cache_read_input_tokens = res.cached_tokens;
    final_usage.cache_creation_input_tokens = 0;

    if (areq.stream) {
        const std::string tail =
            sse.finish(stop_reason, final_usage, res.matched_stop_sequence, res.has_matched_stop);
        if (send_chunked_frame(fd, tail)) {
            send_chunked_eof(fd);
        }
    } else {
        AnthropicResponseData resp;
        resp.id = msg_id;
        resp.model = areq.model;
        resp.thinking = std::move(res.full_reasoning);
        resp.text = std::move(res.full_content);
        resp.tool_uses.reserve(res.tool_calls.size());
        for (size_t i = 0; i < res.tool_calls.size(); ++i) {
            AnthropicToolUseBlock blk;
            blk.id = make_tool_use_id(i);
            blk.name = res.tool_calls[i].name;
            blk.input_json = res.tool_calls[i].arguments_json;
            resp.tool_uses.push_back(std::move(blk));
        }
        resp.stop_reason = std::move(stop_reason);
        resp.stop_sequence = res.matched_stop_sequence;
        resp.has_stop_sequence = res.has_matched_stop;
        resp.usage = final_usage;
        send_json_response(fd, 200, "OK", format_anthropic_response(resp), cfg.cors_origin);
    }
}

void handle_openai_responses(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact) {
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "invalid JSON body", cfg.cors_origin);
        return;
    }
    const auto& root = parsed.value;

    std::string model = cfg.model_id;
    if (const auto* mv = root.get("model"); mv && mv->is_string() && !mv->as_string().empty()) {
        model = mv->as_string();
    }

    GenerationParams gen;
    if (const auto* inst = root.get("instructions"); inst && !inst->is_null()) {
        if (!inst->is_string()) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "instructions must be a string", cfg.cors_origin);
            return;
        }
        if (!inst->as_string().empty()) {
            tokenizer::ChatMessage sm;
            sm.role = "system";
            sm.content = inst->as_string();
            gen.messages.push_back(std::move(sm));
        }
    }

    const auto* inp = root.get("input");
    if (!inp || inp->is_null()) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input is required", cfg.cors_origin);
        return;
    }
    if (inp->is_string()) {
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = inp->as_string();
        gen.messages.push_back(std::move(um));
    } else if (inp->is_array()) {
        for (const auto& item : inp->as_array()) {
            if (item.is_string()) {
                tokenizer::ChatMessage um;
                um.role = "user";
                um.content = item.as_string();
                gen.messages.push_back(std::move(um));
                continue;
            }
            if (!item.is_object()) continue;
            const std::string itype = item.get("type") ? item.get("type")->as_string_or("message") : "message";
            if (itype == "function_call") {
                const auto* nv = item.get("name");
                const auto* av = item.get("arguments");
                if (!nv || !nv->is_string() || nv->as_string().empty()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "function_call input requires non-empty name", cfg.cors_origin);
                    return;
                }
                tokenizer::ToolCall tc;
                tc.name = nv->as_string();
                if (const auto* cid = item.get("call_id"); cid && cid->is_string()) {
                    tc.id = cid->as_string();
                    tc.has_id = !tc.id.empty();
                } else if (const auto* idv = item.get("id"); idv && idv->is_string()) {
                    tc.id = idv->as_string();
                    tc.has_id = !tc.id.empty();
                }
                const std::string args_str = (av && av->is_string()) ? av->as_string() : std::string{"{}"};
                if (!tool_call_prompt_args(args_str, tc.args)) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "function_call.arguments must be a JSON object string", cfg.cors_origin);
                    return;
                }
                if (!gen.messages.empty() && gen.messages.back().role == "assistant") {
                    gen.messages.back().tool_calls.push_back(std::move(tc));
                } else {
                    tokenizer::ChatMessage am;
                    am.role = "assistant";
                    am.tool_calls.push_back(std::move(tc));
                    gen.messages.push_back(std::move(am));
                }
            } else if (itype == "function_call_output") {
                tokenizer::ChatMessage tm;
                tm.role = "tool";
                if (const auto* cid = item.get("call_id"); cid && cid->is_string()) {
                    tm.tool_call_id = cid->as_string();
                    tm.has_tool_call_id = !tm.tool_call_id.empty();
                }
                if (const auto* ov = item.get("output"); ov && ov->is_string()) {
                    tm.content = ov->as_string();
                }
                gen.messages.push_back(std::move(tm));
            } else if (itype == "reasoning") {
                // Accepted for multi-turn compatibility.
            } else {
                // Default: message item
                tokenizer::ChatMessage cm;
                cm.role = item.get("role") ? item.get("role")->as_string_or("user") : "user";
                if (cm.role == "developer") cm.role = "system";
                if (const auto* cv = item.get("content")) {
                    if (cv->is_string()) {
                        cm.content = cv->as_string();
                    } else if (cv->is_array()) {
                        std::vector<tokenizer::ContentPart> parts;
                        bool has_img = false;
                        for (const auto& part : cv->as_array()) {
                            if (!part.is_object()) continue;
                            const std::string pt = part.get("type") ? part.get("type")->as_string_or("") : "";
                            if (pt == "input_image" || pt == "image_url") {
                                const auto* iu = part.get("image_url");
                                std::string url;
                                if (iu && iu->is_string()) url = iu->as_string();
                                else if (iu && iu->is_object() && iu->get("url") && iu->get("url")->is_string()) {
                                    url = iu->get("url")->as_string();
                                } else {
                                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                                        "input_image requires image_url", cfg.cors_origin);
                                    return;
                                }
                                RawImagePayload payload;
                                std::string uerr;
                                if (!parse_data_uri_base64_raw(url, payload.media_type, payload.bytes, uerr)) {
                                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                                        uerr, cfg.cors_origin);
                                    return;
                                }
                                gen.images.push_back(std::move(payload));
                                parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
                                has_img = true;
                            } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
                                cm.content += txt->as_string();
                                parts.push_back({tokenizer::ContentPart::Kind::Text, txt->as_string()});
                            }
                        }
                        if (has_img) cm.parts = std::move(parts);
                    }
                }
                gen.messages.push_back(std::move(cm));
            }
        }
    } else {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input must be a string or array", cfg.cors_origin);
        return;
    }
    if (gen.messages.empty()) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input produced no messages", cfg.cors_origin);
        return;
    }

    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }

    const bool stream = root.get("stream") ? root.get("stream")->as_bool(false) : false;
    {
        std::string samp_err;
        if (!parse_and_validate_openai_sampling(root, cfg, /*use_max_output_tokens_key=*/true,
                                                gen.max_tokens, gen.sampling, samp_err)) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", samp_err, cfg.cors_origin);
            return;
        }
    }

    gen.chat_opts.reasoning_effort = tokenizer::normalize_reasoning_effort(cfg.default_effort);
    if (gen.chat_opts.reasoning_effort.empty()) gen.chat_opts.reasoning_effort = "low";
    if (const auto* rs = root.get("reasoning"); rs && rs->is_object()) {
        if (const auto* ef = rs->get("effort"); ef && ef->is_string()) {
            if (auto e = tokenizer::normalize_reasoning_effort(ef->as_string()); !e.empty()) {
                gen.chat_opts.reasoning_effort = std::move(e);
            }
        }
    } else if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        if (auto e = tokenizer::normalize_reasoning_effort(re->as_string()); !e.empty()) {
            gen.chat_opts.reasoning_effort = std::move(e);
        }
    }

    // Parse OpenAI Responses API `tools` (supports both flat {type:"function", name, description, parameters}
    // and nested {type:"function", function:{name, description, parameters}}).
    std::vector<std::string> parsed_tools_py;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_tool_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "tools must be an array", cfg.cors_origin);
            return;
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw;
            if (!raw_top_level_array(body, "tools", raw) || raw.size() != tl->as_array().size()) {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "failed to parse raw tools array", cfg.cors_origin);
                return;
            }
            for (size_t i = 0; i < tl->as_array().size(); ++i) {
                const auto& t = tl->as_array()[i];
                if (!t.is_object()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "each tools entry must be an object", cfg.cors_origin);
                    return;
                }
                const auto* ty = t.get("type");
                if (!ty || !ty->is_string() || ty->as_string() != "function") {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "only function tools are supported", cfg.cors_origin);
                    return;
                }
                if (const auto* fn = t.get("function"); fn && fn->is_object()) {
                    const auto* fn_name = fn->get("name");
                    if (!fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                            "function tool requires non-empty name", cfg.cors_origin);
                        return;
                    }
                    parsed_tools_py.push_back(py_json(raw[i]));
                    if (const auto* ps = fn->get("parameters"); ps && ps->is_object()) {
                        auto ft = extract_param_schema_types(*ps);
                        if (!ft.empty()) parsed_tool_schemas[fn_name->as_string()] = std::move(ft);
                    }
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                } else {
                    const auto* fn_name = t.get("name");
                    if (!fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                            "function tool requires non-empty name", cfg.cors_origin);
                        return;
                    }
                    std::string desc = (t.get("description") && t.get("description")->is_string())
                                           ? t.get("description")->as_string()
                                           : std::string{};
                    std::string raw_params = "{}";
                    std::vector<std::pair<std::string, std::string>> members;
                    if (raw_object_members(raw[i], members)) {
                        for (auto& [mk, mv] : members) {
                            if (mk == "parameters") raw_params = mv;
                        }
                    }
                    const std::string wrapper =
                        "{\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(fn_name->as_string()) +
                        "\",\"description\":\"" + json_escape(desc) +
                        "\",\"parameters\":" + raw_params + "}}";
                    parsed_tools_py.push_back(py_json(wrapper));
                    if (const auto* ps = t.get("parameters"); ps && ps->is_object()) {
                        auto ft = extract_param_schema_types(*ps);
                        if (!ft.empty()) parsed_tool_schemas[fn_name->as_string()] = std::move(ft);
                    }
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                }
            }
        }
    }

    ToolChoiceSpec tc_spec;
    if (const auto* choice = root.get("tool_choice"); choice && !choice->is_null()) {
        if (choice->is_string()) {
            const std::string& cs = choice->as_string();
            if (cs == "auto") tc_spec.mode = ToolChoiceMode::Auto;
            else if (cs == "none") tc_spec.mode = ToolChoiceMode::None;
            else if (cs == "required") {
                if (declared_tool_names.empty()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "tool_choice \"required\" requires non-empty tools", cfg.cors_origin);
                    return;
                }
                tc_spec.mode = ToolChoiceMode::Required;
                tc_spec.allowed_names = declared_tool_names;
            } else {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "invalid tool_choice", cfg.cors_origin);
                return;
            }
        } else if (choice->is_object()) {
            const auto* nv = choice->get("name");
            if (!nv && choice->get("function") && choice->get("function")->is_object()) {
                nv = choice->get("function")->get("name");
            }
            if (!nv || !nv->is_string() || nv->as_string().empty() ||
                declared_tool_set.find(nv->as_string()) == declared_tool_set.end()) {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "tool_choice function name not found in tools", cfg.cors_origin);
                return;
            }
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = nv->as_string();
            tc_spec.allowed_names = {tc_spec.forced_name};
        }
    }
    if (const auto* ptc = root.get("parallel_tool_calls"); ptc && ptc->is_bool()) {
        tc_spec.disable_parallel = !ptc->as_bool();
    }
    if (tc_spec.mode != ToolChoiceMode::None && !parsed_tools_py.empty()) {
        gen.chat_opts.tools = std::move(parsed_tools_py);
        gen.tool_schemas = std::move(parsed_tool_schemas);
        gen.tools_enabled = true;
    }
    const bool forcing_tool =
        gen.tools_enabled && (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named);
    if (gen.tools_enabled && (forcing_tool || tc_spec.disable_parallel)) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    // Optional structured output: text.format.{type:"json_object"|"json_schema"}
    if (const auto* tx = root.get("text"); tx && tx->is_object()) {
        if (const auto* fmt = tx->get("format"); fmt && fmt->is_object()) {
            const std::string ft = fmt->get("type") ? fmt->get("type")->as_string_or("text") : "text";
            if (ft == "json_object" && !forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    JsonSchemaGrammar::make_json_object(), &tok, tok.eos_token_id(), tok.eot_token_id());
            } else if (ft == "json_schema") {
                const auto* sv = fmt->get("schema");
                if (!sv || !sv->is_object()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "text.format.schema object is required", cfg.cors_origin);
                    return;
                }
                JsonSchemaGrammar gram;
                std::string gerr;
                if (!JsonSchemaGrammar::from_json_schema(*sv, gram, gerr)) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "invalid json_schema: " + gerr, cfg.cors_origin);
                    return;
                }
                if (!forcing_tool) {
                    gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                        std::move(gram), &tok, tok.eos_token_id(), tok.eot_token_id());
                }
            }
        }
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string resp_id = "resp_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);
    const std::string msg_item_id = "msg_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);
    gen.req_id = resp_id;

    auto make_call_id = [&](size_t idx) {
        return "call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };
    auto make_fc_item_id = [&](size_t idx) {
        return "fc_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };
    auto send_resp_sse = [&](std::string_view ev_name, const std::string& data_json) -> bool {
        std::string frame;
        frame.reserve(ev_name.size() + data_json.size() + 20);
        frame += "event: ";
        frame.append(ev_name.data(), ev_name.size());
        frame += "\ndata: ";
        frame += data_json;
        frame += "\n\n";
        return send_chunked_frame(fd, frame);
    };

    bool msg_item_opened = false;
    size_t next_output_index = 0;
    size_t msg_output_index = 0;
    std::vector<size_t> tool_output_indices;
    std::vector<std::string> tool_names_seen;
    std::vector<std::string> tool_args_accum;

    GenerationCallbacks cb;
    bool stream_committed = false;
    if (stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t, uint32_t) -> bool {
            const std::string created_ev =
                "{\"type\":\"response.created\",\"response\":{\"id\":\"" + resp_id +
                "\",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
                ",\"status\":\"in_progress\",\"model\":\"" + json_escape(model) + "\",\"output\":[]}}";
            return send_resp_sse("response.created", created_ev);
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            if (is_reasoning) {
                const std::string ev =
                    "{\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"" + json_escape(text) + "\"}";
                return send_resp_sse("response.reasoning_summary_text.delta", ev);
            }
            if (!msg_item_opened) {
                msg_item_opened = true;
                msg_output_index = next_output_index++;
                const std::string added =
                    "{\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(msg_output_index) +
                    ",\"item\":{\"id\":\"" + msg_item_id +
                    "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}";
                if (!send_resp_sse("response.output_item.added", added)) return false;
                const std::string part =
                    "{\"type\":\"response.content_part.added\",\"item_id\":\"" + msg_item_id +
                    "\",\"output_index\":" + std::to_string(msg_output_index) +
                    ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}";
                if (!send_resp_sse("response.content_part.added", part)) return false;
            }
            const std::string ev =
                "{\"type\":\"response.output_text.delta\",\"item_id\":\"" + msg_item_id +
                "\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"content_index\":0,\"delta\":\"" + json_escape(text) + "\"}";
            return send_resp_sse("response.output_text.delta", ev);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                const size_t oi = next_output_index++;
                if (tool_output_indices.size() <= ev.index) {
                    tool_output_indices.resize(ev.index + 1u, 0);
                    tool_names_seen.resize(ev.index + 1u);
                    tool_args_accum.resize(ev.index + 1u);
                }
                tool_output_indices[ev.index] = oi;
                tool_names_seen[ev.index] = ev.name;
                tool_args_accum[ev.index].clear();
                const std::string added =
                    "{\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(oi) +
                    ",\"item\":{\"id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"" +
                    make_call_id(ev.index) + "\",\"name\":\"" + json_escape(ev.name) + "\",\"arguments\":\"\"}}";
                return send_resp_sse("response.output_item.added", added);
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                const size_t oi = (ev.index < tool_output_indices.size()) ? tool_output_indices[ev.index] : 0u;
                if (ev.index < tool_args_accum.size()) tool_args_accum[ev.index] += ev.json_delta;
                const std::string delta_ev =
                    "{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"output_index\":" + std::to_string(oi) +
                    ",\"delta\":\"" + json_escape(ev.json_delta) + "\"}";
                return send_resp_sse("response.function_call_arguments.delta", delta_ev);
            }
            if (ev.kind == ToolStreamEvent::Kind::ToolEnd) {
                const size_t oi = (ev.index < tool_output_indices.size()) ? tool_output_indices[ev.index] : 0u;
                const std::string args = (ev.index < tool_args_accum.size()) ? tool_args_accum[ev.index] : std::string{"{}"};
                const std::string nm = (ev.index < tool_names_seen.size()) ? tool_names_seen[ev.index] : std::string{};
                const std::string done_args =
                    "{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"output_index\":" + std::to_string(oi) +
                    ",\"arguments\":\"" + json_escape(args) + "\"}";
                if (!send_resp_sse("response.function_call_arguments.done", done_args)) return false;
                const std::string done_item =
                    "{\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(oi) +
                    ",\"item\":{\"id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" +
                    make_call_id(ev.index) + "\",\"name\":\"" + json_escape(nm) +
                    "\",\"arguments\":\"" + json_escape(args) + "\"}}";
                return send_resp_sse("response.output_item.done", done_item);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, false, 500, "Internal Server Error", "server_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        const std::string emsg = res.err.empty() ? "generation error" : res.err;
        if (stream) {
            const std::string fail_ev =
                "{\"type\":\"response.failed\",\"response\":{\"id\":\"" + resp_id +
                "\",\"object\":\"response\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"" +
                json_escape(emsg) + "\"}}}";
            if (send_resp_sse("response.failed", fail_ev)) {
                send_chunked_eof(fd);
            }
        } else {
            send_error_response(fd, false, 500, "Internal Server Error", "server_error", emsg, cfg.cors_origin);
        }
        return;
    }

    const std::string status_str = (res.stop_reason == StopReasonKind::MaxTokens) ? "incomplete" : "completed";
    std::string output_arr = "[";
    bool first_item = true;
    auto push_out_comma = [&]() {
        if (!first_item) output_arr.push_back(',');
        first_item = false;
    };
    if (!res.full_reasoning.empty()) {
        push_out_comma();
        output_arr += "{\"id\":\"rs_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no) +
                      "\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"" +
                      json_escape(res.full_reasoning) + "\"}]}";
    }
    if (!res.full_content.empty() || res.tool_calls.empty()) {
        push_out_comma();
        output_arr += "{\"id\":\"" + msg_item_id +
                      "\",\"type\":\"message\",\"status\":\"" + status_str +
                      "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                      json_escape(res.full_content) + "\",\"annotations\":[]}]}";
    }
    for (size_t i = 0; i < res.tool_calls.size(); ++i) {
        push_out_comma();
        output_arr += "{\"id\":\"" + make_fc_item_id(i) +
                      "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" +
                      make_call_id(i) + "\",\"name\":\"" + json_escape(res.tool_calls[i].name) +
                      "\",\"arguments\":\"" + json_escape(res.tool_calls[i].arguments_json) + "\"}";
    }
    output_arr.push_back(']');

    const std::string usage_json =
        "{\"input_tokens\":" + std::to_string(res.prompt_tokens) +
        ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(res.cached_tokens) +
        "},\"output_tokens\":" + std::to_string(res.completion_tokens) +
        ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) + "}";

    const std::string resp_obj =
        "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
        ",\"status\":\"" + status_str + "\",\"model\":\"" + json_escape(model) +
        "\",\"output\":" + output_arr + ",\"output_text\":\"" + json_escape(res.full_content) +
        "\",\"usage\":" + usage_json + "}";

    if (stream) {
        if (msg_item_opened) {
            const std::string text_done =
                "{\"type\":\"response.output_text.done\",\"item_id\":\"" + msg_item_id +
                "\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"content_index\":0,\"text\":\"" + json_escape(res.full_content) + "\"}";
            (void) send_resp_sse("response.output_text.done", text_done);
            const std::string item_done =
                "{\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"item\":{\"id\":\"" + msg_item_id + "\",\"type\":\"message\",\"status\":\"" + status_str +
                "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                json_escape(res.full_content) + "\",\"annotations\":[]}]}}";
            (void) send_resp_sse("response.output_item.done", item_done);
        }
        const std::string completed_ev =
            "{\"type\":\"response.completed\",\"response\":" + resp_obj + "}";
        if (send_resp_sse("response.completed", completed_ev)) {
            send_chunked_eof(fd);
        }
    } else {
        send_json_response(fd, 200, "OK", resp_obj, cfg.cors_origin);
    }
}

std::string format_double_fixed(double v, int prec) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.*f", prec, std::isfinite(v) ? v : 0.0);
    return std::string(b);
}

std::string format_metrics_json(const ServeEngine* eng, const ServerConfig& cfg, double hit_ratio,
                                const ServeEngineStats& st, bool sleep_failed, const std::string& capabilities) {
    const std::string esc_model = json_escape(cfg.model_id);
    const unsigned long long reqs_total =
        static_cast<unsigned long long>(g_req_seq.load(std::memory_order_relaxed));
    if (sleep_failed) {
        std::string out;
        out.reserve(160 + esc_model.size());
        out += "{\"status\":\"error\",\"error\":\"cuda teardown failed\",\"sleeping\":false,\"model\":\"";
        out += esc_model;
        out += "\",\"max_ctx\":";
        out += std::to_string(cfg.max_ctx);
        out += ",\"requests_total\":";
        out += std::to_string(reqs_total);
        out += capabilities + "}";
        return out;
    }
    if (!eng) {
        std::string out;
        out.reserve(128 + esc_model.size());
        out += "{\"status\":\"sleeping\",\"model\":\"";
        out += esc_model;
        out += "\",\"max_ctx\":";
        out += std::to_string(cfg.max_ctx);
        out += ",\"requests_total\":";
        out += std::to_string(reqs_total);
        out += capabilities + "}";
        return out;
    }
    const auto rc = st.radix;
    const uint64_t exp_tot = st.expert_cache_hits + st.expert_cache_misses;
    const double exp_hr = exp_tot > 0 ? (100.0 * static_cast<double>(st.expert_cache_hits) / exp_tot) : 0.0;
    const uint64_t dec_tot = st.decode_expert_hits + st.decode_expert_misses;
    const double dec_hr = dec_tot > 0 ? (100.0 * static_cast<double>(st.decode_expert_hits) / dec_tot) : 0.0;
    const double avg_al = st.spec_rounds > 0 ? (1.0 + static_cast<double>(st.spec_accepted) / st.spec_rounds) : 0.0;
    const double uniq_mib = static_cast<double>(rc.unique_ram_bytes) / (1024.0 * 1024.0);
    const double logi_mib = static_cast<double>(rc.logical_ram_bytes) / (1024.0 * 1024.0);
    const double saved_mib = std::max(0.0, logi_mib - uniq_mib);
    const double disk_mib = static_cast<double>(rc.disk_bytes) / (1024.0 * 1024.0);
    const double disk_budget_mib = static_cast<double>(rc.disk_budget_bytes) / (1024.0 * 1024.0);

    std::string out;
    out.reserve(1024 + esc_model.size());
    out += "{\"status\":\"awake\",\"model\":\"";
    out += esc_model;
    out += "\",\"cuda_healthy\":";
    out += eng->is_cuda_healthy() ? "true" : "false";
    out += ",\"max_ctx\":";
    out += std::to_string(cfg.max_ctx);
    out += ",\"host_pin_ratio\":";
    out += eng->host_pin_ratio < 0 ? "null" : std::to_string(eng->host_pin_ratio);
    out += capabilities;
    out += ",\"kv_spill_pages\":" + std::to_string(st.kv_spill_pages);
    out += ",\"prefix_cache_hit_ratio\":";
    out += hit_ratio < 0 ? "null" : std::to_string(hit_ratio);
    out += ",\"current_pos\":";
    out += std::to_string(eng->current_pos());
    out += ",\"active_expert_slots\":";
    out += std::to_string(eng->active_expert_slots());
    out += ",\"requests_total\":";
    out += std::to_string(reqs_total);
    out += ",\"tokens_processed\":";
    out += std::to_string(st.tokens_processed);
    out += ",\"expert_cache\":{\"hits\":";
    out += std::to_string(st.expert_cache_hits);
    out += ",\"misses\":";
    out += std::to_string(st.expert_cache_misses);
    out += ",\"hit_rate_pct\":";
    out += format_double_fixed(exp_hr, 2);
    out += ",\"decode_hits\":";
    out += std::to_string(st.decode_expert_hits);
    out += ",\"decode_misses\":";
    out += std::to_string(st.decode_expert_misses);
    out += ",\"decode_hit_rate_pct\":";
    out += format_double_fixed(dec_hr, 2);
    out += "},\"speculative\":{\"enabled\":";
    out += eng->has_drafter() ? "true" : "false";
    out += ",\"rounds\":";
    out += std::to_string(st.spec_rounds);
    out += ",\"drafted\":";
    out += std::to_string(st.spec_drafted);
    out += ",\"accepted\":";
    out += std::to_string(st.spec_accepted);
    out += ",\"avg_tokens_per_round\":";
    out += format_double_fixed(avg_al, 3);
    out += ",\"branch_b_wins\":";
    out += std::to_string(st.spec_branch_b_wins);
    out += ",\"grammar_forced_tokens\":";
    out += std::to_string(st.grammar_forced_tokens);
    out += "},\"radix_prefix_cache\":{\"nodes\":";
    out += std::to_string(rc.radix_nodes);
    out += ",\"checkpoints\":";
    out += std::to_string(rc.checkpoints);
    out += ",\"unique_kv_pages\":";
    out += std::to_string(rc.unique_kv_pages);
    out += ",\"logical_kv_pages\":";
    out += std::to_string(rc.logical_kv_pages);
    out += ",\"unique_ram_mib\":";
    out += format_double_fixed(uniq_mib, 2);
    out += ",\"logical_ram_mib\":";
    out += format_double_fixed(logi_mib, 2);
    out += ",\"dedup_saved_mib\":";
    out += format_double_fixed(saved_mib, 2);
    out += ",\"hits\":";
    out += std::to_string(rc.hits);
    out += ",\"misses\":";
    out += std::to_string(rc.misses);
    out += ",\"tokens_saved\":";
    out += std::to_string(rc.cached_tokens_total);
    out += ",\"evictions\":";
    out += std::to_string(rc.evictions);
    out += ",\"disk_enabled\":";
    out += rc.disk_enabled ? "true" : "false";
    out += ",\"disk_checkpoints\":";
    out += std::to_string(rc.disk_checkpoints);
    out += ",\"disk_mib\":";
    out += format_double_fixed(disk_mib, 2);
    out += ",\"disk_budget_mib\":";
    out += format_double_fixed(disk_budget_mib, 2);
    out += ",\"disk_saves\":";
    out += std::to_string(rc.disk_saves);
    out += ",\"disk_hits\":";
    out += std::to_string(rc.disk_hits);
    out += ",\"disk_evictions\":";
    out += std::to_string(rc.disk_evictions);
    out += ",\"disk_corrupt_deleted\":";
    out += std::to_string(rc.disk_corrupt_deleted);
    out += ",\"disk_skipped_low_space\":";
    out += std::to_string(rc.disk_skipped_low_space);
    out += "}}";
    return out;
}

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

    PopStatus pop_wait(T& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool woke = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                       [&]() { return !q_.empty() || closed_; });
        if (!q_.empty()) {
            out = std::move(q_.front());
            q_.pop_front();
            approx_size_.store(q_.size(), std::memory_order_release);
            return PopStatus::Ok;
        }
        if (closed_) return PopStatus::Closed;
        return woke ? PopStatus::Closed : PopStatus::Timeout;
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

struct ParsedWorkItem {
    socket_t fd{kInvalidSocket};
    HttpRequest req;
};

bool parse_data_uri_base64_raw(std::string_view uri,
                               std::string& out_mime,
                               std::vector<uint8_t>& out_bytes,
                               std::string& err) {
    if (uri.size() < 5 || uri.substr(0, 5) != "data:") {
        err = "image_url must be a base64 data URI (data:image/...;base64,...)";
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        err = "malformed data URI: missing ',' separator";
        return false;
    }
    const std::string_view meta = uri.substr(5, comma - 5);
    const size_t b64_pos = meta.find(";base64");
    if (b64_pos == std::string_view::npos) {
        err = "data URI must specify ;base64 encoding";
        return false;
    }
    out_mime.assign(meta.substr(0, b64_pos));
    const std::string_view b64 = uri.substr(comma + 1);

    static const auto kTab = []() {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62;
        t[static_cast<size_t>('_')] = 63;
        return t;
    }();
    out_bytes.clear();
    out_bytes.reserve((b64.size() * 3u) / 4u);
    uint32_t acc = 0;
    int bits = 0;
    bool saw_pad = false;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
        if (ch == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) {
            err = "data URI contains non-padding characters after '='";
            return false;
        }
        const int8_t val = kTab[ch];
        if (val < 0) {
            err = "data URI contains invalid base64 character";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out_bytes.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out_bytes.empty()) {
        err = "data URI decoded to 0 bytes";
        return false;
    }
    return true;
}

}  // namespace

bool parse_openai_content_array_raw(const json::Value& content_arr,
                                    tokenizer::ChatMessage& out_msg,
                                    std::vector<RawImagePayload>& out_images,
                                    std::string& err) {
    if (!content_arr.is_array()) {
        err = "message content must be an array";
        return false;
    }
    std::vector<tokenizer::ContentPart> parts;
    bool has_image = false;
    for (const auto& part : content_arr.as_array()) {
        if (!part.is_object()) continue;
        const auto* tv = part.get("type");
        const std::string ptype = (tv && tv->is_string()) ? tv->as_string() : std::string{};
        if (ptype == "image_url") {
            const auto* iu = part.get("image_url");
            std::string url;
            if (iu && iu->is_object()) {
                const auto* uv = iu->get("url");
                if (!uv || !uv->is_string()) {
                    err = "image_url.url must be a string";
                    return false;
                }
                url = uv->as_string();
            } else if (iu && iu->is_string()) {
                url = iu->as_string();
            } else {
                err = "image_url part requires image_url.url";
                return false;
            }
            RawImagePayload payload;
            if (!parse_data_uri_base64_raw(url, payload.media_type, payload.bytes, err)) {
                return false;
            }
            out_images.push_back(std::move(payload));
            parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            has_image = true;
        } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
            out_msg.content += txt->as_string();
            parts.push_back({tokenizer::ContentPart::Kind::Text, txt->as_string()});
        }
    }
    if (has_image) {
        out_msg.parts = std::move(parts);
    }
    return true;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
bool parse_openai_content_array(const json::Value& content_arr,
                                tokenizer::ChatMessage& out_msg,
                                std::vector<models::qwen4_moe::RgbImage>& out_images,
                                std::string& err) {
    std::vector<RawImagePayload> raw_images;
    if (!parse_openai_content_array_raw(content_arr, out_msg, raw_images, err)) {
        return false;
    }
    out_images.reserve(out_images.size() + raw_images.size());
    for (const auto& payload : raw_images) {
        models::qwen4_moe::RgbImage img;
        if (!models::qwen4_moe::decode_image_bytes(payload.bytes.data(), payload.bytes.size(), img, err)) {
            err = "failed to decode image_url (" + payload.media_type + "): " + err;
            return false;
        }
        out_images.push_back(std::move(img));
    }
    return true;
}
#endif

int run_openai_server(const ServerHooks& hooks,
                      const tokenizer::TiktokenTokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err) {
    if (!compat::ensure_sockets_initialized()) {
        err = "socket subsystem initialization failed";
        return 1;
    }

    g_stop.store(false);
    compat::install_stop_signal_handlers(on_stop_signal);

    const socket_t sfd = static_cast<socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
    if (sfd == kInvalidSocket) {
        err = "socket() failed: " + compat::socket_error_string(compat::socket_last_error());
        return 1;
    }
    compat::set_reuse_addr(sfd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        compat::close_socket(sfd);
        err = "invalid bind host: " + cfg.host;
        return 1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        const int serr = compat::socket_last_error();
        compat::close_socket(sfd);
        err = "bind(" + cfg.host + ":" + std::to_string(cfg.port) + ") failed: " + compat::socket_error_string(serr);
        return 1;
    }
    if (::listen(sfd, 64) < 0) {
        const int serr = compat::socket_last_error();
        compat::close_socket(sfd);
        err = "listen() failed: " + compat::socket_error_string(serr);
        return 1;
    }

    uint16_t bound_port = cfg.port;
    {
        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            bound_port = ntohs(bound.sin_port);
        }
    }

    constexpr size_t kMaxQueuedConnections = 64u;
    constexpr size_t kReaderThreads = 4u;
    BoundedQueue<socket_t> io_queue(kMaxQueuedConnections);
    BoundedQueue<ParsedWorkItem> gpu_queue(kMaxQueuedConnections);
    Metrics metrics{hooks, cfg};
    metrics.publish();
    std::atomic<bool> sleeping_flag{hooks.is_awake ? !hooks.is_awake() : false};
    std::atomic<bool> sleep_failed_flag{false};

    // Dedicated non-blocking accept thread: NEVER calls recv/MSG_PEEK or reads HTTP headers/bodies.
    // Handles EMFILE/ENFILE with backoff and rejects overload (>64 queued) immediately with 503.
    std::thread accept_thread([&]() {
        while (!g_stop.load(std::memory_order_acquire)) {
            const int prc = compat::socket_poll_read(sfd, 250);
            if (prc == 0) continue;
            if (prc < 0) {
                if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
                break;
            }
            sockaddr_in cli{};
            socklen_t clilen = sizeof(cli);
            const socket_t cfd = static_cast<socket_t>(::accept(sfd, reinterpret_cast<sockaddr*>(&cli), &clilen));
            if (cfd == kInvalidSocket) {
                const int serr = compat::socket_last_error();
                if (compat::socket_err_is_eintr(serr)) continue;
                if (g_stop.load(std::memory_order_acquire)) break;
#ifndef _WIN32
                if (serr == EMFILE || serr == ENFILE) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
#else
                if (serr == WSAEMFILE) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
#endif
                continue;
            }
            compat::set_tcp_nodelay(cfd);
            const auto pst = io_queue.push(cfd);
            if (pst == BoundedQueue<socket_t>::PushStatus::Full) {
                compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 200);
                send_error_response(cfd, /*anthropic_format=*/false, 503, "Service Unavailable",
                                    "overloaded_error", "server connection queue full", cfg.cors_origin);
                compat::close_socket(cfd);
                continue;
            }
            if (pst == BoundedQueue<socket_t>::PushStatus::Closed) {
                compat::close_socket(cfd);
                break;
            }
        }
        io_queue.close();
    });

    // Bounded HTTP I/O reader pool: parses headers/bodies with strict deadlines & pre-body auth,
    // answers non-GPU endpoints immediately, and enqueues GPU work into bounded gpu_queue.
    std::vector<std::thread> reader_threads;
    reader_threads.reserve(kReaderThreads);
    for (size_t ri = 0; ri < kReaderThreads; ++ri) {
        reader_threads.emplace_back([&]() {
            while (!g_stop.load(std::memory_order_acquire)) {
                socket_t cfd = kInvalidSocket;
                const auto pop_st = io_queue.pop_wait(cfd, 250);
                if (pop_st == BoundedQueue<socket_t>::PopStatus::Timeout) continue;
                if (pop_st == BoundedQueue<socket_t>::PopStatus::Closed) break;

                compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 5000);
                HttpRequest req;
                std::string read_err;
                const HttpReadStatus rst = read_http_request(
                    cfd, req, /*idle_timeout_ms=*/10000, kMaxHttpBodyBytes, &read_err,
                    &cfg, /*total_header_timeout_ms=*/10000, /*total_body_timeout_ms=*/60000);
                const bool is_anthropic_path =
                    (req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens");

                const auto route = gemini_route(req);
                const InferenceSocket client{cfd, false, false, route != GeminiRoute::Other};
                if (rst == HttpReadStatus::Forbidden) {
                    send_error_response(client, is_anthropic_path, 403, "Forbidden",
                                        "permission_error", "invalid loopback Host", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::Unauthorized) {
                    send_error_response(client, is_anthropic_path, 401, "Unauthorized",
                                        "authentication_error", "invalid or missing API key", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::PayloadTooLarge) {
                    send_error_response(client, is_anthropic_path, 413, "Payload Too Large",
                                        is_anthropic_path ? "request_too_large" : "invalid_request_error",
                                        read_err.empty() ? "request body exceeds maximum allowed size" : read_err,
                                        cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::RequestTimeout) {
                    send_error_response(client, is_anthropic_path, 408, "Request Timeout",
                                        "timeout_error",
                                        read_err.empty() ? "request timed out" : read_err,
                                        cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::BadRequest) {
                    send_error_response(client, is_anthropic_path, 400, "Bad Request",
                                        "invalid_request_error",
                                        read_err.empty() ? "malformed HTTP request" : read_err,
                                        cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst != HttpReadStatus::Ok) {
                    compat::close_socket(cfd);
                    continue;
                }

                // Fast-path non-GPU endpoints directly in reader thread (never blocked by long prefills!)
                if (req.method == "OPTIONS") {
                    send_json_response(cfd, 200, "OK", "{}", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
                    const bool sleeping = sleeping_flag.load(std::memory_order_acquire);
                    const bool sleep_failed = sleep_failed_flag.load(std::memory_order_acquire);
                    if (sleep_failed) {
                        send_json_response(
                            cfd, 503, "Service Unavailable",
                            std::string("{\"status\":\"error\",\"error\":\"cuda teardown failed\",\"sleeping\":false,\"model\":\"") +
                                json_escape(cfg.model_id) +
                                "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}",
                            cfg.cors_origin);
                    } else {
                        send_json_response(cfd, 200, "OK",
                                           std::string("{\"status\":\"ok\",\"sleeping\":") +
                                               (sleeping ? "true" : "false") +
                                               ",\"model\":\"" + json_escape(cfg.model_id) +
                                               "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}",
                                           cfg.cors_origin);
                    }
                    compat::close_socket(cfd);
                    continue;
                }
                if (req.method == "GET" && req.path == "/v1/models") {
                    const auto snapshot = metrics.snapshot.load(std::memory_order_acquire);
                    send_json_response(cfd, 200, "OK", snapshot->models, cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
                    handle_anthropic_count_tokens(cfd, req.body, tokenizer, cfg);
                    compat::close_socket(cfd);
                    continue;
                }

                if (req.method == "GET" && req.path == "/metrics") {
                    const auto snapshot = metrics.snapshot.load(std::memory_order_acquire);
                    send_json_response(cfd, snapshot->status, snapshot->reason, snapshot->body, cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (route == GeminiRoute::List || route == GeminiRoute::Get) {
                    const std::string_view id = route == GeminiRoute::List ? std::string_view(cfg.model_id)
                        : std::string_view(req.path).substr(std::string_view("/v1beta/models/").size());
                    send_json_response(cfd, 200, "OK", format_gemini_model(id, route == GeminiRoute::List), cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (route == GeminiRoute::Count) {
                    handle_gemini_count(cfd, req.body, tokenizer, cfg);
                    compat::close_socket(cfd);
                    continue;
                }
                const bool is_gpu_route = route == GeminiRoute::Generate || route == GeminiRoute::Stream ||
                    (req.method == "POST" && (req.path == "/v1/chat/completions" ||
                                              req.path == "/v1/messages" ||
                                              req.path == "/v1/responses" ||
                                              (req.path == "/v1/memory" && hooks.lend_memory)));
                if (!is_gpu_route) {
                    send_error_response(client, is_anthropic_path, 404, "Not Found",
                                        "not_found_error", "not found", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }

                const auto gp = gpu_queue.push(ParsedWorkItem{cfd, std::move(req)});
                if (gp == BoundedQueue<ParsedWorkItem>::PushStatus::Full) {
                    send_error_response(client, is_anthropic_path, 503, "Service Unavailable",
                                        "overloaded_error", "server request queue full", cfg.cors_origin);
                    compat::close_socket(cfd);
                } else if (gp == BoundedQueue<ParsedWorkItem>::PushStatus::Closed) {
                    compat::close_socket(cfd);
                }
            }
        });
    }

    if (hooks.on_listening) {
        hooks.on_listening(bound_port);
    }

    std::fprintf(stderr,
                 "[extensa-srv] listening on http://%s:%u (model=%s, max_ctx=%u, idle_sleep=%us, auth=%s, cors=%s)\n",
                 cfg.host.c_str(), bound_port, cfg.model_id.c_str(), cfg.max_ctx, cfg.idle_sleep_sec,
                 has_configured_auth(cfg) ? "bearer+x-api-key+gemini" : "off",
                 cfg.cors_origin.empty() ? "off" : cfg.cors_origin.c_str());
    sd_notify_state("READY=1");

    using Clock = std::chrono::steady_clock;
    auto last_activity = Clock::now();
    auto last_sleep_attempt = Clock::time_point::min();
    bool engine_dirty = false;
    std::optional<PendingThinkCompact> pending_compact;
    bool idle_work = bool(hooks.idle_step);
    // Both sleep_now and the caller after return flush the live prefix. Reset
    // invalid history first, leaving completed radix checkpoints available.
    auto prepare_teardown = [&]() {
        pending_compact.reset();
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
        sleep_failed_flag.store(!asleep, std::memory_order_release);
        sleeping_flag.store(asleep, std::memory_order_release);
        last_sleep_attempt = asleep ? Clock::time_point::min() : Clock::now();
        if (!asleep) {
            std::fprintf(stderr,
                         "[extensa-srv] idle-sleep teardown failed; engine remains dirty and not sleeping\n");
        }
        return asleep;
    };

    while (!g_stop.load(std::memory_order_acquire)) {
        // Run pending idle <think>-strip compaction immediately after the prior response socket
        // closes, as long as no new GPU request is queued. Preempts cleanly on incoming traffic.
        if (pending_compact.has_value()) {
            auto job = std::move(*pending_compact);
            pending_compact.reset();
            if (!engine_dirty && gpu_queue.empty_approx() && !g_stop.load(std::memory_order_acquire)) {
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
                        if (!tool_call_prompt_args(tc.arguments_json, call.args)) {
                            tools_ok = false;
                            break;
                        }
                        assistant_msg.tool_calls.push_back(std::move(call));
                    }
                    std::vector<int32_t> suffix_ids;
                    if (tools_ok) {
                        suffix_ids = tokenizer.encode_qwen4_stripped_assistant_suffix(assistant_msg);
                    }
                    if (!suffix_ids.empty() &&
                        job.base_tokens.size() < eng->max_ctx() &&
                        suffix_ids.size() < eng->max_ctx() - job.base_tokens.size() &&
                        gpu_queue.empty_approx() && !g_stop.load(std::memory_order_acquire)) {
                        CancelCheck compact_cancel{
                            [](void* p) -> bool {
                                if (g_stop.load(std::memory_order_acquire)) return true;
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

        ParsedWorkItem item;
        const auto pop_st = gpu_queue.pop_wait(item, idle_work ? 0 : 500);
        if (pop_st == BoundedQueue<ParsedWorkItem>::PopStatus::Timeout) {
            if (hooks.idle_maintenance) hooks.idle_maintenance();
            idle_work = hooks.idle_step && hooks.idle_step();
            const bool retry_failed = sleep_failed_flag.load(std::memory_order_acquire);
            // Without idle sleep (e.g. --lazy-start alone) a failed wake's unconfirmed teardown is
            // still retried, every kTeardownRetrySec, so partial GPU state is not held indefinitely.
            constexpr uint32_t kTeardownRetrySec = 30;
            const bool awake_now = hooks.is_awake && hooks.is_awake();
            const bool idle_sleep_on = cfg.idle_sleep_sec > 0;
            const uint32_t retry_sec = idle_sleep_on ? cfg.idle_sleep_sec : kTeardownRetrySec;
            if (hooks.is_awake && hooks.sleep_now &&
                (idle_sleep_on ? (awake_now || retry_failed) : (retry_failed && !awake_now))) {
                const auto now = Clock::now();
                const auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(now - last_activity).count();
                const bool retry_due =
                    !retry_failed ||
                    last_sleep_attempt == Clock::time_point::min() ||
                    std::chrono::duration_cast<std::chrono::seconds>(now - last_sleep_attempt).count() >=
                        static_cast<int64_t>(retry_sec);
                if ((!idle_sleep_on || idle_s >= static_cast<int64_t>(cfg.idle_sleep_sec)) && retry_due) fall_asleep();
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

        // {"lend_mib": N}: another program is about to use N MiB of the GPU, or has finished when N is 0.
        // An engine that cannot spare as much goes to sleep, and wakes with the next request.
        if (req.path == "/v1/memory") {
            const auto parsed = json::parse(req.body);
            const auto* mib = parsed.ok && parsed.value.is_object() ? parsed.value.get("lend_mib") : nullptr;
            const double asked = mib ? mib->as_f64(-1) : -1;
            if (!(asked >= 0 && asked <= 1 << 20)) {
                send_error_response(cfd, false, 400, "Bad Request", "invalid_request_error",
                                    "lend_mib must be a number of MiB", cfg.cors_origin);
            } else {
                last_activity = Clock::now();
                const uint64_t bytes = static_cast<uint64_t>(asked) << 20;
                uint64_t lent = hooks.lend_memory(bytes);
                if (lent < bytes && hooks.is_awake && hooks.is_awake() && hooks.sleep_now && fall_asleep()) lent = bytes;
                send_json_response(cfd, 200, "OK",
                                   "{\"lent_mib\":" + std::to_string(lent >> 20) + ",\"sleeping\":" +
                                       (sleeping_flag.load(std::memory_order_acquire) ? "true" : "false") + "}",
                                   cfg.cors_origin);
            }
            compat::close_socket(cfd);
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
            sleeping_flag.store(false, std::memory_order_release);
            std::string wake_err;
            ServeEngine* eng = hooks.ensure_awake ? hooks.ensure_awake(wake_err) : nullptr;
            const bool connected = !wake_keepalive || wake_keepalive->finish();
            const bool awake = hooks.is_awake ? hooks.is_awake() : (eng != nullptr);
            bool teardown_failed = sleep_failed_flag.load(std::memory_order_acquire);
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
            sleep_failed_flag.store(teardown_failed, std::memory_order_release);
            sleeping_flag.store(!awake && !teardown_failed, std::memory_order_release);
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
            } else {
                bool ready = true;
                if (engine_dirty) {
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
                    pending_compact.reset();
                    if (cfd.gemini) {
                        handle_gemini(cfd, req, route == GeminiRoute::Stream, *eng, tokenizer, cfg,
                                      engine_dirty, metrics, pending_compact);
                    } else if (req.path == "/v1/messages") {
                        handle_anthropic_messages(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics, pending_compact);
                    } else if (req.path == "/v1/responses") {
                        handle_openai_responses(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics, pending_compact);
                    } else {
                        handle_chat_completions(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics, pending_compact);
                    }
                    metrics.publish();
                    last_activity = Clock::now();
                }
            }
        }
        compat::close_socket(cfd);
    }

    sd_notify_state("STOPPING=1");
    const bool teardown_ready = prepare_teardown();
    g_stop.store(true, std::memory_order_release);
    compat::close_socket(sfd);
    io_queue.close();
    gpu_queue.close();
    if (accept_thread.joinable()) accept_thread.join();
    for (auto& th : reader_threads) {
        if (th.joinable()) th.join();
    }
    io_queue.drain([](socket_t& fd) { compat::close_socket(fd); });
    gpu_queue.drain([](ParsedWorkItem& it) { compat::close_socket(it.fd); });
    if (!teardown_ready) {
        err = "failed to reset dirty engine before shutdown";
        return 1;
    }
    std::fprintf(stderr, "[extensa-srv] stopped cleanly.\n");
    return 0;
}

}  // namespace extensa::server
