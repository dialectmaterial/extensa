#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/guardrails.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/version.hpp"
#include "dashboard_html.hpp"
#include "generation_runner.hpp"
#include "http_auth.hpp"
#include "http_codec.hpp"
#include "openai_handlers.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
static_assert(sizeof(extensa::server::socket_t) == sizeof(SOCKET), "socket_t must match Winsock2 SOCKET");
#else
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace extensa::server {

namespace {

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_req_seq{0};
std::mutex g_stop_wake_mu;
std::function<void()> g_stop_wake_fn;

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

void notify_stopping() {
    sd_notify_state("STOPPING=1");
}

std::string capability_fields(const ServeEngineStats& stats) {
    const auto number = [](std::optional<uint32_t> value) {
        return value ? std::to_string(*value) : std::string("null");
    };
    const auto cap = number(stats.kv_vram_cap_pages);
    return R"(,"kv_vram_cap_pages":)" + cap +
           R"(,"capabilities":{"version":1,"kv_vram_cap_pages":)" + cap +
           R"(,"kv_page_tokens":)" + number(stats.kv_page_tokens) + "}";
}

std::string format_double_fixed(double v, int prec) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.*f", prec, std::isfinite(v) ? v : 0.0);
    return std::string(b);
}

std::string format_guardrail_and_gpu_fields(const GuardrailSnapshot& gs) {
    constexpr double kMiB = 1024.0 * 1024.0;
    std::string out;
    out.reserve(512);
    out += ",\"gpu\":{\"nvml_ok\":";
    out += gs.gpu.nvml_ok ? "true" : "false";
    out += ",\"vram_phys_total_mib\":";
    out += format_double_fixed(static_cast<double>(gs.gpu.vram_phys_total_bytes) / kMiB, 1);
    out += ",\"vram_phys_used_mib\":";
    out += format_double_fixed(static_cast<double>(gs.gpu.vram_phys_used_bytes) / kMiB, 1);
    out += ",\"vram_phys_free_mib\":";
    out += format_double_fixed(static_cast<double>(gs.gpu.vram_phys_free_bytes) / kMiB, 1);
    out += ",\"temp_c\":";
    out += std::to_string(gs.gpu.temp_c);
    out += ",\"power_w\":";
    out += format_double_fixed(gs.gpu.power_w, 1);
    out += ",\"sm_clock_mhz\":";
    out += std::to_string(gs.gpu.sm_clock_mhz);
    out += ",\"mem_clock_mhz\":";
    out += std::to_string(gs.gpu.mem_clock_mhz);
    out += ",\"pcie_gen\":";
    out += std::to_string(gs.gpu.pcie_gen);
    out += ",\"pcie_width\":";
    out += std::to_string(gs.gpu.pcie_width);
    out += ",\"throttle_reasons\":";
    out += std::to_string(gs.gpu.throttle_reasons);
    out += "},\"guardrails\":{\"enabled\":";
    out += global_guardrail_monitor().config().enabled ? "true" : "false";
    out += ",\"vram_state\":\"";
    out += pressure_level_name(gs.decision.vram_state);
    out += "\",\"ram_avail_mib\":";
    out += format_double_fixed(static_cast<double>(gs.ram_available_bytes) / kMiB, 1);
    out += ",\"ram_total_mib\":";
    out += format_double_fixed(static_cast<double>(gs.ram_total_bytes) / kMiB, 1);
    out += ",\"ram_state\":\"";
    out += pressure_level_name(gs.decision.ram_state);
    out += "\",\"cpu_state\":\"";
    out += pressure_level_name(gs.decision.cpu_state);
    out += "\",\"cpu_phys_cores\":";
    out += std::to_string(gs.cpu.physical_cores);
    out += ",\"cpu_loadavg_1m\":";
    out += format_double_fixed(gs.cpu.loadavg_1m, 2);
    out += ",\"cpu_threads_active\":";
    out += std::to_string(gs.decision.recommended_cpu_threads);
    out += ",\"cpu_throttled\":";
    out += gs.decision.cpu_throttled ? "true" : "false";
    out += "}";
    return out;
}

std::string format_recent_requests_json(const std::deque<RecentRequestRecord>& recent) {
    std::string out;
    out.reserve(64 + recent.size() * 160);
    out += ",\"recent_requests\":[";
    for (size_t i = 0; i < recent.size(); ++i) {
        if (i) out.push_back(',');
        const auto& r = recent[i];
        out += "{\"ts_ms\":";
        out += std::to_string(r.ts_ms);
        out += ",\"protocol\":\"";
        out += json_escape(r.protocol);
        out += "\",\"prompt_toks\":";
        out += std::to_string(r.prompt_toks);
        out += ",\"cached_toks\":";
        out += std::to_string(r.cached_toks);
        out += ",\"cache_mode\":\"";
        out += json_escape(r.cache_mode);
        out += "\",\"gen_toks\":";
        out += std::to_string(r.gen_toks);
        out += ",\"ttft_ms\":";
        out += format_double_fixed(r.ttft_ms, 1);
        out += ",\"decode_tps\":";
        out += format_double_fixed(r.decode_tps, 2);
        out += ",\"prefill_tps\":";
        out += format_double_fixed(r.prefill_tps, 2);
        out.push_back('}');
    }
    out.push_back(']');
    return out;
}

std::string format_metrics_json(const ServeEngine* eng, const ServerConfig& cfg, double hit_ratio,
                                const ServeEngineStats& st, bool sleep_failed, const std::string& capabilities,
                                const std::deque<RecentRequestRecord>& recent) {
    const std::string esc_model = json_escape(cfg.model_id);
    const unsigned long long reqs_total =
        static_cast<unsigned long long>(total_requests_count());
    const GuardrailSnapshot gs = global_guardrail_monitor().sample();
    const std::string hw_fields = format_guardrail_and_gpu_fields(gs);
    if (sleep_failed) {
        std::string out;
        out.reserve(320 + esc_model.size() + hw_fields.size());
        out += "{\"status\":\"error\",\"error\":\"cuda teardown failed\",\"sleeping\":false,\"model\":\"";
        out += esc_model;
        out += "\",\"max_ctx\":";
        out += std::to_string(cfg.max_ctx);
        out += ",\"requests_total\":";
        out += std::to_string(reqs_total);
        out += capabilities + hw_fields + "}";
        return out;
    }
    if (!eng) {
        std::string out;
        out.reserve(256 + esc_model.size() + hw_fields.size());
        out += "{\"status\":\"sleeping\",\"model\":\"";
        out += esc_model;
        out += "\",\"max_ctx\":";
        out += std::to_string(cfg.max_ctx);
        out += ",\"requests_total\":";
        out += std::to_string(reqs_total);
        out += capabilities + hw_fields + format_recent_requests_json(recent) + "}";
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
    out += "}";
    out += hw_fields;
    out += ",\"kv_pager\":{\"vram_kv_pages\":";
    out += std::to_string(st.kv_pager.vram_kv_pages);
    out += ",\"host_kv_pages\":";
    out += std::to_string(st.kv_pager.host_kv_pages);
    out += ",\"nvme_kv_pages\":";
    out += std::to_string(st.kv_pager.nvme_kv_pages);
    out += ",\"vram_idx_pages\":";
    out += std::to_string(st.kv_pager.vram_idx_pages);
    out += ",\"vram_kv_bytes\":";
    out += std::to_string(st.kv_pager.vram_kv_bytes);
    out += ",\"host_kv_bytes\":";
    out += std::to_string(st.kv_pager.host_kv_bytes);
    out += "},\"vision\":{\"enabled\":";
    out += st.vision.enabled ? "true" : "false";
    out += ",\"device_mode\":\"";
    out += json_escape(st.vision.device_mode.empty() ? std::string_view("auto") : std::string_view(st.vision.device_mode));
    out += "\",\"last_device\":\"";
    out += json_escape(st.vision.last_device.empty() ? std::string_view("none") : std::string_view(st.vision.last_device));
    out += "\",\"images_encoded\":";
    out += std::to_string(st.vision.images_encoded);
    out += ",\"cache_hits\":";
    out += std::to_string(st.vision.cache_hits);
    out += ",\"last_encode_ms\":";
    out += format_double_fixed(st.vision.last_encode_ms, 2);
    out += ",\"lru_entries\":";
    out += std::to_string(st.vision.lru_entries);
    out += ",\"lru_bytes\":";
    out += std::to_string(st.vision.lru_bytes);
    out += "}";
    out += format_recent_requests_json(recent);
    out += "}";
    return out;
}

}  // namespace

bool server_stop_requested() {
    return g_stop.load(std::memory_order_acquire);
}

const std::atomic<bool>& server_stop_flag() {
    return g_stop;
}

uint64_t next_request_seq() {
    return g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
}

uint64_t total_requests_count() {
    return g_req_seq.load(std::memory_order_relaxed);
}

uint64_t next_random_seed() {
    static thread_local std::mt19937_64 seed_rng{std::random_device{}()};
    return seed_rng() ^ (g_req_seq.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
}

void request_server_stop() {
    g_stop.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(g_stop_wake_mu);
    if (g_stop_wake_fn) g_stop_wake_fn();
}

Metrics::Metrics(const ServerHooks& h, const ServerConfig& c) : hooks(h), cfg(c) {}
Metrics::~Metrics() = default;

void Metrics::publish(bool sleep_failed) {
    // A subsequent wake can choose a different cap. Never reuse stale stats.
    const bool available = !sleep_failed && (!hooks.is_awake || hooks.is_awake());
    const ServeEngine* eng = available && hooks.peek_engine ? hooks.peek_engine() : nullptr;
    if (eng && !eng->valid()) eng = nullptr;
    stats = eng ? eng->stats() : ServeEngineStats{};
    const auto capabilities = capability_fields(eng && eng->is_cuda_healthy() ? stats : ServeEngineStats{});
    auto next = std::make_shared<MetricsSnapshot>(MetricsSnapshot{
        sleep_failed ? 503 : 200,
        sleep_failed ? "Service Unavailable" : "OK",
        format_metrics_json(eng, cfg, hit_ratio, stats, sleep_failed, capabilities, recent_requests),
        format_openai_models_json(cfg, capabilities),
    });
    snapshot.store(std::move(next), std::memory_order_release);
    next_update = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
}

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
    LingeringCloser closer;
    struct StopWakeGuard {
        StopWakeGuard(BoundedQueue<socket_t>& ioq, BoundedQueue<ParsedWorkItem>& gpuq, socket_t listen_fd) {
            std::lock_guard<std::mutex> lk(g_stop_wake_mu);
            g_stop_wake_fn = [&ioq, &gpuq, listen_fd]() {
                ioq.notify_all();
                gpuq.notify_all();
#ifndef _WIN32
                if (listen_fd != kInvalidSocket) ::shutdown(listen_fd, SHUT_RDWR);
#else
                (void) listen_fd;
#endif
            };
            if (g_stop.load(std::memory_order_acquire)) g_stop_wake_fn();
        }
        ~StopWakeGuard() { reset(); }
        void reset() {
            std::lock_guard<std::mutex> lk(g_stop_wake_mu);
            g_stop_wake_fn = nullptr;
        }
    };
    StopWakeGuard stop_wake_guard(io_queue, gpu_queue, sfd);
    Metrics metrics{hooks, cfg};
    metrics.publish();
    ServerPowerStateMachine power_state{
        (hooks.is_awake && !hooks.is_awake()) ? ServerPowerState::Sleeping : ServerPowerState::Active};

    // Dedicated non-blocking accept thread: NEVER calls recv/MSG_PEEK or reads HTTP headers/bodies.
    // Handles EMFILE/ENFILE with backoff and rejects overload (>64 queued) immediately with 503.
    std::thread accept_thread([&]() {
        while (!g_stop.load(std::memory_order_acquire)) {
            const int prc = compat::socket_poll_read(sfd, 50);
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
                closer.finish(cfd);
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
                const auto pop_st = io_queue.pop_wait(cfd, 250, &g_stop);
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
                    closer.finish(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::Unauthorized) {
                    send_error_response(client, is_anthropic_path, 401, "Unauthorized",
                                        "authentication_error", "invalid or missing API key", cfg.cors_origin,
                                        /*param=*/{}, /*code=*/"invalid_api_key");
                    closer.finish(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::PayloadTooLarge) {
                    send_error_response(client, is_anthropic_path, 413, "Payload Too Large",
                                        is_anthropic_path ? "request_too_large" : "invalid_request_error",
                                        read_err.empty() ? "request body exceeds maximum allowed size" : read_err,
                                        cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::RequestTimeout) {
                    send_error_response(client, is_anthropic_path, 408, "Request Timeout",
                                        "timeout_error",
                                        read_err.empty() ? "request timed out" : read_err,
                                        cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::BadRequest) {
                    send_error_response(client, is_anthropic_path, 400, "Bad Request",
                                        "invalid_request_error",
                                        read_err.empty() ? "malformed HTTP request" : read_err,
                                        cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }
                if (rst != HttpReadStatus::Ok) {
                    compat::close_socket(cfd);
                    continue;
                }

                // Fast-path non-GPU endpoints directly in reader thread (never blocked by long prefills!)
                if (req.method == "OPTIONS") {
                    send_json_response(cfd, 200, "OK", "{}", cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }
                if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
                    const ServerPowerState pstate = power_state.state();
                    if (pstate == ServerPowerState::SleepFailed) {
                        send_json_response(
                            cfd, 503, "Service Unavailable",
                            std::string("{\"status\":\"error\",\"error\":\"cuda teardown failed\",\"sleeping\":false,\"model\":\"") +
                                json_escape(cfg.model_id) +
                                "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}",
                            cfg.cors_origin);
                    } else {
                        send_json_response(cfd, 200, "OK",
                                           std::string("{\"status\":\"ok\",\"sleeping\":") +
                                               (pstate == ServerPowerState::Sleeping ? "true" : "false") +
                                               ",\"model\":\"" + json_escape(cfg.model_id) +
                                               "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}",
                                           cfg.cors_origin);
                    }
                    closer.finish(cfd);
                    continue;
                }
                if (req.method == "GET" && req.path == "/dashboard" && cfg.dashboard) {
                    static const std::string dashboard_html = [] {
                        std::string s(kDashboardHtml);
                        const size_t p = s.find("@@VER@@");
                        if (p != std::string::npos) s.replace(p, 7, std::string("v") + extensa::kExtensaVersion);
                        return s;
                    }();
                    send_html_response(cfd, 200, "OK", dashboard_html, cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }
                if (req.method == "GET" && req.path == "/v1/models") {
                    handle_openai_models(cfd, metrics, cfg);
                    closer.finish(cfd);
                    continue;
                }
                if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
                    handle_anthropic_count_tokens(cfd, req.body, tokenizer, cfg);
                    closer.finish(cfd);
                    continue;
                }
                if (req.method == "POST" && req.path == "/v1/tokenize") {
                    handle_openai_tokenize(cfd, req.body, tokenizer, cfg);
                    closer.finish(cfd);
                    continue;
                }
                if (req.method == "GET" && req.path == "/metrics") {
                    const auto snapshot = metrics.snapshot.load(std::memory_order_acquire);
                    send_json_response(cfd, snapshot->status, snapshot->reason, snapshot->body, cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }
                if (route == GeminiRoute::List || route == GeminiRoute::Get) {
                    handle_gemini_models(cfd, route, req, cfg);
                    closer.finish(cfd);
                    continue;
                }
                if (route == GeminiRoute::Count) {
                    handle_gemini_count(cfd, req.body, tokenizer, cfg);
                    closer.finish(cfd);
                    continue;
                }
                const bool is_gpu_route = route == GeminiRoute::Generate || route == GeminiRoute::Stream ||
                    (req.method == "POST" && (req.path == "/v1/chat/completions" ||
                                              req.path == "/v1/messages" ||
                                              req.path == "/v1/responses" ||
                                              req.path == "/v1/cache/flush" ||
                                              req.path == "/v1/cache/clear" ||
                                              (req.path == "/v1/memory" && hooks.lend_memory)));
                if (!is_gpu_route) {
                    send_error_response(client, is_anthropic_path, 404, "Not Found",
                                        "not_found_error", "not found", cfg.cors_origin);
                    closer.finish(cfd);
                    continue;
                }

                const auto gp = gpu_queue.push(ParsedWorkItem{cfd, std::move(req)});
                if (gp == BoundedQueue<ParsedWorkItem>::PushStatus::Full) {
                    send_error_response(client, is_anthropic_path, 503, "Service Unavailable",
                                        "overloaded_error", "server request queue full", cfg.cors_origin);
                    closer.finish(cfd);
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

    const bool teardown_ready =
        run_gpu_worker_loop(hooks, tokenizer, cfg, gpu_queue, metrics, power_state, closer, notify_stopping);

    g_stop.store(true, std::memory_order_release);
    stop_wake_guard.reset();
    compat::close_socket(sfd);
    io_queue.close();
    gpu_queue.close();
    if (accept_thread.joinable()) accept_thread.join();
    for (auto& th : reader_threads) {
        if (th.joinable()) th.join();
    }
    io_queue.drain([](socket_t& fd) { compat::close_socket(fd); });
    gpu_queue.drain([](ParsedWorkItem& it) { compat::close_socket(it.fd); });
    closer.stop();
    if (!teardown_ready) {
        err = "failed to reset dirty engine before shutdown";
        return 1;
    }
    std::fprintf(stderr, "[extensa-srv] stopped cleanly.\n");
    return 0;
}

}  // namespace extensa::server
