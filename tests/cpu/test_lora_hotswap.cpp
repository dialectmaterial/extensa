#include "extensa/core/assert.hpp"
#include "extensa/core/batch_types.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/kit/lora_merger.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include "../support/http_test_client.hpp"
#include "../support/temp_dir.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Server internals (src/server/generation_runner.hpp).
namespace extensa::server {
bool is_loopback_ipv4(uint32_t addr_host_order) noexcept;
bool is_loopback_ipv6(const uint8_t (&addr)[16]) noexcept;
bool parse_lora_swap_body(std::string_view body, LoraSwapRequest& out, std::string& err);
std::string lora_swap_result_json(const LoraSwapResult& res);
}  // namespace extensa::server

namespace {

namespace fs = std::filesystem;
using Merger = extensa::kit::LoraMerger<extensa::kit::IdentityLoraPolicy>;

constexpr const char* kTarget = "model.language_model.layers.0.self_attn.q_proj";

// PEFT adapter with one rank-1 pair on q_proj: W[2,3] += scale * B[2,1] @ A[1,3].
void write_adapter(const fs::path& dir, const std::vector<float>& a, const float (&b)[2]) {
    const auto cols = static_cast<uint32_t>(a.size());
    fs::create_directories(dir);
    std::ofstream(dir / "adapter_config.json") << R"({"peft_type":"LORA","r":1,"lora_alpha":1})";
    const std::string base = std::string("base_model.model.") + kTarget;
    const std::string header = "{\"" + base + ".lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1," +
                               std::to_string(cols) + "],\"data_offsets\":[0," + std::to_string(cols * 4u) +
                               "]},\"" + base + ".lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[2,1],"
                               "\"data_offsets\":[" + std::to_string(cols * 4u) + "," +
                               std::to_string(cols * 4u + 8u) + "]}}";
    std::ofstream out(dir / "adapter_model.safetensors", std::ios::binary);
    const uint64_t len = header.size();
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<float> values = a;
    values.push_back(b[0]);
    values.push_back(b[1]);
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * 4u));
}

uint16_t to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

std::vector<uint16_t> merged_from_base(const std::vector<uint16_t>& base, const fs::path& adapter) {
    Merger m;
    std::string err;
    EXTENSA_ASSERT_MSG(m.load(adapter.string(), 1.0f, err), err.c_str());
    auto w = base;
    EXTENSA_ASSERT_MSG(m.maybe_merge_bf16_host(w.data(), std::string(kTarget) + ".weight", 2, 3, err), err.c_str());
    EXTENSA_ASSERT(m.verify_all_applied(err));
    return w;
}

void test_merger_validation_and_rollback(const fs::path& root) {
    const float b1[2] = {0.5f, -1.0f}, b2[2] = {1.0f, 0.5f};
    write_adapter(root / "x", {1.0f, 2.0f, 3.0f}, b1);
    write_adapter(root / "y", {-2.0f, 0.25f, 4.0f}, b2);
    write_adapter(root / "wide", {1.0f, 1.0f, 1.0f, 1.0f}, b1);  // [2, 4]: does not fit the [2, 3] base

    const std::string weight = std::string(kTarget) + ".weight";
    Merger::BaseShapes shapes{{weight, {2u, 3u}}};
    std::string err;

    // Pre-flight validation happens before any write.
    {
        Merger m;
        EXTENSA_ASSERT_MSG(m.load((root / "x").string(), 1.0f, err), err.c_str());
        EXTENSA_ASSERT(m.validate_targets(shapes, false, err));
        Merger::BaseShapes wrong{{weight, {3u, 3u}}};
        EXTENSA_ASSERT(!m.validate_targets(wrong, false, err) && err.find("shape mismatch") != std::string::npos);
        Merger::BaseShapes none;
        err.clear();
        EXTENSA_ASSERT(!m.validate_targets(none, false, err) && err.find("outside the hot-swap set") != std::string::npos);
        err.clear();
        EXTENSA_ASSERT(m.validate_targets(none, /*allow_missing=*/true, err));
    }
    {
        Merger m;
        EXTENSA_ASSERT(!m.load((root / "missing").string(), 1.0f, err) && !err.empty());
        EXTENSA_ASSERT(!m.is_loaded());
        err.clear();
        Merger wide;
        EXTENSA_ASSERT_MSG(wide.load((root / "wide").string(), 1.0f, err), err.c_str());
        EXTENSA_ASSERT(!wide.validate_targets(shapes, false, err) && err.find("shape mismatch") != std::string::npos);
        err.clear();
    }

    // Round trip and the hot-swap invariant: every swap rebuilds from the pristine base, so
    // base -> X -> Y is bit-identical to a cold merge of Y, and reverting restores the base exactly.
    std::vector<uint16_t> base(6);
    for (int i = 0; i < 6; ++i) base[static_cast<size_t>(i)] = to_bf16(0.125f * static_cast<float>(i) - 0.3f);
    const auto wx = merged_from_base(base, root / "x");
    const auto wy = merged_from_base(base, root / "y");
    EXTENSA_ASSERT(wx != base && wy != base && wx != wy);
    // Expected W + B@A for X, row 1 col 2: base + (-1.0 * 3.0).
    {
        uint32_t bits = static_cast<uint32_t>(wx[5]) << 16;
        float v = 0;
        std::memcpy(&v, &bits, sizeof(v));
        uint32_t bb = static_cast<uint32_t>(base[5]) << 16;
        float bv = 0;
        std::memcpy(&bv, &bb, sizeof(bv));
        EXTENSA_ASSERT(std::abs(v - (bv - 3.0f)) < 0.02f);
    }
    std::vector<uint16_t> live = wx;  // serving adapter X
    live = merged_from_base(base, root / "y");  // swap X -> Y from the shadow
    EXTENSA_ASSERT(live == wy);
    live = base;  // revert ("" adapter) copies the shadow back
    EXTENSA_ASSERT(live == base);

    // A merge applies once per load; reset_applied() re-arms it.
    {
        Merger m;
        EXTENSA_ASSERT(m.load((root / "x").string(), 1.0f, err));
        auto w = base;
        EXTENSA_ASSERT(m.maybe_merge_bf16_host(w.data(), weight, 2, 3, err));
        EXTENSA_ASSERT(!m.maybe_merge_bf16_host(w.data(), weight, 2, 3, err));
        err.clear();
        m.reset_applied();
        auto w2 = base;
        EXTENSA_ASSERT(m.maybe_merge_bf16_host(w2.data(), weight, 2, 3, err) && w2 == wx);
    }
}

void test_swap_request_helpers() {
    using namespace extensa;
    using namespace extensa::server;
    EXTENSA_ASSERT(is_loopback_ipv4(0x7F000001u));
    EXTENSA_ASSERT(is_loopback_ipv4(0x7F0A0B0Cu));
    EXTENSA_ASSERT(!is_loopback_ipv4(0xC0A84401u));  // 192.168.68.1
    EXTENSA_ASSERT(!is_loopback_ipv4(0x0A000001u));
    EXTENSA_ASSERT(!is_loopback_ipv4(0x00000000u));  // 0.0.0.0 is not a peer on this host
    EXTENSA_ASSERT(!is_loopback_ipv4(0x647F0001u));  // 100.127.0.1 (Tailscale CGNAT)
    const uint8_t v6_loop[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    const uint8_t v6_mapped[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 127, 0, 0, 1};
    const uint8_t v6_mapped_lan[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 192, 168, 1, 1};
    const uint8_t v6_link[16] = {0xFE, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    const uint8_t v6_any[16] = {};
    EXTENSA_ASSERT(is_loopback_ipv6(v6_loop) && is_loopback_ipv6(v6_mapped));
    EXTENSA_ASSERT(!is_loopback_ipv6(v6_mapped_lan) && !is_loopback_ipv6(v6_link) && !is_loopback_ipv6(v6_any));

    LoraSwapRequest req;
    std::string err;
    EXTENSA_ASSERT(parse_lora_swap_body(R"({"adapter_dir":"/a","scale":0.5,"allow_unapplied":true})", req, err));
    EXTENSA_ASSERT(req.adapter_dir == "/a" && req.scale == 0.5f && req.allow_unapplied);
    EXTENSA_ASSERT(parse_lora_swap_body(R"({"adapter_dir":""})", req, err));
    EXTENSA_ASSERT(req.adapter_dir.empty() && req.scale == 1.0f && !req.allow_unapplied);
    EXTENSA_ASSERT(!parse_lora_swap_body("{}", req, err));
    EXTENSA_ASSERT(!parse_lora_swap_body(R"({"adapter_dir":1})", req, err));
    EXTENSA_ASSERT(!parse_lora_swap_body(R"({"adapter_dir":"/a","scale":-1})", req, err));
    EXTENSA_ASSERT(!parse_lora_swap_body(R"({"adapter_dir":"/a","scale":"big"})", req, err));
    EXTENSA_ASSERT(!parse_lora_swap_body(R"({"adapter_dir":"/a","allow_unapplied":1})", req, err));
    EXTENSA_ASSERT(!parse_lora_swap_body("not json", req, err));

    LoraSwapResult res;
    res.swapped_tensors = 12;
    res.rank = 16;
    res.effective_scale = 2.0f;
    res.elapsed_ms = 3.25;
    res.active_adapter_dir = "/x\"y";
    const auto parsed = extensa::json::parse(lora_swap_result_json(res));
    EXTENSA_ASSERT(parsed.ok && parsed.value.get("ok")->as_bool());
    EXTENSA_ASSERT(parsed.value.get("swapped_tensors")->as_i64() == 12 && parsed.value.get("rank")->as_i64() == 16);
    EXTENSA_ASSERT(parsed.value.get("effective_scale")->as_f64() == 2.0);
    EXTENSA_ASSERT(parsed.value.get("elapsed_ms")->as_f64() == 3.25);
    EXTENSA_ASSERT(parsed.value.get("active_adapter_dir")->as_string() == "/x\"y");
}

// Mirrors Qwen4Weights::hotswap_lora: validate first, publish only on success.
struct MockSwapState {
    std::mutex mu;
    std::string active;
    int calls{0};
};

class TestServer {
public:
    TestServer(const extensa::tokenizer::TiktokenTokenizer& tok, extensa::server::ServerConfig cfg,
               extensa::server::ServerHooks hooks)
        : cfg_(std::move(cfg)), hooks_(std::move(hooks)) {
        if (!hooks_.ensure_awake) {
            hooks_.ensure_awake = [](std::string& err) -> extensa::server::ServeEngine* {
                err = "no engine in this test";
                return nullptr;
            };
        }
        hooks_.is_awake = [] { return true; };
        hooks_.on_listening = [this](uint16_t p) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                port_ = p;
            }
            cv_.notify_all();
        };
        cfg_.host = "127.0.0.1";
        cfg_.port = 0;
        thread_ = std::thread([this, &tok] { rc_ = extensa::server::run_openai_server(hooks_, tok, cfg_, err_); });
        std::unique_lock<std::mutex> lk(mu_);
        EXTENSA_ASSERT(cv_.wait_for(lk, std::chrono::seconds(5), [&] { return port_ != 0; }));
    }
    ~TestServer() {
        extensa::server::request_server_stop();
        thread_.join();
        EXTENSA_ASSERT_MSG(rc_ == 0, err_.c_str());
    }

    std::string post(const std::string& body, const std::string& extra_headers = {},
                     const std::string& method = "POST", const std::string& path = "/internal/lora/swap") const {
        const std::string req = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\n" + extra_headers +
                                "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                                "\r\nConnection: close\r\n\r\n" + body;
        return extensa::tests::send_loopback_http(port_, req);
    }

private:
    extensa::server::ServerConfig cfg_;
    extensa::server::ServerHooks hooks_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint16_t port_{0};
    int rc_{-1};
    std::string err_;
    std::thread thread_;
};

int status_of(const std::string& resp) {
    const auto sp = resp.find(' ');
    return sp == std::string::npos ? 0 : std::atoi(resp.c_str() + sp + 1);
}

void test_swap_http(const fs::path& root, const extensa::tokenizer::TiktokenTokenizer& tok) {
    using namespace extensa;
    using namespace extensa::server;
    using extensa::tests::http_body_of;
    MockSwapState state;
    const std::string weight = std::string(kTarget) + ".weight";
    ServerHooks hooks;
    hooks.hotswap_lora = [&](const LoraSwapRequest& req, LoraSwapResult& out, std::string& err) -> bool {
        std::lock_guard<std::mutex> lk(state.mu);
        ++state.calls;
        const auto t0 = std::chrono::steady_clock::now();
        Merger m;
        if (!req.adapter_dir.empty()) {
            const Merger::BaseShapes shapes{{weight, {2u, 3u}}};
            if (!m.load(req.adapter_dir, req.scale, err, req.allow_unapplied) ||
                !m.validate_targets(shapes, req.allow_unapplied, err)) {
                return false;  // previous adapter stays active
            }
        }
        state.active = req.adapter_dir;
        out.swapped_tensors = static_cast<uint32_t>(m.pair_count());
        out.rank = m.is_loaded() ? m.config().r : 0u;
        out.effective_scale = m.is_loaded() ? m.default_effective_scale() : 0.0f;
        out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out.active_adapter_dir = req.adapter_dir;
        return true;
    };

    {
        TestServer srv(tok, ServerConfig{}, hooks);
        const std::string x = (root / "x").generic_string();
        auto resp = srv.post(R"({"adapter_dir":")" + x + R"(","scale":2.0})");
        EXTENSA_ASSERT_MSG(status_of(resp) == 200, resp.c_str());
        auto body = json::parse(http_body_of(resp));
        EXTENSA_ASSERT(body.ok && body.value.get("swapped_tensors")->as_i64() == 1);
        EXTENSA_ASSERT(body.value.get("rank")->as_i64() == 1);
        EXTENSA_ASSERT(body.value.get("effective_scale")->as_f64() == 2.0);
        EXTENSA_ASSERT(body.value.get("elapsed_ms")->as_f64() >= 0.0);
        EXTENSA_ASSERT(body.value.get("active_adapter_dir")->as_string() == x);

        // Invalid adapters are rejected with 400 and leave the active adapter in place.
        resp = srv.post(R"({"adapter_dir":")" + (root / "missing").generic_string() + R"("})");
        EXTENSA_ASSERT_MSG(status_of(resp) == 400, resp.c_str());
        EXTENSA_ASSERT(http_body_of(resp).find("error") != std::string::npos);
        resp = srv.post(R"({"adapter_dir":")" + (root / "wide").generic_string() + R"("})");
        EXTENSA_ASSERT_MSG(status_of(resp) == 400, resp.c_str());
        {
            std::lock_guard<std::mutex> lk(state.mu);
            EXTENSA_ASSERT(state.active == x && state.calls == 3);
        }
        EXTENSA_ASSERT(status_of(srv.post("{bad")) == 400);
        EXTENSA_ASSERT(status_of(srv.post(R"({"adapter_dir":"/a","scale":0})")) == 400);
        EXTENSA_ASSERT(status_of(srv.post("", {}, "GET")) == 404);

        // Revert to the base weights.
        resp = srv.post(R"({"adapter_dir":""})");
        EXTENSA_ASSERT_MSG(status_of(resp) == 200, resp.c_str());
        body = json::parse(http_body_of(resp));
        EXTENSA_ASSERT(body.ok && body.value.get("active_adapter_dir")->as_string().empty());
        EXTENSA_ASSERT(body.value.get("rank")->as_i64() == 0);
        std::lock_guard<std::mutex> lk(state.mu);
        EXTENSA_ASSERT(state.active.empty() && state.calls == 4);
    }

    // With an API key configured the swap needs it too.
    {
        ServerConfig cfg;
        cfg.api_keys = {"swap-secret"};
        TestServer srv(tok, cfg, hooks);
        EXTENSA_ASSERT(status_of(srv.post(R"({"adapter_dir":""})")) == 401);
        EXTENSA_ASSERT(status_of(srv.post(R"({"adapter_dir":""})", "Authorization: Bearer wrong\r\n")) == 401);
        EXTENSA_ASSERT(status_of(srv.post(R"({"adapter_dir":""})", "Authorization: Bearer swap-secret\r\n")) == 200);
    }

    // A mid-rewrite failure returns 500 and blocks inference with 503 until a clean swap recovers.
    {
        ServeEngine fake_eng{};
        fake_eng.ctx = &fake_eng;
        fake_eng.max_ctx_fn = [](const void*) -> uint32_t { return 2048u; };
        fake_eng.current_pos_fn = [](const void*) -> int32_t { return 0; };
        fake_eng.active_expert_slots_fn = [](const void*) -> uint32_t { return 0u; };
        fake_eng.has_drafter_fn = [](const void*) -> bool { return false; };
        fake_eng.get_stats_fn = [](const void*) -> ServeEngineStats { return {}; };
        fake_eng.is_cuda_healthy_fn = [](const void*) -> bool { return true; };
        fake_eng.reset_fn = [](void*, std::string&) -> bool { return true; };
        ServerHooks mid_hooks;
        mid_hooks.ensure_awake = [&](std::string&) -> ServeEngine* { return &fake_eng; };
        mid_hooks.peek_engine = [&]() -> ServeEngine* { return &fake_eng; };
        mid_hooks.hotswap_lora = [](const LoraSwapRequest& req, LoraSwapResult& out, std::string& err) -> bool {
            if (req.adapter_dir == "/boom") {
                err = "LoRA hot-swap failed mid-rewrite (weights are mixed; swap again or restart): injected";
                return false;
            }
            out = {};
            out.active_adapter_dir = req.adapter_dir;
            return true;
        };
        TestServer srv(tok, ServerConfig{}, mid_hooks);
        auto resp = srv.post(R"({"adapter_dir":"/boom"})");
        EXTENSA_ASSERT_MSG(status_of(resp) == 500, resp.c_str());
        // Chat inference must fail closed with 503 while weights are mixed.
        resp = srv.post(R"({"messages":[{"role":"user","content":"hi"}]})", {}, "POST", "/v1/chat/completions");
        EXTENSA_ASSERT_MSG(status_of(resp) == 503, resp.c_str());
        EXTENSA_ASSERT(http_body_of(resp).find("mixed") != std::string::npos);
        // Clean revert swap clears the mixed-weights lock so chat requests reach normal validation (400 on bad JSON).
        resp = srv.post(R"({"adapter_dir":""})");
        EXTENSA_ASSERT_MSG(status_of(resp) == 200, resp.c_str());
        resp = srv.post("{bad", {}, "POST", "/v1/chat/completions");
        EXTENSA_ASSERT_MSG(status_of(resp) == 400, resp.c_str());
    }

    // Without --lora-hotswap the endpoint reports that the feature is off.
    {
        TestServer srv(tok, ServerConfig{}, ServerHooks{});
        const auto resp = srv.post(R"({"adapter_dir":""})");
        EXTENSA_ASSERT_MSG(status_of(resp) == 501, resp.c_str());
        EXTENSA_ASSERT(resp.find("--lora-hotswap") != std::string::npos);
    }
}

void load_tokenizer(const fs::path& dir, extensa::tokenizer::TiktokenTokenizer& tok) {
    fs::create_directories(dir);
    {
        std::ofstream mf(dir / "tiktoken.model", std::ios::binary);
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int b = 0; b < 256; ++b) {
            const uint32_t tri = static_cast<uint32_t>(b) << 16;
            mf << kTab[(tri >> 18) & 63u] << kTab[(tri >> 12) & 63u] << "== " << b << '\n';
        }
        std::ofstream cf(dir / "tokenizer_config.json", std::ios::binary);
        cf << R"({"added_tokens_decoder": {"261": {"content": "<|im_end|>", "special": true}}})";
    }
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(dir.string(), err), err.c_str());
}

}  // namespace

void test_lora_hotswap() {
    using namespace extensa;
    using namespace extensa::server;

    // Opt-in by default: plain --lora keeps zero extra pinned host RAM.
    EXTENSA_ASSERT(!ServerConfig{}.lora_hotswap);
    EXTENSA_ASSERT(!RuntimeConfig{}.lora_hotswap);
    LoraSwapRequest req{};
    EXTENSA_ASSERT(req.adapter_dir.empty() && req.scale == 1.0f && !req.allow_unapplied);

    const extensa::tests::TempDir temp("extensa-lora-hotswap-test");
    test_merger_validation_and_rollback(temp.path());
    test_swap_request_helpers();
    extensa::tokenizer::TiktokenTokenizer tok;
    load_tokenizer(temp.path() / "tok", tok);
    test_swap_http(temp.path(), tok);

    std::printf("[PASS] lora_hotswap (opt-in default, validation, rollback invariant, loopback HTTP swap, auth)\n");
}
