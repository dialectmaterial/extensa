#include "../src/core/cache_paths.hpp"
#include "test_common.hpp"
#include "extensa/core/agent_setup.hpp"
#include "extensa/core/json.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "test_fp16_scalar.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/lora.hpp"
#include "test_w1_cpu.hpp"
#include "test_w2_sc6.hpp"
#include "test_w2_spec.hpp"
#include "test_w2_lmhead.hpp"
#include "test_w2_prefill.hpp"
#include "test_w5c_unified_spec.hpp"
#endif

#include <cstring>

#ifdef EXTENSA_MODEL_QWEN4_MOE
static void test_lora_partial_cpu() {
    namespace fs = std::filesystem;
    using namespace extensa::models::qwen4_moe;
    const auto dir = fs::temp_directory_path() / ("extensa_partial_" + std::to_string(extensa::compat::current_pid()));
    fs::create_directories(dir);
    std::ofstream(dir / "adapter_config.json") << R"({"peft_type":"LORA","r":1,"lora_alpha":1})";
    const std::string header = R"({
        "model.layers.0.mlp.experts.base_layer.lora_A.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]},
        "model.layers.0.mlp.experts.base_layer.lora_B.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[8,16]},
        "model.layers.0.mlp.shared_expert.up_proj.lora_A.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[16,20]},
        "model.layers.0.mlp.shared_expert.up_proj.lora_B.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[20,24]}
    })";
    {
        std::ofstream out(dir / "adapter_model.safetensors", std::ios::binary);
        const uint64_t len = header.size();
        const float values[] = {1, 1, 1, 1, 1, 1};
        out.write(reinterpret_cast<const char*>(&len), sizeof(len));
        out.write(header.data(), header.size());
        out.write(reinterpret_cast<const char*>(values), sizeof(values));
    }
    LoraAdapter adapter;
    std::string err;
    EXTENSA_ASSERT(!adapter.load(dir.string(), 1, err) && err.find("rank mismatch") != std::string::npos);
    err.clear();
    EXTENSA_ASSERT_MSG(adapter.load(dir.string(), 1, err, true), err.c_str());
    EXTENSA_ASSERT(adapter.pair_count() == 1 && !adapter.verify_all_applied(err));
    err.clear();
    uint16_t weight = 0;
    EXTENSA_ASSERT(adapter.maybe_merge_cpu(&weight, "model.layers.0.mlp.shared_expert.up_proj.weight", 1, 1, err));
    EXTENSA_ASSERT(weight == 0x3f80 && adapter.verify_all_applied(err));
    adapter.close();
    fs::remove_all(dir);
    std::printf("[PASS] strict and partial routed-expert LoRA loading and shared-expert CPU merge\n");
}

static void test_prompt_undo_guards() {
    using namespace extensa::models::qwen4_moe;
    constexpr int32_t page = kernels::QsaKvView::kPageTokens;
    struct Page { int32_t nvme_slot{-1}; };
    std::vector<Page> pages(5);
    pages[0].nvme_slot = 7;  // Completed earlier pages can stay on disk.
    pages[4].nvme_slot = 2;  // Ignore metadata outside the allocated range.
    EXTENSA_ASSERT(kv_rewind_safe(pages, 4, page + 1));
    pages[1].nvme_slot = 0;
    EXTENSA_ASSERT(!kv_rewind_safe(pages, 4, page + 1));
    EXTENSA_ASSERT(kv_rewind_safe(pages, 4, 2 * page));
    pages[2].nvme_slot = 3;
    EXTENSA_ASSERT(!kv_rewind_safe(pages, 4, 2 * page));
    pages[2].nvme_slot = -1;
    pages[3].nvme_slot = 4;
    EXTENSA_ASSERT(!kv_rewind_safe(pages, 4, 2 * page + 1));
    EXTENSA_ASSERT(kv_rewind_safe(pages, 4, 4 * page));
    EXTENSA_ASSERT(!kv_rewind_safe(pages, 4, 4 * page + 1));
    EXTENSA_ASSERT(!kv_rewind_safe(pages, 6, page));

    PrefixLogitCache logits(2);
    const float value = 1.0f;
    logits.store({1}, &value, 1);
    logits.store({2}, &value, 1);
    EXTENSA_ASSERT(logits.contains_exact({1}) && !logits.contains_exact({3}));
    EXTENSA_ASSERT(logits.hits() == 0 && logits.misses() == 0);
    logits.store({3}, &value, 1);
    EXTENSA_ASSERT(!logits.contains_exact({1}));  // Probes leave LRU order intact.
    EXTENSA_ASSERT(logits.find_exact({2}) && !logits.find_exact({1}));
    EXTENSA_ASSERT(logits.hits() == 1 && logits.misses() == 1);
}

static void test_decode_abort_and_restore() {
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;
    const std::vector<int32_t> prompt(16, 1), generated{2, 3, 4, 5};
    auto live = prompt;
    live.insert(live.end(), generated.begin(), generated.end() - 1);
    ServeEngine engine;
    engine.ctx = &live;
    engine.salvage_fn = [](void* ctx, const auto& ids, const auto& output, std::string&) {
        return matches_decode_history(*static_cast<const std::vector<int32_t>*>(ctx), ids, output);
    };
    std::string err;
    GenerationStatus result;
    result.cancel_decode(engine, true, prompt, generated, err);
    EXTENSA_ASSERT(!is_result_dirty(result) && !result.client_alive);
    EXTENSA_ASSERT(live.size() > prompt.size() + 2 && live.back() == 4);
    EXTENSA_ASSERT(!should_auto_park(live.size(), result.decode_salvaged));
    EXTENSA_ASSERT(should_auto_park(live.size(), false));

    result.cancel_decode(engine, false, prompt, generated, err);
    EXTENSA_ASSERT(is_result_dirty(result));
    // Failed SSE sends can interrupt a partially emitted speculative step.
    // A successful prompt undo does not require the last generated token.
    engine.finish_undo_fn = [](void* ctx, const auto& ids, bool cancel, std::string&) -> std::optional<bool> {
        if (!cancel) return std::nullopt;
        auto& history = *static_cast<std::vector<int32_t>*>(ctx);
        if (ids.size() > history.size() || !std::equal(ids.begin(), ids.end(), history.begin())) return false;
        history.resize(ids.size());
        return true;
    };
    result.finish_prompt(engine, prompt, true, err);
    EXTENSA_ASSERT(is_result_dirty(result) && live.size() > prompt.size());
    result.finish_prompt(engine, prompt, false, err);
    EXTENSA_ASSERT(!is_result_dirty(result) && live == prompt);
    auto mismatch = prompt;
    mismatch[0]++;
    result.finish_prompt(engine, mismatch, false, err);
    EXTENSA_ASSERT(is_result_dirty(result));
    live.insert(live.end(), generated.begin(), generated.end() - 1);
    result.prefill_cancelled = true;
    result.finish_prompt(engine, prompt, false, err);
    EXTENSA_ASSERT(is_result_dirty(result) && live.size() > prompt.size());
    result = {};
    engine.finish_undo_fn = nullptr;
    live.back() = 9;
    result.cancel_decode(engine, true, prompt, generated, err);
    EXTENSA_ASSERT(is_result_dirty(result));
    live.back() = 4;
    engine.is_cuda_healthy_fn = [](const void*) { return false; };
    result.cancel_decode(engine, true, prompt, generated, err);
    EXTENSA_ASSERT(is_result_dirty(result));
    result = {};
    result.prefill_cancelled = true;
    EXTENSA_ASSERT(is_result_dirty(result));
    result = {};
    result.stop_reason = StopReasonKind::Error;
    EXTENSA_ASSERT(is_result_dirty(result));
    result = {};
    result.client_alive = false;
    result.stop_reason = StopReasonKind::Cancelled;  // failed send
    EXTENSA_ASSERT(is_result_dirty(result));

    DFlash2Drafter drafter;
    auto& sam = drafter.shadow_sam();
    sam.sync_tokens(generated.data(), generated.size(), [](int32_t) { return std::string("abandoned"); });
    EXTENSA_ASSERT(sam.indexed_tokens() == generated.size() && sam.canonical_bytes() > 0);
    EXTENSA_ASSERT(drafter.restore_ring_checkpoint({}, nullptr, err));
    EXTENSA_ASSERT(!sam.indexed_tokens() && !sam.raw_bytes() && !sam.canonical_bytes());
    sam.sync_tokens(prompt.data(), generated.size(), [](int32_t) { return std::string("x"); });
    EXTENSA_ASSERT(sam.raw_bytes() == generated.size());
    std::puts("Decode abort and ShadowViewSam restore tests passed");
}

static void test_sleeping_weights() {
    using namespace extensa::models::qwen4_moe;
    SleepingWeights cache;
    constexpr uint64_t enough = SleepingWeights::kHeadroom;
    std::string err;
    Qwen4HostWeights source, restored;
    EXTENSA_ASSERT(source.pinned_experts.reserve_thp_host(4096, err));
    auto* bytes = source.pinned_experts.host_base();
    bytes[0] = 42;
    source.host_embed_tokens = {7, 9};
    source.expert_layout = ExpertSlotLayout::packed_sc6();
    source.expert_cpu_only = {1};
    source.sc6_outlier_count = 1;
    source.sc6_outlier_scales_.push_back(std::make_unique<uint8_t[]>(1));
    auto* scales = source.sc6_outlier_scales_[0].get();
    EXTENSA_ASSERT(!cache.retain(source, 1, enough - 1, true));
    EXTENSA_ASSERT(!cache.retain(source, 1, enough, false));
    EXTENSA_ASSERT(cache.retain(source, 1, enough, true));
    EXTENSA_ASSERT(!source.pinned_experts.host_base() && cache.present());
    EXTENSA_ASSERT(cache.take(restored, 1, enough, true));
    EXTENSA_ASSERT(!cache.present() && restored.pinned_experts.host_base() == bytes && bytes[0] == 42);
    EXTENSA_ASSERT(!restored.pinned_experts.dev_base() && !restored.pinned_experts.pinned_bytes());
    EXTENSA_ASSERT(restored.host_embed_tokens.at(1) == 9 && restored.expert_layout.sc6);
    EXTENSA_ASSERT(restored.expert_cpu_only.at(0) && restored.sc6_outlier_count == 1);
    EXTENSA_ASSERT(restored.sc6_outlier_scales_.at(0).get() == scales);
    EXTENSA_ASSERT(cache.retain(restored, 1, enough, true));
    EXTENSA_ASSERT(!cache.take(source, 2, enough, true) && !cache.present());
    for (int i = 0; i < 4; ++i) {
        EXTENSA_ASSERT(source.pinned_experts.reserve_thp_host(4096, err));
        EXTENSA_ASSERT(cache.retain(source, 1, enough, true));
        if (i == 0) cache.trim(enough - 1, true);
        if (i == 1) cache.trim(enough, false);
        if (i == 2) cache.clear();  // shutdown
        if (i == 3) EXTENSA_ASSERT(!cache.take(restored, 1, 0, true));
        EXTENSA_ASSERT(!cache.present());
    }
    std::printf("[PASS] sleeping weights ownership, fingerprint, pressure, fatal error and shutdown\n");
}
#endif

static void test_warm_cache_paths() {
    namespace fs = std::filesystem;
    using extensa::warm_cache_path;
    using enum extensa::WarmAccess;
#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const auto tmp = fs::absolute(fs::temp_directory_path()) / ("extensa_warm_" + std::to_string(pid));
    EXTENSA_ASSERT(fs::create_directory(tmp));
    const auto model = tmp / "a" / "same model";
    const auto other = tmp / "b" / "same model";
    fs::create_directories(model);
    fs::create_directories(other);
    const auto xdg = (tmp / "xdg").string();
    const auto home = (tmp / "home").string();
    const auto resolve = [&](const fs::path& dir, extensa::WarmAccess access, const char* cache,
                             const char* profile = "") {
        return fs::path(warm_cache_path(dir.string(), profile, access, {cache, home.c_str(), nullptr}));
    };
    const auto target = resolve(model, Read, xdg.c_str());
    EXTENSA_ASSERT(target.parent_path() == tmp / "xdg/extensa/warm-cache");
    EXTENSA_ASSERT(target.filename().string().starts_with("same-model-") && target.extension() == ".bin");
    EXTENSA_ASSERT(!fs::exists(target.parent_path()));
    EXTENSA_ASSERT(resolve(model / ".", Read, xdg.c_str()) == target);
    EXTENSA_ASSERT(resolve(other, Read, xdg.c_str()) != target);
    const auto fallback = tmp / "home/.cache/extensa/warm-cache" / target.filename();
    EXTENSA_ASSERT(resolve(model, Read, nullptr) == fallback);
    EXTENSA_ASSERT(resolve(model, Read, "relative") == fallback);
    const auto local = warm_cache_path(model.string(), "", Read, {nullptr, home.c_str(), xdg.c_str()});
    EXTENSA_ASSERT(fs::path(local) == target);
    const auto legacy = model / ".extensa-warm-cache.bin";
    std::ofstream(legacy) << "legacy";
    EXTENSA_ASSERT(resolve(model, Read, xdg.c_str()) == legacy);
    EXTENSA_ASSERT(resolve(model, Write, xdg.c_str()) == target);
    EXTENSA_ASSERT(fs::is_directory(target.parent_path()));
    std::ofstream(target) << "new";
    EXTENSA_ASSERT(resolve(model, Read, xdg.c_str()) == target && fs::exists(legacy));
    for (auto access : {Read, Write}) {
        EXTENSA_ASSERT(resolve(model, access, xdg.c_str(), "custom.bin") == "custom.bin");
    }
    fs::remove_all(tmp);
    std::puts("Warm cache path tests passed");
}

static void test_reasoning_effort_table() {
    using namespace extensa::tokenizer;
    struct Case { const char* raw; const char* canon; const char* qwen; };
    static constexpr Case kCases[] = {
        {"off", "off", "off"},          {"None", "off", "off"},        {"disabled", "off", "off"},
        {"minimal", "minimal", "low"}, {"low", "low", "low"},          {" Medium ", "medium", "high"},
        {"high", "high", "high"},       {"xhigh", "xhigh", "xhigh"},    {"MAX", "xhigh", "xhigh"},
        {"0", "off", "off"},            {"0.0", "off", "off"},          {"0.1", "0.1", "low"},
        {"0.5", "0.5", "high"},         {"0.50", "0.5", "high"},        {".7", "0.7", "high"},
        {"0.95", "0.95", "xhigh"},      {"1", "1", "xhigh"},            {"1.0", "1", "xhigh"},
        {"0.00001", "0.00001", "low"},
    };
    for (const auto& c : kCases) {
        EXTENSA_ASSERT_MSG(normalize_reasoning_effort(c.raw) == c.canon, c.raw);
        EXTENSA_ASSERT_MSG(qwen4_template_effort(c.raw) == c.qwen, c.raw);
    }
    for (const char* bad : {"", " ", "bogus", "1.5", "-0.3", "-0", "+0.5", "1e-1", "inf", "nan", "0x1", "0..5", ".", "0.5/1"}) {
        EXTENSA_ASSERT_MSG(normalize_reasoning_effort(bad).empty(), bad);
        EXTENSA_ASSERT_MSG(qwen4_template_effort(bad) == "high", bad);    // ChatOptions default
    }
    std::printf("[PASS] reasoning effort table (canonical 6 levels + numerics; Qwen4 4-level fold)\n");
}

static void test_agent_setup() {
    namespace fs = std::filesystem;
    using namespace extensa::setup;

    EXTENSA_ASSERT(SetupOptions{}.context_window == 16384u);
    const auto agents = list_agents();
    EXTENSA_ASSERT(agents.size() == 5u);

#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const fs::path tmp_dir = fs::temp_directory_path() / ("extensa_setup_test_" + std::to_string(pid));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // 1. JSON agents (pi, omp, claude-code, opencode): dry-run, apply preserving keys, redaction, check, uninstall.
    for (const char* ag : {"pi", "omp", "claude-code", "opencode"}) {
        const fs::path cfg = tmp_dir / (std::string(ag) + ".json");
        {
            std::ofstream out(cfg);
            out << "{\"keep_me\": 123, \"theme\": \"dark\"}\n";
        }
        SetupOptions o;
        o.agent = ag;
        o.base_url = "http://127.0.0.1:8087";
        o.model_id = "extensa-qwen4";
        o.api_key = "super-secret-token";
        o.config_path_override = cfg.string();

        // Dry run must NOT modify file and MUST redact non-default key.
        o.mode = Mode::DryRun;
        auto r_dry = run_agent_setup(o);
        EXTENSA_ASSERT(r_dry.ok);
        EXTENSA_ASSERT(r_dry.preview.find("super-secret-token") == std::string::npos);
        EXTENSA_ASSERT(r_dry.preview.find("<REDACTED>") != std::string::npos);

        // Check before apply -> false.
        o.mode = Mode::Check;
        auto r_chk0 = run_agent_setup(o);
        EXTENSA_ASSERT(!r_chk0.configured);

        // Apply -> writes atomically, preserves existing keys.
        o.mode = Mode::Apply;
        auto r_app = run_agent_setup(o);
        EXTENSA_ASSERT(r_app.ok && r_app.configured);
        auto parsed = extensa::json::parse_file(cfg.string());
        EXTENSA_ASSERT(parsed.ok && parsed.value.is_object());
        EXTENSA_ASSERT(parsed.value.get("keep_me") != nullptr && parsed.value.get("keep_me")->as_i64() == 123);
        // Atomic write (fsync temp, rename, fsync dir) leaves no temp file and keeps 0600.
        for (const auto& de : fs::directory_iterator(tmp_dir)) {
            EXTENSA_ASSERT(de.path().filename().string().find(".extensa-tmp.") == std::string::npos);
        }
#ifndef _WIN32
        EXTENSA_ASSERT((fs::status(cfg).permissions() & (fs::perms::group_all | fs::perms::others_all)) ==
                       fs::perms::none);
#endif

        // Check after apply -> true.
        o.mode = Mode::Check;
        auto r_chk1 = run_agent_setup(o);
        EXTENSA_ASSERT(r_chk1.ok && r_chk1.configured);

        // Uninstall -> removes Extensa entry while keeping keep_me.
        o.mode = Mode::Uninstall;
        auto r_un = run_agent_setup(o);
        EXTENSA_ASSERT(r_un.ok);
        auto parsed2 = extensa::json::parse_file(cfg.string());
        EXTENSA_ASSERT(parsed2.ok && parsed2.value.get("keep_me") != nullptr);
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);
    }

    // 1b. Conflict protection: claude-code apply & uninstall refuse to clobber a non-Extensa URL unless --force.
    {
        const fs::path cfg = tmp_dir / "claude-conflict.json";
        {
            std::ofstream out(cfg);
            out << "{\"env\":{\"ANTHROPIC_BASE_URL\":\"https://api.example.com\",\"ANTHROPIC_AUTH_TOKEN\":\"keep\"}}\n";
        }
        SetupOptions o;
        o.agent = "claude-code";
        o.base_url = "http://127.0.0.1:8087";
        o.config_path_override = cfg.string();

        o.mode = Mode::Apply;
        auto r_blk = run_agent_setup(o);
        EXTENSA_ASSERT(!r_blk.ok && !r_blk.error.empty());

        o.mode = Mode::Uninstall;
        auto r_unblk = run_agent_setup(o);
        EXTENSA_ASSERT(!r_unblk.ok && !r_unblk.error.empty());

        auto still = extensa::json::parse_file(cfg.string());
        EXTENSA_ASSERT(still.ok && still.value.get("env")->get("ANTHROPIC_BASE_URL")->as_string_or("") == "https://api.example.com");

        o.force = true;
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
    }

    // 1c. B4e (Claude Code): protect pre-existing ANTHROPIC_MODEL and ANTHROPIC_AUTH_TOKEN without --force,
    //     never echo secrets in errors, and preserve non-matching user values on --uninstall.
    {
        const fs::path cfg = tmp_dir / "claude-b4e.json";
        {
            std::ofstream out(cfg);
            out << "{\"env\":{\"ANTHROPIC_MODEL\":\"opus\"}}\n";
        }
        SetupOptions o;
        o.agent = "claude-code";
        o.base_url = "http://127.0.0.1:8087";
        o.model_id = "qwen4-35b-a3b";
        o.api_key = "local-extensa";
        o.config_path_override = cfg.string();
        o.mode = Mode::Apply;
        auto r1 = run_agent_setup(o);
        EXTENSA_ASSERT(!r1.ok && r1.error.find("ANTHROPIC_MODEL") != std::string::npos);
        auto p1 = extensa::json::parse_file(cfg.string());
        EXTENSA_ASSERT(p1.ok && p1.value.get("env")->get("ANTHROPIC_MODEL")->as_string_or("") == "opus");

        // Pre-existing ANTHROPIC_AUTH_TOKEN without ANTHROPIC_BASE_URL must also be refused without leaking secret.
        {
            std::ofstream out(cfg);
            out << "{\"env\":{\"ANTHROPIC_AUTH_TOKEN\":\"sk-ant-top-secret\"}}\n";
        }
        auto r2 = run_agent_setup(o);
        EXTENSA_ASSERT(!r2.ok && r2.error.find("ANTHROPIC_AUTH_TOKEN") != std::string::npos);
        EXTENSA_ASSERT(r2.error.find("sk-ant-top-secret") == std::string::npos);

        // If ANTHROPIC_BASE_URL matches Extensa but user customized ANTHROPIC_MODEL/TOKEN, --uninstall preserves them.
        {
            std::ofstream out(cfg);
            out << "{\"env\":{\"ANTHROPIC_BASE_URL\":\"http://127.0.0.1:8087\","
                   "\"ANTHROPIC_MODEL\":\"opus\",\"ANTHROPIC_AUTH_TOKEN\":\"sk-ant-top-secret\"}}\n";
        }
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);  // model mismatch must fail --check
        o.mode = Mode::Uninstall;
        auto r3 = run_agent_setup(o);
        EXTENSA_ASSERT(r3.ok);
        EXTENSA_ASSERT(r3.message.find("WARNING: preserved non-matching") != std::string::npos);
        auto p3 = extensa::json::parse_file(cfg.string());
        EXTENSA_ASSERT(p3.ok && p3.value.get("env")->get("ANTHROPIC_BASE_URL") == nullptr);
        EXTENSA_ASSERT(p3.value.get("env")->get("ANTHROPIC_MODEL")->as_string_or("") == "opus");
        EXTENSA_ASSERT(p3.value.get("env")->get("ANTHROPIC_AUTH_TOKEN")->as_string_or("") == "sk-ant-top-secret");

        // P2-7: Claude --check with explicit --api-key must verify the token value.
        {
            std::ofstream out(cfg);
            out << "{\"env\":{\"ANTHROPIC_BASE_URL\":\"http://127.0.0.1:8087\","
                   "\"ANTHROPIC_MODEL\":\"qwen4-35b-a3b\",\"ANTHROPIC_AUTH_TOKEN\":\"real-tok\"}}\n";
        }
        SetupOptions oc = o;
        oc.mode = Mode::Check;
        oc.api_key = "wrong-tok";
        oc.api_key_explicit = true;
        EXTENSA_ASSERT(!run_agent_setup(oc).configured);
        oc.api_key = "real-tok";
        EXTENSA_ASSERT(run_agent_setup(oc).configured);
    }

    // 1d. Nested key & sibling model preservation for pi & opencode, P1-3 apiKey/model-customization guard,
    //     P2-2 wrong-typed JSON container rejection, and opencode JSONC comment rejection.
    {
        const fs::path pi_cfg = tmp_dir / "pi-nested.json";
        {
            std::ofstream out(pi_cfg);
            out << "{\"providers\":{\"extensa\":{\"baseUrl\":\"http://127.0.0.1:8087/v1\","
                   "\"api\":\"openai-completions\",\"apiKey\":\"local-extensa\",\"customHeader\":\"keep-me\","
                   "\"models\":[{\"id\":\"sibling-model\",\"name\":\"Sibling\"}]}}}\n";
        }
        SetupOptions o;
        o.agent = "pi";
        o.base_url = "http://127.0.0.1:8087";
        o.model_id = "qwen4-35b-a3b";
        o.config_path_override = pi_cfg.string();
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);  // model not present yet
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        EXTENSA_ASSERT(run_agent_setup(o).ok);  // idempotent re-apply with identical settings
        auto p = extensa::json::parse_file(pi_cfg.string());
        EXTENSA_ASSERT(p.ok);
        const auto* prov = p.value.get("providers")->get("extensa");
        EXTENSA_ASSERT(prov && prov->get("customHeader") && prov->get("customHeader")->as_string_or("") == "keep-me");
        EXTENSA_ASSERT(prov->get("models")->as_array().size() == 2u);
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        auto p2 = extensa::json::parse_file(pi_cfg.string());
        const auto* prov2 = p2.value.get("providers")->get("extensa");
        EXTENSA_ASSERT(prov2 != nullptr && prov2->get("models")->as_array().size() == 1u);
        EXTENSA_ASSERT(prov2->get("models")->as_array()[0].get("id")->as_string_or("") == "sibling-model");
        EXTENSA_ASSERT(prov2->get("customHeader")->as_string_or("") == "keep-me");

        // P1: even when removing the ONLY model, preserve the provider shell if custom user fields exist.
        const fs::path pi_shell = tmp_dir / "pi-shell.json";
        std::ofstream(pi_shell)
            << "{\"providers\":{\"extensa\":{\"baseUrl\":\"http://127.0.0.1:8087/v1\","
               "\"api\":\"openai-completions\",\"apiKey\":\"local-extensa\",\"customHeader\":\"keep-me\","
               "\"models\":[]}}}\n";
        o.config_path_override = pi_shell.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        auto psh = extensa::json::parse_file(pi_shell.string());
        const auto* prov_sh = psh.value.get("providers")->get("extensa");
        EXTENSA_ASSERT(prov_sh != nullptr && prov_sh->get("models")->as_array().empty());
        EXTENSA_ASSERT(prov_sh->get("customHeader")->as_string_or("") == "keep-me");
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        // P1 (r4): Pi --uninstall with custom fields and NO `models` key preserves the provider shell.
        const fs::path pi_nomod = tmp_dir / "pi-nomod-custom.json";
        std::ofstream(pi_nomod)
            << "{\"providers\":{\"extensa\":{\"baseUrl\":\"http://127.0.0.1:8087/v1\","
               "\"api\":\"openai-completions\",\"apiKey\":\"local-extensa\",\"customHeader\":\"keep-nomod\"}}}\n";
        o.config_path_override = pi_nomod.string();
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        auto pnm = extensa::json::parse_file(pi_nomod.string());
        const auto* prov_nm = pnm.value.get("providers")->get("extensa");
        EXTENSA_ASSERT(prov_nm != nullptr && prov_nm->get("baseUrl") == nullptr);
        EXTENSA_ASSERT(prov_nm->get("customHeader")->as_string_or("") == "keep-nomod");

        // P1-3 (Pi): custom apiKey and customized matching model must NOT be overwritten without --force.
        const fs::path pi_key = tmp_dir / "pi-apikey.json";
        const std::string pi_key_body =
            "{\"providers\":{\"extensa\":{\"baseUrl\":\"http://127.0.0.1:8087/v1\","
            "\"api\":\"openai-completions\",\"apiKey\":\"!op read secret\",\"models\":[]}}}\n";
        std::ofstream(pi_key) << pi_key_body;
        o.config_path_override = pi_key.string();
        o.mode = Mode::Apply;
        o.force = false;
        auto r_pi_key = run_agent_setup(o);
        EXTENSA_ASSERT(!r_pi_key.ok && r_pi_key.error.find("apiKey") != std::string::npos);
        EXTENSA_ASSERT(r_pi_key.error.find("!op read secret") == std::string::npos);
        {
            std::ifstream in(pi_key);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body == pi_key_body);
        }
        const fs::path pi_custom_mod = tmp_dir / "pi-custom-model.json";
        std::ofstream(pi_custom_mod)
            << "{\"providers\":{\"extensa\":{\"baseUrl\":\"http://127.0.0.1:8087/v1\","
               "\"api\":\"openai-completions\",\"apiKey\":\"local-extensa\","
               "\"models\":[{\"id\":\"qwen4-35b-a3b\",\"contextWindow\":65536}]}}}\n";
        o.config_path_override = pi_custom_mod.string();
        auto r_pi_mod = run_agent_setup(o);
        EXTENSA_ASSERT(!r_pi_mod.ok && r_pi_mod.error.find("custom settings") != std::string::npos);
        o.force = true;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.force = false;

        const fs::path oc_cfg = tmp_dir / "opencode-nested.json";
        {
            std::ofstream out(oc_cfg);
            out << "{\"provider\":{\"extensa\":{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"Extensa\","
                   "\"options\":{\"baseURL\":\"http://127.0.0.1:8087/v1\",\"apiKey\":\"local-extensa\",\"timeout\":60000},"
                   "\"models\":{\"sibling-model\":{\"name\":\"Sibling\"}}}}}\n";
        }
        o.agent = "opencode";
        o.config_path_override = oc_cfg.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        auto op = extensa::json::parse_file(oc_cfg.string());
        const auto* oprov = op.value.get("provider")->get("extensa");
        EXTENSA_ASSERT(oprov->get("options")->get("timeout")->as_i64() == 60000);
        EXTENSA_ASSERT(oprov->get("models")->get("sibling-model") != nullptr);
        EXTENSA_ASSERT(oprov->get("models")->get("qwen4-35b-a3b") != nullptr);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        auto op2 = extensa::json::parse_file(oc_cfg.string());
        const auto* oprov2 = op2.value.get("provider")->get("extensa");
        EXTENSA_ASSERT(oprov2 != nullptr && oprov2->get("models")->get("sibling-model") != nullptr);
        EXTENSA_ASSERT(oprov2->get("models")->get("qwen4-35b-a3b") == nullptr);

        // P1: even when removing the ONLY model in OpenCode, preserve provider shell if custom options exist.
        const fs::path oc_shell = tmp_dir / "opencode-shell.json";
        std::ofstream(oc_shell)
            << "{\"provider\":{\"extensa\":{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"Extensa\","
               "\"options\":{\"baseURL\":\"http://127.0.0.1:8087/v1\",\"apiKey\":\"local-extensa\",\"timeout\":60000},"
               "\"models\":{}}}}\n";
        o.config_path_override = oc_shell.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        auto osh = extensa::json::parse_file(oc_shell.string());
        const auto* oprov_sh = osh.value.get("provider")->get("extensa");
        EXTENSA_ASSERT(oprov_sh != nullptr && oprov_sh->get("options")->get("timeout")->as_i64() == 60000);
        EXTENSA_ASSERT(oprov_sh->get("models")->as_object().empty());
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        // P1 (r4): OpenCode --uninstall with custom options and NO `models` key preserves the provider shell.
        const fs::path oc_nomod = tmp_dir / "opencode-nomod-custom.json";
        std::ofstream(oc_nomod)
            << "{\"provider\":{\"extensa\":{\"npm\":\"@ai-sdk/openai-compatible\",\"name\":\"Extensa (local)\","
               "\"options\":{\"baseURL\":\"http://127.0.0.1:8087/v1\",\"apiKey\":\"local-extensa\",\"timeout\":60000}}}}\n";
        o.config_path_override = oc_nomod.string();
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        auto onm = extensa::json::parse_file(oc_nomod.string());
        const auto* oprov_nm = onm.value.get("provider")->get("extensa");
        EXTENSA_ASSERT(oprov_nm != nullptr && oprov_nm->get("options")->get("baseURL") == nullptr);
        EXTENSA_ASSERT(oprov_nm->get("options")->get("timeout")->as_i64() == 60000);

        // P1-3 (OpenCode): custom options.apiKey and customized matching model refused without --force.
        const fs::path oc_key = tmp_dir / "opencode-apikey.json";
        std::ofstream(oc_key)
            << "{\"provider\":{\"extensa\":{\"npm\":\"@ai-sdk/openai-compatible\","
               "\"options\":{\"baseURL\":\"http://127.0.0.1:8087/v1\",\"apiKey\":\"{env:MYKEY}\"},"
               "\"models\":{\"qwen4-35b-a3b\":{\"name\":\"Custom\",\"limit\":{\"context\":32768}}}}}}\n";
        o.config_path_override = oc_key.string();
        o.mode = Mode::Apply;
        o.force = false;
        auto r_oc_key = run_agent_setup(o);
        EXTENSA_ASSERT(!r_oc_key.ok && r_oc_key.error.find("apiKey") != std::string::npos);
        EXTENSA_ASSERT(r_oc_key.error.find("{env:MYKEY}") == std::string::npos);
        o.api_key = "{env:MYKEY}";
        auto r_oc_mod = run_agent_setup(o);
        EXTENSA_ASSERT(!r_oc_mod.ok && r_oc_mod.error.find("custom settings") != std::string::npos);
        o.api_key = "local-extensa";

        // P2-2: wrong-typed JSON containers refused without modifying file.
        struct BadContainer { const char* ag; const char* body; };
        for (const auto& bc : {
                 BadContainer{"pi", "{\"providers\": [1, 2, 3]}\n"},
                 BadContainer{"claude-code", "{\"env\": \"not-an-object\"}\n"},
                 BadContainer{"opencode", "{\"provider\": {\"extensa\": {\"options\": []}}}\n"}}) {
            const fs::path bad = tmp_dir / (std::string("bad_") + bc.ag + ".json");
            std::ofstream(bad) << bc.body;
            SetupOptions ob;
            ob.agent = bc.ag;
            ob.config_path_override = bad.string();
            ob.mode = Mode::Apply;
            EXTENSA_ASSERT(!run_agent_setup(ob).ok);
            std::ifstream bin(bad);
            std::string bafter((std::istreambuf_iterator<char>(bin)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(bafter == bc.body);
        }

        // JSONC comments in opencode.json are rejected cleanly without modifying the file.
        const fs::path jsonc = tmp_dir / "opencode-jsonc.json";
        const std::string jsonc_body = "{\n  // user comment\n  \"provider\": {}\n}\n";
        std::ofstream(jsonc) << jsonc_body;
        o.agent = "opencode";
        o.config_path_override = jsonc.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
        std::ifstream jin(jsonc);
        std::string jafter((std::istreambuf_iterator<char>(jin)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(jafter == jsonc_body);
    }

    // 1e. B4c (omp YAML): manage ~/.omp/agent/models.yml cleanly while preserving sibling providers,
    //     refusing unmanaged duplicates and URL conflicts without --force, and validating --check.
    {
        const fs::path yml = tmp_dir / "models.yml";
        const std::string existing_yml =
            "providers:\n"
            "  inferx:\n"
            "    baseUrl: https://model.inferx.net/endpoints/v1\n"
            "    api: openai-completions\n"
            "    models:\n"
            "      - id: other-model\n"
            "        name: Other\n";
        std::ofstream(yml) << existing_yml;

        SetupOptions o;
        o.agent = "omp";
        o.base_url = "http://127.0.0.1:8087";
        o.model_id = "qwen4-35b-a3b";
        o.api_key = "super-secret-omp";
        o.config_path_override = yml.string();

        o.mode = Mode::DryRun;
        auto r_dry = run_agent_setup(o);
        EXTENSA_ASSERT(r_dry.ok && r_dry.preview.find("super-secret-omp") == std::string::npos);
        EXTENSA_ASSERT(r_dry.preview.find("<REDACTED>") != std::string::npos);

        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        EXTENSA_ASSERT(run_agent_setup(o).ok);  // idempotent
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);

        // Wrong model must fail --check.
        SetupOptions o_wrong_model = o;
        o_wrong_model.model_id = "different-model";
        EXTENSA_ASSERT(!run_agent_setup(o_wrong_model).configured);

        // URL conflict on apply & uninstall refused without --force.
        SetupOptions o_other_url = o;
        o_other_url.base_url = "http://127.0.0.1:9999";
        o_other_url.mode = Mode::Apply;
        EXTENSA_ASSERT(!run_agent_setup(o_other_url).ok);
        o_other_url.mode = Mode::Uninstall;
        EXTENSA_ASSERT(!run_agent_setup(o_other_url).ok);
        o_other_url.force = true;
        o_other_url.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o_other_url).ok);
        o_other_url.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o_other_url).configured);

        // Uninstall removes only extensa and keeps inferx intact.
        o_other_url.force = false;
        o_other_url.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o_other_url).ok);
        o_other_url.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o_other_url).configured);
        std::ifstream yin(yml);
        std::string ybody((std::istreambuf_iterator<char>(yin)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(ybody.find("inferx:") != std::string::npos);
        EXTENSA_ASSERT(ybody.find("extensa-setup") == std::string::npos);

        // Unmanaged `extensa:` provider in models.yml must be refused on --apply.
        const fs::path yml_dup = tmp_dir / "models-unmanaged.yml";
        const std::string dup_body =
            "providers:\n"
            "  extensa:\n"
            "    baseUrl: http://127.0.0.1:9000/v1\n"
            "    api: openai-completions\n";
        std::ofstream(yml_dup) << dup_body;
        o.config_path_override = yml_dup.string();
        o.mode = Mode::Apply;
        o.force = true;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
        std::ifstream yin2(yml_dup);
        std::string ybody2((std::istreambuf_iterator<char>(yin2)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(ybody2 == dup_body);

        // Fresh models.yml: apply -> check -> uninstall leaves valid `providers: {}`.
        const fs::path yml_fresh = tmp_dir / "models-fresh.yml";
        o.config_path_override = yml_fresh.string();
        o.force = false;
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        std::ifstream yin3(yml_fresh);
        std::string ybody3((std::istreambuf_iterator<char>(yin3)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(ybody3.find("providers: {}") != std::string::npos);

        // P2-1: orphaned/duplicate omp markers must be rejected without deleting providers between them.
        const fs::path yml_orphan = tmp_dir / "models-orphan.yml";
        const std::string orphan_body =
            "providers:\n"
            "  # >>> extensa-setup (extensa) >>>\n"
            "  mine:\n"
            "    baseUrl: http://127.0.0.1:7777/v1\n"
            "  # >>> extensa-setup (extensa) >>>\n"
            "  extensa:\n"
            "    baseUrl: http://127.0.0.1:8087/v1\n"
            "  # <<< extensa-setup (extensa) <<<\n";
        std::ofstream(yml_orphan) << orphan_body;
        o.config_path_override = yml_orphan.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
        {
            std::ifstream in(yml_orphan);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body == orphan_body);
        }

        // P2-1: a foreign provider added inside valid omp markers must survive re-apply & uninstall.
        const fs::path yml_foreign = tmp_dir / "models-foreign.yml";
        std::ofstream(yml_foreign)
            << "providers:\n"
               "  # >>> extensa-setup (extensa) >>>\n"
               "  extensa:\n"
               "    baseUrl: \"http://127.0.0.1:8087/v1\"\n"
               "    api: \"openai-completions\"\n"
               "    apiKey: \"super-secret-omp\"\n"
               "    models:\n"
               "      - id: \"qwen4-35b-a3b\"\n"
               "  mine:\n"
               "    baseUrl: \"http://127.0.0.1:7777/v1\"\n"
               "  # <<< extensa-setup (extensa) <<<\n";
        o.config_path_override = yml_foreign.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        {
            std::ifstream in(yml_foreign);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body.find("mine:") != std::string::npos);
            EXTENSA_ASSERT(body.find("extensa-setup") == std::string::npos);
        }

        // P2-4 & P2-7: aligned list items, flow items, trailing `...`, and YAML boolean keyword provider.
        const fs::path yml_flow = tmp_dir / "models-flow.yml";
        std::ofstream(yml_flow)
            << "providers:\n"
               "  extensa:\n"
               "    baseUrl: http://127.0.0.1:8087/v1\n"
               "    api: openai-completions\n"
               "    models:\n"
               "    - { id: \"qwen4-35b-a3b\", name: \"X\" }\n";
        o.config_path_override = yml_flow.string();
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);

        const fs::path yml_docend = tmp_dir / "models-docend.yml";
        std::ofstream(yml_docend) << "\xEF\xBB\xBFtheme: dark\n... # end\n";
        o.config_path_override = yml_docend.string();
        o.provider_id = "123";
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        {
            std::ifstream in(yml_docend);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const size_t p_prov = body.find("\"123\":");
            const size_t p_dots = body.find("... # end");
            EXTENSA_ASSERT(p_prov != std::string::npos && p_dots != std::string::npos && p_prov < p_dots);
        }
        // Root flow YAML after comments/`---` must be rejected cleanly.
        const fs::path yml_root_flow = tmp_dir / "models-root-flow.yml";
        std::ofstream(yml_root_flow) << "# comment\n---\n{ providers: {} }\n";
        o.config_path_override = yml_root_flow.string();
        o.provider_id = "extensa";
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);

        // P1: OMP markers outside the top-level `providers:` mapping must be rejected (no shifted index corruption).
        const fs::path yml_outside = tmp_dir / "models-outside-markers.yml";
        const std::string outside_body =
            "# >>> extensa-setup (extensa) >>>\n"
            "  extensa:\n"
            "    baseUrl: \"http://127.0.0.1:8087/v1\"\n"
            "# <<< extensa-setup (extensa) <<<\n"
            "providers:\n"
            "  mine:\n"
            "    baseUrl: http://127.0.0.1:7777/v1\n";
        std::ofstream(yml_outside) << outside_body;
        o.config_path_override = yml_outside.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
        {
            std::ifstream in(yml_outside);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body == outside_body);
        }

        // P1: YAML quoted scalar with trailing garbage must NOT pass --check (double & single quoted),
        //     while quoted scalar followed by valid `# comment` MUST pass.
        const fs::path yml_garbage = tmp_dir / "models-garbage.yml";
        std::ofstream(yml_garbage)
            << "providers:\n"
               "  extensa:\n"
               "    baseUrl: \"http://127.0.0.1:8087/v1\" garbage\n"
               "    api: openai-completions\n"
               "    models:\n"
               "      - id: qwen4-35b-a3b\n";
        o.config_path_override = yml_garbage.string();
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        std::ofstream(yml_garbage)
            << "providers:\n"
               "  extensa:\n"
               "    baseUrl: 'http://127.0.0.1:8087/v1' garbage\n"
               "    api: openai-completions\n"
               "    models:\n"
               "      - id: qwen4-35b-a3b\n";
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        std::ofstream(yml_garbage)
            << "providers:\n"
               "  extensa:\n"
               "    baseUrl: \"http://127.0.0.1:8087/v1\" # valid comment\n"
               "    api: 'openai-completions' # valid comment\n"
               "    models:\n"
               "      - id: \"qwen4-35b-a3b\" # valid comment\n";
        EXTENSA_ASSERT(run_agent_setup(o).configured);

        // P1 (r4): OMP markers placed AFTER `providers:` ends (under another top-level key) must be rejected.
        const fs::path yml_after = tmp_dir / "models-after-providers.yml";
        const std::string after_body =
            "providers:\n"
            "  mine:\n"
            "    baseUrl: http://127.0.0.1:7777/v1\n"
            "other_section:\n"
            "  # >>> extensa-setup (extensa) >>>\n"
            "  extensa:\n"
            "    baseUrl: \"http://127.0.0.1:8087/v1\"\n"
            "  # <<< extensa-setup (extensa) <<<\n";
        std::ofstream(yml_after) << after_body;
        o.config_path_override = yml_after.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(!run_agent_setup(o).ok);
    }

    // 2. Codex TOML managed block: preserves existing TOML, idempotent apply, check, uninstall,
    //    plus B4a (reject unmanaged [model_providers.extensa]) & B4b (--force URL guard & block-scoped check).
    {
        const fs::path cfg = tmp_dir / "codex.toml";
        {
            std::ofstream out(cfg);
            out << "model = \"existing\"\n\n[tui]\nfoo = true\n";
        }
        SetupOptions o;
        o.agent = "codex";
        o.base_url = "http://127.0.0.1:8087";
        o.model_id = "extensa-qwen4";
        o.api_key = "secret-codex-key";
        o.config_path_override = cfg.string();

        o.mode = Mode::DryRun;
        auto r_dry = run_agent_setup(o);
        EXTENSA_ASSERT(r_dry.ok && r_dry.preview.find("secret-codex-key") == std::string::npos);
        EXTENSA_ASSERT(r_dry.preview.find("<REDACTED>") != std::string::npos);

        o.mode = Mode::Apply;
        auto r_app = run_agent_setup(o);
        EXTENSA_ASSERT(r_app.ok);
        EXTENSA_ASSERT(r_app.message.find("secret-codex-key") == std::string::npos);
        EXTENSA_ASSERT(r_app.message.find("<your-api-key>") != std::string::npos);
        EXTENSA_ASSERT(run_agent_setup(o).ok);  // idempotent
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);

        // B4b: conflicting URL on apply & uninstall must refuse without --force.
        SetupOptions o_alt = o;
        o_alt.base_url = "http://127.0.0.1:9999";
        o_alt.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o_alt).configured);
        o_alt.mode = Mode::Apply;
        EXTENSA_ASSERT(!run_agent_setup(o_alt).ok);
        o_alt.mode = Mode::Uninstall;
        EXTENSA_ASSERT(!run_agent_setup(o_alt).ok);
        // With --force, apply updates the managed block cleanly.
        o_alt.force = true;
        o_alt.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o_alt).ok);
        o_alt.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o_alt).configured);

        // Another provider carrying the old URL must NOT fool --check for provider 'extensa'.
        {
            std::ofstream out(cfg, std::ios::app);
            out << "\n[model_providers.other]\nbase_url = \"http://127.0.0.1:8087/v1\"\n";
        }
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        o_alt.force = false;
        o_alt.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o_alt).ok);
        std::ifstream in(cfg);
        std::string remaining((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(remaining.find("model = \"existing\"") != std::string::npos);
        EXTENSA_ASSERT(remaining.find("extensa-setup") == std::string::npos);
        EXTENSA_ASSERT(remaining.find("[model_providers.other]") != std::string::npos);

        // B4a + P1-2 + P2-3: unmanaged [model_providers.extensa] (table, quoted table, unicode escape,
        // BOM, dotted key after multi-line array) AND any root-level inline `model_providers = { ... }`
        // must be refused even with --force so we never emit invalid TOML.
        for (const char* unmanaged : {
                 "[model_providers.extensa]\nbase_url = \"http://127.0.0.1:9000/v1\"\n",
                 "[model_providers.\"extensa\"]\nbase_url = \"http://127.0.0.1:9000/v1\"\n",
                 "\xEF\xBB\xBF[model_providers.extensa]\nbase_url = \"http://127.0.0.1:9000/v1\"\n",
                 "[model_providers.\"\\U00000065xtensa\"]\nbase_url = \"http://127.0.0.1:9000/v1\"\n",
                 "[model_providers]\narr = [\n[\"a\"],\n]\nextensa.base_url = \"http://127.0.0.1:9000/v1\"\n",
                 "model_providers.extensa.base_url = \"http://127.0.0.1:9000/v1\"\n"}) {
            const fs::path dup = tmp_dir / "codex-unmanaged.toml";
            std::ofstream(dup) << unmanaged;
            SetupOptions od;
            od.agent = "codex";
            od.config_path_override = dup.string();
            od.mode = Mode::Apply;
            od.force = false;
            EXTENSA_ASSERT(!run_agent_setup(od).ok);
            od.force = true;
            EXTENSA_ASSERT(!run_agent_setup(od).ok);
            {
                std::ifstream din(dup);
                std::string dafter((std::istreambuf_iterator<char>(din)), std::istreambuf_iterator<char>());
                EXTENSA_ASSERT(dafter == unmanaged);
            }
            // Using a different --provider succeeds cleanly.
            od.provider_id = "extensa2";
            od.force = false;
            EXTENSA_ASSERT(run_agent_setup(od).ok);
        }

        // P1-2: ANY root-level inline `model_providers = { ... }` cannot be extended by a table in TOML,
        //       regardless of provider name or --force.
        for (const char* inline_toml : {
                 "model_providers = { other = { base_url = \"http://127.0.0.1:9000/v1\" } }\n",
                 "model_providers = { extensa_old = {}, extensa = {} }\n"}) {
            const fs::path inl = tmp_dir / "codex-inline.toml";
            std::ofstream(inl) << inline_toml;
            SetupOptions oi;
            oi.agent = "codex";
            oi.config_path_override = inl.string();
            oi.mode = Mode::Apply;
            oi.force = true;
            EXTENSA_ASSERT(!run_agent_setup(oi).ok);
            oi.provider_id = "extensa2";
            EXTENSA_ASSERT(!run_agent_setup(oi).ok);
            std::ifstream iin(inl);
            std::string iafter((std::istreambuf_iterator<char>(iin)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(iafter == inline_toml);
        }

        // P1-1 + Codex provider subtables: preserve foreign `[mcp_servers.*]` across apply & uninstall,
        // redact saved header values & comments in dry-run previews, refuse automatic carry-over across
        // an origin change even under --force, keep `[model_providers.extensa.http_headers]` under the
        // parent on same-origin re-apply, and remove the subtable cleanly alongside its parent on --uninstall.
        {
            const fs::path mcp = tmp_dir / "codex-mcp.toml";
            std::ofstream(mcp)
                << "# >>> extensa-setup (extensa) >>>\n"
                   "[model_providers.extensa]\n"
                   "name = \"Extensa (local)\"\n"
                   "base_url = \"http://127.0.0.1:8087/v1\"\n"
                   "wire_api = \"responses\"\n"
                   "env_key = \"EXTENSA_API_KEY\"\n"
                   "\n"
                   "[model_providers.extensa.http_headers]\n"
                   "# secret-comment-sentinel-999\n"
                   "Authorization = \"Bearer synthetic-header-sentinel-42\"\n"
                   "X-Custom = \"keep\"\n"
                   "\n"
                   "[mcp_servers.mytool]\n"
                   "command = \"echo\"\n"
                   "args = [\"hi\"]\n"
                   "# Example usage (does not change Codex's default model/provider): EXTENSA_API_KEY=local-extensa codex -c model_provider=extensa -m qwen4-35b-a3b\n"
                   "# <<< extensa-setup (extensa) <<<\n";
            SetupOptions om;
            om.agent = "codex";
            om.config_path_override = mcp.string();
            // P1: dry-run preview MUST NOT disclose saved header values or comments!
            om.mode = Mode::DryRun;
            auto r_dry_sub = run_agent_setup(om);
            EXTENSA_ASSERT(r_dry_sub.ok);
            EXTENSA_ASSERT(r_dry_sub.preview.find("synthetic-header-sentinel-42") == std::string::npos);
            EXTENSA_ASSERT(r_dry_sub.preview.find("secret-comment-sentinel-999") == std::string::npos);
            EXTENSA_ASSERT(r_dry_sub.preview.find("[model_providers.extensa.http_headers]") != std::string::npos);
            EXTENSA_ASSERT(r_dry_sub.preview.find("# <REDACTED>") != std::string::npos);

            // P1 (r4): nested arrays and multiline `"""` / `'''` strings (with `=` and `[` lines)
            //          must never leak in dry-run preview or be split by `parse_codex_block` on apply!
            const fs::path ml = tmp_dir / "codex-multiline-subtable.toml";
            std::ofstream(ml)
                << "# >>> extensa-setup (extensa) >>>\n"
                   "[model_providers.extensa]\n"
                   "name = \"Extensa (local)\"\n"
                   "base_url = \"http://127.0.0.1:8087/v1\"\n"
                   "wire_api = \"responses\"\n"
                   "env_key = \"EXTENSA_API_KEY\"\n"
                   "\n"
                   "[model_providers.extensa.auth]\n"
                   "args = [\n"
                   "  [\"--token\", \"sk-nested-array-secret-111\"],\n"
                   "]\n"
                   "pem = \"\"\"\n"
                   "c2VjcmV0X211bHRp==\n"
                   "[model_providers.extensa.fake_hdr]\n"
                   "\"\"\"\n"
                   "lit = '''\n"
                   "bGl0X3NlY3JldA==\n"
                   "[foreign_fake]\n"
                   "'''\n"
                   "# <<< extensa-setup (extensa) <<<\n";
            SetupOptions oml;
            oml.agent = "codex";
            oml.config_path_override = ml.string();
            oml.mode = Mode::DryRun;
            auto r_ml_dry = run_agent_setup(oml);
            EXTENSA_ASSERT(r_ml_dry.ok);
            EXTENSA_ASSERT(r_ml_dry.preview.find("sk-nested-array-secret-111") == std::string::npos);
            EXTENSA_ASSERT(r_ml_dry.preview.find("c2VjcmV0X211bHRp") == std::string::npos);
            EXTENSA_ASSERT(r_ml_dry.preview.find("bGl0X3NlY3JldA") == std::string::npos);
            EXTENSA_ASSERT(r_ml_dry.preview.find("fake_hdr") == std::string::npos);
            EXTENSA_ASSERT(r_ml_dry.preview.find("foreign_fake") == std::string::npos);
            EXTENSA_ASSERT(r_ml_dry.preview.find("[model_providers.extensa.auth]") != std::string::npos);
            oml.mode = Mode::Apply;
            EXTENSA_ASSERT(run_agent_setup(oml).ok);
            {
                std::ifstream in(ml);
                std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                const size_t p_auth = body.find("[model_providers.extensa.auth]");
                const size_t p_end = body.find("# <<< extensa-setup (extensa) <<<");
                EXTENSA_ASSERT(p_auth != std::string::npos && p_end != std::string::npos);
                EXTENSA_ASSERT(body.find("[\"\"--token\"\", \"sk-nested-array-secret-111\"]") == std::string::npos);
                const size_t p_arr = body.find("[\"--token\", \"sk-nested-array-secret-111\"]");
                const size_t p_pem = body.find("c2VjcmV0X211bHRp==");
                const size_t p_fake = body.find("[model_providers.extensa.fake_hdr]");
                const size_t p_lit = body.find("bGl0X3NlY3JldA==");
                const size_t p_ffake = body.find("[foreign_fake]");
                EXTENSA_ASSERT(p_auth < p_arr && p_arr < p_pem && p_pem < p_fake &&
                               p_fake < p_lit && p_lit < p_ffake && p_ffake < p_end);
            }

            // P1 (r5): `# sample = [` comment inside provider block must NOT increment bracket_depth
            //          or swallow a following `[mcp_servers.mytool]` on apply or uninstall!
            {
                const fs::path cmt = tmp_dir / "codex-comment-eq-bracket.toml";
                std::ofstream(cmt)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "[model_providers.extensa]\n"
                       "name = \"Extensa (local)\"\n"
                       "base_url = \"http://127.0.0.1:8087/v1\"\n"
                       "wire_api = \"responses\"\n"
                       "env_key = \"EXTENSA_API_KEY\"\n"
                       "# sample = [\n"
                       "\n"
                       "[mcp_servers.mytool]\n"
                       "command = \"echo\"\n"
                       "# <<< extensa-setup (extensa) <<<\n";
                SetupOptions oc;
                oc.agent = "codex";
                oc.config_path_override = cmt.string();
                oc.mode = Mode::Apply;
                EXTENSA_ASSERT(run_agent_setup(oc).ok);
                {
                    std::ifstream in(cmt);
                    std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    EXTENSA_ASSERT(body.find("[mcp_servers.mytool]") != std::string::npos);
                }
                oc.mode = Mode::Uninstall;
                EXTENSA_ASSERT(run_agent_setup(oc).ok);
                {
                    std::ifstream in(cmt);
                    std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    EXTENSA_ASSERT(body.find("[mcp_servers.mytool]") != std::string::npos);
                    EXTENSA_ASSERT(body.find("command = \"echo\"") != std::string::npos);
                    EXTENSA_ASSERT(body.find("extensa-setup") == std::string::npos);
                }
            }

            // P1 (r5): unclosed multiline string or array inside markers must be rejected cleanly.
            for (const char* unclosed : {
                     "pem = \"\"\"\nunclosed-secret\n",
                     "args = [\n  \"unclosed\"\n"}) {
                const fs::path uc = tmp_dir / "codex-unclosed.toml";
                std::ofstream(uc)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "[model_providers.extensa]\n"
                       "base_url = \"http://127.0.0.1:8087/v1\"\n"
                       "[model_providers.extensa.auth]\n"
                       << unclosed
                       << "# <<< extensa-setup (extensa) <<<\n";
                SetupOptions ou;
                ou.agent = "codex";
                ou.config_path_override = uc.string();
                ou.mode = Mode::Apply;
                EXTENSA_ASSERT(!run_agent_setup(ou).ok);
                ou.mode = Mode::Uninstall;
                EXTENSA_ASSERT(!run_agent_setup(ou).ok);
            }

            // P1 (r5+r6): TOML 4/5-quote multiline closing (`""""` / `'''''`) + subsequent inline multiline secret
            //             inside an inline table (no outer `[...]` array brackets!) must stay redacted in dry-run preview.
            {
                const fs::path q45 = tmp_dir / "codex-45quote.toml";
                std::ofstream(q45)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "[model_providers.extensa]\n"
                       "base_url = \"http://127.0.0.1:8087/v1\"\n"
                       "[model_providers.extensa.auth]\n"
                       "v = { a = \"\"\"x\"\"\"\", b = \"\"\"\n"
                       "[model_providers.extensa.leaked_secret_hdr]\n"
                       "sk-45quote-secret\n"
                       "\"\"\"\"\" }\n"
                       "w = { c = '''y''''', d = '''\n"
                       "[model_providers.extensa.leaked_lit_hdr]\n"
                       "'''' }\n"
                       "# <<< extensa-setup (extensa) <<<\n";
                SetupOptions oq;
                oq.agent = "codex";
                oq.config_path_override = q45.string();
                oq.mode = Mode::DryRun;
                auto rq = run_agent_setup(oq);
                EXTENSA_ASSERT(rq.ok);
                EXTENSA_ASSERT(rq.preview.find("leaked_secret_hdr") == std::string::npos);
                EXTENSA_ASSERT(rq.preview.find("leaked_lit_hdr") == std::string::npos);
                EXTENSA_ASSERT(rq.preview.find("sk-45quote-secret") == std::string::npos);
                oq.mode = Mode::Apply;
                EXTENSA_ASSERT(run_agent_setup(oq).ok);
            }

            // P1 (r6): `[[model_providers.extensa]]` array-of-tables and duplicate `[model_providers.extensa]`
            //          inside markers must be rejected cleanly.
            for (const char* bad_parent : {
                     "[[model_providers.extensa]]\nbase_url = \"https://old.example/v1\"\n"
                     "[model_providers.extensa.http_headers]\nAuthorization = \"Bearer x\"\n"
                     "[[model_providers.extensa]]\nbase_url = \"http://127.0.0.1:8087/v1\"\n",
                     "[model_providers.extensa]\nbase_url = \"https://old.example/v1\"\n"
                     "[model_providers.extensa]\nbase_url = \"http://127.0.0.1:8087/v1\"\n"}) {
                const fs::path bp = tmp_dir / "codex-bad-parent.toml";
                std::ofstream(bp)
                    << "# >>> extensa-setup (extensa) >>>\n"
                    << bad_parent
                    << "# <<< extensa-setup (extensa) <<<\n";
                SetupOptions ob;
                ob.agent = "codex";
                ob.config_path_override = bp.string();
                ob.mode = Mode::Apply;
                EXTENSA_ASSERT(!run_agent_setup(ob).ok);
                ob.mode = Mode::Uninstall;
                EXTENSA_ASSERT(!run_agent_setup(ob).ok);
            }

            // P1 (r6): `Pre` section assignment with multiline array before `[model_providers.extensa]`
            //          must keep all continuation lines intact on apply & uninstall.
            {
                const fs::path pre = tmp_dir / "codex-pre-multiline.toml";
                std::ofstream(pre)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "\"a=b\" = [\n"
                       "  \"keep\",\n"
                       "]\n"
                       "[model_providers.extensa]\n"
                       "base_url = \"http://127.0.0.1:8087/v1\"\n"
                       "# <<< extensa-setup (extensa) <<<\n";
                SetupOptions op;
                op.agent = "codex";
                op.config_path_override = pre.string();
                op.mode = Mode::Apply;
                EXTENSA_ASSERT(run_agent_setup(op).ok);
                {
                    std::ifstream in(pre);
                    std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    EXTENSA_ASSERT(body.find("\"a=b\" = [\n  \"keep\",\n]") != std::string::npos);
                }
                op.mode = Mode::Uninstall;
                EXTENSA_ASSERT(run_agent_setup(op).ok);
                {
                    std::ifstream in(pre);
                    std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    EXTENSA_ASSERT(body.find("\"a=b\" = [\n  \"keep\",\n]") != std::string::npos);
                    EXTENSA_ASSERT(body.find("extensa-setup") == std::string::npos);
                }
            }

            // P1 (r5): `base_url = ...` inside a multiline `name = '''...'''` must NOT spoof saved origin!
            {
                const fs::path sp = tmp_dir / "codex-spoof-origin.toml";
                std::ofstream(sp)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "[model_providers.extensa]\n"
                       "name = '''\n"
                       "base_url = \"http://127.0.0.1:8087/v1\"\n"
                       "'''\n"
                       "[model_providers.extensa.http_headers]\n"
                       "Authorization = \"Bearer spoof-sentinel\"\n"
                       "# <<< extensa-setup (extensa) <<<\n";
                SetupOptions os;
                os.agent = "codex";
                os.config_path_override = sp.string();
                os.mode = Mode::Apply;
                os.force = true;
                auto rs = run_agent_setup(os);
                EXTENSA_ASSERT(!rs.ok && rs.error.find("origin") != std::string::npos);
            }

            // P1: changing origin (host, scheme, or port) with --force MUST refuse carry-over of http_headers!
            for (const char* cross_url : {
                     "http://10.0.0.99:8087",
                     "https://127.0.0.1:8087",
                     "http://127.0.0.1:9000"}) {
                SetupOptions om_cross = om;
                om_cross.base_url = cross_url;
                om_cross.force = true;
                om_cross.mode = Mode::Apply;
                auto r_cross = run_agent_setup(om_cross);
                EXTENSA_ASSERT(!r_cross.ok && r_cross.error.find("origin") != std::string::npos);
            }

            // P1 (r4): missing, malformed, or triple-quoted saved base_url with subtable MUST refuse
            //          both with and without --force!
            for (const char* bad_base : {
                     "",
                     "base_url = \"http://127.0.0.1:8087/v1\" garbage\n",
                     "base_url = \"\"\"https://old.example/v1\"\"\"\n"}) {
                const fs::path bb = tmp_dir / "codex-unparseable-origin.toml";
                std::ofstream(bb)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "[model_providers.extensa]\n"
                       << bad_base
                       << "[model_providers.extensa.http_headers]\n"
                          "Authorization = \"Bearer sentinel\"\n"
                       << "# <<< extensa-setup (extensa) <<<\n";
                for (bool f : {false, true}) {
                    SetupOptions ob;
                    ob.agent = "codex";
                    ob.config_path_override = bb.string();
                    ob.mode = Mode::Apply;
                    ob.force = f;
                    auto rb = run_agent_setup(ob);
                    EXTENSA_ASSERT(!rb.ok && rb.error.find("origin") != std::string::npos);
                }
            }

            // P1 (r4): IPv6 & uppercase host origin normalization (same origin allowed, port change blocked).
            {
                const fs::path ov = tmp_dir / "codex-origin-norm.toml";
                std::ofstream(ov)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "[model_providers.extensa]\n"
                       "base_url = \"http://LOCALHOST:8087/v1\"\n"
                       "[model_providers.extensa.http_headers]\n"
                       "X-A = \"1\"\n"
                       "# <<< extensa-setup (extensa) <<<\n";
                SetupOptions ou;
                ou.agent = "codex";
                ou.base_url = "http://localhost:8087";
                ou.config_path_override = ov.string();
                ou.force = true;
                ou.mode = Mode::Apply;
                EXTENSA_ASSERT(run_agent_setup(ou).ok);

                std::ofstream(ov)
                    << "# >>> extensa-setup (extensa) >>>\n"
                       "[model_providers.extensa]\n"
                       "base_url = \"http://[::1]:8087/v1\"\n"
                       "[model_providers.extensa.http_headers]\n"
                       "X-A = \"1\"\n"
                       "# <<< extensa-setup (extensa) <<<\n";
                ou.base_url = "http://[::1]:8087";
                EXTENSA_ASSERT(run_agent_setup(ou).ok);
                ou.base_url = "http://[::1]:9000";
                EXTENSA_ASSERT(!run_agent_setup(ou).ok);
            }

            // Same-origin re-apply preserves both `[mcp_servers.mytool]` and `[model_providers.extensa.http_headers]`.
            om.mode = Mode::Apply;
            EXTENSA_ASSERT(run_agent_setup(om).ok);
            {
                std::ifstream in(mcp);
                std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                EXTENSA_ASSERT(body.find("[mcp_servers.mytool]") != std::string::npos);
                EXTENSA_ASSERT(body.find("command = \"echo\"") != std::string::npos);
                const size_t p_parent = body.find("[model_providers.extensa]");
                const size_t p_sub = body.find("[model_providers.extensa.http_headers]");
                EXTENSA_ASSERT(p_parent != std::string::npos && p_sub != std::string::npos && p_parent < p_sub);
                EXTENSA_ASSERT(body.find("Authorization = \"Bearer synthetic-header-sentinel-42\"") != std::string::npos);
                EXTENSA_ASSERT(body.find("X-Custom = \"keep\"") != std::string::npos);
            }
            om.mode = Mode::Uninstall;
            EXTENSA_ASSERT(run_agent_setup(om).ok);
            {
                std::ifstream in(mcp);
                std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                EXTENSA_ASSERT(body.find("[mcp_servers.mytool]") != std::string::npos);
                EXTENSA_ASSERT(body.find("command = \"echo\"") != std::string::npos);
                EXTENSA_ASSERT(body.find("extensa-setup") == std::string::npos);
                EXTENSA_ASSERT(body.find("[model_providers.extensa]") == std::string::npos);
                EXTENSA_ASSERT(body.find("[model_providers.extensa.http_headers]") == std::string::npos);
                EXTENSA_ASSERT(body.find("X-Custom") == std::string::npos);
            }
        }

        // P1: TOML quoted string with trailing garbage (double & single quoted) must NOT pass --check,
        //     while quoted string followed by valid `# comment` MUST pass.
        {
            const fs::path g = tmp_dir / "codex-garbage.toml";
            std::ofstream(g)
                << "# >>> extensa-setup (extensa) >>>\n"
                   "[model_providers.extensa]\n"
                   "base_url = \"http://127.0.0.1:8087/v1\" garbage\n"
                   "wire_api = \"responses\"\n"
                   "env_key = \"EXTENSA_API_KEY\"\n"
                   "# <<< extensa-setup (extensa) <<<\n";
            SetupOptions og;
            og.agent = "codex";
            og.config_path_override = g.string();
            og.mode = Mode::Check;
            EXTENSA_ASSERT(!run_agent_setup(og).configured);

            std::ofstream(g)
                << "# >>> extensa-setup (extensa) >>>\n"
                   "[model_providers.extensa]\n"
                   "base_url = 'http://127.0.0.1:8087/v1' garbage\n"
                   "wire_api = \"responses\"\n"
                   "env_key = \"EXTENSA_API_KEY\"\n"
                   "# <<< extensa-setup (extensa) <<<\n";
            EXTENSA_ASSERT(!run_agent_setup(og).configured);

            std::ofstream(g)
                << "# >>> extensa-setup (extensa) >>>\n"
                   "[model_providers.extensa]\n"
                   "base_url = \"http://127.0.0.1:8087/v1\" # valid comment\n"
                   "wire_api = 'responses' # valid comment\n"
                   "env_key = \"EXTENSA_API_KEY\"\n"
                   "# <<< extensa-setup (extensa) <<<\n";
            EXTENSA_ASSERT(run_agent_setup(og).configured);
        }

        // Duplicate/malformed Codex markers must be rejected cleanly.
        {
            const fs::path badm = tmp_dir / "codex-bad-markers.toml";
            const std::string bad_body =
                "# >>> extensa-setup (extensa) >>>\n"
                "[model_providers.extensa]\n"
                "base_url = \"http://127.0.0.1:8087/v1\"\n";
            std::ofstream(badm) << bad_body;
            SetupOptions ob;
            ob.agent = "codex";
            ob.config_path_override = badm.string();
            ob.mode = Mode::Apply;
            EXTENSA_ASSERT(!run_agent_setup(ob).ok);
        }
    }

#ifndef _WIN32
    // 3. Symlinked config (dotfile manager): apply/uninstall replace the link target and keep the link.
    //    A stale temp at the old fixed name (here a symlink to a sentinel) is neither followed nor truncated.
    {
        const fs::path real = tmp_dir / "dotfiles" / "settings.json";
        const fs::path link = tmp_dir / "linked-settings.json";
        const fs::path sentinel = tmp_dir / "sentinel.txt";
        fs::create_directories(real.parent_path(), ec);
        std::ofstream(real) << "{\"keep_me\": 7}\n";
        std::ofstream(sentinel) << "untouched";
        fs::create_symlink(real, link, ec);
        EXTENSA_ASSERT(!ec);
        const fs::path stale = real.string() + ".extensa-tmp." + std::to_string(pid);
        fs::create_symlink(sentinel, stale, ec);
        EXTENSA_ASSERT(!ec);
        SetupOptions o;
        o.agent = "claude-code";
        o.base_url = "http://127.0.0.1:8087";
        o.config_path_override = link.string();
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        EXTENSA_ASSERT(fs::is_symlink(fs::symlink_status(link)));
        auto parsed = extensa::json::parse_file(real.string());
        EXTENSA_ASSERT(parsed.ok && parsed.value.get("keep_me") != nullptr && parsed.value.get("env") != nullptr);
        EXTENSA_ASSERT((fs::status(real).permissions() & (fs::perms::group_all | fs::perms::others_all)) ==
                       fs::perms::none);
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok && fs::is_symlink(fs::symlink_status(link)));
        std::ifstream sin(sentinel);
        std::string sbody((std::istreambuf_iterator<char>(sin)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(sbody == "untouched" && fs::is_symlink(fs::symlink_status(stale)));
        size_t temps = 0;
        for (const auto& de : fs::directory_iterator(real.parent_path())) {
            temps += de.path().filename().string().find(".extensa-tmp.") != std::string::npos;
        }
        EXTENSA_ASSERT(temps == 1u);  // only the planted stale link remains
        fs::remove(stale, ec);

        // A dangling link is refused instead of silently replaced by a regular file.
        const fs::path dangling = tmp_dir / "dangling.json";
        fs::create_symlink(tmp_dir / "missing" / "x.json", dangling, ec);
        o.config_path_override = dangling.string();
        o.mode = Mode::Apply;
        const auto r = run_agent_setup(o);
        EXTENSA_ASSERT(!r.ok && r.error.find("symlink") != std::string::npos);
        EXTENSA_ASSERT(fs::is_symlink(fs::symlink_status(dangling)));
    }
    // 4. Pre-rename failure (unwritable directory) leaves the old config byte-identical and no temp.
    if (::geteuid() != 0) {
        const fs::path ro = tmp_dir / "ro";
        fs::create_directories(ro, ec);
        const fs::path cfg = ro / "settings.json";
        const std::string before = "{\"keep_me\": 1}\n";
        std::ofstream(cfg) << before;
        fs::permissions(ro, fs::perms::owner_read | fs::perms::owner_exec, ec);
        SetupOptions o;
        o.agent = "claude-code";
        o.config_path_override = cfg.string();
        o.mode = Mode::Apply;
        const auto r = run_agent_setup(o);
        fs::permissions(ro, fs::perms::owner_all, ec);
        EXTENSA_ASSERT(!r.ok && r.error.find("temp file") != std::string::npos);
        std::ifstream in(cfg);
        std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(after == before);
        for (const auto& de : fs::directory_iterator(ro)) {
            EXTENSA_ASSERT(de.path().filename().string().find(".extensa-tmp.") == std::string::npos);
        }
    }
#endif

    fs::remove_all(tmp_dir, ec);
    std::printf("[PASS] agent_setup (pi, omp, claude-code, codex, opencode: dry-run/redaction/apply/check/uninstall, "
                "symlinked target, stale temp, pre-rename failure)\n");
}

#ifndef _WIN32
// Runs the sibling `extensa` binary with a nonexistent model dir: flag parsing finishes before the
// model is opened, so exit 2 means "rejected by the CLI" and exit 1 means "accepted, then failed to
// open the model". Returns -1 if the binary cannot be run.
static int run_extensa_cli(const std::string& bin, const std::string& args, std::string& out) {
    out.clear();
    const std::string cmd = "'" + bin + "' " + args + " 2>&1";
    FILE* p = ::popen(cmd.c_str(), "r");
    if (p == nullptr) return -1;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), p) != nullptr) out += buf;
    const int st = ::pclose(p);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static void test_cli_flag_parsing(const char* argv0) {
    namespace fs = std::filesystem;
    const fs::path bin = fs::path(argv0).parent_path() / "extensa";
    if (!fs::exists(bin)) {
        std::printf("[SKIP] cli flag parsing (no %s)\n", bin.string().c_str());
        return;
    }
    const std::string b = bin.string();
    const std::string gen = "generate /nonexistent-extensa-cli-test --prompt hi ";
    const std::string srv = "serve /nonexistent-extensa-cli-test ";
    std::string out;
    auto expect = [&](const std::string& args, int code, const char* must, const char* must_not) {
        const int rc = run_extensa_cli(b, args, out);
        if (rc != code || (must && out.find(must) == std::string::npos) ||
            (must_not && out.find(must_not) != std::string::npos)) {
            std::fprintf(stderr, "cli case failed: extensa %s -> rc=%d\n%s\n", args.c_str(), rc, out.c_str());
            EXTENSA_ASSERT(false);
        }
    };
    // --effort: shared table, case-insensitive, numerics in [0, 1]; unknown and missing values rejected.
    for (const char* ok : {"off", "none", "disabled", "minimal", "low", "medium", "high", "xhigh", "MAX", "0", "0.5", "1"}) {
        expect(gen + "--effort " + ok, 1, nullptr, "invalid --effort");
    }
    expect(gen + "--effort bogus", 2, "invalid --effort 'bogus'", nullptr);
    expect(gen + "--effort 1.5", 2, "invalid --effort '1.5'", nullptr);
    expect(gen + "--effort -0.3", 2, "invalid --effort '-0.3'", nullptr);
    // tokenize dispatches before model detection, so it must see the same parsed effort.
    const std::string tok = "tokenize /nonexistent-extensa-cli-test --prompt hi ";
    expect(tok + "--effort medium", 1, "no tiktoken model found", "invalid --effort");
    expect(tok + "--effort 0.5", 1, "no tiktoken model found", "invalid --effort");
    expect(tok + "--effort bogus", 2, "invalid --effort 'bogus'", nullptr);
    expect(gen + "--effort", 2, "missing value for --effort", "unknown flag");
    expect(gen + "--temp", 2, "missing value for --temp", "unknown flag");
    // --spec-relaxed: optional value; a following flag is not consumed, a negative number is.
    expect(gen + "--spec-relaxed", 1, nullptr, "unknown flag");
    expect(gen + "--spec-relaxed --temp 0", 1, nullptr, "unknown flag");
#ifdef EXTENSA_MODEL_QWEN4_MOE
    expect(gen + "--spec-relaxed -0.3", 2, "invalid --spec-relaxed '-0.3'", "unknown flag");
    expect(gen + "--spec-relaxed 0.5/1.2", 1, nullptr, "invalid --spec-relaxed");
    expect(gen + "--spec-relaxed ''", 2, "invalid --spec-relaxed ''", nullptr);
    expect(gen + "--spec-relaxed 1", 1, nullptr, "invalid --spec-relaxed");    // preset 0.5/1.2
    expect(gen + "--spec-relaxed 1.0", 1, nullptr, "invalid --spec-relaxed");  // tau = 1
    for (const char* bad : {"0.5/", "/1.2", "0.5/1.2/3", "0.5//1.2", "a/b", "6", "0.5/11"}) {
        expect(gen + "--spec-relaxed '" + bad + "'", 2, "invalid --spec-relaxed", "unknown flag");
    }
    expect(gen + "--spec-relaxed --effort high", 1, nullptr, "invalid");
    // --deterministic-promotions is generate-only; --rows-from and --prefill-stride are dump-logits-only.
    expect(gen + "--lora-allow-unapplied", 2, "requires --lora", nullptr);
    expect(gen + "--deterministic-promotions", 1, nullptr, "deterministic-promotions");
    expect(srv + "--deterministic-promotions", 2, "only valid for generate", nullptr);
#else
    expect(gen + "--spec-relaxed 0.5", 2, "only implemented for qwen4_moe", nullptr);
#endif
    const std::string dump = "dump-logits /nonexistent-extensa-cli-test --prompt hi --out /dev/null ";
    expect(dump + "--rows-from 4", 1, nullptr, "rows-from");
    expect(dump + "--rows-from -1", 2, "invalid --rows-from", nullptr);
    expect(dump + "--rows-from x", 2, "invalid --rows-from", nullptr);
    expect(dump + "--rows-from", 2, "missing value for --rows-from", nullptr);
    expect(gen + "--rows-from 4", 2, "only valid for dump-logits", nullptr);
    expect(dump + "--prefill-stride 1", 1, nullptr, "prefill-stride");
    expect(dump + "--prefill-stride 0", 2, "invalid --prefill-stride", nullptr);
    expect(dump + "--prefill-stride x", 2, "invalid --prefill-stride", nullptr);
    expect(dump + "--prefill-stride", 2, "missing value for --prefill-stride", nullptr);
    expect(gen + "--prefill-stride 64", 2, "only valid for dump-logits", nullptr);
    // --sse-keepalive-ms: serve-only, unsigned ms in [0, 3600000] (0 disables keepalives).
    for (const char* ok : {"0", "15000", "3600000"}) {
        expect(srv + "--sse-keepalive-ms " + ok, 1, nullptr, "sse-keepalive-ms");
    }
    for (const char* bad : {"-1", "x", "3600001", "''"}) {
        expect(srv + "--sse-keepalive-ms " + bad, 2, "invalid --sse-keepalive-ms", "unknown flag");
    }
    expect(srv + "--sse-keepalive-ms", 2, "missing value for --sse-keepalive-ms", "unknown flag");
    expect(gen + "--sse-keepalive-ms 100", 2, "--sse-keepalive-ms is only valid for serve", nullptr);
    // --version / --help: version string and the warm-profile location line.
    expect("--version", 0, "extensa 0.9.0", nullptr);
    expect("--help", 0, "extensa/warm-cache/<model>-<hash>.bin", nullptr);
    expect("--help", 0, "[--sse-keepalive-ms N]", nullptr);
    expect("--help", 0, "[--config-path PATH]", nullptr);
    // Unknown top-level command must exit 2 before attempting to open model_dir.
    expect("bogus-cmd /nonexistent-extensa-cli-test", 2, "unknown command", nullptr);
    // B4d & B4f: `extensa setup` usage errors and conflicting mode flags must exit 2 (STABILITY.md).
    expect("setup", 2, "Usage:", nullptr);
    expect("setup --help", 0, "Usage:", nullptr);
    expect("setup --list", 0, ".omp/agent/models.yml", nullptr);
    expect("setup bogus-agent", 2, "unknown agent", nullptr);
    expect("setup pi --unknown-flag", 2, "unknown option", nullptr);
    expect("setup pi --url", 2, "missing value", nullptr);
    expect("setup pi --ctx 0", 2, "invalid --ctx", nullptr);
    expect("setup pi --ctx abc", 2, "invalid --ctx", nullptr);
    expect("setup pi --config-path ''", 2, "--config-path must not be empty", nullptr);
    expect("setup pi --url --apply", 2, "missing value for '--url'", nullptr);
    expect("setup codex --model 'bad\n[injected]'", 2, "control characters", nullptr);
    expect("setup --apply", 2, "missing <agent>", nullptr);
    expect("setup --list pi", 2, "--list cannot be combined", nullptr);
    {
        const fs::path setup_tmp =
            fs::temp_directory_path() / ("extensa_cli_setup_" + std::to_string(static_cast<int>(getpid())));
        std::error_code ec;
        fs::remove_all(setup_tmp, ec);
        fs::create_directories(setup_tmp, ec);
        const fs::path pi_cfg = setup_tmp / "pi.json";
        expect("setup pi --apply --config-path '" + pi_cfg.string() + "'", 0, "Configured pi", nullptr);
        expect("setup pi --check --config-path '" + pi_cfg.string() + "'", 0, "is configured", nullptr);
        // B4f: --dry-run --uninstall (in either order) must exit 2 and NOT uninstall!
        expect("setup pi --dry-run --uninstall --config-path '" + pi_cfg.string() + "'", 2, "conflicting mode flags", nullptr);
        expect("setup pi --uninstall --dry-run --config-path '" + pi_cfg.string() + "'", 2, "conflicting mode flags", nullptr);
        expect("setup pi --apply --check --config-path '" + pi_cfg.string() + "'", 2, "conflicting mode flags", nullptr);
        expect("setup pi --check --config-path '" + pi_cfg.string() + "'", 0, "is configured", nullptr);
        // Unconfigured --check must exit 1 (not usage error 2).
        expect("setup pi --check --config-path '" + (setup_tmp / "missing.json").string() + "'", 1, "not configured", nullptr);

        // B4c isolated HOME test: when models.yml exists alongside models.json, omp setup & --check target models.yml.
        const fs::path fake_home = setup_tmp / "home_yml";
        fs::create_directories(fake_home / ".omp" / "agent", ec);
        std::ofstream(fake_home / ".omp" / "agent" / "models.yml") << "providers: {}\n";
        std::ofstream(fake_home / ".omp" / "agent" / "models.json")
            << "{\"providers\":{\"extensa\":{\"baseUrl\":\"http://127.0.0.1:8087/v1\",\"api\":\"openai-completions\","
               "\"models\":[{\"id\":\"qwen4-35b-a3b\"}]}}}\n";
        auto run_with_home = [&](const fs::path& h, const std::string& args) -> int {
            out.clear();
            const std::string cmd = "HOME='" + h.string() + "' '" + b + "' " + args + " 2>&1";
            FILE* p = ::popen(cmd.c_str(), "r");
            if (!p) return -1;
            char buf[512];
            while (std::fgets(buf, sizeof(buf), p) != nullptr) out += buf;
            const int st = ::pclose(p);
            return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        };
        EXTENSA_ASSERT(run_with_home(fake_home, "setup omp --check") == 1);  // ignores stale models.json!
        EXTENSA_ASSERT(run_with_home(fake_home, "setup omp --apply") == 0);
        EXTENSA_ASSERT(run_with_home(fake_home, "setup omp --check") == 0);
        EXTENSA_ASSERT(run_with_home(fake_home, "setup omp --uninstall") == 0);
        EXTENSA_ASSERT(run_with_home(fake_home, "setup omp --check") == 1);

        // Legacy HOME with only models.json (no models.yml) falls back to models.json cleanly.
        const fs::path legacy_home = setup_tmp / "home_legacy";
        fs::create_directories(legacy_home / ".omp" / "agent", ec);
        std::ofstream(legacy_home / ".omp" / "agent" / "models.json") << "{\"providers\":{}}\n";
        EXTENSA_ASSERT(run_with_home(legacy_home, "setup omp --apply") == 0);
        EXTENSA_ASSERT(!fs::exists(legacy_home / ".omp" / "agent" / "models.yml"));
        EXTENSA_ASSERT(run_with_home(legacy_home, "setup omp --check") == 0);

        fs::remove_all(setup_tmp, ec);
    }
    // --host: localhost maps to IPv4 loopback; IPv6 and malformed addresses fail before model load.
    expect(srv + "--host localhost", 1, nullptr, "WARNING: binding");
    expect(srv + "--host 127.0.0.2", 1, nullptr, "WARNING: binding");
    expect(srv + "--host ::1", 2, "IPv6 is not supported", nullptr);
    expect(srv + "--host 256.0.0.1", 2, "invalid --host", nullptr);
    expect(srv + "--host 01.2.3.4", 2, "invalid --host", nullptr);
    expect(srv + "--host 1.2.3", 2, "invalid --host", nullptr);
    expect(srv + "--host example.com", 2, "invalid --host", nullptr);
    // Unauthenticated non-loopback bind warns; an API key file suppresses the warning.
    expect(srv + "--host 0.0.0.0", 1, "WARNING: binding 0.0.0.0:8087 without authentication", nullptr);
    expect(srv + "--host 0.0.0.0 --api-key-file /nonexistent-key", 1, nullptr, "WARNING: binding");
    // Optional encoded-prompt check against the real tokenizer (CPU only): EXTENSA_TEST_QWEN4_DIR.
    if (const char* qw = std::getenv("EXTENSA_TEST_QWEN4_DIR"); qw && *qw) {
        const std::string t = std::string("tokenize '") + qw + "' --prompt hi --effort ";
        expect(t + "medium", 0, "' high'", "' medium'");
        expect(t + "minimal", 0, "' low'", "' minimal'");
        std::printf("[PASS] qwen4 encoded effort (medium -> high, minimal -> low)\n");
    }
    std::printf("[PASS] cli flag parsing (--effort table, tokenize dispatch, missing values, --spec-relaxed, "
                "--deterministic-promotions, --rows-from, --prefill-stride, --sse-keepalive-ms, --version/--help, --host, auth warning)\n");
}
#endif

int main(int argc, char** argv) {
    bool cpu_only = false;
    bool real_compact_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--real-compact") == 0) {
            real_compact_only = true;
        }
    }
    if (real_compact_only) {
#ifdef EXTENSA_MODEL_QWEN4_MOE
        test_real_qwen4_idle_think_compact();
        return 0;
#else
        std::fprintf(stderr, "--real-compact requires qwen4_moe\n");
        return 1;
#endif
    }

    // Pure CPU-only unit, security, adversarial & loopback HTTP tests (safe in GPU-less CI & ASan/UBSan).
    test_json();
    test_warm_cache_paths();
    test_reasoning_effort_table();
    test_agent_setup();
#ifndef _WIN32
    test_cli_flag_parsing(argv[0]);
#endif
    test_platform_compat_and_async_store();
    test_tool_calling();
    test_streaming_tool_call_parser();
    test_tool_choice_runner();
    test_anthropic_protocol();
    test_http_transport_helpers();
    test_p1_cpu_topology_physical_cores();
    test_p1_iouring_timeout_and_pread_fallback();
    test_b0_a2_pcie_link_calibration();
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_lora_partial_cpu();
    test_prompt_undo_guards();
    test_decode_abort_and_restore();
    test_sleeping_weights();
    test_p1_ple_cache_layout();
    test_track_bc_stoch_tree_tvd_cpu();
    extensa::tests::test_w3c_short_prefill_hybrid_threshold();
#endif
    test_stop_sequence_filter_and_host_mem();
    test_top3_radix_prefix_cache();
    test_phase6_disk_prefix_cache();
    test_top3_json_schema_grammar();
    test_track_a_security_and_protocols();
    EXTENSA_ASSERT(extensa::tests::test_fp16_scalar_rounding());
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_dflash2_bounds_cpu();
    extensa::tests::test_w5a_adaptive_v();
    extensa::tests::test_w5c_unified_spec_cpu();
#endif

    if (cpu_only) {
        std::printf("ALL EXTENSA CPU-ONLY UNIT TESTS PASSED!\n");
        return 0;
    }

    test_fp8_quant_gpu();
    test_mxfp8_shared_expert_gpu();
    test_expert_store_file_backed_arena();
    test_stage1_fixes();
    test_phase11_auto_config();
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_idle_think_compact_gpu();
    test_stage2_stochastic_gpu_and_block_verify();
    test_track_bc_stoch_tree_gpu_parity();
    test_stage3_serial_gpu_kernels();
    test_stage4_r4_immutable_conv_ple_and_blas_ws();
    test_stage5_cpu_moe_and_device_plan();
    extensa::tests::run_w1_cpu_tests_and_microbench();
    extensa::test_w2_sc6::run_all_w2_sc6_tests();
    extensa::tests::run_w2_spec_tests();
    extensa::tests::run_w2_lmhead_tests_and_microbench();
    extensa::tests::run_w2_prefill_tests_and_microbench();
    test_w5_router_top8_plan_parity();
    test_w5_q6_fusion_parity();
    test_w5_gdn_qsa_parity();
    test_w5_spec_fold_parity();
    test_w5_tail_ple_parity();
    test_stage6_sam_v16_and_vram_idx_pool();
#ifdef ENABLE_EXPERIMENTAL_VK_IGPU
    test_top3_vk_igpu_nvfp4_parity();
#endif
    test_top3_branching_tree_verify();
    test_stream_aux_overlapped_gdn_commit();
    test_phase2_kernels_parity();
    test_phase4_dflash2_kernels();
    test_dflash2_host_fallback_d2h_gpu();
    test_phase6_kernels();
    test_phase8_elastic_paged_kv();
    test_phase9_draft_gather_and_gpu_selector();
    test_phase9b_microkernels();
    test_phase10_indexer_128k();
    test_phase11_gpu_rep_penalty_philox_and_verify_ple();
    test_gdn_wy_prefill_parity_and_bench();
    test_int4_kv_and_fp8_qsa_parity();
    test_phase5_kernel_floor_and_pdl();
    test_phase3_decode_spec_promo_and_partial_pin();
    test_phase4_decode_pcie_split_and_inplace_promo();
    test_prefill_phase1_megabatch_hybrid_and_ple();
    test_prefill_phase2_fp4_tc_hc_and_qsa();
    test_prefill_phase7a_fp8_dense_gemm();
    test_prefill_phase7c_dense_floor_kernels();
    test_v08_b3_b7_vram_cache_parity();
    test_blackwell_graph_d3_d5_parity();
    test_prefill_qsa_gdn_v4();
    test_qwen4_vision_and_multimodal();
#ifdef ENABLE_EXPERIMENTAL_NPU_VISION
    test_qwen4_npu_vision();
#endif
    test_qwen4_lora_config_and_synthetic_merge();
    test_real_qwen4_lora_adapter();
    test_real_qwen4_metadata_and_tokenizer();
    test_real_expert_store_parity();
#endif
    std::printf("ALL EXTENSA UNIT TESTS PASSED!\n");
    return 0;
}

