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
#include "test_w1_cpu.hpp"
#include "test_w2_sc6.hpp"
#include "test_w2_spec.hpp"
#include "test_w2_lmhead.hpp"
#include "test_w2_prefill.hpp"
#endif

#include <cstring>

#ifdef EXTENSA_MODEL_QWEN4_MOE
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
    struct Case { const char* raw; const char* canon; const char* qwen; const char* inkling; };
    static constexpr Case kCases[] = {
        {"off", "off", "off", "0"},          {"None", "off", "off", "0"},        {"disabled", "off", "off", "0"},
        {"minimal", "minimal", "low", "0.1"}, {"low", "low", "low", "0.2"},       {" Medium ", "medium", "high", "0.7"},
        {"high", "high", "high", "0.9"},     {"xhigh", "xhigh", "xhigh", "0.99"}, {"MAX", "xhigh", "xhigh", "0.99"},
        {"0", "off", "off", "0"},            {"0.0", "off", "off", "0"},          {"0.1", "0.1", "low", "0.1"},
        {"0.5", "0.5", "high", "0.5"},       {"0.50", "0.5", "high", "0.5"},      {".7", "0.7", "high", "0.7"},
        {"0.95", "0.95", "xhigh", "0.95"},   {"1", "1", "xhigh", "0.99"},         {"1.0", "1", "xhigh", "0.99"},
        {"0.00001", "0.00001", "low", "0.00001"},
    };
    for (const auto& c : kCases) {
        EXTENSA_ASSERT_MSG(normalize_reasoning_effort(c.raw) == c.canon, c.raw);
        EXTENSA_ASSERT_MSG(qwen4_template_effort(c.raw) == c.qwen, c.raw);
        EXTENSA_ASSERT_MSG(inkling_template_effort(c.raw) == c.inkling, c.raw);
    }
    for (const char* bad : {"", " ", "bogus", "1.5", "-0.3", "-0", "+0.5", "1e-1", "inf", "nan", "0x1", "0..5", ".", "0.5/1"}) {
        EXTENSA_ASSERT_MSG(normalize_reasoning_effort(bad).empty(), bad);
        EXTENSA_ASSERT_MSG(qwen4_template_effort(bad) == "high", bad);    // ChatOptions default
        EXTENSA_ASSERT_MSG(inkling_template_effort(bad) == "0.9", bad);
    }
    std::printf("[PASS] reasoning effort table (canonical 6 levels + numerics; Qwen4 4-level fold; Inkling scale)\n");
}

static void test_agent_setup() {
    namespace fs = std::filesystem;
    using namespace extensa::setup;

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

    // 2. Codex TOML managed block: preserves existing TOML, idempotent apply, check, uninstall.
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
        o.config_path_override = cfg.string();

        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        EXTENSA_ASSERT(run_agent_setup(o).ok);  // idempotent
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);

        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        std::ifstream in(cfg);
        std::string remaining((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        EXTENSA_ASSERT(remaining.find("model = \"existing\"") != std::string::npos);
        EXTENSA_ASSERT(remaining.find("extensa-setup") == std::string::npos);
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
    // --deterministic-promotions is generate-only; --rows-from is dump-logits-only.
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
    expect("--version", 0, "extensa 0.8.2", nullptr);
    expect("--help", 0, "extensa/warm-cache/<model>-<hash>.bin", nullptr);
    expect("--help", 0, "[--sse-keepalive-ms N]", nullptr);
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
    // Optional encoded-prompt check against real tokenizers (CPU only): EXTENSA_TEST_INKLING_DIR / EXTENSA_TEST_QWEN4_DIR.
    if (const char* ink = std::getenv("EXTENSA_TEST_INKLING_DIR"); ink && *ink) {
        const std::string t = std::string("tokenize '") + ink + "' --prompt hi --effort ";
        // o200k splits digits, so the level shows up as its last digit token; "hi" has no digits and 0.9 is the default.
        for (const auto& [e, want] : {std::pair{"medium", "'7'"}, std::pair{"minimal", "'1'"}, std::pair{"0.5", "'5'"}}) {
            expect(t + e, 0, want, "'9'");
        }
        std::printf("[PASS] inkling encoded effort (medium 0.7, minimal 0.1, 0.5)\n");
    }
    if (const char* qw = std::getenv("EXTENSA_TEST_QWEN4_DIR"); qw && *qw) {
        const std::string t = std::string("tokenize '") + qw + "' --prompt hi --effort ";
        expect(t + "medium", 0, "' high'", "' medium'");
        expect(t + "minimal", 0, "' low'", "' minimal'");
        std::printf("[PASS] qwen4 encoded effort (medium -> high, minimal -> low)\n");
    }
    std::printf("[PASS] cli flag parsing (--effort table, tokenize dispatch, missing values, --spec-relaxed, "
                "--deterministic-promotions, --rows-from, --sse-keepalive-ms, --version/--help, --host, auth warning)\n");
}
#endif

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        }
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
    test_decode_abort_and_restore();
    {
        using namespace extensa::models::qwen4_moe;
        VisionConfig cfg{};
        RgbImage image{1920, 1080, {}};
        ImageGridTHW grid{};
        std::string err;
        EXTENSA_ASSERT(plan_image_grid(image, cfg, 4194304, 0, grid, err));
        EXTENSA_ASSERT(grid.merged_tokens() == 60 * 34);
        EXTENSA_ASSERT(plan_image_grid(image, cfg, 4194304, 256, grid, err));
        EXTENSA_ASSERT(grid.merged_tokens() <= 256 && grid.num_patches() <= 1024);
        EXTENSA_ASSERT(plan_image_grid(image, cfg, 131072, 800, grid, err));
        EXTENSA_ASSERT(grid.merged_tokens() <= 128);
        image = {200, 1, {}};
        EXTENSA_ASSERT(plan_image_grid(image, cfg, 4194304, 64, grid, err));
        EXTENSA_ASSERT(grid.merged_tokens() <= 64);
        image = {201, 1, {}};
        EXTENSA_ASSERT(!plan_image_grid(image, cfg, 4194304, 256, grid, err));
        image = {256, 256, std::vector<uint8_t>(256 * 256 * 3, 42)};
        PreprocessedImage original, bounded;
        EXTENSA_ASSERT(preprocess_image(image, cfg, original, err));
        EXTENSA_ASSERT(preprocess_image(image, cfg, bounded, err, 4194304, 1));
        EXTENSA_ASSERT(bounded.grid.merged_tokens() == 64 && original.patches == bounded.patches);
    }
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
    test_stage6_sam_v16_and_vram_idx_pool();
#ifdef ENABLE_EXPERIMENTAL_VK_IGPU
    test_top3_vk_igpu_nvfp4_parity();
#endif
    test_top3_branching_tree_verify();
    test_stream_aux_overlapped_gdn_commit();
    test_phase2_kernels_parity();
    test_phase4_dflash2_kernels();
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
#ifdef EXTENSA_MODEL_INKLING2_MINI
    test_inkling2_shape_and_schedule();
    test_inkling2_kernels_parity();
    test_inkling2_softcap_moe_gpu_cpu_parity();
    test_real_inkling2_metadata_and_tokenizer();
#endif
    std::printf("ALL EXTENSA UNIT TESTS PASSED!\n");
    return 0;
}

