#include "extensa/core/win_compat.hpp"
#include "../support/quant_helpers.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "../support/scoped_env.hpp"
#include "../support/temp_dir.hpp"
#include "extensa/version.hpp"
#include "extensa/core/detail/setup_internal.hpp"
#include "extensa/cli_args.hpp"
#ifdef EXTENSA_MODEL_MISTRAL5
#include "extensa/models/mistral5/config.hpp"
#endif
#include "extensa/core/agent_setup.hpp"
void test_reasoning_effort_table() {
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

void test_cli_flag_parsing() {
    using namespace extensa;
    namespace fs = std::filesystem;
    using CliArgv = std::vector<std::string>;
    const tests::TempDir temp_dir("extensa-cli-test");
    const auto& temp = temp_dir.path();
    const std::string missing_model = (temp / "missing-model").string();

    // Exercise the same parser and CPU-only preflight used by the executable. Successful
    // model-command parsing proceeds to the expected checkpoint/tokenizer lookup failure.
    auto run_case = [&](const CliArgv& args, std::initializer_list<std::string> flags) -> CliDiagnostic {
        CliArgv arguments = {"extensa"};
        arguments.insert(arguments.end(), args.begin(), args.end());
        arguments.insert(arguments.end(), flags.begin(), flags.end());
        std::vector<const char*> argv;
        for (const auto& arg : arguments) argv.push_back(arg.c_str());
        const int argc = static_cast<int>(argv.size());
        auto result = parse_cli_args(argc, argv.data());
        switch (result.action) {
            case CliAction::Help: return {0, cli_usage()};
            case CliAction::Version: return {0, cli_version()};
            case CliAction::Setup: {
                const auto path = temp / "setup-output.txt";
                FILE* capture = std::fopen(path.string().c_str(), "w");
                EXTENSA_ASSERT(capture != nullptr);
                const int code = setup::detail::run_setup_cli_with_streams(argc, argv.data(), capture, capture);
                EXTENSA_ASSERT(std::fclose(capture) == 0);
                std::ifstream in(path);
                EXTENSA_ASSERT(in.good());
                return {code, std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>())};
            }
            case CliAction::Error: return {2, result.error + (result.show_usage ? cli_usage() : "")};
            case CliAction::Doctor:
            case CliAction::Top: EXTENSA_ASSERT(false); break;
            case CliAction::Dispatch: break;
        }

        auto& options = result.options;
        auto diagnostic = validate_cli_command(options);
        if (diagnostic.exit_code != 0) return diagnostic;

        if (options.cmd == "tokenize") {
            tokenizer::TiktokenTokenizer tok;
            std::string err;
            if (!tok.load(options.model_dir, err)) return {1, std::move(err)};
            tokenizer::ChatOptions chat;
            chat.reasoning_effort = options.effort;
            for (int32_t id : tok.encode_chat({{"user", options.prompt, ""}}, chat)) {
                diagnostic.message += "'" + tok.decode_token(id) + "'\n";
            }
            return diagnostic;
        }
        std::string type, err;
        const auto arch = detect_model_arch(options.model_dir, type, err);
        if (arch == ModelArch::Unknown) return {1, diagnostic.message + err};
        if (const char* model_error = validate_cli_model_options(options, arch)) return {2, model_error};

        EXTENSA_ASSERT(arch == ModelArch::Mistral5 &&
                       (options.cmd == "inspect" || options.cmd == "generate" || options.cmd == "serve" ||
                        options.cmd == "load-test" || options.cmd == "dump-logits"));
#ifdef EXTENSA_MODEL_MISTRAL5
        models::mistral5::Mistral5Config config;
        SafeTensorsArchive archive;
        EXTENSA_ASSERT(!models::mistral5::load_config(options.model_dir, config, err) ||
                       !archive.open(options.model_dir, err));
        return {1, "Mistral 5 error: " + err};
#else
        return {1, "error: Mistral 5 (mistral5) was not compiled into this binary"};
#endif
    };
    auto expect = [&](const CliArgv& args, std::initializer_list<std::string> flags, int code,
                      const char* must, const char* must_not) {
        const auto diagnostic = run_case(args, flags);
        const int rc = diagnostic.exit_code;
        const auto& out = diagnostic.message;
        if (rc != code || (must && out.find(must) == std::string::npos) ||
            (must_not && out.find(must_not) != std::string::npos)) {
            std::fprintf(stderr, "cli case failed: extensa");
            for (const auto& arg : args) std::fprintf(stderr, " [%s]", arg.c_str());
            for (const auto& arg : flags) std::fprintf(stderr, " [%s]", arg.c_str());
            std::fprintf(stderr, " -> rc=%d\n%s\n", rc, out.c_str());
            EXTENSA_ASSERT(false);
        }
    };
    const CliArgv gen = {"generate", missing_model, "--prompt", "hi"};
    const CliArgv srv = {"serve", missing_model};
    const auto model = temp / "architecture";
    EXTENSA_ASSERT(fs::create_directory(model));
    const CliArgv inspect = {"inspect", model.string(), "--kv-mode", "fp8"};
    const std::string fake_dflash = (temp / "dflash-dir").string();
    std::ofstream(model / "params.json") << R"({"hybrid_layer_pattern":"M*E","gdp":{}})";
    expect(inspect, {}, 1, "Mistral 5", "invalid --kv-mode");
    // Mistral 5 unlocks --dflash (with zero new CLI flags) and accepts --dense-mode s2|s3 alongside existing modes.
    for (const CliArgv& m5_cmd : {CliArgv{"generate", model.string(), "--prompt", "hi"},
                                   CliArgv{"serve", model.string()},
                                   CliArgv{"load-test", model.string()}}) {
        expect(m5_cmd, {"--dflash", fake_dflash}, 1, "Mistral 5", "unsupported Mistral 5 option");
        expect(m5_cmd, {"--dflash", fake_dflash, "--spec-window", "16"}, 1, "Mistral 5",
               "unsupported Mistral 5 option");
    }
    for (const char* dm : {"auto", "s2", "s3", "hybrid", "mxfp8", "native"}) {
        expect(inspect, {"--dense-mode", dm}, 1, "Mistral 5", "invalid --dense-mode");
        const std::string dm_str(dm);
        const std::string model_str = model.string();
        const char* argv_dm[] = {"extensa", "generate", model_str.c_str(), "--prompt", "hi",
                                 "--dense-mode", dm_str.c_str(), "--dflash", fake_dflash.c_str()};
        const auto parsed = parse_cli_args(static_cast<int>(std::size(argv_dm)), argv_dm);
        EXTENSA_ASSERT(parsed.action == CliAction::Dispatch);
        EXTENSA_ASSERT(parsed.options.dense_mode == dm_str);
        EXTENSA_ASSERT(parsed.options.dflash_dir == fake_dflash);
    }
    for (const char* bad_dm : {"bogus", "s4", "S2", "S3", "nvfp4", ""}) {
        expect(inspect, {"--dense-mode", bad_dm}, 2, "invalid --dense-mode", "unknown flag");
    }
    expect(inspect, {"--dense-mode"}, 2, "missing value for --dense-mode", "unknown flag");
#ifdef EXTENSA_MODEL_MISTRAL5
    // Unsupported Mistral 5 options remain rejected after unlocking --dflash and --image.
    expect({"generate", model.string(), "--prompt", "hi"}, {"--kv-mode", "int8"}, 2,
           "unsupported Mistral 5 option", nullptr);
    expect({"generate", model.string(), "--prompt", "hi"}, {"--kv-mode", "int4"}, 2,
           "unsupported Mistral 5 option", nullptr);
    expect({"generate", model.string(), "--prompt", "hi"}, {"--json-object"}, 2,
           "unsupported Mistral 5 option", nullptr);
    {
        const std::string model_img = model.string();
        const char* argv_img[] = {"extensa", "generate", model_img.c_str(), "--prompt", "hi", "--image", "img.png"};
        const auto parsed_img = parse_cli_args(static_cast<int>(std::size(argv_img)), argv_img);
        EXTENSA_ASSERT(parsed_img.action == CliAction::Dispatch);
        EXTENSA_ASSERT(validate_cli_model_options(parsed_img.options, ModelArch::Mistral5) == nullptr);
    }
#endif
    {
        const char* argv_top[] = {"extensa", "top", "--once"};
        const auto parsed_top = parse_cli_args(static_cast<int>(std::size(argv_top)), argv_top);
        EXTENSA_ASSERT(parsed_top.action == CliAction::Top);
    }
    for (const char* type : {"nemochonk", "mistral5"}) {
        std::ofstream(model / "config.json") << R"({"model_type":")" << type << R"("})";
        expect(inspect, {}, 1, "Mistral 5", nullptr);
        expect({"generate", model.string(), "--prompt", "hi"},
               {"--dflash", fake_dflash, "--dense-mode", "s2"}, 1, "Mistral 5", "unsupported Mistral 5 option");
        expect({"serve", model.string()},
               {"--dflash", fake_dflash, "--dense-mode", "s3"}, 1, "Mistral 5", "unsupported Mistral 5 option");
    }
    std::ofstream(model / "config.json") << R"({"model_type":"qwen4_moe"})";
    expect(inspect, {}, 2, "not supported by qwen4_moe", nullptr);
    expect({"generate", model.string(), "--prompt", "hi"}, {"--dense-mode", "s2"}, 2,
           "not supported by qwen4_moe", nullptr);
    expect({"generate", model.string(), "--prompt", "hi"}, {"--dense-mode", "s3"}, 2,
           "not supported by qwen4_moe", nullptr);
    fs::remove_all(model);

    // Frozen CLI defaults must remain intact (docs/STABILITY.md).
    {
        const char* argv_def[] = {"extensa", "serve", missing_model.c_str()};
        const auto def = parse_cli_args(static_cast<int>(std::size(argv_def)), argv_def);
        EXTENSA_ASSERT(def.action == CliAction::Dispatch);
        EXTENSA_ASSERT(def.options.ctx_tokens == 16384u);
        EXTENSA_ASSERT(def.options.host == "127.0.0.1");
        EXTENSA_ASSERT(def.options.port == 8087u);
        EXTENSA_ASSERT(def.options.spec_window == 8u);
        EXTENSA_ASSERT(def.options.sse_keepalive_ms == 15000u);
        EXTENSA_ASSERT(def.options.effort == "low");
        EXTENSA_ASSERT(def.options.dense_mode.empty());
        EXTENSA_ASSERT(def.options.dflash_dir.empty());
    }

    // --effort: shared table, case-insensitive, numerics in [0, 1]; unknown and missing values rejected.
    for (const char* ok : {"off", "none", "disabled", "minimal", "low", "medium", "high", "xhigh", "MAX", "0", "0.5", "1"}) {
        expect(gen, {"--effort", ok}, 1, nullptr, "invalid --effort");
    }
    expect(gen, {"--effort", "bogus"}, 2, "invalid --effort 'bogus'", nullptr);
    expect(gen, {"--effort", "1.5"}, 2, "invalid --effort '1.5'", nullptr);
    expect(gen, {"--effort", "-0.3"}, 2, "invalid --effort '-0.3'", nullptr);
    // tokenize dispatches before model detection, so it must see the same parsed effort.
    const CliArgv tok = {"tokenize", missing_model, "--prompt", "hi"};
    expect(tok, {"--effort", "medium"}, 1, "no tiktoken model found", "invalid --effort");
    expect(tok, {"--effort", "0.5"}, 1, "no tiktoken model found", "invalid --effort");
    expect(tok, {"--effort", "bogus"}, 2, "invalid --effort 'bogus'", nullptr);
    expect(gen, {"--effort"}, 2, "missing value for --effort", "unknown flag");
    expect(gen, {"--temp"}, 2, "missing value for --temp", "unknown flag");
    // --spec-relaxed: optional value; a following flag is not consumed, a negative number is.
#ifdef EXTENSA_MODEL_QWEN4_MOE
    expect(gen, {"--spec-relaxed"}, 1, nullptr, "unknown flag");
    expect(gen, {"--spec-relaxed", "--temp", "0"}, 1, nullptr, "unknown flag");
    expect(gen, {"--spec-relaxed", "-0.3"}, 2, "invalid --spec-relaxed '-0.3'", "unknown flag");
    expect(gen, {"--spec-relaxed", "0.5/1.2"}, 1, nullptr, "invalid --spec-relaxed");
    expect(gen, {"--spec-relaxed", ""}, 2, "invalid --spec-relaxed ''", nullptr);
    expect(gen, {"--spec-relaxed", "1"}, 1, nullptr, "invalid --spec-relaxed");    // preset 0.5/1.2
    expect(gen, {"--spec-relaxed", "1.0"}, 1, nullptr, "invalid --spec-relaxed");  // tau = 1
    for (const char* bad : {"0.5/", "/1.2", "0.5/1.2/3", "0.5//1.2", "a/b", "6", "0.5/11"}) {
        expect(gen, {"--spec-relaxed", bad}, 2, "invalid --spec-relaxed", "unknown flag");
    }
    expect(gen, {"--spec-relaxed", "--effort", "high"}, 1, nullptr, "invalid");
    // --deterministic-promotions is generate-only; --rows-from and --prefill-stride are dump-logits-only.
    expect(gen, {"--lora-allow-unapplied"}, 2, "requires --lora", nullptr);
    expect(gen, {"--deterministic-promotions"}, 1, nullptr, "deterministic-promotions");
    expect(srv, {"--deterministic-promotions"}, 2, "only valid for generate", nullptr);
#else
    expect(gen, {"--spec-relaxed", "0.5"}, 2, "only implemented for qwen4_moe", nullptr);
#endif
    const CliArgv dump = {"dump-logits", missing_model, "--prompt", "hi", "--out", "unused.f32"};
    expect(dump, {"--rows-from", "4"}, 1, nullptr, "rows-from");
    expect(dump, {"--rows-from", "-1"}, 2, "invalid --rows-from", nullptr);
    expect(dump, {"--rows-from", "x"}, 2, "invalid --rows-from", nullptr);
    expect(dump, {"--rows-from"}, 2, "missing value for --rows-from", nullptr);
    expect(gen, {"--rows-from", "4"}, 2, "only valid for dump-logits", nullptr);
    expect(dump, {"--prefill-stride", "1"}, 1, nullptr, "prefill-stride");
    expect(dump, {"--prefill-stride", "0"}, 2, "invalid --prefill-stride", nullptr);
    expect(dump, {"--prefill-stride", "x"}, 2, "invalid --prefill-stride", nullptr);
    expect(dump, {"--prefill-stride"}, 2, "missing value for --prefill-stride", nullptr);
    expect(gen, {"--prefill-stride", "64"}, 2, "only valid for dump-logits", nullptr);
    // --sse-keepalive-ms: serve-only, unsigned ms in [0, 3600000] (0 disables keepalives).
    for (const char* ok : {"0", "15000", "3600000"}) {
        expect(srv, {"--sse-keepalive-ms", ok}, 1, nullptr, "sse-keepalive-ms");
    }
    for (const char* bad : {"-1", "x", "3600001", ""}) {
        expect(srv, {"--sse-keepalive-ms", bad}, 2, "invalid --sse-keepalive-ms", "unknown flag");
    }
    expect(srv, {"--sse-keepalive-ms"}, 2, "missing value for --sse-keepalive-ms", "unknown flag");
    expect(gen, {"--sse-keepalive-ms", "100"}, 2, "--sse-keepalive-ms is only valid for serve", nullptr);
    // --dump-last-hidden: valid on generate/dump-logits/serve for Mistral 5 only.
    expect(gen, {"--dump-last-hidden"}, 2, "missing value for --dump-last-hidden", "unknown flag");
    expect(gen, {"--dump-last-hidden", "out.extmtp"}, 1, nullptr, "only valid for");
    expect(dump, {"--dump-last-hidden", "out.extmtp"}, 1, nullptr, "only valid for");
    expect(srv, {"--dump-last-hidden", "out.extmtp"}, 1, nullptr, "only valid for");
    expect({"inspect", missing_model}, {"--dump-last-hidden", "out.extmtp"}, 2,
           "--dump-last-hidden is only valid for generate, dump-logits or serve", nullptr);
    // --version / --help: version string and the warm-profile location line.
    expect({"--version"}, {}, 0, (std::string("extensa ") + kExtensaVersion).c_str(), nullptr);
    expect({"--help"}, {}, 0, "extensa/warm-cache/<model>-<hash>.bin", nullptr);
    expect({"--help"}, {}, 0, "[--sse-keepalive-ms N]", nullptr);
    expect({"--help"}, {}, 0, "[--config-path PATH]", nullptr);
    expect({"--help"}, {}, 0, "--dense-mode auto|s2|s3|hybrid|mxfp8|native", nullptr);
    // Unknown top-level command must exit 2 before attempting to open model_dir.
    expect({"bogus-cmd", missing_model}, {}, 2, "unknown command", nullptr);
    // B4d & B4f: `extensa setup` usage errors and conflicting mode flags must exit 2 (STABILITY.md).
    expect({"setup"}, {}, 2, "Usage:", nullptr);
    expect({"setup", "--help"}, {}, 0, "Usage:", nullptr);
    expect({"setup", "--list"}, {}, 0, ".omp/agent/models.yml", nullptr);
    expect({"setup", "--list"}, {}, 0, ".aider.conf.yml", nullptr);
    expect({"setup", "bogus-agent"}, {}, 2, "unknown agent", nullptr);
    expect({"setup", "pi", "--unknown-flag"}, {}, 2, "unknown option", nullptr);
    expect({"setup", "pi", "--url"}, {}, 2, "missing value", nullptr);
    expect({"setup", "pi", "--ctx", "0"}, {}, 2, "invalid --ctx", nullptr);
    expect({"setup", "pi", "--ctx", "abc"}, {}, 2, "invalid --ctx", nullptr);
    expect({"setup", "pi", "--config-path", ""}, {}, 2, "--config-path must not be empty", nullptr);
    expect({"setup", "pi", "--url", "--apply"}, {}, 2, "missing value for '--url'", nullptr);
    expect({"setup", "codex", "--model", "bad\n[injected]"}, {}, 2, "control characters", nullptr);
    expect({"setup", "--apply"}, {}, 2, "missing <agent>", nullptr);
    expect({"setup", "--list", "pi"}, {}, 2, "--list cannot be combined", nullptr);
    {
        const fs::path setup_tmp = temp / "setup";
        std::error_code ec;
        fs::create_directories(setup_tmp, ec);
        const fs::path pi_cfg = setup_tmp / "pi.json";
        expect({"setup", "pi", "--apply", "--config-path", pi_cfg.string()}, {}, 0, "Configured pi", nullptr);
        expect({"setup", "pi", "--check", "--config-path", pi_cfg.string()}, {}, 0, "is configured", nullptr);
        // B4f: --dry-run --uninstall (in either order) must exit 2 and NOT uninstall!
        expect({"setup", "pi", "--dry-run", "--uninstall", "--config-path", pi_cfg.string()}, {}, 2, "conflicting mode flags", nullptr);
        expect({"setup", "pi", "--uninstall", "--dry-run", "--config-path", pi_cfg.string()}, {}, 2, "conflicting mode flags", nullptr);
        expect({"setup", "pi", "--apply", "--check", "--config-path", pi_cfg.string()}, {}, 2, "conflicting mode flags", nullptr);
        expect({"setup", "pi", "--check", "--config-path", pi_cfg.string()}, {}, 0, "is configured", nullptr);
        // Unconfigured --check must exit 1 (not usage error 2).
        expect({"setup", "pi", "--check", "--config-path", (setup_tmp / "missing.json").string()}, {}, 1, "not configured", nullptr);

        // B4c isolated HOME test: when models.yml exists alongside models.json, omp setup & --check target models.yml.
        const fs::path fake_home = setup_tmp / "home_yml";
        fs::create_directories(fake_home / ".omp" / "agent", ec);
        std::ofstream(fake_home / ".omp" / "agent" / "models.yml") << "providers: {}\n";
        std::ofstream(fake_home / ".omp" / "agent" / "models.json")
            << "{\"providers\":{\"extensa\":{\"baseUrl\":\"http://127.0.0.1:8087/v1\",\"api\":\"openai-completions\","
               "\"models\":[{\"id\":\"qwen4-35b-a3b\"}]}}}\n";
        auto run_with_home = [&](const fs::path& h, const CliArgv& args) {
            const tests::ScopedEnv home("HOME", h.string().c_str());
            return run_case(args, {}).exit_code;
        };
        EXTENSA_ASSERT(run_with_home(fake_home, {"setup", "omp", "--check"}) == 1);  // ignores stale models.json!
        EXTENSA_ASSERT(run_with_home(fake_home, {"setup", "omp", "--apply"}) == 0);
        EXTENSA_ASSERT(run_with_home(fake_home, {"setup", "omp", "--check"}) == 0);
        EXTENSA_ASSERT(run_with_home(fake_home, {"setup", "omp", "--uninstall"}) == 0);
        EXTENSA_ASSERT(run_with_home(fake_home, {"setup", "omp", "--check"}) == 1);

        // Legacy HOME with only models.json (no models.yml) falls back to models.json cleanly.
        const fs::path legacy_home = setup_tmp / "home_legacy";
        fs::create_directories(legacy_home / ".omp" / "agent", ec);
        std::ofstream(legacy_home / ".omp" / "agent" / "models.json") << "{\"providers\":{}}\n";
        EXTENSA_ASSERT(run_with_home(legacy_home, {"setup", "omp", "--apply"}) == 0);
        EXTENSA_ASSERT(!fs::exists(legacy_home / ".omp" / "agent" / "models.yml"));
        EXTENSA_ASSERT(run_with_home(legacy_home, {"setup", "omp", "--check"}) == 0);

        // Isolated HOME round-trip for aider (~/.aider.conf.yml) plus CLI dispatch with --config-path.
        const fs::path aider_home = setup_tmp / "home_aider";
        fs::create_directories(aider_home, ec);
        EXTENSA_ASSERT(run_with_home(aider_home, {"setup", "aider", "--check"}) == 1);
        EXTENSA_ASSERT(run_with_home(aider_home, {"setup", "aider", "--apply"}) == 0);
        EXTENSA_ASSERT(fs::exists(aider_home / ".aider.conf.yml"));
        EXTENSA_ASSERT(run_with_home(aider_home, {"setup", "aider", "--check"}) == 0);
        EXTENSA_ASSERT(run_with_home(aider_home, {"setup", "aider", "--uninstall"}) == 0);
        EXTENSA_ASSERT(run_with_home(aider_home, {"setup", "aider", "--check"}) == 1);

        const fs::path aider_cfg = setup_tmp / "aider-cli.yml";
        expect({"setup", "aider", "--api-key", "cli-secret", "--config-path", aider_cfg.string()},
               {}, 0, "<REDACTED>", "cli-secret");
        expect({"setup", "aider", "--apply", "--api-key", "cli-secret", "--config-path", aider_cfg.string()},
               {}, 0, "Configured aider", nullptr);
        expect({"setup", "aider", "--check", "--api-key", "cli-secret", "--config-path", aider_cfg.string()},
               {}, 0, "is configured", nullptr);
        expect({"setup", "aider", "--uninstall", "--api-key", "cli-secret", "--config-path", aider_cfg.string()},
               {}, 0, "Removed Extensa entry", nullptr);
    }
    // --host: localhost maps to IPv4 loopback; IPv6 and malformed addresses fail before model load.
    expect(srv, {"--host", "localhost"}, 1, nullptr, "WARNING: binding");
    expect(srv, {"--host", "127.0.0.2"}, 1, nullptr, "WARNING: binding");
    expect(srv, {"--host", "::1"}, 2, "IPv6 is not supported", nullptr);
    expect(srv, {"--host", "256.0.0.1"}, 2, "invalid --host", nullptr);
    expect(srv, {"--host", "01.2.3.4"}, 2, "invalid --host", nullptr);
    expect(srv, {"--host", "1.2.3"}, 2, "invalid --host", nullptr);
    expect(srv, {"--host", "example.com"}, 2, "invalid --host", nullptr);
    // Unauthenticated non-loopback bind warns; an API key file suppresses the warning.
    expect(srv, {"--host", "0.0.0.0"}, 1, "WARNING: binding 0.0.0.0:8087 without authentication", nullptr);
    expect(srv, {"--host", "0.0.0.0", "--api-key-file", "/nonexistent-key"}, 1, nullptr, "WARNING: binding");
    // Optional encoded-prompt check against the real tokenizer (CPU only): EXTENSA_TEST_MODEL_DIR.
    if (const char* qw = std::getenv("EXTENSA_TEST_MODEL_DIR"); qw && *qw) {
        const CliArgv t = {"tokenize", qw, "--prompt", "hi", "--effort"};
        expect(t, {"medium"}, 0, "' high'", "' medium'");
        expect(t, {"minimal"}, 0, "' low'", "' minimal'");
        std::printf("[PASS] qwen4 encoded effort (medium -> high, minimal -> low)\n");
    }
    std::printf("[PASS] cli flag parsing (--effort table, tokenize dispatch, missing values, --spec-relaxed, "
                "--deterministic-promotions, --rows-from, --prefill-stride, --sse-keepalive-ms, --version/--help, --host, auth warning)\n");
}
