#include "../support/scoped_env.hpp"
#include "../support/temp_dir.hpp"
#include "extensa/core/agent_setup.hpp"
#include "extensa/core/detail/setup_internal.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

void test_agent_setup() {
    namespace fs = std::filesystem;
    using namespace extensa::setup;

    EXTENSA_ASSERT(SetupOptions{}.context_window == 16384u);
    const auto agents = list_agents();
    EXTENSA_ASSERT(agents.size() == 6u);

    const extensa::tests::TempDir temp("extensa-setup-test");
    const auto& tmp_dir = temp.path();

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
                std::ifstream ifs(ml);
                std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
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
                    std::ifstream ifs(cmt);
                    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    EXTENSA_ASSERT(body.find("[mcp_servers.mytool]") != std::string::npos);
                }
                oc.mode = Mode::Uninstall;
                EXTENSA_ASSERT(run_agent_setup(oc).ok);
                {
                    std::ifstream ifs(cmt);
                    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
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
                    std::ifstream ifs(pre);
                    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    EXTENSA_ASSERT(body.find("\"a=b\" = [\n  \"keep\",\n]") != std::string::npos);
                }
                op.mode = Mode::Uninstall;
                EXTENSA_ASSERT(run_agent_setup(op).ok);
                {
                    std::ifstream ifs(pre);
                    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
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
                std::ifstream ifs(mcp);
                std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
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
                std::ifstream ifs(mcp);
                std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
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

    // 2b. Aider YAML (~/.aider.conf.yml): fresh install, key redaction, unrelated YAML preservation
    //     (comments, sequences, block/multiline scalars, document markers), openai/ model prefix,
    //     conflict refusal without --force, --force in-place update, check/uninstall guards, and
    //     rejection of malformed/flow/duplicate/complex YAML constructs.
    {
        // Fresh install round-trip: missing file -> dry-run -> check(false) -> apply -> idempotent apply ->
        // check(true) -> uninstall -> check(false).
        const fs::path fresh = tmp_dir / "aider-fresh.yml";
        SetupOptions o;
        o.agent = "aider";
        o.base_url = "http://127.0.0.1:8087";
        o.model_id = "qwen4-35b-a3b";
        o.api_key = "super-secret-aider-key";
        o.config_path_override = fresh.string();

        o.mode = Mode::DryRun;
        auto r_dry = run_agent_setup(o);
        EXTENSA_ASSERT(r_dry.ok);
        EXTENSA_ASSERT(!fs::exists(fresh));
        EXTENSA_ASSERT(r_dry.preview.find("super-secret-aider-key") == std::string::npos);
        EXTENSA_ASSERT(r_dry.preview.find("<REDACTED>") != std::string::npos);
        EXTENSA_ASSERT(r_dry.preview.find("openai-api-base: \"http://127.0.0.1:8087/v1\"") != std::string::npos);
        EXTENSA_ASSERT(r_dry.preview.find("model: \"openai/qwen4-35b-a3b\"") != std::string::npos);

        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        // Uninstall on missing file is a clean no-op and must NOT create the file.
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        EXTENSA_ASSERT(!fs::exists(fresh));

        o.mode = Mode::Apply;
        auto r_app = run_agent_setup(o);
        EXTENSA_ASSERT(r_app.ok && r_app.configured);
        for (const auto& de : fs::directory_iterator(tmp_dir)) {
            EXTENSA_ASSERT(de.path().filename().string().find(".extensa-tmp.") == std::string::npos);
        }
#ifndef _WIN32
        EXTENSA_ASSERT((fs::status(fresh).permissions() & (fs::perms::group_all | fs::perms::others_all)) ==
                       fs::perms::none);
#endif
        std::string applied_once;
        {
            std::ifstream in(fresh);
            applied_once.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }
        // Idempotent re-apply produces byte-identical output.
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        {
            std::ifstream in(fresh);
            std::string applied_twice((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(applied_twice == applied_once);
        }

        // Check passes with both unprefixed and already-prefixed openai/ model IDs, and with /v1 URL.
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);
        {
            SetupOptions o_prefixed = o;
            o_prefixed.model_id = "openai/qwen4-35b-a3b";
            o_prefixed.base_url = "http://127.0.0.1:8087/v1/";
            EXTENSA_ASSERT(run_agent_setup(o_prefixed).configured);
            // Re-applying with openai/-prefixed model must NOT double-prefix to openai/openai/.
            o_prefixed.mode = Mode::Apply;
            EXTENSA_ASSERT(run_agent_setup(o_prefixed).ok);
            std::ifstream in(fresh);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body.find("openai/openai/") == std::string::npos);
            EXTENSA_ASSERT(body.find("model: \"openai/qwen4-35b-a3b\"") != std::string::npos);
        }
        // Explicit --api-key check verifies exact token; wrong model or wrong URL fails --check.
        {
            SetupOptions o_chk = o;
            o_chk.mode = Mode::Check;
            o_chk.api_key = "wrong-key";
            o_chk.api_key_explicit = true;
            EXTENSA_ASSERT(!run_agent_setup(o_chk).configured);
            o_chk.api_key = "super-secret-aider-key";
            EXTENSA_ASSERT(run_agent_setup(o_chk).configured);
            o_chk.model_id = "other-model";
            EXTENSA_ASSERT(!run_agent_setup(o_chk).configured);
            o_chk.model_id = "qwen4-35b-a3b";
            o_chk.base_url = "http://127.0.0.1:9999";
            EXTENSA_ASSERT(!run_agent_setup(o_chk).configured);
        }

        // Uninstall removes all three Extensa keys cleanly.
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);

        // Preserve unrelated YAML: BOM, --- / ... markers, comments, indented and zero-indent lists,
        // block scalar containing spoofed keys, multiline quoted string and flow list with column-0 spoofed keys.
        const fs::path rich = tmp_dir / "aider-rich.yml";
        std::ofstream(rich)
            << "\xEF\xBB\xBF---\n"
               "# user aider settings\n"
               "auto-commits: false\n"
               "read:\n"
               "- CONVENTIONS.md\n"
               "  - docs/style.md\n"
               "set-env:\n"
               "  - FOO=bar\n"
               "commit-prompt: |\n"
               "  model: spoofed-block\n"
               "  openai-api-base: http://spoofed.example/v1\n"
               "note: \"line1\n"
               "model: spoofed-quoted\n"
               "line3\"\n"
               "extra-files: [\n"
               "\"openai-api-base: http://spoofed-flow/v1\",\n"
               "]\n"
               "... # end of doc\n";
        o.config_path_override = rich.string();
        o.api_key = "local-extensa";
        o.mode = Mode::Check;
        EXTENSA_ASSERT(!run_agent_setup(o).configured);  // spoofed keys must NOT fool --check
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        {
            std::ifstream in(rich);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const size_t p_base = body.find("openai-api-base: \"http://127.0.0.1:8087/v1\"");
            const size_t p_dots = body.find("... # end of doc");
            EXTENSA_ASSERT(p_base != std::string::npos && p_dots != std::string::npos && p_base < p_dots);
            EXTENSA_ASSERT(body.find("auto-commits: false") != std::string::npos);
            EXTENSA_ASSERT(body.find("- CONVENTIONS.md") != std::string::npos);
            EXTENSA_ASSERT(body.find("model: spoofed-block") != std::string::npos);
            EXTENSA_ASSERT(body.find("model: spoofed-quoted") != std::string::npos);
            EXTENSA_ASSERT(body.find("openai-api-base: http://spoofed-flow/v1") != std::string::npos);
        }
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);
        o.mode = Mode::Uninstall;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        {
            std::ifstream in(rich);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body.find("auto-commits: false") != std::string::npos);
            EXTENSA_ASSERT(body.find("- CONVENTIONS.md") != std::string::npos);
            EXTENSA_ASSERT(body.find("model: spoofed-block") != std::string::npos);
            EXTENSA_ASSERT(body.find("... # end of doc") != std::string::npos);
            EXTENSA_ASSERT(body.find("openai-api-base: \"http://127.0.0.1:8087/v1\"") == std::string::npos);
        }

        // Conflict protection on apply & uninstall (never leaking secrets), plus --force in-place update.
        const fs::path conflict = tmp_dir / "aider-conflict.yml";
        const std::string conflict_body =
            "dark-mode: true\n"
            "openai-api-base: https://api.example.com/v1\n"
            "openai-api-key: sk-aider-top-secret\n"
            "model: gpt-4o\n";
        std::ofstream(conflict) << conflict_body;
        o.config_path_override = conflict.string();
        o.mode = Mode::Apply;
        o.force = false;
        auto r_c1 = run_agent_setup(o);
        EXTENSA_ASSERT(!r_c1.ok && r_c1.error.find("openai-api-base") != std::string::npos);
        o.mode = Mode::Uninstall;
        auto r_u1 = run_agent_setup(o);
        EXTENSA_ASSERT(!r_u1.ok && r_u1.error.find("openai-api-base") != std::string::npos);
        {
            std::ifstream in(conflict);
            std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(after == conflict_body);
        }

        // Pre-existing model or openai-api-key without openai-api-base must be refused without leaking secret.
        {
            const fs::path only_model = tmp_dir / "aider-only-model.yml";
            std::ofstream(only_model) << "model: claude-3-7-sonnet\n";
            o.config_path_override = only_model.string();
            o.mode = Mode::Apply;
            auto rm = run_agent_setup(o);
            EXTENSA_ASSERT(!rm.ok && rm.error.find("model") != std::string::npos);
            // Uninstall without openai-api-base leaves user's model untouched.
            o.mode = Mode::Uninstall;
            EXTENSA_ASSERT(run_agent_setup(o).ok);
            std::ifstream in(only_model);
            std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(after == "model: claude-3-7-sonnet\n");
        }
        {
            const fs::path only_key = tmp_dir / "aider-only-key.yml";
            std::ofstream(only_key) << "openai-api-key: sk-aider-secret-only\n";
            o.config_path_override = only_key.string();
            o.mode = Mode::Apply;
            auto rk = run_agent_setup(o);
            EXTENSA_ASSERT(!rk.ok && rk.error.find("openai-api-key") != std::string::npos);
            EXTENSA_ASSERT(rk.error.find("sk-aider-secret-only") == std::string::npos);
        }

        // --force overwrites existing conflicting keys in place without duplicates, keeping unrelated keys.
        o.config_path_override = conflict.string();
        o.force = true;
        o.mode = Mode::Apply;
        EXTENSA_ASSERT(run_agent_setup(o).ok);
        o.force = false;
        o.mode = Mode::Check;
        EXTENSA_ASSERT(run_agent_setup(o).configured);
        {
            std::ifstream in(conflict);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body.find("dark-mode: true") != std::string::npos);
            EXTENSA_ASSERT(body.find("https://api.example.com/v1") == std::string::npos);
            EXTENSA_ASSERT(body.find("sk-aider-top-secret") == std::string::npos);
            EXTENSA_ASSERT(body.find("gpt-4o") == std::string::npos);
        }

        // Uninstall preserves customized non-matching model/openai-api-key and warns when openai-api-base matches.
        {
            const fs::path partial = tmp_dir / "aider-partial.yml";
            std::ofstream(partial)
                << "dark-mode: true\n"
                   "openai-api-base: \"http://127.0.0.1:8087/v1\"\n"
                   "openai-api-key: \"sk-user-custom\"\n"
                   "model: \"openai/other-model\"\n";
            o.config_path_override = partial.string();
            o.mode = Mode::Uninstall;
            o.force = false;
            auto rp = run_agent_setup(o);
            EXTENSA_ASSERT(rp.ok);
            EXTENSA_ASSERT(rp.message.find("WARNING: preserved non-matching") != std::string::npos);
            EXTENSA_ASSERT(rp.message.find("sk-user-custom") == std::string::npos);
            std::ifstream in(partial);
            std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(body.find("openai-api-base") == std::string::npos);
            EXTENSA_ASSERT(body.find("sk-user-custom") != std::string::npos);
            EXTENSA_ASSERT(body.find("openai/other-model") != std::string::npos);
            EXTENSA_ASSERT(body.find("dark-mode: true") != std::string::npos);
        }

        // Quoted scalar with trailing garbage fails --check and is refused on --apply; valid # comment passes.
        {
            const fs::path qchk = tmp_dir / "aider-quoted.yml";
            std::ofstream(qchk)
                << "openai-api-base: \"http://127.0.0.1:8087/v1\" garbage\n"
                   "openai-api-key: \"local-extensa\"\n"
                   "model: \"openai/qwen4-35b-a3b\"\n";
            o.config_path_override = qchk.string();
            o.mode = Mode::Check;
            EXTENSA_ASSERT(!run_agent_setup(o).configured);
            o.mode = Mode::Apply;
            o.force = true;
            EXTENSA_ASSERT(!run_agent_setup(o).ok);
            o.force = false;

            std::ofstream(qchk)
                << "openai-api-base: 'http://127.0.0.1:8087/v1' # local server\n"
                   "openai-api-key: \"local-extensa\" # token\n"
                   "model: openai/qwen4-35b-a3b # served model\n";
            o.mode = Mode::Check;
            EXTENSA_ASSERT(run_agent_setup(o).configured);
        }

        // Unsupported / malformed YAML documents (root flow, root sequence, multi-doc, duplicate managed key,
        // complex/multiline managed key) are rejected cleanly without modifying the file.
        for (const char* bad_yaml : {
                 "{ openai-api-base: \"http://127.0.0.1:8087/v1\" }\n",
                 "# comment\n---\n{ model: foo }\n",
                 "- item1\n- item2\n",
                 "auto-commits: false\n---\nmodel: foo\n",
                 "model: openai/a\nmodel: openai/b\n",
                 "model: |\n  openai/qwen4-35b-a3b\n",
                 "openai-api-base:\n  - http://127.0.0.1:8087/v1\n",
                 "openai-api-base:\n- http://127.0.0.1:8087/v1\n",
                 "openai-api-key: &anchor local-extensa\n",
                 "  auto-commits: false\n"}) {
            const fs::path bad = tmp_dir / "aider-bad.yml";
            std::ofstream(bad) << bad_yaml;
            SetupOptions ob;
            ob.agent = "aider";
            ob.config_path_override = bad.string();
            ob.mode = Mode::Apply;
            ob.force = true;
            EXTENSA_ASSERT(!run_agent_setup(ob).ok);
            std::ifstream in(bad);
            std::string after((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            EXTENSA_ASSERT(after == bad_yaml);
        }
    }

#ifndef _WIN32
    // 3. Symlinked config (dotfile manager): apply/uninstall replace the link target and keep the link.
    //    A stale temp at the old fixed name (here a symlink to a sentinel) is neither followed nor truncated.
    {
        const fs::path real = tmp_dir / "dotfiles" / "settings.json";
        const fs::path link = tmp_dir / "linked-settings.json";
        const fs::path sentinel = tmp_dir / "sentinel.txt";
        std::error_code ec;
        fs::create_directories(real.parent_path(), ec);
        std::ofstream(real) << "{\"keep_me\": 7}\n";
        std::ofstream(sentinel) << "untouched";
        fs::create_symlink(real, link, ec);
        EXTENSA_ASSERT(!ec);
        const fs::path stale = real.string() + ".extensa-tmp." + std::to_string(extensa::compat::current_pid());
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
        std::error_code ec;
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

    std::printf("[PASS] agent_setup (pi, omp, claude-code, codex, opencode, aider: dry-run/redaction/apply/check/uninstall, "
                "symlinked target, stale temp, pre-rename failure)\n");
}
