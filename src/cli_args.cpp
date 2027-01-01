#include "extensa/cli_args.hpp"

#include "extensa/core/json.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#endif

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string_view>
#include <utility>

namespace extensa {

namespace {

bool parse_u32_cli(std::string_view s, uint32_t& out, uint32_t min_v = 0u, uint32_t max_v = UINT32_MAX) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || v < min_v || v > max_v) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_u64_cli(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

bool parse_i32_cli(std::string_view s, int32_t& out, int32_t min_v = INT32_MIN, int32_t max_v = INT32_MAX) {
    if (s.empty()) return false;
    int64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || v < min_v || v > max_v) return false;
    out = static_cast<int32_t>(v);
    return true;
}

// Strict dotted-quad IPv4 parse (the server binds AF_INET only). Sets first_octet on success.
bool parse_ipv4_cli(std::string_view s, uint32_t& first_octet) {
    uint32_t octets = 0;
    size_t pos = 0;
    while (octets < 4) {
        size_t end = pos;
        while (end < s.size() && s[end] >= '0' && s[end] <= '9') ++end;
        uint32_t v = 0;
        if (end == pos || end - pos > 3 || (end - pos > 1 && s[pos] == '0') || !parse_u32_cli(s.substr(pos, end - pos), v, 0u, 255u)) return false;
        if (octets == 0) first_octet = v;
        ++octets;
        if (octets == 4) return end == s.size();
        if (end >= s.size() || s[end] != '.') return false;
        pos = end + 1;
    }
    return false;
}

// Normalises --host: "localhost" maps to 127.0.0.1 because the IPv4-only bind path does not resolve
// names. Returns false (with err set) for anything that is not an IPv4 literal.
bool normalize_bind_host_cli(std::string& host, bool& loopback, std::string& err) {
    std::string lower = host;
    for (char& ch : lower) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (lower == "localhost") host = "127.0.0.1";
    uint32_t first = 0;
    if (!parse_ipv4_cli(host, first)) {
        err = host.find(':') != std::string::npos
                  ? "invalid --host '" + host + "' (IPv6 is not supported; use 127.0.0.1, 0.0.0.0 or another IPv4 address)"
                  : "invalid --host '" + host + "' (expected an IPv4 address or 'localhost')";
        return false;
    }
    loopback = (first == 127u);
    return true;
}

// Flags that take a value: if one is the last argument, report it as missing instead of unknown.
bool cli_flag_takes_value(std::string_view a) {
    static constexpr std::string_view kValueFlags[] = {
        "--ctx", "--prompt", "--prompt-file", "--prompt-ids-file", "--image", "--out", "--lora", "--lora-scale",
        "--dflash", "--spec-window", "--spec-draft-k", "--expert-profile", "--effort", "--max-tokens", "--temp", "--top-p", "--top-k",
        "--rep-penalty", "--seed", "--host", "--port", "--model-name", "--api-key-file", "--cors-origin",
        "--idle-sleep", "--sse-keepalive-ms", "--vram-headroom", "--ple-cache-mb", "--expert-store", "--expert-store-path",
        "--min-p", "--dense-mode", "--prefix-cache-dir", "--prefix-cache-disk-mib", "--kv-mode", "--json-schema", "--rows-from", "--prefill-stride",
        "--suffix-cache-path", "--suffix-seed-dir", "--dump-last-hidden", "--max-concurrency", "--prefill-chunk",
    };
    for (const auto f : kValueFlags) {
        if (a == f) return true;
    }
    return false;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
// --spec-relaxed takes an optional value: consume the next argument unless it is another flag.
// A leading '-' followed by a digit or '.' is a (negative) number, not a flag, so it is consumed
// and rejected by the parser with a clear message instead of surfacing as "unknown flag: -0.3".
bool spec_relaxed_next_is_value(const char* next) {
    if (next == nullptr) return false;
    if (next[0] != '-') return true;  // includes "", which the caller rejects explicitly
    return (next[1] >= '0' && next[1] <= '9') || next[1] == '.';
}
#endif

bool parse_f32_cli(std::string_view s, float& out) {
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(tmp.c_str(), &end);
    if (errno == ERANGE || end != tmp.c_str() + tmp.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

}  // namespace

ModelArch detect_model_arch(const std::string& model_dir, std::string& raw_type, std::string& err) {
    std::error_code ec;
    const bool params = !std::filesystem::exists(model_dir + "/config.json", ec) && !ec &&
                        std::filesystem::exists(model_dir + "/params.json", ec);
    const auto path = model_dir + (params ? "/params.json" : "/config.json");
    const auto parsed = extensa::json::parse_file(path);
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "failed to parse " + path + ": " + parsed.error;
        return ModelArch::Unknown;
    }
    const auto& root = parsed.value;
    if (params && (root.get("gdp") || root.get("hybrid_layer_pattern") ||
                   root.get("dsa") || root.get("wide_residual"))) {
        raw_type = "mistral5";
        return ModelArch::Mistral5;
    }
    if (const auto* mt = root.get("model_type"); mt && mt->is_string()) {
        raw_type = mt->as_string();
    } else if (const auto* tc = root.get("text_config"); tc && tc->is_object()) {
        if (const auto* tmt = tc->get("model_type"); tmt && tmt->is_string()) {
            raw_type = tmt->as_string();
        }
    }

    if (raw_type == "mistral5" || raw_type == "nemochonk") return ModelArch::Mistral5;
    if (raw_type == "qwen4_moe" || raw_type == "qwen4_moe_text" || raw_type == "qwen3_5_moe") {
        return ModelArch::Qwen4Moe;
    }

    if (const auto* archs = root.get("architectures"); archs && archs->is_array()) {
        for (const auto& a : archs->as_array()) {
            if (!a.is_string()) continue;
            const std::string& s = a.as_string();
            if (s.find("Mistral5") != std::string::npos || s.find("NemoChonk") != std::string::npos)
                return ModelArch::Mistral5;
            if (s.find("Qwen4") != std::string::npos) return ModelArch::Qwen4Moe;
        }
    }

    err = "unrecognized model_type '" + raw_type + "' in " + path;
    return ModelArch::Unknown;
}

std::string compiled_models_list() {
    std::string s;
#ifdef EXTENSA_MODEL_QWEN4_MOE
    if (!s.empty()) s += ",";
    s += "qwen4_moe";
#endif
#ifdef EXTENSA_MODEL_MISTRAL5
    if (!s.empty()) s += ",";
    s += "mistral5";
#endif
    return s.empty() ? "(none)" : s;
}

std::string cli_usage() {
    return std::string("Extensa v") + kExtensaVersion +
           " — 8 GB+ Consumer GPU Inference Engine [models=" + compiled_models_list() + "]\n"
        "Usage:\n"
        "  extensa inspect     <model_dir> [--ctx N] [--kv-mode auto|int8|int4|fp8|bf16]\n"
        "  extensa tokenize    <model_dir> --prompt TEXT [--prompt-file PATH] [--effort LEVEL]\n"
        "  extensa load-test   <model_dir> [--lora <lora_dir>] [--lora-scale F] [--ctx N] [--kv-mode auto|int8|int4|fp8|bf16] [--buffered-ple|--direct-ple]\n"
        "  extensa generate    <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) [--image PATH]...\n"
        "                      [--lora <lora_dir>] [--lora-scale F] [--dflash <dflash_dir>] [--spec-window N] [--spec-relaxed TAU[/H]] [--max-tokens N]\n"
        "                      [--temp F] [--top-p F] [--top-k N] [--rep-penalty F] [--seed N] [--effort LEVEL]\n"
        "                      [--ctx N] [--kv-mode auto|int8|int4|fp8|bf16] [--vram-headroom MiB] [--ple-cache-mb N] [--buffered-ple|--direct-ple] [--raw] [--profile]\n"
        "                      [--prefix-cache-dir PATH] [--prefix-cache-disk-mib N] [--json-object | --json-schema PATH]\n"
        "                      [--expert-profile PATH] [--deterministic-promotions]\n"
        "                      [--suffix-cache-path PATH] [--suffix-seed-dir DIR]\n"
        "  extensa dump-logits <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32\n"
        "                      [--lora <lora_dir>] [--lora-scale F] [--ctx N] [--kv-mode auto|int8|int4|fp8|bf16] [--ple-cache-mb N] [--rows-from R] [--prefill-stride N]\n"
        "  extensa serve       <model_dir> [--lora <lora_dir>] [--lora-scale F] [--lora-hotswap] [--dflash <dflash_dir>] [--spec-window N] [--spec-relaxed TAU[/H]]\n"
        "                      [--host 127.0.0.1] [--port 8087] [--model-name ID] [--api-key-file PATH] [--cors-origin ORIGIN] [--idle-sleep SEC]\n"
        "                      [--lazy-start] [--sse-keepalive-ms N] [--max-concurrency N] [--prefill-chunk N]\n"
        "                      [--temp F] [--top-p F] [--top-k N] [--ctx N] [--kv-mode auto|int8|int4|fp8|bf16] [--vram-headroom MiB] [--ple-cache-mb N] [--effort LEVEL] [--buffered-ple|--direct-ple]\n"
        "                      [--prefix-cache-dir PATH] [--prefix-cache-disk-mib N]\n"
        "                      [--suffix-cache-path PATH] [--suffix-seed-dir DIR]\n"
        "  extensa doctor      Print system diagnostics for bug reports\n"
        "  extensa top         [--url http://127.0.0.1:8087] [--host HOST] [--port PORT] [--api-key-file PATH] [--interval-ms N] [--once]\n"
        "  extensa setup       (--list | <agent> [--dry-run|--apply|--check|--uninstall] [--force] [--url URL] [--model ID] [--provider NAME] [--api-key KEY] [--ctx N] [--config-path PATH])\n"
        "  extensa --help | --version\n"
        "\n"
        "  Mistral 5 supports --dense-mode auto|s2|s3|hybrid|mxfp8|native, --kv-mode fp8|bf16 and --min-p F.\n"
        "  qwen4_moe defaults: --kv-mode auto picks int4 on <= 10 GiB GPUs at --ctx >= 32768 (else int8); serve enables a\n"
        "  2,048 MiB lazy NVMe prefix cache when >= 16 GiB disk is free (--prefix-cache-disk-mib 0 disables); pass --expert-store mmap [--expert-store-path PATH] on 16 GB Linux hosts.\n"
        "  --effort LEVEL: off|none|disabled, minimal, low, medium, high, xhigh|max, or a number in [0, 1]; qwen4_moe folds\n"
        "  minimal->low and medium->high and maps numbers onto those levels.\n"
        "  Warm expert profile (generate/serve, override with --expert-profile): $XDG_CACHE_HOME/extensa/warm-cache/<model>-<hash>.bin\n"
        "  (~/.cache/... without XDG_CACHE_HOME), read fallback <model_dir>/.extensa-warm-cache.bin.\n"
        "  Mistral 5: --mtp | --no-mtp | --spec-draft-k 0..3 (default auto), --lora-partial skips routed experts.\n"
        "  Mistral 5: --dump-last-hidden PATH streams prefill BF16 h_last + token_id + top-32 logits (EXTMTP01).\n"
        "  --lora-allow-unapplied: skip unsupported routed-expert tensors in --lora (default: strict).\n"
        "  --dflash: if the optional drafter fails to load, warn and continue without speculation.\n"
        "  --spec-relaxed (qwen4_moe): bare, 1, on or true = preset 0.5/1.2; 1.0 = tau 1; 0 or off disables.\n"
        "  dump-logits --rows-from R writes decode rows >= R (default 0).\n"
        "  --prefill-stride N instead prefills from scratch at lengths R+N, R+2N, ... and writes each last row.\n"
        "  Prefixes under 96 tokens use chunked decode. Larger ones use GPU prefill when resources permit.\n"
        "  generate --deterministic-promotions (qwen4_moe): drain async expert-cache promotions at fixed boundaries (removes cache-timing races; not bit-exact text across batched GPU reductions); off by default.\n"
        "  serve --sse-keepalive-ms N: SSE keepalive comment period during cold load and streaming prefill (default 15000, 0 disables).\n"
        "  serve --lazy-start: listen (READY) with 0 MiB VRAM and load on the first inference POST; that request pays the\n"
        "  cold load. Load errors return HTTP 503 or an in-stream error after SSE opens. Combine with --idle-sleep.\n"
        "  --host takes an IPv4 address or 'localhost'; serve warns when it binds a non-loopback address without --api-key-file.\n";
}

std::string cli_version() {
    return std::string("extensa ") + kExtensaVersion + " [models=" + compiled_models_list() + "]\n";
}

CliParseResult parse_cli_args(int argc, const char* const* argv) {
    CliParseResult result;
    if (argc >= 2) {
        const std::string_view command(argv[1]);
        if (command == "-h" || command == "--help" || command == "help") {
            result.action = CliAction::Help;
            return result;
        }
        if (command == "-v" || command == "--version" || command == "version") {
            result.action = CliAction::Version;
            return result;
        }
        if (command == "doctor" && argc == 2) {
            result.action = CliAction::Doctor;
            return result;
        }
        if (command == "setup") {
            result.action = CliAction::Setup;
            return result;
        }
        if (command == "top") {
            result.action = CliAction::Top;
            return result;
        }
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "-h" || arg == "--help") {
                result.action = CliAction::Help;
                return result;
            }
        }
    }
    if (argc < 3) {
        result.action = CliAction::Error;
        result.show_usage = true;
        return result;
    }

    auto& opts = result.options;
    opts.cmd = argv[1];
    opts.model_dir = argv[2];
    bool sse_keepalive_set = false;
    bool max_concurrency_set = false;
    bool prefill_chunk_set = false;
    auto fail = [&](std::string message) {
        result.action = CliAction::Error;
        result.error = std::move(message);
        return std::move(result);
    };

    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc && cli_flag_takes_value(a)) {
            return fail("missing value for " + a);
        }
        if (a == "--ctx" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.ctx_tokens, 1u, 1048576u)) {
                return fail("invalid --ctx (expected integer in 1..1048576)");
            }
        } else if (a == "--prompt" && i + 1 < argc) {
            opts.prompt = argv[++i];
        } else if (a == "--prompt-file" && i + 1 < argc) {
            opts.prompt_file = argv[++i];
        } else if (a == "--prompt-ids-file" && i + 1 < argc) {
            opts.prompt_ids_file = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            opts.image_paths.push_back(argv[++i]);
        } else if (a == "--out" && i + 1 < argc) {
            opts.out_path = argv[++i];
        } else if (a == "--lora" && i + 1 < argc) {
            opts.lora_dir = argv[++i];
        } else if (a == "--mtp" || a == "--no-mtp") {
            opts.mtp_depth = a == "--mtp" ? UINT32_MAX : 0u;
        } else if (a == "--spec-draft-k" && i + 1 < argc) {
            uint32_t k;
            if (!parse_u32_cli(argv[++i], k, 0, 3)) {
                return fail("invalid --spec-draft-k (expected 0..3)");
            }
            opts.mtp_depth = k;
        } else if (a == "--lora-allow-unapplied" || a == "--lora-partial") {
            opts.lora_allow_unapplied = true;
        } else if (a == "--lora-scale" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], opts.lora_scale)) {
                return fail("invalid --lora-scale (must be finite)");
            }
        } else if (a == "--dflash" && i + 1 < argc) {
            opts.dflash_dir = argv[++i];
        } else if (a == "--spec-window" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.spec_window, 1u, 64u)) {
                return fail("invalid --spec-window (expected integer in 1..64)");
            }
        } else if (a == "--spec-relaxed") {
#ifdef EXTENSA_MODEL_QWEN4_MOE
            // Bare flag, "1", "on" or "true" select the 0.5/1.2 preset; write "1.0" for tau = 1.
            opts.spec_relaxed_set = true;
            opts.spec_relaxed_tau = 0.5f;
            opts.spec_relaxed_entropy = 1.2f;
            if (i + 1 < argc && spec_relaxed_next_is_value(argv[i + 1])) {
                const char* raw = argv[++i];
                extensa::models::qwen4_moe::SpecRelaxedConfig relaxed{};
                if (raw[0] == '\0' || !extensa::models::qwen4_moe::parse_spec_relaxed_spec(raw, relaxed)) {
                    return fail("invalid --spec-relaxed '" + std::string(raw) + "' (expected TAU or TAU/H, e.g. 0.5/1.2 or 0)");
                }
                opts.spec_relaxed_tau = relaxed.tau;
                opts.spec_relaxed_entropy = relaxed.min_entropy;
            }
#else
            return fail("error: --spec-relaxed is only implemented for qwen4_moe (compiled models: " + compiled_models_list() + ")");
#endif
        } else if (a == "--deterministic-promotions") {
            opts.deterministic_promotions = true;
        } else if (a == "--prefill-stride" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.prefill_stride, 1u)) {
                return fail("invalid --prefill-stride (expected positive integer)");
            }
        } else if (a == "--rows-from" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], opts.rows_from)) {
                return fail("invalid --rows-from (expected unsigned integer row index)");
            }
        } else if (a == "--expert-profile" && i + 1 < argc) {
            opts.expert_profile = argv[++i];
        } else if (a == "--effort" && i + 1 < argc) {
            const char* raw = argv[++i];
            opts.effort = extensa::tokenizer::normalize_reasoning_effort(raw);
            if (opts.effort.empty()) {
                return fail("invalid --effort '" + std::string(raw) + "' (expected off|none|disabled, minimal, low, medium, high, xhigh|max, "
                             "or a number in [0, 1])");
            }
        } else if (a == "--max-tokens" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.max_tokens, 1u, UINT32_MAX)) {
                return fail("invalid --max-tokens (expected positive integer)");
            }
        } else if (a == "--temp" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], opts.temperature) || opts.temperature < 0.0f) {
                return fail("invalid --temp (expected finite number >= 0)");
            }
            opts.temp_set = true;
        } else if (a == "--top-p" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], opts.top_p) || opts.top_p <= 0.0f || opts.top_p > 1.0f) {
                return fail("invalid --top-p (expected finite number in (0, 1])");
            }
        } else if (a == "--top-k" && i + 1 < argc) {
            if (!parse_i32_cli(argv[++i], opts.top_k, 0, INT32_MAX)) {
                return fail("invalid --top-k (expected non-negative integer)");
            }
        } else if (a == "--rep-penalty" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], opts.rep_penalty) || opts.rep_penalty <= 0.0f) {
                return fail("invalid --rep-penalty (expected finite number > 0)");
            }
        } else if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], opts.seed)) {
                return fail("invalid --seed (expected unsigned integer)");
            }
        } else if (a == "--host" && i + 1 < argc) {
            opts.host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            uint32_t p32 = 0;
            if (!parse_u32_cli(argv[++i], p32, 0u, 65535u)) {
                return fail("invalid --port (expected integer in 0..65535)");
            }
            opts.port = static_cast<uint16_t>(p32);
        } else if (a == "--model-name" && i + 1 < argc) {
            opts.model_name = argv[++i];
        } else if (a == "--api-key-file" && i + 1 < argc) {
            opts.api_key_file = argv[++i];
        } else if (a == "--cors-origin" && i + 1 < argc) {
            opts.cors_origin = argv[++i];
        } else if (a == "--lazy-start") {
            opts.lazy_start = true;
        } else if (a == "--idle-sleep" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.idle_sleep_sec, 0u, UINT32_MAX)) {
                return fail("invalid --idle-sleep (expected unsigned integer seconds)");
            }
        } else if (a == "--sse-keepalive-ms" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.sse_keepalive_ms, 0u, 3600000u)) {
                return fail("invalid --sse-keepalive-ms (expected unsigned integer milliseconds 0..3600000, 0 disables)");
            }
            sse_keepalive_set = true;
        } else if (a == "--max-concurrency" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.max_concurrency, 0u, 32u)) {
                return fail("invalid --max-concurrency (expected integer in 0..32, 0 = auto)");
            }
            max_concurrency_set = true;
        } else if (a == "--prefill-chunk" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], opts.prefill_chunk_tokens, 128u, 8192u)) {
                return fail("invalid --prefill-chunk (expected integer in 128..8192)");
            }
            prefill_chunk_set = true;
        } else if (a == "--lora-hotswap") {
            opts.lora_hotswap = true;
        } else if (a == "--vram-headroom" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], opts.vram_headroom_mib)) {
                return fail("invalid --vram-headroom (expected unsigned integer MiB)");
            }
            opts.vram_headroom_explicit = true;
        } else if (a == "--ple-cache-mb" && i + 1 < argc) {
            uint32_t v = 0;
            if (!parse_u32_cli(argv[++i], v, 1u, UINT32_MAX)) {
                return fail("invalid --ple-cache-mb (expected positive integer)");
            }
            opts.ple_cache_mb = std::clamp<uint32_t>(v, 1u, 256u);
        } else if (a == "--expert-store" && i + 1 < argc) {
            opts.expert_store_mode = argv[++i];
        } else if (a == "--expert-store-path" && i + 1 < argc) {
            opts.expert_store_path = argv[++i];
        } else if (a == "--prefix-cache-dir" && i + 1 < argc) {
            opts.prefix_cache_dir = argv[++i];
        } else if (a == "--prefix-cache-disk-mib" && i + 1 < argc) {
            opts.prefix_cache_disk_mib = argv[++i];
        } else if (a == "--suffix-cache-path" && i + 1 < argc) {
            opts.suffix_cache_path = argv[++i];
        } else if (a == "--suffix-seed-dir" && i + 1 < argc) {
            opts.suffix_seed_dir = argv[++i];
        } else if (a == "--dump-last-hidden" && i + 1 < argc) {
            opts.dump_last_hidden = argv[++i];
        } else if (a == "--dense-mode" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode != "auto" && mode != "s2" && mode != "s3" && mode != "hybrid" &&
                mode != "mxfp8" && mode != "native") {
                return fail("invalid --dense-mode '" + mode +
                            "' (expected 'auto', 's2', 's3', 'hybrid', 'mxfp8', or 'native')");
            }
            opts.dense_mode = mode;
        } else if (a == "--min-p" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], opts.min_p) || opts.min_p < 0 || opts.min_p > 1) {
                return fail("invalid --min-p (expected 0..1)");
            }
        } else if (a == "--kv-mode" && i + 1 < argc) {
            const std::string mode = argv[++i];
            opts.fp8_kv = mode == "fp8";
            opts.bf16_kv = mode == "bf16";
            if (mode == "int8" || opts.fp8_kv || opts.bf16_kv) {
                opts.q4_kv = false;
                opts.kv_mode_explicit = true;
            } else if (mode == "int4") {
                opts.q4_kv = true;
                opts.kv_mode_explicit = true;
            } else if (mode == "auto") {
                opts.q4_kv = false;
                opts.kv_mode_explicit = false;
            } else {
                return fail("invalid --kv-mode '" + mode + "' (expected 'auto', 'int8', 'int4', 'fp8', or 'bf16')");
            }
        } else if (a == "--buffered-ple") {
            opts.direct_ple = false;
            opts.ple_mode_explicit = true;
        } else if (a == "--direct-ple") {
            opts.direct_ple = true;
            opts.ple_mode_explicit = true;
        } else if (a == "--raw") {
            opts.raw_prompt = true;
        } else if (a == "--profile") {
            opts.profile = true;
        } else if (a == "--json-object") {
            opts.json_object_mode = true;
        } else if (a == "--json-schema" && i + 1 < argc) {
            opts.json_schema_file = argv[++i];
        } else {
            return fail("unknown flag: " + a);
        }
    }

    if (opts.lora_allow_unapplied && opts.lora_dir.empty()) {
        return fail("error: --lora-allow-unapplied requires --lora <dir>");
    }
    if (opts.deterministic_promotions && opts.cmd != "generate") {
        return fail("error: --deterministic-promotions is only valid for generate");
    }
    if (opts.lazy_start && opts.cmd != "serve") {
        return fail("error: --lazy-start is only valid for serve");
    }
    if (sse_keepalive_set && opts.cmd != "serve") {
        return fail("error: --sse-keepalive-ms is only valid for serve");
    }
    if (max_concurrency_set && opts.cmd != "serve") {
        return fail("error: --max-concurrency is only valid for serve");
    }
    if (prefill_chunk_set && opts.cmd != "serve") {
        return fail("error: --prefill-chunk is only valid for serve");
    }
    if (opts.lora_hotswap && opts.cmd != "serve") {
        return fail("error: --lora-hotswap is only valid for serve");
    }
    if (opts.prefill_stride != 0 && opts.cmd != "dump-logits") {
        return fail("error: --prefill-stride is only valid for dump-logits");
    }
    if (opts.rows_from != 0 && opts.cmd != "dump-logits") {
        return fail("error: --rows-from is only valid for dump-logits");
    }
    if (!opts.dump_last_hidden.empty() && opts.cmd != "generate" && opts.cmd != "dump-logits" &&
        opts.cmd != "serve") {
        return fail("error: --dump-last-hidden is only valid for generate, dump-logits or serve");
    }

    return result;
}

CliDiagnostic validate_cli_command(CliOptions& opts) {
    if (opts.cmd == "serve") {
        bool loopback = false;
        std::string err;
        if (!normalize_bind_host_cli(opts.host, loopback, err)) return {2, std::move(err)};
        if (!loopback && opts.api_key_file.empty()) {
            return {0, "[extensa] WARNING: binding " + opts.host + ":" + std::to_string(opts.port) +
                           " without authentication; anyone who can reach this address can use the API. "
                           "Pass --api-key-file PATH or bind 127.0.0.1."};
        }
    }

    if (opts.cmd == "tokenize") {
        if (opts.prompt.empty()) return {2, "tokenize requires --prompt TEXT or --prompt-file PATH"};
    } else if (opts.cmd != "inspect" && opts.cmd != "load-test" && opts.cmd != "generate" &&
               opts.cmd != "dump-logits" && opts.cmd != "serve") {
        return {2, "unknown command: " + opts.cmd, true};
    }
    return {};
}

const char* validate_cli_model_options(const CliOptions& opts, ModelArch arch) {
    if (opts.mtp_depth && arch != ModelArch::Mistral5) {
        return "MTP options require Mistral 5";
    }
    if (!opts.dump_last_hidden.empty() && arch != ModelArch::Mistral5) {
        return "error: --dump-last-hidden requires Mistral 5";
    }
    if (arch == ModelArch::Qwen4Moe) {
        if (opts.bf16_kv || opts.min_p != 0 || !opts.dense_mode.empty()) {
            return "Mistral 5 option not supported by qwen4_moe";
        }
        if (opts.fp8_kv) return "error: --kv-mode fp8 is not supported by qwen4_moe";
    }
#ifdef EXTENSA_MODEL_MISTRAL5
    if (arch == ModelArch::Mistral5 &&
        ((opts.kv_mode_explicit && !opts.fp8_kv && !opts.bf16_kv) ||
         opts.json_object_mode || !opts.json_schema_file.empty())) {
        return "unsupported Mistral 5 option (fp8 or bf16 KV, no JSON grammar)";
    }
#endif
    return nullptr;
}

}  // namespace extensa
