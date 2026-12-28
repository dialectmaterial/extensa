#include "extensa/core/agent_setup.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/server/engine_iface.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "core/cache_paths.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/utsname.h>
#ifdef __GLIBC__
#include <gnu/libc-version.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::server {
// Defined in http_server.cpp: per-engine fused forward + sample decode step for the non-speculative loop
// (ServeEngine has no slot for it). Register after binding an engine; clear before tearing it down.
using DecodeStepFn = bool (*)(void* ctx, int32_t token, const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens, int32_t& out_token, std::string& err,
                              const JsonGrammarRunner* grammar, ToolChoiceRunner* tool_choice);
void set_decode_step_hook(const void* ctx, DecodeStepFn fn);
}  // namespace extensa::server

namespace {

enum class ModelArch : uint8_t {
    Unknown = 0,
    Qwen4Moe = 1,
};

ModelArch detect_model_arch(const std::string& model_dir, std::string& raw_type, std::string& err) {
    const auto parsed = extensa::json::parse_file(model_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "failed to parse " + model_dir + "/config.json: " + parsed.error;
        return ModelArch::Unknown;
    }
    const auto& root = parsed.value;
    if (const auto* mt = root.get("model_type"); mt && mt->is_string()) {
        raw_type = mt->as_string();
    } else if (const auto* tc = root.get("text_config"); tc && tc->is_object()) {
        if (const auto* tmt = tc->get("model_type"); tmt && tmt->is_string()) {
            raw_type = tmt->as_string();
        }
    }

    if (raw_type == "qwen4_moe" || raw_type == "qwen4_moe_text" || raw_type == "qwen3_5_moe") {
        return ModelArch::Qwen4Moe;
    }

    if (const auto* archs = root.get("architectures"); archs && archs->is_array()) {
        for (const auto& a : archs->as_array()) {
            if (!a.is_string()) continue;
            const std::string& s = a.as_string();
            if (s.find("Qwen4") != std::string::npos) return ModelArch::Qwen4Moe;
        }
    }

    err = "unrecognized model_type '" + raw_type + "' in " + model_dir + "/config.json";
    return ModelArch::Unknown;
}

std::string compiled_models_list() {
    std::string s;
#ifdef EXTENSA_MODEL_QWEN4_MOE
    if (!s.empty()) s += ",";
    s += "qwen4_moe";
#endif
    return s.empty() ? "(none)" : s;
}

constexpr const char* kExtensaVersion = "0.9.0";

void print_doctor() {
    std::printf("Extensa %s (git %s)\n", kExtensaVersion, EXTENSA_REVISION);
    std::string driver = "unknown";
    std::string cpu = "unknown";
#ifdef _WIN32
    std::puts("OS: Windows");
    if (const char* name = std::getenv("PROCESSOR_IDENTIFIER")) cpu = name;
    const char* uring = "n/a";
    const char* pcre = "linked";
#else
    struct utsname os{};
    uname(&os);
    const char* glibc = "n/a";
#ifdef __GLIBC__
    glibc = gnu_get_libc_version();
#endif
    std::printf("OS: %s %s %s, glibc %s\n", os.sysname, os.release, os.machine, glibc);
    std::ifstream("/sys/module/nvidia/version") >> driver;
    std::ifstream info("/proc/cpuinfo");
    for (std::string line; std::getline(info, line);) {
        if (line.starts_with("model name") && line.find(": ") != std::string::npos) {
            cpu = line.substr(line.find(": ") + 2);
            break;
        }
    }
    const char* uring = dlsym(RTLD_DEFAULT, "io_uring_queue_init") ? "OK" : "missing";
    const char* pcre = dlsym(RTLD_DEFAULT, "pcre2_compile_8") ? "OK" : "missing";
#endif
    std::printf("CPU: %s (%u threads), %.1f GiB RAM\n", cpu.c_str(), std::thread::hardware_concurrency(),
                extensa::query_host_mem_info().total_bytes / 1073741824.0);
    int runtime = 0;
    std::printf("NVIDIA driver: %s, CUDA runtime ", driver.c_str());
    if (cudaRuntimeGetVersion(&runtime) == cudaSuccess) {
        std::printf("%d.%d\n", runtime / 1000, runtime / 10 % 100);
    } else {
        std::puts("unavailable");
    }
    cudaDeviceProp gpu{};
    const auto status = cudaGetDeviceProperties(&gpu, 0);
    if (status == cudaSuccess) {
        std::printf("GPU 0: %s (sm_%d%d), %zu MiB VRAM\n", gpu.name, gpu.major, gpu.minor,
                    gpu.totalGlobalMem >> 20);
    } else {
        std::printf("GPU 0: %s\n", cudaGetErrorString(status));
    }
    std::printf("Libraries: liburing %s, PCRE2 %s\n", uring, pcre);
}

void print_usage() {
    const std::string mods = compiled_models_list();
    std::printf(
        "Extensa v%s — 8 GB+ Consumer GPU Inference Engine [models=%s]\n"
        "Usage:\n"
        "  extensa inspect     <model_dir> [--ctx N] [--kv-mode auto|int8|int4]\n"
        "  extensa tokenize    <model_dir> --prompt TEXT [--prompt-file PATH] [--effort LEVEL]\n"
        "  extensa load-test   <model_dir> [--lora <lora_dir>] [--lora-scale F] [--ctx N] [--kv-mode auto|int8|int4] [--buffered-ple|--direct-ple]\n"
        "  extensa generate    <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) [--image PATH]...\n"
        "                      [--lora <lora_dir>] [--lora-scale F] [--dflash <dflash_dir>] [--spec-window N] [--spec-relaxed TAU[/H]] [--max-tokens N]\n"
        "                      [--temp F] [--top-p F] [--top-k N] [--rep-penalty F] [--seed N] [--effort LEVEL]\n"
        "                      [--ctx N] [--kv-mode auto|int8|int4] [--vram-headroom MiB] [--ple-cache-mb N] [--buffered-ple|--direct-ple] [--raw] [--profile]\n"
        "                      [--prefix-cache-dir PATH] [--prefix-cache-disk-mib N] [--json-object | --json-schema PATH]\n"
        "                      [--expert-profile PATH] [--deterministic-promotions]\n"
        "  extensa dump-logits <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32\n"
        "                      [--lora <lora_dir>] [--lora-scale F] [--ctx N] [--kv-mode auto|int8|int4] [--ple-cache-mb N] [--rows-from R] [--prefill-stride N]\n"
        "  extensa serve       <model_dir> [--lora <lora_dir>] [--lora-scale F] [--dflash <dflash_dir>] [--spec-window N] [--spec-relaxed TAU[/H]]\n"
        "                      [--host 127.0.0.1] [--port 8087] [--model-name ID] [--api-key-file PATH] [--cors-origin ORIGIN] [--idle-sleep SEC]\n"
        "                      [--lazy-start] [--sse-keepalive-ms N]\n"
        "                      [--temp F] [--top-p F] [--top-k N] [--ctx N] [--kv-mode auto|int8|int4] [--vram-headroom MiB] [--ple-cache-mb N] [--effort LEVEL] [--buffered-ple|--direct-ple]\n"
        "                      [--prefix-cache-dir PATH] [--prefix-cache-disk-mib N]\n"
        "  extensa doctor      Print system diagnostics for bug reports\n"
        "  extensa setup       (--list | <agent> [--dry-run|--apply|--check|--uninstall] [--force] [--url URL] [--model ID] [--provider NAME] [--api-key KEY] [--ctx N] [--config-path PATH])\n"
        "  extensa --help | --version\n"
        "\n"
        "  qwen4_moe defaults: --kv-mode auto picks int4 on <= 10 GiB GPUs at --ctx >= 32768 (else int8); serve enables a\n"
        "  2,048 MiB lazy NVMe prefix cache when >= 16 GiB disk is free (--prefix-cache-disk-mib 0 disables); pass --expert-store mmap on 16 GB Linux hosts.\n"
        "  --effort LEVEL: off|none|disabled, minimal, low, medium, high, xhigh|max, or a number in [0, 1]; qwen4_moe folds\n"
        "  minimal->low and medium->high and maps numbers onto those levels.\n"
        "  Warm expert profile (generate/serve, override with --expert-profile): $XDG_CACHE_HOME/extensa/warm-cache/<model>-<hash>.bin\n"
        "  (~/.cache/... without XDG_CACHE_HOME), read fallback <model_dir>/.extensa-warm-cache.bin.\n"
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
        "  --host takes an IPv4 address or 'localhost'; serve warns when it binds a non-loopback address without --api-key-file.\n",
        kExtensaVersion, mods.c_str());
}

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
        "--dflash", "--spec-window", "--expert-profile", "--effort", "--max-tokens", "--temp", "--top-p", "--top-k",
        "--rep-penalty", "--seed", "--host", "--port", "--model-name", "--api-key-file", "--cors-origin",
        "--idle-sleep", "--sse-keepalive-ms", "--vram-headroom", "--ple-cache-mb", "--expert-store", "--expert-store-path",
        "--prefix-cache-dir", "--prefix-cache-disk-mib", "--kv-mode", "--json-schema", "--rows-from", "--prefill-stride",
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

bool load_api_key_file(const std::string& path, std::vector<std::string>& out_keys, std::string& err) {
    out_keys.clear();
#ifndef _WIN32
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && (st.st_mode & 0077) != 0) {
        std::fprintf(stderr,
                     "[extensa] WARNING: api-key file '%s' has permissions %04o (group/other accessible); "
                     "recommend: chmod 600 %s\n",
                     path.c_str(), static_cast<unsigned>(st.st_mode & 0777), path.c_str());
    }
#endif
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open api-key file: " + path;
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        std::string key = line.substr(start);
        extensa::server::secure_wipe_string(line);
        if (key.empty() || key[0] == '#') {
            extensa::server::secure_wipe_string(key);
            continue;
        }
        out_keys.push_back(std::move(key));
    }
    if (out_keys.empty()) {
        err = "api-key file is empty: " + path;
        return false;
    }
    return true;
}

bool fast_load_env_enabled() {
    if (const char* env = std::getenv("EXTENSA_FAST_LOAD")) {
        return std::atoi(env) != 0;
    }
    return true;
}

bool sleep_retain_env_enabled() {
    if (const char* env = std::getenv("EXTENSA_SLEEP_RETAIN_RAM")) {
        return std::atoi(env) != 0;
    }
    return true;
}

struct AsyncGpuWake {
    std::atomic<bool> done{false};
    bool ok{false};
    extensa::DeviceInfo dev{};
    std::string err;
    std::thread th;

    void start(int device_id = 0) {
        done.store(false, std::memory_order_relaxed);
        ok = false;
        err.clear();
        th = std::thread([this, device_id]() {
            ok = extensa::query_device_info(device_id, dev, err);
            done.store(true, std::memory_order_release);
        });
    }

    bool wait(extensa::DeviceInfo& out_dev, std::string& out_err) {
        if (th.joinable()) th.join();
        if (!ok) {
            out_err = err;
            return false;
        }
        out_dev = dev;
        return extensa::cuda_set_device(dev.device_id, out_err);
    }

    ~AsyncGpuWake() {
        if (th.joinable()) th.join();
    }
};

void prefetch_dflash_async(const std::string& dflash_dir) {
#ifndef _WIN32
    if (dflash_dir.empty()) return;
    const std::string p = dflash_dir + "/model.safetensors";
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
        ::close(fd);
    }
#else
    (void) dflash_dir;
#endif
}

int cmd_tokenize(const std::string& model_dir, const std::string& prompt, const std::string& effort) {
    extensa::tokenizer::TiktokenTokenizer tok;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<extensa::tokenizer::ChatMessage> msgs = {{"user", prompt, ""}};
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = effort;
    const auto ids = tok.encode_chat(msgs, opts);

    std::printf("Loaded %u tokens (qwen4) in %.1f ms. Encoded %zu tokens:\n",
                tok.vocab_size(),
                load_ms, ids.size());
    for (int32_t id : ids) {
        const std::string piece = tok.decode_token(id);
        std::printf("%6d  '", id);
        for (unsigned char c : piece) {
            if (c == '\n') std::printf("\\n");
            else if (c == '\r') std::printf("\\r");
            else if (c == '\t') std::printf("\\t");
            else if (c < 0x20 || c >= 0x7F) std::printf("\\x%02x", c);
            else std::putchar(c);
        }
        std::printf("'\n");
    }
    return 0;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE

int cmd_inspect_qwen4(const std::string& model_dir, uint32_t ctx_tokens, bool q4_kv) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    Qwen4Config cfg;
    if (!load_config(model_dir, cfg, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::string mismatch;
    if (!cfg.matches_a3b_shape(mismatch)) {
        std::fprintf(stderr, "error: shape mismatch: %s\n", mismatch.c_str());
        return 1;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    std::printf("Model directory: %s\n", model_dir.c_str());
    std::printf("Architecture:    %s (%u layers: %u GDN + %u QSA, H=%u, E=%u top-%u, V=%u)\n",
                cfg.model_type.c_str(), cfg.num_hidden_layers,
                Qwen4A3BShape::kNumGdnLayers, Qwen4A3BShape::kNumQsaLayers,
                cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok, cfg.vocab_size);
    std::printf("Safetensors:     %zu shards, %zu tensors, %.2f GiB total\n",
                ar.shards().size(), ar.tensors().size(),
                static_cast<double>(ar.total_tensor_bytes()) / (1024.0 * 1024.0 * 1024.0));
    VisionConfig vcfg;
    std::string verr;
    if (load_vision_config(model_dir, vcfg, verr) && vcfg.has_vision) {
        std::printf("Vision Tower:    ViT depth=%u, H=%u (%u heads), MLP=%u, patch=%ux%ux%u, merge=%u -> %u (on-demand)\n",
                    vcfg.depth, vcfg.hidden_size, vcfg.num_heads, vcfg.intermediate_size,
                    vcfg.temporal_patch_size, vcfg.patch_size, vcfg.patch_size,
                    vcfg.spatial_merge_size, vcfg.out_hidden_size);
    }

    auto plan = compute_memory_plan(cfg, dev, ctx_tokens, /*fp8_dense=*/true, q4_kv);
    print_memory_plan(plan, dev);
    return 0;
}

int cmd_load_test_qwen4(const std::string& model_dir,
                        const std::string& lora_dir,
                        float lora_scale,
                        bool lora_allow_unapplied,
                        uint32_t ctx_tokens,
                        bool q4_kv,
                        bool direct_ple,
                        const extensa::ExpertStoreOptions& expert_store) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    Qwen4Weights w;
    w.expert_store = expert_store;
    w.q4_kv = q4_kv;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    w.lora_allow_unapplied = lora_allow_unapplied;

    const auto t_total0 = std::chrono::steady_clock::now();
    if (fast_load_env_enabled()) {
        AsyncGpuWake gpu_wake;
        gpu_wake.start(0);
        if (!w.preload_host(model_dir, direct_ple, &gpu_wake.done, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        if (!gpu_wake.wait(dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!query_device_info(0, dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }
    const uint64_t free_before = dev.vram_free_bytes;

    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double total_load_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();

    uint64_t free_after = 0, total_after = 0;
    if (!query_vram_usage(free_after, total_after, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::printf("\n=== Extensa Phase 1 Real-Model Load Verified (wall=%.2fs) ===\n", total_load_sec);
    std::printf("  Dense FP8 VRAM:         %.2f / %.2f GiB used (loaded & quantized in %.2fs)\n",
                gib(w.dense_vram.used()), gib(w.dense_vram.capacity()), w.dense_load_sec);
    if (w.lora_loaded) {
        std::printf("  Merged Dense LoRA:      %s (r=%u, alpha=%.4g, scale=%.4g, merged=%u/%u in %.2fs)\n",
                    w.lora_dir.c_str(), w.lora_rank, static_cast<double>(w.lora_alpha),
                    static_cast<double>(w.lora_effective_scale),
                    w.lora_merged_pairs, w.lora_total_pairs, w.lora_merge_sec);
    }
    std::string pin_desc = "pageable-safe";
    if (w.pinned_experts.is_file_backed()) {
        pin_desc = "file-backed (--expert-store mmap)";
    } else if (w.pinned_experts.is_pinned()) {
        pin_desc = "yes";
    } else if (w.pinned_experts.is_partially_pinned()) {
        char pbuf[64];
        std::snprintf(pbuf, sizeof(pbuf), "partial (%.2f/%.2f GiB, %u slabs)",
                      gib(w.pinned_experts.pinned_bytes()), gib(w.pinned_experts.capacity()),
                      w.pinned_experts.pinned_slab_count());
        pin_desc = pbuf;
    }
    std::printf("  Host NVFP4 Experts:     %.2f GiB (10,240 slots packed in %.2fs, pinned=%s, GPU-mapped=%s)\n",
                gib(w.pinned_experts.capacity()), w.experts_load_sec,
                pin_desc.c_str(),
                w.pinned_experts.dev_base() ? "yes" : "no");
    std::printf("  VRAM Expert Cache:      %u / %u slots (%.2f GiB, bulk-DMA verified)\n",
                w.expert_cache_slots, Qwen4A3BShape::kTotalExperts, gib(w.expert_cache_vram.capacity()));
    std::printf("  Live VRAM free:         %.2f GiB -> %.2f GiB (delta %.2f GiB)\n",
                gib(free_before), gib(free_after),
                gib(free_before > free_after ? free_before - free_after : 0));
    std::printf("  PLE io_uring store:     %zu files, %llu rows (%.2f GiB, O_DIRECT=%s, scale=%.6f)\n",
                w.ple.io.file_count(), static_cast<unsigned long long>(w.ple.total_rows),
                gib(w.ple.total_bytes), w.ple.io.direct_io() ? "ON" : "OFF", w.ple.weight_scale);

    constexpr size_t kIters = 100;
    constexpr size_t kHeads = Qwen4A3BShape::kPleNumHeads;
    uint8_t row_buf[kHeads * Qwen4A3BShape::kPleRowDim];
    uint64_t row_ids[kHeads];
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    const auto t_ple0 = std::chrono::steady_clock::now();
    uint64_t checksum = 0;
    for (size_t it = 0; it < kIters; ++it) {
        for (size_t h = 0; h < kHeads; ++h) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            row_ids[h] = (rng * 0x2545F4914F6CDD1Dull) % w.ple.total_rows;
        }
        if (!w.ple.fetch_rows(row_ids, kHeads, row_buf, err)) {
            std::fprintf(stderr, "PLE fetch failed: %s\n", err.c_str());
            return 1;
        }
        checksum += row_buf[0] + row_buf[kHeads * Qwen4A3BShape::kPleRowDim - 1];
    }
    const double ple_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ple0).count() / kIters;
    std::printf("  PLE NVMe benchmark:     %.1f us / token (16 random 128B rows via io_uring, chk=%llu)\n",
                ple_us, static_cast<unsigned long long>(checksum));
    return 0;
}

std::unique_ptr<extensa::models::qwen4_moe::DFlash2Drafter> load_optional_drafter(
        const std::string& dir, extensa::tokenizer::Qwen4Tokenizer& tok) {
    if (dir.empty()) return nullptr;
    auto df = std::make_unique<extensa::models::qwen4_moe::DFlash2Drafter>();
    std::fprintf(stderr, "[extensa] loading DFlash2 drafter from %s...\n", dir.c_str());
    std::string err;
    if (!df->load(dir, err)) {
        std::fprintf(stderr, "[extensa] WARNING: DFlash2 load failed: %s. Continuing without speculation.\n",
                     err.c_str());
        return nullptr;
    }
    df->set_shadow_tokenizer(&tok);
    std::fprintf(stderr, "[extensa] dflash2 ready: %.1f MiB VRAM (block=%u, layers=%u, loaded in %.2fs)\n",
                 static_cast<double>(df->vram_bytes()) / (1024.0 * 1024.0),
                 df->block_size(), df->config().num_hidden_layers, df->load_sec());
    return df;
}

int cmd_generate_qwen4(const std::string& model_dir,
                       const std::string& lora_dir,
                       float lora_scale,
                       bool lora_allow_unapplied,
                       const std::string& dflash_dir,
                       uint32_t spec_window,
                       bool spec_relaxed_set,
                       float spec_relaxed_tau,
                       float spec_relaxed_entropy,
                       const std::string& expert_profile,
                       bool deterministic_promotions,
                       const std::string& prompt,
                       const std::vector<int32_t>& pretokenized_ids,
                       const std::vector<std::string>& image_paths,
                       const std::string& effort,
                       uint32_t ctx_tokens,
                       bool q4_kv,
                       bool kv_mode_explicit,
                       uint32_t max_tokens,
                       float temperature,
                       float top_p,
                       int32_t top_k,
                       float rep_penalty,
                       uint64_t seed,
                       bool direct_ple,
                       bool raw_prompt,
                       bool profile,
                       uint64_t vram_headroom_mib,
                       uint32_t ple_cache_mb,
                       bool json_object_mode,
                       const std::string& json_schema_file,
                       const extensa::ExpertStoreOptions& expert_store,
                       const extensa::DiskPrefixCacheOptions& prefix_cache_opts) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    const bool use_fast_load = fast_load_env_enabled();
    AsyncGpuWake gpu_wake;
    if (use_fast_load) {
        gpu_wake.start(0);
        prefetch_dflash_async(dflash_dir);
    }

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::vector<RgbImage> images;
    images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
        RgbImage im;
        if (!decode_image_file(ip, im, err)) {
            std::fprintf(stderr, "image error (%s): %s\n", ip.c_str(), err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[extensa] loaded image %s (%ux%u RGB)\n", ip.c_str(), im.width, im.height);
        images.push_back(std::move(im));
    }

    std::vector<int32_t> prompt_ids;
    if (!pretokenized_ids.empty()) {
        prompt_ids = pretokenized_ids;
    } else if (raw_prompt) {
        prompt_ids = tok.encode(prompt, /*allow_special=*/true);
    } else {
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = prompt;
        if (!images.empty()) {
            for (size_t i = 0; i < images.size(); ++i) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            }
            if (!prompt.empty()) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Text, prompt});
            }
        }
        std::vector<tokenizer::ChatMessage> msgs;
        msgs.push_back(std::move(um));
        tokenizer::ChatOptions opts;
        opts.reasoning_effort = effort;
        prompt_ids = tok.encode_chat(msgs, opts);
    }
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "error: prompt encoded to 0 tokens\n");
        return 1;
    }

    Qwen4Weights w;
    w.expert_store = expert_store;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    w.lora_allow_unapplied = lora_allow_unapplied;
    if (use_fast_load) {
        if (!w.preload_host(model_dir, direct_ple, &gpu_wake.done, err)) {
            std::fprintf(stderr, "load error: %s\n", err.c_str());
            return 1;
        }
        if (!gpu_wake.wait(dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!query_device_info(0, dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    const auto kv_sel = auto_select_kv_mode(kv_mode_explicit, q4_kv, dev.vram_total_bytes, ctx_tokens);
    q4_kv = kv_sel.q4_kv;
    w.q4_kv = q4_kv;
    if (kv_sel.auto_selected) {
        std::fprintf(stderr,
                     "[extensa] auto-config: kv_mode=int4 (VRAM %.1f GiB <= 10 GiB, ctx=%u >= %u; override with --kv-mode int8)\n",
                     static_cast<double>(dev.vram_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                     ctx_tokens, AutoConfigPolicy::kInt4AutoCtxThreshold);
    }

    auto drafter = load_optional_drafter(dflash_dir, tok);

    std::fprintf(stderr, "[extensa] loading model from %s (ctx=%u, prompt=%zu tok)...\n",
                 model_dir.c_str(), ctx_tokens, prompt_ids.size());
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    // direct_ple is still true here only for --direct-ple, dump-logits, or hosts outside the high-RAM auto policy,
    // so it doubles as the "keep the 64 MiB PLE row cache default" signal for Qwen4Engine::init.
    if (!eng.init(&w, ctx_tokens, err, drafter.get(), vram_headroom_mib, ple_cache_mb, q4_kv,
                  /*direct_ple_explicit=*/direct_ple)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    // Opt-in fixed-order expert-cache promotions for repeatability A/B (dump-logits always enables it).
    eng.set_deterministic_promotions(deterministic_promotions);
    eng.set_spec_window(spec_window);
    if (spec_relaxed_set) {
        eng.set_spec_relaxed(spec_relaxed_tau, spec_relaxed_entropy);
    }
    if (prefix_cache_opts.enabled()) {
        const char* bf16_env = std::getenv("EXTENSA_DENSE_BF16");
        const bool dense_bf16 = (bf16_env != nullptr && std::atoi(bf16_env) != 0);
        const uint32_t dense_pol_bits = dense_packing_fingerprint_bits(dev, dense_bf16);
        const uint64_t model_fp = compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                            drafter ? dflash_dir : "", dense_bf16, dense_pol_bits);
        std::string derr;
        if (!eng.configure_disk_prefix_cache(prefix_cache_opts, model_fp, derr)) {
            std::fprintf(stderr, "[extensa] prefix-cache disk warning: %s\n", derr.c_str());
        }
    }
    const std::string warm_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Read, {}, lora_dir);
    uint32_t warm_loaded = 0;
    const auto t_warm0 = std::chrono::steady_clock::now();
    if (!eng.load_warm_profile(warm_path, err, &warm_loaded)) {
        std::fprintf(stderr, "warm profile warning: %s\n", err.c_str());
        err.clear();
    }
    const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
    std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs) [KV=%s]%s%s\n",
                 w.dense_load_sec, w.experts_load_sec, w.expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                 warm_loaded, warm_sec, eng.q4_kv() ? "INT4" : "INT8", w.lora_loaded ? " [LoRA ON]" : "",
                 eng.has_drafter() ? " [DFlash2 ON]" : "");

    // Batched prefill prompt tokens (with on-demand GPU vision encoding when --image is given)
    eng.reset_stats();
    eng.set_profile(profile);
    const auto t_pf0 = std::chrono::steady_clock::now();
    size_t prefill_tok_count = prompt_ids.size();
    uint32_t prefill_cached_toks = 0;
    if (!images.empty()) {
        std::vector<int32_t> expanded_ids;
        if (!eng.prefill_multimodal_cached(prompt_ids, images, expanded_ids, prefill_cached_toks, err)) {
            std::fprintf(stderr, "multimodal prefill error: %s\n", err.c_str());
            return 1;
        }
        prefill_tok_count = expanded_ids.size();
    } else if (eng.disk_prefix_cache_enabled()) {
        if (!eng.prefill_cached(prompt_ids, prefill_cached_toks, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!eng.forward_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()), /*compute_last_logits=*/true, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
    }
    const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    const auto pf_stats = eng.stats();
    std::fprintf(stderr, "[extensa] prefill: %zu tok in %.2fs (%.1f tok/s, cache hit %.1f%%",
                 prefill_tok_count, pf_sec, prefill_tok_count / std::max(pf_sec, 1e-6),
                 100.0 * pf_stats.expert_cache_hits /
                     std::max<uint64_t>(1, pf_stats.expert_cache_hits + pf_stats.expert_cache_misses));
    if (prefill_cached_toks > 0) {
        std::fprintf(stderr, ", prefix_cached=%u", prefill_cached_toks);
    }
    std::fprintf(stderr, ")\n");

    eng.reset_stats();
    eng.set_profile(profile);
    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.repetition_penalty = rep_penalty;
    sp.seed = seed;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);

    std::unique_ptr<server::JsonGrammarRunner> grammar_runner;
    if (json_object_mode || !json_schema_file.empty()) {
        if (!json_schema_file.empty()) {
            std::ifstream ifs(json_schema_file, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "cannot open --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const auto parsed = json::parse(txt);
            if (!parsed.ok || !parsed.value.is_object()) {
                std::fprintf(stderr, "invalid JSON in --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            server::JsonSchemaGrammar gram;
            if (!server::JsonSchemaGrammar::from_json_schema(parsed.value, gram, err)) {
                std::fprintf(stderr, "invalid JSON schema: %s\n", err.c_str());
                return 1;
            }
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                std::move(gram), &tok, Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        } else {
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                server::JsonSchemaGrammar::make_json_object(), &tok,
                Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        }
        const int32_t think_start_id = tok.special_id("<think>");
        const int32_t think_end_id = tok.special_id("</think>");
        if (!raw_prompt && effort != "off" && think_start_id >= 0 && think_end_id >= 0) {
            grammar_runner->set_activate_after(think_end_id);
        }
    }

    auto emit_tok = [&](int32_t tid) {
        generated.push_back(tid);
        if (grammar_runner) (void) grammar_runner->accept_token(tid);
        const std::string piece = tok.decode_token(tid);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (max_tokens > 0) {
        int32_t cur_tok = -1;
        if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
            std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
            return 1;
        }
        if (cur_tok != Qwen4A3BShape::kEosTokenId && cur_tok != Qwen4A3BShape::kEotTokenId) {
            emit_tok(cur_tok);
            std::vector<int32_t> step_toks;
            while (generated.size() < max_tokens) {
                if (eng.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!eng.speculative_step(cur_tok, rem, sp, generated, step_toks, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\nspeculative decode error: %s\n", err.c_str());
                        return 1;
                    }
                    bool hit_eos = false;
                    for (int32_t t : step_toks) {
                        if (t == Qwen4A3BShape::kEosTokenId || t == Qwen4A3BShape::kEotTokenId) {
                            hit_eos = true;
                            break;
                        }
                        emit_tok(t);
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (hit_eos) break;
                } else {
                    if (!eng.forward_token_and_sample(cur_tok, sp, generated, cur_tok, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\ndecode error: %s\n", err.c_str());
                        return 1;
                    }
                    if (cur_tok == Qwen4A3BShape::kEosTokenId || cur_tok == Qwen4A3BShape::kEotTokenId) {
                        break;
                    }
                    emit_tok(cur_tok);
                }
            }
        }
    }
    std::printf("\n");
    const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const auto ds = eng.stats();
    const double hit_pct = 100.0 * ds.expert_cache_hits /
                           std::max<uint64_t>(1, ds.expert_cache_hits + ds.expert_cache_misses);
    std::fprintf(stderr,
                 "[extensa] decode: %zu tok in %.3fs (%.2f tok/s | cache hit %.1f%% | ple_io %.1fms | miss_cpu %.1fms)",
                 generated.size(), dec_sec, generated.size() / std::max(dec_sec, 1e-6),
                 hit_pct, ds.ple_io_ms, ds.miss_h2d_ms);
    if (ds.spec_rounds > 0) {
        const double mean_tok = 1.0 + static_cast<double>(ds.spec_accepted) / static_cast<double>(ds.spec_rounds);
        const double acc_pct = 100.0 * ds.spec_accepted / std::max<uint64_t>(1, ds.spec_drafted);
        std::fprintf(stderr, " | dflash2=%.2f tok/round (accept %.1f%%, %llu rounds",
                     mean_tok, acc_pct, static_cast<unsigned long long>(ds.spec_rounds));
        if (ds.spec_branch_b_wins > 0) {
            std::fprintf(stderr, ", branch_b=%llu", static_cast<unsigned long long>(ds.spec_branch_b_wins));
        }
        if (ds.grammar_forced_tokens > 0) {
            std::fprintf(stderr, ", gram_forced=%llu", static_cast<unsigned long long>(ds.grammar_forced_tokens));
        }
        std::fprintf(stderr, ")");
    }
    std::fprintf(stderr, "\n");
    if (profile && ds.spec_rounds > 0) {
        const double nr = static_cast<double>(ds.spec_rounds);
        const double dec_hit_pct = 100.0 * ds.decode_expert_hits /
                                   std::max<uint64_t>(1, ds.decode_expert_hits + ds.decode_expert_misses);
        std::fprintf(stderr,
                     "[dflash2 ms/round] draft=%.2f verify=%.2f rollback=%.2f commit=%.2f total=%.2f\n"
                     "[verify  ms/round] hc=%.2f gdn=%.2f qsa=%.2f moe_all=%.2f lm_head=%.2f ple_gpu=%.2f miss_cpu=%.2f decode_hit=%.1f%% pcie_split=%.1f/r inplace=%.1f/r\n",
                     ds.prof_dflash_draft_ms / nr, ds.prof_dflash_verify_ms / nr,
                     ds.prof_dflash_rollback_ms / nr, ds.prof_dflash_commit_ms / nr,
                     (ds.prof_dflash_draft_ms + ds.prof_dflash_verify_ms +
                      ds.prof_dflash_rollback_ms + ds.prof_dflash_commit_ms) / nr,
                     ds.prof_hc_ms / nr, ds.prof_gdn_ms / nr, ds.prof_qsa_ms / nr,
                     ds.prof_moe_gpu_ms / nr, ds.prof_lm_head_ms / nr, ds.prof_ple_gpu_ms / nr,
                     ds.miss_h2d_ms / nr, dec_hit_pct,
                     static_cast<double>(ds.decode_pcie_split_experts) / nr,
                     static_cast<double>(ds.decode_pcie_inplace_promos) / nr);
        double join_bubble = 0.0, join_excess = 0.0, join_arm = 0.0, join_mcompute = 0.0;
        uint64_t join_uhits = 0, join_umiss = 0;
        for (const auto& lj : ds.layer_join) {
            join_bubble += lj.cpu_bubble_ms;
            join_excess += lj.gpu_excess_ms;
            join_arm += lj.cpu_arm_ms;
            join_mcompute += lj.cpu_compute_ms;
            join_uhits += lj.unique_hits;
            join_umiss += lj.unique_misses;
        }
        std::fprintf(stderr,
                     "[joins  ms/round] cpu_bubble=%.2f gpu_excess=%.2f cpu_arm=%.2f cpu_miss=%.2f | unique hits/round=%.1f misses/round=%.1f\n",
                     join_bubble / nr, join_excess / nr, join_arm / nr, join_mcompute / nr,
                     static_cast<double>(join_uhits) / nr, static_cast<double>(join_umiss) / nr);
    } else if (!profile && ds.spec_rounds > 0) {
        const double nr = static_cast<double>(ds.spec_rounds);
        const double dec_hit_pct = 100.0 * ds.decode_expert_hits /
                                   std::max<uint64_t>(1, ds.decode_expert_hits + ds.decode_expert_misses);
        std::fprintf(stderr,
                     "[dflash2-wall ms/round] draft=%.2f target_fwd=%.2f accept=%.2f verify=%.2f rollback=%.2f commit=%.2f total=%.2f miss_cpu=%.2f decode_hit=%.1f%% pcie_split=%.1f/r inplace=%.1f/r accepted=%llu drafted=%llu\n",
                     ds.prof_dflash_draft_ms / nr, ds.wall_target_fwd_ms / nr,
                     ds.wall_accept_ms / nr, ds.prof_dflash_verify_ms / nr,
                     ds.prof_dflash_rollback_ms / nr, ds.prof_dflash_commit_ms / nr,
                     (ds.prof_dflash_draft_ms + ds.prof_dflash_verify_ms +
                      ds.prof_dflash_rollback_ms + ds.prof_dflash_commit_ms) / nr,
                     ds.miss_h2d_ms / nr, dec_hit_pct,
                     static_cast<double>(ds.decode_pcie_split_experts) / nr,
                     static_cast<double>(ds.decode_pcie_inplace_promos) / nr,
                     static_cast<unsigned long long>(ds.spec_accepted),
                     static_cast<unsigned long long>(ds.spec_drafted));
    } else if (profile && ds.tokens_processed > 0) {
        const double nt = static_cast<double>(ds.tokens_processed);
        std::fprintf(stderr,
                     "[profile ms/tok] hc=%.2f gdn=%.2f qsa=%.2f rtr+sh=%.2f miss_dma=%.2f moe_gpu=%.2f lm_head=%.2f ple_gpu=%.2f ple_io=%.2f\n",
                     ds.prof_hc_ms / nt, ds.prof_gdn_ms / nt, ds.prof_qsa_ms / nt,
                     ds.prof_router_shared_ms / nt, ds.prof_miss_dma_ms / nt,
                     ds.prof_moe_gpu_ms / nt, ds.prof_lm_head_ms / nt,
                     ds.prof_ple_gpu_ms / nt, ds.ple_io_ms / nt);
    }
    if (eng.disk_prefix_cache_enabled()) {
        std::string ferr;
        if (!eng.flush_disk_prefix_cache(ferr)) {
            std::fprintf(stderr, "[extensa] prefix-cache flush warning: %s\n", ferr.c_str());
        }
    }
    const auto save_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Write, {}, lora_dir);
    if (!save_path.empty()) {
        std::string serr;
        (void) eng.save_warm_profile(save_path, serr);
    }
    return 0;
}

int cmd_dump_logits_qwen4(const std::string& model_dir,
                          const std::string& lora_dir,
                          float lora_scale,
                          bool lora_allow_unapplied,
                          const std::string& prompt,
                          const std::vector<int32_t>& pretokenized_ids,
                          const std::string& out_path,
                          uint64_t rows_from,
                          uint32_t prefill_stride,
                          uint32_t ctx_tokens,
                          bool q4_kv,
                          bool direct_ple,
                          uint32_t ple_cache_mb,
                          const extensa::ExpertStoreOptions& expert_store) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids = !pretokenized_ids.empty() ? pretokenized_ids : tok.encode(prompt, /*allow_special=*/true);
    if (ids.empty()) {
        std::fprintf(stderr, "error: 0 tokens\n");
        return 1;
    }
    if (rows_from >= ids.size()) {
        std::fprintf(stderr, "error: --rows-from %llu leaves no rows (prompt has %zu tokens)\n",
                     static_cast<unsigned long long>(rows_from), ids.size());
        return 2;
    }
    if (prefill_stride > ids.size() - rows_from) {
        std::fprintf(stderr, "error: --prefill-stride leaves no rows after --rows-from\n");
        return 2;
    }
    if (prefill_stride && ids.size() > UINT32_MAX) {
        std::fprintf(stderr, "error: too many tokens for batched prefill\n");
        return 2;
    }

    Qwen4Weights w;
    w.expert_store = expert_store;
    w.q4_kv = q4_kv;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    w.lora_allow_unapplied = lora_allow_unapplied;
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    if (!eng.init(&w, ctx_tokens, err, nullptr, 64, ple_cache_mb, q4_kv, /*direct_ple_explicit=*/direct_ple)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    eng.set_deterministic_promotions(true);
    // Repeatable fidelity gates: exact routed-MoE sums unless EXTENSA_DETERMINISTIC_PREFILL=0.
    if (const char* e = std::getenv("EXTENSA_DETERMINISTIC_PREFILL"); !e || e[0] == '\0' || std::atoi(e) != 0) {
        eng.set_deterministic_prefill(true);
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "cannot open --out %s\n", out_path.c_str());
        return 1;
    }
    std::vector<float> row;
    uint64_t prefill_gpu_total = 0, prefill_chunk_total = 0, prefill_pure_gpu = 0;
    const size_t steps = prefill_stride ? (ids.size() - rows_from) / prefill_stride : ids.size();
    for (size_t i = 0; i < steps; ++i) {
        if (prefill_stride) {
            // Call the cold path of prefill_cached directly, bypassing RAM and disk prefix lookups.
            const auto count = static_cast<uint32_t>(rows_from + (i + 1) * prefill_stride);
            const uint64_t gpu0 = eng.stats().prefill_gpu_tokens;
            const uint64_t chunk0 = eng.stats().chunk_forward_tokens;
            if (!eng.reset(err) || !eng.forward_batch(ids.data(), count, /*compute_last_logits=*/true, err)) {
                std::fprintf(stderr, "prefill error at length %u: %s\n", count, err.c_str());
                return 1;
            }
            const uint64_t gpu_d = eng.stats().prefill_gpu_tokens - gpu0;
            const uint64_t chunk_d = eng.stats().chunk_forward_tokens - chunk0;
            prefill_gpu_total += gpu_d;
            prefill_chunk_total += chunk_d;
            if (gpu_d == count && chunk_d == 0u) ++prefill_pure_gpu;
        } else if (!eng.forward_token(ids[i], /*compute_logits=*/true, err)) {
            std::fprintf(stderr, "forward_token error at %zu: %s\n", i, err.c_str());
            return 1;
        }
        if (!prefill_stride && i < rows_from) continue;  // the token still ran; only its row is not written
        if (!eng.copy_logits_to_host(row, err)) {
            std::fprintf(stderr, "copy_logits error: %s\n", err.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "write error on --out %s\n", out_path.c_str());
        return 1;
    }
    if (prefill_stride) {
        std::fprintf(stderr, "[extensa] dumped %zu prefill logit rows (%zu floats each, stride=%u, rows_from=%llu) to %s\n",
                     steps, row.size(), prefill_stride, static_cast<unsigned long long>(rows_from), out_path.c_str());
        std::fprintf(stderr, "[extensa] prefill coverage: %llu/%zu probes fully on GPU prefill; tokens gpu=%llu chunked=%llu\n",
                     static_cast<unsigned long long>(prefill_pure_gpu), steps,
                     static_cast<unsigned long long>(prefill_gpu_total), static_cast<unsigned long long>(prefill_chunk_total));
        return 0;
    }
    std::fprintf(stderr, "[extensa] dumped %zu logit rows (%zu floats each, rows %llu..%zu) to %s (slots=%u)\n",
                 ids.size() - static_cast<size_t>(rows_from), row.size(), static_cast<unsigned long long>(rows_from),
                 ids.size() - 1, out_path.c_str(), w.expert_cache_slots);
    return 0;
}

int cmd_serve_qwen4(const std::string& model_dir,
                    const std::string& lora_dir,
                    float lora_scale,
                    bool lora_allow_unapplied,
                    const std::string& dflash_dir,
                    uint32_t spec_window,
                    bool spec_relaxed_set,
                    float spec_relaxed_tau,
                    float spec_relaxed_entropy,
                    const std::string& expert_profile,
                    const std::string& host,
                    uint16_t port,
                    const std::string& model_name,
                    const std::string& api_key_file,
                    const std::string& cors_origin,
                    uint32_t idle_sleep_sec,
                    bool lazy_start,
                    uint32_t sse_keepalive_ms,
                    float default_temp,
                    float default_top_p,
                    int32_t default_top_k,
                    const std::string& effort,
                    uint32_t ctx_tokens,
                    bool q4_kv,
                    bool kv_mode_explicit,
                    bool direct_ple,
                    uint64_t vram_headroom_mib,
                    uint32_t ple_cache_mb,
                    const extensa::ExpertStoreOptions& expert_store,
                    extensa::DiskPrefixCacheOptions prefix_cache_opts,
                    bool prefix_cache_explicit) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    if (!prefix_cache_explicit) {
        const std::string target_dir =
            !prefix_cache_opts.dir.empty() ? prefix_cache_opts.dir : default_prefix_cache_dir();
        uint64_t avail_bytes = 0;
        if (!target_dir.empty() && query_free_disk_bytes_for_path(target_dir, avail_bytes)) {
            const auto disk_sel = auto_select_prefix_cache_disk_mib(
                /*disk_mib_explicit=*/false, /*explicit_disk_mib=*/0ull, /*is_serve_cmd=*/true, avail_bytes);
            if (disk_sel.auto_selected && disk_sel.disk_budget_mib > 0) {
                prefix_cache_opts.dir = target_dir;
                prefix_cache_opts.disk_budget_bytes = disk_sel.disk_budget_mib << 20;
                std::fprintf(stderr,
                             "[extensa] auto-config: prefix_cache_disk=%llu MiB in %s "
                             "(free disk %.1f GiB >= 16 GiB; override with --prefix-cache-disk-mib 0)\n",
                             static_cast<unsigned long long>(disk_sel.disk_budget_mib),
                             prefix_cache_opts.dir.c_str(),
                             static_cast<double>(avail_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    std::string err;
    const bool use_fast_load = fast_load_env_enabled();
    std::unique_ptr<AsyncGpuWake> initial_gpu_wake;
    // --lazy-start: no device query or draft prefetch until the first request (0 MiB VRAM while idle).
    if (server::serve_launch_initial_fast_load(use_fast_load, lazy_start)) {
        initial_gpu_wake = std::make_unique<AsyncGpuWake>();
        initial_gpu_wake->start(0);
        prefetch_dflash_async(dflash_dir);
    }

    std::vector<std::string> api_keys;
    if (!api_key_file.empty()) {
        if (!load_api_key_file(api_key_file, api_keys, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<DFlash2Drafter> drafter;
    std::unique_ptr<Qwen4Weights> weights;
    std::unique_ptr<Qwen4Engine> engine;
    server::ServeEngine facade;

    const char* bf16_env = std::getenv("EXTENSA_DENSE_BF16");
    const bool dense_bf16 = (bf16_env != nullptr && std::atoi(bf16_env) != 0);
    SleepingWeights sleeping;
    uint64_t model_fp = 0;
    const bool retain_ram = idle_sleep_sec && use_fast_load && sleep_retain_env_enabled() &&
                            expert_store.mode != ExpertStoreMode::Mmap;

    bool eff_q4_kv = q4_kv;
    bool kv_auto_resolved = kv_mode_explicit;

    auto load_engine = [&](std::string& werr) -> server::ServeEngine* {
        if (engine) return &facade;
        DeviceInfo dev{};
        auto w = std::make_unique<Qwen4Weights>();
        if (retain_ram || prefix_cache_opts.enabled()) {
            // SleepingWeights guards only host experts/embeddings (dense GPU weights reload on wake),
            // so dense_policy_bits is intentionally omitted here and included in disk_fp below.
            model_fp = compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                 dflash_dir, dense_bf16);
        }
        if (sleeping.present()) {
            w->resumed_host = sleeping.take(*w, model_fp, query_host_mem_available(), cuda_is_healthy());
            if (w->resumed_host) std::fprintf(stderr, "[extensa] reusing host expert arena on wake\n");
        }
        w->expert_store = expert_store;
        w->lora_dir = lora_dir;
        w->lora_scale = lora_scale;
        w->lora_allow_unapplied = lora_allow_unapplied;

        if (use_fast_load) {
            std::unique_ptr<AsyncGpuWake> gpu_wake = std::move(initial_gpu_wake);
            if (!gpu_wake) {
                gpu_wake = std::make_unique<AsyncGpuWake>();
                gpu_wake->start(0);
                prefetch_dflash_async(dflash_dir);
            }
            if (!w->resumed_host && !w->preload_host(model_dir, direct_ple, &gpu_wake->done, werr)) {
                return nullptr;
            }
            if (!gpu_wake->wait(dev, werr)) return nullptr;
        } else {
            if (!query_device_info(0, dev, werr)) return nullptr;
        }

        if (!kv_auto_resolved) {
            const auto kv_sel =
                auto_select_kv_mode(/*kv_mode_explicit=*/false, eff_q4_kv, dev.vram_total_bytes, ctx_tokens);
            eff_q4_kv = kv_sel.q4_kv;
            kv_auto_resolved = true;
            if (kv_sel.auto_selected) {
                std::fprintf(stderr,
                             "[extensa] auto-config: kv_mode=int4 (VRAM %.1f GiB <= 10 GiB, ctx=%u >= %u; override with --kv-mode int8)\n",
                             static_cast<double>(dev.vram_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                             ctx_tokens, AutoConfigPolicy::kInt4AutoCtxThreshold);
            }
        }
        w->q4_kv = eff_q4_kv;

        drafter = load_optional_drafter(dflash_dir, tok);

        std::fprintf(stderr, "[extensa] loading %s for OpenAI server (ctx=%u)...\n", model_dir.c_str(), ctx_tokens);
        if (!w->load(model_dir, dev, ctx_tokens, direct_ple, werr, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
            drafter.reset();
            return nullptr;
        }
        auto eng = std::make_unique<Qwen4Engine>();
        if (!eng->init(w.get(), ctx_tokens, werr, drafter.get(),
                       vram_headroom_mib, ple_cache_mb, eff_q4_kv, /*direct_ple_explicit=*/direct_ple)) {
            eng.reset();  // Engine references weights and drafter, even on partial init.
            w.reset();
            drafter.reset();
            return nullptr;
        }
        eng->set_spec_window(spec_window);
        if (spec_relaxed_set) {
            eng->set_spec_relaxed(spec_relaxed_tau, spec_relaxed_entropy);
        }
        if (prefix_cache_opts.enabled()) {
            const uint32_t dense_pol_bits = dense_packing_fingerprint_bits(dev, dense_bf16);
            const uint64_t disk_fp = compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                               drafter ? dflash_dir : "", dense_bf16, dense_pol_bits);
            std::string derr;
            if (!eng->configure_disk_prefix_cache(prefix_cache_opts, disk_fp, derr)) {
                std::fprintf(stderr, "[extensa] prefix-cache disk warning: %s\n", derr.c_str());
            }
        }
        const std::string warm_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Read, {}, lora_dir);
        uint32_t warm_loaded = 0;
        const auto t_warm0 = std::chrono::steady_clock::now();
        std::string wwarn;
        (void) eng->load_warm_profile(warm_path, wwarn, &warm_loaded);
        const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
        std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs) [KV=%s]%s%s\n",
                     w->dense_load_sec, w->experts_load_sec, w->expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                     warm_loaded, warm_sec, eng->q4_kv() ? "INT4" : "INT8", w->lora_loaded ? " [LoRA ON]" : "",
                     eng->has_drafter() ? " [DFlash2 ON]" : "");
        if (eng->disk_prefix_cache_enabled()) {
            const auto rc = eng->radix_cache_stats();
            std::fprintf(stderr, "[extensa] disk prefix-cache: %u checkpoints (%.1f / %.0f MiB, v3 %s) in %s\n",
                         rc.disk_checkpoints,
                         static_cast<double>(rc.disk_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(rc.disk_budget_bytes) / (1024.0 * 1024.0),
                         prefix_cache_opts.write_mode == DiskPrefixCacheWriteMode::Eager ? "eager" : "lazy",
                         prefix_cache_opts.dir.c_str());
        }
        weights = std::move(w);
        engine = std::move(eng);
        facade = server::bind_serve_engine(engine.get());
        server::set_decode_step_hook(engine.get(),
                                     [](void* p, int32_t token, const SamplingParams& sp,
                                        const std::vector<int32_t>& recent, int32_t& out, std::string& derr,
                                        const server::JsonGrammarRunner* grammar,
                                        server::ToolChoiceRunner* tool_choice) -> bool {
                                         return static_cast<Qwen4Engine*>(p)->forward_token_and_sample(
                                             token, sp, recent, out, derr, grammar, tool_choice);
                                     });
        const auto& store = weights->pinned_experts;
        if (store.capacity()) facade.host_pin_ratio = double(store.pinned_bytes()) / store.capacity();
        facade.validate_image_fn = [](const void*, server::RawImagePayload& img, std::string& derr) -> bool {
            if (img.decoded_width > 0 && img.decoded_height > 0 &&
                img.decoded_rgb.size() == static_cast<size_t>(img.decoded_width) * img.decoded_height * 3u) {
                return true;
            }
            RgbImage decoded;
            if (!decode_image_bytes(img.bytes.data(), img.bytes.size(), decoded, derr)) {
                return false;
            }
            img.decoded_width = decoded.width;
            img.decoded_height = decoded.height;
            img.decoded_rgb = std::move(decoded.pixels);
            img.bytes.clear();
            img.bytes.shrink_to_fit();
            return true;
        };
        facade.prefill_multimodal_raw_fn = [](void* p,
                                              const std::vector<int32_t>& ids,
                                              const std::vector<server::RawImagePayload>& raw_imgs,
                                              std::vector<int32_t>& out_expanded,
                                              uint32_t& out_cached,
                                              std::string& perr,
                                              uint32_t sys_hint,
                                              CancelCheck cancel,
                                              bool* out_cancelled) -> bool {
            std::vector<RgbImage> decoded;
            decoded.reserve(raw_imgs.size());
            for (const auto& r : raw_imgs) {
                RgbImage img;
                if (r.decoded_width > 0 && r.decoded_height > 0 &&
                    r.decoded_rgb.size() == static_cast<size_t>(r.decoded_width) * r.decoded_height * 3u) {
                    img.width = r.decoded_width;
                    img.height = r.decoded_height;
                    img.pixels = r.decoded_rgb;
                } else if (!decode_image_bytes(r.bytes.data(), r.bytes.size(), img, perr)) {
                    return false;
                }
                decoded.push_back(std::move(img));
            }
            return static_cast<Qwen4Engine*>(p)->prefill_multimodal_cached(
                ids, decoded, out_expanded, out_cached, perr, sys_hint, cancel, out_cancelled);
        };
        return &facade;
    };

    bool teardown_pending = false;
    auto reset_context = [&]() -> bool {
        if (cuda_device_reset()) {
            ops::q6_clear_bitplane_registry(/*free_device_mem=*/false);
            ops::reset_sm61_q8_scratch_state(/*free_device_mem=*/false);
            return true;
        }
        sleeping.clear();
        std::fprintf(stderr, "[extensa] CUDA teardown failed; keeping GPU bookkeeping intact and dropping host weights\n");
        return false;
    };
    auto wake_up = [&](std::string& werr) -> server::ServeEngine* {
        // All local owners (including the GPU wake thread) unwind inside load_engine before cleanup.
        return server::serve_wake_attempt(
            load_engine, reset_context,
            [&]() {
                sleeping.clear();
                drafter.reset();
                return reset_context();
            },
            idle_sleep_sec, lazy_start, teardown_pending, werr);
    };

    auto flush_before_teardown = [&]() {
        if (!engine) return;
        if (engine->disk_prefix_cache_enabled()) {
            std::string cerr;
            if (!engine->flush_disk_prefix_cache(cerr)) {
                std::fprintf(stderr, "[extensa] prefix-cache flush warning: %s\n", cerr.c_str());
            }
        }
        const auto save_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Write, {}, lora_dir);
        if (!save_path.empty()) {
            std::string serr;
            (void) engine->save_warm_profile(save_path, serr);
        }
    };
    auto sleep_now = [&]() -> bool {
        if (!engine && !weights && !drafter && !teardown_pending) return true;
        if (engine || weights || drafter) {
            flush_before_teardown();
            std::fprintf(stderr, "[extensa] idle-sleep triggered: releasing VRAM...\n");
            server::set_decode_step_hook(nullptr, nullptr);
            facade = server::ServeEngine{};
            engine.reset();
            drafter.reset();
            std::string sync_err;
            if (retain_ram && weights && cuda_is_healthy() && cuda_sync(sync_err)) {
                sleeping.retain(*weights, model_fp, query_host_mem_available(), cuda_is_healthy());
            }
            weights.reset();
        }
        if (!reset_context()) {
            teardown_pending = true;
            return false;
        }
        teardown_pending = false;
        std::fprintf(stderr, "[extensa] sleeping (0 MiB VRAM); host experts %s.\n",
                     sleeping.present() ? "retained" : "released");
        return true;
    };

    if (lazy_start) {
        std::fprintf(stderr, "[extensa] lazy start: model loads on the first inference request (0 MiB VRAM until then)\n");
    } else if (!wake_up(err)) {
        std::fprintf(stderr, "startup load error: %s\n", err.c_str());
        return 1;
    }

    server::ServerConfig scfg;
    scfg.host = host;
    scfg.port = port;
    scfg.model_id = model_name;
    scfg.default_effort = effort;
    scfg.max_ctx = ctx_tokens;
    scfg.idle_sleep_sec = idle_sleep_sec;
    scfg.sse_keepalive_ms = sse_keepalive_ms;
    scfg.default_temperature = default_temp;
    scfg.default_top_p = default_top_p;
    scfg.default_top_k = default_top_k;
    scfg.api_keys = std::move(api_keys);
    scfg.cors_origin = cors_origin;

    server::ServerHooks hooks;
    hooks.ensure_awake = wake_up;
    hooks.sleep_now = sleep_now;
    hooks.idle_maintenance = [&]() {
        if (sleeping.present()) sleeping.trim(query_host_mem_available(), cuda_is_healthy());
    };
    hooks.is_awake = [&]() { return engine != nullptr; };
    hooks.peek_engine = [&]() -> server::ServeEngine* { return engine ? &facade : nullptr; };

    const int rc = server::run_openai_server(hooks, tok, scfg, err);
    sleeping.clear();
    server::secure_wipe_string(scfg.api_key);
    for (auto& k : scfg.api_keys) server::secure_wipe_string(k);
    scfg.api_keys.clear();
    if (rc != 0 && !err.empty()) {
        std::fprintf(stderr, "server error: %s\n", err.c_str());
    }
    flush_before_teardown();
    server::set_decode_step_hook(nullptr, nullptr);
    facade = server::ServeEngine{};
    engine.reset();
    drafter.reset();
    weights.reset();
    return rc;
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

}  // namespace

int main(int argc, char** argv) {
    (void) extensa::compat::disable_windows_power_throttling();
    if (argc >= 2) {
        const std::string_view a1(argv[1]);
        if (a1 == "-h" || a1 == "--help" || a1 == "help") {
            print_usage();
            return 0;
        }
        if (a1 == "-v" || a1 == "--version" || a1 == "version") {
            std::printf("extensa %s [models=%s]\n", kExtensaVersion, compiled_models_list().c_str());
            return 0;
        }
        if (a1 == "doctor" && argc == 2) {
            print_doctor();
            return 0;
        }
        if (a1 == "setup") {
            return extensa::setup::run_setup_cli(argc, argv);
        }
        for (int i = 2; i < argc; ++i) {
            const std::string_view ai(argv[i]);
            if (ai == "-h" || ai == "--help") {
                print_usage();
                return 0;
            }
        }
    }
    if (argc < 3) {
        print_usage();
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string model_dir = argv[2];
    uint32_t ctx_tokens = 16384;
    uint32_t max_tokens = 128;
    float temperature = 0.0f;
    bool temp_set = false;
    float top_p = 0.95f;
    int32_t top_k = 40;
    float rep_penalty = 1.0f;
    uint64_t seed = 42ull;
    std::string prompt;
    std::string prompt_file;
    std::string prompt_ids_file;
    std::vector<std::string> image_paths;
    std::string out_path;
    std::string lora_dir;
    float lora_scale = 1.0f;
    bool lora_allow_unapplied = false;
    std::string dflash_dir;
    uint32_t spec_window = 8;
    bool spec_relaxed_set = false;
    float spec_relaxed_tau = 0.0f;
    float spec_relaxed_entropy = 1.2f;
    bool deterministic_promotions = false;
    uint64_t rows_from = 0;
    uint32_t prefill_stride = 0;
    std::string expert_profile;
    std::string effort = "low";
    std::string host = "127.0.0.1";
    uint16_t port = 8087;
    std::string model_name;
    std::string api_key_file;
    std::string cors_origin;
    uint32_t idle_sleep_sec = 0;
    bool lazy_start = false;
    uint32_t sse_keepalive_ms = 15000;  // ServerConfig default; 0 disables
    bool sse_keepalive_set = false;
    bool direct_ple = true;
    bool ple_mode_explicit = false;  // --buffered-ple / --direct-ple override the high-RAM auto policy
    bool q4_kv = false;
    bool kv_mode_explicit = false;
    bool raw_prompt = false;
    bool profile = false;
    bool json_object_mode = false;
    std::string json_schema_file;
    uint64_t vram_headroom_mib = 64;
    uint32_t ple_cache_mb = 0;
    std::string expert_store_mode;
    std::string expert_store_path;
    std::string prefix_cache_dir;
    std::string prefix_cache_disk_mib;

    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc && cli_flag_takes_value(a)) {
            std::fprintf(stderr, "missing value for %s\n", a.c_str());
            return 2;
        }
        if (a == "--ctx" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], ctx_tokens, 1u, 1048576u)) {
                std::fprintf(stderr, "invalid --ctx (expected integer in 1..1048576)\n");
                return 2;
            }
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (a == "--prompt-file" && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (a == "--prompt-ids-file" && i + 1 < argc) {
            prompt_ids_file = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            image_paths.push_back(argv[++i]);
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--lora" && i + 1 < argc) {
            lora_dir = argv[++i];
        } else if (a == "--lora-allow-unapplied") {
            lora_allow_unapplied = true;
        } else if (a == "--lora-scale" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], lora_scale)) {
                std::fprintf(stderr, "invalid --lora-scale (must be finite)\n");
                return 2;
            }
        } else if (a == "--dflash" && i + 1 < argc) {
            dflash_dir = argv[++i];
        } else if (a == "--spec-window" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], spec_window, 1u, 64u)) {
                std::fprintf(stderr, "invalid --spec-window (expected integer in 1..64)\n");
                return 2;
            }
        } else if (a == "--spec-relaxed") {
#ifdef EXTENSA_MODEL_QWEN4_MOE
            // Bare flag, "1", "on" or "true" select the 0.5/1.2 preset; write "1.0" for tau = 1.
            spec_relaxed_set = true;
            spec_relaxed_tau = 0.5f;
            spec_relaxed_entropy = 1.2f;
            if (i + 1 < argc && spec_relaxed_next_is_value(argv[i + 1])) {
                const char* raw = argv[++i];
                extensa::models::qwen4_moe::SpecRelaxedConfig parsed{};
                if (raw[0] == '\0' || !extensa::models::qwen4_moe::parse_spec_relaxed_spec(raw, parsed)) {
                    std::fprintf(stderr, "invalid --spec-relaxed '%s' (expected TAU or TAU/H, e.g. 0.5/1.2 or 0)\n", raw);
                    return 2;
                }
                spec_relaxed_tau = parsed.tau;
                spec_relaxed_entropy = parsed.min_entropy;
            }
#else
            std::fprintf(stderr, "error: --spec-relaxed is only implemented for qwen4_moe (compiled models: %s)\n",
                         compiled_models_list().c_str());
            return 2;
#endif
        } else if (a == "--deterministic-promotions") {
            deterministic_promotions = true;
        } else if (a == "--prefill-stride" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], prefill_stride, 1u)) {
                std::fprintf(stderr, "invalid --prefill-stride (expected positive integer)\n");
                return 2;
            }
        } else if (a == "--rows-from" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], rows_from)) {
                std::fprintf(stderr, "invalid --rows-from (expected unsigned integer row index)\n");
                return 2;
            }
        } else if (a == "--expert-profile" && i + 1 < argc) {
            expert_profile = argv[++i];
        } else if (a == "--effort" && i + 1 < argc) {
            const char* raw = argv[++i];
            effort = extensa::tokenizer::normalize_reasoning_effort(raw);
            if (effort.empty()) {
                std::fprintf(stderr,
                             "invalid --effort '%s' (expected off|none|disabled, minimal, low, medium, high, xhigh|max, "
                             "or a number in [0, 1])\n",
                             raw);
                return 2;
            }
        } else if (a == "--max-tokens" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], max_tokens, 1u, UINT32_MAX)) {
                std::fprintf(stderr, "invalid --max-tokens (expected positive integer)\n");
                return 2;
            }
        } else if (a == "--temp" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], temperature) || temperature < 0.0f) {
                std::fprintf(stderr, "invalid --temp (expected finite number >= 0)\n");
                return 2;
            }
            temp_set = true;
        } else if (a == "--top-p" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], top_p) || top_p <= 0.0f || top_p > 1.0f) {
                std::fprintf(stderr, "invalid --top-p (expected finite number in (0, 1])\n");
                return 2;
            }
        } else if (a == "--top-k" && i + 1 < argc) {
            if (!parse_i32_cli(argv[++i], top_k, 0, INT32_MAX)) {
                std::fprintf(stderr, "invalid --top-k (expected non-negative integer)\n");
                return 2;
            }
        } else if (a == "--rep-penalty" && i + 1 < argc) {
            if (!parse_f32_cli(argv[++i], rep_penalty) || rep_penalty <= 0.0f) {
                std::fprintf(stderr, "invalid --rep-penalty (expected finite number > 0)\n");
                return 2;
            }
        } else if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], seed)) {
                std::fprintf(stderr, "invalid --seed (expected unsigned integer)\n");
                return 2;
            }
        } else if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            uint32_t p32 = 0;
            if (!parse_u32_cli(argv[++i], p32, 0u, 65535u)) {
                std::fprintf(stderr, "invalid --port (expected integer in 0..65535)\n");
                return 2;
            }
            port = static_cast<uint16_t>(p32);
        } else if (a == "--model-name" && i + 1 < argc) {
            model_name = argv[++i];
        } else if (a == "--api-key-file" && i + 1 < argc) {
            api_key_file = argv[++i];
        } else if (a == "--cors-origin" && i + 1 < argc) {
            cors_origin = argv[++i];
        } else if (a == "--lazy-start") {
            lazy_start = true;
        } else if (a == "--idle-sleep" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], idle_sleep_sec, 0u, UINT32_MAX)) {
                std::fprintf(stderr, "invalid --idle-sleep (expected unsigned integer seconds)\n");
                return 2;
            }
        } else if (a == "--sse-keepalive-ms" && i + 1 < argc) {
            if (!parse_u32_cli(argv[++i], sse_keepalive_ms, 0u, 3600000u)) {
                std::fprintf(stderr, "invalid --sse-keepalive-ms (expected unsigned integer milliseconds 0..3600000, 0 disables)\n");
                return 2;
            }
            sse_keepalive_set = true;
        } else if (a == "--vram-headroom" && i + 1 < argc) {
            if (!parse_u64_cli(argv[++i], vram_headroom_mib)) {
                std::fprintf(stderr, "invalid --vram-headroom (expected unsigned integer MiB)\n");
                return 2;
            }
        } else if (a == "--ple-cache-mb" && i + 1 < argc) {
            uint32_t v = 0;
            if (!parse_u32_cli(argv[++i], v, 1u, UINT32_MAX)) {
                std::fprintf(stderr, "invalid --ple-cache-mb (expected positive integer)\n");
                return 2;
            }
            ple_cache_mb = std::clamp<uint32_t>(v, 1u, 256u);
        } else if (a == "--expert-store" && i + 1 < argc) {
            expert_store_mode = argv[++i];
        } else if (a == "--expert-store-path" && i + 1 < argc) {
            expert_store_path = argv[++i];
        } else if (a == "--prefix-cache-dir" && i + 1 < argc) {
            prefix_cache_dir = argv[++i];
        } else if (a == "--prefix-cache-disk-mib" && i + 1 < argc) {
            prefix_cache_disk_mib = argv[++i];
        } else if (a == "--kv-mode" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "int8") {
                q4_kv = false;
                kv_mode_explicit = true;
            } else if (mode == "int4") {
                q4_kv = true;
                kv_mode_explicit = true;
            } else if (mode == "auto") {
                q4_kv = false;
                kv_mode_explicit = false;
            } else {
                std::fprintf(stderr, "invalid --kv-mode '%s' (expected 'auto', 'int8', or 'int4')\n", mode.c_str());
                return 2;
            }
        } else if (a == "--buffered-ple") {
            direct_ple = false;
            ple_mode_explicit = true;
        } else if (a == "--direct-ple") {
            direct_ple = true;
            ple_mode_explicit = true;
        } else if (a == "--raw") {
            raw_prompt = true;
        } else if (a == "--profile") {
            profile = true;
        } else if (a == "--json-object") {
            json_object_mode = true;
        } else if (a == "--json-schema" && i + 1 < argc) {
            json_schema_file = argv[++i];
        } else {
            std::fprintf(stderr, "unknown flag: %s\n", a.c_str());
            return 2;
        }
    }

    if (lora_allow_unapplied && lora_dir.empty()) {
        std::fprintf(stderr, "error: --lora-allow-unapplied requires --lora <dir>\n");
        return 2;
    }
    if (deterministic_promotions && cmd != "generate") {
        std::fprintf(stderr, "error: --deterministic-promotions is only valid for generate\n");
        return 2;
    }
    if (lazy_start && cmd != "serve") {
        std::fprintf(stderr, "error: --lazy-start is only valid for serve\n");
        return 2;
    }
    if (sse_keepalive_set && cmd != "serve") {
        std::fprintf(stderr, "error: --sse-keepalive-ms is only valid for serve\n");
        return 2;
    }
    if (prefill_stride != 0 && cmd != "dump-logits") {
        std::fprintf(stderr, "error: --prefill-stride is only valid for dump-logits\n");
        return 2;
    }
    if (rows_from != 0 && cmd != "dump-logits") {
        std::fprintf(stderr, "error: --rows-from is only valid for dump-logits\n");
        return 2;
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-file: %s\n", prompt_file.c_str());
            return 2;
        }
        prompt.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }

    std::vector<int32_t> pretokenized_ids;
    if (!prompt_ids_file.empty()) {
        std::ifstream ifs(prompt_ids_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-ids-file: %s\n", prompt_ids_file.c_str());
            return 2;
        }
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        while (pos < txt.size()) {
            while (pos < txt.size() && (txt[pos] == ',' || txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t')) {
                ++pos;
            }
            if (pos >= txt.size()) break;
            size_t end = pos;
            while (end < txt.size() && txt[end] >= '0' && txt[end] <= '9') ++end;
            if (end == pos) {
                std::fprintf(stderr, "malformed token ID in --prompt-ids-file at byte %zu\n", pos);
                return 2;
            }
            int32_t tid = -1;
            if (!parse_i32_cli(std::string_view(txt).substr(pos, end - pos), tid, 0, INT32_MAX)) {
                std::fprintf(stderr, "invalid/out-of-range token ID in --prompt-ids-file at byte %zu\n", pos);
                return 2;
            }
            pretokenized_ids.push_back(tid);
            pos = end;
        }
    }

#ifndef EXTENSA_MODEL_QWEN4_MOE
    (void) lora_dir;
    (void) lora_scale;
    (void) dflash_dir;
    (void) spec_window;
    (void) spec_relaxed_set;
    (void) spec_relaxed_tau;
    (void) spec_relaxed_entropy;
    (void) deterministic_promotions;
    (void) expert_profile;
    (void) direct_ple;
    (void) ple_mode_explicit;
    (void) q4_kv;
    (void) kv_mode_explicit;
    (void) profile;
    (void) ple_cache_mb;
#endif
    extensa::ExpertStoreOptions expert_store;
    {
        std::string serr;
        if (!extensa::resolve_expert_store_options(expert_store_mode, expert_store_path, expert_store, serr)) {
            std::fprintf(stderr, "%s\n", serr.c_str());
            return 2;
        }
    }
    extensa::DiskPrefixCacheOptions prefix_cache_opts;
    {
        std::string perr;
        if (!extensa::resolve_prefix_cache_options(prefix_cache_dir, prefix_cache_disk_mib, prefix_cache_opts, perr)) {
            std::fprintf(stderr, "%s\n", perr.c_str());
            return 2;
        }
    }
    const char* env_prefix_mib = std::getenv("EXTENSA_PREFIX_CACHE_DISK_MIB");
    const bool prefix_cache_explicit =
        !prefix_cache_disk_mib.empty() || (env_prefix_mib != nullptr && env_prefix_mib[0] != '\0');
#ifndef EXTENSA_MODEL_QWEN4_MOE
    (void) prefix_cache_explicit;
#endif

    if (cmd == "serve") {
        bool loopback = false;
        std::string herr;
        if (!normalize_bind_host_cli(host, loopback, herr)) {
            std::fprintf(stderr, "%s\n", herr.c_str());
            return 2;
        }
        if (!loopback && api_key_file.empty()) {
            std::fprintf(stderr,
                         "[extensa] WARNING: binding %s:%u without authentication; anyone who can reach this address "
                         "can use the API. Pass --api-key-file PATH or bind 127.0.0.1.\n",
                         host.c_str(), static_cast<unsigned>(port));
        }
    }

    if (cmd == "tokenize") {
        if (prompt.empty()) {
            std::fprintf(stderr, "tokenize requires --prompt TEXT or --prompt-file PATH\n");
            return 2;
        }
        return cmd_tokenize(model_dir, prompt, effort);
    }
    if (cmd != "inspect" && cmd != "load-test" && cmd != "generate" &&
        cmd != "dump-logits" && cmd != "serve") {
        std::fprintf(stderr, "unknown command: %s\n", cmd.c_str());
        print_usage();
        return 2;
    }
    std::string raw_type, detect_err;
    const ModelArch arch = detect_model_arch(model_dir, raw_type, detect_err);
    if (arch == ModelArch::Unknown) {
        std::fprintf(stderr, "error: %s\n", detect_err.c_str());
        return 1;
    }

    if (arch == ModelArch::Qwen4Moe) {
#ifdef EXTENSA_MODEL_QWEN4_MOE
        const std::string eff_name = model_name.empty() ? "qwen4-35b-a3b" : model_name;
        // High-RAM auto policy: buffered PLE reads. Never for inspect (no PLE I/O) or dump-logits (KLD gold stays on
        // the deterministic O_DIRECT path with the default row cache).
        if (!ple_mode_explicit && cmd != "inspect" && cmd != "dump-logits" &&
            extensa::models::qwen4_moe::high_ram_ple_host(expert_store.mode == extensa::ExpertStoreMode::Mmap)) {
            direct_ple = false;
            const bool auto_cache = (ple_cache_mb == 0u) && (std::getenv("EXTENSA_PLE_CACHE_MB") == nullptr);
#ifndef _WIN32
            std::fprintf(stderr, "[extensa] PLE: buffered page-cache reads%s (>= 48 GiB RAM auto policy; "
                                 "--direct-ple forces O_DIRECT)\n", auto_cache ? " + 256 MiB row cache" : "");
#else
            std::fprintf(stderr, "[extensa] PLE: buffered page-cache reads%s (>= 48 GiB RAM auto policy; "
                                 "--direct-ple forces unbuffered reads)\n", auto_cache ? " + 256 MiB row cache" : "");
#endif
        }
        if (cmd == "inspect") return cmd_inspect_qwen4(model_dir, ctx_tokens, q4_kv);
        if (cmd == "load-test") return cmd_load_test_qwen4(model_dir, lora_dir, lora_scale, lora_allow_unapplied, ctx_tokens, q4_kv, direct_ple, expert_store);
        if (cmd == "generate") {
            if (prompt.empty() && pretokenized_ids.empty() && image_paths.empty()) {
                std::fprintf(stderr, "generate requires --prompt TEXT, --prompt-file PATH, --prompt-ids-file PATH, or --image PATH\n");
                return 2;
            }
            return cmd_generate_qwen4(model_dir, lora_dir, lora_scale, lora_allow_unapplied, dflash_dir, spec_window,
                                      spec_relaxed_set, spec_relaxed_tau, spec_relaxed_entropy,
                                      expert_profile, deterministic_promotions, prompt,
                                      pretokenized_ids, image_paths, effort, ctx_tokens, q4_kv, kv_mode_explicit,
                                      max_tokens, temperature, top_p, top_k, rep_penalty, seed, direct_ple, raw_prompt,
                                      profile, vram_headroom_mib, ple_cache_mb, json_object_mode, json_schema_file,
                                      expert_store, prefix_cache_opts);
        }
        if (cmd == "dump-logits") {
            if ((prompt.empty() && pretokenized_ids.empty()) || out_path.empty()) {
                std::fprintf(stderr, "dump-logits requires (--prompt|--prompt-file|--prompt-ids-file) and --out FILE.f32\n");
                return 2;
            }
            return cmd_dump_logits_qwen4(model_dir, lora_dir, lora_scale, lora_allow_unapplied, prompt, pretokenized_ids, out_path,
                                         rows_from, prefill_stride, ctx_tokens, q4_kv, direct_ple, ple_cache_mb, expert_store);
        }
        if (cmd == "serve") {
            const float serve_temp = temp_set ? temperature : 0.7f;
            return cmd_serve_qwen4(model_dir, lora_dir, lora_scale, lora_allow_unapplied, dflash_dir, spec_window,
                                   spec_relaxed_set, spec_relaxed_tau, spec_relaxed_entropy,
                                   expert_profile, host, port,
                                   eff_name, api_key_file, cors_origin, idle_sleep_sec, lazy_start, sse_keepalive_ms, serve_temp, top_p, top_k, effort,
                                   ctx_tokens, q4_kv, kv_mode_explicit, direct_ple, vram_headroom_mib, ple_cache_mb,
                                   expert_store, prefix_cache_opts, prefix_cache_explicit);
        }
#else
        std::fprintf(stderr,
                     "error: checkpoint '%s' is model_type='%s' (qwen4_moe), which was not compiled into this binary "
                     "(compiled models: %s). Rebuild with: python3 configure.py --models=qwen4_moe && ninja\n",
                     model_dir.c_str(), raw_type.c_str(), compiled_models_list().c_str());
        return 1;
#endif
    }

    print_usage();
    return 2;
}
