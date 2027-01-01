#pragma once

#include "extensa/version.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace extensa {

enum class CliAction { Dispatch, Help, Version, Doctor, Setup, Top, Error };
enum class ModelArch : uint8_t { Unknown, Qwen4Moe, Mistral5 };

struct CliOptions {
    std::string cmd;
    std::string model_dir;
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
    std::optional<uint32_t> mtp_depth;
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
    uint32_t max_concurrency = 0;       // serve experimental: 0 = auto (32 all-VRAM / 4 hybrid), 1..32 explicit
    uint32_t prefill_chunk_tokens = 512;  // serve experimental: 128..8192 chunk-boundary prefill yielding
    bool lora_hotswap = false;          // serve experimental: opt-in pinned host base shadow for <15 ms hot-swap
    bool direct_ple = true;
    bool ple_mode_explicit = false;  // --buffered-ple / --direct-ple override the high-RAM auto policy
    bool q4_kv = false;
    bool kv_mode_explicit = false;
    bool fp8_kv = false;
    bool bf16_kv = false;
    float min_p = 0;
    std::string dense_mode;
    bool raw_prompt = false;
    bool profile = false;
    bool json_object_mode = false;
    std::string json_schema_file;
    uint64_t vram_headroom_mib = 64;
    bool vram_headroom_explicit = false;
    uint32_t ple_cache_mb = 0;
    std::string expert_store_mode;
    std::string expert_store_path;
    std::string prefix_cache_dir;
    std::string prefix_cache_disk_mib;
    std::string suffix_cache_path;
    std::string suffix_seed_dir;
    std::string dump_last_hidden;
};

struct CliParseResult {
    CliAction action{CliAction::Dispatch};
    CliOptions options;
    std::string error;
    bool show_usage{false};
};

// Parse argument syntax without reading files, consulting the environment, or printing.
CliParseResult parse_cli_args(int argc, const char* const* argv);

struct CliDiagnostic {
    int exit_code{0};
    std::string message;
    bool show_usage{false};
};

// Call after reading prompt files and resolving runtime options. Normalizes the bind host
// and returns any error or unauthenticated-bind warning.
CliDiagnostic validate_cli_command(CliOptions& opts);
ModelArch detect_model_arch(const std::string& model_dir, std::string& raw_type, std::string& err);
const char* validate_cli_model_options(const CliOptions& opts, ModelArch arch);

std::string compiled_models_list();
std::string cli_usage();
std::string cli_version();

}  // namespace extensa
