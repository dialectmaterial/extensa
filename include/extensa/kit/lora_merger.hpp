#pragma once

#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/safetensors.hpp"

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace extensa::kit {

struct LoraConfig {
    std::string peft_type;
    std::string base_model_name_or_path;
    std::string peft_version;
    uint32_t r{0};
    float lora_alpha{0.0f};
    bool use_rslora{false};
    std::vector<std::string> target_modules;
    std::map<std::string, uint32_t, std::less<>> rank_pattern;
    std::map<std::string, float, std::less<>> alpha_pattern;
};

struct LoraSlice {
    std::string target_module;   // canonical module name without ".weight"
    uint64_t b_row_offset{0};    // row offset inside lora_B (0 for unfused)
    uint32_t rows{0};            // slice row count
};

struct LoraPair {
    std::string target_weight_name;  // canonical "<module>.weight"
    std::string target_module_name;  // canonical "<module>"
    const TensorInfo* a{nullptr};    // [rank, cols], dtype in {F32, BF16, F16}
    const TensorInfo* b{nullptr};    // [full_b_rows, rank], dtype in {F32, BF16, F16}
    uint64_t b_row_offset{0};
    uint32_t rank{0};
    uint32_t rows{0};
    uint32_t cols{0};
    float alpha{0.0f};
    float scale{0.0f};               // (use_rslora ? alpha / sqrt(r) : alpha / r) * lora_scale
    bool applied{false};
};

struct MergedMxFp8Matrix {
    uint32_t rows{0};
    uint32_t cols{0};
    std::vector<uint8_t> e4m3;
    std::vector<uint8_t> ue8m0;  // one fresh scale per contiguous block of 32 weights
};

// Parse and validate PEFT adapter_config.json object (with fail-fast guards on unsupported variants).
bool parse_lora_config(const json::Value& root, LoraConfig& out, std::string& err);

// Fast in-place GPU merge of a dense BF16 weight matrix W [rows, cols]:
//   W[i, j] = __float2bfloat16_rn(bf16_to_f32(W[i, j]) + scale * sum_{k=0..rank-1} B[b_row_offset + i, k] * A[k, j])
// Supports dtype_A and dtype_B in {DType::F32, DType::BF16, DType::F16}.
bool lora_merge_bf16_inplace(uint16_t* d_W,
                             const void* d_A,
                             DType dtype_A,
                             const void* d_B,
                             DType dtype_B,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t rank,
                             float scale,
                             void* stream,
                             std::string& err,
                             uint64_t b_row_offset = 0);

// In-place CPU merge for host-resident BF16 weights (e.g. embed_tokens.weight or Vulkan lm_head tiles).
bool lora_merge_bf16_cpu_inplace(uint16_t* h_W,
                                 const void* h_A,
                                 DType dtype_A,
                                 const void* h_B,
                                 DType dtype_B,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t rank,
                                 float scale,
                                 std::string& err,
                                 uint64_t b_row_offset = 0);

// Shared fresh-scale requantizers (no checkpoint qscale reuse, zero intermediate BF16 rounding).
bool pack_merged_mxfp8_host(std::span<const float> merged,
                            uint32_t rows,
                            uint32_t cols,
                            std::vector<uint8_t>& e4m3,
                            std::vector<uint8_t>& ue8m0,
                            std::string& err);

bool pack_merged_mxfp8_host(std::span<const float> merged,
                            uint32_t rows,
                            uint32_t cols,
                            MergedMxFp8Matrix& out,
                            std::string& err);

bool pack_merged_q6_host(std::span<const float> merged,
                         uint32_t rows,
                         uint32_t cols,
                         std::vector<uint8_t>& blocks,
                         std::vector<float>& row_scales,
                         std::string& err);

// Default identity policy (Qwen4 and HF-native checkpoints).
struct IdentityLoraPolicy {
    std::string map_target(std::string_view raw_module) const {
        constexpr std::string_view kBasePrefix = "base_model.model.";
        if (raw_module.starts_with(kBasePrefix)) {
            raw_module.remove_prefix(kBasePrefix.size());
        }
        return std::string(raw_module);
    }

    bool is_routed_expert(std::string_view mod) const {
        return mod.ends_with(".mlp.experts") ||
               mod.find(".mlp.experts.") != std::string_view::npos;
    }

    bool strict_reject_routed_experts() const { return false; }

    bool expand_fused(std::string_view module,
                      uint32_t b_rows,
                      std::vector<LoraSlice>& out,
                      std::string& /*err*/) const {
        out.push_back({std::string(module), 0, b_rows});
        return true;
    }
};

// Model-agnostic on-load LoRA merger: zero persistent VRAM or host RAM after close().
class LoraMergerBase {
public:
    LoraMergerBase() = default;
    ~LoraMergerBase() { close(); }

    LoraMergerBase(const LoraMergerBase&) = delete;
    LoraMergerBase& operator=(const LoraMergerBase&) = delete;

    void close();

    bool is_loaded() const noexcept { return loaded_; }
    const std::string& dir() const noexcept { return dir_; }
    const LoraConfig& config() const noexcept { return cfg_; }
    float lora_scale() const noexcept { return lora_scale_; }
    float default_effective_scale() const noexcept;

    size_t pair_count() const noexcept { return pairs_.size(); }
    size_t applied_count() const noexcept { return applied_count_; }
    size_t skipped_expert_tensors() const noexcept { return skipped_experts_; }
    uint64_t max_ab_bytes() const noexcept { return max_ab_bytes_; }
    double merge_sec() const noexcept { return merge_sec_; }

    SafeTensorsArchive& archive() noexcept { return archive_; }
    const std::map<std::string, LoraPair, std::less<>>& pairs() const noexcept { return pairs_; }

    const LoraPair* find(std::string_view canonical_weight_name) const;
    bool was_applied(std::string_view canonical_weight_name) const;
    bool verify_all_applied(std::string& err) const;
    void reset_applied();
    // Hot-swap pre-flight: checks every pair against the [rows, cols] of the weights that can be
    // rewritten and maps both factors, before any in-place write. A pair whose target is not in
    // `shapes` fails, or is skipped (left unapplied) when `allow_missing` is set.
    using BaseShapes = std::map<std::string, std::pair<uint32_t, uint32_t>, std::less<>>;
    bool validate_targets(const BaseShapes& shapes, bool allow_missing, std::string& err);

    // Path A (Host FP32 -> fresh requant, zero intermediate BF16 rounding; e.g. Mistral 5 MXFP8/Q6):
    // Untargeted weights are copied to FP32 and are not marked applied.
    bool merge_to_fp32_host(std::string_view canonical_weight_name,
                            std::span<const uint16_t> base_bf16,
                            uint32_t rows,
                            uint32_t cols,
                            std::vector<float>& out_f32,
                            std::string& err);

    // Uses freshly calculated UE8M0 block-32 scales; fails if weight is not targeted by this adapter.
    bool quantize_merged_mxfp8_host(std::string_view canonical_weight_name,
                                    std::span<const uint16_t> base_bf16,
                                    uint32_t rows,
                                    uint32_t cols,
                                    MergedMxFp8Matrix& out,
                                    std::string& err);

    // Path B (GPU tiled FP32 -> BF16 in-place in transient staging arena; supports b_row_offset != 0).
    // Returns true (no-op) when `canonical_weight_name` is not targeted.
    bool maybe_merge_bf16_gpu(uint16_t* d_W,
                              std::string_view canonical_weight_name,
                              uint32_t rows,
                              uint32_t cols,
                              VramArena& staging,
                              void* stream,
                              std::string& err);

    // Path C (Host BF16 in-place for host-resident embed_tokens; supports b_row_offset != 0).
    // Returns true (no-op) when `canonical_weight_name` is not targeted.
    bool maybe_merge_bf16_host(uint16_t* h_W,
                               std::string_view canonical_weight_name,
                               uint32_t rows,
                               uint32_t cols,
                               std::string& err);

protected:
    using MapFn = std::string (*)(const void*, std::string_view);
    using ExpertFn = bool (*)(const void*, std::string_view);
    using ExpandFn = bool (*)(const void*, std::string_view, uint32_t, std::vector<LoraSlice>&, std::string&);

    bool load_impl(const std::string& lora_dir,
                   float lora_scale,
                   bool allow_partial,
                   bool strict_reject_routed_experts,
                   const void* policy_ctx,
                   MapFn map_fn,
                   ExpertFn expert_fn,
                   ExpandFn expand_fn,
                   std::string& err);

    std::string dir_;
    LoraConfig cfg_;
    float lora_scale_{1.0f};
    SafeTensorsArchive archive_;
    std::map<std::string, LoraPair, std::less<>> pairs_;
    size_t applied_count_{0};
    size_t skipped_experts_{0};
    uint64_t max_ab_bytes_{0};
    double merge_sec_{0.0};
    bool loaded_{false};
};

template <typename Policy = IdentityLoraPolicy>
class LoraMerger : public LoraMergerBase {
public:
    explicit LoraMerger(Policy policy = {}) : policy_(std::move(policy)) {}

    bool load(const std::string& lora_dir,
              float lora_scale,
              std::string& err,
              bool allow_partial = false) {
        return load_impl(
            lora_dir,
            lora_scale,
            allow_partial,
            policy_.strict_reject_routed_experts(),
            &policy_,
            [](const void* p, std::string_view s) { return static_cast<const Policy*>(p)->map_target(s); },
            [](const void* p, std::string_view s) { return static_cast<const Policy*>(p)->is_routed_expert(s); },
            [](const void* p, std::string_view m, uint32_t r, std::vector<LoraSlice>& o, std::string& e) {
                return static_cast<const Policy*>(p)->expand_fused(m, r, o, e);
            },
            err);
    }

    const Policy& policy() const noexcept { return policy_; }
    Policy& policy() noexcept { return policy_; }

protected:
    Policy policy_;
};

}  // namespace extensa::kit
