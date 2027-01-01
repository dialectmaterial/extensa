#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace extensa {

inline constexpr uint32_t kMaxBatchConcurrencyAllVram = 32u;
inline constexpr uint32_t kMaxBatchConcurrencyHybrid = 4u;
inline constexpr uint32_t kDefaultPrefillChunkTokens = 512u;
inline constexpr uint32_t kDefaultGdnFp8MinConcurrency = 16u;
inline constexpr uint32_t kDefaultW4A4BatchMinM = 64u;
// Each extra active FP16 GDN recurrent-state slot (~31.88 MiB) trades 20 cached MoE expert slots on hybrid 8 GB GPUs.
inline constexpr uint32_t kElasticGdnExpertSlotsPerSeq = 20u;
inline constexpr std::array<uint32_t, 7> kBatchGraphBuckets = {2u, 4u, 8u, 12u, 16u, 24u, 32u};

enum class BatchTokenKind : uint8_t {
    Decode = 0,
    PrefillChunk = 1,
};

// Trivially copyable descriptor for one active sequence participating in a ragged step.
struct BatchSlotDesc {
    uint32_t slot_id{0};                  // Engine SequenceSlot index in [0, max_concurrency)
    uint32_t req_id{0};                   // Scheduler request identifier
    uint32_t group_id{0};                 // Shared rollout group ID for n=K / SPEC-RL (0 = standalone)
    int32_t pos{0};                       // Starting token position for this step's tokens
    int32_t rope_delta{0};                // Multimodal RoPE delta (0 for pure text)
    uint32_t token_offset{0};             // Start offset inside RaggedBatchDesc::token_ids
    uint32_t token_count{0};              // 1 for decode, 1..prefill_chunk_cap for prefill chunk
    BatchTokenKind kind{BatchTokenKind::Decode};
    bool compute_logits{true};            // True for decode and final prefill chunk
    bool want_logprobs{false};            // Request is traced: sample + score via extensa::sample_traced_logprobs
    uint8_t pad_[1]{0};
    uint64_t kv_table_handle{0};          // Opaque KV page-table handle (0 = use slot's resident table)
    const int32_t* recent_tokens{nullptr};
    uint32_t recent_tokens_len{0};
    uint32_t pad2_{0};
    const void* grammar_handle{nullptr};  // Opaque const server::JsonGrammarRunner* (nullable)
    const void* sampling_handle{nullptr}; // Opaque const SamplingParams* (nullable)
    void* tool_choice_handle{nullptr};    // Opaque server::ToolChoiceRunner* (nullable)
};
static_assert(std::is_trivially_copyable_v<BatchSlotDesc>, "BatchSlotDesc must remain trivially copyable");

// Packed ragged batch spanning concurrent decode slots and chunked prefill slices.
struct RaggedBatchDesc {
    std::vector<BatchSlotDesc> slots;
    std::vector<int32_t> token_ids;
    uint32_t active_decode_seqs{0};
    uint32_t prefill_chunk_tokens{0};

    uint32_t total_tokens() const noexcept { return static_cast<uint32_t>(token_ids.size()); }
    bool empty() const noexcept { return slots.empty() || token_ids.empty(); }

    // Hard Wave B0 invariant: when exactly one decode sequence is active with zero prefill chunk tokens,
    // engines MUST bypass batch packing and run the untouched single-user C=1 fast path.
    bool is_single_decode_fast_path() const noexcept {
        return slots.size() == 1u && active_decode_seqs == 1u && prefill_chunk_tokens == 0u &&
               slots[0].kind == BatchTokenKind::Decode && slots[0].token_count == 1u;
    }
};

// Output vectors returned parallel to RaggedBatchDesc::slots.
struct BatchStepOutput {
    std::vector<int32_t> sampled_tokens;
    std::vector<float> sampled_logprobs;
    bool want_logprobs{false};
    uint32_t top_logprobs_k{0};
    std::vector<std::vector<std::pair<int32_t, float>>> top_logprobs;
};

// Continuous-batching runtime policy and hardware physics guardrails.
struct BatchPolicy {
    uint32_t max_concurrency{kMaxBatchConcurrencyAllVram};
    uint32_t token_budget{2048u};
    uint32_t prefill_chunk_cap{kDefaultPrefillChunkTokens};
    uint32_t gdn_fp8_min_concurrency{kDefaultGdnFp8MinConcurrency};
    uint32_t w4a4_batch_min_m{kDefaultW4A4BatchMinM};
    bool is_hybrid_gpu{false};

    constexpr uint32_t effective_max_concurrency() const noexcept {
        const uint32_t hw_cap = is_hybrid_gpu ? kMaxBatchConcurrencyHybrid : kMaxBatchConcurrencyAllVram;
        const uint32_t req = (max_concurrency == 0u) ? hw_cap : max_concurrency;
        if (req < 1u) return 1u;
        return req < hw_cap ? req : hw_cap;
    }

    // Neural speculative draft width decays automatically as concurrency rises so drafting never
    // starves batch compute (SPEC-RL cross-slot suffix lookup remains eligible independently).
    static constexpr uint32_t adaptive_draft_width(uint32_t active_c, uint32_t base_width = 8u) noexcept {
        if (active_c <= 1u) return base_width;
        if (active_c <= 4u) return base_width < 4u ? base_width : 4u;
        return 0u;
    }

    // Captured batch CUDA graph bucket selector (0 = eager / single-user fast path).
    static constexpr uint32_t select_graph_bucket(uint32_t active_c) noexcept {
        if (active_c <= 1u || active_c > kMaxBatchConcurrencyAllVram) return 0u;
        for (uint32_t b : kBatchGraphBuckets) {
            if (active_c <= b) return b;
        }
        return 0u;
    }

    // Elastic Tail Pool cost on 8 GB hybrid GPUs: strictly 0 expert slots lost at C <= 1.
    static constexpr uint32_t elastic_expert_slots_cost(uint32_t active_slots) noexcept {
        return active_slots > 1u ? (active_slots - 1u) * kElasticGdnExpertSlotsPerSeq : 0u;
    }
};

// Request/response structs for loopback-only zero-restart LoRA hot-swap (POST /internal/lora/swap).
struct LoraSwapRequest {
    std::string adapter_dir;  // Empty string restores unmerged base weights
    float scale{1.0f};
    bool allow_unapplied{false};
};

struct LoraSwapResult {
    uint32_t swapped_tensors{0};
    uint32_t rank{0};
    float effective_scale{0.0f};
    double elapsed_ms{0.0};
    std::string active_adapter_dir;
};

}  // namespace extensa
