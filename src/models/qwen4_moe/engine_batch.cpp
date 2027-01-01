#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/dispatch_counters.hpp"
#include "extensa/core/traced_sampler.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/gemm_blackwell_batched.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/gemv_moe_nvfp4_wide.hpp"
#include "extensa/ops/gemv_q6_batch32.hpp"
#include "extensa/ops/grammar_mask.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::models::qwen4_moe {

namespace {

constexpr uint32_t kBatchMaxWaveTokens = kMaxBatchConcurrencyAllVram;  // 32
constexpr uint32_t kBatchGraphCacheCap = 16u;
constexpr uint32_t kMinHybridExpertSlotsFloor = 64u;
constexpr uint64_t kBatchVramAllocHeadroomBytes = 128ull << 20;
constexpr uint32_t kBatchTopK = 64u;  // GPU top-K tail width (matches sample_next's 64-candidate cap)

inline bool is_not_yet_implemented_err(const std::string& err) {
    return err.find("not yet implemented") != std::string::npos;
}

inline const SamplingParams& slot_sampling(const BatchSlotDesc& sd) {
    static const SamplingParams kDefault{};
    return sd.sampling_handle ? *static_cast<const SamplingParams*>(sd.sampling_handle) : kDefault;
}

inline bool grammar_row_active(const BatchSlotDesc& sd) {
    const auto* gr = static_cast<const server::JsonGrammarRunner*>(sd.grammar_handle);
    const auto* tc = static_cast<const server::ToolChoiceRunner*>(sd.tool_choice_handle);
    return (gr != nullptr && gr->is_active()) || (tc != nullptr && tc->is_active() && tc->is_constraining());
}

// sample_next()'s stochastic candidate width: top_k when set (grammar rows cap it at 64), else 64.
inline uint32_t sampler_eff_k(const SamplingParams& p, uint32_t vocab, bool grammar_cap) {
    if (p.top_k > 0 && static_cast<uint32_t>(p.top_k) < vocab) {
        const uint32_t k = static_cast<uint32_t>(p.top_k);
        return grammar_cap ? std::min<uint32_t>(k, kBatchTopK) : k;
    }
    return kBatchTopK;
}

// Numerically stable exact log-softmax logprob + optional top-K (token_id, logprob) extraction.
void compute_logprobs_host(const float* logits,
                           uint32_t vocab_size,
                           int32_t sampled_tok,
                           bool want_sampled_lp,
                           uint32_t top_k,
                           float& out_sampled_lp,
                           std::vector<std::pair<int32_t, float>>& out_top) {
    double max_l = -std::numeric_limits<double>::infinity();
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const double x = static_cast<double>(logits[v]);
        if (x > max_l) max_l = x;
    }
    double sum_exp = 0.0;
    if (std::isfinite(max_l)) {
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const double x = static_cast<double>(logits[v]);
            if (std::isfinite(x)) sum_exp += std::exp(x - max_l);
        }
    }
    const double lse = (sum_exp > 0.0) ? (max_l + std::log(sum_exp)) : 0.0;
    if (want_sampled_lp) {
        if (sampled_tok >= 0 && static_cast<uint32_t>(sampled_tok) < vocab_size) {
            const double x = static_cast<double>(logits[sampled_tok]);
            out_sampled_lp = std::isfinite(x) ? static_cast<float>(x - lse)
                                              : -std::numeric_limits<float>::infinity();
        } else {
            out_sampled_lp = -std::numeric_limits<float>::infinity();
        }
    }
    out_top.clear();
    if (top_k > 0u) {
        const uint32_t k = std::min<uint32_t>(top_k, vocab_size);
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(vocab_size);
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            cand.emplace_back(logits[v], static_cast<int32_t>(v));
        }
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(), cmp);
        cand.resize(k);
        std::sort(cand.begin(), cand.end(), cmp);
        out_top.reserve(k);
        for (const auto& [val, id] : cand) {
            const float lp = std::isfinite(val) ? static_cast<float>(static_cast<double>(val) - lse)
                                                : -std::numeric_limits<float>::infinity();
            out_top.emplace_back(id, lp);
        }
    }
}

// sample_next()'s tempered top-k / top-p Philox draw over candidates already sorted (value desc, id asc).
int32_t philox_draw_sorted(const std::pair<float, int32_t>* top, uint32_t lim, const SamplingParams& params,
                           int32_t pos_after) {
    thread_local std::vector<float> probs;
    probs.resize(lim);
    const float inv_t = 1.0f / params.temperature;
    const float max_l = top[0].first;
    float sum = 0.0f;
    for (uint32_t i = 0u; i < lim; ++i) {
        probs[i] = std::isfinite(top[i].first) ? std::exp((top[i].first - max_l) * inv_t) : 0.0f;
        sum += probs[i];
    }
    if (!(sum > 0.0f)) return top[0].second;
    for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
    uint32_t cut = lim;
    if (params.top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            cum += probs[i];
            if (cum >= params.top_p) {
                cut = i + 1u;
                break;
            }
        }
    }
    float norm_sum = 0.0f;
    for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
    float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_after), ops::kPhiloxSample) * norm_sum;
    for (uint32_t i = 0u; i < cut; ++i) {
        r -= probs[i];
        if (r <= 0.0f) return top[i].second;
    }
    return top[cut - 1u].second;
}

inline bool cand_better(const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
}

// Host sampling matching Qwen4Engine::sample_next() math (Philox counter at post-step `pos_after`).
// `grammar_masked_on_gpu` means this row's disallowed logits are already -inf (GPU bitmask applied); otherwise
// an active grammar is enforced on the host with is_token_allowed.
int32_t sample_from_logits_host(std::vector<float>& logits,
                                uint32_t vocab_size,
                                const SamplingParams& params,
                                const int32_t* recent_tokens,
                                uint32_t recent_len,
                                int32_t pos_after,
                                const server::JsonGrammarRunner* grammar,
                                server::ToolChoiceRunner* tool_choice,
                                bool grammar_masked_on_gpu) {
    using S = Qwen4A3BShape;
    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    if (grammar_active && grammar->is_complete()) return S::kEosTokenId;
    if (tc_active) {
        const auto forced = tool_choice->forced_draft_tokens(1u);
        if (!forced.empty()) {
            tool_choice->add_forced_tokens_emitted(1u);
            return forced[0];
        }
    }
    if (params.repetition_penalty != 1.0f && recent_tokens != nullptr && recent_len > 0u) {
        const float rp = params.repetition_penalty;
        for (uint32_t i = 0u; i < recent_len; ++i) {
            const int32_t t = recent_tokens[i];
            if (t >= 0 && static_cast<uint32_t>(t) < vocab_size) {
                float& v = logits[static_cast<size_t>(t)];
                if (std::isfinite(v)) v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
        }
    }

    std::vector<std::pair<float, int32_t>> allowed;
    if (grammar_active && grammar_masked_on_gpu) {
        // GPU bitmask already set every disallowed logit to -inf: same candidate set as the host branch below.
        if (params.temperature <= 0.0f) {
            int32_t best_id = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0u; v < vocab_size; ++v) {
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    best_id = static_cast<int32_t>(v);
                }
            }
            return best_id >= 0 ? best_id : grammar->eos_id();  // fully masked row -> EOS, never token 0
        }
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(logits[v])) allowed.emplace_back(logits[v], static_cast<int32_t>(v));
        }
        if (allowed.empty()) return grammar->eos_id();
    } else if (grammar_active) {
        if (params.temperature <= 0.0f) {
            return grammar->select_best_allowed_full_vocab(logits.data(), vocab_size);
        }
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(logits[v]) && grammar->is_token_allowed(grammar->state(), static_cast<int32_t>(v))) {
                allowed.emplace_back(logits[v], static_cast<int32_t>(v));
            }
        }
        if (allowed.empty()) return grammar->select_best_allowed_full_vocab(logits.data(), vocab_size);
    } else if (tc_active) {
        if (params.temperature <= 0.0f) {
            const int32_t tok = tool_choice->select_best_allowed_full_vocab_state(
                tool_choice->state(), logits.data(), vocab_size);
            return tok >= 0 ? tok : S::kEosTokenId;
        }
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (std::isfinite(logits[v]) && tool_choice->is_token_allowed(tool_choice->state(), static_cast<int32_t>(v))) {
                allowed.emplace_back(logits[v], static_cast<int32_t>(v));
            }
        }
        if (allowed.empty()) {
            const int32_t tok = tool_choice->select_best_allowed_full_vocab_state(
                tool_choice->state(), logits.data(), vocab_size);
            return tok >= 0 ? tok : S::kEosTokenId;
        }
    }
    if (grammar_active || tc_active) {
        std::sort(allowed.begin(), allowed.end(), cand_better);
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()),
                                                sampler_eff_k(params, vocab_size, /*grammar_cap=*/true));
        return philox_draw_sorted(allowed.data(), lim, params, pos_after);
    }

    if (params.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best_id = static_cast<int32_t>(v);
            }
        }
        return best_id;
    }

    const uint32_t k = sampler_eff_k(params, vocab_size, /*grammar_cap=*/false);
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(vocab_size);
    for (uint32_t v = 0u; v < vocab_size; ++v) top.emplace_back(logits[v], static_cast<int32_t>(v));
    std::nth_element(top.begin(), top.begin() + k, top.end(), cand_better);
    top.resize(k);
    std::sort(top.begin(), top.end(), cand_better);
    return philox_draw_sorted(top.data(), k, params, pos_after);
}

// One full-logits row, shared by the C=1 logprob path and every C>1 tile so both sample and score identically:
// traced rows (no grammar) use the B1-W2 extensa::sample_traced_logprobs distribution; every other row uses the
// sample_next()-equivalent Philox sampler, with logprobs (when requested) from the post-penalty logits.
int32_t sample_full_row_host(std::vector<float>& row_logits,
                             const BatchSlotDesc& sd,
                             int32_t pos_after,
                             bool traced,
                             bool want_lp,
                             uint32_t top_k,
                             bool grammar_masked_on_gpu,
                             float& out_lp,
                             std::vector<std::pair<int32_t, float>>& out_top,
                             std::vector<int32_t>& ids_scratch,
                             std::vector<double>& mass_scratch,
                             std::vector<std::pair<int32_t, double>>& top_scratch) {
    using S = Qwen4A3BShape;
    const SamplingParams& sp = slot_sampling(sd);
    const auto* gr = static_cast<const server::JsonGrammarRunner*>(sd.grammar_handle);
    auto* tc = static_cast<server::ToolChoiceRunner*>(sd.tool_choice_handle);
    out_lp = 0.0f;
    out_top.clear();
    if (traced && !grammar_row_active(sd)) {
        const auto s = sample_traced_logprobs(row_logits, sp, sd.recent_tokens, sd.recent_tokens_len, -1,
                                              ids_scratch, mass_scratch, top_k, top_k > 0u ? &top_scratch : nullptr);
        out_lp = static_cast<float>(s.second);
        if (top_k > 0u) {
            out_top.reserve(top_scratch.size());
            for (const auto& [id, lp] : top_scratch) out_top.emplace_back(id, static_cast<float>(lp));
        }
        return s.first >= 0 ? s.first : S::kEosTokenId;
    }
    const int32_t tok = sample_from_logits_host(row_logits, S::kVocabSize, sp, sd.recent_tokens,
                                                sd.recent_tokens_len, pos_after, gr, tc, grammar_masked_on_gpu);
    if (want_lp || top_k > 0u) {
        compute_logprobs_host(row_logits.data(), S::kVocabSize, tok, want_lp, top_k, out_lp, out_top);
    }
    return tok;
}

uint64_t fnv1a_bytes(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

// =================================================================================================
// Lazy Multi-Slot Continuous-Batching State (allocated strictly on demand -> 0 extra bytes at C=1!)
// =================================================================================================
struct Qwen4Engine::BatchRuntimeState {
    using S = Qwen4A3BShape;

    enum class ProbeState : uint8_t { Unknown = 0, Available = 1, Unavailable = 2 };

    // Batch-owned refcounted KV page. Slot 0's seq_.kv_pages stay exclusively owned by the C=1 pager; forks of
    // slot 0 copy its live pages ONCE into these, so the pager may spill/recycle slot-0 pages at any time.
    // The KV buffer and its optional VRAM indexer pool are refcounted together.
    struct BatchKvPage {
        uint8_t* dev_ptr{nullptr};      // device-visible KV page (VRAM, or mapped pinned host RAM)
        void* host_ptr{nullptr};        // non-null when backed by mapped pinned host RAM
        bool in_vram{false};
        uint8_t* idx_vram_ptr{nullptr}; // compact VRAM pooled-indexer page for host pages (nullptr = embedded)
        std::unique_ptr<VramArena> vram_owner;
        std::unique_ptr<VramArena> idx_owner;
        uint32_t refcount{0};
    };

    struct ExtraSlot {
        bool in_use{false};
        bool state_allocated{false};
        bool elastic_borrowed{false};
        bool gdn_is_fp8{false};
        uint32_t shared_prefix_pages{0};
        int32_t pos{0};
        int32_t rope_delta{0};
        int32_t prev_tok1{-1};
        int32_t prev_tok2{-1};
        std::vector<int32_t> history_tokens;

        VramArena state_arena;     // Full recurrent state on all-VRAM, or small_state on hybrid SC6
        VramArena fp8_gdn_arena;   // Optional LeapQuant FP8 GDN state
        VramArena kv_ptrs_arena;   // Device page pointer tables (d_kv_page_ptrs + d_idx_page_ptrs)
        void* h_kv_ptrs_pinned{nullptr};
        uint64_t kv_tbl_bytes{0};
        uint8_t* d_state_base{nullptr};
        uint8_t* d_small_state_base{nullptr};
        std::array<void*, S::kNumGdnLayers> d_gdn_state{};
        std::array<uint8_t*, S::kNumGdnLayers> d_gdn_fp8_state{};
        std::array<float*, S::kNumGdnLayers> d_gdn_fp8_scales{};
        std::array<float*, S::kNumGdnLayers> d_gdn_conv_hist{};
        float* d_ple_hist{nullptr};
        std::array<float*, S::kNumQsaLayers> d_idx_tail{};

        uint32_t allocated_kv_pages{0};
        uint8_t** d_kv_page_ptrs{nullptr};
        uint8_t** h_kv_page_ptrs{nullptr};
        uint8_t** d_idx_page_ptrs{nullptr};
        uint8_t** h_idx_page_ptrs{nullptr};
        std::vector<uint8_t*> kv_page_ptrs;   // BatchKvPage handles (dev_ptr keys)
    };

    // Device-indirect parameter block copied in ONE async H2D before every ragged step / graph replay.
    // Every per-slot pointer a kernel touches lives here, so one captured graph serves any slot combination.
    struct alignas(256) DeviceStepDescriptors {
        void* gdn_state_ptrs[S::kNumGdnLayers][kBatchMaxWaveTokens];
        float* gdn_scale_ptrs[S::kNumGdnLayers][kBatchMaxWaveTokens];
        float* gdn_conv_ptrs[S::kNumGdnLayers][kBatchMaxWaveTokens];
        float* ple_hist_ptrs[kBatchMaxWaveTokens];
        uint32_t slot_tok_off[kBatchMaxWaveTokens];
        uint32_t slot_tok_cnt[kBatchMaxWaveTokens];
        int32_t slot_pos[kBatchMaxWaveTokens];
        int32_t slot_rope_delta[kBatchMaxWaveTokens];
        int32_t tok_pos[kBatchMaxWaveTokens];
        int32_t tok_rope_delta[kBatchMaxWaveTokens];
        uint32_t tok_shared_blocks[kBatchMaxWaveTokens];
        float* qsa_slot_idx_tail_ptrs[S::kNumQsaLayers][kBatchMaxWaveTokens];
        kernels::QsaKvView qsa_slot_kv_views[S::kNumQsaLayers][kBatchMaxWaveTokens];
        kernels::QsaKvView qsa_tok_kv_views[S::kNumQsaLayers][kBatchMaxWaveTokens];
    };

    // Bucketed graph key: nothing slot-specific (slot ids, active count, PLE history, state or KV pointers are
    // all read through DeviceStepDescriptors), so any <= bucket combination replays the same graph.
    struct BatchGraphKey {
        uint32_t bucket{0};
        uint32_t scores_stride{0};
        uint8_t tail_mode{0};  // 0 = 40L + final norm, 1 = + lm_head top-64, 2 = + lm_head argmax
        bool q4_kv{false};
        bool gdn_fp8{false};
        bool use_w4a4{false};
        bool any_sparse{false};
        bool pdl_active{false};
        const void* idx_scores_ptr{nullptr};
        const void* stream{nullptr};

        bool operator==(const BatchGraphKey& o) const {
            return bucket == o.bucket && scores_stride == o.scores_stride && tail_mode == o.tail_mode &&
                   q4_kv == o.q4_kv && gdn_fp8 == o.gdn_fp8 && use_w4a4 == o.use_w4a4 &&
                   any_sparse == o.any_sparse && pdl_active == o.pdl_active &&
                   idx_scores_ptr == o.idx_scores_ptr && stream == o.stream;
        }
    };

    struct BatchGraphEntry {
        BatchGraphKey key{};
        void* exec{nullptr};
        uint64_t lru_tick{0};
        bool capture_failed{false};  // never retried until the next invalidation
    };

    bool slot0_in_use{false};
    bool slot0_gdn_is_fp8{false};
    VramArena slot0_fp8_gdn_arena;
    std::array<uint8_t*, S::kNumGdnLayers> slot0_d_gdn_fp8_state{};
    std::array<float*, S::kNumGdnLayers> slot0_d_gdn_fp8_scales{};
    bool gdn_fp8_mode{false};  // hysteresis state: on at >= 16 active slots, off at <= 8

    std::deque<ExtraSlot> extra_slots;  // index i corresponds to slot_id = i + 1
    uint32_t elastic_borrowed_count{0};
    uint32_t elastic_borrow_top{0};     // active_expert_slots_ just before the first borrow

    // Refcounted batch KV page pool
    std::unordered_map<uint8_t*, BatchKvPage> pages;
    std::vector<std::unique_ptr<VramArena>> free_vram_kv_pages;
    std::vector<std::pair<void*, uint8_t*>> free_host_kv_pages;
    std::vector<std::unique_ptr<VramArena>> free_idx_vram_pages;

    // Lazy activation & descriptor workspace (allocated on first multi-slot batch_step)
    bool ws_ready{false};
    VramArena ws_vram;
    VramArena logits_vram;
    uint32_t logits_cap_rows{0};
    VramArena idx_scores_vram;
    uint32_t idx_scores_cap_blocks{0};
    VramArena w4a4_vram;
    VramArena grammar_vram;
    uint32_t grammar_cap_rows{0};
    VramArena topk_vram;
    void* h_pinned{nullptr};

    // Device activation pointers inside ws_vram
    uint16_t* d_x_f16{nullptr};
    uint16_t* d_emb_bf16{nullptr};
    uint8_t* d_ple_fp8{nullptr};
    float* d_R{nullptr};
    float* d_xn{nullptr};
    float* d_hc_lo{nullptr};
    float* d_hc_gate{nullptr};
    float* d_hc_inject{nullptr};
    float* d_mixed{nullptr};
    float* d_block_out{nullptr};
    float* d_tmp8192{nullptr};
    float* d_tmp4096{nullptr};
    float* d_tmp2048{nullptr};
    float* d_tmp512{nullptr};
    float* d_tmp512_b{nullptr};
    float* d_tmp512_c{nullptr};
    float* d_small_a{nullptr};
    float* d_small_b{nullptr};
    float* d_moe_inter{nullptr};
    int32_t* d_router_ids{nullptr};
    float* d_router_weights{nullptr};
    const uint8_t** d_g_unique_slots{nullptr};
    uint32_t* d_g_unique_off{nullptr};
    uint32_t* d_g_unique_cnt{nullptr};
    uint32_t* d_g_pair_tok{nullptr};
    float* d_g_pair_w{nullptr};
    uint32_t* d_num_unique_hits{nullptr};
    int32_t* d_idx_cells{nullptr};
    int32_t* d_argmax_ids{nullptr};
    uint8_t* d_lm_scratch{nullptr};
    DeviceStepDescriptors* d_desc{nullptr};

    // GPU top-64 tail (lazy; only stochastic no-logprob rollouts use it)
    uint8_t* d_topk_scratch{nullptr};
    int32_t* d_topk_ids{nullptr};
    float* d_topk_vals{nullptr};

    // Pinned host pointers inside h_pinned
    uint16_t* h_emb{nullptr};
    uint8_t* h_ple_fp8{nullptr};
    int32_t* h_argmax_ids{nullptr};
    int32_t* h_router_ids{nullptr};
    float* h_router_weights{nullptr};
    float* h_mixed{nullptr};
    float* h_cpu_out{nullptr};
    const uint8_t** h_g_unique_slots{nullptr};
    uint32_t* h_g_unique_off{nullptr};
    uint32_t* h_g_unique_cnt{nullptr};
    uint32_t* h_g_pair_tok{nullptr};
    float* h_g_pair_w{nullptr};
    int32_t* h_topk_ids{nullptr};
    float* h_topk_vals{nullptr};
    DeviceStepDescriptors* h_desc{nullptr};

    // Optional device logits / idx_scores / grammar pointers
    float* d_logits{nullptr};
    float* d_idx_scores{nullptr};
    uint32_t* d_grammar_masks{nullptr};
    const uint32_t** d_grammar_ptrs{nullptr};
    std::vector<uint32_t> h_grammar_masks;
    std::vector<const uint32_t*> h_grammar_ptrs;
    std::vector<float> h_logits_tile;
    std::vector<float> h_row_logits;
    std::vector<int32_t> ids_scratch;
    std::vector<double> mass_scratch;
    std::vector<std::pair<int32_t, double>> top_scratch;

    // Capability probes (cached once; zero overhead on steady state)
    ProbeState ragged_gdn_probe{ProbeState::Unknown};
    ProbeState fp8_gdn_probe{ProbeState::Unknown};
    ProbeState grammar_gpu_probe{ProbeState::Unknown};

    // Bucketed CUDA graph cache (C in {2, 4, 8, 12, 16, 24, 32})
    std::vector<BatchGraphEntry> graphs;
    uint64_t graph_lru_tick{0};
    uint64_t graph_captures{0};

    void invalidate_graphs() {
        for (auto& g : graphs) {
            if (g.exec != nullptr) {
                cuda_graph_exec_destroy(g.exec);
                g.exec = nullptr;
            }
        }
        graphs.clear();
    }

    uint64_t total_vram_bytes() const noexcept {
        uint64_t tot = ws_vram.capacity() + logits_vram.capacity() + idx_scores_vram.capacity() +
                       w4a4_vram.capacity() + grammar_vram.capacity() + topk_vram.capacity() +
                       slot0_fp8_gdn_arena.capacity();
        for (const auto& es : extra_slots) {
            tot += es.state_arena.capacity() + es.fp8_gdn_arena.capacity() + es.kv_ptrs_arena.capacity();
        }
        for (const auto& kv : pages) {
            if (kv.second.vram_owner) tot += kv.second.vram_owner->capacity();
            if (kv.second.idx_owner) tot += kv.second.idx_owner->capacity();
        }
        for (const auto& fp : free_vram_kv_pages) {
            if (fp) tot += fp->capacity();
        }
        for (const auto& fp : free_idx_vram_pages) {
            if (fp) tot += fp->capacity();
        }
        return tot;
    }

    static void free_page_storage(BatchKvPage& rec) {
        if (rec.host_ptr != nullptr) {
            cuda_free_pinned_small(rec.host_ptr);
            rec.host_ptr = nullptr;
        }
        if (rec.vram_owner) rec.vram_owner->release();
        if (rec.idx_owner) rec.idx_owner->release();
    }

    void release_all() {
        invalidate_graphs();
        for (auto& es : extra_slots) {
            es.kv_page_ptrs.clear();
            if (es.h_kv_ptrs_pinned != nullptr) {
                cuda_free_pinned_small(es.h_kv_ptrs_pinned);
                es.h_kv_ptrs_pinned = nullptr;
            }
            es.kv_ptrs_arena.release();
            es.fp8_gdn_arena.release();
            es.state_arena.release();
            es.in_use = false;
            es.state_allocated = false;
            es.elastic_borrowed = false;
        }
        extra_slots.clear();
        for (auto& kv : pages) free_page_storage(kv.second);
        pages.clear();
        for (auto& fp : free_vram_kv_pages) {
            if (fp) fp->release();
        }
        free_vram_kv_pages.clear();
        for (auto& hp : free_host_kv_pages) {
            if (hp.first != nullptr) cuda_free_pinned_small(hp.first);
        }
        free_host_kv_pages.clear();
        for (auto& fp : free_idx_vram_pages) {
            if (fp) fp->release();
        }
        free_idx_vram_pages.clear();
        if (h_pinned != nullptr) {
            cuda_free_pinned_small(h_pinned);
            h_pinned = nullptr;
        }
        slot0_fp8_gdn_arena.release();
        slot0_gdn_is_fp8 = false;
        slot0_in_use = false;
        gdn_fp8_mode = false;
        elastic_borrowed_count = 0u;
        elastic_borrow_top = 0u;
        topk_vram.release();
        d_topk_scratch = nullptr;
        d_topk_ids = nullptr;
        d_topk_vals = nullptr;
        grammar_vram.release();
        w4a4_vram.release();
        idx_scores_vram.release();
        logits_vram.release();
        ws_vram.release();
        ws_ready = false;
        logits_cap_rows = 0u;
        idx_scores_cap_blocks = 0u;
        grammar_cap_rows = 0u;
    }

    ~BatchRuntimeState() { release_all(); }

    // Allocates one zero-refcount-free page (refcount 1). VRAM pages embed their indexer pool; host pages get
    // a compact VRAM indexer page when VRAM allows, so indexer scans stay in GDDR even for host KV.
    bool alloc_kv_page(uint64_t page_bytes, uint64_t idx_page_bytes, bool prefer_vram, uint8_t*& out_dev,
                       std::string& err) {
        out_dev = nullptr;
        auto vram_fits = [&](uint64_t bytes) {
            uint64_t free_b = 0, tot_b = 0;
            std::string qerr;
            return query_vram_usage(free_b, tot_b, qerr) && free_b >= bytes + kBatchVramAllocHeadroomBytes;
        };
        BatchKvPage rec{};
        rec.refcount = 1u;
        if (prefer_vram) {
            if (!free_vram_kv_pages.empty()) {
                rec.vram_owner = std::move(free_vram_kv_pages.back());
                free_vram_kv_pages.pop_back();
            } else if (vram_fits(page_bytes)) {
                auto arena = std::make_unique<VramArena>();
                std::string aerr;
                if (arena->init(page_bytes, aerr)) rec.vram_owner = std::move(arena);
            }
            if (rec.vram_owner) {
                rec.dev_ptr = rec.vram_owner->base();
                rec.in_vram = true;
                out_dev = rec.dev_ptr;
                pages[out_dev] = std::move(rec);
                return true;
            }
        }
        void* hp = nullptr;
        uint8_t* dp = nullptr;
        if (!free_host_kv_pages.empty()) {
            hp = free_host_kv_pages.back().first;
            dp = free_host_kv_pages.back().second;
            free_host_kv_pages.pop_back();
        } else {
            void* dev_raw = nullptr;
            if (!cuda_alloc_pinned_mapped(hp, dev_raw, page_bytes, err)) return false;
            dp = static_cast<uint8_t*>(dev_raw);
        }
        rec.dev_ptr = dp;
        rec.host_ptr = hp;
        rec.in_vram = false;
        if (!free_idx_vram_pages.empty()) {
            rec.idx_owner = std::move(free_idx_vram_pages.back());
            free_idx_vram_pages.pop_back();
        } else if (idx_page_bytes > 0u && vram_fits(idx_page_bytes)) {
            auto arena = std::make_unique<VramArena>();
            std::string aerr;
            if (arena->init(idx_page_bytes, aerr)) rec.idx_owner = std::move(arena);
        }
        rec.idx_vram_ptr = rec.idx_owner ? rec.idx_owner->base() : nullptr;
        out_dev = dp;
        pages[dp] = std::move(rec);
        return true;
    }

    BatchKvPage* find_page(uint8_t* dev_ptr) {
        auto it = pages.find(dev_ptr);
        return it == pages.end() ? nullptr : &it->second;
    }

    // Separate VRAM indexer page of a live pool page (nullptr = indexer pool embedded in the KV page).
    uint8_t* page_idx(uint8_t* dev_ptr) {
        const BatchKvPage* rec = find_page(dev_ptr);
        EXTENSA_ASSERT(rec != nullptr);
        return rec != nullptr ? rec->idx_vram_ptr : nullptr;
    }

    uint32_t page_refcount(uint8_t* dev_ptr) {
        const BatchKvPage* rec = find_page(dev_ptr);
        EXTENSA_ASSERT(rec != nullptr);
        return rec != nullptr ? rec->refcount : 0u;
    }

    void retain_kv_page(uint8_t* dev_ptr) {
        BatchKvPage* rec = find_page(dev_ptr);
        EXTENSA_ASSERT(rec != nullptr && rec->refcount > 0u);
        ++rec->refcount;
    }

    void release_kv_page(uint8_t* dev_ptr) {
        if (dev_ptr == nullptr) return;
        auto it = pages.find(dev_ptr);
        EXTENSA_ASSERT(it != pages.end() && it->second.refcount > 0u);
        if (--it->second.refcount > 0u) return;
        BatchKvPage& rec = it->second;
        if (rec.idx_owner) free_idx_vram_pages.push_back(std::move(rec.idx_owner));
        if (rec.vram_owner) {
            free_vram_kv_pages.push_back(std::move(rec.vram_owner));
        } else if (rec.host_ptr != nullptr) {
            free_host_kv_pages.emplace_back(rec.host_ptr, rec.dev_ptr);
        }
        pages.erase(it);
    }

    bool ensure_workspace(uint32_t idx_budget, std::string& err) {
        if (ws_ready) return true;
        constexpr uint32_t M = kBatchMaxWaveTokens;
        const uint64_t cells_per_row = std::max<uint64_t>(idx_budget, S::kIdxBudget) + 16u;

        const uint64_t lm_scratch_bytes = align_up(680ull * M * sizeof(uint64_t), 256);
        const uint64_t desc_bytes = align_up(static_cast<uint64_t>(sizeof(DeviceStepDescriptors)), 256);
        const uint64_t total_vram =
            align_up(static_cast<uint64_t>(M) * S::kHcStreamDim * sizeof(uint16_t), 256) +
            align_up(static_cast<uint64_t>(M) * S::kHiddenSize * sizeof(uint16_t), 256) +
            align_up(static_cast<uint64_t>(M) * S::kPleEmbedDim, 256) +
            4u * align_up(static_cast<uint64_t>(M) * S::kHcStreamDim * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kHcLowRank * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kHcCount * sizeof(float), 256) +
            3u * align_up(static_cast<uint64_t>(M) * S::kHiddenSize * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kGdnValDim * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kIdxProjOut * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kQsaKvDim * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kSharedInter * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kNumExperts * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kGdnValHeads * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kTopK * S::kMoeInter * sizeof(float), 256) +
            align_up(static_cast<uint64_t>(M) * S::kTopK * sizeof(int32_t), 256) +
            align_up(static_cast<uint64_t>(M) * S::kTopK * sizeof(float), 256) +
            6144ull + 256ull +
            align_up(static_cast<uint64_t>(M) * cells_per_row * sizeof(int32_t), 256) +
            align_up(static_cast<uint64_t>(M) * sizeof(int32_t), 256) +
            lm_scratch_bytes + desc_bytes + (64ull << 10);

        if (!ws_vram.init(total_vram, err)) return false;

        auto af = [&](uint64_t n) -> float* {
            return static_cast<float*>(ws_vram.alloc(n * sizeof(float), 256));
        };
        d_x_f16 = static_cast<uint16_t*>(ws_vram.alloc(static_cast<uint64_t>(M) * S::kHcStreamDim * 2u, 256));
        d_emb_bf16 = static_cast<uint16_t*>(ws_vram.alloc(static_cast<uint64_t>(M) * S::kHiddenSize * 2u, 256));
        d_ple_fp8 = static_cast<uint8_t*>(ws_vram.alloc(static_cast<uint64_t>(M) * S::kPleEmbedDim, 256));
        d_R = af(static_cast<uint64_t>(M) * S::kHcStreamDim);
        d_xn = af(static_cast<uint64_t>(M) * S::kHcStreamDim);
        d_hc_lo = af(static_cast<uint64_t>(M) * S::kHcLowRank);
        d_hc_gate = af(static_cast<uint64_t>(M) * S::kHcStreamDim);
        d_hc_inject = af(static_cast<uint64_t>(M) * S::kHcCount);
        d_mixed = af(static_cast<uint64_t>(M) * S::kHiddenSize);
        d_block_out = af(static_cast<uint64_t>(M) * S::kHiddenSize);
        d_tmp8192 = af(static_cast<uint64_t>(M) * S::kHcStreamDim);
        d_tmp4096 = af(static_cast<uint64_t>(M) * S::kGdnValDim);
        d_tmp2048 = af(static_cast<uint64_t>(M) * S::kHiddenSize);
        d_tmp512 = af(static_cast<uint64_t>(M) * S::kIdxProjOut);
        d_tmp512_b = af(static_cast<uint64_t>(M) * S::kQsaKvDim);
        d_tmp512_c = af(static_cast<uint64_t>(M) * S::kSharedInter);
        d_small_a = af(static_cast<uint64_t>(M) * S::kNumExperts);
        d_small_b = af(static_cast<uint64_t>(M) * S::kGdnValHeads);
        d_moe_inter = af(static_cast<uint64_t>(M) * S::kTopK * S::kMoeInter);
        d_router_ids = static_cast<int32_t*>(ws_vram.alloc(static_cast<uint64_t>(M) * S::kTopK * sizeof(int32_t), 256));
        d_router_weights = af(static_cast<uint64_t>(M) * S::kTopK);
        auto* d_meta = static_cast<uint8_t*>(ws_vram.alloc(6144u, 256));
        d_g_unique_slots = reinterpret_cast<const uint8_t**>(d_meta);
        d_g_unique_off = reinterpret_cast<uint32_t*>(d_meta + 2048u);
        d_g_unique_cnt = reinterpret_cast<uint32_t*>(d_meta + 3072u);
        d_g_pair_tok = reinterpret_cast<uint32_t*>(d_meta + 4096u);
        d_g_pair_w = reinterpret_cast<float*>(d_meta + 5120u);
        d_num_unique_hits = static_cast<uint32_t*>(ws_vram.alloc(sizeof(uint32_t), 256));
        d_idx_cells = static_cast<int32_t*>(ws_vram.alloc(static_cast<uint64_t>(M) * cells_per_row * sizeof(int32_t), 256));
        d_argmax_ids = static_cast<int32_t*>(ws_vram.alloc(static_cast<uint64_t>(M) * sizeof(int32_t), 256));
        d_lm_scratch = static_cast<uint8_t*>(ws_vram.alloc(lm_scratch_bytes, 256));
        d_desc = static_cast<DeviceStepDescriptors*>(ws_vram.alloc(sizeof(DeviceStepDescriptors), 256));

        constexpr uint64_t kPinnedCap = 1536ull << 10;
        if (!cuda_alloc_pinned_small(h_pinned, kPinnedCap, err)) {
            ws_vram.release();
            return false;
        }
        BumpLayout hp(static_cast<uint8_t*>(h_pinned), kPinnedCap);
        h_emb = hp.alloc<uint16_t>(static_cast<uint64_t>(M) * S::kHiddenSize, 256u);
        h_ple_fp8 = hp.alloc_bytes(static_cast<uint64_t>(M) * S::kPleEmbedDim, 256u);
        h_argmax_ids = hp.alloc<int32_t>(M, 64u);
        h_router_ids = hp.alloc<int32_t>(static_cast<uint64_t>(M) * S::kTopK, 256u);
        h_router_weights = hp.alloc<float>(static_cast<uint64_t>(M) * S::kTopK, 256u);
        h_mixed = hp.alloc<float>(static_cast<uint64_t>(M) * S::kHiddenSize, 256u);
        h_cpu_out = hp.alloc<float>(static_cast<uint64_t>(M) * S::kHiddenSize, 256u);
        {
            BumpLayout gm(hp.alloc_bytes(6144u, 256u), 6144u);
            h_g_unique_slots = gm.alloc<const uint8_t*>(256u, 8u);
            h_g_unique_off = gm.alloc<uint32_t>(256u, 4u);
            h_g_unique_cnt = gm.alloc<uint32_t>(256u, 4u);
            h_g_pair_tok = gm.alloc<uint32_t>(256u, 4u);
            h_g_pair_w = gm.alloc<float>(256u, 4u);
        }
        h_topk_ids = hp.alloc<int32_t>(static_cast<uint64_t>(M) * kBatchTopK, 256u);
        h_topk_vals = hp.alloc<float>(static_cast<uint64_t>(M) * kBatchTopK, 256u);
        h_desc = hp.alloc<DeviceStepDescriptors>(1u, 256u);
        if (h_desc == nullptr || d_desc == nullptr || h_topk_vals == nullptr) {
            cuda_free_pinned_small(h_pinned);
            h_pinned = nullptr;
            ws_vram.release();
            err = "BatchRuntimeState::ensure_workspace: staging arena exhausted";
            return false;
        }
        EXTENSA_ASSERT(hp.used() <= kPinnedCap);
        *h_desc = DeviceStepDescriptors{};
        ws_ready = true;
        return true;
    }

    bool ensure_topk_buf(uint32_t lm_cols, std::string& err) {
        if (d_topk_scratch != nullptr) return true;
        constexpr uint32_t M = kBatchMaxWaveTokens;
        const uint64_t scratch_b = align_up(
            std::max(ops::gemv_q6_lmhead_topk_scratch_bytes(lm_cols, 8u, kBatchTopK),
                     ops::gemv_q6_lmhead_topk_b32_scratch_bytes(M, kBatchTopK, lm_cols)),
            256);
        const uint64_t ids_b = align_up(static_cast<uint64_t>(M) * kBatchTopK * sizeof(int32_t), 256);
        const uint64_t vals_b = align_up(static_cast<uint64_t>(M) * kBatchTopK * sizeof(float), 256);
        if (!topk_vram.init(scratch_b + ids_b + vals_b, err)) return false;
        d_topk_scratch = topk_vram.base();
        d_topk_ids = reinterpret_cast<int32_t*>(topk_vram.base() + scratch_b);
        d_topk_vals = reinterpret_cast<float*>(topk_vram.base() + scratch_b + ids_b);
        return true;
    }

    bool ensure_logits_buf(uint32_t want_rows, std::string& err) {
        const uint32_t rows = std::max<uint32_t>(1u, std::min<uint32_t>(want_rows, 8u));
        if (logits_cap_rows >= rows && d_logits != nullptr) return true;
        logits_vram.release();
        d_logits = nullptr;
        logits_cap_rows = 0u;
        const uint64_t bytes = align_up(static_cast<uint64_t>(rows) * S::kVocabSize * sizeof(float), 256);
        if (!logits_vram.init(bytes, err)) return false;
        d_logits = reinterpret_cast<float*>(logits_vram.base());
        logits_cap_rows = rows;
        return true;
    }

    bool ensure_idx_scores_buf(uint32_t needed_blocks, void* stream, std::string& err) {
        if (idx_scores_cap_blocks >= needed_blocks && d_idx_scores != nullptr) return true;
        if (stream != nullptr) {
            if (!cuda_stream_sync(stream, err)) return false;
        }
        invalidate_graphs();  // graphs bake the idx_scores pointer + stride (both in the key as well)
        const uint32_t cap = std::max<uint32_t>(4096u, static_cast<uint32_t>(align_up(needed_blocks + 256u, 256u)));
        idx_scores_vram.release();
        d_idx_scores = nullptr;
        idx_scores_cap_blocks = 0u;
        const uint64_t bytes = align_up(static_cast<uint64_t>(kBatchMaxWaveTokens) * cap * sizeof(float), 256);
        if (!idx_scores_vram.init(bytes, err)) return false;
        d_idx_scores = reinterpret_cast<float*>(idx_scores_vram.base());
        idx_scores_cap_blocks = cap;
        return true;
    }

    bool ensure_grammar_buf(uint32_t rows, std::string& err) {
        const uint32_t words = ops::grammar_bitmask_words(S::kVocabSize);
        if (grammar_cap_rows >= rows && d_grammar_masks != nullptr) return true;
        grammar_vram.release();
        d_grammar_masks = nullptr;
        d_grammar_ptrs = nullptr;
        grammar_cap_rows = 0u;
        const uint64_t masks_b = align_up(static_cast<uint64_t>(rows) * words * sizeof(uint32_t), 256);
        const uint64_t ptrs_b = align_up(static_cast<uint64_t>(rows) * sizeof(const uint32_t*), 256);
        if (!grammar_vram.init(masks_b + ptrs_b, err)) return false;
        d_grammar_masks = reinterpret_cast<uint32_t*>(grammar_vram.base());
        d_grammar_ptrs = reinterpret_cast<const uint32_t**>(grammar_vram.base() + masks_b);
        grammar_cap_rows = rows;
        return true;
    }

    static void init_extra_slot_state_ptrs(ExtraSlot& es,
                                           uint8_t* gdn_base,
                                           uint8_t* small_base,
                                           bool gdn_state_fp16) {
        const uint64_t gdn_elem_b = gdn_state_fp16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t gdn_per_layer =
            align_up(static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * gdn_elem_b, 256);
        const uint64_t conv_per_layer = align_up(static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float), 256);
        const uint64_t ple_bytes = align_up(static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float), 256);
        const uint64_t idx_tail_per_layer = align_up(3ull * S::kIdxHeadDim * sizeof(float), 256);

        es.d_state_base = gdn_base;
        es.d_small_state_base = small_base;
        for (uint32_t i = 0u; i < S::kNumGdnLayers; ++i) {
            es.d_gdn_state[i] = gdn_base + static_cast<uint64_t>(i) * gdn_per_layer;
        }
        uint64_t off = 0ull;
        for (uint32_t i = 0u; i < S::kNumGdnLayers; ++i) {
            es.d_gdn_conv_hist[i] = reinterpret_cast<float*>(small_base + off);
            off += conv_per_layer;
        }
        es.d_ple_hist = reinterpret_cast<float*>(small_base + off);
        off += ple_bytes;
        for (uint32_t i = 0u; i < S::kNumQsaLayers; ++i) {
            es.d_idx_tail[i] = reinterpret_cast<float*>(small_base + off);
            off += idx_tail_per_layer;
        }
    }

    // Host AND device page tables start zeroed, so a kernel never follows a stale or uninitialised pointer.
    static bool ensure_extra_slot_kv_tables(ExtraSlot& es, uint32_t max_kv_pages, void* stream, std::string& err) {
        if (es.d_kv_page_ptrs != nullptr && es.h_kv_page_ptrs != nullptr) return true;
        const uint64_t tbl_bytes = align_up(static_cast<uint64_t>(max_kv_pages) * sizeof(uint8_t*), 256);
        if (!es.kv_ptrs_arena.init(2ull * tbl_bytes, err)) return false;
        es.d_kv_page_ptrs = reinterpret_cast<uint8_t**>(es.kv_ptrs_arena.base());
        es.d_idx_page_ptrs = reinterpret_cast<uint8_t**>(es.kv_ptrs_arena.base() + tbl_bytes);
        if (!cuda_alloc_pinned_small(es.h_kv_ptrs_pinned, 2ull * tbl_bytes, err)) {
            es.kv_ptrs_arena.release();
            es.d_kv_page_ptrs = nullptr;
            es.d_idx_page_ptrs = nullptr;
            return false;
        }
        std::memset(es.h_kv_ptrs_pinned, 0, static_cast<size_t>(2ull * tbl_bytes));
        if (!cuda_memset_zero_async(es.kv_ptrs_arena.base(), 2ull * tbl_bytes, stream, err)) return false;
        es.kv_tbl_bytes = tbl_bytes;
        es.h_kv_page_ptrs = reinterpret_cast<uint8_t**>(es.h_kv_ptrs_pinned);
        es.h_idx_page_ptrs = reinterpret_cast<uint8_t**>(static_cast<uint8_t*>(es.h_kv_ptrs_pinned) + tbl_bytes);
        es.kv_page_ptrs.assign(max_kv_pages, nullptr);
        es.allocated_kv_pages = 0u;
        return true;
    }

    // Drops every page reference of an extra slot and zeroes both host and device tables (idempotent).
    bool drop_extra_slot_pages(ExtraSlot& es, void* stream, std::string& err) {
        const uint32_t n = es.allocated_kv_pages;
        for (uint32_t p = 0u; p < n; ++p) {
            release_kv_page(es.kv_page_ptrs[p]);
            es.kv_page_ptrs[p] = nullptr;
            if (es.h_kv_page_ptrs != nullptr) es.h_kv_page_ptrs[p] = nullptr;
            if (es.h_idx_page_ptrs != nullptr) es.h_idx_page_ptrs[p] = nullptr;
        }
        es.allocated_kv_pages = 0u;
        es.shared_prefix_pages = 0u;
        if (n > 0u && es.d_kv_page_ptrs != nullptr) {
            const uint64_t pb = static_cast<uint64_t>(n) * sizeof(uint8_t*);
            if (!cuda_memset_zero_async(es.d_kv_page_ptrs, pb, stream, err)) return false;
            if (!cuda_memset_zero_async(es.d_idx_page_ptrs, pb, stream, err)) return false;
        }
        return true;
    }

    static bool zero_extra_slot_state(ExtraSlot& es,
                                      uint64_t gdn_total_bytes,
                                      uint64_t small_state_bytes,
                                      void* stream,
                                      std::string& err) {
        if (es.d_state_base == nullptr) return true;
        if (es.d_small_state_base == es.d_state_base + gdn_total_bytes) {
            return cuda_memset_zero_async(es.d_state_base, gdn_total_bytes + small_state_bytes, stream, err);
        }
        if (!cuda_memset_zero_async(es.d_state_base, gdn_total_bytes, stream, err)) return false;
        return cuda_memset_zero_async(es.d_small_state_base, small_state_bytes, stream, err);
    }

    static bool alloc_fp8_gdn_buffers(VramArena& arena,
                                      std::array<uint8_t*, S::kNumGdnLayers>& data_ptrs,
                                      std::array<float*, S::kNumGdnLayers>& scale_ptrs,
                                      std::string& err) {
        if (arena.base() != nullptr) return true;
        const uint64_t d_layer = align_up(kernels::gdn_fp8_layer_data_bytes(S::kGdnValHeads), 256);
        const uint64_t s_layer = align_up(kernels::gdn_fp8_layer_scale_bytes(S::kGdnValHeads), 256);
        const uint64_t total = static_cast<uint64_t>(S::kNumGdnLayers) * (d_layer + s_layer);
        if (!arena.init(total, err)) return false;
        for (uint32_t i = 0u; i < S::kNumGdnLayers; ++i) {
            data_ptrs[i] = static_cast<uint8_t*>(arena.alloc(d_layer, 256));
            scale_ptrs[i] = static_cast<float*>(arena.alloc(s_layer, 256));
        }
        return true;
    }
};

void Qwen4Engine::BatchRuntimeDeleter::operator()(BatchRuntimeState* p) const noexcept {
    delete p;
}

namespace {

// Copies one KV page (all layers) plus its LIVE indexer pool. The live pool is src_idx when the source page has
// a separate indexer page (QSA writes go there), else the pool embedded in the page itself.
bool copy_kv_page_with_idx(uint8_t* dst_dev, uint8_t* dst_idx, const uint8_t* src_dev, const uint8_t* src_idx,
                           uint64_t page_bytes, uint64_t layer_stride, uint64_t idx_pool_off,
                           uint64_t idx_layer_stride, void* stream, std::string& err) {
    using S = Qwen4A3BShape;
    if (!cuda_copy_d2d_async(dst_dev, src_dev, page_bytes, stream, err)) return false;
    if (src_idx == nullptr && dst_idx == nullptr) return true;
    for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
        const uint8_t* s = (src_idx != nullptr) ? src_idx + static_cast<size_t>(ql) * idx_layer_stride
                                                : src_dev + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
        uint8_t* d = (dst_idx != nullptr) ? dst_idx + static_cast<size_t>(ql) * idx_layer_stride
                                          : dst_dev + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
        if (!cuda_copy_d2d_async(d, s, idx_layer_stride, stream, err)) return false;
    }
    return true;
}

}  // namespace

bool Qwen4Engine::is_all_vram_batch_eligible() const noexcept {
    if (shared_.w == nullptr) return false;
    return shared_.w->expert_cache_slots >= Qwen4A3BShape::kTotalExperts &&
           active_expert_slots_ >= Qwen4A3BShape::kTotalExperts &&
           shared_.w->sc6_outlier_count == 0u;
}

bool Qwen4Engine::kv_carve_blocked() const noexcept {
    return batch_ != nullptr && batch_->elastic_borrowed_count > 0u;
}

uint32_t Qwen4Engine::max_concurrency() const noexcept {
    if (shared_.w == nullptr) return 1u;
    const uint32_t effective_expert_slots =
        (batch_ != nullptr && batch_->elastic_borrowed_count > 0u)
            ? std::min<uint32_t>(shared_.w->expert_cache_slots,
                                 active_expert_slots_ + batch_->elastic_borrowed_count * kElasticGdnExpertSlotsPerSeq)
            : active_expert_slots_;
    const bool all_vram = effective_expert_slots >= Qwen4A3BShape::kTotalExperts &&
                          shared_.w->sc6_outlier_count == 0u;
    BatchPolicy pol{};
    pol.is_hybrid_gpu = !all_vram;
    if (shared_.cfg.max_concurrency_override > 0) {
        pol.max_concurrency = static_cast<uint32_t>(shared_.cfg.max_concurrency_override);
    } else {
        pol.max_concurrency = 0u;
    }
    return pol.effective_max_concurrency();
}

uint32_t Qwen4Engine::active_batch_slots() const noexcept {
    if (!batch_) return (seq_.pos > 0) ? 1u : 0u;
    uint32_t n = batch_->slot0_in_use ? 1u : 0u;
    for (const auto& es : batch_->extra_slots) {
        if (es.in_use) ++n;
    }
    return n;
}

uint64_t Qwen4Engine::batch_vram_bytes() const noexcept {
    return batch_ ? batch_->total_vram_bytes() : 0ull;
}

uint64_t Qwen4Engine::batch_graph_captures() const noexcept {
    return batch_ ? batch_->graph_captures : 0ull;
}

bool Qwen4Engine::batch_slot_gdn_is_fp8(uint32_t slot_id) const noexcept {
    if (!batch_) return false;
    if (slot_id == 0u) return batch_->slot0_gdn_is_fp8;
    if (slot_id - 1u >= batch_->extra_slots.size()) return false;
    return batch_->extra_slots[slot_id - 1u].gdn_is_fp8;
}

int32_t Qwen4Engine::slot_pos(uint32_t slot_id) const noexcept {
    if (slot_id == 0u) return seq_.pos;
    if (!batch_ || slot_id - 1u >= batch_->extra_slots.size()) return -1;
    const auto& es = batch_->extra_slots[slot_id - 1u];
    return es.in_use ? es.pos : -1;
}

bool Qwen4Engine::batch_slot_kv_hash(uint32_t slot_id, uint32_t pages, uint64_t& out_hash, std::string& err) {
    assert_gpu_owner_thread();
    out_hash = 1469598103934665603ull;
    if (!cuda_stream_sync(dev_.stream, err)) return false;
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t idx_bytes = kv_idx_page_bytes();
    std::vector<uint8_t> buf(static_cast<size_t>(page_bytes));
    std::vector<uint8_t> ibuf(static_cast<size_t>(idx_bytes));
    for (uint32_t p = 0u; p < pages; ++p) {
        const uint8_t* kv = nullptr;
        const uint8_t* idx = nullptr;
        if (slot_id == 0u) {
            if (p >= seq_.allocated_kv_pages) {
                err = "batch_slot_kv_hash: slot 0 page out of range";
                return false;
            }
            kv = seq_.h_kv_page_ptrs[p];
            idx = seq_.h_idx_page_ptrs[p];
        } else {
            if (!batch_ || slot_id - 1u >= batch_->extra_slots.size() ||
                p >= batch_->extra_slots[slot_id - 1u].allocated_kv_pages) {
                err = "batch_slot_kv_hash: slot page out of range";
                return false;
            }
            const auto& es = batch_->extra_slots[slot_id - 1u];
            kv = es.h_kv_page_ptrs[p];
            idx = es.h_idx_page_ptrs[p];
        }
        if (kv == nullptr) {
            err = "batch_slot_kv_hash: page not resident (NVMe-spilled)";
            return false;
        }
        if (!cuda_copy_d2h_async(buf.data(), kv, page_bytes, dev_.stream, err)) return false;
        if (idx != nullptr && !cuda_copy_d2h_async(ibuf.data(), idx, idx_bytes, dev_.stream, err)) return false;
        if (!cuda_stream_sync(dev_.stream, err)) return false;
        out_hash = fnv1a_bytes(out_hash, buf.data(), buf.size());
        if (idx != nullptr) out_hash = fnv1a_bytes(out_hash, ibuf.data(), ibuf.size());
    }
    return true;
}

void Qwen4Engine::release_batch_pool() {
    if (batch_) {
        batch_->release_all();
        batch_.reset();
    }
}

// Returns every borrowed Elastic Tail Pool expert slot. Nothing can have been carved below the borrowed block
// (kv_carve_blocked), so the watermark must sit exactly at the borrow base.
bool Qwen4Engine::restore_elastic_tail_pool(std::string& err) {
    if (!batch_ || batch_->elastic_borrowed_count == 0u || shared_.w == nullptr) return true;
    if (!sync_commit_stream(err)) return false;
    if (!cuda_stream_sync(dev_.stream, err)) return false;
    auto& b = *batch_;
    const uint32_t restore_slots = b.elastic_borrowed_count * kElasticGdnExpertSlotsPerSeq;
    EXTENSA_ASSERT(b.elastic_borrow_top >= restore_slots);
    const uint32_t borrow_base = b.elastic_borrow_top - restore_slots;
    EXTENSA_ASSERT_MSG(active_expert_slots_ == borrow_base,
                       "Elastic Tail Pool: expert slots were carved below the borrowed block");
    for (auto& s : b.extra_slots) {
        if (!s.elastic_borrowed) continue;
        EXTENSA_ASSERT(!s.in_use);
        s.state_arena.release();
        s.fp8_gdn_arena.release();
        s.d_state_base = nullptr;
        s.d_small_state_base = nullptr;
        s.d_gdn_state.fill(nullptr);
        s.d_gdn_fp8_state.fill(nullptr);
        s.d_gdn_fp8_scales.fill(nullptr);
        s.d_gdn_conv_hist.fill(nullptr);
        s.d_ple_hist = nullptr;
        s.d_idx_tail.fill(nullptr);
        s.gdn_is_fp8 = false;
        s.state_allocated = false;
        s.elastic_borrowed = false;
    }
    // Slot 0 keeps any pages it carved before the first borrow (they sit above the borrowed block); if it has
    // released them meanwhile, the whole cache comes back.
    const bool slot0_holds_carve = seq_.allocated_kv_pages > 0u || d_idx_scores_borrowed_slots_ > 0u ||
                                   !free_idx_vram_pool_.empty();
    const uint32_t target = slot0_holds_carve ? b.elastic_borrow_top : shared_.w->expert_cache_slots;
    b.elastic_borrowed_count = 0u;
    b.elastic_borrow_top = 0u;
    active_expert_slots_ = std::min<uint32_t>(shared_.w->expert_cache_slots, target);
    device_expert_map_dirty_ = true;
    heap_rebuild();
    dev_.decode_graphs.invalidate_graphs();
    return true;
}

bool Qwen4Engine::release_all_batch_slots(std::string& err) {
    if (!batch_) return true;
    if (dev_.stream != nullptr) {
        if (!cuda_stream_sync(dev_.stream, err)) return false;
    }
    for (auto& es : batch_->extra_slots) es.in_use = false;
    if (!restore_elastic_tail_pool(err)) return false;
    batch_->release_all();
    batch_.reset();
    return true;
}

bool Qwen4Engine::convert_slot_gdn_state(uint32_t slot_id, bool to_fp8, std::string& err) {
    using S = Qwen4A3BShape;
    EXTENSA_ASSERT(batch_ != nullptr);
    auto& b = *batch_;
    const bool is0 = (slot_id == 0u);
    BatchRuntimeState::ExtraSlot* es = is0 ? nullptr : &b.extra_slots[slot_id - 1u];
    bool& flag = is0 ? b.slot0_gdn_is_fp8 : es->gdn_is_fp8;
    if (flag == to_fp8) return true;
    auto& d_fp8 = is0 ? b.slot0_d_gdn_fp8_state : es->d_gdn_fp8_state;
    auto& d_sc = is0 ? b.slot0_d_gdn_fp8_scales : es->d_gdn_fp8_scales;
    if (to_fp8) {
        auto& arena = is0 ? b.slot0_fp8_gdn_arena : es->fp8_gdn_arena;
        if (!BatchRuntimeState::alloc_fp8_gdn_buffers(arena, d_fp8, d_sc, err)) return false;
    }
    for (uint32_t g = 0u; g < S::kNumGdnLayers; ++g) {
        void* f16 = is0 ? seq_.d_gdn_state[g] : es->d_gdn_state[g];
        const bool ok = to_fp8
            ? kernels::gdn_state_f16_to_fp8(static_cast<const uint16_t*>(f16), d_fp8[g], d_sc[g],
                                            S::kGdnValHeads, dev_.stream, err)
            : kernels::gdn_state_fp8_to_f16(d_fp8[g], d_sc[g], static_cast<uint16_t*>(f16),
                                            S::kGdnValHeads, dev_.stream, err);
        if (!ok) return false;  // FP16 state untouched on a failed f16->fp8 probe; flag unchanged
    }
    flag = to_fp8;
    return true;
}

bool Qwen4Engine::batch_slot0_gdn_to_f16(std::string& err) {
    if (!batch_ || !batch_->slot0_gdn_is_fp8) return true;
    return convert_slot_gdn_state(0u, /*to_fp8=*/false, err);
}

// =================================================================================================
// Public Continuous-Batching API: batch_acquire_slot, batch_release_slot, batch_fork, batch_step
// =================================================================================================

namespace {

// Slot 0 is recycled in place: its pages are exclusive to the C=1 pager, so releasing them never touches a
// forked child. While Elastic Tail Pool slots are borrowed the carved pages cannot be returned (they sit
// above the borrowed block); they are kept for slot 0's own reuse and returned by restore_elastic_tail_pool.
}  // namespace

bool Qwen4Engine::batch_acquire_slot(uint32_t& out_slot_id, std::string& err) {
    assert_gpu_owner_thread();
    out_slot_id = 0u;
    if (shared_.w == nullptr) {
        err = "Qwen4Engine::batch_acquire_slot: engine not initialized";
        return false;
    }
    const uint32_t max_c = max_concurrency();

    // Fast path: slot 0 is seq_ (ZERO extra VRAM allocated at C=1!).
    const bool slot0_busy = (batch_ != nullptr && batch_->slot0_in_use);
    if (!slot0_busy) {
        if (!sync_commit_stream(err)) return false;
        if (!cuda_stream_sync(dev_.stream, err)) return false;
        if (batch_ == nullptr) {
            // Pure C=1 path: 0 bytes of batch VRAM.
            if (seq_.pos != 0 || seq_.allocated_kv_pages > 0u) {
                if (!reset(err)) return false;
            }
            batch_.reset(new BatchRuntimeState());
        } else if (!batch_release_slot(0u, err)) {
            return false;
        }
        batch_->slot0_in_use = true;
        out_slot_id = 0u;
        return true;
    }

    if (max_c <= 1u) {
        err = "Qwen4Engine::batch_acquire_slot: max_concurrency (1) reached";
        return false;
    }
    const uint32_t max_extra = max_c - 1u;
    if (batch_->extra_slots.size() < max_extra) {
        batch_->extra_slots.resize(max_extra);
    }

    // Find a free extra slot (preferring one that already has allocated state for zero-cost reuse).
    int32_t chosen = -1;
    for (uint32_t i = 0u; i < max_extra; ++i) {
        if (!batch_->extra_slots[i].in_use && batch_->extra_slots[i].state_allocated) {
            chosen = static_cast<int32_t>(i);
            break;
        }
    }
    if (chosen < 0) {
        for (uint32_t i = 0u; i < max_extra; ++i) {
            if (!batch_->extra_slots[i].in_use) {
                chosen = static_cast<int32_t>(i);
                break;
            }
        }
    }
    if (chosen < 0) {
        err = "Qwen4Engine::batch_acquire_slot: max_concurrency (" + std::to_string(max_c) + ") reached";
        return false;
    }

    auto& es = batch_->extra_slots[static_cast<size_t>(chosen)];
    if (!BatchRuntimeState::ensure_extra_slot_kv_tables(es, seq_.max_kv_pages, dev_.stream, err)) return false;

    if (!es.state_allocated) {
        const bool all_vram = is_all_vram_batch_eligible();
        if (all_vram) {
            // All-VRAM GPU (e.g. RTX 5090 32 GB): allocate per-slot recurrent state lazily from free VRAM.
            if (!es.state_arena.init(seq_.state_zero_bytes, err)) return false;
            BatchRuntimeState::init_extra_slot_state_ptrs(es, es.state_arena.base(),
                                                          es.state_arena.base() + seq_.gdn_state_total_bytes,
                                                          shared_.gdn_state_fp16);
            es.elastic_borrowed = false;
            es.state_allocated = true;
        } else {
            // Hybrid GPU (e.g. 8 GB RTX 5060, C <= 4): Elastic Tail Pool borrows kElasticGdnExpertSlotsPerSeq (20)
            // expert slots from the tail of expert_cache_vram.
            const uint64_t slot_bytes = shared_.w->expert_layout.slot_bytes;
            const uint64_t borrowed_bytes = static_cast<uint64_t>(kElasticGdnExpertSlotsPerSeq) * slot_bytes;
            if (borrowed_bytes < seq_.gdn_state_total_bytes) {
                err = "Qwen4Engine::batch_acquire_slot: Elastic Tail Pool block (" +
                      std::to_string(borrowed_bytes >> 20) + " MiB) cannot hold the GDN state (" +
                      std::to_string(seq_.gdn_state_total_bytes >> 20) + " MiB)";
                return false;
            }
            if (shared_.w->expert_cache_vram.base() == nullptr ||
                active_expert_slots_ < kMinHybridExpertSlotsFloor + kElasticGdnExpertSlotsPerSeq) {
                err = "Qwen4Engine::batch_acquire_slot: insufficient hybrid expert cache slots for Elastic Tail Pool";
                return false;
            }
            // No promotion DMA (round promotions, promo ring, aux-stream MoE work) may still target the tail.
            if (!drain_kv_growth_transfers(err)) return false;
            if (!drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) return false;
            if (dev_.moe_aux_stream != nullptr && !cuda_stream_sync(dev_.moe_aux_stream, err)) return false;
            if (!cuda_stream_sync(dev_.stream, err)) return false;
            dev_.decode_graphs.invalidate_graphs();
            batch_->invalidate_graphs();

            auto& b = *batch_;
            if (b.elastic_borrowed_count == 0u) {
                b.elastic_borrow_top = active_expert_slots_;
            } else {
                EXTENSA_ASSERT(active_expert_slots_ ==
                               b.elastic_borrow_top - b.elastic_borrowed_count * kElasticGdnExpertSlotsPerSeq);
            }
            uint8_t* tail_ptr = carve_kv_expert_slots(kElasticGdnExpertSlotsPerSeq);
            if (borrowed_bytes >= seq_.state_zero_bytes) {
                BatchRuntimeState::init_extra_slot_state_ptrs(es, tail_ptr, tail_ptr + seq_.gdn_state_total_bytes,
                                                              shared_.gdn_state_fp16);
            } else {
                // SC6 (20 * 1.64 MiB = 32.82 MiB): GDN state (30.00 MiB) fits in borrowed tail,
                // small_state (3.11 MiB) in tiny lazy arena.
                if (!es.state_arena.init(seq_.small_state_bytes, err)) {
                    active_expert_slots_ += kElasticGdnExpertSlotsPerSeq;
                    if (b.elastic_borrowed_count == 0u) b.elastic_borrow_top = 0u;
                    device_expert_map_dirty_ = true;
                    heap_rebuild();
                    return false;
                }
                BatchRuntimeState::init_extra_slot_state_ptrs(es, tail_ptr, es.state_arena.base(), shared_.gdn_state_fp16);
            }
            es.elastic_borrowed = true;
            es.state_allocated = true;
            ++b.elastic_borrowed_count;
        }
    }

    if (!BatchRuntimeState::zero_extra_slot_state(es, seq_.gdn_state_total_bytes, seq_.small_state_bytes, dev_.stream, err)) {
        return false;
    }
    if (!cuda_stream_sync(dev_.stream, err)) return false;

    es.in_use = true;
    es.gdn_is_fp8 = false;
    es.shared_prefix_pages = 0u;
    es.pos = 0;
    es.rope_delta = 0;
    es.prev_tok1 = -1;
    es.prev_tok2 = -1;
    es.history_tokens.clear();
    EXTENSA_ASSERT(es.allocated_kv_pages == 0u);

    out_slot_id = static_cast<uint32_t>(chosen) + 1u;
    return true;
}

bool Qwen4Engine::batch_release_slot(uint32_t slot_id, std::string& err) {
    assert_gpu_owner_thread();
    if (shared_.w == nullptr) {
        err = "Qwen4Engine::batch_release_slot: engine not initialized";
        return false;
    }
    if (!sync_commit_stream(err)) return false;
    if (!cuda_stream_sync(dev_.stream, err)) return false;

    if (slot_id == 0u) {
        // Idempotent: slot 0's pages belong to seq_ alone (children hold batch-owned copies).
        if (batch_ != nullptr) {
            batch_->slot0_in_use = false;
            batch_->slot0_gdn_is_fp8 = false;  // state is zeroed below
        }
        if (!kv_carve_blocked()) {
            if (!release_kv_pages(err, /*reclaim_host_pool=*/false)) return false;
        } else if (seq_.nvme_spilled_pages > 0u) {
            err = "Qwen4Engine::batch_release_slot: slot 0 holds NVMe-spilled KV while Elastic Tail Pool slots are "
                  "borrowed; release the extra slots first";
            return false;
        }
        seq_.pos = 0;
        seq_.rope_delta = 0;
        seq_.prev_tok1 = -1;
        seq_.prev_tok2 = -1;
        seq_.history_tokens.clear();
        ngram_clear();
        if (seq_.d_state_base != nullptr && seq_.state_zero_bytes > 0u) {
            if (!cuda_memset_zero_async(seq_.d_state_base, seq_.state_zero_bytes, dev_.stream, err)) return false;
            if (!cuda_stream_sync(dev_.stream, err)) return false;
        }
        return true;
    }

    if (!batch_ || slot_id - 1u >= batch_->extra_slots.size() || !batch_->extra_slots[slot_id - 1u].in_use) {
        err = "Qwen4Engine::batch_release_slot: invalid or inactive slot_id=" + std::to_string(slot_id);
        return false;
    }

    // Bucketed graphs read every slot pointer through the step descriptors: releasing never invalidates them.
    auto& es = batch_->extra_slots[slot_id - 1u];
    if (!batch_->drop_extra_slot_pages(es, dev_.stream, err)) return false;
    es.in_use = false;
    es.gdn_is_fp8 = false;
    es.pos = 0;
    es.rope_delta = 0;
    es.prev_tok1 = -1;
    es.prev_tok2 = -1;
    es.history_tokens.clear();

    bool any_extra_active = false;
    for (const auto& s : batch_->extra_slots) {
        if (s.in_use) {
            any_extra_active = true;
            break;
        }
    }
    if (!any_extra_active) {
        // Concurrency back to C <= 1: return the Elastic Tail Pool, then leave slot 0 on exact FP16 state.
        if (!restore_elastic_tail_pool(err)) return false;
        batch_->gdn_fp8_mode = false;
        if (batch_->slot0_in_use) {
            if (!batch_slot0_gdn_to_f16(err)) return false;
        } else if (seq_.allocated_kv_pages > 0u && seq_.pos == 0) {
            // Slot 0 was released while the pool was borrowed: its kept pages can go now.
            if (!release_kv_pages(err, /*reclaim_host_pool=*/false)) return false;
        }
    }
    return cuda_stream_sync(dev_.stream, err);
}

bool Qwen4Engine::batch_fork(uint32_t src_slot_id,
                             uint32_t count,
                             std::vector<uint32_t>& out_slot_ids,
                             std::string& err) {
    using KV = kernels::QsaKvView;
    assert_gpu_owner_thread();
    out_slot_ids.clear();
    if (shared_.w == nullptr) {
        err = "Qwen4Engine::batch_fork: engine not initialized";
        return false;
    }
    if (count == 0u) return true;
    if (!sync_commit_stream(err)) return false;

    if (!batch_) batch_.reset(new BatchRuntimeState());
    const bool src_is_0 = (src_slot_id == 0u);
    if (src_is_0) {
        if (seq_.nvme_spilled_pages > 0u) {
            err = "Qwen4Engine::batch_fork: cannot fork slot 0 with NVMe-spilled KV pages";
            return false;
        }
        batch_->slot0_in_use = true;
    } else if (src_slot_id - 1u >= batch_->extra_slots.size() || !batch_->extra_slots[src_slot_id - 1u].in_use) {
        err = "Qwen4Engine::batch_fork: invalid or inactive src_slot_id=" + std::to_string(src_slot_id);
        return false;
    }

    // Children copy exact FP16 state: bring an FP8-resident source back first.
    if (!convert_slot_gdn_state(src_slot_id, /*to_fp8=*/false, err)) return false;

    // Acquire `count` fresh child slots; every later failure rolls all of them back.
    auto rollback = [&](std::vector<uint8_t*>& fresh_pages) {
        std::string ignore_err;
        for (uint8_t* p : fresh_pages) batch_->release_kv_page(p);
        fresh_pages.clear();
        (void) cuda_stream_sync(dev_.stream, ignore_err);
        for (uint32_t cid : out_slot_ids) (void) batch_release_slot(cid, ignore_err);
        out_slot_ids.clear();
    };
    std::vector<uint8_t*> fresh;
    out_slot_ids.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t cid = 0u;
        if (!batch_acquire_slot(cid, err)) {
            rollback(fresh);
            return false;
        }
        out_slot_ids.push_back(cid);
    }

    auto& b = *batch_;
    BatchRuntimeState::ExtraSlot* src_es = src_is_0 ? nullptr : &b.extra_slots[src_slot_id - 1u];
    const int32_t src_pos = src_is_0 ? seq_.pos : src_es->pos;
    const int32_t src_rope_delta = src_is_0 ? seq_.rope_delta : src_es->rope_delta;
    const int32_t src_prev1 = src_is_0 ? seq_.prev_tok1 : src_es->prev_tok1;
    const int32_t src_prev2 = src_is_0 ? seq_.prev_tok2 : src_es->prev_tok2;
    const auto& src_hist = src_is_0 ? seq_.history_tokens : src_es->history_tokens;
    const uint32_t src_alloc_pages = src_is_0 ? seq_.allocated_kv_pages : src_es->allocated_kv_pages;
    const uint32_t needed_pages =
        (src_pos > 0) ? ((static_cast<uint32_t>(src_pos) + KV::kPageTokens - 1u) / KV::kPageTokens) : 0u;
    const uint32_t live_pages = std::min<uint32_t>(src_alloc_pages, needed_pages);
    const uint32_t full_pages = (src_pos > 0) ? (static_cast<uint32_t>(src_pos) / KV::kPageTokens) : 0u;
    const uint8_t* src_gdn_base = src_is_0 ? seq_.d_state_base : src_es->d_state_base;
    const uint8_t* src_small_base = src_is_0 ? seq_.d_small_state_base : src_es->d_small_state_base;

    // Shared page handles for the children: batch pages the source already owns, or (slot 0) ONE batch-owned
    // copy of each live slot-0 page -- never raw seq_ pointers the C=1 pager may spill or recycle.
    std::vector<uint8_t*> shared(live_pages, nullptr);
    if (src_is_0) {
        const bool all_vram = is_all_vram_batch_eligible();
        for (uint32_t p = 0u; p < live_pages; ++p) {
            uint8_t* src_dev = seq_.h_kv_page_ptrs[p];
            if (src_dev == nullptr) {
                err = "Qwen4Engine::batch_fork: slot 0 page " + std::to_string(p) + " is not resident";
                rollback(fresh);
                return false;
            }
            uint8_t* np = nullptr;
            if (!b.alloc_kv_page(kv_page_bytes(), kv_idx_page_bytes(), all_vram, np, err)) {
                rollback(fresh);
                return false;
            }
            fresh.push_back(np);
            if (!copy_kv_page_with_idx(np, b.page_idx(np), src_dev, seq_.h_idx_page_ptrs[p], kv_page_bytes(),
                                       kv_layer_stride(), kv_idx_pool_off(), kv_idx_layer_stride(), dev_.stream, err)) {
                rollback(fresh);
                return false;
            }
            shared[p] = np;
        }
    } else {
        for (uint32_t p = 0u; p < live_pages; ++p) shared[p] = src_es->kv_page_ptrs[p];
        src_es->shared_prefix_pages = std::max(src_es->shared_prefix_pages, full_pages);
    }

    for (size_t ci = 0; ci < out_slot_ids.size(); ++ci) {
        const uint32_t cid = out_slot_ids[ci];
        EXTENSA_ASSERT(cid >= 1u);
        auto& dst = b.extra_slots[cid - 1u];

        // 1. Recurrent states (GDN states, conv_hist, ple_hist, idx_tail).
        bool ok = true;
        if (src_small_base == src_gdn_base + seq_.gdn_state_total_bytes &&
            dst.d_small_state_base == dst.d_state_base + seq_.gdn_state_total_bytes) {
            ok = cuda_copy_d2d_async(dst.d_state_base, src_gdn_base, seq_.state_zero_bytes, dev_.stream, err);
        } else {
            ok = cuda_copy_d2d_async(dst.d_state_base, src_gdn_base, seq_.gdn_state_total_bytes, dev_.stream, err) &&
                 cuda_copy_d2d_async(dst.d_small_state_base, src_small_base, seq_.small_state_bytes, dev_.stream, err);
        }
        if (!ok) {
            rollback(fresh);
            return false;
        }

        // 2. Scalar & token history metadata.
        dst.pos = src_pos;
        dst.rope_delta = src_rope_delta;
        dst.prev_tok1 = src_prev1;
        dst.prev_tok2 = src_prev2;
        dst.history_tokens = src_hist;
        dst.gdn_is_fp8 = false;
        dst.shared_prefix_pages = full_pages;

        // 3. Share the full prefix pages AND the partial tail page (copy-on-write on first write).
        dst.allocated_kv_pages = live_pages;
        for (uint32_t p = 0u; p < live_pages; ++p) {
            // Fresh slot-0 copies start at refcount 1 for the first child; every other reference retains.
            if (!(src_is_0 && ci == 0u)) b.retain_kv_page(shared[p]);
            dst.kv_page_ptrs[p] = shared[p];
            dst.h_kv_page_ptrs[p] = shared[p];
            dst.h_idx_page_ptrs[p] = b.page_idx(shared[p]);
        }
        if (src_is_0 && ci == 0u) fresh.clear();  // ownership moved into child 0's table
        if (live_pages > 0u) {
            const uint64_t ptr_bytes = static_cast<uint64_t>(live_pages) * sizeof(uint8_t*);
            if (!cuda_copy_h2d_async(dst.d_kv_page_ptrs, dst.h_kv_page_ptrs, ptr_bytes, dev_.stream, err) ||
                !cuda_copy_h2d_async(dst.d_idx_page_ptrs, dst.h_idx_page_ptrs, ptr_bytes, dev_.stream, err)) {
                rollback(fresh);
                return false;
            }
        }
    }

    if (!cuda_stream_sync(dev_.stream, err)) {
        rollback(fresh);
        return false;
    }
    return true;
}

bool Qwen4Engine::batch_step(const RaggedBatchDesc& batch, BatchStepOutput& out, std::string& err) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    assert_gpu_owner_thread();
    out.sampled_tokens.clear();
    out.sampled_logprobs.clear();
    out.top_logprobs.clear();
    if (batch.empty()) return true;
    if (shared_.w == nullptr) {
        err = "Qwen4Engine::batch_step: engine not initialized";
        return false;
    }
    const bool out_lp_req = out.want_logprobs || out.top_logprobs_k > 0u;
    bool any_slot_lp_flag = false;
    for (const auto& sd : batch.slots) any_slot_lp_flag = any_slot_lp_flag || sd.want_logprobs;
    auto row_traced = [&](const BatchSlotDesc& sd) {
        return sd.want_logprobs || (out_lp_req && !any_slot_lp_flag);
    };

    // Hard invariant: C=1 pure decode on slot 0 bypasses batch packing and enters the untouched single-user
    // fast path, which only ever sees exact FP16 GDN state.
    if (batch.is_single_decode_fast_path() && batch.slots[0].slot_id == 0u) {
        if (!batch_slot0_gdn_to_f16(err)) return false;
        if (batch_) batch_->gdn_fp8_mode = false;
        const BatchSlotDesc& s = batch.slots[0];
        const SamplingParams& sp = slot_sampling(s);
        const auto* grammar = static_cast<const server::JsonGrammarRunner*>(s.grammar_handle);
        auto* tool_choice = static_cast<server::ToolChoiceRunner*>(s.tool_choice_handle);
        const int32_t in_tok = batch.token_ids[s.token_offset];

        if (!row_traced(s)) {
            std::vector<int32_t> recent;
            if (s.recent_tokens != nullptr && s.recent_tokens_len > 0u) {
                recent.assign(s.recent_tokens, s.recent_tokens + s.recent_tokens_len);
            }
            int32_t tok = -1;
            if (!forward_token_and_sample(in_tok, sp, recent, tok, err, grammar, tool_choice)) return false;
            out.sampled_tokens.push_back(tok);
            if (out.want_logprobs) out.sampled_logprobs.push_back(0.0f);
            if (out.top_logprobs_k > 0u) out.top_logprobs.emplace_back();
            return true;
        }
        // Logprobs requested on C=1: full logits + the same per-row sampler every C>1 row uses.
        if (!forward_token(in_tok, /*compute_logits=*/true, err)) return false;
        if (!copy_logits_to_host(h_logits_, err)) return false;
        thread_local std::vector<float> row;
        thread_local std::vector<int32_t> ids;
        thread_local std::vector<double> mass;
        thread_local std::vector<std::pair<int32_t, double>> top_d;
        row.assign(h_logits_.begin(), h_logits_.begin() + S::kVocabSize);
        float lp = 0.0f;
        std::vector<std::pair<int32_t, float>> top_lp;
        const int32_t tok = sample_full_row_host(row, s, seq_.pos, /*traced=*/true, out.want_logprobs,
                                                 out.top_logprobs_k, /*grammar_masked_on_gpu=*/false, lp, top_lp,
                                                 ids, mass, top_d);
        out.sampled_tokens.push_back(tok);
        if (out.want_logprobs) out.sampled_logprobs.push_back(lp);
        if (out.top_logprobs_k > 0u) out.top_logprobs.push_back(std::move(top_lp));
        if (grammar != nullptr && grammar->is_active() && !grammar->is_complete() && tok >= 0) {
            const_cast<server::JsonGrammarRunner*>(grammar)->prefetch_next_bitmask_async(tok);
        }
        return true;
    }

    // Validate batch descriptor
    const uint32_t num_slots = static_cast<uint32_t>(batch.slots.size());
    if (num_slots > kBatchMaxWaveTokens) {
        err = "Qwen4Engine::batch_step: slots.size() exceeds max concurrency (" + std::to_string(kBatchMaxWaveTokens) + ")";
        return false;
    }
    if (!batch_) batch_.reset(new BatchRuntimeState());
    auto& b = *batch_;

    bool slot0_participates = false;
    for (uint32_t si = 0u; si < num_slots; ++si) {
        const auto& sd = batch.slots[si];
        if (sd.token_count == 0u ||
            static_cast<uint64_t>(sd.token_offset) + sd.token_count > batch.token_ids.size()) {
            err = "Qwen4Engine::batch_step: invalid token slice for slot index " + std::to_string(si);
            return false;
        }
        if (sd.slot_id == 0u) {
            b.slot0_in_use = true;
            slot0_participates = true;
        } else if (sd.slot_id - 1u >= b.extra_slots.size() || !b.extra_slots[sd.slot_id - 1u].in_use) {
            err = "Qwen4Engine::batch_step: inactive slot_id=" + std::to_string(sd.slot_id);
            return false;
        }
        for (uint32_t sj = 0u; sj < si; ++sj) {
            if (batch.slots[sj].slot_id == sd.slot_id) {
                err = "Qwen4Engine::batch_step: duplicate slot_id=" + std::to_string(sd.slot_id);
                return false;
            }
        }
        const int32_t cur_pos = slot_pos(sd.slot_id);
        if (sd.pos != 0 && sd.pos != cur_pos) {
            err = "Qwen4Engine::batch_step: slot pos mismatch for slot_id=" + std::to_string(sd.slot_id);
            return false;
        }
        if (cur_pos < 0 || static_cast<uint32_t>(cur_pos) + sd.token_count > shared_.max_ctx) {
            err = "Qwen4Engine::batch_step: context length exceeded for slot_id=" + std::to_string(sd.slot_id);
            return false;
        }
        for (uint32_t t = 0u; t < sd.token_count; ++t) {
            const int32_t tok = batch.token_ids[sd.token_offset + t];
            if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
                err = "Qwen4Engine::batch_step: token_id out of vocab range: " + std::to_string(tok);
                return false;
            }
        }
    }
    if (slot0_participates && seq_.nvme_spilled_pages > 0u) {
        err = "Qwen4Engine::batch_step: slot 0 holds NVMe-spilled KV pages; batched decode needs resident KV";
        return false;
    }

    // total_tokens > 32 (ragged prefill chunks mixed with decode slots): <= 32-token prefix waves without logits,
    // then one final wave holding every slot's last token with the exact requested outputs.
    if (batch.total_tokens() > kBatchMaxWaveTokens) {
        std::vector<uint32_t> cursors(num_slots, 0u);
        // Fast path: when slot 0 has a bulk prefill chunk (>= 96 tokens) and bulk GPU prefill is safe
        // (no borrowed hybrid tail slots, no custom rope_delta), run slot 0's prefix chunk directly through
        // forward_batch (~25-28K tok/s) instead of 32-token waves (~250 ms/chunk), so arriving short turns
        // preempt a 32K prefill at the next 512-token boundary in < 0.2 s.
        constexpr uint32_t kFastSlot0PrefillMin = 96u;
        const bool all_vram_prefill_ok =
            (shared_.w->pinned_experts.host_base() == nullptr &&
             active_expert_slots_ > S::kTotalExperts &&
             free_slot_cursor_ >= S::kTotalExperts);
        const bool can_fast_slot0_prefill =
            !kv_carve_blocked() && active_expert_slots_ >= 320u &&
            (shared_.w->pinned_experts.host_base() != nullptr || all_vram_prefill_ok);
        if (can_fast_slot0_prefill) {
            for (uint32_t si = 0u; si < num_slots; ++si) {
                const auto& sd = batch.slots[si];
                if (sd.slot_id != 0u || sd.kind != BatchTokenKind::PrefillChunk || sd.rope_delta != 0) continue;
                const uint32_t take = sd.compute_logits ? (sd.token_count - 1u) : sd.token_count;
                if (take < kFastSlot0PrefillMin) continue;
                if (!batch_slot0_gdn_to_f16(err)) return false;
                if (batch_) batch_->gdn_fp8_mode = false;
                if (!forward_batch(batch.token_ids.data() + sd.token_offset, take,
                                   /*compute_last_logits=*/false, err)) {
                    return false;
                }
                cursors[si] += take;
            }
        }
        while (true) {
            uint32_t rem_prefix = 0u;
            for (uint32_t si = 0u; si < num_slots; ++si) {
                const uint32_t left = batch.slots[si].token_count - cursors[si];
                if (left > 1u) rem_prefix += (left - 1u);
            }
            if (rem_prefix == 0u) break;
            RaggedBatchDesc sub{};
            uint32_t budget_toks = kBatchMaxWaveTokens;
            for (uint32_t si = 0u; si < num_slots && budget_toks > 0u; ++si) {
                const auto& sd = batch.slots[si];
                const uint32_t left = sd.token_count - cursors[si];
                if (left <= 1u) continue;
                const uint32_t take = std::min<uint32_t>(left - 1u, budget_toks);
                BatchSlotDesc sub_sd = sd;
                sub_sd.pos = slot_pos(sd.slot_id);
                sub_sd.token_offset = static_cast<uint32_t>(sub.token_ids.size());
                sub_sd.token_count = take;
                sub_sd.kind = BatchTokenKind::PrefillChunk;
                sub_sd.compute_logits = false;
                sub_sd.want_logprobs = false;
                sub.slots.push_back(sub_sd);
                for (uint32_t k = 0u; k < take; ++k) {
                    sub.token_ids.push_back(batch.token_ids[sd.token_offset + cursors[si] + k]);
                }
                sub.prefill_chunk_tokens += take;
                cursors[si] += take;
                budget_toks -= take;
            }
            BatchStepOutput sub_out{};
            if (!batch_step(sub, sub_out, err)) return false;
        }
        RaggedBatchDesc tail{};
        std::vector<uint32_t> tail_slot_indices;
        tail.slots.reserve(num_slots);
        tail.token_ids.reserve(num_slots);
        tail_slot_indices.reserve(num_slots);
        for (uint32_t si = 0u; si < num_slots; ++si) {
            const auto& sd = batch.slots[si];
            if (cursors[si] >= sd.token_count) continue;
            BatchSlotDesc tsd = sd;
            tsd.pos = slot_pos(sd.slot_id);
            tsd.token_offset = static_cast<uint32_t>(tail.token_ids.size());
            tsd.token_count = 1u;
            tail.slots.push_back(tsd);
            tail_slot_indices.push_back(si);
            tail.token_ids.push_back(batch.token_ids[sd.token_offset + cursors[si]]);
            if (tsd.kind == BatchTokenKind::Decode) ++tail.active_decode_seqs;
            else ++tail.prefill_chunk_tokens;
        }
        if (tail.empty()) {
            out.sampled_tokens.assign(num_slots, -1);
            if (out.want_logprobs) out.sampled_logprobs.assign(num_slots, 0.0f);
            if (out.top_logprobs_k > 0u) out.top_logprobs.assign(num_slots, {});
            extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::qwen4_batch_step);
            return true;
        }
        if (tail.slots.size() == num_slots) {
            return batch_step(tail, out, err);
        }
        BatchStepOutput tail_out{};
        tail_out.want_logprobs = out.want_logprobs;
        tail_out.top_logprobs_k = out.top_logprobs_k;
        if (!batch_step(tail, tail_out, err)) return false;
        out.sampled_tokens.assign(num_slots, -1);
        if (out.want_logprobs) out.sampled_logprobs.assign(num_slots, 0.0f);
        if (out.top_logprobs_k > 0u) out.top_logprobs.assign(num_slots, {});
        for (size_t ti = 0u; ti < tail_slot_indices.size(); ++ti) {
            const uint32_t orig_si = tail_slot_indices[ti];
            if (ti < tail_out.sampled_tokens.size()) out.sampled_tokens[orig_si] = tail_out.sampled_tokens[ti];
            if (out.want_logprobs && ti < tail_out.sampled_logprobs.size()) {
                out.sampled_logprobs[orig_si] = tail_out.sampled_logprobs[ti];
            }
            if (out.top_logprobs_k > 0u && ti < tail_out.top_logprobs.size()) {
                out.top_logprobs[orig_si] = std::move(tail_out.top_logprobs[ti]);
            }
        }
        return true;
    }

    if (!b.ensure_workspace(shared_.w->config.indexer_budget, err)) return false;
    if (!wait_commit_on_stream(err)) return false;
    if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) return false;
    if (!drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) return false;

    const uint32_t total_tokens = batch.total_tokens();
    const bool all_vram = is_all_vram_batch_eligible();
    const bool is_pure_decode = (batch.prefill_chunk_tokens == 0u && total_tokens == num_slots);
    const float eps = shared_.w->config.rms_norm_eps;
    const int32_t budget = static_cast<int32_t>(shared_.w->config.indexer_budget);

    if (all_vram && d_expert_to_slot_ != nullptr && device_expert_map_dirty_) {
        if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                 S::kTotalExperts * sizeof(int32_t), dev_.stream, err)) {
            return false;
        }
        device_expert_map_dirty_ = false;
    }

    auto get_slot_kv_view = [&](uint32_t slot_id, uint32_t qsa_layer) -> KV {
        if (slot_id == 0u) return kv_view(qsa_layer);
        const auto& es = b.extra_slots[slot_id - 1u];
        return KV{es.d_kv_page_ptrs, qsa_layer, es.d_idx_page_ptrs, shared_.q4_kv, /*idx_fp8=*/true, shared_.q4_kv_fmt};
    };

    // Slot 0 grows through the C=1 pager only (its pages are never shared). Extra slots own batch pages and
    // copy-on-write any page still shared with a fork sibling -- KV and live indexer pool together.
    auto ensure_slot_kv_for_write = [&](uint32_t slot_id, int32_t start_pos, uint32_t tok_cnt, std::string& e) -> bool {
        const uint32_t end_tokens = static_cast<uint32_t>(start_pos) + tok_cnt;
        const uint32_t start_page = static_cast<uint32_t>(start_pos) / KV::kPageTokens;
        const uint32_t end_page = (end_tokens - 1u) / KV::kPageTokens;
        const uint32_t need_pages = end_page + 1u;
        if (slot_id == 0u) {
            return need_pages <= seq_.allocated_kv_pages || ensure_kv_pages(end_tokens, e);
        }
        auto& es = b.extra_slots[slot_id - 1u];
        uint32_t dirty_lo = std::numeric_limits<uint32_t>::max();
        uint32_t dirty_hi = 0u;
        while (es.allocated_kv_pages < need_pages) {
            const uint32_t p = es.allocated_kv_pages;
            uint8_t* new_p = nullptr;
            if (!b.alloc_kv_page(kv_page_bytes(), kv_idx_page_bytes(), all_vram, new_p, e)) return false;
            es.kv_page_ptrs[p] = new_p;
            es.h_kv_page_ptrs[p] = new_p;
            es.h_idx_page_ptrs[p] = b.page_idx(new_p);
            ++es.allocated_kv_pages;
            dirty_lo = std::min(dirty_lo, p);
            dirty_hi = std::max(dirty_hi, p + 1u);
        }
        for (uint32_t p = start_page; p <= end_page; ++p) {
            uint8_t* dev_p = es.kv_page_ptrs[p];
            if (b.page_refcount(dev_p) <= 1u) continue;
            uint8_t* new_p = nullptr;
            if (!b.alloc_kv_page(kv_page_bytes(), kv_idx_page_bytes(), all_vram, new_p, e)) return false;
            uint8_t* new_idx = b.page_idx(new_p);
            if (!copy_kv_page_with_idx(new_p, new_idx, dev_p, b.page_idx(dev_p), kv_page_bytes(), kv_layer_stride(),
                                       kv_idx_pool_off(), kv_idx_layer_stride(), dev_.stream, e)) {
                b.release_kv_page(new_p);
                return false;
            }
            b.release_kv_page(dev_p);
            es.kv_page_ptrs[p] = new_p;
            es.h_kv_page_ptrs[p] = new_p;
            es.h_idx_page_ptrs[p] = new_idx;
            if (p < es.shared_prefix_pages) es.shared_prefix_pages = p;
            dirty_lo = std::min(dirty_lo, p);
            dirty_hi = std::max(dirty_hi, p + 1u);
        }
        if (dirty_hi > dirty_lo) {
            const uint64_t pb = static_cast<uint64_t>(dirty_hi - dirty_lo) * sizeof(uint8_t*);
            if (!cuda_copy_h2d_async(es.d_kv_page_ptrs + dirty_lo, es.h_kv_page_ptrs + dirty_lo, pb, dev_.stream, e)) {
                return false;
            }
            if (!cuda_copy_h2d_async(es.d_idx_page_ptrs + dirty_lo, es.h_idx_page_ptrs + dirty_lo, pb, dev_.stream, e)) {
                return false;
            }
        }
        return true;
    };

    // 1. KV pages (+ copy-on-write of shared pages) for every participating slot.
    int32_t max_tok_pos = 0;
    for (uint32_t si = 0u; si < num_slots; ++si) {
        const auto& sd = batch.slots[si];
        const int32_t cur_pos = slot_pos(sd.slot_id);
        if (!ensure_slot_kv_for_write(sd.slot_id, cur_pos, sd.token_count, err)) return false;
        const int32_t last_pos = cur_pos + static_cast<int32_t>(sd.token_count) - 1;
        if (last_pos > max_tok_pos) max_tok_pos = last_pos;
    }
    if (slot0_participates && seq_.nvme_spilled_pages > 0u) {
        err = "Qwen4Engine::batch_step: slot 0 KV growth spilled to NVMe; batched decode needs resident KV";
        return false;
    }

    const bool any_sparse = (max_tok_pos + 1 > budget);
    uint32_t scores_stride = 0u;
    if (any_sparse) {
        const uint32_t need_blocks = static_cast<uint32_t>(max_tok_pos + 1) / S::kIdxCompressRatio + 16u;
        if (!b.ensure_idx_scores_buf(need_blocks, dev_.stream, err)) return false;
        scores_stride = b.idx_scores_cap_blocks;
    }

    // 2. Ragged GDN probe (once, outside capture): FP8 GDN state and graphs both require the ragged kernels.
    if (b.ragged_gdn_probe == BatchRuntimeState::ProbeState::Unknown) {
        kernels::RaggedGdnSlotTable probe_tbl{};
        probe_tbl.num_slots = 0u;
        std::string perr;
        const bool ok = kernels::gdn_conv_silu_preprocess_ragged(
            probe_tbl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            0u, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
            eps, dev_.stream, perr);
        if (ok) {
            b.ragged_gdn_probe = BatchRuntimeState::ProbeState::Available;
        } else if (is_not_yet_implemented_err(perr)) {
            b.ragged_gdn_probe = BatchRuntimeState::ProbeState::Unavailable;
        } else {
            err = perr;
            return false;
        }
    }
    const bool use_ragged_gdn = (b.ragged_gdn_probe == BatchRuntimeState::ProbeState::Available);

    // 3. LeapQuant FP8 GDN state with hysteresis: on at >= 16 active slots, off at <= 8 (or at the C=1 fast
    //    path). Flapping around one threshold would convert all states every step.
    {
        const int mode = shared_.cfg.gdn_fp8_batch_mode;
        const bool fp8_capable = shared_.gdn_state_fp16 && mode != 0 && use_ragged_gdn &&
                                 b.fp8_gdn_probe != BatchRuntimeState::ProbeState::Unavailable;
        const uint32_t active_now = active_batch_slots();
        const uint32_t off_at = std::max<uint32_t>(1u, kDefaultGdnFp8MinConcurrency / 2u);
        if (!fp8_capable) {
            b.gdn_fp8_mode = false;
        } else if (mode == 1 || active_now >= kDefaultGdnFp8MinConcurrency) {
            b.gdn_fp8_mode = true;
        } else if (active_now <= off_at) {
            b.gdn_fp8_mode = false;
        }
    }
    bool step_gdn_fp8 = b.gdn_fp8_mode;
    auto time_stage = [&](double& accum, auto&& fn) -> bool {
        if (!profile_) return fn();
        std::string perr;
        (void) cuda_event_record(dev_.ev_a, dev_.stream, perr);
        if (!fn()) return false;
        (void) cuda_event_record(dev_.ev_b, dev_.stream, perr);
        (void) cuda_event_sync(dev_.ev_b, perr);
        accum += static_cast<double>(cuda_event_elapsed_ms(dev_.ev_a, dev_.ev_b));
        return true;
    };

    if (step_gdn_fp8) {
        std::vector<uint32_t> converted;
        for (uint32_t si = 0u; si < num_slots; ++si) {
            const uint32_t sid = batch.slots[si].slot_id;
            if (batch_slot_gdn_is_fp8(sid)) continue;
            std::string cerr;
            const bool ok = time_stage(stats_.batch_prof.slot0_fp8_conv_ms, [&]() {
                return convert_slot_gdn_state(sid, /*to_fp8=*/true, cerr);
            });
            if (!ok) {
                if (!is_not_yet_implemented_err(cerr)) {
                    err = cerr;
                    return false;
                }
                // FP16 states are untouched by a failed/partial f16->fp8 pass: just drop the fresh flags.
                b.fp8_gdn_probe = BatchRuntimeState::ProbeState::Unavailable;
                for (uint32_t c : converted) {
                    if (c == 0u) b.slot0_gdn_is_fp8 = false;
                    else b.extra_slots[c - 1u].gdn_is_fp8 = false;
                }
                b.gdn_fp8_mode = false;
                step_gdn_fp8 = false;
                break;
            }
            converted.push_back(sid);
        }
        if (step_gdn_fp8) b.fp8_gdn_probe = BatchRuntimeState::ProbeState::Available;
    }
    if (!step_gdn_fp8) {
        for (uint32_t si = 0u; si < num_slots; ++si) {
            if (!convert_slot_gdn_state(batch.slots[si].slot_id, /*to_fp8=*/false, err)) return false;
        }
    }

    // 4. Execution shape: bucketed CUDA graph (all-VRAM pure decode) or eager.
    bool all_rows_logits = true;
    for (const auto& sd : batch.slots) all_rows_logits = all_rows_logits && sd.compute_logits;
    const bool graph_eligible = (all_vram && is_pure_decode && num_slots >= 2u && num_slots <= kBatchMaxWaveTokens &&
                                 !dev_.blas.is_sm61() && dev_.decode_graphs.enabled(/*all_vram=*/true) &&
                                 !profile_ && use_ragged_gdn && all_rows_logits);
    const uint32_t bucket = graph_eligible ? BatchPolicy::select_graph_bucket(num_slots) : total_tokens;
    const uint32_t run_m = graph_eligible ? bucket : total_tokens;
    const uint32_t slot_rows = graph_eligible ? bucket : num_slots;

    // 5. Sampling tail selection per logit row.
    //    2 = lm_head argmax (plain greedy), 1 = exact GPU top-64 + host Philox draw (stochastic rollouts without
    //    logprobs / grammar / penalty), 0 = full logits tiles (logprobs, grammar, repetition penalty, top_k > 64).
    const auto& lmh = shared_.w->lm_head;
    const bool lmh_fused_ok = (lmh.bf16_ref == nullptr && !lmh.is_nvfp4() && lmh.blocks != nullptr &&
                               lmh.row_scales != nullptr && (lmh.cols & 1023u) == 0u && !dev_.blas.is_sm61());
    std::vector<std::pair<uint32_t, uint32_t>> logit_rows;  // (slot_index, packed_token_row)
    logit_rows.reserve(num_slots);
    bool rows_argmax = true;
    bool rows_topk = true;
    for (uint32_t si = 0u, cursor = 0u; si < num_slots; ++si) {
        const auto& sd = batch.slots[si];
        cursor += sd.token_count;
        if (!sd.compute_logits) continue;
        logit_rows.emplace_back(si, cursor - 1u);
        const SamplingParams& sp = slot_sampling(sd);
        const bool plain = !row_traced(sd) && sp.repetition_penalty == 1.0f && !grammar_row_active(sd);
        rows_argmax = rows_argmax && plain && sp.temperature <= 0.0f;
        rows_topk = rows_topk && plain &&
                    (sp.temperature <= 0.0f || sampler_eff_k(sp, S::kVocabSize, false) <= kBatchTopK);
    }
    uint8_t tail_mode = 0u;
    if (lmh_fused_ok && !logit_rows.empty()) {
        if (rows_argmax) tail_mode = 2u;
        else if (rows_topk) tail_mode = 1u;
    }
    if (tail_mode == 1u && !b.ensure_topk_buf(lmh.cols, err)) return false;
    const uint8_t graph_tail_mode = graph_eligible ? tail_mode : 0u;

    // 6. Pack embeddings + PLE rows and fill DeviceStepDescriptors (one async H2D). Padded graph rows
    //    [num_slots, slot_rows) carry cnt = 0 / pos = -1 / null pointers, so every ragged kernel skips them.
    std::array<uint64_t, kBatchMaxWaveTokens * S::kPleNumHeads> ple_rows{};
    std::array<int32_t, kBatchMaxWaveTokens> next_prev1{};
    std::array<int32_t, kBatchMaxWaveTokens> next_prev2{};

    auto& desc = *b.h_desc;
    for (uint32_t r = 0u; r < std::max(run_m, slot_rows); ++r) {
        desc.tok_pos[r] = -1;
        desc.tok_rope_delta[r] = 0;
        desc.tok_shared_blocks[r] = 0u;
        desc.slot_pos[r] = -1;
        desc.slot_rope_delta[r] = 0;
        desc.slot_tok_off[r] = 0u;
        desc.slot_tok_cnt[r] = 0u;
        desc.ple_hist_ptrs[r] = nullptr;
        for (uint32_t g = 0u; g < S::kNumGdnLayers; ++g) {
            desc.gdn_state_ptrs[g][r] = nullptr;
            desc.gdn_scale_ptrs[g][r] = nullptr;
            desc.gdn_conv_ptrs[g][r] = nullptr;
        }
        for (uint32_t qi = 0u; qi < S::kNumQsaLayers; ++qi) {
            desc.qsa_slot_idx_tail_ptrs[qi][r] = nullptr;
            desc.qsa_slot_kv_views[qi][r] = KV{};
            desc.qsa_tok_kv_views[qi][r] = KV{};
        }
    }

    std::array<uint32_t, kBatchMaxWaveTokens> packed_slot_off{};
    uint32_t packed_cursor = 0u;
    for (uint32_t si = 0u; si < num_slots; ++si) {
        const auto& sd = batch.slots[si];
        const uint32_t sid = sd.slot_id;
        const bool is0 = (sid == 0u);
        const BatchRuntimeState::ExtraSlot* es = is0 ? nullptr : &b.extra_slots[sid - 1u];
        const int32_t cur_pos = is0 ? seq_.pos : es->pos;
        const int32_t rdelta = (sd.rope_delta != 0) ? sd.rope_delta : (is0 ? seq_.rope_delta : es->rope_delta);
        const uint32_t shared_pages = is0 ? 0u : es->shared_prefix_pages;
        int32_t p1 = is0 ? seq_.prev_tok1 : es->prev_tok1;
        int32_t p2 = is0 ? seq_.prev_tok2 : es->prev_tok2;

        packed_slot_off[si] = packed_cursor;
        desc.slot_tok_off[si] = packed_cursor;
        desc.slot_tok_cnt[si] = sd.token_count;
        desc.slot_pos[si] = cur_pos;
        desc.slot_rope_delta[si] = rdelta;
        desc.ple_hist_ptrs[si] = is0 ? seq_.d_ple_hist : es->d_ple_hist;

        for (uint32_t g = 0u; g < S::kNumGdnLayers; ++g) {
            if (step_gdn_fp8) {
                desc.gdn_state_ptrs[g][si] = is0 ? static_cast<void*>(b.slot0_d_gdn_fp8_state[g])
                                                 : static_cast<void*>(es->d_gdn_fp8_state[g]);
                desc.gdn_scale_ptrs[g][si] = is0 ? b.slot0_d_gdn_fp8_scales[g] : es->d_gdn_fp8_scales[g];
            } else {
                desc.gdn_state_ptrs[g][si] = is0 ? seq_.d_gdn_state[g] : es->d_gdn_state[g];
                desc.gdn_scale_ptrs[g][si] = nullptr;
            }
            desc.gdn_conv_ptrs[g][si] = is0 ? seq_.d_gdn_conv_hist[g] : es->d_gdn_conv_hist[g];
        }
        for (uint32_t qi = 0u; qi < S::kNumQsaLayers; ++qi) {
            desc.qsa_slot_idx_tail_ptrs[qi][si] = is0 ? seq_.d_idx_tail[qi] : es->d_idx_tail[qi];
            desc.qsa_slot_kv_views[qi][si] = get_slot_kv_view(sid, qi);
        }

        for (uint32_t k = 0u; k < sd.token_count; ++k) {
            const uint32_t t = packed_cursor++;
            const int32_t tok = batch.token_ids[sd.token_offset + k];
            std::memcpy(b.h_emb + static_cast<size_t>(t) * S::kHiddenSize,
                        shared_.w->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
            compute_ple_row_ids(tok, p1, p2, shared_.w->ple, ple_rows.data() + static_cast<size_t>(t) * S::kPleNumHeads);
            p2 = p1;
            p1 = tok;
            const int32_t tpos = cur_pos + static_cast<int32_t>(k);
            desc.tok_pos[t] = tpos;
            desc.tok_rope_delta[t] = rdelta;
            desc.tok_shared_blocks[t] =
                std::min<uint32_t>(shared_pages * (KV::kPageTokens >> 2), static_cast<uint32_t>(tpos + 1) >> 2);
            for (uint32_t qi = 0u; qi < S::kNumQsaLayers; ++qi) {
                desc.qsa_tok_kv_views[qi][t] = desc.qsa_slot_kv_views[qi][si];
            }
        }
        next_prev1[si] = p1;
        next_prev2[si] = p2;
    }

    if (run_m > total_tokens) {
        std::memset(b.h_emb + static_cast<size_t>(total_tokens) * S::kHiddenSize, 0,
                    static_cast<size_t>(run_m - total_tokens) * S::kHiddenSize * sizeof(uint16_t));
        std::memset(b.h_ple_fp8 + static_cast<size_t>(total_tokens) * S::kPleEmbedDim, 0,
                    static_cast<size_t>(run_m - total_tokens) * S::kPleEmbedDim);
    }
    if (!fetch_ple_batch_with_cache(ple_rows.data(), total_tokens, b.h_ple_fp8, err)) return false;

    if (!time_stage(stats_.batch_prof.h2d_pack_ms, [&]() {
            return cuda_copy_h2d_async(b.d_emb_bf16, b.h_emb,
                                       static_cast<uint64_t>(run_m) * S::kHiddenSize * sizeof(uint16_t),
                                       dev_.stream, err) &&
                   cuda_copy_h2d_async(b.d_ple_fp8, b.h_ple_fp8, static_cast<uint64_t>(run_m) * S::kPleEmbedDim,
                                       dev_.stream, err) &&
                   cuda_copy_h2d_async(b.d_desc, b.h_desc, sizeof(BatchRuntimeState::DeviceStepDescriptors),
                                       dev_.stream, err);
        })) {
        return false;
    }

    // Blackwell W4A4 batched MoE, decode waves only: prefill waves keep the exact-activation MoE path so a prompt
    // prefilled at C>1 matches the C=1 prefill numerics (FP4 activations there cost ~5x the C=1 vs C=8 KLD).
    // Scratch is sized once for the widest wave so a captured graph never points at a freed buffer.
    const bool use_w4a4 = (all_vram && is_pure_decode &&
                           ops::w4a4_batched_gemm_supported(ops::W4A4ScaleMode::Nvfp4_4X) &&
                           run_m >= shared_.cfg.w4a4_batch_min_m);
    if (use_w4a4) {
        const uint64_t need_w4a4 = ops::w4a4_batched_moe_nvfp4_scratch_bytes(
            kBatchMaxWaveTokens, kBatchMaxWaveTokens * S::kTopK, S::kHiddenSize, S::kMoeInter);
        if (b.w4a4_vram.capacity() < need_w4a4) {
            if (!cuda_stream_sync(dev_.stream, err)) return false;
            b.invalidate_graphs();
            b.w4a4_vram.release();
            if (!b.w4a4_vram.init(need_w4a4, err)) return false;
        }
    }

    // GPU top-64 lm_head over `rows` final-mixed rows (single weight pass for rows <= 32 on sm_80+!).
    auto run_lmhead_topk = [&](uint32_t rows, const uint16_t* final_mixed_f16, std::string& rerr) -> bool {
        if (rows >= 2u && rows <= kBatchMaxWaveTokens && !dev_.blas.is_sm61()) {
            return ops::gemv_q6_lmhead_topk_b32(lmh, b.d_mixed, final_mixed_f16, rows, kBatchTopK,
                                                b.d_topk_scratch, b.d_topk_ids, b.d_topk_vals,
                                                dev_.stream, rerr);
        }
        for (uint32_t off = 0u; off < rows; off += 8u) {
            const uint32_t cur = std::min<uint32_t>(8u, rows - off);
            if (!ops::gemv_q6_lmhead_topk_batch(lmh, b.d_mixed + static_cast<size_t>(off) * S::kHiddenSize, cur,
                                                kBatchTopK, b.d_topk_scratch,
                                                b.d_topk_ids + static_cast<size_t>(off) * kBatchTopK,
                                                b.d_topk_vals + static_cast<size_t>(off) * kBatchTopK,
                                                dev_.stream, rerr)) {
                return false;
            }
        }
        return true;
    };

    // Helpers for 40-layer execution (shared between eager and CUDA-graph capture!).
    auto batch_q6_proj = [&](const ops::Q6Matrix& m, const float* x, float* y, uint32_t m_rows,
                             std::string& rerr, const uint16_t* x_f16 = nullptr) -> bool {
        if (m_rows == 1u) return ops::gemv_q6(m, x, y, dev_.stream, rerr);
        if (m_rows <= 8u) return ops::gemv_q6_batch(m, x, y, m_rows, dev_.stream, rerr, x_f16);
        return ops::gemv_q6_verify_tc_b32_f16in(m, x, x_f16, y, m_rows, dev_.stream, rerr);
    };

    auto batch_hc_read = [&](const HyperConnWeights& hc, uint32_t m_rows, bool has_inject,
                             bool xn_ready, uint16_t* mixed_f16_out, std::string& rerr,
                             bool is_final_hc = false) -> bool {
        double& norm_acc = is_final_hc ? stats_.batch_prof.final_hc_ms : stats_.batch_prof.hc_norm_ms;
        double& down_acc = is_final_hc ? stats_.batch_prof.final_hc_ms : stats_.batch_prof.hc_down_ms;
        double& up_acc = is_final_hc ? stats_.batch_prof.final_hc_ms : stats_.batch_prof.hc_up_ms;
        double& inj_acc = is_final_hc ? stats_.batch_prof.final_hc_ms : stats_.batch_prof.hc_inject_ms;
        if (!xn_ready) {
            if (!time_stage(norm_acc, [&]() {
                    return kernels::rmsnorm_per_stream(b.d_R, hc.hc_norm, b.d_xn, S::kHiddenSize, S::kHcCount,
                                                       eps, dev_.stream, rerr, m_rows);
                })) {
                return false;
            }
        }
        if (m_rows <= 8u && hc.down.bf16_ref == nullptr && hc.up.bf16_ref == nullptr && !dev_.blas.is_sm61()) {
            return time_stage(down_acc, [&]() {
                return ops::hc_read_fused_q6_fp8_batch(
                    hc.down, hc.up, b.d_xn, b.d_hc_gate, b.d_mixed, m_rows, dev_.stream, rerr,
                    has_inject ? hc.block_inject : nullptr,
                    has_inject ? b.d_hc_inject : nullptr,
                    mixed_f16_out);
            });
        }
        const bool can_wide_up = (m_rows <= 32u && !dev_.blas.is_sm61() && !dev_.blas.is_sm75() &&
                                  hc.up.bf16_ref == nullptr && !hc.up.is_nvfp4() &&
                                  hc.up.rows == S::kHcStreamDim && hc.up.cols == S::kHcLowRank);
        const bool can_fused_down = (can_wide_up && hc.down.bf16_ref == nullptr && !hc.down.is_nvfp4() &&
                                     !ops::q6_is_bitplane(hc.down) &&
                                     hc.down.rows == S::kHcLowRank && hc.down.cols == S::kHcStreamDim);
        bool inject_fused = false;
        if (can_fused_down) {
            inject_fused = has_inject;
            if (!time_stage(down_acc, [&]() {
                    const uint16_t* xn_f16 = nullptr;
                    if (m_rows > 8u) {
                        if (!ops::convert_f32_to_f16_pdl(b.d_xn, b.d_x_f16, m_rows * S::kHcStreamDim, dev_.stream, rerr)) {
                            return false;
                        }
                        xn_f16 = b.d_x_f16;
                    }
                    return ops::hc_down_splitk_wide(hc.down, b.d_xn, b.d_hc_gate, m_rows, dev_.stream, rerr,
                                                    inject_fused ? hc.block_inject : nullptr,
                                                    inject_fused ? b.d_hc_inject : nullptr,
                                                    xn_f16);
                })) return false;
            if (!time_stage(up_acc, [&]() {
                    return ops::hc_up_silu_mix_wide(hc.up, b.d_hc_gate, b.d_xn, b.d_mixed, m_rows, dev_.stream, rerr,
                                                    mixed_f16_out, /*split_k=*/8u, hc.down.row_scales,
                                                    reinterpret_cast<uint16_t*>(b.d_hc_lo));
                })) {
                return false;
            }
        } else {
            if (!time_stage(down_acc, [&]() { return batch_q6_proj(hc.down, b.d_xn, b.d_hc_lo, m_rows, rerr); })) return false;
            if (can_wide_up) {
                if (!time_stage(up_acc, [&]() {
                        return ops::hc_up_silu_mix_wide(hc.up, b.d_hc_lo, b.d_xn, b.d_mixed, m_rows, dev_.stream, rerr,
                                                        mixed_f16_out);
                    })) {
                    return false;
                }
            } else {
                if (!time_stage(up_acc, [&]() {
                        if (!kernels::gr_down_silu(b.d_hc_lo, m_rows * S::kHcLowRank, S::kHcCount, dev_.stream, rerr)) {
                            return false;
                        }
                        if (!ops::gemv_fp8_batch(hc.up, b.d_hc_lo, b.d_hc_gate, m_rows, dev_.stream, rerr)) return false;
                        if (!kernels::gr_pre_gated_mix(b.d_xn, b.d_hc_gate, b.d_mixed, S::kHiddenSize, S::kHcCount,
                                                       dev_.stream, rerr, m_rows)) {
                            return false;
                        }
                        if (mixed_f16_out != nullptr) {
                            if (!ops::convert_f32_to_f16(b.d_mixed, mixed_f16_out, m_rows * S::kHiddenSize, dev_.stream, rerr)) {
                                return false;
                            }
                        }
                        return true;
                    })) return false;
            }
        }
        if (has_inject && !inject_fused) {
            if (!time_stage(inj_acc, [&]() {
                    if (m_rows > 8u) {
                        return ops::gemv_bf16_wide_exact(hc.block_inject, b.d_xn, b.d_hc_inject, m_rows, S::kHcCount,
                                                         S::kHcStreamDim, dev_.stream, rerr);
                    }
                    return ops::gemv_bf16_batch(hc.block_inject, b.d_xn, b.d_hc_inject, m_rows, S::kHcCount,
                                                S::kHcStreamDim, dev_.stream, rerr);
                })) {
                return false;
            }
        }
        return true;
    };

    // Core 40-layer forward body (100% CUDA-graph capturable on all-VRAM GPUs!).
    auto run_40_layers = [&](bool in_graph, std::string& rerr) -> bool {
        if (!time_stage(stats_.batch_prof.ple_embed_ms, [&]() {
                return kernels::replicate_embed_bf16_to_hc(b.d_emb_bf16, b.d_R, S::kHiddenSize, S::kHcCount,
                                                           dev_.stream, rerr, run_m);
            })) {
            return false;
        }
        uint32_t gdn_idx = 0u;
        uint32_t qsa_idx = 0u;
        bool attn_xn_ready = false;
        const auto& el = shared_.w->expert_layout;
        uint8_t* cache_base = shared_.w->expert_cache_vram.base();

        for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
            const auto& lw = shared_.w->layers[l];

            // Layer 1 PLE block (per-slot dilated conv history -> zero cross-slot bleed!)
            if (l == S::kPleLayerIndex) {
                if (!time_stage(stats_.batch_prof.ple_embed_ms, [&]() {
                        if (!kernels::ple_dequant_fp8(b.d_ple_fp8, shared_.w->ple.weight_scale, b.d_tmp2048,
                                                      run_m * S::kPleEmbedDim, dev_.stream, rerr)) {
                            return false;
                        }
                        if (!batch_q6_proj(shared_.w->ple_key_proj, b.d_tmp2048, b.d_tmp8192, run_m, rerr)) return false;
                        if (!batch_q6_proj(shared_.w->ple_val_proj, b.d_tmp2048, b.d_block_out, run_m, rerr)) return false;
                        if (!kernels::ple_norm_gate_conv_norm(b.d_tmp8192, b.d_R, b.d_block_out,
                                                              shared_.w->ple_norm_key, shared_.w->ple_norm_query,
                                                              shared_.w->ple_norm_conv, b.d_xn, b.d_hc_inject,
                                                              S::kHiddenSize, S::kHcCount, eps, dev_.stream, rerr, run_m)) {
                            return false;
                        }
                        return kernels::ple_dilated_conv_residual_gated_ragged(
                            b.d_desc->ple_hist_ptrs, b.d_desc->slot_tok_off, b.d_desc->slot_tok_cnt, slot_rows,
                            b.d_xn, shared_.w->ple_conv1d, b.d_block_out, b.d_hc_inject, b.d_R,
                            S::kHiddenSize, S::kHcCount, dev_.stream, rerr);
                    })) {
                    return false;
                }
                attn_xn_ready = false;
            }

            // Attention Hyper-Connection Read
            uint16_t* attn_mixed_f16 = (!dev_.blas.is_sm61()) ? b.d_x_f16 : nullptr;
            if (!batch_hc_read(lw.attn_hc, run_m, /*has_inject=*/true, attn_xn_ready, attn_mixed_f16, rerr)) {
                return false;
            }
            attn_xn_ready = false;

            if (!lw.is_qsa) {
                // GDN layer (30 layers)
                if (run_m <= 8u) {
                    if (!time_stage(stats_.batch_prof.gdn_proj_ms, [&]() {
                            return ops::gemv_q6_gdn_inputs_fused(lw.gdn_qkv, lw.gdn_z, lw.gdn_in_a, lw.gdn_in_b,
                                                                 S::kGdnValHeads, b.d_mixed, b.d_tmp8192, b.d_tmp4096,
                                                                 b.d_small_a, b.d_small_b, run_m, dev_.stream, rerr,
                                                                 attn_mixed_f16);
                        })) {
                        return false;
                    }
                } else {
                    if (!time_stage(stats_.batch_prof.gdn_proj_ms, [&]() {
                            return ops::gemv_q6_pair_wide(lw.gdn_qkv, lw.gdn_z, b.d_mixed, attn_mixed_f16,
                                                          b.d_tmp8192, b.d_tmp4096, run_m, dev_.stream, rerr);
                        })) {
                        return false;
                    }
                    if (!time_stage(stats_.batch_prof.gdn_ab_ms, [&]() {
                            return ops::gemv_bf16_pair_wide(lw.gdn_in_a, lw.gdn_in_b, b.d_mixed,
                                                            b.d_small_a, b.d_small_b, run_m, S::kGdnValHeads, S::kHiddenSize,
                                                            dev_.stream, rerr);
                        })) {
                        return false;
                    }
                }

                if (use_ragged_gdn) {
                    if (!time_stage(stats_.batch_prof.gdn_ragged_ms, [&]() {
                            kernels::RaggedGdnSlotTable tbl{};
                            tbl.state_ptrs = b.d_desc->gdn_state_ptrs[gdn_idx];
                            tbl.state_scale_ptrs = step_gdn_fp8 ? b.d_desc->gdn_scale_ptrs[gdn_idx] : nullptr;
                            tbl.conv_hist_ptrs = b.d_desc->gdn_conv_ptrs[gdn_idx];
                            tbl.slot_token_off = b.d_desc->slot_tok_off;
                            tbl.slot_token_cnt = b.d_desc->slot_tok_cnt;
                            tbl.num_slots = slot_rows;
                            tbl.state_is_fp8 = step_gdn_fp8;
                            if (!kernels::gdn_conv_silu_preprocess_ragged(
                                    tbl, b.d_tmp8192, lw.gdn_conv1d, b.d_xn,
                                    b.d_small_a, b.d_small_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                    b.d_small_a, b.d_small_b, run_m, S::kGdnQkvDim, S::kGdnKeyDim,
                                    S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, dev_.stream, rerr)) {
                                return false;
                            }
                            return kernels::gdn_recurrent_ragged(
                                tbl, b.d_xn, b.d_small_a, b.d_small_b, b.d_tmp4096,
                                run_m, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                dev_.stream, rerr, b.d_tmp4096, lw.gdn_norm, eps);
                        })) {
                        return false;
                    }
                } else {
                    // Pre-merge fallback: exact per-slot GDN conv + recurrent window on each slot's slice.
                    for (uint32_t si = 0u; si < num_slots; ++si) {
                        const uint32_t sid = batch.slots[si].slot_id;
                        const bool is0 = (sid == 0u);
                        float* conv_hist = is0 ? seq_.d_gdn_conv_hist[gdn_idx]
                                               : b.extra_slots[sid - 1u].d_gdn_conv_hist[gdn_idx];
                        void* gdn_state = is0 ? seq_.d_gdn_state[gdn_idx]
                                              : b.extra_slots[sid - 1u].d_gdn_state[gdn_idx];
                        const uint32_t off = packed_slot_off[si];
                        const uint32_t cnt = batch.slots[si].token_count;
                        if (!kernels::gdn_conv_silu_preprocess_window(
                                conv_hist,
                                b.d_tmp8192 + static_cast<size_t>(off) * S::kGdnQkvDim,
                                lw.gdn_conv1d,
                                b.d_xn + static_cast<size_t>(off) * S::kGdnQkvDim,
                                b.d_small_a + static_cast<size_t>(off) * S::kGdnValHeads,
                                b.d_small_b + static_cast<size_t>(off) * S::kGdnValHeads,
                                lw.gdn_dt_bias, lw.gdn_a_negexp,
                                b.d_small_a + static_cast<size_t>(off) * S::kGdnValHeads,
                                b.d_small_b + static_cast<size_t>(off) * S::kGdnValHeads,
                                cnt, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                eps, dev_.stream, rerr, /*write_hist=*/true)) {
                            return false;
                        }
                        if (shared_.gdn_state_fp16) {
                            if (!kernels::gdn_recurrent_window_f16(
                                    static_cast<uint16_t*>(gdn_state),
                                    b.d_xn + static_cast<size_t>(off) * S::kGdnQkvDim,
                                    b.d_small_a + static_cast<size_t>(off) * S::kGdnValHeads,
                                    b.d_small_b + static_cast<size_t>(off) * S::kGdnValHeads,
                                    b.d_tmp4096 + static_cast<size_t>(off) * S::kGdnValDim,
                                    cnt, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                    dev_.stream, rerr,
                                    b.d_tmp4096 + static_cast<size_t>(off) * S::kGdnValDim,
                                    lw.gdn_norm, eps, /*write_state=*/true,
                                    b.d_hc_gate + static_cast<size_t>(off) * S::kGdnValDim)) {
                                return false;
                            }
                        } else {
                            if (!kernels::gdn_recurrent_window(
                                    static_cast<float*>(gdn_state),
                                    b.d_xn + static_cast<size_t>(off) * S::kGdnQkvDim,
                                    b.d_small_a + static_cast<size_t>(off) * S::kGdnValHeads,
                                    b.d_small_b + static_cast<size_t>(off) * S::kGdnValHeads,
                                    b.d_tmp4096 + static_cast<size_t>(off) * S::kGdnValDim,
                                    cnt, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                    dev_.stream, rerr,
                                    b.d_tmp4096 + static_cast<size_t>(off) * S::kGdnValDim,
                                    lw.gdn_norm, eps, /*write_state=*/true,
                                    b.d_hc_gate + static_cast<size_t>(off) * S::kGdnValDim)) {
                                return false;
                            }
                        }
                    }
                }
                if (!time_stage(stats_.batch_prof.gdn_out_ms, [&]() {
                        const uint16_t* out_f16 = nullptr;
                        if (run_m > 8u && !dev_.blas.is_sm61() && lw.gdn_out.bf16_ref == nullptr && !lw.gdn_out.is_nvfp4()) {
                            if (!ops::convert_f32_to_f16_pdl(b.d_tmp4096, b.d_x_f16, run_m * S::kGdnValDim, dev_.stream, rerr)) {
                                return false;
                            }
                            out_f16 = b.d_x_f16;
                        }
                        return batch_q6_proj(lw.gdn_out, b.d_tmp4096, b.d_block_out, run_m, rerr, out_f16);
                    })) return false;
                ++gdn_idx;
            } else {
                // QSA layer (10 layers): single-launch ragged QKV prep, indexer append, Cascade Indexer, GQA decode!
                if (!time_stage(stats_.batch_prof.qsa_proj_ms, [&]() {
                        if (run_m <= 8u) {
                            return ops::gemv_q6_qsa_inputs_fused(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                                                 b.d_mixed, b.d_tmp8192, b.d_tmp512_c, b.d_tmp512_b,
                                                                 b.d_tmp512, run_m, dev_.stream, rerr, attn_mixed_f16);
                        }
                        return ops::gemv_q6_qsa4_wide(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                                      b.d_mixed, attn_mixed_f16, b.d_tmp8192, b.d_tmp512_c,
                                                      b.d_tmp512_b, b.d_tmp512, run_m, dev_.stream, rerr);
                    })) {
                    return false;
                }
                if (!time_stage(stats_.batch_prof.qsa_ragged_ms, [&]() {
                        if (!kernels::qsa_prep_qkv_rope_i8_ragged(
                                b.d_tmp8192, b.d_tmp512_c, b.d_tmp512_b, lw.qsa_q_norm, lw.qsa_k_norm,
                                b.d_hc_gate, b.d_desc->tok_pos, b.d_desc->tok_rope_delta,
                                b.d_desc->qsa_tok_kv_views[qsa_idx], run_m,
                                S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                eps, shared_.w->config.rope_theta, dev_.stream, rerr)) {
                            return false;
                        }
                        if (!kernels::qsa_indexer_append_k_ragged(
                                b.d_tmp512, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                b.d_desc->qsa_slot_idx_tail_ptrs[qsa_idx],
                                b.d_desc->qsa_slot_kv_views[qsa_idx],
                                b.d_desc->slot_pos, b.d_desc->slot_rope_delta,
                                b.d_desc->slot_tok_off, b.d_desc->slot_tok_cnt,
                                slot_rows, S::kIdxHeadDim, S::kQsaRopeDim, eps, shared_.w->config.rope_theta,
                                dev_.stream, rerr)) {
                            return false;
                        }
                        const int32_t* sel_cells = nullptr;
                        if (any_sparse) {
                            kernels::RaggedQsaSlotDesc qsa_desc{};
                            qsa_desc.slot_positions = b.d_desc->tok_pos;
                            qsa_desc.slot_rope_deltas = b.d_desc->tok_rope_delta;
                            qsa_desc.slot_shared_blocks = b.d_desc->tok_shared_blocks;
                            qsa_desc.slot_kv_views = b.d_desc->qsa_tok_kv_views[qsa_idx];
                            qsa_desc.num_slots = run_m;
                            if (!kernels::qsa_indexer_cascade_select_ragged(
                                    b.d_tmp512, S::kIdxProjOut, lw.idx_q_ln, qsa_desc,
                                    b.d_idx_scores, scores_stride, b.d_idx_cells, budget,
                                    S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim, eps,
                                    shared_.w->config.rope_theta, nullptr, dev_.stream, rerr)) {
                                return false;
                            }
                            sel_cells = b.d_idx_cells;
                        }
                        return kernels::qsa_gqa_decode_i8_gated_ragged(
                            b.d_hc_gate, b.d_tmp8192, b.d_tmp4096,
                            b.d_desc->tok_pos, b.d_desc->qsa_tok_kv_views[qsa_idx],
                            sel_cells, any_sparse ? budget : 0, run_m,
                            S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, dev_.stream, rerr);
                    })) {
                    return false;
                }
                if (!time_stage(stats_.batch_prof.qsa_out_ms, [&]() {
                        const uint16_t* out_f16 = nullptr;
                        if (run_m > 8u && !dev_.blas.is_sm61() && lw.qsa_o.bf16_ref == nullptr && !lw.qsa_o.is_nvfp4()) {
                            if (!ops::convert_f32_to_f16_pdl(b.d_tmp4096, b.d_x_f16, run_m * S::kQsaQDim, dev_.stream, rerr)) {
                                return false;
                            }
                            out_f16 = b.d_x_f16;
                        }
                        return batch_q6_proj(lw.qsa_o, b.d_tmp4096, b.d_block_out, run_m, rerr, out_f16);
                    })) return false;
                ++qsa_idx;
            }

            // Attention HC Write + MLP HC Read
            if (!time_stage(stats_.batch_prof.combine_norm_ms, [&]() {
                    return kernels::gr_post_residual_rmsnorm(b.d_R, b.d_block_out, b.d_hc_inject, lw.mlp_hc.hc_norm,
                                                             b.d_xn, S::kHiddenSize, S::kHcCount, eps, dev_.stream, rerr, run_m);
                })) {
                return false;
            }
            uint16_t* mlp_mixed_f16 = (!dev_.blas.is_sm61()) ? b.d_x_f16 : nullptr;
            if (!batch_hc_read(lw.mlp_hc, run_m, /*has_inject=*/true, /*xn_ready=*/true, mlp_mixed_f16, rerr)) {
                return false;
            }

            // Router + Shared Expert + Routed MoE
            // Keep BF16 router_gate on exact FP32-accumulate (avoids BF16-TC input truncation
            // flipping top-8 expert selection across 256 experts on wide batches!).
            if (!time_stage(stats_.batch_prof.router_gate_ms, [&]() {
                    if (lw.router_gate_q6.blocks != nullptr) {
                        return batch_q6_proj(lw.router_gate_q6, b.d_mixed, b.d_small_a, run_m, rerr, mlp_mixed_f16);
                    }
                    if (run_m > 8u) {
                        return ops::gemv_bf16_wide_exact(lw.router_gate, b.d_mixed, b.d_small_a, run_m,
                                                         S::kNumExperts, S::kHiddenSize, dev_.stream, rerr);
                    }
                    return ops::gemv_bf16_batch(lw.router_gate, b.d_mixed, b.d_small_a, run_m,
                                                S::kNumExperts, S::kHiddenSize, dev_.stream, rerr);
                })) {
                return false;
            }

            if (all_vram) {
                if (!time_stage(stats_.batch_prof.router_plan_ms, [&]() {
                        if (run_m <= 16u) {
                            return kernels::moe_router_top8_and_plan_batch(
                                b.d_small_a, b.d_router_ids, b.d_router_weights,
                                d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                                cache_base, el.slot_bytes, run_m,
                                b.d_g_unique_slots, b.d_g_unique_off, b.d_g_unique_cnt,
                                b.d_g_pair_tok, b.d_g_pair_w, b.d_num_unique_hits, dev_.stream, rerr);
                        }
                        return ops::moe_router_top8_and_plan_wide(
                            b.d_small_a, b.d_router_ids, b.d_router_weights,
                            d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                            cache_base, el.slot_bytes, run_m,
                            b.d_g_unique_slots, b.d_g_unique_off, b.d_g_unique_cnt,
                            b.d_g_pair_tok, b.d_g_pair_w, b.d_num_unique_hits, dev_.stream, rerr);
                    })) {
                    return false;
                }
                if (profile_) {
                    uint32_t nu = 0u;
                    std::string perr;
                    (void) cuda_copy_d2h(&nu, b.d_num_unique_hits, sizeof(nu), perr);
                    stats_.batch_prof.unique_experts_total += nu;
                    ++stats_.batch_prof.moe_layers_total;
                }
            }

            // Single-pass M<=32 shared expert (reads shared_gate/up/down ONCE across all run_m rows!).
            if (!time_stage(stats_.batch_prof.shared_exp_ms, [&]() {
                    return ops::shared_expert_fused_mxfp8_batch(
                        lw.shared_gate, lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                        b.d_mixed, b.d_x_f16, reinterpret_cast<uint16_t*>(b.d_tmp512),
                        b.d_tmp2048, b.d_small_b, run_m, dev_.stream, rerr,
                        /*x_f16_ready=*/(mlp_mixed_f16 != nullptr));
                })) {
                return false;
            }

            uint32_t has_gpu_mask = 0u;
            uint32_t has_cpu_mask = 0u;
            const void* cpu_out_dev = nullptr;

            if (all_vram) {
                if (!time_stage(stats_.batch_prof.routed_moe_ms, [&]() {
                        bool ran_w4a4 = false;
                        if (use_w4a4) {
                            ops::MoeRoutePlanView plan{};
                            plan.unique_slots = b.d_g_unique_slots;
                            plan.unique_off = b.d_g_unique_off;
                            plan.unique_cnt = b.d_g_unique_cnt;
                            plan.pair_tok = b.d_g_pair_tok;
                            plan.pair_w = b.d_g_pair_w;
                            plan.num_unique_dev = b.d_num_unique_hits;
                            plan.max_unique = std::min<uint32_t>(run_m * S::kTopK, S::kNumExperts);
                            plan.total_pairs = run_m * S::kTopK;

                            ops::Nvfp4ExpertLayout layout{};
                            layout.hidden_size = S::kHiddenSize;
                            layout.inter_size = S::kMoeInter;
                            layout.gate_data_off = el.gate_data_off;
                            layout.gate_scale_off = el.gate_scale_off;
                            layout.up_data_off = el.up_data_off;
                            layout.up_scale_off = el.up_scale_off;
                            layout.down_data_off = el.down_data_off;
                            layout.down_scale_off = el.down_scale_off;
                            layout.meta_off = el.meta_off;
                            layout.slot_bytes = el.slot_bytes;

                            std::string werr;
                            if (ops::w4a4_batched_moe_nvfp4_gemm(plan, layout, b.d_mixed, b.d_block_out, run_m,
                                                                 b.w4a4_vram.base(), dev_.stream, werr, /*zero_out=*/true)) {
                                ran_w4a4 = true;
                            } else if (!is_not_yet_implemented_err(werr)) {
                                rerr = werr;
                                return false;
                            }
                        }
                        if (!ran_w4a4) {
                            if (run_m > 8u) {
                                if (!ops::nvfp4_experts_batch_grouped_wide(
                                        b.d_g_unique_slots, b.d_g_unique_off, b.d_g_unique_cnt,
                                        std::min<uint32_t>(run_m * S::kTopK, S::kNumExperts),
                                        b.d_g_pair_tok, b.d_g_pair_w,
                                        b.d_mixed, b.d_moe_inter, b.d_block_out,
                                        run_m, S::kHiddenSize, S::kMoeInter,
                                        el.gate_data_off, el.gate_scale_off,
                                        el.up_data_off, el.up_scale_off,
                                        el.down_data_off, el.down_scale_off,
                                        el.meta_off, dev_.stream, rerr, /*zero_out=*/true,
                                        /*x_f16_dev=*/b.d_x_f16, /*x_f16_ready=*/(mlp_mixed_f16 != nullptr),
                                        /*num_unique_dev=*/b.d_num_unique_hits)) {
                                    return false;
                                }
                            } else {
                                if (!ops::nvfp4_experts_batch_grouped(
                                        b.d_g_unique_slots, b.d_g_unique_off, b.d_g_unique_cnt,
                                        run_m * S::kTopK, b.d_g_pair_tok, b.d_g_pair_w,
                                        b.d_mixed, b.d_moe_inter, b.d_block_out,
                                        run_m, S::kHiddenSize, S::kMoeInter,
                                        el.gate_data_off, el.gate_scale_off,
                                        el.up_data_off, el.up_scale_off,
                                        el.down_data_off, el.down_scale_off,
                                        el.meta_off, dev_.stream, rerr, /*zero_out=*/true,
                                        /*x_f16_dev=*/b.d_x_f16, /*x_f16_ready=*/(mlp_mixed_f16 != nullptr),
                                        /*num_unique_dev=*/b.d_num_unique_hits)) {
                                    return false;
                                }
                            }
                        }
                        return true;
                    })) {
                    return false;
                }
                has_gpu_mask = (run_m >= 32u) ? 0xFFFFFFFFu : ((1u << run_m) - 1u);
            } else {
                // Hybrid GPU eager multi-slot MoE (VRAM hits on GPU + RAM misses on CPU pool).
                EXTENSA_ASSERT(!in_graph);
                if (!kernels::moe_router_top8(b.d_small_a, b.d_router_ids, b.d_router_weights,
                                              dev_.stream, rerr, run_m)) {
                    return false;
                }
                if (!cuda_copy_d2h_async(b.h_router_ids, b.d_router_ids,
                                         static_cast<uint64_t>(run_m) * S::kTopK * sizeof(int32_t), dev_.stream, rerr)) {
                    return false;
                }
                if (!cuda_copy_d2h_async(b.h_router_weights, b.d_router_weights,
                                         static_cast<uint64_t>(run_m) * S::kTopK * sizeof(float), dev_.stream, rerr)) {
                    return false;
                }
                if (!cuda_copy_d2h_async(b.h_mixed, b.d_mixed,
                                         static_cast<uint64_t>(run_m) * S::kHiddenSize * sizeof(float), dev_.stream, rerr)) {
                    return false;
                }
                if (!cuda_stream_sync(dev_.stream, rerr)) return false;

                const uint8_t* host_base = shared_.w->pinned_experts.host_base();
                std::array<uint32_t, 256> hit_exp_order{};
                std::array<uint32_t, 256> miss_exp_order{};
                std::array<uint16_t, 256> hit_cnt{};
                std::array<uint16_t, 256> miss_cnt{};
                uint32_t n_u_hit = 0u, n_u_miss = 0u;
                for (uint32_t t = 0u; t < run_m; ++t) {
                    for (uint32_t k = 0u; k < S::kTopK; ++k) {
                        const uint32_t e = static_cast<uint32_t>(b.h_router_ids[t * S::kTopK + k]);
                        const uint32_t gid = l * S::kNumExperts + e;
                        const int32_t slot = expert_to_slot_[gid];
                        if (slot >= 0 && static_cast<uint32_t>(slot) < active_expert_slots_) {
                            if (hit_cnt[e] == 0u) hit_exp_order[n_u_hit++] = e;
                            ++hit_cnt[e];
                            has_gpu_mask |= (1u << t);
                        } else {
                            if (miss_cnt[e] == 0u) miss_exp_order[n_u_miss++] = e;
                            ++miss_cnt[e];
                            has_cpu_mask |= (1u << t);
                        }
                    }
                }
                std::array<uint32_t, 256> hit_cursor{};
                uint32_t h_off = 0u;
                for (uint32_t u = 0u; u < n_u_hit; ++u) {
                    const uint32_t e = hit_exp_order[u];
                    const int32_t slot = expert_to_slot_[l * S::kNumExperts + e];
                    b.h_g_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
                    b.h_g_unique_off[u] = h_off;
                    b.h_g_unique_cnt[u] = hit_cnt[e];
                    hit_cursor[e] = h_off;
                    h_off += hit_cnt[e];
                }
                const uint8_t* m_slots[256];
                uint32_t m_off[256];
                uint32_t m_cnt[256];
                uint32_t m_ptok[256];
                float m_pw[256];
                std::array<uint32_t, 256> miss_cursor{};
                uint32_t mc_off = 0u;
                for (uint32_t u = 0u; u < n_u_miss; ++u) {
                    const uint32_t e = miss_exp_order[u];
                    const uint32_t gid = l * S::kNumExperts + e;
                    if (host_base == nullptr) {
                        rerr = "Qwen4Engine::batch_step: expert miss with host arena released";
                        return false;
                    }
                    m_slots[u] = host_base + static_cast<uint64_t>(gid) * el.slot_bytes;
                    m_off[u] = mc_off;
                    m_cnt[u] = miss_cnt[e];
                    miss_cursor[e] = mc_off;
                    mc_off += miss_cnt[e];
                }
                for (uint32_t t = 0u; t < run_m; ++t) {
                    for (uint32_t k = 0u; k < S::kTopK; ++k) {
                        const uint32_t e = static_cast<uint32_t>(b.h_router_ids[t * S::kTopK + k]);
                        const float w = b.h_router_weights[t * S::kTopK + k];
                        const uint32_t gid = l * S::kNumExperts + e;
                        const int32_t slot = expert_to_slot_[gid];
                        if (slot >= 0 && static_cast<uint32_t>(slot) < active_expert_slots_) {
                            const uint32_t p = hit_cursor[e]++;
                            b.h_g_pair_tok[p] = t;
                            b.h_g_pair_w[p] = w;
                        } else {
                            const uint32_t p = miss_cursor[e]++;
                            m_ptok[p] = t;
                            m_pw[p] = w;
                        }
                    }
                }
                if (n_u_hit > 0u) {
                    if (!cuda_copy_h2d_async(b.d_g_unique_slots, b.h_g_unique_slots, 6144u, dev_.stream, rerr)) {
                        return false;
                    }
                    if (!ops::nvfp4_experts_batch_grouped(
                            b.d_g_unique_slots, b.d_g_unique_off, b.d_g_unique_cnt, n_u_hit,
                            b.d_g_pair_tok, b.d_g_pair_w, b.d_mixed, b.d_moe_inter, b.d_block_out,
                            run_m, S::kHiddenSize, S::kMoeInter,
                            el.gate_data_off, el.gate_scale_off,
                            el.up_data_off, el.up_scale_off,
                            el.down_data_off, el.down_scale_off,
                            el.meta_off, dev_.stream, rerr, /*zero_out=*/true,
                            /*x_f16_dev=*/b.d_x_f16, /*x_f16_ready=*/(mlp_mixed_f16 != nullptr))) {
                        return false;
                    }
                }
                if (n_u_miss > 0u) {
                    dev_.cpu_pool.run_grouped_misses(
                        m_slots, m_off, m_cnt, n_u_miss, m_ptok, m_pw,
                        b.h_mixed, b.h_cpu_out, run_m, S::kHiddenSize, S::kMoeInter,
                        el.gate_data_off, el.gate_scale_off,
                        el.up_data_off, el.up_scale_off,
                        el.down_data_off, el.down_scale_off,
                        el.meta_off, nullptr);
                    if (!cuda_copy_h2d_async(b.d_tmp8192, b.h_cpu_out,
                                             static_cast<uint64_t>(run_m) * S::kHiddenSize * sizeof(float),
                                             dev_.stream, rerr)) {
                        return false;
                    }
                    cpu_out_dev = b.d_tmp8192;
                }
            }

            // Fused MoE combine + HC post-residual + next layer RMSNorm
            const float* next_gamma = nullptr;
            if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
                next_gamma = shared_.w->layers[l + 1u].attn_hc.hc_norm;
                attn_xn_ready = true;
            } else if (l + 1u == S::kNumLayers && !logit_rows.empty()) {
                next_gamma = shared_.w->final_hc_mixer.hc_norm;
                attn_xn_ready = true;
            } else {
                attn_xn_ready = false;
            }
            if (!time_stage(stats_.batch_prof.combine_norm_ms, [&]() {
                    return kernels::moe_combine_post_residual_rmsnorm(
                        b.d_R, b.d_block_out, b.d_tmp2048, b.d_small_b,
                        cpu_out_dev, has_gpu_mask, has_cpu_mask, b.d_hc_inject,
                        next_gamma, next_gamma ? b.d_xn : nullptr,
                        S::kHiddenSize, S::kHcCount, eps, run_m, dev_.stream, rerr, /*cpu_out_f16=*/false);
                })) {
                return false;
            }
        }

        // Fused sampling tail inside the bucketed CUDA graph over all bucket rows (padded rows are ignored):
        // mode 2 = lm_head argmax (greedy), mode 1 = exact GPU top-64 (stochastic rollouts).
        if (in_graph && graph_tail_mode != 0u) {
            uint16_t* final_mixed_f16 = (!dev_.blas.is_sm61()) ? b.d_x_f16 : nullptr;
            if (!batch_hc_read(shared_.w->final_hc_mixer, run_m, /*has_inject=*/false,
                               /*xn_ready=*/true, final_mixed_f16, rerr)) {
                return false;
            }
            if (graph_tail_mode == 2u) {
                return ops::gemv_q6_lmhead_argmax_b32(lmh, b.d_mixed, final_mixed_f16, run_m,
                                                      b.d_lm_scratch, b.d_argmax_ids, dev_.stream, rerr);
            }
            return run_lmhead_topk(run_m, final_mixed_f16, rerr);
        }
        return true;
    };

    // 7. Execute: bucketed CUDA graph (slot-agnostic key) or eager.
    bool tail_done = false;
    if (graph_eligible) {
        BatchRuntimeState::BatchGraphKey gkey{};
        gkey.bucket = bucket;
        gkey.scores_stride = scores_stride;
        gkey.tail_mode = graph_tail_mode;
        gkey.q4_kv = shared_.q4_kv;
        gkey.gdn_fp8 = step_gdn_fp8;
        gkey.use_w4a4 = use_w4a4;
        gkey.any_sparse = any_sparse;
        gkey.pdl_active = pdl_enabled();
        gkey.idx_scores_ptr = any_sparse ? static_cast<const void*>(b.d_idx_scores) : nullptr;
        gkey.stream = dev_.stream;

        BatchRuntimeState::BatchGraphEntry* hit = nullptr;
        for (auto& g : b.graphs) {
            if (g.key == gkey) {
                hit = &g;
                break;
            }
        }
        if (hit == nullptr) {
            void* exec = nullptr;
            std::string cap_err;
            bool captured = false;
            if (cuda_stream_begin_capture(dev_.stream, cap_err)) {
                if (run_40_layers(/*in_graph=*/true, cap_err) &&
                    cuda_stream_end_capture_instantiate(dev_.stream, exec, cap_err)) {
                    captured = true;
                } else {
                    std::string rec_err;
                    (void) cuda_stream_recover_capture(dev_.stream, rec_err);
                    exec = nullptr;
                }
            }
            if (captured) ++b.graph_captures;
            BatchRuntimeState::BatchGraphEntry entry{gkey, exec, ++b.graph_lru_tick, /*capture_failed=*/!captured};
            if (b.graphs.size() >= kBatchGraphCacheCap) {
                auto victim = std::min_element(b.graphs.begin(), b.graphs.end(),
                                               [](const auto& a, const auto& c) { return a.lru_tick < c.lru_tick; });
                if (victim->exec != nullptr) cuda_graph_exec_destroy(victim->exec);
                *victim = entry;
                hit = &(*victim);
            } else {
                b.graphs.push_back(entry);
                hit = &b.graphs.back();
            }
        }
        if (hit->exec != nullptr && !hit->capture_failed) {
            hit->lru_tick = ++b.graph_lru_tick;
            if (!cuda_graph_launch(hit->exec, dev_.stream, err)) return false;
            extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::qwen4_batch_graph_replay);
            tail_done = (graph_tail_mode != 0u);
        } else {
            if (!run_40_layers(/*in_graph=*/false, err)) return false;
        }
    } else {
        if (!run_40_layers(/*in_graph=*/false, err)) return false;
    }

    // 8. Final HC mixer, lm_head, grammar masking, sampling & logprobs.
    out.sampled_tokens.assign(num_slots, -1);
    if (out.want_logprobs) out.sampled_logprobs.assign(num_slots, 0.0f);
    if (out.top_logprobs_k > 0u) out.top_logprobs.assign(num_slots, {});

    const uint32_t L = static_cast<uint32_t>(logit_rows.size());
    if (L > 0u) {
        uint16_t* final_mixed_f16 = (!dev_.blas.is_sm61()) ? b.d_x_f16 : nullptr;
        if (!tail_done) {
            // Compact the logit rows' post-layer-39 RMSNorm vectors to [0, L) when they are not already there.
            bool contiguous_xn = true;
            for (uint32_t k = 0u; k < L; ++k) contiguous_xn = contiguous_xn && (logit_rows[k].second == k);
            if (!contiguous_xn) {
                for (uint32_t k = 0u; k < L; ++k) {
                    if (!cuda_copy_d2d_async(b.d_tmp8192 + static_cast<size_t>(k) * S::kHcStreamDim,
                                             b.d_xn + static_cast<size_t>(logit_rows[k].second) * S::kHcStreamDim,
                                             static_cast<uint64_t>(S::kHcStreamDim) * sizeof(float), dev_.stream, err)) {
                        return false;
                    }
                }
                if (!cuda_copy_d2d_async(b.d_xn, b.d_tmp8192,
                                         static_cast<uint64_t>(L) * S::kHcStreamDim * sizeof(float), dev_.stream, err)) {
                    return false;
                }
            }
            if (!batch_hc_read(shared_.w->final_hc_mixer, L, /*has_inject=*/false,
                               /*xn_ready=*/true, final_mixed_f16, err, /*is_final_hc=*/true)) {
                return false;
            }
            if (tail_mode == 2u) {
                const bool ok = time_stage(stats_.batch_prof.lm_head_ms, [&]() {
                    return (L >= 2u)
                        ? ops::gemv_q6_lmhead_argmax_b32(lmh, b.d_mixed, final_mixed_f16, L, b.d_lm_scratch,
                                                         b.d_argmax_ids, dev_.stream, err)
                        : ops::gemv_q6_lmhead_argmax_batch(lmh, b.d_mixed, 1u, b.d_lm_scratch, b.d_argmax_ids,
                                                           dev_.stream, err);
                });
                if (!ok) return false;
            } else if (tail_mode == 1u) {
                if (!time_stage(stats_.batch_prof.lm_head_ms, [&]() { return run_lmhead_topk(L, final_mixed_f16, err); })) return false;
            }
        }

        if (tail_mode == 2u) {
            if (!cuda_copy_d2h_async(b.h_argmax_ids, b.d_argmax_ids, static_cast<uint64_t>(L) * sizeof(int32_t),
                                     dev_.stream, err)) {
                return false;
            }
            if (!cuda_stream_sync(dev_.stream, err)) return false;
            for (uint32_t k = 0u; k < L; ++k) out.sampled_tokens[logit_rows[k].first] = b.h_argmax_ids[k];
        } else if (tail_mode == 1u) {
            // ~16 KiB D2H at C=32 instead of 32 x 248K-float logit rows.
            const uint64_t n = static_cast<uint64_t>(L) * kBatchTopK;
            if (!cuda_copy_d2h_async(b.h_topk_ids, b.d_topk_ids, n * sizeof(int32_t), dev_.stream, err) ||
                !cuda_copy_d2h_async(b.h_topk_vals, b.d_topk_vals, n * sizeof(float), dev_.stream, err)) {
                return false;
            }
            if (!cuda_stream_sync(dev_.stream, err)) return false;
            std::array<std::pair<float, int32_t>, kBatchTopK> cand{};
            for (uint32_t k = 0u; k < L; ++k) {
                const uint32_t si = logit_rows[k].first;
                const auto& sd = batch.slots[si];
                const SamplingParams& sp = slot_sampling(sd);
                for (uint32_t i = 0u; i < kBatchTopK; ++i) {
                    cand[i] = {b.h_topk_vals[static_cast<size_t>(k) * kBatchTopK + i],
                               b.h_topk_ids[static_cast<size_t>(k) * kBatchTopK + i]};
                }
                std::sort(cand.begin(), cand.end(), cand_better);
                if (sp.temperature <= 0.0f) {
                    out.sampled_tokens[si] = cand[0].second;
                } else {
                    const int32_t pos_after = slot_pos(sd.slot_id) + static_cast<int32_t>(sd.token_count);
                    const uint32_t lim = sampler_eff_k(sp, S::kVocabSize, /*grammar_cap=*/false);
                    out.sampled_tokens[si] = philox_draw_sorted(cand.data(), lim, sp, pos_after);
                }
            }
        } else {
            // Full logits path (logprobs / grammar / repetition penalty), tiled <= 8 rows on all-VRAM.
            const uint32_t tile_cap = all_vram ? std::min<uint32_t>(L, 8u) : 1u;
            if (!b.ensure_logits_buf(tile_cap, err)) return false;
            const uint32_t mask_words = ops::grammar_bitmask_words(S::kVocabSize);
            std::array<bool, 8> row_gpu_masked{};

            for (uint32_t off = 0u; off < L; off += tile_cap) {
                const uint32_t cur = std::min<uint32_t>(tile_cap, L - off);
                if (!batch_q6_proj(lmh, b.d_mixed + static_cast<size_t>(off) * S::kHiddenSize, b.d_logits, cur, err,
                                   final_mixed_f16 ? (final_mixed_f16 + static_cast<size_t>(off) * S::kHiddenSize)
                                                   : nullptr)) {
                    return false;
                }

                // Per-row GPU grammar bitmask: a row whose bitmask cannot be filled keeps a null pointer and is
                // enforced on the host with is_token_allowed instead.
                row_gpu_masked.fill(false);
                bool any_grammar = false;
                for (uint32_t j = 0u; j < cur; ++j) {
                    const auto& sd = batch.slots[logit_rows[off + j].first];
                    const auto* gr = static_cast<const server::JsonGrammarRunner*>(sd.grammar_handle);
                    if (gr != nullptr && gr->is_active() && !gr->is_complete()) any_grammar = true;
                }
                if (any_grammar && b.grammar_gpu_probe != BatchRuntimeState::ProbeState::Unavailable) {
                    if (!b.ensure_grammar_buf(cur, err)) return false;
                    b.h_grammar_masks.assign(static_cast<size_t>(cur) * mask_words, 0xFFFFFFFFu);
                    b.h_grammar_ptrs.assign(cur, nullptr);
                    bool any_mask = false;
                    for (uint32_t j = 0u; j < cur; ++j) {
                        const auto& sd = batch.slots[logit_rows[off + j].first];
                        const auto* gr = static_cast<const server::JsonGrammarRunner*>(sd.grammar_handle);
                        if (gr == nullptr || !gr->is_active() || gr->is_complete()) continue;
                        uint32_t* row_m = b.h_grammar_masks.data() + static_cast<size_t>(j) * mask_words;
                        if (gr->fill_allowed_bitmask(row_m, mask_words)) {
                            b.h_grammar_ptrs[j] = b.d_grammar_masks + static_cast<size_t>(j) * mask_words;
                            row_gpu_masked[j] = true;
                            any_mask = true;
                        }
                    }
                    if (any_mask) {
                        if (!cuda_copy_h2d_async(b.d_grammar_masks, b.h_grammar_masks.data(),
                                                 static_cast<uint64_t>(cur) * mask_words * sizeof(uint32_t),
                                                 dev_.stream, err) ||
                            !cuda_copy_h2d_async(b.d_grammar_ptrs, b.h_grammar_ptrs.data(),
                                                 static_cast<uint64_t>(cur) * sizeof(const uint32_t*),
                                                 dev_.stream, err)) {
                            return false;
                        }
                        std::string gerr;
                        if (ops::apply_grammar_bitmask_batch(b.d_logits, b.d_grammar_ptrs, cur, S::kVocabSize,
                                                             dev_.stream, gerr)) {
                            b.grammar_gpu_probe = BatchRuntimeState::ProbeState::Available;
                        } else if (is_not_yet_implemented_err(gerr)) {
                            b.grammar_gpu_probe = BatchRuntimeState::ProbeState::Unavailable;
                            row_gpu_masked.fill(false);
                        } else {
                            err = gerr;
                            return false;
                        }
                    }
                }

                b.h_logits_tile.resize(static_cast<size_t>(cur) * S::kVocabSize);
                if (!cuda_copy_d2h_async(b.h_logits_tile.data(), b.d_logits,
                                         static_cast<uint64_t>(cur) * S::kVocabSize * sizeof(float), dev_.stream, err)) {
                    return false;
                }
                if (!cuda_stream_sync(dev_.stream, err)) return false;

                for (uint32_t j = 0u; j < cur; ++j) {
                    const uint32_t si = logit_rows[off + j].first;
                    const auto& sd = batch.slots[si];
                    const int32_t pos_after = slot_pos(sd.slot_id) + static_cast<int32_t>(sd.token_count);
                    const float* src_row = b.h_logits_tile.data() + static_cast<size_t>(j) * S::kVocabSize;
                    b.h_row_logits.assign(src_row, src_row + S::kVocabSize);
                    const bool traced = row_traced(sd);
                    const bool want_lp = out.want_logprobs && traced;
                    const uint32_t top_k = traced ? out.top_logprobs_k : 0u;
                    float lp = 0.0f;
                    std::vector<std::pair<int32_t, float>> top_lp;
                    const int32_t tok = sample_full_row_host(b.h_row_logits, sd, pos_after, traced, want_lp, top_k,
                                                             row_gpu_masked[j], lp, top_lp, b.ids_scratch,
                                                             b.mass_scratch, b.top_scratch);
                    out.sampled_tokens[si] = tok;
                    if (out.want_logprobs) out.sampled_logprobs[si] = lp;
                    if (out.top_logprobs_k > 0u) out.top_logprobs[si] = std::move(top_lp);
                    const auto* gr = static_cast<const server::JsonGrammarRunner*>(sd.grammar_handle);
                    if (gr != nullptr && gr->is_active() && !gr->is_complete() && tok >= 0) {
                        const_cast<server::JsonGrammarRunner*>(gr)->prefetch_next_bitmask_async(tok);
                    }
                }
            }
        }
    } else {
        // Prefill-only batch (no slot requested logits): sync before advancing host state.
        if (!cuda_stream_sync(dev_.stream, err)) return false;
    }

    // 9. Slot 0 never leaves batch_step on FP8 GDN state: the untouched single-user forward_token /
    //    forward_chunk / speculative paths read seq_.d_gdn_state directly, so it is written back to FP16 here
    //    (re-quantized on the next FP8 step; ~2x30 MiB of traffic per step, only while slot 0 is batched at C>=16).
    if (step_gdn_fp8 && slot0_participates) {
        if (!time_stage(stats_.batch_prof.slot0_fp8_conv_ms, [&]() { return batch_slot0_gdn_to_f16(err); })) return false;
    }
    if (profile_) ++stats_.batch_prof.steps;

    // 10. Advance each slot's position, n-gram predecessors and token history.
    for (uint32_t si = 0u; si < num_slots; ++si) {
        const auto& sd = batch.slots[si];
        const uint32_t sid = sd.slot_id;
        if (sid == 0u) {
            seq_.pos += static_cast<int32_t>(sd.token_count);
            seq_.prev_tok1 = next_prev1[si];
            seq_.prev_tok2 = next_prev2[si];
            const size_t old_hist = seq_.history_tokens.size();
            for (uint32_t k = 0u; k < sd.token_count; ++k) {
                seq_.history_tokens.push_back(batch.token_ids[sd.token_offset + k]);
            }
            ngram_index_range(old_hist, seq_.history_tokens.size());
        } else {
            auto& es = b.extra_slots[sid - 1u];
            es.pos += static_cast<int32_t>(sd.token_count);
            es.prev_tok1 = next_prev1[si];
            es.prev_tok2 = next_prev2[si];
            for (uint32_t k = 0u; k < sd.token_count; ++k) {
                es.history_tokens.push_back(batch.token_ids[sd.token_offset + k]);
            }
        }
    }
    stats_.tokens_processed += total_tokens;
    extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::qwen4_batch_step);
    return true;
}

bool Qwen4Engine::lora_hotswap(const LoraSwapRequest& req, LoraSwapResult& out, std::string& err) {
    assert_gpu_owner_thread();
    if (shared_.w == nullptr) {
        err = "Qwen4Engine::lora_hotswap: engine not initialized";
        return false;
    }
    if (!sync_commit_stream(err)) return false;
    if (!cuda_stream_sync(dev_.stream, err)) return false;
    dev_.decode_graphs.invalidate_graphs();
    if (batch_) batch_->invalidate_graphs();
    clear_prefix_cache(/*clear_disk=*/false);
    return shared_.w->hotswap_lora(req, out, dev_.stream, err);
}

}  // namespace extensa::models::qwen4_moe
