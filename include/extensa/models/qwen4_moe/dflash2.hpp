#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

struct DFlash2Config {
    uint32_t num_hidden_layers{5};
    uint32_t hidden_size{2048};
    uint32_t intermediate_size{6144};
    uint32_t vocab_size{248320};
    uint32_t num_attention_heads{16};
    uint32_t num_key_value_heads{2};
    uint32_t head_dim{128};
    uint32_t sliding_window{2048};
    bool is_causal{true};
    float rms_norm_eps{1e-6f};
    double rope_theta{1e7};

    uint32_t block_size{8};
    int32_t mask_token_id{248077};
    uint32_t conv_kernel_size{2};
    uint32_t conv_group_size{16};
    uint32_t selector_rank{256};
    uint32_t selector_top_k{16};
    std::vector<uint32_t> target_layer_ids;
};

struct DFlash2LayerWeights {
    ops::Nvfp4Matrix q;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Q6Matrix kv;        // Fused Q6_32 K+V [512, 2048] (single 32-CTA launch vs 2x16!)
    ops::Nvfp4Matrix o;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Nvfp4Matrix gate;   // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix up;     // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix down;   // Four-over-Six NVFP4 [2048, 6144]
    ops::Q6Matrix conv_a;    // Q6_32 [4 * groups, hidden]
    ops::Q6Matrix conv_f;    // Q6_32 [4 * groups, hidden]
    float* input_ln{nullptr};
    float* post_ln{nullptr};
    float* q_norm{nullptr};
    float* k_norm{nullptr};
    float* base_a{nullptr};  // [4, hidden]
    float* base_f{nullptr};  // [4, hidden]
};

// DFlash2 block-diffusion speculative drafter (RadixArk/Qwen4-35B-A3B-Dflash2).
// Optimized for 8 GB VRAM:
//   - Linear projections quantized to FP8-E4M3 (~258 MiB VRAM)
//   - 5-layer sliding-window BF16 KV ring (~10.3 MiB VRAM)
//   - Rank-256 selector codebooks kept in host RAM (0 MiB VRAM; reads ~60 KB/round in ~20 us!)
struct DraftPosDist {
    static constexpr uint32_t kMaxK = 64u;
    int32_t ids[kMaxK]{};
    float probs[kMaxK]{};
    int32_t raw_ids[kMaxK]{};
    float raw_scores[kMaxK]{};
    uint32_t count{0};
    uint32_t raw_count{0};
    float entropy{0.0f};
    uint32_t pad{0};
};

struct alignas(16) DraftStochParams {
    uint64_t seed{42ull};
    int32_t base_pos{0};
    float target_temp{0.7f};
    float top_p{0.95f};
    uint32_t eff_k{40u};
    float rep_penalty{1.0f};
    uint32_t n_pen{0u};
    float beta_low_h{0.75f};
    float beta_high_h{0.85f};
    float fixed_mult{0.0f};  // > 0 overrides adaptive beta_low_h/beta_high_h
    uint32_t pad[5]{};
};

// Phase 10A: Closed-Form Online Speculative Draft-Width Cost Model (EXTENSA_SPEC_COST_MODEL=1/0, default 1).
// Tracks live EMA per-slot conditional acceptance probabilities sigma[j] (calibrated against drafter probs)
// and measured step costs (fixed overhead D + fixed GPU verify cost + sublinear CPU MoE miss slope + N=8 TC stair).
// Picks W* = v* + 1 maximizing E[accepted(v) + 1] / (D + V(v + 1)).
struct SpecCostModel {
    static constexpr uint32_t kMaxSlots = 15u;
    static constexpr uint32_t kTcTileN = 8u;

    float sigma[kMaxSlots]{};
    float draft_p_ema[kMaxSlots]{};
    uint32_t slot_obs[kMaxSlots]{};

    float draft_overhead_ms{2.8f};
    float verify_fixed_ms{14.0f};
    float verify_var_unit_ms{2.2f};
    uint32_t cost_obs{0u};

    SpecCostModel();
    void reset_acceptance();
    void reset_all();

    static bool enabled();

    float predict_step_ms(uint32_t W) const;
    float calibrated_slot_prob(uint32_t j, float raw_p) const;
    uint32_t choose_verify_window(const float* draft_probs,
                                  uint32_t max_V,
                                  uint32_t min_V = 3u,
                                  bool stochastic = false) const;
    void observe_round(uint32_t W_verified,
                       uint32_t n_draft_verify,
                       uint32_t matched_drafts,
                       const float* draft_probs,
                       float draft_plus_commit_ms,
                       float verify_ms,
                       float cpu_miss_ms,
                       bool update_acceptance = true);
};

// Phase 10B: Rejected-row target argmax state for opt-in ReAnchor (EXTENSA_DFLASH_REANCHOR=1/0, default 0).
struct ReAnchorState {
    static constexpr uint32_t kMaxRej = 15u;
    int32_t rej_tokens[kMaxRej]{};
    int32_t rej_argmax[kMaxRej]{};
    uint32_t rej_count{0u};
    int32_t bonus_anchor{-1};

    void clear() {
        rej_count = 0u;
        bonus_anchor = -1;
    }
    static bool enabled();
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load config.json + model.safetensors from `dflash_dir`.
    bool load(const std::string& dflash_dir, std::string& err);
    void release();

    // Reset sliding-window KV ring (zeroes ring buffer).
    bool reset(void* stream, std::string& err);

    // Return tap slot [0..num_targets-1] if target layer `layer_idx` is tapped, else -1.
    int tap_slot(uint32_t layer_idx) const;

    // Record target taps from HC streams R_dev [batch, 4, hidden] into internal d_taps_ at `slot`.
    bool record_tap(const float* R_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from pre-mixed HC attention input mixed_dev [batch, hidden] into internal d_taps_ at `slot`.
    bool record_tap_mixed(const float* mixed_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from mixed_dev [batch, hidden] into an external buffer `dst_taps_dev [batch, NT, H]` at `slot`.
    bool record_tap_mixed_to(const float* mixed_dev, float* dst_taps_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);

    // Commit `count` recorded tap rows [0..count-1] (or [0, branch_b_start .. branch_b_start+count-2] when
    // branch_b_start > 0) at sequence positions [pos0 .. pos0+count-1] into KV ring.
    bool commit(uint32_t count, int32_t pos0, void* stream, std::string& err, uint32_t branch_b_start = 0u);
    // Commit `count` (<= 32) tap rows from an external device buffer `[count, NT, H]` into KV ring.
    bool commit_from_taps(const float* taps_dev, uint32_t count, int32_t pos0, void* stream, std::string& err);

    // Run 8-token parallel draft starting from `anchor_tok` at position `pos`,
    // writing `block_size - 1` (7) speculative draft token IDs to `out_draft`
    // and optional marginal probabilities `exp(cand_lp)` to `out_probs` (for adaptive verify window!).
    // When `draft_temp > 0.0f && out_dists != nullptr`, samples stochastic drafts from the conditional
    // top-16 distribution q(·; T, top_p) using Philox4x32-10 and populates `out_dists[0..B-2]` for
    // exact lossless Leviathan-Chen speculative rejection sampling (min(1, p/q) + max(0, p-q)).
    bool draft(int32_t anchor_tok,
               int32_t pos,
               const Qwen4Weights& target_w,
               float* d_logits_buf,
               void* stream,
               int32_t* out_draft,
               std::string& err,
               float* out_probs = nullptr,
               DraftPosDist* out_dists = nullptr,
               float draft_temp = 0.0f,
               float draft_top_p = 1.0f,
               uint64_t draft_seed = 42ull,
               uint32_t target_top_k = 40u,
               float rep_penalty = 1.0f,
               const int32_t* pen_ids_dev = nullptr,
               const uint32_t* pen_counts_dev = nullptr,
               uint32_t n_pen = 0u,
               float beta_low_h = 0.75f,
               float beta_high_h = 0.85f,
               float fixed_mult = 0.0f,
               bool* out_gpu_stoch_used = nullptr,
               int32_t* out_pos0_alt_tok = nullptr,
               float* out_pos0_alt_prob = nullptr);

    const DraftPosDist* draft_dists_dev() const { return d_draft_dists_; }

    // Phase 10A online speculative draft-width cost models (separate acceptance EMAs for greedy vs stochastic).
    SpecCostModel& cost_model(bool stochastic) { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    const SpecCostModel& cost_model(bool stochastic) const { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }

    // Phase 10B opt-in rejected-row re-anchor state and Markov Branch-B continuation from last draft().
    ReAnchorState& reanchor_state() { return reanchor_state_; }
    const ReAnchorState& reanchor_state() const { return reanchor_state_; }
    uint32_t last_pos0_alt_cont(int32_t out_ids[2], float out_probs[2]) const {
        if (out_ids) { out_ids[0] = last_alt_cont_[0]; out_ids[1] = last_alt_cont_[1]; }
        if (out_probs) { out_probs[0] = last_alt_cont_probs_[0]; out_probs[1] = last_alt_cont_probs_[1]; }
        return last_alt_cont_len_;
    }

    // Save/restore the compact ~10.3 MiB KV ring for server prefix-caching checkpoints.
    bool save_ring_checkpoint(std::vector<uint8_t>& out_bytes, void* stream, std::string& err) const;
    bool restore_ring_checkpoint(const std::vector<uint8_t>& bytes, void* stream, std::string& err);
    uint64_t ring_checkpoint_bytes() const { return loaded_ ? ring_total_bytes_ : 0ull; }

    // 0 = full 248K vocab; otherwise prune draft lm_head to [0..limit) + dynamic 1024-token supplement (64 specials + 1024 context).
    void set_draft_vocab_limit(uint32_t limit);
    uint32_t draft_vocab_limit() const { return draft_vocab_limit_; }
    void reset_supplement();
    void add_supplement_tokens(const int32_t* ids, uint32_t count);
    bool in_supplement(int32_t tok) const;
    uint32_t supplement_count() const { return supp_count_; }
    bool using_gpu_selector() const { return use_gpu_selector_; }

    const DFlash2Config& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }
    uint32_t block_size() const { return cfg_.block_size; }
    uint32_t num_draft_tokens() const { return cfg_.block_size > 0 ? cfg_.block_size - 1u : 0u; }
    uint64_t vram_bytes() const { return weights_vram_.used() + runtime_vram_.used(); }
    double load_sec() const { return load_sec_; }

    static constexpr uint32_t kMaxTapBatch = 32;
    static constexpr uint32_t kSpecialBase = 248044;
    static constexpr uint32_t kSpecialCount = 64;
    static constexpr uint32_t kMaxDynamicSuppTokens = 1024;
    static constexpr uint32_t kMaxSuppTokens = kSpecialCount + kMaxDynamicSuppTokens;  // 1088 (<= kTopkChunk=2048)
    static constexpr uint32_t kDefaultDraftVocabLimit = 40960u;

private:
    struct DraftGraphEntry {
        void* exec{nullptr};
        const void* lm_head{nullptr};
        uint32_t eff_vocab{0};
        const void* logits{nullptr};
        const void* stream{nullptr};
        bool gpu_sel{false};
        bool stochastic{false};
        bool pdl_active{false};
        bool reanchor{false};
        const void* pen_ids{nullptr};
        const void* pen_counts{nullptr};
    };

    DFlash2Config cfg_{};
    bool loaded_{false};
    double load_sec_{0.0};
    uint32_t ring_cap_{2112};

    VramArena weights_vram_;
    VramArena runtime_vram_;

    ops::Q6Matrix fc_;
    ops::Q6Matrix sel_h_;
    float* hidden_norm_{nullptr};
    float* norm_{nullptr};
    std::vector<DFlash2LayerWeights> layers_;

    // Selector codebooks kept in host RAM (0 MiB VRAM!):
    // Prefer GPU-mapped pinned RAM so the GPU lazy selector reads ~60 KB/round directly inside draft_graph_exec_!
    // Falls back gracefully to pageable host vectors + CPU selector on low-RAM machines.
    void* h_pred_cb_mapped_{nullptr};
    void* d_pred_cb_mapped_{nullptr};
    void* h_succ_cb_mapped_{nullptr};
    void* d_succ_cb_mapped_{nullptr};
    bool use_gpu_selector_{false};
    std::vector<uint16_t> host_pred_cb_;  // Fallback BF16 [vocab, rank]
    std::vector<uint16_t> host_succ_cb_;  // Fallback BF16 [vocab, rank]

    // Contiguous BF16 sliding-window KV ring (zeroed/checkpointed as one slab)
    uint8_t* d_ring_base_{nullptr};
    uint64_t ring_total_bytes_{0};
    std::vector<uint16_t*> d_ring_k_;
    std::vector<uint16_t*> d_ring_v_;

    // Device scratch buffers
    float* d_taps_{nullptr};      // [kMaxTapBatch, num_targets * hidden]
    float* d_ctx_raw_{nullptr};   // [kMaxTapBatch, hidden]
    float* d_ctx_{nullptr};       // [kMaxTapBatch, hidden]
    float* d_kvb_{nullptr};       // [kMaxTapBatch, 2 * kv_dim] (fused K+V output)

    uint16_t* d_emb_bf16_{nullptr};  // [block, hidden]
    float* d_x_{nullptr};            // [block, hidden]
    float* d_xn_{nullptr};           // [block, hidden]
    float* d_bh_{nullptr};           // [block, hidden]
    float* d_dyn_{nullptr};          // [block, 4 * groups]
    float* d_q_{nullptr};            // [block, q_dim]
    float* d_qo_{nullptr};           // [block, q_dim]
    float* d_ao_{nullptr};           // [block, q_dim]
    float* d_tmp_{nullptr};          // [block, hidden]
    float* d_gate_{nullptr};         // [block, ff]
    float* d_up_{nullptr};           // [block, ff]
    float* d_mlp_h_{nullptr};        // [block, ff]
    float* d_sel_h_out_{nullptr};    // [block, rank]
    int32_t* d_cand_ids_{nullptr};   // [block, 64]
    float* d_cand_lp_{nullptr};      // [block, 64]
    float* d_cand_lse_{nullptr};     // [block]
    DraftStochParams* d_stoch_params_{nullptr};
    DraftPosDist* d_draft_dists_{nullptr};  // [16]
    float* d_topk_scratch_{nullptr}; // 2-stage shared-memory topk_logprobs scratch (~160 KB)

    // Small pinned host staging for async D2H/H2D
    void* h_pinned_{nullptr};
    uint16_t* h_emb_{nullptr};
    int32_t* h_cand_ids_{nullptr};
    float* h_cand_lp_{nullptr};
    float* h_cand_lse_{nullptr};
    float* h_sel_h_{nullptr};
    DraftStochParams* h_stoch_params_{nullptr};
    int32_t* h_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* d_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* h_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* h_supp_count_{nullptr};  // [1]
    int32_t* d_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* d_supp_count_{nullptr};  // [1]
    int32_t* h_out_draft_{nullptr};    // [16] followed immediately by float h_out_probs_[16]
    float* h_out_probs_{nullptr};      // [16]
    int32_t* d_out_draft_{nullptr};    // [16] followed immediately by float d_out_probs_[16]
    float* d_out_probs_{nullptr};      // [16]

    // Dynamic per-sequence supplement state (specials + prompt/history tokens >= draft_vocab_limit_)
    std::vector<uint8_t> supp_bitset_;
    uint32_t supp_count_{0};
    uint32_t supp_ring_cursor_{kSpecialCount};
    bool supp_dirty_{true};

    // Cached CUDA Graphs for up to 8 (eff_vocab, selector_mode, pdl) configurations (instant switching, zero recapture!)
    std::vector<DraftGraphEntry> draft_graphs_;
    const void* mask_init_emb_key_{nullptr};
    uint32_t draft_vocab_limit_{kDefaultDraftVocabLimit};  // Pruned [0..40960) + dynamic 1024-token supplement
    float* d_sp_logits_{nullptr};                          // [block, kMaxSuppTokens] dynamic supplement logits scratch

    // Phase 10A online cost models & Phase 10B opt-in re-anchor / Markov Branch-B continuation state
    SpecCostModel cost_model_greedy_{};
    SpecCostModel cost_model_stoch_{};
    ReAnchorState reanchor_state_{};
    int32_t last_alt_cont_[2]{-1, -1};
    float last_alt_cont_probs_[2]{0.0f, 0.0f};
    uint32_t last_alt_cont_len_{0u};
};

// CUDA kernels used by DFlash2Drafter (also exported for unit testing).
namespace dflash2_kernels {

// Mean of 4 HC streams: taps[b, slot * H + d] = 0.25f * sum_{c=0..3} R[b, c, d].
bool tap_mean_4stream(const float* R_dev,
                      float* taps_dev,
                      uint32_t batch,
                      uint32_t num_slots,
                      uint32_t slot,
                      uint32_t hidden,
                      void* stream,
                      std::string& err);

bool tap_copy_mixed(const float* mixed_dev,
                    float* taps_dev,
                    uint32_t batch,
                    uint32_t num_slots,
                    uint32_t slot,
                    uint32_t hidden,
                    void* stream,
                    std::string& err);

// Convert BF16 [count] -> FP32 [count].
bool bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t count, void* stream, std::string& err);

// Fused BF16->FP32 unpack + RMSNorm: writes FP32 residual to `out_f32` and RMSNorm(out_f32)*w to `out_norm`.
bool bf16_to_f32_rmsnorm(const uint16_t* in_bf16,
                         const float* w_dev,
                         float* out_f32,
                         float* out_norm,
                         uint32_t rows,
                         uint32_t cols,
                         float eps,
                         void* stream,
                         std::string& err);

// Standard RMSNorm (NO +1.0f): out[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * weight[d].
bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err);

// In-place residual add: dst[i] += src[i].
bool add_inplace(float* dst_dev, const float* src_dev, uint32_t count, void* stream, std::string& err);

// DFlash2 two-tap grouped dynamic convolution along a block's rows:
//   out[t, c] = (base[0, c] + dyn[t, c / group]) * x[t, c]
//             + (t > 0 ? (base[1, c] + dyn[t, groups + c / group]) * x[t - 1, c] : 0)
bool dyn_conv2(const float* x_dev,
               const float* dyn_dev,
               uint32_t ld_dyn,
               const float* base_dev,
               float* out_dev,
               uint32_t T,
               uint32_t H,
               uint32_t group,
               void* stream,
               std::string& err);

// Fused DFlash2 post-block dyn_conv2 + in-place residual add + next RMSNorm in ONE launch!
// Updates resid_inout_dev[t, :] += conv_out[t, :] for t in [out_row_start..T) and writes
// xn_out_dev[t - out_row_start, :] = RMSNorm(resid_inout_dev[t, :]) * ln_w_dev.
bool dyn_conv2_add_rmsnorm(const float* x_conv_dev,
                           const float* dyn_dev,
                           uint32_t ld_dyn,
                           const float* base_dev,
                           float* resid_inout_dev,
                           const float* ln_w_dev,
                           float* xn_out_dev,
                           uint32_t T,
                           uint32_t H,
                           uint32_t group,
                           float eps,
                           uint32_t out_row_start,
                           void* stream,
                           std::string& err);

// Q/K RMSNorm (NO +1) + full head_dim NeoX half-split RoPE + write K & V (BF16) into circular ring at (pos0+t) % cap.
// If q_in == nullptr (commit mode), only K and V are processed and written to the ring.
// If pos0_dev != nullptr, reads pos0 from device memory (for CUDA Graph capture!).
// If kv_row_stride > 0, k_in and v_in advance by kv_row_stride floats per token (for fused [T, 2*KV] projections).
bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        uint32_t kv_row_stride = 0u);

// Sliding-window GQA over BF16 circular KV ring (4-warp parallel Split-KV, zero barriers inside KV loop).
// If pos0_dev != nullptr, reads pos0 from device memory (for CUDA Graph capture!).
// If split_scratch_floats > 0, dynamically selects up to 6 splits (192 CTAs on 26 SMs) for 2K windows.
bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        float* split_scratch_dev = nullptr,
                        uint32_t split_scratch_floats = 0u);

// Exact 2-stage shared-memory log-softmax + top-K (id, log_prob) selection across vocab logits.
// Scratch size required: topk_logprobs_scratch_floats(rows, vocab, top_k) floats.
uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t top_k);

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev = nullptr,
                   uint32_t sp_id_base = 0,
                   uint32_t sp_count = 0,
                   const int32_t* sp_ids_dev = nullptr,
                   const uint32_t* sp_count_dev = nullptr,
                   uint32_t total_vocab = 0,
                   float* out_lse_dev = nullptr);

// GPU lazy rank-256 bilinear candidate path selector (1 block x 512 threads):
// Reads ONLY the ~119 needed BF16 rows (~60.9 KB) from GPU-mapped pinned host codebooks inside draft_graph_exec_!
bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                void* stream,
                                std::string& err,
                                uint32_t alt_cont_steps = 0u);

// GPU stochastic rank-256 bilinear candidate path sampler (1 block x 512 threads, zero graph recapture!):
// Computes top-16 bilinear dots + tail widening (up to 64), applies exact raw-logit repetition penalty
// (cand_lp + cand_lse), entropy-adaptive draft temperature + top-p, writes DraftPosDist to VRAM,
// samples via Philox4x32-10, and emits AdaEDL entropy acceptance proxy in out_probs_dev.
bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* cand_lse_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                const int32_t* pen_ids_dev,
                                const uint32_t* pen_counts_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err);

}  // namespace dflash2_kernels

// CPU rank-256 bilinear candidate path selector (reads ~60 KB from host codebooks in ~20 us).
void dflash2_select_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       uint32_t n_pos,
                                       uint32_t top_k,
                                       uint32_t rank,
                                       int32_t* out_tokens,
                                       float* out_probs = nullptr);

}  // namespace extensa::models::qwen4_moe
