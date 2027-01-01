#pragma once

#include "extensa/models/qwen4_moe/spec_tree.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe::kernels {

// GDN 4-tap causal conv1d + SiLU + 3-step history update.
// hist_dev layout: [channels, 3] (channel-major, oldest to newest).
bool gdn_conv_silu(float* hist_dev,
                   const float* qkv_in_dev,
                   const float* conv_w_dev,
                   float* qkv_out_dev,
                   uint32_t channels,
                   void* stream,
                   std::string& err);

// Batched GDN 4-tap causal conv1d + SiLU + 3-step history update across `batch` tokens in ONE launch.
// If snap_base_dev != nullptr, also writes post-step-t history directly into
//   snap_base_dev + t * snap_stride_bytes + conv_small_off_bytes for t = 0..batch-2 (zero D2D copies!).
bool gdn_conv_silu_window(float* hist_dev,
                          const float* qkv_in_dev,
                          const float* conv_w_dev,
                          float* qkv_out_dev,
                          uint32_t batch,
                          uint32_t channels,
                          uint8_t* snap_base_dev,
                          uint64_t snap_stride_bytes,
                          uint64_t conv_small_off_bytes,
                          void* stream,
                          std::string& err,
                          bool write_hist = true,
                          uint32_t branch_split = 0u,
                          TreeSpecDesc tree = {});

// 2D-parallel 4-tap causal conv1d + SiLU + 3-step history update for prefill (bit-exact with gdn_conv_silu_window).
// Requires qkv_in_dev != qkv_out_dev (falls back to gdn_conv_silu_window if in-place).
bool gdn_conv_silu_prefill_par(float* hist_dev,
                               const float* qkv_in_dev,
                               const float* conv_w_dev,
                               float* qkv_out_dev,
                               uint32_t batch,
                               uint32_t channels,
                               void* stream,
                               std::string& err,
                               bool write_hist = true);

// Phase 7C: 2D-parallel 4-tap causal conv1d + SiLU reading compact BF16 QKV super-tile (halves QKV DRAM traffic!).
bool gdn_conv_silu_prefill_par_bf16in(float* hist_dev,
                                      const uint16_t* qkv_in_bf16_dev,
                                      const float* conv_w_dev,
                                      float* qkv_out_dev,
                                      uint32_t batch,
                                      uint32_t channels,
                                      void* stream,
                                      std::string& err,
                                      bool write_hist = true);

// Phase 8B: 2D-parallel 4-tap causal conv1d + SiLU reading BF16 and emitting FP16 (halves post-conv QKV DRAM traffic!).
bool gdn_conv_silu_prefill_par_bf16in_f16out(float* hist_dev,
                                             const uint16_t* qkv_in_bf16_dev,
                                             const float* conv_w_dev,
                                             uint16_t* qkv_out_f16_dev,
                                             uint32_t batch,
                                             uint32_t channels,
                                             void* stream,
                                             std::string& err,
                                             bool write_hist = true);

// Stage 4 R4: Commit `accepted` pre-conv QKV rows into ALL 30 immutable GDN 3-slot conv histories in 1 launch (~3 us).
// When branch_b_start > 0, commits rows [0, branch_b_start .. branch_b_start + accepted - 2].
bool gdn_commit_conv_hist_all_layers(float* hist_base_dev,
                                     uint64_t hist_layer_stride_floats,
                                     const float* verify_conv_in_dev,
                                     uint32_t num_gdn_layers,
                                     uint32_t max_window,
                                     uint32_t accepted,
                                     uint32_t channels,
                                     void* stream,
                                     std::string& err,
                                     uint32_t branch_b_start = 0u,
                                     uint64_t path_packed = 0ull);

// GDN preprocess: L2-norm Q [h_k, d] and K [h_k, d], beta = sigmoid(beta), gate = softplus(alpha + dt_bias) * a_negexp.
bool gdn_preprocess(float* q_dev,
                    float* k_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* gate_out_dev,
                    float* beta_out_dev,
                    uint32_t h_k,
                    uint32_t h_v,
                    uint32_t head_dim,
                    float eps,
                    void* stream,
                    std::string& err);

// Batched GDN preprocess across `batch` tokens in ONE launch.
bool gdn_preprocess_window(float* qkv_dev,
                           const float* alpha_dev,
                           const float* beta_in_dev,
                           const float* dt_bias_dev,
                           const float* a_negexp_dev,
                           float* gate_out_dev,
                           float* beta_out_dev,
                           uint32_t batch,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           uint32_t head_dim,
                           float eps,
                           void* stream,
                           std::string& err);

// Batched coalesced GDN recurrent window: 1 block/head (128x4 threads), keeps FP32 state [h_v, 128, 128]
// in registers with 100% coalesced 128B GDDR7 loads/stores across all `batch` tokens!
// qkv_dev: [batch, qkv_stride] (Q at +0, K at +key_dim, V at +2*key_dim), gate/beta: [batch, h_v].
// If out_dev == nullptr (rollback replay mode), skips writing attention outputs.
// If z_dev != nullptr && gamma_dev != nullptr, fuses RMSNorm(o) * gamma * sigmoid(z) directly into out_dev
// (supports in-place z_dev == out_dev!).
bool gdn_recurrent_window(float* state_dev,
                          const float* qkv_dev,
                          const float* gate_dev,
                          const float* beta_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          const float* z_dev = nullptr,
                          const float* gamma_dev = nullptr,
                          float eps = 1e-6f,
                          bool write_state = true,
                          float* raw_out_scratch_dev = nullptr,
                          uint32_t branch_split = 0u,
                          TreeSpecDesc tree = {});

// Phase 9B: Zero-barrier FP16 transposed GDN recurrent window (state [h_v, 128(dv), 128(dk)] stored as FP16,
// 64 B/quarter-warp coalesced uint2 loads/stores, ALL recurrence & branching math in FP32, 0 B extra SMEM for 2-slot FP16 tree!).
bool gdn_recurrent_window_f16(uint16_t* state_f16_dev,
                              const float* qkv_dev,
                              const float* gate_dev,
                              const float* beta_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t qkv_stride,
                              uint32_t key_dim,
                              uint32_t h_k,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              const float* z_dev = nullptr,
                              const float* gamma_dev = nullptr,
                              float eps = 1e-6f,
                              bool write_state = true,
                              float* raw_out_scratch_dev = nullptr,
                              uint32_t branch_split = 0u,
                              TreeSpecDesc tree = {});

// Single-launch 4-CTA/head ReplaySSM deferred commit across ALL `num_gdn_layers` contiguous FP32 GDN states!
// Grid: (4 * h_v, num_gdn_layers) = 3,840 blocks of (32, 4) threads -> 100% coalesced 128B warp loads/stores,
// zero 26-SM wave tail, replaces 30 separate rollback launches + eliminates the 60 MiB verify GDN snapshot!
// When path_packed != 0, commits arbitrary tree rows; else branch_b_start or linear.
bool gdn_commit_all_layers(float* state_base_dev,
                           uint64_t state_layer_stride_floats,
                           const float* verify_qkv_dev,
                           const float* verify_gate_dev,
                           const float* verify_beta_dev,
                           uint32_t num_gdn_layers,
                           uint32_t max_window,
                           uint32_t accepted,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           void* stream,
                           std::string& err,
                           uint32_t branch_b_start = 0u,
                           uint64_t path_packed = 0ull);

// Phase 9B: Single-launch zero-barrier ReplaySSM deferred commit across ALL `num_gdn_layers` contiguous FP16
// transposed GDN states [num_gdn_layers, h_v, 128(dv), 128(dk)] with pure FP32 update math!
bool gdn_commit_all_layers_f16(uint16_t* state_base_f16_dev,
                               uint64_t state_layer_stride_halves,
                               const float* verify_qkv_dev,
                               const float* verify_gate_dev,
                               const float* verify_beta_dev,
                               uint32_t num_gdn_layers,
                               uint32_t max_window,
                               uint32_t accepted,
                               uint32_t qkv_stride,
                               uint32_t key_dim,
                               uint32_t h_k,
                               uint32_t h_v,
                               void* stream,
                               std::string& err,
                               uint32_t branch_b_start = 0u,
                               uint64_t path_packed = 0ull);

// B6 lossless VRAM reclamation (-15 MiB): recompute depthwise 1D conv_silu + K L2-norm inline
// from d_verify_gdn_conv_in_ + d_gdn_conv_hist_ + per-layer conv_w pointers on commit_stream_!
// Bit-exact with pre-computed verify_qkv_dev (eliminates d_verify_gdn_qkv_).
bool gdn_commit_all_layers_inline(float* state_base_dev,
                                  uint64_t state_layer_stride_floats,
                                  const float* verify_conv_in_dev,
                                  const float* conv_hist_base_dev,
                                  uint64_t conv_hist_layer_stride_floats,
                                  const float* const* conv_w_ptrs_dev,
                                  const float* verify_gate_dev,
                                  const float* verify_beta_dev,
                                  uint32_t num_gdn_layers,
                                  uint32_t max_window,
                                  uint32_t accepted,
                                  uint32_t qkv_stride,
                                  uint32_t key_dim,
                                  uint32_t h_k,
                                  uint32_t h_v,
                                  float eps,
                                  void* stream,
                                  std::string& err,
                                  uint32_t branch_b_start = 0u,
                                  uint64_t path_packed = 0ull);

bool gdn_commit_all_layers_f16_inline(uint16_t* state_base_f16_dev,
                                      uint64_t state_layer_stride_halves,
                                      const float* verify_conv_in_dev,
                                      const float* conv_hist_base_dev,
                                      uint64_t conv_hist_layer_stride_floats,
                                      const float* const* conv_w_ptrs_dev,
                                      const float* verify_gate_dev,
                                      const float* verify_beta_dev,
                                      uint32_t num_gdn_layers,
                                      uint32_t max_window,
                                      uint32_t accepted,
                                      uint32_t qkv_stride,
                                      uint32_t key_dim,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      float eps,
                                      void* stream,
                                      std::string& err,
                                      uint32_t branch_b_start = 0u,
                                      uint64_t path_packed = 0ull);

// GDN output RMSNorm (gamma WITHOUT +1) * sigmoid(z), batched across `batch` tokens.
bool gdn_out_norm_gate(const float* attn_dev,
                       const float* z_dev,
                       const float* gamma_dev,
                       float* out_dev,
                       uint32_t h_v,
                       uint32_t head_dim,
                       float eps,
                       void* stream,
                       std::string& err,
                       uint32_t batch = 1);

// Phase 7C: Fused GDN output RMSNorm * sigmoid(z) -> per-token FP8-E4M3 + scale (for gdn_out FP8 TC!).
// Eliminates writing + re-reading FP32 gated outputs (~8 GB DRAM traffic & 990 launches/8K prefill!).
bool gdn_out_norm_gate_to_fp8(const float* attn_dev,
                              const float* z_dev,
                              const float* gamma_dev,
                              uint8_t* dst_fp8_dev,
                              float* dst_scales_dev,
                              uint32_t h_v,
                              uint32_t head_dim,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch);

// Phase 7C: Same fused GDN output RMSNorm * sigmoid(z) -> FP8-E4M3 reading compact BF16 z (halves z DRAM traffic!).
bool gdn_out_norm_gate_bf16z_to_fp8(const float* attn_dev,
                                    const uint16_t* z_bf16_dev,
                                    const float* gamma_dev,
                                    uint8_t* dst_fp8_dev,
                                    float* dst_scales_dev,
                                    uint32_t h_v,
                                    uint32_t head_dim,
                                    float eps,
                                    void* stream,
                                    std::string& err,
                                    uint32_t batch);

// Phase 8B: Fused GDN output RMSNorm * sigmoid(z) -> FP8-E4M3 reading compact FP16 attn & BF16 z!
bool gdn_out_norm_gate_f16in_bf16z_to_fp8(const uint16_t* attn_f16_dev,
                                          const uint16_t* z_bf16_dev,
                                          const float* gamma_dev,
                                          uint8_t* dst_fp8_dev,
                                          float* dst_scales_dev,
                                          uint32_t h_v,
                                          uint32_t head_dim,
                                          float eps,
                                          void* stream,
                                          std::string& err,
                                          uint32_t batch);

// Required scratch buffer size (bytes, 256-byte aligned) for 2-pass WY GDN prefill.
// Phase 8B default (Chunk-32 Split-FP16): ~2.29 MiB @ batch=256, ~4.59 MiB @ batch=512 (h_v=32).
uint64_t gdn_wy_prefill_scratch_bytes(uint32_t batch, uint32_t h_v = 32u);

// 2-Pass WY GDN prefill stage 1 (prep):
// Phase 8B default (Chunk-32 Split-FP16): Grid (h_k, n_chunks), computes QK/KK ONCE per key head with
// split-FP16 + 2x-rate GeForce f16 cross-term MMAs, solves 32x32 T=(I+A)^-1 in FP32, writes compact 8.96 KB
// per-(vh, chunk) WY records without materializing W/U/Q_scaled/K_scaled to DRAM!
bool gdn_wy_prep(const float* qkv_dev,
                 const float* alpha_dev,
                 const float* beta_in_dev,
                 const float* dt_bias_dev,
                 const float* a_negexp_dev,
                 void* scratch_dev,
                 uint32_t batch,
                 uint32_t qkv_stride,
                 uint32_t key_dim,
                 uint32_t h_k,
                 uint32_t h_v,
                 float eps,
                 void* stream,
                 std::string& err);

// 2-Pass WY GDN prefill stage 2 (scan) for FP32 state_dev [h_v, 128(K), 128(V)]:
// Consumes `scratch_dev` produced by gdn_wy_prep, carries FP32 state in MMA accumulators across all chunks,
// and writes raw FP32 output [batch, h_v * 128].
// If out_dev == nullptr, skips writing output (state-only update); if write_state == false, leaves state_dev unmodified.
bool gdn_wy_state_and_out(float* state_dev,
                          const void* scratch_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          bool write_state = true);

// Phase 9B + 8B: 2-Pass WY GDN prefill stage 2 (scan) for FP16 transposed state_f16_dev [h_v, 128(V), 128(K)]:
// Loads FP16 state into FP32 MMA accumulators, runs full FP32/Split-FP16 chunk scan, rounds once to FP16 on store!
bool gdn_wy_state_and_out_f16(uint16_t* state_f16_dev,
                              const void* scratch_dev,
                              float* out_dev,
                              uint32_t batch,
                              uint32_t h_v,
                              void* stream,
                              std::string& err,
                              bool write_state = true);

// Phase 8B: FP16-QKV 2-Pass WY prep (reads FP16 post-conv qkv directly, halves QKV read traffic!).
bool gdn_wy_prep_f16in(const uint16_t* qkv_f16_dev,
                       const float* alpha_dev,
                       const float* beta_in_dev,
                       const float* dt_bias_dev,
                       const float* a_negexp_dev,
                       void* scratch_dev,
                       uint32_t batch,
                       uint32_t qkv_stride,
                       uint32_t key_dim,
                       uint32_t h_k,
                       uint32_t h_v,
                       float eps,
                       void* stream,
                       std::string& err);

// Phase 8B: FP16-QKV / FP16-out 2-Pass WY scan (supports both FP16 transposed state & FP32 fallback state!).
bool gdn_wy_state_and_out_f16io(void* state_dev,
                                bool state_is_fp16,
                                const void* scratch_dev,
                                uint16_t* out_f16_dev,
                                uint32_t batch,
                                uint32_t h_v,
                                void* stream,
                                std::string& err,
                                bool write_state = true);

// v0.8 Track D3: Unified FP16-QKV / FP16-out GDN WY prefill (dispatches Chunk-64 V4 when
// EXTENSA_GDN_WY_V4=1 on sm_120a, falling back cleanly to Chunk-32 V3 prep+state_and_out).
bool gdn_wy_prefill_f16io(void* state_dev,
                          bool state_is_fp16,
                          const uint16_t* qkv_f16_dev,
                          const float* alpha_dev,
                          const float* beta_in_dev,
                          const float* dt_bias_dev,
                          const float* a_negexp_dev,
                          void* scratch_dev,
                          uint16_t* out_f16_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          float eps,
                          void* stream,
                          std::string& err,
                          bool write_state = true);

// End-to-end 2-pass WY GDN prefill (FP32 state [h_v, 128(K), 128(V)]):
// gdn_wy_prep + gdn_wy_state_and_out + optional gdn_out_norm_gate.
bool gdn_wy_prefill(float* state_dev,
                    const float* qkv_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* out_dev,
                    void* scratch_dev,
                    uint32_t batch,
                    uint32_t qkv_stride,
                    uint32_t key_dim,
                    uint32_t h_k,
                    uint32_t h_v,
                    void* stream,
                    std::string& err,
                    const float* z_dev = nullptr,
                    const float* gamma_dev = nullptr,
                    float eps = 1e-6f,
                    bool write_state = true,
                    float* raw_out_scratch_dev = nullptr);

// Phase 9B + 8B: End-to-end 2-pass WY GDN prefill for FP16 transposed state [h_v, 128(V), 128(K)].
bool gdn_wy_prefill_f16(uint16_t* state_f16_dev,
                        const float* qkv_dev,
                        const float* alpha_dev,
                        const float* beta_in_dev,
                        const float* dt_bias_dev,
                        const float* a_negexp_dev,
                        float* out_dev,
                        void* scratch_dev,
                        uint32_t batch,
                        uint32_t qkv_stride,
                        uint32_t key_dim,
                        uint32_t h_k,
                        uint32_t h_v,
                        void* stream,
                        std::string& err,
                        const float* z_dev = nullptr,
                        const float* gamma_dev = nullptr,
                        float eps = 1e-6f,
                        bool write_state = true,
                        float* raw_out_scratch_dev = nullptr);

// Fused GDN 4-tap causal conv1d + SiLU + Q/K L2-norm + alpha/beta preprocess in one launch.
bool gdn_conv_silu_preprocess_window(float* hist_dev,
                                     const float* qkv_in_dev,
                                     const float* conv_w_dev,
                                     float* qkv_out_dev,
                                     const float* alpha_dev,
                                     const float* beta_in_dev,
                                     const float* dt_bias_dev,
                                     const float* a_negexp_dev,
                                     float* gate_out_dev,
                                     float* beta_out_dev,
                                     uint32_t batch,
                                     uint32_t qkv_stride,
                                     uint32_t key_dim,
                                     uint32_t h_k,
                                     uint32_t h_v,
                                     uint32_t head_dim,
                                     float eps,
                                     void* stream,
                                     std::string& err,
                                     bool write_hist = true,
                                     uint32_t branch_split = 0u,
                                     TreeSpecDesc tree = {});

// Multi-slot ragged GDN recurrent step & LeapQuant FP8 state compression (C=1..32).
// Per-sequence FP8 state layout per layer:
//   state_fp8:    [h_v, 128(dv), 128(dk)] uint8_t FP8-E4M3 (524,288 B/layer -> 15.73 MiB across 30 layers)
//   state_scales: [h_v, 128(dv)] float per-(head, dv) dynamic amax/448.0f scale (16,384 B/layer -> 0.49 MiB)
inline constexpr uint64_t gdn_fp8_layer_data_bytes(uint32_t h_v = 32u) {
    return static_cast<uint64_t>(h_v) * 128ull * 128ull;
}
inline constexpr uint64_t gdn_fp8_layer_scale_bytes(uint32_t h_v = 32u) {
    return static_cast<uint64_t>(h_v) * 128ull * sizeof(float);
}

struct RaggedGdnSlotTable {
    void* const* state_ptrs{nullptr};        // [num_slots] FP16 [h_v, 128, 128] or FP8 [h_v, 128, 128] per slot
    float* const* state_scale_ptrs{nullptr}; // [num_slots] FP8 per-(head, dv) scales (nullptr when !state_is_fp8)
    float* const* conv_hist_ptrs{nullptr};   // [num_slots] [channels, 3] conv history per slot
    const uint32_t* slot_token_off{nullptr}; // [num_slots] start token index in packed batch
    const uint32_t* slot_token_cnt{nullptr}; // [num_slots] token count per slot
    uint32_t num_slots{0};
    bool state_is_fp8{false};
};

// Ragged multi-slot 4-tap causal conv1d + SiLU + Q/K L2-norm + alpha/beta preprocess across independent slots.
bool gdn_conv_silu_preprocess_ragged(const RaggedGdnSlotTable& slots,
                                     const float* qkv_in_dev,
                                     const float* conv_w_dev,
                                     float* qkv_out_dev,
                                     const float* alpha_dev,
                                     const float* beta_in_dev,
                                     const float* dt_bias_dev,
                                     const float* a_negexp_dev,
                                     float* gate_out_dev,
                                     float* beta_out_dev,
                                     uint32_t total_tokens,
                                     uint32_t qkv_stride,
                                     uint32_t key_dim,
                                     uint32_t h_k,
                                     uint32_t h_v,
                                     uint32_t head_dim,
                                     float eps,
                                     void* stream,
                                     std::string& err);

// Ragged multi-slot GDN recurrent step supporting both FP16 transposed state and LeapQuant FP8 state.
bool gdn_recurrent_ragged(const RaggedGdnSlotTable& slots,
                          const float* qkv_dev,
                          const float* gate_dev,
                          const float* beta_dev,
                          float* out_dev,
                          uint32_t total_tokens,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          const float* z_dev = nullptr,
                          const float* gamma_dev = nullptr,
                          float eps = 1e-6f);

bool gdn_state_f16_to_fp8(const uint16_t* src_f16_dev,
                          uint8_t* dst_fp8_dev,
                          float* dst_scales_dev,
                          uint32_t h_v,
                          void* stream,
                          std::string& err);

bool gdn_state_fp8_to_f16(const uint8_t* src_fp8_dev,
                          const float* src_scales_dev,
                          uint16_t* dst_f16_dev,
                          uint32_t h_v,
                          void* stream,
                          std::string& err);

}  // namespace extensa::models::qwen4_moe::kernels
