#pragma once

#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/activations.hpp"
#include "extensa/ops/moe_routing.hpp"
#include "extensa/ops/norms.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe::kernels {

// Replicate BF16 token embeddings [batch, hidden] -> FP32 R[batch, hc, hidden].
bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev,
                                float* R_dev,
                                uint32_t hidden,
                                uint32_t hc,
                                void* stream,
                                std::string& err,
                                uint32_t batch = 1);

using ::extensa::ops::rmsnorm_per_stream;

// Hyper-connection post-down SiLU: lo[i] = silu(lo[i] / hc).
bool gr_down_silu(float* lo_dev, uint32_t hc_lr, uint32_t hc, void* stream, std::string& err);

// Fused HC post-down SiLU + BF16 conversion: out_bf16[i] = bf16(silu(lo[i] / hc)).
bool gr_down_silu_to_bf16(const float* lo_dev,
                          uint16_t* out_bf16_dev,
                          uint32_t count,
                          uint32_t hc,
                          void* stream,
                          std::string& err);

// Hyper-connection gated mix (batched): mixed[b, d] = (1/hc) * sum_c xn[b, c, d] * sigmoid(gate[b, c, d]).
bool gr_pre_gated_mix(const float* xn_dev,
                      const float* gate_dev,
                      float* mixed_dev,
                      uint32_t hidden,
                      uint32_t hc,
                      void* stream,
                      std::string& err,
                      uint32_t batch = 1);

// Vectorized HC gated mix reading BF16 gate (halves hc.up output + mix input GDDR7 bandwidth!).
// If mixed_bf16_dev != nullptr, simultaneously emits BF16 copy in-register (eliminates separate F32->BF16 pass!).
bool gr_pre_gated_mix_bf16_gate(const float* xn_dev,
                                const uint16_t* gate_bf16_dev,
                                float* mixed_dev,
                                uint32_t hidden,
                                uint32_t hc,
                                void* stream,
                                std::string& err,
                                uint32_t batch = 1,
                                uint16_t* mixed_bf16_dev = nullptr);

// Phase 7C: Vectorized HC gated mix reading BOTH BF16 xn & BF16 gate (halves xn bandwidth & keeps tile L2-resident!).
// If mixed_bf16_dev != nullptr, simultaneously emits BF16 copy in-register (eliminates separate F32->BF16 pass!).
bool gr_pre_gated_mix_bf16_xn_gate(const uint16_t* xn_bf16_dev,
                                   const uint16_t* gate_bf16_dev,
                                   float* mixed_dev,
                                   uint32_t hidden,
                                   uint32_t hc,
                                   void* stream,
                                   std::string& err,
                                   uint32_t batch = 1,
                                   uint16_t* mixed_bf16_dev = nullptr);

// Phase 14C: Fused HC gated mix + optional streaming F32 / BF16 / rowwise FP8-E4M3 output (hidden==2048, hc==4).
// Any subset of (mixed_f32_dev, mixed_bf16_dev, mixed_fp8_dev+mixed_scales_dev) may be non-null; skips unneeded DRAM writes!
bool gr_pre_gated_mix_bf16_xn_gate_quant(const uint16_t* xn_bf16_dev,
                                         const uint16_t* gate_bf16_dev,
                                         float* mixed_f32_dev,
                                         uint16_t* mixed_bf16_dev,
                                         uint8_t* mixed_fp8_dev,
                                         float* mixed_scales_dev,
                                         uint32_t hidden,
                                         uint32_t hc,
                                         void* stream,
                                         std::string& err,
                                         uint32_t batch = 1);

// Phase 7C + 14C: Single-CTA-per-token fused HC prefill kernel (hidden==2048, hc==4):
//   - Optional post-residual update: R[b,c,d] += block_out[b,d] * (2 * sigmoid(prev_inject[b,c] / 4))
//   - Per-stream RMSNorm -> compact BF16 xn_bf16_out (4 MiB/256 tok, L2-resident!)
//   - Token-wide dynamic FP8-E4M3 quantization -> x_fp8_out + x_scales_out (for hc.down FP8 TC!)
//   - Optional fused block_inject[4, 8192] BF16 dot product -> next_inject_out (eliminates BF16 scratch + GEMM launch!)
//   - streaming_r=true uses ld.global.cs/st.global.cs on R & block_out to keep xn_bf16/x_fp8/weights L2-resident!
bool gr_rmsnorm_fp8_inject(float* R_dev,
                           const float* block_out_dev,
                           const float* prev_inject_dev,
                           const float* gamma_dev,
                           uint16_t* xn_bf16_out_dev,
                           uint8_t* x_fp8_out_dev,
                           float* x_scales_out_dev,
                           const uint16_t* block_inject_bf16_dev,
                           float* next_inject_out_dev,
                           uint32_t hidden,
                           uint32_t hc,
                           float eps,
                           void* stream,
                           std::string& err,
                           uint32_t batch,
                           bool streaming_r = false);

// Hyper-connection residual write (batched): R[b, c, d] += block_out[b, d] * (2 * sigmoid(inject[b, c] / hc)).
bool gr_post_residual(float* R_dev,
                      const float* block_out_dev,
                      const float* inject_dev,
                      uint32_t hidden,
                      uint32_t hc,
                      void* stream,
                      std::string& err,
                      uint32_t batch = 1);

// Fused residual write + next per-stream RMSNorm (eliminates 79 launches & redundant R reads!):
//   R[b, c, d] += block_out[b, d] * (2 * sigmoid(inject[b, c] / hc))
//   xn[b, c, d] = RMSNorm(R[b, c], eps) * next_gamma[c, d]
// If xn_bf16_out_dev != nullptr, simultaneously emits BF16 copy in-register!
bool gr_post_residual_rmsnorm(float* R_dev,
                              const float* block_out_dev,
                              const float* inject_dev,
                              const float* next_gamma_dev,
                              float* xn_out_dev,
                              uint32_t hidden,
                              uint32_t hc,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch = 1,
                              uint16_t* xn_bf16_out_dev = nullptr);

// Dequantize 2048 FP8-E4M3 bytes * weight_scale -> FP32 [2048].
bool ple_dequant_fp8(const uint8_t* raw_fp8_dev,
                     float weight_scale,
                     float* out_f32_dev,
                     uint32_t count,
                     void* stream,
                     std::string& err);

// PLE signed-sqrt gate + broadcast:
//   s_c = (1/sqrt(H)) * dot(key[c], query[c])
//   g_c = sigmoid(sign(s_c) * sqrt(max(|s_c|, 1e-6)))
//   gated[c, d] = val[d] * g_c
bool ple_gate_broadcast(const float* key_dev,
                        const float* query_dev,
                        const float* val_dev,
                        float* gated_dev,
                        uint32_t hidden,
                        uint32_t hc,
                        void* stream,
                        std::string& err,
                        uint32_t batch = 1);

// Phase 8C: Fused PLE post-GEMM glue (replaces rmsnorm(key) + rmsnorm(query) + ple_gate_broadcast + rmsnorm(gated)):
//   Reads key_raw [batch, hc*H], R [batch, hc*H], val [batch, H] ONCE in registers and writes ONLY:
//     - norm_out_dev [batch, hc*H] (input to dilated conv1d)
//     - gate_scalars_dev [batch, hc] (per-stream scalar g_c for fused residual broadcast)
bool ple_norm_gate_conv_norm(const float* key_raw_dev,
                             const float* R_dev,
                             const float* val_dev,
                             const float* norm_key_dev,
                             const float* norm_query_dev,
                             const float* norm_conv_dev,
                             float* norm_out_dev,
                             float* gate_scalars_dev,
                             uint32_t hidden,
                             uint32_t hc,
                             float eps,
                             void* stream,
                             std::string& err,
                             uint32_t batch = 1);

// Phase 8C: Batched PLE dilated conv1d + gated val residual (eliminates 275 MB materialized `gated` buffer!).
bool ple_dilated_conv_residual_gated_window(float* hist_dev,
                                            const float* norm_dev,
                                            const float* conv_w_dev,
                                            const float* val_dev,
                                            const float* gate_scalars_dev,
                                            float* R_dev,
                                            uint32_t hidden,
                                            uint32_t hc,
                                            uint32_t batch,
                                            void* stream,
                                            std::string& err,
                                            bool write_hist = true,
                                            uint32_t branch_split = 0u,
                                            TreeSpecDesc tree = {});

// Ragged multi-slot variant (CUDA-graph safe): slot s owns tokens [slot_tok_off[s], +slot_tok_cnt[s]) of the
// packed batch and its own [hc*hidden, 9] history at hist_ptrs_dev[s]. Slots with cnt == 0 are no-ops, so one
// captured graph serves every active-slot combination up to num_slots. Bit-exact with the window kernel per slot.
bool ple_dilated_conv_residual_gated_ragged(float* const* hist_ptrs_dev,
                                            const uint32_t* slot_tok_off_dev,
                                            const uint32_t* slot_tok_cnt_dev,
                                            uint32_t num_slots,
                                            const float* norm_dev,
                                            const float* conv_w_dev,
                                            const float* val_dev,
                                            const float* gate_scalars_dev,
                                            float* R_dev,
                                            uint32_t hidden,
                                            uint32_t hc,
                                            void* stream,
                                            std::string& err);

// PLE dilated conv1d (kernel=4, dilation=3, 9-row history) + SiLU + in-place R residual + history shift.
// hist_dev layout: [hc_dim, 9] (channel-major, 9 oldest-to-newest normalized history slots).
bool ple_dilated_conv_residual(float* hist_dev,
                               const float* norm_dev,
                               const float* conv_w_dev,
                               const float* gated_dev,
                               float* R_dev,
                               uint32_t hc_dim,
                               void* stream,
                               std::string& err);

// Batched PLE dilated conv1d + residual across `batch` tokens in ONE launch (9-slot history held in registers!).
// If snap_base_dev != nullptr, writes post-step-t 9-slot history directly into
//   snap_base_dev + t * snap_stride_bytes + ple_small_off_bytes for t = 0..batch-2 (zero D2D copies!).
bool ple_dilated_conv_residual_window(float* hist_dev,
                                      const float* norm_dev,
                                      const float* conv_w_dev,
                                      const float* gated_dev,
                                      float* R_dev,
                                      uint32_t hc_dim,
                                      uint32_t batch,
                                      void* stream,
                                      std::string& err,
                                      uint8_t* snap_base_dev = nullptr,
                                      uint64_t snap_stride_bytes = 0,
                                      uint64_t ple_small_off_bytes = 0,
                                      bool write_hist = true,
                                      uint32_t branch_split = 0u,
                                      TreeSpecDesc tree = {});

// Stage 4 R4: Commit `accepted` pre-conv norm rows into immutable PLE 9-slot history in 1 launch (~1 us).
// When path_packed != 0, commits rows (path_packed >> 8*t) & 0xFF; else branch_b_start or linear.
bool ple_commit_hist_window(float* hist_dev,
                            const float* verify_ple_norm_dev,
                            uint32_t accepted,
                            uint32_t hc_dim,
                            void* stream,
                            std::string& err,
                            uint32_t branch_b_start = 0u,
                            uint64_t path_packed = 0ull);

// Wave 2 runtime toggle (default 1; override <0 = env/default, 0 = off, >0 = on):
bool fuse_router_hc_enabled();
void fuse_router_hc_set_override(int mode);

// Wave 2 Deliverable 3: Low-register (REG <= 48) sister-op fusion executed 40x/round at the MLP boundary:
// Fuses router top-8 (+ optional GPU-hit route planner) + shared_expert_gate BF16 dot product +
// optional interleaved Q8_16 activation quantizer + optional FP16 activation pre-convert in ONE launch!
// Eliminates -40 to -120 kernel launches/round with 0 MiB extra VRAM and single read of `mixed_dev`.
// Supports 1 <= batch <= 8, hidden == 2048. Any optional output group may be nullptr to skip that sub-op.
bool moe_router_top8_gate_q8_plan_batch(const float* router_logits_dev,
                                        const float* mixed_dev,
                                        const uint16_t* shared_expert_gate_bf16_dev,
                                        int32_t* router_ids_dev,
                                        float* router_weights_dev,
                                        float* shared_gate_scalar_dev,
                                        uint32_t hidden,
                                        uint32_t batch,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* layer_expert_to_slot_dev = nullptr,
                                        const uint8_t* cache_base_dev = nullptr,
                                        uint64_t slot_bytes = 0ull,
                                        const uint8_t** out_unique_slots_dev = nullptr,
                                        uint32_t* out_unique_off_dev = nullptr,
                                        uint32_t* out_unique_cnt_dev = nullptr,
                                        uint32_t* out_pair_tok_dev = nullptr,
                                        float* out_pair_w_dev = nullptr,
                                        uint32_t* out_num_unique_hits_dev = nullptr,
                                        int8_t* q_even_dev = nullptr,
                                        int8_t* q_odd_dev = nullptr,
                                        int32_t* bias12_dev = nullptr,
                                        float* q8_scales_dev = nullptr,
                                        uint16_t* out_mixed_f16_dev = nullptr);

// Wave 2 Deliverable 3 (HC sister-op): Fused post-residual + per-stream RMSNorm + inline HC block_inject
// [4, 8192] BF16 dot product (REG <= 48, 0 MiB extra VRAM, reads R & writes xn ONCE while computing next_inject
// directly from registers — eliminates block_inject tail CTAs and re-reading 8192 floats of xn!).
bool gr_post_residual_rmsnorm_inject(float* R_dev,
                                     const float* block_out_dev,
                                     const float* prev_inject_dev,
                                     const float* next_gamma_dev,
                                     float* xn_out_dev,
                                     const uint16_t* next_block_inject_bf16_dev,
                                     float* next_inject_out_dev,
                                     uint32_t hidden,
                                     uint32_t hc,
                                     float eps,
                                     void* stream,
                                     std::string& err,
                                     uint32_t batch = 1);

using ::extensa::ops::moe_plan_route_batch;
using ::extensa::ops::moe_router_top8;
using ::extensa::ops::swiglu;
using ::extensa::ops::swiglu_quantize_f32_to_fp8_rowwise;

// Combine GPU routed output (optional if has_gpu_hits=false), CPU routed output (optional if cpu_out_dev=nullptr),
// and sigmoid(shared_gate[0]) * shared_out[d] into routed_out_dev[d].
bool add_gated_shared(float* routed_out_dev,
                      const float* shared_out_dev,
                      const float* shared_gate_scalar_dev,
                      uint32_t hidden,
                      void* stream,
                      std::string& err,
                      const float* cpu_out_dev = nullptr,
                      bool has_gpu_hits = true);

// Batched combine GPU hits + CPU misses + gated shared expert across `batch` tokens in ONE launch!
bool add_gated_shared_batch(float* routed_out_dev,
                            const float* shared_out_dev,
                            const float* shared_gate_scalars_dev,
                            const float* cpu_out_dev,
                            uint32_t has_gpu_mask,
                            uint32_t has_cpu_mask,
                            uint32_t hidden,
                            uint32_t batch,
                            void* stream,
                            std::string& err);

// Batched combine GPU hits + FP16 CPU misses + gated shared expert (halves hybrid CPU->GPU PCIe traffic!).
bool add_gated_shared_batch_f16_cpu(float* routed_out_dev,
                                    const float* shared_out_dev,
                                    const float* shared_gate_scalars_dev,
                                    const uint16_t* cpu_out_f16_dev,
                                    uint32_t has_gpu_mask,
                                    uint32_t has_cpu_mask,
                                    uint32_t hidden,
                                    uint32_t batch,
                                    void* stream,
                                    std::string& err);

// B7: On-GPU interleaved Q8_16 activation quantizer (matches cpu_nvfp4 quantize_split_q8_16_interleaved bit-for-bit).
// Shrinks hybrid CPU MoE activation D2H by 2.67x and deletes CPU x_quant + xq_done_ barrier.
bool quantize_f32_to_q8_16_interleaved(const float* x_dev,
                                       int8_t* q_even_dev,
                                       int8_t* q_odd_dev,
                                       int32_t* bias12_dev,
                                       float* scales_dev,
                                       uint32_t hidden,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err);

using ::extensa::ops::moe_router_top8_and_plan_batch;

// Fused MoE Combine (GPU hits + optional CPU misses + gated shared expert) + HC Post-Residual + Optional Next RMSNorm.
bool moe_combine_post_residual_rmsnorm(float* R_dev,
                                       const float* routed_out_dev,
                                       const float* shared_out_dev,
                                       const float* shared_gate_scalars_dev,
                                       const void* cpu_out_dev,
                                       uint32_t has_gpu_mask,
                                       uint32_t has_cpu_mask,
                                       const float* inject_dev,
                                       const float* next_gamma_dev,
                                       float* xn_out_dev,
                                       uint32_t hidden,
                                       uint32_t hc,
                                       float eps,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err,
                                       bool cpu_out_f16 = false);

}  // namespace extensa::models::qwen4_moe::kernels
