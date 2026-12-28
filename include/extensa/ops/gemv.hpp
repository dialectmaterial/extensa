#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// y[rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[cols]
// Requires cols % 16 == 0.
bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);

// Batched weight-reuse FP8 GEMV for 1 <= batch <= 8:
//   y[b, rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[b, cols]
// Reads W_fp8 ONCE across all `batch` vectors (no BF16 dequant buffer, ~4x faster than cuBLAS at B<=8).
bool gemv_fp8_batch(const Fp8Matrix& w,
                    const float* x_dev,
                    float* y_dev,
                    uint32_t batch,
                    void* stream,
                    std::string& err);

// Block-32 OCP MXFP8 GEMV (FP8-E4M3 weights + UE8M0 scale per 32 contiguous K elements, FP32 activations):
//   y[b, rows] = (W_mxfp8[rows, cols] * ue8m0(scales[rows, cols/32])) @ x[b, cols]
// Requires cols % 32 == 0. Supports dense_bf16 fallback (w.bf16_ref != nullptr).
bool gemv_mxfp8(const MxFp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_mxfp8_batch(const MxFp8Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// NVFP4 (Four-over-Six, group=16) single-token & batched Blackwell TC GEMV:
//   y[b, rows] = (e2m1(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// Fused NVFP4 (4/6) Gate + Up + SwiGLU for 1 <= batch (DFlash2 MLP: eliminates 10 launches + 3.84 MB traffic/round):
//   out[b, r] = silu(W_gate[r] @ x[b]) * (W_up[r] @ x[b])
bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err);

// Q6_32 (6-bit uniform signed [-31..+31], group=32 FP8 scales, per-row F32 scale) Blackwell TC GEMV:
//   y[b, rows] = (q6(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   const uint16_t* x_f16_dev = nullptr);

// Fused multi-projection GDN input decode GEMV (1 launch instead of 3 -> -60 launches/round!):
//   y_qkv = w_qkv @ x,  y_z = w_z @ x,  y_a = w_in_a_bf16 @ x,  y_b = w_in_b_bf16 @ x
// Optional pre-converted FP16 `x_f16_dev` skips FP32->FP16 conversion in all Q6 CTAs.
bool gemv_q6_gdn_inputs_fused(const Q6Matrix& w_qkv,
                              const Q6Matrix& w_z,
                              const uint16_t* w_in_a_bf16,
                              const uint16_t* w_in_b_bf16,
                              uint32_t ab_rows,
                              const float* x_dev,
                              float* y_qkv_dev,
                              float* y_z_dev,
                              float* y_a_dev,
                              float* y_b_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev = nullptr);

// Fused multi-projection QSA input decode GEMV (1 launch instead of 4 -> -30 launches/round!):
//   y_q = w_q @ x,  y_k = w_k @ x,  y_v = w_v @ x,  y_idx = w_idx @ x
// Optional pre-converted FP16 `x_f16_dev` skips FP32->FP16 conversion in all 616 CTAs.
bool gemv_q6_qsa_inputs_fused(const Q6Matrix& w_q,
                              const Q6Matrix& w_k,
                              const Q6Matrix& w_v,
                              const Q6Matrix& w_idx,
                              const float* x_dev,
                              float* y_q_dev,
                              float* y_k_dev,
                              float* y_v_dev,
                              float* y_idx_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev = nullptr);

// CUDA-Graph-safe indirect-row batched Q6_32 GEMV for dynamic draft-head supplements:
//   y[b * max_rows + r] = W_q6[row_ids_dev[r], :] @ x[b, :]  for r < min(max_rows, *n_rows_dev).
bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);

// Zero-loop 16-rows/CTA fused Q6_32 lm_head + exact argmax (1 <= batch <= 8, 16x less DRAM traffic than FP32 logits!).
// `scratch_dev` needs >= ceil(rows / 16) * batch * 8 bytes (~970 KB for 248K vocab, batch=8).
bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err);

// Persistent fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64).
// Full-grid workspace: 104 CTAs, or on large Blackwell 336 for K <= 32 and batch*K <= 256,
// 240 otherwise. Small vocabularies launch at most ceil(rows / 16) CTAs.
uint64_t gemv_q6_lmhead_topk_scratch_bytes(uint32_t cols, uint32_t batch, uint32_t top_k);
bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err);

// Zero-extra-VRAM split-plane Q6_32 bit-plane layout for Phase 9A bit-exact screened lm_head:
// Repacks Q6Matrix.blocks IN-PLACE from Q6Block1024Pod (800 B/blk) into two contiguous planes (same 800 B/blk!):
//   Plane 0 (68% of bytes): rows * (cols/1024) * 544 B = {hi4[64] (bits 5..2), gs[32]}
//   Plane 1 (32% of bytes): rows * (cols/1024) * 256 B = {lo2_pair[32] (bits 1..0)}
// Idempotent; no-op on sm_61 or bf16_ref. All gemv_q6* functions transparently dispatch bit-plane matrices.
bool q6_repack_bitplane_inplace(const Q6Matrix& w, void* stream, std::string& err);
bool q6_is_bitplane(const Q6Matrix& w);
bool q6_is_bitplane_hi4(const Q6Matrix& w);
void q6_unregister_bitplane(const void* blocks_ptr);
void q6_clear_bitplane_registry(bool free_device_mem = true);

// Phase 9A bit-exact screened lm_head (always enabled for greedy T==0 on non-sm_61 bitplane matrices).
bool screened_lmhead_enabled();

// Prime the per-device grid hint at model load. Unprimed devices use the small grids.
void cache_decode_grid_hint();
bool large_blackwell_decode();
bool moe_stream8_enabled();

inline uint32_t lmhead_screen_ctas() {
    return large_blackwell_decode() ? 336u : 104u;
}

// Each finalizer warp merges two 16-lane lists. All eight lists need equal trip counts.
inline uint32_t draft_lmhead_ctas() {
    constexpr uint32_t small = 104u, large = 336u;
    static_assert(small % 8u == 0u && large % 8u == 0u);
    return large_blackwell_decode() ? large : small;
}

inline uint64_t draft_lmhead_scratch_floats(uint32_t batch) {
    // 16 uint64 keys plus the FP32 maximum and sum per row and CTA.
    return static_cast<uint64_t>(batch) * draft_lmhead_ctas() * 34u;
}

// Runtime overrides for Blackwell sm_120a dense/MoE/lm_head optimizations (used by internal parity tests):
bool q6_fuse_inputs_enabled();
void q6_fuse_inputs_set_override(int mode);

bool pdl_v2_enabled();
void pdl_v2_set_override(int mode);
// Wave 5B review 9d: current runtime override (-1 = auto/env); tests save/restore with this.
int pdl_v2_get_override();

// Wave 5B: SINGLE shared EXTENSA_PDL_EARLY_TRIGGER helper (defined once in src/ops/gemv_q6.cu,
// cached on first use; unset or empty = default on, "0" = off). Every PDL-v2 early-trigger site
// (MoE gate_up P6, hc_up P1, P2/P3/P4 hc_ple/dflash2) must call this helper -- never re-parse the
// env locally and never call getenv in the token loop. pdl_early_trigger_set_override() is a
// test-only runtime override (-1 = auto/env).
bool pdl_early_trigger_enabled();
void pdl_early_trigger_set_override(int mode);

// Two-stage register-pipelined persistent T>0 lm_head top-K (default ON; EXTENSA_LMHEAD_TOPK_PIPE=0 disables).
bool lmhead_topk_pipe_enabled();
void lmhead_topk_pipe_set_override(int mode);

// Scratch bytes required for bit-exact screened Q6_32 lm_head argmax (chunked at min(max_batch, 8)).
uint64_t gemv_q6_lmhead_screen_scratch_bytes(uint32_t rows,
                                             uint32_t cols,
                                             uint32_t max_batch,
                                             uint32_t max_top_k = 64u);

// Bit-exact screened Q6_32 lm_head argmax (any batch >= 1, chunked in <=8 slices):
// Pass 1 reads ONLY Plane 0 (hi4 + gs = 68% of bytes) to compute provable intervals [c - m, c + m];
// Pass 2 runs exact 4-warp Split-K FP16 TC dot products ONLY on surviving rows (ub >= thr).
// Produces 100% bit-exact argmax vs full gemv_q6_lmhead_argmax_batch!
bool gemv_q6_lmhead_screened_argmax_batch(const Q6Matrix& w,
                                          const float* x_dev,
                                          uint32_t batch,
                                          void* scratch_dev,
                                          int32_t* out_ids_dev,
                                          void* stream,
                                          std::string& err,
                                          uint32_t* out_survivors_dev = nullptr);

// Fused 4-way Split-K Q6_32 down + 2-tile 64-block FP8 up Hyper-Connection Read (batch <= 8):
//   1. hc_down_splitk_q6_tc_kernel: 4-way Split-K Q6_32 down[256, 8192] + fused block_inject (64+4=68 blocks, 2.6 waves on 26 SMs!).
//   2. hc_up_silu_mix_4sk_fp8_tc_kernel: 64 blocks (2 tiles of 16 hidden dims/block) -> 4x less partial reduction + expf overhead!
bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16 = nullptr,
                                float* inject_out_dev = nullptr,
                                uint16_t* mixed_f16_dev = nullptr);

// Convert `n` contiguous FP32 values to IEEE FP16 on device.
bool convert_f32_to_f16(const float* src_dev,
                        uint16_t* dst_dev,
                        uint32_t n,
                        void* stream,
                        std::string& err);

// Fused Split-K Hyper-Connection Read (2 kernels total instead of 5: eliminates gr_down_silu, gr_pre_gated_mix,
// and fixes hc.down's 16-block SM under-utilization -> 128 blocks!):
//   1. hc_down_splitk_fp8_batch: computes 8-way Split-K partial of down[256, 8192] @ xn[B, 8192] into `partial_dev` (size >= 8*B*256 floats).
//   2. hc_up_silu_mix_fp8_batch: reduces partial -> silu(x/4) -> up[8192, 256] -> mixed[B, 2048] = 0.25 * sum_c xn[B,c] * sigmoid(gate[B,c]).
// Requires 1 <= batch <= 8, down.rows == 256, down.cols == 8192, up.rows == 8192, up.cols == 256.
bool hc_read_fused_fp8_batch(const Fp8Matrix& down,
                             const Fp8Matrix& up,
                             const float* xn_dev,
                             float* partial_dev,
                             float* mixed_dev,
                             uint32_t batch,
                             void* stream,
                             std::string& err,
                             const uint16_t* block_inject_bf16 = nullptr,
                             float* inject_out_dev = nullptr);

// Wave 5B F1 (w5a-q6-fusions): Q6 hc.down Split-K GEMV fused with the residual + per-stream
// RMSNorm prologue (gr_post_residual_rmsnorm) and the block_inject gate over the NEW residual.
// ResMode 1 = PostAttn (block_out_dev), ResMode 2 = MoeCombine (routed_dev + sigmoid(moe_gate_dev) *
// shared_dev, has_cpu_mask == 0 guaranteed by the caller). R_in_dev is read-only and R_out_dev is
// write-only and must NOT alias R_in (designated writer CTAs publish R_new while other CTAs still
// stream R_in); engine wiring uses a ping-pong R scratch allocated once at init. Partial R overlap
// (aliasing R_in with any input the kernel streams) is UNSUPPORTED. batch 1..8, Q6 down[256,8192]
// + FP8 up[8192,256], not sm_61.
bool hc_read_fused_q6_fp8_batch_with_residual(const Q6Matrix& down,
                                              const Fp8Matrix& up,
                                              const float* R_in_dev,
                                              float* R_out_dev,
                                              const float* block_out_dev,
                                              const float* inject_in_dev,
                                              const float* gamma_dev,
                                              float eps,
                                              float* xn_dev,
                                              float* partial_dev,
                                              float* mixed_dev,
                                              uint32_t batch,
                                              void* stream,
                                              std::string& err,
                                              const uint16_t* block_inject_bf16 = nullptr,
                                              float* inject_out_dev = nullptr,
                                              uint16_t* mixed_f16_dev = nullptr,
                                              int res_mode = 1,
                                              const float* routed_dev = nullptr,
                                              const float* shared_dev = nullptr,
                                              const float* moe_gate_dev = nullptr);

// Wave 5B F3 (w5a-q6-fusions): forward-fused GDN output RMSNorm * sigmoid(z) + gdn_out Q6 GEMV
// for B == 1 (1 launch instead of gdn_out_norm_gate_v2 + gemv_q6). attn_dev and z_dev must not
// alias (the kernel preloads z[blk=0] before pdl_wait()); attn/z/gamma/y must be 16 B aligned and
// head_dim == 128 (cols % 1024 == 0); otherwise fall back to the legacy pair.
bool gemv_q6_gdn_out_norm_gate_b1(const Q6Matrix& w,
                                  const float* attn_dev,
                                  const float* z_dev,
                                  const float* gamma_dev,
                                  float* y_dev,
                                  float eps,
                                  void* stream,
                                  std::string& err);

// Wave 5B F6-PLE1 (w5a-q6-fusions): fused ple_dequant_fp8 (in-SMEM 2 KB raw FP8 dequant) +
// ple_key_proj [8192,2048] + ple_val_proj [2048,2048] Q6 GEMVs in ONE heterogeneous PDL-v2
// launch (3 -> 1). cols must be 2048 and rows % 4 == 0 for both projections.
bool gemv_q6_ple_key_val_fused(const Q6Matrix& key_w,
                               const Q6Matrix& val_w,
                               const uint8_t* ple_fp8_dev,
                               float weight_scale,
                               float* key_out_dev,
                               float* val_out_dev,
                               void* stream,
                               std::string& err);
// y[rows] = W_bf16[rows, cols] @ x[cols]
// Requires cols % 8 == 0.
bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err);

// Batched weight-reuse BF16 GEMV for 1 <= batch <= 8:
//   y[b, rows] = W_bf16[rows, cols] @ x[b, cols]
bool gemv_bf16_batch(const uint16_t* w_bf16_dev,
                     const float* x_dev,
                     float* y_dev,
                     uint32_t batch,
                     uint32_t rows,
                     uint32_t cols,
                     void* stream,
                     std::string& err);

// Non-atomic paired BF16 GEMV for dual small-row matrices (e.g. gdn_in_a + gdn_in_b [32, 2048] -> 64 CTAs):
//   y_a[b, rows] = w_a[rows, cols] @ x[b, cols]
//   y_b[b, rows] = w_b[rows, cols] @ x[b, cols]
// Eliminates cudaMemsetAsync + split-K atomics and halves launch overhead.
bool gemv_bf16_pair_batch(const uint16_t* w_a_bf16_dev,
                          const uint16_t* w_b_bf16_dev,
                          const float* x_dev,
                          float* y_a_dev,
                          float* y_b_dev,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream,
                          std::string& err);

// Wave 5B F2 (w5a-router-moe-pdl): fused BF16 router GEMV + top-8 softmax + device route plan
// (replaces gemv_bf16_batch + moe_router_top8_and_plan_batch for the BF16 lw.router_gate path).
// BF16 fused router is supported ONLY for 1 <= batch <= 8; the Q6 router (router_gate_q6) and
// wider batches stay on the legacy gemv path. Writes ids/weights in the standard separate layout
// (pack_weights_after_ids == false semantics -- callers needing the packed ids||weights layout
// keep the legacy kernel). done_cnt_dev is a persistent 4-byte zero-initialized device counter
// that the last CTA self-resets to 0 (100% CUDA-graph-replay safe, zero per-replay memset).
bool moe_router_bf16_top8_plan_batch(const uint16_t* router_gate_bf16_dev,
                                     const float* x_dev,
                                     float* logits_out_dev,
                                     int32_t* ids_dev,
                                     float* weights_dev,
                                     const int32_t* layer_expert_to_slot_dev,
                                     const uint8_t* cache_base,
                                     uint64_t slot_bytes,
                                     uint32_t batch,
                                     uint32_t* done_cnt_dev,
                                     const uint8_t** out_unique_slots_dev,
                                     uint32_t* out_unique_off_dev,
                                     uint32_t* out_unique_cnt_dev,
                                     uint32_t* out_pair_tok_dev,
                                     float* out_pair_w_dev,
                                     uint32_t* out_num_unique_hits_dev,
                                     void* stream,
                                     std::string& err);

// Fused top-K NVFP4 routed experts (ModelOpt raw safetensors packed slot layout):
//   inter_dev[k, r] = silu(gate_k[r] @ x) * (up_k[r] @ x)    for k=0..topk-1, r=0..inter_dim-1
//   out_dev[r]      = sum_{k=0..topk-1} weights_dev[k] * (down_k[r] @ inter_dev[k])
// slot_ptrs_dev points to an array of `topk` device pointers, each pointing to a packed
// Qwen4A3BShape::kExpertSlotBytes slot in VRAM (either cache hit or staging slab).
bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err,
                        float gate_softcap = 0.0f,
                        float up_softcap = 0.0f);

// Fused Shared Expert for 1 <= batch <= 8: replaces 5 separate kernels (shared_gate, shared_up, swiglu,
// shared_down, shared_expert_gate) with 1 x->FP16 pre-convert (reusable by MoE!) + 2 zero-barrier TC kernels!
// Writes x_f16_dev [batch, hidden_size] (FP16), out_dev [batch, hidden_size], gate_scalar_dev [batch].
bool shared_expert_fused_fp8_batch(const Fp8Matrix& gate_w,
                                   const Fp8Matrix& up_w,
                                   const Fp8Matrix& down_w,
                                   const uint16_t* expert_gate_bf16,
                                   const float* x_dev,
                                   uint16_t* x_f16_dev,
                                   uint16_t* inter_f16_dev,
                                   float* out_dev,
                                   float* gate_scalar_dev,
                                   uint32_t batch,
                                   void* stream,
                                   std::string& err);

// Fused Block-32 MXFP8 Shared Expert for 1 <= batch <= 16:
//   W8A16 FP16 Tensor Core (mma.sync.aligned.m16n8k16) with per-32-K FP32 UE8M0 scaling
//   (zero activation quantization error, zero FP16 scale underflow, full sm_120a/121a/89/86 parity).
//   Supports dense_bf16 fallback when bf16_ref != nullptr.
// Writes x_f16_dev [batch, hidden_size] (FP16, reusable by MoE!), out_dev [batch, hidden_size], gate_scalar_dev [batch].
// inter_f16_dev needs >= batch * gate_w.rows * sizeof(uint16_t) bytes.
bool shared_expert_fused_mxfp8_batch(const MxFp8Matrix& gate_w,
                                     const MxFp8Matrix& up_w,
                                     const MxFp8Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool x_f16_ready = false);

// Phase 14A: Fused Blackwell NVFP4 Shared Expert (Gate+Up+SwiGLU + shared_expert_gate + x->FP16 + Down,
// optionally fusing `* sigmoid(gate_scalar[b])` into the Down store epilogue when apply_sigmoid_gate == true).
// Handles 1 <= batch <= 16 in 2 kernel launches total (eliminates standalone f32->f16 conversion launch!).
// Requires gate_w.cols % 64 == 0, gate_w.rows % 64 == 0, down_w.rows == gate_w.cols, down_w.cols == gate_w.rows.
bool shared_expert_fused_nvfp4_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const Nvfp4Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool apply_sigmoid_gate = false,
                                     bool x_f16_ready = false);

// Phase 14A: Fused Blackwell NVFP4 Hyper-Connection Read (4-way Split-K NVFP4 hc.down + block_inject,
// 2-tile 64-block NVFP4 hc.up + silu(x/4) + pre_gated_mix). Supports 1 <= batch <= 8, [256, 8192] & [8192, 256].
bool hc_read_fused_nvfp4_batch(const Nvfp4Matrix& down,
                               const Nvfp4Matrix& up,
                               const float* xn_dev,
                               float* partial_dev,
                               float* mixed_dev,
                               uint32_t batch,
                               void* stream,
                               std::string& err,
                               const uint16_t* block_inject_bf16 = nullptr,
                               float* inject_out_dev = nullptr);

// Returns true when Blackwell sm_100+/sm_120a native W4A4 FP4 Tensor Core prefill MoE is available & enabled
// (default enabled on sm_100+, toggleable via EXTENSA_PREFILL_FP4_TC=1/0).
bool prefill_fp4_tc_enabled();

// Minimum token multiplicity per expert routed to native W4A4 FP4 TC (wide-tile N=64/N=128 kernels).
uint32_t prefill_fp4_tc_min_cnt();

// Scratch bytes required for quantized NVFP4 activations of shape [n_rows, cols] (data + UE4M3 scales + FP32 row scales).
inline uint64_t nvfp4_act_scratch_bytes(uint32_t n_rows, uint32_t cols) {
    const uint64_t data_b = (static_cast<uint64_t>(n_rows) * (cols >> 1) + 255ull) & ~255ull;
    const uint64_t sc_b = (static_cast<uint64_t>(n_rows) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t rsc_b = (static_cast<uint64_t>(n_rows) * sizeof(float) + 255ull) & ~255ull;
    return data_b + sc_b + rsc_b;
}

// Grouped batched NVFP4 routed experts for B <= 32 tokens (prefill & DFlash2 verification):
// Reads each unique hit expert's weights ONCE across up to 8 routed tokens!
// When x_f16_dev != nullptr, uses zero-barrier direct-FP16 TC kernels (~275+ GB/s, 87% GDDR7 roof!).
// If x_f16_ready is true, skips converting x_dev -> x_f16_dev (reusing shared_expert_fused's x_f16!).
// When x_fp4_scratch_dev & inter_fp4_scratch_dev are supplied on Blackwell sm_120a with batch >= 1024
// (or force_fp4_tc = true), high-multiplicity experts (cnt >= 32) run on native mma.m16n8k64 NVFP4 Tensor Cores!
// With fixed_acc_dev ([batch * hidden * 2] floats, zeroed by the caller) the batched FP16/FP4 tensor-core kernels
// accumulate there exactly and in any CTA order, so repeat runs match bit for bit; moe_fixed_acc_add_f32 adds it
// to out_dev after the last wave. Other paths (batch < 64, sm_61, fallbacks) and nonfinite or >= 2^15
// contributions still use float atomics on out_dev, which keeps zero_out semantics unchanged.
bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
                                 const uint32_t* unique_off_dev,
                                 const uint32_t* unique_cnt_dev,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok_dev,
                                 const float* pair_w_dev,
                                 const float* x_dev,
                                 float* inter_dev,
                                 float* out_dev,
                                 uint32_t batch,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t down_data_off,
                                 uint64_t down_scale_off,
                                 uint64_t meta_off,
                                 void* stream,
                                 std::string& err,
                                 bool zero_out = true,
                                 uint16_t* x_f16_dev = nullptr,
                                 bool x_f16_ready = false,
                                 const uint32_t* num_unique_dev = nullptr,
                                 float gate_softcap = 0.0f,
                                 float up_softcap = 0.0f,
                                 uint8_t* x_fp4_scratch_dev = nullptr,
                                 bool x_fp4_ready = false,
                                 uint8_t* inter_fp4_scratch_dev = nullptr,
                                 uint32_t wave_total_pairs = 0u,
                                 bool wave_has_small_cnt = true,
                                 bool force_fp4_tc = false,
                                 float* fixed_acc_dev = nullptr);

// out[i] += the exact fixed-point sum held in acc[2i], acc[2i + 1], for n (even) routed-MoE outputs.
bool moe_fixed_acc_add_f32(const float* acc_dev, float* out_dev, size_t n, void* stream, std::string& err);

// sm_61 Pascal dp4a grouped NVFP4 routed experts: same contract as nvfp4_experts_batch_grouped
// using int8-unpacked E2M1 __dp4a kernels (separate entry so the FP16/FP4 TC path stays untouched).
// x_q8_scratch: batch*hidden q8 bytes; x_sc_scratch: batch*(hidden/32) scale floats;
// inter_q8: pairs*inter q8 bytes; inter_sc: pairs*(inter/16) scale floats.
bool nvfp4_experts_batch_grouped_q8(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    uint8_t* x_q8_scratch,
                                    float* x_sc_scratch,
                                    uint8_t* inter_q8,
                                    float* inter_sc,
                                    float* out_dev,
                                    uint32_t batch,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    void* stream,
                                    std::string& err,
                                    bool zero_out = true,
                                    bool x_q8_ready = false,
                                    const uint32_t* num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f,
                                    // max routed tokens on any one expert of this call; enables
                                    // the P4 register-tiled prefill kernel when >= 16 (0 = fallback).
                                    uint32_t max_cnt = 0u);

// Device-side exactness check of the dual-PRMT E2M1->int8 LUT: writes 32 int32 (16 codes x 2 words,
// each word = 4 bytes of the repeated code) so unit tests can assert every code maps to 2x magnitude.
bool fp4_i8_lut_sm61_check(int32_t* host_out32, void* stream, std::string& err);

// sm_61 INT8 scratch slab lifecycle: ensure_sm61_q8_scratch pre-allocates outside CUDA stream
// capture (call once at startup); reset_sm61_q8_scratch_state(false) must be called only after
// cudaDeviceReset succeeds (--idle-sleep) so bookkeeping stays intact if teardown fails and no
// CUDA call runs against a destroyed context after success.
bool ensure_sm61_q8_scratch(std::string& err);
void release_sm61_q8_scratch();
void reset_sm61_q8_scratch_state(bool free_device_mem = false);

}  // namespace extensa::ops
