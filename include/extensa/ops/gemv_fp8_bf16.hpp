#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstddef>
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

// Prime the per-device grid hint at model load. Unprimed devices use the small grids.
void cache_decode_grid_hint();
bool large_blackwell_decode();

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

bool pdl_v2_enabled();
void pdl_v2_set_override(int mode);
// current runtime override (-1 = auto/env); tests save/restore with this.
int pdl_v2_get_override();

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

// Bit-exact FP32 batched BF16 GEMV (batch >= 1; B=1 routes untouched to gemv_bf16):
// Matches gemv_bf16's exact reduction stride/order (e.g. Mistral 5 GDP decay_beta [96, 3072] & small projections).
bool gemv_bf16_batch_exact(const uint16_t* w_bf16_dev,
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

// Fused Block-32 MXFP8 Shared Expert for 1 <= batch <= 32:
//   W8A16 FP16 Tensor Core (mma.sync.aligned.m16n8k16) with per-32-K FP32 UE8M0 scaling
//   (zero activation quantization error, zero FP16 scale underflow, full sm_120a/121a/89/86 parity).
//   Single weight read across up to 32 tokens (NTiles = 1/2/4). Supports dense_bf16 fallback when bf16_ref != nullptr.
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

}  // namespace extensa::ops
