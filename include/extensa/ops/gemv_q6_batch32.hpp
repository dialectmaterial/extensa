#pragma once

// Module: Single-pass B=2..32 Tensor-Core verify GEMM for Q6_32 and BF16 dense projections.
// Implementation: src/ops/gemv_q6_batch32.cu
// Targets: sm_80+ native MMA (mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32);
//   portable fallback to gemv_q6_batch_exact / gemv_bf16_batch_exact on < sm_80.
//
// Why: Multi-token lookup/speculative verification at B=9..32 previously ran as ceil(B/8)
// sequential 8-token tiles, reading all dense Q6/BF16 weights up to 4x per verify round.
// These kernels read every Q6Block1024 weight block and every BF16 weight element EXACTLY ONCE
// across all B <= 32 tokens, staging X in bank-conflict-free double-buffered SMEM (<= 8 KiB)
// and applying Q6's per-32 FP8-E4M3 group scale in exact FP32 outside MMA.

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Single-pass FP16 Tensor-Core batched Q6_32 GEMV for verify windows (2 <= batch <= 32,
// chunked cleanly in <= 32-token slices for batch > 32; batch == 1 routes to gemv_q6).
//   y[b * w.rows + r] = (q6(w)[r, :] * gs[r, c/32] * r_scales[r]) @ x[b, :]
//
// Properties:
//   - Reads every Q6Block1024Pod weight block ONCE across all B <= 32 tokens (4x less DRAM traffic at B=32).
//   - Unpacks Q6 integers [-32..+31] exactly into FP16 registers (10-bit mantissa -> 0 weight error).
//   - Applies per-32 group scale `gs` in exact FP32 outside MMA (zero FP16 scale underflow/overflow).
//   - Handles w.bf16_ref transparently via gemv_bf16_verify_tc_b32, w.is_nvfp4() / bitplane / <sm_80
//     cleanly via gemv_q6_batch_exact.
// Requires w.cols % 1024 == 0 (when using Q6 blocks).
bool gemv_q6_verify_tc_b32(const Q6Matrix& w,
                           const float* x_dev,
                           float* y_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err);

// Single-pass BF16 Tensor-Core batched BF16 GEMV for verify windows (2 <= batch <= 32,
// chunked cleanly in <= 32-token slices for batch > 32; batch == 1 routes to gemv_bf16).
//   y[b * rows + r] = W_bf16[r, :] @ x[b, :]
//
// Properties:
//   - Reads every BF16 weight element ONCE across all B <= 32 tokens (4x less DRAM traffic at B=32).
//   - Uses native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 on sm_80+ (zero weight conversion).
//   - Portable fallback to gemv_bf16_batch_exact on < sm_80 or when cols % 16 != 0.
// Requires cols % 8 == 0.
bool gemv_bf16_verify_tc_b32(const uint16_t* w_bf16_dev,
                             const float* x_dev,
                             float* y_dev,
                             uint32_t batch,
                             uint32_t rows,
                             uint32_t cols,
                             void* stream,
                             std::string& err);

// Single-pass B=2..32 Q6_32 verify GEMV consuming pre-converted FP16 activations `x_f16_dev`
// directly from L2 (halves activation traffic and eliminates per-CTA FP32->FP16 conversion).
// Falls back to gemv_q6_verify_tc_b32 when x_f16_dev == nullptr or on non-Q6 / < sm_80.
bool gemv_q6_verify_tc_b32_f16in(const Q6Matrix& w,
                                 const float* x_dev,
                                 const uint16_t* x_f16_dev,
                                 float* y_dev,
                                 uint32_t batch,
                                 void* stream,
                                 std::string& err);

// Fused 2-matrix Q6_32 wide verify GEMV sharing one input vector (e.g. GDN in_qkv + in_z).
// Single kernel launch, zero Split-K / cudaMemsetAsync, reads each weight once across B<=32.
bool gemv_q6_pair_wide(const Q6Matrix& w0,
                       const Q6Matrix& w1,
                       const float* x_dev,
                       const uint16_t* x_f16_dev,
                       float* y0_dev,
                       float* y1_dev,
                       uint32_t batch,
                       void* stream,
                       std::string& err);

// Fused 4-matrix Q6_32 wide verify GEMV sharing one input vector (QSA q + k + v + idx_qk).
// Single kernel launch, zero Split-K / cudaMemsetAsync on narrow k/v/idx_qk projections.
bool gemv_q6_qsa4_wide(const Q6Matrix& w0,
                       const Q6Matrix& w1,
                       const Q6Matrix& w2,
                       const Q6Matrix& w3,
                       const float* x_dev,
                       const uint16_t* x_f16_dev,
                       float* y0_dev,
                       float* y1_dev,
                       float* y2_dev,
                       float* y3_dev,
                       uint32_t batch,
                       void* stream,
                       std::string& err);

// Single-pass B=2..32 persistent Q6_32 lm_head + exact greedy argmax (both standard Q6Block1024Pod
// and repacked bitplane Q6ScreenBlock1024Pod + Q6Lo2Block1024Pod). Reads the entire vocab matrix
// ONCE across all batch <= 32 tokens (vs 4x passes in batch-8 screened argmax).
// Requires scratch_dev >= 680 * batch * sizeof(uint64_t) (~174 KiB at batch=32).
bool gemv_q6_lmhead_argmax_b32(const Q6Matrix& w,
                               const float* x_dev,
                               const uint16_t* x_f16_dev,
                               uint32_t batch,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               void* stream,
                               std::string& err);

// Single-pass B=2..32 persistent Q6_32 lm_head + exact top-K (1 <= top_k <= 64, both standard
// Q6Block1024Pod and repacked bitplane layout). Reads the vocab matrix ONCE across all batch <= 32 tokens.
uint64_t gemv_q6_lmhead_topk_b32_scratch_bytes(uint32_t batch, uint32_t top_k, uint32_t cols = 0u);

bool gemv_q6_lmhead_topk_b32(const Q6Matrix& w,
                             const float* x_dev,
                             const uint16_t* x_f16_dev,
                             uint32_t batch,
                             uint32_t top_k,
                             void* scratch_dev,
                             int32_t* out_ids_dev,
                             float* out_vals_dev,
                             void* stream,
                             std::string& err);

// Zero-memset Split-K Q6 hc.down (rows=256, cols=8192, 8 blocks) writing 8 unscaled partial planes
// into `partials_dev` (size 8 * batch * 256 floats), consumed directly by hc_up_silu_mix_wide(..., split_k=8).
// Optionally fuses `block_inject_bf16` ([4, 8192] BF16 -> `inject_out_dev` [batch, 4] FP32) onto
// idle SMs in the same kernel launch (zero cudaMemsetAsync, zero atomicAdd, exact FP32).
bool hc_down_splitk_wide(const Q6Matrix& down,
                         const float* xn_dev,
                         float* partials_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err,
                         const uint16_t* block_inject_bf16 = nullptr,
                         float* inject_out_dev = nullptr,
                         const uint16_t* xn_f16_dev = nullptr);

// Single-pass zero-memset exact FP32-accumulate BF16 GEMV for wide batches (1 <= batch <= 32,
// e.g. router_gate [256, 2048]): reads BF16 weights ONCE across all batch tokens with PDL.
bool gemv_bf16_wide_exact(const uint16_t* w_bf16_dev,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream,
                          std::string& err);

// Fused zero-memset single-launch BF16 pair GEMV for wide verify (1 <= batch <= 32, e.g. GDN in_a + in_b).
// Uses 2-term BF16 Tensor-Core accumulation (~15-bit mantissa) on sm_80+ with cols % 32 == 0,
// falling back to exact FP32-accumulate SIMT otherwise. Zero cudaMemsetAsync / atomicAdd, PDL-safe.
bool gemv_bf16_pair_wide(const uint16_t* w_a_bf16_dev,
                         const uint16_t* w_b_bf16_dev,
                         const float* x_dev,
                         float* y_a_dev,
                         float* y_b_dev,
                         uint32_t batch,
                         uint32_t rows,
                         uint32_t cols,
                         void* stream,
                         std::string& err);

// PDL-chained FP32 -> FP16 vector conversion (keeps Blackwell PDL overlap unbroken before wide TC kernels).
bool convert_f32_to_f16_pdl(const float* src_dev,
                            uint16_t* dst_dev,
                            uint32_t n,
                            void* stream,
                            std::string& err);

}  // namespace extensa::ops
