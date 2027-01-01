#pragma once

#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/tensor_views.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Unified Blackwell sm_120a W4A4 batched GEMM mode for C=16..32 concurrent decode/rollout steps.
// Supports both scale_vec::4X (NVFP4 group-16 UE4M3, Qwen4) and scale_vec::2X (MXFP4 group-32 UE8M0, NemoChonk).
enum class W4A4ScaleMode : uint8_t {
    Nvfp4_4X = 0,  // group-16 UE4M3 scales + per-row FP32 scales
    Mxfp4_2X = 1,  // group-32 UE8M0 scales
};

// Returns true iff the active GPU is sm_120+ and binary contains sm_120a mxf4nvf4 batched W4A4 kernels.
bool w4a4_batched_gemm_supported(W4A4ScaleMode mode = W4A4ScaleMode::Nvfp4_4X);

// Scratch bytes required for quantized activations [batch, cols] in W4A4 batched GEMM (256-byte aligned).
uint64_t w4a4_batched_act_scratch_bytes(uint32_t batch, uint32_t cols, W4A4ScaleMode mode);

// Scratch bytes required for grouped MoE NVFP4 W4A4 batched GEMM (256-byte aligned).
uint64_t w4a4_batched_moe_nvfp4_scratch_bytes(uint32_t batch,
                                              uint32_t total_pairs,
                                              uint32_t hidden_size,
                                              uint32_t inter_size);

// Dense NVFP4 (scale_vec::4X) batched W4A4 GEMM for C=16..32 (TM=32/64 tile dispatch).
//   Y_f32[batch, w.rows] = X_f32[batch, w.cols] @ W_nvfp4[w.rows, w.cols]^T
bool w4a4_batched_dense_nvfp4_gemm(const Nvfp4Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   void* act_scratch_dev,
                                   void* stream,
                                   std::string& err,
                                   bool apply_rht128 = false);

// Grouped MoE NVFP4 (scale_vec::4X) batched W4A4 GEMM for C=16..32 concurrent tokens.
bool w4a4_batched_moe_nvfp4_gemm(const MoeRoutePlanView& plan,
                                 const Nvfp4ExpertLayout& layout,
                                 const float* x_f32_dev,
                                 float* out_f32_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 void* stream,
                                 std::string& err,
                                 bool zero_out = true);

// Dense MXFP4 (scale_vec::2X) batched W4A4 GEMM primitive (inherited by NemoChonk-95B for C=16..32).
//   w_fp4_dev: [rows, cols/2], w_ue8m0_dev: [rows, cols/32], x_f32_dev: [batch, cols], y_f32_dev: [batch, rows].
bool w4a4_batched_dense_mxfp4_gemm(const uint8_t* w_fp4_dev,
                                   const uint8_t* w_ue8m0_dev,
                                   uint32_t rows,
                                   uint32_t cols,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   void* act_scratch_dev,
                                   void* stream,
                                   std::string& err);

}  // namespace extensa::ops
