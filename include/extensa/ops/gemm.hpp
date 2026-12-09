#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Returns true when FP8-E4M3 Tensor Core dense prefill (cublasLt) is supported & enabled
// (default ON on sm_89+ / Ada & Blackwell, toggleable via EXTENSA_PREFILL_FP8_TC=1/0).
bool prefill_fp8_tc_enabled();

// Lightweight cuBLAS/cuBLASLt Tensor Core wrapper for batched prefill GEMMs (B >= 2).
class BlasContext {
public:
    BlasContext() = default;
    ~BlasContext();

    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    bool init(void* stream, std::string& err);
    bool set_workspace(void* ws_dev, uint64_t bytes, std::string& err);
    void release();
    bool is_sm61() const { return is_sm61_; }

    // Y[B, rows] = X[B, cols] @ (W_fp8[rows, cols] * row_scales[rows])^T
    // Uses `w_bf16_scratch` (at least rows * cols * 2 bytes) and `x_bf16_scratch` (at least B * cols * 2 bytes)
    // to execute on Blackwell BF16 Tensor Cores with FP32 accumulation!
    bool gemm_fp8_batch(const Fp8Matrix& w,
                        const float* x_f32_dev,
                        float* y_f32_dev,
                        uint32_t batch,
                        uint16_t* w_bf16_scratch,
                        uint16_t* x_bf16_scratch,
                        void* stream,
                        std::string& err);

    // Y[B, rows] = X[B, cols] @ (W_mxfp8[rows, cols] * ue8m0(scales[rows, cols/32]))^T
    bool gemm_mxfp8_batch(const MxFp8Matrix& w,
                          const float* x_f32_dev,
                          float* y_f32_dev,
                          uint32_t batch,
                          uint16_t* w_bf16_scratch,
                          uint16_t* x_bf16_scratch,
                          void* stream,
                          std::string& err);

    // Y[B, rows] = X[B, cols] @ (e2m1(W) * fp8(group_scales) * row_scales)^T
    bool gemm_nvfp4_batch(const Nvfp4Matrix& w,
                          const float* x_f32_dev,
                          float* y_f32_dev,
                          uint32_t batch,
                          uint16_t* w_bf16_scratch,
                          uint16_t* x_bf16_scratch,
                          void* stream,
                          std::string& err);

    // Y[B, rows] = X[B, cols] @ (Q6_32(W) * fp8(group_scales) * row_scales)^T
    bool gemm_q6_batch(const Q6Matrix& w,
                       const float* x_f32_dev,
                       float* y_f32_dev,
                       uint32_t batch,
                       uint16_t* w_bf16_scratch,
                       uint16_t* x_bf16_scratch,
                       void* stream,
                       std::string& err);

    // Y[B, rows] = X[B, cols] @ W_bf16[rows, cols]^T
    bool gemm_bf16_batch(const uint16_t* w_bf16_dev,
                         const float* x_f32_dev,
                         float* y_f32_dev,
                         uint32_t batch,
                         uint32_t rows,
                         uint32_t cols,
                         uint16_t* x_bf16_scratch,
                         void* stream,
                         std::string& err);

    // Dequant-once / pre-converted BF16 Tensor Core helpers (eliminates 11x redundant per-tile weight unpacks in prefill!):
    bool dequant_q6_to_bf16(const Q6Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool dequant_fp8_to_bf16(const Fp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool dequant_mxfp8_to_bf16(const MxFp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool convert_f32_to_bf16(const float* src_f32, uint16_t* dst_bf16, uint32_t numel, void* stream, std::string& err);
    bool gemm_bf16_raw(const uint16_t* w_bf16_dev,
                       const uint16_t* x_bf16_dev,
                       float* y_f32_dev,
                       uint32_t batch,
                       uint32_t rows,
                       uint32_t cols,
                       void* stream,
                       std::string& err);
    bool gemm_bf16_raw_to_bf16(const uint16_t* w_bf16_dev,
                               const uint16_t* x_bf16_dev,
                               uint16_t* y_bf16_dev,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols,
                               void* stream,
                               std::string& err);

    // Phase 7A: Blackwell / Ada FP8-E4M3 Tensor Core dense prefill via cublasLt.
    // Q6_32 -> FP8-E4M3 scales (q * gs) from [-7936, +7936] into [-448, +448]; pass kQ6Fp8Alpha
    // with w.row_scales as w_row_scales_dev to recover exact unscaled product.
    static constexpr float kQ6Fp8Alpha = (31.0f * 256.0f) / 448.0f;

    bool fp8_tc_supported() const { return cc_ >= 89 && lt_handle_ != nullptr; }

    bool dequant_q6_to_fp8(const Q6Matrix& w, uint8_t* dst_fp8, void* stream, std::string& err);
    bool dequant_mxfp8_to_fp8(const MxFp8Matrix& w,
                              uint8_t* dst_fp8,
                              float* dst_row_scales,
                              void* stream,
                              std::string& err);
    bool quantize_f32_to_fp8_rowwise(const float* src_f32,
                                     uint8_t* dst_fp8,
                                     float* dst_row_scales,
                                     uint32_t rows,
                                     uint32_t cols,
                                     void* stream,
                                     std::string& err);
    // Phase 7C: Single-pass F32 -> (FP8 + per-row scale) AND BF16 (keeps GDN 512-tok super-tile L2-hot!).
    bool quantize_f32_to_fp8_and_bf16(const float* src_f32,
                                      uint8_t* dst_fp8,
                                      float* dst_row_scales,
                                      uint16_t* dst_bf16,
                                      uint32_t rows,
                                      uint32_t cols,
                                      void* stream,
                                      std::string& err);
    bool quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16,
                                      uint8_t* dst_fp8,
                                      float* dst_row_scales,
                                      uint32_t rows,
                                      uint32_t cols,
                                      void* stream,
                                      std::string& err);
    bool silu_scale_quantize_f32_to_fp8(const float* src_f32,
                                        uint8_t* dst_fp8,
                                        float* dst_row_scales,
                                        uint32_t rows,
                                        uint32_t cols,
                                        float mul,
                                        void* stream,
                                        std::string& err);
    bool fill_f32(float* dst_f32, float value, uint32_t count, void* stream, std::string& err);

    // Y_f32[batch, rows] = alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_row_scales[rows] * x_tok_scales[batch]
    // Either scale pointer may be nullptr (treated as 1.0f).
    bool gemm_fp8_raw(const uint8_t* w_fp8_dev,
                      const float* w_row_scales_dev,
                      const uint8_t* x_fp8_dev,
                      const float* x_tok_scales_dev,
                      float* y_f32_dev,
                      uint32_t batch,
                      uint32_t rows,
                      uint32_t cols,
                      float alpha,
                      void* stream,
                      std::string& err);

    // Y_bf16[batch, rows] = bf16(alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_row_scales[rows] * x_tok_scales[batch])
    bool gemm_fp8_raw_to_bf16(const uint8_t* w_fp8_dev,
                              const float* w_row_scales_dev,
                              const uint8_t* x_fp8_dev,
                              const float* x_tok_scales_dev,
                              uint16_t* y_bf16_dev,
                              uint32_t batch,
                              uint32_t rows,
                              uint32_t cols,
                              float alpha,
                              void* stream,
                              std::string& err);

    // sm_61 FP32 prefill hoist: dequant ONCE per layer into a big borrowed buffer, then per-tile
    // raw FP32 Sgemm — skips per-tile BF16 re-staging of weights+activations entirely
    // (Pascal has no BF16 tensor cores; cublasSgemm on FP32 is the fast path).
    bool dequant_q6_to_f32(const Q6Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool dequant_fp8_to_f32(const Fp8Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool dequant_mxfp8_to_f32(const MxFp8Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool convert_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, uint32_t numel, void* stream, std::string& err);
    bool gemm_f32_raw(const float* w_f32_dev,
                      const float* x_f32_dev,
                      float* y_f32_dev,
                      uint32_t batch,
                      uint32_t rows,
                      uint32_t cols,
                      void* stream,
                      std::string& err);

private:
    bool ensure_sm61_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err);
    bool gemm_fp8_impl(const uint8_t* w_fp8_dev,
                       const float* w_row_scales_dev,
                       const uint8_t* x_fp8_dev,
                       const float* x_tok_scales_dev,
                       void* y_dev,
                       bool out_bf16,
                       uint32_t batch,
                       uint32_t rows,
                       uint32_t cols,
                       float alpha,
                       void* stream,
                       std::string& err);

    void* handle_{nullptr};
    void* lt_handle_{nullptr};
    void* lt_cache_{nullptr};
    bool is_sm61_{false};
    void* ws_dev_{nullptr};
    uint64_t ws_bytes_{0};
    void* fallback_ws_dev_{nullptr};
    uint64_t fallback_ws_bytes_{0};
    int cc_{0};
};

}  // namespace extensa::ops
