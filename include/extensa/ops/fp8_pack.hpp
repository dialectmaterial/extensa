#pragma once

#include <cstdint>
#include <string>
#include <type_traits>

namespace extensa::ops {

// NVFP4 (E2M1, group=16 FP8-E4M3 scales, per-row F32 scale) quantized on load with Four-over-Six or exact MSE search.
// Value ≈ e2m1(data) * fp8(group_scales[r, c/16]) * row_scales[r].
// Memory: 0.5625 bytes/weight (4.5 bits/weight) — 1.78x smaller & faster than FP8!
struct Nvfp4Matrix {
    uint8_t* data{nullptr};         // [rows, cols / 2] packed E2M1 (row-major, or col-major [cols, rows / 2] when colmajor)
    uint8_t* group_scales{nullptr}; // [rows, cols / 16] FP8-E4M3 (row-major, or col-major [cols / 16, rows] when colmajor)
    float* row_scales{nullptr};     // [rows] F32 (row_amax / (6.0f * 240.0f))
    uint32_t rows{0};
    uint32_t cols{0};
    bool colmajor{false};           // true iff data & group_scales were repacked in-place to col-major sparse-W2 layout

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 1); }
    uint64_t group_scale_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 4); }
    uint64_t row_scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};
static_assert(std::is_trivially_copyable_v<Nvfp4Matrix>, "Nvfp4Matrix must remain trivially copyable");

// Quantize a [rows, cols] BF16 matrix on device into NVFP4 using Four-over-Six per-group MSE search.
// Requires cols % 16 == 0.
bool quantize_bf16_to_nvfp4_46(const void* src_bf16_dev,
                               uint8_t* dst_data_dev,
                               uint8_t* dst_group_scales_dev,
                               float* dst_row_scales_dev,
                               uint32_t rows,
                               uint32_t cols,
                               std::string& err);

// Quantize a [rows, cols] BF16 matrix on device into RHT-128 rotated NVFP4 using Four-over-Six
// per-group MSE search: applies deterministic SplitMix64 sign flip + normalized 128-point FWHT
// along input columns before per-16 Four-over-Six NVFP4 packing.
// Requires cols % 128 == 0.
bool quantize_bf16_to_nvfp4_46_rht128(const void* src_bf16_dev,
                                      uint8_t* dst_data_dev,
                                      uint8_t* dst_group_scales_dev,
                                      float* dst_row_scales_dev,
                                      uint32_t rows,
                                      uint32_t cols,
                                      std::string& err);

// Quantize a [rows, cols] BF16 matrix on device into NVFP4 using exact 10-code E4M3 per-group L2 MSE search
// (strictly <= Four-over-Six MSE; used for lossless Blackwell dense packing of shared_expert / QSA / HC).
// Requires cols % 16 == 0.
bool quantize_bf16_to_nvfp4_mse(const void* src_bf16_dev,
                                uint8_t* dst_data_dev,
                                uint8_t* dst_group_scales_dev,
                                float* dst_row_scales_dev,
                                uint32_t rows,
                                uint32_t cols,
                                std::string& err,
                                void* stream = nullptr);

// Per-row FP8-E4M3 tensor quantized on load from BF16.
// Original value ≈ float(data[r, c]) * row_scales[r].
// When nvfp4_gscales != nullptr (EXTENSA_HC_UP_NVFP4=1), `data` stores packed NVFP4 E2M1 [rows, cols/2],
// `nvfp4_gscales` stores [rows, cols/16] UE4M3 group scales, and `row_scales` stores [rows] NVFP4 row scales.
struct Fp8Matrix {
    uint8_t* data{nullptr};          // [rows, cols] FP8 E4M3 (or NVFP4 [rows, cols/2], or Q6Block256 [rows, (cols/256)*200])
    float* row_scales{nullptr};      // [rows] F32 scale on device (max_abs / 448.0f, NVFP4 row_scale, or Q6 row_scale)
    uint32_t rows{0};
    uint32_t cols{0};
    uint16_t* bf16_ref{nullptr};     // optional unquantized BF16 reference (EXTENSA_DENSE_BF16=1 for KLD measurement)
    uint8_t* nvfp4_gscales{nullptr}; // optional NVFP4 [rows, cols / 16] UE4M3 group scales
    bool q6_256{false};              // B6 lossless VRAM reclamation: Q6_32 256-col block layout (200 B / 256 w = 25/32 B/w)

    bool is_nvfp4() const { return nvfp4_gscales != nullptr; }
    bool is_q6_256() const { return q6_256 && nvfp4_gscales == nullptr && bf16_ref == nullptr; }
    Nvfp4Matrix as_nvfp4() const { return Nvfp4Matrix{data, nvfp4_gscales, row_scales, rows, cols}; }

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * cols; }
    uint64_t q6_256_data_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 8) * 200ull; }
    uint64_t scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};

// Lightweight device-pointer registry for NVFP4- or Q6_256-backed Fp8Matrix weights passed as raw pointers to cublasLt prefill.
struct Fp8Nvfp4Desc {
    const uint8_t* data{nullptr};
    const uint8_t* group_scales{nullptr};
    uint32_t rows{0};
    uint32_t cols{0};
    uint64_t generation{0};
    bool is_q6_256{false};
};
void fp8_nvfp4_register(const Fp8Matrix& w);
void fp8_nvfp4_unregister(const void* data_ptr);
bool fp8_nvfp4_has_any();
bool fp8_nvfp4_lookup(const void* data_ptr, Fp8Nvfp4Desc& out);

// Quantize a [rows, cols] BF16 matrix on device into FP8-E4M3 with per-row scales.
bool quantize_bf16_to_fp8_rowwise(const void* src_bf16_dev,
                                  uint8_t* dst_fp8_dev,
                                  float* dst_scales_dev,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string& err,
                                  void* stream = nullptr);

// Block-32 OCP MXFP8-E4M3 tensor quantized on load from BF16.
// Original value ≈ float(data[r, c]) * 2^(int(scales[r, c / 32]) - 127).
// Memory: 33/32 = 1.03125 bytes/weight (FP8-E4M3 data + 1-byte UE8M0 scale per 32 K elements).
// When nvfp4_rscales != nullptr (EXTENSA_SHARED_NVFP4=1), `data` stores packed NVFP4 E2M1 [rows, cols/2],
// `scales` stores [rows, cols/16] UE4M3 group scales, and `nvfp4_rscales` stores [rows] F32 row scales.
struct MxFp8Matrix {
    uint8_t* data{nullptr};       // [rows, cols] FP8 E4M3 (or NVFP4 [rows, cols/2] when nvfp4_rscales != nullptr)
    uint8_t* scales{nullptr};     // [rows, cols / 32] UE8M0 (or NVFP4 [rows, cols/16] UE4M3 when nvfp4_rscales != nullptr)
    uint32_t rows{0};
    uint32_t cols{0};
    uint16_t* bf16_ref{nullptr};  // optional unquantized BF16 reference (EXTENSA_DENSE_BF16=1 for KLD measurement)
    float* nvfp4_rscales{nullptr};// optional NVFP4 [rows] F32 row scales

    bool is_nvfp4() const { return nvfp4_rscales != nullptr; }
    Nvfp4Matrix as_nvfp4() const { return Nvfp4Matrix{data, scales, nvfp4_rscales, rows, cols}; }

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * cols; }
    uint64_t scale_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 5); }
};

// Quantize a [rows, cols] BF16 matrix on device into Block-32 OCP MXFP8 (FP8-E4M3 + UE8M0 scales).
// Requires cols % 32 == 0.
bool quantize_bf16_to_mxfp8_block32(const void* src_bf16_dev,
                                    uint8_t* dst_fp8_dev,
                                    uint8_t* dst_scales_dev,
                                    uint32_t rows,
                                    uint32_t cols,
                                    std::string& err,
                                    void* stream = nullptr);

// Q6_32 (6-bit uniform signed [-31..+31], group=32 FP8-E4M3 scales, per-row F32 scale):
// Sector-aligned Q6Block1024 layout: 800 bytes = EXACTLY 25 x 32-byte GDDR7 sectors (0% sector amplification!).
// Each 800-byte block (1024 weights) stores:
//   [0..511]   64 x uint2  lo      (16 exact 32-B sectors: half2-interleaved low-4-bits)
//   [512..767] 32 x uint2  hi_pair (8 exact 32-B sectors: paired K=64 even/odd high-2-bits)
//   [768..799] 32 x uint8  gs      (1 exact 32-B sector: 32 FP8-E4M3 group scales in [0, 256])
struct Q6Matrix {
    uint8_t* blocks{nullptr};        // [rows, (cols / 1024) * 800] sector-aligned Q6Block1024 (or NVFP4 [rows, cols/2])
    float* row_scales{nullptr};      // [rows] F32 (row_amax / (31.0f * 256.0f), or NVFP4 row_scale)
    uint32_t rows{0};
    uint32_t cols{0};
    uint16_t* bf16_ref{nullptr};     // optional unquantized BF16 reference (EXTENSA_DENSE_BF16=1 for KLD measurement)
    uint8_t* nvfp4_gscales{nullptr}; // optional NVFP4 [rows, cols / 16] UE4M3 group scales
    uint32_t bitplane_total_rows{0}; // >0 iff blocks was repacked in-place to hi4+lo2 bitplane layout
    uint32_t bitplane_epoch{0};      // monotonic repack epoch (lock-free invalidation without global mutex)
    bool colmajor{false};            // true iff blocks was repacked in-place to col-major [H][D] sparse-W2 layout

    bool is_nvfp4() const { return nvfp4_gscales != nullptr; }
    Nvfp4Matrix as_nvfp4() const { return Nvfp4Matrix{blocks, nvfp4_gscales, row_scales, rows, cols, colmajor}; }

    uint64_t row_bytes() const { return static_cast<uint64_t>(cols >> 10) * 800ull; }
    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * row_bytes(); }
    uint64_t row_scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};
static_assert(std::is_trivially_copyable_v<Q6Matrix>, "Q6Matrix must remain trivially copyable for DenseWeightView");

// Quantize a [rows, cols] BF16 matrix on device into sector-aligned Q6Block1024 (requires cols % 1024 == 0).
bool quantize_bf16_to_q6_32(const void* src_bf16_dev,
                            uint8_t* dst_blocks_dev,
                            float* dst_row_scales_dev,
                            uint32_t rows,
                            uint32_t cols,
                            std::string& err,
                            void* stream = nullptr);

// Q6_256 (6-bit uniform signed [-31..+31], group=32 FP8-E4M3 scales, 200 B / 256 weights + F32 row scale):
// Covers projections with cols % 256 == 0 (e.g. Mistral 5 gdp.wo cols=1536, moe.up_proj cols=768).
struct Q6_256Matrix {
    uint8_t* blocks{nullptr};    // [rows, (cols / 256) * 200] packed Q6Block256
    float* row_scales{nullptr};  // [rows] F32
    uint32_t rows{0};
    uint32_t cols{0};
    uint16_t* bf16_ref{nullptr}; // optional unquantized BF16 reference

    uint64_t row_bytes() const { return static_cast<uint64_t>(cols >> 8) * 200ull; }
    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * row_bytes(); }
    uint64_t row_scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};
static_assert(std::is_trivially_copyable_v<Q6_256Matrix>, "Q6_256Matrix must remain trivially copyable");

// Quantize a [rows, cols] BF16 matrix on device into compact Q6Block256 (200 B / 256 w = 25/32 B/w,
// 8 groups of 32 weights with FP8-E4M3 group scales + per-row F32 scale; requires cols % 256 == 0).
bool quantize_bf16_to_q6_256(const void* src_bf16_dev,
                             uint8_t* dst_blocks_dev,
                             float* dst_row_scales_dev,
                             uint32_t rows,
                             uint32_t cols,
                             std::string& err,
                             void* stream = nullptr);

}  // namespace extensa::ops
