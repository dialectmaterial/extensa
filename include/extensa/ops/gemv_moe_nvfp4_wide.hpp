#pragma once

// Module: Single-weight-read wide-window (batch 9..32) NVFP4 routed MoE & device route planner.
// Implementation: src/ops/gemv_moe_nvfp4_wide.cu
// Siblings: gemv_moe_nvfp4_decode.cu (batch 1..8 stream8, untouched), gemv_moe_nvfp4_prefill.cu.
// Targets: sm_80+ native FP16-TC MMA (Blackwell sm_120a native E2M1 unpack + PDL v2),
//   portable fallback to nvfp4_experts_batch_grouped on < sm_80 and unaligned shapes.

#include "extensa/ops/gemv_fp8_bf16.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Single-weight-read fused wide HC-up + SiLU(lo/4) + sigmoid(gate)*xn + 4-stream mean (+ optional FP16 mirror)
// for batch <= 32 (Qwen4 HC shape: rows=8192 [4x2048], cols=256).
// Supports both Q6_256 (reclaim default) and FP8 hc.up weights in ONE launch (eliminates 32x serial
// gemv_fp8 launches on Q6_256 hc.up). When split_k == 8 and down_row_scales != nullptr, reduces the 8
// Split-K partial planes produced by hc_down_splitk_wide inline with zero cudaMemsetAsync / atomicAdd.
bool hc_up_silu_mix_wide(const Fp8Matrix& up,
                         const float* lo_raw_dev,
                         const float* xn_dev,
                         float* mixed_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err,
                         uint16_t* mixed_f16_out = nullptr,
                         uint32_t split_k = 1u,
                         const float* down_row_scales = nullptr,
                         uint16_t* lo_f16_scratch = nullptr);

// Device-side top-8 router + unique-expert hit planner for wide verify windows (1 <= batch <= 32).
// Bit-exact with moe_router_top8_and_plan_batch (top-8-before-softmax, lower-id tie-breaking).
// 100% CUDA-graph capturable (zero host syncs, max 32*8 = 256 pairs).
bool moe_router_top8_and_plan_wide(const float* logits_dev,
                                   int32_t* ids_dev,
                                   float* weights_dev,
                                   const int32_t* layer_expert_to_slot_dev,
                                   const uint8_t* cache_base,
                                   uint64_t slot_bytes,
                                   uint32_t batch,
                                   const uint8_t** out_unique_slots_dev,
                                   uint32_t* out_unique_off_dev,
                                   uint32_t* out_unique_cnt_dev,
                                   uint32_t* out_pair_tok_dev,
                                   float* out_pair_w_dev,
                                   uint32_t* out_num_unique_hits_dev,
                                   void* stream,
                                   std::string& err);

// Single-weight-read wide-window (batch 9..32, also valid for 1..32) grouped NVFP4 routed MoE:
// Reads each unique expert's gate, up, and down weights ONCE across all active tokens (up to 32)
// hitting that expert, eliminating 2x-4x weight re-reads on hot experts during V=16/32 verify.
// Supports both standard FP8 scales and packed SC6 6-bit scales, optional softcaps, and
// device-side num_unique_dev (CUDA-graph capturable).
// Delegates cleanly to nvfp4_experts_batch_grouped on < sm_80 or unaligned dimensions.
bool nvfp4_experts_batch_grouped_wide(const uint8_t* const* unique_slots_dev,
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
                                      float up_softcap = 0.0f);

}  // namespace extensa::ops
