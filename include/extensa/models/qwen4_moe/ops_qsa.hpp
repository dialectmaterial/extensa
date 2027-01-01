#pragma once

#include "extensa/models/qwen4_moe/ops_types.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe::kernels {

// QSA prep: extract Q from q_full [h_q, 2, head_dim], RMSNorm Q & K, apply partial RoPE (n_rot=64),
// quantize K and V to lossless INT8 (scale per 64) and write into KV cache at slot `pos`.
bool qsa_prep_qkv_rope_i8(const float* q_full_dev,
                          const float* k_in_dev,
                          const float* v_in_dev,
                          const float* q_norm_dev,
                          const float* k_norm_dev,
                          float* q_out_dev,
                          int8_t* k_cache_i8_dev,
                          uint16_t* k_scales_f16_dev,
                          int8_t* v_cache_i8_dev,
                          uint16_t* v_scales_f16_dev,
                          int32_t pos,
                          uint32_t h_q,
                          uint32_t h_kv,
                          uint32_t head_dim,
                          uint32_t n_rot,
                          float eps,
                          double rope_theta,
                          void* stream,
                          std::string& err,
                          QsaKvView kv = {},
                          int32_t rope_delta = 0);

// QSA MQA Indexer key append: pools every 4 raw indexer keys [128] -> mean -> RMSNorm -> RoPE(4*b) -> pooled_k[b, 128].
bool qsa_indexer_append_k(const float* idx_k_raw_dev,
                          const float* idx_k_ln_dev,
                          float* idx_tail_3x128_dev,
                          float* idx_pooled_k_dev,
                          int32_t pos,
                          uint32_t idx_dim,
                          uint32_t n_rot,
                          float eps,
                          double rope_theta,
                          void* stream,
                          std::string& err,
                          QsaKvView kv = {},
                          int32_t rope_delta = 0);

// QSA MQA Indexer score & select top-K blocks when seq_len > budget (2048):
//   Normalizes idx_q [4, 128] + RoPE(pos), computes ReLU-sum block scores over all n_blocks = seq_len / 4,
//   selects top blocks + tail cells -> writes selected cell indices into out_cells_dev[0..n_selected-1].
bool qsa_indexer_select(const float* idx_q_raw_dev,
                        const float* idx_q_ln_dev,
                        const float* idx_pooled_k_dev,
                        float* block_scores_dev,
                        int32_t* out_cells_dev,
                        int32_t pos,
                        int32_t budget,
                        uint32_t idx_heads,
                        uint32_t idx_dim,
                        uint32_t n_rot,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        QsaKvView kv = {},
                        int32_t rope_delta = 0,
                        const int32_t* mrope_pos_3d_all_dev = nullptr,
                        void* par_radix_scratch_dev = nullptr);

// Exact causal GQA decode over INT8 KV cache + fused sigmoid output gate from q_full[h, 1, d].
// If selected_cells_dev == nullptr, attends to all cells [0, seq_len).
// Otherwise attends to the `n_selected` sparse cell indices in selected_cells_dev[0..n_selected-1].
bool qsa_gqa_decode_i8_gated(const float* q_dev,
                             const int8_t* k_cache_i8_dev,
                             const uint16_t* k_scales_f16_dev,
                             const int8_t* v_cache_i8_dev,
                             const uint16_t* v_scales_f16_dev,
                             const float* q_full_dev,
                             const int32_t* selected_cells_dev,
                             float* out_dev,
                             int32_t n_cells,
                             uint32_t h_q,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv = {},
                             float* split_scratch_dev = nullptr,
                             uint32_t split_scratch_floats = 0u);

// Batched QSA prep across `batch` tokens in ONE launch: writes q_out[t, h_q, head_dim] and appends K/V at base_pos+t.
bool qsa_prep_qkv_rope_i8_window(const float* q_full_dev,
                                 const float* k_in_dev,
                                 const float* v_in_dev,
                                 const float* q_norm_dev,
                                 const float* k_norm_dev,
                                 float* q_out_dev,
                                 int8_t* k_cache_i8_dev,
                                 uint16_t* k_scales_f16_dev,
                                 int8_t* v_cache_i8_dev,
                                 uint16_t* v_scales_f16_dev,
                                 int32_t base_pos,
                                 uint32_t batch,
                                 uint32_t h_q,
                                 uint32_t h_kv,
                                 uint32_t head_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 void* stream,
                                 std::string& err,
                                 QsaKvView kv = {},
                                 uint32_t branch_split = 0u,
                                 int32_t rope_delta = 0,
                                 const int32_t* mrope_pos_3d_all_dev = nullptr,
                                 TreeSpecDesc tree = {},
                                 const int32_t* base_pos_dev = nullptr);

// Phase 8A: Prefill QSA prep reading compact BF16 q_full [batch, h_q, 2, head_dim], emitting pre-quantized
// FP8-E4M3 Q [batch, h_q, head_dim] + per-head FP32 scales [batch, h_q] and writing INT4/INT8 K/V cache!
bool qsa_prep_qkv_rope_bf16q_fp8_window(const uint16_t* q_full_bf16_dev,
                                        const float* k_in_dev,
                                        const float* v_in_dev,
                                        const float* q_norm_dev,
                                        const float* k_norm_dev,
                                        uint8_t* q_fp8_out_dev,
                                        float* q_sc_out_dev,
                                        int8_t* k_cache_i8_dev,
                                        uint16_t* k_scales_f16_dev,
                                        int8_t* v_cache_i8_dev,
                                        uint16_t* v_scales_f16_dev,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        uint32_t head_dim,
                                        uint32_t n_rot,
                                        float eps,
                                        double rope_theta,
                                        void* stream,
                                        std::string& err,
                                        QsaKvView kv = {},
                                        int32_t rope_delta = 0,
                                        const int32_t* mrope_pos_3d_all_dev = nullptr);

// Batched QSA MQA Indexer key append across `batch` tokens in ONE launch (+ inline verify idx_tail snapshot!).
// When branch_split > 0, only tokens [0..branch_split-1] write into pooled_k/tail during verify, while
// optional `save_k_raw_dev [batch, idx_dim]` stores raw keys so a winning Branch B commits cleanly!
bool qsa_indexer_append_k_window(const float* idx_qk_dev,
                                 uint32_t idx_qk_stride,
                                 uint32_t idx_k_off,
                                 const float* idx_k_ln_dev,
                                 float* idx_tail_3x128_dev,
                                 float* idx_pooled_k_dev,
                                 int32_t base_pos,
                                 uint32_t batch,
                                 uint32_t idx_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 uint8_t* snap_base_dev,
                                 uint64_t snap_stride_bytes,
                                 uint64_t idx_tail_small_off_bytes,
                                 void* stream,
                                 std::string& err,
                                 QsaKvView kv = {},
                                 uint32_t branch_split = 0u,
                                 float* save_k_raw_dev = nullptr,
                                 int32_t rope_delta = 0,
                                 const int32_t* mrope_pos_3d_all_dev = nullptr,
                                 TreeSpecDesc tree = {},
                                 uint64_t path_packed = 0ull,
                                 const int32_t* base_pos_dev = nullptr);

// Compact winning Branch B or arbitrary tree path (`path_packed`) INT8/INT4 K/V + scales in-place (dst <= src always!).
bool qsa_compact_branch_b_kv(int8_t* k_cache_i8_dev,
                             uint16_t* k_scales_f16_dev,
                             int8_t* v_cache_i8_dev,
                             uint16_t* v_scales_f16_dev,
                             int32_t base_pos,
                             uint32_t branch_b_start,
                             uint32_t n_move,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv = {},
                             uint64_t path_packed = 0ull);

// Batched QSA MQA Indexer score & select top-K blocks across `batch` tokens in ONE launch!
// For each token t in [0..batch-1] with cur_pos = base_pos + t: if cur_pos + 1 > budget,
// writes exact selected cell indices into out_cells_batch[t * budget ..].
bool qsa_indexer_select_window(const float* idx_qk_batch_dev,
                               uint32_t idx_qk_stride,
                               const float* idx_q_ln_dev,
                               const float* idx_pooled_k_dev,
                               float* block_scores_batch_dev,
                               uint32_t scores_stride,
                               int32_t* out_cells_batch_dev,
                               int32_t base_pos,
                               uint32_t batch,
                               int32_t budget,
                               uint32_t idx_heads,
                               uint32_t idx_dim,
                               uint32_t n_rot,
                               float eps,
                               double rope_theta,
                               void* stream,
                               std::string& err,
                               QsaKvView kv = {},
                               uint32_t branch_split = 0u,
                               int32_t rope_delta = 0,
                               const int32_t* mrope_pos_3d_all_dev = nullptr,
                               bool scores_full_batch = false,
                               bool compact_blocks = false,
                               void* par_radix_scratch_dev = nullptr,
                               TreeSpecDesc tree = {},
                               const int32_t* base_pos_dev = nullptr);

// Phase 8A: Split FP8-TC 16x64 batched indexer scorer & fast warp-aggregated radix top-k for prefill subprofiling
// and compact block-base output (budget >> 2 int32s/token instead of expanded budget cell indices).
bool qsa_indexer_score_fp8_prefill(const float* idx_qk_batch_dev,
                                   uint32_t idx_qk_stride,
                                   const float* idx_q_ln_dev,
                                   float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t base_pos,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t idx_heads,
                                   uint32_t idx_dim,
                                   uint32_t n_rot,
                                   float eps,
                                   double rope_theta,
                                   void* stream,
                                   std::string& err,
                                   QsaKvView kv,
                                   int32_t rope_delta = 0,
                                   const int32_t* mrope_pos_3d_all_dev = nullptr);

// Phase 13B: Scratch bytes needed by multi-CTA parallel radix top-k for up to `max_rows` (<= 8) rows (~70 KiB for 8 rows).
inline constexpr size_t qsa_radix_par_scratch_bytes(uint32_t max_rows) {
    return static_cast<size_t>(max_rows) * 8960ull;
}

bool qsa_indexer_topk_prefill(const float* block_scores_batch_dev,
                              uint32_t scores_stride,
                              int32_t* out_batch_dev,
                              int32_t base_pos,
                              uint32_t batch,
                              int32_t budget,
                              bool compact_blocks,
                              void* stream,
                              std::string& err,
                              void* par_radix_scratch_dev = nullptr);

// Phase 13B: Direct radix top-k entry point for bit-exact parity & standalone speedup verification.
bool qsa_indexer_radix_topk_window(const float* block_scores_batch_dev,
                                   uint32_t scores_stride,
                                   int32_t* out_batch_dev,
                                   int32_t orig_base_pos,
                                   uint32_t step_off,
                                   uint32_t batch,
                                   int32_t budget,
                                   uint32_t branch_split,
                                   bool compact_blocks,
                                   bool force_parallel,
                                   void* par_radix_scratch_dev,
                                   void* stream,
                                   std::string& err);

// Batched exact causal GQA decode over INT8 KV cache + fused sigmoid output gate across `batch` tokens.
// Supports both dense (selected_cells_batch == nullptr or seq_len <= budget) and sparse (seq_len > budget)!
bool qsa_gqa_decode_i8_gated_window(const float* q_dev,
                                    const int8_t* k_cache_i8_dev,
                                    const uint16_t* k_scales_f16_dev,
                                    const int8_t* v_cache_i8_dev,
                                    const uint16_t* v_scales_f16_dev,
                                    const float* q_full_dev,
                                    float* out_dev,
                                    int32_t base_pos,
                                    uint32_t batch,
                                    uint32_t h_q,
                                    uint32_t h_kv,
                                    uint32_t head_dim,
                                    void* stream,
                                    std::string& err,
                                    const int32_t* selected_cells_batch = nullptr,
                                    int32_t budget = 0,
                                    QsaKvView kv = {},
                                    float* split_scratch_dev = nullptr,
                                    uint32_t branch_split = 0u,
                                    uint32_t split_scratch_floats = 0u,
                                    TreeSpecDesc tree = {},
                                    const int32_t* base_pos_dev = nullptr);

// INT8-KV prefill attention: 2 queries per CTA over the sorted union of their selected 4-token blocks, exact
// INT8->FP16 tensor-core QK/PV, fused sigmoid output gate. Requires sm_80+, h_q=16, h_kv=2, head_dim=256 and
// INT8 KV (query with qsa_prefill_i8_tc_window_supported first). selected_cells_batch uses the cells layout
// ([batch][budget] absolute token positions, budget % 4 == 0); nullptr / seq_len <= budget runs dense causal.
bool qsa_prefill_i8_tc_window_supported(uint32_t h_q, uint32_t h_kv, uint32_t head_dim, QsaKvView kv);

bool qsa_prefill_i8_tc_window(const float* q_dev,
                              const int8_t* k_cache_i8_dev,
                              const uint16_t* k_scales_f16_dev,
                              const int8_t* v_cache_i8_dev,
                              const uint16_t* v_scales_f16_dev,
                              const float* q_full_dev,
                              float* out_dev,
                              int32_t base_pos,
                              uint32_t batch,
                              uint32_t h_q,
                              uint32_t h_kv,
                              uint32_t head_dim,
                              void* stream,
                              std::string& err,
                              const int32_t* selected_cells_batch = nullptr,
                              int32_t budget = 0,
                              QsaKvView kv = {});

// Phase 8A: Prefill INT4-KV FP8-TC attention reading pre-quantized FP8 Q + compact BF16 gate + optional compact
// block list (stride budget >> 2), writing BF16 gated output directly (4Q/CTA dense, pipelined 2Q/CTA sparse).
bool qsa_prefill_i4_tc_fp8q_bf16_window(const uint8_t* q_fp8_dev,
                                        const float* q_sc_dev,
                                        const int8_t* k_cache_i8_dev,
                                        const uint16_t* k_scales_f16_dev,
                                        const int8_t* v_cache_i8_dev,
                                        const uint16_t* v_scales_f16_dev,
                                        const uint16_t* q_full_bf16_dev,
                                        uint16_t* out_bf16_dev,
                                        int32_t base_pos,
                                        uint32_t batch,
                                        uint32_t h_q,
                                        uint32_t h_kv,
                                        uint32_t head_dim,
                                        void* stream,
                                        std::string& err,
                                        const int32_t* selected_blocks_batch,
                                        int32_t budget,
                                        QsaKvView kv,
                                        bool compact_blocks = true);

// QSA FP8 QMMA.SF runtime toggle (cached once from EXTENSA_QSA_QMMA_SF or sm_120+ default;
// override <0 = env/default, 0 = off, >0 = on).
bool qsa_qmma_sf_enabled();
void qsa_qmma_sf_set_override(int mode);

// Cascade Indexer descriptor for shared-prefix ragged multi-slot QSA scoring (C=1..32).
// Scores the shared prefix KV pages once across all slots sharing a prefix, then per-slot private suffixes.
// Stage 1 only shares blocks between slots whose first KV page pointer (pages[0]) equals the group reference's,
// and only up to min(own, reference) shared blocks, so heterogeneous fork families never read past the
// reference's allocated pages. Arrays are device pointers (CUDA-graph safe, zero driver queries); tests may
// pass host arrays with host_marshaled = true plus a pre-allocated qsa_cascade_host_stage_bytes() buffer.
struct RaggedQsaSlotDesc {
    const int32_t* slot_positions{nullptr};      // [num_slots] token position per active slot
    const int32_t* slot_rope_deltas{nullptr};    // [num_slots] multimodal RoPE delta per slot (nullable)
    const uint32_t* slot_shared_blocks{nullptr}; // [num_slots] number of shared-prefix 4-token blocks (0 if unshared)
    const QsaKvView* slot_kv_views{nullptr};     // [num_slots] per-slot KV views
    uint32_t num_slots{0};
    bool host_marshaled{false};                  // arrays above live in host memory (eager tests only)
    void* host_stage_dev{nullptr};               // >= qsa_cascade_host_stage_bytes(num_slots) device bytes
};

uint64_t qsa_cascade_host_stage_bytes(uint32_t num_slots);

bool qsa_indexer_cascade_select_ragged(const float* idx_qk_batch_dev,
                                       uint32_t idx_qk_stride,
                                       const float* idx_q_ln_dev,
                                       const RaggedQsaSlotDesc& slots,
                                       float* block_scores_batch_dev,
                                       uint32_t scores_stride,
                                       int32_t* out_cells_batch_dev,
                                       int32_t budget,
                                       uint32_t idx_heads,
                                       uint32_t idx_dim,
                                       uint32_t n_rot,
                                       float eps,
                                       double rope_theta,
                                       void* par_radix_scratch_dev,
                                       void* stream,
                                       std::string& err);

// Ragged multi-slot QSA prep across independent slots/positions in ONE launch (CUDA-graph safe).
// Tokens with tok_positions_dev[t] < 0 are skipped as padded no-ops without touching any KV page.
bool qsa_prep_qkv_rope_i8_ragged(const float* q_full_all_dev,
                                 const float* k_in_all_dev,
                                 const float* v_in_all_dev,
                                 const float* q_norm_dev,
                                 const float* k_norm_dev,
                                 float* q_out_all_dev,
                                 const int32_t* tok_positions_dev,
                                 const int32_t* tok_rope_deltas_dev,
                                 const QsaKvView* tok_kv_views_dev,
                                 uint32_t total_tokens,
                                 uint32_t h_q,
                                 uint32_t h_kv,
                                 uint32_t head_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 void* stream,
                                 std::string& err);

// Ragged multi-slot QSA MQA indexer key append across independent slots in ONE launch (CUDA-graph safe).
// Slots with slot_positions_dev[s] < 0 or slot_tok_cnt_dev[s] == 0 are skipped as padded no-ops.
bool qsa_indexer_append_k_ragged(const float* idx_qk_dev,
                                 uint32_t idx_qk_stride,
                                 uint32_t idx_k_off,
                                 const float* idx_k_ln_dev,
                                 float* const* slot_idx_tail_ptrs_dev,
                                 const QsaKvView* slot_kv_views_dev,
                                 const int32_t* slot_positions_dev,
                                 const int32_t* slot_rope_deltas_dev,
                                 const uint32_t* slot_tok_off_dev,
                                 const uint32_t* slot_tok_cnt_dev,
                                 uint32_t num_slots,
                                 uint32_t idx_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 void* stream,
                                 std::string& err);

// Ragged multi-slot causal GQA decode + fused sigmoid gate across independent slots/positions in ONE launch.
// Supports dense (pos + 1 <= budget) and sparse (pos + 1 > budget) per token, INT8 & INT4/NVFP4 KV.
// Tokens with tok_positions_dev[t] < 0 are skipped as padded no-ops.
bool qsa_gqa_decode_i8_gated_ragged(const float* q_all_dev,
                                    const float* q_full_all_dev,
                                    float* out_all_dev,
                                    const int32_t* tok_positions_dev,
                                    const QsaKvView* tok_kv_views_dev,
                                    const int32_t* selected_cells_batch_dev,
                                    int32_t budget,
                                    uint32_t total_tokens,
                                    uint32_t h_q,
                                    uint32_t h_kv,
                                    uint32_t head_dim,
                                    void* stream,
                                    std::string& err);

}  // namespace extensa::models::qwen4_moe::kernels
