#pragma once

#include "extensa/core/batch_types.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/nvme_kv_spill.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/nvme_spill.hpp"
#include "extensa/models/qwen4_moe/engine_types.hpp"
#include "extensa/models/qwen4_moe/ops_types.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/models/qwen4_moe/suffix_cache.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/gemm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace extensa::server {
enum class CompactPrefixStatus : uint8_t;
class JsonGrammarRunner;
class ToolChoiceRunner;
}

namespace extensa::models::qwen4_moe {

using ::extensa::CancelCheck;
using ::extensa::SamplingParams;

class DFlash2Drafter;
struct HyperConnWeights;
struct Qwen4Weights;
namespace kernels {
struct VerifyAcceptParams;
struct QsaLayerCommitDesc;
}  // namespace kernels

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Extra VRAM needed in Qwen4Engine when DFlash2 verification + ReplaySSM deferred commit + PCIe staging are enabled
    static constexpr uint64_t kDFlashVerifyReserveBytes = 51ull << 20;
    // Native 1M elastic KV page table (1,024 x 1,024-token pages), zero small-job static VRAM tax (<= 128K cap),
    // and 65,536-unique GPU repetition penalty capacity (zero extra VRAM bytes).
    static constexpr uint32_t kMaxKvPages = 1024u;
    static constexpr uint32_t kStaticIdxScoresMaxCtx = 131072u;
    static constexpr size_t kMaxGpuPenUnique = 65536u;
    static constexpr uint32_t kNvmeStageChunkSlots = qwen4_moe::kNvmeStageChunkSlots;
    static constexpr uint32_t kMaxNvmeStageSlots = qwen4_moe::kMaxProactiveNvmeStageSlots;
    static constexpr uint64_t kNvmeKvSpillMinFreeRamBytes = 2560ull << 20;  // 2.5 GiB OS headroom (matches PinnedArena)
    static constexpr uint64_t kNvmeKvSpillMinFreeDiskBytes = 4ull << 30;

    bool init(Qwen4Weights* weights,
              uint32_t max_ctx,
              std::string& err,
              DFlash2Drafter* drafter = nullptr,
              uint64_t vram_headroom_mib = 64,
              uint32_t ple_cache_mb = 0,
              bool q4_kv = false,
              bool direct_ple_explicit = false,
              bool vram_headroom_explicit = false,
              const RuntimeConfig* runtime_cfg = nullptr);
    void release();
    const RuntimeConfig& runtime_config() const { return shared_.cfg; }
    bool has_drafter() const;

    // Reset all recurrent states (GDN states, conv histories, PLE history, KV cache position, n-gram predecessors).
    bool reset(std::string& err);
    bool salvage_decode_abort(const std::vector<int32_t>& prompt, const std::vector<int32_t>& generated,
                              std::string& err);

    // Idle <think>-strip prefix compaction: restores the pre-<think> RAM checkpoint (`base_tokens`),
    // prefills only the Turn-2 stripped assistant tail (`suffix_tokens`) with preemptible cancellation,
    // and checkpoints the compacted state into the Radix Prefix Cache (leaving it live in VRAM).
    server::CompactPrefixStatus compact_prefix(const std::vector<int32_t>& base_tokens,
                                               const std::vector<int32_t>& suffix_tokens,
                                               CancelCheck cancel,
                                               bool& out_engine_dirty,
                                               std::string& err);

    // Run one token through all 40 layers at position `pos` (advances internal state & n-gram history).
    // When `compute_logits` is true, runs final_hc_mixer + lm_head into device logits buffer.
    bool forward_token(int32_t token_id, bool compute_logits, std::string& err);

    // Batched prefill (chunked via cuBLAS Tensor Cores): reads dense weights ONCE per 32 tokens!
    // Advances internal state for all `count` tokens and optionally computes logits for the last token.
    bool forward_batch(const int32_t* token_ids,
                       uint32_t count,
                       bool compute_last_logits,
                       std::string& err,
                       CancelCheck cancel = {},
                       bool* out_cancelled = nullptr);

    // Smart prefix-cached prefill for multi-turn chat servers:
    // Reuses live engine state on exact continuation or restores system-prompt / turn RAM checkpoints,
    // returning how many prefix tokens were skipped (`out_cached_tokens`).
    // Optional `sys_prefix_hint` marks the end of all leading system turns for system-prompt checkpointing.
    bool prefill_cached(const std::vector<int32_t>& prompt_ids,
                        uint32_t& out_cached_tokens,
                        std::string& err,
                        uint32_t sys_prefix_hint = 0,
                        const std::vector<uint32_t>& extra_ckpt_hints = {},
                        CancelCheck cancel = {},
                        bool* out_cancelled = nullptr);

    // Multimodal vision support (on-demand host RAM weights + borrowed-VRAM GPU ViT, 0 VRAM cost for text-only).
    bool has_vision() const { return vision_.is_available(); }
    const VisionConfig& vision_config() const { return vision_.config(); }

    bool encode_images(const std::vector<PreprocessedImage>& images,
                       VisionEmbeddingBatch& out,
                       std::string& err,
                       bool allow_npu = true);

    bool forward_multimodal_batch(const int32_t* token_ids,
                                  uint32_t count,
                                  const uint16_t* vision_embs_bf16,
                                  uint32_t vision_emb_count,
                                  const std::vector<RopePos3D>& full_pos3d,
                                  int32_t rope_delta_after,
                                  bool compute_last_logits,
                                  std::string& err,
                                  CancelCheck cancel = {},
                                  bool* out_cancelled = nullptr);

    bool prefill_multimodal_cached(const std::vector<int32_t>& unexpanded_prompt_ids,
                                   const std::vector<RgbImage>& images,
                                   std::vector<int32_t>& out_expanded_ids,
                                   uint32_t& out_cached_tokens,
                                   std::string& err,
                                   uint32_t sys_prefix_hint = 0,
                                   CancelCheck cancel = {},
                                   bool* out_cancelled = nullptr);

    // Snapshot / restore recurrent state (~63 MiB) to host RAM for instant system-prompt reuse.
    bool save_checkpoint(std::string& err);
    bool restore_checkpoint(std::string& err);

    // Optional NVMe-backed disk persistence for Radix Prefix Cache checkpoints (>= 2,048 tokens).
    bool configure_disk_prefix_cache(const DiskPrefixCacheOptions& opts,
                                     uint64_t model_fingerprint,
                                     std::string& err);
    bool disk_prefix_cache_enabled() const { return disk_cache_.enabled(); }
    // Flush active live state + all leaf (deepest, non-superseded) RAM checkpoints >= min_persist_tokens to disk.
    // Called on --idle-sleep, clean shutdown (SIGTERM/SIGINT), and end of CLI generate when disk cache is enabled.
    bool flush_disk_prefix_cache(std::string& err, uint32_t* out_flushed = nullptr);
    // Clear RAM prefix/multimodal/vision/logit caches and optionally on-disk prefix checkpoints + logit sidecars.
    bool clear_prefix_cache(bool clear_disk = false, std::string* err = nullptr);

    // Sample next token from the current logits buffer (optionally constrained by JSON Schema grammar or tool_choice).
    bool sample_next(const SamplingParams& params,
                     const std::vector<int32_t>& recent_tokens,
                     int32_t& out_token,
                     std::string& err,
                     const server::JsonGrammarRunner* grammar = nullptr,
                     server::ToolChoiceRunner* tool_choice = nullptr);

    // forward_token(token_id, true) + sample_next(...) in one call (non-speculative B=1 decode loops).
    // Plain greedy requests (T <= 0, repetition_penalty == 1, no active grammar / constraining tool_choice) on the
    // all_vram B=1 graph run final_hc_mixer + a fused (screened) lm_head argmax inside the flat 40-layer graph and
    // copy back only the 4-byte token id; d_logits_ is then scratch, NOT logits. Everything else is exactly
    // forward_token() + sample_next(). Callers that read d_logits_ (dump-logits) must use forward_token().
    bool forward_token_and_sample(int32_t token_id,
                                  const SamplingParams& params,
                                  const std::vector<int32_t>& recent_tokens,
                                  int32_t& out_token,
                                  std::string& err,
                                  const server::JsonGrammarRunner* grammar = nullptr,
                                  server::ToolChoiceRunner* tool_choice = nullptr);

    // Run one lossless DFlash2 draft + target verify + fast GPU rollback + commit round.
    // `anchor_tok` is the already-sampled token sitting at `pos_` (not yet forwarded through target).
    // Appends 1..min(block_size, max_new_tokens) newly emitted tokens to `out_tokens` (stopping at EOS/EOT).
    // When `grammar` or `tool_choice` is non-null and active, uses forced-token speculation + valid-token masking.
    bool speculative_step(int32_t anchor_tok,
                          uint32_t max_new_tokens,
                          const SamplingParams& params,
                          const std::vector<int32_t>& recent_tokens,
                          std::vector<int32_t>& out_tokens,
                          std::string& err,
                          server::JsonGrammarRunner* grammar = nullptr,
                          server::ToolChoiceRunner* tool_choice = nullptr);

    // Read current logits [vocab_size] to host (for diagnostics/tests).
    bool copy_logits_to_host(std::vector<float>& out_logits, std::string& err);

    // Continuous-batching and zero-restart LoRA hot-swap hooks (bound automatically by bind_serve_engine).
    uint32_t max_concurrency() const noexcept;
    uint32_t AdaptiveDraftWidth(uint32_t active_c) const noexcept {
        return BatchPolicy::adaptive_draft_width(active_c, spec_window_);
    }
    uint32_t adaptive_draft_width(uint32_t active_c) const noexcept {
        return AdaptiveDraftWidth(active_c);
    }
    uint32_t active_batch_slots() const noexcept;
    uint64_t batch_vram_bytes() const noexcept;
    int32_t slot_pos(uint32_t slot_id) const noexcept;
    bool batch_acquire_slot(uint32_t& out_slot_id, std::string& err);
    bool batch_fork(uint32_t src_slot_id, uint32_t count, std::vector<uint32_t>& out_slot_ids, std::string& err);
    bool batch_step(const RaggedBatchDesc& batch, BatchStepOutput& out, std::string& err);
    bool batch_release_slot(uint32_t slot_id, std::string& err);
    bool lora_hotswap(const LoraSwapRequest& req, LoraSwapResult& out, std::string& err);
    // Batch diagnostics (tests / gates): captured bucketed-graph count, and an FNV-1a hash over a slot's
    // first `pages` KV pages (page bytes + live indexer pool) so fork/COW isolation can be asserted exactly.
    uint64_t batch_graph_captures() const noexcept;
    bool batch_slot_kv_hash(uint32_t slot_id, uint32_t pages, uint64_t& out_hash, std::string& err);
    bool batch_slot_gdn_is_fp8(uint32_t slot_id) const noexcept;

    int32_t live_lcp() const { return live_lcp_; }
    int32_t radix_lcp() const { return radix_lcp_; }
    uint32_t kv_spill_pages() const;
    int32_t current_pos() const { return seq_.pos; }
    EngineState engine_state() const noexcept { return seq_.engine_state; }
    bool is_live_clean() const noexcept { return seq_.engine_state == EngineState::Clean; }
    void bind_owner_thread() noexcept { dev_.gpu_owner_tid = std::this_thread::get_id(); }
    uint32_t max_ctx() const { return shared_.max_ctx; }
    bool q4_kv() const { return shared_.q4_kv; }
    bool gdn_state_fp16() const { return shared_.gdn_state_fp16; }
    uint32_t active_expert_slots() const { return active_expert_slots_; }
    uint32_t max_kv_pages() const { return seq_.max_kv_pages; }
    uint32_t allocated_kv_pages() const { return seq_.allocated_kv_pages; }
    uint32_t kv_vram_cap_pages() const { return vram_kv_page_cap_; }
    static constexpr uint32_t kv_page_tokens() { return kernels::QsaKvView::kPageTokens; }
    uint32_t vram_kv_pages() const { return seq_.vram_kv_pages; }
    uint32_t host_kv_pages() const { return seq_.host_kv_pages; }
    uint32_t free_host_kv_pool_pages() const { return static_cast<uint32_t>(free_host_kv_pool_.size()); }
    uint32_t nvme_spilled_pages() const { return seq_.nvme_spilled_pages; }
    uint32_t nvme_stage_slot_count() const { return static_cast<uint32_t>(nvme_stage_slots_.size()); }
    uint64_t runtime_vram_bytes() const { return dev_.runtime_vram.capacity(); }
    uint64_t idx_scores_cap_blocks() const { return d_idx_scores_cap_blocks_; }
    bool has_nvme_spilled_kv() const { return seq_.nvme_spilled_pages > 0u; }
    // Demand page-in of NVMe-spilled cold KV layer slices selected by QSA indexer top-k.
    // Fast-path no-op (single untaken branch) when nvme_spilled_pages_ == 0.
    // When d_cells == nullptr, stages all NVMe-spilled pages <= (max_token_pos >> 10).
    bool stage_nvme_kv_pages(uint32_t qsa_layer,
                             const int32_t* d_cells,
                             uint32_t count,
                             bool compact_blocks,
                             uint32_t max_token_pos,
                             std::string& err);
    bool ensure_kv_pages(uint32_t needed_tokens,
                         std::string& err,
                         bool allow_spill_unwritten = false,
                         bool for_full_restore = false);
    bool release_kv_pages(std::string& err, bool reclaim_host_pool = true);
    bool read_live_kv_page(uint32_t page_idx, uint8_t* dst, std::string& err);
    bool write_live_kv_page(uint32_t page_idx, const uint8_t* src, std::string& err);
    kernels::QsaKvView kv_view(uint32_t qsa_layer) const {
        return kernels::QsaKvView{seq_.d_kv_page_ptrs, qsa_layer, seq_.d_idx_page_ptrs, shared_.q4_kv,
                                  /*idx_fp8=*/true, shared_.q4_kv_fmt};
    }
    uint64_t kv_page_bytes() const { return kv_view(0u).page_bytes(); }
    uint64_t kv_layer_stride() const { return kv_view(0u).layer_stride(); }
    uint64_t kv_idx_pool_off() const { return kv_view(0u).idx_pool_off(); }
    uint32_t kv_slots_per_page() const { return kv_view(0u).slots_per_page(); }
    uint64_t kv_idx_layer_stride() const { return kv_view(0u).idx_layer_stride(); }
    uint64_t kv_idx_page_bytes() const { return kv_view(0u).idx_page_bytes(); }
    uint32_t kv_idx_pages_per_chunk() const { return kv_view(0u).idx_pages_per_chunk(); }
    uint32_t kv_idx_slots_per_chunk() const { return kv_view(0u).idx_slots_per_chunk(); }
    uint32_t ple_cache_entries() const { return ple_cache_layout_.entries; }
    uint32_t ple_cache_mb() const { return ple_cache_layout_.cache_mb; }
    RadixCacheStats radix_cache_stats() const {
        RadixCacheStats st = radix_cache_.stats();
        disk_cache_.fill_stats(st);
        return st;
    }
    const PrefixLogitCache& prefix_logit_cache() const { return prefix_logit_cache_; }
    const EngineStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }
    void set_profile(bool enabled) { profile_ = enabled; }
    void set_deterministic_promotions(bool enabled) { deterministic_promotions_ = enabled; }
    bool deterministic_promotions() const { return deterministic_promotions_; }
    // All-VRAM batched prefill sums routed experts exactly, so repeat runs give identical bits (costs prefill speed).
    void set_deterministic_prefill(bool enabled) { deterministic_prefill_ = enabled; }
    bool deterministic_prefill() const { return deterministic_prefill_; }
    void set_spec_window(uint32_t w) { spec_window_ = std::clamp(w, 2u, kMaxVerifyWindow); }
    uint32_t spec_window() const { return spec_window_; }
    void set_spec_relaxed(float tau, float min_entropy = 1.2f) {
        spec_relaxed_.tau = (tau > 0.0f) ? tau : 0.0f;
        spec_relaxed_.min_entropy = (min_entropy >= 0.0f) ? min_entropy : 0.0f;
        spec_relaxed_override_ = true;
    }
    SpecRelaxedConfig spec_relaxed() const {
        return spec_relaxed_;
    }
    CrossRequestSuffixCache& suffix_cache() { return suffix_cache_; }
    const CrossRequestSuffixCache& suffix_cache() const { return suffix_cache_; }
    void record_suffix_cache_output(const int32_t* tokens, size_t count) {
        suffix_cache_.record_output(tokens, count);
    }

    // --- Suffix cache disk persistence & repo seeding ---
    void configure_suffix_cache_persistence(const std::string& path, uint64_t model_fingerprint);
    void flush_suffix_cache();
    int64_t seed_suffix_cache_from_dir(const std::string& dir,
                                        const extensa::tokenizer::TiktokenTokenizer& tokenizer);
    void note_suffix_cache_request_completed();

    // Pre-warm the Unified VRAM Expert Cache from a saved 40x256 hot-expert profile (.extensa-warm-cache.bin).
    // Returns false only on CUDA error (missing file returns true with *out_loaded = 0).
    bool load_warm_profile(const std::string& path, std::string& err, uint32_t* out_loaded = nullptr);
    // Blend observed session expert frequencies into `path` (atomic write via .tmp + rename).
    bool save_warm_profile(const std::string& path, std::string& err) const;

private:
    struct PendingMoeCombine {
        uint32_t has_gpu_mask{0u};
        uint32_t has_cpu_mask{0u};
        bool cpu_out_f16{false};
        bool defer_combine{false};
        bool valid{false};
        const uint16_t* mapped_cpu_out_f16{nullptr};
    };

    struct ForwardChunkOptions {
        bool b1_graph_redirect{false};
        bool b1_greedy_requested{false};
        bool b1_greedy_done{false};
    };

    void assert_gpu_owner_thread() const noexcept {
        EXTENSA_ASSERT_MSG(dev_.gpu_owner_tid == std::thread::id{} || dev_.gpu_owner_tid == std::this_thread::get_id(),
                           "Qwen4Engine GPU method called from non-owner thread");
    }

    bool forward_token_impl(int32_t token_id, bool compute_logits, std::string& err,
                            ForwardChunkOptions* b1_opts);
    bool fetch_ple_with_cache(const uint64_t row_ids[Qwen4A3BShape::kPleNumHeads],
                              uint8_t* dst_2048,
                              std::string& err);
    bool fetch_ple_batch_with_cache(const uint64_t* row_ids,
                                    uint32_t n_tok,
                                    uint8_t* dst_fp8,
                                    std::string& err,
                                    PleFetchStatsDelta* out_stats = nullptr);
    bool submit_decode_ple(const uint64_t* rows, uint32_t tokens, uint8_t* dst, std::string& err);
    bool finish_decode_ple(uint8_t* dst, std::string& err);
    bool run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err, bool xn_ready = false);
    bool run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready = false,
                                   uint16_t* mixed_f16_out = nullptr, bool inject_ready = false);
    bool resolve_and_run_moe(uint32_t layer_idx, std::string& err);
    bool resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode = false,
                                   bool pre_moe_graphed = false, bool mlp_x_f16_ready = false,
                                   PendingMoeCombine* pending_combine = nullptr);
    bool forward_chunk_q6_proj(const ops::Q6Matrix& m, const float* x, float* y, uint32_t batch, std::string& err,
                               const uint16_t* x_f16 = nullptr);
    bool forward_chunk_layer_ple(uint32_t batch, bool verify_mode, uint32_t branch_split,
                                 const TreeSpecDesc& tree, float eps, std::string& err);
    bool forward_chunk_layer_gdn(uint32_t layer_idx, uint32_t gdn_idx, uint32_t batch, bool verify_mode,
                                 uint32_t branch_split, const TreeSpecDesc& tree,
                                 const uint16_t* attn_mixed_f16, float eps, std::string& err);
    bool forward_chunk_layer_qsa(uint32_t layer_idx, uint32_t qsa_idx, uint32_t batch, bool verify_mode,
                                 int32_t base_pos, uint32_t branch_split, const TreeSpecDesc& tree,
                                 const int32_t* d_mrope_pos3d_all, const uint16_t* attn_mixed_f16,
                                 float eps, std::string& err);
    bool forward_chunk_combine_moe(uint32_t layer_idx, uint32_t batch, bool verify_mode, bool compute_last_logits,
                                   float eps, const PendingMoeCombine& comb,
                                   bool& attn_xn_ready, bool& attn_inject_ready, std::string& err);
    struct SpecStepState;
    bool spec_phase_draft(SpecStepState& s, std::string& err);
    bool spec_phase_verify(SpecStepState& s, std::string& err);
    bool spec_phase_accept(SpecStepState& s, std::string& err);
    bool spec_phase_commit(SpecStepState& s, std::vector<int32_t>& out_tokens, std::string& err);
    bool forward_chunk(const int32_t* token_ids,
                       uint32_t batch,
                       bool compute_last_logits,
                       std::string& err,
                       bool verify_mode = false,
                       bool greedy_verify = false,
                       int32_t* verify_argmax_out_dev = nullptr,
                       int32_t* verify_topk_ids_dev = nullptr,
                       float* verify_topk_vals_dev = nullptr,
                       uint32_t verify_topk_k = 0,
                       uint32_t branch_split = 0u,
                       const uint16_t* vision_embs_bf16 = nullptr,
                       uint32_t* vision_cursor = nullptr,
                       uint32_t vision_emb_count = 0u,
                       const int32_t* d_mrope_pos3d_all = nullptr,
                       TreeSpecDesc tree = {},
                       ForwardChunkOptions* chunk_opts = nullptr);
    bool forward_prefill_gpu(const int32_t* token_ids,
                             uint32_t batch,
                             bool compute_last_logits,
                             std::string& err,
                             CancelCheck cancel = {},
                             bool* out_cancelled = nullptr,
                             const uint16_t* vision_embs_bf16 = nullptr,
                             uint32_t* vision_cursor = nullptr,
                             uint32_t vision_emb_count = 0u,
                             const int32_t* d_mrope_pos3d_all = nullptr,
                             bool defer_restore = false);
    struct PrefillChunk;
    // forward_prefill_gpu body; the public wrapper flushes deferred borrowed slots on every failed exit.
    bool forward_prefill_gpu_impl(const int32_t* token_ids,
                                  uint32_t batch,
                                  bool compute_last_logits,
                                  std::string& err,
                                  CancelCheck cancel,
                                  bool* out_cancelled,
                                  const uint16_t* vision_embs_bf16,
                                  uint32_t* vision_cursor,
                                  uint32_t vision_emb_count,
                                  const int32_t* d_mrope_pos3d_all,
                                  bool defer_restore);
    // Expert slots that would remain active after ensure_kv_pages(needed_tokens) carves new VRAM KV pages
    // (simulates the VRAM page branch only; idx_scores growth is re-checked after the real allocation).
    uint32_t estimate_active_slots_after_kv(uint32_t needed_tokens) const;
    // Safety net for >4K chunked prefill: restores any deferred low-water tail slots from host
    // so cancellation, error, reset, or tiny-VRAM fallback exits never leave corrupted resident experts.
    bool flush_deferred_borrowed_slots(std::string& err);
    bool rollback_verify_state(uint32_t accepted,
                               int32_t base_pos,
                               int32_t base_prev1,
                               int32_t base_prev2,
                               size_t base_hist_size,
                               const int32_t* verify_ids,
                               void* target_stream,
                               std::string& err);
    bool wait_commit_on_stream(std::string& err);
    bool sync_commit_stream(std::string& err);

    // Ownership lifetime structs (stored by value — zero runtime indirection, ready for v2.0 --concurrency).
    struct SharedImmutableResources {
        Qwen4Weights* w{nullptr};
        DFlash2Drafter* drafter{nullptr};
        RuntimeConfig cfg{};
        uint32_t max_ctx{4096};
        bool q4_kv{false};
        uint8_t q4_kv_fmt{2u};  // 0=INT4-g32, 1=NVFP4-g16, 2=NVFP4-g16 + RHT-256 Q/K (default)
        bool gdn_state_fp16{true};
    };

    // Elastic demand-paged KV metadata + compressed FP8 pooled QSA indexer + NVMe cold-KV spill.
    struct KvPageMeta {
        bool in_vram{false};
        uint32_t vram_slab{0};           // 0-based slab index from top of expert_cache_vram
        void* host_ptr{nullptr};         // non-null when backed by GPU-mapped pinned host RAM
        uint8_t* dev_ptr{nullptr};
        uint8_t* idx_vram_ptr{nullptr};  // non-null compact 0.32 MiB VRAM pooled-k page when KV page spilled!
        void* idx_host_ptr{nullptr};     // rare pinned-mapped idx fallback when VRAM idx pool is exhausted
        int32_t nvme_slot{-1};           // >= 0 when cold KV page is spilled to unlinked NVMe temp file
    };

    // Per-sequence logical, recurrent, and paged-KV state (1 by-value slot today; vector<SequenceSlot> in v2.0).
    struct SequenceSlot {
        int32_t pos{0};
        int32_t rope_delta{0};
        bool has_multimodal_history{false};
        std::vector<ImageSpanKey> history_image_spans;
        int32_t prev_tok1{-1};
        int32_t prev_tok2{-1};
        EngineState engine_state{EngineState::Uninitialized};
        std::vector<int32_t> history_tokens;
        extensa::kit::OnlineSam online_sam;
        std::vector<int32_t> suffix_req_buf;
        int32_t suffix_req_last_pos{-1};
        uint32_t draft_oov_rej{0};
        uint32_t draft_oov_rounds{0};
        std::mt19937_64 rng{42};

        // Recurrent & KV state buffers (zeroed on reset())
        // Layout: [d_gdn_state[0..29]] followed contiguously by [d_small_state_base: conv_hist, ple_hist, idx_tail].
        uint64_t state_zero_bytes{0};
        uint64_t gdn_state_total_bytes{0};
        uint64_t small_state_bytes{0};
        uint64_t gdn_conv_layer_stride_floats{0};
        uint64_t idx_tail_total_bytes{0};
        uint64_t idx_tail_snap_stride_bytes{0};
        uint8_t* d_state_base{nullptr};
        uint8_t* d_small_state_base{nullptr};
        uint8_t* d_idx_tail_base{nullptr};
        std::array<void*, Qwen4A3BShape::kNumGdnLayers> d_gdn_state{};
        std::array<float*, Qwen4A3BShape::kNumGdnLayers> d_gdn_conv_hist{};
        float* d_ple_hist{nullptr};
        std::array<float*, Qwen4A3BShape::kNumQsaLayers> d_idx_tail{};
        std::array<uint64_t, Qwen4A3BShape::kNumQsaLayers> idx_tail_off{};

        uint32_t max_kv_pages{0};
        uint32_t allocated_kv_pages{0};
        uint32_t vram_kv_pages{0};
        uint32_t host_kv_pages{0};
        uint32_t nvme_spilled_pages{0};
        uint8_t** d_kv_page_ptrs{nullptr};
        uint8_t** h_kv_page_ptrs{nullptr};
        uint8_t** d_idx_page_ptrs{nullptr};
        uint8_t** h_idx_page_ptrs{nullptr};
        std::vector<KvPageMeta> kv_pages;
    };

    // Zero-VRAM GPU-mapped pinned host arena for direct router+Q8 publication and zero-copy mapped FP16 CPU return.
    struct alignas(128) DeviceJoinSlot {
        int32_t router_ids[64];         // [8, 8] (256 B)
        float router_weights[64];       // [8, 8] (256 B)
        int8_t q8_even[8 * 1024];       // [8, 128, 8] (8192 B)
        int8_t q8_odd[8 * 1024];        // [8, 128, 8] (8192 B)
        int32_t q8_bias12[8 * 128];     // [8, 128] (4096 B)
        float q8_scales[8 * 128];       // [8, 128] (4096 B)
        uint16_t cpu_out_f16[8 * 2048]; // [8, 2048] FP16 CPU partial return (32768 B)
        alignas(64) uint32_t gpu_router_seq;
        alignas(64) uint32_t gpu_q8_done;
    };
    struct alignas(128) DeviceJoinArena {
        DeviceJoinSlot slots[2];
    };
    struct DeviceJoinState {
        DeviceJoinArena* h_arena{nullptr};
        DeviceJoinArena* d_arena{nullptr};
        uint32_t slot_seq[2]{0u, 0u};
        uint32_t slot_q8_target[2]{0u, 0u};
        bool init_failed{false};

        void release() {
            if (h_arena != nullptr) {
                cuda_free_pinned_small(h_arena);
                h_arena = nullptr;
                d_arena = nullptr;
            }
            slot_seq[0] = 0u;
            slot_seq[1] = 0u;
            slot_q8_target[0] = 0u;
            slot_q8_target[1] = 0u;
            init_failed = false;
        }

        ~DeviceJoinState() { release(); }
    };

    // Device-global streams, events, compute backends, graph cache, and runtime VRAM shared across sequences.
    struct SharedMutableDeviceState {
        std::thread::id gpu_owner_tid{};
        void* stream{nullptr};
        void* copy_stream{nullptr};
        void* commit_stream{nullptr};
        void* ev_router{nullptr};
        void* ev_a{nullptr};
        void* ev_b{nullptr};
        void* ev_gpu_done{nullptr};
        void* ev_pre_h2d{nullptr};
        void* ev_combine_done{nullptr};
        void* ev_promo_wait{nullptr};
        void* ev_promo_batch_done{nullptr};
        void* ev_pcie_dma_done{nullptr};
        void* ev_commit_fork{nullptr};
        void* ev_commit_done{nullptr};
        void* moe_aux_stream{nullptr};
        void* ev_moe_fork{nullptr};
        void* ev_moe_join{nullptr};
        void* ev_ple_h2d{nullptr};
        bool ple_h2d_recorded{false};
        void* ev_arm_start{nullptr};
        void* ev_arm_end{nullptr};
        bool arm_probe_pending{false};
        uint32_t arm_probe_hits{0u};
        bool commit_pending{false};
        ops::CpuNvfp4Pool cpu_pool;
        ops::VkIgpuNvfp4 vk_igpu;
        ops::BlasContext blas;
        DecodeGraphManager decode_graphs;
        VramArena runtime_vram;
        DeviceJoinState device_join{};
    };

    SharedImmutableResources shared_{};
    SequenceSlot seq_{};
    SharedMutableDeviceState dev_{};
    Qwen4VisionEncoder vision_;

    bool sam_query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const;
    bool sam_query_suffix_after(int32_t anchor_tok, int32_t next_tok, int32_t& out_match_pos, uint32_t& out_match_len) const;
    void ngram_clear();
    void ngram_index_range(size_t begin_idx, size_t end_idx);
    void ngram_rebuild();

    // Elastic Demand-Paged KV + Compressed FP8 Pooled QSA Indexer + NVMe Cold-KV Spill
    bool open_nvme_spill_file(std::string& err);
    void close_nvme_spill_file();
    bool write_nvme_spill_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err);
    bool read_nvme_spill_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err);
    bool alloc_nvme_stage_chunk(std::string& err);
    void release_nvme_stage_chunks();
    void trim_host_kv_pool(uint32_t keep_pages = 0u);
    struct KvGrowth;
    enum class KvSpillOutcome : uint8_t { None, ReusedHost, DirectVramToNvme, Failed };
    bool drain_kv_growth_transfers(std::string& err);
    uint8_t* carve_kv_expert_slots(uint32_t slots);
    bool grow_kv_index_scores(uint32_t needed_pages, uint32_t expert_floor, std::string& err);
    uint8_t* alloc_kv_index_page(uint32_t expert_floor);
    uint32_t adaptive_kv_host_cap(uint32_t needed_tokens);
    bool prepare_kv_spill(const KvGrowth& growth, std::string& err);
    bool spill_host_kv_page(int32_t host_victim, KvGrowth& growth, void*& host_p,
                            uint8_t*& host_dev_p, std::string& err);
    bool spill_vram_kv_page(uint32_t p, int32_t cold, KvGrowth& growth, std::string& err);
    KvSpillOutcome spill_kv_page(uint32_t p, int32_t cold, uint32_t start_idx, KvGrowth& growth,
                                  void*& host_p, uint8_t*& host_dev_p, std::string& err);
    bool place_kv_page_in_host(uint32_t p, int32_t cold, void* host_p, uint8_t* host_dev_p,
                               const KvGrowth& growth, std::string& err);
    bool grow_kv_page(KvGrowth& growth, std::string& err);

    // Multi-branch deduplicated Radix Tree prefix cache (shares immutable 1,024-token KV pages across branches!)
    bool save_checkpoint_entry(std::string& err, bool force_streaming_flush = false, bool* out_stream_saved = nullptr,
                               RadixPrefixCache::Role role = RadixPrefixCache::Role::Optional,
                               bool skip_disk_save = false);
    bool restore_checkpoint_entry(PrefixCheckpoint& cp, std::string& err);
    bool try_restore_disk_prefix(const std::vector<int32_t>& prompt,
                                 bool allow_exact,
                                 uint32_t min_len_exclusive,
                                 uint32_t& out_restored_tokens,
                                 std::string& err,
                                 uint32_t sys_hint,
                                 bool full_prompt);
    bool save_multimodal_checkpoint_entry(std::string& err, bool prompt_end = false);
    PrefixCheckpoint* find_longest_multimodal_checkpoint(const std::vector<int32_t>& prompt,
                                                         const std::vector<ImageSpanKey>& prompt_spans,
                                                         bool allow_exact = false);
    static constexpr uint32_t kMaxCheckpoints = 64;
    static constexpr uint32_t kMaxMultimodalCheckpoints = 4;
    static constexpr uint32_t kMaxVisionEmbCacheEntries = 64;
    static constexpr uint64_t kMaxVisionEmbCacheBytes = 256ull << 20;  // 256 MiB RAM cap for BF16 vision embeddings
    static constexpr uint64_t kMaxCheckpointRamBytes = 1536ull << 20;      // 1.5 GiB default cap (laptop-safe)
    static constexpr uint64_t kMaxHighMemCheckpointRamBytes = 8192ull << 20;  // up to 8 GiB on 64 GB+ servers
    static uint64_t checkpoint_ram_cap_for(const HostMemInfo& hmem) {
        if (hmem.available_bytes > 0 && hmem.available_bytes < (3ull << 30)) {
            return RadixPrefixCache::kLowMemoryCap;
        }
        if (hmem.available_bytes == 0) {
            return kMaxCheckpointRamBytes;
        }
        // Continuous elastic base budget: 40% of currently available physical RAM, bounded
        // [1.5 GiB, 8 GiB] (was a flat 1.5 GiB below 16 GiB available RAM). Single large snapshots
        // can still be admitted case-by-case in save_checkpoint_entry with an OS RAM reserve.
        return std::clamp<uint64_t>(hmem.available_bytes * 2ull / 5ull,
                                    kMaxCheckpointRamBytes,
                                    kMaxHighMemCheckpointRamBytes);
    }
    static constexpr uint32_t kLazyStreamMinNewTokens = 16384u;
    static constexpr int64_t kLazyStreamMinIntervalSec = 60;
    struct VisionEmbCacheEntry {
        ImageGridTHW grid;
        uint64_t hash_lo{0};
        uint64_t hash_hi{0};
        uint32_t token_count{0};
        std::vector<uint16_t> embeddings_bf16;
        uint64_t last_used_seq{0};
    };
    int32_t live_lcp_{-1}, radix_lcp_{-1};
    void begin_prefix_lookup(const std::vector<int32_t>& ids, uint32_t hint);
public:
    // RAII guard for temporarily borrowed expert-cache slots ([uncertain_from .. active_expert_slots_)).
    // Marks deferred_active_slots_ conservative on early exit unless committed clean or released.
    class ScopedBorrowedSlots {
    public:
        ScopedBorrowedSlots() = default;
        ScopedBorrowedSlots(uint32_t& deferred_active_slots, uint32_t uncertain_from) noexcept
            : deferred_(&deferred_active_slots), uncertain_from_(uncertain_from) {}
        ScopedBorrowedSlots(const ScopedBorrowedSlots&) = delete;
        ScopedBorrowedSlots& operator=(const ScopedBorrowedSlots&) = delete;
        ScopedBorrowedSlots(ScopedBorrowedSlots&& other) noexcept
            : deferred_(other.deferred_), uncertain_from_(other.uncertain_from_) {
            other.deferred_ = nullptr;
        }
        ScopedBorrowedSlots& operator=(ScopedBorrowedSlots&& other) noexcept {
            if (this != &other) {
                mark_uncertain();
                deferred_ = other.deferred_;
                uncertain_from_ = other.uncertain_from_;
                other.deferred_ = nullptr;
            }
            return *this;
        }
        ~ScopedBorrowedSlots() { mark_uncertain(); }

        void mark_uncertain() noexcept {
            if (deferred_ != nullptr) {
                *deferred_ = std::min(*deferred_, uncertain_from_);
                deferred_ = nullptr;
            }
        }
        void commit_clean() noexcept {
            if (deferred_ != nullptr) {
                *deferred_ = 0xFFFFFFFFu;
                deferred_ = nullptr;
            }
        }
        void release_without_change() noexcept { deferred_ = nullptr; }

    private:
        uint32_t* deferred_{nullptr};
        uint32_t uncertain_from_{0xFFFFFFFFu};
    };

private:
    RadixPrefixCache radix_cache_;
    std::vector<std::shared_ptr<PrefixCheckpoint>> multimodal_checkpoints_;
    std::weak_ptr<const PrefixCheckpoint> multimodal_prompt_;
    std::vector<VisionEmbCacheEntry> vision_emb_cache_;
    uint64_t vision_emb_lru_seq_{0};
    DiskPrefixCache disk_cache_;
    PrefixLogitCache prefix_logit_cache_{kMaxCheckpoints};
    std::string disk_cache_dir_;
    uint64_t disk_cache_fingerprint_{0ull};
    uint32_t disk_cache_kv_mode_{0u};
    bool has_stream_saved_{false};
    uint32_t last_stream_save_tokens_{0u};
    std::chrono::steady_clock::time_point last_stream_save_time_{};

    bool profile_{false};
    bool deterministic_promotions_{false};
    bool deterministic_prefill_{false};  // EXTENSA_DETERMINISTIC_PREFILL at init; dump-logits turns it on
    uint32_t spec_window_{8};
    SpecRelaxedConfig spec_relaxed_{};
    bool spec_relaxed_override_{false};
    bool sam_skip_on_{true};
    uint32_t sam_min_match_{5};
    bool sam_min_explicit_{false};
    bool draft_vocab_explicit_{false};
    CrossRequestSuffixCache suffix_cache_{};
    std::string suffix_cache_path_;
    uint32_t suffix_cache_save_interval_{64u};
    bool vram_reclaim_{true};
    uint32_t decode_pcie_stage_slots_{0u};
    uint32_t promo_max_burst_{72u};
    uint32_t decode_pcie_min_cnt_{4u};
    uint64_t round_decode_hits_{0};
    uint64_t round_decode_misses_{0};
    float decode_miss_ema_{0.25f};
    EngineStats stats_{};
    bool igpu_enabled_{false};
    uint32_t igpu_min_u_{8};
    float igpu_frac_{0.45f};

    struct NvmeStageChunk {
        void* host_ptr{nullptr};         // (kNumQsaLayers - 1 + kNvmeStageChunkSlots) * layer_stride, pinned+mapped
        uint8_t* dev_ptr{nullptr};
        uint64_t layer_stride{0};
    };
    using NvmeStageSlot = qwen4_moe::NvmeStageSlot;
    uint32_t vram_kv_page_cap_{32};
    bool nvme_spill_enabled_{true};
    uint32_t host_kv_page_cap_{UINT32_MAX};  // UINT32_MAX = auto (>= 4 GiB MemAvailable headroom)
    uint64_t expert_pin_initial_cap_bytes_{0};  // initial expert pin cap for elastic rebalance
    bool alloc_kv_pinned_mapped(void*& out_host,
                                void*& out_dev,
                                uint64_t bytes,
                                std::string& err,
                                bool* out_oom = nullptr);
    uint32_t nvme_next_slot_{0};
    std::array<uint64_t, 16> nvme_page_mask_{};
#ifdef _WIN32
    void* nvme_spill_handle_{nullptr};
#else
    int nvme_spill_fd_{-1};
#ifdef __linux__
    ::extensa::NvmeLinuxBatchReader nvme_linux_reader_;
    NvmeWriteEvictTracker nvme_write_evict_;
#endif
#endif
    std::vector<NvmeStageChunk> nvme_stage_chunks_;
    std::vector<NvmeStageSlot> nvme_stage_slots_;
    std::vector<int32_t> nvme_page_layer_to_slot_;
    uint64_t nvme_lru_tick_{0};
    uint64_t nvme_stage_gen_{0};
    bool nvme_stage_quarantined_{false};
    std::string nvme_spill_dir_;
    std::vector<int32_t> h_nvme_cells_buf_;
    std::vector<uint8_t> h_nvme_spill_bounce_;
    uint32_t active_expert_slots_{0};
    // >4K chunked prefill low-water mark: while restore is deferred between 4K chunks, slots
    // [deferred_active_slots_ .. active_expert_slots_-1] hold scratch; 0xFFFFFFFF = clean.
    uint32_t deferred_active_slots_{0xFFFFFFFFu};
    std::vector<std::pair<void*, uint8_t*>> free_host_kv_pool_;
    std::vector<uint8_t*> free_idx_vram_pool_;
    float* d_idx_scores_static_{nullptr};
    uint64_t d_idx_scores_static_cap_blocks_{0};
    uint64_t d_idx_scores_cap_blocks_{0};
    uint32_t d_idx_scores_borrowed_slots_{0};
    VramArena idx_scores_dyn_vram_;

    // Scratch activation buffers
    uint16_t* d_emb_bf16_{nullptr};
    float* d_R_{nullptr};
    float* d_xn_{nullptr};
    float* d_hc_lo_{nullptr};
    float* d_hc_gate_{nullptr};
    float* d_hc_inject_{nullptr};
    float* d_mixed_{nullptr};
    float* d_block_out_{nullptr};

    // Unified spec graph (EXTENSA_UNIFIED_SPEC_GRAPH, default OFF): device-indirect
    // accept + state-commit tail. Allocated ONLY when the switch is on at init (zero VRAM delta
    // when off). Per round: ONE H2D of the pinned h_w5c_params_ into d_w5c_params_, ONE graph
    // replay of the accept -> GDN/PLE/QSA commit -> DFlash2 reseed tail, ONE D2H of the result
    // (reuses the existing d_verify_res_/h_verify_res_ slots) + ONE stream sync.
    bool w5c_unified_ready_{false};
    kernels::VerifyAcceptParams* d_w5c_params_{nullptr};
    kernels::VerifyAcceptParams* h_w5c_params_{nullptr};  // pinned host fill slot
    kernels::QsaLayerCommitDesc* d_w5c_qsa_descs_{nullptr};  // filled once at init (stable views)
    // Registered host BF16 embedding table: device-readable rows for the DFlash2
    // anchor-embed reseed kernel (spec_fold_df2_load_anchor_embed_dev). nullptr when off.
    uint16_t* w5c_emb_mapped_{nullptr};
    // Unified spec-tail graph cache: <= 8 keys (bit0 greedy, bit1 GDN f16_inline, bit2 tree).
    // Everything round-varying flows through the params/result device slots, never recapture.
    struct W5cSpecGraphSlot {
        bool capture_failed{false};  // Eager until release for this key.
        void* exec{nullptr};
    };
    std::array<W5cSpecGraphSlot, 8> w5c_graph_slots_{};
    uint64_t w5c_graph_captures_{0};
    uint64_t w5c_unified_rounds_{0};

    uint8_t* d_ple_raw_fp8_{nullptr};
    float* d_ple_emb_{nullptr};
    float* d_ple_key_raw_{nullptr};
    float* d_ple_key_{nullptr};
    float* d_ple_val_{nullptr};
    float* d_ple_query_{nullptr};
    float* d_ple_gated_{nullptr};
    float* d_ple_norm_{nullptr};

    float* d_gdn_qkv_in_{nullptr};
    float* d_gdn_qkv_{nullptr};
    float* d_gdn_z_{nullptr};
    float* d_gdn_alpha_{nullptr};
    float* d_gdn_beta_in_{nullptr};
    float* d_gdn_gate_{nullptr};
    float* d_gdn_beta_{nullptr};
    float* d_gdn_attn_{nullptr};
    float* d_gdn_out_{nullptr};

    float* d_qsa_qfull_{nullptr};
    float* d_qsa_k_{nullptr};
    float* d_qsa_v_{nullptr};
    float* d_qsa_q_{nullptr};
    float* d_qsa_attn_{nullptr};
    float* d_idx_qk_{nullptr};
    float* d_idx_scores_{nullptr};
    int32_t* d_idx_cells_{nullptr};

    float* d_router_logits_{nullptr};
    int32_t* d_router_ids_{nullptr};
    float* d_router_weights_{nullptr};
    float* d_shared_gate_{nullptr};
    float* d_shared_up_{nullptr};
    float* d_shared_inter_{nullptr};
    float* d_shared_out_{nullptr};
    float* d_shared_gate_scalar_{nullptr};
    float* d_moe_inter_{nullptr};
    const uint8_t** d_slot_ptrs_{nullptr};
    float* d_hit_weights_{nullptr};
    float* d_cpu_moe_out_{nullptr};
    uint8_t* d_miss_staging_{nullptr};  // fallback if cache_slots < 8

    float* d_logits_{nullptr};
    // Bytes actually reserved for d_logits_ (>= rows * kVocabSize * 4). Large-Blackwell all_vram no-drafter builds
    // widen the 1-row buffer to the B=1 screened lm_head scratch; every other configuration keeps the exact size.
    size_t logits_alloc_bytes_{0};
    int32_t* d_argmax_id_{nullptr};

    // DFlash2 + SAM verify rollback buffers (immutable GDN state/conv/PLE -> linear V<=32 on all-VRAM, V<=16 on hybrid)
    static constexpr uint32_t kMaxVerifyWindow = 32;
    static constexpr uint32_t kMaxLogitsRows = 8;  // SAM V=9..32 uses fused argmax (never touches d_logits_!)
    static constexpr uint32_t kMaxDraftRows = 16;  // >= DFlash2 block_size-1 upper bound (dflash2.cpp:69)
    uint32_t verify_window_cap_{16u};              // Allocated verify stride: 32 on all-VRAM, 16 on hybrid (0 B 8 GB tax)
    uint32_t idx_scores_rows_{kMaxLogitsRows};     // Allocated rows in d_idx_scores_static_: 32 on all-VRAM+drafter, 8 on hybrid
    uint32_t wide_verify_max_{kMaxVerifyWindow};   // EXTENSA_WIDE_VERIFY_MAX cap [8..32]
    uint64_t gdn_state_layer_stride_elems_{0};
    std::array<uint8_t*, kMaxVerifyWindow - 1> d_verify_idx_tail_snaps_{};
    float* d_verify_gdn_conv_in_{nullptr};  // [30, 8, 8192] raw pre-conv QKV inputs (7.5 MiB)
    float* d_verify_ple_norm_{nullptr};     // [8, 8192] raw pre-conv PLE norm inputs (0.25 MiB)
    float* d_verify_gdn_qkv_{nullptr};      // [30, 8, 8192] (nullptr when EXTENSA_VRAM_RECLAIM=1 -> -15 MiB!)
    const float** d_gdn_conv_w_ptrs_{nullptr};  // [30] device pointers to lw.gdn_conv1d for inline GDN commit
    float* d_verify_gdn_gate_{nullptr};     // [30, 8, 32]
    float* d_verify_gdn_beta_{nullptr};     // [30, 16, 32]
    float* d_verify_qsa_idx_k_{nullptr};    // [10, 16, 128] raw indexer keys for exact Branch B commit (80 KB)
    int32_t* d_verify_argmax_ids_{nullptr};
    kernels::VerifyAcceptResult* d_verify_res_{nullptr};
    int32_t* d_verify_draft_ids_{nullptr};
    int32_t* d_pen_ids_{nullptr};
    uint32_t* d_pen_counts_{nullptr};

    // Grouped GPU MoE scratch (kMaxPrefillBatch=16; d_w_bf16_scratch_ borrowed during GPU prefill)
    float* d_b_moe_inter_{nullptr};         // [16 * 8, 512]
    const uint8_t** d_g_unique_slots_{nullptr};
    uint32_t* d_g_unique_off_{nullptr};
    uint32_t* d_g_unique_cnt_{nullptr};
    uint32_t* d_g_pair_tok_{nullptr};
    float* d_g_pair_w_{nullptr};
    // Selective decode PCIe miss-splitting staging slots + dedicated 6 KB grouped metadata
    static constexpr uint32_t kDecodePcieStageSlots = 4u;
    static constexpr uint32_t kMaxDecodePciePerLayer = 8u;
    uint8_t* d_decode_pcie_stage_{nullptr};
    const uint8_t** d_p_unique_slots_{nullptr};
    uint32_t* d_p_unique_off_{nullptr};
    uint32_t* d_p_unique_cnt_{nullptr};
    uint32_t* d_p_pair_tok_{nullptr};
    float* d_p_pair_w_{nullptr};
    // Device-side MoE route planner mirror (40 KB, synced only at round boundaries!)
    int32_t* d_expert_to_slot_{nullptr};
    uint32_t* d_num_unique_hits_{nullptr};
    bool device_expert_map_dirty_{true};

    // Batched chunk/verify scratch (allocated inside runtime_vram_, sized by chunk_batch_cap:
    // 16 on hybrid GPUs, 32 on all-VRAM GPUs with a drafter).
    static constexpr uint32_t kMaxPrefillBatch = 16;
    // Non-verify chunked prefill/decode width (forward_chunk callers in engine_prefill*.cpp only).
    // On hybrid GPUs every forward_chunk buffer is sized by kMaxPrefillBatch (16); on all-VRAM GPUs
    // with a drafter linear verify widens chunk_batch_cap = verify_window_cap_ = 32 (0 B delta on 8 GB).
    // Kernels with a hard B <= 8 limit (Q6 TC GEMV tiles, hc_read_fused_q6_fp8_batch, QSA radix/GVR selects,
    // moe_router_top8_gate_q8_plan_batch) are dispatched to wide B=9..32 kernels (gemv_q6_batch32 /
    // gemv_moe_nvfp4_wide) or tiled in 8-row slices when batch > 8.
    // Non-verify forward_chunk only computes last-row logits, so kMaxLogitsRows (8) and the B <= 8
    // gemv_q6_lmhead_topk_batch cap (verify-only) are untouched. kMaxVerifyWindow (32) stays independent.
    static constexpr uint32_t kMaxDecodeChunk = 16;
    static_assert(kMaxDecodeChunk <= kMaxPrefillBatch, "forward_chunk scratch is sized by kMaxPrefillBatch");
    uint16_t* d_x_bf16_scratch_{nullptr};  // chunk_batch_cap x 8192 BF16 (also reused for NVFP4 x_f16)
    uint16_t* d_b_emb_bf16_{nullptr};      // 32 x 2048 BF16
    uint8_t* d_b_ple_fp8_{nullptr};        // 32 x 2048 FP8
    float* d_b_R_{nullptr};                // 32 x 8192
    float* d_b_xn_{nullptr};               // 32 x 8192
    float* d_b_hc_lo_{nullptr};            // 32 x 256
    float* d_b_hc_gate_{nullptr};          // 32 x 8192
    float* d_b_hc_inject_{nullptr};        // 32 x 4
    float* d_b_mixed_{nullptr};            // 32 x 2048
    float* d_b_block_out_{nullptr};        // 32 x 2048
    float* d_b_tmp8192_{nullptr};          // 32 x 8192 (reused for ple_key/query/gated/norm, gdn_qkv, qsa_qfull)
    float* d_b_tmp4096_{nullptr};          // 32 x 4096 (reused for gdn_z, gdn_attn, gdn_out, qsa_attn)
    float* d_b_tmp2048_{nullptr};          // 32 x 2048 (reused for ple_emb, ple_val, shared_out, cpu_moe_out)
    float* d_b_tmp512_{nullptr};           // 32 x 640  (reused for qsa_k, qsa_v, idx_qk, shared_gate/up/inter)
    float* d_b_tmp512_b_{nullptr};         // 32 x 512  (second 512-wide slot for qsa_v / shared_up)
    float* d_b_tmp512_c_{nullptr};         // 32 x 512  (third 512-wide slot for shared_inter)
    float* d_b_small_a_{nullptr};          // 32 x 256  (reused for gdn_alpha, router_logits)
    float* d_b_small_b_{nullptr};          // 32 x 32   (reused for gdn_beta, shared_gate_scalar)
    int32_t* d_b_router_ids_{nullptr};     // 32 x 8
    float* d_b_router_weights_{nullptr};   // 32 x 8
    const uint8_t** d_b_slot_ptrs_{nullptr}; // 32 x 8
    float* d_b_hit_weights_{nullptr};        // 32 x 8
    uint8_t* d_b_q8_pkt_{nullptr};           // 16 x (128 * 24B) contiguous GPU-quantized Q8_16 D2H packet (48 KB)

    // Persistent pinned host batch buffers (for safe async H2D/D2H during forward_batch)
    int32_t* h_b_ids_{nullptr};            // 32 x 8
    float* h_b_weights_{nullptr};          // 32 x 8
    const uint8_t** h_b_slot_ptrs_{nullptr}; // 32 x 8
    float* h_b_hit_weights_{nullptr};      // 32 x 8
    const uint8_t** h_g_unique_slots_{nullptr};
    uint32_t* h_g_unique_off_{nullptr};
    uint32_t* h_g_unique_cnt_{nullptr};
    uint32_t* h_g_pair_tok_{nullptr};
    float* h_g_pair_w_{nullptr};
    const uint8_t** h_p_unique_slots_{nullptr};
    uint32_t* h_p_unique_off_{nullptr};
    uint32_t* h_p_unique_cnt_{nullptr};
    uint32_t* h_p_pair_tok_{nullptr};
    float* h_p_pair_w_{nullptr};
    int32_t* h_verify_argmax_ids_{nullptr};
    kernels::VerifyAcceptResult* h_verify_res_{nullptr};
    int32_t* h_verify_draft_ids_{nullptr};
    float* h_b_mixed_{nullptr};            // 32 x 2048 (256 KB)
    float* h_b_cpu_out_{nullptr};          // 32 x 2048 (256 KB)
    uint8_t* h_b_q8_pkt_{nullptr};         // 16 x 3072B contiguous pinned Q8_16 activation packet (48 KB)
    uint16_t* h_b_cpu_out_f16_{nullptr};   // 16 x 2048 FP16 CPU partial output return (64 KB)
    uint16_t* h_b_emb_{nullptr};           // 32 x 2048 (128 KB)
    uint8_t* h_b_ple_fp8_{nullptr};        // 32 x 2048 (64 KB)

    // Small pinned host buffers for fast async transfers
    void* h_pinned_block_{nullptr};
    void release_mega_host();
    bool h_mega_pinned_is_pageable_{false};
    void* h_mega_pinned_{nullptr};  // Lazy host block for layerwise GPU prefill (grows up to 16K mega-batch)
    uint64_t h_mega_pinned_bytes_{0};
    uint16_t* h_prefill_cpu_mixed_{nullptr};  // Lazy pinned [cap_toks, 2048] BF16 activations for hybrid CPU prefill MoE
    uint16_t* h_prefill_cpu_out_{nullptr};    // Lazy pinned [cap_toks, 2048] FP16 partial outputs for hybrid CPU prefill MoE
    uint32_t h_prefill_cpu_cap_toks_{0};
    int32_t* h_router_ids_{nullptr};
    float* h_router_weights_{nullptr};
    int32_t* h_argmax_id_{nullptr};
    const uint8_t** h_slot_ptrs_{nullptr};
    float* h_hit_weights_{nullptr};
    float* h_mixed_{nullptr};
    float* h_cpu_moe_out_{nullptr};
    uint8_t* h_ple_fp8_{nullptr};
    uint8_t* h_promo_bounce_{nullptr};  // 1 x kExpertSlotBytes (~1.7 MiB) for async LRFU promotion

    // 8-slot race-free async LRFU background promotion ring on copy_stream_
    static constexpr uint32_t kPromoRing = 8;
    struct PromoSlot {
        void* ev_wait{nullptr};
        void* ev_done{nullptr};
        uint8_t* h_bounce{nullptr};
        uint32_t vram_slot{0};
        uint32_t expert_gid{0};
        bool active{false};
    };
    std::array<PromoSlot, kPromoRing> promo_ring_{};
    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<uint8_t> miss_seen_bit_;   // 2-hit admission filter once cache is full
    std::vector<float> expert_lrfu_;       // Unique-round exposed-criticality LRFU score
    std::vector<double> expert_session_hits_;  // Cumulative session hits for warm-profile learning
    double lrfu_inv_decay_{1.0};           // O(1) lazy global decay multiplier
    uint64_t lrfu_step_counter_{0};
    uint32_t free_slot_cursor_{0};
    uint32_t rounds_since_prefill_{0};

    // O(log N) L1-resident indexed binary min-heap over resident VRAM slots (delegated to kit::LrfuMinHeapPolicy).
    extensa::kit::LrfuMinHeapPolicy lrfu_policy_;
    void heap_clear() { lrfu_policy_.clear_heap(); }
    void heap_rebuild() { lrfu_policy_.rebuild_with(slot_to_expert_, active_expert_slots_, expert_lrfu_); }
    void heap_push(uint32_t slot) { lrfu_policy_.push(slot, slot_to_expert_, expert_lrfu_); }
    void heap_remove(uint32_t slot) { lrfu_policy_.remove(slot, slot_to_expert_, expert_lrfu_); }
    void heap_update(uint32_t slot) { lrfu_policy_.update(slot, slot_to_expert_, expert_lrfu_); }
    int32_t heap_pop_min() { return lrfu_policy_.pop_min(slot_to_expert_, expert_lrfu_); }
    float heap_min_score() const { return lrfu_policy_.min_score(slot_to_expert_, expert_lrfu_); }
    void maybe_rescale_lrfu();

    // Idle-DDR5 inter-round promotion burst + off-critical-path bookkeeping + 256-entry backlog
    struct PendingPromo {
        uint32_t vram_slot{0};
        uint32_t expert_gid{0};
    };
    static constexpr uint32_t kRoundLogMaxEntries = 128u;
    static constexpr uint32_t kMaxPromoBacklog = 256u;
    struct RoundLayerLog {
        uint8_t valid{0};
        uint8_t n_hits{0};
        uint8_t n_misses{0};
        uint8_t pad{0};
        float cpu_compute_ms{0.0f};
        uint8_t hit_exp[kRoundLogMaxEntries]{};
        uint8_t hit_cnt[kRoundLogMaxEntries]{};
        uint8_t miss_exp[kRoundLogMaxEntries]{};
        uint8_t miss_cnt[kRoundLogMaxEntries]{};
    };
    std::array<RoundLayerLog, Qwen4A3BShape::kNumLayers> round_layer_log_{};
    bool round_log_has_pending_{false};
    uint32_t round_bookkeep_counter_{0u};
    uint32_t pcie_base_burst_{18u};
    double gpu_base_ms_{0.025};
    double gpu_per_hit_ms_{0.0065};
    std::vector<uint32_t> promo_queue_;
    std::vector<uint32_t> promo_backlog_;
    std::vector<uint8_t> promo_queued_bit_;
    std::vector<uint32_t> expert_last_miss_step_;
    std::vector<PendingPromo> pending_round_promos_;
    std::vector<PendingPromo> in_place_round_promos_;
    bool promo_wait_recorded_{false};
    int32_t try_claim_inplace_victim(uint32_t layer_idx, float proj_score, float hyst);
    void apply_deferred_round_bookkeeping();
    void seed_promo_backlog(const std::vector<float>& prompt_hits);
    void publish_in_place_promos();
    bool drain_promo_ring(bool blocking, bool update_device_map, std::string& err);
    bool drain_round_promotions(bool blocking, std::string& err);
    bool flush_round_promotions(std::string& err);

    // Direct-mapped in-RAM PLE row cache (default 8 MiB = 65,536 rows x 128 B, runtime power-of-2 1..256 MiB)
    PleCacheLayout ple_cache_layout_{};
    std::vector<uint64_t> ple_cache_tags_;
    std::vector<uint8_t> ple_cache_data_;
    // One decode round. Each coalesced row adds at most a page gap plus its bytes.
    struct DecodePleBatch {
        static constexpr size_t kRows = kMaxVerifyWindow * Qwen4A3BShape::kPleNumHeads;
        uint32_t positions[kRows];
        uint64_t rows[kRows];
        size_t offsets[kRows];
        IoReadReq reads[kRows];
        uint8_t data[kRows * (4096 + Qwen4A3BShape::kPleRowDim)];
        size_t misses;
        size_t count;
    };
    std::unique_ptr<DecodePleBatch> decode_ple_;
    std::vector<uint8_t> ple_mega_buf_;

    // Reusable host logits buffer (only used when temperature > 0)
    std::vector<float> h_logits_;

    // Lazy multi-slot continuous-batching state (nullptr at init() -> 0 extra VRAM at C=1).
    struct BatchRuntimeState;
    struct BatchRuntimeDeleter {
        void operator()(BatchRuntimeState* p) const noexcept;
    };
    std::unique_ptr<BatchRuntimeState, BatchRuntimeDeleter> batch_;
    void release_batch_pool();
    bool release_all_batch_slots(std::string& err);
    bool is_all_vram_batch_eligible() const noexcept;
    // True while Elastic Tail Pool expert slots are lent to extra batch slots: the C=1 pager must not carve
    // expert slots then (they would sit below the borrowed block and be handed back to the expert cache).
    bool kv_carve_blocked() const noexcept;
    bool restore_elastic_tail_pool(std::string& err);
    bool convert_slot_gdn_state(uint32_t slot_id, bool to_fp8, std::string& err);
    bool batch_slot0_gdn_to_f16(std::string& err);

    bool ensure_device_join_arena(std::string& err);
};

// q4x-join device publication & zero-copy mapped combine kernels (implemented in src/models/qwen4_moe/ops_hc_ple.cu).
namespace kernels {

bool device_join_gpu_supported();
bool device_join_kick_stream(void* stream, std::string& err);

bool moe_router_top8_q8_plan_publish(const float* router_logits_dev,
                                     const float* mixed_dev,
                                     const int32_t* layer_expert_to_slot_dev,
                                     const uint8_t* cache_base_dev,
                                     uint64_t slot_bytes,
                                     uint32_t hidden,
                                     uint32_t batch,
                                     const uint8_t** out_unique_slots_dev,
                                     uint32_t* out_unique_off_dev,
                                     uint32_t* out_unique_cnt_dev,
                                     uint32_t* out_pair_tok_dev,
                                     float* out_pair_w_dev,
                                     uint32_t* out_num_unique_hits_dev,
                                     int32_t* mapped_router_ids_dev,
                                     float* mapped_router_weights_dev,
                                     int8_t* mapped_q8_even_dev,
                                     int8_t* mapped_q8_odd_dev,
                                     int32_t* mapped_q8_bias12_dev,
                                     float* mapped_q8_scales_dev,
                                     uint32_t* mapped_gpu_router_seq_dev,
                                     uint32_t* mapped_gpu_q8_done_dev,
                                     uint32_t publish_seq,
                                     void* stream,
                                     std::string& err);

bool moe_combine_mapped_post_residual_rmsnorm(float* R_dev,
                                              const float* routed_out_dev,
                                              const float* shared_out_dev,
                                              const float* shared_gate_scalars_dev,
                                              const uint16_t* mapped_cpu_out_f16_dev,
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
                                              const uint16_t* next_block_inject_bf16_dev = nullptr,
                                              float* next_inject_out_dev = nullptr);

bool add_gated_shared_batch_f16_cpu_mapped(float* routed_out_dev,
                                           const float* shared_out_dev,
                                           const float* shared_gate_scalars_dev,
                                           const uint16_t* mapped_cpu_out_f16_dev,
                                           uint32_t has_gpu_mask,
                                           uint32_t has_cpu_mask,
                                           uint32_t hidden,
                                           uint32_t batch,
                                           void* stream,
                                           std::string& err);

}  // namespace kernels

// Resolve effective VRAM headroom in MiB with CLI-beats-env precedence:
// explicit --vram-headroom overrides EXTENSA_VRAM_HEADROOM_MIB; otherwise a valid
// non-empty env value in [16, 1024] overrides the default.
uint64_t resolve_vram_headroom_mib(uint64_t cli_headroom_mib,
                                   bool cli_explicit,
                                   const char* env_val);

}  // namespace extensa::models::qwen4_moe

// Blackwell prefill accelerator entrypoints (implemented in src/ops/gemm_blackwell.cu).
namespace extensa::ops {

inline uint64_t nvfp4_opt_act_scratch_bytes(uint32_t n_rows, uint32_t cols) {
    const uint64_t c_b = (static_cast<uint64_t>(n_rows) * (cols >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(n_rows) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t r_b = (static_cast<uint64_t>(n_rows) * sizeof(float) + 255ull) & ~255ull;
    return c_b + s_b + r_b;
}

inline uint64_t nvfp4_opt_inter_scratch_bytes(uint32_t max_pairs,
                                              uint32_t inter_size,
                                              uint32_t max_tiles = 2048u) {
    const uint64_t c_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 1) + 255ull) & ~255ull;
    const uint64_t s_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 4) + 255ull) & ~255ull;
    const uint64_t b_b = (static_cast<uint64_t>(max_pairs) * (inter_size >> 6) * sizeof(float) + 255ull) & ~255ull;
    const uint64_t t_b = (static_cast<uint64_t>(max_tiles) * 16ull + 256ull + 255ull) & ~255ull;
    return c_b + s_b + b_b + t_b;
}

// Compute-bound 1-term Blackwell sm_120a mxf4nvf4 grouped MoE prefill kernel:
// Exact GPU tile table (0 empty CTAs, handles ALL cnt >= 1 uniformly with 0 F16 fallback),
// ldmatrix.x4/x2, L2 Evict::first weights, redux.sync.max.abs.f32 quantization, opaque() pin,
// and coalesced float2 relaxed atomicAdd epilogue. fixed_acc_dev has the nvfp4_experts_batch_grouped contract.
bool nvfp4_experts_batch_grouped_opt(const uint8_t* const* unique_slots_dev,
                                     const uint32_t* unique_off_dev,
                                     const uint32_t* unique_cnt_dev,
                                     uint32_t num_unique,
                                     const uint32_t* pair_tok_dev,
                                     const float* pair_w_dev,
                                     const float* x_dev,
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
                                     bool zero_out,
                                     float gate_softcap,
                                     float up_softcap,
                                     uint8_t* x_opt_scratch_dev,
                                     bool x_opt_ready,
                                     uint8_t* inter_opt_scratch_dev,
                                     uint32_t wave_total_pairs,
                                     float* fixed_acc_dev = nullptr);

// Full-rate QMMA.SF (2.0x FP8-TC) dense prefill GEMM (M >= 64, long-K, zero-softmax, fused outer-vec scales):
// Y[batch, rows] = alpha * (X_fp8[batch, cols] @ W_fp8[rows, cols]^T) * w_row_scales[rows] * x_tok_scales[batch].
bool gemm_fp8_qmma_sf_dense(const uint8_t* w_fp8_dev,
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

}  // namespace extensa::ops
