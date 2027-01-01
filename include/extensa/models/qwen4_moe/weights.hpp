#pragma once

#include "extensa/core/batch_types.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/fp8_pack.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

// Packed per-expert NVFP4 global scale metadata (256 bytes at end of each slot).
struct alignas(256) ExpertMeta {
    float gate_input_scale{1.0f};
    float gate_weight_scale2{1.0f};
    float up_input_scale{1.0f};
    float up_weight_scale2{1.0f};
    float down_input_scale{1.0f};
    float down_weight_scale2{1.0f};
    uint32_t pad[58]{};
};
static_assert(sizeof(ExpertMeta) == Qwen4A3BShape::kScalesMetaBytes);

struct PleShardLoc {
    uint32_t io_file_index{0};
    uint64_t file_offset{0};
    uint64_t rows{0};
};

// Host-memory gate shared by the buffered-PLE auto policy (high_ram_ple_host) and the RAM-resident PLE path:
// >= 48 GiB total, >= 32 GiB available, and RAM-resident (non-mmap) experts. Pure, so tests can probe laptop sizes.
bool high_ram_ple_policy(uint64_t mem_total_bytes, uint64_t mem_avail_bytes, bool experts_file_backed);

// Pre-spawn gate for the PLE RAM warmer. Real-sized tables (>= 1 GiB) need MemAvailable >= table + 8 GiB so
// warming never evicts earlier shards (or the experts) from the page cache; smaller synthetic tables always pass
// and rely on the warmer's in-loop ram_warm_min_avail_bytes floor. Pure, so tests can probe host sizes.
bool ple_ram_warm_mem_ok(uint64_t total_bytes, uint64_t mem_avail_bytes);

struct PleTableStore {
    PleTableStore();
    ~PleTableStore();
    PleTableStore(const PleTableStore&) = delete;
    PleTableStore& operator=(const PleTableStore&) = delete;

    IoUringStore io;
    std::array<PleShardLoc, Qwen4A3BShape::kPleNumShards> shards{};
    std::array<int64_t, Qwen4A3BShape::kPleNumHeads> head_offsets{};
    std::array<int64_t, Qwen4A3BShape::kPleNumHeads> head_vocab_sizes{};
    std::array<int64_t, 3> layer_multipliers{};
    float weight_scale{1.0f};
    uint64_t total_rows{0};
    uint64_t rows_per_shard{0};
    uint64_t total_bytes{0};

    // Unique PLE shard files in io_file_index order, and whether the store was opened with O_DIRECT requested
    // (set by init_ple_store; --direct-ple and dump-logits keep this true and never map or warm).
    std::vector<std::string> paths;
    bool direct_io_requested{true};

    // Fetch all 16 PLE head rows (16 x 128 FP8 bytes = 2048 bytes) for a list of global row indices.
    bool fetch_rows(const uint64_t* global_row_ids, size_t count, uint8_t* dst_fp8, std::string& err);

    // RAM-resident PLE (Linux, high-RAM hosts only; Windows builds are no-op stubs that never map).
    // open_ram_mappings: one read-only MAP_SHARED mapping per unique shard file (page cache only, no anonymous RAM).
    // Call only when !direct_io_requested && high_ram_ple_host(...). Idempotent; fails cleanly if a shard does not
    // fit its file. start_ram_warm: mincore() probe of 32 pages per shard (4,096 pages over 128 shards); 100%
    // resident marks the table RAM resident at once, else (if ple_ram_warm_mem_ok) a cancellable background thread
    // preads every shard slice through the page cache in 4 MiB chunks (aborting under host memory pressure), then
    // re-probes and marks the table resident only if >= 99% of sampled pages stayed in the page cache. A warmer
    // that already finished (aborted or unverified) is joined and respawned by the next start_ram_warm. Rows are
    // read from the mapping only once is_ram_resident() is true, so cold NVMe pages never take synchronous faults.
    bool open_ram_mappings(const std::vector<std::string>& paths, std::string& err);
    bool has_ram_mappings() const;
    void start_ram_warm();
    void stop_ram_warm();   // Cancels and joins the warmer; keeps an already-reached resident state.
    bool ram_warm_running() const;  // A warmer thread exists and has not finished yet.
    // mincore() residency probe over kRamProbePagesPerShard evenly spaced pages per non-empty shard. Returns false
    // (sampled = resident = 0) without mappings or when the page size is unavailable.
    static constexpr uint32_t kRamProbePagesPerShard = 32;
    bool probe_ram_residency(uint32_t& sampled, uint32_t& resident) const;
    void close_ram_mappings();  // stop_ram_warm + munmap/close; is_ram_resident() becomes false.
    void close();               // close_ram_mappings + io.close()
    bool is_ram_resident() const { return ram_warm_.load(std::memory_order_acquire); }
    // Copy rows straight from the mapped shards (requires is_ram_resident()). dst holds count x 128 bytes.
    void fetch_row_ram(uint64_t global_row_id, uint8_t* dst_128) const;
    void fetch_rows_ram(const uint64_t* global_row_ids, size_t count, uint8_t* dst_fp8) const;

    // Warmer tuning (tests only): abort when MemAvailable drops below this, and skip the mincore fast path.
    uint64_t ram_warm_min_avail_bytes{16ull << 30};
    bool ram_warm_skip_probe{false};

private:
    struct RamState;
    std::unique_ptr<RamState> ram_;
    std::atomic<bool> ram_warm_{false};
};

struct HyperConnWeights {
    ops::Q6Matrix down;             // [256, 8192] Q6_32 (sector-aligned, -35.5 MiB VRAM & -22% BW!)
    ops::Fp8Matrix up;              // [8192, 256]
    uint16_t* block_inject{nullptr};// BF16 [4, 8192] (null on final mixer)
    float* hc_norm{nullptr};        // F32 [8192] (pre-added +1.0f on load)
};

struct LayerWeights {
    bool is_qsa{false};
    HyperConnWeights attn_hc;
    HyperConnWeights mlp_hc;

    // Gated DeltaNet weights (when !is_qsa) — Q6_32 (6.25 bpw, lower MSE than FP8, -21.9% VRAM & bandwidth!)
    ops::Q6Matrix gdn_qkv;          // [8192, 2048]
    ops::Q6Matrix gdn_z;            // [4096, 2048]
    ops::Q6Matrix gdn_out;          // [2048, 4096]
    uint16_t* gdn_in_a{nullptr};    // BF16 [32, 2048]
    uint16_t* gdn_in_b{nullptr};    // BF16 [32, 2048]
    float* gdn_conv1d{nullptr};     // F32 [8192, 4]
    float* gdn_a_negexp{nullptr};   // F32 [32] (-exp(double(A_log)))
    float* gdn_dt_bias{nullptr};    // F32 [32]
    float* gdn_norm{nullptr};       // F32 [128] (NO +1.0f)

    // QSA weights (when is_qsa)
    ops::Q6Matrix qsa_q;            // [8192, 2048]
    ops::Q6Matrix qsa_k;            // [512, 2048]
    ops::Q6Matrix qsa_v;            // [512, 2048]
    ops::Q6Matrix qsa_o;            // [2048, 4096]
    ops::Q6Matrix idx_qk;           // [640, 2048]
    float* qsa_q_norm{nullptr};     // F32 [256] (+1.0f)
    float* qsa_k_norm{nullptr};     // F32 [256] (+1.0f)
    float* idx_q_ln{nullptr};       // F32 [128] (+1.0f)
    float* idx_k_ln{nullptr};       // F32 [128] (+1.0f)

    // Shared expert + router
    uint16_t* router_gate{nullptr};         // BF16 [256, 2048] (nullptr when Q6_32 reclaimed under EXTENSA_VRAM_RECLAIM=1)
    ops::Q6Matrix router_gate_q6;           // Q6_32 [256, 2048] (-24.4 MiB VRAM & 2x less decode router BW!)
    ops::MxFp8Matrix shared_gate;           // [512, 2048] Block-32 MXFP8 (E4M3 + UE8M0)
    ops::MxFp8Matrix shared_up;             // [512, 2048] Block-32 MXFP8 (E4M3 + UE8M0)
    ops::MxFp8Matrix shared_down;           // [2048, 512] Block-32 MXFP8 (E4M3 + UE8M0)
    uint16_t* shared_expert_gate{nullptr};  // BF16 [1, 2048]
};

// Active per-expert slot geometry (either legacy 8-bit UE4M3 scales or SC6 lossless 6-bit scales).
struct ExpertSlotLayout {
    bool sc6{false};
    uint64_t slot_bytes{Qwen4A3BShape::kExpertSlotBytes};
    uint64_t gate_data_off{Qwen4A3BShape::kGateDataOff};
    uint64_t gate_scale_off{Qwen4A3BShape::kGateScaleOff};
    uint64_t gate_scale_bytes{Qwen4A3BShape::kGateScaleBytes};
    uint64_t up_data_off{Qwen4A3BShape::kUpDataOff};
    uint64_t up_scale_off{Qwen4A3BShape::kUpScaleOff};
    uint64_t up_scale_bytes{Qwen4A3BShape::kUpScaleBytes};
    uint64_t down_data_off{Qwen4A3BShape::kDownDataOff};
    uint64_t down_scale_off{Qwen4A3BShape::kDownScaleOff};
    uint64_t down_scale_bytes{Qwen4A3BShape::kDownScaleBytes};
    uint64_t meta_off{Qwen4A3BShape::kMetaOff};

    static constexpr ExpertSlotLayout legacy_u8() { return ExpertSlotLayout{}; }
    static constexpr ExpertSlotLayout packed_sc6() {
        ExpertSlotLayout l{};
        l.sc6 = true;
        l.slot_bytes = Qwen4A3BShape::kSc6ExpertSlotBytes;
        l.gate_data_off = Qwen4A3BShape::kSc6GateDataOff;
        l.gate_scale_off = Qwen4A3BShape::kSc6GateScaleOff;
        l.gate_scale_bytes = Qwen4A3BShape::kGateScaleSc6Bytes;
        l.up_data_off = Qwen4A3BShape::kSc6UpDataOff;
        l.up_scale_off = Qwen4A3BShape::kSc6UpScaleOff;
        l.up_scale_bytes = Qwen4A3BShape::kUpScaleSc6Bytes;
        l.down_data_off = Qwen4A3BShape::kSc6DownDataOff;
        l.down_scale_off = Qwen4A3BShape::kSc6DownScaleOff;
        l.down_scale_bytes = Qwen4A3BShape::kDownScaleSc6Bytes;
        l.meta_off = Qwen4A3BShape::kSc6MetaOff;
        return l;
    }
};

// Only immutable CPU data may cross a CUDA reset. SC6 outlier buffers must
// travel with their packed slots, preserving the underlying allocation addresses.
struct Qwen4HostWeights {
    PinnedArena pinned_experts;
    std::vector<uint16_t> host_embed_tokens;  // BF16 [248320, 2048]
    ExpertSlotLayout expert_layout{ExpertSlotLayout::legacy_u8()};
    std::vector<uint8_t> expert_cpu_only;                      // [kTotalExperts]: 1 for rare SC6 span>63 outliers
    std::vector<std::unique_ptr<uint8_t[]>> sc6_outlier_scales_;  // Persistent raw 8-bit [gate,up,down] for outliers
    uint32_t sc6_outlier_count{0};

    bool transfer_to(Qwen4HostWeights& dst) {
        if (!pinned_experts.transfer_unregistered_to(dst.pinned_experts)) return false;
        dst.host_embed_tokens = std::move(host_embed_tokens);
        dst.expert_layout = expert_layout;
        dst.expert_cpu_only = std::move(expert_cpu_only);
        dst.sc6_outlier_scales_ = std::move(sc6_outlier_scales_);
        dst.sc6_outlier_count = sc6_outlier_count;
        return true;
    }
};

class SleepingWeights {
public:
    static constexpr uint64_t kHeadroom = 2560ull << 20;

    void trim(uint64_t available, bool healthy) {
        if (!healthy || available < kHeadroom) clear();
    }
    void clear() { host_.reset(); }
    bool present() const { return host_ != nullptr; }

    bool retain(Qwen4HostWeights& src, uint64_t fingerprint, uint64_t available, bool healthy) {
        clear();
        if (!healthy || available < kHeadroom) return false;
        auto host = std::make_unique<Qwen4HostWeights>();
        if (!src.transfer_to(*host)) return false;
        fingerprint_ = fingerprint;
        host_ = std::move(host);
        return true;
    }

    bool take(Qwen4HostWeights& dst, uint64_t fingerprint, uint64_t available, bool healthy) {
        trim(available, healthy);
        auto host = std::move(host_);
        return host && fingerprint == fingerprint_ && host->transfer_to(dst);
    }

private:
    uint64_t fingerprint_{0};
    std::unique_ptr<Qwen4HostWeights> host_;
};

struct Qwen4Weights : Qwen4HostWeights {
    bool resumed_host{false};
    Qwen4Weights();
    ~Qwen4Weights();
    std::string model_dir;
    Qwen4Config config;
    VramArena dense_vram;
    VramArena expert_cache_vram;
    PleTableStore ple;

    std::array<LayerWeights, Qwen4A3BShape::kNumLayers> layers{};
    HyperConnWeights final_hc_mixer;
    ops::Q6Matrix lm_head;  // [248320, 2048]

    // Layer 1 PLE projection weights (on device)
    ops::Q6Matrix ple_key_proj;   // [8192, 2048]
    ops::Q6Matrix ple_val_proj;   // [2048, 2048]
    float* ple_conv1d{nullptr};    // F32 [8192, 4]
    float* ple_norm_conv{nullptr}; // F32 [8192] (+1.0f)
    float* ple_norm_key{nullptr};  // F32 [8192] (+1.0f)
    float* ple_norm_query{nullptr};// F32 [8192] (+1.0f)

    uint32_t expert_cache_slots{0};
    DenseNvfp4Policy nvfp4_policy{};
    double dense_load_sec{0.0};
    double experts_load_sec{0.0};

    bool is_expert_cpu_only(uint32_t gid) const {
        return gid < expert_cpu_only.size() && expert_cpu_only[gid] != 0u;
    }

    // Set before load(): ExpertStoreMode::Mmap maps experts from a derived cache file instead of host RAM.
    ExpertStoreOptions expert_store;
    std::string expert_store_path;     // resolved store file (Mmap mode)
    bool expert_store_built{false};    // true when this load() had to build the store

    // Set before load(): optional Sign-Magnitude Group-32 INT4 KV cache (4 expert slots/1K page vs 7 for INT8).
    bool q4_kv{false};

    // Set before load(): optional PEFT LoRA adapter directory merged on GPU into dense BF16 weights before quantization.
    std::string lora_dir;
    float lora_scale{1.0f};
    bool lora_allow_unapplied{false};
    bool lora_loaded{false};
    uint32_t lora_rank{0};
    float lora_alpha{0.0f};
    float lora_effective_scale{0.0f};
    uint32_t lora_merged_pairs{0};
    uint32_t lora_total_pairs{0};
    double lora_merge_sec{0.0};
    std::string lora_base_model;

    // Opt-in pinned host BF16 shadow for <15 ms zero-restart LoRA hot-swap (--lora-hotswap / EXTENSA_LORA_HOTSWAP=1).
    bool lora_hotswap_enabled{false};
    bool has_lora_hotswap_shadow() const noexcept;
    uint64_t lora_hotswap_shadow_bytes() const noexcept;
    bool hotswap_lora(const LoraSwapRequest& req, LoraSwapResult& out, void* stream, std::string& err);
    // Names of dense targets currently holding a merged LoRA delta (non-empty when --lora-hotswap is active).
    std::vector<std::string> active_lora_target_names() const;
    // Copy packed device weight bytes for each named LoRA-eligible dense target (for bit-exact hot-vs-cold checks).
    bool snapshot_dense_target_bytes(const std::vector<std::string>& names,
                                     std::vector<uint8_t>& out_bytes,
                                     std::string& err) const;

    // Optional pure-CPU/NVMe preload that runs concurrently while the GPU wakes from PCIe D3cold.
    // Opens safetensors headers, initializes PLE io_uring, reserves the 2 MiB THP host arena, and
    // streams embed_tokens + expert-only byte ranges until `stop_early` becomes true.
    // Safe to skip; load() automatically consumes any preloaded state when present.
    bool preload_host(const std::string& model_dir,
                      bool direct_io_ple,
                      const std::atomic<bool>* stop_early,
                      std::string& err);

    bool load(const std::string& model_dir,
              const DeviceInfo& dev,
              uint32_t ctx_tokens,
              bool direct_io_ple,
              std::string& err,
              uint64_t extra_vram_reserve_bytes = 0,
              bool defer_expert_cache = false);

    // Stage 4 R1: Allocate Unified VRAM Expert Cache AFTER runtime_vram_ and blas_ are allocated,
    // using live free VRAM minus `headroom_bytes` (default 64 MiB) instead of a blind 414 MiB pre-reserve!
    bool allocate_expert_cache(uint32_t ctx_tokens,
                               uint64_t headroom_bytes,
                               std::string& err,
                               bool q4_kv_override = false);

    bool map_expert_store(const std::string& model_dir, const SafeTensorsArchive& ar, std::string& err);

private:
    struct PreloadState;
    std::unique_ptr<PreloadState> preload_;
    struct LoraHotswapShadow;
    std::unique_ptr<LoraHotswapShadow> lora_shadow_;
};

// Expert store spec for this model: slot geometry plus the 12 source ranges of each of the 10,240 experts
// (the same copy list the in-RAM packer uses).
bool build_expert_store_spec(const SafeTensorsArchive& ar, ExpertStoreSpec& spec, std::string& err);

}  // namespace extensa::models::qwen4_moe
