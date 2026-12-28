#pragma once

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/core/safetensors.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

class LoraAdapter;

// Complete Qwen4 decoder layers on a discrete Vulkan GPU. Weights, recurrent
// state, KV cache and activations stay in VRAM. Consecutive layers whose 256
// experts are all resident run in a single queue submission.
class VkLayers {
public:
    // A window goes through each layer in GPU passes of up to kMaxBatch tokens,
    // and its missing experts are fetched once per layer.
    static constexpr uint32_t kMaxBatch = 128, kMaxWindow = 2048;
    using Route = ops::VkIgpuNvfp4::Route;

    enum class Kind { Bf16, F32, Bytes };
    // Copies one tensor by its safetensors name. `rows` is the leading
    // dimension and `cols` the product of the others. F32 also accepts BF16
    // sources. For Bytes, only the total size is checked.
    using Reader = std::function<bool(const std::string& name, uint64_t rows, uint64_t cols, Kind kind,
                                      void* dst, std::string& err)>;
    static Reader safetensors(const SafeTensorsArchive& archive);
    // EXTENSA_DENSE_BF16: the dense weights stay as they are in the files, to measure what Q6 costs.
    static bool dense_bf16();

    // Intermediate results of the last layer in a forward() call of at most
    // kMaxBatch tokens, [batch, 2048] each.
    struct Trace {
        std::vector<float> attn_mixed, attn_out, mlp_mixed, moe_out;
        std::vector<Route> routes;
        std::vector<uint32_t> blocks;  // [batch, 512] attended blocks. Rows are valid past 2048 tokens.
    };

    VkLayers() = default;
    ~VkLayers() { release(); }
    VkLayers(const VkLayers&) = delete;
    VkLayers& operator=(const VkLayers&) = delete;

    // `gpu` must be an initialized discrete device and outlive this object.
    // `context` is the most tokens a sequence can hold, up to kMaxContext.
    static constexpr uint32_t kMaxContext = 262144;
    bool init(ops::VkIgpuNvfp4& gpu, std::string& err, float eps = 1e-6f, double rope_theta = 1e7,
              uint32_t context = Qwen4A3BShape::kIdxBudget);
    void release();

    // Load everything except routed experts: Q6 for attention projections and
    // hc.down, BF16 for hc.up, the router and the shared expert.
    bool load_layer(uint32_t layer, const Reader& read, std::string& err);
    // Final hyper-connection mixer and lm_head, stored in Q6. `lora` may add a
    // low-rank matrix to lm_head, its only supported target.
    bool load_head(const SafeTensorsArchive& archive, std::string& err, LoraAdapter* lora = nullptr);
    // Raw UE4M3 expert slot (Qwen4A3BShape::kExpertSlotBytes).
    static bool read_expert(uint32_t layer, uint32_t id, const Reader& read, std::span<uint8_t> slot, std::string& err);
    // Copy one expert to VRAM for good.
    bool load_expert(uint32_t layer, uint32_t id, std::span<const uint8_t> slot, std::string& err);
    // Experts without a permanent VRAM copy go through a cache of `slots` VRAM
    // slots shared by all layers, at least kMinCacheSlots so that one window
    // always fits. The least valuable expert is evicted, scoring each use with
    // the exponential decay of the CUDA engine.
    static constexpr uint32_t kMinCacheSlots = Qwen4A3BShape::kNumExperts;
    // Evicted experts move to at most `ram_slots` slots of host memory, which
    // are several times faster to read than the disk. Fewer if memory is short.
    bool init_expert_cache(uint32_t slots, std::string& err, uint32_t ram_slots = 0);
    // Read the layer's remaining experts from the original safetensors files on
    // a cache miss. All layers must use the same archive.
    bool set_expert_files(uint32_t layer, const SafeTensorsArchive& archive, std::string& err);
    // Copy one expert from host memory on a cache miss. The slot must stay
    // valid until release().
    bool set_host_expert(uint32_t layer, uint32_t id, std::span<const uint8_t> slot, std::string& err);

    // Routed uses of each expert (layer * 256 + id) since init_expert_cache().
    std::span<const uint64_t> expert_uses() const;
    // Expect each expert at the rate of these past uses: rank the evictions of
    // an unused cache and queue the experts for preload_experts(). Values must
    // be finite and not negative.
    bool expect_experts(std::span<const float> uses, std::string& err);
    // Copy the next few expected experts to free cache slots, the most used
    // first: VRAM, then host memory. `loaded` is zero once none is left or the
    // cache is full.
    bool preload_experts(uint32_t& loaded, std::string& err);
    // Leave at least `bytes` of the cache's VRAM to another program, whole
    // buffers at a time, or as much as the smallest cache allows. Zero takes
    // everything back, and queues the most used absent experts for
    // preload_experts(). `lent` gets what the other program has afterwards.
    bool lend(uint64_t bytes, uint64_t& lent, std::string& err);
    uint64_t lent_bytes() const;

    // Advance layers [first, first + count) over a window of 1..kMaxWindow tokens.
    // `residual` is [batch, 4, 2048], updated in place. Position zero restarts
    // the sequence, any other position must equal the tokens already consumed.
    // `logits` is empty, or holds one row per token for the last tokens of the
    // window when the range ends at the last layer.
    // `ple` is the dequantized [batch, 2048] n-gram embedding, required when
    // the range includes layer 1. Past 2048 tokens, attention covers the blocks
    // chosen by the sparse indexer. After a failure the affected layers accept
    // position zero only and the expert cache is empty.
    // A provisional window leaves the sequence where it was, until keep().
    // `rope` gives the place of each token, or is empty when it is its position.
    bool forward(uint32_t first, uint32_t count, uint32_t pos, std::span<float> residual,
                 std::span<const float> ple, std::string& err, Trace* trace = nullptr,
                 std::span<float> logits = {}, bool provisional = false, std::span<const RopePos3D> rope = {});

    // Speculation with the DFlash2 drafter, a small model that guesses several
    // tokens at once from activations of this one. Load it after the output
    // head and before the snapshots. A window of up to kDraftBlock tokens can
    // then be provisional, and gives the same results as its tokens one by one.
    static constexpr uint32_t kDraftBlock = 8, kDraftLayers = 5, kDraftTopK = 16, kDraftRank = 256;
    // The drafter reads what enters attention in these layers.
    static constexpr std::array<uint32_t, 5> kDraftTaps{20, 24, 28, 32, 36};
    bool load_drafter(const SafeTensorsArchive& archive, std::string& err);
    bool has_drafter() const;
    // Advance the sequence by the first `count` tokens of the provisional window.
    bool keep(uint32_t count, std::string& err);
    // For each position after the next one, the best tokens with their scores,
    // and the features that rank one token after another.
    struct DraftRow {
        std::array<int32_t, kDraftTopK> ids;
        std::array<float, kDraftTopK> logits;
        std::array<float, kDraftRank> features;
    };
    // `x` holds the embeddings of the next token and of one mask for each row.
    // The first rows do not depend on how many follow. Up to three cost less.
    bool draft(std::span<const float> x, std::span<DraftRow> out, std::string& err);

    // The vision encoder. Its matrices stay in the files, and go through VRAM
    // one block at a time for each image. Nothing large remains afterwards.
    static constexpr uint32_t kPatchDim = 1536, kMaxPatches = 16384;
    bool load_vision(Reader read, std::string& err);
    bool has_vision() const;
    // `patches` is [rows * cols, kPatchDim] in groups of 2 x 2, as from
    // preprocess_image(). `out` gets one embedding per group, [groups, 2048].
    bool encode_image(std::span<const float> patches, uint32_t rows, uint32_t cols, std::span<float> out, std::string& err);

    // Copies of the sequence state in VRAM, for layers that share one position.
    // Allocate them once every layer is loaded. A snapshot copies the recurrent
    // state only. Its attention cache stays in one of `banks` full-size banks,
    // shared by all snapshots that are prefixes of the same sequence. Taking
    // another path from a snapshot, or restarting at position zero, moves to
    // another bank when snapshots need the current one. The least recently used
    // bank is recycled and its snapshots are lost.
    static constexpr uint32_t kKvRowBytes = Qwen4A3BShape::kQsaHeadDim + 4 * uint32_t(sizeof(uint16_t));
    // Keys of the indexer's incomplete block, and the place of its first token.
    static constexpr uint32_t kIndexTail = (Qwen4A3BShape::kIdxCompressRatio - 1) * Qwen4A3BShape::kIdxHeadDim + 4;
    static constexpr uint64_t snapshot_bytes() {
        using S = Qwen4A3BShape;
        return uint64_t(S::kNumGdnLayers) * (S::kGdnValDim * S::kGdnHeadDim * sizeof(uint16_t) +
                                             (S::kGdnConvKernel - 1) * S::kGdnQkvDim * sizeof(float)) +
               uint64_t(S::kNumQsaLayers) * kIndexTail * sizeof(float) +
               uint64_t(9) * S::kHcStreamDim * sizeof(float);
    }
    // Keys and values of one bank, plus the normalized keys of the indexer.
    static constexpr uint64_t kv_bytes(uint32_t context) {
        using S = Qwen4A3BShape;
        return uint64_t(S::kNumQsaLayers) * (uint64_t(context) * 2 * S::kQsaKvHeads * kKvRowBytes +
                                             uint64_t(context / S::kIdxCompressRatio) * S::kIdxHeadDim * sizeof(float));
    }
    bool init_snapshots(uint32_t count, uint32_t banks, std::string& err);
    bool save_snapshot(uint32_t index, std::string& err);
    bool load_snapshot(uint32_t index, std::string& err);
    bool has_snapshot(uint32_t index) const;

    // The same state in host memory, to keep it in a file: the recurrent part,
    // then the attention cache in pages of kPageTokens tokens. What a page has
    // beyond the sequence is zero. The state is that of the last save_snapshot()
    // or load_snapshot(). To bring it back, load the recurrent part, then every
    // page. The sequence is empty until finish_load().
    static constexpr uint32_t kPageTokens = 1024;
    static constexpr uint64_t page_bytes() { return kv_bytes(kPageTokens); }
    uint64_t state_bytes() const;
    bool read_state(std::span<uint8_t> out, std::string& err);
    bool read_page(uint32_t page, std::span<uint8_t> out, std::string& err);
    bool load_state(std::span<const uint8_t> state, std::string& err);
    bool load_page(uint32_t page, std::span<const uint8_t> data, std::string& err);
    bool finish_load(uint32_t len, std::string& err);
    uint32_t context() const;

    bool healthy() const;  // false once a GPU submission has failed
    struct CacheStats {
        uint64_t lookups{0};     // distinct experts per layer and window
        uint64_t misses{0};      // not in VRAM
        uint64_t ram_hits{0};    // misses served by the host memory slots
        uint64_t guess_reads{0};  // experts read from disk before their layer asked for them
        uint64_t guess_hits{0};   // misses that found such a read done or started
        uint64_t file_bytes{0};
        double load_ms{0};       // host time spent filling the staging buffer
    };
    CacheStats cache_stats() const;
    uint64_t vram_bytes() const;
    uint64_t ram_bytes() const;  // host memory slots of the expert cache
    uint32_t last_submissions() const;  // queue submissions made by the last forward()

private:
    struct Impl;
    Impl* impl_{nullptr};
};

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
