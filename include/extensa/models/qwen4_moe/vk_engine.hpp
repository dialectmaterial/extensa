#pragma once

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/models/qwen4_moe/vk_model.hpp"
#include "extensa/server/engine_iface.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

// VkModel behind the engine interface of the HTTP server. A few snapshots of
// the sequence state let a request continue from the longest known prefix of
// its prompt, because the recurrent layers cannot be rewound.
class VkEngine {
public:
    static constexpr uint32_t kSnapshots = 6, kBanks = 3;  // up to three separate conversations
    // `drafter` is the directory of the DFlash2 drafter, or empty.
    static VkModel::Memory memory(uint32_t context, const std::string& drafter) { return {context, kSnapshots, kBanks, 0, drafter}; }

    // `gpu` must be an initialized discrete device and outlive this object.
    bool init(ops::VkIgpuNvfp4& gpu, const std::string& model_dir, uint32_t expert_slots, const VkModel::Memory& memory,
              std::string& err);

    // Keep what the model has read of the system prompt and the tools in files,
    // for the next start. Nothing of the messages after it goes there. `model`
    // and `build` are fingerprints: files made by another model or another
    // version of the engine are not used. Without a budget, does nothing. The
    // engine works as well when this fails.
    bool keep_on_disk(const DiskPrefixCacheOptions& options, uint64_t model, uint64_t build, std::string& err);

    bool prefill_cached(const std::vector<int32_t>& prompt, uint32_t& cached, std::string& err, uint32_t sys_prefix_hint,
                        const std::vector<uint32_t>& hints, CancelCheck cancel, bool* cancelled);
    // The same for a prompt with one image token per image. `expanded` gets the
    // prompt as the model sees it. Images of the known prefix cost nothing.
    bool prefill_images(const std::vector<int32_t>& prompt, const std::vector<server::RawImagePayload>& images,
                        std::vector<int32_t>& expanded, uint32_t& cached, std::string& err, uint32_t sys_prefix_hint,
                        CancelCheck cancel, bool* cancelled);
    // Decodes an image in place, or says what is wrong with it.
    static bool validate_image(server::RawImagePayload& image, std::string& err);
    // Replace a finished answer by `suffix`, its form in the next prompt.
    server::CompactPrefixStatus compact_prefix(const std::vector<int32_t>& base, const std::vector<int32_t>& suffix,
                                               CancelCheck cancel, bool& dirty, std::string& err);
    // Every forward keeps the state and token history in step, so a decode
    // stopped between two tokens leaves nothing to repair.
    bool salvage_decode_abort(const std::vector<int32_t>&, const std::vector<int32_t>&, std::string&) { return healthy(); }
    bool forward_token(int32_t token, bool compute_logits, std::string& err);
    bool sample_next(const SamplingParams& params, const std::vector<int32_t>& recent, int32_t& out, std::string& err,
                     const server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tool_choice);
    // Run `token` and the ones after it that the drafter predicts. `out` gets
    // the token after each of them, the same as with one token per step.
    bool speculative_step(int32_t token, uint32_t max_new_tokens, const SamplingParams& params,
                          const std::vector<int32_t>& recent, std::vector<int32_t>& out, std::string& err,
                          server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tool_choice);
    bool reset(std::string& err);  // the current sequence only, snapshots stay valid

    uint32_t max_ctx() const { return model_.layers().context(); }
    int32_t current_pos() const { return int32_t(model_.position()); }
    uint32_t active_expert_slots() const { return expert_slots_; }
    bool has_drafter() const { return model_.has_drafter(); }
    bool healthy() const { return model_.layers().healthy(); }
    server::ServeEngineStats stats() const;
    RadixCacheStats radix_cache_stats() const {
        auto stats = prefix_stats_;
        disk_.fill_stats(stats);
        return stats;
    }
    const VkModel& model() const { return model_; }
    VkModel& model() { return model_; }

private:
    struct Snapshot {
        std::vector<int32_t> tokens;  // empty when unused
        std::vector<float> logits;    // after the last token, or empty
        uint64_t used{0};
    };
    struct Picture {
        const server::RawImagePayload* image;
        uint64_t hash;
        uint32_t start, count;  // its tokens in the prompt
    };
    struct Embedding {
        uint64_t hash;
        std::vector<float> rows;  // [tokens, hidden size]
    };
    const std::vector<float>* embed(const Picture& picture, std::string& err);
    bool forward(std::span<const int32_t> tokens, bool want_logits, std::string& err);
    bool advance(std::span<const int32_t> target, size_t end, bool want_logits, CancelCheck cancel, bool* cancelled,
                 std::string& err);
    bool save(bool with_logits, std::string& err);
    bool restore(Snapshot& s, std::string& err);
    void forget_lost_snapshots();
    bool write_to_disk(std::string& err);
    bool read_from_disk(const std::vector<int32_t>& prompt, std::string& err);
    void count_decode(const VkLayers::CacheStats& before);

    VkModel model_;
    uint32_t expert_slots_{0};
    std::vector<int32_t> history_;  // tokens behind the current state, those of images as negative fingerprints
    std::vector<float> logits_, scratch_;
    bool logits_valid_{false};  // logits_ follow the last token of history_
    std::array<Snapshot, kSnapshots> snapshots_;
    std::vector<Embedding> embeddings_;  // of the last images, the most recent at the end
    // Of the prompt being read, when it has images.
    std::vector<Picture> pictures_;
    std::vector<RopePos3D> places_;
    uint64_t image_pixels_{0};
    uint64_t tick_{0}, decode_lookups_{0}, decode_misses_{0}, forced_tokens_{0}, tokens_{0};
    RadixCacheStats prefix_stats_;
    DiskPrefixCache disk_;
};

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
