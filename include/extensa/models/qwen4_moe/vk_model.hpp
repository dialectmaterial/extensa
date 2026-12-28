#pragma once

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/models/qwen4_moe/vk_layers.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

// Pick the next token like Qwen4Engine::sample_next: repetition penalty on
// `recent`, then greedy, or temperature with top-k (64 when unset) and top-p.
// The draw depends only on the seed and `position`. May modify `logits`.
// With `allowed`, considers the 64 best tokens and returns -1 if it rejects all.
int32_t sample_logits(std::span<float> logits, std::span<const int32_t> recent, const SamplingParams& params,
                      uint32_t position, const std::function<bool(int32_t)>& allowed = {});

// The full Qwen4-35B-A3B model on a discrete Vulkan GPU, from token IDs and
// images to logits. Token embeddings and n-gram (PLE) rows are read from the original
// safetensors files as needed. One sequence of up to `context` tokens.
class VkModel {
public:
    struct Memory {
        uint32_t context{Qwen4A3BShape::kIdxBudget};  // tokens, a multiple of 4
        uint32_t snapshots{0};
        uint32_t banks{1};  // attention caches shared by the snapshots, see VkLayers
        uint32_t ram_slots{0};  // experts kept in host memory after they leave VRAM, at most
        std::string drafter;    // directory of the DFlash2 drafter, or empty
        std::string lora;       // directory of a PEFT adapter of lm_head, or empty
        float lora_scale{1};
    };
    // `gpu` must be an initialized discrete device and outlive this object.
    bool init(ops::VkIgpuNvfp4& gpu, const std::string& model_dir, uint32_t expert_slots, std::string& err,
              const Memory& memory);

    // VRAM of the card, whether it is free or not.
    static uint64_t card_bytes(const ops::VkIgpuNvfp4& gpu);

    // Expert slots that leave about 3 GiB of VRAM beyond the dense weights for
    // the desktop and other programs, or a fifth of a card under 16 GB.
    static uint32_t default_expert_slots(const ops::VkIgpuNvfp4& gpu, const Memory& memory);
    // Memory::ram_slots that leave 4 GiB of the available host memory free.
    static uint32_t default_ram_slots(const Memory& memory);

    // Append 1..max_window() tokens. `logits` receives one row for each of the
    // last logits.size() / vocab tokens, and may be empty. After a
    // failure, call reset() before continuing. `rope` gives the place of each
    // token as from compute_mrope_positions(), or is empty for text that follows
    // the sequence. `images` holds the embeddings of the window's image tokens.
    bool forward(std::span<const int32_t> tokens, std::span<float> logits, std::string& err,
                 std::span<const RopePos3D> rope = {}, std::span<const float> images = {});
    void reset();

    // Settings of the vision encoder, without one when the model has none.
    const VisionConfig& vision() const { return vision_; }
    // Larger images are reduced to this size, about 2 million pixels. An image
    // has one token per 32 x 32 pixels, and takes at most a quarter of the context.
    uint64_t max_image_pixels() const;
    // One embedding for each of the image's tokens. The sequence stays as it is.
    bool encode_image(const PreprocessedImage& image, std::vector<float>& out, std::string& err);

    // Speculative decoding. Runs `next` along with the tokens that the drafter
    // expects after it. For each token, from `next` on, choose() receives its
    // logits, which are those of forward() for one token at a time, and appends
    // the token to follow to `out`. It returns false to end the step there. The
    // step goes on while the choices are the expected tokens, at most `limit`
    // times. All of `out` but its last token has then run.
    using Choose = std::function<bool(std::span<const float> logits, uint32_t position)>;
    struct SpeculationStats {
        uint64_t steps{0}, guesses{0}, tokens{0};  // of the steps with a draft
    };
    bool speculate(int32_t next, uint32_t limit, const SamplingParams& params, const Choose& choose,
                   std::vector<int32_t>& out, std::string& err);
    const SpeculationStats& speculation_stats() const { return speculation_; }
    // After speculate(), the logits that gave the last token of `out`.
    std::span<const float> last_logits() const { return last_logits_; }

    // Its parts. draft() draws guesses like sample_logits(). try_tokens() runs
    // tokens without moving the sequence, and keep() advances it by the first
    // `count` of them.
    static constexpr uint32_t kMaxTry = VkLayers::kDraftBlock;
    struct Guess {
        int32_t token{0};
        float confidence{0};  // the drafter's own probability for this token
    };
    bool has_drafter() const { return layers_.has_drafter(); }
    bool draft(int32_t next, const SamplingParams& params, std::span<Guess> out, std::string& err);
    bool try_tokens(std::span<const int32_t> tokens, std::span<float> logits, std::string& err);
    bool keep(uint32_t count, std::string& err);
    // Keep or bring back the whole sequence state, `index` < `snapshots`.
    bool save(uint32_t index, std::string& err);
    bool restore(uint32_t index, std::string& err);
    // False when never saved, or lost because another sequence took its bank.
    bool has_snapshot(uint32_t index) const { return layers_.has_snapshot(index); }
    // The state right after a save(), to write it to a file, and its way back.
    // For a sequence of text only: `tokens` is all of it.
    uint64_t state_bytes() const { return layers_.state_bytes(); }
    bool read_state(std::span<uint8_t> out, std::string& err);
    bool read_page(uint32_t page, std::span<uint8_t> out, std::string& err) { return layers_.read_page(page, out, err); }
    bool load_state(std::span<const uint8_t> state, std::string& err);
    bool load_page(uint32_t page, std::span<const uint8_t> data, std::string& err) { return layers_.load_page(page, data, err); }
    bool finish_load(std::span<const int32_t> tokens, std::string& err);

    // Uses of each expert, summed over past runs, in the file format of the CUDA
    // engine. Loading one before the first forward() lets preload_experts()
    // fill the cache. Returns false without an error when no valid file exists.
    bool load_expert_profile(const std::filesystem::path& path, std::string& err);
    bool save_expert_profile(const std::filesystem::path& path, std::string& err) const;
    bool preload_experts(uint32_t& loaded, std::string& err) { return layers_.preload_experts(loaded, err); }
    // See VkLayers::lend().
    bool lend(uint64_t bytes, uint64_t& lent, std::string& err) { return layers_.lend(bytes, lent, err); }

    static constexpr uint32_t max_window() { return VkLayers::kMaxWindow; }  // tokens per forward()
    uint32_t position() const { return pos_; }
    const VkLayers& layers() const { return layers_; }

private:
    struct PleShard {
        uint32_t file{0};
        uint64_t offset{0}, rows{0};
    };
    bool init_ple(std::string& err);
    bool init_drafter(const std::string& dir, std::string& err);
    bool read_inputs(std::span<const int32_t> tokens, std::span<const float> images, std::string& err);

    SafeTensorsArchive archive_;
    IoUringStore disk_;
    VkLayers layers_;
    VisionConfig vision_;
    const TensorInfo* embed_{nullptr};
    std::vector<PleShard> ple_shards_;
    std::array<int64_t, 16> ple_offsets_{}, ple_sizes_{};
    std::array<int64_t, 3> ple_multipliers_{};
    std::array<float, 256> fp8_{};  // decoded and scaled PLE bytes
    std::vector<IoReadReq> reads_;
    std::vector<uint16_t> embed_bits_;
    std::vector<uint8_t> ple_bits_;
    std::vector<float> residual_, ple_;
    int32_t prev1_{-1}, prev2_{-1};
    uint32_t pos_{0};
    int32_t place_{0};  // of the next text token on the RoPE axes. Images take fewer places than tokens.
    struct Mark {
        int32_t prev1{-1}, prev2{-1}, place{0};
        uint32_t pos{0};
    };
    std::vector<Mark> marks_;
    // [vocabulary, kDraftRank] BF16 factors that score a token after another
    std::vector<uint16_t> predecessor_, successor_;
    std::vector<float> draft_x_;  // embeddings of the next token, then of the masks
    std::array<int32_t, kMaxTry> tried_{};
    uint32_t tried_count_{0};
    std::vector<float> tried_logits_;
    std::span<const float> last_logits_;  // in tried_logits_
    SpeculationStats speculation_;
    // Drafts are longer in predictable text, and pause where they cost more
    // time than they save.
    uint32_t draft_rows_{3}, pause_{0}, next_pause_{4};
    double profit_{0.5};  // recent average, in tokens per draft
};

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
