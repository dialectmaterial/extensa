#include "extensa/models/qwen4_moe/vk_engine.hpp"

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace extensa::models::qwen4_moe {
namespace {
using S = Qwen4A3BShape;

bool starts_with(std::span<const int32_t> tokens, std::span<const int32_t> prefix) {
    return prefix.size() <= tokens.size() && std::equal(prefix.begin(), prefix.end(), tokens.begin());
}

uint64_t mix(uint64_t h) {  // SplitMix64
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

uint64_t hash_image(const server::RawImagePayload& image, const ImageGridTHW& grid) {
    uint64_t h = 0;
    const auto add = [&](uint64_t v) { h = mix((h ^ v) + 0x9E3779B97F4A7C15ull); };
    add(uint64_t(image.decoded_width) << 32 | image.decoded_height);
    add(uint64_t(grid.w) << 32 | grid.h);
    const auto& px = image.decoded_rgb;
    for (size_t i = 0; i < px.size(); i += 8) {
        uint64_t v = 0;
        std::memcpy(&v, &px[i], std::min<size_t>(8, px.size() - i));
        add(v);
    }
    return h;
}
}  // namespace

bool VkEngine::init(ops::VkIgpuNvfp4& gpu, const std::string& model_dir, uint32_t expert_slots,
                    const VkModel::Memory& memory, std::string& err) {
    if (!model_.init(gpu, model_dir, expert_slots, err, memory)) return false;
    expert_slots_ = expert_slots;
    history_.reserve(max_ctx());
    logits_.resize(S::kVocabSize);
    scratch_.resize(S::kVocabSize);
    return true;
}

bool VkEngine::reset(std::string&) {
    model_.reset();
    history_.clear();
    logits_valid_ = false;
    return true;
}

bool VkEngine::forward(std::span<const int32_t> tokens, bool want_logits, std::string& err) {
    logits_valid_ = false;
    if (history_.size() + tokens.size() > max_ctx()) {
        err = "context length exceeded";
        return false;
    }
    std::vector<int32_t> ids;
    std::vector<float> rows;
    std::span<const RopePos3D> rope;
    if (!places_.empty()) {
        const size_t at = history_.size(), end = at + tokens.size();
        rope = std::span<const RopePos3D>(places_).subspan(at, tokens.size());
        for (const auto& p : pictures_) {
            const size_t from = std::max<size_t>(at, p.start), to = std::min<size_t>(end, size_t(p.start) + p.count);
            if (from >= to) continue;
            const auto* all = embed(p, err);
            if (!all) return false;
            rows.insert(rows.end(), all->begin() + (from - p.start) * S::kHiddenSize, all->begin() + (to - p.start) * S::kHiddenSize);
        }
        if (!rows.empty()) {
            ids.assign(tokens.begin(), tokens.end());
            for (int32_t& id : ids)
                if (id < 0) id = model_.vision().image_token_id;
        }
    }
    if (!model_.forward(ids.empty() ? tokens : ids, std::span(logits_).first(want_logits ? S::kVocabSize : 0), err, rope, rows)) {
        std::string ignored;
        reset(ignored);
        return false;
    }
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    tokens_ += tokens.size();
    logits_valid_ = want_logits;
    return true;
}

// The embeddings of one image. The pointer is valid until the next call.
const std::vector<float>* VkEngine::embed(const Picture& picture, std::string& err) {
    constexpr size_t budget = 64u << 20;
    const auto known = std::ranges::find(embeddings_, picture.hash, &Embedding::hash);
    if (known != embeddings_.end()) {
        std::rotate(known, known + 1, embeddings_.end());
        return &embeddings_.back().rows;
    }
    const auto start = std::chrono::steady_clock::now();
    const RgbImage image{picture.image->decoded_width, picture.image->decoded_height, picture.image->decoded_rgb};
    PreprocessedImage ready;
    Embedding next{picture.hash, {}};
    if (!preprocess_image(image, model_.vision(), ready, err, image_pixels_) || !model_.encode_image(ready, next.rows, err)) return nullptr;
    size_t bytes = next.rows.size() * sizeof(float);
    for (const auto& e : embeddings_) bytes += e.rows.size() * sizeof(float);
    while (!embeddings_.empty() && bytes > budget) {
        bytes -= embeddings_.front().rows.size() * sizeof(float);
        embeddings_.erase(embeddings_.begin());
    }
    embeddings_.push_back(std::move(next));
    std::fprintf(stderr, "[extensa] vision: %ux%u image read as %u tokens in %.2fs\n", image.width, image.height, picture.count,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return &embeddings_.back().rows;
}

// Extend the current sequence, a prefix of `target`, to its first `end` tokens.
bool VkEngine::advance(std::span<const int32_t> target, size_t end, bool want_logits, CancelCheck cancel,
                       bool* cancelled, std::string& err) {
    while (history_.size() < end) {
        if (cancel.is_cancelled()) {
            if (cancelled) *cancelled = true;
            err = "cancelled";
            return false;
        }
        const size_t at = history_.size(), n = std::min<size_t>(VkModel::max_window(), end - at);
        if (!forward(target.subspan(at, n), want_logits && at + n == end, err)) return false;
    }
    return true;
}

// The model drops snapshots when another sequence needs their memory.
void VkEngine::forget_lost_snapshots() {
    for (uint32_t i = 0; i < kSnapshots; ++i) {
        if (snapshots_[i].tokens.empty() || model_.has_snapshot(i)) continue;
        snapshots_[i] = {};
        ++prefix_stats_.evictions;
    }
}

// Keep the current state in the least recently used snapshot.
bool VkEngine::save(bool with_logits, std::string& err) {
    forget_lost_snapshots();
    Snapshot* slot = &snapshots_[0];
    for (auto& s : snapshots_) {
        if (s.tokens == history_) {
            slot = &s;
            break;
        }
        if (s.used < slot->used) slot = &s;
    }
    const bool known = slot->tokens == history_;
    if (!known) {
        prefix_stats_.evictions += !slot->tokens.empty();
        slot->tokens.clear();
        slot->logits.clear();
        slot->used = 0;
        if (!model_.save(uint32_t(slot - snapshots_.data()), err)) return false;
        slot->tokens = history_;
    }
    if (with_logits && logits_valid_) slot->logits = logits_;
    slot->used = ++tick_;
    return true;
}

bool VkEngine::restore(Snapshot& s, std::string& err) {
    logits_valid_ = false;
    if (!model_.restore(uint32_t(&s - snapshots_.data()), err)) {
        std::string ignored;
        reset(ignored);
        return false;
    }
    history_ = s.tokens;
    if (!s.logits.empty()) {
        logits_ = s.logits;
        logits_valid_ = true;
    }
    s.used = ++tick_;
    return true;
}

bool VkEngine::keep_on_disk(const DiskPrefixCacheOptions& options, uint64_t model, uint64_t build, std::string& err) {
    DiskPrefixCacheContext context;
    context.model_fingerprint = mix(model ^ mix(build));
    context.state_bytes = model_.state_bytes();
    context.kv_page_bytes = VkLayers::page_bytes();
    return disk_.open(options, context, err);
}

// Right after save(): what the snapshot holds goes to a file.
bool VkEngine::write_to_disk(std::string& err) {
    if (!disk_.enabled() || history_.size() < disk_.min_persist_tokens() || disk_.touch_if_present(history_)) return true;
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint8_t> state(size_t(model_.state_bytes()));
    if (!model_.read_state(state, err)) return false;
    const std::vector<uint8_t> none;
    DiskCheckpointMeta meta;
    meta.tokens = &history_;
    meta.pos = int32_t(history_.size());
    meta.state_bytes = &state;
    meta.dflash_ring_bytes = &none;
    meta.kv_pages = uint32_t((history_.size() + VkLayers::kPageTokens - 1) / VkLayers::kPageTokens);
    meta.kv_page_bytes = VkLayers::page_bytes();
    bool saved = false;
    const bool ok = disk_.save_streaming(meta, [&](uint32_t page, uint8_t* to, uint64_t bytes, std::string& why) {
        return model_.read_page(page, {to, size_t(bytes)}, why);
    }, err, &saved);
    if (saved) std::fprintf(stderr, "[extensa] system prompt of %zu tokens kept on disk in %.2fs\n", history_.size(),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return ok;
}

// Start the sequence with the longest system prompt that `prompt` begins with.
bool VkEngine::read_from_disk(const std::vector<int32_t>& prompt, std::string& err) {
    const auto start = std::chrono::steady_clock::now();
    std::string ignored;
    reset(ignored);
    DiskCheckpointHeaderInfo info;
    const bool ok = disk_.load_longest_prefix_streaming(prompt, false, [&](const DiskCheckpointHeaderInfo& head, std::string& why) {
        return model_.load_state(head.state_bytes, why);
    }, [&](uint32_t page, const uint8_t* from, uint64_t bytes, std::string& why) {
        return model_.load_page(page, {from, size_t(bytes)}, why);
    }, info, err) && !info.tokens.empty() && model_.finish_load(info.tokens, err);
    if (!ok) {
        reset(ignored);
        return false;
    }
    history_ = std::move(info.tokens);
    std::fprintf(stderr, "[extensa] system prompt of %zu tokens read from disk in %.2fs\n", history_.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return save(false, err);
}

bool VkEngine::prefill_cached(const std::vector<int32_t>& prompt, uint32_t& cached, std::string& err,
                              uint32_t sys_prefix_hint, const std::vector<uint32_t>& hints, CancelCheck cancel,
                              bool* cancelled) {
    cached = 0;
    if (cancelled) *cancelled = false;
    if (prompt.empty() || prompt.size() >= max_ctx()) {
        err = "prompt empty or exceeds context length";
        return false;
    }
    forget_lost_snapshots();
    // The last prompt token must run again unless its logits are known.
    const auto usable = [&](const std::vector<int32_t>& tokens, bool has_logits) {
        return !tokens.empty() && (tokens.size() < prompt.size() || has_logits) && starts_with(prompt, tokens);
    };
    Snapshot* best = nullptr;
    for (auto& s : snapshots_) {
        if (!usable(s.tokens, !s.logits.empty())) continue;
        // Shared by the whole conversation, or where the next question may go on from.
        if (s.tokens.size() == sys_prefix_hint || std::ranges::find(hints, s.tokens.size()) != hints.end()) s.used = ++tick_;
        if (!best || s.tokens.size() > best->tokens.size()) best = &s;
    }
    bool live = usable(history_, logits_valid_);
    if (sys_prefix_hint && disk_.enabled()) {
        const size_t known = std::max(live ? history_.size() : 0, best ? best->tokens.size() : 0);
        std::string why;
        if (known < sys_prefix_hint && disk_.find_longest_prefix_len(prompt) > known) {
            // On failure everything is read again, as without the file.
            if (!read_from_disk(prompt, why)) std::fprintf(stderr, "[extensa] system prompt on disk not used: %s\n", why.c_str());
            if (!healthy()) return err = why, false;
            forget_lost_snapshots();
            best = nullptr;
            live = !history_.empty();
        }
    }
    if (!live || (best && best->tokens.size() > history_.size())) {
        if (best ? !restore(*best, err) : !reset(err)) return false;
    }
    cached = uint32_t(history_.size());
    ++(cached ? prefix_stats_.hits : prefix_stats_.misses);
    prefix_stats_.cached_tokens_total += cached;

    std::vector<uint32_t> bounds(hints);
    bounds.push_back(sys_prefix_hint);
    std::ranges::sort(bounds);
    for (const uint32_t b : bounds) {
        if (b <= history_.size() || b >= prompt.size()) continue;
        if (!advance(prompt, b, false, cancel, cancelled, err) || !save(false, err)) return false;
        std::string why;
        if (b == sys_prefix_hint && !write_to_disk(why)) std::fprintf(stderr, "[extensa] system prompt not kept on disk: %s\n", why.c_str());
        if (!healthy()) return err = why, false;
    }
    return advance(prompt, prompt.size(), true, cancel, cancelled, err) && save(true, err);
}

bool VkEngine::validate_image(server::RawImagePayload& image, std::string& err) {
    if (image.decoded_width && image.decoded_height && image.decoded_rgb.size() == size_t(image.decoded_width) * image.decoded_height * 3) return true;
    RgbImage decoded;
    if (!decode_image_bytes(image.bytes.data(), image.bytes.size(), decoded, err)) return false;
    image.decoded_width = decoded.width;
    image.decoded_height = decoded.height;
    image.decoded_rgb = std::move(decoded.pixels);
    image.bytes = {};
    return true;
}

bool VkEngine::prefill_images(const std::vector<int32_t>& prompt, const std::vector<server::RawImagePayload>& images,
                              std::vector<int32_t>& expanded, uint32_t& cached, std::string& err, uint32_t sys_prefix_hint,
                              CancelCheck cancel, bool* cancelled) {
    const auto& cfg = model_.vision();
    cached = 0;
    if (cancelled) *cancelled = false;
    if (!cfg.has_vision) {
        err = "this model has no vision encoder";
        return false;
    }
    std::vector<ImageGridTHW> grids(images.size());
    const auto expand = [&](uint64_t pixels) {
        const uint32_t side = cfg.patch_size * cfg.spatial_merge_size;
        image_pixels_ = pixels;
        for (size_t i = 0; i < images.size(); ++i) {
            uint32_t h = 0, w = 0;
            if (images[i].decoded_rgb.empty()) {
                err = "image not decoded";
                return false;
            }
            if (!smart_resize(images[i].decoded_height, images[i].decoded_width, side, cfg.min_pixels, pixels, h, w, err)) return false;
            grids[i] = {1, h / cfg.patch_size, w / cfg.patch_size};
        }
        expanded = prompt;
        return expand_image_pads(expanded, grids, cfg, err);
    };
    // The size of an image does not depend on the others, so that it stays the
    // same in the next prompt. Many images may not fit that way.
    if (!expand(model_.max_image_pixels())) return false;
    if (expanded.size() >= max_ctx() &&
        !expand(std::clamp<uint64_t>(uint64_t(max_ctx() / 2) / images.size() * 1024, cfg.min_pixels, model_.max_image_pixels()))) return false;

    struct Scene {  // only while this prompt is read
        VkEngine& e;
        ~Scene() {
            e.pictures_.clear();
            e.places_.clear();
        }
    } scene{*this};
    int32_t delta = 0;
    if (!compute_mrope_positions(expanded, grids, cfg, places_, delta, err)) return false;
    // Every image token becomes a number that depends on the whole image, and
    // the search for a known prefix compares them like any other token.
    std::vector<int32_t> target = expanded;
    uint32_t at = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        while (expanded[at] != cfg.image_token_id) ++at;
        const Picture p{&images[i], hash_image(images[i], grids[i]), at, grids[i].merged_tokens(cfg.spatial_merge_size)};
        for (uint32_t k = 0; k < p.count; ++k) target[at + k] = int32_t(uint32_t(mix(p.hash + k)) | 0x80000000u);
        pictures_.push_back(p);
        at += p.count;
    }
    // Another question about the same images continues from the end of the last one.
    std::vector<uint32_t> hints;
    if (!pictures_.empty()) {
        hints.push_back(at + 1);
        if (sys_prefix_hint > pictures_[0].start) sys_prefix_hint = 0;
    }
    return prefill_cached(target, cached, err, sys_prefix_hint, hints, cancel, cancelled);
}

server::CompactPrefixStatus VkEngine::compact_prefix(const std::vector<int32_t>& base, const std::vector<int32_t>& suffix,
                                                     CancelCheck cancel, bool& dirty, std::string& err) {
    using Status = server::CompactPrefixStatus;
    dirty = false;
    std::vector<int32_t> target(base);
    target.insert(target.end(), suffix.begin(), suffix.end());
    if (base.empty() || suffix.empty() || target.size() >= max_ctx() || !healthy()) return Status::Skipped;
    forget_lost_snapshots();
    Snapshot* from = nullptr;
    for (auto& s : snapshots_) {
        if (s.tokens == target) return Status::Skipped;
        if (s.tokens == base) from = &s;
    }
    if (!from) return Status::Skipped;
    if (cancel.is_cancelled()) return Status::Preempted;
    bool cancelled = false;
    if (restore(*from, err) && advance(target, target.size(), false, cancel, &cancelled, err) && save(false, err))
        return Status::Compacted;
    return cancelled ? Status::Preempted : Status::Error;
}

void VkEngine::count_decode(const VkLayers::CacheStats& before) {
    const auto after = model_.layers().cache_stats();
    decode_lookups_ += after.lookups - before.lookups;
    decode_misses_ += after.misses - before.misses;
}

bool VkEngine::forward_token(int32_t token, bool compute_logits, std::string& err) {
    const auto before = model_.layers().cache_stats();
    if (!forward(std::span(&token, 1), compute_logits, err)) return false;
    count_decode(before);
    return true;
}

bool VkEngine::speculative_step(int32_t token, uint32_t max_new_tokens, const SamplingParams& params,
                                const std::vector<int32_t>& recent, std::vector<int32_t>& out, std::string& err,
                                server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tool_choice) {
    out.clear();
    if ((grammar && grammar->is_active()) || (tool_choice && tool_choice->is_active() && tool_choice->is_constraining()) ||
        max_new_tokens < 2 || history_.size() + 2 > max_ctx()) {
        out.resize(1);
        return forward_token(token, true, err) && sample_next(params, recent, out[0], err, grammar, tool_choice);
    }
    // The caller has to see these tokens before the next one can be chosen.
    const auto last = [&](int32_t t) {
        return t == S::kEosTokenId || t == S::kEotTokenId || (grammar && t == grammar->activate_after_tok()) ||
               (tool_choice && (t == tool_choice->activate_after_tok() ||
                                (tool_choice->disable_parallel() && t == tool_choice->tool_call_close_id())));
    };
    std::vector<int32_t> all;  // `recent` and the tokens of this step, for the penalty
    if (params.repetition_penalty != 1.0f) all = recent;
    const auto before = model_.layers().cache_stats();
    logits_valid_ = false;
    const bool ok = model_.speculate(token, max_new_tokens, params, [&](std::span<const float> logits, uint32_t position) {
        std::ranges::copy(logits, scratch_.begin());
        out.push_back(sample_logits(scratch_, all, params, position));
        if (params.repetition_penalty != 1.0f) all.push_back(out.back());
        return !last(out.back());
    }, out, err);
    if (!ok) {
        std::string ignored;
        reset(ignored);
        return false;
    }
    count_decode(before);
    history_.push_back(token);
    history_.insert(history_.end(), out.begin(), out.end() - 1);
    tokens_ += out.size();
    std::ranges::copy(model_.last_logits(), logits_.begin());
    logits_valid_ = true;
    return true;
}

bool VkEngine::sample_next(const SamplingParams& params, const std::vector<int32_t>& recent, int32_t& out,
                           std::string& err, const server::JsonGrammarRunner* grammar,
                           server::ToolChoiceRunner* tool_choice) {
    if (!logits_valid_) {
        err = "no logits to sample from";
        return false;
    }
    const bool by_grammar = grammar && grammar->is_active();
    const bool by_tool = !by_grammar && tool_choice && tool_choice->is_active() && tool_choice->is_constraining();
    if (by_grammar && grammar->is_complete()) {
        out = S::kEosTokenId;
        return true;
    }
    if (by_tool) {
        const auto forced = tool_choice->forced_draft_tokens(1);
        if (!forced.empty()) {
            out = forced[0];
            ++forced_tokens_;
            tool_choice->add_forced_tokens_emitted(1);
            return true;
        }
    }
    std::ranges::copy(logits_, scratch_.begin());  // the penalty changes them
    if (!by_grammar && !by_tool) {
        out = sample_logits(scratch_, recent, params, model_.position());
        return true;
    }
    out = sample_logits(scratch_, recent, params, model_.position(), [&](int32_t id) {
        return by_grammar ? grammar->is_token_allowed(grammar->state(), id)
                          : tool_choice->is_token_allowed(tool_choice->state(), id);
    });
    if (out < 0) {  // nothing suitable among the best candidates
        out = by_grammar ? grammar->select_best_allowed_full_vocab(scratch_.data(), S::kVocabSize)
                         : tool_choice->select_best_allowed_full_vocab_state(tool_choice->state(), scratch_.data(), S::kVocabSize);
        if (out < 0) out = S::kEosTokenId;
    }
    return true;
}

server::ServeEngineStats VkEngine::stats() const {
    const auto cache = model_.layers().cache_stats();
    server::ServeEngineStats out;
    out.tokens_processed = tokens_;
    out.expert_cache_hits = cache.lookups - cache.misses;
    out.expert_cache_misses = cache.misses;
    out.decode_expert_hits = decode_lookups_ - decode_misses_;
    out.decode_expert_misses = decode_misses_;
    out.grammar_forced_tokens = forced_tokens_;
    const auto& spec = model_.speculation_stats();
    out.spec_rounds = spec.steps;
    out.spec_drafted = spec.guesses;
    out.spec_accepted = spec.tokens - spec.steps;
    return out;
}

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
