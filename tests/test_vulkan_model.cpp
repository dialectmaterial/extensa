// Whole-model check on real text: next-token loss, expert cache behaviour and speed.
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/vk_model.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {
using S = extensa::models::qwen4_moe::Qwen4A3BShape;
using Model = extensa::models::qwen4_moe::VkModel;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

struct Score {
    double loss{0};
    uint32_t count{0}, top1{0};
    void add(std::span<const float> logits, int32_t next) {
        const float top = *std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (const float v : logits) sum += std::exp(double(v - top));
        loss += std::log(sum) - double(logits[size_t(next)] - top);
        top1 += logits[size_t(next)] == top;
        ++count;
    }
};
}  // namespace

bool test_vulkan_sampling() {
    using extensa::models::qwen4_moe::sample_logits;
    const std::vector<float> base{1.0f, 3.0f, -1.0f, 2.0f, 3.0f};
    const auto draw = [&](extensa::SamplingParams p, std::vector<int32_t> recent = {}, uint32_t pos = 0) {
        auto logits = base;
        return sample_logits(logits, recent, p, pos);
    };
    extensa::SamplingParams greedy, one, nucleus, hot;
    one.temperature = nucleus.temperature = hot.temperature = 1;
    one.top_k = 1;
    nucleus.top_p = 0.7f;  // tokens 1 and 4 hold 80% of the mass
    hot.top_k = 0;
    hot.top_p = 1;
    auto penalized = greedy;
    penalized.repetition_penalty = 2;
    const auto limited = [&](extensa::SamplingParams p, int32_t only) {
        auto logits = base;
        return sample_logits(logits, {}, p, 0, [only](int32_t id) { return id == only; });
    };
    bool ok = limited(greedy, 3) == 3 && limited(hot, 0) == 0 && limited(greedy, 9) == -1 && draw(greedy) == 1 && draw(one) == 1 && draw(penalized, {1}) == 4 && draw(penalized, {1, 4}) == 3 &&
              draw(penalized, {1, 4, 3, 3, 3}) == 1;
    constexpr uint32_t draws = 40000;
    std::vector<uint32_t> seen(base.size());
    for (uint32_t i = 0; i < draws; ++i) {
        const int32_t n = draw(nucleus, {}, i), h = draw(hot, {}, i);
        ok = ok && (n == 1 || n == 4) && h == draw(hot, {}, i);
        ++seen[size_t(h)];
    }
    double total = 0;
    for (const float v : base) total += std::exp(double(v));
    for (size_t i = 0; i < base.size(); ++i)
        ok = ok && std::abs(double(seen[i]) / draws - std::exp(double(base[i])) / total) < 0.012;  // about 5 sigma
    if (ok) std::puts("Sampling: greedy, top-k, top-p, penalty and distribution PASS");
    return ok;
}

bool test_vulkan_model(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, const char* token_file, uint32_t slots,
                       uint32_t generate) {
    std::string err;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return false;
    };
    std::vector<int32_t> tokens;
    std::ifstream file(token_file);
    for (int32_t t; file >> t;) tokens.push_back(t);
    constexpr uint32_t most = extensa::models::qwen4_moe::VkLayers::kMaxContext;
    if (tokens.size() < 2 || tokens.size() + generate > most) return fail("Expected 2 to 262144 token IDs");
    const uint32_t context = std::max(S::kIdxBudget, uint32_t(tokens.size() + generate + 3) / 4 * 4);

    Model model;
    auto start = Clock::now();
    if (!model.init(gpu, model_dir, slots, err, {context, 2, 2})) return fail("Model init failed");
    std::printf("Loaded in %.1f s, VRAM %.0f MiB with %u expert slots\n", seconds(start),
                double(model.layers().vram_bytes()) / (1 << 20), slots);
    constexpr uint32_t scored = 256;  // tokens per window when every row of logits is needed
    std::vector<float> logits(size_t(scored) * S::kVocabSize), last_row;

    auto run = [&](uint32_t window, size_t count) {
        model.reset();
        Score total, part;
        auto last = model.layers().cache_stats();
        double part_time = 0;
        for (size_t pos = 0; pos < count;) {
            const size_t n = std::min<size_t>(window, count - pos);
            const auto out = std::span(logits).first(n * S::kVocabSize);
            const auto begin = Clock::now();
            if (!model.forward(std::span<const int32_t>(tokens).subspan(pos, n), out, err)) return fail("Forward failed");
            part_time += seconds(begin);
            for (size_t t = 0; t < n && pos + t + 1 < tokens.size(); ++t) {
                part.add(out.subspan(t * S::kVocabSize, S::kVocabSize), tokens[pos + t + 1]);
                total.add(out.subspan(t * S::kVocabSize, S::kVocabSize), tokens[pos + t + 1]);
            }
            pos += n;
            if (pos == tokens.size()) last_row.assign(out.end() - S::kVocabSize, out.end());
            if (pos % 256 == 0 || pos == count) {
                const auto now = model.layers().cache_stats();
                const uint64_t lookups = now.lookups - last.lookups, misses = now.misses - last.misses;
                const uint32_t done = std::max(part.count, 1u);
                std::printf("  to %4zu: loss %.3f top1 %.1f%% | %.1f ms/token | VRAM hits %.1f%%, %.1f misses/token, "
                            "%.2f ms reading per miss\n", pos, part.loss / done, 100.0 * part.top1 / done,
                            1e3 * part_time / done, 100.0 * double(lookups - misses) / double(lookups),
                            double(misses) / done, misses ? (now.load_ms - last.load_ms) / double(misses) : 0.0);
                last = now;
                part = {};
                part_time = 0;
            }
        }
        std::printf("window=%u tokens=%zu loss %.4f perplexity %.2f top1 %.1f%%\n", window, count,
                    total.loss / total.count, std::exp(total.loss / total.count), 100.0 * total.top1 / total.count);
        return std::isfinite(total.loss);
    };
    if (!run(scored, tokens.size()) || !run(1, std::min<size_t>(tokens.size(), 256))) return false;

    const std::span<const int32_t> all(tokens);
    const auto feed = [&](std::span<const int32_t> part, std::span<float> out = {}) {
        for (size_t pos = 0; pos < part.size(); pos += Model::max_window()) {
            const size_t n = std::min<size_t>(Model::max_window(), part.size() - pos);
            if (!model.forward(part.subspan(pos, n), pos + n == part.size() ? out : std::span<float>{}, err)) return false;
        }
        return true;
    };
    const auto one = std::span(logits).first(S::kVocabSize);
    model.reset();
    start = Clock::now();
    if (!feed(all, one)) return fail("Longest windows failed");
    const double speed = double(tokens.size()) / seconds(start);
    double worst = 0;
    for (size_t i = 0; i < one.size(); ++i) worst = std::max(worst, std::abs(double(one[i]) - last_row[i]));
    std::printf("window=%u: %.1f tokens/s, last logits differ by %.3g from window=%u\n", Model::max_window(), speed, worst, scored);
    if (!(worst < 0.01)) return fail("The window size changes the result");

    // Bring back a saved state after unrelated text and compare the next logits.
    if (const size_t half = tokens.size() / 2, n = std::min<size_t>(scored, tokens.size() - half); half >= 32) {
        std::vector<float> want(n * S::kVocabSize), got(want.size());
        model.reset();
        std::string unused;
        const bool rejected = !model.save(0, unused) && !model.restore(0, unused) && !model.save(2, unused);
        if (!feed(all.first(half)) || !model.save(0, err) || !model.forward(all.subspan(half, n), want, err)) return fail("Snapshot failed");
        model.reset();
        start = Clock::now();
        if (!feed(all.last(half / 2)) || !model.save(1, err) || !model.restore(0, err)) return fail("Restore failed");
        const bool position = model.position() == half;
        if (!model.forward(all.subspan(half, n), got, err)) return fail("Forward after restore failed");
        if (!rejected || !position || got != want) return fail("Restored state differs");
        // Snapshot 1 now extends snapshot 0 in the same bank. Leaving from
        // snapshot 0 again must not disturb it.
        if (!model.save(1, err) || !model.forward(all.first(n), want, err) || !model.restore(0, err) ||
            !model.forward(all.first(n), {}, err) || !feed(all.first(half / 2)) || !model.has_snapshot(1) ||
            !model.restore(1, err) || !model.forward(all.first(n), got, err)) return fail("Branching failed");
        if (got != want) return fail("Another branch changed a snapshot");
        // A fresh sequence recycles the bank of snapshot 0 only.
        model.reset();
        if (!model.forward(all.first(n), {}, err) || model.has_snapshot(0) || !model.has_snapshot(1) ||
            model.restore(0, unused) || !model.restore(1, err) || !model.forward(all.first(n), got, err) || got != want)
            return fail("Recycling a bank failed");
        start = Clock::now();
        for (uint32_t i = 0; i < 20; ++i)
            if (!model.save(1, err) || !model.restore(1, err)) return fail("Snapshot copy failed");
        std::printf("Snapshot at %zu tokens: bit-exact PASS, %.2f ms per copy of %.1f MiB\n", half, 1e3 * seconds(start) / 40,
                    double(extensa::models::qwen4_moe::VkLayers::snapshot_bytes()) / (1 << 20));

        // The way through host memory, as for a file. In between, another
        // sequence uses both banks.
        using Layers = extensa::models::qwen4_moe::VkLayers;
        std::vector<uint8_t> state(model.state_bytes()), again(state.size());
        std::vector<std::vector<uint8_t>> pages((half + Layers::kPageTokens - 1) / Layers::kPageTokens, std::vector<uint8_t>(Layers::page_bytes()));
        model.reset();
        if (model.read_state(state, unused) || !feed(all.first(half)) || !model.save(0, err) || !model.read_state(state, err)) return fail("Reading the state failed");
        for (uint32_t i = 0; i < pages.size(); ++i)
            if (!model.read_page(i, pages[i], err)) return fail("Reading a page failed");
        if (model.read_page(uint32_t(pages.size()), pages[0], unused) || model.read_state(std::span(state).first(8), unused)) return fail("Read out of bounds");
        if (!model.forward(all.subspan(half, n), want, err)) return fail("Forward failed");
        model.reset();
        if (!feed(all.last(half)) || !model.save(1, err)) return fail("Other sequence failed");
        model.reset();
        if (!feed(all.last(half / 2)) || !model.save(0, err)) return fail("Other sequence failed");
        if (model.load_state(std::span(state).first(8), unused) || !model.load_state(state, err)) return fail("Loading the state failed");
        for (uint32_t i = 0; i < pages.size(); ++i)
            if (!model.load_page(i, pages[i], err)) return fail("Loading a page failed");
        if (!model.finish_load(all.first(half), err) || model.position() != half || !model.save(0, err) || !model.read_state(again, err) ||
            !model.forward(all.subspan(half, n), got, err)) return fail("Continuing a loaded state failed");
        if (again != state || got != want) return fail("The loaded state differs");
        std::printf("State through host memory: bit-exact PASS, %.1f MiB and %zu pages of %.1f MiB\n", double(state.size()) / (1 << 20),
                    pages.size(), double(Layers::page_bytes()) / (1 << 20));
    }

    // The profile file. A used cache refuses a valid profile with an error, and
    // an unreadable one is skipped without any.
    {
        namespace fs = std::filesystem;
        const fs::path path = fs::temp_directory_path() / ("extensa-vk-profile-" + std::to_string(std::random_device{}()));
        std::string first, second;
        const bool missing = !model.load_expert_profile(path, first) && first.empty();
        const bool saved = model.save_expert_profile(path, err) && model.save_expert_profile(path, err);
        const bool valid = !model.load_expert_profile(path, first) && !first.empty();
        std::error_code ec;
        fs::resize_file(path, 1000, ec);
        const bool torn = !ec && !model.load_expert_profile(path, second) && second.empty();
        fs::remove(path, ec);
        if (!missing || !saved || !valid || !torn) return fail("Expert profile file failed");
        std::printf("Expert profile file PASS\n");
    }

    if (generate) {
        model.reset();
        if (!feed(all, one)) return fail("Prompt failed");
        std::printf("generated:");
        start = Clock::now();
        uint32_t made = 0;
        for (; made < generate; ++made) {
            const int32_t next = int32_t(std::max_element(one.begin(), one.end()) - one.begin());
            std::printf(" %d", next);
            if (next == S::kEotTokenId || next == S::kEosTokenId) break;
            if (!model.forward(std::span(&next, 1), one, err)) return fail("Generation failed");
        }
        std::printf("\ngeneration: %.1f ms/token\n", 1e3 * seconds(start) / std::max(made, 1u));
    }
    return true;
}

// Writes the FP32 logits of every token, to compare two runs of the same text.
// `lora_dir` is an adapter of lm_head to add to the model, or null.
bool dump_vulkan_logits(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, const char* token_file, uint32_t slots,
                        const char* out_file, const char* lora_dir) {
    std::string err;
    std::vector<int32_t> tokens;
    std::ifstream file(token_file);
    for (int32_t t; file >> t;) tokens.push_back(t);
    constexpr uint32_t window = 128;
    Model model;
    std::ofstream out(out_file, std::ios::binary);
    std::vector<float> logits(size_t(window) * S::kVocabSize);
    if (tokens.empty() || !out || !model.init(gpu, model_dir, slots, err, {std::max(S::kIdxBudget, uint32_t(tokens.size() + 3) / 4 * 4), 2, 2, 0, {}, lora_dir ? lora_dir : ""})) {
        std::fprintf(stderr, "Cannot start: %s\n", err.c_str());
        return false;
    }
    std::printf("VRAM %.0f MiB with %u expert slots\n", double(model.layers().vram_bytes()) / (1 << 20), slots);
    for (size_t pos = 0; pos < tokens.size(); pos += window) {
        const size_t n = std::min<size_t>(window, tokens.size() - pos);
        const auto rows = std::span(logits).first(n * S::kVocabSize);
        if (!model.forward(std::span<const int32_t>(tokens).subspan(pos, n), rows, err)) {
            std::fprintf(stderr, "Forward failed: %s\n", err.c_str());
            return false;
        }
        out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size_bytes()));
    }
    return bool(out);
}

// Speculative steps must give exactly the tokens and logits of single steps,
// whatever the drafter proposes, also around snapshots.
bool test_vulkan_draft(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, const char* drafter_dir, const char* token_file,
                       uint32_t slots, uint32_t generate) {
    std::string err, unused;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return false;
    };
    std::vector<int32_t> tokens;
    std::ifstream file(token_file);
    for (int32_t t; file >> t;) tokens.push_back(t);
    if (tokens.empty() || generate < 32) return fail("Expected token IDs and at least 32 tokens to generate");
    const uint32_t context = std::max(S::kIdxBudget, uint32_t(tokens.size() + generate + 3) / 4 * 4);
    Model model;
    if (!model.init(gpu, model_dir, slots, err, {context, 2, 2, 0, drafter_dir})) return fail("Model init failed");

    std::vector<float> logits(S::kVocabSize), scratch;
    const auto pick = [&](std::span<const float> row, const extensa::SamplingParams& params, uint32_t position) {
        scratch.assign(row.begin(), row.end());
        return extensa::models::qwen4_moe::sample_logits(scratch, {}, params, position);
    };
    const auto prompt = [&] {
        model.reset();
        for (size_t pos = 0; pos < tokens.size(); pos += Model::max_window()) {
            const size_t n = std::min<size_t>(Model::max_window(), tokens.size() - pos);
            const bool end = pos + n == tokens.size();
            if (!model.forward(std::span<const int32_t>(tokens).subspan(pos, n), std::span(logits).first(end ? S::kVocabSize : 0), err)) return false;
        }
        return true;
    };
    std::array<Model::Guess, 3> guesses;
    std::array<int32_t, 1> token{tokens[0]};
    if (model.try_tokens(token, logits, unused) || model.keep(1, unused) || model.draft(tokens[0], {}, guesses, unused))
        return fail("Speculation started without a sequence");

    for (const float temperature : {0.0f, 0.8f}) {
        extensa::SamplingParams params;
        params.temperature = temperature;
        params.seed = 11;
        std::vector<int32_t> want, got, step;
        std::vector<std::vector<float>> rows;
        if (!prompt()) return fail("Prompt failed");
        auto start = Clock::now();
        for (want.push_back(pick(logits, params, model.position())); want.size() <= generate;) {
            if (!model.forward(std::span(&want.back(), 1), logits, err)) return fail("Generation failed");
            rows.push_back(logits);
            want.push_back(pick(logits, params, model.position()));
        }
        const double plain = seconds(start);

        if (!prompt()) return fail("Prompt failed");
        const auto before = model.speculation_stats();
        start = Clock::now();
        bool same = true, saved = false;
        for (got.push_back(pick(logits, params, model.position())); got.size() <= generate;) {
            size_t row = got.size() - 1;
            const bool ok = model.speculate(got.back(), uint32_t(generate + 1 - got.size()), params, [&](std::span<const float> l, uint32_t position) {
                same = same && row < rows.size() && std::ranges::equal(l, rows[row++]);
                step.push_back(pick(l, params, position));
                return true;
            }, step, err);
            if (!ok) return fail("Speculation failed");
            got.insert(got.end(), step.begin(), step.end());
            same = same && std::ranges::equal(model.last_logits(), rows[got.size() - 2]) && model.position() == tokens.size() + got.size() - 1;
            if (!saved && got.size() > generate / 2) {  // leave the sequence and come back in the middle
                saved = true;
                if (!model.save(0, err) || !model.forward(std::span<const int32_t>(tokens).first(1), {}, err) || !model.restore(0, err))
                    return fail("Snapshot failed");
            }
        }
        const auto after = model.speculation_stats();
        const double mean = double(after.tokens - before.tokens) / double(after.steps - before.steps);
        std::printf("temperature %.1f: %u tokens, %.2f per step, %.1f ms/token instead of %.1f\n", temperature, generate, mean,
                    1e3 * seconds(start) / generate, 1e3 * plain / generate);
        if (!same || got != want) return fail("Speculation changes the result");
        if (mean < 1.3) return fail("The drafter is of no use");
    }

    // Keep less than what was tried, then continue one token at a time.
    std::vector<float> many(size_t(Model::kMaxTry) * S::kVocabSize), one(S::kVocabSize), kept(S::kVocabSize);
    std::array<int32_t, Model::kMaxTry> window;
    for (uint32_t i = 0; i < window.size(); ++i) window[i] = tokens[i % tokens.size()];
    if (!prompt() || !model.save(1, err)) return fail("Prompt failed");
    for (uint32_t keep = 1; keep <= Model::kMaxTry; ++keep) {
        if (!model.restore(1, err) || !model.try_tokens(window, many, err) || !model.keep(keep, err)) return fail("Keeping failed");
        if (model.keep(1, unused)) return fail("Kept the same window twice");
        if (!model.forward(token, kept, err)) return fail("Forward failed");
        if (!model.restore(1, err)) return fail("Restore failed");
        for (uint32_t i = 0; i < keep; ++i) {
            if (!model.forward(std::span(&window[i], 1), one, err)) return fail("Forward failed");
            if (!std::equal(one.begin(), one.end(), many.begin() + ptrdiff_t(i * one.size()))) return fail("A tried token differs");
        }
        if (!model.forward(token, one, err) || one != kept) return fail("The kept state differs");
    }
    std::puts("Speculation: bit-exact PASS");
    return true;
}
