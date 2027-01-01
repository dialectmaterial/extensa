#pragma once

#include "extensa/core/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace extensa {

namespace detail {

// OpenAI top_logprobs order: most likely first, ties to the lower id.
inline bool traced_top_better(const std::pair<int32_t, double>& a, const std::pair<int32_t, double>& b) {
    return a.second == b.second ? a.first < b.first : a.second > b.second;
}

// Small fixed k: one pass keeping a sorted list beats sorting the whole candidate set.
inline void traced_keep_top(std::vector<std::pair<int32_t, double>>& out, uint32_t k,
                            std::pair<int32_t, double> cand) {
    if (out.size() == k && !traced_top_better(cand, out.back())) return;
    out.insert(std::upper_bound(out.begin(), out.end(), cand, traced_top_better), cand);
    if (out.size() > k) out.pop_back();
}

}  // namespace detail

// The one traced (logprobs) sampler shared by the serial path and every engine batch path (C=1 and C>1):
// the repetition penalty is applied to `logits` in place first, then one token is drawn and scored from a
// single distribution. Greedy (T <= 0) reports the exact log-softmax of the post-penalty logits; sampling
// reports the tempered, top-k / top-p truncated and renormalised distribution it drew from. `top_out`
// (when set) lists the top_k most likely tokens (ties to the lower id) from that same distribution, so the
// sampled token's entry always equals its logprob. `history` is the generated-token list: the draw uses
// mt19937_64(seed + history.size()), so a request replays identically at any concurrency.
// Returns {-1, 0} when no finite, unblocked logit exists.
inline std::pair<int32_t, double> sample_traced_logprobs(std::vector<float>& logits, const SamplingParams& sp,
                                                        const int32_t* history, size_t history_len,
                                                        int32_t blocked, std::vector<int32_t>& ids,
                                                        std::vector<double>& mass, uint32_t top_k,
                                                        std::vector<std::pair<int32_t, double>>* top_out) {
    if (top_out) top_out->clear();
    const int32_t vocab = static_cast<int32_t>(logits.size());
    if (sp.repetition_penalty != 1.0f) {
        for (size_t h = 0; h < history_len; ++h) {
            const int32_t id = history[h];
            if (id < 0 || id >= vocab) continue;
            float& v = logits[static_cast<size_t>(id)];
            v = v < 0 ? v * sp.repetition_penalty : v / sp.repetition_penalty;
        }
    }
    ids.clear();
    ids.reserve(logits.size());
    for (int32_t i = 0; i < vocab; ++i) {
        if (i != blocked && std::isfinite(logits[static_cast<size_t>(i)])) ids.push_back(i);
    }
    if (ids.empty()) return {-1, 0};
    auto better = [&](int32_t a, int32_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    const int32_t best = *std::min_element(ids.begin(), ids.end(), better);
    const double peak = logits[best];
    const bool want_top = top_out != nullptr && top_k > 0;
    if (sp.temperature <= 0) {
        // Greedy: the model's own (post-penalty) distribution over the allowed tokens.
        double total = 0;
        for (int32_t i : ids) total += std::exp(logits[i] - peak);
        const double log_z = peak + std::log(total);
        if (want_top) {
            top_out->reserve(top_k + 1u);
            for (int32_t i : ids) detail::traced_keep_top(*top_out, top_k, {i, static_cast<double>(logits[i])});
            for (auto& entry : *top_out) entry.second -= log_z;
        }
        return {best, logits[best] - log_z};
    }
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < ids.size()) {
        std::nth_element(ids.begin(), ids.begin() + sp.top_k, ids.end(), better);
        ids.resize(static_cast<size_t>(sp.top_k));
    }
    if (sp.top_p < 1) std::sort(ids.begin(), ids.end(), better);
    auto shifted = [&](int32_t i) { return (logits[i] - peak) / sp.temperature; };
    mass.clear();
    mass.reserve(ids.size());
    double total = 0;
    for (int32_t i : ids) mass.push_back(total += std::exp(shifted(i)));
    size_t kept = ids.size();
    if (sp.top_p < 1) {
        const auto cut = std::lower_bound(mass.begin(), mass.end(), sp.top_p * total);
        total = *cut;
        kept = static_cast<size_t>(cut - mass.begin()) + 1u;
    }
    std::mt19937_64 rng(sp.seed + history_len);
    const double draw = std::min(std::generate_canonical<double, 53>(rng) * total, std::nextafter(total, 0.0));
    const auto id = ids[static_cast<size_t>(std::upper_bound(mass.begin(), mass.end(), draw) - mass.begin())];
    const double log_total = std::log(total);
    if (want_top) {
        top_out->reserve(top_k + 1u);
        for (size_t j = 0; j < kept; ++j) detail::traced_keep_top(*top_out, top_k, {ids[j], shifted(ids[j])});
        for (auto& entry : *top_out) entry.second -= log_total;
    }
    return {id, shifted(id) - log_total};
}

}  // namespace extensa
