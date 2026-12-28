// CPU references for the Qwen4 dense causal attention window.
#include "extensa/core/safetensors.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using S = extensa::models::qwen4_moe::Qwen4A3BShape;
using Vulkan = extensa::ops::VkIgpuNvfp4;
constexpr uint32_t D = S::kQsaHeadDim, Q = S::kQsaQDim, KV = S::kQsaKvDim;
constexpr uint32_t B = Vulkan::kMaxBatch;

void fill_random(std::span<float> x, std::mt19937& rng) {
    for (auto& f : x) f = float(int(rng() % 65537) - 32768) / 32768.0f;
}

bool check_rmsnorm(Vulkan& gpu) {
    std::mt19937 rng(1100);
    constexpr float eps = 2.5e-6f;
    constexpr uint32_t H = S::kHiddenSize;
    std::vector<float> gain(S::kHcStreamDim), x(B * gain.size()), y(x.size());
    fill_random(x, rng);
    fill_random(gain, rng);
    std::fill_n(x.begin(), H, 0.0f);
    for (uint32_t j = H; j < H * 2; ++j) x[j] *= 1e-4f;
    if (!gpu.rmsnorm(x, gain, y, eps) || gpu.rmsnorm(x, gain, y, 0) ||
        gpu.rmsnorm(x, std::span(gain).first(H - 1), y)) return false;
    double peak = 0;
    for (size_t i = 0; i < x.size(); i += H) {
        double sum = 0;
        for (size_t j = i; j < i + H; ++j) sum += double(x[j]) * x[j];
        const double inv = 1.0 / std::sqrt(sum / H + eps);
        for (size_t j = i; j < i + H; ++j) {
            if (!std::isfinite(y[j])) return false;
            peak = std::max(peak, std::abs(y[j] - x[j] * inv * gain[j % gain.size()]));
        }
    }
    std::printf("RMSNorm streams=4 batch=%u max_abs=%g\n", B, peak);
    return peak < 2e-6;
}

void normalize_rotate(const float* src, const float* gain, float* dst, uint32_t pos, float eps, double theta) {
    double sum = 0;
    for (uint32_t d = 0; d < D; ++d) sum += double(src[d]) * src[d];
    const double inv = 1.0 / std::sqrt(sum / D + eps);
    for (uint32_t d = 0; d < D; ++d) dst[d] = float(src[d] * inv * gain[d]);
    for (uint32_t j = 0; j < 32; ++j) {
        const double angle = pos * std::pow(theta, -double(j) / 32);
        const double a = dst[j], b = dst[j + 32];
        dst[j] = float(a * std::cos(angle) - b * std::sin(angle));
        dst[j + 32] = float(a * std::sin(angle) + b * std::cos(angle));
    }
}

void round_kv(float* row) {
    for (uint32_t j = 0; j < D; j += 64) {
        float peak = 0;
        for (uint32_t d = j; d < j + 64; ++d) peak = std::max(peak, std::abs(row[d]));
        if (peak <= 1e-30f) {
            std::fill_n(row + j, 64, 0.0f);
            continue;
        }
        const uint16_t bits = extensa::ops::detail::f32_to_f16_scalar_rn(peak / 127.0f);
        const int e = bits >> 10;
        const float sc = std::ldexp(float((bits & 1023) + (e ? 1024 : 0)), std::max(e, 1) - 25);
        for (uint32_t d = j; d < j + 64; ++d)
            row[d] = sc * std::nearbyint(row[d] * (127.0f / peak));
    }
}

// Two-pass FP64 softmax over a dequantized CPU cache, independent of the
// GPU's online recurrence and packed INT8 addressing.
bool check_attention_output(const Vulkan::QsaBatch& in, std::span<const float> y, uint32_t zero_prefix = 0) {
    const size_t count = y.size() / Q;
    std::vector<float> keys(count * KV), values(in.value.begin(), in.value.end());
    std::vector<double> scores(count);
    double error = 0, norm = 0, peak = 0;
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t h = 0; h < 2; ++h) {
            const size_t base = t * KV + h * D;
            normalize_rotate(in.key.data() + base, in.k_gain.data(), keys.data() + base,
                             zero_prefix + t, in.eps, in.theta);
            round_kv(keys.data() + base);
            round_kv(values.data() + base);
        }
        for (uint32_t h = 0; h < 16; ++h) {
            const float* qg = in.query_gate.data() + (t * 16 + h) * 2 * D;
            std::array<float, D> q;
            normalize_rotate(qg, in.q_gain.data(), q.data(), zero_prefix + t, in.eps, in.theta);
            for (uint32_t p = 0; p <= t; ++p) {
                const float* k = keys.data() + p * KV + (h / 8) * D;
                double score = 0;
                for (uint32_t d = 0; d < D; ++d) score += double(q[d]) * k[d];
                scores[p] = score / std::sqrt(double(D));
            }
            double max_score = *std::max_element(scores.begin(), scores.begin() + t + 1);
            if (zero_prefix) max_score = std::max(max_score, 0.0);
            // Earlier zero keys contribute a score of zero. Their values sum to zero.
            double denom = zero_prefix ? zero_prefix * std::exp(-max_score) : 0;
            for (uint32_t p = 0; p <= t; ++p) denom += (scores[p] = std::exp(scores[p] - max_score));
            for (uint32_t d = 0; d < D; ++d) {
                double value = 0;
                for (uint32_t p = 0; p <= t; ++p)
                    value += scores[p] * values[p * KV + (h / 8) * D + d];
                const double ref = value / denom / (1.0 + std::exp(-double(qg[D + d])));
                const double diff = y[t * Q + h * D + d] - ref;
                error += diff * diff;
                norm += ref * ref;
                peak = std::max(peak, std::abs(diff));
            }
        }
    }
    const double relative = norm == 0 ? std::sqrt(error) : std::sqrt(error / norm);
    std::printf("QSA INT8 pos=%u tokens=%zu outputs=%zu relative_L2=%g max_abs=%g\n",
                zero_prefix, count, y.size(), relative, peak);
    return relative < 5e-4 && peak < 0.005;
}

bool check_windows(Vulkan& gpu) {
    constexpr uint32_t n = B + 5;
    std::mt19937 rng(2027);
    std::vector<float> q(n * 2 * Q), k(n * KV), v(n * KV), qg(D), kg(D), y(n * Q), single(n * Q);
    for (auto* values : {&q, &k, &v, &qg, &kg}) fill_random(*values, rng);
    for (auto* gain : {&qg, &kg}) for (auto& f : *gain) f += 1;
    std::fill_n(k.begin(), D, 0.0f);
    std::fill_n(v.begin() + 64, 64, 0.0f);
    q[D] = -100;
    q[D + 1] = 100;
    auto window = [&](size_t first, size_t count) {
        return Vulkan::QsaBatch{std::span(q).subspan(first * 2 * Q, count * 2 * Q),
                                std::span(k).subspan(first * KV, count * KV),
                                std::span(v).subspan(first * KV, count * KV), qg, kg};
    };
    auto first = std::span(single).first(Q);
    if (gpu.qsa_decode(0, 1, window(0, 1), first) || gpu.qsa_decode(10, 0, window(0, 1), first) ||
        gpu.qsa_decode(0, 0, window(0, B + 1), std::span(y).first((B + 1) * Q)) ||
        gpu.qsa_decode(0, 0, window(0, 1), first.subspan(1))) return false;
    if (!gpu.qsa_decode(0, 0, window(0, B), std::span(y).first(B * Q))) return false;
    // Interleave layer 9 with a different token to detect cache aliasing.
    if (!gpu.qsa_decode(9, 0, window(4, 1), first) ||
        !gpu.qsa_decode(0, B, window(B, n - B), std::span(y).subspan(B * Q)) ||
        !check_attention_output(window(0, n), y)) return false;
    for (uint32_t t = 0; t < n; ++t)
        if (!gpu.qsa_decode(9, t, window(t, 1), std::span(single).subspan(t * Q, Q))) return false;
    if (single != y) return false;

    // Replace a suffix, reject a gap, then append with the new prefix.
    std::copy_n(v.data() + KV * 8, KV, v.data() + KV * 2);
    if (!gpu.qsa_decode(0, 2, window(2, 1), std::span(y).subspan(2 * Q, Q)) ||
        gpu.qsa_decode(0, 4, window(4, 1), first) ||
        !gpu.qsa_decode(0, 3, window(3, 3), std::span(y).subspan(3 * Q, 3 * Q)) ||
        !check_attention_output(window(0, 6), std::span(y).first(6 * Q))) return false;
    std::puts("QSA causal windows, separate layers and rewind PASS");
    return true;
}

bool check_capacity(Vulkan& gpu) {
    // Zero queries give uniform softmax. Alternating V with an exactly
    // representable scale makes each causal prefix analytically testable.
    std::vector<float> q(B * 2 * Q), k(B * KV), v(B * KV), gain(D, 1), y(B * Q);
    constexpr float amplitude = 127.0f / 128;
    for (uint32_t t = 0; t < B; ++t)
        std::fill_n(v.data() + t * KV, KV, t % 2 ? -amplitude : amplitude);
    const Vulkan::QsaBatch in{q, k, v, gain, gain};
    for (uint32_t pos = 0; pos < S::kIdxBudget; pos += B) {
        if (!gpu.qsa_decode(9, pos, in, y)) return false;
        for (uint32_t t = 0; t < B; ++t) {
            const float ref = t % 2 ? 0 : 0.5f * amplitude / (pos + t + 1);
            for (uint32_t d = 0; d < Q; ++d)
                if (!std::isfinite(y[t * Q + d]) || std::abs(y[t * Q + d] - ref) > 1e-6f) return false;
        }
    }
    // Replace the final window with nonzero keys and queries to exercise
    // RoPE near position 2047 with a known, balanced prefix.
    std::mt19937 rng(2048);
    fill_random(q, rng);
    fill_random(k, rng);
    fill_random(v, rng);
    if (gpu.qsa_decode(9, S::kIdxBudget - B + 1, in, y) ||
        !gpu.qsa_decode(9, S::kIdxBudget - B, in, y) ||
        !check_attention_output(in, y, S::kIdxBudget - B) ||
        !gpu.qsa_decode(9, 0, in, y) || !check_attention_output(in, y)) return false;
    std::printf("QSA cache %u tokens, overflow rejection and reset PASS\n", S::kIdxBudget);
    return true;
}

bool check_layer(Vulkan& gpu, const char* dir) {
    constexpr uint32_t batch = 4, H = S::kHiddenSize;
    std::mt19937 rng(7800);
    extensa::SafeTensorsArchive archive;
    std::string err;
    if (dir && !archive.open(dir, err)) {
        std::fprintf(stderr, "Attention weights: %s\n", err.c_str());
        return false;
    }
    const std::string prefix = "model.language_model.layers.3.self_attn.";
    auto projection = [&](const char* name, uint32_t rows, uint32_t cols,
                          std::span<const float> input, std::span<float> output) {
        return test_vulkan_projection(gpu, dir ? &archive : nullptr, prefix, name, rng, rows, cols, input, output);
    };
    auto load_gain = [&](const char* name, std::vector<float>& gain) {
        if (!dir) return true;
        const auto* t = archive.find(prefix + name);
        if (!t || t->shape != std::vector<int64_t>{D}) return false;
        if (t->dtype == extensa::DType::BF16) {
            std::array<uint16_t, D> bits;
            if (t->nbytes != sizeof(bits) || !archive.read_tensor(*t, bits.data(), err)) return false;
            for (uint32_t i = 0; i < D; ++i) gain[i] = std::bit_cast<float>(uint32_t(bits[i]) << 16);
        } else if (t->dtype != extensa::DType::F32 || t->nbytes != D * sizeof(float) ||
                   !archive.read_tensor(*t, gain.data(), err)) return false;
        for (auto& g : gain) g += 1.0f;
        return true;
    };
    std::vector<float> x(batch * H), q(batch * 2 * Q), k(batch * KV), v(batch * KV);
    std::vector<float> qg(D, 1), kg(D, 1), attn(batch * Q), out(batch * H);
    if (!load_gain("q_norm.weight", qg) || !load_gain("k_norm.weight", kg)) {
        std::fprintf(stderr, "Missing or invalid attention normalization weights in layer 3 %s\n", err.c_str());
        return false;
    }
    fill_random(x, rng);
    const Vulkan::QsaBatch in{q, k, v, qg, kg};
    if (!projection("q_proj.weight", 2 * Q, H, x, q) ||
        !projection("k_proj.weight", KV, H, x, k) ||
        !projection("v_proj.weight", KV, H, x, v) ||
        !gpu.qsa_decode(0, 0, in, attn) || !check_attention_output(in, attn) ||
        !projection("o_proj.weight", H, Q, attn, out)) return false;
    std::printf("Layer 3 Q6 Q/K/V -> INT8 attention -> Q6 output (%s) PASS\n", dir ? "safetensors" : "synthetic");
    return true;
}
}  // namespace

bool test_vulkan_attention(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir) {
    return check_rmsnorm(gpu) && check_windows(gpu) && check_capacity(gpu) && check_layer(gpu, model_dir);
}
