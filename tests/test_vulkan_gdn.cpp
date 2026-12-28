// Independent scalar reference for Qwen4 Gated DeltaNet decode.
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {
using S = extensa::models::qwen4_moe::Qwen4A3BShape;
using Vulkan = extensa::ops::VkIgpuNvfp4;
constexpr uint32_t C = S::kGdnQkvDim, V = S::kGdnValDim, D = S::kGdnHeadDim;
constexpr uint32_t A = S::kGdnValHeads, K = S::kGdnKeyHeads * D;

void randomize(std::span<float> x, std::mt19937& rng) {
    for (auto& f : x) f = float(int(rng() % 65537) - 32768) / 32768.0f;
}

struct Inputs {
    std::vector<float> qkv, z, alpha, beta, conv, bias, neg, gamma;
    Inputs(uint32_t n, std::mt19937& rng)
        : qkv(n * C), z(n * V), alpha(n * A), beta(n * A),
          conv(C * 4), bias(A), neg(A), gamma(D) {
        for (auto* values : {&qkv, &z, &alpha, &beta, &conv, &bias, &neg, &gamma})
            randomize(*values, rng);
        for (auto& v : gamma) v = 1 + v * 0.25f;
        for (auto& v : neg) v = -std::exp(v);
    }

    Vulkan::GdnBatch window(uint32_t t, uint32_t n) const {
        return {std::span(qkv).subspan(t * C, n * C), std::span(z).subspan(t * V, n * V),
                std::span(alpha).subspan(t * A, n * A), std::span(beta).subspan(t * A, n * A),
                conv, bias, neg, gamma};
    }
};

double round_half(double f) {
    const auto bits = extensa::ops::detail::f32_to_f16_scalar_rn(float(f));
    const int e = (bits >> 10) & 31;
    const double mag = std::ldexp(double((bits & 1023) + (e ? 1024 : 0)), std::max(e, 1) - 25);
    return bits & 0x8000 ? -mag : mag;
}

bool compare(const Vulkan::GdnBatch& in, std::span<const float> output, uint32_t window) {
    std::vector<double> state(V * D), x(C), y(D);
    const auto dot = [](const double* a, const double* b) {
        return std::inner_product(a, a + D, b, 0.0);
    };
    double worst = 0;
    const auto count = uint32_t(output.size() / V);
    for (uint32_t t = 0; t < count; ++t) {
        if (t && t % window == 0) {
            for (auto& value : state) value = round_half(value);
        }
        // Direct causal convolution over the original sequence, across commits.
        for (uint32_t c = 0; c < C; ++c) {
            double sum = 0;
            for (uint32_t j = 0; j < 4 && j <= t; ++j)
                sum += double(in.qkv[(t - j) * C + c]) * in.conv[c * 4 + 3 - j];
            x[c] = sum / (1 + std::exp(-sum));
        }
        for (uint32_t c = 0; c < 2 * K; c += D) {
            const double norm = std::sqrt(dot(&x[c], &x[c]) + in.eps);
            for (uint32_t d = 0; d < D; ++d) x[c + d] /= norm;
        }
        double error = 0, power = 0;
        for (uint32_t h = 0; h < A; ++h) {
            const double* q = x.data() + (h / 2) * D;
            const double* k = q + K;
            const double a = double(in.alpha[t * A + h]) + in.dt_bias[h];
            const double decay = std::exp(in.a_negexp[h] * (a > 20 ? a : std::log1p(std::exp(a))));
            const double beta = 1 / (1 + std::exp(-double(in.beta[t * A + h])));
            for (uint32_t d = 0; d < D; ++d) {
                double* row = state.data() + (h * D + d) * D;
                const double delta = (x[2 * K + h * D + d] - decay * dot(row, k)) * beta;
                for (uint32_t j = 0; j < D; ++j) row[j] = row[j] * decay + k[j] * delta;
                y[d] = dot(row, q) / std::sqrt(double(D));
            }
            const double rms = std::sqrt(dot(y.data(), y.data()) / D + in.eps);
            for (uint32_t d = 0; d < D; ++d) {
                const uint32_t i = t * V + h * D + d;
                const double ref = y[d] * in.gamma[d] / (rms * (1 + std::exp(-double(in.z[i]))));
                if (!std::isfinite(output[i]) || !std::isfinite(ref)) return false;
                const double diff = ref - output[i];
                error += diff * diff;
                power += ref * ref;
            }
        }
        const double rel = std::sqrt(error / std::max(power, 1e-20));
        worst = std::max(worst, rel);
        if (rel > (t < window ? 2e-5 : 3e-4)) {
            std::fprintf(stderr, "GDN token %u window %u relative L2 %.8g FAILED\n", t, window, rel);
            return false;
        }
    }
    std::printf("GDN tokens=%u window=%u max_token_relative_L2=%.8g PASS\n", count, window, worst);
    return true;
}

bool check_windows(Vulkan& gpu) {
    constexpr uint32_t B = Vulkan::kMaxBatch, N = B + 5, last = S::kNumGdnLayers - 1;
    std::mt19937 rng(7800);
    Inputs inputs(N, rng);
    inputs.alpha[A] = 100;
    inputs.alpha[A + 1] = -100;
    std::vector<float> batch(N * V), single(N * V), preview((N - B) * V), replay(B * V);
    const auto first = inputs.window(0, B), tail = inputs.window(B, N - B);
    auto invalid = first;
    invalid.conv = invalid.conv.subspan(1);
    if (gpu.gdn_decode(last + 1, 0, first, replay) || gpu.gdn_decode(0, 0, invalid, replay) ||
        gpu.gdn_decode(0, 0, inputs.window(0, N), batch) || gpu.gdn_decode(0, 1, first, replay) ||
        !gpu.gdn_decode(0, 0, first, std::span(batch).first(B * V)) ||
        gpu.gdn_decode(0, B - 1, tail, preview) || gpu.gdn_decode(0, B + 1, tail, preview) ||
        !gpu.gdn_decode(0, B, tail, preview, false) ||
        !gpu.gdn_decode(0, 0, first, replay, false) ||
        !std::equal(replay.begin(), replay.end(), batch.begin())) return false;

    // Run another layer between preview and commit, rounding at every step.
    for (uint32_t t = 0; t < N; ++t) {
        if (!gpu.gdn_decode(last, t, inputs.window(t, 1), std::span(single).subspan(t * V, V))) return false;
    }
    auto suffix = std::span(batch).subspan(B * V);
    if (!gpu.gdn_decode(0, B, tail, suffix) || !std::equal(preview.begin(), preview.end(), suffix.begin()) ||
        !gpu.gdn_decode(0, 0, first, replay) || !std::equal(replay.begin(), replay.end(), batch.begin()) ||
        !compare(inputs.window(0, N), batch, B) || !compare(inputs.window(0, N), single, 1)) return false;
    std::puts("GDN preview, reset, layer isolation and invalid requests PASS");
    return true;
}

bool check_all_layers(Vulkan& gpu) {
    constexpr uint32_t layers = S::kNumGdnLayers;
    std::mt19937 rng(3097);
    Inputs inputs(layers + 1, rng);
    std::vector<float> expected(layers * V), actual(V);
    // Each layer has a distinct prefix and the same next token. Any aliased
    // history or recurrent state changes the result after the other writes.
    const auto next = inputs.window(layers, 1);
    for (uint32_t l = 0; l < layers; ++l) {
        if (!gpu.gdn_decode(l, 0, inputs.window(l, 1), actual) ||
            !gpu.gdn_decode(l, 1, next, std::span(expected).subspan(l * V, V), false)) return false;
    }
    for (uint32_t l = 0; l < layers; ++l) {
        if (!gpu.gdn_decode(l, 1, next, actual) ||
            !std::equal(actual.begin(), actual.end(), expected.begin() + l * V)) return false;
    }
    std::fill_n(inputs.qkv.begin(), C, 0.0f);
    if (!gpu.gdn_decode(0, 0, inputs.window(0, 1), actual) ||
        !std::all_of(actual.begin(), actual.end(), [](float v) { return v == 0; })) return false;
    std::printf("GDN %u independent layer states and zero input PASS\n", layers);
    return true;
}

bool check_layer(Vulkan& gpu, const char* dir) {
    constexpr uint32_t B = 4, H = S::kHiddenSize;
    std::mt19937 rng(3080);
    Inputs inputs(B, rng);
    std::vector<float> x(B * H), y(B * V), out(B * H);
    randomize(x, rng);
    extensa::SafeTensorsArchive archive;
    std::string err;
    const std::string prefix = "model.language_model.layers.0.linear_attn.";
    if (dir) {
        if (!archive.open(dir, err)) {
            std::fprintf(stderr, "GDN weights: %s\n", err.c_str());
            return false;
        }
        auto load = [&](const char* name, std::span<float> dst) {
            const auto* t = archive.find(prefix + name);
            if (!t) return false;
            if (dst.size() == C * 4) {
                if (t->shape != std::vector<int64_t>{C, 1, 4} && t->shape != std::vector<int64_t>{C, 4})
                    return false;
            } else if (t->shape != std::vector<int64_t>{int64_t(dst.size())}) return false;
            if (t->dtype == extensa::DType::F32)
                return t->nbytes == dst.size_bytes() && archive.read_tensor(*t, dst.data(), err);
            if (t->dtype != extensa::DType::BF16 || t->nbytes != dst.size() * sizeof(uint16_t)) return false;
            std::vector<uint16_t> bits(dst.size());
            if (!archive.read_tensor(*t, bits.data(), err)) return false;
            for (size_t i = 0; i < dst.size(); ++i) dst[i] = std::bit_cast<float>(uint32_t(bits[i]) << 16);
            return true;
        };
        if (!load("conv1d.weight", inputs.conv) || !load("dt_bias", inputs.bias) ||
            !load("A_log", inputs.neg) || !load("norm.weight", inputs.gamma)) {
            std::fprintf(stderr, "Missing or invalid convolution, gate or norm weights in layer 0 %s\n", err.c_str());
            return false;
        }
        for (auto& f : inputs.neg) f = float(-std::exp(double(f)));
    }
    auto project = [&](const char* name, uint32_t rows, uint32_t cols,
                       std::span<const float> input, std::span<float> output, bool q6 = true) {
        return test_vulkan_projection(gpu, dir ? &archive : nullptr, prefix, name, rng, rows, cols, input, output, q6);
    };
    const auto in = inputs.window(0, B);
    if (!project("in_proj_qkv.weight", C, H, x, inputs.qkv) ||
        !project("in_proj_z.weight", V, H, x, inputs.z) ||
        !project("in_proj_a.weight", A, H, x, inputs.alpha, false) ||
        !project("in_proj_b.weight", A, H, x, inputs.beta, false) ||
        !gpu.gdn_decode(0, 0, in, y) || !compare(in, y, B) ||
        !project("out_proj.weight", H, V, y, out)) return false;
    std::printf("Layer 0 Q6 QKV/Z + BF16 A/B -> GDN -> Q6 output (%s) PASS\n", dir ? "safetensors" : "synthetic");
    return true;
}
}  // namespace

bool test_vulkan_gdn(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir) {
    return check_windows(gpu) && check_all_layers(gpu) && check_layer(gpu, model_dir);
}
