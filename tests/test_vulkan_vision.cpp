// The Qwen4 vision encoder on Vulkan against an independent FP64 CPU reference.
#include "extensa/models/qwen4_moe/vk_layers.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <thread>
#include <vector>

namespace {
using Engine = extensa::models::qwen4_moe::VkLayers;
using Doubles = std::vector<double>;
constexpr uint32_t D = 1152, HEADS = 16, HD = 72, INTER = 4304, GROUP = 4 * D, OUT = 2048, GRID = 48, PATCH = Engine::kPatchDim;

// Small reproducible weights keyed by tensor name, near those of a trained model in scale.
bool synthetic(const std::string& name, uint64_t rows, uint64_t cols, Engine::Kind kind, void* dst, std::string&) {
    std::mt19937 rng(uint32_t(std::hash<std::string>{}(name)));
    const bool gain = name.find("norm") != std::string::npos && name.ends_with("weight");
    for (size_t i = 0; i < rows * cols; ++i) {
        const float f = (gain ? 1.0f : 0.0f) + (int(rng() % 511) - 255) / 255.0f * (cols > 1 ? 0.05f : 0.2f);
        const uint32_t bits = std::bit_cast<uint32_t>(f) & 0xffff0000u;
        if (kind == Engine::Kind::Bf16) static_cast<uint16_t*>(dst)[i] = uint16_t(bits >> 16);
        else static_cast<float*>(dst)[i] = std::bit_cast<float>(bits);
    }
    return true;
}

void parallel(uint32_t n, const std::function<void(uint32_t)>& body) {
    const uint32_t count = std::max(1u, std::thread::hardware_concurrency() / 2);
    std::vector<std::jthread> workers;
    for (uint32_t w = 0; w < count; ++w)
        workers.emplace_back([&, w] { for (uint32_t i = w; i < n; i += count) body(i); });
}

struct Reference {
    const Engine::Reader& read;
    std::string err;
    std::vector<float> load(const std::string& name, uint32_t rows, uint32_t cols = 1) {
        std::vector<float> w(size_t(rows) * cols);
        if (!read("model.visual." + name, rows, cols, Engine::Kind::F32, w.data(), err)) std::fprintf(stderr, "%s\n", err.c_str());
        return w;
    }
    Doubles linear(const std::string& name, const Doubles& x, uint32_t rows, uint32_t cols) {
        const auto w = load(name + ".weight", rows, cols), b = load(name + ".bias", rows);
        const uint32_t n = uint32_t(x.size() / cols);
        Doubles y(size_t(n) * rows);
        parallel(rows, [&](uint32_t r) {
            const float* row = w.data() + size_t(r) * cols;
            for (uint32_t t = 0; t < n; ++t) {
                const double* v = x.data() + size_t(t) * cols;
                double sum[8]{};
                for (uint32_t c = 0; c < cols; c += 8)
                    for (uint32_t k = 0; k < 8; ++k) sum[k] += double(row[c + k]) * v[c + k];
                y[size_t(t) * rows + r] = b[r] + sum[0] + sum[1] + sum[2] + sum[3] + sum[4] + sum[5] + sum[6] + sum[7];
            }
        });
        return y;
    }
    Doubles norm(const std::string& name, const Doubles& x) {
        const auto w = load(name + ".weight", D), b = load(name + ".bias", D);
        Doubles y(x.size());
        for (size_t at = 0; at < x.size(); at += D) {
            double mean = 0, var = 0;
            for (uint32_t i = 0; i < D; ++i) mean += x[at + i] / D;
            for (uint32_t i = 0; i < D; ++i) var += (x[at + i] - mean) * (x[at + i] - mean) / D;
            for (uint32_t i = 0; i < D; ++i) y[at + i] = (x[at + i] - mean) / std::sqrt(var + 1e-6) * w[i] + b[i];
        }
        return y;
    }
    Doubles attention(const std::string& name, const Doubles& x, const std::vector<std::pair<uint32_t, uint32_t>>& place) {
        auto qkv = linear(name + "qkv", x, 3 * D, D);
        const uint32_t n = uint32_t(place.size());
        for (uint32_t t = 0; t < n; ++t)
            for (uint32_t h = 0; h < 2 * HEADS; ++h)  // queries, then keys
                for (uint32_t i = 0; i < HD / 2; ++i) {
                    double &a = qkv[size_t(t) * 3 * D + h * HD + i], &b = (&a)[HD / 2];
                    const double angle = (i < HD / 4 ? place[t].first : place[t].second) / std::pow(10000.0, 2.0 * (i % (HD / 4)) / (HD / 2));
                    const double ra = a * std::cos(angle) - b * std::sin(angle), rb = b * std::cos(angle) + a * std::sin(angle);
                    a = ra;
                    b = rb;
                }
        Doubles y(size_t(n) * D);
        parallel(n * HEADS, [&](uint32_t job) {
            const uint32_t t = job / HEADS, h = job % HEADS;
            const double* q = &qkv[size_t(t) * 3 * D + h * HD];
            Doubles score(n);
            for (uint32_t k = 0; k < n; ++k)
                for (uint32_t i = 0; i < HD; ++i) score[k] += q[i] * qkv[size_t(k) * 3 * D + D + h * HD + i] / std::sqrt(double(HD));
            const double top = *std::ranges::max_element(score);
            double total = 0;
            for (double& s : score) total += s = std::exp(s - top);
            for (uint32_t k = 0; k < n; ++k)
                for (uint32_t i = 0; i < HD; ++i) y[size_t(t) * D + h * HD + i] += score[k] / total * qkv[size_t(k) * 3 * D + 2 * D + h * HD + i];
        });
        return linear(name + "proj", y, D, D);
    }
    Doubles encode(std::span<const float> patches, uint32_t rows, uint32_t cols) {
        std::vector<std::pair<uint32_t, uint32_t>> place;
        for (uint32_t r = 0; r < rows; r += 2)
            for (uint32_t c = 0; c < cols; c += 2)
                for (uint32_t k = 0; k < 4; ++k) place.emplace_back(r + k / 2, c + k % 2);
        auto x = linear("patch_embed.proj", Doubles(patches.begin(), patches.end()), D, PATCH);
        const auto learned = load("pos_embed.weight", GRID * GRID, D);
        for (size_t p = 0; p < place.size(); ++p) {
            const double r = double(place[p].first) * (GRID - 1) / std::max(rows - 1, 1u), c = double(place[p].second) * (GRID - 1) / std::max(cols - 1, 1u);
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t gr = std::min(uint32_t(r) + k / 2, GRID - 1), gc = std::min(uint32_t(c) + k % 2, GRID - 1);
                const double fr = r - std::floor(r), fc = c - std::floor(c), weight = (k / 2 ? fr : 1 - fr) * (k % 2 ? fc : 1 - fc);
                for (uint32_t i = 0; i < D; ++i) x[p * D + i] += weight * learned[size_t(gr * GRID + gc) * D + i];
            }
        }
        const auto add = [&](const Doubles& y) { for (size_t i = 0; i < x.size(); ++i) x[i] += y[i]; };
        for (uint32_t l = 0; l < 27 && err.empty(); ++l) {
            const std::string b = "blocks." + std::to_string(l) + ".";
            add(attention(b + "attn.", norm(b + "norm1", x), place));
            auto y = linear(b + "mlp.linear_fc1", norm(b + "norm2", x), INTER, D);
            for (double& v : y) v = 0.5 * v * (1 + std::tanh(std::sqrt(2 / 3.14159265358979323846) * (v + 0.044715 * v * v * v)));
            add(linear(b + "mlp.linear_fc2", y, D, INTER));
        }
        auto y = linear("merger.linear_fc1", norm("merger.norm", x), GROUP, GROUP);
        for (double& v : y) v = 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)));
        return linear("merger.linear_fc2", y, OUT, GROUP);
    }
};

bool check(Engine& engine, const Engine::Reader& read, uint32_t rows, uint32_t cols, double limit) {
    std::mt19937 rng(rows * 100 + cols);
    std::vector<float> patches(size_t(rows) * cols * PATCH), out(size_t(rows) * cols / 4 * OUT);
    for (float& v : patches) v = float(int(rng() % 256)) / 127.5f - 1.0f;
    std::string err;
    const auto start = std::chrono::steady_clock::now();
    if (!engine.encode_image(patches, rows, cols, out, err)) {
        std::fprintf(stderr, "encode_image: %s\n", err.c_str());
        return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    Reference ref{read};
    const auto want = ref.encode(patches, rows, cols);
    double peak = 0, error = 0, squares = 0, total = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        peak = std::max(peak, std::abs(want[i]));
        error = std::max(error, std::abs(want[i] - out[i]));
        squares += (want[i] - out[i]) * (want[i] - out[i]);
        total += want[i] * want[i];
    }
    const double relative = std::sqrt(squares / total);
    const bool ok = ref.err.empty() && std::isfinite(relative) && relative < limit;
    std::printf("%2u x %2u patches: relative error %.2e, largest %.2e of %.2f, %.0f ms %s\n", rows, cols, relative, error, peak, ms, ok ? "PASS" : "FAILED");
    return ok;
}
}  // namespace

bool test_vulkan_vision(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir) {
    extensa::SafeTensorsArchive archive;
    std::string err;
    if (model_dir && !archive.open(model_dir, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    const Engine::Reader read = model_dir ? Engine::safetensors(archive) : synthetic;
    Engine engine;
    std::vector<float> none;
    if (!engine.init(gpu, err) || !engine.load_vision(read, err)) {
        std::fprintf(stderr, "vision encoder: %s\n", err.c_str());
        return false;
    }
    const uint64_t vram = engine.vram_bytes();
    if (engine.encode_image(none, 3, 2, none, err) || engine.encode_image(none, 65536, 65536, none, err) || engine.encode_image(none, 2, 2, none, err)) {
        std::fprintf(stderr, "invalid image accepted\n");
        return false;
    }
    return check(engine, read, 2, 2, 2e-5) && check(engine, read, 10, 6, 2e-5) && check(engine, read, 6, 14, 2e-5) && engine.vram_bytes() == vram;
}
