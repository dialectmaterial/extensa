// Standalone Qwen4 BF16, Q6 and NVFP4 parity tests. No CUDA runtime required.
#include "extensa/core/safetensors.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {
using S = extensa::models::qwen4_moe::Qwen4A3BShape;
using Vulkan = extensa::ops::VkIgpuNvfp4;
constexpr uint32_t H = S::kHiddenSize, M = S::kMoeInter;

bool load_expert(const extensa::SafeTensorsArchive& archive, uint32_t id, uint8_t* slot, std::string& err) {
    const std::string prefix = "model.language_model.layers.0.mlp.experts." + std::to_string(id);
    auto read = [&](const std::string& suffix, size_t offset, size_t bytes) {
        const auto* t = archive.find(prefix + suffix);
        if (!t || t->nbytes != bytes) {
            err = "missing or incorrectly sized tensor " + prefix + suffix;
            return false;
        }
        return archive.read_tensor(*t, slot + offset, err);
    };
    auto projection = [&](const std::string& name, size_t data, size_t scales, size_t meta) {
        return read(name + ".weight", data, S::kGateDataBytes) &&
               read(name + ".weight_scale", scales, S::kGateScaleBytes) &&
               read(name + ".weight_scale_2", S::kMetaOff + meta * sizeof(float), sizeof(float));
    };
    return projection(".gate_proj", S::kGateDataOff, S::kGateScaleOff, 1) &&
           projection(".up_proj", S::kUpDataOff, S::kUpScaleOff, 3) &&
           projection(".down_proj", S::kDownDataOff, S::kDownScaleOff, 5);
}

// Use exactly representable inputs and block scales. The independent scalar
// reference accumulates in FP32, whereas the shaders use FP16 dot products.
void make_expert(uint8_t* slot, std::mt19937& rng) {
    for (auto off : {S::kGateDataOff, S::kUpDataOff, S::kDownDataOff}) {
        for (size_t i = 0; i < S::kGateDataBytes; ++i) slot[off + i] = uint8_t(rng());
        for (size_t i = 0; i < S::kGateScaleBytes; ++i)
            slot[off + S::kGateDataBytes + i] = uint8_t(32 + rng() % 24);
    }
    const float scales[] = {1, 0.03125f, 1, 0.015625f, 1, 0.0625f};
    std::memcpy(slot + S::kMetaOff, scales, sizeof(scales));
}

float dot(const uint8_t* slot, size_t data, size_t scales, uint32_t row,
          const float* x, uint32_t cols) {
    constexpr float fp4[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    float sum = 0;
    for (uint32_t j = 0; j < cols; j += 16) {
        const uint32_t start = row * cols + j;
        const uint8_t sc = slot[scales + start / 16];
        const int exponent = (sc >> 3) & 15;
        const float scale = !exponent ? (sc & 7) / 512.0f :
                            (sc & 127) == 127 ? 0.0f : std::ldexp(float(8 + (sc & 7)), exponent - 10);
        float block = 0;
        for (uint32_t k = 0; k < 16; ++k) {
            const uint8_t q = slot[data + (start + k) / 2] >> (4 * (k & 1));
            block += x[j + k] * ((q & 8) ? -fp4[q & 7] : fp4[q & 7]);
        }
        sum += block * scale;
    }
    return sum;
}

float reference(const uint8_t* slot, const float* x, float weight, float* dst) {
    float scales[6];
    std::memcpy(scales, slot + S::kMetaOff, sizeof(scales));
    std::array<float, M> hidden{};
    for (uint32_t i = 0; i < M; ++i) {
        const float gate = dot(slot, S::kGateDataOff, S::kGateScaleOff, i, x, H) * scales[1];
        const float up = dot(slot, S::kUpDataOff, S::kUpScaleOff, i, x, H) * scales[3];
        hidden[i] = gate / (1.0f + std::exp(-gate)) * up;
    }
    for (uint32_t i = 0; i < H; ++i)
        dst[i] += dot(slot, S::kDownDataOff, S::kDownScaleOff, i, hidden.data(), M) * scales[5] * weight;
    float peak = 0;
    for (const float h : hidden) peak = std::max(peak, std::abs(h));
    return peak;
}

bool check(Vulkan& gpu, const uint8_t* arena, const float* x, bool grouped) {
    const uint32_t batch = grouped ? 3 : 1, count = grouped ? 2 : 1;
    const uint8_t* slots[] = {arena + S::kExpertSlotBytes, arena};
    const uint32_t offsets[] = {0, 3}, counts[] = {batch, 2};
    const uint32_t tokens[] = {0, 2, 1, 1, 0};
    const float weights[] = {0.5f, 1, 0.75f, 0.25f, 0.5f};
    std::vector<float> actual(batch * H, 0.125f), expected(batch * H, 0);
    if (!gpu.submit_grouped_misses(slots, offsets, counts, count, tokens, weights, x, batch)) {
        std::fprintf(stderr, "Vulkan submission failed\n");
        return false;
    }
    for (uint32_t u = 0; u < count; ++u) {
        for (uint32_t j = 0; j < counts[u]; ++j) {
            const uint32_t p = offsets[u] + j, base = tokens[p] * H;
            reference(slots[u], x + base, weights[p], expected.data() + base);
        }
    }
    if (!gpu.wait_and_accum(actual.data(), batch, H, !grouped)) {
        std::fprintf(stderr, "Vulkan completion failed\n");
        return false;
    }
    double error = 0, norm = 0, peak = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) return false;
        const double diff = actual[i] - (grouped ? 0.125 : 0.0) - expected[i];
        error += diff * diff;
        norm += double(expected[i]) * expected[i];
        peak = std::max(peak, std::abs(diff));
    }
    const double rel = std::sqrt(error / norm);
    std::printf("batch=%u experts=%u outputs=%zu relative_L2=%.6g max_abs=%.6g\n",
                batch, count, actual.size(), rel, peak);
    return norm > 0 && rel < 0.003 && peak < 0.01;
}

std::vector<uint16_t> matrix(uint32_t rows, uint32_t cols, std::mt19937& rng) {
    std::vector<uint16_t> w(size_t(rows) * cols);
    for (auto& v : w) {
        const float f = (int(rng() % 511) - 255) / 2048.0f;
        v = uint16_t(std::bit_cast<uint32_t>(f) >> 16);
    }
    return w;
}

bool check_route(std::span<const double> scores, uint32_t t, std::span<const Vulkan::Route> routes,
                 std::span<Vulkan::Route> gold, double& max_weight_diff) {
    std::array<uint32_t, S::kNumExperts> ids;
    std::iota(ids.begin(), ids.end(), 0u);
    std::partial_sort(ids.begin(), ids.begin() + S::kTopK, ids.end(), [&](uint32_t a, uint32_t b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    double total = 0;
    for (uint32_t k = 0; k < S::kTopK; ++k)
        total += std::exp(scores[ids[k]] - scores[ids[0]]);
    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const double ref = std::exp(scores[ids[k]] - scores[ids[0]]) / total;
        if (!gold.empty()) {
            gold[t].ids[k] = ids[k];
            gold[t].weights[k] = float(ref);
        }
        const double diff = std::abs(ref - routes[t].weights[k]);
        if (routes[t].ids[k] != ids[k] || !std::isfinite(diff) || diff > 2e-5) {
            std::fprintf(stderr, "Router mismatch token=%u rank=%u GPU=%u CPU=%u weight_error=%g\n",
                         t, k, routes[t].ids[k], ids[k], diff);
            return false;
        }
        max_weight_diff = std::max(max_weight_diff, diff);
    }
    return true;
}

bool check_projection(std::span<const uint16_t> w, std::span<const float> x,
                      uint32_t rows, uint32_t cols, std::span<const float> actual,
                      std::span<const Vulkan::Route> routes = {}, std::span<Vulkan::Route> gold = {}) {
    const uint32_t batch = uint32_t(x.size() / cols);
    double max_diff = 0, max_weight_diff = 0;
    std::vector<double> scores(rows);
    for (uint32_t t = 0; t < batch; ++t) {
        for (uint32_t r = 0; r < rows; ++r) {
            double dot = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                const float v = std::bit_cast<float>(uint32_t(w[r * cols + c]) << 16);
                dot += double(v) * x[t * cols + c];
            }
            scores[r] = dot;
            const double diff = std::abs(dot - actual[t * rows + r]);
            if (!std::isfinite(diff) || diff > 2e-5 * (1 + std::abs(dot))) return false;
            max_diff = std::max(max_diff, diff);
        }
        if (routes.empty()) continue;
        if (!check_route(scores, t, routes, gold, max_weight_diff)) return false;
    }
    std::printf("BF16 %ux%u batch=%u max_abs=%g", rows, cols, batch, max_diff);
    if (!routes.empty()) std::printf(" top8_ids=exact weight_max_abs=%g", max_weight_diff);
    std::puts("");
    return true;
}

// Independent scalar reader for Extensa's packed Q6Block1024. Index by
// logical column rather than following the GPU's subgroup traversal.
int q6_integer(const uint8_t* block, uint32_t col) {
    const uint32_t chunk = col / 16;
    const uint32_t parity = (col & 1u) * 2;
    const uint32_t low_byte = chunk * 8 + (col % 16) / 8 * 4 + parity + (col % 8) / 4;
    const uint32_t high_pair = (chunk / 8) * 4 + chunk % 4;
    const uint32_t high_byte = 512 + high_pair * 8 + (chunk % 8) / 4 * 4 + parity + (col % 16) / 8;
    const int lo = (block[low_byte] >> (4 * ((col / 2) % 2))) & 15;
    const int hi = (block[high_byte] >> (2 * ((col / 2) % 4))) & 3;
    return lo + 16 * hi - 32;
}

float q6_scale(uint32_t code) {
    return code < 8 ? code / 512.0f : std::ldexp(float(8 + code % 8), int(code / 8) - 10);
}

bool check_pack_layout(Vulkan& gpu) {
    // Row 0 is zero. Other rows have a power-of-two row scale, a known
    // maximum and a sweep over E4M3 codes including subnormals.
    constexpr uint32_t rows = 4, cols = 4096;
    std::vector<uint16_t> w(rows * cols);
    for (uint32_t r = 1; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const float scale = q6_scale(std::min(120u, c / 32));
            const float v = c % 32 == 0 ? 31.0f : float(int((c * 19) % 61) - 30);
            w[r * cols + c] = uint16_t(std::bit_cast<uint32_t>(std::ldexp(v * scale, int(r) - 2)) >> 16);
        }
    }
    std::vector<uint8_t> blocks(rows * cols / 1024 * 800);
    std::vector<float> scales(rows);
    if (!gpu.upload_bf16(w, rows, cols) || gpu.read_q6(blocks, scales) ||
        !gpu.quantize_q6() || !gpu.read_q6(blocks, scales) ||
        gpu.read_q6(std::span(blocks).subspan(1), scales)) return false;
    for (uint32_t r = 0; r < rows; ++r) {
        if (scales[r] != (r == 0 ? 1.0f : std::ldexp(1.0f, int(r) - 2))) return false;
        for (uint32_t c = 0; c < cols; ++c) {
            const auto* block = blocks.data() + ((r * cols + c) / 1024) * 800;
            const uint32_t code = r == 0 ? 0u : std::min(120u, c / 32);
            const float v = std::bit_cast<float>(uint32_t(w[r * cols + c]) << 16);
            const int expected = code ? int(std::nearbyint(v / (scales[r] * q6_scale(code)))) : 0;
            if (block[768 + (c % 1024) / 32] != code || q6_integer(block, c % 1024) != expected) {
                std::fprintf(stderr, "Q6 layout mismatch row=%u col=%u\n", r, c);
                return false;
            }
        }
    }
    std::puts("Q6Block1024 layout PASS (zero row, scale codes 0..120)");
    return true;
}

bool check_q6(Vulkan& gpu, uint32_t rows, uint32_t cols, std::span<const float> x,
              std::span<const float> bf16, double max_quant_error,
              std::span<Vulkan::Route> routes = {}, std::span<Vulkan::Route> gold = {}) {
    const uint32_t batch = uint32_t(x.size() / cols);
    std::vector<float> y(rows * batch), single(rows), scales(rows);
    std::vector<uint8_t> blocks(size_t(rows) * cols / 1024 * 800);
    if (gpu.project_q6(x, batch, y)) return false;  // new upload invalidates Q6
    if (cols % 1024) return !gpu.quantize_q6();
    if (!gpu.quantize_q6() || !gpu.read_q6(blocks, scales) ||
        !gpu.project_q6(x, batch, y, routes) || !gpu.project_q6(x.first(cols), 1, single) ||
        !std::equal(single.begin(), single.end(), y.begin())) return false;

    double quant_error = 0, original = 0, compute_error = 0, packed = 0;
    std::vector<double> ref(batch), scores(routes.empty() ? 0 : rows * batch);
    for (uint32_t r = 0; r < rows; ++r) {
        std::fill(ref.begin(), ref.end(), 0.0);
        for (uint32_t c = 0; c < cols; c += 32) {
            const auto* block = blocks.data() + ((r * cols + c) / 1024) * 800;
            const double scale = double(scales[r]) * q6_scale(block[768 + (c % 1024) / 32]);
            for (uint32_t j = 0; j < 32; ++j) {
                const double w = scale * q6_integer(block, c % 1024 + j);
                for (uint32_t t = 0; t < batch; ++t) ref[t] += w * x[t * cols + c + j];
            }
        }
        for (uint32_t t = 0; t < batch; ++t) {
            const size_t i = t * rows + r;
            if (!routes.empty()) scores[i] = ref[t];
            const double dq = ref[t] - bf16[i], dc = ref[t] - y[i];
            quant_error += dq * dq;
            original += double(bf16[i]) * bf16[i];
            compute_error += dc * dc;
            packed += ref[t] * ref[t];
        }
    }
    if (!routes.empty()) {
        double max_diff = 0;
        for (uint32_t t = 0; t < batch; ++t) {
            if (!check_route(std::span(scores).subspan(t * rows, rows), t, routes, gold, max_diff)) return false;
        }
        std::printf("Q6 top8_ids=exact weight_max_abs=%g\n", max_diff);
    }
    const double compute = packed == 0 ? std::sqrt(compute_error) : std::sqrt(compute_error / packed);
    const double quant = original == 0 ? std::sqrt(quant_error) : std::sqrt(quant_error / original);
    std::printf("Q6 %ux%u batch=%u GPU_vs_CPU_L2=%g Q6_vs_BF16_L2=%g\n", rows, cols, batch, compute, quant);
    return compute < 2e-6 && quant < max_quant_error;
}

bool check_q6_fixture(Vulkan& gpu) {
    // Match the sinusoidal matrix and 1.5% error gate in test_qwen4_kernels.cpp.
    constexpr uint32_t rows = 2048, cols = 1024, batch = 6;
    std::vector<uint16_t> w(rows * cols);
    std::vector<float> x(cols * batch), y(rows * batch);
    for (size_t i = 0; i < w.size(); ++i) {
        const float v = std::sin(float(i) * 0.0137f) * 0.4f + std::cos(float(i) * 0.0311f) * 0.15f;
        w[i] = uint16_t(std::bit_cast<uint32_t>(v) >> 16);
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.0193f);
    return gpu.upload_bf16(w, rows, cols) && gpu.project_bf16(x, batch, y) &&
           check_q6(gpu, rows, cols, x, y, 0.015);
}

// Exercise a named raw weight without loading experts or requiring the
// entire tensor to fit in the GPU's BF16 upload buffer.
bool check_q6_tensor(Vulkan& gpu, const char* dir, const char* name) {
    extensa::SafeTensorsArchive archive;
    std::string err;
    if (!archive.open(dir, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    const auto* t = archive.find(name);
    if (!t || t->dtype != extensa::DType::BF16 || t->shape.size() != 2 ||
        t->shape[0] <= 0 || t->shape[0] > UINT32_MAX ||
        t->shape[1] <= 0 || t->shape[1] > Vulkan::kMaxWidth || t->shape[1] % 1024 ||
        t->nbytes != uint64_t(t->shape[0]) * t->shape[1] * sizeof(uint16_t)) {
        std::fprintf(stderr, "Expected BF16 matrix %s with 1024..8192 columns in multiples of 1024\n", name);
        return false;
    }
    if (!archive.map_shard(t->shard_index, err, false)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    const auto* src = archive.shards()[t->shard_index].mapped + t->file_offset;
    const uint32_t rows = uint32_t(t->shape[0]), cols = uint32_t(t->shape[1]);
    const uint32_t tile = std::min(rows, Vulkan::q6_tile_rows(cols));
    std::vector<uint16_t> weights(size_t(tile) * cols);
    std::vector<float> x(cols), y(tile);
    std::mt19937 rng(7800);
    for (float& v : x) v = (int(rng() % 1025) - 512) / 1031.0f;
    std::printf("Q6 safetensors %s rows=%u cols=%u tile_rows=%u\n", name, rows, cols, tile);
    for (uint32_t first = 0; first < rows;) {
        const uint32_t n = std::min(tile, rows - first);
        auto w = std::span(weights).first(size_t(n) * cols);
        auto out = std::span(y).first(n);
        std::memcpy(w.data(), src + size_t(first) * cols * sizeof(uint16_t), w.size_bytes());
        // Quantization loss is data-dependent. Report it separately from GPU parity.
        if (!gpu.upload_bf16(w, n, cols) || !gpu.project_bf16(x, 1, out) ||
            !check_projection(w, x, n, cols, out) ||
            !check_q6(gpu, n, cols, x, out, std::numeric_limits<double>::infinity())) {
            std::fprintf(stderr, "Q6 tensor check failed at row %u\n", first);
            return false;
        }
        first += n;
    }
    std::puts("Q6 safetensors parity PASS");
    return true;
}

bool check_dense(Vulkan& gpu) {
    std::mt19937 rng(3200);
    for (const auto& [rows, cols] : {std::pair{4u, 8192u}, {32u, H}, {1u, H}, {513u, 70u},
                                    {S::kGdnQkvDim, H}, {S::kNumExperts, H}}) {
        auto w = matrix(rows, cols, rng);
        const uint32_t batch = rows == S::kGdnQkvDim ? 1 : Vulkan::kMaxBatch;
        std::vector<float> x(cols * batch), y(rows * batch);
        for (float& v : x) v = (int(rng() % 1025) - 512) / 1031.0f;
        // Exact ties must choose IDs 0..7 with uniform weights.
        if (rows == S::kNumExperts) std::fill_n(x.begin(), cols, 0.0f);
        std::vector<Vulkan::Route> routes(rows == S::kNumExperts ? batch : 0);
        if (!gpu.upload_bf16(w, rows, cols) ||
            !gpu.project_bf16(x, batch, y, routes) ||
            !check_projection(w, x, rows, cols, y, routes) ||
            !check_q6(gpu, rows, cols, x, y, 0.04, routes)) return false;
        if (gpu.upload_bf16(w, rows, cols - 1) || gpu.project_bf16(x, 0, y) ||
            gpu.project_bf16(x, Vulkan::kMaxBatch + 1, y)) return false;
    }
    return true;
}

bool check_routed(Vulkan& gpu, uint8_t* arena, const extensa::SafeTensorsArchive* archive, bool q6) {
    constexpr uint32_t batch = 3;
    std::mt19937 rng(2026);
    auto w = matrix(S::kNumExperts, H, rng);
    std::string err;
    if (archive) {
        const auto* t = archive->find("model.language_model.layers.0.mlp.gate.weight");
        if (!t || t->dtype != extensa::DType::BF16 || t->nbytes != w.size() * sizeof(uint16_t) ||
            t->shape != std::vector<int64_t>{S::kNumExperts, H} || !archive->read_tensor(*t, w.data(), err)) {
            std::fprintf(stderr, "Missing or invalid layer 0 BF16 router: %s\n", err.c_str());
            return false;
        }
    }
    std::vector<float> x(batch * H), logits(batch * S::kNumExperts);
    for (float& v : x) v = (int(rng() % 17) - 8) / 16.0f;
    std::copy_n(x.begin(), H, x.begin() + H * 2);  // force shared experts
    std::array<Vulkan::Route, batch> routes{}, gold{};
    if (!gpu.upload_bf16(w, S::kNumExperts, H) ||
        !gpu.project_bf16(x, batch, logits, routes) ||
        !check_projection(w, x, S::kNumExperts, H, logits, routes, gold)) return false;

    if (q6 && !check_q6(gpu, S::kNumExperts, H, x, logits,
                        archive ? std::numeric_limits<double>::infinity() : 0.04, routes, gold)) return false;
    auto route_batch = [&](std::span<const float> input, std::span<Vulkan::Route> result) {
        const auto count = static_cast<uint32_t>(result.size());
        return q6 ? gpu.project_q6(input, count, {}, result) : gpu.project_bf16(input, count, {}, result);
    };

    std::array<const uint8_t*, S::kNumExperts> slots{};
    uint32_t unique = 0;
    for (const auto& route : routes) {
        for (auto id : route.ids) {
            if (slots[id]) continue;
            uint8_t* slot = arena + unique++ * S::kExpertSlotBytes;
            if (archive) {
                if (!load_expert(*archive, id, slot, err)) {
                    std::fprintf(stderr, "Loading routed expert failed: %s\n", err.c_str());
                    return false;
                }
            } else {
                make_expert(slot, rng);
            }
            slots[id] = slot;
        }
    }
    std::vector<float> y(batch * H), expected(batch * H);
    if (!gpu.run_routed(slots, routes, x, y)) return false;
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            reference(slots[gold[b].ids[k]], x.data() + b * H, gold[b].weights[k], expected.data() + b * H);
        }
    }
    double error = 0, norm = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double diff = double(y[i]) - expected[i];
        error += diff * diff;
        norm += double(expected[i]) * expected[i];
    }
    const double rel = std::sqrt(error / norm);
    std::printf("Routed NVFP4 router=%s batch=%u unique=%u pairs=%u relative_L2=%g\n",
                q6 ? "Q6" : "BF16", batch, unique, batch * S::kTopK, rel);
    if (!(norm > 0 && rel < 0.003)) return false;

    // Repeat the same inputs across both eight-token chunks. Changing the
    // grouping may change the FP32 reduction order by a few ULPs.
    std::vector<float> many_x(Vulkan::kMaxBatch * H), many_y(many_x.size());
    std::array<Vulkan::Route, Vulkan::kMaxBatch> many_routes{};
    for (uint32_t t = 0; t < Vulkan::kMaxBatch; ++t)
        std::copy_n(x.data() + (t % batch) * H, H, many_x.data() + t * H);
    if (!route_batch(many_x, many_routes) ||
        !gpu.run_routed(slots, many_routes, many_x, many_y)) return false;
    for (size_t i = 0; i < many_y.size(); ++i) {
        const float ref = y[i % y.size()];
        if (!std::isfinite(many_y[i]) || std::abs(many_y[i] - ref) > 1e-5f * (1 + std::abs(ref))) return false;
    }
    std::puts("Routed NVFP4 batch=16 pairs=128 chunk parity PASS");

    // Reuse the resident matrix after the expert command overwrote scratch.
    Vulkan::Route again{};
    if (!route_batch(std::span(x).first(H), std::span(&again, 1)) ||
        std::memcmp(&again, &routes[0], sizeof(again))) return false;
    routes[0].ids[0] = S::kNumExperts;
    return !gpu.run_routed(slots, routes, x, y);
}
}  // namespace

float vulkan_expert_reference(const uint8_t* slot, const float* x, float weight, float* dst) {
    return reference(slot, x, weight, dst);
}

bool vulkan_q6_weights(Vulkan& gpu, std::span<const uint16_t> bf16, uint32_t rows, uint32_t cols,
                       std::span<float> weights) {
    std::vector<uint8_t> blocks(bf16.size() / 1024 * 800);
    std::vector<float> scales(rows);
    if (!gpu.upload_bf16(bf16, rows, cols) || !gpu.quantize_q6() || !gpu.read_q6(blocks, scales)) return false;
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto* block = blocks.data() + i / 1024 * 800;
        const uint32_t c = uint32_t(i % 1024);
        weights[i] = scales[i / cols] * q6_scale(block[768 + c / 32]) * float(q6_integer(block, c));
    }
    return true;
}

bool test_vulkan_projection(Vulkan& gpu, const extensa::SafeTensorsArchive* archive,
                            const std::string& prefix, const char* name, std::mt19937& rng,
                            uint32_t rows, uint32_t cols, std::span<const float> input,
                            std::span<float> output, bool q6) {
    std::string err;
    std::vector<uint16_t> weights(size_t(rows) * cols);
    if (archive) {
        const auto* t = archive->find(prefix + name);
        if (!t || t->dtype != extensa::DType::BF16 || t->shape != std::vector<int64_t>{rows, cols} ||
            t->nbytes != weights.size() * sizeof(uint16_t) || !archive->read_tensor(*t, weights.data(), err)) {
            std::fprintf(stderr, "Missing or invalid BF16 projection %s%s %s\n", prefix.c_str(), name, err.c_str());
            return false;
        }
    } else {
        for (auto& w : weights) {
            const float f = float(int(rng() % 511) - 255) / 8192.0f;
            w = uint16_t(std::bit_cast<uint32_t>(f) >> 16);
        }
    }
    const uint32_t batch = uint32_t(input.size() / cols);
    if (!gpu.upload_bf16(weights, rows, cols)) return false;
    if (!q6) return gpu.project_bf16(input, batch, output) && check_projection(weights, input, rows, cols, output);
    std::vector<float> bf16(batch * rows);
    return gpu.project_bf16(input, batch, bf16) &&
           check_q6(gpu, rows, cols, input, bf16, std::numeric_limits<double>::infinity()) &&
           gpu.project_q6(input, batch, output);
}

int main(int argc, char** argv) {
    const bool tensor = argc == 4 && std::strcmp(argv[1], "--q6") == 0;
    const bool routed = argc == 3 && std::strcmp(argv[1], "--routed") == 0;
    const bool attention = (argc == 2 || argc == 3) && std::strcmp(argv[1], "--attention") == 0;
    const bool gdn = (argc == 2 || argc == 3) && std::strcmp(argv[1], "--gdn") == 0;
    const bool vision = (argc == 2 || argc == 3) && std::strcmp(argv[1], "--vision") == 0;
    const bool layer = argc >= 2 && argc <= 4 && std::strcmp(argv[1], "--layer") == 0;
    const bool cache = argc >= 2 && argc <= 4 && std::strcmp(argv[1], "--cache") == 0;
    const bool indexer = argc >= 2 && argc <= 4 && std::strcmp(argv[1], "--index") == 0;
    const bool model = (argc == 5 || argc == 6) && std::strcmp(argv[1], "--model") == 0;
    const bool rows = (argc == 6 || argc == 7) && std::strcmp(argv[1], "--logits") == 0;
    const bool draft = argc == 7 && std::strcmp(argv[1], "--draft") == 0;
    char* end = nullptr;
    const unsigned long index = (layer || cache) && argc == 4 ? std::strtoul(argv[3], &end, 10) : cache ? 512 : 0;
    const bool bad_index = index >= (cache ? S::kTotalExperts + 1 : S::kNumLayers) || (end && (end == argv[3] || *end));
    if (bad_index || (!layer && !cache && !indexer && !model && !rows && !draft && !gdn && !attention && !vision && !tensor && !routed && (argc > 2 || (argc == 2 && std::strncmp(argv[1], "--", 2) == 0)))) {
        std::fprintf(stderr, "Usage: extensa-vulkan-test [[--routed] model_dir | --q6 model_dir tensor_name | --attention [model_dir] | --gdn [model_dir] | --vision [model_dir] | --layer [model_dir [index]] | --cache [model_dir [slots]] | --index [model_dir [tokens]] | --model model_dir token_file slots [generate] | --logits model_dir token_file slots out_file [lora_dir] | --draft model_dir drafter_dir token_file slots generate]\n");
        return 2;
    }
    std::mt19937 rng(7800);
    std::vector<uint8_t> arena((tensor || attention || gdn || vision || layer || cache || model || rows || draft ? 1 : 3 * S::kTopK) * S::kExpertSlotBytes);
    std::string info;
    Vulkan gpu;
    if (!gpu.init(arena.data(), arena.size(), info, Vulkan::Device::Discrete)) {
        std::fprintf(stderr, "Vulkan init failed: %s\n", info.c_str());
        return 1;
    }
    std::printf("Vulkan: %s\n", info.c_str());
    if (tensor) return check_q6_tensor(gpu, argv[2], argv[3]) ? 0 : 1;
    if (model) return test_vulkan_model(gpu, argv[2], argv[3], uint32_t(std::strtoul(argv[4], nullptr, 10)),
                                        argc == 6 ? uint32_t(std::strtoul(argv[5], nullptr, 10)) : 0) ? 0 : 1;
    if (rows) return dump_vulkan_logits(gpu, argv[2], argv[3], uint32_t(std::strtoul(argv[4], nullptr, 10)), argv[5], argc == 7 ? argv[6] : nullptr) ? 0 : 1;
    if (draft) return test_vulkan_draft(gpu, argv[2], argv[3], argv[4], uint32_t(std::strtoul(argv[5], nullptr, 10)),
                                        uint32_t(std::strtoul(argv[6], nullptr, 10))) ? 0 : 1;
    if (indexer) return test_vulkan_index(gpu, argc >= 3 ? argv[2] : nullptr,
                                          argc == 4 ? uint32_t(std::strtoul(argv[3], nullptr, 10)) : 4096) ? 0 : 1;
    if (cache) return test_vulkan_cache(gpu, argc >= 3 ? argv[2] : nullptr, uint32_t(index)) ? 0 : 1;
    if (layer) return test_vulkan_layer(gpu, argc >= 3 ? argv[2] : nullptr, uint32_t(index)) ? 0 : 1;
    if (gdn) return test_vulkan_gdn(gpu, argc == 3 ? argv[2] : nullptr) ? 0 : 1;
    if (vision) return test_vulkan_vision(gpu, argc == 3 ? argv[2] : nullptr) ? 0 : 1;
    if (attention) return test_vulkan_attention(gpu, argc == 3 ? argv[2] : nullptr) ? 0 : 1;

    extensa::SafeTensorsArchive archive;
    if (argc > 1) {
        if (!archive.open(argv[argc - 1], info) ||
            !load_expert(archive, 0, arena.data(), info) ||
            !load_expert(archive, 1, arena.data() + S::kExpertSlotBytes, info)) {
            std::fprintf(stderr, "Loading experts failed: %s\n", info.c_str());
            return 1;
        }
        std::puts("Qwen4 safetensors: layer 0, experts 0 and 1");
    } else {
        std::puts("Synthetic NVFP4 experts");
        make_expert(arena.data(), rng);
        make_expert(arena.data() + S::kExpertSlotBytes, rng);
    }
    std::vector<float> x(3 * H);
    for (float& v : x) v = (int(rng() % 17) - 8) / 16.0f;
    const uint8_t* truncated = arena.data() + arena.size() - S::kExpertSlotBytes + 1;
    const uint8_t* first = arena.data();
    const uint32_t zero = 0, one = 1, overflow = Vulkan::kMaxPairs + 1;
    const float weight = 1;
    if (gpu.submit_grouped_misses(&truncated, &zero, &one, 1, &zero, &weight, x.data(), 1) ||
        gpu.submit_grouped_misses(&first, &zero, &one, 1, &one, &weight, x.data(), 1) ||
        gpu.submit_grouped_misses(&first, &zero, &overflow, 1, &zero, &weight, x.data(), 1)) {
        std::fprintf(stderr, "Invalid expert or routing metadata accepted\n");
        return 1;
    }
    if (!check(gpu, arena.data(), x.data(), false) || !check(gpu, arena.data(), x.data(), true)) {
        std::fprintf(stderr, "NVFP4 parity FAILED\n");
        return 1;
    }
    std::puts("NVFP4 parity PASS");
    std::puts(routed ? "Layer 0 router and selected experts from safetensors" : "Synthetic router and selected experts");
    if (!check_pack_layout(gpu) || !check_q6_fixture(gpu) || !check_dense(gpu) ||
        !check_routed(gpu, arena.data(), routed ? &archive : nullptr, false) ||
        !check_routed(gpu, arena.data(), routed ? &archive : nullptr, true)) {
        std::fprintf(stderr, "BF16 / Q6 / routed NVFP4 parity FAILED\n");
        return 1;
    }
    std::puts("BF16 / Q6 / routed NVFP4 parity PASS");
    if (!test_vulkan_attention(gpu)) {
        std::fprintf(stderr, "Vulkan attention parity FAILED\n");
        return 1;
    }
    if (!test_vulkan_gdn(gpu)) {
        std::fprintf(stderr, "Vulkan GDN parity FAILED\n");
        return 1;
    }
    if (!test_vulkan_sampling()) {
        std::fprintf(stderr, "Sampling FAILED\n");
        return 1;
    }
    if (!test_vulkan_layer(gpu)) {
        std::fprintf(stderr, "Vulkan layer parity FAILED\n");
        return 1;
    }
    if (!test_vulkan_vision(gpu)) {
        std::fprintf(stderr, "Vulkan vision parity FAILED\n");
        return 1;
    }
    return 0;
}
