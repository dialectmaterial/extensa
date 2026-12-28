// Complete Qwen4 decoder layers against an independent FP64 CPU reference.
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/vk_layers.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <thread>
#include <vector>

namespace {
using S = extensa::models::qwen4_moe::Qwen4A3BShape;
using Vulkan = extensa::ops::VkIgpuNvfp4;
using Engine = extensa::models::qwen4_moe::VkLayers;
using Doubles = std::vector<double>;
using extensa::models::qwen4_moe::RopePos3D;
constexpr uint32_t H = S::kHiddenSize, R = S::kHcStreamDim, B = 16;  // tokens per compared window
constexpr double kEps = 1e-6, kTheta = 1e7;

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

double round_half(double f) {
    const auto bits = extensa::ops::detail::f32_to_f16_scalar_rn(float(f));
    const int e = (bits >> 10) & 31;
    const double mag = std::ldexp(double((bits & 1023) + (e ? 1024 : 0)), std::max(e, 1) - 25);
    return bits & 0x8000 ? -mag : mag;
}

// Reproducible weights keyed by tensor name, served through the same loader
// interface as a safetensors archive.
bool synthetic(const std::string& name, uint64_t rows, uint64_t cols, Engine::Kind kind, void* dst, std::string&) {
    uint32_t seed = 2166136261u;
    for (const char c : name) seed = (seed ^ uint8_t(c)) * 16777619u;
    uint64_t state = seed;
    auto rng = [&state] {  // splitmix64
        uint64_t v = state += 0x9e3779b97f4a7c15ull;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
        return v ^ (v >> 31);
    };
    const size_t n = rows * cols;
    if (kind == Engine::Kind::Bf16) {
        const float scale = cols <= S::kSharedInter ? 0.25f : 0.03125f;
        for (size_t i = 0; i < n; ++i) {
            const float f = float(int(rng() % 511) - 255) / 255.0f * scale;
            static_cast<uint16_t*>(dst)[i] = uint16_t(std::bit_cast<uint32_t>(f) >> 16);
        }
    } else if (kind == Engine::Kind::F32) {
        for (size_t i = 0; i < n; ++i) static_cast<float*>(dst)[i] = float(int(rng() % 65537) - 32768) / 131072.0f;
    } else if (n == sizeof(float)) {
        const float scale = name.find("down_proj") != std::string::npos ? 0.0625f : 0.03125f;
        std::memcpy(dst, &scale, sizeof(scale));
    } else if (name.ends_with("_scale")) {
        for (size_t i = 0; i < n; ++i) static_cast<uint8_t*>(dst)[i] = uint8_t(32 + rng() % 24);
    } else {
        for (size_t i = 0; i < n; i += sizeof(uint64_t)) {
            const uint64_t v = rng();
            std::memcpy(static_cast<uint8_t*>(dst) + i, &v, sizeof(v));
        }
    }
    return true;
}

// The same with experts whose hidden values reach tens of thousands, as some of
// the real ones do.
bool synthetic_loud(const std::string& name, uint64_t rows, uint64_t cols, Engine::Kind kind, void* dst, std::string& err) {
    if (!synthetic(name, rows, cols, kind, dst, err)) return false;
    if (name.ends_with("gate_proj.weight_scale_2") || name.ends_with("up_proj.weight_scale_2")) {
        const float scale = 4;
        std::memcpy(dst, &scale, sizeof(scale));
    }
    return true;
}

struct Step {  // everything the GPU trace exposes, for one token
    Doubles attn_mixed, attn_out, mlp_mixed, moe_out;
    std::array<uint32_t, S::kTopK> ids{};
    std::array<double, S::kTopK> weights{};
};

double relative(std::span<const float> actual, std::span<const double> expected) {
    double error = 0, norm = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i])) return INFINITY;
        error += (actual[i] - expected[i]) * (actual[i] - expected[i]);
        norm += expected[i] * expected[i];
    }
    return norm > 0 ? std::sqrt(error / norm) : INFINITY;
}

class Reference {
public:
    bool load(Vulkan& gpu, uint32_t layer, const Engine::Reader& reader, std::string& err) {
        layer_ = layer;
        read_ = reader;
        qsa_ = S::is_qsa_layer(layer);
        const std::string p = "model.language_model.layers." + std::to_string(layer);
        bool ok = true;
        auto dense = [&](const std::string& name, uint32_t rows, uint32_t cols, bool q6) {
            std::vector<uint16_t> bits(size_t(rows) * cols);
            std::vector<float> w(bits.size());
            ok = ok && reader(name + ".weight", rows, cols, Engine::Kind::Bf16, bits.data(), err);
            if (!ok) return w;
            if (q6) {
                ok = vulkan_q6_weights(gpu, bits, rows, cols, w);
            } else {
                for (size_t i = 0; i < w.size(); ++i) w[i] = std::bit_cast<float>(uint32_t(bits[i]) << 16);
            }
            return w;
        };
        auto vec = [&](const std::string& name, uint32_t n, float offset, uint32_t cols = 1) {
            std::vector<float> w(size_t(n) * cols);
            ok = ok && reader(name, n, cols, Engine::Kind::F32, w.data(), err);
            for (auto& v : w) v += offset;
            return w;
        };
        const char* names[] = {".attn_hyper_connection.", ".mlp_hyper_connection."};
        for (uint32_t i = 0; i < 2; ++i) {
            const std::string h = p + names[i];
            hc_[i] = {vec(h + "hc_norm.weight", R, 1), dense(h + "input_mix_weight_down", S::kHcLowRank, R, true),
                      dense(h + "input_mix_weight_up", R, S::kHcLowRank, false),
                      dense(h + "block_inject_weight", S::kHcCount, R, false)};
        }
        if (qsa_) {
            const std::string a = p + ".self_attn.";
            qkv_ = dense(a + "q_proj", S::kQsaQProjOut, H, true);
            a_ = dense(a + "k_proj", S::kQsaKvDim, H, true);
            b_ = dense(a + "v_proj", S::kQsaKvDim, H, true);
            out_ = dense(a + "o_proj", H, S::kQsaQDim, true);
            q_gain_ = vec(a + "q_norm.weight", S::kQsaHeadDim, 1);
            k_gain_ = vec(a + "k_norm.weight", S::kQsaHeadDim, 1);
            index_ = dense(a + "indexer.index_qk_proj", S::kIdxProjOut, H, true);
            index_q_gain_ = vec(a + "indexer.q_layernorm.weight", S::kIdxHeadDim, 1);
            index_k_gain_ = vec(a + "indexer.k_layernorm.weight", S::kIdxHeadDim, 1);
        } else {
            const std::string a = p + ".linear_attn.";
            qkv_ = dense(a + "in_proj_qkv", S::kGdnQkvDim, H, true);
            z_ = dense(a + "in_proj_z", S::kGdnValDim, H, true);
            a_ = dense(a + "in_proj_a", S::kGdnValHeads, H, false);
            b_ = dense(a + "in_proj_b", S::kGdnValHeads, H, false);
            out_ = dense(a + "out_proj", H, S::kGdnValDim, true);
            conv_ = vec(a + "conv1d.weight", S::kGdnQkvDim, 0, 4);
            bias_ = vec(a + "dt_bias", S::kGdnValHeads, 0);
            a_log_ = vec(a + "A_log", S::kGdnValHeads, 0);
            gamma_ = vec(a + "norm.weight", S::kGdnHeadDim, 0);
        }
        const std::string e = p + ".mlp.";
        router_ = dense(e + "gate", S::kNumExperts, H, false);
        gate_ = dense(e + "shared_expert.gate_proj", S::kSharedInter, H, false);
        up_ = dense(e + "shared_expert.up_proj", S::kSharedInter, H, false);
        down_ = dense(e + "shared_expert.down_proj", H, S::kSharedInter, false);
        scalar_ = dense(e + "shared_expert_gate", 1, H, false);
        if (layer == S::kPleLayerIndex) {
            const std::string q = p + ".ple.";
            ple_key_ = dense(q + "key_proj", R, H, true);
            ple_value_ = dense(q + "value_proj", H, H, true);
            ple_conv_ = vec(q + "conv1d.weight", R, 0, 4);
            norm_conv_ = vec(q + "norm_conv.weight", R, 1);
            norm_key_ = vec(q + "norm_key.weight", R, 1);
            norm_query_ = vec(q + "norm_query.weight", R, 1);
        }
        reset();
        return ok;
    }

    uint32_t near_ties{0};
    float peak_hidden{0};  // largest hidden value of the routed experts
    void reset() {
        conv_hist_.clear();
        ple_hist_.clear();
        keys_.clear();
        values_.clear();
        index_keys_.clear();
        blocks_.clear();
        state_.assign(qsa_ ? 0 : size_t(S::kGdnValDim) * S::kGdnHeadDim, 0.0);
    }

    // The GPU rounds its recurrent state to FP16 at the end of each window, and
    // after each token of a short one, to give the results of single tokens.
    void round_state() { for (auto& v : state_) v = round_half(v); }

    bool step(Doubles& residual, const float* ple, Step& s, std::string& err) {
        if (layer_ == S::kPleLayerIndex) ple_block(residual, ple);
        Doubles inject;
        s.attn_mixed = hc_read(hc_[0], residual, inject);
        s.attn_out = qsa_ ? attention(s.attn_mixed) : delta_net(s.attn_mixed);
        hc_write(residual, s.attn_out, inject);
        s.mlp_mixed = hc_read(hc_[1], residual, inject);
        if (!moe(s, err)) return false;
        hc_write(residual, s.moe_out, inject);
        return true;
    }

    // Attention alone, for long sequences. `chosen` holds the GPU's blocks for
    // each token, [n, 512]. Tokens from `full` on also compute the output, over
    // the GPU's blocks. Scores closer than rounding noise may swap two blocks.
    struct Sparse {
        uint32_t checked{0}, swapped{0}, tied{0};
        double worst_swap{0}, worst_output{0};
        bool valid{true};
    };
    std::vector<RopePos3D> places;  // of every token, or empty for text

    void attend(std::span<const float> mixed, const uint32_t* chosen, std::span<const float> out, uint32_t full, Sparse& s) {
        const size_t n = mixed.size() / H, first = keys_.size();
        std::vector<Doubles> x(n), k(n), v(n), index(n), y(n);
        parallel(n, [&](size_t t) {
            x[t].assign(mixed.begin() + t * H, mixed.begin() + (t + 1) * H);
            k[t] = mul(a_, x[t]);
            v[t] = mul(b_, x[t]);
            index[t] = mul(index_, x[t]);
        });
        std::vector<std::vector<uint32_t>> cells(n);
        for (size_t t = 0; t < n; ++t) {
            append(k[t], v[t], index[t]);
            cells[t] = attended(first + t, index[t], chosen + t * (S::kIdxBudget / 4), s);
        }
        if (!s.valid) return;
        parallel(n, [&](size_t t) {
            if (first + t >= full) y[t] = output(x[t], first + t, cells[t]);
        });
        for (size_t t = 0; t < n; ++t)
            if (!y[t].empty()) s.worst_output = std::max(s.worst_output, relative(out.subspan(t * H, H), y[t]));
    }

private:
    struct Hc { std::vector<float> norm, down, up, inject; };

    static Doubles mul(const std::vector<float>& w, const Doubles& x) {
        Doubles y(w.size() / x.size());
        for (size_t r = 0; r < y.size(); ++r) {
            const float* row = w.data() + r * x.size();
            double a = 0, b = 0;
            for (size_t c = 0; c + 1 < x.size(); c += 2) {
                a += row[c] * x[c];
                b += row[c + 1] * x[c + 1];
            }
            y[r] = a + b;
        }
        return y;
    }

    static Doubles rms(const Doubles& x, const std::vector<float>& gain) {
        Doubles y(x.size());
        for (size_t i = 0; i < x.size(); i += H) {
            double sum = 0;
            for (size_t j = i; j < i + H; ++j) sum += x[j] * x[j];
            const double inv = 1 / std::sqrt(sum / H + kEps);
            for (size_t j = i; j < i + H; ++j) y[j] = x[j] * inv * gain[j];
        }
        return y;
    }

    static Doubles hc_read(const Hc& hc, const Doubles& residual, Doubles& inject) {
        const Doubles xn = rms(residual, hc.norm);
        inject = mul(hc.inject, xn);
        Doubles lo = mul(hc.down, xn);
        for (auto& v : lo) v = silu(v / S::kHcCount);
        const Doubles gate = mul(hc.up, lo);
        Doubles mixed(H);
        for (uint32_t i = 0; i < R; ++i) mixed[i % H] += xn[i] * sigmoid(gate[i]) / S::kHcCount;
        return mixed;
    }

    static void hc_write(Doubles& residual, const Doubles& block, const Doubles& inject) {
        for (uint32_t i = 0; i < R; ++i) residual[i] += block[i % H] * 2 * sigmoid(inject[i / H] / S::kHcCount);
    }

    void ple_block(Doubles& residual, const float* ple) {
        const Doubles e(ple, ple + H);
        const Doubles key = rms(mul(ple_key_, e), norm_key_), value = mul(ple_value_, e);
        const Doubles query = rms(residual, norm_query_);
        Doubles gated(R);
        for (uint32_t c = 0; c < S::kHcCount; ++c) {
            const double s = std::inner_product(key.begin() + c * H, key.begin() + (c + 1) * H,
                                                query.begin() + c * H, 0.0) / std::sqrt(double(H));
            const double g = sigmoid(std::copysign(std::sqrt(std::max(std::abs(s), 1e-6)), s));
            for (uint32_t d = 0; d < H; ++d) gated[c * H + d] = value[d] * g;
        }
        ple_hist_.push_back(rms(gated, norm_conv_));
        for (uint32_t i = 0; i < R; ++i) {
            double sum = 0;
            for (size_t j = 0; j < 4 && j * 3 < ple_hist_.size(); ++j)
                sum += ple_hist_[ple_hist_.size() - 1 - j * 3][i] * ple_conv_[i * 4 + 3 - j];
            residual[i] += gated[i] + silu(sum);
        }
    }

    Doubles delta_net(const Doubles& x) {
        constexpr uint32_t D = S::kGdnHeadDim, K = S::kGdnKeyDim;
        conv_hist_.push_back(mul(qkv_, x));
        const Doubles z = mul(z_, x), alpha = mul(a_, x), beta = mul(b_, x);
        Doubles f(S::kGdnQkvDim), y(S::kGdnValDim);
        for (size_t c = 0; c < f.size(); ++c) {
            double sum = 0;
            for (size_t j = 0; j < 4 && j < conv_hist_.size(); ++j)
                sum += conv_hist_[conv_hist_.size() - 1 - j][c] * conv_[c * 4 + 3 - j];
            f[c] = silu(sum);
        }
        for (uint32_t c = 0; c < 2 * K; c += D) {
            const double norm = std::sqrt(std::inner_product(&f[c], &f[c] + D, &f[c], 0.0) + kEps);
            for (uint32_t d = 0; d < D; ++d) f[c + d] /= norm;
        }
        for (uint32_t h = 0; h < S::kGdnValHeads; ++h) {
            const double *q = &f[(h / 2) * D], *k = q + K;
            const double decay = std::exp(-std::exp(double(a_log_[h])) * std::log1p(std::exp(alpha[h] + bias_[h])));
            const double rate = sigmoid(beta[h]);
            double power = 0;
            for (uint32_t d = 0; d < D; ++d) {
                double* row = &state_[size_t(h * D + d) * D];
                const double delta = (f[2 * K + h * D + d] - decay * std::inner_product(row, row + D, k, 0.0)) * rate;
                for (uint32_t j = 0; j < D; ++j) row[j] = row[j] * decay + k[j] * delta;
                const double v = std::inner_product(row, row + D, q, 0.0) / std::sqrt(double(D));
                y[h * D + d] = v;
                power += v * v;
            }
            for (uint32_t d = 0; d < D; ++d)
                y[h * D + d] *= gamma_[d] / std::sqrt(power / D + kEps) * sigmoid(z[h * D + d]);
        }
        return mul(out_, y);
    }

    template <class F>
    static void parallel(size_t n, const F& f) {
        std::vector<std::thread> threads;
        for (size_t t = 1; t < n; ++t) threads.emplace_back([&f, t] { f(t); });
        f(0);
        for (auto& t : threads) t.join();
    }

    // Place of a token on the three RoPE axes, its position unless there are images.
    RopePos3D place(size_t pos) const { return places.empty() ? RopePos3D{int32_t(pos), int32_t(pos), int32_t(pos)} : places[pos]; }

    static void rotate(double* x, const std::vector<float>& gain, RopePos3D at) {
        const uint32_t D = uint32_t(gain.size());
        const double inv = 1 / std::sqrt(std::inner_product(x, x + D, x, 0.0) / D + kEps);
        for (uint32_t d = 0; d < D; ++d) x[d] *= inv * gain[d];
        for (uint32_t j = 0; j < 32; ++j) {
            const double angle = double(j % 3 == 0 ? at.t : j % 3 == 1 ? at.h : at.w) * std::pow(kTheta, -double(j) / 32), a = x[j], b = x[j + 32];
            x[j] = a * std::cos(angle) - b * std::sin(angle);
            x[j + 32] = a * std::sin(angle) + b * std::cos(angle);
        }
    }

    // GPU rounding errors can move a code this close to a tie to the other side.
    void round_kv(Doubles& x) {
        for (size_t i = 0; i < x.size(); i += 64) {
            double peak = 0;
            for (size_t j = i; j < i + 64; ++j) peak = std::max(peak, std::abs(x[j]));
            const double scale = round_half(peak / 127);
            for (size_t j = i; j < i + 64; ++j) {
                const double code = peak > 1e-30 ? x[j] * 127 / peak : 0;
                near_ties += std::abs(code - std::floor(code) - 0.5) < 5e-5;
                x[j] = scale * std::nearbyint(code);
            }
        }
    }

    Doubles attention(const Doubles& x) {
        const size_t pos = keys_.size();
        Doubles k = mul(a_, x), v = mul(b_, x);
        append(k, v, mul(index_, x));
        std::vector<uint32_t> all(pos + 1);  // the full layer reference stays within the dense budget
        std::iota(all.begin(), all.end(), 0u);
        return output(x, pos, all);
    }

    // Cache one token, and one index key for every fourth.
    void append(Doubles& k, Doubles& v, const Doubles& index) {
        constexpr uint32_t D = S::kQsaHeadDim, I = S::kIdxHeadDim;
        const size_t pos = keys_.size();
        for (uint32_t h = 0; h < S::kQsaKvHeads; ++h) rotate(&k[h * D], k_gain_, place(pos));
        round_kv(k);
        round_kv(v);
        keys_.push_back(k);
        values_.push_back(v);
        index_keys_.emplace_back(index.end() - I, index.end());
        if (index_keys_.size() == 4) {
            Doubles mean(I);
            for (const auto& key : index_keys_)
                for (uint32_t d = 0; d < I; ++d) mean[d] += key[d] / 4;
            rotate(mean.data(), index_k_gain_, place(pos - 3));
            blocks_.push_back(std::move(mean));
            index_keys_.clear();
        }
    }

    // Tokens seen from `pos`: all of them, or the GPU's blocks once checked
    // against a full sort of the scores, then the incomplete block.
    std::vector<uint32_t> attended(size_t pos, Doubles query, const uint32_t* chosen, Sparse& s) {
        constexpr uint32_t I = S::kIdxHeadDim;
        const uint32_t len = uint32_t(pos) + 1, tail = len % 4;
        std::vector<uint32_t> cells;
        if (len <= S::kIdxBudget) {
            cells.resize(len);
            std::iota(cells.begin(), cells.end(), 0u);
            return cells;
        }
        const uint32_t need = (S::kIdxBudget - tail) / 4, count = len / 4;
        Doubles score(count);
        for (uint32_t h = 0; h < S::kIdxQHeads; ++h) {
            rotate(&query[h * I], index_q_gain_, place(pos));
            for (uint32_t b = 0; b < count; ++b)
                score[b] += std::max(0.0, std::inner_product(&query[h * I], &query[h * I] + I, blocks_[b].begin(), 0.0));
        }
        std::vector<uint32_t> order(count);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
        std::vector<bool> wanted(count);
        for (uint32_t i = 0; i < need; ++i) wanted[order[i]] = true;
        const double limit = score[order[need - 1]];
        s.tied += need < count && score[order[need]] == limit;
        ++s.checked;
        for (uint32_t i = 0; i < need; ++i) {
            const uint32_t b = chosen[i];
            if (b >= count || (i && b <= chosen[i - 1])) {
                s.valid = false;
                return cells;
            }
            if (!wanted[b]) {
                ++s.swapped;
                s.worst_swap = std::max(s.worst_swap, (limit - score[b]) / score[order[0]]);
            }
            for (uint32_t j = 0; j < 4; ++j) cells.push_back(b * 4 + j);
        }
        for (uint32_t p = count * 4; p < len; ++p) cells.push_back(p);
        return cells;
    }

    Doubles output(const Doubles& x, size_t pos, const std::vector<uint32_t>& cells) const {
        constexpr uint32_t D = S::kQsaHeadDim;
        Doubles q = mul(qkv_, x), y(S::kQsaQDim);
        for (uint32_t h = 0; h < S::kQsaQHeads; ++h) {
            double* query = &q[h * 2 * D];
            rotate(query, q_gain_, place(pos));
            const uint32_t group = h / 8 * D;
            Doubles score(cells.size());
            for (size_t i = 0; i < cells.size(); ++i)
                score[i] = std::inner_product(query, query + D, &keys_[cells[i]][group], 0.0) / std::sqrt(double(D));
            const double top = *std::max_element(score.begin(), score.end());
            double total = 0;
            for (auto& s : score) total += s = std::exp(s - top);
            for (uint32_t d = 0; d < D; ++d) {
                double sum = 0;
                for (size_t i = 0; i < cells.size(); ++i) sum += score[i] * values_[cells[i]][group + d];
                y[h * D + d] = sum / total * sigmoid(query[D + d]);
            }
        }
        return mul(out_, y);
    }

    bool moe(Step& s, std::string& err) {
        const Doubles& x = s.mlp_mixed;
        const Doubles logits = mul(router_, x);
        std::array<uint32_t, S::kNumExperts> order;
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        double total = 0;
        for (uint32_t i = 0; i < S::kTopK; ++i) {
            s.ids[i] = order[i];
            total += s.weights[i] = std::exp(logits[order[i]] - logits[order[0]]);
        }
        std::vector<float> xf(H);
        std::transform(x.begin(), x.end(), xf.begin(), [](double v) { return float(v); });
        std::vector<float> routed(H);
        for (uint32_t i = 0; i < S::kTopK; ++i) {
            s.weights[i] /= total;
            auto& slot = experts_[s.ids[i]];
            if (slot.empty()) {
                slot.resize(S::kExpertSlotBytes);
                if (!Engine::read_expert(layer_, s.ids[i], read_, slot, err)) return false;
            }
            peak_hidden = std::max(peak_hidden, vulkan_expert_reference(slot.data(), xf.data(), float(s.weights[i]), routed.data()));
        }
        Doubles hidden = mul(gate_, x);
        const Doubles up = mul(up_, x);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = silu(hidden[i]) * up[i];
        s.moe_out = mul(down_, hidden);
        const double g = sigmoid(mul(scalar_, x)[0]);
        for (uint32_t d = 0; d < H; ++d) s.moe_out[d] = s.moe_out[d] * g + routed[d];
        return true;
    }

    uint32_t layer_{0};
    bool qsa_{false};
    Engine::Reader read_;
    std::array<Hc, 2> hc_;
    std::vector<float> qkv_, z_, a_, b_, out_, conv_, bias_, a_log_, gamma_, q_gain_, k_gain_;
    std::vector<float> index_, index_q_gain_, index_k_gain_;
    std::vector<float> router_, gate_, up_, down_, scalar_;
    std::vector<float> ple_key_, ple_value_, ple_conv_, norm_conv_, norm_key_, norm_query_;
    std::map<uint32_t, std::vector<uint8_t>> experts_;
    std::vector<Doubles> conv_hist_, ple_hist_, keys_, values_, index_keys_, blocks_;
    Doubles state_;
};

struct Inputs {
    std::vector<float> residual, ple;
    Inputs(uint32_t n, uint32_t seed) : residual(size_t(n) * R), ple(size_t(n) * H) {
        std::mt19937 rng(seed);
        for (auto* v : {&residual, &ple})
            for (auto& f : *v) f = float(int(rng() % 65537) - 32768) / 32768.0f;
    }
};

// Restart one layer at position zero, feed the tokens in windows and check
// every traced result against the CPU. `out` receives the GPU residual.
bool compare(Engine& engine, Reference& ref, uint32_t layer, std::span<const float> input,
             std::span<const float> embeddings, uint32_t window, std::vector<float>& out) {
    const uint32_t tokens = uint32_t(input.size() / R);
    const bool has_ple = layer == S::kPleLayerIndex;
    std::array<double, 5> worst{};
    double weight_error = 0;
    out.assign(input.begin(), input.end());
    ref.reset();
    ref.near_ties = 0;
    for (uint32_t pos = 0; pos < tokens; pos += window) {
        const uint32_t n = std::min(window, tokens - pos);
        const auto x = std::span(out).subspan(size_t(pos) * R, size_t(n) * R);
        const auto ple = embeddings.subspan(size_t(pos) * H, has_ple ? size_t(n) * H : 0);
        Engine::Trace trace;
        std::string err;
        if (!engine.forward(layer, 1, pos, x, ple, err, &trace)) {
            std::fprintf(stderr, "Layer %u forward failed: %s\n", layer, err.c_str());
            return false;
        }
        for (uint32_t t = 0; t < n; ++t) {
            const auto start = input.begin() + size_t(pos + t) * R;
            Doubles residual(start, start + R);
            Step s;
            if (!ref.step(residual, embeddings.data() + size_t(pos + t) * H, s, err)) {
                std::fprintf(stderr, "Layer %u reference failed: %s\n", layer, err.c_str());
                return false;
            }
            for (uint32_t k = 0; k < S::kTopK; ++k) {
                if (trace.routes[t].ids[k] != s.ids[k]) {
                    std::fprintf(stderr, "Expert mismatch layer=%u token=%u rank=%u GPU=%u CPU=%u\n", layer, pos + t, k,
                                 trace.routes[t].ids[k], s.ids[k]);
                    return false;
                }
                weight_error = std::max(weight_error, std::abs(trace.routes[t].weights[k] - s.weights[k]));
            }
            auto row = [&](std::span<const float> v, uint32_t width) { return v.subspan(size_t(t) * width, width); };
            const double errors[] = {relative(row(trace.attn_mixed, H), s.attn_mixed),
                                     relative(row(trace.attn_out, H), s.attn_out),
                                     relative(row(trace.mlp_mixed, H), s.mlp_mixed),
                                     relative(row(trace.moe_out, H), s.moe_out), relative(row(x, R), residual)};
            for (size_t i = 0; i < worst.size(); ++i) worst[i] = std::max(worst[i], errors[i]);
            if (n <= Engine::kDraftBlock || t + 1 == n) ref.round_state();
        }
    }
    std::printf("Layer %u tokens=%u window=%u top8_ids=exact weight_max_abs=%.3g max_token_L2: attn_in=%.3g "
                "attn_out=%.3g mlp_in=%.3g moe_out=%.3g residual=%.3g int8_ties=%u\n", layer, tokens, window, weight_error,
                worst[0], worst[1], worst[2], worst[3], worst[4], ref.near_ties);
    // Only the routed experts use FP16 arithmetic. In QSA, a single INT8 code
    // that lands on the other side of a tie shifts every later result.
    const double slack = ref.near_ties ? 10 : 1;
    return weight_error < 1e-5 * slack && worst[0] < 1e-6 && worst[1] < (ref.near_ties ? 1e-3 : 1e-4) &&
           worst[2] < 1e-4 * slack && worst[3] < 3e-3 && worst[4] < 1e-3;
}

// Every short window must give the bits of single tokens, whichever kernels it uses.
bool check_short_windows(Engine& engine, uint32_t first, uint32_t count) {
    constexpr uint32_t n = 40;
    const Inputs text(n, 7171);
    const bool has_ple = first <= S::kPleLayerIndex && first + count > S::kPleLayerIndex;
    std::vector<float> single;
    for (uint32_t window = 1; window <= Engine::kDraftBlock; ++window) {
        std::vector<float> x = text.residual;
        std::string err;
        for (uint32_t t = 0; t < n; t += window) {
            const uint32_t k = std::min(window, n - t);
            if (!engine.forward(first, count, t, std::span(x).subspan(size_t(t) * R, size_t(k) * R),
                                std::span(text.ple).subspan(size_t(t) * H, has_ple ? size_t(k) * H : 0), err)) {
                std::fprintf(stderr, "Window of %u tokens failed: %s\n", window, err.c_str());
                return false;
            }
        }
        if (window == 1) single = x;
        if (x != single) {
            std::fprintf(stderr, "Windows of %u tokens and of one differ\n", window);
            return false;
        }
    }
    std::printf("Layers %u-%u windows of 1 to %u tokens bit-exact PASS\n", first, first + count - 1, Engine::kDraftBlock);
    return true;
}

bool load_experts(Engine& engine, uint32_t layer, const Engine::Reader& read, uint32_t first, std::string& err) {
    std::vector<uint8_t> slot(S::kExpertSlotBytes);
    for (uint32_t id = first; id < S::kNumExperts; ++id)
        if (!Engine::read_expert(layer, id, read, slot, err) || !engine.load_expert(layer, id, slot, err)) return false;
    return true;
}

// One long window and full GPU passes must give the same bits. So must the short
// windows checked against the reference, unless GDN rounds its state after each.
bool check_windows(Engine& engine, uint32_t first, uint32_t count) {
    constexpr uint32_t n = 5 * Engine::kMaxBatch + 5;
    const Inputs text(n, 6060);
    const bool has_ple = first <= S::kPleLayerIndex && first + count > S::kPleLayerIndex;
    bool gdn = false;
    for (uint32_t i = first; i < first + count; ++i) gdn = gdn || !S::is_qsa_layer(i);
    std::vector<float> whole;
    for (const uint32_t window : {n, Engine::kMaxBatch, gdn ? Engine::kMaxBatch : B}) {
        std::vector<float> x = text.residual;
        std::string err;
        for (uint32_t t = 0; t < n; t += window) {
            const uint32_t k = std::min(window, n - t);
            if (!engine.forward(first, count, t, std::span(x).subspan(size_t(t) * R, size_t(k) * R),
                                std::span(text.ple).subspan(size_t(t) * H, has_ple ? size_t(k) * H : 0), err)) {
                std::fprintf(stderr, "Window of %u tokens failed: %s\n", window, err.c_str());
                return false;
            }
        }
        if (whole.empty()) whole = x;
        if (x != whole) {
            std::fprintf(stderr, "Windows of %u and %u tokens differ\n", n, window);
            return false;
        }
    }
    std::printf("Layers %u-%u windows of %u and %u tokens bit-exact PASS\n", first, first + count - 1, n,
                gdn ? Engine::kMaxBatch : B);
    return true;
}

bool check_synthetic(Vulkan& gpu) {
    constexpr uint32_t tokens = B + 5, hosted = S::kNumExperts / 2;
    const Engine::Reader read = synthetic;
    std::string err;
    std::vector<uint8_t> host(hosted * S::kExpertSlotBytes);  // outlives the engine
    Engine engine;  // half of the layer 3 experts go through the cache
    std::array<Reference, 3> refs;  // layers 1 (PLE + GDN), 2 (GDN), 3 (QSA)
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return false;
    };
    if (!engine.init(gpu, err)) return fail("Vulkan layer init failed");
    for (uint32_t i = 0; i < 3; ++i)
        if (!engine.load_layer(i + 1, read, err) || !refs[i].load(gpu, i + 1, read, err)) return fail("Loading layers failed");
    if (!load_experts(engine, 1, read, 0, err) || !load_experts(engine, 2, read, 0, err) ||
        !load_experts(engine, 3, read, hosted, err)) return fail("Loading experts failed");
    if (engine.init_expert_cache(Engine::kMinCacheSlots - 1, err) ||
        !engine.init_expert_cache(Engine::kMinCacheSlots, err) || engine.init_expert_cache(Engine::kMinCacheSlots, err))
        return fail("Expert cache size check failed");
    const Inputs in(tokens, 4040);
    std::vector<float> x(in.residual.begin(), in.residual.begin() + size_t(B) * R);
    const auto ple = std::span(in.ple).first(size_t(B) * H);
    if (engine.forward(3, 1, 0, x, {}, err)) return fail("Missing experts accepted");
    for (uint32_t id = 0; id < hosted; ++id) {
        const auto slot = std::span(host).subspan(id * S::kExpertSlotBytes, S::kExpertSlotBytes);
        if (!Engine::read_expert(3, id, read, slot, err) || !engine.set_host_expert(3, id, slot, err))
            return fail("Host experts failed");
    }
    if (engine.forward(1, 1, 5, x, ple, err) || engine.forward(1, 1, 0, x, {}, err) ||
        engine.forward(2, 1, 0, x, ple, err) || engine.forward(0, 2, 0, x, ple, err) ||
        engine.forward(3, S::kNumLayers, 0, x, {}, err) || engine.forward(2, 1, 0, std::span(x).subspan(1), {}, err) ||
        engine.load_layer(1, read, err) || !std::equal(x.begin(), x.end(), in.residual.begin()))
        return fail("Invalid layer request accepted");

    // Each layer starts from the residual the GPU produced for the previous one.
    std::vector<float> split = in.residual, single;
    for (uint32_t i = 0; i < 3; ++i) {
        const std::vector<float> input = split;
        if (!compare(engine, refs[i], i + 1, input, in.ple, 1, single) ||
            !compare(engine, refs[i], i + 1, input, in.ple, B, split)) return false;
    }
    // The same layers without returning to the host must match bit for bit.
    auto chain = [&](std::vector<float>& y, uint32_t& submissions) {
        y = in.residual;
        const auto all = std::span(y);
        if (!engine.forward(1, 3, 0, all.first(size_t(B) * R), ple, err)) return false;
        submissions = engine.last_submissions();
        return engine.forward(1, 3, B, all.subspan(size_t(B) * R), std::span(in.ple).subspan(size_t(B) * H), err);
    };
    std::vector<float> streamed, resident;
    uint32_t streamed_submissions = 0, resident_submissions = 0;
    if (!chain(streamed, streamed_submissions)) return fail("Streamed chain failed");
    std::vector<uint8_t> slot(S::kExpertSlotBytes);
    for (uint32_t id = 0; id < hosted; ++id)
        if (!Engine::read_expert(3, id, read, slot, err) || !engine.load_expert(3, id, slot, err))
            return fail("Promoting experts failed");
    if (!chain(resident, resident_submissions) || resident_submissions != 1) return fail("Resident chain failed");
    if (streamed != split || resident != split) return fail("Chained, split and streamed layers differ");
    if (!check_windows(engine, 1, 3) || !check_short_windows(engine, 1, 3)) return false;
    std::printf("Layers 1-3 chained=split=streamed bit-exact, submissions resident=1 streamed=%u, VRAM %.0f MiB PASS\n",
                streamed_submissions, double(engine.vram_bytes()) / (1 << 20));

    const Inputs timed(Engine::kMaxBatch, 4042);
    for (const uint32_t n : {1u, Engine::kMaxBatch}) {
        const uint32_t rounds = n == 1 ? 32 : S::kIdxBudget / Engine::kMaxBatch / 2;
        std::vector<float> y(timed.residual.begin(), timed.residual.begin() + size_t(n) * R);
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < rounds; ++i)
            if (!engine.forward(1, 3, i * n, y, std::span(timed.ple).first(size_t(n) * H), err)) return fail("Timed run failed");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::printf("Layers 1-3 resident, tokens=%u: %.3f ms per layer\n", n, ms / rounds / 3);
    }
    return true;
}

// Hidden values that FP16 sums cannot hold without scaling, with the kernels for
// few tokens and for many.
bool check_loud_experts(Vulkan& gpu) {
    const Engine::Reader read = synthetic_loud;
    std::string err;
    Engine engine;
    Reference ref;
    if (!engine.init(gpu, err) || !engine.load_layer(2, read, err) || !ref.load(gpu, 2, read, err) ||
        !load_experts(engine, 2, read, 0, err)) {
        std::fprintf(stderr, "Loading loud experts failed: %s\n", err.c_str());
        return false;
    }
    const Inputs in(B, 5151);
    std::vector<float> out;
    if (!compare(engine, ref, 2, in.residual, in.ple, 1, out) || !compare(engine, ref, 2, in.residual, in.ple, B, out)) return false;
    std::printf("Experts with hidden values up to %.0f %s\n", ref.peak_hidden, ref.peak_hidden > 11000 ? "PASS" : "are too quiet");
    return ref.peak_hidden > 11000;  // times a weight of 6, more than FP16 holds
}

// Layer 3 past the dense attention budget: block choice for every token, and
// attention output around the 2048-token boundary and at the end. With
// `images`, most tokens have the places of image patches.
bool check_sparse(Vulkan& gpu, const Engine::Reader& read, uint32_t tokens, bool images = false) {
    constexpr uint32_t layer = 3, budget = S::kIdxBudget;
    std::string err;
    Engine engine;
    Reference ref;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return false;
    };
    if (tokens < budget + 64 || tokens % 4 || engine.init(gpu, err, 1e-6f, 1e7, Engine::kMaxContext + 4) ||
        engine.init(gpu, err, 1e-6f, 1e7, budget + 2)) return fail("Invalid context accepted");
    err.clear();
    if (!engine.init(gpu, err, 1e-6f, 1e7, tokens) || !engine.load_layer(layer, read, err) ||
        !ref.load(gpu, layer, read, err) || !load_experts(engine, layer, read, 0, err)) return fail("Loading layer 3 failed");

    if (images) {
        extensa::models::qwen4_moe::VisionConfig cfg;
        std::vector<int32_t> ids(tokens, 1);
        const std::vector<extensa::models::qwen4_moe::ImageGridTHW> grids{{1, 24, 42}, {1, 66, 40}, {1, 16, 16}};
        size_t at = 23;
        for (const auto& g : grids) {  // three images between a few words
            std::fill_n(ids.begin() + at, g.merged_tokens(), cfg.image_token_id);
            at += g.merged_tokens() + 41;
        }
        int32_t delta = 0;
        if (at > budget + 64 || !compute_mrope_positions(ids, grids, cfg, ref.places, delta, err)) return fail("Placing the images failed");
    }
    const auto rope = [&](uint32_t pos, uint32_t n) { return images ? std::span<const RopePos3D>(ref.places).subspan(pos, n) : std::span<const RopePos3D>{}; };

    // Windows of 16 leave the dense range in the middle of a window. The second
    // pass goes one token at a time from there and must agree.
    std::vector<float> boundary;
    double seconds = 0;
    for (const uint32_t window : {B, 1u}) {
        const uint32_t end = window == B ? tokens : budget + 64;
        std::vector<float> outputs;
        Reference::Sparse s;
        for (uint32_t pos = 0, n; pos < end; pos += n) {
            n = std::min(pos == 0 ? 9u : pos + B <= budget - 16 ? B : window, end - pos);
            Inputs in(n, 7000 + pos);
            if (window == 1)  // the same inputs, whatever the windows
                for (uint32_t start = 9; start <= pos; start += B)
                    if (pos < start + B) {
                        const Inputs whole(std::min(B, tokens - start), 7000 + start);
                        std::copy_n(whole.residual.begin() + size_t(pos - start) * R, size_t(n) * R, in.residual.begin());
                    }
            Engine::Trace trace;
            const auto start = std::chrono::steady_clock::now();
            if (!engine.forward(layer, 1, pos, in.residual, {}, err, &trace, {}, false, rope(pos, n))) return fail("Sparse forward failed");
            if (window == B && pos + n == end)
                seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            for (uint32_t t = 0; t < n; ++t)
                if (pos + t >= budget - 16 && pos + t < budget + 64)
                    outputs.insert(outputs.end(), trace.attn_out.begin() + size_t(t) * H, trace.attn_out.begin() + size_t(t + 1) * H);
            if (window == B) {
                const bool boundary_window = pos + n > budget - 16 && pos < budget + 64;
                ref.attend(trace.attn_mixed, trace.blocks.data(), trace.attn_out, boundary_window || pos + 32 >= end ? 0 : UINT32_MAX, s);
                if (!s.valid) return fail("Selected blocks are not ascending");
            }
        }
        if (window == B) {
            boundary = std::move(outputs);
            std::printf("QSA indexer %stokens=%u selections=%u swapped_blocks=%u worst_gap=%.3g tied=%u attn_out=%.3g "
                        "last window %.2f ms\n", images ? "with images " : "", tokens, s.checked, s.swapped, s.worst_swap, s.tied, s.worst_output, 1e3 * seconds);
            if (s.checked != tokens - budget || s.worst_swap > 2e-6 || s.worst_output > 5e-4) return fail("Sparse attention differs");
        } else {
            if (outputs.size() != boundary.size()) return fail("Sparse windows differ in length");
            double worst = 0;
            for (size_t t = 0; t < outputs.size(); t += H) {
                double diff = 0, norm = 0;
                for (size_t i = t; i < t + H; ++i) {
                    diff += (double(outputs[i]) - boundary[i]) * (double(outputs[i]) - boundary[i]);
                    norm += double(boundary[i]) * boundary[i];
                }
                worst = std::max(worst, std::sqrt(diff / norm));
            }
            std::printf("QSA indexer window=1 against window=%u: attn_out=%.3g\n", B, worst);
            if (!(worst < 5e-4)) return fail("Sparse attention depends on the window size");
        }
    }
    std::string unused;
    std::vector<float> x(R);
    for (uint32_t pos = budget + 64; pos < tokens; pos += std::min(B, tokens - pos)) {
        std::vector<float> rest(size_t(std::min(B, tokens - pos)) * R, 0.5f);
        if (!engine.forward(layer, 1, pos, rest, {}, err, nullptr, {}, false, rope(pos, uint32_t(rest.size() / R)))) return fail("Filling the context failed");
    }
    if (engine.forward(layer, 1, tokens, x, {}, unused)) return fail("Context overflow accepted");
    if (engine.forward(layer, 1, 0, x, {}, unused, nullptr, {}, false, std::vector<RopePos3D>(2))) return fail("Wrong number of places accepted");
    std::puts("QSA sparse attention PASS");
    return true;
}

// Layers 2 and 3 with every expert behind a cache for half of them, first
// from host memory, then from a safetensors file. Sixteen payloads are shared
// by the 512 experts to keep the file small.
bool check_cache(Vulkan& gpu) {
    constexpr uint32_t layers[] = {2, 3}, payloads = 16, windows = 24, T = 20;
    const Engine::Reader read = synthetic;
    std::string err;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return false;
    };
    std::vector<uint8_t> slots(payloads * S::kExpertSlotBytes);
    const auto slot = [&](uint32_t id) {
        return std::span(slots).subspan(id * 7 % payloads * S::kExpertSlotBytes, S::kExpertSlotBytes);
    };
    std::string header = "{", body;
    for (uint32_t i = 0; i < payloads; ++i) {
        if (!Engine::read_expert(3, i, read, slot(i), err)) return fail("Synthetic expert failed");
    }
    const char* names[] = {"gate_proj", "up_proj", "down_proj"};
    const uint64_t offs[] = {S::kGateDataOff, S::kUpDataOff, S::kDownDataOff};
    for (uint32_t e = 0; e < 2 * S::kNumExperts; ++e) {
        const uint32_t id = e % S::kNumExperts;
        for (uint32_t k = 0; k < 3; ++k) {
            const uint64_t at = id * 7 % payloads * S::kExpertSlotBytes;
            const std::string name = "\"model.language_model.layers." + std::to_string(layers[e / S::kNumExperts]) + ".mlp.experts." + std::to_string(id) + "." + names[k];
            auto entry = [&](const char* suffix, const char* type, uint64_t off, uint64_t bytes, uint64_t count) {
                header += (header.size() > 1 ? "," : "") + name + suffix + "\":{\"dtype\":\"" + type + "\",\"shape\":[" +
                          std::to_string(count) + "],\"data_offsets\":[" + std::to_string(at + off) + "," +
                          std::to_string(at + off + bytes) + "]}";
            };
            entry(".weight", "U8", offs[k], S::kGateDataBytes, S::kGateDataBytes);
            entry(".weight_scale", "U8", offs[k] + S::kGateDataBytes, S::kGateScaleBytes, S::kGateScaleBytes);
            entry(".weight_scale_2", "F32", S::kMetaOff + (1 + 2 * k) * sizeof(float), sizeof(float), 1);
        }
    }
    header += "}";
    namespace fs = std::filesystem;
    struct TempDir {
        fs::path path = fs::temp_directory_path() / ("extensa-vk-cache-" + std::to_string(std::random_device{}()));
        ~TempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } dir;
    std::error_code ec;
    fs::create_directories(dir.path, ec);
    {
        std::ofstream f(dir.path / "model.safetensors", std::ios::binary);
        const uint64_t n = header.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(header.data(), std::streamsize(n));
        f.write(reinterpret_cast<const char*>(slots.data()), std::streamsize(slots.size()));
        if (!f) return fail("Writing the temporary safetensors file failed");
    }
    extensa::SafeTensorsArchive archive;  // closed before the directory is removed
    if (!archive.open(dir.path.string(), err)) return fail("Opening the temporary archive failed");

    const Inputs in(windows * T, 5151);
    std::vector<float> want = in.residual;
    std::vector<float> reference = in.residual;
    std::vector<std::vector<Engine::Route>> routes;
    const auto window = [](std::vector<float>& v, uint32_t w) { return std::span(v).subspan(size_t(w) * T * R, size_t(T) * R); };
    // Run the resident reference in its own scope so 8 GB cards do not hold 6 engines in VRAM at once.
    {
        Engine resident;
        if (!resident.init(gpu, err) || !resident.load_layer(2, read, err) || !resident.load_layer(3, read, err))
            return fail("Cache layer failed");
        for (const uint32_t layer : layers)
            for (uint32_t id = 0; id < S::kNumExperts; ++id)
                if (!resident.load_expert(layer, id, slot(id), err)) return fail("Cache experts failed");
        for (uint32_t w = 0; w < windows; ++w)
            for (const uint32_t layer : layers) {
                Engine::Trace trace;
                if (!resident.forward(layer, 1, w * T, window(want, w), {}, err, &trace)) return fail("Resident reference failed");
                routes.push_back(trace.routes);
            }
        for (uint32_t at = 0, i = 0; at < windows * T; ++i) {
            const uint32_t n = std::min(i % 6 == 5 ? T : 1 + i % 8, windows * T - at);
            if (!resident.forward(2, 2, at, std::span(reference).subspan(size_t(at) * R, size_t(n) * R), {}, err))
                return fail("Second level reference failed");
            at += n;
        }
    }

    uint64_t lookups = 0, misses = 0;
    std::vector<uint64_t> cached_uses;
    {
        Engine cached;
        if (!cached.init(gpu, err) || !cached.load_layer(2, read, err) || !cached.load_layer(3, read, err))
            return fail("Cache layer failed");
        for (const uint32_t layer : layers)
            for (uint32_t id = 0; id < S::kNumExperts; ++id)
                if (!cached.set_host_expert(layer, id, slot(id), err)) return fail("Cache experts failed");
        std::vector<float> y(R, 0.5f);
        if (cached.forward(3, 1, 0, y, {}, err)) return fail("Host experts accepted without a cache");
        if (!cached.init_expert_cache(Engine::kMinCacheSlots, err) || cached.set_expert_files(4, archive, err))
            return fail("Missing expert tensors accepted");

        // The model of the cache: same scores, evaluated directly in double precision.
        // A window ages the others by 16 tokens at most. Its own uses decay from
        // token to token, down to their average.
        const double average = (1 - std::pow(0.96, T)) / (T * (1 - 0.96));
        std::map<uint32_t, double> value;
        std::map<uint32_t, bool> held;
        for (const bool files : {false, true}) {
            if (files && (!cached.set_expert_files(2, archive, err) || !cached.set_expert_files(3, archive, err)))
                return fail("Expert files failed");
            if (files) held.clear();
            std::vector<float> got = in.residual;
            for (uint32_t i = 0; i < 2 * windows; ++i) {
                const uint32_t w = i / 2, layer = layers[i % 2];
                if (!cached.forward(layer, 1, w * T, window(got, w), {}, err))
                    return fail("Cached forward failed");
                std::map<uint32_t, bool> needed;
                for (auto& [id, v] : value) v *= std::pow(0.96, std::min(T, 16u));
                for (uint32_t t = 0; t < T; ++t)
                    for (const uint32_t expert : routes[i][t].ids) {
                        const uint32_t id = layer * S::kNumExperts + expert;
                        value[id] += std::max(average, std::pow(0.96, T - 1 - t));
                        needed[id] = true;
                    }
                lookups += needed.size();
                uint32_t absent = 0;
                for (const auto& [id, unused] : needed) absent += !held.contains(id);
                misses += absent;
                for (uint32_t excess = uint32_t(std::max<size_t>(held.size() + absent, Engine::kMinCacheSlots)) -
                                       Engine::kMinCacheSlots; excess; --excess) {
                    auto victim = held.end();
                    for (auto it = held.begin(); it != held.end(); ++it)
                        if (!needed.contains(it->first) &&
                            (victim == held.end() || value[it->first] < value[victim->first] * (1 - 1e-9)))
                            victim = it;
                    held.erase(victim);
                }
                for (const auto& [id, unused] : needed) held[id] = true;
            }
            if (got != want) return fail("Cached and resident layers differ");
            const auto stats = cached.cache_stats();
            if (stats.lookups != lookups || stats.misses != misses || (stats.file_bytes != 0) != files) {
                std::fprintf(stderr, "Cache decisions differ: lookups %llu/%llu misses %llu/%llu\n",
                             (unsigned long long)stats.lookups, (unsigned long long)lookups,
                             (unsigned long long)stats.misses, (unsigned long long)misses);
                return false;
            }
        }
        if (misses <= 4 * S::kNumExperts) return fail("The cache test never reloaded an evicted expert");
        cached_uses.assign(cached.expert_uses().begin(), cached.expert_uses().end());
    }

    // A new cache filled from these uses holds the most used experts.
    std::vector<uint64_t> count(S::kTotalExperts);
    for (size_t i = 0; i < routes.size(); ++i)
        for (uint32_t t = 0; t < T; ++t)
            for (const uint32_t id : routes[i][t].ids) count[layers[i % 2] * S::kNumExperts + id] += 2;
    if (!std::ranges::equal(cached_uses, count)) return fail("Expert uses are wrong");
    std::vector<float> uses(count.size());
    std::ranges::transform(count, uses.begin(), [](uint64_t n) { return float(n); });
    std::vector<uint32_t> order(S::kTotalExperts);
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::stable_sort(order, [&](uint32_t a, uint32_t b) { return uses[a] > uses[b]; });
    uint32_t loaded = 0, total = 0, steps = 0, absent = 0;
    {
        Engine warmed;
        if (!warmed.init(gpu, err) || !warmed.load_layer(2, read, err) || !warmed.load_layer(3, read, err) ||
            !warmed.set_expert_files(2, archive, err) || !warmed.set_expert_files(3, archive, err) ||
            warmed.expect_experts(uses, err) || !warmed.init_expert_cache(Engine::kMinCacheSlots, err))
            return fail("Preload setup failed");
        uses[0] = NAN;
        if (warmed.expect_experts(uses, err)) return fail("Invalid expert uses accepted");
        uses[0] = 0;
        if (!warmed.expect_experts(uses, err)) return fail("Expert uses refused");
        do {
            if (!warmed.preload_experts(loaded, err)) return fail("Preload failed");
            total += loaded;
            ++steps;
        } while (loaded);
        std::vector<float> got = in.residual;
        for (uint32_t id = 0; id < S::kNumExperts; ++id) {
            const uint32_t e = layers[0] * S::kNumExperts + id;
            const bool needed = std::ranges::any_of(routes[0], [&](const auto& r) { return std::ranges::count(r.ids, id) > 0; });
            absent += needed && std::ranges::find(order.begin(), order.begin() + Engine::kMinCacheSlots, e) == order.begin() + Engine::kMinCacheSlots;
        }
        if (total != Engine::kMinCacheSlots || steps < 3 || !warmed.forward(2, 1, 0, window(got, 0), {}, err) ||
            warmed.cache_stats().misses != absent || warmed.expect_experts(uses, err)) return fail("Preloaded experts are wrong");
        for (uint32_t i = 1; i < 2 * windows; ++i)
            if (!warmed.forward(layers[i % 2], 1, i / 2 * T, window(got, i / 2), {}, err)) return fail("Forward after preload failed");
        if (got != want) return fail("Preloaded and resident layers differ");
    }

    // With a second level in host memory, the same VRAM misses need fewer reads.
    // Long windows and short ones, which run as one stream, take turns.
    constexpr uint32_t ram = 128;
    uint32_t short_windows = 0;
    Engine::CacheStats b{};
    {
        Engine plain, tiered;
        for (auto* e : {&plain, &tiered})
            if (!e->init(gpu, err) || !e->load_layer(2, read, err) || !e->load_layer(3, read, err) ||
                !e->set_expert_files(2, archive, err) || !e->set_expert_files(3, archive, err) ||
                !e->init_expert_cache(Engine::kMinCacheSlots, err, e == &tiered ? ram : 0) || !e->expect_experts(uses, err))
                return fail("Second level setup failed");
        uint32_t both = 0;
        do {
            if (!tiered.preload_experts(loaded, err)) return fail("Second level preload failed");
            both += loaded;
        } while (loaded);
        do {
            if (!plain.preload_experts(loaded, err)) return fail("Preload failed");
        } while (loaded);
        if (both != Engine::kMinCacheSlots + ram || tiered.ram_bytes() != ram * S::kExpertSlotBytes)
            return fail("Second level size is wrong");
        std::vector<float> one_level = in.residual, two_levels = in.residual;
        for (uint32_t at = 0, i = 0; at < windows * T; ++i) {
            const uint32_t n = std::min(i % 6 == 5 ? T : 1 + i % 8, windows * T - at);
            const auto part = [&](std::vector<float>& v) { return std::span(v).subspan(size_t(at) * R, size_t(n) * R); };
            if (!plain.forward(2, 2, at, part(one_level), {}, err) ||
                !tiered.forward(2, 2, at, part(two_levels), {}, err)) return fail("Second level forward failed");
            short_windows += n <= 8;
            at += n;
        }
        const auto a = plain.cache_stats();
        b = tiered.cache_stats();
        if (one_level != reference || two_levels != reference) return fail("Second level changes the result");
        if (a.lookups != b.lookups || a.misses != b.misses || a.ram_hits || !b.ram_hits || b.file_bytes >= a.file_bytes)
            return fail("Second level decisions are wrong");
    }

    // Part of the cache can go to another program and come back, between any two windows.
    Engine lender;
    constexpr uint32_t roomy = 700;
    if (!lender.init(gpu, err) || !lender.load_layer(2, read, err) || !lender.load_layer(3, read, err) ||
        !lender.set_expert_files(2, archive, err) || !lender.set_expert_files(3, archive, err) ||
        !lender.init_expert_cache(roomy, err, ram) || !lender.expect_experts(uses, err)) return fail("Lender setup failed");
    const auto preload = [&](uint32_t& sum) {
        sum = 0;
        do {
            if (!lender.preload_experts(loaded, err)) return false;
            sum += loaded;
        } while (loaded);
        return true;
    };
    uint32_t whole = 0, again = 0, loans = 0;
    if (!preload(whole)) return fail("Lender preload failed");
    const uint64_t vram = lender.vram_bytes();
    std::vector<float> changing = in.residual;
    uint64_t lent = 0, most = 0;
    for (uint32_t at = 0, i = 0; at < windows * T; ++i) {
        const uint32_t n = std::min(i % 6 == 5 ? T : 1 + i % 8, windows * T - at);
        if (i % 3 == 1) {
            if (!lender.lend(i % 2 ? ~0ull : 1, lent, err) || !lent || lent != lender.lent_bytes() ||
                lender.vram_bytes() != vram - lent) return fail("Lending failed");
            most = std::max(most, lent);
            ++loans;
        } else if (i % 3 == 0) {
            if (!lender.lend(0, lent, err) || lent || lender.vram_bytes() != vram || !preload(again)) return fail("Taking back failed");
        }
        if (!lender.forward(2, 2, at, std::span(changing).subspan(size_t(at) * R, size_t(n) * R), {}, err)) return fail("Forward with lent memory failed");
        at += n;
    }
    if (changing != reference) return fail("Lending changes the result");
    const uint64_t before = lender.cache_stats().misses;
    if (!lender.lend(~0ull, lent, err) || !lender.lend(0, lent, err) || !preload(again) || !again) return fail("Second preload failed");
    if (!lender.forward(2, 2, 0, std::span(changing).first(size_t(T) * R), {}, err) || lender.cache_stats().misses != before)
        return fail("Experts did not come back");
    std::printf("Lent up to %llu MiB of the cache %u times, %u experts came back, bit-exact PASS\n", (unsigned long long)(most >> 20), loans, again);
    std::printf("Host memory level of %u experts: %u streams, %llu of %llu misses served, bit-exact PASS\n", ram, short_windows,
                (unsigned long long)b.ram_hits, (unsigned long long)b.misses);
    std::printf("Preload of %u experts in %u steps, first window misses=%u as expected, bit-exact PASS\n", total, steps, absent);
    std::printf("Expert cache slots=%u lookups=%llu misses=%llu, host and safetensors bit-exact, evictions as modelled PASS\n",
                Engine::kMinCacheSlots, (unsigned long long)lookups, (unsigned long long)misses);
    return true;
}

// Real layers 0-4 with every expert read from disk on demand.
bool check_cache_archive(Vulkan& gpu, const char* dir, uint32_t slots) {
    constexpr uint32_t layers = 5, tokens = 96;
    extensa::SafeTensorsArchive archive;
    std::string err;
    Engine cached, resident;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return false;
    };
    if (!archive.open(dir, err) || !cached.init(gpu, err) || !resident.init(gpu, err) ||
        !cached.init_expert_cache(slots, err)) return fail("Cache init failed");
    const auto read = Engine::safetensors(archive);
    for (uint32_t i = 0; i < layers; ++i)
        if (!cached.load_layer(i, read, err) || !cached.set_expert_files(i, archive, err) ||
            !resident.load_layer(i, read, err)) return fail("Loading layers failed");
    const Inputs in(tokens, 4040);
    std::vector<float> want;
    auto run = [&](Engine& e, const char* name) {
        std::vector<float> x = in.residual;
        const auto before = e.cache_stats();
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t t = 0; t < tokens; ++t)
            if (!e.forward(0, layers, t, std::span(x).subspan(size_t(t) * R, R), std::span(in.ple).subspan(size_t(t) * H, H), err))
                return fail(name);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const auto after = e.cache_stats();
        const uint64_t lookups = after.lookups - before.lookups, misses = after.misses - before.misses;
        const double load = after.load_ms - before.load_ms;
        std::printf("%-22s %.3f ms per layer and token, hits %.1f%%, %llu misses, %.2f ms of reading per miss\n", name,
                    ms / tokens / layers, lookups ? 100.0 * double(lookups - misses) / double(lookups) : 100.0,
                    (unsigned long long)misses, misses ? load / double(misses) : 0.0);
        if (want.empty()) want = x;
        if (x != want) return fail("Cached and resident layers differ");
        return true;
    };
    // The cache goes first so that loading the reference does not warm the OS cache.
    if (!run(cached, "Cache, first pass") || !run(cached, "Cache, second pass")) return false;
    for (uint32_t i = 0; i < layers; ++i)
        if (!load_experts(resident, i, read, 0, err)) return fail("Loading experts failed");
    if (!run(resident, "All experts in VRAM")) return false;
    std::printf("Expert cache slots=%u on layers 0-%u (safetensors) bit-exact PASS\n", slots, layers - 1);
    return true;
}

bool check_archive(Vulkan& gpu, const char* dir, uint32_t layer) {
    extensa::SafeTensorsArchive archive;
    std::string err;
    Engine engine;
    Reference ref;
    if (!archive.open(dir, err) || !engine.init(gpu, err) || !engine.load_layer(layer, Engine::safetensors(archive), err) ||
        !ref.load(gpu, layer, Engine::safetensors(archive), err) ||
        !load_experts(engine, layer, Engine::safetensors(archive), 0, err)) {
        std::fprintf(stderr, "Loading layer %u failed: %s\n", layer, err.c_str());
        return false;
    }
    const Inputs in(B + 5, 4040), full(Engine::kMaxBatch, 4041);
    std::vector<float> out;
    return compare(engine, ref, layer, in.residual, in.ple, B, out) &&
           compare(engine, ref, layer, in.residual, in.ple, 1, out) && check_windows(engine, layer, 1) &&
           (S::is_qsa_layer(layer) || compare(engine, ref, layer, full.residual, full.ple, Engine::kMaxBatch, out));
}
}  // namespace

bool test_vulkan_layer(Vulkan& gpu, const char* model_dir, uint32_t layer) {
    const bool ok = model_dir ? check_archive(gpu, model_dir, layer) : check_synthetic(gpu) && check_loud_experts(gpu) && check_cache(gpu) && check_sparse(gpu, synthetic, S::kIdxBudget + 256) &&
                                      check_sparse(gpu, synthetic, S::kIdxBudget + 256, true);
    if (ok) std::printf("Complete Qwen4 layers (%s) PASS\n", model_dir ? "safetensors" : "synthetic");
    return ok;
}

bool test_vulkan_index(Vulkan& gpu, const char* model_dir, uint32_t tokens) {
    extensa::SafeTensorsArchive archive;
    std::string err;
    if (model_dir && !archive.open(model_dir, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    const Engine::Reader read = model_dir ? Engine::safetensors(archive) : Engine::Reader(synthetic);
    return check_sparse(gpu, read, tokens) && check_sparse(gpu, read, tokens, true);
}

bool test_vulkan_cache(Vulkan& gpu, const char* model_dir, uint32_t slots) {
    return model_dir ? check_cache_archive(gpu, model_dir, slots) : check_cache(gpu);
}
