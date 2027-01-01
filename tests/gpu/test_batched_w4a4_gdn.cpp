#include "extensa/core/assert.hpp"
#include "extensa/core/dispatch_counters.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm_blackwell_batched.hpp"
#include "extensa/ops/rht128.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ops = extensa::ops;
namespace gdn = extensa::models::qwen4_moe::kernels;

#define BATCH_CHECK_CUDA(expr)                                                                   \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(_e));                                                \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define BATCH_CHECK_OK(expr)                                                                     \
    do {                                                                                         \
        if (!(expr)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s (err=%s)\n", __FILE__, __LINE__, #expr,         \
                         err.c_str());                                                           \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define BATCH_CHECK_COND(cond, ...)                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond);                \
            std::fprintf(stderr, __VA_ARGS__);                                                   \
            std::fprintf(stderr, "\n");                                                          \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

uint16_t f32_to_f16_host(float f) {
    const __half_raw r = __half_raw(__float2half(f));
    return r.x;
}

float f16_to_f32_host(uint16_t u) {
    __half_raw r{};
    r.x = u;
    return __half2float(__half(r));
}

float fp8_e4m3_to_f32_host(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
}

float ue8m0_to_f32_host(uint8_t e) {
    const uint32_t u = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct VecStats {
    double cos_sim{0.0};
    double rel_l2{0.0};
    double max_abs{0.0};
};

VecStats compare_vectors(const std::vector<float>& ref, const std::vector<float>& got) {
    BATCH_CHECK_COND(ref.size() == got.size(), "size mismatch: %zu vs %zu", ref.size(), got.size());
    double dot = 0.0, nr = 0.0, ng = 0.0, err_sq = 0.0, max_a = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double g = got[i];
        const double d = g - r;
        dot += r * g;
        nr += r * r;
        ng += g * g;
        err_sq += d * d;
        max_a = std::max(max_a, std::abs(d));
    }
    VecStats st;
    st.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    st.rel_l2 = (nr > 0.0) ? std::sqrt(err_sq / nr) : std::sqrt(err_sq);
    st.max_abs = max_a;
    return st;
}

void dequant_nvfp4_host(const std::vector<uint8_t>& data,
                        const std::vector<uint8_t>& gs,
                        const std::vector<float>& rs,
                        uint32_t rows,
                        uint32_t cols,
                        std::vector<float>& out) {
    out.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float rsc = rs[r];
        for (uint32_t g = 0u; g < (cols >> 4); ++g) {
            const float gsc = fp8_e4m3_to_f32_host(gs[static_cast<size_t>(r) * (cols >> 4) + g]) * rsc;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t b = data[static_cast<size_t>(r) * (cols >> 1) + g * 8u + j];
                out[static_cast<size_t>(r) * cols + g * 16u + j * 2u + 0u] = kE2M1Lut[b & 0xFu] * gsc;
                out[static_cast<size_t>(r) * cols + g * 16u + j * 2u + 1u] = kE2M1Lut[b >> 4] * gsc;
            }
        }
    }
}

void dequant_nvfp4_expert_host(const uint8_t* data,
                               const uint8_t* gs,
                               float scale2,
                               uint32_t rows,
                               uint32_t cols,
                               std::vector<float>& out) {
    out.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t g = 0u; g < (cols >> 4); ++g) {
            const float gsc = fp8_e4m3_to_f32_host(gs[static_cast<size_t>(r) * (cols >> 4) + g]) * scale2;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t b = data[static_cast<size_t>(r) * (cols >> 1) + g * 8u + j];
                out[static_cast<size_t>(r) * cols + g * 16u + j * 2u + 0u] = kE2M1Lut[b & 0xFu] * gsc;
                out[static_cast<size_t>(r) * cols + g * 16u + j * 2u + 1u] = kE2M1Lut[b >> 4] * gsc;
            }
        }
    }
}

void pack_mxfp4_host(const std::vector<float>& src,
                     uint32_t rows,
                     uint32_t cols,
                     std::vector<uint8_t>& dst_data,
                     std::vector<uint8_t>& dst_sc) {
    dst_data.assign(static_cast<size_t>(rows) * (cols >> 1), 0u);
    dst_sc.assign(static_cast<size_t>(rows) * (cols >> 5), 127u);
    auto enc = [](float x) -> uint8_t {
        const uint8_t s = (x < 0.0f) ? 8u : 0u;
        const float ax = std::fabs(x);
        uint8_t m = 7u;
        if (ax < 0.25f) m = 0u;
        else if (ax < 0.75f) m = 1u;
        else if (ax < 1.25f) m = 2u;
        else if (ax < 1.75f) m = 3u;
        else if (ax < 2.50f) m = 4u;
        else if (ax < 3.50f) m = 5u;
        else if (ax < 5.00f) m = 6u;
        return static_cast<uint8_t>(s | m);
    };
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t blk = 0u; blk < (cols >> 5); ++blk) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                amax = std::fmax(amax, std::fabs(src[static_cast<size_t>(r) * cols + blk * 32u + j]));
            }
            uint8_t e = 127u;
            if (amax > 0.0f) {
                const float ratio = std::fmax(amax / 6.0f, 1e-30f);
                uint32_t u = 0u;
                std::memcpy(&u, &ratio, 4);
                e = static_cast<uint8_t>(std::clamp(static_cast<int>((u + 0x007FFFFFu) >> 23), 1, 253));
            }
            dst_sc[static_cast<size_t>(r) * (cols >> 5) + blk] = e;
            const float inv = 1.0f / ue8m0_to_f32_host(e);
            for (uint32_t j = 0u; j < 32u; j += 2u) {
                const uint8_t lo = enc(src[static_cast<size_t>(r) * cols + blk * 32u + j] * inv);
                const uint8_t hi = enc(src[static_cast<size_t>(r) * cols + blk * 32u + j + 1u] * inv);
                dst_data[static_cast<size_t>(r) * (cols >> 1) + blk * 16u + (j >> 1)] =
                    static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

void dequant_mxfp4_host(const std::vector<uint8_t>& data,
                        const std::vector<uint8_t>& sc,
                        uint32_t rows,
                        uint32_t cols,
                        std::vector<float>& out) {
    out.resize(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t blk = 0u; blk < (cols >> 5); ++blk) {
            const float s = ue8m0_to_f32_host(sc[static_cast<size_t>(r) * (cols >> 5) + blk]);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t b = data[static_cast<size_t>(r) * (cols >> 1) + blk * 16u + j];
                out[static_cast<size_t>(r) * cols + blk * 32u + j * 2u + 0u] = kE2M1Lut[b & 0xFu] * s;
                out[static_cast<size_t>(r) * cols + blk * 32u + j * 2u + 1u] = kE2M1Lut[b >> 4] * s;
            }
        }
    }
}

void gemm_ref_host(const std::vector<float>& x,
                   const std::vector<float>& w,
                   uint32_t batch,
                   uint32_t rows,
                   uint32_t cols,
                   std::vector<float>& y) {
    y.assign(static_cast<size_t>(batch) * rows, 0.0f);
    for (uint32_t b = 0u; b < batch; ++b) {
        for (uint32_t r = 0u; r < rows; ++r) {
            double acc = 0.0;
            const float* xp = x.data() + static_cast<size_t>(b) * cols;
            const float* wp = w.data() + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                acc += static_cast<double>(xp[c]) * static_cast<double>(wp[c]);
            }
            y[static_cast<size_t>(b) * rows + r] = static_cast<float>(acc);
        }
    }
}

struct ExpertMetaTestPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

void pack_nvfp4_expert_matrix_host(const std::vector<float>& src,
                                   uint32_t rows,
                                   uint32_t cols,
                                   uint8_t* dst_data,
                                   uint8_t* dst_gs,
                                   float& out_scale2) {
    float amax = 0.0f;
    for (float v : src) amax = std::fmax(amax, std::fabs(v));
    out_scale2 = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
    auto enc = [](float x) -> uint8_t {
        const uint8_t s = (x < 0.0f) ? 8u : 0u;
        const float ax = std::fabs(x);
        uint8_t m = 7u;
        if (ax < 0.25f) m = 0u;
        else if (ax < 0.75f) m = 1u;
        else if (ax < 1.25f) m = 2u;
        else if (ax < 1.75f) m = 3u;
        else if (ax < 2.50f) m = 4u;
        else if (ax < 3.50f) m = 5u;
        else if (ax < 5.00f) m = 6u;
        return static_cast<uint8_t>(s | m);
    };
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t g = 0u; g < (cols >> 4); ++g) {
            float gmax = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                gmax = std::fmax(gmax, std::fabs(src[static_cast<size_t>(r) * cols + g * 16u + j]));
            }
            const __nv_fp8_e4m3 gs_q(std::fmin(gmax / (6.0f * out_scale2), 448.0f));
            dst_gs[static_cast<size_t>(r) * (cols >> 4) + g] = gs_q.__x;
            const float eff = static_cast<float>(gs_q) * out_scale2;
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            for (uint32_t j = 0u; j < 16u; j += 2u) {
                const uint8_t lo = enc(src[static_cast<size_t>(r) * cols + g * 16u + j] * inv);
                const uint8_t hi = enc(src[static_cast<size_t>(r) * cols + g * 16u + j + 1u] * inv);
                dst_data[static_cast<size_t>(r) * (cols >> 1) + g * 8u + (j >> 1)] =
                    static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

float swiglu_softcap_host(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + std::exp(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (std::tanh(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (std::tanh(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

double compute_synthetic_kld(const std::vector<float>& out_ref,
                             const std::vector<float>& out_cmp,
                             uint32_t n_rows,
                             uint32_t dim,
                             uint32_t vocab_size,
                             uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> wdist(0.0f, 1.0f / std::sqrt(static_cast<float>(dim)));
    std::vector<float> proj(static_cast<size_t>(vocab_size) * dim);
    for (float& v : proj) v = wdist(rng);

    double total_kl = 0.0;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        std::vector<double> lr(vocab_size), lc(vocab_size);
        double max_r = -1e30, max_c = -1e30;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            double sr = 0.0, sc = 0.0;
            const float* wp = proj.data() + static_cast<size_t>(v) * dim;
            const float* rp = out_ref.data() + static_cast<size_t>(r) * dim;
            const float* cp = out_cmp.data() + static_cast<size_t>(r) * dim;
            for (uint32_t d = 0u; d < dim; ++d) {
                sr += static_cast<double>(wp[d]) * static_cast<double>(rp[d]);
                sc += static_cast<double>(wp[d]) * static_cast<double>(cp[d]);
            }
            lr[v] = sr;
            lc[v] = sc;
            max_r = std::max(max_r, sr);
            max_c = std::max(max_c, sc);
        }
        double sum_r = 0.0, sum_c = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            lr[v] = std::exp(lr[v] - max_r);
            lc[v] = std::exp(lc[v] - max_c);
            sum_r += lr[v];
            sum_c += lc[v];
        }
        double kl = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const double pr = lr[v] / sum_r;
            const double pc = std::max(lc[v] / sum_c, 1e-30);
            if (pr > 1e-30) kl += pr * std::log(pr / pc);
        }
        total_kl += kl;
    }
    return total_kl / static_cast<double>(n_rows);
}

void verify_dense_nvfp4_batched() {
    constexpr uint32_t kRows = 512u;
    constexpr uint32_t kCols = 1024u;
    std::mt19937 rng(101u);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(kRows) * kCols);
    for (uint16_t& b : h_w_bf16) b = f32_to_bf16_host(ndist(rng));

    uint16_t* d_w_bf16 = nullptr;
    uint8_t *d_w_data = nullptr, *d_w_gs = nullptr;
    float* d_w_rs = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_data, static_cast<size_t>(kRows) * (kCols >> 1)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_gs, static_cast<size_t>(kRows) * (kCols >> 4)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_rs, static_cast<size_t>(kRows) * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    std::string err;
    for (bool use_rht : {false, true}) {
        if (use_rht) {
            BATCH_CHECK_OK(ops::quantize_bf16_to_nvfp4_46_rht128(d_w_bf16, d_w_data, d_w_gs, d_w_rs, kRows, kCols, err));
        } else {
            BATCH_CHECK_OK(ops::quantize_bf16_to_nvfp4_46(d_w_bf16, d_w_data, d_w_gs, d_w_rs, kRows, kCols, err));
        }
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint8_t> h_wd(static_cast<size_t>(kRows) * (kCols >> 1));
        std::vector<uint8_t> h_wgs(static_cast<size_t>(kRows) * (kCols >> 4));
        std::vector<float> h_wrs(kRows);
        BATCH_CHECK_CUDA(cudaMemcpy(h_wd.data(), d_w_data, h_wd.size(), cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(h_wgs.data(), d_w_gs, h_wgs.size(), cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(h_wrs.data(), d_w_rs, h_wrs.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> h_w_deq;
        dequant_nvfp4_host(h_wd, h_wgs, h_wrs, kRows, kCols, h_w_deq);

        ops::Nvfp4Matrix wmat{d_w_data, d_w_gs, d_w_rs, kRows, kCols, false};

        for (uint32_t batch : {1u, 16u, 24u, 32u, 48u, 80u}) {
            std::vector<float> h_x(static_cast<size_t>(batch) * kCols);
            for (float& v : h_x) v = ndist(rng);
            std::vector<float> h_x_ref = h_x;
            if (use_rht) {
                for (uint32_t b = 0u; b < batch; ++b) {
                    ops::rht128_rotate_host(h_x.data() + static_cast<size_t>(b) * kCols,
                                            h_x_ref.data() + static_cast<size_t>(b) * kCols, kCols);
                }
            }
            std::vector<float> h_y_ref;
            gemm_ref_host(h_x_ref, h_w_deq, batch, kRows, kCols, h_y_ref);

            float *d_x = nullptr, *d_y = nullptr;
            void* d_scratch = nullptr;
            const uint64_t scratch_b = ops::w4a4_batched_act_scratch_bytes(batch, kCols, ops::W4A4ScaleMode::Nvfp4_4X);
            BATCH_CHECK_COND((scratch_b & 255ull) == 0ull, "NVFP4 scratch bytes must be 256B aligned");
            BATCH_CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_y, h_y_ref.size() * sizeof(float)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_scratch, scratch_b));
            BATCH_CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

            const uint64_t prev_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::w4a4_batched_gemm_4x);
            BATCH_CHECK_OK(ops::w4a4_batched_dense_nvfp4_gemm(wmat, d_x, d_y, batch, d_scratch, nullptr, err, use_rht));
            BATCH_CHECK_CUDA(cudaDeviceSynchronize());
            const uint64_t next_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::w4a4_batched_gemm_4x);
            BATCH_CHECK_COND(next_cnt == prev_cnt + 1u, "w4a4_batched_gemm_4x counter did not increment");

            std::vector<float> h_y_got(h_y_ref.size());
            BATCH_CHECK_CUDA(cudaMemcpy(h_y_got.data(), d_y, h_y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const VecStats st = compare_vectors(h_y_ref, h_y_got);
            std::printf("[batched_w4a4] dense NVFP4 M=%2u rht=%d: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                        batch, use_rht ? 1 : 0, st.cos_sim, st.rel_l2, st.max_abs);
            BATCH_CHECK_COND(st.cos_sim >= 0.995, "dense NVFP4 cos_sim too low: %.6f", st.cos_sim);
            BATCH_CHECK_COND(st.rel_l2 <= 0.12, "dense NVFP4 rel_l2 too high: %.6f", st.rel_l2);

            BATCH_CHECK_CUDA(cudaFree(d_x));
            BATCH_CHECK_CUDA(cudaFree(d_y));
            BATCH_CHECK_CUDA(cudaFree(d_scratch));
        }
    }

    BATCH_CHECK_CUDA(cudaFree(d_w_bf16));
    BATCH_CHECK_CUDA(cudaFree(d_w_data));
    BATCH_CHECK_CUDA(cudaFree(d_w_gs));
    BATCH_CHECK_CUDA(cudaFree(d_w_rs));
}

void verify_dense_mxfp4_batched() {
    constexpr uint32_t kRows = 512u;
    constexpr uint32_t kCols = 1024u;
    std::mt19937 rng(202u);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<float> h_w_src(static_cast<size_t>(kRows) * kCols);
    for (float& v : h_w_src) v = ndist(rng);
    std::vector<uint8_t> h_w_fp4, h_w_sc;
    pack_mxfp4_host(h_w_src, kRows, kCols, h_w_fp4, h_w_sc);
    std::vector<float> h_w_deq;
    dequant_mxfp4_host(h_w_fp4, h_w_sc, kRows, kCols, h_w_deq);

    uint8_t *d_w_fp4 = nullptr, *d_w_sc = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_fp4, h_w_fp4.size()));
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_sc, h_w_sc.size()));
    BATCH_CHECK_CUDA(cudaMemcpy(d_w_fp4, h_w_fp4.data(), h_w_fp4.size(), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_w_sc, h_w_sc.data(), h_w_sc.size(), cudaMemcpyHostToDevice));

    std::string err;
    for (uint32_t batch : {1u, 16u, 32u, 48u, 80u}) {
        std::vector<float> h_x(static_cast<size_t>(batch) * kCols);
        for (float& v : h_x) v = ndist(rng);
        std::vector<float> h_y_ref;
        gemm_ref_host(h_x, h_w_deq, batch, kRows, kCols, h_y_ref);

        float *d_x = nullptr, *d_y = nullptr;
        void* d_scratch = nullptr;
        const uint64_t scratch_b = ops::w4a4_batched_act_scratch_bytes(batch, kCols, ops::W4A4ScaleMode::Mxfp4_2X);
        BATCH_CHECK_COND((scratch_b & 255ull) == 0ull, "MXFP4 scratch bytes must be 256B aligned");
        BATCH_CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_y, h_y_ref.size() * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_scratch, scratch_b));
        BATCH_CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        const uint64_t prev_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::w4a4_batched_gemm_2x);
        BATCH_CHECK_OK(ops::w4a4_batched_dense_mxfp4_gemm(d_w_fp4, d_w_sc, kRows, kCols, d_x, d_y, batch, d_scratch,
                                                          nullptr, err));
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        const uint64_t next_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::w4a4_batched_gemm_2x);
        BATCH_CHECK_COND(next_cnt == prev_cnt + 1u, "w4a4_batched_gemm_2x counter did not increment");

        std::vector<float> h_y_got(h_y_ref.size());
        BATCH_CHECK_CUDA(cudaMemcpy(h_y_got.data(), d_y, h_y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const VecStats st = compare_vectors(h_y_ref, h_y_got);
        std::printf("[batched_w4a4] dense MXFP4 M=%2u: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    batch, st.cos_sim, st.rel_l2, st.max_abs);
        BATCH_CHECK_COND(st.cos_sim >= 0.990, "dense MXFP4 cos_sim too low: %.6f", st.cos_sim);
        BATCH_CHECK_COND(st.rel_l2 <= 0.15, "dense MXFP4 rel_l2 too high: %.6f", st.rel_l2);

        BATCH_CHECK_CUDA(cudaFree(d_x));
        BATCH_CHECK_CUDA(cudaFree(d_y));
        BATCH_CHECK_CUDA(cudaFree(d_scratch));
    }

    BATCH_CHECK_CUDA(cudaFree(d_w_fp4));
    BATCH_CHECK_CUDA(cudaFree(d_w_sc));
}

void verify_exact_e2m1_indexing() {
    // Exact E2M1 operand test (0 quantization error): verifies every lane, TidA, TidB, Bid, swz64,
    // and epilogue index for both scale_vec::4X (NVFP4) and scale_vec::2X (MXFP4).
    constexpr uint32_t kRows = 192u;
    constexpr uint32_t kCols = 256u;
    std::mt19937 rng(606u);
    std::uniform_int_distribution<int> q_dist(0, 15);
    std::uniform_int_distribution<int> e_dist(125, 128);  // 0.25 .. 2.0 exact powers of 2

    std::vector<uint8_t> h_w_fp4(static_cast<size_t>(kRows) * (kCols >> 1));
    std::vector<uint8_t> h_w_sc2x(static_cast<size_t>(kRows) * (kCols >> 5));
    std::vector<uint8_t> h_w_gs4x(static_cast<size_t>(kRows) * (kCols >> 4));
    std::vector<float> h_w_rs4x(kRows, 1.0f);
    for (uint8_t& b : h_w_fp4) b = static_cast<uint8_t>(q_dist(rng) | (q_dist(rng) << 4));
    for (uint8_t& e : h_w_sc2x) e = static_cast<uint8_t>(e_dist(rng));
    for (uint8_t& g : h_w_gs4x) {
        const float sc = ue8m0_to_f32_host(static_cast<uint8_t>(e_dist(rng)));
        g = __nv_fp8_e4m3(sc).__x;
    }

    std::vector<float> h_w2x_deq, h_w4x_deq;
    dequant_mxfp4_host(h_w_fp4, h_w_sc2x, kRows, kCols, h_w2x_deq);
    dequant_nvfp4_host(h_w_fp4, h_w_gs4x, h_w_rs4x, kRows, kCols, h_w4x_deq);

    uint8_t *d_w_fp4 = nullptr, *d_w_sc2x = nullptr, *d_w_gs4x = nullptr;
    float* d_w_rs4x = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_fp4, h_w_fp4.size()));
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_sc2x, h_w_sc2x.size()));
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_gs4x, h_w_gs4x.size()));
    BATCH_CHECK_CUDA(cudaMalloc(&d_w_rs4x, h_w_rs4x.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMemcpy(d_w_fp4, h_w_fp4.data(), h_w_fp4.size(), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_w_sc2x, h_w_sc2x.data(), h_w_sc2x.size(), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_w_gs4x, h_w_gs4x.data(), h_w_gs4x.size(), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_w_rs4x, h_w_rs4x.data(), h_w_rs4x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    for (uint32_t batch : {24u, 48u}) {
        // Build exact E2M1 activations with per-block-32 power-of-2 scales -> exact in MXFP4!
        std::vector<float> h_x(static_cast<size_t>(batch) * kCols);
        for (uint32_t b = 0u; b < batch; ++b) {
            for (uint32_t blk = 0u; blk < (kCols >> 5); ++blk) {
                const float sc = ue8m0_to_f32_host(static_cast<uint8_t>(e_dist(rng)));
                for (uint32_t j = 0u; j < 32u; ++j) {
                    h_x[static_cast<size_t>(b) * kCols + blk * 32u + j] = kE2M1Lut[q_dist(rng)] * sc;
                }
            }
        }
        std::vector<float> h_ref2x, h_ref4x;
        gemm_ref_host(h_x, h_w2x_deq, batch, kRows, kCols, h_ref2x);
        gemm_ref_host(h_x, h_w4x_deq, batch, kRows, kCols, h_ref4x);

        float *d_x = nullptr, *d_y = nullptr;
        void *d_sc2x = nullptr, *d_sc4x = nullptr;
        BATCH_CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_y, h_ref2x.size() * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc2x, ops::w4a4_batched_act_scratch_bytes(batch, kCols, ops::W4A4ScaleMode::Mxfp4_2X)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc4x, ops::w4a4_batched_act_scratch_bytes(batch, kCols, ops::W4A4ScaleMode::Nvfp4_4X)));
        BATCH_CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        BATCH_CHECK_OK(ops::w4a4_batched_dense_mxfp4_gemm(d_w_fp4, d_w_sc2x, kRows, kCols, d_x, d_y, batch, d_sc2x, nullptr, err));
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_got2x(h_ref2x.size());
        BATCH_CHECK_CUDA(cudaMemcpy(h_got2x.data(), d_y, h_got2x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const VecStats st2 = compare_vectors(h_ref2x, h_got2x);
        std::printf("[batched_w4a4] exact-E2M1 MXFP4 M=%2u: cos=%.8f max_abs=%.2e\n", batch, st2.cos_sim, st2.max_abs);
        BATCH_CHECK_COND(st2.max_abs <= 1e-3, "exact-E2M1 MXFP4 mismatch: %.2e", st2.max_abs);

        ops::Nvfp4Matrix w4x{d_w_fp4, d_w_gs4x, d_w_rs4x, kRows, kCols, false};
        BATCH_CHECK_OK(ops::w4a4_batched_dense_nvfp4_gemm(w4x, d_x, d_y, batch, d_sc4x, nullptr, err, false));
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_got4x(h_ref4x.size());
        BATCH_CHECK_CUDA(cudaMemcpy(h_got4x.data(), d_y, h_got4x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const VecStats st4 = compare_vectors(h_ref4x, h_got4x);
        std::printf("[batched_w4a4] exact-E2M1 NVFP4 M=%2u: cos=%.8f max_abs=%.2e rel_l2=%.5f\n",
                    batch, st4.cos_sim, st4.max_abs, st4.rel_l2);
        BATCH_CHECK_COND(st4.max_abs <= 1e-3, "exact-E2M1 NVFP4 mismatch: %.2e", st4.max_abs);
        BATCH_CHECK_COND(st4.cos_sim >= 0.99999, "exact-E2M1 NVFP4 cos too low: %.8f", st4.cos_sim);

        BATCH_CHECK_CUDA(cudaFree(d_x));
        BATCH_CHECK_CUDA(cudaFree(d_y));
        BATCH_CHECK_CUDA(cudaFree(d_sc2x));
        BATCH_CHECK_CUDA(cudaFree(d_sc4x));
    }

    BATCH_CHECK_CUDA(cudaFree(d_w_fp4));
    BATCH_CHECK_CUDA(cudaFree(d_w_sc2x));
    BATCH_CHECK_CUDA(cudaFree(d_w_gs4x));
    BATCH_CHECK_CUDA(cudaFree(d_w_rs4x));
}

void verify_moe_nvfp4_batched() {
    constexpr uint32_t kHidden = 512u;
    constexpr uint32_t kInter = 256u;
    constexpr uint32_t kNumExperts = 12u;
    constexpr uint32_t kTopK = 4u;

    auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    ops::Nvfp4ExpertLayout layout{};
    layout.hidden_size = kHidden;
    layout.inter_size = kInter;
    layout.gate_data_off = 0ull;
    layout.gate_scale_off = align256(layout.gate_data_off + static_cast<uint64_t>(kInter) * (kHidden >> 1));
    layout.up_data_off = align256(layout.gate_scale_off + static_cast<uint64_t>(kInter) * (kHidden >> 4));
    layout.up_scale_off = align256(layout.up_data_off + static_cast<uint64_t>(kInter) * (kHidden >> 1));
    layout.down_data_off = align256(layout.up_scale_off + static_cast<uint64_t>(kInter) * (kHidden >> 4));
    layout.down_scale_off = align256(layout.down_data_off + static_cast<uint64_t>(kHidden) * (kInter >> 1));
    layout.meta_off = align256(layout.down_scale_off + static_cast<uint64_t>(kHidden) * (kInter >> 4));
    layout.slot_bytes = align256(layout.meta_off + sizeof(ExpertMetaTestPod));

    std::mt19937 rng(303u);
    std::normal_distribution<float> ndist(0.0f, 0.35f);

    std::vector<std::vector<uint8_t>> h_slots(kNumExperts, std::vector<uint8_t>(layout.slot_bytes, 0u));
    std::vector<std::vector<float>> h_wg_deq(kNumExperts), h_wu_deq(kNumExperts), h_wd_deq(kNumExperts);
    std::vector<uint8_t*> d_slot_ptrs(kNumExperts, nullptr);

    for (uint32_t e = 0u; e < kNumExperts; ++e) {
        std::vector<float> wg(static_cast<size_t>(kInter) * kHidden);
        std::vector<float> wu(static_cast<size_t>(kInter) * kHidden);
        std::vector<float> wd(static_cast<size_t>(kHidden) * kInter);
        for (float& v : wg) v = ndist(rng);
        for (float& v : wu) v = ndist(rng);
        for (float& v : wd) v = ndist(rng);

        ExpertMetaTestPod meta{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        pack_nvfp4_expert_matrix_host(wg, kInter, kHidden,
                                      h_slots[e].data() + layout.gate_data_off,
                                      h_slots[e].data() + layout.gate_scale_off, meta.gate_weight_scale2);
        pack_nvfp4_expert_matrix_host(wu, kInter, kHidden,
                                      h_slots[e].data() + layout.up_data_off,
                                      h_slots[e].data() + layout.up_scale_off, meta.up_weight_scale2);
        pack_nvfp4_expert_matrix_host(wd, kHidden, kInter,
                                      h_slots[e].data() + layout.down_data_off,
                                      h_slots[e].data() + layout.down_scale_off, meta.down_weight_scale2);
        std::memcpy(h_slots[e].data() + layout.meta_off, &meta, sizeof(meta));

        dequant_nvfp4_expert_host(h_slots[e].data() + layout.gate_data_off,
                                  h_slots[e].data() + layout.gate_scale_off,
                                  meta.gate_weight_scale2, kInter, kHidden, h_wg_deq[e]);
        dequant_nvfp4_expert_host(h_slots[e].data() + layout.up_data_off,
                                  h_slots[e].data() + layout.up_scale_off,
                                  meta.up_weight_scale2, kInter, kHidden, h_wu_deq[e]);
        dequant_nvfp4_expert_host(h_slots[e].data() + layout.down_data_off,
                                  h_slots[e].data() + layout.down_scale_off,
                                  meta.down_weight_scale2, kHidden, kInter, h_wd_deq[e]);

        BATCH_CHECK_CUDA(cudaMalloc(&d_slot_ptrs[e], layout.slot_bytes));
        BATCH_CHECK_CUDA(cudaMemcpy(d_slot_ptrs[e], h_slots[e].data(), layout.slot_bytes, cudaMemcpyHostToDevice));
    }

    std::string err;
    for (uint32_t batch : {16u, 32u}) {
        for (int cfg = 0; cfg < 2; ++cfg) {
            const bool zero_out = (cfg == 0);
            layout.gate_softcap = (cfg == 1) ? 12.0f : 0.0f;
            layout.up_softcap = (cfg == 1) ? 16.0f : 0.0f;

            std::vector<float> h_x(static_cast<size_t>(batch) * kHidden);
            for (float& v : h_x) v = ndist(rng);

            // Skewed ragged routing: expert 0 gets extra traffic, expert kNumExperts-1 stays empty (0 pairs).
            std::vector<std::vector<std::pair<uint32_t, float>>> per_exp(kNumExperts);
            std::uniform_int_distribution<uint32_t> edist(0u, kNumExperts - 2u);
            std::uniform_real_distribution<float> wdist(0.1f, 0.5f);
            for (uint32_t t = 0u; t < batch; ++t) {
                per_exp[0].push_back({t, wdist(rng)});
                for (uint32_t k = 1u; k < kTopK; ++k) {
                    const uint32_t eid = edist(rng);
                    per_exp[eid].push_back({t, wdist(rng)});
                }
            }

            std::vector<const uint8_t*> h_unique_slots;
            std::vector<uint32_t> h_unique_off, h_unique_cnt, h_pair_tok;
            std::vector<float> h_pair_w;
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                h_unique_slots.push_back(d_slot_ptrs[e]);
                h_unique_off.push_back(static_cast<uint32_t>(h_pair_tok.size()));
                h_unique_cnt.push_back(static_cast<uint32_t>(per_exp[e].size()));
                for (const auto& [tok, rw] : per_exp[e]) {
                    h_pair_tok.push_back(tok);
                    h_pair_w.push_back(rw);
                }
            }
            const uint32_t total_pairs = static_cast<uint32_t>(h_pair_tok.size());

            // Exact FP32 dequantized reference.
            std::vector<float> h_out_ref(static_cast<size_t>(batch) * kHidden, zero_out ? 0.0f : 0.75f);
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                for (const auto& [tok, rw] : per_exp[e]) {
                    const float* xp = h_x.data() + static_cast<size_t>(tok) * kHidden;
                    std::vector<float> inter(kInter, 0.0f);
                    for (uint32_t m = 0u; m < kInter; ++m) {
                        double g_acc = 0.0, u_acc = 0.0;
                        const float* gp = h_wg_deq[e].data() + static_cast<size_t>(m) * kHidden;
                        const float* up = h_wu_deq[e].data() + static_cast<size_t>(m) * kHidden;
                        for (uint32_t c = 0u; c < kHidden; ++c) {
                            g_acc += static_cast<double>(xp[c]) * static_cast<double>(gp[c]);
                            u_acc += static_cast<double>(xp[c]) * static_cast<double>(up[c]);
                        }
                        inter[m] = swiglu_softcap_host(static_cast<float>(g_acc), static_cast<float>(u_acc),
                                                       layout.gate_softcap, layout.up_softcap);
                    }
                    for (uint32_t h = 0u; h < kHidden; ++h) {
                        double d_acc = 0.0;
                        const float* dp = h_wd_deq[e].data() + static_cast<size_t>(h) * kInter;
                        for (uint32_t m = 0u; m < kInter; ++m) {
                            d_acc += static_cast<double>(inter[m]) * static_cast<double>(dp[m]);
                        }
                        h_out_ref[static_cast<size_t>(tok) * kHidden + h] += static_cast<float>(d_acc) * rw;
                    }
                }
            }

            const uint8_t** d_unique_slots = nullptr;
            uint32_t *d_unique_off = nullptr, *d_unique_cnt = nullptr, *d_pair_tok = nullptr, *d_num_unique = nullptr;
            float *d_pair_w = nullptr, *d_x = nullptr, *d_out = nullptr;
            void* d_scratch = nullptr;
            const uint64_t scratch_b = ops::w4a4_batched_moe_nvfp4_scratch_bytes(batch, total_pairs, kHidden, kInter);
            BATCH_CHECK_COND((scratch_b & 255ull) == 0ull, "MoE scratch bytes must be 256B aligned");

            BATCH_CHECK_CUDA(cudaMalloc(&d_unique_slots, kNumExperts * sizeof(uint8_t*)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_unique_off, kNumExperts * sizeof(uint32_t)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_unique_cnt, kNumExperts * sizeof(uint32_t)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_pair_tok, total_pairs * sizeof(uint32_t)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_pair_w, total_pairs * sizeof(float)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_num_unique, sizeof(uint32_t)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_out, h_out_ref.size() * sizeof(float)));
            BATCH_CHECK_CUDA(cudaMalloc(&d_scratch, scratch_b));

            BATCH_CHECK_CUDA(cudaMemcpy(d_unique_slots, h_unique_slots.data(), kNumExperts * sizeof(uint8_t*),
                                        cudaMemcpyHostToDevice));
            BATCH_CHECK_CUDA(cudaMemcpy(d_unique_off, h_unique_off.data(), kNumExperts * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice));
            BATCH_CHECK_CUDA(cudaMemcpy(d_unique_cnt, h_unique_cnt.data(), kNumExperts * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice));
            BATCH_CHECK_CUDA(cudaMemcpy(d_pair_tok, h_pair_tok.data(), total_pairs * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice));
            BATCH_CHECK_CUDA(cudaMemcpy(d_pair_w, h_pair_w.data(), total_pairs * sizeof(float),
                                        cudaMemcpyHostToDevice));
            BATCH_CHECK_CUDA(cudaMemcpy(d_num_unique, &kNumExperts, sizeof(uint32_t), cudaMemcpyHostToDevice));
            BATCH_CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> h_out_init(h_out_ref.size(), 0.75f);
            BATCH_CHECK_CUDA(cudaMemcpy(d_out, h_out_init.data(), h_out_init.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));

            ops::MoeRoutePlanView plan{};
            plan.unique_slots = d_unique_slots;
            plan.unique_off = d_unique_off;
            plan.unique_cnt = d_unique_cnt;
            plan.pair_tok = d_pair_tok;
            plan.pair_w = d_pair_w;
            plan.num_unique_dev = (cfg == 1) ? d_num_unique : nullptr;
            plan.max_unique = kNumExperts;
            plan.total_pairs = total_pairs;

            const uint64_t prev_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::w4a4_batched_gemm_4x);
            BATCH_CHECK_OK(ops::w4a4_batched_moe_nvfp4_gemm(plan, layout, d_x, d_out, batch, d_scratch, nullptr, err,
                                                            zero_out));
            BATCH_CHECK_CUDA(cudaDeviceSynchronize());
            const uint64_t next_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::w4a4_batched_gemm_4x);
            BATCH_CHECK_COND(next_cnt == prev_cnt + 1u, "MoE w4a4_batched_gemm_4x counter did not increment");

            std::vector<float> h_out_got(h_out_ref.size());
            BATCH_CHECK_CUDA(cudaMemcpy(h_out_got.data(), d_out, h_out_got.size() * sizeof(float),
                                        cudaMemcpyDeviceToHost));
            const VecStats st = compare_vectors(h_out_ref, h_out_got);
            std::printf("[batched_w4a4] MoE NVFP4 C=%2u zero_out=%d softcap=%d: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                        batch, zero_out ? 1 : 0, cfg == 1 ? 1 : 0, st.cos_sim, st.rel_l2, st.max_abs);
            BATCH_CHECK_COND(st.cos_sim >= 0.985, "MoE NVFP4 cos_sim too low: %.6f", st.cos_sim);
            BATCH_CHECK_COND(st.rel_l2 <= 0.18, "MoE NVFP4 rel_l2 too high: %.6f", st.rel_l2);

            BATCH_CHECK_CUDA(cudaFree(d_unique_slots));
            BATCH_CHECK_CUDA(cudaFree(d_unique_off));
            BATCH_CHECK_CUDA(cudaFree(d_unique_cnt));
            BATCH_CHECK_CUDA(cudaFree(d_pair_tok));
            BATCH_CHECK_CUDA(cudaFree(d_pair_w));
            BATCH_CHECK_CUDA(cudaFree(d_num_unique));
            BATCH_CHECK_CUDA(cudaFree(d_x));
            BATCH_CHECK_CUDA(cudaFree(d_out));
            BATCH_CHECK_CUDA(cudaFree(d_scratch));
        }
    }

    for (uint8_t* p : d_slot_ptrs) BATCH_CHECK_CUDA(cudaFree(p));
}

void verify_moe_nvfp4_sc6_and_guards() {
    // Packed 6-bit scale (Sc6=true) grouped MoE parity vs legacy u8 (Sc6=false) and FP32 reference,
    // plus num_unique_dev < max_unique (with poisoned trailing slots) and misaligned scratch_dev non-mutation guard.
    constexpr uint32_t kHidden = 512u;
    constexpr uint32_t kInter = 256u;
    constexpr uint32_t kMaxUnique = 12u;
    constexpr uint32_t kActiveUnique = 8u;
    constexpr uint32_t kBatch = 24u;
    constexpr uint32_t kTopK = 4u;

    auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    auto make_layout = [&](bool sc6) {
        ops::Nvfp4ExpertLayout l{};
        l.hidden_size = kHidden;
        l.inter_size = kInter;
        const uint64_t gu_d = static_cast<uint64_t>(kInter) * (kHidden >> 1);
        const uint64_t dn_d = static_cast<uint64_t>(kHidden) * (kInter >> 1);
        const uint64_t gu_su8 = static_cast<uint64_t>(kInter) * (kHidden >> 4);
        const uint64_t dn_su8 = static_cast<uint64_t>(kHidden) * (kInter >> 4);
        const uint64_t gu_s = sc6 ? ((gu_su8 * 3ull) >> 2) : gu_su8;
        const uint64_t dn_s = sc6 ? ((dn_su8 * 3ull) >> 2) : dn_su8;
        l.gate_data_off = 0ull;
        l.gate_scale_off = align256(l.gate_data_off + gu_d);
        l.up_data_off = align256(l.gate_scale_off + gu_s);
        l.up_scale_off = align256(l.up_data_off + gu_d);
        l.down_data_off = align256(l.up_scale_off + gu_s);
        l.down_scale_off = align256(l.down_data_off + dn_d);
        l.meta_off = align256(l.down_scale_off + dn_s);
        l.slot_bytes = align256(l.meta_off + 256ull);
        return l;
    };

    ops::Nvfp4ExpertLayout u8_lay = make_layout(false);
    ops::Nvfp4ExpertLayout sc6_lay = make_layout(true);
    const uint64_t gu_d = static_cast<uint64_t>(kInter) * (kHidden >> 1);
    const uint64_t dn_d = static_cast<uint64_t>(kHidden) * (kInter >> 1);
    const uint64_t gu_su8 = static_cast<uint64_t>(kInter) * (kHidden >> 4);
    const uint64_t dn_su8 = static_cast<uint64_t>(kHidden) * (kInter >> 4);

    std::mt19937 rng(707u);
    std::normal_distribution<float> ndist(0.0f, 0.35f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<uint8_t*> d_u8_slots(kActiveUnique, nullptr), d_sc6_slots(kActiveUnique, nullptr);
    std::vector<std::vector<float>> h_wg_deq(kActiveUnique), h_wu_deq(kActiveUnique), h_wd_deq(kActiveUnique);

    for (uint32_t e = 0u; e < kActiveUnique; ++e) {
        std::vector<uint8_t> h_u8(u8_lay.slot_bytes, 0u);
        std::vector<uint8_t> h_sc6(sc6_lay.slot_bytes, 0u);
        // Mix subnormal-containing (lo=0x02) and normal-only (lo=0x22) experts with span <= 58 <= 63.
        const uint8_t lo = (e % 3u == 0u) ? 0x02u : 0x22u;
        const uint32_t span = 58u;
        auto fill_rand = [&](uint64_t off, uint64_t n) {
            for (uint64_t i = 0; i < n; ++i) h_u8[off + i] = static_cast<uint8_t>(byte_dist(rng));
        };
        auto fill_sc = [&](uint64_t off, uint64_t n) {
            for (uint64_t i = 0; i < n; ++i) h_u8[off + i] = static_cast<uint8_t>(lo + (rng() % span));
        };
        fill_rand(u8_lay.gate_data_off, gu_d);
        fill_rand(u8_lay.up_data_off, gu_d);
        fill_rand(u8_lay.down_data_off, dn_d);
        fill_sc(u8_lay.gate_scale_off, gu_su8);
        fill_sc(u8_lay.up_scale_off, gu_su8);
        fill_sc(u8_lay.down_scale_off, dn_su8);

        ExpertMetaTestPod meta{1.0f, 0.015f, 1.0f, 0.013f, 1.0f, 0.017f};
        std::memcpy(h_u8.data() + u8_lay.meta_off, &meta, sizeof(meta));

        std::memcpy(h_sc6.data() + sc6_lay.gate_data_off, h_u8.data() + u8_lay.gate_data_off, gu_d);
        std::memcpy(h_sc6.data() + sc6_lay.up_data_off, h_u8.data() + u8_lay.up_data_off, gu_d);
        std::memcpy(h_sc6.data() + sc6_lay.down_data_off, h_u8.data() + u8_lay.down_data_off, dn_d);
        std::memcpy(h_sc6.data() + sc6_lay.meta_off, &meta, sizeof(meta));
        const bool ok_pack = ops::pack_expert_slot_sc6(
            h_sc6.data(),
            h_u8.data() + u8_lay.gate_scale_off, gu_su8, sc6_lay.gate_scale_off,
            h_u8.data() + u8_lay.up_scale_off, gu_su8, sc6_lay.up_scale_off,
            h_u8.data() + u8_lay.down_scale_off, dn_su8, sc6_lay.down_scale_off,
            sc6_lay.meta_off);
        BATCH_CHECK_COND(ok_pack, "pack_expert_slot_sc6 failed for synthetic expert %u", e);

        dequant_nvfp4_expert_host(h_u8.data() + u8_lay.gate_data_off, h_u8.data() + u8_lay.gate_scale_off,
                                  meta.gate_weight_scale2, kInter, kHidden, h_wg_deq[e]);
        dequant_nvfp4_expert_host(h_u8.data() + u8_lay.up_data_off, h_u8.data() + u8_lay.up_scale_off,
                                  meta.up_weight_scale2, kInter, kHidden, h_wu_deq[e]);
        dequant_nvfp4_expert_host(h_u8.data() + u8_lay.down_data_off, h_u8.data() + u8_lay.down_scale_off,
                                  meta.down_weight_scale2, kHidden, kInter, h_wd_deq[e]);

        BATCH_CHECK_CUDA(cudaMalloc(&d_u8_slots[e], u8_lay.slot_bytes));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc6_slots[e], sc6_lay.slot_bytes));
        BATCH_CHECK_CUDA(cudaMemcpy(d_u8_slots[e], h_u8.data(), u8_lay.slot_bytes, cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_sc6_slots[e], h_sc6.data(), sc6_lay.slot_bytes, cudaMemcpyHostToDevice));
    }

    std::vector<float> h_x(static_cast<size_t>(kBatch) * kHidden);
    for (float& v : h_x) v = ndist(rng);

    std::vector<std::vector<std::pair<uint32_t, float>>> per_exp(kActiveUnique);
    std::uniform_int_distribution<uint32_t> edist(0u, kActiveUnique - 1u);
    std::uniform_real_distribution<float> wdist(0.1f, 0.5f);
    for (uint32_t t = 0u; t < kBatch; ++t) {
        for (uint32_t k = 0u; k < kTopK; ++k) {
            per_exp[edist(rng)].push_back({t, wdist(rng)});
        }
    }

    // Build table of size kMaxUnique with poisoned entries at [kActiveUnique..kMaxUnique-1]
    // to prove num_unique_dev < max_unique is strictly honored!
    std::vector<const uint8_t*> h_u8_ptrs(kMaxUnique, nullptr), h_sc6_ptrs(kMaxUnique, nullptr);
    std::vector<uint32_t> h_off(kMaxUnique, 0u), h_cnt(kMaxUnique, 0u), h_pair_tok;
    std::vector<float> h_pair_w;
    for (uint32_t e = 0u; e < kActiveUnique; ++e) {
        h_u8_ptrs[e] = d_u8_slots[e];
        h_sc6_ptrs[e] = d_sc6_slots[e];
        h_off[e] = static_cast<uint32_t>(h_pair_tok.size());
        h_cnt[e] = static_cast<uint32_t>(per_exp[e].size());
        for (const auto& [tok, rw] : per_exp[e]) {
            h_pair_tok.push_back(tok);
            h_pair_w.push_back(rw);
        }
    }
    for (uint32_t e = kActiveUnique; e < kMaxUnique; ++e) {
        // Poisoned pointers + non-zero count: must NEVER be dereferenced when *num_unique_dev == kActiveUnique.
        h_u8_ptrs[e] = reinterpret_cast<const uint8_t*>(0x1000ull);
        h_sc6_ptrs[e] = reinterpret_cast<const uint8_t*>(0x1000ull);
        h_off[e] = 0u;
        h_cnt[e] = 17u;
    }
    const uint32_t total_pairs = static_cast<uint32_t>(h_pair_tok.size());

    const uint8_t **d_u8_tbl = nullptr, **d_sc6_tbl = nullptr;
    uint32_t *d_off = nullptr, *d_cnt = nullptr, *d_ptok = nullptr, *d_nu = nullptr;
    float *d_pw = nullptr, *d_x = nullptr, *d_out_u8 = nullptr, *d_out_sc6 = nullptr;
    uint8_t* d_scratch = nullptr;
    const uint64_t scratch_b = ops::w4a4_batched_moe_nvfp4_scratch_bytes(kBatch, total_pairs, kHidden, kInter);
    BATCH_CHECK_CUDA(cudaMalloc(&d_u8_tbl, kMaxUnique * sizeof(uint8_t*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_sc6_tbl, kMaxUnique * sizeof(uint8_t*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_off, kMaxUnique * sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_cnt, kMaxUnique * sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_ptok, total_pairs * sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_pw, total_pairs * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_nu, sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_out_u8, h_x.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_out_sc6, h_x.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_scratch, scratch_b + 16u));

    BATCH_CHECK_CUDA(cudaMemcpy(d_u8_tbl, h_u8_ptrs.data(), kMaxUnique * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_sc6_tbl, h_sc6_ptrs.data(), kMaxUnique * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), kMaxUnique * sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), kMaxUnique * sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_ptok, h_pair_tok.data(), total_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_pw, h_pair_w.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_nu, &kActiveUnique, sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    ops::MoeRoutePlanView plan_u8{d_u8_tbl, d_off, d_cnt, d_ptok, d_pw, nullptr, d_nu, kMaxUnique, total_pairs};
    ops::MoeRoutePlanView plan_sc6{d_sc6_tbl, d_off, d_cnt, d_ptok, d_pw, nullptr, d_nu, kMaxUnique, total_pairs};

    // Guardrail check: misaligned scratch_dev must fail BEFORE zeroing out_f32_dev.
    {
        std::vector<float> sentinel(h_x.size(), 42.25f);
        BATCH_CHECK_CUDA(cudaMemcpy(d_out_sc6, sentinel.data(), sentinel.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::string err;
        BATCH_CHECK_COND(!ops::w4a4_batched_moe_nvfp4_gemm(plan_sc6, sc6_lay, d_x, d_out_sc6, kBatch,
                                                           d_scratch + 8u, nullptr, err, true),
                         "misaligned scratch_dev must be rejected");
        BATCH_CHECK_COND(!err.empty(), "misaligned scratch_dev must populate err");
        std::vector<float> check_out(h_x.size());
        BATCH_CHECK_CUDA(cudaMemcpy(check_out.data(), d_out_sc6, check_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        BATCH_CHECK_COND(check_out[0] == 42.25f && check_out.back() == 42.25f,
                         "failed MoE call must not zero/mutate out_f32_dev (got %g / %g)",
                         check_out[0], check_out.back());
    }

    std::string err;
    for (int sc = 0; sc < 2; ++sc) {
        u8_lay.gate_softcap = (sc == 1) ? 10.0f : 0.0f;
        u8_lay.up_softcap = (sc == 1) ? 14.0f : 0.0f;
        sc6_lay.gate_softcap = u8_lay.gate_softcap;
        sc6_lay.up_softcap = u8_lay.up_softcap;

        BATCH_CHECK_OK(ops::w4a4_batched_moe_nvfp4_gemm(plan_u8, u8_lay, d_x, d_out_u8, kBatch, d_scratch, nullptr, err, true));
        BATCH_CHECK_OK(ops::w4a4_batched_moe_nvfp4_gemm(plan_sc6, sc6_lay, d_x, d_out_sc6, kBatch, d_scratch, nullptr, err, true));
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_out_u8(h_x.size()), h_out_sc6(h_x.size());
        BATCH_CHECK_CUDA(cudaMemcpy(h_out_u8.data(), d_out_u8, h_out_u8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(h_out_sc6.data(), d_out_sc6, h_out_sc6.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const VecStats sc6_vs_u8 = compare_vectors(h_out_u8, h_out_sc6);

        // Also compare against exact FP32 dequantized reference.
        std::vector<float> h_ref(h_x.size(), 0.0f);
        for (uint32_t e = 0u; e < kActiveUnique; ++e) {
            for (const auto& [tok, rw] : per_exp[e]) {
                const float* xp = h_x.data() + static_cast<size_t>(tok) * kHidden;
                std::vector<float> inter(kInter, 0.0f);
                for (uint32_t m = 0u; m < kInter; ++m) {
                    double ga = 0.0, ua = 0.0;
                    const float* gp = h_wg_deq[e].data() + static_cast<size_t>(m) * kHidden;
                    const float* up = h_wu_deq[e].data() + static_cast<size_t>(m) * kHidden;
                    for (uint32_t c = 0u; c < kHidden; ++c) {
                        ga += static_cast<double>(xp[c]) * static_cast<double>(gp[c]);
                        ua += static_cast<double>(xp[c]) * static_cast<double>(up[c]);
                    }
                    inter[m] = swiglu_softcap_host(static_cast<float>(ga), static_cast<float>(ua),
                                                   sc6_lay.gate_softcap, sc6_lay.up_softcap);
                }
                for (uint32_t h = 0u; h < kHidden; ++h) {
                    double da = 0.0;
                    const float* dp = h_wd_deq[e].data() + static_cast<size_t>(h) * kInter;
                    for (uint32_t m = 0u; m < kInter; ++m) da += static_cast<double>(inter[m]) * static_cast<double>(dp[m]);
                    h_ref[static_cast<size_t>(tok) * kHidden + h] += static_cast<float>(da) * rw;
                }
            }
        }
        const VecStats sc6_vs_ref = compare_vectors(h_ref, h_out_sc6);
        std::printf("[batched_w4a4] MoE SC6 (nu=%u<%u) softcap=%d: sc6_vs_u8(cos=%.8f max_abs=%.2e) "
                    "sc6_vs_ref(cos=%.6f rel_l2=%.5f)\n",
                    kActiveUnique, kMaxUnique, sc, sc6_vs_u8.cos_sim, sc6_vs_u8.max_abs,
                    sc6_vs_ref.cos_sim, sc6_vs_ref.rel_l2);
        BATCH_CHECK_COND(sc6_vs_u8.max_abs <= 1e-4, "SC6 vs u8 MoE mismatch: %.2e", sc6_vs_u8.max_abs);
        BATCH_CHECK_COND(sc6_vs_u8.cos_sim >= 0.999999, "SC6 vs u8 MoE cos too low: %.8f", sc6_vs_u8.cos_sim);
        BATCH_CHECK_COND(sc6_vs_ref.cos_sim >= 0.985, "SC6 vs FP32 ref cos too low: %.6f", sc6_vs_ref.cos_sim);
    }

    for (uint32_t e = 0u; e < kActiveUnique; ++e) {
        BATCH_CHECK_CUDA(cudaFree(d_u8_slots[e]));
        BATCH_CHECK_CUDA(cudaFree(d_sc6_slots[e]));
    }
    BATCH_CHECK_CUDA(cudaFree(d_u8_tbl));
    BATCH_CHECK_CUDA(cudaFree(d_sc6_tbl));
    BATCH_CHECK_CUDA(cudaFree(d_off));
    BATCH_CHECK_CUDA(cudaFree(d_cnt));
    BATCH_CHECK_CUDA(cudaFree(d_ptok));
    BATCH_CHECK_CUDA(cudaFree(d_pw));
    BATCH_CHECK_CUDA(cudaFree(d_nu));
    BATCH_CHECK_CUDA(cudaFree(d_x));
    BATCH_CHECK_CUDA(cudaFree(d_out_u8));
    BATCH_CHECK_CUDA(cudaFree(d_out_sc6));
    BATCH_CHECK_CUDA(cudaFree(d_scratch));
}

void verify_ragged_gdn_fp16_parity(uint32_t num_slots, bool inplace_z) {
    constexpr uint32_t kHk = 16u;
    constexpr uint32_t kHv = 32u;
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kKeyDim = kHk * kHeadDim;
    constexpr uint32_t kValDim = kHv * kHeadDim;
    constexpr uint32_t kQkvStride = 2u * kKeyDim + kValDim;
    constexpr float kEps = 1e-6f;
    constexpr size_t kStateElems = static_cast<size_t>(kHv) * kHeadDim * kHeadDim;

    std::mt19937 rng(404u + num_slots + (inplace_z ? 100u : 0u));
    std::normal_distribution<float> ndist(0.0f, 0.25f);
    std::uniform_real_distribution<float> gdist(-2.0f, 0.2f);

    // Ragged token counts: mix of decode (1), ragged prefill chunks (3, 5, 13, 64), and idle slot (0).
    const uint32_t pattern[] = {1u, 1u, 5u, 1u, 13u, 0u, 64u, 2u};
    std::vector<uint32_t> h_off(num_slots), h_cnt(num_slots);
    uint32_t total_tokens = 0u;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        h_off[s] = total_tokens;
        h_cnt[s] = pattern[s % (sizeof(pattern) / sizeof(pattern[0]))];
        total_tokens += h_cnt[s];
    }

    std::vector<float> h_conv_w(static_cast<size_t>(kQkvStride) * 4u);
    std::vector<float> h_dt_bias(kHv), h_a_negexp(kHv), h_gamma(kHeadDim);
    for (float& v : h_conv_w) v = ndist(rng);
    for (float& v : h_dt_bias) v = gdist(rng);
    for (float& v : h_a_negexp) v = -std::fabs(ndist(rng)) - 0.1f;
    for (float& v : h_gamma) v = 0.8f + 0.2f * ndist(rng);

    std::vector<float> h_qkv_in(static_cast<size_t>(total_tokens) * kQkvStride);
    std::vector<float> h_alpha(static_cast<size_t>(total_tokens) * kHv);
    std::vector<float> h_beta_in(static_cast<size_t>(total_tokens) * kHv);
    std::vector<float> h_z(static_cast<size_t>(total_tokens) * kValDim);
    for (float& v : h_qkv_in) v = ndist(rng);
    for (float& v : h_alpha) v = gdist(rng);
    for (float& v : h_beta_in) v = ndist(rng);
    for (float& v : h_z) v = ndist(rng);

    float *d_conv_w = nullptr, *d_dt_bias = nullptr, *d_a_negexp = nullptr, *d_gamma = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_conv_w, h_conv_w.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_dt_bias, h_dt_bias.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_a_negexp, h_a_negexp.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_dt_bias, h_dt_bias.data(), h_dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_a_negexp, h_a_negexp.data(), h_a_negexp.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Allocate per-slot states & conv histories for BOTH ragged and single-slot reference.
    std::vector<uint16_t*> d_rag_states(num_slots, nullptr), d_ref_states(num_slots, nullptr);
    std::vector<float*> d_rag_hists(num_slots, nullptr), d_ref_hists(num_slots, nullptr);
    std::vector<std::vector<uint16_t>> init_states(num_slots, std::vector<uint16_t>(kStateElems));
    std::vector<std::vector<float>> init_hists(num_slots, std::vector<float>(static_cast<size_t>(kQkvStride) * 3u));

    for (uint32_t s = 0u; s < num_slots; ++s) {
        for (uint16_t& h : init_states[s]) h = f32_to_f16_host(ndist(rng));
        for (float& v : init_hists[s]) v = ndist(rng);

        BATCH_CHECK_CUDA(cudaMalloc(&d_rag_states[s], kStateElems * sizeof(uint16_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_ref_states[s], kStateElems * sizeof(uint16_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_rag_hists[s], init_hists[s].size() * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_ref_hists[s], init_hists[s].size() * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMemcpy(d_rag_states[s], init_states[s].data(), kStateElems * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_ref_states[s], init_states[s].data(), kStateElems * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_rag_hists[s], init_hists[s].data(), init_hists[s].size() * sizeof(float),
                                    cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_ref_hists[s], init_hists[s].data(), init_hists[s].size() * sizeof(float),
                                    cudaMemcpyHostToDevice));
    }

    float *d_qkv_rag = nullptr, *d_qkv_ref = nullptr;
    float *d_alpha = nullptr, *d_beta_in = nullptr;
    float *d_gate_rag = nullptr, *d_beta_rag = nullptr, *d_gate_ref = nullptr, *d_beta_ref = nullptr;
    float *d_z_rag = nullptr, *d_out_rag = nullptr, *d_z_ref = nullptr, *d_out_ref = nullptr, *d_raw_ref = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_qkv_rag, h_qkv_in.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_qkv_ref, h_qkv_in.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_alpha, h_alpha.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_beta_in, h_beta_in.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_gate_rag, h_alpha.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_beta_rag, h_beta_in.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_gate_ref, h_alpha.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_beta_ref, h_beta_in.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_z_rag, h_z.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_out_rag, h_z.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_z_ref, h_z.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_out_ref, h_z.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_raw_ref, h_z.size() * sizeof(float)));

    BATCH_CHECK_CUDA(cudaMemcpy(d_qkv_rag, h_qkv_in.data(), h_qkv_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_qkv_ref, h_qkv_in.data(), h_qkv_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_beta_in, h_beta_in.data(), h_beta_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_z_rag, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_z_ref, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));

    void** d_state_ptrs = nullptr;
    float** d_hist_ptrs = nullptr;
    uint32_t *d_off = nullptr, *d_cnt = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_state_ptrs, num_slots * sizeof(void*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_hist_ptrs, num_slots * sizeof(float*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_off, num_slots * sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_cnt, num_slots * sizeof(uint32_t)));
    std::vector<void*> h_state_ptrs(num_slots);
    for (uint32_t s = 0u; s < num_slots; ++s) h_state_ptrs[s] = d_rag_states[s];
    BATCH_CHECK_CUDA(cudaMemcpy(d_state_ptrs, h_state_ptrs.data(), num_slots * sizeof(void*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_hist_ptrs, d_rag_hists.data(), num_slots * sizeof(float*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), num_slots * sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), num_slots * sizeof(uint32_t), cudaMemcpyHostToDevice));

    gdn::RaggedGdnSlotTable table{};
    table.state_ptrs = d_state_ptrs;
    table.state_scale_ptrs = nullptr;
    table.conv_hist_ptrs = d_hist_ptrs;
    table.slot_token_off = d_off;
    table.slot_token_cnt = d_cnt;
    table.num_slots = num_slots;
    table.state_is_fp8 = false;

    std::string err;
    // Run ragged preprocess (in-place on d_qkv_rag) + ragged FP16 recurrence.
    BATCH_CHECK_OK(gdn::gdn_conv_silu_preprocess_ragged(
        table, d_qkv_rag, d_conv_w, d_qkv_rag, d_alpha, d_beta_in, d_dt_bias, d_a_negexp,
        d_gate_rag, d_beta_rag, total_tokens, kQkvStride, kKeyDim, kHk, kHv, kHeadDim, kEps, nullptr, err));

    const uint64_t prev_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::gdn_ragged_fp16);
    float* d_out_target = inplace_z ? d_z_rag : d_out_rag;
    BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(
        table, d_qkv_rag, d_gate_rag, d_beta_rag, d_out_target, total_tokens, kQkvStride, kKeyDim, kHk, kHv,
        nullptr, err, d_z_rag, d_gamma, kEps));
    const uint64_t next_cnt = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::gdn_ragged_fp16);
    BATCH_CHECK_COND(next_cnt == prev_cnt + 1u, "gdn_ragged_fp16 counter did not increment");

    // Run independent single-slot references.
    for (uint32_t s = 0u; s < num_slots; ++s) {
        if (h_cnt[s] == 0u) continue;
        const size_t qoff = static_cast<size_t>(h_off[s]) * kQkvStride;
        const size_t aboff = static_cast<size_t>(h_off[s]) * kHv;
        const size_t ooff = static_cast<size_t>(h_off[s]) * kValDim;
        BATCH_CHECK_OK(gdn::gdn_conv_silu_preprocess_window(
            d_ref_hists[s], d_qkv_ref + qoff, d_conv_w, d_qkv_ref + qoff,
            d_alpha + aboff, d_beta_in + aboff, d_dt_bias, d_a_negexp,
            d_gate_ref + aboff, d_beta_ref + aboff, h_cnt[s], kQkvStride, kKeyDim, kHk, kHv, kHeadDim, kEps,
            nullptr, err));
        BATCH_CHECK_OK(gdn::gdn_recurrent_window_f16(
            d_ref_states[s], d_qkv_ref + qoff, d_gate_ref + aboff, d_beta_ref + aboff,
            d_out_ref + ooff, h_cnt[s], kQkvStride, kKeyDim, kHk, kHv, nullptr, err,
            d_z_ref + ooff, d_gamma, kEps, true, d_raw_ref + ooff));
    }
    BATCH_CHECK_CUDA(cudaDeviceSynchronize());

    // Compare preprocessed QKV, gate, beta, outputs, conv histories, and final FP16 states.
    std::vector<float> h_qkv_got(h_qkv_in.size()), h_qkv_r(h_qkv_in.size());
    std::vector<float> h_gate_got(h_alpha.size()), h_gate_r(h_alpha.size());
    std::vector<float> h_beta_got(h_beta_in.size()), h_beta_r(h_beta_in.size());
    std::vector<float> h_out_got(h_z.size()), h_out_r(h_z.size());
    BATCH_CHECK_CUDA(cudaMemcpy(h_qkv_got.data(), d_qkv_rag, h_qkv_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_qkv_r.data(), d_qkv_ref, h_qkv_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_gate_got.data(), d_gate_rag, h_gate_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_gate_r.data(), d_gate_ref, h_gate_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_beta_got.data(), d_beta_rag, h_beta_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_beta_r.data(), d_beta_ref, h_beta_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_out_got.data(), d_out_target, h_out_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_out_r.data(), d_out_ref, h_out_r.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const VecStats qkv_st = compare_vectors(h_qkv_r, h_qkv_got);
    const VecStats gate_st = compare_vectors(h_gate_r, h_gate_got);
    const VecStats beta_st = compare_vectors(h_beta_r, h_beta_got);
    const VecStats out_st = compare_vectors(h_out_r, h_out_got);

    double max_hist_diff = 0.0;
    double max_state_diff = 0.0;
    size_t idle_diffs = 0u;
    std::vector<float> h_hist_got(static_cast<size_t>(kQkvStride) * 3u), h_hist_r(h_hist_got.size());
    std::vector<uint16_t> h_st_got(kStateElems), h_st_r(kStateElems);
    for (uint32_t s = 0u; s < num_slots; ++s) {
        BATCH_CHECK_CUDA(cudaMemcpy(h_hist_got.data(), d_rag_hists[s], h_hist_got.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(h_hist_r.data(), d_ref_hists[s], h_hist_r.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(h_st_got.data(), d_rag_states[s], kStateElems * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(h_st_r.data(), d_ref_states[s], kStateElems * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_hist_got.size(); ++i) {
            max_hist_diff = std::max(max_hist_diff, static_cast<double>(std::fabs(h_hist_got[i] - h_hist_r[i])));
        }
        for (size_t i = 0; i < kStateElems; ++i) {
            if (h_cnt[s] == 0u && h_st_got[i] != h_st_r[i]) ++idle_diffs;
            max_state_diff = std::max(max_state_diff,
                                      static_cast<double>(std::fabs(f16_to_f32_host(h_st_got[i]) - f16_to_f32_host(h_st_r[i]))));
        }
    }

    std::printf("[ragged_gdn] FP16 C=%2u inplace_z=%d tok=%3u: qkv_max=%.2e gate_max=%.2e beta_max=%.2e "
                "out_max=%.2e hist_max=%.2e state_max=%.2e idle_diffs=%zu\n",
                num_slots, inplace_z ? 1 : 0, total_tokens, qkv_st.max_abs, gate_st.max_abs, beta_st.max_abs,
                out_st.max_abs, max_hist_diff, max_state_diff, idle_diffs);

    BATCH_CHECK_COND(qkv_st.max_abs <= 1e-6, "ragged conv_silu_preprocess qkv diff: %.2e", qkv_st.max_abs);
    BATCH_CHECK_COND(gate_st.max_abs == 0.0, "ragged gate diff: %.2e", gate_st.max_abs);
    BATCH_CHECK_COND(beta_st.max_abs == 0.0, "ragged beta diff: %.2e", beta_st.max_abs);
    BATCH_CHECK_COND(max_hist_diff == 0.0, "ragged conv history diff: %.2e", max_hist_diff);
    BATCH_CHECK_COND(out_st.max_abs <= 1e-5, "ragged FP16 output diff: %.2e", out_st.max_abs);
    BATCH_CHECK_COND(max_state_diff <= 1e-5, "ragged FP16 state diff: %.2e", max_state_diff);
    BATCH_CHECK_COND(idle_diffs == 0u, "idle slot had %zu state bit diffs (cross-slot bleed!)", idle_diffs);

    for (uint32_t s = 0u; s < num_slots; ++s) {
        BATCH_CHECK_CUDA(cudaFree(d_rag_states[s]));
        BATCH_CHECK_CUDA(cudaFree(d_ref_states[s]));
        BATCH_CHECK_CUDA(cudaFree(d_rag_hists[s]));
        BATCH_CHECK_CUDA(cudaFree(d_ref_hists[s]));
    }
    BATCH_CHECK_CUDA(cudaFree(d_state_ptrs));
    BATCH_CHECK_CUDA(cudaFree(d_hist_ptrs));
    BATCH_CHECK_CUDA(cudaFree(d_off));
    BATCH_CHECK_CUDA(cudaFree(d_cnt));
    BATCH_CHECK_CUDA(cudaFree(d_qkv_rag));
    BATCH_CHECK_CUDA(cudaFree(d_qkv_ref));
    BATCH_CHECK_CUDA(cudaFree(d_alpha));
    BATCH_CHECK_CUDA(cudaFree(d_beta_in));
    BATCH_CHECK_CUDA(cudaFree(d_gate_rag));
    BATCH_CHECK_CUDA(cudaFree(d_beta_rag));
    BATCH_CHECK_CUDA(cudaFree(d_gate_ref));
    BATCH_CHECK_CUDA(cudaFree(d_beta_ref));
    BATCH_CHECK_CUDA(cudaFree(d_z_rag));
    BATCH_CHECK_CUDA(cudaFree(d_out_rag));
    BATCH_CHECK_CUDA(cudaFree(d_z_ref));
    BATCH_CHECK_CUDA(cudaFree(d_out_ref));
    BATCH_CHECK_CUDA(cudaFree(d_raw_ref));
    BATCH_CHECK_CUDA(cudaFree(d_conv_w));
    BATCH_CHECK_CUDA(cudaFree(d_dt_bias));
    BATCH_CHECK_CUDA(cudaFree(d_a_negexp));
    BATCH_CHECK_CUDA(cudaFree(d_gamma));
}

void verify_leapquant_fp8_roundtrip_and_multistep() {
    constexpr uint32_t kSlots = 16u;
    constexpr uint32_t kSteps = 32u;
    constexpr uint32_t kHk = 16u;
    constexpr uint32_t kHv = 32u;
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kKeyDim = kHk * kHeadDim;
    constexpr uint32_t kValDim = kHv * kHeadDim;
    constexpr uint32_t kQkvStride = 2u * kKeyDim + kValDim;
    constexpr float kEps = 1e-6f;
    constexpr size_t kStateElems = static_cast<size_t>(kHv) * kHeadDim * kHeadDim;
    constexpr size_t kScaleElems = static_cast<size_t>(kHv) * kHeadDim;

    std::mt19937 rng(505u);
    std::normal_distribution<float> ndist(0.0f, 0.2f);
    std::uniform_real_distribution<float> gdist(-0.35f, -0.02f);  // realistic decay exp(-0.02..-0.35)
    std::uniform_real_distribution<float> bdist(0.05f, 0.4f);

    // 1. Direct f16 -> fp8 -> f16 round-trip accuracy check (including heterogeneous row scales & zero row).
    std::vector<uint16_t> h_s_f16(kStateElems);
    for (uint32_t r = 0u; r < kHv * kHeadDim; ++r) {
        const float row_mag = (r == 0u) ? 0.0f : std::pow(2.0f, static_cast<float>(static_cast<int>(r % 7u) - 3));
        for (uint32_t c = 0u; c < kHeadDim; ++c) {
            h_s_f16[static_cast<size_t>(r) * kHeadDim + c] = f32_to_f16_host(ndist(rng) * row_mag);
        }
    }
    uint16_t *d_src_f16 = nullptr, *d_rt_f16 = nullptr;
    uint8_t* d_rt_fp8 = nullptr;
    float* d_rt_sc = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_src_f16, kStateElems * sizeof(uint16_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_rt_f16, kStateElems * sizeof(uint16_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_rt_fp8, gdn::gdn_fp8_layer_data_bytes(kHv)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_rt_sc, gdn::gdn_fp8_layer_scale_bytes(kHv)));
    BATCH_CHECK_CUDA(cudaMemcpy(d_src_f16, h_s_f16.data(), kStateElems * sizeof(uint16_t), cudaMemcpyHostToDevice));

    std::string err;
    BATCH_CHECK_OK(gdn::gdn_state_f16_to_fp8(d_src_f16, d_rt_fp8, d_rt_sc, kHv, nullptr, err));
    BATCH_CHECK_OK(gdn::gdn_state_fp8_to_f16(d_rt_fp8, d_rt_sc, d_rt_f16, kHv, nullptr, err));
    BATCH_CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_rt_f16(kStateElems);
    std::vector<float> h_rt_sc(kScaleElems);
    BATCH_CHECK_CUDA(cudaMemcpy(h_rt_f16.data(), d_rt_f16, kStateElems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_rt_sc.data(), d_rt_sc, kScaleElems * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> f_orig(kStateElems), f_rt(kStateElems);
    for (size_t i = 0; i < kStateElems; ++i) {
        f_orig[i] = f16_to_f32_host(h_s_f16[i]);
        f_rt[i] = f16_to_f32_host(h_rt_f16[i]);
    }
    const VecStats rt_st = compare_vectors(f_orig, f_rt);
    BATCH_CHECK_COND(std::fabs(h_rt_sc[0] - 1e-12f) < 1e-18f, "zero row scale must clamp to 1e-12f: %g", h_rt_sc[0]);
    std::printf("[ragged_gdn] LeapQuant FP8 round-trip: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                rt_st.cos_sim, rt_st.rel_l2, rt_st.max_abs);
    BATCH_CHECK_COND(rt_st.cos_sim >= 0.998, "FP8 state round-trip cos too low: %.6f", rt_st.cos_sim);

    BATCH_CHECK_CUDA(cudaFree(d_src_f16));
    BATCH_CHECK_CUDA(cudaFree(d_rt_f16));
    BATCH_CHECK_CUDA(cudaFree(d_rt_fp8));
    BATCH_CHECK_CUDA(cudaFree(d_rt_sc));

    // 2. 32-step decode drift across 16 slots: LeapQuant FP8 vs FP16 state.
    std::vector<uint16_t*> d_f16_states(kSlots, nullptr);
    std::vector<uint8_t*> d_fp8_states(kSlots, nullptr);
    std::vector<float*> d_fp8_scales(kSlots, nullptr);
    for (uint32_t s = 0u; s < kSlots; ++s) {
        std::vector<uint16_t> init_s(kStateElems);
        for (uint16_t& h : init_s) h = f32_to_f16_host(ndist(rng));
        BATCH_CHECK_CUDA(cudaMalloc(&d_f16_states[s], kStateElems * sizeof(uint16_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_fp8_states[s], gdn::gdn_fp8_layer_data_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_fp8_scales[s], gdn::gdn_fp8_layer_scale_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMemcpy(d_f16_states[s], init_s.data(), kStateElems * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice));
        BATCH_CHECK_OK(gdn::gdn_state_f16_to_fp8(d_f16_states[s], d_fp8_states[s], d_fp8_scales[s], kHv, nullptr, err));
    }

    std::vector<uint32_t> h_off(kSlots), h_cnt(kSlots, 1u);
    for (uint32_t s = 0u; s < kSlots; ++s) h_off[s] = s;
    void **d_f16_ptrs = nullptr, **d_fp8_ptrs = nullptr;
    float** d_sc_ptrs = nullptr;
    uint32_t *d_off = nullptr, *d_cnt = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_f16_ptrs, kSlots * sizeof(void*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_fp8_ptrs, kSlots * sizeof(void*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_sc_ptrs, kSlots * sizeof(float*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_off, kSlots * sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_cnt, kSlots * sizeof(uint32_t)));
    std::vector<void*> h_f16_p(kSlots), h_fp8_p(kSlots);
    for (uint32_t s = 0u; s < kSlots; ++s) {
        h_f16_p[s] = d_f16_states[s];
        h_fp8_p[s] = d_fp8_states[s];
    }
    BATCH_CHECK_CUDA(cudaMemcpy(d_f16_ptrs, h_f16_p.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_fp8_ptrs, h_fp8_p.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_sc_ptrs, d_fp8_scales.data(), kSlots * sizeof(float*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), kSlots * sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), kSlots * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<float> h_gamma(kHeadDim);
    for (float& v : h_gamma) v = 0.9f + 0.1f * ndist(rng);
    float *d_gamma = nullptr, *d_qkv = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr;
    float *d_out_f16 = nullptr, *d_out_fp8 = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_gamma, kHeadDim * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_qkv, static_cast<size_t>(kSlots) * kQkvStride * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_gate, static_cast<size_t>(kSlots) * kHv * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_beta, static_cast<size_t>(kSlots) * kHv * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_z, static_cast<size_t>(kSlots) * kValDim * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_out_f16, static_cast<size_t>(kSlots) * kValDim * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_out_fp8, static_cast<size_t>(kSlots) * kValDim * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), kHeadDim * sizeof(float), cudaMemcpyHostToDevice));

    gdn::RaggedGdnSlotTable tab_f16{d_f16_ptrs, nullptr, nullptr, d_off, d_cnt, kSlots, false};
    gdn::RaggedGdnSlotTable tab_fp8{d_fp8_ptrs, d_sc_ptrs, nullptr, d_off, d_cnt, kSlots, true};

    std::vector<float> h_qkv(static_cast<size_t>(kSlots) * kQkvStride);
    std::vector<float> h_gate(static_cast<size_t>(kSlots) * kHv);
    std::vector<float> h_beta(static_cast<size_t>(kSlots) * kHv);
    std::vector<float> h_z(static_cast<size_t>(kSlots) * kValDim);
    std::vector<float> h_out_f16(static_cast<size_t>(kSlots) * kValDim);
    std::vector<float> h_out_fp8(static_cast<size_t>(kSlots) * kValDim);

    double min_cos = 1.0, worst_max_abs = 0.0, worst_kld = 0.0;
    const uint64_t fp8_prev = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::gdn_ragged_fp8);

    for (uint32_t step = 0u; step < kSteps; ++step) {
        // Generate L2-normalized Q/K and realistic V, gate, beta, z per slot.
        for (uint32_t s = 0u; s < kSlots; ++s) {
            float* qt = h_qkv.data() + static_cast<size_t>(s) * kQkvStride;
            for (uint32_t h = 0u; h < 2u * kHk; ++h) {
                float sq = 0.0f;
                for (uint32_t d = 0u; d < kHeadDim; ++d) {
                    const float x = ndist(rng);
                    qt[h * kHeadDim + d] = x;
                    sq += x * x;
                }
                const float inv = 1.0f / std::sqrt(sq + kEps);
                for (uint32_t d = 0u; d < kHeadDim; ++d) qt[h * kHeadDim + d] *= inv;
            }
            for (uint32_t d = 0u; d < kValDim; ++d) qt[2u * kKeyDim + d] = ndist(rng);
            for (uint32_t h = 0u; h < kHv; ++h) {
                h_gate[s * kHv + h] = gdist(rng);
                h_beta[s * kHv + h] = bdist(rng);
            }
            for (uint32_t d = 0u; d < kValDim; ++d) h_z[s * kValDim + d] = ndist(rng);
        }

        BATCH_CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));

        BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(
            tab_f16, d_qkv, d_gate, d_beta, d_out_f16, kSlots, kQkvStride, kKeyDim, kHk, kHv,
            nullptr, err, d_z, d_gamma, kEps));
        BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(
            tab_fp8, d_qkv, d_gate, d_beta, d_out_fp8, kSlots, kQkvStride, kKeyDim, kHk, kHv,
            nullptr, err, d_z, d_gamma, kEps));
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());

        BATCH_CHECK_CUDA(cudaMemcpy(h_out_f16.data(), d_out_f16, h_out_f16.size() * sizeof(float), cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(h_out_fp8.data(), d_out_fp8, h_out_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const VecStats st = compare_vectors(h_out_f16, h_out_fp8);
        min_cos = std::min(min_cos, st.cos_sim);
        worst_max_abs = std::max(worst_max_abs, st.max_abs);
        if (step == 0u || step == kSteps - 1u) {
            const double kld = compute_synthetic_kld(h_out_f16, h_out_fp8, kSlots, kValDim, 256u, 900u + step);
            worst_kld = std::max(worst_kld, kld);
        }
    }

    const uint64_t fp8_next = extensa::dispatch::dispatch_count(extensa::dispatch::KernelId::gdn_ragged_fp8);
    BATCH_CHECK_COND(fp8_next == fp8_prev + kSteps, "gdn_ragged_fp8 counter mismatch: %llu vs %llu",
                     static_cast<unsigned long long>(fp8_next), static_cast<unsigned long long>(fp8_prev + kSteps));

    std::printf("[ragged_gdn] LeapQuant FP8 32-step x 16-slot drift: min_cos=%.6f max_abs=%.5f synthetic_kld=%.6f\n",
                min_cos, worst_max_abs, worst_kld);
    BATCH_CHECK_COND(min_cos >= 0.995, "LeapQuant FP8 32-step min_cos too low: %.6f", min_cos);
    BATCH_CHECK_COND(worst_kld <= 0.001, "LeapQuant FP8 32-step synthetic KLD too high: %.6f", worst_kld);

    for (uint32_t s = 0u; s < kSlots; ++s) {
        BATCH_CHECK_CUDA(cudaFree(d_f16_states[s]));
        BATCH_CHECK_CUDA(cudaFree(d_fp8_states[s]));
        BATCH_CHECK_CUDA(cudaFree(d_fp8_scales[s]));
    }
    BATCH_CHECK_CUDA(cudaFree(d_f16_ptrs));
    BATCH_CHECK_CUDA(cudaFree(d_fp8_ptrs));
    BATCH_CHECK_CUDA(cudaFree(d_sc_ptrs));
    BATCH_CHECK_CUDA(cudaFree(d_off));
    BATCH_CHECK_CUDA(cudaFree(d_cnt));
    BATCH_CHECK_CUDA(cudaFree(d_gamma));
    BATCH_CHECK_CUDA(cudaFree(d_qkv));
    BATCH_CHECK_CUDA(cudaFree(d_gate));
    BATCH_CHECK_CUDA(cudaFree(d_beta));
    BATCH_CHECK_CUDA(cudaFree(d_z));
    BATCH_CHECK_CUDA(cudaFree(d_out_f16));
    BATCH_CHECK_CUDA(cudaFree(d_out_fp8));
}

void verify_ragged_gdn_fp8_inplace_and_guards() {
    constexpr uint32_t kSlots = 8u;
    constexpr uint32_t kHk = 16u;
    constexpr uint32_t kHv = 32u;
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kKeyDim = kHk * kHeadDim;
    constexpr uint32_t kValDim = kHv * kHeadDim;
    constexpr uint32_t kQkvStride = 2u * kKeyDim + kValDim;
    constexpr float kEps = 1e-6f;
    constexpr size_t kStateElems = static_cast<size_t>(kHv) * kHeadDim * kHeadDim;

    std::mt19937 rng(808u);
    std::normal_distribution<float> ndist(0.0f, 0.25f);
    std::uniform_real_distribution<float> gdist(-0.35f, -0.02f);
    std::uniform_real_distribution<float> bdist(0.05f, 0.4f);

    const uint32_t h_cnt_arr[kSlots] = {1u, 4u, 0u, 1u, 7u, 2u, 1u, 3u};
    std::vector<uint32_t> h_off(kSlots), h_cnt(kSlots);
    uint32_t total_tokens = 0u;
    for (uint32_t s = 0u; s < kSlots; ++s) {
        h_off[s] = total_tokens;
        h_cnt[s] = h_cnt_arr[s];
        total_tokens += h_cnt[s];
    }

    std::vector<uint8_t*> d_fp8_a(kSlots, nullptr), d_fp8_b(kSlots, nullptr);
    std::vector<float*> d_sc_a(kSlots, nullptr), d_sc_b(kSlots, nullptr);
    std::vector<void*> h_pa(kSlots), h_pb(kSlots);
    uint16_t* d_tmp_f16 = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_tmp_f16, kStateElems * sizeof(uint16_t)));

    std::string err;
    for (uint32_t s = 0u; s < kSlots; ++s) {
        std::vector<uint16_t> init_f16(kStateElems);
        for (uint16_t& h : init_f16) h = f32_to_f16_host(ndist(rng));
        BATCH_CHECK_CUDA(cudaMemcpy(d_tmp_f16, init_f16.data(), kStateElems * sizeof(uint16_t), cudaMemcpyHostToDevice));

        BATCH_CHECK_CUDA(cudaMalloc(&d_fp8_a[s], gdn::gdn_fp8_layer_data_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_fp8_b[s], gdn::gdn_fp8_layer_data_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc_a[s], gdn::gdn_fp8_layer_scale_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc_b[s], gdn::gdn_fp8_layer_scale_bytes(kHv)));
        BATCH_CHECK_OK(gdn::gdn_state_f16_to_fp8(d_tmp_f16, d_fp8_a[s], d_sc_a[s], kHv, nullptr, err));
        BATCH_CHECK_CUDA(cudaMemcpy(d_fp8_b[s], d_fp8_a[s], gdn::gdn_fp8_layer_data_bytes(kHv), cudaMemcpyDeviceToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_sc_b[s], d_sc_a[s], gdn::gdn_fp8_layer_scale_bytes(kHv), cudaMemcpyDeviceToDevice));
        h_pa[s] = d_fp8_a[s];
        h_pb[s] = d_fp8_b[s];
    }

    // 1. Verify in-place out == z in LeapQuant FP8 mode is bit-exact with out != z.
    std::vector<float> h_qkv(static_cast<size_t>(total_tokens) * kQkvStride);
    std::vector<float> h_gate(static_cast<size_t>(total_tokens) * kHv);
    std::vector<float> h_beta(static_cast<size_t>(total_tokens) * kHv);
    std::vector<float> h_z(static_cast<size_t>(total_tokens) * kValDim);
    std::vector<float> h_gamma(kHeadDim);
    for (float& v : h_qkv) v = ndist(rng) * 0.1f;
    for (float& v : h_gate) v = gdist(rng);
    for (float& v : h_beta) v = bdist(rng);
    for (float& v : h_z) v = ndist(rng);
    for (float& v : h_gamma) v = 0.85f + 0.15f * ndist(rng);

    void **d_pa = nullptr, **d_pb = nullptr;
    float **d_sca = nullptr, **d_scb = nullptr;
    uint32_t *d_off = nullptr, *d_cnt = nullptr;
    float *d_qkv = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z_a = nullptr, *d_z_b = nullptr;
    float *d_out_a = nullptr, *d_gamma = nullptr;
    BATCH_CHECK_CUDA(cudaMalloc(&d_pa, kSlots * sizeof(void*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_pb, kSlots * sizeof(void*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_sca, kSlots * sizeof(float*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_scb, kSlots * sizeof(float*)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_off, kSlots * sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_cnt, kSlots * sizeof(uint32_t)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_qkv, (h_qkv.size() + 4u) * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_z_a, h_z.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_z_b, h_z.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_out_a, h_z.size() * sizeof(float)));
    BATCH_CHECK_CUDA(cudaMalloc(&d_gamma, kHeadDim * sizeof(float)));

    BATCH_CHECK_CUDA(cudaMemcpy(d_pa, h_pa.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_pb, h_pb.data(), kSlots * sizeof(void*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_sca, d_sc_a.data(), kSlots * sizeof(float*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_scb, d_sc_b.data(), kSlots * sizeof(float*), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), kSlots * sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), kSlots * sizeof(uint32_t), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_z_a, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_z_b, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    BATCH_CHECK_CUDA(cudaMemcpy(d_gamma, h_gamma.data(), kHeadDim * sizeof(float), cudaMemcpyHostToDevice));

    gdn::RaggedGdnSlotTable tab_a{d_pa, d_sca, nullptr, d_off, d_cnt, kSlots, true};
    gdn::RaggedGdnSlotTable tab_b{d_pb, d_scb, nullptr, d_off, d_cnt, kSlots, true};

    // Host validation guardrails: bad key_dim and misaligned qkv_dev must fail cleanly.
    {
        std::string gerr;
        BATCH_CHECK_COND(!gdn::gdn_recurrent_ragged(tab_a, d_qkv, d_gate, d_beta, d_out_a, total_tokens,
                                                    kQkvStride, kKeyDim - 128u, kHk, kHv, nullptr, gerr),
                         "mismatched key_dim != h_k * 128 must fail");
        BATCH_CHECK_COND(!gerr.empty(), "mismatched key_dim must set err");
        gerr.clear();
        BATCH_CHECK_COND(!gdn::gdn_recurrent_ragged(tab_a, d_qkv + 1u, d_gate, d_beta, d_out_a, total_tokens,
                                                    kQkvStride, kKeyDim, kHk, kHv, nullptr, gerr),
                         "misaligned qkv_dev must fail");
        BATCH_CHECK_COND(!gerr.empty(), "misaligned qkv_dev must set err");
    }

    BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(tab_a, d_qkv, d_gate, d_beta, d_out_a, total_tokens,
                                             kQkvStride, kKeyDim, kHk, kHv, nullptr, err, d_z_a, d_gamma, kEps));
    // In-place out == z (d_z_b).
    BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(tab_b, d_qkv, d_gate, d_beta, d_z_b, total_tokens,
                                             kQkvStride, kKeyDim, kHk, kHv, nullptr, err, d_z_b, d_gamma, kEps));
    BATCH_CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_out_a(h_z.size()), h_out_b(h_z.size());
    BATCH_CHECK_CUDA(cudaMemcpy(h_out_a.data(), d_out_a, h_out_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    BATCH_CHECK_CUDA(cudaMemcpy(h_out_b.data(), d_z_b, h_out_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const VecStats inp_st = compare_vectors(h_out_a, h_out_b);
    std::printf("[ragged_gdn] LeapQuant FP8 inplace_z=1 vs out-of-place: max_abs=%.2e cos=%.8f\n",
                inp_st.max_abs, inp_st.cos_sim);
    BATCH_CHECK_COND(inp_st.max_abs == 0.0, "FP8 inplace out==z diff: %.2e", inp_st.max_abs);

    // 2. Non-finite FP8 row amax guard: an Inf element in one lane must NOT turn row scale into Inf
    //    or NaN-poison the other 127 finite elements in that row.
    {
        std::vector<uint16_t> inf_state(kStateElems, f32_to_f16_host(1.5f));
        inf_state[0] = 0x7C00u;  // +Inf in IEEE-754 binary16
        BATCH_CHECK_CUDA(cudaMemcpy(d_tmp_f16, inf_state.data(), kStateElems * sizeof(uint16_t), cudaMemcpyHostToDevice));
        BATCH_CHECK_OK(gdn::gdn_state_f16_to_fp8(d_tmp_f16, d_fp8_a[0], d_sc_a[0], kHv, nullptr, err));
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        float row0_sc = 0.0f;
        std::vector<uint8_t> row0_fp8(kHeadDim);
        BATCH_CHECK_CUDA(cudaMemcpy(&row0_sc, d_sc_a[0], sizeof(float), cudaMemcpyDeviceToHost));
        BATCH_CHECK_CUDA(cudaMemcpy(row0_fp8.data(), d_fp8_a[0], kHeadDim, cudaMemcpyDeviceToHost));
        BATCH_CHECK_COND(std::isfinite(row0_sc) && row0_sc > 0.0f,
                         "non-finite element poisoned FP8 row scale: %g", row0_sc);
        for (uint32_t dk = 1u; dk < kHeadDim; ++dk) {
            const float val = fp8_e4m3_to_f32_host(row0_fp8[dk]) * row0_sc;
            BATCH_CHECK_COND(std::isfinite(val) && std::fabs(val - 1.5f) < 0.15f,
                             "finite sibling lane %u corrupted by Inf lane: got=%g", dk, val);
        }
        std::printf("[ragged_gdn] FP8 non-finite amax guard: row0_sc=%.6f (finite, 127 sibling lanes intact)\n",
                    row0_sc);
    }

    for (uint32_t s = 0u; s < kSlots; ++s) {
        BATCH_CHECK_CUDA(cudaFree(d_fp8_a[s]));
        BATCH_CHECK_CUDA(cudaFree(d_fp8_b[s]));
        BATCH_CHECK_CUDA(cudaFree(d_sc_a[s]));
        BATCH_CHECK_CUDA(cudaFree(d_sc_b[s]));
    }
    BATCH_CHECK_CUDA(cudaFree(d_tmp_f16));
    BATCH_CHECK_CUDA(cudaFree(d_pa));
    BATCH_CHECK_CUDA(cudaFree(d_pb));
    BATCH_CHECK_CUDA(cudaFree(d_sca));
    BATCH_CHECK_CUDA(cudaFree(d_scb));
    BATCH_CHECK_CUDA(cudaFree(d_off));
    BATCH_CHECK_CUDA(cudaFree(d_cnt));
    BATCH_CHECK_CUDA(cudaFree(d_qkv));
    BATCH_CHECK_CUDA(cudaFree(d_gate));
    BATCH_CHECK_CUDA(cudaFree(d_beta));
    BATCH_CHECK_CUDA(cudaFree(d_z_a));
    BATCH_CHECK_CUDA(cudaFree(d_z_b));
    BATCH_CHECK_CUDA(cudaFree(d_out_a));
    BATCH_CHECK_CUDA(cudaFree(d_gamma));
}

void run_microbenchmarks() {
    cudaEvent_t ev0{}, ev1{};
    BATCH_CHECK_CUDA(cudaEventCreate(&ev0));
    BATCH_CHECK_CUDA(cudaEventCreate(&ev1));
    constexpr int kWarmup = 20;
    constexpr int kIters = 100;
    std::string err;

    // 1. M=32 W4A4 batched dense NVFP4 & MXFP4 GEMM (4096 x 2048).
    {
        constexpr uint32_t kM = 32u;
        constexpr uint32_t kN = 4096u;
        constexpr uint32_t kK = 2048u;
        uint8_t *d_wd = nullptr, *d_wgs = nullptr, *d_wsc2x = nullptr;
        float *d_wrs = nullptr, *d_x = nullptr, *d_y = nullptr;
        void *d_sc4x = nullptr, *d_sc2x = nullptr;
        BATCH_CHECK_CUDA(cudaMalloc(&d_wd, static_cast<size_t>(kN) * (kK >> 1)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_wgs, static_cast<size_t>(kN) * (kK >> 4)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_wsc2x, static_cast<size_t>(kN) * (kK >> 5)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_wrs, static_cast<size_t>(kN) * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kM) * kK * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(kM) * kN * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc4x, ops::w4a4_batched_act_scratch_bytes(kM, kK, ops::W4A4ScaleMode::Nvfp4_4X)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc2x, ops::w4a4_batched_act_scratch_bytes(kM, kK, ops::W4A4ScaleMode::Mxfp4_2X)));
        BATCH_CHECK_CUDA(cudaMemset(d_wd, 0x22, static_cast<size_t>(kN) * (kK >> 1)));
        BATCH_CHECK_CUDA(cudaMemset(d_wgs, 0x38, static_cast<size_t>(kN) * (kK >> 4)));
        BATCH_CHECK_CUDA(cudaMemset(d_wsc2x, 127, static_cast<size_t>(kN) * (kK >> 5)));
        std::vector<float> ones(kN, 1.0f);
        BATCH_CHECK_CUDA(cudaMemcpy(d_wrs, ones.data(), kN * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> h_x(static_cast<size_t>(kM) * kK, 0.25f);
        BATCH_CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        ops::Nvfp4Matrix wmat{d_wd, d_wgs, d_wrs, kN, kK, false};
        for (int i = 0; i < kWarmup; ++i) {
            BATCH_CHECK_OK(ops::w4a4_batched_dense_nvfp4_gemm(wmat, d_x, d_y, kM, d_sc4x, nullptr, err, false));
        }
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        BATCH_CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) {
            BATCH_CHECK_OK(ops::w4a4_batched_dense_nvfp4_gemm(wmat, d_x, d_y, kM, d_sc4x, nullptr, err, false));
        }
        BATCH_CHECK_CUDA(cudaEventRecord(ev1));
        BATCH_CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_4x = 0.0f;
        BATCH_CHECK_CUDA(cudaEventElapsedTime(&ms_4x, ev0, ev1));

        for (int i = 0; i < kWarmup; ++i) {
            BATCH_CHECK_OK(ops::w4a4_batched_dense_mxfp4_gemm(d_wd, d_wsc2x, kN, kK, d_x, d_y, kM, d_sc2x, nullptr, err));
        }
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        BATCH_CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) {
            BATCH_CHECK_OK(ops::w4a4_batched_dense_mxfp4_gemm(d_wd, d_wsc2x, kN, kK, d_x, d_y, kM, d_sc2x, nullptr, err));
        }
        BATCH_CHECK_CUDA(cudaEventRecord(ev1));
        BATCH_CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_2x = 0.0f;
        BATCH_CHECK_CUDA(cudaEventElapsedTime(&ms_2x, ev0, ev1));

        std::printf("[microbench] M=32 dense 4096x2048: NVFP4_4X=%.4f ms (%.1f us), MXFP4_2X=%.4f ms (%.1f us)\n",
                    ms_4x / kIters, (ms_4x / kIters) * 1000.0f, ms_2x / kIters, (ms_2x / kIters) * 1000.0f);

        BATCH_CHECK_CUDA(cudaFree(d_wd));
        BATCH_CHECK_CUDA(cudaFree(d_wgs));
        BATCH_CHECK_CUDA(cudaFree(d_wsc2x));
        BATCH_CHECK_CUDA(cudaFree(d_wrs));
        BATCH_CHECK_CUDA(cudaFree(d_x));
        BATCH_CHECK_CUDA(cudaFree(d_y));
        BATCH_CHECK_CUDA(cudaFree(d_sc4x));
        BATCH_CHECK_CUDA(cudaFree(d_sc2x));
    }

    // 1b. C=32 W4A4 batched MoE NVFP4 (Qwen4 shape: hidden=2048, inter=512, top_k=8, 64 active experts, 256 pairs).
    {
        constexpr uint32_t kC = 32u;
        constexpr uint32_t kH = 2048u;
        constexpr uint32_t kI = 512u;
        constexpr uint32_t kTopK = 8u;
        constexpr uint32_t kPairs = kC * kTopK;
        constexpr uint32_t kActiveExp = 64u;
        auto align256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
        ops::Nvfp4ExpertLayout lay{};
        lay.hidden_size = kH;
        lay.inter_size = kI;
        lay.gate_data_off = 0ull;
        lay.gate_scale_off = align256(lay.gate_data_off + static_cast<uint64_t>(kI) * (kH >> 1));
        lay.up_data_off = align256(lay.gate_scale_off + static_cast<uint64_t>(kI) * (kH >> 4));
        lay.up_scale_off = align256(lay.up_data_off + static_cast<uint64_t>(kI) * (kH >> 1));
        lay.down_data_off = align256(lay.up_scale_off + static_cast<uint64_t>(kI) * (kH >> 4));
        lay.down_scale_off = align256(lay.down_data_off + static_cast<uint64_t>(kH) * (kI >> 1));
        lay.meta_off = align256(lay.down_scale_off + static_cast<uint64_t>(kH) * (kI >> 4));
        lay.slot_bytes = align256(lay.meta_off + sizeof(ExpertMetaTestPod));

        uint8_t* d_pool = nullptr;
        BATCH_CHECK_CUDA(cudaMalloc(&d_pool, kActiveExp * lay.slot_bytes));
        BATCH_CHECK_CUDA(cudaMemset(d_pool, 0x22, kActiveExp * lay.slot_bytes));
        ExpertMetaTestPod meta{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<const uint8_t*> h_slots(kActiveExp);
        std::vector<uint32_t> h_off(kActiveExp), h_cnt(kActiveExp, kPairs / kActiveExp), h_tok(kPairs);
        std::vector<float> h_w(kPairs, 0.125f);
        for (uint32_t e = 0u; e < kActiveExp; ++e) {
            h_slots[e] = d_pool + static_cast<size_t>(e) * lay.slot_bytes;
            BATCH_CHECK_CUDA(cudaMemcpy(d_pool + static_cast<size_t>(e) * lay.slot_bytes + lay.meta_off,
                                        &meta, sizeof(meta), cudaMemcpyHostToDevice));
            h_off[e] = e * (kPairs / kActiveExp);
        }
        for (uint32_t p = 0u; p < kPairs; ++p) h_tok[p] = p % kC;

        const uint8_t** d_slots = nullptr;
        uint32_t *d_off = nullptr, *d_cnt = nullptr, *d_tok = nullptr;
        float *d_pw = nullptr, *d_x = nullptr, *d_out = nullptr;
        void* d_sc = nullptr;
        BATCH_CHECK_CUDA(cudaMalloc(&d_slots, kActiveExp * sizeof(uint8_t*)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_off, kActiveExp * sizeof(uint32_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_cnt, kActiveExp * sizeof(uint32_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_tok, kPairs * sizeof(uint32_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_pw, kPairs * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kC) * kH * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(kC) * kH * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc, ops::w4a4_batched_moe_nvfp4_scratch_bytes(kC, kPairs, kH, kI)));
        BATCH_CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), kActiveExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), kActiveExp * sizeof(uint32_t), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), kActiveExp * sizeof(uint32_t), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_tok, h_tok.data(), kPairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_pw, h_w.data(), kPairs * sizeof(float), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemset(d_x, 0, static_cast<size_t>(kC) * kH * sizeof(float)));

        ops::MoeRoutePlanView plan{d_slots, d_off, d_cnt, d_tok, d_pw, nullptr, nullptr, kActiveExp, kPairs};
        for (int i = 0; i < kWarmup; ++i) {
            BATCH_CHECK_OK(ops::w4a4_batched_moe_nvfp4_gemm(plan, lay, d_x, d_out, kC, d_sc, nullptr, err, true));
        }
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        BATCH_CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) {
            BATCH_CHECK_OK(ops::w4a4_batched_moe_nvfp4_gemm(plan, lay, d_x, d_out, kC, d_sc, nullptr, err, true));
        }
        BATCH_CHECK_CUDA(cudaEventRecord(ev1));
        BATCH_CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_moe = 0.0f;
        BATCH_CHECK_CUDA(cudaEventElapsedTime(&ms_moe, ev0, ev1));
        std::printf("[microbench] C=32 MoE NVFP4 (H=2048, I=512, 64 active exp, 256 pairs): %.4f ms (%.1f us)\n",
                    ms_moe / kIters, (ms_moe / kIters) * 1000.0f);

        BATCH_CHECK_CUDA(cudaFree(d_pool));
        BATCH_CHECK_CUDA(cudaFree(d_slots));
        BATCH_CHECK_CUDA(cudaFree(d_off));
        BATCH_CHECK_CUDA(cudaFree(d_cnt));
        BATCH_CHECK_CUDA(cudaFree(d_tok));
        BATCH_CHECK_CUDA(cudaFree(d_pw));
        BATCH_CHECK_CUDA(cudaFree(d_x));
        BATCH_CHECK_CUDA(cudaFree(d_out));
        BATCH_CHECK_CUDA(cudaFree(d_sc));
    }

    // 2. C=32 ragged GDN FP8 vs FP16 (Qwen4 shape: h_k=16, h_v=32, head_dim=128, cnt=1/slot, fused norm-gate).
    // Measure both single-layer (L2-warm) and 8-layer rotating (DRAM-cold, 268 MB FP16 vs 138 MB FP8 > 96 MB L2).
    {
        constexpr uint32_t kC = 32u;
        constexpr uint32_t kLayers = 8u;
        constexpr uint32_t kHk = 16u;
        constexpr uint32_t kHv = 32u;
        constexpr uint32_t kHeadDim = 128u;
        constexpr uint32_t kKeyDim = kHk * kHeadDim;
        constexpr uint32_t kValDim = kHv * kHeadDim;
        constexpr uint32_t kQkvStride = 2u * kKeyDim + kValDim;
        constexpr size_t kStateElems = static_cast<size_t>(kHv) * kHeadDim * kHeadDim;

        uint16_t* d_f16_pool = nullptr;
        uint8_t* d_fp8_pool = nullptr;
        float* d_sc_pool = nullptr;
        BATCH_CHECK_CUDA(cudaMalloc(&d_f16_pool, static_cast<size_t>(kLayers) * kC * kStateElems * sizeof(uint16_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_fp8_pool, static_cast<size_t>(kLayers) * kC * gdn::gdn_fp8_layer_data_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc_pool, static_cast<size_t>(kLayers) * kC * gdn::gdn_fp8_layer_scale_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMemset(d_f16_pool, 0, static_cast<size_t>(kLayers) * kC * kStateElems * sizeof(uint16_t)));
        BATCH_CHECK_CUDA(cudaMemset(d_fp8_pool, 0, static_cast<size_t>(kLayers) * kC * gdn::gdn_fp8_layer_data_bytes(kHv)));
        BATCH_CHECK_CUDA(cudaMemset(d_sc_pool, 0, static_cast<size_t>(kLayers) * kC * gdn::gdn_fp8_layer_scale_bytes(kHv)));

        std::vector<void*> h_f16_p(static_cast<size_t>(kLayers) * kC);
        std::vector<void*> h_fp8_p(static_cast<size_t>(kLayers) * kC);
        std::vector<float*> h_sc_p(static_cast<size_t>(kLayers) * kC);
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (uint32_t s = 0u; s < kC; ++s) {
                const size_t idx = static_cast<size_t>(l) * kC + s;
                h_f16_p[idx] = d_f16_pool + idx * kStateElems;
                h_fp8_p[idx] = d_fp8_pool + idx * gdn::gdn_fp8_layer_data_bytes(kHv);
                h_sc_p[idx] = d_sc_pool + idx * (static_cast<size_t>(kHv) * kHeadDim);
            }
        }
        std::vector<uint32_t> h_off(kC), h_cnt(kC, 1u);
        for (uint32_t s = 0u; s < kC; ++s) h_off[s] = s;

        void **d_f16_ptrs = nullptr, **d_fp8_ptrs = nullptr;
        float** d_sc_ptrs = nullptr;
        uint32_t *d_off = nullptr, *d_cnt = nullptr;
        float *d_qkv = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr, *d_out = nullptr;
        BATCH_CHECK_CUDA(cudaMalloc(&d_f16_ptrs, h_f16_p.size() * sizeof(void*)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_fp8_ptrs, h_fp8_p.size() * sizeof(void*)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_sc_ptrs, h_sc_p.size() * sizeof(float*)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_off, kC * sizeof(uint32_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_cnt, kC * sizeof(uint32_t)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_qkv, static_cast<size_t>(kC) * kQkvStride * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_gate, static_cast<size_t>(kC) * kHv * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_beta, static_cast<size_t>(kC) * kHv * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_z, static_cast<size_t>(kC) * kValDim * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_gamma, kHeadDim * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(kC) * kValDim * sizeof(float)));

        BATCH_CHECK_CUDA(cudaMemcpy(d_f16_ptrs, h_f16_p.data(), h_f16_p.size() * sizeof(void*), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_fp8_ptrs, h_fp8_p.data(), h_fp8_p.size() * sizeof(void*), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_sc_ptrs, h_sc_p.data(), h_sc_p.size() * sizeof(float*), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), kC * sizeof(uint32_t), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), kC * sizeof(uint32_t), cudaMemcpyHostToDevice));
        BATCH_CHECK_CUDA(cudaMemset(d_qkv, 0, static_cast<size_t>(kC) * kQkvStride * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMemset(d_gate, 0, static_cast<size_t>(kC) * kHv * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMemset(d_beta, 0, static_cast<size_t>(kC) * kHv * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMemset(d_z, 0, static_cast<size_t>(kC) * kValDim * sizeof(float)));
        BATCH_CHECK_CUDA(cudaMemset(d_gamma, 0, kHeadDim * sizeof(float)));

        // DRAM-cold rotating across 8 layers (268 MB FP16 / 138 MB FP8 > 96 MB L2).
        for (int i = 0; i < kWarmup; ++i) {
            const uint32_t l = static_cast<uint32_t>(i) % kLayers;
            gdn::RaggedGdnSlotTable tab{d_f16_ptrs + l * kC, nullptr, nullptr, d_off, d_cnt, kC, false};
            BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(tab, d_qkv, d_gate, d_beta, d_out, kC, kQkvStride, kKeyDim,
                                                     kHk, kHv, nullptr, err, d_z, d_gamma, 1e-6f));
        }
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        BATCH_CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) {
            const uint32_t l = static_cast<uint32_t>(i) % kLayers;
            gdn::RaggedGdnSlotTable tab{d_f16_ptrs + l * kC, nullptr, nullptr, d_off, d_cnt, kC, false};
            BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(tab, d_qkv, d_gate, d_beta, d_out, kC, kQkvStride, kKeyDim,
                                                     kHk, kHv, nullptr, err, d_z, d_gamma, 1e-6f));
        }
        BATCH_CHECK_CUDA(cudaEventRecord(ev1));
        BATCH_CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_f16 = 0.0f;
        BATCH_CHECK_CUDA(cudaEventElapsedTime(&ms_f16, ev0, ev1));

        for (int i = 0; i < kWarmup; ++i) {
            const uint32_t l = static_cast<uint32_t>(i) % kLayers;
            gdn::RaggedGdnSlotTable tab{d_fp8_ptrs + l * kC, d_sc_ptrs + l * kC, nullptr, d_off, d_cnt, kC, true};
            BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(tab, d_qkv, d_gate, d_beta, d_out, kC, kQkvStride, kKeyDim,
                                                     kHk, kHv, nullptr, err, d_z, d_gamma, 1e-6f));
        }
        BATCH_CHECK_CUDA(cudaDeviceSynchronize());
        BATCH_CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) {
            const uint32_t l = static_cast<uint32_t>(i) % kLayers;
            gdn::RaggedGdnSlotTable tab{d_fp8_ptrs + l * kC, d_sc_ptrs + l * kC, nullptr, d_off, d_cnt, kC, true};
            BATCH_CHECK_OK(gdn::gdn_recurrent_ragged(tab, d_qkv, d_gate, d_beta, d_out, kC, kQkvStride, kKeyDim,
                                                     kHk, kHv, nullptr, err, d_z, d_gamma, 1e-6f));
        }
        BATCH_CHECK_CUDA(cudaEventRecord(ev1));
        BATCH_CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_fp8 = 0.0f;
        BATCH_CHECK_CUDA(cudaEventElapsedTime(&ms_fp8, ev0, ev1));

        std::printf("[microbench] C=32 ragged GDN DRAM-cold (h_v=32, fused): FP16=%.4f ms (%.1f us), "
                    "FP8=%.4f ms (%.1f us), speedup=%.2fx\n",
                    ms_f16 / kIters, (ms_f16 / kIters) * 1000.0f,
                    ms_fp8 / kIters, (ms_fp8 / kIters) * 1000.0f,
                    ms_f16 / std::max(ms_fp8, 1e-6f));

        BATCH_CHECK_CUDA(cudaFree(d_f16_pool));
        BATCH_CHECK_CUDA(cudaFree(d_fp8_pool));
        BATCH_CHECK_CUDA(cudaFree(d_sc_pool));
        BATCH_CHECK_CUDA(cudaFree(d_f16_ptrs));
        BATCH_CHECK_CUDA(cudaFree(d_fp8_ptrs));
        BATCH_CHECK_CUDA(cudaFree(d_sc_ptrs));
        BATCH_CHECK_CUDA(cudaFree(d_off));
        BATCH_CHECK_CUDA(cudaFree(d_cnt));
        BATCH_CHECK_CUDA(cudaFree(d_qkv));
        BATCH_CHECK_CUDA(cudaFree(d_gate));
        BATCH_CHECK_CUDA(cudaFree(d_beta));
        BATCH_CHECK_CUDA(cudaFree(d_z));
        BATCH_CHECK_CUDA(cudaFree(d_gamma));
        BATCH_CHECK_CUDA(cudaFree(d_out));
    }

    BATCH_CHECK_CUDA(cudaEventDestroy(ev0));
    BATCH_CHECK_CUDA(cudaEventDestroy(ev1));
}

}  // namespace

void test_batched_w4a4_gdn() {
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe::kernels;

    EXTENSA_ASSERT(w4a4_batched_act_scratch_bytes(32u, 2048u, W4A4ScaleMode::Nvfp4_4X) > 0ull);
    EXTENSA_ASSERT((w4a4_batched_act_scratch_bytes(32u, 2048u, W4A4ScaleMode::Nvfp4_4X) & 255ull) == 0ull);
    EXTENSA_ASSERT(w4a4_batched_act_scratch_bytes(32u, 2048u, W4A4ScaleMode::Mxfp4_2X) > 0ull);
    EXTENSA_ASSERT((w4a4_batched_act_scratch_bytes(32u, 2048u, W4A4ScaleMode::Mxfp4_2X) & 255ull) == 0ull);
    EXTENSA_ASSERT((w4a4_batched_moe_nvfp4_scratch_bytes(32u, 256u, 2048u, 512u) & 255ull) == 0ull);
    EXTENSA_ASSERT(gdn_fp8_layer_data_bytes(32u) == 524288ull);
    EXTENSA_ASSERT(gdn_fp8_layer_scale_bytes(32u) == 16384ull);

    const bool prev_counting = extensa::dispatch::dispatch_counting();
    extensa::dispatch::set_dispatch_counting(true);

    // Ragged GDN FP16 & LeapQuant FP8 tests run on all CUDA architectures.
    verify_ragged_gdn_fp16_parity(8u, false);
    verify_ragged_gdn_fp16_parity(32u, false);
    verify_ragged_gdn_fp16_parity(16u, true);
    verify_leapquant_fp8_roundtrip_and_multistep();
    verify_ragged_gdn_fp8_inplace_and_guards();

    // Blackwell sm_120a W4A4 batched GEMM tests.
    const bool sup_4x = w4a4_batched_gemm_supported(W4A4ScaleMode::Nvfp4_4X);
    const bool sup_2x = w4a4_batched_gemm_supported(W4A4ScaleMode::Mxfp4_2X);
    int major = 0, minor = 0;
    BATCH_CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    BATCH_CHECK_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
    if (sup_4x) {
        verify_dense_nvfp4_batched();
        verify_moe_nvfp4_batched();
        verify_moe_nvfp4_sc6_and_guards();
    } else {
        std::string err;
        Nvfp4Matrix dummy{nullptr, nullptr, nullptr, 128u, 128u, false};
        BATCH_CHECK_COND(!w4a4_batched_dense_nvfp4_gemm(dummy, nullptr, nullptr, 16u, nullptr, nullptr, err),
                         "non-sm_120a fallback must return false cleanly");
        BATCH_CHECK_COND(!err.empty(), "non-sm_120a fallback must set error message");
        std::printf("[batched_w4a4] SKIP W4A4 4X GPU parity (sm_%d%d / non-sm_120a build; fallback verified)\n",
                    major, minor);
    }
    if (sup_2x) {
        verify_dense_mxfp4_batched();
    } else {
        std::string err;
        BATCH_CHECK_COND(!w4a4_batched_dense_mxfp4_gemm(nullptr, nullptr, 128u, 128u, nullptr, nullptr, 16u,
                                                        nullptr, nullptr, err),
                         "non-sm_120a 2X fallback must return false cleanly");
        BATCH_CHECK_COND(!err.empty(), "non-sm_120a 2X fallback must set error message");
        std::printf("[batched_w4a4] SKIP W4A4 2X GPU parity (sm_%d%d / non-sm_120a build; fallback verified)\n",
                    major, minor);
    }

    if (sup_4x && sup_2x) {
        verify_exact_e2m1_indexing();
        run_microbenchmarks();
    }

    extensa::dispatch::set_dispatch_counting(prev_counting);
    std::printf("[PASS] batched_w4a4_gdn\n");
}
