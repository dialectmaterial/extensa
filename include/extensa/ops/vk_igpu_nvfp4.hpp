#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace extensa::ops {

namespace vk { struct Context; }

// Vulkan compute. Integrated GPUs import the host expert arena. Discrete
// GPUs also support dense projections, normalization and Qwen4 attention.
class VkIgpuNvfp4 {
public:
    VkIgpuNvfp4() = default;
    ~VkIgpuNvfp4() { release(); }

    VkIgpuNvfp4(const VkIgpuNvfp4&) = delete;
    VkIgpuNvfp4& operator=(const VkIgpuNvfp4&) = delete;

    static constexpr uint32_t kMaxBatch = 16;
    static constexpr uint32_t kMaxUnique = 64;
    static constexpr uint32_t kMaxPairs = 128;
    static constexpr uint32_t kMaxWidth = 8192;
    static constexpr uint32_t kMaxWeights = kMaxWidth * 2048;
    static constexpr uint32_t kMaxPackedColumns = 10240;  // for quantize_q6 without a projection
    static constexpr uint32_t q6_tile_rows(uint32_t cols) {
        if (!cols || cols > kMaxPackedColumns || cols % 1024) return 0;
        return kMaxWeights / cols < kMaxWidth ? kMaxWeights / cols : kMaxWidth;
    }
    enum class Device { Integrated, Discrete };
    struct Route {
        uint32_t ids[8];
        float weights[8];
    };
    struct QsaBatch {
        std::span<const float> query_gate;  // [batch, 16, 2, 256]
        std::span<const float> key, value;  // [batch, 2, 256]
        std::span<const float> q_gain, k_gain;  // [256] each, already offset by +1
        float eps{1e-6f};
        double theta{1e7};
    };
    struct GdnBatch {
        std::span<const float> qkv, z;       // [batch, 8192], [batch, 4096]
        std::span<const float> alpha, beta;  // [batch, 32] before activations
        std::span<const float> conv;         // [8192, 4], oldest tap first
        std::span<const float> dt_bias, a_negexp;  // [32], A already transformed to -exp(A_log)
        std::span<const float> gamma;        // [128], no offset
        float eps{1e-6f};
    };

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU
    // Keep the host arena alive until release(). Slots use raw UE4M3 scales (no SC6).
    bool init(void* host_arena_base, uint64_t host_arena_bytes, std::string& info,
              Device device = Device::Integrated);
    void release();

    bool is_ready() const { return ready_; }
    const std::string& device_name() const { return device_name_; }
    // Device handles for resident-layer engines (src/ops/vk_api.hpp). Null until init().
    const vk::Context* context() const;

    // Discrete GPU only. Upload a row-major BF16 matrix once, then reuse it
    // for token batches. Requesting routes chains top-8 softmax on the GPU.
    bool upload_bf16(std::span<const uint16_t> weights, uint32_t rows, uint32_t cols);
    bool project_bf16(std::span<const float> x, uint32_t batch, std::span<float> output,
                      std::span<Route> routes = {});
    // Pack the current BF16 matrix into Extensa Q6Block1024 on the GPU.
    // Its BF16 and Q6 views stay valid until the next successful upload.
    bool quantize_q6();
    bool project_q6(std::span<const float> x, uint32_t batch, std::span<float> output,
                    std::span<Route> routes = {});
    bool read_q6(std::span<uint8_t> blocks, std::span<float> row_scales) const;
    // Each gain vector covers one 2048-wide stream. At most four streams.
    bool rmsnorm(std::span<const float> x, std::span<const float> gain,
                 std::span<float> output, float eps = 1e-6f);
    // Append a causal window at pos in QSA layer 0..9. An earlier position
    // replaces the old suffix. Position zero starts a new sequence.
    bool qsa_decode(uint32_t layer, uint32_t pos, const QsaBatch& input, std::span<float> output);
    // GDN layers 0..29 advance sequentially. Position zero starts from
    // zero state. A preview (commit=false) leaves both state buffers intact.
    bool gdn_decode(uint32_t layer, uint32_t pos, const GdnBatch& input,
                    std::span<float> output, bool commit = true);
    // The slot table is indexed by layer-local expert ID. Only selected slots
    // need to be populated. Reduce the weighted routed branch into output.
    bool run_routed(std::span<const uint8_t* const> slots, std::span<const Route> routes,
                    std::span<const float> x, std::span<float> output);

    // Asynchronously submit `num_unique` grouped missing experts (indices 0..num_unique-1).
    // `expert_host_ptrs[u]` must lie within [host_arena_base, host_arena_base + host_arena_bytes).
    // `pair_tok` and `pair_w` are indexed by `unique_pair_off[u] + k` (k in 0..unique_pair_cnt[u]-1).
    bool submit_grouped_misses(const uint8_t* const* expert_host_ptrs,
                               const uint32_t* unique_pair_off,
                               const uint32_t* unique_pair_cnt,
                               uint32_t num_unique,
                               const uint32_t* pair_tok,
                               const float* pair_w,
                               const float* x_batch,
                               uint32_t batch);

    // Wait for the in-flight dispatch and accumulate (or overwrite if `overwrite=true`) into `dst_y [batch, 2048]`.
    bool wait_and_accum(float* dst_y, uint32_t batch, uint32_t hidden, bool overwrite = false);
#else
    bool init(void*, uint64_t, std::string& info, Device = Device::Integrated) {
        info = "Vulkan iGPU backend disabled at build time (--enable-vk-igpu)";
        return false;
    }
    void release() {}
    bool is_ready() const { return false; }
    const std::string& device_name() const { return device_name_; }
    bool upload_bf16(std::span<const uint16_t>, uint32_t, uint32_t) { return false; }
    bool project_bf16(std::span<const float>, uint32_t, std::span<float>, std::span<Route> = {}) { return false; }
    bool quantize_q6() { return false; }
    bool project_q6(std::span<const float>, uint32_t, std::span<float>, std::span<Route> = {}) { return false; }
    bool read_q6(std::span<uint8_t>, std::span<float>) const { return false; }
    bool rmsnorm(std::span<const float>, std::span<const float>, std::span<float>, float = 1e-6f) { return false; }
    bool qsa_decode(uint32_t, uint32_t, const QsaBatch&, std::span<float>) { return false; }
    bool gdn_decode(uint32_t, uint32_t, const GdnBatch&, std::span<float>, bool = true) { return false; }
    bool run_routed(std::span<const uint8_t* const>, std::span<const Route>,
                    std::span<const float>, std::span<float>) { return false; }
    bool submit_grouped_misses(const uint8_t* const*,
                               const uint32_t*,
                               const uint32_t*,
                               uint32_t,
                               const uint32_t*,
                               const float*,
                               const float*,
                               uint32_t) {
        return false;
    }
    bool wait_and_accum(float*, uint32_t, uint32_t, bool = false) { return false; }
#endif  // ENABLE_EXPERIMENTAL_VK_IGPU

private:
#ifdef ENABLE_EXPERIMENTAL_VK_IGPU
    bool project(std::span<const float> x, uint32_t batch, std::span<float> output,
                 std::span<Route> routes, bool q6);
#endif
    struct Impl;
    Impl* impl_{nullptr};
    bool ready_{false};
    bool in_flight_{false};
    std::string device_name_;
};

}  // namespace extensa::ops
