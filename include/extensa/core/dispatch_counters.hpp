#pragma once

// Kernel-dispatch proof counters. Engines call record_dispatch(KernelId::X) next to the
// host-side launch of each fast-path kernel, so a silent fallback shows up as a zero count.
// `--profile` prints format_profile_line(); `tools/extensa_gate.py judge --expect-dispatch
// name>=N` parses it. Counting is one relaxed atomic add per launch (never per token inside a
// kernel). Compile out entirely with -DEXTENSA_DISPATCH_COUNTERS=0; at runtime counting is off
// until set_dispatch_counting(true). No CUDA headers, no allocation on the record path.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#ifndef EXTENSA_DISPATCH_COUNTERS
#define EXTENSA_DISPATCH_COUNTERS 1
#endif

namespace extensa::dispatch {

// Append new kernels before kCount; names are the stable, gate-visible identifiers.
#define EXTENSA_DISPATCH_KERNELS(X)          \
    X(nvfp4_moe_decode)                      \
    X(nvfp4_moe_prefill)                     \
    X(nvfp4_moe_prefill_blackwell)           \
    X(mxfp4_moe_decode_f16tc)                \
    X(mxfp4_moe_decode_simt)                 \
    X(mxfp4_moe_prefill)                     \
    X(q6_gemv)                               \
    X(q6_gemv_batch8)                        \
    X(q6_gemv_batch32)                       \
    X(q6_lm_head)                            \
    X(q2_lm_head)                            \
    X(fp8_dense_gemm)                        \
    X(fp8_qmma_sf_gemm)                      \
    X(bf16_cublas_gemm)                      \
    X(gdn_wy_prefill)                        \
    X(gdn_recurrent_decode)                  \
    X(gdp_wy_prefill)                        \
    X(gdp_recurrent_decode)                  \
    X(qsa_decode)                            \
    X(qsa_prefill_int4_tc)                   \
    X(dsa_decode)                            \
    X(dsa_prefill)                           \
    X(sm61_dp4a_gemv)                        \
    X(cuda_graph_replay)                     \
    X(cpu_expert_miss)                       \
    X(dflash2_draft)                         \
    X(mtp_draft)                             \
    X(w4a4_batched_gemm_4x)                  \
    X(w4a4_batched_gemm_2x)                  \
    X(gdn_ragged_fp16)                       \
    X(gdn_ragged_fp8)                        \
    X(qwen4_batch_step)                      \
    X(qwen4_batch_graph_replay)              \
    X(grammar_mask_gpu)

enum class KernelId : uint16_t {
#define EXTENSA_DISPATCH_ENUM(name) name,
    EXTENSA_DISPATCH_KERNELS(EXTENSA_DISPATCH_ENUM)
#undef EXTENSA_DISPATCH_ENUM
    kCount
};

inline constexpr size_t kKernelCount = static_cast<size_t>(KernelId::kCount);

inline constexpr std::array<std::string_view, kKernelCount> kKernelNames = {
#define EXTENSA_DISPATCH_NAME(name) std::string_view(#name),
    EXTENSA_DISPATCH_KERNELS(EXTENSA_DISPATCH_NAME)
#undef EXTENSA_DISPATCH_NAME
};

constexpr std::string_view kernel_name(KernelId id) {
    const size_t i = static_cast<size_t>(id);
    return i < kKernelCount ? kKernelNames[i] : std::string_view("unknown");
}

struct CounterTable {
    std::atomic<bool> enabled{false};
    std::array<std::atomic<uint64_t>, kKernelCount> counts{};
};

inline CounterTable& table() {
    static CounterTable t;
    return t;
}

inline void set_dispatch_counting(bool on) { table().enabled.store(on, std::memory_order_relaxed); }
inline bool dispatch_counting() { return table().enabled.load(std::memory_order_relaxed); }

inline void record_dispatch(KernelId id, uint64_t n = 1) {
#if EXTENSA_DISPATCH_COUNTERS
    CounterTable& t = table();
    const size_t i = static_cast<size_t>(id);
    if (t.enabled.load(std::memory_order_relaxed) && i < kKernelCount)
        t.counts[i].fetch_add(n, std::memory_order_relaxed);
#else
    (void)id;
    (void)n;
#endif
}

inline uint64_t dispatch_count(KernelId id) {
    const size_t i = static_cast<size_t>(id);
    return i < kKernelCount ? table().counts[i].load(std::memory_order_relaxed) : 0;
}

inline void reset() {
    for (auto& c : table().counts) c.store(0, std::memory_order_relaxed);
}

namespace detail {
inline void append_u64(std::string& out, uint64_t v) {
    char buf[24];
    const int n = std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
    if (n > 0) out.append(buf, static_cast<size_t>(n));
}
}  // namespace detail

// "[dispatch] nvfp4_moe_decode=1234 q6_lm_head=56" (non-zero counters only).
inline std::string format_profile_line() {
    std::string out = "[dispatch]";
    for (size_t i = 0; i < kKernelCount; ++i) {
        const uint64_t v = table().counts[i].load(std::memory_order_relaxed);
        if (v == 0) continue;
        out += ' ';
        out += kKernelNames[i];
        out += '=';
        detail::append_u64(out, v);
    }
    return out;
}

// {"dispatch":{"nvfp4_moe_decode":1234,...}} with every counter, zero included.
inline std::string format_json() {
    std::string out = "{\"dispatch\":{";
    for (size_t i = 0; i < kKernelCount; ++i) {
        if (i) out += ',';
        out += '"';
        out += kKernelNames[i];
        out += "\":";
        detail::append_u64(out, table().counts[i].load(std::memory_order_relaxed));
    }
    out += "}}";
    return out;
}

}  // namespace extensa::dispatch
