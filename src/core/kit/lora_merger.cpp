#include "extensa/kit/lora_merger.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/runtime_config.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
// GCC libstdc++ <regex> emits a false-positive -Wmaybe-uninitialized inside _NFA::_M_insert_* under -O1 -fsanitize=address.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <regex>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include <vector>

namespace extensa::kit {
namespace {

constexpr float kE4M3Max = 448.0f;

struct RawPair {
    const TensorInfo* a{nullptr};
    const TensorInfo* b{nullptr};
};

inline bool is_supported_lora_dtype(DType dt) {
    return dt == DType::F32 || dt == DType::BF16 || dt == DType::F16;
}

inline float bf16_bits_to_f32(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;  // quiet NaN
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

inline float load_host_as_f32(const void* ptr, size_t idx, DType dt) {
    const auto* bytes = static_cast<const uint8_t*>(ptr);
    if (dt == DType::F32) {
        float v = 0.0f;
        std::memcpy(&v, bytes + idx * sizeof(float), sizeof(float));
        return v;
    }
    uint16_t bits = 0;
    std::memcpy(&bits, bytes + idx * sizeof(uint16_t), sizeof(uint16_t));
    if (dt == DType::BF16) return bf16_bits_to_f32(bits);
    return f16_bits_to_f32(bits);
}

inline uint8_t f32_to_e4m3_host(float v) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return sign | 0x7Fu;  // NaN
    const float a = std::bit_cast<float>(mag);
    if (a >= kE4M3Max) return sign | 0x7Eu;
    if (a < 0.015625f) {
        return sign | static_cast<uint8_t>(std::nearbyint(a * 512.0f));
    }
    const uint32_t rounded = (mag + 0x7FFFFu + ((mag >> 20) & 1u)) >> 20;  // 3 mantissa bits, ties to even
    return sign | static_cast<uint8_t>(rounded - ((127u - 7u) << 3));
}

inline float e4m3_to_f32_host(uint8_t bits) {
    const uint32_t mag = bits & 0x7Fu;
    float a = 0.0f;
    if (mag == 0x7Fu) a = std::bit_cast<float>(0x7FC00000u);
    else if (mag < 8u) a = static_cast<float>(mag) / 512.0f;
    else a = std::bit_cast<float>((mag << 20) + ((127u - 7u) << 23));
    return (bits & 0x80u) != 0 ? -a : a;
}

// Upward-ceil conversion to non-negative FP8 E4M3 (0x00..0x7E, never NaN 0x7F).
// Matches float_to_e4m3_ceil in src/ops/fp8_pack.cu bit-for-bit.
inline uint8_t f32_to_e4m3_ceil_host(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= kE4M3Max) return 0x7Eu;
    uint8_t code = f32_to_e4m3_host(x);
    if (e4m3_to_f32_host(code) < x && code < 0x7Eu) {
        ++code;
    }
    return code;
}

inline float fresh_ue8m0_scale(float amax) {
    if (!(amax > 0.0f)) return 1.0f;
    const float ratio = std::max(amax * (1.0f / kE4M3Max), 1e-30f);
    const uint32_t bits = std::bit_cast<uint32_t>(ratio);
    const uint32_t exponent = std::clamp((bits + 0x007FFFFFu) >> 23, 1u, 253u);
    return std::bit_cast<float>(exponent << 23);
}

bool has_regex_meta(std::string_view s) {
    return s.find_first_of("\\[]()*+?^$|") != std::string_view::npos;
}

template <typename T>
const T* find_pattern_value(const std::map<std::string, T, std::less<>>& pattern,
                            std::string_view target_module) {
    if (pattern.empty()) return nullptr;
    if (auto it = pattern.find(target_module); it != pattern.end()) {
        return &it->second;
    }
    // PEFT suffix match on dot boundary (prefer longest matching suffix).
    size_t best_len = 0;
    const T* best_val = nullptr;
    for (const auto& [k, v] : pattern) {
        if (k.empty()) continue;
        if (target_module.size() > k.size() &&
            target_module[target_module.size() - k.size() - 1] == '.' &&
            target_module.ends_with(k)) {
            if (k.size() > best_len) {
                best_len = k.size();
                best_val = &v;
            }
        }
    }
    if (best_val != nullptr) return best_val;

    // Regex fallback matching PEFT's pattern semantics.
    const std::string target_str(target_module);
    for (const auto& [k, v] : pattern) {
        if (!has_regex_meta(k)) continue;
        try {
            const std::regex re(k);
            if (std::regex_search(target_str, re)) {
                return &v;
            }
        } catch (const std::regex_error&) {
            // Ignore invalid regex keys when falling back.
        }
    }
    return nullptr;
}

template <typename T>
T resolve_pattern_value(const std::map<std::string, T, std::less<>>& pattern,
                        std::string_view target_module,
                        std::string_view fallback_module,
                        T default_val) {
    if (const T* hit = find_pattern_value(pattern, target_module)) return *hit;
    if (!fallback_module.empty() && fallback_module != target_module) {
        if (const T* hit = find_pattern_value(pattern, fallback_module)) return *hit;
    }
    return default_val;
}

bool parse_positive_rank(const json::Value& v, uint32_t& out_r) {
    if (v.is_int()) {
        const int64_t val = v.as_i64();
        if (val <= 0 || val > 65536) return false;
        out_r = static_cast<uint32_t>(val);
        return true;
    }
    if (v.is_double()) {
        const double d = v.as_f64();
        if (!std::isfinite(d) || d <= 0.0 || d > 65536.0 || std::floor(d) != d) return false;
        out_r = static_cast<uint32_t>(d);
        return true;
    }
    return false;
}

bool validate_lora_tensor(const TensorInfo& t, std::string& err) {
    if (!is_supported_lora_dtype(t.dtype)) {
        err = "unsupported dtype " + std::string(dtype_name(t.dtype)) + " for LoRA tensor '" + t.name +
              "' (supported: F32, BF16, F16)";
        return false;
    }
    if (t.shape.size() != 2 || t.shape[0] <= 0 || t.shape[1] <= 0 ||
        static_cast<uint64_t>(t.shape[0]) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(t.shape[1]) > std::numeric_limits<uint32_t>::max()) {
        err = "LoRA tensor '" + t.name + "' must be a non-empty 2D matrix";
        return false;
    }
    const uint64_t elements = static_cast<uint64_t>(t.shape[0]) * static_cast<uint64_t>(t.shape[1]);
    const uint64_t elem_bytes = dtype_bytes(t.dtype);
    if (elements > std::numeric_limits<uint64_t>::max() / elem_bytes || t.nbytes != elements * elem_bytes) {
        err = "byte size mismatch for LoRA tensor '" + t.name + "'";
        return false;
    }
    return true;
}

}  // namespace

bool parse_lora_config(const json::Value& root, LoraConfig& out, std::string& err) {
    out = LoraConfig{};
    if (!root.is_object()) {
        err = "adapter_config.json root must be a JSON object";
        return false;
    }

    const auto* peft_v = root.get("peft_type");
    if (!peft_v || !peft_v->is_string()) {
        err = "adapter_config.json missing string field 'peft_type'";
        return false;
    }
    out.peft_type = peft_v->as_string();
    if (out.peft_type != "LORA") {
        err = "unsupported LoRA peft_type '" + out.peft_type + "' (only \"LORA\" is supported)";
        return false;
    }

    const auto* r_v = root.get("r");
    if (!r_v || !parse_positive_rank(*r_v, out.r)) {
        err = "adapter_config.json requires positive integer 'r' (> 0)";
        return false;
    }

    const auto* alpha_v = root.get("lora_alpha");
    if (!alpha_v || !alpha_v->is_number()) {
        err = "adapter_config.json missing numeric field 'lora_alpha'";
        return false;
    }
    const double alpha_d = alpha_v->as_f64();
    if (!std::isfinite(alpha_d) || !std::isfinite(static_cast<float>(alpha_d))) {
        err = "adapter_config.json 'lora_alpha' must be finite";
        return false;
    }
    out.lora_alpha = static_cast<float>(alpha_d);

    if (const auto* rs_v = root.get("use_rslora"); rs_v && !rs_v->is_null()) {
        if (!rs_v->is_bool()) {
            err = "adapter_config.json 'use_rslora' must be a boolean";
            return false;
        }
        out.use_rslora = rs_v->as_bool();
    }

    // Fail-fast on unsupported PEFT LoRA variants / options.
    if (const auto* dora_v = root.get("use_dora"); dora_v && !dora_v->is_null()) {
        if (!dora_v->is_bool()) {
            err = "adapter_config.json 'use_dora' must be a boolean";
            return false;
        }
        if (dora_v->as_bool()) {
            err = "unsupported LoRA feature: use_dora=true is not supported";
            return false;
        }
    }
    if (const auto* fifo_v = root.get("fan_in_fan_out"); fifo_v && !fifo_v->is_null()) {
        if (!fifo_v->is_bool()) {
            err = "adapter_config.json 'fan_in_fan_out' must be a boolean";
            return false;
        }
        if (fifo_v->as_bool()) {
            err = "unsupported LoRA feature: fan_in_fan_out=true is not supported";
            return false;
        }
    }
    if (const auto* lbias_v = root.get("lora_bias"); lbias_v && !lbias_v->is_null()) {
        if (!lbias_v->is_bool()) {
            err = "adapter_config.json 'lora_bias' must be a boolean";
            return false;
        }
        if (lbias_v->as_bool()) {
            err = "unsupported LoRA feature: lora_bias=true is not supported";
            return false;
        }
    }
    if (const auto* bias_v = root.get("bias"); bias_v && !bias_v->is_null()) {
        if (!bias_v->is_string() || bias_v->as_string() != "none") {
            err = "unsupported LoRA feature: bias='" +
                  (bias_v->is_string() ? bias_v->as_string() : std::string("<non-string>")) +
                  "' (only \"none\" is supported)";
            return false;
        }
    }
    if (const auto* mts_v = root.get("modules_to_save"); mts_v && !mts_v->is_null()) {
        if (!mts_v->is_array() || !mts_v->as_array().empty()) {
            err = "unsupported LoRA feature: modules_to_save is non-empty";
            return false;
        }
    }
    if (const auto* qa_v = root.get("use_qalora"); qa_v && !qa_v->is_null()) {
        if (qa_v->is_bool() && qa_v->as_bool()) {
            err = "unsupported LoRA feature: use_qalora=true is not supported";
            return false;
        }
    }
    if (const auto* bd_v = root.get("use_bdlora"); bd_v && !bd_v->is_null()) {
        if (bd_v->is_bool() && bd_v->as_bool()) {
            err = "unsupported LoRA feature: use_bdlora=true is not supported";
            return false;
        }
    }

    if (const auto* targets = root.get("target_modules"); targets && !targets->is_null()) {
        if (targets->is_string()) {
            if (targets->as_string().empty()) {
                err = "adapter_config.json 'target_modules' entries must be non-empty strings";
                return false;
            }
            out.target_modules.push_back(targets->as_string());
        } else if (targets->is_array()) {
            for (const auto& target : targets->as_array()) {
                if (!target.is_string() || target.as_string().empty()) {
                    err = "adapter_config.json 'target_modules' entries must be non-empty strings";
                    return false;
                }
                out.target_modules.push_back(target.as_string());
            }
        } else {
            err = "adapter_config.json 'target_modules' must be a string or array of strings";
            return false;
        }
    }

    if (const auto* rp_v = root.get("rank_pattern"); rp_v && !rp_v->is_null()) {
        if (!rp_v->is_object()) {
            err = "adapter_config.json 'rank_pattern' must be an object";
            return false;
        }
        for (const auto& [k, v] : rp_v->as_object()) {
            uint32_t pr = 0;
            if (k.empty() || !parse_positive_rank(v, pr)) {
                err = "adapter_config.json rank_pattern['" + k + "'] must have a non-empty key and positive integer";
                return false;
            }
            out.rank_pattern.emplace(k, pr);
        }
    }

    if (const auto* ap_v = root.get("alpha_pattern"); ap_v && !ap_v->is_null()) {
        if (!ap_v->is_object()) {
            err = "adapter_config.json 'alpha_pattern' must be an object";
            return false;
        }
        for (const auto& [k, v] : ap_v->as_object()) {
            if (k.empty() || !v.is_number() || !std::isfinite(v.as_f64()) ||
                !std::isfinite(static_cast<float>(v.as_f64()))) {
                err = "adapter_config.json alpha_pattern['" + k + "'] must have a non-empty key and finite number";
                return false;
            }
            out.alpha_pattern.emplace(k, static_cast<float>(v.as_f64()));
        }
    }

    if (const auto* bm_v = root.get("base_model_name_or_path"); bm_v && bm_v->is_string()) {
        out.base_model_name_or_path = bm_v->as_string();
    }
    if (const auto* pv_v = root.get("peft_version"); pv_v && pv_v->is_string()) {
        out.peft_version = pv_v->as_string();
    }
    return true;
}

bool lora_merge_bf16_cpu_inplace(uint16_t* h_W,
                                 const void* h_A,
                                 DType dtype_A,
                                 const void* h_B,
                                 DType dtype_B,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t rank,
                                 float scale,
                                 std::string& err,
                                 uint64_t b_row_offset) {
    if (!is_supported_lora_dtype(dtype_A) || !is_supported_lora_dtype(dtype_B)) {
        err = std::string("unsupported LoRA dtype in CPU merge: A=") + dtype_name(dtype_A) +
              ", B=" + dtype_name(dtype_B);
        return false;
    }
    if (!std::isfinite(scale)) {
        err = "LoRA merge scale must be finite";
        return false;
    }
    if (rows == 0 || cols == 0 || rank == 0 || scale == 0.0f) return true;
    EXTENSA_ASSERT(h_W != nullptr && h_A != nullptr && h_B != nullptr);

    std::vector<float> a_f32(static_cast<size_t>(rank) * cols);
    for (size_t i = 0; i < a_f32.size(); ++i) {
        a_f32[i] = load_host_as_f32(h_A, i, dtype_A);
    }
    std::vector<float> acc(cols);
    for (uint32_t r = 0; r < rows; ++r) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (uint32_t k = 0; k < rank; ++k) {
            const float b = load_host_as_f32(h_B, static_cast<size_t>(b_row_offset + r) * rank + k, dtype_B);
            if (b == 0.0f) continue;
            const float* a = a_f32.data() + static_cast<size_t>(k) * cols;
            for (uint32_t c = 0; c < cols; ++c) acc[c] += b * a[c];
        }
        uint16_t* w_row = h_W + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            w_row[c] = f32_to_bf16_rn(bf16_bits_to_f32(w_row[c]) + scale * acc[c]);
        }
    }
    return true;
}

bool pack_merged_mxfp8_host(std::span<const float> merged,
                            uint32_t rows,
                            uint32_t cols,
                            std::vector<uint8_t>& e4m3,
                            std::vector<uint8_t>& ue8m0,
                            std::string& err) {
    if (cols == 0 || cols % 32 != 0 || merged.size() != static_cast<size_t>(rows) * cols) {
        err = "invalid merged MXFP8 dimensions";
        return false;
    }
    std::vector<uint8_t> out_e4m3(merged.size());
    std::vector<uint8_t> out_ue8m0(merged.size() / 32);
    for (size_t block = 0; block < out_ue8m0.size(); ++block) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) {
            const float value = merged[block * 32 + i];
            if (!std::isfinite(value)) {
                err = "merged LoRA weight contains a non-finite value";
                return false;
            }
            amax = std::max(amax, std::fabs(value));
        }
        const float scale = fresh_ue8m0_scale(amax);
        out_ue8m0[block] = static_cast<uint8_t>((std::bit_cast<uint32_t>(scale) >> 23) & 0xFFu);
        for (size_t i = 0; i < 32; ++i) {
            out_e4m3[block * 32 + i] = f32_to_e4m3_host(merged[block * 32 + i] / scale);
        }
    }
    e4m3 = std::move(out_e4m3);
    ue8m0 = std::move(out_ue8m0);
    return true;
}

bool pack_merged_mxfp8_host(std::span<const float> merged,
                            uint32_t rows,
                            uint32_t cols,
                            MergedMxFp8Matrix& out,
                            std::string& err) {
    MergedMxFp8Matrix quantized;
    quantized.rows = rows;
    quantized.cols = cols;
    if (!pack_merged_mxfp8_host(merged, rows, cols, quantized.e4m3, quantized.ue8m0, err)) {
        return false;
    }
    out = std::move(quantized);
    return true;
}

// Same physical layout as fp8_pack.cu (Q6Block1024), with no intermediate BF16 rounding.
bool pack_merged_q6_host(std::span<const float> merged,
                         uint32_t rows,
                         uint32_t cols,
                         std::vector<uint8_t>& blocks,
                         std::vector<float>& row_scales,
                         std::string& err) {
    if (cols == 0 || cols % 1024 != 0 || merged.size() != static_cast<size_t>(rows) * cols) {
        err = "invalid merged Q6 dimensions";
        return false;
    }
    const bool ceil_scale = extensa::env::parse_env_bool("EXTENSA_Q6_CEIL_SCALE", false);
    blocks.assign(merged.size() / 1024 * 800, 0);
    row_scales.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        const auto row = merged.subspan(r * cols, cols);
        float peak = 0.0f;
        for (float v : row) {
            if (!std::isfinite(v)) {
                err = "non-finite merged Q6 weight";
                return false;
            }
            peak = std::max(peak, std::abs(v));
        }
        row_scales[r] = peak ? std::max(peak / (31.0f * 256.0f), 1e-30f) : 1.0f;
        const float inv = 1.0f / row_scales[r];
        for (size_t c = 0; c < cols; c += 32) {
            auto* block = blocks.data() + (r * cols + c) / 1024 * 800;
            float amax = 0.0f;
            for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::abs(row[c + j] * inv));
            const float gs_raw = std::min(amax / 31.0f, kE4M3Max);
            const uint8_t gs = block[768 + c % 1024 / 32] =
                ceil_scale ? f32_to_e4m3_ceil_host(gs_raw) : f32_to_e4m3_host(gs_raw);
            const float scale = e4m3_to_f32_host(gs);
            for (unsigned j = 0; j < 32; ++j) {
                const unsigned u = static_cast<unsigned>(
                    32 + (scale ? std::clamp(static_cast<int>(std::nearbyint(row[c + j] * inv / scale)), -31, 31) : 0));
                const unsigned chunk = static_cast<unsigned>((c % 1024 + j) / 16);
                const unsigned pair = (chunk / 8 * 4 + chunk % 4) * 2 + chunk % 8 / 4;
                const unsigned lane = j % 8 / 2 + j % 2 * 4;
                block[chunk * 8 + j % 16 / 8 * 4 + lane / 2] |= static_cast<uint8_t>((u & 15u) << (lane % 2 * 4));
                block[512 + pair * 4 + j % 2 * 2 + j % 16 / 8] |= static_cast<uint8_t>((u >> 4) << (j % 8 / 2 * 2));
            }
        }
    }
    return true;
}

void LoraMergerBase::close() {
    archive_.close();
    pairs_.clear();
    dir_.clear();
    cfg_ = LoraConfig{};
    lora_scale_ = 1.0f;
    applied_count_ = 0;
    skipped_experts_ = 0;
    max_ab_bytes_ = 0;
    merge_sec_ = 0.0;
    loaded_ = false;
}

float LoraMergerBase::default_effective_scale() const noexcept {
    if (cfg_.r == 0) return 0.0f;
    const double denom = cfg_.use_rslora ? std::sqrt(static_cast<double>(cfg_.r))
                                         : static_cast<double>(cfg_.r);
    return static_cast<float>((static_cast<double>(cfg_.lora_alpha) / denom) * static_cast<double>(lora_scale_));
}

bool LoraMergerBase::load_impl(const std::string& lora_dir,
                               float lora_scale,
                               bool allow_partial,
                               bool strict_reject_routed_experts,
                               const void* policy_ctx,
                               MapFn map_fn,
                               ExpertFn expert_fn,
                               ExpandFn expand_fn,
                               std::string& err) {
    close();
    if (!std::isfinite(lora_scale)) {
        err = "--lora-scale must be a finite float";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::string cfg_path = lora_dir + "/adapter_config.json";
    const auto parsed = json::parse_file(cfg_path);
    if (!parsed.ok) {
        err = "failed to parse " + cfg_path + ": " + parsed.error;
        return false;
    }
    if (!parse_lora_config(parsed.value, cfg_, err)) {
        return false;
    }

    if (!archive_.open(lora_dir, err)) {
        err = "failed to open LoRA safetensors in " + lora_dir + ": " + err;
        close();
        return false;
    }

    constexpr std::string_view kSuffixA = ".lora_A.weight";
    constexpr std::string_view kSuffixB = ".lora_B.weight";

    std::map<std::string, RawPair, std::less<>> raw_pairs;
    for (const TensorInfo& t : archive_.tensors()) {
        std::string_view key = t.name;
        bool is_a = false;
        std::string_view source_mod;
        if (key.ends_with(kSuffixA)) {
            is_a = true;
            source_mod = key.substr(0, key.size() - kSuffixA.size());
        } else if (key.ends_with(kSuffixB)) {
            source_mod = key.substr(0, key.size() - kSuffixB.size());
        } else {
            err = "unexpected tensor key in LoRA adapter: '" + t.name +
                  "' (expected [base_model.model.]<target>.lora_{A,B}.weight)";
            close();
            return false;
        }

        if (expert_fn && expert_fn(policy_ctx, source_mod)) {
            if (allow_partial) {
                ++skipped_experts_;
                continue;
            }
            if (strict_reject_routed_experts) {
                err = "routed-expert LoRA is incompatible with zero-overhead merge: '" + t.name +
                      "' (pass allow_partial=true to skip it)";
                close();
                return false;
            }
        }

        const std::string mapped_mod = map_fn ? map_fn(policy_ctx, source_mod) : std::string(source_mod);
        if (source_mod.empty() || mapped_mod.empty()) {
            err = "empty target module name for LoRA tensor: '" + t.name + "'";
            close();
            return false;
        }
        if (!validate_lora_tensor(t, err)) {
            close();
            return false;
        }

        auto& raw = raw_pairs[mapped_mod];
        const TensorInfo*& slot = is_a ? raw.a : raw.b;
        if (slot != nullptr) {
            err = "duplicate " + std::string(is_a ? "lora_A" : "lora_B") + " tensor for target '" + mapped_mod +
                  ".weight'";
            close();
            return false;
        }
        slot = &t;
    }

    if (skipped_experts_ != 0) {
        std::fprintf(stderr, "[extensa] WARNING: --lora-allow-unapplied skipped %zu routed-expert tensors in %s\n",
                     skipped_experts_, lora_dir.c_str());
    }
    if (raw_pairs.empty()) {
        err = "LoRA adapter in " + lora_dir + " contains 0 LoRA pairs";
        close();
        return false;
    }

    lora_scale_ = lora_scale;
    max_ab_bytes_ = 0;

    std::vector<LoraSlice> slices;
    for (const auto& [mapped_mod, raw] : raw_pairs) {
        const std::string weight_name = mapped_mod + ".weight";
        if (raw.a == nullptr || raw.b == nullptr) {
            err = "incomplete LoRA pair for target '" + weight_name + "' (missing " +
                  (raw.a == nullptr ? "lora_A.weight" : "lora_B.weight") + ")";
            close();
            return false;
        }

        const uint32_t r_a = static_cast<uint32_t>(raw.a->shape[0]);
        const uint32_t cols = static_cast<uint32_t>(raw.a->shape[1]);
        const uint32_t b_rows = static_cast<uint32_t>(raw.b->shape[0]);
        const uint32_t r_b = static_cast<uint32_t>(raw.b->shape[1]);
        if (r_a != r_b) {
            err = "rank mismatch between lora_A [" + std::to_string(r_a) + ", " + std::to_string(cols) +
                  "] and lora_B [" + std::to_string(b_rows) + ", " + std::to_string(r_b) +
                  "] for '" + weight_name + "'";
            close();
            return false;
        }

        slices.clear();
        if (expand_fn) {
            if (!expand_fn(policy_ctx, mapped_mod, b_rows, slices, err)) {
                close();
                return false;
            }
        } else {
            slices.push_back({mapped_mod, 0, b_rows});
        }

        for (auto& sl : slices) {
            if (sl.target_module.empty() || sl.rows == 0 || sl.b_row_offset > b_rows ||
                sl.rows > b_rows - sl.b_row_offset) {
                err = "LoRA A/B shape or fused B-slice mismatch for '" + sl.target_module + "'";
                close();
                return false;
            }
            const std::string slice_weight = sl.target_module + ".weight";
            const uint32_t expected_r =
                resolve_pattern_value(cfg_.rank_pattern, sl.target_module, mapped_mod, cfg_.r);
            if (r_a != expected_r) {
                err = "LoRA rank mismatch for '" + slice_weight + "': adapter_config.json expects r=" +
                      std::to_string(expected_r) + ", tensor has r=" + std::to_string(r_a);
                close();
                return false;
            }

            const float alpha =
                resolve_pattern_value(cfg_.alpha_pattern, sl.target_module, mapped_mod, cfg_.lora_alpha);
            const double denom = cfg_.use_rslora ? std::sqrt(static_cast<double>(r_a))
                                                 : static_cast<double>(r_a);
            const double eff_scale = (static_cast<double>(alpha) / denom) * static_cast<double>(lora_scale_);
            if (!std::isfinite(eff_scale)) {
                err = "LoRA effective scale is not finite for '" + slice_weight + "'";
                close();
                return false;
            }

            LoraPair pair;
            pair.target_weight_name = slice_weight;
            pair.target_module_name = std::move(sl.target_module);
            pair.a = raw.a;
            pair.b = raw.b;
            pair.b_row_offset = sl.b_row_offset;
            pair.rank = r_a;
            pair.rows = sl.rows;
            pair.cols = cols;
            pair.alpha = alpha;
            pair.scale = static_cast<float>(eff_scale);
            pair.applied = false;

            const uint64_t b_slice_bytes =
                static_cast<uint64_t>(pair.rows) * pair.rank * dtype_bytes(pair.b->dtype);
            const uint64_t ab_bytes = align_up(pair.a->nbytes, 256) + align_up(b_slice_bytes, 256);
            max_ab_bytes_ = std::max(max_ab_bytes_, ab_bytes);

            if (!pairs_.emplace(pair.target_weight_name, std::move(pair)).second) {
                err = "multiple LoRA tensors map to the same checkpoint weight: '" + slice_weight + "'";
                close();
                return false;
            }
        }
    }

    dir_ = lora_dir;
    applied_count_ = 0;
    merge_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    loaded_ = true;
    return true;
}

const LoraPair* LoraMergerBase::find(std::string_view canonical_weight_name) const {
    const auto it = pairs_.find(canonical_weight_name);
    return it == pairs_.end() ? nullptr : &it->second;
}

bool LoraMergerBase::was_applied(std::string_view canonical_weight_name) const {
    const auto it = pairs_.find(canonical_weight_name);
    return it != pairs_.end() && it->second.applied;
}

void LoraMergerBase::reset_applied() {
    for (auto& [_, pair] : pairs_) {
        pair.applied = false;
    }
    applied_count_ = 0;
    merge_sec_ = 0.0;
}

bool LoraMergerBase::merge_to_fp32_host(std::string_view canonical_weight_name,
                                        std::span<const uint16_t> base_bf16,
                                        uint32_t rows,
                                        uint32_t cols,
                                        std::vector<float>& out_f32,
                                        std::string& err) {
    if (static_cast<uint64_t>(rows) * cols != base_bf16.size()) {
        err = "base BF16 tensor size does not match the requested LoRA merge shape";
        return false;
    }
    out_f32.resize(base_bf16.size());
    for (size_t i = 0; i < base_bf16.size(); ++i) {
        out_f32[i] = bf16_bits_to_f32(base_bf16[i]);
    }
    if (!loaded_) return true;

    const auto it = pairs_.find(canonical_weight_name);
    if (it == pairs_.end()) return true;

    auto& pair = it->second;
    if (pair.applied) {
        err = "LoRA target merged more than once: " + pair.target_weight_name;
        return false;
    }
    if (rows != pair.rows || cols != pair.cols) {
        err = "LoRA shape mismatch for '" + pair.target_weight_name + "': base is [" + std::to_string(rows) + ", " +
              std::to_string(cols) + "], adapter expects [" + std::to_string(pair.rows) + ", " +
              std::to_string(pair.cols) + "]";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string read_err;
    const uint8_t* h_a = archive_.tensor_ptr(*pair.a, read_err);
    const uint8_t* h_b = archive_.tensor_ptr(*pair.b, read_err);
    if (!h_a || !h_b) {
        err = "failed to read LoRA tensors for '" + pair.target_weight_name + "': " + read_err;
        return false;
    }

    std::vector<float> a_fp32(static_cast<size_t>(pair.rank) * cols);
    std::vector<float> delta(cols);
    for (size_t i = 0; i < a_fp32.size(); ++i) {
        a_fp32[i] = load_host_as_f32(h_a, i, pair.a->dtype);
    }
    for (uint32_t row = 0; row < rows; ++row) {
        std::fill(delta.begin(), delta.end(), 0.0f);
        for (uint32_t k = 0; k < pair.rank; ++k) {
            const size_t b_index = static_cast<size_t>(pair.b_row_offset + row) * pair.rank + k;
            const float coeff = load_host_as_f32(h_b, b_index, pair.b->dtype);
            const float* a_row = a_fp32.data() + static_cast<size_t>(k) * cols;
            for (uint32_t col = 0; col < cols; ++col) {
                delta[col] += coeff * a_row[col];
            }
        }
        for (uint32_t col = 0; col < cols; ++col) {
            const size_t idx = static_cast<size_t>(row) * cols + col;
            out_f32[idx] += pair.scale * delta[col];
            if (!std::isfinite(out_f32[idx])) {
                err = "non-finite merged LoRA weight: " + pair.target_weight_name;
                return false;
            }
        }
    }

    pair.applied = true;
    ++applied_count_;
    merge_sec_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool LoraMergerBase::quantize_merged_mxfp8_host(std::string_view canonical_weight_name,
                                                std::span<const uint16_t> base_bf16,
                                                uint32_t rows,
                                                uint32_t cols,
                                                MergedMxFp8Matrix& out,
                                                std::string& err) {
    if (!pairs_.contains(canonical_weight_name)) {
        err = "fresh MXFP8 quantization requested for an untargeted LoRA weight: " +
              std::string(canonical_weight_name);
        return false;
    }
    if (cols == 0 || cols % 32 != 0) {
        err = "merged MXFP8 weight columns must be a non-zero multiple of 32";
        return false;
    }
    std::vector<float> merged;
    if (!merge_to_fp32_host(canonical_weight_name, base_bf16, rows, cols, merged, err)) {
        return false;
    }
    return pack_merged_mxfp8_host(merged, rows, cols, out, err);
}

bool LoraMergerBase::validate_targets(const BaseShapes& shapes, bool allow_missing, std::string& err) {
    for (const auto& [name, pair] : pairs_) {
        const auto it = shapes.find(name);
        if (it == shapes.end()) {
            if (allow_missing) continue;
            err = "LoRA target is outside the hot-swap set (dense layer projections only): " + name;
            return false;
        }
        if (it->second != std::pair{pair.rows, pair.cols}) {
            err = "LoRA shape mismatch for " + name + ": adapter [" + std::to_string(pair.rows) + ", " +
                  std::to_string(pair.cols) + "], base [" + std::to_string(it->second.first) + ", " +
                  std::to_string(it->second.second) + "]";
            return false;
        }
        const auto check_bounds = [&](const TensorInfo* ti) -> bool {
            if (ti == nullptr || ti->shard_index >= archive_.shards().size()) {
                err = "LoRA tensor shard out of bounds for " + name;
                return false;
            }
            const uint64_t fsz = archive_.shards()[ti->shard_index].file_size;
            if (ti->file_offset > fsz || ti->nbytes > fsz - ti->file_offset) {
                err = "LoRA tensor offset out of bounds for " + name;
                return false;
            }
            return true;
        };
        if (!check_bounds(pair.a) || !check_bounds(pair.b)) return false;
    }
    return true;
}

#ifndef EXTENSA_NO_CUDA
bool LoraMergerBase::maybe_merge_bf16_gpu(uint16_t* d_W,
                                          std::string_view canonical_weight_name,
                                          uint32_t rows,
                                          uint32_t cols,
                                          VramArena& staging,
                                          void* stream,
                                          std::string& err) {
    if (!loaded_) return true;
    const auto it = pairs_.find(canonical_weight_name);
    if (it == pairs_.end()) return true;

    auto& pair = it->second;
    if (pair.applied) {
        err = "LoRA target applied more than once: " + pair.target_weight_name;
        return false;
    }
    if (pair.rows != rows || pair.cols != cols) {
        err = "LoRA shape mismatch for '" + pair.target_weight_name + "': base weight is [" +
              std::to_string(rows) + ", " + std::to_string(cols) + "], adapter expects [" +
              std::to_string(pair.rows) + ", " + std::to_string(pair.cols) + "]";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t b_elem_bytes = dtype_bytes(pair.b->dtype);
    const uint64_t b_slice_off_bytes = pair.b_row_offset * pair.rank * b_elem_bytes;
    const uint64_t b_slice_bytes = static_cast<uint64_t>(pair.rows) * pair.rank * b_elem_bytes;
    const uint64_t need = align_up(pair.a->nbytes, 256) + align_up(b_slice_bytes, 256) + 256;
    if (staging.remaining() < need) {
        err = "transient staging VRAM too small for LoRA '" + pair.target_weight_name + "' (need " +
              std::to_string(need) + " B, remaining " + std::to_string(staging.remaining()) + " B)";
        return false;
    }

    const uint8_t* h_a = archive_.tensor_ptr(*pair.a, err);
    if (!h_a) return false;
    const uint8_t* h_b = archive_.tensor_ptr(*pair.b, err);
    if (!h_b) return false;

    void* d_a = staging.alloc(pair.a->nbytes, 256);
    void* d_b = staging.alloc(b_slice_bytes, 256);
    if (stream == nullptr) {
        if (!cuda_copy_h2d(d_a, h_a, pair.a->nbytes, err)) return false;
        if (!cuda_copy_h2d(d_b, h_b + b_slice_off_bytes, b_slice_bytes, err)) return false;
    } else {
        if (!cuda_copy_h2d_async(d_a, h_a, pair.a->nbytes, stream, err)) return false;
        if (!cuda_copy_h2d_async(d_b, h_b + b_slice_off_bytes, b_slice_bytes, stream, err)) return false;
    }

    if (!lora_merge_bf16_inplace(d_W, d_a, pair.a->dtype, d_b, pair.b->dtype,
                                 rows, cols, pair.rank, pair.scale, stream, err, /*b_row_offset=*/0)) {
        return false;
    }

    pair.applied = true;
    ++applied_count_;
    merge_sec_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}
#endif

bool LoraMergerBase::maybe_merge_bf16_host(uint16_t* h_W,
                                           std::string_view canonical_weight_name,
                                           uint32_t rows,
                                           uint32_t cols,
                                           std::string& err) {
    if (!loaded_) return true;
    const auto it = pairs_.find(canonical_weight_name);
    if (it == pairs_.end()) return true;

    auto& pair = it->second;
    if (pair.applied) {
        err = "LoRA target applied more than once: " + pair.target_weight_name;
        return false;
    }
    if (pair.rows != rows || pair.cols != cols) {
        err = "LoRA shape mismatch for '" + pair.target_weight_name + "': base weight is [" +
              std::to_string(rows) + ", " + std::to_string(cols) + "], adapter expects [" +
              std::to_string(pair.rows) + ", " + std::to_string(pair.cols) + "]";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t* h_a = archive_.tensor_ptr(*pair.a, err);
    if (!h_a) return false;
    const uint8_t* h_b = archive_.tensor_ptr(*pair.b, err);
    if (!h_b) return false;

    if (!lora_merge_bf16_cpu_inplace(h_W, h_a, pair.a->dtype, h_b, pair.b->dtype,
                                     rows, cols, pair.rank, pair.scale, err, pair.b_row_offset)) {
        return false;
    }

    pair.applied = true;
    ++applied_count_;
    merge_sec_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool LoraMergerBase::verify_all_applied(std::string& err) const {
    if (!loaded_ || applied_count_ == pairs_.size()) return true;
    std::vector<std::string> missing;
    missing.reserve(pairs_.size() - applied_count_);
    for (const auto& [name, pair] : pairs_) {
        if (!pair.applied) missing.push_back(name);
    }
    err = "LoRA adapter has " + std::to_string(missing.size()) + "/" + std::to_string(pairs_.size()) +
          " unapplied target tensor(s) (e.g. routed-expert/vision target or architecture mismatch): ";
    const size_t show = std::min<size_t>(missing.size(), 5u);
    for (size_t i = 0; i < show; ++i) {
        if (i > 0) err += ", ";
        err += missing[i];
    }
    if (missing.size() > show) {
        err += " (and " + std::to_string(missing.size() - show) + " more)";
    }
    return false;
}

}  // namespace extensa::kit
