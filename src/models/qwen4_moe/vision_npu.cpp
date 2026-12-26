#include "extensa/models/qwen4_moe/vision_npu.hpp"

#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::models::qwen4_moe {
namespace {

// ============================================================================
// Minimal OpenVINO C API ABI (runtime dlopen only — ZERO compile/link deps)
// ============================================================================

using ov_status_e = int32_t;
constexpr ov_status_e kOvOk = 0;

using ov_element_type_e = uint32_t;
constexpr ov_element_type_e kOvU8 = 16u;

struct ov_core;
struct ov_model;
struct ov_compiled_model;
struct ov_infer_request;
struct ov_tensor;

struct ov_version_t {
    const char* buildNumber;
    const char* description;
};

struct ov_shape_t {
    int64_t rank;
    int64_t* dims;
};

struct ov_property_t {
    const char* key;
    const void* value;
};

#if defined(_WIN32)
#define EXTENSA_OV_CALL __cdecl
#else
#define EXTENSA_OV_CALL
#endif

struct OvCApi {
    void* lib{nullptr};
    bool loaded{false};
    std::string load_error;

    ov_status_e(EXTENSA_OV_CALL* get_openvino_version)(ov_version_t*){nullptr};
    void(EXTENSA_OV_CALL* version_free)(ov_version_t*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* core_create)(ov_core**){nullptr};
    void(EXTENSA_OV_CALL* core_free)(ov_core*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* core_get_property)(const ov_core*, const char*, const char*, char**){nullptr};
    void(EXTENSA_OV_CALL* ov_free)(const char*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* core_read_model_from_memory_buffer)(const ov_core*,
                                                                     const char*,
                                                                     size_t,
                                                                     const ov_tensor*,
                                                                     ov_model**){nullptr};
    void(EXTENSA_OV_CALL* model_free)(ov_model*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* core_compile_model_props)(const ov_core*,
                                                           const ov_model*,
                                                           const char*,
                                                           size_t,
                                                           const ov_property_t*,
                                                           ov_compiled_model**){nullptr};
    ov_status_e(EXTENSA_OV_CALL* core_compile_model)(const ov_core*,
                                                     const ov_model*,
                                                     const char*,
                                                     size_t,
                                                     ov_compiled_model**,
                                                     ...){nullptr};
    ov_status_e(EXTENSA_OV_CALL* compiled_model_export_model)(const ov_compiled_model*, const char*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* core_import_model)(const ov_core*,
                                                    const char*,
                                                    size_t,
                                                    const char*,
                                                    ov_compiled_model**){nullptr};
    void(EXTENSA_OV_CALL* compiled_model_free)(ov_compiled_model*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* compiled_model_create_infer_request)(const ov_compiled_model*,
                                                                      ov_infer_request**){nullptr};
    void(EXTENSA_OV_CALL* infer_request_free)(ov_infer_request*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* infer_request_get_input_tensor_by_index)(const ov_infer_request*,
                                                                          size_t,
                                                                          ov_tensor**){nullptr};
    ov_status_e(EXTENSA_OV_CALL* infer_request_get_output_tensor_by_index)(const ov_infer_request*,
                                                                           size_t,
                                                                           ov_tensor**){nullptr};
    ov_status_e(EXTENSA_OV_CALL* infer_request_infer)(ov_infer_request*){nullptr};
    ov_status_e(EXTENSA_OV_CALL* tensor_create_from_host_ptr)(ov_element_type_e,
                                                              ov_shape_t,
                                                              void*,
                                                              ov_tensor**){nullptr};
    ov_status_e(EXTENSA_OV_CALL* tensor_data)(const ov_tensor*, void**){nullptr};
    ov_status_e(EXTENSA_OV_CALL* tensor_get_byte_size)(const ov_tensor*, size_t*){nullptr};
    void(EXTENSA_OV_CALL* tensor_free)(ov_tensor*){nullptr};
    const char*(EXTENSA_OV_CALL* get_last_err_msg)(){nullptr};

    static const OvCApi& instance() {
        static OvCApi api = []() {
            OvCApi a;
            a.init_once();
            return a;
        }();
        return api;
    }

    std::string last_error(const char* fallback) const {
        if (get_last_err_msg) {
            if (const char* msg = get_last_err_msg(); msg != nullptr && msg[0] != '\0') {
                return std::string(msg);
            }
        }
        return fallback ? std::string(fallback) : std::string("OpenVINO C API error");
    }

private:
    void init_once() {
#ifdef _WIN32
        static constexpr const char* kCandidates[] = {"openvino_c.dll"};
#else
        static constexpr const char* kCandidates[] = {
            "libopenvino_c.so",
            "libopenvino_c.so.2641",
            "libopenvino_c.so.2640",
            "libopenvino_c.so.2600",
            "libopenvino_c.so.2540",
            "libopenvino_c.so.2500",
        };
#endif
        for (const char* cand : kCandidates) {
            lib = compat::dl_open(cand);
            if (lib != nullptr) break;
        }
        if (lib == nullptr) {
            load_error = "OpenVINO C runtime library not found (install openvino + openvino-intel-npu-plugin)";
            return;
        }

        auto load_req = [&](auto& fn, const char* name) -> bool {
            void* p = compat::dl_sym(lib, name);
            if (p == nullptr) {
                load_error = std::string("missing OpenVINO C symbol: ") + name;
                return false;
            }
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return true;
        };
        auto load_opt = [&](auto& fn, const char* name) {
            void* p = compat::dl_sym(lib, name);
            if (p != nullptr) fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
        };

        if (!load_req(core_create, "ov_core_create") ||
            !load_req(core_free, "ov_core_free") ||
            !load_req(core_get_property, "ov_core_get_property") ||
            !load_req(ov_free, "ov_free") ||
            !load_req(core_read_model_from_memory_buffer, "ov_core_read_model_from_memory_buffer") ||
            !load_req(model_free, "ov_model_free") ||
            !load_req(core_compile_model, "ov_core_compile_model") ||
            !load_req(compiled_model_export_model, "ov_compiled_model_export_model") ||
            !load_req(core_import_model, "ov_core_import_model") ||
            !load_req(compiled_model_free, "ov_compiled_model_free") ||
            !load_req(compiled_model_create_infer_request, "ov_compiled_model_create_infer_request") ||
            !load_req(infer_request_free, "ov_infer_request_free") ||
            !load_req(infer_request_get_input_tensor_by_index, "ov_infer_request_get_input_tensor_by_index") ||
            !load_req(infer_request_get_output_tensor_by_index, "ov_infer_request_get_output_tensor_by_index") ||
            !load_req(infer_request_infer, "ov_infer_request_infer") ||
            !load_req(tensor_create_from_host_ptr, "ov_tensor_create_from_host_ptr") ||
            !load_req(tensor_data, "ov_tensor_data") ||
            !load_req(tensor_get_byte_size, "ov_tensor_get_byte_size") ||
            !load_req(tensor_free, "ov_tensor_free")) {
            return;
        }
        load_opt(get_openvino_version, "ov_get_openvino_version");
        load_opt(version_free, "ov_version_free");
        load_opt(core_compile_model_props, "ov_core_compile_model_props");
        load_opt(get_last_err_msg, "ov_get_last_err_msg");
        loaded = true;
    }
};

// ============================================================================
// Scalar Format Conversions (BF16 <-> F32 <-> FP16)
// ============================================================================

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t fnv1a_str(uint64_t h, const std::string& s) {
    return fnv1a_update(h, s.data(), s.size());
}

// Fast, deterministic fingerprint of model vision weights + config + runtime version.
uint64_t compute_model_fingerprint(const std::string& model_dir,
                                   const VisionConfig& cfg,
                                   const std::string& ov_version,
                                   const std::string& dev_name) {
    uint64_t h = 14695981039346656037ull;
    constexpr uint32_t kIrSchemaVersion = 1u;
    h = fnv1a_update(h, &kIrSchemaVersion, sizeof(kIrSchemaVersion));
    h = fnv1a_update(h, &cfg.depth, sizeof(cfg.depth));
    h = fnv1a_update(h, &cfg.hidden_size, sizeof(cfg.hidden_size));
    h = fnv1a_update(h, &cfg.intermediate_size, sizeof(cfg.intermediate_size));
    h = fnv1a_update(h, &cfg.num_heads, sizeof(cfg.num_heads));
    h = fnv1a_update(h, &cfg.head_dim, sizeof(cfg.head_dim));
    h = fnv1a_update(h, &cfg.in_channels, sizeof(cfg.in_channels));
    h = fnv1a_update(h, &cfg.patch_size, sizeof(cfg.patch_size));
    h = fnv1a_update(h, &cfg.temporal_patch_size, sizeof(cfg.temporal_patch_size));
    h = fnv1a_update(h, &cfg.spatial_merge_size, sizeof(cfg.spatial_merge_size));
    h = fnv1a_update(h, &cfg.out_hidden_size, sizeof(cfg.out_hidden_size));
    h = fnv1a_update(h, &cfg.num_position_embeddings, sizeof(cfg.num_position_embeddings));
    h = fnv1a_str(h, ov_version);
    h = fnv1a_str(h, dev_name);

    // Hash config.json and safetensors index / shard file names & sizes.
    namespace fs = std::filesystem;
    std::error_code ec;
    auto hash_file_bytes = [&](const fs::path& p, size_t max_bytes) {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) return;
        std::vector<char> buf(std::min<size_t>(max_bytes, 262144u));
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto got = static_cast<size_t>(ifs.gcount());
        if (got > 0) h = fnv1a_update(h, buf.data(), got);
    };
    hash_file_bytes(fs::path(model_dir) / "config.json", 262144u);
    hash_file_bytes(fs::path(model_dir) / "model.safetensors.index.json", 262144u);

    std::vector<std::pair<std::string, uint64_t>> shards;
    for (const auto& entry : fs::directory_iterator(fs::path(model_dir), ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.size() > 12u && fname.compare(fname.size() - 12u, 12u, ".safetensors") == 0) {
            const uint64_t sz = static_cast<uint64_t>(entry.file_size(ec));
            shards.emplace_back(fname, sz);
        }
    }
    std::sort(shards.begin(), shards.end());
    for (const auto& [name, sz] : shards) {
        h = fnv1a_str(h, name);
        h = fnv1a_update(h, &sz, sizeof(sz));
    }
    return h;
}

std::string hex_u64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

// ============================================================================
// Pure C++20 OpenVINO IR v11 XML + Binary Weights Builder (Zero Python!)
// ============================================================================

struct IrBuilder {
    std::ostringstream layers;
    std::ostringstream edges;
    std::vector<uint8_t> bin;
    std::vector<int> out_port;
    int next_id{0};

    static std::string shape_str(const std::vector<int64_t>& s) {
        std::string r;
        for (size_t i = 0; i < s.size(); ++i) {
            if (i) r += ",";
            r += std::to_string(s[i]);
        }
        return r;
    }

    static std::string dims_xml(const std::vector<int64_t>& s) {
        std::string r;
        for (int64_t d : s) r += "<dim>" + std::to_string(d) + "</dim>";
        return r;
    }

    static const char* prec_upper(const char* et) {
        if (std::strcmp(et, "f16") == 0) return "FP16";
        if (std::strcmp(et, "f32") == 0) return "FP32";
        if (std::strcmp(et, "i8") == 0) return "I8";
        if (std::strcmp(et, "i64") == 0) return "I64";
        if (std::strcmp(et, "i32") == 0) return "I32";
        return "FP16";
    }

    int reg(int id, int p) {
        if (static_cast<size_t>(id) >= out_port.size()) out_port.resize(static_cast<size_t>(id) + 1u, 0);
        out_port[static_cast<size_t>(id)] = p;
        return id;
    }
    int op_of(int id) const { return out_port[static_cast<size_t>(id)]; }

    void add_edge(int fl, int fp, int tl, int tp) {
        edges << "    <edge from-layer=\"" << fl << "\" from-port=\"" << fp
              << "\" to-layer=\"" << tl << "\" to-port=\"" << tp << "\"/>\n";
    }

    int param(const std::string& name, const char* et, const std::vector<int64_t>& sh) {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Parameter\" version=\"opset1\">\n"
               << "      <data shape=\"" << shape_str(sh) << "\" element_type=\"" << et << "\"/>\n"
               << "      <output><port id=\"0\" precision=\"" << prec_upper(et) << "\" names=\"" << name << "\">"
               << dims_xml(sh) << "</port></output>\n"
               << "    </layer>\n";
        return reg(id, 0);
    }

    int c_raw(const std::string& name, const char* et, const std::vector<int64_t>& sh,
              const void* data, size_t bytes) {
        while ((bin.size() & 63u) != 0u) bin.push_back(0);
        const size_t off = bin.size();
        bin.resize(off + bytes);
        if (bytes > 0) std::memcpy(bin.data() + off, data, bytes);
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Const\" version=\"opset1\">\n"
               << "      <data element_type=\"" << et << "\" shape=\"" << shape_str(sh)
               << "\" offset=\"" << off << "\" size=\"" << bytes << "\"/>\n"
               << "      <output><port id=\"0\" precision=\"" << prec_upper(et) << "\">"
               << dims_xml(sh) << "</port></output>\n"
               << "    </layer>\n";
        return reg(id, 0);
    }

    int c_i64(const std::string& name, const std::vector<int64_t>& vals) {
        return c_raw(name, "i64", {static_cast<int64_t>(vals.size())}, vals.data(), vals.size() * sizeof(int64_t));
    }

    int c_i64_s(const std::string& name, int64_t v) {
        return c_raw(name, "i64", {}, &v, sizeof(int64_t));
    }

    int c_f16_from_f32(const std::string& name, const std::vector<int64_t>& sh, const float* d, size_t n) {
        std::vector<uint16_t> fp16(n);
        for (size_t i = 0; i < n; ++i) fp16[i] = npu_f32_to_fp16(d[i]);
        return c_raw(name, "f16", sh, fp16.data(), n * sizeof(uint16_t));
    }

    int c_f16_from_bf16(const std::string& name, const std::vector<int64_t>& sh, const uint16_t* bf16, size_t n) {
        std::vector<uint16_t> fp16(n);
        for (size_t i = 0; i < n; ++i) fp16[i] = npu_f32_to_fp16(bf16_to_f32(bf16[i]));
        return c_raw(name, "f16", sh, fp16.data(), n * sizeof(uint16_t));
    }

    int convert(const std::string& name, int in_id, const std::vector<int64_t>& sh,
                const char* in_et, const char* out_et) {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Convert\" version=\"opset1\">\n"
               << "      <data destination_type=\"" << out_et << "\"/>\n"
               << "      <input><port id=\"0\" precision=\"" << prec_upper(in_et) << "\">" << dims_xml(sh) << "</port></input>\n"
               << "      <output><port id=\"1\" precision=\"" << prec_upper(out_et) << "\">" << dims_xml(sh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(in_id, op_of(in_id), id, 0);
        return reg(id, 1);
    }

    int binary(const char* op, const std::string& name,
               int a_id, const std::vector<int64_t>& a_sh,
               int b_id, const std::vector<int64_t>& b_sh,
               const std::vector<int64_t>& o_sh, const char* et = "f16",
               int a_port = -1, int b_port = -1) {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"" << op << "\" version=\"opset1\">\n"
               << "      <data auto_broadcast=\"numpy\"/>\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(a_sh) << "</port>\n"
               << "        <port id=\"1\" precision=\"" << prec_upper(et) << "\">" << dims_xml(b_sh) << "</port>\n"
               << "      </input>\n"
               << "      <output><port id=\"2\" precision=\"" << prec_upper(et) << "\">" << dims_xml(o_sh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(a_id, a_port >= 0 ? a_port : op_of(a_id), id, 0);
        add_edge(b_id, b_port >= 0 ? b_port : op_of(b_id), id, 1);
        return reg(id, 2);
    }

    // Weight matrix [out_c, in_c]: FP16 const or symmetric per-channel W8A16 (i8 -> Convert(f16) * scale[out_c, 1]).
    int w2d(const std::string& name, const uint16_t* bf16, int64_t oc, int64_t ic, NpuVisionPrecision prec) {
        const size_t total = static_cast<size_t>(oc) * static_cast<size_t>(ic);
        if (prec == NpuVisionPrecision::FP16) {
            return c_f16_from_bf16(name, {oc, ic}, bf16, total);
        }
        std::vector<int8_t> q(total);
        std::vector<uint16_t> scales(static_cast<size_t>(oc));
        for (int64_t r = 0; r < oc; ++r) {
            const uint16_t* row = bf16 + static_cast<size_t>(r) * static_cast<size_t>(ic);
            float amax = 0.0f;
            for (int64_t c = 0; c < ic; ++c) {
                amax = std::max(amax, std::fabs(bf16_to_f32(row[c])));
            }
            const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            const float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            scales[static_cast<size_t>(r)] = npu_f32_to_fp16(sc);
            int8_t* qrow = q.data() + static_cast<size_t>(r) * static_cast<size_t>(ic);
            for (int64_t c = 0; c < ic; ++c) {
                const int v = static_cast<int>(std::lrintf(bf16_to_f32(row[c]) * inv_sc));
                qrow[c] = static_cast<int8_t>(std::clamp(v, -127, 127));
            }
        }
        const int cq = c_raw(name + "_i8", "i8", {oc, ic}, q.data(), q.size());
        const int csc = c_raw(name + "_sc", "f16", {oc, 1}, scales.data(), scales.size() * sizeof(uint16_t));
        const int conv = convert(name + "_f16", cq, {oc, ic}, "i8", "f16");
        return binary("Multiply", name + "_deq", conv, {oc, ic}, csc, {oc, 1}, {oc, ic}, "f16");
    }

    int matmul(const std::string& name, int a_id, const std::vector<int64_t>& a_sh,
               int b_id, const std::vector<int64_t>& b_sh,
               const std::vector<int64_t>& o_sh, bool ta, bool tb, const char* et = "f16") {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"MatMul\" version=\"opset1\">\n"
               << "      <data transpose_a=\"" << (ta ? "true" : "false")
               << "\" transpose_b=\"" << (tb ? "true" : "false") << "\"/>\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(a_sh) << "</port>\n"
               << "        <port id=\"1\" precision=\"" << prec_upper(et) << "\">" << dims_xml(b_sh) << "</port>\n"
               << "      </input>\n"
               << "      <output><port id=\"2\" precision=\"" << prec_upper(et) << "\">" << dims_xml(o_sh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(a_id, op_of(a_id), id, 0);
        add_edge(b_id, op_of(b_id), id, 1);
        return reg(id, 2);
    }

    int mvn(const std::string& name, int in_id, const std::vector<int64_t>& sh, int axes_id, const char* et = "f16") {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"MVN\" version=\"opset6\">\n"
               << "      <data eps=\"1e-06\" eps_mode=\"inside_sqrt\" normalize_variance=\"true\"/>\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(sh) << "</port>\n"
               << "        <port id=\"1\" precision=\"I64\"><dim>1</dim></port>\n"
               << "      </input>\n"
               << "      <output><port id=\"2\" precision=\"" << prec_upper(et) << "\">" << dims_xml(sh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(in_id, op_of(in_id), id, 0);
        add_edge(axes_id, op_of(axes_id), id, 1);
        return reg(id, 2);
    }

    int layernorm(const std::string& name, int in_id, const std::vector<int64_t>& sh, int axes_id,
                  const float* w_f32, const float* b_f32, int64_t dim, const char* et = "f16") {
        const int m = mvn(name + "_mvn", in_id, sh, axes_id, et);
        const int cw = c_f16_from_f32(name + "_w", {1, 1, dim}, w_f32, static_cast<size_t>(dim));
        const int cb = c_f16_from_f32(name + "_b", {1, 1, dim}, b_f32, static_cast<size_t>(dim));
        const int mul = binary("Multiply", name + "_mul", m, sh, cw, {1, 1, dim}, sh, et);
        return binary("Add", name + "_add", mul, sh, cb, {1, 1, dim}, sh, et);
    }

    int gelu(const std::string& name, int in_id, const std::vector<int64_t>& sh,
             const char* mode, const char* et = "f16") {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Gelu\" version=\"opset7\">\n"
               << "      <data approximation_mode=\"" << mode << "\"/>\n"
               << "      <input><port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(sh) << "</port></input>\n"
               << "      <output><port id=\"1\" precision=\"" << prec_upper(et) << "\">" << dims_xml(sh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(in_id, op_of(in_id), id, 0);
        return reg(id, 1);
    }

    int reshape(const std::string& name, int in_id, const std::vector<int64_t>& ish,
                const std::vector<int64_t>& osh, const char* et = "f16", int in_port = -1) {
        const int p_id = c_i64(name + "_pat", osh);
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Reshape\" version=\"opset1\">\n"
               << "      <data special_zero=\"false\"/>\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(ish) << "</port>\n"
               << "        <port id=\"1\" precision=\"I64\"><dim>" << osh.size() << "</dim></port>\n"
               << "      </input>\n"
               << "      <output><port id=\"2\" precision=\"" << prec_upper(et) << "\">" << dims_xml(osh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(in_id, in_port >= 0 ? in_port : op_of(in_id), id, 0);
        add_edge(p_id, op_of(p_id), id, 1);
        return reg(id, 2);
    }

    int transpose(const std::string& name, int in_id, const std::vector<int64_t>& ish,
                  const std::vector<int64_t>& perm, const std::vector<int64_t>& osh, const char* et = "f16") {
        const int p_id = c_i64(name + "_perm", perm);
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Transpose\" version=\"opset1\">\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(ish) << "</port>\n"
               << "        <port id=\"1\" precision=\"I64\"><dim>" << perm.size() << "</dim></port>\n"
               << "      </input>\n"
               << "      <output><port id=\"2\" precision=\"" << prec_upper(et) << "\">" << dims_xml(osh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(in_id, op_of(in_id), id, 0);
        add_edge(p_id, op_of(p_id), id, 1);
        return reg(id, 2);
    }

    int split(const std::string& name, int in_id, const std::vector<int64_t>& ish,
              int64_t axis, int num_splits, const std::vector<int64_t>& osh, const char* et = "f16") {
        const int ax_id = c_i64_s(name + "_ax", axis);
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Split\" version=\"opset1\">\n"
               << "      <data num_splits=\"" << num_splits << "\"/>\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(ish) << "</port>\n"
               << "        <port id=\"1\" precision=\"I64\"/>\n"
               << "      </input>\n"
               << "      <output>\n";
        for (int k = 0; k < num_splits; ++k) {
            layers << "        <port id=\"" << (2 + k) << "\" precision=\"" << prec_upper(et) << "\">"
                   << dims_xml(osh) << "</port>\n";
        }
        layers << "      </output>\n"
               << "    </layer>\n";
        add_edge(in_id, op_of(in_id), id, 0);
        add_edge(ax_id, op_of(ax_id), id, 1);
        return reg(id, 2);
    }

    int concat2(const std::string& name, int a_id, int b_id, const std::vector<int64_t>& ish,
                int64_t axis, const std::vector<int64_t>& osh, const char* et = "f16") {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Concat\" version=\"opset1\">\n"
               << "      <data axis=\"" << axis << "\"/>\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(ish) << "</port>\n"
               << "        <port id=\"1\" precision=\"" << prec_upper(et) << "\">" << dims_xml(ish) << "</port>\n"
               << "      </input>\n"
               << "      <output><port id=\"2\" precision=\"" << prec_upper(et) << "\">" << dims_xml(osh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(a_id, op_of(a_id), id, 0);
        add_edge(b_id, op_of(b_id), id, 1);
        return reg(id, 2);
    }

    int sdpa(const std::string& name, int q_id, int k_id, int v_id, int mask_id,
             const std::vector<int64_t>& qkv_sh, const std::vector<int64_t>& m_sh, const char* et = "f16") {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name
               << "\" type=\"ScaledDotProductAttention\" version=\"opset13\">\n"
               << "      <data causal=\"false\"/>\n"
               << "      <input>\n"
               << "        <port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(qkv_sh) << "</port>\n"
               << "        <port id=\"1\" precision=\"" << prec_upper(et) << "\">" << dims_xml(qkv_sh) << "</port>\n"
               << "        <port id=\"2\" precision=\"" << prec_upper(et) << "\">" << dims_xml(qkv_sh) << "</port>\n"
               << "        <port id=\"3\" precision=\"" << prec_upper(et) << "\">" << dims_xml(m_sh) << "</port>\n"
               << "      </input>\n"
               << "      <output><port id=\"4\" precision=\"" << prec_upper(et) << "\">" << dims_xml(qkv_sh) << "</port></output>\n"
               << "    </layer>\n";
        add_edge(q_id, op_of(q_id), id, 0);
        add_edge(k_id, op_of(k_id), id, 1);
        add_edge(v_id, op_of(v_id), id, 2);
        add_edge(mask_id, op_of(mask_id), id, 3);
        return reg(id, 4);
    }

    void add_result(const std::string& name, int in_id, const std::vector<int64_t>& sh, const char* et = "f16") {
        const int id = next_id++;
        layers << "    <layer id=\"" << id << "\" name=\"" << name << "\" type=\"Result\" version=\"opset1\">\n"
               << "      <input><port id=\"0\" precision=\"" << prec_upper(et) << "\">" << dims_xml(sh) << "</port></input>\n"
               << "    </layer>\n";
        add_edge(in_id, op_of(in_id), id, 0);
    }

    std::string build_xml(const std::string& net_name) const {
        std::ostringstream ss;
        ss << "<?xml version=\"1.0\"?>\n"
           << "<net name=\"" << net_name << "\" version=\"11\">\n"
           << "  <layers>\n"
           << layers.str()
           << "  </layers>\n"
           << "  <edges>\n"
           << edges.str()
           << "  </edges>\n"
           << "</net>\n";
        return ss.str();
    }
};

void build_qwen4_vit_ir(const VisionConfig& cfg,
                        const NpuVisionWeightProvider& weights,
                        int64_t bucket_patches,
                        NpuVisionPrecision prec,
                        IrBuilder& ir) {
    const int64_t B = bucket_patches;
    const int64_t H = static_cast<int64_t>(cfg.hidden_size);
    const int64_t I = static_cast<int64_t>(cfg.intermediate_size);
    const int64_t P = static_cast<int64_t>(cfg.patch_input_dim());
    const int64_t NH = static_cast<int64_t>(cfg.num_heads);
    const int64_t HD = static_cast<int64_t>(cfg.head_dim);
    const int64_t HD2 = HD / 2;
    const int64_t M = static_cast<int64_t>(cfg.merge_hidden_size());
    const int64_t O = static_cast<int64_t>(cfg.out_hidden_size);
    const int64_t ms2 = static_cast<int64_t>(cfg.spatial_merge_size) * static_cast<int64_t>(cfg.spatial_merge_size);
    const int64_t BM = B / ms2;

    const int p_patches = ir.param("patches", "f16", {1, B, P});
    const int p_pos = ir.param("pos_plus_bias", "f16", {1, B, H});
    const int p_cos = ir.param("rope_cos", "f16", {1, 1, B, HD2});
    const int p_sin = ir.param("rope_sin", "f16", {1, 1, B, HD2});
    const int p_mask = ir.param("attn_mask", "f16", {1, 1, 1, B});
    const int axes_last = ir.c_i64("axes_last", {-1});

    // 1. PatchEmbed (keep tiny 3.5 MB patch projection in FP16 for maximum input fidelity) + PosEmbed (bias folded on CPU)
    const int pw = ir.w2d("patch_w", weights.patch_weight_bf16(), H, P, NpuVisionPrecision::FP16);
    int x = ir.matmul("patch_mm", p_patches, {1, B, P}, pw, {H, P}, {1, B, H}, false, true);
    x = ir.binary("Add", "patch_pos_add", x, {1, B, H}, p_pos, {1, B, H}, {1, B, H});

    // 2. 27 ViT Transformer Blocks
    for (uint32_t l = 0; l < cfg.depth; ++l) {
        const auto bp = weights.block_ptrs(l);
        const std::string p = "b" + std::to_string(l) + "_";

        const int n1 = ir.layernorm(p + "n1", x, {1, B, H}, axes_last, bp.norm1_w, bp.norm1_b, H);
        const int qkv_w = ir.w2d(p + "qkv_w", bp.qkv_w, 3 * H, H, prec);
        int qkv = ir.matmul(p + "qkv_mm", n1, {1, B, H}, qkv_w, {3 * H, H}, {1, B, 3 * H}, false, true);
        const int qkv_b = ir.c_f16_from_f32(p + "qkv_b", {1, 1, 3 * H}, bp.qkv_b, static_cast<size_t>(3 * H));
        qkv = ir.binary("Add", p + "qkv_add", qkv, {1, B, 3 * H}, qkv_b, {1, 1, 3 * H}, {1, B, 3 * H});

        const int sp = ir.split(p + "qkv_sp", qkv, {1, B, 3 * H}, 2, 3, {1, B, H});
        auto to_heads = [&](const std::string& nm, int out_port) {
            const int r = ir.reshape(nm + "_r", sp, {1, B, H}, {1, B, NH, HD}, "f16", out_port);
            return ir.transpose(nm + "_t", r, {1, B, NH, HD}, {0, 2, 1, 3}, {1, NH, B, HD});
        };
        const int Q = to_heads(p + "q", 2);
        const int K = to_heads(p + "k", 3);
        const int V = to_heads(p + "v", 4);

        auto apply_rope = [&](const std::string& nm, int t_id) {
            const int rsp = ir.split(nm + "_sp", t_id, {1, NH, B, HD}, 3, 2, {1, NH, B, HD2});
            const int t0c = ir.binary("Multiply", nm + "_0c", rsp, {1, NH, B, HD2}, p_cos, {1, 1, B, HD2},
                                      {1, NH, B, HD2}, "f16", 2, -1);
            const int t1s = ir.binary("Multiply", nm + "_1s", rsp, {1, NH, B, HD2}, p_sin, {1, 1, B, HD2},
                                      {1, NH, B, HD2}, "f16", 3, -1);
            const int out0 = ir.binary("Subtract", nm + "_o0", t0c, {1, NH, B, HD2}, t1s, {1, NH, B, HD2},
                                       {1, NH, B, HD2});
            const int t1c = ir.binary("Multiply", nm + "_1c", rsp, {1, NH, B, HD2}, p_cos, {1, 1, B, HD2},
                                      {1, NH, B, HD2}, "f16", 3, -1);
            const int t0s = ir.binary("Multiply", nm + "_0s", rsp, {1, NH, B, HD2}, p_sin, {1, 1, B, HD2},
                                      {1, NH, B, HD2}, "f16", 2, -1);
            const int out1 = ir.binary("Add", nm + "_o1", t1c, {1, NH, B, HD2}, t0s, {1, NH, B, HD2},
                                       {1, NH, B, HD2});
            return ir.concat2(nm + "_cat", out0, out1, {1, NH, B, HD2}, 3, {1, NH, B, HD});
        };
        const int Qr = apply_rope(p + "rq", Q);
        const int Kr = apply_rope(p + "rk", K);

        const int attn_h = ir.sdpa(p + "sdpa", Qr, Kr, V, p_mask, {1, NH, B, HD}, {1, 1, 1, B});
        const int attn_t = ir.transpose(p + "at", attn_h, {1, NH, B, HD}, {0, 2, 1, 3}, {1, B, NH, HD});
        const int attn_f = ir.reshape(p + "af", attn_t, {1, B, NH, HD}, {1, B, H});

        const int proj_w = ir.w2d(p + "proj_w", bp.proj_w, H, H, prec);
        int proj = ir.matmul(p + "proj_mm", attn_f, {1, B, H}, proj_w, {H, H}, {1, B, H}, false, true);
        const int proj_b = ir.c_f16_from_f32(p + "proj_b", {1, 1, H}, bp.proj_b, static_cast<size_t>(H));
        proj = ir.binary("Add", p + "proj_add", proj, {1, B, H}, proj_b, {1, 1, H}, {1, B, H});
        x = ir.binary("Add", p + "res1", x, {1, B, H}, proj, {1, B, H}, {1, B, H});

        const int n2 = ir.layernorm(p + "n2", x, {1, B, H}, axes_last, bp.norm2_w, bp.norm2_b, H);
        const int fc1_w = ir.w2d(p + "fc1_w", bp.fc1_w, I, H, prec);
        int m = ir.matmul(p + "fc1_mm", n2, {1, B, H}, fc1_w, {I, H}, {1, B, I}, false, true);
        const int fc1_b = ir.c_f16_from_f32(p + "fc1_b", {1, 1, I}, bp.fc1_b, static_cast<size_t>(I));
        m = ir.binary("Add", p + "fc1_add", m, {1, B, I}, fc1_b, {1, 1, I}, {1, B, I});
        m = ir.gelu(p + "gelu", m, {1, B, I}, "tanh");
        const int fc2_w = ir.w2d(p + "fc2_w", bp.fc2_w, H, I, prec);
        m = ir.matmul(p + "fc2_mm", m, {1, B, I}, fc2_w, {H, I}, {1, B, H}, false, true);
        const int fc2_b = ir.c_f16_from_f32(p + "fc2_b", {1, 1, H}, bp.fc2_b, static_cast<size_t>(H));
        m = ir.binary("Add", p + "fc2_add", m, {1, B, H}, fc2_b, {1, 1, H}, {1, B, H});
        x = ir.binary("Add", p + "res2", x, {1, B, H}, m, {1, B, H}, {1, B, H});
    }

    // 3. PatchMerger (pre-shuffle LayerNorm -> 2x2 merge reshape -> fc1 + exact GELU -> fc2)
    const auto mp = weights.merger_ptrs();
    const int mn = ir.layernorm("m_n", x, {1, B, H}, axes_last, mp.norm_w, mp.norm_b, H);
    const int mr = ir.reshape("m_r", mn, {1, B, H}, {1, BM, M});
    const int m1_w = ir.w2d("m_fc1_w", mp.fc1_w, M, M, prec);
    int y = ir.matmul("m_fc1_mm", mr, {1, BM, M}, m1_w, {M, M}, {1, BM, M}, false, true);
    const int m1_b = ir.c_f16_from_f32("m_fc1_b", {1, 1, M}, mp.fc1_b, static_cast<size_t>(M));
    y = ir.binary("Add", "m_fc1_add", y, {1, BM, M}, m1_b, {1, 1, M}, {1, BM, M});
    y = ir.gelu("m_gelu", y, {1, BM, M}, "erf");
    const int m2_w = ir.w2d("m_fc2_w", mp.fc2_w, O, M, prec);
    int out = ir.matmul("m_fc2_mm", y, {1, BM, M}, m2_w, {O, M}, {1, BM, O}, false, true);
    const int m2_b = ir.c_f16_from_f32("m_fc2_b", {1, 1, O}, mp.fc2_b, static_cast<size_t>(O));
    out = ir.binary("Add", "m_fc2_add", out, {1, BM, O}, m2_b, {1, 1, O}, {1, BM, O});
    ir.add_result("vision_out", out, {1, BM, O});
}

void fill_pos_plus_bias_bilinear(const ImageGridTHW& grid,
                                 const VisionConfig& cfg,
                                 const uint16_t* pos_embed_bf16,
                                 const float* patch_bias_f32,
                                 uint32_t bucket_patches,
                                 uint16_t* dst_fp16) {
    const uint32_t N = grid.num_patches();
    const uint32_t H = cfg.hidden_size;
    const uint32_t ms = cfg.spatial_merge_size;
    const uint32_t pos_side = cfg.pos_grid_side();
    const uint32_t hw = grid.h * grid.w;
    const uint32_t blocks_w = grid.w / ms;
    const uint32_t m2 = ms * ms;
    const float denom_h = static_cast<float>(grid.h > 1u ? (grid.h - 1u) : 1u);
    const float denom_w = static_cast<float>(grid.w > 1u ? (grid.w - 1u) : 1u);
    const int32_t max_i = static_cast<int32_t>(pos_side - 1u);

    std::vector<uint16_t> bias_fp16(H);
    for (uint32_t d = 0; d < H; ++d) bias_fp16[d] = npu_f32_to_fp16(patch_bias_f32[d]);

    for (uint32_t i = 0; i < bucket_patches; ++i) {
        uint16_t* dst = dst_fp16 + static_cast<size_t>(i) * H;
        if (i >= N) {
            std::memcpy(dst, bias_fp16.data(), static_cast<size_t>(H) * sizeof(uint16_t));
            continue;
        }
        const uint32_t within = i % hw;
        const uint32_t in_col = within % ms;
        const uint32_t in_row = (within / ms) % ms;
        const uint32_t block_col = (within / m2) % blocks_w;
        const uint32_t block_row = within / (m2 * blocks_w);
        const uint32_t row = block_row * ms + in_row;
        const uint32_t col = block_col * ms + in_col;

        const float src_h = static_cast<float>(row) * static_cast<float>(pos_side - 1u) / denom_h;
        const float src_w = static_cast<float>(col) * static_cast<float>(pos_side - 1u) / denom_w;
        const int32_t h0_raw = static_cast<int32_t>(std::floor(src_h));
        const int32_t w0_raw = static_cast<int32_t>(std::floor(src_w));
        const float dh = src_h - static_cast<float>(h0_raw);
        const float dw = src_w - static_cast<float>(w0_raw);

        const uint32_t h0 = static_cast<uint32_t>(std::clamp(h0_raw, 0, max_i));
        const uint32_t h1 = static_cast<uint32_t>(std::clamp(h0_raw + 1, 0, max_i));
        const uint32_t w0 = static_cast<uint32_t>(std::clamp(w0_raw, 0, max_i));
        const uint32_t w1 = static_cast<uint32_t>(std::clamp(w0_raw + 1, 0, max_i));

        const float wt00 = (1.0f - dh) * (1.0f - dw);
        const float wt01 = (1.0f - dh) * dw;
        const float wt10 = dh * (1.0f - dw);
        const float wt11 = dh * dw;

        const uint16_t* p00 = pos_embed_bf16 + static_cast<size_t>(h0 * pos_side + w0) * H;
        const uint16_t* p01 = pos_embed_bf16 + static_cast<size_t>(h0 * pos_side + w1) * H;
        const uint16_t* p10 = pos_embed_bf16 + static_cast<size_t>(h1 * pos_side + w0) * H;
        const uint16_t* p11 = pos_embed_bf16 + static_cast<size_t>(h1 * pos_side + w1) * H;
        for (uint32_t d = 0; d < H; ++d) {
            const float pe = wt00 * bf16_to_f32(p00[d]) + wt01 * bf16_to_f32(p01[d]) +
                             wt10 * bf16_to_f32(p10[d]) + wt11 * bf16_to_f32(p11[d]);
            dst[d] = npu_f32_to_fp16(pe + patch_bias_f32[d]);
        }
    }
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

}  // namespace

// ============================================================================
// Public Env / Bucket / Math Helpers
// ============================================================================

bool npu_vision_env_enabled() {
    const char* v = std::getenv("EXTENSA_NPU_VISION");
    if (v == nullptr || v[0] == '\0') return false;
    const std::string s = to_lower_ascii(v);
    return (s == "1" || s == "true" || s == "yes" || s == "on" || s == "auto");
}

NpuVisionPrecision npu_vision_env_precision() {
    const char* v = std::getenv("EXTENSA_NPU_VISION_PREC");
    if (v == nullptr || v[0] == '\0') return NpuVisionPrecision::W8A16;
    const std::string s = to_lower_ascii(v);
    if (s == "fp16" || s == "f16") return NpuVisionPrecision::FP16;
    return NpuVisionPrecision::W8A16;
}

uint32_t npu_vision_env_max_patches() {
    const char* v = std::getenv("EXTENSA_NPU_VISION_MAX_PATCHES");
    if (v == nullptr || v[0] == '\0') return 2048u;
    const long parsed = std::strtol(v, nullptr, 10);
    if (parsed < 256l) return 256u;
    if (parsed > 3200l) return 3200u;
    return static_cast<uint32_t>(parsed);
}

std::string default_npu_vision_cache_dir() {
    if (const char* ov = std::getenv("EXTENSA_NPU_VISION_CACHE_DIR"); ov != nullptr && ov[0] != '\0') {
        return std::string(ov);
    }
#ifdef _WIN32
    if (const char* la = std::getenv("LOCALAPPDATA"); la != nullptr && la[0] != '\0') {
        return std::string(la) + "\\extensa\\npu-vision";
    }
    if (const char* home = compat::user_home_dir(); home != nullptr) {
        return std::string(home) + "\\.cache\\extensa\\npu-vision";
    }
    return "extensa-npu-vision-cache";
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') {
        return std::string(xdg) + "/extensa/npu-vision";
    }
    if (const char* home = compat::user_home_dir(); home != nullptr) {
        return std::string(home) + "/.cache/extensa/npu-vision";
    }
    return "/tmp/extensa-npu-vision-" + std::to_string(::geteuid());
#endif
}

uint32_t select_npu_vision_bucket(uint32_t num_patches, uint32_t max_patches) {
    if (num_patches == 0u || num_patches > max_patches) return 0u;
    static constexpr std::array<uint32_t, 5> kBuckets = {256u, 576u, 1024u, 2048u, 3200u};
    for (uint32_t b : kBuckets) {
        if (b >= num_patches && b <= max_patches) return b;
    }
    return 0u;
}

uint16_t npu_f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_m = (mant + (1u << (shift - 1u)) - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) {
        if ((x & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite FP16 (65504.0)
    }
    uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if ((rounded & 0x800000u) != 0u) {
        rounded = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float npu_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

void fill_npu_vision_attention_mask(uint32_t valid_patches, uint32_t bucket_patches, uint16_t* dst_fp16) {
    const uint16_t zero_h = npu_f32_to_fp16(0.0f);
    const uint16_t neg_h = npu_f32_to_fp16(-10000.0f);
    for (uint32_t j = 0; j < bucket_patches; ++j) {
        dst_fp16[j] = (j < valid_patches) ? zero_h : neg_h;
    }
}

void fill_npu_vision_rope_2d(const ImageGridTHW& grid,
                             uint32_t merge_size,
                             uint32_t head_dim,
                             double rope_theta,
                             uint32_t bucket_patches,
                             uint16_t* dst_cos_fp16,
                             uint16_t* dst_sin_fp16) {
    const uint32_t N = grid.num_patches();
    const uint32_t hd2 = head_dim / 2u;
    const uint32_t hd4 = head_dim / 4u;
    const uint32_t hw = grid.h * grid.w;
    const uint32_t blocks_w = grid.w / merge_size;
    const uint32_t m2 = merge_size * merge_size;
    const uint16_t one_h = npu_f32_to_fp16(1.0f);
    const uint16_t zero_h = npu_f32_to_fp16(0.0f);

    std::vector<double> inv_freq(hd4);
    for (uint32_t k = 0; k < hd4; ++k) {
        inv_freq[k] = 1.0 / std::pow(rope_theta, static_cast<double>(2u * k) / static_cast<double>(hd2));
    }

    for (uint32_t i = 0; i < bucket_patches; ++i) {
        uint16_t* dc = dst_cos_fp16 + static_cast<size_t>(i) * hd2;
        uint16_t* ds = dst_sin_fp16 + static_cast<size_t>(i) * hd2;
        if (i >= N) {
            for (uint32_t j = 0; j < hd2; ++j) {
                dc[j] = one_h;
                ds[j] = zero_h;
            }
            continue;
        }
        const uint32_t within = i % hw;
        const uint32_t row = (within / (m2 * blocks_w)) * merge_size + ((within / merge_size) % merge_size);
        const uint32_t col = ((within / m2) % blocks_w) * merge_size + (within % merge_size);
        for (uint32_t j = 0; j < hd2; ++j) {
            const bool is_w = (j >= hd4);
            const uint32_t k = is_w ? (j - hd4) : j;
            const double ang = static_cast<double>(is_w ? col : row) * inv_freq[k];
            dc[j] = npu_f32_to_fp16(static_cast<float>(std::cos(ang)));
            ds[j] = npu_f32_to_fp16(static_cast<float>(std::sin(ang)));
        }
    }
}

// ============================================================================
// Qwen4NpuVisionBackend Implementation
// ============================================================================

struct Qwen4NpuVisionBackend::Impl {
    static constexpr size_t kMaxResidentBuckets = 2u;

    struct CompiledBucket {
        uint32_t bucket{0};
        ov_compiled_model* compiled{nullptr};
        ov_infer_request* req{nullptr};
        std::array<ov_tensor*, 5> in_tensors{};
        std::array<uint16_t*, 5> in_ptrs{};
        ov_tensor* out_tensor{nullptr};
        const uint16_t* out_ptr{nullptr};

        void destroy(const OvCApi& ov) {
            for (auto*& t : in_tensors) {
                if (t) {
                    ov.tensor_free(t);
                    t = nullptr;
                }
            }
            in_ptrs.fill(nullptr);
            if (out_tensor) {
                ov.tensor_free(out_tensor);
                out_tensor = nullptr;
            }
            out_ptr = nullptr;
            if (req) {
                ov.infer_request_free(req);
                req = nullptr;
            }
            if (compiled) {
                ov.compiled_model_free(compiled);
                compiled = nullptr;
            }
        }
    };

    mutable std::mutex mu;
    bool ready{false};
    VisionConfig cfg{};
    NpuVisionPrecision prec{NpuVisionPrecision::W8A16};
    uint32_t max_patches{2048u};
    std::string cache_dir;
    std::string device_name;
    std::string ov_version;
    uint64_t model_fp{0};
    ov_core* core{nullptr};

    // LRU list of resident compiled buckets (front = MRU)
    std::list<CompiledBucket> lru;
    std::unordered_map<uint32_t, std::list<CompiledBucket>::iterator> bucket_map;

    std::string blob_path_for(uint32_t bucket) const {
        const char* pstr = (prec == NpuVisionPrecision::FP16) ? "fp16" : "w8a16";
        const std::string fname = "qwen4_vit_v1_" + hex_u64(model_fp) + "_n" + std::to_string(bucket) + "_" + pstr + ".blob";
        return (std::filesystem::path(cache_dir) / fname).string();
    }

    bool bind_request(const OvCApi& ov, CompiledBucket& cb, std::string& err) {
        if (ov.compiled_model_create_infer_request(cb.compiled, &cb.req) != kOvOk || cb.req == nullptr) {
            err = "NPU create_infer_request failed: " + ov.last_error("unknown");
            return false;
        }
        const uint64_t B = static_cast<uint64_t>(cb.bucket);
        const uint64_t ms2 = static_cast<uint64_t>(cfg.spatial_merge_size) * cfg.spatial_merge_size;
        const std::array<size_t, 5> expected_in_bytes = {
            static_cast<size_t>(B * cfg.patch_input_dim() * sizeof(uint16_t)),
            static_cast<size_t>(B * cfg.hidden_size * sizeof(uint16_t)),
            static_cast<size_t>(B * (cfg.head_dim / 2u) * sizeof(uint16_t)),
            static_cast<size_t>(B * (cfg.head_dim / 2u) * sizeof(uint16_t)),
            static_cast<size_t>(B * sizeof(uint16_t)),
        };
        const size_t expected_out_bytes =
            static_cast<size_t>((B / ms2) * cfg.out_hidden_size * sizeof(uint16_t));

        for (size_t i = 0; i < 5u; ++i) {
            if (ov.infer_request_get_input_tensor_by_index(cb.req, i, &cb.in_tensors[i]) != kOvOk ||
                cb.in_tensors[i] == nullptr) {
                err = "NPU get_input_tensor failed at index " + std::to_string(i);
                return false;
            }
            size_t actual_bytes = 0;
            if (ov.tensor_get_byte_size(cb.in_tensors[i], &actual_bytes) != kOvOk ||
                actual_bytes < expected_in_bytes[i]) {
                err = "NPU input tensor byte size mismatch at index " + std::to_string(i) +
                      " (got " + std::to_string(actual_bytes) + ", need " +
                      std::to_string(expected_in_bytes[i]) + ")";
                return false;
            }
            void* p = nullptr;
            if (ov.tensor_data(cb.in_tensors[i], &p) != kOvOk || p == nullptr) {
                err = "NPU input tensor_data failed at index " + std::to_string(i);
                return false;
            }
            cb.in_ptrs[i] = static_cast<uint16_t*>(p);
        }
        if (ov.infer_request_get_output_tensor_by_index(cb.req, 0u, &cb.out_tensor) != kOvOk ||
            cb.out_tensor == nullptr) {
            err = "NPU get_output_tensor failed";
            return false;
        }
        size_t out_bytes = 0;
        if (ov.tensor_get_byte_size(cb.out_tensor, &out_bytes) != kOvOk ||
            out_bytes < expected_out_bytes) {
            err = "NPU output tensor byte size mismatch (got " + std::to_string(out_bytes) +
                  ", need " + std::to_string(expected_out_bytes) + ")";
            return false;
        }
        void* op = nullptr;
        if (ov.tensor_data(cb.out_tensor, &op) != kOvOk || op == nullptr) {
            err = "NPU output tensor_data failed";
            return false;
        }
        cb.out_ptr = static_cast<const uint16_t*>(op);
        return true;
    }

    bool get_or_compile_bucket(uint32_t bucket,
                               const NpuVisionWeightProvider& weights,
                               CompiledBucket*& out_cb,
                               NpuVisionStats& stats,
                               std::string& err) {
        out_cb = nullptr;
        const OvCApi& ov = OvCApi::instance();

        // 1. In-memory LRU hit (0 ms load!)
        if (auto it = bucket_map.find(bucket); it != bucket_map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            out_cb = &(*it->second);
            stats.cache_hit_mem = true;
            return true;
        }

        // Evict LRU entry if at resident cap before allocating another ~450 MB compiled graph
        while (lru.size() >= kMaxResidentBuckets) {
            auto& victim = lru.back();
            bucket_map.erase(victim.bucket);
            victim.destroy(ov);
            lru.pop_back();
        }

        const auto t0 = std::chrono::steady_clock::now();
        const std::string bpath = blob_path_for(bucket);
        CompiledBucket cb;
        cb.bucket = bucket;

        // 2. Disk .blob cache hit (fast import, skips reading 893 MB vision safetensors!)
        {
            std::error_code ec;
            bool safe_dir = true;
#ifndef _WIN32
            struct stat dst{};
            if (::lstat(cache_dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
                safe_dir = false;
            }
#endif
            if (safe_dir && !std::filesystem::is_symlink(bpath, ec) && !ec &&
                std::filesystem::is_regular_file(bpath, ec) && !ec) {
                std::ifstream ifs(bpath, std::ios::binary | std::ios::ate);
                const std::streamoff sz = ifs ? static_cast<std::streamoff>(ifs.tellg()) : std::streamoff{0};
                if (sz > 0) {
                    ifs.seekg(0, std::ios::beg);
                    std::vector<char> blob(static_cast<size_t>(sz));
                    if (ifs.read(blob.data(), sz)) {
                        if (ov.core_import_model(core, blob.data(), blob.size(), "NPU", &cb.compiled) == kOvOk &&
                            cb.compiled != nullptr) {
                            if (bind_request(ov, cb, err)) {
                                stats.cache_hit_disk = true;
                                stats.load_or_compile_ms +=
                                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                                        .count();
                                lru.push_front(cb);
                                bucket_map[bucket] = lru.begin();
                                out_cb = &lru.front();
                                return true;
                            }
                            cb.destroy(ov);
                        } else {
                            // Stale/incompatible blob (e.g. driver/compiler update): delete and recompile cleanly
                            std::filesystem::remove(bpath, ec);
                        }
                    }
                }
            }
        }

        // 3. Cold compile from in-memory OpenVINO IR (requires full ViT weights once)
        if (!weights.ensure_full_loaded(err)) return false;

        std::fprintf(stderr,
                     "[extensa] npu-vision: compiling Qwen4 ViT bucket N=%u (%s) on %s (one-time, caching to %s)...\n",
                     bucket, (prec == NpuVisionPrecision::FP16) ? "FP16" : "W8A16",
                     device_name.empty() ? "NPU" : device_name.c_str(), bpath.c_str());

        IrBuilder ir;
        build_qwen4_vit_ir(cfg, weights, static_cast<int64_t>(bucket), prec, ir);
        const std::string xml = ir.build_xml("qwen4_vit_n" + std::to_string(bucket));

        int64_t bin_dim = static_cast<int64_t>(ir.bin.size());
        ov_shape_t wshape{1, &bin_dim};
        ov_tensor* wtensor = nullptr;
        if (ov.tensor_create_from_host_ptr(kOvU8, wshape, ir.bin.data(), &wtensor) != kOvOk || wtensor == nullptr) {
            err = "NPU create weights tensor failed: " + ov.last_error("unknown");
            return false;
        }
        ov_model* model = nullptr;
        const ov_status_e r_rc =
            ov.core_read_model_from_memory_buffer(core, xml.data(), xml.size(), wtensor, &model);
        if (r_rc != kOvOk || model == nullptr) {
            ov.tensor_free(wtensor);
            err = "NPU read_model_from_memory_buffer failed: " + ov.last_error("unknown");
            return false;
        }

        ov_status_e c_rc = -1;
        if (ov.core_compile_model_props != nullptr) {
            const ov_property_t props[1] = {{"NPU_TURBO", "YES"}};
            c_rc = ov.core_compile_model_props(core, model, "NPU", 1u, props, &cb.compiled);
        } else {
            c_rc = ov.core_compile_model(core, model, "NPU", 2u, &cb.compiled, "NPU_TURBO", "YES");
        }
        ov.model_free(model);
        ov.tensor_free(wtensor);
        if (c_rc != kOvOk || cb.compiled == nullptr) {
            err = "NPU compile_model failed for bucket N=" + std::to_string(bucket) + ": " + ov.last_error("unknown");
            return false;
        }

        // Atomically export compiled .blob to disk cache (best-effort; inference still succeeds if cache dir unwritable)
        {
            std::error_code ec;
            std::filesystem::create_directories(cache_dir, ec);
            if (!ec) {
                bool safe_dir = true;
#ifndef _WIN32
                struct stat dst{};
                if (::lstat(cache_dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
                    safe_dir = false;
                } else {
                    (void) ::chmod(cache_dir.c_str(), 0700);
                }
#endif
                if (safe_dir) {
                    const std::string tmp_path = bpath + ".tmp." + std::to_string(compat::current_pid());
                    if (ov.compiled_model_export_model(cb.compiled, tmp_path.c_str()) == kOvOk) {
#ifndef _WIN32
                        (void) ::chmod(tmp_path.c_str(), 0600);
#endif
                        std::filesystem::rename(tmp_path, bpath, ec);
                        if (ec) std::filesystem::remove(tmp_path, ec);
                    } else {
                        std::filesystem::remove(tmp_path, ec);
                    }
                }
            }
        }

        if (!bind_request(ov, cb, err)) {
            cb.destroy(ov);
            return false;
        }

        stats.compiled_cold = true;
        stats.load_or_compile_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        lru.push_front(cb);
        bucket_map[bucket] = lru.begin();
        out_cb = &lru.front();
        return true;
    }

    void release_locked() {
        const OvCApi& ov = OvCApi::instance();
        for (auto& cb : lru) cb.destroy(ov);
        lru.clear();
        bucket_map.clear();
        if (core != nullptr && ov.loaded) {
            ov.core_free(core);
            core = nullptr;
        }
        ready = false;
    }
};

Qwen4NpuVisionBackend::Qwen4NpuVisionBackend() : impl_(std::make_unique<Impl>()) {}

Qwen4NpuVisionBackend::~Qwen4NpuVisionBackend() { release(); }

bool Qwen4NpuVisionBackend::init(const std::string& model_dir, const VisionConfig& cfg, std::string& err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->release_locked();

    if (!cfg.has_vision) {
        err = "checkpoint has no vision_config";
        return false;
    }
    const OvCApi& ov = OvCApi::instance();
    if (!ov.loaded) {
        err = ov.load_error;
        return false;
    }

    if (ov.core_create(&impl_->core) != kOvOk || impl_->core == nullptr) {
        err = "ov_core_create failed: " + ov.last_error("unknown");
        return false;
    }

    // Enumerating all devices can initialize unrelated GPU/OpenCL drivers
    // inside the CUDA process. Only the NPU plugin is needed here.
    char* name = nullptr;
    const auto status = ov.core_get_property(impl_->core, "NPU", "FULL_DEVICE_NAME", &name);
    if (status != kOvOk || !name || !*name) {
        err = "OpenVINO NPU probe failed: " + ov.last_error("no device name");
        if (name) ov.ov_free(name);
        impl_->release_locked();
        return false;
    }
    impl_->device_name = name;
    ov.ov_free(name);

    impl_->ov_version.clear();
    if (ov.get_openvino_version && ov.version_free) {
        ov_version_t ver{};
        if (ov.get_openvino_version(&ver) == kOvOk) {
            if (ver.buildNumber) impl_->ov_version = ver.buildNumber;
            ov.version_free(&ver);
        }
    }

    impl_->cfg = cfg;
    impl_->prec = npu_vision_env_precision();
    impl_->max_patches = npu_vision_env_max_patches();
    impl_->cache_dir = default_npu_vision_cache_dir();
    impl_->model_fp = compute_model_fingerprint(model_dir, cfg, impl_->ov_version, impl_->device_name);
    impl_->ready = true;
    return true;
}

bool Qwen4NpuVisionBackend::is_ready() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->ready;
}

uint32_t Qwen4NpuVisionBackend::max_patches() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->max_patches;
}

NpuVisionPrecision Qwen4NpuVisionBackend::precision() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->prec;
}

const std::string& Qwen4NpuVisionBackend::device_name() const { return impl_->device_name; }

bool Qwen4NpuVisionBackend::can_encode(const std::vector<PreprocessedImage>& images) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ready || images.empty()) return false;
    const uint32_t ms = impl_->cfg.spatial_merge_size;
    for (const auto& im : images) {
        if (im.grid.h == 0u || im.grid.w == 0u || (im.grid.h % ms) != 0u || (im.grid.w % ms) != 0u) return false;
        if (select_npu_vision_bucket(im.grid.num_patches(), impl_->max_patches) == 0u) return false;
    }
    return true;
}

bool Qwen4NpuVisionBackend::encode_images(const std::vector<PreprocessedImage>& images,
                                          const NpuVisionWeightProvider& weights,
                                          VisionEmbeddingBatch& out,
                                          NpuVisionStats* stats_out,
                                          std::string& err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    out = VisionEmbeddingBatch{};
    NpuVisionStats stats{};
    stats.precision = impl_->prec;

    if (!impl_->ready) {
        err = "NPU vision backend is not initialized";
        return false;
    }
    if (images.empty()) {
        if (stats_out) *stats_out = stats;
        return true;
    }

    const auto t_total0 = std::chrono::steady_clock::now();
    const VisionConfig& cfg = impl_->cfg;
    const uint32_t ms = cfg.spatial_merge_size;
    const uint32_t P = cfg.patch_input_dim();
    const uint32_t O = cfg.out_hidden_size;

    uint32_t total_merged = 0u;
    std::vector<uint32_t> buckets;
    buckets.reserve(images.size());
    for (const auto& im : images) {
        if (im.grid.h == 0u || im.grid.w == 0u || (im.grid.h % ms) != 0u || (im.grid.w % ms) != 0u) {
            err = "vision image grid dimensions must be non-zero multiples of spatial_merge_size";
            return false;
        }
        const uint32_t np = im.grid.num_patches();
        if (im.patches.size() != static_cast<size_t>(np) * P) {
            err = "vision preprocessed patch buffer size mismatch";
            return false;
        }
        const uint32_t b = select_npu_vision_bucket(np, impl_->max_patches);
        if (b == 0u) {
            err = "image patch count " + std::to_string(np) + " exceeds NPU max_patches " +
                  std::to_string(impl_->max_patches);
            return false;
        }
        buckets.push_back(b);
        out.grids.push_back(im.grid);
        total_merged += im.grid.merged_tokens(ms);
    }

    // Load only the lightweight ~5.3 MB pos_embed + patch_bias first (skips 893 MB read on warm .blob hits!)
    if (!weights.ensure_pos_loaded(err)) return false;
    const float* patch_b = weights.patch_bias_f32();
    const uint16_t* pos_w = weights.pos_embed_bf16();

    out.total_tokens = total_merged;
    out.embeddings_bf16.resize(static_cast<size_t>(total_merged) * O);
    uint32_t out_tok_off = 0u;

    const OvCApi& ov = OvCApi::instance();
    for (size_t idx = 0; idx < images.size(); ++idx) {
        const auto& im = images[idx];
        const uint32_t np = im.grid.num_patches();
        const uint32_t nm = im.grid.merged_tokens(ms);
        const uint32_t bucket = buckets[idx];
        stats.last_bucket = bucket;

        Impl::CompiledBucket* cb = nullptr;
        if (!impl_->get_or_compile_bucket(bucket, weights, cb, stats, err)) return false;

        // Fill zero-copy L0 host input tensors directly!
        const auto tp0 = std::chrono::steady_clock::now();
        uint16_t* dst_patches = cb->in_ptrs[0];
        const size_t valid_patch_elems = static_cast<size_t>(np) * P;
        const size_t bucket_patch_elems = static_cast<size_t>(bucket) * P;
        for (size_t i = 0; i < valid_patch_elems; ++i) {
            dst_patches[i] = npu_f32_to_fp16(im.patches[i]);
        }
        if (bucket_patch_elems > valid_patch_elems) {
            std::memset(dst_patches + valid_patch_elems, 0,
                        (bucket_patch_elems - valid_patch_elems) * sizeof(uint16_t));
        }

        fill_pos_plus_bias_bilinear(im.grid, cfg, pos_w, patch_b, bucket, cb->in_ptrs[1]);
        fill_npu_vision_rope_2d(im.grid, ms, cfg.head_dim, cfg.rope_theta, bucket, cb->in_ptrs[2], cb->in_ptrs[3]);
        fill_npu_vision_attention_mask(np, bucket, cb->in_ptrs[4]);
        stats.prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        const auto ti0 = std::chrono::steady_clock::now();
        if (ov.infer_request_infer(cb->req) != kOvOk) {
            err = "NPU infer_request_infer failed: " + ov.last_error("unknown");
            return false;
        }
        stats.infer_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();

        // Copy valid [nm, O] FP16 output rows -> BF16
        const uint16_t* src_fp16 = cb->out_ptr;
        uint16_t* dst_bf16 = out.embeddings_bf16.data() + static_cast<size_t>(out_tok_off) * O;
        const size_t out_elems = static_cast<size_t>(nm) * O;
        for (size_t i = 0; i < out_elems; ++i) {
            dst_bf16[i] = f32_to_bf16_rne(npu_fp16_to_f32(src_fp16[i]));
        }
        out_tok_off += nm;
    }

    stats.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
    if (stats_out) *stats_out = stats;
    return true;
}

void Qwen4NpuVisionBackend::release() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->release_locked();
}

}  // namespace extensa::models::qwen4_moe
