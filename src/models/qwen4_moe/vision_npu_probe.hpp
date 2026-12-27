#pragma once

#include <memory>
#include <string>

namespace extensa::models::qwen4_moe::detail {

// Query only the NPU plugin. Global device enumeration can initialize unrelated
// GPU/OpenCL drivers in a process that already uses CUDA. An empty result lets
// the vision encoder use its existing CUDA fallback.
template <typename Core, typename Get, typename Free>
std::string probe_npu_name(const Core* core, Get get, Free release) {
    if (!get || !release) return {};
    auto property = [&](const char* key) -> std::string {
        char* raw = nullptr;
        const auto status = get(core, "NPU", key, &raw);
        std::unique_ptr<char, Free> value(raw, release);
        if (status != 0 || !value) return {};
        return value.get();
    };

    auto name = property("FULL_DEVICE_NAME");
    if (name.find_first_not_of(" \t\r\n") != std::string::npos) return name;

    // Older plugins may expose device IDs without a display name. Keep the
    // original generic label and do not expose the IDs in logs.
    const auto ids = property("AVAILABLE_DEVICES");
    if (ids.find_first_not_of(" \t\r\n[],") == std::string::npos) return {};
    return "Intel NPU";
}

}  // namespace extensa::models::qwen4_moe::detail
