#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/core/win_compat.hpp"
#include "vk_api.hpp"
#include "vk_igpu_nvfp4_spv.hpp"
#include "vk_router_compat_spv.hpp"
#include "vk_router_spv.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace extensa::ops {
using namespace vk;
namespace {

using Shape = models::qwen4_moe::Qwen4A3BShape;
constexpr size_t kQ6Header = 32;  // align the first Q6Block1024 to one sector
constexpr size_t q6_bytes(size_t elements) { return elements / 1024 * 800; }
constexpr size_t kQ6Capacity = kQ6Header + q6_bytes(VkIgpuNvfp4::kMaxWeights)
                              + VkIgpuNvfp4::kMaxWidth * sizeof(float);
constexpr uint32_t kBf16Command = VkIgpuNvfp4::kMaxUnique;
constexpr uint32_t kPackCommand = kBf16Command + 1;
constexpr uint32_t kQ6Command = kPackCommand + 1;
constexpr uint32_t kRmsCommand = kQ6Command + 1;
constexpr uint32_t kQsaCommand = kRmsCommand + 1;
constexpr uint32_t kGdnCommand = kQsaCommand + 1;
constexpr uint32_t kQsaLayers = Shape::kNumQsaLayers;
constexpr uint32_t kDiscreteSets = 8;
constexpr size_t kKvBytes = size_t(kQsaLayers) * Shape::kIdxBudget * 4 * (256 + 4 * sizeof(uint16_t));

// std430 layouts shared with gdn_common.glsl. State and history are
// persistent per layer. The prepared window is shared by all layers.
constexpr size_t kHistoryBytes = size_t(Shape::kNumGdnLayers) * (Shape::kGdnConvKernel - 1)
                                * Shape::kGdnQkvDim * sizeof(float);
constexpr size_t kRecurrentBytes = size_t(Shape::kNumGdnLayers) * Shape::kGdnValDim
                                  * Shape::kGdnHeadDim * sizeof(uint16_t);
constexpr size_t kGdnBytes = kHistoryBytes + kRecurrentBytes + VkIgpuNvfp4::kMaxBatch
                             * (Shape::kGdnQkvDim + 2 * Shape::kGdnValHeads) * sizeof(float);
struct GdnInput {
    uint32_t layer, batch, flags;
    float eps;
    float conv[Shape::kGdnQkvDim * Shape::kGdnConvKernel];
    float dt_bias[Shape::kGdnValHeads], a_negexp[Shape::kGdnValHeads], gamma[Shape::kGdnHeadDim];
    float qkv[VkIgpuNvfp4::kMaxBatch * Shape::kGdnQkvDim];
    float z[VkIgpuNvfp4::kMaxBatch * Shape::kGdnValDim];
    float alpha[VkIgpuNvfp4::kMaxBatch * Shape::kGdnValHeads];
    float beta[VkIgpuNvfp4::kMaxBatch * Shape::kGdnValHeads];
};
static_assert(Shape::kNumGdnLayers == 30 && Shape::kGdnKeyHeads == 16 && Shape::kGdnValHeads == 32);
static_assert(offsetof(GdnInput, qkv) == 16 + (8192 * 4 + 192) * sizeof(float));
static_assert(sizeof(GdnInput) == 16 + (8192 * 4 + 192 + 16 * (8192 + 4096 + 64)) * sizeof(float));

// std430 input layouts in rmsnorm.comp and qsa_common.glsl.
struct RmsInput {
    float eps, pad[3];
    float gain[Shape::kHcStreamDim];
    float x[VkIgpuNvfp4::kMaxBatch * Shape::kHcStreamDim];
};
struct QsaInput {
    uint32_t layer_start, position;
    float eps;
    uint32_t reserved;
    float freq[Shape::kQsaRopeDim / 2];
    float q_gain[Shape::kQsaHeadDim], k_gain[Shape::kQsaHeadDim];
    float query_gate[VkIgpuNvfp4::kMaxBatch * Shape::kQsaQProjOut];
    float key[VkIgpuNvfp4::kMaxBatch * Shape::kQsaKvDim];
    float value[VkIgpuNvfp4::kMaxBatch * Shape::kQsaKvDim];
};
static_assert(offsetof(QsaInput, query_gate) == 16 + (32 + 2 * 256) * sizeof(float));
static_assert(sizeof(QsaInput) == 16 + (544 + 16 * (8192 + 2 * 512)) * sizeof(float));
static_assert(sizeof(RmsInput) <= sizeof(QsaInput));
static_assert(Shape::kQsaQHeads == 16 && Shape::kQsaKvHeads == 2 && Shape::kQsaHeadDim == 256);
static_assert(VkIgpuNvfp4::kMaxWidth == 2 * Shape::kQsaQDim && VkIgpuNvfp4::kMaxBatch == 16);
static_assert(sizeof(VkIgpuNvfp4::Route) == 64 && Shape::kTopK == 8 && Shape::kNumExperts == 256);
struct alignas(16) MetaPod {
    uint64_t expert_addrs[VkIgpuNvfp4::kMaxUnique];
    uint32_t uoff[VkIgpuNvfp4::kMaxUnique];
    uint32_t ucnt[VkIgpuNvfp4::kMaxUnique];
    uint32_t ptok[VkIgpuNvfp4::kMaxPairs];
    float pw[VkIgpuNvfp4::kMaxPairs];
    uint32_t num_unique;
    uint32_t batch;
    uint32_t pad0;
    uint32_t pad1;
};

}  // namespace

struct VkIgpuNvfp4::Impl {
    Context context{};
    void* lib{nullptr};
    VkInstance inst{nullptr};
    VkDevice dev{nullptr};
    VkQueue queue{nullptr};

    const uint8_t* host_base{nullptr};
    uint64_t host_bytes{0};
    GpuBuf arena{};
    uint64_t arena_bda{0};

    GpuBuf buf_x{};
    GpuBuf buf_inter{};
    GpuBuf buf_y{};
    GpuBuf buf_meta{};
    GpuBuf buf_matrix{};
    GpuBuf buf_q6{};
    bool q6_ready{false};
    GpuBuf buf_routes{}, buf_kv{}, buf_gdn{};
    uint32_t gdn_len[Shape::kNumGdnLayers]{};
    uint32_t qsa_len[kQsaLayers]{};
    double freq_theta{0};
    float freq[Shape::kQsaRopeDim / 2]{};
    uint32_t rows{0}, cols{0};

    VkDescriptorSetLayout dsl{0};
    VkPipelineLayout pl{0};
    VkPipeline pipe_gu{0}, pipe_da{0}, pipe_bf16{0}, pipe_router{0};
    VkPipeline pipe_pack{0}, pipe_q6{0};
    VkPipeline pipe_rms{0}, pipe_prep{0}, pipe_attention{0};
    VkPipeline pipe_gdn_prep{0}, pipe_gdn_recurrent{0}, pipe_gdn_output{0};
    VkDescriptorPool dpool{0};
    VkDescriptorSet dsets[kDiscreteSets]{};
    VkCommandPool cpool{0};
    VkCommandBuffer cmds[kGdnCommand + 1]{};
    VkFence fence{0};

    // Function pointers
    void (*vkDestroyInstance)(VkInstance, const void*){nullptr};
    void (*vkDestroyDevice)(VkDevice, const void*){nullptr};
    VkResult (*vkDeviceWaitIdle)(VkDevice){nullptr};
    void (*vkDestroyBuffer)(VkDevice, VkBuffer, const void*){nullptr};
    void (*vkFreeMemory)(VkDevice, VkDeviceMemory, const void*){nullptr};
    void (*vkUnmapMemory)(VkDevice, VkDeviceMemory){nullptr};
    void (*vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*){nullptr};
    void (*vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*){nullptr};
    void (*vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*){nullptr};
    void (*vkDestroyPipeline)(VkDevice, VkPipeline, const void*){nullptr};
    void (*vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*){nullptr};
    void (*vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*){nullptr};
    void (*vkDestroyFence)(VkDevice, VkFence, const void*){nullptr};
    VkResult (*vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence){nullptr};
    VkResult (*vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t){nullptr};
    VkResult (*vkResetFences)(VkDevice, uint32_t, const VkFence*){nullptr};

    bool submit_and_wait(uint32_t index) {
        return submit(cmds[index]) && vkWaitForFences(dev, 1, &fence, 1, ~0ull) == 0;
    }

    bool submit(VkCommandBuffer cmd) {
        VkSubmitInfo si{4, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
        return vkResetFences(dev, 1, &fence) == 0 && vkQueueSubmit(queue, 1, &si, fence) == 0;
    }
};

bool VkIgpuNvfp4::init(void* host_arena_base, uint64_t host_arena_bytes, std::string& info, Device device) {
    const bool discrete = device == Device::Discrete;
    release();
    info.clear();
    if (!host_arena_base || host_arena_bytes < Shape::kExpertSlotBytes) {
        info = "no host expert arena";
        return false;
    }

    void* lib = extensa::compat::dl_open(extensa::compat::kVulkanLibName);
    if (!lib) {
        info = std::string(extensa::compat::kVulkanLibName) + " not available";
        return false;
    }

    auto vkCreateInstance = reinterpret_cast<VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*)>(
        extensa::compat::dl_sym(lib, "vkCreateInstance"));
    auto vkDestroyInstance =
        reinterpret_cast<void (*)(VkInstance, const void*)>(extensa::compat::dl_sym(lib, "vkDestroyInstance"));
    auto vkEnumeratePhysicalDevices = reinterpret_cast<VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*)>(
        extensa::compat::dl_sym(lib, "vkEnumeratePhysicalDevices"));
    auto vkGetPhysicalDeviceFeatures2 = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*)>(
        extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceFeatures2"));
    auto vkGetPhysicalDeviceProperties2 = reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*)>(
        extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceProperties2"));
    auto vkGetPhysicalDeviceMemoryProperties =
        reinterpret_cast<void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*)>(
            extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceMemoryProperties"));
    auto vkGetPhysicalDeviceQueueFamilyProperties =
        reinterpret_cast<void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*)>(
            extensa::compat::dl_sym(lib, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto vkEnumerateDeviceExtensionProperties =
        reinterpret_cast<VkResult (*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*)>(
            extensa::compat::dl_sym(lib, "vkEnumerateDeviceExtensionProperties"));
    auto vkCreateDevice =
        reinterpret_cast<VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)>(
            extensa::compat::dl_sym(lib, "vkCreateDevice"));
    auto vkGetDeviceProcAddr =
        reinterpret_cast<void* (*)(VkDevice, const char*)>(extensa::compat::dl_sym(lib, "vkGetDeviceProcAddr"));

    if (!vkCreateInstance || !vkDestroyInstance || !vkEnumeratePhysicalDevices || !vkGetPhysicalDeviceFeatures2 ||
        !vkGetPhysicalDeviceProperties2 || !vkGetPhysicalDeviceMemoryProperties ||
        !vkGetPhysicalDeviceQueueFamilyProperties || !vkEnumerateDeviceExtensionProperties ||
        !vkCreateDevice || !vkGetDeviceProcAddr) {
        extensa::compat::dl_close(lib);
        info = "Vulkan 1.3 symbols missing";
        return false;
    }

    VkApplicationInfo app{0, nullptr, "extensa", 1, "extensa", 1, (1u << 22) | (3u << 12)};
    VkInstanceCreateInfo ici{1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance inst = nullptr;
    if (vkCreateInstance(&ici, nullptr, &inst) != 0 || !inst) {
        extensa::compat::dl_close(lib);
        info = "vkCreateInstance failed";
        return false;
    }

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(inst, &ndev, nullptr);
    std::vector<VkPhysicalDevice> pdevs(ndev);
    if (ndev > 0) vkEnumeratePhysicalDevices(inst, &ndev, pdevs.data());

    VkPhysicalDevice gpu = nullptr;
    uint32_t comp_qf = 0;
    uint32_t n_queues = 1;
    uint64_t min_host_align = 4096;
    uint64_t max_alloc_bytes = 0;
    bool use_req_sg32 = false;
    bool use_compat = false;
    std::string dev_name;

    for (VkPhysicalDevice pd : pdevs) {
        VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl{1000225000, nullptr, 0, 0, 0, 0};
        VkPhysicalDeviceSubgroupProperties sg_props{1000094000, &sg_ctrl, 0, 0, 0, 0};
        VkPhysicalDeviceMaintenance3Properties m3{1000168000, &sg_props, 0, 0};
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = 1000059001;
        p2.pNext = &m3;
        vkGetPhysicalDeviceProperties2(pd, &p2);
        // The embedded shaders are SPIR-V 1.6 (Vulkan 1.3).
        if (p2.deviceType != (discrete ? 2u : 1u) || p2.apiVersion < app.apiVersion) continue;
        constexpr VkFlags kRequiredOps = 0x4u | 0x10u;  // arithmetic, shuffle
        if (!(sg_props.supportedStages & 0x20u) ||
            (sg_props.supportedOperations & kRequiredOps) != kRequiredOps) continue;

        VkPhysicalDeviceSubgroupSizeControlFeatures sg{1000225002, nullptr, 0, 0};
        VkPhysicalDeviceBufferDeviceAddressFeatures addr{1000257000, &sg, 0, 0, 0};
        VkPhysicalDeviceShaderFloat16Int8Features fp16{1000082000, &addr, 0, 0};
        VkPhysicalDeviceFeatures2 supported{1000059000, &fp16, {}};
        vkGetPhysicalDeviceFeatures2(pd, &supported);
        if (!supported.features.shaderInt64 || !supported.features.shaderInt16 ||
            !addr.bufferDeviceAddress) continue;
        const bool can_req_sg32 = sg.subgroupSizeControl && sg_ctrl.minSubgroupSize <= 32u &&
                                  sg_ctrl.maxSubgroupSize >= 32u &&
                                  (sg_ctrl.requiredSubgroupSizeStages & 0x20u) != 0u;
        const bool native = fp16.shaderFloat16 && (can_req_sg32 || sg_props.subgroupSize == 32u);
        // AMD cards before RDNA only have 64-lane subgroups and no 16-bit float arithmetic.
        // The compat shaders treat each half of a subgroup as one 32-lane group and compute
        // in 32-bit floats: slower, same results.
        const bool compat = !native && discrete && sg_props.subgroupSize == 64u;
        if (!native && !compat) continue;

        if (!discrete) {
            uint32_t n_ext = 0;
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, nullptr);
            std::vector<VkExtensionProperties> exts(n_ext);
            if (n_ext > 0) vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, exts.data());
            if (std::none_of(exts.begin(), exts.end(), [](const auto& e) {
                return std::strcmp(e.extensionName, "VK_EXT_external_memory_host") == 0;
            })) continue;
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT emh{1000178002, nullptr, 4096};
            p2.pNext = &emh;
            vkGetPhysicalDeviceProperties2(pd, &p2);
            min_host_align = std::max<uint64_t>(4096, emh.minImportedHostPointerAlignment);
        }

        uint32_t n_qf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(n_qf);
        if (n_qf > 0) vkGetPhysicalDeviceQueueFamilyProperties(pd, &n_qf, qfs.data());
        int32_t found_qf = -1;
        for (uint32_t q = 0; q < n_qf; ++q) {
            if (qfs[q].queueFlags & 0x2u) {  // VK_QUEUE_COMPUTE_BIT
                found_qf = static_cast<int32_t>(q);
                break;
            }
        }
        // Prefer a queue without graphics, so that long work does not hold up
        // the desktop.
        for (uint32_t q = 0; discrete && q < n_qf; ++q) {
            if ((qfs[q].queueFlags & 0x3u) == 0x2u) {
                found_qf = static_cast<int32_t>(q);
                break;
            }
        }
        if (found_qf < 0) continue;

        gpu = pd;
        comp_qf = static_cast<uint32_t>(found_qf);
        n_queues = discrete && qfs[comp_qf].queueCount > 1 ? 2 : 1;
        max_alloc_bytes = m3.maxMemoryAllocationSize;
        use_req_sg32 = native && can_req_sg32;
        use_compat = compat;
        dev_name = p2.deviceName;
        break;
    }

    if (!gpu) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = discrete ? "no discrete Vulkan 1.3 GPU with INT16/64, BDA and either FP16 with subgroupSize=32 or subgroupSize=64"
                        : "no compatible Vulkan 1.3 iGPU with external host memory and subgroupSize=32";
        return false;
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(host_arena_base);
    if (!discrete && ((base_addr % min_host_align) != 0 || (host_arena_bytes % min_host_align) != 0)) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = "host arena alignment mismatch for iGPU import";
        return false;
    }
    const uint64_t arena_bytes = discrete ? std::min<uint64_t>(host_arena_bytes, kMaxUnique * Shape::kExpertSlotBytes)
                                          : host_arena_bytes;
    if (max_alloc_bytes > 0 && arena_bytes > max_alloc_bytes) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = "expert buffer exceeds GPU maxMemoryAllocationSize";
        return false;
    }

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem_props);

    const float prio[]{1.0f, 0.0f};
    VkDeviceQueueCreateInfo qci{2, nullptr, 0, comp_qf, n_queues, prio};
    VkPhysicalDeviceFeatures feats{};
    feats.shaderInt64 = feats.shaderInt16 = 1;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline{1000207000, nullptr, 1};  // required since Vulkan 1.2
    VkPhysicalDeviceSubgroupSizeControlFeatures sg_feat{1000225002, &timeline, 1, 0};
    VkPhysicalDeviceBufferDeviceAddressFeatures addr{1000257000, use_req_sg32 ? static_cast<void*>(&sg_feat) : &timeline, 1, 0, 0};
    VkPhysicalDeviceShaderFloat16Int8Features fp16{1000082000, &addr, use_compat ? 0u : 1u, 0};
    const char* host_ext = "VK_EXT_external_memory_host";
    VkDeviceCreateInfo dci{3, &fp16, 0, 1, &qci, 0, nullptr, discrete ? 0u : 1u, discrete ? nullptr : &host_ext, &feats};
    VkDevice dev = nullptr;
    if (vkCreateDevice(gpu, &dci, nullptr, &dev) != 0 || !dev) {
        vkDestroyInstance(inst, nullptr);
        extensa::compat::dl_close(lib);
        info = "vkCreateDevice failed on " + dev_name;
        return false;
    }

    impl_ = new Impl();
    impl_->lib = lib;
    impl_->inst = inst;
    impl_->dev = dev;
    impl_->host_base = static_cast<const uint8_t*>(host_arena_base);
    impl_->host_bytes = host_arena_bytes;
    impl_->vkDestroyInstance = vkDestroyInstance;

    auto fn = [&](const char* name) { return vkGetDeviceProcAddr(dev, name); };
    impl_->vkDestroyDevice = reinterpret_cast<void (*)(VkDevice, const void*)>(fn("vkDestroyDevice"));
    impl_->vkDeviceWaitIdle = reinterpret_cast<VkResult (*)(VkDevice)>(fn("vkDeviceWaitIdle"));
    impl_->vkDestroyBuffer = reinterpret_cast<void (*)(VkDevice, VkBuffer, const void*)>(fn("vkDestroyBuffer"));
    impl_->vkFreeMemory = reinterpret_cast<void (*)(VkDevice, VkDeviceMemory, const void*)>(fn("vkFreeMemory"));
    impl_->vkUnmapMemory = reinterpret_cast<void (*)(VkDevice, VkDeviceMemory)>(fn("vkUnmapMemory"));
    impl_->vkDestroyDescriptorSetLayout =
        reinterpret_cast<void (*)(VkDevice, VkDescriptorSetLayout, const void*)>(fn("vkDestroyDescriptorSetLayout"));
    impl_->vkDestroyPipelineLayout =
        reinterpret_cast<void (*)(VkDevice, VkPipelineLayout, const void*)>(fn("vkDestroyPipelineLayout"));
    impl_->vkDestroyShaderModule =
        reinterpret_cast<void (*)(VkDevice, VkShaderModule, const void*)>(fn("vkDestroyShaderModule"));
    impl_->vkDestroyPipeline = reinterpret_cast<void (*)(VkDevice, VkPipeline, const void*)>(fn("vkDestroyPipeline"));
    impl_->vkDestroyDescriptorPool =
        reinterpret_cast<void (*)(VkDevice, VkDescriptorPool, const void*)>(fn("vkDestroyDescriptorPool"));
    impl_->vkDestroyCommandPool =
        reinterpret_cast<void (*)(VkDevice, VkCommandPool, const void*)>(fn("vkDestroyCommandPool"));
    impl_->vkDestroyFence = reinterpret_cast<void (*)(VkDevice, VkFence, const void*)>(fn("vkDestroyFence"));
    impl_->vkQueueSubmit =
        reinterpret_cast<VkResult (*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence)>(fn("vkQueueSubmit"));
    impl_->vkWaitForFences =
        reinterpret_cast<VkResult (*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t)>(fn("vkWaitForFences"));
    impl_->vkResetFences =
        reinterpret_cast<VkResult (*)(VkDevice, uint32_t, const VkFence*)>(fn("vkResetFences"));

    auto vkGetDeviceQueue =
        reinterpret_cast<void (*)(VkDevice, uint32_t, uint32_t, VkQueue*)>(fn("vkGetDeviceQueue"));
    auto vkCreateBuffer =
        reinterpret_cast<VkResult (*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*)>(fn("vkCreateBuffer"));
    auto vkGetBufferMemoryRequirements =
        reinterpret_cast<void (*)(VkDevice, VkBuffer, VkMemoryRequirements*)>(fn("vkGetBufferMemoryRequirements"));
    auto vkAllocateMemory =
        reinterpret_cast<VkResult (*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*)>(
            fn("vkAllocateMemory"));
    auto vkBindBufferMemory =
        reinterpret_cast<VkResult (*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize)>(fn("vkBindBufferMemory"));
    auto vkMapMemory =
        reinterpret_cast<VkResult (*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**)>(
            fn("vkMapMemory"));
    auto vkGetBufferDeviceAddress =
        reinterpret_cast<uint64_t (*)(VkDevice, const VkBufferDeviceAddressInfo*)>(fn("vkGetBufferDeviceAddress"));
    auto vkGetMemoryHostPointerPropertiesEXT =
        reinterpret_cast<VkResult (*)(VkDevice, VkFlags, const void*, VkMemoryHostPointerPropertiesEXT*)>(
            fn("vkGetMemoryHostPointerPropertiesEXT"));
    auto vkCreateDescriptorSetLayout =
        reinterpret_cast<VkResult (*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*,
                                      VkDescriptorSetLayout*)>(fn("vkCreateDescriptorSetLayout"));
    auto vkCreatePipelineLayout =
        reinterpret_cast<VkResult (*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*)>(
            fn("vkCreatePipelineLayout"));
    auto vkCreateShaderModule =
        reinterpret_cast<VkResult (*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*)>(
            fn("vkCreateShaderModule"));
    auto vkCreateComputePipelines =
        reinterpret_cast<VkResult (*)(VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo*, const void*,
                                      VkPipeline*)>(fn("vkCreateComputePipelines"));
    auto vkCreateDescriptorPool =
        reinterpret_cast<VkResult (*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*)>(
            fn("vkCreateDescriptorPool"));
    auto vkAllocateDescriptorSets =
        reinterpret_cast<VkResult (*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*)>(
            fn("vkAllocateDescriptorSets"));
    auto vkUpdateDescriptorSets =
        reinterpret_cast<void (*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*)>(
            fn("vkUpdateDescriptorSets"));
    auto vkCreateCommandPool =
        reinterpret_cast<VkResult (*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*)>(
            fn("vkCreateCommandPool"));
    auto vkAllocateCommandBuffers =
        reinterpret_cast<VkResult (*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*)>(
            fn("vkAllocateCommandBuffers"));
    auto vkBeginCommandBuffer =
        reinterpret_cast<VkResult (*)(VkCommandBuffer, const VkCommandBufferBeginInfo*)>(fn("vkBeginCommandBuffer"));
    auto vkEndCommandBuffer = reinterpret_cast<VkResult (*)(VkCommandBuffer)>(fn("vkEndCommandBuffer"));
    auto vkCmdBindPipeline =
        reinterpret_cast<void (*)(VkCommandBuffer, uint32_t, VkPipeline)>(fn("vkCmdBindPipeline"));
    auto vkCmdBindDescriptorSets =
        reinterpret_cast<void (*)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t,
                                  const VkDescriptorSet*, uint32_t, const uint32_t*)>(fn("vkCmdBindDescriptorSets"));
    auto vkCmdDispatch =
        reinterpret_cast<void (*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t)>(fn("vkCmdDispatch"));
    auto vkCmdDispatchIndirect =
        reinterpret_cast<void (*)(VkCommandBuffer, VkBuffer, VkDeviceSize)>(fn("vkCmdDispatchIndirect"));
    auto vkCmdPipelineBarrier =
        reinterpret_cast<void (*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*,
                                  uint32_t, const void*, uint32_t, const void*)>(fn("vkCmdPipelineBarrier"));
    auto vkCreateFence =
        reinterpret_cast<VkResult (*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*)>(fn("vkCreateFence"));

    vkGetDeviceQueue(dev, comp_qf, 0, &impl_->queue);

    // 1. Import host pages on integrated GPUs or reserve mapped VRAM on discrete GPUs.
    constexpr VkFlags kHostAllocBit = 0x00000080u;
    VkExternalMemoryBufferCreateInfo ext_bci{1000072000, nullptr, kHostAllocBit};
    impl_->arena.bytes = arena_bytes;
    VkBufferCreateInfo arena_bci{12, discrete ? nullptr : &ext_bci, 0, arena_bytes, 0x20u | 0x20000u, 0, 0, nullptr};
    if (vkCreateBuffer(dev, &arena_bci, nullptr, &impl_->arena.buf) != 0) {
        release();
        info = "vkCreateBuffer(host arena) failed";
        return false;
    }
    VkMemoryRequirements areq{};
    vkGetBufferMemoryRequirements(dev, impl_->arena.buf, &areq);
    uint32_t valid_bits = areq.memoryTypeBits;
    if (!discrete) {
        VkMemoryHostPointerPropertiesEXT hprops{1000178001, nullptr, 0};
        if (areq.size > host_arena_bytes || !vkGetMemoryHostPointerPropertiesEXT ||
            vkGetMemoryHostPointerPropertiesEXT(dev, kHostAllocBit, host_arena_base, &hprops) != 0) {
            release();
            info = "host arena cannot be imported";
            return false;
        }
        valid_bits &= hprops.memoryTypeBits;
    }
    uint32_t arena_mt = UINT32_MAX;
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if (!(valid_bits & (1u << i))) continue;
        const VkFlags flags = mem_props.memoryTypes[i].propertyFlags;
        if (discrete && (flags & 0x7u) != 0x7u) continue;  // local, visible, coherent
        arena_mt = i;
        if (discrete || (flags & 0x8u)) break;
    }
    if (arena_mt == UINT32_MAX) {
        release();
        info = discrete ? "no host-visible coherent VRAM for expert uploads" : "no compatible host memory type";
        return false;
    }
    VkImportMemoryHostPointerInfoEXT imp_info{1000178000, nullptr, kHostAllocBit, host_arena_base};
    VkMemoryAllocateFlagsInfo afi{1000060000, discrete ? nullptr : &imp_info, 0x2u, 0};
    VkMemoryAllocateInfo amai{5, &afi, discrete ? areq.size : host_arena_bytes, arena_mt};
    if (vkAllocateMemory(dev, &amai, nullptr, &impl_->arena.mem) != 0 ||
        vkBindBufferMemory(dev, impl_->arena.buf, impl_->arena.mem, 0) != 0 ||
        (discrete && vkMapMemory(dev, impl_->arena.mem, 0, arena_bytes, 0, &impl_->arena.mapped) != 0)) {
        release();
        info = "failed to allocate expert buffer on " + dev_name;
        return false;
    }
    VkBufferDeviceAddressInfo bdai{1000244001, nullptr, impl_->arena.buf};
    impl_->arena_bda = vkGetBufferDeviceAddress(dev, &bdai);
    if (!impl_->arena_bda) {
        release();
        info = "expert buffer has no device address";
        return false;
    }

    // 2. Allocate small coherent I/O buffers + pure DEVICE_LOCAL intermediate buffer (~256 KiB)
    auto find_coherent_mt = [&](uint32_t bits) -> uint32_t {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & 0x6u) == 0x6u)) return i;
        }
        return UINT32_MAX;
    };
    auto find_dev_mt = [&](uint32_t bits) -> uint32_t {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & 0x3u) == 0x1u)) return i;
        }
        return find_coherent_mt(bits);
    };
    auto make_buf = [&](GpuBuf& out, size_t sz, bool dev_only, VkFlags usage = 0u,
                        bool mapped_vram = false) -> bool {
        out.bytes = sz;
        VkBufferCreateInfo bci{12, nullptr, 0, sz, 0x20u | usage, 0, 0, nullptr};
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != 0) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        VkMemoryAllocateInfo mai{5, nullptr, mr.size, dev_only ? find_dev_mt(mr.memoryTypeBits) : find_coherent_mt(mr.memoryTypeBits)};
        if (mapped_vram) {
            if (!(mr.memoryTypeBits & (1u << arena_mt))) return false;
            mai.memoryTypeIndex = arena_mt;
        }
        if (mai.memoryTypeIndex == UINT32_MAX) return false;
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != 0) return false;
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0) != 0) return false;
        if (!dev_only) {
            if (vkMapMemory(dev, out.mem, 0, sz, 0, &out.mapped) != 0) return false;
            if (!mapped_vram) std::memset(out.mapped, 0, sz);
        }
        return true;
    };

    const size_t io_bytes = kMaxBatch * (discrete ? kMaxWidth : Shape::kHiddenSize) * sizeof(float);
    constexpr VkFlags kIndirectBuffer = 0x100u, kTransferSource = 0x1u;
    const size_t input_bytes = discrete ? std::max(sizeof(GdnInput), sizeof(QsaInput)) : io_bytes;
    if (!make_buf(impl_->buf_x, input_bytes, false) ||
        !make_buf(impl_->buf_inter, kMaxPairs * Shape::kMoeInter * sizeof(float), true) ||
        !make_buf(impl_->buf_y, io_bytes, false) ||
        !make_buf(impl_->buf_meta, sizeof(MetaPod), false, discrete ? kIndirectBuffer : 0u) ||
        (discrete && (!make_buf(impl_->buf_matrix, sizeof(uint32_t) + kMaxWeights * sizeof(uint16_t), false, 0, true) ||
                      !make_buf(impl_->buf_q6, kQ6Capacity, false, kTransferSource, true) ||
                      !make_buf(impl_->buf_kv, kKvBytes, true) ||
                      !make_buf(impl_->buf_gdn, kGdnBytes, true) ||
                      !make_buf(impl_->buf_routes, kMaxBatch * sizeof(Route), false)))) {
        release();
        info = "failed to allocate Vulkan scratch buffers";
        return false;
    }

    // 3. Pipelines & descriptors
    VkDescriptorSetLayoutBinding binds[3] = {
        {0, 7, 1, 0x20, nullptr},
        {1, 7, 1, 0x20, nullptr},
        {2, 7, 1, 0x20, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{32, nullptr, 0, 3, binds};
    VkPipelineLayoutCreateInfo plci{30, nullptr, 0, 1, &impl_->dsl, 0, nullptr};
    if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &impl_->dsl) != 0 ||
        vkCreatePipelineLayout(dev, &plci, nullptr, &impl_->pl) != 0) {
        release();
        info = "failed to create Vulkan pipeline layout";
        return false;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg32{1000225001, nullptr, 32u};
    const void* stage_pnext = use_req_sg32 ? static_cast<const void*>(&req_sg32) : nullptr;
#define VK_SPV(pipe, name) \
    (use_compat ? make_pipeline(pipe, vk_spv_compat::name) : make_pipeline(pipe, vk_spv::name))
    auto make_pipeline = [&](VkPipeline& pipeline, const auto& spv) {
        VkShaderModuleCreateInfo sm_ci{16, nullptr, 0, sizeof(spv), spv};
        VkShaderModule shader{};
        if (vkCreateShaderModule(dev, &sm_ci, nullptr, &shader) != 0) return false;
        VkComputePipelineCreateInfo ci{29, nullptr, 0, {18, stage_pnext, 0, 0x20, shader, "main", nullptr},
                                       impl_->pl, 0, -1};
        const auto result = vkCreateComputePipelines(dev, 0, 1, &ci, nullptr, &pipeline);
        impl_->vkDestroyShaderModule(dev, shader, nullptr);
        return result == 0;
    };
    if (!VK_SPV(impl_->pipe_gu, kSpvNvfp4GateUp) ||
        !VK_SPV(impl_->pipe_da, kSpvNvfp4DownAccum) ||
        (discrete && (!VK_SPV(impl_->pipe_bf16, kSpvGemvBf16) ||
                      !VK_SPV(impl_->pipe_pack, kSpvPackQ6) ||
                      !VK_SPV(impl_->pipe_q6, kSpvGemvQ6) ||
                      !VK_SPV(impl_->pipe_rms, kSpvRmsNorm) ||
                      !VK_SPV(impl_->pipe_prep, kSpvQsaPrep) ||
                      !VK_SPV(impl_->pipe_attention, kSpvQsaDecode) ||
                      !VK_SPV(impl_->pipe_gdn_prep, kSpvGdnPrep) ||
                      !VK_SPV(impl_->pipe_gdn_recurrent, kSpvGdnRecurrent) ||
                      !VK_SPV(impl_->pipe_gdn_output, kSpvGdnOutput) ||
                      !VK_SPV(impl_->pipe_router, kSpvRouterTop8)))) {
        release();
        info = "failed to create Vulkan compute pipelines on " + dev_name;
        return false;
    }
#undef VK_SPV

    const uint32_t sets = discrete ? kDiscreteSets : 2u;
    VkDescriptorPoolSize dps{7, 3 * sets};
    VkDescriptorPoolCreateInfo dpci{33, nullptr, 0, sets, 1, &dps};
    VkDescriptorSetLayout dsls[kDiscreteSets];
    std::fill_n(dsls, sets, impl_->dsl);
    VkDescriptorSetAllocateInfo dsai{34, nullptr, 0, sets, dsls};
    if (vkCreateDescriptorPool(dev, &dpci, nullptr, &impl_->dpool) != 0) {
        release();
        info = "failed to create descriptor pool";
        return false;
    }
    dsai.descriptorPool = impl_->dpool;
    if (vkAllocateDescriptorSets(dev, &dsai, impl_->dsets) != 0) {
        release();
        info = "failed to allocate descriptor sets";
        return false;
    }
    auto write_ds = [&](VkDescriptorSet ds, VkBuffer b0, VkBuffer b1, VkBuffer b2) {
        VkDescriptorBufferInfo bi[3] = {{b0, 0, ~0ull}, {b1, 0, ~0ull}, {b2, 0, ~0ull}};
        VkWriteDescriptorSet w[3] = {
            {35, nullptr, ds, 0, 0, 1, 7, nullptr, &bi[0], nullptr},
            {35, nullptr, ds, 1, 0, 1, 7, nullptr, &bi[1], nullptr},
            {35, nullptr, ds, 2, 0, 1, 7, nullptr, &bi[2], nullptr},
        };
        vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);
    };
    write_ds(impl_->dsets[0], impl_->buf_x.buf, impl_->buf_inter.buf, impl_->buf_meta.buf);
    write_ds(impl_->dsets[1], impl_->buf_inter.buf, impl_->buf_y.buf, impl_->buf_meta.buf);

    if (discrete) {
        write_ds(impl_->dsets[2], impl_->buf_x.buf, impl_->buf_y.buf, impl_->buf_matrix.buf);
        write_ds(impl_->dsets[3], impl_->buf_y.buf, impl_->buf_routes.buf, impl_->buf_meta.buf);
        write_ds(impl_->dsets[4], impl_->buf_matrix.buf, impl_->buf_q6.buf, impl_->buf_meta.buf);
        write_ds(impl_->dsets[5], impl_->buf_x.buf, impl_->buf_y.buf, impl_->buf_q6.buf);
        write_ds(impl_->dsets[6], impl_->buf_x.buf, impl_->buf_y.buf, impl_->buf_kv.buf);
        write_ds(impl_->dsets[7], impl_->buf_x.buf, impl_->buf_y.buf, impl_->buf_gdn.buf);
    }

    // 4. Record once. The dense path reads dispatch dimensions from the same
    // scratch memory that holds expert metadata during an MoE submission.
    VkCommandPoolCreateInfo cpool_ci{39, nullptr, 0, comp_qf};
    if (vkCreateCommandPool(dev, &cpool_ci, nullptr, &impl_->cpool) != 0) {
        release();
        info = "failed to create command pool";
        return false;
    }
    const uint32_t cmd_count = discrete ? kGdnCommand + 1 : kMaxUnique;
    VkCommandBufferAllocateInfo cbai{40, nullptr, impl_->cpool, 0, cmd_count};
    if (vkAllocateCommandBuffers(dev, &cbai, impl_->cmds) != 0) {
        release();
        info = "failed to allocate command buffers";
        return false;
    }
    for (uint32_t i = 0; i < cmd_count; ++i) {
        VkCommandBuffer cmd = impl_->cmds[i];
        VkCommandBufferBeginInfo cbbi{42, nullptr, 0, nullptr};
        if (vkBeginCommandBuffer(cmd, &cbbi) != 0) {
            release();
            info = "vkBeginCommandBuffer failed";
            return false;
        }
        auto bind = [&](VkPipeline pipeline, uint32_t set) {
            vkCmdBindPipeline(cmd, 1, pipeline);
            vkCmdBindDescriptorSets(cmd, 1, impl_->pl, 0, 1, &impl_->dsets[set], 0, nullptr);
        };
        if (i < kMaxUnique) {
            bind(impl_->pipe_gu, 0);
            vkCmdDispatch(cmd, 128u, i + 1, 1u);
        } else if (i == kGdnCommand) {
            bind(impl_->pipe_gdn_prep, 7);
            vkCmdDispatch(cmd, Shape::kGdnQkvDim / Shape::kGdnHeadDim, 1, 1);
        } else {
            if (i == kPackCommand) bind(impl_->pipe_pack, 4);
            else if (i == kQ6Command) bind(impl_->pipe_q6, 5);
            else if (i == kRmsCommand) bind(impl_->pipe_rms, 6);
            else if (i == kQsaCommand) bind(impl_->pipe_prep, 6);
            else bind(impl_->pipe_bf16, 2);
            vkCmdDispatchIndirect(cmd, impl_->buf_meta.buf, 0);
        }
        // Also makes packed weights visible to subsequent submissions on this queue.
        VkMemoryBarrier mb{46, nullptr, 0x40u, 0x20u};  // SHADER_WRITE -> SHADER_READ
        vkCmdPipelineBarrier(cmd, 0x800u, 0x800u, 0, 1, &mb, 0, nullptr, 0, nullptr);
        if (i < kMaxUnique) {
            bind(impl_->pipe_da, 1);
            vkCmdDispatch(cmd, 512u, 1u, 1u);
        } else if (i == kGdnCommand) {
            bind(impl_->pipe_gdn_recurrent, 7);
            vkCmdDispatch(cmd, Shape::kGdnValDim, 1, 1);
            // The final shader normalizes the recurrent output in place.
            VkMemoryBarrier gdn_barrier{46, nullptr, 0x40u, 0x60u};
            vkCmdPipelineBarrier(cmd, 0x800u, 0x800u, 0, 1, &gdn_barrier, 0, nullptr, 0, nullptr);
            bind(impl_->pipe_gdn_output, 7);
            vkCmdDispatchIndirect(cmd, impl_->buf_meta.buf, 0);
        } else if (i == kBf16Command || i == kQ6Command || i == kQsaCommand) {
            if (i == kQsaCommand) bind(impl_->pipe_attention, 6);
            else bind(impl_->pipe_router, 3);
            vkCmdDispatchIndirect(cmd, impl_->buf_meta.buf, 3 * sizeof(uint32_t));
        }
        VkMemoryBarrier mb_host{46, nullptr, 0x40u, 0x2000u};  // SHADER_WRITE -> HOST_READ
        vkCmdPipelineBarrier(cmd, 0x800u, 0x4000u, 0, 1, &mb_host, 0, nullptr, 0, nullptr);
        if (vkEndCommandBuffer(cmd) != 0) {
            release();
            info = "vkEndCommandBuffer failed";
            return false;
        }
    }

    VkFenceCreateInfo fci{8, nullptr, 0};
    if (vkCreateFence(dev, &fci, nullptr, &impl_->fence) != 0) {
        release();
        info = "failed to create fence";
        return false;
    }

    VkQueue second = nullptr;
    if (n_queues > 1) vkGetDeviceQueue(dev, comp_qf, 1, &second);
    impl_->context = {dev, impl_->queue, second, comp_qf, use_req_sg32, vkGetDeviceProcAddr, mem_props, impl_->buf_q6.buf};
    impl_->context.compat_shaders = use_compat;
    device_name_ = dev_name;
    ready_ = true;
    in_flight_ = false;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s (%s %.2f MiB, mt=%u, sg=%s)",
                  device_name_.c_str(), discrete ? "expert VRAM" : "zero-copy",
                  static_cast<double>(arena_bytes) / (1024.0 * 1024.0), arena_mt,
                  use_compat ? "64compat" : use_req_sg32 ? "32req" : "32def");
    info = buf;
    return true;
}

const vk::Context* VkIgpuNvfp4::context() const {
    return ready_ ? &impl_->context : nullptr;
}

void VkIgpuNvfp4::release() {
    ready_ = false;
    in_flight_ = false;
    device_name_.clear();
    if (!impl_) return;
    if (impl_->dev) {
        if (impl_->vkDeviceWaitIdle) impl_->vkDeviceWaitIdle(impl_->dev);
        auto free_buf = [&](GpuBuf& b) {
            if (b.mapped && impl_->vkUnmapMemory) impl_->vkUnmapMemory(impl_->dev, b.mem);
            if (b.buf && impl_->vkDestroyBuffer) impl_->vkDestroyBuffer(impl_->dev, b.buf, nullptr);
            if (b.mem && impl_->vkFreeMemory) impl_->vkFreeMemory(impl_->dev, b.mem, nullptr);
            b = {};
        };
        if (impl_->fence && impl_->vkDestroyFence) impl_->vkDestroyFence(impl_->dev, impl_->fence, nullptr);
        if (impl_->cpool && impl_->vkDestroyCommandPool) impl_->vkDestroyCommandPool(impl_->dev, impl_->cpool, nullptr);
        if (impl_->dpool && impl_->vkDestroyDescriptorPool) impl_->vkDestroyDescriptorPool(impl_->dev, impl_->dpool, nullptr);
        for (auto pipe : {impl_->pipe_gu, impl_->pipe_da, impl_->pipe_bf16, impl_->pipe_router,
                          impl_->pipe_pack, impl_->pipe_q6, impl_->pipe_rms, impl_->pipe_prep, impl_->pipe_attention,
                          impl_->pipe_gdn_prep, impl_->pipe_gdn_recurrent, impl_->pipe_gdn_output}) {
            if (pipe && impl_->vkDestroyPipeline) impl_->vkDestroyPipeline(impl_->dev, pipe, nullptr);
        }
        if (impl_->pl && impl_->vkDestroyPipelineLayout) impl_->vkDestroyPipelineLayout(impl_->dev, impl_->pl, nullptr);
        if (impl_->dsl && impl_->vkDestroyDescriptorSetLayout) impl_->vkDestroyDescriptorSetLayout(impl_->dev, impl_->dsl, nullptr);
        free_buf(impl_->buf_x);
        free_buf(impl_->buf_inter);
        free_buf(impl_->buf_y);
        free_buf(impl_->buf_meta);
        free_buf(impl_->buf_matrix);
        free_buf(impl_->buf_q6);
        free_buf(impl_->buf_routes);
        free_buf(impl_->buf_kv);
        free_buf(impl_->buf_gdn);
        free_buf(impl_->arena);
        if (impl_->vkDestroyDevice) impl_->vkDestroyDevice(impl_->dev, nullptr);
    }
    if (impl_->inst && impl_->vkDestroyInstance) impl_->vkDestroyInstance(impl_->inst, nullptr);
    if (impl_->lib) extensa::compat::dl_close(impl_->lib);
    delete impl_;
    impl_ = nullptr;
}

bool VkIgpuNvfp4::upload_bf16(std::span<const uint16_t> weights, uint32_t rows, uint32_t cols) {
    if (!ready_ || in_flight_ || !impl_->buf_matrix.mapped || !rows || !cols || (cols & 1u) ||
        rows > kMaxWidth || cols > kMaxPackedColumns || weights.size() != size_t(rows) * cols ||
        weights.size() > kMaxWeights) return false;
    auto* matrix = static_cast<uint32_t*>(impl_->buf_matrix.mapped);
    matrix[0] = cols / 2;
    std::memcpy(matrix + 1, weights.data(), weights.size_bytes());
    impl_->rows = rows;
    impl_->cols = cols;
    impl_->q6_ready = false;
    return true;
}

bool VkIgpuNvfp4::project_bf16(std::span<const float> x, uint32_t batch, std::span<float> output,
                               std::span<Route> routes) {
    return project(x, batch, output, routes, false);
}

bool VkIgpuNvfp4::quantize_q6() {
    if (!ready_ || in_flight_ || !impl_->rows || impl_->rows > q6_tile_rows(impl_->cols)) return false;
    if (impl_->q6_ready) return true;
    const uint32_t dims[] = {impl_->rows, 1u, 1u};
    std::memcpy(impl_->buf_meta.mapped, dims, sizeof(dims));
    impl_->q6_ready = impl_->submit_and_wait(kPackCommand);
    return impl_->q6_ready;
}

bool VkIgpuNvfp4::read_q6(std::span<uint8_t> blocks, std::span<float> row_scales) const {
    if (!ready_ || in_flight_ || !impl_->q6_ready || row_scales.size() != impl_->rows ||
        blocks.size() != q6_bytes(size_t(impl_->rows) * impl_->cols)) return false;
    const auto* src = static_cast<const uint8_t*>(impl_->buf_q6.mapped) + kQ6Header;
    std::memcpy(blocks.data(), src, blocks.size_bytes());
    std::memcpy(row_scales.data(), src + blocks.size_bytes(), row_scales.size_bytes());
    return true;
}

bool VkIgpuNvfp4::project_q6(std::span<const float> x, uint32_t batch, std::span<float> output,
                             std::span<Route> routes) {
    return project(x, batch, output, routes, true);
}

bool VkIgpuNvfp4::project(std::span<const float> x, uint32_t batch, std::span<float> output,
                          std::span<Route> routes, bool q6) {
    if (!ready_ || in_flight_ || !impl_->rows || (q6 && !impl_->q6_ready) || !batch || batch > kMaxBatch ||
        impl_->cols > kMaxWidth || x.size() != size_t(batch) * impl_->cols ||
        (!routes.empty() && (impl_->rows != Shape::kNumExperts || routes.size() != batch)) ||
        ((!output.empty() || routes.empty()) && output.size() != size_t(batch) * impl_->rows)) return false;

    // Two VkDispatchIndirectCommand records. Zero workgroups skip routing.
    const uint32_t dims[] = {impl_->rows, batch, 1u, routes.empty() ? 0u : batch, 1u, 1u};
    std::memcpy(impl_->buf_meta.mapped, dims, sizeof(dims));
    std::memcpy(impl_->buf_x.mapped, x.data(), x.size_bytes());
    if (!impl_->submit_and_wait(q6 ? kQ6Command : kBf16Command)) return false;
    if (!output.empty()) std::memcpy(output.data(), impl_->buf_y.mapped, output.size_bytes());
    if (!routes.empty()) std::memcpy(routes.data(), impl_->buf_routes.mapped, routes.size_bytes());
    return true;
}

bool VkIgpuNvfp4::rmsnorm(std::span<const float> x, std::span<const float> gain,
                           std::span<float> output, float eps) {
    if (!ready_ || in_flight_ || !impl_->buf_kv.buf || !std::isfinite(eps) || eps <= 0 ||
        gain.empty() || gain.size() > Shape::kHcStreamDim || gain.size() % Shape::kHiddenSize ||
        x.empty() || x.size() % gain.size() || x.size() / gain.size() > kMaxBatch ||
        output.size() != x.size()) return false;
    auto* in = static_cast<RmsInput*>(impl_->buf_x.mapped);
    in->eps = eps;
    std::memcpy(in->gain, gain.data(), gain.size_bytes());
    std::memcpy(in->x, x.data(), x.size_bytes());
    const uint32_t dims[] = {uint32_t(gain.size() / Shape::kHiddenSize), uint32_t(x.size() / gain.size()), 1u};
    std::memcpy(impl_->buf_meta.mapped, dims, sizeof(dims));
    if (!impl_->submit_and_wait(kRmsCommand)) return false;
    std::memcpy(output.data(), impl_->buf_y.mapped, output.size_bytes());
    return true;
}

bool VkIgpuNvfp4::qsa_decode(uint32_t layer, uint32_t pos, const QsaBatch& input, std::span<float> output) {
    const size_t count = input.query_gate.size() / Shape::kQsaQProjOut;
    if (!ready_ || in_flight_ || !impl_->buf_kv.buf || layer >= kQsaLayers ||
        pos > impl_->qsa_len[layer] || !count || count > kMaxBatch || pos + count > Shape::kIdxBudget ||
        input.query_gate.size() % Shape::kQsaQProjOut || output.size() != count * Shape::kQsaQDim ||
        input.key.size() != count * Shape::kQsaKvDim || input.value.size() != input.key.size() ||
        input.q_gain.size() != Shape::kQsaHeadDim || input.k_gain.size() != Shape::kQsaHeadDim ||
        !std::isfinite(input.eps) || input.eps <= 0 || !std::isfinite(input.theta) || input.theta < 1) return false;

    const uint32_t batch = static_cast<uint32_t>(count);
    auto* in = static_cast<QsaInput*>(impl_->buf_x.mapped);
    in->layer_start = layer * Shape::kIdxBudget;
    in->position = pos;
    in->eps = input.eps;
    if (impl_->freq_theta != input.theta) {
        for (uint32_t j = 0; j < Shape::kQsaRopeDim / 2; ++j)
            impl_->freq[j] = static_cast<float>(std::pow(input.theta, -2.0 * j / Shape::kQsaRopeDim));
        impl_->freq_theta = input.theta;
    }
    std::memcpy(in->freq, impl_->freq, sizeof(in->freq));
    std::memcpy(in->q_gain, input.q_gain.data(), input.q_gain.size_bytes());
    std::memcpy(in->k_gain, input.k_gain.data(), input.k_gain.size_bytes());
    std::memcpy(in->query_gate, input.query_gate.data(), input.query_gate.size_bytes());
    std::memcpy(in->key, input.key.data(), input.key.size_bytes());
    std::memcpy(in->value, input.value.data(), input.value.size_bytes());
    const uint32_t dims[] = {Shape::kQsaQHeads + 2 * Shape::kQsaKvHeads, batch, 1u,
                             Shape::kQsaQHeads / 4, batch, 1u};
    std::memcpy(impl_->buf_meta.mapped, dims, sizeof(dims));
    if (!impl_->submit_and_wait(kQsaCommand)) {
        impl_->qsa_len[layer] = pos;  // any overwritten suffix can no longer be trusted
        return false;
    }
    impl_->qsa_len[layer] = pos + batch;
    std::memcpy(output.data(), impl_->buf_y.mapped, output.size_bytes());
    return true;
}

bool VkIgpuNvfp4::gdn_decode(uint32_t layer, uint32_t pos, const GdnBatch& input,
                             std::span<float> output, bool commit) {
    const size_t count = input.qkv.size() / Shape::kGdnQkvDim;
    if (!ready_ || in_flight_ || !impl_->buf_gdn.buf || layer >= Shape::kNumGdnLayers ||
        (pos && pos != impl_->gdn_len[layer]) || !count || count > kMaxBatch || pos > UINT32_MAX - count ||
        input.qkv.size() % Shape::kGdnQkvDim || output.size() != count * Shape::kGdnValDim ||
        input.z.size() != output.size() || input.alpha.size() != count * Shape::kGdnValHeads ||
        input.beta.size() != input.alpha.size() || input.dt_bias.size() != Shape::kGdnValHeads ||
        input.a_negexp.size() != Shape::kGdnValHeads || input.gamma.size() != Shape::kGdnHeadDim ||
        input.conv.size() != Shape::kGdnQkvDim * Shape::kGdnConvKernel ||
        !std::isfinite(input.eps) || input.eps <= 0) return false;

    const uint32_t batch = static_cast<uint32_t>(count);
    auto* in = static_cast<GdnInput*>(impl_->buf_x.mapped);
    in->layer = layer;
    in->batch = batch;
    in->flags = (pos == 0 ? 1u : 0u) | (commit ? 2u : 0u);
    in->eps = input.eps;
    std::memcpy(in->conv, input.conv.data(), input.conv.size_bytes());
    std::memcpy(in->dt_bias, input.dt_bias.data(), input.dt_bias.size_bytes());
    std::memcpy(in->a_negexp, input.a_negexp.data(), input.a_negexp.size_bytes());
    std::memcpy(in->gamma, input.gamma.data(), input.gamma.size_bytes());
    std::memcpy(in->qkv, input.qkv.data(), input.qkv.size_bytes());
    std::memcpy(in->z, input.z.data(), input.z.size_bytes());
    std::memcpy(in->alpha, input.alpha.data(), input.alpha.size_bytes());
    std::memcpy(in->beta, input.beta.data(), input.beta.size_bytes());
    const uint32_t dims[] = {Shape::kGdnValHeads, batch, 1u};
    std::memcpy(impl_->buf_meta.mapped, dims, sizeof(dims));
    if (!impl_->submit_and_wait(kGdnCommand)) {
        if (commit) impl_->gdn_len[layer] = 0;
        return false;
    }
    if (commit) impl_->gdn_len[layer] = pos + batch;
    std::memcpy(output.data(), impl_->buf_y.mapped, output.size_bytes());
    return true;
}

bool VkIgpuNvfp4::run_routed(std::span<const uint8_t* const> slots, std::span<const Route> routes,
                             std::span<const float> x, std::span<float> output) {
    if (!ready_ || in_flight_ || slots.size() != Shape::kNumExperts || routes.empty() ||
        routes.size() > kMaxBatch || x.size() != routes.size() * Shape::kHiddenSize ||
        output.size() != x.size()) return false;

    // Eight tokens can select at most 64 distinct experts. Keep a single
    // copy of each selected slot in VRAM even when tokens share experts.
    constexpr uint32_t chunk = kMaxUnique / Shape::kTopK;
    for (uint32_t start = 0; start < routes.size(); start += chunk) {
        const uint32_t batch = std::min(chunk, static_cast<uint32_t>(routes.size()) - start);
        std::array<uint32_t, Shape::kNumExperts> index;
        index.fill(kMaxUnique);
        const uint8_t* experts[kMaxUnique];
        uint32_t counts[kMaxUnique]{}, offsets[kMaxUnique], next[kMaxUnique], tokens[kMaxPairs];
        float weights[kMaxPairs];
        uint32_t unique = 0;
        for (uint32_t b = 0; b < batch; ++b) {
            for (uint32_t id : routes[start + b].ids) {
                if (id >= slots.size() || !slots[id]) return false;
                if (index[id] == kMaxUnique) {
                    index[id] = unique;
                    experts[unique++] = slots[id];
                }
                ++counts[index[id]];
            }
        }
        uint32_t offset = 0;
        for (uint32_t u = 0; u < unique; ++u) {
            next[u] = offsets[u] = offset;
            offset += counts[u];
        }
        for (uint32_t b = 0; b < batch; ++b) {
            const Route& route = routes[start + b];
            for (uint32_t k = 0; k < Shape::kTopK; ++k) {
                if (!std::isfinite(route.weights[k])) return false;
                const uint32_t p = next[index[route.ids[k]]]++;
                tokens[p] = b;
                weights[p] = route.weights[k];
            }
        }
        const size_t base = start * Shape::kHiddenSize;
        if (!submit_grouped_misses(experts, offsets, counts, unique, tokens, weights, x.data() + base, batch) ||
            !wait_and_accum(output.data() + base, batch, Shape::kHiddenSize, true)) return false;
    }
    return true;
}

bool VkIgpuNvfp4::submit_grouped_misses(const uint8_t* const* expert_host_ptrs,
                                        const uint32_t* unique_pair_off,
                                        const uint32_t* unique_pair_cnt,
                                        uint32_t num_unique,
                                        const uint32_t* pair_tok,
                                        const float* pair_w,
                                        const float* x_batch,
                                        uint32_t batch) {
    if (!ready_ || !impl_ || in_flight_) return false;
    if (num_unique == 0 || num_unique > kMaxUnique || batch == 0 || batch > kMaxBatch) return false;
    if (!expert_host_ptrs || !unique_pair_off || !unique_pair_cnt || !pair_tok || !pair_w || !x_batch) return false;

    auto* meta = static_cast<MetaPod*>(impl_->buf_meta.mapped);
    uint32_t pcur = 0u;
    for (uint32_t u = 0u; u < num_unique; ++u) {
        const uint8_t* ep = expert_host_ptrs[u];
        const uintptr_t off = reinterpret_cast<uintptr_t>(ep) - reinterpret_cast<uintptr_t>(impl_->host_base);
        if (off > impl_->host_bytes - Shape::kExpertSlotBytes) return false;
        const uint32_t cnt = unique_pair_cnt[u];
        const uint32_t src_off = unique_pair_off[u];
        if (cnt > kMaxPairs - pcur || src_off > kMaxPairs - cnt) return false;
        if (impl_->arena.mapped) {
            const size_t dst = u * Shape::kExpertSlotBytes;
            if (dst + Shape::kExpertSlotBytes > impl_->arena.bytes) return false;
            std::memcpy(static_cast<uint8_t*>(impl_->arena.mapped) + dst, ep, Shape::kExpertSlotBytes);
            meta->expert_addrs[u] = impl_->arena_bda + dst;
        } else {
            if (off % 4u) return false;
            meta->expert_addrs[u] = impl_->arena_bda + off;
        }
        meta->uoff[u] = pcur;
        meta->ucnt[u] = cnt;
        for (uint32_t k = 0u; k < cnt; ++k) {
            if (pair_tok[src_off + k] >= batch) return false;
            meta->ptok[pcur + k] = pair_tok[src_off + k];
            meta->pw[pcur + k] = pair_w[src_off + k];
        }
        pcur += cnt;
    }
    meta->num_unique = num_unique;
    meta->batch = batch;

    std::memcpy(impl_->buf_x.mapped, x_batch, static_cast<size_t>(batch) * 2048u * sizeof(float));

    if (!impl_->submit(impl_->cmds[num_unique - 1u])) return false;
    in_flight_ = true;
    return true;
}

bool VkIgpuNvfp4::wait_and_accum(float* dst_y, uint32_t batch, uint32_t hidden, bool overwrite) {
    if (!in_flight_ || !impl_ || !dst_y || batch == 0u || batch > kMaxBatch || hidden != Shape::kHiddenSize ||
        batch != static_cast<const MetaPod*>(impl_->buf_meta.mapped)->batch) return false;
    const VkResult rc = impl_->vkWaitForFences(impl_->dev, 1, &impl_->fence, 1, ~0ull);
    in_flight_ = false;
    if (rc != 0) return false;
    const float* src = static_cast<const float*>(impl_->buf_y.mapped);
    static_assert(kMaxBatch <= UINT32_MAX / Shape::kHiddenSize);
    static_assert(Shape::kHiddenSize % 8u == 0u);
    const uint32_t n = batch * Shape::kHiddenSize;
    if (overwrite) {
        std::memcpy(dst_y, src, static_cast<size_t>(n) * sizeof(float));
        return true;
    }
#ifdef __AVX2__
    for (uint32_t i = 0u; i < n; i += 8u) {
        __m256 a = _mm256_loadu_ps(dst_y + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst_y + i, _mm256_add_ps(a, b));
    }
#else
    for (uint32_t i = 0u; i < n; ++i) dst_y[i] += src[i];
#endif
    return true;
}

}  // namespace extensa::ops
