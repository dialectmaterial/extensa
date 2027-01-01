#pragma once

// Minimal Vulkan 1.3 declarations. The loader is opened at runtime, so the
// build needs neither the Vulkan SDK nor its headers.
#include <cstddef>
#include <cstdint>

namespace extensa::ops::vk {

using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult = int32_t;
using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;
using VkQueue = void*;
using VkCommandPool = uint64_t;
using VkCommandBuffer = void*;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkShaderModule = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkFence = uint64_t;

struct VkApplicationInfo {
    uint32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};
struct VkDeviceQueueCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};
struct VkPhysicalDeviceFeatures {
    VkBool32 before_shader_int64[40];
    VkBool32 shaderInt64;
    VkBool32 shaderInt16;
    VkBool32 remaining[13];
};
struct VkPhysicalDeviceFeatures2 {
    uint32_t sType;
    void* pNext;
    VkPhysicalDeviceFeatures features;
};
struct VkPhysicalDeviceShaderFloat16Int8Features {
    uint32_t sType;
    void* pNext;
    VkBool32 shaderFloat16;
    VkBool32 shaderInt8;
};
struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    uint32_t sType;
    void* pNext;
    VkBool32 bufferDeviceAddress;
    VkBool32 bufferDeviceAddressCaptureReplay;
    VkBool32 bufferDeviceAddressMultiDevice;
};
struct VkDeviceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};
struct VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
};
struct VkPhysicalDeviceProperties2 {
    uint32_t sType;
    void* pNext;
    uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char deviceName[256];
    uint8_t remaining[1024];
};
struct VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
    uint32_t sType;
    void* pNext;
    VkDeviceSize minImportedHostPointerAlignment;
};
struct VkPhysicalDeviceMaintenance3Properties {
    uint32_t sType;
    void* pNext;
    uint32_t maxPerSetDescriptors;
    VkDeviceSize maxMemoryAllocationSize;
};
struct VkPhysicalDeviceSubgroupProperties {
    uint32_t sType;
    void* pNext;
    uint32_t subgroupSize;
    VkFlags supportedStages;
    VkFlags supportedOperations;
    VkBool32 quadOperationsInAllStages;
};
struct VkPhysicalDeviceSubgroupSizeControlProperties {
    uint32_t sType;
    void* pNext;
    uint32_t minSubgroupSize;
    uint32_t maxSubgroupSize;
    uint32_t maxComputeWorkgroupSubgroups;
    VkFlags requiredSubgroupSizeStages;
};
struct VkPhysicalDeviceSubgroupSizeControlFeatures {
    uint32_t sType;
    void* pNext;
    VkBool32 subgroupSizeControl;
    VkBool32 computeFullSubgroups;
};
struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    uint32_t sType;
    void* pNext;
    uint32_t requiredSubgroupSize;
};
struct VkExternalMemoryBufferCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags handleTypes;
};
struct VkBufferCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
};
struct VkMemoryAllocateFlagsInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t deviceMask;
};
struct VkImportMemoryHostPointerInfoEXT {
    uint32_t sType;
    const void* pNext;
    VkFlags handleType;
    void* pHostPointer;
};
struct VkMemoryAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};
struct VkMemoryHostPointerPropertiesEXT {
    uint32_t sType;
    void* pNext;
    uint32_t memoryTypeBits;
};
struct VkBufferDeviceAddressInfo {
    uint32_t sType;
    const void* pNext;
    VkBuffer buffer;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPipelineLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const void* pPushConstantRanges;
};
struct VkShaderModuleCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};
struct VkPipelineShaderStageCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};
struct VkDescriptorPoolSize {
    uint32_t type;
    uint32_t descriptorCount;
};
struct VkDescriptorPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};
struct VkWriteDescriptorSet {
    uint32_t sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};
struct VkCommandPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
};
struct VkCommandBufferAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
};
struct VkMemoryBarrier {
    uint32_t sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
};
struct VkSubmitInfo {
    uint32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const void* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const void* pSignalSemaphores;
};
struct VkTimelineSemaphoreSubmitInfo {
    uint32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreValueCount;
    const uint64_t* pWaitSemaphoreValues;
    uint32_t signalSemaphoreValueCount;
    const uint64_t* pSignalSemaphoreValues;
};
struct VkSemaphoreTypeCreateInfo {
    uint32_t sType;
    const void* pNext;
    uint32_t semaphoreType;  // 1: timeline
    uint64_t initialValue;
};
struct VkSemaphoreSignalInfo {
    uint32_t sType;
    const void* pNext;
    uint64_t semaphore;
    uint64_t value;
};
struct VkSemaphoreWaitInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t semaphoreCount;
    const uint64_t* pSemaphores;
    const uint64_t* pValues;
};
struct VkPhysicalDeviceTimelineSemaphoreFeatures {
    uint32_t sType;
    void* pNext;
    uint32_t timelineSemaphore;
};
struct VkFenceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
};
struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
};
struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};
struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImgGran[3];
};

struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

struct GpuBuf {
    VkBuffer buf{0};
    VkDeviceMemory mem{0};
    void* mapped{nullptr};
    size_t bytes{0};
};

// Borrowed from VkIgpuNvfp4 by engines that keep whole layers resident on the
// same device. Valid until VkIgpuNvfp4::release(). The queue is not locked.
struct Context {
    VkDevice device{nullptr};
    VkQueue queue{nullptr};
    VkQueue second{nullptr};  // another queue of the same family for copies in the background, or null
    uint32_t queue_family{0};
    bool require_subgroup32{false};
    void* (*proc)(VkDevice, const char*){nullptr};
    VkPhysicalDeviceMemoryProperties memory{};
    VkBuffer packed_q6{0};  // output of quantize_q6(), usable as a transfer source
    // The device has 64-lane subgroups or no shaderFloat16: use the vk_spv_compat shaders
    // (built with VK_SG64 and VK_NO_FP16, see src/ops/shaders/compat.glsl).
    bool compat_shaders{false};
};

}  // namespace extensa::ops::vk
