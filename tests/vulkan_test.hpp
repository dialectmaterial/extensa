#pragma once

#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/core/safetensors.hpp"

#include <random>

bool test_vulkan_attention(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir = nullptr);
bool test_vulkan_gdn(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir = nullptr);
// Complete decoder layers. With a directory, `layer` selects the safetensors layer.
bool test_vulkan_layer(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir = nullptr, uint32_t layer = 0);
// Expert cache. With a directory, stream the experts of safetensors layers 0-4.
bool test_vulkan_index(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, uint32_t tokens);
bool test_vulkan_cache(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir = nullptr, uint32_t slots = 512);
bool test_vulkan_vision(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir = nullptr);
bool test_vulkan_sampling();  // CPU only
// Full model on a file of whitespace-separated token IDs, then `generate` greedy tokens.
bool test_vulkan_draft(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, const char* drafter_dir, const char* token_file,
                       uint32_t slots, uint32_t generate);
bool dump_vulkan_logits(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, const char* token_file, uint32_t slots,
                        const char* out_file, const char* lora_dir);
bool test_vulkan_model(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, const char* token_file, uint32_t slots,
                       uint32_t generate);
// Pack on the GPU, then decode the blocks with the scalar reader.
bool vulkan_q6_weights(extensa::ops::VkIgpuNvfp4& gpu, std::span<const uint16_t> bf16,
                       uint32_t rows, uint32_t cols, std::span<float> weights);
// Add one weighted NVFP4 expert, computed on the CPU, to dst[2048].
// Returns the largest hidden value.
float vulkan_expert_reference(const uint8_t* slot, const float* x, float weight, float* dst);
bool test_vulkan_projection(extensa::ops::VkIgpuNvfp4& gpu, const extensa::SafeTensorsArchive* archive,
                            const std::string& prefix, const char* name, std::mt19937& rng,
                            uint32_t rows, uint32_t cols, std::span<const float> input,
                            std::span<float> output, bool q6 = true);
