#include "support/test_registry.hpp"
#include "extensa/core/win_compat.hpp"
#include "gpu/test_roofline_calibrate.hpp"

void test_safetensors_fp8_dtypes();
void test_safetensors_parallel_read_preserves_mapping();
void test_json();
void test_warm_cache_paths();
void test_reasoning_effort_table();
void test_agent_setup();
void test_cli_flag_parsing();
void test_platform_compat_and_async_store();
void test_tool_calling();
void test_streaming_tool_call_parser();
void test_tool_choice_runner();
void test_anthropic_protocol();
void test_gemini_protocol();
void test_runtime_config_env();
void test_spec_rej_log();
void test_http_transport_helpers();
void test_cpu_topology_physical_cores();
void test_iouring_timeout_and_pread_fallback();
void test_cuda_reset_and_runtime_policy_cpu();
void test_pcie_link_calibration();
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_lora_partial_cpu();
void test_decode_abort_and_restore();
void test_sleeping_weights();
void test_ple_cache_layout();
namespace extensa::tests::nvfp4_scale { void test_release_memory_plans(); }
void test_stochastic_tree_distribution();
void test_suffix_cache_persistence_roundtrip();
void test_suffix_cache_corrupt_and_wrong_model();
void test_suffix_cache_repo_seeding();
void test_suffix_cache_dirty_tracking();
void test_dflash2_checkpoint_config();
void test_dflash_passes_parsing();
namespace extensa::tests { void test_short_prefill_hybrid_threshold(); }
#endif
void test_stop_sequence_filter_and_host_mem();
void test_radix_prefix_cache();
void test_disk_prefix_cache();
void test_core_nvme_kv_spill();
void test_json_schema_grammar();
void test_server_security_and_protocols();
void test_static_graph();
void test_thinking_controls();
void test_guardrails_vision_ux();
void test_batch_scheduler();
void test_lora_hotswap();
void test_xgrammar_batch();
void test_spec_rl_suffix();
namespace extensa::tests { bool test_fp16_scalar_rounding(); }
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_npu_probe_cpu();
void test_adaptive_pin_budget_and_elastic_eviction_cpu();
void test_dflash2_bounds_cpu();
namespace extensa::tests { void test_unified_spec_graph_eligibility(); }
namespace extensa::tests { void test_nvme_spill_cpu(); }
#endif
#ifdef EXTENSA_MODEL_MISTRAL5
void test_mistral5_tekken();
void test_mistral5_config_weights();
void test_mistral5_cpu_mxfp4();
void test_mistral5_tiering_cpu();
void test_mistral5_mtp_lora();
void test_mistral5_mtp_fast_draft();
void test_mistral5_spec_decode();
void test_mistral5_lookup_drafter();
void test_mistral5_suffix_cache();
void test_mistral5_s2_plan();
void test_mistral5_radix_pager();
void test_mistral5_nvme_kv_spill_cpu();
void test_mistral5_doorbell_cpu();
void test_mistral5_dfly2_cpu();
#endif
void test_auto_config();
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_metadata_and_tokenizer();
namespace extensa::tests { void test_qwen4_cpu_nvfp4(); }
namespace extensa::tests { void test_qwen4_cpu_nvfp4_microbench(); }
namespace extensa::tests::nvfp4_scale { bool test_nvfp4_scale_pack_unpack(); }
namespace extensa::tests::nvfp4_scale { bool test_nvfp4_packed_scale_cpu_parity(); }
namespace extensa::tests::nvfp4_scale { bool test_nvfp4_host_huge_pages(); }
namespace extensa::tests { void test_shadow_view_sam(); }
namespace extensa::tests { void test_multiturn_boundary_compaction(); }
namespace extensa::tests { void test_prefill_pacing_convergence(); }
#endif

void test_fp8_quant_gpu();
void test_mxfp8_shared_expert_gpu();
void test_expert_store_file_backed_arena();
void test_tiny_row_quantization();
#ifdef EXTENSA_MODEL_MISTRAL5
void test_mistral5_dflash2_kit();
void test_mistral5_dfly2();
void test_mistral5_gdp_kernels();
void test_mistral5_dsa_res_kernels();
void test_mistral5_l1_dma_prefetch();
void test_cuda_context_reset_scratch_registries();
void test_mistral5_mxfp4_moe_kernels();
void test_mistral5_nvme_kv_spill_gpu();
void test_mistral5_fp4_prefill();
void test_mistral5_engine();
void test_mistral5_rht_nvfp4();
void test_mistral5_doorbell_gpu();
void test_mistral5_sparse_down_cs_lmhead();
void test_mistral5_vision_gpu_parity();
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_idle_think_compact_gpu();
void test_stochastic_gpu_and_block_verify();
void test_stochastic_tree_gpu_parity();
void test_serial_decode_kernels();
void test_immutable_conv_ple_and_blas_workspace();
void test_hybrid_moe_device_plan();
void test_elastic_nvme_kv_spill();
namespace extensa::tests { void test_pcie_sysfs_detection(); }
namespace extensa::tests::nvfp4_scale { bool test_nvfp4_packed_scale_gpu_parity(); }
namespace extensa::tests { void test_router_packed_d2h_and_zero_spill(); }
namespace extensa::tests { void test_qwen4_router_hc_fusions(); }
namespace extensa::tests { void test_prefix_logit_cache_bit_exact(); }
namespace extensa::tests { void test_moe_and_dense_prefill_bench(); }
namespace extensa::tests { void test_spec_fold(); }
void test_suffix_drafter_and_vram_index_pool();
#ifdef ENABLE_EXPERIMENTAL_VK_IGPU
void test_vk_igpu_nvfp4_parity();
#endif
void test_branching_tree_verify();
void test_stream_aux_overlapped_gdn_commit();
void test_qwen4_tensor_kernels();
void test_qwen4_wide_verify();
void test_batched_w4a4_gdn();
void test_qwen4_batch_identity();
void test_dflash2_kernels();
void test_sm61_moe_tiled_parity();
void test_dflash2_host_fallback_d2h_gpu();
void test_sm61_dp4a_kernels();
void test_elastic_paged_kv();
void test_draft_gather_and_gpu_selector();
void test_decode_microkernels();
void test_qsa_indexer_128k();
void test_gpu_rep_penalty_philox_and_verify_ple();
void test_gdn_wy_prefill_parity_and_bench();
void test_int4_kv_and_fp8_qsa_parity();
void test_kernel_floor_and_pdl();
void test_decode_spec_promotion_and_partial_pin();
void test_decode_pcie_split_and_inplace_promotion();
void test_prefill_megabatch_hybrid_and_ple();
void test_prefill_fp4_tc_hc_and_qsa();
void test_fp8_dense_gemm();
void test_prefill_dense_floor_kernels();
void test_vram_expert_cache_parity();
void test_blackwell_graph_parity();
void test_prefill_qsa_gdn_v4();
void test_qwen4_vision_and_multimodal();
#ifdef ENABLE_EXPERIMENTAL_NPU_VISION
void test_qwen4_npu_vision();
#endif
void test_qwen4_lora_config_and_synthetic_merge();
void test_real_qwen4_lora_adapter();
void test_real_expert_store_parity();
void test_real_qwen4_idle_think_compact();
#endif

namespace {

using extensa::tests::test_case;
using extensa::tests::TestCase;
using extensa::tests::TestDomain;

constexpr TestCase cases[] = {
    test_case<test_safetensors_fp8_dtypes>("safetensors_fp8_dtypes", TestDomain::Cpu),
    test_case<test_safetensors_parallel_read_preserves_mapping>("safetensors_parallel_read_preserves_mapping", TestDomain::Cpu),
    test_case<test_json>("json", TestDomain::Cpu),
    test_case<test_warm_cache_paths>("warm_cache_paths", TestDomain::Cpu),
    test_case<test_reasoning_effort_table>("reasoning_effort_table", TestDomain::Cpu),
    test_case<test_agent_setup>("agent_setup", TestDomain::Cpu),
    test_case<test_cli_flag_parsing>("cli_flag_parsing", TestDomain::Cpu),
    test_case<test_platform_compat_and_async_store>("platform_compat_and_async_store", TestDomain::Cpu),
    test_case<test_tool_calling>("tool_calling", TestDomain::Cpu),
    test_case<test_streaming_tool_call_parser>("streaming_tool_call_parser", TestDomain::Cpu),
    test_case<test_tool_choice_runner>("tool_choice_runner", TestDomain::Cpu),
    test_case<test_anthropic_protocol>("anthropic_protocol", TestDomain::Cpu),
    test_case<test_gemini_protocol>("gemini_protocol", TestDomain::Cpu),
    test_case<test_runtime_config_env>("runtime_config_env", TestDomain::Cpu),
    test_case<test_spec_rej_log>("spec_rej_log", TestDomain::Cpu),
    test_case<test_http_transport_helpers>("http_transport_helpers", TestDomain::Cpu),
    test_case<test_cpu_topology_physical_cores>("cpu_topology_physical_cores", TestDomain::Cpu),
    test_case<test_iouring_timeout_and_pread_fallback>("iouring_timeout_and_pread_fallback", TestDomain::Cpu),
    test_case<test_cuda_reset_and_runtime_policy_cpu>("cuda_reset_and_runtime_policy_cpu", TestDomain::Cpu),
    test_case<test_pcie_link_calibration>("pcie_link_calibration", TestDomain::Cpu),
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_case<test_lora_partial_cpu>("lora_partial_cpu", TestDomain::Cpu),
    test_case<test_decode_abort_and_restore>("decode_abort_and_restore", TestDomain::Cpu),
    test_case<test_sleeping_weights>("sleeping_weights", TestDomain::Cpu),
    test_case<test_ple_cache_layout>("ple_cache_layout", TestDomain::Cpu),
    test_case<extensa::tests::nvfp4_scale::test_release_memory_plans>("release_memory_plans", TestDomain::Cpu),
    test_case<test_stochastic_tree_distribution>("stochastic_tree_distribution", TestDomain::Cpu),
    test_case<test_suffix_cache_persistence_roundtrip>("suffix_cache_persistence_roundtrip", TestDomain::Cpu),
    test_case<test_suffix_cache_corrupt_and_wrong_model>("suffix_cache_corrupt_and_wrong_model", TestDomain::Cpu),
    test_case<test_suffix_cache_repo_seeding>("suffix_cache_repo_seeding", TestDomain::Cpu),
    test_case<test_suffix_cache_dirty_tracking>("suffix_cache_dirty_tracking", TestDomain::Cpu),
    test_case<test_dflash2_checkpoint_config>("dflash2_checkpoint_config", TestDomain::Cpu),
    test_case<test_dflash_passes_parsing>("dflash_passes_parsing", TestDomain::Cpu),
    test_case<extensa::tests::test_short_prefill_hybrid_threshold>("short_prefill_hybrid_threshold", TestDomain::Cpu),
#endif
    test_case<test_stop_sequence_filter_and_host_mem>("stop_sequence_filter_and_host_mem", TestDomain::Cpu),
    test_case<test_radix_prefix_cache>("radix_prefix_cache", TestDomain::Cpu),
    test_case<test_disk_prefix_cache>("disk_prefix_cache", TestDomain::Cpu),
    test_case<test_core_nvme_kv_spill>("core_nvme_kv_spill", TestDomain::Cpu),
    test_case<test_json_schema_grammar>("json_schema_grammar", TestDomain::Cpu),
    test_case<test_server_security_and_protocols>("server_security_and_protocols", TestDomain::Cpu),
    test_case<test_static_graph>("static_graph", TestDomain::Cpu),
    test_case<test_thinking_controls>("thinking_controls", TestDomain::Cpu),
    test_case<test_guardrails_vision_ux>("guardrails_vision_ux", TestDomain::Cpu),
    test_case<test_batch_scheduler>("batch_scheduler", TestDomain::Cpu),
    test_case<test_lora_hotswap>("lora_hotswap", TestDomain::Cpu),
    test_case<test_xgrammar_batch>("xgrammar_batch", TestDomain::Cpu),
    test_case<test_spec_rl_suffix>("spec_rl_suffix", TestDomain::Cpu),
    test_case<extensa::tests::test_fp16_scalar_rounding>("fp16_scalar_rounding", TestDomain::Cpu),
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_case<test_npu_probe_cpu>("npu_probe_cpu", TestDomain::Cpu),
    test_case<test_adaptive_pin_budget_and_elastic_eviction_cpu>("adaptive_pin_budget_and_elastic_eviction_cpu", TestDomain::Cpu),
    test_case<test_dflash2_bounds_cpu>("dflash2_bounds_cpu", TestDomain::Cpu),
    test_case<extensa::tests::test_unified_spec_graph_eligibility>("unified_spec_graph_eligibility", TestDomain::Cpu),
    test_case<extensa::tests::test_nvme_spill_cpu>("nvme_spill_cpu", TestDomain::Cpu),
#endif
#ifdef EXTENSA_MODEL_MISTRAL5
    test_case<test_mistral5_tekken>("mistral5_tekken", TestDomain::Cpu),
    test_case<test_mistral5_config_weights>("mistral5_config_weights", TestDomain::Cpu),
    test_case<test_mistral5_cpu_mxfp4>("mistral5_cpu_mxfp4", TestDomain::Cpu),
    test_case<test_mistral5_tiering_cpu>("mistral5_tiering_cpu", TestDomain::Cpu),
    test_case<test_mistral5_mtp_lora>("mistral5_mtp_lora", TestDomain::Cpu),
    test_case<test_mistral5_mtp_fast_draft>("mistral5_mtp_fast_draft", TestDomain::Cpu),
    test_case<test_mistral5_spec_decode>("mistral5_spec_decode", TestDomain::Cpu),
    test_case<test_mistral5_lookup_drafter>("mistral5_lookup_drafter", TestDomain::Cpu),
    test_case<test_mistral5_suffix_cache>("mistral5_suffix_cache", TestDomain::Cpu),
    test_case<test_mistral5_s2_plan>("mistral5_s2_plan", TestDomain::Cpu),
    test_case<test_mistral5_radix_pager>("mistral5_radix_pager", TestDomain::Cpu),
    test_case<test_mistral5_nvme_kv_spill_cpu>("mistral5_nvme_kv_spill_cpu", TestDomain::Cpu),
    test_case<test_mistral5_doorbell_cpu>("mistral5_doorbell_cpu", TestDomain::Cpu),
    test_case<test_mistral5_dfly2_cpu>("mistral5_dfly2_cpu", TestDomain::Cpu),
#endif
    test_case<test_auto_config>("auto_config", TestDomain::Cpu),
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_case<test_real_qwen4_metadata_and_tokenizer>("real_qwen4_metadata_and_tokenizer", TestDomain::Cpu),
    test_case<extensa::tests::test_qwen4_cpu_nvfp4>("qwen4_cpu_nvfp4", TestDomain::Cpu),
    test_case<extensa::tests::test_qwen4_cpu_nvfp4_microbench>("qwen4_cpu_nvfp4_microbench", TestDomain::Bench),
    test_case<extensa::tests::nvfp4_scale::test_nvfp4_scale_pack_unpack>("nvfp4_scale_pack_unpack", TestDomain::Cpu),
    test_case<extensa::tests::nvfp4_scale::test_nvfp4_packed_scale_cpu_parity>("nvfp4_packed_scale_cpu_parity", TestDomain::Cpu),
    test_case<extensa::tests::nvfp4_scale::test_nvfp4_host_huge_pages>("nvfp4_host_huge_pages", TestDomain::Cpu),
    test_case<extensa::tests::test_shadow_view_sam>("shadow_view_sam", TestDomain::Cpu),
    test_case<extensa::tests::test_multiturn_boundary_compaction>("multiturn_boundary_compaction", TestDomain::Cpu),
    test_case<extensa::tests::test_prefill_pacing_convergence>("prefill_pacing_convergence", TestDomain::Cpu),
#endif

    test_case<test_fp8_quant_gpu>("fp8_quant_gpu", TestDomain::Gpu),
    test_case<test_mxfp8_shared_expert_gpu>("mxfp8_shared_expert_gpu", TestDomain::Gpu),
    test_case<test_expert_store_file_backed_arena>("expert_store_file_backed_arena", TestDomain::Gpu),
    test_case<test_tiny_row_quantization>("tiny_row_quantization", TestDomain::Gpu),
#ifdef EXTENSA_MODEL_MISTRAL5
    test_case<test_mistral5_dflash2_kit>("mistral5_dflash2_kit", TestDomain::Gpu),
    test_case<test_mistral5_dfly2>("mistral5_dfly2", TestDomain::Gpu),
    test_case<test_mistral5_gdp_kernels>("mistral5_gdp_kernels", TestDomain::Gpu),
    test_case<test_mistral5_dsa_res_kernels>("mistral5_dsa_res_kernels", TestDomain::Gpu),
    test_case<test_mistral5_l1_dma_prefetch>("mistral5_l1_dma_prefetch", TestDomain::Gpu),
    test_case<test_mistral5_mxfp4_moe_kernels>("mistral5_mxfp4_moe_kernels", TestDomain::Gpu),
    test_case<test_mistral5_nvme_kv_spill_gpu>("mistral5_nvme_kv_spill_gpu", TestDomain::Gpu),
    test_case<test_mistral5_fp4_prefill>("mistral5_fp4_prefill", TestDomain::Gpu),
    test_case<test_mistral5_engine>("mistral5_engine", TestDomain::Gpu),
    test_case<test_mistral5_rht_nvfp4>("mistral5_rht_nvfp4", TestDomain::Gpu),
    test_case<test_mistral5_doorbell_gpu>("mistral5_doorbell_gpu", TestDomain::Gpu),
    test_case<test_mistral5_sparse_down_cs_lmhead>("mistral5_sparse_down_cs_lmhead", TestDomain::Gpu),
    test_case<test_mistral5_vision_gpu_parity>("mistral5_vision_gpu_parity", TestDomain::Gpu),
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_case<test_idle_think_compact_gpu>("idle_think_compact_gpu", TestDomain::Gpu),
    test_case<test_stochastic_gpu_and_block_verify>("stochastic_gpu_and_block_verify", TestDomain::Gpu),
    test_case<test_stochastic_tree_gpu_parity>("stochastic_tree_gpu_parity", TestDomain::Gpu),
    test_case<test_serial_decode_kernels>("serial_decode_kernels", TestDomain::Gpu),
    test_case<test_immutable_conv_ple_and_blas_workspace>("immutable_conv_ple_and_blas_workspace", TestDomain::Gpu),
    test_case<test_hybrid_moe_device_plan>("hybrid_moe_device_plan", TestDomain::Gpu),
    test_case<test_elastic_nvme_kv_spill>("elastic_nvme_kv_spill", TestDomain::Gpu),
    test_case<extensa::tests::test_pcie_sysfs_detection>("pcie_sysfs_detection", TestDomain::Gpu),
    test_case<extensa::tests::nvfp4_scale::test_nvfp4_packed_scale_gpu_parity>("nvfp4_packed_scale_gpu_parity", TestDomain::Gpu),
    test_case<extensa::tests::test_router_packed_d2h_and_zero_spill>("router_packed_d2h_and_zero_spill", TestDomain::Gpu),
    test_case<extensa::tests::test_qwen4_router_hc_fusions>("qwen4_router_hc_fusions", TestDomain::Gpu),
    test_case<extensa::tests::test_prefix_logit_cache_bit_exact>("prefix_logit_cache_bit_exact", TestDomain::Gpu),
    test_case<extensa::tests::test_moe_and_dense_prefill_bench>("moe_and_dense_prefill_bench", TestDomain::Gpu),
    test_case<extensa::tests::test_spec_fold>("spec_fold", TestDomain::Gpu),
    test_case<test_suffix_drafter_and_vram_index_pool>("suffix_drafter_and_vram_index_pool", TestDomain::Gpu),
#ifdef ENABLE_EXPERIMENTAL_VK_IGPU
    test_case<test_vk_igpu_nvfp4_parity>("vk_igpu_nvfp4_parity", TestDomain::Gpu),
#endif
    test_case<test_branching_tree_verify>("branching_tree_verify", TestDomain::Gpu),
    test_case<test_stream_aux_overlapped_gdn_commit>("stream_aux_overlapped_gdn_commit", TestDomain::Gpu),
    test_case<test_qwen4_tensor_kernels>("qwen4_tensor_kernels", TestDomain::Gpu),
    test_case<test_qwen4_wide_verify>("qwen4_wide_verify", TestDomain::Gpu),
    test_case<test_batched_w4a4_gdn>("batched_w4a4_gdn", TestDomain::Gpu),
    test_case<test_qwen4_batch_identity>("qwen4_batch_identity", TestDomain::Gpu),
    test_case<test_dflash2_kernels>("dflash2_kernels", TestDomain::Gpu),
    test_case<test_sm61_moe_tiled_parity>("sm61_moe_tiled_parity", TestDomain::Gpu),
    test_case<test_dflash2_host_fallback_d2h_gpu>("dflash2_host_fallback_d2h_gpu", TestDomain::Gpu),
    test_case<test_sm61_dp4a_kernels>("sm61_dp4a_kernels", TestDomain::Gpu),
    test_case<test_elastic_paged_kv>("elastic_paged_kv", TestDomain::Gpu),
    test_case<test_draft_gather_and_gpu_selector>("draft_gather_and_gpu_selector", TestDomain::Gpu),
    test_case<test_decode_microkernels>("decode_microkernels", TestDomain::Gpu),
    test_case<test_qsa_indexer_128k>("qsa_indexer_128k", TestDomain::Gpu),
    test_case<test_gpu_rep_penalty_philox_and_verify_ple>("gpu_rep_penalty_philox_and_verify_ple", TestDomain::Gpu),
    test_case<test_gdn_wy_prefill_parity_and_bench>("gdn_wy_prefill_parity_and_bench", TestDomain::Gpu),
    test_case<test_int4_kv_and_fp8_qsa_parity>("int4_kv_and_fp8_qsa_parity", TestDomain::Gpu),
    test_case<test_kernel_floor_and_pdl>("kernel_floor_and_pdl", TestDomain::Gpu),
    test_case<test_decode_spec_promotion_and_partial_pin>("decode_spec_promotion_and_partial_pin", TestDomain::Gpu),
    test_case<test_decode_pcie_split_and_inplace_promotion>("decode_pcie_split_and_inplace_promotion", TestDomain::Gpu),
    test_case<test_prefill_megabatch_hybrid_and_ple>("prefill_megabatch_hybrid_and_ple", TestDomain::Gpu),
    test_case<test_prefill_fp4_tc_hc_and_qsa>("prefill_fp4_tc_hc_and_qsa", TestDomain::Gpu),
    test_case<test_fp8_dense_gemm>("fp8_dense_gemm", TestDomain::Gpu),
    test_case<test_prefill_dense_floor_kernels>("prefill_dense_floor_kernels", TestDomain::Gpu),
    test_case<test_vram_expert_cache_parity>("vram_expert_cache_parity", TestDomain::Gpu),
    test_case<test_blackwell_graph_parity>("blackwell_graph_parity", TestDomain::Gpu),
    test_case<test_prefill_qsa_gdn_v4>("prefill_qsa_gdn_v4", TestDomain::Gpu),
    test_case<test_qwen4_vision_and_multimodal>("qwen4_vision_and_multimodal", TestDomain::Gpu),
#ifdef ENABLE_EXPERIMENTAL_NPU_VISION
    test_case<test_qwen4_npu_vision>("qwen4_npu_vision", TestDomain::Gpu),
#endif
    test_case<test_qwen4_lora_config_and_synthetic_merge>("qwen4_lora_config_and_synthetic_merge", TestDomain::Gpu),
    test_case<test_real_qwen4_lora_adapter>("real_qwen4_lora_adapter", TestDomain::Gpu),
    test_case<test_real_expert_store_parity>("real_expert_store_parity", TestDomain::Gpu),
    test_case<test_real_qwen4_idle_think_compact>("real_qwen4_idle_think_compact", TestDomain::Gpu, true),
#endif
#ifdef EXTENSA_MODEL_MISTRAL5
    test_case<test_cuda_context_reset_scratch_registries>("cuda_context_reset_scratch_registries", TestDomain::Gpu),
#endif
};

void prepare_gpu() {
    // Mistral 5 decode needs every kernel loaded before it runs.
    extensa::compat::set_env("CUDA_MODULE_LOADING", "EAGER");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--calibrate-roofs") return extensa::tests::test_roofline_calibrate();
    return extensa::tests::run_tests(argc, argv, cases, prepare_gpu, "real_qwen4_idle_think_compact");
}
