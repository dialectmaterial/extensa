#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/ops/gemm_blackwell_batched.hpp"

#include <cstdio>

void test_batched_w4a4_gdn() {
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe::kernels;

    EXTENSA_ASSERT(w4a4_batched_act_scratch_bytes(32u, 2048u, W4A4ScaleMode::Nvfp4_4X) > 0ull);
    EXTENSA_ASSERT(w4a4_batched_act_scratch_bytes(32u, 2048u, W4A4ScaleMode::Mxfp4_2X) > 0ull);
    EXTENSA_ASSERT(gdn_fp8_layer_data_bytes(32u) == 524288ull);
    EXTENSA_ASSERT(gdn_fp8_layer_scale_bytes(32u) == 16384ull);

    std::printf("[PASS] batched_w4a4_gdn (contract baseline)\n");
}
