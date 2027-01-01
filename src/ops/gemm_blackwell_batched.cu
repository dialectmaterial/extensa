#include "extensa/ops/gemm_blackwell_batched.hpp"

namespace extensa::ops {

bool w4a4_batched_gemm_supported(W4A4ScaleMode /*mode*/) {
    return false;
}

uint64_t w4a4_batched_act_scratch_bytes(uint32_t batch, uint32_t cols, W4A4ScaleMode mode) {
    const uint64_t data_b = (static_cast<uint64_t>(batch) * (cols >> 1) + 255ull) & ~255ull;
    if (mode == W4A4ScaleMode::Mxfp4_2X) {
        const uint64_t scale_b = (static_cast<uint64_t>(batch) * (cols >> 5) + 255ull) & ~255ull;
        return data_b + scale_b;
    }
    const uint64_t gscale_b = (static_cast<uint64_t>(batch) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t rscale_b = (static_cast<uint64_t>(batch) * sizeof(float) + 255ull) & ~255ull;
    return data_b + gscale_b + rscale_b;
}

uint64_t w4a4_batched_moe_nvfp4_scratch_bytes(uint32_t batch,
                                              uint32_t total_pairs,
                                              uint32_t hidden_size,
                                              uint32_t inter_size) {
    const uint64_t act_b = w4a4_batched_act_scratch_bytes(batch, hidden_size, W4A4ScaleMode::Nvfp4_4X);
    const uint64_t inter_b = w4a4_batched_act_scratch_bytes(total_pairs, inter_size, W4A4ScaleMode::Nvfp4_4X);
    const uint64_t tile_b = 65536ull;
    return act_b + inter_b + tile_b;
}

bool w4a4_batched_dense_nvfp4_gemm(const Nvfp4Matrix& /*w*/,
                                   const float* /*x_f32_dev*/,
                                   float* /*y_f32_dev*/,
                                   uint32_t /*batch*/,
                                   void* /*act_scratch_dev*/,
                                   void* /*stream*/,
                                   std::string& err,
                                   bool /*apply_rht128*/) {
    err = "w4a4_batched_dense_nvfp4_gemm: not yet implemented";
    return false;
}

bool w4a4_batched_moe_nvfp4_gemm(const MoeRoutePlanView& /*plan*/,
                                 const Nvfp4ExpertLayout& /*layout*/,
                                 const float* /*x_f32_dev*/,
                                 float* /*out_f32_dev*/,
                                 uint32_t /*batch*/,
                                 void* /*scratch_dev*/,
                                 void* /*stream*/,
                                 std::string& err,
                                 bool /*zero_out*/) {
    err = "w4a4_batched_moe_nvfp4_gemm: not yet implemented";
    return false;
}

bool w4a4_batched_dense_mxfp4_gemm(const uint8_t* /*w_fp4_dev*/,
                                   const uint8_t* /*w_ue8m0_dev*/,
                                   uint32_t /*rows*/,
                                   uint32_t /*cols*/,
                                   const float* /*x_f32_dev*/,
                                   float* /*y_f32_dev*/,
                                   uint32_t /*batch*/,
                                   void* /*act_scratch_dev*/,
                                   void* /*stream*/,
                                   std::string& err) {
    err = "w4a4_batched_dense_mxfp4_gemm: not yet implemented";
    return false;
}

}  // namespace extensa::ops
