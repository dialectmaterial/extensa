#include "extensa/ops/grammar_mask.hpp"
#include "extensa/core/dispatch_counters.hpp"

#include <cuda_runtime.h>

namespace extensa::ops {
namespace {

// One thread per logit, one grid row per batch row. The 32 lanes of a warp share one
// mask word (a broadcast load) and write 32 contiguous floats, so both sides coalesce.
template<bool Packed>
__global__ void mask_logits(float* logits, const uint32_t* const* rows, const uint32_t* packed,
                            const uint8_t* active, uint32_t words, uint32_t vocab) {
    const uint32_t b = blockIdx.y;
    if (Packed && active && !active[b]) return;
    const uint32_t* row = Packed ? packed + size_t(b) * words : rows[b];
    if (!row) return;
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < vocab && !(row[t >> 5] & (1u << (t & 31u)))) {
        logits[size_t(b) * vocab + t] = -__int_as_float(0x7f800000);
    }
}

template<bool Packed>
bool launch(float* logits, const uint32_t* const* rows, const uint32_t* packed,
            const uint8_t* active, uint32_t batch, uint32_t vocab, void* stream, std::string& err) {
    if (!batch || !vocab) return true;
    if (!logits || (Packed ? !packed : !rows) || batch > 65535u) {
        err = "Invalid grammar mask buffers or batch size";
        return false;
    }
    const dim3 grid(1u + (vocab - 1u) / 256u, batch);
    mask_logits<Packed><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, rows, packed, active, grammar_bitmask_words(vocab), vocab);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        err = cudaGetErrorString(status);
        return false;
    }
    dispatch::record_dispatch(dispatch::KernelId::grammar_mask_gpu);
    return true;
}

}  // namespace

bool apply_grammar_bitmask_batch(float* logits, const uint32_t* const* rows, uint32_t batch,
                                 uint32_t vocab, void* stream, std::string& err) {
    return launch<false>(logits, rows, nullptr, nullptr, batch, vocab, stream, err);
}

bool apply_grammar_bitmask_packed(float* logits, const uint32_t* packed, const uint8_t* active,
                                  uint32_t batch, uint32_t vocab, void* stream, std::string& err) {
    return launch<true>(logits, nullptr, packed, active, batch, vocab, stream, err);
}

}  // namespace extensa::ops
