#include "extensa/ops/grammar_mask.hpp"

namespace extensa::ops {

bool apply_grammar_bitmask_batch(float* /*logits_dev*/,
                                 const uint32_t* const* /*bitmask_rows_dev*/,
                                 uint32_t batch,
                                 uint32_t vocab_size,
                                 void* /*stream*/,
                                 std::string& err) {
    if (batch == 0u || vocab_size == 0u) return true;
    err = "apply_grammar_bitmask_batch: not yet implemented";
    return false;
}

bool apply_grammar_bitmask_packed(float* /*logits_dev*/,
                                  const uint32_t* /*bitmask_packed_dev*/,
                                  const uint8_t* /*row_active_dev*/,
                                  uint32_t batch,
                                  uint32_t vocab_size,
                                  void* /*stream*/,
                                  std::string& err) {
    if (batch == 0u || vocab_size == 0u) return true;
    err = "apply_grammar_bitmask_packed: not yet implemented";
    return false;
}

}  // namespace extensa::ops
