#pragma once

#include <cstdint>
#include <string>

namespace extensa::ops {

// Number of 32-bit bitmask words required to cover `vocab_size` tokens.
constexpr uint32_t grammar_bitmask_words(uint32_t vocab_size) noexcept {
    return (vocab_size >> 5) + ((vocab_size & 31u) != 0u);
}

// Fused GPU grammar bitmask kernel for continuous batching (C=1..32):
// For each row b in [0, batch):
//   - If bitmask_rows_dev[b] == nullptr (unconstrained slot), row b is left untouched.
//   - Otherwise, for each token t in [0, vocab_size), if bit (t & 31) of bitmask_rows_dev[b][t >> 5]
//     is 0, sets logits_dev[b * vocab_size + t] = -INFINITY.
bool apply_grammar_bitmask_batch(float* logits_dev,
                                 const uint32_t* const* bitmask_rows_dev,
                                 uint32_t batch,
                                 uint32_t vocab_size,
                                 void* stream,
                                 std::string& err);

// Contiguous packed-row variant for [batch, grammar_bitmask_words(vocab_size)] device bitmasks.
// When row_active_dev != nullptr, rows with row_active_dev[b] == 0 are skipped.
bool apply_grammar_bitmask_packed(float* logits_dev,
                                  const uint32_t* bitmask_packed_dev,
                                  const uint8_t* row_active_dev,
                                  uint32_t batch,
                                  uint32_t vocab_size,
                                  void* stream,
                                  std::string& err);

}  // namespace extensa::ops
