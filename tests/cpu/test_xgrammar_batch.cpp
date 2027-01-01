#include "extensa/core/assert.hpp"
#include "extensa/ops/grammar_mask.hpp"
#include "extensa/server/json_grammar.hpp"

#include <cstdio>

void test_xgrammar_batch() {
    using namespace extensa::ops;

    EXTENSA_ASSERT(grammar_bitmask_words(0u) == 0u);
    EXTENSA_ASSERT(grammar_bitmask_words(1u) == 1u);
    EXTENSA_ASSERT(grammar_bitmask_words(32u) == 1u);
    EXTENSA_ASSERT(grammar_bitmask_words(33u) == 2u);
    EXTENSA_ASSERT(grammar_bitmask_words(248320u) == 7760u);

    std::printf("[PASS] xgrammar_batch (contract baseline)\n");
}
