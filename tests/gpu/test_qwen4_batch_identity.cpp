#include "extensa/core/assert.hpp"
#include "extensa/core/batch_types.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"

#include <cstdio>

void test_qwen4_batch_identity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    Qwen4Engine eng;
    EXTENSA_ASSERT(eng.max_concurrency() == 1u);

    std::printf("[PASS] qwen4_batch_identity (contract baseline)\n");
}
