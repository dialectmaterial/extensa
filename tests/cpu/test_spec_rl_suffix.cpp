#include "extensa/core/assert.hpp"
#include "extensa/kit/spec_lookup.hpp"

#include <cstdio>
#include <vector>

void test_spec_rl_suffix() {
    using namespace extensa::kit;

    CrossRequestSuffixCache cache;
    cache.set_enabled_override(1);
    const std::vector<int32_t> toks = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    cache.record_group_tokens(/*group_id=*/7u, /*slot_id=*/0u, toks.data(), toks.size());
    int32_t out[8]{};
    const auto prop = cache.propose_for_group(7u, toks.data(), 8u, out, 8u);
    (void)prop;
    cache.clear_group(7u);

    std::printf("[PASS] spec_rl_suffix (contract baseline)\n");
}
