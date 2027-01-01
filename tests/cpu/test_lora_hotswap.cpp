#include "extensa/core/assert.hpp"
#include "extensa/core/batch_types.hpp"
#include "extensa/server/http_server.hpp"

#include <cstdio>

void test_lora_hotswap() {
    using namespace extensa;
    using namespace extensa::server;

    ServerConfig cfg{};
    EXTENSA_ASSERT(!cfg.lora_hotswap);  // Opt-in by default (zero extra pinned RAM during normal --lora chat).

    LoraSwapRequest req{};
    req.adapter_dir = "/tmp/adapter";
    req.scale = 0.75f;
    LoraSwapResult res{};
    EXTENSA_ASSERT(req.scale == 0.75f && res.swapped_tensors == 0u);

    std::printf("[PASS] lora_hotswap (contract baseline)\n");
}
