#include "extensa/core/assert.hpp"
#include "extensa/core/batch_scheduler.hpp"

#include <cstdio>

void test_batch_scheduler() {
    using namespace extensa;

    // Hardware physics guardrails: hybrid hard-capped at C<=4, all-VRAM up to C<=32, 0 extra slots at C=1.
    BatchPolicy hybrid{};
    hybrid.is_hybrid_gpu = true;
    hybrid.max_concurrency = 32u;
    EXTENSA_ASSERT(hybrid.effective_max_concurrency() == kMaxBatchConcurrencyHybrid);
    EXTENSA_ASSERT(BatchPolicy::elastic_expert_slots_cost(1u) == 0u);
    EXTENSA_ASSERT(BatchPolicy::elastic_expert_slots_cost(4u) == 3u * kElasticGdnExpertSlotsPerSeq);

    BatchPolicy all_vram{};
    all_vram.is_hybrid_gpu = false;
    all_vram.max_concurrency = 0u;
    EXTENSA_ASSERT(all_vram.effective_max_concurrency() == kMaxBatchConcurrencyAllVram);
    EXTENSA_ASSERT(BatchPolicy::adaptive_draft_width(1u, 8u) == 8u);
    EXTENSA_ASSERT(BatchPolicy::adaptive_draft_width(4u, 8u) == 4u);
    EXTENSA_ASSERT(BatchPolicy::adaptive_draft_width(8u, 8u) == 0u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(1u) == 0u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(2u) == 2u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(13u) == 16u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(32u) == 32u);

    // Single-user C=1 fast-path invariant check.
    RaggedBatchDesc single;
    BatchSlotDesc s0{};
    s0.slot_id = 0u;
    s0.kind = BatchTokenKind::Decode;
    s0.token_offset = 0u;
    s0.token_count = 1u;
    single.slots.push_back(s0);
    single.token_ids.push_back(42);
    single.active_decode_seqs = 1u;
    single.prefill_chunk_tokens = 0u;
    EXTENSA_ASSERT(single.is_single_decode_fast_path());

    BatchScheduler sched(hybrid);
    ScheduledRequest r{};
    r.prompt_tokens = {1, 2, 3};
    const auto ids = sched.enqueue_group(std::move(r), 3u);
    EXTENSA_ASSERT(ids.size() == 3u);
    EXTENSA_ASSERT(sched.find(ids[0]) != nullptr && sched.find(ids[0])->group_n == 3u);
    EXTENSA_ASSERT(sched.cancel(ids[2]));
    EXTENSA_ASSERT(sched.find(ids[2])->state == ScheduledReqState::Cancelled);

    std::printf("[PASS] batch_scheduler (contract baseline)\n");
}
