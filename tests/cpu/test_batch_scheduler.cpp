#include "extensa/core/assert.hpp"
#include "extensa/core/batch_scheduler.hpp"
#include "extensa/core/json.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include "../support/http_test_client.hpp"
#include "../support/temp_dir.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace extensa::server {
std::pair<int32_t, double> sample_with_top_logprobs(std::vector<float>&, const SamplingParams&,
                                                    const std::vector<int32_t>&, int32_t, std::vector<int32_t>&,
                                                    std::vector<double>&, uint32_t,
                                                    std::vector<std::pair<int32_t, double>>*);
std::pair<int32_t, double> sample_with_logprob(std::vector<float>&, const SamplingParams&,
                                              const std::vector<int32_t>&, int32_t, std::vector<int32_t>&,
                                              std::vector<double>&);
}  // namespace extensa::server

namespace {

using namespace extensa;

// Engine-side slot pool that records every callback the scheduler makes.
struct SlotPool {
    std::vector<bool> used;
    uint32_t acquires{0};
    uint32_t forks{0};
    uint32_t forked_slots{0};
    uint32_t releases{0};
    bool fail_release{false};  // the engine refuses to give slots back

    explicit SlotPool(uint32_t n) : used(n, false) {}

    uint32_t in_use() const { return static_cast<uint32_t>(std::count(used.begin(), used.end(), true)); }

    bool take(uint32_t& out) {
        for (uint32_t i = 0; i < used.size(); ++i) {
            if (!used[i]) {
                used[i] = true;
                out = i;
                return true;
            }
        }
        return false;
    }

    BatchScheduler::SlotOps ops(bool with_fork = true) {
        BatchScheduler::SlotOps o;
        o.acquire_slot = [this](uint32_t& slot, std::string& err) {
            ++acquires;
            if (take(slot)) return true;
            err = "slot pool exhausted";
            return false;
        };
        if (with_fork) {
            o.fork_slots = [this](uint32_t src, uint32_t count, std::vector<uint32_t>& out, std::string& err) {
                EXTENSA_ASSERT(src < used.size() && used[src]);
                ++forks;
                out.clear();
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t s = 0;
                    if (!take(s)) {
                        err = "slot pool exhausted";
                        return false;
                    }
                    out.push_back(s);
                }
                forked_slots += count;
                return true;
            };
        }
        o.release_slot = [this](uint32_t slot, std::string& err) {
            if (fail_release) {
                err = "injected release failure";
                return false;
            }
            if (slot >= used.size() || !used[slot]) {
                err = "double release";
                return false;
            }
            used[slot] = false;
            ++releases;
            return true;
        };
        return o;
    }
};

constexpr int32_t kEos = 261;
constexpr int32_t kEot = 262;

ScheduledRequest make_req(uint32_t prompt_len, uint32_t max_new = 8, int32_t base = 1000) {
    ScheduledRequest r;
    for (uint32_t i = 0; i < prompt_len; ++i) r.prompt_tokens.push_back(base + static_cast<int32_t>(i));
    r.max_new_tokens = max_new;
    return r;
}

// Samples token `tok` for every slot that asks for logits.
BatchStepOutput sample_all(const SchedulerStepPlan& plan, int32_t tok) {
    BatchStepOutput out;
    out.sampled_tokens.assign(plan.batch.slots.size(), -1);
    for (size_t i = 0; i < plan.batch.slots.size(); ++i) {
        if (plan.batch.slots[i].compute_logits) out.sampled_tokens[i] = tok;
    }
    return out;
}

size_t index_of(const SchedulerStepPlan& plan, uint32_t req_id) {
    for (size_t i = 0; i < plan.req_ids.size(); ++i) {
        if (plan.req_ids[i] == req_id) return i;
    }
    return SIZE_MAX;
}

// Runs steps until the scheduler drains, sampling `tok` (EOS ends everything after `eos_after` steps).
uint32_t drain(BatchScheduler& sched, SlotPool& pool, BatchScheduler::SlotOps& ops, uint32_t available = 10000,
               uint32_t eos_after = 3, uint32_t max_steps = 500) {
    std::string err;
    uint32_t steps = 0;
    while (!sched.empty() && steps < max_steps) {
        EXTENSA_ASSERT_MSG(sched.admit_and_fork(ops, available, err), err.c_str());
        const auto plan = sched.build_next_step();
        EXTENSA_ASSERT_MSG(!plan.batch.empty(), "scheduler stalled with work left");
        EXTENSA_ASSERT(plan.batch.total_tokens() <= sched.policy().token_budget);
        ++steps;
        const auto out = sample_all(plan, steps >= eos_after ? kEos : 'x');
        EXTENSA_ASSERT_MSG(sched.commit_step(plan, out, ops, kEos, kEot, err), err.c_str());
    }
    EXTENSA_ASSERT(sched.empty());
    EXTENSA_ASSERT(pool.in_use() == 0u);
    return steps;
}

void test_policy_and_caps() {
    BatchPolicy hybrid{};
    hybrid.is_hybrid_gpu = true;
    hybrid.max_concurrency = 32u;
    EXTENSA_ASSERT(hybrid.effective_max_concurrency() == kMaxBatchConcurrencyHybrid);
    EXTENSA_ASSERT(BatchPolicy::elastic_expert_slots_cost(1u) == 0u);
    EXTENSA_ASSERT(BatchPolicy::elastic_expert_slots_cost(4u) == 3u * kElasticGdnExpertSlotsPerSeq);

    BatchPolicy all_vram{};
    all_vram.max_concurrency = 0u;
    EXTENSA_ASSERT(all_vram.effective_max_concurrency() == kMaxBatchConcurrencyAllVram);
    EXTENSA_ASSERT(BatchPolicy::adaptive_draft_width(1u, 8u) == 8u);
    EXTENSA_ASSERT(BatchPolicy::adaptive_draft_width(4u, 8u) == 4u);
    EXTENSA_ASSERT(BatchPolicy::adaptive_draft_width(8u, 8u) == 0u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(1u) == 0u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(2u) == 2u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(13u) == 16u);
    EXTENSA_ASSERT(BatchPolicy::select_graph_bucket(32u) == 32u);

    // Hybrid hard cap: 6 requests, plenty of expert slots -> exactly 4 admitted.
    {
        BatchScheduler sched(hybrid);
        SlotPool pool(32);
        auto ops = pool.ops();
        for (int i = 0; i < 6; ++i) sched.enqueue(make_req(16));
        std::string err;
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 100000u, err));
        EXTENSA_ASSERT(sched.active_count() == 4u && sched.queued_count() == 2u);
        EXTENSA_ASSERT(sched.elastic_reserved_expert_slots() == 3u * kElasticGdnExpertSlotsPerSeq);
        drain(sched, pool, ops);
    }

    // Elastic Tail Pool: each extra sequence costs 20 experts above the 128-slot resident floor.
    {
        BatchScheduler sched(hybrid);
        EXTENSA_ASSERT(sched.admission_cap(0u) == 1u);
        EXTENSA_ASSERT(sched.admission_cap(kElasticMinResidentExpertSlots) == 1u);
        EXTENSA_ASSERT(sched.admission_cap(kElasticMinResidentExpertSlots + 19u) == 1u);
        EXTENSA_ASSERT(sched.admission_cap(kElasticMinResidentExpertSlots + 20u) == 2u);
        EXTENSA_ASSERT(sched.admission_cap(kElasticMinResidentExpertSlots + 60u) == 4u);
        EXTENSA_ASSERT(sched.admission_cap(100000u) == 4u);
        BatchScheduler vram(all_vram);
        EXTENSA_ASSERT(vram.admission_cap(0u) == kMaxBatchConcurrencyAllVram);  // no expert cache to protect

        SlotPool pool(8);
        auto ops = pool.ops();
        for (int i = 0; i < 4; ++i) sched.enqueue(make_req(8));
        std::string err;
        EXTENSA_ASSERT(sched.admit_and_fork(ops, kElasticMinResidentExpertSlots + 45u, err));
        EXTENSA_ASSERT(sched.active_count() == 3u);  // 1 + 45/20
        // Floor respected for the admitted set.
        EXTENSA_ASSERT(kElasticMinResidentExpertSlots + 45u - sched.elastic_reserved_expert_slots() >=
                       kElasticMinResidentExpertSlots);
        drain(sched, pool, ops, kElasticMinResidentExpertSlots + 45u);
    }

    // Explicit --max-concurrency caps below the hardware limit.
    {
        BatchPolicy two{};
        two.max_concurrency = 2u;
        BatchScheduler sched(two);
        SlotPool pool(8);
        auto ops = pool.ops();
        for (int i = 0; i < 5; ++i) sched.enqueue(make_req(4));
        std::string err;
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err) && sched.active_count() == 2u);
        drain(sched, pool, ops);
        EXTENSA_ASSERT(pool.acquires == 5u && pool.releases == 5u);
    }
}

void test_chunk_boundary_yield() {
    BatchPolicy policy{};
    policy.prefill_chunk_cap = 512u;
    policy.token_budget = 2048u;
    BatchScheduler sched(policy);
    SlotPool pool(8);
    auto ops = pool.ops();
    std::string err;

    const uint32_t long_id = sched.enqueue(make_req(32768u, 4u));
    EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
    auto plan = sched.build_next_step();
    EXTENSA_ASSERT(plan.batch.slots.size() == 1u);
    EXTENSA_ASSERT(plan.batch.slots[0].kind == BatchTokenKind::PrefillChunk);
    EXTENSA_ASSERT(plan.batch.slots[0].token_count == 512u && !plan.batch.slots[0].compute_logits);
    EXTENSA_ASSERT(!plan.use_single_user_fast_path);
    EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
    EXTENSA_ASSERT(sched.find(long_id)->prefill_cursor == 512u);

    // A short turn arrives mid-32K prefill: it is served whole on the very next chunk boundary,
    // ahead of the long prompt's next chunk.
    const uint32_t short_id = sched.enqueue(make_req(100u, 4u, 5000));
    EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
    plan = sched.build_next_step();
    EXTENSA_ASSERT(plan.batch.slots.size() == 2u);
    EXTENSA_ASSERT(plan.req_ids[0] == short_id);
    EXTENSA_ASSERT(plan.batch.slots[0].token_count == 100u && plan.batch.slots[0].compute_logits);
    EXTENSA_ASSERT(plan.batch.slots[0].pos == 0 && plan.batch.token_ids[0] == 5000);
    EXTENSA_ASSERT(plan.req_ids[1] == long_id && plan.batch.slots[1].token_count == 512u);
    EXTENSA_ASSERT(plan.batch.slots[1].pos == 512 && plan.batch.slots[1].token_offset == 100u);
    EXTENSA_ASSERT(plan.batch.prefill_chunk_tokens == 612u);
    EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'y'), ops, kEos, kEot, err));
    EXTENSA_ASSERT(sched.find(short_id)->state == ScheduledReqState::Decoding);
    EXTENSA_ASSERT(sched.find(short_id)->generated_tokens.size() == 1u);  // first token after one boundary

    // Decodes lead every later step; the long prefill keeps advancing one chunk at a time.
    plan = sched.build_next_step();
    EXTENSA_ASSERT(plan.req_ids[0] == short_id && plan.batch.slots[0].kind == BatchTokenKind::Decode);
    EXTENSA_ASSERT(plan.batch.slots[0].pos == 100 && plan.batch.token_ids[0] == 'y');
    EXTENSA_ASSERT(plan.batch.active_decode_seqs == 1u && plan.batch.prefill_chunk_tokens == 512u);
    EXTENSA_ASSERT(!plan.use_single_user_fast_path);  // a prefill chunk rides along
    EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'z'), ops, kEos, kEot, err));

    // The token budget bounds a step: many long prompts each get at most one chunk.
    BatchScheduler budget(policy);
    SlotPool pool2(8);
    auto ops2 = pool2.ops();
    for (int i = 0; i < 6; ++i) budget.enqueue(make_req(4096u));
    EXTENSA_ASSERT(budget.admit_and_fork(ops2, 0u, err));
    const auto wide = budget.build_next_step();
    EXTENSA_ASSERT(wide.batch.total_tokens() == 2048u && wide.batch.slots.size() == 4u);
    drain(budget, pool2, ops2, 0u, 1000u, 200u);

    drain(sched, pool, ops, 0u, 1u, 200u);
}

void test_group_fork() {
    BatchPolicy policy{};
    policy.max_concurrency = 8u;
    std::string err;

    // n=4: one prefill of the shared prefix, then 3 forks; all four feed the last prompt token.
    {
        BatchScheduler sched(policy);
        SlotPool pool(8);
        auto ops = pool.ops();
        const auto ids = sched.enqueue_group(make_req(10u, 6u), 4u);
        EXTENSA_ASSERT(ids.size() == 4u);
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err) && sched.active_count() == 1u);
        auto plan = sched.build_next_step();
        EXTENSA_ASSERT(plan.batch.slots.size() == 1u && plan.batch.slots[0].token_count == 9u);
        EXTENSA_ASSERT(!plan.batch.slots[0].compute_logits);
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
        const auto* leader = sched.find(ids[0]);
        EXTENSA_ASSERT(leader->state == ScheduledReqState::Decoding && leader->generated_tokens.empty());
        EXTENSA_ASSERT(leader->pending_token == 1009 && leader->next_pos == 9);

        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
        EXTENSA_ASSERT(pool.acquires == 1u && pool.forks == 1u && pool.forked_slots == 3u);
        EXTENSA_ASSERT(sched.active_count() == 4u);
        plan = sched.build_next_step();
        EXTENSA_ASSERT(plan.batch.slots.size() == 4u && plan.batch.active_decode_seqs == 4u);
        EXTENSA_ASSERT(plan.batch.prefill_chunk_tokens == 0u);
        for (const auto& s : plan.batch.slots) {
            EXTENSA_ASSERT(s.kind == BatchTokenKind::Decode && s.pos == 9 && s.group_id != 0u);
            EXTENSA_ASSERT(plan.batch.token_ids[s.token_offset] == 1009);
        }
        for (size_t k = 1; k < ids.size(); ++k) {
            EXTENSA_ASSERT(sched.find(ids[k])->cached_prefix_tokens == 9u);
        }
        // Each completion samples its own first token.
        BatchStepOutput out;
        for (size_t i = 0; i < plan.batch.slots.size(); ++i) out.sampled_tokens.push_back('a' + static_cast<int32_t>(i));
        EXTENSA_ASSERT(sched.commit_step(plan, out, ops, kEos, kEot, err));
        for (size_t i = 0; i < plan.req_ids.size(); ++i) {
            EXTENSA_ASSERT(sched.find(plan.req_ids[i])->generated_tokens ==
                           std::vector<int32_t>{'a' + static_cast<int32_t>(i)});
            EXTENSA_ASSERT(sched.find(plan.req_ids[i])->next_pos == 10);
        }
        drain(sched, pool, ops);
        EXTENSA_ASSERT(pool.acquires == 1u);  // zero redundant prefill
    }

    // n=4 under a concurrency cap of 2: the leader waits at the fork point while followers fork
    // one at a time as slots free up; nothing is prefilled twice and nothing leaks.
    {
        BatchPolicy two{};
        two.max_concurrency = 2u;
        BatchScheduler sched(two);
        SlotPool pool(8);
        auto ops = pool.ops();
        const auto ids = sched.enqueue_group(make_req(6u, 2u), 4u);
        uint32_t max_active = 0;
        uint32_t steps = 0;
        while (!sched.empty() && steps < 100) {
            EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
            max_active = std::max<uint32_t>(max_active, static_cast<uint32_t>(sched.active_count()));
            const auto plan = sched.build_next_step();
            EXTENSA_ASSERT(!plan.batch.empty());
            ++steps;
            EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'q'), ops, kEos, kEot, err));
        }
        EXTENSA_ASSERT(sched.empty() && pool.in_use() == 0u);
        EXTENSA_ASSERT(max_active == 2u);
        EXTENSA_ASSERT(pool.acquires == 1u && pool.forked_slots == 3u);
        for (const auto id : ids) {
            EXTENSA_ASSERT(sched.find(id)->state == ScheduledReqState::Finished);
            EXTENSA_ASSERT(sched.find(id)->generated_tokens.size() == 2u);
            EXTENSA_ASSERT(sched.forget(id));
        }
        EXTENSA_ASSERT(sched.find(ids[0]) == nullptr);
    }

    // No fork support (or hybrid C=1): followers fall back to their own full prefill.
    {
        BatchScheduler sched(policy);
        SlotPool pool(8);
        auto ops = pool.ops(/*with_fork=*/false);
        sched.enqueue_group(make_req(5u, 2u), 3u);
        drain(sched, pool, ops);
        EXTENSA_ASSERT(pool.acquires == 3u && pool.forks == 0u);
    }
    {
        BatchPolicy hybrid{};
        hybrid.is_hybrid_gpu = true;
        BatchScheduler sched(hybrid);
        SlotPool pool(8);
        auto ops = pool.ops();
        sched.enqueue_group(make_req(5u, 2u), 3u);
        drain(sched, pool, ops, /*available=*/0u);  // Elastic cap 1
        EXTENSA_ASSERT(pool.acquires == 3u && pool.forks == 0u);
    }

    // One-token group prompt: nothing to prefill before the fork point.
    {
        BatchScheduler sched(policy);
        SlotPool pool(8);
        auto ops = pool.ops();
        const auto ids = sched.enqueue_group(make_req(1u, 2u), 2u);
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
        EXTENSA_ASSERT(sched.find(ids[0])->state == ScheduledReqState::Decoding);
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err) && sched.active_count() == 2u);
        drain(sched, pool, ops);
    }

    // Failed fork returns partial slots and reports the error.
    {
        BatchScheduler sched(policy);
        SlotPool pool(2);
        auto ops = pool.ops();
        sched.enqueue_group(make_req(4u, 2u), 4u);
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
        auto plan = sched.build_next_step();
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
        // Concurrency allows 3 forks but the engine has 1 free slot.
        EXTENSA_ASSERT(!sched.admit_and_fork(ops, 0u, err) && !err.empty());
        EXTENSA_ASSERT(pool.in_use() == 1u);  // only the leader
        err.clear();
    }
}

void test_cancel_and_finish() {
    BatchPolicy policy{};
    policy.max_concurrency = 8u;
    std::string err;

    // Cancel the leader mid-prefill: unforked followers go with it and every slot returns.
    {
        BatchScheduler sched(policy);
        SlotPool pool(8);
        auto ops = pool.ops();
        policy.prefill_chunk_cap = 128u;
        sched.set_policy(policy);
        const auto ids = sched.enqueue_group(make_req(1000u, 4u), 3u);
        const uint32_t other = sched.enqueue(make_req(8u, 50u));
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err) && sched.active_count() == 2u);
        auto plan = sched.build_next_step();
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
        EXTENSA_ASSERT(sched.cancel(ids[0]));
        for (const auto id : ids) EXTENSA_ASSERT(sched.find(id)->state == ScheduledReqState::Cancelled);
        EXTENSA_ASSERT(sched.release_finished(ops, err));
        EXTENSA_ASSERT(pool.in_use() == 1u && sched.active_count() == 1u);
        for (const auto id : ids) EXTENSA_ASSERT(sched.forget(id));
        EXTENSA_ASSERT(!sched.forget(other));  // still running

        // Stop sequence: finish() ends a running request as Finished.
        EXTENSA_ASSERT(sched.finish(other));
        EXTENSA_ASSERT(!sched.cancel(other));  // finished requests stay finished
        EXTENSA_ASSERT(sched.release_finished(ops, err) && pool.in_use() == 0u && sched.empty());
        EXTENSA_ASSERT(sched.forget(other));
        EXTENSA_ASSERT(!sched.cancel(12345u) && !sched.finish(12345u));
        policy.prefill_chunk_cap = kDefaultPrefillChunkTokens;
    }

    // Cancel a decoding follower and a queued request mid-flight.
    {
        BatchPolicy three{};
        three.max_concurrency = 3u;
        BatchScheduler sched(three);
        SlotPool pool(8);
        auto ops = pool.ops();
        const auto ids = sched.enqueue_group(make_req(4u, 100u), 3u);
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
        auto plan = sched.build_next_step();
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err) && sched.active_count() == 3u);
        const uint32_t queued = sched.enqueue(make_req(4u, 100u));
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err) && sched.queued_count() == 1u);  // cap full
        EXTENSA_ASSERT(sched.cancel(ids[1]));
        EXTENSA_ASSERT(sched.cancel(queued) && sched.queued_count() == 0u);
        EXTENSA_ASSERT(sched.find(queued)->slot_id == UINT32_MAX);
        plan = sched.build_next_step();
        EXTENSA_ASSERT(index_of(plan, ids[1]) == SIZE_MAX);  // cancelled, never stepped again
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
        EXTENSA_ASSERT(pool.in_use() == 2u);
        // Client disconnect between build and commit: the result is dropped, the slot freed.
        plan = sched.build_next_step();
        EXTENSA_ASSERT(sched.cancel(ids[2]));
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
        EXTENSA_ASSERT(sched.find(ids[2])->generated_tokens.size() == 1u && pool.in_use() == 1u);
        EXTENSA_ASSERT(sched.cancel(ids[0]) && sched.release_finished(ops, err));
        EXTENSA_ASSERT(sched.empty() && pool.in_use() == 0u && pool.releases == pool.acquires + pool.forked_slots);
    }

    // EOT and max_new_tokens end a request; a malformed engine result is rejected untouched.
    {
        BatchScheduler sched(policy);
        SlotPool pool(4);
        auto ops = pool.ops();
        const uint32_t a = sched.enqueue(make_req(3u, 2u));
        const uint32_t b = sched.enqueue(make_req(3u, 50u));
        EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
        auto plan = sched.build_next_step();
        BatchStepOutput bad;
        bad.sampled_tokens = {'x'};  // one result for two slots
        EXTENSA_ASSERT(!sched.commit_step(plan, bad, ops, kEos, kEot, err) && !err.empty());
        EXTENSA_ASSERT(sched.find(a)->prefill_cursor == 0u);
        err.clear();
        BatchStepOutput out;
        out.sampled_tokens = {'x', kEot};
        EXTENSA_ASSERT(sched.commit_step(plan, out, ops, kEos, kEot, err));
        EXTENSA_ASSERT(sched.find(b)->state == ScheduledReqState::Finished);
        plan = sched.build_next_step();
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'y'), ops, kEos, kEot, err));
        EXTENSA_ASSERT(sched.find(a)->state == ScheduledReqState::Finished);  // max_new_tokens = 2
        EXTENSA_ASSERT(sched.empty() && pool.in_use() == 0u);
    }
}

void test_single_user_fast_path() {
    RaggedBatchDesc single;
    BatchSlotDesc s0{};
    s0.kind = BatchTokenKind::Decode;
    s0.token_count = 1u;
    single.slots.push_back(s0);
    single.token_ids.push_back(42);
    single.active_decode_seqs = 1u;
    EXTENSA_ASSERT(single.is_single_decode_fast_path());

    BatchScheduler sched{};
    SlotPool pool(4);
    auto ops = pool.ops();
    std::string err;
    sched.enqueue(make_req(20u, 20u));
    EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
    auto plan = sched.build_next_step();
    EXTENSA_ASSERT(!plan.use_single_user_fast_path);  // prefill
    EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
    for (int i = 0; i < 3; ++i) {
        plan = sched.build_next_step();
        EXTENSA_ASSERT(plan.use_single_user_fast_path);  // exactly one decode, no prefill: C=1 path
        EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
    }
    sched.enqueue(make_req(20u, 20u));
    EXTENSA_ASSERT(sched.admit_and_fork(ops, 0u, err));
    plan = sched.build_next_step();
    EXTENSA_ASSERT(!plan.use_single_user_fast_path);  // decode + prefill chunk
    EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
    plan = sched.build_next_step();
    EXTENSA_ASSERT(!plan.use_single_user_fast_path && plan.batch.active_decode_seqs == 2u);
    EXTENSA_ASSERT(sched.commit_step(plan, sample_all(plan, kEos), ops, kEos, kEot, err));
    EXTENSA_ASSERT(sched.empty() && pool.in_use() == 0u);
}

// ---------------------------------------------------------------------------------------------
// Live HTTP: a mock multi-slot engine behind run_openai_server.

// Deterministic mock model: the next token depends only on the request seed and the tokens the
// request generated so far, so a request gives the same text alone or inside any batch.
int32_t mock_next_token(uint64_t seed, const int32_t* gen, uint32_t n) {
    const uint32_t len = seed >= 1000u ? 1000000u : 6u + static_cast<uint32_t>(seed % 3u);
    if (n >= len) return kEos;
    if (n == 2u) return 267;  // </think>
    uint64_t h = seed * 7u + n * 3u;
    for (uint32_t i = 0; i < n; ++i) h += static_cast<uint32_t>(gen[i]);
    return 'a' + static_cast<int32_t>(h % 26u);
}
// The sampled logprob and top_logprobs (single-user traced path) describe one distribution: the
// post-penalty logits, untempered when greedy, tempered and truncated when sampling.
void test_sampled_logprob_consistency() {
    using extensa::server::sample_with_logprob;
    using extensa::server::sample_with_top_logprobs;
    const std::vector<float> raw{2.0f, 3.0f, 1.0f, 2.5f, -1.0f, 0.5f};
    std::vector<int32_t> ids;
    std::vector<double> mass;
    std::vector<std::pair<int32_t, double>> top;
    const auto check_top = [&](const std::pair<int32_t, double>& s, size_t max_len) {
        EXTENSA_ASSERT(!top.empty() && top.size() <= max_len);
        double sum = 0.0;
        bool found = false;
        for (size_t i = 0; i < top.size(); ++i) {
            EXTENSA_ASSERT(top[i].second <= 0.0);
            if (i > 0) EXTENSA_ASSERT(top[i - 1].second >= top[i].second);
            sum += std::exp(top[i].second);
            if (top[i].first == s.first) {
                EXTENSA_ASSERT(top[i].second == s.second);
                found = true;
            }
        }
        EXTENSA_ASSERT(sum <= 1.0 + 1e-12);
        return found;
    };

    // Greedy with repetition penalty: token 1 (3.0 -> 3.0/1.5 = 2.0) drops below token 3 (2.5).
    SamplingParams greedy;
    greedy.temperature = 0;
    greedy.repetition_penalty = 1.5f;
    const std::vector<int32_t> history{1};
    auto logits = raw;
    const auto g = sample_with_top_logprobs(logits, greedy, history, -1, ids, mass, 3, &top);
    EXTENSA_ASSERT(g.first == 3 && top[0].first == 3 && top[0].second == g.second);
    double z = 0.0;
    for (size_t i = 0; i < raw.size(); ++i) z += std::exp(static_cast<double>(i == 1 ? raw[i] / 1.5f : raw[i]));
    EXTENSA_ASSERT(std::abs(g.second - (2.5 - std::log(z))) < 1e-9 && g.second < 0.0);
    EXTENSA_ASSERT(check_top(g, 3u));
    // Ties break to the lower id: tokens 0 and 1 both sit at 2.0 after the penalty.
    EXTENSA_ASSERT(top[1].first == 0 && top[2].first == 1 && top[1].second == top[2].second);
    // A blocked token is never listed.
    logits = raw;
    const auto b = sample_with_top_logprobs(logits, greedy, history, 3, ids, mass, 6, &top);
    EXTENSA_ASSERT(b.first == 0 && check_top(b, 5u));
    for (const auto& entry : top) EXTENSA_ASSERT(entry.first != 3);

    // Sampling with top_k/top_p truncation: the listed tokens are the truncated support, and the
    // sampled token is always among them with exactly its sampled logprob.
    SamplingParams sp;
    sp.temperature = 0.7f;
    sp.top_k = 3;
    sp.top_p = 0.9f;
    sp.repetition_penalty = 1.2f;
    for (uint64_t seed = 0; seed < 32; ++seed) {
        sp.seed = seed;
        logits = raw;
        const auto s = sample_with_top_logprobs(logits, sp, history, -1, ids, mass, 5, &top);
        EXTENSA_ASSERT(s.first >= 0 && check_top(s, 3u));
        // Same draw and logprob as the untraced sampler.
        logits = raw;
        const auto plain = sample_with_logprob(logits, sp, history, -1, ids, mass);
        EXTENSA_ASSERT(plain.first == s.first && plain.second == s.second);
    }
    // Untruncated sampling lists the whole support, so the probabilities sum to 1.
    sp.top_k = 0;
    sp.top_p = 1.0f;
    logits = raw;
    const auto full = sample_with_top_logprobs(logits, sp, history, -1, ids, mass, 6, &top);
    EXTENSA_ASSERT(check_top(full, 6u) && top.size() == 6u);
    double sum = 0.0;
    for (const auto& entry : top) sum += std::exp(entry.second);
    EXTENSA_ASSERT(std::abs(sum - 1.0) < 1e-9);
}

// A prefill is never left out of more than kPrefillStarveSteps steps in a row, even while a
// steady stream of short turns alone would fill every step's token budget.
void test_prefill_starvation_guard() {
    BatchPolicy policy{};
    policy.prefill_chunk_cap = 256u;
    policy.token_budget = 512u;
    BatchScheduler sched(policy);
    SlotPool pool(16);
    auto ops = pool.ops();
    std::string err;

    const uint32_t long_id = sched.enqueue(make_req(4096u, 1u));
    std::vector<uint32_t> shorts;
    uint32_t gap = 0, max_gap = 0, starved_steps = 0, steps = 0;
    while (sched.find(long_id)->state == ScheduledReqState::Queued ||
           sched.find(long_id)->state == ScheduledReqState::Prefilling) {
        EXTENSA_ASSERT(++steps < 200u);
        // Keep four 128-token turns (512 tokens) waiting: alone they fill every step's budget.
        std::erase_if(shorts, [&](uint32_t id) {
            const auto* r = sched.find(id);
            return r == nullptr || r->state == ScheduledReqState::Finished;
        });
        while (shorts.size() < 4u) shorts.push_back(sched.enqueue(make_req(128u, 1u, 7000)));
        EXTENSA_ASSERT_MSG(sched.admit_and_fork(ops, 10000u, err), err.c_str());
        const auto plan = sched.build_next_step();
        EXTENSA_ASSERT(plan.batch.total_tokens() <= policy.token_budget);
        const size_t at = index_of(plan, long_id);
        if (at == SIZE_MAX) {
            max_gap = std::max(max_gap, ++gap);
        } else {
            // A starved prefill gets one full chunk, ahead of every short prefill.
            if (gap >= kPrefillStarveSteps) {
                EXTENSA_ASSERT(at == 0u && plan.batch.slots[at].token_count == policy.prefill_chunk_cap);
                ++starved_steps;
            }
            gap = 0;
        }
        EXTENSA_ASSERT_MSG(sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err), err.c_str());
        if (at != SIZE_MAX) EXTENSA_ASSERT(sched.find(long_id)->prefill_skips == 0u);
    }
    EXTENSA_ASSERT(sched.find(long_id)->state == ScheduledReqState::Finished);
    // The short turns really did fill the budget: the long prompt only ran through the guard.
    EXTENSA_ASSERT(max_gap == kPrefillStarveSteps && starved_steps > 0u);
    for (const uint32_t id : shorts) (void) sched.cancel(id);
    EXTENSA_ASSERT(sched.release_finished(ops, err));
    drain(sched, pool, ops, 10000u, 1u, 200u);
}

// A slot the engine refuses to release stays tracked (never silently leaked or reused), and the
// request can be released and forgotten once the engine cooperates again.
void test_release_failure_keeps_slot() {
    BatchPolicy policy{};
    BatchScheduler sched(policy);
    SlotPool pool(4);
    auto ops = pool.ops();
    std::string err;

    const uint32_t a = sched.enqueue(make_req(8u, 1u));
    const uint32_t b = sched.enqueue(make_req(8u, 4u, 3000));
    EXTENSA_ASSERT(sched.admit_and_fork(ops, 10000u, err));
    auto plan = sched.build_next_step();
    EXTENSA_ASSERT(plan.batch.slots.size() == 2u);
    const uint32_t a_slot = sched.find(a)->slot_id;
    pool.fail_release = true;
    // `a` finishes on its first token (max_new_tokens 1), but its slot cannot be released.
    EXTENSA_ASSERT(!sched.commit_step(plan, sample_all(plan, 'x'), ops, kEos, kEot, err));
    EXTENSA_ASSERT(err == "injected release failure");
    EXTENSA_ASSERT(sched.find(a)->state == ScheduledReqState::Finished);
    EXTENSA_ASSERT(sched.find(a)->slot_id == a_slot && pool.used[a_slot]);
    EXTENSA_ASSERT(sched.active_count() == 2u);  // still counts against the concurrency cap
    EXTENSA_ASSERT(!sched.forget(a));
    EXTENSA_ASSERT(pool.releases == 0u);

    // Every retry reports the failure and keeps the slot; admission does not paper over it.
    err.clear();
    EXTENSA_ASSERT(!sched.release_finished(ops, err) && !err.empty());
    err.clear();
    EXTENSA_ASSERT(!sched.admit_and_fork(ops, 10000u, err) && !err.empty());
    EXTENSA_ASSERT(sched.find(a)->slot_id == a_slot);
    // A finished request with a stuck slot is never scheduled again.
    plan = sched.build_next_step();
    EXTENSA_ASSERT(index_of(plan, a) == SIZE_MAX && index_of(plan, b) != SIZE_MAX);

    pool.fail_release = false;
    err.clear();
    EXTENSA_ASSERT(sched.release_finished(ops, err) && err.empty());
    EXTENSA_ASSERT(sched.find(a)->slot_id == UINT32_MAX && !pool.used[a_slot] && pool.releases == 1u);
    EXTENSA_ASSERT(sched.forget(a) && sched.find(a) == nullptr);
    EXTENSA_ASSERT(sched.active_count() == 1u);
    drain(sched, pool, ops, 10000u, 1u, 50u);
}

struct MockBatchEngine {
    std::mutex mu;
    uint32_t max_conc{8};
    std::vector<int32_t> slot_len;  // -1 = free
    std::atomic<int> acquires{0}, forks{0}, releases{0}, steps{0}, prefill_tokens{0}, pos_errors{0};
    std::atomic<int> serial_prefills{0};
    std::atomic<bool> gate_first_step{false}, gate_open{false}, fail_acquire{false};
    std::atomic<bool> fail_release{false};
    std::atomic<int> resets{0};
    std::atomic<int> step_sleep_ms{0};
    // Single-user path state.
    int32_t cur_pos{0};
    uint64_t serial_seed{0};

    MockBatchEngine() : slot_len(8, -1) {}

    int in_use() {
        std::lock_guard<std::mutex> lk(mu);
        return static_cast<int>(std::count_if(slot_len.begin(), slot_len.end(), [](int32_t v) { return v >= 0; }));
    }
};

extensa::server::ServeEngine make_mock_batch_engine(MockBatchEngine* state) {
    using namespace extensa::server;
    ServeEngine e{};
    e.ctx = state;
    e.max_ctx_fn = [](const void*) -> uint32_t { return 4096u; };
    e.current_pos_fn = [](const void* p) -> int32_t { return static_cast<const MockBatchEngine*>(p)->cur_pos; };
    e.active_expert_slots_fn = [](const void*) -> uint32_t { return 512u; };
    e.has_drafter_fn = [](const void*) -> bool { return false; };
    e.get_stats_fn = [](const void*) -> ServeEngineStats { return {}; };
    e.is_cuda_healthy_fn = [](const void*) -> bool { return true; };
    e.reset_fn = [](void* p, std::string&) -> bool {
        static_cast<MockBatchEngine*>(p)->resets.fetch_add(1);
        static_cast<MockBatchEngine*>(p)->cur_pos = 0;
        return true;
    };
    e.prefill_cached_fn = [](void* p, const std::vector<int32_t>& ids, uint32_t& cached, std::string&, uint32_t,
                             const std::vector<uint32_t>&, CancelCheck, bool*) -> bool {
        auto* m = static_cast<MockBatchEngine*>(p);
        m->serial_prefills.fetch_add(1);
        m->cur_pos = static_cast<int32_t>(ids.size());
        cached = 0;
        return true;
    };
    e.forward_token_fn = [](void* p, int32_t, bool, std::string&) -> bool {
        static_cast<MockBatchEngine*>(p)->cur_pos += 1;
        return true;
    };
    e.sample_next_fn = [](void*, const SamplingParams& sp, const std::vector<int32_t>& recent, int32_t& out,
                          std::string&, const JsonGrammarRunner*, ToolChoiceRunner*) -> bool {
        out = mock_next_token(sp.seed, recent.data(), static_cast<uint32_t>(recent.size()));
        return true;
    };
    e.max_concurrency_fn = [](const void* p) -> uint32_t { return static_cast<const MockBatchEngine*>(p)->max_conc; };
    e.batch_acquire_slot_fn = [](void* p, uint32_t& slot, std::string& err) -> bool {
        auto* m = static_cast<MockBatchEngine*>(p);
        if (m->fail_acquire.load()) {
            err = "batch slots not implemented";
            return false;
        }
        std::lock_guard<std::mutex> lk(m->mu);
        for (uint32_t i = 0; i < m->slot_len.size(); ++i) {
            if (m->slot_len[i] < 0) {
                m->slot_len[i] = 0;
                slot = i;
                m->acquires.fetch_add(1);
                return true;
            }
        }
        err = "no free slot";
        return false;
    };
    e.batch_fork_fn = [](void* p, uint32_t src, uint32_t count, std::vector<uint32_t>& out, std::string& err) -> bool {
        auto* m = static_cast<MockBatchEngine*>(p);
        std::lock_guard<std::mutex> lk(m->mu);
        m->forks.fetch_add(1);
        out.clear();
        for (uint32_t i = 0; i < m->slot_len.size() && out.size() < count; ++i) {
            if (m->slot_len[i] < 0) {
                m->slot_len[i] = m->slot_len[src];  // share the prefix state
                out.push_back(i);
            }
        }
        if (out.size() != count) err = "no free slot to fork";
        return out.size() == count;
    };
    e.batch_release_slot_fn = [](void* p, uint32_t slot, std::string& err) -> bool {
        auto* m = static_cast<MockBatchEngine*>(p);
        if (m->fail_release.load()) {
            err = "injected release failure";
            return false;
        }
        std::lock_guard<std::mutex> lk(m->mu);
        if (slot >= m->slot_len.size() || m->slot_len[slot] < 0) {
            err = "bad release";
            return false;
        }
        m->slot_len[slot] = -1;
        m->releases.fetch_add(1);
        return true;
    };
    e.batch_step_fn = [](void* p, const RaggedBatchDesc& b, BatchStepOutput& out, std::string& err) -> bool {
        auto* m = static_cast<MockBatchEngine*>(p);
        if (m->steps.fetch_add(1) == 0 && m->gate_first_step.load()) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!m->gate_open.load() && std::chrono::steady_clock::now() < until) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (const int ms = m->step_sleep_ms.load(); ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        std::lock_guard<std::mutex> lk(m->mu);
        out.sampled_tokens.assign(b.slots.size(), -1);
        out.sampled_logprobs.assign(b.slots.size(), 0.0f);
        out.top_logprobs.assign(b.slots.size(), {});
        for (size_t i = 0; i < b.slots.size(); ++i) {
            const auto& s = b.slots[i];
            if (s.slot_id >= m->slot_len.size() || m->slot_len[s.slot_id] < 0) {
                err = "step on a free slot";
                return false;
            }
            if (s.pos != m->slot_len[s.slot_id]) m->pos_errors.fetch_add(1);
            m->slot_len[s.slot_id] += static_cast<int32_t>(s.token_count);
            if (s.kind == BatchTokenKind::PrefillChunk) m->prefill_tokens.fetch_add(static_cast<int>(s.token_count));
            if (!s.compute_logits) continue;
            const auto* sp = static_cast<const SamplingParams*>(s.sampling_handle);
            const int32_t tok = mock_next_token(sp ? sp->seed : 0u, s.recent_tokens, s.recent_tokens_len);
            out.sampled_tokens[i] = tok;
            out.sampled_logprobs[i] = -0.25f;
            for (uint32_t k = 0; k < out.top_logprobs_k; ++k) {
                out.top_logprobs[i].emplace_back(tok + static_cast<int32_t>(k), -0.25f - static_cast<float>(k));
            }
        }
        return true;
    };
    return e;
}

void make_synthetic_tokenizer(const std::filesystem::path& dir, extensa::tokenizer::TiktokenTokenizer& tok) {
    const auto b64 = [](const uint8_t* data, size_t len) {
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        for (size_t i = 0; i < len; i += 3u) {
            const uint32_t b0 = data[i];
            const uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
            const uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
            const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
            out.push_back(kTab[(tri >> 18) & 63u]);
            out.push_back(kTab[(tri >> 12) & 63u]);
            out.push_back((i + 1u < len) ? kTab[(tri >> 6) & 63u] : '=');
            out.push_back((i + 2u < len) ? kTab[tri & 63u] : '=');
        }
        return out;
    };
    {
        std::ofstream mf(dir / "tiktoken.model", std::ios::binary);
        for (int b = 0; b < 256; ++b) {
            const uint8_t ch = static_cast<uint8_t>(b);
            mf << b64(&ch, 1u) << ' ' << b << '\n';
        }
        std::ofstream cf(dir / "tokenizer_config.json", std::ios::binary);
        cf << R"({"added_tokens_decoder": {
  "260": {"content": "<|im_start|>", "special": true},
  "261": {"content": "<|im_end|>", "special": true},
  "262": {"content": "<|endoftext|>", "special": true},
  "266": {"content": "<think>", "special": true},
  "267": {"content": "</think>", "special": true}
}})";
    }
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(dir.string(), err), err.c_str());
    EXTENSA_ASSERT(tok.eos_token_id() == kEos);
}

std::string expected_text(uint64_t seed, bool reasoning) {
    std::vector<int32_t> gen;
    std::string text;
    for (;;) {
        const int32_t t = mock_next_token(seed, gen.data(), static_cast<uint32_t>(gen.size()));
        if (t == kEos) break;
        const bool in_reasoning = gen.size() < 2u;
        gen.push_back(t);
        if (t == 267) continue;
        if (in_reasoning == reasoning) text.push_back(static_cast<char>(t));
    }
    return text;
}

void test_http_continuous_batching() {
    using namespace extensa::server;
    using extensa::tests::http_body_of;
    const extensa::tests::TempDir temp("extensa-batch-http-test");
    extensa::tokenizer::TiktokenTokenizer tok;
    make_synthetic_tokenizer(temp.path(), tok);

    MockBatchEngine mock;
    ServeEngine eng = make_mock_batch_engine(&mock);
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_ctx = 4096;
    cfg.default_effort = "high";
    cfg.max_concurrency = 8;

    std::mutex port_mu;
    std::condition_variable port_cv;
    uint16_t port = 0;
    ServerHooks hooks;
    hooks.ensure_awake = [&](std::string&) -> ServeEngine* { return &eng; };
    hooks.is_awake = [] { return true; };
    hooks.peek_engine = [&]() -> ServeEngine* { return &eng; };
    hooks.on_listening = [&](uint16_t p) {
        {
            std::lock_guard<std::mutex> lk(port_mu);
            port = p;
        }
        port_cv.notify_all();
    };
    std::string srv_err;
    int srv_rc = -1;
    std::thread srv([&] { srv_rc = run_openai_server(hooks, tok, cfg, srv_err); });
    {
        std::unique_lock<std::mutex> lk(port_mu);
        EXTENSA_ASSERT(port_cv.wait_for(lk, std::chrono::seconds(5), [&] { return port != 0; }));
    }
    auto request = [&](const std::string& body) {
        return "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
               "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    };
    auto post = [&](const std::string& body) { return extensa::tests::send_loopback_http(port, request(body)); };
    auto chat_body = [](uint64_t seed, const std::string& extra = {}) {
        return R"({"model":"m","max_tokens":64,"seed":)" + std::to_string(seed) +
               R"(,"messages":[{"role":"user","content":"hello )" + std::to_string(seed) + "\"}]" + extra + "}";
    };
    auto wait_until = [](auto pred, int timeout_ms = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (!pred() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return pred();
    };

    // 1. A lone n=1 request keeps the untouched single-user path: no batch call at all.
    const auto solo = extensa::json::parse(http_body_of(post(chat_body(11))));
    EXTENSA_ASSERT(solo.ok);
    const auto& solo_msg = *solo.value.get("choices")->as_array()[0].get("message");
    const std::string solo_content = solo_msg.get("content")->as_string();
    EXTENSA_ASSERT(solo_content == expected_text(11, false));
    EXTENSA_ASSERT(solo_msg.get("reasoning_content")->as_string() == expected_text(11, true));
    EXTENSA_ASSERT(mock.steps.load() == 0 && mock.acquires.load() == 0 && mock.serial_prefills.load() == 1);

    // 2. n=2 opens a batch; three peers arrive while its first step runs and join it.
    mock.gate_first_step = true;
    std::string resp_a, resp_b, resp_c, resp_d;
    std::thread ta([&] { resp_a = post(chat_body(5, R"(,"n":2)")); });
    EXTENSA_ASSERT(wait_until([&] { return mock.steps.load() >= 1; }));
    std::thread tb([&] { resp_b = post(chat_body(11, R"(,"logprobs":true,"top_logprobs":2)")); });
    std::thread tc([&] { resp_c = post(chat_body(12, R"(,"stream":true)")); });
    std::thread td([&] { resp_d = post(chat_body(13, R"(,"logprobs":true)")); });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    mock.gate_open = true;
    ta.join();
    tb.join();
    tc.join();
    td.join();

    // All four requests were served by batch steps: one acquire each, one fork for n=2.
    EXTENSA_ASSERT(mock.serial_prefills.load() == 1);
    EXTENSA_ASSERT(mock.acquires.load() == 4 && mock.forks.load() == 1);
    EXTENSA_ASSERT(wait_until([&] { return mock.in_use() == 0; }));
    EXTENSA_ASSERT(mock.releases.load() == 5 && mock.pos_errors.load() == 0);

    const auto a = extensa::json::parse(http_body_of(resp_a));
    EXTENSA_ASSERT(a.ok);
    const auto& a_choices = a.value.get("choices")->as_array();
    EXTENSA_ASSERT(a_choices.size() == 2u);
    for (uint32_t i = 0; i < 2; ++i) {
        EXTENSA_ASSERT(a_choices[i].get("index")->as_i64() == i);
        EXTENSA_ASSERT(a_choices[i].get("finish_reason")->as_string() == "stop");
        EXTENSA_ASSERT(a_choices[i].get("message")->get("content")->as_string() == expected_text(5 + i, false));
    }
    EXTENSA_ASSERT(a_choices[0].get("message")->get("content")->as_string() !=
                   a_choices[1].get("message")->get("content")->as_string());

    // C=1 vs batched identity, and OpenAI logprobs in the shape batch_identity.py parses.
    const auto b = extensa::json::parse(http_body_of(resp_b));
    EXTENSA_ASSERT(b.ok);
    const auto& b_choice = b.value.get("choices")->as_array()[0];
    EXTENSA_ASSERT(b_choice.get("message")->get("content")->as_string() == solo_content);
    const auto& content = b_choice.get("logprobs")->get("content")->as_array();
    EXTENSA_ASSERT(content.size() == 9u);  // seed 11: 8 tokens, then <|im_end|>
    for (const auto& t : content) {
        EXTENSA_ASSERT(t.get("token_id")->is_int() && t.get("token")->is_string());
        EXTENSA_ASSERT(t.get("logprob")->as_f64() == -0.25);
        const auto& top = t.get("top_logprobs")->as_array();
        EXTENSA_ASSERT(top.size() == 2u);
        EXTENSA_ASSERT(top[0].get("token_id")->as_i64() == t.get("token_id")->as_i64());
        EXTENSA_ASSERT(top[1].get("logprob")->as_f64() == -1.25 && top[1].get("token")->is_string());
    }
    EXTENSA_ASSERT(b.value.get("usage")->get("completion_tokens")->as_i64() == 9);

    const auto d = extensa::json::parse(http_body_of(resp_d));
    EXTENSA_ASSERT(d.ok);
    const auto& d_lp = d.value.get("choices")->as_array()[0].get("logprobs")->get("content")->as_array();
    EXTENSA_ASSERT(!d_lp.empty() && d_lp[0].get("top_logprobs")->as_array().empty());

    // Streaming in a batch: role chunk, deltas, one final chunk with usage, [DONE].
    EXTENSA_ASSERT(resp_c.find("text/event-stream") != std::string::npos);
    EXTENSA_ASSERT(resp_c.find(R"("delta":{"role":"assistant"})") != std::string::npos);
    EXTENSA_ASSERT(resp_c.find(R"("finish_reason":"stop"}],"usage")") != std::string::npos);
    EXTENSA_ASSERT(resp_c.find("data: [DONE]") != std::string::npos);
    std::string streamed;
    for (size_t pos = 0; (pos = resp_c.find("\"content\":\"", pos)) != std::string::npos;) {
        pos += 11;
        streamed += resp_c.substr(pos, resp_c.find('"', pos) - pos);
    }
    EXTENSA_ASSERT(streamed == expected_text(12, false));

    // 3. Mid-flight disconnect: a long n=3 stream is abandoned and every slot comes back.
    {
        mock.step_sleep_ms = 2;
        const int releases0 = mock.releases.load();
        {
            extensa::tests::LoopbackHttpClient client(port);
            client.send(request(chat_body(5000, R"(,"n":3,"stream":true,"max_tokens":4000)")));
            char buf[256];
            EXTENSA_ASSERT(client.read_some(buf, sizeof(buf)) > 0);
            EXTENSA_ASSERT(wait_until([&] { return mock.in_use() == 3; }));
        }  // closes the socket
        EXTENSA_ASSERT(wait_until([&] { return mock.in_use() == 0; }));
        EXTENSA_ASSERT(mock.releases.load() == releases0 + 3);
        mock.step_sleep_ms = 0;
    }

    // 4. Validation: n and top_logprobs bounds.
    EXTENSA_ASSERT(post(chat_body(1, R"(,"n":0)")).find(" 400 ") != std::string::npos);
    EXTENSA_ASSERT(post(chat_body(1, R"(,"n":33)")).find(" 400 ") != std::string::npos);
    EXTENSA_ASSERT(post(chat_body(1, R"(,"top_logprobs":3)")).find(" 400 ") != std::string::npos);
    EXTENSA_ASSERT(post(chat_body(1, R"(,"logprobs":true,"top_logprobs":21)")).find(" 400 ") != std::string::npos);

    // 5. The engine refuses to release a finished slot: the session fails the batch once with a
    //    500 instead of retrying forever, resets the engine, and the server keeps serving.
    {
        mock.fail_release = true;
        const int resets0 = mock.resets.load();
        const std::string failed = post(chat_body(31, R"(,"n":2)"));
        EXTENSA_ASSERT(failed.find(" 500 ") != std::string::npos);
        EXTENSA_ASSERT(failed.find("injected release failure") != std::string::npos);
        mock.fail_release = false;
        const auto solo2 = extensa::json::parse(http_body_of(post(chat_body(11))));
        EXTENSA_ASSERT(solo2.ok);
        EXTENSA_ASSERT(solo2.value.get("choices")->as_array()[0].get("message")->get("content")->as_string() ==
                       solo_content);
        EXTENSA_ASSERT(mock.resets.load() > resets0);
        const auto again = extensa::json::parse(http_body_of(post(chat_body(31, R"(,"n":2)"))));
        EXTENSA_ASSERT(again.ok && again.value.get("choices")->as_array().size() == 2u);
    }

    // 6. An engine that advertises batching but cannot hand out a slot: the request is served on
    //    the serial path instead (n=2 as two single-user runs), and the loop stays serial after.
    {
        mock.fail_acquire = true;
        const int prefills0 = mock.serial_prefills.load();
        const int steps0 = mock.steps.load();
        for (int round = 0; round < 2; ++round) {
            const auto r = extensa::json::parse(http_body_of(post(chat_body(21, R"(,"n":2)"))));
            EXTENSA_ASSERT(r.ok);
            const auto& ch = r.value.get("choices")->as_array();
            EXTENSA_ASSERT(ch.size() == 2u);
            for (uint32_t i = 0; i < 2; ++i) {
                EXTENSA_ASSERT(ch[i].get("index")->as_i64() == i);
                EXTENSA_ASSERT(ch[i].get("message")->get("content")->as_string() == expected_text(21 + i, false));
            }
        }
        EXTENSA_ASSERT(mock.serial_prefills.load() == prefills0 + 4 && mock.steps.load() == steps0);
        // Streaming n=2 on the serial path: per-choice finish chunks, then usage, then [DONE].
        const std::string s2 = post(chat_body(21, R"(,"n":2,"stream":true)"));
        EXTENSA_ASSERT(s2.find(R"("index":1,"delta":{"role":"assistant"})") != std::string::npos);
        EXTENSA_ASSERT(s2.find(R"("index":0,"delta":{},"finish_reason":"stop")") != std::string::npos);
        EXTENSA_ASSERT(s2.find(R"("choices":[],"usage")") != std::string::npos);
        EXTENSA_ASSERT(s2.find("data: [DONE]") != std::string::npos);
    }

    extensa::server::request_server_stop();
    srv.join();
    EXTENSA_ASSERT_MSG(srv_rc == 0, srv_err.c_str());
}

}  // namespace

void test_batch_scheduler() {
    test_policy_and_caps();
    test_chunk_boundary_yield();
    test_group_fork();
    test_cancel_and_finish();
    test_single_user_fast_path();
    test_sampled_logprob_consistency();
    test_prefill_starvation_guard();
    test_release_failure_keeps_slot();
    test_http_continuous_batching();
    std::printf("[PASS] batch_scheduler (caps, elastic pool, chunk yield, n=K fork, cancel, C=1 path, "
                "logprob consistency, starvation guard, release failure, HTTP batch)\n");
}
