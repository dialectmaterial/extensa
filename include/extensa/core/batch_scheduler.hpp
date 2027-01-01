#pragma once

#include "extensa/core/batch_types.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace extensa {

// Elastic Tail Pool floor: admission on hybrid GPUs never lets GDN state slots push the resident
// MoE expert cache below this many slots.
inline constexpr uint32_t kElasticMinResidentExpertSlots = 128u;
// A prefill left out of this many committed steps in a row gets one chunk ahead of new short
// prefills (active decodes still go first), so a stream of short turns cannot starve it.
inline constexpr uint32_t kPrefillStarveSteps = 4u;

enum class ScheduledReqState : uint8_t {
    Queued = 0,
    Prefilling,
    Decoding,
    Finished,
    Cancelled,
};

struct ScheduledRequest {
    uint32_t req_id{0};
    uint32_t group_id{0};               // Shared group ID for n=K forks (0 = standalone)
    uint32_t group_n{1};                // Requested completion count (n=K; 1 = standalone)
    uint32_t slot_id{UINT32_MAX};       // Engine slot index once admitted (UINT32_MAX = unassigned)
    ScheduledReqState state{ScheduledReqState::Queued};
    std::vector<int32_t> prompt_tokens;
    uint32_t prefill_cursor{0};         // Prompt tokens already prefilled
    uint32_t cached_prefix_tokens{0};   // Prefix tokens skipped via RadixPrefixCache or group fork
    std::vector<int32_t> generated_tokens;
    uint32_t max_new_tokens{256};
    int32_t pending_token{-1};          // Next decode token to feed
    int32_t next_pos{0};                // Sequence position of pending_token
    int32_t rope_delta{0};
    bool priority_short{false};         // Eligible for chunk-boundary preemption under long prefill
    uint32_t prefill_skips{0};          // Consecutive committed steps this prefill was left out of
    bool want_logprobs{false};
    uint32_t top_logprobs_k{0};
    const void* grammar_handle{nullptr};
    const void* sampling_handle{nullptr};
    void* tool_choice_handle{nullptr};
    void* user_ctx{nullptr};
};

struct SchedulerStepPlan {
    RaggedBatchDesc batch;
    std::vector<uint32_t> req_ids;      // Parallel to batch.slots
    bool use_single_user_fast_path{false};
};

// Unified token-budget continuous-batching scheduler:
// - Hard-caps active concurrency via BatchPolicy::effective_max_concurrency() (C<=32 all-VRAM, C<=4 hybrid).
// - Enforces Elastic Tail Pool expert-slot reservations (20 expert slots per extra GDN slot on hybrid, 0 at C=1).
// - Yields long prefills at chunk boundaries (default 512 tokens) so short turns and active decodes run (<0.2s TTFT).
// - Supports one-prefill n=K group fork so RL rollouts prefill a shared prompt once and fork K-1 sibling slots.
class BatchScheduler {
public:
    struct SlotOps {
        std::function<bool(uint32_t& out_slot, std::string& err)> acquire_slot;
        std::function<bool(uint32_t src_slot, uint32_t count, std::vector<uint32_t>& out_slots, std::string& err)> fork_slots;
        std::function<bool(uint32_t slot_id, std::string& err)> release_slot;
    };

    explicit BatchScheduler(BatchPolicy policy = {});

    const BatchPolicy& policy() const noexcept { return policy_; }
    void set_policy(BatchPolicy policy) noexcept;

    uint32_t enqueue(ScheduledRequest req);
    std::vector<uint32_t> enqueue_group(ScheduledRequest leader_req, uint32_t n_completions);
    // Client gone: drops a queued request, or marks an active one so its slot is released next.
    // Cancelling a group leader also cancels the followers that have not forked yet.
    bool cancel(uint32_t req_id);
    // Ends an active request early (e.g. on a stop sequence) as Finished.
    bool finish(uint32_t req_id);
    // Forgets a Finished/Cancelled request whose slot is released. Returns false otherwise.
    bool forget(uint32_t req_id);

    // Active-sequence cap after the hardware cap and the hybrid Elastic Tail Pool reservation.
    uint32_t admission_cap(uint32_t available_expert_slots) const noexcept;

    bool admit_and_fork(const SlotOps& ops, uint32_t available_expert_slots, std::string& err);
    SchedulerStepPlan build_next_step();
    bool commit_step(const SchedulerStepPlan& plan,
                     const BatchStepOutput& out,
                     const SlotOps& ops,
                     int32_t eos_id,
                     int32_t eot_id,
                     std::string& err);
    // Releases the slots of finished and cancelled requests. A slot whose release fails stays
    // tracked (the engine still owns it) and the call returns false with err set.
    bool release_finished(const SlotOps& ops, std::string& err);

    const ScheduledRequest* find(uint32_t req_id) const;
    ScheduledRequest* find_mut(uint32_t req_id);

    size_t queued_count() const noexcept { return queued_ids_.size(); }
    size_t active_count() const noexcept { return active_ids_.size(); }
    bool empty() const noexcept { return queued_ids_.empty() && active_ids_.empty(); }
    uint32_t elastic_reserved_expert_slots() const noexcept {
        return policy_.is_hybrid_gpu ? BatchPolicy::elastic_expert_slots_cost(static_cast<uint32_t>(active_ids_.size()))
                                     : 0u;
    }

private:
    bool has_pending_followers(uint32_t req_id) const;
    uint32_t prefill_target(const ScheduledRequest& r) const;
    void serialize_followers(uint32_t leader_id);

    BatchPolicy policy_{};
    uint32_t next_req_id_{1u};
    uint32_t next_group_id_{1u};
    std::unordered_map<uint32_t, ScheduledRequest> reqs_;
    std::deque<uint32_t> queued_ids_;
    std::vector<uint32_t> active_ids_;
    std::unordered_map<uint32_t, std::vector<uint32_t>> pending_group_followers_;
};

}  // namespace extensa
