#include "extensa/core/batch_scheduler.hpp"

#include <algorithm>
#include <utility>

namespace extensa {

BatchScheduler::BatchScheduler(BatchPolicy policy) : policy_(policy) {}

void BatchScheduler::set_policy(BatchPolicy policy) noexcept {
    policy_ = policy;
}

uint32_t BatchScheduler::enqueue(ScheduledRequest req) {
    const uint32_t id = next_req_id_++;
    req.req_id = id;
    req.state = ScheduledReqState::Queued;
    req.slot_id = UINT32_MAX;
    reqs_.emplace(id, std::move(req));
    queued_ids_.push_back(id);
    return id;
}

std::vector<uint32_t> BatchScheduler::enqueue_group(ScheduledRequest leader_req, uint32_t n_completions) {
    const uint32_t count = std::max<uint32_t>(1u, n_completions);
    if (count == 1u) {
        leader_req.group_id = 0u;
        leader_req.group_n = 1u;
        return {enqueue(std::move(leader_req))};
    }
    const uint32_t gid = next_group_id_++;
    std::vector<uint32_t> ids;
    ids.reserve(count);
    ScheduledRequest leader = std::move(leader_req);
    leader.group_id = gid;
    leader.group_n = count;
    const uint32_t leader_id = enqueue(leader);
    ids.push_back(leader_id);
    auto& followers = pending_group_followers_[leader_id];
    followers.reserve(count - 1u);
    for (uint32_t k = 1u; k < count; ++k) {
        ScheduledRequest f = leader;
        f.req_id = next_req_id_++;
        f.state = ScheduledReqState::Queued;
        f.slot_id = UINT32_MAX;
        const uint32_t fid = f.req_id;
        reqs_.emplace(fid, std::move(f));
        followers.push_back(fid);
        ids.push_back(fid);
    }
    return ids;
}

bool BatchScheduler::cancel(uint32_t req_id) {
    auto it = reqs_.find(req_id);
    if (it == reqs_.end()) return false;
    it->second.state = ScheduledReqState::Cancelled;
    return true;
}

bool BatchScheduler::admit_and_fork(const SlotOps& ops, uint32_t /*available_expert_slots*/, std::string& err) {
    if (!ops.acquire_slot) {
        err = "BatchScheduler::admit_and_fork: acquire_slot callback not set";
        return false;
    }
    // Stub implementation replaced by continuous-batching scheduler worker.
    return true;
}

SchedulerStepPlan BatchScheduler::build_next_step() {
    SchedulerStepPlan plan;
    // Stub implementation replaced by continuous-batching scheduler worker.
    plan.use_single_user_fast_path = plan.batch.is_single_decode_fast_path();
    return plan;
}

bool BatchScheduler::commit_step(const SchedulerStepPlan& /*plan*/,
                                 const BatchStepOutput& /*out*/,
                                 const SlotOps& /*ops*/,
                                 int32_t /*eos_id*/,
                                 int32_t /*eot_id*/,
                                 std::string& /*err*/) {
    return true;
}

bool BatchScheduler::release_finished(const SlotOps& /*ops*/, std::string& /*err*/) {
    return true;
}

const ScheduledRequest* BatchScheduler::find(uint32_t req_id) const {
    const auto it = reqs_.find(req_id);
    return it == reqs_.end() ? nullptr : &it->second;
}

ScheduledRequest* BatchScheduler::find_mut(uint32_t req_id) {
    const auto it = reqs_.find(req_id);
    return it == reqs_.end() ? nullptr : &it->second;
}

}  // namespace extensa
