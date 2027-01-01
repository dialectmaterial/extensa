#include "extensa/core/batch_scheduler.hpp"

#include <algorithm>
#include <utility>

namespace extensa {

// n=K group fork: the leader prefills every prompt token except the last one and then waits,
// holding the shared prefix, until each follower has forked its slot. All K sequences then feed
// the last prompt token as their first decode step, so every completion samples its own first
// token from the shared prefix with zero redundant prefill.

BatchScheduler::BatchScheduler(BatchPolicy policy) : policy_(policy) {}

void BatchScheduler::set_policy(BatchPolicy policy) noexcept {
    policy_ = policy;
}

uint32_t BatchScheduler::enqueue(ScheduledRequest req) {
    const uint32_t id = next_req_id_++;
    req.req_id = id;
    req.state = ScheduledReqState::Queued;
    req.slot_id = UINT32_MAX;
    req.prefill_cursor = std::min<uint32_t>(req.prefill_cursor, static_cast<uint32_t>(req.prompt_tokens.size()));
    req.max_new_tokens = std::max<uint32_t>(1u, req.max_new_tokens);
    req.generated_tokens.clear();
    req.pending_token = -1;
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
        ScheduledRequest f = reqs_.at(leader_id);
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

bool BatchScheduler::has_pending_followers(uint32_t req_id) const {
    return pending_group_followers_.contains(req_id);
}

// A leader with followers still to fork stops one token short of the prompt end.
uint32_t BatchScheduler::prefill_target(const ScheduledRequest& r) const {
    const auto n = static_cast<uint32_t>(r.prompt_tokens.size());
    return has_pending_followers(r.req_id) ? n - 1u : n;
}

// Followers that cannot fork are prefilled on their own, after the requests already queued.
void BatchScheduler::serialize_followers(uint32_t leader_id) {
    const auto group = pending_group_followers_.find(leader_id);
    if (group == pending_group_followers_.end()) return;
    for (const uint32_t id : group->second) queued_ids_.push_back(id);
    pending_group_followers_.erase(group);
}

bool BatchScheduler::cancel(uint32_t req_id) {
    auto it = reqs_.find(req_id);
    if (it == reqs_.end()) return false;
    auto& r = it->second;
    if (r.state == ScheduledReqState::Finished) return false;
    r.state = ScheduledReqState::Cancelled;
    std::erase(queued_ids_, req_id);
    if (auto group = pending_group_followers_.find(req_id); group != pending_group_followers_.end()) {
        for (const uint32_t id : group->second) reqs_.at(id).state = ScheduledReqState::Cancelled;
        pending_group_followers_.erase(group);
    }
    for (auto& [leader, pending] : pending_group_followers_) std::erase(pending, req_id);
    std::erase_if(pending_group_followers_, [](const auto& entry) { return entry.second.empty(); });
    return true;
}

bool BatchScheduler::finish(uint32_t req_id) {
    auto* r = find_mut(req_id);
    if (r == nullptr || (r->state != ScheduledReqState::Prefilling && r->state != ScheduledReqState::Decoding)) {
        return false;
    }
    r->state = ScheduledReqState::Finished;
    return true;
}

bool BatchScheduler::forget(uint32_t req_id) {
    const auto it = reqs_.find(req_id);
    if (it == reqs_.end()) return false;
    const auto& r = it->second;
    if ((r.state != ScheduledReqState::Finished && r.state != ScheduledReqState::Cancelled) ||
        r.slot_id != UINT32_MAX) {
        return false;
    }
    reqs_.erase(it);
    return true;
}

uint32_t BatchScheduler::admission_cap(uint32_t available_expert_slots) const noexcept {
    uint32_t cap = policy_.effective_max_concurrency();
    if (policy_.is_hybrid_gpu) {
        // Each sequence beyond the first costs kElasticGdnExpertSlotsPerSeq cached experts.
        const uint32_t spare = available_expert_slots > kElasticMinResidentExpertSlots
                                   ? available_expert_slots - kElasticMinResidentExpertSlots
                                   : 0u;
        cap = std::min(cap, 1u + spare / kElasticGdnExpertSlotsPerSeq);
    }
    return std::max(cap, 1u);
}

bool BatchScheduler::admit_and_fork(const SlotOps& ops, uint32_t available_expert_slots, std::string& err) {
    if (!release_finished(ops, err)) return false;
    const uint32_t cap = admission_cap(available_expert_slots);

    // 1. Fork followers of every leader that holds its shared prefix. Forks come before new
    //    admissions so a waiting leader is never starved of slots.
    for (size_t i = 0; i < active_ids_.size(); ++i) {
        const uint32_t leader_id = active_ids_[i];
        const auto& leader = reqs_.at(leader_id);
        if (leader.state != ScheduledReqState::Decoding || !has_pending_followers(leader_id)) continue;
        if (cap <= 1u || !ops.fork_slots) {
            serialize_followers(leader_id);
            continue;
        }
        if (active_ids_.size() >= cap) break;
        auto& pending = pending_group_followers_.at(leader_id);
        const auto count = static_cast<uint32_t>(std::min<size_t>(pending.size(), cap - active_ids_.size()));
        std::vector<uint32_t> slots;
        if (!ops.fork_slots(leader.slot_id, count, slots, err) || slots.size() != count) {
            std::string ignored;
            for (const uint32_t slot : slots) {
                if (ops.release_slot) (void) ops.release_slot(slot, ignored);
            }
            if (err.empty()) err = "batch fork returned " + std::to_string(slots.size()) + " of " +
                                   std::to_string(count) + " slots";
            return false;
        }
        for (uint32_t j = 0; j < count; ++j) {
            auto& dst = reqs_.at(pending[j]);
            dst.slot_id = slots[j];
            dst.prefill_cursor = leader.prefill_cursor;
            dst.cached_prefix_tokens = leader.prefill_cursor;
            dst.pending_token = leader.pending_token;
            dst.next_pos = leader.next_pos;
            dst.generated_tokens.clear();
            dst.state = ScheduledReqState::Decoding;
            active_ids_.push_back(dst.req_id);
        }
        pending.erase(pending.begin(), pending.begin() + count);
        if (pending.empty()) pending_group_followers_.erase(leader_id);
    }

    // 2. Every slot held by a waiting leader and none free: nothing could ever run again.
    //    Let the first leader decode and prefill its followers one by one instead.
    if (!active_ids_.empty() && active_ids_.size() >= cap &&
        std::all_of(active_ids_.begin(), active_ids_.end(), [&](uint32_t id) {
            return reqs_.at(id).state == ScheduledReqState::Decoding && has_pending_followers(id);
        })) {
        serialize_followers(active_ids_.front());
    }

    // 3. Admit queued requests, short turns first so they overtake long multi-chunk prefills.
    const auto is_short = [&](uint32_t id) {
        const auto& r = reqs_.at(id);
        return r.priority_short || r.prompt_tokens.size() <= size_t(r.prefill_cursor) + policy_.prefill_chunk_cap;
    };
    const auto is_waiting_leader = [&](uint32_t id) { return has_pending_followers(id); };
    while (!queued_ids_.empty() && active_ids_.size() < cap) {
        auto it = std::find_if(queued_ids_.begin(), queued_ids_.end(), is_short);
        if (it == queued_ids_.end()) it = queued_ids_.begin();
        auto& r = reqs_.at(*it);
        // Keep the last slot free for forks while another leader is waiting for one.
        if (cap > 1u && active_ids_.size() + 1u == cap && is_waiting_leader(r.req_id) &&
            std::any_of(active_ids_.begin(), active_ids_.end(), is_waiting_leader)) {
            break;
        }
        if (r.prompt_tokens.empty() || r.prefill_cursor > prefill_target(r)) {
            err = "scheduled request " + std::to_string(r.req_id) + " has no prompt left to prefill";
            return false;
        }
        if (!ops.acquire_slot) {
            err = "BatchScheduler::admit_and_fork: acquire_slot callback not set";
            return false;
        }
        uint32_t slot = UINT32_MAX;
        if (!ops.acquire_slot(slot, err)) return false;
        r.slot_id = slot;
        if (r.prefill_cursor == prefill_target(r)) {
            // One-token group prompt: nothing to prefill before the fork point.
            r.state = ScheduledReqState::Decoding;
            r.pending_token = r.prompt_tokens[r.prefill_cursor];
            r.next_pos = static_cast<int32_t>(r.prefill_cursor);
        } else {
            r.state = ScheduledReqState::Prefilling;
        }
        active_ids_.push_back(r.req_id);
        queued_ids_.erase(it);
    }
    return true;
}

SchedulerStepPlan BatchScheduler::build_next_step() {
    SchedulerStepPlan plan;
    auto& batch = plan.batch;
    // Pass 0: running decodes. Pass 1: starved prefills (skipped kPrefillStarveSteps steps in a
    // row), one chunk each. Pass 2: short prefills. Pass 3: long prefills, one chunk each.
    for (int pass = 0; pass < 4; ++pass) {
        for (const uint32_t id : active_ids_) {
            if (batch.total_tokens() >= policy_.token_budget) break;
            const auto& r = reqs_.at(id);
            const bool decode = r.state == ScheduledReqState::Decoding;
            if (!decode && r.state != ScheduledReqState::Prefilling) continue;
            if (decode && has_pending_followers(id)) continue;  // holds the shared prefix for forks
            const uint32_t target = prefill_target(r);
            const uint32_t left = decode ? 0u : target - r.prefill_cursor;
            const bool starved = r.prefill_skips >= kPrefillStarveSteps;
            const bool short_turn = r.priority_short || left <= policy_.prefill_chunk_cap;
            const int want = decode ? 0 : (starved ? 1 : (short_turn ? 2 : 3));
            if (want != pass) continue;

            BatchSlotDesc s{};
            s.slot_id = r.slot_id;
            s.req_id = id;
            s.group_id = r.group_id;
            s.rope_delta = r.rope_delta;
            s.token_offset = batch.total_tokens();
            s.recent_tokens = r.generated_tokens.data();
            s.recent_tokens_len = static_cast<uint32_t>(r.generated_tokens.size());
            s.grammar_handle = r.grammar_handle;
            s.sampling_handle = r.sampling_handle;
            s.tool_choice_handle = r.tool_choice_handle;
            s.want_logprobs = r.want_logprobs || r.top_logprobs_k > 0u;
            if (decode) {
                s.kind = BatchTokenKind::Decode;
                s.pos = r.next_pos;
                s.token_count = 1u;
                s.compute_logits = true;
                batch.token_ids.push_back(r.pending_token);
                ++batch.active_decode_seqs;
            } else {
                s.kind = BatchTokenKind::PrefillChunk;
                s.pos = static_cast<int32_t>(r.prefill_cursor);
                s.token_count = std::min({left, policy_.prefill_chunk_cap, policy_.token_budget - s.token_offset});
                // A waiting leader never samples: its last prompt token becomes the first decode.
                s.compute_logits = s.token_count == left && target == r.prompt_tokens.size();
                const auto first = r.prompt_tokens.begin() + r.prefill_cursor;
                batch.token_ids.insert(batch.token_ids.end(), first, first + s.token_count);
                batch.prefill_chunk_tokens += s.token_count;
            }
            batch.slots.push_back(s);
            plan.req_ids.push_back(id);
        }
    }
    plan.use_single_user_fast_path = batch.is_single_decode_fast_path();
    return plan;
}

bool BatchScheduler::commit_step(const SchedulerStepPlan& plan,
                                 const BatchStepOutput& out,
                                 const SlotOps& ops,
                                 int32_t eos_id,
                                 int32_t eot_id,
                                 std::string& err) {
    // Validate everything before mutating anything.
    for (size_t i = 0; i < plan.batch.slots.size(); ++i) {
        const auto& s = plan.batch.slots[i];
        const auto* r = find(s.req_id);
        if (r == nullptr || r->slot_id != s.slot_id) {
            err = "batch step result names an unknown request or slot";
            return false;
        }
        if (s.compute_logits && (out.sampled_tokens.size() <= i || out.sampled_tokens[i] < 0)) {
            err = "batch step returned no sampled token for request " + std::to_string(s.req_id);
            return false;
        }
    }
    const auto sample = [&](ScheduledRequest& r, int32_t tok) {
        r.pending_token = tok;
        r.generated_tokens.push_back(tok);
        r.state = (tok == eos_id || tok == eot_id || r.generated_tokens.size() >= r.max_new_tokens)
                      ? ScheduledReqState::Finished
                      : ScheduledReqState::Decoding;
    };
    // Starvation guard bookkeeping: every prefill left out of this step waits one step longer.
    for (const uint32_t id : active_ids_) {
        auto& r = reqs_.at(id);
        if (r.state != ScheduledReqState::Prefilling) continue;
        const bool scheduled = std::find(plan.req_ids.begin(), plan.req_ids.end(), id) != plan.req_ids.end();
        r.prefill_skips = scheduled ? 0u : r.prefill_skips + 1u;
    }
    for (size_t i = 0; i < plan.batch.slots.size(); ++i) {
        const auto& s = plan.batch.slots[i];
        auto& r = reqs_.at(s.req_id);
        if (r.state == ScheduledReqState::Cancelled || r.state == ScheduledReqState::Finished) continue;
        if (s.kind == BatchTokenKind::Decode) {
            r.next_pos += 1;
            sample(r, out.sampled_tokens[i]);
            continue;
        }
        r.prefill_cursor += s.token_count;
        if (r.prefill_cursor < prefill_target(r)) continue;
        r.next_pos = static_cast<int32_t>(r.prefill_cursor);
        if (s.compute_logits) {
            sample(r, out.sampled_tokens[i]);
        } else {
            // Leader at the fork point: the last prompt token waits as the first decode input.
            // (If its followers were cancelled meanwhile, the target moved to the prompt end and
            // the `continue` above schedules one more prefill token instead.)
            r.pending_token = r.prompt_tokens[r.prefill_cursor];
            r.state = ScheduledReqState::Decoding;
        }
    }
    return release_finished(ops, err);
}

bool BatchScheduler::release_finished(const SlotOps& ops, std::string& err) {
    bool ok = true;
    for (auto it = active_ids_.begin(); it != active_ids_.end();) {
        auto& r = reqs_.at(*it);
        if (r.state != ScheduledReqState::Finished && r.state != ScheduledReqState::Cancelled) {
            ++it;
            continue;
        }
        if (auto group = pending_group_followers_.find(r.req_id); group != pending_group_followers_.end()) {
            // Cannot happen through the public API, but never orphan followers.
            for (const uint32_t id : group->second) queued_ids_.push_back(id);
            pending_group_followers_.erase(group);
        }
        std::string release_err;
        bool released = false;
        if (!ops.release_slot) {
            release_err = "BatchScheduler::release_finished: release_slot callback not set";
        } else {
            released = ops.release_slot(r.slot_id, release_err);
            if (!released && release_err.empty()) release_err = "failed to release slot " + std::to_string(r.slot_id);
        }
        if (!released) {
            // Keep the slot tracked: the engine still owns it, and the caller decides how to recover.
            if (ok) err = std::move(release_err);
            ok = false;
            ++it;
            continue;
        }
        r.slot_id = UINT32_MAX;
        it = active_ids_.erase(it);
    }
    return ok;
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
