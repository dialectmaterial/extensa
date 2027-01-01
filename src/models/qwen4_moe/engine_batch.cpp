#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

namespace extensa::models::qwen4_moe {

uint32_t Qwen4Engine::max_concurrency() const noexcept {
    if (shared_.w == nullptr) return 1u;
    const bool all_vram = active_expert_slots_ >= Qwen4A3BShape::kTotalExperts &&
                          shared_.w->sc6_outlier_count == 0u;
    BatchPolicy pol{};
    pol.is_hybrid_gpu = !all_vram;
    if (shared_.cfg.max_concurrency_override > 0) {
        pol.max_concurrency = static_cast<uint32_t>(shared_.cfg.max_concurrency_override);
    } else {
        pol.max_concurrency = 0u;
    }
    return pol.effective_max_concurrency();
}

bool Qwen4Engine::batch_acquire_slot(uint32_t& out_slot_id, std::string& err) {
    assert_gpu_owner_thread();
    out_slot_id = 0u;
    err = "Qwen4Engine::batch_acquire_slot: not yet implemented";
    return false;
}

bool Qwen4Engine::batch_fork(uint32_t /*src_slot_id*/,
                             uint32_t /*count*/,
                             std::vector<uint32_t>& out_slot_ids,
                             std::string& err) {
    assert_gpu_owner_thread();
    out_slot_ids.clear();
    err = "Qwen4Engine::batch_fork: not yet implemented";
    return false;
}

bool Qwen4Engine::batch_step(const RaggedBatchDesc& batch, BatchStepOutput& out, std::string& err) {
    assert_gpu_owner_thread();
    out.sampled_tokens.clear();
    out.sampled_logprobs.clear();
    out.top_logprobs.clear();
    if (batch.empty()) return true;

    // Hard Wave B0 invariant: C=1 pure decode bypasses batch packing and enters the untouched
    // single-user fast path (forward_token / forward_token_and_sample).
    if (batch.is_single_decode_fast_path() && batch.slots[0].slot_id == 0u) {
        const BatchSlotDesc& s = batch.slots[0];
        const SamplingParams default_sp{};
        const SamplingParams& sp =
            s.sampling_handle ? *static_cast<const SamplingParams*>(s.sampling_handle) : default_sp;
        std::vector<int32_t> recent;
        if (s.recent_tokens != nullptr && s.recent_tokens_len > 0u) {
            recent.assign(s.recent_tokens, s.recent_tokens + s.recent_tokens_len);
        }
        int32_t tok = -1;
        if (!forward_token_and_sample(batch.token_ids[s.token_offset], sp, recent, tok, err,
                                      static_cast<const server::JsonGrammarRunner*>(s.grammar_handle),
                                      static_cast<server::ToolChoiceRunner*>(s.tool_choice_handle))) {
            return false;
        }
        out.sampled_tokens.push_back(tok);
        return true;
    }

    err = "Qwen4Engine::batch_step: multi-slot execution not yet implemented";
    return false;
}

bool Qwen4Engine::batch_release_slot(uint32_t /*slot_id*/, std::string& err) {
    assert_gpu_owner_thread();
    err = "Qwen4Engine::batch_release_slot: not yet implemented";
    return false;
}

bool Qwen4Engine::lora_hotswap(const LoraSwapRequest& req, LoraSwapResult& out, std::string& err) {
    assert_gpu_owner_thread();
    if (shared_.w == nullptr) {
        err = "Qwen4Engine::lora_hotswap: engine not initialized";
        return false;
    }
    if (!sync_commit_stream(err)) return false;
    if (!cuda_stream_sync(dev_.stream, err)) return false;
    dev_.decode_graphs.invalidate_graphs();
    clear_prefix_cache(/*clear_disk=*/false);
    return shared_.w->hotswap_lora(req, out, dev_.stream, err);
}

}  // namespace extensa::models::qwen4_moe
