// Module: Qwen4Engine speculative decoding orchestration (DFlash2/SAM drafting, verification, rollback).
// Siblings: engine_decode.cpp (core decode forward); shared header: engine_internal.hpp.
// Entry points: Qwen4Engine::{speculative_step,rollback_verify_state}.
// Targets: greedy & stochastic Block Verification, adaptive SAM-skip, reanchor, and suffix-cache drafting.

#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {

namespace {

template <typename EngineT>
constexpr size_t gpu_pen_unique_cap() {
    if constexpr (requires { EngineT::kMaxGpuPenUnique; }) {
        return EngineT::kMaxGpuPenUnique;
    } else {
        return 16384u;
    }
}

}  // namespace

bool Qwen4Engine::rollback_verify_state(uint32_t accepted,
                                        int32_t base_pos,
                                        int32_t base_prev1,
                                        int32_t base_prev2,
                                        size_t base_hist_size,
                                        const int32_t* verify_ids,
                                        void* target_stream,
                                        std::string& err) {
    // 1. Pre-verify 30-layer GDN states, GDN conv histories, and PLE history are immutable & committed directly!
    // 2. Restore ONLY the 15 KB QSA idx_tail from post-(accepted-1) snapshot (~0.001 ms!)
    if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[accepted - 1u], idx_tail_total_bytes_,
                             target_stream, err))
        return false;

    // 3. Rewind host position, history & n-gram predecessors
    pos_ = base_pos + static_cast<int32_t>(accepted);
    history_tokens_.resize(base_hist_size + accepted);
    prev_tok1_ = base_prev1;
    prev_tok2_ = base_prev2;
    for (uint32_t t = 0; t < accepted; ++t) {
        prev_tok2_ = prev_tok1_;
        prev_tok1_ = verify_ids[t];
    }
    return true;
}

bool Qwen4Engine::speculative_step(int32_t anchor_tok,
                                   uint32_t max_new_tokens,
                                   const SamplingParams& params,
                                   const std::vector<int32_t>& recent_tokens,
                                   std::vector<int32_t>& out_tokens,
                                   std::string& err,
                                   server::JsonGrammarRunner* grammar,
                                   server::ToolChoiceRunner* tool_choice) {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;
    out_tokens.clear();
    if (max_new_tokens == 0) return true;

    // Cross-request suffix cache lifecycle: flush previous request's generated output on reset/rewind.
    if (suffix_req_last_pos_ >= 0 && pos_ < suffix_req_last_pos_ && !suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        suffix_req_last_pos_ = -1;
    }
    if (suffix_req_buf_.empty() && anchor_tok >= 0 &&
        anchor_tok != S::kEosTokenId && anchor_tok != S::kEotTokenId) {
        suffix_req_buf_.push_back(anchor_tok);
    }

    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    const bool constrained_active = grammar_active || tc_active;
    int32_t wait_think_end = -1;
    if (grammar != nullptr && !grammar->is_active()) {
        wait_think_end = grammar->activate_after_tok();
    } else if (tool_choice != nullptr && !tool_choice->is_active() && tool_choice->is_constraining()) {
        wait_think_end = tool_choice->activate_after_tok();
    }

    // If structured JSON schema just finished on `anchor_tok`, terminate immediately with EOS (0 ms!).
    if (grammar_active && grammar->is_complete()) {
        out_tokens.push_back(S::kEosTokenId);
        return true;
    }

    // Fallback to single-token decode if no drafter, only 1 token left, or near context limit
    if (!has_drafter() || max_new_tokens <= 1u || pos_ + 2 > static_cast<int32_t>(max_ctx_)) {
        if (!forward_token(anchor_tok, /*compute_logits=*/true, err)) return false;
        int32_t next_tok = -1;
        if (!sample_next(params, recent_tokens, next_tok, err, grammar, tool_choice)) return false;
        out_tokens.push_back(next_tok);
        return true;
    }

    const uint32_t B = std::min<uint32_t>(drafter_->block_size(), spec_window_);
    const uint32_t rem_ctx = static_cast<uint32_t>(max_ctx_ - static_cast<uint32_t>(pos_));
    const uint32_t max_V = std::min<uint32_t>({B, max_new_tokens, rem_ctx});

    // 1. Grammar/ToolChoice Forced Speculation (0.00 ms draft!) OR Stage 6A O(1) Online Suffix Automaton (SAM)
    //    + Cross-Request Suffix Cache (EXTENSA_SUFFIX_CACHE=1 default, strictly lossless at T=0 and T>0!)
    int32_t draft_ids[kMaxVerifyWindow]{};
    float draft_probs[kMaxVerifyWindow]{};
    int32_t sam_alt_ids[kMaxVerifyWindow]{};
    uint32_t sam_alt_len = 0u;
    uint32_t V = max_V;
    bool ngram_hit = false;
    bool sam_skip_used = false;
    bool suffix_cache_used = false;
    CrossRequestSuffixCache::Proposal suffix_prop{};
    uint32_t grammar_forced_tail_start = kMaxVerifyWindow;
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    const bool tree_spec_enabled = !constrained_active;
    if (grammar_active) {
        const uint32_t max_forced = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
        const auto forced = grammar->forced_draft_tokens(max_forced);
        bool forced_completes = false;
        if (!forced.empty()) {
            auto sim = grammar->state();
            for (int32_t fid : forced) (void) grammar->advance_state(sim, fid);
            forced_completes = sim.is_complete();
        }
        // Skip DFlash2 (0.00ms draft!) when >=2 tokens are schema-forced or forced span closes the JSON!
        // For a single forced delimiter (e.g. `"`), let DFlash2 draft the whole value following it too.
        if (forced.size() >= 2u || forced_completes) {
            for (size_t i = 0; i < forced.size(); ++i) draft_ids[i] = forced[i];
            V = static_cast<uint32_t>(forced.size()) + 1u;
            ngram_hit = true;
            grammar_forced_tail_start = 0u;
        }
    } else if (tc_active) {
        const uint32_t max_forced = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
        const auto forced = tool_choice->forced_draft_tokens(max_forced);
        if (!forced.empty()) {
            for (size_t i = 0; i < forced.size(); ++i) draft_ids[i] = forced[i];
            V = static_cast<uint32_t>(forced.size()) + 1u;
            ngram_hit = true;
            grammar_forced_tail_start = 0u;
        }
    }
    if (!ngram_hit && !constrained_active && !has_rep_pen && max_V >= 4u && history_tokens_.size() >= 12u) {
        const size_t n = history_tokens_.size();
        const bool is_stoch_req = (params.temperature > 0.0f);
        const bool sam_skip_on = SamSkipController::env_enabled();
        const uint32_t sam_min_match = SamSkipController::env_min_match();
        const bool sam_min_explicit = SamSkipController::env_min_match_explicit();
        auto& sam_ctrl = drafter_->sam_skip(is_stoch_req);
        if (sam_ctrl.prompt_len == 0u) sam_ctrl.prompt_len = n;
        int32_t match_pos = -1;
        uint32_t match_len = 0u;
        if (sam_query_longest_suffix(anchor_tok, match_pos, match_len) && match_pos >= 0) {
            const size_t i = static_cast<size_t>(match_pos);
            // Phase 14B: Adaptive SAM-Skip DFlash2 (EXTENSA_SAM_SKIP_DRAFT=1/0, default 1;
            // EXTENSA_SAM_SKIP_MIN_MATCH, default 5). Skips the entire DFlash2 GPU draft launch on
            // high-confidence verbatim matches (staying <= V=8 Blackwell TC sweet spot by default,
            // escalating to V<=16 on proven full-window copy streaks) and backs off immediately to
            // hybrid DFlash2+SAM Branch B if recent SAM-skip acceptance drops below 50%.
            const bool from_prompt = (i < sam_ctrl.prompt_len);
            if (sam_skip_on && sam_ctrl.should_skip(match_len, sam_min_match, is_stoch_req, n, sam_min_explicit, from_prompt)) {
                const uint32_t min_take = 3u;
                const uint32_t base_cap = is_stoch_req
                    ? std::min<uint32_t>(max_V, kMaxLogitsRows)
                    : max_V;
                const uint32_t target_cap = sam_ctrl.max_skip_verify_window(
                    match_len, sam_min_match, is_stoch_req, base_cap, kMaxVerifyWindow, from_prompt);
                const uint32_t sam_cap = std::min<uint32_t>({target_cap, max_new_tokens, rem_ctx});
                if (sam_cap >= min_take + 1u && i + min_take < n) {
                    const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(sam_cap - 1u, n - 1u - i));
                    uint32_t take = 0u;
                    for (uint32_t k = 0u; k < avail; ++k) {
                        const int32_t cand = history_tokens_[i + 1u + k];
                        if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                        draft_ids[take++] = cand;
                    }
                    if (take >= min_take) {
                        V = take + 1u;
                        // Phase 10A tile-stair snap: never cross the N=8 FP16 TC tile stair for a single 9th token!
                        if (V == 9u) {
                            V = 8u;
                        }
                        ngram_hit = true;
                        sam_skip_used = true;
                    }
                }
            }
            // Hybrid SAM + DFlash2 Dual-Branch: for 4-gram matches (or backed-off 5..7-gram matches on prose),
            // save SAM continuation as Branch B (capped to 3 tokens, trading low-value Branch A tail slots!).
            // Track B2: also enabled at T > 0 as a 100% lossless deterministic Sequoia child branch!
            if (!ngram_hit && !is_stoch_req && tree_spec_enabled && match_len >= 4u &&
                i + 2u < n) {
                const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(3u, n - 1u - i));
                for (uint32_t k = 0u; k < avail; ++k) {
                    const int32_t cand = history_tokens_[i + 1u + k];
                    if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                    sam_alt_ids[sam_alt_len++] = cand;
                }
            }
        }
        // Wave 2: Shadow-View SAM (JSON-escaped write_file, unified diff +/- prefix stripping, degree 0..3 numeric progressions).
        // Preserves Wave 1's T>0 suffix hijack guard intact!
        if (!ngram_hit && drafter_ != nullptr && w_ != nullptr && !w_->model_dir.empty()) {
            const auto* shadow_tok = drafter_->ensure_shadow_tokenizer(w_->model_dir);
            if (shadow_tok != nullptr) {
                const uint32_t shadow_max = std::min<uint32_t>(
                    {is_stoch_req ? std::min<uint32_t>(max_V, kMaxLogitsRows) : kMaxVerifyWindow,
                     max_new_tokens, rem_ctx});
                const uint32_t max_out = (shadow_max > 1u) ? (shadow_max - 1u) : 0u;
                int32_t shadow_cand[kMaxVerifyWindow]{};
                if (max_out >= 3u) {
                    const auto sh_prop = drafter_->shadow_sam().propose_tokens(
                        history_tokens_.data(), n, anchor_tok, shadow_cand, max_out,
                        [shadow_tok](int32_t id) { return shadow_tok->decode_token(id); },
                        [shadow_tok](std::string_view sv) { return shadow_tok->encode(sv, /*allow_special=*/false); },
                        S::kEosTokenId, S::kEotTokenId, sam_ctrl.prompt_len);
                    if (sh_prop.kind != ShadowViewSam::MatchKind::None && sh_prop.count >= 2u) {
                        const uint32_t equiv_match_toks = std::max<uint32_t>(
                            sh_prop.count, sh_prop.match_bytes / 4u);
                        const bool stoch_shadow_ok =
                            !is_stoch_req ||
                            (sh_prop.match_bytes >= 32u && sh_prop.count >= 4u &&
                              static_cast<float>(sh_prop.count) * 0.70f >
                                  std::max(2.0f, drafter_->cost_model(true).expected_accepted_ema()));
                        if (sam_skip_on && sh_prop.count >= 3u && stoch_shadow_ok &&
                            sam_ctrl.should_skip(equiv_match_toks, sam_min_match, is_stoch_req, n,
                                                 sam_min_explicit, sh_prop.from_prompt)) {
                            const uint32_t base_cap = is_stoch_req ? std::min<uint32_t>(max_V, kMaxLogitsRows) : max_V;
                            const uint32_t target_cap = sam_ctrl.max_skip_verify_window(
                                equiv_match_toks, sam_min_match, is_stoch_req, base_cap, kMaxVerifyWindow,
                                sh_prop.from_prompt);
                            const uint32_t take = std::min<uint32_t>(
                                sh_prop.count, std::min<uint32_t>({target_cap, max_new_tokens, rem_ctx}) - 1u);
                            if (take >= 3u) {
                                for (uint32_t k = 0u; k < take; ++k) draft_ids[k] = shadow_cand[k];
                                V = take + 1u;
                                if (V == 9u) V = 8u;
                                ngram_hit = true;
                                sam_skip_used = true;
                            }
                        } else if (!ngram_hit && sam_alt_len == 0u && !is_stoch_req &&
                                   tree_spec_enabled) {
                            const uint32_t avail = std::min<uint32_t>(sh_prop.count, 3u);
                            for (uint32_t k = 0u; k < avail; ++k) sam_alt_ids[sam_alt_len++] = shadow_cand[k];
                        }
                    }
                }
            }
        }
    }

    // Cross-Request Suffix Cache (qwengine 2.0 4-way ring buffer, windows 8 & 4, EXTENSA_SUFFIX_CACHE=1):
    // Strictly lossless at both T=0 and T>0 (deterministic proposal verifies against exact target p(d)).
    if (!constrained_active && !has_rep_pen && max_V >= 4u && suffix_cache_.is_enabled()) {
        const size_t n = history_tokens_.size();
        const size_t tail_hist = std::min<size_t>(n, 127u);
        if (tail_hist + 1u >= CrossRequestSuffixCache::kWindows.back()) {
            int32_t suffix_ctx[128];
            for (size_t k = 0u; k < tail_hist; ++k) {
                suffix_ctx[k] = history_tokens_[n - tail_hist + k];
            }
            suffix_ctx[tail_hist] = anchor_tok;
            const bool is_stoch_req = (params.temperature > 0.0f);
            const uint32_t sc_cap = std::min<uint32_t>(
                {is_stoch_req ? std::min<uint32_t>(max_V, kMaxLogitsRows) : kMaxVerifyWindow,
                 max_new_tokens, rem_ctx});
            const uint32_t max_out = (sc_cap > 1u) ? (sc_cap - 1u) : 0u;
            int32_t suffix_cand[kMaxVerifyWindow]{};
            if (max_out >= 3u) {
                suffix_prop = suffix_cache_.propose(
                    suffix_ctx, tail_hist + 1u, suffix_cand, max_out, S::kEosTokenId, S::kEotTokenId);
                const float df2_ema_acc = drafter_->cost_model(is_stoch_req).expected_accepted_ema();
                const bool suffix_beats_df2 =
                    is_stoch_req
                        ? (suffix_prop.expected_accepted > std::max(2.0f, df2_ema_acc))
                        : (suffix_prop.match_len >= 8u || suffix_prop.expected_accepted >= 1.5f);
                if (!ngram_hit && suffix_prop.count >= 3u && suffix_beats_df2) {
                    const uint32_t take_cap =
                        (!is_stoch_req && suffix_prop.match_len >= 8u && suffix_prop.expected_accepted >= 5.0f)
                            ? max_out
                            : std::min<uint32_t>(max_out, max_V - 1u);
                    const uint32_t take = std::min<uint32_t>(suffix_prop.count, take_cap);
                    if (take >= 3u) {
                        for (uint32_t k = 0u; k < take; ++k) draft_ids[k] = suffix_cand[k];
                        V = take + 1u;
                        if (V == 9u) V = 8u;
                        ngram_hit = true;
                        suffix_cache_used = true;
                    }
                } else if (!ngram_hit && sam_alt_len == 0u && suffix_prop.count >= 2u &&
                           !is_stoch_req && tree_spec_enabled) {
                    const uint32_t avail = std::min<uint32_t>(suffix_prop.count, 3u);
                    for (uint32_t k = 0u; k < avail; ++k) sam_alt_ids[sam_alt_len++] = suffix_cand[k];
                }
            }
        }
    }

    DraftPosDist draft_dists[kMaxDraftRows]{};
    bool has_stochastic_draft = false;
    bool gpu_stoch_used = false;
    int32_t pos0_alt_tok = -1;
    float pos0_alt_prob = 0.0f;
    double round_draft_ms = 0.0;
    const uint32_t eff_k_cfg = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? static_cast<uint32_t>(params.top_k)
                                   : 64u;

    // Pre-prepare sorted unique recent-token penalty counts ONCE for both draft q alignment and target p!
    std::vector<int32_t> base_pen_ids;
    std::vector<uint32_t> base_pen_counts;
    bool base_pen_on_gpu = false;
    constexpr size_t kMaxGpuPenUnique = gpu_pen_unique_cap<Qwen4Engine>();
    if (has_rep_pen && !recent_tokens.empty()) {
        std::vector<int32_t> sorted_rec;
        sorted_rec.reserve(recent_tokens.size());
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) sorted_rec.push_back(t);
        }
        std::sort(sorted_rec.begin(), sorted_rec.end());
        base_pen_ids.reserve(sorted_rec.size() + kMaxDraftRows);
        base_pen_counts.reserve(sorted_rec.size() + kMaxDraftRows);
        for (size_t i = 0; i < sorted_rec.size();) {
            const int32_t tok = sorted_rec[i];
            uint32_t cnt = 1u;
            while (i + cnt < sorted_rec.size() && sorted_rec[i + cnt] == tok) ++cnt;
            base_pen_ids.push_back(tok);
            base_pen_counts.push_back(cnt);
            i += cnt;
        }
        if (d_pen_ids_ && d_pen_counts_ && base_pen_ids.size() <= kMaxGpuPenUnique && !base_pen_ids.empty()) {
            if (!cuda_copy_h2d_async(d_pen_ids_, base_pen_ids.data(), base_pen_ids.size() * sizeof(int32_t), stream_, err))
                return false;
            if (!cuda_copy_h2d_async(d_pen_counts_, base_pen_counts.data(), base_pen_counts.size() * sizeof(uint32_t), stream_, err))
                return false;
            base_pen_on_gpu = true;
        }
    }

    if (!ngram_hit) {
        // Parallel DFlash2 draft (produces B-1 = 7 draft proposals + calibrated token probabilities + pos-0 runner-up).
        // When temperature > 0, uses exact GPU stochastic draft sampling q(·; T, top_p, top_k, rep_penalty)
        // for lossless Leviathan-Chen / Block Verification rejection sampling!
        const bool use_stoch = (params.temperature > 0.0f);
        const float fixed_mult = use_stoch ? 0.60f : 0.0f;
        const float eff_draft_top_p = use_stoch ? std::min(params.top_p, 0.90f) : 1.0f;
        const uint32_t target_top_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                          ? static_cast<uint32_t>(params.top_k)
                                          : 64u;
        const float draft_t = use_stoch ? params.temperature : 0.0f;
        // Linear drafts still use the previous rejected row for re-anchoring.
        DraftTreeConfig draft_cfg{};
        draft_cfg.tree_enabled = 0u;
        draft_cfg.kcand32_enabled = 0u;
        if (use_stoch && ReAnchorState::enabled()) {
            const auto& ra = drafter_->reanchor_state();
            if (ra.bonus_anchor == anchor_tok && ra.stoch_rej_count > 0u && ra.stoch_rej_tok >= 0) {
                draft_cfg.reanchor_tok = ra.stoch_rej_tok;
                draft_cfg.reanchor_count = std::min<uint32_t>(ra.stoch_rej_count, 8u);
                for (uint32_t k = 0u; k < draft_cfg.reanchor_count; ++k) {
                    draft_cfg.reanchor_top_ids[k] = ra.stoch_rej_ids[k];
                    draft_cfg.reanchor_top_probs[k] = ra.stoch_rej_probs[k];
                }
            }
        }
        // Pre-submit anchor_tok's 16 PLE rows right before DFlash2 draft (~1.35-1.45 ms GPU window):
        // hides 100% of anchor_tok's NVMe latency behind drafting, wakes NVMe/io-wq early, and
        // populates ple_cache_ so token 0 of verify_ids hits 100% in RAM inside forward_chunk().
        struct ScopedAnchorPleWait {
            IoUringStore* io{nullptr};
            ~ScopedAnchorPleWait() {
                if (io) {
                    std::string ignored;
                    (void) io->wait_batch(ignored);
                }
            }
        } anchor_ple_wait;
        bool anchor_ple_submitted = false;
        if (decode_ple_ && anchor_tok >= 0 && static_cast<uint32_t>(anchor_tok) < S::kVocabSize) {
            uint64_t anchor_ple_rows[S::kPleNumHeads];
            compute_ple_row_ids(anchor_tok, prev_tok1_, prev_tok2_, w_->ple, anchor_ple_rows);
            if (!submit_decode_ple(anchor_ple_rows, 1u, h_ple_fp8_, err)) return false;
            anchor_ple_wait.io = &w_->ple.io;
            anchor_ple_submitted = true;
        }
        const auto t_d0 = Clock::now();
        if (!drafter_->draft(anchor_tok, pos_, *w_, d_logits_, stream_, draft_ids, err, draft_probs,
                             use_stoch ? draft_dists : nullptr,
                             draft_t,
                             eff_draft_top_p,
                             params.seed,
                             target_top_k,
                             has_rep_pen ? params.repetition_penalty : 1.0f,
                             base_pen_on_gpu ? d_pen_ids_ : nullptr,
                             base_pen_on_gpu ? d_pen_counts_ : nullptr,
                             base_pen_on_gpu ? static_cast<uint32_t>(base_pen_ids.size()) : 0u,
                             /*beta_low_h=*/0.75f,
                             /*beta_high_h=*/0.85f,
                             fixed_mult,
                             &gpu_stoch_used,
                             &pos0_alt_tok,
                             &pos0_alt_prob,
                             /*beta_low_h_p1=*/0.75f,
                             /*beta_high_h_p1=*/0.85f,
                             use_stoch ? &draft_cfg : nullptr)) {
            return false;
        }
        has_stochastic_draft = use_stoch;
        round_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
        stats_.prof_dflash_draft_ms += round_draft_ms;
        if (anchor_ple_submitted) {
            if (!finish_decode_ple(h_ple_fp8_, err)) return false;
            anchor_ple_wait.io = nullptr;
        }

        const uint32_t min_v = (has_stochastic_draft && draft_probs[0] >= 0.35f) ? 4u : 3u;
        V = drafter_->cost_model(has_stochastic_draft).choose_verify_window(
            draft_probs, max_V, min_v, has_stochastic_draft);
        // When JSON grammar is active on free-value spans, pre-prune invalid DFlash2 drafts AND fuse
        // any deterministic schema-forced suffix (e.g. `,"next_key":`) onto the tail of the SAME window!
        if (grammar_active) {
            const uint32_t cap_drafts = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
            if (V > cap_drafts + 1u) V = cap_drafts + 1u;
            auto sim_st = grammar->state();
            uint32_t valid_n = 0u;
            while (valid_n + 1u < V) {
                if (!grammar->advance_state(sim_st, draft_ids[valid_n])) break;
                ++valid_n;
                if (sim_st.is_complete()) break;
            }
            if (!sim_st.is_complete() && valid_n < cap_drafts) {
                const auto tail_forced = grammar->forced_draft_tokens_from(sim_st, cap_drafts - valid_n);
                if (!tail_forced.empty()) {
                    grammar_forced_tail_start = valid_n;
                    for (int32_t fid : tail_forced) {
                        draft_ids[valid_n++] = fid;
                    }
                }
            }
            V = valid_n + 1u;
        } else if (tc_active) {
            const uint32_t cap_drafts = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
            if (V > cap_drafts + 1u) V = cap_drafts + 1u;
            auto sim_st = tool_choice->state();
            uint32_t valid_n = 0u;
            while (valid_n + 1u < V) {
                if (!tool_choice->advance_state(sim_st, draft_ids[valid_n])) break;
                ++valid_n;
                if (!sim_st.is_constraining()) {
                    valid_n = V - 1u;
                    break;
                }
            }
            if (sim_st.is_constraining() && valid_n < cap_drafts) {
                const auto tail_forced = tool_choice->forced_draft_tokens_from(sim_st, cap_drafts - valid_n);
                if (!tail_forced.empty()) {
                    grammar_forced_tail_start = valid_n;
                    for (int32_t fid : tail_forced) {
                        draft_ids[valid_n++] = fid;
                    }
                }
            }
            V = valid_n + 1u;
        }
    }

    // 2. Budget-Matched Speculative Tree:
    const bool is_greedy = (params.temperature <= 0.0f && !has_rep_pen);
    const SpecRelaxedConfig spec_rel = spec_relaxed();
    TreeSpecDesc active_tree{};
    uint32_t V_A = V;
    int32_t branch_b_ids[kMaxVerifyWindow]{};
    uint32_t V_B = 0u;
    bool stoch_alt_branch_used = false;
    const DFlash2Drafter::StochAltBranch stoch_alt =
        (drafter_ != nullptr && has_stochastic_draft) ? drafter_->last_stoch_alt() : DFlash2Drafter::StochAltBranch{};
    if (tree_spec_enabled && !ngram_hit && !has_rep_pen && max_new_tokens >= 2u) {
        const uint32_t max_total_V = std::min<uint32_t>({kMaxLogitsRows, rem_ctx, max_V});
        if (!is_greedy && has_stochastic_draft && gpu_stoch_used && eff_k_cfg <= 64u &&
            wait_think_end < 0 &&
            d_verify_res_ != nullptr && d_verify_draft_ids_ != nullptr &&
            V >= 4u && V <= TreeSpecDesc::kMaxNodes &&
            stoch_alt.b0_tok >= 0 && stoch_alt.b0_tok != draft_ids[0]) {
            const bool has_b1 = (max_new_tokens >= 3u && stoch_alt.b1_tok >= 0);
            const auto& cm = drafter_->cost_model(true);
            const uint32_t chosen_vb = choose_stoch_alt_branch_width(
                V, stoch_alt.h0, stoch_alt.res_mass0, stoch_alt.top1_nom0,
                cm.sigma, cm.slot_obs, SpecCostModel::kMaxSlots, has_b1);
            if (chosen_vb > 0u && chosen_vb <= 2u && V > chosen_vb + 1u) {
                V_A = V - chosen_vb;
                V_B = chosen_vb;
                branch_b_ids[0] = stoch_alt.b0_tok;
                if (V_B == 2u) branch_b_ids[1] = stoch_alt.b1_tok;
                stoch_alt_branch_used = true;
            }
        } else if (is_greedy && sam_alt_len >= 2u && sam_alt_ids[0] != draft_ids[0] && max_total_V >= 5u) {
            // Hybrid SAM + DFlash2: trim Branch A tail by 1..2 if needed so V_A + V_B <= max_total_V!
            const uint32_t cap_b = std::min<uint32_t>({sam_alt_len, 3u, max_new_tokens - 1u});
            if (V_A + cap_b > max_total_V && V_A > 3u) {
                V_A = std::max<uint32_t>(3u, max_total_V - cap_b);
            }
            if (V_A + cap_b <= max_total_V) {
                for (uint32_t k = 0u; k < cap_b; ++k) branch_b_ids[k] = sam_alt_ids[k];
                V_B = cap_b;
            }
        } else if (pos0_alt_tok >= 0 && pos0_alt_tok != draft_ids[0] &&
                   pos0_alt_tok != S::kEosTokenId && pos0_alt_tok != S::kEotTokenId &&
                   max_total_V >= 4u) {
            if (is_greedy && draft_probs[0] < 0.58f && pos0_alt_prob >= 0.16f) {
                // Trade 1 low-value Branch A tail slot (if V_A >= 4) for a high-value pos-0 runner-up!
                if (V_A >= 4u) --V_A;
                branch_b_ids[0] = pos0_alt_tok;
                V_B = 1u;
                int32_t mpos = -1;
                uint32_t mlen = 0u;
                if (V_A + 2u <= max_total_V && max_new_tokens >= 3u &&
                    sam_query_suffix_after(anchor_tok, pos0_alt_tok, mpos, mlen) && mpos >= 0 && mlen >= 4u) {
                    const size_t i = static_cast<size_t>(mpos);
                    const size_t n = history_tokens_.size();
                    const uint32_t cap_ext = std::min<uint32_t>({2u, max_total_V - V_A - 1u, max_new_tokens - 2u});
                    for (uint32_t k = 0u; k < cap_ext && i + 1u + k < n; ++k) {
                        const int32_t cand = history_tokens_[i + 1u + k];
                        if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                        branch_b_ids[V_B++] = cand;
                    }
                } else if (ReAnchorState::enabled() && max_new_tokens >= 3u) {
                    // Phase 10B (opt-in): Seed Branch B continuation from rejected-row target argmax (1-tok shift)
                    // or zero-cost Markov selector walk from pos0_alt_tok (budget-matched within max_total_V!).
                    const auto& ra = drafter_->reanchor_state();
                    if (ra.rej_count >= 1u && ra.bonus_anchor == anchor_tok && pos0_alt_tok == ra.rej_tokens[0]) {
                        const uint32_t avail_ra = std::min<uint32_t>({ra.rej_count, 2u, max_new_tokens - 2u});
                        for (uint32_t k = 0u; k < avail_ra; ++k) {
                            const int32_t cand = ra.rej_argmax[k];
                            if (cand < 0 || cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                            if (V_A + V_B >= max_total_V) {
                                if (V_A > 4u) --V_A;
                                else break;
                            }
                            branch_b_ids[V_B++] = cand;
                        }
                    } else {
                        int32_t alt_c[2]{-1, -1};
                        float alt_p[2]{0.0f, 0.0f};
                        const uint32_t n_alt = drafter_->last_pos0_alt_cont(alt_c, alt_p);
                        for (uint32_t k = 0u; k < n_alt && V_B < 3u && V_B + 1u < max_new_tokens; ++k) {
                            const float min_p = (k == 0u) ? 0.35f : 0.45f;
                            if (alt_c[k] < 0 || alt_p[k] < min_p ||
                                alt_c[k] == S::kEosTokenId || alt_c[k] == S::kEotTokenId) {
                                break;
                            }
                            if (V_A + V_B >= max_total_V) {
                                if (V_A > 4u) --V_A;
                                else break;
                            }
                            branch_b_ids[V_B++] = alt_c[k];
                        }
                    }
                }
            }
        }
        // Phase 10B (opt-in): Rejected-row insertion re-anchor splice on Branch A tail (0 extra verify cost!).
        // If previous round inserted 1 token `anchor_tok` before our drafted suffix (draft_ids[0] == ra.rej_tokens[0]),
        // splice the target's already-computed argmax `ra.rej_argmax` into low-confidence Branch A tail slots.
        if (ReAnchorState::enabled() && is_greedy && V_B == 0u && V_A >= 3u) {
            const auto& ra = drafter_->reanchor_state();
            if (ra.rej_count >= 1u && ra.bonus_anchor == anchor_tok && draft_ids[0] == ra.rej_tokens[0]) {
                for (uint32_t k = 0u; k < ra.rej_count && k + 1u < V_A - 1u; ++k) {
                    const int32_t cand = ra.rej_argmax[k];
                    if (cand < 0 || cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                    if (draft_probs[k + 1u] < 0.45f && cand != draft_ids[k + 1u]) {
                        draft_ids[k + 1u] = cand;
                        break;
                    }
                    if (k + 1u < ra.rej_count && draft_ids[k + 1u] != ra.rej_tokens[k + 1u]) break;
                }
            }
        }
    }
    // If thinking with a pending JSON schema grammar, never verify draft tokens PAST `</think>` in the same round!
    if (wait_think_end >= 0) {
        for (uint32_t k = 0u; k + 1u < V_A; ++k) {
            if (draft_ids[k] == wait_think_end) {
                V_A = k + 1u;
                break;
            }
        }
        for (uint32_t k = 0u; k < V_B; ++k) {
            if (branch_b_ids[k] == wait_think_end) {
                V_B = k;
                break;
            }
        }
    }
    const bool use_greedy_relaxed =
        is_greedy && spec_rel.enabled() && !constrained_active && !has_rep_pen &&
        d_verify_res_ != nullptr && d_verify_draft_ids_ != nullptr && (V_A + V_B <= kMaxLogitsRows);
    // Greedy-relaxed verification represents Branch B as a deterministic tree branch.
    if (use_greedy_relaxed && V_B > 0u && V_A + V_B <= TreeSpecDesc::kMaxNodes) {
        active_tree = TreeSpecDesc::make_two_branch(V_A, V_B);
        for (uint32_t j = 0u; j < V_B; ++j) {
            active_tree.det_mask |= static_cast<uint8_t>(1u << (V_A + j));
        }
    } else if (stoch_alt_branch_used) {
        const uint32_t d1 = drafter_->num_draft_tokens();
        if (V_B > 0u && V_A >= 2u && V_A + V_B <= TreeSpecDesc::kMaxNodes &&
            V_A - 1u + V_B <= d1 && d1 + V_B <= 16u) {
            active_tree = TreeSpecDesc::make_two_branch(V_A, V_B);
            if (!drafter_->copy_draft_dist_slot(V_A - 1u, d1, V_B, stream_, err)) {
                return false;
            }
        } else {
            V_B = 0u;
            stoch_alt_branch_used = false;
        }
    }
    const uint32_t branch_split = (!active_tree.has_branch() && V_B > 0u) ? V_A : 0u;
    const uint32_t n_draft_verify = V_A - 1u;
    V = V_A + V_B;

    int32_t verify_ids[kMaxVerifyWindow]{};
    verify_ids[0] = anchor_tok;
    for (uint32_t i = 0; i < n_draft_verify; ++i) {
        verify_ids[1u + i] = draft_ids[i];
    }
    for (uint32_t i = 0; i < V_B; ++i) {
        verify_ids[V_A + i] = branch_b_ids[i];
    }

    const int32_t base_pos = pos_;
    const int32_t base_prev1 = prev_tok1_;
    const int32_t base_prev2 = prev_tok2_;
    const size_t base_hist_size = history_tokens_.size();

    // 3. Exact V-token target verification pass (linear, 2-branch, or V<=8 Sequoia tree!)
    const uint32_t greedy_rel_k = 20u;
    const uint32_t lmhead_topk_k = use_greedy_relaxed ? greedy_rel_k : eff_k_cfg;
    const bool use_fused_lmhead_argmax = !constrained_active && is_greedy && !use_greedy_relaxed && (V <= kMaxVerifyWindow);
    // On large Blackwell use fused sampled verify only when the full 336-CTA grid fits.
    const bool use_fused_lmhead_topk =
        !constrained_active && !has_rep_pen && (V <= kMaxLogitsRows) &&
        ((!is_greedy && params.temperature > 0.0f && eff_k_cfg <= 64u &&
          (V * lmhead_topk_k <= 256u || !ops::large_blackwell_decode())) || use_greedy_relaxed) &&
        ops::screened_lmhead_enabled() && ops::q6_is_bitplane(w_->lm_head) &&
        w_->lm_head.bf16_ref == nullptr;
    auto* d_fused_tk_ids = use_fused_lmhead_topk ? reinterpret_cast<int32_t*>(d_b_tmp4096_) : nullptr;
    auto* d_fused_tk_vals = use_fused_lmhead_topk ? (d_b_tmp4096_ + static_cast<size_t>(V) * lmhead_topk_k) : nullptr;
    const double cpu_ms_before_verify = stats_.miss_h2d_ms;
    const auto t_v0 = Clock::now();
    if (!forward_chunk(verify_ids, V, /*compute_last_logits=*/true, err, /*verify_mode=*/true, is_greedy && !use_greedy_relaxed,
                       use_fused_lmhead_argmax ? d_verify_argmax_ids_ : nullptr,
                       d_fused_tk_ids, d_fused_tk_vals, use_fused_lmhead_topk ? lmhead_topk_k : 0u, branch_split,
                       nullptr, nullptr, 0u, nullptr, active_tree)) {
        return false;
    }
    const double round_target_fwd_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();
    stats_.wall_target_fwd_ms += round_target_fwd_ms;

    // SPEC-09 §3.2: Apply repetition penalty directly on GPU when unique recent tokens fit in scratch (<= 16,384)!
    bool gpu_rep_pen_applied = false;
    if (has_rep_pen) {
        std::vector<int32_t> pen_ids = base_pen_ids;
        std::vector<uint32_t> pen_counts = base_pen_counts;
        const size_t base_unique = pen_ids.size();
        for (uint32_t j = 0; j < n_draft_verify; ++j) {
            const int32_t d = draft_ids[j];
            if (d < 0 || static_cast<uint32_t>(d) >= S::kVocabSize) continue;
            if (std::binary_search(pen_ids.begin(), pen_ids.begin() + static_cast<std::ptrdiff_t>(base_unique), d))
                continue;
            bool dup = false;
            for (size_t k = base_unique; k < pen_ids.size(); ++k) {
                if (pen_ids[k] == d) { dup = true; break; }
            }
            if (!dup) {
                pen_ids.push_back(d);
                pen_counts.push_back(0u);
            }
        }
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                // Phase 13B: Use d_b_tmp8192_ (262K floats = 1 MiB) so up to 65,536 unique tokens fit with 0 extra VRAM!
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp8192_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp8192_ + kMaxGpuPenUnique);
                auto* d_pen_draft = reinterpret_cast<int32_t*>(d_b_tmp512_c_);
                if (!cuda_copy_h2d_async(d_pen_ids, pen_ids.data(), pen_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_h2d_async(d_pen_cnt, pen_counts.data(), pen_counts.size() * sizeof(uint32_t), stream_, err))
                    return false;
                if (n_draft_verify > 0u) {
                    if (!cuda_copy_h2d_async(d_pen_draft, draft_ids, n_draft_verify * sizeof(int32_t), stream_, err))
                        return false;
                }
                if (!kernels::apply_repetition_penalty_batch(
                        d_logits_, V, S::kVocabSize, d_pen_ids, d_pen_cnt, static_cast<uint32_t>(pen_ids.size()),
                        n_draft_verify > 0u ? d_pen_draft : nullptr, n_draft_verify, params.repetition_penalty,
                        stream_, err)) {
                    return false;
                }
            }
            gpu_rep_pen_applied = true;
        }
    }

    uint32_t matched_drafts = 0;
    uint32_t win_branch = 0;  // 0 = Branch A / primary linear prefix, 1 = Branch B / non-linear tree branch
    uint32_t win_leaf = 0;
    uint64_t win_path_packed = 0ull;
    bool use_gpu_accept_ran = false;
    int32_t bonus_tok = -1;

    if (grammar_active) {
        // Grammar-Guided Verification: GPU top-64 fast path + rare single-row full-vocab fallback!
        constexpr uint32_t kGramTopK = 64u;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * kGramTopK;
        if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                     stream_, err)) {
            return false;
        }
        std::vector<int32_t> tk_ids(static_cast<size_t>(V) * kGramTopK);
        std::vector<float> tk_vals(static_cast<size_t>(V) * kGramTopK);
        if (!cuda_copy_d2h_async(tk_ids.data(), d_tk_ids, tk_ids.size() * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(tk_vals.data(), d_tk_vals, tk_vals.size() * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        auto pick_grammar_row = [&](uint32_t r, const server::JsonSchemaGrammar::State& st, int32_t& out_tok) -> bool {
            if (st.is_complete()) {
                out_tok = S::kEosTokenId;
                return true;
            }
            const size_t base = static_cast<size_t>(r) * kGramTopK;
            std::vector<std::pair<float, int32_t>> allowed;
            allowed.reserve(kGramTopK);
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                const int32_t tid = tk_ids[base + i];
                if (grammar->is_token_allowed(st, tid)) {
                    allowed.emplace_back(tk_vals[base + i], tid);
                    if (params.temperature <= 0.0f) {
                        out_tok = tid;
                        return true;
                    }
                }
            }
            if (allowed.empty()) {
                h_logits_.resize(S::kVocabSize);
                if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_ + static_cast<size_t>(r) * S::kVocabSize,
                                         S::kVocabSize * sizeof(float), stream_, err)) {
                    return false;
                }
                if (!cuda_stream_sync(stream_, err)) return false;
                out_tok = grammar->select_best_allowed_full_vocab_state(st, h_logits_.data(), S::kVocabSize);
                return true;
            }
            const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k_cfg);
            const float inv_t = 1.0f / params.temperature;
            const float ml = allowed[0].first;
            float probs[kGramTopK]{};
            float sum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                probs[i] = std::exp((allowed[i].first - ml) * inv_t);
                sum += probs[i];
            }
            const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(lim));
            for (uint32_t i = 0u; i < lim; ++i) probs[i] *= inv_s;
            uint32_t cut = lim;
            if (params.top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < lim; ++i) {
                    cum += probs[i];
                    if (cum >= params.top_p) { cut = i + 1u; break; }
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
            float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r)),
                                         ops::kPhiloxSample) * nsum;
            out_tok = allowed[cut - 1u].second;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= probs[i];
                if (draw <= 0.0f) { out_tok = allowed[i].second; break; }
            }
            return true;
        };

        auto st = grammar->state();
        for (uint32_t r = 0u; r < n_draft_verify; ++r) {
            if (r >= grammar_forced_tail_start) {
                // 100% deterministic schema-forced token (head or fused tail): accept directly!
                if (!grammar->advance_state(st, draft_ids[r])) break;
                ++matched_drafts;
                ++stats_.grammar_forced_tokens;
                grammar->add_forced_tokens_emitted(1u);
                if (st.is_complete()) {
                    bonus_tok = S::kEosTokenId;
                    break;
                }
                continue;
            }
            int32_t t_tok = -1;
            if (!pick_grammar_row(r, st, t_tok)) return false;
            if (t_tok == draft_ids[r]) {
                ++matched_drafts;
                if (!grammar->advance_state(st, t_tok)) break;
                if (st.is_complete()) {
                    bonus_tok = S::kEosTokenId;
                    break;
                }
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (bonus_tok < 0) {
            if (!pick_grammar_row(matched_drafts, st, bonus_tok)) return false;
        }
    } else if (tc_active) {
        // Tool-Choice Forced / NameSpan Verification: GPU top-64 fast path + rare single-row full-vocab fallback!
        constexpr uint32_t kGramTopK = 64u;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * kGramTopK;
        if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                     stream_, err)) {
            return false;
        }
        std::vector<int32_t> tk_ids(static_cast<size_t>(V) * kGramTopK);
        std::vector<float> tk_vals(static_cast<size_t>(V) * kGramTopK);
        if (!cuda_copy_d2h_async(tk_ids.data(), d_tk_ids, tk_ids.size() * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(tk_vals.data(), d_tk_vals, tk_vals.size() * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        auto pick_tc_row = [&](uint32_t r, const server::ToolChoiceRunner::State& st, int32_t& out_tok) -> bool {
            if (st.phase == server::ToolChoiceRunner::Phase::Prefix) {
                const auto f1 = tool_choice->forced_draft_tokens_from(st, 1u);
                if (!f1.empty()) {
                    out_tok = f1[0];
                    ++stats_.grammar_forced_tokens;
                    tool_choice->add_forced_tokens_emitted(1u);
                    return true;
                }
            }
            const size_t base = static_cast<size_t>(r) * kGramTopK;
            std::vector<std::pair<float, int32_t>> allowed;
            allowed.reserve(kGramTopK);
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                const int32_t tid = tk_ids[base + i];
                if (tool_choice->is_token_allowed(st, tid)) {
                    allowed.emplace_back(tk_vals[base + i], tid);
                    if (params.temperature <= 0.0f) {
                        out_tok = tid;
                        return true;
                    }
                }
            }
            if (allowed.empty()) {
                h_logits_.resize(S::kVocabSize);
                if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_ + static_cast<size_t>(r) * S::kVocabSize,
                                         S::kVocabSize * sizeof(float), stream_, err)) {
                    return false;
                }
                if (!cuda_stream_sync(stream_, err)) return false;
                out_tok = tool_choice->select_best_allowed_full_vocab_state(st, h_logits_.data(), S::kVocabSize);
                if (out_tok < 0) out_tok = S::kEosTokenId;
                return true;
            }
            const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k_cfg);
            const float inv_t = 1.0f / params.temperature;
            const float ml = allowed[0].first;
            float probs[kGramTopK]{};
            float sum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                probs[i] = std::exp((allowed[i].first - ml) * inv_t);
                sum += probs[i];
            }
            const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(lim));
            for (uint32_t i = 0u; i < lim; ++i) probs[i] *= inv_s;
            uint32_t cut = lim;
            if (params.top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < lim; ++i) {
                    cum += probs[i];
                    if (cum >= params.top_p) { cut = i + 1u; break; }
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
            float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r)),
                                         ops::kPhiloxSample) * nsum;
            out_tok = allowed[cut - 1u].second;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= probs[i];
                if (draw <= 0.0f) { out_tok = allowed[i].second; break; }
            }
            return true;
        };

        auto st = tool_choice->state();
        for (uint32_t r = 0u; r < n_draft_verify; ++r) {
            if (r >= grammar_forced_tail_start) {
                if (!tool_choice->advance_state(st, draft_ids[r])) break;
                ++matched_drafts;
                ++stats_.grammar_forced_tokens;
                tool_choice->add_forced_tokens_emitted(1u);
                continue;
            }
            int32_t t_tok = -1;
            if (!pick_tc_row(r, st, t_tok)) return false;
            if (t_tok == draft_ids[r]) {
                ++matched_drafts;
                if (!tool_choice->advance_state(st, t_tok)) break;
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (bonus_tok < 0) {
            if (!pick_tc_row(matched_drafts, st, bonus_tok)) return false;
        }
    } else if (use_greedy_relaxed) {
        // Opt-in FLy entropy-gated relaxed greedy verification (EXTENSA_SPEC_RELAXED / --spec-relaxed).
        use_gpu_accept_ran = true;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * greedy_rel_k;
        if (!use_fused_lmhead_topk) {
            if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, greedy_rel_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
        }
        const uint32_t n_upload_drafts = (V > 1u) ? (V - 1u) : 0u;
        if (n_upload_drafts > 0u) {
            std::memcpy(h_verify_draft_ids_, verify_ids + 1u, n_upload_drafts * sizeof(int32_t));
            if (!cuda_copy_h2d_async(d_verify_draft_ids_, h_verify_draft_ids_,
                                     n_upload_drafts * sizeof(int32_t), stream_, err)) {
                return false;
            }
        }
        if (!kernels::verify_accept_stochastic_batch_ex(
                d_tk_ids, d_tk_vals, V, greedy_rel_k, d_verify_draft_ids_, nullptr,
                /*has_stoch_draft=*/false, /*use_block_verify=*/false,
                /*temperature=*/1.0f, /*top_p=*/1.0f, params.seed, base_pos,
                S::kEosTokenId, S::kEotTokenId, d_verify_res_, stream_, err, active_tree,
                spec_rel.tau, spec_rel.min_entropy, /*greedy_relaxed=*/true)) {
            return false;
        }
        if (!cuda_copy_d2h_async(h_verify_res_, d_verify_res_, sizeof(kernels::VerifyAcceptResult), stream_, err)) {
            return false;
        }
        if (!cuda_stream_sync(stream_, err)) return false;

        matched_drafts = h_verify_res_->matched_drafts;
        bonus_tok = h_verify_res_->bonus_tok;
        win_branch = h_verify_res_->win_branch;
        win_leaf = h_verify_res_->win_leaf;
        win_path_packed = h_verify_res_->win_path_packed;
    } else if (params.temperature <= 0.0f && (!has_rep_pen || gpu_rep_pen_applied)) {
        if (!use_fused_lmhead_argmax) {
            if (!kernels::argmax_batch_f32(d_logits_, V, S::kVocabSize, d_b_tmp8192_, d_verify_argmax_ids_, stream_, err)) {
                return false;
            }
        }
        if (!cuda_copy_d2h_async(h_verify_argmax_ids_, d_verify_argmax_ids_, V * sizeof(int32_t), stream_, err))
            return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        if (h_verify_argmax_ids_[0] == draft_ids[0]) {
            for (uint32_t r = 0; r < n_draft_verify; ++r) {
                if (h_verify_argmax_ids_[r] == draft_ids[r]) {
                    ++matched_drafts;
                } else {
                    bonus_tok = h_verify_argmax_ids_[r];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = h_verify_argmax_ids_[n_draft_verify];
        } else if (V_B > 0u && h_verify_argmax_ids_[0] == branch_b_ids[0]) {
            win_branch = 1u;
            matched_drafts = 1u;
            for (uint32_t r = 1u; r < V_B; ++r) {
                if (h_verify_argmax_ids_[V_A + r - 1u] == branch_b_ids[r]) {
                    ++matched_drafts;
                } else {
                    bonus_tok = h_verify_argmax_ids_[V_A + r - 1u];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = h_verify_argmax_ids_[V_A + V_B - 1u];
        } else {
            bonus_tok = h_verify_argmax_ids_[0];
        }
    } else {
        const uint32_t eff_k = eff_k_cfg;
        const bool use_gpu_topk = (params.temperature > 0.0f && (!has_rep_pen || gpu_rep_pen_applied) && eff_k <= 64u);
        const bool use_gpu_accept = use_gpu_topk && d_verify_res_ && d_verify_draft_ids_ &&
                                    (!has_stochastic_draft || gpu_stoch_used);

        if (use_gpu_accept) {
            use_gpu_accept_ran = true;
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * eff_k;
            if (!use_fused_lmhead_topk) {
                if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, eff_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                             stream_, err)) {
                    return false;
                }
            }
            const uint32_t n_upload_drafts = (V > 1u) ? (V - 1u) : 0u;
            if (n_upload_drafts > 0u) {
                std::memcpy(h_verify_draft_ids_, verify_ids + 1u, n_upload_drafts * sizeof(int32_t));
                if (!cuda_copy_h2d_async(d_verify_draft_ids_, h_verify_draft_ids_,
                                         n_upload_drafts * sizeof(int32_t), stream_, err)) {
                    return false;
                }
            }
            // Linear stochastic proposals use block verification.
            // (When opt-in --spec-relaxed / EXTENSA_SPEC_RELAXED is enabled, applies FLy entropy-gated relaxation.)
            if (!kernels::verify_accept_stochastic_batch_ex(
                    d_tk_ids, d_tk_vals, V, eff_k, d_verify_draft_ids_,
                    (has_stochastic_draft && gpu_stoch_used) ? drafter_->draft_dists_dev() : nullptr,
                    has_stochastic_draft, /*use_block_verify=*/true,
                    params.temperature, params.top_p, params.seed, base_pos,
                    S::kEosTokenId, S::kEotTokenId, d_verify_res_, stream_, err, active_tree,
                    spec_rel.tau, spec_rel.min_entropy, /*greedy_relaxed=*/false)) {
                return false;
            }
            if (!cuda_copy_d2h_async(h_verify_res_, d_verify_res_, sizeof(kernels::VerifyAcceptResult), stream_, err)) {
                return false;
            }
            if (!cuda_stream_sync(stream_, err)) return false;

            matched_drafts = h_verify_res_->matched_drafts;
            bonus_tok = h_verify_res_->bonus_tok;
            win_branch = h_verify_res_->win_branch;
            win_leaf = h_verify_res_->win_leaf;
            win_path_packed = h_verify_res_->win_path_packed;
        } else {
            // Host fallback (CPU selector, top_k > 64, or >16K unique recent tokens).
            // When the GPU stochastic selector produced q(·) on-device, pull DraftPosDist D2H
            // so host rejection sampling remains lossless instead of reading zeroed host draft_dists.
            if (has_stochastic_draft && gpu_stoch_used) {
                if (!pull_gpu_draft_dists_for_host_fallback(draft_dists, drafter_->draft_dists_dev(),
                                                            n_draft_verify, kMaxDraftRows, stream_, err)) {
                    return false;
                }
            }
            std::vector<int32_t> gpu_top_ids;
            std::vector<float> gpu_top_vals;
            std::vector<float> all_logits;
            if (use_gpu_topk) {
                auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
                auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * eff_k;
                if (!use_fused_lmhead_topk) {
                    if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, eff_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                                 stream_, err)) {
                        return false;
                    }
                }
                gpu_top_ids.resize(static_cast<size_t>(V) * eff_k);
                gpu_top_vals.resize(static_cast<size_t>(V) * eff_k);
                if (!cuda_copy_d2h_async(gpu_top_ids.data(), d_tk_ids, gpu_top_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_d2h_async(gpu_top_vals.data(), d_tk_vals, gpu_top_vals.size() * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;
            } else {
                all_logits.resize(static_cast<size_t>(V) * S::kVocabSize);
                if (!cuda_copy_d2h_async(all_logits.data(), d_logits_, all_logits.size() * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;
            }

            std::vector<int32_t> cur_recent;
            if (has_rep_pen && !gpu_rep_pen_applied) cur_recent = recent_tokens;
            auto build_dist = [&](uint32_t r, std::vector<std::pair<float, int32_t>>& dist_out) {
                if (use_gpu_topk) {
                    dist_out.resize(eff_k);
                    const size_t base = static_cast<size_t>(r) * eff_k;
                    for (uint32_t i = 0; i < eff_k; ++i) {
                        dist_out[i] = {gpu_top_vals[base + i], gpu_top_ids[base + i]};
                    }
                } else {
                    float* lr = all_logits.data() + static_cast<size_t>(r) * S::kVocabSize;
                    if (has_rep_pen && !gpu_rep_pen_applied) {
                        const float rp = params.repetition_penalty;
                        for (int32_t t : cur_recent) {
                            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                                lr[t] = (lr[t] > 0.0f) ? (lr[t] / rp) : (lr[t] * rp);
                            }
                        }
                    }
                    if (params.temperature <= 0.0f) {
                        const int32_t best = static_cast<int32_t>(std::max_element(lr, lr + S::kVocabSize) - lr);
                        dist_out = {{1.0f, best}};
                        return;
                    }
                    dist_out.clear();
                    dist_out.reserve(S::kVocabSize);
                    for (uint32_t i = 0; i < S::kVocabSize; ++i) dist_out.emplace_back(lr[i], static_cast<int32_t>(i));
                    std::nth_element(dist_out.begin(), dist_out.begin() + eff_k, dist_out.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    dist_out.resize(eff_k);
                    std::sort(dist_out.begin(), dist_out.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                const float inv_t = 1.0f / params.temperature;
                const float ml = dist_out[0].first;
                float sum = 0.0f;
                for (auto& pr : dist_out) {
                    pr.first = std::exp((pr.first - ml) * inv_t);
                    sum += pr.first;
                }
                for (auto& pr : dist_out) pr.first /= sum;
                if (params.top_p < 1.0f) {
                    float cum = 0.0f;
                    uint32_t cut = eff_k;
                    for (uint32_t i = 0; i < eff_k; ++i) {
                        cum += dist_out[i].first;
                        if (cum >= params.top_p) { cut = i + 1u; break; }
                    }
                    dist_out.resize(cut);
                    float nsum = 0.0f;
                    for (const auto& pr : dist_out) nsum += pr.first;
                    for (auto& pr : dist_out) pr.first /= nsum;
                }
            };

            auto lookup_q = [&](uint32_t r, int32_t tok_id) -> float {
                if (!has_stochastic_draft) return (tok_id == draft_ids[r]) ? 1.0f : 0.0f;
                const auto& qd = draft_dists[r];
                float q_sum = 0.0f;
                for (uint32_t i = 0; i < qd.count; ++i) {
                    if (qd.ids[i] == tok_id) q_sum += qd.probs[i];
                }
                return q_sum;
            };
            std::vector<std::pair<float, int32_t>> dist;
            for (uint32_t r = 0; r < n_draft_verify; ++r) {
                build_dist(r, dist);
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                const int32_t d = draft_ids[r];
                float pd = 0.0f;
                for (const auto& pr : dist) {
                    if (pr.second == d) { pd = pr.first; break; }
                }
                const float qd = lookup_q(r, d);
                float accept_scale = 1.0f;
                if (spec_rel.enabled() && pd > 0.0f) {
                    float H = 0.0f;
                    for (const auto& pr : dist) {
                        if (pr.first > 1e-12f) H -= pr.first * std::log(pr.first);
                    }
                    if (H >= spec_rel.min_entropy) {
                        accept_scale = std::exp(spec_rel.tau);
                    }
                }
                const float accept_prob = (qd > 0.0f) ? std::min(1.0f, (pd * accept_scale) / qd)
                                                      : std::min(1.0f, pd * accept_scale);
                if (ops::philox_u01(params.seed, sample_pos, ops::kPhiloxAccept) < accept_prob) {
                    ++matched_drafts;
                    if (has_rep_pen && !gpu_rep_pen_applied) cur_recent.push_back(d);
                } else {
                    float rem = 0.0f;
                    for (const auto& pr : dist) {
                        const float qx = lookup_q(r, pr.second);
                        const float diff = pr.first - qx;
                        if (diff > 0.0f) rem += diff;
                    }
                    if (rem <= 0.0f) {
                        bonus_tok = d;
                    } else {
                        float draw = ops::philox_u01(params.seed, sample_pos, ops::kPhiloxCorrect) * rem;
                        bonus_tok = d;
                        for (const auto& pr : dist) {
                            const float qx = lookup_q(r, pr.second);
                            const float diff = pr.first - qx;
                            if (diff <= 0.0f) continue;
                            bonus_tok = pr.second;
                            draw -= diff;
                            if (draw <= 0.0f) break;
                        }
                    }
                    break;
                }
            }
            if (bonus_tok < 0) {
                build_dist(n_draft_verify, dist);
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft_verify));
                float draw = ops::philox_u01(params.seed, sample_pos, ops::kPhiloxBonus);
                bonus_tok = dist.back().second;
                for (const auto& pr : dist) {
                    draw -= pr.first;
                    if (draw <= 0.0f) { bonus_tok = pr.second; break; }
                }
            }
        }
    }
    const double round_verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();
    const double round_cpu_ms = std::max(0.0, stats_.miss_h2d_ms - cpu_ms_before_verify);
    stats_.prof_dflash_verify_ms += round_verify_ms;
    stats_.wall_accept_ms += std::max(0.0, round_verify_ms - round_target_fwd_ms);

    // Phase 10B + Track C2 (opt-in): Record rejected verify rows for greedy argmax OR stochastic lossless mixture ReAnchor!
    if (drafter_) {
        auto& ra = drafter_->reanchor_state();
        ra.clear();
        if (ReAnchorState::enabled() && is_greedy && !use_greedy_relaxed && !constrained_active && win_branch == 0u &&
            matched_drafts < n_draft_verify && bonus_tok >= 0 &&
            bonus_tok != S::kEosTokenId && bonus_tok != S::kEotTokenId) {
            const uint32_t rej_start = matched_drafts + 1u;  // verify_ids index of first rejected draft token
            const uint32_t avail = (V_A > rej_start) ? std::min<uint32_t>(V_A - rej_start, ReAnchorState::kMaxRej) : 0u;
            ra.bonus_anchor = bonus_tok;
            for (uint32_t k = 0u; k < avail; ++k) {
                ra.rej_tokens[k] = verify_ids[rej_start + k];
                ra.rej_argmax[k] = h_verify_argmax_ids_[rej_start + k];
            }
            ra.rej_count = avail;
        } else if (ReAnchorState::enabled() && !is_greedy && !constrained_active && use_gpu_accept_ran &&
                   h_verify_res_ != nullptr && h_verify_res_->rej_count > 0u && h_verify_res_->rej_tok >= 0 &&
                   bonus_tok >= 0 && bonus_tok != S::kEosTokenId && bonus_tok != S::kEotTokenId) {
            ra.bonus_anchor = bonus_tok;
            ra.stoch_rej_tok = h_verify_res_->rej_tok;
            ra.stoch_rej_count = std::min<uint32_t>(h_verify_res_->rej_count, 8u);
            for (uint32_t k = 0u; k < ra.stoch_rej_count; ++k) {
                ra.stoch_rej_ids[k] = h_verify_res_->rej_top_ids[k];
                ra.stoch_rej_probs[k] = h_verify_res_->rej_top_probs[k];
            }
        }
    }

    // 4. Stop cleanly if any accepted draft token is EOS/EOT (or `</tool_call>` when disable_parallel is active)
    const bool use_gpu_tree_tokens = (use_gpu_accept_ran && active_tree.has_branch() && h_verify_res_ != nullptr);
    const int32_t* win_drafts = use_gpu_tree_tokens
                                    ? h_verify_res_->win_tokens
                                    : ((win_branch == 1u) ? branch_b_ids : draft_ids);
    const int32_t stop_tool_close_id =
        (tool_choice != nullptr && tool_choice->is_active() && tool_choice->disable_parallel())
            ? tool_choice->tool_call_close_id()
            : -1;
    if (matched_drafts >= max_new_tokens) {
        matched_drafts = max_new_tokens - 1u;
    }
    uint32_t accepted = matched_drafts + 1u;
    bool stopped_on_draft_eos = false;
    for (uint32_t i = 0; i < matched_drafts; ++i) {
        const int32_t dt = win_drafts[i];
        out_tokens.push_back(dt);
        if (dt == S::kEosTokenId || dt == S::kEotTokenId ||
            (stop_tool_close_id >= 0 && dt == stop_tool_close_id)) {
            accepted = i + 1u;
            stopped_on_draft_eos = true;
            break;
        }
    }
    if (!stopped_on_draft_eos) {
        out_tokens.push_back(bonus_tok);
    }
    if (active_tree.has_branch()) {
        const uint32_t commit_depth = (accepted > 0u) ? (accepted - 1u) : 0u;
        win_leaf = (commit_depth <= active_tree.depth[win_leaf]) ? active_tree.anc(win_leaf, commit_depth) : win_leaf;
        win_path_packed = active_tree.pack_path_to(win_leaf);
    }

    // 5. ReplaySSM + Stage 4 R4 immutable commits on dedicated commit_stream_ (linear, 2-branch, or V<=8 tree!),
    //    fully overlapped behind drafter_->defer_commit(...) + next-round drafter_->draft(...) on stream_!
    const uint32_t branch_b_commit = (!active_tree.has_branch() && win_branch == 1u && accepted > 1u) ? V_A : 0u;
    // Tree commit: gdn_commit_all_layers[_f16]_inline unpacks path_packed as 4-bit nibbles
    // ((path_packed >> (t*4)) & 0xF), whereas TreeSpecDesc::pack_path_to packs 8-bit bytes for all other kernels!
    const uint64_t inline_gdn_path =
        (win_path_packed != 0ull) ? TreeSpecDesc::pack_path_nibbles(win_path_packed, accepted) : 0ull;
    double round_rollback_ms = 0.0;
    {
        const auto t_r0 = Clock::now();
        auto launch_deferred_commit = [&]() -> bool {
            if (!cuda_event_record(ev_commit_fork_, stream_, err)) return false;
            if (!cuda_stream_wait_event(commit_stream_, ev_commit_fork_, err)) return false;
            if (gdn_state_fp16_) {
                if (d_verify_gdn_qkv_ == nullptr && d_gdn_conv_w_ptrs_ != nullptr) {
                    if (!kernels::gdn_commit_all_layers_f16_inline(
                            reinterpret_cast<uint16_t*>(d_state_base_),
                            gdn_state_layer_stride_elems_,
                            d_verify_gdn_conv_in_, d_gdn_conv_hist_[0], gdn_conv_layer_stride_floats_,
                            d_gdn_conv_w_ptrs_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                            S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                            S::kGdnQkvDim, S::kGdnKeyDim,
                            S::kGdnKeyHeads, S::kGdnValHeads, w_->config.rms_norm_eps,
                            commit_stream_, err, branch_b_commit, inline_gdn_path)) {
                        return false;
                    }
                } else {
                    if (!kernels::gdn_commit_all_layers_f16(reinterpret_cast<uint16_t*>(d_state_base_),
                                                            gdn_state_layer_stride_elems_,
                                                            d_verify_gdn_qkv_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                                                            S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                            S::kGdnQkvDim, S::kGdnKeyDim,
                                                            S::kGdnKeyHeads, S::kGdnValHeads, commit_stream_, err,
                                                            branch_b_commit, win_path_packed)) {
                        return false;
                    }
                }
            } else {
                if (d_verify_gdn_qkv_ == nullptr && d_gdn_conv_w_ptrs_ != nullptr) {
                    if (!kernels::gdn_commit_all_layers_inline(
                            reinterpret_cast<float*>(d_state_base_),
                            gdn_state_layer_stride_elems_,
                            d_verify_gdn_conv_in_, d_gdn_conv_hist_[0], gdn_conv_layer_stride_floats_,
                            d_gdn_conv_w_ptrs_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                            S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                            S::kGdnQkvDim, S::kGdnKeyDim,
                            S::kGdnKeyHeads, S::kGdnValHeads, w_->config.rms_norm_eps,
                            commit_stream_, err, branch_b_commit, inline_gdn_path)) {
                        return false;
                    }
                } else {
                    if (!kernels::gdn_commit_all_layers(reinterpret_cast<float*>(d_state_base_),
                                                        gdn_state_layer_stride_elems_,
                                                        d_verify_gdn_qkv_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                                                        S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                        S::kGdnQkvDim, S::kGdnKeyDim,
                                                        S::kGdnKeyHeads, S::kGdnValHeads, commit_stream_, err,
                                                        branch_b_commit, win_path_packed)) {
                        return false;
                    }
                }
            }
            if (!kernels::gdn_commit_conv_hist_all_layers(d_gdn_conv_hist_[0],
                                                          gdn_conv_layer_stride_floats_,
                                                          d_verify_gdn_conv_in_,
                                                          S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                          S::kGdnQkvDim, commit_stream_, err,
                                                          branch_b_commit, win_path_packed)) {
                return false;
            }
            if (!kernels::ple_commit_hist_window(d_ple_hist_, d_verify_ple_norm_, accepted, S::kHcStreamDim,
                                                 commit_stream_, err, branch_b_commit, win_path_packed)) {
                return false;
            }
            if (active_tree.has_branch()) {
                // Track C1: Restore post-anchor QSA indexer tail, compact winning tree path KV (if non-linear),
                // and replay winning path's saved indexer K rows in-place!
                if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[0], idx_tail_total_bytes_,
                                         commit_stream_, err)) {
                    return false;
                }
                const uint32_t n_move = accepted - 1u;
                if (n_move > 0u) {
                    const uint64_t path_always = active_tree.pack_path_to_always(win_leaf);
                    uint32_t qsa_i = 0u;
                    for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
                        if (!w_->layers[l].is_qsa) continue;
                        const auto kv = kv_view(qsa_i);
                        if (win_path_packed != 0ull) {
                            if (!kernels::qsa_compact_branch_b_kv(nullptr, nullptr, nullptr, nullptr,
                                                                  base_pos, 0u, n_move, S::kQsaKvHeads, S::kQsaHeadDim,
                                                                  commit_stream_, err, kv, win_path_packed)) {
                                return false;
                            }
                        }
                        const float* saved_idx_k =
                            d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_i) * kMaxVerifyWindow * S::kIdxHeadDim;
                        if (!kernels::qsa_indexer_append_k_window(saved_idx_k, S::kIdxHeadDim, 0u, w_->layers[l].idx_k_ln,
                                                                  d_idx_tail_[qsa_i], nullptr,
                                                                  base_pos + 1, n_move, S::kIdxHeadDim, S::kQsaRopeDim,
                                                                  w_->config.rms_norm_eps, w_->config.rope_theta,
                                                                  nullptr, 0, 0, commit_stream_, err, kv, 0u, nullptr,
                                                                  rope_delta_, nullptr, TreeSpecDesc{}, path_always)) {
                            return false;
                        }
                        ++qsa_i;
                    }
                }
                pos_ = base_pos + static_cast<int32_t>(accepted);
                history_tokens_.resize(base_hist_size);
                history_tokens_.push_back(anchor_tok);
                for (uint32_t t = 0u; t < n_move; ++t) history_tokens_.push_back(win_drafts[t]);
                prev_tok1_ = base_prev1;
                prev_tok2_ = base_prev2;
                for (uint32_t t = 0u; t < accepted; ++t) {
                    prev_tok2_ = prev_tok1_;
                    prev_tok1_ = history_tokens_[base_hist_size + t];
                }
                if (win_branch == 1u) ++stats_.spec_branch_b_wins;
            } else if (branch_b_commit > 0u) {
                // Compact winning Branch B QSA KV slots + replay QSA indexer from exact post-anchor snapshot!
                if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[0], idx_tail_total_bytes_,
                                         commit_stream_, err)) {
                    return false;
                }
                const uint32_t n_move = accepted - 1u;
                uint32_t qsa_i = 0u;
                for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
                    if (!w_->layers[l].is_qsa) continue;
                    const auto kv = kv_view(qsa_i);
                    if (!kernels::qsa_compact_branch_b_kv(nullptr, nullptr, nullptr, nullptr,
                                                          base_pos, V_A, n_move, S::kQsaKvHeads, S::kQsaHeadDim,
                                                          commit_stream_, err, kv)) {
                        return false;
                    }
                    const float* b_idx_k = d_verify_qsa_idx_k_ +
                                           (static_cast<size_t>(qsa_i) * kMaxVerifyWindow + V_A) * S::kIdxHeadDim;
                    if (!kernels::qsa_indexer_append_k_window(b_idx_k, S::kIdxHeadDim, 0u, w_->layers[l].idx_k_ln,
                                                              d_idx_tail_[qsa_i], nullptr,
                                                              base_pos + 1, n_move, S::kIdxHeadDim, S::kQsaRopeDim,
                                                              w_->config.rms_norm_eps, w_->config.rope_theta,
                                                              nullptr, 0, 0, commit_stream_, err, kv, 0u, nullptr,
                                                              rope_delta_)) {
                        return false;
                    }
                    ++qsa_i;
                }
                pos_ = base_pos + static_cast<int32_t>(accepted);
                history_tokens_.resize(base_hist_size);
                history_tokens_.push_back(anchor_tok);
                for (uint32_t t = 0u; t < n_move; ++t) history_tokens_.push_back(branch_b_ids[t]);
                prev_tok1_ = base_prev1;
                prev_tok2_ = base_prev2;
                for (uint32_t t = 0u; t < accepted; ++t) {
                    prev_tok2_ = prev_tok1_;
                    prev_tok1_ = history_tokens_[base_hist_size + t];
                }
                ++stats_.spec_branch_b_wins;
            } else if (accepted < V) {
                if (!rollback_verify_state(accepted, base_pos, base_prev1, base_prev2, base_hist_size, verify_ids,
                                           commit_stream_, err)) {
                    return false;
                }
            }
            if (!cuda_event_record(ev_commit_done_, commit_stream_, err)) return false;
            commit_pending_ = true;
            return true;
        };
        if (!launch_deferred_commit()) {
            std::string ignore_err;
            (void) cuda_stream_sync(commit_stream_, ignore_err);
            commit_pending_ = false;
            return false;
        }
        ngram_index_range(base_hist_size, base_hist_size + accepted);
        round_rollback_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_r0).count();
        stats_.prof_dflash_rollback_ms += round_rollback_ms;
    }

    // 6. Track C2: Defer committing `accepted` real target taps into DFlash2's KV ring so they fuse into
    //    the next round's draft() CUDA Graph.
    const auto t_c0 = Clock::now();
    if (!drafter_->defer_commit(accepted, base_pos, stream_, err, branch_b_commit, win_path_packed)) return false;
    const double round_commit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_c0).count();
    stats_.prof_dflash_commit_ms += round_commit_ms;

    // Phase 10A + Track B2 + Phase 14B: Update online speculative draft-width cost model & SAM-skip adaptive controller!
    if (drafter_) {
        const float draft_ov_ms = static_cast<float>(round_draft_ms + round_rollback_ms + round_commit_ms);
        const bool update_acc = (!ngram_hit && !constrained_active && !stopped_on_draft_eos &&
                                 (active_tree.has_branch() || win_branch == 0u));
        uint32_t obs_drafts = n_draft_verify;
        float path_probs[kMaxVerifyWindow]{};
        const float* obs_probs = draft_probs;
        if (active_tree.has_branch()) {
            const uint32_t max_d = active_tree.depth[win_leaf];
            const uint8_t cm = active_tree.child_mask[win_leaf] &
                               static_cast<uint8_t>((1u << active_tree.n_nodes) - 1u);
            obs_drafts = (cm != 0u) ? std::min<uint32_t>(max_d + 1u, n_draft_verify) : max_d;
            auto node_prob = [&](uint32_t node) -> float {
                if (stoch_alt_branch_used && node == V_A) {
                    return draft_probs[0];
                }
                if (stoch_alt_branch_used && node == V_A + 1u) {
                    return (stoch_alt.b1_prob > 0.0f) ? stoch_alt.b1_prob : draft_probs[1];
                }
                return (node > 0u && node - 1u < kMaxVerifyWindow) ? draft_probs[node - 1u] : 0.0f;
            };
            for (uint32_t k = 0u; k < max_d && k < kMaxVerifyWindow; ++k) {
                const uint32_t node = active_tree.anc(win_leaf, k + 1u);
                path_probs[k] = node_prob(node);
            }
            if (cm != 0u && max_d < kMaxVerifyWindow) {
                uint32_t rc = 0u;
                while (rc < TreeSpecDesc::kMaxNodes && ((cm >> rc) & 1u) == 0u) ++rc;
                path_probs[max_d] = node_prob(rc);
            }
            obs_probs = path_probs;
        }
        // Isolate DFlash2 SpecCostModel from wide V=16 SAM-skip / suffix-cache lookup rounds so
        // lookup verify timings never pollute DFlash2 cost slopes (and T>0 lookups never pollute greedy!).
        const bool isolate_cost_model = ngram_hit;
        if (!isolate_cost_model) {
            drafter_->cost_model(has_stochastic_draft).observe_round(
                V, obs_drafts, matched_drafts,
                update_acc ? obs_probs : nullptr,
                ngram_hit ? 0.0f : draft_ov_ms,
                static_cast<float>(round_verify_ms),
                static_cast<float>(round_cpu_ms),
                update_acc);
        }
        const bool is_stoch_req = (params.temperature > 0.0f);
        if (sam_skip_used) {
            drafter_->sam_skip(is_stoch_req).observe_skip(n_draft_verify, matched_drafts);
        } else if (suffix_cache_used) {
            // Feed skipped suffix-cache rounds cleanly into adaptive cooldown/momentum accounting.
            drafter_->sam_skip(is_stoch_req).tick_dflash_round();
        } else if (!ngram_hit) {
            if (win_branch == 1u && sam_alt_len > 0u && matched_drafts >= 2u) {
                drafter_->sam_skip(is_stoch_req).observe_branch_b_win(matched_drafts);
            } else {
                drafter_->sam_skip(is_stoch_req).tick_dflash_round();
            }
        }
    }

    // Update Cross-Request Suffix Cache online calibration & record completed request output into ring buffer.
    if (suffix_prop.count > 0u || suffix_cache_used) {
        suffix_cache_.observe(out_tokens.data(), static_cast<uint32_t>(out_tokens.size()));
    }
    bool hit_eos_out = stopped_on_draft_eos;
    for (int32_t t : out_tokens) {
        if (t == S::kEosTokenId || t == S::kEotTokenId) {
            hit_eos_out = true;
            break;
        }
        if (t >= 0) suffix_req_buf_.push_back(t);
    }
    suffix_req_last_pos_ = pos_;
    if (hit_eos_out && !suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        suffix_req_last_pos_ = -1;
    }

    // Feed newly emitted tokens into dynamic draft supplement + online vocab widening hysteresis
    if (drafter_) {
        const uint32_t cur_lim = drafter_->draft_vocab_limit();
        if (cur_lim > 0u && !std::getenv("EXTENSA_DRAFT_VOCAB")) {
            ++draft_oov_rounds_;
            if (!stopped_on_draft_eos && matched_drafts < n_draft_verify &&
                bonus_tok >= static_cast<int32_t>(cur_lim) &&
                bonus_tok < static_cast<int32_t>(DFlash2Drafter::kSpecialBase) &&
                !drafter_->in_supplement(bonus_tok)) {
                ++draft_oov_rej_;
            }
            if (draft_oov_rounds_ >= 24u) {
                if (draft_oov_rej_ >= 10u) {
                    const uint32_t next_lim = (cur_lim < 81920u) ? 81920u : 0u;
                    drafter_->set_draft_vocab_limit(next_lim);
                }
                draft_oov_rej_ = 0;
                draft_oov_rounds_ = 0;
            }
        }
        drafter_->add_supplement_tokens(out_tokens.data(), static_cast<uint32_t>(out_tokens.size()));
    }

    ++stats_.spec_rounds;
    stats_.spec_drafted += n_draft_verify;
    stats_.spec_accepted += (accepted - 1u);
    return true;
}

}  // namespace extensa::models::qwen4_moe
