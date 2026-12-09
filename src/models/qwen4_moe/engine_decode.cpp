#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {

bool Qwen4Engine::run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err, bool xn_ready) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_R_, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
    }
    if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
    if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
    if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
    if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
    if (has_inject) {
        if (!ops::gemv_bf16(hc.block_inject, d_xn_, d_hc_inject_, S::kHcCount, S::kHcStreamDim, stream_, err)) return false;
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe(uint32_t layer_idx, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    // 1. Router logits -> top-8 IDs & weights, start async D2H of IDs, weights, and mixed[2048] (8 KB).
    //    Record ev_router_ BEFORE shared_expert so CPU wakes up while shared_expert runs on GPU!
    prof_start();
    if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err)) return false;
    if (!kernels::moe_router_top8(d_router_logits_, d_router_ids_, d_router_weights_, stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_weights_, d_router_weights_, S::kTopK * sizeof(float), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_mixed_, d_mixed_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    // 2. Queue shared expert on GPU immediately (overlaps with CPU router classification + AVX2 misses!).
    if (!ops::gemv_mxfp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
    if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
    if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err)) return false;
    prof_end(stats_.prof_router_shared_ms);

    // Wait ONLY for router D2H (shared_expert continues executing on GPU!).
    if (!profile_) {
        if (!cuda_event_sync(ev_router_, err)) return false;
    }

    // Complete any finished background LRFU VRAM promotions (race-free).
    if (!drain_round_promotions(/*blocking=*/false, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active && cuda_event_query_ready(ps.ev_done)) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }

    // 3. Classify the 8 experts into VRAM hits (GPU) vs host RAM misses (parallel AVX2 CPU!).
    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    const uint8_t* miss_slots[S::kTopK];
    float miss_weights[S::kTopK];
    uint32_t miss_gids[S::kTopK];
    int32_t used_vram_slots[S::kTopK];

    if (layer_idx == 0 && (++lrfu_step_counter_ & 15ull) == 0) {
        lrfu_inv_decay_ /= 0.96;
        maybe_rescale_lrfu();
    }
    const float tok_inc = static_cast<float>(lrfu_inv_decay_);

    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        expert_lrfu_[gid] += tok_inc;
        expert_session_hits_[gid] += 1.0;
        const int32_t slot = expert_to_slot_[gid];
        if (slot >= 0) {
            heap_update(static_cast<uint32_t>(slot));
            h_slot_ptrs_[n_hit] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
            h_hit_weights_[n_hit] = h_router_weights_[k];
            used_vram_slots[n_hit] = slot;
            ++n_hit;
            ++stats_.expert_cache_hits;
            ++stats_.decode_expert_hits;
        } else {
            miss_slots[n_miss] = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            miss_weights[n_miss] = h_router_weights_[k];
            miss_gids[n_miss] = gid;
            ++n_miss;
            ++stats_.expert_cache_misses;
            ++stats_.decode_expert_misses;
        }
    }

    // 4. Launch GPU hits IMMEDIATELY so GPU executes VRAM hits while CPU executes host misses in parallel!
    prof_start();
    if (n_hit > 0) {
        if (!cuda_copy_h2d_async(d_slot_ptrs_, h_slot_ptrs_, n_hit * sizeof(const uint8_t*), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_hit_weights_, h_hit_weights_, n_hit * sizeof(float), stream_, err)) return false;
        if (!ops::nvfp4_experts_topk(d_slot_ptrs_, d_hit_weights_, d_mixed_, d_moe_inter_, d_block_out_,
                                     n_hit, S::kHiddenSize, S::kMoeInter,
                                     S::kGateDataOff, S::kGateScaleOff,
                                     S::kUpDataOff, S::kUpScaleOff,
                                     S::kDownDataOff, S::kDownScaleOff,
                                     S::kMetaOff, stream_, err)) {
            return false;
        }
    }

    // 5. Simultaneously compute any cold misses on 8-thread AVX2 CPU pool (zero weight PCIe traffic!).
    if (n_miss > 0) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        cpu_pool_.run_experts(miss_slots, miss_weights, n_miss, h_mixed_, h_cpu_moe_out_,
                              S::kHiddenSize, S::kMoeInter,
                              S::kGateDataOff, S::kGateScaleOff,
                              S::kUpDataOff, S::kUpScaleOff,
                              S::kDownDataOff, S::kDownScaleOff,
                              S::kMetaOff);
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();

        // Upload only 8 KB result vector!
        if (!cuda_copy_h2d_async(d_cpu_moe_out_, h_cpu_moe_out_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }

    // 6. Fuse GPU hits + CPU misses + gated shared expert in one kernel.
    if (!kernels::add_gated_shared(d_block_out_, d_shared_out_, d_shared_gate_scalar_, S::kHiddenSize,
                                   stream_, err, n_miss > 0 ? d_cpu_moe_out_ : nullptr, n_hit > 0)) {
        return false;
    }
    prof_end(stats_.prof_moe_gpu_ms);

    // 7. Race-free async Second-Chance Clock promotion on copy_stream_ (8-slot ring, tracks live working set!).
    if (n_miss > 0 && n_slots >= S::kTopK) {
        auto is_in_flight = [&](uint32_t gid) {
            for (const auto& ps : promo_ring_) {
                if (ps.active && ps.expert_gid == gid) return true;
            }
            return false;
        };
        auto is_used_slot = [&](int32_t s) {
            for (uint32_t i = 0; i < n_hit; ++i) {
                if (used_vram_slots[i] == s) return true;
            }
            for (const auto& ps : promo_ring_) {
                if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
            }
            return false;
        };

        for (uint32_t m = 0; m < n_miss; ++m) {
            const uint32_t gid = miss_gids[m];
            if (is_in_flight(gid)) continue;

            // Once all VRAM slots are full, require a 2nd miss before promoting (prevents one-hit-wonder memcpy thrash!)
            if (free_slot_cursor_ >= n_slots) {
                if (miss_seen_bit_[gid] == 0) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
                miss_seen_bit_[gid] = 0;
            }

            PromoSlot* free_ps = nullptr;
            for (auto& ps : promo_ring_) {
                if (!ps.active) { free_ps = &ps; break; }
            }
            if (!free_ps) break;

            int32_t victim = -1;
            if (free_slot_cursor_ < n_slots) {
                victim = static_cast<int32_t>(free_slot_cursor_++);
            } else if (!heap_slot_.empty()) {
                // Stage 4 C1: Exact O(log N) global minimum victim from indexed binary min-heap!
                const uint32_t cand = heap_slot_[0];
                if (!is_used_slot(static_cast<int32_t>(cand)) && expert_lrfu_[gid] >= heap_min_score() * 1.05f) {
                    victim = heap_pop_min();
                }
            }
            if (victim < 0) continue;

            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = -1;

            if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
            if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;

            const uint64_t exp_off = static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
            if (w_->pinned_experts.is_range_fully_pinned(exp_off, S::kExpertSlotBytes)) {
                if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, S::kExpertSlotBytes, copy_stream_, err)) return false;
            } else {
                std::memcpy(free_ps->h_bounce, host_base + exp_off, S::kExpertSlotBytes);
                if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, S::kExpertSlotBytes, copy_stream_, err)) return false;
            }
            if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
            free_ps->vram_slot = static_cast<uint32_t>(victim);
            free_ps->expert_gid = gid;
            free_ps->active = true;
        }
    }
    return true;
}

bool Qwen4Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    using S = Qwen4A3BShape;
    if (pos_ < 0 || static_cast<uint32_t>(pos_) >= max_ctx_) {
        err = "context length exceeded (max_ctx=" + std::to_string(max_ctx_) + ")";
        return false;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= S::kVocabSize) {
        err = "token_id out of vocab range: " + std::to_string(token_id);
        return false;
    }
    if (!wait_commit_on_stream(err)) return false;
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + 1u, err)) return false;

    const float eps = w_->config.rms_norm_eps;

    // Compute PLE row IDs now and update n-gram predecessor window.
    uint64_t ple_rows[S::kPleNumHeads];
    compute_ple_row_ids(token_id, prev_tok1_, prev_tok2_, w_->ple, ple_rows);
    prev_tok2_ = prev_tok1_;
    prev_tok1_ = token_id;

    // 1. Upload BF16 embedding row and replicate across 4 hyper-connection streams.
    const uint16_t* emb_row = w_->host_embed_tokens.data() + static_cast<size_t>(token_id) * S::kHiddenSize;
    if (!cuda_copy_h2d_async(d_emb_bf16_, emb_row, S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (!kernels::replicate_embed_bf16_to_hc(d_emb_bf16_, d_R_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;

    bool ple_fetched = false;
    auto ensure_ple_ready = [&]() -> bool {
        if (ple_fetched) return true;
        ple_fetched = true;
        if (!fetch_ple_with_cache(ple_rows, h_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_ple_raw_fp8_, h_ple_fp8_, S::kPleEmbedDim, stream_, err);
    };

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    bool attn_xn_ready = false;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block runs in-place on R BEFORE layer 1's attn_hyper_connection.
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_ple_raw_fp8_, w_->ple.weight_scale, d_ple_emb_, S::kPleEmbedDim, stream_, err))
                return false;
            if (!ops::gemv_q6(w_->ple_key_proj, d_ple_emb_, d_ple_key_raw_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_ple_key_raw_, w_->ple_norm_key, d_ple_key_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!ops::gemv_q6(w_->ple_val_proj, d_ple_emb_, d_ple_val_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_R_, w_->ple_norm_query, d_ple_query_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_gate_broadcast(d_ple_key_, d_ple_query_, d_ple_val_, d_ple_gated_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_ple_gated_, w_->ple_norm_conv, d_ple_norm_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_dilated_conv_residual(d_ple_hist_, d_ple_norm_, w_->ple_conv1d, d_ple_gated_, d_R_, S::kHcStreamDim, stream_, err))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read(lw.attn_hc, /*has_inject=*/true, err, attn_xn_ready)) return false;
        attn_xn_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_mixed_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            if (!ops::gemv_q6(lw.gdn_qkv, d_mixed_, d_gdn_qkv_in_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.gdn_z, d_mixed_, d_gdn_z_, stream_, err)) return false;
            if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b, d_mixed_, d_gdn_alpha_, d_gdn_beta_in_,
                                           1u, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                return false;
            if (!kernels::gdn_conv_silu(d_gdn_conv_hist_[gdn_idx], d_gdn_qkv_in_, lw.gdn_conv1d, d_gdn_qkv_, S::kGdnQkvDim, stream_, err))
                return false;
            float* d_q = d_gdn_qkv_;
            float* d_k = d_gdn_qkv_ + S::kGdnKeyDim;
            if (!kernels::gdn_preprocess(d_q, d_k, d_gdn_alpha_, d_gdn_beta_in_, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                         d_gdn_gate_, d_gdn_beta_, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                         eps, stream_, err)) {
                return false;
            }
            if (!kernels::gdn_recurrent_window(d_gdn_state_[gdn_idx], d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                               d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                               S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                               d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                return false;
            }
            if (!ops::gemv_q6(lw.gdn_out, d_gdn_out_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (lossless INT8 KV cache + exact MQA sparse indexer past 2048 tokens)
            prof_start();
            if (!ops::gemv_q6(lw.qsa_q, d_mixed_, d_qsa_qfull_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_k, d_mixed_, d_qsa_k_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_v, d_mixed_, d_qsa_v_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.idx_qk, d_mixed_, d_idx_qk_, stream_, err)) return false;

            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8(d_qsa_qfull_, d_qsa_k_, d_qsa_v_, lw.qsa_q_norm, lw.qsa_k_norm,
                                               d_qsa_q_, nullptr, nullptr, nullptr, nullptr, pos_,
                                               S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                               eps, w_->config.rope_theta, stream_, err, kv, rope_delta_)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k(d_idx_qk_ + S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                               d_idx_tail_[qsa_idx], nullptr, pos_,
                                               S::kIdxHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                               stream_, err, kv, rope_delta_)) {
                return false;
            }

            const int32_t seq_len = pos_ + 1;
            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            const int32_t* sel_ptr = nullptr;
            int32_t n_cells = seq_len;
            if (seq_len > budget) {
                if (!kernels::qsa_indexer_select(d_idx_qk_, lw.idx_q_ln, nullptr,
                                                 d_idx_scores_, d_idx_cells_, pos_, budget,
                                                 S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                 eps, w_->config.rope_theta, stream_, err, kv, rope_delta_)) {
                    return false;
                }
                const int32_t tail_len = seq_len & 3;
                const int32_t need_blocks = (budget - tail_len) >> 2;
                n_cells = (need_blocks << 2) + tail_len;
                sel_ptr = d_idx_cells_;
            }
            const uint32_t single_split_floats = static_cast<uint32_t>(
                std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim, 262144ull));
            if (!kernels::qsa_gqa_decode_i8_gated(d_qsa_q_, nullptr, nullptr, nullptr, nullptr,
                                                  d_qsa_qfull_, sel_ptr, d_qsa_attn_, n_cells,
                                                  S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv,
                                                  d_b_tmp8192_, single_split_floats)) {
                return false;
            }
            if (!ops::gemv_q6(lw.qsa_o, d_qsa_attn_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention Hyper-Connection Write + MLP Hyper-Connection Read
        prof_start();
        if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_, lw.mlp_hc.hc_norm,
                                               d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
            return false;
        if (!run_hyper_conn_read(lw.mlp_hc, /*has_inject=*/true, err, /*xn_ready=*/true)) return false;
        prof_end(stats_.prof_hc_ms);

        // Overlap PLE NVMe io_uring fetch with Layer 0's GPU attention + hyper-connection work!
        if (l == 0) {
            if (!ensure_ple_ready()) return false;
        }

        // MoE (Router + Shared Expert + Top-8 Routed NVFP4 Experts)
        if (!resolve_and_run_moe(l, err)) return false;

        // Fused MLP Hyper-Connection Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   w_->layers[l + 1u].attn_hc.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            attn_xn_ready = true;
        } else if (l + 1u == S::kNumLayers && compute_logits) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   w_->final_hc_mixer.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            attn_xn_ready = true;
        } else {
            if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            attn_xn_ready = false;
        }
        prof_end(stats_.prof_hc_ms);

        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_R_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (drafter_) {
        if (!drafter_->commit(1, pos_, stream_, err)) return false;
    }

    if (compute_logits) {
        prof_start();
        if (!run_hyper_conn_read(w_->final_hc_mixer, /*has_inject=*/false, err, attn_xn_ready)) return false;
        if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        prof_end(stats_.prof_lm_head_ms);
    }

    ++pos_;
    const size_t old_hist = history_tokens_.size();
    history_tokens_.push_back(token_id);
    ngram_index_range(old_hist, history_tokens_.size());
    ++stats_.tokens_processed;
    return true;
}

bool Qwen4Engine::run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_b_R_, hc.hc_norm, d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch)) {
            return false;
        }
    }
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = std::min<uint32_t>(8u, batch - off);
        // Fused 4-way Split-K Q6 hc.down + block_inject (68 blocks) + 2-tile 64-block hc.up + silu + pre_gated_mix -> 2 kernels!
        // Uses d_b_hc_gate_ (completely free here!) for the 32 KB split-K partial. Zero d_w_bf16_scratch_ needed!
        if (!ops::hc_read_fused_q6_fp8_batch(hc.down, hc.up,
                                             d_b_xn_ + static_cast<size_t>(off) * S::kHcStreamDim,
                                             d_b_hc_gate_,
                                             d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                             b, stream_, err,
                                             has_inject ? hc.block_inject : nullptr,
                                             has_inject ? (d_b_hc_inject_ + static_cast<size_t>(off) * S::kHcCount) : nullptr)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];

    // 1. Batched Router + top-8 + ONE D2H of all batch router IDs, weights & mixed vectors!
    if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, err))
        return false;
    if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, stream_, err, batch)) {
        return false;
    }
    const bool all_vram = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts);
    if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), stream_, err)) return false;
    if (!all_vram) {
        if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    const bool join_prof = (profile_ && verify_mode);
    static const bool disable_dev_plan = (std::getenv("EXTENSA_DISABLE_DEV_PLAN") != nullptr &&
                                          std::atoi(std::getenv("EXTENSA_DISABLE_DEV_PLAN")) != 0);
    static const bool force_midround = (std::getenv("EXTENSA_MIDROUND_PROMO") != nullptr &&
                                        std::atoi(std::getenv("EXTENSA_MIDROUND_PROMO")) != 0);
    const bool use_device_plan = (!disable_dev_plan && !force_midround && verify_mode && !all_vram &&
                                  batch <= kMaxVerifyWindow && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
                                  free_slot_cursor_ >= n_slots && !device_expert_map_dirty_);

    // 2. Batched Shared Expert (overlaps with router D2H & CPU classification!)
    //    Stage 5B: When use_device_plan is active, moe_plan_route_batch + nvfp4_experts_batch_grouped
    //    launch IMMEDIATELY on stream_ right behind shared_expert with ZERO host ev_router_ sync!
    if (use_device_plan) {
        if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                           d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                           cache_base, S::kExpertSlotBytes, batch,
                                           d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                           d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
            return false;
        }
    }
    for (uint32_t off = 0u; off < batch; off += 16u) {
        const uint32_t b = std::min<uint32_t>(16u, batch - off);
        if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                  lw.shared_expert_gate,
                                                  d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                  d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                  reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                  d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                  d_b_small_b_ + off, b, stream_, err)) {
            return false;
        }
    }
    const bool use_sm61_q8 = blas_.is_sm61();
    auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    const size_t x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
    auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    const size_t inter_q8_bytes = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);

    if (use_device_plan) {
        bool ok_hits = false;
        if (use_sm61_q8) {
            ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                S::kGateDataOff, S::kGateScaleOff,
                S::kUpDataOff, S::kUpScaleOff,
                S::kDownDataOff, S::kDownScaleOff,
                S::kMetaOff, stream_, err, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        } else {
            ok_hits = ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                S::kGateDataOff, S::kGateScaleOff,
                S::kUpDataOff, S::kUpScaleOff,
                S::kDownDataOff, S::kDownScaleOff,
                S::kMetaOff, stream_, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/true,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (!ok_hits) {
            return false;
        }
        if (join_prof) {
            if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
        }
    }

    if (!cuda_event_sync(ev_router_, err)) return false;
    const auto t_rtr_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Drain completed inter-round and legacy ring promotions (when not frozen by use_device_plan)
    if (!use_device_plan) {
        if (!drain_round_promotions(/*blocking=*/false, err)) return false;
        for (auto& ps : promo_ring_) {
            if (ps.active && cuda_event_query_ready(ps.ev_done)) {
                if (ps.vram_slot < active_expert_slots_) {
                    slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                    expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                    heap_push(ps.vram_slot);
                    device_expert_map_dirty_ = true;
                }
                ps.active = false;
            }
        }
    }

    // 3. Group BOTH VRAM hits (GPU) AND host misses (CPU) by unique expert ID using zero-heap stack arrays!
    uint8_t tok_has_miss[kMaxPrefillBatch]{};
    uint32_t tok_n_hit[kMaxPrefillBatch]{};
    int32_t layer_used_slots[kMaxPrefillBatch * S::kTopK]{};
    uint32_t n_used_slots = 0;

    uint32_t hit_tok[S::kNumExperts][kMaxPrefillBatch];
    float hit_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t hit_cnt[S::kNumExperts]{};
    uint32_t active_hit_exps[S::kNumExperts];
    uint32_t num_unique_hits = 0;

    uint32_t miss_tok[S::kNumExperts][kMaxPrefillBatch];
    float miss_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t miss_cnt[S::kNumExperts]{};
    uint32_t active_miss_exps[S::kNumExperts];
    uint32_t num_unique_misses = 0;

    // Stage 4 C1 + Phase 3: O(1) lazy global LRFU decay (stable 0.996 in steady state; gentle 0.990
    // ONLY during severe cold spikes so core hot experts are never eroded on T>0 workloads!).
    if (layer_idx == 0) {
        if (verify_mode) {
            round_decode_hits_ = 0;
            round_decode_misses_ = 0;
        }
        ++lrfu_step_counter_;
        const bool cold_spike = (verify_mode && (decode_miss_ema_ >= 0.42f ||
                                                 (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f)));
        const double decay = cold_spike ? 0.990 : 0.996;
        lrfu_inv_decay_ /= decay;
        maybe_rescale_lrfu();
    }

    uint32_t layer_hit_pairs = 0;
    uint32_t layer_miss_pairs = 0;
    for (uint32_t t = 0; t < batch; ++t) {
        uint32_t n_hit = 0;
        uint32_t n_miss = 0;
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_b_ids_[t * S::kTopK + k]);
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_session_hits_[gid] += 1.0;
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) {
                const uint8_t c = hit_cnt[e];
                if (c == 0) {
                    active_hit_exps[num_unique_hits++] = e;
                    layer_used_slots[n_used_slots++] = slot;
                }
                hit_tok[e][c] = t;
                hit_w[e][c] = h_b_weights_[t * S::kTopK + k];
                hit_cnt[e] = c + 1u;
                ++n_hit;
                ++layer_hit_pairs;
                ++stats_.expert_cache_hits;
                if (verify_mode) ++stats_.decode_expert_hits;
            } else {
                const uint8_t c = miss_cnt[e];
                if (c == 0) active_miss_exps[num_unique_misses++] = e;
                miss_tok[e][c] = t;
                miss_w[e][c] = h_b_weights_[t * S::kTopK + k];
                miss_cnt[e] = c + 1u;
                ++n_miss;
                ++layer_miss_pairs;
                ++stats_.expert_cache_misses;
                if (verify_mode) ++stats_.decode_expert_misses;
            }
        }
        tok_n_hit[t] = n_hit;
        tok_has_miss[t] = n_miss > 0 ? 1 : 0;
    }
    if (verify_mode) {
        round_decode_hits_ += layer_hit_pairs;
        round_decode_misses_ += layer_miss_pairs;
    }

    // Launch grouped GPU hits IMMEDIATELY (skipped when Stage 5B device moe_plan already launched them!)
    uint32_t total_hit_pairs = 0;
    if (!use_device_plan) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            h_g_unique_slots_[u] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
            h_g_unique_off_[u] = total_hit_pairs;
            const uint32_t cnt = hit_cnt[e];
            h_g_unique_cnt_[u] = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                h_g_pair_tok_[total_hit_pairs] = hit_tok[e][i];
                h_g_pair_w_[total_hit_pairs] = hit_w[e][i];
                ++total_hit_pairs;
            }
        }

        if (num_unique_hits > 0) {
            // Single contiguous 6 KB H2D copy for all 5 grouped metadata arrays (replaces 5 separate CUDA calls!)
            if (!cuda_copy_h2d_async(d_g_unique_slots_, h_g_unique_slots_, 6144u, stream_, err)) return false;
            bool ok_hits = false;
            if (use_sm61_q8) {
                ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    S::kGateDataOff, S::kGateScaleOff,
                    S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff,
                    S::kMetaOff, stream_, err, /*zero_out=*/true,
                    /*x_q8_ready=*/false);
            } else {
                ok_hits = ops::nvfp4_experts_batch_grouped(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    S::kGateDataOff, S::kGateScaleOff,
                    S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff,
                    S::kMetaOff, stream_, err, /*zero_out=*/true,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_hits) {
                return false;
            }
        }
        if (join_prof) {
            if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
        }
    } else if (join_prof) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) total_hit_pairs += hit_cnt[active_hit_exps[u]];
    }

    // 4. Phase 4 Selective Multi-Token PCIe Miss-Splitting + Promote-in-Place + Concurrent AVX-VNNI CPU!
    //    LPT-sort misses by descending token count: route high-multiplicity pinned misses (cnt >= threshold)
    //    ONCE over copy_stream_ to a promote-in-place victim slot or staging buffer on Blackwell, while
    //    cpu_pool_ crunches cnt < threshold (or unpinned) misses concurrently!
    double layer_cpu_compute_ms = 0.0;
    uint32_t total_miss_pairs_prof = 0;
    uint8_t tok_has_pcie_miss[kMaxPrefillBatch]{};
    uint8_t tok_has_cpu_miss[kMaxPrefillBatch]{};
    if (num_unique_misses > 0) {
        if (num_unique_misses > 1u) {
            std::sort(active_miss_exps, active_miss_exps + num_unique_misses, [&](uint32_t a, uint32_t b) {
                return miss_cnt[a] > miss_cnt[b];
            });
        }

        static const bool reuse_gate_enabled = []() {
            const char* env = std::getenv("EXTENSA_CACHE_REUSE_GATE");
            return !(env != nullptr && env[0] == '0' && env[1] == '\0');
        }();
        const bool can_pcie_split = (verify_mode && !all_vram && decode_pcie_min_cnt_ > 0u &&
                                     d_decode_pcie_stage_ != nullptr && d_p_unique_slots_ != nullptr &&
                                     cache_base != nullptr && host_base != nullptr);
        const bool severe_spike_now =
            (decode_miss_ema_ >= 0.42f || (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
        const float inplace_hyst = reuse_gate_enabled ? (severe_spike_now ? 1.06f : 1.15f)
                                                      : (severe_spike_now ? 1.02f : 1.05f);
        const bool gpu_out_zeroed = (use_device_plan || num_unique_hits > 0u);

        uint32_t u_pcie = 0u;
        uint32_t stage_used = 0u;
        uint32_t total_pcie_pairs = 0u;
        PinnedArena::H2DBatchCopy pcie_copies[kMaxDecodePciePerLayer];

        const uint8_t* m_slots[S::kNumExperts];
        uint32_t m_off[S::kNumExperts];
        uint32_t m_cnt[S::kNumExperts];
        uint32_t m_ptok[kMaxPrefillBatch * S::kTopK];
        float m_pw[kMaxPrefillBatch * S::kTopK];
        uint32_t u_cpu_total = 0u;
        uint32_t total_cpu_pairs = 0u;

        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const uint32_t cnt = miss_cnt[e];
            const uint64_t exp_off = static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            const uint8_t* src_host = host_base + exp_off;
            total_miss_pairs_prof += cnt;

            const bool exp_pinned = can_pcie_split && w_->pinned_experts.is_range_fully_pinned(exp_off, S::kExpertSlotBytes);
            uint8_t* pcie_dst = nullptr;
            if (can_pcie_split && u_pcie < kMaxDecodePciePerLayer &&
                should_pcie_split_decode_miss(cnt, decode_pcie_min_cnt_, exp_pinned, /*has_target_slot=*/true)) {
                // Promote-in-place first: if this multi-token miss qualifies for VRAM promotion, DMA straight into
                // a race-free victim slot (empty or earlier layer < layer_idx) to eliminate a second PCIe copy!
                if (n_slots >= S::kTopK && !force_midround && promo_queued_bit_[gid] == 0) {
                    const float proj_sc =
                        expert_lrfu_[gid] + static_cast<float>(static_cast<double>(cnt) * lrfu_inv_decay_);
                    const int32_t victim = try_claim_inplace_victim(layer_idx, proj_sc, inplace_hyst);
                    if (victim >= 0) {
                        pcie_dst = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
                        promo_queued_bit_[gid] = 1;
                        in_place_round_promos_.push_back(PendingPromo{static_cast<uint32_t>(victim), gid});
                        ++stats_.decode_pcie_inplace_promos;
                    }
                }
                if (pcie_dst == nullptr && stage_used < kDecodePcieStageSlots) {
                    pcie_dst = d_decode_pcie_stage_ + static_cast<uint64_t>(stage_used++) * S::kExpertSlotBytes;
                }
            }

            if (pcie_dst != nullptr) {
                pcie_copies[u_pcie] = PinnedArena::H2DBatchCopy{pcie_dst, exp_off, S::kExpertSlotBytes};
                h_p_unique_slots_[u_pcie] = pcie_dst;
                h_p_unique_off_[u_pcie] = total_pcie_pairs;
                h_p_unique_cnt_[u_pcie] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    h_p_pair_tok_[total_pcie_pairs] = tok;
                    h_p_pair_w_[total_pcie_pairs] = miss_w[e][i];
                    tok_has_pcie_miss[tok] = 1u;
                    ++total_pcie_pairs;
                }
                ++u_pcie;
                ++stats_.decode_pcie_split_experts;
            } else {
                m_slots[u_cpu_total] = src_host;
                m_off[u_cpu_total] = total_cpu_pairs;
                m_cnt[u_cpu_total] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    m_ptok[total_cpu_pairs] = tok;
                    m_pw[total_cpu_pairs] = miss_w[e][i];
                    tok_has_cpu_miss[tok] = 1u;
                    ++total_cpu_pairs;
                }
                ++u_cpu_total;
            }
        }

        // Launch PCIe-split GPU misses IMMEDIATELY on stream_ (batched DMA on copy_stream_ overlaps Blackwell compute with cpu_pool_!)
        if (u_pcie > 0u) {
            if (!w_->pinned_experts.copy_h2d_batch_async(pcie_copies, u_pcie, copy_stream_, err)) return false;
            if (!cuda_event_record(ev_pcie_dma_done_, copy_stream_, err)) return false;
            if (!cuda_copy_h2d_async(d_p_unique_slots_, h_p_unique_slots_, 6144u, stream_, err)) return false;
            if (!cuda_stream_wait_event(stream_, ev_pcie_dma_done_, err)) return false;
            bool ok_pcie = false;
            if (use_sm61_q8) {
                ok_pcie = ops::nvfp4_experts_batch_grouped_q8(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie,
                    d_p_pair_tok_, d_p_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    S::kGateDataOff, S::kGateScaleOff,
                    S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff,
                    S::kMetaOff, stream_, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_q8_ready=*/gpu_out_zeroed);
            } else {
                ok_pcie = ops::nvfp4_experts_batch_grouped(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie,
                    d_p_pair_tok_, d_p_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    S::kGateDataOff, S::kGateScaleOff,
                    S::kUpDataOff, S::kUpScaleOff,
                    S::kDownDataOff, S::kDownScaleOff,
                    S::kMetaOff, stream_, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_pcie) {
                return false;
            }
            if (join_prof) {
                if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
            }
        }

        // Concurrently compute remaining cnt < threshold (or unpinned) misses on AVX-VNNI CPU pool!
        if (u_cpu_total > 0u) {
            const auto t_cpu0 = std::chrono::steady_clock::now();
            bool igpu_dispatched = false;
            uint32_t u_igpu = 0u;
            if (igpu_enabled_ && vk_igpu_.is_ready() && u_cpu_total >= igpu_min_u_ &&
                batch <= ops::VkIgpuNvfp4::kMaxBatch) {
                if (igpu_frac_ >= 0.99f) {
                    u_igpu = std::min<uint32_t>(u_cpu_total, ops::VkIgpuNvfp4::kMaxUnique);
                } else {
                    u_igpu = std::clamp<uint32_t>(
                        static_cast<uint32_t>(std::lround(static_cast<float>(u_cpu_total) * igpu_frac_)),
                        1u, std::min<uint32_t>(u_cpu_total - 1u, ops::VkIgpuNvfp4::kMaxUnique));
                }
                igpu_dispatched = vk_igpu_.submit_grouped_misses(
                    m_slots, m_off, m_cnt, u_igpu, m_ptok, m_pw, h_b_mixed_, batch);
                if (!igpu_dispatched) u_igpu = 0u;
            }
            const uint32_t u_cpu = u_cpu_total - u_igpu;
            if (u_cpu > 0u) {
                cpu_pool_.run_grouped_misses(m_slots + u_igpu, m_off + u_igpu, m_cnt + u_igpu, u_cpu, m_ptok, m_pw,
                                             h_b_mixed_, h_b_cpu_out_, batch, S::kHiddenSize, S::kMoeInter,
                                             S::kGateDataOff, S::kGateScaleOff,
                                             S::kUpDataOff, S::kUpScaleOff,
                                             S::kDownDataOff, S::kDownScaleOff,
                                             S::kMetaOff,
                                             join_prof ? &stats_.cpu_prof : nullptr);
            }
            if (igpu_dispatched) {
                vk_igpu_.wait_and_accum(h_b_cpu_out_, batch, S::kHiddenSize, /*overwrite=*/(u_cpu == 0u));
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
            layer_cpu_compute_ms = cpu_ms;
            stats_.miss_h2d_ms += cpu_ms;
            if (join_prof) {
                if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
            }
            if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
        } else if (join_prof) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
        }
    } else {
        if (join_prof) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
        }
    }
    const auto t_cpu_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Stage 4 C1+C3+C4: Mild exposed-criticality weighted LRFU + O(log N) exact min-heap updates!
    // Always weight resident hits >= 1.0x so 100%-hitting layers are NEVER cannibalized by the global min-heap!
    {
        const double est_gpu_ms = 0.023 + 0.00644 * static_cast<double>(num_unique_hits);
        const double exp_mult = (num_unique_misses > 0 && layer_cpu_compute_ms > est_gpu_ms) ? 1.25 : 1.00;
        const double scale = exp_mult * lrfu_inv_decay_;
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(hit_cnt[e]) * scale);
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) heap_update(static_cast<uint32_t>(slot));
        }
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(miss_cnt[e]) * scale);
        }
    }

    // 5. Fuse GPU hits + PCIe-split GPU misses + CPU misses + gated shared expert for ALL tokens in ONE launch!
    (void) tok_has_miss;
    uint32_t has_gpu_mask = 0u;
    uint32_t has_cpu_mask = 0u;
    for (uint32_t t = 0; t < batch; ++t) {
        if (tok_n_hit[t] > 0 || tok_has_pcie_miss[t] != 0u) has_gpu_mask |= (1u << t);
        if (tok_has_cpu_miss[t] != 0u) has_cpu_mask |= (1u << t);
    }
    if (!kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                         has_cpu_mask ? d_b_tmp8192_ : nullptr,
                                         has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, stream_, err)) {
        return false;
    }
    if (join_prof) {
        if (!cuda_event_record(ev_combine_done_, stream_, err)) return false;
        if (!cuda_event_sync(ev_combine_done_, err)) return false;
        const double g_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_gpu_done_));
        const double join_gpu_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_pre_h2d_));
        const double cpu_bubble_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_gpu_done_, ev_pre_h2d_)));
        const double ret_comb_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_pre_h2d_, ev_combine_done_)));
        const double c_ms = std::chrono::duration<double, std::milli>(t_cpu_ready - t_rtr_ready).count();
        auto& lj = stats_.layer_join[layer_idx];
        lj.calls += 1;
        lj.hit_pairs += total_hit_pairs;
        lj.miss_pairs += total_miss_pairs_prof;
        lj.unique_hits += num_unique_hits;
        lj.unique_misses += num_unique_misses;
        lj.gpu_arm_ms += g_ms;
        lj.cpu_arm_ms += c_ms;
        lj.cpu_compute_ms += layer_cpu_compute_ms;
        lj.join_max_ms += std::max(g_ms, c_ms);
        lj.join_gpu_ms += join_gpu_ms;
        lj.cpu_bubble_ms += cpu_bubble_ms;
        lj.gpu_excess_ms += std::max(0.0, g_ms - c_ms);
        lj.return_combine_ms += ret_comb_ms;
        if (c_ms > g_ms) lj.cpu_bound_calls += 1;
    }

    // 6. Phase 3 + Phase 9C Reuse-Gated Round-Boundary Expert Promotion (planned off-path after lm_head!):
    //    Queues up to 2 qualifying misses per layer; requires proven reuse (miss_cnt >= 2 or recent repeat
    //    within 32 steps) AND hysteresis margin over the coldest resident VRAM victim to prevent burst thrashing.
    if (num_unique_misses > 0 && n_slots >= S::kTopK) {
        if (expert_last_miss_step_.size() != S::kTotalExperts) {
            expert_last_miss_step_.assign(S::kTotalExperts, 0u);
        }
        static const bool reuse_gate_enabled = []() {
            const char* env = std::getenv("EXTENSA_CACHE_REUSE_GATE");
            return !(env != nullptr && env[0] == '0' && env[1] == '\0');
        }();
        const uint32_t cur_step = static_cast<uint32_t>(lrfu_step_counter_);
        const bool cache_full = (free_slot_cursor_ >= n_slots);
        if (cache_full && verify_mode && !force_midround) {
            const bool severe_spike = (decode_miss_ema_ >= 0.42f ||
                                       (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
            const float min_victim_sc = heap_min_score();
            const float legacy_thresh = min_victim_sc * (severe_spike ? 1.02f : 1.05f);
            constexpr uint32_t kMaxLayerPromoCand = 2u;
            uint32_t cand_gids[kMaxLayerPromoCand]{};
            float cand_scores[kMaxLayerPromoCand]{};
            uint32_t n_cand = 0u;

            for (uint32_t mi = 0; mi < num_unique_misses; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                const uint32_t prev_step = expert_last_miss_step_[gid];
                expert_last_miss_step_[gid] = cur_step;
                const uint32_t steps_since =
                    (prev_step > 0u && cur_step >= prev_step) ? (cur_step - prev_step) : 0xFFFFFFFFu;
                const float sc = expert_lrfu_[gid];
                if (promo_queued_bit_[gid] != 0) continue;
                if (reuse_gate_enabled) {
                    if (!should_admit_expert_swap(sc, min_victim_sc, miss_cnt[e], steps_since, severe_spike)) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                } else {
                    if (miss_cnt[e] < 2u && miss_seen_bit_[gid] == 0) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                    if (sc < legacy_thresh) continue;
                }

                // Keep top kMaxLayerPromoCand candidates in this layer by LRFU score.
                if (n_cand < kMaxLayerPromoCand) {
                    uint32_t pos = n_cand++;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                } else if (sc > cand_scores[kMaxLayerPromoCand - 1u]) {
                    uint32_t pos = kMaxLayerPromoCand - 1u;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                }
            }
            for (uint32_t ci = 0u; ci < n_cand; ++ci) {
                const uint32_t gid = cand_gids[ci];
                promo_queued_bit_[gid] = 1;
                promo_queue_.push_back(gid);
            }
        } else {
            auto is_used = [&](int32_t s) {
                for (uint32_t i = 0; i < n_used_slots; ++i) if (layer_used_slots[i] == s) return true;
                for (const auto& ps : promo_ring_) if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
                return false;
            };
            uint32_t promoted_this_layer = 0;
            const uint32_t max_promo = cache_full ? 1u : 8u;
            for (uint32_t mi = 0; mi < num_unique_misses && promoted_this_layer < max_promo; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (promo_queued_bit_[gid] != 0) continue;
                if (cache_full && miss_cnt[e] < 2u) {
                    if (miss_seen_bit_[gid] == 0) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                    miss_seen_bit_[gid] = 0;
                }
                bool in_flight = false;
                PromoSlot* free_ps = nullptr;
                for (auto& ps : promo_ring_) {
                    if (ps.active && ps.expert_gid == gid) in_flight = true;
                    if (!ps.active && !free_ps) free_ps = &ps;
                }
                if (in_flight) continue;
                if (!free_ps) break;

                int32_t victim = -1;
                if (free_slot_cursor_ < n_slots) {
                    victim = static_cast<int32_t>(free_slot_cursor_++);
                } else if (!heap_slot_.empty()) {
                    const float min_sc = heap_min_score();
                    if (expert_lrfu_[gid] >= min_sc * 1.05f) {
                        std::vector<uint32_t> skipped;
                        while (!heap_slot_.empty()) {
                            const int32_t cand = heap_pop_min();
                            if (cand < 0) break;
                            if (!is_used(cand)) {
                                const int32_t eg = slot_to_expert_[cand];
                                const float sc = (eg >= 0) ? expert_lrfu_[eg] : -1.0f;
                                if (expert_lrfu_[gid] >= sc * 1.05f) {
                                    victim = cand;
                                } else {
                                    skipped.push_back(static_cast<uint32_t>(cand));
                                }
                                break;
                            }
                            skipped.push_back(static_cast<uint32_t>(cand));
                            if (skipped.size() >= 16u) break;
                        }
                        for (uint32_t s : skipped) heap_push(s);
                    }
                }
                if (victim < 0) continue;

                const int32_t old_exp = slot_to_expert_[victim];
                if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
                slot_to_expert_[victim] = -1;
                device_expert_map_dirty_ = true;
                if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
                if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;
                const uint64_t exp_off = static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
                if (w_->pinned_experts.is_range_fully_pinned(exp_off, S::kExpertSlotBytes)) {
                    if (!w_->pinned_experts.copy_h2d_async(dst_vram, exp_off, S::kExpertSlotBytes, copy_stream_, err)) return false;
                } else {
                    std::memcpy(free_ps->h_bounce, host_base + exp_off, S::kExpertSlotBytes);
                    if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, S::kExpertSlotBytes, copy_stream_, err)) return false;
                }
                if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
                free_ps->vram_slot = static_cast<uint32_t>(victim);
                free_ps->expert_gid = gid;
                free_ps->active = true;
                ++promoted_this_layer;
            }
        }
    }
    return true;
}

bool Qwen4Engine::forward_chunk(const int32_t* token_ids,
                                uint32_t batch,
                                bool compute_last_logits,
                                std::string& err,
                                bool verify_mode,
                                bool greedy_verify,
                                int32_t* verify_argmax_out_dev,
                                int32_t* verify_topk_ids_dev,
                                float* verify_topk_vals_dev,
                                uint32_t verify_topk_k,
                                uint32_t branch_split,
                                const uint16_t* vision_embs_bf16,
                                uint32_t* vision_cursor,
                                uint32_t vision_emb_count,
                                const int32_t* d_mrope_pos3d_all) {
    using S = Qwen4A3BShape;
    if (batch == 0) return true;
    if (batch == 1 && !verify_mode && vision_embs_bf16 == nullptr && d_mrope_pos3d_all == nullptr) {
        return forward_token(token_ids[0], compute_last_logits, err);
    }
    if (pos_ < 0 || static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "context length exceeded in forward_chunk";
        return false;
    }
    if (verify_mode && (!drafter_ || batch > kMaxVerifyWindow)) {
        err = "invalid verify_mode batch size";
        return false;
    }

    static const bool promo_nowait = []() {
        const char* env = std::getenv("EXTENSA_PROMO_NOWAIT");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    if (!wait_commit_on_stream(err)) return false;
    // Phase 9C NOWAIT drain: victims are already detached from expert_to_slot_ when DMA launches, so if a burst
    // promo batch is still in flight on copy_stream_, never stall the next verify round waiting on it!
    if (!drain_round_promotions(/*blocking=*/verify_mode && !promo_nowait, err)) return false;
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + batch, err)) return false;
    // Stage 5B: Sync 40 KB expert_to_slot_ mirror to GPU ONCE per round when frozen mid-round!
    if (verify_mode && free_slot_cursor_ >= active_expert_slots_ && d_expert_to_slot_ != nullptr) {
        bool any_ring = false;
        for (const auto& ps : promo_ring_) {
            if (ps.active) { any_ring = true; break; }
        }
        if (any_ring) {
            if (!cuda_stream_sync(copy_stream_, err)) return false;
            for (auto& ps : promo_ring_) {
                if (ps.active) {
                    if (ps.vram_slot < active_expert_slots_) {
                        slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                        expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                        heap_push(ps.vram_slot);
                        device_expert_map_dirty_ = true;
                    }
                    ps.active = false;
                }
            }
        }
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), stream_, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
    }
    const float eps = w_->config.rms_norm_eps;
    const int32_t base_pos = pos_;

    // Zero-copy immutable ReplaySSM + Stage 4 R4 immutable conv/PLE verify:
    // During verify_mode, d_gdn_state_, d_gdn_conv_hist_, and d_ple_hist_ are read-only;
    // exact commit runs once after accept for all 30 GDN layers + PLE!
    auto q6_proj = [&](const ops::Q6Matrix& m, const float* x, float* y) -> bool {
        if (batch <= 8u) {
            return ops::gemv_q6_batch(m, x, y, batch, stream_, err);
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = std::min<uint32_t>(8u, batch - off);
            if (!ops::gemv_q6_batch(m, x + static_cast<size_t>(off) * m.cols,
                                    y + static_cast<size_t>(off) * m.rows, b, stream_, err)) {
                return false;
            }
        }
        return true;
    };

    // 1. Compute all PLE row IDs & gather embeddings into persistent pinned host buffers
    //    When branch_split > 0, tokens [branch_split..batch-1] fork from token_ids[0] (anchor)!
    std::vector<uint64_t> ple_rows(batch * S::kPleNumHeads);
    const int32_t init_prev1 = prev_tok1_;
    int32_t cur_p1 = prev_tok1_;
    int32_t cur_p2 = prev_tok2_;
    for (uint32_t t = 0; t < batch; ++t) {
        if (branch_split > 0u && t == branch_split) {
            cur_p2 = init_prev1;
            cur_p1 = token_ids[0];
        }
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            return false;
        }
        compute_ple_row_ids(tok, cur_p1, cur_p2, w_->ple, ple_rows.data() + t * S::kPleNumHeads);
        cur_p2 = cur_p1;
        cur_p1 = tok;
        if (branch_split == 0u || t < branch_split) {
            prev_tok2_ = prev_tok1_;
            prev_tok1_ = tok;
        }
        if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
            tok == vision_.config().image_token_id) {
            if (*vision_cursor >= vision_emb_count) {
                err = "vision embedding cursor overflow in forward_chunk";
                return false;
            }
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        } else {
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        w_->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        }
    }

    if (!cuda_copy_h2d_async(d_b_emb_bf16_, h_b_emb_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (!kernels::replicate_embed_bf16_to_hc(d_b_emb_bf16_, d_b_R_, S::kHiddenSize, S::kHcCount, stream_, err, batch)) {
        return false;
    }

    // Defer PLE NVMe io_uring batch fetch until after Layer 0's GPU attention + HC work is queued
    // so NVMe I/O overlaps with Layer 0 on the GPU (PLE is not consumed until Layer 1)!
    bool ple_batch_fetched = false;
    auto ensure_ple_batch_ready = [&]() -> bool {
        if (ple_batch_fetched) return true;
        ple_batch_fetched = true;
        if (!fetch_ple_batch_with_cache(ple_rows.data(), batch, h_b_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_b_ple_fp8_, h_b_ple_fp8_, batch * S::kPleEmbedDim, stream_, err);
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    bool attn_xn_ready = false;

    auto prof_start = [&]() {
        if (profile_ && verify_mode) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_ && verify_mode) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block (fully batched: 5 launches + 0 D2D copies, inline verify small snapshots!)
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_batch_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, w_->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, stream_, err))
                return false;
            if (!q6_proj(w_->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_)) return false;
            if (!q6_proj(w_->ple_val_proj, d_b_tmp2048_, d_b_block_out_)) return false;
            if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_key, d_b_xn_, S::kHiddenSize, S::kHcCount, eps,
                                             stream_, err, batch))
                return false;
            if (!kernels::rmsnorm_per_stream(d_b_R_, w_->ple_norm_query, d_b_hc_gate_, S::kHiddenSize, S::kHcCount, eps,
                                             stream_, err, batch))
                return false;
            if (!kernels::ple_gate_broadcast(d_b_xn_, d_b_hc_gate_, d_b_block_out_, d_b_tmp8192_, S::kHiddenSize,
                                             S::kHcCount, stream_, err, batch))
                return false;
            float* ple_norm_buf = verify_mode ? d_verify_ple_norm_ : d_b_xn_;
            if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_conv, ple_norm_buf, S::kHiddenSize, S::kHcCount, eps,
                                             stream_, err, batch))
                return false;
            if (!kernels::ple_dilated_conv_residual_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d, d_b_tmp8192_, d_b_R_,
                                                           S::kHcStreamDim, batch, stream_, err,
                                                           nullptr, 0, 0, /*write_hist=*/!verify_mode, branch_split))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, err, attn_xn_ready)) return false;
        attn_xn_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            float* gdn_conv_in = verify_mode
                ? (d_verify_gdn_conv_in_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_tmp8192_;
            if (!q6_proj(lw.gdn_qkv, d_b_mixed_, gdn_conv_in)) return false;
            if (!q6_proj(lw.gdn_z, d_b_mixed_, d_b_tmp4096_)) return false;
            for (uint32_t off = 0u; off < batch; off += 8u) {
                const uint32_t b = std::min<uint32_t>(8u, batch - off);
                if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b,
                                               d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                               d_b_small_a_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                               d_b_small_b_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                               b, S::kGdnValHeads, S::kHiddenSize, stream_, err)) {
                    return false;
                }
            }

            // Stage 4 R4: Immutable GDN conv history during verify_mode (pre-conv QKV saved in d_verify_gdn_conv_in_,
            // exact commit runs once after accept — eliminates 21 MiB small-state snapshot ring!)
            float* qkv_base = verify_mode
                ? (d_verify_gdn_qkv_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_xn_;      // [batch, 8192] free during GDN attention!
            float* gate_base = verify_mode
                ? (d_verify_gdn_gate_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_a_; // overwritten in-place after alpha read
            float* beta_base = verify_mode
                ? (d_verify_gdn_beta_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_b_; // overwritten in-place after beta_in read

            if (!kernels::gdn_conv_silu_window(d_gdn_conv_hist_[gdn_idx], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                                               batch, S::kGdnQkvDim,
                                               nullptr, 0, 0,
                                               stream_, err, /*write_hist=*/!verify_mode, branch_split)) {
                return false;
            }
            if (!kernels::gdn_preprocess_window(qkv_base, d_b_small_a_, d_b_small_b_,
                                                lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                                                batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                                eps, stream_, err)) {
                return false;
            }
            // ReplaySSM immutable FP32 verify: read d_gdn_state_[g] without writing back during verify_mode
            // (zero GDDR7 write traffic + eliminates 60 MiB snapshot; exact commit happens once after accept!).
            // Stage 3B: 4-CTA/head (128 CTAs) eliminates 26-SM wave tail using free d_b_hc_gate_ as raw output scratch.
            if (!kernels::gdn_recurrent_window(d_gdn_state_[gdn_idx], qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                               batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                               S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                               d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                               d_b_hc_gate_, branch_split)) {
                return false;
            }
            if (!q6_proj(lw.gdn_out, d_b_tmp4096_, d_b_block_out_)) return false;
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (batched prep + batched indexer append + batched dense GQA window when <= budget!)
            prof_start();
            if (!q6_proj(lw.qsa_q, d_b_mixed_, d_b_tmp8192_)) return false;
            if (!q6_proj(lw.qsa_k, d_b_mixed_, d_b_tmp512_c_)) return false;
            if (!q6_proj(lw.qsa_v, d_b_mixed_, d_b_tmp512_b_)) return false;
            if (!q6_proj(lw.idx_qk, d_b_mixed_, d_b_tmp512_)) return false;

            // Reuse d_b_hc_gate_ (32 x 8192 free during QSA!) to store batched q_out [batch, 4096]
            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                                      lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                                      nullptr, nullptr, nullptr, nullptr,
                                                      base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                      stream_, err, kv, branch_split, rope_delta_, d_mrope_pos3d_all)) {
                return false;
            }
            float* save_idx_k = (verify_mode && branch_split > 0u && d_verify_qsa_idx_k_ != nullptr)
                ? (d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_idx) * kMaxVerifyWindow * S::kIdxHeadDim)
                : nullptr;
            if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                      lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                      base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                                      eps, w_->config.rope_theta,
                                                      verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                                                      idx_tail_snap_stride_bytes_, idx_tail_off_[qsa_idx],
                                                      stream_, err, kv, branch_split, save_idx_k,
                                                      rope_delta_, d_mrope_pos3d_all)) {
                return false;
            }

            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            // Reuse free d_logits_ (1.98M floats when drafter active, 248K otherwise) for full 26-SM Split-KV wave fill!
            float* qsa_split_buf = (d_logits_ != nullptr) ? d_logits_ : d_b_xn_;
            const uint32_t chunk_split_floats = (d_logits_ != nullptr)
                ? (static_cast<uint32_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize)
                : (static_cast<uint32_t>(kMaxPrefillBatch) * S::kHcStreamDim);
            if (base_pos + static_cast<int32_t>(batch) <= budget) {
                // Fast batched causal GQA across all `batch` tokens (TC Split-KV via free d_logits_!).
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err, nullptr, 0, kv,
                                                             qsa_split_buf, branch_split, chunk_split_floats)) {
                    return false;
                }
            } else if (batch <= kMaxVerifyWindow) {
                // Fast batched sparse QSA (> 2048 context): 26-SM FP8-TC indexer + TC Split-KV!
                const uint32_t scores_stride = (static_cast<uint32_t>(base_pos) + batch) / S::kIdxCompressRatio + 16u;
                if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                        d_idx_scores_, scores_stride, d_idx_cells_,
                                                        base_pos, batch, budget,
                                                        S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                        eps, w_->config.rope_theta, stream_, err, kv, branch_split,
                                                        rope_delta_, d_mrope_pos3d_all)) {
                    return false;
                }
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err,
                                                             d_idx_cells_, budget, kv,
                                                             qsa_split_buf, branch_split, chunk_split_floats)) {
                    return false;
                }
            } else {
                // Sparse indexer path (> 2048 context): exact per-token top-K block selection + GQA
                for (uint32_t t = 0; t < batch; ++t) {
                    const int32_t cur_pos = base_pos + static_cast<int32_t>(t);
                    const int32_t seq_len = cur_pos + 1;
                    const float* qfull_t = d_b_tmp8192_ + t * S::kQsaQProjOut;
                    const float* q_t = d_b_hc_gate_ + t * S::kQsaQDim;
                    const float* idx_t = d_b_tmp512_ + t * S::kIdxProjOut;
                    const int32_t* sel_ptr = nullptr;
                    int32_t n_cells = seq_len;
                    if (seq_len > budget) {
                        if (!kernels::qsa_indexer_select(idx_t, lw.idx_q_ln, nullptr,
                                                         d_idx_scores_, d_idx_cells_, cur_pos, budget,
                                                         S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                         eps, w_->config.rope_theta, stream_, err, kv,
                                                         rope_delta_, d_mrope_pos3d_all))
                            return false;
                        const int32_t tail_len = seq_len & 3;
                        const int32_t need_blocks = (budget - tail_len) >> 2;
                        n_cells = (need_blocks << 2) + tail_len;
                        sel_ptr = d_idx_cells_;
                    }
                    if (!kernels::qsa_gqa_decode_i8_gated(q_t, nullptr, nullptr, nullptr, nullptr,
                                                          qfull_t, sel_ptr, d_b_tmp4096_ + t * S::kQsaQDim, n_cells,
                                                          S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv,
                                                          qsa_split_buf, chunk_split_floats))
                        return false;
                }
            }
            if (!q6_proj(lw.qsa_o, d_b_tmp4096_, d_b_block_out_)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention HC Write + MLP HC RMSNorm + Fused MLP HC Read!
        prof_start();
        if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                               d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
            return false;
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, err, /*xn_ready=*/true)) return false;
        prof_end(stats_.prof_hc_ms);

        // Overlap PLE NVMe io_uring fetch with Layer 0's GPU attention + hyper-connection work!
        if (l == 0) {
            if (!ensure_ple_batch_ready()) return false;
        }

        // Batched MoE (grouped GPU hits + grouped CPU misses)
        prof_start();
        if (!resolve_and_run_moe_batch(l, batch, err, verify_mode)) return false;
        prof_end(stats_.prof_moe_gpu_ms);

        // Phase 9C: Record ev_promo_wait_ immediately after Layer 39 MoE finishes on stream_, then launch
        // final_hc_mixer + lm_head BEFORE host victim planning & batched DMA so planning is 100% off the critical path!
        if (l + 1u == S::kNumLayers && verify_mode) {
            if (!cuda_event_record(ev_promo_wait_, stream_, err)) return false;
            promo_wait_recorded_ = true;
        }

        // Fused MLP HC Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->layers[l + 1u].attn_hc.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
        } else if (l + 1u == S::kNumLayers && verify_mode) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->final_hc_mixer.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
        } else {
            if (!kernels::gr_post_residual(d_b_R_, d_b_block_out_, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err, batch))
                return false;
            attn_xn_ready = false;
        }
        prof_end(stats_.prof_hc_ms);

        // Fallback tap if target_layer_ids includes the final layer
        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_b_R_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (verify_mode) {
        // Compute exact Q6_32 lm_head for ALL `batch` verify rows in ONE weight read!
        // Phase 9A: Bit-exact screened lm_head reads ONLY hi4+gs (68% of bytes) and rescores survivors in exact FP16-TC order!
        // Reuses free d_logits_ (7.58 MiB when drafter active) as zero-extra-VRAM screen scratch (~5.20 MiB max).
        (void) greedy_verify;
        prof_start();
        if (!run_hyper_conn_read_batch(w_->final_hc_mixer, batch, /*has_inject=*/false, err, attn_xn_ready)) return false;
        const bool can_screen = (ops::screened_lmhead_enabled() && ops::q6_is_bitplane(w_->lm_head) &&
                                 w_->lm_head.bf16_ref == nullptr && d_logits_ != nullptr && drafter_ != nullptr);
        if (verify_argmax_out_dev != nullptr && batch <= kMaxVerifyWindow) {
            if (can_screen) {
                if (!ops::gemv_q6_lmhead_screened_argmax_batch(w_->lm_head, d_b_mixed_, batch,
                                                               d_logits_, verify_argmax_out_dev, stream_, err)) {
                    return false;
                }
            } else {
                for (uint32_t off = 0u; off < batch; off += 8u) {
                    const uint32_t b = std::min<uint32_t>(8u, batch - off);
                    if (!ops::gemv_q6_lmhead_argmax_batch(w_->lm_head,
                                                          d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                          b, d_b_tmp8192_, verify_argmax_out_dev + off, stream_, err)) {
                        return false;
                    }
                }
            }
        } else if (verify_topk_ids_dev != nullptr && verify_topk_vals_dev != nullptr &&
                   verify_topk_k > 0u && verify_topk_k <= 64u && batch <= kMaxLogitsRows) {
            if (can_screen) {
                if (!ops::gemv_q6_lmhead_screened_topk_batch(w_->lm_head, d_b_mixed_, batch, verify_topk_k,
                                                             d_logits_, verify_topk_ids_dev, verify_topk_vals_dev,
                                                             stream_, err)) {
                    return false;
                }
            } else if (!ops::gemv_q6_lmhead_topk_batch(w_->lm_head, d_b_mixed_, batch, verify_topk_k, d_b_tmp8192_,
                                                       verify_topk_ids_dev, verify_topk_vals_dev, stream_, err)) {
                return false;
            }
        } else {
            if (!ops::gemv_q6_batch(w_->lm_head, d_b_mixed_, d_logits_, batch, stream_, err)) return false;
        }
        prof_end(stats_.prof_lm_head_ms);
        // Phase 9C: Off-path promotion planning + batched DMA submission while GPU runs lm_head + DFlash2::draft()!
        if (!flush_round_promotions(err)) return false;
    } else {
        if (drafter_) {
            if (!drafter_->commit(batch, base_pos, stream_, err)) return false;
        }
        if (compute_last_logits) {
            const float* last_R = d_b_R_ + (batch - 1u) * S::kHcStreamDim;
            const auto& hc = w_->final_hc_mixer;
            if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
            if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
            if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
            if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
            if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
            if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        }
    }

    pos_ += static_cast<int32_t>(batch);
    const size_t old_hist = history_tokens_.size();
    for (uint32_t t = 0; t < batch; ++t) history_tokens_.push_back(token_ids[t]);
    if (!verify_mode) ngram_index_range(old_hist, history_tokens_.size());
    stats_.tokens_processed += batch;
    return true;
}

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
    int32_t draft_ids[kMaxVerifyWindow]{};
    float draft_probs[kMaxVerifyWindow]{};
    int32_t sam_alt_ids[kMaxVerifyWindow]{};
    uint32_t sam_alt_len = 0u;
    uint32_t V = max_V;
    bool ngram_hit = false;
    uint32_t grammar_forced_tail_start = kMaxVerifyWindow;
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    bool tree_spec_enabled = !constrained_active;
    if (!constrained_active) {
        if (const char* env_ts = std::getenv("EXTENSA_TREE_SPEC")) {
            tree_spec_enabled = (std::atoi(env_ts) != 0);
        }
    }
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
    if (!ngram_hit && !constrained_active && params.temperature <= 0.0f && !has_rep_pen && max_V >= 4u && history_tokens_.size() >= 12u) {
        const size_t n = history_tokens_.size();
        int32_t match_pos = -1;
        uint32_t match_len = 0u;
        if (sam_query_longest_suffix(anchor_tok, match_pos, match_len) && match_pos >= 0) {
            const size_t i = static_cast<size_t>(match_pos);
            uint32_t sam_cap = 0u;
            uint32_t min_take = 0u;
            if (match_len >= 8u) {
                sam_cap = std::min<uint32_t>({kMaxVerifyWindow, max_new_tokens, rem_ctx});  // strong match -> up to V=16!
                min_take = 3u;
            } else if (match_len >= 6u) {
                sam_cap = std::min<uint32_t>({max_V, max_new_tokens, rem_ctx});             // 6-7 gram -> V<=8 (0.00ms draft!)
                min_take = 3u;
            } else if (!tree_spec_enabled && match_len >= 4u && n >= 256u) {
                sam_cap = std::min<uint32_t>({max_V, max_new_tokens, rem_ctx});             // legacy solo 4-5 gram when tree off
                min_take = 4u;
            }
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
                    if (V == 9u && SpecCostModel::enabled()) {
                        V = 8u;
                    }
                    ngram_hit = true;
                }
            }
            // Hybrid SAM + DFlash2 Dual-Branch: for solid 4..5-gram matches, save SAM continuation as Branch B
            // (capped to 3 tokens, trading low-value Branch A tail slots so total V stays budget-matched!).
            if (!ngram_hit && tree_spec_enabled && match_len >= 4u && i + 2u < n) {
                const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(3u, n - 1u - i));
                for (uint32_t k = 0u; k < avail; ++k) {
                    const int32_t cand = history_tokens_[i + 1u + k];
                    if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                    sam_alt_ids[sam_alt_len++] = cand;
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

    // Pre-prepare sorted unique recent-token penalty counts ONCE for both draft q alignment and target p!
    std::vector<int32_t> base_pen_ids;
    std::vector<uint32_t> base_pen_counts;
    bool base_pen_on_gpu = false;
    constexpr size_t kMaxGpuPenUnique = 16384u;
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
        bool use_stoch = (params.temperature > 0.0f);
        if (const char* env_s = std::getenv("EXTENSA_STOCH_DRAFT")) {
            use_stoch = (std::atoi(env_s) != 0) && (params.temperature > 0.0f);
        }
        float fixed_mult = 0.0f;
        if (const char* env_m = std::getenv("EXTENSA_DRAFT_T_MULT")) {
            fixed_mult = static_cast<float>(std::atof(env_m));
        }
        const uint32_t target_top_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                          ? static_cast<uint32_t>(params.top_k)
                                          : 64u;
        const float draft_t = use_stoch ? params.temperature : 0.0f;
        const auto t_d0 = Clock::now();
        if (!drafter_->draft(anchor_tok, pos_, *w_, d_logits_, stream_, draft_ids, err, draft_probs,
                             use_stoch ? draft_dists : nullptr,
                             draft_t,
                             use_stoch ? params.top_p : 1.0f,
                             params.seed,
                             target_top_k,
                             has_rep_pen ? params.repetition_penalty : 1.0f,
                             base_pen_on_gpu ? d_pen_ids_ : nullptr,
                             base_pen_on_gpu ? d_pen_counts_ : nullptr,
                             base_pen_on_gpu ? static_cast<uint32_t>(base_pen_ids.size()) : 0u,
                             stoch_beta_low_,
                             stoch_beta_high_,
                             fixed_mult,
                             &gpu_stoch_used,
                             &pos0_alt_tok,
                             &pos0_alt_prob)) {
            return false;
        }
        has_stochastic_draft = use_stoch;
        round_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
        stats_.prof_dflash_draft_ms += round_draft_ms;

        // Phase 10A: Closed-Form Online Speculative Draft-Width Cost Model (EXTENSA_SPEC_COST_MODEL=1/0, default 1).
        // Maximizes E[a(v) + 1] / (D + V(v + 1)) using calibrated per-slot conditional acceptance EMAs + live
        // GPU/CPU verify cost decomposition snapped to N=8 TC tile stairs. Honors explicit EXTENSA_SPEC_CONF override!
        if (SpecCostModel::enabled() && !spec_conf_override_) {
            const uint32_t min_v = (has_stochastic_draft && draft_probs[0] >= 0.35f) ? 4u : 3u;
            V = drafter_->cost_model(has_stochastic_draft).choose_verify_window(
                draft_probs, max_V, min_v, has_stochastic_draft);
        } else if (has_stochastic_draft && !spec_conf_override_) {
            V = compute_stochastic_verify_window(draft_probs, max_V);
        } else {
            V = compute_dynamic_verify_window(draft_probs, max_V, spec_conf_thresh_, /*min_V=*/3u);
        }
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

    // 2. Budget-Matched 2-Branch Speculative Tree [anchor, Branch A (V_A-1), optional Branch B (V_B)]:
    //    Trades low-probability (<3%) Branch A tail slots for high-probability (20-40%) pos-0 Branch B slots
    //    so total V stays <= max_V (zero MoE miss explosion!) while strictly lifting expected AL!
    const bool is_greedy = (params.temperature <= 0.0f && !has_rep_pen);
    const uint32_t eff_k_cfg = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? static_cast<uint32_t>(params.top_k)
                                   : 64u;
    uint32_t V_A = V;
    int32_t branch_b_ids[kMaxVerifyWindow]{};
    uint32_t V_B = 0u;
    if (tree_spec_enabled && !ngram_hit && !has_rep_pen && max_new_tokens >= 2u) {
        const uint32_t max_total_V = std::min<uint32_t>({kMaxLogitsRows, rem_ctx, max_V});
        if (is_greedy && sam_alt_len >= 2u && sam_alt_ids[0] != draft_ids[0] && max_total_V >= 5u) {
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
            } else if (!is_greedy && has_stochastic_draft && gpu_stoch_used && eff_k_cfg <= 64u &&
                       draft_probs[0] < 0.72f && pos0_alt_prob >= 0.12f) {
                // Lossless T>0: preserve full Block Verification chain (only cap V_A <= 7 so V <= 8!)
                if (V_A >= max_total_V) V_A = max_total_V - 1u;
                branch_b_ids[0] = pos0_alt_tok;
                V_B = 1u;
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
    const uint32_t branch_split = (V_B > 0u) ? V_A : 0u;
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

    // 3. Exact V-token target verification pass (linear or 2-branch tree forked at anchor!)
    const bool use_fused_lmhead_argmax = !constrained_active && is_greedy && (V <= kMaxVerifyWindow);
    const bool use_fused_lmhead_topk =
        !constrained_active && !is_greedy && !has_rep_pen &&
        params.temperature > 0.0f && eff_k_cfg <= 64u && (V <= kMaxLogitsRows) &&
        ops::screened_lmhead_enabled() && ops::q6_is_bitplane(w_->lm_head) && w_->lm_head.bf16_ref == nullptr;
    auto* d_fused_tk_ids = use_fused_lmhead_topk ? reinterpret_cast<int32_t*>(d_b_tmp4096_) : nullptr;
    auto* d_fused_tk_vals = use_fused_lmhead_topk ? (d_b_tmp4096_ + static_cast<size_t>(V) * eff_k_cfg) : nullptr;
    const double cpu_ms_before_verify = stats_.miss_h2d_ms;
    const auto t_v0 = Clock::now();
    if (!forward_chunk(verify_ids, V, /*compute_last_logits=*/true, err, /*verify_mode=*/true, is_greedy,
                       use_fused_lmhead_argmax ? d_verify_argmax_ids_ : nullptr,
                       d_fused_tk_ids, d_fused_tk_vals, use_fused_lmhead_topk ? eff_k_cfg : 0u, branch_split)) {
        return false;
    }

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
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp512_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp512_b_);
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
    uint32_t win_branch = 0;  // 0 = Branch A, 1 = Branch B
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
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * eff_k;
            if (!use_fused_lmhead_topk) {
                if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, eff_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                             stream_, err)) {
                    return false;
                }
            }
            if (n_draft_verify > 0u) {
                std::memcpy(h_verify_draft_ids_, draft_ids, n_draft_verify * sizeof(int32_t));
                if (!cuda_copy_h2d_async(d_verify_draft_ids_, h_verify_draft_ids_,
                                         n_draft_verify * sizeof(int32_t), stream_, err)) {
                    return false;
                }
            }
            bool use_block_verify = true;
            if (const char* env_bv = std::getenv("EXTENSA_BLOCK_VERIFY")) {
                use_block_verify = (std::atoi(env_bv) != 0);
            }
            // Verify Branch A [0..V_A-1] with exact lossless Block Verification!
            if (!kernels::verify_accept_stochastic_batch(
                    d_tk_ids, d_tk_vals, V_A, eff_k, d_verify_draft_ids_,
                    (has_stochastic_draft && gpu_stoch_used) ? drafter_->draft_dists_dev() : nullptr,
                    has_stochastic_draft, use_block_verify,
                    params.temperature, params.top_p, params.seed, base_pos,
                    S::kEosTokenId, S::kEotTokenId, d_verify_res_, stream_, err)) {
                return false;
            }
            if (!cuda_copy_d2h_async(h_verify_res_, d_verify_res_, sizeof(kernels::VerifyAcceptResult), stream_, err)) {
                return false;
            }
            if (!cuda_stream_sync(stream_, err)) return false;

            matched_drafts = h_verify_res_->matched_drafts;
            bonus_tok = h_verify_res_->bonus_tok;

            // 100% Lossless Sampled Branch B Bonus: if pos-0 draft was rejected AND the exact residual sample
            // landed on our pre-verified runner-up `branch_b_ids[0]`, sample the NEXT exact token from row V_A!
            if (V_B > 0u && matched_drafts == 0u && bonus_tok == branch_b_ids[0] &&
                bonus_tok != S::kEosTokenId && bonus_tok != S::kEotTokenId && max_new_tokens >= 2u) {
                int32_t b_ids[64]{};
                float b_vals[64]{};
                if (!cuda_copy_d2h_async(b_ids, d_tk_ids + static_cast<size_t>(V_A) * eff_k,
                                         eff_k * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_d2h_async(b_vals, d_tk_vals + static_cast<size_t>(V_A) * eff_k,
                                         eff_k * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;

                const float inv_t = 1.0f / params.temperature;
                const float ml = b_vals[0];
                float probs[64]{};
                float sum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    probs[i] = std::exp((b_vals[i] - ml) * inv_t);
                    sum += probs[i];
                }
                const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
                for (uint32_t i = 0u; i < eff_k; ++i) probs[i] *= inv_s;
                uint32_t cut = eff_k;
                if (params.top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t i = 0u; i < eff_k; ++i) {
                        cum += probs[i];
                        if (cum >= params.top_p) { cut = i + 1u; break; }
                    }
                    float nsum = 0.0f;
                    for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
                    if (nsum > 0.0f) {
                        const float inv_n = 1.0f / nsum;
                        for (uint32_t i = 0u; i < cut; ++i) probs[i] *= inv_n;
                    }
                }
                float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 2), ops::kPhiloxBonus);
                int32_t next_b = b_ids[cut - 1u];
                for (uint32_t i = 0u; i < cut; ++i) {
                    draw -= probs[i];
                    if (draw <= 0.0f) { next_b = b_ids[i]; break; }
                }
                win_branch = 1u;
                matched_drafts = 1u;
                bonus_tok = next_b;
            }

            bool enable_ema = false;
            if (const char* env_ema = std::getenv("EXTENSA_STOCH_EMA")) enable_ema = (std::atoi(env_ema) != 0);
            if (enable_ema && h_verify_res_->has_ov_grid && h_verify_res_->pos0_entropy >= 1.2f) {
                static constexpr float kBetaGrid[6] = {0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.95f};
                auto& ema = stoch_beta_ema_[1];
                float best_v = -1.0f;
                uint32_t best_m = 3u;
                for (uint32_t m = 0u; m < 6u; ++m) {
                    const float ov = h_verify_res_->ov_grid[m];
                    ema[m] = (ema[m] <= 0.0f) ? ov : (0.92f * ema[m] + 0.08f * ov);
                    if (ema[m] > best_v) {
                        best_v = ema[m];
                        best_m = m;
                    }
                }
                stoch_beta_high_ = kBetaGrid[best_m];
            }
        } else {
            // Host fallback (CPU selector, top_k > 64, or >16K unique recent tokens)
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
                const float accept_prob = (qd > 0.0f) ? std::min(1.0f, pd / qd) : pd;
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

    // Phase 10B (opt-in): Record rejected Branch-A verify rows & their already-computed target argmaxes!
    if (drafter_) {
        auto& ra = drafter_->reanchor_state();
        ra.clear();
        if (ReAnchorState::enabled() && is_greedy && !constrained_active && win_branch == 0u &&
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
        }
    }

    // 4. Stop cleanly if any accepted draft token is EOS/EOT (or `</tool_call>` when disable_parallel is active)
    const int32_t* win_drafts = (win_branch == 1u) ? branch_b_ids : draft_ids;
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

    // 5. ReplaySSM + Stage 4 R4 immutable commits on dedicated commit_stream_ (linear or winning Branch B!),
    //    fully overlapped behind drafter_->commit(...) + next-round drafter_->draft(...) on stream_!
    const uint32_t branch_b_commit = (win_branch == 1u && accepted > 1u) ? V_A : 0u;
    double round_rollback_ms = 0.0;
    {
        const auto t_r0 = Clock::now();
        auto launch_deferred_commit = [&]() -> bool {
            if (!cuda_event_record(ev_commit_fork_, stream_, err)) return false;
            if (!cuda_stream_wait_event(commit_stream_, ev_commit_fork_, err)) return false;
            if (!kernels::gdn_commit_all_layers(reinterpret_cast<float*>(d_state_base_),
                                                gdn_state_layer_stride_floats_,
                                                d_verify_gdn_qkv_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                                                S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                S::kGdnQkvDim, S::kGdnKeyDim,
                                                S::kGdnKeyHeads, S::kGdnValHeads, commit_stream_, err, branch_b_commit)) {
                return false;
            }
            if (!kernels::gdn_commit_conv_hist_all_layers(d_gdn_conv_hist_[0],
                                                          gdn_conv_layer_stride_floats_,
                                                          d_verify_gdn_conv_in_,
                                                          S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                          S::kGdnQkvDim, commit_stream_, err, branch_b_commit)) {
                return false;
            }
            if (!kernels::ple_commit_hist_window(d_ple_hist_, d_verify_ple_norm_, accepted, S::kHcStreamDim,
                                                 commit_stream_, err, branch_b_commit)) {
                return false;
            }
            if (branch_b_commit > 0u) {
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

    // 6. Commit the `accepted` real target taps into DFlash2's KV ring (compacting Branch B taps if it won!)
    const auto t_c0 = Clock::now();
    if (!drafter_->commit(accepted, base_pos, stream_, err, branch_b_commit)) return false;
    const double round_commit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_c0).count();
    stats_.prof_dflash_commit_ms += round_commit_ms;

    // Phase 10A: Update online speculative draft-width cost model with live round timing & acceptance!
    if (drafter_) {
        const float draft_ov_ms = static_cast<float>(round_draft_ms + round_rollback_ms + round_commit_ms);
        const bool update_acc = (!ngram_hit && !constrained_active && win_branch == 0u && !stopped_on_draft_eos);
        drafter_->cost_model(has_stochastic_draft).observe_round(
            V, n_draft_verify, matched_drafts,
            update_acc ? draft_probs : nullptr,
            ngram_hit ? 0.0f : draft_ov_ms,
            static_cast<float>(round_verify_ms),
            static_cast<float>(round_cpu_ms),
            update_acc);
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
