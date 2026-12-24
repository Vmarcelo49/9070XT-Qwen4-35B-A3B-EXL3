#include "model/qwen4_model.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace qwen4 {

namespace {
bool uses_penalties(const SamplingParams& p) {
    return p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f;
}
}  // namespace

void Qwen4DecodeEngine::decode_independent(BatchLane* lanes, int M) {
    auto& graph = graph_independent_[M];
    if (!graph.is_captured()) {
        HIP_CHECK(hipStreamSynchronize(compute_stream_));
        graph.capture(compute_stream_, [&](hipStream_t s) {
            broadcast_streams_fp16(d_x_, d_streams_, M, cfg_.hc_count, cfg_.hidden_size, s);
            for (int l = 0; l < cfg_.num_layers; ++l) {
                run_layer_batch(layers_[l], l, 0, M, d_dn_states_[l], d_conv_states_[l],
                                d_k_pages_[l], d_v_pages_[l], d_idx_k_caches_[l], d_idx_k_tails_[l],
                                s, /*use_devpos=*/true, /*per_tok_qsa=*/false, /*independent=*/true);
            }
        });
        ++hip_graph_captures_;
    }

    int32_t w2[kMaxDecodeM], w1[kMaxDecodeM], w0[kMaxDecodeM];
    bool all_greedy = true;
    for (int i = 0; i < M; ++i) {
        auto& lane = lanes[i];
        w2[i] = lane.prev2;
        w1[i] = lane.prev1;
        w0[i] = lane.generated.tokens.back();
        const auto& p = lane.job->options.sampling;
        all_greedy &= p.temperature <= 0 && !uses_penalties(p);
        if (uses_penalties(p)) {
            sampling_mark_seen_token(d_lane_seen_ + i * cfg_.vocab_size, w0[i],
                                     cfg_.vocab_size, compute_stream_);
        }
        prefix_cache_.grow_pages(lane.pages, lane.pos / cfg_.qsa.page_tokens + 1,
                                 d_lane_pages_ + i * max_kv_pages_, compute_stream_);
    }
    load_embed_rows_to_pinned(w0, M);
    if (engram_) {
        wait_engram_consumed();
        if (!engram_->try_stage_cached_batch(w2, w1, w0, M, d_engram_vec_, compute_stream_)) {
            engram_->prefetch_batch_async(w2, w1, w0, M, d_engram_vec_, dma_stream_, engram_ready_ev_);
            engram_->wait_prefetch_submitted();
            HIP_CHECK(hipStreamWaitEvent(compute_stream_, engram_ready_ev_, 0));
        }
    }
    stage_independent_positions(lanes, M);
    HIP_CHECK(hipMemcpyAsync(d_x_, h_pinned_embed_[0], M * cfg_.hidden_size * sizeof(__half),
                             hipMemcpyHostToDevice, compute_stream_));
    if (!all_greedy) {
        for (int i = 0; i < M; ++i) {
            stage_sampling_meta(&lanes[i].job->options.sampling, lanes[i].rng_step++,
                                -1, 0, nullptr, compute_stream_, i);
        }
    }
    graph.launch(compute_stream_);
    if (all_greedy) {
        graph_head_argmax_m_[M].launch(compute_stream_);
    } else {
        graph_head_logits_m_[M].launch(compute_stream_);
        for (int i = 0; i < M; ++i) {
            const size_t offset = i * cfg_.vocab_size;
            sample_logits_devmeta_fp16(d_logits_ + offset, d_lane_seen_ + offset, cfg_.vocab_size,
                                       d_samp_meta_ + i, h_pinned_out_tok_ + i, compute_stream_,
                                       d_samp_stage_vals_, d_samp_stage_ids_);
        }
    }
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
}

void Qwen4DecodeEngine::generate_continuous(const TakeGeneration& take) {
    if (cfg_.max_decode_batch <= 1) throw std::logic_error("Continuous decode is disabled");
    std::array<BatchLane, kMaxDecodeM> lanes;
    int active = 0;
    int available = max_kv_pages_;
    auto capacity = [&](int pages) -> size_t {
        return std::min(cfg_.max_seq_len, pages * cfg_.qsa.page_tokens);
    };
    auto copy = [&](void* dst, const void* src, size_t bytes) {
        HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, compute_stream_));
    };

    // The prefill path owns the main recurrent slab and page table. Detaching
    // transfers page references without copying the KV data. Snapshots retain
    // their original references and restored partial pages still use CoW.
    std::shared_ptr<GenerationJob> next;
    auto admit = [&] {
        auto& lane = lanes[active];
        lane = {};
        lane.job = std::move(next);
        lane.started = std::chrono::steady_clock::now();
        lane.context_limit = capacity(available);
        lane.join_batch = [&](int pages) {
            if (active) return true;
            next = take(capacity(available - pages));
            return next != nullptr;
        };
        try {
            const auto& job = *lane.job;
            if (!job.options.visual_spans.empty() || !job.options.use_hip_graph) {
                throw std::invalid_argument("Continuous decode requires text and HIP graphs");
            }
            lane.generated = generate_impl(job.prompt, job.options, job.on_token, &lane);
            if (!lane.reserved_pages) {
                lane.job->result.set_value(std::move(lane.generated));
                lane.job.reset();
                return;
            }
            lane.pages = prefix_cache_.detach_active_pages();
            copy(d_lane_states_ + active * recurrent_slab_bytes_, d_recurrent_slab_, recurrent_slab_bytes_);
            copy(d_lane_pages_ + active * max_kv_pages_, d_page_table_, lane.pages.size() * sizeof(int32_t));
            if (uses_penalties(job.options.sampling)) {
                copy(d_lane_seen_ + active * cfg_.vocab_size, d_seen_mask_, cfg_.vocab_size);
            }
            available -= lane.reserved_pages;
            ++active;
        } catch (...) {
            prefix_cache_.invalidate_live_state();
            prefix_cache_.release_pages(lane.pages);
            lane.job->result.set_exception(std::current_exception());
            lane.job.reset();
        }
    };

    auto finish = [&](int i, std::exception_ptr error) {
        auto& lane = lanes[i];
        auto& out = lane.generated;
        const auto elapsed = std::chrono::steady_clock::now() - lane.started;
        out.total_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        out.decode_ms = out.total_ms - out.ttft_ms;
        available += lane.reserved_pages;
        prefix_cache_.release_pages(lane.pages);
        if (error) lane.job->result.set_exception(error);
        else lane.job->result.set_value(std::move(out));
        lane.job.reset();
        --active;
        if (i == active) return;
        // Graphs address compact rows. Move the last request into the gap.
        lane = std::move(lanes[active]);
        copy(d_lane_states_ + i * recurrent_slab_bytes_,
             d_lane_states_ + active * recurrent_slab_bytes_, recurrent_slab_bytes_);
        copy(d_lane_pages_ + i * max_kv_pages_, d_lane_pages_ + active * max_kv_pages_,
             lane.pages.size() * sizeof(int32_t));
        if (uses_penalties(lane.job->options.sampling)) {
            copy(d_lane_seen_ + i * cfg_.vocab_size, d_lane_seen_ + active * cfg_.vocab_size,
                 cfg_.vocab_size);
        }
    };

    try {
        for (;;) {
            // Bound the number of prefills between decode steps even when many
            // queued requests complete immediately (cache replay or EOS).
            for (int n = 0; n < cfg_.max_decode_batch && active < cfg_.max_decode_batch; ++n) {
                if (!next) next = take(capacity(available));
                if (!next) break;
                admit();
            }
            if (!active) {
                if (next) continue;
                break;
            }
            decode_independent(lanes.data(), active);
            const int width = active;
            // Iterate backwards so compacting rows never reprocesses a token.
            for (int i = width - 1; i >= 0; --i) {
                auto& lane = lanes[i];
                const auto& job = *lane.job;
                const auto& opts = job.options;
                const int32_t id = h_pinned_out_tok_[i];
                std::exception_ptr error;
                try {
                    if (id != opts.eos_id && id != opts.im_end_id &&
                        !(opts.should_abort && opts.should_abort())) {
                        lane.prev2 = lane.prev1;
                        lane.prev1 = lane.generated.tokens.back();
                        ++lane.pos;
                        lane.generated.tokens.push_back(id);
                        if (width > 1) ++lane.generated.batched_decode_tokens;
                        if (job.on_token) job.on_token(id);
                        if (static_cast<int>(lane.generated.tokens.size()) < opts.max_new_tokens &&
                            !(opts.should_abort && opts.should_abort())) continue;
                    }
                } catch (...) {
                    error = std::current_exception();
                }
                finish(i, error);
            }
        }
        print_expert_stats();
    } catch (...) {
        // Never strand a caller waiting for a future on a failed graph launch.
        auto error = std::current_exception();
        if (next) next->result.set_exception(error);
        while (active) finish(active - 1, error);
    }
}

}  // namespace qwen4
