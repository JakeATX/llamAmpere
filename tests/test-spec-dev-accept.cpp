#include "sampling.h"
#include "../src/llama-ext.h"
#include "../src/llama-spec-dev-accept.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::vector<llama_token_data> make_dist(std::mt19937 & gen, int k, int vocab_span) {
    std::uniform_int_distribution<int> id_dist(0, vocab_span - 1);
    std::uniform_real_distribution<float> log_dist(-4.0f, 4.0f);

    std::vector<llama_token_data> out;
    out.reserve(k);
    for (int i = 0; i < k; ++i) {
        llama_token id = id_dist(gen);
        bool dup = false;
        for (const auto & e : out) {
            if (e.id == id) { dup = true; break; }
        }
        if (dup) {
            id = (id + i + 1) % vocab_span;
            // linear probe for uniqueness
            for (int t = 0; t < vocab_span; ++t) {
                bool seen = false;
                for (const auto & e : out) {
                    if (e.id == id) { seen = true; break; }
                }
                if (!seen) { break; }
                id = (id + 1) % vocab_span;
            }
        }
        out.push_back({ id, log_dist(gen), 0.0f });
    }
    float max_l = out[0].logit;
    for (const auto & e : out) {
        if (e.logit > max_l) { max_l = e.logit; }
    }
    double sum = 0.0;
    for (auto & e : out) {
        e.p = std::exp(e.logit - max_l);
        sum += e.p;
    }
    for (auto & e : out) {
        e.p = (float) (e.p / sum);
    }
    return out;
}

static int test_pq_rng_identity() {
    std::mt19937 gen(20261213u);

    const common_sampler_mb_params mb_configs[] = {
        { 1.0, 1.0, false, false }, // classic exact / classic mb
        { 3.0, 1.0, false, false }, // weighted kappa=3
        { 3.0, 0.5, true,  false }, // weighted kappa=3, alpha=0.5, pos_weight
        { 2.5, 0.7, true,  true  }, // weighted + no_consec
    };

    int total_rounds = 0;
    for (int cfg_idx = 0; cfg_idx < 4; ++cfg_idx) {
        for (int lossy = 0; lossy <= 1; ++lossy) {
            if (cfg_idx > 0 && lossy == 0) {
                continue; // mb params only affect spec_lossy = true
            }
            std::mt19937 rng_ref(1000u + (uint32_t) cfg_idx * 17u + (uint32_t) lossy);
            std::mt19937 rng_dev = rng_ref;

            common_sampler_pq_stats st_ref{};
            common_sampler_pq_stats st_dev{};

            for (int r = 0; r < 400; ++r) {
                const int n_draft = 1 + (int) (gen() % 8);
                const bool replay = (lossy == 0) && ((r % 19) == 0);
                const bool rec_trace = (r % 3) == 0;
                const llama_token stop_tok = (r % 7 == 0) ? (llama_token) (gen() % 32) : LLAMA_TOKEN_NULL;

                std::vector<std::vector<llama_token_data>> p_storage(n_draft + 1);
                std::vector<common_sampler_dev_accept_row> rows(n_draft + 1);
                llama_tokens draft(n_draft);
                std::vector<std::vector<llama_token_data>> draft_q(n_draft);

                for (int j = 0; j < n_draft + 1; ++j) {
                    const int k = 1 + (int) (gen() % 20);
                    p_storage[j] = make_dist(gen, k, 32);
                    const int sel = (int) (gen() % p_storage[j].size());
                    rows[j].p = { p_storage[j].data(), p_storage[j].size(), sel, false };
                    rows[j].x = p_storage[j][sel].id;
                    rows[j].cpu_p = ((r + j) % 13) != 0; // mix cpu_p=false (id-match) rows too
                    float top1 = -1.0f;
                    if (rows[j].cpu_p) {
                        for (const auto & c : p_storage[j]) {
                            if (c.p > top1) { top1 = c.p; }
                        }
                    }
                    rows[j].top1 = top1;
                }
                for (int j = 0; j < n_draft; ++j) {
                    if (((r + j) % 11) == 0) {
                        // empty q -> id-match fallback
                        draft[j] = (llama_token) (gen() % 32);
                    } else {
                        const int kq = 1 + (int) (gen() % 12);
                        draft_q[j] = make_dist(gen, kq, 32);
                        draft[j] = draft_q[j][gen() % draft_q[j].size()].id;
                    }
                }

                auto is_stop = [stop_tok](llama_token tok, const llama_tokens &) -> bool {
                    return stop_tok != LLAMA_TOKEN_NULL && tok == stop_tok;
                };

                // Reference sequential loop matching common_sampler_sample_and_accept_n_pq
                std::vector<llama_token> ref_tokens;
                std::vector<float> ref_top1;
                std::vector<float> ref_pq;
                int32_t ref_first_rescue = -1;
                size_t i = 0;
                bool prev_rescued = false;
                for (; i < draft.size(); ++i) {
                    ref_top1.push_back(rows[i].top1);
                    if (replay && i + 1 == draft.size()) {
                        ref_tokens.push_back(draft[i]);
                        continue;
                    }
                    const bool have_q = i < draft_q.size() && !draft_q[i].empty();
                    const bool cpu_p  = rows[i].cpu_p && rows[i].p.size > 0 && rows[i].p.selected >= 0;
                    const auto ends = [&](llama_token id) { return is_stop(id, ref_tokens); };
                    common_sampler_pq_result res{rows[i].x};
                    if (have_q && cpu_p) {
                        const bool no_consec_skip = (lossy != 0) && mb_configs[cfg_idx].no_consec && prev_rescued;
                        const bool beat_i = (lossy != 0) && !no_consec_skip;
                        if (no_consec_skip) {
                            st_ref.n_mb_no_consec++;
                        }
                        common_sampler_mb_params mb_i = mb_configs[cfg_idx];
                        if (beat_i && mb_i.kappa > 1.0 && mb_i.pos_weight) {
                            mb_i.kappa = common_sampler_mb_effective_kappa(mb_configs[cfg_idx], i, draft.size());
                        }
                        const double pd0 = st_ref.sum_p_d, sm0 = st_ref.sum_min;
                        res = common_sampler_verify_pq(rows[i].p, draft_q[i], draft[i], rows[i].x, rng_ref, beat_i, st_ref, nullptr, ends, mb_i);
                        prev_rescued = res.rescued;
                        if (rec_trace) {
                            ref_pq.push_back((float) (st_ref.sum_p_d - pd0));
                            ref_pq.push_back((float) (st_ref.sum_min - sm0));
                        }
                        if (res.rescued && ref_first_rescue < 0) {
                            ref_first_rescue = (int32_t) i;
                        }
                    } else {
                        res.accepted = rows[i].x == draft[i];
                        prev_rescued = false;
                        if (rec_trace) {
                            ref_pq.push_back(-1.0f);
                            ref_pq.push_back(-1.0f);
                        }
                    }
                    const bool stopped = ends(res.id);
                    ref_tokens.push_back(res.id);
                    if (!res.accepted || stopped) {
                        break;
                    }
                }
                if (i == draft.size()) {
                    ref_top1.push_back(rows[i].top1);
                    ref_tokens.push_back(rows[i].x);
                }

                // New batched dev-accept path
                const auto dev = common_sampler_dev_accept_batch_pq(
                        rows, draft, draft_q, rng_dev, lossy != 0, mb_configs[cfg_idx],
                        st_dev, nullptr, replay, rec_trace, is_stop);

                if (dev.tokens != ref_tokens ||
                        dev.top1_trace != ref_top1 ||
                        dev.pq_trace != ref_pq ||
                        dev.first_rescue != ref_first_rescue ||
                        rng_dev != rng_ref ||
                        st_dev.n_pos != st_ref.n_pos ||
                        st_dev.n_match != st_ref.n_match ||
                        st_dev.n_extra != st_ref.n_extra ||
                        st_dev.n_rej != st_ref.n_rej ||
                        st_dev.n_lossy != st_ref.n_lossy ||
                        st_dev.n_mb_weighted != st_ref.n_mb_weighted ||
                        st_dev.n_mb_no_consec != st_ref.n_mb_no_consec ||
                        std::fabs(st_dev.sum_p_d - st_ref.sum_p_d) > 1e-12 ||
                        std::fabs(st_dev.sum_min - st_ref.sum_min) > 1e-12) {
                    std::fprintf(stderr, "FAIL: pq/RNG mismatch at cfg=%d lossy=%d round=%d\n", cfg_idx, lossy, r);
                    return 1;
                }
                total_rounds++;
            }
        }
    }

    std::printf("PASS: test_pq_rng_identity (%d rounds, 100%% bit/RNG identical)\n", total_rounds);
    return 0;
}

static int test_async_upload_ring() {
    ggml_backend_load_all();

    // Find a GPU backend if available, plus CPU backend.
    ggml_backend_t gpu_be = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(dev);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpu_be = ggml_backend_dev_init(dev, nullptr);
            if (gpu_be != nullptr) {
                break;
            }
        }
    }
    ggml_backend_t cpu_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu_be == nullptr) {
        std::fprintf(stderr, "FAIL: cannot init CPU backend\n");
        if (gpu_be) { ggml_backend_free(gpu_be); }
        return 1;
    }

    std::vector<ggml_backend_t> bes;
    if (gpu_be) { bes.push_back(gpu_be); }
    bes.push_back(cpu_be);

    ggml_backend_sched_t sched = ggml_backend_sched_new(bes.data(), nullptr, (int) bes.size(), 64, false, false);
    if (sched == nullptr) {
        std::fprintf(stderr, "FAIL: cannot create backend sched\n");
        if (gpu_be) { ggml_backend_free(gpu_be); }
        ggml_backend_free(cpu_be);
        return 1;
    }

    // Queue 12 overlapping submissions (3x the 4-slot ring) into 12 DISTINCT destination pairs
    // without intermediate host syncs, forcing live ring-slot reuse while earlier transfers are
    // in flight, then synchronize once at the end and verify every destination byte-for-byte.
    constexpr int N_STEPS = 12;
    struct ggml_init_params gparams = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * src_ctx = ggml_init(gparams);
    ggml_context * dst_ctx = ggml_init(gparams);
    ggml_tensor * t_tok_src[N_STEPS];
    ggml_tensor * t_pos_src[N_STEPS];
    ggml_tensor * d_tok[N_STEPS];
    ggml_tensor * d_pos[N_STEPS];
    for (int s = 0; s < N_STEPS; ++s) {
        t_tok_src[s] = ggml_new_tensor_1d(src_ctx, GGML_TYPE_I32, 8);
        t_pos_src[s] = ggml_new_tensor_1d(src_ctx, GGML_TYPE_I32, 8);
        d_tok[s]     = ggml_new_tensor_1d(dst_ctx, GGML_TYPE_I32, 8);
        d_pos[s]     = ggml_new_tensor_1d(dst_ctx, GGML_TYPE_I32, 8);
    }

    ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(src_ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_t target_be = gpu_be ? gpu_be : cpu_be;
    ggml_backend_buffer_t dst_buf  = ggml_backend_alloc_ctx_tensors(dst_ctx, target_be);
    if (!host_buf || !dst_buf) {
        std::fprintf(stderr, "FAIL: buffer alloc failed\n");
        if (dst_buf)  { ggml_backend_buffer_free(dst_buf); }
        if (host_buf) { ggml_backend_buffer_free(host_buf); }
        ggml_free(dst_ctx);
        ggml_free(src_ctx);
        ggml_backend_sched_free(sched);
        if (gpu_be) { ggml_backend_free(gpu_be); }
        ggml_backend_free(cpu_be);
        return 1;
    }

    {
        llama_spec_async_upload_ring ring;
        int32_t tok_expected[N_STEPS][8];
        int32_t pos_expected[N_STEPS][8];

        // Enqueue all 12 steps back-to-back with NO intermediate ggml_backend_synchronize()
        for (int step = 0; step < N_STEPS; ++step) {
            for (int k = 0; k < 8; ++k) {
                tok_expected[step][k] = step * 100 + k + 7;
                pos_expected[step][k] = step * 1000 + k * 3 + 11;
            }
            std::memcpy(t_tok_src[step]->data, tok_expected[step], sizeof(tok_expected[step]));
            std::memcpy(t_pos_src[step]->data, pos_expected[step], sizeof(pos_expected[step]));

            ring.begin_step(bes);
            const bool ok1 = ring.stage_and_upload_copy(target_be, t_tok_src[step], d_tok[step]);
            const bool ok2 = ring.stage_and_upload_copy(target_be, t_pos_src[step], d_pos[step]);
            if (!ok1) { ggml_backend_tensor_set(d_tok[step], tok_expected[step], 0, sizeof(tok_expected[step])); }
            if (!ok2) { ggml_backend_tensor_set(d_pos[step], pos_expected[step], 0, sizeof(pos_expected[step])); }
            ring.record_step(bes);
        }

        // Single final sync after all 12 overlapping submissions (3 full ring wraps)
        ring.flush_all();
        ggml_backend_synchronize(target_be);

        for (int step = 0; step < N_STEPS; ++step) {
            int32_t tok_out[8] = {};
            int32_t pos_out[8] = {};
            ggml_backend_tensor_get(d_tok[step], tok_out, 0, sizeof(tok_out));
            ggml_backend_tensor_get(d_pos[step], pos_out, 0, sizeof(pos_out));
            if (std::memcmp(tok_expected[step], tok_out, sizeof(tok_out)) != 0 ||
                    std::memcmp(pos_expected[step], pos_out, sizeof(pos_out)) != 0) {
                std::fprintf(stderr, "FAIL: overlapping async upload ring mismatch at step %d\n", step);
                ggml_backend_buffer_free(dst_buf);
                ggml_backend_buffer_free(host_buf);
                ggml_free(dst_ctx);
                ggml_free(src_ctx);
                ggml_backend_sched_free(sched);
                if (gpu_be) { ggml_backend_free(gpu_be); }
                ggml_backend_free(cpu_be);
                return 1;
            }
        }
        const bool is_cuda = gpu_be != nullptr && std::strstr(ggml_backend_name(gpu_be), "CUDA") != nullptr;
        if (is_cuda && ring.n_async_copies != (uint64_t) (N_STEPS * 2)) {
            std::fprintf(stderr, "FAIL: expected %d async CUDA copies, got %llu\n",
                    N_STEPS * 2, (unsigned long long) ring.n_async_copies);
            ggml_backend_buffer_free(dst_buf);
            ggml_backend_buffer_free(host_buf);
            ggml_free(dst_ctx);
            ggml_free(src_ctx);
            ggml_backend_sched_free(sched);
            ggml_backend_free(gpu_be);
            ggml_backend_free(cpu_be);
            return 1;
        }
        // Also verify unsupported host->host fallback increments sync_fallbacks cleanly
        const uint64_t fb_before = ring.n_sync_fallbacks;
        ring.begin_step(bes);
        const bool host_ok = ring.stage_and_upload_copy(cpu_be, t_tok_src[0], t_pos_src[0]);
        ring.record_step(bes);
        if (host_ok || ring.n_sync_fallbacks != fb_before + 1) {
            std::fprintf(stderr, "FAIL: host->host fallback did not decline cleanly\n");
            ggml_backend_buffer_free(dst_buf);
            ggml_backend_buffer_free(host_buf);
            ggml_free(dst_ctx);
            ggml_free(src_ctx);
            ggml_backend_sched_free(sched);
            if (gpu_be) { ggml_backend_free(gpu_be); }
            ggml_backend_free(cpu_be);
            return 1;
        }
        std::printf("PASS: test_async_upload_ring (%d overlapping steps, gpu=%d, async_copies=%llu, sync_fallbacks=%llu)\n",
                N_STEPS, gpu_be != nullptr ? 1 : 0,
                (unsigned long long) ring.n_async_copies,
                (unsigned long long) ring.n_sync_fallbacks);
    }

    ggml_backend_buffer_free(dst_buf);
    ggml_backend_buffer_free(host_buf);
    ggml_free(dst_ctx);
    ggml_free(src_ctx);
    ggml_backend_sched_free(sched);
    if (gpu_be) { ggml_backend_free(gpu_be); }
    ggml_backend_free(cpu_be);
    return 0;
}

int main() {
    if (llama_synchronize_is_held(nullptr)) {
        std::fprintf(stderr, "FAIL: llama_synchronize_is_held(nullptr) must be false\n");
        return 1;
    }
    if (test_pq_rng_identity() != 0) {
        return 1;
    }
    if (test_async_upload_ring() != 0) {
        return 1;
    }
    std::printf("ALL PASS: test-spec-dev-accept\n");
    return 0;
}
