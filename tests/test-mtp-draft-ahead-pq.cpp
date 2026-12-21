#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-mtp-draft-ahead.h"
#include "gguf.h"
#include "llama.h"
#include "sampling.h"
#include "../src/llama-arch.h"
#include "test-kv-writer.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static llama_sampler * make_verify_chain(int32_t top_k, float top_p, float temp, uint32_t seed) {
    auto cparams = llama_sampler_chain_default_params();
    cparams.no_perf = true;
    llama_sampler * chain = llama_sampler_chain_init(cparams);
    if (top_k > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
    }
    if (top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    }
    if (temp != 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    return chain;
}

struct rowblock_dist_out {
    int32_t              k_cand = 0;
    std::vector<int32_t> sampled; // [n_rows]
    std::vector<float>   probs;   // [n_rows * k_cand]
    std::vector<int32_t> cands;   // [n_rows * k_cand]
};

static rowblock_dist_out run_rowblock_backend(
        ggml_backend_t             backend,
        llama_sampler *            chain,
        const std::vector<float> & logits_2d,
        int32_t                    n_vocab,
        int32_t                    n_rows) {
    if (chain->iface->backend_reset) {
        chain->iface->backend_reset(chain);
    }

    const size_t ctx_size = ggml_tensor_overhead() * 128 + ggml_graph_overhead();
    std::vector<uint8_t> ctx_buf(ctx_size);
    struct ggml_init_params gp = { ctx_size, ctx_buf.data(), true };
    ggml_context * ctx = ggml_init(gp);
    assert(ctx != nullptr);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * t_logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, n_rows);
    ggml_set_input(t_logits);

    struct llama_sampler_data data = { t_logits, nullptr, nullptr, nullptr };
    assert(chain->iface->backend_apply != nullptr);
    chain->iface->backend_apply(chain, ctx, gf, &data);

    assert(data.sampled != nullptr && ggml_nelements(data.sampled) == n_rows);
    assert(data.probs != nullptr && data.probs->type == GGML_TYPE_F32 && data.probs->ne[1] == n_rows);
    assert(data.candidates != nullptr && data.candidates->type == GGML_TYPE_I32 &&
           data.candidates->ne[0] == data.probs->ne[0] && data.candidates->ne[1] == n_rows);

    ggml_set_output(data.sampled);
    ggml_set_output(data.probs);
    ggml_set_output(data.candidates);
    ggml_build_forward_expand(gf, data.sampled);
    ggml_build_forward_expand(gf, data.probs);
    ggml_build_forward_expand(gf, data.candidates);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(allocr, gf));

    ggml_backend_tensor_set(t_logits, logits_2d.data(), 0, logits_2d.size() * sizeof(float));
    if (chain->iface->backend_set_input) {
        chain->iface->backend_set_input(chain);
    }
    assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    rowblock_dist_out out;
    out.k_cand = (int32_t) data.probs->ne[0];
    out.sampled.resize((size_t) n_rows);
    out.probs.resize((size_t) n_rows * (size_t) out.k_cand);
    out.cands.resize((size_t) n_rows * (size_t) out.k_cand);

    ggml_backend_tensor_get(data.sampled,    out.sampled.data(), 0, out.sampled.size() * sizeof(int32_t));
    ggml_backend_tensor_get(data.probs,      out.probs.data(),   0, out.probs.size()   * sizeof(float));
    ggml_backend_tensor_get(data.candidates, out.cands.data(),   0, out.cands.size()   * sizeof(int32_t));

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return out;
}

// Peek n_draws sequential uniform_real_distribution<double>(0.0, 1.0) values without mutating rng.
static void peek_draws_from_rng(const std::mt19937 & rng, double * out_draws, int32_t n_draws) {
    std::mt19937 copy = rng;
    for (int32_t i = 0; i < n_draws; ++i) {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        out_draws[i] = uniform(copy);
    }
}

// Host reference loop mirroring common_sampler_sample_and_accept_n_pq with beat=false, no grammar/stop/EOG.
static void run_host_pq_reference(
        const int32_t *                                    verify_ids,
        const float *                                      p_probs,
        const int32_t *                                    p_cands,
        int32_t                                            p_k,
        const std::vector<int32_t> &                       draft_ids,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        std::mt19937 &                                     pq_rng,
        common_sampler_pq_stats &                          stats,
        int32_t &                                          out_acc,
        int32_t &                                          out_anchor) {
    const int32_t n_draft = (int32_t) draft_ids.size();
    const std::function<bool(llama_token)> no_stop;
    const common_sampler_mb_params mb{};

    int32_t i = 0;
    for (; i < n_draft; ++i) {
        const llama_token x = verify_ids[i];
        std::vector<llama_token_data> cur((size_t) p_k);
        int32_t sel = -1;
        for (int32_t k = 0; k < p_k; ++k) {
            const int32_t id = p_cands[(size_t) i * (size_t) p_k + (size_t) k];
            const float   pr = p_probs[(size_t) i * (size_t) p_k + (size_t) k];
            cur[k] = llama_token_data{ id, 0.0f, pr };
            if (sel < 0 && id == x) {
                sel = k;
            }
        }
        llama_token_data_array p_arr = { cur.data(), cur.size(), sel, false };
        const bool have_q = (size_t) i < draft_q.size() && !draft_q[i].empty();
        const bool have_p = p_arr.size > 0 && p_arr.selected >= 0;

        common_sampler_pq_result res{x};
        if (have_q && have_p) {
            res = common_sampler_verify_pq(p_arr, draft_q[i], draft_ids[i], x, pq_rng, /*beat=*/false, stats, nullptr, no_stop, mb);
        } else {
            res.accepted = (x == draft_ids[i]);
        }
        if (!res.accepted) {
            out_acc    = i;
            out_anchor = res.id;
            return;
        }
    }
    out_acc    = n_draft;
    out_anchor = verify_ids[n_draft];
}

static void pack_pq_input(
        ggml_mtp_ahead_pq_input &                          pq_in,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        const std::mt19937 &                               pq_rng,
        int32_t                                            n_draft,
        int32_t                                            p_k) {
    std::memset(&pq_in, 0, sizeof(pq_in));
    pq_in.enabled = 1;
    pq_in.p_k     = p_k;
    peek_draws_from_rng(pq_rng, pq_in.u_draws, n_draft + 1);
    for (size_t j = 0; j < draft_q.size() && (int32_t) j < n_draft; ++j) {
        assert((int32_t) draft_q[j].size() <= GGML_MTP_AHEAD_PQ_MAX_Q);
        pq_in.q_len[j] = (int32_t) draft_q[j].size();
        for (size_t k = 0; k < draft_q[j].size(); ++k) {
            pq_in.q_ids[j][k]   = draft_q[j][k].id;
            pq_in.q_probs[j][k] = draft_q[j][k].p;
        }
    }
}

static void test_env_and_layout() {
    assert(!ggml_mtp_ahead_exact_pq_parse_env(nullptr));
    assert(!ggml_mtp_ahead_exact_pq_parse_env(""));
    assert(!ggml_mtp_ahead_exact_pq_parse_env("0"));
    assert(!ggml_mtp_ahead_exact_pq_parse_env("false"));
    assert(!ggml_mtp_ahead_exact_pq_parse_env("true"));
    assert(!ggml_mtp_ahead_exact_pq_parse_env("2"));
    assert(!ggml_mtp_ahead_exact_pq_parse_env("1 "));
    assert(ggml_mtp_ahead_exact_pq_parse_env("1"));

    assert(sizeof(ggml_mtp_ahead_pq_input) % sizeof(int32_t) == 0);
    assert(sizeof(ggml_mtp_ahead_pq_input) % 8 == 0);

    // Null / invalid args for common_sampler_peek_pq_draws must cleanly return false
    double draws[4] = {};
    assert(!common_sampler_peek_pq_draws(nullptr, draws, 4));
    assert(!common_sampler_peek_pq_draws(nullptr, nullptr, 4));
    assert(!common_sampler_peek_pq_draws(nullptr, draws, 0));
    assert(!common_sampler_peek_pq_draws(nullptr, draws, -1));
    printf("  [1/6] env parsing, struct layout & peek guards: PASS\n");
}

static void test_rowblock_backend_parity() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    assert(backend != nullptr);

    const int32_t n_vocab = 256;
    const int32_t top_k   = 20;
    const float   top_p   = 0.95f;
    const float   temp    = 1.0f;

    std::mt19937 logit_rng(20261220u);
    std::mt19937 pq_rng(424242u);
    std::mt19937 draft_rng(1337u);
    std::normal_distribution<float> norm(0.0f, 1.8f);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    common_sampler_pq_stats stats{};
    int32_t n_rounds_checked = 0;
    int32_t n_all_accepted   = 0;
    int32_t n_id_misses_saved = 0;

    for (const int32_t n_draft : { 1, 2, 3, 4 }) {
        const int32_t n_rows = n_draft + 1;
        llama_sampler * chain = make_verify_chain(top_k, top_p, temp, 7000u + (uint32_t) n_draft);
        assert(chain->iface->backend_init(chain, ggml_backend_get_default_buffer_type(backend), (uint32_t) n_rows));

        for (int32_t round = 0; round < 120; ++round) {
            std::vector<float> logits((size_t) n_vocab * (size_t) n_rows);
            for (int32_t r = 0; r < n_rows; ++r) {
                for (int32_t v = 0; v < n_vocab; ++v) {
                    logits[(size_t) r * (size_t) n_vocab + (size_t) v] = norm(logit_rng);
                }
                // Create varied sharpness regimes (peaked, moderate, flat)
                const float boost = (round % 3 == 0) ? 4.5f : ((round % 3 == 1) ? 2.2f : 0.6f);
                logits[(size_t) r * (size_t) n_vocab + (size_t) ((round * 7 + r * 3) % n_vocab)] += boost;
                logits[(size_t) r * (size_t) n_vocab + (size_t) ((round * 7 + r * 3 + 1) % n_vocab)] += boost * 0.85f;
            }

            const auto be = run_rowblock_backend(backend, chain, logits, n_vocab, n_rows);
            assert(be.k_cand == top_k);

            // Craft realistic perturbed draft distributions q_j over top-K (plus occasional outside tokens)
            std::vector<int32_t> draft_ids((size_t) n_draft);
            std::vector<std::vector<llama_token_data>> draft_q((size_t) n_draft);
            for (int32_t j = 0; j < n_draft; ++j) {
                const float *   pr_row = be.probs.data() + (size_t) j * (size_t) be.k_cand;
                const int32_t * id_row = be.cands.data() + (size_t) j * (size_t) be.k_cand;
                std::vector<llama_token_data> qj;
                double sum = 0.0;
                for (int32_t k = 0; k < be.k_cand; ++k) {
                    const double scale = ((k + round + j) % 2 == 0) ? 0.70 : 1.35;
                    const float  qp    = (float) (pr_row[k] * scale + 0.005);
                    qj.push_back(llama_token_data{ id_row[k], 0.0f, qp });
                    sum += qp;
                }
                for (auto & c : qj) {
                    c.p = (float) (c.p / sum);
                }
                // Sample a draft token from qj
                const double u_d = uni(draft_rng);
                double run = 0.0;
                int32_t d_tok = qj.back().id;
                for (const auto & c : qj) {
                    run += c.p;
                    if (run >= u_d) {
                        d_tok = c.id;
                        break;
                    }
                }
                draft_ids[j] = d_tok;
                draft_q[j]   = std::move(qj);
            }

            // Pack exact-pq device input BEFORE host advances pq_rng (exact server-context.cpp timing!)
            ggml_mtp_ahead_pq_input pq_in;
            pack_pq_input(pq_in, draft_q, pq_rng, n_draft, be.k_cand);

            int32_t dev_acc = -1, dev_anchor = -1;
            const bool dev_ok = ggml_mtp_ahead_compute_accept_pq(
                    be.sampled.data(),
                    be.probs.data(),
                    be.cands.data(),
                    pq_in.p_k,
                    draft_ids.data(),
                    pq_in.q_len,
                    &pq_in.q_ids[0][0],
                    &pq_in.q_probs[0][0],
                    pq_in.u_draws,
                    n_draft,
                    n_vocab,
                    dev_acc,
                    dev_anchor);
            assert(dev_ok);

            int32_t host_acc = -1, host_anchor = -1;
            run_host_pq_reference(
                    be.sampled.data(), be.probs.data(), be.cands.data(), be.k_cand,
                    draft_ids, draft_q, pq_rng, stats, host_acc, host_anchor);

            assert(dev_acc == host_acc);
            assert(dev_anchor == host_anchor);
            if (host_acc == n_draft) {
                n_all_accepted++;
            }

            // Compare against plain ID-match to verify exact-pq actually saves temp=1.0 misses!
            int32_t id_acc = -1, id_anchor = -1;
            assert(ggml_mtp_ahead_compute_accept(be.sampled.data(), draft_ids.data(), n_draft, n_vocab, id_acc, id_anchor));
            if (id_acc != host_acc || id_anchor != host_anchor) {
                n_id_misses_saved++;
            }
            n_rounds_checked++;
        }
        llama_sampler_free(chain);
    }

    ggml_backend_free(backend);

    // Ensure every single p/q branch (match, extra, rej, all-accepted bonus) actually fired!
    assert(stats.n_match > 50);
    assert(stats.n_extra > 30);
    assert(stats.n_rej   > 50);
    assert(n_all_accepted > 10);
    assert(n_id_misses_saved > 50);
    printf("  [2/6] real row-block backend temp=1.0 parity (%d rounds, match=%zu extra=%zu rej=%zu bonus=%d, id_misses_saved=%d): PASS\n",
            n_rounds_checked, stats.n_match, stats.n_extra, stats.n_rej, n_all_accepted, n_id_misses_saved);
}

static void test_edge_cases_and_temp0() {
    const int32_t n_vocab = 1000;

    // (a) temp=0 greedy / disabled pq -> exact ID-match
    {
        const int32_t verify_ids[4] = { 10, 20, 35, 40 };
        const int32_t draft_ids[3]  = { 10, 20, 30 };
        int32_t acc = -1, anchor = -1;
        assert(ggml_mtp_ahead_compute_accept(verify_ids, draft_ids, 3, n_vocab, acc, anchor));
        assert(acc == 2 && anchor == 35);

        // Passing null p_probs/p_cands to compute_accept_pq falls back to ID-match
        int32_t acc2 = -1, anchor2 = -1;
        assert(ggml_mtp_ahead_compute_accept_pq(verify_ids, nullptr, nullptr, 0,
                draft_ids, nullptr, nullptr, nullptr, nullptr, 3, n_vocab, acc2, anchor2));
        assert(acc2 == 2 && anchor2 == 35);
    }

    // (b) p_d == 0.0 (draft token absent from target p) -> rejected immediately, 1 residual draw
    {
        const int32_t p_k = 3;
        const int32_t verify_ids[2] = { 5, 9 };
        const float   p_probs[6]    = { 0.5f, 0.3f, 0.2f,  1.0f, 0.0f, 0.0f };
        const int32_t p_cands[6]    = { 5,    6,    7,     9,    0,    0 };
        const std::vector<int32_t> draft_ids = { 42 };
        const std::vector<std::vector<llama_token_data>> draft_q = {
            { { 42, 0.0f, 0.7f }, { 5, 0.0f, 0.3f } }
        };
        std::mt19937 rng(101u);
        ggml_mtp_ahead_pq_input pq_in;
        pack_pq_input(pq_in, draft_q, rng, 1, p_k);
        int32_t da = -1, dn = -1, ha = -1, hn = -1;
        common_sampler_pq_stats st{};
        assert(ggml_mtp_ahead_compute_accept_pq(verify_ids, p_probs, p_cands, p_k, draft_ids.data(),
                pq_in.q_len, &pq_in.q_ids[0][0], &pq_in.q_probs[0][0], pq_in.u_draws, 1, n_vocab, da, dn));
        run_host_pq_reference(verify_ids, p_probs, p_cands, p_k, draft_ids, draft_q, rng, st, ha, hn);
        assert(da == 0 && da == ha && dn == hn && st.n_rej == 1);
    }

    // (c) q_d == 0.0 (draft token absent from draft q) -> rejected immediately, residual draw matches host
    {
        const int32_t p_k = 3;
        const int32_t verify_ids[2] = { 5, 9 };
        const float   p_probs[6]    = { 0.5f, 0.3f, 0.2f,  1.0f, 0.0f, 0.0f };
        const int32_t p_cands[6]    = { 5,    6,    7,     9,    0,    0 };
        const std::vector<int32_t> draft_ids = { 6 };
        const std::vector<std::vector<llama_token_data>> draft_q = {
            { { 5, 0.0f, 0.8f }, { 7, 0.0f, 0.2f } }
        };
        std::mt19937 rng(202u);
        ggml_mtp_ahead_pq_input pq_in;
        pack_pq_input(pq_in, draft_q, rng, 1, p_k);
        int32_t da = -1, dn = -1, ha = -1, hn = -1;
        common_sampler_pq_stats st{};
        assert(ggml_mtp_ahead_compute_accept_pq(verify_ids, p_probs, p_cands, p_k, draft_ids.data(),
                pq_in.q_len, &pq_in.q_ids[0][0], &pq_in.q_probs[0][0], pq_in.u_draws, 1, n_vocab, da, dn));
        run_host_pq_reference(verify_ids, p_probs, p_cands, p_k, draft_ids, draft_q, rng, st, ha, hn);
        assert(da == 0 && da == ha && dn == hn && st.n_rej == 1);
    }

    // (d) total == 0.0 (p <= q everywhere) -> fallback repl = x, zero residual draw
    {
        const int32_t p_k = 2;
        const int32_t verify_ids[2] = { 11, 22 };
        const int32_t p_cands[4]    = { 11,   12,    22,   0 };
        const std::vector<int32_t> draft_ids = { 12 };
        // p_d=0.4, q_d=0.6 (a=2/3, r=(2/3-0.4)/0.6=0.444) and p[0]=0.5 <= q[0]=0.5 so total == 0.0 when rejected!
        const float p_probs2[4] = { 0.5f, 0.4f, 1.0f, 0.0f };
        const std::vector<std::vector<llama_token_data>> draft_q2 = {
            { { 11, 0.0f, 0.5f }, { 12, 0.0f, 0.6f } }
        };
        // Find a seed where u0 >= r so extra rejects and hits total == 0.0
        for (uint32_t s = 1; s < 50; ++s) {
            std::mt19937 rng(s);
            ggml_mtp_ahead_pq_input pq_in;
            pack_pq_input(pq_in, draft_q2, rng, 1, p_k);
            int32_t da = -1, dn = -1, ha = -1, hn = -1;
            common_sampler_pq_stats st{};
            assert(ggml_mtp_ahead_compute_accept_pq(verify_ids, p_probs2, p_cands, p_k, draft_ids.data(),
                    pq_in.q_len, &pq_in.q_ids[0][0], &pq_in.q_probs[0][0], pq_in.u_draws, 1, n_vocab, da, dn));
            run_host_pq_reference(verify_ids, p_probs2, p_cands, p_k, draft_ids, draft_q2, rng, st, ha, hn);
            assert(da == ha && dn == hn);
            if (ha == 0) {
                assert(dn == 11); // fallback repl == x
                break;
            }
        }
    }

    // (e) x not present in p_cands (!found_x) -> matches host sampled_backend_has_probs==false ID-match fallback
    {
        const int32_t p_k = 2;
        const int32_t verify_ids[3] = { 99, 88, 77 }; // 99 is NOT in p_cands[0..1]
        const float   p_probs[6]    = { 0.6f, 0.4f,  0.7f, 0.3f,  1.0f, 0.0f };
        const int32_t p_cands[6]    = { 10,   20,    88,   30,    77,   0 };
        const std::vector<int32_t> draft_ids = { 10, 88 };
        const std::vector<std::vector<llama_token_data>> draft_q = {
            { { 10, 0.0f, 0.5f }, { 20, 0.0f, 0.5f } },
            { { 88, 0.0f, 0.9f }, { 30, 0.0f, 0.1f } }
        };
        std::mt19937 rng(303u);
        ggml_mtp_ahead_pq_input pq_in;
        pack_pq_input(pq_in, draft_q, rng, 2, p_k);
        int32_t da = -1, dn = -1, ha = -1, hn = -1;
        common_sampler_pq_stats st{};
        assert(ggml_mtp_ahead_compute_accept_pq(verify_ids, p_probs, p_cands, p_k, draft_ids.data(),
                pq_in.q_len, &pq_in.q_ids[0][0], &pq_in.q_probs[0][0], pq_in.u_draws, 2, n_vocab, da, dn));
        run_host_pq_reference(verify_ids, p_probs, p_cands, p_k, draft_ids, draft_q, rng, st, ha, hn);
        assert(da == 0 && dn == 99 && da == ha && dn == hn && st.n_pos == 0);
    }

    // (f) Mixed empty q[1] (e.g., hybrid relay token without q) with exact p/q on q[0] and q[2]
    {
        const int32_t p_k = 3;
        const int32_t verify_ids[4] = { 5, 15, 25, 35 };
        const float   p_probs[12]   = {
            0.3f, 0.6f, 0.1f,
            0.8f, 0.1f, 0.1f,
            0.2f, 0.7f, 0.1f,
            1.0f, 0.0f, 0.0f
        };
        const int32_t p_cands[12]   = {
            5,  6,  7,
            15, 16, 17,
            25, 26, 27,
            35, 0,  0
        };
        const std::vector<int32_t> draft_ids = { 6, 15, 26 };
        const std::vector<std::vector<llama_token_data>> draft_q = {
            { { 6, 0.0f, 0.6f }, { 5, 0.0f, 0.4f } }, // p_d=0.6, q_d=0.6 -> a=1, r=1 -> ALWAYS extra-accept!
            {},                                        // empty q -> ID-match (15 == 15 -> match!)
            { { 26, 0.0f, 0.9f }, { 25, 0.0f, 0.1f } } // extra or rej depending on u
        };
        for (uint32_t s = 1; s <= 40; ++s) {
            std::mt19937 rng(s);
            ggml_mtp_ahead_pq_input pq_in;
            pack_pq_input(pq_in, draft_q, rng, 3, p_k);
            int32_t da = -1, dn = -1, ha = -1, hn = -1;
            common_sampler_pq_stats st{};
            assert(ggml_mtp_ahead_compute_accept_pq(verify_ids, p_probs, p_cands, p_k, draft_ids.data(),
                    pq_in.q_len, &pq_in.q_ids[0][0], &pq_in.q_probs[0][0], pq_in.u_draws, 3, n_vocab, da, dn));
            run_host_pq_reference(verify_ids, p_probs, p_cands, p_k, draft_ids, draft_q, rng, st, ha, hn);
            assert(da == ha && dn == hn && da >= 2);
        }
    }

    // (g) Out-of-vocab clamping safety
    {
        const int32_t p_k = 2;
        const int32_t verify_ids[2] = { 5, 999999 }; // bonus out of vocab!
        const float   p_probs[4]    = { 0.8f, 0.2f, 1.0f, 0.0f };
        const int32_t p_cands[4]    = { 5,    6,    999999, 0 };
        const std::vector<int32_t> draft_ids = { 5 };
        const std::vector<std::vector<llama_token_data>> draft_q = { { { 5, 0.0f, 0.8f }, { 6, 0.0f, 0.2f } } };
        std::mt19937 rng(7u);
        ggml_mtp_ahead_pq_input pq_in;
        pack_pq_input(pq_in, draft_q, rng, 1, p_k);
        int32_t da = -1, dn = -1;
        const bool ok = ggml_mtp_ahead_compute_accept_pq(verify_ids, p_probs, p_cands, p_k, draft_ids.data(),
                pq_in.q_len, &pq_in.q_ids[0][0], &pq_in.q_probs[0][0], pq_in.u_draws, 1, n_vocab, da, dn);
        assert(!ok && da == 1 && dn == 0);
    }

    printf("  [3/6] temp=0 fallback & edge cases (p_d=0, q_d=0, total=0, !found_x, mixed empty q, OOB): PASS\n");
}

static void test_wide_k_and_max_draft_fuzz() {
    std::mt19937 gen(998877u);
    std::mt19937 pq_rng(554433u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int32_t n_vocab = 4096;
    common_sampler_pq_stats stats{};
    int32_t total_rounds = 0;

    for (const int32_t p_k : { 1, 2, 4, 16, 20, 64 }) {
        for (const int32_t n_draft : { 1, 2, 3, 8 }) {
            for (int32_t r = 0; r < 30; ++r) {
                const int32_t n_rows = n_draft + 1;
                std::vector<int32_t> verify_ids((size_t) n_rows);
                std::vector<float>   p_probs((size_t) n_rows * (size_t) p_k);
                std::vector<int32_t> p_cands((size_t) n_rows * (size_t) p_k);
                std::vector<int32_t> draft_ids((size_t) n_draft);
                std::vector<std::vector<llama_token_data>> draft_q((size_t) n_draft);

                for (int32_t i = 0; i < n_rows; ++i) {
                    // Build distinct candidate IDs and normalized probs (with occasional zero-tail entries)
                    double sum = 0.0;
                    for (int32_t k = 0; k < p_k; ++k) {
                        p_cands[(size_t) i * (size_t) p_k + (size_t) k] = 10 + k * 3 + (i % 2);
                        const bool zero_tail = (p_k >= 4 && k >= p_k - 2 && (r % 2 == 0));
                        const double w = zero_tail ? 0.0 : (uni(gen) + 1e-4);
                        p_probs[(size_t) i * (size_t) p_k + (size_t) k] = (float) w;
                        sum += w;
                    }
                    double run = 0.0;
                    const double u_x = uni(gen);
                    int32_t x_tok = p_cands[(size_t) i * (size_t) p_k];
                    for (int32_t k = 0; k < p_k; ++k) {
                        p_probs[(size_t) i * (size_t) p_k + (size_t) k] =
                                (float) ((double) p_probs[(size_t) i * (size_t) p_k + (size_t) k] / sum);
                        run += p_probs[(size_t) i * (size_t) p_k + (size_t) k];
                        if (run >= u_x && x_tok == p_cands[(size_t) i * (size_t) p_k] && k > 0) {
                            x_tok = p_cands[(size_t) i * (size_t) p_k + (size_t) k];
                        }
                    }
                    verify_ids[i] = x_tok;

                    if (i < n_draft) {
                        const int32_t qn = (r % 7 == 0 && i == 0) ? 0 : std::min(p_k, 1 + (int32_t) (gen() % 64));
                        double qsum = 0.0;
                        draft_q[i].resize((size_t) qn);
                        for (int32_t k = 0; k < qn; ++k) {
                            const int32_t qid = (k < p_k) ? p_cands[(size_t) i * (size_t) p_k + (size_t) k] : (2000 + k);
                            const double qw = uni(gen) + 1e-4;
                            draft_q[i][k] = llama_token_data{ qid, 0.0f, (float) qw };
                            qsum += qw;
                        }
                        for (int32_t k = 0; k < qn; ++k) {
                            draft_q[i][k].p = (float) ((double) draft_q[i][k].p / qsum);
                        }
                        draft_ids[i] = (qn > 0) ? draft_q[i][gen() % (size_t) qn].id : p_cands[(size_t) i * (size_t) p_k];
                    }
                }

                ggml_mtp_ahead_pq_input pq_in;
                pack_pq_input(pq_in, draft_q, pq_rng, n_draft, p_k);

                int32_t da = -1, dn = -1, ha = -1, hn = -1;
                assert(ggml_mtp_ahead_compute_accept_pq(
                        verify_ids.data(), p_probs.data(), p_cands.data(), p_k,
                        draft_ids.data(), pq_in.q_len, &pq_in.q_ids[0][0], &pq_in.q_probs[0][0],
                        pq_in.u_draws, n_draft, n_vocab, da, dn));
                run_host_pq_reference(
                        verify_ids.data(), p_probs.data(), p_cands.data(), p_k,
                        draft_ids, draft_q, pq_rng, stats, ha, hn);
                assert(da == ha && dn == hn);
                total_rounds++;
            }
        }
    }

    assert(stats.n_match > 100 && stats.n_extra > 100 && stats.n_rej > 100);
    printf("  [4/6] wide-K (1..64) x n_draft (1..8) fuzz parity (%d rounds, 100%% exact): PASS\n", total_rounds);
}

static void test_host_gate_authoritative() {
    // Even when exact-pq predicts (acc=2, anchor=555, draft_pos=1003 = base_pos + acc + 1), host check_hit
    // MUST still reject if host overrides via stop/EOS, grammar, vocab/sampler change, or penalty/thinking override.
    ggml_mtp_ahead_meta meta = {};
    meta.valid             = 1;
    meta.base_pos          = 1000;
    meta.n_draft           = 3;
    meta.accepted_count    = 2;
    meta.next_anchor_token = 555;
    meta.draft_pos         = 1003;
    meta.kv_len            = 1003;

    ggml_mtp_ahead_precond pc = {};
    pc.armed                    = true;
    pc.single_slot              = true;
    pc.armed_seq_id             = 0;
    pc.active_seq_id            = 0;
    pc.stopped_or_eos           = false;
    pc.prefill_interrupted      = false;
    pc.grammar_or_mask_changed  = false;
    pc.vocab_or_sampler_changed = false;
    pc.kv_can_commit            = true;
    pc.n_cap                    = 2;
    pc.actual_accepted          = 2;
    pc.actual_anchor            = 555;
    pc.actual_draft_pos         = 1003;
    pc.expected_base_pos        = 1000;

    assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_HIT);

    auto pc_stop = pc; pc_stop.stopped_or_eos = true;
    assert(ggml_mtp_ahead_check_hit(pc_stop, meta) == GGML_MTP_AHEAD_MISS_STOP_OR_EOS);

    auto pc_grmr = pc; pc_grmr.grammar_or_mask_changed = true;
    assert(ggml_mtp_ahead_check_hit(pc_grmr, meta) == GGML_MTP_AHEAD_MISS_GRAMMAR_MASK);

    auto pc_anc = pc; pc_anc.actual_anchor = 777; // e.g., think-block forcing / penalty override
    assert(ggml_mtp_ahead_check_hit(pc_anc, meta) == GGML_MTP_AHEAD_MISS_ANCHOR_MISMATCH);

    auto pc_acc = pc; pc_acc.actual_accepted = 1; pc_acc.actual_draft_pos = 1002;
    assert(ggml_mtp_ahead_check_hit(pc_acc, meta) == GGML_MTP_AHEAD_MISS_ACCEPT_MISMATCH);

    printf("  [5/6] host authoritative gate (stop/grammar/override rejection): PASS\n");
}

static void init_zero_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<uint8_t> zeros(ggml_nbytes(tensor), 0);
    ggml_backend_tensor_set(tensor, zeros.data(), 0, zeros.size());
}

static llama_model * make_tiny_vocab_model() {
    const uint32_t n_vocab = 64;
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(LLM_ARCH_LLAMA, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(256));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        std::vector<std::string> tokens(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            tokens[i] = std::string(1, (char) ('a' + (i % 26))) + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_init_from_user(meta, init_zero_tensor, nullptr, mp);
    gguf_free(meta);
    return model;
}

static void test_sampler_peek_pq_draws() {
    llama_model * model = make_tiny_vocab_model();
    assert(model != nullptr);

    // 1. Eligible temp=1.0 lossless sampler: peeks cleanly and does NOT mutate pq_rng
    {
        common_params_sampling sp;
        sp.temp       = 1.0f;
        sp.top_k      = 20;
        sp.top_p      = 0.95f;
        sp.seed       = 12345u;
        sp.spec_lossy = false;
        common_sampler * smpl = common_sampler_init(model, sp);
        assert(smpl != nullptr);

        double d1[4] = {}, d2[4] = {};
        assert(common_sampler_peek_pq_draws(smpl, d1, 4));
        assert(common_sampler_peek_pq_draws(smpl, d2, 4));
        for (int i = 0; i < 4; ++i) {
            assert(d1[i] == d2[i]); // bit-identical => zero pq_rng mutation
            assert(d1[i] >= 0.0 && d1[i] < 1.0);
        }
        common_sampler_free(smpl);
    }

    // 2. Greedy (temp=0.0): ineligible -> returns false
    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        common_sampler * smpl = common_sampler_init(model, sp);
        assert(smpl != nullptr);
        double d[4] = {};
        assert(!common_sampler_peek_pq_draws(smpl, d, 4));
        common_sampler_free(smpl);
    }

    // 3. Mode-biased (spec_lossy=true): eligible & non-mutating (verify_pq uses identical pq_rng draws before rescue)
    {
        common_params_sampling sp;
        sp.temp       = 1.0f;
        sp.top_k      = 20;
        sp.top_p      = 0.95f;
        sp.seed       = 12345u;
        sp.spec_lossy = true;
        common_sampler * smpl = common_sampler_init(model, sp);
        assert(smpl != nullptr);
        double d1[4] = {}, d2[4] = {};
        assert(common_sampler_peek_pq_draws(smpl, d1, 4));
        assert(common_sampler_peek_pq_draws(smpl, d2, 4));
        for (int i = 0; i < 4; ++i) {
            assert(d1[i] == d2[i]);
            assert(d1[i] >= 0.0 && d1[i] < 1.0);
        }
        common_sampler_free(smpl);
    }

    // 3b. Mode-biased + adaptive_p: ineligible -> returns false
    {
        common_params_sampling sp;
        sp.temp       = 1.0f;
        sp.spec_lossy = true;
        sp.samplers   = { COMMON_SAMPLER_TYPE_ADAPTIVE_P };
        common_sampler * smpl = common_sampler_init(model, sp);
        assert(smpl != nullptr);
        double d[4] = {};
        assert(!common_sampler_peek_pq_draws(smpl, d, 4));
        common_sampler_free(smpl);
    }

    // 4. Grammar active: ineligible -> returns false
    {
        common_params_sampling sp;
        sp.temp    = 1.0f;
        sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= \"a0\"");
        common_sampler * smpl = common_sampler_init(model, sp);
        assert(smpl != nullptr);
        double d[4] = {};
        assert(!common_sampler_peek_pq_draws(smpl, d, 4));
        common_sampler_free(smpl);
    }

    // 5. Reasoning budget (Nano default chat template answer-reserve lifecycle with no_reopen ban):
    //    FORCING -> ineligible; once forced end sequence completes (REASONING_BUDGET_DONE),
    //    pq + common_sampler_peek_pq_draws become eligible & non-mutating again (pq=1 ready),
    //    while bare backend_verify remains guarded when a start-token ban is active.
    {
        common_params_sampling sp;
        sp.temp                   = 1.0f;
        sp.top_k                  = 20;
        sp.top_p                  = 0.95f;
        sp.seed                   = 777u;
        sp.spec_lossy             = true;
        sp.reasoning_budget_start  = { 1 };        // e.g. [THINK]
        sp.reasoning_budget_end    = { { 2 } };    // e.g. [/THINK]
        sp.reasoning_budget_forced = { 2 };
        sp.reasoning_budget_tokens = 2;
        common_sampler * smpl = common_sampler_init(model, sp);
        assert(smpl != nullptr);
        // Enter COUNTING (start token 1), exhaust budget (2 tokens), enter FORCING
        common_sampler_accept(smpl, 1, true);
        common_sampler_accept(smpl, 3, true);
        common_sampler_accept(smpl, 4, true);
        double d1[4] = {}, d2[4] = {};
        assert(!common_sampler_peek_pq_draws(smpl, d1, 4));
        assert(common_sampler_get_backend_verify(smpl) == nullptr);
        // Block reopen (as answer reserve does on Nano) and complete forced end token 2 -> DONE
        assert(common_sampler_reasoning_block_reopen(smpl));
        common_sampler_accept(smpl, 2, true);
        std::vector<llama_token> done_bans;
        assert(common_sampler_reasoning_done_bans(smpl, done_bans) && done_bans.size() == 1 && done_bans[0] == 1);
        assert(common_sampler_pq_supported(smpl));
        assert(common_sampler_peek_pq_draws(smpl, d1, 4));
        assert(common_sampler_peek_pq_draws(smpl, d2, 4));
        for (int i = 0; i < 4; ++i) {
            assert(d1[i] == d2[i]);
            assert(d1[i] >= 0.0 && d1[i] < 1.0);
        }
        // Bare backend_verify stays nullptr when done_bans is non-empty so GPU cannot ignore the [THINK] ban
        assert(common_sampler_get_backend_verify(smpl) == nullptr);
        common_sampler_free(smpl);
    }

    // 5b. Reasoning budget DONE without no_reopen (can still re-enter COUNTING on a new start tag):
    //     both peek_pq_draws and get_backend_verify stay ineligible until reopen is blocked.
    {
        common_params_sampling sp;
        sp.temp                   = 1.0f;
        sp.top_k                  = 20;
        sp.top_p                  = 0.95f;
        sp.seed                   = 888u;
        sp.spec_lossy             = true;
        sp.reasoning_budget_start  = { 1 };
        sp.reasoning_budget_end    = { { 2 } };
        sp.reasoning_budget_forced = { 2 };
        sp.reasoning_budget_tokens = 1;
        common_sampler * smpl = common_sampler_init(model, sp);
        assert(smpl != nullptr);
        common_sampler_accept(smpl, 1, true); // COUNTING
        common_sampler_accept(smpl, 2, true); // natural end -> DONE, but no_reopen is false
        double d[4] = {};
        std::vector<llama_token> done_bans;
        assert(!common_sampler_reasoning_done_bans(smpl, done_bans));
        assert(!common_sampler_peek_pq_draws(smpl, d, 4));
        assert(common_sampler_get_backend_verify(smpl) == nullptr);
        // Once reopen is blocked, DONE with 1-token ban becomes pq-eligible
        assert(common_sampler_reasoning_block_reopen(smpl));
        assert(common_sampler_reasoning_done_bans(smpl, done_bans) && done_bans.size() == 1);
        assert(common_sampler_peek_pq_draws(smpl, d, 4));
        common_sampler_free(smpl);
    }

    llama_model_free(model);
    printf("  [6/6] common_sampler_peek_pq_draws (non-mutating + greedy/lossy/grammar/rbudget-DONE gates): PASS\n");
}

int main() {
    printf("Running test-mtp-draft-ahead-pq...\n");
    test_env_and_layout();
    test_rowblock_backend_parity();
    test_edge_cases_and_temp0();
    test_wide_k_and_max_draft_fuzz();
    test_host_gate_authoritative();
    test_sampler_peek_pq_draws();
    printf("ALL test-mtp-draft-ahead-pq checks PASSED!\n");
    return 0;
}
