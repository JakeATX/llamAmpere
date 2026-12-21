#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "sampling.h"
#include "../src/llama-ext.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// Executes a real llama_sampler_chain on the ggml CPU backend over a multi-row [n_vocab, n_rows]
// logit block, mirroring src/llama-graph.cpp's row-block sampling path (LLAMA_MTP_GPU_VERIFY=1)
// that exports data.sampled + data.probs + data.logits + data.candidates.
struct backend_rowblock_out {
    int32_t                  n_rows = 0;
    int32_t                  k_cand = 0;
    std::vector<llama_token> sampled;    // [n_rows]
    std::vector<float>       probs;      // [n_rows * k_cand]
    std::vector<float>       logits;     // [n_rows * k_cand]
    std::vector<llama_token> candidates; // [n_rows * k_cand]
};

static llama_sampler * make_chain(int32_t top_k, float top_p, float temp, uint32_t seed) {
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

static backend_rowblock_out run_backend_rowblock(
        ggml_backend_t              backend,
        llama_sampler *             chain,
        const std::vector<float> &  logits_2d,
        int32_t                     n_vocab,
        int32_t                     n_rows) {
    assert((int64_t) logits_2d.size() == (int64_t) n_vocab * n_rows);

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
    ggml_set_name(t_logits, "logits_rows");
    ggml_set_input(t_logits);

    struct llama_sampler_data data = {
        /* .logits     = */ t_logits,
        /* .probs      = */ nullptr,
        /* .sampled    = */ nullptr,
        /* .candidates = */ nullptr,
    };

    assert(chain->iface->backend_apply != nullptr);
    chain->iface->backend_apply(chain, ctx, gf, &data);

    assert(data.sampled != nullptr && ggml_nelements(data.sampled) == n_rows);
    assert(data.probs != nullptr && data.probs->type == GGML_TYPE_F32 && data.probs->ne[1] == n_rows);
    assert(data.logits != nullptr && data.logits->type == GGML_TYPE_F32 &&
           data.logits->ne[0] == data.probs->ne[0] && data.logits->ne[1] == n_rows);

    ggml_set_output(data.sampled);
    ggml_set_output(data.probs);
    ggml_set_output(data.logits);
    ggml_build_forward_expand(gf, data.sampled);
    ggml_build_forward_expand(gf, data.probs);
    ggml_build_forward_expand(gf, data.logits);
    if (data.candidates != nullptr) {
        assert(data.candidates->type == GGML_TYPE_I32 &&
               data.candidates->ne[0] == data.probs->ne[0] && data.candidates->ne[1] == n_rows);
        ggml_set_output(data.candidates);
        ggml_build_forward_expand(gf, data.candidates);
    }

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(allocr, gf));

    ggml_backend_tensor_set(t_logits, logits_2d.data(), 0, logits_2d.size() * sizeof(float));
    if (chain->iface->backend_set_input) {
        chain->iface->backend_set_input(chain);
    }

    assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    const int32_t k_cand = (int32_t) data.probs->ne[0];
    backend_rowblock_out out;
    out.n_rows = n_rows;
    out.k_cand = k_cand;
    out.sampled.resize(n_rows);
    out.probs.resize((size_t) n_rows * k_cand);
    out.logits.resize((size_t) n_rows * k_cand);
    out.candidates.resize((size_t) n_rows * k_cand);

    ggml_backend_tensor_get(data.sampled, out.sampled.data(), 0, out.sampled.size() * sizeof(llama_token));
    ggml_backend_tensor_get(data.probs,   out.probs.data(),   0, out.probs.size()   * sizeof(float));
    ggml_backend_tensor_get(data.logits,  out.logits.data(),  0, out.logits.size()  * sizeof(float));
    if (data.candidates != nullptr) {
        ggml_backend_tensor_get(data.candidates, out.candidates.data(), 0, out.candidates.size() * sizeof(llama_token));
    } else {
        assert(k_cand == n_vocab);
        for (int32_t r = 0; r < n_rows; ++r) {
            for (int32_t c = 0; c < k_cand; ++c) {
                out.candidates[(size_t) r * k_cand + c] = c;
            }
        }
    }

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return out;
}

// Compute the exact CPU sampler chain distribution and draw on a single logit row.
static llama_token run_cpu_chain_row(
        llama_sampler *                 chain,
        const float *                   row_logits,
        int32_t                         n_vocab,
        std::vector<llama_token_data> & out_cur) {
    out_cur.resize(n_vocab);
    for (int32_t t = 0; t < n_vocab; ++t) {
        out_cur[t] = llama_token_data{ t, row_logits[t], 0.0f };
    }
    llama_token_data_array cur_p = { out_cur.data(), out_cur.size(), -1, false };
    llama_sampler_apply(chain, &cur_p);
    assert(cur_p.selected >= 0 && (size_t) cur_p.selected < cur_p.size);
    const llama_token tok = cur_p.data[cur_p.selected].id;
    out_cur.resize(cur_p.size);
    return tok;
}

// Build a synthetic logit row over n_vocab where a small active set gets specified logits
// and the background stays deeply suppressed.
static void fill_sparse_logits(
        std::vector<float> &                  dst_row,
        const std::vector<llama_token> &      ids,
        const std::vector<float> &            vals,
        float                                 bg = -30.0f) {
    std::fill(dst_row.begin(), dst_row.end(), bg);
    assert(ids.size() == vals.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        dst_row[ids[i]] = vals[i];
    }
}

static void test_backend_multirow_prob_parity(ggml_backend_t backend) {
    printf("[1/4] Testing backend multi-row (n_rows=2..4) probability & mask parity vs CPU chain...\n");

    const int32_t n_vocab = 2048;
    struct cfg_t {
        const char * name;
        int32_t top_k;
        float   top_p;
        float   temp;
        int32_t n_rows;
    };
    const cfg_t cfgs[] = {
        { "nano_default_n2",   20, 0.95f, 1.0f, 2 },
        { "nano_default_n3",   20, 0.95f, 1.0f, 3 },
        { "nano_default_n4",   20, 0.95f, 1.0f, 4 },
        { "temp_0.7_n3",       20, 0.95f, 0.7f, 3 },
        { "temp_1.3_n3",       20, 0.95f, 1.3f, 3 },
        { "fullvocab_n2",       0, 1.00f, 1.0f, 2 },
    };

    for (const auto & cfg : cfgs) {
        std::vector<float> logits_2d((size_t) n_vocab * cfg.n_rows, -30.0f);
        std::mt19937 gen(4242u + (uint32_t) cfg.n_rows * 13u + (uint32_t) (cfg.temp * 100.0f));

        for (int32_t r = 0; r < cfg.n_rows; ++r) {
            std::vector<float> row(n_vocab, -30.0f);
            if (r == 0) {
                // Skewed Zipf-like distribution (top_p=0.95 keeps ~5-8 tokens out of 20)
                std::vector<llama_token> ids(24);
                std::vector<float> vals(24);
                for (int k = 0; k < 24; ++k) {
                    ids[k] = 17 + k * 71;
                    vals[k] = 4.2f - 0.55f * k;
                }
                fill_sparse_logits(row, ids, vals);
            } else if (r == 1) {
                // Peaked single-survivor under top_p=0.95 (1 token > 0.98, 19 trailing zero-prob masked entries)
                std::vector<llama_token> ids(24);
                std::vector<float> vals(24);
                for (int k = 0; k < 24; ++k) {
                    ids[k] = 1000 + k * 31;
                    vals[k] = (k == 0) ? 10.0f : (3.0f - 0.1f * k);
                }
                fill_sparse_logits(row, ids, vals);
            } else if (r == 2) {
                // Nearly flat over 20 tokens (top_p=0.95 keeps 19 of 20)
                std::vector<llama_token> ids(24);
                std::vector<float> vals(24);
                for (int k = 0; k < 24; ++k) {
                    ids[k] = 5 + k * 53;
                    vals[k] = 2.0f - 0.015f * k;
                }
                fill_sparse_logits(row, ids, vals);
            } else {
                // Random logits across the full vocab
                std::uniform_real_distribution<float> ud(-3.0f, 3.0f);
                for (int32_t t = 0; t < n_vocab; ++t) {
                    row[t] = ud(gen);
                }
            }
            std::memcpy(logits_2d.data() + (size_t) r * n_vocab, row.data(), (size_t) n_vocab * sizeof(float));
        }

        llama_sampler * chain_be  = make_chain(cfg.top_k, cfg.top_p, cfg.temp, 12345u);
        llama_sampler * chain_cpu = make_chain(cfg.top_k, cfg.top_p, cfg.temp, 12345u);

        assert(chain_be->iface->backend_init(chain_be, ggml_backend_get_default_buffer_type(backend), (uint32_t) cfg.n_rows));
        assert(llama_sampler_backend_supports_rows(chain_be));

        const auto be = run_backend_rowblock(backend, chain_be, logits_2d, n_vocab, cfg.n_rows);

        double max_abs_diff = 0.0;
        for (int32_t r = 0; r < cfg.n_rows; ++r) {
            std::vector<llama_token_data> cpu_cur;
            (void) run_cpu_chain_row(chain_cpu, logits_2d.data() + (size_t) r * n_vocab, n_vocab, cpu_cur);

            std::unordered_map<llama_token, double> p_cpu;
            for (const auto & c : cpu_cur) {
                p_cpu[c.id] = c.p;
            }

            std::unordered_map<llama_token, double> p_be;
            double sum_be = 0.0;
            bool found_sampled = false;
            double sampled_p = 0.0;
            for (int32_t c = 0; c < be.k_cand; ++c) {
                const size_t off = (size_t) r * be.k_cand + c;
                const llama_token tid = be.candidates[off];
                const float pr = be.probs[off];
                const float lg = be.logits[off];
                assert(std::isfinite(pr) && pr >= 0.0f);
                if (lg == -INFINITY) {
                    assert(pr == 0.0f);
                }
                p_be[tid] = pr;
                sum_be += pr;
                if (tid == be.sampled[r]) {
                    found_sampled = true;
                    sampled_p = pr;
                }
            }
            assert(std::fabs(sum_be - 1.0) < 1e-4);
            assert(found_sampled && sampled_p > 0.0);

            for (const auto & [tid, pc] : p_cpu) {
                const double pb = p_be.count(tid) ? p_be[tid] : 0.0;
                max_abs_diff = std::max(max_abs_diff, std::fabs(pc - pb));
            }
            for (const auto & [tid, pb] : p_be) {
                const double pc = p_cpu.count(tid) ? p_cpu[tid] : 0.0;
                max_abs_diff = std::max(max_abs_diff, std::fabs(pc - pb));
            }
        }

        printf("  %-18s k_cand=%-4d max|p_be - p_cpu|=%.3e  OK\n", cfg.name, be.k_cand, max_abs_diff);
        assert(max_abs_diff < 1e-5);

        llama_sampler_free(chain_be);
        llama_sampler_free(chain_cpu);
    }
}

// Helper: sample from a discrete distribution using a uniform [0, 1) draw.
static llama_token sample_discrete(const std::vector<llama_token_data> & dist, double u) {
    double acc = 0.0;
    llama_token last_pos = dist[0].id;
    for (const auto & c : dist) {
        if (c.p > 0.0f) {
            last_pos = c.id;
        }
        acc += c.p;
        if (acc > u) {
            return c.id;
        }
    }
    return last_pos;
}

// Build a synthetic exact-target + draft distribution via the REAL CPU and backend sampler chains.
struct scenario_pair {
    std::string                   name;
    std::vector<llama_token_data> p_cpu;   // trimmed CPU target distribution
    std::vector<llama_token_data> p_be;    // backend [K] target distribution (includes 0.0 masked entries)
    std::vector<llama_token_data> q_draft; // draft distribution
    double                        exact_sum_min = 0.0;
    double                        exact_id_match = 0.0;
};

static scenario_pair build_scenario(
        ggml_backend_t                   backend,
        const char *                     name,
        int32_t                          top_k,
        float                            top_p,
        float                            temp,
        const std::vector<llama_token> & active_ids,
        const std::vector<float> &       tgt_vals,
        const std::vector<llama_token> & draft_ids,
        const std::vector<float> &       draft_vals) {
    // Use compact index space [0..N_COMPACT) for the ggml graph, then remap IDs to full 262,144 vocab IDs
    // (including out-of-shortlist IDs >= 65536) so the test exercises real 262K token IDs at zero memory cost.
    const int32_t n_compact = 1024;
    std::unordered_map<llama_token, int32_t> id_to_slot;
    std::vector<llama_token> slot_to_id(n_compact, 0);
    int32_t next_slot = 0;
    auto reg_id = [&](llama_token real_id) -> int32_t {
        auto it = id_to_slot.find(real_id);
        if (it != id_to_slot.end()) {
            return it->second;
        }
        assert(next_slot < n_compact);
        const int32_t s = next_slot++;
        id_to_slot[real_id] = s;
        slot_to_id[s] = real_id;
        return s;
    };

    std::vector<float> tgt_logits_2d((size_t) n_compact * 2, -40.0f);
    for (size_t i = 0; i < active_ids.size(); ++i) {
        const int32_t s = reg_id(active_ids[i]);
        tgt_logits_2d[s] = tgt_vals[i];
        tgt_logits_2d[n_compact + s] = tgt_vals[i]; // duplicate row 1 to force multi-row block
    }

    std::vector<float> dft_logits(n_compact, -40.0f);
    for (size_t i = 0; i < draft_ids.size(); ++i) {
        const int32_t s = reg_id(draft_ids[i]);
        dft_logits[s] = draft_vals[i];
    }

    llama_sampler * chain_cpu = make_chain(top_k, top_p, temp, 777u);
    llama_sampler * chain_be  = make_chain(top_k, top_p, temp, 777u);
    llama_sampler * chain_dft = make_chain(top_k, top_p, temp, 888u);

    assert(chain_be->iface->backend_init(chain_be, ggml_backend_get_default_buffer_type(backend), 2));

    scenario_pair sc;
    sc.name = name;

    (void) run_cpu_chain_row(chain_cpu, tgt_logits_2d.data(), n_compact, sc.p_cpu);
    for (auto & c : sc.p_cpu) {
        c.id = slot_to_id[c.id];
    }

    const auto be = run_backend_rowblock(backend, chain_be, tgt_logits_2d, n_compact, 2);
    sc.p_be.resize(be.k_cand);
    for (int32_t k = 0; k < be.k_cand; ++k) {
        sc.p_be[k] = llama_token_data{ slot_to_id[be.candidates[k]], be.logits[k], be.probs[k] };
    }

    (void) run_cpu_chain_row(chain_dft, dft_logits.data(), n_compact, sc.q_draft);
    for (auto & c : sc.q_draft) {
        c.id = slot_to_id[c.id];
    }

    std::unordered_map<llama_token, double> pm, qm;
    for (const auto & c : sc.p_cpu)   { pm[c.id] = c.p; }
    for (const auto & c : sc.q_draft) { qm[c.id] = c.p; }
    for (const auto & [tid, pv] : pm) {
        const double qv = qm.count(tid) ? qm[tid] : 0.0;
        sc.exact_sum_min  += std::min(pv, qv);
        sc.exact_id_match += pv * qv;
    }

    llama_sampler_free(chain_cpu);
    llama_sampler_free(chain_be);
    llama_sampler_free(chain_dft);
    return sc;
}

static void test_exact_pq_200k_draws(ggml_backend_t backend) {
    printf("[2/4] Testing 200,000-draw acceptance rate & target distribution (TV < 0.005, chi-square) across 6 regimes...\n");

    const int32_t N_DRAWS = 200000;
    std::vector<scenario_pair> scenarios;

    // A0: Realistic Mistral 5 Nano token entropy (top-1 ~0.83 -> exact p/q ~78% vs buggy id-match ~71%, ~7 pp gap)
    {
        std::vector<llama_token> ids(24), dids(24);
        std::vector<float> tvals(24), dvals(24);
        for (int k = 0; k < 24; ++k) {
            ids[k]   = 256 + k * 6551;
            dids[k]  = ids[k];
            tvals[k] = (k == 0) ? 5.6f : (3.1f - 0.32f * k);
            dvals[k] = (k == 0) ? 5.1f : (3.3f - 0.30f * k);
        }
        scenarios.push_back(build_scenario(backend, "nano_real_7pp_gap", 20, 0.95f, 1.0f, ids, tvals, dids, dvals));
    }

    // A: Skewed Nano-like distribution (top_k=20, top_p=0.95, temp=1.0), 262K vocab IDs
    {
        std::vector<llama_token> ids(24), dids(24);
        std::vector<float> tvals(24), dvals(24);
        const float base_t[24] = {
            5.0f, 4.1f, 3.5f, 3.0f, 2.6f, 2.2f, 1.8f, 1.5f,
            1.2f, 0.9f, 0.6f, 0.3f, 0.0f, -0.3f, -0.6f, -0.9f,
            -1.2f, -1.5f, -1.8f, -2.1f, -2.5f, -3.0f, -3.5f, -4.0f
        };
        const float base_d[24] = {
            4.8f, 4.2f, 3.3f, 3.2f, 2.3f, 2.4f, 1.7f, 1.6f,
            1.1f, 0.8f, 0.7f, 0.4f, -0.1f, -0.2f, -0.7f, -0.8f,
            -1.1f, -1.6f, -1.9f, -2.0f, -2.4f, -2.9f, -3.4f, -3.9f
        };
        for (int k = 0; k < 24; ++k) {
            ids[k]   = 1000 + k * 9137;
            dids[k]  = ids[k];
            tvals[k] = base_t[k];
            dvals[k] = base_d[k];
        }
        scenarios.push_back(build_scenario(backend, "skewed_nano_262k", 20, 0.95f, 1.0f, ids, tvals, dids, dvals));
    }

    // B: Flat / high-entropy over top-20 (extreme gap between exact p/q and id-match)
    {
        std::vector<llama_token> ids(24), dids(24);
        std::vector<float> tvals(24), dvals(24);
        for (int k = 0; k < 24; ++k) {
            ids[k]   = 2000 + k * 4099;
            dids[k]  = ids[k];
            tvals[k] = 2.0f - 0.02f * k;
            dvals[k] = 2.0f - 0.02f * k + ((k % 2 == 0) ? 0.15f : -0.15f);
        }
        scenarios.push_back(build_scenario(backend, "flat_high_entropy", 20, 0.95f, 1.0f, ids, tvals, dids, dvals));
    }

    // C: Peaked single-survivor under top_p=0.95 (19 trailing zero-prob masked entries in GPU probs)
    {
        std::vector<llama_token> ids(24), dids(24);
        std::vector<float> tvals(24), dvals(24);
        for (int k = 0; k < 24; ++k) {
            ids[k]   = 500 + k * 331;
            dids[k]  = ids[k];
            tvals[k] = (k == 0) ? 9.5f : (3.0f - 0.12f * k);
            dvals[k] = (k == 0) ? 6.2f : (4.5f - 0.25f * k);
        }
        scenarios.push_back(build_scenario(backend, "peaked_1survivor", 20, 0.95f, 1.0f, ids, tvals, dids, dvals));
    }

    // D: Shortlist-constrained draft (LLAMA_NANO_DRAFT_SHORTLIST=65536 on d_vocab=262144):
    //    ~30% of target probability sits on token IDs >= 65536 where q(t) == 0.
    {
        std::vector<llama_token> tids(24);
        std::vector<float> tvals(24);
        std::vector<llama_token> dids;
        std::vector<float> dvals;
        for (int k = 0; k < 24; ++k) {
            // Every 3rd token is outside the 65536 shortlist (ID in [65536..262143])
            const bool oos = (k % 3 == 1);
            tids[k]  = oos ? (70000 + k * 7919) : (500 + k * 2111);
            tvals[k] = 4.6f - 0.35f * k;
            if (!oos) {
                dids.push_back(tids[k]);
                dvals.push_back(tvals[k] + ((k % 4 == 0) ? 0.2f : -0.1f));
            }
        }
        // Add extra in-shortlist distractor tokens in draft that target doesn't favor
        for (int k = 0; k < 4; ++k) {
            dids.push_back(50000 + k * 101);
            dvals.push_back(2.4f - 0.3f * k);
        }
        scenarios.push_back(build_scenario(backend, "shortlist_65536", 20, 0.95f, 1.0f, tids, tvals, dids, dvals));
    }

    // E: Non-unit temperature (temp=0.7, top_k=20, top_p=0.95)
    {
        std::vector<llama_token> ids(24), dids(24);
        std::vector<float> tvals(24), dvals(24);
        for (int k = 0; k < 24; ++k) {
            ids[k]   = 10 + k * 8191;
            dids[k]  = ids[k];
            tvals[k] = 3.6f - 0.25f * k;
            dvals[k] = 3.4f - 0.23f * k + ((k % 3 == 0) ? 0.25f : -0.15f);
        }
        scenarios.push_back(build_scenario(backend, "temp_0.7_skewed", 20, 0.95f, 0.7f, ids, tvals, dids, dvals));
    }

    for (size_t s = 0; s < scenarios.size(); ++s) {
        const auto & sc = scenarios[s];
        std::mt19937 rng_d(10000u + (uint32_t) s * 101u);
        std::mt19937 rng_x_cpu(20000u + (uint32_t) s * 101u);
        std::mt19937 rng_x_be (30000u + (uint32_t) s * 101u);
        std::mt19937 rng_pq_cpu(40000u + (uint32_t) s * 101u);
        std::mt19937 rng_pq_be (50000u + (uint32_t) s * 101u);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        llama_token_data_array p_cpu_arr = { const_cast<llama_token_data *>(sc.p_cpu.data()), sc.p_cpu.size(), 0, true };
        llama_token_data_array p_be_arr  = { const_cast<llama_token_data *>(sc.p_be.data()),  sc.p_be.size(),  0, false };

        common_sampler_pq_stats st_cpu{};
        common_sampler_pq_stats st_be{};
        common_sampler_mb_params mb{}; // exact (no mode-bias)
        const std::function<bool(llama_token)> no_stop;

        int64_t acc_cpu = 0;
        int64_t acc_be  = 0;
        int64_t acc_bug = 0; // old buggy LLAMA_MTP_GPU_VERIFY=1 id-match fallback
        std::unordered_map<llama_token, int64_t> hist_be;

        for (int32_t draw = 0; draw < N_DRAWS; ++draw) {
            const llama_token d     = sample_discrete(sc.q_draft, uni(rng_d));
            const llama_token x_cpu = sample_discrete(sc.p_cpu,   uni(rng_x_cpu));
            const llama_token x_be  = sample_discrete(sc.p_be,    uni(rng_x_be));

            const auto r_cpu = common_sampler_verify_pq(p_cpu_arr, sc.q_draft, d, x_cpu, rng_pq_cpu, false, st_cpu, nullptr, no_stop, mb);
            const auto r_be  = common_sampler_verify_pq(p_be_arr,  sc.q_draft, d, x_be,  rng_pq_be,  false, st_be,  nullptr, no_stop, mb);

            acc_cpu += r_cpu.accepted ? 1 : 0;
            acc_be  += r_be.accepted  ? 1 : 0;
            acc_bug += (x_be == d)    ? 1 : 0;

            hist_be[r_be.id]++;
        }

        const double rate_cpu = (double) acc_cpu / N_DRAWS;
        const double rate_be  = (double) acc_be  / N_DRAWS;
        const double rate_bug = (double) acc_bug / N_DRAWS;

        // Compute TV distance and Pearson chi-square against exact target p_cpu
        std::unordered_map<llama_token, double> p_exact;
        for (const auto & c : sc.p_cpu) {
            if (c.p > 0.0f) {
                p_exact[c.id] = c.p;
            }
        }
        double tv = 0.0;
        double chi2 = 0.0;
        int df = 0;
        for (const auto & [tid, pv] : p_exact) {
            const int64_t obs = hist_be.count(tid) ? hist_be[tid] : 0;
            const double emp  = (double) obs / N_DRAWS;
            const double expc = pv * N_DRAWS;
            tv += 0.5 * std::fabs(emp - pv);
            if (expc >= 5.0) {
                const double diff = (double) obs - expc;
                chi2 += (diff * diff) / expc;
                df++;
            }
        }
        // Any token emitted outside p_exact's support is an immediate error
        for (const auto & [tid, cnt] : hist_be) {
            assert(p_exact.count(tid) != 0 && cnt > 0);
        }
        df = std::max(1, df - 1);
        const double chi2_red = chi2 / df;

        printf("  %-18s exact=%.4f cpu=%.4f gpu_fix=%.4f old_bug=%.4f (gap=%+.2fpp) TV=%.5f chi2/df=%.2f  OK\n",
                sc.name.c_str(), sc.exact_sum_min, rate_cpu, rate_be, rate_bug,
                (rate_bug - rate_be) * 100.0, tv, chi2_red);

        assert(std::fabs(rate_be  - sc.exact_sum_min) < 0.004);
        assert(std::fabs(rate_cpu - sc.exact_sum_min) < 0.004);
        assert(std::fabs(rate_be  - rate_cpu)         < 0.004);
        assert(std::fabs(rate_bug - sc.exact_id_match) < 0.004);
        assert(tv < 0.005);
        assert(chi2_red < 3.0);
    }
}

static void test_multistep_chain_n1_to_3(ggml_backend_t backend) {
    printf("[3/4] Testing multi-step speculative chains (n_draft=1, 2, 3; n_rows=2, 3, 4; 200K rounds each)...\n");

    const int32_t n_compact = 512;
    const int32_t N_ROUNDS  = 200000;

    for (int32_t n_draft = 1; n_draft <= 3; ++n_draft) {
        const int32_t n_rows = n_draft + 1;

        // Build distinct per-step target and draft logit rows
        std::vector<float> tgt_logits_2d((size_t) n_compact * n_rows, -40.0f);
        std::vector<std::vector<float>> dft_logits(n_draft, std::vector<float>(n_compact, -40.0f));

        for (int32_t r = 0; r < n_rows; ++r) {
            for (int k = 0; k < 22; ++k) {
                const int32_t tid = 10 + (r * 7 + k * 19) % 480;
                const float tv = 4.5f - (0.30f + 0.06f * r) * k;
                tgt_logits_2d[(size_t) r * n_compact + tid] = tv;
                if (r < n_draft) {
                    const float dv = tv + (((k + r) % 2 == 0) ? 0.25f : -0.25f);
                    dft_logits[r][tid] = dv;
                }
            }
        }

        llama_sampler * chain_cpu = make_chain(20, 0.95f, 1.0f, 333u + n_draft);
        llama_sampler * chain_be  = make_chain(20, 0.95f, 1.0f, 333u + n_draft);
        assert(chain_be->iface->backend_init(chain_be, ggml_backend_get_default_buffer_type(backend), (uint32_t) n_rows));

        const auto be = run_backend_rowblock(backend, chain_be, tgt_logits_2d, n_compact, n_rows);

        std::vector<std::vector<llama_token_data>> p_cpu(n_rows), p_be(n_rows), q_dft(n_draft);
        std::vector<double> step_sum_min(n_draft, 0.0);
        for (int32_t r = 0; r < n_rows; ++r) {
            (void) run_cpu_chain_row(chain_cpu, tgt_logits_2d.data() + (size_t) r * n_compact, n_compact, p_cpu[r]);
            p_be[r].resize(be.k_cand);
            for (int32_t k = 0; k < be.k_cand; ++k) {
                const size_t off = (size_t) r * be.k_cand + k;
                p_be[r][k] = llama_token_data{ be.candidates[off], be.logits[off], be.probs[off] };
            }
            if (r < n_draft) {
                llama_sampler * cd = make_chain(20, 0.95f, 1.0f, 999u + r);
                (void) run_cpu_chain_row(cd, dft_logits[r].data(), n_compact, q_dft[r]);
                llama_sampler_free(cd);

                std::unordered_map<llama_token, double> qm;
                for (const auto & c : q_dft[r]) { qm[c.id] = c.p; }
                for (const auto & c : p_cpu[r]) {
                    if (qm.count(c.id)) {
                        step_sum_min[r] += std::min((double) c.p, qm[c.id]);
                    }
                }
            }
        }

        double expected_mean_len = 1.0;
        double prod = 1.0;
        for (int32_t j = 0; j < n_draft; ++j) {
            prod *= step_sum_min[j];
            expected_mean_len += prod;
        }

        std::mt19937 rng_d(70000u + n_draft);
        std::mt19937 rng_x_cpu(71000u + n_draft);
        std::mt19937 rng_x_be (72000u + n_draft);
        std::mt19937 rng_pq_cpu(73000u + n_draft);
        std::mt19937 rng_pq_be (74000u + n_draft);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        common_sampler_pq_stats st_cpu{}, st_be{};
        common_sampler_mb_params mb{};
        const std::function<bool(llama_token)> no_stop;

        int64_t tot_len_cpu = 0, tot_len_be = 0;
        std::vector<int64_t> step_reached_be(n_rows, 0);
        std::vector<std::unordered_map<llama_token, int64_t>> step_hist_be(n_rows);

        for (int32_t round = 0; round < N_ROUNDS; ++round) {
            llama_tokens draft(n_draft);
            for (int32_t j = 0; j < n_draft; ++j) {
                draft[j] = sample_discrete(q_dft[j], uni(rng_d));
            }

            // CPU verify chain
            {
                int32_t j = 0;
                for (; j < n_draft; ++j) {
                    const llama_token x = sample_discrete(p_cpu[j], uni(rng_x_cpu));
                    llama_token_data_array arr = { p_cpu[j].data(), p_cpu[j].size(), 0, true };
                    const auto res = common_sampler_verify_pq(arr, q_dft[j], draft[j], x, rng_pq_cpu, false, st_cpu, nullptr, no_stop, mb);
                    tot_len_cpu++;
                    if (!res.accepted) { break; }
                }
                if (j == n_draft) {
                    (void) sample_discrete(p_cpu[n_draft], uni(rng_x_cpu));
                    tot_len_cpu++;
                }
            }

            // Fixed backend-verify chain (using backend [K, n_rows] probs + sampled ids)
            {
                int32_t j = 0;
                for (; j < n_draft; ++j) {
                    const llama_token x = sample_discrete(p_be[j], uni(rng_x_be));
                    llama_token_data_array arr = { p_be[j].data(), p_be[j].size(), 0, false };
                    const auto res = common_sampler_verify_pq(arr, q_dft[j], draft[j], x, rng_pq_be, false, st_be, nullptr, no_stop, mb);
                    step_reached_be[j]++;
                    step_hist_be[j][res.id]++;
                    tot_len_be++;
                    if (!res.accepted) { break; }
                }
                if (j == n_draft) {
                    const llama_token bonus = sample_discrete(p_be[n_draft], uni(rng_x_be));
                    step_reached_be[n_draft]++;
                    step_hist_be[n_draft][bonus]++;
                    tot_len_be++;
                }
            }
        }

        const double mean_cpu = (double) tot_len_cpu / N_ROUNDS;
        const double mean_be  = (double) tot_len_be  / N_ROUNDS;
        double max_tv = 0.0;
        for (int32_t r = 0; r < n_rows; ++r) {
            double tv = 0.0;
            for (const auto & c : p_cpu[r]) {
                const double emp = step_reached_be[r] > 0 ? (double) step_hist_be[r][c.id] / step_reached_be[r] : 0.0;
                tv += 0.5 * std::fabs(emp - c.p);
            }
            max_tv = std::max(max_tv, tv);
        }

        printf("  n_draft=%d (n_rows=%d): expected_len=%.4f cpu=%.4f gpu_fix=%.4f max_step_TV=%.5f  OK\n",
                n_draft, n_rows, expected_mean_len, mean_cpu, mean_be, max_tv);

        assert(std::fabs(mean_be  - expected_mean_len) < 0.01);
        assert(std::fabs(mean_cpu - expected_mean_len) < 0.01);
        assert(std::fabs(mean_be  - mean_cpu)          < 0.01);
        assert(max_tv < 0.005);

        llama_sampler_free(chain_cpu);
        llama_sampler_free(chain_be);
    }
}

static void test_end_to_end_decode_pq(const std::string & model_path) {
    printf("[4/4] Testing end-to-end CPU llama_decode + common_sampler_get_backend_verify + sample_and_accept_n_pq (%s)...\n",
            model_path.c_str());

    ggml_backend_dev_t devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    assert(devs[0] != nullptr);

    auto mparams = llama_model_default_params();
    mparams.devices      = devs;
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    assert(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    auto cparams = llama_context_default_params();
    cparams.n_ctx                 = 256;
    cparams.n_batch               = 64;
    cparams.n_ubatch              = 64;
    cparams.n_outputs_max         = 16;
    cparams.n_outputs_max_per_seq = 8;
    cparams.n_seq_max             = 1;
    cparams.n_threads             = 4;
    cparams.n_threads_batch       = 4;
    cparams.offload_kqv           = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    assert(ctx != nullptr);

    // Prepare a 4-row decode batch (1 anchor + 3 draft tokens)
    const int32_t n_draft = 3;
    const int32_t n_rows  = n_draft + 1;
    llama_batch batch = llama_batch_init(n_rows, 0, 1);
    batch.n_tokens = n_rows;
    const llama_token bos = llama_vocab_bos(vocab) >= 0 ? llama_vocab_bos(vocab) : 1;
    for (int32_t r = 0; r < n_rows; ++r) {
        batch.token[r]     = (bos + r * 7) % n_vocab;
        batch.pos[r]       = r;
        batch.n_seq_id[r]  = 1;
        batch.seq_id[r][0] = 0;
        batch.logits[r]    = true;
    }

    // First decode without backend sampler to read ground-truth CPU probabilities p_j for each row
    assert(llama_set_sampler(ctx, 0, nullptr));
    assert(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);

    common_params_sampling sparams;
    sparams.top_k = 20;
    sparams.top_p = 0.95f;
    sparams.min_p = 0.0f;
    sparams.temp  = 1.0f;
    sparams.seed  = 2026u;
    sparams.spec_lossy = false;

    // Extract target distributions per row and craft correlated draft distributions q_j
    std::vector<std::vector<llama_token_data>> p_ref(n_rows);
    std::vector<std::vector<llama_token_data>> draft_q(n_draft);
    {
        llama_sampler * ref_chain = make_chain(sparams.top_k, sparams.top_p, sparams.temp, sparams.seed);
        for (int32_t r = 0; r < n_rows; ++r) {
            const float * row_logits = llama_get_logits_ith(ctx, r);
            assert(row_logits != nullptr);
            (void) run_cpu_chain_row(ref_chain, row_logits, n_vocab, p_ref[r]);
            if (r < n_draft) {
                // Slightly perturb target probs to construct a realistic draft q with mass over top-k
                draft_q[r] = p_ref[r];
                double sum = 0.0;
                for (size_t k = 0; k < draft_q[r].size(); ++k) {
                    const double factor = (k % 2 == 0) ? 0.85 : 1.15;
                    draft_q[r][k].p = (float) (draft_q[r][k].p * factor + 0.01);
                    sum += draft_q[r][k].p;
                }
                for (auto & c : draft_q[r]) {
                    c.p = (float) (c.p / sum);
                }
            }
        }
        llama_sampler_free(ref_chain);
    }

    // Attach backend verify chain (exact same path as LLAMA_MTP_GPU_VERIFY=1 in server-context.cpp)
    common_sampler * smpl_be = common_sampler_init(model, sparams);
    assert(common_sampler_supports_backend_verify(sparams));
    llama_sampler * verify_chain = common_sampler_get_backend_verify(smpl_be);
    assert(verify_chain != nullptr);
    assert(llama_set_sampler(ctx, 0, verify_chain));
    assert(common_sampler_backend_verify_ready(smpl_be));

    const std::vector<int> idxs = { 0, 1, 2, 3 };
    std::mt19937 rng_d(90909u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    const int32_t E2E_ROUNDS = 40;
    int64_t total_accepted_drafts = 0;
    int64_t total_checked_drafts  = 0;

    for (int32_t round = 0; round < E2E_ROUNDS; ++round) {
        llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
        assert(llama_decode(ctx, batch) == 0);
        llama_synchronize(ctx);

        // Verify ALL n_rows exported sampled ids + probs + logits + candidates matching p_ref[r]
        for (int32_t r = 0; r < n_rows; ++r) {
            const llama_token tok = llama_get_sampled_token_ith(ctx, r);
            const float * pr      = llama_get_sampled_probs_ith(ctx, r);
            const float * lg      = llama_get_sampled_logits_ith(ctx, r);
            const llama_token * ids = llama_get_sampled_candidates_ith(ctx, r);
            const uint32_t cnt    = llama_get_sampled_probs_count_ith(ctx, r);
            assert(tok != LLAMA_TOKEN_NULL && tok >= 0 && tok < n_vocab);
            assert(pr != nullptr && lg != nullptr && ids != nullptr);
            assert(cnt == (uint32_t) sparams.top_k);
            double sum = 0.0;
            std::unordered_map<llama_token, double> p_be_map;
            for (uint32_t k = 0; k < cnt; ++k) {
                sum += pr[k];
                p_be_map[ids[k]] = pr[k];
            }
            assert(std::fabs(sum - 1.0) < 1e-4);
            if (round == 0) {
                for (const auto & c : p_ref[r]) {
                    const double pb = p_be_map.count(c.id) ? p_be_map[c.id] : 0.0;
                    assert(std::fabs(pb - c.p) < 1e-5);
                }
            }
        }

        llama_tokens draft(n_draft);
        for (int32_t j = 0; j < n_draft; ++j) {
            draft[j] = sample_discrete(draft_q[j], uni(rng_d));
        }

        const auto accepted = common_sampler_sample_and_accept_n_pq(smpl_be, ctx, idxs, draft, draft_q, false);
        assert(accepted.size() >= 1 && accepted.size() <= (size_t) n_rows);
        total_accepted_drafts += (int64_t) accepted.size() - 1;
        total_checked_drafts  += std::min<int64_t>((int64_t) n_draft, (int64_t) accepted.size());
    }

    const auto & st = common_sampler_get_pq_stats(smpl_be);
    printf("  e2e backend_verify pq_stats: n_pos=%zu n_match=%zu n_extra=%zu n_rej=%zu sum_min/n_pos=%.4f emp_acc=%.4f  OK\n",
            st.n_pos, st.n_match, st.n_extra, st.n_rej,
            st.n_pos > 0 ? st.sum_min / (double) st.n_pos : 0.0,
            total_checked_drafts > 0 ? (double) total_accepted_drafts / (double) total_checked_drafts : 0.0);

    // Before our fix, st.n_pos was 0 (silent fallback to id-match) and st.n_extra was 0!
    assert(st.n_pos > 0);
    assert(st.n_extra > 0);
    assert(st.sum_min > 0.0);

    // Also verify mode-biased (--spec-mb-mtp, spec_lossy=true) works with backend verify
    // (sampled_backend_has_probs supplies CPU target probabilities for verify_pq + mode-bias rescue).
    {
        assert(llama_set_sampler(ctx, 0, nullptr));
        common_params_sampling mb_params = sparams;
        mb_params.spec_lossy    = true;
        mb_params.spec_mb_kappa = 3.0f;
        assert(common_sampler_supports_backend_verify(mb_params));
        common_sampler * smpl_mb = common_sampler_init(model, mb_params);
        llama_sampler * mb_chain = common_sampler_get_backend_verify(smpl_mb);
        assert(mb_chain != nullptr);
        assert(llama_set_sampler(ctx, 0, mb_chain));
        assert(common_sampler_backend_verify_ready(smpl_mb));

        for (int32_t round = 0; round < 20; ++round) {
            llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
            assert(llama_decode(ctx, batch) == 0);
            llama_synchronize(ctx);

            llama_tokens draft(n_draft);
            for (int32_t j = 0; j < n_draft; ++j) {
                draft[j] = sample_discrete(draft_q[j], uni(rng_d));
            }
            const auto accepted = common_sampler_sample_and_accept_n_pq(smpl_mb, ctx, idxs, draft, draft_q, false);
            assert(accepted.size() >= 1 && accepted.size() <= (size_t) n_rows);
        }
        const auto & st_mb = common_sampler_get_pq_stats(smpl_mb);
        printf("  e2e backend_verify spec_lossy=true pq_stats: n_pos=%zu n_match=%zu n_extra=%zu n_lossy=%zu n_mb_weighted=%zu  OK\n",
                st_mb.n_pos, st_mb.n_match, st_mb.n_extra, st_mb.n_lossy, st_mb.n_mb_weighted);
        assert(st_mb.n_pos > 0);
        assert(st_mb.n_mb_weighted == st_mb.n_pos);
        assert(llama_set_sampler(ctx, 0, nullptr));
        common_sampler_free(smpl_mb);
    }

    // Also verify greedy backend verify stays compact (no probs/logits exported for argmax chains)
    assert(llama_set_sampler(ctx, 0, nullptr));
    common_params_sampling gparams;
    gparams.temp  = 0.0f;
    gparams.top_k = 0;
    gparams.top_p = 1.0f;
    gparams.min_p = 0.0f;
    common_sampler * smpl_greedy = common_sampler_init(model, gparams);
    llama_sampler * greedy_chain = common_sampler_get_greedy_backend(smpl_greedy, model);
    assert(greedy_chain != nullptr);
    assert(llama_set_sampler(ctx, 0, greedy_chain));
    llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
    assert(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);
    for (int32_t r = 0; r < n_rows; ++r) {
        assert(llama_get_sampled_token_ith(ctx, r) != LLAMA_TOKEN_NULL);
        assert(llama_get_sampled_probs_ith(ctx, r) == nullptr);
        assert(llama_get_sampled_logits_ith(ctx, r) == nullptr);
    }
    printf("  e2e greedy backend_verify stays compact (probs=null, logits=null)  OK\n");

    assert(llama_set_sampler(ctx, 0, nullptr));
    common_sampler_free(smpl_greedy);
    common_sampler_free(smpl_be);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}

int main(int argc, char ** argv) {
    std::string model_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        }
    }

    llama_backend_init();

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    assert(cpu_backend != nullptr);

    test_backend_multirow_prob_parity(cpu_backend);
    test_exact_pq_200k_draws(cpu_backend);
    test_multistep_chain_n1_to_3(cpu_backend);

    if (!model_path.empty()) {
        test_end_to_end_decode_pq(model_path);
    } else {
        printf("[4/4] End-to-end model decode test skipped (pass --model <path.gguf> to enable).\n");
    }

    ggml_backend_free(cpu_backend);
    llama_backend_free();

    printf("ALL test-mtp-gpu-verify-pq CHECKS PASSED!\n");
    return 0;
}
