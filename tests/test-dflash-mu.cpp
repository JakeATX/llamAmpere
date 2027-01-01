// Unit tests for DFlash-2 multi-user N>=5 fairness policy, hard fair-floor
// allocation, pre-draw budget allocator, XTREE_PAD exclusion, and 200K-trial
// Monte Carlo rejection-sampling exactness (including negative control catching
// draw-dependent worth leaks).
// GPU kernel tests (1-wave fill, split-half bit-identity, TOK=40/48 s8tc GEMM,
// compute-sanitizer) run via standalone bench_dfw.cu on sm_86.

#include "llama.h"
#include "sampling.h"
#include "spec-xtree.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

static void set_env_val(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) {
        unsetenv(k);
    } else {
        setenv(k, v, 1);
    }
#endif
}

namespace {

static double chi2_sf(double x, int df) {
    if (df <= 0 || x <= 0.0) {
        return 1.0;
    }
    const double k = df;
    const double z = (std::pow(x / k, 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / std::sqrt(2.0 / (9.0 * k));
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}

struct toy_model {
    int   V           = 8;
    int   K           = 5;
    float draft_noise = 0.9f;
    float sharp       = 1.25f;

    void law(llama_token last, int pos, std::vector<llama_token_data> & p) const {
        std::vector<float> l((size_t) V);
        uint64_t h = 0x9e3779b97f4a7c15ull ^ ((uint64_t) (uint32_t) last * 0xbf58476d1ce4e5b9ull) ^
                     ((uint64_t) pos * 0x94d049bb133111ebull);
        float mx = -INFINITY;
        for (int i = 0; i < V; ++i) {
            h ^= h >> 31;
            h *= 0xd6e8feb96cb4ab55ull;
            h ^= h >> 29;
            const double u = (double) (h >> 11) * (1.0 / 9007199254740992.0);
            l[i] = (float) (3.0 * std::pow(u, 2.5) * 1.6 - 0.8 + ((i + last) % 5 == 0 ? 0.9 : 0.0));
            mx = std::max(mx, l[i]);
        }
        double z = 0.0;
        for (int i = 0; i < V; ++i) {
            z += std::exp((double) (l[i] - mx));
        }
        p.resize((size_t) V);
        for (int i = 0; i < V; ++i) {
            p[i] = { i, l[i], (float) (std::exp((double) (l[i] - mx)) / z) };
        }
    }

    void lattice(llama_token last, int pos, int n_pos, std::mt19937 & rng,
            std::vector<float> & buf, size_t & stride) const {
        stride = (size_t) K + (size_t) K * K;
        buf.assign(stride * (size_t) (n_pos + 1), 0.0f);
        std::normal_distribution<float> nd(0.0f, draft_noise);
        std::vector<llama_token> prev_ids((size_t) K, last);
        for (int r = 1; r <= n_pos; ++r) {
            float * row = buf.data() + (size_t) r * stride;
            std::vector<llama_token> cands;
            std::vector<llama_token_data> p0;
            law(prev_ids[0], pos + r - 1, p0);
            std::sort(p0.begin(), p0.end(), [](const auto & a, const auto & b) { return a.p > b.p; });
            for (int c = 0; c < K && c < (int) p0.size(); ++c) {
                cands.push_back(p0[c].id);
            }
            for (int c = 0; c < K; ++c) {
                row[c] = (float) cands[c];
            }
            for (int pr = 0; pr < K; ++pr) {
                std::vector<llama_token_data> pp;
                law(prev_ids[pr], pos + r - 1, pp);
                for (int c = 0; c < K; ++c) {
                    const llama_token id = cands[c];
                    row[K + pr * K + c] = pp[(size_t) id].logit * sharp + nd(rng);
                }
            }
            prev_ids = cands;
        }
    }
};

static llama_token draw_from(const std::vector<llama_token_data> & p, std::mt19937 & rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double r = u(rng);
    double acc = 0.0;
    for (const auto & e : p) {
        acc += e.p;
        if (r < acc) {
            return e.id;
        }
    }
    return p.back().id;
}

static common_spec_xtree_growth_cursor make_planner_cursor(const std::vector<float> & worths, int32_t max_nodes) {
    const int32_t n = (int32_t) worths.size();
    std::vector<llama_token> draft;
    for (int32_t i = 1; i < n; ++i) {
        draft.push_back(100 + i);
    }
    auto c = common_spec_xtree_growth_cursor::from_suffix_linear(1, draft, max_nodes);
    c.worths = worths;
    for (int32_t i = 0; i + 1 < n; ++i) {
        c.xt.drawn[i] = i + 1;
        c.xt.q[i] = { { 100 + i + 1, 0.0f, 0.6f }, { 200 + i + 1, 0.0f, 0.4f } };
        c.xt.ahat[i] = 0.55f;
        c.xt.drawn_cols[i] = { i + 1 };
        c.xt.drawn_q[i] = { c.xt.q[i] };
    }
    return c;
}

static void test_fairness_policy() {
    set_env_val("LLAMA_DEFAULTS", nullptr);
    set_env_val("LLAMA_SPEC_MU_FAIR", nullptr);
    CHECK(common_spec_mu_fair_on());

    // M cap: 64 for <=4, 40 for >=5.
    CHECK(common_spec_mu_choose_k_draft(0, 128, 64) == 0);
    for (int32_t n = 0; n <= 4; ++n) {
        CHECK(common_spec_mu_batch_max_m(n) == 64);
        CHECK(std::fabs(common_spec_mu_grow_tail_lambda(n) - 0.04f) < 1e-6f);
        if (n >= 1) {
            CHECK(common_spec_mu_choose_k_draft(n, 128, 64) == 16);
        }
    }
    CHECK(common_spec_mu_batch_max_m(5) == 40);
    CHECK(common_spec_mu_batch_max_m(8) == 40);
    CHECK(common_spec_mu_batch_max_m(16) == 40);

    // common_spec_xtree_mu_rows wiring check: 2..4 unchanged, 5..8 use M=40 cap.
    CHECK(common_spec_xtree_mu_rows(2) == 8);
    CHECK(common_spec_xtree_mu_rows(3) == 5);
    CHECK(common_spec_xtree_mu_rows(4) == 4);
    CHECK(common_spec_xtree_mu_rows(5) == 8);
    CHECK(common_spec_xtree_mu_rows(6) == 6);
    CHECK(common_spec_xtree_mu_rows(7) == 5);
    CHECK(common_spec_xtree_mu_rows(8) == 5);

    // Positive fairness slope for 5/6/7/8 streams.
    CHECK(std::fabs(common_spec_mu_grow_tail_lambda(5) - 0.01f) < 1e-6f);
    CHECK(std::fabs(common_spec_mu_grow_tail_lambda(6) - 0.02f) < 1e-6f);
    CHECK(std::fabs(common_spec_mu_grow_tail_lambda(7) - 0.03f) < 1e-6f);
    CHECK(std::fabs(common_spec_mu_grow_tail_lambda(8) - 0.04f) < 1e-6f);
    CHECK(std::fabs(common_spec_mu_grow_tail_lambda(9) - 0.04f) < 1e-6f);

    // Suffix cap: legacy 10/14/24 for <=4; min(M/n_spec + 3, 8) for >=5.
    CHECK(common_spec_mu_suffix_cap(1, 32) == 10);
    CHECK(common_spec_mu_suffix_cap(1, 48) == 14);
    CHECK(common_spec_mu_suffix_cap(4, 64) == 24);
    CHECK(common_spec_mu_suffix_cap(5, 40) == 8);
    CHECK(common_spec_mu_suffix_cap(8, 40) == 8);
    CHECK(common_spec_mu_suffix_cap(8, 32) == 7);
    CHECK(common_spec_mu_suffix_cap(9, 40) == 7);
    CHECK(common_spec_mu_suffix_cap(16, 40) == 5);
    CHECK(common_spec_mu_suffix_cap(32, 40) == 4);

    // Canonical pad buckets (always multiples of 8 when cap >= 16).
    CHECK(common_spec_mu_canonical_pad_m(1) == 16);
    CHECK(common_spec_mu_canonical_pad_m(17) == 24);
    CHECK(common_spec_mu_canonical_pad_m(33) == 40);
    CHECK(common_spec_mu_canonical_pad_m(41) == 48);
    CHECK(common_spec_mu_canonical_pad_m(57) == 64);
    CHECK(common_spec_mu_canonical_pad_m(65) == 80);
    CHECK(common_spec_mu_canonical_pad_m(97, 96) == 96);
    CHECK(common_spec_mu_canonical_pad_m(41, 43) == 40);

    // Hard fair floor: 5 suffix + 3 cold streams -> EVERY cold stream gets 5 (not [2,2,1])!
    {
        std::vector<llama_token> suf_draft(23, 77);
        std::vector<common_spec_xtree_growth_cursor> cursors;
        for (int i = 0; i < 5; ++i) {
            cursors.push_back(common_spec_xtree_growth_cursor::from_suffix_linear(99, suf_draft, 8));
        }
        for (int i = 0; i < 3; ++i) {
            cursors.push_back(make_planner_cursor({ 1.0f, 0.25f, 0.15f, 0.08f, 0.05f, 0.02f }, 8));
        }
        const int32_t used = common_spec_mu_grow_together(cursors, 40, common_spec_mu_grow_tail_lambda(8));
        CHECK(used == 40);
        for (int i = 0; i < 8; ++i) {
            CHECK(cursors[(size_t) i].used_count() == 5);
        }
    }

    // Hard fair floor: 7 suffix + 1 cold stream -> cold stream still gets 5 (not 1)!
    {
        std::vector<llama_token> suf_draft(23, 77);
        std::vector<common_spec_xtree_growth_cursor> cursors;
        for (int i = 0; i < 7; ++i) {
            cursors.push_back(common_spec_xtree_growth_cursor::from_suffix_linear(99, suf_draft, 8));
        }
        cursors.push_back(make_planner_cursor({ 1.0f, 0.20f, 0.10f, 0.05f, 0.03f, 0.02f }, 8));
        const int32_t used = common_spec_mu_grow_together(cursors, 40, common_spec_mu_grow_tail_lambda(8));
        CHECK(used == 40);
        CHECK(cursors[7].used_count() == 5);
    }

    // Pre-draw budget allocator matches 2-phase fair floor + surplus.
    {
        std::vector<std::vector<float>> pw(8);
        std::vector<int32_t> caps(8, 8);
        pw[0] = { 1.0f, 0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f, 0.80f };
        for (int i = 1; i < 8; ++i) {
            pw[i] = { 1.0f, 0.40f, 0.25f };
        }
        const auto budgets = common_spec_mu_allocate_budgets(pw, caps, 40, common_spec_mu_grow_tail_lambda(8));
        CHECK(budgets[0] == 8);
        for (int i = 1; i < 8; ++i) {
            CHECK(budgets[i] == 3);
        }
    }

    // XTREE_PAD rows must never steal growth budget.
    {
        auto base = make_planner_cursor({ 1.0f, 0.5f, 0.4f }, 8);
        base.xt.kind.push_back(XTREE_PAD);
        base.xt.tree.tok.push_back(999);
        base.xt.tree.parent.push_back(0);
        base.xt.tree.depth.push_back(1);
        base.xt.tree.anc.push_back(1ULL);
        base.xt.tree.path_k.push_back(1);
        base.xt.drawn.push_back(-1);
        base.xt.q.emplace_back();
        base.xt.drawn_cols.emplace_back();
        base.xt.drawn_q.emplace_back();
        base.xt.reach.push_back(0.0f);
        base.xt.ahat.push_back(0.0f);
        base.xt.west.push_back(0.0f);
        base.xt.crow.push_back(-1);
        base.xt.cids.emplace_back();
        base.xt.cscore.emplace_back();
        base.xt.pslot.push_back(-1);
        base.xt.sfx_tok.push_back(LLAMA_TOKEN_NULL);
        base.xt.sfx_len.push_back(0);

        auto cur = common_spec_xtree_growth_cursor::from_xtree(base.xt, {}, 8);
        CHECK(cur.cap() == 3);
        while (cur.take_next()) {}
        CHECK(cur.used_count() == 3);
        const auto fin = cur.finish();
        CHECK((int32_t) fin.size() == 3);
        CHECK(fin.n_pad == 0);
    }

    // Kill switch LLAMA_SPEC_MU_FAIR=0 and LLAMA_DEFAULTS=legacy.
    set_env_val("LLAMA_SPEC_MU_FAIR", "0");
    CHECK(!common_spec_mu_fair_on());
    CHECK(common_spec_mu_batch_max_m(8) == 64);
    CHECK(common_spec_mu_grow_tail_lambda(8) == 0.0f);
    CHECK(common_spec_mu_suffix_cap(8, 40) == 14);
    CHECK(common_spec_xtree_mu_rows(8) == 4);
    set_env_val("LLAMA_SPEC_MU_FAIR", nullptr);
    set_env_val("LLAMA_DEFAULTS", "legacy");
    CHECK(!common_spec_mu_fair_on());
    CHECK(common_spec_mu_batch_max_m(8) == 64);
    set_env_val("LLAMA_DEFAULTS", nullptr);
    CHECK(common_spec_mu_fair_on());

    printf("test-dflash-mu: fairness policy, hard floor, PAD exclusion, kill switches PASS\n");
}

static void test_monte_carlo_grow_together_exactness() {
    const toy_model tg;
    const llama_token start = 2;
    const int n_trials = 200000;

    // Exact target joint distribution of (t1, t2).
    std::map<std::vector<llama_token>, double> exact;
    std::vector<llama_token_data> p1, p2;
    tg.law(start, 0, p1);
    for (const auto & e1 : p1) {
        tg.law(e1.id, 1, p2);
        for (const auto & e2 : p2) {
            exact[{ e1.id, e2.id }] += (double) e1.p * (double) e2.p;
        }
    }

    auto run_mc = [&](const char * label, bool leak_reach_into_worths, int32_t max_drawn) {
        std::mt19937 rng_t(20261231u);
        std::mt19937 rng_d(20261231u ^ 0x5bd1e995u);
        std::mt19937 rng_l(20261231u ^ 0x1b873593u);
        common_sampler_pq_stats pqs;
        std::map<std::vector<llama_token>, long> counts;
        // For clean runs: 8 streams, budget=20 (fair_share=2, 4 surplus rows), competing suffix worth 0.25f
        // -> clean pre-draw 0.85^depth always grows stream 0 to 6 rows (truncated from 8, exercising off-chain reset).
        // For leaked-reach negative control: 4 streams (no Phase 1 floor), budget=5, suffix worth 0.50f
        // -> reach[1] (which depends on d0) directly toggles keeping/dropping drawn[0], biasing t1!
        const int32_t n_streams = leak_reach_into_worths ? 4 : 8;
        const int32_t budget    = leak_reach_into_worths ? 5 : 20;
        const float   suf_worth = leak_reach_into_worths ? 0.50f : 0.25f;
        long total_reset = 0;
        long min_rows0 = 999, max_rows0 = 0;

        for (int tr = 0; tr < n_trials; ++tr) {
            std::vector<llama_token> gen;
            llama_token last = start;
            int pos = 0;
            while ((int) gen.size() < 2) {
                std::vector<float> lat;
                size_t stride = 0;
                tg.lattice(last, pos, 5, rng_l, lat, stride);
                common_spec_xtree_lattice L{ lat.data(), stride, tg.K, 5 };
                common_spec_xtree_params prm;
                prm.temp = 1.0f;
                prm.max_depth = 5;
                prm.min_rows_override = 8;
                prm.max_rows_override = 8;
                prm.max_drawn_override = max_drawn;

                const common_spec_xtree full_xt = common_spec_xtree_build(L, last, prm, rng_d);
                std::vector<float> worths;
                if (leak_reach_into_worths) {
                    // Deliberate bug reproduction: pass draw-dependent xt.reach as worths!
                    worths = full_xt.reach;
                }
                std::vector<common_spec_xtree_growth_cursor> cursors;
                cursors.push_back(common_spec_xtree_growth_cursor::from_xtree(full_xt, worths, 8));
                std::vector<llama_token> suf(8, 77);
                for (int s = 1; s < n_streams; ++s) {
                    auto sc = common_spec_xtree_growth_cursor::from_suffix_linear(99, suf, 8);
                    for (size_t j = 1; j < sc.worths.size(); ++j) {
                        sc.worths[j] = suf_worth;
                    }
                    cursors.push_back(std::move(sc));
                }
                common_spec_mu_grow_together(cursors, budget, common_spec_mu_grow_tail_lambda(n_streams));
                common_spec_xtree xt = cursors[0].finish();
                const long r0 = (long) xt.size();
                min_rows0 = std::min(min_rows0, r0);
                max_rows0 = std::max(max_rows0, r0);
                CHECK(common_tree1seq_valid(xt.tree, xt.chain.size()));
                for (size_t col = 0; col < xt.size(); ++col) {
                    CHECK(xt.drawn[col] < (int32_t) xt.size());
                    if (xt.drawn[col] < 0 && full_xt.drawn[col] >= 0) {
                        total_reset++;
                    }
                }

                const auto w = common_spec_xtree_walk(xt,
                    [&](int32_t col, const std::vector<llama_token_data> * q, llama_token d) {
                        std::vector<llama_token_data> p;
                        tg.law(xt.tree.tok[col], pos + xt.tree.depth[col], p);
                        const llama_token x = draw_from(p, rng_t);
                        if (q == nullptr || q->empty() || d == LLAMA_TOKEN_NULL) {
                            return x;
                        }
                        llama_token_data_array pa = { p.data(), p.size(), -1, false };
                        if ((size_t) col < xt.drawn_cols.size() && xt.drawn_cols[col].size() >= 2 &&
                                xt.drawn_q[col].size() == xt.drawn_cols[col].size()) {
                            std::vector<llama_token> ds;
                            for (const int32_t dc : xt.drawn_cols[col]) {
                                ds.push_back(xt.tree.tok[dc]);
                            }
                            return common_sampler_verify_pq_multi(pa, xt.drawn_q[col], ds, x, rng_t, pqs).id;
                        }
                        return common_sampler_verify_pq(pa, *q, d, x, rng_t, false, pqs, nullptr, {}).id;
                    },
                    [&](llama_token) { return false; });

                for (llama_token y : w.tokens) {
                    if ((int) gen.size() < 2) {
                        gen.push_back(y);
                    }
                    last = y;
                    pos++;
                }
            }
            counts[gen]++;
        }

        double chi2 = 0.0;
        double tv = 0.0;
        int df = 0;
        double other_e = 0.0;
        long other_o = 0;
        for (const auto & [seqv, pr] : exact) {
            const double e = pr * n_trials;
            const long o = counts.count(seqv) ? counts[seqv] : 0;
            tv += std::fabs((double) o / n_trials - pr);
            if (e >= 5.0) {
                chi2 += (o - e) * (o - e) / e;
                df++;
            } else {
                other_e += e;
                other_o += o;
            }
        }
        if (other_e > 0.0) {
            chi2 += (other_o - other_e) * (other_o - other_e) / std::max(other_e, 1e-9);
            df++;
        }
        tv *= 0.5;
        df = std::max(1, df - 1);
        const double pval = chi2_sf(chi2, df);
        if (!leak_reach_into_worths) {
            printf("%-48s n=%d rows=[%ld,%ld] chi2=%.2f df=%d p=%.4f TV=%.5f reset=%ld\n",
                   label, n_trials, min_rows0, max_rows0, chi2, df, pval, tv, total_reset);
            CHECK(pval > 1e-4);
            CHECK(tv < 0.008);
            CHECK(total_reset > 0);
        } else {
            printf("%-48s n=%d rows=[%ld,%ld] chi2=%.1f df=%d p=%.2g TV=%.5f (neg ctrl)\n",
                   label, n_trials, min_rows0, max_rows0, chi2, df, pval, tv);
            CHECK(max_rows0 > min_rows0);
            CHECK(pval < 1e-6);
        }
    };

    run_mc("MC 8-stream grow_together (pre-draw, single)",   false, 0);
    run_mc("MC 8-stream grow_together (pre-draw, multi=4)",  false, 4);
    run_mc("MC negative control (leaked xt.reach worths)",   true,  0);

    // 6-XTREE-stream budget=40 varying-row check (r3 P1 regression test):
    // When all 6 streams are XTREE trees with depth-based fallback worths at M=40,
    // stream 0's row count varies across draws; unconditional off-chain/extra reset
    // in finish() keeps exact target law!
    {
        std::mt19937 rng_t(99991u);
        std::mt19937 rng_d(99991u ^ 0x5bd1e995u);
        std::mt19937 rng_l(99991u ^ 0x1b873593u);
        common_sampler_pq_stats pqs;
        std::map<std::vector<llama_token>, long> counts;
        long min_r0 = 999, max_r0 = 0, total_reset = 0;

        for (int tr = 0; tr < n_trials; ++tr) {
            std::vector<llama_token> gen;
            llama_token last = start;
            int pos = 0;
            while ((int) gen.size() < 2) {
                std::vector<float> lat;
                size_t stride = 0;
                tg.lattice(last, pos, 5, rng_l, lat, stride);
                common_spec_xtree_lattice L{ lat.data(), stride, tg.K, 5 };
                common_spec_xtree_params prm;
                prm.temp = 1.0f;
                prm.max_depth = 5;
                prm.min_rows_override = 8;
                prm.max_rows_override = 8;
                prm.max_drawn_override = 4;

                std::vector<common_spec_xtree_growth_cursor> cursors;
                for (int s = 0; s < 6; ++s) {
                    const common_spec_xtree fx = common_spec_xtree_build(L, last, prm, rng_d);
                    cursors.push_back(common_spec_xtree_growth_cursor::from_xtree(fx, {}, 8));
                }
                const common_spec_xtree full0 = cursors[0].xt;
                common_spec_mu_grow_together(cursors, 40, common_spec_mu_grow_tail_lambda(6));
                common_spec_xtree xt = cursors[0].finish();
                const long r0 = (long) xt.size();
                min_r0 = std::min(min_r0, r0);
                max_r0 = std::max(max_r0, r0);
                CHECK(common_tree1seq_valid(xt.tree, xt.chain.size()));
                for (size_t col = 0; col < xt.size(); ++col) {
                    CHECK(xt.drawn_cols[col].size() <= 1);
                    if (xt.drawn[col] >= 0) {
                        CHECK(col < xt.chain.size() && xt.drawn[col] == (int32_t) col + 1);
                    } else if (full0.drawn[col] >= 0) {
                        total_reset++;
                    }
                }
                const auto w = common_spec_xtree_walk(xt,
                    [&](int32_t col, const std::vector<llama_token_data> * q, llama_token d) {
                        std::vector<llama_token_data> p;
                        tg.law(xt.tree.tok[col], pos + xt.tree.depth[col], p);
                        const llama_token x = draw_from(p, rng_t);
                        if (q == nullptr || q->empty() || d == LLAMA_TOKEN_NULL) {
                            return x;
                        }
                        llama_token_data_array pa = { p.data(), p.size(), -1, false };
                        return common_sampler_verify_pq(pa, *q, d, x, rng_t, false, pqs, nullptr, {}).id;
                    },
                    [&](llama_token) { return false; });
                for (llama_token y : w.tokens) {
                    if ((int) gen.size() < 2) {
                        gen.push_back(y);
                    }
                    last = y;
                    pos++;
                }
            }
            counts[gen]++;
        }
        double chi2 = 0.0, tv = 0.0, other_e = 0.0;
        long other_o = 0;
        int df = 0;
        for (const auto & [seqv, pr] : exact) {
            const double e = pr * n_trials;
            const long o = counts.count(seqv) ? counts[seqv] : 0;
            tv += std::fabs((double) o / n_trials - pr);
            if (e >= 5.0) { chi2 += (o - e) * (o - e) / e; df++; }
            else { other_e += e; other_o += o; }
        }
        if (other_e > 0.0) { chi2 += (other_o - other_e) * (other_o - other_e) / std::max(other_e, 1e-9); df++; }
        tv *= 0.5;
        df = std::max(1, df - 1);
        const double pval = chi2_sf(chi2, df);
        printf("%-48s n=%d rows=[%ld,%ld] chi2=%.2f df=%d p=%.4f TV=%.5f reset=%ld\n",
               "MC 6-XTREE M=40 varying rows (multi=4, uncond)", n_trials, min_r0, max_r0, chi2, df, pval, tv, total_reset);
        CHECK(max_r0 > min_r0);
        CHECK(pval > 1e-4);
        CHECK(tv < 0.008);
    }
}

} // namespace

int main() {
    test_fairness_policy();
    test_monte_carlo_grow_together_exactness();
    printf("test-dflash-mu: ALL PASS\n");
    return 0;
}
