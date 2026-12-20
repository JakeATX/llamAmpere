#include "sampling.h"
#include "spec-tree1seq.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <unordered_map>
#include <vector>

static std::vector<llama_token_data> softmax_dist(
        const std::vector<llama_token> & ids,
        const std::vector<float> & logits,
        float top_p = 0.95f) {
    assert(ids.size() == logits.size() && !ids.empty());
    std::vector<llama_token_data> v(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        v[i] = { ids[i], logits[i], 0.0f };
    }
    std::sort(v.begin(), v.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });
    const float max_l = v[0].logit;
    double sum = 0.0;
    for (auto & c : v) {
        c.p = std::exp(c.logit - max_l);
        sum += c.p;
    }
    for (auto & c : v) {
        c.p = (float) (c.p / sum);
    }
    // Apply top_p truncation and renormalize
    double cum = 0.0;
    size_t keep = v.size();
    for (size_t i = 0; i < v.size(); ++i) {
        cum += v[i].p;
        if (cum >= top_p) {
            keep = i + 1;
            break;
        }
    }
    v.resize(keep);
    sum = 0.0;
    for (const auto & c : v) { sum += c.p; }
    for (auto & c : v) { c.p = (float) (c.p / sum); }
    return v;
}

static llama_token draw_from(const std::vector<llama_token_data> & dist, double u) {
    double acc = 0.0;
    llama_token last = dist[0].id;
    for (const auto & c : dist) {
        if (c.p > 0.0f) { last = c.id; }
        acc += c.p;
        if (acc > u) { return c.id; }
    }
    return last;
}

static void test_hybrid_tree_gating_topologies() {
    std::mt19937 rng(20261220u);
    const llama_token anchor = 100;
    const llama_token tok_a  = 200;
    const llama_token tok_a2 = 300;
    const llama_token tok_b  = 400;
    const llama_token tok_c  = 500;

    // 1. High confidence: q0(A) = 0.80 >= 0.70 -> 0 leaves (plain 3-row M2 [r, A, A2])
    {
        std::vector<std::vector<llama_token_data>> dq = {
            { { tok_a, 0.0f, 0.80f }, { tok_b, 0.0f, 0.15f }, { tok_c, 0.0f, 0.05f } },
            { { tok_a2, 0.0f, 0.90f }, { tok_c, 0.0f, 0.10f } },
        };
        auto plan = common_nano_hybrid_tree_build(anchor, { tok_a, tok_a2 }, dq, 8, rng);
        assert(plan.n_leaves == 0);
        assert(plan.tree.size() == 0);
    }

    // 2. Medium confidence: q0(A) = 0.55 in [0.45, 0.70) -> 4-row [r, A, A2, B], parent = [-1, 0, 1, 0]
    {
        std::vector<std::vector<llama_token_data>> dq = {
            { { tok_a, 0.0f, 0.55f }, { tok_b, 0.0f, 0.35f }, { tok_c, 0.0f, 0.10f } },
            { { tok_a2, 0.0f, 0.80f }, { tok_c, 0.0f, 0.20f } },
        };
        auto plan = common_nano_hybrid_tree_build(anchor, { tok_a, tok_a2 }, dq, 8, rng);
        assert(plan.n_leaves == 1);
        assert(plan.tree.size() == 4);
        assert(plan.tree.parent == std::vector<int32_t>({ -1, 0, 1, 0 }));
        assert(plan.depth_leaves[0].size() == 1);
        assert(plan.depth_leaves[0][0].col == 3);
        assert(plan.depth_leaves[0][0].tok != tok_a);
    }

    // 3. Low confidence (depth-2 draft skipped -> chain = {A}): q0(A) = 0.35 < 0.45 -> 3-row [r, A, B], parent = [-1, 0, 0]
    {
        std::vector<std::vector<llama_token_data>> dq = {
            { { tok_a, 0.0f, 0.35f }, { tok_b, 0.0f, 0.40f }, { tok_c, 0.0f, 0.25f } },
        };
        auto plan = common_nano_hybrid_tree_build(anchor, { tok_a }, dq, 8, rng);
        assert(plan.n_leaves == 1);
        assert(plan.tree.size() == 3);
        assert(plan.tree.parent == std::vector<int32_t>({ -1, 0, 0 }));
        assert(plan.depth_leaves[0].size() == 1);
        assert(plan.depth_leaves[0][0].col == 2);
        assert(plan.depth_leaves[0][0].tok != tok_a);
    }

    std::printf("[PASS] test_hybrid_tree_gating_topologies (HI>=0.70 M2, 0.45..0.70 4-row, <0.45 3-row)\n");
}

static void test_verify_pq_multi_2child_exact() {
    const int32_t N_DRAWS = 200000;

    struct regime {
        const char * name;
        std::vector<llama_token_data> p;
        std::vector<llama_token_data> q;
    };

    std::vector<regime> regimes;

    // Regime 1: Skewed top_k=20, top_p=0.95, temp=1.0 on 262K vocab IDs
    {
        std::vector<llama_token> ids(20);
        std::vector<float> tl(20), dl(20);
        for (int k = 0; k < 20; ++k) {
            ids[k] = 512 + k * 9137;
            tl[k]  = (k == 0) ? 4.4f : (3.9f - 0.35f * k);
            dl[k]  = (k == 0) ? 4.9f : (3.5f - 0.33f * k + ((k == 1) ? 0.4f : 0.0f));
        }
        regimes.push_back({ "skewed_262k", softmax_dist(ids, tl, 0.95f), softmax_dist(ids, dl, 0.95f) });
    }

    // Regime 2: Shortlist-constrained draft (IDs < 65536) with ~30% target mass on IDs >= 65536
    {
        std::vector<llama_token> tids(20), dids;
        std::vector<float> tl(20), dl;
        for (int k = 0; k < 20; ++k) {
            const bool oos = (k % 3 == 1);
            tids[k] = oos ? (70000 + k * 7919) : (500 + k * 2111);
            tl[k]   = 4.5f - 0.32f * k;
            if (!oos) {
                dids.push_back(tids[k]);
                const float shift = (k == 0) ? 0.9f : ((k == 2) ? -1.1f : -0.1f);
                dl.push_back(tl[k] + shift);
            }
        }
        regimes.push_back({ "shortlist_65536", softmax_dist(tids, tl, 0.95f), softmax_dist(dids, dl, 0.95f) });
    }

    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const auto & reg = regimes[ri];
        std::mt19937 rng_d(1000u + (uint32_t) ri * 17u);
        std::mt19937 rng_b(2000u + (uint32_t) ri * 17u);
        std::mt19937 rng_x(3000u + (uint32_t) ri * 17u);
        std::mt19937 rng_v(4000u + (uint32_t) ri * 17u);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        llama_token_data_array p_arr = { const_cast<llama_token_data *>(reg.p.data()), reg.p.size(), 0, true };
        common_sampler_pq_stats st{};
        common_sampler_mb_params mb{};
        const std::function<bool(llama_token)> no_stop;

        int64_t acc_c0 = 0, acc_c1 = 0;
        std::unordered_map<llama_token, int64_t> hist;

        for (int32_t draw = 0; draw < N_DRAWS; ++draw) {
            const llama_token c0 = draw_from(reg.q, uni(rng_d));
            // Draw c1 without replacement from reg.q \ {c0}
            double rem = 0.0;
            for (const auto & c : reg.q) {
                if (c.p > 0.0f && c.id != c0) { rem += c.p; }
            }
            llama_token cands[2] = { c0, LLAMA_TOKEN_NULL };
            size_t n_cands = 1;
            if (rem > 1e-9) {
                const double tgt = uni(rng_b) * rem;
                double run = 0.0;
                for (const auto & c : reg.q) {
                    if (c.p <= 0.0f || c.id == c0) { continue; }
                    cands[1] = c.id;
                    run += c.p;
                    if (run >= tgt) { break; }
                }
                n_cands = 2;
            }
            const llama_token x = draw_from(reg.p, uni(rng_x));
            const auto res = common_sampler_verify_pq_multi(p_arr, reg.q, cands, n_cands, x, rng_v, false, st, nullptr, no_stop, mb);
            if (res.accepted_idx == 0) { acc_c0++; }
            if (res.accepted_idx == 1) { acc_c1++; }
            hist[res.id]++;
        }

        std::unordered_map<llama_token, double> pm;
        for (const auto & c : reg.p) { pm[c.id] = c.p; }
        double tv = 0.0, chi2 = 0.0;
        int df = 0;
        for (const auto & [tid, pv] : pm) {
            const int64_t obs = hist.count(tid) ? hist[tid] : 0;
            const double emp  = (double) obs / N_DRAWS;
            const double expc = pv * N_DRAWS;
            tv += 0.5 * std::fabs(emp - pv);
            if (expc >= 5.0) {
                const double d = (double) obs - expc;
                chi2 += (d * d) / expc;
                df++;
            }
        }
        for (const auto & [tid, cnt] : hist) {
            assert(pm.count(tid) != 0 && cnt > 0);
        }
        df = std::max(1, df - 1);
        const double chi2_red = chi2 / df;
        const double r0 = (double) acc_c0 / N_DRAWS;
        const double r1 = (double) acc_c1 / N_DRAWS;
        std::printf("  [PASS] %-16s acc_c0=%.4f +acc_c1=+%.4f (tot=%.4f) TV=%.5f chi2/df=%.2f\n",
                reg.name, r0, r1, r0 + r1, tv, chi2_red);
        assert(r1 > 0.02);
        assert(tv < 0.005);
        assert(chi2_red < 3.0);
    }
}

int main() {
    test_hybrid_tree_gating_topologies();
    test_verify_pq_multi_2child_exact();
    std::printf("test-nano-hybrid-tree-pq: ALL PASS\n");
    return 0;
}
