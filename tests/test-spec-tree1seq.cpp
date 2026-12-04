// TREE1SEQ (common/spec-tree1seq.h): column order, positions by depth, ancestor bits, compaction moves and the exact
// sample-and-walk acceptance (Monte-Carlo: the emitted text has the target's distribution for any drafter tree).

#include "spec-tree1seq.h"
#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

static const int V = 4; // toy vocabulary

// target distribution of the next token after a prefix (deterministic, every token has p > 0)
static std::vector<double> target_p(const std::vector<llama_token> & prefix) {
    uint64_t h = 1469598103934665603ull;
    for (const llama_token t : prefix) {
        h = (h ^ (uint64_t) (t + 1)) * 1099511628211ull;
    }
    std::vector<double> p(V);
    double s = 0.0;
    for (int i = 0; i < V; ++i) {
        uint64_t z = h + 0x9e3779b97f4a7c15ull * (uint64_t) (i + 1);
        z = (z ^ (z >> 31)) * 0xbf58476d1ce4e5b9ull;
        p[i] = 0.05 + (double) ((z >> 11) % 1000) / 1000.0;
        s += p[i];
    }
    for (auto & x : p) {
        x /= s;
    }
    return p;
}

static llama_token draw(const std::vector<double> & p, std::mt19937_64 & rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng), acc = 0.0;
    for (int i = 0; i < V; ++i) {
        acc += p[i];
        if (r < acc) {
            return i;
        }
    }
    return V - 1;
}

// tokens from the root (exclusive) to col (inclusive)
static std::vector<llama_token> node_prefix(const common_tree1seq & t, int32_t col) {
    std::vector<llama_token> r;
    for (int32_t c = col; c > 0; c = t.parent[c]) {
        r.insert(r.begin(), t.tok[c]);
    }
    return r;
}

static void test_layout() {
    // chain a b c, paths a x y (branch at depth 2), d e f (branch at the root), a b z (leaf sibling of c)
    const std::vector<llama_token> chain = { 10, 11, 12 };
    const std::vector<std::vector<llama_token>> paths = { { 10, 20, 21 }, { 30, 31, 32 }, { 10, 11, 22 } };
    const auto t = common_tree1seq_build(1, chain, paths, 16);
    CHECK(t.size() == 1 + 3 + 2 + 3 + 1);
    CHECK(common_tree1seq_valid(t, chain.size()));
    for (int i = 0; i <= 3; ++i) {
        CHECK(t.depth[i] == i); // the chain is columns 0..L
    }
    for (size_t c = 0; c < t.size(); ++c) {
        CHECK(node_prefix(t, (int32_t) c).size() == (size_t) t.depth[c]); // position = anchor + depth
    }
    // ancestors: the leaf of path 0 sees the anchor, a, x and itself only
    const auto pc = common_tree1seq_path_cols(t, paths[0]);
    CHECK(pc.size() == 4 && pc[1] == 1);
    uint64_t want = 0;
    for (const int32_t c : pc) {
        want |= uint64_t(1) << c;
    }
    CHECK(t.anc[pc[3]] == want);
    // a sibling never sees a sibling: c (col 3) and z (child of b) share depth 3
    const auto pz = common_tree1seq_path_cols(t, paths[2]);
    CHECK(pz.size() == 4 && t.depth[pz[3]] == 3 && !(t.anc[pz[3]] >> 3 & 1));

    // cap: 6 columns keep the chain (4) and only the path that adds 2 nodes (a x y would add 2: 4 + 2 = 6)
    const auto t6 = common_tree1seq_build(1, chain, paths, 6);
    CHECK(t6.size() == 6 && common_tree1seq_valid(t6, 3));
    CHECK(common_tree1seq_path_cols(t6, paths[0]).size() == 4);
    CHECK(common_tree1seq_path_cols(t6, paths[1]).size() == 1);
    // the chain is cut to max_cols - 1 tokens
    const auto t3 = common_tree1seq_build(1, chain, paths, 3);
    CHECK(t3.size() == 3 && common_tree1seq_valid(t3, 2));
    printf("layout: ok (%zu columns)\n", t.size());
}

static void test_compaction() {
    std::mt19937_64 rng(7);
    for (int it = 0; it < 2000; ++it) {
        std::vector<llama_token> chain;
        for (int i = 0; i < 6; ++i) chain.push_back((llama_token) (rng() % V));
        std::vector<std::vector<llama_token>> paths;
        for (int k = 0; k < 6; ++k) {
            std::vector<llama_token> p;
            for (int i = 0; i < 6; ++i) p.push_back((llama_token) (rng() % V));
            paths.push_back(p);
        }
        const auto t = common_tree1seq_build(0, chain, paths, 4 + (int32_t) (rng() % 30));
        CHECK(common_tree1seq_valid(t, std::min<size_t>(chain.size(), t.size() - 1)));
        // every root path of the tree: walk to a random leaf
        std::vector<int32_t> pc = { 0 };
        while (true) {
            std::vector<int32_t> kids;
            for (int32_t j = pc.back() + 1; j < (int32_t) t.size(); ++j) {
                if (t.parent[j] == pc.back()) kids.push_back(j);
            }
            if (kids.empty() || rng() % 5 == 0) break;
            pc.push_back(kids[rng() % kids.size()]);
        }
        std::vector<int32_t> buf(t.size());
        for (size_t c = 0; c < t.size(); ++c) buf[c] = 1000 + (int32_t) c;
        for (const auto & [src, dst] : common_tree1seq_compact_moves(t, pc)) {
            CHECK(src > dst);
            buf[dst] = buf[src];
        }
        for (size_t d = 0; d < pc.size(); ++d) {
            CHECK(buf[d] == 1000 + pc[d]);
        }
    }
    printf("compaction: ok\n");
}

// emitted text of D tokens: walk the tree (target draws at each node), then plain target draws
static void test_exact(bool tree_per_trial) {
    const int D = 3, N = 400000;
    std::mt19937_64 rng(tree_per_trial ? 11 : 13), rng_tree(99);
    auto make_tree = [&]() {
        std::vector<llama_token> chain;
        for (int i = 0; i < 4; ++i) chain.push_back((llama_token) (rng_tree() % V));
        std::vector<std::vector<llama_token>> paths;
        for (int k = 0; k < 5; ++k) {
            std::vector<llama_token> p;
            for (int i = 0; i < 4; ++i) p.push_back((llama_token) (rng_tree() % V));
            paths.push_back(p);
        }
        return common_tree1seq_build(0, chain, paths, 12);
    };
    common_tree1seq t = make_tree();
    std::map<std::vector<llama_token>, int> hist;
    double mean_len = 0.0;
    for (int n = 0; n < N; ++n) {
        if (tree_per_trial) t = make_tree(); // drafter-only randomness, independent of the target's draws
        auto sample = [&](int32_t col) { return draw(target_p(node_prefix(t, col)), rng); };
        const auto w = common_tree1seq_walk(t, 0, LLAMA_TOKEN_NULL, sample, nullptr);
        CHECK(w.tokens.size() == w.cols.size() + 1);
        for (size_t i = 0; i < w.cols.size(); ++i) {
            CHECK(t.tok[w.cols[i]] == w.tokens[i] && t.depth[w.cols[i]] == (int32_t) i + 1);
        }
        mean_len += (double) w.tokens.size();
        std::vector<llama_token> txt = w.tokens;
        while ((int) txt.size() < D) txt.push_back(draw(target_p(txt), rng));
        txt.resize(D);
        hist[txt]++;
    }
    double tv = 0.0, chi2 = 0.0;
    int cells = 0;
    std::vector<llama_token> s(D);
    for (int code = 0; code < V * V * V; ++code) {
        double p = 1.0;
        for (int i = 0, c = code; i < D; ++i, c /= V) s[i] = c % V;
        for (int i = 0; i < D; ++i) p *= target_p(std::vector<llama_token>(s.begin(), s.begin() + i))[s[i]];
        const double e = p * N, o = hist.count(s) ? hist[s] : 0;
        tv += std::fabs(o / N - p) / 2;
        chi2 += (o - e) * (o - e) / e;
        cells++;
    }
    // df = 63: mean 63, sd ~11.2; 120 is > 5 sd
    printf("exact (%s tree): TV %.4f chi2 %.1f (df %d) mean tokens/round %.3f\n", tree_per_trial ? "per-trial" : "fixed", tv, chi2, cells - 1,
            mean_len / N);
    CHECK(tv < 0.01 && chi2 < 120.0);
    CHECK(mean_len / N > 1.05); // the tree is actually walked
}

// Q4S-TREE: layout, without-replacement invariants, and 0-leaf fallback
static void test_q4s_tree_layout() {
    std::mt19937 rng(42);
    const std::vector<llama_token> chain = { 10, 11, 12 };
    const std::vector<std::vector<llama_token_data>> q_multi = {
        { { 10, 0.0f, 0.50f }, { 20, 0.0f, 0.30f }, { 21, 0.0f, 0.15f }, { 22, 0.0f, 0.05f } },
        { { 11, 0.0f, 0.45f }, { 30, 0.0f, 0.35f }, { 31, 0.0f, 0.20f } },
        { { 12, 0.0f, 0.80f }, { 40, 0.0f, 0.20f } },
    };

    // 0 leaves requested -> empty plan (plain-chain fallback)
    {
        const auto p0 = common_q4s_tree_build(1, chain, q_multi, 0, 16, rng);
        CHECK(p0.n_leaves == 0 && p0.tree.size() == 0);
    }

    // 1-token supports at depths 0 and 1 -> 0 leaves (plain-chain fallback)
    {
        const std::vector<std::vector<llama_token_data>> q_one = {
            { { 10, 0.0f, 1.0f } },
            { { 11, 0.0f, 1.0f } },
            { { 12, 0.0f, 0.5f }, { 40, 0.0f, 0.5f } },
        };
        const auto p1 = common_q4s_tree_build(1, chain, q_one, 3, 16, rng);
        CHECK(p1.n_leaves == 0 && p1.tree.size() == 0);
    }

    // 1, 2, 3 leaves: valid DFS pre-order, distinct siblings, exact parent/depth/col wiring
    for (int32_t nl = 1; nl <= 3; ++nl) {
        const auto plan = common_q4s_tree_build(1, chain, q_multi, nl, 16, rng);
        CHECK(plan.n_leaves == nl);
        CHECK(plan.tree.size() == (size_t) (1 + chain.size() + nl));
        CHECK(common_tree1seq_valid(plan.tree, chain.size()));
        int32_t counted = 0;
        for (size_t d = 0; d < plan.depth_leaves.size(); ++d) {
            std::vector<llama_token> seen = { chain[d] };
            for (const auto & lf : plan.depth_leaves[d]) {
                CHECK(lf.depth == (int32_t) d);
                CHECK(lf.col > (int32_t) chain.size() && lf.col < (int32_t) plan.tree.size());
                CHECK(plan.tree.parent[lf.col] == (int32_t) d);
                CHECK(plan.tree.depth[lf.col] == (int32_t) d + 1);
                CHECK(plan.tree.tok[lf.col] == lf.tok);
                CHECK(plan.tree.child((int32_t) d, lf.tok) == lf.col);
                for (const llama_token s : seen) {
                    CHECK(s != lf.tok);
                }
                seen.push_back(lf.tok);
                counted++;
            }
        }
        CHECK(counted == nl);
    }

    // max_cols cap: chain of 3 + anchor = 4 cols, so max_cols=5 fits 1 leaf and max_cols=4 fits 0
    {
        const auto p5 = common_q4s_tree_build(1, chain, q_multi, 3, 5, rng);
        CHECK(p5.n_leaves == 1 && p5.tree.size() == 5 && common_tree1seq_valid(p5.tree, 3));
        const auto p4 = common_q4s_tree_build(1, chain, q_multi, 3, 4, rng);
        CHECK(p4.n_leaves == 0 && p4.tree.size() == 0);
    }
    printf("q4s-tree layout: ok\n");
}

// Q4S-TREE: exactness proof check for multi-candidate without-replacement verification (disjoint support + multi-depth)
static void test_q4s_tree_exact_multicand() {
    // Part 1: single-step exactness with disjoint support (tokens 4, 5 have p == 0, q > 0)
    {
        const double p_true[6] = { 0.42, 0.28, 0.18, 0.12, 0.0, 0.0 };
        const double q_true[6] = { 0.20, 0.15, 0.25, 0.10, 0.18, 0.12 };
        std::vector<llama_token_data> p_vec;
        for (int t = 0; t < 4; ++t) {
            p_vec.push_back({ (llama_token) t, 0.0f, (float) p_true[t] });
        }
        llama_token_data_array p_arr = { p_vec.data(), p_vec.size(), 0, false };
        std::vector<llama_token_data> q_vec;
        for (int t = 0; t < 6; ++t) {
            q_vec.push_back({ (llama_token) t, 0.0f, (float) q_true[t] });
        }

        const double sum_min_single = std::min(p_true[0], q_true[0]) + std::min(p_true[1], q_true[1]) +
                                      std::min(p_true[2], q_true[2]) + std::min(p_true[3], q_true[3]);

        for (int32_t nl = 1; nl <= 3; ++nl) {
            std::mt19937 rng_dft(100 + nl);
            std::mt19937 rng_ver(200 + nl);
            std::mt19937 rng_tgt(300 + nl);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            common_sampler_pq_stats st;
            const int N = 200000;
            int counts[6] = {};
            int leaf_hits = 0;
            int total_hits = 0;

            for (int n = 0; n < N; ++n) {
                // draw chain token c_0 ~ q_true
                double r = u01(rng_dft), acc = 0.0;
                llama_token c0 = 5;
                for (int t = 0; t < 6; ++t) {
                    acc += q_true[t];
                    if (r < acc) { c0 = t; break; }
                }
                const auto plan = common_q4s_tree_build(0, { c0 }, { q_vec }, nl, 16, rng_dft);
                CHECK(plan.n_leaves == nl);
                llama_token cands[4];
                cands[0] = c0;
                size_t nc = 1;
                for (const auto & lf : plan.depth_leaves[0]) {
                    cands[nc++] = lf.tok;
                }
                // draw target x ~ p_true
                double rt = u01(rng_tgt), acct = 0.0;
                llama_token x = 3;
                for (int t = 0; t < 4; ++t) {
                    acct += p_true[t];
                    if (rt < acct) { x = t; break; }
                }
                const auto res = common_sampler_verify_pq_multi(p_arr, q_vec, cands, nc, x, rng_ver, false, st);
                CHECK(res.id >= 0 && res.id < 4); // never emits 0-prob tokens 4 or 5
                CHECK(!res.rescued);
                counts[res.id]++;
                if (res.accepted_idx >= 0) total_hits++;
                if (res.accepted_idx >= 1) leaf_hits++;
            }

            double tv = 0.0, chi2 = 0.0;
            for (int t = 0; t < 4; ++t) {
                const double e = p_true[t] * N;
                const double o = counts[t];
                tv += std::fabs(o / N - p_true[t]) / 2.0;
                chi2 += (o - e) * (o - e) / e;
            }
            const double hit_rate = (double) total_hits / N;
            printf("q4s-tree exact 1-step (leaves=%d, disjoint): TV %.5f chi2 %.2f (df 3) acc %.4f (chain %.4f) leaf_hits %d\n",
                    nl, tv, chi2, hit_rate, sum_min_single, leaf_hits);
            CHECK(tv < 0.008 && chi2 < 25.0);
            CHECK(leaf_hits > 0 && hit_rate > sum_min_single + 0.05);
        }
    }

    // Part 2: multi-depth (depths 0 & 1 + bonus) exactness against target_p over 3-token sequences
    {
        auto draft_q_for = [](const std::vector<llama_token> & prefix) -> std::vector<llama_token_data> {
            const auto p = target_p(prefix);
            // deliberate mismatch: shift weights cyclically and flatten slightly
            std::vector<double> q(V);
            double s = 0.0;
            for (int i = 0; i < V; ++i) {
                q[i] = 0.65 * p[i] + 0.35 * p[(i + 1) % V];
                s += q[i];
            }
            std::vector<llama_token_data> out(V);
            for (int i = 0; i < V; ++i) {
                out[i] = { (llama_token) i, 0.0f, (float) (q[i] / s) };
            }
            return out;
        };

        const int D = 3, N = 200000;
        std::mt19937 rng_dft(777), rng_ver(888);
        std::mt19937_64 rng_tgt(999);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::map<std::vector<llama_token>, int> hist;
        common_sampler_pq_stats st;
        double mean_toks = 0.0;
        int leaf_hits = 0;

        for (int n = 0; n < N; ++n) {
            // Draft chain of length 3 from q
            std::vector<llama_token> chain;
            std::vector<std::vector<llama_token_data>> dq;
            for (int d = 0; d < 3; ++d) {
                auto qd = draft_q_for(chain);
                double r = u01(rng_dft), acc = 0.0;
                llama_token pick = V - 1;
                for (const auto & c : qd) {
                    acc += c.p;
                    if (r < acc) { pick = c.id; break; }
                }
                chain.push_back(pick);
                dq.push_back(std::move(qd));
            }
            const auto plan = common_q4s_tree_build(0, chain, dq, 2, 16, rng_dft);
            CHECK(plan.n_leaves == 2 && common_tree1seq_valid(plan.tree, 3));

            std::vector<llama_token> emitted;
            int d = 0;
            for (; d < 3; ++d) {
                const auto pv = target_p(emitted);
                std::vector<llama_token_data> p_vec(V);
                for (int t = 0; t < V; ++t) p_vec[t] = { (llama_token) t, 0.0f, (float) pv[t] };
                llama_token_data_array p_arr = { p_vec.data(), p_vec.size(), 0, false };
                const llama_token x = draw(pv, rng_tgt);

                llama_token cands[4];
                cands[0] = chain[(size_t) d];
                size_t nc = 1;
                if ((size_t) d < plan.depth_leaves.size()) {
                    for (const auto & lf : plan.depth_leaves[(size_t) d]) {
                        cands[nc++] = lf.tok;
                    }
                }
                const auto res = common_sampler_verify_pq_multi(p_arr, dq[(size_t) d], cands, nc, x, rng_ver, false, st);
                emitted.push_back(res.id);
                if (res.accepted_idx < 0) {
                    break;
                }
                if (res.accepted_idx >= 1) {
                    leaf_hits++;
                    // sample bonus token from accepted leaf
                    emitted.push_back(draw(target_p(emitted), rng_tgt));
                    break;
                }
            }
            if (d == 3) {
                emitted.push_back(draw(target_p(emitted), rng_tgt));
            }
            mean_toks += (double) emitted.size();
            while ((int) emitted.size() < D) emitted.push_back(draw(target_p(emitted), rng_tgt));
            emitted.resize(D);
            hist[emitted]++;
        }

        double tv = 0.0, chi2 = 0.0;
        std::vector<llama_token> s(D);
        for (int code = 0; code < V * V * V; ++code) {
            double p = 1.0;
            for (int i = 0, c = code; i < D; ++i, c /= V) s[i] = c % V;
            for (int i = 0; i < D; ++i) p *= target_p(std::vector<llama_token>(s.begin(), s.begin() + i))[s[i]];
            const double e = p * N, o = hist.count(s) ? hist[s] : 0;
            tv += std::fabs(o / N - p) / 2.0;
            chi2 += (o - e) * (o - e) / e;
        }
        printf("q4s-tree exact 2-depth (leaves=2): TV %.4f chi2 %.1f (df 63) mean tok/round %.3f leaf_hits %d\n",
                tv, chi2, mean_toks / N, leaf_hits);
        CHECK(tv < 0.01 && chi2 < 120.0);
        CHECK(leaf_hits > 1000 && mean_toks / N > 2.0);
    }

    // Part 3: beat == true checks (n_cands == 1 matches verify_pq bit-for-bit; leaves are never rescued)
    {
        std::vector<llama_token_data> p_vec = { { 0, 0.0f, 0.40f }, { 1, 0.0f, 0.35f }, { 2, 0.0f, 0.25f } };
        llama_token_data_array p_arr = { p_vec.data(), p_vec.size(), 0, false };
        std::vector<llama_token_data> q_vec = { { 0, 0.0f, 0.70f }, { 1, 0.0f, 0.20f }, { 2, 0.0f, 0.10f } };
        std::mt19937 r1(555), r2(555);
        common_sampler_pq_stats s1, s2;
        for (int k = 0; k < 500; ++k) {
            const llama_token c0 = 0;
            const llama_token x  = (llama_token) (k % 3);
            const auto a = common_sampler_verify_pq(p_arr, q_vec, c0, x, r1, true, s1);
            const auto b = common_sampler_verify_pq_multi(p_arr, q_vec, &c0, 1, x, r2, true, s2);
            CHECK(a.id == b.id && a.accepted == (b.accepted_idx == 0) && a.rescued == b.rescued);
        }
        std::mt19937 r3(666);
        common_sampler_pq_stats s3;
        const llama_token cands[3] = { 0, 1, 2 };
        int n_rescued = 0;
        for (int k = 0; k < 5000; ++k) {
            const auto m = common_sampler_verify_pq_multi(p_arr, q_vec, cands, 3, (llama_token) (k % 3), r3, true, s3);
            if (m.rescued) {
                CHECK(m.accepted_idx == 0 && m.id == cands[0]); // leaves are NEVER rescued
                n_rescued++;
            }
        }
        printf("q4s-tree mode-bias chain-only check: ok (chain rescues=%d, leaf rescues=0)\n", n_rescued);
    }
}

int main() {
    test_layout();
    test_compaction();
    test_exact(false);
    test_exact(true);
    test_q4s_tree_layout();
    test_q4s_tree_exact_multicand();
    printf("test-spec-tree1seq: all ok\n");
    return 0;
}
