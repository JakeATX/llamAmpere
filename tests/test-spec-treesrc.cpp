// TREESRC (LLAMA_SPEC_TREE_DSPINE=1): the DSpine (DFlash2) lattice walk as a tree source (CPU, no model).
//  1. cand_out leaves the walk alone: tokens, q rows, planner confidences and the rng stream are the same with and
//     without it (greedy, p_min, sampled, planner), over random lattices.
//  2. the candidate rows: one per drafted token, k entries, probabilities sum to 1, the drafted token among them, equal
//     to the q row when sampling; common_spec_tree_build gets extra paths from them.
//  3. exactness end to end (randomized): random lattice per round -> walk with cand_out -> common_spec_tree_build ->
//     common_tree1seq_build -> exact sample-and-walk against a toy target; the joint law of the first 3 emitted tokens
//     must be the target's (chi-square), for a sampled and a greedy walk. Negative control: emitting the drafter's
//     chain unchecked must be caught by the same chi-square.
#include "spec-lattice.h"
#include "spec-tree.h"
#include "spec-tree1seq.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); n_fail++; } } while (0)

// a lattice of n_pos rows (row 0 unused), top_k distinct candidate ids per row out of n_vocab
static std::vector<float> make_lattice(int32_t n_pos, int32_t top_k, int32_t n_vocab, size_t stride, std::mt19937 & g, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> lat((size_t) (n_pos + 1) * stride, 0.0f);
    std::vector<int32_t> ids(n_vocab);
    for (int32_t i = 1; i <= n_pos; ++i) {
        float * row = lat.data() + (size_t) i * stride;
        for (int32_t v = 0; v < n_vocab; ++v) {
            ids[v] = v;
        }
        std::shuffle(ids.begin(), ids.end(), g);
        for (int32_t k = 0; k < top_k; ++k) {
            row[k] = (float) ids[k];
        }
        for (int32_t j = 0; j < top_k; ++j) {
            for (int32_t k = 0; k < top_k; ++k) {
                row[top_k + j * top_k + k] = i == 1 && j > 0 ? row[top_k + k] : nd(g);
            }
        }
    }
    return lat;
}

static bool same_rows(const std::vector<std::vector<llama_token_data>> & a, const std::vector<std::vector<llama_token_data>> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) {
            return false;
        }
        for (size_t k = 0; k < a[i].size(); ++k) {
            if (a[i][k].id != b[i][k].id || a[i][k].p != b[i][k].p || a[i][k].logit != b[i][k].logit) {
                return false;
            }
        }
    }
    return true;
}

static void test_identity_and_rows() {
    const int32_t top_k = 16;
    const size_t  stride = top_k + top_k * top_k + 8;
    const common_lattice_cost cost = common_lattice_cost::defaults();
    common_lattice_calib calib;
    int n_paths_total = 0, n_rounds = 0;
    for (uint32_t seed = 1; seed <= 200; ++seed) {
        std::mt19937 g(seed);
        const auto lat = make_lattice(15, top_k, 300, stride, g, seed % 2 ? 1.0f : 3.0f);
        for (int mode = 0; mode < 4; ++mode) {
            common_lattice_walk_params wp;
            wp.top_k  = top_k;
            wp.sample = mode == 2;
            wp.temp   = wp.sample ? 0.7f : 1.0f;
            wp.p_min  = mode == 1 ? 0.3f : 0.0f;
            if (mode == 3) {
                wp.cost  = &cost;
                wp.calib = &calib;
            }
            std::mt19937 r1(seed * 7 + 1), r2(seed * 7 + 1);
            std::vector<llama_token> a, b;
            std::vector<std::vector<llama_token_data>> qa, qb, cand;
            std::vector<float> ca, cb;
            common_lattice_walk(lat.data(), stride, 15, wp, wp.sample ? &r1 : nullptr, a, wp.sample ? &qa : nullptr, mode == 3 ? &ca : nullptr);
            common_lattice_walk(lat.data(), stride, 15, wp, wp.sample ? &r2 : nullptr, b, wp.sample ? &qb : nullptr, mode == 3 ? &cb : nullptr, &cand);
            CHECK(a == b, "seed %u mode %d: tokens differ with cand_out", seed, mode);
            CHECK(same_rows(qa, qb), "seed %u mode %d: q rows differ with cand_out", seed, mode);
            CHECK(ca == cb, "seed %u mode %d: planner conf differs with cand_out", seed, mode);
            if (wp.sample) {
                CHECK(r1() == r2(), "seed %u: rng streams diverged", seed);
                CHECK(same_rows(cand, qb), "seed %u: candidate rows != q rows when sampling", seed);
            }
            CHECK(cand.size() == b.size(), "seed %u mode %d: %zu candidate rows for %zu tokens", seed, mode, cand.size(), b.size());
            for (size_t i = 0; i < std::min(cand.size(), b.size()); ++i) {
                double s = 0.0;
                bool has = false;
                for (const auto & c : cand[i]) {
                    s += c.p;
                    has = has || c.id == b[i];
                }
                CHECK((int32_t) cand[i].size() == top_k && std::fabs(s - 1.0) < 1e-4 && has, "seed %u mode %d row %zu", seed, mode, i);
            }
            if (!b.empty()) {
                common_spec_tree_marg m;
                m.cand  = cand;
                m.chain = b;
                const auto paths = common_spec_tree_build(m, b.size(), 3, 2);
                for (const auto & p : paths) {
                    CHECK(p.size() == b.size() && p != b, "seed %u mode %d: bad extra path", seed, mode);
                }
                n_paths_total += (int) paths.size();
                n_rounds++;
            }
        }
    }
    printf("rows: %d rounds, %.2f extra paths per round\n", n_rounds, (double) n_paths_total / std::max(1, n_rounds));
    CHECK(n_paths_total > 2 * n_rounds, "the lattice candidates give extra paths");
}

static const int V = 4; // toy vocabulary (exactness)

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
    double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng), acc = 0.0;
    for (int i = 0; i < V; ++i) {
        acc += p[i];
        if (r < acc) {
            return i;
        }
    }
    return V - 1;
}

// tokens of the nodes from depth 1 to col (the anchor is not part of the toy prefix)
static std::vector<llama_token> node_prefix(const common_tree1seq & t, int32_t col) {
    std::vector<llama_token> p;
    for (int32_t c = col; c > 0; c = t.parent[c]) {
        p.insert(p.begin(), t.tok[c]);
    }
    return p;
}

// mode 0: sampled walk (temp 1), 1: greedy walk, 2: negative control (sampled walk, the chain emitted unchecked)
static void test_exact(int mode) {
    const int D = 3, N = 200000, top_k = 3, n_pos = 4;
    const size_t stride = top_k + top_k * top_k;
    std::mt19937 g_lat(17 + mode), g_walk(29 + mode);
    std::mt19937_64 rng(41 + mode);
    std::map<std::vector<llama_token>, int> hist;
    double mean_len = 0.0;
    int n_tree = 0;
    for (int n = 0; n < N; ++n) {
        // drafter side only: lattice, walk, candidates, tree
        const auto lat = make_lattice(n_pos, top_k, V, stride, g_lat, 1.5f);
        common_lattice_walk_params wp;
        wp.top_k  = top_k;
        wp.sample = mode != 1;
        std::vector<llama_token> chain;
        std::vector<std::vector<llama_token_data>> q;
        common_spec_tree_marg m;
        common_lattice_walk(lat.data(), stride, n_pos, wp, wp.sample ? &g_walk : nullptr, chain, wp.sample ? &q : nullptr, nullptr, &m.cand);
        m.chain = chain;
        std::vector<llama_token> txt;
        if (mode == 2) {
            txt = chain;
        } else {
            const auto paths = common_spec_tree_build(m, chain.size(), 3, 2);
            const common_tree1seq t = common_tree1seq_build(0, chain, paths, 12);
            n_tree += t.size() > chain.size() + 1 ? 1 : 0;
            auto sample = [&](int32_t col) { return draw(target_p(node_prefix(t, col)), rng); };
            const auto w = common_tree1seq_walk(t, 0, LLAMA_TOKEN_NULL, sample, nullptr);
            txt = w.tokens;
        }
        mean_len += (double) txt.size();
        while ((int) txt.size() < D) {
            txt.push_back(draw(target_p(txt), rng));
        }
        txt.resize(D);
        hist[txt]++;
    }
    double tv = 0.0, chi2 = 0.0;
    int cells = 0;
    std::vector<llama_token> s(D);
    for (int code = 0; code < V * V * V; ++code) {
        double p = 1.0;
        for (int i = 0, c = code; i < D; ++i, c /= V) {
            s[i] = c % V;
        }
        for (int i = 0; i < D; ++i) {
            p *= target_p(std::vector<llama_token>(s.begin(), s.begin() + i))[s[i]];
        }
        const double e = p * N, o = hist.count(s) ? hist[s] : 0;
        tv += std::fabs(o / N - p) / 2;
        chi2 += (o - e) * (o - e) / e;
        cells++;
    }
    static const char * name[] = { "sampled walk", "greedy walk", "negative control" };
    printf("exact (%s): TV %.4f chi2 %.1f (df %d) mean tokens/round %.3f, rounds with extra columns %.3f\n", name[mode], tv, chi2,
            cells - 1, mean_len / N, (double) n_tree / N);
    if (mode == 2) {
        CHECK(chi2 > 1000.0, "negative control not detected (chi2 %.1f)", chi2);
        return;
    }
    // df = 63: mean 63, sd ~11.2; 120 is > 5 sd
    CHECK(tv < 0.01 && chi2 < 120.0, "%s: emitted law differs from the target (TV %.4f chi2 %.1f)", name[mode], tv, chi2);
    CHECK(mean_len / N > 1.05, "%s: the tree is not walked", name[mode]);
    CHECK(n_tree > N / 2, "%s: extra columns in only %d of %d rounds", name[mode], n_tree, N);
}

int main() {
    test_identity_and_rows();
    test_exact(0);
    test_exact(1);
    test_exact(2);
    if (n_fail) {
        fprintf(stderr, "test-spec-treesrc: %d failures\n", n_fail);
        return 1;
    }
    printf("test-spec-treesrc: all ok\n");
    return 0;
}
