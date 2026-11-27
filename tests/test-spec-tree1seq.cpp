// TREE1SEQ (common/spec-tree1seq.h): column order, positions by depth, ancestor bits, compaction moves and the exact
// sample-and-walk acceptance (Monte-Carlo: the emitted text has the target's distribution for any drafter tree).

#include "spec-tree1seq.h"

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

int main() {
    test_layout();
    test_compaction();
    test_exact(false);
    test_exact(true);
    printf("test-spec-tree1seq: all ok\n");
    return 0;
}
