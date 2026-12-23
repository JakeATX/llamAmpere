// LLAMA_SPEC_TREE_CTX (common/spec-tree-ctx.h): the reach threshold ramp, the verify-cost row budget, and the
// reach filter of common_spec_tree_build (every kept path's first new node reaches the threshold; a threshold of 0
// or one below every path keeps the unthrottled result).

#include "spec-tree.h"
#include "spec-tree-ctx.h"
#include "test-portable-env.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

static int g_fail = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static bool near(double a, double b) {
    return std::fabs(a - b) < 1e-9;
}

// reach probability of the first node of path k that neither the chain nor paths 0..k-1 hold
static double first_new_reach(const common_spec_tree_marg & m, const std::vector<std::vector<llama_token>> & paths, size_t k) {
    std::set<std::vector<llama_token>> nodes;
    auto add = [&](const std::vector<llama_token> & t) {
        for (size_t i = 1; i <= t.size(); ++i) {
            nodes.insert(std::vector<llama_token>(t.begin(), t.begin() + i));
        }
    };
    add(std::vector<llama_token>(m.chain.begin(), m.chain.begin() + paths[k].size()));
    for (size_t j = 0; j < k; ++j) {
        add(paths[j]);
    }
    double r = 1.0;
    for (size_t i = 0; i < paths[k].size(); ++i) {
        for (const auto & c : m.cand[i]) {
            if (c.id == paths[k][i]) {
                r *= c.p;
            }
        }
        if (!nodes.count(std::vector<llama_token>(paths[k].begin(), paths[k].begin() + i + 1))) {
            return r;
        }
    }
    return INFINITY;
}

int main() {
    setenv("LLAMA_SPEC_TREE_CTX", "1", 1);
    const common_spec_tree_ctx_cfg & cfg = common_spec_tree_ctx();
    CHECK(cfg.on);

    // reach threshold: grow_lo up to ctx_lo, linear to grow_hi at ctx_hi, flat after
    CHECK(near(common_spec_tree_ctx_min_reach(cfg, 0),       0.01));
    CHECK(near(common_spec_tree_ctx_min_reach(cfg, 16384),   0.01));
    CHECK(near(common_spec_tree_ctx_min_reach(cfg, 73728),   0.055));
    CHECK(near(common_spec_tree_ctx_min_reach(cfg, 131072),  0.10));
    CHECK(near(common_spec_tree_ctx_min_reach(cfg, 1 << 20), 0.10));

    // per-row verify cost: 1.5 ms at 16K, 4.5 ms at 128K (RTX 3090), linear past 128K, flat below 16K
    CHECK(near(common_spec_tree_ctx_row_ms(cfg, 0),      1.5));
    CHECK(near(common_spec_tree_ctx_row_ms(cfg, 16384),  1.5));
    CHECK(near(common_spec_tree_ctx_row_ms(cfg, 131072), 4.5));
    CHECK(near(common_spec_tree_ctx_row_ms(cfg, 245760), 7.5));

    // 24 ms budget: 16 rows at short context, 5 at 128K, 3 at 240K
    CHECK(common_spec_tree_ctx_max_rows(cfg, 4096)   == 16);
    CHECK(common_spec_tree_ctx_max_rows(cfg, 131072) == 5);
    CHECK(common_spec_tree_ctx_max_rows(cfg, 245760) == 3);
    int32_t prev = 1 << 30;
    for (int64_t n = 0; n <= (1 << 21); n += 4096) {
        const int32_t r = common_spec_tree_ctx_max_rows(cfg, n);
        CHECK(r <= prev);
        prev = r;
    }

    // reach filter on random marginals
    std::mt19937 rng(7);
    for (int rep = 0; rep < 200; ++rep) {
        const size_t n_depth = 1 + rng() % 6;
        const int n_cand = 2 + (int) (rng() % 5);
        common_spec_tree_marg m;
        m.cand.resize(n_depth);
        for (size_t i = 0; i < n_depth; ++i) {
            double s = 0.0;
            std::vector<double> w(n_cand);
            for (auto & x : w) {
                x = std::pow((double) (1 + rng() % 1000), 2.0);
                s += x;
            }
            for (int k = 0; k < n_cand; ++k) {
                m.cand[i].push_back({ (llama_token) (100*i + k), (float) 0.0f, (float) (w[k]/s) });
            }
            m.chain.push_back(m.cand[i][rng() % n_cand].id);
        }
        const int32_t n_paths  = 1 + (int32_t) (rng() % 8);
        const int32_t n_branch = 2 + (int32_t) (rng() % 3);
        const auto base = common_spec_tree_build(m, n_depth, n_paths, n_branch);
        CHECK(common_spec_tree_build(m, n_depth, n_paths, n_branch, 0.0) == base);
        CHECK(common_spec_tree_build(m, n_depth, n_paths, n_branch, 1e-30) == base);
        CHECK(common_spec_tree_build(m, n_depth, n_paths, n_branch, 1.01).empty());
        for (double thr : { 0.001, 0.01, 0.05, 0.1, 0.3 }) {
            const auto got = common_spec_tree_build(m, n_depth, n_paths, n_branch, thr);
            CHECK((int32_t) got.size() <= n_paths);
            for (size_t k = 0; k < got.size(); ++k) {
                CHECK(first_new_reach(m, got, k) >= thr*(1.0 - 1e-6));
            }
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "test-spec-tree-ctx: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-spec-tree-ctx: OK\n");
    return 0;
}
