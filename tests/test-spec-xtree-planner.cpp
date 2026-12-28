// Wide verify planner (common/spec-xtree-planner.h): bucket index, learned bucket prices, exploration schedule,
// best-prefix choice over the 4-row step function (checked against brute force), several users sharing 64 rows,
// per-user-count rates and the off-by-default switch. CPU only, no model.
//
//   g++ -std=c++17 -O2 -Icommon tests/test-spec-xtree-planner.cpp common/spec-xtree-planner.cpp -o test-spec-xtree-planner

#include "spec-xtree-planner.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_fail++;                                                     \
        }                                                                 \
    } while (0)

static bool near(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

static common_spec_step_cost flat_cost() {
    common_spec_step_cost c;
    for (int b = 0; b < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++b) {
        c.verify_ms[b] = b == 0 ? 0.0 : 10.0;
    }
    for (int u = 0; u <= COMMON_SPEC_XTREE_WIDE_MAX_USERS; ++u) {
        c.draft_ms[u] = 0.0;
    }
    c.attn_ms_per_row_k      = 0.0;
    c.attn_deep_ms_per_row_k = 0.0;
    return c;
}

static void test_bucket() {
    CHECK(common_spec_wide_bucket(-3) == 0);
    CHECK(common_spec_wide_bucket(0) == 0);
    for (int r = 1; r <= 64; ++r) {
        CHECK(common_spec_wide_bucket(r) == (r - 1) / 4 + 1);
    }
    CHECK(common_spec_wide_bucket(65) == 16);
    CHECK(common_spec_wide_bucket(1000) == 16);
}

static void test_learned() {
    const common_spec_step_cost seed = common_spec_step_cost::default_1card();
    common_spec_learned_cost lc(seed);

    lc.teach(8, 1.2 * seed.verify_ms[2]);
    CHECK(near(lc.scale[2], 1.0 + 0.15 * 0.2));
    CHECK(near(lc.scale[5], 1.0 + 0.02 * 0.2));
    CHECK(near(lc.scale[16], 1.0 + 0.02 * 0.2));
    CHECK(near(lc.verify_ms(7), seed.verify_ms[2] * 1.03));
    CHECK(lc.taught_count() == 1);

    // outliers clamp to [0.5, 1.3] of the current prediction
    common_spec_learned_cost hi(seed);
    hi.teach(30, 100.0 * seed.verify_ms[8]);
    CHECK(near(hi.scale[8], 1.0 + 0.15 * 0.3));
    CHECK(near(hi.scale[1], 1.0 + 0.02 * 0.3));
    common_spec_learned_cost lo(seed);
    lo.teach(64, 1e-3);
    CHECK(near(lo.scale[16], 1.0 - 0.15 * 0.5));
    CHECK(near(lo.scale[3], 1.0 - 0.02 * 0.5));

    // invalid observations are ignored
    common_spec_learned_cost bad(seed);
    bad.teach(0, 10.0);
    bad.teach(65, 10.0);
    bad.teach(8, -1.0);
    bad.teach(8, NAN);
    CHECK(bad.taught_count() == 0);
    CHECK(near(bad.scale[2], 1.0));

    const common_spec_step_cost eff = lc.current();
    CHECK(near(eff.verify_ms[2], seed.verify_ms[2] * 1.03));
    CHECK(near(eff.draft_ms[1], seed.draft_ms[1]));

    // nudge: every period-th round, +1 then -1 alternating
    common_spec_learned_cost nd(seed);
    nd.explore_period = 4;
    std::vector<int> got;
    for (int i = 0; i < 16; ++i) {
        got.push_back(nd.nudge());
    }
    const std::vector<int> want = { 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0, -1 };
    CHECK(got == want);
    CHECK(nd.round_count() == 16);
    nd.explore_period = 0;
    for (int i = 0; i < 8; ++i) {
        CHECK(nd.nudge() == 0);
    }
}

// pops tracked so rollback can be checked
struct list_user {
    std::vector<float> gains;
    int32_t next = 0;

    common_spec_plan_user make(double depth_k, int32_t base_rows = 1) {
        common_spec_plan_user u;
        u.depth_k   = depth_k;
        u.base_rows = base_rows;
        u.base_exp  = 1.0f;
        u.peek      = [this]() { return next < (int32_t) gains.size() ? gains[next] : -1.0f; };
        u.pop       = [this]() { common_spec_plan_candidate c; c.id = next++; return c; };
        u.rollback  = [this](int32_t n) { next -= n; };
        return u;
    }
};

static void test_single_step_function() {
    // a step at 17 rows: 16 rows cost 10 ms, 17..64 cost 30 ms. Per row the 17th row is a loss, but filling to 64
    // beats stopping at 16 (32.5 / 30 > 8.5 / 10): the best prefix is chosen over the whole step function.
    common_spec_step_cost c = flat_cost();
    for (int b = 5; b < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++b) {
        c.verify_ms[b] = 30.0;
    }
    common_spec_plan_params pp;
    {
        list_user lu;
        lu.gains.assign(63, 0.5f);
        std::vector<common_spec_plan_user> us = { lu.make(0.0) };
        const auto r = common_spec_plan_joint(us, c, pp, nullptr);
        CHECK(r.total_rows == 64);
        CHECK(r.verify_rows == 64);
        CHECK(r.kept == 63 && lu.next == 63);
        CHECK(near(r.exp_tokens, 32.5, 1e-6));
    }
    {
        list_user lu;
        lu.gains.assign(15, 0.5f);
        lu.gains.resize(63, 0.01f);
        std::vector<common_spec_plan_user> us = { lu.make(0.0) };
        const auto r = common_spec_plan_joint(us, c, pp, nullptr);
        CHECK(r.total_rows == 16);
        CHECK(r.popped == 63);
        CHECK(lu.next == 15); // the 48 unkept pops were rolled back
        CHECK((int) r.selected.size() == 15);
    }

    // brute force over random tables and gain lists: the kept prefix has the best E / ms of all prefixes
    std::mt19937 rng(1234);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (int it = 0; it < 500; ++it) {
        common_spec_step_cost rc = flat_cost();
        double v = 5.0 + 20.0 * uni(rng);
        for (int b = 1; b < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++b) {
            v += (uni(rng) < 0.3 ? 15.0 : 1.0) * uni(rng);
            rc.verify_ms[b] = v;
        }
        rc.draft_ms[1] = 5.0 * uni(rng);
        const int n = 1 + (int) (uni(rng) * 63);
        std::vector<float> g(n);
        float x = 1.0f;
        for (int i = 0; i < n; ++i) {
            x *= (float) (0.75 + 0.25 * uni(rng));
            g[i] = x;
        }
        const int step = uni(rng) < 0.5 ? 4 : 8;
        common_spec_plan_params p;
        p.row_round_step = step;
        const int32_t got = common_spec_plan_rows_single(1, 1.0, g.data(), n, 0.0, rc, p, nullptr);

        double best_v = -1.0;
        int    best_t = 1;
        double e = 1.0;
        for (int k = 0; k <= n; ++k) {
            if (k > 0) {
                e += g[k - 1];
            }
            const int t  = 1 + k;
            const int vr = std::min((t + step - 1) / step * step, 64);
            const double val = e / (rc.verify_at(vr) + rc.draft_at(1));
            if (val > best_v) {
                best_v = val;
                best_t = t;
            }
        }
        CHECK(got == best_t);
    }
}

static common_spec_plan_tree chain_tree(double depth_k, int n, float p) {
    common_spec_plan_tree t;
    t.depth_k = depth_k;
    for (int i = 0; i < n; ++i) {
        t.nodes.push_back({ i - 1, p });
    }
    return t;
}

// strict_depth: the curve leaves room past 16 rows, so the long-history user must end with strictly fewer rows. A steep
// curve stops every plan at 16 rows, where several users can tie.
static void check_multi_user(const char * name, const common_spec_step_cost & c, bool strict_depth) {
    for (int n_users = 1; n_users <= 4; ++n_users) {
        common_spec_rate_ema rate;
        rate.add_at(n_users, 6.0 * n_users, 70.0); // ~0.09 tokens per ms per user
        std::vector<common_spec_plan_tree> trees;
        for (int u = 0; u < n_users; ++u) {
            // user 0 has a long history (120K), the others short (2K); identical drafts
            trees.push_back(chain_tree(u == 0 ? 120.0 : 2.0, 63, 0.93f));
        }
        common_spec_plan_params pp;
        pp.update_rate = false;
        const auto r = common_spec_plan_trees_simple(trees, c, pp, &rate);
        int sum = 0;
        for (int u = 0; u < n_users; ++u) {
            sum += r.user_rows[u];
        }
        CHECK(r.lambda > 0.0);
        CHECK(sum == r.total_rows);
        CHECK(r.total_rows <= 64);
        CHECK(r.verify_rows % 4 == 0 && r.verify_rows >= r.total_rows);
        CHECK((int) r.selected.size() == r.kept);
        for (int u = 1; u < n_users; ++u) {
            CHECK(r.user_rows[0] <= r.user_rows[u]);
            CHECK(!strict_depth || r.user_rows[0] < r.user_rows[u]);
        }
        // kept nodes are prefix-closed: a chain keeps nodes 0..k-1
        std::vector<int> kept_of(n_users, 0);
        for (const auto & s : r.selected) {
            CHECK(s.id == kept_of[s.user_idx]);
            kept_of[s.user_idx]++;
        }
        std::printf("  %s, %d user(s): total %2d verify %2d rows/user:", name, n_users, r.total_rows, r.verify_rows);
        for (int u = 0; u < n_users; ++u) {
            std::printf(" %d", r.user_rows[u]);
        }
        std::printf("  E %.2f  ms %.1f  lambda %.4f\n", r.exp_tokens, r.step_ms, r.lambda);
    }
}

static void test_multi_user() {
    const common_spec_step_cost seed = common_spec_step_cost::default_1card();
    check_multi_user("seed", seed, false);

    // the seed with a cheap wide range: 54 ms at 16 rows, then 2.6 ms per 4-row bucket
    common_spec_step_cost cheap = seed;
    const double narrow[5] = { 0.0, 29.6, 36.4, 51.6, 54.3 };
    for (int b = 0; b < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++b) {
        cheap.verify_ms[b] = b <= 4 ? narrow[b] : 54.3 + 2.6 * (b - 4);
    }
    check_multi_user("cheap wide", cheap, true);

    // budget: 8 users with deep drafts never exceed 64 rows
    {
        std::vector<common_spec_plan_tree> trees;
        for (int u = 0; u < 8; ++u) {
            trees.push_back(chain_tree(1.0, 63, 0.99f));
        }
        common_spec_plan_params pp;
        const auto r = common_spec_plan_trees_simple(trees, flat_cost(), pp, nullptr);
        CHECK(r.total_rows == 64);
        CHECK(r.verify_rows == 64);
    }

    // nudge moves the verify size one step when there are candidates for it
    {
        common_spec_step_cost s = flat_cost();
        for (int b = 1; b < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++b) {
            s.verify_ms[b] = 10.0 + 4.0 * b;
        }
        std::vector<common_spec_plan_tree> trees = { chain_tree(0.0, 40, 0.8f) };
        common_spec_plan_params pp;
        const auto base = common_spec_plan_trees_simple(trees, s, pp, nullptr);
        pp.nudge = 1;
        const auto up = common_spec_plan_trees_simple(trees, s, pp, nullptr);
        pp.nudge = -1;
        const auto dn = common_spec_plan_trees_simple(trees, s, pp, nullptr);
        CHECK(base.nudged == 0);
        CHECK(up.nudged == 1 && up.verify_rows == base.verify_rows + 4);
        if (base.verify_rows > 4) {
            CHECK(dn.nudged == -1 && dn.verify_rows == base.verify_rows - 4);
        }
    }

    // min_total_rows: rows are taken up to the floor even when they do not pay
    {
        common_spec_step_cost s = flat_cost();
        for (int b = 1; b < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++b) {
            s.verify_ms[b] = 10.0 * b;
        }
        std::vector<common_spec_plan_tree> trees = { chain_tree(0.0, 40, 0.1f) };
        common_spec_plan_params pp;
        pp.min_total_rows = 16;
        const auto r = common_spec_plan_trees_simple(trees, s, pp, nullptr);
        CHECK(r.total_rows >= 16);
        CHECK(r.verify_rows == 16);
    }
}

static void test_rate() {
    common_spec_rate_ema r;
    CHECK(r.now_at(1) == 0.0);
    r.add_at(4, 20.0, 100.0);
    CHECK(r.now_at(1) == 0.0);
    CHECK(near(r.now_at(4), 0.2));
    r.add_at(1, 10.0, 100.0);
    r.add_at(1, 0.0, 100.0);
    CHECK(near(r.now_at(1), 9.5 / 195.0));
    for (int i = 0; i < 50; ++i) {
        r.add_at(4, 50.0, 100.0);
        r.add_at(2, 1.0, 100.0);
        r.add_at(3, 7.0, 10.0);
    }
    CHECK(near(r.now_at(1), 9.5 / 195.0));
    CHECK(r.now_at(4) > 0.4 && r.now_at(2) < 0.02 && r.now_at(3) > 0.6);
    r.set_users(4);
    CHECK(near(r.now(), r.now_at(4)));
    r.add(-1.0, 10.0);
    r.add(1.0, 0.0);
    CHECK(near(r.now(), r.now_at(4)));
}

static void test_flag() {
    const char * e = std::getenv("LLAMA_SPEC_WIDE64");
    if (e == nullptr || std::atoi(e) == 0) {
        CHECK(!common_spec_wide64_on());
        common_spec_wide64_force(true);
        CHECK(common_spec_wide64_on());
        common_spec_wide64_force(false);
        CHECK(!common_spec_wide64_on());
    } else {
        std::printf("  LLAMA_SPEC_WIDE64 is set: default-off check skipped\n");
        CHECK(common_spec_wide64_on());
    }
}

int main() {
    test_flag();
    test_bucket();
    test_learned();
    test_single_step_function();
    test_multi_user();
    test_rate();
    if (g_fail != 0) {
        std::fprintf(stderr, "test-spec-xtree-planner: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-spec-xtree-planner: OK\n");
    return 0;
}
