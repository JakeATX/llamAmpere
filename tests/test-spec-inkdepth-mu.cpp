// INKDEPTH_MU_B (LLAMA_INKDEPTH_MU_B, MU4X lever b): per-seq kept depth allocation, pure CPU, no model.
// asserts must stay live in Release builds: undefine NDEBUG before <cassert>
#undef NDEBUG

#include "speculative-inkdepth-mu.h"

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using mu_t = common_inkdepth_mu;
static constexpr int MAXD = mu_t::MAXD;

struct inst {
    std::vector<int> ids, w;
    std::vector<std::vector<float>> qs; // [seq][MAXD]
    std::vector<int> run(mu_t & m, int floor_n) {
        std::vector<const float *> q;
        for (auto & r : qs) {
            q.push_back(r.data());
        }
        std::vector<int> keep;
        m.allocate(ids, w, q, floor_n, keep);
        return keep;
    }
};

static inst make(int ns, int walk, float qv) {
    inst I;
    for (int s = 0; s < ns; ++s) {
        I.ids.push_back(s);
        I.w.push_back(walk);
        I.qs.emplace_back(MAXD, qv);
    }
    return I;
}

static int sum(const std::vector<int> & v) { int t = 0; for (int x : v) t += x; return t; }

// equal seqs: the budget (fixed depth x seqs) is split evenly, so the verify width is the fixed depth's
static void test_even(void) {
    mu_t m(4, 4, 6);
    inst I = make(4, 6, 0.6f);
    auto keep = I.run(m, 1);
    assert(sum(keep) == 16);
    for (int k : keep) {
        assert(k == 4);
    }
}

// a confident seq takes slots from an unsure one; every seq keeps the floor; nothing past the walk
static void test_skew(void) {
    mu_t m(4, 4, 6);
    inst I = make(4, 6, 0.5f);
    for (int k = 0; k < MAXD; ++k) {
        I.qs[0][k] = 0.98f;
        I.qs[1][k] = 0.02f;
    }
    auto keep = I.run(m, 1);
    assert(sum(keep) == 16);
    assert(keep[0] == 6);
    assert(keep[1] >= 1 && keep[1] < 4);
    for (size_t i = 0; i < keep.size(); ++i) {
        assert(keep[i] >= 1 && keep[i] <= I.w[i]);
    }
}

// the signal includes each seq's own verified history: same q, seq 2 always accepted, seq 3 always rejected
static void test_history(void) {
    mu_t m(4, 4, 6);
    for (int r = 0; r < 200; ++r) {
        inst I = make(4, 6, 0.5f);
        auto keep = I.run(m, 1);
        for (int s = 0; s < 4; ++s) {
            const int acc = s == 2 ? keep[s] : s == 3 ? 0 : keep[s] / 2;
            m.accept(s, keep[s], acc);
        }
    }
    inst I = make(4, 6, 0.5f);
    auto keep = I.run(m, 1);
    assert(keep[2] > keep[3]);
    assert(keep[3] >= 1);
    // a new request on seq 3 drops its own history: back to the pooled rate
    m.reset_seq(3);
    auto keep2 = I.run(m, 1);
    assert(keep2[3] >= keep[3]);
}

// short walks (a stop inside the walk) and a budget larger than what was drafted
static void test_short(void) {
    mu_t m(3, 4, 6);
    inst I = make(3, 6, 0.7f);
    I.w = { 1, 2, 3 };
    auto keep = I.run(m, 1);
    assert(keep[0] == 1 && keep[1] == 2 && keep[2] == 3);
    inst J = make(3, 6, 0.7f);
    J.w = { 0, 6, 6 };
    auto kj = J.run(m, 1);
    assert(kj[0] == 0 && sum(kj) == 12);
}

// stopping time: whether slot k of seq s is kept never depends on s's features past k (they come after k's token)
static void test_stopping_time(void) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::uniform_int_distribution<int> wd(1, 6), nd(1, 4);
    mu_t m(4, 4, 6);
    // some history so the rates differ per seq
    for (int r = 0; r < 50; ++r) {
        inst I = make(4, 6, 0.5f);
        for (auto & q : I.qs) for (auto & x : q) x = u(rng);
        auto keep = I.run(m, 1);
        for (int s = 0; s < 4; ++s) m.accept(s, keep[s], (int) (u(rng) * (keep[s] + 1)));
    }
    int checks = 0;
    for (int t = 0; t < 2000; ++t) {
        const int ns = nd(rng);
        inst I = make(ns, 6, 0.5f);
        for (int s = 0; s < ns; ++s) {
            I.w[s] = wd(rng);
            for (auto & x : I.qs[s]) x = u(rng);
        }
        const auto keep = I.run(m, 1);
        const int s = (int) (u(rng) * ns) % ns;
        for (int k = 1; k <= I.w[s]; ++k) {
            inst J = I;
            for (int j = k + 1; j < MAXD; ++j) J.qs[s][j] = u(rng);
            const auto kj = J.run(m, 1);
            assert((keep[s] >= k) == (kj[s] >= k));
            checks++;
        }
    }
    printf("stopping-time checks: %d\n", checks);
}

int main(void) {
    assert(!mu_t::cfg().on || getenv("LLAMA_INKDEPTH_MU_B") != nullptr); // default off
    assert(mu_t::walk_for(4) == 6 || getenv("LLAMA_INKDEPTH_MU_B_WALK") != nullptr);
    test_even();
    test_skew();
    test_history();
    test_short();
    test_stopping_time();
    printf("test-spec-inkdepth-mu: OK\n");
    return 0;
}
