// lookup confidence (common/speculative-lookconf.h): lookup windows, chain, estimator, span rule, shadow scoring, branch rule
#include "speculative-lookconf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

using toks = std::vector<llama_token>;

static common_spec_lookconf_hit find(const toks & h, llama_token last, int32_t bound = -1) {
    common_spec_lookconf_index ix;
    const int32_t n = (int32_t) h.size();
    const int32_t b = bound < 0 ? n : bound;
    ix.extend(h.data(), b);
    return ix.find(h.data(), n, last, b);
}

static void test_find() {
    // stream = h ++ last. 10 11 12 13 14 15 16 17 [50] ... 16 17 [60] ... then suffix 10..17 again, last = 17
    toks h = { 10, 11, 12, 13, 14, 15, 16, 17, 50, 51, 99, 16, 17, 60, 61, 98, 10, 11, 12, 13, 14, 15, 16 };
    auto m = find(h, 17);
    CHECK(m.win == 0);           // 8-token match at p = 7 wins over the newer 2-token one at p = 12
    CHECK(m.next == 8);
    CHECK(m.len == 8);
    // bound 14 still holds p = 7: the 8-window wins
    m = find(h, 17, 14);
    CHECK(m.win == 0);
    // bound check on a full index: the 8-token occurrence at p = 10 sits at/after the bound, only the 2-token one at p = 1 counts
    {
        toks h4 = { 16, 17, 60, 10, 11, 12, 13, 14, 15, 16, 17, 70, 10, 11, 12, 13, 14, 15, 16 };
        common_spec_lookconf_index ix;
        ix.extend(h4.data(), (int32_t) h4.size());
        auto a = ix.find(h4.data(), (int32_t) h4.size(), 17, (int32_t) h4.size());
        CHECK(a.win == 0 && a.next == 11 && a.len == 8);
        auto b = ix.find(h4.data(), (int32_t) h4.size(), 17, 10);
        CHECK(b.win == 2 && b.next == 2 && b.len == 2);
    }
    toks h2 = { 5, 16, 17, 60, 1, 2, 3, 16 };
    m = find(h2, 17);
    CHECK(m.win == 2 && m.next == 3 && m.len == 2);
    toks h3 = { 1, 2, 3, 4, 9, 9, 1, 2, 3 };
    m = find(h3, 4);
    CHECK(m.win == 1 && m.next == 4 && m.len == 4);
    m = find(h3, 77);
    CHECK(m.win < 0);
}

static void test_chain() {
    // periodic: 1 2 3 1 2 [3] -> chain from next = 3 reads 1 2 3 1 2 3 ...
    toks h = { 1, 2, 3, 1, 2 };
    auto m = find(h, 3);
    CHECK(m.win == 2 && m.next == 3);
    auto c = common_spec_lookconf_chain(h.data(), (int32_t) h.size(), 3, m, 7);
    const toks want = { 1, 2, 3, 1, 2, 3, 1 };
    CHECK(c == want);
}

static void test_rate_conf_span() {
    common_spec_lookconf_params cp;
    common_spec_lookconf_rate r;
    CHECK(std::fabs(r.value(0.7, 4.0) - 0.7) < 1e-9);
    for (int i = 0; i < 200; ++i) {
        r.add(10, false, cp.decay);
    }
    CHECK(r.value(0.7, 4.0) == common_spec_lookconf_params::C_HI); // clamp
    common_spec_lookconf_rate z;
    for (int i = 0; i < 200; ++i) {
        z.add(0, true, cp.decay);
    }
    CHECK(z.value(0.3, 0.0) == common_spec_lookconf_params::C_LO);

    common_spec_lookconf_rate rates[3];
    common_spec_lookconf_hit h; h.win = 1; h.next = 0;
    h.len = 4;  const double c4  = common_spec_lookconf_conf(cp, rates, h);
    h.len = 8;  const double c8  = common_spec_lookconf_conf(cp, rates, h);
    h.len = 32; const double c32 = common_spec_lookconf_conf(cp, rates, h);
    CHECK(std::fabs(c4 - 0.5) < 1e-9);
    CHECK(c8 > c4 && c32 > c8 && c32 <= common_spec_lookconf_params::C_HI);
    CHECK(std::fabs((1.0 - c8) - 0.5 * 0.7) < 1e-9);

    CHECK(common_spec_lookconf_span(cp, 0.95, 32) == 0);  // below theta
    CHECK(common_spec_lookconf_span(cp, 0.96, 32) == 32); // log(.25)/log(.96) = 33.9 -> cap
    CHECK(common_spec_lookconf_span(cp, 0.96, 16) == 16);
    cp.theta = 0.8;
    CHECK(common_spec_lookconf_span(cp, 0.8, 32) == 6);   // log(.25)/log(.8) = 6.2
    CHECK(common_spec_lookconf_span(cp, 0.9, 0) == 0);
}

static void test_shadow() {
    common_spec_lookconf_params cp;
    common_spec_lookconf_seq ls;
    ls.reset_request();
    // round 1: history 1 2 3 4 5 9 1 2 3, last 4 -> 4-window hit, chain 5 9 1 2 ...
    toks h = { 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    ls.begin_round(cp, h.data(), (int32_t) h.size(), 4, -1, 8);
    CHECK(ls.hit.win == 1);
    CHECK(ls.chain.size() >= 4 && ls.chain[0] == 5 && ls.chain[1] == 9);
    CHECK(ls.pend_copy.F == 9);
    // committed afterwards: 4 (old last) 5 9 7, last = 8: chain 5 9 matched, then 1 != 7 -> 2 hits, 1 miss
    toks h2 = h; h2.push_back(4); h2.push_back(5); h2.push_back(9); h2.push_back(7);
    ls.begin_round(cp, h2.data(), (int32_t) h2.size(), 8, -1, 8);
    CHECK(ls.n_scored == 1);
    CHECK(std::fabs(ls.rates[1].hits - 2.0) < 1e-9 && std::fabs(ls.rates[1].trials - 3.0) < 1e-9);

    // a pending proposal with fewer committed tokens than its length: no miss counted
    common_spec_lookconf_pending p; p.F = 3; p.win = 0; p.toks = { 7, 8, 9 };
    toks hh = { 0, 0, 0, 0, 7 };
    bool missed = true;
    CHECK(p.score(hh.data(), 5, 8, &missed) == 2 && !missed);
    CHECK(p.score(hh.data(), 2, 8, &missed) == -1); // history shorter than F: dropped
}

static void test_branch() {
    common_spec_lookconf_params cp;
    int32_t k = -1;
    // block agrees with the chain for 2 tokens, then the drafter is unsure: copy suffix wins
    toks block = { 5, 6, 40, 41 };
    std::vector<double> q = { 0.9, 0.9, 0.2, 0.2 };
    toks chain = { 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    int32_t W = common_spec_lookconf_branch(cp, block, q, chain, 0.95, 0.6, 1.0, 7, &k);
    CHECK(k == 2);
    CHECK(W == 5);  // up to max_total 7; each row past the block's 4 still earns > row_k at c = 0.95
    // confident drafter, weak chain: keep the block
    std::vector<double> qh = { 0.99, 0.99, 0.99, 0.99 };
    W = common_spec_lookconf_branch(cp, block, qh, chain, 0.3, 0.6, 1.0, 7, &k);
    CHECK(W == 0);
    // full disagreement + strong chain: whole replacement (k = 0)
    toks b2 = { 90, 91 };
    std::vector<double> q2 = { 0.3, 0.3 };
    W = common_spec_lookconf_branch(cp, b2, q2, chain, 0.98, 0.6, 1.0, 7, &k);
    CHECK(k == 0 && W == 7);
    // the chain inside the block: nothing to add
    toks c3 = { 5, 6 };
    W = common_spec_lookconf_branch(cp, block, q, c3, 0.99, 0.6, 1.0, 7, &k);
    CHECK(W == 0);
    // row cost: a low-confidence chain after a full-agreement block adds no rows
    toks b4 = { 5, 6, 7, 8 };
    std::vector<double> q4 = { 0.9, 0.9, 0.9, 0.9 };
    W = common_spec_lookconf_branch(cp, b4, q4, chain, 0.1, 0.6, 1.0, 7, &k);
    CHECK(W == 0);
    // max_total at the block length leaves no room after a full-agreement block
    W = common_spec_lookconf_branch(cp, b4, q4, chain, 0.99, 0.6, 1.0, 4, &k);
    CHECK(W == 0);
}

int main() {
    test_find();
    test_chain();
    test_rate_conf_span();
    test_shadow();
    test_branch();
    if (g_fail) {
        std::fprintf(stderr, "test-spec-lookconf: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test-spec-lookconf: OK\n");
    return 0;
}
