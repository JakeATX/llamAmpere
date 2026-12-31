// common/spec-row-cost.h without a model: the depth that users who draft together hold, from round times that are not a
// straight line in the depth, that cost more after a change of depth and that carry pauses. All numbers are simulated

#include "spec-row-cost.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace common_spec_row_cost;

static int n_failed = 0;

static void check(bool ok, const char * what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    n_failed += !ok;
}

struct model {
    const char * name;
    double ms[8];   // of a round by depth, [0] not used
    double keep[8]; // chance that draft m is kept once draft m - 1 was
    int    base;    // depth without the switch
    double want;    // part of the best fixed depth to reach
};

// a server: the policy, a clock and the text of its users
struct sim {
    group g;
    std::vector<uint8_t> on;
    std::mt19937 text{7}, clock;
    int64_t now    = 0;
    int     last   = 0, same = 0, rounds = 0;
    double  noise  = 0.0, tokens = 0, ms = 0;
    double  slow   = 1.0; // factor on the time of the depth slow_d
    int     slow_d = 0;
    std::vector<int> depths;

    sim(int n_users, unsigned seed_clock = 11) : on(n_users, 1), clock(seed_clock) { g.init(n_users); }

    // one round. keep: [user][m], fixed: 0 = the learned depth
    int round(const model & m, const std::vector<const double *> & keep, int fixed = 0, int min_cap = 0) {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const int want = g.plan(now, on, 0, m.base, 7, min_cap);
        const int d    = fixed ? fixed : want;
        same = d == last ? same + 1 : 1;
        last = d;
        const double t = m.ms[d]*(d == slow_d ? slow : 1.0)*(1.0 + noise*(2.0*u(clock) - 1.0))*(same == 1 ? 1.25 : 1.0);
        for (size_t s = 0; s < on.size(); ++s) {
            int kept = 0;
            for (int j = 1; j <= 7; ++j) {
                const bool k = u(text) < keep[s][j];
                kept += k && kept == j - 1;
            }
            kept = std::min(kept, d);
            tokens += 1 + kept;
            g.accept(s, d, kept);
        }
        ms += t;
        depths.push_back(d);
        double wall = t;
        if (noise > 0.0 && ++rounds % 40 == 7) {
            wall += 200.0; // a graph that was built, or a prompt in between
        }
        now += (int64_t) (wall*1e3);
        g.drafted(d, d);
        g.rows((int) on.size()*(d + 1));
        return d;
    }

    // replies of len rounds that start together
    void replies(const model & m, int n, int len = 140, int fixed = 0) {
        const std::vector<const double *> keep(on.size(), m.keep);
        for (int i = 0; i < n; ++i) {
            for (size_t s = 0; s < on.size(); ++s) {
                g.begin(s);
            }
            for (int k = 0; k < len; ++k) {
                round(m, keep, fixed);
            }
        }
    }

    double speed() const { return 1e3*tokens/ms; }
    double share(int d, size_t from) const {
        size_t n = 0;
        for (size_t i = from; i < depths.size(); ++i) {
            n += depths[i] == d;
        }
        return (double) n/(depths.size() - from);
    }
    int changes() const {
        int n = 0;
        for (size_t i = 1; i < depths.size(); ++i) {
            n += depths[i] != depths[i - 1];
        }
        return n;
    }
};

static const model dense  = { "dense, step after 4", { 0, 33.0, 35.0, 38.5, 44.5, 61.0, 70.0, 80.0 },
        { 0, 0.79, 0.75, 0.69, 0.52, 0.55, 0.55, 0.55 }, 3, 0.95 };
static const model dense4 = { "same, starting at 4", { 0, 33.0, 35.0, 38.5, 44.5, 61.0, 70.0, 80.0 },
        { 0, 0.79, 0.75, 0.69, 0.52, 0.55, 0.55, 0.55 }, 4, 0.95 };
static const model expert = { "expert, dear drafts, weak drafter", { 0, 20.0, 27.0, 36.0, 46.0, 57.0, 69.0, 82.0 },
        { 0, 0.60, 0.50, 0.45, 0.40, 0.40, 0.40, 0.40 }, 3, 0.93 };
static const model cheap  = { "cheap drafts, strong drafter", { 0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0 },
        { 0, 0.92, 0.92, 0.90, 0.90, 0.88, 0.88, 0.85 }, 3, 0.95 };

static void against_fixed() {
    for (const model & m : { dense, dense4, expert, cheap }) {
        double best = 0;
        int    best_d = 0;
        for (int d = 1; d <= 7; ++d) {
            sim x(4);
            x.replies(m, 10, 140, d);
            if (x.speed() > best) {
                best = x.speed();
                best_d = d;
            }
        }
        sim s(4);
        s.noise = 0.04;
        s.replies(m, 20);
        const size_t from = s.depths.size();
        s.tokens = s.ms = 0;
        s.replies(m, 20);
        int changes = 0;
        for (size_t i = from + 1; i < s.depths.size(); ++i) {
            changes += s.depths[i] != s.depths[i - 1];
        }
        std::printf("      %s: best fixed %d drafts %.1f tokens/s; learned %.1f, %d changes in %zu rounds\n",
                m.name, best_d, best, s.speed(), changes, s.depths.size() - from);
        check(s.speed() > m.want*best, "close to the best fixed depth, or above it");
        check(changes <= 100, "the depth is held");

        sim a = s, b = s;
        a.noise = 0.02;
        a.clock.seed(3);
        b.noise = 0.01;
        b.clock.seed(5);
        a.depths.clear();
        b.depths.clear();
        a.replies(m, 1);
        b.replies(m, 1);
        check(a.depths == b.depths, "the noise of the clock does not move a reply");
    }
}

// a depth timed in a slow stretch is timed again
static void slow_stretch() {
    const model m = { "", { 0, 36.0, 37.0, 38.5, 41.0, 61.0, 70.0, 80.0 }, { 0, .95, .95, .95, .95, .4, .4, .4 }, 3, 0 };
    sim s(4);
    s.replies(m, 20);
    check(s.share(4, s.depths.size() - 500) > 0.8, "4 drafts pay here");
    s.slow_d = 4;
    s.slow   = 2.0;
    s.replies(m, 1, 60);
    check(s.depths.back() == 3, "4 drafts timed in a slow stretch are left");
    s.slow_d = 0;
    const size_t from = s.depths.size();
    s.replies(m, 40);
    std::printf("      after the slow stretch: %.0f%% of rounds at 4\n", 100*s.share(4, from));
    check(s.share(4, s.depths.size() - 1000) > 0.8, "and taken again once their time is normal");
}

// one reply pair, hard at first and easy later: no depth is stuck, short of a new request
static void hard_start() {
    const double hard[8] = { 0, .15, .15, .15, .15, .15, .15, .15 };
    const double easy[8] = { 0, .98, .98, .98, .98, .98, .98, .98 };
    const model m = { "", { 0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0 }, { 0 }, 3, 0 };
    sim s(2);
    for (int k = 0; k < 600; ++k) {
        s.round(m, { hard, hard });
    }
    check(s.depths.back() == 1, "a hard text drafts shallow");
    for (int k = 0; k < 4000; ++k) {
        s.round(m, { easy, easy });
    }
    std::printf("      after the hard start: depth %d, %.0f%% of the last 1000 rounds at 7\n", s.depths.back(),
            100*s.share(7, s.depths.size() - 1000));
    check(s.share(7, s.depths.size() - 1000) > 0.8, "a reply climbs again after a hard start");
}

// users with different texts draft the same depth, and it is the depth that runs and is timed
static void different_texts() {
    const double weak[8]   = { 0, .35, .35, .35, .35, .35, .35, .35 };
    const double strong[8] = { 0, .97, .97, .97, .97, .97, .97, .97 };
    const model m = { "", { 0, 33.0, 35.0, 38.5, 44.5, 47.0, 50.0, 53.0 }, { 0 }, 3, 0 };
    sim s(2);
    bool equal = true;
    for (int k = 0; k < 3000; ++k) {
        const int d = s.round(m, { weak, strong });
        equal = equal && s.g.r[0].depth == s.g.r[1].depth && (s.g.probe > 0 || s.g.r[0].depth == d);
    }
    check(equal, "one depth for both, and it is the one that runs");
    check(s.g.t.at(2, 0).known(s.g.r[0].depth), "the held depth is timed");
    for (int k = 0; k < 3000; ++k) {
        s.round(m, { strong, strong });
    }
    check(s.share(7, s.depths.size() - 1000) > 0.8, "a weak text that turns easy frees the depth");
}

static void one_user() {
    sim s(1);
    bool off = true;
    for (int k = 0; k < 100; ++k) {
        off = off && s.g.plan(k*40000, s.on, 0, 3, 7, 0) == 0;
        s.g.drafted(3, 3);
        s.g.rows(4);
    }
    check(off && s.g.t.summary().empty(), "one user: the switch chooses no depth and times nothing");
}

// rounds of n users at depth d, 40 ms each
static void rounds(group & g, const std::vector<uint8_t> & on, int n_rounds, int64_t & now, int d, int extra_rows = 0,
        int lo = -1) {
    const int n = (int) std::count(on.begin(), on.end(), 1);
    for (int k = 0; k < n_rounds; ++k) {
        g.plan(now, on, 0, 3, 7, 0);
        g.drafted(lo < 0 ? d : lo, d);
        g.rows(n*(d + 1) + extra_rows);
        now += 40000;
    }
}

static void timing() {
    const std::vector<uint8_t> two = { 1, 1, 0 }, other = { 1, 0, 1 };
    int64_t now = 0;
    group g;
    g.init(3);
    rounds(g, two, 5, now, 3);
    check(g.t.at(2, 0).n[3] == 2, "the first rounds of a depth are not timed");
    rounds(g, other, 3, now, 3);
    check(g.t.at(2, 0).n[3] == 2, "nor the first rounds of other users");
    rounds(g, other, 2, now, 3);
    check(g.t.at(2, 0).n[3] == 4, "then they are");
    rounds(g, other, 4, now, 3, 1);
    const int n = g.t.at(2, 0).n[3];
    rounds(g, other, 4, now, 3, 1);
    check(g.t.at(2, 0).n[3] == n, "a round with other rows is not timed");
    rounds(g, other, 4, now, 4, 0, 3);
    check(g.t.at(2, 0).n[4] == 0, "a round of unequal drafts is not timed");
    rounds(g, other, 4, now, 3);
    g.cancel();
    const int m = g.t.at(2, 0).n[3];
    g.plan(now, other, 0, 3, 7, 0);
    check(g.t.at(2, 0).n[3] == m, "a cancelled round is not timed");
}

// the caps of the server: a shared row budget, or a request that asks for less
static void capped() {
    const std::vector<uint8_t> two = { 1, 1 };
    group g;
    g.init(2);
    g.r[0].depth = g.r[1].depth = 6;
    g.r[0].wait  = g.r[1].wait  = 100;
    check(g.plan(0, two, 0, 3, 7, 4) == 4, "under a cap all draft that deep");
    g.r[0].depth = g.r[1].depth = 6;
    check(g.plan(1, two, 0, 3, 7, 2) == 3, "not below the depth without the switch");

    const model m = { "", { 0, 30, 32, 34, 36, 40, 45, 50 }, { 0, .9, .9, .9, .9, .9, .9, .9 }, 3, 0 };
    sim s(4);
    const std::vector<const double *> keep(4, m.keep);
    for (int k = 0; k < 200; ++k) {
        s.round(m, keep, 0, 3);
    }
    check(s.g.t.at(4, 0).known(3) && s.depths.back() == 3, "the depth under a cap is timed");
}

static void per_reply() {
    sim s(2);
    s.replies(cheap, 10);
    check(s.depths.back() > 3, "cheap drafts go deeper");
    s.g.begin(0);
    check(s.g.r[0].n == 0 && s.g.r[0].depth == 0 && s.g.r[0].expected(3) == reply().expected(3),
            "a new request knows nothing of the one before");
    s.g.begin(1);
    check(s.g.plan(s.now, s.on, 0, 3, 7, 0) == 3, "and new requests start at the depth without the switch");
}

static void held_and_margin() {
    const model m = { "", { 0, 40, 40, 40, 40, 40, 40, 40 }, { 0 }, 3, 0 };
    const double easy[8] = { 0, .99, .99, .99, .99, .99, .99, .99 };
    const double none[8] = { 0 };
    sim s(2);
    int k = 0;
    while (s.depths.empty() || s.depths.back() == 3) {
        s.round(m, { easy, easy });
        if (++k > 100) {
            break;
        }
    }
    const int d = s.depths.back();
    int stayed = 0;
    while (stayed < 100 && s.round(m, { none, none }) == d) {
        stayed++;
    }
    check(d > 3 && stayed >= 20, "a choice is held");

    group g;
    g.init(2);
    g.users = { 1, 1 };
    const double e3 = reply().expected(3), e4 = reply().expected(4);
    for (double gain : { 1.01, 1.10 }) {
        cost c;
        for (int i = 0; i < MIN_N; ++i) {
            for (int j = 1; j <= 7; ++j) {
                c.add(j, j == 3 ? 40.0 : j == 4 ? 40.0*e4/e3/gain : 400.0);
            }
        }
        // the deep times above must not lower the ones of 3 and 4
        check(g.choose(c, 3, 4) == (gain < 1.05 ? 3 : 4), gain < 1.05 ? "a gain of 1% is not taken" : "one of 10% is");
    }
}

static void all_users_count() {
    group g;
    g.init(2);
    g.users = { 1, 1 };
    for (int k = 0; k < 200; ++k) {
        g.accept(0, 7, 7);
        g.accept(1, 7, 0);
    }
    cost c;
    for (int i = 0; i < MIN_N; ++i) {
        for (int j = 1; j <= 7; ++j) {
            c.add(j, 40.0 + j);
        }
    }
    check(g.choose(c, 3, 7) == 7, "the tokens of every user count");
}

static void tables() {
    table t;
    for (int i = 0; i < MIN_N; ++i) {
        t.at(16, 0).add(3, 80);
        t.at(9, 0).add(5, 60);
        t.at(2, len_band(1000)).add(2, 20);
    }
    check(!t.at(16, 0).known(5) && !t.at(9, 0).known(3), "16 users and 9 users have their own times");
    check(!t.at(2, len_band(20000)).known(2) && !t.at(2, len_band(70000)).known(2) &&
            len_band(20000) != len_band(70000), "each chat length has its own");
    check(!t.at(3, 0).known(2), "each user count has its own");

    cost c;
    for (int k = 0; k < MIN_N; ++k) {
        c.add(3, 47.0);
        c.add(4, 42.0);
    }
    const auto cv = c.curve();
    check(cv[3] == 42.0 && cv[4] == 42.0, "a depth is not dearer than a deeper one");
    c.add(3, 500.0);
    check(c.pub[3] == 47.0 && c.ms[3] == 47.0, "one slow round changes nothing");
    for (int k = 0; k < 100; ++k) {
        c.add(3, 47.5);
    }
    check(c.pub[3] == 47.0, "a published time does not follow the noise");

    reply few, none, old;
    few.accept(0, 0);
    check(few.n == 0 && few.expected(3) == none.expected(3), "a round without drafts is not counted");
    for (int k = 0; k < 1000; ++k) {
        old.accept(1, 1);
    }
    for (int k = 0; k < 200; ++k) {
        old.accept(1, 0);
    }
    check(old.expected(1) < 1.3, "old rounds count for less");
}

int main() {
    against_fixed();
    slow_stretch();
    hard_start();
    different_texts();
    one_user();
    timing();
    capped();
    per_reply();
    held_and_margin();
    all_users_count();
    tables();

    std::printf("%s\n", n_failed ? "FAILED" : "PASS");
    return n_failed ? 1 : 0;
}
