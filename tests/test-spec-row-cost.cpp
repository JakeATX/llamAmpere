// common/spec-row-cost.h without a model: the depth a reply holds, from round times that are not a straight line in the
// depth, that cost more after a change of depth and that carry pauses. It stays close to the best fixed depth or better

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

struct result {
    double tokens = 0, ms = 0;
    int    changes = 0, rounds = 0;
    std::vector<int> depths;
    double speed() const { return 1e3*tokens/ms; }
    double depth() const { double s = 0; for (int d : depths) { s += d; } return s/depths.size(); }
};

// The first FIRST rounds of every reply run at the depth without the switch: where the best depth is far from it (the
// expert model below, 3 against 1) that stays a loss of some percent, so less is asked there

// replies of 140 rounds. fixed = 0: the learned depth
static result run(table & t, const model & m, int fixed, double noise, int n_replies, unsigned seed_clock = 11) {
    std::mt19937 text(7), clock(seed_clock);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    result res;
    int last = 0, same = 0;
    for (int i = 0; i < n_replies; ++i) {
        reply r;
        for (int k = 0; k < 140; ++k) {
            const int d = fixed ? fixed : r.choose(t.at(4, 0), m.base, 7);
            int kept = 0;
            for (int j = 1; j <= 7; ++j) {
                const bool keep = u(text) < m.keep[j];
                kept += keep && kept == j - 1;
            }
            kept = std::min(kept, d);
            res.changes += last != 0 && d != last;
            same = d == last ? same + 1 : 1;
            last = d;
            double ms = m.ms[d]*(1.0 + noise*(2.0*u(clock) - 1.0))*(same == 1 ? 1.25 : 1.0);
            res.tokens += 1 + kept;
            res.ms     += ms;
            res.depths.push_back(d);
            if (noise > 0.0 && ++res.rounds % 40 == 7) {
                ms += 200.0; // a graph that was built, or a prompt in between
            }
            if (same >= SETTLE) {
                t.at(4, 0).add(d, ms);
            }
            r.accept(d, kept);
        }
    }
    return res;
}

int main() {
    // the dense 27B with four users: ms of 3, 4 and 5 drafts as measured, 2, 6 and 7 guessed
    const model dense  = { "dense, step after 4", { 0, 33.0, 35.0, 38.5, 44.5, 61.0, 70.0, 80.0 },
            { 0, 0.79, 0.75, 0.69, 0.52, 0.55, 0.55, 0.55 }, 3, 0.97 };
    const model dense4 = { "same, starting at 4", { 0, 33.0, 35.0, 38.5, 44.5, 61.0, 70.0, 80.0 },
            { 0, 0.79, 0.75, 0.69, 0.52, 0.55, 0.55, 0.55 }, 4, 0.97 };
    const model expert = { "expert, dear drafts, weak drafter", { 0, 20.0, 27.0, 36.0, 46.0, 57.0, 69.0, 82.0 },
            { 0, 0.60, 0.50, 0.45, 0.40, 0.40, 0.40, 0.40 }, 3, 0.95 };
    const model cheap  = { "cheap drafts, strong drafter", { 0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0 },
            { 0, 0.92, 0.92, 0.90, 0.90, 0.88, 0.88, 0.85 }, 3, 0.97 };

    for (const model & m : { dense, dense4, expert, cheap }) {
        double best = 0;
        int    best_d = 0;
        for (int d = 1; d <= 7; ++d) {
            table x;
            const double v = run(x, m, d, 0.0, 10).speed();
            if (v > best) {
                best = v;
                best_d = d;
            }
        }
        table t;
        const result first = run(t, m, 0, 0.04, 6);
        const result later = run(t, m, 0, 0.04, 10);
        std::printf("      %s: best fixed %d drafts %.1f tokens/s; learned %.1f at %.2f drafts (first 6 replies %.1f), "
                "%d changes in %zu rounds\n", m.name, best_d, best, later.speed(), later.depth(), first.speed(),
                later.changes, later.depths.size());
        check(later.speed() > m.want*best, "close to the best fixed depth, or above it");
        check(first.speed() > (m.want - 0.03)*best, "trying other depths costs little");
        check(later.changes <= 25, "the depth is held");

        table a = t, b = t;
        check(run(a, m, 0, 0.02, 1, 3).depths == run(b, m, 0, 0.01, 1, 5).depths, "a reply does not depend on the clock");
    }

    table empty;
    reply r;
    bool  held = true;
    for (int k = 0; k < 200; ++k) {
        held = held && r.choose(empty.at(4, 0), 3, 7) == 3;
        r.accept(3, 0);
    }
    check(held, "nothing measured: the depth without the switch");

    cost c;
    for (int k = 0; k < MIN_N; ++k) {
        c.add(3, 47.0);
        c.add(4, 42.0);
    }
    const auto t = c.curve();
    check(t[3] == 42.0 && t[4] == 42.0, "a depth is not dearer than a deeper one");
    c.add(3, 500.0);
    check(c.pub[3] == 47.0, "one slow round changes nothing");

    reply few, none;
    few.accept(0, 0);
    check(few.n == 0 && few.expected(3) == none.expected(3), "a round without drafts is not counted");

    std::printf("%s\n", n_failed ? "FAILED" : "PASS");
    return n_failed ? 1 : 0;
}
