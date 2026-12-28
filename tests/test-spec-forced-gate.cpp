// Width and gate of forced text without a draft model (common/speculative-forced.h).

#include "speculative-forced.h"

#include <cstdio>

static int g_failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_failures++;                                                 \
        }                                                                 \
    } while (0)

struct result {
    int    forced = 0, plain = 0, windows = 0;
    double us = 0.0, tokens = 0.0;
    double saved(int n, double us_plain) const { return 1.0 - us/(tokens*us_plain/n); }
};

// `rounds` rounds of n users; every third one that may have forced text has some. `expected` tokens are promised, `real` come
// out; `back` is what the round after a forced one costs more. `noise`: share by which a round is longer or shorter.
static result run(common_forced_gate & g, int n, double us_plain, double us_forced, double expected, double real, int rounds,
        double back = 0.0, double noise = 0.0) {
    result r;
    bool last = false;
    uint32_t x = 12345;
    for (int i = 0; i < rounds; i++) {
        x = x*1664525u + 1013904223u;
        const double f    = 1.0 + noise*(((x >> 16) & 1023)/511.5 - 1.0);
        const bool   may  = g.begin(n);
        const bool   yes  = may && i % 3 == 0 && g.worth(n, expected);
        const double us   = (yes ? us_forced : us_plain + (last ? back : 0.0))*f;
        r.windows += g.observe(yes ? common_forced_gate::FORCED : may ? common_forced_gate::OPEN : common_forced_gate::PLAIN, n, us, yes ? real : n, expected);
        r.forced  += yes;
        r.plain   += !may;
        r.us      += us;
        r.tokens  += yes ? real : n;
        last = yes;
    }
    return r;
}

int main() {
    using gate = common_forced_gate;
    {
        gate g;
        CHECK(g.width(0) == 0 && g.width(1) == 7 && g.width(2) == 0 && g.width(3) == 0 && !g.begin(2) && !g.worth(2, 100.0));
        g.gate = false;
        CHECK(!g.begin(2)); // the limit holds without the gate
        g.gate  = true;
        g.users = 2;
        CHECK(g.width(0) == 0 && g.width(1) == 7 && g.width(2) == 3 && g.width(3) == 0 && g.width(16) == 0);
        CHECK(!g.begin(0) && !g.begin(3) && !g.worth(3, 100.0) && !g.observe(gate::FORCED, 3, 1000, 9, 9));
        g.rows = 0;
        CHECK(g.width(2) == 7 && g.width(3) == 0);
        g.gate = false;
        CHECK(!g.begin(3) && g.begin(2) && g.worth(2, 0.1));
    }
    {   // the first rounds are plain ones
        gate g;
        for (int i = 0; i < gate::N_LEARN; i++) {
            CHECK(!g.begin(1));
            g.observe(gate::PLAIN, 1, 6500, 1, 0);
        }
        CHECK(g.begin(1) && g.worth(1, 1.1));
    }
    {   // pays: stays on, apart from the plain rounds for timing
        gate g;
        const auto r = run(g, 1, 6500, 8500, 4.0, 4.0, 6000, 0.0, 0.2);
        CHECK(r.plain <= 14*gate::N_LEARN && r.forced > 1800 && r.saved(1, 6500) > 0.35);
        CHECK(g.last_window.measured > 0.5 && g.last_window.off == 0);
    }
    {   // the promise is not kept: seen from the tokens that came out
        gate g;
        g.users = 2;
        const auto r = run(g, 2, 7000, 12000, 6.0, 2.5, 20000, 0.0, 0.1);
        CHECK(r.forced < 120 && r.saved(2, 7000) > -0.01 && g.last_window.expected > 0.2 && g.last_window.measured < 0.0);
    }
    {   // pays by itself, but the round after it costs more than that
        gate g;
        g.users = 2;
        const auto r = run(g, 2, 7000, 10000, 4.0, 4.0, 20000, 6000.0, 0.1);
        CHECK(r.forced < 120 && r.saved(2, 7000) > -0.01);
        // and it comes back when that changes
        CHECK(run(g, 2, 7000, 10000, 4.0, 4.0, 20000, 0.0, 0.1).forced > 3000);
    }
    {   // breaking even is not enough; the other number of users is judged by itself
        gate g;
        g.users = 2;
        CHECK(run(g, 2, 7000, 14000, 4.0, 4.0, 20000).forced < 120);
        CHECK(run(g, 1, 6500, 8500, 4.0, 4.0, 300).forced > 80);
    }
    {   // loses even with every token right: rounds that would refuse it are plain ones, not only without forced text
        gate g;
        g.users = 2;
        const auto r = run(g, 2, 5300, 22000, 8.0, 8.0, 20000, 0.0, 0.1);
        CHECK(r.forced <= 6*(gate::N_WINDOW + 1) && r.plain > 19000 && r.saved(2, 5300) > -0.01);
        // timed anew after them: comes back when a forced round has become fast enough
        CHECK(run(g, 2, 5300, 9000, 8.0, 8.0, 20000, 0.0, 0.1).forced > 3000);
    }
    {   // one long pause does not turn it off
        gate g;
        run(g, 1, 6500, 8500, 4.0, 4.0, 300);
        g.begin(1);
        g.observe(gate::FORCED, 1, 5e6, 4.0, 4.0);
        CHECK(run(g, 1, 6500, 8500, 4.0, 4.0, 60).forced >= 19);
    }
    {   // a user joins and leaves: nothing is timed across that
        gate g;
        run(g, 1, 6500, 8500, 4.0, 4.0, 100);
        const auto n = g.st[1].plain.n;
        const auto s = g.st[1];
        for (int i = 0; i < 500; i++) {
            CHECK(!g.begin(2));
            g.skip();
        }
        // alone again: goes on where it stopped, without learning anew
        CHECK(g.st[1].left == s.left && g.st[1].n == s.n && g.begin(1) == (s.left == 0));
        g.observe(gate::PLAIN, 1, 90000, 1, 0);
        CHECK(g.st[1].plain.n == n);
        CHECK(run(g, 1, 6500, 8500, 4.0, 4.0, 60).forced >= 19);
    }
    // share of right tokens: starts at 3 of 4, follows the reply
    CHECK(gate::share(0, 0) == 0.75 && gate::share(0, 40) < 0.1 && gate::share(40, 40) > 0.95);

    printf("failures: %d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
