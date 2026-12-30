// common/spec-row-cost.h without a model: the row cost is found in noisy round times, a reply reads it once, and the depths
// that follow from it are close to the best fixed depth or better, for a cheap and for an expensive row.

#include "spec-pipestop.h"
#include "spec-row-cost.h"

#include <cstdio>
#include <random>

using namespace common_spec_row_cost;

static int n_failed = 0;

static void check(bool ok, const char * what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    n_failed += !ok;
}

static bool near(double x, double want, double part) {
    return std::fabs(x - want) <= part*want;
}

struct result {
    double tokens = 0, ms = 0, depth = 0;
    std::vector<int> depths;
    double speed() const { return 1e3*tokens/ms; }
};

// rounds of 10 replies; the drafter's probabilities are right on average. fixed = 0: the learned depth
static result run(table & t, double a, double b, int fixed, double noise, int n_replies = 10) {
    std::mt19937 text(7), clock(11 + (int) (100*noise));
    std::uniform_real_distribution<double> u(0.0, 1.0);
    result res;
    int rounds = 0;
    for (int i = 0; i < n_replies; ++i) {
        reply r;
        t.begin(r);
        for (int k = 0; k < 150; ++k, ++rounds) {
            const bool easy = u(text) < 0.45;
            float q[7], surv[MAX_DRAFT + 1] = { 1.0f };
            int kept = 0;
            for (int m = 0; m < 7; ++m) {
                q[m] = (float) (easy ? 0.85 + 0.15*u(text) : u(text));
                const bool keep = u(text) < 0.25 + 0.75*q[m];
                kept += keep && kept == m;
            }
            common_q4s_pipestop::config c;
            c.on = c.by_cost = true;
            for (int m = 1; m < MAX_DRAFT; ++m) {
                c.surv_at[m] = r.floor(m, 1, 0);
            }
            const int cap = fixed ? fixed : r.r[0][0] <= 0.0f ? (r.n < N_PROBE ? 2 + r.n % 4 : 3) : 7;
            common_q4s_pipestop::round_state st;
            st.surv_out = surv;
            int d = 1;
            while (st.observe_and_continue(q[d - 1], d, fixed ? fixed : 1, cap, c)) {
                d++;
            }
            const int n = std::min(kept, d);
            double ms = (a + b*d)*(1.0 + noise*(2.0*u(clock) - 1.0));
            res.tokens += 1 + n;
            res.ms     += ms;
            res.depth  += d;
            res.depths.push_back(d);
            if (noise > 0.0 && rounds % 40 == 7) {
                ms += 200.0; // a graph that was built, or a prompt in between
            }
            t.at(1, 0).add(d, ms);
            r.accept(d, n, surv);
        }
    }
    res.depth /= rounds;
    return res;
}

int main() {
    const struct { const char * name; double a, b; } cases[] = { { "expert model", 7.0, 2.0 }, { "dense model", 33.0, 1.5 } };
    double depth[2] = {};
    for (int i = 0; i < 2; ++i) {
        const auto & c = cases[i];
        table  t;
        reply  first, later;
        t.begin(first);
        check(first.r[0][0] == 0.0f && first.floor(3, 1, 0) == 0.0f, "nothing measured: no floor");
        const result learned = run(t, c.a, c.b, 0, 0.04);
        double a = 0, b = 0;
        check(t.at(1, 0).fit(a, b) && near(a, c.a, 0.05) && near(b, c.b, 0.15), "ms of a round and of a draft found");
        double best = 0;
        for (int d = 1; d <= 7; ++d) {
            table x;
            best = std::max(best, run(x, c.a, c.b, d, 0.0).speed());
        }
        std::printf("      %s: %.2f + %.2f ms a draft found, %.1f tokens/s at %.2f drafts, best fixed depth %.1f\n", c.name,
                a, b, learned.speed(), learned.depth, best);
        check(learned.speed() > 0.99*best, "not slower than the best fixed depth");
        depth[i] = learned.depth;

        // the same request again, other clock noise: the same depths while r stays on its step
        table t1 = t, t2 = t;
        check(run(t1, c.a, c.b, 0, 0.04, 1).depths == run(t2, c.a, c.b, 0, 0.02, 1).depths, "a reply does not depend on the clock");

        // four users have no numbers yet: those of one user
        t.begin(later);
        check(later.r[3][2] == later.r[0][0] && later.r[0][0] > 0.0f, "nearest numbers for other users and lengths");
        const float at = later.r[0][0];
        t.at(1, 0).add(3, 10*c.a);
        t.begin(later);
        check(later.r[0][0] == at, "one slow round changes nothing");
    }
    check(depth[0] + 0.7 < depth[1], "shallower where a row costs more");

    // a round whose drafts were not judged one by one leaves the counts of its depths alone
    reply seen, unseen;
    const float none[MAX_DRAFT + 1] = { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    unseen.accept(4, 0, none);
    check(unseen.next(2) == seen.next(2) && unseen.correction(4) == seen.correction(4) && unseen.n == 1,
            "drafts without a word of the drafter are not counted");
    std::printf("%s\n", n_failed ? "FAILED" : "PASS");
    return n_failed ? 1 : 0;
}
