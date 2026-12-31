// decision rule of LLAMA_SPEC_VGRAPH_WIDE=2 (common/speculative-wide-cost.h), pure CPU

#include "speculative-wide-cost.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static bool trying(const common_spec_wide_cost & t) {
    return t.phase == common_spec_wide_cost::TRIAL_OFF || t.phase == common_spec_wide_cost::TRIAL_ON;
}

// run a whole trial; every `every`-th check of the off arm pays `build` on top of us_off
static common_spec_wide_cost trial(int us_off, int build, int every, int us_on) {
    common_spec_wide_cost t;
    t.start();
    int n[2] = { 0, 0 };
    while (trying(t)) {
        const bool on = t.phase == common_spec_wide_cost::TRIAL_ON;
        CHECK(t.wide_on() == on);
        ++n[on];
        t.observe(32, on ? us_on : us_off + (n[0] % every == 0 ? build : 0));
    }
    CHECK(n[0] == common_spec_wide_cost::n_trial + 1 && n[1] == n[0]); // the first of each arm is left out
    return t;
}

int main() {
    {
        common_spec_wide_cost t; // not started: nothing happens
        CHECK(!t.observe(32, 1000) && !t.wide_on());
    }
    // building costs a quarter of the mean check: kept
    CHECK(trial(20000, 15000, 3, 20000).phase == common_spec_wide_cost::KEPT);
    // long checks where building hardly shows: dropped
    CHECK(trial(60000, 4000, 4, 60000).phase == common_spec_wide_cost::DROPPED);
    // slower with kept graphs: dropped
    CHECK(trial(20000, 0, 1, 21000).phase == common_spec_wide_cost::DROPPED);
    {
        // the two arms have another mix of widths, same time per width: no saving
        common_spec_wide_cost t;
        t.start();
        for (int i = 0; trying(t); ++i) {
            const bool w16 = t.wide_on() ? i % 4 == 0 : i % 4 != 0;
            t.observe(w16 ? 16 : 32, w16 ? 40000 : 20000);
        }
        CHECK(t.phase == common_spec_wide_cost::DROPPED && t.saving == 0.0);
        // the answer is final
        CHECK(!t.observe(32, 1) && !t.wide_on());
    }
    {
        // one stalled check in the off arm does not buy the graphs; other row counts do not count
        common_spec_wide_cost t;
        t.start();
        CHECK(!t.observe(8, 1000) && !t.observe(17, 1000) && !t.observe(32, 0) && t.n_seen == 0);
        t.observe(32, 20000);
        t.observe(32, 2000000);
        while (trying(t)) {
            t.observe(32, 20000);
        }
        CHECK(t.phase == common_spec_wide_cost::DROPPED);
    }
    {
        // a long file first, then a short one: every check gets cheaper halfway, the graphs have no part in it
        common_spec_wide_cost t;
        t.start();
        for (int i = 0; trying(t); ++i) {
            t.observe(32, i < common_spec_wide_cost::n_trial ? 60000 : 20000);
        }
        CHECK(t.phase == common_spec_wide_cost::DROPPED);
    }
    printf("OK\n");
    return 0;
}
