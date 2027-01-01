// common/spec-users-depth.h without a model: the depth cap of users who draft together

#include "spec-users-depth.h"
#include "speculative-adaptive.h"

#include <cstdio>
#include <vector>

using namespace common_spec_users_depth;

static int n_failed = 0;

static void check(bool ok, const char * what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    n_failed += !ok;
}

struct params {
    bool    drafting;
    int32_t n_max;
    int32_t n_min;
};

using dparams = std::vector<params>;

int main() {
    // configure(own_mtp_layers, user_n_max, legacy, env, n_min_adaptive)
    check(configure(true,  false, false, nullptr, 2) == 3, "default cap 3");
    check(configure(true,  false, false, "",      2) == 3, "empty value = default");
    check(configure(true,  false, false, "5",     2) == 5, "the value is the cap");
    check(configure(true,  false, false, nullptr, 4) == 4, "a higher --spec-draft-n-min-adaptive raises the cap");
    check(configure(true,  false, false, "0",     4) == 0, "0 = off, also with a high n-min-adaptive");
    check(configure(false, false, false, nullptr, 2) == 0, "a separate drafter keeps its depth");
    check(configure(true,  true,  false, "3",     2) == 0, "--spec-draft-n-max given: off");
    check(configure(true,  false, true,  nullptr, 2) == 0, "LLAMA_DEFAULTS=legacy: off");

    round r;
    const auto same = [](const dparams & a, const dparams & b) {
        bool ok = a.size() == b.size();
        for (size_t s = 0; ok && s < a.size(); ++s) {
            ok = a[s].n_max == b[s].n_max;
        }
        return ok;
    };

    const dparams two = {{true, -1, -1}, {true, 40, -1}, {false, 9, -1}, {true, 2, -1}};
    dparams d = two;
    r.begin(d, 3, false, 0);
    check(r.cap == 3 && d[0].n_max == 3 && d[1].n_max == 3, "2 or more drafting: none deeper than 3");
    check(d[2].n_max == 9 && d[3].n_max == 2, "who does not draft and a lower context bound stay");
    r.end(d);
    check(same(d, two), "the server's values are back after the round");

    // one user drafts alone on a server with 4 slots
    const dparams one = {{false, -1, -1}, {true, -1, -1}, {false, -1, -1}, {false, -1, -1}};
    d = one;
    r.begin(d, 3, false, 0);
    check(r.cap == 0 && same(d, one) && !r.holds(7), "one user of -np 4: nothing changes");
    r.end(d);
    check(same(d, one), "one user: nothing to give back");

    d = two;
    r.begin(d, 3, true, 0);
    check(r.cap == 0 && same(d, two), "LLAMA_SPEC_ROW_COST decides: no cap");
    r.begin(d, 0, false, 0);
    check(r.cap == 0 && same(d, two), "off: no cap");

    d = {{true, -1, 5}, {true, -1, -1}};
    r.begin(d, 3, false, 0);
    check(d[0].n_max == 5 && d[1].n_max == 3, "no user is capped below its n_min");
    d = {{true, -1, -1}, {true, -1, -1}};
    r.begin(d, 3, false, 4);
    check(d[0].n_max == 4 && d[1].n_max == 4, "nor below the n_min of a fixed-depth drafter");

    // a deep user joins others, then drafts alone again: join and leave in the middle of a reply
    common_speculative_adaptive ctrl;
    ctrl.reset(7, 2);
    const auto run = [&](int users, int rounds, bool kept_all) {
        int deepest = 0;
        for (int i = 0; i < rounds; ++i) {
            dparams p(4, {false, -1, -1});
            for (int u = 0; u < users; ++u) {
                p[u].drafting = true;
            }
            r.begin(p, 3, false, 0);
            const int n = p[0].n_max > 0 && p[0].n_max < ctrl.n_cur ? p[0].n_max : ctrl.n_cur;
            deepest = n > deepest ? n : deepest;
            if (!r.holds(ctrl.n_cur)) {
                ctrl.update(n, kept_all ? n : 0, 7, 2);
            }
            r.end(p);
        }
        return deepest;
    };
    run(1, 100, true);
    check(ctrl.n_cur == 7, "alone: up to 7");
    check(run(3, 200, true)  == 3 && ctrl.n_cur == 7, "capped rounds, all kept: drafts 3, its own depth stays");
    check(run(3, 200, false) == 3 && ctrl.n_cur == 7, "capped rounds, none kept: its own depth stays");
    check(run(1, 1, true) == 7, "alone again: the depth it had");

    ctrl.reset(7, 2);
    check(run(2, 200, true) == 3 && ctrl.n_cur == 4, "a new user learns at most one step above the cap");

    std::printf("%d failed\n", n_failed);
    return n_failed ? 1 : 0;
}
