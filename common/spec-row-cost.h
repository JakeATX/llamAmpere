#pragma once

// LLAMA_SPEC_ROW_COST=1 (default off): the draft depth of an MTP drafter from the measured time of a round at each depth,
// on this card with this model, instead of from thresholds per model.
//
// With d drafts for every user a round takes t(d) ms and gives user i E_i(d) = 1 + sum of the chances that drafts 1..d
// are kept. All who draft together draft equally deep: the depth with the most sum E_i(d)/t(d) is wanted. t(d) is not a
// straight line: the rows of all users together cross kernel limits, so one more draft can cost much more than the one
// before. Each depth has its own time; a depth not measured yet is guessed from the nearest one. Changing the depth costs
// time too (the check graph changes its shape), so:
//  - a new group starts at the depth the model drafts at without the switch (--spec-draft-n-min-adaptive) and holds a
//    depth for HOLD rounds. It moves only for a gain above MARGIN
//  - the first rounds after a change of depth or of users are not timed
//  - after PROBE_EVERY timed rounds a neighbor depth runs for PROBE_LEN rounds: a time measured in a slow stretch, and
//    the chances of drafts no one has tried of late, do not stay for ever
// One user drafting alone is left to the depth rules without the switch.
//
// What is learned and for how long:
//  - t(d), per number of drafting users and per chat length, from the time between two draft starts, for as long as the
//    server runs. It is published in steps of 4 %, so a depth does not move with the noise of the clock. So the depth of
//    a request, and with it the draws of a seeded request, can depend on what the server ran before
//  - the kept counts and the held depth, per reply, from nothing: no content of an earlier request is in them (#196)
//
// Only the depth changes, and it is chosen from past rounds, never from the draft that is verified next: exact acceptance
// keeps its output law.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace common_spec_row_cost {

constexpr int MAX_DRAFT = 15;
constexpr int MAX_USERS = 64; // more users are not timed
constexpr int N_LEN     = 3;  // longest chat of the round: below 16K, below 64K, above
constexpr int MIN_N     = 16; // rounds before the time of a depth counts
constexpr int SETTLE    = 3;  // a round is timed when it and the two before drafted equally deep
constexpr int FIRST     = 8 ; // rounds of a group before its first choice
constexpr int HOLD      = 32; // rounds a choice is held
constexpr int PROBE_LEN = SETTLE + MIN_N + 3; // rounds at a neighbor depth, enough to time it anew
constexpr int PROBE_EVERY = 384;              // timed rounds between two such looks

constexpr double MARGIN   = 0.03; // gain below which the depth stays: the price of a change and the error of a time
constexpr double GUESS_UP = 0.05; // a depth not measured, to try it: one more draft adds this part of a round ...
constexpr double GUESS_DN = 0.25; // ... one draft less saves this part

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SPEC_ROW_COST");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// the policy needs one MTP block and users who draft equally deep; other drafters keep their depth
inline bool applies(int n_mtp_layers) {
    const char * e = std::getenv("LLAMA_SPEC_EQUAL_DEPTH");
    return enabled() && n_mtp_layers == 1 && (e == nullptr || e[0] != '0');
}

inline int len_band(int64_t n_past) {
    return n_past < 16384 ? 0 : n_past < 65536 ? 1 : 2;
}

// ms of a round by depth
struct cost {
    static constexpr double STEP = 0.04;

    std::array<double, MAX_DRAFT + 1> ms   = {};
    std::array<double, MAX_DRAFT + 1> pub  = {}; // the published time, 0 = not known
    std::array<int,    MAX_DRAFT + 1> n    = {};
    std::array<int,    MAX_DRAFT + 1> slow = {}; // rounds in a row far above the mean
    int age = 0; // timed rounds since a neighbor depth was last looked at

    void add(int d, double t) {
        if (d < 1 || d > MAX_DRAFT || !(t > 0.0)) {
            return;
        }
        if (n[d] > 0 && t > 1.6*ms[d] && ++slow[d] < 8) {
            return; // a graph that was built, a prompt or a pause in between
        }
        if (n[d] == 0 || t < 0.6*ms[d] || slow[d] >= 8) {
            ms[d] = t; // the first round, or the ones before were the exception
            n[d]  = 0;
        }
        age++;
        slow[d] = 0;
        n[d]    = std::min(n[d] + 1, 64);
        ms[d]  += (t - ms[d])/n[d];
        if (n[d] >= MIN_N && (pub[d] == 0.0 || std::fabs(ms[d] - pub[d]) > STEP*pub[d])) {
            pub[d] = ms[d];
        }
    }

    bool known(int d) const { return d >= 1 && d <= MAX_DRAFT && pub[d] > 0.0; }

    // the known times, none above that of a deeper depth: what disturbs a time (a prompt, a graph built) only adds to it,
    // so of two that are out of order the lower one is right
    std::array<double, MAX_DRAFT + 1> curve() const {
        std::array<double, MAX_DRAFT + 1> t = {};
        double low = 0.0;
        for (int d = MAX_DRAFT; d >= 1; --d) {
            if (!known(d)) {
                continue;
            }
            low  = low > 0.0 ? std::min(low, pub[d]) : pub[d];
            t[d] = low;
        }
        return t;
    }
};

// what one reply has seen, and the depth it holds with the others it drafts with
struct reply {
    static constexpr double W = 8.0; // rounds the start values count for

    std::array<double, MAX_DRAFT + 1> kept  = {}; // rounds that kept draft m (1-based)
    std::array<double, MAX_DRAFT + 1> tried = {}; // rounds that kept draft m - 1 and had a draft m
    int n     = 0;
    int depth = 0;     // 0 = none chosen yet
    int wait  = FIRST; // rounds until the next choice

    void accept(int n_draft, int n_kept) {
        n_draft = std::min(n_draft, MAX_DRAFT);
        if (n_draft <= 0) {
            return;
        }
        n_kept = std::min(n_kept, n_draft);
        for (int m = 1; m <= n_draft; ++m) {
            kept[m]  = 0.99*kept[m]  + (m <= n_kept);
            tried[m] = 0.99*tried[m] + (m <= n_kept + 1);
        }
        n++;
    }

    // tokens a round with d drafts. A draft never tried counts as the one before it
    double expected(int d) const {
        double p = 0.75, all = 1.0, e = 1.0;
        for (int m = 1; m <= std::min(d, MAX_DRAFT); ++m) {
            p    = (kept[m] + W*p)/(tried[m] + W);
            all *= p;
            e   += all;
        }
        return e;
    }
};

struct table {
    std::array<std::array<cost, N_LEN>, MAX_USERS> c = {};

    cost & at(int users, int len) { return c[std::clamp(users, 1, MAX_USERS) - 1][len]; }

    std::string summary() const {
        std::string out;
        char buf[96];
        for (int u = 0; u < MAX_USERS; ++u) {
            for (int l = 0; l < N_LEN; ++l) {
                bool first = true;
                for (int d = 1; d <= MAX_DRAFT; ++d) {
                    if (!c[u][l].known(d)) {
                        continue;
                    }
                    if (first) {
                        std::snprintf(buf, sizeof(buf), "%s%d user%s%s:", out.empty() ? "" : "; ", u + 1, u ? "s" : "",
                                l == 0 ? "" : l == 1 ? " 16K+" : " 64K+");
                        out += buf;
                        first = false;
                    }
                    std::snprintf(buf, sizeof(buf), " %d drafts %.2f ms", d, c[u][l].ms[d]);
                    out += buf;
                }
            }
        }
        if (!out.empty()) {
            out += " (ms of a round at each depth, in place of ms a draft)"; // the test scripts look for "ms a draft"
        }
        return out;
    }
};

// the users who draft together: one depth for all, the rounds timed, a neighbor looked at now and then
struct group {
    table t;
    std::vector<reply>   r;     // [n_seq]
    std::vector<uint8_t> users; // [n_seq] who drafts in the round in flight
    int     n_users = 0;
    int     want    = 0;  // depth of the round in flight, 0 = the switch does not act on it
    int64_t t_start = -1; // the round in flight is timed from its draft start to the next one
    int     band    = 0;
    int     depth   = 0;  // drafted
    int     same    = 0;  // rounds in a row drafted that deep by these users
    int     n_rows  = 0;  // target rows since the draft start
    int     probe   = 0;  // neighbor depth that runs, 0 = none
    int     probe_left = 0;
    bool    probe_up   = true;

    void init(size_t n_seq) {
        r.assign(n_seq, {});
        users.assign(n_seq, 0);
    }
    void begin(size_t seq) { r[seq] = {}; }
    void accept(size_t seq, int n_draft, int n_kept) { r[seq].accept(n_draft, n_kept); }
    void rows(int n) { n_rows += n; }
    void cancel() { t_start = -1; } // the round in flight says nothing about its depth

    // A new round: the time of the one before, then the depth of this one.
    //   drafting: [n_seq]; longest: the longest chat among them; base: the depth without the switch
    //   n_max: deepest allowed; min_cap: lowest cap of a drafting user in this round, 0 = none
    // returns the depth for all who draft, 0 = fewer than two draft
    int plan(int64_t now_us, const std::vector<uint8_t> & drafting, int64_t longest, int base, int n_max, int min_cap) {
        const int  n    = (int) std::count(drafting.begin(), drafting.end(), 1);
        const bool stay = drafting == users;
        if (t_start >= 0 && stay && depth > 0 && same >= SETTLE && n_users <= MAX_USERS && n_rows == n_users*(depth + 1)) {
            t.at(n_users, band).add(depth, (double) (now_us - t_start)*1e-3);
        }
        if (!stay) {
            users = drafting;
            same  = 0;
            probe = 0;
        }
        n_users = n;
        n_rows  = 0;
        t_start = now_us;
        band    = len_band(longest);
        if (n < 2) {
            t_start = -1;
            return want = 0;
        }

        // under a cap of the server all draft that deep, so the rounds stay even and can be timed; not below the base
        n_max = std::max(1, std::min(n_max, MAX_DRAFT));
        int cap = n_max;
        if (min_cap > 0) {
            cap = std::min(n_max, std::max(min_cap, base));
        }

        // the reply that has seen the most carries the depth of the group
        const reply * lead = nullptr;
        for (size_t s = 0; s < r.size(); ++s) {
            if (users[s] && r[s].depth > 0 && (lead == nullptr || r[s].n > lead->n)) {
                lead = &r[s];
            }
        }
        int held = std::clamp(lead ? lead->depth : base, 1, cap);
        int wait = lead ? lead->wait - 1 : FIRST;

        cost & c = t.at(n, band);
        int looked = 0;
        if (probe > 0) {
            if (--probe_left <= 0) {
                looked = probe;
                probe  = 0;
                wait   = 0;
            }
        } else if (wait > 0 && lead != nullptr && lead->n >= FIRST && c.known(held) && c.age >= PROBE_EVERY) {
            int d = held + (probe_up ? 1 : -1);
            if (d < 1 || d > cap) {
                d = held + (probe_up ? -1 : 1);
            }
            if (d >= 1 && d <= cap) {
                probe      = d;
                probe_left = PROBE_LEN;
                c.n[d]     = 0; // its time of before is replaced, not averaged with
                c.age      = 0;
            }
        }

        if (wait <= 0) {
            wait = HOLD;
            held = choose(c, held, cap);
            if (looked > 0) {
                if (held == looked) {
                    c.age = PROBE_EVERY - HOLD; // it paid: look further soon
                } else {
                    probe_up = !probe_up;
                }
            }
        }
        for (size_t s = 0; s < r.size(); ++s) {
            if (users[s]) {
                r[s].depth = held;
                r[s].wait  = wait;
            }
        }
        return want = probe > 0 ? std::min(probe, cap) : held;
    }

    // the depth with the most tokens of all users per ms, from the one held
    int choose(const cost & c, int held, int cap) const {
        if (!c.known(held)) {
            return held;
        }
        const auto tm = c.curve();
        const auto tokens = [&](int d) {
            double e = 0.0;
            for (size_t s = 0; s < r.size(); ++s) {
                if (users[s]) {
                    e += r[s].expected(d);
                }
            }
            return e;
        };
        double best = (1.0 + MARGIN)*tokens(held)/tm[held];
        int    to   = held;
        for (int d = 1; d <= cap; ++d) {
            double ms = tm[d];
            if (!c.known(d)) {
                if (d != held - 1 && d != held + 1) {
                    continue;
                }
                ms = tm[held]*(d > held ? 1.0 + GUESS_UP : 1.0 - GUESS_DN);
            }
            if (d != held && tokens(d)/ms > best) {
                best = tokens(d)/ms;
                to   = d;
            }
        }
        return to;
    }

    // after the drafts of a round: the lowest and highest depth among the users
    void drafted(int lo, int hi) {
        const int d = lo == hi ? hi : 0; // unequal depths are several passes, no time of one depth
        same  = d == depth ? same + 1 : 1;
        depth = d;
    }
};

} // namespace common_spec_row_cost
