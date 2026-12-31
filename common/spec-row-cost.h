#pragma once

// LLAMA_SPEC_ROW_COST=1 (default off): the draft depth of an MTP drafter from the measured time of a round at each depth,
// on this card with this model, instead of from thresholds per model.
//
// With d drafts for every user a round takes t(d) ms and gives E(d) = 1 + sum of the chances that drafts 1..d are kept.
// The depth with the most E(d)/t(d) is wanted. t(d) is not a straight line: the rows of all users together cross kernel
// limits, so one more draft can cost much more than the one before. Each depth has its own time; a depth not measured yet
// is guessed from the nearest one. Changing the depth costs time too (the check graph changes its shape), so:
//  - a reply starts at the depth the model drafts at without the switch (--spec-draft-n-min-adaptive) and holds a depth
//    for HOLD rounds. It moves only for a gain above MARGIN
//  - the first rounds after a change of depth are not timed
//
// What is learned and for how long:
//  - t(d), per number of drafting users and per chat length, from the time between two draft starts, for as long as the
//    server runs. It is published in steps of 4 %, so a depth does not move with the noise of the clock
//  - the kept counts, per reply, from nothing: they must not depend on the request before (#196). Users who draft together
//    do so equally deep, at the mean of their depths: there the depth of one depends on the others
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

namespace common_spec_row_cost {

constexpr int MAX_DRAFT = 15;
constexpr int MAX_USERS = 8;  // more users share the last entry
constexpr int N_LEN     = 3;  // longest chat of the round: below 16K, below 64K, above
constexpr int MIN_N     = 16; // rounds before the time of a depth counts
constexpr int SETTLE    = 3;  // a round is timed when it and the two before drafted equally deep
constexpr int FIRST     = 8 ; // rounds of a reply before its first choice
constexpr int HOLD      = 32; // rounds a choice is held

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

// what one reply has seen, and the depth it holds
struct reply {
    static constexpr double W = 8.0; // rounds the start values count for

    std::array<double, MAX_DRAFT + 1> kept  = {}; // rounds that kept draft m (1-based)
    std::array<double, MAX_DRAFT + 1> tried = {}; // rounds that kept draft m - 1 and had a draft m
    int n     = 0;
    int depth = 0;     // 0 = none chosen yet
    int next_choice = FIRST;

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

    // the depth of the next round. base = the depth without the switch, cap = the deepest allowed
    int choose(const cost & c, int base, int cap) {
        if (depth <= 0) {
            depth = std::clamp(base, 1, std::max(1, std::min(cap, MAX_DRAFT)));
        }
        if (n < next_choice) {
            return depth;
        }
        next_choice = n + HOLD;
        if (!c.known(depth)) {
            return depth;
        }
        const auto t = c.curve();
        double best = (1.0 + MARGIN)*expected(depth)/t[depth];
        int    to   = depth;
        for (int d = 1; d <= std::min(cap, MAX_DRAFT); ++d) {
            double ms = t[d];
            if (!c.known(d)) {
                if (d != depth - 1 && d != depth + 1) {
                    continue;
                }
                ms = t[depth]*(d > depth ? 1.0 + GUESS_UP : 1.0 - GUESS_DN);
            }
            if (d != depth && expected(d)/ms > best) {
                best = expected(d)/ms;
                to   = d;
            }
        }
        depth = to;
        return depth;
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

} // namespace common_spec_row_cost
