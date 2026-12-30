#pragma once

// LLAMA_SPEC_ROW_COST=1 (default off): the draft depth of an MTP drafter from what one more draft costs, measured on this
// card with this model, instead of from thresholds per model.
//
// With d drafts for every user a round takes t(d) = a + b d ms and gives k tokens a user. One more draft lowers the time
// a token takes only while
//     chance that it is kept  >  k * r / (1 + r d),   r = b / a.
// For an expert model r is large (Qwen3.6-35B-A3B on an RTX 3090, one user: 0.28 at 3K, 0.42 at 100K), for a dense one
// small.
//
// The chance: what the drafter says about the drafts so far (their probabilities multiplied, as LLAMA_Q4S_PIPESTOP does,
// whose stop is used here), corrected by how often such drafts were kept in this reply, times the mean chance of the next
// position.
//
// What is learned and for how long:
//  - r, per number of drafting users and per chat length, from the time between two draft starts. A reply reads it once,
//    at its start, and it moves in steps of 15 %. So a reply does not depend on the clock while it runs, and the same
//    request drafts the same depths again unless r has moved a whole step
//  - tokens, depth and kept counts, per reply, from nothing: they must not depend on the request before (#196). Users who
//    draft together do so equally deep, by the mean of their floors: there the depth of one depends on the others
// A reply that finds no r yet drafts 2 to 5 deep in turns for its first rounds, so that the next one does.
//
// Only the depth changes, and it is chosen from past rounds and from the drafts already kept, never from the draft that is
// verified next: exact acceptance keeps its output law.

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
constexpr int MAX_USERS = 8;  // more users share the last entry
constexpr int N_LEN     = 3;  // longest chat of the round: below 16K, below 64K, above
constexpr int N_PROBE   = 24; // rounds of a reply without r that take the depths in turns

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

// ms of a round by depth, and the published row cost
struct cost {
    static constexpr double R_MIN = 0.01;
    static constexpr double STEP  = 0.13976; // log(1.15)

    std::array<double, MAX_DRAFT + 1> ms   = {};
    std::array<int,    MAX_DRAFT + 1> n    = {};
    std::array<int,    MAX_DRAFT + 1> slow = {}; // rounds in a row far above the mean
    int level = -1;                              // r = R_MIN * 1.15^level, -1 = not known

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
    }

    // straight line through the depths seen at least four times
    bool fit(double & a, double & b) const {
        double w = 0, sd = 0, st = 0, sdd = 0, sdt = 0;
        int    depths = 0;
        for (int d = 1; d <= MAX_DRAFT; ++d) {
            if (n[d] < 4) {
                continue;
            }
            const double c = std::min(n[d], 32);
            w   += c;
            sd  += c*d;
            st  += c*ms[d];
            sdd += c*d*d;
            sdt += c*d*ms[d];
            depths++;
        }
        const double var = depths >= 2 ? sdd/w - sd/w*sd/w : 0.0;
        if (w < 16 || var < 0.05) {
            return false;
        }
        b = (sdt/w - sd/w*st/w)/var;
        a = st/w - b*sd/w;
        return a > 0.0;
    }

    // called when a reply starts: moves r once it is most of a step away
    void publish() {
        double a, b;
        if (!fit(a, b)) {
            return;
        }
        const double x = std::log(std::clamp(b/a, R_MIN, 1.0)/R_MIN)/STEP;
        if (level < 0 || std::fabs(x - level) > 0.75) {
            level = (int) std::lround(x);
        }
    }

    double r() const { return R_MIN*std::exp(STEP*level); }
};

// what one reply has seen
struct reply {
    static constexpr double W = 8.0; // rounds the start values count for

    std::array<std::array<float, N_LEN>, MAX_USERS> r = {}; // as read at the start, 0 = not known
    double rounds = W, tokens = W*2.6, drafts = W*3.0;
    std::array<double, MAX_DRAFT + 1> kept  = {}; // rounds that kept draft m (1-based)
    std::array<double, MAX_DRAFT + 1> said  = {}; // what the drafter's probabilities said about it
    std::array<double, MAX_DRAFT + 1> tried = {}; // rounds that kept draft m - 1 and had a draft m
    int n = 0;

    // surv[m] < 0: the drafter said nothing about draft m, it does not count
    void accept(int n_draft, int n_kept, const float * surv) {
        n_draft = std::min(n_draft, MAX_DRAFT);
        if (n_draft <= 0) {
            return;
        }
        n_kept = std::min(n_kept, n_draft);
        rounds = 0.98*rounds + 1;
        tokens = 0.98*tokens + 1 + n_kept;
        drafts = 0.98*drafts + n_draft;
        for (int m = 1; m <= MAX_DRAFT; ++m) {
            kept[m] *= 0.99;
            said[m] *= 0.99;
            tried[m] *= 0.99;
            if (m <= n_draft && surv[m] >= 0.0f) {
                kept[m] += m <= n_kept;
                said[m] += surv[m];
                tried[m] += m <= n_kept + 1;
            }
        }
        n++;
    }

    // mean chance that draft m is kept once draft m - 1 was
    double next(int m) const {
        double p = 0.75;
        for (int i = 1; i <= std::min(m, MAX_DRAFT); ++i) {
            p = (kept[i] + W*p)/(tried[i] + W);
        }
        return p;
    }

    // kept over said for the first m drafts together
    double correction(int m) const {
        return std::clamp((kept[m] + W)/(said[m] + W), 0.5, 1.5);
    }

    // the least product of probabilities after m drafts with which draft m + 1 pays, 0 = no r yet
    float floor(int m, int users, int len) const {
        const double c = r[std::clamp(users, 1, MAX_USERS) - 1][len];
        if (c <= 0.0 || m < 1 || m >= MAX_DRAFT) {
            return 0.0f;
        }
        const double need = tokens/rounds*c/(1.0 + c*drafts/rounds);
        return (float) std::clamp(need/(next(m + 1)*correction(m)), 0.0, 1.0);
    }
};

struct table {
    std::array<std::array<cost, N_LEN>, MAX_USERS> c = {};

    cost & at(int users, int len) { return c[std::clamp(users, 1, MAX_USERS) - 1][len]; }

    // r for every number of users and length; one not measured yet is taken from the nearest length, then from the next
    // number of users
    void begin(reply & q) {
        q = {};
        for (auto & u : c) {
            for (auto & x : u) {
                x.publish();
            }
        }
        for (int u = 0; u < MAX_USERS; ++u) {
            for (int l = 0; l < N_LEN; ++l) {
                int best = 1000;
                for (int v = 0; v < MAX_USERS; ++v) {
                    for (int k = 0; k < N_LEN; ++k) {
                        const int far = 4*std::abs(u - v) + std::abs(l - k);
                        if (c[v][k].level >= 0 && far < best) {
                            best = far;
                            q.r[u][l] = (float) c[v][k].r();
                        }
                    }
                }
            }
        }
    }

    std::string summary() const {
        std::string out;
        char buf[96];
        for (int u = 0; u < MAX_USERS; ++u) {
            for (int l = 0; l < N_LEN; ++l) {
                double a, b;
                if (c[u][l].fit(a, b)) {
                    std::snprintf(buf, sizeof(buf), "%s%d user%s%s %.2f + %.2f ms a draft", out.empty() ? "" : ", ",
                            u + 1, u ? "s" : "", l == 0 ? "" : l == 1 ? " 16K+" : " 64K+", a, b);
                    out += buf;
                }
            }
        }
        return out;
    }
};

} // namespace common_spec_row_cost
