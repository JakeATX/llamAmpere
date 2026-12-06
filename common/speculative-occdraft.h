#pragma once

// Occupancy-scaled draft counts (LLAMA_SPEC_OCCDRAFT=1, default off): with several sequences drafting in one round, each
// sequence keeps token i while conf(< i) x qmax(i) stays above max(FLOOR, THETA x busy / slots), at least MIN tokens.
// conf(< i) = product of the drafter's probabilities of the tokens before i, qmax(i) = the largest probability of row i.
// busy = sequences drafting this round, slots = the server's parallel slots. A full server raises the bar (every extra
// verify row competes with the other users' rows); a lightly used one drafts deeper.
// Exactness: the decision on token i depends on tokens < i and row i's distribution only, never on the token drawn at i
// (the same pre-draw rule as LLAMA_DSPARK_STOP / CONF_STOP). A stop that looked at q(x_i) would bias the output under the
// min(1, p/q) verify: a dropped token is replaced by a fresh draw from p, which the residual step does not account for.
// In equal mode a sequence's length also depends on the other sequences' drafts, which are independent of its own draws.
//
// Lengths: on this tree the verify of a hybrid target splits a batch with unequal draft lengths into one ubatch per
// length (one weight pass each), so the default keeps every sequence at the round's longest kept length (equal mode:
// the round depth follows the most confident sequence). LLAMA_SPEC_OCCDRAFT_RAGGED=1 keeps each sequence's own length,
// for a build whose verify takes ragged ubatches.
//
// Knobs: LLAMA_SPEC_OCCDRAFT_THETA (0.4, ESTIMATE), _FLOOR (0.05), _MIN (2), _MIN_BUSY (2: one drafting sequence is
// left alone).

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

struct common_spec_occdraft_params {
    bool    on       = false;
    bool    ragged   = false;
    double  theta    = 0.4;
    double  floor_p  = 0.05;
    int32_t min_keep = 2;
    int32_t min_busy = 2;

    static bool flag(const char * name) {
        const char * s = std::getenv(name);
        return s != nullptr && (std::strcmp(s, "1") == 0 || std::strcmp(s, "on") == 0 || std::strcmp(s, "true") == 0);
    }

    static double num(const char * name, double def, double lo, double hi) {
        const char * s = std::getenv(name);
        if (s == nullptr || s[0] == '\0') {
            return def;
        }
        char * end = nullptr;
        const double v = std::strtod(s, &end);
        return end == s ? def : std::max(lo, std::min(hi, v));
    }

    static common_spec_occdraft_params from_env() {
        common_spec_occdraft_params p;
        p.on = flag("LLAMA_SPEC_OCCDRAFT");
        if (!p.on) {
            return p;
        }
        p.ragged   = flag("LLAMA_SPEC_OCCDRAFT_RAGGED");
        p.theta    = num("LLAMA_SPEC_OCCDRAFT_THETA", p.theta, 0.0, 1.0);
        p.floor_p  = num("LLAMA_SPEC_OCCDRAFT_FLOOR", p.floor_p, 0.0, 1.0);
        p.min_keep = (int32_t) num("LLAMA_SPEC_OCCDRAFT_MIN", p.min_keep, 1, 64);
        p.min_busy = (int32_t) num("LLAMA_SPEC_OCCDRAFT_MIN_BUSY", p.min_busy, 1, 1024);
        return p;
    }

    double threshold(int32_t busy, int32_t slots) const {
        const double occ = slots > 0 ? (double) busy / (double) slots : 1.0;
        return std::max(floor_p, theta * occ);
    }
};

// tokens of one draft to keep: q[i] = the drafter's probability of its drawn token i, qmax[i] = the largest probability of
// row i (< 0 in either = not recorded: the draft is kept whole). Token i is kept while conf(< i) x qmax[i] > thr (pre-draw).
inline int32_t common_spec_occdraft_keep(const std::vector<double> & q, const std::vector<double> & qmax, double thr,
        int32_t min_keep) {
    const int32_t n = (int32_t) q.size();
    if ((int32_t) qmax.size() != n) {
        return n;
    }
    double conf = 1.0; // product of q over the kept tokens before i
    int32_t keep = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (q[i] < 0.0 || qmax[i] < 0.0) {
            return n;
        }
        if (i >= min_keep && conf * qmax[i] <= thr) {
            break;
        }
        keep = i + 1;
        conf *= q[i];
    }
    return std::max(std::min(min_keep, n), keep);
}

// per-sequence kept lengths for one round: len[s] = drafted tokens (0 = not drafting), keep[s] = the rule's count;
// equal mode lifts every drafting sequence to the round's longest kept length (bounded by its own draft)
inline std::vector<int32_t> common_spec_occdraft_lengths(const common_spec_occdraft_params & p,
        const std::vector<int32_t> & len, const std::vector<int32_t> & keep) {
    std::vector<int32_t> out(len);
    if (p.ragged) {
        for (size_t s = 0; s < len.size(); ++s) {
            out[s] = std::min(len[s], keep[s]);
        }
        return out;
    }
    int32_t lmax = 0;
    for (size_t s = 0; s < len.size(); ++s) {
        if (len[s] > 0) {
            lmax = std::max(lmax, std::min(len[s], keep[s]));
        }
    }
    for (size_t s = 0; s < len.size(); ++s) {
        out[s] = std::min(len[s], lmax);
    }
    return out;
}
