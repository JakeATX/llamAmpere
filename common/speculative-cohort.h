#pragma once

// Fixed-width multi-user draft cohort (LLAMA_SPEC_COHORT, default off until gated).
//
// With two or more generating slots the server verifies every slot in one target batch. A target whose memory splits
// that batch by sequence (recurrent / hybrid memory, or one KV stream per sequence: llama_batch_allocr::split_equal)
// advances all sequences by the shortest remaining row count per ubatch, so every distinct verify width in the batch
// costs one more ubatch: one more full pass over the weights and one more expert-load union. The MTP drafter already
// drafts every sequence to the round's deepest cap ([PARW] equal depth), but the widths that reach the verify batch can
// still differ: a slot near its n_predict / context end, a slot that reuses a partial draft or does not draft this round.
//
// The cohort step picks one shared width W for the round and truncates every fresh draft to min(own, W), so the round
// runs as few ubatches as it should. Truncating is exact only if W does not depend on the drafted tokens: the p/q test
// needs every token drawn from its q. The length that came out does depend on them (an end token, a token the grammar
// refuses, a confidence stop), so a fresh draft enters with the depth asked for before drafting (planned_width) and the
// widths that differ by such a stop are not evened out. The depth controller is fed the verified width.
//
// W maximises expected committed tokens per unit of verify cost:
//     E(W)    = sum_i (1 + sum_{k < w_i(W)} prod_{j <= k} p_i[j])          w_i(W) = cut_i ? max(1, min(own_i, W)) : own_i
//     cost(W) = pass_cost * passes(W) + row_cost * rows(W)                  rows(W) = sum_i (1 + w_i(W))
//     passes  = max(number of distinct (1 + w_i(W)), ceil(rows / n_ubatch))
// over W in {1} U {own_i}; the uncut round wins ties and any gain below LLAMA_SPEC_COHORT_HYST (2%).
// pass_cost is 1 (one weight pass); row_cost (LLAMA_SPEC_COHORT_ROW_COST, 0.03 of a pass per verify row) is an
// estimate for MoE decode at small widths and is meant to be calibrated on the card.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace spec_cohort {

struct cfg {
    bool   enabled   = false;
    int    even      = -1;    // LLAMA_SPEC_USERS_EVEN: one width for all fresh drafts, see choose_even(); -1 = not set: on for a model without experts
    double row_cost  = 0.03;  // cost of one verify row, in weight passes
    double hyst      = 0.02;  // relative score gain needed to cut
    double p_default = 0.80;  // acceptance at a position with no history

    static double env_f(const char * name, double def, double lo, double hi) {
        const char * e = std::getenv(name);
        if (e == nullptr || *e == '\0') {
            return def;
        }
        char * end = nullptr;
        const double v = std::strtod(e, &end);
        if (end == e || !(v >= lo && v <= hi)) {
            return def;
        }
        return v;
    }

    static const cfg & get() {
        static const cfg c = [] {
            cfg r;
            const char * e = std::getenv("LLAMA_SPEC_COHORT");
            r.enabled  = e != nullptr && e[0] != '\0' && e[0] != '0';
            const char * ev = std::getenv("LLAMA_SPEC_USERS_EVEN");
            r.even     = ev == nullptr || *ev == '\0' ? -1 : std::atoi(ev) != 0;
            r.row_cost = env_f("LLAMA_SPEC_COHORT_ROW_COST", r.row_cost, 0.0, 10.0);
            r.hyst     = env_f("LLAMA_SPEC_COHORT_HYST",     r.hyst,     0.0, 1.0);
            return r;
        }();
        return c;
    }
};

struct member {
    int32_t             width = 0;     // draft rows of this slot (the sampled row is not counted); a fresh draft: planned_width()
    bool                cut   = false; // the draft may be truncated this round (a fresh, plain chain draft)
    std::vector<double> p;             // conditional acceptance per draft position (EWMA); missing entries = p_default
};

struct plan {
    int32_t width   = -1;    // shared width W (-1 = no change)
    int32_t passes0 = 0;     // ubatches of the uncut round
    int32_t passes  = 0;     // ubatches with W applied
    double  score0  = 0.0;   // tokens per cost, uncut
    double  score   = 0.0;   // tokens per cost, with W
    bool    changed = false; // at least one draft gets shorter
};

// width of a fresh draft for choose(): the depth asked for before drafting, never the length that came out
static inline int32_t planned_width(int32_t n_drafted, int32_t n_requested, int32_t n_max) {
    return n_drafted > 0 ? std::max<int32_t>(1, std::min(n_requested, n_max)) : 0;
}

// a cut draft keeps at least one row: the drafter ran for it this round and expects its accept() (a draft emptied after
// draft() would skip that call), so the cohort never turns a drafting slot into a plain step
static inline int32_t eff_width(const member & m, int32_t w) {
    if (!m.cut || m.width <= 0) {
        return m.width;
    }
    return std::max<int32_t>(1, std::min(m.width, w));
}

static inline double expected_tokens(const member & m, int32_t w, double p_default) {
    double e = 1.0, prod = 1.0;
    for (int32_t k = 0; k < w; ++k) {
        const double pk = k < (int32_t) m.p.size() ? m.p[k] : p_default;
        prod *= std::min(1.0, std::max(0.0, pk));
        e += prod;
    }
    return e;
}

// ubatches split_equal makes for these per-sequence row counts (all sequences in one split group)
static inline int32_t count_passes(const std::vector<int32_t> & rows, int32_t n_ubatch) {
    std::vector<int32_t> r(rows);
    std::sort(r.begin(), r.end());
    const int32_t distinct = (int32_t) (std::unique(r.begin(), r.end()) - r.begin());
    int64_t total = 0;
    for (const int32_t x : rows) {
        total += x;
    }
    const int32_t by_size = n_ubatch > 0 ? (int32_t) ((total + n_ubatch - 1) / n_ubatch) : 1;
    return std::max(distinct, by_size);
}

static inline double score_at(const std::vector<member> & ms, int32_t w, bool uncut, int32_t n_ubatch,
        const cfg & c, int32_t * passes_out) {
    std::vector<int32_t> rows;
    rows.reserve(ms.size());
    double e = 0.0;
    int64_t n_rows = 0;
    for (const member & m : ms) {
        const int32_t wi = uncut ? m.width : eff_width(m, w);
        rows.push_back(1 + wi);
        n_rows += 1 + wi;
        e += expected_tokens(m, wi, c.p_default);
    }
    const int32_t passes = count_passes(rows, n_ubatch);
    if (passes_out) {
        *passes_out = passes;
    }
    const double cost = (double) passes + c.row_cost * (double) n_rows;
    return cost > 0.0 ? e / cost : 0.0;
}

// one shared width for the round; members with cut == false keep their width and still count
static inline plan choose(const std::vector<member> & ms, int32_t n_ubatch, const cfg & c = cfg::get()) {
    plan r;
    if (ms.size() < 2) {
        return r;
    }
    bool any_cut = false;
    for (const member & m : ms) {
        any_cut = any_cut || (m.cut && m.width > 0);
    }
    r.score0 = score_at(ms, 0, true, n_ubatch, c, &r.passes0);
    r.score  = r.score0;
    r.passes = r.passes0;
    if (!any_cut || r.passes0 <= 1) {
        return r; // nothing to cut, or the round is one ubatch already
    }

    std::vector<int32_t> cand{1};
    for (const member & m : ms) {
        cand.push_back(m.width);
    }
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());

    int32_t best_w = -1;
    double  best_s = r.score0 * (1.0 + c.hyst);
    int32_t best_p = r.passes0;
    // widest first: at equal score the wider round wins (more verified tokens for the same passes)
    for (auto it = cand.rbegin(); it != cand.rend(); ++it) {
        int32_t p = 0;
        const double s = score_at(ms, *it, false, n_ubatch, c, &p);
        if (s > best_s) {
            best_s = s;
            best_w = *it;
            best_p = p;
        }
    }
    if (best_w < 0) {
        return r;
    }
    for (const member & m : ms) {
        if (eff_width(m, best_w) < m.width) {
            r.changed = true;
            break;
        }
    }
    if (!r.changed) {
        return r;
    }
    r.width  = best_w;
    r.score  = best_s;
    r.passes = best_p;
    return r;
}

// LLAMA_SPEC_USERS_EVEN: every fresh draft is cut to the shortest fresh draft of the round, so no user adds a pass by
// being short (reply or context limit, end token). No score and no acceptance history. A slot without a draft (limit 0)
// cannot be lengthened and does not set the width. width of a member = rows it drafted, not planned_width(): a prefix
// that stops where another user's draft stops, or where its own end token is, depends on no token it drops.
// A round is left alone when the cut would not save a pass.
static inline plan choose_even(const std::vector<member> & ms, int32_t n_ubatch) {
    plan r;
    if (ms.size() < 2) {
        return r;
    }
    int32_t w = INT32_MAX;
    std::vector<int32_t> rows0;
    for (const member & m : ms) {
        rows0.push_back(1 + m.width);
        if (m.cut && m.width > 0) {
            w = std::min(w, m.width);
        }
    }
    r.passes0 = count_passes(rows0, n_ubatch);
    r.passes  = r.passes0;
    if (w == INT32_MAX) {
        return r;
    }
    std::vector<int32_t> rows;
    for (const member & m : ms) {
        rows.push_back(1 + eff_width(m, w));
    }
    const int32_t passes = count_passes(rows, n_ubatch);
    if (passes >= r.passes0) {
        return r;
    }
    r.width   = w;
    r.passes  = passes;
    r.changed = true;
    return r;
}

} // namespace spec_cohort
