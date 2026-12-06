#pragma once

// Lookup confidence (LLAMA_SPEC_LOOKCONF=1, default off): a calibrated per-window confidence for the copy lookup that
// decides copy-first rounds, plus (LLAMA_SPEC_LOOKCONF_BRANCH=1, default off, needs LOOKCONF) the copy chain scored as
// a second branch beside the model drafter's block.
//
// Lookup: the earlier occurrence of the last tokens (id_last included) is searched with three key windows, 8, 4 and 2
// tokens: the most recent occurrence whose backward match is >= 8 tokens, else >= 4, else >= 2. The window that matched
// names the estimator. The chain is read from the virtual stream hist ++ id_last ++ chain, so a match that runs into its
// own continuation keeps repeating (periodic text).
//
// Confidence: per window, a decayed geometric estimate of P(the next chain token is the committed one | the ones before
// it were): hits / trials with a prior (prior rate x PRIOR_N pseudo trials) and a clamp [C_LO, C_HI]. Every round's chain
// is scored against the tokens committed afterwards, on copy rounds and drafter rounds alike (shadow scoring), so the
// estimate does not depend on which rounds copied. A backward match longer than the window lowers the miss rate by
// BONUS per doubling of len / window (long-match bonus).
//
// Copy-first: a round verifies the chain instead of the drafter's block when the confidence is >= THETA (0.96). The span
// is the longest W <= cap with conf^W >= FLOOR (the chain's whole-span hit chance stays above FLOOR).
//
// Branch: after the drafter drafted, the chain and the block are compared from the first position where they differ (k):
// the drafter suffix is worth kd * sum_j prod_{i<=j} p_i (p = the drafter's own probability of its token when it recorded
// one, else its measured per-token rate; kd = measured accepted / predicted, decayed), the copy suffix sum_m conf^m minus
// ROWK per verify row beyond the block's (W picked to maximise that).
// When the copy suffix is worth more (x MARGIN), the draft becomes block[0, k) ++ chain[k, k + W): k > 0 is a lookup tail
// after a shortened block (its rows are id-match rows, as the copy tail), k = 0 a copy-first span.
//
// Neither path changes the verify: copy positions are point-mass (id match) rows, so the output law is the target's.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

struct common_spec_lookconf_params {
    static constexpr int32_t NWIN        = 3;
    static constexpr int32_t KEYS[NWIN]  = { 8, 4, 2 };
    static constexpr int32_t BACK_MAX    = 64;   // backward match measured up to this many tokens
    static constexpr int32_t VISIT_MAX   = 8192; // positions visited per lookup (bounds the cost on frequent tokens)
    static constexpr int32_t SCORE_MAX   = 16;   // chain tokens kept for shadow scoring

    bool   on       = false; // LLAMA_SPEC_LOOKCONF
    bool   branch   = false; // LLAMA_SPEC_LOOKCONF_BRANCH
    bool   src_all  = true;  // LLAMA_SPEC_LOOKCONF_SRC=prompt: only the request prompt is a source
    double theta    = 0.96;  // LLAMA_SPEC_LOOKCONF_FIRST: per-token confidence that makes a copy-first round
    double floor_p  = 0.25;  // LLAMA_SPEC_LOOKCONF_FLOOR: lowest whole-span hit chance of a copy-first span
    double decay    = 0.98;  // LLAMA_SPEC_LOOKCONF_DECAY: per scored proposal
    double prior_n  = 4.0;   // LLAMA_SPEC_LOOKCONF_PRIOR_N: pseudo trials of the prior
    double bonus    = 0.7;   // LLAMA_SPEC_LOOKCONF_BONUS: miss-rate factor per doubling of match length over the window
    double margin   = 1.0;   // LLAMA_SPEC_LOOKCONF_MARGIN: the copy branch must be worth margin x the drafter suffix
    double row_k    = 0.15;  // LLAMA_SPEC_LOOKCONF_ROWK: tokens a branch must earn per verify row beyond the block's (ESTIMATE)
    int32_t cap        = 32; // LLAMA_SPEC_LOOKCONF_CAP: copy-first span cap the flag turns on (server, auto copy-first)
    int32_t branch_max = 7;  // LLAMA_SPEC_LOOKCONF_BRANCH_MAX: longest branched draft (block prefix + chain; 7 = 8 rows)
    double prior[NWIN] = { 0.7, 0.5, 0.3 };

    static constexpr double C_LO = 0.02;
    static constexpr double C_HI = 0.995;

    static bool env_flag(const char * name) {
        const char * s = std::getenv(name);
        if (s == nullptr || s[0] == '\0') {
            return false;
        }
        return std::strcmp(s, "1") == 0 || std::strcmp(s, "on") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "yes") == 0;
    }

    static double env_num(const char * name, double def, double lo, double hi) {
        const char * s = std::getenv(name);
        if (s == nullptr || s[0] == '\0') {
            return def;
        }
        char * end = nullptr;
        const double v = std::strtod(s, &end);
        return end == s ? def : std::max(lo, std::min(hi, v));
    }

    static bool enabled() { return env_flag("LLAMA_SPEC_LOOKCONF"); }

    static common_spec_lookconf_params from_env() {
        common_spec_lookconf_params p;
        p.on = enabled();
        if (!p.on) {
            return p;
        }
        p.branch     = env_flag("LLAMA_SPEC_LOOKCONF_BRANCH");
        const char * src = std::getenv("LLAMA_SPEC_LOOKCONF_SRC");
        p.src_all    = !(src != nullptr && std::strcmp(src, "prompt") == 0);
        p.theta      = env_num("LLAMA_SPEC_LOOKCONF_FIRST",   p.theta,   0.5, 1.0);
        p.floor_p    = env_num("LLAMA_SPEC_LOOKCONF_FLOOR",   p.floor_p, 0.01, 0.99);
        p.decay      = env_num("LLAMA_SPEC_LOOKCONF_DECAY",   p.decay,   0.5, 1.0);
        p.prior_n    = env_num("LLAMA_SPEC_LOOKCONF_PRIOR_N", p.prior_n, 0.0, 1000.0);
        p.bonus      = env_num("LLAMA_SPEC_LOOKCONF_BONUS",   p.bonus,   0.0, 1.0);
        p.margin     = env_num("LLAMA_SPEC_LOOKCONF_MARGIN",  p.margin,  0.1, 10.0);
        p.row_k      = env_num("LLAMA_SPEC_LOOKCONF_ROWK",    p.row_k,   0.0, 10.0);
        p.cap        = (int32_t) env_num("LLAMA_SPEC_LOOKCONF_CAP",        p.cap,        1, 128);
        p.branch_max = (int32_t) env_num("LLAMA_SPEC_LOOKCONF_BRANCH_MAX", p.branch_max, 1, 128);
        return p;
    }
};

// decayed geometric rate: P(next token right | the ones before were right)
struct common_spec_lookconf_rate {
    double hits   = 0.0;
    double trials = 0.0;

    // a proposal of which the first `matched` tokens were committed; `missed` = a checked token after them was not
    void add(int32_t matched, bool missed, double decay) {
        hits   = hits * decay + matched;
        trials = trials * decay + matched + (missed ? 1 : 0);
    }

    double value(double prior, double prior_n) const {
        const double v = (hits + prior * prior_n) / (trials + prior_n);
        return std::max(common_spec_lookconf_params::C_LO, std::min(common_spec_lookconf_params::C_HI, v));
    }
};

struct common_spec_lookconf_hit {
    int32_t win  = -1; // 0 = 8-token key, 1 = 4, 2 = 2; -1 = no match
    int32_t next = -1; // stream index of the first chain token
    int32_t len  = 0;  // backward match length (capped at BACK_MAX)
};

// token -> positions (newest first) over hist[0, upto)
struct common_spec_lookconf_index {
    std::unordered_map<llama_token, int32_t> head;
    std::vector<int32_t>                     prev;
    int32_t                                  upto = 0;

    void clear() { head.clear(); prev.clear(); upto = 0; }

    void extend(const llama_token * hist, int32_t end) {
        if (end <= upto) {
            return;
        }
        prev.resize(end, -1);
        for (int32_t p = upto; p < end; ++p) {
            auto ins = head.emplace(hist[p], p);
            if (ins.second) {
                prev[p] = -1;
            } else {
                prev[p] = ins.first->second;
                ins.first->second = p;
            }
        }
        upto = end;
    }

    // stream = hist[0, n) ++ id_last; candidates p < bound (bound <= upto) with hist[p] == id_last. One walk, newest first:
    // the most recent candidate of each window class; stops at the first >= 8 match.
    common_spec_lookconf_hit find(const llama_token * hist, int32_t n, llama_token id_last, int32_t bound) const {
        common_spec_lookconf_hit best[common_spec_lookconf_params::NWIN];
        auto it = head.find(id_last);
        int32_t visits = 0;
        for (int32_t p = it == head.end() ? -1 : it->second; p >= 0; p = prev[p]) {
            if (++visits > common_spec_lookconf_params::VISIT_MAX) {
                break;
            }
            if (p >= bound || p >= n) {
                continue;
            }
            // backward: hist[p - i] vs stream[n - i] (stream[n] = id_last, matched by construction)
            int32_t len = 1;
            while (len < common_spec_lookconf_params::BACK_MAX && p - len >= 0 && hist[p - len] == hist[n - len]) {
                len++;
            }
            for (int32_t w = 0; w < common_spec_lookconf_params::NWIN; ++w) {
                if (len >= common_spec_lookconf_params::KEYS[w]) {
                    if (best[w].win < 0) {
                        best[w].win  = w;
                        best[w].next = p + 1;
                        best[w].len  = len;
                    }
                    break; // a longer class wins over the shorter ones at the same position
                }
            }
            if (best[0].win == 0) {
                break;
            }
        }
        for (int32_t w = 0; w < common_spec_lookconf_params::NWIN; ++w) {
            if (best[w].win >= 0) {
                return best[w];
            }
        }
        return {};
    }
};

// the chain after a hit: n_chain tokens of hist ++ id_last ++ chain from hit.next
inline std::vector<llama_token> common_spec_lookconf_chain(const llama_token * hist, int32_t n, llama_token id_last,
        const common_spec_lookconf_hit & h, int32_t n_chain) {
    std::vector<llama_token> out;
    if (h.win < 0 || n_chain <= 0) {
        return out;
    }
    out.reserve(n_chain);
    for (int32_t i = 0; i < n_chain; ++i) {
        const int32_t k = h.next + i;
        out.push_back(k < n ? hist[k] : (k == n ? id_last : out[k - n - 1]));
    }
    return out;
}

// per-token confidence of a hit with the long-match bonus
inline double common_spec_lookconf_conf(const common_spec_lookconf_params & cp, const common_spec_lookconf_rate * rates,
        const common_spec_lookconf_hit & h) {
    if (h.win < 0) {
        return 0.0;
    }
    double c = rates[h.win].value(cp.prior[h.win], cp.prior_n);
    const int32_t key = common_spec_lookconf_params::KEYS[h.win];
    if (h.len > key && cp.bonus < 1.0) {
        const double miss = (1.0 - c) * std::pow(cp.bonus, std::log2((double) h.len / key));
        c = std::min(common_spec_lookconf_params::C_HI, 1.0 - miss);
    }
    return c;
}

// copy-first span length: the longest W <= cap with c^W >= floor (>= 1), 0 when c < theta
inline int32_t common_spec_lookconf_span(const common_spec_lookconf_params & cp, double c, int32_t cap) {
    if (cap <= 0 || c < cp.theta || c <= 0.0) {
        return 0;
    }
    if (c >= 1.0) {
        return cap;
    }
    const double w = std::floor(std::log(cp.floor_p) / std::log(c));
    return (int32_t) std::max(1.0, std::min((double) cap, w));
}

// sum_{m=1..W} c^m
inline double common_spec_lookconf_geo(double c, int32_t W) {
    double s = 0.0, t = 1.0;
    for (int32_t m = 0; m < W; ++m) {
        t *= c;
        s += t;
    }
    return s;
}

// a proposal made at stream index F (= the history length then; stream[F] = id_last), scored once committed tokens follow
struct common_spec_lookconf_pending {
    int32_t F   = -1;
    int32_t win = -1;  // copy chain window (-1 = a drafter block)
    double  pred = 0.0; // drafter block: predicted accepted tokens
    std::vector<llama_token> toks;

    void clear() { F = -1; win = -1; pred = 0.0; toks.clear(); }

    // committed stream = hist[0, n) ++ id_last; returns the matched prefix (-1 = nothing to score); *missed = a checked
    // token after it differs
    int32_t score(const llama_token * hist, int32_t n, llama_token id_last, bool * missed) const {
        if (F < 0 || toks.empty() || n < F) {
            return -1;
        }
        const int32_t avail = n - F; // committed tokens after stream[F]: hist[F + 1, n) and id_last
        if (avail <= 0) {
            return -1;
        }
        const int32_t lim = std::min<int32_t>(avail, (int32_t) toks.size());
        int32_t a = 0;
        while (a < lim) {
            const int32_t k = F + 1 + a;
            const llama_token t = k < n ? hist[k] : id_last;
            if (t != toks[a]) {
                break;
            }
            a++;
        }
        *missed = a < lim;
        return a;
    }
};

// per-sequence state
struct common_spec_lookconf_seq {
    // learned (kept across requests)
    common_spec_lookconf_rate rates[common_spec_lookconf_params::NWIN];
    common_spec_lookconf_rate drafter;          // drafter per-token rate (used when it records no probabilities)
    double                    dr_acc  = 0.0;    // drafter: decayed accepted tokens
    double                    dr_pred = 0.0;    // drafter: decayed predicted tokens

    // per request
    common_spec_lookconf_index   index;
    common_spec_lookconf_pending pend_copy;
    common_spec_lookconf_pending pend_draft;
    int32_t                      n_last = 0;      // history length at the last round (a drop = context shift)
    common_spec_lookconf_hit     hit;             // this round's lookup
    double                       conf = 0.0;      // this round's per-token confidence
    std::vector<llama_token>     chain;           // this round's chain (copy-first or branch candidate)

    // statistics (per request)
    uint64_t n_look = 0, n_hit = 0, n_scored = 0;
    uint64_t n_first = 0, n_first_tok = 0;
    uint64_t n_branch = 0, n_branch_span = 0, n_branch_tok = 0;

    void reset_request() {
        index.clear();
        pend_copy.clear();
        pend_draft.clear();
        n_last = 0;
        hit = {};
        conf = 0.0;
        chain.clear();
        n_look = n_hit = n_scored = 0;
        n_first = n_first_tok = 0;
        n_branch = n_branch_span = n_branch_tok = 0;
    }

    double kd() const {
        return std::max(0.25, std::min(4.0, (dr_acc + 1.0) / (dr_pred + 1.0)));
    }

    // start of a round: score the last proposals against what was committed, then look up the chain.
    // n_src: the source bound (request prompt length) when !src_all; cap: chain tokens to read (>= SCORE_MAX kept for scoring)
    void begin_round(const common_spec_lookconf_params & cp, const llama_token * hist, int32_t n, llama_token id_last,
            int32_t n_src, int32_t cap) {
        if (n < n_last) {
            index.clear(); // context shift: positions moved
            pend_copy.clear();
            pend_draft.clear();
        }
        n_last = n;
        bool missed = false;
        int32_t a = pend_copy.score(hist, n, id_last, &missed);
        if (a >= 0 && pend_copy.win >= 0) {
            rates[pend_copy.win].add(a, missed, cp.decay);
            n_scored++;
        }
        pend_copy.clear();
        a = pend_draft.score(hist, n, id_last, &missed);
        if (a >= 0) {
            drafter.add(a, missed, cp.decay);
            dr_acc  = dr_acc  * cp.decay + a;
            dr_pred = dr_pred * cp.decay + pend_draft.pred;
        }
        pend_draft.clear();

        n_look++;
        const int32_t bound = cp.src_all || n_src < 0 ? n : std::min(n, n_src);
        index.extend(hist, bound);
        hit   = index.find(hist, n, id_last, bound);
        conf  = common_spec_lookconf_conf(cp, rates, hit);
        chain = common_spec_lookconf_chain(hist, n, id_last, hit, std::max(cap, common_spec_lookconf_params::SCORE_MAX));
        if (hit.win >= 0) {
            n_hit++;
            pend_copy.F   = n;
            pend_copy.win = hit.win;
            pend_copy.toks.assign(chain.begin(), chain.begin() + std::min<size_t>(chain.size(), common_spec_lookconf_params::SCORE_MAX));
        }
    }

    // the drafter drafted `block` at stream index n; q[j] = its probability of block[j] (< 0 = not recorded)
    double note_draft(const common_spec_lookconf_params & cp, int32_t n, const std::vector<llama_token> & block,
            const std::vector<double> & q) {
        const double r = drafter.value(0.6, cp.prior_n);
        double reach = 1.0, e = 0.0;
        for (size_t j = 0; j < block.size(); ++j) {
            reach *= j < q.size() && q[j] >= 0.0 ? std::min(q[j], 0.995) : r;
            e += reach;
        }
        pend_draft.F    = n;
        pend_draft.win  = -1;
        pend_draft.pred = e;
        pend_draft.toks = block;
        return e;
    }
};

// Branch decision. block = drafter tokens, q = their probabilities (< 0 = not recorded), chain = copy chain, c = its
// per-token confidence, r = drafter per-token rate, kd = drafter calibration, max_total = longest allowed draft.
// Returns the copy suffix length W (0 = keep the block) and the split point *k_out (block[0, k) is kept).
inline int32_t common_spec_lookconf_branch(const common_spec_lookconf_params & cp, const std::vector<llama_token> & block,
        const std::vector<double> & q, const std::vector<llama_token> & chain, double c, double r, double kd, int32_t max_total,
        int32_t * k_out) {
    *k_out = 0;
    const int32_t n = (int32_t) block.size();
    const int32_t nc = (int32_t) chain.size();
    int32_t k = 0;
    while (k < n && k < nc && block[k] == chain[k]) {
        k++;
    }
    if (k >= nc || c <= 0.0) {
        return 0;
    }
    const int32_t w_max = std::min(nc - k, max_total - k);
    if (w_max <= 0) {
        return 0;
    }
    double reach = 1.0, ed = 0.0;
    for (int32_t j = k; j < n; ++j) {
        reach *= j < (int32_t) q.size() && q[j] >= 0.0 ? std::min(q[j], 0.995) : r;
        ed += reach;
    }
    ed *= kd;
    // copy suffix of W tokens: expected tokens minus row_k per verify row beyond the block's
    int32_t W = 0;
    double best = 0.0, t = 1.0, ec = 0.0;
    for (int32_t m = 1; m <= w_max; ++m) {
        t  *= c;
        ec += t;
        const double v = ec - cp.row_k * std::max(0, k + m - n);
        if (v > best) {
            best = v;
            W = m;
        }
    }
    if (W == 0 || best <= cp.margin * ed) {
        return 0;
    }
    *k_out = k;
    return W;
}
