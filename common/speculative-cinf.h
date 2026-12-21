#pragma once

// Calibrated copy confidence for the hybrid copy relay (CINF, LLAMA_SPEC_CINF=1, default off) and a suffix-automaton
// match finder for it (LLAMA_SPEC_SUFFIX=1, default off). Both only change which copy spans the relay proposes; the
// verify is unchanged (copy positions are point-mass id-match rows), so the output law is the target's.
//
// Suffix automaton (LLAMA_SPEC_SUFFIX): an online suffix automaton over the slot's history (prompt + generated tokens).
// For the virtual stream hist ++ id_last it finds the LONGEST suffix that occurred earlier (the 4-gram index measures
// at most 32 tokens over at most 32 candidates) and an end position of that occurrence, preferring the most recent one
// it recorded. O(1) amortized per token, about 2 states and 3 edges per token (~200-250 bytes/token with the node-based
// hash: ~25 MB per slot at 100K, ~250 MB at the default 1M bound); it is
// rebuilt when the history shrinks or its prefix changes, and stops (falls back to the 4-gram index) past MAX_TOKENS.
//
// Confidence (LLAMA_SPEC_CINF): per bucket (match length 4-7 / 8-15 / 16-31 / 32-63 / 64+, crossed with "the previous
// chain was right so far"), a decayed geometric estimate c = P(next copied token is the committed one | the ones before
// it were). Every round's chain is scored against the tokens committed after it, on copy rounds and drafter rounds
// alike (shadow scoring), so the estimate does not depend on which rounds copied.
// A round copies W tokens instead of running the drafter when the copy round's expected tokens per cost beats the
// drafter's measured rate:
//     copy  (1 + sum_{j<=W} c^j) / (1 + rho*(W+1) [+ rho_wide per row past ROWS_FAST] [+ rs_pen if W > rs_cap])
//     model (1 + a_m) / (1 + rho*(k_m+1) + delta*k_m)        a_m, k_m = decayed accepted / drafted per drafter round
// W is the argmax over [1, cap]; the copy is taken when copy >= margin x model. rho, rho_wide, delta and rs_pen are
// ratios to the fixed round cost (ESTIMATES; scripts/spec-cinf-replay.py fits them from TOKLOG timings).

#include "llama.h"
#include "speculative-lookconf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

struct common_spec_cinf_params {
    static constexpr int32_t NLEN      = 5;   // match-length buckets
    static constexpr int32_t NBUCKET   = 2 * NLEN;
    static constexpr int32_t CHAIN_MAX = 64;  // chain tokens kept for shadow scoring and spans

    bool    on        = false; // LLAMA_SPEC_CINF
    bool    suffix    = false; // LLAMA_SPEC_SUFFIX
    int32_t min_len   = 8;     // LLAMA_SPEC_CINF_MIN: shortest match that makes a proposal (replay pick, 27B)
    double  decay     = 0.98;  // LLAMA_SPEC_CINF_DECAY: per scored proposal (bucket rates) / per drafter round
    double  prior_n   = 4.0;   // LLAMA_SPEC_CINF_PRIOR_N
    double  rho       = 0.04;  // LLAMA_SPEC_CINF_RHO: verify cost per row / fixed round cost (ESTIMATE)
    double  rho_wide  = 0.08;  // LLAMA_SPEC_CINF_RHO_WIDE: extra per row past ROWS_FAST (ESTIMATE)
    int32_t rows_fast = 8;     // LLAMA_SPEC_CINF_ROWS_FAST: verify rows on the fast path
    double  delta     = 0.03;  // LLAMA_SPEC_CINF_DELTA: drafter step cost / fixed round cost (ESTIMATE)
    double  rs_pen    = 0.2;   // LLAMA_SPEC_CINF_RS_PEN: checkpoint cost of a span past the in-place rollback cap
    double  margin    = 1.0;   // LLAMA_SPEC_CINF_MARGIN
    double  model_a0  = 2.5;   // drafter prior: accepted per round
    double  model_k0  = 4.0;   // drafter prior: drafted per round
    int32_t max_tokens = 1 << 20; // LLAMA_SPEC_SUFFIX_MAX_TOKENS: automaton size bound per slot
    double  prior[NLEN] = { 0.35, 0.55, 0.7, 0.8, 0.85 };

    static int32_t len_bucket(int32_t len) {
        return len < 8 ? 0 : len < 16 ? 1 : len < 32 ? 2 : len < 64 ? 3 : 4;
    }

    static common_spec_cinf_params from_env() {
        using L = common_spec_lookconf_params;
        common_spec_cinf_params p;
        p.on     = L::env_flag("LLAMA_SPEC_CINF");
        p.suffix = L::env_flag("LLAMA_SPEC_SUFFIX");
        if (!p.on && !p.suffix) {
            return p;
        }
        p.min_len    = (int32_t) L::env_num("LLAMA_SPEC_CINF_MIN",      p.min_len,   4, 64);
        p.decay      = L::env_num("LLAMA_SPEC_CINF_DECAY",              p.decay,     0.5, 1.0);
        p.prior_n    = L::env_num("LLAMA_SPEC_CINF_PRIOR_N",            p.prior_n,   0.01, 1000.0); // > 0: no 0/0 before data
        p.rho        = L::env_num("LLAMA_SPEC_CINF_RHO",                p.rho,       0.0, 10.0);
        p.rho_wide   = L::env_num("LLAMA_SPEC_CINF_RHO_WIDE",           p.rho_wide,  0.0, 10.0);
        p.rows_fast  = (int32_t) L::env_num("LLAMA_SPEC_CINF_ROWS_FAST", p.rows_fast, 1, 64);
        p.delta      = L::env_num("LLAMA_SPEC_CINF_DELTA",              p.delta,     0.0, 10.0);
        p.rs_pen     = L::env_num("LLAMA_SPEC_CINF_RS_PEN",             p.rs_pen,    0.0, 10.0);
        p.margin     = L::env_num("LLAMA_SPEC_CINF_MARGIN",             p.margin,    0.1, 10.0);
        p.max_tokens = (int32_t) L::env_num("LLAMA_SPEC_SUFFIX_MAX_TOKENS", p.max_tokens, 1024, 16777216);
        return p;
    }

    // verify cost of a copy round of W tokens (W + 1 rows), relative to the fixed round cost
    double copy_cost(int32_t W, int32_t rs_cap) const {
        const int32_t rows = W + 1;
        double c = 1.0 + rho * rows + rho_wide * std::max(0, rows - rows_fast);
        if (rs_cap > 0 && W > rs_cap) {
            c += rs_pen;
        }
        return c;
    }
};

// Online suffix automaton over a token stream. pos[s] is an end position of the state's strings; it is the most
// recent one recorded (set when the state was the longest repeated suffix at an extension), else the first.
struct common_spec_suffix_automaton {
    struct edge {
        llama_token tok;
        int32_t     to;
        int32_t     next; // next edge of the same state (-1 = end)
    };

    std::vector<int32_t>                 len;
    std::vector<int32_t>                 link;
    std::vector<int32_t>                 pos;
    std::vector<int32_t>                 first_edge;
    std::vector<edge>                    edges;
    std::unordered_map<uint64_t, int32_t> map; // (state, token) -> edge index
    std::vector<llama_token>             toks;
    int32_t                              last     = 0;
    bool                                 overflow = false;

    static uint64_t key(int32_t s, llama_token t) { return ((uint64_t) (uint32_t) s << 32) | (uint64_t) (uint32_t) t; }

    void clear() {
        len.assign(1, 0);
        link.assign(1, -1);
        pos.assign(1, -1);
        first_edge.assign(1, -1);
        edges.clear();
        map.clear();
        toks.clear();
        last     = 0;
        overflow = false;
    }

    int32_t size() const { return (int32_t) toks.size(); }

    int32_t go(int32_t s, llama_token t) const {
        const auto it = map.find(key(s, t));
        return it == map.end() ? -1 : edges[(size_t) it->second].to;
    }

    int32_t new_state(int32_t l, int32_t lk, int32_t p) {
        len.push_back(l);
        link.push_back(lk);
        pos.push_back(p);
        first_edge.push_back(-1);
        return (int32_t) len.size() - 1;
    }

    void add_edge(int32_t s, llama_token t, int32_t to) {
        edges.push_back({ t, to, first_edge[(size_t) s] });
        first_edge[(size_t) s] = (int32_t) edges.size() - 1;
        map.emplace(key(s, t), (int32_t) edges.size() - 1);
    }

    void extend(llama_token c) {
        if (len.empty()) {
            clear();
        }
        const int32_t i   = (int32_t) toks.size();
        toks.push_back(c);
        const int32_t cur = new_state(len[(size_t) last] + 1, -1, i);
        int32_t p = last;
        while (p != -1 && map.find(key(p, c)) == map.end()) {
            add_edge(p, c, cur);
            p = link[(size_t) p];
        }
        if (p == -1) {
            link[(size_t) cur] = 0;
        } else {
            const int32_t q = go(p, c);
            if (len[(size_t) p] + 1 == len[(size_t) q]) {
                link[(size_t) cur] = q;
            } else {
                const int32_t cl = new_state(len[(size_t) p] + 1, link[(size_t) q], pos[(size_t) q]);
                for (int32_t e = first_edge[(size_t) q]; e != -1; e = edges[(size_t) e].next) {
                    const edge ed = edges[(size_t) e];
                    add_edge(cl, ed.tok, ed.to);
                }
                while (p != -1) {
                    const auto it = map.find(key(p, c));
                    if (it == map.end() || edges[(size_t) it->second].to != q) {
                        break;
                    }
                    edges[(size_t) it->second].to = cl;
                    p = link[(size_t) p];
                }
                link[(size_t) q]   = cl;
                link[(size_t) cur] = cl;
            }
        }
        // the longest repeated suffix now also ends at i: remember the most recent occurrence
        if (link[(size_t) cur] > 0) {
            pos[(size_t) link[(size_t) cur]] = i;
        }
        last = cur;
    }

    // bring the automaton to hist[0, n_hist): extends incrementally, rebuilds when the history shrank or its prefix
    // changed (spot checks: first, middle, last indexed token). Returns false past max_tokens (no answers then).
    bool update(const llama_token * hist, int32_t n_hist, int32_t max_tokens) {
        if ((hist == nullptr && n_hist > 0) || n_hist < 0) {
            return false;
        }
        const int32_t n = size();
        if (len.empty() || n_hist < n ||
                (n > 0 && (hist[0] != toks[0] || hist[n / 2] != toks[(size_t) (n / 2)] || hist[n - 1] != toks[(size_t) (n - 1)]))) {
            clear();
        }
        if (overflow) {
            return false;
        }
        if (n_hist > max_tokens) {
            clear();
            overflow = true;
            return false;
        }
        if (map.empty() && n_hist > 0) {
            map.reserve((size_t) n_hist * 3);
        }
        for (int32_t k = size(); k < n_hist; ++k) {
            extend(hist[k]);
        }
        return true;
    }

    // longest suffix of toks ++ id_last that occurred in toks: returns its length (0 = none) and the stream index of the
    // token after that occurrence (*next; may be == size(), i.e. id_last itself, for periodic text)
    int32_t match(llama_token id_last, int32_t * next) const {
        *next = -1;
        if (len.empty()) {
            return 0;
        }
        int32_t p = last;
        while (p != -1) {
            const int32_t t = go(p, id_last);
            if (t >= 0) {
                *next = pos[(size_t) t] + 1;
                return len[(size_t) p] + 1;
            }
            p = link[(size_t) p];
        }
        return 0;
    }
};

// per-sequence calibration: bucket rates (kept across requests), the drafter's decayed rate, the pending chain
struct common_spec_cinf_state {
    common_spec_lookconf_rate rate[common_spec_cinf_params::NBUCKET];
    double model_acc = 0.0; // decayed accepted per drafter round
    double model_drf = 0.0; // decayed drafted per drafter round
    double model_n   = 0.0; // decayed drafter rounds

    // pending chain (proposed at history length pend_n, after id_last pend_last)
    std::vector<llama_token> pend;
    int32_t     pend_n      = -1;
    llama_token pend_last   = 0;
    int32_t     pend_bucket = -1;
    bool        run         = false; // the last scored chain was right over every committed token checked

    common_spec_suffix_automaton sam;

    // telemetry
    uint64_t n_match  = 0; // rounds with a match
    uint64_t n_copy   = 0; // rounds the gate copied
    uint64_t n_scored = 0;
    uint64_t n_tok_ok = 0; // shadow: chain tokens matched
    uint64_t n_tok_ck = 0; // shadow: chain tokens checked (matched + misses)
    uint64_t n_sam    = 0; // matches found by the automaton
    int32_t  max_len  = 0;

    void reset_request() {
        pend.clear();
        pend_n      = -1;
        pend_bucket = -1;
        run         = false;
        sam.clear();
    }

    double conf(const common_spec_cinf_params & cfg, int32_t bucket) const {
        const double prior = cfg.prior[bucket % common_spec_cinf_params::NLEN];
        if (rate[bucket].trials + cfg.prior_n <= 0.0) {
            return prior; // no data and no prior weight: the prior, not 0/0
        }
        return rate[bucket].value(prior, cfg.prior_n);
    }

    int32_t bucket_of(int32_t len) const {
        return common_spec_cinf_params::len_bucket(len) + (run ? common_spec_cinf_params::NLEN : 0);
    }

    // score the pending chain against what was committed after it: hist[pend_n + 1, n_hist) ++ id_last
    void score(const common_spec_cinf_params & cfg, const llama_token * hist, int32_t n_hist, llama_token id_last) {
        if (pend_n < 0 || pend.empty()) {
            return;
        }
        if (n_hist <= pend_n || hist[pend_n] != pend_last) {
            pend.clear(); // rolled back or a different history: nothing to learn
            pend_n = -1;
            run    = false;
            return;
        }
        const int32_t avail = n_hist - pend_n;
        const int32_t n_ck  = std::min<int32_t>(avail, (int32_t) pend.size());
        int32_t m = 0;
        while (m < n_ck) {
            const int32_t k = pend_n + 1 + m;
            const llama_token t = k < n_hist ? hist[k] : id_last;
            if (t != pend[(size_t) m]) {
                break;
            }
            ++m;
        }
        const bool missed = m < n_ck;
        rate[pend_bucket].add(m, missed, cfg.decay);
        run = !missed && m > 0;
        n_scored++;
        n_tok_ok += (uint64_t) m;
        n_tok_ck += (uint64_t) (m + (missed ? 1 : 0));
        pend.clear();
        pend_n = -1;
    }

    void set_pending(int32_t n_hist, llama_token id_last, int32_t bucket, std::vector<llama_token> chain) {
        pend        = std::move(chain);
        pend_n      = n_hist;
        pend_last   = id_last;
        pend_bucket = bucket;
    }

    void on_model_round(const common_spec_cinf_params & cfg, int32_t n_accepted, int32_t n_drafted) {
        if (n_drafted <= 0) {
            return;
        }
        model_acc = model_acc * cfg.decay + std::min(n_accepted, n_drafted);
        model_drf = model_drf * cfg.decay + n_drafted;
        model_n   = model_n   * cfg.decay + 1.0;
    }

    double model_score(const common_spec_cinf_params & cfg) const {
        const double den = model_n + cfg.prior_n;
        const double a = den > 0.0 ? (model_acc + cfg.model_a0 * cfg.prior_n) / den : cfg.model_a0;
        const double k = den > 0.0 ? (model_drf + cfg.model_k0 * cfg.prior_n) / den : cfg.model_k0;
        return (1.0 + a) / (1.0 + cfg.rho * (k + 1.0) + cfg.delta * k);
    }

    // copy width for a chain of n_chain tokens in `bucket`: 0 = let the drafter draft
    int32_t width(const common_spec_cinf_params & cfg, int32_t bucket, int32_t n_chain, int32_t cap, int32_t rs_cap,
            double * best_score = nullptr) const {
        const double c   = conf(cfg, bucket);
        const int32_t wm = std::min(cap, n_chain);
        double e = 0.0, cj = 1.0, best = -1.0;
        int32_t W = 0;
        for (int32_t w = 1; w <= wm; ++w) {
            cj *= c;
            e  += cj;
            const double s = (1.0 + e) / cfg.copy_cost(w, rs_cap);
            if (s > best) {
                best = s;
                W    = w;
            }
        }
        if (best_score) {
            *best_score = best;
        }
        if (W <= 0 || best < cfg.margin * model_score(cfg)) {
            return 0;
        }
        return W;
    }
};
