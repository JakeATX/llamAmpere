#pragma once

// Q4S-PIPESTOP (opt-in: LLAMA_Q4S_PIPESTOP=1 or <thr> in (0, 1), default off):
// Pipelined keep-then-decide confidence stop for single-head MTP speculative decoding.
//
// After draft step i finishes and its token d_i is kept in the draft, updates a calibrated survival estimate from
// the drafter's own probability q_used (q_i(d_i) under exact p/q, or top-1 under argmax) and stops before launching
// step i + 1 once result.size() >= n_min and either q_used < thr_step or survival < thr_surv.
//
// Exactness: every step that executes is kept, and the decision whether to draft position k (event {L >= k + 1})
// depends solely on the drafter's own distributions and draws up to k - 1 (F_{k-1}-measurable), never on d_k and
// never on unverified target logits. Exact p/q verification therefore preserves the exact target output distribution.
//
// Pipelining: preserves pipe_round (LLAMA_MTP_PIPELINE). If the stop condition has already tripped before n_min - 1,
// step n_min is not pre-queued (0 wasted draft steps); otherwise at most 1 pre-queued step is cancelled on a stop.
//
// Env knobs (all inert unless LLAMA_Q4S_PIPESTOP is set to a positive number):
//   LLAMA_Q4S_PIPESTOP       0/unset = off; >= 1 = on with thr_step 0.35; (0, 1) = on with that thr_step
//   LLAMA_Q4S_PIPESTOP_SURV  cumulative survival floor (default 0.25; 0 disables cumulative check)
//   LLAMA_Q4S_PIPESTOP_NMIN  minimum draft tokens before early stop (default 2, range 1..8)
//   LLAMA_Q4S_PIPESTOP_NMAX  default qwen4exp n_max when --spec-draft-n-max is unset (default 6, range 1..8)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace common_q4s_pipestop {

enum stop_reason {
    STOP_NONE = 0, // reached round cap
    STOP_STEP = 1, // q_used < thr_step
    STOP_SURV = 2, // cumulative survival < thr_surv
    STOP_BOTH = 3, // both step and survival tripped
};

struct config {
    bool  on            = false;
    bool  invalid       = false;
    float thr_step      = 0.35f;
    float thr_surv      = 0.25f;
    float mu_thr_step   = 0.84f;
    float mu_thr_surv   = 0.70f;
    int   n_min         = 2;
    int   n_max_default = 6;

    // LLAMA_SPEC_ROW_COST (common/spec-row-cost.h): the survival floor by number of kept drafts, instead of the thresholds
    bool  by_cost       = false;
    float surv_at[16]   = {};
};

inline bool parse_float_strict(const char * v, float & out) {
    if (!v || !*v) {
        return false;
    }
    char * end = nullptr;
    const float t = std::strtof(v, &end);
    while (end && (*end == ' ' || *end == '\t')) {
        ++end;
    }
    if (end == v || !end || *end != '\0' || !std::isfinite(t)) {
        return false;
    }
    out = t;
    return true;
}

inline config parse_from_env() {
    config r;
    const char * v = std::getenv("LLAMA_Q4S_PIPESTOP");
    if (!v || !*v) {
        return r;
    }
    float t = 0.0f;
    if (!parse_float_strict(v, t)) {
        r.invalid = true;
        return r;
    }
    if (t <= 0.0f) {
        return r;
    }
    r.on = true;
    r.thr_step = (t < 1.0f) ? t : 0.35f;

    float s = 0.0f;
    if (parse_float_strict(std::getenv("LLAMA_Q4S_PIPESTOP_SURV"), s)) {
        r.thr_surv = std::clamp(s, 0.0f, 0.999f);
    }
    float ms = 0.0f;
    if (parse_float_strict(std::getenv("LLAMA_Q4S_PIPESTOP_MU_THR"), ms)) {
        r.mu_thr_step = std::clamp(ms, 0.0f, 1.0f);
    }
    float mv = 0.0f;
    if (parse_float_strict(std::getenv("LLAMA_Q4S_PIPESTOP_MU_SURV"), mv)) {
        r.mu_thr_surv = std::clamp(mv, 0.0f, 0.999f);
    }
    if (const char * e = std::getenv("LLAMA_Q4S_PIPESTOP_NMIN"); e && *e) {
        r.n_min = std::clamp(std::atoi(e), 1, 8);
    }
    if (const char * e = std::getenv("LLAMA_Q4S_PIPESTOP_NMAX"); e && *e) {
        r.n_max_default = std::clamp(std::atoi(e), 1, 8);
    }
    return r;
}

inline config & state() {
    static config c = parse_from_env();
    return c;
}

inline void refresh() {
    state() = parse_from_env();
}

inline const config & cfg() {
    return state();
}

struct round_state {
    float surv         = 1.0f;
    bool  tripped_step = false;
    bool  tripped_surv = false;
    float * surv_out   = nullptr; // [16] survival after each kept draft (LLAMA_SPEC_ROW_COST), null = not wanted

    void reset() {
        surv         = 1.0f;
        tripped_step = false;
        tripped_surv = false;
    }

    bool tripped() const {
        return tripped_step || tripped_surv;
    }

    stop_reason reason() const {
        if (tripped_step && tripped_surv) {
            return STOP_BOTH;
        }
        if (tripped_step) {
            return STOP_STEP;
        }
        if (tripped_surv) {
            return STOP_SURV;
        }
        return STOP_NONE;
    }

    // Called after keeping token at step i (n_kept == i + 1).
    // Returns true if drafting should continue to step i + 1, false if this round should stop at n_kept.
    bool observe_and_continue(float q_used, int n_kept, int n_min_eff, int n_cap, const config & c) {
        const float q = std::isfinite(q_used) ? std::clamp(q_used, 0.0f, 1.0f) : 0.0f;
        // Calibrated per-step acceptance proxy: under temp-1 exact p/q, E[min(1, p/q) | q] sits above q
        // (e.g. q=0.90 -> 0.925, q=0.70 -> 0.775, q=0.50 -> 0.625, q=0.25 -> 0.438).
        surv *= (0.25f + 0.75f * q);
        if (surv_out != nullptr) {
            surv_out[std::clamp(n_kept, 0, 15)] = surv;
        }
        if (c.by_cost) {
            tripped_surv = surv < c.surv_at[std::clamp(n_kept, 0, 15)];
        } else {
            if (c.thr_step > 0.0f && q < c.thr_step) {
                tripped_step = true;
            }
            if (c.thr_surv > 0.0f && surv < c.thr_surv) {
                tripped_surv = true;
            }
        }
        return n_kept < n_cap && (n_kept < n_min_eff || !tripped());
    }

    // Called at start of step i (before step i finishes) to decide whether step next_step = i + 1 should be
    // pre-queued in pipe_round. Skips pre-queuing when the stop condition already tripped before n_min - 1.
    bool should_prequeue_next(int next_step, int n_min_eff, int n_cap) const {
        return next_step < n_cap && (next_step < n_min_eff || !tripped());
    }
};

struct stats {
    uint64_t rounds      = 0;
    uint64_t steps_kept  = 0;
    uint64_t stop_cap    = 0;
    uint64_t stop_step   = 0;
    uint64_t stop_surv   = 0;
    uint64_t stop_both   = 0;
    uint64_t stop_other  = 0;
    uint64_t wasted_preq = 0;

    void reset() {
        *this = stats{};
    }

    void record_round(uint64_t kept, bool early_by_pipestop, stop_reason r, bool reached_cap) {
        rounds++;
        steps_kept += kept;
        if (early_by_pipestop) {
            if (r == STOP_BOTH) {
                stop_both++;
            } else if (r == STOP_STEP) {
                stop_step++;
            } else {
                stop_surv++;
            }
        } else if (reached_cap) {
            stop_cap++;
        } else {
            stop_other++;
        }
    }
};

} // namespace common_q4s_pipestop
