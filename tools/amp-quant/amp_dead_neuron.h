#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace amp {

// Strict multi-gate configuration for automated dead-column nullspace error sinking.
// Defaults are deliberately conservative so rare-fact neurons are never marked dead.
struct AmpDeadNeuronConfig {
    bool     enabled       = true;     // master enable
    int64_t  min_obs       = 1000000;  // minimum observed calibration tokens for auto-enable
    double   rel_eps       = 0.0;      // 0.0 = exact-zero diagonal only; >0 marks h_diag[c] <= rel_eps * median_live
    double   max_dead_frac = 0.25;     // safety cap: refuse sinking if >25% of columns look dead (degenerate slice)
    float    sink_cap      = 0.0f;     // bounded error-sinking cap |Delta_{r,c}| <= sink_cap * rms(W_r) (0 = live_only_ridge only)
};

struct AmpDeadNeuronResult {
    bool                 active        = false; // true iff mask is safe to pass into encoder
    bool                 zero_hit_skip = false; // true iff skipped because expert/slice had zero hits
    bool                 low_obs_skip  = false; // true iff skipped because n_obs < min_obs
    bool                 frac_cap_skip = false; // true iff skipped because dead fraction > max_dead_frac
    bool                 all_dead_skip = false; // true iff no live columns existed
    bool                 bad_data_skip = false; // true iff h_diag had NaN/Inf/negative values
    int64_t              n_dead        = 0;
    double               dead_frac     = 0.0;
    double               median_live   = 0.0;
    double               thresh        = 0.0;
    std::vector<uint8_t> mask;                  // [K], 1 = verified dead column (empty when !active)
};

// Detect verified dead input columns from diagonal Hessian statistics h_diag [K].
// Refuses to fire on: disabled config, invalid shapes, zero-hit experts, insufficient n_obs,
// non-finite or negative diagonals, slices with zero live columns, or slices whose dead
// fraction exceeds max_dead_frac (which indicates a degenerate/under-observed calibration slice).
inline AmpDeadNeuronResult amp_detect_dead_cols(
        const double * h_diag,
        int64_t K,
        int64_t n_obs,
        bool is_zero_hit_slice,
        const AmpDeadNeuronConfig & cfg = AmpDeadNeuronConfig{}) {
    AmpDeadNeuronResult res;
    if (!cfg.enabled || !h_diag || K <= 0) {
        return res;
    }
    if (is_zero_hit_slice) {
        res.zero_hit_skip = true;
        return res;
    }
    if (n_obs < cfg.min_obs) {
        res.low_obs_skip = true;
        return res;
    }

    std::vector<double> positives;
    positives.reserve((size_t) K);
    for (int64_t c = 0; c < K; ++c) {
        const double v = h_diag[c];
        if (!std::isfinite(v) || v < 0.0) {
            res.bad_data_skip = true;
            return res;
        }
        if (v > 0.0) positives.push_back(v);
    }
    if (positives.empty()) {
        res.all_dead_skip = true;
        return res;
    }

    std::nth_element(positives.begin(), positives.begin() + (std::ptrdiff_t) (positives.size() / 2), positives.end());
    const double med = positives[positives.size() / 2];
    res.median_live = med;

    const double rel_eps = (std::isfinite(cfg.rel_eps) && cfg.rel_eps > 0.0) ? cfg.rel_eps : 0.0;
    const double thresh  = rel_eps * med;
    res.thresh = thresh;

    std::vector<uint8_t> mask((size_t) K, 0u);
    int64_t n_dead = 0;
    for (int64_t c = 0; c < K; ++c) {
        const double v = h_diag[c];
        if (rel_eps == 0.0 ? (v == 0.0) : (v <= thresh)) {
            mask[(size_t) c] = 1u;
            ++n_dead;
        }
    }
    res.n_dead    = n_dead;
    res.dead_frac = (double) n_dead / (double) K;

    if (n_dead == 0) {
        return res;
    }
    if (n_dead >= K) {
        res.all_dead_skip = true;
        res.n_dead = 0;
        res.dead_frac = 0.0;
        return res;
    }
    const double cap = std::clamp(std::isfinite(cfg.max_dead_frac) ? cfg.max_dead_frac : 0.25, 0.0, 0.99);
    if (res.dead_frac > cap) {
        res.frac_cap_skip = true;
        return res;
    }

    res.active = true;
    res.mask   = std::move(mask);
    return res;
}

// Compute a non-zero prior floor for an MoE expert's routing weight factor (freq_e * E).
// `prior_floor` is expressed as a fraction of a uniform expert share (default 0.05 = 5% of 1/E).
// When prior_floor <= 0, falls back to the legacy floor of 1e-4 only if requested explicitly.
inline double amp_expert_freq_scale_with_floor(
        double freq_e,
        size_t n_experts,
        double prior_floor) {
    if (n_experts == 0) return 1.0;
    const double raw = (std::isfinite(freq_e) && freq_e > 0.0) ? (freq_e * (double) n_experts) : 0.0;
    const double flr = (std::isfinite(prior_floor) && prior_floor > 0.0) ? prior_floor : 1e-4;
    return std::max(raw, flr);
}

struct AmpExpertPriorFloorStats {
    size_t n_zero_hit   = 0;
    size_t n_floored    = 0;
    double trace_prior  = 0.0;
    double freq_floor   = 0.0;
};

// Apply zero-hit prior floors to per-expert trace [E] and routing frequency [E] vectors so
// unhit experts never receive zero weight in sensitivity exports or bit allocators.
// Zero-hit or non-positive trace entries receive the median positive-expert trace (or 1.0 if
// every expert is zero). Zero/tiny routing frequencies are floored at prior_floor / E.
inline AmpExpertPriorFloorStats amp_apply_expert_prior_floors(
        std::vector<double> & trace_out,
        std::vector<double> & freq_scale_out,
        const float * raw_trace,
        const float * raw_freq,
        size_t n_experts,
        double prior_floor = 0.05) {
    AmpExpertPriorFloorStats st;
    trace_out.assign(n_experts, 0.0);
    freq_scale_out.assign(n_experts, 1.0);
    st.freq_floor = (std::isfinite(prior_floor) && prior_floor > 0.0) ? prior_floor : 1e-4;
    if (n_experts == 0) return st;

    std::vector<double> pos_traces;
    pos_traces.reserve(n_experts);
    for (size_t e = 0; e < n_experts; ++e) {
        const double tv = (raw_trace && std::isfinite(raw_trace[e]) && raw_trace[e] > 0.0f)
            ? (double) raw_trace[e] : 0.0;
        if (tv > 0.0) pos_traces.push_back(tv);
    }
    double med_trace = 1.0;
    if (!pos_traces.empty()) {
        std::nth_element(pos_traces.begin(), pos_traces.begin() + (std::ptrdiff_t) (pos_traces.size() / 2), pos_traces.end());
        med_trace = pos_traces[pos_traces.size() / 2];
    }
    st.trace_prior = med_trace;

    for (size_t e = 0; e < n_experts; ++e) {
        const double raw_f = raw_freq ? (double) raw_freq[e] : (1.0 / (double) n_experts);
        const bool is_zero_freq = !(std::isfinite(raw_f) && raw_f > 0.0);
        const double raw_t = raw_trace ? (double) raw_trace[e] : 0.0;
        const bool is_zero_trace = !(std::isfinite(raw_t) && raw_t > 0.0);

        if (is_zero_freq || is_zero_trace) ++st.n_zero_hit;
        const double f_scale = amp_expert_freq_scale_with_floor(raw_f, n_experts, prior_floor);
        if (raw_f * (double) n_experts < st.freq_floor || is_zero_trace) ++st.n_floored;

        freq_scale_out[e] = f_scale;
        trace_out[e]      = is_zero_trace ? med_trace : raw_t;
    }
    return st;
}

} // namespace amp
