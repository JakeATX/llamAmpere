#include "amp_m5_alloc.h"

#include "amp_portability.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace fs = std::filesystem;

namespace amp {

namespace {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t * out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    *out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t * out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

inline double clean(double v) { return (std::isfinite(v) && v > 0.0) ? v : 0.0; }

inline double err_of(const std::vector<double> & v, int64_t e, double dflt) {
    if (v.empty() || e < 0 || (size_t) e >= v.size()) return dflt;
    const double x = v[(size_t) e];
    // Never silently replace non-finite errors with dflt: propagate NaN so checked callers fail closed.
    return std::isfinite(x) ? std::max(0.0, x) : std::numeric_limits<double>::quiet_NaN();
}

inline bool is_legacy_layer(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt) {
    return !opt.layer_norm_ranking &&
           opt.gate_sq_blend == 0.0 &&
           L.energy.empty() &&
           L.err_hot_up.empty() && L.err_hot_down.empty() &&
           L.err_cold_up.empty() && L.err_cold_down.empty();
}

bool check_inputs(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };
    if (layers.empty())                       return fail("m5 plan: no MoE layers");
    if (opt.bytes_cold == 0 || opt.bytes_hot <= opt.bytes_cold)
        return fail("m5 plan: need 0 < bytes_cold < bytes_hot per expert");
    if (opt.hot_step < 1 || opt.min_hot < 1 || opt.min_cold < 1)
        return fail("m5 plan: hot_step, min_hot and min_cold must be >= 1 (every layer keeps both groups)");
    if (!std::isfinite(opt.pcie_cost_weight) || opt.pcie_cost_weight < 0.0)
        return fail("m5 plan: pcie_cost_weight must be finite and >= 0");
    if (!std::isfinite(opt.max_pcie_growth) || opt.max_pcie_growth < 0.0)
        return fail("m5 plan: max_pcie_growth must be finite and >= 0");
    if (!std::isfinite(opt.min_gain_per_cost) || opt.min_gain_per_cost < 0.0)
        return fail("m5 plan: min_gain_per_cost must be finite and >= 0");
    if (!std::isfinite(opt.gate_sq_blend) || opt.gate_sq_blend < 0.0 || opt.gate_sq_blend > 1.0)
        return fail("m5 plan: gate_sq_blend must be in [0, 1]");
    const double err_w_sum = opt.up_err_weight + opt.down_err_weight;
    if (!std::isfinite(opt.up_err_weight) || !std::isfinite(opt.down_err_weight) ||
        opt.up_err_weight < 0.0 || opt.down_err_weight < 0.0 ||
        !std::isfinite(err_w_sum) || !(err_w_sum > 0.0))
        return fail("m5 plan: up_err_weight and down_err_weight must be finite >= 0 with finite positive sum");
    if (!std::isfinite(opt.topk_per_token) || opt.topk_per_token <= 0.0)
        return fail("m5 plan: topk_per_token must be finite and > 0");
    std::unordered_set<int32_t> seen_layers;
    seen_layers.reserve(layers.size());
    for (const auto & L : layers) {
        if (!seen_layers.insert(L.layer_idx).second) {
            return fail("m5 plan: duplicate layer_idx " + std::to_string(L.layer_idx));
        }
        const int64_t E = (int64_t) L.usage.size();
        if (E < 2 || E > 32767)               return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " needs 2..32767 experts");
        if (!(L.sens > 0.0) || !std::isfinite(L.sens))
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " sensitivity must be > 0");
        if (!L.err_hot.empty()       && (int64_t) L.err_hot.size()       != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_hot size mismatch");
        if (!L.err_cold.empty()      && (int64_t) L.err_cold.size()      != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_cold size mismatch");
        if (!L.gate_sq.empty()       && (int64_t) L.gate_sq.size()       != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " gate_sq size mismatch");
        if (!L.err_hot_up.empty()    && (int64_t) L.err_hot_up.size()    != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_hot_up size mismatch");
        if (!L.err_hot_down.empty()  && (int64_t) L.err_hot_down.size()  != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_hot_down size mismatch");
        if (!L.err_cold_up.empty()   && (int64_t) L.err_cold_up.size()   != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_cold_up size mismatch");
        if (!L.err_cold_down.empty() && (int64_t) L.err_cold_down.size() != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " err_cold_down size mismatch");
        if (L.err_hot_up.empty() != L.err_hot_down.empty())
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " requires both err_hot_up and err_hot_down");
        if (L.err_cold_up.empty() != L.err_cold_down.empty())
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " requires both err_cold_up and err_cold_down");
        if (!L.energy.empty()        && (int64_t) L.energy.size()        != E)
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " energy size mismatch");
        auto check_finite_err_vec = [&](const std::vector<double> & v, const char * vname) -> bool {
            for (int64_t e = 0; e < (int64_t) v.size(); ++e) {
                if (!std::isfinite(v[(size_t) e])) {
                    return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " " + vname +
                                "[" + std::to_string((long long) e) + "] is non-finite");
                }
            }
            return true;
        };
        if (!check_finite_err_vec(L.err_hot,       "err_hot")       ||
            !check_finite_err_vec(L.err_cold,      "err_cold")      ||
            !check_finite_err_vec(L.err_hot_up,    "err_hot_up")    ||
            !check_finite_err_vec(L.err_hot_down,  "err_hot_down")  ||
            !check_finite_err_vec(L.err_cold_up,   "err_cold_up")   ||
            !check_finite_err_vec(L.err_cold_down, "err_cold_down")) {
            return false;
        }
        if (opt.gate_sq_blend > 0.0) {
            if ((int64_t) L.gate_sq.size() != E) {
                return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " missing gate_sq data with gate_sq_blend > 0");
            }
            double su = 0.0, sg = 0.0;
            for (int64_t e = 0; e < E; ++e) {
                const double g = L.gate_sq[(size_t) e];
                if (!std::isfinite(g) || g < 0.0) {
                    return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " has non-finite or negative gate_sq");
                }
                sg += g;
                su += clean(L.usage[(size_t) e]);
            }
            if (!std::isfinite(sg) || !(sg > 0.0)) {
                return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " gate_sq mass must have a finite positive sum");
            }
            if (!std::isfinite(su) || !(su > 0.0) || !std::isfinite(su / sg)) {
                return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " usage sum must be finite positive when gate_sq_blend > 0");
            }
        }
    }
    return true;
}

double layer_gate_sq_scale(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt) {
    if (opt.gate_sq_blend <= 0.0 || L.gate_sq.size() != L.usage.size()) return 0.0;
    double su = 0.0, sg = 0.0;
    for (size_t e = 0; e < L.usage.size(); ++e) {
        su += clean(L.usage[e]);
        const double g = L.gate_sq[e];
        if (std::isfinite(g) && g > 0.0) sg += g;
    }
    if (!std::isfinite(su) || !std::isfinite(sg) || !(su > 0.0) || !(sg > 0.0)) return 0.0;
    const double sc = su / sg;
    return std::isfinite(sc) ? sc : 0.0;
}

double expert_usage_weight(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e, double gate_scale) {
    if (e < 0 || (size_t) e >= L.usage.size()) return 0.0;
    const double u = clean(L.usage[(size_t) e]);
    if (opt.gate_sq_blend > 0.0 && gate_scale > 0.0 && (size_t) e < L.gate_sq.size()) {
        return (1.0 - opt.gate_sq_blend) * u + opt.gate_sq_blend * clean(L.gate_sq[(size_t) e]) * gate_scale;
    }
    return u;
}

bool expert_tier_err_checked(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e, bool is_hot,
                             double * out_err, std::string * err) {
    const auto & up_v = is_hot ? L.err_hot_up   : L.err_cold_up;
    const auto & dn_v = is_hot ? L.err_hot_down : L.err_cold_down;
    const double dflt = is_hot ? opt.err_hot_default : opt.err_cold_default;
    if (!up_v.empty() && !dn_v.empty() && e >= 0 && (size_t) e < up_v.size() && (size_t) e < dn_v.size()) {
        const double eu = err_of(up_v, e, dflt);
        const double ed = err_of(dn_v, e, dflt);
        if (!std::isfinite(eu) || !std::isfinite(ed)) {
            if (err) *err = "m5 plan: non-finite up/down error in layer " + std::to_string(L.layer_idx) +
                            " expert " + std::to_string((long long) e);
            return false;
        }
        const double ws = opt.up_err_weight + opt.down_err_weight;
        const double wu = (std::isfinite(ws) && ws > 0.0) ? (opt.up_err_weight / ws) : 0.5;
        const double wd = (std::isfinite(ws) && ws > 0.0) ? (opt.down_err_weight / ws) : 0.5;
        // Overflow-safe weighted average: wu + wd == 1.0, scale before adding.
        const double avg = wu * eu + wd * ed;
        if (!std::isfinite(avg)) {
            if (err) *err = "m5 plan: non-finite weighted error average in layer " + std::to_string(L.layer_idx) +
                            " expert " + std::to_string((long long) e);
            return false;
        }
        *out_err = avg;
        return true;
    }
    const double x = err_of(is_hot ? L.err_hot : L.err_cold, e, dflt);
    if (!std::isfinite(x)) {
        if (err) *err = "m5 plan: non-finite tier error in layer " + std::to_string(L.layer_idx) +
                        " expert " + std::to_string((long long) e);
        return false;
    }
    *out_err = x;
    return true;
}

double expert_tier_err(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e, bool is_hot) {
    double v = 0.0;
    if (!expert_tier_err_checked(L, opt, e, is_hot, &v, nullptr)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return v;
}

bool expert_raw_gain_checked(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e, double gate_scale,
                             double * out_raw, std::string * err) {
    if (e < 0 || (size_t) e >= L.usage.size()) { *out_raw = 0.0; return true; }
    const double w_imp = expert_usage_weight(L, opt, e, gate_scale);
    double e_cold = 0.0, e_hot = 0.0;
    if (!expert_tier_err_checked(L, opt, e, /*is_hot=*/false, &e_cold, err) ||
        !expert_tier_err_checked(L, opt, e, /*is_hot=*/true,  &e_hot,  err)) {
        return false;
    }
    const double d_err = e_cold - e_hot;
    const double e_mul = (!L.energy.empty() && (size_t) e < L.energy.size()) ? clean(L.energy[(size_t) e]) : 1.0;
    const double p1 = w_imp * d_err;
    const double g  = p1 * e_mul;
    if (!std::isfinite(w_imp) || !std::isfinite(d_err) || !std::isfinite(p1) || !std::isfinite(g)) {
        if (err) *err = "m5 plan: non-finite raw gain overflow in layer " + std::to_string(L.layer_idx) +
                        " expert " + std::to_string((long long) e);
        return false;
    }
    *out_raw = g; // SIGNED: a lossy repack can be worse than staying cold, and the plan must see that
    return true;
}

double expert_raw_gain(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e, double gate_scale) {
    double g = 0.0;
    if (!expert_raw_gain_checked(L, opt, e, gate_scale, &g, nullptr)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return g;
}

// Compute layer normalization denominator (sum of positive unnormalized gains, falling back to 1.0 when all gains <= 0
// so signed ordering is preserved consistently across ranking, allocation, and loss reporting).
bool layer_norm_denom_checked(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, double gate_scale,
                              double * out_denom, std::string * err) {
    double sum = 0.0;
    for (int64_t e = 0; e < (int64_t) L.usage.size(); ++e) {
        double r = 0.0;
        if (!expert_raw_gain_checked(L, opt, e, gate_scale, &r, err)) return false;
        if (r > 0.0) sum += r;
    }
    if (!std::isfinite(sum)) {
        if (err) *err = "m5 plan: layer " + std::to_string(L.layer_idx) + " positive gain sum overflowed to non-finite";
        return false;
    }
    *out_denom = (sum > 0.0) ? sum : 1.0;
    return true;
}

bool expert_gain_checked(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e,
                         double gate_scale, double norm_denom, bool legacy,
                         double * out_gain, std::string * err) {
    if (e < 0 || (size_t) e >= L.usage.size()) { *out_gain = 0.0; return true; }
    if (legacy) {
        // Exact legacy expression order from 27e553f9e: (usage * sens) * (err_cold - err_hot).
        const double u = clean(L.usage[(size_t) e]);
        const double d_err = err_of(L.err_cold, e, opt.err_cold_default) - err_of(L.err_hot, e, opt.err_hot_default);
        const double us = u * L.sens;
        const double g  = us * d_err;
        if (!std::isfinite(us) || !std::isfinite(d_err) || !std::isfinite(g)) {
            if (err) *err = "m5 plan: non-finite gain overflow in layer " + std::to_string(L.layer_idx) +
                            " expert " + std::to_string((long long) e);
            return false;
        }
        *out_gain = g;
        return true;
    }
    double raw = 0.0;
    if (!expert_raw_gain_checked(L, opt, e, gate_scale, &raw, err)) return false;
    double g = 0.0;
    if (!opt.layer_norm_ranking) {
        g = L.sens * raw;
    } else {
        const double denom = (std::isfinite(norm_denom) && norm_denom > 0.0) ? norm_denom : 1.0;
        g = L.sens * (raw / denom);
    }
    if (!std::isfinite(g)) {
        if (err) *err = "m5 plan: non-finite scaled gain overflow in layer " + std::to_string(L.layer_idx) +
                        " expert " + std::to_string((long long) e);
        return false;
    }
    *out_gain = g;
    return true;
}

double expert_gain_fast(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e,
                        double gate_scale, double norm_denom, bool legacy) {
    double g = 0.0;
    if (!expert_gain_checked(L, opt, e, gate_scale, norm_denom, legacy, &g, nullptr)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return g;
}

bool finish_plan(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt, AmpM5Plan & out, std::string * err) {
    out.bytes = 0; out.loss = 0.0; out.n_hot_total = 0; out.n_cold_total = 0;
    for (auto & lp : out.layers) {
        uint64_t hb = 0, cb = 0, lb = 0;
        if (lp.n_hot < 0 || lp.n_cold < 0 ||
            !checked_mul_u64((uint64_t) lp.n_hot, opt.bytes_hot, &hb) ||
            !checked_mul_u64((uint64_t) lp.n_cold, opt.bytes_cold, &cb) ||
            !checked_add_u64(hb, cb, &lb) ||
            !checked_add_u64(out.bytes, lb, &out.bytes)) {
            if (err) *err = "m5 plan: byte total overflow in finish_plan";
            return false;
        }
        out.n_hot_total  += lp.n_hot;
        out.n_cold_total += lp.n_cold;
    }
    double total_loss = 0.0;
    for (size_t i = 0; i < out.layers.size() && i < layers.size(); ++i) {
        const AmpM5LayerInput & L = layers[i];
        const bool legacy = is_legacy_layer(L, opt);
        const double gscale = legacy ? 0.0 : layer_gate_sq_scale(L, opt);
        double denom = 1.0;
        if (opt.layer_norm_ranking) {
            if (!layer_norm_denom_checked(L, opt, gscale, &denom, err)) return false;
        }
        double s = 0.0;
        const int64_t E = std::min<int64_t>(out.layers[i].n_expert, (int64_t) L.usage.size());
        for (int64_t e = 0; e < E; ++e) {
            const bool hot = ((size_t) e < out.layers[i].is_hot.size() && out.layers[i].is_hot[(size_t) e] != 0u);
            double term = 0.0;
            if (legacy) {
                const double er = err_of(hot ? L.err_hot : L.err_cold, e, hot ? opt.err_hot_default : opt.err_cold_default);
                term = (clean(L.usage[(size_t) e]) * L.sens) * er;
            } else {
                const double er    = expert_tier_err(L, opt, e, hot);
                const double w_imp = expert_usage_weight(L, opt, e, gscale);
                const double e_mul = (!L.energy.empty() && (size_t) e < L.energy.size()) ? clean(L.energy[(size_t) e]) : 1.0;
                const double num   = w_imp * er * e_mul;
                term = opt.layer_norm_ranking ? (L.sens * (num / denom)) : (L.sens * num);
            }
            if (!std::isfinite(term)) {
                if (err) *err = "m5 plan: non-finite loss term overflow in layer " + std::to_string(L.layer_idx) +
                                " expert " + std::to_string((long long) e);
                return false;
            }
            s += term;
        }
        if (!std::isfinite(s)) {
            if (err) *err = "m5 plan: non-finite layer loss overflow in layer " + std::to_string(L.layer_idx);
            return false;
        }
        out.layers[i].loss = s;
        total_loss += s;
    }
    if (!std::isfinite(total_loss)) {
        if (err) *err = "m5 plan: non-finite total loss overflow";
        return false;
    }
    out.loss = total_loss;
    return true;
}

bool make_layer_plan(const AmpM5LayerInput & L, std::vector<uint8_t> is_hot, AmpM5LayerPlan & lp, std::string * err) {
    lp = {};
    lp.layer_idx = L.layer_idx;
    lp.n_expert  = (int64_t) L.usage.size();
    lp.is_hot    = std::move(is_hot);
    return amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, err);
}

// Recorded cutoff equivalence class from a single accepted selection step (mandatory or optional).
struct StepTieGroup {
    std::vector<int64_t> members;          // all candidates tied at the exact cutoff key (broken only by expert ID)
    double               gain_score = 0.0; // gain of the tied cutoff experts (0 if zero-evidence)
    bool                 zero_ev    = false;
};

AmpRankEvidence evaluate_layer_cutoff_evidence(const AmpM5LayerInput & L,
                                               const std::vector<uint8_t> & final_is_hot,
                                               int64_t n_hot,
                                               const std::vector<StepTieGroup> & tie_groups) {
    AmpRankEvidence ev;
    const int64_t E = (int64_t) L.usage.size();
    ev.n_expert = E;
    ev.n_hot    = n_hot;
    for (int64_t e = 0; e < E; ++e) {
        const double u = clean(L.usage[(size_t) e]);
        ev.events += u;
        if (u == 0.0) ++ev.n_zero;
    }
    if (n_hot <= 0 || n_hot >= E) return ev;

    bool have_tie = false;
    bool best_zero = false;
    int64_t best_size = 0;
    for (const auto & tg : tie_groups) {
        int64_t in_h = 0, in_c = 0;
        for (int64_t e : tg.members) {
            if (e < 0 || e >= E) continue;
            if (final_is_hot[(size_t) e]) ++in_h; else ++in_c;
        }
        if (in_h <= 0 || in_c <= 0) continue; // not split across the final hot/cold boundary
        const int64_t sz = in_h + in_c;
        const bool better = !have_tie ||
                            (tg.zero_ev && !best_zero) ||
                            (tg.zero_ev == best_zero && sz > best_size);
        if (better) {
            have_tie       = true;
            best_zero      = tg.zero_ev;
            best_size      = sz;
            ev.tie_size    = sz;
            ev.tie_in_hot  = in_h;
            ev.tie_in_cold = in_c;
            ev.tie_score   = tg.zero_ev ? 0.0 : tg.gain_score;
        }
    }
    return ev;
}

} // namespace

double amp_m5_layer_norm_denom(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt) {
    const double gscale = layer_gate_sq_scale(L, opt);
    double denom = 1.0;
    if (!layer_norm_denom_checked(L, opt, gscale, &denom, nullptr)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return denom;
}

double amp_m5_expert_gain(const AmpM5LayerInput & L, const AmpM5AllocOptions & opt, int64_t e, double layer_norm_denom) {
    if (e < 0 || (size_t) e >= L.usage.size()) return 0.0;
    const bool legacy = is_legacy_layer(L, opt);
    const double gscale = legacy ? 0.0 : layer_gate_sq_scale(L, opt);
    double denom = 1.0;
    if (opt.layer_norm_ranking) {
        if (std::isfinite(layer_norm_denom) && layer_norm_denom > 0.0) {
            denom = layer_norm_denom;
        } else {
            if (!layer_norm_denom_checked(L, opt, gscale, &denom, nullptr)) return 0.0;
        }
    }
    return expert_gain_fast(L, opt, e, gscale, denom, legacy);
}

std::vector<AmpM5RankedExpert> amp_m5_rank_experts(const std::vector<AmpM5LayerInput> & layers,
                                                   const AmpM5AllocOptions & opt,
                                                   const AmpM5Plan * cold_only_plan) {
    std::vector<AmpM5RankedExpert> rows;
    for (size_t li = 0; li < layers.size(); ++li) {
        const AmpM5LayerInput & L = layers[li];
        const AmpM5LayerPlan * lp = (cold_only_plan && li < cold_only_plan->layers.size()) ? &cold_only_plan->layers[li] : nullptr;
        const bool legacy = is_legacy_layer(L, opt);
        const double gscale = legacy ? 0.0 : layer_gate_sq_scale(L, opt);
        double denom = 1.0;
        if (opt.layer_norm_ranking) {
            double sum = 0.0;
            bool bad_sum = false;
            for (int64_t e = 0; e < (int64_t) L.usage.size(); ++e) {
                if (lp && (size_t) e < lp->is_hot.size() && lp->is_hot[(size_t) e]) continue;
                const double r = expert_raw_gain(L, opt, e, gscale);
                if (!std::isfinite(r)) { bad_sum = true; break; }
                if (r > 0.0) sum += r;
            }
            if (bad_sum || !std::isfinite(sum)) {
                denom = std::numeric_limits<double>::quiet_NaN();
            } else {
                denom = (sum > 0.0) ? sum : 1.0;
            }
        }
        for (int64_t e = 0; e < (int64_t) L.usage.size(); ++e) {
            if (lp && (size_t) e < lp->is_hot.size() && lp->is_hot[(size_t) e]) continue;
            const double raw = expert_raw_gain(L, opt, e, gscale);
            const double sc  = (opt.layer_norm_ranking && !std::isfinite(denom))
                ? std::numeric_limits<double>::quiet_NaN()
                : expert_gain_fast(L, opt, e, gscale, denom, legacy);
            AmpM5RankedExpert r;
            r.layer_idx  = L.layer_idx;
            r.expert_idx = e;
            r.raw_score  = raw;
            r.score      = sc;
            rows.push_back(r);
        }
    }
    std::stable_sort(rows.begin(), rows.end(), [](const AmpM5RankedExpert & a, const AmpM5RankedExpert & b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_idx < b.expert_idx;
    });
    return rows;
}

bool amp_m5_build_perm(const std::vector<uint8_t> & is_hot, std::vector<uint16_t> & perm,
                       int64_t * n_hot, int64_t * n_cold, std::string * err) {
    const int64_t E = (int64_t) is_hot.size();
    if (E < 2 || E > 32767) {
        if (err) *err = "m5 perm: expert count must be 2..32767 for the u16 slot encoding";
        return false;
    }
    perm.assign((size_t) E, 0);
    int64_t h = 0, c = 0;
    for (int64_t e = 0; e < E; ++e) {
        if (is_hot[(size_t) e]) perm[(size_t) e] = (uint16_t) (h++ & 0x7FFF);
        else                    perm[(size_t) e] = (uint16_t) (0x8000u | (uint16_t) (c++ & 0x7FFF));
    }
    if (h == 0 || c == 0) {
        if (err) *err = "m5 perm: a layer must keep both a hot and a cold group";
        return false;
    }
    if (n_hot)  *n_hot  = h;
    if (n_cold) *n_cold = c;
    return true;
}

double amp_m5_plan_loss(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt, const AmpM5Plan & plan) {
    double s = 0.0;
    for (size_t i = 0; i < plan.layers.size() && i < layers.size(); ++i) {
        const AmpM5LayerInput & L = layers[i];
        const bool legacy = is_legacy_layer(L, opt);
        const double gscale = legacy ? 0.0 : layer_gate_sq_scale(L, opt);
        double denom = 1.0;
        if (opt.layer_norm_ranking) {
            if (!layer_norm_denom_checked(L, opt, gscale, &denom, nullptr)) return std::numeric_limits<double>::quiet_NaN();
        }
        const int64_t E = std::min<int64_t>(plan.layers[i].n_expert, (int64_t) L.usage.size());
        for (int64_t e = 0; e < E; ++e) {
            const bool hot = ((size_t) e < plan.layers[i].is_hot.size() && plan.layers[i].is_hot[(size_t) e] != 0u);
            double term = 0.0;
            if (legacy) {
                const double er = err_of(hot ? L.err_hot : L.err_cold, e, hot ? opt.err_hot_default : opt.err_cold_default);
                term = (clean(L.usage[(size_t) e]) * L.sens) * er;
            } else {
                const double er    = expert_tier_err(L, opt, e, hot);
                const double w_imp = expert_usage_weight(L, opt, e, gscale);
                const double e_mul = (!L.energy.empty() && (size_t) e < L.energy.size()) ? clean(L.energy[(size_t) e]) : 1.0;
                const double num   = w_imp * er * e_mul;
                term = opt.layer_norm_ranking ? (L.sens * (num / denom)) : (L.sens * num);
            }
            if (!std::isfinite(term)) return std::numeric_limits<double>::quiet_NaN();
            s += term;
        }
        if (!std::isfinite(s)) return std::numeric_limits<double>::quiet_NaN();
    }
    return s;
}

bool amp_m5_plan_experts(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt,
                         AmpM5Plan & out, std::string * err) {
    if (!check_inputs(layers, opt, err)) return false;
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };

    const int64_t step = opt.hot_step;
    const uint64_t delta = opt.bytes_hot - opt.bytes_cold;
    uint64_t step_bytes = 0;
    if (!checked_mul_u64((uint64_t) step, delta, &step_bytes) || step_bytes == 0u) {
        return fail("m5 plan: hot_step * (bytes_hot - bytes_cold) overflowed uint64_t");
    }

    struct Work {
        std::vector<double>       gain;       // [E] per-expert gain (layer-normalized if opt.layer_norm_ranking)
        std::vector<double>       freq;       // [E] per-token access frequency f(L, e) in [0, 1]
        std::vector<int64_t>      order;      // experts, best gain first (ties: lower index first)
        std::vector<double>       step_gain;  // gain of each whole step in that order
        std::vector<uint8_t>      is_hot;     // [E] live hot membership
        std::vector<StepTieGroup> tie_groups; // recorded cutoff tie populations for every accepted step
        int64_t                   min_steps = 0;
        int64_t                   max_steps = 0;
        int64_t                   taken     = 0; // steps beyond min_steps
    };
    std::vector<Work> W(layers.size());

    uint64_t base_bytes = 0, initial_extra = 0, max_extra = 0;
    for (size_t li = 0; li < layers.size(); ++li) {
        const AmpM5LayerInput & L = layers[li];
        const int64_t E = (int64_t) L.usage.size();
        Work & w = W[li];
        w.min_steps = (opt.min_hot + step - 1) / step;
        w.max_steps = (E - opt.min_cold) / step;
        if (w.min_steps > w.max_steps) {
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " cannot keep min_hot=" + std::to_string(opt.min_hot) +
                        " and min_cold=" + std::to_string(opt.min_cold) + " with hot_step=" + std::to_string(opt.hot_step) +
                        " in " + std::to_string(E) + " experts");
        }
        const bool legacy = is_legacy_layer(L, opt);
        const double gscale = legacy ? 0.0 : layer_gate_sq_scale(L, opt);
        double lnorm = 1.0;
        if (opt.layer_norm_ranking) {
            if (!layer_norm_denom_checked(L, opt, gscale, &lnorm, err)) return false;
        }
        w.gain.resize((size_t) E);
        w.freq.resize((size_t) E, 0.0);
        double sum_u = 0.0;
        for (int64_t e = 0; e < E; ++e) {
            if (!expert_gain_checked(L, opt, e, gscale, lnorm, legacy, &w.gain[(size_t) e], err)) return false;
            sum_u += clean(L.usage[(size_t) e]);
        }
        if (!std::isfinite(sum_u)) {
            return fail("m5 plan: layer " + std::to_string(L.layer_idx) + " usage sum overflowed");
        }
        for (int64_t e = 0; e < E; ++e) {
            const double f = (sum_u > 0.0) ? (opt.topk_per_token * clean(L.usage[(size_t) e]) / sum_u) : 0.0;
            w.freq[(size_t) e] = std::clamp(f, 0.0, 1.0);
        }
        w.order.resize((size_t) E);
        for (int64_t e = 0; e < E; ++e) w.order[(size_t) e] = e;
        std::stable_sort(w.order.begin(), w.order.end(), [&](int64_t a, int64_t b) {
            if (w.gain[(size_t) a] != w.gain[(size_t) b]) return w.gain[(size_t) a] > w.gain[(size_t) b];
            return a < b;
        });
        w.step_gain.assign((size_t) w.max_steps, 0.0);
        for (int64_t s = 0; s < w.max_steps; ++s) {
            double acc = 0.0;
            for (int64_t k = 0; k < step; ++k) acc += w.gain[(size_t) w.order[(size_t) (s * step + k)]];
            if (!std::isfinite(acc)) {
                return fail("m5 plan: non-finite step gain sum in layer " + std::to_string(L.layer_idx));
            }
            w.step_gain[(size_t) s] = acc;
        }
        w.is_hot.assign((size_t) E, 0u);
        const int64_t n_mand = w.min_steps * step;
        for (int64_t k = 0; k < n_mand; ++k) {
            w.is_hot[(size_t) w.order[(size_t) k]] = 1u;
        }
        // Record mandatory cutoff tie population (if the mandatory cutoff straddles equal-gain experts).
        if (n_mand > 0 && n_mand < E) {
            const double g_cut = w.gain[(size_t) w.order[(size_t) (n_mand - 1)]];
            const double g_nxt = w.gain[(size_t) w.order[(size_t) n_mand]];
            if (g_cut == g_nxt) {
                StepTieGroup tg;
                tg.gain_score = g_cut;
                tg.zero_ev    = (g_cut == 0.0);
                for (int64_t e = 0; e < E; ++e) {
                    if (w.gain[(size_t) e] == g_cut) {
                        tg.members.push_back(e);
                        if (clean(L.usage[(size_t) e]) == 0.0) tg.zero_ev = true;
                    }
                }
                w.tie_groups.push_back(std::move(tg));
            }
        }
        uint64_t lb = 0, ie = 0, me = 0;
        if (!checked_mul_u64((uint64_t) E, opt.bytes_cold, &lb) ||
            !checked_add_u64(base_bytes, lb, &base_bytes) ||
            !checked_mul_u64((uint64_t) w.min_steps, step_bytes, &ie) ||
            !checked_add_u64(initial_extra, ie, &initial_extra) ||
            !checked_mul_u64((uint64_t) w.max_steps, step_bytes, &me) ||
            !checked_add_u64(max_extra, me, &max_extra)) {
            return fail("m5 plan: byte accounting overflowed uint64_t");
        }
    }
    uint64_t min_required = 0;
    if (!checked_add_u64(base_bytes, initial_extra, &min_required)) {
        return fail("m5 plan: minimum required bytes overflowed uint64_t");
    }
    if (opt.budget_bytes < min_required) {
        return fail("m5 plan: budget " + std::to_string(opt.budget_bytes) + " B is below the floor " +
                    std::to_string(min_required) + " B (every expert cold plus min_hot hot experts per layer)");
    }

    // Global-cache Che-LRU miss & eviction-externality proxy:
    // Characteristic time tau solves sum_i (-expm1(-f_i * tau)) * size_i = cache_cap.
    // Hit prob P_hit(i) = -expm1(-f_i * tau), Miss prob P_miss(i) = exp(-f_i * tau).
    // Total global-cache LRU miss bytes/token: M = sum_i f_i * P_miss(i) * size_i.
    // Exact implicit derivative of M w.r.t. size_k:
    // dM / d(size_k) = f_k * P_miss(k) + P_hit(k) * (sum_i f_i^2 * P_miss(i) * size_i) / M
    // Solved with safeguarded Newton-bisection using -expm1 and explicit residual verification (M7).
    struct FreqRef { size_t li; int64_t e; double f; };
    std::vector<FreqRef> active_freq;
    {
        size_t tot_e = 0;
        for (const auto & L : layers) tot_e += L.usage.size();
        active_freq.reserve(tot_e);
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int64_t e = 0; e < (int64_t) layers[li].usage.size(); ++e) {
                const double f = W[li].freq[(size_t) e];
                if (f > 0.0) active_freq.push_back({ li, e, f });
            }
        }
    }
    if ((opt.pcie_cost_weight > 0.0 || opt.max_pcie_growth > 0.0) && opt.cache_bytes == 0u) {
        return fail("m5 plan: explicit cache_bytes (--cache-gib) is required when PCIe cost modeling is enabled");
    }
    const double cache_cap = (opt.cache_bytes > 0u) ? (double) opt.cache_bytes : 0.0;
    std::vector<std::vector<double>> delta_pcie(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) delta_pcie[li].assign(layers[li].usage.size(), 0.0);

    double last_tau = 0.0;
    double last_active_ws = 0.0;

    auto recompute_cache_state = [&](bool fill_delta_pcie, double * out_miss, double * out_tau, double tau_hint, std::string * num_err) -> bool {
        if (cache_cap <= 0.0) {
            if (fill_delta_pcie) {
                for (size_t li = 0; li < layers.size(); ++li) {
                    std::fill(delta_pcie[li].begin(), delta_pcie[li].end(), 0.0);
                }
            }
            if (out_miss) *out_miss = 0.0;
            if (out_tau)  *out_tau  = 0.0;
            return true;
        }
        double active_ws = 0.0;
        for (const auto & fr : active_freq) {
            active_ws += W[fr.li].is_hot[(size_t) fr.e] ? (double) opt.bytes_hot : (double) opt.bytes_cold;
        }
        if (fill_delta_pcie) last_active_ws = active_ws;
        if (active_ws <= cache_cap) {
            if (fill_delta_pcie) {
                for (size_t li = 0; li < layers.size(); ++li) {
                    std::fill(delta_pcie[li].begin(), delta_pcie[li].end(), 0.0);
                }
            }
            if (out_miss) *out_miss = 0.0;
            if (out_tau)  *out_tau  = 0.0;
            return true;
        }

        auto eval_occ_d = [&](double tau, double * occ_out, double * docc_out) {
            double occ = 0.0, docc = 0.0;
            for (const auto & fr : active_freq) {
                const double sz = W[fr.li].is_hot[(size_t) fr.e] ? (double) opt.bytes_hot : (double) opt.bytes_cold;
                const double ft = fr.f * tau;
                const double ph = -std::expm1(-ft);
                const double pm = std::exp(-ft);
                occ  += ph * sz;
                docc += fr.f * pm * sz;
            }
            *occ_out  = occ;
            *docc_out = docc;
        };

        auto eval_occ = [&](double tau) -> double {
            double occ = 0.0;
            for (const auto & fr : active_freq) {
                const double sz = W[fr.li].is_hot[(size_t) fr.e] ? (double) opt.bytes_hot : (double) opt.bytes_cold;
                occ += (-std::expm1(-fr.f * tau)) * sz;
            }
            return occ;
        };

        // Bracket the unique root tau* > 0 of eval_occ(tau) == cache_cap.
        double lo = 0.0, hi = 1.0;
        if (tau_hint > 0.0 && std::isfinite(tau_hint)) {
            const double occ_h = eval_occ(tau_hint);
            if (occ_h >= cache_cap) {
                hi = tau_hint;
                lo = tau_hint * 0.5;
                while (lo > 1e-300 && eval_occ(lo) > cache_cap) {
                    hi = lo;
                    lo *= 0.5;
                }
                if (eval_occ(lo) > cache_cap) lo = 0.0;
            } else {
                lo = tau_hint;
                hi = tau_hint * 2.0;
                while (eval_occ(hi) < cache_cap && hi < 1e300) {
                    lo = hi;
                    hi *= 2.0;
                }
            }
        } else {
            while (eval_occ(hi) < cache_cap && hi < 1e300) {
                lo = hi;
                hi *= 2.0;
            }
        }

        const double occ_hi = eval_occ(hi);
        if (!std::isfinite(occ_hi) || occ_hi < cache_cap) {
            if (num_err) *num_err = "m5 plan: Che-LRU solver failed to bracket characteristic time tau (extreme frequency/cache ratio)";
            return false;
        }

        // Safeguarded Newton-bisection on strictly increasing, strictly concave F(tau) = occ(tau) - cache_cap.
        double tau = (tau_hint > lo && tau_hint < hi) ? tau_hint : (0.5 * (lo + hi));
        double occ = 0.0, docc = 0.0;
        const double abs_tol = 1e-12 * std::max(1.0, cache_cap);
        for (int it = 0; it < 100; ++it) {
            eval_occ_d(tau, &occ, &docc);
            const double fval = occ - cache_cap;
            if (fval < 0.0) lo = tau; else hi = tau;
            if (std::fabs(fval) <= abs_tol || (hi - lo) <= 1e-14 * std::max(1.0, hi)) break;
            double next_tau = 0.5 * (lo + hi);
            if (docc > 0.0 && std::isfinite(docc)) {
                const double newton = tau - fval / docc;
                if (std::isfinite(newton) && newton > lo && newton < hi) {
                    next_tau = newton;
                }
            }
            if (next_tau == tau) break;
            tau = next_tau;
        }
        eval_occ_d(tau, &occ, &docc);
        const double resid_limit = 1e-6 * std::max(1.0, cache_cap);
        if (!std::isfinite(tau) || !std::isfinite(occ) || std::fabs(occ - cache_cap) > resid_limit) {
            if (num_err) *num_err = "m5 plan: Che-LRU solver occupancy residual exceeded tolerance (" +
                                    std::to_string(std::fabs(occ - cache_cap)) + " > " + std::to_string(resid_limit) + ")";
            return false;
        }

        double m1 = 0.0, m2 = 0.0;
        for (const auto & fr : active_freq) {
            const double sz = W[fr.li].is_hot[(size_t) fr.e] ? (double) opt.bytes_hot : (double) opt.bytes_cold;
            const double pm = std::exp(-fr.f * tau);
            const double term = fr.f * pm * sz;
            m1 += term;
            m2 += fr.f * term;
        }
        if (!std::isfinite(m1) || !std::isfinite(m2)) {
            if (num_err) *num_err = "m5 plan: Che-LRU miss traffic overflowed to non-finite";
            return false;
        }
        if (fill_delta_pcie) {
            const double f_eff_evict = (m1 > 0.0) ? (m2 / m1) : 0.0;
            if (!std::isfinite(f_eff_evict)) {
                if (num_err) *num_err = "m5 plan: Che-LRU eviction rate overflowed to non-finite";
                return false;
            }
            for (size_t li = 0; li < layers.size(); ++li) {
                std::fill(delta_pcie[li].begin(), delta_pcie[li].end(), 0.0);
            }
            for (const auto & fr : active_freq) {
                const double ft = fr.f * tau;
                const double pm = std::exp(-ft);
                const double ph = -std::expm1(-ft);
                const double dp = (fr.f * pm + ph * f_eff_evict) * (double) delta;
                if (!std::isfinite(dp)) {
                    if (num_err) *num_err = "m5 plan: Che-LRU marginal PCIe delta overflowed to non-finite";
                    return false;
                }
                delta_pcie[fr.li][(size_t) fr.e] = dp;
            }
        }
        if (out_miss) *out_miss = m1;
        if (out_tau)  *out_tau  = tau;
        return true;
    };

    double base_miss_bytes = 0.0;
    {
        std::string nerr;
        if (!recompute_cache_state(/*fill_delta_pcie=*/true, &base_miss_bytes, &last_tau, 0.0, &nerr)) {
            return fail(nerr);
        }
    }
    double curr_miss_bytes = base_miss_bytes;

    auto pcie_cap_exceeded = [&](double cand_miss) -> bool {
        if (!(opt.max_pcie_growth > 0.0)) return false;
        if (!std::isfinite(cand_miss)) return true;
        if (base_miss_bytes == 0.0) {
            return cand_miss > 0.0;
        }
        const double limit = base_miss_bytes * (1.0 + opt.max_pcie_growth);
        if (!std::isfinite(limit)) return false;
        // Strictly relative tolerance scaled to the actual limit (never absolute 1e-12!).
        const double tol = 1e-12 * limit;
        return cand_miss > limit + tol;
    };

    const uint64_t room = opt.budget_bytes - min_required;
    const uint64_t max_steps_budget = room / step_bytes;
    const bool use_pcie_model = (opt.pcie_cost_weight > 0.0 || opt.max_pcie_growth > 0.0 || opt.min_gain_per_cost > 0.0);
    std::string stop_reason = "budget";

    if (!use_pcie_model) {
        // Legacy pure-byte mode: exact static optimal step selection.
        struct Cand { double gain; size_t li; int32_t layer_idx; int64_t s; };
        std::vector<Cand> cand;
        for (size_t li = 0; li < layers.size(); ++li) {
            for (int64_t s = W[li].min_steps; s < W[li].max_steps; ++s) {
                if (W[li].step_gain[(size_t) s] > 0.0) cand.push_back({ W[li].step_gain[(size_t) s], li, layers[li].layer_idx, s });
            }
        }
        std::stable_sort(cand.begin(), cand.end(), [](const Cand & a, const Cand & b) {
            if (a.gain != b.gain)           return a.gain > b.gain;
            if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
            return a.s < b.s;
        });
        uint64_t n_take = max_steps_budget;
        const uint64_t max_room_needed = max_extra - initial_extra;
        if (room >= max_room_needed) n_take = cand.size();
        if (n_take >= cand.size()) {
            n_take = cand.size();
            uint64_t total_opt_cap = 0;
            for (size_t li = 0; li < layers.size(); ++li) total_opt_cap += (uint64_t) (W[li].max_steps - W[li].min_steps);
            stop_reason = (cand.size() == total_opt_cap) ? "all_hot" : "no_positive_gain";
        } else {
            stop_reason = "budget";
        }
        for (uint64_t i = 0; i < n_take; ++i) W[cand[(size_t) i].li].taken += 1;
        for (size_t li = 0; li < layers.size(); ++li) {
            const int64_t E = (int64_t) layers[li].usage.size();
            const int64_t n_hot = (W[li].min_steps + W[li].taken) * step;
            for (int64_t k = 0; k < n_hot; ++k) W[li].is_hot[(size_t) W[li].order[(size_t) k]] = 1u;
            // Record final cutoff tie for this layer (in static mode, order is pure gain desc).
            if (W[li].taken > 0 && n_hot > 0 && n_hot < E) {
                const double g_cut = W[li].gain[(size_t) W[li].order[(size_t) (n_hot - 1)]];
                const double g_nxt = W[li].gain[(size_t) W[li].order[(size_t) n_hot]];
                if (g_cut == g_nxt) {
                    StepTieGroup tg;
                    tg.gain_score = g_cut;
                    tg.zero_ev    = (g_cut == 0.0);
                    for (int64_t e = 0; e < E; ++e) {
                        if (W[li].gain[(size_t) e] == g_cut) {
                            tg.members.push_back(e);
                            if (clean(layers[li].usage[(size_t) e]) == 0.0) tg.zero_ev = true;
                        }
                    }
                    W[li].tie_groups.push_back(std::move(tg));
                }
            }
        }
    } else {
        // Cache-miss-aware iterative allocation with exact Dinkelbach fixed-cardinality batch optimization (M9),
        // finite boundary-crossing cost evaluation (B2), cap-constrained fallback search (M9), and per-step
        // Che-LRU eviction-externality recomputation.
        const double step_res_bytes = (double) step_bytes;
        // 0 = unconstrained Dinkelbach, 1 = cap-constrained search, 2 = blocked (no feasible step fits cap)
        std::vector<uint8_t> layer_cap_stage(layers.size(), 0u);
        std::vector<int64_t> cold_ids;

        struct LayerCandidate {
            bool                      valid = false;
            double                    score = -1.0;
            std::vector<int64_t>      picks;
            std::vector<StepTieGroup> tie_groups;
            bool                      cap_verified = false;
            double                    verified_miss = 0.0;
        };

        auto eval_exact_step_miss = [&](size_t li, const std::vector<int64_t> & picks, double * out_miss, std::string * nerr) -> bool {
            for (int64_t e : picks) W[li].is_hot[(size_t) e] = 1u;
            const bool ok = recompute_cache_state(/*fill_delta_pcie=*/false, out_miss, nullptr, last_tau, nerr);
            for (int64_t e : picks) W[li].is_hot[(size_t) e] = 0u;
            return ok;
        };

        // Evaluate a candidate batch's true objective score (handling finite boundary-crossing when active_ws <= cache_cap).
        auto score_batch = [&](size_t li, const std::vector<int64_t> & picks,
                               double * out_score, double * out_exact_miss, bool * out_have_exact, std::string * nerr) -> bool {
            double sg = 0.0, spcie = 0.0;
            int64_t n_act = 0;
            for (int64_t e : picks) {
                sg    += W[li].gain[(size_t) e];
                spcie += delta_pcie[li][(size_t) e];
                if (W[li].freq[(size_t) e] > 0.0) ++n_act;
            }
            if (!(sg > 0.0)) { *out_score = -1.0; return true; }

            *out_have_exact = false;
            if (curr_miss_bytes == 0.0 && last_active_ws + (double) n_act * (double) delta > cache_cap) {
                // Promotion crosses the fully-resident cache boundary: evaluate exact finite miss bytes!
                double exact_miss = 0.0;
                if (!eval_exact_step_miss(li, picks, &exact_miss, nerr)) return false;
                spcie = exact_miss;
                *out_exact_miss = exact_miss;
                *out_have_exact = true;
            }
            const double pcie_term = opt.pcie_cost_weight * spcie;
            const double denom = step_res_bytes + pcie_term;
            if (!std::isfinite(pcie_term) || !std::isfinite(denom) || !(denom > 0.0)) {
                if (nerr) *nerr = "m5 plan: effective step cost overflowed to non-finite";
                return false;
            }
            const double sc = sg / denom;
            if (!std::isfinite(sc)) {
                if (nerr) *nerr = "m5 plan: step gain/cost ratio overflowed to non-finite";
                return false;
            }
            *out_score = sc;
            return true;
        };

        // Build cutoff tie group for a sorted/partitioned cold_ids prefix of size `step` under key_fn(e) and gain(e).
        auto record_cutoff_tie = [&](size_t li, const std::vector<int64_t> & pool,
                                     const std::vector<double> & keys, int64_t cut_e, StepTieGroup & tg) {
            tg = {};
            const double cut_k = keys[(size_t) cut_e];
            const double cut_g = W[li].gain[(size_t) cut_e];
            tg.gain_score = cut_g;
            tg.zero_ev    = (cut_g == 0.0);
            for (int64_t e : pool) {
                if (keys[(size_t) e] == cut_k && W[li].gain[(size_t) e] == cut_g) {
                    tg.members.push_back(e);
                    if (clean(layers[li].usage[(size_t) e]) == 0.0) tg.zero_ev = true;
                }
            }
        };

        // Record EVERY split equivalence class in `sel` across the COMPLETE eligible population
        // `full_pool` (verifying 1-swap cap feasibility when `verify_cap_swaps` is true so peeled or prefix-truncated
        // identical candidates NEVER hide a split tie!).
        auto record_split_ties = [&](size_t li, const std::vector<int64_t> & sel,
                                     const std::vector<int64_t> & full_pool,
                                     const std::vector<double> & keys, bool verify_cap_swaps,
                                     std::vector<StepTieGroup> & out_tgs, std::string * nerr) -> bool {
            out_tgs.clear();
            if (sel.empty()) return true;
            const int64_t E = (int64_t) layers[li].usage.size();
            if (!verify_cap_swaps) {
                size_t cut_pos = 0;
                for (size_t k = 1; k < sel.size(); ++k) {
                    const int64_t e = sel[k], ce = sel[cut_pos];
                    const bool worse = (keys[(size_t) e] < keys[(size_t) ce]) ||
                                       (keys[(size_t) e] == keys[(size_t) ce] &&
                                        W[li].gain[(size_t) e] < W[li].gain[(size_t) ce]);
                    if (worse) cut_pos = k;
                }
                StepTieGroup tg;
                record_cutoff_tie(li, full_pool, keys, sel[cut_pos], tg);
                if (!tg.members.empty()) out_tgs.push_back(std::move(tg));
                return true;
            }
            std::vector<uint8_t> in_sel((size_t) E, 0u);
            for (int64_t e : sel) in_sel[(size_t) e] = 1u;

            // Group selected experts by exact (key, gain) equivalence class and evaluate interchangeability against
            // EVERY distinct selected (delta_pcie, freq) representative within each class (N2).
            // Only selected representatives that actually admit a feasible 1-for-1 swap with an unselected peer
            // are included in the tie group, guaranteeing exact, order-invariant tie counts without overcounting
            // strictly cheaper non-swappable selected members.
            std::vector<uint8_t> cls_done(sel.size(), 0u);
            std::vector<int64_t> swap_sel = sel;
            for (size_t sp = 0; sp < sel.size(); ++sp) {
                if (cls_done[sp]) continue;
                const int64_t rep = sel[sp];
                const double rep_k = keys[(size_t) rep];
                const double rep_g = W[li].gain[(size_t) rep];
                struct SelectedRep {
                    size_t sel_pos;
                    int64_t expert_id;
                    std::vector<int64_t> sel_members;
                    bool has_swap = false;
                };
                std::vector<SelectedRep> class_reps;
                for (size_t j = sp; j < sel.size(); ++j) {
                    const int64_t sj = sel[j];
                    if (keys[(size_t) sj] == rep_k && W[li].gain[(size_t) sj] == rep_g) {
                        cls_done[j] = 1u;
                        size_t found = SIZE_MAX;
                        for (size_t r = 0; r < class_reps.size(); ++r) {
                            const int64_t rid = class_reps[r].expert_id;
                            if (delta_pcie[li][(size_t) sj] == delta_pcie[li][(size_t) rid] &&
                                W[li].freq[(size_t) sj] == W[li].freq[(size_t) rid]) {
                                found = r;
                                break;
                            }
                        }
                        if (found == SIZE_MAX) {
                            class_reps.push_back(SelectedRep{ j, sj, { sj }, false });
                        } else {
                            class_reps[found].sel_members.push_back(sj);
                        }
                    }
                }
                std::vector<int64_t> unsel_equiv;
                for (int64_t e : full_pool) {
                    if (in_sel[(size_t) e]) continue;
                    if (keys[(size_t) e] != rep_k || W[li].gain[(size_t) e] != rep_g) continue;
                    bool any_feas = false;
                    for (auto & cr : class_reps) {
                        bool feas = false;
                        if (delta_pcie[li][(size_t) e] == delta_pcie[li][(size_t) cr.expert_id] &&
                            W[li].freq[(size_t) e] == W[li].freq[(size_t) cr.expert_id]) {
                            feas = true;
                        } else {
                            swap_sel[cr.sel_pos] = e;
                            double cm_swap = 0.0;
                            const bool ok_ev = eval_exact_step_miss(li, swap_sel, &cm_swap, nerr);
                            swap_sel[cr.sel_pos] = cr.expert_id;
                            if (!ok_ev) return false;
                            if (!pcie_cap_exceeded(cm_swap)) feas = true;
                        }
                        if (feas) {
                            cr.has_swap = true;
                            any_feas = true;
                        }
                    }
                    if (any_feas) {
                        unsel_equiv.push_back(e);
                    }
                }
                if (!unsel_equiv.empty()) {
                    std::vector<int64_t> members;
                    bool zev = (rep_g == 0.0);
                    for (const auto & cr : class_reps) {
                        if (!cr.has_swap) continue;
                        for (int64_t sj : cr.sel_members) {
                            members.push_back(sj);
                            if (clean(layers[li].usage[(size_t) sj]) == 0.0) zev = true;
                        }
                    }
                    for (int64_t e : unsel_equiv) {
                        members.push_back(e);
                        if (clean(layers[li].usage[(size_t) e]) == 0.0) zev = true;
                    }
                    std::sort(members.begin(), members.end());
                    StepTieGroup tg;
                    tg.members    = std::move(members);
                    tg.gain_score = rep_g;
                    tg.zero_ev    = zev;
                    out_tgs.push_back(std::move(tg));
                }
            }
            return true;
        };

        // Exact Dinkelbach optimizer for fixed-cardinality `step` with effective PCIe weight `w_eff`.
        // Reconstructs ALL split equivalence classes over the COMPLETE eligible population `full_pool`.
        auto solve_dinkelbach = [&](size_t li, const std::vector<int64_t> & pool,
                                    const std::vector<int64_t> & full_pool, bool verify_cap_swaps, double w_eff,
                                    std::vector<int64_t> & out_picks, std::vector<StepTieGroup> & out_tgs,
                                    double * out_score, double * out_exact_miss, bool * out_have_exact,
                                    std::string * nerr) -> bool {
            const int64_t E = (int64_t) layers[li].usage.size();
            std::vector<double> item_cost((size_t) E, 0.0);
            for (int64_t e : full_pool) {
                const double c = (double) delta + w_eff * delta_pcie[li][(size_t) e];
                if (!std::isfinite(c) || !(c > 0.0)) {
                    if (nerr) *nerr = "m5 plan: per-expert effective cost overflowed to non-finite";
                    return false;
                }
                item_cost[(size_t) e] = c;
            }
            if ((int64_t) pool.size() < step) {
                *out_score = -1.0;
                return true;
            }

            std::vector<int64_t> work = pool;
            std::vector<double> keys((size_t) E, 0.0);
            double lambda = 0.0;
            double best_ratio = -1.0;
            std::vector<int64_t> best_sel;
            std::vector<int64_t> prev_sel;

            const int max_iters = (w_eff > 0.0) ? 32 : 1;
            for (int it = 0; it < max_iters; ++it) {
                for (int64_t e : work) {
                    const double k = W[li].gain[(size_t) e] - lambda * item_cost[(size_t) e];
                    if (!std::isfinite(k)) {
                        if (nerr) *nerr = "m5 plan: Dinkelbach key overflowed to non-finite";
                        return false;
                    }
                    keys[(size_t) e] = k;
                }
                auto cmp = [&](int64_t a, int64_t b) {
                    if (keys[(size_t) a] != keys[(size_t) b]) return keys[(size_t) a] > keys[(size_t) b];
                    if (W[li].gain[(size_t) a] != W[li].gain[(size_t) b]) return W[li].gain[(size_t) a] > W[li].gain[(size_t) b];
                    return a < b;
                };
                std::nth_element(work.begin(), work.begin() + (ptrdiff_t) step, work.end(), cmp);
                // Sort selected prefix canonically by expert ID for deterministic summation.
                std::sort(work.begin(), work.begin() + (ptrdiff_t) step);
                std::vector<int64_t> cur_sel(work.begin(), work.begin() + (ptrdiff_t) step);
                double sg = 0.0, scost = 0.0;
                for (int64_t e : cur_sel) {
                    sg    += W[li].gain[(size_t) e];
                    scost += item_cost[(size_t) e];
                }
                if (!std::isfinite(sg) || !std::isfinite(scost) || !(scost > 0.0)) {
                    if (nerr) *nerr = "m5 plan: Dinkelbach batch sum overflowed";
                    return false;
                }
                if (!(sg > 0.0)) {
                    // On iter 0 (lambda == 0), top-step by pure gain has sg <= 0 -> no positive-gain step exists.
                    break;
                }
                const double ratio = sg / scost;
                if (!std::isfinite(ratio)) {
                    if (nerr) *nerr = "m5 plan: Dinkelbach ratio overflowed to non-finite";
                    return false;
                }
                if (ratio > best_ratio) {
                    best_ratio = ratio;
                    best_sel   = cur_sel;
                }
                // Scale-relative convergence check (never break on iter 0 pure-gain pass when w_eff > 0!).
                if (it > 0 && (cur_sel == prev_sel || std::fabs(ratio - lambda) <= 1e-12 * ratio)) {
                    break;
                }
                prev_sel = std::move(cur_sel);
                lambda = ratio;
            }

            if (best_sel.empty()) {
                *out_score = -1.0;
                return true;
            }

            // Recompute tie evidence at CONVERGED Dinkelbach keys (best_ratio) across EVERY
            // split equivalence class over the COMPLETE eligible population `full_pool`.
            const double conv_lambda = (w_eff > 0.0) ? best_ratio : 0.0;
            std::vector<double> conv_keys((size_t) E, 0.0);
            for (int64_t e : full_pool) {
                const double k = W[li].gain[(size_t) e] - conv_lambda * item_cost[(size_t) e];
                if (!std::isfinite(k)) {
                    if (nerr) *nerr = "m5 plan: converged Dinkelbach key overflowed to non-finite";
                    return false;
                }
                conv_keys[(size_t) e] = k;
            }
            if (!record_split_ties(li, best_sel, full_pool, conv_keys, verify_cap_swaps, out_tgs, nerr)) {
                return false;
            }
            out_picks = std::move(best_sel);
            return score_batch(li, out_picks, out_score, out_exact_miss, out_have_exact, nerr);
        };

        // Minimum-PCIe subset search (positive-only OR mixed-gain with cheap zero-gain fillers for N4).
        auto solve_min_pcie_step = [&](size_t li, const std::vector<int64_t> & pool, bool verify_cap_swaps, bool allow_mixed,
                                       std::vector<int64_t> & out_picks, std::vector<StepTieGroup> & out_tgs,
                                       double * out_score, double * out_exact_miss, bool * out_have_exact,
                                       std::string * nerr) -> bool {
            const int64_t E = (int64_t) layers[li].usage.size();
            std::vector<int64_t> pos_pool;
            pos_pool.reserve(pool.size());
            for (int64_t e : pool) {
                if (W[li].gain[(size_t) e] > 0.0) pos_pool.push_back(e);
            }
            if (pos_pool.empty()) { *out_score = -1.0; return true; }

            std::vector<int64_t> work;
            if (!allow_mixed && (int64_t) pos_pool.size() >= step) {
                work = std::move(pos_pool);
            } else {
                // Mixed pool: allows cheap zero-gain fillers to complete a feasible positive-net-gain step!
                work = pool;
            }
            std::vector<double> keys((size_t) E, 0.0);
            for (int64_t e : pool) {
                // Negative proxy cost (prefer zero/low delta_pcie, then low freq when delta_pcie==0).
                keys[(size_t) e] = (delta_pcie[li][(size_t) e] > 0.0) ? (-delta_pcie[li][(size_t) e]) : (-W[li].freq[(size_t) e]);
            }
            auto cmp = [&](int64_t a, int64_t b) {
                if (keys[(size_t) a] != keys[(size_t) b]) return keys[(size_t) a] > keys[(size_t) b];
                if (W[li].gain[(size_t) a] != W[li].gain[(size_t) b]) return W[li].gain[(size_t) a] > W[li].gain[(size_t) b];
                return a < b;
            };
            std::nth_element(work.begin(), work.begin() + (ptrdiff_t) step, work.end(), cmp);
            std::vector<int64_t> sel(work.begin(), work.begin() + (ptrdiff_t) step);
            std::sort(sel.begin(), sel.end());
            if (!record_split_ties(li, sel, pool, keys, verify_cap_swaps, out_tgs, nerr)) {
                return false;
            }
            out_picks = std::move(sel);
            return score_batch(li, out_picks, out_score, out_exact_miss, out_have_exact, nerr);
        };

        bool any_blocked_by_cap = false;
        uint64_t steps_committed = 0;
        while (steps_committed < max_steps_budget) {
            size_t best_li = SIZE_MAX;
            LayerCandidate best_cand;

            for (size_t li = 0; li < layers.size(); ++li) {
                if (layer_cap_stage[li] >= 2u) continue;
                if (W[li].min_steps + W[li].taken >= W[li].max_steps) continue;
                const int64_t E = (int64_t) layers[li].usage.size();
                cold_ids.clear();
                cold_ids.reserve((size_t) E);
                for (int64_t e = 0; e < E; ++e) {
                    if (!W[li].is_hot[(size_t) e]) cold_ids.push_back(e);
                }
                if ((int64_t) cold_ids.size() < step) continue;

                LayerCandidate lc;
                std::string nerr;
                if (layer_cap_stage[li] == 0u) {
                    double sc = -1.0, exact_miss = 0.0;
                    bool have_exact = false;
                    // Whenever max_pcie_growth is active, verify cap-swap interchangeability even on
                    // first-pass feasible selections so non-interchangeable equal-key experts never cause false ties.
                    const bool verify_swaps = (opt.max_pcie_growth > 0.0);
                    if (!solve_dinkelbach(li, cold_ids, cold_ids, verify_swaps, opt.pcie_cost_weight,
                                          lc.picks, lc.tie_groups, &sc, &exact_miss, &have_exact, &nerr)) {
                        return fail(nerr);
                    }
                    if (sc > 0.0) {
                        lc.valid = true;
                        lc.score = sc;
                        lc.cap_verified = have_exact;
                        lc.verified_miss = exact_miss;
                        if (have_exact && pcie_cap_exceeded(exact_miss)) {
                            // Unconstrained step already known to exceed cap -> drop straight into cap-constrained search!
                            layer_cap_stage[li] = 1u;
                            lc.valid = false;
                        }
                    }
                }
                if (layer_cap_stage[li] == 1u) {
                    // Cap-constrained search:
                    // - For step == 1: exact globally optimal scan over all positive-gain cold experts in descending
                    // score order, recording ALL feasible ties at the cutoff across the complete cold_ids pool.
                    // - For step > 1: combine offender peeling, strictly positive-gain PCIe prefix search, mixed-gain
                    // PCIe prefix search (retaining inexpensive zero-gain fillers for N4!), scaled PCIe penalties,
                    // and positive + mixed min-PCIe fallbacks — every candidate records ALL split equivalence classes
                    // over the COMPLETE feasible cold_ids population.
                    bool found_feasible = false;
                    if (step == 1) {
                        struct SingleCand {
                            int64_t e;
                            double  sc;
                            double  gain;
                            double  exact_miss;
                            bool    have_exact;
                        };
                        std::vector<SingleCand> cands;
                        cands.reserve(cold_ids.size());
                        for (int64_t e : cold_ids) {
                            if (!(W[li].gain[(size_t) e] > 0.0)) continue;
                            double sc = -1.0, em = 0.0;
                            bool he = false;
                            std::vector<int64_t> one{ e };
                            if (!score_batch(li, one, &sc, &em, &he, &nerr)) return fail(nerr);
                            if (sc > 0.0) cands.push_back({ e, sc, W[li].gain[(size_t) e], em, he });
                        }
                        std::sort(cands.begin(), cands.end(), [](const SingleCand & a, const SingleCand & b) {
                            if (a.sc != b.sc) return a.sc > b.sc;
                            if (a.gain != b.gain) return a.gain > b.gain;
                            return a.e < b.e;
                        });
                        std::vector<int64_t> feas_ties;
                        double best_sc = -1.0, best_gain = 0.0;
                        for (const auto & c : cands) {
                            if (found_feasible && (c.sc < best_sc || (c.sc == best_sc && c.gain < best_gain))) {
                                break; // remaining candidates strictly worse -> cannot win or tie!
                            }
                            double cm = c.exact_miss;
                            if (!c.have_exact) {
                                if (!eval_exact_step_miss(li, { c.e }, &cm, &nerr)) return fail(nerr);
                            }
                            if (pcie_cap_exceeded(cm)) continue;
                            if (!found_feasible) {
                                found_feasible   = true;
                                best_sc          = c.sc;
                                best_gain        = c.gain;
                                lc.valid         = true;
                                lc.score         = c.sc;
                                lc.picks         = { c.e };
                                lc.cap_verified  = true;
                                lc.verified_miss = cm;
                                feas_ties.push_back(c.e);
                            } else {
                                feas_ties.push_back(c.e);
                            }
                        }
                        if (found_feasible) {
                            std::vector<double> sc_keys((size_t) E, 0.0);
                            for (int64_t e : feas_ties) sc_keys[(size_t) e] = best_sc;
                            StepTieGroup tg;
                            record_cutoff_tie(li, feas_ties, sc_keys, lc.picks[0], tg);
                            lc.tie_groups.clear();
                            if (!tg.members.empty()) lc.tie_groups.push_back(std::move(tg));
                        }
                    } else {
                        const double base_w = std::max(1.0, opt.pcie_cost_weight);
                        const double mults[] = { 2.0, 8.0, 32.0, 128.0, 1024.0, 16384.0 };
                        auto try_cand = [&](std::vector<int64_t> && picks, std::vector<StepTieGroup> && tgs, double sc, double exact_miss, bool have_exact) -> bool {
                            if (!(sc > 0.0)) return true;
                            double cm = exact_miss;
                            if (!have_exact) {
                                if (!eval_exact_step_miss(li, picks, &cm, &nerr)) return false;
                            }
                            if (pcie_cap_exceeded(cm)) return true;
                            if (!found_feasible || sc > lc.score) {
                                found_feasible   = true;
                                lc.valid         = true;
                                lc.score         = sc;
                                lc.picks         = std::move(picks);
                                lc.tie_groups    = std::move(tgs);
                                lc.cap_verified  = true;
                                lc.verified_miss = cm;
                            }
                            return true;
                        };
                        // 1. Iterative offender peeling (removes highest-delta_pcie pick on cap breach).
                        {
                            std::vector<int64_t> peel_pool = cold_ids;
                            const int max_peels = std::min<int>((int) cold_ids.size(), 64);
                            for (int p_it = 0; p_it < max_peels && (int64_t) peel_pool.size() >= step; ++p_it) {
                                std::vector<int64_t> picks;
                                std::vector<StepTieGroup> tgs;
                                double sc = -1.0, em = 0.0;
                                bool he = false;
                                if (!solve_dinkelbach(li, peel_pool, cold_ids, /*verify_cap_swaps=*/true,
                                                      opt.pcie_cost_weight, picks, tgs, &sc, &em, &he, &nerr)) return fail(nerr);
                                if (!(sc > 0.0) || picks.empty()) break;
                                double cm = em;
                                if (!he && !eval_exact_step_miss(li, picks, &cm, &nerr)) return fail(nerr);
                                if (!pcie_cap_exceeded(cm)) {
                                    if (!try_cand(std::move(picks), std::move(tgs), sc, cm, true)) return fail(nerr);
                                    break;
                                }
                                // Remove the single worst PCIe offender in `picks` from `peel_pool`.
                                int64_t worst_e = picks[0];
                                for (size_t k = 1; k < picks.size(); ++k) {
                                    const int64_t e = picks[k];
                                    const bool worse =
                                        (delta_pcie[li][(size_t) e] > delta_pcie[li][(size_t) worst_e]) ||
                                        (delta_pcie[li][(size_t) e] == delta_pcie[li][(size_t) worst_e] &&
                                         W[li].freq[(size_t) e] > W[li].freq[(size_t) worst_e]) ||
                                        (delta_pcie[li][(size_t) e] == delta_pcie[li][(size_t) worst_e] &&
                                         W[li].freq[(size_t) e] == W[li].freq[(size_t) worst_e] &&
                                         W[li].gain[(size_t) e] < W[li].gain[(size_t) worst_e]);
                                    if (worse) worst_e = e;
                                }
                                peel_pool.erase(std::remove(peel_pool.begin(), peel_pool.end(), worst_e), peel_pool.end());
                            }
                        }
                        // 2. Separated positive-only AND mixed-gain PCIe prefix searches (handles BOTH zero-prefix
                        // traps AND feasible mixed-gain batches needing inexpensive zero-gain fillers [N4]!).
                        {
                            auto cmp_pcie = [&](int64_t a, int64_t b) {
                                if (delta_pcie[li][(size_t) a] != delta_pcie[li][(size_t) b]) return delta_pcie[li][(size_t) a] < delta_pcie[li][(size_t) b];
                                if (W[li].freq[(size_t) a] != W[li].freq[(size_t) b]) return W[li].freq[(size_t) a] < W[li].freq[(size_t) b];
                                if (W[li].gain[(size_t) a] != W[li].gain[(size_t) b]) return W[li].gain[(size_t) a] > W[li].gain[(size_t) b];
                                return a < b;
                            };
                            std::vector<int64_t> pos_by_pcie, zero_by_pcie, nonpos_by_pcie, pos_zero_by_pcie, all_by_pcie = cold_ids;
                            for (int64_t e : cold_ids) {
                                const double ge = W[li].gain[(size_t) e];
                                if (ge > 0.0) {
                                    pos_by_pcie.push_back(e);
                                    pos_zero_by_pcie.push_back(e);
                                } else {
                                    nonpos_by_pcie.push_back(e);
                                    if (ge == 0.0) {
                                        zero_by_pcie.push_back(e);
                                        pos_zero_by_pcie.push_back(e);
                                    }
                                }
                            }
                            std::sort(pos_by_pcie.begin(),      pos_by_pcie.end(),      cmp_pcie);
                            std::sort(zero_by_pcie.begin(),     zero_by_pcie.end(),     cmp_pcie);
                            std::sort(nonpos_by_pcie.begin(),   nonpos_by_pcie.end(),   cmp_pcie);
                            std::sort(pos_zero_by_pcie.begin(), pos_zero_by_pcie.end(), cmp_pcie);
                            std::sort(all_by_pcie.begin(),      all_by_pcie.end(),      cmp_pcie);
                            auto eval_subpool = [&](const std::vector<int64_t> & sub, bool * out_feas) -> bool {
                                *out_feas = false;
                                if ((int64_t) sub.size() < step) return true;
                                std::vector<int64_t> picks;
                                std::vector<StepTieGroup> tgs;
                                double sc = -1.0, em = 0.0;
                                bool he = false;
                                if (!solve_dinkelbach(li, sub, cold_ids, /*verify_cap_swaps=*/true,
                                                      opt.pcie_cost_weight, picks, tgs, &sc, &em, &he, &nerr)) return false;
                                if (sc > 0.0 && !picks.empty()) {
                                    double cm = em;
                                    if (!he && !eval_exact_step_miss(li, picks, &cm, &nerr)) return false;
                                    if (!pcie_cap_exceeded(cm)) {
                                        *out_feas = true;
                                        if (!try_cand(std::move(picks), std::move(tgs), sc, cm, true)) return false;
                                    }
                                }
                                return true;
                            };
                            auto search_sorted_prefixes = [&](const std::vector<int64_t> & sorted_vec, int64_t min_k) -> bool {
                                const int64_t n_vec = (int64_t) sorted_vec.size();
                                if (n_vec < min_k) return true;
                                auto eval_k = [&](int64_t k, bool * out_f) -> bool {
                                    std::vector<int64_t> prefix(sorted_vec.begin(), sorted_vec.begin() + (ptrdiff_t) k);
                                    return eval_subpool(prefix, out_f);
                                };
                                if (n_vec - min_k <= 64) {
                                    for (int64_t k = min_k; k <= n_vec; ++k) {
                                        bool feas = false;
                                        if (!eval_k(k, &feas)) return false;
                                    }
                                    return true;
                                }
                                std::vector<int64_t> probes;
                                for (int64_t k = min_k; k <= std::min<int64_t>(n_vec, min_k + 16); ++k) probes.push_back(k);
                                for (int s = 1; s <= 16; ++s) {
                                    probes.push_back(min_k + ((n_vec - min_k) * s) / 16);
                                }
                                std::sort(probes.begin(), probes.end());
                                probes.erase(std::unique(probes.begin(), probes.end()), probes.end());
                                int64_t last_feas = min_k - 1, first_infeas = n_vec + 1;
                                for (int64_t k : probes) {
                                    bool feas = false;
                                    if (!eval_k(k, &feas)) return false;
                                    if (feas) { last_feas = k; }
                                    else if (first_infeas > n_vec) { first_infeas = k; }
                                }
                                if (last_feas >= min_k && first_infeas <= n_vec && last_feas + 1 < first_infeas) {
                                    int64_t lo_k = last_feas + 1, hi_k = first_infeas - 1;
                                    while (lo_k <= hi_k) {
                                        const int64_t mid_k = lo_k + (hi_k - lo_k) / 2;
                                        bool feas = false;
                                        if (!eval_k(mid_k, &feas)) return false;
                                        if (feas) lo_k = mid_k + 1;
                                        else      hi_k = mid_k - 1;
                                    }
                                }
                                return true;
                            };
                            const int64_t n_pos    = (int64_t) pos_by_pcie.size();
                            const int64_t n_zero   = (int64_t) zero_by_pcie.size();
                            const int64_t n_nonpos = (int64_t) nonpos_by_pcie.size();
                            // 2a. Strictly positive-gain prefixes.
                            if (n_pos >= step) {
                                if (!search_sorted_prefixes(pos_by_pcie, step)) return fail(nerr);
                            }
                            // 2b. Separate positive + zero-gain filler pool (N4: negative-gain fillers never crowd out
                            // feasible zero-gain fillers!).
                            auto eval_filler_pools = [&](const std::vector<int64_t> & fillers) -> bool {
                                const int64_t n_fill = std::min<int64_t>((int64_t) fillers.size(), step - 1);
                                const int64_t m_hi   = std::min<int64_t>(n_pos, step - 1);
                                const int64_t m_lo   = std::max<int64_t>(1, step - n_fill);
                                if (m_lo <= m_hi) {
                                    for (int64_t m = m_hi; m >= m_lo; --m) {
                                        std::vector<int64_t> mixed;
                                        mixed.reserve((size_t) (m + n_fill));
                                        mixed.insert(mixed.end(), pos_by_pcie.begin(), pos_by_pcie.begin() + (ptrdiff_t) m);
                                        mixed.insert(mixed.end(), fillers.begin(), fillers.begin() + (ptrdiff_t) n_fill);
                                        bool feas = false;
                                        if (!eval_subpool(mixed, &feas)) return false;
                                        if (feas) break; // descending m: first feasible mixed pool maximizes cheap positives
                                    }
                                }
                                return true;
                            };
                            if (n_pos > 0 && n_zero > 0) {
                                int64_t first_pos_pz = -1;
                                for (int64_t idx = 0; idx < (int64_t) pos_zero_by_pcie.size(); ++idx) {
                                    if (W[li].gain[(size_t) pos_zero_by_pcie[(size_t) idx]] > 0.0) { first_pos_pz = idx; break; }
                                }
                                if (first_pos_pz >= 0) {
                                    const int64_t min_k = std::max<int64_t>(step, first_pos_pz + 1);
                                    if (!search_sorted_prefixes(pos_zero_by_pcie, min_k)) return fail(nerr);
                                }
                                if (!eval_filler_pools(zero_by_pcie)) return fail(nerr);
                            }
                            // 2c. Secondary mixed-gain fallback (all_by_pcie + nonpositive fillers when negative-gain
                            // experts are present).
                            if (n_pos > 0 && n_nonpos > n_zero) {
                                int64_t first_pos_idx = -1;
                                for (int64_t idx = 0; idx < (int64_t) all_by_pcie.size(); ++idx) {
                                    if (W[li].gain[(size_t) all_by_pcie[(size_t) idx]] > 0.0) { first_pos_idx = idx; break; }
                                }
                                if (first_pos_idx >= 0) {
                                    const int64_t min_k = std::max<int64_t>(step, first_pos_idx + 1);
                                    if (!search_sorted_prefixes(all_by_pcie, min_k)) return fail(nerr);
                                }
                                if (!eval_filler_pools(nonpos_by_pcie)) return fail(nerr);
                            }
                        }
                        // 3. Scaled PCIe-penalty Dinkelbach candidates.
                        for (double m : mults) {
                            const double w_eff = base_w * m;
                            if (!std::isfinite(w_eff)) continue;
                            std::vector<int64_t> picks;
                            std::vector<StepTieGroup> tgs;
                            double sc = -1.0, em = 0.0;
                            bool he = false;
                            if (!solve_dinkelbach(li, cold_ids, cold_ids, /*verify_cap_swaps=*/true,
                                                  w_eff, picks, tgs, &sc, &em, &he, &nerr)) return fail(nerr);
                            if (!try_cand(std::move(picks), std::move(tgs), sc, em, he)) return fail(nerr);
                        }
                        // 4. Lowest-PCIe subset fallbacks (both positive-only and mixed-gain with cheap fillers).
                        for (bool allow_mixed : { false, true }) {
                            std::vector<int64_t> picks;
                            std::vector<StepTieGroup> tgs;
                            double sc = -1.0, em = 0.0;
                            bool he = false;
                            if (!solve_min_pcie_step(li, cold_ids, /*verify_cap_swaps=*/true, allow_mixed,
                                                     picks, tgs, &sc, &em, &he, &nerr)) return fail(nerr);
                            if (!try_cand(std::move(picks), std::move(tgs), sc, em, he)) return fail(nerr);
                        }
                    }
                    if (!found_feasible) {
                        layer_cap_stage[li] = 2u;
                        any_blocked_by_cap = true;
                        continue;
                    }
                }

                if (!lc.valid) continue;
                const bool better = (best_li == SIZE_MAX) ||
                                    (lc.score > best_cand.score) ||
                                    (lc.score == best_cand.score && layers[li].layer_idx < layers[best_li].layer_idx);
                if (better) {
                    best_li   = li;
                    best_cand = std::move(lc);
                }
            }

            if (best_li == SIZE_MAX) {
                bool any_room_left = false;
                for (size_t li = 0; li < layers.size(); ++li) {
                    if (W[li].min_steps + W[li].taken < W[li].max_steps) { any_room_left = true; break; }
                }
                stop_reason = !any_room_left ? "all_hot" : (any_blocked_by_cap ? "max_pcie_growth" : "no_positive_gain");
                break;
            }
            if (opt.min_gain_per_cost > 0.0 && best_cand.score < opt.min_gain_per_cost) {
                stop_reason = "min_gain_per_cost";
                break;
            }

            // Commit tentatively and verify max_pcie_growth cap before accepting.
            for (int64_t e : best_cand.picks) W[best_li].is_hot[(size_t) e] = 1u;
            if (opt.max_pcie_growth > 0.0) {
                double cand_miss = best_cand.verified_miss;
                if (!best_cand.cap_verified) {
                    std::string nerr;
                    if (!recompute_cache_state(/*fill_delta_pcie=*/false, &cand_miss, nullptr, last_tau, &nerr)) {
                        for (int64_t e : best_cand.picks) W[best_li].is_hot[(size_t) e] = 0u;
                        return fail(nerr);
                    }
                }
                if (pcie_cap_exceeded(cand_miss)) {
                    for (int64_t e : best_cand.picks) W[best_li].is_hot[(size_t) e] = 0u;
                    if (layer_cap_stage[best_li] == 0u) {
                        layer_cap_stage[best_li] = 1u; // retry this layer with cap-constrained search
                    } else {
                        layer_cap_stage[best_li] = 2u;
                        any_blocked_by_cap = true;
                    }
                    continue;
                }
            }

            W[best_li].taken += 1;
            for (auto & tg : best_cand.tie_groups) {
                if (!tg.members.empty()) {
                    W[best_li].tie_groups.push_back(std::move(tg));
                }
            }
            ++steps_committed;
            // Recompute exact Che-LRU externalities after every committed step.
            std::string nerr;
            if (!recompute_cache_state(/*fill_delta_pcie=*/true, &curr_miss_bytes, &last_tau, last_tau, &nerr)) {
                return fail(nerr);
            }
        }
        if (steps_committed >= max_steps_budget) {
            stop_reason = "budget";
        }
    }

    double plan_miss_bytes = 0.0;
    {
        std::string nerr;
        if (!recompute_cache_state(/*fill_delta_pcie=*/false, &plan_miss_bytes, nullptr, last_tau, &nerr)) {
            return fail(nerr);
        }
    }
    if (pcie_cap_exceeded(plan_miss_bytes)) {
        return fail("m5 plan: final global-cache Che-LRU miss traffic (" + std::to_string(plan_miss_bytes) +
                    " B/tok) exceeded max_pcie_growth cap from baseline (" + std::to_string(base_miss_bytes) + " B/tok)");
    }

    out = {};
    out.budget = opt.budget_bytes;
    out.est_pcie_miss_bytes_base = base_miss_bytes;
    out.est_pcie_miss_bytes_plan = plan_miss_bytes;
    out.stop_reason = stop_reason;
    out.layers.resize(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        std::string perr;
        if (!make_layer_plan(layers[li], std::move(W[li].is_hot), out.layers[li], &perr)) return fail(perr);
        out.layers[li].cutoff_evidence = evaluate_layer_cutoff_evidence(
            layers[li], out.layers[li].is_hot, out.layers[li].n_hot, W[li].tie_groups);
        out.layers[li].has_cutoff_evidence = true;
    }
    if (!finish_plan(layers, opt, out, err)) return false;
    return true;
}

bool amp_m5_plan_whole_layer(const std::vector<AmpM5LayerInput> & layers, const AmpM5AllocOptions & opt,
                             AmpM5Plan & out, std::string * err) {
    if (!check_inputs(layers, opt, err)) return false;
    uint64_t base_bytes = 0;
    std::vector<double> gain(layers.size(), 0.0);
    const uint64_t delta = opt.bytes_hot - opt.bytes_cold;
    for (size_t li = 0; li < layers.size(); ++li) {
        const AmpM5LayerInput & L = layers[li];
        const int64_t E = (int64_t) L.usage.size();
        const bool legacy = is_legacy_layer(L, opt);
        const double gscale = legacy ? 0.0 : layer_gate_sq_scale(L, opt);
        double lnorm = 1.0;
        if (opt.layer_norm_ranking) {
            if (!layer_norm_denom_checked(L, opt, gscale, &lnorm, err)) return false;
        }
        uint64_t lb = 0;
        if (!checked_mul_u64((uint64_t) E, opt.bytes_cold, &lb) ||
            !checked_add_u64(base_bytes, lb, &base_bytes)) {
            if (err) *err = "m5 plan (whole-layer): base byte count overflow";
            return false;
        }
        for (int64_t e = 0; e < E; ++e) {
            double eg = 0.0;
            if (!expert_gain_checked(L, opt, e, gscale, lnorm, legacy, &eg, err)) return false;
            gain[li] += eg;
        }
        if (!std::isfinite(gain[li])) {
            if (err) *err = "m5 plan (whole-layer): non-finite layer gain overflow";
            return false;
        }
    }
    if (opt.budget_bytes < base_bytes) {
        if (err) *err = "m5 plan (whole-layer): budget is below the all-cold floor";
        return false;
    }
    std::vector<size_t> order(layers.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    auto per_byte = [&](size_t li) {
        return gain[li] / ((double) layers[li].usage.size() * (double) delta);
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const double pa = per_byte(a), pb = per_byte(b);
        if (pa != pb) return pa > pb;
        return layers[a].layer_idx < layers[b].layer_idx;
    });
    uint64_t room = opt.budget_bytes - base_bytes;
    std::vector<uint8_t> whole_hot(layers.size(), 0);
    for (size_t li : order) {
        uint64_t cost = 0;
        if (!checked_mul_u64((uint64_t) layers[li].usage.size(), delta, &cost)) {
            if (err) *err = "m5 plan (whole-layer): layer byte delta overflow";
            return false;
        }
        if (gain[li] > 0.0 && cost <= room) { whole_hot[li] = 1; room -= cost; }
    }
    out = {};
    out.budget = opt.budget_bytes;
    out.stop_reason = "whole_layer";
    out.layers.resize(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        AmpM5LayerPlan & lp = out.layers[li];
        lp.layer_idx = layers[li].layer_idx;
        lp.n_expert  = (int64_t) layers[li].usage.size();
        lp.is_hot.assign((size_t) lp.n_expert, whole_hot[li]);
        lp.n_hot  = whole_hot[li] ? lp.n_expert : 0;
        lp.n_cold = lp.n_expert - lp.n_hot;
        // no perm: a whole-layer plan is not a valid B2 split (that is the point of the comparison)
    }
    if (!finish_plan(layers, opt, out, err)) return false;
    return true;
}

// -------------------------------------------------------------------------------------------------
// plan file
// -------------------------------------------------------------------------------------------------

bool amp_m5_plan_verify_bytes(const AmpM5Plan & plan, uint64_t bytes_hot, uint64_t bytes_cold, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };
    if (bytes_cold == 0 || bytes_hot <= bytes_cold)
        return fail("plan tiers '" + plan.tier_hot + "' / '" + plan.tier_cold + "': the hot tier (" + std::to_string(bytes_hot) +
                    " B per expert) must be larger than the cold tier (" + std::to_string(bytes_cold) + " B per expert); hot and cold look swapped");
    if (plan.version == 1) return true; // an old plan records no bytes; it is refused as unbound elsewhere unless explicitly allowed
    uint64_t sum = 0;
    for (const auto & lp : plan.layers) {
        uint64_t hb = 0, cb = 0, lb = 0;
        if (lp.n_hot < 0 || lp.n_cold < 0 ||
            !checked_mul_u64((uint64_t) lp.n_hot, bytes_hot, &hb) ||
            !checked_mul_u64((uint64_t) lp.n_cold, bytes_cold, &cb) ||
            !checked_add_u64(hb, cb, &lb) ||
            !checked_add_u64(sum, lb, &sum)) {
            return fail("plan byte verification overflowed uint64_t");
        }
    }
    if (plan.bytes != sum)
        return fail("plan records " + std::to_string(plan.bytes) + " expert bytes but its layers and tiers add up to " + std::to_string(sum));
    if (plan.budget < plan.bytes)
        return fail("plan budget " + std::to_string(plan.budget) + " B is below its own payload " + std::to_string(plan.bytes) + " B");
    return true;
}

bool amp_m5_write_plan(const std::string & path, const AmpM5Plan & plan, int64_t latent, int64_t ff, std::string * err) {
    const fs::path tmp = amp::make_unique_tmp_path(fs::path(path));
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) { if (err) *err = "cannot open " + tmp.string() + " for writing"; return false; }
    std::ostringstream body;
    body << "M5PLAN 2\n";
    body << "tiers " << plan.tier_hot << " " << plan.tier_cold << "\n";
    body << "shape " << latent << " " << ff << " " << (plan.layers.empty() ? 0 : plan.layers[0].n_expert) << "\n";
    body << "budget " << plan.budget << " bytes " << plan.bytes << "\n";
    body << "model " << (plan.ev_model.empty() ? "none" : plan.ev_model) << "\n";
    body << "cal " << (plan.ev_cal.empty() ? "none" : plan.ev_cal) << "\n";
    body << "counts " << (plan.ev_counts.empty() ? "none" : plan.ev_counts) << "\n";
    body << "err " << (plan.ev_err.empty() ? "none" : plan.ev_err) << "\n";
    body << "policy " << (plan.ev_policy.empty() ? "none" : plan.ev_policy) << "\n";
    for (const auto & lp : plan.layers) {
        body << "layer " << lp.layer_idx << " " << lp.n_expert << " " << lp.n_hot << "\n";
        std::string s((size_t) lp.n_expert, 'C');
        for (int64_t e = 0; e < lp.n_expert; ++e) if (lp.is_hot[(size_t) e]) s[(size_t) e] = 'H';
        body << s << "\n";
    }
    {
        const std::string b = body.str();
        amp::Sha256 h;
        h.update(b.data(), b.size());
        f << b << "check " << amp::Sha256::to_hex(h.finish()) << "\n";
    }
    f.close();
    if (!f) { std::error_code ec; fs::remove(tmp, ec); if (err) *err = "write failed for " + tmp.string(); return false; }
    if (!amp::atomic_replace_file(tmp, fs::path(path))) { std::error_code ec; fs::remove(tmp, ec); if (err) *err = "replace failed for " + path; return false; }
    return true;
}

bool amp_m5_read_plan(const std::string & path, AmpM5Plan & plan, int64_t * latent, int64_t * ff, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = "m5 plan file " + path + ": " + m; return false; };
    std::ifstream raw(path, std::ios::binary);
    if (!raw) return fail("cannot open");
    const std::string all((std::istreambuf_iterator<char>(raw)), std::istreambuf_iterator<char>());
    std::istringstream f(all);
    std::string line;
    // tolerate CRLF line ends (a plan saved or hand-edited on Windows); the v2 checksum still covers the raw bytes
    auto getline_lf = [](std::istream & in, std::string & l) -> bool {
        if (!std::getline(in, l)) return false;
        if (!l.empty() && l.back() == '\r') l.pop_back();
        return true;
    };
    if (!getline_lf(f, line) || (line != "M5PLAN 1" && line != "M5PLAN 2")) return fail("missing 'M5PLAN 1' or 'M5PLAN 2' header");
    const int version = (line == "M5PLAN 2") ? 2 : 1;
    plan = {};
    plan.version = version;
    if (version == 2) {
        // the last line is "check <sha256 of everything before it>": a hand edit (swapped tier names, flipped H/C) breaks it
        const size_t cpos = all.rfind("check ");
        if (cpos == std::string::npos || (cpos != 0 && all[cpos - 1] != '\n')) return fail("version 2 plan has no 'check' line (truncated or edited)");
        amp::Sha256 h;
        h.update(all.data(), cpos);
        std::string want = all.substr(cpos + 6);
        while (!want.empty() && (want.back() == '\n' || want.back() == '\r' || want.back() == ' ')) want.pop_back();
        if (want != amp::Sha256::to_hex(h.finish())) return fail("body checksum mismatch: the plan was edited after it was written");
        plan.body_checked = true;
    }
    int64_t lat = 0, ffd = 0, ne = 0;
    bool have_shape = false;
    while (getline_lf(f, line)) {
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "tiers") {
            ss >> plan.tier_hot >> plan.tier_cold;
        } else if (key == "shape") {
            ss >> lat >> ffd >> ne;
            have_shape = true;
            if (lat <= 0 || ffd <= 0 || ne < 2 || ne > 32767) return fail("'shape' needs positive latent and ff and 2..32767 experts");
        } else if (key == "budget") {
            std::string kw; ss >> plan.budget >> kw >> plan.bytes;
        } else if (key == "model" || key == "cal" || key == "counts" || key == "err") {
            std::string v; ss >> v;
            if (v == "none") v.clear();
            (key == "model" ? plan.ev_model : key == "cal" ? plan.ev_cal : key == "counts" ? plan.ev_counts : plan.ev_err) = v;
        } else if (key == "policy") {
            std::getline(ss, plan.ev_policy);
            if (!plan.ev_policy.empty() && plan.ev_policy[0] == ' ') plan.ev_policy.erase(0, 1);
        } else if (key == "check") {
            // verified above
        } else if (key == "layer") {
            AmpM5LayerPlan lp;
            int64_t declared_hot = 0;
            ss >> lp.layer_idx >> lp.n_expert >> declared_hot;
            std::string hc;
            if (!have_shape) return fail("'layer' before 'shape'");
            if (lp.n_expert != ne) return fail("layer " + std::to_string(lp.layer_idx) + " has " + std::to_string(lp.n_expert) + " experts but the shape line says " + std::to_string(ne));
            if (!getline_lf(f, hc) || (int64_t) hc.size() != lp.n_expert) return fail("bad H/C line for layer " + std::to_string(lp.layer_idx));
            lp.is_hot.assign((size_t) lp.n_expert, 0);
            for (int64_t e = 0; e < lp.n_expert; ++e) {
                if (hc[(size_t) e] == 'H') lp.is_hot[(size_t) e] = 1;
                else if (hc[(size_t) e] != 'C') return fail("layer " + std::to_string(lp.layer_idx) + ": only H and C allowed");
            }
            std::string perr;
            if (!amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, &perr)) return fail("layer " + std::to_string(lp.layer_idx) + ": " + perr);
            if (lp.n_hot != declared_hot) return fail("layer " + std::to_string(lp.layer_idx) + ": n_hot does not match the H count");
            plan.n_hot_total  += lp.n_hot;
            plan.n_cold_total += lp.n_cold;
            plan.layers.push_back(std::move(lp));
        } else if (!key.empty()) {
            return fail("unknown line '" + key + "'");
        }
    }
    if (plan.tier_hot.empty() || plan.tier_cold.empty()) return fail("missing 'tiers' line");
    if (!have_shape || plan.layers.empty()) return fail("missing 'shape' line or no layers");
    if (latent) *latent = lat;
    if (ff)     *ff     = ffd;
    return true;
}

} // namespace amp
