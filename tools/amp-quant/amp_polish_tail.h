#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace amp {

// =================================================================================================
// High-Confidence Tail-Flip (p >= 0.90) Polish Objective, Hit-Normalized MoE Expert LR,
// and Dual-Slice (General + Coding/Agentic) Validation Gating.
//
// Zero extra model bytes. 100% bit-identical to legacy KL polish when beta == 0, margin_p90_w == 0,
// moe_lr_mult == 1.0, moe_lr_hit_norm == false, and LLAMA_DEFAULTS=legacy is respected.
// =================================================================================================

struct AmpPolishTailConfig {
    double  beta              = 0.0;  // 0.0 = legacy unweighted; e.g. 2.0..4.0 upweights high-confidence tokens
    double  tau               = 0.85; // Sigmoid midpoint on teacher p_top1
    double  temp              = 0.05; // Sigmoid temperature (> 0)
    double  margin_p90_w      = 0.0;  // Optional gated smooth-rival top-1 margin hinge weight (0.0 = off)
    double  margin_gate_lo    = 0.80; // Lower end of smoothstep confidence gate c(p1)
    double  margin_p90_thresh = 0.90; // Upper end of smoothstep confidence gate c(p1) & flip_p90 threshold
    double  margin_sigma0     = 1.0;  // Margin noise scale sigma0 (> 0); scales quadratic hinge by 1/sigma0^2
    double  margin_max_gap    = 3.0;  // Target margin cap in nats (default 3*sigma0 = 3.0; 0 = uncapped teacher gap)
    int32_t margin_top_rivals = 8;    // Number of student top rivals (v != t0) in smooth log-sum-exp max (1 = hard max)
    double  margin_rival_beta = 2.0;  // Sharpness gamma > 0 for smooth top-K rival max
};

struct AmpPolishMoeLrConfig {
    double mult     = 1.0;   // Explicit MoE routed-expert LR multiplier (1.0 = legacy; e.g. 4.0..8.0)
    bool   hit_norm = false; // Sqrt-hit-normalized per-expert LR: mult * sqrt(max(1, T_step / hits_e))
    double max_mult = 8.0;   // Safe upper clamp on effective per-expert LR multiplier
};

struct AmpPolishDualGuardConfig {
    bool   guard_val_kl            = true;
    double guard_val_kl_tol        = 0.0;
    bool   guard_val_flip_p90      = false;
    double guard_val_flip_p90_tol  = 0.0;
    bool   guard_coding_kl         = false;
    double guard_coding_kl_tol     = 0.0;
    bool   guard_coding_flip_p90   = false;
    double guard_coding_flip_p90_tol = 0.0;
};

struct AmpPolishDualSliceSnapshot {
    double   val_kl          = 0.0;
    double   val_flip_p90    = 0.0;
    uint64_t val_n_p90       = 0;
    bool     coding_active   = false;
    double   coding_kl       = 0.0;
    double   coding_flip_p90 = 0.0;
    uint64_t coding_n_p90    = 0;
};

struct AmpPolishDualGateResult {
    bool ok             = true;
    bool val_kl_ok      = true;
    bool val_flip_ok    = true;
    bool coding_kl_ok   = true;
    bool coding_flip_ok = true;

    std::string reject_tag() const {
        if (ok) return "";
        std::string t = " [";
        bool first = true;
        auto add = [&](const char * s) {
            if (!first) t += '+';
            t += s;
            first = false;
        };
        if (!val_kl_ok)      add("KL");
        if (!val_flip_ok)    add("FLIP90");
        if (!coding_kl_ok)   add("CODING-KL");
        if (!coding_flip_ok) add("CODING-FLIP90");
        t += "-GUARD REJECT]";
        return t;
    }
};

struct AmpPolishFlipP90Counter {
    uint64_t n_p90   = 0;
    uint64_t n_flips = 0;

    void reset() {
        n_p90   = 0;
        n_flips = 0;
    }

    void add_token(double teacher_p0, int32_t teacher_top1, int32_t student_top1, double thresh = 0.90) {
        if (teacher_top1 < 0 || !std::isfinite(teacher_p0)) return;
        if (teacher_p0 >= thresh) {
            ++n_p90;
            if (student_top1 != teacher_top1) {
                ++n_flips;
            }
        }
    }

    double rate() const {
        return (n_p90 > 0) ? ((double) n_flips / (double) n_p90) : 0.0;
    }
};

// Returns true when LLAMA_DEFAULTS=legacy is set in the environment.
inline bool amp_polish_is_legacy_defaults_env() {
    const char * def = std::getenv("LLAMA_DEFAULTS");
    return def != nullptr && std::strcmp(def, "legacy") == 0;
}

// Identifies routed MoE expert weight tensors (3D *_exps* or bucketed *_exps_b*),
// explicitly excluding always-active shared experts (*_shexp* / *shared_exp*), attention, GDN, HC, and lm_head.
inline bool amp_polish_is_moe_tensor_name(const std::string & name) {
    return name.find("_exps") != std::string::npos;
}

// Numerically stable sigmoid(x).
inline double amp_polish_stable_sigmoid(double x) {
    if (!std::isfinite(x)) return (x > 0.0) ? 1.0 : 0.0;
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double ex = std::exp(x);
    return ex / (1.0 + ex);
}

// Unnormalized high-confidence token weight:
//   w(p) = 1.0 + beta * sigmoid((p_top1 - tau) / temp)
// Returns exact 1.0 when beta <= 0.0 (legacy bit-identity).
inline double amp_polish_tail_raw_weight(
        double p_top1,
        double beta,
        double tau  = 0.85,
        double temp = 0.05) {
    if (!(beta > 0.0) || !std::isfinite(beta)) return 1.0;
    if (!(temp > 0.0) || !std::isfinite(temp) || !std::isfinite(tau) || !std::isfinite(p_top1)) return 1.0;
    const double p = std::clamp(p_top1, 0.0, 1.0);
    const double sig = amp_polish_stable_sigmoid((p - tau) / temp);
    return 1.0 + beta * sig;
}

// Compute mean-1.0 normalized per-token weights across all active positions.
// Inactive positions (active_mask && (*active_mask)[i] == 0) receive weight 0.0f.
// Returns inv_mean = 1.0 / mean_active_raw_weight (exact 1.0 when beta <= 0.0 or no active tokens).
inline double amp_polish_normalize_tail_weights(
        const std::vector<double> & p_top1,
        const std::vector<uint8_t> * active_mask,
        double beta,
        double tau,
        double temp,
        std::vector<float> & out_w) {
    const size_t n = p_top1.size();
    out_w.assign(n, 0.0f);
    if (n == 0) return 1.0;
    const bool has_mask = (active_mask != nullptr && active_mask->size() == n);

    if (!(beta > 0.0) || !std::isfinite(beta)) {
        for (size_t i = 0; i < n; ++i) {
            out_w[i] = (!has_mask || (*active_mask)[i]) ? 1.0f : 0.0f;
        }
        return 1.0;
    }

    std::vector<double> raw(n, 0.0);
    double sum_raw = 0.0;
    size_t n_act = 0;
    for (size_t i = 0; i < n; ++i) {
        if (has_mask && !(*active_mask)[i]) continue;
        const double w = amp_polish_tail_raw_weight(p_top1[i], beta, tau, temp);
        raw[i] = w;
        sum_raw += w;
        ++n_act;
    }
    if (n_act == 0 || !(sum_raw > 0.0) || !std::isfinite(sum_raw)) {
        return 1.0;
    }
    const double inv_mean = (double) n_act / sum_raw;
    for (size_t i = 0; i < n; ++i) {
        if (has_mask && !(*active_mask)[i]) {
            out_w[i] = 0.0f;
        } else {
            out_w[i] = (float) (raw[i] * inv_mean);
        }
    }
    return inv_mean;
}

// C1 cubic smoothstep ramp from 0 at x <= lo to 1 at x >= hi.
inline double amp_polish_smoothstep(double lo, double hi, double x) {
    if (!std::isfinite(x)) return 0.0;
    if (!(hi > lo)) return (x >= hi) ? 1.0 : 0.0;
    if (x <= lo) return 0.0;
    if (x >= hi) return 1.0;
    const double u = (x - lo) / (hi - lo);
    return u * u * (3.0 - 2.0 * u);
}

// Smooth log-sum-exp top-K rival aggregate:
//   M_smooth(vals[0..n-1], gamma) = max(vals) + (1/gamma) * log(sum_i exp(gamma * (vals[i] - max))).
// Used identically for teacher and student rivals so student == teacher guarantees exact zero margin shortfall.
inline double amp_polish_smooth_rivals_lse(
        const double * vals,
        int32_t n_vals,
        double rival_beta,
        double * q_out = nullptr) {
    if (!vals || n_vals <= 0) return -1e30;
    double z_max = vals[0];
    for (int32_t i = 1; i < n_vals; ++i) {
        if (vals[i] > z_max) z_max = vals[i];
    }
    if (n_vals == 1) {
        if (q_out) q_out[0] = 1.0;
        return z_max;
    }
    double sum_e = 0.0;
    double tmp_q[64];
    double * q = q_out ? q_out : tmp_q;
    const int32_t n_use = std::min<int32_t>(n_vals, 64);
    for (int32_t i = 0; i < n_use; ++i) {
        q[i] = std::exp(rival_beta * (vals[i] - z_max));
        sum_e += q[i];
    }
    const double inv_se = 1.0 / sum_e;
    if (q_out) {
        for (int32_t i = 0; i < n_use; ++i) q_out[i] *= inv_se;
    }
    return z_max + std::log(sum_e) / rival_beta;
}

// Compute teacher's smooth top-K rival gap from descending shifted logits [0 = top1, 1..K = top-K rivals].
inline double amp_polish_teacher_smooth_gap(
        const float * teacher_logits_shifted,
        int32_t n_teacher_logits,
        int32_t top_rivals,
        double rival_beta) {
    if (!teacher_logits_shifted || n_teacher_logits < 2 || !(rival_beta > 0.0) || !std::isfinite(rival_beta)) {
        return 0.0;
    }
    const int32_t k_r = std::clamp<int32_t>(top_rivals, 1, std::min<int32_t>(64, n_teacher_logits - 1));
    double rvals[64];
    for (int32_t i = 0; i < k_r; ++i) {
        rvals[i] = (double) teacher_logits_shifted[1 + i];
        if (!std::isfinite(rvals[i])) return 0.0;
    }
    const double z0 = (double) teacher_logits_shifted[0];
    if (!std::isfinite(z0)) return 0.0;
    const double m_r = amp_polish_smooth_rivals_lse(rvals, k_r, rival_beta, nullptr);
    return std::max(0.0, z0 - m_r);
}

// Gated, capped, smooth-rival top-1 margin hinge loss and exact logit gradient:
//   c(p1)     = smoothstep(gate_lo -> gate_hi, teacher_p0)    [0 for p1 <= 0.80, smooth ramp, 1 for p1 >= 0.90]
//   target    = (max_margin > 0) ? min(teacher_smooth_gap, max_margin) : teacher_smooth_gap
//   m_rival   = (1/gamma) * log(sum_{v in top-K rivals != t0} exp(gamma * z[v]))  [smooth across rival swaps!]
//   gap_s     = z[t0] - m_rival
//   shortfall = max(0, target - gap_s)
//   loss      = 0.5 * (margin_w * c(p1) / sigma0^2) * shortfall^2
//   dL/dz[t0] -= eff_w * shortfall
//   dL/dz[v]  += eff_w * shortfall * softmax_gamma(z_v)  for v in top-K rivals (exact zero-sum shift invariance)
// Note: pass teacher_smooth_gap computed via amp_polish_teacher_smooth_gap with the same (top_rivals, rival_beta)
// so student == teacher yields exact 0.0 loss and 0.0 gradient!
// Returns 0.0 when c(p1) == 0 or margin_w <= 0; returns -1.0 on non-finite logits.
inline double amp_polish_tail_margin_p90_loss_and_grad(
        const float * student_logits,
        int32_t n_vocab,
        int32_t t0_id,
        double teacher_p0,
        double teacher_smooth_gap,
        double margin_w,
        double gate_lo,
        double gate_hi,
        double sigma0,
        double max_margin,
        int32_t top_rivals,
        double rival_beta,
        float * grad_z_out) {
    if (!(margin_w > 0.0) || !std::isfinite(margin_w)) return 0.0;
    if (!student_logits || n_vocab < 2 || t0_id < 0 || t0_id >= n_vocab) return 0.0;
    if (!std::isfinite(sigma0) || !(sigma0 > 0.0)) return -1.0;
    if (!std::isfinite(rival_beta) || !(rival_beta > 0.0)) return -1.0;
    const double c_gate = amp_polish_smoothstep(gate_lo, gate_hi, teacher_p0);
    if (!(c_gate > 0.0)) return 0.0;
    if (!std::isfinite(teacher_smooth_gap) || teacher_smooth_gap <= 0.0) return 0.0;

    // Collect top-K student rivals (v != t0_id) while verifying finiteness of every logit.
    const int32_t k_cap = std::clamp<int32_t>(top_rivals, 1, std::min<int32_t>(64, n_vocab - 1));
    int32_t rival_ids[64];
    double  rival_zs[64];
    int32_t n_r = 0;
    int32_t min_pos = 0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double zv = (double) student_logits[v];
        if (!std::isfinite(zv)) return -1.0;
        if (v == t0_id) continue;
        if (n_r < k_cap) {
            rival_ids[n_r] = v;
            rival_zs[n_r]  = zv;
            if (n_r == 0 || zv < rival_zs[min_pos]) min_pos = n_r;
            ++n_r;
        } else if (zv > rival_zs[min_pos]) {
            rival_ids[min_pos] = v;
            rival_zs[min_pos]  = zv;
            min_pos = 0;
            for (int32_t i = 1; i < n_r; ++i) {
                if (rival_zs[i] < rival_zs[min_pos]) min_pos = i;
            }
        }
    }
    const double z_t0 = (double) student_logits[t0_id];
    if (n_r <= 0 || !std::isfinite(z_t0)) return -1.0;

    double q_r[64];
    const double m_rival = amp_polish_smooth_rivals_lse(rival_zs, n_r, rival_beta, q_r);

    const double target_gap = (max_margin > 0.0 && std::isfinite(max_margin))
        ? std::min(teacher_smooth_gap, max_margin)
        : teacher_smooth_gap;
    const double gap_s = z_t0 - m_rival;
    const double shortfall = target_gap - gap_s;
    if (shortfall <= 0.0) return 0.0;

    const double eff_w = margin_w * c_gate / (sigma0 * sigma0);
    if (grad_z_out) {
        const double dm = eff_w * shortfall;
        grad_z_out[t0_id] -= (float) dm;
        for (int32_t i = 0; i < n_r; ++i) {
            grad_z_out[rival_ids[i]] += (float) (dm * q_r[i]);
        }
    }
    return 0.5 * eff_w * shortfall * shortfall;
}

// Per-expert MoE LR multiplier with optional sqrt-hit normalization and safe upper clamp.
// - Returns exact 1.0 when legacy (mult == 1.0 && !hit_norm) or when expert_hits == 0 (never boosts unhit experts).
// - When hit_norm is true: eff = mult * sqrt(max(1.0, total_step_tokens / expert_hits)), clamped to [0, max_mult].
//   Example (Qwen 4 35B-A3B, 8/256 = 3.125% routing rate, mult=1.0, max_mult=8.0):
//     avg expert (64/2048 hits)  -> sqrt(32) = 5.657x
//     hot expert (512/2048 hits) -> sqrt(4)  = 2.000x
//     cold expert (10/2048 hits) -> clamped to 8.000x
//     unhit expert (0/2048 hits) -> 1.000x (no L2/momentum amplification)
inline double amp_polish_moe_expert_lr_mult(
        uint64_t expert_hits,
        uint64_t total_step_tokens,
        const AmpPolishMoeLrConfig & cfg) {
    if (!cfg.hit_norm && cfg.mult == 1.0) return 1.0;
    const double base = (std::isfinite(cfg.mult) && cfg.mult > 0.0) ? cfg.mult : 1.0;
    if (expert_hits == 0) return std::min(1.0, base);
    const double cap  = (std::isfinite(cfg.max_mult) && cfg.max_mult >= 1.0) ? cfg.max_mult : 8.0;
    if (!cfg.hit_norm) {
        return std::min(base, cap);
    }
    const double ratio = (total_step_tokens > 0)
        ? std::max(1.0, (double) total_step_tokens / (double) expert_hits)
        : 1.0;
    return std::min(base * std::sqrt(ratio), cap);
}

// Fail-closed checkpoint resume re-evaluation check:
// Returns true iff live re-evaluation succeeded for primary val AND (when active) coding guard.
// When false, caller must reject resume (or reset both primary and coding metrics to baseline).
inline bool amp_polish_resume_evals_valid(
        bool val_ok,
        bool coding_active,
        bool coding_ok) {
    return val_ok && (!coding_active || coding_ok);
}

// Validate coding-guard option pairing: fail closed if a gate is requested without a corpus,
// or if a corpus is supplied with both coding gates disabled.
inline bool amp_polish_validate_coding_guard_opts(
        bool has_coding_text,
        bool guard_coding_kl,
        bool guard_coding_flip_p90,
        std::string * err_out = nullptr) {
    const bool has_gate = guard_coding_kl || guard_coding_flip_p90;
    if (has_gate && !has_coding_text) {
        if (err_out) *err_out = "coding guard (--guard-coding-kl / --guard-coding-flip-p90) requires --guard-coding-text";
        return false;
    }
    if (has_coding_text && !has_gate) {
        if (err_out) *err_out = "coding guard corpus provided with both --guard-coding-kl and --guard-coding-flip-p90 disabled";
        return false;
    }
    return true;
}

// Validation flip_p90 regression guard.
// Passes when unguarded, when n_p90 == 0, or when cand_flip_p90 <= base_flip_p90 + tol_abs + 1e-12.
inline bool amp_polish_val_flip_p90_ok(
        double cand_flip_p90,
        double base_flip_p90,
        uint64_t n_p90,
        bool guard_flip_p90,
        double guard_flip_p90_tol = 0.0) {
    if (!guard_flip_p90) return true;
    if (n_p90 == 0) return true;
    if (!std::isfinite(cand_flip_p90) || !std::isfinite(base_flip_p90)) return false;
    const double tol = (std::isfinite(guard_flip_p90_tol) && guard_flip_p90_tol > 0.0) ? guard_flip_p90_tol : 0.0;
    return cand_flip_p90 <= base_flip_p90 + tol + 1e-12;
}

// Relative KL guard helper matching amp_polish_val_kl_ok.
inline bool amp_polish_rel_kl_ok(
        double cand_kl,
        double base_kl,
        bool guarded,
        double rel_tol) {
    if (!guarded && rel_tol <= 0.0) return true;
    if (!std::isfinite(cand_kl) || !std::isfinite(base_kl)) return false;
    const double tol = (std::isfinite(rel_tol) && rel_tol > 0.0) ? rel_tol : 0.0;
    return cand_kl <= base_kl * (1.0 + tol) + 1e-7;
}

// Dual-slice validation gate: protects BOTH primary (e.g. 7-domain balanced) KLD + flip_p90
// AND dedicated coding/agentic slice KLD + flip_p90 so prose/CJK gains never nuke coding.
inline AmpPolishDualGateResult amp_polish_eval_dual_slice_gate(
        const AmpPolishDualSliceSnapshot & cand,
        const AmpPolishDualSliceSnapshot & base,
        const AmpPolishDualGuardConfig & cfg) {
    AmpPolishDualGateResult r;
    r.val_kl_ok = amp_polish_rel_kl_ok(cand.val_kl, base.val_kl, cfg.guard_val_kl, cfg.guard_val_kl_tol);
    r.val_flip_ok = amp_polish_val_flip_p90_ok(
        cand.val_flip_p90, base.val_flip_p90, cand.val_n_p90, cfg.guard_val_flip_p90, cfg.guard_val_flip_p90_tol);
    if (cand.coding_active && base.coding_active) {
        r.coding_kl_ok = amp_polish_rel_kl_ok(
            cand.coding_kl, base.coding_kl, cfg.guard_coding_kl, cfg.guard_coding_kl_tol);
        r.coding_flip_ok = amp_polish_val_flip_p90_ok(
            cand.coding_flip_p90, base.coding_flip_p90, cand.coding_n_p90,
            cfg.guard_coding_flip_p90, cfg.guard_coding_flip_p90_tol);
    }
    r.ok = r.val_kl_ok && r.val_flip_ok && r.coding_kl_ok && r.coding_flip_ok;
    return r;
}

// Resolve LLAMA_DEFAULTS=legacy kill switch on tail-polish & MoE-LR options.
// Returns true iff legacy env overrode at least one non-legacy option.
inline bool amp_polish_apply_legacy_env_overrides(
        double & tail_weight_beta,
        double & tail_margin_w,
        double & moe_lr_mult,
        bool & moe_lr_hit_norm,
        bool & guard_val_flip_p90,
        int32_t & early_stop_patience) {
    if (!amp_polish_is_legacy_defaults_env()) return false;
    const bool changed = (tail_weight_beta != 0.0) || (tail_margin_w != 0.0) ||
                         (moe_lr_mult != 1.0) || moe_lr_hit_norm ||
                         guard_val_flip_p90 || (early_stop_patience != 0);
    tail_weight_beta    = 0.0;
    tail_margin_w       = 0.0;
    moe_lr_mult         = 1.0;
    moe_lr_hit_norm     = false;
    guard_val_flip_p90  = false;
    early_stop_patience = 0;
    return changed;
}

} // namespace amp
