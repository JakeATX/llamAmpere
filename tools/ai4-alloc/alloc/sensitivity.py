"""Multi-Domain Empirical-Bayes Two-Sided Fisher + Quantized-Context Sensitivity Engine.

Implements:
1. Analytical two-sided K-FAC / diagonal Fisher sensitivity S_{i,k}^{(d)} per domain.
2. Hierarchical Log-Space Empirical-Bayes (James-Stein / DerSimonian-Laird) shrinkage
   fusing analytical Fisher priors with noisy single-tensor or group empirical KL probes.
3. Cross-domain risk-averse aggregation (domain-normalized weighted mean + dispersion
   penalty / smooth minimax + conservative uncertainty penalty).
4. Round-2 Quantized-Context interaction adjustment from a single backward pass at
   the Round-1 quantized model (captures off-diagonal cross-layer Hessian couplings
   with cross-domain sign-agreement gating and trust-region damping).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .arch import TensorInfo


@dataclass
class EmpiricalProbe:
    """Measured single-tensor KL delta and its standard error on a specific domain."""
    delta_kl: float
    se_kl: float = 0.0
    n_blocks: int = 1


@dataclass
class SensitivityConfig:
    # Multi-domain risk-aversion: L = sum_d w_d * norm_d + disp_lambda * std_d + unc_z * se
    domain_weights: Optional[Dict[str, float]] = None
    disp_lambda: float = 0.25          # penalizes cross-domain variance (anti-domain-overfitting)
    minimax_beta: float = 0.0          # optional Log-Sum-Exp smooth minimax (>0 activates LSE)
    unc_z: float = 0.0                 # conservative SE penalty for empirical uncertainty
    # Empirical-Bayes shrinkage hyperparameters
    eb_min_group_pairs: int = 3        # min probed tensors in (role, fmt) to fit group offset
    eb_tau_floor: float = 0.02         # minimum between-tensor log-SD (prevents collapse)
    eb_tau_cap: float = 0.60           # maximum between-tensor log-SD (guards extreme outliers)
    eb_force_shrink: Optional[float] = None  # optional fixed shrinkage alpha in [0, 1] (None = auto DL)
    # Power calibration exponent on Fisher prior (1.0 = exact quadratic; None = auto-fit from probes).
    # Real multi-bitrate benchmarks on Qwen3.5-4B prove gamma=1.0 strictly beats sublinear auto-fit
    # at 2.50/3.20 bpw because whole-model quantization does not saturate like single-tensor probes.
    fisher_gamma: Optional[float] = 1.0
    eb_gamma_bounds: Tuple[float, float] = (0.55, 1.05)
    # Round-2 quantized-context interaction parameters
    r2_grad_alpha: float = 0.35        # damping on first-order cross-layer gradient term
    r2_curv_blend: float = 0.50        # blend between BF16 Fisher (0) and Quantized-Context Fisher (1)
    r2_require_domain_agree: bool = True  # shrink cross-layer gradient toward 0 when domains disagree
    # Round-2 self-term handling (EXTREV-GRADALLOC). "legacy" (default) = cross_term = g_dot - (s_quad(k) - s_quad(k1)),
    # unchanged. "exact" = cross_term = g_dot + s_eta(k) - (s_qctx(k) - s_qctx(k1)), which removes the module's own
    # error from g_dot exactly; s_eta from measured eta Fisher if given, else from r2_err_corr (rho).
    r2_self_term: str = "legacy"
    r2_err_corr: float = 0.0           # assumed H-weighted cosine of the errors at k and k1 when eta Fisher is absent
    # Numerical floor
    eps: float = 1e-12


def compute_fisher_sensitivity_diag(
    dw_sq: np.ndarray,
    h_out_diag: np.ndarray,
    h_in_diag: np.ndarray,
) -> float:
    """Exact diagonal-KFAC KL sensitivity: 0.5 * sum_{r,c} h_O[r] * dW[r,c]^2 * h_I[c]."""
    # Compute in float64 via matrix-vector product: 0.5 * h_O @ (dW^2 @ h_I)
    row_err = np.asarray(dw_sq, dtype=np.float64) @ np.asarray(h_in_diag, dtype=np.float64)
    return 0.5 * float(np.dot(np.asarray(h_out_diag, dtype=np.float64), row_err))


def compute_fisher_sensitivity_zero_encode(
    w_sq_row_mean: np.ndarray,
    h_out_diag: np.ndarray,
    h_in_diag: np.ndarray,
    rel_mse: float,
) -> float:
    """Zero-encode predicted Fisher sensitivity before running the trellis encoder.

    Uses the Hadamard-rotated isotropy property: after input Hadamard rotation,
    quantization noise variance is nearly uniform across input columns within each row,
    with per-row scale proportional to row RMS:
        E[dW[r,c]^2] ≈ rel_mse * mean_c(W[r,c]^2)
    so:
        E[S_{i,k}] ≈ 0.5 * rel_mse * (sum_r h_O[r] * row_ms[r]) * (sum_c h_I[c])
    """
    row_term = float(np.dot(np.asarray(h_out_diag, dtype=np.float64),
                            np.asarray(w_sq_row_mean, dtype=np.float64)))
    col_term = float(np.sum(np.asarray(h_in_diag, dtype=np.float64)))
    return 0.5 * float(rel_mse) * row_term * col_term


def dersimonian_laird_tau2(y: np.ndarray, v: np.ndarray,
                           tau_floor: float = 0.02, tau_cap: float = 0.60) -> Tuple[float, float]:
    """Random-effects Empirical-Bayes estimator for group mean mu and between-item variance tau^2.

    Given observations y_j = mu + u_j + e_j with Var(e_j) = v_j, Var(u_j) = tau^2:
    Returns (mu_hat, tau2_hat).
    """
    y = np.asarray(y, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 1e-8)
    n = y.size
    if n == 0:
        return 0.0, tau_floor ** 2
    if n == 1:
        return float(y[0]), tau_floor ** 2

    w = 1.0 / v
    w_sum = float(np.sum(w))
    mu_fe = float(np.sum(w * y) / w_sum)
    q = float(np.sum(w * (y - mu_fe) ** 2))
    c = w_sum - float(np.sum(w * w)) / w_sum
    tau2 = max(0.0, (q - (n - 1)) / max(c, 1e-12))
    tau2 = min(max(tau2, tau_floor ** 2), tau_cap ** 2)

    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    return mu_re, tau2


def hierarchical_eb_fuse(
    tensors: Sequence[TensorInfo],
    formats_by_tensor: Dict[str, List[str]],
    prior_scores: Dict[Tuple[str, str], float],
    probes: Dict[Tuple[str, str], EmpiricalProbe],
    cfg: SensitivityConfig,
) -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], float], Dict[str, object]]:
    """Kink-free scale-coupled Hierarchical Log-Space Empirical-Bayes fusion.

    Key anti-kink design (learned from real multi-format experiments):
    Fitting separate offsets per (role, format) when only a subset of anchor formats are
    probed creates artificial kinks between probed and unprobed formats on the rate-distortion
    curve. Instead, we fit:
      1. One smooth global power exponent gamma (capturing sublinear 2-bit saturation across
         the entire format ladder, auto-estimated from multi-anchor probe ratios if available).
      2. One format-invariant per-role off-diagonal H_O multiplier mu_{role} (capturing
         structural effects like GQA value-head amplification uniformly across all formats!).
      3. One precision-weighted James-Stein shrunk per-tensor residual u_i^EB applied
         UNIFORMLY to all formats k of tensor i:
             log(hat_delta_{i,k}) = gamma * log(S_{i,k}) + mu_{role(i)} + u_i^EB
         guaranteeing 100% smooth, monotone marginal slopes across probed AND unprobed formats!
    """
    tmap = {t.name: t for t in tensors}
    eps = cfg.eps

    # Step 1: Auto-estimate smooth global saturation exponent gamma from multi-format anchor pairs
    if cfg.fisher_gamma is None:
        by_t: Dict[str, List[Tuple[float, float]]] = {}
        for (tname, fmt), pr in probes.items():
            if tname not in tmap:
                continue
            s = prior_scores.get((tname, fmt), 0.0)
            if s > eps and pr.delta_kl > eps:
                by_t.setdefault(tname, []).append((s, pr.delta_kl))
        gammas = []
        for tname, pairs in by_t.items():
            if len(pairs) < 2:
                continue
            pairs.sort(key=lambda x: x[0])
            s_lo, p_lo = pairs[0]
            s_hi, p_hi = pairs[-1]
            if s_hi > s_lo * 1.25 and p_hi > p_lo * 1.05:
                g = math.log(p_hi / p_lo) / math.log(s_hi / s_lo)
                if 0.2 <= g <= 2.0:
                    gammas.append(g)
        if len(gammas) >= 5:
            lo_g, hi_g = cfg.eb_gamma_bounds
            gamma = float(np.clip(np.median(gammas), lo_g, hi_g))
        else:
            gamma = 1.0
    else:
        gamma = float(cfg.fisher_gamma)

    # Step 2: Combine all anchor probes of tensor i into one precision-weighted log-residual (y_i, v_i)
    tensor_obs: Dict[str, Tuple[float, float]] = {}
    by_role: Dict[str, List[Tuple[str, float, float]]] = {}
    all_obs: List[Tuple[str, float, float]] = []

    probes_by_t: Dict[str, List[Tuple[str, EmpiricalProbe]]] = {}
    for (tname, fmt), pr in probes.items():
        if tname in tmap and prior_scores.get((tname, fmt), 0.0) > eps and pr.delta_kl > eps:
            probes_by_t.setdefault(tname, []).append((fmt, pr))

    for tname, plist in probes_by_t.items():
        ys, vs = [], []
        for fmt, pr in plist:
            s = prior_scores[(tname, fmt)]
            y = math.log(pr.delta_kl) - gamma * math.log(s)
            if pr.se_kl > 0.0:
                v = min(max((pr.se_kl / max(pr.delta_kl, eps)) ** 2, 1e-6), 4.0)
            else:
                v = 0.04
            ys.append(y)
            vs.append(v)
        # Inverse-variance pooled per-tensor residual (conservative: average variance across anchors
        # rather than dividing by len(ys) because anchors share the same calibration chunks!)
        ws = [1.0 / v for v in vs]
        wsum = sum(ws)
        y_i = sum(w * y for w, y in zip(ws, ys)) / wsum
        v_i = float(np.mean(vs))
        tensor_obs[tname] = (y_i, v_i)
        role = tmap[tname].role
        by_role.setdefault(role, []).append((tname, y_i, v_i))
        all_obs.append((tname, y_i, v_i))

    # Step 3: Fit hierarchical Empirical-Bayes per-role offsets (mu_role, tau2_role) shrunk toward global
    global_mu, global_tau2 = dersimonian_laird_tau2(
        [x[1] for x in all_obs], [x[2] for x in all_obs],
        tau_floor=cfg.eb_tau_floor, tau_cap=cfg.eb_tau_cap,
    ) if all_obs else (0.0, cfg.eb_tau_floor ** 2)

    role_params: Dict[str, Tuple[float, float]] = {}
    for role, obs in by_role.items():
        if len(obs) >= cfg.eb_min_group_pairs:
            r_mu, r_tau2 = dersimonian_laird_tau2(
                [x[1] for x in obs], [x[2] for x in obs],
                tau_floor=cfg.eb_tau_floor, tau_cap=cfg.eb_tau_cap,
            )
            role_se2 = 1.0 / sum(1.0 / (x[2] + r_tau2) for x in obs)
            w_role = global_tau2 / max(global_tau2 + role_se2, 1e-12)
            mu_shrunk = global_mu + w_role * (r_mu - global_mu)
            role_params[role] = (mu_shrunk, r_tau2)
        else:
            role_params[role] = (global_mu, global_tau2)

    # Step 4: Apply ONE smooth tensor-level EB calibration factor uniformly to ALL formats of tensor i!
    fused: Dict[Tuple[str, str], float] = {}
    fused_se: Dict[Tuple[str, str], float] = {}
    shrink_weights: List[float] = []

    for t in tensors:
        mu, tau2 = role_params.get(t.role, (global_mu, global_tau2))
        if t.name in tensor_obs:
            y_i, v_i = tensor_obs[t.name]
            if cfg.eb_force_shrink is not None:
                b = float(np.clip(cfg.eb_force_shrink, 0.0, 1.0))
            else:
                b = tau2 / max(tau2 + v_i, 1e-12)
            u_eb = b * (y_i - mu)
            post_sd = math.sqrt(max((tau2 * v_i) / max(tau2 + v_i, 1e-12), 0.0))
            shrink_weights.append(b)
        else:
            u_eb = 0.0
            post_sd = math.sqrt(max(tau2, 0.0))

        tensor_scale = math.exp(mu + u_eb)
        for fmt in formats_by_tensor.get(t.name, []):
            s = prior_scores.get((t.name, fmt), 0.0)
            if s <= eps:
                fused[(t.name, fmt)] = 0.0
                fused_se[(t.name, fmt)] = 0.0
                continue
            est = tensor_scale * (s ** gamma)
            fused[(t.name, fmt)] = est
            fused_se[(t.name, fmt)] = est * post_sd

    diag = {
        "n_tensors_probed": len(tensor_obs),
        "fitted_gamma": gamma,
        "global_mu": global_mu,
        "global_tau": math.sqrt(global_tau2),
        "mean_shrink_weight": float(np.mean(shrink_weights)) if shrink_weights else 0.0,
        "min_shrink_weight": float(np.min(shrink_weights)) if shrink_weights else 0.0,
        "max_shrink_weight": float(np.max(shrink_weights)) if shrink_weights else 0.0,
        "role_multipliers": {r: math.exp(m) for r, (m, _) in sorted(role_params.items())},
    }
    return fused, fused_se, diag


def aggregate_multidomain_loss(
    tensors: Sequence[TensorInfo],
    formats_by_tensor: Dict[str, List[str]],
    per_domain_scores: Dict[str, Dict[Tuple[str, str], float]],
    per_domain_se: Optional[Dict[str, Dict[Tuple[str, str], float]]] = None,
    cfg: Optional[SensitivityConfig] = None,
) -> Tuple[Dict[Tuple[str, str], float], Dict[str, float]]:
    """Aggregate multi-domain sensitivities into a single anti-overfitting loss L(i, k).

    Each domain d is first normalized by its total baseline sensitivity scale Z_d
    (mean across all nonzero (tensor, format) entries) so high-entropy domains cannot
    drown out low-entropy domains (e.g., code vs prose).

    Objective:
        L(i, k) = mean_w(tilde_d) + disp_lambda * std_w(tilde_d) + unc_z * se_comb
    (Or smooth minimax Log-Sum-Exp when minimax_beta > 0.)
    """
    cfg = cfg or SensitivityConfig()
    domains = sorted(per_domain_scores.keys())
    if not domains:
        raise ValueError("per_domain_scores must contain at least one domain")

    # Domain weights (default uniform)
    raw_w = {d: (cfg.domain_weights.get(d, 1.0) if cfg.domain_weights else 1.0) for d in domains}
    w_sum = sum(raw_w.values())
    weights = {d: raw_w[d] / w_sum for d in domains}

    # Per-domain normalization constant Z_d = mean over positive scores
    norm_scales: Dict[str, float] = {}
    for d in domains:
        vals = [v for v in per_domain_scores[d].values() if v > cfg.eps]
        norm_scales[d] = float(np.mean(vals)) if vals else 1.0

    out: Dict[Tuple[str, str], float] = {}
    for t in tensors:
        for fmt in formats_by_tensor.get(t.name, []):
            key = (t.name, fmt)
            nd_vals = np.array([per_domain_scores[d].get(key, 0.0) / norm_scales[d] for d in domains],
                               dtype=np.float64)
            w_arr = np.array([weights[d] for d in domains], dtype=np.float64)
            if float(np.max(nd_vals)) <= cfg.eps:
                out[key] = 0.0
                continue

            mean_v = float(np.sum(w_arr * nd_vals))
            if cfg.minimax_beta > 0.0:
                beta = cfg.minimax_beta
                mx = float(np.max(nd_vals))
                lse = mx + (1.0 / beta) * math.log(
                    float(np.sum(w_arr * np.exp(beta * (nd_vals - mx))))
                )
                base_loss = lse
            else:
                var_v = float(np.sum(w_arr * (nd_vals - mean_v) ** 2))
                base_loss = mean_v + cfg.disp_lambda * math.sqrt(max(var_v, 0.0))

            if per_domain_se is not None and cfg.unc_z > 0.0:
                se_arr = np.array([
                    per_domain_se.get(d, {}).get(key, 0.0) / norm_scales[d]
                    for d in domains
                ], dtype=np.float64)
                comb_se = math.sqrt(float(np.sum((w_arr * se_arr) ** 2)))
                base_loss += cfg.unc_z * comb_se

            out[key] = max(0.0, base_loss)

    return out, norm_scales


def compute_round2_interaction_scores(
    tensors: Sequence[TensorInfo],
    formats_by_tensor: Dict[str, List[str]],
    round1_picks: Dict[str, str],
    r1_bf16_scores: Dict[str, Dict[Tuple[str, str], float]],
    r2_qctx_fisher: Dict[str, Dict[Tuple[str, str], float]],
    r2_grad_dot_delta: Dict[str, Dict[Tuple[str, str], float]],
    cfg: Optional[SensitivityConfig] = None,
    r2_eta_fisher: Optional[Dict[str, Dict[Tuple[str, str], float]]] = None,
) -> Dict[str, Dict[Tuple[str, str], float]]:
    """Compute Round-2 Quantized-Context adjusted sensitivity per domain.

    Around the Round-1 quantized model W^(1), replacing tensor i from format k1 to k
    with perturbation eta_{i,k} = W_hat_{i,k} - W_hat_{i,k1} changes whole-model KL by:
        Delta_f_i(k | W^(1)) ≈ <G_i^(1), eta_{i,k}>
                             + 0.5 * tr(H_O^(1) (dW_{i,k} H_I^(1) dW_{i,k}^T - dW_{i,k1} H_I^(1) dW_{i,k1}^T))

    Notes on anti-overfitting safeguards:
    - Because G_i^(1) = grad_{W_i} KL(p_BF16 || p_{W^(1)}) captures cross-layer interactions
      sum_{j != i} H_{ij} dW_j^(1), it can have noise if domains disagree.
    - When `r2_require_domain_agree` is True, we compute the cross-domain sign agreement
      weight a_i = |sum_d sign(g_d)| / D (soft cosine/sign agreement) so cross-layer gradient
      terms are applied ONLY where calibration domains agree on the direction!
    - The quadratic term blends BF16 Fisher and Quantized-Context Fisher by `r2_curv_blend`,
      ensuring positive-definite stability while shifting bit budget toward layers whose
      effective curvature rises under upstream quantization noise.
    - Returns absolute non-negative scores anchored at the Round-1 baseline so MCKP remains
      well-posed and monotone.
    """
    cfg = cfg or SensitivityConfig()
    if cfg.r2_self_term == "exact":
        return _round2_scores_exact(tensors, formats_by_tensor, round1_picks, r1_bf16_scores,
                                    r2_qctx_fisher, r2_grad_dot_delta, cfg, r2_eta_fisher)
    if cfg.r2_self_term != "legacy":
        raise ValueError(f"unknown r2_self_term {cfg.r2_self_term!r} (legacy|exact)")
    domains = sorted(r1_bf16_scores.keys())
    blend = float(np.clip(cfg.r2_curv_blend, 0.0, 1.0))
    alpha = float(cfg.r2_grad_alpha)

    out: Dict[str, Dict[Tuple[str, str], float]] = {d: {} for d in domains}

    for t in tensors:
        k1 = round1_picks[t.name]
        fmts = formats_by_tensor.get(t.name, [])
        for fmt in fmts:
            key = (t.name, fmt)
            # Check cross-domain sign agreement on first-order interaction term
            g_vals = [r2_grad_dot_delta.get(d, {}).get(key, 0.0) for d in domains]
            if cfg.r2_require_domain_agree and len(domains) > 1:
                # Agreement factor in [0, 1]: 1 if all domains agree on sign, 0 if split evenly
                signs = [1.0 if g > 0 else (-1.0 if g < 0 else 0.0) for g in g_vals]
                agree = abs(sum(signs)) / len(domains)
            else:
                agree = 1.0

            for d in domains:
                s_bf16 = r1_bf16_scores[d].get(key, 0.0)
                s_qctx = r2_qctx_fisher.get(d, {}).get(key, s_bf16)
                s_quad = (1.0 - blend) * s_bf16 + blend * s_qctx

                # First-order cross-layer interaction term relative to Round-1 pick k1
                # Note: g_dot = <G^(1), W_hat_k - W_hat_k1>
                # At k == k1, g_dot == 0.
                # Subtracting the self-Hessian projection (already inside s_quad - s_quad(k1)):
                # we damp g_dot by alpha * agree and cap its magnitude to 0.5 * max(s_quad, s_quad_k1)
                # so noisy gradients can never flip a format's sign unphysically.
                g_dot = r2_grad_dot_delta.get(d, {}).get(key, 0.0)
                s_k1_bf16 = r1_bf16_scores[d].get((t.name, k1), 0.0)
                s_k1_qctx = r2_qctx_fisher.get(d, {}).get((t.name, k1), s_k1_bf16)
                s_k1_quad = (1.0 - blend) * s_k1_bf16 + blend * s_k1_qctx

                # Extract pure cross-layer residual: total linear delta minus self-quadratic delta
                quad_diff = s_quad - s_k1_quad
                cross_term = g_dot - quad_diff
                cap = 0.5 * max(s_quad, s_k1_quad, 1e-12)
                cross_clamped = float(np.clip(alpha * agree * cross_term, -cap, cap))

                out[d][key] = max(0.0, s_quad + cross_clamped)

    return out


def _round2_scores_exact(
    tensors: Sequence[TensorInfo],
    formats_by_tensor: Dict[str, List[str]],
    round1_picks: Dict[str, str],
    r1_bf16_scores: Dict[str, Dict[Tuple[str, str], float]],
    r2_qctx_fisher: Dict[str, Dict[Tuple[str, str], float]],
    r2_grad_dot_delta: Dict[str, Dict[Tuple[str, str], float]],
    cfg: SensitivityConfig,
    r2_eta_fisher: Optional[Dict[str, Dict[Tuple[str, str], float]]],
) -> Dict[str, Dict[Tuple[str, str], float]]:
    """Round-2 scores with the module's own error removed from g_dot exactly (r2_self_term="exact").

    G^(1) at the round-1 file holds this module's own error: G = G_cross + H E_k1. With eta = E_k - E_k1:
        g_dot = <G_cross, eta> + <H E_k1, E_k> - 2 s(k1)
        s_eta = 0.5 <eta, H eta> = s(k) + s(k1) - <H E_k1, E_k>
    so  <G_cross, eta> = g_dot + s_eta - (s(k) - s(k1))  for any correlation between E_k and E_k1.
    The legacy form g_dot - (s(k) - s(k1)) equals this minus s_eta: for uncorrelated (trellis) errors that is a
    -(s(k) + s(k1)) bias on every move away from k1. s(.) here is the quantized-context Fisher, the curvature that
    matches G^(1). Missing s_eta is estimated from rho = cfg.r2_err_corr: s_eta = s(k) + s(k1) - 2 rho sqrt(s(k) s(k1)).
    Damping (alpha), domain sign agreement (on the cross term itself) and the 0.5 * max cap are as in legacy.
    """
    domains = sorted(r1_bf16_scores.keys())
    blend = float(np.clip(cfg.r2_curv_blend, 0.0, 1.0))
    alpha = float(cfg.r2_grad_alpha)
    rho = float(np.clip(cfg.r2_err_corr, -1.0, 1.0))
    out: Dict[str, Dict[Tuple[str, str], float]] = {d: {} for d in domains}

    for t in tensors:
        k1 = round1_picks[t.name]
        k1_key = (t.name, k1)
        for fmt in formats_by_tensor.get(t.name, []):
            key = (t.name, fmt)
            vals = {}
            for d in domains:
                s_bf16 = r1_bf16_scores[d].get(key, 0.0)
                s_qctx = r2_qctx_fisher.get(d, {}).get(key, s_bf16)
                s_k1_bf16 = r1_bf16_scores[d].get(k1_key, 0.0)
                s_k1_qctx = r2_qctx_fisher.get(d, {}).get(k1_key, s_k1_bf16)
                s_quad = (1.0 - blend) * s_bf16 + blend * s_qctx
                s_k1_quad = (1.0 - blend) * s_k1_bf16 + blend * s_k1_qctx
                if fmt == k1:
                    cross = 0.0
                else:
                    if key not in r2_grad_dot_delta.get(d, {}):
                        raise KeyError(f"r2_self_term=exact needs grad_dot_delta[{d!r}][{key}]")
                    g_dot = r2_grad_dot_delta[d][key]
                    eta_d = (r2_eta_fisher or {}).get(d, {})
                    if key in eta_d:
                        s_eta = max(float(eta_d[key]), 0.0)
                    else:
                        s_eta = max(s_qctx + s_k1_qctx - 2.0 * rho * math.sqrt(max(s_qctx * s_k1_qctx, 0.0)), 0.0)
                    cross = g_dot + s_eta - (s_qctx - s_k1_qctx)
                if not math.isfinite(cross):
                    raise ValueError(f"non-finite round-2 cross term for {key} in domain {d!r}")
                vals[d] = (s_quad, s_k1_quad, cross)
            if cfg.r2_require_domain_agree and len(domains) > 1:
                signs = [1.0 if vals[d][2] > 0 else (-1.0 if vals[d][2] < 0 else 0.0) for d in domains]
                agree = abs(sum(signs)) / len(domains)
            else:
                agree = 1.0
            for d in domains:
                s_quad, s_k1_quad, cross = vals[d]
                cap = 0.5 * max(s_quad, s_k1_quad, 1e-12)
                out[d][key] = max(0.0, s_quad + float(np.clip(alpha * agree * cross, -cap, cap)))
    return out
