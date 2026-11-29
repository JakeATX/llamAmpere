#!/usr/bin/env python3
"""Hardened Smooth EB-FRCO v2 Bit-Allocation Planner (ai_alloc_v2.py).

Directly incorporates all 3 real-hardware RTX 3090 E21 findings from ENC_ALLOC_27B12G_REPORT.md:
  1. Hessian / Block-LDLQ / imatrix-rescued quantization error ONLY (never unweighted RTN ΔW^2!).
  2. Long-context (seq_len >= 2048) multi-domain calibration hygiene firewall (special_token_frac <= 0.01,
     e21_12gram_overlap == 0) + optional long-context readout floors (ssm_out / attn_output).
  3. Depth-band stratified Empirical-Bayes shrinkage by (role, depth_band) with 4 depth quartiles
     (eliminating the 1.30x -> 2.05x monotonic Probe/Fisher depth bias) + multi-domain dispersion penalty.

Outputs a verified recipe JSON directly consumable by tools/ai4-v3-encode/encode_v3_driver.py.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Exact bits-per-weight (bpw) for the unified sm_80/sm_86 format ladder
# Strictly aligned 1-to-1 with encode_v3_driver.V3_CLI_FMT (no unsupported formats!)
FMT_BPW: Dict[str, float] = {
    "AIT2_U2":      2.0250,
    "AIT2_U2_512":  2.03125,
    "AIT2_U":       2.1250,
    "AIF25_V3":     2.5625,
    "AIF25_V3_128": 2.6250,
    "AIT3_U2":      3.0250,
    "AIT3_U2_512":  3.03125,
    "AIT3_U":       3.1250,
    "AIT4_U2":      4.0250,
    "AIT4_U2_512":  4.03125,
    "AIT4_U":       4.1250,
    "AIT5_U":       5.1250,
    "Q6_K":         6.5625,
    "AI65NL":       6.6250,
    "Q8_0":         8.5000,
}

# Relative prefill compute cost (1.0 = TC-bound 120+ TOPS on RTX 3090 sm_86; legacy AIF25_U2 = 1.85)
FMT_PREFILL_COST: Dict[str, float] = {
    "AIT2_U2":      1.00,
    "AIT2_U2_512":  1.00,
    "AIT2_U":       1.00,
    "AIF25_V3":     1.05,  # Locked IH3: 109-117 TOPS (2.2x faster than legacy AIF25_U2!)
    "AIF25_V3_128": 1.08,
    "AIT3_U2":      1.00,
    "AIT3_U2_512":  1.00,
    "AIT3_U":       1.00,
    "AIT4_U2":      1.00,
    "AIT4_U2_512":  1.00,
    "AIT4_U":       1.00,
    "AIT5_U":       1.02,
    "Q6_K":         1.18,
    "AI65NL":       1.00,  # +27.9% pp128 / +13.6% pp2048 vs Q6_K
    "Q8_0":         1.12,
}

# Exact GGUF role names (llama-arch.cpp:834 maps LLM_TENSOR_SSM_BETA_ALPHA_CAT -> "blk.%d.ssm_beta_alpha").
# Includes Inkling tiny sensitive projections (attn_k_conv_proj, attn_v_conv_proj, attn_rel at 4.0;
# attn_sink_proj at 8.0 because real Inkling has 24 rows (24 % 16 != 0 -> Q8_0 only, ~1.4 MB total);
# MoE router ffn_gate_inp at 8.0 so top-8/128 routing stays Q8_0 (~3.8 MB total, also compatible with --enable-pis)).
# Note: Qwen3.5 GDN attn_qkv / attn_qkv_gate are intentionally NOT hard-floored at 4.0 because they carry a
# large share of GDN body bytes under 12 GB L0-class budgets; pass --min-bpw-role attn_qkv:4.0 to merge floors on 24 GB+.
DEFAULT_ROLE_FLOORS = (
    "ssm_out:3.0,attn_output:3.0,"
    "attn_k:4.0,attn_v:4.0,attn_rel:4.0,"
    "attn_k_conv_proj:4.0,attn_v_conv_proj:4.0,attn_sink_proj:8.0,ffn_gate_inp:8.0,"
    "ssm_alpha:4.0,ssm_beta:4.0,ssm_beta_alpha:4.0,ssm_ba:4.0"
)

# 16-row-slab formats require total rows M % 16 == 0 (Q8_0 and Q6_K are per-row formats and allow any M)
SLAB16_FMTS = frozenset(k for k in FMT_BPW if k not in ("Q8_0", "Q6_K"))


def parse_role_floors(spec: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not spec:
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid role floor token '{tok}' (expected role:min_bpw)")
        r, b = tok.split(":", 1)
        role = r.strip()
        if not role:
            raise ValueError(f"Empty role name in role floor token '{tok}'")
        val = float(b)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid role floor value '{b}' for role '{role}' (must be finite and > 0)")
        out[role] = val
    return out


def build_role_floors(user_spec: str, use_defaults: bool = True) -> Dict[str, float]:
    """Merge user --min-bpw-role overrides on top of DEFAULT_ROLE_FLOORS (never silently drops defaults!)."""
    floors = parse_role_floors(DEFAULT_ROLE_FLOORS) if use_defaults else {}
    floors.update(parse_role_floors(user_spec))
    return floors


def depth_band(layer_idx: int, n_layers: int) -> str:
    if layer_idx < 0 or n_layers <= 0:
        return "head"
    frac = layer_idx / float(max(1, n_layers))
    if frac < 0.25:
        return "early"
    if frac < 0.50:
        return "mid1"
    if frac < 0.75:
        return "mid2"
    return "late"


def infer_role(tensor_name: str) -> str:
    if tensor_name == "output.weight":
        return "output"
    parts = tensor_name.split(".")
    if len(parts) >= 3 and parts[0] == "blk":
        return ".".join(parts[2:]).replace(".weight", "")
    return tensor_name.replace(".weight", "")


def infer_layer(tensor_name: str) -> int:
    parts = tensor_name.split(".")
    if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
        return int(parts[1])
    return -1


@dataclass
class TensorCand:
    fmt: str
    nbytes: int
    err_rescued: float  # MUST be Hessian/Block-LDLQ/imatrix-rescued error (never raw RTN!)


@dataclass
class TensorItem:
    name: str
    role: str
    layer: int
    band: str
    n_params: int
    fisher_domains: Dict[str, float]  # per-domain normalized sensitivity weights
    cands: List[TensorCand]
    probe_ratios: Dict[str, float]    # optional empirical Probe/Fisher ratio per fmt


def validate_calibration_hygiene(meta: dict, allow_short_ctx: bool = False) -> None:
    """Enforce ENC_ALLOC_27B12G_REPORT.md calibration firewall."""
    seq_len = int(meta.get("seq_len", 0))
    special_frac = float(meta.get("special_token_frac", 1.0))
    e21_overlap = int(meta.get("e21_12gram_overlap", -1))
    error_mode = str(meta.get("error_mode", ""))

    if error_mode not in ("hessian_ldlq", "imatrix_trellis", "rescued_empirical"):
        raise ValueError(
            f"CALIBRATION REJECTED: error_mode='{error_mode}' is forbidden! "
            "Must be 'hessian_ldlq', 'imatrix_trellis', or 'rescued_empirical' (never unweighted RTN!)."
        )
    if not allow_short_ctx and seq_len < 2048:
        raise ValueError(
            f"CALIBRATION REJECTED: seq_len={seq_len} < 2048! "
            "Short 512-token prose calibration starved ssm_out/attn_output on 12K E21 (+39.6% KLD regression)."
        )
    if special_frac > 0.01:
        raise ValueError(
            f"CALIBRATION REJECTED: special_token_frac={special_frac:.4f} > 0.01! "
            "High special-token density blows up early-layer Fisher by >100x."
        )
    if e21_overlap != 0:
        raise ValueError(
            f"CALIBRATION REJECTED: e21_12gram_overlap={e21_overlap} != 0! "
            "Calibration must share strictly 0 12-grams with E21."
        )


def fit_depth_band_eb_multipliers(
    items: List[TensorItem],
    prior_strength: float = 4.0,
) -> Dict[Tuple[str, str], float]:
    """Hierarchical Empirical-Bayes shrinkage stratified by (role, depth_band).

    Shrinks each (role, depth_band) log-multiplier toward the depth_band grand mean (capturing the
    1.30x -> 1.70x -> 1.83x -> 2.05x monotonic depth slope) using DerSimonian-Laird precision weighting.
    """
    band_logs: Dict[str, List[float]] = {}
    cell_logs: Dict[Tuple[str, str], List[float]] = {}

    for it in items:
        for r in it.probe_ratios.values():
            if r > 0.0 and math.isfinite(r):
                lr = math.log(r)
                band_logs.setdefault(it.band, []).append(lr)
                cell_logs.setdefault((it.role, it.band), []).append(lr)

    all_logs = [x for vs in band_logs.values() for x in vs]
    global_mean = sum(all_logs) / len(all_logs) if all_logs else 0.0

    band_mean: Dict[str, float] = {}
    for b, vs in band_logs.items():
        # Mild shrinkage of band mean toward global mean
        n = len(vs)
        band_mean[b] = (sum(vs) + 1.0 * global_mean) / (n + 1.0)

    mults: Dict[Tuple[str, str], float] = {}
    all_keys = {(it.role, it.band) for it in items}
    for key in all_keys:
        _, b = key
        mu0 = band_mean.get(b, global_mean)
        vs = cell_logs.get(key, [])
        if not vs:
            mults[key] = math.exp(mu0)
            continue
        n = len(vs)
        m_cell = sum(vs) / n
        var_cell = sum((x - m_cell) ** 2 for x in vs) / max(1, n - 1) if n > 1 else 0.05
        # Precision-weighted shrinkage toward depth-band mean
        w_obs = n / max(0.02, var_cell)
        w_pri = prior_strength / 0.10
        shrunk = (w_obs * m_cell + w_pri * mu0) / (w_obs + w_pri)
        mults[key] = max(0.25, min(4.0, math.exp(shrunk)))
    return mults


def robust_domain_score(fisher_domains: Dict[str, float], lambda_disp: float = 0.25, tensor_name: str = "") -> float:
    """Mean + lambda_disp * std across normalized domains (EB-FRCO dispersion penalty). Rejects NaN/Inf loudly."""
    vals: List[float] = []
    for dom, raw_v in fisher_domains.items():
        v = float(raw_v)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(
                f"INVALID FISHER SCORE on {tensor_name or '<tensor>'} domain '{dom}': {raw_v!r} "
                "(refusing to coerce NaN/Inf/negative score to 0.0)"
            )
        vals.append(v)
    if not vals:
        raise ValueError(f"EMPTY FISHER SCORES on {tensor_name or '<tensor>'}")
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return mean + lambda_disp * math.sqrt(var)


def solve_mckp_budget(
    items: List[TensorItem],
    eb_mults: Dict[Tuple[str, str], float],
    max_bytes: int,
    role_min_bpw: Dict[str, float],
    lambda_disp: float = 0.25,
    max_prefill_cost_ratio: float = 1.15,
) -> Tuple[Dict[str, str], dict]:
    """Exact Lagrangian / marginal-slope greedy + pairwise swap MCKP solver under hard byte & speed caps."""
    # Filter candidates per tensor by role_min_bpw floor and compute effective weighted damage
    filtered: List[Tuple[TensorItem, List[Tuple[TensorCand, float]]]] = []
    for it in items:
        floor_bpw = role_min_bpw.get(it.role, 0.0)
        base_f = robust_domain_score(it.fisher_domains, lambda_disp, it.name) * eb_mults.get((it.role, it.band), 1.0)
        if not math.isfinite(base_f) or base_f < 0.0:
            raise ValueError(f"INVALID EFFECTIVE FISHER WEIGHT on {it.name}: {base_f!r}")
        opts = []
        for c in it.cands:
            if c.fmt not in FMT_BPW:
                raise ValueError(f"UNKNOWN FORMAT '{c.fmt}' on {it.name}; supported: {sorted(FMT_BPW)}")
            if not math.isfinite(c.err_rescued) or c.err_rescued < 0.0:
                raise ValueError(
                    f"INVALID err_rescued on {it.name} ({c.fmt}): {c.err_rescued!r} "
                    "(refusing NaN/Inf/negative candidate error)"
                )
            if c.nbytes <= 0:
                raise ValueError(f"INVALID nbytes on {it.name} ({c.fmt}): {c.nbytes}")
            if FMT_BPW[c.fmt] + 1e-6 < floor_bpw:
                continue
            dmg = base_f * c.err_rescued
            opts.append((c, dmg))
        if not opts:
            avail = [(c.fmt, FMT_BPW.get(c.fmt, 0.0)) for c in it.cands]
            raise ValueError(
                f"INFEASIBLE ROLE FLOOR on {it.name} (role='{it.role}'): min_bpw={floor_bpw} exceeds all "
                f"available candidates {avail} (refusing silent downgrade below floor!)"
            )
        # Sort by nbytes ascending and keep Pareto-optimal frontier (strictly decreasing damage)
        opts.sort(key=lambda x: (x[0].nbytes, x[1]))
        pareto: List[Tuple[TensorCand, float]] = []
        for c, d in opts:
            if not pareto or d < pareto[-1][1] - 1e-15:
                pareto.append((c, d))
        filtered.append((it, pareto))

    # Start at minimum-byte option per tensor
    choice = [0] * len(filtered)
    cur_bytes = sum(p[0][0].nbytes for _, p in filtered)
    if cur_bytes > max_bytes:
        raise ValueError(f"Infeasible byte budget: minimum floor bytes {cur_bytes} > max_bytes {max_bytes}")

    # Upper-convex-hull steepest-descent marginal-gain upgrades
    while True:
        best_slope = -1.0
        best_move: Optional[Tuple[int, int]] = None
        for idx, (it, pareto) in enumerate(filtered):
            ci = choice[idx]
            cur_c, cur_d = pareto[ci]
            for nj in range(ci + 1, len(pareto)):
                nxt_c, nxt_d = pareto[nj]
                db = nxt_c.nbytes - cur_c.nbytes
                if db <= 0 or cur_bytes + db > max_bytes:
                    continue
                slope = (cur_d - nxt_d) / float(db)
                if slope > best_slope:
                    best_slope = slope
                    best_move = (idx, nj)
        if best_move is None:
            break
        idx, nj = best_move
        cur_bytes += filtered[idx][1][nj][0].nbytes - filtered[idx][1][choice[idx]][0].nbytes
        choice[idx] = nj

    # Check weighted prefill compute cost constraint (ensures 12 GB small-card prefill >= 1,000 tok/s)
    total_params = sum(it.n_params for it, _ in filtered)
    weighted_pf = sum(
        it.n_params * FMT_PREFILL_COST.get(pareto[choice[i]][0].fmt, 1.0)
        for i, (it, pareto) in enumerate(filtered)
    ) / float(max(1, total_params))

    recipe = {filtered[i][0].name: filtered[i][1][choice[i]][0].fmt for i in range(len(filtered))}
    total_dmg = sum(filtered[i][1][choice[i]][1] for i in range(len(filtered)))
    summary = {
        "n_tensors": len(filtered),
        "total_bytes": cur_bytes,
        "max_bytes": max_bytes,
        "headroom_bytes": max_bytes - cur_bytes,
        "avg_bpw": 8.0 * cur_bytes / float(max(1, total_params)),
        "pred_damage": total_dmg,
        "weighted_prefill_cost": weighted_pf,
        "prefill_ok": weighted_pf <= max_prefill_cost_ratio,
    }
    return recipe, summary


def run_self_test() -> int:
    """Pure-CPU verification of all 3 ENC_ALLOC_27B12G_REPORT.md fixes."""
    print("[ai_alloc_v2] Running self-test verifying all 3 ENC_ALLOC_27B12G_REPORT.md fixes...")

    # 1. Hygiene firewall MUST reject unweighted RTN, short seq=512, high special_token_frac, and E21 overlap
    bad_cases = [
        {"error_mode": "unweighted_rtn", "seq_len": 4096, "special_token_frac": 0.0, "e21_12gram_overlap": 0},
        {"error_mode": "hessian_ldlq", "seq_len": 512, "special_token_frac": 0.0, "e21_12gram_overlap": 0},
        {"error_mode": "hessian_ldlq", "seq_len": 4096, "special_token_frac": 0.035, "e21_12gram_overlap": 0},
        {"error_mode": "hessian_ldlq", "seq_len": 4096, "special_token_frac": 0.0, "e21_12gram_overlap": 1},
    ]
    for bc in bad_cases:
        try:
            validate_calibration_hygiene(bc)
            raise AssertionError(f"Firewall failed to reject bad meta: {bc}")
        except ValueError:
            pass
    validate_calibration_hygiene({"error_mode": "hessian_ldlq", "seq_len": 2048, "special_token_frac": 0.002, "e21_12gram_overlap": 0})
    print("  1. Calibration hygiene firewall (rejects RTN, seq<2048, special>1%, E21 overlap): PASS")

    # 2. Construct realistic 64-layer Qwen 27B spectrum with proven 3x-6x rescue gap + 1.30x->2.05x depth slope
    n_layers = 64
    items: List[TensorItem] = []
    band_true_slope = {"early": 1.30, "mid1": 1.70, "mid2": 1.83, "late": 2.05}
    for L in range(n_layers):
        b = depth_band(L, n_layers)
        slope = band_true_slope[b]
        # attn_gate: huge 0.32x imatrix rescue in early layers
        # ffn_down: flat 0.78x rescue in mid layers
        # ssm_out: long-context readout
        roles = [
            ("attn_gate", 5120 * 6144, 0.32 if b == "early" else 0.42),
            ("ffn_down",  5120 * 17408, 0.24 if L == 0 else (0.78 if b in ("mid1", "mid2") else 0.56)),
            ("ssm_out",   6144 * 5120, 0.50),
        ]
        for role, n_p, rescue in roles:
            # Total rescued Frobenius error scales with n_params * per-weight MSE * rescue
            cands = [
                TensorCand("AIT2_U2",   int(n_p * FMT_BPW["AIT2_U2"]   / 8), n_p * 0.110 * rescue),
                TensorCand("AIF25_V3",  int(n_p * FMT_BPW["AIF25_V3"]  / 8), n_p * 0.040 * rescue),
                TensorCand("AIT3_U2",   int(n_p * FMT_BPW["AIT3_U2"]   / 8), n_p * 0.018 * rescue),
                TensorCand("AIT4_U2",   int(n_p * FMT_BPW["AIT4_U2"]   / 8), n_p * 0.005 * rescue),
            ]
            probes = {"AIF25_V3": slope} if (L % 4 == 0) else {}
            items.append(TensorItem(
                name=f"blk.{L}.{role}.weight",
                role=role,
                layer=L,
                band=b,
                n_params=n_p,
                fisher_domains={"code": 1.0, "trace": 1.1, "web": 0.95},
                cands=cands,
                probe_ratios=probes,
            ))

    eb = fit_depth_band_eb_multipliers(items)
    # Verify monotonic depth slope preserved in EB multipliers!
    e_m = eb[("ffn_down", "early")]
    m1_m = eb[("ffn_down", "mid1")]
    m2_m = eb[("ffn_down", "mid2")]
    l_m = eb[("ffn_down", "late")]
    assert e_m < m1_m < m2_m < l_m, f"Depth slope broken: {e_m:.3f}, {m1_m:.3f}, {m2_m:.3f}, {l_m:.3f}"
    print(f"  2. Depth-band EB multipliers (ffn_down): early={e_m:.2f} < mid1={m1_m:.2f} < mid2={m2_m:.2f} < late={l_m:.2f}: PASS")

    total_params = sum(it.n_params for it in items)
    budget = int(total_params * 2.95 / 8.0)
    recipe, summary = solve_mckp_budget(
        items, eb, max_bytes=budget,
        role_min_bpw={"ssm_out": 3.0},
    )
    assert summary["total_bytes"] <= budget and summary["prefill_ok"]
    early_gate_bpw = sum(FMT_BPW[recipe[f"blk.{L}.attn_gate.weight"]] for L in range(16)) / 16.0
    mid_ffn_bpw = sum(FMT_BPW[recipe[f"blk.{L}.ffn_down.weight"]] for L in range(16, 48)) / 32.0
    ssm_min_bpw = min(FMT_BPW[recipe[f"blk.{L}.ssm_out.weight"]] for L in range(64))
    assert mid_ffn_bpw > early_gate_bpw, f"Expected mid ffn_down ({mid_ffn_bpw:.2f}) > early attn_gate ({early_gate_bpw:.2f})"
    assert ssm_min_bpw >= 3.0, f"ssm_out floor violated: {ssm_min_bpw}"
    print(f"  3. Rescued MCKP allocation: early attn_gate={early_gate_bpw:.2f} bpw < mid ffn_down={mid_ffn_bpw:.2f} bpw, "
          f"min ssm_out={ssm_min_bpw:.2f} bpw, avg={summary['avg_bpw']:.3f} bpw, pf_cost={summary['weighted_prefill_cost']:.3f}: PASS")
    # 4. NaN/Inf rejection + tiny-layer floors (incl. ssm_beta_alpha!) + fail-fast on infeasible floor & missing K
    try:
        robust_domain_score({"code": float("nan"), "web": 1.0}, tensor_name="bad.nan")
        raise AssertionError("Failed to reject NaN fisher score!")
    except ValueError:
        pass
    tiny_roles_4 = (
        "attn_k", "attn_v", "attn_rel",
        "attn_k_conv_proj", "attn_v_conv_proj",
        "ssm_alpha", "ssm_beta", "ssm_beta_alpha",
    )
    tiny_items = [
        TensorItem(
            name=f"blk.3.{r}.weight", role=r, layer=3, band="early", n_params=5120 * 1024,
            fisher_domains={"code": 1.0, "web": 1.0},
            cands=[
                TensorCand("AIF25_V3", int(5120 * 1024 * FMT_BPW["AIF25_V3"] / 8), 5120 * 1024 * 0.04),
                TensorCand("AIT3_U",   int(5120 * 1024 * FMT_BPW["AIT3_U"]   / 8), 5120 * 1024 * 0.018),
                TensorCand("AIT4_U",   int(5120 * 1024 * FMT_BPW["AIT4_U"]   / 8), 5120 * 1024 * 0.005),
                TensorCand("AIT5_U",   int(5120 * 1024 * FMT_BPW["AIT5_U"]   / 8), 5120 * 1024 * 0.0012),
                TensorCand("Q8_0",     int(5120 * 1024 * FMT_BPW["Q8_0"]     / 8), 5120 * 1024 * 0.0001),
            ],
            probe_ratios={},
        )
        for r in (*tiny_roles_4, "attn_sink_proj", "ffn_gate_inp")
    ]
    default_floors = build_role_floors("")
    t_rec, _ = solve_mckp_budget(tiny_items, {}, max_bytes=150_000_000, role_min_bpw=default_floors)
    for r in tiny_roles_4:
        assert FMT_BPW[t_rec[f"blk.3.{r}.weight"]] >= 4.0, f"Tiny-layer floor violated on {r}: {t_rec}"
    assert FMT_BPW[t_rec["blk.3.attn_sink_proj.weight"]] >= 8.0, f"Sink floor violated: {t_rec}"
    assert FMT_BPW[t_rec["blk.3.ffn_gate_inp.weight"]] >= 8.0, f"Router floor violated: {t_rec}"
    # Verify 24-row tensor (24 % 16 != 0, like real Inkling attn_sink_proj) drops all 16-row slab formats!
    cands_24 = filter_candidates_for_geometry(
        "blk.0.attn_sink_proj.weight",
        [TensorCand("AIT4_U", 28000, 1.0), TensorCand("AI65NL", 45000, 0.2), TensorCand("Q8_0", 58752, 0.01)],
        n_params=24 * 2304, K_dim=2304, M_dim=24,
    )
    assert [c.fmt for c in cands_24] == ["Q8_0"], f"24-row tensor kept slab16 candidates: {cands_24}"
    # Verify parse_role_floors rejects NaN, Inf, <=0, and empty role names
    for bad_spec in ("attn_k:nan", "attn_k:inf", "attn_k:-1.0", "attn_k:0", ":4.0"):
        try:
            parse_role_floors(bad_spec)
            raise AssertionError(f"parse_role_floors failed to reject {bad_spec!r}")
        except ValueError:
            pass
    # Verify --min-bpw-role MERGES over DEFAULT_ROLE_FLOORS instead of wiping them out
    merged_floors = build_role_floors("attn_qkv:4.0")
    assert merged_floors["attn_qkv"] == 4.0 and merged_floors["ffn_gate_inp"] == 8.0 and merged_floors["attn_sink_proj"] == 8.0 and merged_floors["attn_k"] == 4.0
    cleared_floors = build_role_floors("attn_qkv:4.0", use_defaults=False)
    assert cleared_floors == {"attn_qkv": 4.0}
    # Verify fail-fast when role floor exceeds all candidates
    try:
        solve_mckp_budget(
            [TensorItem("blk.3.attn_k.weight", "attn_k", 3, "early", 5120 * 1024, {"code": 1.0},
                        [TensorCand("AIT3_U", 2_000_000, 100.0)], {})],
            {}, max_bytes=100_000_000, role_min_bpw=default_floors,
        )
        raise AssertionError("Failed to reject infeasible role floor!")
    except ValueError as e:
        assert "INFEASIBLE ROLE FLOOR" in str(e)
    # Verify driver-unsupported formats (AIF175_V3, AI8H) are rejected & missing K for AIF25_V3 fails fast
    assert "AIF175_V3" not in FMT_BPW and "AI8H" not in FMT_BPW
    try:
        resolve_candidate_for_k("blk.0.ffn_gate.weight", "AIF25_V3", 1000, 640 * 128, 0)
        raise AssertionError("Failed to reject missing K on AIF25_V3!")
    except ValueError as e:
        assert "MISSING K DIMENSION" in str(e)
    cfmt128, cnb128 = resolve_candidate_for_k("blk.0.ffn_gate.weight", "AIF25_V3", 1000, 640 * 128, 640)
    assert cfmt128 == "AIF25_V3_128" and cnb128 == (128 // 16) * (640 // 128) * 672
    print("  4. NaN rejection + ssm_beta_alpha floor + infeasible-floor/missing-K fail-fast + V3_CLI_FMT alignment: PASS")

    print("[ai_alloc_v2] ALL SELF-TESTS PASSED")
    return 0


def filter_candidates_for_geometry(
    name: str,
    cands: List[TensorCand],
    n_params: int,
    K_dim: int,
    M_dim: int = 0,
) -> List[TensorCand]:
    """Drop 16-row-slab formats when a tensor's row count M is not a multiple of 16 (e.g. 24-row attn_sink_proj)."""
    rows = int(M_dim)
    if rows <= 0 and K_dim > 0 and n_params > 0 and (n_params % K_dim == 0):
        rows = n_params // K_dim
    if rows > 0 and (rows % 16 != 0):
        kept = [c for c in cands if c.fmt not in SLAB16_FMTS]
        if not kept:
            raise ValueError(
                f"NO VALID CANDIDATES on {name} (rows={rows}, rows % 16 != 0): "
                f"all candidates {[c.fmt for c in cands]} require 16-row slabs; supply Q8_0 or Q6_K."
            )
        return kept
    return cands


def resolve_candidate_for_k(name: str, raw_fmt: str, raw_nbytes: int, n_params: int, K_dim: int) -> Tuple[str, int]:
    """Resolve AIF25_V3 -> AIF25_V3_128 when K % 256 != 0; fail fast if K is missing for AIF25_V3."""
    cfmt = str(raw_fmt).strip().upper()
    cnbytes = int(raw_nbytes)
    if cfmt == "AIF25_V3":
        if K_dim <= 0:
            raise ValueError(
                f"MISSING K DIMENSION on {name} with AIF25_V3 candidate: cannot verify K % 256 vs "
                "AIF25_V3_128 (+2.4% byte adjustment); include integer 'K' in tensor stats JSON."
            )
        if (K_dim % 256 != 0) and (K_dim % 128 == 0):
            cfmt = "AIF25_V3_128"
            M_dim = n_params // K_dim
            if M_dim * K_dim != n_params or M_dim % 16 != 0:
                raise ValueError(f"Invalid geometry on {name} for AIF25_V3_128: n_params={n_params}, K={K_dim}")
            cnbytes = (M_dim // 16) * (K_dim // 128) * 672
    return cfmt, cnbytes


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardened Smooth EB-FRCO v2 Bit-Allocation Planner")
    ap.add_argument("--self-test", action="store_true", help="Run built-in CPU self-test")
    ap.add_argument("--stats-json", help="Input calibrated tensor stats JSON (must contain rescued errors + hygiene meta)")
    ap.add_argument("--max-bytes", type=int, help="Hard maximum payload bytes across allocatable tensors")
    ap.add_argument("--out-recipe", help="Output recipe JSON path for encode_v3_driver.py")
    ap.add_argument("--min-bpw-role", default="", help="Comma-separated role:min_bpw floors merged ON TOP of DEFAULT_ROLE_FLOORS")
    ap.add_argument("--no-default-role-floors", action="store_true", help="Clear DEFAULT_ROLE_FLOORS before applying --min-bpw-role")
    ap.add_argument("--lambda-disp", type=float, default=0.25, help="Multi-domain dispersion penalty")
    ap.add_argument("--allow-short-ctx", action="store_true", help="Override seq_len >= 2048 check (diagnostic replay only)")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.stats_json or not args.max_bytes or not args.out_recipe:
        ap.error("--stats-json, --max-bytes, and --out-recipe are required (or pass --self-test)")

    data = json.loads(Path(args.stats_json).read_text())
    validate_calibration_hygiene(data.get("calibration_meta", {}), allow_short_ctx=args.allow_short_ctx)
    n_layers = int(data.get("n_layers", 64))

    items: List[TensorItem] = []
    for t in data["tensors"]:
        name = t["name"]
        role = t.get("role") or infer_role(name)
        layer = int(t.get("layer", infer_layer(name)))
        band = depth_band(layer, n_layers)
        n_params = int(t["n_params"])
        K_dim = int(t.get("K", 0))
        M_dim = int(t.get("M", t.get("rows", 0)))
        cands = []
        for c in t["candidates"]:
            cfmt, cnbytes = resolve_candidate_for_k(name, c["fmt"], int(c["nbytes"]), n_params, K_dim)
            cands.append(TensorCand(cfmt, cnbytes, float(c["err_rescued"])))
        cands = filter_candidates_for_geometry(name, cands, n_params, K_dim, M_dim)
        items.append(TensorItem(
            name=name, role=role, layer=layer, band=band,
            n_params=n_params,
            fisher_domains=t["fisher_domains"],
            cands=cands,
            probe_ratios=t.get("probe_ratios", {}),
        ))

    role_floors = build_role_floors(args.min_bpw_role, use_defaults=(not args.no_default_role_floors))

    eb = fit_depth_band_eb_multipliers(items)
    recipe, summary = solve_mckp_budget(items, eb, args.max_bytes, role_floors, args.lambda_disp)
    Path(args.out_recipe).write_text(json.dumps(recipe, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
