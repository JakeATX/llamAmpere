#!/usr/bin/env python3
"""llamAmpere Multi-Domain Empirical-Bayes Fisher-RCO Bit/Format Allocator CLI.

Commands:
  plan    --stats STATS.json --target-bpw B [--target-bytes N] [--menu u2w512|u2|u2w384|group]
          [--allocator eb_frco|fisher|eb_probe|raw_rco|local_mse|static|uniform]
          [--ffn-floor-bpw 2.0] [--disp-lambda 0.25] [--unc-z 0.0] [--r2-self-term legacy|exact] [--r2-err-corr 0.0]
          [--out-plan PLAN.json] [--out-tensor-list LIST.txt]
  pareto  --stats STATS.json --target-bpw B [--out PARETO.json]
  export-tensor-list PLAN.json OUT.txt
  selftest

Environment kill switch:
  AI4_ALLOC_MODE=legacy|static|fisher|eb_frco  (overrides --allocator). Default is 'legacy' (the static role table) on this
  test branch; EB-FRCO runs only with --allocator eb_frco or AI4_ALLOC_MODE=eb_frco, until a real-model matched-byte test passes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure local package import works whether invoked as script or module
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from alloc import (  # noqa: E402
    DEFAULT_MENUS,
    FORMAT_REGISTRY,
    AllocationResult,
    ChoiceOption,
    EmpiricalProbe,
    SensitivityConfig,
    TensorInfo,
    aggregate_multidomain_loss,
    allocate_local_mse_mckp,
    allocate_raw_rco,
    allocate_static_heuristic,
    allocate_uniform_baseline,
    classify_tensors,
    compute_round2_interaction_scores,
    detect_architecture_summary,
    hierarchical_eb_fuse,
    solve_mckp,
    solve_speed_pareto,
    valid_menu_for_tensor,
)


def load_stats(path: str):
    """Load sensitivity stats JSON produced by collector/probe pipeline.

    Schema:
      {
        "tensors": [{"name": str, "m": int, "k": int, "n_experts": int}, ...],
        "domains": ["web", "trace", "code", ...],
        "fisher": {domain: {tensor_name: {fmt_name: float}}},
        "probes": {domain: {tensor_name: {fmt_name: {"delta": float, "se": float}}}},   # optional
        "local_mse": {tensor_name: {fmt_name: float}},                                  # optional
        "round2": {                                                                     # optional
          "round1_picks": {tensor_name: fmt_name},
          "qctx_fisher": {domain: {tensor_name: {fmt_name: float}}},
          "grad_dot_delta": {domain: {tensor_name: {fmt_name: float}}},
          "eta_fisher": {domain: {tensor_name: {fmt_name: float}}}   # optional, read only with --r2-self-term exact
        }
      }
    """
    return json.loads(Path(path).read_text())


def _flatten_nested(d: Dict[str, Dict[str, float]]) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    for tname, fdict in d.items():
        for fname, val in fdict.items():
            out[(tname, fname)] = float(val)
    return out


def _flatten_probes(d: Dict[str, Dict[str, dict]]) -> Dict[Tuple[str, str], EmpiricalProbe]:
    out: Dict[Tuple[str, str], EmpiricalProbe] = {}
    for tname, fdict in d.items():
        for fname, rec in fdict.items():
            out[(tname, fname)] = EmpiricalProbe(
                delta_kl=float(rec["delta"]),
                se_kl=float(rec.get("se", 0.0)),
                n_blocks=int(rec.get("n_blocks", 1)),
            )
    return out


def build_plan_from_stats(
    data: dict,
    allocator: str,
    menu_names: List[str],
    target_bytes: Optional[int] = None,
    target_bpw: Optional[float] = None,
    ffn_floor_bpw: float = 2.0,
    cfg: Optional[SensitivityConfig] = None,
    trust_max_frac: float = 0.35,
) -> Tuple[AllocationResult, List[TensorInfo], Dict[str, object]]:
    cfg = cfg or SensitivityConfig()
    raw_t = [(t["name"], t["m"], t["k"], t.get("n_experts", 1)) for t in data["tensors"]]
    tensors = classify_tensors(raw_t)
    arch = detect_architecture_summary(tensors)

    total_params = sum(t.n_params for t in tensors)
    if target_bytes is None:
        if target_bpw is None:
            raise ValueError("Must provide --target-bytes or --target-bpw")
        target_bytes = int(total_params * target_bpw / 8.0)

    menu_by_tensor = {}
    formats_by_tensor = {}
    for t in tensors:
        fl = ffn_floor_bpw if t.is_ffn else 0.0
        specs = valid_menu_for_tensor(t.m, t.k, menu_names, floor_bpw=fl)
        if not specs:
            specs = valid_menu_for_tensor(t.m, t.k, menu_names, floor_bpw=0.0)
        menu_by_tensor[t.name] = specs
        formats_by_tensor[t.name] = [s.name for s in specs]

    domains = list(data.get("domains") or sorted(data.get("fisher", {}).keys()))
    meta: Dict[str, object] = {
        "allocator": allocator,
        "arch": arch,
        "target_bytes": target_bytes,
        "target_bpw": 8.0 * target_bytes / max(total_params, 1),
        "domains": domains,
    }

    if allocator == "uniform":
        res = allocate_uniform_baseline(tensors, menu_by_tensor, target_bytes)
        return res, tensors, meta

    if allocator in ("static", "legacy"):
        res = allocate_static_heuristic(tensors, menu_by_tensor, target_bytes)
        return res, tensors, meta

    if allocator == "local_mse":
        lmse = _flatten_nested(data["local_mse"])
        res = allocate_local_mse_mckp(tensors, menu_by_tensor, lmse, target_bytes)
        return res, tensors, meta

    if allocator == "raw_rco":
        # Single-domain or pooled raw empirical RCO
        pr_doms = data.get("probes", {})
        dom = domains[0] if len(domains) == 1 else None
        if dom is not None:
            emp = {k: v.delta_kl for k, v in _flatten_probes(pr_doms[dom]).items()}
        else:
            agg: Dict[Tuple[str, str], List[float]] = {}
            for d in domains:
                for k, v in _flatten_probes(pr_doms.get(d, {})).items():
                    agg.setdefault(k, []).append(v.delta_kl)
            emp = {k: sum(vs) / len(vs) for k, vs in agg.items()}
        res = allocate_raw_rco(tensors, menu_by_tensor, emp, target_bytes)
        return res, tensors, meta

    # Fisher / Empirical-Bayes Fisher-RCO paths
    per_dom_fisher = {d: _flatten_nested(data["fisher"][d]) for d in domains}
    per_dom_probes = {d: _flatten_probes(data.get("probes", {}).get(d, {})) for d in domains}

    per_dom_scores: Dict[str, Dict[Tuple[str, str], float]] = {}
    per_dom_se: Dict[str, Dict[Tuple[str, str], float]] = {}
    eb_diags: Dict[str, object] = {}

    for d in domains:
        if allocator == "fisher" or not per_dom_probes[d]:
            # Pure analytical multi-domain Fisher (zero empirical probes needed)
            g_use = 1.0 if cfg.fisher_gamma is None else float(cfg.fisher_gamma)
            if g_use != 1.0:
                per_dom_scores[d] = {k: (v ** g_use if v > 0 else 0.0)
                                     for k, v in per_dom_fisher[d].items()}
            else:
                per_dom_scores[d] = dict(per_dom_fisher[d])
            per_dom_se[d] = {k: 0.0 for k in per_dom_scores[d]}
        else:
            fused, fse, diag = hierarchical_eb_fuse(
                tensors, formats_by_tensor, per_dom_fisher[d], per_dom_probes[d], cfg
            )
            per_dom_scores[d] = fused
            per_dom_se[d] = fse
            eb_diags[d] = diag

    trust_ref = None
    max_changed = None
    if allocator == "eb_frco_r2" and "round2" in data:
        r2 = data["round2"]
        r1_picks = r2["round1_picks"]
        qctx_f = {d: _flatten_nested(r2["qctx_fisher"][d]) for d in domains}
        gdot = {d: _flatten_nested(r2["grad_dot_delta"][d]) for d in domains}
        if cfg.r2_self_term == "legacy":
            per_dom_scores = compute_round2_interaction_scores(
                tensors, formats_by_tensor, r1_picks, per_dom_scores, qctx_f, gdot, cfg
            )
        else:
            eta_raw = r2.get("eta_fisher") or {}
            eta_f = {d: _flatten_nested(eta_raw[d]) for d in domains if d in eta_raw}
            per_dom_scores = compute_round2_interaction_scores(
                tensors, formats_by_tensor, r1_picks, per_dom_scores, qctx_f, gdot, cfg, r2_eta_fisher=eta_f
            )
            meta["r2_self_term"] = cfg.r2_self_term
            meta["r2_eta_fisher"] = bool(eta_f)
        trust_ref = r1_picks
        max_changed = max(2, int(round(trust_max_frac * len(tensors))))

    agg_loss, norm_scales = aggregate_multidomain_loss(
        tensors, formats_by_tensor, per_dom_scores, per_dom_se, cfg
    )
    meta["norm_scales"] = norm_scales
    if eb_diags:
        meta["eb_diagnostics"] = eb_diags

    items: List[Tuple[str, List[ChoiceOption]]] = []
    for t in tensors:
        opts = []
        for spec in menu_by_tensor[t.name]:
            nb = spec.n_bytes(t.m, t.k, t.n_experts)
            lat = spec.sm86_latency_us(t.m, t.k, min(t.n_experts, 8) if t.is_moe else 1)
            opts.append(ChoiceOption(spec.name, nb, agg_loss[(t.name, spec.name)], lat))
        items.append((t.name, opts))

    res = solve_mckp(items, target_bytes, polish_2opt=True,
                     trust_ref=trust_ref, max_changed_tensors=max_changed)
    return res, tensors, meta


def write_tensor_list(picks: Dict[str, str], tensors: List[TensorInfo], out_path: str) -> None:
    lines = []
    for t in tensors:
        fmt = picks[t.name]
        tok = FORMAT_REGISTRY[fmt].enc_token
        lines.append(f"{t.name} {tok}  # {fmt}")
    Path(out_path).write_text("\n".join(lines) + "\n")


def cmd_plan(a):
    mode = os.environ.get("AI4_ALLOC_MODE", a.allocator)
    menu = DEFAULT_MENUS[a.menu] if a.menu in DEFAULT_MENUS else [x.strip() for x in a.menu.split(",")]
    data = load_stats(a.stats)
    cfg = SensitivityConfig(
        disp_lambda=a.disp_lambda,
        minimax_beta=a.minimax_beta,
        unc_z=a.unc_z,
        fisher_gamma=a.fisher_gamma,
        r2_grad_alpha=a.r2_grad_alpha,
        r2_curv_blend=a.r2_curv_blend,
        r2_self_term=a.r2_self_term,
        r2_err_corr=a.r2_err_corr,
    )
    res, tensors, meta = build_plan_from_stats(
        data, mode, menu,
        target_bytes=a.target_bytes,
        target_bpw=a.target_bpw,
        ffn_floor_bpw=a.ffn_floor_bpw,
        cfg=cfg,
        trust_max_frac=a.trust_max_frac,
    )
    total_params = sum(t.n_params for t in tensors)
    realized_bpw = 8.0 * res.total_bytes / max(total_params, 1)
    hist: Dict[str, int] = {}
    for fmt in res.picks.values():
        hist[fmt] = hist.get(fmt, 0) + 1
    out = {
        "meta": meta,
        "total_bytes": res.total_bytes,
        "budget_bytes": res.budget_bytes,
        "slack_bytes": res.slack_bytes,
        "realized_bpw": realized_bpw,
        "total_loss": res.total_loss,
        "lp_lower_bound": res.lp_lower_bound,
        "total_sm86_latency_us": res.total_latency_us,
        "format_counts": dict(sorted(hist.items())),
        "picks": res.picks,
    }
    if a.out_plan:
        Path(a.out_plan).write_text(json.dumps(out, indent=2) + "\n")
    if a.out_tensor_list:
        write_tensor_list(res.picks, tensors, a.out_tensor_list)
    print(f"PLAN allocator={mode} bpw={realized_bpw:.4f} bytes={res.total_bytes:,}/{res.budget_bytes:,} "
          f"(slack={res.slack_bytes:,} B) loss={res.total_loss:.6f} lat_us={res.total_latency_us:.1f} "
          f"counts={dict(sorted(hist.items()))}")


def cmd_pareto(a):
    mode = os.environ.get("AI4_ALLOC_MODE", a.allocator)
    menu = DEFAULT_MENUS[a.menu] if a.menu in DEFAULT_MENUS else [x.strip() for x in a.menu.split(",")]
    data = load_stats(a.stats)
    cfg = SensitivityConfig(disp_lambda=a.disp_lambda, unc_z=a.unc_z, fisher_gamma=a.fisher_gamma)
    res0, tensors, meta = build_plan_from_stats(
        data, mode, menu, target_bytes=a.target_bytes, target_bpw=a.target_bpw,
        ffn_floor_bpw=a.ffn_floor_bpw, cfg=cfg,
    )
    # Build items using the same aggregated objective
    domains = list(data.get("domains") or sorted(data.get("fisher", {}).keys()))
    menu_by_tensor = {t.name: valid_menu_for_tensor(t.m, t.k, menu, floor_bpw=a.ffn_floor_bpw if t.is_ffn else 0.0)
                      for t in tensors}
    formats_by_tensor = {t.name: [s.name for s in menu_by_tensor[t.name]] for t in tensors}
    per_dom_fisher = {d: _flatten_nested(data["fisher"][d]) for d in domains}
    per_dom_probes = {d: _flatten_probes(data.get("probes", {}).get(d, {})) for d in domains}
    per_dom_scores = {}
    per_dom_se = {}
    for d in domains:
        if mode == "fisher" or not per_dom_probes[d]:
            per_dom_scores[d] = per_dom_fisher[d]
            per_dom_se[d] = {k: 0.0 for k in per_dom_fisher[d]}
        else:
            f, fse, _ = hierarchical_eb_fuse(tensors, formats_by_tensor, per_dom_fisher[d], per_dom_probes[d], cfg)
            per_dom_scores[d] = f
            per_dom_se[d] = fse
    agg_loss, _ = aggregate_multidomain_loss(tensors, formats_by_tensor, per_dom_scores, per_dom_se, cfg)
    items = [
        (t.name, [ChoiceOption(s.name, s.n_bytes(t.m, t.k, t.n_experts), agg_loss[(t.name, s.name)],
                               s.sm86_latency_us(t.m, t.k, min(t.n_experts, 8) if t.is_moe else 1))
                  for s in menu_by_tensor[t.name]])
        for t in tensors
    ]
    front = solve_speed_pareto(items, res0.budget_bytes)
    rows = []
    for lam, r in front:
        rows.append({
            "lambda_speed": lam,
            "total_bytes": r.total_bytes,
            "total_loss": r.total_loss,
            "total_sm86_latency_us": r.total_latency_us,
            "picks": r.picks,
        })
        print(f"PARETO lam={lam:<7g} loss={r.total_loss:.6f} lat_us={r.total_latency_us:.1f} bytes={r.total_bytes:,}")
    if a.out:
        Path(a.out).write_text(json.dumps({"budget_bytes": res0.budget_bytes, "frontier": rows}, indent=2) + "\n")


def cmd_export(a):
    plan = json.loads(Path(a.plan).read_text())
    lines = []
    for tname, fmt in plan["picks"].items():
        tok = FORMAT_REGISTRY[fmt].enc_token
        lines.append(f"{tname} {tok}  # {fmt}")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} tensors to {a.out}")


def cmd_selftest(_):
    import unittest
    suite = unittest.defaultTestLoader.discover(str(_HERE / "alloc"), pattern="test_*.py")
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("plan")
    p.add_argument("--stats", required=True)
    p.add_argument("--target-bpw", type=float)
    p.add_argument("--target-bytes", type=int)
    p.add_argument("--menu", default="u2w512")
    p.add_argument("--allocator", default="legacy",
                   choices=["uniform", "static", "legacy", "local_mse", "raw_rco", "fisher", "eb_frco", "eb_frco_r2"])
    p.add_argument("--ffn-floor-bpw", type=float, default=2.0)
    p.add_argument("--disp-lambda", type=float, default=0.25)
    p.add_argument("--minimax-beta", type=float, default=0.0)
    p.add_argument("--unc-z", type=float, default=0.0)
    p.add_argument("--fisher-gamma", type=float, default=1.0)
    p.add_argument("--r2-grad-alpha", type=float, default=0.35)
    p.add_argument("--r2-curv-blend", type=float, default=0.50)
    p.add_argument("--r2-self-term", default="legacy", choices=["legacy", "exact"],
                   help="eb_frco_r2 only: 'exact' removes the module's own error from g_dot (EXTREV-GRADALLOC); "
                        "default 'legacy' is unchanged")
    p.add_argument("--r2-err-corr", type=float, default=0.0,
                   help="with --r2-self-term exact and no eta_fisher in stats: assumed H-weighted error cosine")
    p.add_argument("--trust-max-frac", type=float, default=0.35)
    p.add_argument("--out-plan")
    p.add_argument("--out-tensor-list")

    p = sp.add_parser("pareto")
    p.add_argument("--stats", required=True)
    p.add_argument("--target-bpw", type=float)
    p.add_argument("--target-bytes", type=int)
    p.add_argument("--menu", default="u2w512")
    p.add_argument("--allocator", default="legacy")
    p.add_argument("--ffn-floor-bpw", type=float, default=2.0)
    p.add_argument("--disp-lambda", type=float, default=0.25)
    p.add_argument("--unc-z", type=float, default=0.0)
    p.add_argument("--fisher-gamma", type=float, default=1.0)
    p.add_argument("--out")

    p = sp.add_parser("export-tensor-list")
    p.add_argument("plan")
    p.add_argument("out")

    sp.add_parser("selftest")

    a = ap.parse_args()
    {"plan": cmd_plan, "pareto": cmd_pareto, "export-tensor-list": cmd_export, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
