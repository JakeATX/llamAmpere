#!/usr/bin/env python3
"""Measure per-layer-group KLD cost for LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE.

Sweeps one layer group at a time using LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE:
  - baseline:  0-(L-1):0.0   (0% bias, exact unbiased reference)
  - group g:   0-(L-1):0.0,lo-hi:1.0   (only layers lo..hi receive the bonus)
  - uniform:   0-(L-1):1.0   (all layers at 1.0, checks additivity)

Emits a Markdown sensitivity table and a ready-to-paste
LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE=... schedule balancing hit rate vs KLD.

Pure stdlib (no third-party packages). Use --dry-run to inspect the sweep plan
without running a GPU command, or --self-test to verify schedule synthesis on
synthetic layer sensitivities.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_groups(n_layers: int, group_size: int, groups_spec: str | None) -> list[tuple[int, int]]:
    if n_layers <= 0:
        raise ValueError("n_layers must be > 0")
    if not groups_spec:
        if group_size <= 0:
            raise ValueError("group_size must be > 0")
        return [(lo, min(lo + group_size - 1, n_layers - 1)) for lo in range(0, n_layers, group_size)]
    groups: list[tuple[int, int]] = []
    for part in groups_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            lo, hi = int(a_s), int(b_s)
        else:
            lo = hi = int(part)
        if lo < 0 or hi < lo or hi >= n_layers:
            raise ValueError(f"group '{part}' out of range 0..{n_layers - 1}")
        groups.append((lo, hi))
    if not groups:
        raise ValueError("empty --groups spec")
    return groups


def format_ranges(scales: list[float]) -> str:
    parts: list[str] = []
    i = 0
    n = len(scales)
    while i < n:
        val = round(scales[i], 3)
        j = i
        while j + 1 < n and abs(round(scales[j + 1], 3) - val) < 1e-6:
            j += 1
        val_s = f"{val:.3f}".rstrip("0").rstrip(".")
        if not val_s or val_s == "-0":
            val_s = "0"
        if i == j:
            parts.append(f"{i}:{val_s}")
        else:
            parts.append(f"{i}-{j}:{val_s}")
        i = j + 1
    return ",".join(parts)


def extract_metrics(stdout: str, out_json: Path, kld_regex: str, hit_regex: str | None) -> dict[str, Any]:
    data: dict[str, Any] = {}
    if out_json.is_file():
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update(loaded)
    if "kld" not in data:
        if "mean_kld" in data:
            data["kld"] = float(data["mean_kld"])
        else:
            m = re.search(kld_regex, stdout)
            if not m:
                raise RuntimeError(f"could not parse KLD using regex {kld_regex!r} or JSON {out_json}")
            data["kld"] = float(m.group(1))
    else:
        data["kld"] = float(data["kld"])

    if "hit_rate" not in data:
        for key in ("vram_hit_rate", "cache_hit_rate", "vram_prior_frac"):
            if key in data:
                data["hit_rate"] = float(data[key])
                break
        if "hit_rate" not in data and hit_regex:
            m = re.search(hit_regex, stdout)
            if m:
                data["hit_rate"] = float(m.group(1))
    if "hit_rate" in data and data["hit_rate"] is not None:
        data["hit_rate"] = float(data["hit_rate"])
    return data


def recommend_schedule(
    n_layers: int,
    base_kld: float,
    base_hit: float | None,
    group_rows: list[dict[str, Any]],
    min_scale: float,
    max_scale: float,
    kld_budget: float | None,
    max_group_dkld: float | None,
) -> tuple[list[float], str]:
    scales = [1.0] * n_layers
    scored: list[dict[str, Any]] = []
    for row in group_rows:
        dkld = max(0.0, float(row["kld"]) - base_kld)
        dhit = None
        if base_hit is not None and row.get("hit_rate") is not None:
            dhit = float(row["hit_rate"]) - base_hit
        scored.append({**row, "dkld": dkld, "dhit": dhit})

    if kld_budget is not None:
        # Greedy value-per-KLD allocation: assign max_scale to cheapest groups until sum(dkld * scale) reaches budget.
        ranked = sorted(
            scored,
            key=lambda r: (
                r["dkld"] / max(r["dhit"], 1e-6) if (r["dhit"] is not None and r["dhit"] > 0.0) else r["dkld"],
                r["lo"],
            ),
        )
        spent = 0.0
        for r in ranked:
            cost_max = r["dkld"] * max_scale
            cost_one = r["dkld"] * 1.0
            if max_group_dkld is not None and r["dkld"] > max_group_dkld:
                chosen = 0.0
            elif spent + cost_max <= kld_budget:
                chosen = max_scale
            elif spent + cost_one <= kld_budget:
                chosen = 1.0
            elif r["dkld"] > 0.0 and spent < kld_budget:
                chosen = max(min_scale, min(max_scale, (kld_budget - spent) / r["dkld"]))
            else:
                chosen = 0.0 if r["dkld"] > 0.0 else max_scale
            chosen = max(0.0, min(4.0, chosen))
            spent += r["dkld"] * chosen
            for l in range(r["lo"], r["hi"] + 1):
                scales[l] = chosen
    else:
        # Inverse-sensitivity linear map from min_scale (highest dkld) to max_scale (lowest dkld).
        dklds = [r["dkld"] for r in scored]
        lo_d = min(dklds)
        hi_d = max(dklds)
        for r in scored:
            if max_group_dkld is not None and r["dkld"] > max_group_dkld:
                chosen = 0.0
            elif hi_d - lo_d < 1e-12:
                chosen = 1.0
            else:
                frac = (hi_d - r["dkld"]) / (hi_d - lo_d)
                chosen = min_scale + frac * (max_scale - min_scale)
            chosen = max(0.0, min(4.0, chosen))
            for l in range(r["lo"], r["hi"] + 1):
                scales[l] = chosen

    return scales, format_ranges(scales)


def print_report(
    base_kld: float,
    base_hit: float | None,
    uniform_kld: float | None,
    uniform_hit: float | None,
    group_rows: list[dict[str, Any]],
    spec: str,
    bonus: float,
) -> None:
    sum_dkld = sum(max(0.0, r["kld"] - base_kld) for r in group_rows)
    print(f"# Per-Layer Cache-Prior Swap Cost (bonus={bonus:.4f})")
    print(f"- Baseline (0% bias): KLD = {base_kld:.6g}" + (f", hit_rate = {base_hit:.4f}" if base_hit is not None else ""))
    if uniform_kld is not None:
        uni_d = uniform_kld - base_kld
        add_ratio = (uni_d / sum_dkld) if sum_dkld > 1e-12 else math.nan
        extra = f", additivity={add_ratio:.2f}x" if math.isfinite(add_ratio) else ""
        h_s = f", hit_rate = {uniform_hit:.4f}" if uniform_hit is not None else ""
        print(f"- Uniform 1.0: KLD = {uniform_kld:.6g} (dKLD = {uni_d:+.3g}{extra}){h_s}")
    print()
    print("| Layer group | KLD | dKLD vs unbiased | dHit | Share of sum(dKLD) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for r in group_rows:
        dk = r["kld"] - base_kld
        share = (100.0 * max(0.0, dk) / sum_dkld) if sum_dkld > 1e-12 else 0.0
        dh = f"{r['hit_rate'] - base_hit:+.4f}" if (base_hit is not None and r.get("hit_rate") is not None) else "n/a"
        print(f"| {r['lo']}-{r['hi']} | {r['kld']:.6g} | {dk:+.3g} | {dh} | {share:.1f}% |")
    print()
    print("Recommended schedule:")
    print(f"LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE={spec}")


def run_self_test() -> int:
    # Synthetic 40-layer profile: early layers sensitive, middle cheap, late moderate.
    n_layers = 40
    groups = parse_groups(n_layers, 8, None)
    base_kld = 0.00050
    base_hit = 0.800
    synth = [
        {"lo": 0,  "hi": 7,  "kld": 0.00120, "hit_rate": 0.808},
        {"lo": 8,  "hi": 15, "kld": 0.00062, "hit_rate": 0.818},
        {"lo": 16, "hi": 23, "kld": 0.00055, "hit_rate": 0.822},
        {"lo": 24, "hi": 31, "kld": 0.00068, "hit_rate": 0.815},
        {"lo": 32, "hi": 39, "kld": 0.00095, "hit_rate": 0.810},
    ]
    assert len(groups) == len(synth)
    scales, spec = recommend_schedule(n_layers, base_kld, base_hit, synth, min_scale=0.0, max_scale=1.5, kld_budget=0.00055, max_group_dkld=None)
    assert scales[0] == 0.0 and scales[16] == 1.5, f"unexpected scales: {scales}"
    print_report(base_kld, base_hit, 0.00190, 0.865, synth, spec, bonus=0.04)
    # Round-trip check of generated range syntax.
    covered = set()
    for part in spec.split(","):
        rng, val_s = part.split(":")
        v = float(val_s)
        assert 0.0 <= v <= 4.0
        lo_s, hi_s = (rng.split("-") if "-" in rng else (rng, rng))
        for l in range(int(lo_s), int(hi_s) + 1):
            covered.add(l)
    assert covered == set(range(n_layers)), "schedule does not cover all layers"
    print("[PASS] measure_layer_swap_cost.py --self-test")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure per-layer-group KLD cost for LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE")
    ap.add_argument("--n-layers", type=int, default=40, help="total model layers L")
    ap.add_argument("--group-size", type=int, default=4, help="contiguous layers per probe group")
    ap.add_argument("--groups", type=str, default=None, help="explicit groups e.g. '0-7,8-15,16-39'")
    ap.add_argument("--bonus", type=float, default=0.04, help="LLAMA_MOE_CACHE_PRIOR_BONUS used during probe")
    ap.add_argument("--cmd-template", type=str, default=None,
                    help="shell command template with {layer_scale}, {group_tag}, {out_json}; LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE is also set in env")
    ap.add_argument("--kld-regex", type=str, default=r"KLD\s*[=:]\s*([0-9.eE+-]+)", help="fallback regex for KLD in stdout")
    ap.add_argument("--hit-regex", type=str, default=r"vram_prior=[^(]*\[([0-9.]+)%\]", help="fallback regex for hit rate in stdout")
    ap.add_argument("--min-scale", type=float, default=0.0, help="minimum scale for schedule synthesis")
    ap.add_argument("--max-scale", type=float, default=1.25, help="maximum scale for schedule synthesis")
    ap.add_argument("--kld-budget", type=float, default=None, help="optional total additive dKLD budget for greedy allocation")
    ap.add_argument("--max-group-dkld", type=float, default=None, help="force groups above this isolated dKLD to scale 0.0")
    ap.add_argument("--out", type=Path, default=Path("layer_swap_cost.json"), help="JSON summary path")
    ap.add_argument("--dry-run", action="store_true", help="print sweep plan without executing commands")
    ap.add_argument("--self-test", action="store_true", help="run synthetic self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    groups = parse_groups(args.n_layers, args.group_size, args.groups)
    all_zero = f"0-{args.n_layers - 1}:0.0"
    all_one = f"0-{args.n_layers - 1}:1.0"
    plan = [("baseline", all_zero)]
    for lo, hi in groups:
        plan.append((f"g{lo}_{hi}", f"{all_zero},{lo}-{hi}:1.0"))
    plan.append(("uniform", all_one))

    if args.dry_run or not args.cmd_template:
        print(f"Dry-run sweep plan ({len(plan)} runs, bonus={args.bonus:.4f}):")
        for tag, spec in plan:
            print(f"  {tag:10s}  LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE={spec}")
        if not args.dry_run and not args.cmd_template:
            print("\nProvide --cmd-template to execute the sweep.", file=sys.stderr)
            return 2
        return 0

    work_dir = args.out.parent / f".{args.out.stem}_runs"
    work_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    for tag, spec in plan:
        out_json = work_dir / f"{tag}.json"
        if out_json.exists():
            out_json.unlink()
        cmd = args.cmd_template.format(layer_scale=spec, group_tag=tag, out_json=str(out_json))
        env = os.environ.copy()
        env["LLAMA_MOE_CACHE_PRIOR_BONUS"] = f"{args.bonus}"
        env["LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE"] = spec
        print(f"[sweep] {tag}: {spec}", flush=True)
        proc = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"command failed for {tag} (exit {proc.returncode})")
        results[tag] = extract_metrics(proc.stdout + "\n" + proc.stderr, out_json, args.kld_regex, args.hit_regex)
        results[tag]["layer_scale"] = spec

    base = results["baseline"]
    uni = results["uniform"]
    group_rows = []
    for lo, hi in groups:
        r = results[f"g{lo}_{hi}"]
        group_rows.append({"lo": lo, "hi": hi, "kld": r["kld"], "hit_rate": r.get("hit_rate")})

    scales, spec = recommend_schedule(
        args.n_layers, base["kld"], base.get("hit_rate"), group_rows,
        args.min_scale, args.max_scale, args.kld_budget, args.max_group_dkld,
    )
    print_report(base["kld"], base.get("hit_rate"), uni["kld"], uni.get("hit_rate"), group_rows, spec, args.bonus)

    summary = {
        "n_layers": args.n_layers,
        "bonus": args.bonus,
        "baseline": base,
        "uniform": uni,
        "groups": group_rows,
        "recommended_layer_scale": spec,
        "recommended_scales": scales,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
