#!/usr/bin/env python3
"""Paired token scorer for two llama-kld-depth CSV sets (dense or MoE).

Validates strict (pos, tok) and teacher alignment, then reports:
  - Paired mean delta (cand - base) for KLD and optional mass-clipped KL
    columns (kl_top20, kl_top100, kl_p95, kl_p99) when present.
  - Top-1 fixed / broken / net counts overall and stratified by teacher margin
    bin (<=0.10, 0.10-0.25, 0.25-0.50, >0.50).
  - flip_p90 counts/rates (disagreements where teacher top-1 prob >= 0.90).
  - Leave-one-token and leave-one-block outlier impact reports, flagging single
    positions or blocks that drive a large share of delta or flip its sign.
  - Stratified contiguous block-bootstrap 95% CIs (default 256-token blocks) and
    optional whole-group/whole-prompt cluster bootstrap CIs via --group-col.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

MASS_KL_COLS = ("kl_top20", "kl_top100", "kl_p95", "kl_p99")
MARGIN_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("<=0.10", float("-inf"), 0.10),
    ("0.10-0.25", 0.10, 0.25),
    ("0.25-0.50", 0.25, 0.50),
    (">0.50", 0.50, float("inf")),
)
REQUIRED_COLS = ("pos", "tok", "kld", "nll_base", "same_top")


class AlignmentError(ValueError):
    """Raised when base and candidate CSVs do not strictly align or contain bad data."""


def _parse_int(raw: str, col: str, path: str, row_num: int) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise AlignmentError(f"{path}:{row_num}: invalid integer for {col}: {raw!r}") from exc


def _parse_bit(raw: str, col: str, path: str, row_num: int) -> int:
    val = _parse_int(raw, col, path, row_num)
    if val not in (0, 1):
        raise AlignmentError(f"{path}:{row_num}: {col} must be 0 or 1, got {val}")
    return val


def _parse_float(raw: str, col: str, path: str, row_num: int, allow_nan: bool = False) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise AlignmentError(f"{path}:{row_num}: invalid float for {col}: {raw!r}") from exc
    if math.isinf(val) or (math.isnan(val) and not allow_nan):
        raise AlignmentError(f"{path}:{row_num}: non-finite value for {col}: {raw!r}")
    return val


def _infer_domains(paths: Sequence[Path]) -> List[str]:
    if len(paths) == 1:
        return [paths[0].stem]
    inferred: List[str] = []
    for p in paths:
        parts = p.name.split(".")
        if len(parts) >= 3 and parts[-1] == "csv":
            inferred.append(parts[-2])
        else:
            inferred.append(p.stem)
    if len(set(inferred)) != len(inferred):
        return [f"{i}:{p.stem}" for i, p in enumerate(paths)]
    return inferred


def _read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not path.is_file():
        raise AlignmentError(f"missing CSV file: {path}")
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise AlignmentError(f"{path}: missing CSV header")
        rows = list(reader)
    if not rows:
        raise AlignmentError(f"{path}: CSV contains zero data rows")
    return list(reader.fieldnames), rows


def _margin_bin(val: float) -> str:
    if math.isnan(val):
        return "unknown"
    for label, lo, hi in MARGIN_BINS:
        if lo < val <= hi:
            return label
    return "unknown"


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _load_aligned_pairs(
    base_paths: Sequence[Path],
    cand_paths: Sequence[Path],
    domains: Optional[Sequence[str]],
    group_col: Optional[str],
    nll_base_tol: float,
    margin_tol: float,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, bool]]:
    if len(base_paths) != len(cand_paths):
        raise AlignmentError(
            f"base/cand file count mismatch: {len(base_paths)} vs {len(cand_paths)}"
        )
    if not base_paths:
        raise AlignmentError("at least one base/cand CSV pair is required")
    dom_labels = list(domains) if domains is not None else _infer_domains(base_paths)
    if len(dom_labels) != len(base_paths):
        raise AlignmentError(
            f"--domains count ({len(dom_labels)}) must match file count ({len(base_paths)})"
        )

    paired: List[Dict[str, Any]] = []
    present_mass_cols: Optional[List[str]] = None
    has_margin_all = True
    has_p_top_all = True
    has_flip_p90_all = True
    has_margin_lb_all = True

    for file_idx, (bp, cp, dom) in enumerate(zip(base_paths, cand_paths, dom_labels)):
        b_cols, b_rows = _read_csv(bp)
        c_cols, c_rows = _read_csv(cp)

        for req in REQUIRED_COLS:
            if req not in b_cols:
                raise AlignmentError(f"{bp}: missing required column {req!r}")
            if req not in c_cols:
                raise AlignmentError(f"{cp}: missing required column {req!r}")
        if group_col is not None:
            if group_col not in b_cols:
                raise AlignmentError(f"{bp}: missing --group-col {group_col!r}")
            if group_col not in c_cols:
                raise AlignmentError(f"{cp}: missing --group-col {group_col!r}")
        if len(b_rows) != len(c_rows):
            raise AlignmentError(
                f"row count mismatch for domain {dom!r}: {bp} has {len(b_rows)} vs {cp} has {len(c_rows)}"
            )

        file_mass_cols = [col for col in MASS_KL_COLS if col in b_cols and col in c_cols]
        # Fail loud if one side has a mass metric column and the other does not.
        for col in MASS_KL_COLS:
            if (col in b_cols) != (col in c_cols):
                raise AlignmentError(
                    f"mass metric column mismatch for domain {dom!r}: {col!r} present in only one CSV"
                )
        if present_mass_cols is None:
            present_mass_cols = file_mass_cols
        elif present_mass_cols != file_mass_cols:
            raise AlignmentError(
                f"inconsistent mass metric columns across domains: {present_mass_cols} vs {file_mass_cols}"
            )

        f_has_margin = "base_margin" in b_cols and "base_margin" in c_cols
        f_has_p_top = "base_p_top" in b_cols and "base_p_top" in c_cols
        f_has_flip = "flip_p90" in b_cols and "flip_p90" in c_cols
        f_has_lb = "base_margin_is_lb" in b_cols and "base_margin_is_lb" in c_cols
        has_margin_all = has_margin_all and f_has_margin
        has_p_top_all = has_p_top_all and f_has_p_top
        has_flip_p90_all = has_flip_p90_all and f_has_flip
        has_margin_lb_all = has_margin_lb_all and f_has_lb

        seen_keys = set()
        for r_idx, (br, cr) in enumerate(zip(b_rows, c_rows)):
            row_num = r_idx + 2
            b_pos = _parse_int(br["pos"], "pos", str(bp), row_num)
            c_pos = _parse_int(cr["pos"], "pos", str(cp), row_num)
            b_tok = _parse_int(br["tok"], "tok", str(bp), row_num)
            c_tok = _parse_int(cr["tok"], "tok", str(cp), row_num)
            if b_pos != c_pos or b_tok != c_tok:
                raise AlignmentError(
                    f"alignment mismatch in domain {dom!r} at data row {r_idx} (line {row_num}): "
                    f"base (pos={b_pos}, tok={b_tok}) != cand (pos={c_pos}, tok={c_tok})"
                )

            group_val = dom
            if group_col is not None:
                b_grp = br[group_col]
                c_grp = cr[group_col]
                if b_grp != c_grp:
                    raise AlignmentError(
                        f"group column {group_col!r} mismatch in domain {dom!r} at pos={b_pos}: "
                        f"{b_grp!r} != {c_grp!r}"
                    )
                group_val = b_grp

            dup_key = (file_idx, group_val, b_pos)
            if dup_key in seen_keys:
                raise AlignmentError(
                    f"duplicate position pos={b_pos} in domain {dom!r}, group {group_val!r}"
                )
            seen_keys.add(dup_key)

            b_nll_base = _parse_float(br["nll_base"], "nll_base", str(bp), row_num)
            c_nll_base = _parse_float(cr["nll_base"], "nll_base", str(cp), row_num)
            if abs(b_nll_base - c_nll_base) > nll_base_tol:
                raise AlignmentError(
                    f"teacher nll_base mismatch in domain {dom!r} at pos={b_pos} (tok={b_tok}): "
                    f"base={b_nll_base} vs cand={c_nll_base} (tol={nll_base_tol})"
                )

            b_kld = _parse_float(br["kld"], "kld", str(bp), row_num)
            c_kld = _parse_float(cr["kld"], "kld", str(cp), row_num)
            b_same = _parse_bit(br["same_top"], "same_top", str(bp), row_num)
            c_same = _parse_bit(cr["same_top"], "same_top", str(cp), row_num)

            b_margin = float("nan")
            if f_has_margin:
                b_margin = _parse_float(br["base_margin"], "base_margin", str(bp), row_num, allow_nan=True)
                c_margin = _parse_float(cr["base_margin"], "base_margin", str(cp), row_num, allow_nan=True)
                if math.isnan(b_margin) != math.isnan(c_margin) or (
                    not math.isnan(b_margin) and abs(b_margin - c_margin) > margin_tol
                ):
                    raise AlignmentError(
                        f"teacher base_margin mismatch in domain {dom!r} at pos={b_pos}: "
                        f"base={b_margin} vs cand={c_margin} (tol={margin_tol})"
                    )

            b_p_top = float("nan")
            if f_has_p_top:
                b_p_top = _parse_float(br["base_p_top"], "base_p_top", str(bp), row_num)
                c_p_top = _parse_float(cr["base_p_top"], "base_p_top", str(cp), row_num)
                if abs(b_p_top - c_p_top) > margin_tol:
                    raise AlignmentError(
                        f"teacher base_p_top mismatch in domain {dom!r} at pos={b_pos}: "
                        f"base={b_p_top} vs cand={c_p_top} (tol={margin_tol})"
                    )

            b_flip = 0
            c_flip = 0
            if f_has_flip:
                b_flip = _parse_bit(br["flip_p90"], "flip_p90", str(bp), row_num)
                c_flip = _parse_bit(cr["flip_p90"], "flip_p90", str(cp), row_num)
            elif f_has_p_top:
                b_flip = 1 if (b_p_top >= 0.90 and b_same == 0) else 0
                c_flip = 1 if (b_p_top >= 0.90 and c_same == 0) else 0

            margin_is_lb = 0
            if f_has_lb:
                margin_is_lb = _parse_bit(br["base_margin_is_lb"], "base_margin_is_lb", str(bp), row_num)

            rec: Dict[str, Any] = {
                "domain": dom,
                "stratum": dom if group_col is None else f"{dom}:{group_val}",
                "group": group_val,
                "file_idx": file_idx,
                "row_in_file": r_idx,
                "pos": b_pos,
                "tok": b_tok,
                "base_kld": b_kld,
                "cand_kld": c_kld,
                "base_same": b_same,
                "cand_same": c_same,
                "base_margin": b_margin,
                "base_margin_is_lb": margin_is_lb,
                "base_p_top": b_p_top,
                "base_flip_p90": b_flip,
                "cand_flip_p90": c_flip,
                "base_mass": {},
                "cand_mass": {},
            }
            for col in file_mass_cols:
                rec["base_mass"][col] = _parse_float(br[col], col, str(bp), row_num)
                rec["cand_mass"][col] = _parse_float(cr[col], col, str(cp), row_num)
            paired.append(rec)

    flags = {
        "has_margin": has_margin_all,
        "has_p_top": has_p_top_all,
        "has_flip_p90": has_flip_p90_all or has_p_top_all,
        "has_margin_lb": has_margin_lb_all,
    }
    return paired, (present_mass_cols or []), flags


def _make_metric_summary(base_vals: Sequence[float], cand_vals: Sequence[float]) -> Dict[str, float]:
    n = len(base_vals)
    sb = sum(base_vals)
    sc = sum(cand_vals)
    bm = sb / n
    cm = sc / n
    delta = cm - bm
    rel_pct = (delta / bm * 100.0) if bm != 0.0 else float("nan")
    return {
        "base_mean": bm,
        "cand_mean": cm,
        "delta": delta,
        "rel_pct": rel_pct,
    }


def _make_top1_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    base_same = sum(r["base_same"] for r in rows)
    cand_same = sum(r["cand_same"] for r in rows)
    fixed = sum(1 for r in rows if r["base_same"] == 0 and r["cand_same"] == 1)
    broken = sum(1 for r in rows if r["base_same"] == 1 and r["cand_same"] == 0)
    return {
        "n": n,
        "base_agree_pct": 100.0 * base_same / n if n else float("nan"),
        "cand_agree_pct": 100.0 * cand_same / n if n else float("nan"),
        "delta_agree_pp": 100.0 * (cand_same - base_same) / n if n else float("nan"),
        "base_disagree": n - base_same,
        "cand_disagree": n - cand_same,
        "fixed": fixed,
        "broken": broken,
        "net_fixed": fixed - broken,
    }


def _build_contiguous_blocks(
    rows: Sequence[Dict[str, Any]], block_size: int
) -> List[Dict[str, Any]]:
    # Partition rows by stratum in original file order so blocks never cross domains or prompts.
    by_stratum: Dict[str, List[Dict[str, Any]]] = {}
    stratum_order: List[str] = []
    for r in rows:
        key = r["stratum"]
        if key not in by_stratum:
            by_stratum[key] = []
            stratum_order.append(key)
        by_stratum[key].append(r)

    blocks: List[Dict[str, Any]] = []
    for key in stratum_order:
        s_rows = by_stratum[key]
        for b_idx, start in enumerate(range(0, len(s_rows), block_size)):
            chunk = s_rows[start : start + block_size]
            blocks.append(
                {
                    "stratum": key,
                    "domain": chunk[0]["domain"],
                    "block_idx": b_idx,
                    "pos_start": chunk[0]["pos"],
                    "pos_end": chunk[-1]["pos"],
                    "rows": chunk,
                }
            )
    return blocks


def _aggregate_unit(
    chunk: Sequence[Dict[str, Any]], mass_cols: Sequence[str]
) -> Dict[str, Any]:
    return {
        "n": len(chunk),
        "base_kld": sum(r["base_kld"] for r in chunk),
        "cand_kld": sum(r["cand_kld"] for r in chunk),
        "delta_same": sum(r["cand_same"] - r["base_same"] for r in chunk),
        "base_mass": {c: sum(r["base_mass"][c] for r in chunk) for c in mass_cols},
        "cand_mass": {c: sum(r["cand_mass"][c] for r in chunk) for c in mass_cols},
    }


def _bootstrap_units(
    bucket_units: Sequence[Sequence[Dict[str, Any]]],
    mass_cols: Sequence[str],
    n_boot: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    if n_boot <= 0:
        return {}
    rng = random.Random(seed)
    boot_kld: List[float] = []
    boot_top1_pp: List[float] = []
    boot_mass: Dict[str, List[float]] = {c: [] for c in mass_cols}

    bucket_lens = [len(u) for u in bucket_units]
    for _ in range(n_boot):
        tot_n = 0
        tot_bk = 0.0
        tot_ck = 0.0
        tot_ds = 0
        tot_bm = [0.0] * len(mass_cols)
        tot_cm = [0.0] * len(mass_cols)
        for units, m in zip(bucket_units, bucket_lens):
            if m == 0:
                continue
            for _ in range(m):
                u = units[rng.randrange(m)]
                tot_n += u["n"]
                tot_bk += u["base_kld"]
                tot_ck += u["cand_kld"]
                tot_ds += u["delta_same"]
                for j, col in enumerate(mass_cols):
                    tot_bm[j] += u["base_mass"][col]
                    tot_cm[j] += u["cand_mass"][col]
        if tot_n <= 0:
            continue
        inv_n = 1.0 / tot_n
        boot_kld.append((tot_ck - tot_bk) * inv_n)
        boot_top1_pp.append(100.0 * tot_ds * inv_n)
        for j, col in enumerate(mass_cols):
            boot_mass[col].append((tot_cm[j] - tot_bm[j]) * inv_n)

    def ci_entry(vals: List[float]) -> Dict[str, float]:
        vals.sort()
        return {
            "ci95_lo": _quantile(vals, 0.025),
            "ci95_hi": _quantile(vals, 0.975),
        }

    out: Dict[str, Dict[str, float]] = {
        "kld_delta": ci_entry(boot_kld),
        "top1_delta_pp": ci_entry(boot_top1_pp),
    }
    for col in mass_cols:
        out[f"{col}_delta"] = ci_entry(boot_mass[col])
    return out


def compute_paired_report(
    base_paths: Sequence[Path],
    cand_paths: Sequence[Path],
    domains: Optional[Sequence[str]] = None,
    block_size: int = 256,
    n_boot: int = 2000,
    seed: int = 0,
    group_col: Optional[str] = None,
    top_outliers: int = 5,
    nll_base_tol: float = 1e-5,
    margin_tol: float = 1e-5,
) -> Dict[str, Any]:
    if block_size < 1:
        raise ValueError("--block-size must be >= 1")
    if n_boot < 0:
        raise ValueError("--n-boot must be >= 0")
    if top_outliers < 1:
        raise ValueError("--top-outliers must be >= 1")

    rows, mass_cols, flags = _load_aligned_pairs(
        base_paths=base_paths,
        cand_paths=cand_paths,
        domains=domains,
        group_col=group_col,
        nll_base_tol=nll_base_tol,
        margin_tol=margin_tol,
    )
    n = len(rows)
    base_klds = [r["base_kld"] for r in rows]
    cand_klds = [r["cand_kld"] for r in rows]
    total_base = sum(base_klds)
    total_cand = sum(cand_klds)
    total_delta = total_cand - total_base

    metrics: Dict[str, Dict[str, float]] = {
        "kld": _make_metric_summary(base_klds, cand_klds)
    }
    for col in mass_cols:
        metrics[col] = _make_metric_summary(
            [r["base_mass"][col] for r in rows],
            [r["cand_mass"][col] for r in rows],
        )

    top1_overall = _make_top1_summary(rows)

    margin_strat: Dict[str, Dict[str, Any]] = {}
    margin_lb_count = sum(r["base_margin_is_lb"] for r in rows) if flags["has_margin_lb"] else 0
    if flags["has_margin"]:
        buckets: Dict[str, List[Dict[str, Any]]] = {label: [] for label, _, _ in MARGIN_BINS}
        for r in rows:
            bname = _margin_bin(r["base_margin"])
            buckets.setdefault(bname, []).append(r)
        for label, _, _ in MARGIN_BINS:
            margin_strat[label] = _make_top1_summary(buckets[label])
        if "unknown" in buckets:
            margin_strat["unknown"] = _make_top1_summary(buckets["unknown"])

    flip_p90: Optional[Dict[str, Any]] = None
    if flags["has_flip_p90"]:
        if flags["has_p_top"]:
            p90_rows = [r for r in rows if r["base_p_top"] >= 0.90]
            n_p90 = len(p90_rows)
            b_flips = sum(r["base_flip_p90"] for r in p90_rows)
            c_flips = sum(r["cand_flip_p90"] for r in p90_rows)
            fixed_p90 = sum(1 for r in p90_rows if r["base_flip_p90"] == 1 and r["cand_flip_p90"] == 0)
            broken_p90 = sum(1 for r in p90_rows if r["base_flip_p90"] == 0 and r["cand_flip_p90"] == 1)
        else:
            n_p90 = 0
            b_flips = sum(r["base_flip_p90"] for r in rows)
            c_flips = sum(r["cand_flip_p90"] for r in rows)
            fixed_p90 = sum(1 for r in rows if r["base_flip_p90"] == 1 and r["cand_flip_p90"] == 0)
            broken_p90 = sum(1 for r in rows if r["base_flip_p90"] == 0 and r["cand_flip_p90"] == 1)
        flip_p90 = {
            "n_p90": n_p90 if flags["has_p_top"] else None,
            "base_flips": b_flips,
            "cand_flips": c_flips,
            "base_rate_pct": (100.0 * b_flips / n_p90) if (flags["has_p_top"] and n_p90 > 0) else None,
            "cand_rate_pct": (100.0 * c_flips / n_p90) if (flags["has_p_top"] and n_p90 > 0) else None,
            "fixed": fixed_p90,
            "broken": broken_p90,
            "net_fixed": fixed_p90 - broken_p90,
        }

    # Per-domain breakdown
    domain_order: List[str] = []
    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        d = r["domain"]
        if d not in by_domain:
            by_domain[d] = []
            domain_order.append(d)
        by_domain[d].append(r)
    domain_summaries: List[Dict[str, Any]] = []
    for d in domain_order:
        drows = by_domain[d]
        ds = {
            "domain": d,
            "n": len(drows),
            "kld": _make_metric_summary(
                [r["base_kld"] for r in drows],
                [r["cand_kld"] for r in drows],
            ),
            "top1": _make_top1_summary(drows),
        }
        for col in mass_cols:
            ds[col] = _make_metric_summary(
                [r["base_mass"][col] for r in drows],
                [r["cand_mass"][col] for r in drows],
            )
        domain_summaries.append(ds)

    # Leave-one-token outlier report
    token_impacts: List[Dict[str, Any]] = []
    for r in rows:
        d_i = r["cand_kld"] - r["base_kld"]
        share_pct = (d_i / total_delta * 100.0) if total_delta != 0.0 else float("nan")
        if n > 1:
            loo_base = (total_base - r["base_kld"]) / (n - 1)
            loo_cand = (total_cand - r["cand_kld"]) / (n - 1)
            loo_delta = loo_cand - loo_base
        else:
            loo_base = float("nan")
            loo_cand = float("nan")
            loo_delta = float("nan")
        sign_flip = (
            total_delta != 0.0
            and not math.isnan(loo_delta)
            and loo_delta != 0.0
            and ((total_delta > 0.0) != (loo_delta > 0.0))
        )
        token_impacts.append(
            {
                "domain": r["domain"],
                "group": r["group"],
                "pos": r["pos"],
                "tok": r["tok"],
                "base_kld": r["base_kld"],
                "cand_kld": r["cand_kld"],
                "delta": d_i,
                "share_of_total_delta_pct": share_pct,
                "base_margin": None if math.isnan(r["base_margin"]) else r["base_margin"],
                "base_same_top": r["base_same"],
                "cand_same_top": r["cand_same"],
                "loo_base_mean": loo_base,
                "loo_cand_mean": loo_cand,
                "loo_delta": loo_delta,
                "sign_flip": sign_flip,
            }
        )
    token_impacts.sort(key=lambda x: abs(x["delta"]), reverse=True)
    any_token_sign_flip = any(x["sign_flip"] for x in token_impacts)
    top_token_outliers = token_impacts[:top_outliers]

    # Leave-one-block outlier report + block bootstrap units (stratified by stratum)
    blocks = _build_contiguous_blocks(rows, block_size)
    block_impacts: List[Dict[str, Any]] = []
    bucket_block_units: Dict[str, List[Dict[str, Any]]] = {}
    stratum_order: List[str] = []
    for blk in blocks:
        agg = _aggregate_unit(blk["rows"], mass_cols)
        sk = blk["stratum"]
        if sk not in bucket_block_units:
            bucket_block_units[sk] = []
            stratum_order.append(sk)
        bucket_block_units[sk].append(agg)

        m = agg["n"]
        b_delta = agg["cand_kld"] - agg["base_kld"]
        share_pct = (b_delta / total_delta * 100.0) if total_delta != 0.0 else float("nan")
        if n > m:
            loo_base = (total_base - agg["base_kld"]) / (n - m)
            loo_cand = (total_cand - agg["cand_kld"]) / (n - m)
            loo_delta = loo_cand - loo_base
        else:
            loo_base = float("nan")
            loo_cand = float("nan")
            loo_delta = float("nan")
        sign_flip = (
            total_delta != 0.0
            and not math.isnan(loo_delta)
            and loo_delta != 0.0
            and ((total_delta > 0.0) != (loo_delta > 0.0))
        )
        block_impacts.append(
            {
                "domain": blk["domain"],
                "stratum": sk,
                "block_idx": blk["block_idx"],
                "pos_start": blk["pos_start"],
                "pos_end": blk["pos_end"],
                "n_rows": m,
                "block_delta_sum": b_delta,
                "share_of_total_delta_pct": share_pct,
                "loo_base_mean": loo_base,
                "loo_cand_mean": loo_cand,
                "loo_delta": loo_delta,
                "sign_flip": sign_flip,
            }
        )
    block_impacts.sort(key=lambda x: abs(x["block_delta_sum"]), reverse=True)
    any_block_sign_flip = any(x["sign_flip"] for x in block_impacts)
    top_block_outliers = block_impacts[:top_outliers]

    block_boot = _bootstrap_units(
        [bucket_block_units[sk] for sk in stratum_order],
        mass_cols=mass_cols,
        n_boot=n_boot,
        seed=seed,
    )

    group_boot: Optional[Dict[str, Any]] = None
    if group_col is not None:
        by_group: Dict[str, List[Dict[str, Any]]] = {}
        grp_order: List[str] = []
        for r in rows:
            gv = r["group"]
            if gv not in by_group:
                by_group[gv] = []
                grp_order.append(gv)
            by_group[gv].append(r)
        grp_units = [_aggregate_unit(by_group[gv], mass_cols) for gv in grp_order]
        group_boot = {
            "group_col": group_col,
            "n_groups": len(grp_order),
            "cis": _bootstrap_units([grp_units], mass_cols=mass_cols, n_boot=n_boot, seed=seed),
        }

    return {
        "n_positions": n,
        "n_domains": len(domain_order),
        "domains": domain_order,
        "mass_metrics_present": mass_cols,
        "block_size": block_size,
        "n_blocks": len(blocks),
        "n_boot": n_boot,
        "seed": seed,
        "metrics": metrics,
        "top1_overall": top1_overall,
        "margin_stratified": margin_strat,
        "margin_lb_count": margin_lb_count,
        "flip_p90": flip_p90,
        "domain_summaries": domain_summaries,
        "outliers": {
            "any_token_sign_flip": any_token_sign_flip,
            "any_block_sign_flip": any_block_sign_flip,
            "top_tokens": top_token_outliers,
            "top_blocks": top_block_outliers,
        },
        "block_bootstrap_95ci": block_boot,
        "group_bootstrap_95ci": group_boot,
    }


def _fmt_float(val: Optional[float], digits: int = 6) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val:.{digits}f}"


def _fmt_pct(val: Optional[float], digits: int = 1, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val:+.{digits}f}%" if signed else f"{val:.{digits}f}%"


def format_report(rep: Dict[str, Any], base_label: str, cand_label: str) -> str:
    lines: List[str] = []
    lines.append(
        f"Paired Score: {cand_label} vs {base_label}  "
        f"(n={rep['n_positions']}, domains={','.join(rep['domains'])}, "
        f"block={rep['block_size']}, blocks={rep['n_blocks']}, boot={rep['n_boot']})"
    )
    lines.append("")
    lines.append("== Paired Distribution Metrics (delta = cand - base; negative KL is better) ==")
    lines.append(
        f"{'metric':<12} {'base':>11} {'cand':>11} {'delta':>12} {'rel%':>9} {'block_95ci_lo':>14} {'block_95ci_hi':>14}"
    )
    bci = rep["block_bootstrap_95ci"]
    for name, m in rep["metrics"].items():
        ci = bci.get(f"{name}_delta", {})
        lines.append(
            f"{name:<12} {m['base_mean']:>11.6f} {m['cand_mean']:>11.6f} "
            f"{m['delta']:>+12.6f} {_fmt_pct(m['rel_pct'], 2, signed=True):>9} "
            f"{_fmt_float(ci.get('ci95_lo'), 6):>14} {_fmt_float(ci.get('ci95_hi'), 6):>14}"
        )

    t1 = rep["top1_overall"]
    tci = bci.get("top1_delta_pp", {})
    lines.append("")
    lines.append(
        f"Top-1 agreement: base {t1['base_agree_pct']:.3f}% ({t1['base_disagree']} disagree) "
        f"-> cand {t1['cand_agree_pct']:.3f}% ({t1['cand_disagree']} disagree) | "
        f"delta {t1['delta_agree_pp']:+.3f} pp "
        f"[95% CI {_fmt_float(tci.get('ci95_lo'), 3)}, {_fmt_float(tci.get('ci95_hi'), 3)}] | "
        f"fixed={t1['fixed']} broken={t1['broken']} net={t1['net_fixed']:+d}"
    )

    if rep["group_bootstrap_95ci"] is not None:
        gb = rep["group_bootstrap_95ci"]
        gc = gb["cis"]
        lines.append(
            f"Whole-group bootstrap (--group-col={gb['group_col']}, groups={gb['n_groups']}): "
            f"dKLD [{_fmt_float(gc['kld_delta']['ci95_lo'], 6)}, {_fmt_float(gc['kld_delta']['ci95_hi'], 6)}], "
            f"dTop1 [{_fmt_float(gc['top1_delta_pp']['ci95_lo'], 3)}, {_fmt_float(gc['top1_delta_pp']['ci95_hi'], 3)}] pp"
        )

    fp = rep["flip_p90"]
    if fp is not None:
        if fp["n_p90"] is not None:
            lines.append(
                f"flip_p90 (base_p_top >= 0.90, n={fp['n_p90']}): "
                f"base {fp['base_flips']} ({_fmt_pct(fp['base_rate_pct'], 3)}) "
                f"-> cand {fp['cand_flips']} ({_fmt_pct(fp['cand_rate_pct'], 3)}) | "
                f"fixed={fp['fixed']} broken={fp['broken']} net={fp['net_fixed']:+d}"
            )
        else:
            lines.append(
                f"flip_p90: base {fp['base_flips']} -> cand {fp['cand_flips']} | "
                f"fixed={fp['fixed']} broken={fp['broken']} net={fp['net_fixed']:+d}"
            )

    if rep["margin_stratified"]:
        lines.append("")
        note = f" (lower-bound rows={rep['margin_lb_count']})" if rep["margin_lb_count"] else ""
        lines.append(f"== Top-1 by Teacher Margin Bin{note} ==")
        lines.append(
            f"{'margin':<10} {'n':>7} {'base_dis':>9} {'cand_dis':>9} {'fixed':>7} {'broken':>7} {'net':>6}"
        )
        for label, s in rep["margin_stratified"].items():
            lines.append(
                f"{label:<10} {s['n']:>7} {s['base_disagree']:>9} {s['cand_disagree']:>9} "
                f"{s['fixed']:>7} {s['broken']:>7} {s['net_fixed']:>+6d}"
            )

    if len(rep["domain_summaries"]) > 1:
        lines.append("")
        lines.append("== Per-Domain Breakdown ==")
        lines.append(
            f"{'domain':<14} {'n':>7} {'base_kld':>10} {'cand_kld':>10} {'delta':>11} {'rel%':>8} {'net_fix':>8}"
        )
        for ds in rep["domain_summaries"]:
            km = ds["kld"]
            lines.append(
                f"{ds['domain']:<14} {ds['n']:>7} {km['base_mean']:>10.6f} {km['cand_mean']:>10.6f} "
                f"{km['delta']:>+11.6f} {_fmt_pct(km['rel_pct'], 2, signed=True):>8} {ds['top1']['net_fixed']:>+8d}"
            )

    out = rep["outliers"]
    lines.append("")
    tok_warn = " [SIGN FLIP DETECTED]" if out["any_token_sign_flip"] else ""
    lines.append(f"== Leave-One-Token Outlier Sensitivity (top {len(out['top_tokens'])}){tok_warn} ==")
    lines.append(
        f"{'domain':<10} {'pos':>7} {'tok':>7} {'base_kld':>9} {'cand_kld':>9} "
        f"{'delta':>10} {'share%':>8} {'loo_base':>9} {'loo_cand':>9} {'loo_d':>10} {'flip':>5}"
    )
    for x in out["top_tokens"]:
        lines.append(
            f"{x['domain']:<10} {x['pos']:>7} {x['tok']:>7} {x['base_kld']:>9.4f} {x['cand_kld']:>9.4f} "
            f"{x['delta']:>+10.4f} {_fmt_pct(x['share_of_total_delta_pct'], 1):>8} "
            f"{_fmt_float(x['loo_base_mean'], 6):>9} {_fmt_float(x['loo_cand_mean'], 6):>9} "
            f"{_fmt_float(x['loo_delta'], 6):>10} {'YES' if x['sign_flip'] else 'no':>5}"
        )

    blk_warn = " [SIGN FLIP DETECTED]" if out["any_block_sign_flip"] else ""
    lines.append("")
    lines.append(f"== Leave-One-Block Outlier Sensitivity (block={rep['block_size']}, top {len(out['top_blocks'])}){blk_warn} ==")
    lines.append(
        f"{'domain':<10} {'blk':>4} {'pos_range':<15} {'n':>5} {'blk_delta':>10} "
        f"{'share%':>8} {'loo_base':>9} {'loo_cand':>9} {'loo_d':>10} {'flip':>5}"
    )
    for x in out["top_blocks"]:
        pr = f"{x['pos_start']}-{x['pos_end']}"
        lines.append(
            f"{x['domain']:<10} {x['block_idx']:>4} {pr:<15} {x['n_rows']:>5} "
            f"{x['block_delta_sum']:>+10.4f} {_fmt_pct(x['share_of_total_delta_pct'], 1):>8} "
            f"{_fmt_float(x['loo_base_mean'], 6):>9} {_fmt_float(x['loo_cand_mean'], 6):>9} "
            f"{_fmt_float(x['loo_delta'], 6):>10} {'YES' if x['sign_flip'] else 'no':>5}"
        )
    return "\n".join(lines)


def _label_from_paths(paths: Sequence[Path]) -> str:
    if len(paths) == 1:
        return paths[0].name
    return paths[0].name.split(".")[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Strict paired token scorer for llama-kld-depth CSVs."
    )
    parser.add_argument("--base", nargs="+", required=True, type=Path, help="Base CSV file(s)")
    parser.add_argument("--cand", nargs="+", required=True, type=Path, help="Candidate CSV file(s)")
    parser.add_argument("--domains", nargs="+", default=None, help="Optional domain label per CSV pair")
    parser.add_argument("--block-size", type=int, default=256, help="Contiguous block size (default: 256)")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed (default: 0)")
    parser.add_argument("--group-col", default=None, help="Optional column for whole-prompt/group bootstrap")
    parser.add_argument("--top-outliers", type=int, default=5, help="Rows in leave-one-out tables (default: 5)")
    parser.add_argument("--nll-base-tol", type=float, default=1e-5, help="Teacher nll_base match tolerance")
    parser.add_argument("--margin-tol", type=float, default=1e-5, help="Teacher margin/p_top match tolerance")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    try:
        rep = compute_paired_report(
            base_paths=args.base,
            cand_paths=args.cand,
            domains=args.domains,
            block_size=args.block_size,
            n_boot=args.n_boot,
            seed=args.seed,
            group_col=args.group_col,
            top_outliers=args.top_outliers,
            nll_base_tol=args.nll_base_tol,
            margin_tol=args.margin_tol,
        )
    except (AlignmentError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_report(rep, _label_from_paths(args.base), _label_from_paths(args.cand)))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
