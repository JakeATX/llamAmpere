#!/usr/bin/env python3
"""Parse [amp-tape-profile] and [amp-kl-polish] logs for Gate G0 / G4 / G5.

Reports per-step sequence count N (from Pass B `sps=`), reverse-tape share of
wall step time, per-node capture cost (`cb_d2h / cap_taken` and `total / cap_taken`),
and checks that each row's component sum reconciles with logged `total=`.

Behavior notes:
- Starts a new run record on every `[amp-kl-polish] Pass B:` line and ignores
  pre-Pass-B rows (e.g., YAQA collection) by default so different tapes are
  never pooled together. Use `--include-pre-passb` to inspect standalone rows.
- Detects `[amp-kl-polish] resumed checkpoint ... last_step=<K>` and refuses
  to report an unadjusted tape share for resumed runs.
- `amp_yaqa.cpp` prints all 8 timing fields independently with `%.0f` after
  computing `ms_elem = total - (fwd + logit_lm + mm_deq + mm_gemm + hooks + flash)`.
  Pure `%.0f` print rounding can produce up to 3.5 ms difference when
  `mm_deq == 0` (4.0 ms otherwise). By default diffs within that rounding
  bound pass (with a note when above `--tolerance-ms`, default 1.0 ms); pass
  `--strict` to exit non-zero on any row above `--tolerance-ms`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

TAPE_BASE_RE = re.compile(
    r"\[amp-tape-profile\]\s+"
    r"seq=(?P<seq>\d+)\s+"
    r"\(T=(?P<T>\d+),\s*pre=(?P<pre>\d+),\s*draws=(?P<draws>\d+),\s*"
    r"cap=(?P<cap_taken>\d+)/(?P<cap_total>\d+),\s*bridged=(?P<bridged>\d+)\):\s*"
    r"total=(?P<total_ms>\d+(?:\.\d+)?)ms\s*\|\s*"
    r"fwd=(?P<fwd_ms>\d+(?:\.\d+)?)ms\s*\(cb_d2h=(?P<cb_d2h_ms>\d+(?:\.\d+)?)ms\)\s*\|\s*"
    r"logit\+lm=(?P<logit_lm_ms>\d+(?:\.\d+)?)ms\s*\(gpu=(?P<logit_gpu>\d+)\)\s*\|\s*"
    r"mm_deq=(?P<mm_deq_ms>\d+(?:\.\d+)?)ms\s+"
    r"mm_gemm=(?P<mm_gemm_ms>\d+(?:\.\d+)?)ms\s*"
    r"\(wcache=(?P<wcache>\d+)\s+direct=(?P<direct>\d+)\)\s*\|\s*"
    r"hooks=(?P<hooks_ms>\d+(?:\.\d+)?)ms\s*\|\s*"
    r"flash=(?P<flash_ms>\d+(?:\.\d+)?)ms\s*\(gpu=(?P<flash_gpu>\d+)\)\s*\|\s*"
    r"elem=(?P<elem_ms>\d+(?:\.\d+)?)ms"
)

TAPE_GPU_TAIL_RE = re.compile(
    r"\|\s*gpu_tape=(?P<gpu_tape>\d+)\s+"
    r"act=(?P<act_gpu>\d+)/(?P<act_host>\d+)\s*"
    r"\((?P<act_mib>\d+(?:\.\d+)?)MiB\)\s+"
    r"bwd=(?P<bwd_gpu>\d+)/(?P<bwd_cpu>\d+)\s+"
    r"d2h=(?P<d2h>\d+)\s+"
    r"h2d=(?P<h2d>\d+)"
)

# Anchor after the quoted student path so parentheses inside paths do not break kv parsing.
PASS_B_RE = re.compile(
    r"\[amp-kl-polish\]\s+Pass B:\s+loading student\s+'[^']*'\s*\((?P<kv>[^)]+)\)"
)
PASS_B_FALLBACK_RE = re.compile(
    r"\[amp-kl-polish\]\s+Pass B:.*\((?P<kv>[^)]+)\)\s*\.\.\."
)

APPLIED_RE = re.compile(
    r"\[amp-kl-polish\]\s+APPLIED atomically in\s+(?P<elapsed_s>\d+(?:\.\d+)?)\s*s"
)

NO_IMPROVE_RE = re.compile(
    r"\[amp-kl-polish\]\s+Validation\s+.*?\bdid not improve in\s+(?P<elapsed_s>\d+(?:\.\d+)?)\s*s"
)

SUMMARY_ELAPSED_RE = re.compile(
    r"\[llama-kl-polish\].*?\belapsed=(?P<elapsed_s>\d+(?:\.\d+)?)s"
)

RESUMED_RE = re.compile(
    r"\[amp-kl-polish\]\s+resumed checkpoint\s+'.*?':\s+best_step=(?P<best_step>-?\d+)\s+last_step=(?P<last_step>\d+)"
)

DEEP_PASS_A_RE = re.compile(
    r"\[amp-kl-polish\]\s+Pass A done:.*?cached top-(?P<topk>\d+)\s+teacher logits for\s+"
    r"(?P<train_seqs>\d+)\s+train\s+\((?P<train_deep>\d+)\s+deep\)\s+\+\s+"
    r"(?P<val_seqs>\d+)\s+val\s+\((?P<val_deep>\d+)\s+deep\)\s+seqs\s+"
    r"\(max_ctx=(?P<max_ctx>\d+)"
)


def _parse_kv_pairs(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _mean(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def _new_run(run_index: int, pass_a_meta: dict[str, Any], label: str) -> dict[str, Any]:
    return {
        "run_index": run_index,
        "label": label,
        "meta": dict(pass_a_meta),
        "rows": [],
        "elapsed_s": None,
        "elapsed_source": None,
        "resumed_from_step": None,
        "best_step_on_resume": None,
        "unparsed_profile_lines": [],
    }


def _finalize_run(run: dict[str, Any], tolerance_ms: float) -> dict[str, Any]:
    meta = run["meta"]
    rows = run["rows"]
    elapsed_s = run["elapsed_s"]
    resumed_from = run["resumed_from_step"]
    steps = meta.get("steps")
    n_per_step = meta.get("sps")

    if resumed_from is not None and resumed_from > 0:
        # Elapsed covers only the resumed tail, while early rows may be zero-grad discovery passes.
        s_per_step = None
        effective_steps = (steps - resumed_from) if (isinstance(steps, int) and steps > resumed_from) else None
    elif elapsed_s is not None and isinstance(steps, int) and steps > 0:
        s_per_step = elapsed_s / steps
        effective_steps = steps
    else:
        s_per_step = None
        effective_steps = steps if isinstance(steps, int) else None

    all_totals_s = [r["total_ms"] / 1000.0 for r in rows]
    steady_rows = [r for r in rows if r["seq"] >= 2]
    steady_totals_s = [r["total_ms"] / 1000.0 for r in steady_rows]

    mean_all_s = _mean(all_totals_s)
    mean_steady_s = _mean(steady_totals_s)

    summary: dict[str, Any] = {
        "n_rows": len(rows),
        "n_steady_rows": len(steady_rows),
        "unparsed_profile_lines": run["unparsed_profile_lines"],
        "elapsed_s": elapsed_s,
        "elapsed_source": run["elapsed_source"],
        "resumed_from_step": resumed_from,
        "effective_steps": effective_steps,
        "s_per_step": s_per_step,
        "n_per_step": n_per_step if isinstance(n_per_step, int) else None,
        "mean_seq_s_all": mean_all_s,
        "mean_seq_s_steady": mean_steady_s,
        "max_n_bound_all": (s_per_step / mean_all_s) if (s_per_step and mean_all_s) else None,
        "max_n_bound_steady": (s_per_step / mean_steady_s) if (s_per_step and mean_steady_s) else None,
        "tape_share_pct_all": (
            100.0 * (n_per_step * mean_all_s) / s_per_step
            if (isinstance(n_per_step, int) and mean_all_s and s_per_step)
            else None
        ),
        "tape_share_pct_steady": (
            100.0 * (n_per_step * mean_steady_s) / s_per_step
            if (isinstance(n_per_step, int) and mean_steady_s and s_per_step)
            else None
        ),
        "mean_cb_d2h_ms_per_node_all": _mean(
            [r["cb_d2h_ms_per_node"] for r in rows if r["cb_d2h_ms_per_node"] is not None]
        ),
        "mean_cb_d2h_ms_per_node_steady": _mean(
            [r["cb_d2h_ms_per_node"] for r in steady_rows if r["cb_d2h_ms_per_node"] is not None]
        ),
        "max_abs_diff_ms": max((r["abs_diff_ms"] for r in rows), default=0.0),
        "rows_over_tol": sum(1 for r in rows if not r["within_tol"]),
        "rows_over_limit": sum(1 for r in rows if not r["within_effective_limit"]),
    }

    if rows:
        denom = sum(r["total_ms"] for r in rows)
        if denom > 0:
            summary["component_share_pct_all"] = {
                "fwd_net": 100.0 * sum(r["fwd_net_ms"] for r in rows) / denom,
                "cb_d2h": 100.0 * sum(r["cb_d2h_ms"] for r in rows) / denom,
                "logit_lm": 100.0 * sum(r["logit_lm_ms"] for r in rows) / denom,
                "mm_deq": 100.0 * sum(r["mm_deq_ms"] for r in rows) / denom,
                "mm_gemm": 100.0 * sum(r["mm_gemm_ms"] for r in rows) / denom,
                "hooks": 100.0 * sum(r["hooks_ms"] for r in rows) / denom,
                "flash": 100.0 * sum(r["flash_ms"] for r in rows) / denom,
                "elem": 100.0 * sum(r["elem_ms"] for r in rows) / denom,
            }

    return {
        "run_index": run["run_index"],
        "label": run["label"],
        "meta": meta,
        "summary": summary,
        "rows": rows,
    }


def _parse_tape_line(line: str, lineno: int, tolerance_ms: float) -> dict[str, Any] | None:
    m = TAPE_BASE_RE.search(line)
    if not m:
        return None

    row: dict[str, Any] = {
        "line": lineno,
        "seq": int(m.group("seq")),
        "T": int(m.group("T")),
        "pre": int(m.group("pre")),
        "draws": int(m.group("draws")),
        "cap_taken": int(m.group("cap_taken")),
        "cap_total": int(m.group("cap_total")),
        "bridged": int(m.group("bridged")),
        "total_ms": float(m.group("total_ms")),
        "fwd_ms": float(m.group("fwd_ms")),
        "cb_d2h_ms": float(m.group("cb_d2h_ms")),
        "logit_lm_ms": float(m.group("logit_lm_ms")),
        "logit_gpu": int(m.group("logit_gpu")),
        "mm_deq_ms": float(m.group("mm_deq_ms")),
        "mm_gemm_ms": float(m.group("mm_gemm_ms")),
        "wcache": int(m.group("wcache")),
        "direct": int(m.group("direct")),
        "hooks_ms": float(m.group("hooks_ms")),
        "flash_ms": float(m.group("flash_ms")),
        "flash_gpu": int(m.group("flash_gpu")),
        "elem_ms": float(m.group("elem_ms")),
    }

    tm = TAPE_GPU_TAIL_RE.search(line[m.end():])
    if tm:
        row["gpu_tape"] = int(tm.group("gpu_tape"))
        row["act_gpu"] = int(tm.group("act_gpu"))
        row["act_host"] = int(tm.group("act_host"))
        row["act_mib"] = float(tm.group("act_mib"))
        row["bwd_gpu"] = int(tm.group("bwd_gpu"))
        row["bwd_cpu"] = int(tm.group("bwd_cpu"))
        row["d2h"] = int(tm.group("d2h"))
        row["h2d"] = int(tm.group("h2d"))

    sum_ms = (
        row["fwd_ms"]
        + row["logit_lm_ms"]
        + row["mm_deq_ms"]
        + row["mm_gemm_ms"]
        + row["hooks_ms"]
        + row["flash_ms"]
        + row["elem_ms"]
    )
    diff_ms = sum_ms - row["total_ms"]
    # All 8 terms are rounded with %.0f independently; elem is derived from total - 6 terms.
    round_bound_ms = 3.5 if row["mm_deq_ms"] == 0.0 else 4.0
    effective_limit_ms = max(tolerance_ms, round_bound_ms)

    row["sum_ms"] = sum_ms
    row["diff_ms"] = diff_ms
    row["abs_diff_ms"] = abs(diff_ms)
    row["within_tol"] = abs(diff_ms) <= tolerance_ms
    row["within_effective_limit"] = abs(diff_ms) <= effective_limit_ms
    row["round_bound_ms"] = round_bound_ms

    row["fwd_net_ms"] = row["fwd_ms"] - row["cb_d2h_ms"]
    row["cap_frac"] = (row["cap_taken"] / row["cap_total"]) if row["cap_total"] > 0 else None
    if row["cap_taken"] > 0:
        row["cb_d2h_ms_per_node"] = row["cb_d2h_ms"] / row["cap_taken"]
        row["elem_ms_per_node"] = row["elem_ms"] / row["cap_taken"]
        row["total_ms_per_node"] = row["total_ms"] / row["cap_taken"]
    else:
        row["cb_d2h_ms_per_node"] = None
        row["elem_ms_per_node"] = None
        row["total_ms_per_node"] = None

    return row


def parse_log(path: Path, tolerance_ms: float, include_pre_passb: bool) -> dict[str, Any]:
    pending_pass_a: dict[str, Any] = {}
    runs: list[dict[str, Any]] = []
    current_run: dict[str, Any] | None = None
    pre_passb_skipped = 0
    pre_passb_run: dict[str, Any] | None = None

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, start=1):
            if "[amp-kl-polish] Pass A done:" in line:
                m = DEEP_PASS_A_RE.search(line)
                if m:
                    pending_pass_a = {
                        "teacher_topk": int(m.group("topk")),
                        "train_seqs_pass_a": int(m.group("train_seqs")),
                        "train_deep": int(m.group("train_deep")),
                        "val_seqs_pass_a": int(m.group("val_seqs")),
                        "val_deep": int(m.group("val_deep")),
                        "max_ctx": int(m.group("max_ctx")),
                    }
                continue

            if "[amp-kl-polish] Pass B:" in line:
                if current_run is not None:
                    runs.append(current_run)
                current_run = _new_run(len(runs) + 1, pending_pass_a, "polish")
                pending_pass_a = {}
                m = PASS_B_RE.search(line) or PASS_B_FALLBACK_RE.search(line)
                if m:
                    kv = _parse_kv_pairs(m.group("kv"))
                    for int_key in ("steps", "sps", "train_seqs", "val_seqs", "warmup", "ngl", "splits"):
                        if int_key in kv:
                            try:
                                current_run["meta"][int_key] = int(kv[int_key])
                            except ValueError:
                                current_run["meta"][int_key] = kv[int_key]
                    for str_key in ("loss", "gdn_grad", "strict_tape", "lr_norms", "lr_scales"):
                        if str_key in kv:
                            current_run["meta"][str_key] = kv[str_key]
                continue

            if "[amp-kl-polish] resumed checkpoint" in line and current_run is not None:
                m = RESUMED_RE.search(line)
                if m:
                    current_run["best_step_on_resume"] = int(m.group("best_step"))
                    current_run["resumed_from_step"] = int(m.group("last_step"))
                continue

            if "[amp-kl-polish] APPLIED atomically in" in line and current_run is not None:
                m = APPLIED_RE.search(line)
                if m:
                    current_run["elapsed_s"] = float(m.group("elapsed_s"))
                    current_run["elapsed_source"] = "applied"
                continue

            if "[amp-kl-polish] Validation" in line and "did not improve in" in line and current_run is not None:
                m = NO_IMPROVE_RE.search(line)
                if m and current_run["elapsed_s"] is None:
                    current_run["elapsed_s"] = float(m.group("elapsed_s"))
                    current_run["elapsed_source"] = "no_improve"
                continue

            if "[llama-kl-polish]" in line and "elapsed=" in line and current_run is not None:
                m = SUMMARY_ELAPSED_RE.search(line)
                if m and current_run["elapsed_s"] is None:
                    current_run["elapsed_s"] = float(m.group("elapsed_s"))
                    current_run["elapsed_source"] = "summary"
                continue

            if "[amp-tape-profile]" in line:
                row = _parse_tape_line(line, lineno, tolerance_ms)
                if current_run is None:
                    if not include_pre_passb:
                        pre_passb_skipped += 1
                        continue
                    if pre_passb_run is None:
                        pre_passb_run = _new_run(0, {}, "pre-pass-b")
                    target = pre_passb_run
                else:
                    target = current_run

                if row is None:
                    target["unparsed_profile_lines"].append(lineno)
                else:
                    target["rows"].append(row)

    if current_run is not None:
        runs.append(current_run)

    final_runs = []
    if pre_passb_run is not None:
        final_runs.append(_finalize_run(pre_passb_run, tolerance_ms))
    for r in runs:
        final_runs.append(_finalize_run(r, tolerance_ms))

    return {
        "path": str(path),
        "tolerance_ms": tolerance_ms,
        "pre_passb_rows_skipped": pre_passb_skipped,
        "runs": final_runs,
    }


def _fmt(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    return f"{val:{spec}}{suffix}"


def print_run(path: str, run: dict[str, Any], tolerance_ms: float, pre_skipped: int, show_header: bool) -> None:
    meta = run["meta"]
    s = run["summary"]
    if show_header:
        print(f"=== {path} ===")
    if pre_skipped > 0:
        print(f"Note: skipped {pre_skipped} pre-Pass-B [amp-tape-profile] line(s) (e.g., YAQA collection).")
    if run["label"] != "polish" or run["run_index"] > 1:
        print(f"--- Run #{run['run_index']} ({run['label']}) ---")

    print(
        f"Run: steps={meta.get('steps', 'n/a')} "
        f"N(sps)={s['n_per_step'] if s['n_per_step'] is not None else 'n/a'} "
        f"train={meta.get('train_seqs', 'n/a')} (deep={meta.get('train_deep', 'n/a')}) "
        f"val={meta.get('val_seqs', 'n/a')} (deep={meta.get('val_deep', 'n/a')}) "
        f"max_ctx={meta.get('max_ctx', 'n/a')} "
        f"loss={meta.get('loss', 'n/a')}"
    )
    if s["resumed_from_step"] is not None and s["resumed_from_step"] > 0:
        print(
            f"WARNING: resumed from last_step={s['resumed_from_step']} "
            f"(effective_steps={s['effective_steps']}); "
            "s/step and tape share withheld because elapsed covers only the resumed tail."
        )

    print(
        f"Timing: elapsed={_fmt(s['elapsed_s'], '.1f', 's')} "
        f"s/step={_fmt(s['s_per_step'], '.1f', 's')} (upper bound, incl. load/val/search) | "
        f"mean_seq(all)={_fmt(s['mean_seq_s_all'], '.2f', 's')} "
        f"mean_seq(seq>=2)={_fmt(s['mean_seq_s_steady'], '.2f', 's')}"
    )
    print(
        f"Reverse-tape share (est.): all={_fmt(s['tape_share_pct_all'], '.1f', '%')} "
        f"steady(seq>=2)={_fmt(s['tape_share_pct_steady'], '.1f', '%')} | "
        f"max_N_bound: all={_fmt(s['max_n_bound_all'], '.2f')} "
        f"steady={_fmt(s['max_n_bound_steady'], '.2f')} | "
        f"cb_d2h/node: all={_fmt(s['mean_cb_d2h_ms_per_node_all'], '.3f', 'ms')} "
        f"steady={_fmt(s['mean_cb_d2h_ms_per_node_steady'], '.3f', 'ms')}"
    )
    if s["tape_share_pct_all"] is not None:
        print(
            "Caveat: tape share is an early-sequence estimate (only seq 1-4,9 are logged; "
            "deep-seq mix and load/val overhead differ from the training mean)."
        )
    if "component_share_pct_all" in s:
        cs = s["component_share_pct_all"]
        print(
            "Seq breakdown (all rows): "
            f"fwd_net={cs['fwd_net']:.1f}% cb_d2h={cs['cb_d2h']:.1f}% "
            f"logit+lm={cs['logit_lm']:.1f}% mm_deq={cs['mm_deq']:.1f}% "
            f"mm_gemm={cs['mm_gemm']:.1f}% hooks={cs['hooks']:.1f}% "
            f"flash={cs['flash']:.1f}% elem={cs['elem']:.1f}%"
        )

    if s["unparsed_profile_lines"]:
        print(f"WARNING: {len(s['unparsed_profile_lines'])} unparsed [amp-tape-profile] line(s): {s['unparsed_profile_lines']}")

    if not run["rows"]:
        print("No [amp-tape-profile] rows found for this run.")
        return

    print(
        f"{'seq':>3} {'T':>4} {'pre':>5} {'cap':>11} {'total':>8} {'sum':>8} {'diff':>6} "
        f"{'cb_d2h':>8} {'d2h/n':>7} {'elem':>8} {'elem/n':>7} {'status':>10}"
    )
    for r in run["rows"]:
        cap_str = f"{r['cap_taken']}/{r['cap_total']}"
        if r["within_tol"]:
            status = "OK"
        elif r["within_effective_limit"]:
            status = "ROUND_ERR"
        else:
            status = "MISMATCH"
        print(
            f"{r['seq']:>3} {r['T']:>4} {r['pre']:>5} {cap_str:>11} "
            f"{r['total_ms']:>8.0f} {r['sum_ms']:>8.0f} {r['diff_ms']:>+6.1f} "
            f"{r['cb_d2h_ms']:>8.0f} {_fmt(r['cb_d2h_ms_per_node'], '.3f'):>7} "
            f"{r['elem_ms']:>8.0f} {_fmt(r['elem_ms_per_node'], '.3f'):>7} {status:>10}"
        )
        if "gpu_tape" in r:
            print(
                f"      gpu_tape={r['gpu_tape']} act={r['act_gpu']}/{r['act_host']} "
                f"({r['act_mib']:.0f}MiB) bwd={r['bwd_gpu']}/{r['bwd_cpu']} "
                f"d2h={r['d2h']} h2d={r['h2d']}"
            )

    print(
        f"Reconcile (tol={tolerance_ms:.1f}ms, round_bound<=3.5/4.0ms): rows={s['n_rows']} "
        f"max|diff|={s['max_abs_diff_ms']:.1f}ms "
        f"over_tol={s['rows_over_tol']} over_limit={s['rows_over_limit']}"
    )
    if s["rows_over_tol"] > 0 and s["rows_over_limit"] == 0:
        print(
            "Note: diff(s) are inside the %.0f print-rounding bound "
            "(<=3.5ms when mm_deq=0, <=4.0ms when mm_deq>0)."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Parse [amp-tape-profile] polish logs.")
    ap.add_argument("logs", nargs="+", type=Path, help="Log file(s) to parse")
    ap.add_argument(
        "--tolerance-ms",
        type=float,
        default=1.0,
        help="Reference |sum - total| tolerance in ms (default: 1.0)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any row exceeds --tolerance-ms (even inside %%.0f print rounding)",
    )
    ap.add_argument(
        "--include-pre-passb",
        action="store_true",
        help="Also report [amp-tape-profile] rows printed before Pass B (e.g., YAQA collection)",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of text tables")
    args = ap.parse_args()

    results = []
    rc = 0
    for p in args.logs:
        if not p.is_file():
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            return 2
        res = parse_log(p, args.tolerance_ms, args.include_pre_passb)
        results.append(res)
        if not res["runs"]:
            rc = 1
            continue
        total_rows = 0
        for run in res["runs"]:
            s = run["summary"]
            total_rows += s["n_rows"]
            if s["unparsed_profile_lines"] or s["rows_over_limit"] > 0:
                rc = 1
            elif args.strict and s["rows_over_tol"] > 0:
                rc = 1
        if total_rows == 0:
            rc = 1

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    else:
        for i, res in enumerate(results):
            if i > 0:
                print()
            if not res["runs"]:
                print(f"=== {res['path']} ===")
                if res["pre_passb_rows_skipped"] > 0:
                    print(
                        f"No Pass B polish run found ({res['pre_passb_rows_skipped']} "
                        "pre-Pass-B row(s) skipped; pass --include-pre-passb to inspect)."
                    )
                else:
                    print("No Pass B polish run or [amp-tape-profile] rows found.")
                continue
            for j, run in enumerate(res["runs"]):
                print_run(
                    res["path"],
                    run,
                    res["tolerance_ms"],
                    res["pre_passb_rows_skipped"] if j == 0 else 0,
                    show_header=(j == 0),
                )

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
