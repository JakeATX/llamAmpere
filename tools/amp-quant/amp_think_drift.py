#!/usr/bin/env python3
"""Thinking-length drift diagnostic (AMPENC-THINK-DRIFT).

Compares reasoning token length per turn and skipped-thinking rate between an
unquantized parent baseline and a quantized candidate on reasoning/agentic models.

Modes:
  1. Audit pre-recorded JSONL logs:
       amp_think_drift.py audit --baseline base.jsonl --candidate cand.jsonl [--json-out report.json]
  2. Query OpenAI-compatible /v1/chat/completions endpoints directly (enforcing
     chat_template_kwargs.preserve_thinking = true on every request):
       amp_think_drift.py run --prompts prompts.jsonl \
           --baseline-url http://127.0.0.1:8080 --candidate-url http://127.0.0.1:8081 \
           [--json-out report.json]

Target: mean reasoning tokens ratio ~1.00x (flagging >10% overthinking or >10% shortening).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
OPEN_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)
WORD_PIECE_RE = re.compile(r"\S+")

DEFAULT_DRIFT_PCT = 10.0


def extract_reasoning_text(
    reasoning_content: Optional[str],
    content: Optional[str],
) -> Tuple[str, str]:
    """Return (reasoning_text, source) where source is 'field', 'think_tag', 'open_think_tag', or 'none'."""
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        return reasoning_content, "field"
    if isinstance(content, str) and content:
        matches = THINK_TAG_RE.findall(content)
        if matches:
            joined = "\n".join(m for m in matches if m.strip())
            if joined.strip():
                return joined, "think_tag"
        open_m = OPEN_THINK_RE.search(content)
        if open_m and open_m.group(1).strip():
            return open_m.group(1), "open_think_tag"
    return "", "none"


def estimate_tokens(text: str) -> int:
    """Dependency-free conservative token estimate for reasoning text when server counts are absent."""
    if not text or not text.strip():
        return 0
    # Approximate subword count from whitespace chunks and punctuation/char density.
    words = len(WORD_PIECE_RE.findall(text))
    by_chars = max(1, int(round(len(text) / 4.0)))
    return max(words, by_chars)


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _mean(vals: Sequence[float]) -> float:
    return (sum(vals) / float(len(vals))) if vals else 0.0


def parse_turn_record(obj: Dict[str, Any], path_label: str, line_no: int, require_preserve_thinking: bool) -> Dict[str, Any]:
    """Normalize one JSONL turn record from either audit logs or captured API responses."""
    if not isinstance(obj, dict):
        raise ValueError(f"{path_label}:{line_no}: expected JSON object")

    turn_id = obj.get("id", obj.get("turn_id", f"line-{line_no}"))
    turn_id_str = str(turn_id)

    # Check preserve_thinking enforcement if metadata is present (or explicitly required).
    pt_val: Optional[bool] = None
    if "preserve_thinking" in obj:
        pt_val = obj["preserve_thinking"]
    elif isinstance(obj.get("chat_template_kwargs"), dict) and "preserve_thinking" in obj["chat_template_kwargs"]:
        pt_val = obj["chat_template_kwargs"]["preserve_thinking"]

    if require_preserve_thinking and pt_val is not True:
        raise ValueError(
            f"{path_label}:{line_no} (id={turn_id_str}): preserve_thinking=true is required "
            f"(got {pt_val!r})"
        )
    if pt_val is False:
        raise ValueError(
            f"{path_label}:{line_no} (id={turn_id_str}): preserve_thinking=false violates diagnostic contract"
        )

    reasoning_field = obj.get("reasoning_content")
    content_field = obj.get("content")
    finish_reason = str(obj.get("finish_reason", "unknown"))
    explicit_r_toks = obj.get("reasoning_tokens")

    if "choices" in obj and isinstance(obj["choices"], list) and obj["choices"]:
        c0 = obj["choices"][0]
        msg = c0.get("message", {}) if isinstance(c0, dict) else {}
        if reasoning_field is None:
            reasoning_field = msg.get("reasoning_content")
        if content_field is None:
            content_field = msg.get("content")
        if finish_reason == "unknown" and isinstance(c0, dict) and c0.get("finish_reason") is not None:
            finish_reason = str(c0["finish_reason"])

    if explicit_r_toks is None and isinstance(obj.get("usage"), dict):
        details = obj["usage"].get("completion_tokens_details")
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            explicit_r_toks = details["reasoning_tokens"]

    r_text, r_source = extract_reasoning_text(reasoning_field, content_field)
    count_kind = "reported"
    if explicit_r_toks is not None:
        r_toks = int(explicit_r_toks)
        if r_toks < 0:
            raise ValueError(f"{path_label}:{line_no} (id={turn_id_str}): negative reasoning_tokens={r_toks}")
    else:
        r_toks = estimate_tokens(r_text)
        count_kind = "estimated"

    skipped = (r_toks == 0)
    return {
        "id": turn_id_str,
        "reasoning_tokens": r_toks,
        "count_kind": count_kind,
        "reasoning_source": r_source,
        "skipped_thinking": skipped,
        "finish_reason": finish_reason,
        "preserve_thinking": True if pt_val is True else None,
    }


def load_jsonl_records(path: Path, require_preserve_thinking: bool) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            records.append(parse_turn_record(obj, str(path), line_no, require_preserve_thinking))
    if not records:
        raise ValueError(f"{path}: no records found")
    return records


def _paired_ratio_bootstrap_ci(
    base_vals: Sequence[float],
    cand_vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Tuple[float, float]]:
    n = len(base_vals)
    if n < 2 or sum(base_vals) <= 0.0:
        return None
    rng = random.Random(seed)
    ratios: List[float] = []
    for _ in range(n_boot):
        sb = 0.0
        sc = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sb += base_vals[idx]
            sc += cand_vals[idx]
        if sb > 0.0:
            ratios.append(sc / sb)
    if not ratios:
        return None
    ratios.sort()
    return (_percentile(ratios, 2.5), _percentile(ratios, 97.5))


def compare_records(
    base_records: Sequence[Dict[str, Any]],
    cand_records: Sequence[Dict[str, Any]],
    drift_threshold_pct: float = DEFAULT_DRIFT_PCT,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare aligned baseline vs candidate reasoning records and emit drift diagnostics."""
    base_by_id: Dict[str, Dict[str, Any]] = {}
    for rec in base_records:
        if rec["id"] in base_by_id:
            raise ValueError(f"duplicate turn id in baseline: {rec['id']}")
        base_by_id[rec["id"]] = rec
    cand_by_id: Dict[str, Dict[str, Any]] = {}
    for rec in cand_records:
        if rec["id"] in cand_by_id:
            raise ValueError(f"duplicate turn id in candidate: {rec['id']}")
        cand_by_id[rec["id"]] = rec

    base_ids = [r["id"] for r in base_records]
    if set(base_ids) != set(cand_by_id.keys()):
        missing = sorted(set(base_ids) - set(cand_by_id.keys()))
        extra = sorted(set(cand_by_id.keys()) - set(base_ids))
        raise ValueError(f"turn ID mismatch between baseline and candidate (missing={missing[:5]}, extra={extra[:5]})")

    b_vals: List[float] = []
    c_vals: List[float] = []
    b_skip = 0
    c_skip = 0
    b_trunc = 0
    c_trunc = 0
    per_turn: List[Dict[str, Any]] = []
    n_estimated = 0
    n_pt_verified = 0

    for tid in base_ids:
        br = base_by_id[tid]
        cr = cand_by_id[tid]
        bv = float(br["reasoning_tokens"])
        cv = float(cr["reasoning_tokens"])
        b_vals.append(bv)
        c_vals.append(cv)
        if br["skipped_thinking"]:
            b_skip += 1
        if cr["skipped_thinking"]:
            c_skip += 1
        if br["finish_reason"] == "length":
            b_trunc += 1
        if cr["finish_reason"] == "length":
            c_trunc += 1
        if br["count_kind"] == "estimated" or cr["count_kind"] == "estimated":
            n_estimated += 1
        if br["preserve_thinking"] is True and cr["preserve_thinking"] is True:
            n_pt_verified += 1
        per_turn.append({
            "id": tid,
            "baseline_tokens": int(br["reasoning_tokens"]),
            "candidate_tokens": int(cr["reasoning_tokens"]),
            "ratio": (cv / bv) if bv > 0.0 else None,
            "baseline_skipped": bool(br["skipped_thinking"]),
            "candidate_skipped": bool(cr["skipped_thinking"]),
            "baseline_finish": br["finish_reason"],
            "candidate_finish": cr["finish_reason"],
        })

    n = len(base_ids)
    b_mean = _mean(b_vals)
    c_mean = _mean(c_vals)
    ratio = (c_mean / b_mean) if b_mean > 0.0 else None
    drift_pct = ((ratio - 1.0) * 100.0) if ratio is not None else None

    b_sorted = sorted(b_vals)
    c_sorted = sorted(c_vals)
    b_skip_rate = b_skip / float(n)
    c_skip_rate = c_skip / float(n)
    skip_delta_pp = (c_skip_rate - b_skip_rate) * 100.0

    flags: List[str] = []
    status = "PASS"
    if ratio is None:
        status = "NO_BASELINE_THINKING"
        flags.append("baseline produced zero reasoning tokens")
    else:
        if drift_pct > drift_threshold_pct:
            status = "FLAG_OVERTHINKING"
            flags.append(f"overthinking: mean reasoning length {ratio:.3f}x (+{drift_pct:.1f}% > +{drift_threshold_pct:.1f}%)")
        elif drift_pct < -drift_threshold_pct:
            status = "FLAG_SHORTENING"
            flags.append(f"abnormal shortening: mean reasoning length {ratio:.3f}x ({drift_pct:.1f}% < -{drift_threshold_pct:.1f}%)")

    if c_skip_rate > b_skip_rate + 0.05:
        flags.append(f"skipped-thinking jump: {b_skip_rate * 100.0:.1f}% -> {c_skip_rate * 100.0:.1f}% ({skip_delta_pp:+.1f} pp)")
        if status == "PASS":
            status = "FLAG_SKIPPED_THINKING"

    if c_trunc > b_trunc:
        flags.append(f"truncation increase: {b_trunc} -> {c_trunc} turns hit finish_reason=length")

    ci = _paired_ratio_bootstrap_ci(b_vals, c_vals, n_boot=n_boot, seed=seed)
    return {
        "n_turns": n,
        "status": status,
        "flags": flags,
        "drift_threshold_pct": drift_threshold_pct,
        "preserve_thinking_enforced_turns": n_pt_verified,
        "estimated_count_turns": n_estimated,
        "baseline": {
            "mean_tokens": b_mean,
            "median_tokens": _percentile(b_sorted, 50.0),
            "p90_tokens": _percentile(b_sorted, 90.0),
            "skipped_count": b_skip,
            "skipped_rate": b_skip_rate,
            "truncated_count": b_trunc,
        },
        "candidate": {
            "mean_tokens": c_mean,
            "median_tokens": _percentile(c_sorted, 50.0),
            "p90_tokens": _percentile(c_sorted, 90.0),
            "skipped_count": c_skip,
            "skipped_rate": c_skip_rate,
            "truncated_count": c_trunc,
        },
        "ratio": ratio,
        "drift_pct": drift_pct,
        "ratio_ci95": list(ci) if ci is not None else None,
        "skipped_rate_delta_pp": skip_delta_pp,
        "per_turn": per_turn,
    }


def build_chat_payload(
    messages: List[Dict[str, Any]],
    model: str,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    max_tokens: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Build OpenAI-compatible chat request payload with preserve_thinking=true enforced."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "min_p": min_p,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "preserve_thinking": True,
        },
    }
    if seed is not None:
        payload["seed"] = seed
    return payload


def _post_chat_completion(base_url: str, payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail[:400]}") from exc


def load_prompts_jsonl(path: Path) -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            tid = str(obj.get("id", f"prompt-{line_no}"))
            if "messages" in obj and isinstance(obj["messages"], list):
                msgs = obj["messages"]
            elif "prompt" in obj:
                msgs = [{"role": "user", "content": str(obj["prompt"])}]
            else:
                raise ValueError(f"{path}:{line_no}: expected 'messages' or 'prompt'")
            prompts.append({"id": tid, "messages": msgs, "seed": obj.get("seed")})
    if not prompts:
        raise ValueError(f"{path}: no prompts found")
    return prompts


def format_report_text(report: Dict[str, Any]) -> str:
    b = report["baseline"]
    c = report["candidate"]
    lines = [
        f"Thinking-Length Drift Diagnostic: {report['status']}",
        f"  Turns analyzed:            {report['n_turns']} (preserve_thinking=true verified on {report['preserve_thinking_enforced_turns']})",
        f"  Baseline reasoning tokens: mean={b['mean_tokens']:.1f}, median={b['median_tokens']:.1f}, p90={b['p90_tokens']:.1f}",
        f"  Candidate reasoning tokens: mean={c['mean_tokens']:.1f}, median={c['median_tokens']:.1f}, p90={c['p90_tokens']:.1f}",
    ]
    if report["ratio"] is not None:
        ci_txt = ""
        if report["ratio_ci95"] is not None:
            ci_txt = f" (95% CI {report['ratio_ci95'][0]:.3f}x..{report['ratio_ci95'][1]:.3f}x)"
        lines.append(f"  Mean length ratio:         {report['ratio']:.3f}x ({report['drift_pct']:+.1f}%){ci_txt}  [target ~1.00x, threshold +/-{report['drift_threshold_pct']:.1f}%]")
    lines.append(
        f"  Skipped-thinking rate:     {b['skipped_rate'] * 100.0:.1f}% ({b['skipped_count']}/{report['n_turns']}) -> "
        f"{c['skipped_rate'] * 100.0:.1f}% ({c['skipped_count']}/{report['n_turns']}) ({report['skipped_rate_delta_pp']:+.1f} pp)"
    )
    if b["truncated_count"] or c["truncated_count"]:
        lines.append(f"  Hit max tokens (length):   {b['truncated_count']} -> {c['truncated_count']}")
    if report["estimated_count_turns"] > 0:
        lines.append(f"  Note: {report['estimated_count_turns']}/{report['n_turns']} turns used text-based token estimate (server did not report reasoning_tokens).")
    for fl in report["flags"]:
        lines.append(f"  FLAG: {fl}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Thinking-length drift & skipped-thinking diagnostic.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Compare pre-recorded baseline and candidate JSONL turn logs.")
    p_aud.add_argument("--baseline", type=Path, required=True, help="Baseline JSONL path")
    p_aud.add_argument("--candidate", type=Path, required=True, help="Candidate JSONL path")
    p_aud.add_argument("--drift-pct", type=float, default=DEFAULT_DRIFT_PCT, help="Drift alert threshold in percent (default: 10.0)")
    p_aud.add_argument("--require-preserve-thinking", action="store_true", help="Fail if any record omits preserve_thinking=true")
    p_aud.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    p_aud.add_argument("--fail-on-flag", action="store_true", help="Exit 1 when status != PASS")

    p_run = sub.add_parser("run", help="Query baseline and candidate chat servers with preserve_thinking=true enforced.")
    p_run.add_argument("--prompts", type=Path, required=True, help="Prompts JSONL path")
    p_run.add_argument("--baseline-url", required=True, help="Baseline server base URL")
    p_run.add_argument("--candidate-url", required=True, help="Candidate server base URL")
    p_run.add_argument("--model", default="default", help="Model field for request payload")
    p_run.add_argument("--temperature", type=float, default=1.0)
    p_run.add_argument("--top-k", type=int, default=20)
    p_run.add_argument("--top-p", type=float, default=0.95)
    p_run.add_argument("--min-p", type=float, default=0.0)
    p_run.add_argument("--max-tokens", type=int, default=4096)
    p_run.add_argument("--timeout", type=float, default=300.0)
    p_run.add_argument("--drift-pct", type=float, default=DEFAULT_DRIFT_PCT)
    p_run.add_argument("--save-base-jsonl", type=Path, default=None)
    p_run.add_argument("--save-cand-jsonl", type=Path, default=None)
    p_run.add_argument("--json-out", type=Path, default=None)
    p_run.add_argument("--fail-on-flag", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        base_recs = load_jsonl_records(args.baseline, args.require_preserve_thinking)
        cand_recs = load_jsonl_records(args.candidate, args.require_preserve_thinking)
    else:
        prompts = load_prompts_jsonl(args.prompts)
        base_recs = []
        cand_recs = []
        base_raw_lines: List[str] = []
        cand_raw_lines: List[str] = []
        for idx, pr in enumerate(prompts, start=1):
            payload = build_chat_payload(
                pr["messages"], args.model, args.temperature, args.top_k, args.top_p, args.min_p,
                args.max_tokens, seed=pr.get("seed"),
            )
            br = _post_chat_completion(args.baseline_url, payload, args.timeout)
            cr = _post_chat_completion(args.candidate_url, payload, args.timeout)
            b_wrap = dict(br, id=pr["id"], preserve_thinking=True)
            c_wrap = dict(cr, id=pr["id"], preserve_thinking=True)
            base_raw_lines.append(json.dumps(b_wrap))
            cand_raw_lines.append(json.dumps(c_wrap))
            base_recs.append(parse_turn_record(b_wrap, "baseline-http", idx, require_preserve_thinking=True))
            cand_recs.append(parse_turn_record(c_wrap, "candidate-http", idx, require_preserve_thinking=True))
        if args.save_base_jsonl:
            args.save_base_jsonl.write_text("\n".join(base_raw_lines) + "\n", encoding="utf-8")
        if args.save_cand_jsonl:
            args.save_cand_jsonl.write_text("\n".join(cand_raw_lines) + "\n", encoding="utf-8")

    report = compare_records(base_recs, cand_recs, drift_threshold_pct=args.drift_pct)
    print(format_report_text(report))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.fail_on_flag and report["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
