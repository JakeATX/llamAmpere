#!/usr/bin/env python3
"""Build curated local Phase 2.0 train + held-out val shards from audited corpus_v2 JSONLs.

Selects:
  - 480 train + 12 val trajectories from opus/codex/agy_long_agentic.jsonl
    (prioritizing the richest 32K-128K multi-turn trajectories with strong Q1->Q4 reasoning)
  - 204 train + 12 val clean-room examples from synthetic_long_horizon.jsonl
    (stratified across all 4 tasks and all 3 token buckets: 16K-32K, 32K-64K, 64K-128K)

Strictly disjoint train vs val by record ID and content SHA-256.
Zero writes to /mnt/data. Designed to be audited by corpus_v2/audit_corpus_v2.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def norm_bucket(raw: str) -> str:
    return raw.strip().upper().replace("_", "-").replace(" ", "")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["bucket"] = norm_bucket(rec["bucket"])
            rows.append(rec)
    return rows


def assistant_richness_score(rec: Dict[str, Any]) -> Tuple[int, float, int]:
    """Rank trajectories by bucket tier (32K-128K preferred), assistant content density, and turns."""
    bkt = rec["bucket"]
    tier = 2 if bkt in ("32K-64K", "64K-128K") else 1
    msgs = rec["messages"]
    total_chars = sum(len(m.get("content", "")) for m in msgs)
    asst_chars = sum(len(m.get("content", "")) for m in msgs if m.get("role") == "assistant")
    asst_turns = sum(1 for m in msgs if m.get("role") == "assistant")
    ratio = asst_chars / max(1, total_chars)
    # Prefer balanced rich reasoning (avoid pathological 99% user or 99% assistant outliers)
    balance_bonus = 1.0 if 0.04 <= ratio <= 0.65 else 0.3
    return (tier, balance_bonus * min(asst_chars, 60000), min(asst_turns, 120))


def stratified_pick(
    rows: List[Dict[str, Any]],
    n_train: int,
    n_val: int,
    bucket_weights: Dict[str, float],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_bkt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_bkt[r["bucket"]].append(r)
    for b in by_bkt:
        # Sort by richness with small deterministic jitter so we don't pick only clones
        by_bkt[b].sort(key=lambda r: (assistant_richness_score(r), rng.random()), reverse=True)

    # First reserve val items evenly across buckets (taken from top half for strong signal)
    val_picked: List[Dict[str, Any]] = []
    used_ids = set()
    bkts = ["16K-32K", "32K-64K", "64K-128K"]
    per_bkt_val = max(1, n_val // len(bkts))
    for b in bkts:
        pool = by_bkt.get(b, [])
        # Pick from deterministic stride across top half
        cand_pool = pool[: max(per_bkt_val * 4, len(pool) // 2)]
        rng.shuffle(cand_pool)
        for r in cand_pool:
            if len([x for x in val_picked if x["bucket"] == b]) >= per_bkt_val:
                break
            if r["id"] not in used_ids:
                val_picked.append(r)
                used_ids.add(r["id"])
    # Fill any remainder val
    all_rem = [r for b in bkts for r in by_bkt.get(b, []) if r["id"] not in used_ids]
    rng.shuffle(all_rem)
    while len(val_picked) < n_val and all_rem:
        r = all_rem.pop()
        val_picked.append(r)
        used_ids.add(r["id"])

    # Now pick train according to bucket_weights
    train_picked: List[Dict[str, Any]] = []
    targets = {b: int(round(n_train * bucket_weights.get(b, 0.0))) for b in bkts}
    for b in bkts:
        pool = [r for r in by_bkt.get(b, []) if r["id"] not in used_ids]
        take = pool[: targets[b]]
        for r in take:
            train_picked.append(r)
            used_ids.add(r["id"])
    # Top up from remaining richest rows if any bucket had fewer than target
    leftover = [r for b in ("32K-64K", "64K-128K", "16K-32K") for r in by_bkt.get(b, []) if r["id"] not in used_ids]
    leftover.sort(key=assistant_richness_score, reverse=True)
    for r in leftover:
        if len(train_picked) >= n_train:
            break
        train_picked.append(r)
        used_ids.add(r["id"])

    return train_picked, val_picked


def main() -> int:
    ap = argparse.ArgumentParser(description="Build curated Phase 2.0 local train + val JSONLs.")
    ap.add_argument("--corpus-dir", type=Path, default=Path("/home/jakek/agy-inkmod/corpus_v2"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/jakek/agy-inkmod/out/phase2_0/local_shards"))
    ap.add_argument("--n-opus", type=int, default=160)
    ap.add_argument("--n-codex", type=int, default=180)
    ap.add_argument("--n-agy", type=int, default=140)
    ap.add_argument("--n-val-per-transcript", type=int, default=4)
    ap.add_argument("--n-val-synthetic", type=int, default=12)
    ap.add_argument("--extra-synthetic", type=Path, default=Path("/home/jakek/agy-inkmod/corpus_v2/synthetic_oolong_agg_pairs.jsonl"))
    ap.add_argument("--n-val-extra-synthetic", type=int, default=12)
    ap.add_argument("--p21-synthetic", type=Path, default=None, help="Optional p21 verbatim-recall + dated-pairwise JSONL")
    ap.add_argument("--n-val-p21-synthetic", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Prioritize 32K-128K trajectories (80% in 32K-128K, 20% in 16K-32K)
    tr_weights = {"16K-32K": 0.20, "32K-64K": 0.45, "64K-128K": 0.35}

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    for fname, n_tr in (
        ("opus_long_agentic.jsonl", args.n_opus),
        ("codex_long_agentic.jsonl", args.n_codex),
        ("agy_long_agentic.jsonl", args.n_agy),
    ):
        rows = load_jsonl(args.corpus_dir / fname)
        tr, va = stratified_pick(rows, n_tr, args.n_val_per_transcript, tr_weights, rng)
        train_rows.extend(tr)
        val_rows.extend(va)

    # Synthetic long-horizon: stratify val across all 4 tasks x 3 buckets (12 val, 204 train)
    syn_rows = load_jsonl(args.corpus_dir / "synthetic_long_horizon.jsonl")
    by_tb: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in syn_rows:
        by_tb[(r["source"], r["bucket"])].append(r)
    syn_val_ids = set()
    for key in sorted(by_tb.keys()):
        grp = list(by_tb[key])
        rng.shuffle(grp)
        if len(syn_val_ids) < args.n_val_synthetic and grp:
            val_rows.append(grp[0])
            syn_val_ids.add(grp[0]["id"])
    for r in syn_rows:
        if r["id"] not in syn_val_ids:
            train_rows.append(r)

    # Extra OOLONG-style global aggregation + pairwise matching + 64K pointer-chain synthetic shard
    if args.extra_synthetic and args.extra_synthetic.is_file():
        extra_rows = load_jsonl(args.extra_synthetic)
        by_etb: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in extra_rows:
            by_etb[(r["source"], r["bucket"])].append(r)
        extra_val_ids = set()
        per_grp = max(1, args.n_val_extra_synthetic // max(1, len(by_etb)))
        for key in sorted(by_etb.keys()):
            grp = list(by_etb[key])
            rng.shuffle(grp)
            for item in grp[:per_grp]:
                if len(extra_val_ids) < args.n_val_extra_synthetic:
                    val_rows.append(item)
                    extra_val_ids.add(item["id"])
        for r in extra_rows:
            if r["id"] not in extra_val_ids:
                train_rows.append(r)

    # Optional p21 multi-turn verbatim recall + exact-date pairwise join synthetic shard
    if args.p21_synthetic and args.p21_synthetic.is_file():
        p21_rows = load_jsonl(args.p21_synthetic)
        by_p21: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in p21_rows:
            by_p21[(r["source"], r["bucket"])].append(r)
        p21_val_ids = set()
        per_grp = max(1, args.n_val_p21_synthetic // max(1, len(by_p21)))
        for key in sorted(by_p21.keys()):
            grp = list(by_p21[key])
            rng.shuffle(grp)
            for item in grp[:per_grp]:
                if len(p21_val_ids) < args.n_val_p21_synthetic:
                    val_rows.append(item)
                    p21_val_ids.add(item["id"])
        for r in p21_rows:
            if r["id"] not in p21_val_ids:
                train_rows.append(r)

    # Verify strict disjointness by ID and content SHA-256
    tr_ids = {r["id"] for r in train_rows}
    va_ids = {r["id"] for r in val_rows}
    assert tr_ids.isdisjoint(va_ids), "Train/val ID overlap!"
    def content_sha(r: Dict[str, Any]) -> str:
        txt = " ".join(" ".join(m["content"].split()) for m in r["messages"])
        return hashlib.sha256(txt.encode("utf-8")).hexdigest()
    tr_shas = {content_sha(r) for r in train_rows}
    va_shas = {content_sha(r) for r in val_rows}
    assert tr_shas.isdisjoint(va_shas), "Train/val content SHA overlap!"

    rng.shuffle(train_rows)

    train_path = args.out_dir / "local_train.jsonl"
    val_path = args.out_dir / "local_val.jsonl"
    with open(train_path, "w", encoding="utf-8") as ft:
        for r in train_rows:
            ft.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as fv:
        for r in val_rows:
            fv.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_buckets": dict(Counter(r["bucket"] for r in train_rows)),
        "val_buckets": dict(Counter(r["bucket"] for r in val_rows)),
        "train_sources": dict(Counter(r["source"] for r in train_rows)),
        "val_sources": dict(Counter(r["source"] for r in val_rows)),
        "train_mb": round(train_path.stat().st_size / (1024 * 1024), 2),
        "val_mb": round(val_path.stat().st_size / (1024 * 1024), 2),
    }
    (args.out_dir / "local_shard_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
