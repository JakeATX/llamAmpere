#!/usr/bin/env python3
"""Build a diverse, 100% leak-free Phase 1.3b training & held-out evaluation pack.

Sources (all public, non-gated HF Datasets Server API, zero credentials):
  1. Multi-language open-source code: codeparrot/github-code-clean (Python, C++, Rust, Go)
  2. Technical & encyclopedic documents: HuggingFaceFW/fineweb-edu + wikimedia/wikipedia
  3. Mathematics & derivations: open-web-math/open-web-math
  4. Long-form narrative books: emozilla/pg19 (train=test split, heldout=validation split)

Guarantees:
  - Strict zero overlap with optional eval exclusion prompts (--e21-dir, verified by 100-char fingerprinting).
  - Strict zero overlap between train and held-out validation/eval splits (disjoint splits/offsets
    plus SHA-256 document hash assertion).
  - Mixed 8K (60%) and 16K (40%) real long-context documents + hard multi-hop cross-distance
    reasoning items (2-hop relational chains & cross-section numeric aggregation).
  - Exports 4 domain-separated held-out raw text files (code, docs, math, prose) for local
    llama-perplexity 8K/16K/32K head-to-head evaluation against stock 5:1.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests
import torch
from tokenizers import Tokenizer


HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def load_e21_fingerprints(e21_dir: Optional[Path], fp_len: int = 100) -> Set[str]:
    fps: Set[str] = set()
    if e21_dir is None or not e21_dir.is_dir():
        return fps
    for p in sorted(e21_dir.rglob("*.txt")):
        try:
            txt = " ".join(p.read_text(encoding="utf-8", errors="ignore").split())
        except OSError:
            continue
        for i in range(0, max(0, len(txt) - fp_len + 1), fp_len):
            fps.add(txt[i : i + fp_len])
    return fps


def overlaps_e21(text: str, fps: Set[str], fp_len: int = 100) -> bool:
    if not fps:
        return False
    norm = " ".join(text.split())
    if len(norm) < fp_len:
        return False
    return any(fp in norm for fp in fps)


def doc_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text[:4000].split()).encode("utf-8", errors="ignore")).hexdigest()


def fetch_hf_rows(
    session: requests.Session,
    dataset: str,
    config: str,
    split: str,
    start_offset: int,
    n_rows: int,
    batch_size: int = 100,
    max_retries: int = 6,
) -> List[Dict]:
    out: List[Dict] = []
    off = start_offset
    end_off = start_offset + n_rows
    while off < end_off:
        length = min(batch_size, end_off - off)
        url = f"{HF_ROWS_API}?dataset={dataset}&config={config}&split={split}&offset={off}&length={length}"
        ok = False
        for attempt in range(max_retries):
            try:
                r = session.get(url, timeout=30)
                if r.status_code == 200:
                    rows = r.json().get("rows", [])
                    if not rows:
                        return out
                    out.extend(rw["row"] for rw in rows)
                    off += len(rows)
                    ok = True
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    ra = r.headers.get("Retry-After")
                    wait_s = float(ra) if (ra and ra.isdigit()) else min(30.0, 4.0 * (attempt + 1))
                    time.sleep(wait_s)
                    continue
                print(f"[warn] {dataset}/{config}/{split}@{off} HTTP {r.status_code}: {r.text[:120]}", flush=True)
                return out
            except requests.RequestException as exc:
                time.sleep(min(30.0, 4.0 * (attempt + 1)))
                if attempt == max_retries - 1:
                    print(f"[warn] {dataset}/{config}/{split}@{off} err={exc}", flush=True)
        if not ok:
            break
        time.sleep(0.35)
    return out


def collect_code_docs(
    session: requests.Session,
    start_offset: int,
    rows_per_lang: int,
    min_chars: int,
    e21_fps: Set[str],
    seen_hashes: Set[str],
    exclude_hashes: Optional[Set[str]] = None,
) -> List[str]:
    langs = [("all-all", rows_per_lang * 2), ("Python-all", rows_per_lang)]
    docs: List[str] = []
    for cfg, n_rows in langs:
        rows = fetch_hf_rows(session, "codeparrot/github-code-clean", cfg, "train", start_offset, n_rows)
        # Group short files into multi-file repository bundles, keep long files directly
        buf_parts: List[str] = []
        buf_chars = 0
        for rw in rows:
            code = str(rw.get("code", ""))
            if len(code) < 600 or len(code) > 180_000:
                continue
            repo = str(rw.get("repo_name", "repo"))
            path = str(rw.get("path", "file"))
            lang = str(rw.get("language", cfg.split("-")[0]))
            entry = f"// REPO: {repo} | FILE: {path} | LANG: {lang}\n{code}\n\n"
            if overlaps_e21(entry, e21_fps):
                continue
            h = doc_hash(entry)
            if h in seen_hashes or (exclude_hashes and h in exclude_hashes):
                continue
            seen_hashes.add(h)
            if len(entry) >= min_chars:
                docs.append(entry)
            else:
                buf_parts.append(entry)
                buf_chars += len(entry)
                if buf_chars >= min_chars:
                    docs.append("".join(buf_parts))
                    buf_parts = []
                    buf_chars = 0
        if buf_chars >= min_chars // 2:
            docs.append("".join(buf_parts))
    return docs


def collect_text_docs(
    session: requests.Session,
    dataset: str,
    config: str,
    split: str,
    start_offset: int,
    n_rows: int,
    min_chars: int,
    max_chars: int,
    e21_fps: Set[str],
    seen_hashes: Set[str],
    title_key: Optional[str] = None,
    batch_size: int = 100,
    exclude_hashes: Optional[Set[str]] = None,
) -> List[str]:
    rows = fetch_hf_rows(session, dataset, config, split, start_offset, n_rows, batch_size=batch_size)
    docs: List[str] = []
    for rw in rows:
        txt = str(rw.get("text", "")).strip()
        if len(txt) < min_chars:
            continue
        if len(txt) > max_chars:
            txt = txt[:max_chars]
        if title_key and rw.get(title_key):
            txt = f"# {rw[title_key]}\n\n{txt}\n"
        if overlaps_e21(txt, e21_fps):
            continue
        h = doc_hash(txt)
        if h in seen_hashes or (exclude_hashes and h in exclude_hashes):
            continue
        seen_hashes.add(h)
        docs.append(txt)
    return docs


def tokenize_docs_into_seqs(
    tok: Tokenizer,
    docs: List[str],
    lengths: List[int],
    loss_start: Optional[int] = None,
    seed: int = 20261125,
) -> List:
    """Pack real documents cleanly into exact target lengths without cross-splitting single docs unnecessarily."""
    rng = random.Random(seed)
    order = list(docs)
    rng.shuffle(order)

    token_stream: List[int] = []
    sep_ids = tok.encode("\n\n---\n\n", add_special_tokens=False).ids
    total_needed = sum(lengths) + 4096
    for d in order:
        ids = tok.encode(d, add_special_tokens=False).ids
        if len(ids) < 256:
            continue
        token_stream.extend(ids)
        token_stream.extend(sep_ids)
        if len(token_stream) >= total_needed:
            break

    if len(token_stream) < max(lengths):
        raise RuntimeError(f"Insufficient tokens collected ({len(token_stream)} < {max(lengths)})")

    out = []
    cursor = 0
    for seq_len in lengths:
        if cursor + seq_len > len(token_stream):
            # Wrap with distinct offset only if stream exhausted
            cursor = (cursor + seq_len // 3) % max(1, len(token_stream) - seq_len)
        chunk = token_stream[cursor : cursor + seq_len]
        cursor += seq_len
        t_ids = torch.tensor(chunk, dtype=torch.int32)
        if loss_start is None:
            out.append(t_ids)
        else:
            ls = min(loss_start, seq_len - 256)
            mask = [False] * ls + [True] * (seq_len - ls)
            out.append({"ids": t_ids, "loss_mask": torch.tensor(mask, dtype=torch.bool)})
    return out


def build_multihop_reasoning_items(
    tok: Tokenizer,
    filler_chunks: List[List[int]],
    lengths: List[int],
    seed: int = 20261125,
) -> List[Dict[str, torch.Tensor]]:
    """Build hard 8K..16K multi-hop reasoning & cross-section aggregation items.

    Alternates between:
      - Type A (2-hop relational chains): entity -> intermediate -> code, with hop 1 and hop 2
        placed at different long-range distances (4.5K..14K and 1.3K..3.5K) inside real filler.
      - Type B (cross-section numeric comparison + sum): 4 distant module readings placed across
        mid-range (1.4K..3.5K) and far-range (4.5K..14K); model must identify max, min, and sum.
    """
    rng = random.Random(seed)
    items: List[Dict[str, torch.Tensor]] = []

    domains = [
        ("cluster topology ledger", "node", "relay", "checksum"),
        ("compiler dependency graph", "package", "toolchain", "build_hash"),
        ("observatory telemetry log", "sensor", "collector", "calib_tag"),
        ("storage replication map", "shard", "broker", "epoch_key"),
    ]

    for idx, target_len in enumerate(lengths):
        filler_budget = target_len - 380
        buf: List[int] = []
        while len(buf) < filler_budget:
            buf.extend(filler_chunks[rng.randrange(len(filler_chunks))])
        buf = buf[:filler_budget]

        domain, ent_lbl, mid_lbl, val_lbl = domains[idx % len(domains)]
        if idx % 2 == 0:
            # Type A: 3 independent 2-hop chains across far + mid distances
            chains = []
            inserts: List[Tuple[int, str]] = []
            fracs = [0.05, 0.17, 0.30, 0.45, 0.65, 0.80]
            rng.shuffle(fracs)
            for c_i in range(3):
                h = hashlib.sha256(f"{seed}:hop:{idx}:{c_i}".encode()).hexdigest()
                ent = f"{ent_lbl}_{h[:4].upper()}"
                mid = f"{mid_lbl}_{h[4:8].upper()}"
                val = f"{h[8:12].upper()}-{int(h[12:16], 16) % 9000 + 1000}"
                chains.append((ent, mid, val))
                p1 = int(filler_budget * min(0.92, max(0.03, fracs[2 * c_i] + rng.uniform(-0.02, 0.02))))
                p2 = int(filler_budget * min(0.92, max(0.03, fracs[2 * c_i + 1] + rng.uniform(-0.02, 0.02))))
                inserts.append((p1, f"\n# [{domain}] mapping: {ent} forwards to {mid}.\n"))
                inserts.append((p2, f"\n# [{domain}] assignment: {mid} uses {val_lbl} = {val}.\n"))

            for pos, note in sorted(inserts, key=lambda x: x[0], reverse=True):
                buf[pos:pos] = tok.encode(note, add_special_tokens=False).ids
            buf = buf[:filler_budget]

            prompt_ids = list(buf)
            loss_mask = [False] * len(prompt_ids)
            header = f"\n\n### {domain} two-hop trace\n"
            h_ids = tok.encode(header, add_special_tokens=False).ids
            prompt_ids.extend(h_ids)
            loss_mask.extend([False] * len(h_ids))

            order = [0, 1, 2]
            rng.shuffle(order)
            for c_i in order:
                ent, mid, val = chains[c_i]
                q_txt = f"Trace {ent} to its {mid_lbl} and {val_lbl}: "
                a_txt = f"{ent} -> {mid} -> {val}.\n"
                q_ids = tok.encode(q_txt, add_special_tokens=False).ids
                a_ids = tok.encode(a_txt, add_special_tokens=False).ids
                prompt_ids.extend(q_ids)
                loss_mask.extend([False] * len(q_ids))
                prompt_ids.extend(a_ids)
                loss_mask.extend([True] * len(a_ids))
        else:
            # Type B: 4 distant numeric readings -> max, min, and total sum
            entries = []
            fracs = [0.06, 0.28, 0.62, 0.82]
            used_vals: Set[int] = set()
            inserts = []
            for e_i in range(4):
                h = hashlib.sha256(f"{seed}:agg:{idx}:{e_i}".encode()).hexdigest()
                ent = f"{ent_lbl}_{h[:4].upper()}"
                v = int(h[4:8], 16) % 400 + 50
                while v in used_vals:
                    v += 7
                used_vals.add(v)
                entries.append((ent, v))
                p = int(filler_budget * (fracs[e_i] + rng.uniform(-0.03, 0.03)))
                inserts.append((p, f"\n# [{domain}] audit entry: {ent} reported metric_units = {v}.\n"))

            for pos, note in sorted(inserts, key=lambda x: x[0], reverse=True):
                buf[pos:pos] = tok.encode(note, add_special_tokens=False).ids
            buf = buf[:filler_budget]

            prompt_ids = list(buf)
            loss_mask = [False] * len(prompt_ids)
            max_ent, max_v = max(entries, key=lambda x: x[1])
            min_ent, min_v = min(entries, key=lambda x: x[1])
            tot_v = sum(v for _, v in entries)
            names_str = ", ".join(e for e, _ in entries)
            q_txt = (
                f"\n\n### {domain} audit summary\n"
                f"Considering {names_str} from the log above, report the highest, lowest, and combined metric_units:\n"
            )
            a_txt = (
                f"Highest: {max_ent} ({max_v}).\n"
                f"Lowest: {min_ent} ({min_v}).\n"
                f"Total: {tot_v}.\n"
            )
            q_ids = tok.encode(q_txt, add_special_tokens=False).ids
            a_ids = tok.encode(a_txt, add_special_tokens=False).ids
            prompt_ids.extend(q_ids)
            loss_mask.extend([False] * len(q_ids))
            prompt_ids.extend(a_ids)
            loss_mask.extend([True] * len(a_ids))

        if len(prompt_ids) > target_len:
            excess = len(prompt_ids) - target_len
            prompt_ids = prompt_ids[excess:]
            loss_mask = loss_mask[excess:]
        items.append(
            {
                "ids": torch.tensor(prompt_ids, dtype=torch.int32),
                "loss_mask": torch.tensor(loss_mask, dtype=torch.bool),
            }
        )
    return items


def write_heldout_file(path: Path, docs: List[str], max_chars: int = 240_000) -> Tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts: List[str] = []
    tot = 0
    for d in docs:
        parts.append(d)
        tot += len(d)
        if tot >= max_chars:
            break
    txt = "\n\n---\n\n".join(parts)
    path.write_text(txt, encoding="utf-8")
    return len(parts), len(txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=str, required=True, help="Path to Inkling-2-Mini tokenizer.json")
    ap.add_argument("--e21-dir", type=str, default="", help="Optional eval prompts directory to exclude via fingerprinting")
    ap.add_argument("--out", type=str, default="./out/phase1_3b/train_pack_1_3b.pt")
    ap.add_argument("--heldout-dir", type=str, default="./out/phase1_3b/eval_heldout")
    ap.add_argument("--n-kl", type=int, default=128)
    ap.add_argument("--n-val-kl", type=int, default=8)
    ap.add_argument("--n-val-long", type=int, default=8)
    ap.add_argument("--val-long-len", type=int, default=12288)
    ap.add_argument("--kl-len", type=int, default=4096)
    ap.add_argument("--n-ce", type=int, default=560)
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    t0 = time.time()
    tok = Tokenizer.from_file(args.tokenizer)
    e21_dir = Path(args.e21_dir) if args.e21_dir.strip() else None
    e21_fps = load_e21_fingerprints(e21_dir)
    print(f"[pack1.3b] loaded {len(e21_fps)} E21 exclusion fingerprints from {e21_dir or 'none'}", flush=True)

    sess = requests.Session()
    sess.headers.update({"User-Agent": "llamampere-data-builder/1.0"})

    train_hashes: Set[str] = set()
    val_hashes: Set[str] = set()

    # 1. Code domain (train offsets 0..799 per lang; held-out offsets 4000..4199 per lang)
    print("[pack1.3b] fetching public open-source code (train + held-out)...", flush=True)
    tr_code = collect_code_docs(sess, 0, 500, 6000, e21_fps, train_hashes)
    va_code = collect_code_docs(sess, 4000, 150, 6000, e21_fps, val_hashes, exclude_hashes=train_hashes)
    print(f"  code: train={len(tr_code)} docs, val={len(va_code)} docs", flush=True)

    # 2. Docs/technical domain (fineweb-edu + wikipedia; train offsets 0..1499; held-out 8000..8299)
    print("[pack1.3b] fetching public technical & encyclopedic docs (train + held-out)...", flush=True)
    tr_docs = collect_text_docs(
        sess, "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0, 1200, 5000, 60_000, e21_fps, train_hashes
    ) + collect_text_docs(
        sess, "wikimedia/wikipedia", "20231101.en", "train", 0, 400, 8000, 60_000, e21_fps, train_hashes, title_key="title"
    )
    va_docs = collect_text_docs(
        sess, "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 8000, 300, 5000, 60_000, e21_fps, val_hashes, exclude_hashes=train_hashes
    ) + collect_text_docs(
        sess, "wikimedia/wikipedia", "20231101.en", "train", 4000, 100, 8000, 60_000, e21_fps, val_hashes, title_key="title", exclude_hashes=train_hashes
    )
    print(f"  docs: train={len(tr_docs)} docs, val={len(va_docs)} docs", flush=True)

    # 3. Math/derivations domain (open-web-math; train offsets 0..1499; held-out 8000..8299)
    print("[pack1.3b] fetching public math & derivations (train + held-out)...", flush=True)
    tr_math = collect_text_docs(
        sess, "open-web-math/open-web-math", "default", "train", 0, 1200, 4500, 60_000, e21_fps, train_hashes
    )
    va_math = collect_text_docs(
        sess, "open-web-math/open-web-math", "default", "train", 8000, 300, 4500, 60_000, e21_fps, val_hashes, exclude_hashes=train_hashes
    )
    print(f"  math: train={len(tr_math)} docs, val={len(va_math)} docs", flush=True)

    # 4. Long-form narrative books (pg19: train = test split [100 books], held-out = validation split [50 books])
    print("[pack1.3b] fetching public PG19 books (train=test split, val=validation split)...", flush=True)
    tr_prose = collect_text_docs(
        sess, "emozilla/pg19", "default", "test", 0, 50, 20_000, 140_000, e21_fps, train_hashes,
        title_key="short_book_title", batch_size=10
    )
    va_prose = collect_text_docs(
        sess, "emozilla/pg19", "default", "validation", 0, 10, 20_000, 120_000, e21_fps, val_hashes,
        title_key="short_book_title", batch_size=5, exclude_hashes=train_hashes
    )
    print(f"  prose: train={len(tr_prose)} books, val={len(va_prose)} books", flush=True)

    overlap = train_hashes & val_hashes
    if overlap:
        raise RuntimeError(f"Train/val hash overlap detected: {len(overlap)} docs!")
    print(f"[pack1.3b] leak check PASS: 0 E21 hits, 0 train/val overlaps (train={len(train_hashes)}, val={len(val_hashes)})", flush=True)

    # Write held-out domain text files for Taichi llama-perplexity (8K/16K/32K)
    heldout_dir = Path(args.heldout_dir)
    for dom_name, dom_docs in (("code", va_code), ("docs", va_docs), ("math", va_math), ("prose", va_prose)):
        n_d, n_c = write_heldout_file(heldout_dir / f"{dom_name}.txt", dom_docs, max_chars=240_000)
        print(f"  held-out {dom_name}.txt: {n_d} docs, {n_c/1024:.1f} KB", flush=True)

    # Build balanced round-robin KL train (128 x 4K), val_kl (8 x 4K), val_long (8 x 12K)
    tr_by_dom = [("code", tr_code), ("docs", tr_docs), ("math", tr_math), ("prose", tr_prose)]
    va_by_dom = [("code", va_code), ("docs", va_docs), ("math", va_math), ("prose", va_prose)]

    per_dom_kl = args.n_kl // 4
    kl_by_dom = [
        tokenize_docs_into_seqs(tok, d_list, [args.kl_len] * per_dom_kl, loss_start=None, seed=args.seed + i)
        for i, (_, d_list) in enumerate(tr_by_dom)
    ]
    kl_seqs: List[torch.Tensor] = []
    for k in range(per_dom_kl):
        for i in range(4):
            kl_seqs.append(kl_by_dom[i][k])

    per_dom_vkl = max(1, args.n_val_kl // 4)
    val_kl_seqs: List[torch.Tensor] = []
    for i, (_, d_list) in enumerate(va_by_dom):
        val_kl_seqs.extend(
            tokenize_docs_into_seqs(tok, d_list, [args.kl_len] * per_dom_vkl, loss_start=None, seed=args.seed + 100 + i)
        )

    per_dom_vl = max(1, args.n_val_long // 4)
    val_long_seqs: List[torch.Tensor] = []
    val_long_domains: List[str] = []
    for i, (dom_name, d_list) in enumerate(va_by_dom):
        seqs_d = tokenize_docs_into_seqs(
            tok, d_list[::-1], [args.val_long_len] * per_dom_vl, loss_start=None, seed=args.seed + 200 + i
        )
        val_long_seqs.extend(seqs_d)
        val_long_domains.extend([dom_name] * len(seqs_d))

    # Build 75% real diverse long-context CE (60% 8K + 40% 16K) + 25% hard multi-hop reasoning CE (8K & 16K)
    n_hop = args.n_ce // 4
    n_real = args.n_ce - n_hop
    per_dom_real = n_real // 4
    real_by_dom: List[List[Dict[str, torch.Tensor]]] = []
    for i, (_, d_list) in enumerate(tr_by_dom):
        # 60% 8192, 40% 16384 (every 5th pattern: 8K, 8K, 16K, 8K, 16K)
        lens_d = [16384 if (j % 5 in (2, 4)) else 8192 for j in range(per_dom_real)]
        real_by_dom.append(
            tokenize_docs_into_seqs(tok, d_list[::-1], lens_d, loss_start=2048, seed=args.seed + 300 + i)
        )
    real_items: List[Dict[str, torch.Tensor]] = []
    for k in range(per_dom_real):
        for i in range(4):
            real_items.append(real_by_dom[i][k])

    # Build diverse filler chunks from all 4 training domains for multi-hop reasoning items
    filler_chunks: List[List[int]] = []
    for _, d_list in tr_by_dom:
        cnt = 0
        for txt in d_list:
            ids = tok.encode(txt[:16_000], add_special_tokens=False).ids
            for p in range(0, len(ids) - 512, 512):
                filler_chunks.append(ids[p : p + 512])
                cnt += 1
                if cnt >= 150:
                    break
            if cnt >= 150:
                break

    hop_lens = [16384 if (j % 5 in (2, 4)) else 8192 for j in range(n_hop)]
    hop_items = build_multihop_reasoning_items(tok, filler_chunks, hop_lens, seed=args.seed + 400)

    # Interleave 3 real : 1 multi-hop
    ce_items: List[Dict[str, torch.Tensor]] = []
    ri, hi = 0, 0
    while ri < len(real_items) or hi < len(hop_items):
        for _ in range(3):
            if ri < len(real_items):
                ce_items.append(real_items[ri])
                ri += 1
        if hi < len(hop_items):
            ce_items.append(hop_items[hi])
            hi += 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_16k = sum(1 for it in ce_items if int(it["ids"].shape[0]) >= 16000)
    n_8k = len(ce_items) - n_16k
    torch.save(
        {
            "kl_seqs": kl_seqs,
            "val_kl_seqs": val_kl_seqs,
            "val_long_seqs": val_long_seqs,
            "val_long_domains": val_long_domains,
            "ce_items": ce_items,
            "meta": {
                "n_kl": len(kl_seqs),
                "n_val_kl": len(val_kl_seqs),
                "n_val_long": len(val_long_seqs),
                "val_long_len": args.val_long_len,
                "kl_len": args.kl_len,
                "n_ce": len(ce_items),
                "n_real_ce": len(real_items),
                "n_hop_ce": len(hop_items),
                "n_ce_8k": n_8k,
                "n_ce_16k": n_16k,
                "domains": ["code", "docs", "math", "prose"],
            },
        },
        out_path,
    )
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[pack1.3b] DONE in {time.time() - t0:.1f}s -> {out_path} ({sz_mb:.2f} MB) | "
        f"kl={len(kl_seqs)}x{args.kl_len} val_kl={len(val_kl_seqs)}x{args.kl_len} "
        f"val_long={len(val_long_seqs)}x{args.val_long_len} ce={len(ce_items)} "
        f"(real={len(real_items)}, hop={len(hop_items)}; 8K={n_8k}, 16K={n_16k})",
        flush=True,
    )


if __name__ == "__main__":
    main()
