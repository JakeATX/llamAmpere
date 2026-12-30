#!/usr/bin/env python3
"""Stage 1 (coarse) calibration corpus: balanced, deterministic, eval-clean.

Seven domains with equal token shares: english, code, agentic, rag, math, japanese, chinese.
Documents are interleaved round-robin across domains, so whatever prefix the calibrator takes
(--tokens 32768..65536) stays balanced for any tokenizer.

Sources (public, no token):
  english / rag / japanese / chinese  wikimedia/wikipedia 20231101.{en,ja,zh} via the HF datasets-server rows API
  math                                openai/gsm8k (main/train) + EleutherAI/hendrycks_math (train)
  code / agentic                      source files of this repository (--code-dir), agentic = tool-use sessions
                                      built around real file excerpts (read_file / grep / run_tests turns)

Leakage guard: every candidate document is checked against the evaluation texts (--eval-dir, repeatable:
the 7-domain KLD docs and the E21 gate prompts) with 40-character shingles; any hit drops the document.

Outputs in --out: stage1_cal.txt (calibration, -f), stage1_probe.txt (disjoint docs, --probe-file),
manifest.json (sources, row ids, per-domain counts, leakage stats, sha256).

Usage:
  stage1_corpus.py --out DIR --code-dir REPO --eval-dir EVAL_7DOM_TXT --eval-dir EVAL_E21_TXT
                   [--cal-tokens 65536] [--probe-tokens 8192] [--seed 1]
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

DOMAINS = ["english", "code", "agentic", "rag", "math", "japanese", "chinese"]
# rough bytes per token (Qwen-class BPE); only used to size documents and the over-provision margin
BYTES_PER_TOKEN = {"english": 4.2, "code": 3.3, "agentic": 3.5, "rag": 4.2, "math": 3.0, "japanese": 2.6, "chinese": 2.4}
DOC_TOKENS = 900          # target tokens per document
OVERPROVISION = 1.5       # a tokenizer may be denser than the estimate: produce this much more than asked
ROWS_API = "https://datasets-server.huggingface.co/rows"
SHINGLE = 40


def norm_ws(s):
    return re.sub(r"\s+", " ", s).strip()


def fetch_rows(dataset, config, split, offset, length, retries=5):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    url = ROWS_API + "?" + q
    for a in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "stage1-corpus"}), timeout=60) as r:
                d = json.load(r)
            return [(x["row_idx"], x["row"]) for x in d["rows"]]
        except Exception as e:  # rate limit / transient
            if a == retries - 1:
                raise RuntimeError(f"rows API failed for {dataset}/{config} offset {offset}: {e}")
            time.sleep(2.0 * (a + 1))


EVAL_EXT = (".txt", ".md", ".jsonl", ".json", ".py", ".cpp", ".c", ".h", ".rs", ".ts", ".js")


class EvalGuard:
    def __init__(self, dirs):
        self.hashes = set()
        self.files = 0
        for d in dirs:
            for root, _, files in os.walk(d):
                for f in sorted(files):
                    if not f.lower().endswith(EVAL_EXT):
                        continue
                    fp = os.path.join(root, f)
                    if os.path.getsize(fp) > 64 * 1024 * 1024:
                        continue
                    with open(fp, encoding="utf-8", errors="replace") as fh:
                        t = norm_ws(fh.read())
                    self.files += 1
                    for i in range(0, max(0, len(t) - SHINGLE + 1)):
                        self.hashes.add(hash(t[i:i + SHINGLE]))
        self.checked = 0
        self.dropped = 0

    def clean(self, text):
        self.checked += 1
        t = norm_ws(text)
        for i in range(0, max(1, len(t) - SHINGLE + 1), SHINGLE // 2):
            if hash(t[i:i + SHINGLE]) in self.hashes:
                self.dropped += 1
                return False
        return True


def cut(text, max_bytes):
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    t = b[:max_bytes].decode("utf-8", errors="ignore")
    k = max(t.rfind("\n"), t.rfind("。"), t.rfind(". "))
    return t[: k + 1] if k > len(t) // 2 else t


def tidy(doc):
    return re.sub(r"\n{3,}", "\n\n", doc.replace("\r", "")).strip()


def wiki_docs(lang, offsets, seed, guard, need_bytes, max_bytes, min_bytes, used):
    rng = random.Random(seed)
    out = []
    for off in offsets:
        rows = fetch_rows("wikimedia/wikipedia", f"20231101.{lang}", "train", off, 100)
        rng.shuffle(rows)
        for idx, row in rows:
            if (lang, idx) in used:
                continue
            body = row["text"]
            if len(body.encode("utf-8")) < min_bytes:
                continue
            doc = tidy(row["title"] + "\n\n" + cut(body, max_bytes))
            used.add((lang, idx))
            if not guard.clean(doc):
                continue
            out.append((f"wikipedia/{lang}#{idx}", doc))
            need_bytes -= len(doc.encode("utf-8"))
            if need_bytes <= 0:
                return out
    return out


def math_docs(seed, guard, need_bytes, max_bytes):
    rng = random.Random(seed)
    items = []
    for off in (0, 1000, 2000, 3000, 4000, 5000, 6000, 7000):
        for idx, r in fetch_rows("openai/gsm8k", "main", "train", off, 100):
            items.append((f"gsm8k#{idx}", "Question: " + r["question"].strip() + "\nAnswer: " + r["answer"].strip()))
    for cfg in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for idx, r in fetch_rows("EleutherAI/hendrycks_math", cfg, "train", 0, 100):
            items.append((f"math/{cfg}#{idx}", "Problem: " + r["problem"].strip() + "\nSolution: " + r["solution"].strip()))
    rng.shuffle(items)
    out, cur, ids = [], "", []
    for iid, t in items:
        if not guard.clean(t):
            continue
        cur = (cur + "\n\n" + t) if cur else t
        ids.append(iid)
        if len(cur.encode("utf-8")) >= max_bytes:
            out.append(("+".join(ids[:3]) + (f"+{len(ids) - 3}more" if len(ids) > 3 else ""), tidy(cur)))
            need_bytes -= len(cur.encode("utf-8"))
            cur, ids = "", []
            if need_bytes <= 0:
                break
    return out


CODE_EXT = (".cpp", ".h", ".cu", ".cuh", ".py", ".c", ".sh", ".cmake", ".hpp", ".comp", ".metal", ".swift", ".js", ".ts")


def code_files(code_dir):
    files = []
    for root, dirs, fs in os.walk(code_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not d.startswith("build") and d not in ("models", "media"))
        for f in sorted(fs):
            p = os.path.join(root, f)
            if f.endswith(CODE_EXT) and 2000 <= os.path.getsize(p) <= 400000:
                files.append(p)
    return files


def code_excerpt(path, rng, max_bytes):
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    n_lines = max(20, int(max_bytes / 40))
    s = rng.randrange(0, max(1, len(lines) - n_lines))
    ex = "\n".join(lines[s:s + n_lines])
    return s + 1, cut(ex, max_bytes)


def code_docs(files, root, seed, guard, need_bytes, max_bytes, used):
    rng = random.Random(seed)
    order = files[:]
    rng.shuffle(order)
    out = []
    for p in order:
        if p in used:
            continue
        used.add(p)
        rel = os.path.relpath(p, root)
        start, ex = code_excerpt(p, rng, max_bytes - 200)
        doc = tidy(f"// File: {rel} (from line {start})\n{ex}")
        if not guard.clean(doc):
            continue
        out.append((f"code:{rel}@{start}", doc))
        need_bytes -= len(doc.encode("utf-8"))
        if need_bytes <= 0:
            break
    return out


AGENT_TASKS = [
    "The build fails after the last change to {f}. Find the cause and fix it.",
    "Add a unit test that covers the error path in {f}.",
    "Explain what the code around line {l} of {f} does, then make the error message clearer.",
    "A user reports wrong results on large inputs. Check the bounds handling in {f}.",
    "Refactor the duplicated logic in {f} without changing behaviour; run the tests afterwards.",
    "Why does {f} allocate memory inside the loop near line {l}? Reduce the allocations.",
]
TOOLS_JSON = json.dumps([
    {"name": "read_file", "parameters": {"path": "string", "start": "int", "end": "int"}},
    {"name": "grep", "parameters": {"pattern": "string", "path": "string"}},
    {"name": "edit_file", "parameters": {"path": "string", "old": "string", "new": "string"}},
    {"name": "run_tests", "parameters": {"target": "string"}},
], separators=(",", ":"))


def agentic_docs(files, root, seed, guard, need_bytes, max_bytes, used):
    rng = random.Random(seed)
    order = files[:]
    rng.shuffle(order)
    out = []
    for p in order:
        if p in used:
            continue
        used.add(p)
        rel = os.path.relpath(p, root)
        start, ex = code_excerpt(p, rng, int(max_bytes * 0.45))
        ex_lines = ex.splitlines()
        idents = sorted(set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{5,}\b", ex)))
        if not idents or len(ex_lines) < 10:
            continue
        ident = idents[rng.randrange(len(idents))]
        hits = [f"{rel}:{start + i}: {ln.strip()}" for i, ln in enumerate(ex_lines) if ident in ln][:6]
        k = rng.randrange(len(ex_lines))
        old = ex_lines[k].strip() or ex_lines[0].strip()
        tgt = start + k
        task = AGENT_TASKS[rng.randrange(len(AGENT_TASKS))].format(f=rel, l=tgt)
        n_pass = rng.randrange(12, 240)
        turns = [
            ("system", "You are a coding agent working in a C++/CUDA/Python repository. Tools: " + TOOLS_JSON),
            ("user", task),
            ("assistant", f"I will read the relevant part of {rel} first.\n" +
             json.dumps({"tool": "read_file", "arguments": {"path": rel, "start": start, "end": start + len(ex_lines) - 1}})),
            ("tool", ex),
            ("assistant", f"`{ident}` is used here; let me find the other uses before changing anything.\n" +
             json.dumps({"tool": "grep", "arguments": {"pattern": ident, "path": os.path.dirname(rel) or "."}})),
            ("tool", "\n".join(hits) if hits else "(no matches)"),
            ("assistant", f"The line {tgt} needs a guard. Editing it.\n" +
             json.dumps({"tool": "edit_file", "arguments": {"path": rel, "old": old[:160], "new": old[:160] + "  // checked"}})),
            ("tool", "ok: 1 replacement"),
            ("assistant", json.dumps({"tool": "run_tests", "arguments": {"target": os.path.splitext(os.path.basename(rel))[0]}})),
            ("tool", f"[==========] {n_pass} tests ran.\n[  PASSED  ] {n_pass} tests."),
            ("assistant", f"Done. The change in {rel} around line {tgt} is guarded and all {n_pass} tests pass."),
        ]
        doc = tidy("\n".join(f"### {r}\n{c}" for r, c in turns))
        doc = cut(doc, max_bytes)
        if not guard.clean(doc):
            continue
        out.append((f"agentic:{rel}@{start}", doc))
        need_bytes -= len(doc.encode("utf-8"))
        if need_bytes <= 0:
            break
    return out


def rag_docs(passages, seed, guard, need_bytes, max_bytes):
    rng = random.Random(seed)
    out = []
    i = 0
    while i + 4 <= len(passages) and need_bytes > 0:
        group = passages[i:i + 4]
        i += 4
        per = max_bytes // 5
        ctx = []
        for n, (pid, doc) in enumerate(group, 1):
            ctx.append(f"[{n}] {cut(doc, per)}")
        j = rng.randrange(len(group))
        title, _, body = group[j][1].partition("\n\n")
        first = re.split(r"(?<=[.!?])\s", body.strip(), maxsplit=1)[0]
        doc = tidy("Answer the question using only the documents below and cite them.\n\n" + "\n\n".join(ctx) +
                   f"\n\nQuestion: According to the documents, what is {title.strip()}?\nAnswer: {first} [{j + 1}]")
        if not guard.clean(doc):
            continue
        out.append(("rag:" + ",".join(p for p, _ in group), doc))
        need_bytes -= len(doc.encode("utf-8"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-dir", required=True, help="repository root for code / agentic excerpts")
    ap.add_argument("--eval-dir", action="append", default=[], help="evaluation text dir (repeatable); hits are dropped")
    ap.add_argument("--cal-tokens", type=int, default=65536)
    ap.add_argument("--probe-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if not a.eval_dir:
        sys.exit("ERROR: pass --eval-dir for every evaluation set (leakage guard)")
    os.makedirs(a.out, exist_ok=True)
    guard = EvalGuard(a.eval_dir)
    print(f"[stage1-corpus] eval guard: {guard.files} files, {len(guard.hashes)} shingles", flush=True)

    per_dom_tok = {"cal": a.cal_tokens / len(DOMAINS), "probe": a.probe_tokens / len(DOMAINS)}
    files = code_files(a.code_dir)
    print(f"[stage1-corpus] {len(files)} code files under {a.code_dir}", flush=True)
    seeds = {d: a.seed * 1000 + i for i, d in enumerate(DOMAINS)}
    used_rows, used_files = set(), set()
    sets = {}
    for part, salt in (("cal", 0), ("probe", 500)):
        docs = {}
        for d in DOMAINS:
            need = per_dom_tok[part] * BYTES_PER_TOKEN[d] * OVERPROVISION
            mx = int(DOC_TOKENS * BYTES_PER_TOKEN[d])
            s = seeds[d] + salt
            # disjoint wiki windows per part / domain (row offsets spread over the dump)
            base = {"cal": [7, 211, 433, 677, 919, 1151], "probe": [1301, 1499]}[part]
            if d in ("english", "japanese", "chinese"):
                lang = {"english": "en", "japanese": "ja", "chinese": "zh"}[d]
                docs[d] = wiki_docs(lang, [b * 1000 for b in base], s, guard, need, mx, mx // 3, used_rows)
            elif d == "rag":
                pas = wiki_docs("en", [(b + 3) * 1000 + 500 for b in base], s, guard, need * 1.2, mx // 4, 600, used_rows)
                docs[d] = rag_docs(pas, s, guard, need, mx)
            elif d == "math":
                docs[d] = math_docs(s, guard, need, mx) if part == "cal" else []
            elif d == "code":
                docs[d] = code_docs(files, a.code_dir, s, guard, need, mx, used_files)
            elif d == "agentic":
                docs[d] = agentic_docs(files, a.code_dir, s, guard, need, mx, used_files)
        sets[part] = docs
    # Append a disjoint retrieval document with room for a continuous 2048-token probe after tokenization.
    long_bytes = int(4096 * BYTES_PER_TOKEN["rag"])
    try:
        passages = wiki_docs("en", [1800500, 1900500], a.seed, guard, long_bytes, long_bytes // 4,
                             long_bytes // 5, used_rows)
    except RuntimeError as e:
        print(f"[stage1-corpus] WARNING: optional long document fetch failed ({e})", flush=True)
        passages = []
    long_docs = rag_docs(passages, a.seed, guard, 1, long_bytes)
    if not long_docs:
        print("[stage1-corpus] WARNING: no extra long retrieval document available", flush=True)

    # math: one shuffled pool, split between cal and probe so they stay disjoint
    pool = sets["cal"]["math"]
    n_probe = max(2, int(len(pool) * a.probe_tokens / (a.cal_tokens + a.probe_tokens)) + 1)
    sets["probe"]["math"], sets["cal"]["math"] = pool[:n_probe], pool[n_probe:]

    manifest = {"seed": a.seed, "cal_tokens": a.cal_tokens, "probe_tokens": a.probe_tokens, "domains": DOMAINS,
                "eval_dirs": a.eval_dir, "eval_files": guard.files, "leak_checked": guard.checked, "leak_dropped": guard.dropped,
                "doc_separator": "\\n\\n\\n", "parts": {}}
    for part, docs in sets.items():
        order = []
        k = 0
        while any(k < len(docs[d]) for d in DOMAINS):
            for d in DOMAINS:
                if k < len(docs[d]):
                    order.append((d,) + docs[d][k])
            k += 1
        if part == "probe":
            order.extend(("rag", pid, doc) for pid, doc in long_docs)
            docs["rag"].extend(long_docs)
        text = "\n\n\n".join(doc for _, _, doc in order) + "\n"
        path = os.path.join(a.out, f"stage1_{part}.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        stats = {}
        for d in DOMAINS:
            b = sum(len(doc.encode("utf-8")) for dd, _, doc in order if dd == d)
            stats[d] = {"docs": len(docs[d]), "bytes": b, "est_tokens": int(b / BYTES_PER_TOKEN[d])}
        manifest["parts"][part] = {"file": os.path.basename(path), "bytes": len(text.encode("utf-8")),
                                   "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "domains": stats,
                                   "sources": [sid for _, sid, _ in order]}
        short = [d for d in DOMAINS if stats[d]["est_tokens"] < per_dom_tok[part]]
        print(f"[stage1-corpus] {part}: {len(order)} docs, {manifest['parts'][part]['bytes']} bytes -> {path}"
              + (f"  WARNING short domains: {short}" if short else ""), flush=True)
        for d in DOMAINS:
            print(f"[stage1-corpus]   {d:9s} docs={stats[d]['docs']:3d} bytes={stats[d]['bytes']:7d} est_tok={stats[d]['est_tokens']:6d}")
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"[stage1-corpus] leakage guard: {guard.checked} docs checked, {guard.dropped} dropped", flush=True)


if __name__ == "__main__":
    main()
