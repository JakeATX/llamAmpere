#!/usr/bin/env python3
"""
Build a deterministic, balanced calibration corpus for llamAmpere AmpInteger+ quantization.

Default bucket mix (summing to 100%):
  - coding_agentic_rag : 35%  Coding, autonomous agentic tool calls, and long-context RAG
  - prose_wiki_stem    : 30%  Wikipedia, fiction, web, and STEM prose
  - chat_reasoning     : 20%  Model-native chat-template / reasoning turns (kept separate from raw tail)
  - multilingual       : 15%  Balanced pull from clean multilingual calibration packs (10 languages)

Built-in overlap checker:
  Verifies 0% document and n-gram overlap against held-out evaluation suites:
    - E21 (coding / agentic / RAG)
    - 7-Domain benchmark suite
    - LiveCodeBench v6
  Paths that are absent on a machine are skipped cleanly and recorded in the manifest.
  Any candidate document matching an eval document hash or containing an overlapping
  word 13-gram (or CJK char 24-gram) is dropped and logged; --strict-overlap exits
  non-zero if any overlap was detected in raw inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DOC_SEP = "\n\n\n"
TARGET_PRESETS = {
    "1m": 1_048_576,  # Dense default (full double-sided Hessian)
    "4m": 4_194_304,  # MoE default (shared full-A + 20% chat mix)
}
DEFAULT_MIX: Dict[str, float] = {
    "coding_agentic_rag": 0.35,
    "prose_wiki_stem":    0.30,
    "chat_reasoning":     0.20,
    "multilingual":       0.15,
}
MULTILINGUAL_CODES = ("zh-hans", "yue", "es", "ru", "ja", "ko", "fr", "de", "it", "ar")
DEFAULT_CAL_PACK_DIRS = (
    os.environ.get("AMP_CAL_PACK_DIR", ""),
    str(Path.home() / "ampint_cal_packs"),
    str(Path.cwd() / "ampint_cal_packs"),
)
DEFAULT_EVAL_SUITE_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "e21": (
        str(Path.home() / "inke21" / "h"),
        str(Path.home() / "inke21"),
    ),
    "seven_domain": (
        str(Path.home() / "coding_bench_100"),
        "/mnt/data/coding_bench_100",
    ),
    "livecodebench_v6": (
        str(Path.home() / "q4_lcb_mb_eval"),
        str(Path.home() / "livecodebench_v6"),
    ),
}

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
_DOC_SPLIT_RE = re.compile(r"(?:<\|amp_doc\|>|<\|endoftext\|>|\r?\n\r?\n\r?\n)")


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def doc_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8", errors="ignore")).hexdigest()


def extract_ngram_hashes(text: str, word_n: int = 13, cjk_n: int = 24) -> Set[int]:
    """Return 64-bit blake2b digests for word n-grams and CJK character n-grams."""
    out: Set[int] = set()
    low = text.lower()
    words = _WORD_RE.findall(low)
    if len(words) >= word_n:
        for i in range(len(words) - word_n + 1):
            gram = " ".join(words[i : i + word_n]).encode("utf-8")
            out.add(int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "little"))
    for run in _CJK_RE.findall(text):
        if len(run) >= cjk_n:
            for i in range(len(run) - cjk_n + 1):
                gram = run[i : i + cjk_n].encode("utf-8")
                out.add(int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "little"))
    return out


def split_documents(raw: str) -> List[str]:
    parts = _DOC_SPLIT_RE.split(raw)
    docs = [p.strip() for p in parts if len(p.strip()) >= 64]
    if not docs and len(raw.strip()) >= 64:
        docs = [raw.strip()]
    return docs


def read_text_file(path: Path) -> str:
    if path.suffix.lower() == ".jsonl":
        chunks: List[str] = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    chunks.append(line)
                    continue
                if isinstance(obj, dict):
                    for key in ("text", "content", "prompt", "question", "problem", "input", "output", "response"):
                        val = obj.get(key)
                        if isinstance(val, str) and val.strip():
                            chunks.append(val)
                    msgs = obj.get("messages")
                    if isinstance(msgs, list):
                        for m in msgs:
                            if isinstance(m, dict) and isinstance(m.get("content"), str):
                                chunks.append(m["content"])
                elif isinstance(obj, str):
                    chunks.append(obj)
        return DOC_SEP.join(chunks)
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            return path.read_text(encoding="utf-8", errors="ignore")
        chunks = []
        def _walk(x: object) -> None:
            if isinstance(x, str) and len(x.strip()) >= 32:
                chunks.append(x)
            elif isinstance(x, dict):
                for v in x.values():
                    _walk(v)
            elif isinstance(x, list):
                for v in x:
                    _walk(v)
        _walk(obj)
        return DOC_SEP.join(chunks)
    return path.read_text(encoding="utf-8", errors="ignore")


def iter_eval_files(paths: Sequence[Path]) -> Iterable[Path]:
    allowed = {".txt", ".md", ".jsonl", ".json", ".py", ".cpp", ".c", ".h", ".rs", ".ts", ".js"}
    for root in paths:
        if root.is_file():
            yield root
        elif root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in allowed and p.stat().st_size <= 64 * 1024 * 1024:
                    yield p


def build_eval_index(
    suite_paths: Dict[str, List[Path]],
    word_n: int,
    cjk_n: int,
) -> Tuple[Set[str], Set[int], Dict[str, Dict[str, object]]]:
    eval_doc_hashes: Set[str] = set()
    eval_ngrams: Set[int] = set()
    report: Dict[str, Dict[str, object]] = {}
    for suite, roots in suite_paths.items():
        existing = [r for r in roots if r.exists()]
        if not existing:
            report[suite] = {"status": "skipped_missing", "paths": [str(r) for r in roots], "files": 0, "ngrams": 0}
            continue
        files = list(iter_eval_files(existing))
        suite_ngrams = 0
        suite_docs = 0
        for fp in files:
            raw = read_text_file(fp)
            for doc in split_documents(raw):
                eval_doc_hashes.add(doc_sha256(doc))
                ngs = extract_ngram_hashes(doc, word_n=word_n, cjk_n=cjk_n)
                eval_ngrams.update(ngs)
                suite_ngrams += len(ngs)
                suite_docs += 1
        report[suite] = {
            "status": "checked",
            "paths": [str(r) for r in existing],
            "files": len(files),
            "docs": suite_docs,
            "ngrams": suite_ngrams,
        }
    return eval_doc_hashes, eval_ngrams, report


def make_token_counter(tokenizer_path: Optional[str]) -> Tuple[Callable[[str], int], str]:
    if tokenizer_path:
        p = Path(tokenizer_path)
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        from tokenizers import Tokenizer  # type: ignore
        tok = Tokenizer.from_file(str(p))
        return (lambda s: len(tok.encode(s).ids)), f"hf_tokenizers:{p}"
    # Deterministic fallback estimator (~4.0 chars/tok for Latin, ~1.5 chars/tok for CJK).
    def _est(s: str) -> int:
        cjk = sum(len(m) for m in _CJK_RE.findall(s))
        other = max(0, len(s) - cjk)
        return max(1, int(round(other / 4.0 + cjk / 1.5)))
    return _est, "heuristic_chars_v1"


def load_docs_from_paths(paths: Sequence[str]) -> List[str]:
    docs: List[str] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Input path not found: {p}")
        if p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in {".txt", ".md", ".jsonl", ".json"}:
                    docs.extend(split_documents(read_text_file(fp)))
        else:
            docs.extend(split_documents(read_text_file(p)))
    return docs


def resolve_cal_pack_dir(explicit: Optional[str]) -> Optional[Path]:
    cands = [explicit] if explicit else list(DEFAULT_CAL_PACK_DIRS)
    for c in cands:
        if c and Path(c).is_dir():
            return Path(c)
    return None


def load_multilingual_docs(pack_dir: Path, langs: Sequence[str], size_tag: str) -> List[str]:
    per_lang: List[List[str]] = []
    for code in langs:
        c = code.strip().lower().replace("_", "-")
        for cand in (pack_dir / c / f"calib_{c}_{size_tag}.txt", pack_dir / c / f"calib_{c}_1m.txt"):
            if cand.is_file():
                per_lang.append(split_documents(cand.read_text(encoding="utf-8", errors="ignore")))
                break
    # Round-robin interleave across languages so any prefix stays balanced.
    out: List[str] = []
    if not per_lang:
        return out
    max_len = max(len(x) for x in per_lang)
    for idx in range(max_len):
        for lang_docs in per_lang:
            if idx < len(lang_docs):
                out.append(lang_docs[idx])
    return out


def filter_overlaps(
    docs: Sequence[str],
    eval_doc_hashes: Set[str],
    eval_ngrams: Set[int],
    word_n: int,
    cjk_n: int,
    seen_doc_hashes: Set[str],
) -> Tuple[List[str], int, int]:
    kept: List[str] = []
    dropped_eval = 0
    dropped_dup = 0
    for doc in docs:
        dh = doc_sha256(doc)
        if dh in seen_doc_hashes:
            dropped_dup += 1
            continue
        if dh in eval_doc_hashes:
            dropped_eval += 1
            continue
        if eval_ngrams:
            ngs = extract_ngram_hashes(doc, word_n=word_n, cjk_n=cjk_n)
            if ngs and any(g in eval_ngrams for g in ngs):
                dropped_eval += 1
                continue
        seen_doc_hashes.add(dh)
        kept.append(doc)
    return kept, dropped_eval, dropped_dup


def select_to_budget(
    docs: Sequence[str],
    budget_tokens: int,
    count_tokens: Callable[[str], int],
    rng: random.Random,
) -> Tuple[List[str], int]:
    pool = list(docs)
    rng.shuffle(pool)
    selected: List[str] = []
    used = 0
    for doc in pool:
        if used >= budget_tokens:
            break
        n_tok = count_tokens(doc)
        if n_tok <= 0:
            continue
        selected.append(doc)
        used += n_tok
    return selected, used


def parse_target_tokens(raw: str) -> int:
    key = raw.strip().lower()
    if key in TARGET_PRESETS:
        return TARGET_PRESETS[key]
    val = int(key.replace("_", "").replace(",", ""))
    if val < 1024:
        raise ValueError(f"target tokens too small: {val}")
    return val


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build a balanced, zero-eval-overlap calibration corpus.")
    ap.add_argument("--target-tokens", default="1m", help="Token target: '1m' (dense), '4m' (MoE), or exact integer")
    ap.add_argument("--coding-file", action="append", default=[], help="Coding / agentic / RAG input file or directory (repeatable)")
    ap.add_argument("--prose-file", action="append", default=[], help="Wikipedia / fiction / web / STEM prose input (repeatable)")
    ap.add_argument("--chat-file", action="append", default=[], help="Model-native chat-template / reasoning turns input (repeatable)")
    ap.add_argument("--cal-pack-dir", default=None, help="Directory with clean multilingual packs (default: AMP_CAL_PACK_DIR or ~/ampint_cal_packs)")
    ap.add_argument("--langs", default=",".join(MULTILINGUAL_CODES), help="Comma-separated multilingual pack codes")
    ap.add_argument("--tokenizer", default=None, help="Optional HF tokenizer.json for exact token counting")
    ap.add_argument("--frac-coding", type=float, default=DEFAULT_MIX["coding_agentic_rag"])
    ap.add_argument("--frac-prose", type=float, default=DEFAULT_MIX["prose_wiki_stem"])
    ap.add_argument("--frac-chat", type=float, default=DEFAULT_MIX["chat_reasoning"])
    ap.add_argument("--frac-multilingual", type=float, default=DEFAULT_MIX["multilingual"])
    ap.add_argument("--e21-dir", action="append", default=[], help="E21 eval path(s) for overlap check")
    ap.add_argument("--seven-domain-dir", action="append", default=[], help="7-Domain eval path(s) for overlap check")
    ap.add_argument("--lcb-v6-dir", action="append", default=[], help="LiveCodeBench v6 eval path(s) for overlap check")
    ap.add_argument("--word-ngram", type=int, default=13, help="Word n-gram size for overlap detection")
    ap.add_argument("--cjk-ngram", type=int, default=24, help="CJK char n-gram size for overlap detection")
    ap.add_argument("--strict-overlap", action="store_true", help="Exit non-zero if any candidate doc overlaps eval suites")
    ap.add_argument("--seed", type=int, default=20261229, help="Deterministic RNG seed")
    ap.add_argument("--out", required=True, help="Output combined raw-text corpus (chat kept out of tail unless --chat-out unset)")
    ap.add_argument("--chat-out", default=None, help="Optional separate output path for model-native chat/reasoning docs")
    ap.add_argument("--manifest-out", default=None, help="Optional JSON manifest path")
    args = ap.parse_args(argv)

    target_tokens = parse_target_tokens(args.target_tokens)
    raw_fracs = {
        "coding_agentic_rag": max(0.0, args.frac_coding),
        "prose_wiki_stem":    max(0.0, args.frac_prose),
        "chat_reasoning":     max(0.0, args.frac_chat),
        "multilingual":       max(0.0, args.frac_multilingual),
    }
    fsum = sum(raw_fracs.values())
    if fsum <= 0.0:
        raise SystemExit("ERROR: mix fractions must sum to > 0")
    fracs = {k: v / fsum for k, v in raw_fracs.items()}
    budgets = {k: int(round(target_tokens * v)) for k, v in fracs.items()}

    count_tokens, tok_label = make_token_counter(args.tokenizer)
    rng = random.Random(args.seed)

    suite_paths: Dict[str, List[Path]] = {
        "e21": [Path(p) for p in (args.e21_dir or DEFAULT_EVAL_SUITE_CANDIDATES["e21"])],
        "seven_domain": [Path(p) for p in (args.seven_domain_dir or DEFAULT_EVAL_SUITE_CANDIDATES["seven_domain"])],
        "livecodebench_v6": [Path(p) for p in (args.lcb_v6_dir or DEFAULT_EVAL_SUITE_CANDIDATES["livecodebench_v6"])],
    }
    eval_doc_hashes, eval_ngrams, eval_report = build_eval_index(
        suite_paths, word_n=args.word_ngram, cjk_n=args.cjk_ngram
    )

    pack_dir = resolve_cal_pack_dir(args.cal_pack_dir)
    size_tag = "4m" if target_tokens >= 2_000_000 else "1m"
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]

    candidates: Dict[str, List[str]] = {
        "coding_agentic_rag": load_docs_from_paths(args.coding_file) if args.coding_file else [],
        "prose_wiki_stem":    load_docs_from_paths(args.prose_file) if args.prose_file else [],
        "chat_reasoning":     load_docs_from_paths(args.chat_file) if args.chat_file else [],
        "multilingual":       load_multilingual_docs(pack_dir, langs, size_tag) if pack_dir else [],
    }

    seen_doc_hashes: Set[str] = set()
    selected: Dict[str, List[str]] = {}
    used_tokens: Dict[str, int] = {}
    overlap_dropped: Dict[str, int] = {}
    dup_dropped: Dict[str, int] = {}
    total_eval_dropped = 0

    for bucket in ("coding_agentic_rag", "prose_wiki_stem", "chat_reasoning", "multilingual"):
        clean, d_eval, d_dup = filter_overlaps(
            candidates[bucket], eval_doc_hashes, eval_ngrams,
            word_n=args.word_ngram, cjk_n=args.cjk_ngram, seen_doc_hashes=seen_doc_hashes,
        )
        overlap_dropped[bucket] = d_eval
        dup_dropped[bucket] = d_dup
        total_eval_dropped += d_eval
        chosen, n_tok = select_to_budget(clean, budgets[bucket], count_tokens, rng)
        selected[bucket] = chosen
        used_tokens[bucket] = n_tok

    if args.strict_overlap and total_eval_dropped > 0:
        print(f"ERROR: --strict-overlap rejected {total_eval_dropped} overlapping document(s)", file=sys.stderr)
        return 2

    # Final verification pass over all emitted documents: guarantee 0% overlap.
    final_all = [d for b in selected.values() for d in b]
    final_overlaps = 0
    for doc in final_all:
        if doc_sha256(doc) in eval_doc_hashes:
            final_overlaps += 1
        elif eval_ngrams and any(g in eval_ngrams for g in extract_ngram_hashes(doc, args.word_ngram, args.cjk_ngram)):
            final_overlaps += 1
    if final_overlaps != 0:
        raise RuntimeError(f"Internal error: {final_overlaps} overlapping document(s) survived filtering")

    # Separate chat/reasoning from raw text tail so Pass-2 probes always score uncontaminated raw text.
    raw_buckets = [selected["coding_agentic_rag"], selected["prose_wiki_stem"], selected["multilingual"]]
    raw_interleaved: List[str] = []
    max_len = max((len(x) for x in raw_buckets), default=0)
    for i in range(max_len):
        for b in raw_buckets:
            if i < len(b):
                raw_interleaved.append(b[i])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.chat_out:
        raw_text = DOC_SEP.join(raw_interleaved)
        chat_path = Path(args.chat_out)
        chat_path.parent.mkdir(parents=True, exist_ok=True)
        chat_path.write_text(DOC_SEP.join(selected["chat_reasoning"]), encoding="utf-8")
    else:
        # Place chat docs in the leading 80% region, never in the final 20% Pass-2 probe tail.
        split_idx = max(0, int(len(raw_interleaved) * 0.80))
        lead = raw_interleaved[:split_idx]
        tail = raw_interleaved[split_idx:]
        combined = []
        ci = 0
        chat_docs = selected["chat_reasoning"]
        for i, d in enumerate(lead):
            combined.append(d)
            if (i % 4) == 3 and ci < len(chat_docs):
                combined.append(chat_docs[ci])
                ci += 1
        while ci < len(chat_docs):
            combined.append(chat_docs[ci])
            ci += 1
        combined.extend(tail)
        raw_text = DOC_SEP.join(combined)

    out_path.write_text(raw_text, encoding="utf-8")
    out_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    total_used = sum(used_tokens.values())
    has_chat_mix = (not args.chat_out) and (len(selected["chat_reasoning"]) > 0)
    manifest = {
        "seed": args.seed,
        "target_tokens": target_tokens,
        "actual_tokens": total_used,
        "tokenizer": tok_label,
        "out": str(out_path),
        "out_sha256": out_sha,
        "chat_out": args.chat_out,
        "has_chat_mix": has_chat_mix,
        "note_chat_mix": (
            "has_chat_mix=true: model-native chat/reasoning docs are already mixed into --out "
            "(kept off the raw 20% Pass-2 probe tail). Pass AMP_CAL_NO_CHAT_MIX=1 to downstream "
            "calibration/polish so chat turns are never double-stacked."
            if has_chat_mix else
            "Model-native chat/reasoning docs are kept separate from --out "
            "(via --chat-out or zero chat docs selected); downstream calibration/polish may add "
            "built-in native-chat mix unless AMP_CAL_NO_CHAT_MIX=1."
        ),
        "buckets": {
            b: {
                "target_frac": round(fracs[b], 4),
                "target_tokens": budgets[b],
                "actual_tokens": used_tokens[b],
                "actual_frac": round(used_tokens[b] / total_used, 4) if total_used > 0 else 0.0,
                "docs_kept": len(selected[b]),
                "docs_dropped_eval_overlap": overlap_dropped[b],
                "docs_dropped_dup": dup_dropped[b],
            }
            for b in ("coding_agentic_rag", "prose_wiki_stem", "chat_reasoning", "multilingual")
        },
        "overlap_check": {
            "word_ngram": args.word_ngram,
            "cjk_ngram": args.cjk_ngram,
            "final_overlap_count": final_overlaps,
            "final_overlap_pct": 0.0,
            "suites": eval_report,
        },
    }
    if args.manifest_out:
        mp = Path(args.manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if has_chat_mix:
        print(
            f"NOTE: has_chat_mix=true — {len(selected['chat_reasoning'])} chat/reasoning doc(s) "
            f"({used_tokens['chat_reasoning']} est. tokens) were mixed into '{out_path}'. "
            "Pass AMP_CAL_NO_CHAT_MIX=1 (or use --chat-out) in downstream calibration/polish "
            "so chat turns are never double-stacked.",
            file=sys.stderr,
        )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
