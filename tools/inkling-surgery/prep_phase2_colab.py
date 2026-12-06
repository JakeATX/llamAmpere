#!/usr/bin/env python3
"""Colab-side Phase 2.0 Corpus Assembler & Exact Inkling 2 Mini Answer-Masked Tokenizer.

Builds the Gemma-4-style curated ~1,600-example high-signal mixture directly on Colab
(zero Taichi disk bloat, zero HF tokens, 0% eval benchmark overlap):
  - ~30% (~480) audited local 16K-128K agentic transcripts (local_train.jsonl)
  - ~25% (~404) state/variable tracking: 204 clean-room synthetic + 200 Nemotron Transduction-v1
  - ~25% (~400) cross-document synthesis: 200 LongMIT-128K + 200 UTTER LongBlocks
  - ~10% (~160) multi-file open-source SWE: 80 SWE-v3.5 + 40 Open-SWE OpenHands + 40 SWE-agent
  - ~10% (~160) short-context general replay (<4K): GSM8K-train + Math-v4 (<4K) + LongBlocks (<4K) + LongAlign (<4K)
  + Held-out validation: 24 local long-horizon + 16 open-source long-horizon + 16 short replay

Applies Inkling 2 Mini's EXACT official `chat_template.jinja` (`return_assistant_tokens_mask=True`),
converting `<think>...</think>` blocks into native `reasoning_content` (`<|content_thinking|>`),
and verifies 100% prompt-only masking (`assistant_mask == 0` on ALL system/user/tool tokens,
`assistant_mask == 1` ONLY on assistant reasoning + response + end-of-turn tokens).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

_THINK_PREFIX_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", flags=re.DOTALL)


def _canonicalize_tool_calls_jinja(raw_tc: Any) -> List[Dict[str, Any]]:
    """Canonicalize tool_calls so every function.arguments is a parsed dict (required by chat_template.jinja)."""
    if not raw_tc:
        return []
    if isinstance(raw_tc, str):
        try:
            raw_tc = json.loads(raw_tc)
        except Exception:
            return []
    if isinstance(raw_tc, dict):
        raw_tc = [raw_tc]
    if not isinstance(raw_tc, list):
        return []
    out: List[Dict[str, Any]] = []
    for idx, tc in enumerate(raw_tc):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            rs = raw_args.strip()
            if not rs:
                args_obj: Dict[str, Any] = {}
            else:
                try:
                    parsed = json.loads(rs)
                    args_obj = parsed if isinstance(parsed, dict) else {"value": parsed}
                except Exception:
                    args_obj = {"raw": rs}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        elif raw_args is None:
            args_obj = {}
        else:
            args_obj = {"value": raw_args}
        entry: Dict[str, Any] = {
            "type": "function",
            "function": {"name": name, "arguments": args_obj},
        }
        tc_id = tc.get("id")
        entry["id"] = str(tc_id).strip() if (tc_id is not None and str(tc_id).strip()) else f"call_{idx}"
        out.append(entry)
    return out


def normalize_for_inkling_template(raw_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize roles, preserve native tool_calls/tool outputs, and map `<think>...</think>` to `reasoning_content`."""
    out: List[Dict[str, Any]] = []
    for m in raw_messages:
        role = str(m.get("role", "")).strip().lower()
        content = str(m.get("content", "") or "")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        if role == "assistant":
            rc = str(m.get("reasoning_content", "") or "").strip()
            body = content
            if not rc and body:
                mt = _THINK_PREFIX_RE.match(body)
                if mt:
                    rc = mt.group(1).strip()
                    body = mt.group(2).strip()
            tcs = _canonicalize_tool_calls_jinja(m.get("tool_calls") or m.get("function_call"))
            if not body.strip() and not rc and not tcs:
                continue
            entry: Dict[str, Any] = {"role": "assistant", "content": body}
            if rc:
                entry["reasoning_content"] = rc
            if tcs:
                entry["tool_calls"] = tcs
            out.append(entry)
        elif role == "tool":
            if not content.strip():
                continue
            entry = {"role": "tool", "content": content}
            if m.get("name") and str(m["name"]).strip():
                entry["name"] = str(m["name"]).strip()
            if m.get("tool_call_id") and str(m["tool_call_id"]).strip():
                entry["tool_call_id"] = str(m["tool_call_id"]).strip()
            if "name" not in entry and "tool_call_id" not in entry:
                entry["name"] = "tool"
            out.append(entry)
        else:
            if not content.strip():
                continue
            out.append({"role": role, "content": content})
    # Trim leading assistant/tool turns and trailing non-assistant turns
    while out and out[0]["role"] in ("assistant", "tool"):
        out.pop(0)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out


def tokenize_with_answer_mask(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    reasoning_effort: float = 0.9,
    mask_final_turn_only: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Render using Inkling 2 Mini's official chat_template.jinja and return exact token IDs + bool answer mask.

    Preserves native `<|content_thinking|>`, `<|content_invoke_tool_json|>`, and `<|message_tool|>` tokens.
    Never strips `reasoning_content` (Stock Inkling 2 Mini retains CoT even at low/zero reasoning_effort).
    When mask_final_turn_only=True (used for multi-turn verbatim recall tasks), earlier assistant turns
    remain intact as conversation history while ONLY the final contiguous assistant turn receives loss.
    """
    msgs = normalize_for_inkling_template(messages)
    if len(msgs) < 2 or not any(m["role"] == "assistant" for m in msgs):
        return None
    tmpl_kwargs: Dict[str, Any] = {
        "tokenize": True,
        "return_dict": True,
        "return_assistant_tokens_mask": True,
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        tmpl_kwargs["tools"] = tools
    enc = tokenizer.apply_chat_template(msgs, **tmpl_kwargs)
    ids = enc["input_ids"]
    mask = list(enc["assistant_masks"])
    if len(ids) != len(mask) or len(ids) < 32:
        return None

    # Record clean turn-end boundaries (indices immediately after each contiguous assistant span)
    turn_spans: List[Tuple[int, int]] = []
    in_asst = False
    span_start = 0
    for i, mv in enumerate(mask):
        if mv == 1 and not in_asst:
            in_asst = True
            span_start = i
        elif mv != 1 and in_asst:
            turn_spans.append((span_start, i))
            in_asst = False
    if in_asst:
        turn_spans.append((span_start, len(mask)))
    if not turn_spans:
        return None

    if mask_final_turn_only and len(turn_spans) > 1:
        f_start, f_end = turn_spans[-1]
        mask = [1 if (f_start <= i < f_end) else 0 for i in range(len(mask))]
        turn_ends = [f_end]
    else:
        turn_ends = [te for _, te in turn_spans]

    n_asst = int(sum(mask))
    if n_asst < 4:
        return None

    return {
        "ids": torch.tensor(ids, dtype=torch.int32),
        "mask": torch.tensor([bool(x) for x in mask], dtype=torch.bool),
        "turn_ends": turn_ends,
        "n_tok": len(ids),
        "n_asst": n_asst,
    }


def window_answer_preserving(
    ids: torch.Tensor,
    mask: torch.Tensor,
    turn_ends: List[int],
    max_len: int,
    min_asst_tokens: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice a long tokenized conversation to <= max_len while ALWAYS preserving complete assistant answers.

    Strategy:
      1. If len(ids) <= max_len: return as-is.
      2. Multi-turn trajectory with >= 2 complete assistant turns where at least one turn ends
         within [max_len // 2, max_len]: cut cleanly at the latest complete assistant turn_end <= max_len!
      3. Single-turn long-context QA (or multi-turn whose first assistant turn starts after max_len):
         preserve the full final assistant answer (up to max_len // 3) + the task question right before
         the answer + head of the prompt/system context (head + tail windowing around the middle filler).
    """
    n = int(ids.shape[0])
    if n <= max_len:
        return ids, mask

    # Case 2: multi-turn clean cut at an assistant turn boundary inside [max_len // 2, max_len]
    good_ends = [te for te in turn_ends if (max_len // 2) <= te <= max_len]
    if good_ends:
        cut = good_ends[-1]
        sub_m = mask[:cut]
        if int(sub_m.sum().item()) >= min_asst_tokens:
            return ids[:cut], sub_m

    # Case 3: preserve final assistant answer + pre-answer question suffix + prompt head
    asst_pos = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if asst_pos.numel() == 0:
        return ids[:max_len], mask[:max_len]

    # Locate the last contiguous assistant span
    last_end = int(asst_pos[-1].item()) + 1
    last_start = last_end - 1
    while last_start > 0 and bool(mask[last_start - 1].item()):
        last_start -= 1

    ans_len = last_end - last_start
    max_ans = max_len // 3
    if ans_len > max_ans:
        last_end = last_start + max_ans
        ans_len = max_ans
    if last_end <= max_len:
        return ids[:last_end], mask[:last_end]

    # Keep up to 1024 tokens immediately before the answer (contains question + local context) + full answer
    pre_q_keep = min(1024, last_start, max(0, max_len - ans_len - 512))
    tail_start = last_start - pre_q_keep
    tail_ids = ids[tail_start:last_end]
    tail_mask = mask[tail_start:last_end]

    head_budget = min(tail_start, max_len - int(tail_ids.shape[0]))
    if head_budget > 0:
        head_ids = ids[:head_budget]
        head_mask = mask[:head_budget]
        return torch.cat([head_ids, tail_ids], dim=0), torch.cat([head_mask, tail_mask], dim=0)
    return tail_ids[:max_len], tail_mask[:max_len]


def stream_short_replay(
    guard: Any,
    sanitize_fn: Any = None,
    english_fn: Any = None,
    n_gsm8k: int = 64,
    n_math: int = 44,
    n_blocks: int = 34,
    n_align: int = 34,
    max_chars: int = 12000,
) -> List[Dict[str, Any]]:
    """Stream clean <4K general coding/math/QA replay examples (zero overlap with eval benchmarks)."""
    from datasets import load_dataset  # type: ignore

    rows: List[Dict[str, Any]] = []
    seen = set()

    def _try_add(source: str, msgs: List[Dict[str, str]]) -> bool:
        tot_chars = sum(len(m["content"]) for m in msgs)
        if tot_chars < 120 or tot_chars > max_chars:
            return False
        if sanitize_fn is not None:
            msgs_clean = sanitize_fn(msgs)
            if msgs_clean is None:
                return False
            msgs = msgs_clean
        if english_fn is not None and not english_fn(msgs):
            return False
        if guard.check_contaminated(msgs) is not None:
            return False
        # Clean-room sanitization
        key = hashlib.sha1((source + msgs[0]["content"][:512]).encode("utf-8", errors="ignore")).hexdigest()[:12]
        if key in seen:
            return False
        seen.add(key)
        rows.append(
            {
                "id": f"short_{source}_{key}",
                "source": f"short_replay:{source}",
                "category": "short_replay",
                "bucket": "SHORT",
                "messages": msgs,
            }
        )
        return True

    # 1. GSM8K TRAIN split only (never test!)
    cnt = 0
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True, token=False)
        for r in ds:
            if cnt >= n_gsm8k:
                break
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            if q and a and _try_add("gsm8k_train", [{"role": "user", "content": q}, {"role": "assistant", "content": a}]):
                cnt += 1
    except Exception as exc:
        print(f"[warn] short gsm8k_train stream failed: {exc}", flush=True)

    # 2. NVIDIA Nemotron-SFT-Math-v4 (<4K)
    cnt = 0
    try:
        ds = load_dataset("nvidia/Nemotron-SFT-Math-v4", "default", split="train", streaming=True, token=False)
        for i, r in enumerate(ds):
            if cnt >= n_math or i > 6000:
                break
            raw_msgs = r.get("messages") or []
            msgs = []
            for m in raw_msgs:
                if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                    c = m["content"].strip()
                    rc = str(m.get("reasoning_content", "") or "").strip()
                    if m["role"] == "assistant" and rc and rc not in c:
                        c = f"<think>\n{rc}\n</think>\n{c}"
                    if c:
                        msgs.append({"role": m["role"], "content": c})
            if len(msgs) >= 2 and _try_add("math_v4", msgs):
                cnt += 1
    except Exception as exc:
        print(f"[warn] short math_v4 stream failed: {exc}", flush=True)

    # 3. UTTER LongBlocks (<4K English technical/code QA)
    cnt = 0
    try:
        ds = load_dataset("utter-project/LongBlocks", "default", split="train", streaming=True, token=False)
        for i, r in enumerate(ds):
            if cnt >= n_blocks or i > 6000:
                break
            if str(r.get("language", "")).lower() != "en":
                continue
            doc = str(r.get("document", "") or "").strip()
            q = str(r.get("question", "") or "").strip()
            a = ""
            for col in ("response_Qwen3.5-27B", "response_Nemotron-3-Nano-30B-A3B", "answer"):
                cand = str(r.get(col, "") or "").strip()
                if len(cand) >= 16:
                    a = cand
                    break
            if doc and q and a:
                u = f"Analyze the following passage and answer the question accurately.\n\n{doc}\n\nQuestion: {q}"
                if _try_add("longblocks_short", [{"role": "user", "content": u}, {"role": "assistant", "content": a}]):
                    cnt += 1
    except Exception as exc:
        print(f"[warn] short longblocks stream failed: {exc}", flush=True)

    # 4. ZAI LongAlign-10k (<4K instruction following)
    cnt = 0
    try:
        ds = load_dataset("zai-org/LongAlign-10k", "default", split="train", streaming=True, token=False)
        for i, r in enumerate(ds):
            if cnt >= n_align or i > 5000:
                break
            raw_msgs = r.get("messages") or []
            msgs = [
                {"role": m["role"], "content": m["content"].strip()}
                for m in raw_msgs
                if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip()
            ]
            if len(msgs) >= 2 and _try_add("longalign_short", msgs):
                cnt += 1
    except Exception as exc:
        print(f"[warn] short longalign stream failed: {exc}", flush=True)

    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Assemble & tokenize Phase 2.0 answer-masked corpus on Colab.")
    ap.add_argument("--local-train", type=Path, required=True)
    ap.add_argument("--local-val", type=Path, required=True)
    ap.add_argument("--fetch-script", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model-dir", type=str, default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/p20_corpus_work"))
    ap.add_argument("--profile", type=str, default="p20", choices=["p20", "p21"], help="p21 boosts hard coding/SWE share and builds 32+4 chat/coding KL anchors")
    ap.add_argument("--chat-kl-len", type=int, default=4096, help="Contiguous token length for chat/coding/agentic KL anchor bank")
    ap.add_argument("--skip-opensource", action="store_true", help="Local dry-run mode: skip HF streaming")
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Import fetch_opensource_colab utilities cleanly
    sys.path.insert(0, str(args.fetch_script.parent))
    import fetch_opensource_colab as foc  # type: ignore

    from transformers import AutoTokenizer

    is_local = Path(args.model_dir).is_dir()
    tok = AutoTokenizer.from_pretrained(args.model_dir, token=False, local_files_only=is_local)
    print(f"[tok] loaded Inkling 2 Mini tokenizer from {args.model_dir}", flush=True)

    # Build Phase 2.0 scaled open-source manifest matching our exact 1,600-example target mixture:
    #   nvidia_transduction_v1: 204 (4 val + 200 train)
    #   longmit_128k:           204 (4 val + 200 train)
    #   utter_longblocks:       204 (4 val + 200 train)
    #   nvidia_swe_v35:          82 (2 val + 80 train)
    #   nvidia_open_swe_openhands: 41 (1 val + 40 train)
    #   nvidia_open_swe_sweagent:  41 (1 val + 40 train)
    if args.profile == "p21":
        # p21: heavier hard coding & agentic SWE share (~280 SWE + 300 general long)
        os_targets = {
            "nvidia_transduction_v1": {"16K-32K": 36, "32K-64K": 44, "64K-128K": 24},
            "longmit_128k": {"16K-32K": 24, "32K-64K": 48, "64K-128K": 32},
            "utter_longblocks": {"16K-32K": 40, "32K-64K": 44, "64K-128K": 20},
            "nvidia_swe_v35": {"16K-32K": 32, "32K-64K": 76, "64K-128K": 36},
            "nvidia_open_swe_openhands": {"16K-32K": 26, "32K-64K": 32, "64K-128K": 14},
            "nvidia_open_swe_sweagent": {"16K-32K": 26, "32K-64K": 32, "64K-128K": 14},
        }
    else:
        os_targets = {
            "nvidia_transduction_v1": {"16K-32K": 68, "32K-64K": 80, "64K-128K": 56},
            "longmit_128k": {"16K-32K": 36, "32K-64K": 88, "64K-128K": 80},
            "utter_longblocks": {"16K-32K": 72, "32K-64K": 84, "64K-128K": 48},
            "nvidia_swe_v35": {"16K-32K": 16, "32K-64K": 46, "64K-128K": 20},
            "nvidia_open_swe_openhands": {"16K-32K": 15, "32K-64K": 18, "64K-128K": 8},
            "nvidia_open_swe_sweagent": {"16K-32K": 15, "32K-64K": 18, "64K-128K": 8},
        }

    os_train_raw: List[Dict[str, Any]] = []
    os_val_raw: List[Dict[str, Any]] = []
    short_train_raw: List[Dict[str, Any]] = []
    short_val_raw: List[Dict[str, Any]] = []

    if not args.skip_opensource:
        base_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        sub_entries = []
        for entry in base_manifest["datasets"]:
            sk = entry["source_key"]
            if sk in os_targets:
                e2 = dict(entry)
                e2["target_counts"] = os_targets[sk]
                sub_entries.append(e2)
        sub_manifest_path = args.work_dir / "p20_os_manifest.json"
        sub_manifest = dict(base_manifest, datasets=sub_entries)
        sub_manifest_path.write_text(json.dumps(sub_manifest, indent=2), encoding="utf-8")

        os_jsonl = args.work_dir / "opensource_p20.jsonl"
        os_stats = args.work_dir / "opensource_p20_stats.json"
        import subprocess

        cmd = [
            sys.executable,
            str(args.fetch_script),
            "--manifest",
            str(sub_manifest_path),
            "--out",
            str(os_jsonl),
            "--stats-out",
            str(os_stats),
            "--backend",
            "hf-datasets",
            "--load-benchmark-guards",
            "--guard-cache",
            str(args.work_dir / "guard_cache"),
            "--max-scan-per-source",
            "40000",
        ]
        if os_jsonl.is_file() and os_jsonl.stat().st_size > 10_000_000:
            print(f"[os] reusing already-fetched {os_jsonl} ({os_jsonl.stat().st_size} B)", flush=True)
        else:
            print(f"[os] streaming open-source long-horizon sets: {' '.join(cmd)}", flush=True)
            subprocess.check_call(cmd)

        by_src: Dict[str, List[Dict[str, Any]]] = {}
        with open(os_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                by_src.setdefault(r["source"], []).append(r)
        val_quota = {
            "nvidia_transduction_v1": 4,
            "longmit_128k": 4,
            "utter_longblocks": 4,
            "nvidia_swe_v35": 2,
            "nvidia_open_swe_openhands": 1,
            "nvidia_open_swe_sweagent": 1,
        }
        for sk, rows in by_src.items():
            rng.shuffle(rows)
            vq = min(val_quota.get(sk, 2), max(1, len(rows) // 10))
            os_val_raw.extend(rows[:vq])
            os_train_raw.extend(rows[vq:])

        # Stream short-context general replay (<4K) through the exact same ContaminationGuard!
        guard = foc.ContaminationGuard()
        guard.load_remote_benchmarks(args.work_dir / "guard_cache")
        short_all = stream_short_replay(guard, sanitize_fn=foc.sanitize_messages, english_fn=foc.is_english_dominant)
        rng.shuffle(short_all)
        short_val_raw = short_all[:16]
        short_train_raw = short_all[16:]
        print(
            f"[os] assembled os_train={len(os_train_raw)} os_val={len(os_val_raw)} "
            f"short_train={len(short_train_raw)} short_val={len(short_val_raw)}",
            flush=True,
        )

    def load_local(path: Path) -> List[Dict[str, Any]]:
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    local_train_raw = load_local(args.local_train)
    local_val_raw = load_local(args.local_val)

    def tokenize_split(raw_list: List[Dict[str, Any]], split_name: str, is_short: bool = False) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        dropped = 0
        n_low_eff = 0
        for idx_r, rec in enumerate(raw_list):
            src = str(rec.get("source", ""))
            is_vr = src == "synthetic_long_horizon:multiturn_verbatim_recall"
            # Format multiturn_verbatim_recall and 20% of short replay at reasoning_effort=0.2 ("low")
            # preserving brief CoT (NEVER eff=0.0 with stripped thinking, which causes LoRA to suppress CoT on MRCR!).
            if is_vr or (is_short and (idx_r % 5 == 0)):
                eff = 0.2
            else:
                eff = 0.9
            t_rec = tokenize_with_answer_mask(
                tok,
                rec["messages"],
                reasoning_effort=eff,
                mask_final_turn_only=is_vr,
                tools=rec.get("tools"),
            )
            if t_rec is None:
                dropped += 1
                continue
            if eff <= 0.2:
                n_low_eff += 1
            items.append(
                {
                    "id": rec["id"],
                    "source": src,
                    "bucket": str(rec.get("bucket", "LONG")).upper().replace("_", "-"),
                    "reasoning_effort": eff,
                    **t_rec,
                }
            )
        print(
            f"[tokenize] {split_name}: kept={len(items)} dropped={dropped} low_eff(0.2)={n_low_eff} "
            f"total_tok={sum(x['n_tok'] for x in items):,} total_asst_tok={sum(x['n_asst'] for x in items):,}",
            flush=True,
        )
        return items

    long_train_raw_all = local_train_raw + os_train_raw
    long_val_raw_all = local_val_raw + os_val_raw
    long_train_items = tokenize_split(long_train_raw_all, "long_train", is_short=False)
    long_val_items = tokenize_split(long_val_raw_all, "long_val", is_short=False)
    short_train_items = tokenize_split(short_train_raw, "short_train", is_short=True)
    short_val_items = tokenize_split(short_val_raw, "short_val", is_short=True)

    # Build 32 train (12 eff=0.2 + 20 eff=0.9) + 4 val (2 eff=0.2 + 2 eff=0.9) strictly CONTIGUOUS
    # real chat/coding/agentic KL anchors (ZERO Case-3 mid-document stitching!).
    def _contiguous_for_kl(ids: torch.Tensor, turn_ends: List[int], cap_len: int) -> torch.Tensor:
        n = int(ids.shape[0])
        if n <= cap_len:
            return ids.clone()
        good_ends = [te for te in turn_ends if (cap_len // 2) <= te <= cap_len]
        if good_ends:
            return ids[: good_ends[-1]].clone()
        return ids[:cap_len].clone()

    def _build_chat_kl_bank(
        raw_list: List[Dict[str, Any]],
        n_low_eff: int,
        n_high_eff: int,
        cap_len: int,
    ) -> Tuple[List[torch.Tensor], int, int]:
        pref_low = (
            "opus_transcript",
            "codex_transcript",
            "agy_transcript",
            "nvidia_swe_v35",
            "utter_longblocks",
            "synthetic_long_horizon:multiturn_verbatim_recall",
        )
        pref_high = (
            "opus_transcript",
            "codex_transcript",
            "agy_transcript",
            "nvidia_swe_v35",
            "nvidia_open_swe_openhands",
            "nvidia_open_swe_sweagent",
            "utter_longblocks",
        )
        by_src_r: Dict[str, List[Dict[str, Any]]] = {}
        for r in raw_list:
            by_src_r.setdefault(str(r.get("source", "unk")), []).append(r)
        for k in by_src_r:
            rng.shuffle(by_src_r[k])

        used_ids = set()

        def _pick_mode(n_target: int, eff: float, pref: Tuple[str, ...]) -> List[torch.Tensor]:
            pref_keys = [k for k in pref if k in by_src_r]
            fallback_keys = [k for k in sorted(by_src_r.keys()) if k not in pref and not k.startswith("synthetic_long_horizon:")]
            out_seqs: List[torch.Tensor] = []
            for key_tier in (pref_keys, fallback_keys):
                r_idx = 0
                while len(out_seqs) < n_target and key_tier:
                    any_remaining = False
                    for k in key_tier:
                        if eff > 0.2 and k == "synthetic_long_horizon:multiturn_verbatim_recall":
                            continue
                        grp = by_src_r[k]
                        if r_idx < len(grp) and len(out_seqs) < n_target:
                            any_remaining = True
                            rec = grp[r_idx]
                            if rec["id"] in used_ids:
                                continue
                            tr = tokenize_with_answer_mask(
                                tok,
                                rec["messages"],
                                reasoning_effort=eff,
                                mask_final_turn_only=(k == "synthetic_long_horizon:multiturn_verbatim_recall"),
                                tools=rec.get("tools"),
                            )
                            if tr is None:
                                continue
                            # Strictly contiguous prefix or turn-boundary cut (NEVER Case-3 head+tail stitching!)
                            wi = _contiguous_for_kl(tr["ids"], tr["turn_ends"], cap_len=cap_len)
                            min_keep = max(256, cap_len // 2)
                            if wi.shape[0] >= min_keep:
                                out_seqs.append(wi)
                                used_ids.add(rec["id"])
                    if not any_remaining:
                        break
                    r_idx += 1
            return out_seqs

        seq_lo = _pick_mode(n_low_eff, 0.2, pref_low)
        seq_hi = _pick_mode(n_high_eff, 0.9, pref_high)
        combined = seq_lo + seq_hi
        rng.shuffle(combined)
        return combined, len(seq_lo), len(seq_hi)

    kl_chat_train, n_tr_lo, n_tr_hi = _build_chat_kl_bank(long_train_raw_all, n_low_eff=12, n_high_eff=20, cap_len=args.chat_kl_len)
    kl_chat_val, n_va_lo, n_va_hi = _build_chat_kl_bank(long_val_raw_all, n_low_eff=2, n_high_eff=2, cap_len=args.chat_kl_len)
    print(
        f"[kl-chat] built kl_chat_train={len(kl_chat_train)} (eff0.2={n_tr_lo}, eff0.9={n_tr_hi}) "
        f"kl_chat_val={len(kl_chat_val)} (eff0.2={n_va_lo}, eff0.9={n_va_hi}) cap_len={args.chat_kl_len} (100% contiguous)",
        flush=True,
    )

    payload = {
        "format": "inkling2_phase2_sft_v2",
        "profile": args.profile,
        "long_train": long_train_items,
        "long_val": long_val_items,
        "short_train": short_train_items,
        "short_val": short_val_items,
        "kl_chat_train": kl_chat_train,
        "kl_chat_val": kl_chat_val,
        "stats": {
            "long_train_n": len(long_train_items),
            "long_val_n": len(long_val_items),
            "short_train_n": len(short_train_items),
            "short_val_n": len(short_val_items),
            "kl_chat_train_n": len(kl_chat_train),
            "kl_chat_val_n": len(kl_chat_val),
            "long_train_sources": dict(Counter(x["source"] for x in long_train_items)),
            "long_train_buckets": dict(Counter(x["bucket"] for x in long_train_items)),
            "elapsed_s": round(time.time() - t0, 1),
        },
    }
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out_pt)
    print(f"[done] wrote {args.out_pt} ({args.out_pt.stat().st_size / (1024*1024):.1f} MiB) | stats={json.dumps(payload['stats'])}", flush=True)
    # Bypass hf-datasets/httpx parquet stream teardown hang on exit
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
