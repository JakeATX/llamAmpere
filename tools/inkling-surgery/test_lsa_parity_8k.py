#!/usr/bin/env python3
"""Mandatory >8K PyTorch-vs-llama.cpp numerical logit parity test for MODE_LSA.

Verifies end-to-end numerical parity between adapt_attn_colab.py's PyTorch
Inkling2MiniSurgeryModel and llama.cpp (llama-server with INKLSA-SJ + mandatory
SJ-KVaRN 4/4 KV cache) at N = 8,448 tokens (> 8K, where n_kv = 8,704 > n_keep = 4,096
and INKLSA-SJ genuinely prunes ~61% of far blocks on T=1 decode):
  - Step 0 (pos = 8,447): >8K dense prefill parity (T = 8,448)
  - Steps 1..3 (pos = 8,448..8,450): >8K T=1 sparse decode parity (vote_blk = 1)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import adapt_attn_colab as aac  # noqa: E402
import prep_phase2_colab as p2  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def _build_prompt_ids(tok: Any, val_jsonl: Path, target_len: int = 8448) -> List[int]:
    """Build a deterministic >8K real Inkling chat prompt ending mid-assistant turn."""
    best: List[int] = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            tr = p2.tokenize_with_answer_mask(tok, r["messages"], reasoning_effort=0.9)
            if tr is None or tr["n_tok"] < target_len + 64:
                continue
            # Prefer a cut right after the start of an assistant span or clean natural prefix
            ids = tr["ids"].tolist()
            # Slice to exact target_len so pos = target_len - 1 is natural continuation
            best = ids[:target_len]
            break
    if len(best) != target_len:
        raise RuntimeError(f"Could not find a >= {target_len + 64}-token record in {val_jsonl}")
    return best


def _run_llama_cpp(
    server_bin: Path,
    spliced_gguf: Path,
    prompt_ids: List[int],
    n_predict: int,
    n_probs: int,
    log_path: Path,
) -> Tuple[List[int], List[Dict[int, float]], str]:
    port = _free_port()
    env = os.environ.copy()
    env["LLAMA_INKLSA_STATS"] = "1"
    cmd = [
        str(server_bin),
        "--model", str(spliced_gguf),
        "--preset", "24ink",
        "--fit-target", "256",
        "-c", str(max(12288, ((len(prompt_ids) + n_predict + 1024) // 1024 + 1) * 1024)),
        "-np", "1",
        "-lv", "4",
        "-fa", "on",
        "-ctk", "sjkvarn4",
        "-ctv", "sjkvarn4",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    try:
        try:
            _wait_health(port, proc, timeout_s=180.0)
        except Exception as exc:
            log_f.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]
            print("[llama-server ERROR LOG TAIL]\n" + "\n".join(tail), flush=True)
            raise exc
        payload = json.dumps({
            "prompt": prompt_ids,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "n_probs": n_probs,
            "cache_prompt": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            out = json.loads(resp.read().decode("utf-8"))

        gen_ids: List[int] = []
        step_probs: List[Dict[int, float]] = []
        cprobs = out.get("completion_probabilities") or out.get("probs") or []
        if len(cprobs) < n_predict:
            raise RuntimeError(f"Expected {n_predict} completion_probabilities entries, got {len(cprobs)}: keys={list(out.keys())}")
        for entry in cprobs[:n_predict]:
            gid = int(entry["id"])
            gen_ids.append(gid)
            plist = entry.get("probs") or entry.get("top_probs") or entry.get("top_logprobs") or []
            pmap: Dict[int, float] = {}
            for item in plist:
                tid = int(item["id"])
                if "prob" in item:
                    pmap[tid] = float(item["prob"])
                elif "logprob" in item:
                    pmap[tid] = math.exp(float(item["logprob"]))
            step_probs.append(pmap)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10.0)
        log_f.close()
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    return gen_ids, step_probs, log_txt


def _compare_step(
    cpp_probs: Dict[int, float],
    pt_logits_row: torch.Tensor,
    top_k_cmp: int = 32,
) -> Dict[str, Any]:
    pt_logp = F.log_softmax(pt_logits_row.float(), dim=-1)
    pt_probs = pt_logp.exp()
    pt_top5 = torch.topk(pt_probs, k=5).indices.tolist()
    pt_top1 = int(pt_top5[0])
    pt_top1_p = float(pt_probs[pt_top1].item())

    cpp_sorted = sorted(cpp_probs.items(), key=lambda kv: kv[1], reverse=True)
    cpp_top1, cpp_top1_p = int(cpp_sorted[0][0]), float(cpp_sorted[0][1])
    cpp_top5 = [int(t) for t, _ in cpp_sorted[:5]]

    # Truncated KLD D_KL(p_cpp || p_pt) over llama.cpp's top-K support (renormalized on both sides)
    tids = [int(t) for t, _ in cpp_sorted[:top_k_cmp]]
    p_c = torch.tensor([max(float(p), 1e-12) for _, p in cpp_sorted[:top_k_cmp]], dtype=torch.float64)
    p_c_sum = float(p_c.sum().item())
    p_c = p_c / p_c.sum()
    p_p = pt_probs[tids].to(torch.float64).clamp_min(1e-12)
    p_p_mass = float(p_p.sum().item())
    p_p_norm = p_p / p_p.sum()
    kl_trunc = float((p_c * (p_c.log() - p_p_norm.log())).sum().item())
    l1_top = float((p_c - p_p_norm).abs().sum().item())
    top5_overlap = len(set(cpp_top5) & set(pt_top5))

    return {
        "cpp_top1": cpp_top1,
        "cpp_top1_p": round(cpp_top1_p, 6),
        "pt_top1": pt_top1,
        "pt_top1_p": round(pt_top1_p, 6),
        "top1_match": cpp_top1 == pt_top1,
        "top5_overlap": top5_overlap,
        "cpp_topK_mass": round(p_c_sum, 6),
        "pt_mass_on_cpp_topK": round(p_p_mass, 6),
        "kl_trunc": round(kl_trunc, 6),
        "l1_topK": round(l1_top, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=">8K PyTorch vs llama.cpp MODE_LSA numerical parity test")
    ap.add_argument("--hf-dir", default="/mnt/data/inkling2/hf-full")
    ap.add_argument("--base-gguf", default="/mnt/data/inkling2/Inkling-2-Mini-NVFP4-native-q8d.gguf")
    ap.add_argument("--ckpt", default="/home/jakek/agy-inkmod/out/phase2_0/refined/step175_bias_only.pt")
    ap.add_argument("--server-bin", default="/home/jakek/agy-inkmod/build-combined/bin/llama-server")
    ap.add_argument("--val-jsonl", default="/home/jakek/agy-inkmod/out/phase2_1/local_shards/local_val.jsonl")
    ap.add_argument("--prompt-len", type=int, default=8448)
    ap.add_argument("--n-predict", type=int, default=4)
    ap.add_argument("--tmp-parent", default="/home/jakek/agy-inkmod/tmp_parity")
    ap.add_argument("--out-json", default="/home/jakek/agy-inkmod/out/phase2_1/lsa_parity_8k_report.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.hf_dir, local_files_only=True)
    prompt_ids = _build_prompt_ids(tok, Path(args.val_jsonl), target_len=args.prompt_len)
    n_prompt = len(prompt_ids)
    n_kv_first_dec = ((n_prompt + 1 + 255) // 256) * 256
    n_keep_first_dec = aac.lsa_n_keep_pad256(n_kv_first_dec, 4096, 0.12, 16384)
    print(
        f"[parity] prompt_len={n_prompt} | first T=1 decode n_kv={n_kv_first_dec} "
        f"| n_keep={n_keep_first_dec} (sparse active={n_kv_first_dec > n_keep_first_dec})",
        flush=True,
    )
    assert n_kv_first_dec > n_keep_first_dec, "Prompt too short for INKLSA-SJ sparse decode to engage!"

    tmp_parent = Path(args.tmp_parent)
    tmp_parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="lsa_parity_8k_", dir=str(tmp_parent)))
    try:
        spliced_gguf = tmp_dir / "nvfp4_bias_only.gguf"
        srv_log = tmp_dir / "llama_server.log"

        # 1. Splice bias-only checkpoint onto NVFP4-exact GGUF
        t0 = time.time()
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "splice_combined_ai8h.py"),
                "--base-gguf", args.base_gguf,
                "--attn-overlay", args.ckpt,
                "--dst-gguf", str(spliced_gguf),
                "--bias-only",
            ],
            check=True,
        )
        print(f"[parity] spliced bias-only GGUF in {time.time() - t0:.1f}s", flush=True)

        # 2. Run llama-server (>8K dense prefill + 3x T=1 sparse decode) and release 100% VRAM
        t1 = time.time()
        gen_ids, cpp_probs, srv_log_txt = _run_llama_cpp(
            Path(args.server_bin),
            spliced_gguf,
            prompt_ids,
            n_predict=args.n_predict,
            n_probs=32,
            log_path=srv_log,
        )
        print(f"[parity] llama-server done in {time.time() - t1:.1f}s | gen_ids={gen_ids}", flush=True)
        inklsa_lines = [ln for ln in srv_log_txt.splitlines() if "inklsa" in ln.lower() or "lsa" in ln.lower()]
        for ln in inklsa_lines[:20]:
            print(f"[llama-server] {ln}", flush=True)

        # Remove temporary GGUF early to minimize /tmp footprint before PyTorch load
        spliced_gguf.unlink(missing_ok=True)

        # 3. Load PyTorch model + bias-only checkpoint on GPU
        device = torch.device("cuda:0")
        model = aac.Inkling2MiniSurgeryModel(Path(args.hf_dir), device=device, chunk_experts=16)
        ov = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        pat_a_modes = [int(x) for x in ov["layer_modes"]] if "layer_modes" in ov else aac.pattern_a_modes(model.n_phys)
        ov_layers = ov["layers"]
        ov_fb = ov.get("lsa_far_bias", [0.0] * model.n_phys)
        for il in range(model.n_phys):
            if pat_a_modes[il] not in (aac.MODE_SWA_MID, aac.MODE_LSA):
                continue
            attn = model.layers[il].attn
            ld = ov_layers[il] if il in ov_layers else ov_layers[str(il)]
            if pat_a_modes[il] == aac.MODE_SWA_MID:
                attn.extend_rel_bias(4096, init_mode="zero", init_scale=0.0, far_offset=0.0)
            elif pat_a_modes[il] == aac.MODE_LSA and ld["rel_bias"].shape[1] == attn.rel_extent + 1:
                attn.enable_lsa_qgate()
            attn.lsa_far_bias = torch.nn.Parameter(
                torch.tensor([float(ov_fb[il])], dtype=torch.float32, device=device), requires_grad=False
            )
            for k in ("wq", "wk", "wv", "wo"):
                if k in ld:
                    getattr(attn, k).data.copy_(ld[k].to(device=device, dtype=getattr(attn, k).dtype))
            attn.rel_bias.data = ld["rel_bias"].to(device=device, dtype=torch.float32)

        ids_prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        ids_full = torch.tensor(prompt_ids + gen_ids[: args.n_predict - 1], dtype=torch.long, device=device)
        lsa_cfg_mixed = {
            "lsa_keep_min": 4096,
            "lsa_keep_frac": 0.12,
            "lsa_keep_max": 16384,
            "lsa_exec_mode": "mixed",
            "lsa_vote_blk": 1,
            "lsa_sparse_from": n_prompt,
        }
        lsa_cfg_dense = {
            "lsa_keep_min": 4096,
            "lsa_keep_frac": 0.12,
            "lsa_keep_max": 16384,
            "lsa_exec_mode": "dense",
        }
        with torch.no_grad():
            # Exact prefill-only check (prompt alone, matching llama.cpp prefill batch without decode tokens)
            h_pf_m, _ = model.forward_sequence(
                ids_prompt, pat_a_modes, use_checkpoint=False, q_blk=512, tap_visits=(), lsa_cfg=lsa_cfg_mixed
            )
            logits_pf_m = model.lm_head_logits(h_pf_m[n_prompt - 1 : n_prompt]).cpu()
            del h_pf_m
            torch.cuda.empty_cache()

            h_pf_d, _ = model.forward_sequence(
                ids_prompt, pat_a_modes, use_checkpoint=False, q_blk=512, tap_visits=(), lsa_cfg=lsa_cfg_dense
            )
            logits_pf_d = model.lm_head_logits(h_pf_d[n_prompt - 1 : n_prompt]).cpu()
            del h_pf_d
            torch.cuda.empty_cache()

            # Full sequence check for T=1 sparse decode steps (pos = n_prompt .. n_prompt + n_predict - 2)
            h_mixed, _ = model.forward_sequence(
                ids_full, pat_a_modes, use_checkpoint=False, q_blk=512, tap_visits=(), lsa_cfg=lsa_cfg_mixed
            )
            logits_mixed = model.lm_head_logits(h_mixed[n_prompt - 1 : n_prompt - 1 + args.n_predict]).cpu()
            del h_mixed
            torch.cuda.empty_cache()

            h_dense, _ = model.forward_sequence(
                ids_full, pat_a_modes, use_checkpoint=False, q_blk=512, tap_visits=(), lsa_cfg=lsa_cfg_dense
            )
            logits_dense = model.lm_head_logits(h_dense[n_prompt - 1 : n_prompt - 1 + args.n_predict]).cpu()
            del h_dense
            torch.cuda.empty_cache()

        prefill_mixed_vs_dense = float((logits_pf_m[0] - logits_pf_d[0]).abs().max().item())
        decode_mixed_vs_dense = float((logits_mixed[1:] - logits_dense[1:]).abs().max().item())
        print(
            f"[parity] PyTorch mixed vs dense max_abs: prefill_only={prefill_mixed_vs_dense:.6f} "
            f"(expected 0.0) | T=1 sparse_decode={decode_mixed_vs_dense:.6f} (expected >0.0)",
            flush=True,
        )

        steps_report: List[Dict[str, Any]] = []
        for s_idx in range(args.n_predict):
            kind = "dense_prefill" if s_idx == 0 else f"sparse_decode_T1_step{s_idx}"
            row_m = logits_pf_m[0] if s_idx == 0 else logits_mixed[s_idx]
            row_d = logits_pf_d[0] if s_idx == 0 else logits_dense[s_idx]
            cmp_mixed = _compare_step(cpp_probs[s_idx], row_m)
            cmp_dense = _compare_step(cpp_probs[s_idx], row_d)
            steps_report.append({"step": s_idx, "kind": kind, "mixed_parity": cmp_mixed, "dense_only": cmp_dense})
            print(
                f"  step={s_idx} ({kind}): "
                f"mixed top1_match={cmp_mixed['top1_match']} ({cmp_mixed['cpp_top1']} vs {cmp_mixed['pt_top1']}) "
                f"top5={cmp_mixed['top5_overlap']}/5 kl={cmp_mixed['kl_trunc']:.5f} l1={cmp_mixed['l1_topK']:.5f} | "
                f"dense kl={cmp_dense['kl_trunc']:.5f}",
                flush=True,
            )

        # Assertions (run AFTER printing and writing report JSON so all telemetry is always preserved):
        # 1. INKLSA-SJ (with SJ-KVaRN 4/4 KV) actually logged active in llama-server
        inklsa_enabled_in_log = any("inklsa-sj" in ln.lower() for ln in inklsa_lines)
        # 2. Dense prefill parity (step 0)
        s0 = steps_report[0]["mixed_parity"]
        dec_steps = [r["mixed_parity"] for r in steps_report[1:]]
        mean_dec_kl = sum(d["kl_trunc"] for d in dec_steps) / len(dec_steps)
        dec_top1_hits = sum(1 for d in dec_steps if d["top1_match"])
        mean_dense_dec_kl = sum(r["dense_only"]["kl_trunc"] for r in steps_report[1:]) / len(dec_steps)

        report = {
            "prompt_len": n_prompt,
            "n_kv_first_decode": n_kv_first_dec,
            "n_keep_first_decode": n_keep_first_dec,
            "inklsa_enabled_in_log": inklsa_enabled_in_log,
            "inklsa_log_lines": inklsa_lines[:20],
            "prefill_mixed_vs_dense_max_abs": prefill_mixed_vs_dense,
            "decode_mixed_vs_dense_max_abs": decode_mixed_vs_dense,
            "prefill_kl_trunc": s0["kl_trunc"],
            "prefill_top1_match": s0["top1_match"],
            "decode_mean_kl_mixed": round(mean_dec_kl, 6),
            "decode_mean_kl_dense": round(mean_dense_dec_kl, 6),
            "decode_top1_hits": f"{dec_top1_hits}/{len(dec_steps)}",
            "steps": steps_report,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[parity] saved report -> {out_p}", flush=True)

        assert prefill_mixed_vs_dense == 0.0, f"Mixed mode prefill diverged from dense: {prefill_mixed_vs_dense}"
        assert decode_mixed_vs_dense > 0.0, "T=1 sparse_decode did not engage (identical to dense)!"
        assert inklsa_enabled_in_log, "INKLSA-SJ did not appear in llama-server logs!"
        assert s0["kl_trunc"] < 0.05 and s0["top1_match"], f"Prefill parity failed: {s0}"
        assert mean_dec_kl < 0.05 and dec_top1_hits >= len(dec_steps) - 1, (
            f"Sparse decode parity failed: mean_dec_kl={mean_dec_kl}, hits={dec_top1_hits}/{len(dec_steps)}"
        )
        print("LSA_PARITY_8K_PASSED")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
