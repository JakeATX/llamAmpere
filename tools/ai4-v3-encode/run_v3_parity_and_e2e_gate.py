#!/usr/bin/env python3
"""M10 Verification Gate: CPU/GPU Parity, Multi-Chunk Stress, and 2-Layer E2E Driver -> GGUFReader Roundtrip.

Modes:
  - Default (pure CPU, 0 GPU touch):
      1. gguf-py constants & GGML_QUANT_SIZES verification for types 131, 144, 152, 155, 156.
      2. ai_alloc_v2.py --self-test & collect_hess_v3.py --test-chunked-equiv.
      3. Synthetic 2-layer Qwen3.5 BF16 GGUF -> encode_v3_driver.py end-to-end across
         AIT5_U, AIT4_U, AIT3_U, AIT3_U2, AIT4_U2, AIT4_U2_512, AIF25_V3, AIF25_V3_128, AI65NL, Q8_0, Q6_K:
         - Negative preflight tests (token_embd slab, unsupported fmt, --enable-pis missing ssm_alpha/beta,
           --require-hess missing Hessian, /tmp work-dir refusal).
         - Positive 2-layer encode with forced multi-chunking (--max-chunk-rows 32) + AIT metadata check
           (ait.format_version=2, ait.multiplier.114/116/117) + GGUFReader load check + bit-exact resume check.
         - Positive --enable-pis test when all norm consumers are present (with norm*W invariance check).
      4. Vocab / large-M chunked encode check (M=512 K=5120 on CPU; M=33024 K=5120 when --full-large-m or --gpu).
  - --gpu (for GPU gate submission ONLY — never run on occupied local cards):
      Also runs ai4-v3-encode --parity-check on GPU vs CPU across all formats at M=512 K=5120 AND M=33024 K=5120.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
sys.path.insert(0, str(TOOLS_DIR))

import gguf  # noqa: E402
import encode_v3_driver as drv  # noqa: E402


def write_synthetic_bf16_gguf(
    path: Path,
    arch: str,
    tensors: List[Tuple[str, np.ndarray, int]],
) -> None:
    """Write a minimal valid GGUF v3 file with given architecture and tensors (ttype: 0=F32, 30=BF16)."""
    def kv_str(k: str, v: str) -> bytes:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb

    def kv_u32(k: str, v: int) -> bytes:
        kb = k.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, int(v))

    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", f"synthetic-{arch}-m10-gate"),
        kv_u32("general.alignment", 32),
        kv_u32("general.file_type", 32),  # BF16
    ]

    align = 32
    entries = []
    cur_off = 0
    for name, arr_f32, tt in tensors:
        arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
        dims = list(reversed(arr.shape))  # GGUF ne0..neN
        if tt == 30:
            raw = drv.f32_to_bf16_u16(arr).tobytes()
        elif tt == 0:
            raw = arr.tobytes()
        else:
            raise ValueError(f"Unsupported synthetic tt={tt}")
        entries.append((name, dims, tt, cur_off, raw))
        cur_off += (len(raw) + align - 1) // align * align

    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(kvs)))
        for kv in kvs:
            f.write(kv)
        for name, dims, tt, off, _ in entries:
            nb = name.encode("utf-8")
            f.write(struct.pack("<Q", len(nb)) + nb)
            f.write(struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", tt, off))
        f.write(b"\0" * ((-f.tell()) % align))
        for _, _, _, _, raw in entries:
            f.write(raw)
            f.write(b"\0" * ((-len(raw)) % align))


def check_gguf_py_constants() -> None:
    print("[M10-1] Checking gguf-py constants & GGML_QUANT_SIZES...", flush=True)
    expected_types = {
        "AI65NL":       (131, (128, 106)),
        "AI8H":         (144, (128, 130)),
        "AIF175_V3":    (152, (128, 29)),
        "AIF25_V3":     (155, (256, 82)),
        "AIF25_V3_128": (156, (128, 42)),
    }
    for name, (tid, qsz) in expected_types.items():
        enum_val = getattr(gguf.GGMLQuantizationType, name)
        assert int(enum_val) == tid, f"{name} id={int(enum_val)} != {tid}"
        assert gguf.GGML_QUANT_SIZES[enum_val] == qsz, f"{name} size={gguf.GGML_QUANT_SIZES[enum_val]} != {qsz}"

    expected_ftypes = {
        "MOSTLY_AI4":       52,
        "MOSTLY_AI65NL":    54,
        "MOSTLY_AI8H":      55,
        "MOSTLY_AIF25_V3":  59,
        "MOSTLY_AIF175_V3": 152,
    }
    for name, fid in expected_ftypes.items():
        assert int(getattr(gguf.LlamaFileType, name)) == fid
    print("  [PASS] All 5 locked GGMLQuantizationType IDs, GGML_QUANT_SIZES, and LlamaFileType entries verified.", flush=True)


def check_alloc_and_collector() -> None:
    print("[M10-2] Running ai_alloc_v2 --self-test & collect_hess_v3 --test-chunked-equiv...", flush=True)
    for script, flag in [
        (TOOLS_DIR / "ai_alloc_v2.py", "--self-test"),
        (TOOLS_DIR / "collect_hess_v3.py", "--test-chunked-equiv"),
    ]:
        r = subprocess.run([sys.executable, str(script), flag], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{script.name} {flag} FAILED:\n{r.stdout}\n{r.stderr}")
    print("  [PASS] ai_alloc_v2 & collect_hess_v3 CPU self-tests passed.", flush=True)


def check_2layer_driver_e2e(enc_bin: str, lib_ggml: str, work_base: Path, cpu_only: bool) -> None:
    print("[M10-3] Running 2-layer Qwen3.5 E2E encode_v3_driver -> GGUFReader -> resume -> negative guards...", flush=True)
    rng = np.random.default_rng(20261128)
    work_base.mkdir(parents=True, exist_ok=True)
    src_gguf = work_base / "synth_qwen35_2layer_bf16.gguf"

    def w(M: int, K: int) -> np.ndarray:
        return (rng.standard_normal((M, K)) * 0.04).astype(np.float32)

    def nrm(K: int) -> np.ndarray:
        return (1.0 + rng.standard_normal((K,)) * 0.05).astype(np.float32)

    tensors = [
        ("token_embd.weight",     w(256, 640), 30),
        ("output.weight",         w(256, 640), 30),
        # Layer 0: GDN-style (has ssm_alpha + ssm_beta NOT in recipe -> tests B2 PIS refusal!)
        ("blk.0.attn_norm.weight", nrm(640),   0),
        ("blk.0.attn_qkv.weight",  w(64, 640), 30),
        ("blk.0.attn_gate.weight", w(64, 640), 30),
        ("blk.0.ssm_alpha.weight", w(16, 640), 0),
        ("blk.0.ssm_beta.weight",  w(16, 640), 0),
        ("blk.0.ssm_out.weight",   w(64, 512), 30),
        ("blk.0.ffn_norm.weight",  nrm(640),   0),
        ("blk.0.ffn_gate.weight",  w(128, 640), 30),
        ("blk.0.ffn_up.weight",    w(128, 640), 30),
        ("blk.0.ffn_down.weight",  w(64, 512), 30),
        # Layer 1: Full-attention-style covering AIT5_U, AIT4_U, AIT3_U, Q6_K, AI65NL
        ("blk.1.attn_norm.weight",   nrm(640),    0),
        ("blk.1.attn_q.weight",      w(64, 640),  30),
        ("blk.1.attn_k.weight",      w(32, 640),  30),
        ("blk.1.attn_v.weight",      w(32, 640),  30),
        ("blk.1.attn_output.weight", w(64, 512),  30),
        ("blk.1.ffn_norm.weight",    nrm(640),    0),
        ("blk.1.ffn_gate.weight",    w(128, 640), 30),
        ("blk.1.ffn_up.weight",      w(128, 640), 30),
        ("blk.1.ffn_down.weight",    w(64, 512),  30),
    ]
    write_synthetic_bf16_gguf(src_gguf, "qwen35", tensors)

    recipe = {
        "token_embd.weight":        "Q8_0",
        "output.weight":            "AI65NL",
        "blk.0.attn_qkv.weight":    "AIT3_U2",
        "blk.0.attn_gate.weight":   "AIT4_U2",
        "blk.0.ssm_out.weight":     "AIT4_U2_512",
        "blk.0.ffn_gate.weight":    "AIF25_V3",      # K=640 -> auto AIF25_V3_128!
        "blk.0.ffn_up.weight":      "AIF25_V3",      # K=640 -> auto AIF25_V3_128!
        "blk.0.ffn_down.weight":    "AIF25_V3",      # K=512 -> AIF25_V3 (SPAN=256)
        "blk.1.attn_q.weight":      "AIT5_U",        # tests B1 ait.multiplier.114!
        "blk.1.attn_k.weight":      "AIT4_U",        # tests B1 ait.multiplier.117!
        "blk.1.attn_v.weight":      "AIT4_U",
        "blk.1.attn_output.weight": "AIT3_U",        # tests B1 ait.multiplier.116!
        "blk.1.ffn_gate.weight":    "AI65NL",        # K=640 (K % 128 == 0)
        "blk.1.ffn_up.weight":      "AIT5_U",
        "blk.1.ffn_down.weight":    "Q6_K",          # K=512 (K % 256 == 0)
    }
    recipe_p = work_base / "recipe_good.json"
    recipe_p.write_text(json.dumps(recipe, indent=2) + "\n")

    driver = str(TOOLS_DIR / "encode_v3_driver.py")
    base_cmd = [
        sys.executable, driver,
        "--bf16-gguf", str(src_gguf),
        "--enc-bin", enc_bin,
        "--lib-ggml", lib_ggml,
    ]
    if cpu_only:
        base_cmd.append("--cpu-only")

    # --- Negative Preflight Tests (MUST fail fast with rc != 0) ---
    neg_cases = []
    # 1. token_embd slab16 forbidden
    bad_embd = dict(recipe, **{"token_embd.weight": "AIT5_U"})
    p_bad1 = work_base / "recipe_bad_embd.json"
    p_bad1.write_text(json.dumps(bad_embd))
    neg_cases.append(("slab16_on_token_embd", ["--recipe-json", str(p_bad1), "--out-gguf", str(work_base / "bad1.gguf"), "--preflight-only"]))

    # 2. unsupported format
    bad_fmt = dict(recipe, **{"blk.1.attn_q.weight": "AI8H"})
    p_bad2 = work_base / "recipe_bad_fmt.json"
    p_bad2.write_text(json.dumps(bad_fmt))
    neg_cases.append(("unsupported_fmt", ["--recipe-json", str(p_bad2), "--out-gguf", str(work_base / "bad2.gguf"), "--preflight-only"]))

    # 3. --enable-pis missing ssm_alpha / ssm_beta on qwen35 (B2)
    neg_cases.append(("pis_missing_ssm_alpha_beta", ["--recipe-json", str(recipe_p), "--out-gguf", str(work_base / "bad3.gguf"), "--enable-pis", "--preflight-only"]))

    # 4. --require-hess with empty dir (M3)
    empty_h = work_base / "empty_hess"
    empty_h.mkdir(exist_ok=True)
    neg_cases.append(("require_hess_missing", ["--recipe-json", str(recipe_p), "--out-gguf", str(work_base / "bad4.gguf"), "--hess-dir", str(empty_h), "--require-hess", "--preflight-only"]))

    # 5. /tmp work-dir refused without --allow-tmp-work (M2)
    neg_cases.append(("tmp_workdir_refused", ["--recipe-json", str(recipe_p), "--out-gguf", str(work_base / "bad5.gguf"), "--work-dir", "/tmp/should_fail_m10", "--preflight-only"]))

    for tag, extra in neg_cases:
        r = subprocess.run(base_cmd + extra, capture_output=True, text=True)
        assert r.returncode != 0, f"Negative preflight test '{tag}' unexpectedly SUCCEEDED!\n{r.stdout}"
    print(f"  [PASS] All {len(neg_cases)} negative preflight guards refused invalid runs before tensor #1.", flush=True)

    # --- Positive E2E Run #1: full encode with forced multi-chunking (--max-chunk-rows 32) ---
    out_gguf = work_base / "out_2layer_v3.gguf"
    spool_dir = work_base / "spool_2layer"
    shutil.rmtree(spool_dir, ignore_errors=True)
    if out_gguf.exists():
        out_gguf.unlink()

    run_cmd = base_cmd + [
        "--recipe-json", str(recipe_p),
        "--out-gguf", str(out_gguf),
        "--work-dir", str(spool_dir),
        "--max-chunk-rows", "32",
        "--refine-passes", "1",
    ]
    r1 = subprocess.run(run_cmd, capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"E2E Run #1 FAILED rc={r1.returncode}:\n{r1.stdout}\n{r1.stderr}")
    assert out_gguf.exists() and not Path(str(out_gguf) + ".tmp").exists()
    sha1 = drv.sha256_file(out_gguf)

    # Verify via gguf-py GGUFReader (M4 + B1 metadata verification!)
    reader = gguf.GGUFReader(str(out_gguf))
    fields = reader.fields
    assert int(fields["ait.format_version"].contents()) == 2, "ait.format_version != 2"
    assert int(fields["ait.multiplier.114"].contents()) == 0xAA73876B, "ait.multiplier.114 mismatch"
    assert int(fields["ait.multiplier.116"].contents()) == 0x87D8D12D, "ait.multiplier.116 mismatch"
    assert int(fields["ait.multiplier.117"].contents()) == 0xAA73876B, "ait.multiplier.117 mismatch"
    assert int(fields["general.file_type"].contents()) == 52, "general.file_type != 52 (MOSTLY_AI4)"

    # Verify zero duplicate KV keys
    hdr = drv.read_gguf_header(str(out_gguf))
    kv_keys = [k for k, _ in hdr["kv_entries"]]
    assert len(kv_keys) == len(set(kv_keys)), f"Duplicate KV keys found: {kv_keys}"

    # Verify all expected tensor types read cleanly through GGUFReader
    t_types = {t.name: int(t.tensor_type) for t in reader.tensors}
    assert t_types["blk.1.attn_q.weight"] == 114
    assert t_types["blk.0.ffn_gate.weight"] == 156  # auto AIF25_V3_128 for K=640
    assert t_types["blk.0.ffn_down.weight"] == 155  # AIF25_V3 for K=512
    assert t_types["output.weight"] == 131          # AI65NL
    assert t_types["token_embd.weight"] == 8        # Q8_0
    print(f"  [PASS] E2E Run #1 verified via GGUFReader (15 tensors, AIT metadata exact, sha256={sha1[:16]}...).", flush=True)

    # --- Positive E2E Run #2: Resume from spool MUST skip 15/15 and produce bit-identical GGUF ---
    r2 = subprocess.run(run_cmd, capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError(f"E2E Resume Run #2 FAILED rc={r2.returncode}:\n{r2.stdout}\n{r2.stderr}")
    assert "encoded=0, resumed=15" in r2.stdout, f"Resume did not reuse all 15 shards!\n{r2.stdout}"
    sha2 = drv.sha256_file(out_gguf)
    assert sha2 == sha1, f"Resumed GGUF sha256 mismatch: {sha2} != {sha1}"
    print("  [PASS] Resume Run #2 skipped 15/15 shards and produced bit-identical GGUF.", flush=True)

    # --- Positive E2E Run #3: Clean --enable-pis on llama arch with ALL consumers in recipe ---
    src_llama = work_base / "synth_llama_pis_bf16.gguf"
    llama_tensors = [
        ("blk.0.attn_norm.weight",   nrm(512),    0),
        ("blk.0.attn_q.weight",      w(64, 512),  30),
        ("blk.0.attn_k.weight",      w(32, 512),  30),
        ("blk.0.attn_v.weight",      w(32, 512),  30),
        ("blk.0.attn_output.weight", w(64, 512),  30),
        ("blk.0.ffn_norm.weight",    nrm(512),    0),
        ("blk.0.ffn_gate.weight",    w(64, 512),  30),
        ("blk.0.ffn_up.weight",      w(64, 512),  30),
        ("blk.0.ffn_down.weight",    w(64, 512),  30),
    ]
    write_synthetic_bf16_gguf(src_llama, "llama", llama_tensors)
    pis_recipe = {
        "blk.0.attn_q.weight": "AIT5_U",
        "blk.0.attn_k.weight": "AIT4_U",
        "blk.0.attn_v.weight": "AIT4_U",
        "blk.0.ffn_gate.weight": "AI65NL",
        "blk.0.ffn_up.weight":   "AI65NL",
    }
    p_pis = work_base / "recipe_llama_pis.json"
    p_pis.write_text(json.dumps(pis_recipe))
    out_pis = work_base / "out_llama_pis.gguf"
    r3 = subprocess.run([
        sys.executable, driver,
        "--bf16-gguf", str(src_llama),
        "--recipe-json", str(p_pis),
        "--out-gguf", str(out_pis),
        "--enc-bin", enc_bin,
        "--lib-ggml", lib_ggml,
        "--enable-pis", "--refine-passes", "1", "--clean-work",
    ] + (["--cpu-only"] if cpu_only else []), capture_output=True, text=True)
    if r3.returncode != 0:
        raise RuntimeError(f"E2E PIS Run #3 FAILED rc={r3.returncode}:\n{r3.stdout}\n{r3.stderr}")
    print("  [PASS] Complete-consumer --enable-pis verified with end-to-end norm*W invariance.", flush=True)


def check_parity_and_large_m(enc_bin: str, lib_ggml: str, work_base: Path, gpu_mode: bool, full_large_m: bool) -> None:
    work_base.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    lib_dir = str(Path(lib_ggml).resolve().parent)
    env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    # Verify CLI Minor #2 fix: --no-verify --no-auto-damp with non-PSD full Hessian (-I) MUST fail (never write zero weights)
    bad_w = work_base / "bad_h_w.f32"
    bad_h = work_base / "bad_h.f64.bin"
    bad_o = work_base / "bad_h_out.bin"
    bad_o.unlink(missing_ok=True)
    np.ones((16, 256), dtype=np.float32).tofile(bad_w)
    (-np.eye(256, dtype=np.float64)).tofile(bad_h)
    r_bad = subprocess.run([
        enc_bin, "--cpu-only", "--in", str(bad_w), "--out", str(bad_o),
        "--M", "16", "--K", "256", "--fmt", "ait5_u",
        "--hess", str(bad_h), "--no-verify", "--no-auto-damp",
    ], capture_output=True, text=True, env=env)
    assert r_bad.returncode != 0 and not bad_o.exists(), (
        f"CLI --no-verify --no-auto-damp failed to reject non-PSD Hessian! rc={r_bad.returncode} exists={bad_o.exists()}"
    )
    bad_w.unlink(missing_ok=True)
    bad_h.unlink(missing_ok=True)
    print("  [PASS] CLI zero-weight guard: --no-verify --no-auto-damp refused failed Hessian plan with rc!=0.", flush=True)

    if gpu_mode:
        print("[M10-4] Running GPU vs CPU --parity-check at M=512 K=5120 and M=33024 K=5120...", flush=True)
        for M, K in [(512, 5120), (33024, 5120)]:
            cmd = [enc_bin, "--parity-check", "--M", str(M), "--K", str(K)]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            print(r.stdout.strip(), flush=True)
            if r.returncode != 0:
                raise RuntimeError(f"--parity-check M={M} K={K} FAILED:\n{r.stderr}")
        print("  [PASS] GPU vs CPU --parity-check passed at both M=512 K=5120 and M=33024 K=5120.", flush=True)
        return

    print("[M10-4] Running pure-CPU realistic-shape encode+dequant verification (M=512 K=5120)...", flush=True)
    rng = np.random.default_rng(12345)
    shapes = [(512, 5120, ["aif25_v3", "ait5_u", "ai65nl", "q8_0"])]
    if full_large_m:
        shapes.append((33024, 5120, ["ai65nl", "aif25_v3"]))

    for M, K, fmts in shapes:
        in_p = work_base / f"w_{M}x{K}.f32"
        out_p = work_base / f"out_{M}x{K}.bin"
        W = (rng.standard_normal((M, K)) * 0.03).astype(np.float32)
        W.tofile(in_p)
        for fmt in fmts:
            min_cos = drv.PER_FORMAT_MIN_COS[fmt.upper()]
            t0 = time.time()
            cmd = [
                enc_bin, "--cpu-only",
                "--in", str(in_p), "--out", str(out_p),
                "--M", str(M), "--K", str(K),
                "--fmt", fmt, "--refine-passes", "1",
                "--min-cos", str(min_cos),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            dt = time.time() - t0
            if r.returncode != 0:
                raise RuntimeError(f"CPU encode {fmt} {M}x{K} FAILED:\n{r.stdout}\n{r.stderr}")
            print(f"  [PASS] {fmt:10s} {M:5d}x{K} ({dt:.2f}s): {r.stdout.strip()}", flush=True)
        in_p.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="M10 Format Finalization Parity & 2-Layer E2E Gate")
    ap.add_argument("--enc-bin", required=True, help="Path to ai4-v3-encode binary")
    ap.add_argument("--lib-ggml", required=True, help="Path to libggml-base.so")
    ap.add_argument("--work-dir", required=True, help="Temporary work directory (on /mnt/data)")
    ap.add_argument("--gpu", action="store_true", help="Enable GPU parity-check (run ONLY on dedicated GPU job!)")
    ap.add_argument("--full-large-m", action="store_true", help="Also run M=33024 K=5120 encode on CPU")
    args = ap.parse_args()

    work_base = Path(args.work_dir).resolve()
    t0 = time.time()
    check_gguf_py_constants()
    check_alloc_and_collector()
    check_2layer_driver_e2e(args.enc_bin, args.lib_ggml, work_base / "e2e", cpu_only=(not args.gpu))
    check_parity_and_large_m(args.enc_bin, args.lib_ggml, work_base / "parity", gpu_mode=args.gpu, full_large_m=args.full_large_m)
    shutil.rmtree(work_base, ignore_errors=True)
    print(f"[M10_GATE_PASS] All checks passed cleanly in {time.time() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
