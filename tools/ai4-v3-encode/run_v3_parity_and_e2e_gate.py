#!/usr/bin/env python3
"""M10 Verification Gate: CPU/GPU Parity, Multi-Chunk >32K Stress, Inkling 3D Experts, Hessians, PIS & Stale-Resume Guards.

Modes:
  - Default (pure CPU, 0 GPU touch):
      M10-1: gguf-py constants & GGML_QUANT_SIZES verification for types 131, 144, 152, 155, 156.
      M10-2: ai_alloc_v2 --self-test, collect_hess_v3 --test-chunked-equiv, & Hessian NaN rejection.
      M10-3: Qwen 3.5 2-layer E2E with real .triu.f32 Hessians (incl. ssm_alpha/beta/ssm_beta_alpha/attn_qkv_gate -> attn_in),
             all negative preflight guards (exact error substring assertions), AIT metadata & GGUFReader checks,
             Hessian-not-dropped check, bit-exact resume, stale-resume negative tests (modified source & enc-bin),
             mid-tensor 1-slab corruption catch, and Qwen 3.5 positive --enable-pis (post_attention_norm + attn_norm).
      M10-4: Inkling 2 Mini 3D expert E2E with collector_stem()-named Hessians (ffn_gate_up_exps, ffn_down_exps),
             U2-on-3D-expert negative preflight, and Inkling positive --enable-pis.
      M10-5: CLI zero-weight & oversized-Hessian guards, >32,768-row driver chunking test (33,024x128 AI65NL,
             100% 2,064-slab verify), and M=512 K=5120 realistic-shape encode+dequant check.
  - --gpu (for dedicated GPU gate job ONLY — never run on occupied local cards):
      Also runs ai4-v3-encode --parity-check on GPU vs CPU at M=512 K=5120 and M=33024 K=5120.
"""
from __future__ import annotations

import argparse
import fcntl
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
import collect_hess_v3 as chv3  # noqa: E402
import encode_v3_driver as drv  # noqa: E402
from hess_naming import collector_stem  # noqa: E402


def write_synthetic_bf16_gguf(
    path: Path,
    arch: str,
    tensors: List[Tuple[str, np.ndarray, int]],
    align: int = 32,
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
        kv_u32("general.alignment", align),
        kv_u32("general.file_type", 32),  # BF16
    ]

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


def write_spd_hess_triu(path_triu: Path, K: int, rng: np.random.Generator) -> None:
    """Create a realistic well-conditioned SPD Hessian with mild channel anisotropy and save via collector."""
    u = rng.standard_normal((K, 16)) * 0.2
    d = np.exp(rng.uniform(-0.8, 0.8, size=K))
    H = np.diag(d) + (u @ u.T) / 16.0
    H /= float(np.mean(np.diag(H)))
    chv3.save_hess_triu_f32(H, path_triu, None, compute_theo=False)


def assert_fails_with(cmd: List[str], expected_substrings: List[str], tag: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    combined = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode == 0:
        raise RuntimeError(f"Negative test '{tag}' unexpectedly SUCCEEDED!\n{combined}")
    for sub in expected_substrings:
        if sub not in combined:
            raise RuntimeError(
                f"Negative test '{tag}' failed with rc={r.returncode}, but expected substring {sub!r} "
                f"not found in output:\n{combined[:1200]}"
            )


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


def check_alloc_and_collector(run_dir: Path) -> None:
    print("[M10-2] Running ai_alloc_v2 --self-test, collect_hess_v3 --test-chunked-equiv & NaN guard...", flush=True)
    for script, flag in [
        (TOOLS_DIR / "ai_alloc_v2.py", "--self-test"),
        (TOOLS_DIR / "collect_hess_v3.py", "--test-chunked-equiv"),
    ]:
        r = subprocess.run([sys.executable, str(script), flag], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{script.name} {flag} FAILED:\n{r.stdout}\n{r.stderr}")

    # Verify collect_hess_v3.save_hess_triu_f32 refuses NaN Hessian without leaving output file
    bad_H = np.eye(32, dtype=np.float64)
    bad_H[3, 7] = float("nan")
    bad_p = run_dir / "nan_test.triu.f32"
    try:
        chv3.save_hess_triu_f32(bad_H, bad_p, None, compute_theo=False)
        raise AssertionError("save_hess_triu_f32 failed to reject NaN Hessian!")
    except ValueError as e:
        assert "NaN/Inf" in str(e) and not bad_p.exists()
    print("  [PASS] ai_alloc_v2, collect_hess_v3 chunked equiv, and Hessian NaN guard all passed.", flush=True)


def check_qwen35_2layer_e2e(enc_bin: str, lib_ggml: str, run_dir: Path, cpu_only: bool) -> None:
    print("[M10-3] Running Qwen3.5 2-layer E2E (Hessians, stale-resume, corruption catch, Qwen3.5 PIS)...", flush=True)
    rng = np.random.default_rng(20261128)
    sub = run_dir / "qwen35"
    sub.mkdir(parents=True, exist_ok=True)
    src_gguf = sub / "synth_qwen35_2layer_bf16.gguf"

    def w(M: int, K: int) -> np.ndarray:
        return (rng.standard_normal((M, K)) * 0.04).astype(np.float32)

    def nrm(K: int) -> np.ndarray:
        return (1.0 + rng.standard_normal((K,)) * 0.05).astype(np.float32)

    tensors = [
        ("token_embd.weight",            w(256, 640), 30),
        ("output.weight",                w(256, 640), 30),
        # Layer 0: GDN-style with ssm_alpha, ssm_beta, ssm_beta_alpha, attn_qkv_gate (Major #2!)
        ("blk.0.attn_norm.weight",       nrm(640),    0),
        ("blk.0.attn_qkv.weight",        w(64, 640),  30),
        ("blk.0.attn_qkv_gate.weight",   w(32, 640),  30),
        ("blk.0.attn_gate.weight",       w(64, 640),  30),
        ("blk.0.ssm_alpha.weight",       w(16, 640),  30),
        ("blk.0.ssm_beta.weight",        w(16, 640),  30),
        ("blk.0.ssm_beta_alpha.weight",  w(32, 640),  30),
        ("blk.0.ssm_out.weight",         w(64, 512),  30),
        ("blk.0.post_attention_norm.weight", nrm(640), 0),
        ("blk.0.ffn_gate.weight",        w(128, 640), 30),
        ("blk.0.ffn_up.weight",          w(128, 640), 30),
        ("blk.0.ffn_down.weight",        w(64, 512),  30),
        # Layer 1: Full-attention-style covering AIT5_U, AIT4_U, AIT3_U, AIT2_U, AIT2/3_U2_512, Q6_K, AI65NL
        ("blk.1.attn_norm.weight",       nrm(640),    0),
        ("blk.1.attn_q.weight",          w(64, 640),  30),
        ("blk.1.attn_k.weight",          w(32, 640),  30),
        ("blk.1.attn_v.weight",          w(32, 640),  30),
        ("blk.1.attn_output.weight",     w(64, 512),  30),
        ("blk.1.post_attention_norm.weight", nrm(640), 0),
        ("blk.1.ffn_gate.weight",        w(128, 640), 30),
        ("blk.1.ffn_up.weight",          w(128, 640), 30),
        ("blk.1.ffn_down.weight",        w(64, 512),  30),
    ]
    write_synthetic_bf16_gguf(src_gguf, "qwen35", tensors)

    # Create real SPD .triu.f32 Hessians using collector_stem("qwen35", ...)
    hess_dir = sub / "hess_qwen35"
    hess_dir.mkdir(exist_ok=True)
    for stem, K in [
        (collector_stem("qwen35", 0, "attn_in"), 640),
        (collector_stem("qwen35", 0, "ssm_out"), 512),
        (collector_stem("qwen35", 0, "ffn_in"), 640),
        (collector_stem("qwen35", 0, "ffn_down"), 512),
        (collector_stem("qwen35", 1, "attn_in"), 640),
        (collector_stem("qwen35", 1, "attn_output"), 512),
        (collector_stem("qwen35", 1, "ffn_in"), 640),
        (collector_stem("qwen35", 1, "ffn_down"), 512),
    ]:
        write_spd_hess_triu(hess_dir / f"{stem}.triu.f32", K, rng)

    # Recipe covering all body tensors (incl. ssm_alpha/beta/ssm_beta_alpha/attn_qkv_gate + AIT2_U + U2_512!)
    recipe_body = {
        "blk.0.attn_qkv.weight":       "AIT3_U2",
        "blk.0.attn_qkv_gate.weight":  "AIT4_U",
        "blk.0.attn_gate.weight":      "AIT4_U2",
        "blk.0.ssm_alpha.weight":      "AIT4_U",
        "blk.0.ssm_beta.weight":       "AIT4_U",
        "blk.0.ssm_beta_alpha.weight": "AIT4_U",
        "blk.0.ssm_out.weight":        "AIT3_U2_512",
        "blk.0.ffn_gate.weight":       "AIF25_V3",      # K=640 -> auto AIF25_V3_128!
        "blk.0.ffn_up.weight":         "AIF25_V3",      # K=640 -> auto AIF25_V3_128!
        "blk.0.ffn_down.weight":       "AIT2_U2_512",   # K=512
        "blk.1.attn_q.weight":         "AIT5_U",        # tests ait.multiplier.114
        "blk.1.attn_k.weight":         "AIT4_U",        # tests ait.multiplier.117
        "blk.1.attn_v.weight":         "AIT4_U",
        "blk.1.attn_output.weight":    "AIT3_U",        # tests ait.multiplier.116
        "blk.1.ffn_gate.weight":       "AI65NL",
        "blk.1.ffn_up.weight":         "AIT2_U",        # tests ait.multiplier.115
        "blk.1.ffn_down.weight":       "AIF25_V3",      # K=512 -> SPAN=256
    }
    recipe_full = dict(recipe_body)
    recipe_full["token_embd.weight"] = "Q8_0"
    recipe_full["output.weight"] = "AI65NL"

    p_body = sub / "recipe_body.json"
    p_body.write_text(json.dumps(recipe_body, indent=2) + "\n")
    p_full = sub / "recipe_full.json"
    p_full.write_text(json.dumps(recipe_full, indent=2) + "\n")

    driver = str(TOOLS_DIR / "encode_v3_driver.py")
    base_cmd = [
        sys.executable, driver,
        "--bf16-gguf", str(src_gguf),
        "--enc-bin", enc_bin,
        "--lib-ggml", lib_ggml,
    ]
    if cpu_only:
        base_cmd.append("--cpu-only")

    # --- Negative Preflight Guards with EXACT expected error substrings ---
    bad_embd = dict(recipe_full, **{"token_embd.weight": "AIT5_U"})
    p_bad1 = sub / "recipe_bad_embd.json"
    p_bad1.write_text(json.dumps(bad_embd))
    assert_fails_with(
        base_cmd + ["--recipe-json", str(p_bad1), "--out-gguf", str(sub / "b1.gguf"), "--preflight-only"],
        ["FORBIDDEN: slab16 format", "token_embd.weight"],
        "slab16_on_token_embd",
    )

    bad_fmt = dict(recipe_full, **{"blk.1.attn_q.weight": "AI8H"})
    p_bad2 = sub / "recipe_bad_fmt.json"
    p_bad2.write_text(json.dumps(bad_fmt))
    assert_fails_with(
        base_cmd + ["--recipe-json", str(p_bad2), "--out-gguf", str(sub / "b2.gguf"), "--preflight-only"],
        ["Unsupported format", "AI8H"],
        "unsupported_fmt",
    )

    # Missing ssm_beta_alpha from recipe with --enable-pis MUST fail naming ssm_beta_alpha
    bad_pis = {k: v for k, v in recipe_body.items() if k != "blk.0.ssm_beta_alpha.weight"}
    p_bad3 = sub / "recipe_bad_pis.json"
    p_bad3.write_text(json.dumps(bad_pis))
    assert_fails_with(
        base_cmd + ["--recipe-json", str(p_bad3), "--out-gguf", str(sub / "b3.gguf"), "--enable-pis", "--preflight-only"],
        ["REFUSING --enable-pis", "Missing from recipe", "blk.0.ssm_beta_alpha.weight"],
        "pis_missing_ssm_beta_alpha",
    )

    # --hess-dir with missing Hessian (token_embd/output have no Hessian) MUST fail by default!
    assert_fails_with(
        base_cmd + ["--recipe-json", str(p_full), "--out-gguf", str(sub / "b4.gguf"), "--hess-dir", str(hess_dir), "--preflight-only"],
        ["MISSING HESSIAN", "token_embd.weight"],
        "default_require_hess_missing",
    )

    # /tmp work-dir MUST fail without --allow-tmp-work
    assert_fails_with(
        base_cmd + ["--recipe-json", str(p_body), "--out-gguf", str(sub / "b5.gguf"), "--work-dir", "/tmp/m10_must_fail", "--preflight-only"],
        ["REFUSING --work-dir inside /tmp"],
        "tmp_workdir_refused",
    )
    print("  [PASS] All 5 negative preflight guards failed with exact expected error messages.", flush=True)

    # --- Positive E2E Run #1: 17-tensor body with real Hessians + Qwen3.5 PIS + multi-chunking ---
    spool_parent = sub / "user_spool_parent"
    spool_parent.mkdir(exist_ok=True)
    sentinel = spool_parent / "KEEP_ME_SENTINEL.txt"
    sentinel.write_text("must never be deleted by driver or gate\n")

    out_gguf = sub / "out_qwen35_2layer_v3.gguf"
    run_cmd = base_cmd + [
        "--recipe-json", str(p_body),
        "--out-gguf", str(out_gguf),
        "--work-dir", str(spool_parent),
        "--hess-dir", str(hess_dir),
        "--enable-pis",
        "--max-chunk-rows", "32",
        "--refine-passes", "1",
    ]
    r1 = subprocess.run(run_cmd, capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"Qwen3.5 E2E Run #1 FAILED rc={r1.returncode}:\n{r1.stdout}\n{r1.stderr}")
    assert out_gguf.exists() and not Path(str(out_gguf) + ".tmp").exists()
    assert sentinel.exists(), "Driver deleted user_spool_parent sentinel!"
    sha1 = drv.sha256_file(out_gguf)

    # Verify via GGUFReader (M4 + B1 metadata + zero duplicates)
    reader = gguf.GGUFReader(str(out_gguf))
    fields = reader.fields
    assert int(fields["ait.format_version"].contents()) == 2
    assert int(fields["ait.multiplier.114"].contents()) == 0xAA73876B
    assert int(fields["ait.multiplier.115"].contents()) == 0xC3CCD12D
    assert int(fields["ait.multiplier.116"].contents()) == 0x87D8D12D
    assert int(fields["ait.multiplier.117"].contents()) == 0xAA73876B
    assert int(fields["general.file_type"].contents()) == 52

    hdr = drv.read_gguf_header(str(out_gguf))
    kv_keys = [k for k, _ in hdr["kv_entries"]]
    assert len(kv_keys) == len(set(kv_keys)), "Duplicate KV keys!"

    # Verify EVERY shard recorded actual_htag == "fullH" (Hessian NOT dropped — Major #1!)
    owned_dirs = list(spool_parent.glob(".ai4_v3_enc_run_*"))
    assert len(owned_dirs) == 1
    shards_dir = owned_dirs[0] / "shards"
    metas = list(shards_dir.glob("*.meta.json"))
    assert len(metas) == len(recipe_body)
    for mp in metas:
        md = json.loads(mp.read_text())
        assert md["actual_htag"] == "fullH", f"Hessian dropped on {md['name']}: {md['actual_htag']}"
    print(f"  [PASS] Qwen3.5 E2E Run #1 (17 body tensors, 100% fullH, Qwen3.5 PIS, AIT meta exact, sha256={sha1[:16]}...).", flush=True)

    # --- Positive Resume Run #2 (+ touch invariance): MUST skip 17/17 even after touching src GGUF ---
    st_src_orig = os.stat(src_gguf)
    os.utime(src_gguf, ns=(st_src_orig.st_atime_ns + 5_000_000_000, st_src_orig.st_mtime_ns + 5_000_000_000))
    r2 = subprocess.run(run_cmd, capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError(f"Resume Run #2 FAILED:\n{r2.stdout}\n{r2.stderr}")
    assert f"encoded=0, resumed={len(recipe_body)}" in r2.stdout, f"Resume did not reuse all shards after touch:\n{r2.stdout}"
    assert drv.sha256_file(out_gguf) == sha1
    print("  [PASS] Resume Run #2 skipped 17/17 shards (touch-invariant, bit-identical GGUF).", flush=True)

    # --- Negative Stale-Resume Test A (BLOCKING #2): Mutate 1 tensor while PRESERVING exact mtime -> MUST re-encode! ---
    st_src_pre = os.stat(src_gguf)
    tensors_mut = []
    for nm, arr, tt in tensors:
        if nm == "blk.1.ffn_gate.weight":
            arr2 = arr.copy()
            arr2[3, 17] += 0.05  # tiny heal-sized edit in the middle of the tensor!
            tensors_mut.append((nm, arr2, tt))
        else:
            tensors_mut.append((nm, arr, tt))
    write_synthetic_bf16_gguf(src_gguf, "qwen35", tensors_mut)
    # Explicitly restore identical atime/mtime so invalidation MUST come from src_tensor_sha256 (not mtime!)
    os.utime(src_gguf, ns=(st_src_pre.st_atime_ns, st_src_pre.st_mtime_ns))
    r_stale_src = subprocess.run(run_cmd, capture_output=True, text=True)
    if r_stale_src.returncode != 0:
        raise RuntimeError(f"Stale-source re-encode FAILED:\n{r_stale_src.stdout}\n{r_stale_src.stderr}")
    assert "encoded=0," not in r_stale_src.stdout, f"STALE RESUME BUG: mutated source tensor reused old shard!\n{r_stale_src.stdout}"
    assert drv.sha256_file(out_gguf) != sha1, "Output GGUF unchanged after source mutation!"
    print("  [PASS] Stale-resume guard (A): mid-tensor edit with preserved mtime invalidated stale shards via src_tensor_sha256.", flush=True)

    # --- Negative Stale-Resume Test B: Copy enc_bin with 1 trailing byte -> MUST re-encode all 17! ---
    enc_copy = sub / "ai4-v3-encode-copy"
    shutil.copy2(enc_bin, enc_copy)
    with open(enc_copy, "ab") as fe:
        fe.write(b"\x00")
    r_stale_bin = subprocess.run(
        [str(enc_copy) if x == enc_bin else x for x in run_cmd],
        capture_output=True, text=True,
    )
    if r_stale_bin.returncode != 0:
        raise RuntimeError(f"Stale-enc-bin re-encode FAILED:\n{r_stale_bin.stdout}\n{r_stale_bin.stderr}")
    assert f"encoded={len(recipe_body)}, resumed=0" in r_stale_bin.stdout, (
        f"STALE RESUME BUG: changed enc-bin reused old shards!\n{r_stale_bin.stdout}"
    )
    enc_copy.unlink(missing_ok=True)
    print("  [PASS] Stale-resume guard (B): changed --enc-bin SHA256 invalidated all 17 shards.", flush=True)

    # --- Negative Stale-Resume Test C (R2 BLOCKING #2): libggml-base.so mismatch + SHA256 invalidation! ---
    # C1: Mismatched --lib-ggml without SONAME in its dir MUST fail preflight with LIBGGML MISMATCH
    rogue_dir = sub / "rogue_lib_dir"
    rogue_dir.mkdir(exist_ok=True)
    rogue_lib = rogue_dir / "libggml-base-custom.so"
    shutil.copy2(os.path.realpath(lib_ggml), rogue_lib)
    assert_fails_with(
        [str(rogue_lib) if x == lib_ggml else x for x in base_cmd]
        + ["--recipe-json", str(p_body), "--out-gguf", str(sub / "bad_lib.gguf"), "--preflight-only"],
        ["LIBGGML MISMATCH"],
        "libggml_mismatch_preflight",
    )
    # C2: Valid SONAME copy of libggml-base.so with 1 trailing zero byte -> loads cleanly AND invalidates all 17 shards!
    lib_real = Path(os.path.realpath(lib_ggml))
    mut_lib_dir = sub / "mut_lib_dir"
    mut_lib_dir.mkdir(exist_ok=True)
    # Mirror real filename + all libggml-base.so* symlinks from original build dir so SONAME resolves cleanly
    mut_real = mut_lib_dir / lib_real.name
    shutil.copy2(lib_real, mut_real)
    with open(mut_real, "ab") as fl:
        fl.write(b"\x00")
    for sib in lib_real.parent.glob("libggml-base.so*"):
        if sib.name == lib_real.name:
            continue
        dst_link = mut_lib_dir / sib.name
        if not dst_link.exists():
            dst_link.symlink_to(lib_real.name)
    mut_lib_entry = mut_lib_dir / Path(lib_ggml).name
    if not mut_lib_entry.exists():
        mut_lib_entry.symlink_to(lib_real.name)
    r_stale_lib = subprocess.run(
        [str(mut_lib_entry) if x == lib_ggml else x for x in run_cmd],
        capture_output=True, text=True,
    )
    if r_stale_lib.returncode != 0:
        raise RuntimeError(f"Stale-libggml re-encode FAILED:\n{r_stale_lib.stdout}\n{r_stale_lib.stderr}")
    assert f"encoded={len(recipe_body)}, resumed=0" in r_stale_lib.stdout, (
        f"STALE RESUME BUG: changed libggml-base.so reused old shards!\n{r_stale_lib.stdout}"
    )
    shutil.rmtree(mut_lib_dir, ignore_errors=True)
    shutil.rmtree(rogue_dir, ignore_errors=True)
    print("  [PASS] Stale-resume guard (C): libggml-base.so ldd mismatch caught & changed .so SHA256 invalidated all 17 shards.", flush=True)

    # Restore shards for current enc_bin + lib_ggml before Hessian-mutation test
    r_sync = subprocess.run(run_cmd, capture_output=True, text=True)
    if r_sync.returncode != 0:
        raise RuntimeError(f"Sync run before Hessian-mutation test FAILED:\n{r_sync.stdout}\n{r_sync.stderr}")

    # --- Negative Stale-Resume Test D: Mutate Hessian file while PRESERVING exact mtime -> MUST re-encode! ---
    h0_path = hess_dir / f"{collector_stem('qwen35', 0, 'attn_in')}.triu.f32"
    st_h0 = os.stat(h0_path)
    write_spd_hess_triu(h0_path, 640, rng)
    os.utime(h0_path, ns=(st_h0.st_atime_ns, st_h0.st_mtime_ns))
    r_stale_h = subprocess.run(run_cmd, capture_output=True, text=True)
    if r_stale_h.returncode != 0:
        raise RuntimeError(f"Stale-Hessian re-encode FAILED:\n{r_stale_h.stdout}\n{r_stale_h.stderr}")
    assert "encoded=6, resumed=11" in r_stale_h.stdout, (
        f"STALE HESSIAN BUG: expected exactly 6 blk.0 attn_in tensors to re-encode:\n{r_stale_h.stdout}"
    )
    print("  [PASS] Stale-resume guard (D): mutated Hessian with preserved mtime invalidated exactly 6/17 shards via hess_sha256.", flush=True)

    # --- Negative Dropped-Hessian Guard: absurd cos_guard forces CLI fallback to unwt -> driver MUST fail loudly! ---
    p_drop_rec = sub / "recipe_drop_hess.json"
    p_drop_rec.write_text(json.dumps({"blk.1.ffn_up.weight": "AIT2_U"}))
    assert_fails_with(
        base_cmd + [
            "--recipe-json", str(p_drop_rec),
            "--out-gguf", str(sub / "drop_hess.gguf"),
            "--work-dir", str(sub / "spool_drop_hess"),
            "--hess-dir", str(hess_dir),
            "--cos-guard", "0.9999",
            "--cli-damp-min-cos", "0.90",
            "--refine-passes", "1",
        ],
        ["HESSIAN DROPPED", "blk.1.ffn_up.weight"],
        "dropped_hessian_guard",
    )
    print("  [PASS] Dropped-Hessian guard caught CLI unweighted fallback loudly.", flush=True)

    # --- Negative Lock Contention Guards (output-path lock across different --work-dir + work-dir lock) ---
    out_lock_p = Path(str(out_gguf) + ".encode.lock")
    with open(out_lock_p, "a+") as fl_out:
        fcntl.flock(fl_out.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            assert_fails_with(
                base_cmd + [
                    "--recipe-json", str(p_body),
                    "--out-gguf", str(out_gguf),
                    "--work-dir", str(sub / "different_work_dir"),
                    "--hess-dir", str(hess_dir),
                    "--enable-pis",
                ],
                ["OUTPUT PATH LOCKED"],
                "output_path_lock_contention",
            )
        finally:
            fcntl.flock(fl_out.fileno(), fcntl.LOCK_UN)
    out_lock_p.unlink(missing_ok=True)

    wd_lock_p = owned_dirs[0] / ".lock"
    with open(wd_lock_p, "a+") as fl_wd:
        fcntl.flock(fl_wd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            assert_fails_with(
                run_cmd,
                ["WORK DIRECTORY LOCKED"],
                "workdir_lock_contention",
            )
        finally:
            fcntl.flock(fl_wd.fileno(), fcntl.LOCK_UN)
    print("  [PASS] Dual lock contention guards (OUTPUT PATH LOCKED + WORK DIRECTORY LOCKED) verified.", flush=True)

    # --- Negative Mid-Tensor 1-Slab Corruption Test (MAJOR #3): Corrupt slab #4 of blk.1.ffn_gate (8 slabs total) ---
    corrupt_gguf = sub / "corrupt_mid_slab.gguf"
    shutil.copy2(out_gguf, corrupt_gguf)
    chdr = drv.read_gguf_header(str(corrupt_gguf))
    cmap = {n: (d, tt, off) for n, d, tt, off in chdr["tensors"]}
    c_dims, c_tt, c_off = cmap["blk.1.ffn_gate.weight"]
    lib = drv.setup_ggml_lib(lib_ggml)
    sb = int(lib.ggml_ai4_slab_nbytes(c_tt, int(c_dims[0])))
    with open(corrupt_gguf, "r+b") as fc:
        # Flip bytes inside slab #4 (middle slab, leaving slabs 0 and 7 untouched!)
        fc.seek(chdr["data_start"] + c_off + 4 * sb + 32)
        orig_b = fc.read(64)
        fc.seek(chdr["data_start"] + c_off + 4 * sb + 32)
        fc.write(bytes(b ^ 0xFF for b in orig_b))
    src_hdr_cur = drv.read_gguf_header(str(src_gguf))
    pis_t, _, t2n, npis = drv.validate_and_build_pis(src_hdr_cur, recipe_body)
    try:
        drv.verify_assembled_gguf_cpu(
            str(corrupt_gguf), src_hdr_cur, lib, recipe_body,
            {k: True for k in recipe_body}, pis_t, t2n, npis, 0.93, None, verify_workers=4,
        )
        raise AssertionError("100% slab verifier FAILED to catch mid-tensor slab #4 corruption!")
    except AssertionError as e:
        assert "CORRUPTED" in str(e) and "slab=4" in str(e), f"Unexpected error: {e}"
    print("  [PASS] Full 100% slab verifier caught mid-tensor slab #4 corruption.", flush=True)

    # --- Verify --clean-work removes ONLY owned subdir and preserves user_spool_parent + sentinel ---
    r_clean = subprocess.run(run_cmd + ["--clean-work"], capture_output=True, text=True)
    if r_clean.returncode != 0:
        raise RuntimeError(f"--clean-work run FAILED:\n{r_clean.stdout}\n{r_clean.stderr}")
    assert sentinel.exists() and spool_parent.is_dir(), "--clean-work deleted user_spool_parent!"
    assert len(list(spool_parent.glob(".ai4_v3_enc_run_*"))) == 0, "--clean-work did not remove owned run subdir!"
    print("  [PASS] --clean-work removed only marker-owned subdir and preserved user --work-dir sentinel.", flush=True)


def check_inkling_3d_experts_e2e(enc_bin: str, lib_ggml: str, run_dir: Path, cpu_only: bool) -> None:
    print("[M10-4] Running Inkling 2 Mini 2-layer E2E (shared-norm blk.0 + split-norm blk.5, attn_in/k/v, 3D experts, PIS)...", flush=True)
    rng = np.random.default_rng(20261129)
    sub = run_dir / "inkling2"
    sub.mkdir(parents=True, exist_ok=True)
    src_gguf = sub / "synth_inkling2_2layer_bf16.gguf"

    def w(shape) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.04).astype(np.float32)

    def nrm(K: int) -> np.ndarray:
        return (1.0 + rng.standard_normal((K,)) * 0.05).astype(np.float32)

    # Real Inkling 2 Mini 2-layer layout (arch="inkling2_loop", matching real Inkling-2-Mini-truth-BF16S.gguf!):
    #   blk.0: shared-norm layer (attn_norm.weight, NO attn_k/v_conv_proj, 3D experts [4, 32, 256])
    #   blk.5: split-norm layer  (attn_q/k/v_inp_norm.weight, attn_k/v_conv_proj, loop/clip/post_conv tensors, NO attn_norm)
    tensors = [
        # --- Layer 0 (shared-norm) ---
        ("blk.0.attn_norm.weight",        nrm(256),        0),
        ("blk.0.attn_res_query.weight",   w((1, 256)),     0),
        ("blk.0.attn_q.weight",           w((32, 256)),    30),
        ("blk.0.attn_k.weight",           w((32, 256)),    30),
        ("blk.0.attn_v.weight",           w((32, 256)),    30),
        ("blk.0.attn_gate.weight",        w((32, 256)),    30),
        ("blk.0.attn_rel.weight",         w((32, 256)),    30),
        ("blk.0.attn_sink_proj.weight",   w((24, 256)),    30),  # real Inkling has 24 rows (24 % 16 != 0 -> Q8_0!)
        ("blk.0.attn_output.weight",      w((32, 256)),    30),
        ("blk.0.attn_q_clip.weight",      w((24, 128)),    0),
        ("blk.0.attn_rel_bias.weight",    w((1024, 16)),   0),
        ("blk.0.attn_rel_clip.weight",    w((24, 16)),     0),
        ("blk.0.attn_post_conv.weight",   w((256, 4)),     0),
        ("blk.0.ffn_post_conv.weight",    w((256, 4)),     0),
        ("blk.0.ffn_res_query.weight",    nrm(256),        0),
        ("blk.0.ffn_norm.weight",         nrm(256),        0),
        ("blk.0.ffn_gate_inp.weight",     w((16, 256)),    30),
        ("blk.0.ffn_gate_up_exps.weight", w((4, 32, 256)), 30),
        ("blk.0.ffn_down_exps.weight",    w((4, 32, 256)), 30),
        # --- Layer 5 (split-norm + real inkling2_loop loop_msg_query & loop_*_ctrl_* tensors!) ---
        ("blk.5.attn_q_inp_norm.weight",  nrm(256),        0),
        ("blk.5.attn_k_inp_norm.weight",  nrm(256),        0),
        ("blk.5.attn_v_inp_norm.weight",  nrm(256),        0),
        ("blk.5.attn_res_query.weight",   w((3, 256)),     0),
        ("blk.5.loop_msg_query.weight",   w((4, 256)),     0),  # dims=[256, 4] — real inkling2_loop tensor!
        ("blk.5.loop_q_ctrl_down.weight", w((64, 512)),    0),
        ("blk.5.loop_q_ctrl_gain.weight", w((256, 64)),    0),
        ("blk.5.loop_q_ctrl_forget.weight", w((256, 64)),  0),
        ("blk.5.loop_k_ctrl_down.weight", w((64, 512)),    0),
        ("blk.5.loop_k_ctrl_gain.weight", w((256, 64)),    0),
        ("blk.5.loop_k_ctrl_forget.weight", w((256, 64)),  0),
        ("blk.5.loop_v_ctrl_down.weight", w((64, 512)),    0),
        ("blk.5.loop_v_ctrl_gain.weight", w((256, 64)),    0),
        ("blk.5.loop_v_ctrl_forget.weight", w((256, 64)),  0),
        ("blk.5.loop_ffn_ctrl_down.weight", w((64, 512)),  0),
        ("blk.5.loop_ffn_ctrl_gain.weight", w((256, 64)),  0),
        ("blk.5.loop_ffn_ctrl_forget.weight", w((256, 64)), 0),
        ("blk.5.attn_q.weight",           w((32, 256)),    30),
        ("blk.5.attn_k.weight",           w((32, 256)),    30),
        ("blk.5.attn_v.weight",           w((32, 256)),    30),
        ("blk.5.attn_gate.weight",        w((32, 256)),    30),
        ("blk.5.attn_rel.weight",         w((32, 256)),    30),
        ("blk.5.attn_sink_proj.weight",   w((24, 256)),    30),  # real Inkling has 24 rows (24 % 16 != 0 -> Q8_0!)
        ("blk.5.attn_k_conv_proj.weight", w((16, 256)),    30),
        ("blk.5.attn_v_conv_proj.weight", w((16, 256)),    30),
        ("blk.5.attn_output.weight",      w((32, 256)),    30),
        ("blk.5.attn_q_clip.weight",      w((24, 128)),    0),
        ("blk.5.attn_rel_bias.weight",    w((1024, 16)),   0),
        ("blk.5.attn_rel_clip.weight",    w((24, 16)),     0),
        ("blk.5.attn_post_conv.weight",   w((256, 4)),     0),
        ("blk.5.ffn_post_conv.weight",    w((256, 4)),     0),
        ("blk.5.ffn_res_query.weight",    nrm(256),        0),
        ("blk.5.ffn_norm.weight",         nrm(256),        0),
        ("blk.5.ffn_gate_inp.weight",     w((16, 256)),    30),
        ("blk.5.ffn_gate_up_exps.weight", w((4, 32, 256)), 30),
        ("blk.5.ffn_down_exps.weight",    w((4, 32, 256)), 30),
    ]
    write_synthetic_bf16_gguf(src_gguf, "inkling2_loop", tensors)

    # Write distinct Hessians using exact collector_stem("inkling2_loop", layer, slot) names incl. attn_in_k / attn_in_v!
    hess_dir = sub / "hess_inkling"
    hess_dir.mkdir(exist_ok=True)
    for li in (0, 5):
        for slot in ("attn_in", "attn_in_k", "attn_in_v", "attn_output", "ffn_in", "ffn_down"):
            stem = collector_stem("inkling2_loop", li, slot)
            write_spd_hess_triu(hess_dir / f"{stem}.triu.f32", 256, rng)
    assert (hess_dir / "blk.0.attn_in_k.triu.f32").exists()
    assert (hess_dir / "blk.5.attn_in_v.triu.f32").exists()
    assert (hess_dir / "blk.5.ffn_gate_up_exps.triu.f32").exists()
    assert (hess_dir / "blk.5.ffn_down_exps.triu.f32").exists()

    # Old-style attn_in-only Hessian dir (simulates legacy hess_inkling2_1m_onpolicy with NO attn_in_k/v!)
    hess_old = sub / "hess_inkling_old_attn_in_only"
    hess_old.mkdir(exist_ok=True)
    for p_h in hess_dir.glob("*.triu.f32"):
        if ".attn_in_k." in p_h.name or ".attn_in_v." in p_h.name:
            continue
        shutil.copy2(p_h, hess_old / p_h.name)

    recipe_ink = {
        # Layer 0 (shared-norm)
        "blk.0.attn_q.weight":           "AIT4_U",
        "blk.0.attn_k.weight":           "AIT4_U",
        "blk.0.attn_v.weight":           "AIT4_U",
        "blk.0.attn_gate.weight":        "AIT4_U",
        "blk.0.attn_rel.weight":         "AIT4_U",
        "blk.0.attn_sink_proj.weight":   "Q8_0",
        "blk.0.attn_output.weight":      "AIT4_U",
        "blk.0.ffn_gate_inp.weight":     "Q8_0",
        "blk.0.ffn_gate_up_exps.weight": "AIT4_U",
        "blk.0.ffn_down_exps.weight":    "AIF25_V3",
        # Layer 5 (split-norm)
        "blk.5.attn_q.weight":           "AIT4_U",
        "blk.5.attn_k.weight":           "AIT4_U",
        "blk.5.attn_v.weight":           "AIT4_U",
        "blk.5.attn_gate.weight":        "AIT4_U",
        "blk.5.attn_rel.weight":         "AIT4_U",
        "blk.5.attn_sink_proj.weight":   "Q8_0",
        "blk.5.attn_k_conv_proj.weight": "AI65NL",
        "blk.5.attn_v_conv_proj.weight": "AI65NL",
        "blk.5.attn_output.weight":      "AIT4_U",
        "blk.5.ffn_gate_inp.weight":     "Q8_0",
        "blk.5.ffn_gate_up_exps.weight": "AIT4_U",
        "blk.5.ffn_down_exps.weight":    "AIF25_V3",
    }
    p_ink = sub / "recipe_ink.json"
    p_ink.write_text(json.dumps(recipe_ink, indent=2) + "\n")

    driver = str(TOOLS_DIR / "encode_v3_driver.py")
    base_cmd = [
        sys.executable, driver,
        "--bf16-gguf", str(src_gguf),
        "--enc-bin", enc_bin,
        "--lib-ggml", lib_ggml,
    ] + (["--cpu-only"] if cpu_only else [])

    # Negative check 1: U2 format on 3D expert tensor MUST fail preflight!
    bad_u2 = dict(recipe_ink, **{"blk.0.ffn_down_exps.weight": "AIT3_U2_512"})
    p_bad_u2 = sub / "recipe_bad_u2.json"
    p_bad_u2.write_text(json.dumps(bad_u2))
    assert_fails_with(
        base_cmd + ["--recipe-json", str(p_bad_u2), "--out-gguf", str(sub / "bad_u2.gguf"), "--preflight-only"],
        ["FORBIDDEN: U2 format", "3D expert tensor"],
        "u2_on_3d_expert",
    )

    # Negative check 2 (R3 B1): Legacy attn_in-only dir (no attn_in_k/v) on inkling2_loop MUST fail with MISSING HESSIAN!
    assert_fails_with(
        base_cmd + [
            "--recipe-json", str(p_ink),
            "--out-gguf", str(sub / "bad_old_dir.gguf"),
            "--hess-dir", str(hess_old),
            "--preflight-only",
        ],
        [
            "MISSING HESSIAN",
            "blk.0.attn_k.weight",
            "blk.5.attn_k.weight",
            "blk.5.attn_k_conv_proj.weight",
            "blk.5.attn_v.weight",
            "blk.5.attn_v_conv_proj.weight",
        ],
        "inkling2_loop_legacy_attn_in_only_dir_refused",
    )

    # Negative check 3 (R3 B1): Missing/empty general.architecture MUST be refused when --hess-dir is given!
    no_arch_gguf = sub / "synth_no_arch_bf16.gguf"
    write_synthetic_bf16_gguf(no_arch_gguf, "", [("blk.0.attn_k.weight", w((32, 256)), 30)])
    p_na = sub / "recipe_no_arch.json"
    p_na.write_text(json.dumps({"blk.0.attn_k.weight": "AIT4_U"}))
    assert_fails_with(
        [str(no_arch_gguf) if x == str(src_gguf) else x for x in base_cmd] + [
            "--recipe-json", str(p_na),
            "--out-gguf", str(sub / "bad_no_arch.gguf"),
            "--hess-dir", str(hess_dir),
            "--preflight-only",
        ],
        ["missing general.architecture"],
        "empty_arch_with_hess_dir_refused",
    )

    # Positive check: full Inkling 2-layer encode with distinct Q/K/V Hessians + --enable-pis (shared + split norms!)
    out_ink = sub / "out_inkling_2layer.gguf"
    r = subprocess.run(
        base_cmd + [
            "--recipe-json", str(p_ink),
            "--out-gguf", str(out_ink),
            "--work-dir", str(sub / "spool_ink"),
            "--hess-dir", str(hess_dir),
            "--enable-pis",
            "--refine-passes", "1",
        ],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Inkling 2-Layer E2E FAILED rc={r.returncode}:\n{r.stdout}\n{r.stderr}")

    # Verify GGUFReader reads 3D expert shapes + 100% fullH + DISTINCT Q/K/V Hessian paths & SHA256s in .meta.json!
    reader = gguf.GGUFReader(str(out_ink))
    tmap = {t.name: (list(t.shape), int(t.tensor_type)) for t in reader.tensors}
    assert tmap["blk.0.ffn_gate_up_exps.weight"] == ([256, 32, 4], 117)
    assert tmap["blk.5.ffn_down_exps.weight"] == ([256, 32, 4], 155)
    owned = list((sub / "spool_ink").glob(".ai4_v3_enc_run_*"))[0]
    meta_by_name = {}
    for mp in (owned / "shards").glob("*.meta.json"):
        md = json.loads(mp.read_text())
        assert md["actual_htag"] == "fullH", f"Inkling tensor {md['name']} did not use fullH: {md['actual_htag']}"
        meta_by_name[md["name"]] = md

    for li in (0, 5):
        hp_q = Path(meta_by_name[f"blk.{li}.attn_q.weight"]["hess_path_real"]).name
        hp_k = Path(meta_by_name[f"blk.{li}.attn_k.weight"]["hess_path_real"]).name
        hp_v = Path(meta_by_name[f"blk.{li}.attn_v.weight"]["hess_path_real"]).name
        assert hp_q == f"blk.{li}.attn_in.triu.f32", f"Unexpected Q hessian: {hp_q}"
        assert hp_k == f"blk.{li}.attn_in_k.triu.f32", f"Unexpected K hessian: {hp_k}"
        assert hp_v == f"blk.{li}.attn_in_v.triu.f32", f"Unexpected V hessian: {hp_v}"
        shas = {
            meta_by_name[f"blk.{li}.attn_q.weight"]["hess_sha256"],
            meta_by_name[f"blk.{li}.attn_k.weight"]["hess_sha256"],
            meta_by_name[f"blk.{li}.attn_v.weight"]["hess_sha256"],
        }
        assert len(shas) == 3, f"Expected 3 distinct Q/K/V Hessian SHA256s on blk.{li}, got {shas}"
    assert Path(meta_by_name["blk.5.attn_k_conv_proj.weight"]["hess_path_real"]).name == "blk.5.attn_in_k.triu.f32"
    assert Path(meta_by_name["blk.5.attn_v_conv_proj.weight"]["hess_path_real"]).name == "blk.5.attn_in_v.triu.f32"
    print("  [PASS] Inkling 2 Mini shared-norm + split-norm + distinct attn_in/k/v Hessians + 3D experts + PIS verified.", flush=True)


def check_cli_guards_chunk32k_and_parity(
    enc_bin: str,
    lib_ggml: str,
    run_dir: Path,
    gpu_mode: bool,
) -> None:
    print("[M10-5] Running CLI guards, >32,768-row driver chunking test, and realistic shape checks...", flush=True)
    sub = run_dir / "parity"
    sub.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    lib_dir = str(Path(lib_ggml).resolve().parent)
    env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    # 1. CLI zero-weight guard: --no-verify --no-auto-damp with non-PSD Hessian (-I) -> rc=3, no file written
    bad_w = sub / "bad_h_w.f32"
    bad_h = sub / "bad_h.f64.bin"
    bad_o = sub / "bad_h_out.bin"
    bad_o.unlink(missing_ok=True)
    np.ones((16, 256), dtype=np.float32).tofile(bad_w)
    (-np.eye(256, dtype=np.float64)).tofile(bad_h)
    r_bad = subprocess.run([
        enc_bin, "--cpu-only", "--in", str(bad_w), "--out", str(bad_o),
        "--M", "16", "--K", "256", "--fmt", "ait5_u",
        "--hess", str(bad_h), "--no-verify", "--no-auto-damp",
    ], capture_output=True, text=True, env=env)
    assert r_bad.returncode == 3 and not bad_o.exists() and "refusing to write zero weights" in r_bad.stderr
    print("  [PASS] CLI zero-weight guard refused failed Hessian plan (rc=3, no file written).", flush=True)

    # 2. CLI oversized Hessian file guard: exact file size check in read_file_exact
    big_h = sub / "oversized.triu.f32"
    n_triu = 256 * 257 // 2
    np.ones(n_triu + 4, dtype=np.float32).tofile(big_h)  # +16 extra garbage bytes!
    r_big = subprocess.run([
        enc_bin, "--cpu-only", "--in", str(bad_w), "--out", str(bad_o),
        "--M", "16", "--K", "256", "--fmt", "ait5_u", "--hess-triu", str(big_h),
    ], capture_output=True, text=True, env=env)
    assert r_big.returncode == 2 and "size mismatch" in r_big.stderr
    print("  [PASS] CLI exact-size guard rejected oversized Hessian file (rc=2).", flush=True)

    # 3. Driver chunking above 32,768 rows (M=33,024 x K=128 = 2,064 slabs, default --max-chunk-rows 32768 -> 2 chunks!)
    rng = np.random.default_rng(777)
    big_src = sub / "synth_33024_bf16.gguf"
    W_big = (rng.standard_normal((33024, 128)) * 0.04).astype(np.float32)
    write_synthetic_bf16_gguf(big_src, "llama", [("output.weight", W_big, 30)])
    p_big_rec = sub / "recipe_33024.json"
    p_big_rec.write_text(json.dumps({"output.weight": "AI65NL"}))
    big_out = sub / "out_33024_ai65nl.gguf"
    big_spool = sub / "spool_33024"
    r_big_drv = subprocess.run([
        sys.executable, str(TOOLS_DIR / "encode_v3_driver.py"),
        "--bf16-gguf", str(big_src),
        "--recipe-json", str(p_big_rec),
        "--out-gguf", str(big_out),
        "--work-dir", str(big_spool),
        "--enc-bin", enc_bin,
        "--lib-ggml", lib_ggml,
    ] + ([] if gpu_mode else ["--cpu-only"]), capture_output=True, text=True)
    if r_big_drv.returncode != 0:
        raise RuntimeError(f">32K chunking driver test FAILED:\n{r_big_drv.stdout}\n{r_big_drv.stderr}")
    assert "(2x16-slab chunks)" in r_big_drv.stdout and "2,064 slabs" in r_big_drv.stdout, (
        f"Expected 2 chunks and 2,064 slabs verified:\n{r_big_drv.stdout}"
    )
    print("  [PASS] Driver >32,768-row chunking (33,024x128 AI65NL, 2 chunks, 100% 2,064-slab verify) passed.", flush=True)

    # 4. GPU parity-check (if --gpu) OR realistic CPU 512x5120 check
    if gpu_mode:
        for M, K in [(512, 5120), (33024, 5120)]:
            r = subprocess.run([enc_bin, "--parity-check", "--M", str(M), "--K", str(K)], capture_output=True, text=True, env=env)
            print(r.stdout.strip(), flush=True)
            if r.returncode != 0:
                raise RuntimeError(f"--parity-check M={M} K={K} FAILED:\n{r.stderr}")
        print("  [PASS] GPU vs CPU --parity-check passed at M=512 K=5120 and M=33024 K=5120.", flush=True)
    else:
        M, K = 512, 5120
        in_p = sub / f"w_{M}x{K}.f32"
        out_p = sub / f"out_{M}x{K}.bin"
        W = (rng.standard_normal((M, K)) * 0.03).astype(np.float32)
        W.tofile(in_p)
        for fmt in ("aif25_v3", "ait5_u", "ai65nl", "q8_0"):
            min_cos = drv.PER_FORMAT_MIN_COS[fmt.upper()]
            t0 = time.time()
            r = subprocess.run([
                enc_bin, "--cpu-only", "--in", str(in_p), "--out", str(out_p),
                "--M", str(M), "--K", str(K), "--fmt", fmt, "--refine-passes", "1",
                "--min-cos", str(min_cos),
            ], capture_output=True, text=True, env=env)
            if r.returncode != 0:
                raise RuntimeError(f"CPU encode {fmt} {M}x{K} FAILED:\n{r.stdout}\n{r.stderr}")
            print(f"  [PASS] {fmt:10s} {M:5d}x{K} ({time.time() - t0:.2f}s): {r.stdout.strip()}", flush=True)
        in_p.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)


def main() -> int:
    if not __debug__:
        raise RuntimeError("REFUSING to run M10 gate under python -O (assert statements are stripped!)")
    ap = argparse.ArgumentParser(description="M10 Format Finalization Parity & E2E Gate")
    ap.add_argument("--enc-bin", required=True, help="Path to ai4-v3-encode binary")
    ap.add_argument("--lib-ggml", required=True, help="Path to libggml-base.so")
    ap.add_argument("--work-dir", required=True, help="Existing parent directory (owned temp subdir created inside; parent NEVER deleted)")
    ap.add_argument("--gpu", action="store_true", help="Enable GPU parity-check (run ONLY on dedicated GPU job!)")
    args = ap.parse_args()
    print(f"[M10_GATE_CMD] {' '.join(sys.argv)}", flush=True)

    work_parent = Path(args.work_dir).resolve()
    work_parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=".m10_gate_owned_", dir=str(work_parent)))
    marker = run_dir / ".m10_gate_owned.marker"
    marker.write_text("owned by run_v3_parity_and_e2e_gate.py\n")

    t0 = time.time()
    passed = False
    try:
        check_gguf_py_constants()
        check_alloc_and_collector(run_dir)
        check_qwen35_2layer_e2e(args.enc_bin, args.lib_ggml, run_dir, cpu_only=(not args.gpu))
        check_inkling_3d_experts_e2e(args.enc_bin, args.lib_ggml, run_dir, cpu_only=(not args.gpu))
        check_cli_guards_chunk32k_and_parity(args.enc_bin, args.lib_ggml, run_dir, gpu_mode=args.gpu)
        passed = True
    finally:
        if passed and marker.is_file():
            shutil.rmtree(run_dir)
        elif not passed:
            print(f"[M10_GATE_FAIL] Preserving failed gate evidence directory: {run_dir}", file=sys.stderr, flush=True)
    print(f"[M10_GATE_PASS] All checks passed cleanly in {time.time() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
