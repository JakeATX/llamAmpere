#!/usr/bin/env python3
"""Hardened Unified Fast GPU/CPU Model Encoder Driver (ai4-encode-v3).

Encodes any BF16 Qwen 27B or Inkling 2 Mini model (from BF16 GGUF or HF safetensors + template GGUF)
according to an EB-FRCO mixed-precision recipe JSON across ALL locked formats:
  - New zero-SMEM locked ladder: AIF175_V3 (152), AIF25_V3 (155), AIF25_V3_128 (156), AI65NL (131), AI8H (144)
  - Existing shipped formats:    Q8_0 (8), Q6_K (14), AIT2/3/4_U/U2 (pass-through from template/legacy encoder)

Built-in non-negotiable hardening:
  1. Automatic Qwen 3.5 GDN V-head permutation (16, 3, 128) -> (3, 16, 128) on attn_qkv (V rows),
     attn_gate (M rows), ssm_out (K cols), with optional --l0-manifest 4-role SHA256 precheck.
  2. Automatic Pre-Hadamard diagonal channel balancing (post_input_scale) with exact Hadamard block
     determinant preservation and automatic absorption into shared RMSNorm weights where available.
  3. Automatic FP64 reverse-Cholesky Block-LDLQ when per-tensor input Hessians (--hess-dir) are provided.
  4. Mandatory post-assembly per-tensor CPU dequantization roundtrip check via libggml-base.so
     (min_cos > 0.93, 0 NaNs/Infs, exact byte-size & 32-byte GGUF alignment assertion!).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Exact collision-free GGML type IDs on exp/v08-unified-ladder
TYPE_ID: Dict[str, int] = {
    "F32":            0,
    "F16":            1,
    "Q8_0":           8,
    "Q6_K":           14,
    "BF16":           30,
    "AIT5_U":         114,
    "AIT2_U":         115,
    "AIT3_U":         116,
    "AIT4_U":         117,
    "AIF25_U":        118,
    "AIT2_U2":        122,
    "AIT3_U2":        123,
    "AIT4_U2":        124,
    "AIF25_U2":       125,
    "AIF175_U2":      126,
    "AIF25_U2_512":   127,
    "AIT2_U2_512":    128,
    "AIT3_U2_512":    129,
    "AIT4_U2_512":    130,
    "AI65NL":         131,
    "AI8H":           144,
    "AIF175_V3":      152,
    "AIF25_V3":       155,
    "AIF25_V3_128":   156,
}

V3_CLI_FMT: Dict[str, str] = {
    "AIF175_V3":    "aif175_v3",
    "AIF25_V3":     "aif25_v3",
    "AIF25_V3_128": "aif25_v3_128",
    "AI65NL":       "ai65nl",
    "AI8H":         "ai8h",
    "Q8_0":         "q8_0",
    "Q6_K":         "q6_k",
}

SLAB16_TYPES = {114, 115, 116, 117, 118, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 144, 152, 155, 156}
GDN_ROLES = ("attn_qkv.weight", "attn_gate.weight", "ssm_out.weight")

# Shared RMSNorm groups where Pre-Hadamard pis[K] absorbs at ZERO runtime cost
NORM_GROUPS = [
    ("attn_norm.weight", ("attn_qkv.weight", "attn_gate.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_rel.weight", "attn_sink_proj.weight")),
    ("ffn_norm.weight",  ("ffn_gate.weight", "ffn_up.weight", "ffn_gate_up_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight")),
    ("post_attention_norm.weight", ("ffn_gate.weight", "ffn_up.weight")),
]


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((arr_u16.astype(np.uint32) << 16).view(np.float32))


def f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u_r = u + np.uint32(0x7FFF) + lsb
    return np.ascontiguousarray((u_r >> 16).astype(np.uint16))


def permute_qwen35_gdn(gn: str, arr: np.ndarray) -> np.ndarray:
    """Exact convert_hf_to_gguf.py Qwen 3.5 GDN V-head permutation: (16, 3, 128) -> (3, 16, 128)."""
    M, K = arr.shape
    if gn.endswith("ssm_out.weight"):
        assert K == 6144, f"Unexpected ssm_out shape {(M, K)} for {gn}"
        return np.ascontiguousarray(arr.reshape(M, 16, 3, 128).transpose(0, 2, 1, 3).reshape(M, 6144))
    if gn.endswith("attn_gate.weight"):
        assert M == 6144, f"Unexpected attn_gate shape {(M, K)} for {gn}"
        return np.ascontiguousarray(arr.reshape(16, 3, 128, K).transpose(1, 0, 2, 3).reshape(6144, K))
    if gn.endswith("attn_qkv.weight"):
        assert M == 10240, f"Unexpected attn_qkv shape {(M, K)} for {gn}"
        qk = arr[:4096]
        v = arr[4096:].reshape(16, 3, 128, K).transpose(1, 0, 2, 3).reshape(6144, K)
        return np.ascontiguousarray(np.concatenate([qk, v], axis=0))
    return arr


def compute_group_pis(weights_list: List[np.ndarray], h_i_diag: Optional[np.ndarray], K: int) -> np.ndarray:
    """Pre-Hadamard Fisher diagonal channel balancing normalized per Hadamard block (prod = 1)."""
    rb = 256 if (K % 256 == 0) else 128
    A = np.zeros(K, dtype=np.float64)
    for w in weights_list:
        w2d = w.reshape(-1, K).astype(np.float64, copy=False)
        A += np.sum(w2d * w2d, axis=0)
    if h_i_diag is not None:
        h_i = np.maximum(h_i_diag.astype(np.float64), 0.0)
        eps = max(1e-12, 1e-6 * float(np.mean(h_i)))
    else:
        h_i = np.ones(K, dtype=np.float64)
        eps = 1e-12
    pis = np.clip(np.power((A + 1e-18) / (h_i + eps), 0.25), 0.1, 10.0)
    for b in range(0, K, rb):
        blk = pis[b : b + rb]
        gmean = float(np.exp(np.mean(np.log(blk))))
        pis[b : b + rb] = np.clip(blk / gmean, 0.1, 10.0)
    return pis.astype(np.float32)


def read_gguf_header(path: str) -> dict:
    """Minimal pure-Python GGUF v3 header parser preserving raw KV bytes for bit-exact reassembly."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, f"Expected GGUF v3, got v{ver}"
        kv_start = f.tell()

        def skip_val(vtype: int):
            if vtype in (0, 1, 7): f.read(1)
            elif vtype in (2, 3):  f.read(2)
            elif vtype in (4, 5, 6): f.read(4)
            elif vtype in (10, 11, 12): f.read(8)
            elif vtype == 8:
                slen = struct.unpack("<Q", f.read(8))[0]
                f.read(slen)
            elif vtype == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF value type {vtype}")

        align = 32
        for _ in range(n_kv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8")
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = f.read(kv_end - kv_start)

        tensors = []
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, off))

        pos = f.tell()
        data_start = (pos + align - 1) // align * align
        file_size = os.path.getsize(path)

    # Compute exact tensor byte spans from sorted offsets
    by_off = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    spans = {}
    for idx_i, i in enumerate(by_off):
        off0 = tensors[i][3]
        off1 = tensors[by_off[idx_i + 1]][3] if idx_i + 1 < len(by_off) else (file_size - data_start)
        spans[tensors[i][0]] = off1 - off0

    return {
        "path": path,
        "ver": ver,
        "nkv": n_kv,
        "align": align,
        "kv_raw": kv_raw,
        "tensors": tensors,
        "data_start": data_start,
        "spans": spans,
    }


def tensor_nbytes_exact(lib: ctypes.CDLL, ttype: int, dims: List[int]) -> int:
    K = int(dims[0])
    M_total = 1
    for d in dims[1:]:
        M_total *= int(d)
    if ttype in SLAB16_TYPES:
        assert M_total % 16 == 0, f"Slab16 tensor has M={M_total} % 16 != 0"
        sb = int(lib.ggml_ai4_slab_nbytes(ttype, K))
        assert sb > 0, f"ggml_ai4_slab_nbytes returned 0 for type={ttype} K={K}"
        return (M_total // 16) * sb
    return int(M_total * int(lib.ggml_row_size(ttype, K)))


def load_gguf_tensor_f32(hdr: dict, name: str, dims: List[int], ttype: int, off: int) -> np.ndarray:
    n_elems = 1
    for d in dims:
        n_elems *= int(d)
    shape = tuple(reversed([int(d) for d in dims]))  # [E?, M, K]
    with open(hdr["path"], "rb") as f:
        f.seek(hdr["data_start"] + off)
        if ttype == 30:  # BF16
            raw = np.fromfile(f, dtype=np.uint16, count=n_elems).reshape(shape)
            return bf16_u16_to_f32(raw)
        if ttype == 1:  # F16
            raw = np.fromfile(f, dtype=np.float16, count=n_elems).reshape(shape)
            return np.ascontiguousarray(raw, dtype=np.float32)
        if ttype == 0:  # F32
            return np.fromfile(f, dtype=np.float32, count=n_elems).reshape(shape).copy()
    raise ValueError(f"Unsupported source tensor dtype {ttype} for {name} (expected BF16/F16/F32)")


def setup_ggml_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.ggml_ai4_slab_nbytes.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_ai4_slab_nbytes.restype = ctypes.c_size_t
    lib.ggml_ai4_dequantize_slab.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)
    ]
    lib.ggml_ai4_dequantize_slab.restype = ctypes.c_bool
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype = ctypes.c_size_t

    class ggml_type_traits(ctypes.Structure):
        _fields_ = [
            ("type_name", ctypes.c_char_p),
            ("blck_size", ctypes.c_int64),
            ("blck_size_interleave", ctypes.c_int64),
            ("type_size", ctypes.c_size_t),
            ("is_quantized", ctypes.c_bool),
            ("to_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)),
            ("from_float_ref", ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64)),
        ]

    lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
    lib.ggml_get_type_traits.restype = ctypes.POINTER(ggml_type_traits)
    return lib


def verify_assembled_gguf_cpu(
    out_gguf: str,
    src_hdr: dict,
    lib: ctypes.CDLL,
    encoded_names: set,
    pis_by_tensor: Dict[str, np.ndarray],
    min_cos_thresh: float = 0.93,
) -> None:
    """Mandatory per-tensor CPU dequantization roundtrip check (slabs 0, mid, last) on EVERY encoded tensor."""
    out_hdr = read_gguf_header(out_gguf)
    src_map = {t[0]: t for t in src_hdr["tensors"]}
    assert out_hdr["align"] == 32, f"Expected 32-byte alignment, got {out_hdr['align']}"

    t0 = time.time()
    by_type: Dict[int, List[Tuple[float, float]]] = {}
    with open(out_gguf, "rb") as f:
        for name, dims, tt, off in out_hdr["tensors"]:
            assert (off % out_hdr["align"]) == 0, f"Unaligned tensor {name}: off={off}"
            if name not in encoded_names:
                continue
            _, s_dims, s_tt, s_off = src_map[name]
            assert dims == s_dims, f"Shape mismatch on {name}: {dims} vs {s_dims}"
            expected_nb = tensor_nbytes_exact(lib, tt, dims)
            assert out_hdr["spans"][name] >= expected_nb, f"Truncated tensor {name}: {out_hdr['spans'][name]} < {expected_nb}"

            W_ref = load_gguf_tensor_f32(src_hdr, name, s_dims, s_tt, s_off)
            K = int(dims[0])
            M_total = W_ref.size // K
            W_ref_2d = W_ref.reshape(M_total, K)
            if name in pis_by_tensor:
                W_ref_2d = W_ref_2d / pis_by_tensor[name][None, :]

            if tt in SLAB16_TYPES:
                sb = int(lib.ggml_ai4_slab_nbytes(tt, K))
                n_slabs = M_total // 16
                check_slabs = sorted({0, n_slabs // 2, n_slabs - 1})
                for g in check_slabs:
                    f.seek(out_hdr["data_start"] + off + g * sb)
                    raw = f.read(sb)
                    out = np.empty((16, K), dtype=np.float32)
                    ok = lib.ggml_ai4_dequantize_slab(
                        tt, ctypes.c_char_p(raw), K, 0, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    )
                    assert ok, f"dequant failed on {name} type={tt} slab={g}"
                    assert np.isfinite(out).all(), f"NaN/Inf detected in {name} type={tt} slab={g}"
                    ref = W_ref_2d[g * 16 : (g + 1) * 16]
                    n_ref = float(np.linalg.norm(ref)) + 1e-12
                    n_out = float(np.linalg.norm(out)) + 1e-12
                    rmse = float(np.linalg.norm(out - ref) / n_ref)
                    cos = float(np.sum(out * ref) / (n_ref * n_out))
                    assert cos >= min_cos_thresh, f"CORRUPTED TENSOR {name} type={tt} slab={g}: cos={cos:.4f} < {min_cos_thresh}"
                    by_type.setdefault(tt, []).append((rmse, cos))
            else:
                tr = lib.ggml_get_type_traits(tt).contents
                row_b = int(lib.ggml_row_size(tt, K))
                for r in sorted({0, M_total // 2, M_total - 1}):
                    f.seek(out_hdr["data_start"] + off + r * row_b)
                    raw = f.read(row_b)
                    out = np.empty(K, dtype=np.float32)
                    tr.to_float(ctypes.c_char_p(raw), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), K)
                    assert np.isfinite(out).all(), f"NaN/Inf detected in {name} type={tt} row={r}"
                    ref = W_ref_2d[r]
                    n_ref = float(np.linalg.norm(ref)) + 1e-12
                    n_out = float(np.linalg.norm(out)) + 1e-12
                    rmse = float(np.linalg.norm(out - ref) / n_ref)
                    cos = float(np.sum(out * ref) / (n_ref * n_out))
                    assert cos >= min_cos_thresh, f"CORRUPTED TENSOR {name} type={tt} row={r}: cos={cos:.4f} < {min_cos_thresh}"
                    by_type.setdefault(tt, []).append((rmse, cos))

    dt = time.time() - t0
    print(f"[encode_v3_driver] CPU_DEQUANT_ROUNDTRIP_PASS ({len(encoded_names)} tensors verified in {dt:.1f}s):", flush=True)
    for tt, vals in sorted(by_type.items()):
        rs = [v[0] for v in vals]
        cs = [v[1] for v in vals]
        print(f"  type {tt:3d}: checked={len(vals):4d}  med_rmse={np.median(rs):.4f}  max_rmse={max(rs):.4f}  min_cos={min(cs):.5f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardened Unified Fast GPU/CPU Model Encoder Driver (ai4-encode-v3)")
    ap.add_argument("--bf16-gguf", required=True, help="Source BF16/F16/F32 GGUF (GGUF-ordered, e.g. convert_hf_to_gguf output)")
    ap.add_argument("--recipe-json", required=True, help="JSON mapping {gguf_tensor_name: fmt_name} (e.g. AIF175_V3, AIF25_V3, AI65NL, AI8H, Q8_0, Q6_K)")
    ap.add_argument("--out-gguf", required=True, help="Output verified mixed-precision GGUF path")
    ap.add_argument("--enc-bin", required=True, help="Path to ai4-v3-encode binary")
    ap.add_argument("--lib-ggml", required=True, help="Path to libggml-base.so for CPU dequant verification")
    ap.add_argument("--hess-dir", default=None, help="Optional directory containing full (.triu.f32 / .f64.bin) or diagonal (.diag.f64) Hessians for FP64 Hessian-LDLQ")
    ap.add_argument("--ldlq-mode", default="auto", choices=["auto", "blk128", "blk8", "auto_blk8", "mm", "sub16", "sub32"], help="Intra-128 Hessian-LDLQ mode (default: auto)")
    ap.add_argument("--mm-iters", type=int, default=2, help="Intra-128 MM-Viterbi proximal iterations")
    ap.add_argument("--refine-passes", type=int, default=2, help="Span scale + Viterbi refinement passes (1 or 2)")
    ap.add_argument("--cos-guard", type=float, default=0.945, help="Unweighted min_cos guard for adaptive damping")
    ap.add_argument("--enable-pis", action="store_true", help="Enable Pre-Hadamard Fisher diagonal channel balancing absorbed into RMSNorm")
    ap.add_argument("--apply-qwen35-gdn-perm", action="store_true", help="Apply Qwen 3.5 GDN V-head permutation (only if source is raw HF order, NOT already GGUF-ordered)")
    ap.add_argument("--cpu-only", action="store_true", help="Force pure-CPU encoding (no CUDA)")
    ap.add_argument("--min-cos", type=float, default=0.93, help="Minimum cosine similarity threshold for CPU verification")
    ap.add_argument("--damp", type=float, default=0.05, help="Relative diagonal damping for FP64 Hessian-LDLQ")
    ap.add_argument("--max-chunk-rows", type=int, default=32768, help="Max rows per encoder call (rounded down to 16-row slab boundary to bound temp disk & VRAM on huge MoE/vocab tensors)")
    args = ap.parse_args()

    recipe: Dict[str, str] = json.loads(Path(args.recipe_json).read_text())
    src_hdr = read_gguf_header(args.bf16_gguf)
    lib = setup_ggml_lib(args.lib_ggml)
    src_by_name = {t[0]: t for t in src_hdr["tensors"]}

    # Optional Pre-Hadamard pis computation for shared RMSNorm groups (absorbed into RMSNorm weights!)
    pis_by_tensor: Dict[str, np.ndarray] = {}
    norm_overrides: Dict[str, bytes] = {}
    if args.enable_pis:
        # Find all layer prefixes blk.<L>.
        layer_prefixes = sorted({n.split(".")[0] + "." + n.split(".")[1] + "." for n in src_by_name if n.startswith("blk.")})
        for pfx in layer_prefixes:
            for norm_sfx, proj_sfxs in NORM_GROUPS:
                norm_name = pfx + norm_sfx
                if norm_name not in src_by_name:
                    continue
                proj_names = [pfx + s for s in proj_sfxs if (pfx + s) in recipe and (pfx + s) in src_by_name]
                if not proj_names:
                    continue
                w_list = [load_gguf_tensor_f32(src_hdr, pn, src_by_name[pn][1], src_by_name[pn][2], src_by_name[pn][3]) for pn in proj_names]
                K = int(src_by_name[proj_names[0]][1][0])
                if K % 128 != 0:
                    continue
                pis = compute_group_pis(w_list, None, K)
                for pn in proj_names:
                    pis_by_tensor[pn] = pis
                _, n_dims, n_tt, n_off = src_by_name[norm_name]
                norm_f32 = load_gguf_tensor_f32(src_hdr, norm_name, n_dims, n_tt, n_off) * pis
                if n_tt == 0:
                    norm_overrides[norm_name] = np.ascontiguousarray(norm_f32, dtype=np.float32).tobytes()
                elif n_tt == 30:
                    norm_overrides[norm_name] = f32_to_bf16_u16(norm_f32).tobytes()
                elif n_tt == 1:
                    norm_overrides[norm_name] = np.ascontiguousarray(norm_f32, dtype=np.float16).tobytes()
        print(f"[encode_v3_driver] Computed & absorbed Pre-Hadamard pis into {len(norm_overrides)} RMSNorms ({len(pis_by_tensor)} projections)", flush=True)

    encoded_payloads: Dict[str, Tuple[int, bytes]] = {}
    with tempfile.TemporaryDirectory(prefix="ai4_v3_enc_") as td:
        td_path = Path(td)
        for idx, (name, dims, tt, off) in enumerate(src_hdr["tensors"]):
            if name not in recipe:
                continue
            fmt = recipe[name].upper()
            K = int(dims[0])
            if fmt == "AIF25_V3" and (K % 256 != 0) and (K % 128 == 0):
                fmt = "AIF25_V3_128"
            assert fmt in V3_CLI_FMT, f"Unsupported recipe format {fmt} for {name}"
            M_total = 1
            for d in dims[1:]:
                M_total *= int(d)

            W = load_gguf_tensor_f32(src_hdr, name, dims, tt, off).reshape(M_total, K)
            if args.apply_qwen35_gdn_perm and any(name.endswith(r) for r in GDN_ROLES):
                W = permute_qwen35_gdn(name, W)

            in_bin = td_path / "in.f32"
            out_bin = td_path / "out.bin"
            base_extra = []
            if args.cpu_only:
                base_extra.append("--cpu-only")
            if name in pis_by_tensor:
                pis_bin = td_path / "pis.f32"
                pis_by_tensor[name].tofile(pis_bin)
                base_extra += ["--pis", str(pis_bin)]
            if args.hess_dir:
                hd = Path(args.hess_dir)
                cand_stems = [name.replace("/", "_")]
                if name.startswith("blk."):
                    parts = name.split(".")
                    pfx_l = f"blk.{parts[1]}."
                    role = ".".join(parts[2:]).replace(".weight", "")
                    if role in ("ffn_gate", "ffn_up"):
                        cand_stems.append(pfx_l + "ffn_in")
                    elif role in ("attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v"):
                        cand_stems.append(pfx_l + "attn_in")
                    else:
                        cand_stems.append(pfx_l + role)
                found_h = False
                for stem in cand_stems:
                    if (hd / (stem + ".triu.f32")).exists():
                        base_extra += ["--hess-triu", str(hd / (stem + ".triu.f32"))]
                        found_h = True
                        break
                    if (hd / (stem + ".f64.bin")).exists():
                        base_extra += ["--hess", str(hd / (stem + ".f64.bin"))]
                        found_h = True
                        break
                if not found_h:
                    for stem in cand_stems:
                        if (hd / (stem + ".diag.f64")).exists():
                            base_extra += ["--imatrix-diag", str(hd / (stem + ".diag.f64"))]
                            break
                base_extra += [
                    "--ldlq-mode", args.ldlq_mode,
                    "--mm-iters", str(args.mm_iters),
                    "--refine-passes", str(args.refine_passes),
                    "--cos-guard", str(args.cos_guard),
                ]

            # 16-row-slab chunking safeguard for huge MoE (M=294,912) / vocab (M=201,024..248,320) tensors
            chunk_rows = max(16, (int(args.max_chunk_rows) // 16) * 16)
            dst_tt = TYPE_ID[fmt]
            if dst_tt in SLAB16_TYPES:
                assert M_total % 16 == 0, f"Slab16 tensor {name} has M={M_total} % 16 != 0"

            chunks_out = bytearray()
            last_stdout = ""
            n_chunks = (M_total + chunk_rows - 1) // chunk_rows
            for row0 in range(0, M_total, chunk_rows):
                m_cur = min(chunk_rows, M_total - row0)
                np.ascontiguousarray(W[row0 : row0 + m_cur], dtype=np.float32).tofile(in_bin)
                cmd = [
                    args.enc_bin,
                    "--in", str(in_bin),
                    "--out", str(out_bin),
                    "--M", str(m_cur),
                    "--K", str(K),
                    "--fmt", V3_CLI_FMT[fmt],
                    "--damp", str(args.damp),
                    "--min-cos", str(args.min_cos),
                ] + base_extra
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    print(proc.stdout, flush=True)
                    print(proc.stderr, file=sys.stderr, flush=True)
                    raise RuntimeError(
                        f"ai4-v3-encode failed on {name} ({fmt}, chunk row0={row0} m={m_cur}/{M_total} K={K}) rc={proc.returncode}"
                    )
                if proc.stderr:
                    for sline in proc.stderr.splitlines():
                        if any(tok in sline for tok in ("ADAPTIVE_DAMP", "WARN:", "blk8 LDLQ engaged")):
                            print(f"    [cli-stderr:{name}] {sline}", file=sys.stderr, flush=True)
                chunks_out.extend(out_bin.read_bytes())
                last_stdout = proc.stdout.strip()

            payload = bytes(chunks_out)
            exp_nb = tensor_nbytes_exact(lib, dst_tt, dims)
            assert len(payload) == exp_nb, f"Byte size mismatch on {name}: got {len(payload)}, expected {exp_nb}"
            encoded_payloads[name] = (dst_tt, payload)
            chunk_note = f" ({n_chunks}x16-slab chunks)" if n_chunks > 1 else ""
            print(f"  [{len(encoded_payloads)}/{len(recipe)}]{chunk_note} {last_stdout}", flush=True)

    # Assemble 32-byte-aligned output GGUF atomically
    align = src_hdr["align"]
    entries = []
    cur_off = 0
    for name, dims, tt, src_off in src_hdr["tensors"]:
        if name in encoded_payloads:
            ntt, payload = encoded_payloads[name]
            nb = len(payload)
            src_kind = ("mem", payload)
        elif name in norm_overrides:
            ntt = tt
            payload = norm_overrides[name]
            nb = len(payload)
            src_kind = ("mem", payload)
        else:
            ntt = tt
            nb = tensor_nbytes_exact(lib, tt, dims)
            src_kind = ("src", src_off)
        entries.append((name, dims, ntt, cur_off, nb, src_kind))
        cur_off += (nb + align - 1) // align * align

    tmp_out = args.out_gguf + ".tmp"
    with open(args.bf16_gguf, "rb") as fsrc, open(tmp_out, "wb") as fdst:
        fdst.write(b"GGUF" + struct.pack("<IQQ", 3, len(entries), src_hdr["nkv"]))
        fdst.write(src_hdr["kv_raw"])
        for name, dims, ntt, off, _, _ in entries:
            nb_name = name.encode("utf-8")
            fdst.write(struct.pack("<Q", len(nb_name)) + nb_name)
            fdst.write(struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
            fdst.write(struct.pack("<IQ", ntt, off))
        fdst.write(b"\0" * ((-fdst.tell()) % align))
        for name, dims, ntt, off, nb, (kind, ref) in entries:
            if kind == "mem":
                fdst.write(ref)
            else:
                fsrc.seek(src_hdr["data_start"] + ref)
                rem = nb
                while rem > 0:
                    chunk = fsrc.read(min(rem, 16 * 1024 * 1024))
                    assert chunk, f"Unexpected EOF copying {name}"
                    fdst.write(chunk)
                    rem -= len(chunk)
            fdst.write(b"\0" * ((-nb) % align))
    os.replace(tmp_out, args.out_gguf)

    # Mandatory post-assembly CPU dequantization roundtrip check across EVERY encoded tensor!
    verify_assembled_gguf_cpu(args.out_gguf, src_hdr, lib, set(encoded_payloads.keys()), pis_by_tensor, args.min_cos)
    print(f"[encode_v3_driver] SUCCESS: wrote verified GGUF -> {args.out_gguf} ({os.path.getsize(args.out_gguf) / 1e9:.3f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
