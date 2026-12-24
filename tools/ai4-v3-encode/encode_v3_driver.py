#!/usr/bin/env python3
"""GPU/CPU Model Encoder Driver (ai4-encode-v3).

Encodes any BF16/F16/F32 GGUF (Qwen 3.5 / 27B, Inkling 2 Mini, Llama, Qwen2/3)
according to a mixed-precision recipe JSON across the locked sm_86 format ladder:
  - AIT unit ladder:     AIT2_U (115), AIT3_U (116), AIT4_U (117), AIT5_U (114)
  - AIT U2/512 ladder:   AIT2/3/4_U2 (122-124), AIT2/3/4_U2_512 (128-130)
  - Zero-SMEM v3 ladder: AIF25_V3 (155), AIF25_V3_128 (156), AI65NL (131)
  - Standard fallbacks:  Q8_0 (8), Q6_K (14)

Built-in non-negotiable hardening:
  1. Upfront recipe preflight validation (format support, slab_nbytes > 0, K/M & 3D per-expert
     divisibility, forbid slab16 on token_embd, forbid U2 on 3D MoE experts, require Hessians by
     default whenever --hess-dir is given unless --allow-unweighted is passed) BEFORE tensor #1.
  2. Shared canonical Hessian naming (hess_naming.py) matching collect_hess_v3.py across both
     Qwen 3.5 (including ssm_alpha/ssm_beta/ssm_beta_alpha/attn_qkv_gate -> attn_in) and
     Inkling 2 Mini (ffn_gate_up_exps, ffn_down_exps, optional per-expert .e###).
  3. Decoupled CLI damping guard (--cos-guard / --cli-damp-min-cos) vs post-assembly per-format
     corruption floors, plus explicit check refusing silent Hessian->unwt fallback unless
     --allow-hess-fallback is passed.
  4. Automatic AIT format-2 GGUF metadata emission: writes ait.format_version = 2 (u32) and
     ait.multiplier.<type> (u32) for every AIT type 110-117 present (in-place KV update, zero duplicates),
     plus accurate general.file_type update.
  5. Strict architecture-complete --enable-pis guard with exact per-architecture norm ownership
     (Qwen3.5 post_attention_norm for FFN, Inkling attn_gate/conv_proj/res_query, etc.) and direct
     post-assembly norm & norm*W invariance verification.
  6. Marker-owned, flock-locked disk spool directory under --work-dir (never deletes user work_dir
     directly, never /tmp by default), full source-model + source-tensor-bytes + enc-bin SHA256
     resume fingerprint, streamed GGUF assembly, and 100% ALL-SLAB parallel CPU dequantization
     roundtrip check on <out-gguf>.tmp BEFORE atomic os.replace into --out-gguf.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import ctypes
try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from hess_naming import resolve_hessian_in_dir

# Exact collision-free GGML type IDs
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
    "AIF35_V3":       157,
    "AIF35_V3_128":   158,
}

# Formats accepted by tools/ai4-v3-encode/ai4_v3_encode_cpu.cpp::ai4_v3_parse_type()
V3_CLI_FMT: Dict[str, str] = {
    "AIT2_U":       "ait2_u",
    "AIT3_U":       "ait3_u",
    "AIT4_U":       "ait4_u",
    "AIT5_U":       "ait5_u",
    "AIT2_U2":      "ait2_u2",
    "AIT2_U2_512":  "ait2_u2_512",
    "AIT3_U2":      "ait3_u2",
    "AIT3_U2_512":  "ait3_u2_512",
    "AIT4_U2":      "ait4_u2",
    "AIT4_U2_512":  "ait4_u2_512",
    "AIF25_V3":     "aif25_v3",
    "AIF25_V3_128": "aif25_v3_128",
    "AIF35_V3":     "aif35_v3",
    "AIF35_V3_128": "aif35_v3_128",
    "AI65NL":       "ai65nl",
    "Q8_0":         "q8_0",
    "Q6_K":         "q6_k",
}

SLAB16_TYPES: Set[int] = {
    114, 115, 116, 117, 118, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 144, 152, 155, 156, 157, 158,
}

# 2D-only U2 formats without 3D MoE expert runtime kernels (AIT{2,3,4}_U2_512 = 128/129/130 ARE 3D MoE-capable!)
U2_TYPES: Set[int] = {122, 123, 124, 125, 126, 127}

# Exact required K divisibility for every CLI format
FMT_K_DIV: Dict[str, int] = {
    "AIT2_U":       128,
    "AIT3_U":       128,
    "AIT4_U":       128,
    "AIT5_U":       128,
    "AIT2_U2":      640,
    "AIT3_U2":      640,
    "AIT4_U2":      640,
    "AIT2_U2_512":  512,
    "AIT3_U2_512":  512,
    "AIT4_U2_512":  512,
    "AIF25_V3":     256,
    "AIF25_V3_128": 128,
    "AIF35_V3":     256,
    "AIF35_V3_128": 128,
    "AI65NL":       128,
    "Q8_0":         32,
    "Q6_K":         256,
}

# Post-assembly per-format unweighted cosine corruption floors (for unweighted encodes)
PER_FORMAT_MIN_COS: Dict[str, float] = {
    "Q8_0":         0.9995,
    "AI8H":         0.9995,
    "AI65NL":       0.9990,
    "Q6_K":         0.9980,
    "AIT5_U":       0.9950,
    "AIT4_U":       0.9900,
    "AIT4_U2":      0.9900,
    "AIT4_U2_512":  0.9900,
    "AIF35_V3":     0.9850,
    "AIF35_V3_128": 0.9850,
    "AIT3_U":       0.9800,
    "AIT3_U2":      0.9800,
    "AIT3_U2_512":  0.9800,
    "AIF25_V3":     0.9700,
    "AIF25_V3_128": 0.9700,
    "AIT2_U":       0.9450,
    "AIT2_U2":      0.9450,
    "AIT2_U2_512":  0.9450,
    "AIF175_V3":    0.9350,
}

# Post-assembly per-format corruption floors for Hessian-weighted encodes
# (catches any broken/corrupted slab while allowing heavy-Hessian unweighted tradeoff without false failure)
PER_FORMAT_HESS_MIN_COS: Dict[str, float] = {
    "Q8_0":         0.9990,
    "AI8H":         0.9990,
    "AI65NL":       0.9980,
    "Q6_K":         0.9960,
    "AIT5_U":       0.9920,
    "AIT4_U":       0.9800,
    "AIT4_U2":      0.9800,
    "AIT4_U2_512":  0.9800,
    "AIF35_V3":     0.9700,
    "AIF35_V3_128": 0.9700,
    "AIT3_U":       0.9550,
    "AIT3_U2":      0.9550,
    "AIT3_U2_512":  0.9550,
    "AIF25_V3":     0.9450,
    "AIF25_V3_128": 0.9450,
    "AIT2_U":       0.9150,
    "AIT2_U2":      0.9150,
    "AIT2_U2_512":  0.9150,
    "AIF175_V3":    0.9050,
}

TYPE_ID_TO_NAME: Dict[int, str] = {v: k for k, v in TYPE_ID.items()}

# Exact format-2 AIT tier multipliers (ggml/src/ggml-ait.h:29-36, src/llama-ait-format.h:41-55)
AIT_FORMAT_VERSION: int = 2
AIT_MUL_FOR_TYPE: Dict[int, int] = {
    110: 0xC3CCD12D,  # AIT2
    111: 0x87D8D12D,  # AIT3
    112: 0xAA73876B,  # AIT4
    114: 0xAA73876B,  # AIT5_U
    115: 0xC3CCD12D,  # AIT2_U
    116: 0x87D8D12D,  # AIT3_U
    117: 0xAA73876B,  # AIT4_U
}

_INKLING_PIS_CONSUMERS: Dict[str, Tuple[str, ...]] = {
    # Shared-norm Inkling layers (all layers except split-norm 5/11/17/23)
    "attn_norm.weight": (
        "attn_qkv.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_rel.weight",
        "attn_sink_proj.weight",
        "attn_gate.weight",
    ),
    # Split-norm Inkling layers (5/11/17/23 — attn_norm absent; mutually exclusive per layer)
    "attn_q_inp_norm.weight": (
        "attn_q.weight",
        "attn_rel.weight",
        "attn_sink_proj.weight",
        "attn_gate.weight",
    ),
    "attn_k_inp_norm.weight": (
        "attn_k.weight",
        "attn_k_conv_proj.weight",
    ),
    "attn_v_inp_norm.weight": (
        "attn_v.weight",
        "attn_v_conv_proj.weight",
    ),
    "ffn_norm.weight": (
        "ffn_gate_inp.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_gate_up_exps.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_gate_inp_shexp.weight",
    ),
}

# Architecture-complete norm consumer tables for --enable-pis.
# Verified directly against src/models/qwen35.cpp, src/models/inkling2.cpp, src/llama-arch.cpp,
# and Inkling-2-Mini GGUF (general.architecture = "inkling2_loop").
PIS_ARCH_CONSUMERS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "qwen35": {
        "attn_norm.weight": (
            "attn_qkv.weight",
            "attn_qkv_gate.weight",
            "attn_gate.weight",
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_beta_alpha.weight",
            "ssm_ba.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
        ),
        # Qwen 3.5 FFN reads attn_post_norm = blk.%d.post_attention_norm.weight (qwen35.cpp:573, llama-arch.cpp:600)
        "post_attention_norm.weight": (
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_gate_up.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_gate_inp_shexp.weight",
        ),
    },
    "inkling2":      _INKLING_PIS_CONSUMERS,
    "inkling2_loop": _INKLING_PIS_CONSUMERS,
    "llama": {
        "attn_norm.weight": ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight"),
        "ffn_norm.weight":  ("ffn_gate.weight", "ffn_up.weight", "ffn_gate_up.weight"),
    },
    "qwen2": {
        "attn_norm.weight": ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight"),
        "ffn_norm.weight":  ("ffn_gate.weight", "ffn_up.weight", "ffn_gate_up.weight"),
    },
    "qwen3": {
        "attn_norm.weight": ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight"),
        "ffn_norm.weight":  ("ffn_gate.weight", "ffn_up.weight", "ffn_gate_up.weight"),
    },
}

# Layer tensor suffixes known NOT to read attn_norm / ffn_norm / post_attention_norm output directly
PIS_NON_NORM_ROLES: Set[str] = {
    "attn_output.weight",
    "ssm_out.weight",
    "ffn_down.weight",
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ssm_conv1d.weight",
    "ssm_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_norm.weight",
    "ffn_norm.weight",
    "post_attention_norm.weight",
    "attn_res_query.weight",
    "ffn_res_query.weight",
    "loop_msg_query.weight",
    "attn_k_conv.weight",
    "attn_v_conv.weight",
    "attn_post_conv.weight",
    "ffn_post_conv.weight",
    "ffn_sconv.weight",
    "attn_q_clip.weight",
    "attn_rel_bias.weight",
    "attn_rel_clip.weight",
    "attn_q_inp_norm.weight",
    "attn_k_inp_norm.weight",
    "attn_v_inp_norm.weight",
    "loop_q_ctrl_down.weight",
    "loop_q_ctrl_forget.weight",
    "loop_q_ctrl_gain.weight",
    "loop_k_ctrl_down.weight",
    "loop_k_ctrl_forget.weight",
    "loop_k_ctrl_gain.weight",
    "loop_v_ctrl_down.weight",
    "loop_v_ctrl_forget.weight",
    "loop_v_ctrl_gain.weight",
    "loop_ffn_ctrl_down.weight",
    "loop_ffn_ctrl_forget.weight",
    "loop_ffn_ctrl_gain.weight",
}

OWNED_MARKER_NAME = ".ai4_v3_enc_owned.marker"
_NUM_RE = r"(?:[0-9.eE+-]+|inf|-inf|nan|-nan|INF|-INF|NAN|-NAN)"
CLI_SUMMARY_RE = re.compile(
    rf"\[ai4-v3-encode\]\s+\S+\s+\d+x\d+\s+\((\S+)\s+d=({_NUM_RE})\s+m=(\S+)\).*?"
    rf"SQNR=({_NUM_RE})\s+dB\s*\|\s*rel_rmse=({_NUM_RE})\s*\|\s*min_cos=({_NUM_RE})"
)
LEGACY_WHOLE_TENSOR_AIT_TYPES: Set[int] = {110, 111, 112, 113}


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((arr_u16.astype(np.uint32) << 16).view(np.float32))


def f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u_r = u + np.uint32(0x7FFF) + lsb
    return np.ascontiguousarray((u_r >> 16).astype(np.uint16))


def pack_gguf_kv_u32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, int(val) & 0xFFFFFFFF)


def compute_group_pis_from_col_sq(col_sq: np.ndarray, h_i_diag: Optional[np.ndarray], K: int) -> np.ndarray:
    """Pre-Hadamard Fisher diagonal channel balancing normalized per Hadamard block (prod = 1)."""
    rb = 256 if (K % 256 == 0) else 128
    A = np.asarray(col_sq, dtype=np.float64)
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


def compute_group_pis(weights_list: List[np.ndarray], h_i_diag: Optional[np.ndarray], K: int) -> np.ndarray:
    """Pre-Hadamard Fisher diagonal channel balancing normalized per Hadamard block (prod = 1)."""
    A = np.zeros(K, dtype=np.float64)
    for w in weights_list:
        w2d = w.reshape(-1, K)
        for r0 in range(0, w2d.shape[0], 4096):
            blk = w2d[r0 : r0 + 4096].astype(np.float64, copy=False)
            A += np.sum(blk * blk, axis=0)
    return compute_group_pis_from_col_sq(A, h_i_diag, K)


def accumulate_col_sq_from_gguf(
    hdr: dict,
    name: str,
    dims: List[int],
    ttype: int,
    off: int,
    A: np.ndarray,
    chunk_rows: int = 4096,
) -> None:
    """Stream a GGUF tensor in bounded row chunks to accumulate per-column sum-of-squares (<100 MB RAM)."""
    K = int(dims[0])
    M_total = 1
    for d in dims[1:]:
        M_total *= int(d)
    if ttype == 30:
        elem_dtype = np.uint16
    elif ttype == 1:
        elem_dtype = np.float16
    elif ttype == 0:
        elem_dtype = np.float32
    else:
        raise ValueError(f"Unsupported source tensor dtype {ttype} for {name} (expected BF16/F16/F32)")

    with open(hdr["path"], "rb") as f:
        f.seek(hdr["data_start"] + off)
        rem = M_total
        while rem > 0:
            rows = min(chunk_rows, rem)
            raw = np.fromfile(f, dtype=elem_dtype, count=rows * K)
            if raw.size != rows * K:
                raise EOFError(f"Unexpected EOF streaming {name}: read {raw.size} != {rows * K}")
            raw2d = raw.reshape(rows, K)
            if ttype == 30:
                f32 = bf16_u16_to_f32(raw2d)
            elif ttype == 1:
                f32 = raw2d.astype(np.float32)
            else:
                f32 = raw2d
            blk64 = f32.astype(np.float64, copy=False)
            A += np.sum(blk64 * blk64, axis=0)
            rem -= rows


def read_gguf_header(path: str) -> dict:
    """Pure-Python GGUF v3 header parser preserving individual KV entries for exact in-place updates."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, f"Expected GGUF v3, got v{ver}"
        kv_start = f.tell()

        def skip_val(vtype: int):
            if vtype in (0, 1, 7):
                f.read(1)
            elif vtype in (2, 3):
                f.read(2)
            elif vtype in (4, 5, 6):
                f.read(4)
            elif vtype in (10, 11, 12):
                f.read(8)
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
        arch = ""
        kv_entries: List[Tuple[str, bytes]] = []
        for _ in range(n_kv):
            entry_start = f.tell()
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8")
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            elif key == "general.architecture" and vt == 8:
                slen = struct.unpack("<Q", f.read(8))[0]
                arch = f.read(slen).decode("utf-8")
            else:
                skip_val(vt)
            entry_end = f.tell()
            f.seek(entry_start)
            kv_entries.append((key, f.read(entry_end - entry_start)))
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
        "arch": arch,
        "kv_raw": kv_raw,
        "kv_entries": kv_entries,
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
    rs = int(lib.ggml_row_size(ttype, K))
    assert rs > 0, f"ggml_row_size returned 0 for type={ttype} K={K}"
    return int(M_total * rs)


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_file_slice(path: str, offset: int, nbytes: int) -> str:
    """Compute exact SHA256 of a tensor's raw bytes inside a GGUF file without allocating full-tensor RAM."""
    h = hashlib.sha256()
    rem = int(nbytes)
    with open(path, "rb") as f:
        f.seek(offset)
        while rem > 0:
            chunk = f.read(min(rem, 4 * 1024 * 1024))
            if not chunk:
                raise EOFError(f"Unexpected EOF hashing {path} at off={offset} (rem={rem})")
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()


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


def resolve_hessian_for_tensor(
    name: str,
    hess_dir: Optional[str],
    expert_idx: Optional[int] = None,
    arch: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    return resolve_hessian_in_dir(name, hess_dir, expert_idx=expert_idx, arch=arch)


def build_encoder_env(lib_ggml: str) -> Tuple[Dict[str, str], str]:
    """Build subprocess env so ai4-v3-encode resolves libggml-base from the exact --lib-ggml directory."""
    lib_ggml_abs = os.path.abspath(lib_ggml)
    lib_ggml_real = os.path.realpath(lib_ggml_abs)
    if not os.path.isfile(lib_ggml_real):
        raise FileNotFoundError(f"libggml-base shared library not found: {lib_ggml} (realpath={lib_ggml_real})")
    dirs: List[str] = []
    for d in (os.path.dirname(lib_ggml_abs), os.path.dirname(lib_ggml_real)):
        if d and d not in dirs:
            dirs.append(d)
    env = os.environ.copy()
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(dirs + ([existing] if existing else []))
    if os.name == "nt":
        env["PATH"] = os.pathsep.join(dirs + ([env["PATH"]] if env.get("PATH") else []))
    return env, lib_ggml_real


def _flock_nb(lock_f) -> None:
    if fcntl is not None:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif msvcrt is not None:
        lock_f.seek(0)
        try:
            msvcrt.locking(lock_f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError(str(exc)) from exc


def _funlock(lock_f) -> None:
    if fcntl is not None:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    elif msvcrt is not None:
        try:
            lock_f.seek(0)
            msvcrt.locking(lock_f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


def verify_encoder_loads_libggml(enc_bin: str, lib_ggml_real: str, env: Dict[str, str]) -> None:
    """Confirm via ldd (POSIX) that enc_bin resolves libggml-base to lib_ggml_real (prevents stale/mismatched .so)."""
    if os.name == "nt" or shutil.which("ldd") is None:
        return
    proc = subprocess.run(["ldd", enc_bin], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"ldd failed on --enc-bin ({enc_bin}):\n{proc.stdout}\n{proc.stderr}")
    matched_paths: List[str] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if "libggml-base.so" not in s:
            continue
        if "=> not found" in s:
            raise RuntimeError(f"LIBGGML MISMATCH: {enc_bin} cannot resolve libggml-base.so ({s})")
        if "=>" in s:
            rhs = s.split("=>", 1)[1].strip()
            p = rhs.split("(", 1)[0].strip()
            if p:
                matched_paths.append(p)
        else:
            p = s.split("(", 1)[0].strip()
            if p:
                matched_paths.append(p)
    if not matched_paths:
        # Static link or unexpected ldd layout: fail loudly rather than assuming match
        raise RuntimeError(
            f"LIBGGML MISMATCH: ldd on {enc_bin} did not report any libggml-base.so dependency; "
            f"cannot verify parity with --lib-ggml ({lib_ggml_real})."
        )
    for mp in matched_paths:
        mp_real = os.path.realpath(mp)
        if mp_real != lib_ggml_real:
            raise RuntimeError(
                f"LIBGGML MISMATCH: --enc-bin ({enc_bin}) resolves libggml-base to '{mp_real}', "
                f"which does NOT match --lib-ggml ('{lib_ggml_real}'). Ensure matching SONAME symlink "
                f"(e.g. libggml-base.so.1) exists in the same directory as --lib-ggml."
            )


def effective_verify_min_cos(
    fmt: str,
    hess_used: bool,
    cli_min_cos: float,
    cli_override: Optional[float],
) -> float:
    if cli_override is not None:
        return float(cli_override)
    tbl = PER_FORMAT_HESS_MIN_COS if hess_used else PER_FORMAT_MIN_COS
    return max(float(cli_min_cos), tbl.get(fmt, 0.94))


def parse_cli_encode_summary(stdout_text: str) -> dict:
    """Parse [ai4-v3-encode] summary line strictly; raise RuntimeError on unparseable output."""
    m = None
    for line in stdout_text.splitlines():
        mm = CLI_SUMMARY_RE.search(line)
        if mm:
            m = mm
    if not m:
        raise RuntimeError(
            "Failed to parse [ai4-v3-encode] summary line from CLI stdout "
            "(refusing to silently assume unweighted fallback):\n"
            + stdout_text[:1000]
        )
    return {
        "actual_htag": m.group(1),
        "used_damp": float(m.group(2)),
        "mode": m.group(3),
        "sqnr_db": float(m.group(4)),
        "rel_rmse": float(m.group(5)),
        "cli_min_cos": float(m.group(6)),
    }


def validate_and_build_pis(
    src_hdr: dict,
    recipe: Dict[str, str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, bytes], Dict[str, str], Dict[str, np.ndarray]]:
    """Architecture-complete Pre-Hadamard RMSNorm absorption with strict zero-corruption checks.

    Returns (pis_by_tensor, norm_overrides_raw, tensor_to_norm, norm_pis_by_name).
    """
    arch = (src_hdr.get("arch") or "").strip().lower()
    if arch not in PIS_ARCH_CONSUMERS:
        raise ValueError(
            f"REFUSING --enable-pis: architecture '{arch or '<missing>'}' is not in verified PIS_ARCH_CONSUMERS "
            f"({sorted(PIS_ARCH_CONSUMERS)}). Silent norm-consumer mismatch is forbidden."
        )

    arch_groups = PIS_ARCH_CONSUMERS[arch]
    all_known_consumers: Set[str] = set()
    for sfx_list in arch_groups.values():
        for s in sfx_list:
            all_known_consumers.add(s)

    src_by_name = {t[0]: t for t in src_hdr["tensors"]}
    layer_prefixes = sorted({
        n.split(".")[0] + "." + n.split(".")[1] + "."
        for n in src_by_name
        if n.startswith("blk.") and len(n.split(".")) >= 3
    })

    pis_by_tensor: Dict[str, np.ndarray] = {}
    norm_overrides: Dict[str, bytes] = {}
    tensor_to_norm: Dict[str, str] = {}
    norm_pis_by_name: Dict[str, np.ndarray] = {}

    for pfx in layer_prefixes:
        # Check for any unknown 2D/3D weight tensor in this layer with input dim matching a shared norm
        layer_tensors = [n for n in src_by_name if n.startswith(pfx)]
        norm_dims = {
            int(src_by_name[pfx + ns][1][0])
            for ns in arch_groups
            if (pfx + ns) in src_by_name
        }
        for tn in layer_tensors:
            sfx = tn[len(pfx):]
            if sfx in all_known_consumers or sfx in PIS_NON_NORM_ROLES:
                continue
            if sfx.endswith(".bias") or sfx.endswith(".scale") or sfx in ("ssm_a", "ssm_d"):
                continue
            dims = src_by_name[tn][1]
            if len(dims) >= 2 and int(dims[0]) in norm_dims:
                raise ValueError(
                    f"REFUSING --enable-pis on arch='{arch}': unrecognized layer matrix '{tn}' (dims={dims}) "
                    f"has input dim matching a shared norm. Enumerate its norm ownership before enabling PIS."
                )

        for norm_sfx, consumer_sfxs in arch_groups.items():
            norm_name = pfx + norm_sfx
            if norm_name not in src_by_name:
                continue
            present_consumers = [pfx + s for s in consumer_sfxs if (pfx + s) in src_by_name]
            in_recipe = [c for c in present_consumers if c in recipe]
            if not in_recipe:
                continue
            missing = [c for c in present_consumers if c not in recipe]
            if missing:
                raise ValueError(
                    f"REFUSING --enable-pis on {norm_name} (arch='{arch}'): would rescale shared norm without "
                    f"adjusting all consumers! Missing from recipe: {missing}"
                )

            _, n_dims, n_tt, n_off = src_by_name[norm_name]
            norm_K = int(n_dims[0])
            if norm_K % 128 != 0:
                raise ValueError(
                    f"REFUSING --enable-pis on {norm_name}: norm_K={norm_K} is not divisible by 128"
                )
            for pn in present_consumers:
                if pn in pis_by_tensor:
                    raise ValueError(f"REFUSING --enable-pis: tensor {pn} belongs to multiple norm groups")
                pK = int(src_by_name[pn][1][0])
                if pK != norm_K:
                    raise ValueError(
                        f"REFUSING --enable-pis on {norm_name}: consumer {pn} has K={pK} != norm_K={norm_K}"
                    )

            col_sq = np.zeros(norm_K, dtype=np.float64)
            for pn in present_consumers:
                accumulate_col_sq_from_gguf(
                    src_hdr, pn, src_by_name[pn][1], src_by_name[pn][2], src_by_name[pn][3], col_sq
                )
            pis = compute_group_pis_from_col_sq(col_sq, None, norm_K)
            for pn in present_consumers:
                pis_by_tensor[pn] = pis
                tensor_to_norm[pn] = norm_name
            norm_pis_by_name[norm_name] = pis

            norm_f32 = load_gguf_tensor_f32(src_hdr, norm_name, n_dims, n_tt, n_off) * pis
            if n_tt == 0:
                norm_overrides[norm_name] = np.ascontiguousarray(norm_f32, dtype=np.float32).tobytes()
            elif n_tt == 30:
                norm_overrides[norm_name] = f32_to_bf16_u16(norm_f32).tobytes()
            elif n_tt == 1:
                norm_overrides[norm_name] = np.ascontiguousarray(norm_f32, dtype=np.float16).tobytes()
            else:
                raise ValueError(f"REFUSING --enable-pis: unsupported norm dtype {n_tt} on {norm_name}")

    return pis_by_tensor, norm_overrides, tensor_to_norm, norm_pis_by_name


def preflight_validate_recipe(
    src_hdr: dict,
    recipe: Dict[str, str],
    lib: ctypes.CDLL,
    enc_bin: str,
    lib_ggml_real: str,
    env: Dict[str, str],
    hess_dir: Optional[str],
    require_hess: bool,
    require_full_hess: bool = False,
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, Optional[str]]], int]:
    """Validate ENTIRE recipe before encoding tensor #1. Returns (resolved_fmts, hess_map, proj_bytes)."""
    if not os.path.isfile(enc_bin) or not os.access(enc_bin, os.X_OK):
        raise FileNotFoundError(f"Encoder binary missing or not executable: {enc_bin}")
    verify_encoder_loads_libggml(enc_bin, lib_ggml_real, env)
    if not recipe:
        raise ValueError("PREFLIGHT VALIDATION FAILED: recipe JSON is empty")

    align = src_hdr["align"]
    if align < 32 or (align & (align - 1)) != 0:
        raise ValueError(f"PREFLIGHT VALIDATION FAILED: invalid GGUF alignment {align} (expected power of 2 >= 32)")

    arch = (src_hdr.get("arch") or "").strip().lower()
    if hess_dir and not arch:
        raise ValueError(
            "PREFLIGHT VALIDATION FAILED: source GGUF has empty/missing general.architecture metadata; "
            "refusing --hess-dir resolution without architecture (prevents silent K/V Hessian mismatch)."
        )
    src_by_name = {t[0]: t for t in src_hdr["tensors"]}
    errors: List[str] = []
    resolved_fmts: Dict[str, str] = {}
    hess_map: Dict[str, Tuple[str, Optional[str]]] = {}
    fmt_counts: collections.Counter = collections.Counter()
    hess_counts: collections.Counter = collections.Counter()

    for name, raw_fmt in recipe.items():
        if name not in src_by_name:
            errors.append(f"Recipe tensor not in source GGUF: {name}")
            continue
        _, dims, src_tt, _ = src_by_name[name]
        if len(dims) < 2:
            errors.append(f"Refusing to quantize 1D tensor {name} (dims={dims})")
            continue
        if src_tt not in (0, 1, 30):
            errors.append(f"Source tensor {name} has dtype={src_tt} (expected F32=0, F16=1, or BF16=30)")
            continue

        K = int(dims[0])
        M_total = 1
        for d in dims[1:]:
            M_total *= int(d)

        fmt = str(raw_fmt).strip().upper()
        if fmt == "AIF25_V3" and (K % 256 != 0) and (K % 128 == 0):
            fmt = "AIF25_V3_128"
        if fmt == "AIF35_V3" and (K % 256 != 0) and (K % 128 == 0):
            fmt = "AIF35_V3_128"

        if fmt not in V3_CLI_FMT or fmt not in TYPE_ID:
            errors.append(f"Unsupported format '{raw_fmt}' (resolved '{fmt}') for {name}; CLI supports {sorted(V3_CLI_FMT)}")
            continue

        dst_tt = TYPE_ID[fmt]
        if dst_tt in SLAB16_TYPES and ("token_embd" in name or name.endswith("embd.weight")):
            errors.append(f"FORBIDDEN: slab16 format '{fmt}' on embedding lookup tensor '{name}' (use Q8_0/Q6_K/BF16)")
            continue

        # 3D MoE expert tensor geometry & runtime kernel support checks
        if len(dims) >= 3:
            m_per_exp = int(dims[1])
            if dst_tt in U2_TYPES:
                errors.append(
                    f"FORBIDDEN: U2 format '{fmt}' on 3D expert tensor '{name}' (dims={dims}); "
                    "use AIT*_U, AIF25_V3*, or AI65NL for MoE experts"
                )
                continue
            if dst_tt in SLAB16_TYPES and (m_per_exp % 16 != 0):
                errors.append(
                    f"Geometry mismatch on 3D expert tensor {name}: slab16 format {fmt} requires "
                    f"rows-per-expert dims[1]={m_per_exp} % 16 == 0"
                )
                continue

        k_div = FMT_K_DIV[fmt]
        if K % k_div != 0:
            errors.append(f"Geometry mismatch on {name}: format {fmt} requires K % {k_div} == 0, got K={K}")
            continue

        if dst_tt in SLAB16_TYPES:
            if M_total % 16 != 0:
                errors.append(f"Geometry mismatch on {name}: slab16 format {fmt} requires M % 16 == 0, got M={M_total}")
                continue
            sb = int(lib.ggml_ai4_slab_nbytes(dst_tt, K))
            if sb <= 0:
                errors.append(f"libggml-base.so returned slab_nbytes=0 for {name} format={fmt} (type={dst_tt}, K={K})")
                continue
        else:
            rs = int(lib.ggml_row_size(dst_tt, K))
            if rs <= 0:
                errors.append(f"libggml-base.so returned row_size=0 for {name} format={fmt} (type={dst_tt}, K={K})")
                continue

        h_kind, h_path = resolve_hessian_for_tensor(name, hess_dir, arch=arch)
        if require_hess and h_kind == "unwt":
            errors.append(
                f"MISSING HESSIAN for {name} (arch='{arch}') in '{hess_dir}' "
                "(--hess-dir requires 100% Hessian coverage by default; pass --allow-unweighted to opt out)"
            )
            continue
        if require_full_hess and h_kind not in ("hess_triu", "hess_f64"):
            errors.append(
                f"MISSING FULL HESSIAN for {name} (arch='{arch}'): resolved '{h_kind}' ({h_path}) "
                "under --require-full-hess"
            )
            continue

        resolved_fmts[name] = fmt
        hess_map[name] = (h_kind, h_path)
        fmt_counts[fmt] += 1
        hess_counts[h_kind] += 1

    if errors:
        msg = f"PREFLIGHT VALIDATION FAILED ({len(errors)} error(s)):\n  - " + "\n  - ".join(errors[:25])
        if len(errors) > 25:
            msg += f"\n  ... and {len(errors) - 25} more"
        raise ValueError(msg)

    # Compute exact projected output payload bytes
    cur_off = 0
    for name, dims, tt, _ in src_hdr["tensors"]:
        if name in resolved_fmts:
            nb = tensor_nbytes_exact(lib, TYPE_ID[resolved_fmts[name]], dims)
        else:
            nb = tensor_nbytes_exact(lib, tt, dims)
        cur_off += (nb + align - 1) // align * align
    proj_bytes = cur_off + src_hdr["data_start"]

    print(
        f"[encode_v3_driver] PREFLIGHT PASS: {len(resolved_fmts)} recipe tensors (arch='{arch}') | "
        f"projected={proj_bytes / 1e9:.4f} GB | fmts={dict(sorted(fmt_counts.items()))} | "
        f"hess={dict(sorted(hess_counts.items()))}",
        flush=True,
    )
    if hess_dir and hess_counts.get("unwt", 0) > 0:
        print(
            f"[encode_v3_driver] WARN: {hess_counts['unwt']} recipe tensor(s) had NO Hessian in {hess_dir} "
            "and will encode unweighted (--allow-unweighted enabled).",
            flush=True,
        )
    if hess_dir and hess_counts.get("diag_f64", 0) > 0:
        print(
            f"[encode_v3_driver] WARN: {hess_counts['diag_f64']} recipe tensor(s) resolved to diagonal-only (.diag.f64) "
            "instead of full Hessians; pass --require-full-hess to forbid diagonal fallback.",
            flush=True,
        )
    return resolved_fmts, hess_map, proj_bytes


def choose_output_file_type(resolved_fmts: Dict[str, str]) -> int:
    """Pick accurate LlamaFileType for general.file_type metadata."""
    fmts = set(resolved_fmts.values())
    if not fmts:
        return 32  # MOSTLY_BF16
    if fmts == {"AI65NL"}:
        return 54  # MOSTLY_AI65NL
    if fmts <= {"AIF25_V3", "AIF25_V3_128"}:
        return 59  # MOSTLY_AIF25_V3
    if fmts <= {"AIF35_V3", "AIF35_V3_128"}:
        return 60  # MOSTLY_AIF35_V3
    if fmts == {"Q8_0"}:
        return 7   # MOSTLY_Q8_0
    if fmts == {"Q6_K"}:
        return 18  # MOSTLY_Q6_K
    return 52      # MOSTLY_AI4 (unified AI+/AIT mixed ladder)


def _verify_slab_batch(
    lib: ctypes.CDLL,
    tt: int,
    K: int,
    sb: int,
    raw_bytes: bytes,
    W_ref_2d: np.ndarray,
    W_ref_orig_2d: np.ndarray,
    g_start: int,
    g_end: int,
    fmt: str,
    name: str,
    fmt_floor: float,
    row_floor: float,
    norm_pair: Optional[Tuple[np.ndarray, np.ndarray]],
) -> List[Tuple[float, float, float]]:
    """Decode and verify EVERY slab in [g_start, g_end) with per-row cosine checks."""
    if tt in LEGACY_WHOLE_TENSOR_AIT_TYPES:
        raise RuntimeError(
            f"Legacy whole-tensor 32-row AIT type {tt} on {name} cannot be decoded slab-by-slab via ggml_ai4_dequantize_slab"
        )
    out = np.empty((16, K), dtype=np.float32)
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    results: List[Tuple[float, float, float]] = []
    raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
    base_ptr = int(raw_u8.ctypes.data)
    for g in range(g_start, g_end):
        ok = lib.ggml_ai4_dequantize_slab(tt, ctypes.c_void_p(base_ptr + g * sb), K, 0, out_ptr)
        if not ok:
            raise AssertionError(f"dequant failed on {name} type={tt} slab={g}")
        if not np.isfinite(out).all():
            raise AssertionError(f"NaN/Inf detected in {name} type={tt} slab={g}")
        ref = W_ref_2d[g * 16 : (g + 1) * 16]
        n_ref = float(np.linalg.norm(ref)) + 1e-12
        n_out = float(np.linalg.norm(out)) + 1e-12
        rmse = float(np.linalg.norm(out - ref) / n_ref)
        slab_cos = float(np.sum(out * ref) / (n_ref * n_out))
        if slab_cos < fmt_floor:
            raise AssertionError(
                f"CORRUPTED TENSOR {name} ({fmt}, type={tt}) slab={g}: "
                f"slab_cos={slab_cos:.5f} < floor={fmt_floor:.4f}"
            )
        row_norms_ref = np.linalg.norm(ref, axis=1)
        row_norms_out = np.linalg.norm(out, axis=1)
        dots = np.einsum("ij,ij->i", out, ref)
        min_row_cos = 1.0
        for r_i in range(16):
            nr = float(row_norms_ref[r_i])
            if nr < 1e-7:
                continue
            rc = float(dots[r_i]) / (nr * max(float(row_norms_out[r_i]), 1e-12))
            if rc < min_row_cos:
                min_row_cos = rc
            if rc < row_floor:
                raise AssertionError(
                    f"CORRUPTED ROW in {name} ({fmt}, type={tt}) slab={g} row={g*16+r_i}: "
                    f"row_cos={rc:.5f} < row_floor={row_floor:.4f}"
                )
        if norm_pair is not None:
            n_src, n_out_v = norm_pair
            eff_ref = W_ref_orig_2d[g * 16 : (g + 1) * 16] * n_src[None, :]
            eff_out = out * n_out_v[None, :]
            en_r = float(np.linalg.norm(eff_ref)) + 1e-12
            en_o = float(np.linalg.norm(eff_out)) + 1e-12
            eff_cos = float(np.sum(eff_out * eff_ref) / (en_r * en_o))
            if eff_cos < fmt_floor:
                raise AssertionError(
                    f"PIS INVARIANCE FAILED on {name} slab={g}: eff_cos={eff_cos:.5f} < {fmt_floor:.4f}"
                )
        results.append((rmse, slab_cos, min_row_cos))
    return results


def verify_assembled_gguf_cpu(
    out_gguf: str,
    src_hdr: dict,
    lib: ctypes.CDLL,
    resolved_fmts: Dict[str, str],
    hess_used_by_tensor: Dict[str, bool],
    pis_by_tensor: Dict[str, np.ndarray],
    tensor_to_norm: Dict[str, str],
    norm_pis_by_name: Dict[str, np.ndarray],
    cli_min_cos: float,
    cli_min_cos_override: Optional[float],
    verify_workers: int = 8,
) -> None:
    """Mandatory 100% ALL-SLAB / ALL-ROW CPU dequantization roundtrip check on <out-gguf>.tmp."""
    out_hdr = read_gguf_header(out_gguf)
    src_map = {t[0]: t for t in src_hdr["tensors"]}
    out_map = {t[0]: t for t in out_hdr["tensors"]}
    align = src_hdr["align"]
    assert out_hdr["align"] == align, f"Alignment mismatch: out={out_hdr['align']} vs src={align}"
    assert align >= 32 and (align & (align - 1)) == 0, f"Invalid alignment {align}"

    # Verify required AIT format-2 metadata keys are present & non-duplicated if any AIT type 110..117 exists
    kv_keys = [k for k, _ in out_hdr["kv_entries"]]
    assert len(kv_keys) == len(set(kv_keys)), "Duplicate KV keys detected in output GGUF!"
    out_kv_keys = set(kv_keys)
    ait_used = sorted({tt for _, _, tt, _ in out_hdr["tensors"] if tt in AIT_MUL_FOR_TYPE})
    if ait_used:
        assert "ait.format_version" in out_kv_keys, "Missing required ait.format_version metadata in output GGUF!"
        for tt in ait_used:
            mk = f"ait.multiplier.{tt}"
            assert mk in out_kv_keys, f"Missing required {mk} metadata in output GGUF!"

    # Directly verify every rescaled PIS norm tensor equals cast_to_dtype(norm_src * pis)
    norm_pair_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for norm_name in sorted(set(tensor_to_norm.values())):
        _, s_dims, s_tt, s_off = src_map[norm_name]
        _, o_dims, o_tt, o_off = out_map[norm_name]
        assert o_dims == s_dims and o_tt == s_tt, f"Norm shape/type mismatch on {norm_name}"
        n_src = load_gguf_tensor_f32(src_hdr, norm_name, s_dims, s_tt, s_off)
        n_out = load_gguf_tensor_f32(out_hdr, norm_name, o_dims, o_tt, o_off)
        exp_f32 = n_src * norm_pis_by_name[norm_name]
        if s_tt == 30:
            exp_cast = bf16_u16_to_f32(f32_to_bf16_u16(exp_f32))
            tol = 1e-6
        elif s_tt == 1:
            exp_cast = exp_f32.astype(np.float16).astype(np.float32)
            tol = 1e-6
        else:
            exp_cast = exp_f32.astype(np.float32)
            tol = 1e-6
        max_diff = float(np.max(np.abs(n_out - exp_cast)))
        assert max_diff <= tol, f"PIS norm mismatch on {norm_name}: max_abs_diff={max_diff:.3e} > {tol}"
        norm_pair_cache[norm_name] = (n_src, n_out)

    t0 = time.time()
    by_type: Dict[int, List[Tuple[float, float, float]]] = {}
    total_slabs_checked = 0
    total_rows_checked = 0
    n_workers = max(1, min(int(verify_workers), os.cpu_count() or 1))

    with open(out_gguf, "rb") as f, concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for name, dims, tt, off in out_hdr["tensors"]:
            assert (off % align) == 0, f"Unaligned tensor {name}: off={off} (align={align})"
            if name not in resolved_fmts:
                continue
            fmt = resolved_fmts[name]
            hess_used = bool(hess_used_by_tensor.get(name, False))
            fmt_floor = effective_verify_min_cos(fmt, hess_used, cli_min_cos, cli_min_cos_override)
            row_floor = max(0.85, fmt_floor - 0.025)

            _, s_dims, s_tt, s_off = src_map[name]
            assert dims == s_dims, f"Shape mismatch on {name}: {dims} vs {s_dims}"
            expected_nb = tensor_nbytes_exact(lib, tt, dims)
            assert out_hdr["spans"][name] >= expected_nb, (
                f"Truncated tensor {name}: {out_hdr['spans'][name]} < {expected_nb}"
            )

            W_ref = load_gguf_tensor_f32(src_hdr, name, s_dims, s_tt, s_off)
            K = int(dims[0])
            M_total = W_ref.size // K
            W_ref_orig_2d = W_ref.reshape(M_total, K)
            has_pis = name in pis_by_tensor
            W_ref_2d = (W_ref_orig_2d / pis_by_tensor[name][None, :]) if has_pis else W_ref_orig_2d
            norm_pair = norm_pair_cache[tensor_to_norm[name]] if has_pis else None

            f.seek(out_hdr["data_start"] + off)
            raw_tensor = f.read(expected_nb)
            assert len(raw_tensor) == expected_nb, f"Short read on {name}: {len(raw_tensor)} != {expected_nb}"

            if tt in SLAB16_TYPES:
                sb = int(lib.ggml_ai4_slab_nbytes(tt, K))
                n_slabs = M_total // 16
                total_slabs_checked += n_slabs
                total_rows_checked += M_total
                if n_workers == 1 or n_slabs < 16:
                    res = _verify_slab_batch(
                        lib, tt, K, sb, raw_tensor, W_ref_2d, W_ref_orig_2d,
                        0, n_slabs, fmt, name, fmt_floor, row_floor, norm_pair,
                    )
                    by_type.setdefault(tt, []).extend(res)
                else:
                    step = (n_slabs + n_workers - 1) // n_workers
                    futs = []
                    for g0 in range(0, n_slabs, step):
                        g1 = min(n_slabs, g0 + step)
                        futs.append(pool.submit(
                            _verify_slab_batch,
                            lib, tt, K, sb, raw_tensor, W_ref_2d, W_ref_orig_2d,
                            g0, g1, fmt, name, fmt_floor, row_floor, norm_pair,
                        ))
                    for fut in futs:
                        by_type.setdefault(tt, []).extend(fut.result())
            else:
                tr = lib.ggml_get_type_traits(tt).contents
                row_b = int(lib.ggml_row_size(tt, K))
                out = np.empty(K, dtype=np.float32)
                out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                mv = memoryview(raw_tensor)
                total_rows_checked += M_total
                for r in range(M_total):
                    raw_r = bytes(mv[r * row_b : (r + 1) * row_b])
                    tr.to_float(ctypes.c_char_p(raw_r), out_ptr, K)
                    if not np.isfinite(out).all():
                        raise AssertionError(f"NaN/Inf detected in {name} type={tt} row={r}")
                    ref = W_ref_2d[r]
                    n_ref = float(np.linalg.norm(ref)) + 1e-12
                    n_out = float(np.linalg.norm(out)) + 1e-12
                    rmse = float(np.linalg.norm(out - ref) / n_ref)
                    cos = float(np.dot(out, ref) / (n_ref * n_out))
                    if n_ref >= 1e-7 and cos < fmt_floor:
                        raise AssertionError(
                            f"CORRUPTED TENSOR {name} ({fmt}, type={tt}) row={r}: "
                            f"cos={cos:.5f} < floor={fmt_floor:.4f}"
                        )
                    if norm_pair is not None:
                        n_src, n_out_v = norm_pair
                        eff_ref = W_ref_orig_2d[r] * n_src
                        eff_out = out * n_out_v
                        en_r = float(np.linalg.norm(eff_ref)) + 1e-12
                        en_o = float(np.linalg.norm(eff_out)) + 1e-12
                        eff_cos = float(np.dot(eff_out, eff_ref) / (en_r * en_o))
                        if en_r >= 1e-7 and eff_cos < fmt_floor:
                            raise AssertionError(
                                f"PIS INVARIANCE FAILED on {name} row={r}: eff_cos={eff_cos:.5f} < {fmt_floor:.4f}"
                            )
                    by_type.setdefault(tt, []).append((rmse, cos, cos))

    dt = time.time() - t0
    print(
        f"[encode_v3_driver] CPU_DEQUANT_ROUNDTRIP_PASS "
        f"({len(resolved_fmts)} tensors, 100% coverage: {total_slabs_checked:,} slabs / {total_rows_checked:,} rows verified in {dt:.2f}s):",
        flush=True,
    )
    for tt, vals in sorted(by_type.items()):
        rs = [v[0] for v in vals]
        cs = [v[1] for v in vals]
        rcs = [v[2] for v in vals]
        tname = TYPE_ID_TO_NAME.get(tt, str(tt))
        print(
            f"  type {tt:3d} ({tname:12s}): checked={len(vals):6d}  med_rmse={np.median(rs):.4f}  "
            f"max_rmse={max(rs):.4f}  min_slab_cos={min(cs):.5f}  min_row_cos={min(rcs):.5f}",
            flush=True,
        )


def open_output_lock(out_path: Path) -> Tuple[Path, object]:
    """Acquire an exclusive non-blocking flock on <out-gguf>.encode.lock so concurrent runs with
    different --work-dir values can never corrupt the same --out-gguf or --out-gguf.tmp."""
    out_lock_path = Path(str(out_path) + ".encode.lock")
    lock_f = open(out_lock_path, "a+")
    try:
        _flock_nb(lock_f)
    except BlockingIOError:
        lock_f.close()
        raise RuntimeError(
            f"OUTPUT PATH LOCKED: another encode_v3_driver process is already writing {out_path} "
            f"(lockfile={out_lock_path})"
        )
    lock_f.seek(0)
    lock_f.truncate()
    lock_f.write(f"pid={os.getpid()}\nout_gguf={os.path.realpath(str(out_path))}\n")
    lock_f.flush()
    return out_lock_path, lock_f


def open_owned_work_dir(work_parent: Path, out_path: Path) -> Tuple[Path, object]:
    """Create/open a marker-owned, flock-locked run subdir inside work_parent.

    NEVER deletes work_parent itself (even when --clean-work is set).
    """
    work_parent.mkdir(parents=True, exist_ok=True)
    run_key = hashlib.sha256(os.path.realpath(str(out_path)).encode("utf-8")).hexdigest()[:12]
    owned_dir = work_parent / f".ai4_v3_enc_run_{run_key}"
    owned_dir.mkdir(parents=True, exist_ok=True)
    marker = owned_dir / OWNED_MARKER_NAME
    if not marker.exists():
        marker.write_text(json.dumps({
            "owner": "encode_v3_driver.py",
            "out_gguf": os.path.realpath(str(out_path)),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2) + "\n")
    lock_path = owned_dir / ".lock"
    lock_f = open(lock_path, "a+")
    try:
        _flock_nb(lock_f)
    except BlockingIOError:
        lock_f.close()
        raise RuntimeError(
            f"WORK DIRECTORY LOCKED: another encode_v3_driver process is already using {owned_dir} "
            "(refusing concurrent shared work-dir access)"
        )
    lock_f.seek(0)
    lock_f.truncate()
    lock_f.write(f"pid={os.getpid()}\n")
    lock_f.flush()
    return owned_dir, lock_f


def safe_remove_owned_work_dir_while_locked(owned_dir: Path) -> None:
    """Remove marker-owned subdir contents + directory while caller still holds its flock."""
    marker = owned_dir / OWNED_MARKER_NAME
    if not marker.is_file():
        raise RuntimeError(f"REFUSING to delete {owned_dir}: missing ownership marker {OWNED_MARKER_NAME}")
    for child in list(owned_dir.iterdir()):
        if child.name == ".lock":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
    (owned_dir / ".lock").unlink(missing_ok=True)
    try:
        owned_dir.rmdir()
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="GPU/CPU Model Encoder Driver (ai4-encode-v3)")
    ap.add_argument("--bf16-gguf", required=True, help="Source BF16/F16/F32 GGUF (GGUF-ordered, e.g. convert_hf_to_gguf output)")
    ap.add_argument("--recipe-json", required=True, help="JSON mapping {gguf_tensor_name: fmt_name}")
    ap.add_argument("--out-gguf", required=True, help="Output verified mixed-precision GGUF path")
    ap.add_argument("--enc-bin", required=True, help="Path to ai4-v3-encode binary")
    ap.add_argument("--lib-ggml", required=True, help="Path to libggml-base.so for CPU dequant verification")
    ap.add_argument("--work-dir", default=None, help="Parent directory for owned spool/resume subdir (default: <out-gguf>.work; never /tmp)")
    ap.add_argument("--allow-tmp-work", action="store_true", help="Allow /tmp or /dev/shm --work-dir (tiny unit tests only)")
    ap.add_argument("--clean-work", action="store_true", help="Remove only the marker-owned run subdir after verified GGUF is moved into place")
    ap.add_argument("--hess-dir", default=None, help="Directory containing full (.triu.f32 / .f64.bin) or diagonal (.diag.f64) Hessians")
    ap.add_argument("--require-hess", action="store_true", help="Require Hessian for every recipe tensor (default ON whenever --hess-dir is given)")
    ap.add_argument("--require-full-hess", action="store_true", help="Require full Hessian (.triu.f32 / .f64.bin) for every recipe tensor (forbid .diag.f64 fallback)")
    ap.add_argument("--allow-unweighted", action="store_true", help="Allow tensors with no matching Hessian in --hess-dir to encode unweighted")
    ap.add_argument("--allow-hess-fallback", action="store_true", help="Allow CLI adaptive damping to fall back from Hessian to unweighted (default: FAIL)")
    ap.add_argument("--ldlq-mode", default="auto", choices=["auto", "blk128", "blk8", "auto_blk8", "mm", "sub8", "sub16", "sub32"], help="Intra-128 Hessian-LDLQ mode (default: auto)")
    ap.add_argument("--mm-iters", type=int, default=2, help="Intra-128 MM-Viterbi proximal iterations")
    ap.add_argument("--mm-on-subblk", action="store_true", help="Run exact-S_ch MM-Viterbi polish on sub8/sub16/sub32 chunks too")
    ap.add_argument("--verify-all-slabs", action="store_true", help="Audit all slabs during encoder CLI verification")
    ap.add_argument("--refine-passes", type=int, default=2, help="Span scale + Viterbi refinement passes (1 or 2)")
    ap.add_argument("--cos-guard", type=float, default=0.945, help="CLI adaptive-damping unweighted min_cos guard (decoupled from post-assembly floors)")
    ap.add_argument("--cli-damp-min-cos", type=float, default=0.93, help="CLI --min-cos floor for Hessian-weighted runs (decoupled from post-assembly floors)")
    ap.add_argument("--enable-pis", action="store_true", help="Enable Pre-Hadamard Fisher diagonal balancing absorbed into RMSNorm (strict arch-complete guard)")
    ap.add_argument("--cpu-only", action="store_true", help="Force pure-CPU encoding (no CUDA)")
    ap.add_argument("--min-cos", type=float, default=0.93, help="Base minimum post-assembly cosine floor (raised per-format via PER_FORMAT_MIN_COS)")
    ap.add_argument("--min-cos-override", type=float, default=None, help="Explicitly override per-format post-assembly cosine floors (diagnostics only)")
    ap.add_argument("--damp", type=float, default=0.05, help="Relative diagonal damping for FP64 Hessian-LDLQ")
    ap.add_argument("--max-chunk-rows", type=int, default=32768, help="Max rows per encoder call (rounded down to 16-row slab boundary)")
    ap.add_argument("--verify-workers", type=int, default=8, help="CPU threads for 100%% post-assembly slab verification")
    ap.add_argument("--preflight-only", action="store_true", help="Run upfront validation & PIS check only, then exit 0 without encoding")
    args = ap.parse_args()

    out_path = Path(args.out_gguf).resolve()
    src_path_real = os.path.realpath(args.bf16_gguf)
    if str(out_path) == src_path_real:
        raise ValueError(f"REFUSING in-place overwrite: --out-gguf ({out_path}) == --bf16-gguf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    work_parent = Path(args.work_dir).resolve() if args.work_dir else Path(str(out_path) + ".work")
    wd_real = os.path.realpath(str(work_parent))
    if not args.allow_tmp_work and (
        wd_real == "/tmp" or wd_real.startswith("/tmp/") or wd_real == "/dev/shm" or wd_real.startswith("/dev/shm/")
    ):
        raise ValueError(
            f"REFUSING --work-dir inside {wd_real} (multi-GB spool/scratch must stay off /tmp and /dev/shm; "
            "pass a persistent disk path or --allow-tmp-work for tiny unit tests)"
        )

    # Default --require-hess ON whenever --hess-dir is provided (unless --allow-unweighted is explicitly passed)
    effective_require_hess = bool(args.require_hess or args.require_full_hess or (args.hess_dir is not None and not args.allow_unweighted))
    if (args.require_hess or args.require_full_hess) and args.allow_unweighted:
        raise ValueError("Conflicting flags: cannot combine --require-hess/--require-full-hess with --allow-unweighted")

    env, lib_ggml_real = build_encoder_env(args.lib_ggml)
    recipe: Dict[str, str] = json.loads(Path(args.recipe_json).read_text())
    src_hdr = read_gguf_header(args.bf16_gguf)
    lib = setup_ggml_lib(lib_ggml_real)

    # 1. Upfront recipe + enc-bin/libggml parity preflight validation (BEFORE encoding tensor #1)
    resolved_fmts, hess_map, _ = preflight_validate_recipe(
        src_hdr, recipe, lib, args.enc_bin, lib_ggml_real, env,
        args.hess_dir, effective_require_hess, require_full_hess=bool(args.require_full_hess),
    )

    # 2. Optional Pre-Hadamard PIS validation & computation (strict architecture-complete check)
    pis_by_tensor: Dict[str, np.ndarray] = {}
    norm_overrides: Dict[str, bytes] = {}
    tensor_to_norm: Dict[str, str] = {}
    norm_pis_by_name: Dict[str, np.ndarray] = {}
    if args.enable_pis:
        pis_by_tensor, norm_overrides, tensor_to_norm, norm_pis_by_name = validate_and_build_pis(src_hdr, resolved_fmts)
        print(
            f"[encode_v3_driver] Computed & absorbed Pre-Hadamard pis into {len(norm_overrides)} RMSNorms "
            f"({len(pis_by_tensor)} projections, arch='{src_hdr['arch']}')",
            flush=True,
        )

    if args.preflight_only:
        print("[encode_v3_driver] PREFLIGHT_ONLY_PASS", flush=True)
        return 0

    # Encoder binary + libggml-base.so SHA256 identities for bulletproof resume fingerprinting
    enc_bin_real = os.path.realpath(args.enc_bin)
    enc_bin_sha = sha256_file(Path(enc_bin_real))
    lib_ggml_sha = sha256_file(Path(lib_ggml_real))
    chunk_rows = max(16, (int(args.max_chunk_rows) // 16) * 16)
    hess_sha_cache: Dict[str, str] = {}

    # Acquire output lock FIRST, then owned work-dir lock (prevents concurrent corruption across different --work-dir)
    out_lock_path, out_lock_f = open_output_lock(out_path)
    lock_f = None
    try:
        owned_dir, lock_f = open_owned_work_dir(work_parent, out_path)
        shards_dir = owned_dir / "shards"
        scratch_dir = owned_dir / "_scratch"
        shards_dir.mkdir(parents=True, exist_ok=True)
        scratch_dir.mkdir(parents=True, exist_ok=True)

        encoded_shards: Dict[str, Tuple[int, Path, int]] = {}
        hess_used_by_tensor: Dict[str, bool] = {}
        n_resumed = 0
        n_encoded = 0

        try:
            for name, dims, tt, off in src_hdr["tensors"]:
                if name not in resolved_fmts:
                    continue
                fmt = resolved_fmts[name]
                dst_tt = TYPE_ID[fmt]
                K = int(dims[0])
                M_total = 1
                for d in dims[1:]:
                    M_total *= int(d)
                exp_nb = tensor_nbytes_exact(lib, dst_tt, dims)
                src_nb = tensor_nbytes_exact(lib, tt, dims)

                h_kind, h_path = hess_map[name]
                has_hess = (h_kind != "unwt")
                h_real = os.path.realpath(h_path) if h_path else ""
                if h_real:
                    if h_real not in hess_sha_cache:
                        hess_sha_cache[h_real] = sha256_file(Path(h_real))
                    h_sha256 = hess_sha_cache[h_real]
                else:
                    h_sha256 = ""
                pis_sha = hashlib.sha256(pis_by_tensor[name].tobytes()).hexdigest()[:16] if name in pis_by_tensor else "none"

                # Decoupled CLI min_cos: low guard for Hessian-weighted runs so damping ladder NEVER drops Hessian!
                if has_hess:
                    cli_min_cos = float(args.cli_damp_min_cos)
                else:
                    cli_min_cos = effective_verify_min_cos(fmt, False, args.min_cos, args.min_cos_override)

                src_tensor_sha = sha256_file_slice(src_path_real, src_hdr["data_start"] + off, src_nb)

                safe_name = name.replace("/", "__")
                shard_bin = shards_dir / f"{safe_name}.bin"
                shard_meta = shards_dir / f"{safe_name}.meta.json"

                expected_fp = {
                    "driver_fp_version": 2,
                    "name": name,
                    "fmt": fmt,
                    "ttype": dst_tt,
                    "dims": dims,
                    "nbytes": exp_nb,
                    "src_ttype": tt,
                    "src_tensor_sha256": src_tensor_sha,
                    "enc_bin_sha256": enc_bin_sha,
                    "lib_ggml_sha256": lib_ggml_sha,
                    "hess_kind": h_kind,
                    "hess_sha256": h_sha256,
                    "pis_sha": pis_sha,
                    "ldlq_mode": args.ldlq_mode if has_hess else "unwt",
                    "mm_iters": args.mm_iters if has_hess else 0,
                    "refine_passes": args.refine_passes,
                    "damp": args.damp if has_hess else 0.0,
                    "cos_guard": args.cos_guard if has_hess else 0.0,
                    "cli_min_cos": cli_min_cos,
                    "max_chunk_rows": chunk_rows,
                    "cpu_only": bool(args.cpu_only),
                    "allow_hess_fallback": bool(args.allow_hess_fallback),
                }

                # Resume check: verify complete content/encoder/libggml/hess/config fingerprint + byte size + shard SHA256
                resumed = False
                resumed_htag = "unwt"
                if shard_bin.exists() and shard_meta.exists():
                    try:
                        meta = json.loads(shard_meta.read_text())
                        fp_match = all(meta.get(k) == v for k, v in expected_fp.items())
                        if fp_match and shard_bin.stat().st_size == exp_nb and sha256_file(shard_bin) == meta.get("sha256"):
                            resumed = True
                            resumed_htag = str(meta.get("actual_htag", "fullH" if has_hess else "unwt"))
                    except Exception:
                        resumed = False

                if resumed:
                    if has_hess and resumed_htag == "unwt" and not args.allow_hess_fallback:
                        raise RuntimeError(
                            f"Refusing resumed shard {name}: recorded actual_htag='unwt' despite Hessian {h_path}"
                        )
                    encoded_shards[name] = (dst_tt, shard_bin, exp_nb)
                    hess_used_by_tensor[name] = (resumed_htag != "unwt")
                    n_resumed += 1
                    print(
                        f"  [{len(encoded_shards)}/{len(resolved_fmts)}] RESUME {name} "
                        f"({fmt}, {exp_nb:,} B, hess={resumed_htag})",
                        flush=True,
                    )
                    continue

                W = load_gguf_tensor_f32(src_hdr, name, dims, tt, off).reshape(M_total, K)
                in_bin = scratch_dir / "in.f32"
                out_bin = scratch_dir / "out.bin"
                base_extra: List[str] = []
                if args.cpu_only:
                    base_extra.append("--cpu-only")
                if name in pis_by_tensor:
                    pis_bin = scratch_dir / "pis.f32"
                    pis_by_tensor[name].tofile(pis_bin)
                    base_extra += ["--pis", str(pis_bin)]
                if h_kind == "hess_triu" and h_path:
                    base_extra += ["--hess-triu", h_path]
                elif h_kind == "hess_f64" and h_path:
                    base_extra += ["--hess", h_path]
                elif h_kind == "diag_f64" and h_path:
                    base_extra += ["--imatrix-diag", h_path]

                if has_hess:
                    base_extra += [
                        "--ldlq-mode", args.ldlq_mode,
                        "--mm-iters", str(args.mm_iters),
                        "--refine-passes", str(args.refine_passes),
                        "--cos-guard", str(args.cos_guard),
                    ]
                    if args.mm_on_subblk:
                        base_extra.append("--mm-on-subblk")
                else:
                    base_extra += ["--refine-passes", str(args.refine_passes)]
                if args.verify_all_slabs:
                    base_extra.append("--verify-all-slabs")

                n_chunks = (M_total + chunk_rows - 1) // chunk_rows
                shard_tmp = shards_dir / f"{safe_name}.bin.tmp"
                h_sha = hashlib.sha256()
                written_bytes = 0
                last_stdout = ""
                chunk_htags: List[str] = []
                chunk_damps: List[float] = []

                with open(shard_tmp, "wb") as fsh:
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
                            "--min-cos", str(cli_min_cos),
                        ] + base_extra
                        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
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
                        parsed = parse_cli_encode_summary(proc.stdout)
                        actual_htag = parsed["actual_htag"]
                        used_damp = float(parsed["used_damp"])
                        if has_hess and actual_htag == "unwt" and not args.allow_hess_fallback:
                            raise RuntimeError(
                                f"HESSIAN DROPPED on {name} ({fmt}, chunk row0={row0}): supplied {h_kind} "
                                f"({h_path}) but CLI fell back to unweighted (actual_htag='unwt', cos_guard={args.cos_guard}). "
                                "Pass --allow-hess-fallback only if intentionally permitting unweighted fallback."
                            )
                        chunk_htags.append(actual_htag)
                        chunk_damps.append(used_damp)
                        chunk_bytes = out_bin.read_bytes()
                        fsh.write(chunk_bytes)
                        h_sha.update(chunk_bytes)
                        written_bytes += len(chunk_bytes)
                        last_stdout = proc.stdout.strip()
                    fsh.flush()
                    os.fsync(fsh.fileno())

                assert written_bytes == exp_nb, f"Byte size mismatch on {name}: got {written_bytes}, expected {exp_nb}"
                os.replace(shard_tmp, shard_bin)

                final_htag = "unwt" if any(h == "unwt" for h in chunk_htags) else (chunk_htags[-1] if chunk_htags else "unwt")
                meta_out = dict(expected_fp)
                meta_out["hess_path_real"] = h_real
                meta_out["sha256"] = h_sha.hexdigest()
                meta_out["actual_htag"] = final_htag
                meta_out["used_damp_max"] = max(chunk_damps) if chunk_damps else 0.0
                meta_out["n_chunks"] = n_chunks
                meta_tmp = shards_dir / f"{safe_name}.meta.json.tmp"
                meta_tmp.write_text(json.dumps(meta_out, indent=2) + "\n")
                os.replace(meta_tmp, shard_meta)

                encoded_shards[name] = (dst_tt, shard_bin, exp_nb)
                hess_used_by_tensor[name] = (final_htag != "unwt")
                n_encoded += 1
                h_desc = f"{final_htag}:{Path(h_path).name}" if h_path else "UNWT"
                chunk_note = f" ({n_chunks}x16-slab chunks)" if n_chunks > 1 else ""
                print(
                    f"  [{len(encoded_shards)}/{len(resolved_fmts)}]{chunk_note} [{h_desc}] {last_stdout}",
                    flush=True,
                )
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

        # 3. Assemble aligned GGUF streamed from disk shards into .tmp
        align = src_hdr["align"]
        entries = []
        cur_off = 0
        present_types: Set[int] = set()
        for name, dims, tt, src_off in src_hdr["tensors"]:
            if name in encoded_shards:
                ntt, shard_p, nb = encoded_shards[name]
                src_kind = ("shard", shard_p)
            elif name in norm_overrides:
                ntt = tt
                payload = norm_overrides[name]
                nb = len(payload)
                src_kind = ("mem", payload)
            else:
                ntt = tt
                nb = tensor_nbytes_exact(lib, tt, dims)
                src_kind = ("src", src_off)
            present_types.add(ntt)
            entries.append((name, dims, ntt, cur_off, nb, src_kind))
            cur_off += (nb + align - 1) // align * align

        # Build updated KV metadata (replace in-place, never duplicate keys!)
        kv_updates: Dict[str, bytes] = {}
        kv_updates["general.file_type"] = pack_gguf_kv_u32("general.file_type", choose_output_file_type(resolved_fmts))
        ait_types_present = sorted(t for t in present_types if t in AIT_MUL_FOR_TYPE)
        if ait_types_present:
            kv_updates["ait.format_version"] = pack_gguf_kv_u32("ait.format_version", AIT_FORMAT_VERSION)
            for t in ait_types_present:
                k_mul = f"ait.multiplier.{t}"
                kv_updates[k_mul] = pack_gguf_kv_u32(k_mul, AIT_MUL_FOR_TYPE[t])

        final_kv_blobs: List[bytes] = []
        replaced_keys: Set[str] = set()
        for k, raw_blob in src_hdr["kv_entries"]:
            if k in kv_updates:
                final_kv_blobs.append(kv_updates[k])
                replaced_keys.add(k)
            else:
                final_kv_blobs.append(raw_blob)
        for k in sorted(kv_updates):
            if k not in replaced_keys:
                final_kv_blobs.append(kv_updates[k])

        tmp_out = str(out_path) + ".tmp"
        with open(args.bf16_gguf, "rb") as fsrc, open(tmp_out, "wb") as fdst:
            fdst.write(b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(final_kv_blobs)))
            for blob in final_kv_blobs:
                fdst.write(blob)
            for name, dims, ntt, off, _, _ in entries:
                nb_name = name.encode("utf-8")
                fdst.write(struct.pack("<Q", len(nb_name)) + nb_name)
                fdst.write(struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
                fdst.write(struct.pack("<IQ", ntt, off))
            fdst.write(b"\0" * ((-fdst.tell()) % align))
            for name, dims, ntt, off, nb, (kind, ref) in entries:
                if kind == "mem":
                    fdst.write(ref)
                elif kind == "shard":
                    rem = nb
                    with open(ref, "rb") as fsh:
                        while rem > 0:
                            chunk = fsh.read(min(rem, 16 * 1024 * 1024))
                            assert chunk, f"Unexpected EOF reading shard {ref} for {name}"
                            fdst.write(chunk)
                            rem -= len(chunk)
                else:
                    fsrc.seek(src_hdr["data_start"] + ref)
                    rem = nb
                    while rem > 0:
                        chunk = fsrc.read(min(rem, 16 * 1024 * 1024))
                        assert chunk, f"Unexpected EOF copying {name}"
                        fdst.write(chunk)
                        rem -= len(chunk)
                fdst.write(b"\0" * ((-nb) % align))
            fdst.flush()
            os.fsync(fdst.fileno())

        # 4. Mandatory 100% ALL-SLAB CPU dequantization verification ON .tmp BEFORE atomic os.replace!
        verify_assembled_gguf_cpu(
            tmp_out, src_hdr, lib, resolved_fmts, hess_used_by_tensor,
            pis_by_tensor, tensor_to_norm, norm_pis_by_name,
            args.min_cos, args.min_cos_override,
            verify_workers=args.verify_workers,
        )
        os.replace(tmp_out, out_path)

        # Clean owned work subdir WHILE STILL HOLDING BOTH locks!
        if args.clean_work:
            safe_remove_owned_work_dir_while_locked(owned_dir)
    finally:
        if lock_f is not None:
            try:
                _funlock(lock_f)
            finally:
                lock_f.close()
        # Keep out_lock_path persistent (never unlink an active POSIX flock inode!)
        try:
            _funlock(out_lock_f)
        finally:
            out_lock_f.close()

    print(
        f"[encode_v3_driver] SUCCESS: wrote verified GGUF -> {out_path} ({out_path.stat().st_size / 1e9:.3f} GB) "
        f"[encoded={n_encoded}, resumed={n_resumed}, ait_meta={ait_types_present}]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
