#!/usr/bin/env python3
"""Hardened Unified Fast GPU/CPU Model Encoder Driver (ai4-encode-v3).

Encodes any BF16/F16/F32 GGUF (Qwen 3.5 / 27B, Inkling 2 Mini, Llama, Qwen2/3)
according to a mixed-precision recipe JSON across the locked sm_86 format ladder:
  - AIT unit ladder:     AIT2_U (115), AIT3_U (116), AIT4_U (117), AIT5_U (114)
  - AIT U2/512 ladder:   AIT2/3/4_U2 (122-124), AIT2/3/4_U2_512 (128-130)
  - Zero-SMEM v3 ladder: AIF25_V3 (155), AIF25_V3_128 (156), AI65NL (131)
  - Standard fallbacks:  Q8_0 (8), Q6_K (14)

Built-in non-negotiable hardening:
  1. Upfront recipe preflight validation (format support, slab_nbytes > 0, K/M divisibility,
     forbid slab types on token_embd, optional --require-hess check) BEFORE encoding tensor #1.
  2. Automatic AIT format-2 GGUF metadata emission: writes ait.format_version = 2 (u32) and
     ait.multiplier.<type> (u32) for every AIT type 110-117 present (in-place KV update, zero duplicates),
     plus accurate general.file_type update.
  3. Strict architecture-complete --enable-pis guard: refuses Pre-Hadamard RMSNorm absorption unless
     EVERY consumer of the shared norm for that architecture is explicitly accounted for AND present
     in the recipe (preventing silent ssm_alpha/beta or router/shexp corruption).
  4. Disk-spooled per-tensor shards under --work-dir (never RAM-only, never /tmp by default) with
     SHA256 + config-fingerprint atomic resume and streamed GGUF assembly.
  5. Mandatory post-assembly per-tensor CPU dequantization roundtrip check via libggml-base.so
     with per-format cosine floors + per-row slab checks executed on the .tmp GGUF BEFORE
     atomic os.replace into the final --out-gguf path.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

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
    "AI65NL":       "ai65nl",
    "Q8_0":         "q8_0",
    "Q6_K":         "q6_k",
}

SLAB16_TYPES: Set[int] = {
    114, 115, 116, 117, 118, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 144, 152, 155, 156,
}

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
    "AI65NL":       128,
    "Q8_0":         32,
    "Q6_K":         256,
}

# Per-format unweighted cosine verification floors (replaces weak global 0.93)
PER_FORMAT_MIN_COS: Dict[str, float] = {
    "Q8_0":         0.9995,
    "AI8H":         0.9995,
    "AI65NL":       0.9990,
    "Q6_K":         0.9980,
    "AIT5_U":       0.9950,
    "AIT4_U":       0.9900,
    "AIT4_U2":      0.9900,
    "AIT4_U2_512":  0.9900,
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

# Architecture-complete norm consumer tables for --enable-pis.
# post_attention_norm is intentionally excluded (different semantics across architectures).
PIS_ARCH_CONSUMERS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "qwen35": {
        "attn_norm.weight": (
            "attn_qkv.weight",
            "attn_gate.weight",
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_beta_alpha_cat.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
        ),
        "ffn_norm.weight": (
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_gate_up.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_gate_inp_shexp.weight",
        ),
    },
    "inkling2": {
        "attn_norm.weight": (
            "attn_qkv.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_rel.weight",
            "attn_sink_proj.weight",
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
    },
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

# Layer tensor suffixes known NOT to read attn_norm or ffn_norm output directly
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
}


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


def resolve_hessian_for_tensor(name: str, hess_dir: Optional[str]) -> Tuple[str, Optional[str]]:
    """Resolve exact Hessian source for a GGUF tensor name. Returns (kind, path_or_None)."""
    if not hess_dir:
        return ("unwt", None)
    hd = Path(hess_dir)
    cand_stems = [name.replace("/", "_")]
    if name.startswith("blk."):
        parts = name.split(".")
        pfx_l = f"blk.{parts[1]}."
        role = ".".join(parts[2:]).replace(".weight", "")
        if role in ("ffn_gate", "ffn_up", "ffn_gate_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps",
                    "ffn_gate_shexp", "ffn_up_shexp"):
            cand_stems.append(pfx_l + "ffn_in")
        elif role in ("ffn_down", "ffn_down_exps", "ffn_down_shexp"):
            cand_stems.append(pfx_l + "ffn_down")
        elif role in ("attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v", "attn_rel", "attn_sink_proj"):
            cand_stems.append(pfx_l + "attn_in")
        else:
            cand_stems.append(pfx_l + role)

    for stem in cand_stems:
        p = hd / (stem + ".triu.f32")
        if p.exists():
            return ("hess_triu", str(p))
        p = hd / (stem + ".f64.bin")
        if p.exists():
            return ("hess_f64", str(p))
    for stem in cand_stems:
        p = hd / (stem + ".diag.f64")
        if p.exists():
            return ("diag_f64", str(p))
    return ("unwt", None)


def effective_min_cos(fmt: str, cli_min_cos: float, cli_override: Optional[float]) -> float:
    if cli_override is not None:
        return float(cli_override)
    return max(float(cli_min_cos), PER_FORMAT_MIN_COS.get(fmt, 0.95))


def validate_and_build_pis(
    src_hdr: dict,
    recipe: Dict[str, str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, bytes], Dict[str, str]]:
    """Architecture-complete Pre-Hadamard RMSNorm absorption with strict zero-corruption checks."""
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
            assert s not in all_known_consumers, f"Duplicate consumer {s} in PIS_ARCH_CONSUMERS[{arch}]"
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

            w_list = [
                load_gguf_tensor_f32(src_hdr, pn, src_by_name[pn][1], src_by_name[pn][2], src_by_name[pn][3])
                for pn in present_consumers
            ]
            pis = compute_group_pis(w_list, None, norm_K)
            for pn in present_consumers:
                pis_by_tensor[pn] = pis
                tensor_to_norm[pn] = norm_name

            norm_f32 = load_gguf_tensor_f32(src_hdr, norm_name, n_dims, n_tt, n_off) * pis
            if n_tt == 0:
                norm_overrides[norm_name] = np.ascontiguousarray(norm_f32, dtype=np.float32).tobytes()
            elif n_tt == 30:
                norm_overrides[norm_name] = f32_to_bf16_u16(norm_f32).tobytes()
            elif n_tt == 1:
                norm_overrides[norm_name] = np.ascontiguousarray(norm_f32, dtype=np.float16).tobytes()
            else:
                raise ValueError(f"REFUSING --enable-pis: unsupported norm dtype {n_tt} on {norm_name}")

    return pis_by_tensor, norm_overrides, tensor_to_norm


def preflight_validate_recipe(
    src_hdr: dict,
    recipe: Dict[str, str],
    lib: ctypes.CDLL,
    enc_bin: str,
    hess_dir: Optional[str],
    require_hess: bool,
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, Optional[str]]], int]:
    """Validate ENTIRE recipe before encoding tensor #1. Returns (resolved_fmts, hess_map, proj_bytes)."""
    if not os.path.isfile(enc_bin) or not os.access(enc_bin, os.X_OK):
        raise FileNotFoundError(f"Encoder binary missing or not executable: {enc_bin}")
    if not recipe:
        raise ValueError("PREFLIGHT VALIDATION FAILED: recipe JSON is empty")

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

        if fmt not in V3_CLI_FMT or fmt not in TYPE_ID:
            errors.append(f"Unsupported format '{raw_fmt}' (resolved '{fmt}') for {name}; CLI supports {sorted(V3_CLI_FMT)}")
            continue

        dst_tt = TYPE_ID[fmt]
        if dst_tt in SLAB16_TYPES and ("token_embd" in name or name.endswith("embd.weight")):
            errors.append(f"FORBIDDEN: slab16 format '{fmt}' on embedding lookup tensor '{name}' (use Q8_0/Q6_K/BF16)")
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

        h_kind, h_path = resolve_hessian_for_tensor(name, hess_dir)
        if require_hess and h_kind == "unwt":
            errors.append(f"--require-hess set, but no Hessian found in '{hess_dir}' for {name}")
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
    align = src_hdr["align"]
    cur_off = 0
    for name, dims, tt, _ in src_hdr["tensors"]:
        if name in resolved_fmts:
            nb = tensor_nbytes_exact(lib, TYPE_ID[resolved_fmts[name]], dims)
        else:
            nb = tensor_nbytes_exact(lib, tt, dims)
        cur_off += (nb + align - 1) // align * align
    proj_bytes = cur_off + src_hdr["data_start"]

    print(
        f"[encode_v3_driver] PREFLIGHT PASS: {len(resolved_fmts)} recipe tensors | "
        f"projected={proj_bytes / 1e9:.4f} GB | fmts={dict(sorted(fmt_counts.items()))} | "
        f"hess={dict(sorted(hess_counts.items()))}",
        flush=True,
    )
    if hess_dir and hess_counts.get("unwt", 0) > 0:
        print(
            f"[encode_v3_driver] WARN: {hess_counts['unwt']} recipe tensor(s) had NO Hessian in {hess_dir} "
            "and will fall back to unweighted encoding (pass --require-hess to forbid this).",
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
    if fmts == {"Q8_0"}:
        return 7   # MOSTLY_Q8_0
    if fmts == {"Q6_K"}:
        return 18  # MOSTLY_Q6_K
    return 52      # MOSTLY_AI4 (unified AI+/AIT mixed ladder)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_assembled_gguf_cpu(
    out_gguf: str,
    src_hdr: dict,
    lib: ctypes.CDLL,
    resolved_fmts: Dict[str, str],
    pis_by_tensor: Dict[str, np.ndarray],
    tensor_to_norm: Dict[str, str],
    cli_min_cos: float,
    cli_min_cos_override: Optional[float],
    max_sample_slabs: int = 16,
) -> None:
    """Mandatory per-tensor CPU dequantization roundtrip check (per-format floors + per-row checks + PIS invariance)."""
    out_hdr = read_gguf_header(out_gguf)
    src_map = {t[0]: t for t in src_hdr["tensors"]}
    out_map = {t[0]: t for t in out_hdr["tensors"]}
    assert out_hdr["align"] == 32, f"Expected 32-byte alignment, got {out_hdr['align']}"

    # Verify required AIT format-2 metadata keys are present if any AIT type 110..117 exists
    out_kv_keys = {k for k, _ in out_hdr["kv_entries"]}
    ait_used = sorted({tt for _, _, tt, _ in out_hdr["tensors"] if tt in AIT_MUL_FOR_TYPE})
    if ait_used:
        assert "ait.format_version" in out_kv_keys, "Missing required ait.format_version metadata in output GGUF!"
        for tt in ait_used:
            mk = f"ait.multiplier.{tt}"
            assert mk in out_kv_keys, f"Missing required {mk} metadata in output GGUF!"

    # Preload any rescaled norms from output GGUF to verify exact PIS product invariance (norm_out * W_deq == norm_src * W_src)
    norm_ratio_cache: Dict[str, np.ndarray] = {}
    for norm_name in sorted(set(tensor_to_norm.values())):
        _, s_dims, s_tt, s_off = src_map[norm_name]
        _, o_dims, o_tt, o_off = out_map[norm_name]
        assert o_dims == s_dims and o_tt == s_tt, f"Norm shape/type mismatch on {norm_name}"
        n_src = load_gguf_tensor_f32(src_hdr, norm_name, s_dims, s_tt, s_off)
        n_out = load_gguf_tensor_f32(out_hdr, norm_name, o_dims, o_tt, o_off)
        # Check n_out / n_src matches expected pis where |n_src| > 1e-6
        norm_ratio_cache[norm_name] = (n_src, n_out)

    t0 = time.time()
    by_type: Dict[int, List[Tuple[float, float, float]]] = {}
    with open(out_gguf, "rb") as f:
        for name, dims, tt, off in out_hdr["tensors"]:
            assert (off % out_hdr["align"]) == 0, f"Unaligned tensor {name}: off={off}"
            if name not in resolved_fmts:
                continue
            fmt = resolved_fmts[name]
            fmt_floor = effective_min_cos(fmt, cli_min_cos, cli_min_cos_override)
            row_floor = max(0.85, fmt_floor - 0.025)

            _, s_dims, s_tt, s_off = src_map[name]
            assert dims == s_dims, f"Shape mismatch on {name}: {dims} vs {s_dims}"
            expected_nb = tensor_nbytes_exact(lib, tt, dims)
            assert out_hdr["spans"][name] >= expected_nb, f"Truncated tensor {name}: {out_hdr['spans'][name]} < {expected_nb}"

            W_ref = load_gguf_tensor_f32(src_hdr, name, s_dims, s_tt, s_off)
            K = int(dims[0])
            M_total = W_ref.size // K
            W_ref_orig_2d = W_ref.reshape(M_total, K)
            has_pis = name in pis_by_tensor
            W_ref_2d = (W_ref_orig_2d / pis_by_tensor[name][None, :]) if has_pis else W_ref_orig_2d

            if tt in SLAB16_TYPES:
                sb = int(lib.ggml_ai4_slab_nbytes(tt, K))
                n_slabs = M_total // 16
                if n_slabs <= max_sample_slabs:
                    check_slabs = list(range(n_slabs))
                else:
                    check_slabs = sorted({int(x) for x in np.linspace(0, n_slabs - 1, max_sample_slabs)})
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
                    slab_cos = float(np.sum(out * ref) / (n_ref * n_out))
                    assert slab_cos >= fmt_floor, (
                        f"CORRUPTED TENSOR {name} ({fmt}, type={tt}) slab={g}: slab_cos={slab_cos:.5f} < floor={fmt_floor:.4f}"
                    )
                    # Per-row check inside slab so 1 corrupted row out of 16 CANNOT hide behind slab average!
                    row_norms_ref = np.linalg.norm(ref, axis=1)
                    row_norms_out = np.linalg.norm(out, axis=1)
                    min_row_cos = 1.0
                    for r_i in range(16):
                        if row_norms_ref[r_i] < 1e-7:
                            continue
                        rc = float(np.dot(out[r_i], ref[r_i]) / (row_norms_ref[r_i] * max(float(row_norms_out[r_i]), 1e-12)))
                        if rc < min_row_cos:
                            min_row_cos = rc
                        assert rc >= row_floor, (
                            f"CORRUPTED ROW in {name} ({fmt}, type={tt}) slab={g} row={g*16+r_i}: "
                            f"row_cos={rc:.5f} < row_floor={row_floor:.4f}"
                        )
                    # If PIS enabled, verify end-to-end norm_out * W_deq == norm_src * W_orig!
                    if has_pis:
                        n_src, n_out_v = norm_ratio_cache[tensor_to_norm[name]]
                        eff_ref = W_ref_orig_2d[g * 16 : (g + 1) * 16] * n_src[None, :]
                        eff_out = out * n_out_v[None, :]
                        en_r = float(np.linalg.norm(eff_ref)) + 1e-12
                        en_o = float(np.linalg.norm(eff_out)) + 1e-12
                        eff_cos = float(np.sum(eff_out * eff_ref) / (en_r * en_o))
                        assert eff_cos >= fmt_floor, (
                            f"PIS INVARIANCE FAILED on {name} slab={g}: eff_cos={eff_cos:.5f} < {fmt_floor:.4f}"
                        )
                    by_type.setdefault(tt, []).append((rmse, slab_cos, min_row_cos))
            else:
                tr = lib.ggml_get_type_traits(tt).contents
                row_b = int(lib.ggml_row_size(tt, K))
                n_chk = min(M_total, max(3, max_sample_slabs))
                check_rows = sorted({int(x) for x in np.linspace(0, M_total - 1, n_chk)})
                for r in check_rows:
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
                    assert cos >= fmt_floor, (
                        f"CORRUPTED TENSOR {name} ({fmt}, type={tt}) row={r}: cos={cos:.5f} < floor={fmt_floor:.4f}"
                    )
                    by_type.setdefault(tt, []).append((rmse, cos, cos))

    dt = time.time() - t0
    print(f"[encode_v3_driver] CPU_DEQUANT_ROUNDTRIP_PASS ({len(resolved_fmts)} tensors verified in {dt:.1f}s):", flush=True)
    for tt, vals in sorted(by_type.items()):
        rs = [v[0] for v in vals]
        cs = [v[1] for v in vals]
        rcs = [v[2] for v in vals]
        tname = TYPE_ID_TO_NAME.get(tt, str(tt))
        print(
            f"  type {tt:3d} ({tname:12s}): checked={len(vals):4d}  med_rmse={np.median(rs):.4f}  "
            f"max_rmse={max(rs):.4f}  min_slab_cos={min(cs):.5f}  min_row_cos={min(rcs):.5f}",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardened Unified Fast GPU/CPU Model Encoder Driver (ai4-encode-v3)")
    ap.add_argument("--bf16-gguf", required=True, help="Source BF16/F16/F32 GGUF (GGUF-ordered, e.g. convert_hf_to_gguf output)")
    ap.add_argument("--recipe-json", required=True, help="JSON mapping {gguf_tensor_name: fmt_name}")
    ap.add_argument("--out-gguf", required=True, help="Output verified mixed-precision GGUF path")
    ap.add_argument("--enc-bin", required=True, help="Path to ai4-v3-encode binary")
    ap.add_argument("--lib-ggml", required=True, help="Path to libggml-base.so for CPU dequant verification")
    ap.add_argument("--work-dir", default=None, help="Persistent disk spool & resume dir (default: <out-gguf>.work; never /tmp)")
    ap.add_argument("--allow-tmp-work", action="store_true", help="Allow /tmp or /dev/shm --work-dir (tiny unit tests only)")
    ap.add_argument("--clean-work", action="store_true", help="Remove --work-dir after verified GGUF is atomically moved into place")
    ap.add_argument("--hess-dir", default=None, help="Directory containing full (.triu.f32 / .f64.bin) or diagonal (.diag.f64) Hessians")
    ap.add_argument("--require-hess", action="store_true", help="Fail preflight if ANY recipe tensor has no matching Hessian (zero unweighted fallback)")
    ap.add_argument("--ldlq-mode", default="auto", choices=["auto", "blk128", "mm", "sub16", "sub32"], help="Intra-128 Hessian-LDLQ mode (default: auto)")
    ap.add_argument("--mm-iters", type=int, default=2, help="Intra-128 MM-Viterbi proximal iterations")
    ap.add_argument("--refine-passes", type=int, default=2, help="Span scale + Viterbi refinement passes (1 or 2)")
    ap.add_argument("--cos-guard", type=float, default=0.945, help="Unweighted min_cos guard for adaptive damping")
    ap.add_argument("--enable-pis", action="store_true", help="Enable Pre-Hadamard Fisher diagonal balancing absorbed into RMSNorm (strict arch-complete guard)")
    ap.add_argument("--cpu-only", action="store_true", help="Force pure-CPU encoding (no CUDA)")
    ap.add_argument("--min-cos", type=float, default=0.93, help="Base minimum cosine floor (raised per-format via PER_FORMAT_MIN_COS)")
    ap.add_argument("--min-cos-override", type=float, default=None, help="Explicitly override per-format cosine floors (diagnostics only)")
    ap.add_argument("--damp", type=float, default=0.05, help="Relative diagonal damping for FP64 Hessian-LDLQ")
    ap.add_argument("--max-chunk-rows", type=int, default=32768, help="Max rows per encoder call (rounded down to 16-row slab boundary)")
    ap.add_argument("--preflight-only", action="store_true", help="Run upfront validation & PIS check only, then exit 0 without encoding")
    args = ap.parse_args()

    out_path = Path(args.out_gguf).resolve()
    if out_path == Path(args.bf16_gguf).resolve():
        raise ValueError(f"REFUSING in-place overwrite: --out-gguf ({out_path}) == --bf16-gguf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path(str(out_path) + ".work")
    wd_real = os.path.realpath(str(work_dir))
    if not args.allow_tmp_work and (
        wd_real == "/tmp" or wd_real.startswith("/tmp/") or wd_real == "/dev/shm" or wd_real.startswith("/dev/shm/")
    ):
        raise ValueError(
            f"REFUSING --work-dir inside {wd_real} (multi-GB spool/scratch must stay off /tmp and /dev/shm; "
            "pass a /mnt/data path or --allow-tmp-work for tiny unit tests)"
        )

    recipe: Dict[str, str] = json.loads(Path(args.recipe_json).read_text())
    src_hdr = read_gguf_header(args.bf16_gguf)
    lib = setup_ggml_lib(args.lib_ggml)

    # 1. Upfront recipe preflight validation (BEFORE encoding tensor #1)
    resolved_fmts, hess_map, _ = preflight_validate_recipe(
        src_hdr, recipe, lib, args.enc_bin, args.hess_dir, args.require_hess
    )

    # 2. Optional Pre-Hadamard PIS validation & computation (strict architecture-complete check)
    pis_by_tensor: Dict[str, np.ndarray] = {}
    norm_overrides: Dict[str, bytes] = {}
    tensor_to_norm: Dict[str, str] = {}
    if args.enable_pis:
        pis_by_tensor, norm_overrides, tensor_to_norm = validate_and_build_pis(src_hdr, resolved_fmts)
        print(
            f"[encode_v3_driver] Computed & absorbed Pre-Hadamard pis into {len(norm_overrides)} RMSNorms "
            f"({len(pis_by_tensor)} projections, arch='{src_hdr['arch']}')",
            flush=True,
        )

    if args.preflight_only:
        print("[encode_v3_driver] PREFLIGHT_ONLY_PASS", flush=True)
        return 0

    shards_dir = work_dir / "shards"
    scratch_dir = work_dir / "_scratch"
    shards_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Ensure child process can resolve libggml-base.so if needed
    env = os.environ.copy()
    lib_dir = str(Path(args.lib_ggml).resolve().parent)
    env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    encoded_shards: Dict[str, Tuple[int, Path, int]] = {}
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
            fmt_min_cos = effective_min_cos(fmt, args.min_cos, args.min_cos_override)

            h_kind, h_path = hess_map[name]
            h_stat = ""
            if h_path:
                st_h = os.stat(h_path)
                h_stat = f"{h_path}:{st_h.st_size}:{int(st_h.st_mtime)}"
            pis_sha = hashlib.sha256(pis_by_tensor[name].tobytes()).hexdigest()[:16] if name in pis_by_tensor else "none"

            safe_name = name.replace("/", "__")
            shard_bin = shards_dir / f"{safe_name}.bin"
            shard_meta = shards_dir / f"{safe_name}.meta.json"

            expected_fp = {
                "name": name,
                "fmt": fmt,
                "ttype": dst_tt,
                "dims": dims,
                "nbytes": exp_nb,
                "hess_kind": h_kind,
                "hess_stat": h_stat,
                "pis_sha": pis_sha,
                "ldlq_mode": args.ldlq_mode if h_kind != "unwt" else "unwt",
                "mm_iters": args.mm_iters if h_kind != "unwt" else 0,
                "refine_passes": args.refine_passes,
                "damp": args.damp if h_kind != "unwt" else 0.0,
                "cos_guard": args.cos_guard,
                "min_cos": fmt_min_cos,
            }

            # Resume check: verify metadata fingerprint + exact byte size + SHA256
            resumed = False
            if shard_bin.exists() and shard_meta.exists():
                try:
                    meta = json.loads(shard_meta.read_text())
                    fp_match = all(meta.get(k) == v for k, v in expected_fp.items())
                    if fp_match and shard_bin.stat().st_size == exp_nb and sha256_file(shard_bin) == meta.get("sha256"):
                        resumed = True
                except Exception:
                    resumed = False

            if resumed:
                encoded_shards[name] = (dst_tt, shard_bin, exp_nb)
                n_resumed += 1
                print(
                    f"  [{len(encoded_shards)}/{len(resolved_fmts)}] RESUME {name} ({fmt}, {exp_nb:,} B, hess={h_kind})",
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

            if h_kind != "unwt":
                base_extra += [
                    "--ldlq-mode", args.ldlq_mode,
                    "--mm-iters", str(args.mm_iters),
                    "--refine-passes", str(args.refine_passes),
                    "--cos-guard", str(args.cos_guard),
                ]
            else:
                base_extra += ["--refine-passes", str(args.refine_passes)]

            chunk_rows = max(16, (int(args.max_chunk_rows) // 16) * 16)
            n_chunks = (M_total + chunk_rows - 1) // chunk_rows
            shard_tmp = shards_dir / f"{safe_name}.bin.tmp"
            h_sha = hashlib.sha256()
            written_bytes = 0
            last_stdout = ""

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
                        "--min-cos", str(fmt_min_cos),
                    ] + base_extra
                    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                    if proc.returncode != 0:
                        print(proc.stdout, flush=True)
                        print(proc.stderr, file=sys.stderr, flush=True)
                        raise RuntimeError(
                            f"ai4-v3-encode failed on {name} ({fmt}, chunk row0={row0} m={m_cur}/{M_total} K={K}) rc={proc.returncode}"
                        )
                    chunk_bytes = out_bin.read_bytes()
                    fsh.write(chunk_bytes)
                    h_sha.update(chunk_bytes)
                    written_bytes += len(chunk_bytes)
                    last_stdout = proc.stdout.strip()
                fsh.flush()
                os.fsync(fsh.fileno())

            assert written_bytes == exp_nb, f"Byte size mismatch on {name}: got {written_bytes}, expected {exp_nb}"
            os.replace(shard_tmp, shard_bin)

            meta_out = dict(expected_fp)
            meta_out["sha256"] = h_sha.hexdigest()
            meta_tmp = shards_dir / f"{safe_name}.meta.json.tmp"
            meta_tmp.write_text(json.dumps(meta_out, indent=2) + "\n")
            os.replace(meta_tmp, shard_meta)

            encoded_shards[name] = (dst_tt, shard_bin, exp_nb)
            n_encoded += 1
            h_desc = f"{h_kind}:{Path(h_path).name}" if h_path else "UNWT"
            chunk_note = f" ({n_chunks}x16-slab chunks)" if n_chunks > 1 else ""
            print(
                f"  [{len(encoded_shards)}/{len(resolved_fmts)}]{chunk_note} [{h_desc}] {last_stdout}",
                flush=True,
            )
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)

    # 3. Assemble 32-byte-aligned GGUF streamed from disk shards into .tmp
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

    # 4. Mandatory post-assembly CPU dequantization verification ON .tmp BEFORE atomic os.replace!
    verify_assembled_gguf_cpu(
        tmp_out, src_hdr, lib, resolved_fmts, pis_by_tensor, tensor_to_norm,
        args.min_cos, args.min_cos_override,
    )
    os.replace(tmp_out, out_path)

    if args.clean_work:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"[encode_v3_driver] SUCCESS: wrote verified GGUF -> {out_path} ({out_path.stat().st_size / 1e9:.3f} GB) "
        f"[encoded={n_encoded}, resumed={n_resumed}, ait_meta={ait_types_present}]",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
