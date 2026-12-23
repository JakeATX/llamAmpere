#!/usr/bin/env python3
"""Colab A100 end-to-end Delta-KL probe harness & autonomous pilot driver for Mistral 5 Nano (95B-A7B).

Measures REAL output-logit Forward-KL deltas on nano_e21 (Coding / Agentic / RAG) — NOT MSE proxies —
using tail-only forward passes from cached layer inputs h_{L-1} on A100 80 GB (where 41.30 GiB Nano
or 55.8 GiB native MXFP4 Nano fits 100% resident in VRAM).

Autonomous end-to-end pipeline (--stage all, crash-resumable, <= 25 CU target on Colab A100):
  Stage 0 (smoke):    load model, cache h_{L-1}, run 1 real non-expert swap + 1 real MoE layer swap,
                      assert finite non-zero dKL, and print measured s/swap budget projection.
  Stage 1 (nonexp):   exact end-to-end Forward-KL for every movable non-expert matrix
                      (192 attn, 56 shexp, 8 dense trunk FFN, 56 latent BF16, output.weight = 313 tensors)
                      across real encoded candidate slabs (BF16 / Q8_0 / AI8H / AI65NL / AIT4_U2_512 / AIF35_V3).
  Stage 2 (layers):   exact end-to-end Forward-KL per MoE layer (28 layers x {MXFP4->AIF35, AIF35->AIF25,
                      MXFP4->AIF25}) distributed across 512 experts by calibrated routing x gate_sq x Hessian
                      error score (normalized so sum_e dKL(L,e) == measured layer dKL).
  Stage 3 (boundary): run llama-amp-dkl pass 1 (Arm 1 2-way + Arm 2 3-way), re-probe contested boundary
                      experts around the exact target byte cutoff in micro-batches using true end-to-end
                      Forward-KL, then run pass 2 to emit:
                        - Arm 1 (v0.9.2.1-compat, 2-way experts MXFP4 <-> AIF25_V3 + non-experts): M5PLAN 2 + plan-file + JSON
                        - Arm 2 (v0.9.3-preview,  3-way experts MXFP4 <-> AIF35_V3 <-> AIF25_V3 + non-experts): JSON + TSV + plan-file
  Stage 4 (eval):     splice delta slabs into Arm 1 GGUF (<= target_bytes verified strictly), then run full
                      nano_e21 evaluation (12,288 scored tokens: 4,096 x 3 domains) for both Arm 1 and Arm 2.

Also provides CPU-only utilities:
  --byte-budget <gguf>    Read-only GGUF header audit showing exact movable byte headroom (no data read).
  --build-hybrid-probes   Combine Stage 1 + Stage 2 TSVs and calibrated Hessian TSVs into llama-amp-dkl input.
  --self-test             Run CPU-only end-to-end self-tests (Stages 0->4 on a tiny synthetic NemoChonk GGUF).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Exact GGML block geometry (blck_size, type_size) matching ggml/include/ggml.h & amp_mckp_alloc.cpp
TYPE_SPEC: Dict[str, Tuple[int, int]] = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "q8_0": (32, 34),
    "q6_k": (256, 210),
    "mxfp4": (32, 17),
    "nvfp4": (64, 36),
    "ai8h": (128, 132),
    "ai65nl": (128, 106),
    "ait5_u": (128, 82),
    "ait4_u2_512": (512, 258),
    "aif35_v3": (256, 114),
    "aif35_v3_128": (128, 58),
    "aif25_v3": (256, 82),
    "aif25_v3_128": (128, 42),
}

GGML_ID_TO_NAME: Dict[int, str] = {
    0: "f32",
    1: "f16",
    8: "q8_0",
    14: "q6_k",
    25: "i16",
    30: "bf16",
    39: "mxfp4",
    40: "nvfp4",
    114: "ait5_u",
    130: "ait4_u2_512",
    131: "ai65nl",
    151: "ai8h",
    155: "aif25_v3",
    156: "aif25_v3_128",
    157: "aif35_v3",
    158: "aif35_v3_128",
}

NAME_TO_GGML_ID: Dict[str, int] = {v: k for k, v in GGML_ID_TO_NAME.items()}

NANO_TARGET_EXACT_BYTES = 44_340_565_248  # 41.2954 GiB exact (Mistral-5-Nano-95B-A7B-ATX-AI4-3.56bpw.gguf)
NANO_PAIR_NE = 2 * 768 * 4096             # 6,291,456 params per trunk expert pair (up + down)
NANO_MAT_NE = 768 * 4096                  # 3,145,728 params per expert matrix
NONEXP_LADDER_FULL = ("bf16", "q8_0", "ai8h", "ai65nl", "ait4_u2_512", "aif35_v3")
AI4_V3_ENCODE_FMTS = {"ait4_u2_512", "ait5_u", "ai65nl", "aif35_v3", "aif35_v3_128", "aif25_v3", "aif25_v3_128", "q8_0", "q6_k"}
SLICE_BENCH_V3_FMTS = {"ait4_u2_512", "ait5_u", "ai65nl", "ai8h", "aif35_v3", "aif35_v3_128", "aif25_v3", "aif25_v3_128"}
GGML_QUANTIZE_CHUNK_FMTS = {"q8_0", "ai8h", "ai65nl", "aif35_v3", "aif35_v3_128", "aif25_v3", "aif25_v3_128", "mxfp4"}
BUCKET_COLD_BIT = 0x8000


def tensor_nbytes(fmt: str, dims: Sequence[int]) -> Optional[int]:
    if fmt not in TYPE_SPEC:
        return None
    bs, ts = TYPE_SPEC[fmt]
    k = int(dims[0])
    m = int(dims[1]) if len(dims) >= 2 else 1
    if k % bs != 0:
        return None
    if fmt in ("ai8h", "ai65nl", "ait5_u", "ait4_u2_512", "aif35_v3", "aif35_v3_128", "aif25_v3", "aif25_v3_128") and (len(dims) < 2 or m % 16 != 0):
        return None
    ne = 1
    for d in dims:
        ne *= int(d)
    return (ne // bs) * ts


def resolve_fmt_for_shape(fmt: str, dims: Sequence[int]) -> Optional[str]:
    """Resolve v3 span-256 formats to _128 when K % 256 != 0 and K % 128 == 0; return None if incompatible."""
    f = fmt.lower()
    if len(dims) < 2:
        return None
    k, m = int(dims[0]), int(dims[1])
    if f == "aif35_v3" and (k % 256 != 0) and (k % 128 == 0):
        f = "aif35_v3_128"
    elif f == "aif25_v3" and (k % 256 != 0) and (k % 128 == 0):
        f = "aif25_v3_128"
    if tensor_nbytes(f, [k, m]) is None:
        return None
    return f


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _skip_val(f, t: int) -> None:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        f.seek(sizes[t], 1)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        if et in sizes:
            f.seek(sizes[et] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_val(f, et)
    else:
        raise ValueError(f"unknown GGUF KV type {t}")


def parse_gguf_header(path: str | Path) -> Tuple[int, str, List[Dict[str, object]]]:
    """Read-only GGUF header scan (zero tensor payload reads)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {ver}")
        arch = ""
        align = 32
        for _ in range(nkv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.architecture" and vt == 8:
                arch = _read_str(f)
            elif k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, vt)
        ts = []
        for _ in range(nt):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            ts.append({"name": name, "dims": dims, "type_id": tt, "type": GGML_ID_TO_NAME.get(tt, f"t{tt}"), "off": off})
        data_off = ((f.tell() + align - 1) // align) * align
        f.seek(0, 2)
        fsize = f.tell()
        order = sorted(range(len(ts)), key=lambda i: ts[i]["off"])
        for idx, ti in enumerate(order):
            nxt = ts[order[idx + 1]]["off"] if idx + 1 < len(order) else (fsize - data_off)
            ts[ti]["nbytes"] = nxt - ts[ti]["off"]
        return fsize, arch, ts


def _parse_gguf_header_raw_kvs(path: str | Path) -> Tuple[int, int, int, bytes, int, List[Dict[str, object]]]:
    """Parse GGUF header returning exact verbatim KV bytes so spliced GGUFs lose zero metadata."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {ver}")
        kv_start = f.tell()
        align = 32
        for _ in range(nkv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, vt)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = f.read(kv_end - kv_start)
        ts = []
        for _ in range(nt):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            ts.append({"name": name, "dims": dims, "type_id": tt, "type": GGML_ID_TO_NAME.get(tt, f"t{tt}"), "off": off})
        data_off = ((f.tell() + align - 1) // align) * align
        f.seek(0, 2)
        fsize = f.tell()
        order = sorted(range(len(ts)), key=lambda i: ts[i]["off"])
        for idx, ti in enumerate(order):
            nxt = ts[order[idx + 1]]["off"] if idx + 1 < len(order) else (fsize - data_off)
            ts[ti]["nbytes"] = nxt - ts[ti]["off"]
        return ver, nkv, align, kv_raw, data_off, ts


def classify_nano_tensor(name: str, dims: Sequence[int]) -> str:
    if "_exps_hot" in name or "_exps_cold" in name or "_exps_perm" in name:
        return "trunk_exps"
    if name.startswith("blk.") and ("ffn_up_exps" in name or "ffn_down_exps" in name):
        parts = name.split(".")
        if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) == 40:
            return "blk40_exps"
        return "trunk_exps"
    if name == "token_embd.weight":
        return "token_embd"
    if name == "output.weight":
        return "output"
    if name.startswith("blk.40."):
        return "blk40_nonexp"
    if "ffn_gate_inp" in name:
        return "router"
    if "ffn_latent" in name:
        return "latent"
    if "_shexp" in name:
        return "shexp"
    if re.match(r"blk\.\d+\.ffn_(up|down)\.weight$", name):
        return "dense_ffn"
    if "norm" in name or "hc_" in name or "ssm_conv1d" in name:
        return "pinned_struct"
    if "indexer.attn_" in name:
        return "indexer"
    if "ssm_alpha" in name or "ssm_beta" in name:
        return "ssm_ab"
    if "attn_" in name:
        return "attn"
    return "other"


def is_movable_nonexp_tensor(name: str, dims: Sequence[int], ttype: str) -> bool:
    if len(dims) < 2 or ttype == "f32":
        return False
    cat = classify_nano_tensor(name, dims)
    return cat in ("attn", "shexp", "dense_ffn", "latent", "output")


def compute_byte_budget_report(gguf_path: str | Path) -> Dict[str, object]:
    fsize, arch, ts = parse_gguf_header(gguf_path)
    cats = defaultdict(list)
    for t in ts:
        cats[classify_nano_tensor(str(t["name"]), t["dims"])].append(t)

    report = {
        "file": str(gguf_path),
        "file_bytes": fsize,
        "file_gib": round(fsize / 1024**3, 6),
        "arch": arch,
        "categories": {},
    }
    for cat in ("attn", "shexp", "dense_ffn", "latent", "output", "token_embd", "router", "blk40_exps"):
        items = [t for t in cats[cat] if (len(t["dims"]) >= 2 and str(t["type"]) != "f32") or cat == "router"]
        if not items:
            continue
        cur_b = sum(int(t["nbytes"]) for t in items)
        deltas = {}
        for tgt in ("bf16", "q8_0", "ai8h", "ai65nl", "ait5_u", "ait4_u2_512", "aif35_v3", "aif25_v3"):
            vals = [tensor_nbytes(resolve_fmt_for_shape(tgt, t["dims"]) or "", t["dims"]) for t in items]
            if all(v is not None for v in vals):
                deltas[tgt] = sum(vals) - cur_b
            else:
                deltas[tgt] = None
        report["categories"][cat] = {
            "count": len(items),
            "cur_bytes": cur_b,
            "cur_mib": round(cur_b / 1048576.0, 2),
            "cur_types": sorted(set(str(t["type"]) for t in items)),
            "delta_bytes": deltas,
        }
    return report


def print_byte_budget_report(rep: Dict[str, object]) -> None:
    print(f"FILE: {rep['file']} ({rep['file_bytes']} B = {rep['file_gib']:.4f} GiB, arch={rep['arch']})")
    print(f"{'Category':14s} {'cnt':>3s} {'CurMiB':>8s} {'->AI8H':>9s} {'->AI65NL':>9s} {'->AIT5_U':>9s} {'->AIT4_512':>10s} {'->AIF35':>9s}")
    for cat, info in rep["categories"].items():
        d = info["delta_bytes"]
        def fmt(k: str) -> str:
            v = d.get(k)
            return f"{v/1048576.0:+9.2f}" if v is not None else f"{'n/a':>9s}"
        def fmt10(k: str) -> str:
            v = d.get(k)
            return f"{v/1048576.0:+10.2f}" if v is not None else f"{'n/a':>10s}"
        print(f"{cat:14s} {info['count']:3d} {info['cur_mib']:8.2f} {fmt('ai8h')} {fmt('ai65nl')} {fmt('ait5_u')} {fmt10('ait4_u2_512')} {fmt('aif35_v3')}")
    mx = tensor_nbytes("mxfp4", [768, 4096, 1]) * 2
    a35 = tensor_nbytes("aif35_v3", [768, 4096, 1]) * 2
    a25 = tensor_nbytes("aif25_v3", [768, 4096, 1]) * 2
    print(f"\nExpert pair deltas: MXFP4->AIF35={a35-mx:+d} B ({(a35-mx)/1048576:+.4f} MiB) | "
          f"AIF35->AIF25={a25-a35:+d} B ({(a25-a35)/1048576:+.4f} MiB) | "
          f"MXFP4->AIF25={a25-mx:+d} B ({(a25-mx)/1048576:+.4f} MiB)")
    print(f"blk.40 512 pairs MXFP4->AIF25: {(a25-mx)*512:+d} B ({(a25-mx)*512/1048576:+.2f} MiB exact = 512 trunk pairs)")


def _compute_movable_target_bytes(
    gguf_path: Path,
    total_target_bytes: int,
    movable_nonexp_names: Sequence[str],
    moe_layers: Sequence[int],
    n_expert: int,
    header_pad_bytes: int = 1024 * 1024,
) -> Tuple[int, Dict[str, int]]:
    """Compute exact byte budget available to movable non-experts + trunk MoE pairs inside total_target_bytes."""
    _ver, _nkv, align, _kv, data_off, ts = _parse_gguf_header_raw_kvs(gguf_path)
    movable_set = set(movable_nonexp_names)
    moe_set = set(moe_layers)
    pinned_b = 0
    blk40_b = 0
    for t in ts:
        name = str(t["name"])
        dims = t["dims"]
        nb = int(t["nbytes"])
        if name in movable_set:
            continue
        m = re.match(r"blk\.(\d+)\.ffn_(up|down)_exps(_hot|_cold)?\.weight$", name)
        if m and int(m.group(1)) in moe_set:
            continue
        if re.match(r"blk\.(\d+)\.ffn_exps_perm\.weight$", name) and int(name.split(".")[1]) in moe_set:
            continue
        if classify_nano_tensor(name, dims) == "blk40_exps":
            rfmt = resolve_fmt_for_shape("aif25_v3", dims)
            b25 = tensor_nbytes(rfmt, dims) if rfmt else nb
            blk40_b += b25 if b25 is not None else nb
            continue
        pinned_b += nb
    # Include exact alignment padding budget for split perm tensors (2 * n_expert bytes per MoE layer + alignment)
    perm_b = len(moe_layers) * (((n_expert * 2) + align - 1) // align) * align
    reserve_b = data_off + header_pad_bytes + perm_b
    movable_target = total_target_bytes - pinned_b - blk40_b - reserve_b
    info = {
        "total_target_bytes": total_target_bytes,
        "pinned_bytes": pinned_b,
        "blk40_target_bytes": blk40_b,
        "header_and_perm_reserve_bytes": reserve_b,
        "movable_target_bytes": movable_target,
    }
    if movable_target <= 0:
        raise ValueError(f"Non-positive movable target bytes: {info}")
    return movable_target, info


def nonexp_kls_to_edge_tsv(
    kls_tsv: Path,
    out_tsv: Path,
    *,
    allow_aif35: bool,
    allow_exp_formats: bool = False,
) -> int:
    """Convert Stage 1 absolute Forward-KL measurements into unbroken descending delta_kl edge chains."""
    # Rows: unit_id  format  bytes  kl  domain  layer  role  pinned
    by_unit: Dict[str, Dict[str, object]] = {}
    with open(kls_tsv, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if p[0] == "unit_id":
                continue
            uid, fmt, nb_s, kl_s, dom, layer_s, role, pin_s = p[:8]
            fl = fmt.lower()
            if not allow_aif35 and fl in ("aif35_v3", "aif35_v3_128"):
                continue
            if not allow_exp_formats and fl == "ait5_u":
                continue
            rec = by_unit.setdefault(
                uid, {"layer": int(layer_s), "role": role, "pinned": int(pin_s), "pts": defaultdict(dict)}
            )
            rec["pts"][dom][fl] = (int(nb_s), float(kl_s))

    n_rows = 0
    lines = ["# unit_id\tformat_cur\tformat_next\tbytes_cur\tbytes_next\tdelta_kl\tdomain\tlayer\texpert\tmatrix\trole\tpinned"]
    for uid in sorted(by_unit.keys()):
        rec = by_unit[uid]
        for dom in sorted(rec["pts"].keys()):
            # Sort strictly descending by bytes (keep unique byte sizes)
            items = sorted(((nb, fl, kl) for fl, (nb, kl) in rec["pts"][dom].items()), key=lambda x: (-x[0], x[1]))
            dedup: List[Tuple[int, str, float]] = []
            for it in items:
                if not dedup or it[0] < dedup[-1][0]:
                    dedup.append(it)
            if len(dedup) < 2:
                continue
            for i in range(len(dedup) - 1):
                bc, fc, kc = dedup[i]
                bn, fn_name, kn = dedup[i + 1]
                dkl = kn - kc
                lines.append(
                    f"{uid}\t{fc}\t{fn_name}\t{bc}\t{bn}\t{dkl:.10g}\t{dom}\t{rec['layer']}\t-\ttensor\t{rec['role']}\t{rec['pinned']}"
                )
                n_rows += 1
    _atomic_write_text(out_tsv, "\n".join(lines) + "\n")
    return n_rows


def build_hybrid_probe_tsv(
    nonexp_tsv: Path,
    layer_dkl_tsv: Path,
    gatesq_tsv: Optional[Path],
    scan_proxy_tsv: Optional[Path],
    counts_tsv: Optional[Path],
    arm: str,
    out_tsv: Path,
    allow_exp_formats: bool = False,
    allow_nonexp_aif35: Optional[bool] = None,
    n_expert: int = 512,
    expert_dims: Tuple[int, int] = (768, 4096),
    expert_overrides: Optional[Dict[Tuple[int, str, str, str, int], float]] = None,
    allow_uniform_proxy: bool = False,
) -> Dict[str, int]:
    """Merge exact Stage 1 non-expert dKL + Stage 2 layer-level dKL x calibrated Hessian expert weights."""
    assert arm in ("2way", "3way")
    if allow_nonexp_aif35 is None:
        allow_nonexp_aif35 = (arm == "3way")

    # Stage 2 layer-level measured dKL: layer  format_cur  format_next  domain  delta_kl
    layer_dkl: Dict[Tuple[int, str, str, str], float] = {}
    with open(layer_dkl_tsv, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if p[0] == "layer":
                continue
            layer_dkl[(int(p[0]), p[1].lower(), p[2].lower(), p[3])] = float(p[4])

    layers = sorted(set(k[0] for k in layer_dkl.keys()))
    doms = sorted(set(k[3] for k in layer_dkl.keys()))

    scores: Dict[Tuple[int, int], float] = {}
    if gatesq_tsv and gatesq_tsv.is_file() and scan_proxy_tsv and scan_proxy_tsv.is_file():
        ca_cnt: Dict[Tuple[int, int], float] = {}
        if counts_tsv and counts_tsv.is_file():
            with open(counts_tsv, encoding="utf-8") as f:
                for line in f:
                    if not line.strip() or line.startswith("#"):
                        continue
                    L, e, c = line.split()[:3]
                    ca_cnt[(int(L), int(e))] = float(c)

        raw_cnt: Dict[Tuple[int, int], float] = {}
        gate_sq: Dict[Tuple[int, int], float] = {}
        with open(gatesq_tsv, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                p = line.split()
                L, e, rc, g2 = int(p[0]), int(p[1]), float(p[2]), float(p[5])
                raw_cnt[(L, e)] = rc
                gate_sq[(L, e)] = g2

        proxy: Dict[Tuple[int, int], float] = defaultdict(float)
        with open(scan_proxy_tsv, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                p = line.rstrip("\n").split("\t")
                if p[2] != "aif25":
                    continue
                proxy[(int(p[0]), int(p[1]))] += float(p[3])

        for L in layers:
            for e in range(n_expert):
                g2 = gate_sq.get((L, e), 0.0)
                rc = max(raw_cnt.get((L, e), 1.0), 1.0)
                mean_g2 = g2 / rc
                w_route = (0.7 * ca_cnt[(L, e)] * mean_g2 + 0.3 * g2) if (L, e) in ca_cnt else g2
                err = proxy.get((L, e), 0.36)
                scores[(L, e)] = max(w_route * err, 1e-12)
    elif allow_uniform_proxy:
        print("[dkl_probe_nano] WARN: using uniform expert weights (--allow-uniform-proxy); real Nano runs require --gatesq-tsv + --scan-proxy-tsv")
        for L in layers:
            for e in range(n_expert):
                scores[(L, e)] = 1.0
    else:
        raise ValueError("Real Nano hybrid probe requires --gatesq-tsv and --scan-proxy-tsv (or pass --allow-uniform-proxy for synthetic tests)")

    layer_sum: Dict[int, float] = defaultdict(float)
    for (L, e), sc in scores.items():
        layer_sum[L] += sc

    k_exp, m_exp = expert_dims
    f35 = resolve_fmt_for_shape("aif35_v3", [k_exp, m_exp]) or "aif35_v3"
    f25 = resolve_fmt_for_shape("aif25_v3", [k_exp, m_exp]) or "aif25_v3"
    mx_b = int(tensor_nbytes("mxfp4", [k_exp, m_exp, 1])) * 2
    a35_b = int(tensor_nbytes(f35, [k_exp, m_exp, 1])) * 2
    a25_b = int(tensor_nbytes(f25, [k_exp, m_exp, 1])) * 2

    n_nonexp = 0
    n_exp = 0
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tsv.with_suffix(out_tsv.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fo:
        fo.write("# source_mode surrogate (stage1=exact_dkl, stage2=layer_dkl_x_calibrated_proxy)\n")
        fo.write("# unit_id\tformat_cur\tformat_next\tbytes_cur\tbytes_next\tdelta_kl\tdomain\tlayer\texpert\tmatrix\trole\tpinned\n")
        with open(nonexp_tsv, encoding="utf-8") as fn:
            for line in fn:
                if not line.strip() or line.startswith("#"):
                    continue
                p = line.rstrip("\n").split("\t")
                if p[0] == "unit_id":
                    continue
                fc_l, fn_l = p[1].lower(), p[2].lower()
                if not allow_exp_formats and ("ait5_u" in (fc_l, fn_l)):
                    continue
                if not allow_nonexp_aif35 and (fc_l in ("aif35_v3", "aif35_v3_128") or fn_l in ("aif35_v3", "aif35_v3_128")):
                    continue
                fo.write(line if line.endswith("\n") else line + "\n")
                n_nonexp += 1

        want_steps = [("mxfp4", f25, mx_b, a25_b)] if arm == "2way" else [
            ("mxfp4", f35, mx_b, a35_b),
            (f35, f25, a35_b, a25_b),
        ]
        for L in layers:
            den = layer_sum[L]
            for fc, fn_name, bc, bn in want_steps:
                for dom in doms:
                    dk_layer = layer_dkl.get((L, fc, fn_name, dom))
                    if dk_layer is None:
                        # Accept canonical aif35_v3/aif25_v3 alias from layer TSV
                        fc_a = "aif35_v3" if fc == "aif35_v3_128" else ("aif25_v3" if fc == "aif25_v3_128" else fc)
                        fn_a = "aif35_v3" if fn_name == "aif35_v3_128" else ("aif25_v3" if fn_name == "aif25_v3_128" else fn_name)
                        dk_layer = layer_dkl.get((L, fc_a, fn_a, dom))
                    if dk_layer is None:
                        raise ValueError(f"missing layer dKL row for L={L} {fc}->{fn_name} dom={dom}")
                    for e in range(n_expert):
                        ov_key = (L, fc, fn_name, dom, e)
                        if expert_overrides and ov_key in expert_overrides:
                            dk_e = expert_overrides[ov_key]
                        else:
                            dk_e = dk_layer * (scores[(L, e)] / den)
                        fo.write(f"exp:{L}:{e}\t{fc}\t{fn_name}\t{bc}\t{bn}\t{dk_e:.10g}\t{dom}\t{L}\t{e}\tpair\texpert\t0\n")
                        n_exp += 1
    os.replace(tmp, out_tsv)
    return {"nonexp_rows": n_nonexp, "expert_rows": n_exp}


class SlabStore:
    """Real candidate slab encoder & atomic cache (zero fake/placeholder data).

    Encoding backend order:
      - bf16 / f16 / f32: exact PyTorch IEEE RN cast
      - ai4-v3-encode binary (when supplied): Hessian-weighted GPU/CPU encoding for AI+ formats
      - libggml-base.so ggml_quantize_chunk(): exact native C encoders for q8_0, ai8h, ai65nl,
        aif35_v3, aif35_v3_128, aif25_v3, aif25_v3_128, mxfp4
      - optional --student-aif25-gguf: zero-cost reuse of already-encoded AIF25_V3 expert stacks
    """

    def __init__(
        self,
        swap_dir: Path,
        *,
        ai4_v3_encode_bin: Optional[Path] = None,
        hess_dir: Optional[Path] = None,
        lib_dir: Optional[Path] = None,
        student_aif25_gguf: Optional[Path] = None,
        cpu_encode_only: bool = False,
        require_weighted: bool = False,
        cal_name: Optional[str] = None,
    ):
        self.swap_dir = Path(swap_dir)
        self.swap_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = self.swap_dir / "tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.ai4_v3_encode_bin = Path(ai4_v3_encode_bin) if ai4_v3_encode_bin else None
        self.hess_dir = Path(hess_dir) if hess_dir else None
        self.cpu_encode_only = cpu_encode_only
        # require_weighted: AI+ slabs must come from a Hessian-weighted encoder (fresh or cached), never a silent unweighted one
        self.require_weighted = require_weighted
        self.cal_name = cal_name
        self.student_aif25_gguf = Path(student_aif25_gguf) if student_aif25_gguf else None
        self._ggml_base = self._load_ggml_base(lib_dir)

    @staticmethod
    def _load_ggml_base(lib_dir: Optional[Path]) -> Optional[ctypes.CDLL]:
        cands: List[Path] = []
        if lib_dir:
            cands.append(Path(lib_dir) / "libggml-base.so")
        for env_k in ("AMP_TRAIN_LIB", "AMP_TRAIN_CPU_LIB"):
            ev = os.environ.get(env_k, "").strip()
            if ev:
                cands.append(Path(ev).parent / "libggml-base.so")
        here = Path(__file__).resolve()
        cands.extend([
            here.parents[2] / "build" / "bin" / "libggml-base.so",
            here.parents[2] / "tools" / "amp-train" / "build" / "bin" / "libggml-base.so",
        ])
        for p in cands:
            if p.is_file():
                gb = ctypes.CDLL(str(p))
                gb.ggml_quantize_chunk.argtypes = [
                    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
                ]
                gb.ggml_quantize_chunk.restype = ctypes.c_size_t
                return gb
        return None

    def can_encode(self, fmt: str) -> bool:
        fl = fmt.lower()
        if fl in ("f32", "f16", "bf16"):
            return True
        if self.ai4_v3_encode_bin and self.ai4_v3_encode_bin.is_file() and fl in AI4_V3_ENCODE_FMTS:
            return True
        if self._ggml_base is not None and fl in GGML_QUANTIZE_CHUNK_FMTS:
            return True
        return False

    def cached_meta_ok(self, meta: Dict[str, object], rfmt: str, tid: int, exp_b: int, K: int, M: int, n_slices: int) -> bool:
        if not (meta.get("ggml_type") == tid and meta.get("nbytes") == exp_b and meta.get("K") == K and meta.get("M") == M and meta.get("n_slices") == n_slices):
            return False
        if not self.require_weighted or rfmt not in SLICE_BENCH_V3_FMTS:
            return True
        enc = meta.get("encoder")
        if enc in ("ai4_v3_encode_hess", "source_copy", "reused_student_aif25"):
            return True
        return enc == "ai4_v3_slice_bench_auto_blk8_cal" and (self.cal_name is None or meta.get("cal_file") == self.cal_name)

    def has_cached_slab(self, tgf, tensor_name: str, fmt: str) -> bool:
        """Return True iff a size- and provenance-valid slab for (tensor_name, fmt) is already cached."""
        spec = tgf.tensors.get(tensor_name)
        if spec is None:
            return False
        K, M, n_slices = spec.in_features, spec.out_features, spec.n_slices
        rfmt = resolve_fmt_for_shape(fmt, [K, M])
        if rfmt is None:
            return False
        tid = NAME_TO_GGML_ID[rfmt]
        exp_b = tensor_nbytes(rfmt, [K, M, n_slices])
        if exp_b is None:
            return False
        bin_p, meta_p = self.slab_paths(tensor_name, rfmt)
        if not (bin_p.is_file() and meta_p.is_file() and bin_p.stat().st_size == int(exp_b)):
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return self.cached_meta_ok(meta, rfmt, tid, int(exp_b), K, M, n_slices)

    def slab_paths(self, tensor_name: str, fmt: str) -> Tuple[Path, Path]:
        d = self.swap_dir / fmt.lower()
        sn = _safe_name(tensor_name)
        return d / f"{sn}.bin", d / f"{sn}.meta.json"

    def _find_hess_args(self, tensor_name: str, *, arch: str = "nemochonk") -> List[str]:
        if not self.hess_dir or not self.hess_dir.is_dir():
            return []
        enc_dir = str(Path(__file__).resolve().parents[1] / "ai4-v3-encode")
        if enc_dir not in sys.path:
            sys.path.insert(0, enc_dir)
        from hess_naming import resolve_hessian_in_dir

        # Strip optional "[e]" slice suffix for per-expert lookups
        t_clean = tensor_name
        exp_idx: Optional[int] = None
        ms = re.match(r"^(.+)\[(\d+)\]$", tensor_name)
        if ms:
            t_clean = ms.group(1)
            exp_idx = int(ms.group(2))
        kind, path = resolve_hessian_in_dir(t_clean, str(self.hess_dir), expert_idx=exp_idx, arch=arch)
        flag_map = {"hess_triu": "--hess-triu", "hess_f64": "--hess", "diag_f64": "--imatrix-diag"}
        if kind in flag_map and path:
            return [flag_map[kind], path]
        raise RuntimeError(
            f"Hessian not found in --hess-dir '{self.hess_dir}' for tensor '{tensor_name}' (resolved kind='{kind}'). "
            f"Refusing silent unweighted encoding."
        )

    def _encode_slice_bytes(self, tensor_name: str, fmt: str, w_f32_np, K: int, M: int) -> Tuple[bytes, str]:
        import numpy as np
        import torch

        fl = fmt.lower()
        exp_b = tensor_nbytes(fl, [K, M])
        if exp_b is None:
            raise ValueError(f"Incompatible format '{fl}' for {tensor_name} shape [K={K}, M={M}]")
        w = np.ascontiguousarray(w_f32_np, dtype=np.float32)
        if w.shape != (M, K):
            w = w.reshape(M, K)

        if fl == "f32":
            return w.astype("<f4", copy=False).tobytes(), "torch_f32"
        if fl == "f16":
            return torch.from_numpy(w).to(torch.float16).view(torch.uint8).numpy().tobytes(), "torch_f16"
        if fl == "bf16":
            return torch.from_numpy(w).to(torch.bfloat16).view(torch.uint8).numpy().tobytes(), "torch_bf16"

        # Prefer ai4-v3-encode when provided for Hessian-weighted AI+ formats (or mandatory AIT4_U2_512 / AIT5_U).
        use_cli = (
            self.ai4_v3_encode_bin is not None
            and self.ai4_v3_encode_bin.is_file()
            and fl in AI4_V3_ENCODE_FMTS
            and (fl in ("ait4_u2_512", "ait5_u", "q6_k") or self.hess_dir is not None or self._ggml_base is None or not self.cpu_encode_only)
        )
        if use_cli:
            in_bin = self.tmp_dir / f"{_safe_name(tensor_name)}_{fl}_{os.getpid()}.f32.bin"
            out_bin = self.tmp_dir / f"{_safe_name(tensor_name)}_{fl}_{os.getpid()}.enc.bin"
            try:
                in_bin.write_bytes(w.astype("<f4", copy=False).tobytes())
                cmd = [
                    str(self.ai4_v3_encode_bin),
                    "--in", str(in_bin), "--out", str(out_bin),
                    "--M", str(M), "--K", str(K), "--fmt", fl,
                ]
                if self.cpu_encode_only:
                    cmd.append("--cpu-only")
                hess_args = self._find_hess_args(tensor_name)
                if not hess_args and self.require_weighted and fl in SLICE_BENCH_V3_FMTS:
                    raise RuntimeError(f"Refusing unweighted ai4-v3-encode of '{tensor_name}' as {fl}: no --hess-dir Hessian and no Hessian-weighted cached slab")
                cmd.extend(hess_args)
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                data = out_bin.read_bytes()
                if len(data) != exp_b:
                    raise RuntimeError(f"ai4-v3-encode size mismatch for {tensor_name} {fl}: {len(data)} != {exp_b}")
                return data, ("ai4_v3_encode_hess" if hess_args else "ai4_v3_encode_unweighted")
            finally:
                for p in (in_bin, out_bin):
                    if p.exists():
                        p.unlink()

        if self._ggml_base is not None and fl in GGML_QUANTIZE_CHUNK_FMTS:
            if self.require_weighted and fl in SLICE_BENCH_V3_FMTS:
                raise RuntimeError(f"Refusing unweighted ggml_quantize_chunk encode of '{tensor_name}' as {fl}: a Hessian-weighted slab is required")
            tid = NAME_TO_GGML_ID[fl]
            dst = np.empty(exp_b, dtype=np.uint8)
            got = int(self._ggml_base.ggml_quantize_chunk(tid, w.ctypes.data, dst.ctypes.data, 0, M, K, None))
            if got != exp_b:
                raise RuntimeError(f"ggml_quantize_chunk({fl}) returned {got} != {exp_b} for {tensor_name}")
            return dst.tobytes(), "ggml_quantize_chunk"

        raise RuntimeError(f"No real encoder available for format '{fl}' on tensor '{tensor_name}'")

    def get_or_encode_tensor(
        self,
        tgf,
        tensor_name: str,
        fmt: str,
        *,
        force_slice_reuse: bool = True,
    ) -> Tuple[Path, int, int, int, int, int]:
        """Return (bin_path, ggml_type_id, K, M, n_slices, nbytes) for cached or freshly encoded real tensor slab."""
        spec = tgf.tensors[tensor_name]
        K, M, n_slices = spec.in_features, spec.out_features, spec.n_slices
        rfmt = resolve_fmt_for_shape(fmt, [K, M])
        if rfmt is None:
            raise ValueError(f"Incompatible format '{fmt}' for {tensor_name} [K={K}, M={M}]")
        tid = NAME_TO_GGML_ID[rfmt]
        exp_b = int(tensor_nbytes(rfmt, [K, M, n_slices]))
        bin_p, meta_p = self.slab_paths(tensor_name, rfmt)

        if bin_p.is_file() and meta_p.is_file() and bin_p.stat().st_size == exp_b:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if self.cached_meta_ok(meta, rfmt, tid, exp_b, K, M, n_slices):
                return bin_p, tid, K, M, n_slices, exp_b

        import numpy as np

        # If source tensor already matches requested format, copy exact bytes directly (zero re-quant error).
        if spec.ggml_type == tid:
            raw = tgf.load_tensor_bytes(tensor_name, device="cpu").numpy().tobytes()
            if len(raw) != exp_b:
                raise RuntimeError(f"Source byte mismatch for {tensor_name}: {len(raw)} != {exp_b}")
            _atomic_write_bytes(bin_p, raw)
            _atomic_write_text(meta_p, json.dumps({
                "tensor": tensor_name, "fmt": rfmt, "ggml_type": tid, "K": K, "M": M,
                "n_slices": n_slices, "nbytes": exp_b, "encoder": "source_copy", "sha256": _sha256_file(bin_p),
            }))
            return bin_p, tid, K, M, n_slices, exp_b

        # Optional zero-cost reuse of existing AIF25_V3 expert stacks from --student-aif25-gguf.
        if force_slice_reuse and self.student_aif25_gguf and self.student_aif25_gguf.is_file() and n_slices > 1 and rfmt in ("aif25_v3", "aif25_v3_128"):
            reused = self._try_extract_aif25_stack(tensor_name, tid, K, M, n_slices, exp_b)
            if reused is not None:
                _atomic_write_bytes(bin_p, reused)
                _atomic_write_text(meta_p, json.dumps({
                    "tensor": tensor_name, "fmt": rfmt, "ggml_type": tid, "K": K, "M": M,
                    "n_slices": n_slices, "nbytes": exp_b, "encoder": "reused_student_aif25", "sha256": _sha256_file(bin_p),
                }))
                return bin_p, tid, K, M, n_slices, exp_b

        # Encode real FP32 dequantized source slices (2D or 3D MoE stack).
        tmp_bin = bin_p.with_suffix(bin_p.suffix + f".tmp.{os.getpid()}")
        bin_p.parent.mkdir(parents=True, exist_ok=True)
        enc_tag = ""
        if n_slices == 1:
            w_f32 = tgf.dequantize_tensor_cpu(tensor_name).numpy()
            blob, enc_tag = self._encode_slice_bytes(tensor_name, rfmt, w_f32, K, M)
            tmp_bin.write_bytes(blob)
        else:
            raw_src = tgf.load_tensor_bytes(tensor_name, device="cpu")
            src_slice_b = spec.nbytes // n_slices
            w_buf = np.empty((M, K), dtype=np.float32)
            with open(tmp_bin, "wb") as fo:
                for e in range(n_slices):
                    st = tgf.lib.amp_dequant_rows_cpu(
                        spec.ggml_type,
                        raw_src.data_ptr(),
                        spec.nbytes,
                        K, M, e, 0, M, 1, 0,  # unrotate=1, AMP_DTYPE_F32=0
                        w_buf.ctypes.data,
                    )
                    if st != 0:
                        raise RuntimeError(f"amp_dequant_rows_cpu failed for {tensor_name} slice {e}")
                    blob, enc_tag = self._encode_slice_bytes(f"{tensor_name}[{e}]", rfmt, w_buf, K, M)
                    fo.write(blob)
        if tmp_bin.stat().st_size != exp_b:
            tmp_bin.unlink(missing_ok=True)
            raise RuntimeError(f"Encoded slab size mismatch for {tensor_name} {rfmt}: got {tmp_bin.stat().st_size} != {exp_b}")
        os.replace(tmp_bin, bin_p)
        _atomic_write_text(meta_p, json.dumps({
            "tensor": tensor_name, "fmt": rfmt, "ggml_type": tid, "K": K, "M": M,
            "n_slices": n_slices, "nbytes": exp_b, "encoder": enc_tag, "sha256": _sha256_file(bin_p),
        }))
        return bin_p, tid, K, M, n_slices, exp_b

    def _try_extract_aif25_stack(self, tensor_name: str, tid: int, K: int, M: int, n_slices: int, exp_b: int) -> Optional[bytes]:
        from amp_train import AmpGGUFFile
        import numpy as np
        import torch

        with AmpGGUFFile(self.student_aif25_gguf) as sgf:
            if tensor_name in sgf.tensors and sgf.tensors[tensor_name].ggml_type == tid:
                raw = sgf.load_tensor_bytes(tensor_name, device="cpu").numpy().tobytes()
                return raw if len(raw) == exp_b else None
            # Handle split hot/cold student GGUF (only if every expert is cold AIF25_V3; else return None to encode missing slices cleanly)
            m = re.match(r"(blk\.\d+\.ffn_(?:up|down))_exps\.weight$", tensor_name)
            if not m:
                return None
            pfx = m.group(1)
            cold_n = f"{pfx}_exps_cold.weight"
            perm_n = f"blk.{tensor_name.split('.')[1]}.ffn_exps_perm.weight"
            if cold_n in sgf.tensors and perm_n in sgf.tensors and sgf.tensors[cold_n].ggml_type == tid:
                perm_u16 = sgf.load_tensor_bytes(perm_n, device="cpu").view(torch.int16).numpy().astype(np.int32) & 0xFFFF
                if (perm_u16 & BUCKET_COLD_BIT).all():
                    cold_raw = sgf.load_tensor_bytes(cold_n, device="cpu").numpy()
                    sb = exp_b // n_slices
                    out = bytearray(exp_b)
                    for e in range(n_slices):
                        slot = int(perm_u16[e] & 0x7FFF)
                        out[e * sb : (e + 1) * sb] = cold_raw[slot * sb : (slot + 1) * sb].tobytes()
                    return bytes(out)
        return None


def prepopulate_slabs_with_cal(
    teacher_gguf: Path,
    swap_dir: Path,
    *,
    cal_path: Optional[Path],
    slice_bench_bin: Optional[Path],
    nonexp_ladder: Sequence[str],
    student_aif25_gguf: Optional[Path] = None,
    lib_dir: Optional[Path] = None,
    include_blk40: bool = True,
    allow_degraded_cal: bool = False,
) -> Dict[str, object]:
    """Batch pre-populate <swap_dir>/<fmt>/<safe_name>.{bin,meta.json} using exact production Hessians.

    Uses `ai4-v3-slice-bench --mode auto_blk8 --cal <ampcal> --warmup 0 --reps 1 --verify 1`
    with AMP_GGUF_FP_CACHE (1 process per tensor, zero per-slice subprocess spawns, exact
    llama-amp-quantize damping), plus torch/libggml-base.so for non-v3 formats (bf16/q8_0).
    After this completes, nano_1m.ampcal (20.4 GiB) can be deleted before Stage 4!
    """
    teacher_gguf = Path(teacher_gguf)
    swap_dir = Path(swap_dir)
    swap_dir.mkdir(parents=True, exist_ok=True)
    fp_cache = swap_dir / "gguf_fp.cache"
    _fsize, _arch, ts = parse_gguf_header(teacher_gguf)

    if cal_path is not None:
        cal_path = Path(cal_path)
        if not cal_path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {cal_path}")
        if slice_bench_bin is None or not Path(slice_bench_bin).is_file():
            raise FileNotFoundError(f"--prepopulate-slabs with --cal requires --slice-bench-bin (got {slice_bench_bin})")
        slice_bench_bin = Path(slice_bench_bin)

    store = SlabStore(
        swap_dir,
        lib_dir=lib_dir,
        student_aif25_gguf=student_aif25_gguf,
        cpu_encode_only=False,
        require_weighted=cal_path is not None,
        cal_name=cal_path.name if cal_path is not None else None,
    )

    jobs: List[Tuple[str, List[int], str, int, int, int, int, int]] = []
    # 1. Movable non-expert tensors (2D)
    for t in ts:
        name = str(t["name"])
        dims = [int(d) for d in t["dims"]]
        base_fmt = GGML_ID_TO_NAME.get(int(t["type_id"]), "")
        if not is_movable_nonexp_tensor(name, dims, base_fmt):
            continue
        base_b = int(t["nbytes"])
        seen_sizes = {base_b}
        for req_f in nonexp_ladder:
            rfmt = resolve_fmt_for_shape(req_f, dims)
            if rfmt is None or rfmt == base_fmt:
                continue
            cand_b = tensor_nbytes(rfmt, dims)
            if cand_b is None or cand_b >= base_b or cand_b in seen_sizes:
                continue
            seen_sizes.add(cand_b)
            jobs.append((name, dims, rfmt, NAME_TO_GGML_ID[rfmt], dims[0], dims[1], 1, cand_b))

    # 2. Trunk MoE expert stacks (3D) x {aif35_v3, aif25_v3} + optional blk.40 -> aif25_v3
    for t in ts:
        name = str(t["name"])
        dims = [int(d) for d in t["dims"]]
        if len(dims) != 3:
            continue
        cat = classify_nano_tensor(name, dims)
        if cat == "trunk_exps" and re.match(r"blk\.\d+\.ffn_(up|down)_exps\.weight$", name):
            want_fmts = ("aif35_v3", "aif25_v3")
        elif include_blk40 and cat == "blk40_exps" and re.match(r"blk\.40\.ffn_(up|down)_exps\.weight$", name):
            want_fmts = ("aif25_v3",)
        else:
            continue
        base_fmt = GGML_ID_TO_NAME.get(int(t["type_id"]), "")
        for req_f in want_fmts:
            rfmt = resolve_fmt_for_shape(req_f, dims)
            if rfmt is None or rfmt == base_fmt:
                continue
            exp_b = tensor_nbytes(rfmt, dims)
            if exp_b is not None:
                jobs.append((name, dims, rfmt, NAME_TO_GGML_ID[rfmt], dims[0], dims[1], dims[2], exp_b))

    n_cached = 0
    n_bench = 0
    n_other = 0
    n_reused = 0
    t_start = time.time()
    tgf_lazy = None
    env_bench = dict(os.environ)
    env_bench["AMP_GGUF_FP_CACHE"] = str(fp_cache)

    try:
        for idx, (tname, _dims, rfmt, tid, K, M, n_slices, exp_b) in enumerate(jobs):
            bin_p, meta_p = store.slab_paths(tname, rfmt)
            if bin_p.is_file() and meta_p.is_file() and bin_p.stat().st_size == exp_b:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if store.cached_meta_ok(meta, rfmt, tid, exp_b, K, M, n_slices):
                    n_cached += 1
                    continue

            # Optional zero-cost reuse for AIF25_V3 expert stacks from existing student GGUF
            if store.student_aif25_gguf and store.student_aif25_gguf.is_file() and n_slices > 1 and rfmt in ("aif25_v3", "aif25_v3_128"):
                reused = store._try_extract_aif25_stack(tname, tid, K, M, n_slices, exp_b)
                if reused is not None:
                    _atomic_write_bytes(bin_p, reused)
                    _atomic_write_text(meta_p, json.dumps({
                        "tensor": tname, "fmt": rfmt, "ggml_type": tid, "K": K, "M": M,
                        "n_slices": n_slices, "nbytes": exp_b, "encoder": "reused_student_aif25",
                        "sha256": _sha256_file(bin_p),
                    }))
                    n_reused += 1
                    continue

            if cal_path is not None and slice_bench_bin is not None and rfmt in SLICE_BENCH_V3_FMTS:
                bin_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_bin = bin_p.with_suffix(bin_p.suffix + f".tmp.{os.getpid()}")
                slices_arg = ",".join(str(e) for e in range(n_slices))
                cmd = [
                    str(slice_bench_bin),
                    "--gguf", str(teacher_gguf),
                    "--cal", str(cal_path),
                    "--tensor", tname,
                    "--fmt", rfmt,
                    "--slices", slices_arg,
                    "--mode", "auto_blk8",
                    "--warmup", "0",
                    "--reps", "1",
                    "--verify", "1",
                    "--out", str(tmp_bin),
                ]
                if allow_degraded_cal:
                    cmd.append("--allow-degraded-cal")
                try:
                    subprocess.run(cmd, check=True, env=env_bench)
                    if not tmp_bin.is_file() or tmp_bin.stat().st_size != exp_b:
                        got_sz = tmp_bin.stat().st_size if tmp_bin.is_file() else -1
                        raise RuntimeError(f"ai4-v3-slice-bench size mismatch for {tname} {rfmt}: got {got_sz} != {exp_b}")
                    os.replace(tmp_bin, bin_p)
                    _atomic_write_text(meta_p, json.dumps({
                        "tensor": tname, "fmt": rfmt, "ggml_type": tid, "K": K, "M": M,
                        "n_slices": n_slices, "nbytes": exp_b,
                        "encoder": "ai4_v3_slice_bench_auto_blk8_cal",
                        "cal_file": cal_path.name,
                        "sha256": _sha256_file(bin_p),
                    }))
                    n_bench += 1
                finally:
                    if tmp_bin.exists():
                        tmp_bin.unlink()
            else:
                if tgf_lazy is None:
                    from amp_train import AmpGGUFFile
                    tgf_lazy = AmpGGUFFile(teacher_gguf, lib=None if not lib_dir else _load_amp_lib(Path(lib_dir), "cpu"))
                store.get_or_encode_tensor(tgf_lazy, tname, rfmt, force_slice_reuse=False)
                n_other += 1

            if (idx + 1) % 25 == 0 or (idx + 1) == len(jobs):
                print(f"[PREPOP] {idx + 1}/{len(jobs)} jobs (bench={n_bench} reused={n_reused} other={n_other} cached={n_cached}, {time.time() - t_start:.1f}s)")
    finally:
        if tgf_lazy is not None:
            tgf_lazy.close()

    stats = {
        "total_jobs": len(jobs),
        "cached_hits": n_cached,
        "slice_bench_encoded": n_bench,
        "reused_student_aif25": n_reused,
        "other_encoded": n_other,
        "elapsed_s": round(time.time() - t_start, 2),
        "fp_cache": str(fp_cache),
    }
    _atomic_write_text(swap_dir / "prepopulate_slabs.done.json", json.dumps(stats, indent=2) + "\n")
    print(f"[PREPOP] DONE {json.dumps(stats)}")
    return stats


def _make_handle_from_bin(lib, name: str, bin_path: Path, ggml_type: int, K: int, M: int, n_slices: int, device: str):
    import numpy as np
    import torch
    from amp_train import AmpDType, AmpWeightHandle

    raw_bytes = np.fromfile(bin_path, dtype=np.uint8)
    t_cpu = torch.from_numpy(raw_bytes.copy())
    stor = t_cpu.to(device=device) if device.startswith("cuda") else t_cpu
    return AmpWeightHandle(
        name=name,
        ggml_type=int(ggml_type),
        K=int(K),
        M=int(M),
        n_slices=int(n_slices),
        nbytes=int(stor.numel()),
        is_ai_plus=bool(lib.amp_type_is_ai_plus(int(ggml_type))),
        rot_block=int(lib.amp_type_rot_block(int(ggml_type), int(K))),
        slab_rows=int(lib.amp_type_slab_rows(int(ggml_type))),
        default_tile_dtype=AmpDType(int(lib.amp_type_default_tile_dtype(int(ggml_type)))),
        storage=stor,
    )


def _stream_copy_bytes(src_f, dst_f, nbytes: int, chunk: int = 16 * 1024 * 1024) -> None:
    rem = nbytes
    while rem > 0:
        b = src_f.read(min(chunk, rem))
        if len(b) == 0:
            raise EOFError(f"Unexpected EOF while streaming GGUF ({rem} B remaining)")
        dst_f.write(b)
        rem -= len(b)


def splice_dkl_gguf(
    src_gguf: Path,
    dst_gguf: Path,
    *,
    nonexp_overrides: Dict[str, Tuple[int, Path]],
    expert_2way_splits: Dict[int, Dict[str, object]],
    max_total_bytes: Optional[int] = None,
) -> Dict[str, object]:
    """Stream-write a valid GGUF v3 splicing 2D non-expert slabs and 2-tier MoE hot/cold expert splits."""
    import numpy as np

    ver, nkv, align, kv_raw, src_data_off, src_ts = _parse_gguf_header_raw_kvs(src_gguf)
    src_map = {str(t["name"]): t for t in src_ts}

    # Build ordered output tensor records: (name, dims, type_id, nbytes, producer_fn)
    out_entries: List[Tuple[str, List[int], int, int, Tuple]] = []
    handled_layers = set()

    for t in src_ts:
        name = str(t["name"])
        dims = [int(d) for d in t["dims"]]
        tid = int(t["type_id"])
        nb = int(t["nbytes"])
        m = re.match(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight$", name)
        if m and int(m.group(1)) in expert_2way_splits:
            L = int(m.group(1))
            which = m.group(2)
            sp = expert_2way_splits[L]
            if L not in handled_layers:
                handled_layers.add(L)
                is_hot = [bool(x) for x in sp["is_hot"]]
                n_exp = len(is_hot)
                perm = np.zeros(n_exp, dtype=np.uint16)
                nh = nc = 0
                for e, hflag in enumerate(is_hot):
                    if hflag:
                        perm[e] = nh
                        nh += 1
                    else:
                        perm[e] = BUCKET_COLD_BIT | nc
                        nc += 1
                if nh == 0 or nc == 0:
                    raise ValueError(f"Layer {L} 2-way split must keep both hot and cold experts (nh={nh}, nc={nc})")
                sp["_perm_bytes"] = perm.view("<i2").tobytes()
                sp["_hot_ids"] = [e for e, hflag in enumerate(is_hot) if hflag]
                sp["_cold_ids"] = [e for e, hflag in enumerate(is_hot) if not hflag]
                out_entries.append((f"blk.{L}.ffn_exps_perm.weight", [n_exp], 25, len(sp["_perm_bytes"]), ("bytes", sp["_perm_bytes"])))
            hot_ids = sp["_hot_ids"]
            cold_ids = sp["_cold_ids"]
            hot_tid = int(sp["hot_type_id"])
            cold_tid = int(sp["cold_type_id"])
            hot_path = Path(sp[f"{which}_hot_path"])
            cold_path = Path(sp[f"{which}_cold_path"])
            hot_sb = hot_path.stat().st_size // len(is_hot)
            cold_sb = cold_path.stat().st_size // len(is_hot)
            out_entries.append((
                f"blk.{L}.ffn_{which}_exps_hot.weight", [dims[0], dims[1], len(hot_ids)],
                hot_tid, len(hot_ids) * hot_sb, ("slices", hot_path, hot_sb, hot_ids),
            ))
            out_entries.append((
                f"blk.{L}.ffn_{which}_exps_cold.weight", [dims[0], dims[1], len(cold_ids)],
                cold_tid, len(cold_ids) * cold_sb, ("slices", cold_path, cold_sb, cold_ids),
            ))
            continue

        if name in nonexp_overrides:
            new_tid, new_path = nonexp_overrides[name]
            new_nb = Path(new_path).stat().st_size
            out_entries.append((name, dims, int(new_tid), new_nb, ("file", Path(new_path), new_nb)))
            continue

        out_entries.append((name, dims, tid, nb, ("src", src_data_off + int(t["off"]), nb)))

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    # Build header with aligned offsets
    hdr = bytearray()
    hdr += b"GGUF" + struct.pack("<IQQ", ver, len(out_entries), nkv)
    hdr += kv_raw
    cur_off = 0
    tensor_offs: List[int] = []
    for name, dims, tid, nb, _prod in out_entries:
        hdr += _pstr(name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", tid, cur_off)
        tensor_offs.append(cur_off)
        cur_off += ((nb + align - 1) // align) * align
    pad_hdr = ((len(hdr) + align - 1) // align) * align - len(hdr)
    hdr += b"\x00" * pad_hdr
    total_size = len(hdr) + cur_off
    if max_total_bytes is not None and total_size > max_total_bytes:
        raise ValueError(f"Spliced GGUF size {total_size} B exceeds max_total_bytes {max_total_bytes} B (+{total_size - max_total_bytes} B)")

    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_gguf.with_suffix(dst_gguf.suffix + f".tmp.{os.getpid()}")
    with open(src_gguf, "rb") as fsrc, open(tmp, "wb") as fdst:
        fdst.write(hdr)
        for (_name, _dims, _tid, nb, prod), toff in zip(out_entries, tensor_offs):
            kind = prod[0]
            if kind == "src":
                fsrc.seek(prod[1])
                _stream_copy_bytes(fsrc, fdst, prod[2])
            elif kind == "file":
                with open(prod[1], "rb") as fp:
                    _stream_copy_bytes(fp, fdst, prod[2])
            elif kind == "bytes":
                fdst.write(prod[1])
            elif kind == "slices":
                s_path, sb, ids = prod[1], prod[2], prod[3]
                with open(s_path, "rb") as fp:
                    for eid in ids:
                        fp.seek(eid * sb)
                        _stream_copy_bytes(fp, fdst, sb)
            pad = ((nb + align - 1) // align) * align - nb
            if pad:
                fdst.write(b"\x00" * pad)
    os.replace(tmp, dst_gguf)
    return {"dst": str(dst_gguf), "total_bytes": total_size, "n_tensors": len(out_entries), "n_split_layers": len(handled_layers)}


def _build_linear_registry(model) -> Dict[str, Tuple[object, str, int]]:
    """Map GGUF tensor name -> (owner_module, attr_name, start_layer) for every 2D linear + output.weight."""
    reg: Dict[str, Tuple[object, str, int]] = {}
    for li, blk in enumerate(model.layers):
        # Scan immediate sub-modules of attention & dense/MoE FFN
        for attr_owner in (blk, getattr(blk, "attn", None), getattr(blk, "ffn", None)):
            if attr_owner is None:
                continue
            for k, v in vars(attr_owner).get("_modules", {}).items():
                wh = getattr(v, "weight_handle", None)
                if wh is not None and getattr(wh, "n_slices", 1) == 1:
                    reg[wh.name] = (v, "weight_handle", li)
    if getattr(model, "output_handle", None) is not None:
        reg[model.output_handle.name] = (model, "output_handle", len(model.layers))
    return reg


def _eval_head_kl_and_top1(
    h_student,
    student_handle,
    h_teacher,
    teacher_handle,
    lib,
    *,
    n_chunk: int = 256,
    m_tile: int = 2048,
) -> Tuple[float, float]:
    """Memory-bounded exact Forward-KL + Top-1 token agreement (never materializes [N, V] logits)."""
    import torch
    from amp_train.head_loss import _dequant_tile
    from amp_train.linear import _current_cuda_stream_ptr, _resolve_base_ptr

    hs = h_student.reshape(-1, h_student.shape[-1]).float()
    ht = h_teacher.reshape(-1, h_teacher.shape[-1]).float()
    N = hs.shape[0]
    V = student_handle.M
    dev = hs.device
    stream_ptr = _current_cuda_stream_ptr(dev)
    kl_sum = 0.0
    top1_match = 0

    with torch.no_grad(), _resolve_base_ptr(student_handle, dev, stream_ptr) as (s_ptr, _), \
            _resolve_base_ptr(teacher_handle, dev, stream_ptr) as (t_ptr, _):
        for n0 in range(0, N, n_chunk):
            n1 = min(N, n0 + n_chunk)
            hc_s = hs[n0:n1]
            hc_t = ht[n0:n1]
            nc = n1 - n0
            # Pass 1: online LSE + top-1 argmax for both student and teacher
            max_s = torch.full((nc,), -float("inf"), device=dev, dtype=torch.float32)
            sum_s = torch.zeros((nc,), device=dev, dtype=torch.float32)
            best_vs = torch.full((nc,), -float("inf"), device=dev, dtype=torch.float32)
            best_is = torch.zeros((nc,), device=dev, dtype=torch.int64)
            max_t = torch.full((nc,), -float("inf"), device=dev, dtype=torch.float32)
            sum_t = torch.zeros((nc,), device=dev, dtype=torch.float32)
            best_vt = torch.full((nc,), -float("inf"), device=dev, dtype=torch.float32)
            best_it = torch.zeros((nc,), device=dev, dtype=torch.int64)
            same_head = (student_handle is teacher_handle)

            for r0 in range(0, V, m_tile):
                rc = min(m_tile, V - r0)
                ws = _dequant_tile(lib, student_handle, s_ptr, r0, rc, torch.float32, dev, stream_ptr)
                zs = hc_s @ ws.t()
                zt = (hc_t @ ws.t()) if same_head else (
                    hc_t @ _dequant_tile(lib, teacher_handle, t_ptr, r0, rc, torch.float32, dev, stream_ptr).t()
                )
                ms = zs.max(dim=-1).values
                nmax_s = torch.maximum(max_s, ms)
                sum_s = sum_s * torch.exp(max_s - nmax_s) + torch.exp(zs - nmax_s.unsqueeze(-1)).sum(dim=-1)
                max_s = nmax_s
                tvs, tis = zs.max(dim=-1)
                upd_s = tvs > best_vs
                best_vs = torch.where(upd_s, tvs, best_vs)
                best_is = torch.where(upd_s, tis + r0, best_is)

                mt = zt.max(dim=-1).values
                nmax_t = torch.maximum(max_t, mt)
                sum_t = sum_t * torch.exp(max_t - nmax_t) + torch.exp(zt - nmax_t.unsqueeze(-1)).sum(dim=-1)
                max_t = nmax_t
                tvt, tit = zt.max(dim=-1)
                upd_t = tvt > best_vt
                best_vt = torch.where(upd_t, tvt, best_vt)
                best_it = torch.where(upd_t, tit + r0, best_it)

            logz_s = max_s + torch.log(sum_s)
            logz_t = max_t + torch.log(sum_t)
            top1_match += int((best_is == best_it).sum().item())

            # Pass 2: exact Forward-KL = sum pt * (log_pt - log_ps)
            kl_c = torch.zeros((nc,), device=dev, dtype=torch.float32)
            for r0 in range(0, V, m_tile):
                rc = min(m_tile, V - r0)
                ws = _dequant_tile(lib, student_handle, s_ptr, r0, rc, torch.float32, dev, stream_ptr)
                zs = hc_s @ ws.t()
                zt = (hc_t @ ws.t()) if same_head else (
                    hc_t @ _dequant_tile(lib, teacher_handle, t_ptr, r0, rc, torch.float32, dev, stream_ptr).t()
                )
                lps = zs - logz_s.unsqueeze(-1)
                lpt = zt - logz_t.unsqueeze(-1)
                kl_c += (torch.exp(lpt) * (lpt - lps)).sum(dim=-1)
            kl_sum += float(kl_c.sum().item())

    return kl_sum / max(N, 1), float(top1_match) / max(N, 1)


def _load_done_jsonl(path: Path, run_key: str, id_field: str) -> Dict[str, List[str]]:
    """Load resumable JSONL checkpoint keyed by run_key; tolerates a truncated trailing line."""
    seen: Dict[str, List[str]] = {}
    if not path.is_file():
        return seen
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if i == len(raw_lines) - 1:
                print(f"[dkl_probe_nano] WARN: ignoring truncated trailing line in {path.name}: {exc}")
                break
            raise
        if i == 0 and "run_key" in obj and obj["run_key"] != run_key:
            raise RuntimeError(
                f"Checkpoint {path.name} run_key mismatch ({obj['run_key']} != {run_key}); "
                f"move or delete {path} to start a fresh run with the new arguments."
            )
        if id_field in obj and "lines" in obj:
            seen[str(obj[id_field])] = obj["lines"]
    return seen


def _build_compact_tier_handle(lib, name: str, bin_path: Path, ggml_type: int, K: int, M: int, n_total: int, eids: Sequence[int], device: str):
    """Load ONLY the selected expert slices into a compact [K, M, len(eids)] AmpWeightHandle (saves VRAM on Arm 2)."""
    import numpy as np
    import torch
    from amp_train import AmpDType, AmpWeightHandle

    nbytes_total = bin_path.stat().st_size
    sb = nbytes_total // n_total
    buf = np.empty(len(eids) * sb, dtype=np.uint8)
    with open(bin_path, "rb") as fp:
        for slot, eid in enumerate(eids):
            fp.seek(int(eid) * sb)
            chunk = fp.read(sb)
            if len(chunk) != sb:
                raise EOFError(f"Short read on {bin_path} slice {eid}")
            buf[slot * sb : (slot + 1) * sb] = np.frombuffer(chunk, dtype=np.uint8)
    t_cpu = torch.from_numpy(buf)
    stor = t_cpu.to(device=device) if device.startswith("cuda") else t_cpu
    return AmpWeightHandle(
        name=name,
        ggml_type=int(ggml_type),
        K=int(K),
        M=int(M),
        n_slices=len(eids),
        nbytes=int(stor.numel()),
        is_ai_plus=bool(lib.amp_type_is_ai_plus(int(ggml_type))),
        rot_block=int(lib.amp_type_rot_block(int(ggml_type), int(K))),
        slab_rows=int(lib.amp_type_slab_rows(int(ggml_type))),
        default_tile_dtype=AmpDType(int(lib.amp_type_default_tile_dtype(int(ggml_type)))),
        storage=stor,
    )


def _swap_dir_has_cal_slabs(swap_dir: Path) -> bool:
    """Return True if swap_dir already contains any Hessian-weighted ai4-v3-slice-bench slab metadata."""
    if not swap_dir.is_dir():
        return False
    for meta_p in swap_dir.glob("*/*.meta.json"):
        try:
            if json.loads(meta_p.read_text(encoding="utf-8")).get("encoder") == "ai4_v3_slice_bench_auto_blk8_cal":
                return True
        except (OSError, json.JSONDecodeError):
            continue
    return False


def _compact_handle_from_handle(base_handle, eids: Sequence[int]):
    """Slice selected expert rows out of an already-resident AmpWeightHandle (zero disk I/O, bit-identical)."""
    import torch
    from amp_train import AmpWeightHandle

    if base_handle.storage is None:
        raise ValueError(f"Cannot compact handle '{base_handle.name}' with storage=None")
    n_total = int(base_handle.n_slices)
    sb = int(base_handle.nbytes) // n_total
    idx_t = torch.tensor([int(e) for e in eids], dtype=torch.long, device=base_handle.storage.device)
    stor = base_handle.storage.view(n_total, sb).index_select(0, idx_t).reshape(-1).contiguous()
    return AmpWeightHandle(
        name=base_handle.name,
        ggml_type=base_handle.ggml_type,
        K=base_handle.K,
        M=base_handle.M,
        n_slices=len(eids),
        nbytes=int(stor.numel()),
        is_ai_plus=base_handle.is_ai_plus,
        rot_block=base_handle.rot_block,
        slab_rows=base_handle.slab_rows,
        default_tile_dtype=base_handle.default_tile_dtype,
        storage=stor,
    )


def _apply_arm2_layer_overrides(ffn, li: int, emap: Dict[int, str], tgf, store: SlabStore, device: str) -> List[object]:
    """Build compact per-tier handles (including kept-hot mxfp4) and drop full unsplit stacks when fully covered."""
    by_tf: Dict[str, List[int]] = defaultdict(list)
    for e, tf in sorted(emap.items()):
        by_tf[tf].append(int(e))

    unsplit_ok = (
        not getattr(ffn, "is_split", False)
        and getattr(ffn, "up_all", None) is not None
        and getattr(ffn, "down_all", None) is not None
        and getattr(ffn.up_all, "weight_handle", None) is not None
        and getattr(ffn.down_all, "weight_handle", None) is not None
    )
    n_exp = int(ffn.up_all.weight_handle.n_slices) if unsplit_ok else (max(emap.keys()) + 1 if emap else 0)
    if unsplit_ok and list(by_tf.keys()) == ["mxfp4"] and len(by_tf["mxfp4"]) == n_exp:
        ffn.set_expert_overrides(None)
        return []

    layer_refs: List[object] = []
    ov: Dict[int, Tuple[object, object, int]] = {}
    up_n = f"blk.{li}.ffn_up_exps.weight"
    dn_n = f"blk.{li}.ffn_down_exps.weight"
    mx_id = NAME_TO_GGML_ID["mxfp4"]
    for tf, eids in by_tf.items():
        if (
            tf == "mxfp4"
            and unsplit_ok
            and ffn.up_all.weight_handle.ggml_type == mx_id
            and ffn.down_all.weight_handle.ggml_type == mx_id
            and ffn.up_all.weight_handle.storage is not None
            and ffn.down_all.weight_handle.storage is not None
        ):
            up_c = _compact_handle_from_handle(ffn.up_all.weight_handle, eids)
            dn_c = _compact_handle_from_handle(ffn.down_all.weight_handle, eids)
        else:
            up_b, up_tid, uk, um, ue, _ = store.get_or_encode_tensor(tgf, up_n, tf)
            dn_b, dn_tid, dk, dm, de, _ = store.get_or_encode_tensor(tgf, dn_n, tf)
            up_c = _build_compact_tier_handle(tgf.lib, up_n, up_b, up_tid, uk, um, ue, eids, device)
            dn_c = _build_compact_tier_handle(tgf.lib, dn_n, dn_b, dn_tid, dk, dm, de, eids, device)
        layer_refs.extend([up_c, dn_c])
        for slot, eid in enumerate(eids):
            ov[eid] = (up_c, dn_c, slot)
    ffn.set_expert_overrides(ov if ov else None)
    if unsplit_ok and n_exp > 0 and all(e in ov for e in range(n_exp)):
        ffn.up_all = None
        ffn.down_all = None
    return layer_refs


def _subtract_baseline(kl_raw: float, base_floor: float) -> float:
    return float(kl_raw) - float(base_floor)


def run_a100_probe_stage(args: argparse.Namespace) -> Dict[str, object]:
    """Execute Stage 0 / 1 / 2 / 3 / 4 / all using amp_train NemoChonkModel (tail-cached Forward-KL)."""
    try:
        import numpy as np
        import torch
        from amp_train import AmpGGUFFile, amp_chunked_head_loss
        from amp_train.nemochonk import NemoChonkModel
    except ImportError as exc:
        raise SystemExit(
            f"ERROR: probe stage requires torch + tools/amp-train: {exc}"
        ) from exc

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA device not visible — run on Colab A100 80 GB (or pass --device cpu for synthetic self-test).")
    if device.startswith("cuda"):
        vram_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[dkl_probe_nano] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gib:.1f} GiB stage={args.stage}")
    else:
        print(f"[dkl_probe_nano] device={device} stage={args.stage}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    swap_dir = Path(args.swap_dir) if args.swap_dir else (out_dir / "slabs")
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    e21 = Path(args.e21_dir)
    teacher_path = Path(args.teacher_gguf)

    def _load_domain_streams(max_scored: int) -> Tuple[Dict[str, "torch.Tensor"], Dict[str, "torch.Tensor"]]:
        ids_d, msk_d = {}, {}
        for dom in domains:
            ids = np.fromfile(e21 / "traj" / f"{dom}.i32", dtype=np.int32)
            msk = np.fromfile(e21 / "traj" / f"{dom}.u8", dtype=np.uint8)
            scored_pos = np.where(msk != 0)[0]
            if len(scored_pos) == 0:
                raise ValueError(f"domain '{dom}' has 0 scored positions in {e21}")
            end_idx = int(scored_pos[min(len(scored_pos) - 1, max_scored - 1)]) + 1
            ids_d[dom] = torch.from_numpy(ids[:end_idx].astype(np.int64)).unsqueeze(0).to(device)
            msk_d[dom] = torch.from_numpy(msk[:end_idx].astype(np.bool_)).unsqueeze(0).to(device)
        return ids_d, msk_d

    dom_ids, dom_mask = _load_domain_streams(args.score_tokens)
    for dom in domains:
        print(f"  domain={dom} seq_len={dom_ids[dom].shape[1]} scored={int(dom_mask[dom].sum().item())}")

    explicit_weighted = bool(getattr(args, "require_weighted", False)) or bool(args.hess_dir) or bool(args.cal and args.slice_bench_bin)
    auto_weighted = (not explicit_weighted) and _swap_dir_has_cal_slabs(swap_dir)
    if auto_weighted:
        print("[dkl_probe_nano] Auto-enabled --require-weighted (calibrated ai4_v3_slice_bench_auto_blk8_cal slabs detected in --swap-dir)")
    store = SlabStore(
        swap_dir,
        ai4_v3_encode_bin=Path(args.ai4_v3_encode) if args.ai4_v3_encode else None,
        hess_dir=Path(args.hess_dir) if args.hess_dir else None,
        lib_dir=Path(args.lib_dir) if args.lib_dir else None,
        student_aif25_gguf=Path(args.student_aif25_gguf) if args.student_aif25_gguf else None,
        cpu_encode_only=(not device.startswith("cuda")) or args.cpu_encode_only,
        require_weighted=explicit_weighted or auto_weighted,
        cal_name=Path(args.cal).name if args.cal else None,
    )

    if args.cal and args.slice_bench_bin and args.stage in ("all", "nonexp", "layers"):
        print("[dkl_probe_nano] Pre-populating Hessian-weighted candidate slabs via ai4-v3-slice-bench ...")
        prepopulate_slabs_with_cal(
            teacher_path,
            swap_dir,
            cal_path=Path(args.cal),
            slice_bench_bin=Path(args.slice_bench_bin),
            nonexp_ladder=[x.strip().lower() for x in args.nonexp_ladder.split(",") if x.strip()],
            student_aif25_gguf=Path(args.student_aif25_gguf) if args.student_aif25_gguf else None,
            lib_dir=Path(args.lib_dir) if args.lib_dir else None,
            allow_degraded_cal=args.allow_degraded_cal,
        )

    summary: Dict[str, object] = {"stage": args.stage, "device": device, "domains": domains}
    want_stages = ["smoke", "nonexp", "layers", "boundary", "eval"] if args.stage == "all" else [args.stage]

    print("[dkl_probe_nano] Loading teacher GGUF + caching layer inputs h_{L-1} ...")
    with AmpGGUFFile(teacher_path, lib=None if not args.lib_dir else _load_amp_lib(Path(args.lib_dir), device)) as tgf:
        model = NemoChonkModel(tgf, device=device, heal_scales=False, strict=True, lib=tgf.lib)
        model.eval()
        t_out_handle = model.output_handle
        lin_reg = _build_linear_registry(model)
        moe_layers = [li for li, blk in enumerate(model.layers) if getattr(blk, "is_moe", False)]
        movable_nonexp = [
            name for name in sorted(lin_reg.keys())
            if is_movable_nonexp_tensor(name, list(tgf.tensors[name].ne[:tgf.tensors[name].n_dims]), GGML_ID_TO_NAME.get(tgf.tensors[name].ggml_type, ""))
        ]
        print(f"[dkl_probe_nano] Model loaded: n_layer={model.cfg.n_layer} n_expert={model.cfg.n_expert} "
              f"moe_layers={len(moe_layers)} movable_nonexp={len(movable_nonexp)}")

        def _cache_teacher(ids_map: Dict[str, "torch.Tensor"]) -> Tuple[Dict[str, "torch.Tensor"], Dict[Tuple[str, int], "torch.Tensor"]]:
            th: Dict[str, "torch.Tensor"] = {}
            lin_h: Dict[Tuple[str, int], "torch.Tensor"] = {}
            t0 = time.time()
            with torch.no_grad():
                for dom, x in ids_map.items():
                    hooks = []
                    for li, blk in enumerate(model.layers):
                        def _cap(_m, inp, _li=li, _dom=dom):
                            lin_h[(_dom, _li)] = inp[0].detach().to(torch.float16).cpu()
                        hooks.append(blk.register_forward_pre_hook(_cap))
                    try:
                        h = model.forward_hidden(x)
                        th[dom] = h.detach().to(torch.float16).cpu()
                    finally:
                        for hk in hooks:
                            hk.remove()
            print(f"[dkl_probe_nano] Cached teacher h + {len(model.layers)} layer inputs in {time.time() - t0:.1f}s")
            return th, lin_h

        teacher_h, layer_in_h = _cache_teacher(dom_ids)

        def eval_tail_kl(dom: str, start_layer: int, *, use_top1: bool = False) -> Tuple[float, float]:
            with torch.no_grad():
                ht = teacher_h[dom].to(device=device, dtype=torch.float32)
                m = dom_mask[dom]
                if start_layer >= len(model.layers):
                    h = ht
                else:
                    h = layer_in_h[(dom, start_layer)].to(device=device, dtype=torch.float32)
                    for li in range(start_layer, len(model.layers)):
                        h = model.layers[li](h)
                    h = model.output_norm((h * model.hc_head_read.to(h.dtype)).sum(dim=-1))
                hm = h[m].unsqueeze(0)
                htm = ht[m].unsqueeze(0)
                if use_top1:
                    return _eval_head_kl_and_top1(
                        hm, model.output_handle, htm, t_out_handle, tgf.lib,
                        n_chunk=args.head_n_chunk, m_tile=args.head_m_tile,
                    )
                loss = amp_chunked_head_loss(
                    hm,
                    student_handle=model.output_handle,
                    h_teacher=htm,
                    teacher_handle=t_out_handle,
                    ce_weight=0.0,
                    fwd_kl_weight=1.0,
                    rev_kl_weight=0.0,
                    n_chunk=args.head_n_chunk,
                    m_tile=args.head_m_tile,
                    lib=tgf.lib,
                )
                return float(loss.item()), -1.0

        # P0-8: measure exact no-swap baseline KL floor per (domain, start_layer) so fp16-rounded inner layers
        # share zero systematic bias relative to output.weight (which skips trunk rounding).
        base_kl: Dict[Tuple[str, int], float] = {}
        for dom in domains:
            for li in range(len(model.layers) + 1):
                bk, _ = eval_tail_kl(dom, li)
                if not math.isfinite(bk):
                    raise RuntimeError(f"Non-finite baseline KL ({bk}) at dom={dom} start_layer={li}")
                base_kl[(dom, li)] = bk
        print(f"[dkl_probe_nano] Measured baseline tail floors: L0={base_kl[(domains[0], 0)]:.3e} "
              f"head={base_kl[(domains[0], len(model.layers))]:.3e}")

        def swap_and_score_linear(tensor_name: str, fmt: str) -> Tuple[Dict[str, float], int, str]:
            owner, attr, start_layer = lin_reg[tensor_name]
            bin_p, tid, K, M, n_slices, nbytes = store.get_or_encode_tensor(tgf, tensor_name, fmt)
            orig_h = getattr(owner, attr)
            cand_h = _make_handle_from_bin(tgf.lib, tensor_name, bin_p, tid, K, M, n_slices, device)
            kls: Dict[str, float] = {}
            try:
                setattr(owner, attr, cand_h)
                for dom in domains:
                    kl_v, _ = eval_tail_kl(dom, start_layer)
                    if not math.isfinite(kl_v):
                        raise RuntimeError(f"Non-finite KL ({kl_v}) for {tensor_name} -> {fmt} dom={dom}")
                    kls[dom] = _subtract_baseline(kl_v, base_kl[(dom, start_layer)])
            finally:
                setattr(owner, attr, orig_h)
                del cand_h
            return kls, nbytes, GGML_ID_TO_NAME[tid]

        def _load_layer_expert_handles(li: int, fmt: str) -> Tuple[object, object, str]:
            up_n = f"blk.{li}.ffn_up_exps.weight"
            dn_n = f"blk.{li}.ffn_down_exps.weight"
            up_b, up_tid, uk, um, ue, _ = store.get_or_encode_tensor(tgf, up_n, fmt)
            dn_b, dn_tid, dk, dm, de, _ = store.get_or_encode_tensor(tgf, dn_n, fmt)
            up_h = _make_handle_from_bin(tgf.lib, up_n, up_b, up_tid, uk, um, ue, device)
            dn_h = _make_handle_from_bin(tgf.lib, dn_n, dn_b, dn_tid, dk, dm, de, device)
            return up_h, dn_h, GGML_ID_TO_NAME[up_tid]

        def swap_and_score_moe_layer(li: int, fmt: str) -> Tuple[Dict[str, float], str]:
            ffn = model.layers[li].ffn
            if getattr(ffn, "is_split", False):
                raise RuntimeError(f"Stage 2 expects unsplit native teacher MoE layer blk.{li}; got pre-split hot/cold GGUF.")
            orig_up, orig_dn = ffn.up_all.weight_handle, ffn.down_all.weight_handle
            up_h, dn_h, rfmt = _load_layer_expert_handles(li, fmt)
            kls: Dict[str, float] = {}
            try:
                ffn.up_all.weight_handle = up_h
                ffn.down_all.weight_handle = dn_h
                for dom in domains:
                    kl_v, _ = eval_tail_kl(dom, li)
                    if not math.isfinite(kl_v):
                        raise RuntimeError(f"Non-finite KL ({kl_v}) for layer {li} -> {rfmt} dom={dom}")
                    kls[dom] = _subtract_baseline(kl_v, base_kl[(dom, li)])
            finally:
                ffn.up_all.weight_handle = orig_up
                ffn.down_all.weight_handle = orig_dn
                del up_h, dn_h
            return kls, rfmt

        def swap_and_score_expert_batch(li: int, eids: Sequence[int], fmt: str) -> Dict[str, float]:
            ffn = model.layers[li].ffn
            up_h, dn_h, _rfmt = _load_layer_expert_handles(li, fmt)
            ov = {int(e): (up_h, dn_h, int(e)) for e in eids}
            kls: Dict[str, float] = {}
            try:
                ffn.set_expert_overrides(ov)
                for dom in domains:
                    kl_v, _ = eval_tail_kl(dom, li)
                    if not math.isfinite(kl_v):
                        raise RuntimeError(f"Non-finite KL ({kl_v}) for layer {li} batch -> {fmt} dom={dom}")
                    kls[dom] = _subtract_baseline(kl_v, base_kl[(dom, li)])
            finally:
                ffn.set_expert_overrides(None)
                del up_h, dn_h
            return kls

        # ---- Stage 0: Smoke ----
        if "smoke" in want_stages:
            t0 = time.time()
            dom0 = domains[0]
            kl0, _ = eval_tail_kl(dom0, 0)
            kl_mid, _ = eval_tail_kl(dom0, len(model.layers) // 2)
            dt_tail = 0.5 * (time.time() - t0)
            if not (math.isfinite(kl0) and math.isfinite(kl_mid) and kl0 < 1e-4):
                raise RuntimeError(f"[SMOKE] Unexpected self-KL: L0={kl0} Lmid={kl_mid}")
            # 1 real non-expert swap + 1 real MoE layer swap
            probe_t = movable_nonexp[0]
            spec_p = tgf.tensors[probe_t]
            ne_cand_fmt = "q8_0" if (GGML_ID_TO_NAME.get(spec_p.ggml_type) != "q8_0" and (store.has_cached_slab(tgf, probe_t, "q8_0") or store.can_encode("q8_0"))) else "bf16"
            t1 = time.time()
            ne_kls, _nb, _rf = swap_and_score_linear(probe_t, ne_cand_fmt)
            dt_ne = time.time() - t1
            li0 = moe_layers[0]
            has_a35 = (
                store.has_cached_slab(tgf, f"blk.{li0}.ffn_up_exps.weight", "aif35_v3")
                and store.has_cached_slab(tgf, f"blk.{li0}.ffn_down_exps.weight", "aif35_v3")
            )
            moe_cand_fmt = "aif35_v3" if (has_a35 or store.can_encode("aif35_v3")) else "aif25_v3"
            t2 = time.time()
            moe_kls, moe_rf = swap_and_score_moe_layer(li0, moe_cand_fmt)
            dt_moe = time.time() - t2
            smoke_res = {
                "self_kl_l0": kl0,
                "self_kl_mid": kl_mid,
                "avg_tail_pass_s": round(dt_tail, 4),
                "nonexp_swap_tensor": probe_t,
                "nonexp_swap_fmt": ne_cand_fmt,
                "nonexp_swap_kl": ne_kls,
                "nonexp_swap_s": round(dt_ne, 4),
                "moe_swap_layer": li0,
                "moe_swap_fmt": moe_rf,
                "moe_swap_kl": moe_kls,
                "moe_swap_s": round(dt_moe, 4),
            }
            _atomic_write_text(out_dir / "stage0_smoke.done.json", json.dumps(smoke_res, indent=2) + "\n")
            print(f"[SMOKE] PASS self_kl(L0)={kl0:.3e} ne_swap({probe_t}->{ne_cand_fmt})={ne_kls[dom0]:.4e} ({dt_ne:.2f}s) "
                  f"moe_swap(L{li0}->{moe_rf})={moe_kls[dom0]:.4e} ({dt_moe:.2f}s)")
            print(f"[SMOKE] Projected Stage 1 ({len(movable_nonexp)}x4 rungs) ~ {len(movable_nonexp)*4*dt_tail*len(domains)/60.0:.1f} min tail compute")
            summary["smoke"] = smoke_res

        run_key = hashlib.sha256(json.dumps({
            "teacher_bytes": teacher_path.stat().st_size,
            "domains": domains,
            "score_tokens": args.score_tokens,
            "nonexp_ladder": args.nonexp_ladder,
            "cal": Path(args.cal).name if args.cal else "",
            "allow_exp_formats": args.allow_exp_formats,
        }, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        # ---- Stage 1: Exact non-expert ladder Forward-KL ----
        stage1_kls_path = out_dir / "stage1_nonexp_kls.tsv"
        stage1_e2_path = out_dir / "stage1_nonexp_arm1.tsv"
        stage1_e3_path = out_dir / "stage1_nonexp_arm2.tsv"
        if "nonexp" in want_stages:
            done_ckpt = out_dir / "stage1_nonexp.done.jsonl"
            seen_units = _load_done_jsonl(done_ckpt, run_key, "unit_id")
            req_fmts = [x.strip().lower() for x in args.nonexp_ladder.split(",") if x.strip()]
            with open(done_ckpt, "a", encoding="utf-8") as fckpt:
                for idx_u, tname in enumerate(movable_nonexp):
                    if tname in seen_units:
                        continue
                    spec = tgf.tensors[tname]
                    dims = [spec.in_features, spec.out_features]
                    base_fmt = GGML_ID_TO_NAME.get(spec.ggml_type, "")
                    base_b = spec.nbytes
                    cat = classify_nano_tensor(tname, dims)
                    layer_i = lin_reg[tname][2] if tname != "output.weight" else -1
                    unit_lines: List[str] = []
                    # Teacher baseline rung (KL = 0)
                    for dom in domains:
                        unit_lines.append(f"{tname}\t{base_fmt}\t{base_b}\t0\t{dom}\t{layer_i}\t{cat}\t0")
                    tried_sizes = {base_b}
                    for req_f in req_fmts:
                        rfmt = resolve_fmt_for_shape(req_f, dims)
                        if rfmt is None or rfmt == base_fmt:
                            continue
                        if not (store.has_cached_slab(tgf, tname, rfmt) or store.can_encode(rfmt)):
                            if not args.allow_missing_rungs:
                                raise RuntimeError(
                                    f"Missing encoder for requested non-expert rung '{rfmt}' on '{tname}' "
                                    f"(pass --allow-missing-rungs to skip)"
                                )
                            continue
                        cand_b = tensor_nbytes(rfmt, dims)
                        if cand_b is None or cand_b >= base_b or cand_b in tried_sizes:
                            continue
                        tried_sizes.add(cand_b)
                        kls, nb_real, actual_fmt = swap_and_score_linear(tname, rfmt)
                        for dom in domains:
                            unit_lines.append(f"{tname}\t{actual_fmt}\t{nb_real}\t{kls[dom]:.10g}\t{dom}\t{layer_i}\t{cat}\t0")
                    seen_units[tname] = unit_lines
                    fckpt.write(json.dumps({"run_key": run_key, "unit_id": tname, "lines": unit_lines}) + "\n")
                    fckpt.flush()
                    if (idx_u + 1) % 25 == 0 or (idx_u + 1) == len(movable_nonexp):
                        print(f"[STAGE 1] {idx_u + 1}/{len(movable_nonexp)} non-expert tensors scored")

            all_lines = ["# unit_id\tformat\tbytes\tkl\tdomain\tlayer\trole\tpinned"]
            for tname in sorted(seen_units.keys()):
                all_lines.extend(seen_units[tname])
            _atomic_write_text(stage1_kls_path, "\n".join(all_lines) + "\n")
            n1 = nonexp_kls_to_edge_tsv(stage1_kls_path, stage1_e2_path, allow_aif35=False, allow_exp_formats=args.allow_exp_formats)
            n2 = nonexp_kls_to_edge_tsv(stage1_kls_path, stage1_e3_path, allow_aif35=True, allow_exp_formats=args.allow_exp_formats)
            print(f"[STAGE 1] DONE nonexp_units={len(seen_units)} arm1_edges={n1} arm2_edges={n2}")
            summary["nonexp"] = {"units": len(seen_units), "arm1_edges": n1, "arm2_edges": n2}

        # ---- Stage 2: Exact layer-level MoE transitions ----
        stage2_path = out_dir / "stage2_layers.tsv"
        if "layers" in want_stages:
            done_ckpt = out_dir / "stage2_layers.done.jsonl"
            seen_layers = _load_done_jsonl(done_ckpt, run_key, "layer")
            with open(done_ckpt, "a", encoding="utf-8") as fckpt:
                for li in moe_layers:
                    if str(li) in seen_layers:
                        continue
                    kls_35, f35_actual = swap_and_score_moe_layer(li, "aif35_v3")
                    kls_25, f25_actual = swap_and_score_moe_layer(li, "aif25_v3")
                    l_lines: List[str] = []
                    for dom in domains:
                        dk_mx35 = kls_35[dom]
                        dk_3525 = kls_25[dom] - kls_35[dom]
                        dk_mx25 = kls_25[dom]
                        l_lines.append(f"{li}\tmxfp4\t{f35_actual}\t{dom}\t{dk_mx35:.10g}")
                        l_lines.append(f"{li}\t{f35_actual}\t{f25_actual}\t{dom}\t{dk_3525:.10g}")
                        l_lines.append(f"{li}\tmxfp4\t{f25_actual}\t{dom}\t{dk_mx25:.10g}")
                    seen_layers[str(li)] = l_lines
                    fckpt.write(json.dumps({"run_key": run_key, "layer": li, "lines": l_lines}) + "\n")
                    fckpt.flush()
                    print(f"[STAGE 2] L={li} MX->35={kls_35[domains[0]]:.4e} MX->25={kls_25[domains[0]]:.4e}")
            out_lines = ["layer\tformat_cur\tformat_next\tdomain\tdelta_kl"]
            for li in moe_layers:
                out_lines.extend(seen_layers[str(li)])
            _atomic_write_text(stage2_path, "\n".join(out_lines) + "\n")
            print(f"[STAGE 2] DONE moe_layers={len(moe_layers)}")
            summary["layers"] = {"moe_layers": len(moe_layers), "tsv": str(stage2_path)}

        # ---- Stage 3: Hybrid probe + llama-amp-dkl pass 1 + boundary re-probe + pass 2 ----
        arm1_json = out_dir / "arm1_dkl_plan.json"
        arm2_json = out_dir / "arm2_dkl_plan.json"
        if "boundary" in want_stages:
            dkl_bin = _find_dkl_bin(args.dkl_bin, args.lib_dir)
            if dkl_bin is None:
                raise RuntimeError("llama-amp-dkl binary not found; pass --dkl-bin /path/to/llama-amp-dkl")
            spec_up0 = tgf.tensors[f"blk.{moe_layers[0]}.ffn_up_exps.weight"]
            exp_dims = (spec_up0.in_features, spec_up0.out_features)
            n_exp = spec_up0.n_slices
            # Auto-size target bytes proportionally for tiny synthetic models when --movable-target-bytes is supplied
            if args.movable_target_bytes is not None:
                mov_target = int(args.movable_target_bytes)
                budget_info = {"movable_target_bytes": mov_target, "mode": "explicit"}
            else:
                mov_target, budget_info = _compute_movable_target_bytes(
                    teacher_path, args.target_bytes, movable_nonexp, moe_layers, n_exp,
                )
            _atomic_write_text(out_dir / "budget_breakdown.json", json.dumps(budget_info, indent=2) + "\n")
            print(f"[STAGE 3] movable_target_bytes={mov_target} ({mov_target/1024**3:.4f} GiB)")

            dom_weights_arg = ",".join(f"{d}=1" for d in domains)
            stage3_res: Dict[str, object] = {}
            for arm_name, ne_tsv, ladder_name, emit_m5 in (
                ("arm1", stage1_e2_path, "nano_2way", True),
                ("arm2", stage1_e3_path, "nano_3way", False),
            ):
                arm_short = "2way" if arm_name == "arm1" else "3way"
                p1_tsv = out_dir / f"probes_{arm_name}_pass1.tsv"
                p1_json = out_dir / f"{arm_name}_pass1.json"
                build_hybrid_probe_tsv(
                    ne_tsv, stage2_path,
                    Path(args.gatesq_tsv) if args.gatesq_tsv else None,
                    Path(args.scan_proxy_tsv) if args.scan_proxy_tsv else None,
                    Path(args.counts_tsv) if args.counts_tsv else None,
                    arm_short, p1_tsv,
                    allow_exp_formats=args.allow_exp_formats,
                    allow_nonexp_aif35=(arm_short == "3way"),
                    n_expert=n_exp,
                    expert_dims=exp_dims,
                    allow_uniform_proxy=args.allow_uniform_proxy,
                )
                cmd1 = [
                    str(dkl_bin), "--probes", str(p1_tsv), "--mode", "surrogate",
                    "--ladder", ladder_name, "--target-bytes", str(mov_target),
                    "--domain-weights", dom_weights_arg, "--convexify-hull", "--fill-slack",
                    "--check-fmt-policy", "--arch", "nemochonk", "--out-json", str(p1_json),
                ]
                if args.allow_exp_formats:
                    cmd1.append("--allow-exp-formats")
                subprocess.run(cmd1, check=True)
                plan1 = json.loads(p1_json.read_text(encoding="utf-8"))

                # Identify contested boundary experts closest to the marginal cutoff ratio
                exp_units = [u for u in plan1["units"] if str(u["unit_id"]).startswith("exp:")]
                ratios = [float(u["last_ratio"]) for u in exp_units if float(u["last_ratio"]) > 0.0]
                exp_ov: Dict[Tuple[int, str, str, str, int], float] = {}
                reprobed_count = 0
                if args.boundary_experts > 0 and ratios:
                    cutoff_r = max(ratios)
                    # Pick experts closest to the marginal cutoff across all MoE layers
                    scored_b = sorted(
                        exp_units,
                        key=lambda u: abs(float(u["last_ratio"]) - cutoff_r),
                    )[: args.boundary_experts]
                    by_layer_e: Dict[int, List[int]] = defaultdict(list)
                    for u in scored_b:
                        by_layer_e[int(u["layer"])].append(int(u["expert"]))
                    f35 = resolve_fmt_for_shape("aif35_v3", list(exp_dims)) or "aif35_v3"
                    f25 = resolve_fmt_for_shape("aif25_v3", list(exp_dims)) or "aif25_v3"
                    for li, elist in sorted(by_layer_e.items()):
                        elist = sorted(set(elist))
                        for b0 in range(0, len(elist), max(1, args.boundary_batch)):
                            batch = elist[b0 : b0 + max(1, args.boundary_batch)]
                            if arm_short == "2way":
                                kls_b25 = swap_and_score_expert_batch(li, batch, f25)
                                for dom in domains:
                                    per_e = kls_b25[dom] / len(batch)
                                    for e in batch:
                                        exp_ov[(li, "mxfp4", f25, dom, e)] = per_e
                            else:
                                kls_b35 = swap_and_score_expert_batch(li, batch, f35)
                                kls_b25 = swap_and_score_expert_batch(li, batch, f25)
                                for dom in domains:
                                    pe35 = kls_b35[dom] / len(batch)
                                    pe3525 = (kls_b25[dom] - kls_b35[dom]) / len(batch)
                                    for e in batch:
                                        exp_ov[(li, "mxfp4", f35, dom, e)] = pe35
                                        exp_ov[(li, f35, f25, dom, e)] = pe3525
                            reprobed_count += len(batch)

                p2_tsv = out_dir / f"probes_{arm_name}.tsv"
                build_hybrid_probe_tsv(
                    ne_tsv, stage2_path,
                    Path(args.gatesq_tsv) if args.gatesq_tsv else None,
                    Path(args.scan_proxy_tsv) if args.scan_proxy_tsv else None,
                    Path(args.counts_tsv) if args.counts_tsv else None,
                    arm_short, p2_tsv,
                    allow_exp_formats=args.allow_exp_formats,
                    allow_nonexp_aif35=(arm_short == "3way"),
                    n_expert=n_exp,
                    expert_dims=exp_dims,
                    expert_overrides=exp_ov if exp_ov else None,
                    allow_uniform_proxy=args.allow_uniform_proxy,
                )
                out_j = arm1_json if arm_name == "arm1" else arm2_json
                out_t = out_dir / f"{arm_name}_dkl_plan.tsv"
                out_p = out_dir / f"{arm_name}_nonexp.plan"
                cmd2 = [
                    str(dkl_bin), "--probes", str(p2_tsv), "--mode", "surrogate",
                    "--ladder", ladder_name, "--target-bytes", str(mov_target),
                    "--domain-weights", dom_weights_arg, "--convexify-hull", "--fill-slack",
                    "--check-fmt-policy", "--arch", "nemochonk",
                    "--out-json", str(out_j), "--out-tsv", str(out_t), "--emit-plan-file", str(out_p),
                ]
                if args.allow_exp_formats:
                    cmd2.append("--allow-exp-formats")
                if emit_m5:
                    cmd2.extend([
                        "--emit-m5plan", str(out_dir / "arm1.m5plan"),
                        "--m5-latent", str(exp_dims[0]), "--m5-ff", str(exp_dims[1]), "--m5-experts", str(n_exp),
                    ])
                try:
                    subprocess.run(cmd2, check=True)
                except subprocess.CalledProcessError:
                    if emit_m5:
                        # If all experts fell into 1 tier (e.g. tiny synthetic test), retry without --emit-m5plan cleanly
                        cmd2_nom5 = cmd2[: cmd2.index("--emit-m5plan")]
                        subprocess.run(cmd2_nom5, check=True)
                    else:
                        raise
                plan2 = json.loads(out_j.read_text(encoding="utf-8"))
                stage3_res[arm_name] = {
                    "plan_json": str(out_j),
                    "total_bytes": plan2["total_bytes"],
                    "reprobed_experts": reprobed_count,
                    "per_format_counts": plan2["per_format_counts"],
                }
                print(f"[STAGE 3] {arm_name} DONE total_bytes={plan2['total_bytes']} reprobed={reprobed_count} counts={plan2['per_format_counts']}")
            summary["boundary"] = stage3_res

        # ---- Stage 4: Splice Arm 1 GGUF + full eval (teacher freed before loading Arm 1 / Arm 2 to avoid OOM!) ----
        if "eval" in want_stages:
            ev_ids, ev_mask = _load_domain_streams(args.eval_tokens)
            ev_teacher_h, _ev_layer_h = _cache_teacher(ev_ids)
            ev_h_paths: Dict[str, Path] = {}
            for dom, th_t in ev_teacher_h.items():
                hp = out_dir / f"ev_teacher_h_{dom}.pt"
                torch.save(th_t, hp)
                ev_h_paths[dom] = hp
            del ev_teacher_h, _ev_layer_h
            # Persist teacher output.weight handle alone (~0.8 GiB) and free the ~54 GiB teacher model before loading Arm 1 / Arm 2!
            t_out_cpu = t_out_handle.storage.detach().cpu() if t_out_handle.storage is not None else None
            t_out_meta = (t_out_handle.name, t_out_handle.ggml_type, t_out_handle.K, t_out_handle.M,
                          t_out_handle.n_slices, t_out_handle.nbytes, t_out_handle.is_ai_plus,
                          t_out_handle.rot_block, t_out_handle.slab_rows, t_out_handle.default_tile_dtype)
            del model, lin_reg, t_out_handle, teacher_h, layer_in_h
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

            from amp_train import AmpWeightHandle
            t_out_eval_h = AmpWeightHandle(
                name=t_out_meta[0], ggml_type=t_out_meta[1], K=t_out_meta[2], M=t_out_meta[3],
                n_slices=t_out_meta[4], nbytes=t_out_meta[5], is_ai_plus=t_out_meta[6],
                rot_block=t_out_meta[7], slab_rows=t_out_meta[8], default_tile_dtype=t_out_meta[9],
                storage=(t_out_cpu.to(device=device) if (t_out_cpu is not None and device.startswith("cuda")) else t_out_cpu),
            )

            def _eval_full_model(mdl) -> Dict[str, Dict[str, float]]:
                res_d: Dict[str, Dict[str, float]] = {}
                with torch.no_grad():
                    for dom in domains:
                        hs = mdl.forward_hidden(ev_ids[dom])
                        ht = torch.load(ev_h_paths[dom], map_location=device, weights_only=True).to(dtype=torch.float32)
                        m = ev_mask[dom]
                        kl_v, top1_v = _eval_head_kl_and_top1(
                            hs[m].unsqueeze(0), mdl.output_handle, ht[m].unsqueeze(0), t_out_eval_h,
                            tgf.lib, n_chunk=args.head_n_chunk, m_tile=args.head_m_tile,
                        )
                        res_d[dom] = {"fwd_kl": kl_v, "top1": top1_v, "scored_tokens": int(m.sum().item())}
                tot_n = sum(v["scored_tokens"] for v in res_d.values())
                res_d["pooled"] = {
                    "fwd_kl": sum(v["fwd_kl"] * v["scored_tokens"] for k, v in res_d.items() if k != "pooled") / max(tot_n, 1),
                    "top1": sum(v["top1"] * v["scored_tokens"] for k, v in res_d.items() if k != "pooled") / max(tot_n, 1),
                    "scored_tokens": tot_n,
                }
                return res_d

            stage4_res: Dict[str, object] = {}

            # Arm 1: splice exact 2-way hot/cold GGUF and verify <= target_bytes
            if arm1_json.is_file():
                p1 = json.loads(arm1_json.read_text(encoding="utf-8"))
                ne_ov: Dict[str, Tuple[int, Path]] = {}
                by_l_tier: Dict[int, Dict[int, str]] = defaultdict(dict)
                for u in p1["units"]:
                    uid, fmt = str(u["unit_id"]), str(u["format"]).lower()
                    if uid.startswith("exp:"):
                        by_l_tier[int(u["layer"])][int(u["expert"])] = fmt
                    else:
                        bin_p, tid, _k, _m, _ns, _nb = store.get_or_encode_tensor(tgf, uid, fmt)
                        ne_ov[uid] = (tid, bin_p)
                splits_2way: Dict[int, Dict[str, object]] = {}
                for li, emap in sorted(by_l_tier.items()):
                    tiers = sorted(set(emap.values()))
                    if len(tiers) == 2:
                        hot_f = "mxfp4" if "mxfp4" in tiers else tiers[0]
                        cold_f = [t for t in tiers if t != hot_f][0]
                        up_hp, hot_tid, *_ = store.get_or_encode_tensor(tgf, f"blk.{li}.ffn_up_exps.weight", hot_f)
                        dn_hp, *_ = store.get_or_encode_tensor(tgf, f"blk.{li}.ffn_down_exps.weight", hot_f)
                        up_cp, cold_tid, *_ = store.get_or_encode_tensor(tgf, f"blk.{li}.ffn_up_exps.weight", cold_f)
                        dn_cp, *_ = store.get_or_encode_tensor(tgf, f"blk.{li}.ffn_down_exps.weight", cold_f)
                        n_e = max(emap.keys()) + 1
                        splits_2way[li] = {
                            "hot_type_id": hot_tid, "cold_type_id": cold_tid,
                            "is_hot": [emap[e] == hot_f for e in range(n_e)],
                            "up_hot_path": up_hp, "down_hot_path": dn_hp,
                            "up_cold_path": up_cp, "down_cold_path": dn_cp,
                        }
                    else:
                        only_f = tiers[0]
                        up_p, u_tid, *_ = store.get_or_encode_tensor(tgf, f"blk.{li}.ffn_up_exps.weight", only_f)
                        dn_p, d_tid, *_ = store.get_or_encode_tensor(tgf, f"blk.{li}.ffn_down_exps.weight", only_f)
                        ne_ov[f"blk.{li}.ffn_up_exps.weight"] = (u_tid, up_p)
                        ne_ov[f"blk.{li}.ffn_down_exps.weight"] = (d_tid, dn_p)
                for b40_n in ("blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight"):
                    if b40_n in tgf.tensors and b40_n not in ne_ov:
                        b40_p, b40_tid, *_ = store.get_or_encode_tensor(tgf, b40_n, "aif25_v3")
                        ne_ov[b40_n] = (b40_tid, b40_p)
                arm1_gguf = out_dir / "arm1_nano_dkl.gguf"
                max_b = None if args.movable_target_bytes is not None else args.target_bytes
                sp_info = splice_dkl_gguf(teacher_path, arm1_gguf, nonexp_overrides=ne_ov, expert_2way_splits=splits_2way, max_total_bytes=max_b)
                with AmpGGUFFile(arm1_gguf, lib=tgf.lib) as sgf:
                    m_arm1 = NemoChonkModel(sgf, device=device, heal_scales=False, strict=True, lib=tgf.lib)
                    m_arm1.eval()
                    arm1_eval = _eval_full_model(m_arm1)
                    del m_arm1
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                stage4_res["arm1"] = {"splice": sp_info, "eval": arm1_eval}
                print(f"[STAGE 4] Arm 1 spliced={sp_info['total_bytes']} B | pooled KL={arm1_eval['pooled']['fwd_kl']:.5f} top1={arm1_eval['pooled']['top1']*100:.2f}%")

            # Arm 2 (P0-7): reload a fresh model + compact per-tier sub-stacks ONLY (never duplicates full 512-expert stacks!)
            if arm2_json.is_file():
                p2 = json.loads(arm2_json.read_text(encoding="utf-8"))
                m_arm2 = NemoChonkModel(tgf, device=device, heal_scales=False, strict=True, lib=tgf.lib)
                m_arm2.eval()
                reg2 = _build_linear_registry(m_arm2)
                by_l_tier2: Dict[int, Dict[int, str]] = defaultdict(dict)
                compact_refs = []
                try:
                    for u in p2["units"]:
                        uid, fmt = str(u["unit_id"]), str(u["format"]).lower()
                        if uid.startswith("exp:"):
                            by_l_tier2[int(u["layer"])][int(u["expert"])] = fmt
                        elif uid in reg2:
                            owner, attr, _sl = reg2[uid]
                            bp, tid, K, M, ns, _nb = store.get_or_encode_tensor(tgf, uid, fmt)
                            setattr(owner, attr, _make_handle_from_bin(tgf.lib, uid, bp, tid, K, M, ns, device))
                    for li, emap in sorted(by_l_tier2.items()):
                        compact_refs.extend(_apply_arm2_layer_overrides(m_arm2.layers[li].ffn, li, emap, tgf, store, device))
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    arm2_eval = _eval_full_model(m_arm2)
                finally:
                    del m_arm2, reg2, compact_refs
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                stage4_res["arm2"] = {"plan_total_bytes": p2["total_bytes"], "eval": arm2_eval}
                print(f"[STAGE 4] Arm 2 (3-way compact exact preview) pooled KL={arm2_eval['pooled']['fwd_kl']:.5f} top1={arm2_eval['pooled']['top1']*100:.2f}%")

            for hp in ev_h_paths.values():
                hp.unlink(missing_ok=True)
            del t_out_eval_h
            _atomic_write_text(out_dir / "stage4_summary.json", json.dumps(stage4_res, indent=2) + "\n")
            summary["eval"] = stage4_res

    return summary


def _load_amp_lib(lib_dir: Path, device: str):
    from amp_train.ffi import load_amp_train_lib
    cand = lib_dir / ("libamp_train.so" if device.startswith("cuda") else "libamp_train_cpu.so")
    return load_amp_train_lib(cand if cand.is_file() else None, prefer_cuda=device.startswith("cuda"))


def _find_dkl_bin(explicit: Optional[str], lib_dir: Optional[str]) -> Optional[Path]:
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit))
    if lib_dir:
        cands.append(Path(lib_dir) / "llama-amp-dkl")
    for env_k in ("AMP_TRAIN_LIB", "AMP_TRAIN_CPU_LIB"):
        ev = os.environ.get(env_k, "").strip()
        if ev:
            cands.append(Path(ev).parent / "llama-amp-dkl")
    here = Path(__file__).resolve()
    cands.extend([here.parents[2] / "build" / "bin" / "llama-amp-dkl"])
    return next((p for p in cands if p.is_file()), None)


def _run_synthetic_e2e_self_test() -> None:
    """Test real swap_and_score() + Stages 0->4 on a tiny synthetic NemoChonk GGUF (CPU, zero fake dKL)."""
    try:
        import numpy as np
        import torch
        ROOT_TRAIN = Path(__file__).resolve().parents[1] / "amp-train"
        if str(ROOT_TRAIN) not in sys.path:
            sys.path.insert(0, str(ROOT_TRAIN))
        from amp_train import load_amp_train_lib
        sys.path.insert(0, str(ROOT_TRAIN / "tests"))
        from test_mxfp4_scale_heal import _build_synthetic_nemochonk_gguf, _make_f32_bytes, _make_mxfp4_bytes, _write_gguf_v3
    except (ImportError, FileNotFoundError) as exc:
        print(f"[SKIP] Synthetic NemoChonk Stage 0->4 self-test skipped (build libamp_train_cpu.so + torch to enable): {exc}")
        return

    try:
        lib = load_amp_train_lib(prefer_cuda=False)
    except FileNotFoundError as exc:
        print(f"[SKIP] Synthetic NemoChonk Stage 0->4 self-test skipped: {exc}")
        return

    dkl_bin = _find_dkl_bin(None, None)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        gguf_p = p / "synth_nemo.gguf"
        # Build an UNSPLIT synthetic NemoChonk GGUF with BF16 movable non-experts + MXFP4 MoE experts
        D, H_att, d_head, V = 256, 4, 64, 64
        h_ssm, d_state, v_head, r_hh, d_conv = 2, 128, 64, 3, 4
        d_inner = h_ssm * v_head
        d_ssm_k = h_ssm * d_state
        C_conv = d_ssm_k + r_hh * (d_ssm_k + d_inner)
        idx_h, idx_d, top_k = 2, 128, 4
        d_lat, f_exp, n_exp, n_used, hc = 256, 256, 4, 2, 3
        GGML_F32, GGML_BF16, GGML_Q8, GGML_MX = 0, 30, 8, 39
        ones_f = lambda n: np.ones(n, dtype="<f4").tobytes()
        hc_mix_id = np.eye(hc, dtype="<f4").tobytes()
        hc_w = np.full(hc, 1.0 / hc, dtype="<f4").tobytes()
        bf16_b = lambda shape, std, seed: (torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * std).to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
        q8_b = lambda K, M, seed: (lambda g: b"".join(struct.pack("<H", torch.tensor(0.01, dtype=torch.float16).view(torch.uint16).item()) + torch.randint(-32, 32, (32,), generator=g, dtype=torch.int8).view(torch.uint8).numpy().tobytes() for _ in range((M * K) // 32)))(torch.Generator().manual_seed(seed))

        kvs = [
            ("general.architecture", "str", "nemochonk"),
            ("nemochonk.block_count", "i64", 2),
            ("nemochonk.embedding_length", "i64", D),
            ("nemochonk.attention.head_count", "i64", H_att),
            ("nemochonk.attention.head_count_kv", "i32_arr", [0, 1]),
            ("nemochonk.attention.key_length", "i64", d_head),
            ("nemochonk.feed_forward_length", "i32_arr", [256, 0]),
            ("nemochonk.expert_feed_forward_length", "i32_arr", [0, f_exp]),
            ("nemochonk.expert_count", "i64", n_exp),
            ("nemochonk.expert_used_count", "i64", n_used),
            ("nemochonk.moe_latent_size", "i64", d_lat),
            ("nemochonk.hyper_connection.count", "i64", hc),
            ("nemochonk.ssm.conv_kernel", "i64", d_conv),
            ("nemochonk.ssm.inner_size", "i64", d_inner),
            ("nemochonk.ssm.state_size", "i64", d_state),
            ("nemochonk.ssm.time_step_rank", "i64", h_ssm),
            ("nemochonk.ssm.group_count", "i64", h_ssm),
            ("nemochonk.ssm.decay_min", "f32", -10.0),
            ("nemochonk.attention.indexer.head_count", "i64", idx_h),
            ("nemochonk.attention.indexer.key_length", "i64", idx_d),
            ("nemochonk.attention.indexer.top_k", "i64", top_k),
            ("nemochonk.attention.layer_norm_rms_epsilon", "f32", 1e-6),
            ("nemochonk.attention.layer_norm_epsilon", "f32", 1e-5),
            ("nemochonk.expert_weights_norm", "bool", True),
            ("nemochonk.expert_weights_scale", "f32", 1.5),
            ("nemochonk.router_bias_space", "str", "score"),
        ]
        tensors = [
            ("token_embd.weight", GGML_Q8, [D, V], q8_b(D, V, 1)),
            ("output.weight", GGML_BF16, [D, V], bf16_b((V, D), 0.1, 2)),
            ("output_norm.weight", GGML_F32, [D], ones_f(D)),
            ("hc_head_read.weight", GGML_F32, [hc], hc_w),
            ("blk.0.attn_norm.weight", GGML_F32, [D], ones_f(D)),
            ("blk.0.hc_attn_read.weight", GGML_F32, [hc], hc_w),
            ("blk.0.hc_attn_write.weight", GGML_F32, [hc], hc_w),
            ("blk.0.hc_attn_mix.weight", GGML_F32, [hc, hc], hc_mix_id),
            ("blk.0.attn_q.weight", GGML_BF16, [D, d_ssm_k], bf16_b((d_ssm_k, D), 0.05, 10)),
            ("blk.0.attn_k.weight", GGML_BF16, [D, d_ssm_k * r_hh], bf16_b((d_ssm_k * r_hh, D), 0.05, 11)),
            ("blk.0.attn_v.weight", GGML_BF16, [D, d_inner * r_hh], bf16_b((d_inner * r_hh, D), 0.05, 12)),
            ("blk.0.attn_output.weight", GGML_BF16, [d_inner, D], bf16_b((D, d_inner), 0.05, 13)),
            ("blk.0.attn_gate.weight", GGML_BF16, [D, d_inner], bf16_b((d_inner, D), 0.05, 14)),
            ("blk.0.ssm_conv1d.weight", GGML_F32, [d_conv, C_conv], _make_f32_bytes((C_conv, d_conv), 0.2, 15)),
            ("blk.0.ssm_alpha.weight", GGML_F32, [D, h_ssm], _make_f32_bytes((h_ssm, D), 0.05, 16)),
            ("blk.0.ssm_beta.weight", GGML_F32, [D, h_ssm * r_hh], _make_f32_bytes((h_ssm * r_hh, D), 0.05, 17)),
            ("blk.0.ssm_a.weight", GGML_F32, [h_ssm], np.full(h_ssm, -0.5, dtype="<f4").tobytes()),
            ("blk.0.ssm_dt.bias", GGML_F32, [h_ssm], np.zeros(h_ssm, dtype="<f4").tobytes()),
            ("blk.0.ssm_norm.weight", GGML_F32, [d_inner], ones_f(d_inner)),
            ("blk.0.ffn_norm.weight", GGML_F32, [D], ones_f(D)),
            ("blk.0.hc_ffn_read.weight", GGML_F32, [hc], hc_w),
            ("blk.0.hc_ffn_write.weight", GGML_F32, [hc], hc_w),
            ("blk.0.hc_ffn_mix.weight", GGML_F32, [hc, hc], hc_mix_id),
            ("blk.0.ffn_up.weight", GGML_BF16, [D, 256], bf16_b((256, D), 0.08, 20)),
            ("blk.0.ffn_down.weight", GGML_BF16, [256, D], bf16_b((D, 256), 0.08, 21)),
            ("blk.1.attn_norm.weight", GGML_F32, [D], ones_f(D)),
            ("blk.1.hc_attn_read.weight", GGML_F32, [hc], hc_w),
            ("blk.1.hc_attn_write.weight", GGML_F32, [hc], hc_w),
            ("blk.1.hc_attn_mix.weight", GGML_F32, [hc, hc], hc_mix_id),
            ("blk.1.attn_q.weight", GGML_BF16, [D, H_att * d_head], bf16_b((H_att * d_head, D), 0.05, 30)),
            ("blk.1.attn_k.weight", GGML_BF16, [D, d_head], bf16_b((d_head, D), 0.05, 31)),
            ("blk.1.attn_v.weight", GGML_BF16, [D, d_head], bf16_b((d_head, D), 0.05, 32)),
            ("blk.1.attn_output.weight", GGML_BF16, [H_att * d_head, D], bf16_b((D, H_att * d_head), 0.05, 33)),
            ("blk.1.indexer.q_norm.weight", GGML_F32, [D], ones_f(D)),
            ("blk.1.indexer.q_norm.bias", GGML_F32, [D], np.zeros(D, dtype="<f4").tobytes()),
            ("blk.1.indexer.k_norm.weight", GGML_F32, [idx_d], ones_f(idx_d)),
            ("blk.1.indexer.k_norm.bias", GGML_F32, [idx_d], np.zeros(idx_d, dtype="<f4").tobytes()),
            ("blk.1.indexer.attn_q_b.weight", GGML_F32, [D, idx_d * idx_h], _make_f32_bytes((idx_d * idx_h, D), 0.05, 34)),
            ("blk.1.indexer.attn_k.weight", GGML_F32, [D, idx_d], _make_f32_bytes((idx_d, D), 0.05, 35)),
            ("blk.1.indexer.proj.weight", GGML_F32, [D, idx_h], _make_f32_bytes((idx_h, D), 0.05, 36)),
            ("blk.1.ffn_norm.weight", GGML_F32, [D], ones_f(D)),
            ("blk.1.hc_ffn_read.weight", GGML_F32, [hc], hc_w),
            ("blk.1.hc_ffn_write.weight", GGML_F32, [hc], hc_w),
            ("blk.1.hc_ffn_mix.weight", GGML_F32, [hc, hc], hc_mix_id),
            ("blk.1.hc_moe_read.weight", GGML_F32, [hc], hc_w),
            ("blk.1.ffn_pre_exp_norm.weight", GGML_F32, [D], ones_f(D)),
            ("blk.1.ffn_gate_inp.weight", GGML_F32, [D, n_exp], _make_f32_bytes((n_exp, D), 0.2, 37)),
            ("blk.1.exp_probs_b.bias", GGML_F32, [n_exp], np.zeros(n_exp, dtype="<f4").tobytes()),
            ("blk.1.ffn_latent_down.weight", GGML_BF16, [D, d_lat], bf16_b((d_lat, D), 0.05, 38)),
            ("blk.1.ffn_latent_up.weight", GGML_BF16, [d_lat, D], bf16_b((D, d_lat), 0.05, 39)),
            ("blk.1.ffn_routed_norm.weight", GGML_F32, [d_lat], ones_f(d_lat)),
            ("blk.1.ffn_up_shexp.weight", GGML_BF16, [D, f_exp], bf16_b((f_exp, D), 0.05, 40)),
            ("blk.1.ffn_down_shexp.weight", GGML_BF16, [f_exp, D], bf16_b((D, f_exp), 0.05, 41)),
            ("blk.1.ffn_up_exps.weight", GGML_MX, [d_lat, f_exp, n_exp], _make_mxfp4_bytes(d_lat, f_exp, n_exp, 42)),
            ("blk.1.ffn_down_exps.weight", GGML_MX, [f_exp, d_lat, n_exp], _make_mxfp4_bytes(f_exp, d_lat, n_exp, 43)),
        ]
        _write_gguf_v3(gguf_p, kvs, tensors)

        # Tiny synthetic nano_e21 trajectory (8 tokens, 6 scored)
        e21_d = p / "e21" / "traj"
        e21_d.mkdir(parents=True)
        for dom, seed in (("coding", 1), ("agentic", 2)):
            rng_ids = np.array([(i * 7 + seed * 3) % V for i in range(8)], dtype=np.int32)
            rng_msk = np.array([0, 0, 1, 1, 1, 1, 1, 1], dtype=np.uint8)
            rng_ids.tofile(e21_d / f"{dom}.i32")
            rng_msk.tofile(e21_d / f"{dom}.u8")

        out_d = p / "out"
        # Pick ~75% of BF16 movable + MXFP4 expert bytes so Arm 1 splits experts into hot+cold cleanly!
        # Non-exp movable ~ 15 BF16 matrices * 256*256*2 B + output; experts = 4 pairs * (2*34816 B)
        mov_sum = sum(
            tensor_nbytes(GGML_ID_TO_NAME[t[1]], t[2]) or 0
            for t in tensors
            if t[0] in ("blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight") or is_movable_nonexp_tensor(t[0], t[2], GGML_ID_TO_NAME[t[1]])
        )
        ns = argparse.Namespace(
            stage="all" if dkl_bin is not None else "layers",
            teacher_gguf=str(gguf_p),
            e21_dir=str(p / "e21"),
            domains="coding,agentic",
            score_tokens=4,
            eval_tokens=6,
            device="cpu",
            out_dir=str(out_d),
            swap_dir=str(p / "slabs"),
            ai4_v3_encode=None,
            hess_dir=None,
            lib_dir=None,
            student_aif25_gguf=None,
            cpu_encode_only=True,
            nonexp_ladder="q8_0,ai8h,ai65nl,aif35_v3",
            allow_missing_rungs=True,
            require_weighted=False,
            cal=None,
            slice_bench_bin=None,
            allow_degraded_cal=False,
            gatesq_tsv=None,
            scan_proxy_tsv=None,
            counts_tsv=None,
            allow_uniform_proxy=True,
            allow_exp_formats=False,
            target_bytes=NANO_TARGET_EXACT_BYTES,
            movable_target_bytes=int(mov_sum * 0.55),
            boundary_experts=2,
            boundary_batch=2,
            dkl_bin=str(dkl_bin) if dkl_bin else None,
            head_n_chunk=4,
            head_m_tile=16,
        )
        if dkl_bin is not None:
            res = run_a100_probe_stage(ns)
            assert res["smoke"]["self_kl_l0"] < 1e-4
            assert res["nonexp"]["units"] >= 10
            assert res["layers"]["moe_layers"] == 1
            assert res["boundary"]["arm1"]["total_bytes"] <= int(mov_sum * 0.55)
            assert res["boundary"]["arm2"]["total_bytes"] <= int(mov_sum * 0.55)
            assert math.isfinite(res["eval"]["arm1"]["eval"]["pooled"]["fwd_kl"])
            assert math.isfinite(res["eval"]["arm2"]["eval"]["pooled"]["fwd_kl"])
            assert (out_d / "arm1_nano_dkl.gguf").is_file()
            print(f"[PASS] synthetic end-to-end Stages 0->4 (Arm1 KL={res['eval']['arm1']['eval']['pooled']['fwd_kl']:.5f}, "
                  f"Arm2 KL={res['eval']['arm2']['eval']['pooled']['fwd_kl']:.5f}, splice verified)")
            # Verify Arm 2 compaction drops full unsplit stacks and is bit-identical to uncompacted overrides.
            from amp_train import AmpGGUFFile
            from amp_train.nemochonk import NemoChonkModel
            st_comp = SlabStore(p / "slabs", cpu_encode_only=True)
            with AmpGGUFFile(gguf_p, lib=lib) as tgf_c:
                m_ref = NemoChonkModel(tgf_c, device="cpu", heal_scales=False, strict=True, lib=lib)
                m_cmp = NemoChonkModel(tgf_c, device="cpu", heal_scales=False, strict=True, lib=lib)
                m_ref.eval(); m_cmp.eval()
                emap_test = {0: "mxfp4", 1: "aif25_v3", 2: "mxfp4", 3: "aif35_v3"}
                ov_ref: Dict[int, Tuple[object, object, int]] = {}
                for tf_t, eid_t in (("aif25_v3", 1), ("aif35_v3", 3)):
                    up_b, up_tid, uk, um, ue, _ = st_comp.get_or_encode_tensor(tgf_c, "blk.1.ffn_up_exps.weight", tf_t)
                    dn_b, dn_tid, dk, dm, de, _ = st_comp.get_or_encode_tensor(tgf_c, "blk.1.ffn_down_exps.weight", tf_t)
                    up_h = _make_handle_from_bin(lib, "blk.1.ffn_up_exps.weight", up_b, up_tid, uk, um, ue, "cpu")
                    dn_h = _make_handle_from_bin(lib, "blk.1.ffn_down_exps.weight", dn_b, dn_tid, dk, dm, de, "cpu")
                    ov_ref[eid_t] = (up_h, dn_h, eid_t)
                m_ref.layers[1].ffn.set_expert_overrides(ov_ref)
                _refs = _apply_arm2_layer_overrides(m_cmp.layers[1].ffn, 1, emap_test, tgf_c, st_comp, "cpu")
                assert m_cmp.layers[1].ffn.up_all is None and m_cmp.layers[1].ffn.down_all is None
                g_t = torch.Generator().manual_seed(99)
                x_t = torch.randn((1, 4, D), generator=g_t)
                sc_t = torch.randn((1, 4, D), generator=g_t)
                with torch.no_grad():
                    y_ref = m_ref.layers[1].ffn(x_t, sc_t)
                    y_cmp = m_cmp.layers[1].ffn(x_t, sc_t)
                assert torch.equal(y_ref, y_cmp), f"Arm 2 compaction mismatch: max_diff={(y_ref - y_cmp).abs().max().item()}"
            print("[PASS] Arm 2 override compaction (drops full mxfp4 stack, bit-identical output)")
            # Verify auto-weighted detection rejects stale unweighted slab even when --cal and --hess-dir are omitted.
            sw_auto = p / "slabs_auto_guard"
            shutil.copytree(p / "slabs", sw_auto)
            cal_meta_p = sw_auto / "aif35_v3" / "blk.1.ffn_up_exps.weight.meta.json"
            cal_meta = json.loads(cal_meta_p.read_text(encoding="utf-8"))
            cal_meta["encoder"] = "ai4_v3_slice_bench_auto_blk8_cal"
            cal_meta["cal_file"] = "deleted.ampcal"
            cal_meta_p.write_text(json.dumps(cal_meta), encoding="utf-8")
            stale_meta_p = sw_auto / "aif35_v3" / "blk.0.attn_q.weight.meta.json"
            stale_meta = json.loads(stale_meta_p.read_text(encoding="utf-8"))
            stale_meta["encoder"] = "ggml_quantize_chunk"
            stale_meta_p.write_text(json.dumps(stale_meta), encoding="utf-8")
            ns_auto = argparse.Namespace(**vars(ns))
            ns_auto.stage = "nonexp"
            ns_auto.out_dir = str(p / "out_auto_guard")
            ns_auto.swap_dir = str(sw_auto)
            ns_auto.nonexp_ladder = "aif35_v3"
            ns_auto.allow_missing_rungs = False
            ns_auto.require_weighted = False
            ns_auto.cal = None
            ns_auto.hess_dir = None
            try:
                run_a100_probe_stage(ns_auto)
                raise AssertionError("auto-weighted guard must reject stale unweighted slab with --cal omitted")
            except RuntimeError as exc:
                assert "unweighted" in str(exc).lower() or "missing encoder" in str(exc).lower(), exc
            print("[PASS] auto-weighted guard rejects stale unweighted slab with --cal omitted")
        else:
            ns.stage = "smoke"
            r0 = run_a100_probe_stage(ns)
            assert r0["smoke"]["self_kl_l0"] < 1e-4
            ns.stage = "nonexp"
            r1 = run_a100_probe_stage(ns)
            assert r1["nonexp"]["units"] >= 10
            ns.stage = "layers"
            r2 = run_a100_probe_stage(ns)
            assert r2["layers"]["moe_layers"] == 1
            print("[PASS] synthetic Stages 0->2 (llama-amp-dkl binary absent; Stages 3-4 skipped)")


def run_self_test() -> None:
    # 1. Exact byte math checks for Nano
    mx = tensor_nbytes("mxfp4", [768, 4096, 1]) * 2
    a35 = tensor_nbytes("aif35_v3", [768, 4096, 1]) * 2
    a25 = tensor_nbytes("aif25_v3", [768, 4096, 1]) * 2
    assert mx == 3_342_336 and a35 == 2_801_664 and a25 == 2_015_232
    assert (mx - a25) * 512 == 648 * 1024 * 1024
    # Latent K=768 rejects AIT4_U2_512 (512-wide) but accepts AI65NL/AI8H/Q8_0/AIF35_V3
    assert resolve_fmt_for_shape("ait4_u2_512", [768, 3072]) is None
    assert resolve_fmt_for_shape("ai65nl", [768, 3072]) == "ai65nl"
    assert resolve_fmt_for_shape("aif35_v3", [768, 3072]) == "aif35_v3"
    assert resolve_fmt_for_shape("aif35_v3", [384, 32]) == "aif35_v3_128"
    assert resolve_fmt_for_shape("aif25_v3", [384, 32]) == "aif25_v3_128"

    # 2. Hybrid TSV merge + nonexp aif35 filtering test
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        kls = p / "kls.tsv"
        ne1 = p / "ne1.tsv"
        ne2 = p / "ne2.tsv"
        ldkl = p / "layer_dkl.tsv"
        gsq = p / "gsq.tsv"
        scan = p / "scan.tsv"
        out2 = p / "out2.tsv"
        out3 = p / "out3.tsv"
        kls.write_text(
            "# unit_id\tformat\tbytes\tkl\tdomain\tlayer\trole\tpinned\n"
            "blk.0.attn_k.weight\tbf16\t33554432\t0\tcoding\t0\tattn\t0\n"
            "blk.0.attn_k.weight\tai65nl\t13893632\t0.002\tcoding\t0\tattn\t0\n"
            "blk.0.attn_k.weight\tait4_u2_512\t8454144\t0.004\tcoding\t0\tattn\t0\n"
            "blk.0.attn_k.weight\taif35_v3\t7471104\t0.006\tcoding\t0\tattn\t0\n"
        )
        assert nonexp_kls_to_edge_tsv(kls, ne1, allow_aif35=False) == 2
        assert nonexp_kls_to_edge_tsv(kls, ne2, allow_aif35=True) == 3
        ldkl.write_text(
            "layer\tformat_cur\tformat_next\tdomain\tdelta_kl\n"
            "3\tmxfp4\taif25_v3\tcoding\t0.01\n"
            "3\tmxfp4\taif35_v3\tcoding\t0.003\n"
            "3\taif35_v3\taif25_v3\tcoding\t0.007\n"
        )
        gsq.write_text("\n".join(f"3 {e} {e+10} {e+10} {1.0+e} {2.0+e} 1" for e in range(512)) + "\n")
        scan.write_text("\n".join(f"3\t{e}\taif25\t0.2\tup\t-\t-\t-\t-\t-\t1" for e in range(512)) + "\n")
        c2 = build_hybrid_probe_tsv(ne1, ldkl, gsq, scan, None, "2way", out2, allow_exp_formats=False)
        assert c2["nonexp_rows"] == 2 and c2["expert_rows"] == 512, c2
        c3 = build_hybrid_probe_tsv(ne2, ldkl, gsq, scan, None, "3way", out3, allow_exp_formats=False)
        assert c3["nonexp_rows"] == 3 and c3["expert_rows"] == 1024, c3
        s_mx25 = sum(float(line.split("\t")[5]) for line in out2.read_text().splitlines() if line.startswith("exp:3:"))
        assert abs(s_mx25 - 0.01) < 1e-8, s_mx25

    # 2b. Batch prepopulate_slabs_with_cal() test (mock ai4-v3-slice-bench verifying exact argv, FP cache, & cache hit)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        gguf_p = p / "mini_prepop.gguf"
        cal_p = p / "mini.ampcal"
        cal_p.write_bytes(b"MOCKCAL")
        log_p = p / "bench_calls.jsonl"
        fake_bench = p / "fake_slice_bench.py"
        fake_bench.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "kv = {args[i]: args[i+1] for i in range(0, len(args), 2)}\n"
            "assert kv['--mode'] == 'auto_blk8'\n"
            "assert kv['--warmup'] == '0' and kv['--reps'] == '1' and kv['--verify'] == '1'\n"
            "assert 'AMP_GGUF_FP_CACHE' in os.environ\n"
            "sys.path.insert(0, %r)\n"
            "import dkl_probe_nano as dpn\n"
            "_, _, ts = dpn.parse_gguf_header(kv['--gguf'])\n"
            "t = [x for x in ts if x['name'] == kv['--tensor']][0]\n"
            "sl = [int(x) for x in kv['--slices'].split(',')]\n"
            "nb = dpn.tensor_nbytes(kv['--fmt'], [t['dims'][0], t['dims'][1], len(sl)])\n"
            "Path(kv['--out']).write_bytes(b'\\x01' * nb)\n"
            "with open(%r, 'a') as f: f.write(json.dumps({'tensor': kv['--tensor'], 'fmt': kv['--fmt'], 'slices': len(sl)}) + '\\n')\n"
            % (str(Path(__file__).resolve().parent), str(log_p))
        )
        os.chmod(fake_bench, 0o755)

        def _wg(path: Path, tensors: List[Tuple[str, int, List[int], bytes]]) -> None:
            def ps(s: str) -> bytes:
                b = s.encode("utf-8")
                return struct.pack("<Q", len(b)) + b
            out = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 1))
            out += ps("general.architecture") + struct.pack("<I", 8) + ps("nemochonk")
            cur = 0
            pls = []
            for nm, tid, dims, raw in tensors:
                out += ps(nm) + struct.pack("<I", len(dims))
                for d in dims:
                    out += struct.pack("<Q", d)
                out += struct.pack("<IQ", tid, cur)
                pls.append((cur, raw))
                cur += ((len(raw) + 31) // 32) * 32
            pad = ((len(out) + 31) // 32) * 32 - len(out)
            out += b"\x00" * pad
            base = len(out)
            for off, raw in pls:
                if base + off > len(out):
                    out += b"\x00" * (base + off - len(out))
                out += raw
            path.write_bytes(bytes(out))

        _wg(gguf_p, [
            ("blk.0.attn_q.weight", 30, [256, 32], b"\x00" * (256 * 32 * 2)),
            ("blk.1.ffn_up_exps.weight", 39, [256, 32, 4], b"\x00" * ((256 * 32 * 4 // 32) * 17)),
            ("blk.40.ffn_up_exps.weight", 39, [256, 32, 4], b"\x00" * ((256 * 32 * 4 // 32) * 17)),
        ])
        sw = p / "slabs"
        st1 = prepopulate_slabs_with_cal(
            gguf_p, sw, cal_path=cal_p, slice_bench_bin=fake_bench, nonexp_ladder=("ai65nl", "aif35_v3"),
        )
        assert st1["slice_bench_encoded"] == 5 and st1["cached_hits"] == 0, st1
        calls1 = [json.loads(l) for l in log_p.read_text().splitlines()]
        assert len(calls1) == 5
        assert any(c["tensor"] == "blk.1.ffn_up_exps.weight" and c["fmt"] == "aif35_v3" and c["slices"] == 4 for c in calls1)
        assert any(c["tensor"] == "blk.40.ffn_up_exps.weight" and c["fmt"] == "aif25_v3" and c["slices"] == 4 for c in calls1)
        # Second call must hit cache 5/5 with zero subprocess spawns
        st2 = prepopulate_slabs_with_cal(
            gguf_p, sw, cal_path=cal_p, slice_bench_bin=fake_bench, nonexp_ladder=("ai65nl", "aif35_v3"),
        )
        assert st2["cached_hits"] == 5 and st2["slice_bench_encoded"] == 0, st2
        assert len(log_p.read_text().splitlines()) == 5
    print("[PASS] prepopulate_slabs_with_cal (exact argv, AMP_GGUF_FP_CACHE, 1-spawn/tensor, cache reuse)")

    # 2c. P0-6 (hess_naming resolution + fail-loud), P0-8 (baseline subtraction), and P1 (done.jsonl key + truncation)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        hd = p / "hess"
        hd.mkdir()
        (hd / "blk.0.attn_in.triu.f32").write_bytes(b"\x00" * 16)
        st_h = SlabStore(p / "slabs", hess_dir=hd)
        assert st_h._find_hess_args("blk.0.attn_q.weight") == ["--hess-triu", str(hd / "blk.0.attn_in.triu.f32")]
        try:
            st_h._find_hess_args("blk.9.attn_q.weight")
            raise AssertionError("P0-6: missing Hessian in --hess-dir must raise RuntimeError")
        except RuntimeError:
            pass
        # cached slabs must carry Hessian-weighted provenance when weighting is required (stale unweighted caches are re-encoded)
        st_w = SlabStore(p / "slabs_w", require_weighted=True, cal_name="a.ampcal")
        base_meta = {"ggml_type": 1, "nbytes": 8, "K": 2, "M": 2, "n_slices": 1}
        assert not st_w.cached_meta_ok(dict(base_meta, encoder="ggml_quantize_chunk"), "aif25_v3", 1, 8, 2, 2, 1)
        assert not st_w.cached_meta_ok(dict(base_meta, encoder="ai4_v3_encode"), "aif25_v3", 1, 8, 2, 2, 1)
        assert not st_w.cached_meta_ok(dict(base_meta, encoder="ai4_v3_slice_bench_auto_blk8_cal", cal_file="b.ampcal"), "aif25_v3", 1, 8, 2, 2, 1)
        assert st_w.cached_meta_ok(dict(base_meta, encoder="ai4_v3_slice_bench_auto_blk8_cal", cal_file="a.ampcal"), "aif25_v3", 1, 8, 2, 2, 1)
        assert st_w.cached_meta_ok(dict(base_meta, encoder="ggml_quantize_chunk"), "q8_0", 1, 8, 2, 2, 1)
        assert SlabStore(p / "slabs_u").cached_meta_ok(dict(base_meta, encoder="ggml_quantize_chunk"), "aif25_v3", 1, 8, 2, 2, 1)
        assert abs(_subtract_baseline(0.0025, 0.0005) - 0.0020) < 1e-12
        dj = p / "done.jsonl"
        dj.write_text('{"run_key":"rk1","unit_id":"u0","lines":["a"]}\n{"run_key":"rk1","unit_id":"trunc')
        got = _load_done_jsonl(dj, "rk1", "unit_id")
        assert got == {"u0": ["a"]}, got
        try:
            _load_done_jsonl(dj, "rk2", "unit_id")
            raise AssertionError("mismatched run_key must raise RuntimeError")
        except RuntimeError:
            pass
    print("[PASS] P0-6/P0-8/done.jsonl guards (hess_naming resolve+fail-loud, baseline sub, run_key+trunc tail)")

    # 2d. P0-1/P1-1: pre-populated ait4_u2_512 slab works with can_encode=False and allow_missing_rungs=False,
    #     and _swap_dir_has_cal_slabs auto-enables weighted-provenance enforcement even without --cal.
    with tempfile.TemporaryDirectory() as td:
        from types import SimpleNamespace
        p = Path(td)
        sw = p / "slabs_ait4"
        tname = "blk.0.attn_q.weight"
        K_t, M_t = 512, 16
        tid_ait4 = NAME_TO_GGML_ID["ait4_u2_512"]
        exp_b = int(tensor_nbytes("ait4_u2_512", [K_t, M_t, 1]))
        fake_tgf = SimpleNamespace(tensors={tname: SimpleNamespace(in_features=K_t, out_features=M_t, n_slices=1, ggml_type=30, nbytes=K_t * M_t * 2)})
        st_noenc = SlabStore(sw, ai4_v3_encode_bin=None, require_weighted=True, cal_name=None)
        assert not st_noenc.can_encode("ait4_u2_512")
        bin_p, meta_p = st_noenc.slab_paths(tname, "ait4_u2_512")
        bin_p.parent.mkdir(parents=True, exist_ok=True)
        bin_p.write_bytes(b"\x01" * exp_b)
        meta_p.write_text(json.dumps({
            "tensor": tname, "fmt": "ait4_u2_512", "ggml_type": tid_ait4,
            "K": K_t, "M": M_t, "n_slices": 1, "nbytes": exp_b,
            "encoder": "ai4_v3_slice_bench_auto_blk8_cal", "cal_file": "model.ampcal",
        }), encoding="utf-8")
        assert _swap_dir_has_cal_slabs(sw)
        assert st_noenc.has_cached_slab(fake_tgf, tname, "ait4_u2_512")
        got_p, got_tid, got_k, got_m, got_ns, got_nb = st_noenc.get_or_encode_tensor(fake_tgf, tname, "ait4_u2_512")
        assert got_p == bin_p and got_tid == tid_ait4 and got_nb == exp_b
        # Stale unweighted slab must fail has_cached_slab when require_weighted=True (even with cal_name=None).
        meta_p.write_text(json.dumps({
            "tensor": tname, "fmt": "ait4_u2_512", "ggml_type": tid_ait4,
            "K": K_t, "M": M_t, "n_slices": 1, "nbytes": exp_b,
            "encoder": "ggml_quantize_chunk",
        }), encoding="utf-8")
        assert not _swap_dir_has_cal_slabs(sw)
        assert not st_noenc.has_cached_slab(fake_tgf, tname, "ait4_u2_512")
    print("[PASS] P0-1/P1-1 slab cache guards (ait4_u2_512 cached w/o encoder + auto-weighted detection)")

    # 3. Real Stages 0->4 CPU end-to-end test on synthetic NemoChonk GGUF
    _run_synthetic_e2e_self_test()
    print("[PASS] dkl_probe_nano self-test")


def main() -> int:
    ap = argparse.ArgumentParser(description="Mistral 5 Nano Delta-KL probe harness & autonomous A100 driver")
    ap.add_argument("--byte-budget", metavar="GGUF", help="Print exact read-only byte headroom table from a Nano GGUF header")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only end-to-end self-tests")
    ap.add_argument("--build-hybrid-probes", action="store_true", help="Merge Stage 1 non-expert + Stage 2 layer dKL into llama-amp-dkl TSV")
    ap.add_argument("--nonexp-tsv", type=Path)
    ap.add_argument("--layer-dkl-tsv", type=Path)
    ap.add_argument("--gatesq-tsv", type=Path)
    ap.add_argument("--scan-proxy-tsv", type=Path)
    ap.add_argument("--counts-tsv", type=Path)
    ap.add_argument("--arm", choices=("2way", "3way"), default="2way")
    ap.add_argument("--out-tsv", type=Path)
    ap.add_argument("--allow-exp-formats", action="store_true")
    ap.add_argument("--allow-uniform-proxy", action="store_true")
    # Colab A100 execution flags
    ap.add_argument("--stage", choices=("smoke", "nonexp", "layers", "boundary", "eval", "all"), help="Run probe stage(s)")
    ap.add_argument("--teacher-gguf")
    ap.add_argument("--student-aif25-gguf")
    ap.add_argument("--e21-dir", default="./nano_e21")
    ap.add_argument("--domains", default="coding,agentic,rag")
    ap.add_argument("--score-tokens", type=int, default=1024)
    ap.add_argument("--eval-tokens", type=int, default=4096)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="./out")
    ap.add_argument("--swap-dir")
    ap.add_argument("--prepopulate-slabs", action="store_true", help="Batch pre-encode candidate slabs with production Hessians via ai4-v3-slice-bench (allows deleting .ampcal before Stage 4)")
    ap.add_argument("--cal", help="Path to production .ampcal (e.g. nano_1m.ampcal) for Hessian-weighted --prepopulate-slabs")
    ap.add_argument("--slice-bench-bin", help="Path to ai4-v3-slice-bench CUDA binary")
    ap.add_argument("--allow-degraded-cal", action="store_true")
    ap.add_argument("--ai4-v3-encode")
    ap.add_argument("--hess-dir")
    ap.add_argument("--lib-dir")
    ap.add_argument("--dkl-bin")
    ap.add_argument("--cpu-encode-only", action="store_true")
    ap.add_argument("--nonexp-ladder", default="q8_0,ai8h,ai65nl,ait4_u2_512,aif35_v3")
    ap.add_argument("--allow-missing-rungs", action="store_true", help="Allow skipping rungs lacking an encoder (default: fail closed)")
    ap.add_argument("--require-weighted", action="store_true", help="Require Hessian-weighted provenance for AI+ slabs even when --cal/--hess-dir are omitted (auto-enabled if --swap-dir has calibrated slabs)")
    ap.add_argument("--target-bytes", type=int, default=NANO_TARGET_EXACT_BYTES)
    ap.add_argument("--movable-target-bytes", type=int, default=None)
    ap.add_argument("--boundary-experts", type=int, default=512)
    ap.add_argument("--boundary-batch", type=int, default=16)
    ap.add_argument("--head-n-chunk", type=int, default=256)
    ap.add_argument("--head-m-tile", type=int, default=2048)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if args.byte_budget:
        print_byte_budget_report(compute_byte_budget_report(args.byte_budget))
        return 0
    if args.build_hybrid_probes:
        for req in ("nonexp_tsv", "layer_dkl_tsv", "out_tsv"):
            if getattr(args, req) is None:
                ap.error(f"--{req.replace('_', '-')} is required with --build-hybrid-probes")
        stats = build_hybrid_probe_tsv(
            args.nonexp_tsv, args.layer_dkl_tsv, args.gatesq_tsv, args.scan_proxy_tsv,
            args.counts_tsv, args.arm, args.out_tsv,
            allow_exp_formats=args.allow_exp_formats,
            allow_uniform_proxy=args.allow_uniform_proxy,
        )
        print(json.dumps(stats))
        return 0
    if args.prepopulate_slabs:
        if not args.teacher_gguf:
            ap.error("--teacher-gguf is required with --prepopulate-slabs")
        swap_d = Path(args.swap_dir) if args.swap_dir else (Path(args.out_dir) / "slabs")
        prepopulate_slabs_with_cal(
            Path(args.teacher_gguf),
            swap_d,
            cal_path=Path(args.cal) if args.cal else None,
            slice_bench_bin=Path(args.slice_bench_bin) if args.slice_bench_bin else None,
            nonexp_ladder=[x.strip().lower() for x in args.nonexp_ladder.split(",") if x.strip()],
            student_aif25_gguf=Path(args.student_aif25_gguf) if args.student_aif25_gguf else None,
            lib_dir=Path(args.lib_dir) if args.lib_dir else None,
            allow_degraded_cal=args.allow_degraded_cal,
        )
        return 0
    if args.stage:
        if not args.teacher_gguf:
            ap.error("--teacher-gguf is required with --stage")
        run_a100_probe_stage(args)
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
