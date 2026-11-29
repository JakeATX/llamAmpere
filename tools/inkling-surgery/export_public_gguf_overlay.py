#!/usr/bin/env python3
"""Public zero-dependency-binary HF-to-GGUF & HF-overlay exporter for Inkling 2 Mini attention surgery.

Allows external researchers to apply an InkMod attention-surgery overlay (.pt — either full
or compact --bias-only) WITHOUT private donor GGUFs and WITHOUT compiling libggml-base.so:

  Mode 1 — Direct Public GGUF Splice (--base-gguf + --dst-gguf):
    Streams any public Inkling-2-Mini GGUF (F16, BF16, Q8_0, NVFP4, IQ4_NL, etc.) byte-for-byte
    for all untouched tensors, writes extended F32 attn_rel_bias.weight (including 4K SWA-mid
    and (16, 1025) query-dependent LSA far-bias columns), and injects the inkling2_loop.attention.*
    metadata KVs.
      * With --bias-only: ONLY attn_rel_bias.weight and metadata KVs are modified — works on ANY
        base GGUF quantization with zero weight re-quantization.
      * Without --bias-only: matches each adapted 2D attention weight to the source GGUF tensor's
        existing standard quantization type (F32, F16, BF16, or Q8_0).

  Mode 2 — Public HF Overlay Export (--export-hf-overlay <dir>):
    Exports the adapted attention tensors using HuggingFace parameter names into
    `adapted_attention.safetensors` (or `.pt` fallback if safetensors is not installed) alongside
    `inkling_attention_config.json` for direct PyTorch / HuggingFace loading.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
GGUF_PY = SCRIPT_DIR.parent.parent / "gguf-py"
if str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

from gguf import GGUFReader, GGMLQuantizationType, GGUFValueType  # noqa: E402
from gguf.quants import quantize  # noqa: E402


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_u32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<II", int(GGUFValueType.UINT32), int(val))


def pack_kv_f32(key: str, val: float) -> bytes:
    return pack_str(key) + struct.pack("<If", int(GGUFValueType.FLOAT32), float(val))


def pack_kv_u32_arr(key: str, vals: List[int]) -> bytes:
    buf = bytearray()
    buf += pack_str(key)
    buf += struct.pack("<IIQ", int(GGUFValueType.ARRAY), int(GGUFValueType.UINT32), len(vals))
    for v in vals:
        buf += struct.pack("<I", int(v))
    return bytes(buf)


def pack_kv_f32_arr(key: str, vals: List[float]) -> bytes:
    buf = bytearray()
    buf += pack_str(key)
    buf += struct.pack("<IIQ", int(GGUFValueType.ARRAY), int(GGUFValueType.FLOAT32), len(vals))
    for v in vals:
        buf += struct.pack("<f", float(v))
    return bytes(buf)


def align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def encode_tensor_matching_type(arr_f32: np.ndarray, qtype: GGMLQuantizationType, name: str) -> bytes:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if qtype == GGMLQuantizationType.F32:
        return arr.astype("<f4", copy=False).tobytes()
    if qtype == GGMLQuantizationType.F16:
        return arr.astype("<f2", copy=False).tobytes()
    if qtype == GGMLQuantizationType.BF16:
        t_bf16 = torch.from_numpy(arr).to(torch.bfloat16).contiguous()
        return t_bf16.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
    if qtype == GGMLQuantizationType.Q8_0:
        return quantize(arr, qtype).tobytes()
    raise ValueError(
        f"Unsupported base quant type {qtype} for full weight replacement of '{name}'. "
        "Use a public F16/BF16/Q8_0 base GGUF, or pass --bias-only to leave base weights untouched."
    )


def build_public_replacements(
    overlay: Dict[str, Any],
    base_types: Dict[str, GGMLQuantizationType],
    bias_only: bool = False,
) -> Dict[str, Tuple[List[int], int, bytes]]:
    encoded: Dict[str, Tuple[List[int], int, bytes]] = {}
    for il_key, tensors in overlay["layers"].items():
        il = int(il_key)
        # HF rel_bias is [16, E]; GGUF stores transposed [E, 16] (ne0=16, ne1=E)
        rb_name = f"blk.{il}.attn_rel_bias.weight"
        rb_arr = np.ascontiguousarray(tensors["rel_bias"].detach().float().cpu().numpy().T, dtype=np.float32)
        rb_dims = [int(d) for d in reversed(rb_arr.shape)]
        encoded[rb_name] = (rb_dims, int(GGMLQuantizationType.F32), rb_arr.astype("<f4", copy=False).tobytes())
        if bias_only:
            continue

        for src_k, gguf_suffix in (
            ("wq", "attn_q.weight"),
            ("wk", "attn_k.weight"),
            ("wv", "attn_v.weight"),
            ("wo", "attn_output.weight"),
            ("w_gate", "attn_gate.weight"),
            ("w_rel", "attn_rel.weight"),
            ("w_sink", "attn_sink_proj.weight"),
        ):
            name = f"blk.{il}.{gguf_suffix}"
            arr = np.ascontiguousarray(tensors[src_k].detach().float().cpu().numpy(), dtype=np.float32)
            dims = [int(d) for d in reversed(arr.shape)]
            qt = base_types[name]
            encoded[name] = (dims, int(qt), encode_tensor_matching_type(arr, qt, name))

        f32_items = [
            (f"blk.{il}.attn_norm.weight", tensors["attn_norm"].detach().float().cpu().numpy()),
            (f"blk.{il}.attn_q_clip.weight", tensors["q_clip"].detach().float().cpu().numpy()),
            (f"blk.{il}.attn_rel_clip.weight", tensors["rel_clip"].detach().float().cpu().numpy()),
        ]
        for src_k, gguf_suffix in (
            ("k_sconv", "attn_k_conv.weight"),
            ("v_sconv", "attn_v_conv.weight"),
            ("attn_sconv", "attn_post_conv.weight"),
        ):
            c_arr = tensors[src_k].detach().float().cpu().numpy()
            if c_arr.ndim == 3:
                c_arr = c_arr[:, 0, :]
            f32_items.append((f"blk.{il}.{gguf_suffix}", c_arr))

        for name, arr_in in f32_items:
            arr = np.ascontiguousarray(arr_in, dtype=np.float32)
            dims = [int(d) for d in reversed(arr.shape)]
            qt = base_types[name]
            encoded[name] = (dims, int(qt), encode_tensor_matching_type(arr, qt, name))

    return encoded


def export_public_gguf(
    base_path: Path,
    overlay: Dict[str, Any],
    dst_path: Path,
    bias_only: bool = False,
    dry_run: bool = False,
) -> None:
    t0 = time.time()
    reader = GGUFReader(str(base_path))
    arch_field = reader.fields.get("general.architecture")
    arch = bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8") if arch_field else "inkling2_loop"
    align_field = reader.fields.get("general.alignment")
    alignment = int(align_field.parts[align_field.data[0]][0]) if align_field else 32

    base_types = {t.name: t.tensor_type for t in reader.tensors}
    repl_map = build_public_replacements(overlay, base_types, bias_only=bias_only)

    for t in reader.tensors:
        if t.name in repl_map:
            new_dims, _, _ = repl_map[t.name]
            old_dims = [int(d) for d in t.shape]
            if t.name.endswith(".attn_rel_bias.weight"):
                if len(new_dims) != len(old_dims) or new_dims[0] != old_dims[0]:
                    raise ValueError(f"rel_bias shape mismatch for {t.name}: old={old_dims} new={new_dims}")
            elif new_dims != old_dims:
                raise ValueError(f"Shape mismatch for {t.name}: old={old_dims} new={new_dims}")

    new_kvs: Dict[str, bytes] = {
        f"{arch}.attention.layer_modes": pack_kv_u32_arr(f"{arch}.attention.layer_modes", [int(x) for x in overlay["layer_modes"]]),
        f"{arch}.attention.sliding_window_mid": pack_kv_u32(f"{arch}.attention.sliding_window_mid", int(overlay["swa_mid"])),
        f"{arch}.attention.relative_extent_mid": pack_kv_u32(f"{arch}.attention.relative_extent_mid", int(overlay["relative_extent_mid"])),
        f"{arch}.attention.lsa_keep_min": pack_kv_u32(f"{arch}.attention.lsa_keep_min", int(overlay["lsa_keep_min"])),
        f"{arch}.attention.lsa_keep_frac": pack_kv_f32(f"{arch}.attention.lsa_keep_frac", float(overlay["lsa_keep_frac"])),
        f"{arch}.attention.lsa_keep_max": pack_kv_u32(f"{arch}.attention.lsa_keep_max", int(overlay["lsa_keep_max"])),
        f"{arch}.attention.lsa_block": pack_kv_u32(f"{arch}.attention.lsa_block", int(overlay["lsa_block"])),
        f"{arch}.attention.lsa_sinks": pack_kv_u32(f"{arch}.attention.lsa_sinks", int(overlay["lsa_sinks"])),
        f"{arch}.attention.lsa_far_bias": pack_kv_f32_arr(f"{arch}.attention.lsa_far_bias", [float(x) for x in overlay["lsa_far_bias"]]),
    }

    kv_blobs: List[bytes] = []
    skip_fields = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"} | set(new_kvs.keys())
    for name, field in reader.fields.items():
        if name in skip_fields:
            continue
        kv_blobs.append(b"".join(p.tobytes() for p in field.parts))
    for blob in new_kvs.values():
        kv_blobs.append(blob)

    entries = []
    cur_rel = 0
    for t in reader.tensors:
        if t.name in repl_map:
            dims, qtype, raw = repl_map[t.name]
            entries.append((t.name, dims, qtype, cur_rel, len(raw), -1, raw))
            cur_rel = align_up(cur_rel + len(raw), alignment)
        else:
            dims = [int(d) for d in t.shape]
            entries.append((t.name, dims, int(t.tensor_type), cur_rel, int(t.n_bytes), int(t.data_offset), None))
            cur_rel = align_up(cur_rel + int(t.n_bytes), alignment)

    print(
        f"[public-export] arch={arch} bias_only={bias_only} tensors={len(entries)} replaced={len(repl_map)} "
        f"total_data={cur_rel / (1024 ** 3):.2f} GiB",
        flush=True,
    )
    if dry_run:
        print("[public-export] dry-run OK", flush=True)
        return

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".gguf.tmp")
    buf_size = 16 * 1024 * 1024
    with open(base_path, "rb") as fin, open(tmp_path, "wb", buffering=buf_size) as fout:
        fout.write(b"GGUF")
        fout.write(struct.pack("<IQQ", 3, len(entries), len(kv_blobs)))
        for blob in kv_blobs:
            fout.write(blob)
        for name, dims, qtype, rel_off, _nbytes, _soff, _raw in entries:
            fout.write(pack_str(name))
            fout.write(struct.pack("<I", len(dims)))
            for d in dims:
                fout.write(struct.pack("<Q", d))
            fout.write(struct.pack("<IQ", int(qtype), rel_off))

        header_end = fout.tell()
        data_start = align_up(header_end, alignment)
        if data_start > header_end:
            fout.write(b"\x00" * (data_start - header_end))

        for name, _dims, _qtype, rel_off, nbytes, soff, raw in entries:
            expected_pos = data_start + rel_off
            cur_pos = fout.tell()
            if cur_pos < expected_pos:
                fout.write(b"\x00" * (expected_pos - cur_pos))
            elif cur_pos != expected_pos:
                raise RuntimeError(f"Offset desync at {name}: cur={cur_pos} expected={expected_pos}")
            if raw is not None:
                fout.write(raw)
            else:
                fin.seek(soff)
                rem = nbytes
                while rem > 0:
                    chunk = fin.read(min(buf_size, rem))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {name} from {base_path}")
                    fout.write(chunk)
                    rem -= len(chunk)

        final_end = align_up(fout.tell(), alignment)
        if final_end > fout.tell():
            fout.write(b"\x00" * (final_end - fout.tell()))

    tmp_path.replace(dst_path)
    print(f"[public-export] wrote {dst_path} ({dst_path.stat().st_size / (1024 ** 3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


def export_hf_overlay(overlay: Dict[str, Any], out_dir: Path, bias_only: bool = False) -> None:
    """Export adapted attention parameters with HuggingFace tensor names + JSON attention metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_map = {
        "wq": "self_attn.q_proj.weight",
        "wk": "self_attn.k_proj.weight",
        "wv": "self_attn.v_proj.weight",
        "wo": "self_attn.o_proj.weight",
        "w_gate": "self_attn.gate_proj.weight",
        "w_rel": "self_attn.rel_proj.weight",
        "w_sink": "self_attn.sink_proj.weight",
        "attn_norm": "input_layernorm.weight",
        "q_clip": "self_attn.q_clip.weight",
        "rel_clip": "self_attn.rel_clip.weight",
        "rel_bias": "self_attn.rel_bias",
        "k_sconv": "self_attn.k_conv.weight",
        "v_sconv": "self_attn.v_conv.weight",
        "attn_sconv": "self_attn.post_conv.weight",
    }
    state: Dict[str, torch.Tensor] = {}
    for il_key, tensors in overlay["layers"].items():
        il = int(il_key)
        keys = ("rel_bias",) if bias_only else tuple(k for k in hf_map if k in tensors)
        for k in keys:
            t = tensors[k].detach().cpu().contiguous()
            state[f"model.layers.{il}.{hf_map[k]}"] = t.float() if k == "rel_bias" else t

    cfg = {
        "format": "inkling2_public_attention_overlay_v1",
        "bias_only": bool(bias_only),
        "layer_modes": [int(x) for x in overlay["layer_modes"]],
        "sliding_window_mid": int(overlay["swa_mid"]),
        "relative_extent_mid": int(overlay["relative_extent_mid"]),
        "lsa_keep_min": int(overlay["lsa_keep_min"]),
        "lsa_keep_frac": float(overlay["lsa_keep_frac"]),
        "lsa_keep_max": int(overlay["lsa_keep_max"]),
        "lsa_block": int(overlay["lsa_block"]),
        "lsa_sinks": int(overlay["lsa_sinks"]),
        "lsa_far_bias": [float(x) for x in overlay["lsa_far_bias"]],
        "adapted_layers": sorted(int(k) for k in overlay["layers"].keys()),
        "tensor_count": len(state),
    }

    try:
        from safetensors.torch import save_file  # type: ignore

        weights_path = out_dir / "adapted_attention.safetensors"
        save_file(state, str(weights_path))
    except ImportError:
        weights_path = out_dir / "adapted_attention.pt"
        torch.save(state, weights_path)

    cfg_path = out_dir / "inkling_attention_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[public-export] wrote HF overlay: {weights_path} ({len(state)} tensors) + {cfg_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Public zero-binary-dependency HF-to-GGUF & HF-overlay exporter for Inkling 2 Mini."
    )
    ap.add_argument("--attn-overlay", type=Path, required=True, help="Attention overlay .pt checkpoint")
    ap.add_argument("--base-gguf", type=Path, default=None, help="Public Inkling-2-Mini base GGUF to patch")
    ap.add_argument("--dst-gguf", type=Path, default=None, help="Output patched GGUF path (required with --base-gguf)")
    ap.add_argument(
        "--export-hf-overlay",
        type=Path,
        default=None,
        help="Optional output directory for HuggingFace-named safetensors + attention config JSON",
    )
    ap.add_argument(
        "--bias-only",
        action="store_true",
        help="Export/splice ONLY attn_rel_bias + attention metadata KVs (works on any base GGUF quant)",
    )
    ap.add_argument("--layout", choices=["opt1", "opt2"], default=None, help="Optional assertion on overlay layer_modes")
    ap.add_argument("--dry-run", action="store_true", help="Validate shapes/metadata without writing output GGUF")
    args = ap.parse_args()

    if args.base_gguf is None and args.export_hf_overlay is None:
        ap.error("Specify at least one of --base-gguf (with --dst-gguf) or --export-hf-overlay")
    if args.base_gguf is not None and args.dst_gguf is None:
        ap.error("--dst-gguf is required when --base-gguf is provided")

    overlay = torch.load(args.attn_overlay, map_location="cpu", weights_only=False)
    if overlay.get("bias_only") and not args.bias_only:
        raise ValueError(f"Overlay {args.attn_overlay} is a compact bias-only checkpoint; re-run with --bias-only")
    if args.layout is not None:
        exp_modes = [1, 1, 2, 1, 3, 0] * 4 if args.layout == "opt1" else [1, 2, 3, 1, 3, 0] * 4
        got_modes = [int(x) for x in overlay["layer_modes"]]
        if got_modes != exp_modes:
            raise ValueError(f"Layout mismatch for --layout {args.layout}: got {got_modes}, expected {exp_modes}")

    if args.base_gguf is not None:
        export_public_gguf(args.base_gguf, overlay, args.dst_gguf, bias_only=args.bias_only, dry_run=args.dry_run)
    if args.export_hf_overlay is not None and not args.dry_run:
        export_hf_overlay(overlay, args.export_hf_overlay, bias_only=args.bias_only)


if __name__ == "__main__":
    main()
