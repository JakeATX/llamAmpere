#!/usr/bin/env python3
"""Stream-splice AGY-AI68 donor overlays (AI6.5NL + AI8H) + Step 320 InkMod attention surgery
into a standalone zero-env Inkling 2 Mini GGUF (NQ-AI658-H8-InkMod or AI4-Plus-InkMod).

Quantizes the 8 modified layers' (wq, wk, wv, wo, w_gate, w_rel) directly to AI8H (132)
via libggml-base.so's ggml_quantize_chunk, preserves untouched base/donor tensors raw
byte-for-byte, writes extended (16, 4096) F32 attn_rel_bias, and injects the Option 1A+1B
+ lsa_far_bias GGUF metadata keys.
"""
from __future__ import annotations

import argparse
import ctypes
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


GGML_TYPE_AI65NL = 131
GGML_TYPE_AI8H = 132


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


def quantize_ai8h(lib: ctypes.CDLL, arr_f32: np.ndarray) -> bytes:
    """Quantize contiguous 2D [M, K] float32 matrix to AI8H (132) via libggml-base.so."""
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    assert arr.ndim == 2, f"Expected 2D matrix for AI8H, got {arr.shape}"
    M, K = arr.shape
    assert (K % 128) == 0 and (M % 16) == 0, f"Unaligned AI8H shape {arr.shape}"
    row_bytes = (K // 128) * 130
    total_bytes = M * row_bytes
    out_buf = np.empty(total_bytes, dtype=np.uint8)
    got = lib.ggml_quantize_chunk(
        ctypes.c_int(GGML_TYPE_AI8H),
        arr.ctypes.data_as(ctypes.c_void_p),
        out_buf.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(0),
        ctypes.c_int64(M),
        ctypes.c_int64(K),
        ctypes.c_void_p(0),
    )
    assert got == total_bytes, f"AI8H quantize size mismatch: expected {total_bytes}, got {got}"
    return out_buf.tobytes()


def build_inkmod_replacements(
    overlay: Dict[str, Any],
    lib: Optional[ctypes.CDLL],
    base_types: Dict[str, GGMLQuantizationType],
    bias_only: bool = False,
) -> Dict[str, Tuple[List[int], int, bytes]]:
    """Build encoded tensor bytes for the adapted attention blocks.

    When bias_only=True, only attn_rel_bias.weight is emitted so untouched donor/base
    weight tensors pass through byte-for-byte without re-encoding.
    """
    encoded: Dict[str, Tuple[List[int], int, bytes]] = {}
    layers_dict = overlay["layers"]
    for il_key, tensors in layers_dict.items():
        il = int(il_key)
        if bias_only:
            arr = np.ascontiguousarray(tensors["rel_bias"].detach().float().cpu().numpy().T, dtype=np.float32)
            gguf_dims = [int(d) for d in reversed(arr.shape)]
            encoded[f"blk.{il}.attn_rel_bias.weight"] = (
                gguf_dims,
                int(GGMLQuantizationType.F32),
                arr.astype("<f4", copy=False).tobytes(),
            )
            continue

        assert lib is not None, "libggml-base.so is required when bias_only=False"
        # 2D attention projections -> AI8H (132)
        for src_k, gguf_suffix in (
            ("wq", "attn_q.weight"),
            ("wk", "attn_k.weight"),
            ("wv", "attn_v.weight"),
            ("wo", "attn_output.weight"),
            ("w_gate", "attn_gate.weight"),
            ("w_rel", "attn_rel.weight"),
        ):
            name = f"blk.{il}.{gguf_suffix}"
            arr = np.ascontiguousarray(tensors[src_k].detach().float().cpu().numpy(), dtype=np.float32)
            gguf_dims = [int(d) for d in reversed(arr.shape)]
            raw = quantize_ai8h(lib, arr)
            encoded[name] = (gguf_dims, GGML_TYPE_AI8H, raw)

        # attn_sink_proj.weight has M=24 (not divisible by 16); match source quant type (Q8_0 or F32/F16)
        sink_name = f"blk.{il}.attn_sink_proj.weight"
        sink_arr = np.ascontiguousarray(tensors["w_sink"].detach().float().cpu().numpy(), dtype=np.float32)
        sink_dims = [int(d) for d in reversed(sink_arr.shape)]
        src_qt = base_types[sink_name]
        if src_qt == GGMLQuantizationType.Q8_0:
            sink_raw = quantize(sink_arr, src_qt).tobytes()
        elif src_qt == GGMLQuantizationType.F32:
            sink_raw = sink_arr.astype("<f4", copy=False).tobytes()
        elif src_qt == GGMLQuantizationType.F16:
            sink_raw = sink_arr.astype("<f2", copy=False).tobytes()
        else:
            raise ValueError(f"Unsupported base type for {sink_name}: {src_qt}")
        encoded[sink_name] = (sink_dims, int(src_qt), sink_raw)

        # F32 tensors (norms, clips, convs, extended (16, 4096) rel_bias)
        f32_map = [
            (f"blk.{il}.attn_norm.weight", tensors["attn_norm"].detach().float().cpu().numpy()),
            (f"blk.{il}.attn_q_clip.weight", tensors["q_clip"].detach().float().cpu().numpy()),
            (f"blk.{il}.attn_rel_clip.weight", tensors["rel_clip"].detach().float().cpu().numpy()),
            # HF rel_bias is [16, E]; GGUF stores transposed [E, 16] (ne0=16, ne1=E)
            (f"blk.{il}.attn_rel_bias.weight", tensors["rel_bias"].detach().float().cpu().numpy().T),
        ]
        for src_k, gguf_suffix in (
            ("k_sconv", "attn_k_conv.weight"),
            ("v_sconv", "attn_v_conv.weight"),
            ("attn_sconv", "attn_post_conv.weight"),
        ):
            c_arr = tensors[src_k].detach().float().cpu().numpy()
            if c_arr.ndim == 3:
                c_arr = c_arr[:, 0, :]
            f32_map.append((f"blk.{il}.{gguf_suffix}", c_arr))

        for name, arr_in in f32_map:
            arr = np.ascontiguousarray(arr_in, dtype=np.float32)
            gguf_dims = [int(d) for d in reversed(arr.shape)]
            encoded[name] = (gguf_dims, int(GGMLQuantizationType.F32), arr.astype("<f4", copy=False).tobytes())

    return encoded


def read_donor_overlay(path: Path) -> List[Tuple[str, List[int], int, int, int]]:
    """Read tensor headers directly from a GGUF v3 donor overlay (supports custom types 131/132)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version != 3 or n_kv != 0:
            raise ValueError(f"Expected GGUF v3 overlay with 0 KVs in {path}, got v={version} kv={n_kv}")
        raw_entries: List[Tuple[str, List[int], int, int]] = []
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8")
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
            qtype, rel_off = struct.unpack("<IQ", f.read(12))
            raw_entries.append((name, dims, qtype, rel_off))
        data_start = align_up(f.tell(), 32)
        f.seek(0, 2)
        file_size = f.tell()

    out: List[Tuple[str, List[int], int, int, int]] = []
    for idx, (name, dims, qtype, rel_off) in enumerate(raw_entries):
        if qtype == GGML_TYPE_AI65NL:
            K = dims[0]
            rows = 1
            for d in dims[1:]:
                rows *= d
            nbytes = rows * (K // 128) * 106
        elif qtype == GGML_TYPE_AI8H:
            K = dims[0]
            rows = 1
            for d in dims[1:]:
                rows *= d
            nbytes = rows * (K // 128) * 130
        else:
            next_off = raw_entries[idx + 1][3] if (idx + 1) < len(raw_entries) else (file_size - data_start)
            nbytes = next_off - rel_off
        abs_off = data_start + rel_off
        if abs_off + nbytes > file_size:
            raise ValueError(f"Donor tensor {name} exceeds EOF in {path}")
        out.append((name, dims, qtype, abs_off, nbytes))
    return out


def splice_combined(
    base_path: Path,
    donor_paths: List[Path],
    attn_overlay_path: Optional[Path],
    libggml_base: Optional[Path],
    dst_path: Path,
    dry_run: bool = False,
    bias_only: bool = False,
    expected_layout: Optional[str] = None,
) -> None:
    t0 = time.time()
    lib: Optional[ctypes.CDLL] = None
    if attn_overlay_path is not None and not bias_only:
        if libggml_base is None or not libggml_base.is_file():
            raise FileNotFoundError(
                f"--libggml-base is required for full AI8H weight re-encoding (got {libggml_base!r}); "
                "use --bias-only or export_public_gguf_overlay.py to splice without libggml-base.so"
            )
        lib = ctypes.CDLL(str(libggml_base))
        lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t

    base_reader = GGUFReader(str(base_path))
    arch_field = base_reader.fields.get("general.architecture")
    arch = bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8") if arch_field else "inkling2_loop"
    align_field = base_reader.fields.get("general.alignment")
    alignment = int(align_field.parts[align_field.data[0]][0]) if align_field else 32

    base_types = {t.name: t.tensor_type for t in base_reader.tensors}

    # Index donor GGUF overlays (later donors override earlier ones if overlapping)
    donor_map: Dict[str, Tuple[Path, List[int], int, int, int]] = {}
    for dp in donor_paths:
        for tname, dims, qtype, abs_off, nbytes in read_donor_overlay(dp):
            if tname in base_types:
                donor_map[tname] = (dp, dims, qtype, abs_off, nbytes)

    # Build adapted attention replacements (highest precedence for modified layers; optional for donor-only splice)
    overlay: Optional[Dict[str, Any]] = None
    inkmod_map: Dict[str, Tuple[List[int], int, bytes]] = {}
    if attn_overlay_path is not None:
        overlay = torch.load(attn_overlay_path, map_location="cpu", weights_only=False)
        if overlay.get("bias_only") and not bias_only:
            raise ValueError(f"Overlay {attn_overlay_path} is a compact bias-only checkpoint; re-run with --bias-only")
        if expected_layout is not None:
            exp_modes = (
                [1, 1, 2, 1, 3, 0] * 4 if expected_layout == "opt1"
                else [1, 2, 3, 1, 3, 0] * 4
            )
            got_modes = [int(x) for x in overlay["layer_modes"]]
            if got_modes != exp_modes:
                raise ValueError(f"Layout mismatch for --layout {expected_layout}: got {got_modes}, expected {exp_modes}")
        inkmod_map = build_inkmod_replacements(overlay, lib, base_types, bias_only=bias_only)

    # Verify all InkMod tensors exist in base GGUF and match shapes (except rel_bias ne1)
    for t in base_reader.tensors:
        if t.name in inkmod_map:
            new_dims, _, _ = inkmod_map[t.name]
            old_dims = [int(d) for d in t.shape]
            if t.name.endswith(".attn_rel_bias.weight"):
                if len(new_dims) != len(old_dims) or new_dims[0] != old_dims[0]:
                    raise ValueError(f"rel_bias shape mismatch for {t.name}: old={old_dims} new={new_dims}")
            elif new_dims != old_dims:
                raise ValueError(f"Shape mismatch for {t.name}: old={old_dims} new={new_dims}")
        elif t.name in donor_map:
            _, d_dims, _, _, _ = donor_map[t.name]
            old_dims = [int(d) for d in t.shape]
            if d_dims != old_dims:
                raise ValueError(f"Donor shape mismatch for {t.name}: old={old_dims} donor={d_dims}")

    # Inject Option 1A+1B + lsa_far_bias GGUF metadata keys (when an attention overlay is supplied)
    new_kvs: Dict[str, bytes] = {}
    if overlay is not None:
        new_kvs = {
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
    for name, field in base_reader.fields.items():
        if name in skip_fields:
            continue
        kv_blobs.append(b"".join(p.tobytes() for p in field.parts))
    for blob in new_kvs.values():
        kv_blobs.append(blob)

    # Plan final tensor table
    # Entry: (name, dims, qtype, rel_off, nbytes, src_file_or_None, src_off, raw_or_None)
    entries = []
    cur_rel = 0
    n_ink = 0
    n_don = 0
    n_base = 0
    for t in base_reader.tensors:
        if t.name in inkmod_map:
            dims, qtype, raw = inkmod_map[t.name]
            entries.append((t.name, dims, qtype, cur_rel, len(raw), None, -1, raw))
            cur_rel = align_up(cur_rel + len(raw), alignment)
            n_ink += 1
        elif t.name in donor_map:
            dp, dims, qtype, doff, nbytes = donor_map[t.name]
            entries.append((t.name, dims, qtype, cur_rel, nbytes, dp, doff, None))
            cur_rel = align_up(cur_rel + nbytes, alignment)
            n_don += 1
        else:
            dims = [int(d) for d in t.shape]
            qtype = int(t.tensor_type)
            nbytes = int(t.n_bytes)
            entries.append((t.name, dims, qtype, cur_rel, nbytes, base_path, int(t.data_offset), None))
            cur_rel = align_up(cur_rel + nbytes, alignment)
            n_base += 1

    print(
        f"[combined-splice] arch={arch} tensors={len(entries)} (inkmod={n_ink}, ai68_donor={n_don}, base={n_base}) "
        f"total_data={cur_rel/(1024**3):.2f} GiB ({cur_rel/1e9:.2f} GB)",
        flush=True,
    )
    if dry_run:
        print("[combined-splice] dry-run OK", flush=True)
        return

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".gguf.tmp")
    buf_size = 16 * 1024 * 1024
    open_files: Dict[Path, Any] = {}
    try:
        with open(tmp_path, "wb", buffering=buf_size) as fout:
            fout.write(b"GGUF")
            fout.write(struct.pack("<IQQ", 3, len(entries), len(kv_blobs)))
            for blob in kv_blobs:
                fout.write(blob)
            for name, dims, qtype, rel_off, _nbytes, _sf, _soff, _raw in entries:
                fout.write(pack_str(name))
                fout.write(struct.pack("<I", len(dims)))
                for d in dims:
                    fout.write(struct.pack("<Q", d))
                fout.write(struct.pack("<IQ", int(qtype), rel_off))

            header_end = fout.tell()
            data_start = align_up(header_end, alignment)
            if data_start > header_end:
                fout.write(b"\x00" * (data_start - header_end))

            for name, _dims, _qtype, rel_off, nbytes, sf_path, soff, raw in entries:
                expected_pos = data_start + rel_off
                cur_pos = fout.tell()
                if cur_pos < expected_pos:
                    fout.write(b"\x00" * (expected_pos - cur_pos))
                elif cur_pos != expected_pos:
                    raise RuntimeError(f"Offset desync at {name}: cur={cur_pos} expected={expected_pos}")
                if raw is not None:
                    fout.write(raw)
                else:
                    assert sf_path is not None
                    if sf_path not in open_files:
                        open_files[sf_path] = open(sf_path, "rb")
                    fin = open_files[sf_path]
                    fin.seek(soff)
                    rem = nbytes
                    while rem > 0:
                        chunk = fin.read(min(buf_size, rem))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {name} from {sf_path}")
                        fout.write(chunk)
                        rem -= len(chunk)

            final_end = align_up(fout.tell(), alignment)
            if final_end > fout.tell():
                fout.write(b"\x00" * (final_end - fout.tell()))
    finally:
        for fh in open_files.values():
            fh.close()

    tmp_path.replace(dst_path)
    sz_gb = dst_path.stat().st_size / 1e9
    sz_gib = dst_path.stat().st_size / (1024**3)
    print(f"[combined-splice] wrote {dst_path} ({sz_gb:.2f} GB / {sz_gib:.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    default_lib = SCRIPT_DIR.parent.parent / "build" / "bin" / "libggml-base.so.1"
    ap = argparse.ArgumentParser(
        description="Stream-splice AI6.5NL/AI8H donor overlays and/or InkMod attention overlays into an Inkling 2 Mini GGUF."
    )
    ap.add_argument("--base-gguf", required=True, help="Source Inkling 2 Mini GGUF")
    ap.add_argument("--donor-overlays", default="", help="Comma-separated GGUF donor overlays (optional)")
    ap.add_argument("--attn-overlay", default="", help="Adapted attention overlay .pt (optional for donor-only splice)")
    ap.add_argument(
        "--libggml-base",
        default=str(default_lib) if default_lib.is_file() else "",
        help="Path to libggml-base.so.1 (required only for full AI8H weight re-encoding when --bias-only is not set)",
    )
    ap.add_argument("--dst-gguf", required=True, help="Destination GGUF path")
    ap.add_argument(
        "--bias-only",
        action="store_true",
        help="Only write attn_rel_bias + metadata KVs; keep donor/base weights untouched byte-for-byte (no libggml-base.so needed)",
    )
    ap.add_argument("--layout", choices=["opt1", "opt2"], default=None, help="Optional layout assertion on overlay layer_modes")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    donors = [Path(p.strip()) for p in args.donor_overlays.split(",") if p.strip()]
    attn_ov = Path(args.attn_overlay) if args.attn_overlay else None
    lib_path = Path(args.libggml_base) if args.libggml_base else None
    splice_combined(
        Path(args.base_gguf),
        donors,
        attn_ov,
        lib_path,
        Path(args.dst_gguf),
        dry_run=args.dry_run,
        bias_only=args.bias_only,
        expected_layout=args.layout,
    )


if __name__ == "__main__":
    main()
