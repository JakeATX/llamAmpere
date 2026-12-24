#!/usr/bin/env python3
"""Offline pure-Python converter for DFlash2DraftModel BF16 safetensors -> GGUF.

Zero external dependencies required (uses Python stdlib only; automatically uses
numpy for faster quantization when available).

Packs a DFlash2DraftModel directory (config.json + model.safetensors or sharded
model.safetensors.index.json) into a standalone GGUF v3 file compatible with
llama.cpp's LLM_ARCH_DFLASH loader (src/models/dflash.cpp):
  - 1D norms & 3D dynamic conv base kernels (*_conv_base) -> F32 (so fused
    CUDA ggml_cuda_dflash2_conv engages cleanly)
  - Selector codebooks (selector_predecessor.weight, selector_successor.weight)
    -> BF16 by default (configurable via --selector-type bf16|q8_0|f32)
  - Target feature fusion (fc.weight) & dynamic conv projections ({attn,ffn}_conv_proj)
    -> BF16 by default (protects sensitive conv/feature scales; configurable via --fc-type / --conv-proj-type)
  - 2D backbone linear weights (attn_{q,k,v,output}, ffn_{gate,up,down},
    selector_hidden) -> --outtype (q4_0|q8_0|bf16)
  - Emits exact dflash.* metadata including dflash.attention.sliding_window_pattern,
    dflash.attention.rope_pattern (from no_rope_layers), dflash.target_layers (+1
    shifted for 1-based layer_inp extraction), tokenizer.ggml.model="none",
    dflash.vocab_size, and tokenizer.ggml.mask_token_id.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types (ggml/include/ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# LLAMA file types (include/llama.h)
LLAMA_FTYPE_MOSTLY_Q4_0 = 2
LLAMA_FTYPE_MOSTLY_Q8_0 = 7
LLAMA_FTYPE_MOSTLY_BF16 = 32

OUTTYPE_TO_GGML = {
    "q4_0": (GGML_TYPE_Q4_0, LLAMA_FTYPE_MOSTLY_Q4_0),
    "q8_0": (GGML_TYPE_Q8_0, LLAMA_FTYPE_MOSTLY_Q8_0),
    "bf16": (GGML_TYPE_BF16, LLAMA_FTYPE_MOSTLY_BF16),
}

SELECTOR_TO_GGML = {
    "bf16": GGML_TYPE_BF16,
    "q8_0": GGML_TYPE_Q8_0,
    "f32": GGML_TYPE_F32,
}


def align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def ggml_row_nbytes(ggml_type: int, n_cols: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return n_cols * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return n_cols * 2
    if ggml_type == GGML_TYPE_Q4_0:
        if n_cols % 32 != 0:
            raise ValueError(f"Q4_0 row width {n_cols} is not a multiple of 32")
        return (n_cols // 32) * 18
    if ggml_type == GGML_TYPE_Q8_0:
        if n_cols % 32 != 0:
            raise ValueError(f"Q8_0 row width {n_cols} is not a multiple of 32")
        return (n_cols // 32) * 34
    raise ValueError(f"Unsupported ggml_type: {ggml_type}")


def ggml_tensor_nbytes(ggml_type: int, ne: list[int]) -> int:
    n_rows = 1
    for d in ne[1:]:
        n_rows *= d
    return n_rows * ggml_row_nbytes(ggml_type, ne[0])


def f32_to_fp16_bytes(val: float) -> bytes:
    # Clamp to finite FP16 range matching GGML_FP32_TO_FP16
    if math.isnan(val):
        return b"\x00\x7e"
    if val > 65504.0:
        val = 65504.0
    elif val < -65504.0:
        val = -65504.0
    return struct.pack("<e", val)


def decode_to_f32_bytes(raw: bytes, src_dtype: str) -> bytes:
    if src_dtype == "F32":
        return raw
    if src_dtype == "BF16":
        if np is not None:
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32).tobytes()
        u16 = array.array("H")
        u16.frombytes(raw)
        if sys.byteorder != "little":
            u16.byteswap()
        u32 = array.array("I", (v << 16 for v in u16))
        if sys.byteorder != "little":
            u32.byteswap()
        return u32.tobytes()
    if src_dtype == "F16":
        if np is not None:
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).tobytes()
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        return struct.pack(f"<{n}f", *vals)
    raise ValueError(f"Unsupported safetensors dtype: {src_dtype}")


def encode_bf16_bytes(raw: bytes, src_dtype: str) -> bytes:
    if src_dtype == "BF16":
        return raw
    f32 = decode_to_f32_bytes(raw, src_dtype)
    if np is not None:
        u32 = np.frombuffer(f32, dtype=np.uint32)
        # round-to-nearest-even from F32 to BF16
        lsb = (u32 >> 16) & 1
        rounded = (u32 + 0x7FFF + lsb) >> 16
        return rounded.astype(np.uint16).tobytes()
    u32 = array.array("I")
    u32.frombytes(f32)
    if sys.byteorder != "little":
        u32.byteswap()
    out = array.array("H", (((v + 0x7FFF + ((v >> 16) & 1)) >> 16) & 0xFFFF for v in u32))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def quantize_q8_0_rows(raw: bytes, src_dtype: str, n_cols: int) -> bytes:
    if n_cols % 32 != 0:
        raise ValueError(f"Q8_0 requires n_cols multiple of 32, got {n_cols}")
    f32_bytes = decode_to_f32_bytes(raw, src_dtype)
    if np is not None:
        x = np.frombuffer(f32_bytes, dtype=np.float32).reshape(-1, 32)
        amax = np.max(np.abs(x), axis=1, keepdims=True)
        d = (amax / 127.0).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            id_ = np.where(d != 0.0, 1.0 / d, 0.0).astype(np.float32)
        # Match ggml quantize_row_q8_0_ref: roundf(x * id), tie-away-from-zero in f64 to avoid f32 +0.5 drift
        scaled = (x * id_).astype(np.float64)
        qs = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
        qs = np.clip(qs, -127, 127).astype(np.int8)
        d16 = np.clip(d[:, 0], -65504.0, 65504.0).astype(np.float16).view(np.uint8).reshape(-1, 2)
        out = np.empty((x.shape[0], 34), dtype=np.uint8)
        out[:, :2] = d16
        out[:, 2:] = qs.view(np.uint8)
        return out.tobytes()

    vals = array.array("f")
    vals.frombytes(f32_bytes)
    if sys.byteorder != "little":
        vals.byteswap()
    nb = len(vals) // 32
    out = bytearray(nb * 34)
    pack_half = struct.Struct("<e").pack_into
    for b in range(nb):
        base = b * 32
        amax = 0.0
        for j in range(32):
            av = abs(vals[base + j])
            if av > amax:
                amax = av
        d = amax / 127.0
        id_ = (1.0 / d) if d != 0.0 else 0.0
        dst = b * 34
        pack_half(out, dst, min(max(d, -65504.0), 65504.0))
        for j in range(32):
            v = vals[base + j] * id_
            q = int(math.floor(v + 0.5)) if v >= 0.0 else int(math.ceil(v - 0.5))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            out[dst + 2 + j] = q & 0xFF
    return bytes(out)


def quantize_q4_0_rows(raw: bytes, src_dtype: str, n_cols: int) -> bytes:
    if n_cols % 32 != 0:
        raise ValueError(f"Q4_0 requires n_cols multiple of 32, got {n_cols}")
    f32_bytes = decode_to_f32_bytes(raw, src_dtype)
    if np is not None:
        x = np.frombuffer(f32_bytes, dtype=np.float32).reshape(-1, 32)
        idx = np.argmax(np.abs(x), axis=1)
        signed_max = x[np.arange(x.shape[0]), idx]
        d = (signed_max / -8.0).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            id_ = np.where(d != 0.0, 1.0 / d, 0.0).astype(np.float32)[:, None]
        # Match ggml quantize_row_q4_0_ref: uint8(min(15, int8(x * id + 8.5f)))
        q_all = np.clip(np.trunc((x * id_).astype(np.float64) + 8.5), 0, 15).astype(np.uint8)
        lo = q_all[:, :16]
        hi = q_all[:, 16:]
        packed = lo | (hi << 4)
        d16 = np.clip(d, -65504.0, 65504.0).astype(np.float16).view(np.uint8).reshape(-1, 2)
        out = np.empty((x.shape[0], 18), dtype=np.uint8)
        out[:, :2] = d16
        out[:, 2:] = packed
        return out.tobytes()

    vals = array.array("f")
    vals.frombytes(f32_bytes)
    if sys.byteorder != "little":
        vals.byteswap()
    nb = len(vals) // 32
    out = bytearray(nb * 18)
    pack_half = struct.Struct("<e").pack_into
    for b in range(nb):
        base = b * 32
        amax = 0.0
        smax = 0.0
        for j in range(32):
            v = vals[base + j]
            av = abs(v)
            if av > amax:
                amax = av
                smax = v
        d = smax / -8.0
        id_ = (1.0 / d) if d != 0.0 else 0.0
        dst = b * 18
        pack_half(out, dst, min(max(d, -65504.0), 65504.0))
        for j in range(16):
            x0 = vals[base + j] * id_
            x1 = vals[base + 16 + j] * id_
            xi0 = int(x0 + 8.5)
            xi1 = int(x1 + 8.5)
            if xi0 < 0:
                xi0 = 0
            elif xi0 > 15:
                xi0 = 15
            if xi1 < 0:
                xi1 = 0
            elif xi1 > 15:
                xi1 = 15
            out[dst + 2 + j] = xi0 | (xi1 << 4)
    return bytes(out)


def convert_tensor_chunk(raw: bytes, src_dtype: str, dst_ggml_type: int, n_cols: int) -> bytes:
    if dst_ggml_type == GGML_TYPE_F32:
        return decode_to_f32_bytes(raw, src_dtype)
    if dst_ggml_type == GGML_TYPE_BF16:
        return encode_bf16_bytes(raw, src_dtype)
    if dst_ggml_type == GGML_TYPE_Q8_0:
        return quantize_q8_0_rows(raw, src_dtype, n_cols)
    if dst_ggml_type == GGML_TYPE_Q4_0:
        return quantize_q4_0_rows(raw, src_dtype, n_cols)
    raise ValueError(f"Unsupported destination type: {dst_ggml_type}")


class SafetensorsIndex:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.entries: dict[str, tuple[Path, int, str, list[int], int, int]] = {}
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            with open(index_path, "r", encoding="utf-8") as f:
                shard_files = sorted(set(json.load(f)["weight_map"].values()))
            paths = [model_dir / s for s in shard_files]
        else:
            single = model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No model.safetensors or index found in {model_dir}")
            paths = [single]

        for p in paths:
            with open(p, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
                data_start = 8 + hdr_len
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                beg, end = meta["data_offsets"]
                self.entries[name] = (p, data_start, meta["dtype"], list(meta["shape"]), int(beg), int(end))

    def has(self, name: str) -> bool:
        return name in self.entries

    def find_first(self, candidates: list[str]) -> str:
        for c in candidates:
            if c in self.entries:
                return c
        raise KeyError(f"None of expected safetensors keys found: {candidates}")


def pack_gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_gguf_kv(key: str, vtype: int, value: Any) -> bytes:
    out = bytearray(pack_gguf_string(key))
    out += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        out += struct.pack("<I", int(value))
    elif vtype == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", float(value))
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<?", bool(value))
    elif vtype == GGUF_TYPE_STRING:
        out += pack_gguf_string(str(value))
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, elems = value
        out += struct.pack("<IQ", elem_type, len(elems))
        if elem_type == GGUF_TYPE_UINT32:
            for x in elems:
                out += struct.pack("<I", int(x))
        elif elem_type == GGUF_TYPE_BOOL:
            for x in elems:
                out += struct.pack("<?", bool(x))
        else:
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF KV type: {vtype}")
    return bytes(out)


def build_rope_pattern(no_rope_layers: Any, n_layer: int) -> list[bool] | None:
    if no_rope_layers is None:
        return None
    if not isinstance(no_rope_layers, list):
        raise ValueError(f"no_rope_layers must be a list, got {type(no_rope_layers).__name__}")
    if len(no_rope_layers) == n_layer and all(x in (0, 1, False, True) for x in no_rope_layers):
        return [bool(x) for x in no_rope_layers]
    pattern = [True] * n_layer
    for idx in no_rope_layers:
        idx_i = int(idx)
        if not 0 <= idx_i < n_layer:
            raise ValueError(f"no_rope_layers index {idx_i} out of range [0, {n_layer})")
        pattern[idx_i] = False
    return pattern


def build_metadata_kvs(config: dict[str, Any], model_name: str, file_type: int) -> list[tuple[str, int, Any]]:
    archs = config.get("architectures", [])
    if archs != ["DFlash2DraftModel"]:
        raise ValueError(f"Expected architectures=['DFlash2DraftModel'], got {archs!r}")
    if config.get("model_type") != "qwen3":
        raise ValueError(f"Expected model_type='qwen3', got {config.get('model_type')!r}")
    if not config.get("rope_is_neox_style", True):
        raise ValueError("DFlash2 converter requires NeoX-style RoPE (rope_is_neox_style=True)")

    cfg = config["dflash_config"]
    if config.get("final_logit_softcapping") is not None or cfg.get("final_logit_softcapping") is not None:
        raise ValueError("final_logit_softcapping is not supported by this DFlash2 runtime path")

    n_layer = int(config["num_hidden_layers"])
    n_embd = int(config["hidden_size"])
    n_ff = int(config["intermediate_size"])
    n_head = int(config["num_attention_heads"])
    n_head_kv = int(config["num_key_value_heads"])
    head_dim = int(config.get("head_dim", n_embd // n_head))
    if n_layer <= 0 or n_embd <= 0 or n_head <= 0 or n_head_kv <= 0 or head_dim <= 0 or n_head % n_head_kv != 0:
        raise ValueError("Invalid DFlash2 attention/layer geometry")
    n_ctx = int(config["max_position_embeddings"])
    vocab_size = int(config["vocab_size"])
    rms_eps = float(config["rms_norm_eps"])
    rope_cfg = config.get("rope_parameters") or config
    rope_theta = float(rope_cfg["rope_theta"])

    block_size = int(cfg["block_size"])
    mask_token_id = int(cfg["mask_token_id"])
    conv_k = int(cfg["conv_kernel_size"])
    conv_g = int(cfg["conv_group_size"])
    sel_rank = int(cfg["selector_rank"])
    sel_topk = int(cfg["selector_top_k"])
    raw_targets = [int(i) for i in cfg["target_layer_ids"]]
    if vocab_size <= 0 or not (0 <= mask_token_id < vocab_size):
        raise ValueError(f"Invalid DFlash2 mask_token_id={mask_token_id} for vocab_size={vocab_size}")
    if not (3 <= block_size <= 64):
        raise ValueError(f"Invalid DFlash2 block_size={block_size} (expected 3..64)")
    if not (1 <= len(raw_targets) <= 8):
        raise ValueError(f"Invalid DFlash2 target_layer_ids count {len(raw_targets)} (expected 1..8)")
    if conv_k <= 0 or conv_g <= 0 or n_embd % conv_g != 0:
        raise ValueError(f"Invalid DFlash2 conv_kernel_size={conv_k} / conv_group_size={conv_g} for hidden_size={n_embd}")
    if sel_rank <= 0 or sel_topk <= 0 or n_embd < sel_topk * (sel_topk + 1):
        raise ValueError(f"Invalid DFlash2 selector_rank={sel_rank} / selector_top_k={sel_topk} for hidden_size={n_embd}")
    n_tgt_layers = config.get("num_target_layers", cfg.get("num_target_layers"))
    for tid in raw_targets:
        if tid < 0 or (n_tgt_layers is not None and tid >= int(n_tgt_layers)):
            raise ValueError(f"target_layer_id {tid} out of range for num_target_layers={n_tgt_layers}")
    extract_layers = [tid + 1 for tid in raw_targets]

    causal = config.get("is_causal")
    if causal is None:
        causal = cfg.get("causal", False)

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("general.type", GGUF_TYPE_STRING, "model"),
        ("general.name", GGUF_TYPE_STRING, model_name),
        ("general.file_type", GGUF_TYPE_UINT32, file_type),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2),
        ("dflash.block_count", GGUF_TYPE_UINT32, n_layer),
        ("dflash.context_length", GGUF_TYPE_UINT32, n_ctx),
        ("dflash.embedding_length", GGUF_TYPE_UINT32, n_embd),
        ("dflash.feed_forward_length", GGUF_TYPE_UINT32, n_ff),
        ("dflash.attention.head_count", GGUF_TYPE_UINT32, n_head),
        ("dflash.attention.head_count_kv", GGUF_TYPE_UINT32, n_head_kv),
        ("dflash.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.rope.freq_base", GGUF_TYPE_FLOAT32, rope_theta),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "none"),
        ("dflash.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        ("tokenizer.ggml.mask_token_id", GGUF_TYPE_UINT32, mask_token_id),
        ("dflash.block_size", GGUF_TYPE_UINT32, block_size),
        ("dflash.target_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, extract_layers)),
        ("dflash.attention.causal", GGUF_TYPE_BOOL, bool(causal)),
        ("dflash.conv_kernel_size", GGUF_TYPE_UINT32, conv_k),
        ("dflash.conv_group_size", GGUF_TYPE_UINT32, conv_g),
        ("dflash.selector_rank", GGUF_TYPE_UINT32, sel_rank),
        ("dflash.selector_top_k", GGUF_TYPE_UINT32, sel_topk),
    ]

    tap_mode = cfg.get("tap_mode", config.get("tap_mode"))
    if isinstance(tap_mode, str) and tap_mode:
        kvs.append(("dflash.tap_mode", GGUF_TYPE_STRING, tap_mode))

    for src_k, dst_k in (
        ("output_multiplier", "dflash.logit_scale"),
        ("input_embedding_scale", "dflash.embedding_scale"),
    ):
        val = cfg.get(src_k, config.get(src_k))
        if val is not None:
            kvs.append((dst_k, GGUF_TYPE_FLOAT32, float(val)))

    use_swa = bool(config.get("use_sliding_window", False) or cfg.get("use_swa", False))
    swa_window = cfg.get("swa_window_size") or config.get("sliding_window") or 0
    if use_swa and int(swa_window) > 0:
        layer_types = config.get("layer_types")
        if layer_types is None or len(layer_types) != n_layer:
            raise ValueError(f"DFlash2 SWA requires layer_types of length {n_layer}, got {layer_types!r}")
        swa_pattern: list[bool] = []
        for lt in layer_types:
            if lt not in ("sliding_attention", "full_attention"):
                raise ValueError(f"Unsupported layer_type: {lt!r}")
            swa_pattern.append(lt == "sliding_attention")
        kvs.append(("dflash.attention.sliding_window", GGUF_TYPE_UINT32, int(swa_window)))
        kvs.append(("dflash.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, swa_pattern)))

    no_rope = config.get("no_rope_layers", cfg.get("no_rope_layers"))
    rope_pattern = build_rope_pattern(no_rope, n_layer)
    if rope_pattern is not None:
        kvs.append(("dflash.attention.rope_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, rope_pattern)))

    return kvs


def build_tensor_plan(
    config: dict[str, Any],
    index: SafetensorsIndex,
    backbone_type: int,
    selector_type: int,
    fc_type: int,
    conv_proj_type: int,
) -> list[tuple[str, str, int, list[int]]]:
    """Return list of (gguf_name, safetensors_name, ggml_type, ggml_ne)."""
    prefix = "model." if index.has("model.hidden_norm.weight") else ""
    n_layer = int(config["num_hidden_layers"])
    n_embd = int(config["hidden_size"])
    n_ff = int(config["intermediate_size"])
    n_head = int(config["num_attention_heads"])
    n_head_kv = int(config["num_key_value_heads"])
    head_dim = int(config.get("head_dim", n_embd // n_head))
    vocab_size = int(config["vocab_size"])
    cfg = config["dflash_config"]
    n_taps = len(cfg["target_layer_ids"])
    conv_k = int(cfg["conv_kernel_size"])
    conv_g = int(cfg["conv_group_size"])
    sel_rank = int(cfg["selector_rank"])
    conv_proj_out = 2 * conv_k * (n_embd // conv_g)

    plan: list[tuple[str, str, int, list[int]]] = []

    def add(gguf_name: str, src_candidates: list[str], dst_type: int, expected_pt_shape: list[int]) -> None:
        src_name = index.find_first([prefix + c for c in src_candidates])
        _, _, _, pt_shape, _, _ = index.entries[src_name]
        if pt_shape != expected_pt_shape:
            raise ValueError(f"Tensor {src_name}: expected shape {expected_pt_shape}, got {pt_shape}")
        ggml_ne = list(reversed(pt_shape))
        plan.append((gguf_name, src_name, dst_type, ggml_ne))

    add("fc.weight", ["fc.weight"], fc_type, [n_embd, n_taps * n_embd])
    add("enc.output_norm.weight", ["hidden_norm.weight"], GGML_TYPE_F32, [n_embd])
    add("output_norm.weight", ["norm.weight"], GGML_TYPE_F32, [n_embd])
    add("selector_hidden.weight", ["candidate_selector.hidden_projection.weight"], backbone_type, [sel_rank, n_embd])
    add(
        "selector_predecessor.weight",
        ["candidate_selector.predecessor_codebook", "candidate_selector.predecessor_codebook.weight"],
        selector_type,
        [vocab_size, sel_rank],
    )
    add(
        "selector_successor.weight",
        ["candidate_selector.successor_codebook", "candidate_selector.successor_codebook.weight"],
        selector_type,
        [vocab_size, sel_rank],
    )

    for i in range(n_layer):
        lp = f"layers.{i}."
        add(f"blk.{i}.attn_norm.weight", [lp + "input_layernorm.weight"], GGML_TYPE_F32, [n_embd])
        add(f"blk.{i}.ffn_norm.weight", [lp + "post_attention_layernorm.weight"], GGML_TYPE_F32, [n_embd])
        add(f"blk.{i}.attn_q_norm.weight", [lp + "self_attn.q_norm.weight"], GGML_TYPE_F32, [head_dim])
        add(f"blk.{i}.attn_k_norm.weight", [lp + "self_attn.k_norm.weight"], GGML_TYPE_F32, [head_dim])
        add(f"blk.{i}.attn_q.weight", [lp + "self_attn.q_proj.weight"], backbone_type, [n_head * head_dim, n_embd])
        add(f"blk.{i}.attn_k.weight", [lp + "self_attn.k_proj.weight"], backbone_type, [n_head_kv * head_dim, n_embd])
        add(f"blk.{i}.attn_v.weight", [lp + "self_attn.v_proj.weight"], backbone_type, [n_head_kv * head_dim, n_embd])
        add(f"blk.{i}.attn_output.weight", [lp + "self_attn.o_proj.weight"], backbone_type, [n_embd, n_head * head_dim])
        add(f"blk.{i}.ffn_gate.weight", [lp + "mlp.gate_proj.weight"], backbone_type, [n_ff, n_embd])
        add(f"blk.{i}.ffn_up.weight", [lp + "mlp.up_proj.weight"], backbone_type, [n_ff, n_embd])
        add(f"blk.{i}.ffn_down.weight", [lp + "mlp.down_proj.weight"], backbone_type, [n_embd, n_ff])
        add(f"blk.{i}.attn_conv_base", [lp + "attention_conv.base_kernel"], GGML_TYPE_F32, [2, conv_k, n_embd])
        add(f"blk.{i}.attn_conv_proj.weight", [lp + "attention_conv.kernel_projection.weight"], conv_proj_type, [conv_proj_out, n_embd])
        add(f"blk.{i}.ffn_conv_base", [lp + "mlp_conv.base_kernel"], GGML_TYPE_F32, [2, conv_k, n_embd])
        add(f"blk.{i}.ffn_conv_proj.weight", [lp + "mlp_conv.kernel_projection.weight"], conv_proj_type, [conv_proj_out, n_embd])

    mapped = {src for _, src, _, _ in plan}
    extra = sorted(set(index.entries.keys()) - mapped)
    if extra:
        raise ValueError(f"Unmapped tensors in safetensors checkpoint: {extra}")

    return plan


def convert_dflash2(
    model_dir: Path,
    out_path: Path,
    outtype: str = "q4_0",
    selector_type: str = "bf16",
    fc_type: str | None = None,
    conv_proj_type: str | None = None,
    quiet: bool = False,
) -> None:
    backbone_ggml, file_type = OUTTYPE_TO_GGML[outtype]
    selector_ggml = SELECTOR_TO_GGML[selector_type]
    fc_ggml = OUTTYPE_TO_GGML[fc_type][0] if fc_type is not None else GGML_TYPE_BF16
    conv_proj_ggml = OUTTYPE_TO_GGML[conv_proj_type][0] if conv_proj_type is not None else GGML_TYPE_BF16

    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    index = SafetensorsIndex(model_dir)
    kvs = build_metadata_kvs(config, model_dir.name, file_type)
    plan = build_tensor_plan(config, index, backbone_ggml, selector_ggml, fc_ggml, conv_proj_ggml)

    # Compute aligned tensor offsets
    offsets: list[int] = []
    cur_off = 0
    for _, _, dst_type, ne in plan:
        cur_off = align_up(cur_off, GGUF_DEFAULT_ALIGNMENT)
        offsets.append(cur_off)
        cur_off += ggml_tensor_nbytes(dst_type, ne)

    # Build header
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", GGUF_VERSION, len(plan), len(kvs))
    for k, vt, val in kvs:
        hdr += pack_gguf_kv(k, vt, val)
    for (gguf_name, _, dst_type, ne), off in zip(plan, offsets):
        hdr += pack_gguf_string(gguf_name)
        hdr += struct.pack("<I", len(ne))
        for d in ne:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", dst_type, off)

    data_base = align_up(len(hdr), GGUF_DEFAULT_ALIGNMENT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    try:
        with open(tmp_path, "wb") as fout:
            fout.write(hdr)
            if data_base > len(hdr):
                fout.write(b"\x00" * (data_base - len(hdr)))

            open_files: dict[Path, Any] = {}
            try:
                written = 0
                for idx_t, ((gguf_name, src_name, dst_type, ne), off) in enumerate(zip(plan, offsets)):
                    if off > written:
                        fout.write(b"\x00" * (off - written))
                        written = off

                    shard_path, data_start, src_dtype, _, beg, end = index.entries[src_name]
                    fin = open_files.get(shard_path)
                    if fin is None:
                        fin = open(shard_path, "rb")
                        open_files[shard_path] = fin

                    n_cols = ne[0]
                    n_rows = 1
                    for d in ne[1:]:
                        n_rows *= d
                    src_elem_bytes = 4 if src_dtype == "F32" else 2
                    src_row_bytes = n_cols * src_elem_bytes
                    if (end - beg) != n_rows * src_row_bytes:
                        raise ValueError(f"Byte size mismatch for {src_name}")

                    # Stream in bounded row chunks (~16 MiB) to keep peak RAM low
                    chunk_rows = max(1, (16 * 1024 * 1024) // max(1, src_row_bytes))
                    fin.seek(data_start + beg)
                    t_bytes = 0
                    for r0 in range(0, n_rows, chunk_rows):
                        rc = min(chunk_rows, n_rows - r0)
                        raw = fin.read(rc * src_row_bytes)
                        if len(raw) != rc * src_row_bytes:
                            raise EOFError(f"Short read on {src_name}")
                        enc = convert_tensor_chunk(raw, src_dtype, dst_type, n_cols)
                        fout.write(enc)
                        t_bytes += len(enc)

                    expect_bytes = ggml_tensor_nbytes(dst_type, ne)
                    if t_bytes != expect_bytes:
                        raise RuntimeError(f"{gguf_name}: wrote {t_bytes} bytes, expected {expect_bytes}")
                    written += t_bytes
                    if not quiet:
                        print(
                            f"[{idx_t + 1:2d}/{len(plan)}] {gguf_name:32s} {str(ne):18s} "
                            f"{src_dtype:4s} -> type={dst_type:2d} ({t_bytes / 1048576.0:6.2f} MiB)",
                            flush=True,
                        )
                padded_end = align_up(written, GGUF_DEFAULT_ALIGNMENT)
                if padded_end > written:
                    fout.write(b"\x00" * (padded_end - written))
            finally:
                for fin in open_files.values():
                    fin.close()

        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    if not quiet:
        total_mib = out_path.stat().st_size / 1048576.0
        print(f"Wrote {out_path} ({total_mib:.2f} MiB, {len(plan)} tensors, backend={'numpy' if np is not None else 'stdlib'})")


def _dequant_q4_0_block(blk: bytes) -> list[float]:
    d = struct.unpack("<e", blk[:2])[0]
    out = [0.0] * 32
    for j in range(16):
        b = blk[2 + j]
        out[j] = ((b & 0x0F) - 8) * d
        out[16 + j] = (((b >> 4) & 0x0F) - 8) * d
    return out


def _dequant_q8_0_block(blk: bytes) -> list[float]:
    d = struct.unpack("<e", blk[:2])[0]
    qs = struct.unpack("<32b", blk[2:34])
    return [q * d for q in qs]


def _run_self_test() -> None:
    # 1. Verify Q4_0 and Q8_0 roundtrip accuracy on synthetic values
    vals = [math.sin(i * 0.37) * 2.5 for i in range(64)]
    raw_f32 = struct.pack(f"<{len(vals)}f", *vals)
    q8 = quantize_q8_0_rows(raw_f32, "F32", 64)
    q4 = quantize_q4_0_rows(raw_f32, "F32", 64)
    assert len(q8) == 2 * 34 and len(q4) == 2 * 18
    dq8 = _dequant_q8_0_block(q8[:34]) + _dequant_q8_0_block(q8[34:])
    dq4 = _dequant_q4_0_block(q4[:18]) + _dequant_q4_0_block(q4[18:])
    err8 = max(abs(a - b) for a, b in zip(vals, dq8))
    err4 = max(abs(a - b) for a, b in zip(vals, dq4))
    assert err8 < 0.03, f"Q8_0 max error too high: {err8}"
    assert err4 < 0.35, f"Q4_0 max error too high: {err4}"

    # 2. Synthetic 5-layer DFlash2DraftModel with no_rope_layers=[4] + SWA [T,T,T,T,F]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_target_layers": 40,
            "vocab_size": 256,
            "max_position_embeddings": 65536,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "is_causal": False,
            "use_sliding_window": True,
            "sliding_window": 4096,
            "layer_types": ["sliding_attention"] * 4 + ["full_attention"],
            "no_rope_layers": [4],
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 99,
                "conv_kernel_size": 4,
                "conv_group_size": 16,
                "selector_rank": 32,
                "selector_top_k": 7,
                "tap_mode": "block_readout",
                "target_layer_ids": [0, 10, 19, 29, 39],
            },
        }
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        def bf16_zeros(shape: list[int], fill_u16: int = 0x3F80) -> bytes:
            n = 1
            for d in shape:
                n *= d
            return struct.pack("<H", fill_u16) * n

        tensors: list[tuple[str, list[int], bytes]] = [
            ("fc.weight", [64, 5 * 64], bf16_zeros([64, 320])),
            ("hidden_norm.weight", [64], bf16_zeros([64])),
            ("norm.weight", [64], bf16_zeros([64])),
            ("candidate_selector.hidden_projection.weight", [32, 64], bf16_zeros([32, 64])),
            ("candidate_selector.predecessor_codebook", [256, 32], bf16_zeros([256, 32])),
            ("candidate_selector.successor_codebook", [256, 32], bf16_zeros([256, 32])),
        ]
        for i in range(5):
            lp = f"layers.{i}."
            tensors.extend([
                (lp + "input_layernorm.weight", [64], bf16_zeros([64])),
                (lp + "post_attention_layernorm.weight", [64], bf16_zeros([64])),
                (lp + "self_attn.q_norm.weight", [16], bf16_zeros([16])),
                (lp + "self_attn.k_norm.weight", [16], bf16_zeros([16])),
                (lp + "self_attn.q_proj.weight", [64, 64], bf16_zeros([64, 64])),
                (lp + "self_attn.k_proj.weight", [32, 64], bf16_zeros([32, 64])),
                (lp + "self_attn.v_proj.weight", [32, 64], bf16_zeros([32, 64])),
                (lp + "self_attn.o_proj.weight", [64, 64], bf16_zeros([64, 64])),
                (lp + "mlp.gate_proj.weight", [128, 64], bf16_zeros([128, 64])),
                (lp + "mlp.up_proj.weight", [128, 64], bf16_zeros([128, 64])),
                (lp + "mlp.down_proj.weight", [64, 128], bf16_zeros([64, 128])),
                (lp + "attention_conv.base_kernel", [2, 4, 64], bf16_zeros([2, 4, 64])),
                (lp + "attention_conv.kernel_projection.weight", [32, 64], bf16_zeros([32, 64])),
                (lp + "mlp_conv.base_kernel", [2, 4, 64], bf16_zeros([2, 4, 64])),
                (lp + "mlp_conv.kernel_projection.weight", [32, 64], bf16_zeros([32, 64])),
            ])

        hdr: dict[str, Any] = {}
        blob = bytearray()
        for name, shape, data in tensors:
            beg = len(blob)
            blob += data
            hdr[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [beg, len(blob)]}
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        with open(root / "model.safetensors", "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.write(blob)

        def _parse_gguf_header(buf: bytes) -> tuple[dict[str, Any], dict[str, int]]:
            assert buf[:4] == GGUF_MAGIC
            ver, n_t, n_kv = struct.unpack_from("<IQQ", buf, 4)
            assert ver == 3 and n_t == 81
            pos = 24
            parsed: dict[str, Any] = {}
            for _ in range(n_kv):
                klen = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
                key = buf[pos:pos + klen].decode("utf-8"); pos += klen
                vt = struct.unpack_from("<I", buf, pos)[0]; pos += 4
                if vt == GGUF_TYPE_UINT32:
                    parsed[key] = struct.unpack_from("<I", buf, pos)[0]; pos += 4
                elif vt == GGUF_TYPE_FLOAT32:
                    parsed[key] = struct.unpack_from("<f", buf, pos)[0]; pos += 4
                elif vt == GGUF_TYPE_BOOL:
                    parsed[key] = struct.unpack_from("<?", buf, pos)[0]; pos += 1
                elif vt == GGUF_TYPE_STRING:
                    slen = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
                    parsed[key] = buf[pos:pos + slen].decode("utf-8"); pos += slen
                elif vt == GGUF_TYPE_ARRAY:
                    et, cnt = struct.unpack_from("<IQ", buf, pos); pos += 12
                    if et == GGUF_TYPE_UINT32:
                        parsed[key] = list(struct.unpack_from(f"<{cnt}I", buf, pos)); pos += 4 * cnt
                    elif et == GGUF_TYPE_BOOL:
                        parsed[key] = list(struct.unpack_from(f"<{cnt}?", buf, pos)); pos += cnt
                    else:
                        raise AssertionError(f"unexpected array elem type {et}")
                else:
                    raise AssertionError(f"unexpected kv type {vt}")
            tensor_types: dict[str, int] = {}
            for _ in range(n_t):
                nlen = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
                tname = buf[pos:pos + nlen].decode("utf-8"); pos += nlen
                ndims = struct.unpack_from("<I", buf, pos)[0]; pos += 4
                pos += 8 * ndims
                ttype = struct.unpack_from("<I", buf, pos)[0]; pos += 4
                pos += 8  # offset
                tensor_types[tname] = ttype
            return parsed, tensor_types

        for ot in ("q4_0", "q8_0", "bf16"):
            out = root / f"draft-{ot}.gguf"
            convert_dflash2(root, out, outtype=ot, selector_type="bf16", quiet=True)
            data = out.read_bytes()
            assert len(data) % GGUF_DEFAULT_ALIGNMENT == 0
            kvs, ttypes = _parse_gguf_header(data)
            assert kvs["dflash.target_layers"] == [1, 11, 20, 30, 40]
            assert kvs["dflash.attention.sliding_window_pattern"] == [True, True, True, True, False]
            assert kvs["dflash.attention.rope_pattern"] == [True, True, True, True, False]
            assert kvs["dflash.tap_mode"] == "block_readout"
            assert kvs["tokenizer.ggml.mask_token_id"] == 99
            assert ttypes["fc.weight"] == GGML_TYPE_BF16
            assert ttypes["blk.0.attn_conv_proj.weight"] == GGML_TYPE_BF16
            assert ttypes["blk.0.ffn_conv_proj.weight"] == GGML_TYPE_BF16
            assert ttypes["blk.0.attn_q.weight"] == OUTTYPE_TO_GGML[ot][0]

        # Verify invalid mask_token_id >= vocab_size is rejected
        bad_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        bad_cfg["dflash_config"]["mask_token_id"] = 256
        try:
            build_metadata_kvs(bad_cfg, "bad", LLAMA_FTYPE_MOSTLY_Q4_0)
            raise AssertionError("expected ValueError for out-of-range mask_token_id")
        except ValueError:
            pass
    print("convert-dflash2-to-gguf.py self-test PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert DFlash2DraftModel safetensors to GGUF (pure Python)")
    ap.add_argument("model_dir", nargs="?", type=Path, help="Input HF DFlash2DraftModel directory")
    ap.add_argument("-o", "--outfile", type=Path, help="Output GGUF file path")
    ap.add_argument("--outtype", choices=("q4_0", "q8_0", "bf16"), default="q4_0",
                    help="Backbone linear weight quantization (default: q4_0)")
    ap.add_argument("--selector-type", choices=("bf16", "q8_0", "f32"), default="bf16",
                    help="Selector codebook storage type (default: bf16; q8_0 enables fused CUDA selector pack)")
    ap.add_argument("--fc-type", choices=("q4_0", "q8_0", "bf16"), default=None,
                    help="Optional override type for fc.weight (default: bf16)")
    ap.add_argument("--conv-proj-type", choices=("q4_0", "q8_0", "bf16"), default=None,
                    help="Optional override type for *_conv_proj.weight (default: bf16)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run built-in conversion self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        return 0
    if args.model_dir is None or args.outfile is None:
        ap.error("model_dir and --outfile are required unless --self-test is given")

    convert_dflash2(
        args.model_dir,
        args.outfile,
        outtype=args.outtype,
        selector_type=args.selector_type,
        fc_type=args.fc_type,
        conv_proj_type=args.conv_proj_type,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
