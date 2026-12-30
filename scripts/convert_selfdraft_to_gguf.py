#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert a self-draft suffix LoRA (Hugging Face PEFT: adapter_config.json + safetensors) to a GGUF adapter.

The result loads with --spec-type draft-self --spec-selfdraft-adapter FILE.gguf. Only the Python standard library is
needed. The attention LoRA must target q_proj / k_proj / v_proj / o_proj, one rank and one alpha for the whole adapter.

    convert_selfdraft_to_gguf.py ADAPTER_DIR -o OUT.gguf --arch muse-glimmer --mask-token-id 201818 \\
        --rope-unpermute --head-dim 128

--rope-unpermute reorders the output rows of the q and k matrices from the rotate_half layout of transformers to the
interleaved layout of llama.cpp. It is needed exactly when the converter of the base model permutes q_proj and k_proj.

    convert_selfdraft_to_gguf.py --self-test
"""

from __future__ import annotations

import argparse
import array
import json
import math
import mmap
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8

# name -> (ggml type id, bytes per value)
DTYPES = {"f32": (0, 4), "f16": (1, 2), "bf16": (30, 2)}

MAX_HEADER = 100 * 1024 * 1024
CHUNK = 1 << 20

PROJ_TO_GGUF = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output", "out_proj": "attn_output"}
PROJ_ORDER = ["attn_q", "attn_k", "attn_v", "attn_output"]

NAME_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:self_attn|attention|attn)\.(q_proj|k_proj|v_proj|o_proj|out_proj)\.lora_(A|B)(?:\.[^.]+)?\.weight$")


class ConvertError(Exception):
    pass


class SafeTensors:
    def __init__(self, path: Path):
        self.file = open(path, "rb")
        self.size = os.fstat(self.file.fileno()).st_size
        if self.size < 8:
            raise ConvertError(f"{path}: not a safetensors file")
        n_header, = struct.unpack("<Q", self.file.read(8))
        if n_header > min(MAX_HEADER, self.size - 8):
            raise ConvertError(f"{path}: bad safetensors header size {n_header}")
        header = json.loads(self.file.read(n_header))
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.tensors = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"].lower()
            if dtype not in DTYPES:
                raise ConvertError(f"{name}: unsupported type {info['dtype']}")
            shape = [int(n) for n in info["shape"]]
            begin, end = (8 + n_header + int(o) for o in info["data_offsets"])
            if min(shape, default=0) < 1 or not 8 + n_header <= begin <= end <= self.size or end - begin != math.prod(shape) * DTYPES[dtype][1]:
                raise ConvertError(f"{name}: bad shape or data range")
            self.tensors[name] = (dtype, shape, begin, end)

    def read(self, name: str) -> bytes:
        _, _, begin, end = self.tensors[name]
        return self.data[begin:end]

    def close(self):
        self.data.close()
        self.file.close()


def to_f32(raw: bytes, dtype: str) -> bytes:
    if dtype == "f32":
        return raw
    if dtype == "bf16":
        out = bytearray(2 * len(raw))
        out[2::4] = raw[0::2]
        out[3::4] = raw[1::2]
        return bytes(out)
    n = len(raw) // 2
    return struct.pack(f"<{n}f", *struct.unpack(f"<{n}e", raw))


def f32_to_bf16(raw: bytes) -> bytes:
    bits = array.array("I", raw)
    if sys.byteorder == "big":
        bits.byteswap()
    # round to nearest even, NaN stays NaN
    out = array.array("H", (((x >> 16) | 0x40) if (x & 0x7FFFFFFF) > 0x7F800000 else ((x + 0x7FFF + ((x >> 16) & 1)) >> 16) for x in bits))
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def convert_dtype(raw: bytes, src: str, dst: str) -> bytes:
    if src == dst:
        return raw
    out = []
    step = CHUNK * DTYPES[src][1]
    for i in range(0, len(raw), step):
        f32 = to_f32(raw[i:i + step], src)
        if dst == "f16":
            n = len(f32) // 4
            try:
                f32 = struct.pack(f"<{n}e", *struct.unpack(f"<{n}f", f32))
            except OverflowError:
                raise ConvertError("a value does not fit f16, use --outtype bf16 or f32") from None
        elif dst == "bf16":
            f32 = f32_to_bf16(f32)
        out.append(f32)
    return b"".join(out)


def rope_unpermute_rows(raw: bytes, n_rows: int, head_dim: int) -> bytes:
    if head_dim < 2 or head_dim % 2 != 0 or n_rows % head_dim != 0:
        raise ConvertError(f"cannot split {n_rows} rows into heads of {head_dim}")
    n_row = len(raw) // n_rows
    out = []
    for head in range(0, n_rows, head_dim):
        for i in range(head_dim // 2):
            for half in range(2):
                row = head + half * (head_dim // 2) + i
                out.append(raw[row * n_row:(row + 1) * n_row])
    return b"".join(out)


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def gguf_kv(key: str, vtype: int, value) -> bytes:
    head = gguf_str(key) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_STRING:
        return head + gguf_str(value)
    return head + struct.pack({GGUF_TYPE_UINT32: "<I", GGUF_TYPE_FLOAT32: "<f", GGUF_TYPE_BOOL: "<?"}[vtype], value)


def pad(n: int) -> int:
    return -n % GGUF_ALIGNMENT


def load_config(adapter_dir: Path) -> dict:
    with open(adapter_dir / "adapter_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("peft_type", "LORA") != "LORA":
        raise ConvertError(f"peft_type {cfg['peft_type']} is not LORA")
    for key in ("use_dora", "fan_in_fan_out", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias"):
        if cfg.get(key):
            raise ConvertError(f"adapter_config.json: {key} is not supported")
    if cfg.get("bias", "none") != "none":
        raise ConvertError("adapter_config.json: trained biases are not supported")
    rank = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    if not isinstance(rank, int) or rank < 1 or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise ConvertError("adapter_config.json: r and lora_alpha must be positive numbers")
    # the loader scales with alpha / r, rsLoRA means alpha / sqrt(r)
    cfg["alpha_eff"] = alpha * math.sqrt(rank) if cfg.get("use_rslora") else float(alpha)
    return cfg


def convert(args: argparse.Namespace) -> str:
    adapter_dir = Path(args.adapter)
    cfg = load_config(adapter_dir)
    rank = cfg["r"]

    path = adapter_dir / "adapter_model.safetensors"
    if not path.is_file():
        found = sorted(adapter_dir.glob("*.safetensors"))
        if len(found) != 1:
            raise ConvertError(f"{adapter_dir}: expected adapter_model.safetensors or exactly one *.safetensors file")
        path = found[0]

    src = SafeTensors(path)
    try:
        pairs: dict[tuple[int, str], dict[str, str]] = {}
        for name in src.tensors:
            m = NAME_RE.search(name)
            if m is None or "vision" in name:
                raise ConvertError(f"{name}: not an attention LoRA tensor of the text model, self-draft cannot use it")
            pair = pairs.setdefault((int(m[1]), PROJ_TO_GGUF[m[2]]), {})
            if m[3] in pair:
                raise ConvertError(f"{name}: duplicate of {pair[m[3]]}")
            pair[m[3]] = name
        if not pairs:
            raise ConvertError(f"{path}: no LoRA tensors")

        ggml_type, n_value = DTYPES[args.outtype]
        tensors = [] # name, ne, source name, head_dim or 0
        for (layer, proj), pair in sorted(pairs.items(), key=lambda kv: (kv[0][0], PROJ_ORDER.index(kv[0][1]))):
            if set(pair) != {"A", "B"}:
                raise ConvertError(f"layer {layer} {proj}: lora_A or lora_B is missing")
            shape_a = src.tensors[pair["A"]][1]
            shape_b = src.tensors[pair["B"]][1]
            if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != rank or shape_b[1] != rank:
                raise ConvertError(f"layer {layer} {proj}: shapes {shape_a} / {shape_b} do not match rank {rank}")
            head_dim = 0
            if args.rope_unpermute and proj in ("attn_q", "attn_k"):
                n_head = args.head_count if proj == "attn_q" else (args.head_count_kv or args.head_count)
                head_dim = args.head_dim or (shape_b[0] // n_head if n_head and shape_b[0] % n_head == 0 else 0)
                if head_dim < 2 or head_dim % 2 != 0 or shape_b[0] % head_dim != 0 or (n_head and head_dim * n_head != shape_b[0]):
                    raise ConvertError(f"layer {layer} {proj}: {shape_b[0]} rows do not match the head options")
            base = f"blk.{layer}.{proj}.weight"
            tensors.append((f"{base}.lora_a", shape_a[::-1], pair["A"], 0))
            tensors.append((f"{base}.lora_b", shape_b[::-1], pair["B"], head_dim))

        kvs = [
            gguf_kv("general.type", GGUF_TYPE_STRING, "adapter"),
            gguf_kv("general.architecture", GGUF_TYPE_STRING, args.arch),
            gguf_kv("general.name", GGUF_TYPE_STRING, args.name or adapter_dir.resolve().name),
            gguf_kv("adapter.type", GGUF_TYPE_STRING, "lora"),
            gguf_kv("adapter.lora.alpha", GGUF_TYPE_FLOAT32, cfg["alpha_eff"]),
            gguf_kv("adapter.selfdraft.mask_token_id", GGUF_TYPE_UINT32, args.mask_token_id),
            gguf_kv("selfdraft.mask_token_id", GGUF_TYPE_UINT32, args.mask_token_id),
            gguf_kv("adapter.selfdraft.width", GGUF_TYPE_UINT32, args.width),
            gguf_kv("adapter.selfdraft.default_width", GGUF_TYPE_UINT32, args.width),
            gguf_kv("adapter.selfdraft.mode", GGUF_TYPE_STRING, args.mode),
            gguf_kv("adapter.selfdraft.rank", GGUF_TYPE_UINT32, rank),
            gguf_kv("adapter.selfdraft.rope_unpermute_applied", GGUF_TYPE_BOOL, args.rope_unpermute),
        ]

        infos = []
        offset = 0
        for name, ne, _, _ in tensors:
            infos.append(gguf_str(name) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, ggml_type, offset))
            size = math.prod(ne) * n_value
            offset += size + pad(size)

        header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(infos)
        out = Path(args.outfile)
        tmp = out.with_name(out.name + ".part")
        try:
            with open(tmp, "wb") as f:
                f.write(header + bytes(pad(len(header))))
                for name, ne, src_name, head_dim in tensors:
                    raw = src.read(src_name)
                    if head_dim:
                        raw = rope_unpermute_rows(raw, ne[1], head_dim)
                    try:
                        raw = convert_dtype(raw, src.tensors[src_name][0], args.outtype)
                    except ConvertError as e:
                        raise ConvertError(f"{src_name}: {e}") from None
                    f.write(raw + bytes(pad(len(raw))))
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        src.close()
    return f"{out}: {len(tensors)} tensors, rank {rank}, alpha {cfg['alpha_eff']:g}, mask token {args.mask_token_id}, {out.stat().st_size / 2**20:.1f} MiB"


def read_gguf(path: Path) -> tuple[dict, dict]:
    buf = path.read_bytes()
    pos = 0

    def take(fmt: str):
        nonlocal pos
        vals = struct.unpack_from("<" + fmt, buf, pos)
        pos += struct.calcsize("<" + fmt)
        return vals if len(vals) > 1 else vals[0]

    def take_str() -> str:
        nonlocal pos
        n = take("Q")
        pos += n
        return buf[pos - n:pos].decode("utf-8")

    assert buf[:4] == GGUF_MAGIC
    pos = 4
    version, n_tensors, n_kv = take("IQQ")
    assert version == GGUF_VERSION
    kv = {}
    for _ in range(n_kv):
        key = take_str()
        vtype = take("I")
        kv[key] = take_str() if vtype == GGUF_TYPE_STRING else take({GGUF_TYPE_UINT32: "I", GGUF_TYPE_FLOAT32: "f", GGUF_TYPE_BOOL: "?"}[vtype])
    infos = []
    for _ in range(n_tensors):
        name = take_str()
        ne = [take("Q") for _ in range(take("I"))]
        infos.append((name, ne, take("I"), take("Q")))
    pos += pad(pos)
    names = {v[0]: (k, v[1]) for k, v in DTYPES.items()}
    tensors = {}
    end = 0
    for name, ne, ggml_type, offset in infos:
        dtype, n_value = names[ggml_type]
        assert offset % GGUF_ALIGNMENT == 0 and offset >= end
        end = offset + math.prod(ne) * n_value
        raw = to_f32(buf[pos + offset:pos + end], dtype)
        tensors[name] = (ne, dtype, struct.unpack(f"<{math.prod(ne)}f", raw))
    assert pos + end + pad(end) == len(buf)
    return kv, tensors


def self_test() -> None:
    n_embd, rank, head_dim, n_head, n_head_kv, n_layer = 48, 16, 8, 4, 2, 2
    outs = {"q_proj": n_head * head_dim, "k_proj": n_head_kv * head_dim, "v_proj": n_head_kv * head_dim, "o_proj": n_embd}

    # small multiples of 1/16 are exact in every type
    def value(seed: int, i: int) -> float:
        return ((i * 37 + seed * 101) % 255 - 127) / 16.0

    def write_adapter(path: Path, dtype: str, extra: dict | None = None, cfg_extra: dict | None = None) -> dict:
        path.mkdir()
        cfg = {"peft_type": "LORA", "r": rank, "lora_alpha": 32, "bias": "none", "target_modules": list(outs)}
        (path / "adapter_config.json").write_text(json.dumps({**cfg, **(cfg_extra or {})}))
        values = {}
        header = {"__metadata__": {"format": "pt"}}
        blob = b""
        shapes = {}
        for layer in range(n_layer):
            for proj, n_out in outs.items():
                n_in = n_head * head_dim if proj == "o_proj" else n_embd
                stem = f"base_model.model.model.layers.{layer}.self_attn.{proj}"
                shapes[f"{stem}.lora_A.weight"] = [rank, n_in]
                shapes[f"{stem}.lora_B.weight"] = [n_out, rank]
        shapes.update(extra or {})
        for seed, (name, shape) in enumerate(shapes.items()):
            vals = [value(seed, i) for i in range(math.prod(shape))]
            raw = convert_dtype(struct.pack(f"<{len(vals)}f", *vals), "f32", dtype)
            header[name] = {"dtype": dtype.upper(), "shape": shape, "data_offsets": [len(blob), len(blob) + len(raw)]}
            blob += raw
            values[name] = (shape, vals)
        head = json.dumps(header).encode()
        (path / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + blob)
        return values

    def run(adapter: Path, out: Path, *extra: str) -> tuple[dict, dict]:
        convert(parse_args([str(adapter), "-o", str(out), "--arch", "llama", "--mask-token-id", "7", *extra]))
        return read_gguf(out)

    def expect_error(*args, **kwargs) -> None:
        try:
            run(*args, **kwargs)
        except ConvertError:
            assert not args[1].exists() and not args[1].with_name(args[1].name + ".part").exists()
            return
        raise AssertionError("the conversion should have been refused")

    with tempfile.TemporaryDirectory(prefix="selfdraft-test-") as tmp:
        root = Path(tmp)
        for src_type in DTYPES:
            values = write_adapter(root / src_type, src_type)
            for out_type in DTYPES:
                for rope in (False, True):
                    out = root / f"{src_type}-{out_type}-{rope}.gguf"
                    opts = ["--rope-unpermute", "--head-dim", str(head_dim)] if rope else []
                    kv, tensors = run(root / src_type, out, "--outtype", out_type, "--width", "12", "--mode", "onepass", *opts)
                    assert kv["general.type"] == "adapter" and kv["general.architecture"] == "llama" and kv["adapter.type"] == "lora"
                    assert kv["adapter.lora.alpha"] == 32.0 and kv["adapter.selfdraft.rank"] == rank
                    assert kv["adapter.selfdraft.mask_token_id"] == 7 and kv["selfdraft.mask_token_id"] == 7
                    assert kv["adapter.selfdraft.width"] == 12 and kv["adapter.selfdraft.mode"] == "onepass"
                    assert kv["adapter.selfdraft.rope_unpermute_applied"] is rope
                    assert len(tensors) == len(values) == n_layer * len(outs) * 2
                    for name, (shape, vals) in values.items():
                        m = NAME_RE.search(name)
                        ne, dtype, got = tensors[f"blk.{m[1]}.{PROJ_TO_GGUF[m[2]]}.weight.lora_{m[3].lower()}"]
                        assert ne == shape[::-1] and dtype == out_type
                        n_col = shape[1]
                        for row in range(shape[0]):
                            src_row = row
                            if rope and m[3] == "B" and m[2] in ("q_proj", "k_proj"):
                                # interleaved pair (2i, 2i + 1) of a head <- (i, i + head_dim/2)
                                head, d = divmod(row, head_dim)
                                src_row = head * head_dim + d // 2 + (d % 2) * (head_dim // 2)
                            assert list(got[row * n_col:(row + 1) * n_col]) == vals[src_row * n_col:(src_row + 1) * n_col], (name, row)

        # head counts instead of the head size, and rsLoRA
        _, by_dim = run(root / "f32", root / "a.gguf", "--rope-unpermute", "--head-dim", str(head_dim))
        _, by_count = run(root / "f32", root / "b.gguf", "--rope-unpermute", "--head-count", str(n_head), "--head-count-kv", str(n_head_kv))
        assert by_dim == by_count
        write_adapter(root / "rs", "f32", cfg_extra={"use_rslora": True})
        assert run(root / "rs", root / "rs.gguf")[0]["adapter.lora.alpha"] == 32.0 * math.sqrt(rank)

        write_adapter(root / "mlp", "f32", extra={"base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": [rank, n_embd]})
        expect_error(root / "mlp", root / "mlp.gguf")
        write_adapter(root / "half", "f32", extra={"base_model.model.model.layers.9.self_attn.q_proj.lora_A.weight": [rank, n_embd]})
        expect_error(root / "half", root / "half.gguf")
        write_adapter(root / "dora", "f32", cfg_extra={"use_dora": True})
        expect_error(root / "dora", root / "dora.gguf")
        expect_error(root / "f32", root / "heads.gguf", "--rope-unpermute", "--head-dim", "10")

        for bits, want in ((0x3F808000, 0x3F80), (0x3F818000, 0x3F82), (0x3F808001, 0x3F81), (0x7F800001, 0x7FC0)):
            got, = struct.unpack("<H", f32_to_bf16(struct.pack("<I", bits)))
            assert got == want, hex(bits)
        try:
            convert_dtype(struct.pack("<f", 1e6), "f32", "f16")
        except ConvertError:
            pass
        else:
            raise AssertionError("f16 overflow was not reported")
    print("self-test: OK")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("adapter", nargs="?", help="directory with adapter_config.json and adapter_model.safetensors")
    p.add_argument("-o", "--outfile", help="output GGUF")
    p.add_argument("--arch", help="general.architecture of the base model GGUF, e.g. muse-glimmer")
    p.add_argument("--mask-token-id", type=int, help="token id the adapter was trained with as the draft placeholder")
    p.add_argument("--width", type=int, default=12, help="trained draft width (default: %(default)s)")
    p.add_argument("--mode", choices=["onepass", "twopass"], default="onepass", help="trained mode (default: %(default)s)")
    p.add_argument("--outtype", choices=["f16", "bf16", "f32"], default="f16", help="tensor type, the fast CUDA kernels need f16 (default: %(default)s)")
    p.add_argument("--name", help="general.name (default: the directory name)")
    p.add_argument("--rope-unpermute", action="store_true", help="reorder the q and k rows for the interleaved rotary layout")
    p.add_argument("--head-dim", type=int, default=0, help="size of one attention head")
    p.add_argument("--head-count", type=int, default=0, help="number of attention heads")
    p.add_argument("--head-count-kv", type=int, default=0, help="number of key/value heads")
    p.add_argument("--self-test", action="store_true", help="convert a synthetic adapter in a temporary directory and check it")
    args = p.parse_args(argv)
    if args.self_test:
        return args
    if not args.adapter or not args.outfile or not args.arch or args.mask_token_id is None:
        p.error("the adapter directory, --outfile, --arch and --mask-token-id are required")
    if not 0 <= args.mask_token_id < 2**31 or not 1 <= args.width < 2**31:
        p.error("--mask-token-id or --width is out of range")
    if min(args.head_dim, args.head_count, args.head_count_kv) < 0 or (args.rope_unpermute and not (args.head_dim or args.head_count)):
        p.error("--rope-unpermute needs --head-dim or --head-count")
    return args


def main() -> int:
    args = parse_args()
    try:
        if args.self_test:
            self_test()
        else:
            print(convert(args))
    except (ConvertError, OSError, KeyError, TypeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
