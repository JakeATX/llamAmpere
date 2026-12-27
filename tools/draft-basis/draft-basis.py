#!/usr/bin/env python3
"""Offline basis builder for the low-rank draft head screen (LLAMA_DRAFT_HEAD_PCA=1).

The screen scores the whole vocabulary in the rank-R space that the drafter's final hidden states (the input of
output.weight) lie in. This tool fits an orthonormal basis P [rank, width] of that space and writes it to a file that is
keyed to one drafter checkpoint. The format is described in src/llama-draft-head-pca.h.

Fit on hidden states collected from the drafter (preferred, --rows takes several files):

    draft-basis.py --drafter dflash.gguf --rows states.npy --out basis.bin

Without collected states, on a sample of the output head's own rows. This minimizes the error of the head, not of the
hidden states, so it needs a recall check before use:

    draft-basis.py --drafter dflash.gguf --head-from-gguf target.gguf --out basis.bin

Inspect a file, and check it against a drafter:

    draft-basis.py --info basis.bin [--drafter dflash.gguf]

--rows files are .npy arrays [n, width] (F16/F32/F64) or raw little-endian F32 rows.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import struct
import sys
import time

import numpy as np

MAGIC = b"LDHPCA01"
VERSION = 1
HEADER = struct.Struct("<8sIIIIQQIff12x")
DTYPES = {"f32": (0, np.dtype("<f4")), "f16": (1, np.dtype("<f2"))}

HASH_INIT = 0xCBF29CE484222325
HASH_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1

QK_K = 256

# type id -> (name, block size, block bytes) of the head types that can be sampled
HEAD_TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 14: ("Q6_K", 256, 210)}


def fnv1a64(data: bytes, h: int = HASH_INIT) -> int:
    for b in data:
        h = ((h ^ b) * HASH_PRIME) & MASK64
    return h


class Gguf:
    """Reads the metadata and tensor table only and ignores unknown tensor types, which gguf.GGUFReader rejects."""

    SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self.buf[:4] != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        self.pos = 4
        version = self._scalar("<I")
        if version not in (2, 3):
            raise SystemExit(f"{path}: unsupported GGUF version {version}")
        n_tensors = self._scalar("<Q")
        n_kv = self._scalar("<Q")
        self.kv = {}
        for _ in range(n_kv):
            key = self._string()
            self.kv[key] = self._value(self._scalar("<I"))
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._string()
            shape = [self._scalar("<Q") for _ in range(self._scalar("<I"))]
            ttype = self._scalar("<I")
            self.tensors[name] = (shape, ttype, self._scalar("<Q"))
        align = self.kv.get("general.alignment", 32)
        self.data_start = (self.pos + align - 1) // align * align

    def _scalar(self, fmt: str):
        res = struct.unpack_from(fmt, self.buf, self.pos)[0]
        self.pos += struct.calcsize(fmt)
        return res

    def _string(self) -> str:
        n = self._scalar("<Q")
        res = self.buf[self.pos:self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return res

    def _value(self, vtype: int):
        if vtype in self.SCALARS:
            return self._scalar(self.SCALARS[vtype])
        if vtype == 8:
            return self._string()
        if vtype != 9:
            raise SystemExit(f"{self.path}: bad metadata type {vtype}")
        etype, n = self._scalar("<I"), self._scalar("<Q")
        if etype in self.SCALARS:
            self.pos += n * struct.calcsize(self.SCALARS[etype])
        else:
            for _ in range(n):
                self._value(etype)
        return None  # no array is needed here

    def raw(self, name: str, offset: int, n_bytes: int) -> np.ndarray:
        start = self.data_start + self.tensors[name][2] + offset
        if start + n_bytes > len(self.buf):
            raise SystemExit(f"{self.path}: {name} is truncated")
        return np.frombuffer(self.buf, dtype=np.uint8, count=n_bytes, offset=start)


def checkpoint_hash(path: str) -> tuple[int, int]:
    """(hash, width) of a drafter GGUF, as llama_context::init_draft_head_pca computes it."""
    g = Gguf(path)
    n_block = g.kv.get(f"{g.kv.get('general.architecture')}.block_count", 0)
    h, width = HASH_INIT, 0
    for name in ("output_norm.weight", f"blk.{n_block - 1}.attn_norm.weight", f"blk.{n_block - 1}.ffn_norm.weight"):
        if name not in g.tensors:
            raise SystemExit(f"{path}: {name} not found, cannot identify the checkpoint")
        shape, ttype, _ = g.tensors[name]
        if ttype != 0 or len(shape) != 1:
            raise SystemExit(f"{path}: {name} is not a F32 vector")
        width = shape[0]
        h = fnv1a64(g.raw(name, 0, width * 4).tobytes(), h)
    return h, width


def dequantize(raw: np.ndarray, ttype: int, width: int) -> np.ndarray:
    """raw [n, row bytes] -> F32 [n, width]; same arithmetic as dequantize_row_* in ggml-quants.c."""
    n = raw.shape[0]
    name, _, block_bytes = HEAD_TYPES[ttype]
    if name in ("F32", "F16"):
        return np.ascontiguousarray(raw).view("<f4" if name == "F32" else "<f2").astype(np.float32).reshape(n, width)
    b = np.ascontiguousarray(raw).reshape(-1, block_bytes)

    def half(col: int) -> np.ndarray:
        return np.ascontiguousarray(b[:, col:col + 2]).view("<f2").astype(np.float32).reshape(-1, 1)

    if name == "Q8_0":
        return (np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(np.float32) * half(0)).reshape(n, width)
    if name == "Q4_K":
        s = b[:, 4:16]
        scale = np.concatenate([s[:, 0:4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], axis=1).astype(np.float32)
        mins = np.concatenate([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], axis=1).astype(np.float32)
        q = b[:, 16:].reshape(-1, 4, 32)
        q = np.stack([q & 15, q >> 4], axis=2).reshape(-1, 8, 32).astype(np.float32)
        return (q * (half(0) * scale)[:, :, None] - (half(2) * mins)[:, :, None]).reshape(n, width)
    if name == "Q6_K":
        ql = b[:, 0:128].reshape(-1, 2, 2, 32)
        qh = b[:, 128:192].reshape(-1, 2, 1, 32)
        lo = np.concatenate([ql & 15, ql >> 4], axis=2)
        hi = np.concatenate([(qh >> s) & 3 for s in (0, 2, 4, 6)], axis=2)
        q = ((lo | (hi << 4)).astype(np.int8) - 32).reshape(-1, 16, 16).astype(np.float32)
        scale = np.ascontiguousarray(b[:, 192:208]).view(np.int8).astype(np.float32)
        return (q * (half(208) * scale)[:, :, None]).reshape(n, width)
    raise AssertionError(name)


def head_rows(path: str, tensor: str, n_rows: int, seed: int) -> np.ndarray:
    g = Gguf(path)
    if tensor not in g.tensors:
        raise SystemExit(f"{path}: {tensor} not found")
    shape, ttype, _ = g.tensors[tensor]
    if ttype not in HEAD_TYPES or len(shape) != 2 or shape[0] % HEAD_TYPES[ttype][1] != 0:
        raise SystemExit(f"{path}: {tensor} has unsupported type {ttype} or shape {shape}")
    width, n_vocab = shape
    _, block, block_bytes = HEAD_TYPES[ttype]
    row_bytes = width // block * block_bytes
    ids = np.arange(n_vocab)
    if n_rows < n_vocab:
        ids = np.sort(np.random.default_rng(seed).choice(n_vocab, n_rows, replace=False))
    raw = g.raw(tensor, 0, n_vocab * row_bytes).reshape(n_vocab, row_bytes)
    out = np.empty((len(ids), width), dtype=np.float32)
    for i in range(0, len(ids), 1024):
        out[i:i + 1024] = dequantize(raw[ids[i:i + 1024]], ttype, width)
    return out


def state_rows(paths: list[str], width: int, n_rows: int, seed: int) -> np.ndarray:
    parts = []
    for path in paths:
        if path.endswith(".npy"):
            a = np.load(path, mmap_mode="r")
        else:
            if os.path.getsize(path) % (4 * width) != 0:
                raise SystemExit(f"{path}: size is not a multiple of {width} F32 values")
            a = np.memmap(path, dtype="<f4", mode="r").reshape(-1, width)
        if a.ndim != 2 or a.shape[1] != width or a.dtype.kind != "f":
            raise SystemExit(f"{path}: expected float rows of width {width}, found {a.dtype} {a.shape}")
        parts.append(a)
    total = sum(len(a) for a in parts)
    if total > n_rows:
        # the same share of every file
        rng = np.random.default_rng(seed)
        parts = [a[np.sort(rng.choice(len(a), max(1, len(a) * n_rows // total), replace=False))] for a in parts]
    x = np.concatenate([np.asarray(a, dtype=np.float32) for a in parts])
    ok = np.isfinite(x).all(axis=1) & (np.abs(x).max(axis=1) > 0)
    if not ok.all():
        print(f"dropped {int((~ok).sum())} zero or non-finite rows", file=sys.stderr)
    return x[ok]


def fit_basis(x: np.ndarray, rank: int, oversample: int, n_iter: int, seed: int) -> np.ndarray:
    """Top right singular vectors of x by randomized subspace iteration.

    x is not centered: the scores are x P^T P w, so the mean direction has to be in the basis too.
    """
    n, width = x.shape
    k = min(rank + oversample, n, width)
    q = np.random.default_rng(seed).standard_normal((width, k), dtype=np.float32)
    q, _ = np.linalg.qr(q)
    for _ in range(n_iter):
        q, _ = np.linalg.qr(x.T @ (x @ q))
    _, _, vt = np.linalg.svd(x @ q, full_matrices=False)
    p = (q @ vt[:rank].T).astype(np.float64)
    # one more orthogonalization in double precision, which keeps the order and sign of the vectors
    q64, r64 = np.linalg.qr(p)
    return (q64 * np.sign(np.diag(r64))).T.astype(np.float32)


def ortho_error(p: np.ndarray) -> float:
    p = p.astype(np.float64)
    return float(np.abs(p @ p.T - np.eye(len(p))).max())


def energy(x: np.ndarray, p: np.ndarray) -> float:
    return float(np.square(x @ p.T, dtype=np.float64).sum() / np.square(x, dtype=np.float64).sum())


def write_basis(path: str, p: np.ndarray, dtype: str, ckpt: int, share: float, meta: dict) -> None:
    code, np_dtype = DTYPES[dtype]
    stored = p.astype(np_dtype)
    payload = stored.tobytes()
    text = json.dumps(meta, sort_keys=True).encode()
    err = ortho_error(stored)
    if not err < 1e-2:
        raise SystemExit(f"the basis is not orthonormal (error {err:.2e})")
    header = HEADER.pack(MAGIC, VERSION, p.shape[0], p.shape[1], code, ckpt, fnv1a64(payload), len(text), share, err)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header + text + b"\0" * (-len(text) % 64) + payload)
    os.replace(tmp, path)


def read_basis(path: str) -> tuple[dict, np.ndarray]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < HEADER.size or data[:8] != MAGIC:
        raise SystemExit(f"{path}: not a draft head basis file")
    _, version, rank, width, code, ckpt, payload_hash, n_meta, share, err = HEADER.unpack_from(data)
    if version != VERSION or code not in (0, 1):
        raise SystemExit(f"{path}: unsupported version {version} or dtype {code}")
    name, np_dtype = next((k, v[1]) for k, v in DTYPES.items() if v[0] == code)
    start = HEADER.size + (n_meta + 63) // 64 * 64
    if len(data) != start + rank * width * np_dtype.itemsize:
        raise SystemExit(f"{path}: wrong file size")
    info = {
        "rank": rank, "width": width, "dtype": name, "ckpt_hash": ckpt, "energy": share, "ortho_err": err,
        "payload_ok": fnv1a64(data[start:]) == payload_hash,
        "meta": json.loads(data[HEADER.size:HEADER.size + n_meta] or b"{}"),
    }
    return info, np.frombuffer(data, dtype=np_dtype, offset=start).reshape(rank, width)


def show_info(path: str, drafter: str | None) -> int:
    info, p = read_basis(path)
    err = ortho_error(p)
    ok = info["payload_ok"] and err < 1e-2
    print(f"file:        {path}")
    print(f"basis:       rank {info['rank']}, width {info['width']}, {info['dtype']}, {p.nbytes / 2**20:.2f} MiB")
    print(f"checkpoint:  {info['ckpt_hash']:016x}")
    print(f"energy:      {info['energy']:.6f} of the fitted rows")
    print(f"orthonormal: max |P P^T - I| = {err:.3e} (header {info['ortho_err']:.3e})")
    print(f"payload:     {'ok' if info['payload_ok'] else 'CORRUPT'}")
    print(f"metadata:    {json.dumps(info['meta'], sort_keys=True)}")
    if drafter:
        h, width = checkpoint_hash(drafter)
        match = h == info["ckpt_hash"] and width == info["width"]
        ok = ok and match
        print(f"drafter:     {h:016x} {'matches' if match else 'DOES NOT MATCH'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--info", metavar="BASIS", help="inspect and verify a basis file")
    ap.add_argument("--drafter", metavar="GGUF", help="drafter the basis belongs to")
    ap.add_argument("--rows", metavar="FILE", nargs="+", help="drafter hidden states to fit")
    ap.add_argument("--head-from-gguf", metavar="GGUF", help="fit rows of this model's output head instead")
    ap.add_argument("--head-tensor", default="output.weight")
    ap.add_argument("--out", metavar="BASIS")
    ap.add_argument("--rank", type=int, default=768, help="a multiple of 256 up to 1024 for the CUDA screen (default 768)")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="f16")
    ap.add_argument("--max-rows", type=int, default=16384, help="rows used for the fit (default 16384)")
    ap.add_argument("--holdout", type=float, default=0.1, help="share of the rows kept out of the fit to measure its energy")
    ap.add_argument("--oversample", type=int, default=64)
    ap.add_argument("--iters", type=int, default=4, help="subspace iterations")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.info:
        return show_info(args.info, args.drafter)
    if not args.drafter or not args.out or bool(args.rows) == bool(args.head_from_gguf):
        ap.error("a fit needs --drafter, --out and either --rows or --head-from-gguf")
    if args.rank < 32 or args.rank % 32 != 0:
        ap.error("--rank must be a multiple of 32")

    ckpt, width = checkpoint_hash(args.drafter)
    t0 = time.time()
    if args.rows:
        x = state_rows(args.rows, width, args.max_rows, args.seed)
    else:
        x = head_rows(args.head_from_gguf, args.head_tensor, args.max_rows, args.seed)
    if x.shape[1] != width:
        raise SystemExit(f"the rows have width {x.shape[1]}, the drafter {width}")
    x = x[np.random.default_rng(args.seed).permutation(len(x))]
    n_hold = int(len(x) * args.holdout)
    hold, fit = x[:n_hold], x[n_hold:]
    if len(fit) < args.rank or args.rank > width:
        raise SystemExit(f"rank {args.rank} needs at least as many rows and columns, have {fit.shape}")
    print(f"fitting rank {args.rank} on {len(fit)} rows of width {width}", file=sys.stderr)

    p = fit_basis(fit, args.rank, args.oversample, args.iters, args.seed)
    share = energy(fit, p)
    meta = {
        "source": "rows" if args.rows else "head",
        "files": [os.path.basename(f) for f in (args.rows or [args.head_from_gguf])],
        "drafter": os.path.basename(args.drafter),
        "n_fit": len(fit), "n_holdout": n_hold, "iters": args.iters, "oversample": args.oversample, "seed": args.seed,
    }
    if n_hold > 0:
        meta["energy_holdout"] = round(energy(hold, p), 6)
    write_basis(args.out, p, args.dtype, ckpt, share, meta)
    print(f"done in {time.time() - t0:.1f} s", file=sys.stderr)
    if meta.get("energy_holdout", 1.0) < 0.9:
        print(f"warning: the basis holds only {100 * meta['energy_holdout']:.1f}% of the held-out rows, expect missed candidates", file=sys.stderr)
    return show_info(args.out, args.drafter)


if __name__ == "__main__":
    sys.exit(main())
