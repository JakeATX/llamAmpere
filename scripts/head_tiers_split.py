#!/usr/bin/env python3
"""[HEADTIERS] split an Inkling output head into frequency tiers (load with LLAMA_HEAD_TIERS=1).

Rows of output.weight (the real tokens only: the padded rows past vocab_size_unpadded are dropped) are ordered by token
frequency, most frequent first, and cut into 1-3 tiers. Each tier is written in its own existing ggml type:
  - the head's own type: the rows are copied byte for byte (no requantization; same-type tiers == the single head)
  - F32 / F16 / BF16 / Q8_0 / Q5_1 / Q5_0 / Q4_1 / Q4_0: the rows are dequantized and requantized (gguf-py quants)
plus output_tier_map (I32 [vocab_size_unpadded]): the row of each token in the tiers laid end to end. Every other
tensor and key is copied unchanged.

Frequency source: token-id lists printed by `llama-tokenize -m MODEL -f TEXT --ids --log-disable` (one "[1, 2, ...]"
list per file), passed with --counts. Tokens with equal counts (including the never-seen ones) keep id order.
Do not count the text the tiers are scored on (e.g. the E21 trajectories): the gate uses calib.txt + wiki.test.raw.

usage: head_tiers_split.py IN.gguf OUT.gguf --counts ids1.txt [ids2.txt ...] --tiers Q8_0:0.25,Q4_0
       a tier is TYPE[:N]: N = row count (int) or vocabulary fraction (float < 1); the last tier takes the rest.
       --tiers same            one tier in the head's own type (identity self-test, rows reordered)
       --tiers same:0.1,same:0.4,same   three same-type tiers (identity self-test)
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

REQUANT = {"F32", "F16", "BF16", "Q8_0", "Q5_1", "Q5_0", "Q4_1", "Q4_0"}
# Slab/trellis tier formats (16-row slabs): dry-run computes exact bytes; writing delegates to llama-head-tiers-split.
SLAB_TIERS: dict[str, tuple[int, int]] = {
    # type -> (K_align, bytes_per_16xK_align_block)
    "AIF175_U2":    (512, 1824),
    "AIT2_U2_512":  (512, 2080),
    "AIT3_U2_512":  (512, 3104),
    "AIT4_U2_512":  (512, 4128),
    "AIF25_V3":     (256, 1312),
    "AIF35_V3":     (256, 1824),
}
TIER_NAMES = ["output_tier0", "output_tier1", "output_tier2"]
MAP_NAME = "output_tier_map"


def token_counts(paths: list[str], n_vocab: int) -> np.ndarray:
    counts = np.zeros(n_vocab, dtype=np.int64)
    n = 0
    for p in paths:
        ids = np.array([int(x) for x in re.findall(r"-?\d+", Path(p).read_text())], dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < n_vocab)]
        counts += np.bincount(ids, minlength=n_vocab)[:n_vocab]
        n += len(ids)
    print(f"counts: {n} tokens from {len(paths)} file(s), {int((counts > 0).sum())} of {n_vocab} token ids seen")
    if n == 0:
        sys.exit("no token ids in --counts")
    return counts


def parse_tiers(spec: str, n_vocab: int, head_type: str) -> list[tuple[str, int]]:
    parts = spec.split(",")
    if not 1 <= len(parts) <= 3:
        sys.exit("--tiers: 1 to 3 tiers")
    out, used = [], 0
    for i, p in enumerate(parts):
        name, _, n = p.partition(":")
        name = head_type if name == "same" else name.upper()
        if name != head_type and name not in REQUANT and name not in SLAB_TIERS:
            sys.exit(f"--tiers: {name} is neither the head's type ({head_type}) nor one of {sorted(REQUANT | set(SLAB_TIERS))}")
        if i == len(parts) - 1:
            rows = n_vocab - used
        elif not n:
            sys.exit("--tiers: every tier but the last needs :N")
        else:
            try:
                rows = int(n)
            except ValueError:
                rows = int(float(n) * n_vocab)   # a fraction: 0.25, 1e-1, ...
        if rows <= 0 or used + rows > n_vocab:
            sys.exit(f"--tiers: tier {i} has {rows} rows ({used} of {n_vocab} already used)")
        out.append((name, rows))
        used += rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--counts", nargs="+", required=False, default=[])
    ap.add_argument("--balanced-vocab", action="store_true",
                    help="use balanced non-eval EN+code+common JP+CN vocab priority (delegates to llama-head-tiers-split)")
    ap.add_argument("--native-bin", default="", help="path to llama-head-tiers-split for slab/trellis tiers")
    ap.add_argument("--tiers", required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the tier sizes and bytes, write nothing")
    a = ap.parse_args()
    if not a.counts and not a.balanced_vocab:
        sys.exit("provide --counts <ids...> and/or --balanced-vocab")

    r = gguf.GGUFReader(a.inp)
    arch = r.fields["general.architecture"].contents()
    tensors = {t.name: t for t in r.tensors}
    if "output.weight" not in tensors or MAP_NAME in tensors:
        sys.exit("input needs a single output.weight (and no tiers)")
    head = tensors["output.weight"]
    htype = head.tensor_type
    n_embd = int(head.shape[0])
    unpadded_key = f"{arch}.vocab_size_unpadded"
    n_vocab = int(r.fields[unpadded_key].contents()) if unpadded_key in r.fields else int(head.shape[1])

    tiers = parse_tiers(a.tiers, n_vocab, htype.name)
    uses_slab = any(tname in SLAB_TIERS for tname, _ in tiers)
    src_is_slab = htype.name not in REQUANT and (htype.name.startswith("AI") or htype not in gguf.GGML_QUANT_SIZES)

    for i, (tname, rows) in enumerate(tiers):
        if tname in SLAB_TIERS:
            k_align, _ = SLAB_TIERS[tname]
            if rows % 16 != 0:
                sys.exit(f"--tiers: slab tier {i} ({tname}) requires rows % 16 == 0, got {rows}")
            if n_embd % k_align != 0:
                sys.exit(f"--tiers: slab tier {i} ({tname}) requires n_embd % {k_align} == 0, got {n_embd}")

    def row_bytes(tname: str) -> float:
        if tname in SLAB_TIERS:
            k_align, blk_b = SLAB_TIERS[tname]
            return (n_embd // k_align) * blk_b / 16.0
        bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[tname]]
        return float(n_embd // bs * ts)

    src_bytes = int(round(n_vocab * row_bytes(htype.name))) if (htype.name in SLAB_TIERS or htype in gguf.GGML_QUANT_SIZES) else int(head.data.nbytes)
    tot, at = 0, 0
    for i, (tname, rows) in enumerate(tiers):
        b = int(round(rows * row_bytes(tname)))
        tot += b
        print(f"tier {i}: {tname:11s} rows {at}..{at + rows - 1} ({rows}) {b / 2**20:.1f} MiB"
              f"{' (copied)' if tname == htype.name else ' (slab-trellis)' if tname in SLAB_TIERS else ' (requantized)'}")
        at += rows
    print(f"head: {src_bytes / 2**20:.1f} MiB single {htype.name} (real rows) -> {tot / 2**20:.1f} MiB tiered "
          f"({tot / n_vocab / n_embd * 8:.3f} bpw), map {n_vocab * 4 / 2**20:.2f} MiB, total {(tot + n_vocab * 4) / 2**20:.1f} MiB")
    if a.dry_run:
        return 0

    if uses_slab or src_is_slab or a.balanced_vocab:
        helper = a.native_bin or shutil.which("llama-head-tiers-split")
        if not helper:
            cand = Path(__file__).resolve().parent.parent / "build" / "bin" / "llama-head-tiers-split"
            if cand.is_file():
                helper = str(cand)
        if not helper:
            sys.exit("slab/trellis tiers or --balanced-vocab require llama-head-tiers-split (pass --native-bin <path>)")
        cmd = [helper, a.inp, a.out, "--tiers", a.tiers]
        if a.counts:
            cmd.append("--counts")
            cmd.extend(a.counts)
        if a.balanced_vocab:
            cmd.append("--balanced-vocab")
        return subprocess.call(cmd)

    raw = np.asarray(head.data).reshape(int(head.shape[1]), -1)       # [rows, row bytes] (or elements for F32/F16)
    if raw.shape[0] < n_vocab:
        sys.exit("output.weight has fewer rows than vocab_size_unpadded")
    order = np.argsort(-token_counts(a.counts, n_vocab), kind="stable")   # most frequent first, ties by id
    tmap = np.empty(n_vocab, dtype=np.int32)
    tmap[order] = np.arange(n_vocab, dtype=np.int32)

    w = gguf.GGUFWriter(a.out, arch=arch, use_temp_file=False)
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        if f.name == "general.alignment":
            w.data_alignment = int(f.contents())
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)

    new: list[tuple[str, np.ndarray, gguf.GGMLQuantizationType | None]] = []
    at = 0
    for i, (tname, rows) in enumerate(tiers):
        idx = order[at:at + rows]
        at += rows
        if tname == htype.name:
            data = np.ascontiguousarray(raw[idx])
        else:
            f32 = quants.dequantize(raw[idx], htype).reshape(rows, n_embd).astype(np.float32)
            data = quants.quantize(f32, gguf.GGMLQuantizationType[tname])
        qt = gguf.GGMLQuantizationType[tname]
        new.append((TIER_NAMES[i], data, qt if data.dtype == np.uint8 else None))   # float rows: type from dtype
    new.append((MAP_NAME, tmap, None))

    keep = [t for t in r.tensors if t.name != "output.weight"]
    for t in keep:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name, data, qt in new:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in keep:
        w.write_tensor_data(t.data, tensor_endianess=r.endianess)
    for _, data, _ in new:
        w.write_tensor_data(data)
    w.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
