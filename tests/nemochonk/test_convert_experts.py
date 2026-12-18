#!/usr/bin/env python3
"""NemoChonk expert path through the REAL converter code, tiny MXFP4 expert set with known bytes (needs torch).

Builds a 5-block pattern whose source layer numbers differ from the output block numbers (source `layers.N` is the index of
the MIXER character of the pattern, the E that follows has no index of its own), gives every (layer, expert, matrix) its own
random bytes, runs NemoChonkModel.prepare_tensors and compares the bytes written for ffn_up_exps / ffn_down_exps with an
independent numpy repack: [e8m0 scale][qs], qs[j] = element j | element j+16 << 4, source byte k = element 2k (low), 2k+1 (high).
Also pins the block mapping: source layers.3 -> blk.2, source layers.6 -> blk.4 (NOT blk.3 / blk.6).
Run: python3 tests/nemochonk/test_convert_experts.py
"""
import re
import sys
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "gguf-py"))

try:
    import torch
except ImportError:
    print("SKIP: torch not installed (the converter cannot be imported); run where the conversion runs")
    sys.exit(2)

from conversion.base import TextModel  # noqa: E402
from conversion.nemochonk import NemoChonkModel  # noqa: E402
import gguf  # noqa: E402

PATTERN = "M-M*EM*E"
N_EXPERT = 4
HEADS, UPD = 2, 3


def expected_block(packed, scale):
    rows, pc = packed.shape
    nb = pc * 2 // 32
    out = np.zeros((rows, nb, 17), dtype=np.uint8)
    for r in range(rows):
        for b in range(nb):
            el = []
            for k in range(16):
                byte = int(packed[r, b * 16 + k])
                el += [byte & 15, byte >> 4]  # element 2k, 2k+1 of this block
            out[r, b, 0] = scale[r, b]
            for j in range(16):
                out[r, b, 1 + j] = el[j] | (el[j + 16] << 4)
    return out.reshape(rows, nb * 17)


class Writer:
    def __init__(self):
        self.tensors = {}

    def add_tensor(self, name, data, raw_shape=None, raw_dtype=None):
        self.tensors[name] = (data, raw_dtype)


def main():
    blocks = re.findall(r"[M*][-E]?", PATTERN)
    assert blocks == ["M-", "M", "*E", "M", "*E"], blocks
    char_to_block = [b for b, bl in enumerate(blocks) for _ in bl]
    mixer_idx = [i for i, c in enumerate(PATTERN) if c in "M*"]
    expert_layers = [i for i in mixer_idx if PATTERN[i] == "*"]  # '*E' blocks carry experts at the mixer index
    assert expert_layers == [3, 6]

    rng = np.random.default_rng(7)
    src = {}   # source name -> numpy
    truth = {}  # (source layer, expert, proj) -> (packed, scale)
    for layer in expert_layers:
        for e in range(N_EXPERT):
            for proj, (rows, cols) in (("w1", (64, 64)), ("w2", (32, 256))):
                packed = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
                scale = rng.integers(118, 124, size=(rows, cols // 32), dtype=np.uint8)
                truth[(layer, e, proj)] = (packed, scale)
                src[f"layers.{layer}.experts.{e}.{proj}.weight"] = packed
                src[f"layers.{layer}.experts.{e}.{proj}.weight_scale"] = scale
    for layer in mixer_idx:
        if PATTERN[layer] == "M":
            for p, rows in (("q", HEADS * 4), ("k", HEADS * UPD * 4), ("v", HEADS * UPD * 2)):
                src[f"layers.{layer}.attention.{p}_conv1d.weight"] = rng.standard_normal((rows, 4)).astype(np.float32)

    m = object.__new__(NemoChonkModel)
    m.blocks = blocks
    m.n_trunk = len(blocks)
    m.mtp_only = False
    m.block_count = len(blocks)
    m.hparams = {"moe": {"num_experts": N_EXPERT}, "gdp": {"n_qk_heads": HEADS, "num_householder": UPD}}
    m.gguf_writer = Writer()
    # the sublayer-index pattern characters stand in for hybrid_layer_pattern: block_ids is built from m.blocks as in production
    m.model_tensors = {k: (lambda v=v: torch.from_numpy(v.copy())) for k, v in src.items()}
    with mock.patch.object(TextModel, "prepare_tensors", lambda self: None):
        NemoChonkModel.prepare_tensors(m)

    got = m.gguf_writer.tensors
    checked = 0
    for layer in expert_layers:
        blk = char_to_block[layer]
        assert blk == {3: 2, 6: 4}[layer]
        for proj, kind in (("w1", "ffn_up_exps"), ("w2", "ffn_down_exps")):
            name = f"blk.{blk}.{kind}.weight"
            assert name in got, f"missing {name}; have {sorted(got)}"
            data, dtype = got[name]
            assert dtype == gguf.GGMLQuantizationType.MXFP4
            arr = gguf.LazyNumpyTensor.to_eager(data) if hasattr(data, "_meta") else np.asarray(data)
            for e in range(N_EXPERT):
                packed, scale = truth[(layer, e, proj)]
                want = expected_block(packed, scale)
                assert np.array_equal(arr[e], want), f"{name} expert {e}: bytes differ from the source layer {layer} repack"
                checked += 1
    for wrong in ("blk.3.ffn_up_exps.weight", "blk.6.ffn_up_exps.weight"):
        assert wrong not in got, f"{wrong} must not exist (source layer numbers are not block numbers)"
    print(f"expert bytes exact: {checked} matrices ok; source layers.3 -> blk.2, layers.6 -> blk.4")
    print("ALL PASS")


if __name__ == "__main__":
    main()
