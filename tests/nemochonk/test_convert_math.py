#!/usr/bin/env python3
"""NemoChonk converter checks on synthetic tensors.

The numpy half runs anywhere numpy exists (this host has none for python3.14: use a python with numpy). The torch half
compares conversion/nemochonk.py and conversion/base.py against the numpy references and is skipped without torch.
Run: python3 tests/nemochonk/test_convert_math.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

# ---- references -------------------------------------------------------------------------------------------------------

def e4m3_values():
    """All finite float8_e4m3fn values (nan removed)."""
    vals = []
    for s, e, m in itertools.product((1.0, -1.0), range(16), range(8)):
        if e == 15 and m == 7:
            continue
        vals.append(s * (m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)))
    return np.unique(np.array(vals, dtype=np.float64))


def fp8_round_ref(weight, scale, bs):
    """Nearest e4m3 value (ties to the even mantissa) of weight/scale, times scale."""
    grid = e4m3_values()
    s = np.repeat(scale.astype(np.float64), bs, axis=1)
    x = np.clip(weight.astype(np.float64) / s, -448.0, 448.0)
    idx = np.searchsorted(grid, x)
    lo = grid[np.clip(idx - 1, 0, len(grid) - 1)]
    hi = grid[np.clip(idx, 0, len(grid) - 1)]
    d_lo, d_hi = x - lo, hi - x
    pick_hi = d_hi < d_lo
    tie = d_hi == d_lo
    # tie: the value whose mantissa LSB is 0 (even): compare the integer mantissa position
    def mant_is_even(v):
        a = np.abs(v)
        e = np.floor(np.log2(np.maximum(a, 2.0 ** -9)))
        e = np.maximum(e, -6.0)
        return np.mod(np.round(a / 2.0 ** (e - 3)), 2) == 0
    pick_hi = np.where(tie, mant_is_even(hi), pick_hi)
    return np.where(pick_hi, hi, lo) * s


def reorder_updates_ref(w, heads, upd):
    """rows are (head, update, dim) -> (update, head, dim)."""
    rows = w.shape[0]
    dim = rows // (heads * upd)
    out = np.empty_like(w)
    for h in range(heads):
        for u in range(upd):
            out[(u * heads + h) * dim:(u * heads + h + 1) * dim] = w[(h * upd + u) * dim:(h * upd + u + 1) * dim]
    return out


FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)


def mistral_mxfp4_dequant(packed, scale):
    """packed u8 [rows, cols/2], low nibble = even column; scale u8 e8m0 [rows, cols/32]."""
    lo, hi = packed & 15, packed >> 4
    codes = np.stack((lo, hi), axis=-1).reshape(packed.shape[0], -1)
    vals = FP4[codes].reshape(packed.shape[0], -1, 32)
    return (vals * (2.0 ** (scale.astype(np.float64) - 127))[..., None]).reshape(packed.shape[0], -1)


def ggml_mxfp4_dequant(raw):
    """raw u8 [rows, nblk*17]: e8m0 byte then 16 bytes, low nibble = element j, high nibble = element j + 16."""
    rows = raw.shape[0]
    b = raw.reshape(rows, -1, 17)
    sc = 2.0 ** (b[..., 0].astype(np.float64) - 127)
    qs = b[..., 1:]
    lo, hi = FP4[qs & 15], FP4[qs >> 4]
    return (np.concatenate((lo, hi), axis=-1) * sc[..., None]).reshape(rows, -1)


def repack_ref(packed, scale):
    rows, pc = packed.shape
    nb = pc * 2 // 32
    src = packed.reshape(rows, nb, 16)
    lo, hi = src & 15, src >> 4
    vals = np.stack((lo, hi), axis=-1).reshape(rows, nb, 32)
    qs = vals[:, :, :16] | (vals[:, :, 16:] << 4)
    return np.concatenate((scale.reshape(rows, nb, 1), qs.astype(np.uint8)), axis=-1).reshape(rows, nb * 17)

# ---- numpy checks -----------------------------------------------------------------------------------------------------

def check_fp8_grid():
    rng = np.random.default_rng(0)
    scale = 2.0 ** rng.integers(-12, -3, size=(8, 4)).astype(np.float64)
    w = (rng.standard_normal((8, 128)) * 0.02).astype(np.float32)
    r = fp8_round_ref(w, scale, 32)
    assert np.array_equal(fp8_round_ref(r.astype(np.float32), scale, 32), r), "rounding must be idempotent"
    # every rounded value is representable in bf16 (3 mantissa bits)
    bf = (r.astype(np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)
    assert np.array_equal(bf.astype(np.float64), r), "e4m3 x 2^k values must be exact in bf16"
    # nearest: error at most half a step of the local binade
    s = np.repeat(scale, 32, axis=1)
    x = np.clip(w / s, -448, 448)
    step = 2.0 ** (np.maximum(np.floor(np.log2(np.maximum(np.abs(x), 1e-30))), -6) - 3)
    assert np.all(np.abs(r / s - x) <= step / 2 + 1e-12)
    print("fp8 grid: ok")


def check_reorder():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((24 * 3 * 4, 5)).astype(np.float32)
    a = reorder_updates_ref(w, 24, 3)
    # torch form used by the converter: reshape(h, u, -1, in).transpose(0, 1).reshape_as
    b = w.reshape(24, 3, -1, 5).transpose(1, 0, 2, 3).reshape(w.shape)
    assert np.array_equal(a, b)
    print("update reorder: ok")


def check_mxfp4():
    rng = np.random.default_rng(2)
    packed = rng.integers(0, 256, size=(6, 384), dtype=np.uint8)
    scale = rng.integers(100, 140, size=(6, 24), dtype=np.uint8)
    d0 = mistral_mxfp4_dequant(packed, scale)
    d1 = ggml_mxfp4_dequant(repack_ref(packed, scale))
    assert np.array_equal(d0, d1), "repack must preserve every weight"
    print("mxfp4 repack (768 columns): ok")

# ---- torch half: the converter against the references ------------------------------------------------------------------

def check_converter():
    try:
        import torch
    except ImportError:
        print("torch not installed: the PRODUCTION CONVERTER WAS NOT TESTED (numpy references only)")
        return False
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "gguf-py"))
    from conversion.nemochonk import NemoChonkModel
    from conversion.base import ModelBase
    rng = np.random.default_rng(3)
    scale = 2.0 ** rng.integers(-12, -3, size=(8, 4)).astype(np.float64)
    w = (rng.standard_normal((8, 128)) * 0.02).astype(np.float32)
    got = NemoChonkModel._fp8_round(torch.from_numpy(w).bfloat16(), torch.from_numpy(scale).float(), 32).numpy()
    ref = fp8_round_ref(torch.from_numpy(w).bfloat16().float().numpy(), scale, 32)
    assert np.array_equal(got.astype(np.float64), ref), "converter fp8 rounding differs from the reference"
    obj = object.__new__(NemoChonkModel)
    obj.hparams = {"gdp": {"n_qk_heads": 24, "num_householder": 3}}
    x = rng.standard_normal((24 * 3 * 4, 5)).astype(np.float32)
    assert np.array_equal(obj._reorder_updates(torch.from_numpy(x)).numpy(), reorder_updates_ref(x, 24, 3))
    packed = rng.integers(0, 256, size=(6, 384), dtype=np.uint8)
    scale8 = rng.integers(100, 140, size=(6, 24), dtype=np.uint8)
    out = ModelBase.repack_mxfp4_blocks(torch.from_numpy(packed), torch.from_numpy(scale8))
    assert np.array_equal(out, repack_ref(packed, scale8))
    print("converter vs reference: ok")
    return True


if __name__ == "__main__":
    check_fp8_grid()
    check_reorder()
    check_mxfp4()
    converter_checked = check_converter()
    if not converter_checked and "--allow-no-torch" not in sys.argv:
        print("FAIL: converter not validated (needs torch; --allow-no-torch accepts the numpy half only)")
        sys.exit(1)
    print("numpy references pass; converter " + ("validated" if converter_checked else "NOT validated"))
