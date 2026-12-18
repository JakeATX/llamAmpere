#!/usr/bin/env python3
"""Reference mirror of tools/amp-quant/amp_m5_tiers.cpp (MXFP4 -> NVFP4 repack) plus self-test.
Block layouts and scale arithmetic are copied from ggml-common.h / ggml-quants.c in this tree.
The C++ is UNCOMPILED; this mirror is what was actually run. Pure Python, no GPU, no model.
"""
import math, random, sys

KV = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]  # doubled E2M1 table


def ue4m3(x):
    u = 0 if x == 0x7F else (x & 0x7F)
    return u * 2.0 ** -10 if u < 8 else (1 + (u & 7) / 8) * 2.0 ** ((u >> 3) - 8)


def pow2_code(p, sub=True):
    if -7 <= p <= 7: return (p + 8) << 3
    if sub and p in (-8, -9, -10): return {-8: 4, -9: 2, -10: 1}[p]
    return -1


def mx_dequant_block(blk):
    d = 2.0 ** (blk[0] - 128)  # E8M0 half-scale convention: kvalues doubled
    out = [0.0] * 32
    for j in range(16):
        out[j] = KV[blk[1 + j] & 15] * d
        out[j + 16] = KV[blk[1 + j] >> 4] * d
    return out


def nv_dequant_block(blk):
    out = [0.0] * 64
    for s in range(4):
        d = ue4m3(blk[s])
        for j in range(8):
            b = blk[4 + s * 8 + j]
            out[s * 16 + j] = KV[b & 15] * d
            out[s * 16 + j + 8] = KV[b >> 4] * d
    return out


def live(blk): return any(blk[1 + j] & 0x77 for j in range(16))


def analyze(mx_blocks, mode_pow2, sub=True):
    lo, hi = (-10 if sub else -7), 7
    ps = [b[0] - 128 for b in mx_blocks if live(b)]
    if not ps: return dict(t=0, exact=True, flushed=0, sat=0)
    pmin, pmax = min(ps), max(ps)
    if not mode_pow2: t = 0
    elif pmin >= lo and pmax <= hi: t = 0
    elif pmax - pmin <= hi - lo:
        tmin, tmax = lo - pmin, hi - pmax
        t = tmin if tmin > 0 else (tmax if tmax < 0 else 0)
    else: t = (hi - 3) - pmax
    flushed = sum(1 for p in ps if p + t < lo)
    sat = sum(1 for p in ps if p + t > hi)
    return dict(t=t, exact=(flushed == 0 and sat == 0), flushed=flushed, sat=sat, spread=pmax - pmin)


def repack(mx_blocks, mode_pow2, sub=True):
    """mx_blocks: list of 17-byte lists (even count). Returns (nv_blocks, report)."""
    rep = analyze(mx_blocks, mode_pow2, sub)
    lo, hi = (-10 if sub else -7), 7
    out = []
    for nb in range(len(mx_blocks) // 2):
        blk = [0] * 36
        for h in range(2):
            b = mx_blocks[2 * nb + h]
            el = [0] * 32
            for j in range(16):
                el[j] = b[1 + j] & 15; el[j + 16] = b[1 + j] >> 4
            code = 0
            if live(b):
                pp = (b[0] - 128) + rep["t"]
                if pp < lo: code = 0; el = [0] * 32
                elif pp > hi: code = pow2_code(hi, sub)
                else: code = pow2_code(pp, sub)
            for s in range(2):
                sub_i = 2 * h + s
                blk[sub_i] = code
                for j in range(8):
                    blk[4 + sub_i * 8 + j] = el[s * 16 + j] | (el[s * 16 + j + 8] << 4)
        out.append(blk)
    return out, rep


def rand_block(rnd, p):
    return [p + 128] + [rnd.randrange(256) for _ in range(16)]


def selftest():
    rnd = random.Random(3)
    # 1. exact case, shift 0: scales inside the window
    mx = [rand_block(rnd, rnd.randint(-10, 7)) for _ in range(64)]
    nv, rep = repack(mx, mode_pow2=False)
    assert rep["exact"] and rep["t"] == 0
    for i in range(32):
        a = mx_dequant_block(mx[2 * i]) + mx_dequant_block(mx[2 * i + 1])
        assert a == nv_dequant_block(nv[i]), "exact repack must dequantise to identical floats"
    # 2. scales far below the window, spread <= 17: exact with a per-expert pow2 shift, and NOT exact without
    mx = [rand_block(rnd, rnd.randint(-30, -14)) for _ in range(64)]
    _, rep0 = repack(mx, mode_pow2=False)
    nv, rep1 = repack(mx, mode_pow2=True)
    assert not rep0["exact"] and rep0["flushed"] > 0
    assert rep1["exact"] and rep1["t"] != 0
    for i in range(32):
        a = mx_dequant_block(mx[2 * i]) + mx_dequant_block(mx[2 * i + 1])
        b = nv_dequant_block(nv[i])
        assert all(abs(x * 2.0 ** rep1["t"] - y) <= 1e-30 * max(1, abs(y)) and x * 2.0 ** rep1["t"] == y for x, y in zip(a, b))
    # 3. spread 22 > 17: reported as inexact, flushed blocks are zero, count matches
    mx = [rand_block(rnd, p) for p in [-5] * 8 + [-27] * 8]
    nv, rep2 = repack(mx, mode_pow2=True)
    assert not rep2["exact"] and rep2["flushed"] == 8 and rep2["sat"] == 0
    assert all(all(v == 0 for v in nv_dequant_block(b)) for b in nv[4:])
    # 4. all-zero nibbles with any scale is exact (dead blocks)
    mx = [[200] + [0] * 16, [3] + [0] * 16]
    nv, rep3 = repack(mx, mode_pow2=False)
    assert rep3["exact"] and nv_dequant_block(nv[0]) == [0.0] * 64
    # 5. scale-code facts
    assert ue4m3(pow2_code(7)) == 128.0 and ue4m3(pow2_code(-7)) == 2.0 ** -7 and ue4m3(pow2_code(-10)) == 2.0 ** -10
    assert pow2_code(8) == -1 and pow2_code(-11) == -1 and pow2_code(-8, sub=False) == -1
    print("m5_repack_ref self-test PASS: exact identity when in window, pow2 shift rescues spread<=17, wide spread reported inexact, dead blocks exact")


if __name__ == "__main__":
    selftest()
