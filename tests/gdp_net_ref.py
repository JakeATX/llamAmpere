#!/usr/bin/env python3
"""M5-GDP: check the fused three-update GDP maths against a direct transcription of the upstream graph.
Pure python (this host has no numpy and no pip); float64; a few seconds. Run: python3 -I tests/gdp_net_ref.py

Reference = refs/pr/35028:src/models/nemochonk.cpp build_gdp (lines 352-403). It runs ggml_gated_delta_net over t*r
"tokens" with a padded 128x128 state: value padded 64 -> 128 with zeros (line 388), q padded on the LEFT of the
update axis so only update r-1 has a real q (384), g padded on the right so only update 0 has a decay and the others
have g = 0 (385). ggml_gated_delta_net per step (ggml-cpu/ops.cpp, ggml_compute_forward_gated_delta_net_one_chunk):
  S *= exp(g); delta = (v - S^T k) * beta; S += k delta^T; out = S^T q / sqrt(128).
State is stored as a list of columns (one per value dim j), each a list over the key dim i, like the C code (row j
of the transposed matrix is contiguous).
"""
import math, random
from operator import mul

def dot(a, b): return sum(map(mul, a, b))

def ref_padded(q, k, v, beta, g, S0, D, DV, R):
    """Direct transcription. q [T][D]; k [T][R][D]; v [T][R][DV]; beta [T][R]; g [T]; S0 = DV columns of D."""
    T = len(q); scale = 1.0 / math.sqrt(D)
    S = [list(c) for c in S0] + [[0.0] * D for _ in range(D - DV)]       # padded square state, extra columns zero
    out, snaps = [], []
    for t in range(T):
        for r in range(R):
            gg = g[t] if r == 0 else 0.0                                   # decay only on the first update
            qq = q[t] if r == R - 1 else [0.0] * D                         # q only on the last update
            vv = list(v[t][r]) + [0.0] * (D - DV)                          # value padded with zeros
            e = math.exp(gg)
            for j in range(D):
                S[j] = [x * e for x in S[j]]
            kk = k[t][r]
            for j in range(D):
                dj = (vv[j] - dot(S[j], kk)) * beta[t][r]
                S[j] = [x + a * dj for x, a in zip(S[j], kk)]
            if r == R - 1:
                out.append([dot(S[j], qq) * scale for j in range(DV)])
        snaps.append([list(c) for c in S[:DV]])
    assert all(x == 0.0 for c in S[DV:] for x in c), "pad columns must stay exactly zero"
    return out, [list(c) for c in S[:DV]], snaps

def seq3(q, k, v, beta, g, S0, D, DV, R):
    """Sequential R updates on the true D x DV state, decay folded into update 0 (as the CUDA kernel does)."""
    scale = 1.0 / math.sqrt(D); S = [list(c) for c in S0]; out, snaps = [], []
    for t in range(len(q)):
        for r in range(R):
            e = math.exp(g[t]) if r == 0 else 1.0
            kk = k[t][r]
            for j in range(DV):
                dj = (v[t][r][j] - e * dot(S[j], kk)) * beta[t][r]
                S[j] = [e * x + a * dj for x, a in zip(S[j], kk)]
        out.append([dot(S[j], q[t]) * scale for j in range(DV)]); snaps.append([list(c) for c in S])
    return out, S, snaps

def rank3(q, k, v, beta, g, S0, D, DV, R):
    """One rank-R update per token: u_a = beta_a (v_a - Dg S0^T k_a - sum_{b<a} (k_b.k_a) u_b); S = Dg S0 + sum_a k_a u_a^T;
    out = scale (Dg S0^T q + sum_a (k_a.q) u_a): the output needs S0 only, no second pass over the new state."""
    scale = 1.0 / math.sqrt(D); S = [list(c) for c in S0]; out, snaps = [], []
    for t in range(len(q)):
        Dg = math.exp(g[t]); ks = k[t]
        kv = [[dot(S[j], ks[a]) for j in range(DV)] for a in range(R)]
        qs = [dot(S[j], q[t]) for j in range(DV)]
        G = [[dot(ks[b], ks[a]) for a in range(R)] for b in range(R)]       # G[b][a] = k_b . k_a
        kq = [dot(ks[a], q[t]) for a in range(R)]
        u = []
        for a in range(R):
            ua = []
            for j in range(DV):
                acc = v[t][a][j] - Dg * kv[a][j]
                for b in range(a):
                    acc -= G[b][a] * u[b][j]
                ua.append(acc * beta[t][a])
            u.append(ua)
        out.append([(Dg * qs[j] + sum(kq[a] * u[a][j] for a in range(R))) * scale for j in range(DV)])
        for j in range(DV):
            c = [Dg * x for x in S[j]]
            for a in range(R):
                c = [x + y * u[a][j] for x, y in zip(c, ks[a])]
            S[j] = c
        snaps.append([list(c) for c in S])
    return out, S, snaps

def unit(rng, n):
    x = [rng.gauss(0, 1) for _ in range(n)]; s = math.sqrt(sum(a * a for a in x)); return [a / s for a in x]

def make(rng, T, D, DV, R):
    q = [unit(rng, D) for _ in range(T)]
    k = [[unit(rng, D) for _ in range(R)] for _ in range(T)]
    v = [[[rng.gauss(0, 1) for _ in range(DV)] for _ in range(R)] for _ in range(T)]
    beta = [[rng.uniform(0.05, 0.98) for _ in range(R)] for _ in range(T)]
    g = [-math.log1p(math.exp(rng.gauss(0, 1))) * rng.uniform(0.01, 2.0) for _ in range(T)]   # softplus * A, A < 0
    S0 = [[0.3 * rng.gauss(0, 1) for _ in range(D)] for _ in range(DV)]
    return q, k, v, beta, g, S0

def err(a, b):
    fa = [x for r in a for x in (r if isinstance(r[0], float) else [y for c in r for y in c])]
    fb = [x for r in b for x in (r if isinstance(r[0], float) else [y for c in r for y in c])]
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(fa, fb)) / max(sum(y * y for y in fb), 1e-300))

def snaperr(sa, sb): return max(err(a, b) for a, b in zip(sa, sb))

def run(name, fn, T, D, DV, R, rng, split=None):
    q, k, v, beta, g, S0 = make(rng, T, D, DV, R)
    ro, rS, rsn = ref_padded(q, k, v, beta, g, S0, D, DV, R)
    if split is None:
        o, S, sn = fn(q, k, v, beta, g, S0, D, DV, R)
    else:                                                                   # split a batch in two, carry the state across
        o1, S1, sn1 = fn(q[:split], k[:split], v[:split], beta[:split], g[:split], S0, D, DV, R)
        o2, S, sn2 = fn(q[split:], k[split:], v[split:], beta[split:], g[split:], S1, D, DV, R)
        o, sn = o1 + o2, sn1 + sn2
    e = (err(o, ro), err(S, rS), snaperr(sn, rsn)); ok = max(e) < 1e-11
    print(f"{'PASS' if ok else 'FAIL'} {name:5s} D={D} DV={DV} R={R} T={T:3d} split={split}: out {e[0]:.1e} state {e[1]:.1e} snaps {e[2]:.1e}")
    return ok

def main():
    rng = random.Random(20261217); ok = True
    for name, fn in (("seq3", seq3), ("rank3", rank3)):
        for T, split in ((1, None), (2, None), (5, 2), (8, None), (13, 6)):      # the real shape: 128 x 64, 3 updates
            ok &= run(name, fn, T, 128, 64, 3, rng, split)
        for T, split in ((300, 123), (301, None)):                              # long runs on a small shape
            ok &= run(name, fn, T, 16, 8, 3, rng, split)
        ok &= run(name, fn, 9, 16, 8, 1, rng) and run(name, fn, 9, 16, 8, 4, rng)   # R = 1 is the plain delta rule
    # sequences of different lengths: each sequence is its own recurrence; a shorter one just stops (state frozen)
    for L in (7, 3, 1, 11):
        a = make(rng, L, 16, 8, 3); ro, rS, _ = ref_padded(*a, 16, 8, 3)
        for fn in (seq3, rank3):
            o, S, _ = fn(*a, 16, 8, 3); ok &= err(o, ro) < 1e-11 and err(S, rS) < 1e-11
    print("different-length sequences (independent recurrences):", "PASS" if ok else "FAIL")
    print("ALL PASS" if ok else "FAILED"); return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
