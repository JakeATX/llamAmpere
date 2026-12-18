#!/usr/bin/env python3
# usage: cmp1.py b1.bin b4.bin  (both dumped with M5BD_LAYER=L, M5BD_N=4 for b4 / 1 for b1): first-token slice of every layer-L tensor, in graph order
import sys, struct, numpy as np
def load(p):
    out = []; f = open(p, 'rb')
    while True:
        h = f.read(64)
        if len(h) < 64: break
        name = h.split(b'\0')[0].decode(); t, n0, n1, n2, n3, nb = struct.unpack('6i', f.read(24)); raw = f.read(nb)
        dt = {0: np.float32, 1: np.float16, 26: np.int32}.get(t)
        out.append((name, (n0, n1, n2, n3), None if dt is None else np.frombuffer(raw, dtype=dt).reshape(n3, n2, n1, n0)))
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
seen = {}
bb = {}
for n, ne, d in b: bb.setdefault(n, []).append((ne, d))
cnt = {}
print("tensor (graph order)                 shape b1 -> b4          max|diff|/max|ref|   mean|diff|/max|ref|")
for n, ne1, d1 in a:
    k = cnt.get(n, 0); cnt[n] = k + 1
    if n not in bb or k >= len(bb[n]) or d1 is None: continue
    ne4, d4 = bb[n][k]
    if d4 is None: continue
    ax = [i for i in range(4) if ne1[i] != ne4[i] and ne1[i] == 1 and ne4[i] == 4]
    if ne1 == ne4: x4 = d4
    elif len(ax) == 1:
        arr_ax = 3 - ax[0]; x4 = np.take(d4, [0], axis=arr_ax)
    else: print(f"{n:32s} {ne1} -> {ne4} (axis unclear)"); continue
    x1 = d1
    if x1.shape != x4.shape: print(f"{n:32s} {ne1} -> {ne4} shape mismatch"); continue
    den = np.abs(x1).max() + 1e-30; r = np.abs(x1.astype(np.float64) - x4)
    print(f"{n:32s} {str(ne1):22s}->{str(ne4):22s} {r.max()/den:.3e}  {r.mean()/den:.3e}")
