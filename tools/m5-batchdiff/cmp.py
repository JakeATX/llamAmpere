#!/usr/bin/env python3
# usage: cmp.py base.bin other.bin  -> per layer: max/mean relative diff of l_out, router id flips + near-tie margins
import sys, struct, numpy as np
def load(p):
    d = {}
    f = open(p, 'rb')
    while True:
        h = f.read(64)
        if len(h) < 64: break
        name = h.split(b'\0')[0].decode()
        t, n0, n1, n2, n3, nb = struct.unpack('6i', f.read(24))
        raw = f.read(nb)
        dt = {0: np.float32, 1: np.float16, 26: np.int32}.get(t)
        if dt is None: continue  # types seen: f32=0, i32=26
        a = np.frombuffer(raw, dtype=dt).reshape(n1 and (n3 or 1, n2 or 1, n1, n0))
        d.setdefault(name, []).append(a.reshape(-1, n0) if name.startswith('ffn') else a.reshape(n1 * n2 * n3, n0))
    return {k: np.concatenate(v, 0) for k, v in d.items()}
a, b = load(sys.argv[1]), load(sys.argv[2])
layers = sorted({int(k.split('-')[1]) for k in a if k.startswith('l_out-')})
print("layer  l_out max_rel   mean_rel | router rows with id-set flip / rows | near-tie (margin k10-k11 of flipped rows, median)")
for L in layers:
    x, y = a.get(f'l_out-{L}'), b.get(f'l_out-{L}')
    if x is None or y is None or x.shape != y.shape: print(L, 'shape mismatch'); continue
    den = np.abs(x).max() + 1e-12
    r = np.abs(x - y)
    line = f"{L:3d}  {r.max()/den:.3e}  {r.mean()/den:.3e}"
    tk0, tk1 = a.get(f'ffn_moe_topk-{L}'), b.get(f'ffn_moe_topk-{L}')
    if tk0 is not None and tk1 is not None and tk0.shape == tk1.shape:
        flips = [i for i in range(len(tk0)) if set(tk0[i]) != set(tk1[i])]
        s = a.get(f'ffn_moe_probs_biased-{L}')
        marg = ''
        if s is not None and len(flips):
            m = []
            for i in flips:
                v = np.sort(s[i])[::-1]; m.append(v[9] - v[10])
            marg = f"median margin {np.median(m):.2e} (all-rows median {np.median([np.sort(s[i])[::-1][9]-np.sort(s[i])[::-1][10] for i in range(len(s))]):.2e})"
        line += f" | flips {len(flips)}/{len(tk0)} {marg}"
    print(line)
