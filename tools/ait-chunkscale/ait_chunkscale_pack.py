#!/usr/bin/env python3
"""ait-chunkscale cut extractor + byte inventory (read-only on both GGUFs; writes only to OUT_DIR).

For every AITk_U tensor of an AIT_U GGUF (e.g. the S34d small-card file) this prints the exact scale-byte cost under the
shipped per-unit rule (one fp16 per row per 128 K) and under the chunk rule (one fp16 per row per block of 4-5 units,
ait-chunkscale.cpp scale_blocks), and the total saving. With --cuts it also samples row slabs of a few tensors into
OUT_DIR for llama-ait-chunkscale: truth rows (f32, from the BF16 truth file times the per-expert .scale that the AIT_U
file folded into its row scales) and the AIT_U file's own slab bytes for the same rows.

usage: ait_chunkscale_pack.py AIT_U.gguf [--truth TRUTH.gguf --out OUT_DIR --per-group 3 --experts 7,93 --rows 64]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gguf-py'))
import gguf  # noqa: E402

AIT_U = {116: 3, 117: 4}   # GGML_TYPE_AIT3_U, GGML_TYPE_AIT4_U (existing types; no new type is used)


def unit_bytes(k):
    return 32 + 16 * 16 * k


def blocks(K, rule):
    n = K // 128
    if rule == 'unit':
        return [1] * n
    nb = (n + 4) // 5
    return [n // nb + (1 if i < n % nb else 0) for i in range(nb)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ait')
    ap.add_argument('--truth')
    ap.add_argument('--out')
    ap.add_argument('--per-group', type=int, default=3)   # tensors per (k, down|gate_up)
    ap.add_argument('--experts', default='7,93')
    ap.add_argument('--rows', type=int, default=64)
    a = ap.parse_args()

    r = gguf.GGUFReader(a.ait)
    ait = [t for t in r.tensors if int(t.tensor_type) in AIT_U]
    tot_u = tot_c = tot_file = 0
    for t in ait:
        K, M = int(t.shape[0]), int(t.shape[1])
        E = int(t.shape[2]) if len(t.shape) > 2 else 1
        k = AIT_U[int(t.tensor_type)]
        slabs = E * M // 16
        su, sc = 32 * len(blocks(K, 'unit')), 32 * len(blocks(K, 'chunk'))
        assert t.n_bytes == slabs * (K // 128) * unit_bytes(k), t.name
        tot_u += slabs * su
        tot_c += slabs * sc
        tot_file += t.n_bytes
        print(f'INV {t.name} k={k} K={K} M={M} E={E} blocks={blocks(K, "chunk")} scale_bytes unit {slabs * su} '
              f'chunk {slabs * sc} save {slabs * (su - sc)} bpw {8 * (t.n_bytes) / (K * M * E):.5f} -> '
              f'{8 * (t.n_bytes - slabs * (su - sc)) / (K * M * E):.5f}')
    fsize = os.path.getsize(a.ait)
    print(f'INVSUM tensors {len(ait)} ait_bytes {tot_file} scale_bytes unit {tot_u} chunk {tot_c} save {tot_u - tot_c} '
          f'({(tot_u - tot_c) / 1e9:.4f} GB, {(tot_u - tot_c) / 2**30:.4f} GiB); file {fsize} -> {fsize - (tot_u - tot_c)} '
          f'(x{(fsize - (tot_u - tot_c)) / fsize:.4f}); ait part x{(tot_file - (tot_u - tot_c)) / tot_file:.4f}')

    if not a.out:
        return
    assert a.truth, '--truth needed with --out'
    os.makedirs(a.out, exist_ok=True)
    tr = gguf.GGUFReader(a.truth)
    tby = {t.name: t for t in tr.tensors}
    experts = [int(x) for x in a.experts.split(',')]
    pick = []
    for typ in sorted(AIT_U):
        for down in (True, False):
            ts = [t for t in ait if int(t.tensor_type) == typ and ('down' in t.name) == down]
            step = max(1, len(ts) // a.per_group)
            pick += ts[::step][:a.per_group]
    lines = ['# tag k K rows truth.f32 ship.bin']
    for t in pick:
        K, M = int(t.shape[0]), int(t.shape[1])
        k = AIT_U[int(t.tensor_type)]
        tt = tby[t.name]
        assert [int(x) for x in tt.shape] == [int(x) for x in t.shape], (t.name, tt.shape, t.shape)
        assert int(tt.tensor_type) == int(gguf.GGMLQuantizationType.BF16), (t.name, tt.tensor_type)
        sc = tby.get(t.name[:-len('.weight')] + '.scale')
        svec = np.asarray(sc.data, dtype=np.float32).reshape(-1) if sc is not None else None
        ship = np.asarray(t.data)
        truth = np.asarray(tt.data).view(np.uint16)                     # gguf-py hands BF16 out as raw bytes
        assert truth.shape[-1] == K, (t.name, truth.shape)
        slab_b = (K // 128) * unit_bytes(k)
        for e in experts:
            r0 = ((e * 37) % (M // 16 - a.rows // 16 + 1)) * 16          # 16-aligned, varies per expert
            w = (truth[e, r0:r0 + a.rows, :].astype(np.uint32) << 16).view(np.float32)
            if svec is not None:
                w = w * svec[e]
            raw = ship[e].reshape(-1)[(r0 // 16) * slab_b:(r0 // 16 + a.rows // 16) * slab_b]
            tag = f'{t.name.replace(".weight", "")}.e{e}.r{r0}'
            np.ascontiguousarray(w, dtype=np.float32).tofile(os.path.join(a.out, tag + '.f32'))
            np.ascontiguousarray(raw).tofile(os.path.join(a.out, tag + '.bin'))
            lines.append(f'{tag} {k} {K} {a.rows} {tag}.f32 {tag}.bin')
            print('CUT', tag, 'k', k, 'K', K, 'rows', a.rows, 'scale', None if svec is None else float(svec[e]))
    with open(os.path.join(a.out, 'manifest.tsv'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('PACK', a.out, len(lines) - 1, 'cuts')


if __name__ == '__main__':
    main()
