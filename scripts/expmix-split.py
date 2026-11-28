#!/usr/bin/env python3
"""Split the expert tensors of MoE layers into a hot and a cold bank (EXPMIX, llama-expmix.h).

The banks keep the type of the source tensor; the bytes of each expert are copied unchanged, so a split file runs the
same experts (identity gate). --hot-from takes the hot bank (and its scales) from another file of the same model, e.g.
a quant of another type, so the two banks have two types (the equal-bytes KLD gate).

  expmix-split.py IN.gguf OUT.gguf (--hot HOT.json | --hot-first N) [--layers 6,7,...] [--hot-from HOT.gguf]
                  [--min-free-gib 120]

HOT.json: {"<layer>": [expert ids], ...}; --hot-first N: experts 0..N-1 of every split layer are hot.
Per split layer L the output has blk.L.ffn_gate_up_exps_{hot,cold}.weight, blk.L.ffn_down_exps_{hot,cold}.weight,
their .scale when the source has ffn_*_exps.scale, and the F32 maps blk.L.ffn_exps_hot_map.weight and blk.L.ffn_exps_cold_slot.weight ([n_expert],
slot in the bank or -1). Every other tensor and every key is copied as is. Run the result with LLAMA_INK_EXPMIX=1.
"""
import argparse, json, os, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'gguf-py'))
import gguf  # noqa: E402

PARTS = ('ffn_gate_up_exps', 'ffn_down_exps')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--hot'); ap.add_argument('--hot-first', type=int)
    ap.add_argument('--layers', default='')
    ap.add_argument('--hot-from', default='')
    ap.add_argument('--min-free-gib', type=float, default=120.0)
    a = ap.parse_args()
    if (a.hot is None) == (a.hot_first is None):
        sys.exit('give exactly one of --hot / --hot-first')

    r = gguf.GGUFReader(a.src)
    arch = bytes(r.fields['general.architecture'].parts[r.fields['general.architecture'].data[0]]).decode()
    T = {t.name: t for t in r.tensors}
    H = {t.name: t for t in gguf.GGUFReader(a.hot_from).tensors} if a.hot_from else T
    have = sorted({int(m.group(1)) for n in T for m in [re.match(r'blk\.(\d+)\.ffn_down_exps\.weight$', n)] if m})
    layers = [int(x) for x in a.layers.split(',') if x] or have
    hot_json = json.loads(Path(a.hot).read_text()) if a.hot else None

    split = {}
    for L in layers:
        if L not in have or f'blk.{L}.ffn_gate_up_exps.weight' not in T:
            sys.exit(f'layer {L}: no merged ffn_gate_up_exps / ffn_down_exps')
        n_expert = int(T[f'blk.{L}.ffn_down_exps.weight'].shape[2])
        hot = list(range(a.hot_first)) if hot_json is None else [int(e) for e in hot_json[str(L)]]
        if len(set(hot)) != len(hot) or not all(0 <= e < n_expert for e in hot) or not 0 < len(hot) < n_expert:
            sys.exit(f'layer {L}: bad hot list ({len(hot)} of {n_expert})')
        cold = [e for e in range(n_expert) if e not in set(hot)]
        split[L] = (hot, cold, n_expert)

    out = []  # (name, source tensor, expert index list or None, raw type)
    for t in r.tensors:
        m = re.match(r'blk\.(\d+)\.(\w+)\.(weight|scale)$', t.name)
        if m and int(m.group(1)) in split and m.group(2) in PARTS:
            L = int(m.group(1)); hot, cold, n_expert = split[L]
            if m.group(3) == 'scale':
                out.append((f'blk.{L}.{m.group(2)}_cold.scale', t, cold, t.tensor_type))
                continue
            for side, idx in (('hot', hot), ('cold', cold)):
                src = H.get(t.name) if side == 'hot' else t
                if src is None or [int(x) for x in src.shape] != [int(x) for x in t.shape]:
                    sys.exit(f'{t.name}: missing or of another shape in --hot-from')
                out.append((f'blk.{L}.{m.group(2)}_{side}.weight', src, idx, src.tensor_type))
            hs = H.get(f'blk.{L}.{m.group(2)}.scale')
            if hs is not None:
                if [int(x) for x in hs.shape] != [n_expert]:
                    sys.exit(f'blk.{L}.{m.group(2)}.scale: bad shape in --hot-from')
                out.append((f'blk.{L}.{m.group(2)}_hot.scale', hs, hot, hs.tensor_type))
        else:
            out.append((t.name, t, None, t.tensor_type))
    maps = {}
    for L, (hot, cold, n_expert) in split.items():
        for side, idx in (('hot', hot), ('cold', cold)):
            mp = np.full(n_expert, -1.0, dtype=np.float32)
            mp[idx] = np.arange(len(idx), dtype=np.float32)
            mn = f'blk.{L}.ffn_exps_hot_map.weight' if side == 'hot' else f'blk.{L}.ffn_exps_cold_slot.weight'
            maps[mn] = mp
            out.append((mn, None, None, gguf.GGMLQuantizationType.F32))

    need = sum(maps[n].nbytes if t is None else (t.data.nbytes // t.data.shape[0] * len(idx) if idx is not None else t.data.nbytes)
               for n, t, idx, _ in out)
    st = os.statvfs(Path(a.dst).resolve().parent)
    free = st.f_bavail * st.f_frsize
    if free - need < a.min_free_gib*2**30:
        sys.exit(f'refused: {need/2**30:.1f} GiB to write, {free/2**30:.1f} GiB free, floor {a.min_free_gib} GiB')

    w = gguf.GGUFWriter(a.dst, arch=arch, endianess=r.endianess)
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)

    def data(name, t, idx):
        if t is None:
            return maps[name]
        return t.data if idx is None else np.ascontiguousarray(t.data[idx])  # dim 0 of the data = the expert

    for name, t, idx, ty in out:
        if t is None:
            w.add_tensor_info(name, maps[name].shape, maps[name].dtype, maps[name].nbytes, ty)
            continue
        shape = (len(idx),) + tuple(t.data.shape[1:]) if idx is not None else t.data.shape
        nbytes = t.data.nbytes // t.data.shape[0] * shape[0]
        w.add_tensor_info(name, shape, t.data.dtype, nbytes, ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for name, t, idx, ty in out:
        w.write_tensor_data(data(name, t, idx), tensor_endianess=r.endianess)
    w.close()
    print(f'split {len(split)} layers: ' + ', '.join(f'{L}: {len(h)} hot / {len(c)} cold' for L, (h, c, _) in sorted(split.items())))


if __name__ == '__main__':
    main()
