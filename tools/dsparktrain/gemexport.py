#!/usr/bin/env python3
"""GEMDRAFT byte-exact export for both standard (lm_truth @ H) and full-rank residual fold (lm_truth @ H + delta_fold).
Produces OUT-Q8_0-fold.gguf with the EXACT same 453,522,464 bytes, tensor names, types, shapes, order, and GGUF KVs
as the shipped Inkling-2-Mini-DSpark-Q8_0-fold.gguf, then verifies round-trip identity on every single tensor.
usage: gemexport.py CKPT.pt SHIPPED_Q8_0_FOLD.gguf W0DIR OUT_PREFIX
"""
import hashlib, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dspark as D  # noqa: E402


def copy_kv(r, w):
    G = D.gguf
    w.kv_data[0].clear()
    for f in r.fields.values():
        if f.name.startswith('GGUF.'):
            continue
        vt = f.types[0]
        if vt == G.GGUFValueType.ARRAY:
            st = f.types[-1]
            vals = [bytes(f.parts[i]).decode('utf-8', 'surrogateescape') if st == G.GGUFValueType.STRING else f.parts[i].tolist()[0] for i in f.data]
            w.add_key_value(f.name, vals, vt, sub_type=st)
        elif vt == G.GGUFValueType.STRING:
            w.add_key_value(f.name, bytes(f.parts[f.data[0]]).decode('utf-8', 'surrogateescape'), vt)
        else:
            w.add_key_value(f.name, f.parts[f.data[0]].tolist()[0], vt)


def q8_bytes(x):
    q, d = D.q8_0_quant(x)
    r, c = q.shape
    out = np.empty((r, c // 32, 34), np.uint8)
    out[:, :, :2] = d.numpy().view(np.uint8).reshape(r, c // 32, 2)
    out[:, :, 2:] = q.numpy().view(np.uint8).reshape(r, c // 32, 32)
    return out.reshape(r, c // 32 * 34)


def compute_fold(M, w0, dev):
    fr = D.Frozen(w0, dev)
    H = M[D.H_NAME].float().to(dev)
    b = M['dspark_hidden_out.bias'].float().to(dev)
    Hb = H.to(torch.bfloat16).float()
    has_delta = 'delta_fold' in M
    df = M['delta_fold'].float().to(dev) if has_delta else None
    db = M['delta_fold_b'].float().to(dev) if has_delta else None

    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    P = torch.empty(D.V_PAD, D.RANK, device=dev, dtype=torch.float32)
    c = torch.empty(D.V_PAD, device=dev, dtype=torch.float32)
    try:
        for i in range(0, D.V_PAD, 65536):
            j = min(D.V_PAD, i + 65536)
            L = fr.lm[i:j].float()
            blk = L @ Hb
            cb = L @ b
            if has_delta and i < D.V_UNPAD:
                u = min(j, D.V_UNPAD) - i
                blk[:u] = blk[:u] + df[i:i + u]
                cb[:u] = cb[:u] + db[i:i + u]
            P[i:j] = blk
            c[i:j] = cb
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    amax = float(P.abs().max())
    assert torch.isfinite(P).all() and amax < 65504.0, amax
    return P.half().cpu().numpy(), c.float().cpu().numpy(), has_delta


def main():
    ck, ship_fold, w0, out_prefix = sys.argv[1:5]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    M = torch.load(ck, map_location='cpu', weights_only=True)
    P16, c32, has_delta = compute_fold(M, w0, dev)

    G = D.gguf
    r = G.GGUFReader(ship_fold)
    dst = out_prefix + '-Q8_0-fold.gguf'
    w = G.GGUFWriter(dst, 'x')
    copy_kv(r, w)
    datas = []
    for t in r.tensors:
        td = np.asarray(t.data)
        if t.name == 'dspark_hidden_out.fold':
            a = np.ascontiguousarray(P16)
        elif t.name == 'dspark_hidden_out.fold_bias':
            a = np.ascontiguousarray(c32)
        elif t.name in M:
            x = M[t.name].float().cpu()
            if t.tensor_type == D.Q.Q8_0:
                a = q8_bytes(x.reshape(x.shape[0] if x.dim() > 1 else 1, -1))
            elif t.tensor_type == D.Q.F32:
                a = x.numpy().astype(np.float32)
            else:
                raise SystemExit(f'unexpected type {t.tensor_type} for {t.name}')
            a = np.ascontiguousarray(a).reshape(-1).view(np.uint8).view(td.dtype).reshape(td.shape)
        else:
            raise SystemExit(f'missing tensor {t.name} in ckpt')
        assert a.nbytes == t.n_bytes, (t.name, a.nbytes, t.n_bytes)
        w.add_tensor_info(t.name, list(td.shape), td.dtype, t.n_bytes, raw_dtype=t.tensor_type)
        datas.append(a)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for a in datas:
        w.write_tensor_data(a)
    w.close()

    # Strict byte-exact round-trip verification against shipped file & torch forward
    T = D.load_gguf_tensors(dst)
    ship = D.load_gguf_tensors(ship_fold)
    rep = dict(
        ckpt=ck, out=dst, has_delta_fold=has_delta,
        bytes=os.path.getsize(dst), shipped_bytes=os.path.getsize(ship_fold),
        same_size=(os.path.getsize(dst) == os.path.getsize(ship_fold)),
        same_names_types_order=([(t.name, t.tensor_type) for t in T.values()] == [(t.name, t.tensor_type) for t in ship.values()]),
        same_shapes=all(list(T[n].shape) == list(ship[n].shape) for n in T),
    )
    bad, changed = [], 0
    for n in D.q8_names() + [D.H_NAME]:
        q0, d0 = D.q8_codes(T[n])
        q1, d1 = D.q8_0_quant(M[n].float())
        if not (np.array_equal(q0, q1.numpy()) and np.array_equal(d0.view(np.uint16), d1.numpy().view(np.uint16))):
            bad.append(n)
        changed += int((D.q8_codes(ship[n])[0] != q0).sum())
    for n in D.f32_names():
        if not np.array_equal(D.gguf_f32(T[n]), M[n].float().numpy()):
            bad.append(n)
    P_read = np.asarray(T['dspark_hidden_out.fold'].data).view(np.float16).reshape(P16.shape)
    c_read = D.gguf_f32(T['dspark_hidden_out.fold_bias'])
    if not np.array_equal(P_read.view(np.uint16), P16.view(np.uint16)):
        bad.append('dspark_hidden_out.fold')
    if not np.array_equal(c_read, c32):
        bad.append('dspark_hidden_out.fold_bias')
    rep['tensor_mismatch'] = bad
    rep['q8_codes_changed_vs_shipped'] = changed
    h = hashlib.sha256()
    with open(dst, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    rep['sha256'] = h.hexdigest()
    with open(out_prefix + '-export.json', 'w') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    return 1 if bad or not rep['same_size'] else 0


if __name__ == '__main__':
    sys.exit(main())
