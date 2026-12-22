#!/usr/bin/env python3
"""flag_kld.py OUT: verdict for BD3-NANO-FPMV-KLD. Per-token KLD to one reference, flag off (A), on (B), off again (A2).
delta = mean(B - A) over the same tokens; its 95% range comes from a block bootstrap (64 tokens in a row stay together).
A set decides only if its flag-off repeat is steady (|mean(A2 - A)| <= 0.00001). Bar 0.0001 (Jake: whole-model KLD delta)."""
import array, random, re, statistics as st, sys
O = sys.argv[1]; BAR = 0.0001


def load(n):
    a = array.array('f'); a.frombytes(open(f'{O}/{n}.kld', 'rb').read()); return a


def fam(n, only):
    """distinct weight tensors by route at 1-4 columns: {tensor: family}"""
    out = {}
    for m in re.finditer(r'PATHFAM fam=(\S+) op=mul_mat type=(\S+) n=\S+ nx=(\d+) tensor=(\S+) ne=(\d+),(\d+),', open(f'{O}/{n}.log', errors='replace').read()):
        if int(m[3]) == only and m[2] in ('bf16', 'f32') and int(m[5]) in (3072, 768):
            out[m[4]] = m[1]
    return out


def diff(x, y):
    d = [b - a for a, b in zip(x, y)]; bl = [d[i:i + 64] for i in range(0, len(d), 64)]; s = [(sum(b), len(b)) for b in bl]
    r = random.Random(1); ms = []
    for _ in range(2000):
        p = r.choices(s, k=len(s)); ms.append(sum(a for a, _ in p) / sum(n for _, n in p))
    ms.sort(); return st.mean(d), ms[50], ms[1949], sum(1 for v in d if v) / len(d)


bad = []; res = {}
for s in ('34k', 'natk', '34s'):
    try:
        A, B = load(s + '.A'), load(s + '.B')
    except OSError as e:
        print(f'VERDICT INVALID missing {e.filename}'); sys.exit(0)
    fa, fb = fam(s + '.A', 3), fam(s + '.B', 3); on = {t for t, f in fb.items() if f == 'nano-fpmv'}
    kinds = {}
    for t in on:
        k = re.sub(r'^blk\.\d+\.', '', t); kinds[k] = kinds.get(k, 0) + 1
    print(f'ENGAGE {s}: 3-column FP32/BF16 weight matvecs: A {len(fa)} generic, B {len(on)} on the new kernels; ' + ' '.join(f'{k}={n}' for k, n in sorted(kinds.items())))
    miss = sorted(set(fa) - on)
    if not on or any(f == 'nano-fpmv' for f in fa.values()): bad.append(f'{s}: flag not on in B only')
    if miss: print(f'NOTE {s}: {len(miss)} of them stay generic in B: {miss[:4]}')
    need = ['ffn_gate_inp.weight', 'attn_k.weight', 'indexer.attn_q_b.weight', 'indexer.proj.weight', 'ssm_alpha.weight'] + (['ffn_latent_down.weight', 'ffn_latent_up.weight'] if s == 'natk' else [])
    if any(k not in kinds for k in need): bad.append(f'{s}: no call for {[k for k in need if k not in kinds]}')
    if len(A) != len(B) or len(A) < 10000: bad.append(f'{s}: token counts {len(A)} / {len(B)}')
    m, lo, hi, ch = diff(A, B); res[s] = (m, lo, hi)
    print(f'KLD {s}: A {st.mean(A):.6f} B {st.mean(B):.6f} delta {m:+.6f} (95% {lo:+.6f}..{hi:+.6f}), {ch:.0%} of {len(A)} tokens changed')
    try:
        n, nl, nh, nc = diff(A, load(s + '.A2')); print(f'NOISE {s}: flag off twice, delta {n:+.6f} (95% {nl:+.6f}..{nh:+.6f}), {nc:.0%} of tokens changed')
        if s != '34s' and abs(n) > 0.00001: bad.append(f'{s}: flag off twice differs by {n:+.6f}')
    except OSError:
        if s != 'natk': bad.append(f'{s}: no repeat run')
try:
    m, lo, hi, ch = diff(load('34k.A'), load('34k.W4')); print(f'WIDTH 34k: flag off, 4 columns vs 3: delta {m:+.6f} (95% {lo:+.6f}..{hi:+.6f}), {ch:.0%} of tokens changed (rounding that already ships)')
except OSError:
    pass
if bad:
    print('VERDICT INVALID ' + '; '.join(bad)); sys.exit(0)
dec = [res['34k'], res['natk']]
w = 'FAIL-KLD' if any(lo > 0 and m >= BAR for m, lo, hi in dec) else 'PASS' if all(hi < BAR for _, _, hi in dec) else 'UNRESOLVED'
print(f'VERDICT {w} delta nano-3.4 {dec[0][0]:+.6f} (upper {dec[0][2]:+.6f}), native {dec[1][0]:+.6f} (upper {dec[1][2]:+.6f}), bar 0.0001; with prior + CPU split {res["34s"][0]:+.6f} (information)')
