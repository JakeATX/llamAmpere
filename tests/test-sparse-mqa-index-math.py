#!/usr/bin/env python3
"""MATHS SANITY ONLY (Python compared with Python; it does not guard the kernel: tests/sparse-mqa-host-emu.cpp runs the real source).
Numeric checks of the index math behind ggml-cuda/sparse-mqa.cu (no GPU, numpy only, tiny).
1. the lane-wise fragment-order decode used by smqa_body_row8 equals the host codec (ggml-sjkvarn.h code_bit/k_ch_idx/v_ch_idx)
2. bitonic network of smqa_sort_kernel sorts
3. split-K online softmax + merge (smqa_attn_kernel / smqa_merge_kernel) equals a plain softmax
"""
import numpy as np, sys
D, G = 256, 128

def frag_order(bits, D, G): return bits == 4 and D % 16 == 0 and G % 16 == 0
def code_bit(t, d, is_V, D, G, bits=4):
    s, tt = t >> 4, t & 15
    c, dd = d >> 4, d & 15
    if not is_V:
        lane = 4*(tt & 7) + ((dd >> 1) & 3); l = (tt >> 3) + 2*(dd >> 3); e = dd & 1
    else:
        lane = 4*(dd & 7) + ((tt >> 1) & 3); l = (dd >> 3) + 2*(tt >> 3); e = tt & 1
    word = (s*(D//16) + c)*32 + lane
    return word*32 + (l + 4*e)*4
def k_ch_idx(d, D, G):
    c, dd = d >> 4, d & 15; jj = dd >> 1; e = dd & 1
    return (jj & 3)*(D//4) + c*4 + (jj >> 2)*2 + e
def v_ch_idx(d, D, G):
    c, dd = d >> 4, d & 15
    return (dd & 7)*(D//8) + c*2 + (dd >> 3)

rng = np.random.default_rng(1)
k_row = D*4//8
payload_k = rng.integers(0, 256, size=k_row*G, dtype=np.uint8)
payload_v = rng.integers(0, 256, size=k_row*G, dtype=np.uint8)
def unpack(payload, bit):  # 4-bit code at bit offset (little endian)
    return (int(payload[bit >> 3]) >> (bit & 7)) & 15
def word_at(payload, w):
    return int(payload[4*w]) | int(payload[4*w+1]) << 8 | int(payload[4*w+2]) << 16 | int(payload[4*w+3]) << 24

bad = 0
for tk in range(G):
    strip, tt = tk >> 4, tk & 15
    for lane in range(32):
        c, h = lane >> 1, lane & 1
        # ---- K: kernel formulas
        wbase = (strip*(D//16) + c)*32 + 4*(tt & 7)
        l = (tt >> 3) + 2*h
        for j in range(4):
            wj = word_at(payload_k, wbase + j)
            for e in range(2):
                d = 8*lane + 2*j + e
                q_kernel = (wj >> (4*(l + 4*e))) & 15
                q_host = unpack(payload_k, code_bit(tk, d, False, D, G))
                bad += q_kernel != q_host
                sc_kernel = j*(D//4) + 4*c + 2*h + e
                bad += sc_kernel != k_ch_idx(d, D, G)
        # ---- V
        nib = h + 2*(tt >> 3) + 4*(tt & 1)
        for i in range(8):
            d = 8*lane + i
            w = (strip*(D//16) + c)*32 + 4*i + ((tt >> 1) & 3)
            q_kernel = (word_at(payload_v, w) >> (4*nib)) & 15
            q_host = unpack(payload_v, code_bit(tk, d, True, D, G))
            bad += q_kernel != q_host
            bad += (i*(D//8) + 2*c + h) != v_ch_idx(d, D, G)
print("fragment decode mismatches:", bad)
assert bad == 0

# offsets (smqa_body_row8 vs ggml_sj_kvarn::make_layout)
l_k_row = D*4//8; v_payload = l_k_row*G; k_scale = v_payload + l_k_row*G; k_zero = k_scale + 2*D; k_tok = k_zero + 2*D
v_ch = k_tok + 2*G; v_scale = v_ch + 2*D; v_zero = v_scale + 2*G
assert (D//2*G, D//2*G + D//2*G) == (v_payload, k_scale)
print("record bytes", v_zero + 2*G, " per token", (v_zero + 2*G)/G)

# ---- bitonic sort network as in smqa_sort_kernel
def bitonic(keys):
    P = len(keys); keys = list(keys)
    kk = 2
    while kk <= P:
        j = kk >> 1
        while j > 0:
            for i in range(P):
                ixj = i ^ j
                if ixj > i:
                    a, b = keys[i], keys[ixj]; up = (i & kk) == 0
                    if (a > b) == up: keys[i], keys[ixj] = b, a
            j >>= 1
        kk <<= 1
    return keys
INT_MAX = 2**31 - 1
for P in (2, 8, 256, 2048):
    for _ in range(20):
        n = rng.integers(0, P + 1)
        pos = rng.choice(100000, size=n, replace=False).tolist()
        arr = pos + [INT_MAX]*(P - n)
        rng.shuffle(arr)
        assert bitonic(arr) == sorted(arr)
print("bitonic ok")

# ---- split-K online softmax with 8-row chunks and merge, versus plain softmax
H = 16
def attn_ref(q, K, V, scale):
    s = scale*(q @ K.T); s -= s.max(1, keepdims=True); p = np.exp(s); return (p/p.sum(1, keepdims=True)) @ V
def attn_split(q, K, V, scale, nsplit, CH=8):
    cnt = K.shape[0]; per = (-(-cnt//nsplit) + CH - 1)//CH*CH
    parts = []
    for j in range(nsplit):
        b, e = j*per, min(cnt, j*per + per)
        acc = np.zeros((H, D)); m = np.full(H, -np.inf); l = np.zeros(H)
        for c0 in range(b, e, CH):
            idx = np.arange(c0, c0 + CH); valid = idx < e
            Kc = np.where(valid[:, None], K[np.minimum(idx, cnt-1)], 0); Vc = np.where(valid[:, None], V[np.minimum(idx, cnt-1)], 0)
            S = np.where(valid[None, :], scale*(q @ Kc.T), -np.inf)
            mx = S.max(1); m_new = np.maximum(m, mx)
            alpha = np.where(m_new == -np.inf, 1.0, np.where(m == -np.inf, 0.0, np.exp(m - np.where(m_new == -np.inf, 0, m_new))))
            P = np.where(np.isinf(S), 0.0, np.exp(S - np.where(m_new == -np.inf, 0, m_new)[:, None]))
            l = l*alpha + P.sum(1); m = m_new
            acc = acc*alpha[:, None] + P @ Vc
        parts.append((acc, m, l))
    M = np.max([p[1] for p in parts], axis=0)
    num = sum(np.where(np.isinf(p[1]), 0, np.exp(p[1] - M))[:, None]*p[0] for p in parts)
    den = sum(np.where(np.isinf(p[1]), 0, np.exp(p[1] - M))*p[2] for p in parts)
    return num/den[:, None]
for cnt in (1, 7, 8, 9, 64, 300, 2048):
    q = rng.standard_normal((H, D)); K = rng.standard_normal((cnt, D)); V = rng.standard_normal((cnt, D))
    for ns in (1, 3, 16):
        e = np.abs(attn_split(q, K, V, 1/16, ns) - attn_ref(q, K, V, 1/16)).max()
        assert e < 1e-9, (cnt, ns, e)
print("split-K softmax ok")
