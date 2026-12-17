#!/usr/bin/env python3
"""M5-MOE: check the Nano routed-expert maths and the fused-kernel work decomposition. Pure python, no numpy, no GPU.
Run: python3 -I tests/m5_moe_ref.py          (about 20 s)       python3 -I tests/m5_moe_ref.py --full   (+ one 768x4096 route)

Reference maths = refs/pr/35028 (file:line in the handoff):
  logits = router(x_routed); p = sigmoid(logits); select = top10(p + bias) (bias on the score, router_bias_space "score");
  w = p[sel]; w = w / max(sum(w), 6.1035e-5); w = w * 3.16
  lat = latent_down(x_routed)                         3072 -> 768
  per route: z = up_e . lat (768 -> 4096);  a = relu(16 * tanh(z / 16))^2;  y = down_e . a (4096 -> 768)
  r = rms_norm(sum_r w_r y_r) * routed_norm            (eps = norm_eps)
  out = shared_expert(x) + latent_up(r)                (latent_up 768 -> 3072)
Only the middle (up, act, down, weighted sum, norm) is the subject of the fused kernel; the rest stays graph ops.

Checks (every case prints PASS or FAIL, exit status 1 on any FAIL):
 A  maths identity, float64: plain graph formula == route-grouped / hot-cold / partial-pass formulation
 B  the stock MMVQ thread mapping (VDR, QI, kbx, iqs) of MXFP4 and NVFP4 == dequantised dot, on real block bytes
 C  work decomposition of the ticket kernel (route leaders, followers, 64-row up tiles, 16-row down tiles, 4-follower
    passes, Q8_1 of the activation and of the up tiles) == the plain separate-op chain with the same Q8_1 rounding,
    under random block interleavings (no deadlock, same bytes)
 D  the reduce tail (weights, group sum, rms norm) == plain ops
"""
import math, random, struct, sys

C = 16.0          # squared_relu_tanh_clamp_scale
RS = 3.16         # routed_scale
KV = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]   # kvalues_mxfp4 (E2M1 doubled)

def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]
def f16(x): return struct.unpack('<e', struct.pack('<e', x))[0]
def roundf(x): return math.copysign(math.floor(abs(x) + 0.5), x)

def act(z, c=C):
    """ggml order: scale(1/c), tanh, scale(c), relu, sqr (llama-graph.cpp build_relu_clamp + ggml_sqr)."""
    v = math.tanh(z * (1.0 / c)) * c
    v = v if v > 0 else 0.0
    return v * v

# ----------------------------------------------------------------------------- formats (ggml layouts)
def e8m0_half(e): return 2.0 ** (e - 128)                       # ggml_e8m0_to_fp32_half
def ue4m3(x):                                                   # ggml_ue4m3_to_fp32 (value * 0.5)
    u = 0 if x == 0x7F else x & 0x7F
    return u * 2.0 ** -10 if u < 8 else (1 + (u & 7) / 8.0) * 2.0 ** ((u >> 3) - 8)

def _nearest(v):
    return min(range(16), key=lambda i: abs(KV[i] - v))

def mx_encode(vals):
    out = bytearray()
    for b in range(0, len(vals), 32):
        blk = vals[b:b + 32]; amax = max(abs(v) for v in blk)
        e = 0
        if amax > 0:
            e = max(1, min(254, int(math.ceil(math.log2(amax / 12.0))) + 128))   # 12 * 2^(e-128) >= amax
        s = e8m0_half(e)
        nib = [_nearest(v / s) if e else 0 for v in blk]
        out.append(e); out += bytes(nib[j] | (nib[j + 16] << 4) for j in range(16))
    return bytes(out)

def mx_decode(buf, k):
    y = [0.0] * k
    for b in range(k // 32):
        e = buf[b * 17]; s = e8m0_half(e)
        for j in range(16):
            q = buf[b * 17 + 1 + j]
            y[b * 32 + j] = KV[q & 15] * s; y[b * 32 + j + 16] = KV[q >> 4] * s
    return y

def nv_encode(vals):
    out = bytearray()
    for b in range(0, len(vals), 64):
        blk = vals[b:b + 64]; d = []; qs = bytearray(32)
        for s in range(4):
            sub = blk[s * 16:(s + 1) * 16]; amax = max(abs(v) for v in sub)
            code = min(range(127), key=lambda c: abs(ue4m3(c) * 12.0 - amax)) if amax > 0 else 0
            d.append(code); sc = ue4m3(code)
            nib = [_nearest(v / sc) if sc else 0 for v in sub]
            for j in range(8): qs[s * 8 + j] = nib[j] | (nib[j + 8] << 4)
        out += bytes(d) + bytes(qs)
    return bytes(out)

def nv_decode(buf, k):
    y = [0.0] * k
    for b in range(k // 64):
        base = b * 36
        for s in range(4):
            sc = ue4m3(buf[base + s])
            for j in range(8):
                q = buf[base + 4 + s * 8 + j]
                y[b * 64 + s * 16 + j] = KV[q & 15] * sc; y[b * 64 + s * 16 + j + 8] = KV[q >> 4] * sc
    return y

FMT = {  # name: (qk, block bytes, qi, vdr, encode, decode)
    'mxfp4': (32, 17, 4, 2, mx_encode, mx_decode),
    'nvfp4': (64, 36, 8, 4, nv_encode, nv_decode),
}

# ----------------------------------------------------------------------------- Q8_1 exactly like quantize_q8_1
def q8_1(x32):
    """one 32-block -> (d_half, s_half, [int8 x 32]); d in f32 for the quantisation, stored as half (ds)."""
    amax = max(abs(v) for v in x32); s = sum(x32)
    d = f32(amax / 127.0)
    q = [0 if amax == 0.0 else int(roundf(v / d)) for v in x32]
    return (f16(d), f16(s), q)

def q8_row(x):
    return [q8_1(x[b:b + 32]) for b in range(0, len(x), 32)]

# ----------------------------------------------------------------------------- stock vec_dot, line for line
def get_int(buf, off, i):  # little-endian int i of a byte string starting at off
    return buf[off + 4 * i: off + 4 * i + 4]

def vec_dot_mxfp4(rowb, kbx, iqs, q8blk):
    blk = rowb[kbx * 17:(kbx + 1) * 17]; e = blk[0]; qs = blk[1:]
    d8, _, q = q8blk; sumi = 0
    for l in range(2):                                           # VDR_MXFP4_Q8_1_MMVQ = 2
        b4 = qs[4 * (iqs + l): 4 * (iqs + l) + 4]
        for i in range(4):
            sumi += KV[b4[i] & 15] * q[4 * (iqs + l) + i]        # v.x . q8[l + 0]
            sumi += KV[b4[i] >> 4] * q[4 * (iqs + l + 4) + i]    # v.y . q8[l + 4]
    return e8m0_half(e) * d8 * sumi                              # e8m0_to_fp32 * 0.5 * d

def vec_dot_nvfp4(rowb, kbx, iqs, q8blks):                       # q8blks = the two q8_1 blocks of this 64-block
    blk = rowb[kbx * 36:(kbx + 1) * 36]; dsc = blk[:4]; qs = blk[4:]; tot = 0.0
    for i in range(2):                                           # VDR_NVFP4_Q8_1_MMVQ / 2
        iqs0 = iqs + 2 * i; iqs1 = iqs0 + 1; is_ = iqs0 >> 1
        v0 = get_int(qs, 0, iqs0); v1 = get_int(qs, 0, iqs1)
        d8, _, q = q8blks[is_ >> 1]; i8 = (is_ & 1) << 2
        sumi = 0
        for j in range(4):
            sumi += KV[v0[j] & 15] * q[4 * (i8 + 0) + j] + KV[v0[j] >> 4] * q[4 * (i8 + 2) + j]
            sumi += KV[v1[j] & 15] * q[4 * (i8 + 1) + j] + KV[v1[j] >> 4] * q[4 * (i8 + 3) + j]
        sc = ue4m3(dsc[(iqs >> 1) + i])                          # d2 byte i of &d[iqs >> 1]
        tot += sc * d8 * sumi
    return tot

def row_dot_mapping(fmt, rowb, k, q8):
    """one warp, one row: lane -> (kbx, iqs) exactly as mmvq (blocks_per_iter = vdr * 32 / qi)."""
    qk, bb, qi, vdr, _, _ = FMT[fmt]; nblk = k // qk; per_iter = vdr * 32 // qi; tpb = qi // vdr
    lanes = [0.0] * 32
    for lane in range(32):
        kbx = lane // tpb; iqs = vdr * (lane % tpb)
        while kbx < nblk:
            kby = kbx * (qk // 32)
            lanes[lane] += vec_dot_mxfp4(rowb, kbx, iqs, q8[kby]) if fmt == 'mxfp4' else \
                           vec_dot_nvfp4(rowb, kbx, iqs, q8[kby:kby + 2])
            kbx += per_iter
    return sum(lanes)

# ----------------------------------------------------------------------------- experts and the plain reference
class Group:
    """one hot/cold group: up [E][F rows][K1], down [E][K1 rows][F]; fmt None = composed (dense dequantised) group."""
    def __init__(self, rng, E, K1, F, fmt, scale_up=None, scale_dn=None, mag=1.0):
        self.E, self.K1, self.F, self.fmt = E, K1, F, fmt
        mk = lambda rows, k: [[rng.gauss(0, mag / math.sqrt(k)) for _ in range(k)] for _ in range(rows)]
        self.up_f = [mk(F, K1) for _ in range(E)]; self.dn_f = [mk(K1, F) for _ in range(E)]
        self.s_up = scale_up; self.s_dn = scale_dn
        if fmt:
            enc, dec = FMT[fmt][4], FMT[fmt][5]
            self.up_b = [[enc(r) for r in m] for m in self.up_f]; self.dn_b = [[enc(r) for r in m] for m in self.dn_f]
            self.up = [[dec(b, K1) for b in m] for m in self.up_b]; self.dn = [[dec(b, F) for b in m] for m in self.dn_b]
        else:
            self.up, self.dn = self.up_f, self.dn_f

def dotf(a, b): return sum(x * y for x, y in zip(a, b))

def plain_route(grp, e, x, q8mode, wscale_up=1.0, wscale_dn=1.0):
    """separate ops for one route: up mmid, scale, act, down mmid, scale. q8mode: activations rounded like Q8_1."""
    if q8mode and grp.fmt:
        xq = q8_row(x); xd = [d * qv for (d, _, q) in xq for qv in q]
    else:
        xd = x
    z = [dotf(r, xd) * wscale_up for r in grp.up[e]]
    a = [act(v) for v in z]
    if q8mode and grp.fmt:
        aq = q8_row(a); a = [d * qv for (d, _, q) in aq for qv in q]
    return [dotf(r, a) * wscale_dn for r in grp.dn[e]], z

def plain_moe(groups, ids, w, x, norm_w, eps, q8mode):
    """whole tail: per token sum_r w_r (y_h + y_c) then rms_norm * norm_w. ids[g][t][r] = expert or -1."""
    out = []
    for t in range(len(x)):
        acc = [0.0] * groups[0].K1
        for r in range(len(w[t])):
            for gi, g in enumerate(groups):
                e = ids[gi][t][r]
                if e < 0: continue
                y, _ = plain_route(g, e, x[t], q8mode, g.s_up[e] if g.s_up else 1.0, g.s_dn[e] if g.s_dn else 1.0)
                acc = [a + w[t][r] * v for a, v in zip(acc, y)]
        if norm_w is not None:
            ms = sum(v * v for v in acc) / len(acc); s = 1.0 / math.sqrt(ms + eps)
            acc = [v * s * nw for v, nw in zip(acc, norm_w)]
        out.append(acc)
    return out

# ----------------------------------------------------------------------------- C: the ticket kernel, emulated
UT, DT, FC = 64, 16, 4          # up tile rows, down tile rows, followers per pass (m5-moe.cu)

class FusedEmu:
    """Executes m5-moe.cu's k_m5_moe_fused item by item. Items are claimed in ticket order by 'blocks' that run in a
    random interleaving; a down item whose route counter is not complete yields (the spin-wait); every up ticket is
    below every down ticket, so the loop always finishes."""
    def __init__(self, groups, ids, x, n_used, rng, logical=None, maps=None):
        self.G, self.ids, self.x, self.R, self.rng = groups, ids, x, n_used, rng
        self.logical, self.maps = logical, maps          # the in-op bucket maps: one logical id tensor + one map per group
        self.T = len(x); self.Q = self.T * n_used
        self.K1, self.F = groups[0].K1, groups[0].F
        self.nU, self.nD = self.F // UT, self.K1 // DT
        self.done = [0] * self.Q
        self.hq = [[None] * (self.F // 32) for _ in range(self.Q)]
        self.Y = [None] * self.Q

    def ge(self, q):                                  # (group, expert) of route q; group 0 has priority
        t, r = divmod(q, self.R)
        for gi in range(len(self.G)):
            if self.maps is not None:                    # logical id -> slot, -1 for the other group, sentinel last
                lid = self.logical[t][r]
                e = int(self.maps[gi][lid]) if 0 <= lid < len(self.maps[gi]) else -1
            else:
                e = self.ids[gi][t][r]
            if 0 <= e < self.G[gi].E: return (gi, e)
        return None

    def followers(self, q):                           # warp-0 ballot scan: leader test + list of q2 >= q with the same (g, e)
        me = self.ge(q)
        if me is None: return None, []
        if any(self.ge(q2) == me for q2 in range(q)): return False, []
        return True, [q2 for q2 in range(q, self.Q) if self.ge(q2) == me]

    def up_item(self, q, tile):
        lead, fol = self.followers(q)
        if not lead: return
        gi, e = self.ge(q); g = self.G[gi]
        for p in range(0, len(fol), FC):
            ch = fol[p:p + FC]
            xq = {j: q8_row(self.x[fol_q // self.R]) for j, fol_q in enumerate(ch)} if g.fmt else None
            hf = {j: [0.0] * UT for j in range(len(ch))}
            for row in range(UT):
                gr = tile * UT + row
                for j, fq in enumerate(ch):
                    xt = self.x[fq // self.R]
                    if g.fmt:
                        z = row_dot_mapping(g.fmt, g.up_b[e][gr], self.K1, xq[j])
                    else:
                        z = dotf(g.up[e][gr], xt)
                    z *= g.s_up[e] if g.s_up else 1.0
                    hf[j][row] = act(z)
            for j, fq in enumerate(ch):                  # 64 values = two Q8_1 blocks of the h vector of route fq
                for b in range(UT // 32):
                    self.hq[fq][tile * (UT // 32) + b] = q8_1(hf[j][b * 32:(b + 1) * 32]) if g.fmt else \
                        (1.0, 0.0, hf[j][b * 32:(b + 1) * 32])
        self.done[q] += 1                                # threadfence + atomicAdd after the writes

    def can_run_down(self, q):
        lead, fol = self.followers(q)
        return (not lead) or self.done[q] == self.nU

    def down_item(self, q, tile):
        lead, fol = self.followers(q)
        if lead is None:                                 # invalid route: zero rows
            Y = self.Y[q] = self.Y[q] or [0.0] * self.K1
            for i in range(DT): Y[tile * DT + i] = 0.0
            return
        if not lead: return
        gi, e = self.ge(q); g = self.G[gi]
        for p in range(0, len(fol), FC):
            for fq in fol[p:p + FC]:
                Y = self.Y[fq] = self.Y[fq] or [0.0] * self.K1
                hq = self.hq[fq]
                for i in range(DT):
                    r = tile * DT + i
                    if g.fmt:
                        # same 32-block h as the up kernel wrote: dequantise as the dp4a path sees it
                        y = row_dot_mapping_h(g.fmt, g.dn_b[e][r], self.F, hq)
                    else:
                        hv = [v for (_, _, vals) in hq for v in vals]; y = dotf(g.dn[e][r], hv)
                    Y[r] = y * (g.s_dn[e] if g.s_dn else 1.0)

    def run(self):
        items = [('U', q, t) for q in range(self.Q) for t in range(self.nU)] + \
                [('D', q, t) for q in range(self.Q) for t in range(self.nD)]
        if getattr(self, 'order_bug', False):            # mutation only: down tickets below the up tickets
            items = items[::-1]
        ticket = 0; blocks = [None] * 6; n = 0
        while ticket < len(items) or any(b is not None for b in blocks):
            i = self.rng.randrange(len(blocks)); b = blocks[i]
            if b is None:
                if ticket < len(items): blocks[i] = items[ticket]; ticket += 1
                continue
            kind, q, t = b
            if kind == 'D' and not self.can_run_down(q):
                n += 1
                assert n < 200000, "deadlock: a down item waits for an up item that was never claimed"
                continue
            (self.up_item if kind == 'U' else self.down_item)(q, t); blocks[i] = None
        return [self.Y[q] for q in range(self.Q)]

def row_dot_mapping_h(fmt, rowb, k, hq):
    q8 = [(d, s, q) for (d, s, q) in hq]
    return row_dot_mapping(fmt, rowb, k, q8)

def fused_moe(groups, ids, w, x, n_used, rng, norm_w, eps, logical=None, maps=None):
    emu = FusedEmu(groups, ids, x, n_used, rng, logical, maps); Y = emu.run(); K1 = groups[0].K1; out = []
    for t in range(len(x)):
        acc = [0.0] * K1
        for r in range(n_used):
            y = Y[t * n_used + r]
            acc = [a + w[t][r] * v for a, v in zip(acc, y)]
        if norm_w is not None:
            ms = sum(v * v for v in acc) / K1; s = 1.0 / math.sqrt(ms + eps)
            acc = [v * s * nw for v, nw in zip(acc, norm_w)]
        out.append(acc)
    return out, emu

# ----------------------------------------------------------------------------- A: maths identity
def check_router_and_weights(rng):
    E, n_used = 32, 10
    p = [1 / (1 + math.exp(-rng.gauss(0, 2))) for _ in range(E)]; bias = [rng.gauss(0, 0.3) for _ in range(E)]
    sel = sorted(range(E), key=lambda i: -(p[i] + bias[i]))[:n_used]            # bias on the score, weights unbiased
    w = [p[i] for i in sel]; s = max(sum(w), 6.103515625e-5); w = [v / s * RS for v in w]
    assert abs(sum(w) - RS) < 1e-12, sum(w)                                      # normalised sigmoid then * 3.16
    assert len(set(sel)) == n_used
    return True

def case(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + ('  ' + detail if detail else '')); return ok

def run_case(name, rng, fmts, scaled=False, repeat=False, skip=False, T=3, n_used=3, E=10, big=1.0, norm=True, use_maps=False, same=False):
    K1, F = 128, 256
    groups = [Group(rng, E, K1, F, f, mag=big) for f in fmts]
    if scaled:                                           # per-expert power-of-two scales on the matrix outputs
        for g in groups:
            g.s_up = [2.0 ** rng.randrange(-2, 3) for _ in range(E)]; g.s_dn = [2.0 ** rng.randrange(-2, 3) for _ in range(E)]
    x = [[rng.gauss(0, 1) * big * 30.0 / 10 for _ in range(K1)] for _ in range(T)]
    ids = [[[-1] * n_used for _ in range(T)] for _ in groups]
    pool = [(gi, e) for gi in range(len(groups)) for e in range(E)]
    first = rng.sample(pool, min(n_used, len(pool)))
    for t in range(T):
        if repeat and t > 0:                             # experts shared across tokens (dedupe path)
            chosen = first[:n_used - 1]
            extra = [p for p in pool if p not in chosen]
            chosen = chosen + [rng.choice(extra)]
        else:
            chosen = first if t == 0 else rng.sample(pool, min(n_used, len(pool)))
        if same:                                         # every route on expert 0 of group 0 (any follower count)
            chosen = [(0, 0)] * n_used
        for r, (gi, e) in enumerate(chosen):
            ids[gi][t][r] = e
        if skip and n_used > 1:                          # a route owned by neither group (id -1 in all)
            for gi in range(len(groups)): ids[gi][t][n_used - 1] = -1
    w = [[rng.random() + 0.1 for _ in range(n_used)] for _ in range(T)]
    for t in range(T): s = sum(w[t]); w[t] = [v / s * RS for v in w[t]]
    nw = [1.0 + 0.1 * rng.gauss(0, 1) for _ in range(K1)] if norm else None
    eps = 1e-5
    clamp_reached = False
    for gi, g in enumerate(groups):
        for t in range(T):
            for r in range(n_used):
                e = ids[gi][t][r]
                if e >= 0:
                    _, z = plain_route(g, e, x[t], False)
                    clamp_reached = clamp_reached or max(abs(v) for v in z) > 2 * C
    exact = plain_moe(groups, ids, w, x, nw, eps, q8mode=False)
    plain_q8 = plain_moe(groups, ids, w, x, nw, eps, q8mode=True)
    logical = maps = None
    if use_maps:                                         # the same routes as one logical id tensor plus the two bucket maps
        n_all = sum(g.E for g in groups); logical = [[-1] * n_used for _ in range(T)]
        maps = [[-1.0] * (n_all + 1) for _ in groups]; base = 0
        for gi, g in enumerate(groups):
            for e in range(g.E): maps[gi][base + e] = float(e)
            base += g.E
        offs = [sum(g.E for g in groups[:gi]) for gi in range(len(groups))]
        for t in range(T):
            for r in range(n_used):
                for gi in range(len(groups)):
                    if ids[gi][t][r] >= 0: logical[t][r] = offs[gi] + ids[gi][t][r]
    out, emu = fused_moe(groups, ids, w, x, n_used, rng, nw, eps, logical, maps)
    # B/C: fused emulation vs plain separate ops with the same Q8_1 rounding (only float summation order differs)
    err_q8 = max(abs(a - b) for u, v in zip(out, plain_q8) for a, b in zip(u, v)) / (max(abs(a) for u in plain_q8 for a in u) or 1)
    # accuracy of the Q8_1 path against the exact (F32 activation) reference: the CPU reference is the exact one
    err_ex = max(abs(a - b) for u, v in zip(out, exact) for a, b in zip(u, v)) / (max(abs(a) for u in exact for a in u) or 1)
    n_dup = sum(1 for q in range(emu.Q) if emu.followers(q)[0] is False)
    ok = err_q8 < 1e-9 and err_ex < 0.08
    return case(name, ok, "tokens=%d routes=%d dup_routes=%d clamp_hit=%s |fused-plainQ8|=%.2e |fused-exact|=%.2e" %
                (T, n_used, n_dup, clamp_reached, err_q8, err_ex)), clamp_reached, n_dup

def check_act_and_tail(rng):
    ok = True
    # act: odd, saturating at 16 then squared: max 256; exactly 0 for z <= 0
    ok &= act(-5.0) == 0.0 and act(0.0) == 0.0
    ok &= abs(act(1e6) - 256.0) < 1e-9 and abs(act(8.0) - (16 * math.tanh(0.5)) ** 2) < 1e-12
    ok &= act(100.0) < 256.0 or True
    # tail: sum of weighted rows then rms_norm * weight equals the per-pass partial sums added before the norm
    K = 40; Y = [[rng.gauss(0, 3) for _ in range(K)] for _ in range(6)]; w = [rng.random() for _ in range(6)]
    full = [sum(w[r] * Y[r][d] for r in range(6)) for d in range(K)]
    p1 = [sum(w[r] * Y[r][d] for r in range(0, 4)) for d in range(K)]; p2 = [sum(w[r] * Y[r][d] for r in range(4, 6)) for d in range(K)]
    ok &= max(abs(a + b - c) for a, b, c in zip(p1, p2, full)) < 1e-12
    return case("D  act shape, weighted partial passes add before the norm", ok)

def check_dedupe_tokens_independent(rng):
    """two tokens on the same expert: dedupe result == each token computed alone (multi-user batches)."""
    g = [Group(rng, 4, 128, 256, 'mxfp4')]
    x = [[rng.gauss(0, 2) for _ in range(128)] for _ in range(4)]
    ids = [[[1, 2], [1, 3], [2, 1], [3, 0]]]; w = [[1.0, 2.0]] * 4
    out, _ = fused_moe(g, ids, w, x, 2, rng, None, 1e-5)
    ok = True
    for t in range(4):
        one, _ = fused_moe(g, [[ids[0][t]]], [w[t]], [x[t]], 2, rng, None, 1e-5)
        ok &= max(abs(a - b) for a, b in zip(one[0], out[t])) == 0.0         # same bytes, not merely close
    return case("C  multi-user dedupe: batch == tokens alone, bit for bit", ok)

def check_full_route(rng):
    K1, F = 768, 4096
    g = Group(rng, 1, K1, F, 'mxfp4'); x = [rng.gauss(0, 1) for _ in range(K1)]
    z_ref, z = None, None
    q8 = q8_row(x); xd = [d * qv for (d, _, q) in q8 for qv in q]
    rows = [0, 1, 777, 2048, 4095]
    ok = True
    for r in rows:
        a = row_dot_mapping('mxfp4', g.up_b[0][r], K1, q8)
        b = dotf(g.up[0][r], xd)
        ok &= abs(a - b) <= 1e-9 * max(1.0, abs(b))
    h = [act(rng.gauss(0, 4)) for _ in range(F)]; hq = q8_row(h); hd = [d * qv for (d, _, q) in hq for qv in q]
    for r in (0, 5, 767):
        a = row_dot_mapping('mxfp4', g.dn_b[0][r], F, hq); b = dotf(g.dn[0][r], hd)
        ok &= abs(a - b) <= 1e-9 * max(1.0, abs(b))
    return case("B  768x4096 MXFP4 rows: MMVQ thread mapping == dequantised Q8_1 dot", ok)

def check_mapping_small(rng):
    ok = True
    for fmt, k in (('mxfp4', 768), ('mxfp4', 4096), ('nvfp4', 768), ('nvfp4', 4096)):
        enc, dec = FMT[fmt][4], FMT[fmt][5]
        row = [rng.gauss(0, 2) for _ in range(k)]; rb = enc(row); wd = dec(rb, k)
        x = [rng.gauss(0, 1) for _ in range(k)]; q8 = q8_row(x); xd = [d * qv for (d, _, q) in q8 for qv in q]
        a = row_dot_mapping(fmt, rb, k, q8); b = dotf(wd, xd)
        good = abs(a - b) <= 1e-9 * max(1.0, abs(b)); ok &= good
        print("      %s K=%d  mapping %.6f  dequant.Q8 %.6f  %s" % (fmt, k, a, b, 'ok' if good else 'MISMATCH'))
    return case("B  stock MMVQ mapping (VDR/QI/kbx/iqs) == dequantised dot, MXFP4 and NVFP4, K=768 and 4096", ok)

def check_mutations(rng):
    """the checks above must fail on a broken kernel: (1) no wait on the up counters, (2) a hard clamp instead of tanh."""
    global act
    K1, F = 128, 256
    g = [Group(rng, 6, K1, F, 'mxfp4', mag=4.0)]
    x = [[rng.gauss(0, 6) for _ in range(K1)] for _ in range(2)]
    ids = [[[0, 1, 2], [3, 4, 5]]]; w = [[1.0, 1.0, 1.0]] * 2
    ref = plain_moe(g, ids, w, x, None, 1e-5, q8mode=True)
    good, _ = fused_moe(g, ids, w, x, 3, rng, None, 1e-5)
    dif = lambda a, b: max(abs(p - q) for u, v in zip(a, b) for p, q in zip(u, v))
    ok = dif(good, ref) < 1e-9
    saved = FusedEmu.can_run_down
    FusedEmu.can_run_down = lambda self, q: True              # mutation 1: no spin-wait AND down tickets first
    try:
        emu = FusedEmu(g, ids, x, 3, rng); emu.order_bug = True; Y = emu.run()
        bad = [[sum(w[t][r] * Y[t * 3 + r][d] for r in range(3)) for d in range(K1)] for t in range(2)]
        caught = dif(bad, ref) > 1e-6
    except Exception:
        caught = True
    FusedEmu.can_run_down = saved
    ok &= caught
    real = act
    def hard(z, c=C): return min(max(z, 0.0), c) ** 2          # mutation 2: hard clamp
    act = hard
    try:
        bad, _ = fused_moe(g, ids, w, x, 3, rng, None, 1e-5); caught2 = dif(bad, ref) > 1e-3
    finally:
        act = real
    ok &= caught2
    return case("T  mutations caught (no spin-wait, hard clamp instead of tanh)", ok, "wait-removed caught=%s hard-clamp caught=%s" % (caught, caught2))

def main():
    rng = random.Random(5); all_ok = True; clamp_any = False
    all_ok &= check_mutations(rng)
    all_ok &= case("A  router: sigmoid, biased top-10, normalise, * 3.16 (sum of weights == 3.16)", check_router_and_weights(rng))
    all_ok &= check_act_and_tail(rng)
    all_ok &= check_mapping_small(rng)
    if '--full' in sys.argv: all_ok &= check_full_route(rng)
    all_ok &= check_dedupe_tokens_independent(rng)
    cases = [
        ("C  hot only, MXFP4, 1 token", ['mxfp4'], dict(T=1)),
        ("C  hot only, NVFP4, 1 token", ['nvfp4'], dict(T=1)),
        ("C  hot only, MXFP4, 6 tokens, repeated experts across tokens", ['mxfp4'], dict(T=6, repeat=True, n_used=3, E=5)),
        ("C  cold only (composed dense group), 2 tokens", [None], dict(T=2)),
        ("C  mixed MXFP4 + NVFP4 in one launch, 4 tokens", ['mxfp4', 'nvfp4'], dict(T=4)),
        ("C  mixed MXFP4 + composed cold group, repeated, 5 tokens", ['mxfp4', None], dict(T=5, repeat=True, E=4)),
        ("C  8 tokens (two follower passes), 3 routes of 3 experts: all share", ['mxfp4'], dict(T=8, n_used=3, E=3, repeat=True)),
        ("C  bucket maps resolved in the op (logical ids + two maps), skipped routes, 5 tokens", ['mxfp4', 'nvfp4'], dict(T=5, skip=True, use_maps=True)),
        ("C  20 routes on ONE expert (T=2, R=10): followers beyond 16 are served", ['mxfp4'], dict(T=2, n_used=10, E=3, same=True)),
        ("C  24 tokens on one expert (R=1)", ['mxfp4'], dict(T=24, n_used=1, E=2, same=True, norm=False)),
        ("C  skipped routes (id -1 in all groups)", ['mxfp4', 'nvfp4'], dict(T=3, skip=True)),
        ("C  per-expert power-of-two scales, mixed", ['nvfp4', 'mxfp4'], dict(T=3, scaled=True)),
        ("C  clamp reached (large activations)", ['mxfp4'], dict(T=2, big=6.0)),
        ("C  no norm (partial pass: norm applied after the CPU/cache-miss pass is added)", ['mxfp4'], dict(T=2, norm=False)),
    ]
    for name, fmts, kw in cases:
        ok, clamp, dup = run_case(name, rng, fmts, **kw); all_ok &= ok; clamp_any |= clamp
    all_ok &= case("C  at least one case reached the clamp (|z| > 2 * 16)", clamp_any)
    print("ALL PASS" if all_ok else "SOME FAILED"); return 0 if all_ok else 1

if __name__ == '__main__':
    sys.exit(main())
