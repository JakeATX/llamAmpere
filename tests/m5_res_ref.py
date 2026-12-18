#!/usr/bin/env python3
"""[M5-RES] Pure-Python check (no numpy, no GPU, a few MB) of the NemoChonk three-stream residual maths and of the fused schedule.

Part 1 transcribes the reference text graph (refs/pr/35028, src/models/nemochonk.cpp lines 212-256; read/write lambdas at
217-225) with ggml's own mul_mat semantics (a tensor of ne [n0, n1] is held as n1 rows of n0 values), including the shortcut-MoE
read (line 230: read(hc_moe_read, ffn_pre_exp_norm) from the streams BEFORE the attention write) and the converter's constants
(conversion/nemochonk.py 148-156: read = sigmoid(logit), write = 2*sigmoid(logit), mix = diag(1 - max_forget*sigmoid(-logit))).
Part 2 runs the same model through the fused schedule used by src/models/m5-res-graph.h: every write fused with the NEXT read(s)
in one step; the attention read and the shortcut read of a block are taken in the step that writes the previous sublayer.
Both must agree to float rounding. Run:  python3 -I tests/m5_res_ref.py
"""
import math, random, struct

def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0] if math.isfinite(x) else x

E, T, EPS = 48, 4, 1e-5          # stand-ins for 3072 and a batch
PATTERN = "M-M-M*EMEMEM*EME-"    # attention-only, dense and MoE blocks
rnd = random.Random(7)
sigmoid = lambda z: 1.0 / (1.0 + math.exp(-z))

def mul_mat(a, b):
    """ggml_mul_mat: a ne [k, j] (j rows of k), b ne [k, n] (n rows of k) -> ne [j, n] (n rows of j)."""
    return [[f32(sum(a[j][k] * x[k] for k in range(len(x)))) for j in range(len(a))] for x in b]

def rms_norm(rows, g):           # rms over each row, then MUL by g (build_norm with an RMS norm and a weight)
    out = []
    for r in rows:
        s = 1.0 / math.sqrt(sum(v * v for v in r) / len(r) + EPS)
        out.append([f32(f32(f32(s) * v) * g[i]) for i, v in enumerate(r)])
    return out

blocks = []
for ch in PATTERN:
    if ch in "M*": blocks.append(ch)
    else: blocks[-1] += ch

def vec(n, lo=.5, hi=1.5): return [f32(rnd.uniform(lo, hi)) for _ in range(n)]
def mat(n): return [[f32(rnd.gauss(0, 1) / math.sqrt(n)) for _ in range(n)] for _ in range(n)]
def stream_params():
    rd = [f32(sigmoid(rnd.gauss(0, 1))) for _ in range(3)]
    wr = [f32(2 * sigmoid(rnd.gauss(0, 1))) for _ in range(3)]
    ret = [[f32(1 - 0.1 * sigmoid(-rnd.gauss(0, 1))) if i == o else 0.0 for i in range(3)] for o in range(3)]   # row o = output stream
    return rd, wr, ret

layers = []
for b in blocks:
    L = {"attn": stream_params(), "attn_norm": vec(E), "w_attn": mat(E)}
    if len(b) > 1:
        L.update({"ffn": stream_params(), "ffn_norm": vec(E), "w_ffn": mat(E)})
        if b[1] == "E":
            L.update({"moe": stream_params()[0], "pre_exp_norm": vec(E), "w_route": mat(E)})
    layers.append(L)
head_rd = [f32(sigmoid(rnd.gauss(0, 1))) for _ in range(3)]
out_norm = vec(E)
x_in = [[f32(rnd.gauss(0, 1)) for _ in range(E)] for _ in range(T)]

def sublayer(w, x):              # a dense stand-in with a non-linearity so errors do not cancel
    return [[f32(math.tanh(v)) for v in r] for r in mul_mat(w, x)]
def add(a, b): return [[f32(x + y) for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]

# ---------------- Part 1: the reference graph, literally ------------------------------------------------------------
def reference():
    # streams = ggml_repeat_4d(reshape_2d(x, 1, E*T), 3, E*T): ne [3, E*T]; column n = e + E*t
    streams = [[x_in[n // E][n % E]] * 3 for n in range(E * T)]
    def read(rd, norm):
        s = mul_mat([rd], streams)                                   # weights ne [3] = one row of 3 -> [1, E*T]
        return rms_norm([[s[t * E + e][0] for e in range(E)] for t in range(T)], norm)
    def write(mix, wr, update):
        nonlocal streams
        u = [[update[n // E][n % E]] for n in range(E * T)]          # reshape_2d(update, 1, E*T): ne [1, E*T]
        w = [[wr[o]] for o in range(3)]                              # reshape_2d(weights, 1, 3): ne [1, 3] = 3 rows of 1
        a, b = mul_mat(mix, streams), mul_mat(w, u)                  # mix ne [3 in, 3 out]: mix[o][i]
        streams = [[f32(a[n][o] + b[n][o]) for o in range(3)] for n in range(E * T)]
    for L in layers:
        cur = read(L["attn"][0], L["attn_norm"])
        shortcut = read(L["moe"], L["pre_exp_norm"]) if "moe" in L else None
        write(L["attn"][2], L["attn"][1], sublayer(L["w_attn"], cur))
        if "ffn" in L:
            cur = read(L["ffn"][0], L["ffn_norm"])
            f = sublayer(L["w_ffn"], cur)
            if shortcut is not None:
                f = add(f, sublayer(L["w_route"], shortcut))          # build_moe: shared(x) + latent_up(routed(shortcut))
            write(L["ffn"][2], L["ffn"][1], f)
    return read(head_rd, out_norm)

# ---------------- Part 2: the fused schedule --------------------------------------------------------------------------
def fused_step(S, u, mix, wr, reads):
    """GGML_OP_M5_RES: S[t][s][c] -> (new S or S, [xn_j]). Same operation order as ggml-cuda/m5-res.cu (sequential float)."""
    if u is not None:
        S = [[[f32(f32(f32(f32(mix[o][0] * S[t][0][c]) + f32(mix[o][1] * S[t][1][c])) + f32(mix[o][2] * S[t][2][c])) + f32(wr[o] * u[t][c]))
               for c in range(E)] for o in range(3)] for t in range(T)]
    outs = []
    for rd, g in reads:
        v = [[f32(f32(f32(rd[0] * S[t][0][c]) + f32(rd[1] * S[t][1][c])) + f32(rd[2] * S[t][2][c])) for c in range(E)] for t in range(T)]
        o = []
        for r in v:
            s = f32(1.0 / math.sqrt(sum(x * x for x in r) / E + EPS))
            o.append([f32(f32(s * x) * g[i]) for i, x in enumerate(r)])
        outs.append(o)
    return S, outs

def next_reads(i):
    if i + 1 >= len(layers):
        return [(head_rd, out_norm)]
    N = layers[i + 1]
    return [(N["attn"][0], N["attn_norm"])] + ([(N["moe"], N["pre_exp_norm"])] if "moe" in N else [])

def fused():
    S = [[x_in[t][:] for _ in range(3)] for t in range(T)]
    L0 = layers[0]
    S, xs = fused_step(S, None, None, None, [(L0["attn"][0], L0["attn_norm"])] + ([(L0["moe"], L0["pre_exp_norm"])] if "moe" in L0 else []))
    steps = 1
    for i, L in enumerate(layers):
        cur, shortcut = xs[0], (xs[1] if len(xs) > 1 else None)
        u = sublayer(L["w_attn"], cur)
        if "ffn" in L:
            S, xs = fused_step(S, u, L["attn"][2], L["attn"][1], [(L["ffn"][0], L["ffn_norm"])]); steps += 1
            f = sublayer(L["w_ffn"], xs[0])
            if shortcut is not None:
                f = add(f, sublayer(L["w_route"], shortcut))
            S, xs = fused_step(S, f, L["ffn"][2], L["ffn"][1], next_reads(i)); steps += 1
        else:
            S, xs = fused_step(S, u, L["attn"][2], L["attn"][1], next_reads(i)); steps += 1
    return xs[0], steps

ref = reference()
got, steps = fused()
err = max(abs(a - b) / (1.0 + abs(a)) for ra, rb in zip(ref, got) for a, b in zip(ra, rb))
n_writes = sum(1 + ("ffn" in L) for L in layers)
n_reads = sum(1 + ("moe" in L) + ("ffn" in L) for L in layers) + 1
print(f"blocks={len(layers)} writes={n_writes} reads={n_reads}; unfused = {n_writes + n_reads} residual ops, fused = {steps} launches")
print(f"max |fused - reference| / (1 + |ref|) = {err:.3e}")
assert steps == 1 + n_writes
assert err < 5e-6, "fused schedule does not match the reference graph"

# tokens are independent: NaN in one stream element poisons only its own token, and a zero coefficient times inf gives NaN as unfused
S = [[x_in[t][:] for _ in range(3)] for t in range(T)]; S[T - 1][1][3] = float("nan")
S2, xs = fused_step(S, x_in, [[0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]], [1, 1, 1], [(head_rd, out_norm)])
assert not any(math.isnan(v) for t in range(T - 1) for v in xs[0][t]) and all(math.isnan(v) for v in xs[0][T - 1])
print("a NaN stream element poisons only its own token: OK")
