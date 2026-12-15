#!/usr/bin/env python3
"""KLM-SELFNOISE helper: A-vs-A control cell for the KLD gates (one shared implementation).

Run as: python3 -I selfnoise.py <cmd> ...   (stdlib only)
  ppl     A2.log A3.log                       parse two llama-perplexity logs scored against arm A's logits
  kld     DIR REF A2 A3 [--bar-rows N]        compare <arm>.ub<N>.<traj>.csv files (llama-kld-depth) of arm A2/A3 with arm REF
  verdict --bar B --self-kld X [...]          judge: OK / WARN-UBNOISE / INVALID-SELFNOISE (+ the printed text)

Rule (written before data, backlog KLM-SELFNOISE): self-noise > 0.1 x the bar -> INVALID-SELFNOISE.
Strict '>' : a self-noise of exactly 0.1 x bar is still valid. The other-ub cell only warns (a B-vs-A gate runs both
arms at one ub, so batch-width noise is not inside its comparison, but a lever that moves the batch width sits inside it).
All printed numbers are plain decimals (no scientific notation).
"""
import csv, glob, math, os, re, statistics as st, sys

NA = 'NA'


def f6(x):
    return NA if x is None else '%.6f' % x


def f7(x):
    return NA if x is None else '%.7f' % x


def f3(x):
    return NA if x is None else '%.3f' % x


def rd_ppl(path):
    """(KLD, same-top-1 %) of a llama-perplexity --kl-divergence log; None when a line is missing."""
    t = open(path, errors='replace').read()
    k = re.findall(r'Mean +KLD: *(-?[0-9.]+)', t)
    s = re.findall(r'Same top p: *([0-9.]+)', t)
    # %10.6lf prints -0.000000 for a noise-free run: a value <= 0 is zero noise
    return (max(0.0, float(k[-1])) if k else None), (float(s[-1]) if s else None)


def cmd_ppl(a2, a3):
    (k2, s2), (k3, s3) = rd_ppl(a2), rd_ppl(a3)
    print('self_kld=%s self_top1=%s ub_kld=%s ub_top1=%s n=NA' % (f6(k2), f3(s2), f6(k3), f3(s3)))


def load_csv(d):
    """{arm: {traj: [(kld, same_top), ...]}} for files <arm>.<ub>.<traj>.csv (the kpanel.py naming)."""
    P = {}
    for f in glob.glob(os.path.join(d, '*.csv')):
        parts = os.path.basename(f)[:-4].split('.', 2)
        if len(parts) != 3:
            continue
        arm, _ub, t = parts
        with open(f) as fh:
            P.setdefault(arm, {})[t] = [(float(r['kld']), int(float(r.get('same_top', 1)))) for r in csv.DictReader(fh)]
    return P


def pair(P, ref, arm):
    """Pooled |mean KLD(arm) - mean KLD(ref)| (the quantity the gate verdict thresholds), block SE, mean |row diff|,
    rows where same_top (student top-1 == teacher top-1) differs, n rows. None when no complete trajectory."""
    if arm not in P or ref not in P:
        return None
    ts = sorted(t for t in P[arm] if t in P[ref] and len(P[arm][t]) == len(P[ref][t]) and P[ref][t])
    if not ts:
        return None
    n = sum(len(P[ref][t]) for t in ts)
    bl, ad, flips, sa, sr = [], 0.0, 0, 0.0, 0.0
    for t in ts:
        a, r = P[arm][t], P[ref][t]
        x = [p[0] - q[0] for p, q in zip(a, r)]
        bl += [sum(x[i:i + 128]) / len(x[i:i + 128]) for i in range(0, len(x), 128)]
        ad += sum(abs(v) for v in x)
        flips += sum(1 for p, q in zip(a, r) if p[1] != q[1])
        sa += sum(p[0] for p in a)
        sr += sum(q[0] for q in r)
    se = st.stdev(bl) / math.sqrt(len(bl)) if len(bl) > 1 else 0.0
    return dict(delta=abs(sa - sr) / n, se=se, rowdiff=ad / n, flips=flips, n=n, ntraj=len(ts))


def cmd_kld(d, ref, a2, a3):
    P = load_csv(d)
    s, u = pair(P, ref, a2), pair(P, ref, a3)
    def top1(x):  # lower bound: same_top flips only count rows where the match to the TEACHER changed
        return None if x is None else 100.0 * (1.0 - x['flips'] / x['n'])
    print('self_kld=%s self_top1=%s ub_kld=%s ub_top1=%s n=%s self_se=%s self_rowdiff=%s ub_se=%s ub_rowdiff=%s' % (
        f6(s and s['delta']), f3(top1(s)), f6(u and u['delta']), f3(top1(u)), (s or u or {}).get('n', 'NA'),
        f6(s and s['se']), f6(s and s['rowdiff']), f6(u and u['se']), f6(u and u['rowdiff'])))


def fl(x):
    return None if x in (None, NA) else float(x)


def cmd_verdict(argv):
    o = dict(bar='0.0001', mode='ppl', ubn='?', **{k: NA for k in ('self_kld', 'self_top1', 'ub_kld', 'ub_top1', 'n', 'self_se', 'self_rowdiff', 'ub_se', 'ub_rowdiff')})
    i = 0
    while i < len(argv):
        k = argv[i].lstrip('-').replace('-', '_')
        if k not in o:
            print('INVALID-PARSE unknown option', argv[i]); return 4
        o[k] = argv[i + 1]; i += 2
    bar = float(o['bar']); lim = 0.1 * bar
    sk, st1, uk, ut1 = fl(o['self_kld']), fl(o['self_top1']), fl(o['ub_kld']), fl(o['ub_top1'])
    what = 'KLD(A2||A)' if o['mode'] == 'ppl' else '|mean KLD(A2) - mean KLD(A)| vs teacher'
    txt = 'self %s %s top1 %s%%, ub%s KLD %s top1 %s%%, limit %s (0.1 x bar %s)' % (
        what, f7(sk), f3(st1), o['ubn'], f7(uk), f3(ut1), f7(lim), f7(bar))
    if sk is None:
        print('INVALID-SELFNOISE no self KLD parsed from the A2 cell;', txt); return 4
    if round(sk, 9) > round(lim, 9):
        print('INVALID-SELFNOISE self noise %s > %s: the gate cannot resolve its bar of %s;' % (f7(sk), f7(lim), f7(bar)), txt); return 4
    if uk is not None and round(uk, 9) > round(lim, 9):
        print('WARN-UBNOISE batch-width KLD %s > %s (a lever that changes the effective batch width sits inside this noise);' % (f7(uk), f7(lim)), txt); return 0
    print('OK', txt); return 0


def main(a):
    if len(a) >= 3 and a[0] == 'ppl':
        cmd_ppl(a[1], a[2]); return 0
    if len(a) == 5 and a[0] == 'kld':
        cmd_kld(*a[1:]); return 0
    if a and a[0] == 'verdict':
        return cmd_verdict(a[1:])
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
