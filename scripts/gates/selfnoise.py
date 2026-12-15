#!/usr/bin/env python3
"""KLM-SELFNOISE helper: A-vs-A control cell for the KLD gates (one shared implementation).

Run as: python3 -I selfnoise.py <cmd> ...   (stdlib only)
  ppl     A2.log A3.log                        parse two llama-perplexity logs scored against arm A's logits
  kld     DIR REF A2 A3 [WANT_TRAJ]            compare <arm>.ub<N>.<traj>.csv (llama-kld-depth); REF in DIR, A2/A3 in DIR or DIR/sn
  kpair   KPANEL.txt                           the |delta| of the 'KPAIR B-A' line as a plain decimal (NA when absent)
  verdict --bar B --self-kld X [...]           judge: OK / WARN-UBNOISE / WARN-NONDET / FAIL-STANDS / INVALID-SELFNOISE / INVALID-PARSE

Rules (backlog KLM-SELFNOISE, written before data; COORD call 12-15 for the FAIL case):
  - self-noise > 0.1 x bar (strict >, unrounded) -> INVALID-SELFNOISE, unless B-vs-A exceeds the bar by more than 10 x the self-noise:
    then FAIL-STANDS (the gate keeps its FAIL-KLD and carries a self-noise note). A clear FAIL is never hidden.
  - non-finite / unreadable / empty / partial-trajectory control output -> INVALID-SELFNOISE with the reason. Never a silent skip.
  - other-ub cell above the limit, or an A2 that is not bit-identical to A (kld mode) -> WARN only.
Self-noise statistic:
  ppl mode: KLD(A2||A) straight from llama-perplexity (every term >= 0, cannot cancel).
  kld mode: max(|pooled mean delta|, 2 x row-level SE of the per-row KLD difference, worst single trajectory |mean delta|), all vs the teacher
  (the gate's own quantity, but with two terms that cannot be hidden by a mean that cancels). Also printed: mean |row diff|.
All printed numbers are plain decimals (no scientific notation).
"""
import csv, glob, math, os, re, statistics as st, sys

NA = 'NA'
ROW_EPS = 1e-9  # a row-level KLD difference above this = A2 is not bit-identical to A (csv holds 7 decimals)


def f9(x):
    return NA if x is None else '%.9f' % x


def f7(x):
    return NA if x is None else '%.7f' % x


def f3(x):
    return NA if x is None else '%.3f' % x


def fin(x):
    return x is not None and math.isfinite(x)


def rd_ppl(path):
    """(KLD, same-top-1 %) of a llama-perplexity --kl-divergence log; None when a line is missing or not a finite number."""
    try:
        t = open(path, errors='replace').read()
    except OSError:
        return None, None
    num = r'(-?[0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?)'
    k = re.findall(r'Mean +KLD: *' + num, t)
    s = re.findall(r'Same top p: *' + num, t)
    kv = float(k[-1]) if k else None
    sv = float(s[-1]) if s else None
    # %10.6lf prints -0.000000 for a noise-free run: a value <= 0 is zero noise
    return (max(0.0, kv) if fin(kv) else None), (sv if fin(sv) else None)


def cmd_ppl(a2, a3):
    (k2, s2), (k3, s3) = rd_ppl(a2), rd_ppl(a3)
    print('self_kld=%s self_top1=%s ub_kld=%s ub_top1=%s n=NA' % (f9(k2), f3(s2), f9(k3), f3(s3)))


def load_csv(dirs):
    """({arm: {traj: [(kld, same_top|None), ...]}}, {arm: reason}) for <arm>.<ub>.<traj>.csv (the kpanel.py naming).
    A file with a non-finite or empty kld field, or an unreadable file, marks the arm bad (never skipped silently)."""
    P, bad = {}, {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, '*.csv'))):
            parts = os.path.basename(f)[:-4].split('.', 2)
            if len(parts) != 3:
                continue
            arm, _ub, t = parts
            rows = []
            try:
                with open(f, newline='') as fh:
                    for r in csv.DictReader(fh):
                        kv = float(r['kld'])
                        if not math.isfinite(kv):
                            raise ValueError('non-finite')
                        stp = r.get('same_top')
                        rows.append((kv, None if stp in (None, '') else int(float(stp))))
            except (ValueError, KeyError, TypeError, OSError) as e:
                bad.setdefault(arm, '%s_%s_unusable_csv(%s)' % (arm, t, type(e).__name__ if str(e) == '' else str(e).replace(' ', '_')[:30]))
                continue
            P.setdefault(arm, {})[t] = rows
    return P, bad


def pair(P, bad, ref, arm, want):
    """Stats of arm vs ref (both KLD vs the teacher). Returns dict(err=...) when unusable."""
    for a in (ref, arm):
        if a in bad:
            return dict(err=bad[a])
    if arm not in P:
        return dict(err='%s_has_no_csv' % arm)
    if ref not in P:
        return dict(err='%s_has_no_csv' % ref)
    ts = sorted(t for t in P[arm] if t in P[ref] and len(P[arm][t]) == len(P[ref][t]) and P[ref][t])
    dropped = [t for t in sorted(set(P[ref]) | set(P[arm])) if t not in ts]
    if not ts:
        return dict(err='no_complete_trajectory', dropped=dropped)
    x, ad, flips, nflip, tdelta = [], 0.0, 0, 0, 0.0
    sflag = True
    for t in ts:
        a, r = P[arm][t], P[ref][t]
        xt = [p[0] - q[0] for p, q in zip(a, r)]
        x += xt
        ad += sum(abs(v) for v in xt)
        tdelta = max(tdelta, abs(sum(xt) / len(xt)))
        if any(p[1] is None or q[1] is None for p, q in zip(a, r)):
            sflag = False
        else:
            flips += sum(1 for p, q in zip(a, r) if p[1] != q[1])
    n = len(x)
    mean = sum(x) / n
    se = st.stdev(x) / math.sqrt(n) if n > 1 else 0.0
    return dict(delta=abs(mean), se=se, stat=max(abs(mean), 2.0 * se, tdelta), tdelta=tdelta, rowdiff=ad / n,
                flips=flips if sflag else None, n=n, ntraj=len(ts), dropped=dropped)


def cmd_kld(d, ref, a2, a3, want='NA'):
    P, bad = load_csv([d, os.path.join(d, 'sn')])
    s, u = pair(P, bad, ref, a2, want), pair(P, bad, ref, a3, want)
    def top1(x):  # UPPER bound on A2-vs-A top-1 agreement: only flips of the same_top-vs-teacher flag are visible
        return None if x.get('flips') is None else 100.0 * (1.0 - x['flips'] / x['n'])
    def g(x, k):
        return None if 'err' in x else x[k]
    dr = ','.join(s.get('dropped') or []) or 'none'
    err = s.get('err', 'none'); uerr = u.get('err', 'none')
    print('self_kld=%s self_top1=%s ub_kld=%s ub_top1=%s n=%s self_delta=%s self_se=%s self_rowdiff=%s ub_rowdiff=%s ntraj=%s want=%s dropped=%s err=%s ub_err=%s' % (
        f9(g(s, 'stat')), f3(top1(s) if 'err' not in s else None), f9(g(u, 'stat')), f3(top1(u) if 'err' not in u else None),
        s.get('n', 'NA'), f9(g(s, 'delta')), f9(g(s, 'se')), f9(g(s, 'rowdiff')), f9(g(u, 'rowdiff')),
        s.get('ntraj', 0), want, dr, err, uerr))


def cmd_kpair(path):
    try:
        for line in open(path, errors='replace'):
            m = re.match(r'KPAIR B-A:.*? delta=([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)', line)
            if m and math.isfinite(float(m.group(1))):
                print('%.9f' % abs(float(m.group(1)))); return
    except (OSError, ValueError):
        pass
    print(NA)


def fl(x):
    if x in (None, NA, '', 'none'):
        return None
    return float(x)


def cmd_verdict(argv):
    keys = ('self_kld', 'self_top1', 'ub_kld', 'ub_top1', 'n', 'self_delta', 'self_se', 'self_rowdiff', 'ub_rowdiff',
            'ntraj', 'want', 'dropped', 'err', 'ub_err', 'bvsa')
    o = dict(bar='0.0001', mode='ppl', ubn='?', **{k: NA for k in keys})
    if len(argv) % 2:
        print('INVALID-PARSE odd number of arguments'); return 4
    for i in range(0, len(argv), 2):
        k = argv[i].lstrip('-').replace('-', '_')
        if k not in o:
            print('INVALID-PARSE unknown option', argv[i]); return 4
        o[k] = argv[i + 1]
    try:
        bar = float(o['bar']); sk, st1, uk, ut1 = fl(o['self_kld']), fl(o['self_top1']), fl(o['ub_kld']), fl(o['ub_top1'])
        bv = fl(o['bvsa']); rd = fl(o['self_rowdiff'])
    except ValueError as e:
        print('INVALID-PARSE', e); return 4
    lim = 0.1 * bar
    ppl = o['mode'] == 'ppl'
    head = 'self-noise %s, B-vs-A %s, bar %s' % (f7(sk), f7(bv), f7(bar))
    if ppl:
        det = 'self KLD(A2||A) %s top1(A2 vs A; floor = stored uint16 log-probs) %s%%, ub%s KLD %s top1 %s%%, limit %s (0.1 x bar)' % (
            f7(sk), f3(st1), o['ubn'], f7(uk), f3(ut1), f7(lim))
    else:
        det = ('self-noise = max(|mean delta| %s, 2 x row SE %s, worst trajectory) vs teacher, mean |row diff| %s, same_top flips imply top1<=%s%%, '
               'trajectories %s of %s (dropped: %s), ub%s %s top1<=%s%%, limit %s (0.1 x bar)') % (
            f7(fl(o['self_delta'])), f7(None if fl(o['self_se']) is None else 2 * fl(o['self_se'])),
            f7(rd), f3(st1), o['ntraj'], o['want'], o['dropped'], o['ubn'], f7(uk), f3(ut1), f7(lim))
    if o['err'] not in ('none', NA):
        print('INVALID-SELFNOISE %s: control cell output unusable (%s); %s' % (head, o['err'], det)); return 4
    if not fin(sk):
        print('INVALID-SELFNOISE %s: no finite self-noise value parsed from the A2 cell; %s' % (head, det)); return 4
    if not ppl:
        try:
            nt, want = int(o['ntraj']), (None if o['want'] == NA else int(o['want']))
        except ValueError:
            print('INVALID-SELFNOISE %s: trajectory count unreadable; %s' % (head, det)); return 4
        if o['dropped'] != 'none' or (want is not None and nt != want):
            print('INVALID-SELFNOISE %s: partial control cell (%d of %s trajectories usable, dropped: %s); %s' % (head, nt, want, o['dropped'], det)); return 4
    if round(sk, 9) > round(lim, 9):
        if fin(bv) and round(bv - bar, 9) > round(10.0 * sk, 9):
            print('FAIL-STANDS %s: self-noise above the limit %s but B-vs-A exceeds the bar by more than 10 x self-noise, so the FAIL stands; %s' % (head, f7(lim), det)); return 0
        print('INVALID-SELFNOISE %s: self-noise > %s (0.1 x bar), the gate cannot resolve its bar and B-vs-A is not within 10 x self-noise above it; %s' % (head, f7(lim), det)); return 4
    notes = []
    if not fin(uk) or o['ub_err'] not in ('none', NA):
        notes.append('ub cell unusable (%s)' % o['ub_err'])
        st_ = 'WARN-UBNOISE'
    elif round(uk, 9) > round(lim, 9):
        notes.append('batch-width KLD %s > %s (a lever that changes the effective batch width sits inside this noise)' % (f7(uk), f7(lim))); st_ = 'WARN-UBNOISE'
    else:
        st_ = 'OK'
    if not ppl and rd is not None and rd > ROW_EPS:
        notes.append('A2 is not bit-identical to A (mean |row diff| %s) though the mean resolves the bar' % f7(rd))
        if st_ == 'OK':
            st_ = 'WARN-NONDET'
    print('%s %s%s; %s' % (st_, head, ('; ' + '; '.join(notes)) if notes else '', det)); return 0


def main(a):
    if len(a) >= 3 and a[0] == 'ppl':
        cmd_ppl(a[1], a[2]); return 0
    if len(a) in (5, 6) and a[0] == 'kld':
        cmd_kld(*a[1:]); return 0
    if len(a) == 2 and a[0] == 'kpair':
        cmd_kpair(a[1]); return 0
    if a and a[0] == 'verdict':
        return cmd_verdict(a[1:])
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
