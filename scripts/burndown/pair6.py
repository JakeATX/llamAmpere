#!/usr/bin/env python3
"""pair6.py vis|visdeep|dgate|mtpq4|mtpkvc: 6 paired seeds (visdeep, mtpq4: 4), arm order A B | B A | A B, one card. A suspect row never leaves one arm only: its seed is replaced in
BOTH arms by a new seed of the same type (at most 2 replacements, 1 of 4, every original row stays printed); still suspect = INVALID-SUSPECT.
The two halves share the pairing, printing and rerun rule; only the runner (srvab.py / tqab.sh) and the verdict differ.
env: TAG, OUT (vis), BIN, WANT_SHA, AENV_A, AENV_B, ENGAGE_B; vis also MODEL, ARGS, COMBOS 'name:image|-:prompt[:context file],...', NPROMPT 'lo,hi' tokens. ALT=1 (2 combos, 6 seeds): one boot per row, arms and prompt types
alternate seed by seed. A_DEC 'lo,hi': arm A mean must lie there, else the baseline is not the intended config. Last line: VERDICT."""
import json, math, os, re, statistics as st, subprocess, sys

E = os.environ; KIND = sys.argv[1]; W = os.path.dirname(os.path.abspath(__file__)); TAG = E['TAG']
TQ = E.get('TQ', '/mnt/data/surge/wq/tq'); NS = 4 if KIND in ('visdeep', 'mtpq4') else 6; MAXREP = NS // 3; rows = {}
DLO, DHI = (float(x) for x in E.get('DEC_OK', '15,170').split(','))
NPL, NPH = (int(x) for x in E.get('NPROMPT', '1,1000000').split(','))


def die(m):
    print('VERDICT INVALID ' + m); sys.exit(0)


def run(cmd, env):
    p = subprocess.Popen(cmd, env={k: v for k, v in {**E, **env}.items() if v is not None}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace'); out = []
    for ln in p.stdout:
        # the inner runners print their own VERDICT lines: renamed, so that only this script's last line is the row's verdict
        print(re.sub(r'^VERDICT', 'INNER', ln), end='', flush=True); out.append(ln)
    return p.wait(), ''.join(out)


def selfrep(t, n=8):
    w = t.split(); g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def run_srv(name, img, prompt, ctx, seeds, order, tag):
    out = f'{E["OUT"]}/{tag}'
    rc, txt = run([sys.executable, f'{W}/srvab.py'], dict(OUT=out, TAG=f'{TAG}-{tag}', MODE='speed', IMG='' if img == '-' else img, PROMPT=prompt, CTX_FILE=ctx, VISITS=' '.join(order),
                  SEEDS=','.join(map(str, seeds)), SUSPECT_PCT='1000', DEC_RANGE='1,1000'))
    if rc:
        die(f'{tag}: srvab rc={rc}')
    for k, arm in enumerate(order, 1):
        r = json.load(open(f'{out}/v{k}.{arm}/cells.json'))
        if r['err'] or r['bad'] or r['peak'] > 23552 or r['engaged'] != (arm == 'B') or not r['req_ok'] or len(r['cells']) != len(seeds):
            die(f'{tag} v{k}.{arm}: err={r["err"]!r} bad={r["bad"]!r} peak={r["peak"]} engaged={r["engaged"]} required lines={r["req_ok"]}')
        for _, s, c in r['cells']:
            acc = c['draft_acc'] / c['draft_n'] if c['draft_n'] else None; why = []; sr = max(selfrep(t) for t in c['texts'])
            if (c['n_gen'] or 0) < 5120: why.append(f'only {c["n_gen"]} tokens')
            if sr > 0.15: why.append(f'repeats itself {sr:.2f}')
            if (KIND in ('dgate', 'mtpq4') or arm == 'B') != (acc is not None): why.append('drafter state wrong')
            if KIND != 'dgate' and acc is not None and acc > 0.85: why.append(f'acceptance {acc:.2f}')
            if c['copy8'] > 0.30: why.append(f'copies the prompt {c["copy8"]:.2f}')
            if not NPL <= c['n_prompt'] <= NPH: why.append(f'prompt {c["n_prompt"]} tokens')
            if not DLO <= (c['dec'] or 0) <= DHI: why.append(f'decode {c["dec"]}')
            # a round gives the accepted drafts + 1 token, so rounds = tokens - accepted
            tpr = c['n_gen'] / (c['n_gen'] - c['draft_acc']) if acc is not None else None
            rows[arm, s] = dict(type=name, dec=c['dec'] or 0, acc=acc, tpr=tpr, why=why, pp=c['pp'], peak=r['peak'], n=c['n_gen'], np=c['n_prompt'], turns=c.get('turns', 1))


def run_kvc(seed0, spv, visits, tag):
    env = dict(BIN=None, WANT_SHA=None, OUT=None, TAG=tag, P='24dense', PROFILE='q88v2', DPLEN='100000', SPV=str(spv), SEED0=str(seed0), VISITS=visits,
               ABIN_A=E['BIN'], ABIN_B=E['BIN'], WANT_SHA_A=E['WANT_SHA'], WANT_SHA_B=E['WANT_SHA'])
    rc, txt = run(['bash', f'{TQ}/h/tqab.sh'], env)
    fail = re.findall(r'^.*(?:\bFAIL\b|Traceback|XID \d|OVER-23552).*$', txt, re.M)
    if rc or fail or 'JOB_DONE' not in txt:
        die(f'{tag}: tqab rc={rc} {fail[0][:160] if fail else ""}')
    open(f'{TQ}/out/{tag}/pair6.log', 'w').write(txt)
    red = set()
    if spv == 2:   # the standard verdict tool also checks text reuse; shown as INNER, its flagged seeds are replaced here
        red = {(a, int(s)) for a, s in re.findall(r'REDUND arm ([AB]) seed (\d+)', run([sys.executable, f'{TQ}/h/tqverdict.py', f'{TQ}/out/{tag}/pair6.log', 'full'], {})[1])}
    n = {'A': 0, 'B': 0}
    for arm in visits.split():
        n[arm] += 1
        for r in json.load(open(f'{TQ}/out/{tag}/d100k.{arm}.p{n[arm]}/result.json'))['rows']:
            why = []
            if not r.get('valid') or r['generated'] < 5120: why.append(f'invalid / {r["generated"]} tokens')
            if r.get('suspect') or r.get('guard') != 'OK' or r.get('copy_invalid'): why.append(f'guard {r.get("guard")}')
            if r.get('range_check'): why.append(f'range {r["range_check"]}')
            if (arm, r['seed']) in red: why.append('text reuse')
            rows[arm, r['seed']] = dict(type=r['type'], dec=r['decode_tok_s'], acc=r['guard_accept'], tpr=r['guard_tok_round'], why=why)


def suspects(seeds):
    return [s for s in seeds if any(rows.get((a, s), {'why': ['missing']})['why'] for a in 'AB')]


def rerun(seeds, fn, step):
    out = list(seeds); bad = suspects(seeds)
    for s in bad:
        print(f'SUSPECT seed {s}: ' + '; '.join(f'{a} {rows[a, s]["why"]}' for a in 'AB' if (a, s) in rows and rows[a, s]['why']) + f' -> both arms again with seed {s + step}')
    if len(bad) > MAXREP:
        print(f'VERDICT INVALID-SUSPECT {len(bad)} of {NS} seeds suspect (max {MAXREP} replacements): the test is wrong, not the feature'); sys.exit(0)
    for i, s in enumerate(bad):
        fn(s, s + step, ['B', 'A'] if i % 2 == 0 else ['A', 'B']); out[out.index(s)] = s + step
    if suspects(out):
        print(f'VERDICT INVALID-SUSPECT replacement seed(s) {suspects(out)} suspect too'); sys.exit(0)
    return out


def pairs(seeds, ntypes):
    for s in seeds:
        a, b = rows['A', s], rows['B', s]
        if a['type'] != b['type']: die(f'seed {s} has type {a["type"]} in A and {b["type"]} in B')
        x = f' ms/round A {1000 * a["tpr"] / a["dec"]:.2f} B {1000 * b["tpr"] / b["dec"]:.2f}' if a['tpr'] and b['tpr'] else ''
        if a.get('pp'): x += f' prefill A {a["pp"]:.0f} B {b["pp"]:.0f} ({a["np"]} tok) peak A {a["peak"]} B {b["peak"]} MiB tokens {a["n"]}/{b["n"]} turns {a["turns"]}/{b["turns"]}'
        print(f'PAIR seed {s} {a["type"]} A {a["dec"]:.2f} B {b["dec"]:.2f} ({100 * (b["dec"] / a["dec"] - 1):+.2f}%) acc A {a["acc"] and round(a["acc"], 3)} B {b["acc"] and round(b["acc"], 3)}{x}')
    cnt = {}
    for s in seeds: cnt[rows['A', s]['type']] = cnt.get(rows['A', s]['type'], 0) + 1
    if len(cnt) != ntypes or set(cnt.values()) != {NS // ntypes}: die(f'types not balanced: {cnt}')


def stat(name, v):
    m = st.mean(v); h = {4: 3.182, 6: 2.571}[len(v)] * st.stdev(v) / math.sqrt(len(v))   # paired t, n - 1 degrees of freedom
    print(f'STAT {name} mean {m:+.2f}% 95% CI {m - h:+.2f}..{m + h:+.2f}'); return m, m - h, m + h


if E.get('DRY') == '1':
    print('VERDICT DRY ok'); sys.exit(0)
if KIND != 'mtpkvc':
    combos = [(c.split(':') + [''])[:4] for c in E['COMBOS'].split(',')]; seeds = list(range(1, NS + 1)); of = {}; per = NS // len(combos)
    if E.get('ALT') == '1':
        # code AB, docs BA, docs AB, code BA, code AB, docs BA: a slow drift hits both arms and both types alike
        for s, i, o in zip(seeds, (0, 1, 1, 0, 0, 1), ('AB', 'BA', 'AB', 'BA', 'AB', 'BA')):
            of[s] = tuple(combos[i]); run_srv(*combos[i], [s], o, f's{s}')
    else:
        for i, (n, im, pr, cx) in enumerate(combos):
            ss = seeds[per * i:per * (i + 1)]; of.update({s: (n, im, pr, cx) for s in ss}); run_srv(n, im, pr, cx, ss, 'BA' if i % 2 else 'AB', n)
    seeds = rerun(seeds, lambda s, t, o: run_srv(*of[s], [t], o, f'{of[s][0]}-R{t}'), 10); pairs(seeds, len(combos))
    ratio = lambda f: [100 * (f(rows['B', s]) / f(rows['A', s]) - 1) for s in seeds]
    d = ratio(lambda r: r['dec']); m, lo, hi = stat('decode B/A', d); up = sum(x > 0 for x in d)
    ty = {t: st.mean(x for s, x in zip(seeds, d) if rows['A', s]['type'] == t) for t in {rows['A', s]['type'] for s in seeds}}
    print('TYPES ' + ' '.join(f'{t} {x:+.1f}%' for t, x in sorted(ty.items())))
    nums = f'decode {m:+.1f}% (95% CI {lo:+.1f}..{hi:+.1f}), {up}/{NS} pairs faster, worst type {min(ty.values()):+.1f}%'
    if KIND == 'vis':
        w = 'PASS' if lo > 1 and up >= 5 and min(ty.values()) > 0 else 'FAIL' if m < 0 or min(ty.values()) < 0 else 'HOLD'
    elif KIND == 'visdeep':
        p = stat('prefill B/A', ratio(lambda r: r['pp']))[0]; tm = ratio(lambda r: r['np'] / r['pp'] + 5200 / r['dec']); stat('turn time B/A (prefill + 5,200 tokens)', tm)
        kv = E.get('KVCOVER', 'UNKNOWN'); pk = [max(rows[a, s]['peak'] for s in seeds) for a in 'AB']
        w = 'FAIL' if m < 0 or st.mean(tm) > 0 else 'PASS' if up == NS and max(tm) < 0 and p >= -10 and kv == 'YES' else 'HOLD'
        nums += f', prefill {p:+.1f}%, turn time {st.mean(tm):+.1f}%, peak A {pk[0]} B {pk[1]} MiB, drafter KV covers the text before the image: {kv}'
    elif KIND == 'mtpq4':
        da = [100 * (rows['B', s]['acc'] - rows['A', s]['acc']) for s in seeds]; h = 3.182 * st.stdev(da) / 2; am = st.mean(da)
        q = stat('ms per round B/A', ratio(lambda r: r['tpr'] / r['dec']))[0]; pk = [max(rows[a, s]['peak'] for s in seeds) for a in 'AB']
        w = 'INVALID-SUSPECT' if abs(m) > 10 else 'LOSS' if hi < 0 or am + h < -1 else 'PASS' if am >= -1 and m >= 0 else 'UNRESOLVED'
        nums += f'; acceptance {am:+.2f} points (95% CI {am - h:+.2f}..{am + h:+.2f}), ms/round {q:+.1f}%, peak A {pk[0]} B {pk[1]} MiB'
    else:
        r = stat('tok/round B/A', ratio(lambda r: r['tpr']))[0]; q = stat('ms per round B/A', ratio(lambda r: r['tpr'] / r['dec']))[0]
        w = 'INVALID-SUSPECT' if abs(m) > 10 else 'GAIN' if lo > 0 and min(ty.values()) > 0 else 'LOSS' if hi < 0 else 'UNRESOLVED'
        nums += f'; tok/round {r:+.1f}%, ms/round {q:+.1f}%'
        # arm A alone must be steady: its ms per round within one prompt type may not spread more than 10%
        spr = max(100 * (max(v) / min(v) - 1) for v in ([1000 * rows['A', s]['tpr'] / rows['A', s]['dec'] for s in seeds if rows['A', s]['type'] == t] for t in ty))
        am = st.mean(rows['A', s]['dec'] for s in seeds); alo, ahi = (float(x) for x in E.get('A_DEC', '1,1000').split(','))
        nums = f'A {am:.1f} tok/s, A ms/round spread {spr:.1f}%; ' + nums
        if not alo <= am <= ahi: w = 'INVALID-BASELINE'
        elif spr > 10: w = 'HOLD-DRIFT'
    print(f'VERDICT {w} {nums}')
else:
    run_kvc(1, 2, 'A B B A A B', TAG)
    seeds = rerun([1, 2, 3, 4, 5, 6], lambda s, t, o: run_kvc(t, 1, ' '.join(o), f'{TAG}-R{t}'), 6); pairs(seeds, 3)
    d, dl, dh = stat('decode B/A', [100 * (rows['B', s]['dec'] / rows['A', s]['dec'] - 1) for s in seeds])
    q = [100 * ((rows['B', s]['tpr'] / rows['B', s]['dec']) / (rows['A', s]['tpr'] / rows['A', s]['dec']) - 1) for s in seeds]
    t, tl, th = stat('ms per round B/A', q); nums = f'ms/round {t:+.2f}% (95% CI {tl:+.2f}..{th:+.2f}), decode {d:+.2f}% (95% CI {dl:+.2f}..{dh:+.2f})'
    if abs(d) > 10: w = 'INVALID-SUSPECT'
    elif th < 0 and dh > 0: w = 'GAIN'
    elif tl > 0 or dh < 0: w = 'LOSS'
    else: w = 'UNRESOLVED'
    print(f'VERDICT {w} {nums}, 6 pairs, 3 types x 2')
