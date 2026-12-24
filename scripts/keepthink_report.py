#!/usr/bin/env python3
"""KEEPTHINK A/B report: reads keepthink_ab.sh output (<out>/<arm>-<mode>-<tag>-s<seed>.jsonl + <arm>-s<seed>.server.log)
and prints per-arm numbers plus the verdict of the rule written below BEFORE any data (pre-registered, KEEPTHINK lane).

Arms: A = LLAMA_SERVER_KEEP_THINKING unset, client drops reasoning (dropall); B = flag on, same client;
      K = flag unset, client sends reasoning back (keep) = what B must reproduce; O = base binary, flag unset (identity).

Pre-registered rule (Jake 12-21: default ON only if quality is not worse beyond noise AND follow-up latency improves):
  ENGAGE  : every B server log has "[KEEPTHINK] ENGAGED" and >= 1 "[KEEPTHINK] engage" line per follow-up request on
            >= 80% of follow-ups; no A/K/O log has a KEEPTHINK engage line. Else verdict INVALID (fix the row, not the code).
  LATENCY : improves = mean follow-up TTFT (every request after the first of a session) of B below A on EVERY seed of
            the mode, and pooled B/A <= 0.95 (a 5% margin over same-card run-to-run TTFT noise).
  QUALITY : (tasks mode, per project group) turn passes summed over the seeds of the group. noise floor = max(2 turns,
            A seed-to-seed spread |A_first - A_last| in the group). not worse = pass(B) >= pass(A) - floor, in every
            group. B vs K is printed when K ran.
  VERDICT : DEFAULT-ON-CANDIDATE when ENGAGE ok, LATENCY improves in every speed/tasks group, QUALITY not worse;
            STAY-OFF when ENGAGE ok and LATENCY does not improve or QUALITY is worse; a screen (2 seeds) that passes only
            says BOOST (3 projects x 3 seeds, or 6 seeds for speed) before any default flip.
  Session wall time and context growth are reported, not gated (Jake's rule names follow-up latency); a slower wall
  time is flagged for the decision.
"""
import glob, json, os, re, sys
from collections import defaultdict

def load(path):
    rows, turns, summ = [], [], None
    for line in open(path):
        line = line.strip()
        if not line.startswith('{'):
            continue
        d = json.loads(line)
        if 'summary' in d:
            summ = d['summary']
        elif 'turn_result' in d:
            turns.append(d['turn_result'])
        else:
            rows.append(d)
    return rows, turns, summ

def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float('nan')

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    runs = defaultdict(dict)  # (mode, tag) -> {(arm, seed): (rows, turns, summ)}
    for p in sorted(glob.glob(os.path.join(out, '*-s*.jsonl'))):
        m = re.match(r'([A-Z])-(speed|tasks)-(.+)-s(\d+)\.jsonl$', os.path.basename(p))
        if not m:
            continue
        arm, mode, tag, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        runs[(mode, tag)][(arm, seed)] = load(p)

    # engage evidence from the server logs
    eng_ok, notes = True, []
    n_followups_b = 0
    for (mode, tag), d in runs.items():
        for (arm, seed), (rows, _, _) in d.items():
            if arm == 'B':
                n_followups_b += max(0, len(rows) - 1)
    logs = defaultdict(lambda: [0, 0, 0, 0])  # arm -> [ENGAGED, engage lines, MISS, saved tokens]
    for p in glob.glob(os.path.join(out, '*.server.log')):
        arm = os.path.basename(p)[0]
        for line in open(p, errors='replace'):
            if '[KEEPTHINK] ENGAGED' in line:
                logs[arm][0] += 1
            if '[KEEPTHINK] engage:' in line:
                logs[arm][1] += 1
                logs[arm][2] += 'MISS' in line
                m = re.search(r'prefill saved >= (\d+)', line)
                logs[arm][3] += int(m.group(1)) if m else 0
    if logs['B'][0] == 0 or logs['B'][1] < 0.8 * n_followups_b:
        eng_ok = False
        notes.append('B engage lines %d for %d follow-ups (ENGAGED %d)' % (logs['B'][1], n_followups_b, logs['B'][0]))
    for arm in 'AKO':
        if logs[arm][1] or logs[arm][0]:
            eng_ok = False
            notes.append('arm %s has KEEPTHINK engage lines' % arm)
    print('ENGAGE: %s; B engage lines %d (MISS %d, prefill saved %d tokens) for %d follow-ups %s' % (
        'ok' if eng_ok else 'FAIL', logs['B'][1], logs['B'][2], logs['B'][3], n_followups_b, '; '.join(notes)))

    lat_ok_all, qual_ok_all, any_lat = True, True, False
    for (mode, tag), d in sorted(runs.items()):
        seeds = sorted({s for (_, s) in d})
        print('\n== %s %s, seeds %s' % (mode, tag, seeds))
        print('arm seed  req  followup_ttft_mean_s  turnstart_ttft_mean_s  session_wall_s  reread_followups  ctx_turn_start(first..last)  turn_pass')
        for (arm, seed) in sorted(d):
            rows, turns, s = d[(arm, seed)]
            if not s:
                print('%s   %d    incomplete (no summary line)' % (arm, seed))
                continue
            cts = s['ctx_at_turn_start']
            print('%s   %d   %4d  %20.3f  %21.3f  %14.1f  %16d  %s  %s' % (
                arm, seed, s['n_requests'], s['followup_ttft_mean_s'] or float('nan'), s['turnstart_ttft_mean_s'] or float('nan'),
                s['session_wall_s'], s['followup_reread_sum'], '%d..%d (x%.2f)' % (cts[0], cts[-1], cts[-1] / max(1, cts[0])) if cts else '-',
                '%d/%d' % (s['n_turn_pass'], len(s['turn_pass'])) if s['turn_pass'] else '-'))
        # latency
        per_seed, pooled_a, pooled_b = [], [], []
        for sd in seeds:
            a, b = d.get(('A', sd)), d.get(('B', sd))
            if not (a and b and a[2] and b[2]):
                continue
            fa, fb = a[2]['followup_ttft_mean_s'], b[2]['followup_ttft_mean_s']
            per_seed.append((sd, fa, fb))
            pooled_a += [r['ttft_s'] for r in a[0][1:]]
            pooled_b += [r['ttft_s'] for r in b[0][1:]]
        if per_seed:
            any_lat = True
            ratio = mean(pooled_b) / mean(pooled_a) if pooled_a else float('nan')
            lat_ok = all(fb < fa for _, fa, fb in per_seed) and ratio <= 0.95
            lat_ok_all = lat_ok_all and lat_ok
            wa = sum(d[('A', s)][2]['session_wall_s'] for s, _, _ in per_seed)
            wb = sum(d[('B', s)][2]['session_wall_s'] for s, _, _ in per_seed)
            ca = mean([d[('A', s)][2]['final_prompt_tokens'] for s, _, _ in per_seed])
            cb = mean([d[('B', s)][2]['final_prompt_tokens'] for s, _, _ in per_seed])
            print('LATENCY: follow-up TTFT B/A pooled %.3f, per seed %s -> %s' % (
                ratio, ', '.join('s%d %.2f/%.2f s' % x for x in per_seed), 'IMPROVES' if lat_ok else 'does not improve'))
            print('WALL (reported, not gated): B/A %.3f (%.0f / %.0f s)%s' % (wb / wa, wb, wa, '  FLAG: B slower' if wb > wa * 1.03 else ''))
            print('CONTEXT growth: final prompt tokens A %.0f, B %.0f (B/A %.3f)' % (ca, cb, cb / ca if ca else float('nan')))
        # quality
        if mode == 'tasks':
            def passes(arm):
                return {sd: d[(arm, sd)][2]['n_turn_pass'] for sd in seeds if d.get((arm, sd)) and d[(arm, sd)][2]}
            pa, pb, pk = passes('A'), passes('B'), passes('K')
            common = sorted(set(pa) & set(pb))
            if common:
                sa, sb = sum(pa[s] for s in common), sum(pb[s] for s in common)
                spread = abs(pa[common[0]] - pa[common[-1]]) if len(common) > 1 else 0
                floor = max(2, spread)
                ok = sb >= sa - floor
                qual_ok_all = qual_ok_all and ok
                print('QUALITY: turn passes A %d, B %d over seeds %s; noise floor %d (A seed spread %d) -> %s' % (
                    sa, sb, common, floor, spread, 'not worse' if ok else 'WORSE'))
                if set(pk) & set(pb):
                    ck = sorted(set(pk) & set(pb))
                    print('QUALITY B vs K (client keeps reasoning): K %d, B %d over seeds %s' % (
                        sum(pk[s] for s in ck), sum(pb[s] for s in ck), ck))
        # B vs K identity (same prompt by construction): per request prompt tokens
        for sd in seeds:
            b, k = d.get(('B', sd)), d.get(('K', sd))
            if not (b and k):
                continue
            n_same, n = 0, 0
            for rb, rk in zip(b[0], k[0]):
                n += 1
                if rb['prompt_tokens'] != rk['prompt_tokens'] or rb['predicted_n'] != rk['predicted_n']:
                    break
                n_same += 1
            print('B vs K seed %d: %d of %d requests with equal prompt tokens and reply length before the first difference' % (sd, n_same, min(len(b[0]), len(k[0]))))
        for sd in seeds:
            o, a = d.get(('O', sd)), d.get(('A', sd))
            if not (o and a):
                continue
            same = all(ro['prompt_tokens'] == ra['prompt_tokens'] and ro['cache_n'] == ra['cache_n'] and ro['predicted_n'] == ra['predicted_n']
                       for ro, ra in zip(o[0], a[0])) and len(o[0]) == len(a[0])
            print('IDENTITY O vs A seed %d (flag off vs base): %s' % (sd, 'IDENTICAL' if same else 'DIFFERENT'))

    if not eng_ok:
        verdict = 'INVALID (engage evidence missing or wrong arm engaged)'
    elif not any_lat:
        verdict = 'INCOMPLETE'
    elif lat_ok_all and qual_ok_all:
        verdict = 'DEFAULT-ON-CANDIDATE (screen: BOOST before any default flip)'
    else:
        verdict = 'STAY-OFF (%s)' % ', '.join(x for x, bad in (('latency does not improve', not lat_ok_all), ('quality worse', not qual_ok_all)) if bad)
    print('\nVERDICT: ' + verdict)

if __name__ == '__main__':
    main()
