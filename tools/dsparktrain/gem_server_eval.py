#!/usr/bin/env python3
"""GEMDRAFT real-server evaluation & calibration harness (3K / 32K / 100K, SJ-KVaRN 4/4 KV).
Mirrors inkbench.py's speed protocol (chat template, TASK + wiki.test.raw bisection to --plen tokens,
temp 1.0 / top_k 20 / top_p 0.95 / min_p 0 / repeat_penalty 1.0, multi-turn follow-ups on EOS to reach >= --npred)
while also capturing LLAMA_SPEC_ACCPOS=1 (per-depth acceptance), LLAMA_SPEC_MB_KL=512 (KL(mb||p) audit),
and calib.seq (first-turn sequences for exact offline-vs-server calibration via llama-dspark-dump).
"""
import argparse, json, math, os, re, signal, struct, subprocess, time, urllib.request
from pathlib import Path

TASK = ("Below is a long excerpt of encyclopedia articles. Write a detailed study guide for it: for every article, list the key facts, "
        "dates and people, explain how they connect, and finish with fifty exam questions with worked answers.\n\n")
FOLLOWUPS = [
    "Good. Now review everything you produced above for mistakes or gaps, then extend it with the next logical stage of the work, written out in full detail.",
    "Continue. Write out completely every remaining piece you referred to but did not fully produce, and add concrete tests or checks for each one.",
    "Now write a thorough handover document for a colleague who has to take this over tomorrow: what was done, why, how to verify it, and every open question.",
    "The colleague came back with three objections to your handover. Anticipate the three most likely objections, answer each in depth, and revise the affected parts.",
]


def post(base, path, body, timeout=7200):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def tok(base, text):
    return post(base, '/tokenize', dict(content=text, add_special=False, parse_special=True))['tokens']


def template(base, msgs):
    return post(base, '/apply-template', dict(messages=msgs, add_generation_prompt=True))['prompt']


def build_prompt(base, plen, wiki):
    text = Path(wiki).read_text()
    lo, hi = 0, min(len(text), plen * 8)
    while hi - lo > 64:
        mid = (lo + hi) // 2
        n = len(tok(base, template(base, [dict(role='user', content=TASK + text[:mid])])))
        lo, hi = (mid, hi) if n <= plen else (lo, mid)
    return tok(base, template(base, [dict(role='user', content=TASK + text[:lo])]))


def suffix_tpl(base):
    two = template(base, [dict(role='user', content='X'), dict(role='assistant', content='ZZQQ'), dict(role='user', content='FOLLOWUPMARKER')])
    return two[two.index('ZZQQ') + 4:]


def stop_proc(p):
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except Exception:
            p.terminate()
        try:
            p.wait(30)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                p.kill()


def parse_kl(log_text):
    mb_p, p_mb, infs = [], [], 0
    for m in re.finditer(r'mb-mtp local-law:.*?p_to_mb=([^ ]+) mb_to_p=([^ ]+)', log_text):
        f_v = float(m.group(1))
        r_v = float(m.group(2))
        if math.isfinite(r_v):
            mb_p.append(r_v)
        if math.isfinite(f_v):
            p_mb.append(f_v)
        else:
            infs += 1
    if not mb_p:
        return None
    return dict(
        n=len(mb_p),
        kl_mb_to_p=round(sum(mb_p) / len(mb_p), 5),
        kl_p_to_mb_finite=round(sum(p_mb) / max(len(p_mb), 1), 5),
        fwd_inf=infs,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True); ap.add_argument('--model', required=True); ap.add_argument('--drafter', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--exact', action='store_true')
    ap.add_argument('--seeds', default='1,2'); ap.add_argument('--plen', type=int, default=3000)
    ap.add_argument('--npred', type=int, default=5120); ap.add_argument('--wiki', default='/content/data/wiki.test.raw')
    ap.add_argument('--port', type=int, default=18631); ap.add_argument('--ctx', type=int, default=0)
    ap.add_argument('--depth', type=int, default=4); ap.add_argument('--kv44', action='store_true', default=True)
    ap.add_argument('--no-kv44', dest='kv44', action='store_false')
    ap.add_argument('--kl-audit', action='store_true'); ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--save-calib-seeds', type=int, default=1, help='number of seeds to write to calib.seq (first turn)')
    ap.add_argument('--extra', default='')
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ctx = a.ctx if a.ctx > 0 else max(16384, a.plen + a.npred + 4096)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GGML_', 'LLAMA_', 'TURBO_'))}
    env['LD_LIBRARY_PATH'] = a.bin + ':' + env.get('LD_LIBRARY_PATH', '')
    env['LLAMA_SPEC_ACCPOS'] = '1'
    env['LLAMA_ARG_NO_CACHE_DISK'] = '1'
    if a.kl_audit:
        env['LLAMA_SPEC_MB_KL'] = '512'

    kv_args = ['-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4'] if a.kv44 else ['-ctk', 'f16', '-ctv', 'f16']
    cmd = [
        os.path.join(a.bin, 'llama-server'), '-m', a.model, '--host', '127.0.0.1', '--port', str(a.port),
        '-c', str(ctx), '-ngl', '99', '-fa', 'on', '--parallel', '1', '-t', '8', '-tb', '8', '--jinja', '--no-webui',
        '--model-draft', a.drafter, '--spec-type', 'draft-dspark', '-ngld', '99', '-ubd', '64',
        '--spec-draft-n-max', str(a.depth), '--cache-ram', '0',
    ] + kv_args + (['--no-spec-mb-mtp'] if a.exact else []) + a.extra.split()

    log = open(out / 'server.log', 'w')
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    base = f'http://127.0.0.1:{a.port}'
    res = dict(cmd=cmd, exact=a.exact, plen=a.plen, depth=a.depth, kv44=a.kv44, rows=[])
    calib_seqs = []
    try:
        for _ in range(900):
            if p.poll() is not None:
                raise SystemExit('server exited early; check server.log')
            try:
                with urllib.request.urlopen(base + '/health', timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(1)
        res['load_s'] = round(time.time() - t0, 1)
        ids = build_prompt(base, a.plen, a.wiki)
        stpl = suffix_tpl(base)
        res['prompt_tokens'] = len(ids)
        if not a.reuse:
            post(base, '/completion', dict(prompt=ids, n_predict=1, temperature=0.0, cache_prompt=False))
        else:
            post(base, '/completion', dict(prompt=ids, n_predict=1, temperature=0.0, cache_prompt=True))

        for s_i, seed in enumerate([int(s) for s in a.seeds.split(',')]):
            toks = list(ids)
            gen_total = 0; turn = 0; turns = []
            first_turn_toks = None
            while gen_total < a.npred and turn < 12 and len(toks) + (a.npred - gen_total) <= ctx - 16:
                body = dict(
                    prompt=toks, n_predict=a.npred - gen_total, temperature=1.0, top_k=20, top_p=0.95,
                    min_p=0.0, repeat_penalty=1.0, seed=seed + turn, return_tokens=True,
                    cache_prompt=(a.reuse or turn > 0), stream=False,
                )
                r = post(base, '/completion', body)
                tm = r.get('timings', {})
                g = r['tokens']
                if turn == 0:
                    first_turn_toks = g
                turns.append(dict(
                    turn=turn, predicted_n=tm.get('predicted_n'), predicted_ms=tm.get('predicted_ms'),
                    draft_n=tm.get('draft_n'), draft_n_accepted=tm.get('draft_n_accepted'),
                    stop_type=r.get('stop_type'),
                ))
                toks += g; gen_total += len(g)
                if r.get('stop_type') != 'eos' or gen_total >= a.npred:
                    break
                turn += 1
                toks += tok(base, stpl.replace('FOLLOWUPMARKER', FOLLOWUPS[turn % len(FOLLOWUPS)]))
            pn = sum(t['predicted_n'] or 0 for t in turns)
            pm = sum(t['predicted_ms'] or 0 for t in turns)
            dn = sum(t['draft_n'] or 0 for t in turns)
            da = sum(t['draft_n_accepted'] or 0 for t in turns)
            row = dict(
                seed=seed, n=gen_total, turns=len(turns),
                tok_s=round(pn * 1000 / pm, 2) if pm else None,
                draft_n=dn, draft_n_accepted=da,
                accept_rate=round(da / dn, 4) if dn else None,
            )
            res['rows'].append(row)
            if s_i < a.save_calib_seeds and first_turn_toks:
                calib_seqs.append((ids, first_turn_toks))
            print('ROW', row, flush=True)
    finally:
        stop_proc(p)
        log.close()

    L = (out / 'server.log').read_text(errors='replace')
    res['mean_len'] = [float(x) for x in re.findall(r'mean len = *([0-9.]+)', L)]
    res['acc_per_pos'] = [[float(v) for v in m.split(',')] for m in re.findall(r'acc per pos = \(([^)]*)\)', L) if m.strip()]
    res['round_cost'] = re.findall(r'round cost by draft width = \((.*)\)', L)
    res['spec_pq'] = re.findall(r'spec pq: (.*)', L)
    res['kl_audit'] = parse_kl(L)
    if res['rows']:
        res['mean_tok_s'] = round(sum(r['tok_s'] for r in res['rows'] if r['tok_s']) / len(res['rows']), 2)
    if res['mean_len']:
        res['mean_tok_round'] = round(sum(res['mean_len']) / len(res['mean_len']), 3)
    if calib_seqs:
        with open(out / 'calib.seq', 'wb') as f:
            f.write(struct.pack('<i', len(calib_seqs)))
            for pr, g in calib_seqs:
                s = pr + g
                f.write(struct.pack('<ii', len(s), len(pr)))
                f.write(struct.pack(f'<{len(s)}i', *s))
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    print('SUMMARY', json.dumps({
        k: res.get(k) for k in ('prompt_tokens', 'mean_tok_s', 'mean_tok_round', 'mean_len', 'acc_per_pos', 'kl_audit')
    }), flush=True)


if __name__ == '__main__':
    main()
