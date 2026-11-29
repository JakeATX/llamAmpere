#!/usr/bin/env python3
"""Time-to-first-token harness for llama-server (standard library only; a measuring tool, no runtime code).

It talks to the product path: POST /v1/chat/completions with stream=true, and stamps the wall clock when the request
is sent, when the response headers arrive and when the first token delta arrives. The server's own timings (final
stream chunk) are kept beside them, so the part of TTFT that is neither prompt processing nor the first decode step
(queueing, tokenizing, template, checkpoint work, HTTP) shows up as host_ms.

Cells per fill (prompt length in tokens, chat template applied):
  cold       cache_prompt=false: the whole prompt is processed
  warm_same  the same request again, cache_prompt=true: the reply to an unchanged conversation
  warm_turn  the conversation + the previous reply + one new short user turn, cache_prompt=true: the usual next turn

Use an already running server (--base http://host:port) or let the harness start one (--bin DIR --model FILE, with
--extra "<server args>" and --env "K=V ..."). --selfcheck checks the harness's own invariants on every row and exits 1
when one fails (see check()). Rows go to <out>/ttft.jsonl and a table is printed.

  ttft-harness.py --bin build/bin --model m.gguf --extra "--preset 24dense" --corpus wiki.txt --fill 3000,100000 --selfcheck
"""
import argparse, json, os, shlex, statistics, subprocess, sys, time, urllib.parse, urllib.request, http.client

TASK = ("Below is a long excerpt of reference text. Write a detailed study guide for it: list the key facts of every "
        "section, then the open questions.\n\n")
NEXT_TURN = "Good. Now list the three most important points again, one line each."


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def n_prompt_tokens(base, msgs):
    text = post(base, '/apply-template', dict(messages=msgs))['prompt']
    return len(post(base, '/tokenize', dict(content=text, add_special=True, parse_special=True))['tokens'])


def build_messages(base, corpus, fill):
    """one user message of ~fill prompt tokens: TASK + the first N characters of the corpus (N by bisection)"""
    mk = lambda n: [dict(role='user', content=TASK + corpus[:n])]
    lo, hi = 0, len(corpus)
    if n_prompt_tokens(base, mk(hi)) < fill:
        raise SystemExit(f'corpus too short for a {fill}-token prompt')
    while hi - lo > 64:
        mid = (lo + hi) // 2
        if n_prompt_tokens(base, mk(mid)) <= fill:
            lo = mid
        else:
            hi = mid
    msgs = mk(lo)
    return msgs, n_prompt_tokens(base, msgs)


def stream_chat(base, msgs, npred, seed, cache_prompt, timeout):
    """one streamed chat request; returns client stamps (ms from send), the reply text and the server timings"""
    u = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = json.dumps(dict(messages=msgs, stream=True, max_tokens=npred, temperature=1.0, seed=seed,
                           cache_prompt=cache_prompt, timings_per_token=True))
    t0 = time.perf_counter()
    conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    t_headers = time.perf_counter()
    if resp.status != 200:
        raise RuntimeError(f'HTTP {resp.status}: {resp.read()[:300]!r}')
    t_first = t_first_content = None
    first_kind, text, timings, n_deltas = None, [], None, 0
    for raw in resp:
        line = raw.strip()
        if not line.startswith(b'data:'):
            continue
        now = time.perf_counter()
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        ev = json.loads(data)
        timings = ev.get('timings') or timings
        for ch in ev.get('choices', []):
            d = ch.get('delta') or {}
            kind = next((k for k in ('reasoning_content', 'content', 'tool_calls') if d.get(k)), None)
            if kind is None:
                continue
            n_deltas += 1
            if t_first is None:
                t_first, first_kind = now, kind
            if kind == 'content':
                text.append(d['content'])
                if t_first_content is None:
                    t_first_content = now
    t_end = time.perf_counter()
    conn.close()
    ms = lambda t: None if t is None else (t - t0) * 1e3
    return dict(headers_ms=ms(t_headers), ttft_ms=ms(t_first), ttfc_ms=ms(t_first_content), total_ms=ms(t_end),
                first_kind=first_kind, n_deltas=n_deltas, timings=timings or {}), ''.join(text)


def derive(row):
    """host_ms: TTFT not explained by the server's prompt time and one decode step"""
    t = row['timings']
    step = (t.get('predicted_ms') or 0.0) / max(1, t.get('predicted_n') or 1)
    row['prompt_n'], row['cache_n'], row['prompt_ms'] = t.get('prompt_n'), t.get('cache_n'), t.get('prompt_ms')
    row['step_ms'] = step
    row['host_ms'] = None if row['ttft_ms'] is None or row['prompt_ms'] is None else row['ttft_ms'] - row['prompt_ms'] - step
    return row


def check(row, a):
    """harness invariants; returns the list of failures (empty = pass)"""
    bad = []
    if row['ttft_ms'] is None:
        return ['no token delta arrived']
    if not (0 < row['headers_ms'] <= row['ttft_ms'] <= row['total_ms']):
        bad.append('stamps out of order')
    if row['prompt_ms'] is None or row['prompt_n'] is None:
        return bad + ['no server timings in the stream']
    if row['ttft_ms'] + a.slack_ms < row['prompt_ms']:
        bad.append(f"first token ({row['ttft_ms']:.1f} ms) before the server finished the prompt ({row['prompt_ms']:.1f} ms)")
    seen = row['prompt_n'] + (row['cache_n'] or 0)
    if abs(seen - row['prompt_tokens']) > a.tok_slack:
        bad.append(f"prompt_n + cache_n = {seen}, expected {row['prompt_tokens']} +- {a.tok_slack}")
    if row['cell'] == 'cold' and (row['cache_n'] or 0) != 0:
        bad.append(f"cold request reused {row['cache_n']} cached tokens")
    if row['cell'] != 'cold':
        # a warm request may re-read up to its checkpoint spacing (--warm-max), and never half of the prompt or more:
        # the second bound is the one that can fail on a short prompt (3K), where --warm-max is above the whole prompt
        limit = min(a.warm_max, max(row['prompt_tokens'] // 2, 64))
        if row['prompt_n'] > limit:
            bad.append(f"warm request processed {row['prompt_n']} of {row['prompt_tokens']} tokens (limit {limit})")
    return bad


def boot(a, out):
    env = dict(os.environ, LD_LIBRARY_PATH=a.bin + os.pathsep + os.environ.get('LD_LIBRARY_PATH', ''))
    for kv in shlex.split(a.env):
        k, v = kv.split('=', 1)
        env[k] = v
    cmd = [os.path.join(a.bin, 'llama-server'), '-m', a.model, '--host', '127.0.0.1', '--port', str(a.port),
           '--jinja', '--no-webui'] + shlex.split(a.extra)
    log = open(os.path.join(out, 'server.log'), 'wb')
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    t_end = time.time() + a.boot_timeout
    while time.time() < t_end and p.poll() is None:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2) as r:
                if r.status == 200:
                    return p, cmd
        except Exception:
            time.sleep(1)
    if p.poll() is None:
        p.kill()
    raise SystemExit(f'server did not come up, see {log.name}: {" ".join(cmd)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default='', help='URL of a running server; empty = start one from --bin/--model')
    ap.add_argument('--bin', default=''); ap.add_argument('--model', default=''); ap.add_argument('--port', type=int, default=18790)
    ap.add_argument('--extra', default='', help='extra server arguments, e.g. "--preset 24dense"')
    ap.add_argument('--env', default='', help='extra server environment, "K=V K2=V2"')
    ap.add_argument('--corpus', required=True, help='plain text file the prompt is cut from')
    ap.add_argument('--fill', default='3000', help='prompt lengths in tokens, comma separated')
    ap.add_argument('--cells', default='cold,warm_same,warm_turn'); ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--npred', type=int, default=32); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='ttft-out'); ap.add_argument('--timeout', type=float, default=1700.0)
    ap.add_argument('--boot-timeout', type=float, default=900.0)
    ap.add_argument('--selfcheck', action='store_true', help='check the harness invariants; exit 1 on a failure')
    ap.add_argument('--slack-ms', type=float, default=5.0); ap.add_argument('--tok-slack', type=int, default=8)
    ap.add_argument('--warm-max', type=int, default=8192, help='most tokens a warm request may re-read (and never more than half the prompt)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    proc, base = None, a.base.rstrip('/')
    if not base:
        if not (a.bin and a.model):
            raise SystemExit('give --base, or --bin and --model')
        proc, cmd = boot(a, a.out)
        base = f'http://127.0.0.1:{a.port}'
        print('SERVER', ' '.join(cmd), flush=True)
    rows, fails = [], 0
    try:
        corpus = open(a.corpus, encoding='utf-8', errors='replace').read()
        cells = a.cells.split(',')
        with open(os.path.join(a.out, 'ttft.jsonl'), 'a') as jl:
            for fill in [int(x) for x in a.fill.split(',')]:
                msgs, n_tok = build_messages(base, corpus, fill)
                for rep in range(1, a.reps + 1):
                    reply = ''
                    for cell in ('cold', 'warm_same', 'warm_turn'):
                        if cell != 'cold' and cell not in cells:
                            continue
                        m, n = msgs, n_tok
                        if cell == 'warm_turn':
                            m = msgs + [dict(role='assistant', content=reply or 'OK.'), dict(role='user', content=NEXT_TURN)]
                            n = n_prompt_tokens(base, m)
                        # cold always runs: the warm cells need its cache and its reply
                        row, text = stream_chat(base, m, a.npred, a.seed + rep, cell != 'cold', a.timeout)
                        reply = text if cell == 'cold' else reply
                        if cell not in cells:
                            continue
                        row.update(cell=cell, fill=fill, rep=rep, prompt_tokens=n)
                        derive(row)
                        row['bad'] = check(row, a) if a.selfcheck else []
                        fails += bool(row['bad'])
                        rows.append(row)
                        jl.write(json.dumps(row) + '\n'); jl.flush()
                        f = lambda v: '-' if v is None else f'{v:.1f}'
                        print(f"ROW fill {fill} rep {rep} {cell:9s} ttft {f(row['ttft_ms'])} ms headers {f(row['headers_ms'])} "
                              f"prompt {f(row['prompt_ms'])} ms ({row['prompt_n']} new, {row['cache_n']} cached) step {f(row['step_ms'])} "
                              f"host {f(row['host_ms'])} first={row['first_kind']}" + (f" BAD {row['bad']}" if row['bad'] else ''), flush=True)
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
    for fill in sorted({r['fill'] for r in rows}):
        for cell in cells:
            v = [r['ttft_ms'] for r in rows if r['fill'] == fill and r['cell'] == cell and r['ttft_ms'] is not None]
            h = [r['host_ms'] for r in rows if r['fill'] == fill and r['cell'] == cell and r['host_ms'] is not None]
            if v:
                print(f"SUMMARY fill {fill} {cell:9s} n {len(v)} ttft median {statistics.median(v):.1f} ms min {min(v):.1f} max {max(v):.1f}"
                      + (f" host median {statistics.median(h):.1f} ms" if h else ''))
    if a.selfcheck:
        print(f"TTFT-SELFCHECK {'FAIL' if fails or not rows else 'PASS'} rows {len(rows)} bad {fails}")
        sys.exit(1 if fails or not rows else 0)


if __name__ == '__main__':
    main()
