#!/usr/bin/env python3
"""srvab.py: one-card llama-server A/B for any model (Nano included), flag off (A) vs flag on (B), same binary.

Written for the v0.9.3 burndown rows (BURNDOWN-TESTS): tq/h/tqab.sh and tqident.sh only know the 24dense/Inkling
presets, so Nano (nemochonk, no preset) and the 27B image / think-loop / n_cmpl cases had no runner.

Every setting comes from the environment (the TESTQ job script sets it):
  TAG        row id; output goes to $OUT (default /mnt/data/surge/wq/tq/out/$TAG)
  BIN        dir with llama-server            MODEL   gguf path           ARGS   server args (no -m/--port)
  MODE       speed | mu | greedy | boot | loop
  ACC_TOL    speed: fail (ACC-DROP) when mean acceptance B - A < -ACC_TOL (0.01 = 1 point); INVALID without draft stats
  USERS      mu: concurrent users (default 4); each user gets the prompt rotated by i/USERS of its length (no shared prefix)
             unless SHARED=1 (all users the same prompt: shared-prefix case). mu headline = total generated tokens / wall per seed
  AENV_A/B   'K=V K=V' env per arm (all GGML_/LLAMA_ vars from the caller are dropped first)
  VISITS     arm order, one server boot each (speed default 'A B B A', greedy 'A B A', boot/loop 'A B')
  SEEDS      speed/loop seeds per visit (default 1,2)       NTOK  max reply tokens (speed 5200, greedy 256, boot 64)
  PROMPT     prompt file (default Nano 100K s100.txt)        SHORT=1 also run a fixed ~60-token chat cell (greedy)
  REQ_EXTRA  JSON merged into every request (e.g. {"n_cmpl":2} or {"repeat_penalty":0.7})
  IMG        image path: the prompt is sent with this image (vision turn)
  CTX_FILE   text put before the image / prompt (deep context), cut to CTX_TOK tokens by the server's own tokenizer (0 = whole file)
  WARM_TOK   speed: N > 0 = one untimed N-token reply on the same prompt after each boot (fills the expert cache); the timed reply then reuses the
             prompt, and its prefill figure is the one of the untimed request
  FILL       mu: 1 = each user's prompt is first read untimed into its own slot; tok/s is then the timed round only (warm server)
  FOLLOW     speed / mu: 1 = when a reply stops before 5,120 tokens, ask to go on (max 4 more turns, cached prompt); tok/s = all tokens / all decode time
  ENGAGE_B   ERE that must be in the server log of EVERY B visit and of NO A visit (else NOT-ENGAGED)
  FORBID_B   ERE that must be in no B log (false-fire check)       REQUIRE  ERE that must be in every log (both arms)
  SHOW       ERE: matching log lines are echoed per visit (e.g. the MoE cache size line)
  CARD_MIB   card size used for 'free' (default: nvidia-smi total; set 8192/10240/12288 for a VRAM-cap small-card emulation)
  BALLAST_MIB  subtracted from every nvidia-smi sample (VRAM-cap emulation ballast = ceiling - cap)
  BOOT_LONG  boot mode: 1 = the boot turn is PROMPT + BOOT_MSG (filled context)
  VRAM_CAP_MIB  peak card memory limit (default 23552)      MIN_FREE_MIB  boot mode: card free after the cells (default 0)
  DEC_RANGE  'lo,hi' plausible decode tok/s (speed; default 20,170); outside = INVALID-SUSPECT
  WANT_SHA   required commit prefix of $BIN/.rbuild2 commit= (exit 5 before any boot)
  SUSPECT_PCT  speed: |delta| above this = INVALID-SUSPECT (default 10; raise only with a named mechanism)
  BOOT_S     health wait (default 900; Nano host load)      CELL_S  per-request timeout (default 3600)
Short replies: in speed and mu mode one reply under min(NTOK, 5120) tokens (any seed, user or arm) makes the row VERDICT INVALID-SHORT.
Exit codes: 0 verdict printed, 6 SMOKEFAIL (first B visit: no ENGAGE_B / boot fail / forbidden line), 9 no GPU lock.
Last line is always 'VERDICT <WORD> ...' for the feeder.
"""
import json, os, re, shlex, signal, statistics as st, subprocess, sys, threading, time, urllib.request, base64

E = os.environ.get
if E('PARENT_HOLDS_GPU_LOCK', '0') != '1' and E('DRY', '0') != '1':
    print('run under cardq / a GPU lock'); print('VERDICT INVALID no GPU lock'); sys.exit(9)

TAG = E('TAG') or sys.exit('TAG unset')
MODE = E('MODE', 'speed')
OUT = E('OUT', f'/mnt/data/surge/wq/tq/out/{TAG}')
BIN = E('BIN', ''); MODEL = E('MODEL', ''); ARGS = shlex.split(E('ARGS', ''))
GPU = (E('CUDA_VISIBLE_DEVICES', '0') or '0').split(',')[0]
PORT = int(E('PORT', str(18871 + 10 * int(GPU if GPU.isdigit() else 0))))
VISITS = E('VISITS', {'speed': 'A B B A', 'mu': 'A B B A', 'greedy': 'A B A'}.get(MODE, 'A B')).split()
SEEDS = [int(s) for s in E('SEEDS', '1,2').split(',') if s]
NTOK = int(E('NTOK', {'speed': '5200', 'mu': '5200', 'greedy': '256', 'boot': '64'}.get(MODE, '2048')))
PROMPT = E('PROMPT', '/mnt/data/surge/nanobest/s100.txt')
REQ_EXTRA = json.loads(E('REQ_EXTRA', '{}') or '{}')
IMG = E('IMG', '')
CTX_FILE = E('CTX_FILE', ''); CTX_TOK = int(E('CTX_TOK', '0')); FOLLOW = E('FOLLOW', '0') == '1'
ENG, FORB, REQ, SHOW = E('ENGAGE_B', ''), E('FORBID_B', ''), E('REQUIRE', ''), E('SHOW', '')
DEFAULT_BAD = r'CUDA error|out of memory|failed to allocate|GGML_ASSERT|Segmentation fault|graph_reserve.*fail|NaN detected'
BAD = E('FORBID', DEFAULT_BAD)
CAP = int(E('VRAM_CAP_MIB', '23552')); MIN_FREE = int(E('MIN_FREE_MIB', '0'))
# GGML_CUDA_VRAM_CAP_MIB emulation holds a never-freed ballast of (ceiling - cap) MiB that nvidia-smi counts; the fit rule
# (ggml-cuda.cu) is card-wide use minus the ballast. BALLAST_MIB is subtracted from every 1 Hz sample before peak/cap/free.
BALLAST = int(E('BALLAST_MIB', '0'))
DLO, DHI = (float(x) for x in E('DEC_RANGE', '20,170').split(','))
BOOT_S, CELL_S = int(E('BOOT_S', '900')), int(E('CELL_S', '3600'))
ARMENV = {'A': E('AENV_A', ''), 'B': E('AENV_B', '')}
SHORT_MSG = 'In three short sentences, explain why a binary search needs a sorted array and what happens if it is not sorted.'

os.makedirs(OUT, exist_ok=True)
for f in [f'{BIN}/llama-server', MODEL, PROMPT] + ([IMG] if IMG else []) + ([CTX_FILE] if CTX_FILE else []):
    if not os.path.exists(f):
        print(f'FAIL MISSING {f}'); print('VERDICT INVALID missing input'); sys.exit(3)
WANT = E('WANT_SHA', '')
if WANT:
    try:
        got = re.search(r'commit=(\w+)', open(f'{BIN}/.rbuild2').read()).group(1)
    except Exception:
        got = '?'
    if not got.startswith(WANT[:9]) and not WANT.startswith(got[:9]):
        print(f'FAIL WANT_SHA {WANT} but {BIN}/.rbuild2 commit={got}'); print('VERDICT INVALID wrong binary'); sys.exit(5)
PTEXT = open(PROMPT, encoding='utf-8', errors='replace').read()
CTXT = open(CTX_FILE, encoding='utf-8', errors='replace').read() if CTX_FILE else ''
print(f'SRVAB {TAG} mode={MODE} gpu={GPU} visits={VISITS} seeds={SEEDS} ntok={NTOK} prompt={PROMPT} ({len(PTEXT)} chars) '
      f'img={IMG or "-"} ctx={CTX_FILE or "-"}:{CTX_TOK} A=[{ARMENV["A"]}] B=[{ARMENV["B"]}] engage=/{ENG}/ forbid_b=/{FORB}/', flush=True)
if E('DRY', '0') == '1':
    print('VERDICT DRY ok'); sys.exit(0)


def card_used():
    try:
        r = subprocess.run(['nvidia-smi', '-i', GPU, '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10).stdout.split(',')
        return int(r[0]), int(r[1])
    except Exception:
        return -1, -1


def post(path, body, timeout):
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy():
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def trim_ctx():
    global CTXT, CTX_TOK
    if CTXT and CTX_TOK:
        ids = post('/tokenize', {'content': CTXT}, 300)['tokens']
        if len(ids) > CTX_TOK:
            CTXT = post('/detokenize', {'tokens': ids[:CTX_TOK]}, 300)['content']
        CTX_TOK = 0


def messages(text, ctx=None):
    ctx = CTXT if ctx is None else ctx
    if not IMG:
        return [{'role': 'user', 'content': ctx + '\n\n' + text if ctx else text}]
    mime = 'image/png' if IMG.endswith('.png') else 'image/jpeg'
    uri = f'data:{mime};base64,' + base64.b64encode(open(IMG, 'rb').read()).decode()
    return [{'role': 'user', 'content': ([{'type': 'text', 'text': ctx}] if ctx else []) + [{'type': 'image_url', 'image_url': {'url': uri}}, {'type': 'text', 'text': text}]}]


def copy_frac(reply, src, n=8):
    w, s = reply.split(), src.split()
    if len(w) < n:
        return 0.0
    grams = {tuple(s[i:i + n]) for i in range(len(s) - n + 1)}
    hits = sum(1 for i in range(len(w) - n + 1) if tuple(w[i:i + n]) in grams)
    return hits / max(1, len(w) - n + 1)


def cell(text, seed, greedy, ctx=None, extra={}):
    body = {'messages': messages(text, ctx), 'max_tokens': NTOK, 'seed': seed, 'cache_prompt': False, 'stream': False}
    body.update({'temperature': 0.0, 'top_k': 1} if greedy else {'temperature': 1.0})
    body.update(REQ_EXTRA); body.update(extra)
    t0 = time.time(); r = post('/v1/chat/completions', body, CELL_S)
    ch = r.get('choices', [])
    txts = [((c.get('message') or {}).get('reasoning_content') or '') + '\n<<>>\n' + ((c.get('message') or {}).get('content') or '') for c in ch]
    tm = r.get('timings') or {}
    # logprobs (REQ_EXTRA {"logprobs":true,"top_logprobs":10}): kept per reply as [token, logprob, [[token, logprob] ...]] for vis_ident.py
    lps = [[[t.get('token'), t.get('logprob'), [[x.get('token'), x.get('logprob')] for x in t.get('top_logprobs') or []]]
            for t in ((c.get('logprobs') or {}).get('content') or [])] for c in ch]
    return {'wall': time.time() - t0, 'lps': lps if any(lps) else None, 'texts': txts, 'n_choices': len(ch), 'finish': [c.get('finish_reason') for c in ch],
            'dec': tm.get('predicted_per_second'), 'pp': tm.get('prompt_per_second'), 'n_gen': tm.get('predicted_n'),
            'n_prompt': tm.get('prompt_n'), 'draft_n': tm.get('draft_n'), 'draft_acc': tm.get('draft_n_accepted'),
            'think_closed': bool(tm.get('think_loop_closed')), 'think_period': tm.get('think_loop_period')}


def long_cell(text, seed, ctx=None, extra={}):
    c = cell(text, seed, False, ctx, extra)
    if not FOLLOW:
        return c
    ms = 1000 * c['n_gen'] / c['dec']; msgs = messages(text, ctx); c['turns'] = 1
    while c['n_gen'] < 5120 and c['turns'] < 5 and c['finish'][0] == 'stop':
        msgs += [{'role': 'assistant', 'content': c['texts'][-1].split('\n<<>>\n', 1)[1]},
                 {'role': 'user', 'content': 'Go on: write the next sections in the same depth. Do not repeat or summarise what you already wrote.'}]
        body = {'messages': msgs, 'max_tokens': NTOK - c['n_gen'], 'seed': seed * 100 + c['turns'], 'cache_prompt': True, 'stream': False, 'temperature': 1.0}
        body.update(REQ_EXTRA); body.update({k: v for k, v in extra.items() if k != 'cache_prompt'}); r = post('/v1/chat/completions', body, CELL_S); m = r['choices'][0]['message']; tm = r['timings']
        c['texts'].append((m.get('reasoning_content') or '') + '\n<<>>\n' + (m.get('content') or '')); c['finish'] = [r['choices'][0]['finish_reason']]
        ms += tm['predicted_ms']; c['n_gen'] += tm['predicted_n']; c['turns'] += 1
        if tm.get('draft_n'):
            c['draft_n'] = (c['draft_n'] or 0) + tm['draft_n']; c['draft_acc'] = (c['draft_acc'] or 0) + tm['draft_n_accepted']
    c['dec'] = 1000 * c['n_gen'] / ms; c['n_choices'] = 1
    return c


def warm_cell(text, seed, n):
    w = cell(text, 9000, False, None, {'max_tokens': n})
    c = long_cell(text, seed, None, {'cache_prompt': True})
    c['pp'], c['n_prompt'], c['warm_dec'] = w['pp'], w['n_prompt'], w['dec']
    return c


def mu_cell(seed):
    n = int(E('USERS', '4')); out = [None] * n
    def one(u):
        # with CTX_FILE the context is rotated and the task stays whole at the end; without it the prompt itself is rotated
        rot = lambda x: x if E('SHARED', '0') == '1' else x[u * len(x) // n:] + '\n' + x[:u * len(x) // n]
        t, cx = (PTEXT, rot(CTXT)) if CTXT else (rot(PTEXT), '')
        try:
            out[u] = fn(t, cx, u)
        except Exception as ex:
            out[u] = ex
    def round_():
        t0 = time.time(); th = [threading.Thread(target=one, args=(u,)) for u in range(n)]
        [x.start() for x in th]; [x.join() for x in th]
        bad = [o for o in out if isinstance(o, Exception)]
        if bad:
            raise RuntimeError(f'mu user failed: {bad[0]}')
        return time.time() - t0
    fill = E('FILL', '0') == '1'; pin = lambda u: {'id_slot': u, 'cache_prompt': True} if fill else {}
    fpp = None
    if fill:
        fn = lambda t, cx, u: cell(t, 1, False, cx, {**pin(u), 'max_tokens': 1})
        fw = round_(); fpp = [round(o['pp'] or 0, 1) for o in out]
        print(f'  FILL seed={seed} wall={fw:.1f}s prompt={[o["n_prompt"] for o in out]} prefill={fpp}', flush=True)
    fn = lambda t, cx, u: long_cell(t, seed * 100 + u, cx, pin(u))
    wall = round_()
    if fill and max(o['n_prompt'] or 0 for o in out) > 8192:
        raise RuntimeError(f'timed round read the prompt again: {[o["n_prompt"] for o in out]} tokens')
    gen = sum(o['n_gen'] or 0 for o in out)
    dn = sum(o['draft_n'] or 0 for o in out); da = sum(o['draft_acc'] or 0 for o in out)
    print(f'  MU seed={seed} users={n} wall={wall:.1f}s total_gen={gen} per-user dec={[round(o["dec"] or 0, 1) for o in out]} '
          f'prefill={[round(o["pp"] or 0, 1) for o in out]} finish={[o["finish"] for o in out]}', flush=True)
    return {'wall': wall, 'texts': [o['texts'][0] if o['texts'] else '' for o in out], 'n_choices': n, 'finish': [o['finish'][0] if o['finish'] else None for o in out],
            'n_user': [o['n_gen'] or 0 for o in out], 'dec': gen / wall, 'pp': min(fpp or [o['pp'] or 0 for o in out]), 'n_gen': gen, 'n_prompt': sum(o['n_prompt'] or 0 for o in out),
            'draft_n': dn, 'draft_acc': da, 'think_closed': False, 'think_period': None}


def visit(k, arm):
    d = f'{OUT}/v{k}.{arm}'; os.makedirs(d, exist_ok=True); log = f'{d}/server.log'
    env = {kk: vv for kk, vv in os.environ.items() if not re.match(r'^(GGML|LLAMA|TURBO|IK2|AI4)_', kk)}
    env.update(dict(x.split('=', 1) for x in shlex.split(ARMENV[arm])))
    env.setdefault('LLAMA_ARG_NO_CACHE_DISK', '1')
    cmd = [f'{BIN}/llama-server', '-m', MODEL, '--host', '127.0.0.1', '--port', str(PORT)] + ARGS
    with open(f'{d}/cmd.txt', 'w') as f:
        f.write(ARMENV[arm] + ' ' + shlex.join(cmd) + '\n')
    peak = [0]; total = [0]; stop = [False]

    def sampler():
        while not stop[0]:
            u, t = card_used(); u = u - BALLAST if u >= 0 else u; peak[0] = max(peak[0], u); total[0] = int(E('CARD_MIB', '0')) or t or total[0]; time.sleep(1)
    th = threading.Thread(target=sampler, daemon=True); th.start()
    p = subprocess.Popen(cmd, env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    res = {'arm': arm, 'k': k, 'cells': [], 'err': ''}
    try:
        t0 = time.time()
        while not healthy():
            if p.poll() is not None or time.time() - t0 > BOOT_S:
                res['err'] = f'boot failed rc={p.poll()} after {time.time() - t0:.0f}s'; break
            time.sleep(2)
        if not res['err']:
            res['boot_s'] = time.time() - t0
            try:
                trim_ctx()
                if MODE == 'mu':
                    for s in SEEDS:
                        res['cells'].append(('mu', s, mu_cell(s)))
                elif MODE in ('speed', 'loop'):
                    for s in SEEDS:
                        res['cells'].append(('long', s, warm_cell(PTEXT, s, int(E('WARM_TOK'))) if MODE == 'speed' and E('WARM_TOK', '0') != '0' else long_cell(PTEXT, s) if MODE == 'speed' else cell(PTEXT, s, False)))
                elif MODE == 'greedy':
                    res['cells'].append(('long', 0, cell(PTEXT, 0, True)))
                    if E('SHORT', '1') == '1':
                        res['cells'].append(('short', 0, cell(SHORT_MSG, 0, True)))
                else:
                    bm = E('BOOT_MSG', SHORT_MSG)
                    # BOOT_LONG=1: the boot turn is the PROMPT text + BOOT_MSG (a filled context, worst case for the fit)
                    res['cells'].append(('boot', 0, cell(PTEXT + '\n\n' + bm if E('BOOT_LONG', '0') == '1' else bm, 0, True)))
            except Exception as ex:
                res['err'] = f'request failed: {ex}'
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(60)
        except Exception:
            os.killpg(p.pid, signal.SIGKILL); p.wait()
        time.sleep(3); stop[0] = True; th.join()
    txt = open(log, errors='replace').read()
    res['peak'], res['total'] = peak[0], total[0]
    res['engaged'] = bool(ENG) and re.search(ENG, txt) is not None
    res['bad'] = (m.group(0) if (m := re.search(BAD, txt)) else '')
    res['forbid_hit'] = arm == 'B' and bool(FORB) and re.search(FORB, txt) is not None
    res['req_ok'] = (not REQ) or re.search(REQ, txt) is not None
    for ln in txt.splitlines():
        if (SHOW and re.search(SHOW, ln)) or (ENG and re.search(ENG, ln)):
            print(f'  LOG v{k}.{arm}: {ln.strip()[:240]}')
    for name, s, c in res['cells']:
        cf = c['copy8'] = max([copy_frac(t, CTXT + '\n' + PTEXT) for t in c['texts']] or [0.0])
        acc = (c['draft_acc'] / c['draft_n']) if c['draft_n'] else None
        print(f'ROW v{k}.{arm} {name} seed={s} dec={c["dec"]} pp={c["pp"]} n_gen={c["n_gen"]} n_prompt={c["n_prompt"]} '
              f'acc={acc if acc is None else round(acc, 3)} copy8={cf:.3f} n_choices={c["n_choices"]} finish={c["finish"]} '
              f'think_closed={c["think_closed"]}/{c["think_period"]} wall={c["wall"]:.1f}s', flush=True)
    with open(f'{d}/cells.json', 'w') as f:
        json.dump(res, f, indent=1, default=str)
    print(f'VISIT v{k}.{arm} boot={res.get("boot_s", -1):.0f}s peak={res["peak"]} MiB total={res["total"]} engaged={res["engaged"]} '
          f'bad="{res["bad"]}" forbid_b={res["forbid_hit"]} require_ok={res["req_ok"]} err="{res["err"]}"', flush=True)
    return res


R = []; seen_b = False
for k, arm in enumerate(VISITS, 1):
    r = visit(k, arm); R.append(r)
    sf = r['err'] or (f'forbidden log line "{r["bad"]}"' if r['bad'] else '')
    if arm == 'B' and not seen_b:
        seen_b = True
        if not sf and ENG and not r['engaged']:
            sf = f'no ENGAGE line /{ENG}/ in the first B visit'
    if sf and (arm == 'B' or k == 1):
        print(f'SMOKEFAIL {arm} v{k}: {sf}'); print(f'VERDICT INVALID SMOKEFAIL {sf}'); sys.exit(6)

A = [r for r in R if r['arm'] == 'A']; B = [r for r in R if r['arm'] == 'B']
why = []
if any(r['err'] or r['bad'] for r in R):
    why.append('a visit failed: ' + '; '.join(f'v{r["k"]}.{r["arm"]} {r["err"] or r["bad"]}' for r in R if r['err'] or r['bad']))
if ENG:
    eb, ea = sum(r['engaged'] for r in B), sum(r['engaged'] for r in A)
    print(f'ENGAGE B {eb}/{len(B)} A {ea}/{len(A)} re=/{ENG}/')
    if eb != len(B) or ea:
        why.append(f'NOT-ENGAGED B {eb}/{len(B)} A {ea}/{len(A)}')
if any(not r['req_ok'] for r in R):
    why.append('REQUIRE /%s/ missing in v%s' % (REQ, ','.join(str(r['k']) for r in R if not r['req_ok'])))
if any(r['peak'] > CAP for r in R):
    why.append('VRAM peak over %d MiB: %s' % (CAP, ','.join(f'v{r["k"]}.{r["arm"]}={r["peak"]}' for r in R if r['peak'] > CAP)))
if why:
    print('VERDICT INVALID ' + ' | '.join(why)); sys.exit(0)

if MODE == 'boot':
    fr = [(r['total'] - r['peak']) for r in R]
    print(f'BOOT free after cells (total - peak) MiB: ' + ' '.join(f'v{r["k"]}.{r["arm"]}={r["total"] - r["peak"]}' for r in R))
    fb = [r for r in R if r['forbid_hit']]
    if fb:
        print('VERDICT FAIL FORBID_B line in B'); sys.exit(0)
    if MIN_FREE and min(fr) < MIN_FREE:
        print(f'VERDICT FAIL free {min(fr)} MiB < {MIN_FREE} MiB'); sys.exit(0)
    print(f'VERDICT PASS booted {len(R)}/{len(R)}, min free {min(fr)} MiB'); sys.exit(0)

if MODE == 'greedy':
    def txt(r):
        return [t for _, _, c in r['cells'] for t in c['texts']]
    if len(A) >= 2 and txt(A[0]) != txt(A[1]):
        print('VERDICT INVALID-NONDET A1 != A2 (the test cannot decide)'); sys.exit(0)
    diffs = []
    for (n, _, ca), (_, _, cb) in zip(A[0]['cells'], B[0]['cells']):
        for i, (ta, tb) in enumerate(zip(ca['texts'], cb['texts'])):
            if ta != tb:
                j = next((x for x in range(min(len(ta), len(tb))) if ta[x] != tb[x]), min(len(ta), len(tb)))
                diffs.append(f'{n}[{i}] first diff at char {j} of {len(ta)}')
    print('VERDICT ' + ('IDENT-DIFFER ' + '; '.join(diffs) + ' (next: KLD row, rounding is lossless only at KLD delta < 0.0001)'
                        if diffs else f'IDENTICAL ({sum(len(c["texts"]) for _, _, c in A[0]["cells"])} replies, A1 == A2 == B)'))
    sys.exit(0)

if MODE == 'loop':
    for arm, rs in (('A', A), ('B', B)):
        cs = [c for r in rs for _, _, c in r['cells']]
        per = [c['think_period'] for c in cs if c['think_closed']]
        print(f'LOOP {arm}: cells {len(cs)} think_closed {len(per)} periods {per} mean n_gen {st.mean([c["n_gen"] or 0 for c in cs]):.0f}')
    bp = sum(1 for r in B for _, _, c in r['cells'] if c['think_closed'] and (c['think_period'] or 0) >= 2)
    ap = sum(1 for r in A for _, _, c in r['cells'] if c['think_closed'] and (c['think_period'] or 0) >= 2)
    if any(r['forbid_hit'] for r in B):
        print('VERDICT FAIL FORBID_B line in B (false fire)'); sys.exit(0)
    want = E('LOOP_EXPECT', 'fire')
    if want == 'fire':
        print('VERDICT ' + ('PASS' if bp >= 1 and ap == 0 else 'NOT-EXERCISED') + f' B period closes {bp}, A {ap}')
    else:
        print('VERDICT ' + ('PASS no false fire' if bp == 0 else f'FAIL false fire {bp}') + f' (A {ap})')
    sys.exit(0)

# speed: per seed, mean of the A visits vs mean of the B visits
dec = {'A': {}, 'B': {}}; pp = {'A': {}, 'B': {}}; acc = {'A': [], 'B': []}; cp = []
for r in R:
    for _, s, c in r['cells']:
        if c['dec']:
            dec[r['arm']].setdefault(s, []).append(c['dec']); pp[r['arm']].setdefault(s, []).append(c['pp'] or 0)
        if c['draft_n']:
            acc[r['arm']].append(c['draft_acc'] / c['draft_n'])
        cp.append(c['copy8'])
        if MODE == 'speed' and (c['n_gen'] or 0) < min(NTOK, 5120) and c['finish'] and c['finish'][0] != 'length':
            print(f'NOTE v{r["k"]}.{r["arm"]} seed {s}: reply stopped at {c["n_gen"]} tokens ({c["finish"]})')
# a reply under its token target means the prompt gave no real task or the reply broke off: never a speed result
goal = min(NTOK, 5120)
short = [f'v{r["k"]}.{r["arm"]} seed {s}: {min(c.get("n_user") or [c["n_gen"] or 0])}' for r in R for _, s, c in r['cells']
         if min(c.get('n_user') or [c['n_gen'] or 0]) < goal]
if short:
    print(f'VERDICT INVALID-SHORT {len(short)} cell(s) with a reply under {goal} tokens: ' + '; '.join(short[:6])); sys.exit(0)
seeds = sorted(set(dec['A']) & set(dec['B']))
if not seeds:
    print('VERDICT INVALID no paired seed'); sys.exit(0)
da = st.mean(st.mean(dec['A'][s]) for s in seeds); db = st.mean(st.mean(dec['B'][s]) for s in seeds)
pa = st.mean(st.mean(pp['A'][s]) for s in seeds); pb = st.mean(st.mean(pp['B'][s]) for s in seeds)
per = [100 * (st.mean(dec['B'][s]) / st.mean(dec['A'][s]) - 1) for s in seeds]
d = 100 * (db / da - 1)
print(f'DECSUM A {da:.2f} B {db:.2f} ({d:+.2f}%) per-seed {[round(x, 2) for x in per]} prefill A {pa:.1f} B {pb:.1f} '
      f'({100 * (pb / pa - 1):+.2f}%) acc A {st.mean(acc["A"]) if acc["A"] else "-"} B {st.mean(acc["B"]) if acc["B"] else "-"} '
      f'copy8 max {max(cp):.3f}')
sus = []
if not (DLO <= da <= DHI and DLO <= db <= DHI):
    sus.append(f'decode outside {DLO:g}..{DHI:g}')
if max(cp) > 0.30:
    sus.append(f'reply copies the prompt (copy8 {max(cp):.2f})')
SUSP = float(E('SUSPECT_PCT', '10'))
if abs(d) > SUSP:
    sus.append(f'delta {d:+.1f}% > {SUSP:g}% (one change rarely moves speed this much)')
if sus:
    print('VERDICT INVALID-SUSPECT ' + '; '.join(sus) + ' (look at the raw rows first)'); sys.exit(0)
ACC_TOL = E('ACC_TOL', '')
if ACC_TOL and acc['A'] and acc['B']:
    dacc = st.mean(acc['B']) - st.mean(acc['A'])
    print(f'ACC B - A {dacc:+.4f} (tolerance -{float(ACC_TOL):g})')
    if dacc < -float(ACC_TOL):
        print(f'VERDICT ACC-DROP acceptance {dacc * 100:+.2f} points (> {float(ACC_TOL) * 100:g} points), decode {d:+.2f}%'); sys.exit(0)
elif ACC_TOL:
    print('VERDICT INVALID ACC_TOL set but no draft acceptance in A or B (drafter not running?)'); sys.exit(0)
same = all(x > 0 for x in per) or all(x < 0 for x in per)
w = 'GAIN' if d > 1 and same else 'LOSS' if d < -1 and same else 'FLAT'
print(f'VERDICT {w} decode {d:+.2f}% over {len(seeds)} paired seed(s) (screen; a gate needs 6 seeds ABBA)')
