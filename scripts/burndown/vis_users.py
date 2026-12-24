#!/usr/bin/env python3
"""vis_users.py: does the default drafter-on-images path hold up? One server boot, N users at once, one image each, 2 rounds, then a text turn.
env: TAG OUT BIN MODEL ARGS USERS. PASS = every reply is HTTP 200, names the known fact in its image, was drafted, and the image users overlapped in
time; 'VISSPEC-DRAFT engaged' once per image request and in every slot; no crash, NaN, assert or CUDA error in the log.
MUTED = answers fine, but the server switched the drafter off for every image request (its rule for a block drafter on SJ-KVaRN): old behaviour, no bug."""
import base64, json, os, re, shlex, signal, subprocess, sys, threading, time, urllib.request
E = os.environ; N = int(E['USERS']); F = '/mnt/data/inkvis/fixtures/'; PORT = int(E.get('PORT', 18771 + 10 * int(E.get('CUDA_VISIBLE_DEVICES', '0')[0])))
Q = [('count.png', 'How many red circles are in this image? Explain how you counted, then end with the number.', r'\b(7|seven)\b'),
     ('code.png', 'What does this program print, and why? Walk through it line by line.', r'\b12\b'),
     ('scan.jpg', 'What is the largest headline on this page? Quote it, then say what the page reports.', r'men walk on moon')]
BAD = r'CUDA error|out of memory|failed to allocate|GGML_ASSERT|Segmentation fault|NaN detected|non-finite|nan logits|failed to decode|Invalid input batch'
if E.get('DRY') == '1': print('VERDICT DRY ok'); sys.exit(0)
if E.get('PARENT_HOLDS_GPU_LOCK') != '1': print('VERDICT INVALID no GPU lock'); sys.exit(9)
os.makedirs(E['OUT'], exist_ok=True); log = E['OUT'] + '/server.log'
env = {k: v for k, v in E.items() if not re.match(r'(GGML|LLAMA|TURBO)_', k)}; env['LLAMA_ARG_NO_CACHE_DISK'] = '1'; env['LD_LIBRARY_PATH'] = E['BIN']
p = subprocess.Popen([E['BIN'] + '/llama-server', '-m', E['MODEL'], '--host', '127.0.0.1', '--port', str(PORT)] + shlex.split(E['ARGS']), env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
peak = 0; stop = False


def vram():
    global peak
    while not stop:
        r = subprocess.run(['nvidia-smi', '-i', E.get('CUDA_VISIBLE_DEVICES', '0'), '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
        peak = max(peak, int(r or 0)); time.sleep(1)


def ask(img, q, out, i):
    c = [{'type': 'text', 'text': q}]
    if img: c.insert(0, {'type': 'image_url', 'image_url': {'url': f'data:image/{"jpeg" if img.endswith("jpg") else "png"};base64,' + base64.b64encode(open(F + img, 'rb').read()).decode()}})
    b = {'messages': [{'role': 'user', 'content': c}], 'max_tokens': 3000, 'temperature': 0.0, 'top_k': 1, 'cache_prompt': False}; t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=600))
        m = r['choices'][0]['message']; out[i] = dict(t0=t, t1=time.time(), text=m.get('content') or '', think=m.get('reasoning_content') or '', fin=r['choices'][0]['finish_reason'], **{k: r['timings'].get(k) for k in ('predicted_n', 'predicted_per_second', 'draft_n', 'draft_n_accepted')})
    except Exception as e:
        out[i] = dict(err=repr(e)[:160])


bad = []; nodraft = []; nimg = 0
try:
    th = threading.Thread(target=vram, daemon=True); th.start(); t0 = time.time(); up = False
    while time.time() - t0 < 400 and p.poll() is None and not up:
        try: up = urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=5).status == 200
        except Exception: time.sleep(2)
    if not up: print(f'VERDICT INVALID boot failed rc={p.poll()}'); sys.exit(0)
    for rnd in (0, 1, 2):
        qs = [Q[(rnd + u) % len(Q)] for u in range(N)] if rnd < 2 else [('', 'Why does a binary search need a sorted array? Answer in one paragraph.', r'sorted')]
        out = [None] * len(qs); ts = [threading.Thread(target=ask, args=(q[0], q[1], out, i)) for i, q in enumerate(qs)]
        [t.start() for t in ts]; [t.join() for t in ts]; nimg += len(qs) if rnd < 2 else 0
        for i, (q, o) in enumerate(zip(qs, out)):
            w = f'round {rnd + 1} user {i + 1} {q[0] or "text"}'
            if 'err' in o: bad.append(f'{w}: {o["err"]}'); continue
            ok = re.search(q[2], o['text'], re.I); print(f'REPLY {w}: {o["predicted_n"]} tok {o["predicted_per_second"]:.1f} tok/s drafted {o["draft_n"]} accepted {o["draft_n_accepted"]} {o["fin"]} correct={bool(ok)} | {" ".join(o["text"].split())[:110]}')
            if not ok: bad.append(f'{w}: wrong or empty answer')
            if not o['draft_n'] or not o['draft_n_accepted']: nodraft.append(f'{w}: no accepted drafts')
        if len(qs) > 1 and not any('err' in o for o in out) and max(o['t0'] for o in out) >= min(o['t1'] for o in out): bad.append(f'round {rnd + 1}: users did not overlap')
    if p.poll() is not None: bad.append(f'server exited rc={p.poll()}')
finally:
    stop = True
    try: os.killpg(p.pid, signal.SIGTERM); p.wait(60)
    except Exception: pass
t = open(log, errors='replace').read(); eng = re.findall(r'id +(\d+) \| task \d+ \| VISSPEC-DRAFT engaged', t); b = re.search('.*(' + BAD + ').*', t)
print(f'LOG engaged {len(eng)} of {nimg} image requests, slots {sorted(set(eng))}, peak {peak} MiB' + (f'; {b[0][:200]}' if b else '; no error lines'))
if b: bad.append('error line in the log')
off = len(re.findall(r'prompt has media: drafter off for this request', t))
if not eng and off >= nimg and not bad:
    print(f'VERDICT MUTED {nimg} image replies correct, drafter off on all of them, peak {peak} MiB'); sys.exit(0)
bad += nodraft
if len(eng) < nimg: bad.append(f'drafter engaged on {len(eng)} of {nimg} image requests')
if len(set(eng)) < N: bad.append(f'engaged in {len(set(eng))} of {N} slots')
if peak > 23552: bad.append(f'peak {peak} MiB')
print('VERDICT ' + ('FAIL ' + '; '.join(bad) if bad else f'PASS {nimg} image replies from {N} user(s), all correct and drafted, no errors, peak {peak} MiB'))
