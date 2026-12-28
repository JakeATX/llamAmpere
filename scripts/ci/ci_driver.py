#!/usr/bin/env python3
"""llamampere-ci driver (lane CI-DRIVER, 2026-12-19; repo copy scripts/ci/ 2026-12-21). Entry point: ci.sh beside this file;
spec: /home/jakek/home-handover/CI_SUITE.md (the llamampere-ci skill).

Subcommands:  <tier> <commit> [opts]   plan + build + static checks + Windows dispatch + submit GPU jobs (idempotent)
              collect <commit>          pull results (HOME too), write /mnt/data/surge/handoffs/CI-<sha7>.md
              status <commit>           job/row states (read-only)
              parse <row.json> <outdir> (inside GPU jobs) turn harness output into <outdir>/result.json

State: $CI_STATE_ROOT/<sha7>/ (default /mnt/data/surge/ci; state.json, rows/, jobs/, logs/, out/<row>/, harness/ = pinned harness copies).
Worktree + build: $CI_WORK_ROOT/wt-ci-<sha7>, $CI_WORK_ROOT/build-ci-<sha7> (default /mnt/data/surge).
HOME mirror: /home/jake-k/ci/<sha7>/ (jobs/, harness/, out/, logs/). Nothing is written in --dry-run (it only reads git, the
queues' file names and, over ssh, which HOME input files exist).
"""
import argparse, glob, hashlib, json, os, re, shlex, subprocess, sys, time
import ctypes, fcntl, math, signal, statistics, tempfile, zipfile
from pathlib import Path

# ---------------------------------------------------------------- fixed paths (source of truth: SKILL.md, coord SKILL.md)
REPO = '/home/jakek/readmectx'
GH_REPO = 'JakeATX/llamAmpere'
HERE = os.path.dirname(os.path.abspath(__file__))
STATE_ROOT = os.environ.get('CI_STATE_ROOT', '/mnt/data/surge/ci')   # /mnt/data below its floor: point both at /home/jakek/v093surge
WORK_ROOT = os.environ.get('CI_WORK_ROOT', '/mnt/data/surge')        # wt-ci-<sha7>/ + build-ci-<sha7>/ live here
for _r in (STATE_ROOT, WORK_ROOT):
    if not re.fullmatch(r'/[\w/.-]+', _r) or '..' in _r: raise SystemExit(f'invalid CI root {_r!r}')
HANDOFFS = '/mnt/data/surge/handoffs'
RB2 = '/home/jakek/qwen38-bench/.locks/rbuild2.sh'
ANYSUBMIT = '/home/jakek/qwen38-bench/.locks/anysubmit.sh'
CARDQ = '/home/jakek/qwen38-bench/.locks/cardq'            # Taichi GPU0 queue (spool/ running/ done/<name>.json)
GPU1 = '/home/jakek/rentq-rent/gpu1'                        # Taichi GPU1 queue (spool/, done.<name>.json)
HOME_SSH = 'home'
HOME_ROOT = '/home/jake-k/ci'
HOME_CARDQ = '/home/jake-k/qwen38-bench/.locks/cardq'
HOME_Q88ABBA = '/home/jake-k/q88base/h/q88abba_home.sh'
HOME_WIKI = '/home/jake-k/qwen38-bench/kl_eval/wiki.test.raw'   # inkbench.py falls back to it on HOME (same sha256 as WIKI, 12-21)
VRENT = '/home/jakek/rentq-rent/bin/vrent'
RELAY_PULL = '/home/jakek/qwen38-bench/.locks/relay/pull.sh'
LAUNCH_CHECK = '/home/jakek/.claude/skills/llamampere-ship/launch_check.sh'
PLAUS = '/home/jakek/home-handover/PLAUSIBILITY.md'
HARNESS = {  # pinned into <state>/harness at plan time (SKILL 5: never edit a copy running jobs use)
    'ident.py': '/mnt/data/surge/merge/h/ident.py',          # greedy identity, imports /mnt/data/inkflags/h/inkbench.py
    'q4mux3.py': '/mnt/data/relq4/h/q4mux3.py',              # 1-4 users
    'vision_ci.py': '/mnt/data/surge/cand52/vision_ci.py',   # 6 images + multi-image + ctx shift + text ratio
    'kvpreset-rel.sh': '/mnt/data/relq4/rel/h/kvpreset-rel.sh',  # full-preset KLD (preset env copied 12-04)
}
Q88DIR = '/mnt/data/surge/MIXPROFILE'
HARNESS['inkbench.py'] = '/mnt/data/inkflags/h/inkbench.py'
WIKI = '/mnt/data/inkflags/data/wiki.test.raw'
LOCKS = '/home/jakek/qwen38-bench/.locks'
IMAGES = ['/mnt/data/ghtriage-20261119/vision/test-1.jpeg'] + [f'/mnt/data/inkvis/fixtures/{x}' for x in
                                                                 ('photo.jpg', 'chart.png', 'code.png', 'count.png', 'diagram.png')]
VCAP = 23552
DSPARK = '/mnt/data/inkling2/Inkling-2-Mini-DSpark-Q8_0-fold.gguf'
PLE = '/mnt/data/models/qwen4-35b-a3b/qwen4_ple_iq4_nl.gguf'
OWNER = 'CI-DRIVER'

# ---------------------------------------------------------------- Nano = the v0.9.3 model (Mistral 5 Nano, arch nemochonk)
# Flags are Gemini's v0.9.3 runs as written (/mnt/data/surge/handoffs/v093_stack_integration.md sections 3 and 5; HOME
# /mnt/models/nano-v092rc/v093_home_finale/run_pf_dec.sh): experts in host RAM with the VRAM expert cache (--cpu-moe
# --moe-cache-prior 0.10), --cache-ram 0, LLAMA_ARG_NO_CACHE_DISK=1 (the harnesses set it), SJ-KVaRN 4/4 = the shipped KV default.
# No flip candidates (auto:nano48h, SMQA=2, COHORT): CI tests what ships. Taichi has only nano-3.4 (no space on /mnt/data for
# the 41 GiB S4a), so Taichi rows are code identity on 3.4 and every ship-file row (S4a) runs on HOME.
NANO_ARGS = '-ngl 99 --cpu-moe --moe-cache-prior 0.10 --cache-ram 0 --no-warmup'
NANO = {
    'taichi': dict(model='/mnt/data/surge/pfprior/model/nano-3.4.gguf', label='Nano 3.4 (Taichi copy; code identity)', ram=48),
    'home': dict(model='/mnt/models/nano-v092rc/nano-3.6-S4a.gguf', label='Nano 3.6-S4a (v0.9.3 file)', ram=44),
}
NANO_HOME = '/mnt/models/nano-v092rc'
NANO_CLIENT = NANO_HOME + '/v093_home_finale/client_pf_dec.py'       # Gemini's decode client (fresh2 code/docs, temp 1 top_k 20)
NANO_PROMPTS = [NANO_HOME + f'/prompts/fresh2/fresh2.{k}.prompt.txt' for k in ('code', 'docs')]
NANO_E21 = NANO_HOME + '/nano_e21'                                     # Gemini's coding/agentic/RAG KLD suite (12,288 scored tokens)
NANO_TEACHER = '/home/jake-k/wqmirror/m5/out/nano-native-mxfp4.gguf'  # native parent = KLD teacher
NANO_PINNED = [NANO_CLIENT, NANO_E21 + '/run_nano_e21_kld.sh', NANO_E21 + '/score_nano_e21.py']  # sha256-pinned on HOME at first sync

# ---------------------------------------------------------------- models (Taichi paths; HOME paths only where a HOME row uses them)
# extra = server args; kv = args the multi-user rows add (presets set their own KV); ram = honest host GiB need at start.
M24 = {
    '24dense': dict(kind='dense', model='/mnt/data/hotfix0701/m24/P76.gguf', extra='--preset 24dense', ctx=131072, kv='', ram=32,
                    mmproj='/mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf', label='Qwen3.8 27B P76 AI4 / 24dense'),
    '24ink': dict(kind='moe', model='/mnt/data/inkling2/Inkling-2-Mini-NVFP4-native-q8d.gguf', extra=f'--preset 24ink -md {DSPARK}',
                  ctx=262144, kv='', ram=40, mmproj='/mnt/data/inkvis/mmproj/mmproj-Inkling-2-Mini-Q8_0.gguf',
                  label='Inkling 2 Mini NQ q8d + DSpark / 24ink'),
    'qwen4': dict(kind='moe', model='/home/jakek/models/qwen4-35b-a3b/hq/Qwen4-35B-A3B-24gb_hq.gguf', extra=f'--ple {PLE}',
                  ctx=131072, kv='-fa on -ctk sjkvarn4 -ctv sjkvarn4', ram=40,
                  mmproj='/mnt/data/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf', label='Qwen4-35B-A3B 24gb_hq + PLE iq4_nl'),
    'gemma4': dict(kind='dense', model='/mnt/data/models/gemma4/gemma-4-31B-it-IQ4_XS.gguf', extra='', ctx=131072,
                   kv='-fa on -ctk sjkvarn4 -ctv sjkvarn4', ram=32, mmproj='/mnt/data/models/gemma4/mmproj-F16.gguf',
                   label='Gemma 4 31B IQ4_XS (SKILL asks Q6_K / our file: not on Taichi)'),
}
MAIN3 = ['24dense', '24ink', 'qwen4']
HOME_MODELS = {'24dense': 'P=24dense', '24ink': 'P=24ink'}   # q88abba_home.sh knows these two
# small presets: emulated on a 3090 with the preset's VRAM cap (same as rcmerge3/ident8ts.sh); headed line = total - 1024 (SKILL 6)
def _cap(gb): return f'GGML_CUDA_VRAM_CAP_MIB={gb * 1024} GGML_CUDA_VRAM_CAP_CEIL_MIB={VCAP}'
SMALL = {
    '8dense': dict(fam='24dense', gb=8, model='/mnt/data/hfpub/m/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2M10-iw-healed.gguf', ctx=204800, ram=31),
    '10dense': dict(fam='24dense', gb=10, model='/home/jakek/mnt-models/ppfuse-ai2/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2.gguf', ctx=262144, ram=31),
    '12dense': dict(fam='24dense', gb=12, model='/mnt/data/hotfix0701/m12/L0.gguf', ctx=262144, ram=31),
    '16dense': dict(fam='24dense', gb=16, model='/mnt/data/hotfix0701/m12/L0.gguf', ctx=262144, ram=31),
    '8ink': dict(fam='24ink', gb=8, model='/mnt/data/inksmall/enc/Inkling-2-Mini-S34d-fold.gguf', ctx=204800, ram=63),
    '10ink': dict(fam='24ink', gb=10, model='/mnt/data/inksmall/enc/Inkling-2-Mini-S34d-fold.gguf', ctx=262144, ram=63),
    '12ink': dict(fam='24ink', gb=12, model='/home/jakek/nvfp4-workstreams/overnight-v4-models/Inkling-2-Mini-12ink-v08-1mldlq-fold.gguf', ctx=262144, ram=63),
    '8qwen4': dict(fam='qwen4', gb=8, model='/mnt/data/models/qwen4-35b-a3b/8gb/Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf', ctx=204800, ram=40, ple=True),
    '10qwen4': dict(fam='qwen4', gb=10, model='/mnt/data/models/qwen4-35b-a3b/10gb/Qwen4-35B-A3B-ATX-10GB-3.1bpw.gguf', ctx=262144, ram=40, ple=True),
    '12qwen4': dict(fam='qwen4', gb=12, model='/mnt/data/models/qwen4-35b-a3b/12gb/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf', ctx=262144, ram=40, ple=True),
    '16qwen4': dict(fam='qwen4', gb=16, model='/mnt/data/models/qwen4-35b-a3b/12gb/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf', ctx=262144, ram=40, ple=True),
}
RENT_CARDS = {8: 'RTX 3070 / 3060 Ti 8 GB', 10: 'RTX 3080 10 GB', 12: 'RTX 3060 12 GB'}
RENT_PRESET = {8: '8dense', 10: '10dense', 12: '12dense'}   # one boot row per real card (dense family; Inkling small needs 63 GB host)

# ---------------------------------------------------------------- v0.9 feature unit tests (SKILL 2.5): path regex -> tests
FEATURES = [
    ('KV tiering --kv-tier', r'kv[-_]tier', ['test-kv-tier']),
    ('RAM tier / cache for experts', r'moe[-_](ram|cache)', ['test-moe-ram-tier', 'test-moe-cache', 'test-moe-cache-fit', 'test-moe-cache-policy']),
    ('EXL3 + .safetensors loading', r'exl3|safetensors', ['test-exl3-cpu', 'test-exl3-buun-cpu', 'test-exl3-decode', 'test-exl3-tensor-split', 'test-safetensors-registry']),
    ('--decensor / --cvec-mode / GLP', r'cvec|decensor|glp', ['test-cvec-project', 'test-glp-interop']),
    ('hot/cold expert files', r'moe[-_](bucket|bank)', ['test-moe-bucket', 'test-moe-bank']),
    # v0.9.3 Nano stack: the CPU suites from Gemini's int/v093-stack run (v093_stack_integration.md section 2)
    ('Nano draft + spec stack', r'nemochonk|spec(ulative)?-cohort|hybrid-ngram|mtp-(vocab|draft|gpu-verify)|nano-draft',
     ['test-spec-cohort', 'test-spec-hybrid-ngram', 'test-mtp-vocab-builtin', 'test-nano-draft-shortlist',
      'test-mtp-draft-ahead-pq', 'test-mtp-gpu-verify-pq']),
]

# ---------------------------------------------------------------- small helpers
def sh(cmd, check=False, cwd=None, timeout=None, env=None):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, errors='replace', cwd=cwd, timeout=timeout, env=env)
    if check and r.returncode:
        raise SystemExit(f'FAILED ({r.returncode}): {cmd}\n{r.stderr[-2000:]}')
    return r
def git(*a, check=True):
    env = {k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_NO_LAZY_FETCH='1', GIT_NO_REPLACE_OBJECTS='1')
    return sh(['git', '-C', REPO, *a], check=check, env=env).stdout.strip()
def now(): return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
def wjson(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True); t = p + '.tmp'
    with open(t, 'w') as f: json.dump(d, f, indent=1)
    os.replace(t, p)
def rjson(p, default=None):
    try: return json.load(open(p))
    except Exception: return default
def safe(s): return re.sub(r'[^A-Za-z0-9._-]', '_', s)

CI_REF = re.compile(r'^refs/heads/ci/rc-[A-Za-z0-9._-]+$')
def assert_ci_ref(ref):
    """HARD: the only remote ref this tool ever pushes is refs/heads/ci/rc-*; never main, master, tags, or a force push."""
    if not CI_REF.fullmatch(ref) or '..' in ref or ref.endswith(('.', '.lock')):
        raise SystemExit(f'REFUSED push target {ref!r}: only refs/heads/ci/rc-* is allowed')
    return ref

def check_prio(prio, timeout_s, tier, release_gate):
    """Lower runs first; default 50. < 25 only for a job of <= 600 s (prio 24 rule), or T2 + --release-gate (SKILL 0.5: prio 1)."""
    if prio < 25 and timeout_s > 600 and not (tier == 'T2' and release_gate):
        return 50, f'prio {prio} refused for a {timeout_s} s job (prio < 25 only for jobs <= 600 s or T2 --release-gate); using 50'
    return prio, None

# ---------------------------------------------------------------- plan
def guess_touch(files):
    score = {m: 0 for m in [*M24, 'nano']}
    for f in files:
        l = f.lower()
        if re.search(r'qwen4|qsa|ple[-_.]|q4fast', l): score['qwen4'] += 1
        if re.search(r'inkling|ink[-_]|dspark|moe-arena', l): score['24ink'] += 1
        if 'gemma' in l: score['gemma4'] += 1
        if re.search(r'nemochonk|nano|sparse-mqa|smqa|gdp[-_]|m5[-_]', l): score['nano'] += 1
        if re.search(r'qwen35|qwen3\.?8|lsa|dspine|swift', l): score['24dense'] += 1
    t = [m for m, s in sorted(score.items(), key=lambda x: -x[1]) if s > 0]
    why = 'from diff paths ' + ', '.join(f'{m}={score[m]}' for m in t) if t else 'no model-specific path in the diff: 24dense (release headline)'
    return (t or ['24dense']), why

def features_touched(files, build_bin):
    out = []
    for name, rx, tests in FEATURES:
        if any(re.search(rx, f, re.I) for f in files): out.append((name, tests))
    # test-backend-ops needs the touched ops named (lane work, SKILL 2.1); *-gpu tests need a card: both left out of the CPU list
    changed_tests = sorted({os.path.splitext(os.path.basename(f))[0] for f in files if re.fullmatch(r'tests/test-[a-zA-Z0-9_.-]+\.cpp', f)}
                           - {'test-backend-ops'})
    changed_tests = [t for t in changed_tests if not re.search(r'gpu|cuda', t)]
    if changed_tests: out.append(('tests changed in the diff', changed_tests))
    return out

def row(**k):
    k.setdefault('cards', 1); k.setdefault('seeds', '-'); k.setdefault('cache', '-'); k.setdefault('users_ctx', '-')
    k.setdefault('note', ''); k.setdefault('missing', [])
    k['id'] = safe(k['id']); return k

def ident_row(tier, m, plens, sm=None, reserve=1024):
    if sm:
        s = SMALL[sm]; fam = M24[s['fam']]
        extra = f'--preset {sm}' + (f' --ple {PLE}' if s.get('ple') else '')
        miss = [] if s['model'] and os.path.exists(s['model']) else [s['model'] or f'no model path known for {sm} (add it to SMALL in ci_driver.py)']
        mode = 'headed' if reserve == 1024 else 'headless'
        cap = s['gb'] * 1024 - reserve
        if mode=='headless': extra=extra.replace('--preset '+sm,'--preset '+sm+'-headless')
        if sm=='10dense': extra+=' --attn-sparse-map /mnt/data/hfpub/m/lsa-qwen38-27b-d2048.gguf'
        extra += f' --fit-target {reserve}'
        return row(id=f'{tier}-ident-{sm}-{mode}', tier=tier, check=f'boot+fit+identity ({mode}, cap {cap} MiB)', kind='ident',
                   model=sm, file=f'{os.path.basename(s["model"] or "?")} / {sm}', host='taichi', group=sm, m_path=s['model'], extra=extra,
                   ctx=s['ctx'], cape=_cap(s['gb']), vcap=cap, ballast=VCAP-s['gb']*1024, plens=plens, users_ctx=f'1 x {s["ctx"]//1024}K',
                   cache='preset', ram=s['ram'], timeout=1200 + 300 * (100000 in plens), missing=miss, family=fam['kind'])
    d = M24[m]
    t = int(2 * (150 + (60 if m == '24ink' else 0) + sum(p / 1500 + 20 for p in plens)) * 1.5)
    return row(id=f'{tier}-ident-{m}-' + '-'.join(str(p // 1000) + 'k' for p in plens), tier=tier,
               check='boot+identity vs prev release (greedy, 256 tok)', kind='ident', model=m, file=d['label'], host='taichi', group=m,
               m_path=d['model'], extra=d['extra'] + (' ' + d['kv'] if d['kv'] else ''), ctx=d['ctx'], cape='', vcap=VCAP, plens=plens,
               users_ctx='1 x ' + '/'.join(f'{p//1000}K' for p in plens), cache='preset default' if not d['kv'] else 'SJ-KVaRN 4/4',
               ram=d['ram'], timeout=max(600, t), missing=[p for p in (d['model'],) if not os.path.exists(p)], family=d['kind'])

def vision_row(tier, m):
    d = M24[m]
    smoke = tier == 'T0'
    check = 'vision: one image + text ratio' if smoke else 'vision: 6 images + multi-image + ctx shift + text ratio'
    return row(id=f'{tier}-vision-{m}', tier=tier, check=check, kind='vision', model=m, smoke=smoke,
               file=d['label'] + ' + ' + os.path.basename(d['mmproj']), host='taichi', group=m, users_ctx='1 x 32K',
               cache='preset' if not d['kv'] else 'SJ-KVaRN 4/4', ram=d['ram'], timeout=1800,
               missing=[p for p in (d['model'], d['mmproj'], *(IMAGES[:1] if smoke else IMAGES)) if not os.path.exists(p)])

def mu_row(tier, m, users, depths, seeds, sm_split=None):
    d = M24[m]; args = (d['extra'] + ' ' + d['kv']).strip()
    if sm_split:
        arms = ';'.join(f'{name}={bv}|MODEL:{d["model"]} {args} -sm {mode}'
                        for name, bv, mode in [('BASE','BASEBIN','layer'), ('BASE_TENSOR','BASEBIN','tensor'),
                                               ('LAYER','CANDBIN','layer'), ('TENSOR','CANDBIN','tensor')])
        stock = 'BASE'
    else:
        arms = f'BASE=BASEBIN|MODEL:{d["model"]} {args};CAND=CANDBIN|MODEL:{d["model"]} {args}'; stock = 'BASE'
    est = mu_est(users, depths, seeds) * (2 if sm_split else 1) + 300
    return row(id=f'{tier}-mu-{m}-u{"".join(map(str, users))}-' + '-'.join(f'{x//1000}k' for x in depths) + (f'-2card' if sm_split else ''),
               tier=tier, check=('2-card -sm layer vs tensor, ' if sm_split else '') + f'{"/".join(map(str, users))} users q88 chat, temp 1, 5,120 tok/user',
               kind='mu', model=m, file=d['label'], host='taichi', group=m + ('-2card' if sm_split else ''), arms=arms, stock=stock,
               users=users, depths=depths, nseeds=seeds, users_ctx=f'{"/".join(map(str, users))} x ' + '/'.join(f'{x//1000}K' for x in depths),
               cache='SJ-KVaRN 4/4' if d['kv'] else 'preset (SJ-KVaRN 4/4)', seeds=str(seeds), ram=d['ram'] + 8 * (max(users) - 1),
               timeout=est, cards=2 if sm_split else 1, missing=[p for p in (d['model'], Q88DIR) if not os.path.exists(p)],
               note='screen (not a gate): ' + str(seeds) + ' seed(s)' if seeds < 6 else '')

def mu_est(users, depths, seeds, prefill=2000, decode=50):
    est = 0
    for U in users:
        for dp in depths:
            est += (U * dp / prefill + 5120 / (decode / U ** 0.6)) * seeds * 2
        est += 2 * seeds * 180   # boot + warm round per session (BLK=1)
    return int(est * 1.3)

# ---------------------------------------------------------------- Nano rows (home_need = HOME paths, checked over ssh at plan time)
def nano_ident_row(tier, host, plens):
    d = NANO[host]
    t = int(2 * (240 + sum(p / 1000 + 60 for p in plens)) * 1.5)   # 41 GiB mmap boot per arm; experts on the CPU (~1.9K tok/s prefill)
    return row(id=f'{tier}-ident-nano-{host}-' + '-'.join(f'{p//1000}k' for p in plens), tier=tier,
               check='boot+identity vs prev release (greedy, 256 tok)', kind='ident', model='nano', file=d['label'], host=host,
               group='nano' if host == 'taichi' else 'nano-home', m_path=d['model'], extra=NANO_ARGS,
               ctx=131072 if max(plens) > 30000 else 32768, cape='', vcap=VCAP, plens=plens,
               users_ctx='1 x ' + '/'.join(f'{p//1000}K' for p in plens), cache='SJ-KVaRN 4/4 (default)', ram=d['ram'],
               timeout=max(900, t), family='moe', note='experts in host RAM (--cpu-moe) by design',
               missing=[] if host == 'home' or os.path.exists(d['model']) else [d['model']],
               home_need=[d['model']] if host == 'home' else [])

def nano_mu_row(tier, users, depths, seeds, group='nano-home'):
    d = NANO['home']; args = f'MODEL:{d["model"]} {NANO_ARGS}'
    return row(id=f'{tier}-mu-nano-u{"".join(map(str, users))}-' + '-'.join(f'{x//1000}k' for x in depths), tier=tier,
               check=f'{"/".join(map(str, users))} users q88 chat, temp 1, 5,120 tok/user', kind='mu', model='nano', file=d['label'],
               host='home', group=group, arms=f'BASE=BASEBIN|{args};CAND=CANDBIN|{args}', stock='BASE', users=users,
               depths=depths, nseeds=seeds, users_ctx=f'{"/".join(map(str, users))} x ' + '/'.join(f'{x//1000}K' for x in depths),
               cache='SJ-KVaRN 4/4 (default)', seeds=str(seeds), ram=d['ram'], timeout=mu_est(users, depths, seeds, 1500, 15) + 300,
               missing=[p for p in (Q88DIR,) if not os.path.exists(p)], home_need=[d['model']],
               note='experts in host RAM (--cpu-moe); ' + ('screen (not a gate): ' + str(seeds) + ' seed(s)' if seeds < 6 else ''))

def nano_speed_row(tier):
    d = NANO['home']
    return row(id=f'{tier}-speed-nano-100k', tier=tier, kind='nanospeed', model='nano', file=d['label'], host='home', group='nano-speed',
               check='1-user decode ABBA vs prev release (fresh2 code+docs ~96K prompt, chat, temp 1 top_k 20 top_p 0.95, 5,200 max tok, natural EOS)',
               users_ctx='1 x 104K (-c 106496)', cache='SJ-KVaRN 4/4 (default)', seeds='6 per arm (code 201-203, docs 204-206; visits A B B A)',
               ram=d['ram'], timeout=5400, home_need=[d['model'], NANO_CLIENT, *NANO_PROMPTS],
               note='HOME 3090 Ti 350 W; no Nano band in PLAUSIBILITY.md yet (bb3 240 W stack ref 95.6 tok/s seed 202):')

def nano_kld_row(tier):
    d = NANO['home']
    return row(id=f'{tier}-kld-nano-e21', tier=tier, kind='nanokld', model='nano', file=d['label'] + ' vs native teacher', host='home',
               group='nano-kld', check='nano_e21 KLD (coding/agentic/RAG 12,288 tok, score batch 5) prev release vs cand, same teacher; bar |delta| < 0.0001',
               users_ctx='1 x 12K', cache='SJ-KVaRN 4/4 both', ram=48, timeout=9000,
               home_need=[d['model'], NANO_TEACHER, *NANO_PINNED[1:], *(f'{NANO_E21}/traj/{x}.{e}' for x in ('coding', 'agentic', 'rag') for e in ('i32', 'u8'))],
               note='teacher written once by the prev-release arm into the row dir (24 GiB on HOME), deleted when the row ends;')

def nano_rows(tier):
    if tier in ('T0', 'T2-point'):
        return [nano_ident_row(tier, 'taichi', [3000]), nano_ident_row(tier, 'home', [3000]), nano_mu_row(tier, [2], [32000], 1)]
    rows = [nano_ident_row(tier, 'taichi', [3000, 100000]), nano_ident_row(tier, 'home', [3000] + ([100000] if tier == 'T2' else [])),
            # One job per depth so 32K results land first. T1 = 1-seed screen: Nano 4-user decode with experts in host RAM is
            # ~6 tok/s/user (v093_stack_integration.md 3B), 2 seeds at both depths would be ~9 h of HOME. T2 = 2 seeds.
            *(nano_mu_row(tier, [1, 2, 3, 4], [d], 2 if tier == 'T2' else 1, 'nano-home' if d < 50000 else 'nano-mu-100k')
              for d in (32000, 100000)), nano_kld_row(tier)]
    if tier == 'T2' or 'speed' in touch_flags: rows.append(nano_speed_row(tier))
    rows.append(manual_row(tier, 'Nano GPU op tests', 'test-backend-ops -b CUDA0 -o GDP_NET / SPARSE_MQA / SPARSE_MQA_SELECT / LIGHTNING_INDEXER, '
                           'default and with each kill switch (GGML_CUDA_GDP_WY_PREFILL=0, GGML_CUDA_SMQA_PREFILL_TC=0); test-moe-bucket on CUDA0; '
                           'test-sjkvarn-tree1seq --check-ahead (v093_stack_integration.md section 2)', 'nano'))
    if tier == 'T2':
        rows.append(manual_row(tier, 'Nano vision', 'no Nano mmproj on Taichi or HOME: vision row needs a file (vision is a release item)', 'nano'))
        rows.append(manual_row(tier, 'Nano 2-card hybrid TP + CPU split', 'feat/v093-nano-hybrid-tp / feat/v093-nano-cpu-split not merged at plan time', 'nano'))
        rows.append(manual_row(tier, 'Nano small-card presets', 'no Nano preset in common/preset.cpp yet', 'nano'))
    return rows

def resolve_home_needs(rows):
    """One read-only ssh: which HOME inputs are missing. Unreachable HOME = every HOME row NOT-RUN with that reason."""
    paths = sorted({p for r in rows for p in r.get('home_need', [])})
    if not paths: return
    q = shlex.join(['bash', '-c', 'for p in "$@"; do test -e "$p" || echo "MISSING $p"; done; echo CHECKED', '_', *paths])
    try: x = sh(['timeout', '30', 'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOME_SSH, q])
    except (OSError, subprocess.SubprocessError): x = None
    if x is None or x.returncode or not x.stdout.rstrip().endswith('CHECKED'):
        gone = {p: f'HOME unreachable, unchecked: {p}' for p in paths}
    else:
        gone = {line[8:]: f'HOME {line[8:]}' for line in x.stdout.splitlines() if line.startswith('MISSING ')}
    for r in rows:
        r['missing'].extend(gone[p] for p in r.get('home_need', []) if p in gone)

def speed_row(tier, m, depth):
    return row(id=f'{tier}-speed-{m}-{depth//1000}k', tier=tier, check='1-user speed ABBA vs prev release (q88, chat, temp 1, 5,120 tok)',
               kind='speed', model=m, file=M24[m]['label'], host='home', group=f'speed-{m}-{depth//1000}k', pvar=HOME_MODELS[m], depth=depth,
               users_ctx=f'1 x {depth//1000}K', cache='preset', seeds='6 (A B B A A B x 2)', ram=M24[m]['ram'], timeout=3600 if depth >= 100000 else 2700)

def kld_row(tier, preset, preset_changed):
    miss = [] if not preset_changed else [f'common/preset.cpp changed since the prev release: re-copy the preset env into kvpreset-rel.sh first (SKILL 3.2)']
    prefix = 'ink_' if 'ink' in preset else ''
    inputs = [f'/mnt/data/kvloss/data/{prefix}d{d}k.{ext}' for d in (16,98) for ext in ('ids.i32','mask.u8')]
    inputs += [(M24.get(preset) or SMALL[preset])['model']]
    if preset.endswith('dense') and preset != '24dense':
        inputs.append('/mnt/data/hfpub/m/lsa-qwen38-27b-d2048.gguf')
    if preset == '8dense': inputs.append('/mnt/data/hfpub/m/mtp-dm.gguf')
    miss.extend(x for x in inputs if not os.path.isfile(x))
    return row(id=f'{tier}-kld-{preset}', tier=tier, check='full-preset KLD vs f16-KV base (16K w1 / 98K w8, sealing proof)', kind='kld',
               model=preset, file=preset, host='taichi', group=f'kld-{preset}', preset=preset, users_ctx='1 x 16K/98K', cache='preset vs f16',
               ram=40 if 'ink' not in preset else 63, timeout=7800, missing=miss)

def manual_row(tier, check, why, model='-'):
    return row(id=f'{tier}-manual-{safe(check)[:40]}', tier=tier, check=check, kind='manual', model=model, file='-', host='manual', note=why)

def plan_rows(tier, touch, files, preset_changed, allow_rent, offers):
    rows = [row(id=f'{tier}-launch-check', tier=tier, check='launch_check.sh vs prev release (0 GPU)', kind='launch', model='-', file='-', host='local'),
            row(id=f'{tier}-build-linux', tier=tier, check='Linux build (all targets) + --version preflight + sha256', kind='build', model='-', file='-', host='local'),
            row(id=f'{tier}-build-windows', tier=tier, check='Windows: push ci/rc-<sha7> + build-cuda-windows.yml on ci/rc-cache', kind='windows', model='-', file='-', host='local')]
    changed = features_touched(files, None)
    if tier == 'T2': changed = [(n,t) for n,_,t in FEATURES] + [x for x in changed if x[0].startswith('tests changed')]
    # Unknown tests can require a GPU, model or special arguments. Never guess by running them unqueued.
    listed = {t for _,_,ts in FEATURES for t in ts}
    for name, tests in changed:
        if name.startswith('tests changed'):
            extra = sorted(set(tests) - listed)
            if extra: rows.append(manual_row(tier, 'changed tests requiring classification', 'check CMake arguments and GPU needs: ' + ', '.join(extra)))
            continue
        gpu_tests = {'test-moe-cache','test-exl3-decode','test-exl3-tensor-split'}
        if gpu_tests.intersection(tests):
            rows.append(manual_row(tier, 'queued unit tests for ' + name, 'paired GPU job required: ' + ', '.join(sorted(gpu_tests.intersection(tests)))))
        tests = [t for t in tests if t not in gpu_tests]
        rows.append(row(id=f'{tier}-units-{safe(name)[:30]}', tier=tier, check=f'unit tests (CPU, fenced): {name}', kind='units', model='-',
                        file=' '.join(tests), host='local', tests=tests))
        if name != 'tests changed in the diff':
            rows.append(manual_row(tier, f'live row: {name}', 'SKILL 2.5 live row: by hand (no generic harness yet)'))
    m24 = [m for m in touch if m in M24]
    nano = 'nano' in touch or tier == 'T2'
    T = m24[0] if m24 else '24dense'
    if tier in ('T0', 'T2-point'):
        rows += [ident_row(tier, m, [3000]) for m in MAIN3]
        rows.append(vision_row(tier, T))
        if m24 or not nano: rows.append(mu_row(tier, T, [2], [32000], 1))
    if tier == 'T1':
        rows += [ident_row(tier, m, [3000, 100000] if m in touch else [3000]) for m in dict.fromkeys(MAIN3+m24)]
        rows.append(vision_row(tier, T))
        for m in m24:
            rows.append(mu_row(tier, m, [1, 2, 3, 4], [32000, 100000], 2))
            if m in ('24dense', '24ink'): rows.append(kld_row(tier, m, preset_changed))
            if m == 'gemma4': rows.append(manual_row(tier, 'Gemma KLD', 'needs model-specific KLD harness', m))
            if m == 'qwen4': rows.append(manual_row(tier, 'KLD qwen4 (kld083 harness)', 'QWEN4DAY0 kld083 harness has no CI wrapper yet', 'qwen4'))
            rows += [ident_row(tier, None, [3000], sm=s) for s, v in SMALL.items() if v['fam'] == m]
        if 'speed' in touch_flags: rows += [speed_row(tier, m, 100000) for m in m24 if m in HOME_MODELS]
    if tier == 'T2':
        rows.append(manual_row(tier, 'audit A: silent problems', 'SKILL 2.4: separate read-only agent, before GPU release testing'))
        rows.append(manual_row(tier, 'audit B: missed work', 'SKILL 2.4: separate read-only agent'))
        rows.append(manual_row(tier, 'live Windows 11 test (ssh work, RTX 5070)', 'SKILL 2.2.1 HARD; Windows runtime only, never a speed row'))
        for m in M24:
            rows.append(ident_row(tier, m, [3000, 100000]))
            rows.append(vision_row(tier, m))
            rows.append(mu_row(tier, m, [1, 2, 3, 4], [32000, 100000], 2))
            rows.append(mu_row(tier, m, [2, 3, 4], [32000], 1, sm_split=True))
        rows += [speed_row(tier, m, d) for m in HOME_MODELS for d in (3000, 32000, 100000)]
        rows.append(manual_row(tier, 'qwen4 + gemma4 6-seed speed ABBA', 'no HOME runner for these models yet (q88abba_home.sh knows 24dense/24ink)'))
        rows += [kld_row(tier, p, preset_changed) for p in ('24dense', '24ink', '8dense', '10dense', '12dense', '8ink', '10ink', '12ink')]
        rows += [ident_row(tier, None, [3000], sm=s) for s in SMALL]
        rows += [ident_row(tier, None, [3000], sm=s, reserve=500) for s in SMALL]
        rows.append(manual_row(tier, 'small preset live checks', 'SKILL 6: GPU prefill and streamer, LoRA, 2u NaN, 100K speed, vision, remaining preset KLD and real-card matrix'))
        rows.append(manual_row(tier, 'Qwen4 stock and Gemma release file', 'SKILL 3: stock UD-IQ4_XS, Gemma Q6_K/our file and their KLD gates'))
        rows.append(manual_row(tier, 'tensor-split identity/KLD (functionally identical)', 'owner TSPMAX; CI reports only'))
        for gb in (8, 10, 12):
            if allow_rent and str(gb) in offers:
                p = RENT_PRESET[gb]; s = SMALL[p]
                rows.append(row(id=f'{tier}-rent-{gb}gb', tier=tier, check=f'real-card boot+identity+2u 32K ({RENT_CARDS[gb]})', kind='rent',
                                model=p, file=os.path.basename(s['model']), host='rent', group=f'rent-{gb}gb', offer=offers[str(gb)], gb=gb, m_path=s['model'],
                                ctx=s['ctx'], users_ctx=f'1 x {s["ctx"]//1024}K + 2 x 32K', cache='preset', ram=s['ram'], timeout=5400,
                                missing=[] if os.path.exists(s['model']) else [s['model']]))
            else:
                rows.append(manual_row(tier, f'real-card {gb} GB ({RENT_CARDS[gb]})',
                                       'needs --allow-rent --offer ' + f'{gb}=<id picked by COORD>'))
    if nano: rows += nano_rows(tier)
    if tier == 'T2-point':
        rows.append(manual_row(tier, 'the fix\'s own test', 'named by the fixer lane'))
        rows.append(manual_row(tier, 'live Windows 11 test (ssh work, RTX 5070)', 'SKILL 2.2.1 HARD'))
    if tier == 'T2-point':
        rows.extend(manual_row(tier, f'audit {x}', 'independent release audit before GPU work') for x in 'AB')
    if any(f.startswith('ggml/') for f in files):
        rows.append(manual_row(tier, 'test-backend-ops', 'fenced CPU reference for each touched op, name ops and record parity'))
    if any('qwen4' in f.lower() or 'preset.cpp' in f for f in files) or tier == 'T2':
        rows.append(manual_row(tier, 'Qwen4 small preset live checks', 'SKILL 2.5 and 6 incl. 2 users at 32K'))
    for r in rows:
        need = []
        if r['kind'] in ('ident','vision','mu'):
            if r['model'] == '24ink': need.append(DSPARK)
            if 'qwen4' in r['model']: need.append(PLE)
        if r['kind'] in ('ident','rent'): need.append(WIKI)
        if r['kind'] == 'ident' and r['host'] == 'home': r.setdefault('home_need', []).append(HOME_WIKI)
        if r['kind'] in ('mu','rent'):
            need.extend(f'{Q88DIR}/{f}' for f in ('q88profile.py','mixprofile.py','q88/manifest.json'))
        if r['kind'] in ('rent','ident') and r['model'] in ('8dense','10dense','12dense'):
            need += sidecars(r)
        r['missing'].extend(p for p in need if not os.path.isfile(p))
    seen = set(); out = []
    for r in rows:
        if r['id'] not in seen: seen.add(r['id']); out.append(r)
    resolve_home_needs(out)
    return out
touch_flags = set()

def sidecars(r):
    if r['model']=='10dense': return ['/mnt/data/hfpub/m/lsa-qwen38-27b-d2048.gguf']
    names = ['lsa-qwen38-27b-d2048.gguf']
    if r['model'] == '8dense': names.append('mtp-dm.gguf')
    return [os.path.join(os.path.dirname(r['m_path']), n) for n in names]

# ---------------------------------------------------------------- job scripts
# Linux child subreaper. Only our own unreaped children can be signalled.
# This includes orphaned servers even when a harness calls setsid().
def supervise(seconds, command):
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):
        raise SystemExit('cannot supervise server processes')
    child = subprocess.Popen(['bash','-e','-o','pipefail','-c',command])
    try:
        try: rc = child.wait(timeout=seconds)
        except subprocess.TimeoutExpired: rc = 124
    finally:
        deadline = time.monotonic() + 8
        while True:
            ids = Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()
            if not ids: break
            for pid in map(int, ids):
                try:
                    if not os.waitpid(pid, os.WNOHANG)[0]:
                        os.kill(pid, signal.SIGTERM if time.monotonic() < deadline else signal.SIGKILL)
                except (ChildProcessError, ProcessLookupError): pass
            if time.monotonic() > deadline + 10: raise SystemExit('row children failed to exit')
            time.sleep(.1)
    return rc if rc >= 0 else 128-rc

JOB_HEAD = r'''#!/bin/bash
# {job} {tier} {sha7}
set -euo pipefail
[[ ${{PARENT_HOLDS_GPU_LOCK:-0}} = 1 || ${{GPU1_LOCK_HELD:-0}} = 1 ]] || exit 9
for v in $(compgen -e); do
  case "$v" in GGML_*|LLAMA_*|TURBO_*|IK2_*|AI4_*|KLD_*|Q88_*|ONLY|NPRED|AENV_*|EXTRA|MODEL|MIXPROFILE_DIR|LD_PRELOAD|BASH_ENV) unset "$v";; esac
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID
G=${{CUDA_VISIBLE_DEVICES:?}}; G0=${{G%%,*}}
D={root}; H=$D/harness; CANDBIN={cand}; BASEBIN={base}; export G G0 D H CANDBIN BASEBIN
if [[ {cards} = 2 ]]; then
  [[ "$G" = 0,1 && -e {locks}/RESERVE2C_ON ]] || exit 9
  exec 8>{locks}/gpu1.lock
  flock -w 120 8 || exit 9
else
  [[ "$G" = 0 || "$G" = 1 ]] || exit 9
fi
pin() {{
  (cd "$1" && grep -Eq "(^| )commit=$2( |$)" .rbuild2 && sha256sum --quiet -c "$D/$3.runtime.sha256") || exit 7
  echo "PIN $3 commit=$2 $(head -1 "$D/$3.runtime.sha256")"
}}
echo "JOB {job} start $(date -u +%FT%TZ) host $(hostname) GPU $G"
failed=0
run_row() {{
  local id=$1 to=$2 cmd=$3 O=$D/out/$1 vp rc=0 start
  if [[ -e "$O/result.json" ]]; then echo "ROW $id skipped"; return; fi
  pin "$CANDBIN" {sha9} cand
  pin "$BASEBIN" {b9} base
  if [[ -e "$O" ]]; then mv -T "$O" "$O.partial.$BASHPID.$RANDOM"; fi
  mkdir -p "$O"
  nvidia-smi -i "$G" --query-gpu=name,power.limit --format=csv,noheader > "$O/card.txt"
  bash "$H/unlock-state.sh" "$G" > "$O/unlock.txt" 2>/dev/null || echo "unlock=unknown" > "$O/unlock.txt"  # UNLOCK-GATE-LABEL
  start=$(date "+%F %T")
  ( while :; do nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits || true; sleep .5; done ) > "$O/vram.txt" 2>/dev/null &
  vp=$!
  echo "ROW $id start $(date -u +%T) timeout $to"
  (cd "$O" && O="$O" /usr/bin/python3 -IB "$H/ci_driver.py" supervise "$to" "$cmd") > "$O/run.log" 2>&1 || rc=$?
  rm -rf "$O/teacher"  # nanokld teacher (24 GiB): its in-row trap does not run when supervise SIGKILLs on timeout
  kill "$vp" 2>/dev/null || true
  wait "$vp" 2>/dev/null || true
  echo "$rc" > "$O/rc"
  echo "XIDS $(journalctl -k --since "$start" --no-pager 2>/dev/null | grep -ci xid || true)" >> "$O/run.log"
  /usr/bin/python3 -IB "$H/ci_driver.py" parse "$D/rows/$id.json" "$O" || failed=1
  [[ -s "$O/result.json" ]] || exit 8
  echo "ROW $id rc=$rc $(head -c 300 "$O/result.json")"
  if ((rc)); then exit "$rc"; fi
}}
'''

def row_cmd(r, root, gpu_port_base=18991):
    k = r['kind']
    if k == 'ident':
        pl = ' '.join(f'--plen {p}' for p in r['plens'])
        return (f'INK_GPU=$G /usr/bin/python3 -I $H/ident.py --model {shlex.quote(r["m_path"])} --out $O {pl} --n 256 --ctx {r["ctx"]} '
                f'--port $(({gpu_port_base}+10*G0)) --arm "base|$BASEBIN|{r["cape"]}" --arm "int|$CANDBIN|{r["cape"]}" --extra={shlex.quote(r["extra"])}')
    if k == 'vision':
        d = M24[r['model']]; a = ['-c', '32768', '-np', '1'] + (d['extra'] + ' ' + d['kv']).split()
        cases = json.dumps([dict(name=r['model'], model=d['model'], mmproj=d['mmproj'], args=a, env={})])
        harness = 'vision_smoke.py' if r['smoke'] else 'vision_ci.py'
        return ' && '.join(f'BIN="{bv}" OUT="$O/{name}" GPU_IDX="$G0" IMG_DIR="$D/images" CASES_JSON={shlex.quote(cases)} /usr/bin/python3 -u -IB "$H/{harness}"'
                           for name,bv in [('base','$BASEBIN'), ('cand','$CANDBIN')])
    if k == 'mu':
        env = dict(ARMS=r['arms'], USERS=' '.join(map(str, r['users'])), DEPTHS=' '.join(map(str, r['depths'])), SEEDS=str(r['nseeds']), BLK='1',
                   CAPS='32000:45056,100000:131072', STOCK=r['stock'], VRAM_CAP=str(r.get('vcap',VCAP)), THREADS='8', NPRED='5120')
        return ' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items()) + ' Q88DIR="$H" MIXPROFILE_DIR="$H" /usr/bin/python3 -u -IB $H/q4mux3.py $O'
    if k == 'kld':
        return ' && '.join(f'BIN="{bv}" bash "$H/kvpreset-rel.sh" {r["preset"]} "$O/{arm}" > "$O/{arm}.txt" 2>&1'
                          for arm,bv in [('base','$BASEBIN'), ('cand','$CANDBIN')])
    if k == 'speed':
        tag = f'ci-{os.path.basename(root)}-{r["id"]}'
        return (f'export TAG={tag}; raw=/home/jake-k/q88base/out/$TAG; test ! -e "$raw"; '
                f'sha256sum -c "$D/q88.sha256"; env {r["pvar"]} ABIN_A="$BASEBIN" ABIN_B="$CANDBIN" DPLEN={r["depth"]} '
                f'CTX=262144 VISITS="A B B A A B" SPV=2 SEED0=1 PROFILE=q88v2 bash {HOME_Q88ABBA} && cp -a "$raw" "$O/visits"')
    if k == 'nanospeed':
        return (f'sha256sum --quiet -c "$D/nano.sha256"; NANO_MODEL={shlex.quote(NANO["home"]["model"])} NANO_CLIENT={NANO_CLIENT} '
                f'NANO_ARGS={shlex.quote(NANO_ARGS)} bash "$H/nano_abba.sh"')
    if k == 'nanokld':
        # Both arms score the same S4a file against ONE teacher (written by the prev-release binary). COMP_DIR points nowhere so
        # the competitor arms are skipped; KEEP_TEACHER=1 so the cand pass can reuse it; the trap removes it (24 GiB).
        env = (f'SUITE_DIR={NANO_E21} NATIVE={NANO_TEACHER} S4A={shlex.quote(NANO["home"]["model"])} COMP_DIR="$O/no-competitors" '
               'TEACHER_DIR="$O/teacher" KEEP_TEACHER=1 SCORE_BATCH=5 THREADS=8 EXTRA_ARMS=')
        return ("trap 'rm -rf \"$O/teacher\"' EXIT; trap 'rm -rf \"$O/teacher\"; exit 143' TERM; "
                'sha256sum --quiet -c "$D/nano.sha256"; ' +
                ' && '.join(f'env {env} BIN="{bv}" OUT_DIR="$O/{arm}" bash {NANO_E21}/run_nano_e21_kld.sh > "$O/{arm}.txt" 2>&1'
                            for arm, bv in [('base', '$BASEBIN'), ('cand', '$CANDBIN')]))
    raise ValueError(k)

def harness_files(full,kinds):
    files = {}
    for name,path in HARNESS.items():
        if name=='kvpreset-rel.sh' and 'kld' not in kinds: continue
        if name=='vision_ci.py' and 'vision' not in kinds: continue
        src = Path(path).read_text()
        if name == 'ident.py':
            src = src.replace("'/mnt/data/inkflags/h'", 'os.path.dirname(__file__)')
            src = src.replace('for arm in a.arm:', 'import socket\nfor arm in a.arm:\n    with socket.socket() as sock:\n        if sock.connect_ex(("127.0.0.1", a.port)) == 0: raise RuntimeError("identity port busy")')
            src = src.replace('prompt_tokens=len(ids),', "prompt_tokens=len(ids), prompt_ids=ids,")
        if name in ('inkbench.py','q4mux3.py'):
            src = src.replace('os.killpg(p.pid, ', 'p.send_signal(')
            if 'killpg' in src: raise SystemExit('unrecognized server cleanup')
        if name == 'q4mux3.py':
            # Upstream discards warm-round errors.
            src = src.replace('if not warmed: rnd(U, min(DEPTHS), seed + 50, npred_warm=256); erase(U); warmed = True',
                              '''if not warmed:
                    warm, _ = rnd(U, min(DEPTHS), seed + 50, npred_warm=256)
                    if len(warm) != U or any(x.get('error') or garbage(x['text']) for x in warm.values()):
                        raise RuntimeError('warm round failed')
                    erase(U); warmed = True''')
            if 'warm round failed' not in src: raise SystemExit('q4mux3 warmup changed')
        if name == 'kvpreset-rel.sh':
            src = kld_script(src,full)
        if name == 'vision_ci.py':
            # The smoke variant keeps the same two text controls and monitor.
            smoke = src.replace('enumerate(IMAGES)', 'enumerate(IMAGES[:1])')
            smoke = smoke[:smoke.index('        # Multi-image +')] + smoke[smoke.index('        # Text speed WITH'):]
            smoke = smoke[:smoke.index('    print(\n        f"VISION')] + smoke[smoke.index('(OUT / "vision_summary.json")'):]
            compile(smoke,'vision_smoke.py','exec')
            files['vision_smoke.py'] = smoke
        if name.endswith('.py'): compile(src,name,'exec')
        files[name] = src
    files['ci_driver.py'] = Path(__file__).read_text()
    files['unlock-state.sh'] = Path(HERE, 'unlock-state.sh').read_text()  # UNLOCK-GATE-LABEL: every row records unlock=on/off
    if 'nanospeed' in kinds: files['nano_abba.sh'] = Path(HERE, 'nano_abba.sh').read_text()
    if not kinds.intersection({'mu','rent'}): return files
    for name in ('mixprofile.py','q88profile.py','manifest.json','q88/manifest.json'):
        files[name] = Path(Q88DIR, name).read_text()
    for entry in json.loads(files['q88/manifest.json'])['prompts'].values():
        for c in entry['cuts'].values():
            n = c.get('messages_file')
            if n and re.fullmatch(r'[\w.-]+\.json', n):
                data = Path(Q88DIR,'q88/ink',n).read_bytes()
                require(hashlib.sha256(data).hexdigest()==c['messages_sha256'],'q88 fixture mismatch '+n)
                files['q88/ink/'+n] = data.decode()
    return files

# Adapt only the job's pinned copy. Measure both runtime-vs-f16 deltas,
# then compare the same cache across binaries at each width.
def kld_script(src,full):
    if src.count('for dep in 16k 98k; do') != 1: raise SystemExit('kvpreset harness changed')
    src = src.split('for dep in 16k 98k; do')[0]
    src = src.replace('timeout -k 20 1200 env ', 'timeout --foreground -k 20 1200 env ')
    src = src.replace('base=$OUT/base-$dep.bin;', 'base=$OUT/base-$dep.bin; [ -z "$ref" ] || base=$ref;')
    # The December harness predates the 8dense ring, staging and elastic KV
    # changes. Use the literal env table from the pinned version, not HEAD.
    preset = re.sub(r'//[^\n]*','',git('show',full+':common/preset.cpp'))
    overrides = ['case "$P" in']
    for name,patterns in [('large','24dense'),('small','10dense|12dense'),('tiny','8dense'),
                          ('ink8','8ink|10ink|12ink'),('ink24','24ink')]:
        block = re.search(r'common_card_preset\s+'+name+r'\s*\{(.*?)\n\s*\};',preset,re.S)
        require(block,'recheck KLD preset env for '+name)
        pairs = dict(re.findall(r'\{\s*"([A-Z][A-Z_0-9]+)"\s*,\s*"([^"]+)"\s*\}',block[1]))
        require('LLAMA_DEEPCTX_LADDER' in pairs,'missing preset env '+name)
        args = ' '.join(k+'='+v.replace('@model/','/mnt/data/hfpub/m/') for k,v in pairs.items())
        require(re.fullmatch(r'[A-Za-z_0-9./ =-]+',args),'unsupported preset values')
        overrides.append(f'  {patterns}) AE={shlex.quote(args)};;')
    overrides += ['esac','if [ "$P" = 12dense ]; then AE="$AE GGML_CUDA_GRAPH_MAX_ROWS=16"; fi',
                  'if [ "$P" = 12ink ]; then AE="$AE LLAMA_INK_B1=1"; fi','echo "KLD preset env $P $AE"']
    src += '\n'.join(overrides)+'\n'
    src = src.replace('CAP=8192; B="-b 4096 -ub 512"', 'CAP=8192; B="-b 4096 -ub 384"')
    src = src.replace('24dense) M=/mnt/data/hotfix0701/m24/P76.gguf; B="-b 2048', '24dense) M=/mnt/data/hotfix0701/m24/P76.gguf; B="-b 4096')
    return src + r'''
ref=""
for dep in 16k 98k; do
  c=17920; w=1; if [ "$dep" = 98k ]; then c=99840; w=8; fi
  run BASE-$dep write $dep $w $BASEE $BIN/llama-kld-depth --verbosity 4 -m $M -c $c $BASEA
  run P-$dep read $dep $w $AE $CAPENV $BIN/llama-kld-depth --verbosity 4 -m $M -c $c $A
  if [ "$BIN" = "$BASEBIN" ]; then
    ref=$OUT/preset-$dep.bin
    run REF-$dep write $dep $w $AE $CAPENV $BIN/llama-kld-depth --verbosity 4 -m $M -c $c $A
  else
    ref=$OUT/../base/base-$dep.bin
    run F16-$dep read $dep $w $BASEE $BIN/llama-kld-depth --verbosity 4 -m $M -c $c $BASEA
    ref=$OUT/../base/preset-$dep.bin
    run SJ-$dep read $dep $w $AE $CAPENV $BIN/llama-kld-depth --verbosity 4 -m $M -c $c $A
  fi
  ref=""
done
run S-98k read 98k 0 $AE $CAPENV KLD_SJKVARN_IDLE_EVERY=98304 $BIN/llama-kld-depth --verbosity 4 -m $M -c 99840 $A
echo JOB_DONE
'''

# ---------------------------------------------------------------- queue state (idempotency)
def job_state(st, name, host=None):
    j = st['jobs'].get(name, {})
    host = j.get('host', host)
    n = j.get('qname', name + '_')
    if safe(n) != n: return 'unknown'
    if host == 'taichi':
        # Queue operators can move a job to the other spool. A live file
        # takes precedence over old completion records for the same name.
        for d, state in [(CARDQ+'/spool','queued'),(GPU1+'/spool','queued'),(CARDQ+'/running','running'),
                         (CARDQ+'/held','held'),(CARDQ+'/sentback','sentback')]:
            if glob.glob(f'{d}/[0-9]*-{n}.json'): return state
        if os.path.exists(f'{CARDQ}/done/{n}.json') or os.path.exists(f'{GPU1}/done.{n}.json'): return 'done'
        if glob.glob(f'{GPU1}/spool/[0-9]*-{n}.json.withdrawn-moved-gpu1'): return 'running'
        return 'gone' if j else 'new'
    if host == 'home':
        q = HOME_CARDQ
        query = f'''cd {q} && test -r spool && test -r running && test -r done || exit 2
for d in spool running held sentback; do
  for f in "$d"/[0-9]*-{n}.json; do
    if test -f "$f"; then echo "$d"; exit 0; fi
  done
done
if test -f done/{n}.json; then echo done; else echo gone; fi'''
        x = sh(['timeout','25','ssh','-o','BatchMode=yes',HOME_SSH,query])
        s = x.stdout.strip()
        if x.returncode or s not in ('spool','running','done','held','sentback','gone'): return 'unknown'
        if not j and s == 'gone': return 'new'
        return 'queued' if s == 'spool' else s
    if host == 'rent':
        if not j: return 'new'
        x = sh(['systemctl','--user','is-active',j['unit']])
        if x.stdout.strip() in ('active','activating','deactivating'): return 'running'
        return 'done' if os.path.isfile(j['closed']) else 'unknown'
    return 'unknown'

def resolve(commit):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_./~^-]*',commit):
        raise SystemExit('expected a plain tag, branch or commit')
    full = git('rev-parse','--verify','--end-of-options',commit+'^{commit}')
    if not re.fullmatch('[0-9a-f]{40}', full): raise SystemExit('invalid object id')
    return full, full[:7], full[:9]

def stamped(d, sha9):
    return re.findall(r'(?:^|\s)commit=(\S+)',logtxt(f'{d}/.rbuild2')) == [sha9]

def find_bins(sha9, roots=('/mnt/data/surge/build-*/bin','/mnt/data/surge/wq/bins/*')):
    hits = []
    for pat in dict.fromkeys((*roots, WORK_ROOT + '/build-*/bin')):
        for d in glob.glob(pat):
            if re.fullmatch(r'[/\w.-]+',d) and stamped(d,sha9) and os.access(d+'/llama-server',os.X_OK):
                hits.append((os.path.getmtime(d+'/.rbuild2'),d))
    return sorted(hits)[-1][1] if hits else None

def freeze(path, content):
    p = Path(path)
    if p.exists():
        if p.read_text() != content: raise SystemExit(f'pinned file changed: {p}')
        return
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(content)
    tmp.replace(p)

def checksums(d, runtime=False):
    sums = []
    for p in sorted(Path(d).iterdir()):
        if runtime and not (p.name == 'llama-server' or re.fullmatch(r'lib[\w.+-]+\.so[.\d]*',p.name)): continue
        if p.is_dir(): continue
        if runtime and p.resolve().parent != Path(d).resolve(): raise ValueError(f'external library: {p}')
        if not re.fullmatch(r'[\w.+-]+',p.name): raise ValueError(f'unexpected binary name: {p}')
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1048576), b''): h.update(block)
        sums.append(f'{h.hexdigest()}  {p.name}\n')
    if not sums: raise ValueError(f'empty bin directory {d}')
    return ''.join(sums)

def build_target_list(tools, rows):
    # Named targets only: the all target includes tests/test-mtmd-model.cpp, broken since v0.9 (undefined projector enums).
    return sorted(set(tools) | {'llama-mtmd-cli'} | {t for r in rows if r['kind']=='units' for t in r['tests']})

def ensure_build(d, full, wt, skip, root, arm, tools, targets=()):
    sha = full[:9]
    build = os.path.dirname(d)
    marker = Path(root, arm+'.building')
    if not stamped(d,sha) or marker.exists():
        if skip: raise ValueError(f'--skip-build: missing or failed {arm} build')
        if not os.path.exists(wt): git('worktree','add','--detach',wt,full)
        if (git('-C',wt,'rev-parse','HEAD') != full or
                git('-C',wt,'status','--porcelain','--ignored','--untracked-files=all')):
            raise ValueError(f'dirty/wrong worktree {wt}')
        env = {k:v for k,v in os.environ.items() if not k.startswith(('RB2_', 'GIT_'))}
        key = f'ci-{arm}-{full}'
        if arm == 'cand' and os.environ.get('CI_CAND_RB2_KEY'):
            key = os.environ['CI_CAND_RB2_KEY']  # COORD-assigned shared incremental tree (same base); commit stamp still checked
        bhost = os.environ.get('CI_RB2_HOST','taichi')
        if bhost not in ('taichi','bb3'): raise ValueError('CI_RB2_HOST must be taichi or bb3 (COORD build box)')
        hostmap = Path(LOCKS,'rbuild2','hostmap-'+key)
        if hostmap.exists() and hostmap.read_text().strip() != bhost: raise ValueError('build host override differs from CI_RB2_HOST')
        env.update(RB2_HOST=bhost,RB2_KEY=key,RB2_RELEASE='1',BUILDPRIO='15',CUDA_VISIBLE_DEVICES='')
        if bhost == 'taichi': env['RB2_JOBS'] = '6'
        marker.write_text(full)
        with open(f'{root}/build-{arm}.log','w') as log:
            x = subprocess.run(['bash',RB2,wt,build,'--target',*(targets or tools)],env=env,stdout=log,stderr=subprocess.STDOUT)
        if x.returncode or not stamped(d,sha): raise ValueError(f'{arm} build rc={x.returncode} or wrong commit')
        marker.unlink()
    for tool in tools:
        x = sh(['timeout','--foreground','60',d+'/'+tool,'--version'],
               env=dict(os.environ,CUDA_VISIBLE_DEVICES='', LD_LIBRARY_PATH=d))
        versions = re.findall(r'\bcommit ([a-f0-9]{7,40})\b', x.stdout+x.stderr)
        if x.returncode or not versions or not all(full.startswith(v) for v in versions):
            raise ValueError(f'{arm} {tool} version rc={x.returncode} commit={versions}, expected {sha}')
    freeze(f'{root}/{arm}.runtime.sha256', checksums(d,True))
    freeze(f'{root}/{arm}.sha256', checksums(d))

def state_for(root, full):
    path = root+'/state.json'
    if not os.path.exists(path):
        if os.path.isdir(root) and set(os.listdir(root)) - {'.lock'}: raise SystemExit('state.json missing, refusing to recreate')
        return None
    st = rjson(path)
    if (not isinstance(st,dict) or st.get('sha') != full or st.get('sha7') != full[:7]
            or not all(isinstance(st.get(k),dict) for k in ('jobs','rows','windows','build'))):
        raise SystemExit('state corrupt or commit prefix collision')
    return st

def save_state(st,root):
    wjson(root+'/state.json',st)
    write_handoff(st,root)

def offer_ids(a):
    offers = {}
    if a.allow_rent or a.offer:
        if not (a.allow_rent and a.offer and a.tier == 'T2'):
            raise SystemExit('rentals require T2 --allow-rent --offer GB=COORD_ID')
        for item in a.offer.split(','):
            m = re.fullmatch(r'(8|10|12)=([1-9][0-9]{0,18})',item)
            if not m or m[1] in offers or m[2] in offers.values(): raise SystemExit('invalid or duplicate COORD offer')
            offers[m[1]] = m[2]
    return offers

def windows_plan(st, root, a, rid, P):
    full, short = st['sha'],st['sha7']
    ref = assert_ci_ref(f'refs/heads/ci/rc-{short}')
    remote = None
    for line in git('remote','-v').splitlines():
        fields = line.split()
        if len(fields)!=3 or fields[-1]!='(push)': continue
        name,url,_ = fields
        if (re.fullmatch(r'[A-Za-z0-9_][\w.-]*',name) and
            re.fullmatch(r'(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)JakeATX/llamAmpere(?:\.git)?',url,re.I)
            and git('remote','get-url','--push','--all',name) == url):
            remote = name
            break
    zipname = f'llamampere-ci-{short}-windows-x86_64-cuda12-server'
    dispatch = ['gh','workflow','run','build-cuda-windows.yml','-R',GH_REPO,'--ref','ci/rc-cache','-f',f'sha={full}','-f',f'name={zipname}']
    push = ['-c',f'remote.{remote}.mirror=false','push','--no-follow-tags','--recurse-submodules=no','--',remote or 'NO_REMOTE',f'{full}:{ref}']
    P(f'\n## {rid}'+(' SKIP' if a.no_windows or a.preflight_only else '')+'\n'+shlex.join(['git','-C',REPO,*push])+'\n'+shlex.join(dispatch))
    if not remote: P('Windows dispatch blocked: no unique GitHub push URL')
    if a.dry_run or a.preflight_only: return
    w = st['windows']
    if w.get('dispatched_at') or os.path.isfile(f'{root}/out/{rid}/result.json'): return
    if a.no_windows:
        w['lookup_only']=True
        save_state(st,root)
        return
    if not remote: raise SystemExit('missing Windows remote')
    cur = git('ls-remote','--refs',url,ref).split()
    if cur and cur != [full,ref]: raise SystemExit(f'ref conflict: {ref}')
    if not cur: git(*push)
    # Persist before dispatch. A lost response is reconciled by collect.
    w.update(ref=ref,dispatched_at=time.time(),zip=zipname)
    save_state(st,root)
    x = sh(dispatch,check=True,timeout=120)
    match = re.search(r'/actions/runs/(\d+)',x.stdout)
    if match: w['id'] = int(match[1])
    save_state(st,root)

def candidate_version(full):
    version = os.environ.get('NEW_VERSION')
    if version and not re.fullmatch(r'\d+\.\d+\.\d+(?:\.\d+)?',version):
        raise SystemExit('invalid NEW_VERSION')
    if version: return version
    names = git('for-each-ref','--points-at',full,'--format=%(refname:short)','refs/heads','refs/tags')
    matches = re.findall(r'(?:^|/)v(\d{3,4}|\d+\.\d+\.\d+(?:\.\d+)?)(?:-cand|-rc)?$',names,re.M)
    versions = {v if '.' in v else '.'.join(v) for v in matches}
    return versions.pop() if len(versions)==1 else ''

def main_run(a):
    dry = a.dry_run; tier = a.tier
    if a.speed: touch_flags.add('speed')
    full,sha7,sha9 = resolve(a.commit)
    offers = offer_ids(a)
    base = a.base or next((t for t in git('tag','--list','v[0-9]*','--sort=-creatordate').splitlines()
                           if re.fullmatch(r'v\d+\.\d+\.\d+(\.\d+)?',t) and resolve(t)[0]!=full), None)
    if not base: raise SystemExit('no release tag found; pass --base')
    bfull,_,b9 = resolve(base)
    if bfull == full: raise SystemExit('candidate and previous release are identical')
    files = git('diff','--no-ext-diff','--no-textconv','--name-only',f'{bfull}...{full}').splitlines()
    preset_changed = bool(git('diff','--no-ext-diff','--no-textconv','--name-only',bfull,full,'--','common/preset.cpp'))
    touch, why = (a.touch.split(','), '--touch') if a.touch else guess_touch(files)
    if not touch or set(touch)-{*M24, 'nano'}: raise SystemExit(f'--touch must name models from {[*M24, "nano"]}')
    root = f'{STATE_ROOT}/{sha7}'; wt = f'{WORK_ROOT}/wt-ci-{sha7}'; B = f'{WORK_ROOT}/build-ci-{sha7}'
    cand = f'{B}/bin'
    hroot = f'{HOME_ROOT}/{sha7}'; hcand = f'{hroot}/cand'; hbase = f'{hroot}/base'
    out = []; P = out.append
    P(f'# llamampere-ci {tier} on {full} ({"DRY RUN: print only" if dry else "LIVE"}) {now()}')
    rows = plan_rows(tier,touch,files,preset_changed,a.allow_rent,offers)
    st = state_for(root,full) or dict(sha=full,sha7=sha7,base=base,base_sha=bfull,jobs={},rows={},windows={},build={},runs=[])
    if st['base_sha'] != bfull: raise SystemExit('state pinned to a different base; specify --base '+st['base_sha'])
    version = os.getenv('NEW_VERSION') or st.get('version') or candidate_version(full)
    if version and (not re.fullmatch(r'\d+\.\d+\.\d+(?:\.\d+)?',version) or st.get('version',version)!=version):
        raise SystemExit('invalid or changed NEW_VERSION')
    if not version:
        P('BLOCKED: set NEW_VERSION=x.y.z[.w] for launch_check')
        if not dry: raise SystemExit(out[-1])
    st['version']=version
    if a.launch_partial and (tier not in ('T0','T1') or a.release_gate):
        raise SystemExit('--launch-partial is for T0/T1 non-gate runs only')
    if a.audits_passed and (a.audits_passed != full or tier not in ('T2','T2-point')):
        raise SystemExit('--audits-passed needs the full release candidate SHA for T2 or T2-point')
    if a.preflight_only:
        rows = [r for r in rows if r['kind'] in ('launch','units','build')]
        for r in rows:
            if r['kind']=='launch':
                r['id'] += '-offline'
                r['check'] += ' offline only'
    # Always build + pin the KLD tools: a later T1/T2 on the same commit must never need to change a pinned bin dir (Neon P0).
    tools = ['llama-server','llama-kld-depth','llama-perplexity']
    base_bins = st.get('base_bins') or find_bins(b9)
    if not base_bins or not all(os.path.isfile(base_bins+"/"+t) for t in tools):
        base_bins = root+'/build-base/bin'
    if not re.fullmatch(r'/[\w/.-]+',base_bins): raise SystemExit('invalid base path')
    P(f'base (prev release) = {base} {bfull}; Taichi base bins = {base_bins}')
    P(f'diff {base}..{sha9}: {len(files)} files; common/preset.cpp changed: {preset_changed}; touched models = {touch} ({why})')
    def result_path(r): return f'{root}/out/{r["id"]}/result.json'
    def done(r): return os.path.isfile(result_path(r))
    def passed(r):
        data = rjson(result_path(r))
        return isinstance(data,dict) and data.get('result')=='PASS'
    def record(r,ok,detail,link=''):
        wjson(result_path(r),dict(result='PASS' if ok else 'FAIL',numbers=detail,link=link))
        save_state(st,root)
    if not dry:
        for d in ('rows','out','logs','jobs','harness','images'): os.makedirs(root+'/'+d,exist_ok=True)
        for r in rows:
            rid = r['id']
            if rid in st['rows']:
                old = st['rows'][rid]
                if done(r) or any(rid in j['rows'] for j in st['jobs'].values()):
                    if old.get('offer') != r.get('offer'): raise SystemExit('offer already pinned')
                    r.update(old)
                    continue
            st['rows'][rid] = r
            wjson(f'{root}/rows/{rid}.json',r)
        st['runs'].append(dict(at=now(),tier=tier,touch=touch,argv=sys.argv[1:]))
        st['base_bins'] = base_bins
        save_state(st,root)
        if a.audits_passed:
            for r in rows:
                if r['check'].startswith('audit ') and not done(r): record(r,True,'operator attested both audits for '+full)
    for r in rows:
        if r['kind']=='manual': P(f'MANUAL {r["id"]}: {r["note"]}')
    rb = next(r for r in rows if r['kind']=='build')
    lc = next(r for r in rows if r['kind']=='launch')
    P(f'\n## {rb["id"]}\ngit -C {REPO} worktree add --detach {wt} {full}\n'
      f'RB2_HOST={os.environ.get("CI_RB2_HOST","taichi")} RB2_RELEASE=1 BUILDPRIO=15 RB2_KEY={os.environ.get("CI_CAND_RB2_KEY") or "ci-cand-"+full} bash {RB2} {wt} {B} --target <llama-server llama-mtmd-cli + unit tests>')
    if base_bins == root+'/build-base/bin':
        P(f'git -C {REPO} worktree add --detach {root}/wt-base {bfull}\n'
          f'RB2_HOST=taichi RB2_RELEASE=1 RB2_JOBS=6 BUILDPRIO=15 RB2_KEY=ci-base-{bfull} bash {RB2} {root}/wt-base {root}/build-base')
    P(f'preflight both builds: CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=<bin> <bin>/<tool> --version for {tools}; sha256sum -> {root}/{{cand,base}}.sha256')
    if not dry:
        if done(rb) and not passed(rb): raise SystemExit('recorded build FAIL: resolve before retry')
        build_targets = build_target_list(tools, rows)
        if not os.path.exists(wt): git('worktree','add','--detach',wt,full)
        if git('-C',wt,'rev-parse','HEAD')!=full or git('-C',wt,'status','--porcelain','--ignored','--untracked-files=all'):
            raise SystemExit(f'wrong or dirty worktree: {wt}')
        if not done(rb):
            st['phase']='BUILDING'; save_state(st,root)
        try:
            # Never rebuild a pinned tree under queued jobs.
            ensure_build(cand,full,wt,a.skip_build or os.path.exists(root+'/cand.sha256'),root,'cand',tools,build_targets)
            local_base = base_bins == root+'/build-base/bin'
            ensure_build(base_bins,bfull,root+'/wt-base',a.skip_build or not local_base,root,
                         'base-full' if local_base else 'base',tools)
        except (OSError,ValueError,subprocess.SubprocessError,SystemExit) as e:
            st['phase']='BLOCKED-BUILD'
            st['build']['ok']=False
            if not done(rb): record(rb,False,str(e),root+'/build-cand.log')
            save_state(st,root)
            raise SystemExit(f'build preflight blocked: {e}')
        st['phase']='TESTING'
        st['build']=dict(dir=cand,ok=True,preflight=tools,sha256_file=root+'/cand.sha256',at=now())
        if not done(rb): record(rb,True,'commit and sha256 verified for both builds',root+'/cand.sha256')
        save_state(st,root)
    blocked = []
    for r in [x for x in rows if x['kind']=='units']:
        P('\n## '+r['id'])
        results = []
        for t in r['tests']:
            cmd = ['nice','-n','10','taskset','-c','1-4','timeout','--foreground','600',cand+'/'+t]
            P('CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH='+cand+' '+shlex.join(cmd))
            if dry or done(r): continue
            dest = os.path.dirname(result_path(r)); os.makedirs(dest,exist_ok=True)
            if not os.path.isfile(cmd[-1]):
                results.append(t+'=MISSING')
                continue
            with open(dest+'/'+t+'.log','w') as log:
                x = subprocess.run(cmd,cwd=dest,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',LD_LIBRARY_PATH=cand),
                                   stdout=log,stderr=subprocess.STDOUT)
            results.append(f'{t}=rc{x.returncode}')
        if not dry:
            if not done(r): record(r,all(v.endswith('=rc0') for v in results),' '.join(results),dest+'/')
            if not passed(r): blocked.append(r['id'])
    if not a.preflight_only:
        rw = next(r for r in rows if r['kind']=='windows')
        if not blocked: windows_plan(st,root,a,rw['id'],P)
        if done(rw) and (rjson(result_path(rw)) or {}).get('result') not in ('PASS','NOT-RUN'): blocked.append(rw['id'])
    logfile = os.path.dirname(result_path(lc))+'/launch_check.txt'
    cmd = ['bash',LAUNCH_CHECK,full,bfull]
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',NEW_VERSION=version,BUILD_DIR=B,PKG_DIR=cand,REPO=wt,QUICK='0',OFFLINE=str(int(a.preflight_only)))
    P(f'\n## {lc["id"]}\ncd {wt} && CUDA_VISIBLE_DEVICES= NEW_VERSION={version} QUICK=0 OFFLINE={env["OFFLINE"]} REPO={wt} BUILD_DIR={B} PKG_DIR={cand} {shlex.join(cmd)} > {logfile}')
    if not dry:
        if not done(lc):
            os.makedirs(os.path.dirname(logfile),exist_ok=True)
            with open(logfile,'w') as log:
                try: rc = subprocess.run(cmd,cwd=wt,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
                except subprocess.TimeoutExpired: rc = 124
            txt = logtxt(logfile)
            warns = re.findall(r'^\[WARN\].*',txt,re.M)
            failures = re.findall(r'^\[FAIL\].*',txt,re.M)
            summary = re.findall(rf'^== SUMMARY: (\d+) FAIL, (\d+) WARN  \(NEW {sha9} vs PREV {b9}\)',txt,re.M)
            ok = (rc == 0 and not failures and summary == [('0',str(len(warns)))] and
                  not re.search(r'^Traceback|^fatal:|^error:',txt,re.M) and
                  (a.preflight_only or 'Windows CI lookup skipped' not in txt))
            st.setdefault('warnings',{})[lc['id']] = warns
            # A dispatch still pending is not a completed row. Recheck next invocation.
            if rc==1 and failures and all(re.match(r'\[FAIL\] (no Windows build found|Windows build for|no release notes found)',line) for line in failures):
                if a.launch_partial:
                    wjson(result_path(lc),dict(result='PARTIAL',numbers='pending evidence: '+' / '.join(failures),link=logfile))
                    save_state(st,root)
                    P('Launch check PARTIAL (--launch-partial): '+' / '.join(failures))
                else:
                    P('Launch blocked, repeat when evidence is available: '+' / '.join(failures))
            else:
                record(lc,ok,f'rc={rc} FAIL lines {len(failures)} WARN lines {len(warns)}',logfile)
        # --launch-partial (T0/T1 only): launch_check is a release item; its result is reported (FAIL stays FAIL) but does not gate GPU rows.
        if not passed(lc) and not a.launch_partial:
            blocked.append(lc['id'])
        for previous in st['rows'].values():
            if previous['kind'] in ('build','units','launch') and not (a.launch_partial and previous['kind']=='launch') and done(previous) and not passed(previous) and previous['id'] not in blocked:
                blocked.append(previous['id'])
        if not a.preflight_only:
            blocked.extend(r['id'] for r in rows if r['check'].startswith('audit ') and not passed(r))
        if blocked or a.preflight_only:
            st['phase']='BLOCKED-CHECKS' if blocked else None
            save_state(st,root)
            if blocked: P('BLOCKED before any GPU work: '+', '.join(blocked))
            report(a,out)
            return int(bool(blocked))
        st['phase']=None
        save_state(st,root)
    # ---------- GPU rows -> jobs
    gpu = [r for r in rows if r['host'] in ('taichi', 'home', 'rent')]
    jobs = {}
    for r in gpu:
        jn = safe(f'ci-{sha7}-{tier.lower()}-{r["group"]}')
        jobs.setdefault(jn, dict(host=r['host'], rows=[], cards=r['cards']))['rows'].append(r)
    if dry and any(r['kind']=='kld' for r in gpu):
        P('Pinned KLD script preview (only used with complete inputs):\n'+kld_script(Path(HARNESS['kvpreset-rel.sh']).read_text(),full))
    if not dry and gpu:
        for name,src in harness_files(full,{r['kind'] for r in gpu if not r['missing']}).items():
            freeze(f'{root}/harness/{name}',src)
        for im in IMAGES:
            dest = root+'/images/'+os.path.basename(im)
            if not os.path.lexists(dest): os.symlink(im,dest)
    pending = []
    issues = []
    first = [r for r in gpu if r['model'] in M24 and not r['missing']]
    for jn,j in jobs.items():
        host = j['host']; rr = j['rows']
        todo = [r for r in rr if not done(r)]
        runnable = [r for r in todo if not r['missing']]
        P(f'\n## job {jn} ({host}): '+', '.join(r['id'] for r in rr))
        for r in todo:
            if r['missing']: P('NOT-RUN '+r['id']+' missing: '+', '.join(r['missing']))
        if not runnable:
            P('nothing to submit')
            if not dry or not todo or not all(r['kind']=='kld' for r in todo): continue
            P('PREVIEW ONLY: missing inputs, no submission')
        # Never repurpose a queued script when another row in its group becomes available.
        if not dry and jn in st['jobs']:
            known = st['jobs'][jn]
            extra = [r for r in runnable if r['id'] not in known['rows']]
            if extra and job_state(st,jn)=='done':
                runnable = extra
                jn += '-'+hashlib.sha256(str([r['id'] for r in extra]).encode()).hexdigest()[:10]
        chosen = runnable or todo
        to = sum(r['timeout']+30 for r in chosen)+300
        ram = max(r['ram'] for r in chosen)
        prio,pw = check_prio(a.prio,to,tier,a.release_gate)
        if pw: P(pw)
        if not dry:
            state = job_state(st,jn,host)
            if state != 'new':
                P(f'SKIP {jn}: {state}')
                if state not in ('queued','running') or jn not in st['jobs']: issues.append(f'{jn}: {state}, collect/reconcile')
                continue
            if rr[0]['model'] in SMALL and (not first or not all(done(r) for r in first)
                                             or (host=='rent' and not all(passed(r) for r in first))):
                P(f'DEFER {jn}: finish 24 GB rows, collect and repeat tier')
                continue
        if host=='rent':
            sub = rent_plan(chosen[0],root,sha7,sha9,cand,base_bins,dry)
            P(sub)
            if not dry: pending.append((jn,host,sub,chosen,chosen[0]['timeout'],prio))
            continue
        jroot,jc,jb = (hroot,hcand,hbase) if host=='home' else (root,cand,base_bins)
        script = JOB_HEAD.format(sha7=sha7,tier=tier,job=jn,root=jroot,cand=jc,base=jb,sha9=sha9,
                                 b9=b9,cards=j['cards'],locks=LOCKS)
        if base_bins == root+'/build-base/bin': script = script.replace(f'{b9} base\n',f'{b9} base-full\n')
        for r in chosen:
            if r['kind']=='nanokld':
                for path,arm in ((jc,'cand'),(jb,'base-full' if base_bins==root+'/build-base/bin' else 'base')):
                    script += f'grep -E "  llama-kld-depth$" "$D/{arm}.sha256" | (cd {path} && sha256sum --quiet --strict -c -)\n'
            if r['kind']=='kld':
                for path,arm in ((jc,'cand'),(jb,'base-full' if base_bins==root+'/build-base/bin' else 'base')):
                    script += f'(cd {path} && sha256sum --quiet -c "$D/{arm}.sha256")\n'
            script += f'run_row {r["id"]} {r["timeout"]} {shlex.quote(row_cmd(r,jroot))}\n'
        script += 'echo JOB_DONE\nexit "$failed"\n'
        if host == 'taichi':
            cmd = f'env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=@GPU@ taskset -c @CPUS@ bash {root}/jobs/{jn}.sh > {root}/logs/{jn}.log 2>&1'
            spec = dict(name=jn + '_', prio=prio, timeout_s=to, cmd=cmd, cwd=root, min_ram_gib=float(ram), owner=OWNER, submitted=time.time(),
                        allow_idle=False, anycard=j['cards'] == 1, cards=j['cards'])  # explicit: res2c.is2c() would read 'gpu1.lock' in the job script as 2-card
            sub = (f'cd {root} && unset ANYSUBMIT_FORCE ANYSUBMIT_PREEMPT_CKPT ANYSUBMIT_CARDS && ' + ('ANYSUBMIT_CARDS=2 ' if j['cards'] == 2 else '') +
                   f'CARDQ_OWNER={OWNER} bash {ANYSUBMIT} {jn} {prio} {to} {shlex.quote(cmd)} {ram}')
            target = 'anysubmit picks GPU0 (cardq spool) or GPU1 (rentq gpu1 spool) by queue load + wear' + (' (2-card: cardq, both cards)' if j['cards'] == 2 else '')
        else:
            cmd = f'env CUDA_VISIBLE_DEVICES=0 bash {hroot}/jobs/{jn}.sh > {hroot}/logs/{jn}.log 2>&1'
            spec = dict(name=jn + '_', prio=prio, timeout_s=to, cmd=cmd, cwd=hroot, min_ram_gib=float(ram), owner=OWNER, submitted=time.time(), allow_idle=False)
            sub = f'ssh -o BatchMode=yes {HOME_SSH} ' + shlex.quote(f'cd {hroot} && CARDQ_ALLOW_IDLE=0 CARDQ_OWNER={OWNER} bash {HOME_CARDQ}/submit.sh {jn} {prio} {to} {shlex.quote(cmd)} {ram}')
            target = 'HOME cardq (RTX 3090 Ti 350 W)'
        if not runnable:
            P(f'blocked script {jn}:\n{script}')
            continue
        P(f'target: {target}\njob JSON:\n' + json.dumps(spec, indent=1) + f'\nsubmit: {sub}\njob script {jroot}/jobs/{jn}.sh:\n{script}')
        if dry: continue
        freeze(f'{root}/jobs/{jn}.sh',script)
        pending.append((jn,host,sub,chosen,to,prio))
    home_jobs = [jn for jn,j in jobs.items() if j['host']=='home' and any(not r['missing'] for r in j['rows'])]
    if dry and home_jobs:
        P(f'\n## HOME sync before submit ({", ".join(home_jobs)})\nrsync -a --ignore-existing <llama-server llama-kld-depth lib*.so* .rbuild2> '
          f'{cand}/ -> {HOME_SSH}:{hcand}/ and {base_bins}/ -> {HOME_SSH}:{hbase}/\nrsync -aR --ignore-existing harness/ *.sha256 jobs/<job>.sh rows/<row>.json '
          f'-> {HOME_SSH}:{hroot}/ ; then on HOME: sha256 + commit-stamp check of both bin dirs, --version, '
          f'pin {", ".join(NANO_PINNED)} into {hroot}/nano.sha256 (first sync) and check it')
    if any(h=='home' for _,h,*_ in pending):
        sync_home(root,hroot,cand,hcand,base_bins,hbase,pending)
    for jn,host,sub,runnable,to,prio in pending:
        qname = jn+'_'
        job = dict(host=host,qname=qname,path='',at=now(),rows=[r['id'] for r in runnable],timeout_s=to,prio=prio)
        if host=='rent':
            job.update(unit=jn+'.service',closed=f'{root}/rent/{runnable[0]["id"]}/closed')
        st['jobs'][jn]=job
        save_state(st,root)
        try:
            x = sh(['bash','-c',sub],timeout=120)
        except (OSError,subprocess.TimeoutExpired):
            issues.append(f'{jn}: submission interrupted, reconcile before retry')
            break
        dirs = [CARDQ,GPU1] if host=='taichi' else [HOME_CARDQ]
        path = next((s for s in x.stdout.split() if any(re.fullmatch(re.escape(d)+r'/spool/\d+-'+re.escape(qname)+r'\.json',s) for d in dirs)),None)
        if x.returncode or (host!='rent' and not path):
            issues.append(f'{jn}: submission unconfirmed rc={x.returncode}, reconcile before retry')
            break
        job['path']=path or job['unit']
        save_state(st,root)
        P(f'SUBMITTED {jn} -> {job["path"]}')
    if not dry:
        if issues: st['phase']='BLOCKED-QUEUE'
        save_state(st,root)
    report(a,out+issues)
    return int(bool(issues))

def report(a,lines):
    text = '\n'.join(lines)
    print(text)
    if a.save:
        with open(a.save,'a') as f: f.write(text+'\n')

def sync_home(root,hroot,cand,hcand,base_bins,hbase,pending):
    remote = ['ssh','-o','BatchMode=yes',HOME_SSH]
    sh([*remote,f'mkdir -p {hroot}/out {hroot}/logs {hcand} {hbase}'],check=True,timeout=60)
    # Never mutate a runner or libraries in use. Check before queueing and again inside the job.
    for src,target in [(cand,hcand),(base_bins,hbase)]:
        sh(['rsync','-a','--ignore-existing','--include=llama-server','--include=llama-kld-depth','--include=lib*.so*','--include=.rbuild2',
            '--exclude=*',src+'/',f'{HOME_SSH}:{target}/'],check=True,timeout=900)
    # Every pinned harness file (ident/inkbench/q4mux3/q88 fixtures/nano_abba), full and runtime sha256 lists.
    files = sorted(str(p.relative_to(root)) for p in Path(root,'harness').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files += [p.name for p in Path(root).glob('*.sha256')]
    for name,host,_,rows,*_rest in pending:
        if host=='home':
            files.append('jobs/'+name+'.sh')
            files.extend('rows/'+r['id']+'.json' for r in rows)
    sums = ''.join(hashlib.sha256(Path(root,p).read_bytes()).hexdigest()+'  '+p+'\n' for p in files)
    sh(['rsync','-aR','--ignore-existing',*files,f'{HOME_SSH}:{hroot}/'],cwd=root,check=True,timeout=300)
    base = 'base-full' if base_bins==root+'/build-base/bin' else 'base'
    nano = any(r['kind'] in ('nanospeed','nanokld') for _,host,_,rows,*_rest in pending if host=='home' for r in rows)
    pins = (f"test -e nano.sha256 || sha256sum {' '.join(NANO_PINNED)} >nano.sha256\nsha256sum --quiet -c nano.sha256") if nano else ''
    sh([*remote,f'''set -e
cd {hroot}
sha256sum --quiet -c - <<'CHECK'
{sums}CHECK
(cd {hcand} && sha256sum --quiet -c {hroot}/cand.runtime.sha256)
(cd {hbase} && sha256sum --quiet -c {hroot}/{base}.runtime.sha256)
grep -Eq '(^| )commit={resolve_base_stamp(cand)}( |$)' {hcand}/.rbuild2
grep -Eq '(^| )commit={resolve_base_stamp(base_bins)}( |$)' {hbase}/.rbuild2
for d in {hcand} {hbase}; do CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH="$d" timeout --foreground 60 "$d/llama-server" --version; done
test -s {HOME_Q88ABBA}
test -r {HOME_CARDQ}/submit.sh
test -s /home/jake-k/MIXPROFILE/q88/manifest.json
if grep -Eq 'pkill|killall|pgrep' {HOME_Q88ABBA}; then exit 9; fi
test -e q88.sha256 || sha256sum {HOME_Q88ABBA} >q88.sha256
sha256sum -c q88.sha256
{pins}'''],check=True,timeout=90)

def rent_plan(r, root, sha7, sha9, cand, base_bins, dry):
    if not re.fullmatch(r'[1-9][0-9]*',r['offer']) or r['tier']!='T2': raise ValueError('invalid offer')
    rr = f'{root}/rent/{r["id"]}'
    unit = f'ci-{sha7}-t2-{r["group"]}'
    gb = r['gb']
    label = unit+'-'+('DRYRUN' if dry else os.urandom(6).hex())
    b9 = resolve_base_stamp(base_bins)
    base = 'base-full' if base_bins==root+'/build-base/bin' else 'base'
    # Names are unique per attempt. Recover a lost create reply by this label only.
    cleanup = f'''#!/bin/bash
set -uo pipefail
cd {rr} || exit 1
[[ ! -f closed && -e creating ]] || exit 0
for attempt in {{1..8}}; do
  if ! [[ -s iid ]]; then
    ids=$(vastai show instances --raw | jq -r '.[] | select(.label == "{label}") | .id') || ids=''
    if [[ "$ids" =~ ^[1-9][0-9]*$ ]]; then echo "$ids" > iid; else sleep 10; continue; fi
  fi
  read -r I < iid
  [[ "$I" =~ ^[1-9][0-9]*$ ]] || exit 1
  vastai destroy instance "$I" -y >/dev/null 2>&1 || true
  sleep 10
  data=$(vastai show instances --raw 2>/dev/null) || continue
  if jq -e --arg id "$I" 'type=="array" and all(.[]; (.id|tostring)!=$id or .intended_status=="destroyed")' <<<"$data" >/dev/null; then
    touch closed
    exit 0
  fi
done
echo "URGENT: verify destroy by unique label {label}" >&2
exit 1
'''
    card = {8:'RTX (3070|3060 Ti)',10:'RTX 3080',12:'RTX 3060'}[gb]
    args = [VRENT,'--offer',r['offer'],'--class','smallcard','--ram',str(r['ram']),'--disk','60',
            '--owner',OWNER,'--label',label,'--reason',f'CI {sha7} real {gb} GB Ampere needed; local 24 GB, Colab and GCP cards cannot verify fit']
    ident,mu = rent_rows(r)
    remote_cmd = ('set -euo pipefail; export D=/ci H=/ci/h G=0 G0=0 CUDA_VISIBLE_DEVICES=0 BASEBIN=/ci/base CANDBIN=/ci/cand; '
                  'mkdir -p /ci/out/ident /ci/out/mu; '
                  'for d in ident mu; do bash /ci/h/unlock-state.sh 0 > /ci/out/$d/unlock.txt 2>/dev/null || echo unlock=unknown > /ci/out/$d/unlock.txt; done; '
                  f'cd /ci/cand; grep -Eq "(^| )commit={sha9}( |$)" .rbuild2; sha256sum -c /ci/cand.runtime.sha256; '
                  f'cd /ci/base; grep -Eq "(^| )commit={b9}( |$)" .rbuild2; sha256sum -c /ci/{base}.runtime.sha256; '
                  'cd /ci; nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /ci/out/vram.txt & '
                  'vp=$!; trap \'kill "$vp" 2>/dev/null || true; wait "$vp" 2>/dev/null || true\' EXIT; '
                  'export O=/ci/out/ident; '+row_cmd(ident,'/ci')+' > "$O/run.log" 2>&1; '
                  'export O=/ci/out/mu; '+row_cmd(mu,'/ci')+' > "$O/run.log" 2>&1')
    pulls = '\n'.join(f'bash {RELAY_PULL} "$SSHA" {path} /root/models/{os.path.basename(path)}' for path in [r['m_path'],*sidecars(r)])
    run = f'''#!/bin/bash
set -euo pipefail
cd {rr}
[[ ! -e creating && ! -e /home/jakek/rentq-rent/VRENT_GUARD_OFF ]] || exit 8
trap 'bash {rr}/cleanup.sh' EXIT
(cd {cand} && sha256sum --quiet -c {root}/cand.runtime.sha256)
(cd {base_bins} && sha256sum --quiet -c {root}/{base}.runtime.sha256)
touch creating
if ! {shlex.join(args)} > reply; then exit 3; fi
read -r I < reply
[[ "$I" =~ ^[1-9][0-9]*$ ]] || exit 3
echo "$I" > iid
for i in {{1..60}}; do
  s=$(vastai show instance "$I" --raw | jq -r '[.actual_status,.ssh_host,.ssh_port]|@tsv') || s=''
  read -r status host port <<< "$s"
  [[ "$status" = running && "$host" =~ ^[A-Za-z0-9.-]+$ && "$port" =~ ^[0-9]+$ ]] && break
  sleep 10
done
[[ "$status" = running && "$host" =~ ^[A-Za-z0-9.-]+$ && "$port" =~ ^[0-9]+$ ]] || exit 4
opts=(-F /dev/null -o ForwardAgent=no -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20)
X=(ssh "${{opts[@]}}" -p "$port" "root@$host")
SCP=(scp "${{opts[@]}}" -P "$port")
SSHA="-F /dev/null -o ForwardAgent=no -p $port root@$host"
"${{X[@]}}" 'nvidia-smi --query-gpu=name,power.limit,memory.total --format=csv,noheader,nounits' > card
awk -F', *' 'NR!=1 || $1 !~ /{card}$/ || $2+0<150 || $3+0<{gb*1024-256} || $3+0>{gb*1024+128} {{exit 1}} END {{if(NR!=1)exit 1}}' card
"${{X[@]}}" 'command -v python3 && mkdir -p /ci/cand /ci/base /ci/h/q88/ink /mnt/data/inkflags/data /root/models'
"${{SCP[@]}}" {cand}/llama-server {cand}/lib*.so* {cand}/.rbuild2 "root@$host:/ci/cand/"
"${{SCP[@]}}" {base_bins}/llama-server {base_bins}/lib*.so* {base_bins}/.rbuild2 "root@$host:/ci/base/"
"${{SCP[@]}}" {root}/{{cand,{base}}}.runtime.sha256 "root@$host:/ci/"
"${{SCP[@]}}" {root}/harness/{{ident,inkbench,q4mux3,mixprofile,q88profile}}.py {root}/harness/unlock-state.sh "root@$host:/ci/h/"
"${{SCP[@]}}" {root}/harness/q88/manifest.json "root@$host:/ci/h/q88/"
"${{SCP[@]}}" {root}/harness/q88/ink/*.json "root@$host:/ci/h/q88/ink/"
"${{SCP[@]}}" {WIKI} "root@$host:/mnt/data/inkflags/data/"
{pulls}
"${{X[@]}}" {shlex.quote('bash -c '+shlex.quote(remote_cmd))}
"${{SCP[@]}}" -r "root@$host:/ci/out" ./
touch finished
'''
    command = shlex.join(['systemd-run','--user','--collect','--unit='+unit,'-p','RuntimeMaxSec='+str(r['timeout']),
                          '-p','TimeoutStopSec=300','-p','ExecStopPost=/bin/bash '+rr+'/cleanup.sh','bash',rr+'/run.sh'])
    if dry: return command+'\n'+run+'\n'+cleanup
    if Path(rr,'creating').exists(): raise SystemExit('reconcile previous rental before retry')
    freeze(rr+'/run.sh',run)
    freeze(rr+'/cleanup.sh',cleanup)
    return command

def resolve_base_stamp(d):
    fields = re.findall(r'\bcommit=([a-f0-9]{9})\b',logtxt(d+'/.rbuild2'))
    return fields[0] if len(fields)==1 else 'MISSING'

def rent_rows(r):
    path = '/root/models/'+os.path.basename(r['m_path'])
    extra = '--preset '+r['model']+' --fit-target 1024'
    cap = r['gb']*1024-1024
    ident = dict(r,kind='ident',plens=[3000],m_path=path,cape='',extra=extra,vcap=cap)
    arms = f'BASE=BASEBIN|MODEL:{path} {extra};CAND=CANDBIN|MODEL:{path} {extra}'
    mu = dict(r,kind='mu',arms=arms,users=[2],depths=[32000],nseeds=1,stock='BASE',vcap=cap)
    return ident,mu

# ---------------------------------------------------------------- parse (inside GPU jobs)
SPILL = re.compile(r'expert layer[s]? in system RAM', re.I)
ERRS = re.compile(r'CUDA error|GGML_ASSERT|cudaMalloc failed|out of memory|non-finite|Segmentation fault|\bNaN\b|HTTP(?:/\d\.\d)? 5\d\d\b',re.I)

def peak(o):
    samples = [int(v) for v in logtxt(f'{o}/vram.txt').splitlines() if v.isdecimal()]
    return max(samples,default=0)

def logtxt(p):
    try: return Path(p).read_text(errors='replace')
    except OSError: return ''

def require(condition, reason):
    if not condition: raise ValueError(reason)

def positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0

def identity(r,o,flags):
    bl,il = (logtxt(f'{o}/{arm}.server.log') for arm in ('base','int'))
    cells = []
    for pl in r['plens']:
        arms = []
        for arm in ('base','int'):
            record = rjson(f'{o}/{arm}.{pl}.json')
            require(record and record['arm']==arm and record['plen']==pl,f'{arm} {pl} missing/wrong cell')
            ids = record['tokens']
            require(isinstance(ids,list) and len(ids)>=256 and all(type(t)==int and t>=0 for t in ids),
                    f'{arm} {pl} short/invalid greedy reply')
            require(pl-128 <= record['prompt_tokens'] <= pl+128,f'{arm} {pl} prompt length')
            arms.append(record)
        b,c = arms
        require(b['prompt_ids']==c['prompt_ids'] and len(b['prompt_ids'])==b['prompt_tokens'],'different prompts')
        if b['tokens']!=c['tokens']:
            flags.append(f'{pl} greedy DIFFER, check KLD')
            cells.append(f'{pl} DIFFER')
        else: cells.append(f'{pl} IDENTICAL ({len(c["tokens"])})')
    counts = []
    for log in (bl,il):
        require(log,'missing server log')
        counts.append(len(re.findall(r'on by default|\[ON\s*\]',log,re.I)))
        if r['model'] in SMALL:
            if r.get('ballast'):
                require(f'ballast {r["ballast"]} MiB held' in log,'VRAM cap not engaged')
            ctx = re.findall(r'\bn_ctx\s*=\s*(\d+)',log)
            require(ctx and int(ctx[-1])>=r['ctx'],'preset context not reached')
    if not counts[1] or counts[1]<counts[0]: flags.append(f'check default-on lines {counts}')
    if not re.search(r'dynamic ub|ub ladder|ub.auto|dynamic prompt ceiling',il,re.I): flags.append('check ub ladder')
    return ' '.join(cells)+f' default-on {counts}'

def vision(r,o,flags):
    info = []
    for arm in ('base','cand'):
        data = rjson(f'{o}/{arm}/vision_summary.json')
        require(isinstance(data,list) and len(data)==1,f'bad {arm} vision summary')
        s = data[0]
        require(s['name']==r['model'] and s['ok'] is True and s['errors']==[] and s['nan_vis']==0,
                f'{arm} vision errors {s.get("errors")}')
        images = IMAGES[:1] if r['smoke'] else IMAGES
        require([x['file'] for x in s['imgs']]==[os.path.basename(p) for p in images],f'{arm} incomplete images')
        controls = ['text_vis','text_novis'] + ([] if r['smoke'] else ['multi_img','ctx_shift'])
        for x in s['imgs']+[s[k] for k in controls]:
            require(x['bad']=='' and x['st']==200 and positive(x['gn']),f'{arm} bad vision response')
        for k in ('vis','novis'):
            require(0<s['vram_'+k]<=VCAP and positive(s['text_'+k]['tg']),f'{arm} invalid {k} control')
        ratio = s['vis_ratio']
        require(positive(ratio) and abs(ratio-s['text_vis']['tg']/s['text_novis']['tg'])<=.001,'bad vision ratio')
        if ratio<1: flags.append(f'{arm} text slower with mmproj')
        detail = '1/1' if r['smoke'] else '6/6 multi+shift'
        info.append(f'{arm} {detail} OK ratio {ratio} vram {s["vram_vis"]}/{s["vram_novis"]}')
    return '; '.join(info)

def multi(r,o,flags):
    log = logtxt(o+'/run.log')
    rows = rjson(o+'/rows.json')
    arms = [a.split('=')[0] for a in r['arms'].split(';')]
    cells = {(u,d,a) for u in r['users'] for d in r['depths'] for a in arms}
    expected = {(*c,s) for c in cells for s in range(r['nseeds'])}
    require(rows and len(rows)==len(expected) and {(x['users'],x['depth'],x['arm'],x['seed']) for x in rows}==expected,
            'incomplete or duplicate multi-user visits')
    nan = re.findall(r'^NANGATE (.*)$',log,re.M)
    require(nan==[f'PASS booted visits {len(rows)}, errors+garbage 0, http5xx 0'] and re.search(r'^JOB_DONE$',log,re.M),
            'NaN gate failed or incomplete')
    flags.extend(re.findall(r'^SUSPECT .*$',log,re.M))
    for x in rows:
        require(x['status']=='RUN' and x['valid'] is True and not x['why'] and
                x['errors']==x['http5xx']==x['garbage']==0,f'invalid visit: {x.get("why")}')
        require(len(x['per_user_dec'])==x['users'] and all(positive(v) for v in x['per_user_dec']) and
                positive(x['tok_wall']) and positive(x['sum_dec']) and abs(sum(x['per_user_dec'])-x['sum_dec'])<.02 and
                x['gen']>=5120*x['users'] and 0<x['peak_vram_mib']<=r.get('vcap',VCAP),'invalid timing, length or VRAM')
        if x['accept'] is not None: require(0<=x['accept']<=.85,'invalid acceptance')
        if x['users']==1 and r['model'] in ('24ink','24dense'):
            flags.extend(plaus_speed(r['model'],x['depth'],logtxt(o+'/card.txt'),x['sum_dec'],x['sum_dec'],[x['sum_dec']],x['accept'] or 0,1))
    sums = re.findall(r'^SUM u(\d+) d(\d+) (\w+): n=(\d+)/(\d+) bootfail=0 tok_wall (\S+) \(min \S+ max \S+\) sum_dec (\S+) prefill \S+ accept (\S+) peak_vram (\d+) errors 0 http5xx 0 garbage 0$',log,re.M)
    ratios = re.findall(r'^RATIO u(\d+) d(\d+) (\w+)/(\w+) (\S+) pairs=(\d+) ',log,re.M)
    require(len(sums)==len(cells) and {(int(u),int(d),a) for u,d,a,*_ in sums}==cells,'missing SUM cells')
    targets = {c for c in cells if c[2]!=r['stock']}
    require(len(ratios)==len(targets) and {(int(u),int(d),a) for u,d,a,*_ in ratios}==targets,'missing paired ratios')
    info = []
    metrics = {}
    for u,d,a,n,total,wall,dec,acc,mem in sums:
        key = int(u),int(d),a
        visits = [x for x in rows if (x['users'],x['depth'],x['arm'])==key]
        vals = [v for x in visits for v in x['per_user_dec']]
        w,sd = (statistics.mean(x[k] for x in visits) for k in ('tok_wall','sum_dec'))
        require(int(n)==int(total)==r['nseeds'] and abs(float(wall)-w)<.051 and abs(float(dec)-sd)<.051,'inconsistent SUM')
        require(int(mem)==max(x['peak_vram_mib'] for x in visits),'inconsistent peak VRAM')
        metrics[key] = (w,sd)
        info.append(f'u{u} d{d} {a} wall {wall} sum {dec} user {min(vals)}-{max(vals)} acc {acc} peak {mem}')
    for u,d,a,stock,ratio,n in ratios:
        rt = float(ratio)
        want = metrics[int(u),int(d),a][0]/metrics[int(u),int(d),stock][0]
        require(stock==r['stock'] and int(n)==r['nseeds'] and abs(rt-want)<.00051,'invalid ratio')
        info.append(f'u{u} d{d} {a}/{stock} {rt}')
        if rt>1.10 or rt<.95: flags.append(info[-1]+' check paired screen')
    for (u,d,a),(w,sd) in metrics.items():
        if (u-1,d,a) in metrics and sd<.9*metrics[u-1,d,a][1]: flags.append(f'{a} u{u} d{d} summed decode down >10%')
        if u>1 and (1,d,a) in metrics and not metrics[1,d,a][0]<=w<=3*metrics[1,d,a][0]:
            flags.append(f'{a} u{u} d{d} implausible scaling')
        if a=='TENSOR': info.append(f'u{u} d{d} tensor/prev tensor {w/metrics[u,d,"BASE_TENSOR"][0]:.3f}')
    return 'NANGATE '+nan[0]+'; '+'; '.join(info)

def kld(r,o,flags):
    vals = {}
    for arm in ('base','cand'):
        log = logtxt(f'{o}/{arm}.txt')
        tags = ['BASE','P'] + (['REF'] if arm=='base' else ['SJ','F16'])
        needed = {t+'-'+d for t in tags for d in ('16k','98k')} | {'S-98k'}
        steps = re.findall(r'^STEP (\S+) (\S+) rc=(\d+) (.*)$',log,re.M)
        require(len(steps)==len(needed) and {x[1] for x in steps}==needed and log.strip().endswith('JOB_DONE')
                and not re.search('SMOKEFAIL|INVALID',log),f'{arm} KLD steps incomplete')
        seal = re.search(r'SEAL S-98k: .*sealed_before=(\d+) sealed_after=(\d+)',log)
        require(seal and int(seal[2])>int(seal[1])>128,'missing sealing proof')
        for preset,tag,rc,line in steps:
            require(rc=='0' and preset==r['preset'],f'{arm} {tag} failed')
            step = logtxt(f'{o}/{arm}/{tag}.log')
            if tag!='S-98k':
                width = 1 if tag.endswith('16k') else 8
                require(f'KLD_SCORE_BATCH={width}:' in step,f'{tag} wrong score width')
            if tag.startswith(('P-','SJ-','S-')):
                kv = 'K3/V3' if preset=='8dense' else 'K4/V4'
                require('cache: '+kv+' records' in step,'preset KV not engaged')
                if preset in SMALL and preset.endswith('dense'):
                    require('LSA probe ON' in step,'LSA not engaged')
            if tag.startswith(('BASE-','REF-')):
                require('wrote 512 records' in line,'missing baseline records')
                continue
            m = re.search(r'\bALL\s+512\s+(\S+)',line)
            require(m,f'{tag} missing ALL 512')
            data = logtxt(f'{o}/{arm}/{tag}.csv').splitlines()[1:]
            scores = [float(v.split(',')[2]) for v in data]
            require(len(scores)==512 and all(math.isfinite(v) for v in scores),'invalid CSV')
            value = statistics.mean(scores)
            require(value>=0 and abs(float(m[1])-value)<.000001,'invalid KLD summary')
            if not tag.startswith('F16-'): require(value>0,f'{arm} {tag} exact-zero quantized KLD')
            if tag.startswith(('SJ-','F16-')): require(value<.0001,f'{tag} KLD {value} >= 0.0001')
            vals[arm,tag] = value
    if vals['cand','P-98k'] > 1.25*vals['base','P-98k']: flags.append('preset KLD rose >25%')
    if r['model'] in SMALL: flags.append('check runtime vs half file KLD before accepting')
    return '; '.join(f'{a} {t} {v:.7g}' for (a,t),v in vals.items())

def speed(r,o,flags):
    log = logtxt(o+'/run.log')
    depth = r['depth']; leg = f'd{depth//1000}k'
    sums = re.findall(r'^SUM DECSUM (\S+) ([AB]) n=(\d+) mean=(\S+) (.*?) acc=(\S+) invalid=(\d+) invalid_suspect=(\d+)(?: .*)?$',log,re.M)
    require(len(sums)==2 and {s[1] for s in sums}=={'A','B'},'incomplete DECSUM')
    per = {}; info = []
    card = logtxt(o+'/card.txt')
    require('3090 Ti' in card and re.search(r'\b35\d(?:\.\d+)? W',card),'unexpected HOME card or power')
    for label,arm,n,mean,values,accept,bad,susp in sums:
        seeds = list(map(float,values.split()))
        require(label==leg and len(seeds)==int(n) and all(positive(v) for v in seeds) and
                positive(float(mean)) and 0<=float(accept)<=1,'invalid speed summary')
        if int(bad)+int(susp) or len(seeds)!=6:
            flags.append(f'{arm} needs six valid seeds, invalid={bad}, suspect={susp}')
            continue
        avg = float(mean)
        require(abs(statistics.mean(seeds)-avg)<.011,'inconsistent DECSUM mean')
        flags.extend(plaus_speed(r['model'],depth,card,avg,avg,seeds,float(accept),1))
        pairs = {}; rounds = []; times = []
        for visit in range(1,4):
            v = rjson(f'{o}/visits/{leg}.{arm}.p{visit}/result.json')
            require(v and not v.get('error') and not v.get('oom') and len(v['rows'])==2 and
                    'q88v2' in str(v.get('profile')),f'{arm} visit {visit}: missing or wrong profile')
            require(v['cmd'][0]==os.environ['BASEBIN' if arm=='A' else 'CANDBIN']+'/llama-server' and
                    r['model'] in v['cmd'],f'{arm} unexpected server or preset')
            for x in v['rows']:
                seed = x['seed']
                require(seed in (visit*2-1,visit*2) and seed not in pairs and x['valid'] and x['generated']>=5120
                        and positive(x['decode_tok_s']) and abs(x['decode_tok_s']-seeds[seed-1])<.011,'short/unpaired speed visit')
                pairs[seed] = x['decode_tok_s']
                if x.get('suspect') or x.get('copy_invalid'): flags.append(f'{arm} s{seed} guard')
                for key,limit in [('copy_share',.30),('copy16_share',.50),('self_repeat_share',.25)]:
                    if not 0<=x[key]<=limit: flags.append(f'{arm} s{seed} {key}')
                if x.get('redund') is not None:
                    limit = {(3000,'coding'):.11,(3000,'rag'):.25,(32000,'coding'):.18}.get((depth,x['type']),.10)
                    if x['redund']>limit: flags.append(f'{arm} s{seed} reuse')
                if not positive(x.get('draft_n')) or not 0<=x['draft_acc']/x['draft_n']<=.85: flags.append(f'{arm} s{seed} draft acceptance')
                tokens = sum(t['predicted_n'] for t in x['turns'])
                count = tokens-x['draft_acc']
                require(count>0,'invalid draft rounds')
                rounds.append(tokens/count)
                times.append(sum(t['predicted_ms'] for t in x['turns'])/count)
                if r['model']=='24dense' and rounds[-1]>5.5: flags.append(f'{arm} s{seed} >5.5 tok/round')
        types = [statistics.mean(seeds[i::3]) for i in range(3)]
        if max(types)>1.25*min(types): flags.append(f'{arm} type spread')
        per[arm]=avg
        info.append(f'{arm} {avg} tok/s acc {accept} ~{statistics.mean(rounds):.2f} tok/round ~{statistics.mean(times):.2f} ms/round seeds {seeds}')
    if len(per)==2:
        ratio=per['B']/per['A']
        if ratio>1.10: flags.append('gain >10%, verify mechanism')
        if ratio<.99 and not flags: raise ValueError(f'candidate slower ({ratio:.4f})')
        if ratio<1: flags.append('candidate slower, check paired noise')
    return '; '.join(info)

def nano_speed(r,o,flags):
    """Gemini's client_pf_dec.py rows: seed 0 = 64-token warm-up (prefill), then 3 timed seeds per visit."""
    log = logtxt(o+'/run.log')
    require(re.search(r'^NANO_ABBA_DONE$',log,re.M),'ABBA incomplete')
    require(re.findall(r'^VISIT (\w) (\w+) ',log,re.M)==[('A','code'),('B','code'),('B','docs'),('A','docs')],'visit order not A B B A')
    per = {}; info = []
    for arm in 'AB':
        seeds = []; dn = da = 0
        for kind,want in (('code',[201,202,203]),('docs',[204,205,206])):
            rows = rjson(f'{o}/visits/{arm}.{kind}.json')
            require(isinstance(rows,list) and [x.get('seed') for x in rows]==[0]+want,f'{arm} {kind}: missing or extra seeds')
            for x in rows[1:]:
                require(positive(x['decode_tps']) and x['gen']>0 and x['prompt_tokens']>=60000 and x['finish'] in ('stop','length'),
                        f'{arm} s{x["seed"]} invalid row')
                if x['gen']<5120: flags.append(f'{arm} s{x["seed"]} {x["gen"]} tok < 5,120 (natural EOS)')
                if x['copy8']>.30: flags.append(f'{arm} s{x["seed"]} copy8 {x["copy8"]}')
                dn += x['draft_n'] or 0; da += x['draft_acc'] or 0
                seeds.append(x['decode_tps'])
        require(dn>0,f'{arm} no drafting (MTP not on)')
        acc = da/dn; avg = statistics.mean(seeds)
        if acc>.85: flags.append(f'{arm} acceptance {acc:.3f} > 0.85: copying, test got easier')
        if acc<.40: flags.append(f'{arm} acceptance {acc:.3f} < 0.40')
        out = [v for v in seeds if abs(v-avg)>.25*avg]
        if out: flags.append(f'{arm} seed(s) > 25% off the mean: {out}')
        code,docs = statistics.mean(seeds[:3]),statistics.mean(seeds[3:])
        if max(code,docs)>1.25*min(code,docs): flags.append(f'{arm} code/docs spread {code:.1f}/{docs:.1f}')
        per[arm] = avg
        info.append(f'{"prev" if arm=="A" else "cand"} {avg:.2f} tok/s (code {code:.2f} docs {docs:.2f}) acc {acc:.3f} seeds {seeds}')
    ratio = per['B']/per['A']
    info.append(f'cand/prev {ratio:.4f}')
    if ratio>1.10: flags.append(f'cand/prev {ratio:.3f} > +10%: verify mechanism')
    if ratio<.99 and not flags: raise ValueError(f'candidate slower ({ratio:.4f})')
    if ratio<1: flags.append('candidate slower, check paired noise')
    return '; '.join(info)

def nano_kld(r,o,flags):
    vals = {}
    for arm in ('base','cand'):
        txt = logtxt(f'{o}/{arm}.txt')
        require('=== DONE NANO_E21' in txt,f'{arm} e21 run incomplete')
        data = rjson(f'{o}/{arm}/summary.json')
        require(isinstance(data,dict) and data.get('domains')==['coding','agentic','rag'],f'{arm} summary missing')
        for key in ('s4a_bias00','s4a_bias10'):
            pooled = data['arms'][key]['pooled']
            require(pooled['n']==12288 and positive(pooled['kld']),f'{arm} {key} incomplete or exact-zero KLD')
            vals[arm,key] = pooled
    require(re.search(r'SKIP \(already exists',logtxt(f'{o}/base.txt')) is None,'base pass reused old files')
    require(len(re.findall(r'\[TEACHER \w+\] SKIP',logtxt(f'{o}/cand.txt')))==3,'cand pass did not reuse the base teacher')
    info = []
    for key in ('s4a_bias00','s4a_bias10'):
        b,c = vals['base',key],vals['cand',key]; d = c['kld']-b['kld']
        info.append(f'{key} prev {b["kld"]:.6f} cand {c["kld"]:.6f} delta {d:+.6f} top1 {b["top1_pct"]:.1f}/{c["top1_pct"]:.1f}%')
        if abs(d)>=.0001: flags.append(f'{key} |delta| {abs(d):.6f} >= 0.0001: not lossless; a trade for Jake with speed numbers')
    return '; '.join(info)

def parse(rowp,o):
    if os.path.exists(o+'/result.json'): return 0
    rc=logtxt(o+'/rc').strip(); card=logtxt(o+'/card.txt').strip(); pk=peak(o)
    flags=[]; res=dict(rc=rc,card=card,peak_vram_mib=pk,flags=flags)
    # UNLOCK-GATE-LABEL: unlocked cards run FP16/BF16 tensor-core paths faster than stock ones; every number says which it was
    ul=logtxt(o+'/unlock.txt').strip().splitlines(); m=re.fullmatch(r'unlock=(on|off|mixed|unknown)',ul[0] if ul else '')
    res['unlock']=m[1] if m else 'unknown'
    if len(ul)>1: res['unlock_detail']=ul[1][:300]
    try:
        r = json.loads(Path(rowp).read_text()); k=r['kind']
        require(rc=='0',f'row exit {rc or "unknown"}')
        require(card and len(card.splitlines())==r['cards'] and 0<pk<=VCAP,'missing telemetry or cap exceeded')
        if r['host']=='taichi': require(all('3090' in l and '300.00 W' in l for l in card.splitlines()),'unexpected Taichi card or power')
        if r['host']=='home': require('3090 Ti' in card and re.search(r'\b35\d(?:\.\d+)? W',card),'unexpected HOME card or power')
        logs = '\n'.join(logtxt(p) for p in Path(o).rglob('*.log'))
        if re.search(r'XIDS [1-9]',logs): flags.append('Xid during row')
        err=ERRS.search(logs)
        if err: raise ValueError('error in logs: '+err[0])
        if r['model'] not in SMALL and r['model'] != 'nano': require(not SPILL.search(logs),'expert spill')  # Nano: --cpu-moe by design
        if k=='ident':
            used=pk-r.get('ballast',0)
            require(0<used<=r['vcap'],f'peak excluding ballast {used} MiB, cap {r["vcap"]}')
        fn = dict(ident=identity,vision=vision,mu=multi,kld=kld,speed=speed,nanospeed=nano_speed,nanokld=nano_kld)[k]
        res['numbers']=fn(r,o,flags)+f'; peak {pk} MiB'
        if r.get('ballast'): res['numbers']+=f' ({used} MiB excluding ballast)'
        res['result']='SUSPECT' if flags else 'PASS'
    except Exception as e:
        res.update(result='FAIL',numbers=f'{type(e).__name__}: {str(e)[:300]}')
    wjson(o+'/result.json',res)
    return int(res['result']=='FAIL')

def plaus_speed(model, depth, card, A, B, seeds, acc, ratio):
    """Bands from PLAUSIBILITY.md (12-19 copy). Out of band = 'suspect, checking', never a result."""
    f = []; home = '3090 Ti' in card; pl = re.search(r'([0-9.]+) W', card); w = float(pl.group(1)) if pl else 0
    if model == '24dense' and depth >= 80000:
        lo, hi = (90, 133.4) if (home and w >= 345) else (80, 128)
        bad = [s for s in seeds if s < lo or s > hi]
        if bad: f.append(f'27B 100K per-seed outside {lo}-{hi} ({"HOME 350 W" if home else "300 W"} band): {bad}')
    if model == '24ink' and depth >= 80000:
        if home and max(seeds,default=0) > 200: f.append(f'24ink NQ 100K seed {max(seeds):.1f} > 200 (HOME band 177-193)')
        if not home and (min(A, B) < 135 or max(A, B) > 180): f.append(f'24ink 100K Taichi mean outside 135-180 (clean 146-147)')
    if model == '24ink' and depth <= 50000 and max(seeds,default=0) > 235: f.append('24ink <= 50K seed > 235 tok/s (muguard cap)')
    if acc > 0.85: f.append(f'acceptance {acc} > 0.85: model copying, test got easier')
    if ratio > 1.10: f.append(f'cand/prev {ratio:.3f} > +10% without a named mechanism')
    if seeds:
        mu = sum(seeds) / len(seeds); out = [s for s in seeds if abs(s - mu) > 0.25 * mu]
        if out: f.append(f'seed(s) > 25% off the mean: {out}')
    return f

# ---------------------------------------------------------------- collect / status / handoff
def windows_collect(st,root):
    w = st['windows']
    if not w.get('dispatched_at') and not w.get('lookup_only'): return None
    x = sh(['gh','run','list','-R',GH_REPO,'-w','build-cuda-windows.yml','-b','ci/rc-cache','-L','100',
            '--json','databaseId,status,conclusion,createdAt,url,event'],timeout=60,check=True)
    t0=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(max(0,w.get('dispatched_at',0)-60)))
    for run in json.loads(x.stdout):
        rid = str(run['databaseId'])
        if run['event']!='workflow_dispatch' or run['createdAt']<t0: continue
        if w.get('id') and rid!=str(w['id']): continue
        if run['status']!='completed': continue
        if not w.get('id'):
            # Some gh versions return no run id. Identify the exact input SHA in checkout logs.
            logs = sh(['gh','run','view',rid,'-R',GH_REPO,'--log'],timeout=120)
            if logs.returncode or not re.search(r'\bref:\s+'+st['sha']+r'\b',logs.stdout): continue
        if run['conclusion']!='success':
            if w.get('id'): return dict(result='FAIL',numbers=run['conclusion'],link=run['url'])
            continue
        dest=tempfile.mkdtemp(dir=root+'/out',prefix='windows-'+rid+'-')
        sh(['gh','run','download',rid,'-R',GH_REPO,'-D',dest],check=True,timeout=900)
        commits = []
        for z in Path(dest).rglob('*.zip'):
            with zipfile.ZipFile(z) as archive:
                for item in archive.infolist():
                    if Path(item.filename).name=='COMMIT' and item.file_size<=128:
                        commits.append(archive.read(item).decode('utf-8-sig').strip())
        if not commits:
            commits=[f.read_text(encoding='utf-8-sig').strip() for f in Path(dest).rglob('COMMIT') if f.stat().st_size<=128]
        ok = bool(commits) and set(commits)=={st['sha']}
        return dict(result='PASS' if ok else 'FAIL',numbers=f'run {rid} zip COMMIT '+(st['sha'] if ok else 'missing or mismatched')+f' file://{dest}',link=run['url'])
    return dict(result='NOT-RUN',numbers='awaiting verified workflow_dispatch for exact SHA')

def write_handoff(st, root, final=False):
    sha7 = st['sha7']; rows = [rjson(p) for p in sorted(glob.glob(f'{root}/rows/*.json'))]
    rows = [r for r in rows if r]; order = {'local': 0, 'taichi': 1, 'home': 2, 'rent': 3, 'manual': 4}
    rows.sort(key=lambda r: (r['tier'], order.get(r['host'], 9), r['id']))
    jstate = {n: (job_state(st,n) if final or j['host']!='home' else ('queued' if j['path'] else 'unknown')) for n,j in st['jobs'].items()}
    byrow = {rid: (n, jstate[n]) for n, j in st['jobs'].items() for rid in j['rows']}
    tab = ['| tier | check | model | file/preset | card + PL + unlock | users x ctx | cache | result | number(s) | seeds | link |', '|---|---|---|---|---|---|---|---|---|---|---|']
    open_rows = 0; counts = {}
    for r in rows:
        res = rjson(f'{root}/out/{r["id"]}/result.json')
        if not isinstance(res,dict) or res.get('result') not in ('PASS','FAIL','NOT-RUN','SUSPECT','PARTIAL'):
            if os.path.exists(f'{root}/out/{r["id"]}/result.json'): res = dict(result='FAIL',numbers='invalid result file')
            elif r['kind'] == 'manual': res = dict(result='NOT-RUN', numbers=r['note'])
            elif r['missing']: res = dict(result='NOT-RUN', numbers='missing: ' + '; '.join(r['missing']))
            elif r['id'] in byrow:
                n, s = byrow[r['id']]; res = dict(result='NOT-RUN' if s in ('done', 'gone') else 'WAIT', numbers=f'job {n} {s}' + (' without result.json' if s in ('done', 'gone') else ''))
            else: res = dict(result='NOT-RUN', numbers='not submitted')
        if res['result'] == 'WAIT': open_rows += 1
        counts[res['result']] = counts.get(res['result'], 0) + 1
        nums = (res.get('numbers') or '') + ('; FLAGS: ' + ' / '.join(res['flags']) if res.get('flags') else '')
        if res['result']=='SUSPECT': nums='suspect, checking. See raw result.json'
        if r['note'] and r['kind']!='manual': nums=r['note']+' '+nums
        nums = nums.replace('|', '/').replace('\n', ' ')[:700]
        link = res.get('link') or f'{root}/out/{r["id"]}/'
        if link.startswith('/'): link = 'file://' + link
        tab.append(f'| {r["tier"]} | {r["check"]} | {r["model"]} | {r["file"]} | {str(res.get("card") or "-").replace(chr(10),", ")}{" unlock="+res["unlock"] if res.get("unlock") else ""} | {r["users_ctx"]} | {r["cache"]} | {res["result"]} | {nums} | {r["seeds"]} | {link} |')
    waits = []
    for n,j in st['jobs'].items():
        if jstate[n] not in ('queued','running'): continue
        prefix = 'H' if j['host']=='home' else ('G' if j['path'].startswith(GPU1+'/') else 'T')
        if j['host']!='rent': waits.append(prefix+':'+j['qname'])
    state = st.get('phase') or ('WAITING' if waits else 'READY')
    if counts.get('FAIL'): state='BLOCKED-FAIL'
    if any(s in ('unknown','gone','held','sentback') for s in jstate.values()): state='BLOCKED-QUEUE'
    if final and jstate and rows and counts.get('PASS')==len(rows) and all(s=='done' for s in jstate.values()): state='DONE'
    b = st.get('build') or {}
    gaps = ['Windows runtime needs a separate RTX 5070 test; Windows on an Ampere card is untested.',
            'Rows marked NOT-RUN are listed with the reason; MANUAL rows (audits, live Windows 11, feature live rows) are run by hand.',
            'Screens (1-2 seeds) are not gates; never quote them as gate results.']
    for rid,lines in st.get('warnings',{}).items():
        for line in lines: gaps.append(f'{rid} {line} — disposition pending')
    if counts.get('FAIL'): gaps.append('FIXER: '+OWNER)
    md = f'''# CI-{sha7}: llamampere-ci on {st["sha"]}
STATE: {state} {now()}
OWNER: {OWNER} (ci.sh; driver = whoever ran it)
WAIT_JOBS: {" ".join(waits) or "-"}
ON_END: CI_STATE_ROOT={STATE_ROOT} CI_WORK_ROOT={WORK_ROOT} bash {HERE}/ci.sh collect {st["sha"]}
GREP: CI-{sha7} {st["sha"][:9]} {st["base"]}
UPDATED: {now()}

Pinned build: {b.get("dir", "-")} (preflight {b.get("preflight", "-")}; sha256 list {b.get("sha256_file", "-")}). Prev release = {st["base"]} ({st["base_sha"][:9]}).
Every GPU row runs the prev release and the candidate in ONE job on one card. Plausibility: {PLAUS} bands + same-job prev-release arm.
Counts: {", ".join(f"{k} {v}" for k, v in sorted(counts.items()))}

{chr(10).join(tab)}

Gaps:
''' + '\n'.join(f'- {g}' for g in gaps) + '\n\nLog:\n' + '\n'.join(f'- {x["at"]} {x["tier"]} touch={x["touch"]} argv={" ".join(x["argv"])}' for x in st.get('runs', [])) + '\n'
    p = f'{HANDOFFS}/CI-{sha7}.md'
    os.makedirs(HANDOFFS,exist_ok=True)
    t = p + '.tmp'; open(t, 'w').write(md); os.replace(t, p)
    return p, state

def main_collect(a):
    full,sha7,_=resolve(a.commit); root=f'{STATE_ROOT}/{sha7}'
    st=state_for(root,full)
    if not st: raise SystemExit('no run to collect')
    for name,j in st['jobs'].items():
        if j['host']=='home':
            for rid in j['rows']:
                require(safe(rid)==rid and st['rows'][rid]['host']=='home','invalid HOME row')
                if os.path.isfile(f'{root}/out/{rid}/result.json'): continue
                if job_state(st,name)!='done': continue
                sh(['rsync','-a','--safe-links','--exclude=teacher/',f'{HOME_SSH}:{HOME_ROOT}/{sha7}/out/{rid}',root+'/out/'],timeout=600,check=True)
                sh(['rsync','-a','--safe-links',f'{HOME_SSH}:{HOME_ROOT}/{sha7}/logs/{name}.log',root+'/logs/'],timeout=120,check=True)
        if j['host']=='rent':
            rid=j['rows'][0]; rr=f'{root}/rent/{rid}'
            dest=f'{root}/out/{rid}/result.json'
            if os.path.isfile(dest) or not os.path.exists(j['closed']): continue
            flags=[]
            try:
                require(os.path.exists(rr+'/finished'),'rental did not finish both checks')
                ident,mu=rent_rows(st['rows'][rid])
                pk=peak(rr+'/out')
                require(0<pk<=ident['vcap'],f'rental VRAM peak missing or over cap ({pk})')
                require(not any(ERRS.search(logtxt(p)) for p in Path(rr,'out').rglob('*.log')),'rental log error')
                nums=identity(ident,rr+'/out/ident',flags)+'; '+multi(mu,rr+'/out/mu',flags)+f'; peak {pk} MiB'
                result='SUSPECT' if flags else 'PASS'
            except Exception as e: result='FAIL'; nums=str(e)
            wjson(dest,dict(result=result,numbers=nums,flags=flags,link=rr,card=logtxt(rr+'/card').strip()))
    win=[rid for rid,r in st['rows'].items() if r['kind']=='windows' and
         (rjson(f'{root}/out/{rid}/result.json') or {}).get('result') not in ('PASS','FAIL')]
    if win:
        w=windows_collect(st,root)
        if w:
            for rid in win: wjson(f'{root}/out/{rid}/result.json',w)
    p,state=write_handoff(st,root,final=True)
    print(p,'STATE',state)
    return int(state.startswith('BLOCKED'))

def main_status(a):
    full, sha7, _ = resolve(a.commit); root = f'{STATE_ROOT}/{sha7}'; st = state_for(root,full)
    if not st: print(f'no state at {root}'); return
    for n, j in st['jobs'].items(): print(f'{n:60s} {j["host"]:7s} {job_state(st, n):8s} rows={len(j["rows"])} prio={j["prio"]} timeout={j["timeout_s"]}')
    for rid in st['rows']:
        res = rjson(f'{root}/out/{rid}/result.json'); print(f'  {rid:55s} {res["result"] if res else "-"}')

def main():
    args = sys.argv[1:]
    if args and args[0] in ('parse','supervise'):
        if len(args)!=3 or '--dry-run' in args: raise SystemExit('invalid internal arguments')
        if args[0]=='parse': return parse(*args[1:])
        if os.environ.get('PARENT_HOLDS_GPU_LOCK')!='1' and os.environ.get('GPU1_LOCK_HELD')!='1':
            raise SystemExit('requires a queue worker')
        return supervise(int(args[1]),args[2])
    ap = argparse.ArgumentParser(prog='ci.sh',allow_abbrev=False)
    ap.add_argument('tier', choices=['T0', 'T1', 'T2', 'T2-point', 'collect', 'status'])
    ap.add_argument('commit')
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--base'); ap.add_argument('--touch')
    ap.add_argument('--prio', type=int, default=50); ap.add_argument('--release-gate', action='store_true')
    ap.add_argument('--speed', action='store_true'); ap.add_argument('--no-windows', action='store_true')
    ap.add_argument('--allow-rent', action='store_true'); ap.add_argument('--offer', default='')
    ap.add_argument('--skip-build', action='store_true'); ap.add_argument('--save', help='also append the printed plan to this file')
    ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--launch-partial',action='store_true',help='T0/T1 only: release notes / Windows build still pending -> launch_check PARTIAL, GPU rows may run')
    ap.add_argument('--audits-passed',metavar='FULL_SHA')
    a = ap.parse_args()
    if not 0<=a.prio<=99: ap.error('--prio must be 0-99 (lower runs first)')
    if a.dry_run:
        if a.tier in ('status','collect'):
            full,short,_=resolve(a.commit)
            report(a,[f'DRY RUN: {a.tier} {full}, state {STATE_ROOT}/{short}, no remote reads or changes'])
            return
        return main_run(a)
    if a.tier=='status': return main_status(a)
    # Pin once before acquiring the same lock for collect and every tier.
    a.commit,short,_=resolve(a.commit)
    root=Path(STATE_ROOT,short)
    if a.tier=='collect' and not root.is_dir(): raise SystemExit('no state to collect')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return main_collect(a) if a.tier=='collect' else main_run(a)

if __name__=='__main__':
    try: sys.exit(main())
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError,zipfile.BadZipFile) as e:
        raise SystemExit(f'CI stopped: {e}')
