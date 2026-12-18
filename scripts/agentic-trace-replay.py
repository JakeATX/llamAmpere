#!/usr/bin/env python3
"""Agentic trace replay with real idle gaps against a running llama-server (standard library only; a measuring tool).

Why: back-to-back turns hide what idle time exercises (prompt-cache eviction, the disk tier, checkpoints). This replays
multi-turn agentic conversations the way a coding agent behaves: a long first prompt, then follow-up turns that arrive
after an idle gap (the agent runs a tool, the human reads), N users in parallel against one server.

Protocol (the llamAmpere speed-bench protocol, same as depth_speed.py / ttft-harness.py):
  * POST /v1/chat/completions, stream=true, chat template applied by the server, temperature 1.0, top_p 0.95, top_k 20,
    min_p 0 (the production sampler), cache_prompt=true. NO ignore_eos, NO fixed output length: replies end naturally
    (max_tokens is only a safety cap, default 8192). The script refuses a body that has ignore_eos or temperature != 1.0.
  * assistant history is the server's REAL previous reply (the trace only supplies user/tool turns and gaps).
  * decode tok/s per user = sum(timings.predicted_n) / sum(timings.predicted_ms) over the user's turns (generated tokens
    only, as in depth_speed.py). Server timings come from the last stream chunk.

Reported (also as machine lines, see below):
  total_tok_s_wall_incl_idle          generated tokens inside the warm window / wall time of the window. The window starts
                                      when every user has finished its warm-up turn(s); a turn that straddles the start
                                      counts pro rata. Idle gaps are INSIDE the wall time on purpose, so this number is set
                                      mostly by the trace's gap schedule. NOT comparable to the 4-user "warm total tokens /
                                      wall" gate or to q88 numbers (those have no idle time and >= 5,120-token replies).
  busy_tok_s                          the same tokens / the time at least one request was in flight (union of request
                                      intervals inside the window): the throughput while the server had work.
  ttft_followup_p50/p99_ms            time to first token of turns >= 1. This is where eviction from VRAM to host RAM or disk
                                      shows up (a restored prefix still counts as a cache hit, see below).
  reprefill_tokens_followup           mean prompt_n (tokens actually re-processed) of turns >= 1
                                      (cache_n + prompt_n = prompt length)
  per-user decode tok/s               as above, one per user, plus the min/mean over users
  prompt-cache hit rate               sum(cache_n) / sum(cache_n + prompt_n) of the server timings, over follow-up turns
                                      (turn index >= 1, the reuse case) and over all turns. cache_n counts a prefix restored
                                      from the host-RAM or disk prompt cache the same as one still in VRAM, and the stream
                                      does not say which: the hit rate CANNOT see eviction to a lower tier. Read it with the
                                      follow-up TTFT and re-prefilled tokens, and with the METRICDELTA lines (best effort:
                                      /metrics counters whose name contains prompt_cache, before vs after the run).
                                      reasoning_content is not put back into the history, which lowers cache_n at each reply
                                      boundary on templates that keep it.
  worst inter-token gap               largest gap between consecutive streamed content deltas of any turn, p99 of gaps, and
                                      which user/turn it was. With speculative decoding a delta may carry several tokens,
                                      so this is an inter-delta gap, measured at the client.
  natural-length check                share of turns that ended on "length" (hit max_tokens). Above 0.30 the run is not
                                      natural-length: raise --max-tokens, do not trust the speed.

Failure handling: a mid-stream error event, a finish reason other than stop/length/tool_calls, a final chunk without timings,
an exception in a user thread, or a user that did not complete all its turns makes the run INVALID: TRACESUSPECT ... INVALID
lines are printed first, TRACEMEAN is printed marked INVALID, the JSON summary carries "invalid": true and the exit code is 1.
Protocol: temperature 1.0, top_p 0.95, top_k 20, min_p 0, repeat_penalty 1.0 (as depth_speed.py). Short natural agentic
replies: per-user decode tok/s here is NOT comparable to the >= 5,120-token q88 protocol (TRACEMEAN says protocol=agentic-natural).

Machine lines (stdout) and file:
  TRACETURN <tag> user U turn T gap_s G prompt_n P cache_n C pred_n N decode_tok_s S ttft_ms X maxgap_ms M finish F
  TRACEUSER <tag> user U decode_tok_s S tokens N turns T
  TRACEMEAN <tag> total_tok_s_wall_incl_idle W busy_tok_s B ttft_followup_p50_ms X ... hit_rate_followup H worst_gap_ms M ...
  --out FILE.json writes {"meta", "rows" (one per turn, keys include decode_tok_s), "users", "summary"}.

Trace file (JSONL, one conversation per line, or one JSON array of them):
  {"id": "s1", "system": "optional system prompt",
   "turns": [{"user": "text", "gap_s": 0},
             {"user": "text", "gap_s": 45.0, "pad_chars": 12000}]}
  gap_s       idle seconds BEFORE the turn (ignored for turn 0). The raw gap is capped at --gap-cap-s, then multiplied by
              --gap-scale (as the source benchmark caps raw gaps).
  pad_chars   append that many characters of deterministic filler (a stand-in for a tool result) to the user text; lets a
              tiny trace file grow the context like a real agent does.
  Users take conversations round-robin (user i runs trace i % len(traces)). Turn 0 is tagged "[session U] " per user so two
  users on the same trace do not share the whole prompt (--share-prefix turns the tag off; the system prompt is shared).

Where real traces should come from (this script does not ship any):
  * the public Claude Code agentic traces semianalysisai/cc-traces-weka-062126 (tool-call idle gaps; cap them at 300 s with
    --gap-cap-s 300, the way the source benchmark does). Convert each conversation to the format above: user/tool-result
    text -> "user", time between the previous assistant message end and the next user message start -> "gap_s". Use
    only the prompts and gaps. Do NOT copy their ignore_eos / fixed-500-token outputs: this tool never sends them.
  * our own captured agent sessions (llama-server request logs with timestamps) converted the same way.
  Always state the trace source, --gap-scale and --gap-cap-s next to any number from this tool.

  agentic-trace-replay.py --base http://127.0.0.1:8080 --trace scripts/agentic-trace/synthetic.jsonl --users 4 \\
      --gap-scale 1.0 --warmup-turns 1 --out /tmp/replay.json
  agentic-trace-replay.py --trace T.jsonl --users 4 --dry-run          (print the schedule, no server)
"""
import argparse, http.client, json, os, statistics, sys, threading, time, urllib.parse, urllib.request

SAMPLER = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, repeat_penalty=1.0)
FILLER_WORDS = ("alpha beta gamma delta epsilon zeta theta kappa lambda sigma omega buffer cache token layer kernel "
                "stream socket thread queue mutex pointer offset header payload checksum index record shard replica").split()


def filler(n_chars, seed):
    """deterministic pseudo tool output of exactly n_chars characters (no RNG state shared with anything)"""
    out, x, size = [], (seed * 2654435761 + 12345) & 0xFFFFFFFF, 0
    while size < n_chars:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        w = FILLER_WORDS[x % len(FILLER_WORDS)]
        if x % 17 == 0: w += '\n'
        out.append(w); size += len(w) + 1
    return ' '.join(out)[:n_chars]


def load_traces(path):
    with open(path, encoding='utf-8') as f: text = f.read().strip()
    if not text: raise SystemExit(f'trace file {path} is empty')
    traces = json.loads(text) if text[0] == '[' else [json.loads(l) for l in text.splitlines() if l.strip() and not l.lstrip().startswith('#')]
    for i, t in enumerate(traces):
        if not isinstance(t.get('turns'), list) or not t['turns']: raise SystemExit(f'trace {i}: needs a non-empty "turns" list')
        for j, tu in enumerate(t['turns']):
            if not isinstance(tu.get('user'), str): raise SystemExit(f'trace {i} turn {j}: "user" must be a string')
            try:
                if float(tu.get('gap_s', 0) or 0) < 0: raise SystemExit(f'trace {i} turn {j}: gap_s < 0')
                if int(tu.get('pad_chars', 0) or 0) < 0: raise SystemExit(f'trace {i} turn {j}: pad_chars < 0')
            except (TypeError, ValueError):
                raise SystemExit(f'trace {i} turn {j}: gap_s must be a number and pad_chars an integer')
        t.setdefault('id', f'trace{i}')
    return traces


def turn_text(trace, j, session=None):
    """user text of turn j; `session` (a user number) tags turn 0 so two users on the same trace do not share one whole prefix"""
    tu = trace['turns'][j]; text = tu['user']
    if j == 0 and session is not None: text = f'[session {session}] ' + text
    if tu.get('pad_chars'): text += '\n\n[tool output]\n' + filler(int(tu['pad_chars']), hash_str(trace['id']) + j)
    return text


def hash_str(s):
    h = 2166136261
    for ch in s: h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


def gap_seconds(tu, scale, cap):
    """raw gap capped at `cap`, then scaled"""
    return min(float(tu.get('gap_s', 0) or 0), cap) * scale


def request_body(messages, max_tokens, seed, sampler=None, reasoning_effort=None):
    body = dict(messages=messages, stream=True, max_tokens=max_tokens, seed=seed, cache_prompt=True, **(sampler or SAMPLER))
    if reasoning_effort and reasoning_effort != 'none': body['chat_template_kwargs'] = dict(reasoning_effort=reasoning_effort)   # as depth_speed.py
    check_body(body)
    return body


def check_body(body):
    """protocol guard: never an ignore_eos or non-temp-1 request"""
    if 'ignore_eos' in body: raise ValueError('ignore_eos is forbidden by the speed protocol')
    if body.get('temperature') != 1.0: raise ValueError('temperature must be 1.0 under the speed protocol')
    if not body.get('stream'): raise ValueError('stream must be true (inter-token gaps need the stream)')


def stream_chat(base, body, timeout, clock=time.monotonic):
    """one streamed chat request -> (row dict, reply text). Row: ttft_ms, maxgap_ms, gaps (list), finish, timings."""
    u = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = clock()
    conn.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    if resp.status != 200: raise RuntimeError(f'HTTP {resp.status}: {resp.read()[:300]!r}')
    text, timings, finish, last, t_first, gaps = [], {}, None, None, None, []
    for raw in resp:
        line = raw.strip()
        if not line.startswith(b'data:'): continue
        now = clock(); data = line[5:].strip()
        if data == b'[DONE]': break
        ev = json.loads(data)
        if ev.get('error'): raise RuntimeError(f"server error event mid-stream: {str(ev['error'])[:200]}")
        timings = ev.get('timings') or timings
        for ch in ev.get('choices', []):
            finish = ch.get('finish_reason') or finish
            d = ch.get('delta') or {}
            piece = d.get('content') or d.get('reasoning_content') or ''
            if not piece and not d.get('tool_calls'): continue
            if d.get('content'): text.append(d['content'])
            if t_first is None: t_first = now
            else: gaps.append((now - last) * 1e3)
            last = now
    conn.close()
    if finish not in ('stop', 'length', 'tool_calls'): raise RuntimeError(f'stream ended with finish_reason {finish!r} (cut off or no final chunk)')
    if not timings or timings.get('predicted_n') is None or timings.get('predicted_ms') is None or timings.get('prompt_n') is None:
        raise RuntimeError('final chunk has no usable timings (prompt_n / predicted_n / predicted_ms)')
    return dict(ttft_ms=None if t_first is None else (t_first - t0) * 1e3, gaps=gaps, finish=finish,
                timings=timings or {}, total_ms=(clock() - t0) * 1e3), ''.join(text)


class Run:
    def __init__(self, a, traces, stream_fn=stream_chat, sleep=time.sleep, clock=time.monotonic):
        self.a, self.traces, self.stream, self.sleep, self.clock = a, traces, stream_fn, sleep, clock
        self.rows, self.errors, self.lock, self.t0 = [], [], threading.Lock(), None

    def user(self, u):
        try:
            self._user(u)
        except BaseException as e:   # never die silently: the run is marked INVALID
            with self.lock: self.errors.append(f'user {u}: {type(e).__name__}: {e}')

    def _user(self, u):
        a = self.a; trace = self.traces[u % len(self.traces)]; msgs = []
        if trace.get('system'): msgs.append(dict(role='system', content=trace['system']))
        self.sleep(a.stagger_s * u)
        for j, tu in enumerate(trace['turns']):
            gap = 0.0 if j == 0 else gap_seconds(tu, a.gap_scale, a.gap_cap_s)
            if gap > 0: self.sleep(gap)
            msgs.append(dict(role='user', content=turn_text(trace, j, None if a.share_prefix else u)))
            body = request_body(msgs, a.max_tokens, a.seed + u * 1000 + j, reasoning_effort=getattr(a, 'reasoning_effort', None))
            t_start = self.clock() - self.t0
            try:
                r, reply = self.stream(a.base, body, a.timeout)
            except Exception as e:  # keep the other users running; the run is marked invalid
                with self.lock: self.errors.append(f'user {u} turn {j}: {e}')
                return
            t_end = self.clock() - self.t0
            msgs.append(dict(role='assistant', content=reply))
            tm = r['timings']
            row = dict(user=u, turn=j, trace=trace['id'], gap_s=gap, t_start=t_start, t_end=t_end,
                       prompt_n=tm.get('prompt_n'), cache_n=tm.get('cache_n') or 0, pred_n=tm.get('predicted_n'),
                       pred_ms=tm.get('predicted_ms'), ttft_ms=r['ttft_ms'], gaps=r['gaps'],
                       maxgap_ms=max(r['gaps']) if r['gaps'] else 0.0, finish=r['finish'], reply_chars=len(reply))
            row['decode_tok_s'] = row['pred_n'] / (row['pred_ms'] / 1e3) if row['pred_n'] and row['pred_ms'] else None
            with self.lock: self.rows.append(row)

    def go(self):
        self.t0 = self.clock()
        th = [threading.Thread(target=self.user, args=(u,), daemon=True) for u in range(self.a.users)]
        for t in th: t.start()
        for t in th: t.join()
        return self.rows


def pct(v, p):
    if not v: return 0.0
    s = sorted(v); return s[min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1))))]


def union_seconds(intervals):
    """total length of the union of [a, b] intervals"""
    tot, cur_a, cur_b = 0.0, None, None
    for a, b in sorted(intervals):
        if cur_b is None or a > cur_b:
            if cur_b is not None: tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    return tot + (cur_b - cur_a if cur_b is not None else 0.0)


def summarize(rows, users, warmup_turns, errors=(), turns_expected=None):
    """pure function over turn rows (so the unit tests need no server). turns_expected: {user: n turns} for the completeness check."""
    rows = sorted(rows, key=lambda r: (r['user'], r['turn']))
    errors = list(errors)
    if turns_expected:
        for u, n in turns_expected.items():
            got = sum(1 for r in rows if r['user'] == u)
            if got != n: errors.append(f'user {u} completed {got} of {n} turns')
    for r in rows:
        if r['pred_n'] is None or r['pred_ms'] is None or r['prompt_n'] is None:
            errors.append(f"user {r['user']} turn {r['turn']}: missing server timings")
    per_user = {}
    for u in range(users):
        ur = [r for r in rows if r['user'] == u and r['pred_n'] and r['pred_ms']]
        n, ms = sum(r['pred_n'] for r in ur), sum(r['pred_ms'] for r in ur)
        per_user[u] = dict(user=u, tokens=n, turns=len(ur), decode_tok_s=(n / (ms / 1e3)) if ms else None)
    # warm window: starts when the last user has finished its warm-up turn(s); a turn overlapping the window counts pro rata
    if warmup_turns > 0:
        ends = [max((r['t_end'] for r in rows if r['user'] == u and r['turn'] == warmup_turns - 1), default=None) for u in range(users)]
        warm_start = None if any(e is None for e in ends) else max(ends)
    else:
        warm_start = 0.0
    t_last = max((r['t_end'] for r in rows), default=0.0)
    warm, warm_tokens, intervals = [], 0.0, []
    if warm_start is not None:
        for r in rows:
            dur = r['t_end'] - r['t_start']
            ov = r['t_end'] - max(r['t_start'], warm_start)
            if dur > 0 and ov > 1e-9:
                warm.append(r); warm_tokens += (r['pred_n'] or 0) * min(1.0, ov / dur)
                intervals.append((max(r['t_start'], warm_start), r['t_end']))
    warm_wall = (t_last - warm_start) if warm_start is not None else 0.0
    busy = union_seconds(intervals)
    all_tokens = sum(r['pred_n'] or 0 for r in rows)
    def hit(rs):
        c, p = sum(r['cache_n'] or 0 for r in rs), sum(r['prompt_n'] or 0 for r in rs)
        return c / (c + p) if (c + p) else None
    follow = [r for r in rows if r['turn'] >= 1]
    ttfts = [r['ttft_ms'] for r in follow if r['ttft_ms'] is not None]
    gaps = [g for r in rows for g in r['gaps']]
    worst = max(rows, key=lambda r: r['maxgap_ms'], default=None)
    n_len = sum(1 for r in rows if r['finish'] == 'length')
    idle = sum(r['gap_s'] for r in rows)
    ud = [v['decode_tok_s'] for v in per_user.values() if v['decode_tok_s']]
    s = dict(users=users, turns=len(rows), wall_s=t_last, warm_start_s=warm_start, warm_wall_s=warm_wall,
             warm_tokens=warm_tokens, total_tok_s_wall_incl_idle=(warm_tokens / warm_wall) if warm_wall > 0 and warm else None,
             busy_s=busy, busy_tok_s=(warm_tokens / busy) if busy > 0 else None,
             total_tok_s_all=(all_tokens / t_last) if t_last > 0 else None, all_tokens=all_tokens,
             hit_rate_followup=hit(follow), hit_rate_all=hit(rows),
             ttft_followup_p50_ms=pct(ttfts, 50) if ttfts else None, ttft_followup_p99_ms=pct(ttfts, 99) if ttfts else None,
             reprefill_tokens_followup=(statistics.mean([r['prompt_n'] for r in follow if r['prompt_n'] is not None]) if any(r['prompt_n'] is not None for r in follow) else None),
             worst_gap_ms=worst['maxgap_ms'] if worst else None, worst_gap_where=(f"user {worst['user']} turn {worst['turn']}" if worst else None),
             p99_gap_ms=pct(gaps, 99), idle_s_total=idle, truncated_share=(n_len / len(rows)) if rows else None,
             user_decode_min=min(ud) if ud else None, user_decode_mean=statistics.mean(ud) if ud else None,
             errors=errors, invalid=bool(errors), protocol='agentic-natural, not q88')
    s['natural_length_ok'] = s['truncated_share'] is not None and s['truncated_share'] <= 0.30
    return s, per_user


def fmt(v, f='.2f'):
    return 'NA' if v is None else format(v, f)


def lines(tag, rows, per_user, s):
    out = []
    for e in s['errors']: out.append(f'TRACESUSPECT {tag} INVALID: {e}')   # failures first: a summary below must not look valid
    for r in rows:
        out.append(f"TRACETURN {tag} user {r['user']} turn {r['turn']} gap_s {r['gap_s']:.1f} prompt_n {r['prompt_n']} cache_n {r['cache_n']} "
                   f"pred_n {r['pred_n']} decode_tok_s {fmt(r['decode_tok_s'])} ttft_ms {fmt(r['ttft_ms'], '.0f')} maxgap_ms {r['maxgap_ms']:.0f} finish {r['finish']}")
    for u, v in per_user.items():
        out.append(f"TRACEUSER {tag} user {u} decode_tok_s {fmt(v['decode_tok_s'])} tokens {v['tokens']} turns {v['turns']}")
    out.append(f"TRACEMEAN{' INVALID' if s['invalid'] else ''} {tag} total_tok_s_wall_incl_idle {fmt(s['total_tok_s_wall_incl_idle'])} busy_tok_s {fmt(s['busy_tok_s'])} "
               f"wall_s {s['wall_s']:.1f} warm_wall_s {s['warm_wall_s']:.1f} busy_s {s['busy_s']:.1f} warm_tokens {s['warm_tokens']:.0f} total_tok_s_all {fmt(s['total_tok_s_all'])} "
               f"ttft_followup_p50_ms {fmt(s['ttft_followup_p50_ms'], '.0f')} ttft_followup_p99_ms {fmt(s['ttft_followup_p99_ms'], '.0f')} "
               f"reprefill_tokens_followup {fmt(s['reprefill_tokens_followup'], '.0f')} hit_rate_followup {fmt(s['hit_rate_followup'], '.3f')} "
               f"hit_rate_all {fmt(s['hit_rate_all'], '.3f')} worst_gap_ms {fmt(s['worst_gap_ms'], '.0f')} p99_gap_ms {s['p99_gap_ms']:.0f} "
               f"user_decode_min {fmt(s['user_decode_min'])} user_decode_mean {fmt(s['user_decode_mean'])} idle_s_total {s['idle_s_total']:.0f} "
               f"truncated_share {fmt(s['truncated_share'], '.2f')} users {s['users']} protocol={s['protocol'].split(',')[0]}")
    out.append(f"TRACENOTE {tag} total_tok_s_wall_incl_idle includes idle gaps and is NOT comparable to the 4-user warm tokens/wall gate or q88; "
               f"hit rates count host-RAM/disk restores as hits (read them with ttft_followup and reprefill_tokens_followup)")
    if s['warm_start_s'] is None: out.append(f'TRACESUSPECT {tag} warm window empty: a user never finished its warm-up turn; no warm number')
    if not s['natural_length_ok'] and s['truncated_share'] is not None: out.append(f"TRACESUSPECT {tag} {fmt(s['truncated_share'])} of turns hit max_tokens: not natural-length, raise --max-tokens before trusting the speed")
    return out


def http_json(base, path, timeout=10):
    try:
        with urllib.request.urlopen(base + path, timeout=timeout) as r: return r.read().decode()
    except Exception:
        return None


def scrape_cache_metrics(base):
    """/metrics counters whose name contains prompt_cache -> {name: value}; {} when the endpoint is off or has none"""
    text = http_json(base, '/metrics'); out = {}
    for l in (text or '').splitlines():
        if l.startswith('#') or not ('prompt_cache' in l or 'prompt_tokens_cached' in l): continue
        try: name, val = l.rsplit(' ', 1)
        except ValueError: continue
        if '_total' not in name: continue   # counters only: a gauge (e.g. free bytes) is not a delta
        try: out[name] = float(val)
        except ValueError: pass
    return out


def dry_run(a, traces):
    for u in range(a.users):
        trace = traces[u % len(traces)]; t = a.stagger_s * u
        for j, tu in enumerate(trace['turns']):
            g = 0.0 if j == 0 else gap_seconds(tu, a.gap_scale, a.gap_cap_s); t += g
            print(f"PLAN user {u} trace {trace['id']} turn {j} start>={t:.1f}s gap_s {g:.1f} user_chars {len(turn_text(trace, j, None if a.share_prefix else u))}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default='http://127.0.0.1:8080'); p.add_argument('--trace', required=True)
    p.add_argument('--users', type=int, default=1); p.add_argument('--gap-scale', type=float, default=1.0)
    p.add_argument('--gap-cap-s', type=float, default=300.0); p.add_argument('--stagger-s', type=float, default=0.0)
    p.add_argument('--warmup-turns', type=int, default=1); p.add_argument('--max-tokens', type=int, default=8192)
    p.add_argument('--seed', type=int, default=7300); p.add_argument('--timeout', type=float, default=3600)
    p.add_argument('--share-prefix', action='store_true', help='users on the same trace send the identical first message (cross-user cache sharing; default: tagged apart)')
    p.add_argument('--reasoning-effort', default='medium', help="chat_template_kwargs.reasoning_effort sent with every request (as depth_speed.py); 'none' = do not send")
    p.add_argument('--tag', default='replay'); p.add_argument('--out'); p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if a.users < 1 or a.gap_scale < 0 or a.warmup_turns < 0: p.error('bad --users / --gap-scale / --warmup-turns')
    traces = load_traces(a.trace)
    if a.dry_run: return dry_run(a, traces)
    props = http_json(a.base, '/props'); m0 = scrape_cache_metrics(a.base)
    run = Run(a, traces); rows = run.go()
    m1 = scrape_cache_metrics(a.base)
    expected = {u: len(traces[u % len(traces)]['turns']) for u in range(a.users)}
    s, per_user = summarize(rows, a.users, a.warmup_turns, run.errors, expected)
    srt = sorted(rows, key=lambda r: (r['user'], r['turn']))
    for l in lines(a.tag, srt, per_user, s): print(l)
    deltas = {k: m1[k] - m0.get(k, 0.0) for k in m1 if m1[k] != m0.get(k, 0.0)}
    for k, v in sorted(deltas.items()): print(f'METRICDELTA {a.tag} {k} {v:g}')
    print(f'METRICNOTE {a.tag} no server metric reports WHICH tier a prefix came from; the per-turn source is the server log: grep -E "prompt cache|hit \\(" the llama-server log for the admission lines (e.g. "hit (disk, ...)").')
    if a.out:
        try: props_json = json.loads(props) if props else None
        except ValueError: props_json = None
        meta = dict(base=a.base, trace=os.path.abspath(a.trace), users=a.users, gap_scale=a.gap_scale, gap_cap_s=a.gap_cap_s,
                    gap_order='cap raw gap, then scale', warmup_turns=a.warmup_turns, max_tokens=a.max_tokens, sampler=SAMPLER,
                    seed=a.seed, ignore_eos=False, reasoning_effort=a.reasoning_effort, protocol='agentic-natural, not q88', server_props=props_json,
                    reasoning_content_in_history=False)
        slim = [{k: v for k, v in r.items() if k != 'gaps'} for r in rows]
        with open(a.out, 'w') as f: json.dump(dict(meta=meta, rows=slim, users=list(per_user.values()), summary=s, metric_deltas=deltas), f, indent=1)
    if s['invalid']: return 1
    return 3 if not s['natural_length_ok'] else 0   # 3 = ran, but truncated replies: not a natural-length result


if __name__ == '__main__':
    sys.exit(main())
