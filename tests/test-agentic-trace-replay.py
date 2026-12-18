#!/usr/bin/env python3
"""CPU-only tests for scripts/agentic-trace-replay.py: pure functions plus a fake llama-server (no model, no GPU)."""
import importlib.util, json, os, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, '..', 'scripts', 'agentic-trace-replay.py')
SAMPLE = os.path.join(HERE, '..', 'scripts', 'agentic-trace', 'synthetic.jsonl')
spec = importlib.util.spec_from_file_location('atr', SCRIPT); atr = importlib.util.module_from_spec(spec); spec.loader.exec_module(atr)


class Fake(BaseHTTPRequestHandler):
    """llama-server stand-in: streams N deltas then a final chunk with timings; counts prompt tokens as chars/4 and caches
    the longest previously seen prefix (so a follow-up turn reuses the conversation so far)."""
    seen, bodies, lock = [], [], threading.Lock()
    mode = 'ok'   # ok | error_event | no_timings | cut

    def log_message(self, *a): pass

    def do_GET(self):
        if self.path == '/metrics': payload = b'# HELP x\nllamacpp:prompt_cache_disk_guard_skips_total 3\nllamacpp:prompt_cache_disk_free_bytes 99\nllamacpp:prompt_tokens_cached_total 7\nllamacpp:other_total 9\n'
        elif self.path == '/props': payload = b'{"model_alias": "fake", "total_slots": 4}'
        else: self.send_response(404); self.end_headers(); return
        self.send_response(200); self.end_headers(); self.wfile.write(payload)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        text = '\n'.join(m['role'] + ':' + m['content'] for m in body['messages'])
        with Fake.lock:
            Fake.bodies.append(body)
            cached = max((len(p) for p in Fake.seen if text.startswith(p)), default=0)
            Fake.seen.append(text)
        n_gen = 12 if body.get('max_tokens', 0) >= 12 else body['max_tokens']
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
        for i in range(n_gen):
            if Fake.mode == 'error_event' and i == 3:
                self.wfile.write(b'data: {"error": {"message": "boom"}}\n\n'); self.wfile.flush(); return
            if Fake.mode == 'cut' and i == 3: return
            self.wfile.write(('data: ' + json.dumps(dict(choices=[dict(delta=dict(content=f'w{i} '))])) + '\n\n').encode()); self.wfile.flush()
        fin = dict(choices=[dict(delta={}, finish_reason='length' if n_gen == body.get('max_tokens') else 'stop')],
                   timings=dict(prompt_n=(len(text) - cached) // 4, cache_n=cached // 4, predicted_n=n_gen, predicted_ms=n_gen * 10.0))
        if Fake.mode == 'no_timings': del fin['timings']
        self.wfile.write(('data: ' + json.dumps(fin) + '\n\ndata: [DONE]\n\n').encode()); self.wfile.flush()


class T(unittest.TestCase):
    def test_protocol_guard(self):
        with self.assertRaises(ValueError): atr.check_body(dict(stream=True, temperature=1.0, ignore_eos=True))
        with self.assertRaises(ValueError): atr.check_body(dict(stream=True, temperature=0.0))
        with self.assertRaises(ValueError): atr.check_body(dict(stream=False, temperature=1.0))
        b = atr.request_body([dict(role='user', content='x')], 100, 1)
        self.assertNotIn('ignore_eos', b); self.assertEqual(b['temperature'], 1.0); self.assertTrue(b['cache_prompt'])

    def test_filler_and_gaps(self):
        self.assertEqual(len(atr.filler(1234, 5)), 1234); self.assertEqual(atr.filler(500, 5), atr.filler(500, 5))
        self.assertNotEqual(atr.filler(500, 5), atr.filler(500, 6))
        self.assertEqual(atr.gap_seconds(dict(gap_s=500), 1.0, 300), 300)
        self.assertEqual(atr.gap_seconds(dict(gap_s=40), 0.5, 300), 20)
        self.assertEqual(atr.gap_seconds({}, 1.0, 300), 0)

    def test_sample_trace_loads(self):
        tr = atr.load_traces(SAMPLE); self.assertEqual(len(tr), 2)
        self.assertEqual([len(t['turns']) for t in tr], [3, 3])
        a = atr.turn_text(tr[0], 0, 0); b = atr.turn_text(tr[0], 0, 1); self.assertNotEqual(a, b)
        self.assertEqual(atr.turn_text(tr[0], 0, None), tr[0]['turns'][0]['user'])

    def test_summarize_warm_window(self):
        def row(u, t, s, e, pn, cn, n, ms, gaps, fin='stop', gap=0.0):
            return dict(user=u, turn=t, t_start=s, t_end=e, prompt_n=pn, cache_n=cn, pred_n=n, pred_ms=ms, gaps=gaps,
                        maxgap_ms=max(gaps) if gaps else 0.0, finish=fin, gap_s=gap, ttft_ms=1.0, decode_tok_s=n / (ms / 1e3))
        rows = [row(0, 0, 0, 10, 1000, 0, 100, 1000, [5, 6]), row(1, 0, 0, 12, 1000, 0, 100, 1000, [5]),
                row(0, 1, 15, 20, 50, 1000, 100, 1000, [40, 7], gap=5.0), row(1, 1, 22, 30, 50, 1000, 200, 2000, [8], gap=10.0)]
        s, pu = atr.summarize(rows, 2, 1)
        self.assertEqual(s['warm_start_s'], 12)               # last user finished warm-up at t=12
        # both follow-up turns start >= 12 (15 and 22): tokens 100 + 200; the turn-0 rows are outside the warm window
        self.assertEqual(s['warm_tokens'], 300)
        self.assertAlmostEqual(s['total_tok_s_wall_incl_idle'], 300 / (30 - 12))
        self.assertAlmostEqual(s['hit_rate_followup'], 2000 / 2100)
        self.assertAlmostEqual(s['hit_rate_all'], 2000 / 4100)
        self.assertEqual(s['worst_gap_ms'], 40); self.assertEqual(s['worst_gap_where'], 'user 0 turn 1')
        self.assertAlmostEqual(pu[0]['decode_tok_s'], 200 / 2.0); self.assertTrue(s['natural_length_ok'])
        s2, _ = atr.summarize(rows[:2], 2, 2); self.assertIsNone(s2['total_tok_s_wall_incl_idle'])   # nobody finished a 2nd turn: no warm number
        rows[2]['finish'] = 'length'; rows[3]['finish'] = 'length'
        s3, _ = atr.summarize(rows, 2, 1); self.assertFalse(s3['natural_length_ok'])
        self.assertTrue(any('not natural-length' in l for l in atr.lines('t', rows, pu, s3)))

    def test_end_to_end_fake_server(self):
        Fake.seen.clear(); Fake.bodies.clear()
        srv = ThreadingHTTPServer(('127.0.0.1', 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                out = os.path.join(d, 'r.json')
                rc = atr.main(['--base', f'http://127.0.0.1:{srv.server_address[1]}', '--trace', SAMPLE, '--users', '2',
                               '--gap-scale', '0.001', '--out', out, '--tag', 'unit'])
                self.assertEqual(rc, 0)
                with open(out) as f: r = json.load(f)
            s = r['summary']
            self.assertEqual(s['turns'], 6); self.assertEqual(len(r['users']), 2)
            self.assertEqual(r['meta']['ignore_eos'], False)
            self.assertTrue(all('ignore_eos' not in b and b['temperature'] == 1.0 and b['stream'] for b in Fake.bodies))
            self.assertGreater(s['hit_rate_followup'], 0.5)    # follow-up turns reuse the conversation prefix in the fake
            self.assertEqual(s['hit_rate_all'] < s['hit_rate_followup'], True)
            self.assertTrue(s['natural_length_ok']); self.assertIsNotNone(s['total_tok_s_wall_incl_idle'])
            for u in r['users']: self.assertAlmostEqual(u['decode_tok_s'], 100.0)    # 12 tokens / 120 ms
            # assistant history is the real reply: the last request carries 2 assistant messages of the streamed text
            last = max(Fake.bodies, key=lambda b: len(b['messages']))
            self.assertEqual([m['content'] for m in last['messages'] if m['role'] == 'assistant'][0], ''.join(f'w{i} ' for i in range(12)))
            # the two users did not share a whole prompt (session tags): user messages of turn 0 differ for the refactor trace
            firsts = {b['messages'][1]['content'] for b in Fake.bodies if len(b['messages']) == 2}
            self.assertGreaterEqual(len(firsts), 2)
        finally:
            srv.shutdown()


    def test_pro_rata_busy_ttft_and_reprefill(self):
        def row(u, t, s, e, pn, cn, n, ttft):
            return dict(user=u, turn=t, t_start=s, t_end=e, prompt_n=pn, cache_n=cn, pred_n=n, pred_ms=n * 10.0, gaps=[5.0],
                        maxgap_ms=5.0, finish='stop', gap_s=0.0, ttft_ms=ttft, decode_tok_s=100.0)
        # one user, warm-up turn ends at 10; turn 1 runs 8..20 (straddles the start): 2 of its 12 s are before... overlap = 10 s of 12
        rows = [row(0, 0, 0, 8, 1000, 0, 100, 50.0), row(0, 1, 8, 20, 100, 900, 120, 200.0), row(0, 2, 30, 40, 50, 1000, 100, 400.0)]
        s, _ = atr.summarize(rows, 1, 1)
        self.assertEqual(s['warm_start_s'], 8)                # warm-up turn 0 ended at 8
        self.assertAlmostEqual(s['warm_tokens'], 220)         # both follow-up turns lie inside the window
        self.assertAlmostEqual(s['busy_s'], 12 + 10)          # union of [8,20] and [30,40]
        self.assertAlmostEqual(s['busy_tok_s'], 220 / 22)
        self.assertAlmostEqual(s['total_tok_s_wall_incl_idle'], 220 / (40 - 8))
        self.assertLess(s['total_tok_s_wall_incl_idle'], s['busy_tok_s'])
        self.assertEqual(s['ttft_followup_p50_ms'], 200.0); self.assertEqual(s['ttft_followup_p99_ms'], 400.0)
        self.assertAlmostEqual(s['reprefill_tokens_followup'], 75.0)
        rows2 = [row(0, 0, 0, 10, 1000, 0, 100, 50.0), row(0, 1, 5, 25, 100, 900, 200, 200.0)]   # turn 1 starts before the window (10)
        s2, _ = atr.summarize(rows2, 1, 1)
        self.assertAlmostEqual(s2['warm_tokens'], 200 * 15 / 20)                                  # pro rata: 15 of 20 s inside
        self.assertEqual(atr.union_seconds([(0, 5), (3, 8), (10, 12)]), 10)

    def test_invalid_runs_fail_loudly(self):
        for mode in ('error_event', 'no_timings', 'cut'):
            Fake.seen.clear(); Fake.bodies.clear(); Fake.mode = mode
            srv = ThreadingHTTPServer(('127.0.0.1', 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                import io, contextlib
                buf = io.StringIO()
                with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(buf):
                    out = os.path.join(d, 'r.json')
                    rc = atr.main(['--base', f'http://127.0.0.1:{srv.server_address[1]}', '--trace', SAMPLE, '--users', '2', '--gap-scale', '0', '--out', out])
                    with open(out) as f: r = json.load(f)
                text = buf.getvalue()
                self.assertEqual(rc, 1, mode); self.assertTrue(r['summary']['invalid'], mode)
                self.assertIn('TRACEMEAN INVALID', text, mode)
                self.assertLess(text.index('TRACESUSPECT'), text.index('TRACEMEAN'), mode)   # failure lines come before the summary
            finally:
                srv.shutdown(); Fake.mode = 'ok'

    def test_thread_exception_and_bad_trace(self):
        a = atr.argparse.Namespace(base='x', users=2, gap_scale=0, gap_cap_s=1, stagger_s=0, max_tokens=8, seed=1, timeout=1, share_prefix=False)
        def boom(*args): raise KeyError('bad')
        run = atr.Run(a, atr.load_traces(SAMPLE), stream_fn=boom, sleep=lambda x: None); run.go()
        self.assertEqual(len(run.errors), 2)
        s, _ = atr.summarize(run.rows, 2, 1, run.errors, {0: 3, 1: 3}); self.assertTrue(s['invalid'])
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, 't.jsonl')
            with open(bad, 'w') as f: f.write(json.dumps(dict(id='x', turns=[dict(user='u', pad_chars='lots')])) + '\n')
            with self.assertRaises(SystemExit): atr.load_traces(bad)
        s3, _ = atr.summarize([], 2, 1, [], {0: 3, 1: 3}); self.assertTrue(s3['invalid'])    # nobody completed anything

    def test_metrics_and_gap_order(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            self.assertEqual(atr.scrape_cache_metrics(f'http://127.0.0.1:{srv.server_address[1]}'), {'llamacpp:prompt_cache_disk_guard_skips_total': 3.0, 'llamacpp:prompt_tokens_cached_total': 7.0})
            self.assertEqual(atr.scrape_cache_metrics('http://127.0.0.1:1'), {})
        finally:
            srv.shutdown()
        b = atr.request_body([dict(role='user', content='x')], 10, 1, reasoning_effort='medium')
        self.assertEqual(b['chat_template_kwargs'], dict(reasoning_effort='medium')); self.assertNotIn('ignore_eos', b)
        self.assertNotIn('chat_template_kwargs', atr.request_body([dict(role='user', content='x')], 10, 1, reasoning_effort='none'))
        self.assertEqual(atr.gap_seconds(dict(gap_s=500), 2.0, 300), 600)    # raw gap capped at 300, then scaled by 2

    def test_dry_run(self):
        self.assertEqual(atr.main(['--trace', SAMPLE, '--users', '2', '--dry-run']), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
