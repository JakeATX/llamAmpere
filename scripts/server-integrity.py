#!/usr/bin/env python3
"""Does a running llama-server give the answer of the same request alone, whatever the prompt length, the cache state and
the other requests? Three tests against corruption that stays silent; standard library only, run them before every release.

  server-integrity.py lengths --url http://127.0.0.1:8080 --start 2048 [--count 128]
      consecutive prompt lengths, each sent twice: read from the start, then again as a full cache hit. With --warm the
      first one may use the cache of the previous length (for long prompts); every 16th length is also read from the start.
  server-integrity.py overlap --url ... [--pairs 12] [--sizes 3000,6000]          (server with -np 2 or more)
      two different requests that overlap, the second one 0 to 1.2 s later; each is compared with itself alone.
  server-integrity.py repeat  --url ... [--count 20] [--size 3000]
      one request again and again: read from the start / cached, with and without token probabilities.
  server-integrity.py selftest --url ...
      proves that the comparison finds damage: one prompt token of 2,000 is changed, or 128 tokens in the middle.

How two answers are compared: greedy, with the ten best log-probabilities of every token. As long as both answers have the
same tokens they saw the same text, so the log-probabilities must agree. Where the tokens part, the other token must have
been a close second. Batches of another shape round differently and a quantized cache packs at other moments, so small
differences are normal: --tol-mean and --tol-gap (nats) say what is not. The worst cases are always listed.
Exit code 0 = nothing found, 1 = differences over the limits, 2 = the test could not run.
"""
import argparse, json, random, statistics, sys, threading, time, urllib.request


class Server:
    def __init__(self, url, n_predict, extra):
        self.url, self.n, self.extra = url.rstrip('/'), n_predict, extra

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.load(r)

    def props(self):
        with urllib.request.urlopen(self.url + '/props', timeout=60) as r:
            return json.load(r)

    def tokens(self, text):
        return self.post('/tokenize', {'content': text})['tokens']

    def ask(self, toks, cache=True, probs=10):
        d = {'prompt': toks, 'n_predict': self.n, 'temperature': 0.0, 'seed': 1, 'cache_prompt': cache, 'ignore_eos': True,
             'return_tokens': True, 'n_probs': probs}
        d.update(self.extra)
        r = self.post('/completion', d)
        t = r['timings']
        return {'ids': r.get('tokens') or [p['id'] for p in r.get('completion_probabilities', [])],
                'lp': [(p['id'], p['logprob'], {q['id']: q['logprob'] for q in p.get('top_logprobs', [])})
                       for p in r.get('completion_probabilities', [])],
                'text': r['content'], 'read': t['prompt_n'], 'cached': t.get('cache_n', 0)}


def compare(ref, got):
    """(mean and largest log-probability difference over the common tokens, their number, gap where they part or None)"""
    a, b, k = ref['lp'], got['lp'], 0
    d = []
    while k < min(len(a), len(b)):
        if a[k][0] != b[k][0]:
            # how far below the reference's own choice does the reference put the other token (and the reverse)
            ga = a[k][1] - a[k][2].get(b[k][0], a[k][1] - 99.0)
            gb = b[k][1] - b[k][2].get(a[k][0], b[k][1] - 99.0)
            return (statistics.mean(d) if d else 0.0, max(d or [0.0]), k, max(ga, gb))
        d.append(abs(a[k][1] - b[k][1]))
        k += 1
    if len(a) != len(b):
        return (statistics.mean(d) if d else 0.0, max(d or [0.0]), k, 99.0)
    return (statistics.mean(d) if d else 0.0, max(d or [0.0]), k, None)


class Report:
    def __init__(self, tol_mean, tol_gap):
        self.rows, self.tol_mean, self.tol_gap = [], tol_mean, tol_gap

    def add(self, what, ref, got):
        mean, top, k, gap = compare(ref, got)
        bad = mean > self.tol_mean or (gap is not None and gap > self.tol_gap) or not got['lp']
        self.rows.append((bad, mean, top, k, gap, what))
        if bad:
            print('  DIFFERENT %s: mean %.3f, largest %.3f over %d common tokens%s' % (
                what, mean, top, k, '' if gap is None else ', then another token, %.2f nats apart' % gap), flush=True)
            print('     alone : %r\n     here  : %r' % (ref['text'][:160], got['text'][:160]), flush=True)

    def end(self, name):
        n, bad = len(self.rows), sum(r[0] for r in self.rows)
        if n == 0:
            print('%s: nothing was compared' % name)
            return 2
        same = sum(r[4] is None for r in self.rows)
        m = sorted(r[1] for r in self.rows)
        print('%s: %d of %d comparisons over the limits; %d with the same tokens to the end; mean log-probability difference: '
              'median %.4f, 95 %% %.4f, largest %.4f' % (name, bad, n, same, m[n // 2], m[min(n - 1, int(n * .95))], m[-1]))
        for r in sorted(self.rows, key=lambda r: (r[0], r[4] or 0, r[1]), reverse=True)[:5]:
            print('   worst: %-46s mean %.4f, largest %.4f, %d common tokens%s' % (
                r[5], r[1], r[2], r[3], '' if r[4] is None else ', parted %.2f nats apart' % r[4]))
        return 1 if bad else 0


def text_tokens(s, path, need, seed=0):
    """plain text with little repetition: --text, or generated records (every line differs)"""
    if path:
        t = s.tokens(open(path, errors='replace').read()[seed * 50000:][:need * 8])
    else:
        r = random.Random(seed + 1)
        names = 'Alder Birch Cedar Dogwood Elm Fir Hazel Juniper Laurel Maple Oak Pine Rowan Spruce Willow Yew'.split()
        verbs = 'repaired measured opened closed painted moved counted sold cleaned inspected'.split()
        things = 'bridge harbour engine library tunnel tower garden station archive workshop'.split()
        t = s.tokens('\n'.join('Entry %d: on day %d, %s %s %s the %s in sector %d for %d hours and noted the value %.3f.' % (
            i, r.randrange(1, 366), r.choice(names), r.choice(names), r.choice(verbs), r.choice(things), r.randrange(1, 400),
            r.randrange(2, 90), r.random() * 1000) for i in range(need // 25 + 50)))
    if len(t) < need:
        sys.exit('the text has only %d of %d tokens' % (len(t), need))
    return t[:need]


def lengths(s, a, rep):
    text = text_tokens(s, a.text, a.start + a.count)
    t0 = time.time()
    for i in range(a.count):
        n = a.start + i
        first = s.ask(text[:n], cache=a.warm)
        again = s.ask(text[:n], cache=True)
        rep.add('length %d (%% 128 = %d), sent again (%d cached)' % (n, n % 128, again['cached']), first, again)
        if a.warm and i % 16 == 0:
            rep.add('length %d, from the start / %d cached' % (n, first['cached']), s.ask(text[:n], cache=False), first)
        if i % 16 == 15:
            print('  %d lengths, %.0f s' % (i + 1, time.time() - t0), flush=True)


def overlap(s, a, rep):
    slots = s.props().get('total_slots', 1)
    if slots < 2:
        sys.exit('overlap needs a server with -np 2 or more, this one has %d' % slots)
    rnd, sizes = random.Random(a.seed), [int(x) for x in a.sizes.split(',')]
    for k in range(a.pairs):
        reqs = [text_tokens(s, a.text, sizes[j % len(sizes)] + rnd.randrange(128), 2 * k + j) for j in range(2)]
        alone = [s.ask(r, cache=False) for r in reqs]
        wait, got = [0.0, 0.05, 0.2, 0.5, 0.8, 1.2][k % 6], [None, None]

        def run(j):
            time.sleep(wait * j)
            got[j] = s.ask(reqs[j], cache=False)
        th = [threading.Thread(target=run, args=(j,)) for j in range(2)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        for j in range(2):
            if got[j] is None:
                sys.exit('a request of pair %d failed' % k)
            rep.add('pair %d, %s request (%d tokens, %.2f s apart)' % (k, ('first', 'second')[j], len(reqs[j]), wait), alone[j], got[j])
        print('  pair %d done' % k, flush=True)


def repeat(s, a, rep):
    toks = text_tokens(s, a.text, a.size)
    ref = {}
    plain = []
    for i in range(a.count):
        cache = i % 2 == 1
        got = s.ask(toks, cache=cache)
        if cache in ref:
            rep.add('run %d, %s' % (i, 'cached' if cache else 'from the start'), ref[cache], got)
        else:
            ref[cache] = got
        plain.append(s.ask(toks, cache=cache, probs=0)['text'])
    rep.add('cached / from the start', ref[False], ref[True])
    for c in (0, 1):
        v = plain[c::2]
        print('  without probabilities, %s: %d different texts in %d runs; %s the text with probabilities' % (
            ('from the start', 'cached')[c], len(set(v)), len(v), 'same as' if v[0] == ref[bool(c)]['text'] else 'NOT'))


def selftest(s, a, rep):
    toks = text_tokens(s, a.text, 2000)
    ref = s.ask(toks, cache=False)
    one, many = list(toks), list(toks)
    one[1900] = toks[17]
    many[1000:1128] = toks[100:228]
    found = []
    for what, t in (('one token of 2,000 changed', one), ('128 tokens in the middle replaced', many)):
        mean, top, k, gap = compare(ref, s.ask(t, cache=False))
        hit = mean > a.tol_mean or (gap is not None and gap > a.tol_gap)
        found.append(hit)
        print('  %s: mean %.4f, largest %.4f, %d common tokens, gap %s -> %s' % (what, mean, top, k, gap, 'found' if hit else 'NOT found'))
    print('selftest: %d of %d kinds of damage found with these limits' % (sum(found), len(found)))
    return 0 if all(found) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['lengths', 'overlap', 'repeat', 'selftest'])
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--start', type=int, default=2048)
    p.add_argument('--count', type=int, default=0, help='lengths: 128, repeat: 20')
    p.add_argument('--warm', action='store_true')
    p.add_argument('--pairs', type=int, default=12)
    p.add_argument('--sizes', default='3000,6000')
    p.add_argument('--size', type=int, default=3000)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--text', help='a text file instead of generated records')
    p.add_argument('--n-predict', type=int, default=64)
    p.add_argument('--tol-mean', type=float, default=0.10)
    p.add_argument('--tol-gap', type=float, default=0.50)
    p.add_argument('--extra', default='{}', help='more request fields, JSON')
    a = p.parse_args()
    a.count = a.count or (128 if a.mode == 'lengths' else 20)
    s, rep = Server(a.url, a.n_predict, json.loads(a.extra)), Report(a.tol_mean, a.tol_gap)
    if a.mode == 'selftest':
        return selftest(s, a, rep)
    {'lengths': lengths, 'overlap': overlap, 'repeat': repeat}[a.mode](s, a, rep)
    return rep.end(a.mode)


if __name__ == '__main__':
    sys.exit(main())
