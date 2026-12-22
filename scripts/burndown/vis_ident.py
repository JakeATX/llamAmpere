#!/usr/bin/env python3
"""vis_ident.py PLAIN_OUT PROBS_OUT CTRL_OUT: verdict of an image-turn identity row where B turns a drafter on (srvab greedy outputs).

PLAIN = A B A without logprobs (the real paths: identity). PROBS = A B with logprobs. CTRL = text turns, drafter off (A) vs on (B), with
logprobs: the same verify-width change (1 row -> many) on the path that already ships = how far width rounding alone moves the target.
At the first plain difference the shared prefix is identical, so A's logprobs at that token hold both candidates:
  margin = lp(A's token) - lp(B's token), in nats. Rounding can only flip a near-tie.
  shift  = |change of the top1 - top2 gap, A vs B| on every shared-prefix token whose A gap is < 2 nats (measured rounding size).
Rules (written before data):
  IDENTICAL       A1 == A2 == B.
  ROUNDING-CLASS  margin <= min(0.5, largest CTRL shift) and median image shift <= 3 x max(median CTRL shift, 0.005).
  BUG-SUSPECT     B's token not in A's top 10, or margin > 0.5, or the median image shift is over that 3 x limit.
  INCONCLUSIVE    anything else, < 20 usable control tokens, or the A replies with and without logprobs differ before the difference.
"""
import json, statistics as st, sys


def cells(d, v):
    return [c for _, _, c in json.load(open(f'{d}/{v}/cells.json'))['cells']]


def shared(a, b):
    n = 0
    for x, y in zip(a, b):
        if x[0] != y[0]:
            break
        n += 1
    return n


def shifts(a, b):
    out = []
    for x, y in zip(a[:shared(a, b)], b):
        if len(x[2]) < 2:
            continue
        t1, t2 = x[2][0][0], x[2][1][0]; m = dict(map(tuple, y[2])); gap = x[2][0][1] - x[2][1][1]
        if gap < 2 and t1 in m and t2 in m:
            out.append(abs(gap - (m[t1] - m[t2])))
    return out


def margin(ta, tb, lp):
    """ta/tb = srvab texts 'reasoning\\n<<>>\\ncontent'; lp = A's token list. Returns (margin, A token, B token, token index) or a string."""
    j = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
    (ra, _, ca), (rb, _, cb) = ta.partition('\n<<>>\n'), tb.partition('\n<<>>\n')
    if ra != rb:
        pa, pb = ra, rb
    else:
        pa, pb = ca, cb
    j = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), min(len(pa), len(pb)))
    raw = ''.join(t[0] for t in lp); at = raw.find(pa) if ra != rb else raw.rfind(pa)
    if at < 0 or not pa:
        return 'the A reply with logprobs is not the plain A reply'
    pos = at + j; p = 0
    for i, t in enumerate(lp):
        if p + len(t[0]) > pos:
            break
        p += len(t[0])
    else:
        return 'difference is past the last token'
    # tokens with a shared first part: B may have split differently, so its token must match B's text from the token start
    rest = pb[p - at:] if p >= at else None
    if rest is None:
        return 'difference is before the first reply token'
    if not rest:
        return 'B stopped here'
    cand = [(l, x) for x, l in t[2] if x and x != t[0] and rest.startswith(x)]
    if not cand:
        return None, t[0], rest[:12], i
    l, x = max(cand)
    return t[1] - l, t[0], x, i


def main(pl, pr, ct):
    a1, b, a2 = cells(pl, 'v1.A')[0], cells(pl, 'v2.B')[0], cells(pl, 'v3.A')[0]
    if a1['texts'] != a2['texts']:
        return 'INVALID-NONDET A1 != A2 (the test cannot decide)'
    if not b['draft_n'] or a1['draft_n']:
        return f'INVALID drafter: A draft_n {a1["draft_n"]}, B draft_n {b["draft_n"]} (want none / some)'
    ca, cb = cells(ct, 'v1.A'), cells(ct, 'v2.B')
    if any(c['draft_n'] for c in ca) or not all(c['draft_n'] for c in cb):
        return 'INVALID control: the drafter must be off in A and on in B'
    pa, pb = cells(pr, 'v1.A')[0], cells(pr, 'v2.B')[0]
    if not all(c['lps'] for c in [pa, pb] + ca + cb):
        return 'INVALID no logprobs in a reply'
    cs = [x for x, y in zip(ca, cb) for x in shifts(x['lps'][0], y['lps'][0])]
    vs = shifts(pa['lps'][0], pb['lps'][0])
    print(f'SHARED image {shared(pa["lps"][0], pb["lps"][0])} tokens; control ' + ' '.join(str(shared(x['lps'][0], y['lps'][0])) for x, y in zip(ca, cb)))
    for n, v in (('image', vs), ('control', cs)):
        print(f'SHIFT {n} n={len(v)}' + (f' median={st.median(v):.4f} max={max(v):.4f} nats' if v else ''))
    if a1['texts'] == b['texts']:
        return f'IDENTICAL {a1["n_gen"]} tokens, A1 == A2 == B'
    m = margin(a1['texts'][0], b['texts'][0], pa['lps'][0])
    if isinstance(m, str):
        return 'INCONCLUSIVE IDENT-DIFFER, ' + m
    mg, xa, xb, i = m
    if mg is None:
        return f'BUG-SUSPECT IDENT-DIFFER at token {i}: B text {xb!r} is not in the top 10 of A (A took {xa!r})'
    print(f'MARGIN token {i}: A {xa!r} vs B {xb!r} margin {mg:.4f} nats')
    if len(cs) < 20 or not vs:
        return f'INCONCLUSIVE IDENT-DIFFER margin {mg:.4f} nats, too few tokens to size the rounding (control {len(cs)}, image {len(vs)})'
    lim = 3 * max(st.median(cs), 0.005); info = f'IDENT-DIFFER at token {i}, margin {mg:.4f} nats, control shift max {max(cs):.4f}, median image/control {st.median(vs):.4f}/{st.median(cs):.4f}'
    if mg > 0.5 or st.median(vs) > lim:
        return 'BUG-SUSPECT ' + info + ' -> implementation audit'
    if mg <= max(cs):
        return 'ROUNDING-CLASS ' + info
    return 'INCONCLUSIVE ' + info


if __name__ == '__main__':
    try:
        v = main(*sys.argv[1:4])
    except (OSError, KeyError, IndexError, ValueError) as e:
        v = f'INVALID cannot read the runs: {e!r}'
    print('VERDICT ' + v)
