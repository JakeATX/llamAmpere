#!/usr/bin/env python3
"""Replay a LLAMA_MOE_VTIER_TRACE file against victim-store policies, offline.

The store does not change what the RAM tier evicts or reads (a store hit fills the same slot a drive read would), so one
trace of a run lets every store policy be compared on the same accesses: hits by phase, bytes demoted, entries demoted
and pushed out before any hit. Record layout: see the tracer in src/llama-moe-ram-tier.cpp.

usage: moe-vtier-replay.py TRACE [--mib 7164] [--policy all,ev2c,...] [--stats]
"""
import argparse
import collections
import heapq
import sys

import numpy as np

DT = np.dtype([('t', '<u8'), ('entry', '<u4'), ('len', '<u4'), ('off', '<u4'), ('dur', '<u4'), ('score', '<f4'),
               ('kind', 'u1'), ('site', 'u1'), ('evn', 'u1'), ('flags', 'u1')])
DECODE_SITES = (1, 2)          # normal-path misses (decode, short prompts), prefill
SITE_NAMES = {0: '-', 1: 'decode', 2: 'prefill', 3: 'stream-pool', 4: 'stream-scratch', 5: 'held', 6: 'B1-piece',
              7: 'B1-admit'}
GIB = float(1 << 30)


def load(path):
    a = np.fromfile(path, dtype=DT)
    m = a[a['kind'] == ord('M')]
    n_ent = int((m['entry'].astype(np.int64) + m['off']).max()) if len(m) else int(a['entry'].max()) + 1
    pool = np.zeros(n_ent, np.int16)
    stride = np.zeros(n_ent, np.int64)
    layer = np.zeros(n_ent, np.int32)
    for r in m:
        f, n = int(r['entry']), int(r['off'])
        pool[f:f + n] = r['site']
        stride[f:f + n] = r['len']
        layer[f:f + n] = r['dur']
    return a[a['kind'] != ord('M')], pool, stride, layer


class Store:
    """capacity in slots per class; LRU order per class (OrderedDict: first = oldest)."""

    def __init__(self, cap_slots, pool):
        self.cap = cap_slots
        self.pool = pool
        self.lru = [collections.OrderedDict() for _ in cap_slots]
        self.put_n = self.put_b = self.out_n = self.out_unhit = 0
        self.hit_seen = {}

    def has(self, e):
        return e in self.lru[self.pool[e]]

    def full(self, e):
        c = self.pool[e]
        return len(self.lru[c]) >= self.cap[c]

    def victim(self, e):
        c = self.pool[e]
        return next(iter(self.lru[c])) if self.lru[c] else None

    def insert(self, e, nbytes, victim=None):
        c = self.pool[e]
        d = self.lru[c]
        if self.cap[c] <= 0:
            return False
        if len(d) >= self.cap[c]:
            v = victim if victim is not None else next(iter(d))
            del d[v]
            self.out_n += 1
            if not self.hit_seen.pop(v, False):
                self.out_unhit += 1
        d[e] = True
        self.hit_seen[e] = False
        self.put_n += 1
        self.put_b += nbytes
        return True

    def touch(self, e):
        self.lru[self.pool[e]].move_to_end(e)

    def remove(self, e):
        c = self.pool[e]
        if e in self.lru[c]:
            del self.lru[c][e]
            self.hit_seen.pop(e, None)


def next_use_index(ev):
    """for each event i: index of the next L of the same entry (before an A of it), else a large number."""
    n = len(ev)
    nxt = np.full(n, 1 << 62, np.int64)
    last = {}
    kinds = ev['kind']
    ents = ev['entry']
    for i in range(n - 1, -1, -1):
        k = kinds[i]
        e = int(ents[i])
        if k == 76:      # L
            nxt[i] = last.get(e, 1 << 62)
            last[e] = i
        elif k == 65:    # A: the pool holds it again, a store copy would be erased
            nxt[i] = last.get(e, 1 << 62)
            last[e] = 1 << 62
        elif k == 69:    # E
            nxt[i] = last.get(e, 1 << 62)
    return nxt


def replay(ev, pool, stride, cap_slots, policy, nxt=None):
    """policy: dict(admit=..., incl=bool, k=int). Returns a dict of counters."""
    st = Store(cap_slots, pool)
    kinds = ev['kind']
    ents = ev['entry']
    lens = ev['len']
    sites = ev['site']
    flags = ev['flags']
    adm = policy['admit']
    incl = policy.get('incl', False)
    k = policy.get('k', 2)
    cnt_old = collections.Counter()   # LLAMA_MOE_VTIER_DEMOTE_EVICTS as built (a CLOCK victim counted twice)
    cnt = collections.Counter()       # evictions per entry
    freq = collections.Counter()      # RAM-tier misses per entry (reads that ask the store)
    acc = collections.Counter()       # all accesses (H + L)
    hb = collections.Counter()        # hit bytes by site
    hn = collections.Counter()
    lb = collections.Counter()        # lookup bytes by site
    filtered = 0
    # OPT: per class a max-heap of (-next_use, entry) with lazy deletion
    heaps = [[] for _ in cap_slots]
    nu_of = {}
    for i in range(len(ev)):
        kd = kinds[i]
        e = int(ents[i])
        if kd == 72:          # H
            acc[e] += 1
            continue
        if kd == 76:          # L
            s = int(sites[i])
            n = int(lens[i])
            lb[s] += n
            freq[e] += 1
            acc[e] += 1
            if st.has(e):
                hb[s] += n
                hn[s] += 1
                st.hit_seen[e] = True
                take = bool(flags[i] & 1)
                if adm == 'opt':
                    nu_of[e] = int(nxt[i])
                    c = pool[e]
                    if take and not incl:
                        st.remove(e)
                        nu_of.pop(e, None)
                    else:
                        heapq.heappush(heaps[c], (-nu_of[e], e))
                elif take and not incl:
                    st.remove(e)
                else:
                    st.touch(e)
            continue
        if kd == 65:          # A
            if not incl:
                st.remove(e)
                nu_of.pop(e, None)
            continue
        if kd != 69:          # E
            continue
        cnt[e] += 1
        cnt_old[e] += 2 if (flags[i] & 1) == 0 else 1
        n = int(stride[e])
        if 'sites' in policy and int(sites[i]) not in policy['sites']:
            filtered += 1
            continue
        if st.has(e):         # inclusive: still there, no copy
            st.touch(e)
            if adm == 'opt':
                nu_of[e] = int(nxt[i])
                heapq.heappush(heaps[pool[e]], (-nu_of[e], e))
            continue
        ok = True
        victim = None
        if adm == 'all':
            pass
        elif adm == 'evc':
            ok = cnt_old[e] >= k
        elif adm == 'ev':
            ok = cnt[e] >= k
        elif adm == 'fill':   # everything while there is room, then from the k-th eviction on
            ok = (not st.full(e)) or cnt[e] >= k
        elif adm == 'tlfu':   # a newcomer goes in only when it was missed more often than the LRU victim
            if st.full(e):
                v = st.victim(e)
                ok = v is not None and freq[e] > freq[v]
        elif adm == 'tlfu-acc':
            if st.full(e):
                v = st.victim(e)
                ok = v is not None and acc[e] > acc[v]
        elif adm == 'fill-freq':  # room: everything; full: only a newcomer missed more often than the LRU victim
            if st.full(e):
                v = st.victim(e)
                ok = v is not None and freq[e] > freq[v]
        elif adm == 'fill-tlfu':
            if st.full(e):
                v = st.victim(e)
                ok = v is not None and freq[e] > freq[v] and cnt[e] >= k
        elif adm == 'opt':
            c = pool[e]
            nu = int(nxt[i])
            if nu >= 1 << 62:
                ok = False
            elif st.full(e):
                h = heaps[c]
                while h and (nu_of.get(h[0][1]) != -h[0][0] or not st.has(h[0][1])):
                    heapq.heappop(h)
                if h and -h[0][0] > nu:
                    victim = h[0][1]
                    heapq.heappop(h)
                    nu_of.pop(victim, None)
                else:
                    ok = False
            if ok:
                nu_of[e] = nu
                heapq.heappush(heaps[c], (-nu, e))
        elif adm == 'inf':
            pass
        if not ok:
            filtered += 1
            continue
        st.insert(e, n, victim)
    return dict(hit_b=hb, hit_n=hn, look_b=lb, put_n=st.put_n, put_b=st.put_b, out_n=st.out_n, out_unhit=st.out_unhit,
                filtered=filtered)


POLICIES = {
    'all':        dict(admit='all'),
    'ev2c':       dict(admit='evc', k=2),      # as deployed: LLAMA_MOE_VTIER_DEMOTE_EVICTS=2 with the double count
    'ev2':        dict(admit='ev', k=2),
    'ev3':        dict(admit='ev', k=3),
    'fill2':      dict(admit='fill', k=2),
    'tlfu':       dict(admit='tlfu'),
    'tlfu-acc':   dict(admit='tlfu-acc'),
    'incl-all':   dict(admit='all', incl=True),
    'incl-ev2':   dict(admit='ev', k=2, incl=True),
    'incl-tlfu':  dict(admit='tlfu', incl=True),
    'incl-fill2': dict(admit='fill', k=2, incl=True),
    'fill-freq':  dict(admit='fill-freq'),
    'incl-fill-freq': dict(admit='fill-freq', incl=True),
    'dec-only':   dict(admit='all', sites=(1,)),
    'b1-only':    dict(admit='all', sites=(5, 7)),
    'opt':        dict(admit='opt'),
    'incl-opt':   dict(admit='opt', incl=True),
    'inf':        dict(admit='inf'),
}


def phase_sum(c, decode):
    return sum(v for s, v in c.items() if (s in DECODE_SITES) == decode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--mib', type=float, default=7164.0, help='store size (MiB)')
    ap.add_argument('--policy', default=','.join(POLICIES))
    ap.add_argument('--stats', action='store_true', help='trace statistics (timings by site, store hits recorded)')
    ap.add_argument('--weights', default='', help='store share per pool, comma separated (default: region bytes)')
    a = ap.parse_args()
    ev, pool, stride, layer = load(a.trace)
    n_pool = int(pool.max()) + 1
    if a.weights:
        w = [float(x) for x in a.weights.split(',')]
    else:
        w = [float(stride[pool == p].sum()) for p in range(n_pool)]
    slot = [int(stride[pool == p].max()) if (pool == p).any() else 1 for p in range(n_pool)]
    cap_b = a.mib * (1 << 20)
    cap_slots = [int(cap_b * w[p] / sum(w) // slot[p]) for p in range(n_pool)]
    kinds = ev['kind']
    print(f'# {a.trace}: {len(ev)} events, {len(stride)} entries in {n_pool} pools (slot MiB '
          f'{", ".join(f"{s / 2**20:.2f}" for s in slot)}), store {a.mib:.0f} MiB = {cap_slots} slots, '
          f'span {(ev["t"][-1] - ev["t"][0]) / 1e9:.1f} s')
    for kd in 'ELHADT':
        print(f'#   {kd}: {(kinds == ord(kd)).sum()}', end='')
    print()
    if a.stats:
        L = ev[kinds == ord('L')]
        for s in sorted(set(L['site'].tolist())):
            x = L[L['site'] == s]
            srv = x[(x['flags'] & 2) != 0]
            drv = x[((x['flags'] & 2) == 0) & (x['dur'] > 0)]
            def q(v):
                return f'{np.median(v) / 1e3:.2f}/{np.percentile(v, 90) / 1e3:.2f} ms' if len(v) else '-'
            print(f'#   L {SITE_NAMES.get(s, s)}: {len(x)} reads {x["len"].sum() / GIB:.2f} GiB | store {len(srv)} '
                  f'({srv["len"].sum() / GIB:.2f} GiB, median/p90 {q(srv["dur"])}, '
                  f'{srv["len"].sum() / max(srv["dur"].sum() / 1e6, 1e-9) / GIB:.2f} GiB/s per reader) | drive timed {len(drv)} '
                  f'(median/p90 {q(drv["dur"])}, {drv["len"].sum() / max(drv["dur"].sum() / 1e6, 1e-9) / GIB:.2f} GiB/s per reader)')
        E = ev[kinds == ord('E')]
        for s in sorted(set(E['site'].tolist())):
            x = E[E['site'] == s]
            print(f'#   E {SITE_NAMES.get(s, s)}: {len(x)} evictions {x["len"].sum() / GIB:.2f} GiB')
    nxt = None
    print(f'{"policy":<11} {"hit GiB dec":>11} {"hit GiB B1":>10} {"hit% dec":>8} {"hit% B1":>8} {"demoted GiB":>11} '
          f'{"puts":>7} {"pushed":>7} {"unhit":>7} {"hit/dem":>7}')
    for name in a.policy.split(','):
        pol = POLICIES[name]
        if pol['admit'] == 'opt' and nxt is None:
            nxt = next_use_index(ev)
        cs = [10 ** 9] * n_pool if pol['admit'] == 'inf' else cap_slots
        r = replay(ev, pool, stride, cs, pol, nxt)
        hd, hp = phase_sum(r['hit_b'], True), phase_sum(r['hit_b'], False)
        ld, lp = phase_sum(r['look_b'], True), phase_sum(r['look_b'], False)
        print(f'{name:<11} {hd / GIB:>11.2f} {hp / GIB:>10.2f} {100 * hd / max(ld, 1):>8.1f} {100 * hp / max(lp, 1):>8.1f} '
              f'{r["put_b"] / GIB:>11.2f} {r["put_n"]:>7} {r["out_n"]:>7} {r["out_unhit"]:>7} '
              f'{(hd + hp) / max(r["put_b"], 1):>7.2f}')
    print(f'# lookups: decode {phase_sum(r["look_b"], True) / GIB:.2f} GiB, B1/stream '
          f'{phase_sum(r["look_b"], False) / GIB:.2f} GiB')


if __name__ == '__main__':
    sys.exit(main())
