#!/usr/bin/env python3
# Offline replay of the hybrid copy relay's lookup proposals (CINF: LLAMA_SPEC_CINF / LLAMA_SPEC_SUFFIX, see
# common/speculative-cinf.h). Pure Python, no numpy.
#
# Input: one or more saved runs, each a reply with the prompt it answered:
#   --run DIR        a q88 gate dir: prompt_ids.json ("prefix" = prompt tokens) + tokens_*turn0.json (the reply)
#   --cells DIR:PROMPTDIR,...  a mtppunct-style dir (cells.jsonl + toklog.txt + tokens_<cell>.json) and the q88 dirs whose
#                    prompt_ids.json hold the cells' prompts (matched by cell name: coding/agentic/rag); PROMPTDIR "-" replays
#                    every cell of DIR with the reply as the only history (short-prompt cells, e.g. 3K prose / reason)
# For every reply it reports
#   copy share       reply tokens inside an 8-gram that occurs in the prompt (prompt) / in prompt + earlier reply (any)
#   proposal quality per finder (4-gram index as in the base relay; suffix automaton) and match-length bucket: the
#                    per-token hit rate c the CINF gate would learn (P(next copied token right | the ones before were))
# and, when the reply has a TOKLOG (--cells), a round replay of the policies
#   mtp       drafter only (the logged MTP rounds, resampled locally: rounds starting within +-32 tokens)
#   relay     the base hybrid relay (4-gram index, cold/hot min, AIMD width, cooldown)
#   relay+sam the base relay with the suffix automaton as finder (LLAMA_SPEC_SUFFIX=1)
#   cinf      the calibrated gate (LLAMA_SPEC_CINF=1) with the 4-gram finder, cinf+sam with the automaton
# Throughput uses the CINF cost model (round = 1 + rho*rows (+ delta per drafter step), relative to the fixed cost),
# with A, B fitted from the TOKLOG t_us of back-to-back rounds when available. All replay numbers are ESTIMATES; a gain
# over +10% is printed as SUSPECT (check copy share first: a copy-heavy reply makes any copy policy look good).

import argparse
import glob
import json
import os
import random
import statistics
import sys

NLEN = 5
CHAIN = 64


def len_bucket(n):
    return 0 if n < 8 else 1 if n < 16 else 2 if n < 32 else 3 if n < 64 else 4


# ---------------------------------------------------------------- finders

class SAM:
    """online suffix automaton, same rules as common_spec_suffix_automaton (pos = most recent recorded end)"""

    def __init__(self):
        self.len = [0]
        self.link = [-1]
        self.pos = [-1]
        self.nxt = [{}]
        self.last = 0
        self.n = 0

    def extend(self, c):
        i = self.n
        self.n += 1
        cur = len(self.len)
        self.len.append(self.len[self.last] + 1)
        self.link.append(-1)
        self.pos.append(i)
        self.nxt.append({})
        p = self.last
        while p != -1 and c not in self.nxt[p]:
            self.nxt[p][c] = cur
            p = self.link[p]
        if p == -1:
            self.link[cur] = 0
        else:
            q = self.nxt[p][c]
            if self.len[p] + 1 == self.len[q]:
                self.link[cur] = q
            else:
                cl = len(self.len)
                self.len.append(self.len[p] + 1)
                self.link.append(self.link[q])
                self.pos.append(self.pos[q])
                self.nxt.append(dict(self.nxt[q]))
                while p != -1 and self.nxt[p].get(c) == q:
                    self.nxt[p][c] = cl
                    p = self.link[p]
                self.link[q] = cl
                self.link[cur] = cl
        if self.link[cur] > 0:
            self.pos[self.link[cur]] = i
        self.last = cur

    def match(self, c):
        p = self.last
        while p != -1:
            t = self.nxt[p].get(c)
            if t is not None:
                return self.pos[t] + 1, self.len[p] + 1
            p = self.link[p]
        return -1, 0


class Index4:
    """the base relay's 4-gram index: newest-first, <= 64 hops / 32 exact matches, backward match <= 32"""
    MAX_HOPS, MAX_MATCHES, MAX_LEN = 64, 32, 32

    def __init__(self):
        self.d = {}
        self.n = 0

    def update(self, s, n):
        for p in range(max(3, self.n), n):
            self.d.setdefault((s[p - 3], s[p - 2], s[p - 1], s[p]), []).append(p)
        self.n = max(self.n, n)

    def find(self, s, n, id_last):
        if n < 3:
            return -1, 0
        lst = self.d.get((s[n - 3], s[n - 2], s[n - 1], id_last))
        if not lst:
            return -1, 0
        best = (-1, 0)
        m = 0
        for p in reversed(lst[-self.MAX_HOPS:]):
            if p >= n:
                continue
            m += 1
            L = 4
            while L < self.MAX_LEN and p - L >= 0 and s[p - L] == s[n - L]:
                L += 1
            if L > best[1]:
                best = (p + 1, L)
                if L >= self.MAX_LEN:
                    break
            if m >= self.MAX_MATCHES:
                break
        return best


def chain_at(s, n, id_last, nxt, k):
    """the virtual stream hist[:n] ++ id_last ++ chain, read from nxt (never reads the true future)"""
    out = []
    for i in range(k):
        j = nxt + i
        out.append(s[j] if j < n else (id_last if j == n else out[j - n - 1]))
    return out


def precompute(prompt, reply, use_sam):
    """per reply position i (history prompt + reply[:i-1], id_last reply[i-1]): (next, len) of each finder"""
    s = prompt + reply
    P = len(prompt)
    idx = Index4()
    sam = SAM() if use_sam else None
    m4 = [None] * (len(reply) + 1)
    ms = [None] * (len(reply) + 1)
    if sam:
        for t in prompt:
            sam.extend(t)
    idx.update(s, P)
    for i in range(1, len(reply) + 1):
        n = P + i - 1          # history length
        id_last = s[n]
        idx.update(s, n)
        m4[i] = idx.find(s, n, id_last)
        if sam:
            if sam.n < n:
                sam.extend(s[n - 1])
            ms[i] = sam.match(id_last)
    return s, m4, ms


# ---------------------------------------------------------------- copy share + proposal quality

def copy_share(prompt, reply, ng=8):
    grams = set()
    for p in range(ng - 1, len(prompt)):
        grams.add(tuple(prompt[p - ng + 1:p + 1]))
    s = prompt + reply
    P = len(prompt)
    cov_p = [False] * len(reply)
    cov_a = [False] * len(reply)
    seen = set(grams)
    for i in range(len(reply)):
        e = P + i
        if e < ng - 1:
            continue  # no full n-gram ends here yet
        g = tuple(s[e - ng + 1:e + 1])
        if g in grams:
            for j in range(max(0, i - ng + 1), i + 1):
                cov_p[j] = True
        if g in seen:
            for j in range(max(0, i - ng + 1), i + 1):
                cov_a[j] = True
        seen.add(g)
    n = max(1, len(reply))
    return sum(cov_p) / n, sum(cov_a) / n


def quality(s, P, reply, m, min_len=4, look=16):
    """per bucket: (hits, trials) of the chain vs the true continuation, geometric (stop at the first miss)"""
    hit = [0] * NLEN
    tri = [0] * NLEN
    nmatch = 0
    for i in range(1, len(reply) + 1):
        nxt, L = m[i]
        if nxt < 0 or L < min_len:
            continue
        nmatch += 1
        n = P + i - 1
        ch = chain_at(s, n, s[n], nxt, look)
        b = len_bucket(L)
        for j in range(look):
            k = P + i + j
            if k >= len(s):
                break
            tri[b] += 1
            if ch[j] != s[k]:
                break
            hit[b] += 1
    return hit, tri, nmatch


# ---------------------------------------------------------------- round replay

class Cost:
    def __init__(self, rho, delta, rho_wide, rows_fast, rs_pen):
        self.rho, self.delta, self.rho_wide, self.rows_fast, self.rs_pen = rho, delta, rho_wide, rows_fast, rs_pen

    def copy(self, W, rs_cap):
        rows = W + 1
        c = 1.0 + self.rho * rows + self.rho_wide * max(0, rows - self.rows_fast)
        return c + (self.rs_pen if rs_cap > 0 and W > rs_cap else 0.0)

    def model(self, k):
        return 1.0 + self.rho * (k + 1) + self.delta * k


class Relay:
    """python port of common_spec_hybrid_ngram_state (propose / on_accept), MTP defaults"""

    def __init__(self, a):
        self.cold, self.deep_cold, self.deep_ctx, self.hot_min = 8, 16, 32768, 4
        self.k_start, self.k_step, self.k_max = 7, 8, 31
        self.streak_min, self.wide_min, self.wide_max_ctx = 2, 21, 32768
        self.wide_cool_base, self.cool_base, self.rs_wide = 8, 4, True
        self.k_cur = self.streak = self.streak_toks = self.cool = self.n_fail = 0
        self.wide_cool = self.wide_fail = 0
        self.hot = False
        self.hot_ttl = 0
        self.rs_cap = a.rs_cap
        self.last_n = 0

    def eff_cold(self, n):
        return max(self.cold, self.deep_cold) if self.deep_ctx > 0 and n >= self.deep_ctx else self.cold

    def base(self, cap):
        s = min(self.k_start, cap)
        if self.rs_cap > 0:
            s = min(s, self.rs_cap)
        return max(1, s)

    def eff_cap(self, n, cap):
        e = min(cap, self.k_max)
        if self.rs_cap >= 7 and self.wide_max_ctx > 0 and n > self.wide_max_ctx:
            e = min(e, self.rs_cap)
        return e

    def want(self, e):
        if self.cool > 0:
            self.cool -= 1
            if self.wide_cool > 0:
                self.wide_cool -= 1
            return 0
        k0 = self.base(e)
        k = min(e, max(k0, self.k_cur)) if self.k_cur > 0 else k0
        if self.rs_cap > 0 and self.wide_cool > 0 and k > self.rs_cap:
            k = min(e, self.rs_cap)
        return max(1, k)

    def miss(self):
        self.k_cur = self.streak = self.streak_toks = 0
        if self.wide_cool > 0:
            self.wide_cool -= 1
        if self.hot:
            if self.hot_ttl > 0:
                self.hot_ttl -= 1
            if self.hot_ttl <= 0:
                self.hot = False

    def propose(self, n, match, cap):
        self.last_n = n
        e = self.eff_cap(n, cap)
        k = self.want(e)
        if k <= 0:
            return 0
        req = self.hot_min if self.hot else self.eff_cold(n)
        nxt, L = match
        if nxt < 0 or L < req:
            self.miss()
            return 0
        return k

    def accept(self, acc, n):
        k0 = self.base(self.k_max)
        wide = self.rs_cap > 0 and n > self.rs_cap
        deep = self.eff_cold(self.last_n) > self.cold
        if acc >= n:
            self.n_fail = 0
            self.streak += 1
            self.streak_toks += acc
            self.hot = True
            self.hot_ttl = 1 if deep else 8
            if wide:
                self.wide_fail = self.wide_cool = 0
            elif self.wide_cool > 0:
                self.wide_cool -= 1
            cur = max(k0, n)
            crossing = self.rs_cap > 0 and cur <= self.rs_cap < cur + self.k_step
            depth_ok = not (self.rs_cap >= 7 and self.wide_max_ctx > 0 and self.last_n > self.wide_max_ctx)
            if not crossing:
                self.k_cur = min(self.k_max, cur + self.k_step)
            elif self.rs_wide and depth_ok and self.wide_cool == 0 and self.streak >= self.streak_min and self.streak_toks >= self.wide_min:
                self.k_cur = min(self.k_max, max(15, cur + self.k_step))
            else:
                self.k_cur = min(self.k_max, self.rs_cap)
            return
        self.streak = self.streak_toks = 0
        self.k_cur = k0
        if wide and self.wide_cool_base > 0:
            self.wide_fail = min(self.wide_fail + 1, 6)
            self.wide_cool = min(64, self.wide_cool_base << (self.wide_fail - 1))
        elif self.wide_cool > 0:
            self.wide_cool -= 1
        if acc * 2 < n:
            self.hot = False
            self.hot_ttl = 0
            if self.cool_base > 0:
                self.n_fail = min(self.n_fail + 1, 8)
                self.cool = min(64, self.cool_base << (self.n_fail - 1))
        else:
            self.n_fail = 0
            self.hot = not deep
            self.hot_ttl = 0 if deep else 8


class Gate:
    """python port of common_spec_cinf_state (score / width / drafter rate)"""
    PRIOR = [0.35, 0.55, 0.7, 0.8, 0.85]

    def __init__(self, a, cost):
        self.a, self.cost = a, cost
        self.h = [0.0] * (2 * NLEN)
        self.t = [0.0] * (2 * NLEN)
        self.run = False
        self.pend = None
        self.ma = self.mk = self.mn = 0.0

    def conf(self, b):
        v = (self.h[b] + self.PRIOR[b % NLEN] * self.a.prior_n) / (self.t[b] + self.a.prior_n)
        return max(0.02, min(0.995, v))

    def score(self, s, n):
        """the pending chain vs the committed tokens s[pend_n + 1 : n + 1] (n + 1 = history + id_last)"""
        if self.pend is None:
            return
        pn, b, ch = self.pend
        self.pend = None
        avail = n - pn
        nck = min(avail, len(ch))
        m = 0
        while m < nck and s[pn + 1 + m] == ch[m]:
            m += 1
        missed = m < nck
        d = self.a.decay
        self.h[b] = self.h[b] * d + m
        self.t[b] = self.t[b] * d + m + (1 if missed else 0)
        self.run = (not missed) and m > 0

    def model_round(self, acc, k):
        d = self.a.decay
        self.ma = self.ma * d + min(acc, k)
        self.mk = self.mk * d + k
        self.mn = self.mn * d + 1.0

    def model_score(self):
        pn = self.a.prior_n
        a = (self.ma + 2.5 * pn) / (self.mn + pn)
        k = (self.mk + 4.0 * pn) / (self.mn + pn)
        return (1.0 + a) / self.cost.model(k)

    def width(self, b, cap, rs_cap):
        c = self.conf(b)
        e = cj = 0.0
        cj = 1.0
        best, W = -1.0, 0
        for w in range(1, cap + 1):
            cj *= c
            e += cj
            sc = (1.0 + e) / self.cost.copy(w, rs_cap)
            if sc > best:
                best, W = sc, w
        if W <= 0 or best < self.a.margin * self.model_score():
            return 0
        return W


def replay(policy, s, P, reply, m4, ms, mtp_rounds, a, cost, rng):
    """returns (tokens, cost units, rounds, copy rounds, copied tokens, copied accepted)"""
    relay = Relay(a)
    gate = Gate(a, cost)
    use_sam = policy.endswith("sam")
    i = 1
    tok = cst = 0.0
    rounds = crounds = ctok = cacc = 0
    starts = sorted(mtp_rounds)
    N = len(reply)
    while i <= N - 1:
        n = P + i - 1
        match = (ms if use_sam else m4)[i]
        W = 0
        if policy.startswith("relay"):
            W = relay.propose(n, match, a.cap)
        elif policy.startswith("cinf"):
            gate.score(s, n)
            nxt, L = match
            if nxt < 0 or L < a.min_len:
                gate.run = False  # the copy run ended (as propose_x on a miss)
            else:
                e = relay.eff_cap(n, a.cap)
                b = len_bucket(L) + (NLEN if gate.run else 0)
                ch = chain_at(s, n, s[n], nxt, max(e, CHAIN))
                W = gate.width(b, e, a.rs_cap)
                gate.pend = (n, b, ch)
        if W > 0:
            nxt, L = match
            ch = chain_at(s, n, s[n], nxt, W)
            acc = 0
            while acc < W and P + i + acc < len(s) and ch[acc] == s[P + i + acc]:
                acc += 1
            if policy.startswith("relay"):
                relay.accept(acc, W)
            rounds += 1
            crounds += 1
            ctok += W
            cacc += acc
            tok += acc + 1
            cst += cost.copy(W, a.rs_cap)
            i += acc + 1
            continue
        # drafter round: a logged MTP round starting near i (local resampling keeps copy-region correlation)
        lo, hi = i - a.window, i + a.window
        cand = [r for r in mtp_rounds_near(starts, mtp_rounds, lo, hi)]
        if not cand:
            cand = [mtp_rounds[starts[min(len(starts) - 1, max(0, bisect_left(starts, i)))]]]
        k, acc = rng.choice(cand)
        acc = min(acc, N - 1 - i)
        if policy.startswith("cinf"):
            gate.model_round(acc, k)
        rounds += 1
        tok += acc + 1
        cst += cost.model(k)
        i += acc + 1
    return tok, cst, rounds, crounds, ctok, cacc


def bisect_left(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def mtp_rounds_near(starts, rounds, lo, hi):
    j = bisect_left(starts, lo)
    while j < len(starts) and starts[j] <= hi:
        yield rounds[starts[j]]
        j += 1


# ---------------------------------------------------------------- inputs

def load_q88(d):
    p = json.load(open(os.path.join(d, "prompt_ids.json")))
    toks = sorted(glob.glob(os.path.join(d, "tokens_*turn0.json")))
    return p["prefix"], [json.load(open(t)) for t in toks[:1]]


def parse_toklog(path, a, b):
    rounds = {}
    pts = []
    prev = None
    with open(path, errors="replace") as f:
        lines = f.readlines()[a:b]
    for ln in lines:
        if not ln.startswith("R "):
            continue
        h = ln.split("|")[0].split()
        n_gen, t_us, k, acc, path_ = int(h[3]), int(h[5]), int(h[7]), int(h[8]), h[10]
        if path_ == "p" and k > 0:
            rounds[n_gen] = (k, acc)
        if prev is not None and n_gen - prev[0] == prev[3] + 1:
            dt = (t_us - prev[1]) / 1000.0
            if 0 < dt < 1000:
                pts.append((k, dt))
        prev = (n_gen, t_us, k, acc)
    return rounds, pts


def fit(pts):
    by = {}
    for k, dt in pts:
        by.setdefault(k, []).append(dt)
    m = [(k, statistics.median(v), len(v)) for k, v in sorted(by.items()) if len(v) >= 20]
    if len(m) < 2:
        return None
    sw = sum(c for _, _, c in m)
    mx = sum(k * c for k, _, c in m) / sw
    my = sum(t * c for _, t, c in m) / sw
    sxx = sum(c * (k - mx) ** 2 for k, _, c in m)
    if sxx <= 0:
        return None
    b = sum(c * (k - mx) * (t - my) for k, t, c in m) / sxx
    return my - b * mx, b, m


def selftest():
    # automaton vs brute force on small alphabets
    r = random.Random(3)
    for alpha in (2, 3, 7):
        s = []
        sam = SAM()
        for _ in range(200):
            c = r.randrange(alpha)
            nxt, L = sam.match(c)
            best = 0
            n = len(s)
            for e in range(n):
                if s[e] != c:
                    continue
                l = 1
                while e - l >= 0 and s[e - l] == s[n - l]:
                    l += 1
                best = max(best, l)
            assert L == best, (L, best)
            if L:
                e = nxt - 1
                assert s[e] == c and all(s[e - j] == s[n - j] for j in range(1, L))
            t = r.randrange(alpha)
            s.append(t)
            sam.extend(t)
    # recency
    s = [1, 2, 3, 10, 1, 2, 3, 11, 1, 2]
    sam = SAM()
    for t in s:
        sam.extend(t)
    assert sam.match(3) == (7, 3)
    # 4-gram index caps the match at 32
    base = [r.randrange(1000) for _ in range(300)]
    h = base + base[50:150]
    idx = Index4()
    idx.update(h, len(h) - 1)
    assert idx.find(h, len(h) - 1, h[-1]) == (150, 32)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", default=[], help="q88 gate dir (prompt_ids.json + tokens_*turn0.json)")
    ap.add_argument("--cells", action="append", default=[], help="CELLDIR:PROMPTDIR,PROMPTDIR,... (toklog replay)")
    ap.add_argument("--no-sam", action="store_true", help="skip the automaton (faster)")
    ap.add_argument("--rs-cap", type=int, default=7, help="in-place rollback cap of the target (27B ~7)")
    ap.add_argument("--cap", type=int, default=31)
    ap.add_argument("--min-len", type=int, default=8)
    ap.add_argument("--decay", type=float, default=0.98)
    ap.add_argument("--prior-n", type=float, default=4.0)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=None, help="verify cost per row / fixed (default: fit, else 0.04)")
    ap.add_argument("--delta", type=float, default=0.03, help="drafter step cost / fixed round cost")
    ap.add_argument("--rho-wide", type=float, default=0.08)
    ap.add_argument("--rows-fast", type=int, default=8)
    ap.add_argument("--rs-pen", type=float, default=0.2)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    use_sam = not a.no_sam

    print("== copy share and proposal quality (c = per-token hit rate the gate learns; 4g = base 4-gram index, sam = automaton)")
    for d in a.run:
        prompt, replies = load_q88(d)
        for reply in replies:
            cp, ca = copy_share(prompt, reply)
            s, m4, ms = precompute(prompt, reply, use_sam)
            P = len(prompt)
            line = "%s  prompt %d reply %d  copy share prompt %.3f any %.3f" % (os.path.basename(os.path.dirname(d.rstrip("/"))) + "/" + os.path.basename(d.rstrip("/")), P, len(reply), cp, ca)
            print(line)
            for name, m in (("4g", m4), ("sam", ms)) if use_sam else (("4g", m4),):
                hit, tri, nm = quality(s, P, reply, m, a.min_len)
                cs = " ".join("%s:%.2f(%d)" % (lab, hit[b] / tri[b] if tri[b] else float("nan"), tri[b])
                              for b, lab in enumerate(("4-7", "8-15", "16-31", "32-63", "64+")))
                print("   %-3s matches %5d  c by len %s" % (name, nm, cs))

    if not a.cells:
        return
    print("\n== round replay vs the logged MTP rounds (ESTIMATES; tok/cost relative to mtp-only)")
    for spec in a.cells:
        cdir, pdirs = spec.split(":", 1)
        pmap = {}
        for pd in [x for x in pdirs.split(",") if x and x != "-"]:
            cell = os.path.basename(pd.rstrip("/")).split(".")[2].replace("_gate", "")
            pmap[cell] = json.load(open(os.path.join(pd, "prompt_ids.json")))["prefix"]
        for ln in open(os.path.join(cdir, "cells.jsonl")):
            c = json.loads(ln)
            depth, kind = c["cell"].split(":")
            noprompt = pdirs == "-"
            if kind not in pmap and not noprompt:
                continue
            tf = glob.glob(os.path.join(cdir, "tokens_%s_%s_t0.json" % (depth, kind)))
            if not tf:
                continue
            reply = json.load(open(tf[0]))
            prompt = [] if noprompt else pmap[kind]
            if not noprompt and abs(len(prompt) - c["prompt_tokens"]) > 64:
                print("%s: prompt length %d vs logged %d: not the same prompt, skipped" % (c["cell"], len(prompt), c["prompt_tokens"]))
                continue
            rounds, pts = parse_toklog(os.path.join(cdir, "toklog.txt"), c["toklog_lines"][0], c["toklog_lines"][1])
            ok = sum(1 for g in rounds if 0 < g <= len(reply))
            f = fit(pts)
            rho = a.rho
            src = "--rho"
            if rho is None:
                if f:
                    A, B, _ = f
                    rho = max(0.0, B / A - a.delta)
                    src = "fit A=%.2fms B=%.2fms/draft tok" % (A, B)
                else:
                    rho, src = 0.04, "default"
            cost = Cost(rho, a.delta, a.rho_wide, a.rows_fast, a.rs_pen)
            cp, ca = copy_share(prompt, reply)
            s, m4, ms = precompute(prompt, reply, use_sam)
            P = len(prompt)
            logged_tpr = len(reply) / max(1, len(rounds))
            print("%s%s  copy share prompt %.3f any %.3f  logged rounds %d (%.2f tok/round), rho %.3f (%s)" % (
                c["cell"], " (prompt %d tok not replayed: reply-only history)" % c["prompt_tokens"] if noprompt else "",
                cp, ca, len(rounds), logged_tpr, rho, src))
            res = {}
            for pol in ("mtp", "relay", "relay+sam", "cinf", "cinf+sam"):
                if pol.endswith("sam") and not use_sam:
                    continue
                vals = []
                for sd in range(a.seeds):
                    vals.append(replay(pol, s, P, reply, m4, ms, rounds, a, cost, random.Random(sd)))
                tok = sum(v[0] for v in vals)
                cst = sum(v[1] for v in vals)
                rd = sum(v[2] for v in vals)
                cr = sum(v[3] for v in vals)
                ct = sum(v[4] for v in vals)
                caa = sum(v[5] for v in vals)
                res[pol] = tok / cst
                rel = res[pol] / res["mtp"] - 1.0
                flag = "  SUSPECT (> +10%: check copy share)" if rel > 0.10 else ""
                print("   %-9s tok/round %.2f  copy rounds %5.1f%%  copied tok right %5.1f%%  tok/cost %+.1f%% vs mtp%s" % (
                    pol, tok / max(1, rd), 100.0 * cr / max(1, rd), 100.0 * caa / max(1, ct), 100.0 * rel, flag))
            if "relay" in res:
                for pol in ("relay+sam", "cinf", "cinf+sam"):
                    if pol in res:
                        print("   %-9s vs relay %+.1f%%" % (pol, 100.0 * (res[pol] / res["relay"] - 1.0)))


if __name__ == "__main__":
    main()
