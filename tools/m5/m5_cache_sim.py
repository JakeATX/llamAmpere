#!/usr/bin/env python3
"""Expert-cache hit-rate simulator for the NemoChonk files.

Input : the access sequence written by llama-m5-trace (<prefix>.seq), plus either a per-expert plan
        (llama-m5-plan output) or a hot fraction chosen from the trace's own decode counts.
Output: hit rate and expert bytes fetched per token, per cache size, for each file configuration.

Cache models (all count bytes, because hot and cold experts have different sizes):
  lru     one LRU over (layer, expert); every expert costs its tier's bytes; the experts of the token being
          served are not evicted by it. This is the simple model of the runtime's recency cache.
  oracle  the best STATIC selection (pin experts, never replace), exact for two expert sizes. It bounds every static
          cache; a recency policy can in principle beat it, so it is a reference line, not an upper bound on lru.
  live    the integrated runtime (src/llama-moe-cache.cpp, llama_moe_cache_layer_experts_bucket): hot AND cold buckets of a layer are
          both cacheable when both are in host RAM, each bucket its own cache group. Modelled as one byte-counting LRU over both buckets
          (same as 'lru'); the runtime's zero slots / staging / per-class details are not modelled.
  b2-legacy  HYPOTHETICAL baseline from the old B2 design: only the cold bucket is cached and the hot bucket must be fully resident.
          Reported as 'n/a' when the hot bytes alone exceed the cache. It is NOT what the integrated branch does; use 'live' for that.
Real runtime numbers (CRF classes, zero slots, staging) will differ a little; this ranks configurations and
sizes, it does not replace a run through the normal runtime.

  python3 -I m5_cache_sim.py --seq t.seq --cache-gib 4.6,6,14,17 \
      --config "3.4=mx4,aif25,0.41" --config "2.7A=aif25,aif25,0" --config "2.7B=mx4,ait2,0.206" --policies lru,oracle
  python3 -I m5_cache_sim.py --selftest
"""
import argparse, collections, os, struct, sys, tempfile

BITS = {"mx4": 4.25, "nv4": 4.5, "ait4": 4.125, "ait4m": 4.078125, "aif35": 3.5625, "ait3": 3.125, "ait3m": 3.078125,
        "aif25": 2.5625, "ait2": 2.125, "ait2m": 2.078125}
GIB = 1024 ** 3


def expert_bytes(tier, latent=768, ff=4096):
    if tier not in BITS:
        raise SystemExit("unknown tier '%s' (known: %s)" % (tier, ", ".join(sorted(BITS))))
    return 2 * latent * ff * BITS[tier] / 8.0


def read_seq(path, max_tokens=0, include_prefill=False):
    with open(path, "rb") as f:
        if f.read(8) != b"M5TRACE1":
            raise SystemExit("not an M5 trace file: %s" % path)
        hdr = f.read(12)
        if len(hdr) < 12:
            raise SystemExit("truncated trace header: %s" % path)
        n_layers, n_used, n_expert = struct.unpack("<III", hdr)
        if not (0 < n_layers <= 4096 and 0 < n_used <= 1024 and 0 < n_expert <= 65535):
            raise SystemExit("implausible trace header (layers %d, used %d, experts %d): %s" % (n_layers, n_used, n_expert, path))
        lb = f.read(4 * n_layers)
        if len(lb) < 4 * n_layers:
            raise SystemExit("truncated trace layer table: %s" % path)
        layers = list(struct.unpack("<%dI" % n_layers, lb))
        rec = 4 + 2 * n_layers * n_used
        out = []
        while True:
            b = f.read(rec)
            if len(b) == 0:
                break
            if len(b) < rec:
                raise SystemExit("truncated trace: a partial record (%d of %d bytes) at the end of %s; the trace is incomplete, re-run llama-m5-trace" % (len(b), rec, path))
            phase = b[0]
            if phase == 0 and not include_prefill:
                continue
            ids = struct.unpack("<%dH" % (n_layers * n_used), b[4:])
            out.append(ids)
            if max_tokens and len(out) >= max_tokens:
                break
    if not out:
        raise SystemExit("the trace %s has no decode tokens to simulate (use --include-prefill for a prefill-only trace)" % path)
    return dict(layers=layers, n_used=n_used, n_expert=n_expert, tokens=out)


def read_plan(path):
    hot = {}
    tiers = None
    with open(path) as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines):
        p = lines[i].split()
        if p and p[0] == "tiers":
            tiers = (p[1], p[2])
        elif p and p[0] == "layer":
            layer, n = int(p[1]), int(p[2])
            if i + 1 >= len(lines):
                raise SystemExit("plan %s: layer %d has no membership line (truncated)" % (path, layer))
            m = lines[i + 1].strip()
            if len(m) != n or set(m) - set("HC"):
                raise SystemExit("plan %s: layer %d membership must be exactly %d characters of H/C (got %d, bad chars %r)" %
                                 (path, layer, n, len(m), sorted(set(m) - set("HC"))))
            if layer in hot:
                raise SystemExit("plan %s lists layer %d twice" % (path, layer))
            hot[layer] = [c == "H" for c in m]
            i += 1
        i += 1
    return tiers, hot


def check_plan(name, plan_tiers, plan_hot, config, tr):
    """The simulator must simulate the plan it was given, not a quiet substitute."""
    ht, ct = config[0], config[1]
    if tuple(plan_tiers) != (ht, ct):
        raise SystemExit("config %s asks for tiers %s/%s but its plan file says %s/%s" % (name, ht, ct, plan_tiers[0], plan_tiers[1]))
    missing = [l for l in tr["layers"] if l not in plan_hot]
    if missing:
        raise SystemExit("config %s: the plan has no entry for traced layers %s" % (name, missing))
    for l in tr["layers"]:
        if len(plan_hot[l]) != tr["n_expert"]:
            raise SystemExit("config %s: plan layer %d has %d experts, the trace has %d" % (name, l, len(plan_hot[l]), tr["n_expert"]))


def decode_counts(tr):
    n_l, n_u, E = len(tr["layers"]), tr["n_used"], tr["n_expert"]
    cnt = [[0] * E for _ in range(n_l)]
    for ids in tr["tokens"]:
        for li in range(n_l):
            for k in range(n_u):
                cnt[li][ids[li * n_u + k]] += 1
    return cnt


def tier_map(tr, counts, hot_tier, cold_tier, plan, frac):
    """returns bytes[li][e] and is_hot[li][e]"""
    n_l, E = len(tr["layers"]), tr["n_expert"]
    bh, bc = expert_bytes(hot_tier), expert_bytes(cold_tier)
    is_hot = []
    for li in range(n_l):
        if plan is not None and tr["layers"][li] in plan:
            is_hot.append(list(plan[tr["layers"][li]]))
        else:
            n_hot = int(round(frac * E))
            order = sorted(range(E), key=lambda e: (-counts[li][e], e))
            h = [False] * E
            for e in order[:n_hot]:
                h[e] = True
            is_hot.append(h)
    return [[bh if is_hot[li][e] else bc for e in range(E)] for li in range(n_l)], is_hot


def sim_lru(tr, size, cap_bytes, keys_filter=None):
    n_l, n_u, E = len(tr["layers"]), tr["n_used"], tr["n_expert"]
    cache = collections.OrderedDict()
    used = 0.0
    hits = miss = 0
    miss_bytes = 0.0
    for ids in tr["tokens"]:
        protect = set()
        for li in range(n_l):
            for k in range(n_u):
                e = ids[li * n_u + k]
                key = li * E + e
                if keys_filter is not None and not keys_filter(li, e):
                    continue
                if key in cache:
                    cache.move_to_end(key)
                    hits += 1
                else:
                    miss += 1
                    b = size[li][e]
                    miss_bytes += b
                    if b <= cap_bytes:
                        while used + b > cap_bytes and cache:
                            for old in cache:               # oldest key not protected by this token
                                if old not in protect:
                                    used -= size[old // E][old % E]
                                    del cache[old]
                                    break
                            else:
                                break
                        if used + b <= cap_bytes:
                            cache[key] = True
                            used += b
                protect.add(key)
    return hits, miss, miss_bytes


def sim_oracle(tr, size, cap_bytes, counts, keys_filter=None):
    """Best STATIC selection (pinned, never replaced). Experts come in at most two sizes (hot tier, cold tier), so the
    optimum is exact: for every number a of pinned experts of the larger size (best a by count, prefix sums), fill the rest of
    the bytes with the best experts of the smaller size. More than two distinct sizes: refuse rather than approximate."""
    n_l, n_u, E = len(tr["layers"]), tr["n_used"], tr["n_expert"]
    groups = collections.defaultdict(list)       # size -> [(count, li, e)]
    for li in range(n_l):
        for e in range(E):
            if keys_filter is not None and not keys_filter(li, e):
                continue
            groups[size[li][e]].append((counts[li][e], li, e))
    sizes = sorted(groups, reverse=True)
    if len(sizes) > 2:
        raise SystemExit("oracle supports at most two expert sizes (hot + cold tier)")
    for sz in sizes:
        groups[sz].sort(key=lambda x: (-x[0], x[1], x[2]))
    pre = {}
    for sz in sizes:
        acc = [0]
        for c, _, _ in groups[sz]:
            acc.append(acc[-1] + c)
        pre[sz] = acc
    best = (-1, 0, 0)
    big = sizes[0] if sizes else 0
    small = sizes[1] if len(sizes) == 2 else None
    for a in range(0, len(groups[big]) + 1):
        left = cap_bytes - a * big
        if left < 0:
            break
        b = 0 if small is None else min(len(groups[small]), int(left // small))
        val = pre[big][a] + (pre[small][b] if small is not None else 0)
        if val > best[0]:
            best = (val, a, b)
    pinned = set()
    if sizes:
        for c, li, e in groups[big][:best[1]]:
            pinned.add(li * E + e)
        if small is not None:
            for c, li, e in groups[small][:best[2]]:
                pinned.add(li * E + e)
    hits = miss = 0
    miss_bytes = 0.0
    for ids in tr["tokens"]:
        for li in range(n_l):
            for k in range(n_u):
                e = ids[li * n_u + k]
                if keys_filter is not None and not keys_filter(li, e):
                    continue
                if li * E + e in pinned:
                    hits += 1
                else:
                    miss += 1
                    miss_bytes += size[li][e]
    return hits, miss, miss_bytes


def run(tr, configs, sizes_gib, policies, bw_gbs, plan_for):
    counts = decode_counts(tr)
    n_tok = max(1, len(tr["tokens"]))
    rows = []
    for name, (ht, ct, frac) in configs.items():
        plan = plan_for.get(name)
        size, is_hot = tier_map(tr, counts, ht, ct, plan, frac)
        total = sum(sum(r) for r in size)
        hot_total = sum(size[li][e] for li in range(len(size)) for e in range(len(size[0])) if is_hot[li][e])
        avg_bits = 8.0 * total / (2 * 768 * 4096 * len(size) * tr["n_expert"])
        for g in sizes_gib:
            cap = g * GIB
            for pol in policies:
                if pol in ("lru", "live"):
                    h, m, mb = sim_lru(tr, size, cap)
                elif pol == "oracle":
                    h, m, mb = sim_oracle(tr, size, cap, counts)
                elif pol == "b2-legacy":
                    if hot_total > cap:
                        rows.append((name, avg_bits, g, pol, None, None, None)); continue
                    h, m, mb = sim_lru(tr, size, cap - hot_total, keys_filter=lambda li, e, ih=is_hot: not ih[li][e])
                    h += sum(1 for ids in tr["tokens"] for li in range(len(size)) for k in range(tr["n_used"]) if is_hot[li][ids[li * tr["n_used"] + k]])
                elif pol == "b2":
                    raise SystemExit("policy 'b2' was renamed: 'live' models the integrated runtime (hot and cold both cached), 'b2-legacy' is the old hypothetical hot-resident baseline")
                else:
                    raise SystemExit("unknown policy " + pol)
                tot = h + m
                mb_tok = mb / n_tok
                rows.append((name, avg_bits, g, pol, h / tot if tot else 0.0, mb_tok / 1e6, mb_tok / (bw_gbs * 1e9) * 1e3))
    return rows, n_tok


def print_rows(rows, n_tok, bw_gbs):
    print("decode tokens simulated: %d | miss time at %.1f GB/s | all numbers are simulator output, not a runtime measurement" % (n_tok, bw_gbs))
    print("%-8s %8s %9s %-7s %9s %12s %12s" % ("config", "bits/w", "cache GiB", "policy", "hit rate", "MB miss/tok", "ms miss/tok"))
    for name, bits, g, pol, hr, mb, ms in rows:
        if hr is None:
            print("%-8s %8.3f %9.1f %-7s %9s %12s %12s" % (name, bits, g, pol, "n/a", "hot > cache", "-"))
        else:
            print("%-8s %8.3f %9.1f %-7s %9.4f %12.1f %12.2f" % (name, bits, g, pol, hr, mb, ms))


def selftest():
    import random
    rnd = random.Random(5)
    n_l, n_u, E, n_tok = 4, 10, 64, 1500
    layers = [1, 3, 5, 7]
    # skewed per-layer popularity
    weights = []
    for li in range(n_l):
        perm = list(range(E)); rnd.shuffle(perm)
        w = [0.0] * E
        for r, e in enumerate(perm): w[e] = 1.0 / (r + 1) ** 1.2
        weights.append(w)
    path = os.path.join(tempfile.mkdtemp(), "t.seq")
    with open(path, "wb") as f:
        f.write(b"M5TRACE1" + struct.pack("<III", n_l, n_u, E) + struct.pack("<%dI" % n_l, *layers))
        for t in range(n_tok):
            ids = []
            for li in range(n_l):
                chosen = set()
                while len(chosen) < n_u:
                    chosen.add(rnd.choices(range(E), weights[li])[0])
                ids += sorted(chosen)
            f.write(bytes([1, 0]) + struct.pack("<H", 0) + struct.pack("<%dH" % len(ids), *ids))
    tr = read_seq(path)
    assert len(tr["tokens"]) == n_tok and tr["layers"] == layers
    for t in ("mx4", "nv4", "ait4", "ait4m", "aif35", "ait3", "ait3m", "aif25", "ait2", "ait2m"):
        assert expert_bytes(t) > 0                      # every tier the encoder supports is known here
    try:
        check_plan("X", ("mx4", "aif25"), {1: [True] * E}, ("mx4", "aif25", 0.4), tr)
        raise AssertionError("a plan missing traced layers must be refused")
    except SystemExit:
        pass
    cfg = {"A": ("mx4", "aif25", 0.4), "B": ("aif25", "aif25", 0.0)}
    tot_gib = n_l * E * expert_bytes("mx4") / GIB
    rows, _ = run(tr, cfg, [0.0, tot_gib * 0.25, tot_gib * 0.5, tot_gib * 2], ["lru", "oracle", "b2-legacy", "live"], 25.0, {})
    d = {(r[0], r[2], r[3]): r for r in rows}
    sizes = sorted({r[2] for r in rows})
    for pol in ("lru", "oracle"):
        hr = [d[("A", g, pol)][4] for g in sizes]
        assert hr[0] == 0.0 and all(hr[i] <= hr[i + 1] + 1e-12 for i in range(len(hr) - 1)), (pol, hr)
        assert hr[-1] > 0.95, "cache bigger than the model must hit after warm-up: %s" % hr
    assert d[("A", sizes[2], "oracle")][4] >= d[("A", sizes[2], "lru")][4] - 0.02, "static oracle should be near or above lru on a skewed trace"
    assert d[("B", sizes[1], "lru")][4] >= d[("A", sizes[1], "lru")][4], "smaller experts (all 2.56 bit) fit more of them in the same bytes"
    assert d[("A", sizes[0], "b2-legacy")][4] is None and d[("A", sizes[3], "b2-legacy")][4] is not None, "b2-legacy is n/a when hot bytes exceed the cache"
    assert d[("A", sizes[1], "live")][4] == d[("A", sizes[1], "lru")][4], "live caches both buckets, like lru"
    try:
        run(tr, cfg, [1.0], ["b2"], 25.0, {})
        raise AssertionError("the old policy name b2 must be refused")
    except SystemExit:
        pass
    bad = os.path.join(tempfile.mkdtemp(), "bad.seq")
    with open(path, "rb") as fi, open(bad, "wb") as fo:
        fo.write(fi.read()[:-3])                           # truncated last record
    try:
        read_seq(bad)
        raise AssertionError("a truncated trace must be refused")
    except SystemExit:
        pass
    badplan = os.path.join(tempfile.mkdtemp(), "bad.m5plan")
    with open(badplan, "w") as fo:
        fo.write("M5PLAN 2\ntiers mx4 aif25\nlayer 1 4 2\nHHXC\n")
    try:
        read_plan(badplan)
        raise AssertionError("a membership string with a bad character must be refused")
    except SystemExit:
        pass
    # reviewer case: a big expert used 10x, two small ones used 9x each, room for exactly the two small ones: optimum = 18 hits
    tr2 = dict(layers=[0], n_used=1, n_expert=3, tokens=[(0,)] * 10 + [(1,)] * 9 + [(2,)] * 9)
    sz2 = [[3.0, 1.0, 1.0]]
    cn2 = [[10, 9, 9]]
    h, m, _ = sim_oracle(tr2, sz2, 2.0, cn2)
    assert h == 18, h
    print("m5_cache_sim self-test PASS (monotonic in size, oracle >= lru, warm cache hits >95%%, b2 n/a rule, smaller experts hit more): lru@25%%=%.3f oracle@25%%=%.3f" %
          (d[("A", sizes[1], "lru")][4], d[("A", sizes[1], "oracle")][4]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq")
    ap.add_argument("--cache-gib", default="4.6,6,14,17")
    ap.add_argument("--config", action="append", default=[], help='"name=hot_tier,cold_tier,hot_fraction[,plan_file]"')
    ap.add_argument("--policies", default="live,oracle")
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--include-prefill", action="store_true")
    ap.add_argument("--bw-gbs", type=float, default=25.0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    if not a.seq or not a.config:
        ap.error("--seq and at least one --config are required")
    tr = read_seq(a.seq, a.max_tokens, a.include_prefill)
    configs, plans = {}, {}
    for c in a.config:
        name, rest = c.split("=", 1)
        p = rest.split(",")
        configs[name] = (p[0], p[1], float(p[2]))
        if len(p) > 3:
            ptiers, phot = read_plan(p[3])
            check_plan(name, ptiers, phot, configs[name], tr)
            plans[name] = phot
    rows, n = run(tr, configs, [float(x) for x in a.cache_gib.split(",")], a.policies.split(","), a.bw_gbs, plans)
    print_rows(rows, n, a.bw_gbs)


if __name__ == "__main__":
    main()
