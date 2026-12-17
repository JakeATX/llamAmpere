#!/usr/bin/env python3
"""Reference (numpy-free) mirror of tools/amp-quant/amp_m5_alloc.cpp plus its self-test.

The C++ file is UNCOMPILED until the coordinator builds it; this mirror is what was actually run.
Run:  python3 -I tools/m5/m5_plan_ref.py            (self-test, ~1 s, no GPU, no model)
      python3 -I tools/m5/m5_plan_ref.py plan ...   (see --help) to plan from a trace + error table
"""
import itertools, json, random, sys


def plan_experts(layers, budget, bytes_hot, bytes_cold, step=32, min_hot=32, min_cold=32,
                 err_hot_default=0.0, err_cold_default=1.0):
    """layers: list of dict(layer, usage[E], sens, err_hot[E]|None, err_cold[E]|None). Returns dict."""
    assert bytes_hot > bytes_cold > 0 and step >= 1 and min_hot >= 1 and min_cold >= 1
    delta = bytes_hot - bytes_cold

    def eh(L, e): return err_hot_default if not L.get("err_hot") else max(0.0, L["err_hot"][e])
    def ec(L, e): return err_cold_default if not L.get("err_cold") else max(0.0, L["err_cold"][e])
    def gain(L, e):
        return max(0.0, L["usage"][e]) * L["sens"] * (ec(L, e) - eh(L, e))  # SIGNED

    W = []
    base = init_extra = max_extra = 0
    for L in layers:
        E = len(L["usage"])
        min_steps = -(-min_hot // step)
        max_steps = (E - min_cold) // step
        if min_steps > max_steps:
            raise ValueError("layer %s cannot keep both groups" % L["layer"])
        g = [gain(L, e) for e in range(E)]
        order = sorted(range(E), key=lambda e: (-g[e], e))
        sg = [sum(g[order[s * step + k]] for k in range(step)) for s in range(max_steps)]
        W.append(dict(order=order, sg=sg, min_steps=min_steps, max_steps=max_steps, taken=0))
        base += E * bytes_cold
        init_extra += min_steps * step * delta
        max_extra += max_steps * step * delta
    if budget < base + init_extra:
        raise ValueError("budget below floor")
    cand = [(W[i]["sg"][s], i, s) for i in range(len(layers)) for s in range(W[i]["min_steps"], W[i]["max_steps"]) if W[i]["sg"][s] > 0]
    cand.sort(key=lambda c: (-c[0], c[1], c[2]))
    room = budget - base - init_extra
    n_take = len(cand) if room >= max_extra - init_extra else min(len(cand), room // (step * delta))
    for c in cand[:n_take]:
        W[c[1]]["taken"] += 1
    out_layers, total_bytes, loss = [], 0, 0.0
    for i, L in enumerate(layers):
        E = len(L["usage"])
        n_hot = (W[i]["min_steps"] + W[i]["taken"]) * step
        hot = set(W[i]["order"][:n_hot])
        l_loss = sum(max(0.0, L["usage"][e]) * L["sens"] * (eh(L, e) if e in hot else ec(L, e)) for e in range(E))
        out_layers.append(dict(layer=L["layer"], n_expert=E, n_hot=n_hot, is_hot=[1 if e in hot else 0 for e in range(E)], loss=l_loss))
        total_bytes += n_hot * bytes_hot + (E - n_hot) * bytes_cold
        loss += l_loss
    return dict(layers=out_layers, bytes=total_bytes, loss=loss, budget=budget)


def plan_whole_layer(layers, budget, bytes_hot, bytes_cold, err_hot_default=0.0, err_cold_default=1.0):
    delta = bytes_hot - bytes_cold
    def eh(L, e): return err_hot_default if not L.get("err_hot") else max(0.0, L["err_hot"][e])
    def ec(L, e): return err_cold_default if not L.get("err_cold") else max(0.0, L["err_cold"][e])
    gains = [sum(max(0.0, L["usage"][e]) * L["sens"] * (ec(L, e) - eh(L, e)) for e in range(len(L["usage"]))) for L in layers]
    base = sum(len(L["usage"]) * bytes_cold for L in layers)
    room = budget - base
    order = sorted(range(len(layers)), key=lambda i: (-gains[i] / (len(layers[i]["usage"]) * delta), i))
    hot = [0] * len(layers)
    for i in order:
        cost = len(layers[i]["usage"]) * delta
        if gains[i] > 0 and cost <= room:
            hot[i] = 1; room -= cost
    loss = 0.0; total = 0
    for i, L in enumerate(layers):
        E = len(L["usage"])
        for e in range(E):
            loss += max(0.0, L["usage"][e]) * L["sens"] * (eh(L, e) if hot[i] else ec(L, e))
        total += E * (bytes_hot if hot[i] else bytes_cold)
    return dict(bytes=total, loss=loss, hot_layers=sum(hot))


def _synthetic(seed, n_layers=28, E=512, zipf=1.1):
    rnd = random.Random(seed)
    layers = []
    for l in range(n_layers):
        # skew differs by layer: some layers are flat, some peaked (this is what whole-layer cannot exploit)
        a = zipf * (0.4 + 1.6 * rnd.random())
        perm = list(range(E)); rnd.shuffle(perm)
        usage = [0.0] * E
        for rank, e in enumerate(perm):
            usage[e] = 1e6 / (rank + 1) ** a
        err_c = [0.8 + 0.4 * rnd.random() for _ in range(E)]
        err_h = [0.0] * E
        layers.append(dict(layer=l, usage=usage, sens=0.5 + rnd.random(), err_hot=err_h, err_cold=err_c))
    return layers


def selftest():
    # Nano: per-expert bytes at 768x4096 + 4096x768
    w = 768 * 4096 * 2
    b_hot, b_cold = int(w * 4.25 / 8), int(w * 2.5625 / 8)
    layers = _synthetic(1)
    E = 512
    # 3.4 bpw file: experts average 3.26 bits -> hot share ~41%
    budget = int(28 * E * w * 3.26 / 8)
    p = plan_experts(layers, budget, b_hot, b_cold)
    assert p["bytes"] <= budget and budget - p["bytes"] < 32 * (b_hot - b_cold), (p["bytes"], budget)
    assert all(0 < L["n_hot"] < L["n_expert"] for L in p["layers"]), "every layer keeps both groups"
    assert all(L["n_hot"] % 32 == 0 for L in p["layers"])
    n_hot = [L["n_hot"] for L in p["layers"]]
    assert len(set(n_hot)) > 1, "hot count must vary between layers: %s" % n_hot
    wl = plan_whole_layer(layers, budget, b_hot, b_cold)
    assert wl["bytes"] <= budget
    assert p["loss"] < wl["loss"], (p["loss"], wl["loss"])
    p2 = plan_experts(layers, budget, b_hot, b_cold)
    assert p == p2, "deterministic"
    # slot equality: all hot experts of any layer cost the same bytes by construction (bytes_hot per expert)
    # 2.7 bpw: experts average 2.55 bits is below all-2.56; the split arm uses 4.25 hot / 2.125 cold (AIT2_U)
    b_cold2 = int(w * 2.125 / 8)
    budget27 = int(28 * E * w * 2.5625 / 8)
    p27 = plan_experts(layers, budget27, b_hot, b_cold2)
    assert p27["bytes"] <= budget27 and all(0 < L["n_hot"] < E for L in p27["layers"])
    hot_share = sum(L["n_hot"] for L in p27["layers"]) / (28 * E)
    assert 0.15 < hot_share < 0.25, hot_share  # ~20.6% by arithmetic
    # exact optimality of the step-quantised plan on tiny instances (exhaustive search)
    rnd = random.Random(7)
    for trial in range(20):
        nl, Et, st = 3, 8, 2
        ls = []
        for l in range(nl):
            ls.append(dict(layer=l, usage=[rnd.random() ** 3 * 100 for _ in range(Et)], sens=0.5 + rnd.random(),
                           err_hot=[rnd.random() * (0.2 if trial < 10 else 1.6) for _ in range(Et)], err_cold=[0.5 + rnd.random() for _ in range(Et)]))  # trials 10+: hot is often WORSE (negative gain)
        bh, bc = 10, 4
        budget_t = nl * Et * bc + nl * st * (bh - bc) + rnd.randint(0, nl * (Et // st - 2)) * st * (bh - bc) + rnd.randint(0, st * (bh - bc) - 1)
        pt = plan_experts(ls, budget_t, bh, bc, step=st, min_hot=st, min_cold=st)
        best = None
        # enumerate (the plan may use FEWER bytes than the budget when the next step does not help) hot counts per layer (multiples of step, within min/max) and choose best experts inside each layer
        def layer_loss(L, k):
            def eh(e): return L["err_hot"][e]; 
            gains = sorted(range(Et), key=lambda e: -(L["usage"][e] * L["sens"] * (L["err_cold"][e] - L["err_hot"][e])))
            hot = set(gains[:k])
            return sum(L["usage"][e] * L["sens"] * (L["err_hot"][e] if e in hot else L["err_cold"][e]) for e in range(Et))
        for ks in itertools.product(range(st, Et - st + 1, st), repeat=nl):
            by = sum(k * bh + (Et - k) * bc for k in ks)
            if by > budget_t:
                continue
            lo = sum(layer_loss(ls[i], ks[i]) for i in range(nl))
            if best is None or lo < best - 1e-12:
                best = lo
        assert best is not None and abs(pt["loss"] - best) < 1e-9 * max(1.0, best), (trial, pt["loss"], best)
    # reviewer case: three equally used experts, hot is worse for expert 0, budget allows two hot; the optimum keeps only expert 2 hot
    L3 = [dict(layer=0, usage=[1, 1, 1], sens=1.0, err_hot=[0.90, 0.02, 0.0], err_cold=[0.01, 0.01, 0.10])]
    p3 = plan_experts(L3, budget=3 * 4 + 2 * 6, bytes_hot=10, bytes_cold=4, step=1, min_hot=1, min_cold=1)
    assert p3["layers"][0]["is_hot"] == [0, 0, 1] and abs(p3["loss"] - 0.02) < 1e-12, p3
    print("m5_plan_ref self-test PASS: budget, both-groups, varying hot counts %s..%s, beats whole-layer (%.4g < %.4g, %.1f%% lower), deterministic, exhaustive optimum x20, 2.7 split hot share %.3f"
          % (min(n_hot), max(n_hot), p["loss"], wl["loss"], 100 * (1 - p["loss"] / wl["loss"]), hot_share))


if __name__ == "__main__":
    selftest()
