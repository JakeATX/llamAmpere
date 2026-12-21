#!/usr/bin/env python3
# Offline replay tuner for LLAMA_SPEC_DGATE (per-depth stop and drop gates on the MTP running product, see
# common/speculative-dgate.h). No GPU, no model: it replays saved decode logs and predicts tokens per ms.
#
#   python3 scripts/spec-dgate-tune.py [options] LOG [LOG ...]
#
# Inputs (format detected per line, files may be mixed):
#   LLAMA_SPEC_DGATE_LOG lines:  <round> <n> <qmax_1> <qkept_1> ... <qmax_n> <qkept_n> <n_acc> [<cap>]
#   LLAMA_SPEC_TOKLOG lines:     R <slot> <task> <n_gen> <n_past> <t_us> <prev> <n_draft> <n_acc> <rescue> <path> | ...
#     (per draft position "d,q(d),q top-1,..."; consecutive t_us of one slot fit the round cost model)
# Collect logs with gates OFF (a gate that tripped in the run hides the slots it cut, so replay cannot undo it).
#
# Replay of one round under a gate config: the gates only shorten the round. kept' = gated length,
# accepted' = min(n_acc, kept'), tokens = accepted' + 1 (the target's own token), draft steps = kept' or kept' + 1
# (a drop gate pays the step it drops). Exact p/q verification makes acceptance of a prefix independent of the
# slots after it, so this is unbiased per round; it ignores feedback into the adaptive depth controller and the
# position shift of later rounds (estimate, confirm with an ABBA run).
#
# Cost model per round (ms): base + draft_ms * steps + verify_ms * (kept' + 1).
#   --cost A,B      round_ms = A + B * n_draft as measured with gates off (fit from TOKLOG timestamps when absent)
#   --draft-ms D    share of B that is the draft step (default B / 3, labelled estimate; also see --sens)
#
# Output: baseline tok/round + tok/ms, presets g7 / g7sd, the tuned config (coordinate descent on a train split),
# its predicted gain on the held-out split, and the LLAMA_SPEC_DGATE string to test.

import argparse
import math
import statistics
import sys

MAX_SLOT = 15
GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8]


class Cfg:
    def __init__(self, mode="kept"):
        self.mode = mode
        self.drop = [0.0] * (MAX_SLOT + 1)  # drop gate before keeping slot K (sK), K = 2..15
        self.stop = [0.0] * (MAX_SLOT + 1)  # stop gate after keeping slot K (stopK), K = 1..14
        self.droplast = 0.0

    def copy(self):
        c = Cfg(self.mode)
        c.drop = list(self.drop)
        c.stop = list(self.stop)
        c.droplast = self.droplast
        return c

    def drop_thr(self, k, is_last):
        if k < 2 or k > MAX_SLOT:
            return 0.0
        t = self.drop[k]
        return max(t, self.droplast) if is_last else t

    def stop_thr(self, k):
        if k < 1 or k >= MAX_SLOT:
            return 0.0
        return self.stop[k]

    def active(self):
        return self.droplast > 0 or any(self.drop) or any(self.stop)

    def env(self):
        if not self.active():
            return "off"
        parts = ["mode=" + self.mode]
        parts += ["s%d=%g" % (k, self.drop[k]) for k in range(2, MAX_SLOT + 1) if self.drop[k] > 0]
        parts += ["stop%d=%g" % (k, self.stop[k]) for k in range(1, MAX_SLOT) if self.stop[k] > 0]
        if self.droplast > 0:
            parts.append("droplast=%g" % self.droplast)
        return ",".join(parts)


def preset(name):
    c = Cfg("kept")
    if name == "g7":
        for k in (3, 4, 5):
            c.drop[k] = 0.25
        for k in (6, 7):
            c.drop[k] = 0.3
    elif name == "g7sd":
        c.mode = "top1"
        for k in (2, 3, 4):
            c.stop[k] = 0.25
        c.drop[5] = 0.3
        c.stop[5] = 0.3
        c.stop[6] = 0.3
        c.droplast = 0.4
    else:
        raise ValueError(name)
    return c


def replay_len(cfg, qmax, qkept, cap):
    """Same rule as common_spec_dgate_replay_len (common/speculative-dgate.h). Returns (kept, steps)."""
    n = len(qmax)
    if cap <= 0:
        cap = n
    prod = 1.0
    kept = 0
    steps = 0
    top1 = cfg.mode == "top1"
    for k in range(1, n + 1):
        steps += 1
        qm = qmax[k - 1]
        qk = qm if top1 else qkept[k - 1]
        if qm >= 0.0:
            thr = cfg.drop_thr(k, k == cap)
            if thr > 0.0 and prod * qm < thr:
                break
        kept = k
        if qk >= 0.0:
            prod *= qk
        if k < cap and k < n and qk >= 0.0:
            st = cfg.stop_thr(k)
            if st > 0.0 and prod < st:
                break
    return kept, steps


def selftest():
    fails = 0

    def check(c, msg):
        nonlocal fails
        if not c:
            print("FAIL", msg)
            fails += 1

    qm = [0.9, 0.5, 0.9, 0.9, 0.9, 0.9]
    qk = [0.8, 0.4, 0.9, 0.9, 0.9, 0.9]
    check(replay_len(Cfg(), qm, qk, 6) == (6, 6), "off")
    check(replay_len(preset("g7sd"), qm, qk, 6) == (5, 6), "g7sd cap6")
    check(replay_len(preset("g7sd"), qm, qk, 8) == (6, 6), "g7sd cap8")
    c = preset("g7sd")
    c.mode = "kept"
    check(replay_len(c, qm, qk, 6) == (4, 5), "g7sd kept")
    c = Cfg("kept")
    c.stop[2] = 0.5
    check(replay_len(c, qm, qk, 6) == (2, 2), "stop2")
    c = Cfg("top1")
    c.drop[2] = 0.5
    check(replay_len(c, qm, qk, 6) == (1, 2), "s2")
    c = Cfg("kept")
    c.drop[2] = 0.9
    c.stop[1] = 0.9
    c.droplast = 0.9
    check(replay_len(c, [-1.0] * 3, [-1.0] * 3, 3) == (3, 3), "unknown")
    g7 = preset("g7")
    check(g7.env() == "mode=kept,s3=0.25,s4=0.25,s5=0.25,s6=0.3,s7=0.3", "g7 env")
    check(preset("g7sd").env() == "mode=top1,s5=0.3,stop2=0.25,stop3=0.25,stop4=0.25,stop5=0.3,stop6=0.3,droplast=0.4",
          "g7sd env")
    # parse both formats
    rd = parse_line("7 2 0.500000 0.250000 1.000000 1.000000 1 7")
    check(rd is not None and rd["n_acc"] == 1 and rd["cap"] == 7 and rd["qkept"] == [0.25, 1.0], "dgate log line")
    rd = parse_line("5 1 0.750000 0.750000 0")
    check(rd is not None and rd["cap"] == -1 and rd["n_acc"] == 0, "dgate log line no cap")
    rd = parse_line("R 0 6 5 98816 54952610664 310 2 1 -1 p | 25,0.8701,0.9000,0.3861,2,0.8816,0.8816,0.9885 "
                    "198,1.0000,1.0000,0.0000,1,1.0000,1.0000,1.0000 | 25 198")
    check(rd is not None and rd["qkept"] == [0.8701, 1.0] and rd["qmax"] == [0.9, 1.0] and rd["n_acc"] == 1
          and rd["t_us"] == 54952610664 and rd["key"] == (0, 6), "toklog line")
    print("selftest:", "OK" if fails == 0 else "%d failure(s)" % fails)
    return fails == 0


def parse_line(line):
    t = line.split()
    if not t:
        return None
    if t[0] == "R":
        # LLAMA_SPEC_TOKLOG
        try:
            bar = t.index("|")
            head = t[:bar]
            slot, task, n_gen, n_past, t_us = (int(x) for x in head[1:6])
            n_draft, n_acc = int(head[7]), int(head[8])
            end = t.index("|", bar + 1) if "|" in t[bar + 1:] else len(t)
            pos = t[bar + 1:end]
        except (ValueError, IndexError):
            return None
        if n_draft <= 0 or len(pos) < n_draft:
            return None
        qmax, qkept = [], []
        for p in pos[:n_draft]:
            f = p.split(",")
            if len(f) < 3:
                return None
            qk, qm = float(f[1]), float(f[2])
            qmax.append(qm if qm >= 0 else -1.0)
            qkept.append(qk if qk >= 0 else -1.0)
        return {"qmax": qmax, "qkept": qkept, "n_acc": min(n_acc, n_draft), "cap": -1,
                "t_us": t_us, "key": (slot, task), "n_gen": n_gen, "n_acc_raw": n_acc}
    # LLAMA_SPEC_DGATE_LOG
    try:
        v = [float(x) for x in t]
    except ValueError:
        return None
    if len(v) < 5:
        return None
    n = int(v[1])
    if n <= 0 or v[1] != n:
        return None
    if len(v) == 3 + 2 * n:
        cap = -1
    elif len(v) == 4 + 2 * n:
        cap = int(v[-1])
    else:
        return None
    pairs = v[2:2 + 2 * n]
    n_acc = int(v[2 + 2 * n])
    return {"qmax": pairs[0::2], "qkept": pairs[1::2], "n_acc": min(n_acc, n), "cap": cap,
            "t_us": None, "key": None, "n_gen": None}


def load(paths):
    rounds = []
    bad = 0
    for path in paths:
        with open(path, "r", errors="replace") as f:
            for line in f:
                rd = parse_line(line)
                if rd is None:
                    if line.strip():
                        bad += 1
                    continue
                rd["file"] = path
                rounds.append(rd)
    return rounds, bad


def fit_cost(rounds):
    """Round time vs n_draft from consecutive TOKLOG lines of one slot+task (gates off). Returns (A, B, n) or None."""
    by_w = {}
    last = {}
    for rd in rounds:
        if rd["t_us"] is None:
            continue
        k = (rd["file"], rd["key"])
        prev = last.get(k)
        last[k] = rd
        if prev is None:
            continue
        # only back-to-back speculative rounds (no plain step or other request in between)
        if rd["n_gen"] - prev["n_gen"] != prev["n_acc_raw"] + 1:
            continue
        dt_ms = (rd["t_us"] - prev["t_us"]) / 1000.0
        # between two log lines: rd's draft steps + rd's verify (+ host work of prev); attribute to rd's width
        if dt_ms <= 0 or dt_ms > 1000:
            continue
        by_w.setdefault(len(rd["qmax"]), []).append(dt_ms)
    pts = [(w, statistics.median(v), len(v)) for w, v in sorted(by_w.items()) if len(v) >= 20]
    if len(pts) < 2:
        return None
    sw = sum(c for _, _, c in pts)
    mx = sum(w * c for w, _, c in pts) / sw
    my = sum(m * c for _, m, c in pts) / sw
    sxx = sum(c * (w - mx) ** 2 for w, _, c in pts)
    sxy = sum(c * (w - mx) * (m - my) for w, m, c in pts)
    if sxx <= 0:
        return None
    b = sxy / sxx
    a = my - b * mx
    return a, b, pts


class Model:
    def __init__(self, a, b, draft_ms):
        # measured: round(n) = a + b * n with steps = n, verify width = n + 1
        self.draft_ms = draft_ms
        self.verify_ms = b - draft_ms
        self.base = a - self.verify_ms

    def round_ms(self, steps, kept):
        return self.base + self.draft_ms * steps + self.verify_ms * (kept + 1)


def evaluate(cfg, rounds, model, stats=None):
    tok = 0
    ms = 0.0
    for rd in rounds:
        n = len(rd["qmax"])
        if cfg is None or not cfg.active():
            kept, steps = n, n
        else:
            kept, steps = replay_len(cfg, rd["qmax"], rd["qkept"], rd["cap"])
        acc = min(rd["n_acc"], kept)
        tok += acc + 1
        ms += model.round_ms(steps, kept)
        if stats is not None and kept < n:
            stats[kept] = stats.get(kept, 0) + 1
    return tok, ms


def tune(train, model, max_depth, passes, start):
    best = start.copy()
    t, m = evaluate(best, train, model)
    best_rate = t / m
    for _ in range(passes):
        improved = False
        for mode in ("kept", "top1"):
            if mode != best.mode:
                c = best.copy()
                c.mode = mode
                t, m = evaluate(c, train, model)
                if t / m > best_rate * (1 + 1e-6):
                    best, best_rate, improved = c, t / m, True
        knobs = [("stop", k) for k in range(1, max_depth)] + [("drop", k) for k in range(2, max_depth + 1)] + \
                [("droplast", 0)]
        for kind, k in knobs:
            for v in GRID:
                c = best.copy()
                if kind == "stop":
                    if c.stop[k] == v:
                        continue
                    c.stop[k] = v
                elif kind == "drop":
                    if c.drop[k] == v:
                        continue
                    c.drop[k] = v
                else:
                    if c.droplast == v:
                        continue
                    c.droplast = v
                t, m = evaluate(c, train, model)
                if t / m > best_rate * (1 + 1e-6):
                    best, best_rate, improved = c, t / m, True
        if not improved:
            break
    return best


def split(rounds):
    # stratified: alternate blocks of 64 consecutive rounds inside each file/task; even blocks train, odd held out
    # (a split by task puts whole prompt types on one side, e.g. a copy-heavy agentic task as the only held-out one)
    pos = {}
    tr, te = [], []
    for rd in rounds:
        k = (rd["file"], rd["key"])
        i = pos.get(k, 0)
        pos[k] = i + 1
        (tr if (i // 64) % 2 == 0 else te).append(rd)
    return tr, te, "alternate 64-round blocks per task (%d tasks/files)" % len(pos)


def report(name, cfg, rounds, model, base_rate):
    st = {}
    t, m = evaluate(cfg, rounds, model, st)
    n_r = max(1, len(rounds))
    rate = t / m
    gain = (rate / base_rate - 1) * 100 if base_rate > 0 else 0.0
    cut = sum(st.values())
    flag = "  (suspect, checking: > +10% from one gate change)" if gain > 10 else ""
    print("  %-8s tok/round %.3f  pred tok/s %7.2f  %+6.2f%%  rounds cut %5.1f%%%s" %
          (name, t / n_r, rate * 1000, gain, 100.0 * cut / n_r, flag))
    return rate


def main():
    ap = argparse.ArgumentParser(description=__doc__ if __doc__ else "LLAMA_SPEC_DGATE replay tuner")
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--cost", help="A,B: measured gates-off round ms = A + B * n_draft (default: fit from TOKLOG t_us)")
    ap.add_argument("--draft-ms", type=float, help="draft step ms (default B / 3, an estimate)")
    ap.add_argument("--max-depth", type=int, default=0, help="tune slots up to this depth (default: longest logged round)")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.logs:
        ap.error("no logs")

    rounds, bad = load(args.logs)
    if not rounds:
        sys.exit("no rounds parsed (%d unparsed lines)" % bad)
    n_known = sum(1 for rd in rounds if all(q >= 0 for q in rd["qmax"]))
    widths = {}
    for rd in rounds:
        widths[len(rd["qmax"])] = widths.get(len(rd["qmax"]), 0) + 1
    print("rounds %d (%d unparsed lines), with all q known %d (%.1f%%); width histogram %s" %
          (len(rounds), bad, n_known, 100.0 * n_known / len(rounds),
           " ".join("w%d:%d" % kv for kv in sorted(widths.items()))))
    n_drafted = sum(len(rd["qmax"]) for rd in rounds)
    n_acc = sum(rd["n_acc"] for rd in rounds)
    print("logged accept %.3f per drafted token, %.3f tok/round (accepted + 1)" %
          (n_acc / max(1, n_drafted), (n_acc + len(rounds)) / len(rounds)))
    rounds = [rd for rd in rounds if all(q >= 0 for q in rd["qmax"])] or rounds

    if args.cost:
        a, b = (float(x) for x in args.cost.split(","))
        src = "given"
    else:
        fit = fit_cost(rounds)
        if fit is None:
            sys.exit("no timing in the logs: pass --cost A,B (gates-off round ms = A + B * n_draft)")
        a, b, pts = fit
        src = "fit from TOKLOG t_us, median per width: " + " ".join("w%d=%.2fms(n%d)" % p for p in pts)
    if b <= 0:
        sys.exit("cost slope B=%.3f <= 0: wider rounds are not dearer in this log; gates cannot pay (check the log)" % b)
    draft_ms = args.draft_ms if args.draft_ms is not None else b / 3.0
    if not (0.0 <= draft_ms <= b):
        sys.exit("--draft-ms %.3f outside [0, B=%.3f]: the draft step cannot cost more than a whole extra position" %
                 (draft_ms, b))
    if a - (b - draft_ms) <= 0:
        sys.exit("cost model base %.3f ms <= 0 (A=%.3f too small for B=%.3f): check --cost / the log" %
                 (a - (b - draft_ms), a, b))
    print("cost model: round = %.2f + %.3f * n_draft ms (%s); draft step %.3f ms%s" %
          (a, b, src, draft_ms, "" if args.draft_ms is not None else " (estimate: B/3)"))

    max_depth = args.max_depth or max(widths)
    max_depth = max(2, min(max_depth, MAX_SLOT))
    train, test, how = split(rounds)
    print("split %s: train %d rounds, held-out %d rounds" % (how, len(train), len(test)))

    for dm in sorted({draft_ms, 0.0, b / 2.0}):
        model = Model(a, b, dm)
        if model.base <= 0:
            print("\n[sensitivity] draft step %.3f ms skipped: base %.3f ms <= 0" % (dm, model.base))
            continue
        best = tune(train, model, max_depth, args.passes, Cfg("kept"))
        best2 = tune(train, model, max_depth, args.passes, preset("g7sd"))
        if evaluate(best2, train, model)[0] / evaluate(best2, train, model)[1] > \
                evaluate(best, train, model)[0] / evaluate(best, train, model)[1]:
            best = best2
        tag = "MAIN" if dm == draft_ms else "sensitivity"
        print("\n[%s] draft step %.3f ms, verify %.3f ms/position, base %.2f ms" %
              (tag, dm, model.verify_ms, model.base))
        for part, rs in (("train", train), ("held-out", test), ("all", rounds)):
            if not rs:
                continue
            bt, bm = evaluate(None, rs, model)
            base_rate = bt / bm
            print(" %s (%d rounds):" % (part, len(rs)))
            report("off", Cfg(), rs, model, base_rate)
            report("g7", preset("g7"), rs, model, base_rate)
            report("g7sd", preset("g7sd"), rs, model, base_rate)
            report("tuned", best, rs, model, base_rate)
        print(" tuned LLAMA_SPEC_DGATE=%s" % best.env())
    print("\nPredictions are replay estimates (no depth-controller feedback); confirm with ABBA before any claim.")


if __name__ == "__main__":
    main()
