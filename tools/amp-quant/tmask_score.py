#!/usr/bin/env python3
"""Agent-token KLD: score llama-kld-depth CSVs on model-written positions only (EXTREV-MTOKLOSS).

Each input is ARM,DOMAIN,CSV[,MASK]:
    CSV   llama-kld-depth KLD_OUT file (columns pos,tok,kld,...; pos = logit position i, predicting token i+1)
    MASK  uint8 per input position, 1 = position i predicts a model-written token (llama-amp-tmask writes
          <prefix>.sNNNN.agent.u8). Without MASK every row counts as agent (use for files already scored with
          KLD_SCORE_MASK, e.g. nano_e21 traj/<dom>.u8 which selects the generated continuation).
Reports, per arm and domain: all-position mean KLD, agent-token mean KLD, context-position mean KLD, counts, and a
moving-block bootstrap 95% CI on the agent-token mean. With --ref ARM: the paired agent-token ratio arm/ref per
domain and pooled (equal domain weight), with a paired block-bootstrap CI (positions matched on (domain, file, pos)).

Stdlib only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from typing import Dict, List, Optional, Tuple


def load_rows(csv_path: str, mask_path: Optional[str]) -> List[Tuple[int, float, bool]]:
    mask = None
    if mask_path:
        with open(mask_path, "rb") as f:
            mask = f.read()
    out = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            pos = int(row["pos"])
            kld = float(row["kld"])
            if mask is not None and pos >= len(mask):
                raise SystemExit(f"{csv_path}: pos {pos} beyond mask length {len(mask)}")
            out.append((pos, kld, True if mask is None else bool(mask[pos])))
    return out


def mean(v: List[float]) -> float:
    return sum(v) / len(v) if v else float("nan")


def block_boot(n: int, stat, draws: int, block: int, seed: int) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    b = max(1, min(block, n))
    nb = max(1, n // b)
    vals = []
    for _ in range(draws):
        idx: List[int] = []
        for _ in range(nb):
            s = rng.randrange(0, n - b + 1)
            idx.extend(range(s, s + b))
        vals.append(stat(idx))
    vals.sort()
    return vals[int(0.025 * (draws - 1))], vals[int(0.975 * (draws - 1))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="ARM,DOMAIN,CSV[,MASK]")
    ap.add_argument("--ref", help="reference arm for paired agent-token ratios")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--block", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--json", help="write full results here")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.inputs:
        ap.error("no inputs")

    # data[arm][domain] = list of (file_idx, pos, kld, is_agent)
    data: Dict[str, Dict[str, List[Tuple[int, int, float, bool]]]] = {}
    for fi, spec in enumerate(a.inputs):
        parts = spec.split(",")
        if len(parts) not in (3, 4):
            ap.error(f"bad input spec '{spec}'")
        arm, dom, cp = parts[0], parts[1], parts[2]
        mp = parts[3] if len(parts) == 4 else None
        rows = load_rows(cp, mp)
        # file index is per (domain, csv basename order) so arms pair up when given in the same order
        data.setdefault(arm, {}).setdefault(dom, []).extend((fi, p, k, ag) for p, k, ag in rows)

    res: Dict[str, dict] = {}
    print(f"{'arm':<24} {'domain':<10} {'n_all':>7} {'kld_all':>9} {'n_agent':>7} {'kld_agent':>9} {'agent 95% CI':>21} {'kld_ctx':>9}")
    for arm, doms in data.items():
        res[arm] = {}
        for dom, rows in sorted(doms.items()):
            k_all = [r[2] for r in rows]
            k_ag = [r[2] for r in rows if r[3]]
            k_cx = [r[2] for r in rows if not r[3]]
            lo, hi = block_boot(len(k_ag), lambda idx: mean([k_ag[i] for i in idx]), a.draws, a.block, a.seed)
            res[arm][dom] = {"n_all": len(k_all), "kld_all": mean(k_all), "n_agent": len(k_ag), "kld_agent": mean(k_ag),
                             "agent_ci95": [lo, hi], "n_ctx": len(k_cx), "kld_ctx": mean(k_cx)}
            print(f"{arm:<24} {dom:<10} {len(k_all):>7} {mean(k_all):>9.5f} {len(k_ag):>7} {mean(k_ag):>9.5f} "
                  f"[{lo:>8.5f},{hi:>8.5f}] {mean(k_cx):>9.5f}")

    if a.ref:
        if a.ref not in data:
            ap.error(f"--ref arm '{a.ref}' not among inputs")
        print(f"\nPaired agent-token ratio vs {a.ref} (ratio < 1 = better than reference)")
        ref = data[a.ref]
        ref_keys = {}
        # pair by (domain, order of file within domain, pos)
        for dom, rows in ref.items():
            order = {f: i for i, f in enumerate(sorted({r[0] for r in rows}))}
            ref_keys[dom] = {(order[r[0]], r[1]): r[2] for r in rows if r[3]}
        for arm, doms in data.items():
            if arm == a.ref:
                continue
            per_dom = {}
            for dom, rows in sorted(doms.items()):
                if dom not in ref_keys:
                    continue
                order = {f: i for i, f in enumerate(sorted({r[0] for r in rows}))}
                pairs = [(r[2], ref_keys[dom][(order[r[0]], r[1])]) for r in rows
                         if r[3] and (order[r[0]], r[1]) in ref_keys[dom]]
                if not pairs:
                    continue
                per_dom[dom] = pairs
            if not per_dom:
                continue

            def ratio_of(pairs_by_dom: Dict[str, List[Tuple[float, float]]]) -> float:
                rs = [sum(p[0] for p in v) / max(1e-30, sum(p[1] for p in v)) for v in pairs_by_dom.values()]
                return sum(rs) / len(rs)

            out = {}
            for dom, pairs in per_dom.items():
                r = ratio_of({dom: pairs})
                lo, hi = block_boot(len(pairs), lambda idx, p=pairs: sum(p[i][0] for i in idx) / max(1e-30, sum(p[i][1] for i in idx)),
                                    a.draws, a.block, a.seed)
                out[dom] = {"n": len(pairs), "ratio": r, "ci95": [lo, hi]}
                print(f"  {arm:<22} {dom:<10} n={len(pairs):>6} ratio {r:.4f} [{lo:.4f},{hi:.4f}]")
            # pooled: equal weight per domain, joint bootstrap (same draw count per domain)
            rng = random.Random(a.seed)
            boots = []
            for _ in range(a.draws):
                pb = {}
                for dom, pairs in per_dom.items():
                    n = len(pairs)
                    b = max(1, min(a.block, n))
                    idx = []
                    for _ in range(max(1, n // b)):
                        s = rng.randrange(0, n - b + 1)
                        idx.extend(range(s, s + b))
                    pb[dom] = [pairs[i] for i in idx]
                boots.append(ratio_of(pb))
            boots.sort()
            pooled = ratio_of(per_dom)
            plo, phi = boots[int(0.025 * (a.draws - 1))], boots[int(0.975 * (a.draws - 1))]
            out["pooled"] = {"ratio": pooled, "ci95": [plo, phi], "domains": sorted(per_dom)}
            print(f"  {arm:<22} {'pooled':<10} {'':>8} ratio {pooled:.4f} [{plo:.4f},{phi:.4f}]")
            res.setdefault("_paired_vs_" + a.ref, {})[arm] = out

    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
    return 0


def selftest() -> int:
    import os
    import tempfile
    ok = True

    def check(c, m):
        nonlocal ok
        print(("ok   " if c else "FAIL ") + m)
        ok = ok and c

    with tempfile.TemporaryDirectory() as td:
        def write(name, klds):
            p = os.path.join(td, name)
            with open(p, "w") as f:
                f.write("pos,tok,kld\n")
                for i, k in enumerate(klds):
                    f.write(f"{i},0,{k}\n")
            return p
        n = 400
        mask = bytes([1 if (i // 10) % 2 == 1 else 0 for i in range(n)])
        mp = os.path.join(td, "m.u8")
        with open(mp, "wb") as f:
            f.write(mask)
        # arm A: context 0.01, agent 0.02; ref: context 0.01, agent 0.04
        a_csv = write("a.csv", [0.02 if mask[i] else 0.01 for i in range(n)])
        r_csv = write("r.csv", [0.04 if mask[i] else 0.01 for i in range(n)])
        rows = load_rows(a_csv, mp)
        ag = [k for _, k, m in rows if m]
        cx = [k for _, k, m in rows if not m]
        check(len(ag) == 200 and abs(mean(ag) - 0.02) < 1e-12 and abs(mean(cx) - 0.01) < 1e-12, "agent / context split by mask")
        rows_nm = load_rows(a_csv, None)
        check(all(m for _, _, m in rows_nm), "no mask = all rows agent")
        jp = os.path.join(td, "o.json")
        sys.argv = ["x", f"A,agentic,{a_csv},{mp}", f"R,agentic,{r_csv},{mp}", "--ref", "R", "--draws", "200", "--json", jp]
        main()
        with open(jp) as f:
            res = json.load(f)
        pr = res["_paired_vs_R"]["A"]
        check(abs(pr["agentic"]["ratio"] - 0.5) < 1e-9 and abs(pr["pooled"]["ratio"] - 0.5) < 1e-9, "paired agent-token ratio = 0.5")
        check(abs(res["A"]["agentic"]["kld_all"] - 0.015) < 1e-12, "all-position mean unchanged by masking")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
