#!/usr/bin/env python3
"""Served-distribution calibration gate (randomized PIT), client side.

technique: randomized probability-integral transform (see common/pit.h).

What it does, in plain words
  The server (started with LLAMA_SERVER_PIT=1) reports, for every token it emits, a number u between 0 and 1 computed
  from the TARGET model's own probabilities at that position. If the server really samples from the model's
  distribution, those numbers are uniform: every tenth of [0,1] holds 10 % of them. A sampler that picks likely tokens
  too often (or too rarely) moves mass between the tenths. This script collects u values from real chat prompts at
  temperature 1, bins them, and tests that they are flat (chi-square and Kolmogorov-Smirnov), and tells you how far off
  they are in plain numbers.

Arms (each is one running server; start them yourself, one after the other, same model and card):
  spec-off : --spec-type none                                (plain decoding, the reference)
  spec-exact: --spec-type draft-mtp --no-spec-mb-mtp          (speculative decoding, exact acceptance)
  spec-mb  : --spec-type draft-mtp --spec-mb-mtp              (speculative decoding with mode-biased acceptance; this is
                                                               the shipped default for MTP models)
  All start with LLAMA_SERVER_PIT=1. `--print-arms` prints the full recipe.

Usage
  pit_calibration.py --arm spec-off=http://127.0.0.1:8080 --n-tokens 40000 --out /path/to/dir
  pit_calibration.py --arm spec-off=URL1 --arm spec-exact=URL2 --arm spec-mb=URL3     (several servers at once)
  pit_calibration.py --analyze-only /path/to/dir/pit_spec-off.json ...                (re-analyse saved runs)
  pit_calibration.py --selftest                                                       (stats code check, no server)

Notes
  * "mode-biased" (mb) is a different sampling rule, not an exact one. This gate measures how different. It is not a
    quality verdict: the numbers say how far the emitted tokens' distribution moves from the model's, nothing more.
  * Use neutral sampling (the default here: top-k 0, top-p 1, min-p 0, temperature 1, no penalties). With a truncating
    chain the gate tests against the filtered distribution; with penalties / grammar the server refuses to compute it.
  * One arm = a fixed number of u values chosen before looking (default 40,000), tokens from many prompts and seeds.
"""

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Explain how a hash map handles collisions, and compare separate chaining with open addressing. Give a short Python example of each.",
    "Write a Python function that parses an ISO 8601 timestamp without using external libraries, and explain the edge cases it handles.",
    "I have a Postgres table of 200 million rows and a query with ORDER BY created_at DESC LIMIT 50 that got slow. Walk me through how to diagnose and fix it.",
    "Summarise the main causes of the 2008 financial crisis for a first-year economics student, in about 400 words.",
    "Write a short story (about 500 words) about a lighthouse keeper who discovers that the light has been answering someone.",
    "What is the difference between a mutex and a semaphore? When would you choose one over the other? Include an example of a deadlock.",
    "Review this C function for bugs and explain each one:\n\nint sum_positive(int *a, int n) {\n    int s;\n    for (int i = 0; i <= n; i++) {\n        if (a[i] > 0) s += a[i];\n    }\n    return s;\n}",
    "Draft a polite but firm email to a landlord who has not fixed a broken heater for three weeks in winter, citing a reasonable deadline.",
    "Explain gradient descent to a high-school student using a hiking analogy, then say why the learning rate matters.",
    "Write a Rust program that reads lines from stdin and prints the ten most frequent words with their counts. Explain the ownership choices you made.",
    "Compare TCP and QUIC: what problems does QUIC solve, and what does it cost? Keep it concrete, with real header-of-line-blocking examples.",
    "A train leaves city A at 9:00 travelling at 80 km/h. Another leaves city B, 420 km away, at 10:00 travelling toward A at 100 km/h. When and where do they meet? Show the working.",
    "Give me a one-week meal plan for a vegetarian who trains four days a week, with a shopping list grouped by aisle.",
    "Describe, step by step, how public-key signatures work, and why signing a hash is safer than signing the raw message.",
    "Write a SQL schema for a small library system (books, copies, members, loans), then three queries: overdue loans, most borrowed authors, and members with more than five open loans.",
    "Explain the CAP theorem with an example of a real system that chooses availability and one that chooses consistency, and point out the common misunderstandings.",
    "Translate the following into natural French and then explain two idioms you had to adapt: 'It's raining cats and dogs, so let's call it a day and hit the sack.'",
    "Write a bash script that backs up a directory to a timestamped tar.gz, keeps only the newest seven backups, and logs to syslog. Explain each line.",
    "What are the main trade-offs between microservices and a modular monolith for a team of eight engineers? Give a recommendation and the conditions under which you would reverse it.",
    "Explain how a transformer language model produces the next token, from the input tokens to the sampled output, including what temperature does.",
    "Write a JavaScript debounce function with leading and trailing options, then show a test that proves it works.",
    "Summarise the plot of Hamlet in 200 words, then give three different readings of why Hamlet delays.",
    "I keep waking up at 3 am and cannot get back to sleep. What are the likely causes and which evidence-based changes should I try first?",
    "Implement an LRU cache in Go with O(1) get and put, and explain why a doubly linked list plus a map is the right structure.",
]

NEUTRAL = {
    "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "top_n_sigma": -1.0,
    "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    "dry_multiplier": 0.0, "xtc_probability": 0.0, "mirostat": 0,
}

ARM_RECIPES = {
    "spec-off":   "LLAMA_SERVER_PIT=1 llama-server -m MODEL <your usual flags> --spec-type none",
    "spec-exact": "LLAMA_SERVER_PIT=1 llama-server -m MODEL <your usual flags> --spec-type draft-mtp --no-spec-mb-mtp",
    "spec-mb":    "LLAMA_SERVER_PIT=1 llama-server -m MODEL <your usual flags> --spec-type draft-mtp --spec-mb-mtp",
}

# ------------------------------------------------------------------------------------------------ statistics

def _gammainc_q(a, x):
    """Regularised upper incomplete gamma Q(a, x) (series / continued fraction, Numerical-Recipes style)."""
    if x <= 0.0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(10000):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - gln) * h)


def chi2_sf(x, df):
    return _gammainc_q(df / 2.0, x / 2.0)


def ks_sf(lam):
    """Asymptotic Kolmogorov distribution survival function, lam = sqrt(n) * D."""
    if lam < 0.2:
        return 1.0
    s = 0.0
    for k in range(1, 200):
        t = 2.0 * (-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
        s += t
        if abs(t) < 1e-16:
            break
    return min(1.0, max(0.0, s))


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def norm_isf(p):
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm_sf(mid) > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analyse(u, bins=10, alpha=0.001):
    n = len(u)
    out = {"n": n, "bins": bins, "alpha": alpha}
    if n < bins * 5:
        out["error"] = "too few values (%d) for %d bins" % (n, bins)
        return out
    cnt = [0] * bins
    for x in u:
        cnt[min(int(x * bins), bins - 1)] += 1
    e = n / bins
    chi = sum((c - e) ** 2 / e for c in cnt)
    out["counts"] = cnt
    out["fractions"] = [c / n for c in cnt]
    out["chi2"] = chi
    out["chi2_df"] = bins - 1
    out["chi2_p"] = chi2_sf(chi, bins - 1)

    s = sorted(u)
    d = 0.0
    for i, x in enumerate(s):
        d = max(d, (i + 1) / n - x, x - i / n)
    out["ks_D"] = d
    out["ks_p"] = ks_sf(math.sqrt(n) * d)

    # per-bin binomial bounds, Bonferroni across bins (so a clean run has alpha chance of any bin outside)
    pb = 1.0 / bins
    z = norm_isf(alpha / (2.0 * bins))
    sd = math.sqrt(n * pb * (1.0 - pb))
    lo, hi = (n * pb - z * sd) / n, (n * pb + z * sd) / n
    out["bin_bounds"] = [lo, hi]
    out["bins_outside"] = [i for i, c in enumerate(cnt) if not (lo <= c / n <= hi)]
    out["max_bin_dev"] = max(abs(c / n - pb) for c in cnt)  # largest single-bin drift, as a fraction of all values

    # calibration error: total-variation distance between the binned u and uniform (0 = flat, 1 = all in one bin) and the
    # value a perfectly exact sampler gives at this n (so a number near the reference is "noise")
    tv = 0.5 * sum(abs(c / n - pb) for c in cnt)
    out["tv"] = tv
    out["tv_exact_ref"] = 0.5 * bins * math.sqrt(n * pb * (1 - pb)) * math.sqrt(2.0 / math.pi) / n
    out["mean_u"] = sum(u) / n
    out["mean_u_se"] = math.sqrt(1.0 / 12.0 / n)

    # smallest single-bin drift this n can see at 80 % power: (z_alpha + z_beta) * sd
    out["detectable_bin_drift"] = (norm_isf(alpha / 2.0) + 0.8416) * math.sqrt(pb * (1 - pb) / n)
    out["verdict"] = "PASS" if (out["chi2_p"] >= alpha and out["ks_p"] >= alpha and not out["bins_outside"]) else "DIFFERS"
    return out


def describe(name, res, counts=None):
    L = []
    if "error" in res:
        return ["%s: %s" % (name, res["error"])]
    pb = 1.0 / res["bins"]
    L.append("== %s: %d values in %d bins" % (name, res["n"], res["bins"]))
    L.append("   share per bin (flat would be %.1f %% each): %s" % (
        100 * pb, " ".join("%.2f" % (100 * f) for f in res["fractions"])))
    L.append("   chi-square %.1f on %d degrees of freedom, p = %.4g   |   Kolmogorov-Smirnov D = %.5f, p = %.4g" % (
        res["chi2"], res["chi2_df"], res["chi2_p"], res["ks_D"], res["ks_p"]))
    L.append("   calibration error (total-variation distance from flat): %.5f   (an exact sampler gives about %.5f at this n)" % (
        res["tv"], res["tv_exact_ref"]))
    L.append("   biggest single-bin drift: %.3f percentage points; this n can see a drift of about %.3f points (80 %% power, alpha %g)" % (
        100 * res["max_bin_dev"], 100 * res["detectable_bin_drift"], res["alpha"]))
    L.append("   mean u = %.4f (flat = 0.5000, one standard error %.4f)" % (res["mean_u"], res["mean_u_se"]))
    if res["bins_outside"]:
        L.append("   bins outside the binomial bounds [%.2f %%, %.2f %%]: %s" % (
            100 * res["bin_bounds"][0], 100 * res["bin_bounds"][1], ", ".join(str(i) for i in res["bins_outside"])))
    if res["verdict"] == "PASS":
        L.append("   RESULT: PASS. The emitted tokens are consistent with the model's own distribution at this sample size.")
    else:
        L.append("   RESULT: DIFFERS. The emitted tokens are not distributed as the model's own distribution (a measured difference; "
                 "it says how large, not whether the output is worse).")
    if counts:
        bad = {k: v for k, v in counts.items() if k != "ok" and v}
        if bad:
            L.append("   values the server could not give (excluded): " + ", ".join("%s=%d" % kv for kv in sorted(bad.items())))
    return L

# ------------------------------------------------------------------------------------------------ server I/O

def post(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def collect(arm, base, args):
    rng = random.Random(args.seed)
    prompts = PROMPTS
    if args.prompts:
        with open(args.prompts) as f:
            txt = f.read()
        try:
            prompts = [json.loads(l)["prompt"] if l.lstrip().startswith("{") else l for l in txt.splitlines() if l.strip()]
        except Exception:
            prompts = [p for p in txt.split("\n\n") if p.strip()]
    kw = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None
    u, counts, n_req, n_tok = [], {}, 0, 0
    t0 = time.time()
    note = None
    order = list(range(len(prompts)))
    while len(u) < args.n_tokens:
        i = order[n_req % len(order)]
        if n_req % len(order) == 0:
            rng.shuffle(order)
        payload = {
            "messages": [{"role": "user", "content": prompts[i]}],
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "seed": args.seed * 100003 + n_req,
            "pit": True,
            "cache_prompt": False,
            "stream": False,
        }
        if not args.server_sampling:
            payload.update(NEUTRAL)
        if kw:
            payload["chat_template_kwargs"] = kw
        try:
            resp = post(base.rstrip("/") + "/v1/chat/completions", payload, args.timeout)
        except (urllib.error.URLError, OSError) as e:
            sys.exit("%s: request failed: %s" % (arm, e))
        pit = resp.get("pit")
        if pit is None:
            sys.exit("%s: the response has no 'pit' object. Is this a build with the PIT gate?" % arm)
        note = pit.get("note")
        if not pit.get("enabled"):
            sys.exit("%s: the server did not compute PIT values: %s" % (arm, note))
        for k, v in pit["counts"].items():
            counts[k] = counts.get(k, 0) + v
        u.extend(x for x in pit["u"] if x is not None)
        n_tok += pit["n"]
        n_req += 1
        if n_req % 10 == 0:
            print("  %s: %d requests, %d generated tokens, %d usable u values (%.0f s)" % (
                arm, n_req, n_tok, len(u), time.time() - t0), file=sys.stderr)
    u = u[: args.n_tokens]
    return {"arm": arm, "url": base, "n_requests": n_req, "n_tokens": n_tok, "counts": counts, "note": note,
            "settings": {"temperature": args.temperature, "max_tokens": args.max_tokens,
                         "server_sampling": args.server_sampling, "seed": args.seed}, "u": u}

# ------------------------------------------------------------------------------------------------ main

def report(runs, args):
    lines = []
    results = {}
    for r in runs:
        res = analyse(r["u"], args.bins, args.alpha)
        results[r["arm"]] = res
        lines += describe(r["arm"], res, r.get("counts"))
        if r.get("note"):
            lines.append("   distribution tested against: " + r["note"])
        lines.append("")
    if len(runs) > 1:
        lines.append("== side by side (%d bins, alpha %g)" % (args.bins, args.alpha))
        lines.append("   %-12s %8s %10s %10s %10s %10s %s" % ("arm", "n", "chi2 p", "KS p", "TV error", "max bin", "result"))
        for r in runs:
            x = results[r["arm"]]
            if "error" in x:
                continue
            lines.append("   %-12s %8d %10.4g %10.4g %10.5f %9.3f%% %s" % (
                r["arm"], x["n"], x["chi2_p"], x["ks_p"], x["tv"], 100 * x["max_bin_dev"], x["verdict"]))
    print("\n".join(lines))
    return results


def selftest():
    rng = random.Random(1)
    u_ok = [rng.random() for _ in range(40000)]
    r = analyse(u_ok)
    assert r["verdict"] == "PASS", r
    # 10 % -> 12 % in one bin at 40,000 values is the case the gate is sized for: it must be caught
    u_bad = []
    while len(u_bad) < 40000:
        x = rng.random()
        if rng.random() < 0.022 and x >= 0.1:  # move ~2.2 % of the mass into bin 0
            x = rng.random() * 0.1
        u_bad.append(x)
    rb = analyse(u_bad)
    assert rb["verdict"] == "DIFFERS" and rb["max_bin_dev"] > 0.015, rb
    # known values: chi2 survival, KS survival
    assert abs(chi2_sf(16.919, 9) - 0.05) < 1e-3, chi2_sf(16.919, 9)
    assert abs(chi2_sf(27.877, 9) - 0.001) < 2e-4, chi2_sf(27.877, 9)
    assert abs(ks_sf(1.358) - 0.05) < 2e-3 and abs(ks_sf(1.949) - 0.001) < 3e-4
    # false-positive rate over 300 clean runs should be about alpha (0.001): allow up to 3
    fp = sum(analyse([rng.random() for _ in range(5000)])["verdict"] == "DIFFERS" for _ in range(300))
    assert fp <= 3, fp
    print("selftest OK: exact-like u passes (p=%.3f), 2.2%% bin shift is caught (max bin drift %.2f points, chi2 p=%.2g), "
          "false alarms %d/300" % (r["chi2_p"], 100 * rb["max_bin_dev"], rb["chi2_p"], fp))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=URL", help="an arm: a label and the server URL (repeatable)")
    ap.add_argument("--n-tokens", type=int, default=40000, help="usable u values per arm, fixed in advance (default 40000)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--server-sampling", action="store_true", help="do not send neutral sampling values; use the server's own sampler settings (only temperature is sent)")
    ap.add_argument("--chat-template-kwargs", default=None, help='JSON, e.g. \'{"enable_thinking": false}\'')
    ap.add_argument("--prompts", default=None, help="file: one prompt per line, or blank-line separated, or JSONL with a 'prompt' field")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default=None, help="directory for the raw u values (pit_<arm>.json)")
    ap.add_argument("--analyze-only", nargs="+", metavar="FILE", help="re-analyse saved pit_<arm>.json files")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--print-arms", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.print_arms:
        for k, v in ARM_RECIPES.items():
            print("%-11s %s" % (k, v))
        return
    runs = []
    if args.analyze_only:
        for f in args.analyze_only:
            with open(f) as fh:
                runs.append(json.load(fh))
    else:
        if not args.arm:
            ap.error("give at least one --arm NAME=URL (or --analyze-only / --selftest)")
        for a in args.arm:
            if "=" not in a:
                ap.error("--arm needs NAME=URL")
            name, url = a.split("=", 1)
            print("arm %s: collecting %d values from %s" % (name, args.n_tokens, url), file=sys.stderr)
            run = collect(name, url, args)
            runs.append(run)
            if args.out:
                os.makedirs(args.out, exist_ok=True)
                with open(os.path.join(args.out, "pit_%s.json" % name), "w") as fh:
                    json.dump(run, fh)
    report(runs, args)


if __name__ == "__main__":
    main()
