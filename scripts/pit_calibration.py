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

What a PASS does and does not prove
  * PASS: at this number of values no bin moved by more than about the printed detectable drift, and the u values look flat.
    At 40,000 values the gate sees a single bin moving by ~0.7 percentage points; a sampler that replaces ~1 % of tokens
    with the likeliest token is caught at most about 1 time in 5 (often not at all), ~3 % almost always. So a PASS bounds the affected share of
    tokens to roughly 1-2 %. It does NOT show the sampler is exact, and it says nothing about quality.
  * The reference is the server's own verify row (the logits the sampler used). The gate therefore tests the sampling and
    acceptance pipeline given the rows. It cannot see a wrong row (a kernel/numerics bug in the verify batch). Use
    --rowcheck-ref (below) to compare the arm's per-token probabilities against a plain-decode (spec-off) server.
  * Next to every result the server's own count of mode-biased kept tokens is printed (pit.verify.mb_kept_tokens), so a
    PASS can be read against how many tokens mb actually touched.
  * Tokens after a forced think-block close are excluded by the server, and this client sends reasoning_answer_reserve = 0
    so no close is forced. An arm with more than --max-nonok (default 0.5 %) values that are not ok is INVALID (not a result).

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

# the server's answer reserve force-closes a think block after ~256 tokens; tokens after that are forced, not drawn
NO_FORCED_CLOSE = {"reasoning_answer_reserve": 0}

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
    # (same Bonferroni z as the bin rule above, so this is the drift the bin rule can see)
    out["detectable_bin_drift"] = (z + 0.8416) * math.sqrt(pb * (1 - pb) / n)
    out["verdict"] = "PASS" if (out["chi2_p"] >= alpha and out["ks_p"] >= alpha and not out["bins_outside"]) else "DIFFERS"
    return out


def describe(name, res, counts=None, extra=None):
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
    L.append("   power at this n: a sampler that swaps ~1 % of tokens for the likeliest one is caught at most about 1 time in 5 (often not at all), ~3 % almost always "
             "(simulated). A PASS bounds the affected share to roughly 1-2 %; it does not prove exactness.")
    if counts:
        bad = {k: v for k, v in counts.items() if k != "ok" and v}
        if bad:
            L.append("   values the server could not give (excluded): " + ", ".join("%s=%d" % kv for kv in sorted(bad.items())))
    if extra:
        L += extra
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
    if args.no_think and kw is None:
        kw = {"enable_thinking": False}
    u, counts, n_req, n_tok = [], {}, 0, 0
    verify = {"mb_on": False, "pq_positions": 0, "mb_kept_tokens": 0, "extra_accepted": 0}
    rows = {"cpu_full": 0, "gpu_topk": 0}
    t0 = time.time()
    note = None
    order = list(range(len(prompts)))
    while len(u) < args.n_tokens:
        if n_req % len(order) == 0:
            rng.shuffle(order)
        i = order[n_req % len(order)]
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
        payload.update(NO_FORCED_CLOSE)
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
        vv = pit.get("verify", {})
        verify["mb_on"] = verify["mb_on"] or bool(vv.get("mb_on"))
        for k in ("pq_positions", "mb_kept_tokens", "extra_accepted"):
            verify[k] += int(vv.get(k, 0))
        for k in rows:
            rows[k] += int(pit.get("rows", {}).get(k, 0))
        n_tok += pit["n"]
        n_req += 1
        # stop early when the arm is not producing values: without this an arm with ok == 0 never fills u and loops forever.
        # The check after the loop then marks the arm invalid with the per-status counts.
        if n_req >= 10 and n_tok and (n_tok - counts.get("ok", 0)) / n_tok > args.max_nonok:
            print("  %s: stopping after %d requests: %d of %d tokens have no usable value (above --max-nonok)" % (
                arm, n_req, n_tok - counts.get("ok", 0), n_tok), file=sys.stderr)
            break
        if n_req % 10 == 0:
            print("  %s: %d requests, %d generated tokens, %d usable u values (%.0f s)" % (
                arm, n_req, n_tok, len(u), time.time() - t0), file=sys.stderr)
    u = u[: args.n_tokens]
    run = {"arm": arm, "url": base, "n_requests": n_req, "n_tokens": n_tok, "counts": counts, "note": note,
           "verify": verify, "rows": rows,
            "settings": {"temperature": args.temperature, "max_tokens": args.max_tokens,
                         "server_sampling": args.server_sampling, "seed": args.seed}, "u": u}
    bad = n_tok - counts.get("ok", 0)
    if n_tok and bad / n_tok > args.max_nonok:
        run["invalid"] = ("%d of %d generated tokens (%.2f %%) have no usable value (%s); above --max-nonok %.2f %%, so this arm did not test the path"
                          % (bad, n_tok, 100.0 * bad / n_tok, ", ".join("%s=%d" % kv for kv in sorted(counts.items()) if kv[0] != "ok" and kv[1]),
                             100.0 * args.max_nonok))
    if counts.get("out_of_support", 0):
        run.setdefault("flags", []).append("out_of_support=%d: tokens the sampled distribution gives probability 0 (a finding by itself)" % counts["out_of_support"])
    return run

# ------------------------------------------------------------------------------------------------ row cross-check

def rowcheck(arm, url, ref, args):
    """Compare the arm's per-token probabilities with a reference server's, for the same tokens at the same positions.

    1. draw a few fresh requests from the arm (native /completion, prompt = token ids) and keep tokens + the arm's own p;
    2. for a random sample of positions, ask the reference server for the next-token distribution after prompt + tokens[:j]
       (n_predict 1, n_probs = 256, cache on, so each step is one token) and read p of the arm's token;
    3. return |ln(p_arm / p_ref)| statistics and the reference-row PIT of the same tokens.
    The reference row is a PROMPT-PROCESSING row (a 1-token suffix after the cached prefix), not a decode row and not a verify
    row, so a gap has a noise floor of its own: run this on the spec-off arm first and judge the spec arms against that floor.
    Needs temperature 1. With --rowcheck-top-k K the arm samples with top-k K (so a spec arm takes the GPU top-K candidate rows that are
    gated) and the reference probabilities are renormalised over their top K (K <= 256); with K = 0 the sampling is neutral (full rows)."""
    if abs(args.temperature - 1.0) > 1e-9:
        sys.exit("--rowcheck-ref needs --temperature 1 (the reference probabilities are the raw softmax)")
    K = args.rowcheck_top_k
    if K < 0 or K > 256:
        sys.exit("--rowcheck-top-k must be 0 (neutral) or 1..256")
    rng = random.Random(args.seed + 17)
    seqs, rows = [], {"cpu_full": 0, "gpu_topk": 0}
    for r in range(args.rowcheck_requests):
        pr = PROMPTS[(r * 7 + args.seed) % len(PROMPTS)]
        tmpl = post(url.rstrip("/") + "/apply-template", {"messages": [{"role": "user", "content": pr}]}, args.timeout)["prompt"]
        ptoks = post(url.rstrip("/") + "/tokenize", {"content": tmpl, "add_special": False, "parse_special": True}, args.timeout)["tokens"]
        body = {"prompt": ptoks, "n_predict": 256, "temperature": args.temperature, "seed": args.seed * 7919 + r, "pit": True,
                "return_tokens": True, "cache_prompt": False}
        body.update(NEUTRAL)
        if K:
            body["top_k"] = K
        body.update(NO_FORCED_CLOSE)
        resp = post(url.rstrip("/") + "/completion", body, args.timeout)
        pit = resp.get("pit") or {}
        if not pit.get("enabled"):
            return {"arm": arm, "error": "the arm server did not compute PIT values (%s)" % pit.get("note")}
        for k in rows:
            rows[k] += int(pit.get("rows", {}).get(k, 0))
        seqs.append((ptoks, resp["tokens"], pit["p"]))
    positions, n_missing = [], 0
    for i, (_, t, p) in enumerate(seqs):
        for j in range(min(len(t), len(p))):
            if p[j] is None:
                n_missing += 1  # no usable arm value (forced / no_logits / out_of_support): counted and reported, never silently dropped
            else:
                positions.append((i, j))
    rng.shuffle(positions)
    positions = sorted(positions[: args.rowcheck_n])
    gaps, u_ref, n_unlisted, n_notin_topk = [], [], 0, 0
    for (i, j) in positions:
        ptoks, toks, ps = seqs[i]
        body = {"prompt": ptoks + toks[:j], "n_predict": 1, "n_probs": 256, "temperature": 1.0, "cache_prompt": True,
                "post_sampling_probs": False}
        body.update(NEUTRAL)
        body["top_k"] = 0
        resp = post(ref.rstrip("/") + "/completion", body, args.timeout)
        tops = resp["completion_probabilities"][0]["top_logprobs"]
        t = toks[j]
        probs = [(e["id"], math.exp(e["logprob"])) for e in tops]
        if K:  # the arm's chain is top-k K at temperature 1: its p is the reference softmax renormalised over the top K
            probs = probs[:K]
            z = sum(pp for _, pp in probs)
            probs = [(tid, pp / z) for tid, pp in probs]
        hit = [pp for (tid, pp) in probs if tid == t]
        if hit:
            p_ref = hit[0]
            c = sum(pp for (tid, pp) in probs if pp > p_ref or (pp == p_ref and tid < t))
            u_ref.append(min(c + rng.random() * p_ref, 1.0 - 1e-12))
            gaps.append(abs(math.log(ps[j] / p_ref)))
        elif K:
            n_notin_topk += 1  # the arm emitted a token outside its own top-K: not skipped silently, reported
        else:
            # below the listed tokens (outside the reference's top 256): u is uniform on [listed mass, 1) given that event, exactly,
            # whatever the listed mass is, so this is substituted for every such token and none is dropped
            s_top = sum(pp for _, pp in probs)
            u_ref.append(s_top + rng.random() * (1.0 - s_top))
            n_unlisted += 1
    if not gaps:
        return {"arm": arm, "error": "no usable positions"}
    gaps.sort()
    q = lambda f: gaps[min(len(gaps) - 1, int(f * len(gaps)))]
    out = {"arm": arm, "n": len(gaps), "median": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": gaps[-1], "top_k": K,
           "rows": rows, "n_missing": n_missing, "n_unlisted": n_unlisted, "n_notin_topk": n_notin_topk, "ref": ref}
    if len(u_ref) >= 100:
        a = analyse(u_ref, 10, args.alpha)
        out["ref_pit"] = {"n": a["n"], "chi2_p": a["chi2_p"], "ks_p": a["ks_p"]}
    return out


def rowcheck_lines(rc, floor, args):
    if rc is None:
        return []
    if rc.get("error"):
        return ["   -- row cross-check: skipped: %s" % rc["error"]]
    L = ["   -- row cross-check vs %s: %d positions; reference = PROMPT-PROCESSING rows (prompt+prefix, 1-token suffix), not decode or verify rows, "
         "so it has a noise floor of its own" % (rc["ref"], rc["n"])]
    L.append("      arm rows used: %d full-vocabulary, %d GPU top-K candidate (--rowcheck-top-k %d: %s)" % (
        rc["rows"]["cpu_full"], rc["rows"]["gpu_topk"], rc["top_k"],
        "neutral sampling, so full rows; the gated GPU top-K rows are NOT what this checked" if not rc["top_k"] else
        ("top-k sampling, GPU top-K candidate rows checked" if rc["rows"]["gpu_topk"] else
         "top-k sampling, but this arm read no GPU top-K rows (it did not take that path): the gated rows were NOT checked")))
    line = "      |ln(p_arm / p_ref)|: median %.4f, 90th pct %.4f, 99th pct %.4f, max %.4f" % (rc["median"], rc["p90"], rc["p99"], rc["max"])
    tol, how = None, ""
    if args.rowcheck_tol is not None:
        tol, how = args.rowcheck_tol, "explicit --rowcheck-tol"
    elif floor is not None and rc["arm"] != floor["arm"]:
        tol, how = args.rowcheck_floor_factor * floor["p99"] + 0.001, "%.2f x the %s floor 99th pct %.4f, plus 0.001 absolute (factor and slack are informal choices, not measured)" % (
            args.rowcheck_floor_factor, floor["arm"], floor["p99"])
    if rc["arm"] == (floor or {}).get("arm") and args.rowcheck_tol is None:
        line += "   <- this is the NOISE FLOOR (plain decode vs prompt-processing rows)"
    elif tol is not None:
        line += "   %s (tolerance %.4f on the 99th pct = %s)" % (
            "MATCHES the spec-off floor" if rc["p99"] <= tol else "DIFFERS from the spec-off floor", tol, how)
    else:
        line += "   (no verdict: run the spec-off arm with --rowcheck-ref first to get the noise floor, or pass --rowcheck-tol)"
    L.append(line)
    if rc.get("ref_pit"):
        r = rc["ref_pit"]
        L.append("      PIT of the same tokens against the reference rows: chi-square p = %.3g, KS p = %.3g, n = %d%s" % (
            r["chi2_p"], r["ks_p"], r["n"], " (small n: only a gross difference shows)" if r["n"] < 5000 else ""))
    notes = []
    if rc["n_unlisted"]:
        notes.append("%d tokens outside the reference's top 256 scored with u uniform on [listed mass, 1) (exact, none dropped)" % rc["n_unlisted"])
    if rc["n_notin_topk"]:
        notes.append("%d tokens outside the arm's own top-K (anomaly)" % rc["n_notin_topk"])
    if rc["n_missing"]:
        notes.append("%d arm tokens had no usable value (counted, not scored)" % rc["n_missing"])
    if notes:
        L.append("      " + "; ".join(notes))
    return L

# ------------------------------------------------------------------------------------------------ main

def report(runs, args):
    lines = []
    results = {}
    floor = next((r["rowcheck"] for r in runs if r["arm"] == args.rowcheck_floor_arm and r.get("rowcheck") and not r["rowcheck"].get("error")), None)
    for r in runs:
        res = analyse(r["u"], args.bins, args.alpha)
        results[r["arm"]] = res
        extra = []
        if r.get("rows"):
            extra.append("   verify rows read: %d full-vocabulary (cpu_full), %d GPU top-K candidate rows (gpu_topk, the shipped top-k>0 verify path)" % (
                r["rows"].get("cpu_full", 0), r["rows"].get("gpu_topk", 0)))
        v = r.get("verify")
        if v:
            share = v["mb_kept_tokens"] / r["n_tokens"] if r.get("n_tokens") else 0.0
            extra.append("   server's own count: mode-biased acceptance %s; draft tokens kept although the exact test rejected them: %d of %d generated "
                         "(%.3f %%); positions verified with p/q: %d" % ("ON" if v["mb_on"] else "off", v["mb_kept_tokens"], r["n_tokens"], 100 * share, v["pq_positions"]))
        for f in r.get("flags", []):
            extra.append("   FLAG: " + f)
        extra += rowcheck_lines(r.get("rowcheck"), floor, args)
        if r.get("invalid"):
            lines.append("== %s: INVALID, no result. %s" % (r["arm"], r["invalid"]))
            lines += extra
            lines.append("")
            results[r["arm"]]["verdict"] = "INVALID"
            continue
        lines += describe(r["arm"], res, r.get("counts"), extra)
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
    lines.append("Limits: the gate's reference is the server's own verify row; it checks the sampling/acceptance pipeline given the rows, not the rows. "
                 "Family-wise false-alarm chance per arm is at most about %.3f (chi-square, KS and the bin rule, each at alpha %g)." % (3 * args.alpha, args.alpha))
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
    # power at the real n: LM-like rows, a sampler that replaces a share of tokens with the likeliest one
    def power(share, runs=10, n=40000):
        det = 0
        for _ in range(runs):
            u = []
            while len(u) < n:
                lg = [rng.gauss(0, 2) for _ in range(200)]
                for _ in range(6):
                    lg[rng.randrange(200)] = rng.gauss(8, 1.5)
                m = max(lg)
                w = [math.exp(x - m) for x in lg]
                z = sum(w)
                order = sorted(range(200), key=lambda k: -w[k])
                cum, c = 0.0, {}
                for k in order:
                    c[k] = cum
                    cum += w[k] / z
                for _ in range(400):
                    r = rng.random() * z
                    acc, tok = 0.0, order[-1]
                    for k in order:
                        acc += w[k]
                        if acc >= r:
                            tok = k
                            break
                    if rng.random() < share:
                        tok = order[0]
                    u.append(c[tok] + rng.random() * w[tok] / z)
            det += analyse(u[:n])["verdict"] == "DIFFERS"
        return det / runs
    pw = {sh: power(sh) for sh in (0.0, 0.01, 0.03)}
    assert pw[0.0] <= 0.1 and pw[0.03] >= 0.8, pw
    print("selftest power at 40,000 values (10 runs each): 0%% swapped -> %.0f%% flagged, 1%% -> %.0f%%, 3%% -> %.0f%%" % (
        100 * pw[0.0], 100 * pw[0.01], 100 * pw[0.03]))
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
    ap.add_argument("--no-think", action="store_true", help="send chat_template_kwargs {\"enable_thinking\": false} (also pass the same to every arm)")
    ap.add_argument("--prompts", default=None, help="file: one prompt per line, or blank-line separated, or JSONL with a 'prompt' field")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-nonok", type=float, default=0.005, help="an arm with a larger share of tokens without a usable value is INVALID (default 0.005)")
    ap.add_argument("--rowcheck-ref", default=None, metavar="URL", help="plain-decode (spec-off) server URL: after each arm, score a sample of the arm's own tokens on this server and compare per-token probabilities")
    ap.add_argument("--rowcheck-n", type=int, default=1500, help="positions to cross-check per arm")
    ap.add_argument("--rowcheck-requests", type=int, default=8, help="fresh requests of 256 tokens drawn from the arm for the cross-check")
    ap.add_argument("--rowcheck-tol", type=float, default=None, help="explicit tolerance on the 99th percentile of |ln(p_arm/p_ref)|; default: derived from the --rowcheck-floor-arm run")
    ap.add_argument("--rowcheck-floor-arm", default="spec-off", help="arm whose rowcheck is the noise floor (run it first, default spec-off)")
    ap.add_argument("--rowcheck-floor-factor", type=float, default=1.5, help="tolerance = factor x the floor arm's 99th percentile (informal, not measured)")
    ap.add_argument("--rowcheck-top-k", type=int, default=0, help="0: neutral sampling (full rows). K: arm samples with top-k K so a spec arm uses the GPU top-K rows; reference renormalised over its top K")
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
            if args.rowcheck_ref:
                run["rowcheck"] = rowcheck(name, url, args.rowcheck_ref, args)
            runs.append(run)
            if args.out:
                os.makedirs(args.out, exist_ok=True)
                with open(os.path.join(args.out, "pit_%s.json" % name), "w") as fh:
                    json.dump(run, fh)
    report(runs, args)


if __name__ == "__main__":
    main()
