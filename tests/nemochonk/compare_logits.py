#!/usr/bin/env python3
"""NemoChonk: our logits against Mistral's reference code, short prompts and past the 2,048-token sparse threshold.

Three steps, so the reference side can run wherever the 63 GB checkpoint and torch live:
  1. prompts : python3 compare_logits.py prompts OUT.json          deterministic prompts: 5 short, 3 of 1,100-1,700 words (about 1,500-2,500 tokens, straddling 2,048), 2 long
                                                                   (4,200 and 9,000 words; top-k selection is active; token counts are estimates)
  2. reference: ref_dump.py is NOT in this repo: the reference API was not available to this lane. The contract is the JSON
                {"prompt_id": {"ids": [...top-20 token ids...], "logprobs": [...]}} for the NEXT token after each prompt, plus
                "ppl_ids"/"ppl_logprobs" for the last 64 positions of the long prompts (log-prob of the true next token).
                Run Mistral's reference forward in bf16 with its own activation fake-quant ON (qdynamic_act), and again with
                it OFF, so the cost of our unquantized activations is measured (deviation 4 in the handoff).
  3. ours    : python3 compare_logits.py ours PROMPTS.json URL OUT.json      llama-server /completion, n_probs=20, temp 0
     compare : python3 compare_logits.py compare REF.json OURS.json         top-1 agreement, top-20 overlap, max |dlogprob|
Pass bars (proposal, not measured): short prompts top-1 agree on all, max |dlogprob| on shared top-20 <= 0.05 and at least 15 of the 20 shared (bf16 vs bf16 + MXFP4
expert path); past 2,048 tokens the same with <= 0.10 (selection ties differ). Anything worse: build the 128-token case first.
"""
import json
import sys

N_PROBS = 20
import urllib.request

SHORT = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n   ",
    "Photosynthesis converts light energy into",
    "1, 1, 2, 3, 5, 8, 13, 21,",
    "Q: What is the boiling point of water at sea level in Celsius?\nA:",
]
PARA = ("The committee reviewed the proposal on {n}. Section {n} covers budget item {m}, which was approved after a short "
        "discussion about delivery dates, staffing and the risk register. ")


def long_prompt(words, tail):
    out, n = [], 0
    while sum(len(x.split()) for x in out) < words:
        out.append(PARA.format(n=n, m=(n * 7) % 31)); n += 1
    return "".join(out) + tail


def make_prompts(path):
    p = {f"short{i}": t for i, t in enumerate(SHORT)}
    for w in (1100, 1400, 1700):
        p[f"near{w}"] = long_prompt(w, "Question: what number was Section 3 about? Answer: Section 3 covers budget item")
    for w in (4200, 9000):
        p[f"long{w}"] = long_prompt(w, "Question: what did Section 40 cover? Answer: Section 40 covers budget item")
    json.dump(p, open(path, "w"), indent=1)
    print("wrote", len(p), "prompts to", path)


def ours(prompts, url, out):
    res = {}
    for k, text in json.load(open(prompts)).items():
        req = urllib.request.Request(url.rstrip("/") + "/completion", json.dumps(
            {"prompt": text, "n_predict": 1, "temperature": 0, "n_probs": 20, "cache_prompt": False}).encode(),
            {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req))
        top = r["completion_probabilities"][0]["top_logprobs"]
        res[k] = {"ids": [t["id"] for t in top], "logprobs": [t["logprob"] for t in top]}
    json.dump(res, open(out, "w"))
    print("wrote", out)


def compare(ref_path, our_path, min_overlap=15):
    import math
    ref, our = json.load(open(ref_path)), json.load(open(our_path))
    if not ref:
        print("FAIL: empty reference"); return 1
    if set(ref) != set(our):
        print("FAIL: prompt sets differ; missing from ours:", sorted(set(ref) - set(our)), "extra:", sorted(set(our) - set(ref)))
        return 1
    ok = True
    print(f"{'prompt':14s} top1  overlap  max|dlogp|")
    for k in sorted(ref):
        ri, rl, oi, ol = ref[k]["ids"], ref[k]["logprobs"], our[k]["ids"], our[k]["logprobs"]
        for tag, ids, lps in (("reference", ri, rl), ("candidate", oi, ol)):
            if not (len(ids) == len(lps) == N_PROBS and len(set(ids)) == N_PROBS and all(math.isfinite(x) and x <= 1e-6 for x in lps)):
                print(f"{k:14s} FAIL ({tag}: need exactly {N_PROBS} distinct ids with finite log-probs <= 0)"); ok = False
                break
        else:
            shared = set(ri) & set(oi)
            d = max((abs(rl[ri.index(t)] - ol[oi.index(t)]) for t in shared), default=float("inf"))
            bar = 0.05 if k.startswith("short") else 0.10
            good = ri[0] == oi[0] and len(shared) >= min_overlap and d <= bar
            ok &= good
            print(f"{k:14s} {'yes' if ri[0] == oi[0] else 'NO ':4s}  {len(shared):2d}/{len(ri)}   {d:8.4f}  {'ok' if good else 'FAIL'}")
    print(f"compared {len(ref)} prompts: " + ("ALL PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["prompts"]:
        make_prompts(a[1])
    elif a[:1] == ["ours"]:
        ours(a[1], a[2], a[3])
    elif a[:1] == ["compare"]:
        sys.exit(compare(a[1], a[2]))
    else:
        print(__doc__)
