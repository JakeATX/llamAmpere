#!/usr/bin/env python3
"""Rebuild the 7-domain KLD eval token files for the NemoChonk tokenizer.

/mnt/data/surge/v10_cal_eval/eval_7dom/{screen10,full20}/<dom>.i32 are Qwen 4 token ids; they are meaningless to
another tokenizer. The text is tokenizer-neutral, so this script tokenizes the per-document .txt files with the NATIVE
NemoChonk GGUF's own vocabulary (llama-tokenize) and cuts each domain's token stream into windows of exactly --window
tokens (default 2048), the shape llama-kld-depth and run_eval_template.sh expect (KLD_MAX_TOKENS = windows * 2048).

A larger vocabulary gives fewer tokens per text, so a domain yields a little under 10 / 20 windows; the script says how
many it got and refuses to write a domain with fewer than --min-windows. Windows may cross a document boundary (each
document starts with the model's BOS token). Score with score_7dom.py WITHOUT --manifest (it then slices fixed windows).

  python3 -I m5_retokenize_eval.py --tokenize-bin build/bin/llama-tokenize --model /mnt/models/mistral5-nano-native/<native>.gguf \
      --out /mnt/data/surge/m5_eval_7dom
Pure Python, no GPU. llama-tokenize loads only the vocabulary (metadata), not the weights.
"""
import argparse, ast, os, struct, subprocess, sys

DOMAINS = ["code", "stem", "web", "wiki", "fiction", "zh", "ja"]


def tokenize(binary, model, path):
    r = subprocess.run([binary, "-m", model, "-f", path, "--ids", "--log-disable"], capture_output=True, text=True, check=True)
    line = [l for l in r.stdout.splitlines() if l.strip().startswith("[")][-1]
    return ast.literal_eval(line.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenize-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", default="/mnt/data/surge/v10_cal_eval/eval_7dom/docs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--min-windows", type=int, default=6)
    a = ap.parse_args()
    for split, n_docs in (("screen10", 10), ("full20", 20)):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
    streams = {}
    for dom in DOMAINS:
        streams[dom] = [tokenize(a.tokenize_bin, a.model, os.path.join(a.src, dom, "doc_%02d.txt" % i)) for i in range(20)]
    max_tok = {}
    for split, n_docs in (("screen10", 10), ("full20", 20)):
        flats = {dom: [t for d in streams[dom][:n_docs] for t in d] for dom in DOMAINS}
        n_win = min(len(f) // a.window for f in flats.values())  # one window count for every domain, so every domain weighs the same
        if n_win < a.min_windows:
            short = min(DOMAINS, key=lambda d: len(flats[d]))
            sys.exit("%s: domain %s gives only %d windows of %d tokens from %d docs (need %d): add documents" % (split, short, n_win, a.window, n_docs, a.min_windows))
        for dom in DOMAINS:
            with open(os.path.join(a.out, split, dom + ".i32"), "wb") as f:
                f.write(struct.pack("<%di" % (n_win * a.window), *flats[dom][:n_win * a.window]))
            print("%-8s %-9s %2d windows x %d tokens (%d tokens in, %d dropped at the tail)" % (dom, split, n_win, a.window, len(flats[dom]), len(flats[dom]) - n_win * a.window))
        max_tok[split] = n_win * a.window
    print("Set MAX_TOK per split in a copy of run_eval_template.sh (it hard-codes 20480 / 40960): screen10 = %d, full20 = %d" % (max_tok["screen10"], max_tok["full20"]))


if __name__ == "__main__":
    main()
