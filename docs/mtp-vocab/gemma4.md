# Gemma 4 draft vocabulary (MTP assistant)

`gemma4_enzh_65536.txt` is the ordered llama-mtp-vocab-v1 list for the Gemma 4 tokenizer (262,144 tokens, fingerprint
`dd8a595767885117`, shared by the 31B target and its `gemma4-assistant` MTP drafter). It holds 65,536 ids, most
frequent first: every control, user-defined and byte-fallback token first, then English, Chinese (Traditional and
Simplified) and code ranked by frequency. The `<unusedN>` placeholders are left out. The binary carries the same ids
(`src/llama-mtp-vocab-builtin-gemma4.inc`, written by `scripts/gen-mtp-vocab-builtin.py --ordered`, selected as
`auto:enzh`). The last 4,096 entries are adaptive hot slots, repointed at the tokens of recent requests, so text in
other languages gains coverage at run time.

`--spec-draft-vocab-map auto:enzh` turns it on. With `LLAMA_TAGGED_VOCAB_AUTO=1`, the default `auto` also resolves to
it; unset, the drafter scores the full head as before. The list only narrows what the drafter may propose. The target
model's output is unchanged.

Size: the drafter's tied head is 1024 x 262,144 Q8_0 (285 MiB), more than half of the bytes it reads per draft step.
The list scores 65,536 rows (71 MiB). Ranking: 0.7 x on-policy Gemma 4 31B IQ4_XS output (temp 1, ~146K en/zh/code
training tokens) + 0.3 x supplement text (lane script rank.py, alpha 0.7; not in the repo). On held-out 31B output (small
set, 4-15 responses per category, numbers are rough) it covers en 98.5%, zh-Hant 99.4%, zh-Hans 98.9%, code 99.2%
(supplement-only ranking: 97.5 / 98.6 / 97.6 / 98.1); on held-out supplement text 99.1% English, 99.2% or more of
Chinese and code.
