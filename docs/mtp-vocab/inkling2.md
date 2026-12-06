# Inkling 2 draft vocabulary (DSpark)

`inkling2_32768.txt` is the ordered llama-mtp-vocab-v1 list for the Inkling 2 tokenizer (200,058 tokens, fingerprint
`de5babf8787c4599`): 32,768 ids ranked by frequency, most frequent first. The binary carries the same ids
(`src/llama-mtp-vocab-builtin-ink32k.inc`, selected as `auto:ink32k`); the last 4,096 entries are adaptive hot slots,
repointed at each request's own tokens.

With `LLAMA_DSPARK_VOCAB_AUTO=1` a DSpark drafter resolves the default `--spec-draft-vocab-map auto` to this list.
`--spec-draft-vocab-map none`, any explicit map or hot value, or `LLAMA_DSPARK_VOCAB_AUTO=0` keep the full head. The
list only narrows what the drafter may propose; the target model's output is unchanged.

Text the list does not cover (other languages) is handled by `--spec-draft-vocab-bypass F`: while more than the share F
of a slot's recent tokens is outside the list, the drafter scores the full head.
