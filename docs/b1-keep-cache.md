# Layer-major prompts that keep part of the MoE cache on the card

With `LLAMA_B1_CTX_CACHE_LEND=1` (see [b1-deepseek41.md](b1-deepseek41.md)) a layer-major prompt takes the whole context MoE
cache and gives it back for decode. `LLAMA_B1_KEEP_CACHE_MIB` keeps part of it on the card during the prompt and copies the
experts it holds device to device instead of reading them again. With `LLAMA_B1_KEEP_WHOLE` this works for whole-layer reads
too (qwen4exp), not only for deepseek41's routed-only reads. All options are **off by default** and in no per-architecture
table row (the useful sizes depend on the card).

| variable | default | what it does |
|---|---|---|
| `LLAMA_B1_KEEP_CACHE_MIB` | 0 | keep up to N MiB of the lent cache on the card (`auto`: as much as the plan leaves). The plan takes back what it lacks, coldest experts first; the cache holds the same experts afterwards |
| `LLAMA_B1_KEEP_CACHE_MARGIN_MIB` | 1024 | VRAM left free beyond the plan's own reserve |
| `LLAMA_B1_KEEP_CACHE_MIN_MIB` | 256 | below this the whole cache is lent |
| `LLAMA_B1_KEEP_CACHE_TIER` | 1 | keep the experts the RAM tier does not hold first |
| `LLAMA_B1_KEEP_WHOLE` | 0 | the kept cache also serves whole-layer reads: kept experts are copied device to device, the rest of the layer is streamed. The plan asks for two expert slots and has the cache give back what two slots lack |
| `LLAMA_B1_KEEP_ONE_SLOT` | 0 | with `LLAMA_B1_KEEP_WHOLE=1`, fall back to the one-slot plan (each layer's copy waits for the previous layer's compute) instead of shrinking the kept cache further |
| `LLAMA_B1_PHASE_SCRATCH_MIB` | 4096 | VRAM the plan keeps free for the packed FFN's per-expert pieces (all packed-FFN models but deepseek41). The default is the previous fixed value |

Requirements: `LLAMA_B1=1`, `LLAMA_B1_CTX_CACHE_LEND=1`, `LLAMA_B1_FFN=1`, `LLAMA_B1_KEEP_CACHE_MIB=N`, a MoE cache with
VMM banks whose layout matches the streamed expert tensors (checked per tensor; a mismatch lends the whole cache as
before). All `KEEP` options but the first are read only in the kept-cache plan, and
`LLAMA_B1_PHASE_SCRATCH_MIB` only when the packed FFN is planned, so none of them changes anything while its parent
is off.

Cost: the kept experts stay in VRAM during the prompt instead of being lent to it, so the plan has less room; with a
smaller `LLAMA_B1_PHASE_SCRATCH_MIB` the least free VRAM at a layer start drops (2.2 GiB measured with 2048, no OOM).
`LLAMA_B1_PHASE_SCRATCH_MIB=2048` was tested only with 13K-token prompts; check longer prompts before lowering it.

## Measured (RTX 3090 24 GB, 50 GiB RAM cap, 512K context)

These numbers are from the v0.9.1 code (18-20 December). They have not been measured again on the v0.9.2 candidate.

Qwen3.8 Flash-Next IQ3_S with experts behind a 43 GiB RAM tier, layer-major prompt with the packed FFN, four 13.2K
prompts then a 600-token answer, temperature 0. Answers md5-identical to the control in every run.

| run | 13K prefill tok/s | B1 pass | gen600 tok/s |
|---|---|---|---|
| control (whole cache lent) | 1129-1207 | 9.6-10.5 s | 67.2 |
| `KEEP_CACHE_MIB=11264 KEEP_WHOLE=1`, one-slot plan | 778-929 | 13.4-16.0 s | 60.3 |
| `KEEP_CACHE_MIB=11264 KEEP_WHOLE=1 KEEP_CACHE_MARGIN_MIB=256 PHASE_SCRATCH_MIB=2048`, two slots | 1385 / 1428 / 1476 / 1420 | 8.15-8.68 s | 67.3 |
| same, repeat | 1309 / 1463 / 1431 / 1470 | | 67.4 |

With two slots, 8.4-8.6 GiB of the cache stayed on the card (8.3 GiB copied device to device per pass, 38.5 GiB
streamed) and the copy wait per pass fell from 0.4-1.2 s to 0.23-0.39 s: +22% prefill, decode unchanged.

```sh
LLAMA_B1=1 LLAMA_B1_CTX_CACHE_LEND=1 LLAMA_B1_HOST_FROM_FILE=1 LLAMA_B1_FFN=1 \
LLAMA_B1_KEEP_CACHE_MIB=11264 LLAMA_B1_KEEP_WHOLE=1 LLAMA_B1_KEEP_CACHE_MARGIN_MIB=256 LLAMA_B1_PHASE_SCRATCH_MIB=2048 \
llama-server ...
```

On DeepSeek V4.1 (routed-only reads, one expert slot) the kept cache gave no gain on this card: the experts it served were in the
RAM tier anyway.

The runs used `LLAMA_INK_STREAM=0`: on the v0.9.1 code the INKSTREAM prompt streamer and `LLAMA_B1=1` together crashed at the
start of the B1 pass on qwen4exp.
