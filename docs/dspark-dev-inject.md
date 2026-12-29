# DFlash / DSpark context injection on the card (layer_inp_dev)

A DFlash or DSpark drafter reads hidden rows of the target's layers. llamAmpere keeps them in a device buffer
(`layer_inp_dev`, sized for `-b` rows) when there is room, and otherwise gathers them through host copies: device to
host, gather, host to device, for every prompt batch. On a 1M-context model on a 24 GB card the host path idled the GPU
~50 ms per 512 prompt rows.

The buffer is allocated only when, after it, at least `LLAMA_DSPARK_DEV_INJECT_MIN_FREE_MIB` (default 512) MiB stay
free; `LLAMA_DSPARK_DEV_INJECT=1` skips that check. Both are existing settings.

| variable | default | what it does |
|---|---|---|
| `LLAMA_DSPARK_DEV_INJECT_SCALED_HEADROOM` | 0 | on a card with at least 23,552 MiB, the headroom is 4x the buffer size, at least 128 MiB and at most the flat 512 MiB, so a small buffer (a few hundred prompt rows) is allocated where the flat rule refused it. Smaller cards, and an explicit `LLAMA_DSPARK_DEV_INJECT_MIN_FREE_MIB`, keep the flat rule |
| `LLAMA_DSPARK_DEV_INJECT_UBATCH_ROWS` | one ubatch, at most 512 rows | `0` = off. When the full buffer (`-b` rows) is refused, this many rows are tried; `1` tries one ubatch of rows (`-ub`) and a number above 64 tries that many rows under the same headroom rule before the 64 rows that only serve decode steps, and the server cuts its prompt calls to the rows it got, but only where the prompt runs in ubatches that small anyway (two whole calls at the start of each prompt decide): where larger ubatches fit, calls stay whole and the features go through the host. Never for models with experts. Nothing changes when the full buffer fits, when `1` is set and `-ub` equals `-b` (the default of Muse Glimmer), or with `LLAMA_DSPINE_PIPE=0`. An image or a decision that needs a larger call goes through host copies as before |

It is off by default for every model. The per-architecture defaults table turns it on for `muse-glimmer` (row "Muse
Glimmer 1.5 30B"); `LLAMA_DSPARK_DEV_INJECT_SCALED_HEADROOM=0` turns it off there, and `LLAMA_ARCH_DEFAULTS=0` drops the
row. It acts only when a DFlash / DSpark drafter runs.

Cost: the buffer itself (`-b` rows x the drafter's target layers x the hidden size: 65 MiB for Muse Glimmer 1.5 30B
with a 5-layer drafter at `-b 512`), with less free VRAM left beside it than the flat rule keeps. With a larger `-b`
the scaled headroom reaches the flat 512 MiB and nothing changes.

## Measured (RTX 3090 24 GB)

These numbers are from the v0.9.1 code (18-20 December). They have not been measured again on the v0.9.2 candidate.

Muse Glimmer 1.5 30B, 1M context, q4_0 KV, DFlash drafter (`-md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
--spec-type draft-dflash -ngld 99 -fit off -ub 512 -b 512 --spec-draft-n-max 5`), 8K-token prompt. The 65 MiB
buffer was refused by the flat rule (390 MiB free at allocation).

| run | 8K prefill | answer |
|---|---|---|
| host copies (flat rule) | 1242 tok/s | reference |
| buffer on the card (`LLAMA_DSPARK_DEV_INJECT=1`) | 1410 tok/s | same sha |
| buffer on the card (scaled headroom), three runs | 1425.5 / 1430.8 / 1406.3 tok/s | same sha |

Decode after the 8K prompt was 107-108 tok/s in the three scaled-headroom runs; peak VRAM 23.96 GB with the projector
paged in for an image prompt (`--no-mmproj-offload --mmproj-vram-swap`).

`-ub 512 -b 512` keeps the buffer small and the SWA cache at n_swa + 512 cells, which is what makes decode after a long
prompt fast here; it is not in the table row because a different ubatch also changes near-tie greedy tokens.
