# Layer-major prompts (B1) for DeepSeek V4.1

The layer-major prompt (`LLAMA_B1=1`) runs a long prompt one layer range at a time over all its ubatches, so each
layer's routed experts cross PCIe (or come off the drive) once per prompt instead of once per ubatch. It was
qwen4exp-only; this page covers what makes it work, and fast, for `deepseek41` (DeepSeek V4.1 Flash) with the experts
in host RAM or on an NVMe drive behind the RAM tier (`--moe-ram-mib`).

`LLAMA_B1` itself stays **off by default** for every model. With it on, the per-architecture defaults table
(`common/arch-defaults.cpp`, row "DeepSeek V4.1 Flash") turns on the settings below that were measured on this model
with identical answers and a gain. Every table value is set only when the variable is unset, so `=0` turns any of them
off, and `LLAMA_ARCH_DEFAULTS=0` turns the whole table off. The startup report (`engaged path`) prints each one as
`[ON]` / `[OVERRIDE]` with the evidence; `LLAMA_ENGAGED_REPORT=0` hides it.

## Settings

| variable | default | deepseek41 row | needs | what it does |
|---|---|---|---|---|
| `LLAMA_B1` | 0 | - (opt-in) | `-cmoe` or `--cpu-moe` style host experts | layer-major prompt for prompts of at least `LLAMA_B1_MIN_TOKENS` tokens (default 16384) |
| `LLAMA_B1_CTX_CACHE_LEND` | 0 | 1 | `LLAMA_B1=1`, `--moe-cache on` | lends the context MoE cache's banks to the prompt and gives them back (refilled) after it. Without it a B1 prompt takes the normal path whenever the MoE cache holds GPU banks |
| `LLAMA_B1_HOST_FROM_FILE` | 0 | 1 | `LLAMA_B1=1`, a RAM tier | host experts are read through the RAM tier (pinned hits, O_DIRECT reads for misses) instead of faulting the mmap |
| `LLAMA_B1_FFN` | 0 | 1 | `LLAMA_B1=1`, no LoRA | packed whole-group expert FFN: routed experts run once per routing bucket over all rows (grouped GEMMs). Matches the normal path up to summation order |
| `LLAMA_B1_ROUTED_ONLY` | 0 | 1 | `LLAMA_B1_FFN=1` | attention and router run for all ubatches of a layer first; only experts with at least one routed row are read |
| `LLAMA_B1_EARLY_READS` | 0 | - (opt-in) | `LLAMA_B1_ROUTED_ONLY=1` | each ubatch's routing ids are copied to pinned memory as soon as its phase-1 graph ends, and the reads of the experts it adds start at once |
| `LLAMA_B1_TIER_ADMIT` | 0 | 1 | `LLAMA_B1=1`, `LLAMA_B1_HOST_FROM_FILE=1`, `--moe-ram-mib N` | each whole expert read from storage is offered to the RAM tier from the bytes already read (frequency admission) |
| `LLAMA_B1_TIER_SCAN` | 32 | - | `LLAMA_B1_TIER_ADMIT` | unprotected tier slots sampled per admission (the lowest-scored one is the victim) |
| `LLAMA_B1_TIER_DECAY` | 0.5 | - | `LLAMA_B1_TIER_ADMIT` | admission scores are multiplied by this at each prompt |
| `LLAMA_B1_TIER_KEEP_LENT` | 1 | - | `LLAMA_B1_TIER_ADMIT` | experts the lent VRAM cache refills from are never admission victims (`=0`: they may be; measured +2.5 GB of storage reads at resume) |
| `LLAMA_MOE_RAM_READ_SLOTS` | 0 | - (opt-in) | `LLAMA_B1_HOST_FROM_FILE=1`, a RAM tier | at most N tier `read()` calls read storage at the same time, handed out first come first served (ring order); RAM hits are not capped and decode misses (`ensure`) never take a slot. Helps a drive that delivers less with many concurrent readers (measured: 4 on a DRAM-less PCIe3 x4 drive) |
| `LLAMA_B1_LAYER_LOG` | 0 | - | `LLAMA_B1=1` | per-layer copy / wait / compute log and RAM-tier counters per call (diagnostic) |

The four variables with a non-zero default (`LLAMA_B1_TIER_SCAN`, `_DECAY`, `_KEEP_LENT`, and the existing
`LLAMA_B1_FFN_MMID`) are read only inside the feature that owns them, so they do nothing while that feature is off.
The RAM tier counts one score point per decode touch of an expert whether or not admission is on; nothing reads the
score unless `LLAMA_B1_TIER_ADMIT` is on.

Always on, with no switch (they are bug fixes or exact):

- deepseek41's GPU-resident Engram inputs are written on the compute stream. Writing them on another stream could
  overwrite live tensors of the previous graph (NaN logits after a short last ubatch).
- the server keeps a layer-major prompt call whole: it is no longer split by the 4 + n_ubatch tail or by planned /
  message checkpoints inside it. Each split cost a second full pass over the experts (143 s on a 13K prompt).
- deepseek41's last layer runs its FFN on the output rows only (the KV still covers every row). Skipped when every
  row is an output, so decode graphs are unchanged.

## Memory

- VRAM: two expert slots of one layer each (3.75 GiB for DeepSeek V4.1 IQ2_XXS), the carry of the hidden state and
  side rows for all ubatches (1.06 GiB at 12K tokens), plus the packed FFN buffers (~0.5 GiB). The lent MoE cache
  supplies most of it; it is refilled after the prompt.
- RAM: `LLAMA_B1_THREADS` (8) x 2 pinned staging pieces of `LLAMA_B1_PIECE_MIB` (16) MiB. Tier admission uses the tier's
  own pool and adds no memory.

## Incompatibilities

- **Prompt expert streamer (INKSTREAM):** `LLAMA_B1=1` together with the armed INKSTREAM prompt path crashed
  (SIGSEGV at the start of the B1 pass) on a qwen4exp model (Qwen3.8 Flash-Next). Set `LLAMA_INK_STREAM=0` when
  using `LLAMA_B1=1` on qwen4exp. deepseek41 has no streamer, so it is not affected.
- With LoRA adapters loaded the packed FFN is not used.
- Context checkpoints (`--ctx-checkpoints`) inside a prompt split it into several calls, each a full pass over the
  experts. The prompt-end checkpoint stays.

## Measured (RTX 3090 24 GB, Ryzen 9 3900XT, 62 GiB DDR4)

These numbers are from the v0.9.1 code (18-20 December). They have not been measured again on the v0.9.2 candidate.

DeepSeek V4.1 Flash IQ2_XXS with Engram (123 GiB of routed experts) on one PCIe 3.0 x4 NVMe drive, three different
~12K-token prompts then a 600-token answer, greedy. All configurations gave md5-identical answers.

| configuration | 12K TTFT (prompt 1 / 2 / 3) | storage reads per prompt |
|---|---|---|
| B1 + packed FFN, whole layers streamed | 132.4 / 119.0 / 165.5 s | 107.6 / 88.0 / 87.1 GiB |
| + `LLAMA_B1_ROUTED_ONLY=1` (same day) | 66.7 / 71.6 / 57.2 s | 64.4 / 47.7 / 46.4 GiB |
| + `LLAMA_B1_EARLY_READS=1` | 65.5 / 64.7 / 62.9 s | 64.5 / 47.7 / 46.4 GiB |
| + last-layer output-row FFN (always on) | 54.4 / 46.9 / 49.0 s | 61.4 / 45.1 / 43.6 GiB |
| 44 GiB tier, admission off | 56.5 / 50.3 / 49.0 s | 61.4 / 44.9 / 43.2 GiB |
| + `LLAMA_B1_TIER_ADMIT=1` (same day) | 55.7 / 41.6 / 37.7 s | 61.4 / 35.8 / 34.2 GiB |

Example (the row supplies the B1 settings above):

```sh
LLAMA_B1=1 LLAMA_B1_MIN_TOKENS=512 LLAMA_B1_FFN_ROUTED_ROWS=8192 LLAMA_B1_PIECE_MIB=64 LLAMA_B1_THREADS=12 \
llama-server -m DeepSeek-V4.1-Flash-...-00001-of-00007.gguf --jinja -ngl 999 -fa on -c 1048576 -np 1 \
  -cmoe --moe-cache on --moe-cache-mib 10240 --moe-ram-mib 45056 -ub 128 -b 16384 -t 12 -tb 12
```

The sizes (`--moe-ram-mib`, `--moe-cache-mib`, `LLAMA_B1_PIECE_MIB`, `LLAMA_B1_THREADS`, `LLAMA_B1_FFN_ROUTED_ROWS`)
depend on the host and are not in the table.

## Tests

`test-b1-layer-major` (CPU) decodes a random DeepSeek V4.1 model in layer-major order with
`llama_b1_reference_decode` and requires bit-identical logits to the normal decode, with the packed FFN, routed-only and
early-read sets (unrouted experts poisoned with NaN) and the last-layer crop. `test-moe-ram-tier` covers admission.
