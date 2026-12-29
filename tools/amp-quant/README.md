# llamAmpere Native Quantization & Calibration Tools (`tools/amp-quant`)

Native C++/CUDA calibration, bit-allocation planning, and AmpInt+ quantization tools for models supported by llamAmpere (`sm_86` Ampere GPUs and CPU fallback). Zero Python or PyTorch runtime dependencies.

For a plain-English overview of how the encoder works, a quick start and the format table, see [docs/amperinteger-encoder.md](../../docs/amperinteger-encoder.md).

## Workflow Overview

1. **Calibrate (`llama-amp-cal`)**: collects input Hessians (`H = X^T X`), routing counts / gate mass (for MoE models), graph topology, and per-tensor sensitivity probes into an `.ampcal` file.
2. **Plan MoE Expert Tiers (`llama-m5-plan`, NemoChonk only)**: builds a per-expert hot/cold tier plan (`.m5plan`) or exports routing counts (`--counts-out`) for runtime expert-cache priors.
3. **Quantize (`llama-amp-quantize`)**: runs MCKP mixed-precision bit allocation, algebraic norm/SwiGLU folding, optional YAQA Kronecker-Fisher / KL polish, resumable shard encoding, slab verification, and atomic GGUF emission. With several GPUs, `--gpus` splits the encode across them (see [Multi-GPU encoding](#multi-gpu-encoding-rtx-3090)).

---

## Quick Start

### Stage 1: Coarse Sensitivity Map + Scalar Sketch (default first step for a new model)

Stage 1 measures where the model is sensitive before any long calibration or trellis encode. It runs a
32K–64K-token, diagonal-only calibration (no full K×K Hessians, file well under 50 MB) plus the Pass-2
sensitivity probes, writes a per-tensor sensitivity file and prints a per-layer-band / per-group map. The
quantizer then uses the measured probes for its floor meter, and `--scalar-sketch` writes a fast k-quant
sketch plus the exact trellis plan (`<out>.trellis-plan.txt`) for recipe sweeps with 7-domain KLD.

```bash
# Build a balanced, eval-clean 7-domain corpus (English, code, agentic, RAG, math/STEM, Japanese, Chinese)
python3 tools/amp-quant/stage1_corpus.py --out corpus/ --code-dir . --eval-dir <dir with the eval texts to exclude>

# One command per model: coarse cal (--coarse-cal = 64K tokens, diagonal-only, probes on) + scalar sketch
tools/amp-quant/stage1_coarse.sh -m model-bf16.gguf -o out/ -c corpus/ --bpw 4.5

# Or by hand:
llama-amp-cal -m model-bf16.gguf -o out/stage1.ampcal --coarse-cal \
  -f corpus/stage1_cal.txt --probe-file corpus/stage1_probe.txt          # also writes out/stage1.ampcal.sens.txt
llama-amp-floor-meter --model model-bf16.gguf --sens out/stage1.ampcal.sens.txt
llama-amp-quantize -m model-bf16.gguf --cal out/stage1.ampcal --bpw 4.5 --scalar-sketch -o out/sketch.gguf
```

Stage 1 measures each projection at two noise strengths along the same direction (`--probe-diff-mult 10` by default). It divides the change in KLD by the change in realized relative MSE after decoding the perturbed weights. If the slope at the reference strength is below the repeatability floor, one stronger measurement retries the estimate, capped at 0.5 relative MSE. The meter and solver give a censored measurement at least 30% of the median per-weight sensitivity for its role, falling back to the role prior when no peers were measured.

With `--coarse-cal`, `--probe-long-ctx 2048 --probe-long-frac 0.25` reserves a quarter of the scored positions for the second half of a continuous window. The perturbed forward pass includes the prefix. The probe file takes precedence over calibration text. Short documents, insufficient model context, or a zero setting leave the short schedule unchanged. Target masking and explicit depth probing retain their own schedules. The corpus builder adds a held-out retrieval document. Pass overrides through `stage1_coarse.sh --cal-args`. Changing the window, fraction or sampled tokens invalidates the probe journal.

The allocator scores each format using `(delta_kld / probe_rel_mse) * 10^(-sqnr_db / 10)` and compares error saved per additional byte. For older calibrations that marked small projections structural, the measured scale anchors a per-weight prior. The prior for separate keys and values accounts for query fan-out using the ratio of query to key or value parameters. A measured probe supersedes this estimate. Small mass alone does not guarantee a particular format.

`--bpw` sets the average over allocatable trunk and head weights. `--target-vram` counts device weights after the context and runtime reserves. Both exclude per-layer token tables and, with `--host-embd`, the input token table from their reported budget totals. `--embd-fmt bf16` requires a BF16 input table and preserves it verbatim. It implies `--host-embd` at VRAM targets of 12 GiB or more. Host placement is a planning assumption, so use matching placement at inference. The floor meter omits both lookup tables by default. Use `llama-amp-floor-meter --model model.gguf --plan plan.txt --cal stage1.ampcal` to recompute sensitivities from saved probes with their original status flags. `--target-bytes` caps the whole file including host tables and metadata.

Models larger than the GPU are probed in full: layers kept in host memory run their matmuls on the GPU
through per-evaluation weight copies, and the probe perturbs the host weight behind each copy (the log
says how many weights were reached this way). Host layers cross PCIe many times per probe, so a model
that only partly fits the GPU probes several times slower. Calibrate from the BF16 when it fits the GPU;
otherwise calibrate from a Q8_0 of the same model that fits (or fits better) and encode the sketch from
the BF16 with `--allow-cross-precision-cal`. With the differenced probe, Q8_0-source and BF16-source maps
rank tensors almost identically (Spearman 0.99 on a 4B model).

The same tokens and the same GPU/host layer split give bit-identical probes, sensitivity files and plans
on re-runs. Auto placement follows free VRAM, so two runs on a model that only partly fits can split it
differently and differ slightly (low-signal tensors move most; the plan changed in 6 of 731 entries on a
30B model). Pin the split with `stage1_coarse.sh --ngl N` to repeat a run; each run records its split in
`<out>/stage1.placement.txt`. Stage 2 (full 1M-token calibration and the trellis encode of the winning
plan) is optional on top of Stage 1.

Routed MoE experts must run on the GPU during Stage 1: with experts in host memory (`--cpu-moe` or the
host expert arena) the calibrator does not reach them and the coverage check stops the run. Use
`LLAMA_MOE_ARENA=off` with `-ngl 99` on enough VRAM (a 35B-A3B Q8_0 fits two 24 GB cards).

The scalar sketch encodes `output.weight` with a CUDA kernel by default, so on a machine without a GPU pass
`--q-args "--cpu-only"` (the CPU encoder, no CUDA init). With `--cpu-only` the sketch can run on the CPU
next to a GPU job on the same box.

### Dense or Standard MoE Model (One-Command or Two-Step)

```bash
# Step 1: Calibrate (Hessians + sensitivity probes; Pass-1 checkpointing is ON by default)
# Note: llama-amp-quantize auto-defaults routed MoE models to --cal-tier moe4m (4M cal / 1M YAQA)
# unless --cal-tier, --cal-tokens, or --yaqa-tokens is passed; standalone llama-amp-cal takes --cal-tier moe4m explicitly.
llama-amp-cal -m model-bf16.gguf -o model.ampcal --tokens 1048576

# Optional: Use a locally staged primary-language multilingual calibration preset (1M standard or 4M MoE)
# Download all 20 packs + SHA256SUMS.txt from:
# https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration/tree/main/corpora/multilingual
# Supported languages: zh-hans (Mandarin), yue (Cantonese), es, ru, ja, ko, fr, de, it, ar (for English use -f)
llama-amp-cal --list-cal-presets
llama-amp-cal -m model-bf16.gguf --cal-preset yue-1m --cal-pack-dir ~/ampint_cal_packs -o model-yue.ampcal
llama-amp-quantize -m model-bf16.gguf --cal-preset ja-4m --cal-pack-dir ~/ampint_cal_packs --bpw 4.6 \
  --yaqa --kl-polish --quality standard -o model-ja-amp46.gguf

# Step 2a: Full release-eligible quantize (YAQA + KL polish are opt-in and required for release eligibility)
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard --manifest-out model-amp46.manifest.json -o model-amp46.gguf

# Step 2b: Fast draft encode (skips YAQA / KL polish; output is marked draft and not release-eligible)
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --draft-encode -o model-amp46-draft.gguf
```

### NemoChonk (Mistral 5 Nano) Per-Expert Hot/Cold Split

```bash
# Step 1: Calibrate (or run a probe-only pass with --reuse-hess on an existing .ampcal)
llama-amp-cal -m nano-mxfp4.gguf -o nano.ampcal --tokens 1048576

# Step 2: Scan native routed experts to produce the per-expert error table (skips trailing NextN/MTP blocks)
llama-m5-scan -m nano-mxfp4.gguf --out nano-scan.tsv

# Step 3: Compute protected non-expert budget ceiling (optional, recommended)
llama-amp-quantize -m nano-mxfp4.gguf --cal nano.ampcal --m5-budget-only \
  --target-bytes 11811160064 --m5-budget-out nano-budget.txt

# Step 4: Build per-expert hot/cold plan (legacy pure-byte + raw ranking defaults)
llama-m5-plan -m nano-mxfp4.gguf --cal nano.ampcal --topk 8 \
  --hot mx4 --cold aif25 --budget-file nano-budget.txt \
  --err-table nano-scan.tsv --out nano.m5plan

# Step 5: Quantize with the M5 plan (add --yaqa --kl-polish --quality standard for release-eligible output,
#         or --draft-encode to skip them during iteration)
llama-amp-quantize -m nano-mxfp4.gguf --cal nano.ampcal --m5-plan nano.m5plan \
  --agentic-protect --keep-structural-full --yaqa --kl-polish --quality standard \
  --manifest-out nano-out.manifest.json -o nano-out.gguf
```

---

## Multi-GPU Encoding (RTX 3090)

`llama-amp-quantize --gpus 0,1,2,3` (or `--auto-multi-gpu`) encodes one model on several GPUs in one command. It starts one worker per GPU, waits for all of them, then merges the result into a single GGUF.

### Why one worker per GPU

Encoding handles one tensor at a time, so VRAM is not the limit: a worker uses only about 0.5-4 GiB of a 24 GB card. Compute is. One worker already keeps an RTX 3090 (GA102) at 100% load, around 295 W. A second process on the same card has no idle compute to use. It adds about 5% context-switch overhead and competes for the L2 cache and the shader cores, so the encode gets slower.

More GPUs do help, because tensors are encoded independently. The tool sorts tensors by estimated cost and always gives the next largest one to the least-loaded worker (longest processing time first, LPT). Encoding the shards scales nearly linearly across 2, 4 and 8 RTX 3090s. The tool never starts two workers on one GPU: a repeated entry in `--gpus` is dropped with a warning.

Two parts of the job are not split across the workers and limit the total speedup:

- **HiLo row splits** have no shard format, so the final merge pass encodes them. If a plan contains many of them, that pass takes a noticeable share of the time. `--no-hilo` removes the splits, but it changes the plan and can cost quality.
- **YAQA collection and KL polish** run once each, as a single process that sees all selected GPUs.

With the same `.ampcal` and `.ampyaqa` files, the encoded output is byte-identical to a single-GPU encode. The merge writes tensors in the same order and reuses the finished shards. A KL polish runs after the merge, and its result can depend on how the model is split across GPUs.

### The three stages and their VRAM needs

1. **Calibrate once** with `llama-amp-cal`. This runs the whole model, so it needs the most VRAM.
2. **Encode** with `llama-amp-quantize --gpus ...`. Any number of 24 GB cards works, for any model size.
3. **Polish (optional)** with `--kl-polish` in the encode command, or later with `llama-kl-polish`.

| Model size | Stage 1: calibrate, all weights in VRAM | Stage 2: encode, per GPU | Stage 3: KL polish |
|---|---|---|---|
| ~3B-8B | BF16 ~6-16 GiB: 1x RTX 3090 | ~0.5-4 GiB: 1-8x RTX 3090 | 1x RTX 3090 |
| ~12B-14B | BF16 ~23-27 GiB: 2x RTX 3090<br>Q8_0 ~12-14 GiB: 1x RTX 3090 | ~0.5-4 GiB: 1-8x RTX 3090 | 1x RTX 3090 |
| ~27B-35B, dense or MoE | BF16 ~51-66 GiB: one 80-96 GB GPU, or 4x RTX 3090<br>Q8_0 ~27-35 GiB: 2x RTX 3090 | ~0.5-4 GiB: 1-8x RTX 3090 | 1x RTX 3090, part of the weights streamed from host RAM |
| ~70B-95B+, dense or MoE | BF16 ~131-177 GiB: several big-VRAM GPUs<br>Q8_0 ~70-94 GiB: one or two 96 GB GPUs, or 4-6x RTX 3090 | ~0.5-4 GiB: 1-8x RTX 3090 | 1x RTX 3090, most of the weights streamed from host RAM |

Stage 1 sizes are the weights alone (2 bytes per parameter for BF16, about 1.06 for Q8_0). Leave a few GiB per card for the context and the Hessian buffers. Stage 3 stays under `--polish-vram-cap-gib` (default 20) by streaming weights from host RAM.

- **A model that does not fit still calibrates**, with some layers in host memory, but much more slowly. For MoE models the routed experts must be in VRAM.
- **Calibrate once and reuse the file.** Rent or borrow a big-VRAM GPU for stage 1 if you need one, or use 2x RTX 3090 for 27B-35B models. The `.ampcal` file then serves every bit-rate and every multi-GPU encode of that model.
- **Calibrating from a Q8_0 copy** halves the VRAM. Encode from the BF16 file and add `--allow-cross-precision-cal`.
- **YAQA (`--yaqa`, on with `--preset`) also runs the whole model**, so its VRAM needs are closer to stage 1. In multi-GPU mode it is collected once on all selected GPUs, before the workers start.

### Commands

Calibrate once:

```bash
llama-amp-cal -m model-bf16.gguf -f calib.txt -o model.ampcal
```

One RTX 3090 (`--gpus 0` pins the encode to GPU 0; without `--gpus` it runs on the first visible GPU):

```bash
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard --gpus 0 -o model-ai46.gguf
```

Several RTX 3090s in one machine:

```bash
# two cards
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard --gpus 0,1 -o model-ai46.gguf

# four cards
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard --gpus 0,1,2,3 -o model-ai46.gguf

# every visible card
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard --auto-multi-gpu -o model-ai46.gguf
```

Polish a finished file later instead of during the encode:

```bash
llama-kl-polish --teacher model-bf16.gguf --student model-ai46.gguf --calib docs.txt
```

**Resume an interrupted encode** by running the same command again. Finished tensors are kept in the work dir (`<out>.work`, or the directory given with `--work-dir`) and are not encoded twice. The number of GPUs may change between runs. If one worker fails, the others are stopped, the end of its log is printed, and all worker logs stay in the work dir as `multigpu_worker_<R>_gpu_<id>.log`.

```bash
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard --gpus 0,1,2,3 --work-dir /fast-disk/model-work -o model-ai46.gguf
```

**Several machines** need `--shard-worker M R` by hand: `M` is the total number of GPUs and `R` is a different number from 0 to `M-1` for each one. Use the same build, model file name, `.ampcal`, `.ampyaqa` and options everywhere.

```bash
# once, on any machine: collect the shared YAQA factors, then copy model.ampcal and model.ampyaqa to every machine
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa-only model.ampyaqa --work-dir work

# machine A, one RTX 3090
CUDA_VISIBLE_DEVICES=0 llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --yaqa-file model.ampyaqa --bpw 4.6 \
  --quality standard --work-dir work --shard-worker 2 0 -o model-ai46.gguf

# machine B, one RTX 3090
CUDA_VISIBLE_DEVICES=0 llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --yaqa-file model.ampyaqa --bpw 4.6 \
  --quality standard --work-dir work --shard-worker 2 1 -o model-ai46.gguf

# copy the work dir of machine B into the one of machine A, then merge on machine A
rsync -a machine-b:/path/to/work/ work/
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --yaqa-file model.ampyaqa --bpw 4.6 \
  --kl-polish --quality standard --work-dir work -o model-ai46.gguf
```

### Notes

- `--gpus` with two or more GPUs needs `--cal` (or `--no-cal`), so that all workers use the same calibration.
- If `CUDA_VISIBLE_DEVICES` is set, `--gpus` counts positions in that list: with `CUDA_VISIBLE_DEVICES=2,3`, `--gpus 0,1` uses GPUs 2 and 3.
- CUDA may number the cards differently from `nvidia-smi`. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` to make them match.
- CPU threads are divided evenly between the workers unless you pass `-t`, which then applies to each worker. Every worker also needs its own host RAM for the tensor and Hessian it is working on.
- `--gpus` cannot be combined with `--cpu-only`, `--shard-worker`, `--moe-bucket-split`, `--moe-bucket-auto`, `--check-release` or `--tui`.

---

## Safe Defaults & Policies

- **Calibration Checkpointing & Probe Journal (ON by default)**:
  - `llama-amp-cal` writes atomic Pass-1 checkpoints to `<out>.ckpt` (default: token-count trigger `0` = off, wall-clock trigger every `30 min` auto-floored to `20x` last write duration) and resumes automatically if a matching checkpoint exists.
  - Sensitivity probes write a resumable journal to `<out>.probes`.
  - Pass `--no-ckpt` to disable checkpointing, `--keep-ckpt` to keep checkpoints after completion, or `--ckpt-strict` to fail on any incomplete stage.
  - CUDA Gram accumulation uses `cublasSgemm` by default (`AMP_CAL_SYRK=syrk` restores legacy `cublasSsyrk`).
  - Hessian RAM auto-budget defaults up to 96 GiB (bounded to 65% of available host RAM) and prints a per-group demotion table if any large-`K` group is demoted.
- **Opt-In Pipeline Stages & CLI Scope**:
  - `--yaqa` (Kronecker-Fisher two-sided weighting), `--kl-polish` (post-encode whole-model row-scale/norm polishing), and `--hess-down-full` (targeted full-Hessian overlays for selected cold `ffn_down_exps` experts) are all **opt-in** flags in `llama-amp-quantize`. Standard/ultra release-eligible builds require `--yaqa --kl-polish` (pass `--draft-encode` when omitting them).
  - `--depth-sample <MIN:MAX>`, `--tmask`, `--damp-floor <float>` (default `0.025`), and `--manifest-out <json>` are opt-in and preserve flag-off behavior.
  - `--pis <f32_K.bin>` (pre-scale vector) is supported only by the standalone `ai4-v3-encode` CLI; `llama-amp-quantize` uses algebraic norm/SwiGLU folding instead and does not expose `--pis`.
  - Verification checks all slabs (`check_all_slabs=true`) using `h_diag`-weighted cosine (with `tiny_row_norm_eps=1e-7` and `0.90` unweighted cosine floor) when calibration diagonal Hessians are available.
- **Probe-Evidence Contract**:
  - `llama-amp-cal` writes one reason-coded record per candidate tensor (`measured`, `below_floor` valued at noise floor, `skipped_stride`, `skipped_ram`, `perturb_fail`) and fails fast if probe context or baseline creation fails.
  - `llama-amp-quantize` fails closed on observed allocatable tensors that have **no** probe record at all, unless `--allow-flat-sens` is explicitly passed.
  - `llama-m5-plan` requires measured sensitivity (`measured` or `below_floor`) for every trunk MoE layer unless `--allow-flat-sens` / `--no-sens` is passed.
  - **Flat sensitivity warning**: combining `--allow-flat-sens` with `--rank-layer-norm` normalizes each layer's gain to sum to `1.0`, making every layer receive an equal share regardless of cross-layer error differences. Use default `--rank-raw` whenever flat sensitivity is used.
- **M5 Planner Defaults (`llama-m5-plan`)**:
  - Defaults to legacy pure-byte budgeting (`--pcie-cost-weight 0`) and raw gain ranking (`--rank-raw`).
  - Experimental PCIe cache-miss modeling requires explicit `--experimental-pcie`, `--cache-gib <G>`, and `--topk <K>`.
  - `llama-m5-plan` is scoped strictly to `nemochonk` models for M5 planning; standalone `--counts-out` works on any MoE `.ampcal` or counts TSV.

---

## Full-depth KL polish

`llama-kl-polish` updates the student file in place only when the rounded checkpoint improves the validation objective. Keep an independent copy for downstream comparisons.

```sh
llama-kl-polish --teacher parent.gguf --student model.gguf --calib docs.txt --fd-check 1
llama-kl-polish --teacher parent.gguf --student model.gguf --calib docs.txt --guard-text guard.txt
```

Separate documents with `<|endoftext|>` (or `<|amp_doc|>` for sessions). Without an explicit marker, the most frequent of three newlines, `\n\n---\n\n` or three CRLF line breaks splits the text, and neighbouring pieces are regrouped into contiguous runs of up to 16 KiB, so a file can only be cut where a run ends. Polish needs at least two distinct documents and partitions them before it samples short windows, prefixes or deep targets. Guard windows that share more than a quarter of their token spans (32 tokens, or a quarter of the sequence length if that is shorter, minimum 8) with training documents are skipped. The built-in snippets repeat within each partition and are useful for smoke tests. Use representative documents for training, an independent guard corpus, and a separate test set for reporting results.

All layers participate by default. The optimizer uses multiplicative norm updates, a four-step warmup and token clipping. Each step's first-order predicted loss change is bounded by the smaller of the batch loss and the median batch loss so far, so an outlier batch cannot take a larger step. Layers predicting less than an equal share keep their full step, and the remaining budget is shared equally by the others. Backtracking evaluates rounded weights on the same batch, which costs additional forward passes. The optional guard compares mean full-vocabulary KL using FP16 teacher logits and allows zero regression by default. This is a separate measurement from the default validation KL over 256 tokens and a pooled tail.

`--loss sym-kl` trains `(1 - w) * KL(p || q) + w * KL(q || p)` over the same 256 tokens and pooled tail, with `w` set by `--rev-kl-w` (default 0.5). Teacher probabilities in the reverse term are floored at 1e-12, which bounds its gradient. Checkpoints are selected on the sym-KL validation loss; the KL256+tail line, `--guard-val-kl` and the full-vocabulary guard report forward KL.

`--calib-chat <path>` mixes an optional corpus of model-native chat-template or reasoning traces alongside `--calib` at `--chat-mix-frac` (default `0.20`, capped at `0.50` so general text stays dominant). Chat documents are partitioned disjointly into train and validation, parsed with special tokens enabled, aligned at position 0 on their first pass so chat headers sit at context start, and excluded from `--guard-text` overlap.

`--fd-check N` performs no file writes. Its exit status reports whether the diagnostic completed. Check the reported sign and random directional errors at both step sizes. A constant loss jump divided by a shrinking step can cross a ratio of one without converging. Row scales can also round back to their original FP16 values. Set `AMP_FD_TSWEEP_LAYERS=0,1` to sweep selected layer indices or `AMP_FD_PROFILE_ONLY=1` to print predicted changes without perturbations. Compare with `--fd-no-fa` to remove flash attention's K/V casts, or set `AMP_TAPE_CPU_BWD=1` for a CPU backward pass with the same student forward. Quantized activations and expert selection can still change discretely.

## Supported Production Formats (`sm_86`)

| Format | Type ID | Nominal bpw | Notes |
|---|---:|---:|---|
| `AIF25_V3` / `AIF25_V3_128` | 155 / 156 | 2.56 / 2.63 | Qualified (`K % 256 == 0` / `K % 128 == 0`); supported by runtime MoE expert cache |
| `AIT2_U2_512` | 128 | 2.03 | Qualified when `K % 512 == 0` |
| `AIT3_U2_512` | 129 | 3.03 | Qualified when `K % 512 == 0` |
| `AIF35_V3` / `AIF35_V3_128` | 157 / 158 | 3.56 / 3.63 | Qualified; guarded off routed MoE experts when expert caching is active (`--allow-aif35-experts` overrides) |
| `AIT4_U2_512` | 130 | 4.03 | Qualified when `K % 512 == 0`; never degrades to retired type 117 |
| `AIT5_U` | 114 | 5.125 | Qualified for `K % 128 == 0` and `M % 16 == 0` |
| `AI65NL` | 131 | 6.63 | Qualified (`K % 128 == 0`, `M % 16 == 0`) |
| `AI8H` | 151 | 8.25 | Qualified (`K % 128 == 0`, `M % 16 == 0`) |
| `MXFP4` / `NVFP4` | 39 / 40 | 4.25 / 4.50 | Native FP4 passthrough / repack |
| `Q6_K` / `Q8_0` | 14 / 8 | 6.56 / 8.50 | Embeddings, structural tensors, and non-aligned shapes |

- Types 113 and 115-121 retain the existing architecture and experimental restrictions.
- Future formats such as `AIT5V` or `HiLo` need CPU and CUDA encode and decode support, round-trip coverage, exact shape and byte checks, and a measured Gaussian SQNR in `amp_floor_fmt` before adding them to the policy, allocation ladder and meter rungs.
- Blocked or incompatible `<= 4.5` bpw format requests fail loudly naming the tensor rather than silently upsizing to `AI65NL`/`Q6_K`/`Q8_0`.

---

## Known Limitations

- **Split-GGUF input**: `llama-amp-cal` loads split GGUFs and optional external `--ple` shards via `llama_model_load_from_splits`. `llama-amp-quantize` currently expects a single consolidated input GGUF (plus optional `--ple` for calibration/polish/smoke). Merge multi-part input GGUFs before quantizing.
- **M5 Planner scope**: `llama-m5-plan` supports `nemochonk` models only; non-`nemochonk` models are refused for M5 planning.

---

## Building & Testing

Encoder tools are compiled when `GGML_BACKEND_DL=OFF` and `GGML_CPU=ON` (with or without `GGML_CUDA=ON`):

```bash
cmake -S . -B build-tools -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=OFF -DGGML_CPU=ON -DGGML_CUDA=OFF -DBUILD_TESTING=ON -DLLAMA_AMP_TRAIN=ON

cmake --build build-tools -j 8 --target \
  llama-amp-cal llama-amp-quantize llama-m5-plan llama-m5-scan llama-hessdown-rank llama-amp-dkl llama-amp-tmask \
  llama-kld-depth llama-kl-polish ai4-v3-encode amp_train_cpu test-amp-train \
  test-amp-quant test-enc-v2 test-encfix-a test-encfix-b test-encfix-c test-v3-encoder-cpu test-cal-ckpt \
  test-dkl-alloc test-hessdown test-kld-topk test-amp-multigpu

ctest --test-dir build-tools --output-on-failure \
  -R "^(test-amp-quant-cpu|test-enc-v2|test-encfix-a|test-encfix-b|test-encfix-c|test-v3-encoder-cpu|test-cal-ckpt|test-dkl-alloc|test-hessdown|test-kld-topk|test-amp-train-cpu|test-amp-multigpu)$"
```

Additional planning & analysis tools:
- `llama-m5-scan`: scans native routed MXFP4 expert matrices (skipping trailing NextN/MTP blocks) to produce `nano-scan.tsv` for `llama-m5-plan`.
- `llama-hessdown-rank`: ranks cold `ffn_down_exps` (layer, expert) pairs for targeted full per-expert Hessian overlay passes (`--hessdown-select`).
- `llama-amp-dkl`: Degrade-One Delta-KL (`dKL / dbytes`) bit-allocator supporting `--mode dkl` and `--mode surrogate`, emitting JSON/TSV allocations, non-expert `--plan-file` plans, and `M5PLAN 2` manifests.
- `llama-amp-tmask`: inspects masked agent-session corpora and exports model-written token masks (produced by `tmask_build.py`).

## References

- **GPTQ:** Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* arXiv:2210.17323.
- **LDLQ / QuIP#:** Tseng, A., Chee, J., Sun, Q., Kuleshov, V., & De Sa, C. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks.* arXiv:2402.04396.
- **QTIP (trellis coding):** Tseng, A., Sun, Q., Hou, D., & De Sa, C. (2024). *QTIP: Quantization with Trellises and Incoherence Processing.* arXiv:2406.11235.
- **YAQA (Kronecker-Fisher / KL refinement):** Tseng, A., Sun, Z., & De Sa, C. (2025). *Model-Preserving Adaptive Rounding.* arXiv:2505.22988.
