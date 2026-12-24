# llamAmpere Native Quantization & Calibration Tools (`tools/amp-quant`)

Native C++/CUDA calibration, bit-allocation planning, and AmpInt+ quantization tools for models supported by llamAmpere (`sm_86` Ampere GPUs and CPU fallback). Zero Python or PyTorch runtime dependencies.

For a plain-English overview of how the encoder works, a quick start and the format table, see [docs/amperinteger-encoder.md](../../docs/amperinteger-encoder.md).

## Workflow Overview

1. **Calibrate (`llama-amp-cal`)**: collects input Hessians (`H = X^T X`), routing counts / gate mass (for MoE models), graph topology, and per-tensor sensitivity probes into an `.ampcal` file.
2. **Plan MoE Expert Tiers (`llama-m5-plan`, NemoChonk only)**: builds a per-expert hot/cold tier plan (`.m5plan`) or exports routing counts (`--counts-out`) for runtime expert-cache priors.
3. **Quantize (`llama-amp-quantize`)**: runs MCKP mixed-precision bit allocation, algebraic norm/SwiGLU folding, optional YAQA Kronecker-Fisher / KL polish, resumable shard encoding, slab verification, and atomic GGUF emission.

---

## Quick Start

### Dense or Standard MoE Model (One-Command or Two-Step)

```bash
# Step 1: Calibrate (Hessians + sensitivity probes; Pass-1 checkpointing is ON by default)
llama-amp-cal -m model-bf16.gguf -o model.ampcal --tokens 1048576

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

## Supported Production Formats (`sm_86`)

| Format | Type ID | Nominal bpw | Notes |
|---|---:|---:|---|
| `AIF25_V3` / `AIF25_V3_128` | 155 / 156 | 2.56 / 2.63 | Qualified (`K % 256 == 0` / `K % 128 == 0`); supported by runtime MoE expert cache |
| `AIT2_U2_512` | 128 | 2.03 | Qualified when `K % 512 == 0` |
| `AIT3_U2_512` | 129 | 3.03 | Qualified when `K % 512 == 0` |
| `AIF35_V3` / `AIF35_V3_128` | 157 / 158 | 3.56 / 3.63 | Qualified; guarded off routed MoE experts when expert caching is active (`--allow-aif35-experts` overrides) |
| `AIT4_U2_512` | 130 | 4.03 | Qualified when `K % 512 == 0`; never degrades to retired type 117 |
| `AI65NL` | 131 | 6.63 | Qualified (`K % 128 == 0`, `M % 16 == 0`) |
| `AI8H` | 151 | 8.25 | Qualified (`K % 128 == 0`, `M % 16 == 0`) |
| `MXFP4` / `NVFP4` | 39 / 40 | 4.25 / 4.50 | Native FP4 passthrough / repack |
| `Q6_K` / `Q8_0` | 14 / 8 | 6.56 / 8.50 | Embeddings, structural tensors, and non-aligned shapes |

- Retired format IDs `113–121` (`AIT2P`, `AIT5_U`, `AIT2_U`, `AIT3_U`, `AIT4_U`, `AIF25_U`, `AIT2P_U`) are blocked across all allocation, bucket-split, M5 tier, plan-file, and emission gates (with an Inkling-only experimental override when `general.architecture == "inkling2"` and `--allow-exp-formats` is passed).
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
  test-dkl-alloc test-hessdown test-kld-topk

ctest --test-dir build-tools --output-on-failure \
  -R "^(test-amp-quant-cpu|test-enc-v2|test-encfix-a|test-encfix-b|test-encfix-c|test-v3-encoder-cpu|test-cal-ckpt|test-dkl-alloc|test-hessdown|test-kld-topk|test-amp-train-cpu)$"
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
