# llamAmpere Native Quantization & Calibration Tools (`tools/amp-quant`)

Native C++/CUDA calibration, bit-allocation planning, and AmpInt+ quantization tools for models supported by llamAmpere (`sm_86` Ampere GPUs and CPU fallback). Zero Python or PyTorch runtime dependencies.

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

# Step 2: Quantize to target bits-per-weight or VRAM budget
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 -o model-amp46.gguf
```

### NemoChonk (Mistral 5 Nano) Per-Expert Hot/Cold Split

```bash
# Step 1: Calibrate (or run a probe-only pass with --reuse-hess on an existing .ampcal)
llama-amp-cal -m nano-mxfp4.gguf -o nano.ampcal --tokens 1048576

# Step 2: Compute protected non-expert budget ceiling (optional, recommended)
llama-amp-quantize -m nano-mxfp4.gguf --cal nano.ampcal --m5-budget-only \
  --target-vram 12g --m5-budget-out nano-budget.txt

# Step 3: Build per-expert hot/cold plan (legacy pure-byte + raw ranking defaults)
llama-m5-plan -m nano-mxfp4.gguf --cal nano.ampcal --topk 8 \
  --hot mx4 --cold aif25 --budget-file nano-budget.txt \
  --err-table nano-scan.tsv --out nano.m5plan

# Step 4: Quantize with the M5 plan
llama-amp-quantize -m nano-mxfp4.gguf --cal nano.ampcal --m5-plan nano.m5plan \
  --agentic-protect --keep-structural-full -o nano-out.gguf
```

---

## Safe Defaults & Policies

- **Calibration Checkpointing & Probe Journal (ON by default)**:
  - `llama-amp-cal` writes atomic Pass-1 checkpoints to `<out>.ckpt` (default every 100K tokens or 15 min) and resumes automatically if a matching checkpoint exists.
  - Sensitivity probes write a resumable journal to `<out>.probes`.
  - Pass `--no-ckpt` to disable checkpointing, `--keep-ckpt` to keep checkpoints after completion, or `--ckpt-strict` to fail on any incomplete stage.
  - CUDA Gram accumulation uses `cublasSgemm` by default (`AMP_CAL_SYRK=syrk` restores legacy `cublasSsyrk`).
  - Hessian RAM auto-budget defaults up to 96 GiB (bounded to 65% of available host RAM) and prints a per-group demotion table if any large-`K` group is demoted.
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
  -DGGML_BACKEND_DL=OFF -DGGML_CPU=ON -DGGML_CUDA=OFF -DBUILD_TESTING=ON

cmake --build build-tools -j 8 --target \
  llama-amp-cal llama-amp-quantize llama-m5-plan llama-m5-scan ai4-v3-encode \
  test-amp-quant test-enc-v2 test-encfix-a test-encfix-b test-encfix-c test-v3-encoder-cpu test-cal-ckpt

ctest --test-dir build-tools --output-on-failure \
  -R "^(test-amp-quant-cpu|test-enc-v2|test-encfix-a|test-encfix-b|test-encfix-c|test-v3-encoder-cpu|test-cal-ckpt)$"
```
