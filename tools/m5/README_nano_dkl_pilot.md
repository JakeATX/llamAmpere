# NemoChonk (Mistral 5 Nano) Delta-KL Pilot Runbook

This runbook documents the **Degrade-One Delta-KL (`dKL / dbytes`) bit-allocator** (`llama-amp-dkl`) pilot on **Mistral 5 Nano (`95B-A7B`, `41.2954 GiB` exact = `44,340,565,248 B`)** using **end-to-end output-logit Forward-KL** on coding, agentic, and RAG trajectories rather than layer-local MSE proxies.

> **Status:** Stages 0 through 4 are wired end-to-end with Hessian-weighted batch slab pre-population (`ai4-v3-slice-bench`), read-only `AIF35_V3` dequantization in `tools/amp-train`, baseline-subtracted Forward-KL probing, disk-backed teacher hidden states for Stage 4 memory safety, exact GGUF splicing, and CPU self-tests. Stage your native model, `.ampcal` calibration file, reference `AIF25_V3` GGUF, and evaluation trajectories before launching a GPU session. Terminate the GPU instance immediately when finished or idle.

---

## 1. Byte-Budget Accounting (3.56 bpw Reference File)

- **Target total file size:** `44,340,565,248 B` (`41.2954 GiB`), `1,159` tensors, `data_off = 19,254,624 B`.
- **Trunk layout:** `32` GDN + `8` DSA = `40` trunk blocks (`4` dense: `blk.{0,1,38,39}`; **`28` MoE layers** x `512` experts = **`14,336` trunk expert pairs**). `blk.40` is the speculative draft MTP block (`2 x 512` experts).
- **Trunk expert slice sizes and deltas (`[768, 4096]` up + `[4096, 768]` down = `6,291,456` params/pair):**
  - `MXFP4`: `1,671,168 B`/mat (`3,342,336 B` = `3.1875 MiB`/pair)
  - `AIF35_V3`: `1,400,832 B`/mat (`2,801,664 B` = `2.6719 MiB`/pair)
  - `AIF25_V3`: `1,007,616 B`/mat (`2,015,232 B` = `1.9219 MiB`/pair)
  - `MXFP4 -> AIF35_V3`: `-540,672 B`/pair (`-0.5156 MiB`/pair)
  - `AIF35_V3 -> AIF25_V3`: `-786,432 B`/pair (`-0.7500 MiB`/pair)
  - `MXFP4 -> AIF25_V3`: `-1,327,104 B`/pair (`-1.2656 MiB`/pair)
  - Reclaiming `blk.40` (`MXFP4 -> AIF25_V3`, calibrated): **`-648.00 MiB`** exact (`= 512` trunk pairs).

### Non-Expert Movable Headroom vs Reference Baseline

| Category | Count | Current | Cur (MiB) | `-> AI8H` | `-> AI65NL` | `-> AIT5_U`* | `-> AIT4_U2_512` | `-> AIF35_V3` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| GDN + DSA `attn` (`176 AI65NL + 16 BF16`) | 192 | mix | 1,733.25 | +407.62 | -14.06 | -403.31 | -687.14 | -808.78 |
| `ffn_{up,down}_shexp` | 56 | `AI65NL` | 556.50 | +136.50 | 0.00 | -126.00 | -217.88 | -257.25 |
| Dense trunk FFN (`blk.{0,1,38,39}`) | 8 | mix | 188.16 | +108.84 | +50.34 | -3.66 | -43.03 | -59.91 |
| `ffn_latent_{up,down}` | 56 | `BF16` | 252.00 | -122.06 | -147.66 | -171.28 | n/a (`K=768`) | -195.89 |
| `output.weight` | 1 | `AI8H` | 792.00 | 0.00 | -156.00 | -300.00 | -405.00 | -450.00 |
| `token_embd.weight` (pinned default) | 1 | `Q8_0` | 816.00 | -24.00 | -180.00 | -324.00 | -429.00 | -474.00 |
| `ffn_gate_inp` routers (pinned default) | 28 | `F32` | 168.00 | -124.69 | -133.22 | -141.09 | -146.84 | -149.30 |

\* `AIT5_U` (type ID `114`) is blocked on `nemochonk` by `amp_fmt_is_allowed()` unless `--allow-exp-formats` is passed explicitly.

Across the **313 movable non-expert tensors** (`3,521.91 MiB` / `3.4394 GiB`), total swing is **`+652.97 MiB` upgrade** (`-> AI8H`, latent kept `BF16`; `+771.84 MiB` for `Q8_0`) to **`-1,251.70 MiB` downgrade** (`-> AIT4_U2_512`, latent/output `-> AI65NL`) -- **`1,904.67 MiB` (`1.8600 GiB`) peak-to-trough headroom** (or **`2,130.80 MiB` / `2.0809 GiB`** if `AIF35_V3` is allowed on non-experts), plus **`648.00 MiB`** freed from `blk.40`.

---

## 2. Required Inputs

- Native `MXFP4` / `BF16` teacher GGUF (`~55.8 GiB`, single consolidated file)
- Reference `AIF25_V3` student GGUF (`41.2954 GiB`, used as base for splicing delta slabs)
- Calibrated `.ampcal` file (`~20.44 GiB`, real input Hessians and routing counts)
- Held-out evaluation trajectory directory (`<eval-dir>/traj/{coding,agentic,rag}.{i32,u8}`, `4,096` scored tokens/domain = `12,288` total, disjoint from calibration data)
- Per-expert proxy TSVs: gate-squared TSV, scan proxy TSV, and routing-counts TSV

---

## 3. Pilot Arms (Both `41.2954 GiB` Exact, `blk.40` Calibrated `AIF25_V3`)

1. **Arm 1 (2-way expert tiers):**
   - Experts: `MXFP4 <-> AIF25_V3` (`14,336` trunk pairs)
   - Non-experts: `BF16 / Q8_0 / AI8H / AI65NL / AIT4_U2_512` (pinned: `token_embd`, norms, `hc_*`, `ssm_conv1d`, `ffn_gate_inp`, `blk.40`)
   - Outputs: `M5PLAN 2` + non-expert `--plan-file` + `arm1_dkl_plan.json`
   - Note: `llama-amp-quantize` forbids passing `--m5-plan` and `--plan-file` together in one invocation; apply each output through its matching workflow or use `splice_dkl_gguf()` in Stage 4.
2. **Arm 2 (3-way expert tiers):**
   - Experts: `MXFP4 <-> AIF35_V3 <-> AIF25_V3` (`14,336` trunk pairs)
   - Non-experts: same movable pool as Arm 1 (plus optional `AIF35_V3` on `ffn_latent` / `dense_ffn`)
   - Outputs: `arm2_dkl_plan.json` + `arm2_dkl_plan.tsv`

---

## 4. Hybrid Probe Stages and Disk Budget

An 80 GB GPU holds the full native teacher (or `41.30 GiB` student) in HBM and runs **tail-only** forward passes from cached layer inputs `h_{L-1}`.

| Stage | Work |
|---|---|
| **0. Smoke** | Verify inputs, load teacher + cache `h_{L-1}`, run 1 non-expert + 1 MoE layer swap (`256` tok), verify finite non-zero `dKL` and baseline self-KL |
| **1. Exact Non-Experts** | `313` movable non-expert tensors x ladder steps on `1,024` scored tok/dom, tail-cached baseline-subtracted Forward-KL |
| **2. Exact Layer-Level MoE** | `28` MoE layers x `3` transitions (`MX->35`, `35->25`, `MX->25`) = `84` tail passes; distribute per-expert via calibrated routing weight x Hessian proxy error |
| **3. Contested Boundary Refresh** | Run `llama-amp-dkl --mode surrogate` pass 1, then re-probe boundary experts around the target cutoff (micro-batches of 8-16) and top contested non-experts |
| **4. Splice + Full Eval** | Persist teacher hidden states to disk, free teacher before loading Arm 1 and Arm 2 one at a time (compact per-tier stacks for Arm 2), evaluate full `12,288`-tok trajectories |

### Peak Disk Note (`--prepopulate-slabs`)

Batch-encoding all 313 movable non-experts, all 56 trunk MoE stacks (`AIF35_V3` + `AIF25_V3`), and `blk.40` (`AIF25_V3`) once per tensor via `ai4-v3-slice-bench --mode auto_blk8 --cal <ampcal> --warmup 0 --reps 1 --verify 1` uses exact production Hessians and eliminates per-slice subprocess spawns:

- **Peak disk estimate:** `~169 GiB` during `--prepopulate-slabs` (`55.8 GiB` native + `20.4 GiB` `.ampcal` + `~12.5 GiB` non-exp slabs + `~37.4 GiB` trunk `AIF35_V3` + `~26.9 GiB` trunk `AIF25_V3` + `~1.0 GiB` `blk.40` `AIF25_V3` + `~15 GiB` build/env). Delete `<cal.ampcal>` after pre-population and before Stage 4 splices the output GGUFs (`~41.3 GiB` each).

---

## 5. Commands

Replace `/path/to/work` with your local working directory (with `>= 180 GiB` free disk).

```bash
WORK=/path/to/work

cmake -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80-real;86-real" -DLLAMA_AMP_TRAIN=ON -DLLAMA_CURL=OFF
# Override CMAKE_CUDA_ARCHITECTURES for other GPUs (e.g. "90-real" for Hopper, "120-real" for Blackwell).
cmake --build "$WORK/build" -j"$(nproc)" --target amp_train ggml-base llama-amp-dkl ai4-v3-slice-bench

python3 tools/m5/dkl_probe_nano.py \
  --prepopulate-slabs \
  --teacher-gguf "$WORK/in/native-mxfp4.gguf" \
  --cal "$WORK/in/model.ampcal" \
  --slice-bench-bin "$WORK/build/bin/ai4-v3-slice-bench" \
  --student-aif25-gguf "$WORK/in/student-aif25.gguf" \
  --lib-dir "$WORK/build/bin" \
  --swap-dir "$WORK/slabs"

# Free ~20.4 GiB before Stage 4 splice:
rm -f "$WORK/in/model.ampcal"
```

### End-to-End Run (`--stage all`, Stages 0 -> 4, Crash-Resumable)

```bash
AMP_TRAIN_LIB="$WORK/build/bin/libamp_train.so" PYTHONPATH=tools/amp-train \
python3 tools/m5/dkl_probe_nano.py \
  --stage all \
  --teacher-gguf "$WORK/in/native-mxfp4.gguf" \
  --student-aif25-gguf "$WORK/in/student-aif25.gguf" \
  --e21-dir "$WORK/eval_traj" \
  --gatesq-tsv "$WORK/in/gatesq.tsv" \
  --scan-proxy-tsv "$WORK/in/scan_proxy.tsv" \
  --counts-tsv "$WORK/in/counts.tsv" \
  --dkl-bin "$WORK/build/bin/llama-amp-dkl" \
  --lib-dir "$WORK/build/bin" \
  --out-dir "$WORK/out" \
  --swap-dir "$WORK/slabs" \
  --require-weighted \
  --domains coding,agentic,rag \
  --score-tokens 1024 \
  --eval-tokens 4096 \
  --boundary-experts 512 \
  --boundary-batch 16
```

`--require-weighted` enforces Hessian-weighted slab provenance even after deleting `model.ampcal` (and is also auto-enabled whenever `--swap-dir` contains `ai4_v3_slice_bench_auto_blk8_cal` slabs). By default, missing ladder rungs fail closed (`--require-all-rungs`); pass `--allow-missing-rungs` only for diagnostic subsets. `done.jsonl` resume records are keyed by run arguments (SHA-256 `run_key`) and tolerate a truncated trailing line.

### Manual Allocation Example

```bash
python3 tools/m5/dkl_probe_nano.py --build-hybrid-probes \
  --nonexp-tsv "$WORK/out/stage1_nonexp.tsv" --layer-dkl-tsv "$WORK/out/stage2_layers.tsv" \
  --gatesq-tsv "$WORK/in/gatesq.tsv" --scan-proxy-tsv "$WORK/in/scan_proxy.tsv" \
  --counts-tsv "$WORK/in/counts.tsv" --arm 2way --out-tsv "$WORK/out/probes_arm1.tsv"

# --target-bytes is the sum over the MOVABLE units in probes_arm1.tsv, NOT the total GGUF file size.
# Compute: MOVABLE_BUDGET = 44340565248 - data_off - pinned_nonexp_bytes - blk40_aif25_bytes.
"$WORK/build/bin/llama-amp-dkl" \
  --model "$WORK/in/native-mxfp4.gguf" \
  --probes "$WORK/out/probes_arm1.tsv" --mode surrogate --ladder nano_2way \
  --target-bytes "$MOVABLE_BUDGET" --domain-weights coding=1,agentic=1,rag=1 \
  --convexify-hull --fill-slack --check-fmt-policy --arch nemochonk \
  --out-json "$WORK/out/arm1_dkl_plan.json" --out-tsv "$WORK/out/arm1_dkl_plan.tsv" \
  --emit-plan-file "$WORK/out/arm1_nonexp.plan" --emit-m5plan "$WORK/out/arm1.m5plan"
```

Replace `--arm 2way` / `nano_2way` with `--arm 3way` / `nano_3way` and drop `--emit-m5plan` for Arm 2. Pass `--mode dkl` only when every edge in the TSV comes from direct exact `dKL` measurement rather than layer-distributed surrogate allocation.
