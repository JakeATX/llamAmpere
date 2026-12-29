# AmperInteger (AI+) encoder

The AmperInteger encoder turns a BF16/F16 GGUF into a smaller GGUF whose weights use the AI+ formats, a family of
integer and trellis formats laid out for the tensor cores of Ampere-class GPUs (`sm_86`, RTX 30-series). It is native
C++/CUDA, has a CPU fallback, and needs no Python or PyTorch at run time.

This page explains how the encoder works, how to run it, which formats it emits, and the trade-offs we chose on purpose.
Tool-level flags and policies are listed in [`tools/amp-quant/README.md`](../tools/amp-quant/README.md).

## How it works

In plain English: we first measure how the model actually uses each weight on real text. Then we spend more bits where
mistakes hurt and fewer where they do not. Next we round each weight matrix in a way that cancels the error it
introduces. Finally we can optionally fine-tune a few free parameters so the small model's output distribution matches
the original's.

More precisely, the pipeline has five stages:

1. **Reusable calibration pass (`llama-amp-cal`).** The model runs over a calibration corpus (your own text with
   `-f`, or a built-in mixed corpus). For every linear layer the pass accumulates the input second moment
   `H = XᵀX` (the proxy Hessian of the layer's squared output error). For MoE models it also records per-expert routing
   counts and gate mass. Optional sensitivity probes perturb one tensor at a time and measure the KL divergence of the
   output distribution. Everything goes into one `.ampcal` file, which can be reused for any number of encodes and
   bit-rates of the same model. Long runs checkpoint and resume automatically.
2. **Hessian sensitivity map.** From the `.ampcal` file the quantizer derives a per-tensor cost curve: the expected
   output error at each candidate format, weighted by the measured sensitivity.
3. **Ampere-aligned mixed recipe.** A multiple-choice knapsack allocator picks one format per tensor so the total
   error is minimised under a byte budget (`--bpw`, `--target-bytes`, or a VRAM target with `--target-vram`). Only
   formats whose block shape fits the tensor are candidates (see the alignment column below). Embeddings and small
   structural tensors stay at Q6_K/Q8_0 or full precision. By default a global cross-layer Lagrangian allocator then
   re-solves the same candidates under the same budget, and may split a tensor by rows (HiLo: the most sensitive rows in
   the higher of two formats) or, on MoE layers with ranked per-expert routing, split the routed experts into a hot and
   a cold bank. `--no-global-alloc` keeps the knapsack plan, `--no-hilo` disables row splits, `--max-expert-codes 1`
   keeps one format per expert tensor. `--dry-run` prints the full plan and its exact size before any encoding. A dry
   run reads no weights, so it sizes HiLo splits on uniform rows; the encode ranks the rows and may split differently
   within the same budget (`--row-sens-file` gives both the same ranking).
4. **Hadamard-rotated trellis / integer encode.** Each weight matrix is rotated by a sign-flipped, normalised
   Walsh–Hadamard transform (128 or 256 wide), which spreads outliers evenly across a block. It is then rounded with
   Hessian-aware error feedback: block LDLQ (the GPTQ/QuIP# family) across 128-column blocks, plus a Viterbi search
   inside each block for the trellis formats. Every encoded slab is decoded again and checked against the original
   (Hessian-weighted cosine) before the file is written.
5. **Optional KL-guarded polish.** `--kl-polish` (or the standalone `llama-kl-polish` on a finished file) trains only
   the norm weights and the existing FP16 per-row scales (biases optionally) against the original model's logits. This
   adds zero bytes. The result is kept only if the held-out validation loss improves; otherwise the file is left as it
   was.

Optionally, `--yaqa` replaces the one-sided `H = XᵀX` weighting with a two-sided Kronecker-factored Fisher estimate
for the tensors it covers (see *Trade-offs*).

Outputs are written atomically. Each output records its provenance (calibration identity, quality mode, polish state,
draft flag) in GGUF metadata, and `llama-amp-quantize --check-release <file>` tells you whether a file was produced by
the full pipeline.

## Quick start

```bash
# 1. Calibrate once per model (Hessians, routing counts, sensitivity probes).
#    Use your own representative text with -f for anything you plan to ship.
llama-amp-cal -m model-bf16.gguf -f calib.txt -o model.ampcal

# 2. Dry run: print the per-tensor format plan, the exact output size and the bit breakdown.
#    Either fit a VRAM budget with a reserved context ...
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --target-vram 24g --ctx 256k --dry-run
#    ... or pick a bit-rate.
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 --dry-run

# 3. Encode (full pipeline: two-sided weighting + KL polish).
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard -o model-ai46.gguf

#    Faster iteration: skip YAQA and the polish. The file is marked as a draft.
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 --draft-encode -o model-ai46-draft.gguf

# 4. Verify.
llama-amp-quantize --check-release model-ai46.gguf          # exit 0 only for a full-pipeline, non-draft file
llama-perplexity -m model-bf16.gguf -f eval.txt --kl-divergence-base base.kld
llama-perplexity -m model-ai46.gguf -f eval.txt --kl-divergence-base base.kld --kl-divergence
```

Presets are available for common targets: `--preset small35 | balanced46 | dense55 | hq65 | agentic`. A preset is a
production recipe: unless `--draft-encode` or `--scalar-sketch` is given it also turns on `--yaqa` and `--kl-polish`
(deep polish sequences, KL guard on a built-in general-domain text unless `--guard-text` is given). `--no-yaqa` and
`--no-kl-polish` opt out of either step; the file is then a draft and needs `--draft-encode`. KL polish runs through
HiLo weights and leaves their row scales unchanged. When `llama-amp-quantize` detects a routed MoE model
(`expert_count > 0` or 3D `*_exps.*` tensors), it automatically selects the `moe4m` calibration tier
(`4,194,304` calibration tokens / `1,048,576` YAQA tokens) unless `--cal-tier`, `--cal-tokens`, or `--yaqa-tokens` is
passed explicitly (standalone `llama-amp-cal` still takes `--cal-tier moe4m`).

Multilingual calibration presets are available via `--cal-preset <lang>-1m|4m` (with `--cal-pack-dir <dir>` or
`AMP_CAL_PACK_DIR`) across 10 primary languages: Mandarin (`zh-hans`), Cantonese (`yue`), Spanish (`es`), Russian
(`ru`), Japanese (`ja`), Korean (`ko`), French (`fr`), German (`de`), Italian (`it`), and Arabic (`ar`). Each pack
allocates 54% to its primary language across technical prose, STEM/math prose, topic-grouped long-document RAG,
templated structured JSON tool-calling, and general prose, while keeping 28% multi-language coding/tool-use and an
18% English technical anchor. Run `--list-cal-presets` to view all 20 presets (`1,048,576` tokens for `1m`,
`4,194,304` for `4m`); when `SHA256SUMS.txt` is present in the pack directory, checksums are verified fail-closed
(rejecting dangling symlinks, unreadable, empty, malformed, duplicate, unlisted, or mismatched entries, and warning to
stderr if the manifest is absent). All 20 packs and `SHA256SUMS.txt` are available at
[jakeatx/AmpInteger-Plus-Calibration (`corpora/multilingual`)](https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration/tree/main/corpora/multilingual); for
English-centric calibration, pass `-f <calib.txt>` directly.

## Multi-GPU encoding (RTX 3090s)

One encoder worker already uses all of an RTX 3090's compute but only about 0.5-4 GiB of its VRAM. To encode faster, add
GPUs, not processes per GPU. `--gpus` starts exactly one worker per card and merges the result into one file:

```bash
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 \
  --yaqa --kl-polish --quality standard --gpus 0,1,2,3 -o model-ai46.gguf    # or --auto-multi-gpu for every visible GPU
```

Calibration is the step that needs VRAM. Run `llama-amp-cal` once, on a bigger GPU if necessary, and reuse the `.ampcal`
file for every encode. The [multi-GPU guide](../tools/amp-quant/README.md#multi-gpu-encoding-rtx-3090) has the VRAM table
per model size, how to resume, and how to split an encode across several machines.
## Formats

Sizes are taken from the GGML type table (`ggml/src/ggml.c`). "Block" is the run of weights along K (the input
dimension) that shares one encoding unit. The AI+ formats are additionally grouped into 16-row slabs so that one slab
maps onto tensor-core MMA tiles.

| Format | GGML type | Block along K | Bytes per row-block | bpw | Encoding | Needs |
|---|---:|---:|---:|---:|---|---|
| `AIT2_U2_512` | 128 | 512 | 130 | 2.03 | Hadamard + trellis | `K % 512 == 0` |
| `AIF25_V3` | 155 | 256 | 82 | 2.5625 | Hadamard-256 + trellis (46 levels) | `K % 256 == 0` |
| `AIF25_V3_128` | 156 | 128 | 42 | 2.625 | Hadamard-128 + trellis (46 levels) | `K % 128 == 0` |
| `AIT3_U2_512` | 129 | 512 | 194 | 3.03 | Hadamard + trellis | `K % 512 == 0` |
| `AIF35_V3` | 157 | 256 | 114 | 3.5625 | Hadamard-256 + trellis (61 levels) | `K % 256 == 0` |
| `AIF35_V3_128` | 158 | 128 | 58 | 3.625 | Hadamard-128 + trellis (61 levels) | `K % 128 == 0` |
| `AIT4_U2_512` | 130 | 512 | 258 | 4.03 | Hadamard + trellis | `K % 512 == 0` |
| `AIT4V_U2_512` | 133 | 512 | 258 | 4.03 | Hadamard + vector trellis (lower error than AIT4_U2_512 at equal bytes; `--no-ait4v` removes it) | `K % 512 == 0` |
| `AIT5V_U2_512` | 132 | 512 | 322 | 5.03 | Hadamard + vector trellis | `K % 512 == 0` |
| `S4G64` | 152 | 64 | 34 | 4.25 | rotated signed INT4, FP16 scale per row per 64 | `K % 64 == 0`, `M % 16 == 0` |
| `AI65NL` | 131 | 128 | 106 | 6.625 | Hadamard + non-linear (base-45) grid | `K % 128 == 0`, `M % 16 == 0` |
| `AI8H` | 151 | 128 | 132 | 8.25 | Hadamard + INT8 with 4-bit sub-scales | `K % 128 == 0`, `M % 16 == 0` |
| `MXFP4` | 39 | 32 | 17 | 4.25 | FP4 (E2M1) + shared E8M0 exponent | passthrough / repack |
| `NVFP4` | 40 | 64 | 36 | 4.5 | FP4 (E2M1) + E4M3 scale per 16 | passthrough / repack |
| `Q6_K` / `Q8_0` | 14 / 8 | 256 / 32 | 210 / 34 | 6.5625 / 8.5 | standard GGML | embeddings, structural, unaligned shapes |

A tensor whose shape does not fit a format's alignment is never padded into it. The allocator chooses the next format
that does fit, and if a requested low-bit format cannot be used it reports the tensor by name instead of silently
upsizing.

## Trade-offs we chose on purpose

- **One-sided Hessian by default, two-sided only where it pays.** `H = XᵀX` captures how inputs excite a weight, not
  how errors propagate to the loss. A full two-sided (input × output-gradient) Hessian is more accurate, but for a MoE
  model it would need a K×K and an N×N matrix per expert, which does not fit in consumer RAM. Large MoE expert groups are
  therefore stored as one shared full Hessian plus a per-expert diagonal (or a per-expert diagonal only, for
  unaligned down-projections). `--yaqa` adds a Kronecker-factored two-sided estimate where memory allows. Targeted
  full per-expert Hessians can be collected for selected cold experts in a second, smaller pass (`--hessdown-select`
  in `llama-amp-cal`, `--hess-down-full` in `llama-amp-quantize`). The result is close to the full method's quality at
  a fraction of its memory.
- **Tile-aligned formats instead of unconstrained per-tensor variable rate.** Every AI+ format is a fixed block shape
  that decodes straight into tensor-core tiles. Bit-rate varies between tensors (the mixed recipe) and, with a HiLo
  split, between two row groups of one tensor, each a whole tile-aligned format with a CUDA kernel; it never varies
  inside a row. A free per-channel variable rate can give a slightly lower error per byte, but it costs decode speed,
  and on our target cards decode speed is a shipping requirement, not a nice-to-have.
- **Consumer-GPU practicality.** Calibration and encoding are sized for a single consumer GPU plus host RAM, with
  checkpoint/resume for long runs and a CPU path for every stage. Where a more exact method would need datacenter
  memory, we use the approximations above. The file's metadata records which optional stages ran (YAQA, polish,
  draft, degraded calibration) and the calibration hash, so you can always tell how a file was made.

## References

- GPTQ: Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, arXiv:2210.17323.
- QuIP# (Hadamard incoherence, LDLQ): Tseng et al., arXiv:2402.04396.
- QTIP (trellis-coded quantization): Tseng et al., arXiv:2406.11235.
- YAQA (Kronecker-factored, model-preserving rounding): Tseng et al., arXiv:2505.22988.
