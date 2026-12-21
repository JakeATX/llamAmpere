# `-sm tensor` support matrix

What `--split-mode tensor` does with each feature in this fork, taken from the source (paths below). Use it with
[multi-gpu.md](multi-gpu.md) (the split modes and NCCL) and [p2p-unlock.md](p2p-unlock.md) (direct card-to-card copies).
Most of these limits are reported only as one log line at startup. Search the log for the tag in brackets.

## Features

| Feature | Under `-sm tensor` | Switch | Source |
|---|---|---|---|
| **Models** | Every architecture except a fixed deny-list. Denied: Apertus, Clover-MoE, Zaya1, Grok, MPT, Bloom/Jais/Refact (ALiBi), PLaMo2, MiniCPM3, Gemma-3n, Mamba/Mamba2/Jamba/Falcon-H1, OLMo2, OLMoE, DeepSeek2/3.2, HY-V4(-Flash), dots3-note, Xing4, GLM-DSA, BitNet, T5, Cohere-ASR-v2, Nemotron-H(-MoE), Granite-Hybrid, MiniMax-01/M2/M3, Mistral4/Mistral-Large4, Mellum, Flint, Laguna, Kimi-Linear/K3/K3.1, BailingMoE3, Raon1-mini, Qwen3-TTS, Limite, NemoChonk. A denied model stops with *"LLAMA_SPLIT_MODE_TENSOR not implemented for architecture"*. Use `-sm layer` | — | `src/llama-arch.cpp` `llm_arch_supports_sm_tensor` |
| Inkling 2 | Opt-in. Attention is replicated and routed experts are split on the hidden axis. The reduce wire defaults to F32 (exact) | `LLAMA_INK_TSPLIT=1` | `src/llama-arch.cpp`, `allreduce.cu` |
| DeepSeek-V4.1 | Optional expert-parallel (EP2) path, with the reduce wire forced to F32 | `LLAMA_DSV41_EP2=1`; `GGML_CUDA_AR_BF16_THRESHOLD` set by the user wins | `src/llama-model.cpp` (EP2) |
| Hadamard-folded weights (`prism.hadamard`) | Refused. Use `-sm layer` | — | `src/llama-model.cpp` |
| Flash attention | Required. `-fa auto` turns it on, and `-fa off` is an error | — | `src/llama-context.cpp` |
| **Fit (`--fit`)** | Supported. Every card holds a slice of every layer, so only the context is fitted, against the **smallest** card. If the model does not fit at the minimum context, fit stops (layer placement is never changed) | `LLAMA_FIT_SM_TENSOR=0` = old refusal | `common/fit.cpp` |
| KV cache, SJ-KVaRN | Supported. Qwen 3.5 and Gemma 4 split attention by KV heads across the cards by default. The split falls back to replicated attention with one log line under `--no-kv-offload`, `--sjkvarn-edge-layers`, `--sjkvarn-transform`, the KV stream arena, `LLAMA_ELASTIC_KV`, `-ngl` below all layers, or `-ot` on attention weights | `LLAMA_TSPLIT_SJKV_HEADS=0` off, `=1` forces the split (named errors) | `common/common.cpp` `common_sjkv_heads_veto`, `src/llama-model.cpp` |
| `--kv-gpu-tokens` (QSA) | Its implicit default is cleared, because QSA layers sit on the split device | — | `common/arg.cpp` |
| GDN replay (`--gdn-replay`) | Not split yet. Falls back to snapshot rollback with a warning | `LLAMA_SM_TENSOR_GDN_REPLAY=1` keeps replay | `src/llama-context.cpp`, `src/llama-memory-recurrent.cpp` |
| **Backend sampling** | The **draft** (MTP) sampler runs on the first card by default. Target sampling stays on the CPU, except for the sharded top-k path (on by default), where each card takes the top-k of its own slice of the logits and the first card merges them. The sampler card is not used, and sampling goes to the CPU with a `[TSPLITBS]` warning, when any weight other than the token embedding is in host memory: `-ot`, `--cpu-moe`, or `-ngl` below all layers | `LLAMA_TSPLIT_BACKEND_SAMPLER` unset/`1` = draft only, `2` = every context, `0` = off; `LLAMA_TSPLIT_TOPK_SHARD=0` = off | `src/llama-context.cpp` |
| **Draft vocab map** (`--spec-draft-vocab-map`) | Used by default. The shortlisted head rows are copied, unsplit, to the sampler card. Not applied, and the draft scores the full head (`[TSPLITVOCAB]` warning), when the sampler card is off or the head has no plain rows (EXL3/AI+ slab types that cannot be cut into rows, a Hadamard-rotated head, or a head with a scale tensor). Built-in maps exist only for qwen35/qwen4exp; Gemma 4 has none | `LLAMA_TSPLIT_DRAFT_VOCAB=0` = off | `src/llama-context.cpp` |
| Separate draft model | Shared DFlash/DSpark drafters are pinned to one card by default (no cross-card reduces). An MTP head stays split with the target | `GGML_TS_DRAFT_ONE_CARD=<card index>\|off` | `common/speculative.cpp` |
| **DENSE_TC** (bf16 tensor-core prompt matmuls) | Same rule as on one card: off unless set. It only fires for a prompt batch of at least `GGML_CUDA_DENSE_TC_MIN` tokens (default 4096), and that batch is the **`-ub`**, so the default `-ub 2048` never reaches it (see the thresholds below). Dense Q4_K/Q5_K/Q6_K/IQ4_XS only, MoE experts excluded. Each card runs its own probe; the `[DENSE_TC]` line is trace level (`-lv 4`) | `GGML_CUDA_DENSE_TC=1` forced, `-1` auto probe | `ggml/src/ggml-cuda/dense-tc.cu`, `common/feature-status.cpp` |
| CUDA Q4 aux stream | Turned off under `-sm tensor` (it corrupted Qwen4 output with speculative decoding at `-np` >= 3) | an explicit `GGML_CUDA_Q4_AUX_STREAM` wins | `common/arg.cpp` |
| Fused reduces | Gemma 4: reduce fused with the sandwich norms (on). Qwen 3.5 with 1 slot: reduce + add + RMSNorm (on) and conv ring deps (on); multi-slot: both off | `GGML_CUDA_AR_FUSE_SANDWICH`, `GGML_CUDA_AR_FUSE_NORM`, `GGML_META_CONV_RING_DEPS` (`0`/`1`) | `src/llama-model.cpp`, `src/llama-context.cpp` |
| **Card presets** (`--preset 8dense` … `24ink`) | No preset sets `-sm tensor`. They are one-card profiles, so add `-sm tensor` yourself | — | `common/preset.cpp` |

## Env var thresholds, in `-ub` terms

The reduce between cards moves one activation row per token: `tokens x n_embd` values, 2 bytes each on the default BF16
wire (4 bytes on the F32 wire). A prompt batch is at most `-ub` tokens, and decode is 1 token per sequence (plus draft
tokens).

| Variable | Default | What it compares | In tokens (example: n_embd 5120) |
|---|---|---|---|
| `GGML_CUDA_AR_BF16_THRESHOLD` | 1 byte (all reduces BF16); 0 (F32) for Inkling 2 and DeepSeek-V4.1 EP2 | reduce input bytes | BF16 at every batch size; set `0` for an exact F32 wire |
| `GGML_CUDA_AR_COPY_THRESHOLD` | 1 MiB (2 MiB with mapped AR) | wire bytes: copy-engine path at or above, in-kernel chunked path below | about 103 tokens on BF16 (52 on F32): every `-ub` >= 128 prefill uses the copy engine, decode stays chunked |
| `GGML_CUDA_DENSE_TC_MIN` | 4096 | tokens in the matmul (= the `-ub` batch) | needs `-ub 4096`, or set `GGML_CUDA_DENSE_TC_MIN` to your `-ub` |
| `GGML_CUDA_AR_P2P` | 1 = verify, then use | — | off unless the host is confirmed (`GGML_CUDA_P2P_CONFIRMED=1`), full ReBAR, and the canary passes; `0` = off |

For other models, the copy-engine crossover is about `1 MiB / (n_embd x 2)` tokens.
