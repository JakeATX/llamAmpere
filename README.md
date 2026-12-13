# llamAmpere

llamAmpere is llama.cpp (the open-source program that runs AI language models on your own PC) tuned for NVIDIA RTX
30-series "Ampere" cards, from the 8 GB RTX 3070 to the 24 GB RTX 3090. It tracks mainline llama.cpp v1.0 and adds
faster GPU code, model files sized for each card, and one `--preset` per card that sets everything up. Linux and
Windows, text and images, OpenAI-compatible server.

Two model families are tuned and measured across card sizes: **Inkling 2 Mini** and **Qwen3.8 27B** (Swift 1.5), with full Ampere optimization now added for **Qwen4-35B-A3B** (plus Qwen3.8 Flash-Next, Gemma 4 31B, and standard GGUF models). Three terms used below:

- **Drafter**: a small helper model that guesses the next few tokens. The main model checks the guesses in one pass and keeps the ones it agrees with, so replies come faster.
- **MTP** (multi-token prediction): the drafter built into Qwen3.8 27B. Nothing extra to download on 24 GB.
- **KLD** (KL divergence): how far a compressed model's word choices drift from the full-size model. Lower is closer.

## Which file for my card

Decode = tokens per second written after a 100K-token prompt, chat template, temperature 1. Each number's card, power
limit and prompt are in the notes under the table.

| Card | Model | Preset | File | Decode at 100K | Context (tokens) |
|---|---|---|---|---:|---:|
| 24 GB | Inkling 2 Mini | `24ink` | `Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf` + drafter | 141.8 ¹ | 262,144 (up to 385,024) |
| 24 GB | Qwen3.8 27B | `24dense` | `qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf` | 126.2 ² | 262,144 |
| 12 GB | Inkling 2 Mini | `12ink` | [`Inkling-2-Mini-ATX-12GB-4.1bpw.gguf`](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF) (new in v0.8) | 66.9 ⁷ | 262,144 |
| 16 GB | Qwen3.8 27B | `16dense` | `qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3.gguf` (the 12 GB file) | not measured | 262,144 (tested headless) |
| 12 GB | Qwen3.8 27B | `12dense` | `qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3.gguf` | 70.8 ⁴ | 196,608 (262,144 headless) |
| 10 GB | Inkling 2 Mini | `10ink` | `Inkling-2-Mini-ATX-8GB-10GB-3.7bpw.gguf` | 58.0 ³ | 262,144 |
| 10 GB | Qwen3.8 27B | `10dense` | `qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2.gguf` | 60.8 ⁵ | 180,224 (212,992 headless) |
| 8 GB | Inkling 2 Mini | `8ink` | `Inkling-2-Mini-ATX-8GB-10GB-3.7bpw.gguf` | 38.8 ³ | 212,992 |
| 8 GB | Qwen3.8 27B | `8dense` | `qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB.gguf` | 41.4 ⁶ | 204,800 (headless only) |

1. RTX 3090 Ti at 350 W, shown 2% lower as an RTX 3090 figure; 100K-token prompt, v0.7.5, 6 seeds. The smaller `Inkling-2-Mini-ATX-AI4-4.4bpw.gguf` writes 144.9 and reaches 614,400 tokens of context.
2. RTX 3090 Ti at 350 W, as measured; 98,766-token coding prompt already cached, v0.7.5, 6 seeds.
3. One RTX 3090 at 390 W limited to that card's memory, PCIe 4.0 x16, drafter off, 100K-token prompt, v0.7.5, 6 seeds.
4. RTX 3080 Ti 12 GB, no display on the card, 100K-token prompt, v0.7 (power limit not published).
5. RTX 3080 10 GB at 320 W, no display on the card, 98,842-token prompt, v0.7.0.1, 6 seeds.
6. RTX 3070 8 GB at 220 W, PCIe 4.0 x16, 99,984-token prompt, v0.7.1, 6 seeds, on the file before its final tuning pass (same size and layout). A PCIe 3.0 host measured 35.7 (v0.7.2.1).
7. RTX 3090 Ti at 350 W, as measured, limited to 11,264 MiB, x16 PCIe link, drafter off, ~100K-token prompts, v0.8
   candidate d267e658a (before the page-locked-experts change), 6 seeds. The v0.7.5 12 GB file
   (`Inkling-2-Mini-ATX-12GB-4.2bpw.gguf`, in the 8/10 GB repo) still works with `--preset 12ink`; the new file needs
   v0.8.

Model downloads: [Qwen4-35B-A3B Collection](https://huggingface.co/collections/jakeatx/qwen4-35b-a3b-6b159efe967230e2b7ca90fc) ([24 GB HQ](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF), [24 GB 1M](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw-GGUF), [12 GB](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF), [10 GB](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-10GB-3.1bpw-GGUF), [8 GB](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF), [Companions](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF)); [Inkling 24 GB](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-GGUF), [Inkling 8/10 GB](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-SmallCard-GGUF), [Inkling 12 GB](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF), Qwen3.8 27B for [24 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4), [16 and 12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3), [10 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2) and [8 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB); looped 27B for [24 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4-Looped-GGUF) and [12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped-GGUF).

On 8, 10 and 12 GB cards part of the work is done from system RAM, so speed depends on your PCIe slot and RAM. The
Qwen3.8 27B small-card presets serve one user.

## Speed against stock llama.cpp

One 24 GB card, one user, v0.7.5 (v0.7.5.1 is the same speed). Decode in tokens per second after a prompt of the given
length; prefill = how fast the prompt is read.

| Engine and file | Size | Decode 3K | Decode 32K | Decode 100K | Prefill 100K | Max context |
|---|---:|---:|---:|---:|---:|---:|
| **llamAmpere**, Inkling 2 Mini 5.4 bpw + drafter | 17.6 GB | **185.2** | **179.0** | **141.8** | **2,462** | 385,024 |
| **llamAmpere**, Inkling 2 Mini 4.4 bpw + drafter | 14.4 GB | **188.7** | **186.9** | **144.9** | **2,692** | 614,400 |
| stock llama.cpp b12627, Inkling 2 Mini `UD-Q4_K_XL` | 17.6 GB | 51.3 | 48.4 | 33.3 | 249 | 278,528 |
| **llamAmpere**, Qwen3.8 27B 4.2 bpw + MTP | 14.4 GB | see notes | see notes | **126.2** | see notes | 262,144 |

Setup: chat template, temperature 1, 5,120-token replies, 6 seeds per build. Inkling rows: RTX 3090 Ti at 350 W, shown
2% lower as RTX 3090 figures, 3K / 31,985 / 100K-token prompts, our 4-bit KV cache; stock llama.cpp uses its 8-bit KV
cache and no drafter. Qwen3.8 27B row: RTX 3090 Ti at 350 W as measured, 98,766-token coding prompt. No stock llama.cpp
row is published for the current 27B file.

Inkling 2 Mini is 3.6x stock decode at a 3K prompt and 4.3x at 100K with the same 17.6 GB file size and the same
quality (KLD 0.0032 for both; the 4.4 bpw file scores 0.0060). Method and every other row:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quick start

1. Download the build from [Releases](https://github.com/JakeATX/llamAmpere/releases): the Linux tar (Ubuntu 22.04 or newer) or the Windows zip. Both need an RTX 30-series card and NVIDIA driver R550 or newer; no CUDA toolkit.
2. Download the file for your card from the table above (`hf download <repo> --local-dir models`).
3. Start the server with the preset for your card:

```bash
# Inkling 2 Mini, 24 GB (keep the drafter in the same folder)
./llama-server --preset 24ink -m models/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md models/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf

# Qwen3.8 27B, 24 GB (MTP is inside the file)
./llama-server --preset 24dense -m models/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf

# Qwen4-35B-A3B, 24 GB (built-in MTP; sibling Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf auto-enables DFlash 2)
./llama-server -m models/qwen4/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4/qwen4_ple_q8_0.gguf -c 500224 -np 1 -fa on -ctk sjkvarn4 -ctv sjkvarn4

# Qwen4-35B-A3B, 8 / 10 / 12 GB (experts in system RAM + automatic VRAM expert cache)
./llama-server -m models/qwen4/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4/qwen4_ple_q8_0.gguf -c 262144 -np 1 -fa on -ctk sjkvarn4 -ctv sjkvarn4 --cpu-moe --moe-cache auto

# 8, 10, 12 or 16 GB: the same command with your card's preset and file
./llama-server --preset 12ink -m models/Inkling-2-Mini-ATX-12GB-4.1bpw.gguf
./llama-server --preset 12dense -m models/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3.gguf   # LSA map in the same folder

# Looped Qwen3.8 27B, 12 GB card with no display (v0.8.0.2+; the LSA map ships in the same repo)
./llama-server --preset 12dense-headless -c 180224 -m models/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped.gguf
```

The server listens on http://127.0.0.1:8080 with an OpenAI-compatible API and a web UI. The preset sets context,
memory and sampling; any flag you add wins. Do not add `-b` or `-ub`.

- **Images:** add `--mmproj mmproj-Inkling-2-Mini-F16.gguf` (in every Inkling repo) and send `image_url` parts in a
  chat request. Images also work with `--preset 24dense` and a Qwen3.8 27B vision file.
- **Small-card extras:** Qwen3.8 27B on 8, 10, 12 and 16 GB needs `lsa-qwen38-27b-d2048.gguf` beside the model (in the 12 GB
  and 8 GB repos), and 8 GB also `mtp-dm.gguf` (in the 8 GB repo). Inkling on small cards needs free RAM of at least the file size.
- **No display on the card?** Add `headless` (`--preset 12dense headless`, `--preset 8ink-headless`) for more room.
- **Several requests at once (agents, several users):** a preset serves one request at a time by default; the next
  request waits for the current one to finish. On a 24 GB card add `-np 2` to `-np 4` for that many at once:
  `--preset 24dense -np 4`, or `--preset 24ink-mu4` for Inkling (4 users, separate memory per user; from v0.8.0.4
  `--preset 24ink -np 4` picks it for you). From v0.8.0.5 Inkling keeps its drafter with several users whenever it fits
  (the start-up log shows the largest `-c` that keeps it). The context is shared, so each user gets less of it, and
  each user runs slower than one user alone. The 8, 10, 12 and 16 GB presets serve one request at a time for now.
- **More:** every preset's defaults, several users on one card, building from source and Docker are in
  [docs/SETUP.md](docs/SETUP.md). A coding agent can do the setup for you: [docs/AI_SETUP.md](docs/AI_SETUP.md).

## Windows

Every release has a Windows zip (`llama-server.exe` with the CUDA 12.4 runtime inside, RTX 30-series, driver R550 or
newer). Flags, presets and model files are the same as on Linux; run `llama-server.exe` in place of `./llama-server`:
`llama-server.exe --preset 24ink -m C:\models\Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md C:\models\Inkling-2-Mini-ATX-Drafter-Q8_0.gguf`

## What's new in v0.8.1

- **Qwen4-35B-A3B Ampere optimizations & DFlash 2 auto-default:** Faster `sm_86` kernels across MoE gating, grouped down-projections, attention output preparation, flash-attention fixup, and 4-bit SJ-KVaRN gather stores. When a `Qwen4-35B-A3B-Dflash2-*.gguf` companion is next to the model on a single 24 GB+ GPU (`-np 1`) and fits without spilling experts to system RAM, DFlash 2 (5-layer drafter + hot-head shortlisting + JSON-aware copy-speculation) auto-enables cleanly; falls back automatically to built-in MTP when tight (`--spec-type none` disables).
- **Auto-sized Qwen4 GPU KV page cache:** Instead of dropping to a 32K GPU KV cache whenever full context doesn't fit beside GPU experts, llamAmpere binary-searches the largest 8K-aligned GPU-resident SJ-KVaRN KV window that preserves verified headroom while keeping all experts on GPU.
- **Qwen4 multi-user & vision reliability:** Shrinks per-user context instead of spilling an expert layer to system RAM at `-np 3..4`, fixes `--kv-unified` 16K+ indexer/attention padding, fixes `Q8_0` MTP projection flattening and n-gram table defaults, and resolves flash-attention null-mask and multi-turn `--mmproj` image issues.
- **Small cards (8/10/12 GB) streaming & stability:** Faster page-locked expert streaming, MoE cache prefetching, and single-graph scheduling on offloaded runs; keeps built-in MTP weights on the GPU and properly reserves MTP/drafter VRAM headroom during `--fit`; admits Ampere expert layouts reliably into the VRAM cache; bounds `8dense`/`12dense` dynamic micro-batch caps to avoid static staging-ring VRAM overages; and fixes prompt-weight scaling under low-VRAM prompt memory mode.
- **Community PRs:** Multi-GPU split expert device tables (`#150` by `@DesignsByRay`, opt-in), image-prompt MTP option (`#157` by `@Hash512`), and Windows `test-mtp-state` build fix (`#158` by `@Hash512`).
- Details: [changelog](docs/CHANGELOG.md),
  [v0.8 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8),
  [v0.8.0.1 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.0.1),
  [v0.8.0.2 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.0.2),
  [v0.8.0.3 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.0.3),
  [v0.8.0.4 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.0.4),
  [v0.8.0.5 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.0.5),
  [v0.8.0.6 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.0.6).

## Earlier in v0.8

- **Inkling 2 Mini, faster on every card:** 189 tokens/s at a 100K-token prompt on a 24 GB card (5.4 bpw file with its
  drafter). ² Against v0.7.5.1 on the same test: 8.9% faster decode on 24 GB and 9.1% on 12 GB, with prompts read 91%
  faster on 12 GB. ¹ New in v0.8.0.2: `24ink` with the 4.4 bpw file reads prompts 7-9% faster (chunk size
  2048 where memory allows; the 5.4 bpw file keeps 1024).
- **Small Inkling cards:** experts in page-locked system RAM add 25% decode on 8 GB, 14% on 10 GB and 18% on 12 GB. ¹ A
  new 12 GB file has better quality (KLD 0.0063, down from 0.0080):
  [Inkling-2-Mini-ATX-12GB-4.1bpw](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF).
- **Qwen3.8 27B, faster on 24 GB:** 124.2 tokens/s at a 100K-token prompt, 5.4% faster than v0.7.5.3 (tensor-core output
  head, int8 prompt attention). ² Follow-up chat turns are quicker (1,360 to 1,148 ms) with fewer runaway thinking loops.
- **Huge context on small cards:** Inkling holds 262,144 tokens on 10 and 12 GB and 212,992 on 8 GB. Qwen3.8 27B
  holds up to 204,800 on 8 GB and 262,144 on 12 GB (LSA + KV cache offload to system RAM). New `--preset 16dense`
  keeps the whole KV cache on a 16 GB card (262,144 tokens, tested with no display on the card).
- **Looped models:** Qwen3.8 27B looped files (`LLAMA_LOOP_PASSES`, loop design by Jason Titus), Flash-Next with a
  looped-core adapter (`LLAMA_LOOP_ADAPTER`, ported from alesha-pro's work), and Inkling 2 Mini, looped natively.
  **New in v0.8.0.1 / v0.8.0.2:** the loop passes of looped 27B files use LSA too (on by default from v0.8.0.2;
  `LLAMA_LOOP_LSA=0` turns it off), so the [12 GB looped file](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped-GGUF)
  runs on a 12 GB card with no display at 180,224 tokens with 3 passes (the default; about 38-40 tokens/s, at or below our 40 tokens/s bar), or 262,144 with 2 passes (about 54 tokens/s). With a display on the card, 3 passes do not fit; use the stock 12 GB file.
  `LLAMA_LOOP_PASSES=1` gives the same output as the stock 12 GB file.
- **Two cards, same answers:** `--split-mode tensor` runs Qwen3.8 27B across two cards within rounding of one card
  (KLD 0.000445); `LLAMA_SM_TENSOR_EXACT=1` matches it exactly. Gemma 4 31B on two cards: layer split 70 to 83%
  faster, tensor split 79 tokens/s at a 90K-token prompt.
- **Everywhere:** Linux and Windows downloads (Docker image from v0.8.0.1), all with image input. Caught up with upstream llama.cpp (12-02).
  RTX 50-series: source builds compile, untuned.
- **v0.8.0.3:** fixes a server crash when context shift (`--context-shift`) or cache reuse (`--cache-reuse`) was on.
- **v0.8.0.4:** several requests at once: the log says when a request waits for a free slot, `--preset 24ink -np 2`
  to `-np 4` starts instead of refusing (see "Several requests at once" above).
- **v0.8.0.5 – v0.8.0.6:** initial `Qwen4-35B-A3B` support (`qwen4exp`) with GPU SJ-KVaRN KV cache and built-in MTP, `24ink` multi-user DSpark drafter when it fits, Qwen4 multi-user slot stability (`-np 2+`), post-image SJ-KVaRN `--mmproj` fix, and parallelized n-gram table loading.

¹ Release-over-release A/B: RTX 3090 Ti at 350 W, 100K-token prompts, chat template, temperature 1, replies of
5,120+ tokens, builds alternating on the card (ABBA), 6 runs per arm, drafter off, memory capped to the card; the
12 GB page-locked row on a rented RTX 3090 at 300 W, 5 valid runs per arm. Each number is its own A/B; they were not
added up.

² Same-session runs on an RTX 3090 Ti at 350 W, mixed coding, document Q&A and agent prompts of ~100K tokens, drafter
on, 6 runs per engine. A different prompt set from ¹, so the two are not comparable.

## Links

- [Releases](https://github.com/JakeATX/llamAmpere/releases) (downloads and notes), [docs/CHANGELOG.md](docs/CHANGELOG.md) (what was new in every earlier version), [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (method and all measured rows), [docs/SETUP.md](docs/SETUP.md) (presets, source builds, Docker)
- **Models:** [huggingface.co/jakeatx](https://huggingface.co/jakeatx), [Qwen4-35B-A3B collection](https://huggingface.co/collections/jakeatx/qwen4-35b-a3b-6b159efe967230e2b7ca90fc), [Qwen3.8 Flash-Next collection](https://huggingface.co/collections/jakeatx/qwen38-flash-next-6ae148b9e743c8905b00c70d)
- Background: [QWEN_AMPERE.md](QWEN_AMPERE.md), [write-up](docs/llamampere-v0.3/ARTICLE.md), flags in [docs/speculative.md](docs/speculative.md) and [docs/KV-cache-quantization.md](docs/KV-cache-quantization.md)
- SJ-KVaRN paper: [paper](https://huggingface.co/spaces/jakeatx/sj-kvarn-paper), codec [JakeATX/sj-kvarn-codec](https://github.com/JakeATX/sj-kvarn-codec) (MIT)
- Upstream llama.cpp README (quick start, backends, docs index): [docs/llama.cpp-upstream-README.md](docs/llama.cpp-upstream-README.md)

### Related projects

llamAmpere runs on stock NVIDIA drivers. These two community projects unlock more of an Ampere GeForce card, and llamAmpere picks up the extra speed when they are present:

- **[Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock)**: full-rate FP16/BF16 tensor-core math with FP32 accumulate on GeForce Ampere (on our RTX 3090s at a 300 W power limit, BF16 with FP32 accumulate went from about 87 to about 110 TFLOPS). llamAmpere's dense BF16/FP16 prompt kernels use it automatically. Linux only; setup is a kernel module plus one boot setting, and the stock driver stays as it is.
- **[aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules)** (P2P, based on tinygrad's patch): direct card-to-card transfers between GeForce cards, which speeds up the sync step of `-sm tensor` on 2 cards. In llamAmpere it is opt-in. It is a bigger change than gpu-unlock: Linux only, you build and install a patched open kernel driver that must match your driver version exactly, it needs Resizable BAR in the BIOS and usually IOMMU off, and it has to be rebuilt after driver or kernel updates. Windows can't use it.

## License and credits

llamAmpere is MIT licensed (see [LICENSE](LICENSE)) and is based on mainline [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors. It includes TheTom's TurboQuant KV-cache work and contributions from that fork. Original authors and license headers are retained. It is the successor of [llama-cpp-qwen-ampere](https://github.com/JakeATX/llama-cpp-qwen-ampere). See [CREDITS.md](CREDITS.md) for contribution links. Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

Our attention selector is derived from Distilled Latent Sparse Attention (D-LSA), introduced by Ales Kubicek and colleagues in [Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention](https://arxiv.org/abs/2610.42147v2). The paper projects queries and keys into a learned index space, groups keys by similarity, searches group summaries, and applies attention to the selected original keys plus a local window and sink tokens. We use the authors' [released Qwen d2048 projection map](https://github.com/Prefrontal-AI/latent-sparse-attention/releases/tag/d-lsa-weights-v1). Our implementation adapts this approach with fixed blocks of 128 or 16 tokens, finer selection, and host KV offload; these are our adaptations, rather than a reproduction of the paper's semantic clustering or tree search. Attention on selected keys uses the stored KV representation; selection, KV quantization, and compensation still introduce approximation. The map's actual index width is 64; d2048 is its release name.

See the [published evaluation](https://huggingface.co/datasets/jakeatx/long-context-lsa-qsa-evaluation) and [measured quality and limits](docs/KV-cache-quantization.md#lsa-attribution-and-measured-quality).

Third-party libraries (from upstream llama.cpp):

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
