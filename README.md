# llamAmpere

**llamAmpere** is [llama.cpp](https://github.com/ggml-org/llama.cpp) (mainline v1.0) tuned for **NVIDIA RTX 30-series (Ampere, `sm_86`)** GPUs from 8 GB to 24 GB. It combines custom Ampere CUDA kernels, our 4-bit **SJ-KVaRN** KV cache, per-card quantized models, and one-flag `--preset` or zero-flag launch defaults — across Linux, Windows, Docker, vision (`--mmproj`), and an OpenAI-compatible server.

> **Terms:** A **drafter** (or built-in **MTP** head) predicts several tokens ahead for the main model to verify in one pass. **KLD** (KL divergence) measures next-token drift from the full-precision model (lower is closer; **Top-1** is exact top-token agreement).

## Model lineup & downloads

| Model | Card tiers & Hugging Face downloads | Ampere optimizations |
|---|---|---|
| **Qwen4-35B-A3B** ([Collection](https://huggingface.co/collections/jakeatx/qwen4-35b-a3b-6b159efe967230e2b7ca90fc)) | [24 GB HQ (4.6 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF) · [24 GB 1M (3.7 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw-GGUF) · [12 GB (3.5 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF) · [10 GB (3.1 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-10GB-3.1bpw-GGUF) · [8 GB (2.9 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF) · [Companions](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF) (8/5/4-bit NVMe N-gram tables, vision `mmproj`, 5-layer **DFlash 2** drafter) | Custom `sm_86` MoE, attention, and SJ-KVaRN 4/4 kernels; zero-flag Flash Attention + SJ-KVaRN 4/4 + `-np 1` defaults; auto **DFlash 2** on 24 GB (`-np 1`) with automatic MTP fallback; auto-sized GPU KV window + host-RAM paged failover up to 1M context |
| **Inkling 2 Mini** | [24 GB (5.4 & 4.4 bpw + drafter)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-GGUF) · [12 GB (4.1 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF) · [8 & 10 GB (3.7 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-SmallCard-GGUF) (vision `mmproj` in every repo) | Natively looped MoE with presets `24ink`, `12ink`, `10ink`, `8ink`; up to 614K context on 24 GB and 213K–262K on 8–12 GB; page-locked host experts on Linux small cards (+14–25% decode); multi-user (`24ink -np 2..4`) keeps the drafter when VRAM allows |
| **Qwen3.8 27B Dense** (Swift 1.5) | [24 GB (AI4)](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4) · [16 & 12 GB (AI3)](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3) · [10 GB (AI2)](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2) · [8 GB (AI2)](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB) · Looped: [24 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4-Looped-GGUF), [12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped-GGUF) | Built-in MTP drafter + custom AI+ formats; presets `24dense`, `16dense`, `12dense`, `10dense`, `8dense`; sparse attention (LSA) + host KV offload for 180K–262K context on 8–12 GB (including looped passes on 12 GB headless); near-lossless 2-card `--split-mode tensor` (KLD 0.00045) |
| **Qwen3.8 Flash-Next** ([Collection](https://huggingface.co/collections/jakeatx/qwen38-flash-next-6ae148b9e743c8905b00c70d)) | [AI4 (85.0 GiB)](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI4) · [AI3 (74.6 GiB)](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI3) · [MTP Drafter](https://huggingface.co/jakeatx/Swift-1.5-Qwen3.8-Flash-Next-MTP-Drafter-GGUF) · [Looped adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) | Split GPU/RAM MoE with VRAM expert cache (`--moe-cache`), custom AI+ expert kernels, hybrid GPU/RAM KV (`--kv-gpu-tokens`), host-carry 100K prompt passes for 12–24 GB cards, and `scripts/flash-next-server.sh` |
| **Gemma 4 31B** | Standard GGUF files (e.g., `IQ4_XS` + MTP drafter + `mmproj-F16.gguf`) | 4-bit SJ-KVaRN KV cache across 512-dim full-attention and sliding-window layers (-738 MiB peak VRAM at 40K vs `q8_0`, KLD 0.0016 / 98.0% top-1 vs `q8_0`) + MTP drafter + vision `--mmproj`; on 2× RTX 3090 (300 W), `--split-mode layer` pins MTP whole to one GPU (+70–83% faster) and `--split-mode tensor` reaches 79 tok/s at 90K |

## Verified speeds & quality

Single-user chat benchmarks at ~100K-token prompts (chat template, temperature 1.0, 5,120-token natural replies, never greedy). Full method and every measured row: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 24 GB RTX 3090

| Model & setup | Size | Decode 100K | Prefill 100K | Max context | Quality (KLD / Top-1) |
|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** 24 GB 1M (3.7 bpw + MTP, v0.8.1) ¹ | 15.5 GiB | **270.0** | **5,327** | 1,048,576 | 0.030 / 94.3% |
| **Qwen4-35B-A3B** 24 GB HQ (4.6 bpw + MTP / DFlash 2, v0.8.1) ¹ | 19.1 GiB | **258.0** / **237.3** | **4,922** / **4,485** | 500,224 | 0.017 / 95.8% |
| **Inkling 2 Mini** 5.4 bpw + drafter (`24ink`, v0.7.5) ² | 17.6 GB | **141.8** | **2,462** | 385,024 | 0.0032 / 98.1% |
| **Inkling 2 Mini** 4.4 bpw + drafter (`24ink`, v0.7.5) ² | 14.4 GB | **144.9** | **2,692** | 614,400 | 0.0060 / 97.1% |
| *stock llama.cpp b12627*, Inkling 2 Mini `UD-Q4_K_XL` ² | 17.6 GB | 33.3 | 249 | 278,528 | 0.0032 / 97.9% |
| **Qwen3.8 27B** 4.2 bpw + MTP (`24dense`, v0.7.5) ³ | 14.4 GB | **123.7** | 1,350 | 262,144 | -10.4% KLD vs `IQ4_XS-M` |
| **Qwen3.8 Flash-Next** AI3 + MTP (`flash-next-server.sh`, v0.6.3) ⁴ | 74.6 GiB | **121.3–124.9** | **2,879–2,944** | 110,592 (default) | 0.087 (legacy vs Q8) |

### 8 / 10 / 12 GB cards

| Card | Model & preset | Decode 100K | Context (tokens) | Quality (KLD / Top-1) |
|---|---|---:|---:|---:|
| 12 GB | **Inkling 2 Mini** 4.1 bpw (`12ink`, v0.8) ⁵ | **65.6** | 262,144 | 0.0063 KLD |
| 12 GB | **Qwen3.8 27B** AI3 (`12dense`, v0.7) ⁶ | **70.8** | 196,608 (262,144 headless) | 0.027 / 96.0% |
| 10 GB | **Inkling 2 Mini** 3.7 bpw (`10ink`, v0.7.5) ⁷ | **58.0** | 262,144 | 0.011 / 96.1% |
| 10 GB | **Qwen3.8 27B** AI2 (`10dense`, v0.7.0.1) ⁶ | **60.8** | 180,224 (212,992 headless) | 0.059 / 94.0% |
| 8 GB | **Inkling 2 Mini** 3.7 bpw (`8ink`, v0.7.5) ⁷ | **38.8** | 212,992 | 0.011 / 96.1% |
| 8 GB | **Qwen3.8 27B** AI2-8GB (`8dense`, v0.7.1) ⁶ | **41.4** | 204,800 (headless only) | 0.087 / 92.5% |

- **More highlights:** Inkling 2 Mini 5.4 bpw is **3.6x** stock decode at 3K (185.2 vs 51.3 tok/s) and **4.3x** at 100K with identical 17.6 GB size and 0.0032 KLD (v0.8 adds +5.7–9.1% faster decode on 24/12 GB). **Qwen4-35B-A3B** small-card tiers score `0.034 / 94.1%` (12 GB), `0.047 / 92.8%` (10 GB), and `0.059 / 92.1%` (8 GB) vs BF16 and stay under desktop VRAM caps (`10,842 / 8,462 / 6,746 MiB` zero-flag on capped RTX 3090 300 W, v0.8.1.1); 24 GB multi-user reaches up to **338 tok/s** combined decode (4 × 32K) and **252.7 tok/s** (2 × 100K, RTX 3090 350 W, v0.8.1). On 16 GB cards, `--preset 16dense` keeps the full 262,144-token Qwen3.8 27B KV cache on GPU (tested headless).
- **Notes:** ¹ RTX 3090 350 W, 131K ctx, SJ-KVaRN 4/4, 8-bit N-gram, 6 seeds (DFlash 2 HQ row: 4 coding+agentic seeds; HQ speed gate ran on the 18.6 GiB build, published 4.6 bpw file is 19.1 GiB and fits 500,224 ctx); 1M context via host-RAM paged KV. ² RTX 3090 figure (normalized -2% from 350 W 3090 Ti), 6 seeds, SJ-KVaRN 4/4 vs stock 8-bit KV without drafter. ³ RTX 3090 figure (normalized -2% from 126.2 on 350 W 3090 Ti, 98.8K cached coding prompt, 6 seeds); cold prefill from v0.7.1 on RTX 3090 350 W. ⁴ RTX 3090 350 W, ample RAM, 3–6 seeds across coding/agentic/RAG. ⁵ RTX 3090 figure (normalized -2% from 66.9 on 350 W 3090 Ti capped to 11,264 MiB), x16 PCIe link, drafter off, 6 seeds. ⁶ Real cards headless: RTX 3080 Ti 12 GB (v0.7), RTX 3080 10 GB 320 W (v0.7.0.1, 6 seeds), RTX 3070 8 GB 220 W PCIe 4.0 x16 (v0.7.1, 6 seeds; PCIe 3.0 measured 35.7). ⁷ RTX 3090 390 W capped to 8/10 GB, PCIe 4.0 x16, drafter off, 6 seeds.

## Quick start

1. Download the **Linux tar** (Ubuntu 22.04+), **Windows zip** (`llama-server.exe`, bundled CUDA 12.4 runtime), or **Docker image** (`ghcr.io/jakeatx/llamampere`) from [Releases](https://github.com/JakeATX/llamAmpere/releases). Needs an RTX 30-series GPU and NVIDIA driver R550+ (no CUDA toolkit).
2. Download a model from the lineup above (`hf download <repo> --local-dir models`).
3. Start `llama-server` (or `llama-server.exe` on Windows — identical flags). The server listens on `http://127.0.0.1:8080` with an OpenAI-compatible API and web UI. Explicit flags override presets; do not pass `-b` or `-ub`.

```bash
# Qwen4-35B-A3B, 24 GB (auto-enables Flash Attention, SJ-KVaRN 4/4, -np 1, and sibling DFlash 2 if present)
./llama-server -m models/qwen4/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4/qwen4_ple_q8_0.gguf -c 500224

# Qwen4-35B-A3B, 8 / 10 / 12 GB (automatic host expert offload, VRAM expert cache, and paged KV)
./llama-server -m models/qwen4/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4/qwen4_ple_q8_0.gguf -c 262144

# Inkling 2 Mini, 24 GB (drafter in same folder; swap 12ink / 10ink / 8ink and small-card file on 8–12 GB)
./llama-server --preset 24ink -m models/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md models/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf

# Qwen3.8 27B Dense, 24 GB (swap 16dense / 12dense / 10dense / 8dense; keep LSA map beside 8–16 GB files)
./llama-server --preset 24dense -m models/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf

# Qwen3.8 Flash-Next (24 GB or 12 GB + ample RAM; see docs/SETUP.md for drafter & setup)
scripts/flash-next-server.sh -m models/flash-next/qwen3.8-flash-next-Swift1.5-ATX-AI3-00001-of-00002.gguf

# Gemma 4 31B with 4-bit SJ-KVaRN KV cache and optional MTP drafter
./llama-server -m models/gemma-4-31B-it-IQ4_XS.gguf -ngl 99 -fa on -ctk sjkvarn4 -ctv sjkvarn4 -md models/mtp-gemma-4-31B-it.gguf --spec-type draft-mtp --spec-draft-n-max 3
```

- **Vision (`--mmproj`):** Add `--mmproj <file>` for image input on Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 27B, or Gemma 4 31B.
- **Small cards & headless:** Append `headless` (`--preset 12dense-headless`, `--preset 8ink-headless`) on GPUs without a display for extra context. Small-card Qwen3.8 27B needs `lsa-qwen38-27b-d2048.gguf` beside the model (plus `mtp-dm.gguf` on 8 GB); small-card Inkling needs free system RAM ≥ file size.
- **Multi-user (`-np`):** Presets and Qwen4 default to `-np 1` for peak single-user speed. On 24 GB, add `-np 2` to `-np 4` (`--preset 24dense -np 4`, `--preset 24ink -np 4`, or Qwen4 with `-np 2..4` and optional `--kv-unified`); small-card presets serve one user.
- **Full guide:** Every preset's defaults, looped 27B files, Docker, and source builds are in [docs/SETUP.md](docs/SETUP.md). A coding agent can set everything up for you via [docs/AI_SETUP.md](docs/AI_SETUP.md).

## Latest release (v0.8.1 – v0.8.1.2)

- **Qwen4-35B-A3B acceleration & auto DFlash 2 (`v0.8.1`):** Faster `sm_86` MoE, attention, and SJ-KVaRN 4/4 kernels; automatic 5-layer DFlash 2 companion drafting on 24 GB (`-np 1`) with automatic MTP fallback (`--spec-type none` disables); binary-searched GPU KV window keeping routed experts on GPU.
- **Zero-flag defaults & desktop VRAM protection (`v0.8.1.1` – `v0.8.1.2`):** Qwen4 auto-enables Flash Attention, SJ-KVaRN 4/4, and `-np 1`; automatic host-RAM paged-attention failover protects desktop VRAM caps (`8 / 10 / 12 / 24 GB`) across 256K–1M contexts, `--fit off`, and multi-user sessions; cold-storage `--ple` warm-up yields to active requests.
- **Multi-user 1M-context & small-card hardening (`v0.8.1` – `v0.8.1.2`):** In-place compute-buffer regrow and scaled multi-slot expert-cache headroom eliminate unified 1M-context multi-user out-of-memory failures; page-locked expert streaming, GPU-resident MTP, and auto-disabled op-offload harden 8/10/12 GB Inkling and Qwen4 launches; multi-turn `--mmproj` vision fixes across all four vision families.
- **Community PRs & full history:** Multi-GPU split expert tables (`#150` by `@DesignsByRay`), image-prompt MTP option (`#157` by `@Hash512`), and Windows build fix (`#158` by `@Hash512`). Full notes: [Releases](https://github.com/JakeATX/llamAmpere/releases) and [docs/CHANGELOG.md](docs/CHANGELOG.md).

## Links

- **Docs & releases:** [Releases](https://github.com/JakeATX/llamAmpere/releases) · [docs/SETUP.md](docs/SETUP.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/CHANGELOG.md](docs/CHANGELOG.md) · [docs/AI_SETUP.md](docs/AI_SETUP.md)
- **Models:** [huggingface.co/jakeatx](https://huggingface.co/jakeatx) · [Qwen4-35B-A3B collection](https://huggingface.co/collections/jakeatx/qwen4-35b-a3b-6b159efe967230e2b7ca90fc) · [Qwen3.8 Flash-Next collection](https://huggingface.co/collections/jakeatx/qwen38-flash-next-6ae148b9e743c8905b00c70d)
- **Technical deep dives:** [QWEN_AMPERE.md](QWEN_AMPERE.md) · [v0.3 write-up](docs/llamampere-v0.3/ARTICLE.md) · [docs/speculative.md](docs/speculative.md) · [docs/KV-cache-quantization.md](docs/KV-cache-quantization.md) · SJ-KVaRN [paper](https://huggingface.co/spaces/jakeatx/sj-kvarn-paper) & [codec](https://github.com/JakeATX/sj-kvarn-codec) (MIT)
- **Upstream:** [docs/llama.cpp-upstream-README.md](docs/llama.cpp-upstream-README.md)

## License & credits

llamAmpere is MIT licensed ([LICENSE](LICENSE)) and based on mainline [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors. It includes TheTom's TurboQuant KV-cache work and contributions from that fork, with original authors and license headers retained. It succeeds [llama-cpp-qwen-ampere](https://github.com/JakeATX/llama-cpp-qwen-ampere). See [CREDITS.md](CREDITS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

Our sparse-attention selector is derived from Distilled Latent Sparse Attention (D-LSA) by Ales Kubicek et al. ([arXiv:2610.42147v2](https://arxiv.org/abs/2610.42147v2)), using the authors' [released Qwen d2048 projection map](https://github.com/Prefrontal-AI/latent-sparse-attention/releases/tag/d-lsa-weights-v1) (actual index width 64). We adapt it with fixed 128- or 16-token blocks, finer selection, and host KV offload rather than reproducing the paper's semantic clustering or tree search. See the [published evaluation](https://huggingface.co/datasets/jakeatx/long-context-lsa-qsa-evaluation) and [measured quality and limits](docs/KV-cache-quantization.md#lsa-attribution-and-measured-quality).

Third-party libraries (from upstream llama.cpp): [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT) · [nothings/stb](https://github.com/nothings/stb) (Public domain) · [nlohmann/json](https://github.com/nlohmann/json) (MIT) · [mackron/miniaudio](https://github.com/mackron/miniaudio) (Public domain) · [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) (Public domain).
