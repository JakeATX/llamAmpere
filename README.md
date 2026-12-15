# llamAmpere

**llamAmpere** is [llama.cpp](https://github.com/ggml-org/llama.cpp) (mainline v1.0) tuned for **NVIDIA RTX 30-series (Ampere, `sm_86`)** GPUs from 8 GB to 24 GB. It combines custom Ampere CUDA kernels, our 4-bit **SJ-KVaRN** KV cache (which shrinks conversation memory roughly 4× so long chats fit in VRAM), Dynamic Tiered KV host-RAM failover, per-card quantized models, and one-flag `--preset` defaults across Linux, Windows, Docker, vision (`--mmproj`), and an OpenAI-compatible server.

> **Quick Glossary:**
> - **Drafter / MTP (Multi-Token Prediction) / DSpark / DFlash 2:** A lightweight helper model or built-in head that guesses several tokens ahead so the main model verifies them in one parallel pass.
> - **KLD (KL divergence) / Top-1 / EAR:** Measures how closely a compressed model matches the full-precision model (lower KLD is closer; Top-1 is how often the top predicted token agrees; EAR is Expected Agreement Rate across the probability distribution).
> - **CUDA graph:** Captures a repeating sequence of GPU work once and replays it with minimal CPU overhead.

## Model Lineup & Downloads

| Model | Card Tiers & Hugging Face Downloads | Key Ampere Optimizations |
|---|---|---|
| **Qwen4-35B-A3B** ([Collection](https://huggingface.co/collections/jakeatx/qwen4-35b-a3b-6b159efe967230e2b7ca90fc)) | [24 GB HQ (4.6 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF) · [24 GB 1M (3.7 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw-GGUF) · [12 GB (3.5 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF) · [10 GB (3.1 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-10GB-3.1bpw-GGUF) · [8 GB (2.9 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF) · [Companions](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF) (NVMe N-gram tables, vision `mmproj`, **DFlash 2** drafter) | Custom `sm_86` MoE (Mixture-of-Experts), attention, and 4-bit `SJ-KVaRN` kernels; zero-flag defaults + auto **DFlash 2** (`24 GB`, 1 user) with automatic built-in MTP fallback; `--preset 8/10/12/16qwen4` (`--preset auto`) with GPU expert caching and Dynamic Tiered KV up to 1M context; asymmetric `--slot-ctx` 2-card Replica support |
| **Inkling 2 Mini** | [24 GB (5.4 & 4.4 bpw + drafter)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-GGUF) · [12 GB (4.1 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF) · [8 & 10 GB (3.7 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-SmallCard-GGUF) (vision `mmproj` in every repo) | Natively looped MoE with presets `24ink`, `12ink`, `10ink`, `8ink`; up to 614K context on 24 GB and 213K–262K on 8–12 GB; full 256K DSpark drafter context on 24 GB 1-user; page-locked host experts on Linux small cards |
| **Qwen3.8 27B Dense** (Swift 1.5) | [24 GB (4.2 bpw)](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4) · [16 & 12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3) · [10 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2) · [8 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB) · Looped: [24 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4-Looped-GGUF), [12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped-GGUF) | Built-in MTP drafter + Ampere weight formats (including new `19.99 GB` 5.79 bpw near-lossless 5-bit v2 tier); presets `24dense`, `16dense`, `12dense`, `10dense`, `8dense`; adaptive latent sparse attention (LSA, which selects only the most relevant past conversation blocks) with CUDA graph reuse + host KV offload for 180K–262K context on 8–12 GB; automatic 2-card `--split-mode tensor` (KLD `0.00045`) |
| **Qwen3.8 Flash-Next** ([Collection](https://huggingface.co/collections/jakeatx/qwen38-flash-next-6ae148b9e743c8905b00c70d)) | [24 GB tier (85.0 GiB)](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI4) · [12–16 GB tier (74.6 GiB)](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI3) · [MTP Drafter](https://huggingface.co/jakeatx/Swift-1.5-Qwen3.8-Flash-Next-MTP-Drafter-GGUF) · [Looped adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) | Split GPU/RAM MoE with VRAM expert cache (`--moe-cache`), Dynamic Tiered KV (`--kv-gpu-tokens`), and `scripts/flash-next-server.sh` |
| **Gemma 4 31B & Nanbeige 4.3 3B** | Standard GGUF files (e.g., Gemma 4 `IQ4_XS` + MTP + `mmproj-F16.gguf`; Nanbeige `Q4_K_M` + DFlash 2) | Automatic 4-bit `SJ-KVaRN` KV cache, fast 512-wide attention and 2-card MTP pinning on Gemma 4 31B; automatic DFlash 2 + 128-wide split-half attention + 8-bit recent window on Nanbeige 4.3 3B (`5.31×` faster than stock 8-bit KV at 100K) |

## Verified Speeds & Quality

Benchmarked at ~100K-token prompts (chat template, temperature 1.0, 5,120-token natural replies, never greedy) with 4-bit **SJ-KVaRN** KV cache on **llamAmpere v0.9 (`v0.9.0.5`)**. Full methodology and historical rows: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 24 GB & Dual-24 GB RTX 3090 Headlines

| Model & Setup | Card(s) | Decode 100K (tok/s) | Prefill 100K (tok/s) | Max Context | Quality (KLD / Top-1 vs. BF16) |
|---|---|---:|---:|---:|---|
| **Qwen4-35B-A3B** 24 GB HQ (4.6 bpw + DFlash 2/MTP, **2-card, 4-user Replica**) | 2× RTX 3090 | **893.0** *(headless · `728.5` mixed desktop)* | 6,864 *(per-card)* | 262,144/card | **0.017 / 95.6%** (`-18.9%` vs. `UD-IQ4_XS`) |
| **Qwen4-35B-A3B** 24 GB HQ (4.6 bpw + DFlash 2/MTP, **1-user / 4-user**) | 1× RTX 3090 | **370.0 / 413.6** | **6,864** | 500,224 *(1u)* · 428,672 *(4u)* | **0.017 / 95.6%** |
| **Qwen4-35B-A3B** 6-bit XL (30.45 GB, **2-card, 4-user Tensor Split**) | 2× RTX 3090 | **314.1** *(`+58.8%`)* | — | 428,672 | **0.0091 / 96.8%** |
| **Qwen4-35B-A3B** 24 GB 1M (3.7 bpw + MTP) | 1× RTX 3090 | **270.0** | **5,327** | 1,048,576 | **0.030 / 94.3%** |
| **Qwen3.8 27B** 4.2 bpw (14.4 GB + MTP, **2-card: 1-user / 4-user**) | 2× RTX 3090 | **193.8 / 313.3** | 1,350 *(1-card)* | 262,144/card | **0.0078 / 97.7%** (`2.18×` lower KLD vs. INT4) |
| **Qwen3.8 27B** 4.2 bpw (14.4 GB + MTP, **1-card: 1-user / 2-user**) | 1× RTX 3090 | **135.3 / 187.2** | 1,350 | 262,144 | **0.0078 / 97.7%** |
| **Qwen3.8 27B** 5.79 bpw (**19.99 GB 5-bit v2** + MTP, **2-card: 1-user / 4-user**) | 2× RTX 3090 | **142.8 / 246.3** | — | 262,144 *(1u)* · 428,672 *(4u)* | **0.0015 / 99.1%** (`99.15%` EAR@100; `-17.0%` vs. `UD-Q5_K_XL`) |
| **Inkling 2 Mini** 5.4 bpw + DSpark (`24ink`) | 1× RTX 3090 | **178.6** | **2,632** | 385,024 | **0.0032 / 98.0%** |
| *stock llama.cpp*, Inkling 2 Mini `UD-Q4_K_XL` | 1× RTX 3090 | 33.3 | 249 | 278,528 | 0.0032 / 97.9% |
| **Nanbeige 4.3 3B** `Q4_K_M` + DFlash 2 | 1× RTX 3090 | **79.3** *(`5.31×` vs. stock 8-bit KV)* | 549 | 131,072 | `0.0066` *(32K vs. 16-bit KV)* |
| **Qwen3.8 Flash-Next** 12–16 GB tier + MTP (`flash-next-server.sh`) | 1× RTX 3090 | **121.3–124.9** | **2,879–2,944** | 110,592 *(default)* | `0.087` *(legacy vs. Q8)* |

### 8 / 10 / 12 / 16 GB Consumer Cards (Real Physical RTX 30-Series Benchmarks)

Measured directly on physical consumer RTX 30-series cards at ~100K prompt depth (3–6 unique seeds, Dynamic Tiered KV ON, **0 out-of-memory errors**, **100% GPU prefill**):

| Real GPU Card | Model & Preset | Decode 100K (tok/s) | Prefill 100K (tok/s) | Context Fit (Tokens) | Quality (KLD / Top-1) |
|---|---|---:|---:|---:|---|
| **12 GB RTX 3080 Ti** | **Qwen4-35B-A3B** 3.5 bpw (`12qwen4`) | **191.8** | **2,401** | **262,144** | `0.034 / 94.1%` |
| **12 GB RTX 3060** | **Qwen4-35B-A3B** 3.5 bpw (`12qwen4`) | **101.0** | **2,262** | **262,144** | `0.034 / 94.1%` |
| **10 GB RTX 3080** | **Qwen4-35B-A3B** 3.1 bpw (`10qwen4`) | **166.1** | **4,755** | **262,144** | `0.047 / 92.8%` |
| **8 GB RTX 3070** | **Qwen4-35B-A3B** 2.9 bpw (`8qwen4`) | **106.7** | **2,528** | **212,992** | `0.059 / 92.1%` |
| **10 GB RTX 3080** | **Inkling 2 Mini** 3.7 bpw (`10ink`) | **66.9** | **1,070** | **262,144** | `0.011 / 96.1%` |
| **10 GB RTX 3080** | **Qwen3.8 27B** (`10dense`) | **46.4** | **901** | **180,224** | `0.059 / 94.0%` |
| **12 GB RTX 3080 Ti** | **Qwen3.8 27B** (`12dense`, headless) | **70.8** | — | **262,144** *(196K headed)* | `0.027 / 96.0%` |
| **8 GB RTX 3070** | **Qwen3.8 27B** (`8dense`, headless) | **41.4** | — | **204,800** | `0.087 / 92.5%` |
| **16 GB** | **Qwen4-35B-A3B** (`16qwen4`) & **Qwen3.8 27B** (`16dense`) | Fit verified (`256/256` greedy exact) | 100% GPU prefill | **262,144** | `0.034 / 94.1%` (Qwen 4) · `0.027 / 96.0%` (27B) |

- **Notes:** Small-card `Inkling 2 Mini` tiers (`8ink` / `10ink` / `12ink`) fit `212,992–262,144` context with 0 out-of-memory errors (`0.0063` KLD on 12 GB, `0.011 / 96.1%` on 8/10 GB). On 2× RTX 3090, `Qwen3.8 Flash-Next` also runs at `71.7 tok/s` at 100K depth with Dynamic Tiered KV.

## Quick Start

1. Download the **Linux tar** (Ubuntu 22.04+), **Windows zip** (`llama-server.exe`, bundled CUDA 12.4 runtime), or **Docker image** (`ghcr.io/jakeatx/llamampere:server-cuda12-v0.9.0.5`) from [Releases](https://github.com/JakeATX/llamAmpere/releases). Needs an RTX 30-series GPU and NVIDIA driver R550+ (no separate CUDA toolkit needed).
2. Download a model from the lineup above (`hf download <repo> --local-dir models`).
3. Start `llama-server` (or `llama-server.exe` on Windows — identical flags). Listens at `http://127.0.0.1:8080` with an OpenAI-compatible API and web UI. Explicit flags override presets; do not pass `-b` or `-ub`.

```bash
# Qwen4-35B-A3B, 24 GB (zero-flag defaults; sibling DFlash 2 auto-enabled at -np 1)
./llama-server -m models/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4_ple_q8_0.gguf -c 500224

# Qwen4-35B-A3B on 8 / 10 / 12 / 16 GB (--preset auto detects your VRAM class automatically)
./llama-server --preset auto -m models/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4_ple_q8_0.gguf

# Qwen4-35B-A3B across 2× 24 GB GPUs with asymmetric slot contexts (auto-replica 1+3 split, no spaces)
./llama-server -m models/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4_ple_q8_0.gguf -c 0 -np 4 --slot-ctx 1048576,307200,307200,307200

# Inkling 2 Mini, 24 GB (or 8/10/12 GB using 8ink / 10ink / 12ink)
./llama-server --preset 24ink -m models/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md models/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf

# Qwen3.8 27B Dense, 24 GB (or 8/10/12/16 GB using 8dense..16dense; keep LSA map beside small-card files)
./llama-server --preset 24dense -m models/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf

# Qwen3.8 Flash-Next (12–24 GB GPU + ample system RAM)
scripts/flash-next-server.sh -m models/flash-next/qwen3.8-flash-next-Swift1.5-ATX-AI3-00001-of-00002.gguf
```

- **Vision (`--mmproj`):** Add `--mmproj <file>` on Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 27B, or Gemma 4 31B (unused vision VRAM automatically frees `1.27 GB` between image turns).
- **Small cards & headless:** Append `-headless` (e.g., `--preset 12dense-headless`, `--preset 16qwen4-headless`) on GPUs without a display for extra headroom. Small-card Qwen3.8 27B needs `lsa-qwen38-27b-d2048.gguf` beside the model (plus `mtp-dm.gguf` on 8 GB); small-card Inkling needs free system RAM ≥ model file size.
- **Multi-user (`-np`):** Presets default to `-np 1` for peak single-user speed. Add `-np 2..4` on 24 GB (`--preset 24dense -np 4`, `--preset 24ink -np 4`, or Qwen4 `-np 2..4`); on 2× 24 GB GPUs, Qwen 4 automatically spawns per-GPU replicas (`--slot-ctx` supports asymmetric slot sizes with tightest-fit routing).
- **Full guide:** [WHATS_NEW.md](WHATS_NEW.md) · [docs/CHANGELOG.md](docs/CHANGELOG.md) · [docs/SETUP.md](docs/SETUP.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/AI_SETUP.md](docs/AI_SETUP.md)

## What's New in v0.9 (Current Release: v0.9.0.5)

- **Reliability & Stability Rollup (`v0.9.0.5`):** Adds `--kv-tier auto|on|off` (default `auto` stays on standard all-VRAM KV whenever the requested context fits and only engages tiered host-RAM spillover when needed), fixes Windows 11 12 GB + 32 GB RAM >32K / >128K context spillover (#233), auto-detects headless Linux GPUs and honors explicit full-context `--kv-gpu-tokens` (#230), fixes remaining MSVC COMDAT-folding guards and KV-tier state-machine edge cases, enables disk prompt-cache `< 25%` shared-prefix hits via saved checkpoints (#143), adds media disk prompt caching under auto `--cache-ram` (#209) and LRU eviction with `--cache-disk-max-age` (#210), and lands 17 community CUDA kernel, test-suite, and CI fixes (#200–#202, #204–#205, #211, #216–#224, #226, #229).
- **Windows Dynamic Tiered KV & 4-Bit `SJ-KVaRN` Native Fix:** Eliminates MSVC release-linker COMDAT-folding collisions inside `ggml-cuda.dll` so `Qwen4-35B-A3B` 4-bit `SJ-KVaRN` attention and Dynamic Tiered KV run natively on GPU on Windows alongside Linux (verified live on Windows 11 RTX 5070 12 GB + 32 GB RAM past 137K context with 0 out-of-memory errors).
- **Core Engine & Memory Architecture:** Ships **Dynamic Tiered KV Cache** (default ON across Linux and Windows, 8–24+ GB, zero out-of-memory errors, `100.0%` Top-1 match), **Dynamic Vision VRAM Borrowing** (`-1.27 GB` idle), **Adaptive LSA + CUDA Graph Reuse** (`+25.3%` bit-identical sparse decode, `50–64%` lower deep-context KLD), **Whole-Window CUDA Graphs**, and a faster 4-pass 4-bit `SJ-KVaRN` sealer.
- **Qwen4-35B-A3B & 6-Bit XL Speedups:** Hits **`370.0 tok/s`** 1-user and **`413.6 tok/s`** 4-user on `1× RTX 3090`, **`893.0 tok/s`** headless (`728.5` mixed desktop) on `2× RTX 3090` 4-user Replica, and **`+58.8%`** (`314.1 tok/s` 4-user) on 2-card 6-bit XL tensor split, plus asymmetric `--slot-ctx` auto-replica `1+3` balancing and tightest-fit routing.
- **Qwen3.8 27B, Inkling 2 Mini & Nanbeige 4.3 3B:** Dual-card 27B reaches **`193.8`** (1-user) / **`313.3 tok/s`** (4-user) on 14.4 GB and **`142.8`** / **`246.3 tok/s`** on our new **`19.99 GB` 5-bit v2** quant (`0.0015` KLD / `99.1%` Top-1 / `99.15%` EAR@100); **Inkling 2 Mini** restores full 256K DSpark drafting at **`178.6 tok/s`** (`2,632` prefill, `385K` ctx); **Nanbeige 4.3 3B** reaches **`79.3 tok/s`** (`5.31×` vs. stock 8-bit KV).
- **Real Small-Card Speeds, `--preset 16qwen4` & `--preset auto` Fix:** Verified on physical consumer RTX 30-series GPUs at 100K depth (`106.7` RTX 3070 · `166.1` RTX 3080 · `101.0` RTX 3060 · `191.8` RTX 3080 Ti, zero out-of-memory errors), adds `--preset 16qwen4`, and widens `--preset auto` VRAM class floors by `768 MiB` so real 8 / 10 / 12 / 16 GB NVIDIA GPUs auto-detect cleanly.

Full unified `v0.9` release notes, benchmarks, credits, and downloads: **[WHATS_NEW.md](WHATS_NEW.md)**. Earlier versions (`v0.8.x`, `v0.7.x`): **[docs/CHANGELOG.md](docs/CHANGELOG.md)**.

## License, Community & Credits

llamAmpere is MIT licensed (see [LICENSE](LICENSE)), based on mainline [llama.cpp](https://github.com/ggml-org/llama.cpp), includes TheTom's TurboQuant KV-cache work, and succeeds [llama-cpp-qwen-ampere](https://github.com/JakeATX/llama-cpp-qwen-ampere). See [CREDITS.md](CREDITS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

Our sparse-attention selector is adapted from Distilled Latent Sparse Attention (D-LSA, [arXiv:2610.42147v2](https://arxiv.org/abs/2610.42147v2)) using the authors' [Qwend2048 projection map](https://github.com/Prefrontal-AI/latent-sparse-attention/releases/tag/d-lsa-weights-v1); see [measured quality & limits](docs/KV-cache-quantization.md#lsa-attribution-and-measured-quality). Linux power/P2P community add-ons ([Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock), [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules)) are documented in [docs/SETUP.md](docs/SETUP.md).
