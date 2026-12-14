# llamAmpere

**llamAmpere** is [llama.cpp](https://github.com/ggml-org/llama.cpp) (mainline v1.0) tuned for **NVIDIA RTX 30-series (Ampere, `sm_86`)** GPUs from 8 GB to 24 GB. It combines custom Ampere CUDA kernels, our 4-bit **SJ-KVaRN** KV cache (which shrinks conversation memory roughly 4× so long chats fit in VRAM), dynamic tiered host-RAM failover, per-card quantized models, and one-flag `--preset` defaults across Linux, Windows, Docker, vision (`--mmproj`), and an OpenAI-compatible server.

> **Quick Glossary:**
> - **Drafter / MTP (Multi-Token Prediction) / DSpark / DFlash 2:** A lightweight helper model or built-in head that guesses several tokens ahead so the main model verifies them in one parallel pass.
> - **KLD (KL divergence) / Top-1:** Measures how closely a compressed model's next-token probabilities match the full-precision model (lower KLD is closer; Top-1 is how often the top predicted token agrees).
> - **CUDA graph:** Captures a repeating sequence of GPU work once and replays it with minimal CPU overhead.

## Model Lineup & Downloads

| Model | Card Tiers & Hugging Face Downloads | Key Ampere Optimizations |
|---|---|---|
| **Qwen4-35B-A3B** ([Collection](https://huggingface.co/collections/jakeatx/qwen4-35b-a3b-6b159efe967230e2b7ca90fc)) | [24 GB HQ (4.6 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF) · [24 GB 1M (3.7 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw-GGUF) · [12 GB (3.5 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF) · [10 GB (3.1 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-10GB-3.1bpw-GGUF) · [8 GB (2.9 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF) · [Companions](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF) (NVMe N-gram tables, vision `mmproj`, **DFlash 2** drafter) | Custom `sm_86` MoE (Mixture-of-Experts), attention, and 4-bit `SJ-KVaRN` kernels; zero-flag defaults + auto **DFlash 2** (`24 GB`, 1 user) with automatic built-in MTP fallback; `--preset 8/10/12/16qwen4` (`--preset auto`) with GPU expert caching and paged KV up to 1M context; asymmetric `--slot-ctx` 2-card Replica support |
| **Inkling 2 Mini** | [24 GB (5.4 & 4.4 bpw + drafter)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-GGUF) · [12 GB (4.1 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF) · [8 & 10 GB (3.7 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-SmallCard-GGUF) (vision `mmproj` in every repo) | Natively looped MoE with presets `24ink`, `12ink`, `10ink`, `8ink`; up to 614K context on 24 GB and 213K–262K on 8–12 GB; full 256K DSpark drafter context on 24 GB 1-user; page-locked host experts on Linux small cards |
| **Qwen3.8 27B Dense** (Swift 1.5) | [24 GB (4.2 bpw)](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4) · [16 & 12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3) · [10 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2) · [8 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB) · Looped: [24 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4-Looped-GGUF), [12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped-GGUF) | Built-in MTP drafter + Ampere weight formats; presets `24dense`, `16dense`, `12dense`, `10dense`, `8dense`; adaptive latent sparse attention (LSA, which selects only the most relevant past conversation blocks) with CUDA graph reuse + host KV offload for 180K–262K context on 8–12 GB; automatic 2-card `--split-mode tensor` (KLD 0.00045) |
| **Qwen3.8 Flash-Next** ([Collection](https://huggingface.co/collections/jakeatx/qwen38-flash-next-6ae148b9e743c8905b00c70d)) | [24 GB tier (85.0 GiB)](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI4) · [12–16 GB tier (74.6 GiB)](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI3) · [MTP Drafter](https://huggingface.co/jakeatx/Swift-1.5-Qwen3.8-Flash-Next-MTP-Drafter-GGUF) · [Looped adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) | Split GPU/RAM MoE with VRAM expert cache (`--moe-cache`), hybrid GPU/RAM KV (`--kv-gpu-tokens`), and `scripts/flash-next-server.sh` |
| **Gemma 4 31B** | Standard GGUF files (e.g., `IQ4_XS` + MTP drafter + `mmproj-F16.gguf`) | Automatic 1-slot 4-bit SJ-KVaRN KV cache (-738 MiB VRAM vs `q8_0` at 40K, KLD 0.0016 / 98.0% top-1), fast 512-wide attention, MTP pinning across 2 cards |

## Verified Speeds & Quality

Benchmarked at ~100K-token prompts (chat template, temperature 1.0, 5,120-token natural replies, never greedy) with 4-bit **SJ-KVaRN** KV cache. Full methodology and older rows: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 24 GB RTX 3090 (1-Card & 2-Card Headlines)

| Model & Setup | Card(s) | Decode 100K (tok/s) | Prefill 100K (tok/s) | Max Context | Quality (KLD / Top-1 vs FP/BF16) |
|---|---|---:|---:|---:|---|
| **Qwen4-35B-A3B** 24 GB HQ (4.6 bpw + MTP, **2-card, 4-user Replica**, v0.9.0.2) ¹ | 2× RTX 3090 | **728.5** *(706.6 @ 300 W)* | 4,922 *(per-card 1-user @ 350 W)* | 428K–524K | **0.017 / 95.6%** (-18.9% vs `UD-IQ4_XS`) |
| **Qwen4-35B-A3B** 24 GB HQ (4.6 bpw + MTP, **1 / 2 / 4 users**, v0.9.0.2) ¹ | 1× RTX 3090 | **358.5 / 416.8 / 401.2** *(300 W)* | **4,922** *(v0.8.1 350 W)* | 500,224 | **0.017 / 95.6%** |
| **Qwen4-35B-A3B** 24 GB 1M (3.7 bpw + MTP, v0.8.1) ² | 1× RTX 3090 | **270.0** | **5,327** | 1,048,576 | **0.030 / 94.3%** |
| **Inkling 2 Mini** 5.4 bpw + DSpark (`24ink`, **v0.9.0.2**) ³ | 1× RTX 3090 | **178.6** ³ | **2,632** ³ | 385,024 | **0.0032 / 98.1%** |
| *stock llama.cpp b12627*, Inkling 2 Mini `UD-Q4_K_XL` ³ | 1× RTX 3090 | 33.3 | 249 | 278,528 | 0.0032 / 97.9% |
| **Qwen3.8 27B** 4.2 bpw + MTP (**2-card: 1-user / 4-user**, v0.9.0.2) ⁴ | 2× RTX 3090 | **188.0 / 303.9** *(300 W)* | 1,350 *(1-card v0.7.1 350 W)* | 262,144/card | **0.0078 KLD** (-10.4% vs `IQ4_XS-M`) |
| **Qwen3.8 27B** 4.2 bpw + MTP (**1-card: 1-user / 2-user**, v0.9.0.2) ⁴ | 1× RTX 3090 | **135.3 / 187.2** ⁴ | 1,350 *(v0.7.1)* | 262,144 | **0.0078 KLD** |
| **Qwen3.8 Flash-Next** 12–16 GB tier + MTP (`flash-next-server.sh`, v0.6.3) ⁵ | 1× RTX 3090 | **121.3–124.9** | **2,879–2,944** | 110,592 (default) | 0.087 (legacy vs Q8) |

### 8 / 10 / 12 / 16 GB Cards (Real Cards & Fit Matrix)

| Card | Model & Preset | Decode 100K | Context Fit (Tokens) | Quality (KLD / Top-1) |
|---|---|---:|---:|---|
| 16 / 12 / 10 / 8 GB | **Qwen4-35B-A3B** (`16qwen4` / `12qwen4` / `10qwen4` / `8qwen4`) | Fit & 100% GPU prefill verified *(zero out-of-memory errors; physical small-card speed gates separate)* | **262,144** (16/12/10 GB) · **212,992** (8 GB) | `0.034 / 94.1%` (12 GB) · `0.047 / 92.8%` (10 GB) · `0.059 / 92.1%` (8 GB) |
| 16 GB | **Qwen3.8 27B** (`16dense`, v0.9.0.2) | 256/256 greedy exact fit *(physical 16 GB speed gate separate)* | **262,144** | `0.027 / 96.0%` |
| 12 / 10 / 8 GB | **Inkling 2 Mini** (`12ink` / `10ink` / `8ink`) | Fit verified *(zero out-of-memory errors; physical small-card speed gates separate)* | **262,144** (12/10 GB) · **212,992** (8 GB) | `0.0063` KLD (12 GB) · `0.011 / 96.1%` (10/8 GB) |
| 12 GB | **Qwen3.8 27B** (`12dense`, v0.7) ⁶ | **70.8** *(real RTX 3080 Ti)* | 196,608 (262,144 headless) | `0.027 / 96.0%` |
| 10 GB | **Qwen3.8 27B** (`10dense`, v0.7.0.1) ⁶ | **60.8** *(real RTX 3080)* | 180,224 (212,992 headless) | `0.059 / 94.0%` |
| 8 GB | **Qwen3.8 27B** (`8dense`, v0.7.1) ⁶ | **41.4** *(real RTX 3070)* | 204,800 (headless only) | `0.087 / 92.5%` |

- **Notes:** ¹ 2× RTX 3090 (300 W) and 1× RTX 3090 (300 W) on `Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf` + prompt-lookup embedding (`--ple qwen4_ple_iq4_nl.gguf`), 5,120-tok natural replies. 2-card, 4-user 100K Replica measured `706.6 tok/s` 3-seed mean at 300 W (`712.0 / 700.5 / 707.4`, `~728.5` at 350 W) with one display-attached GPU (`362.7 tok/s`) and one headless GPU (`432.9 tok/s` per card mean, or `~893 tok/s` across two headless 350 W cards). ² RTX 3090 350 W, 131K ctx, 6 seeds (`v0.8.1`). ³ RTX 3090 Ti at 350 W (`182.3 tok/s` mean decode, `2,686 tok/s` prefill, shown 2% lower as RTX 3090 350 W) vs stock `llama.cpp` b12627 (`33.3`, 8-bit KV, no drafter). ⁴ 4.2 bpw Qwen3.8 27B (`...-ATX-AI4.gguf`) on RTX 3090 Ti at 350 W (shown 2% lower as RTX 3090 350 W for 1-card, 3–4 seeds) and 2× RTX 3090 at 300 W (2-card: `303.9` clean 3-seed mean / `313.3` all-4-seed mean). ⁵ RTX 3090 350 W, ample RAM. ⁶ Physical consumer cards: RTX 3080 Ti 12 GB headless, RTX 3080 10 GB 320 W headless (6 seeds), RTX 3070 8 GB 220 W PCIe 4.0 x16 (6 seeds; PCIe 3.0 measured `35.7`). Small-card `Inkling 2 Mini` tiers (`8ink`/`10ink`/`12ink`) also fit `212,992–262,144` ctx with zero out-of-memory errors.

## Quick Start

1. Download the **Linux tar** (Ubuntu 22.04+), **Windows zip** (`llama-server.exe`, bundled CUDA 12.4 runtime), or **Docker image** (`ghcr.io/jakeatx/llamampere:server-cuda12-v0.9.0.2`) from [Releases](https://github.com/JakeATX/llamAmpere/releases). Needs an RTX 30-series GPU and NVIDIA driver R550+ (no separate CUDA toolkit needed).
2. Download a model from the lineup above (`hf download <repo> --local-dir models`).
3. Start `llama-server` (or `llama-server.exe` on Windows — identical flags). Listens at `http://127.0.0.1:8080` with an OpenAI-compatible API and web UI. Explicit flags override presets; do not pass `-b` or `-ub`.

```bash
# Qwen4-35B-A3B, 24 GB (zero-flag defaults; sibling DFlash 2 auto-enabled at -np 1)
./llama-server -m models/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4_ple_q8_0.gguf -c 500224

# Qwen4-35B-A3B on 8 / 10 / 12 / 16 GB (--preset auto picks 8/10/12/16qwen4 from your VRAM)
./llama-server --preset auto -m models/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4_ple_q8_0.gguf

# Qwen4-35B-A3B across 2× 24 GB GPUs with asymmetric slot contexts (auto-replica [1, 3] split)
./llama-server -m models/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4_ple_q8_0.gguf -c 0 -np 4 --slot-ctx 1000000,300000,300000,300000

# Inkling 2 Mini, 24 GB (or 8/10/12 GB using 8ink / 10ink / 12ink)
./llama-server --preset 24ink -m models/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md models/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf

# Qwen3.8 27B Dense, 24 GB (or 8/10/12/16 GB using 8dense..16dense; keep LSA map beside small-card files)
./llama-server --preset 24dense -m models/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf

# Qwen3.8 Flash-Next (12–24 GB GPU + ample system RAM)
scripts/flash-next-server.sh -m models/flash-next/qwen3.8-flash-next-Swift1.5-ATX-AI3-00001-of-00002.gguf
```

- **Vision (`--mmproj`):** Add `--mmproj <file>` on Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 27B, or Gemma 4 31B (unused vision VRAM automatically frees between image turns).
- **Small cards & headless:** Append `-headless` (e.g., `--preset 12dense-headless`, `--preset 16qwen4-headless`) on GPUs without a display for extra headroom. Small-card Qwen3.8 27B needs `lsa-qwen38-27b-d2048.gguf` beside the model (plus `mtp-dm.gguf` on 8 GB); small-card Inkling needs free system RAM ≥ model file size.
- **Multi-user (`-np`):** Presets default to `-np 1` for peak single-user speed. Add `-np 2..4` on 24 GB (`--preset 24dense -np 4`, `--preset 24ink -np 4`, or Qwen4 `-np 2..4`); on 2× 24 GB GPUs, Qwen 4 automatically spawns per-GPU replicas (`--slot-ctx` supports asymmetric slot sizes).
- **Full guide:** [WHATS_NEW.md](WHATS_NEW.md) · [docs/CHANGELOG.md](docs/CHANGELOG.md) · [docs/SETUP.md](docs/SETUP.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/AI_SETUP.md](docs/AI_SETUP.md)

## What's New (v0.9.0.2)

- **Qwen4-35B-A3B 2-Card, 4-User & Multi-User (`706.6 tok/s` @ 300 W / `~728.5` @ 350 W mixed; `432.9 tok/s/card` headless):** Closed the 9-to-32-token verify slowdown cliff and tuned multi-user drafter sliding-window defaults (`192K` for 4+ users, **`401.2 tok/s`** 1-card 4-user), pushing 1-card, 2-user up to **`416.8 tok/s`** clean default (`432.5` opt-in FP16 at 300 W) and adding **`+58.8%`** on 2-card 6-bit XL Qwen 4 (`304.7 tok/s` across 4 users at 100K).
- **Qwen3.8 27B Dual-Card Sweep & Multi-User (`+13.4%` 1-card, 2-user):** Peer-aware equal-depth drafting + multi-user attention/shortlist wins deliver **`188.0 tok/s` (2-card, 1-user 100K)** and **`303.9 tok/s` clean 3-seed mean (2-card, 4-user 100K; `313.3` all 4 seeds)** on 2× RTX 3090 (300 W), with tuned `96K` 2-user draft window (`+3.0%` at 2 users × 100K).
- **Inkling 2 Mini `182+` (`24ink`), `--preset 16qwen4`, & Asymmetric `--slot-ctx` Replica:** Restores full 256K DSpark drafting (`182.3 tok/s` mean on RTX 3090 Ti 350 W at 100K), adds `16qwen4` / `--preset auto` + adaptive sparse-attention CUDA graph reuse on small cards, and balances asymmetric `--slot-ctx` across multi-GPU replicas with tightest-fit routing.

Full release highlights, credits, and download notes: **[WHATS_NEW.md](WHATS_NEW.md)**. Earlier versions (`v0.9.0.1`, `v0.9`, `v0.8.x`, `v0.7.x`): **[docs/CHANGELOG.md](docs/CHANGELOG.md)**.

## License, Community & Credits

llamAmpere is MIT licensed (see [LICENSE](LICENSE)), based on mainline [llama.cpp](https://github.com/ggml-org/llama.cpp), includes TheTom's TurboQuant KV-cache work, and succeeds [llama-cpp-qwen-ampere](https://github.com/JakeATX/llama-cpp-qwen-ampere). See [CREDITS.md](CREDITS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

Our sparse-attention selector is adapted from Distilled Latent Sparse Attention (D-LSA, [arXiv:2610.42147v2](https://arxiv.org/abs/2610.42147v2)) using the authors' [Qwend2048 projection map](https://github.com/Prefrontal-AI/latent-sparse-attention/releases/tag/d-lsa-weights-v1); see [measured quality & limits](docs/KV-cache-quantization.md#lsa-attribution-and-measured-quality). Linux power/P2P community add-ons ([Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock), [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules)) are documented in [docs/SETUP.md](docs/SETUP.md).
