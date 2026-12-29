# llamAmpere

**llamAmpere** is [llama.cpp](https://github.com/ggml-org/llama.cpp) (mainline v1.0) tuned for **NVIDIA RTX 30-series (Ampere, `sm_86`)** GPUs from 8 GB to 24+ GB. It combines custom Ampere CUDA kernels, our 4-bit **SJ-KVaRN** KV cache (cutting conversation memory roughly 4× so long chats fit in VRAM), Dynamic Tiered KV host-RAM failover, bounded hot-expert RAM + direct SSD streaming (`--moe-ram-mib`), native `.safetensors` directory loading with **EXL3-KFC** support (ported from `spiritbuun/buun-llama-cpp`, MIT) alongside native **EXL3**, one-flag runtime decensoring (`--decensor`), default direct PCIe P2P transport, and one-flag `--preset` defaults across Linux, Windows, Docker, vision (`--mmproj`), and an OpenAI-compatible server.

> **Quick Glossary:**
> - **Drafter / MTP (Multi-Token Prediction) / DSpark / DFlash 2:** A lightweight helper model or built-in head that guesses several tokens ahead so the main model verifies them in one parallel pass.
> - **KLD (KL divergence) / Top-1 / EAR:** Measures how closely a compressed model matches the full-precision model (lower KLD is closer; Top-1 is how often the top predicted token agrees; EAR is Expected Agreement Rate across the probability distribution).
> - **CUDA graph:** Captures a repeating sequence of GPU work once and replays it with minimal CPU overhead.

## Model Lineup & Downloads

| Model | Card Tiers & Hugging Face Downloads | Key Ampere Optimizations |
|---|---|---|
| **Qwen4-35B-A3B** ([Collection](https://huggingface.co/collections/jakeatx/qwen4-35b-a3b-6b159efe967230e2b7ca90fc)) | [24 GB HQ (4.6 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF) · [24 GB 1M (3.7 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw-GGUF) · [12 GB (3.5 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF) · [10 GB (3.1 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-10GB-3.1bpw-GGUF) · [8 GB (2.9 bpw)](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF) · [Companions](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF) (NVMe N-gram tables, vision `mmproj`, **DFlash 2** drafter) | Custom `sm_86` MoE (Mixture-of-Experts), attention, and 4-bit `SJ-KVaRN` kernels; zero-flag defaults + auto **DFlash 2** (`24 GB`, 1 user) with automatic built-in MTP fallback; `--preset 8/10/12/16qwen4` (`--preset auto`) with GPU expert caching and Dynamic Tiered KV (`-np 2..4` on `12/16qwen4`); asymmetric `--slot-ctx` 2-card Replica support |
| **Inkling 2 Mini** | [24 GB (5.4 & 4.4 bpw + drafter)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-GGUF) · [12 GB (4.1 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF) · [8 & 10 GB (3.7 bpw)](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-SmallCard-GGUF) (vision `mmproj` in every repo) | Natively looped MoE with presets `24ink`, `12ink`, `10ink`, `8ink`; dynamic `--loop-effort-map` per-request loop scaling (#182); up to 614K context on 24 GB and 213K–262K on 8–12 GB; full 256K DSpark drafter context on 24 GB 1-user; page-locked host experts on Linux small cards |
| **Qwen3.8 27B Dense** (Swift 1.5) | [24 GB (4.2 bpw)](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4) · [16 & 12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3) · [10 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2) · [8 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB) · Looped: [24 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4-Looped-GGUF), [12 GB](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-12GB-3.0bpw-Looped-GGUF) | Built-in MTP drafter + Ampere weight formats (including `19.99 GB` 5.79 bpw near-lossless 5-bit v2 tier); lossless `v0.9.1` single-card & default P2P 2-card speedups; presets `24dense`–`8dense` (`-np 2..4` on `12/16/24dense`); adaptive LSA with CUDA graph reuse + host KV offload (`180K–262K` on 8–12 GB); automatic 2-card `--split-mode tensor` (KLD `0.00045`) |
| **DeepSeek-V4.1-Flash & Qwen3.8 Flash-Next** | Standard multi-part giant MoE GGUFs (`552B` / `125B`) + optional NVMe Engram `--ple` | Bounded hot-expert pinned RAM tier (`--moe-ram-mib`, `#196`) + direct SSD streaming (`5.86 GiB/s`), multi-GPU MoE cache splitting (`#123`), 2-card Expert Parallelism over direct P2P (`4 × 250K` context on 48 GB VRAM + 96 GB RAM), and `scripts/flash-next-server.sh` |
| **Muse Glimmer 1.5 30B** | Standard GGUFs (`INT4-Q4_K`, `UD-IQ4_XS`) & Ampere mixed-precision (`5 bpw` / `10 GB`) + **DFlash 2** drafter + vision `mmproj` | 4-bit `SJ-KVaRN` KV cache by default (global layers 4-bit, sliding window `F16`; `-ctk f16 -ctv f16` for `F16` everywhere, which fits ~110K on 24 GB with DFlash 2), **Dynamic Tiered Memory + Adaptive Sparse Attention** on 10 GB cards (`50K/100K/250K` with 0 OOMs), exact lossless tree speculation (`--spec-tree`, `+16.8%` 5-bit decode), default-ON multi-user shared draft planner (`+31.0%` 4u / `+15.2%` 2u), compact `Q4U` + `s4` verify GEMM (`+21.5%` decode, `-1,054 MiB` VRAM), native 128×128 integer tensor-core prefill, and direct 8-bit/4-bit KV verify FlashAttention |
| **Gemma 4 31B, Mistral 5 (NemoChonk) & Nanbeige 4.3 3B** | Standard GGUF files (e.g., Gemma 4 `IQ4_XS` + MTP + `mmproj-F16.gguf`; Mistral 5 Nano 41.3 GiB + Pixtral `mmproj`; Nanbeige `Q4_K_M` + DFlash 2) | Automatic 4-bit `SJ-KVaRN` KV cache across all three; on Mistral 5 Nano: single-sync batched GPU logit filter (`+2.1%–4.3%` bit-exact decode), Split-BF16 tensor-core recurrent prefill (`+9.4%` at 30K), lossless ReLU² activation-sparse MoE down-projection (`2.8×–4.1×`), hybrid dual-engine interactive prefill (`2.26×–2.85×` at 1.5K), `T=8` MTP + lookup tail chaining, persistent hot-expert warm-boot profiles (`--moe-warmboot-profile`), 1-card **108.0+ tok/s** 96K decode · **107.5** (2u) · **129.8** (4u), and 2-card hybrid P2P (**129.7** 1u / **251.6 tok/s** 4u at 100K); automatic DFlash 2 + 128-wide split-half attention on Nanbeige 4.3 3B (`5.31×` faster than stock 8-bit KV at 100K) |

## Verified Speeds & Quality (v0.9.5)

Benchmarked at ~96K–100K-token prompts (chat template, temperature 1.0, 5,120-token natural replies, never greedy) with 4-bit **SJ-KVaRN** KV cache. Our published 24 GB speeds come from tensor-unlocked cards. Full methodology and historical rows: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 24 GB & Dual-24 GB RTX 3090 Headlines

| Model & Setup | Card(s) | Decode 100K (tok/s) | Prefill 100K (tok/s) | Max Context | Quality (KLD / Top-1 vs. BF16) |
|---|---|---:|---:|---:|---|
| **Muse Glimmer 1.5 30B** (`INT4-Q4_K` + DFlash 2, **1-card, 1-user**) | 1× RTX 3090 *(300 W)* | **107.9** *(`+21.5%`, 6/6 seeds, `-1,054 MiB` VRAM)* | **1,354** *(`+14.4%` compact Q4U)* | 110,592+ | `0.000017` verify KLD *(60× closer to exact F32)* |
| **Mistral 5 Nano** (41.3 GiB, **2-card P2P: 1-user / 4-user**) | 2× RTX 3090 | **129.7** *(1u)* / **251.6** *(4u, `--spec-type none`)* | **3,544** *(214K, all experts GPU-resident)* | 262,144 | Unbiased (`--moe-cache-prior 0`) |
| **Mistral 5 Nano** (41.3 GiB, **1-card: 1u / 2u / 4u**) | 1× RTX 3090 *(300 W)* | **108.0+** *(1u, `+2.1%–4.3%` GPU logit filter)* · **107.5** *(2u)* · **129.8** *(4u)* | **2,917** *(30K Split-BF16)* · **2,777** *(96K)* · **721–886** *(1.5K)* | 131,072+ | **0.0066 / 97.0%** (`Δ = +0.000025` vs legacy; 4-bit SJ-KVaRN KV) |
| **Qwen4-35B-A3B** 24 GB HQ (4.6 bpw + DFlash 2/MTP, **2-card, 4-user Replica**) | 2× RTX 3090 | **893.0** *(headless · `728.5` mixed desktop)* | 6,864 *(per-card)* | 262,144/card | **0.017 / 95.6%** (`-18.9%` vs. `UD-IQ4_XS`) |
| **Qwen4-35B-A3B** 24 GB HQ (4.6 bpw + DFlash 2/MTP, **1-user / 4-user**) | 1× RTX 3090 | **370.0 / 413.6** | **6,864** | 500,224 *(1u)* · 428,672 *(4u)* | **0.017 / 95.6%** |
| **Qwen4-35B-A3B** 6-bit XL (30.45 GB, **2-card, 4-user Tensor Split**) | 2× RTX 3090 | **314.1** *(`+58.8%`; `+2.5%` P2P decode)* | **4,768** *(`+12.5%` P2P)* | 428,672 | **0.0091 / 96.8%** |
| **Qwen4-35B-A3B** 24 GB 1M (3.7 bpw + MTP) | 1× RTX 3090 | **270.0** | **5,327** | 1,048,576 | **0.030 / 94.3%** |
| **Qwen3.8 27B** 4.2 bpw (14.4 GB + MTP, **2-card P2P: 1-user / 4-user**) | 2× RTX 3090 | **196.9–219.9 / 313.3** | **1,958** *(2-card P2P)* | 262,144/card | **0.0078 / 97.7%** (`2.18×` lower KLD vs. QEngine INT4) |
| **Qwen3.8 27B** 4.2 bpw (14.4 GB + MTP, **1-card: 1-user / 2-user**) | 1× RTX 3090 *(unlocked)* | **111.7 / 188.8** *(fresh prompts, 6/6 seeds · 153.0 @ 3K)* | 1,350 | 262,144 | **+10.8% vs. `v0.9.0.5`** · `144.6` vs. QEngine `142.1` *(repetitive agent-style prompts, 4 seeds)* · **0.0078 / 97.7%** (`2.18×` lower KLD vs. QEngine INT4) |
| **Qwen3.8 27B** 5.79 bpw (**19.99 GB 5-bit v2** + MTP, **2-card: 1-user / 4-user**) | 2× RTX 3090 | **142.8 / 246.3** | Pipelined P2P | 262,144 *(1u)* · 428,672 *(4u)* | **0.0015 / 99.1%** (`99.15%` EAR@100; `-17.0%` vs. `UD-Q5_K_XL`) |
| **Inkling 2 Mini** 5.4 bpw + DSpark (`24ink`) | 1× RTX 3090 | **178.6** | **2,632** | 385,024 | **0.0032 / 98.0%** *(5.36× decode vs. stock `33.3`)* |
| **Nanbeige 4.3 3B** `Q4_K_M` + DFlash 2 | 1× RTX 3090 | **79.3** *(`5.31×` vs. stock 8-bit KV)* | 549 | 131,072 | `0.0066` *(32K vs. 16-bit KV)* |
| **DeepSeek-V4.1-Flash 552B** (2-card Expert Parallelism + P2P + 4-bit SSD Engram, 96 GB RAM) | 2× RTX 3090 | **7.74–9.73** *(1u)* / **6.80–7.53** *(4u wall)* | **19.97** *(`9.5×`)* | 1,000,000 *(4×250K, 1.80 GiB KV)* | **100.0% Top-1 (`0.0` KLD, lossless 2-card Expert Parallelism)** |

### 8 / 10 / 12 / 16 GB Consumer Cards (Real Physical RTX 30-Series Benchmarks)

Measured directly on physical consumer RTX 30-series cards at ~100K prompt depth (3–6 unique seeds, Dynamic Tiered KV ON, **0 out-of-memory errors**, **100% GPU prefill**):

| Real GPU Card | Model & Preset | Decode 100K (tok/s) | Prefill 100K (tok/s) | Context Fit (Tokens) | Quality (KLD / Top-1) |
|---|---|---:|---:|---:|---|
| **10 GB RTX 3080** *(300 W)* | **Muse Glimmer 1.5 30B** (10 GB + Dynamic Tiered KV + LSA) | **45.4** *(50K)* · **41.5** *(100K)* · **38.6** *(250K)* · **62.7** *(100K DFlash 2)* | **1,360** *(50K)* · **1,209** *(100K)* · **848** *(250K)* | **262,144** *(headed ≤ 8,991 MiB)* | `0` OOMs · `100%` natural EOS · `9,683 MiB` headless DFlash 2 |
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

### Optional: unlock full tensor speed on GeForce cards

NVIDIA limits FP16/BF16 tensor math on many GeForce cards. These third-party projects remove that limit. They mainly help prompt processing; expect little change in reply speed. We did not write them, and you use them at your own risk. Our published speeds come from unlocked cards.

- **Windows or Linux:** [nv-uefi-unlocker](https://github.com/physicsdolphin/nv-uefi-unlocker) runs from a USB stick before the OS starts. Its authors list GTX 16 and RTX 20/30/40 support. Nothing is flashed and powering off clears it. Read its FAQ on Secure Boot and sleep first. We have not tested it.
- **Linux:** [gpu-unlock](https://github.com/Zagitta/gpu-unlock) is a kernel module. This is what our RTX 3090 and 3090 Ti use.
- **Two cards on Linux:** direct card-to-card transfers, see [docs/p2p-unlock.md](docs/p2p-unlock.md).
- **Two cards, `-sm tensor`:** what works and the switches, see [docs/tensor-split.md](docs/tensor-split.md).

Use only one tensor unlock at a time.

## Quick Start

1. Download the **Linux tar** (Ubuntu 22.04+) or **Windows zip** (`llama-server.exe`, bundled CUDA 12.4 runtime) from [Releases](https://github.com/JakeATX/llamAmpere/releases). Needs an RTX 30-series GPU and NVIDIA driver R550+ (no separate CUDA toolkit needed).
2. Download a model from the lineup above (`hf download <repo> --local-dir models`).
3. Start `llama-server` (or `llama-server.exe` on Windows — identical flags). Listens at `http://127.0.0.1:8080` with an OpenAI-compatible API and web UI. Explicit flags override presets; do not pass `-b` or `-ub`.
4. Open http://localhost:8080 in a browser for the chat UI.

```bash
# Qwen4-35B-A3B, 24 GB (zero-flag defaults; sibling DFlash 2 auto-enabled at -np 1)
./llama-server -m models/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4_ple_q8_0.gguf -c 500224

# Qwen4-35B-A3B on 8 / 10 / 12 / 16 GB (--preset auto detects VRAM automatically; -np 2..4 on 12/16 GB)
./llama-server --preset auto -m models/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4_ple_q8_0.gguf

# One-flag zero-VRAM runtime decensoring on any model (<10 ms cached startup)
./llama-server -m models/Qwen3.8-27B-UD-Q4_K_XL.gguf --decensor -fa on --jinja

# Direct EXL3 / EXL3-KFC .safetensors folder loading with 4-bit SJ-KVaRN KV cache (no GGUF conversion needed)
./llama-server -m models/my-exl3-safetensors-folder/ -fa on --jinja -ctk sjkvarn4 -ctv sjkvarn4

# Giant MoE exceeding host RAM with bounded pinned RAM + direct SSD streaming (#196)
./llama-server -m models/huge-moe.gguf --cpu-moe --moe-ram-mib 16384 --moe-cache auto -c 131072

# Inkling 2 Mini, 24 GB with optional per-request loop-pass scaling (--loop-effort-map)
./llama-server --preset 24ink -m models/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf -md models/Inkling-2-Mini-ATX-Drafter-Q8_0.gguf

# Qwen3.8 27B Dense, 24 GB (or 8..16 GB using 8dense..16dense; keep LSA map beside small-card files)
./llama-server --preset 24dense -m models/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
```

- **Vision (`--mmproj`):** Add `--mmproj <file>` on Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 27B, Gemma 4 31B, Muse Glimmer 1.5, or Mistral 5 Nano (dynamic vision frees unused VRAM between image turns; Pixtral vision encodes run in a single CUDA graph on RTX 3090).
- **Small cards & headless:** Append `-headless` (e.g., `--preset 12dense-headless`, `--preset 16qwen4-headless`) on GPUs without a display for extra headroom. Small-card Qwen3.8 27B needs `lsa-qwen38-27b-d2048.gguf` beside the model (plus `mtp-dm.gguf` on 8 GB); small-card Inkling needs free system RAM >= model file size.
- **Multi-user (`-np`):** Presets default to `-np 1` for peak single-user speed. Explicit `-np 2..4` (or `--slot-ctx`) works on `24dense`, `16dense`, `12dense`, `16qwen4`, `12qwen4`, and `24ink`; on 2× 24 GB GPUs, Qwen 4 automatically spawns per-GPU replicas (`--slot-ctx` supports asymmetric slot sizes with tightest-fit routing).
- **Full guide:** [WHATS_NEW.md](WHATS_NEW.md) · [docs/CHANGELOG.md](docs/CHANGELOG.md) · [docs/SETUP.md](docs/SETUP.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/AI_SETUP.md](docs/AI_SETUP.md)

## What's New in v0.9.5

- **4-Bit (`AIT4V`) Ampere Kernel Speedups (isolated single-tensor):** Adds tuned small-batch (`N=1..16`) kernels and a `/256` scale cadence (`N>=257`) on integer-GEMM prefill (`801–837 GB/s` / `85.6–89.4%` BW at `N=1`, `+44.7%` to `+72.8%` at `N=8`, `+66.9%` to `+109.2%` at `N=16`, `+19.9%` to `+20.9%` / `143.9–151.5 TOPS` at `N=2048` on RTX 3090, bit-identical, `0` spills; unsplit tensors only — split high/low model throughput matches `v0.9.4.1`).
- **Multi-User Memory Safety & CUDA Stability:** Respects Linux `cgroup` v2 memory limits (`docker --memory`, systemd `MemoryMax`) for tiered KV sizing, bounds `F16` attention-cache copies across multiple streams with full single-user prompt-batch headroom, frees per-context CUDA counter slots on context destruction (fixing rare Qwen 4 reload/sleep-wake rounding drift), and restores cleared cells during sliding-window cache batch dry runs.
- **Resilient Streaming Chat & Tool-Call Parsing:** Fixes Responses (`/v1/responses`) and Messages (`/v1/messages`) API stream block opening at reply end, and returns malformed chat replies as plain text with a warning instead of HTTP 500 (caveat: streams that already emitted a tool call still error, and raw model markers may appear in plain text).
- **Upstream `llama.cpp` Sync (`b13209`–`b13741`) & Pinned Web UI:** Cleanly syncs upstream chat/Jinja/grammar, multimodal/converter, GGML/CPU/server, sticky-NaN recurrent state, misaligned cuBLAS, `>65K`-token loop, and `nvcc 12.4` `#pragma unroll` fixes, and pins the embedded Web UI to upstream `b13741` (301 assets) across Linux and Windows.

### Highlights from v0.9.4.1

- **Exact Structured-Output Drafting & Multi-User Reliability:** Keeps exact probabilistic draft verification default-ON under grammars/tool calls (with zero mode bias under grammars and exact ID-match fallback under opt-in forced-grammar drafting), fixes 2–4 user recurrent state rollback on hybrid models (plus a rare multi-user `n > 1` draft-model bookkeeping edge case on Qwen 3.5 class models; single-card presets unaffected), fixes 4-bit `SJ-KVaRN` checkpoint trailer restores (`#297`), fixes streaming audio n-gram drafter null safety, and preserves exact Jinja unsigned 64-bit integers.
- **Muse Glimmer 1.5, Mistral 5 Nano & Tiered Memory:** Defaults Muse Glimmer 1.5 global attention layers to 4-bit `SJ-KVaRN` KV cache (sliding-window layers stay `F16`; `-ctk f16 -ctv f16` restores `F16` everywhere), lands hardened auxiliary-stream overlap & 6-way fused linear-attention input projection (`+7.4%` mean decode at 100K on Mistral 5 Nano, `0 B` spills), improves multi-user tiered KV sizing, and adds five CUDA runtime safety fixes (`0` register/spill regressions).

### Highlights from v0.9.4

- **Dynamic Tiered Memory + Adaptive Sparse Attention on 10 GB Consumer Cards (Muse Glimmer 1.5):**
  - Extends 3-stage Dynamic Tiered KV (`--kv-tier auto`) + Adaptive Sparse Attention (`--attn-sparse lsa --lsa-map`) to head-dimension 128 and sliding-window models. Measured on a real **10 GB RTX 3080 (`300 W`, PCIe 4.0 ×16)** with 0 OOMs and 100% natural EOS: **`45.4 / 41.5 / 38.6 tok/s`** decode and **`1,360 / 1,209 / 848 tok/s`** prefill across **`50K / 100K / 250K`** headed (`≤ 8,991 MiB` VRAM), plus **`62.7 tok/s`** decode / **`961 tok/s`** prefill at 100K headless with DFlash-2 (`9,683 MiB`).
- **Bit-Exact Decode & Prefill Speedups (`sm_86`, `0 B` Spills):**
  - **Mistral 5 Nano & MoE Acceleration:** Single-sync batched GPU logit filtering + IEEE-754 float-bias INT8 epilogues add **`+2.1%–4.3%`** bit-exact decode; Split-BF16 tensor-core recurrent prefill boosts 30K Nano prefill by **`+9.4%`** (`2,667 → 2,917 tok/s`); lossless ReLU² activation-sparse MoE down-projection speeds up sparse down-projections by **`2.8×–4.1×`** (GPU) and **`2.1×–4.3×`** (CPU).
  - **Muse Glimmer 1.5 & Long-Context Attention:** Exact lossless tree speculation (`--spec-tree`) lifts 5-bit 95.6K decode by **`+16.8%`** (`74.9 → 87.5 tok/s`, 6/6 seeds); default-ON multi-user DFlash-2 draft planner adds **`+31.0%`** (4u) / **`+15.2%`** (2u); default-ON Ampere `Q8_0`/`Q4_0` KV tensor-core decode attention delivers **`2.29×–2.63×`** faster 98.6K `Q8_0` KV decode; head-512 FlashAttention runs **`1.74×`** faster; `SJ-KVaRN` Milestone 1 (3-tier 16-bit sink + pipelined 8-bit warm ring + 4-bit body) is default-ON (`138.7 → 143.2 tok/s` Inkling 100K, `98.3% → 99.0%` top-1).
- **Server, Vision, `AmpInteger+` & 12 Community PRs:**
  - **540×–600× faster** incremental streaming PEG chat/reasoning/tool-call parser (`1,173 → 1.96 ms` on 8K Qwen 3.5 replies), **`0 B` idle VRAM** on-demand vision projector (`--mmproj-on-demand`), pre-allocated first-prompt host buffer (`+9%–11%` first-prompt prefill), sliding-window + `SJ-KVaRN` global-only checkpoint restore fix, 2-card GPU-only quant context refit, and critical Windows/server fixes (`#237`, `#252`, `#264`, `#276`, `#282`, `#289`).
  - Full **`AmpInteger+`** 5-bit (`AIT5V`), 4-bit (`AIT4V`), High/Low row-split (`HiLo`), frequency-tiered head, and fixed Two-Sided Kronecker-Fisher calibration stack — plus **12 community PRs** (`#259, #261, #269, #272, #284, #285, #286, #288, #290, #291, #292, #293`) from `@nextime`, `@nooikko`, `@Dima-Kal`, `@slydetector`, `@mehzhure`, and `@eggpeat`.

### Public Evaluation & Calibration Datasets

- **Mode-Biased vs. Exact Tree Verification Evaluation:** [jakeatx/llamAmpere-mode-biased-vs-exact-tree-verify-eval](https://huggingface.co/datasets/jakeatx/llamAmpere-mode-biased-vs-exact-tree-verify-eval)
- **Muse Glimmer 1.5 30B 10 GB KLD & Calibration Skew Evaluation:** [jakeatx/Muse-Glimmer-1.5-30B-10GB-KLD-and-Calibration-Skew-Eval](https://huggingface.co/datasets/jakeatx/Muse-Glimmer-1.5-30B-10GB-KLD-and-Calibration-Skew-Eval)
- **Long-Context LSA / QSA Evaluation Dataset:** [jakeatx/long-context-lsa-qsa-evaluation](https://huggingface.co/datasets/jakeatx/long-context-lsa-qsa-evaluation)
- **Public Evaluation Cache Dataset:** [jakeatx/llamampere-evalcache](https://huggingface.co/datasets/jakeatx/llamampere-evalcache)
- **AmpInteger+ Public Calibration Maps:** [jakeatx/AmpInteger-Plus-Calibration](https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration)

Full release notes, contributors, and downloads: **[Releases](https://github.com/JakeATX/llamAmpere/releases)** · **[WHATS_NEW.md](WHATS_NEW.md)** · **[docs/CHANGELOG.md](docs/CHANGELOG.md)**.

## Encoding (AmpInteger+ Encoder, Sizing Wizard & Agent Setup Guide)

Quantize your own BF16/F16/Q8_0 models into Ampere-aligned **AmpInteger+ (AI+)** GGUFs with the native C++/CUDA encoder (`tools/amp-quant/`, Linux/CUDA with CPU fallback; encoder tools are not supported on Windows yet):

- **Start with the Sizing Wizard:** [`tools/amp-quant/amp_plan_wizard.py`](tools/amp-quant/amp_plan_wizard.py) inspects your GGUF header (or Hugging Face `config.json`) without using the GPU and computes the exact VRAM budget, target bit-rate, calibration method recommendation, and ready-to-run commands for 8 / 10 / 12 / 16 / 24+ GB cards (including multi-GPU encoding and small-card MoE streaming).
- **Agent Setup Guide & Skill:** Point a coding agent at [`tools/amp-quant/AGENT_SETUP_GUIDE.md`](tools/amp-quant/AGENT_SETUP_GUIDE.md) or install [`tools/amp-quant/skills/amp-quant-advisor/SKILL.md`](tools/amp-quant/skills/amp-quant-advisor/SKILL.md) to walk through sizing, calibration, encoding, and verification step by step.
- **How the Encoder Works:** See [`docs/amperinteger-encoder.md`](docs/amperinteger-encoder.md) and [`tools/amp-quant/README.md`](tools/amp-quant/README.md) for the full pipeline — reusable `.ampcal` calibration maps (auto-defaulting routed MoE models to the 4M-token calibration tier), global cross-layer bit allocation with High/Low row splits, two-sided curvature weighting (`--yaqa`), zero-byte KL-guarded polish (`llama-kl-polish`), first-class multi-GPU encoding (`--gpus` / `--auto-multi-gpu`), and atomic resumable checkpoints for High/Low shards and polish runs.
- **10-Language Calibration Packs:** Download 20 ready-to-use `1M` and `4M`-token calibration packs (with `SHA256SUMS.txt`, verified fail-closed via `--cal-preset <lang>-1m|4m`) covering Mandarin, Cantonese, Spanish, Russian, Japanese, Korean, French, German, Italian, and Arabic at [jakeatx/AmpInteger-Plus-Calibration (`corpora/multilingual`)](https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration/tree/main/corpora/multilingual).

```bash
# 1. Size the model for your GPU (CPU-only, no GPU memory used)
python3 tools/amp-quant/amp_plan_wizard.py --inspect-gguf model-bf16.gguf --vram 24g --ctx 256k

# 2. Or run interactively with guided questions
python3 tools/amp-quant/amp_plan_wizard.py --interactive

# 3. Calibrate once (optional --cal-preset <lang>-1m|4m for non-English), dry-run, and encode
llama-amp-cal -m model-bf16.gguf -f calib.txt -o model.ampcal
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 --dry-run
llama-amp-quantize -m model-bf16.gguf --cal model.ampcal --bpw 4.6 --yaqa --kl-polish --quality standard -o model-ai46.gguf
```

## License, Community & Credits

llamAmpere is MIT licensed (see [LICENSE](LICENSE)), based on mainline [llama.cpp](https://github.com/ggml-org/llama.cpp), includes TheTom's TurboQuant KV-cache work, `EXL3-KFC` support, native `.safetensors` directory loading & repack cache ported from [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) (MIT, complementing llamAmpere's existing `exllamav3` MIT `EXL3` kernels), and succeeds [llama-cpp-qwen-ampere](https://github.com/JakeATX/llama-cpp-qwen-ampere). See [CREDITS.md](CREDITS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

Our sparse-attention selector is adapted from Distilled Latent Sparse Attention (D-LSA, [arXiv:2610.42147v2](https://arxiv.org/abs/2610.42147v2)) using the authors' [Qwend2048 projection map](https://github.com/Prefrontal-AI/latent-sparse-attention/releases/tag/d-lsa-weights-v1); see [measured quality & limits](docs/KV-cache-quantization.md#lsa-attribution-and-measured-quality). Optional GeForce tensor-unlock and Linux P2P setup guides are listed above and in [docs/SETUP.md](docs/SETUP.md).
