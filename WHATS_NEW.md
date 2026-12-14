# llamAmpere v0.9 (Current Release: v0.9.0.4)

Unified **RTX 30-series (Ampere, `sm_86`)** milestone rolling up every feature, kernel speedup, quantization upgrade, multi-card improvement, and small-card fix from `v0.9` through `v0.9.0.3` into one release. Ships for Linux, Windows, and Docker; vision (image input with `--mmproj`) works across Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 27B, and Gemma 4 31B.

> **Plain-English Guide to Terms Used Below:**
> - **Drafter / MTP (Multi-Token Prediction) / DSpark / DFlash 2:** A lightweight helper (either built into the model or loaded beside it) that guesses the next several tokens at once so the main model verifies them in one parallel pass.
> - **SJ-KVaRN (4-bit KV cache):** Our 4-bit conversation-memory compression that cuts prompt memory roughly 4× so 100K–1M chats fit on consumer GPUs.
> - **Dynamic Tiered KV Cache:** Automatically starts conversation memory in fast GPU VRAM and expands seamlessly into host-backed virtual memory as chats grow, preventing out-of-memory crashes.
> - **Sliding-window drafter cap:** Limits how many past tokens the drafter attends to per user so draft memory does not crowd out the main conversation cache during multi-user serving.
> - **Latent Sparse Attention (LSA):** Picks only the most relevant past conversation blocks at deep context so long chats stay fast on smaller cards.
> - **CUDA graph:** Captures a repeating sequence of GPU operations once and replays it with minimal CPU overhead.
> - **KLD / Top-1 / EAR:** Measures how closely a compressed model matches the full-precision model — lower KLD (KL divergence) is closer, Top-1 is how often the top predicted token matches, and EAR (Expected Agreement Rate) measures full-distribution probability overlap.
> - **Replica vs. Tensor Split:** Replica mode runs one full copy of a model per GPU for peak multi-user throughput; tensor split divides each layer across both GPUs for faster single-user generation or larger models.

---

### Core Engine & Memory Architecture

- **Dynamic Tiered KV Cache (default ON on Linux; off by default on Windows in `v0.9.0.4`):** Automatically starts conversation memory in fast GPU VRAM on Linux and expands into host-backed virtual memory as context grows — verified across **all 5 RTX 30-series VRAM tiers (8 / 10 / 12 / 16 / 24 GB)** and **6 model families** (including 1-card and 2-card Flash-Next 125B MoE at `71.7 tok/s` at 100K) with **0 out-of-memory errors**, `<= 0.000001` KLD difference, and **100.0% Top-1 agreement**. Also includes headroom planning so optional prompt micro-batch promotion never forces unnecessary host-RAM KV spill on tight 24 GB models (recovering `+61.7%` decode speed and `-1,984 MiB` peak VRAM at 262K on Inkling 2 Mini). In `v0.9.0.4`, Dynamic Tiered KV defaults OFF on Windows builds — alongside a fallback headroom reserve floor for automatic MoE expert-cache sizing on Windows GPUs below 24 GB — eliminating a Windows-only 4-bit `SJ-KVaRN` attention graph-split and accuracy regression affecting both `--cpu-moe` small-card setups (`8qwen4` / `10qwen4`) and full-VRAM multi-user runs (`-np 3 -kvu`), while preventing startup out-of-memory errors under desktop WDDM allocations.
- **Dynamic Vision VRAM Borrowing (default ON):** Automatically releases **`1.27 GB`** of idle image-encoder workspace between vision turns across Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 27B, and Gemma 4 31B, plus `--mmproj-rotate` so short follow-ups avoid reloading the projector.
- **Adaptive Latent Sparse Attention (LSA) & CUDA Graph Reuse (default ON):** Reuses captured CUDA graphs across sparse-attention decode steps (**`+25.3%`** faster bit-identical decode), dynamically adapts deep-context selection budgets (**`50%–64%`** lower long-context KLD), splits LSA heads cleanly across two GPUs under tensor split, and enables LSA CUDA graph reuse across small-card `8dense`–`16dense` presets (`180K–262K` context fit, `256/256` exact greedy match, 100% GPU prefill).
- **Whole-Window CUDA Graphs & Faster 4-Bit `SJ-KVaRN` Sealer:** Lossless whole-window CUDA graph execution updates, faster 4-pass 4-bit conversation-cache sealing/packing, vectorized exact-ring attention unpacking, and opt-in virtual-memory (VMM) zero-MiB idle multi-slot pools (saving up to `5.73 GB` VRAM when slots are idle).

### Qwen4-35B-A3B Speed Breakthroughs (1-Card, 2-Card & 6-Bit XL)

All headline speeds measured at ~100K prompt depth on RTX 3090 (chat template, temperature 1.0, 5,120-token natural replies, 4-bit `SJ-KVaRN` KV cache):

- **1-Card 100K (`370.0 tok/s` 1-user · `413.6 tok/s` 4-user):** Closed the 9-to-32-token speculative verify slowdown cliff across residual mixing, 8-bit dense/shared-expert layers, and Mixture-of-Experts routed dispatch, and raised the 4+ user drafter sliding-window default to `192K` (`49,152` tokens/slot). Reaches **`370.0 tok/s`** single-user (`6,864 tok/s` prefill, up to `500,224` context — **`1.27×`** vs. HyperQwen `292.1` and **`4.06×`** vs. stock `llama.cpp` `91.2`) and **`413.6 tok/s`** across 4 concurrent 100K users (`428,672` context — **`2.09×`** vs. HyperQwen `197.9`, while stock `llama.cpp` runs out of memory).
- **2-Card, 4-User Replica (`893.0 tok/s` headless · `728.5 tok/s` mixed desktop):** Serves 4 concurrent 100K users across `2× RTX 3090` at **`893.0 tok/s`** headless (`446.5 tok/s` per card; **`728.5 tok/s`** on mixed display + headless desktop) — beating HyperQwen TP2 (`774.5 tok/s`, **`1.15×`**) and stock 2-Replica (`275.5 tok/s`, **`3.24×`**). Single-user runs on 2-card machines automatically stay on one GPU (`370.0 tok/s` vs. `348.5` HyperQwen TP2 and `139.2` stock layer split), leaving the second card free.
- **`+58.8%` Faster 2-Card Tensor Parallelism on 6-Bit XL:** Keeps sparse-indexer history device-mapped across both GPUs under `--split-mode tensor` and skips idle single-GPU data-parallel work, cutting cross-card graph splits from `22` down to `2`. Lifts 30.45 GB 6-bit XL Qwen4-35B-A3B serving 4 users at 100K depth to **`314.1 tok/s`** (**`+58.8%`** over the `197.8 tok/s` baseline at identical outputs).
- **Swift v2 Compact 24 GB Quant Quality:** Our `20.44 GB` 4.6 bpw quant achieves **`0.017` KLD / `95.6%` Top-1** (**`-18.9%`** lower KLD than Unsloth `UD-IQ4_XS` `0.021 / 95.0%`, winning 9/9 coding, agentic, and RAG trajectories).

### Qwen3.8 27B Dual-Card Sweep & New `19.99 GB` 5-Bit `v2` Quant

- **4.2 bpw (14.4 GB) Single- & Dual-Card Speeds (`262,144` context):**
  - **1-Card (`1× RTX 3090`, 100K):** **`135.3 tok/s`** (1 user) and **`187.2 tok/s`** (2 users, **`+13.4%`**) with a tuned `96K` 2-user drafter memory budget (`49,152` tokens/slot) and **`0.0078` KLD / `97.7%` Top-1** (`2.18×` lower KLD than QEngine INT4 in `5.0 GB` less space).
  - **2-Card (`2× RTX 3090`, 100K):** Auto `--split-mode tensor` with head-split 4-bit KV, peer-aware equal-depth multi-user drafting, default-ON mid-batch verify kernels, and a tighter 24K multi-user candidate shortlist delivers **`193.8 tok/s`** (1 user — **`1.22×`** vs. QEngine 2.1.0 `158.8`, **`1.31×`** vs. HyperQwen `147.6`, **`1.77×`** vs. vLLM `109.6`, **`2.71×`** vs. stock `71.4`) and **`313.3 tok/s`** (4-user Replica — **`1.17×`** vs. QEngine 2.1.0 `267.4`, **`1.26×`** vs. HyperQwen `248.8`, **`1.47×`** vs. vLLM `212.8`, **`2.51×`** vs. stock `124.7`), plus an opt-in exact two-stage 6-bit output head trimming `318 MiB` VRAM.
- **New `19.99 GB` 5-Bit `v2` (5.79 bpw) Near-Lossless Quant:** Strictly under `20.00 GB` (`~990 MB` smaller than Unsloth `UD-Q5_K_XL` at `20.98 GB`), scoring **`0.0015` KLD** (**`-17.0%`** lower KLD than `UD-Q5_K_XL` `0.0018` and **`-27.9%`** lower than our prior 20 GB quant), **`99.1%` Top-1**, and **`99.15%` EAR@100** (passing `>= 99.0%` across all three coding, agentic, and RAG domains). Serves 100K context on `2× RTX 3090` at **`142.8 tok/s`** (1 user — **`1.14×`** vs. stock `125.0`, **`1.59×`** vs. vLLM FP8 `89.6`) and **`246.3 tok/s`** (4 users — **`2.06×`** vs. stock `119.5`, **`6.32×`** vs. vLLM FP8 `39.0`), and holds up to `250K` context via Dynamic Tiered KV (`80.2 / 75.9 / 65.1 tok/s` at 100K / 200K / 250K, saving `5.89 GiB` combined VRAM at 100K).

### Inkling 2 Mini, Nanbeige 4.3 3B & Gemma 4 31B

- **Inkling 2 Mini (`--preset 24ink`, 5.4 bpw + DSpark):** Restored full 256K DSpark drafter context on single-user 24 GB runs and switched fallback hybrid 4-gram guessing to opt-in so multi-token verify stalls disappear — reaching **`178.6 tok/s`** decode and **`2,632 tok/s`** cold prefill at 100K depth up to **`385,024` context** (`0.0032` KLD / `98.0%` Top-1; **`5.36×`** faster decode and **`10.6×`** faster prefill than stock `llama.cpp` `33.3` / `249 tok/s`).
- **Nanbeige 4.3 3B (`Q4_K_M`, 100K):** Combines automatic DFlash 2 drafting, 128-wide split-half `SJ-KVaRN` attention, and an 8-bit recent-window default (`0.0066` 32K KLD vs. 16-bit KV) to reach **`79.3 tok/s`** — **`5.31×`** faster than stock 8-bit KV (`15.0 tok/s`) at matched `13.8 GiB` VRAM, and **`2.35×`** faster while saving `8.8 GiB` VRAM vs. stock 16-bit KV (`33.7 tok/s`).
- **Gemma 4 31B:** Faster 512-wide `q8_0` attention (`+16.4%` decode on 2 cards at 50K), automatic 4-bit `SJ-KVaRN` KV cache, and clean single-card startup (`8.6 → 100.9 tok/s` on short prompts).

### Asymmetric Multi-Card Replica, `--preset 16qwen4` & Real-Card `--preset auto`

- **Asymmetric Multi-Card Replica (`--slot-ctx`) & Tightest-Fit Routing:** Auto-replica mode now accepts uneven per-slot context budgets (e.g., `--slot-ctx 1048576,307200,307200,307200`), automatically partitions slots across GPUs by memory footprint (`1+3` balanced split instead of naive `2+2`), keeps slot metadata synced across cap growth, and routes incoming requests to the tightest-fitting idle slot so short requests never block a 1M-context slot.
- **First-Class 16 GB Qwen 4 (`--preset 16qwen4` / `16qwen4-headless`):** Auto-selected by `--preset auto` on 16 GB GPUs with the full 250K built-in drafter context window across `262,144` context (`256/256` exact greedy match, 0 out-of-memory errors).
- **Fixed `--preset auto` on Real 8 / 10 / 12 / 16 GB NVIDIA GPUs (`v0.9.0.3`):** NVIDIA's CUDA driver and context reserve trims `325–379 MiB` off reported VRAM (`7,859 MiB` on an 8 GB RTX 3070, `9,877 MiB` on a 10 GB RTX 3080, `11,909–11,963 MiB` on 12 GB RTX 3060 / 3080 Ti). Widened `--preset auto` class floors to **`768 MiB` below nominal board capacity** (`7,424 / 9,472 / 11,520 / 15,616 MiB` for 8 / 10 / 12 / 16 GB; `23,552 MiB` for 24 GB) with zero overlap between adjacent classes and full unit test coverage.

### Real Physical RTX 30-Series Small-Card Speeds (~100K Context)

Measured directly on physical consumer RTX 30-series GPUs across 3 unique seeds (coding, agentic, RAG; 5,120-token natural replies; 4-bit `SJ-KVaRN` KV; Dynamic Tiered KV ON; **0 out-of-memory errors** and **100% GPU prefill** on every run):

| Real Physical GPU | Model & Preset | Configured Context | Decode 100K (tok/s) | Prefill 100K (tok/s) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| **8 GB RTX 3070** | Qwen4-35B-A3B 2.9 bpw (`8qwen4`) | 212,992 | **106.7** | 2,528 | 6,803 MiB |
| **10 GB RTX 3080** | Qwen4-35B-A3B 3.1 bpw (`10qwen4`) | 262,144 | **166.1** | 4,755 | 8,869 MiB |
| **10 GB RTX 3080** | Inkling 2 Mini 3.7 bpw (`10ink`) | 262,144 | **66.9** | 1,070 | 8,873 MiB |
| **10 GB RTX 3080** | Qwen3.8 27B (`10dense`) | 180,224 | **46.4** | 901 | 9,305 MiB |
| **12 GB RTX 3060** | Qwen4-35B-A3B 3.5 bpw (`12qwen4`) | 262,144 | **101.0** | 2,262 | 10,851 MiB |
| **12 GB RTX 3080 Ti** | Qwen4-35B-A3B 3.5 bpw (`12qwen4`) | 262,144 | **191.8** | 2,401 | 10,900 MiB |

### Upstream Catch-Up, Hardening & Upgrade Notes

- **Mainline `llama.cpp` Catch-Up & Community Fixes:** Synced cleanly with mainline `llama.cpp` architecture, chat-template, server, and tool improvements while preserving all Ampere kernels and presets. Includes long agent chat checkpointing (#143), `--mmproj-rotate` (#172), Docker `-ivybridge` image (#175), cross-slot live prefix reuse (#183), shared immutable host prompt checkpoints (#184), lean eval-cache snapshots (#186), 2-GPU `-sm layer` and `>=1M` multi-slot rotated-QSA fixes (#190, #191), parallel non-Linux prompt-lookup embedding (PLE) cold-gather (#193), and multi-process quantization workers (#195).
- **Hardening & Test Coverage:** Hardened `9–32`-token wide-batch fallback guards, synchronized pinned host buffer frees against sibling-replica CUDA graph capture, auto-enabled unified KV for `--slot-ctx` / `--kv-unified-per-slot`, refreshed shared slot caps on release while excluding exhausted slots from tightest-fit stealing, preserved `--preset 16qwen4 --fit off` drafter caps, and verified CPU + CUDA test suites across replica routing, CLI/preset detection, small-card memory fit, LSA graph reuse, balanced 2/3/4-bit dense decode, whole-graph dual-GPU capture, and `SJ-KVaRN` kernels.
- **Upgrade Notes:** Plain block-quantized KV caches (`q8_0`, `q4_0`, etc.) now rotate keys before storage to match upstream `llama.cpp` — saved slot files from `v0.8.2.3` or older on plain KV caches are cleanly refused and re-read while `f16` and `SJ-KVaRN` slot files restore normally; disk prompt cache entries may rebuild once. Looped models (`AI4-Looped`) are not yet supported under `--split-mode tensor` (use default single-GPU placement or `--split-mode layer`).

### Downloads

- **Linux (x86_64, CUDA 12.4, sm_86):** `llamampere-v0.9.0.4-linux-x86_64-cuda12-server.tar` (+ `.sha256`). Ubuntu 22.04+ (glibc 2.35+), NVIDIA driver R550+.
- **Windows (x86_64, CUDA 12.4, sm_86):** `llamampere-v0.9.0.4-windows-x86_64-cuda12-server.zip` (+ `.sha256`). NVIDIA driver R550+.
- **Docker:** `ghcr.io/jakeatx/llamampere:server-cuda12-v0.9.0.4` (`avx2` default and `-ivybridge` variant).

### Thanks

Thank you to our community contributors whose PRs and bug reports keep improving llamAmpere (and whose `v0.9` authorship is carried in the repository merge commit): `@hardwarebob` (#183, #184, #186), `@voiceagentscc` (#190, #191), `@ApatheticMioz` (#193), `@nextime` (#195), `@slydetector` (#175), `@Hash512` (#176, #177, #51, #157, #158), `@michalwlasiuk-eng` (#125), `@lstolcman` (#127), `@DesignsByRay` (#150), and bug reporters `@thm-s` (#228), `@Krasen007` (#228), `u/Bitter_Juggernaut655`, `Chromix_`, `@LancelotChanrsw` (#143), `@Aqas` (#168), `@renan-auer` (#180), `@rosset` (#171), `@voiceagentscc` (#187, #188).
