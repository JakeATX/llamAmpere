# llamAmpere v0.9.0.3

Hotfix on top of **v0.9.0.2** fixing `--preset auto` GPU memory class detection on real 8 GB, 10 GB, 12 GB, and 16 GB NVIDIA GPUs.

### What's New in v0.9.0.3

- **Fixed `--preset auto` on Real 8 / 10 / 12 / 16 GB NVIDIA GPUs:**
  - NVIDIA's CUDA driver and context reserve typically trims `325–379 MiB` off the total VRAM reported by `cudaMemGetInfo()` (for example, `7,859 MiB` on an 8 GB RTX 3070, `9,877 MiB` on a 10 GB RTX 3080, and `11,909–11,963 MiB` on 12 GB RTX 3060 / 3080 Ti cards). Previously, `--preset auto` used a tight `256 MiB` floor margin, which rejected 8 GB cards as "below the 8 GB class" and downgraded 10 GB and 12 GB cards one tier lower.
  - Widened the `--preset auto` VRAM class floors to `768 MiB` below nominal capacity (`7,424 / 9,472 / 11,520 / 15,616 MiB` for 8 / 10 / 12 / 16 GB, keeping `23,552 MiB` for 24 GB) with zero overlap between adjacent classes, and added unit test coverage for real-card VRAM readings and class boundaries.

### Downloads

- **Linux (x86_64, CUDA 12.4, sm_86):** `llamampere-v0.9.0.3-linux-x86_64-cuda12-server.tar` (+ `.sha256`). Ubuntu 22.04+ (glibc 2.35+), NVIDIA driver R550+.
- **Windows (x86_64, CUDA 12.4, sm_86):** `llamampere-v0.9.0.3-windows-x86_64-cuda12-server.zip` (+ `.sha256`). NVIDIA driver R550+.
- **Docker:** `ghcr.io/jakeatx/llamampere:server-cuda12-v0.9.0.3` (`avx2` default and `-ivybridge` variant).

---

# llamAmpere v0.9.0.2

Performance, multi-user, and small-card upgrade on top of **v0.9.0.1**, closing the wide-verify throughput cliff on multi-user **Qwen4-35B-A3B**, sweeping dual-card throughput across **Qwen3.8 27B**, restoring **Inkling 2 Mini** 100K drafting speed, adding asymmetric `--slot-ctx` multi-card Replica support, and adding first-class **16 GB Qwen 4 (`--preset 16qwen4`)** and `--preset auto` support.

> **Plain-English Guide to Terms Used Below:**
> - **Drafter / MTP (Multi-Token Prediction) / DSpark / DFlash 2:** A lightweight helper (either built into the model or loaded beside it) that guesses the next several words at once so the main model checks them in one batch instead of one word at a time.
> - **Sliding-window drafter cap (`--spec-draft-window`):** Limits how many past tokens the drafter attends to per user so draft memory does not starve the main conversation cache (KV cache, which stores recent conversation math) when several users run together.
> - **SJ-KVaRN:** Our 4-bit conversation-cache compression that cuts prompt memory roughly 4× so long 100K–1M chats fit on RTX 3090 cards.
> - **CUDA graph reuse:** Captures a repeating sequence of GPU operations once and replays it without CPU launch pauses between steps.
> - **KLD (KL divergence) / Top-1:** Measures how closely a compressed model's next-word choices match the full-precision model (lower KLD is closer; Top-1 is how often the top choice matches).
> - **Greedy:** Deterministic decoding that always picks the single highest-scoring next token.
> - **Replica mode (`--replicas` / `--slot-ctx`):** Runs one full copy of a model per 24 GB GPU on a 2-GPU PC and routes requests to the tightest-fitting slot.

### What's New in v0.9.0.2

- **Qwen4-35B-A3B 2-Card, 4-User & Multi-User Speed Breakthrough:**
  - Closed the 9-to-32-token speculative verify slowdown cliff across layer residual mixing, 8-bit dense/shared-expert layers, MoE (Mixture-of-Experts, where each token routes to only a small slice of the model's sub-networks) routed dispatch, and 2-user speculative depth, alongside lossless whole-graph execution updates, faster 4-pass 4-bit `SJ-KVaRN` conversation-cache packing, vectorized ring unpacking, and tuned multi-user drafter sliding-window defaults (4+ concurrent users raised from `128K` to **`192K`** total budget = **`49,152`** tokens per slot for 4 users: **`401.2` vs `371.2 tok/s`**, **`+8.1%`** across 3/3 seeds at 100K depth with zero out-of-memory spills).
  - **2-card, 4-user at 100K context (2× RTX 3090, 300 W, 5,120-token natural replies at temperature 1.0):** **`706.6 tok/s` mean (`707.4` median; 3 seeds: `712.0 / 700.5 / 707.4 tok/s`, `~728.5` normalized to 350 W)** across one display-attached GPU (`362.7 tok/s`) and one headless GPU (`432.9 tok/s` per card mean — equivalent to `~893 tok/s` across two headless 350 W cards).
  - **1-card, 2-user at 100K context (RTX 3090, 300 W):** **`416.8 tok/s` clean default** (up to **`432.5 tok/s`, `+9.8%`** with opt-in FP16 wide-batch mode; 3-seed paired gate positive across 1-card, 2-user 100K), eliminating mid-width (`10–16` candidate token) verify stalls (`-6.3 to -12.1 ms/round`).
  - **1-card, 1-user & 4-user at 100K context (RTX 3090, 300 W):** **`358.5 tok/s` 3-seed median** (1-card, 1-user, `+7.7%` vs v0.9) and **`401.2 tok/s` 3-seed mean** (1-card, 4-user, **`+23.8%`** vs v0.9 `324.0`).
- **`+58.8%` Faster 2-Card Tensor-Split on Larger 6-Bit Qwen 4 Models:**
  - Keeps sparse-indexer history device-mapped across both GPUs under `--split-mode tensor` and skips idle per-card data-parallel work when batches target a single GPU, cutting cross-card graph splits from `22` down to `2`.
  - On 30.45 GB 6-bit XL Qwen4-35B-A3B serving 4 users at 100K depth (2× RTX 3090, 300 W, 3 seeds): **`304.7 tok/s` mean** (`299.8 / 302.4 / 312.0 tok/s`, **`+58.8%`** over the `191.9 tok/s` baseline at identical outputs).
- **Qwen3.8 27B Multi-User & 2-Card Speedups (Zero Quality Loss):**
  - Peer-aware equal-depth multi-user drafting eliminates split verification passes when one user triggers prompt copy-matching while peers use built-in MTP; paired with default-ON mid-batch kernels, a smaller 24K-token multi-user candidate vocabulary list, vectorized exact-ring attention unpacking, and a scoped `--preset 24dense` multi-user drafter memory budget (**`96K` = `49,152`/slot at 2 users**, **`+3.0%`** 3-seed mean at 100K depth `186.6 vs 181.2 tok/s` on 300 W RTX 3090, and **`64K/slots`** at 3–4 users).
  - **Single-card multi-user (RTX 3090 Ti, 350 W, ~100K / 50K depth, 3 clean seeds):** **`191.0 tok/s`** at 2 users × 100K (**`+13.4%`** vs v0.9 `168.4`; `187.2` RTX 3090 equiv — plus `+3.0%` from the `96K` 2-user draft window default) and **`257.8 tok/s`** at 4 users × 50K (**`+9.7%`** vs v0.9 `235.0`; `252.6` RTX 3090 equiv).
  - **2-card verified across all four combinations (2× RTX 3090, 300 W):** **`166.6 tok/s`** (1 user × 3,000-token tensor split, which divides each layer across both cards), **`188.0 tok/s`** (1 user × 100K tensor split), **`403.2 tok/s`** (4 users × 3,000-token Replica), and **`303.9 tok/s`** clean 3-seed mean (`313.3` all 4 seeds, 4 users × 100K Replica) — plus an opt-in exact two-stage 6-bit output head (output-layer filter trimming `318 MiB` of VRAM) and opt-in balanced dense and Gated DeltaNet (linear-attention state layer) kernels.
- **Inkling 2 Mini `182+` 100K Fix (`--preset 24ink`):**
  - Restored full 256K DSpark drafter context on single-user 24 GB runs (eliminating unnecessary 131K draft clipping) and switched fallback hybrid 4-gram guessing to opt-in for DSpark so multi-token verify stalls disappear (`185–198 ms` outlier rounds eliminated).
  - Verified on RTX 3090 Ti at 350 W across 100K coding, RAG, and agentic chats (5,120-token natural replies, 4-bit `SJ-KVaRN` KV cache): **`184.78 / 186.91 / 175.19 tok/s` (`182.3 tok/s` mean as measured; shown 2% lower as `178.6 tok/s` on RTX 3090 at 350 W)**, with **`2,686 tok/s`** cold prompt reading (`prefill`, `2,632` RTX 3090 equiv).
- **Asymmetric Multi-Card Replica (`--slot-ctx`) & Smart Routing:**
  - Auto-replica mode now supports explicit asymmetric per-slot context sizes (`--slot-ctx 1000000,300000,300000,300000`), automatically partitions uneven slots across GPUs by memory footprint (`[1, 3]` split instead of naive `[2, 2]`), keeps slot metadata synced across cap growth, and routes incoming requests to the tightest-fitting idle slot (preventing short requests from blocking a 1M-context slot).
- **16 GB Qwen 4 Preset (`--preset 16qwen4`), `--preset auto`, and Small-Card Updates:**
  - Added `--preset 16qwen4` (and `16qwen4-headless`), automatically picked by `--preset auto` on 16 GB GPUs, granting the full 250K built-in drafter context window with automatic fit fallback across `262,144` context (`256/256` token-identical greedy output, zero out-of-memory errors across 1-user and 2-user × 100K fit verification).
  - Enabled **Adaptive Latent Sparse Attention (LSA) CUDA graph reuse** and staged fractional prompt math across `--preset 8dense`, `10dense`, `12dense`, and `16dense` (`180K–262K` context fit, **256/256 token-identical greedy output**, **100% GPU prefill**, **zero out-of-memory errors**). *(Small-card speed gates on physical 8 / 10 / 12 / 16 GB cards remain separate from 24 GB fit checks.)*

### Bug & Audit Hardening

- Hardened wide batch guards (`9–32` tokens) across planar 8-bit gated linear and residual-mixing fallback paths, synchronized CUDA pinned host buffer frees against sibling-replica graph capture (preventing capture collisions), auto-enabled unified KV whenever `--slot-ctx` or `--kv-unified-per-slot` is set (and sized `-c 0` single-GPU pools cleanly), refreshed shared slot caps immediately upon slot release, excluded exhausted shared slots from tightest-fit stealing, preserved `--preset 16qwen4 --fit off` drafter caps, guarded opt-in pipelined attention when sparse live records are active, and preserved fit environment state across replica planning.
- Verified passing CPU & CUDA validation suites: multi-card Replica slot partitioning & tightest-fit routing, CLI/preset parser & `--fit off` draft-cap checks, small-card memory fit tests, speculative n-gram copy matching, adaptive sparse-attention CUDA graph reuse, exact two-stage 6-bit output-head filtering, balanced 2/3/4-bit dense decode (`108` cases), whole-graph CUDA capture across dual GPUs, and backend kernel ops (`8-bit planar matrix-multiply` CUDA-graph & accuracy check, `342/342` residual-mixing and 4-bit `SJ-KVaRN` packing tests across `3/3` backends, `72/72` `SJ-KVaRN` log-sum-exp routes, and `26/26` vectorized exact-ring FlashAttention decode tests).

### Downloads

- **Linux (x86_64, CUDA 12.4, sm_86):** `llamampere-v0.9.0.2-linux-x86_64-cuda12-server.tar` (+ `.sha256`). Ubuntu 22.04+ (glibc 2.35+), NVIDIA driver R550+.
- **Windows (x86_64, CUDA 12.4, sm_86):** `llamampere-v0.9.0.2-windows-x86_64-cuda12-server.zip` (+ `.sha256`). NVIDIA driver R550+.
- **Docker:** `ghcr.io/jakeatx/llamampere:server-cuda12-v0.9.0.2` (`avx2` default and `-ivybridge` variant).

### Thanks

Thank you to our community contributors whose PRs and bug reports keep improving llamAmpere (and whose `v0.9` authorship is carried in the repository merge commit): `@hardwarebob` (#183, #184, #186), `@voiceagentscc` (#190, #191), `@ApatheticMioz` (#193), `@nextime` (#195), `@slydetector` (#175), `@Hash512` (#176, #177, #51, #157, #158), `@michalwlasiuk-eng` (#125), `@lstolcman` (#127), `@DesignsByRay` (#150), and bug reporters `@LancelotChanrsw` (#143), `@Aqas` (#168), `@renan-auer` (#180), `@rosset` (#171), `@voiceagentscc` (#187, #188).
