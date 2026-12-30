# llamAmpere v0.9.6.2

Bug fix for **Muse Glimmer 1.5 30B on two cards** with `-sm tensor`. Without `-sm tensor` nothing changes for you.

- **Glimmer 5.0 bpw with `-sm tensor`:** replies failed with "the model produced non-finite logits", or came out as garbage at temperature 0. One tensor type was cut in the wrong place when the file was split over two cards. Present since `v0.9.5`.
- **Glimmer INT4-Q4_K with `-sm tensor`:** the server stopped while loading the model. Present since `v0.9.6`.
- **Files in formats that can't be split by tensor** now stop with a clear message before loading and point to `-sm layer`.
- **Wrong hint in three messages:** `v0.9.6.1` suggested `--no-mmap`, which the server doesn't accept. The messages now name the right option, `--load-mode none`.

---

# llamAmpere v0.9.6.1

Unified **AmpInteger+** `2.5 / 3.0 / 3.5`-bit `IH4_ALT` codecs (`91.5%` / `91.5%` / `90.9%` of math ceiling, `-29 W` to `-49 W` power headroom), faster on-the-fly integer tensor-core prefill by default (`+4.4%` to `+16.0%` at `N=512`), `35%` long-context (`4,608`-tok) KL-polish default with a loud short-corpus calibration warning, 5 accuracy/server bugfixes (including a server shutdown crash fix), and `--no-mmap` warning cleanup across Linux and Windows.

---

### Bottom Line: What's New in v0.9.6 & v0.9.6.1

- **Unified `2.5 / 3.0 / 3.5`-bit `IH4_ALT` Codecs:** Upgrades `AIT3V2` / `AIT35V2` and adds `AIT25V2` on unified `IH4_ALT` layouts with fast shared-memory activation verify kernels (`91.5%` / `91.5%` / `90.9%` efficiency, `-29 W` to `-49 W` power headroom on RTX 3090).
- **On-the-Fly Integer Tensor-Core Prefill Default:** Auto mode now uses the 2-kernel on-the-fly path for `N <= 256` and for wide `N <= 512` matrices with `K >= 16384` (`+4.4%` to `+16.0%` faster `N=512` prompt reading without the 48 MiB DRAM decode strip).
- **35% Long-Context Coding Polish Default & Calibration Guard:** Defaults post-encode KL polishing to `35%` long-context windows (`4,608`-tok cap; pass `--polish-deep-frac 0` / `--deep-frac 0` to opt out), and prints an explicit `stderr` warning when a custom calibration file lacks real long documents meeting the deep-context threshold.
- **5 Accuracy & Server Bugfixes:**
  - F32 accumulation enabled by default for int8 prompt attention.
  - Disk prompt-cache keys now include the layer range of any active control vector.
  - Requests without their own LoRA scales no longer reuse cached cells from other requests.
  - Single-user speculative tree-or-chain selection counts tokens won on a branch accurately.
  - Server shutdown now finishes any in-flight background checkpoint copy and clears its pending state before freeing its buffer, preventing a crash when exiting after a client disconnects mid-prompt.
- **Bugfix & Tooling Polish:** Updates stale `--load-mode none` warning text to `--no-mmap` (`llama-model-loader.cpp`, `llama-model.cpp`, `llama-moe-onegraph.cpp`) and fixes synthetic FP32 scale initialization for `AIT25V2` in `bench_aitvl`.
- **Prebuilt Linux Encoder Package:** Adds `llamampere-v0.9.6.1-linux-x86_64-cuda12-encoder.tar` bundling `llama-amp-cal`, `llama-amp-quantize`, `llama-kl-polish`, the Sizing Wizard, and the Agent Setup Guide so Linux users no longer need to compile the encoder from source.

### AmpInteger+ vs. Other Quantization Formats (RTX 3090, 300 W, 6656×19968)

| Metric | AmpInteger+ Advantage | Format Breakdown |
|---|---|---|
| **Spec Decode (`4+8` tok)** | **`+17.6%`** vs. Trellis Avg | **`+15.9%`** vs. ExLlamaV3 · **`+28.9%`** vs. EXLR8 16-bit · **`+8.1%`** vs. FITQ 2.0 · **`+54.7%`** vs. llama.cpp IQ · **`+40.7%`** vs. llama.cpp K `2–5b` |
| **`8+16` tok (`2–4` parallel specDecode)** | **`+21.6%`** vs. Trellis Avg | **`+10.5%`** vs. ExLlamaV3 · **`+52.6%`** vs. EXLR8 16-bit · **`+1.8%`** vs. FITQ 2.0 |
| **Prompt Read (`512` tok)** | **`1.47×`** vs. Trellis Avg | **`1.99×`** vs. ExLlamaV3 · **`1.17×`** vs. FITQ 2.0 · **`1.39×`** vs. llama.cpp IQ · **`1.58×`** vs. llama.cpp K `2–5b` |
| **Compression Quality (`1.75–5b`)** | Up to **`93.1%`** of math ceiling (`89.6%` full-packed / `90.9%` payload avg) | Cuts remaining gap to `100%` by **`+16%`** vs. Trellis Avg (**`+13%`** vs. ExLlamaV3/EXLR8 · **`+22%`** vs. FITQ 2.0 · **`+84%`** vs. llama.cpp IQ/K `2–5b`) |

Paper: [AmpInteger+ Interactive Paper](https://huggingface.co/spaces/jakeatx/ampinteger-plus-paper) · Public Calibration Maps: [AmpInteger-Plus-Calibration](https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration).

---

### Previous Release History

For `v0.9.5`, `v0.9.4.1`, `v0.9.4`, and earlier releases, see [docs/CHANGELOG.md](docs/CHANGELOG.md).

---

# llamAmpere v0.9.2.1

Major **Mistral 5 Nano (NemoChonk)** Ampere (`sm_86`) prefill, single-card decode, and 2-card P2P performance release — bringing **3,003 tok/s** 96K cold prefill on 1× RTX 3090, **109.2 tok/s** default single-card decode (**117.4 tok/s** fast opt-in), and **129.7 tok/s** (1-user) / **251.6 tok/s** (4-user) on 2× RTX 3090 P2P — building directly on `v0.9.2` across Linux, Windows, and Docker.

> **Plain-English Guide to Terms Used Below:**
> - **MoE (Mixture-of-Experts):** A model architecture that activates only a small subset of specialized sub-networks per word instead of running every weight on every token.
> - **Cache-Prior Bias (`--moe-cache-prior`):** A small decode-only preference given to experts already warm in GPU VRAM so fewer experts need to cross PCIe per token. Prompt processing always stays 100% unbiased.
> - **Drafter / MTP (Multi-Token Prediction) / DFlash 2 / DSpark:** A lightweight helper head or companion model that guesses several upcoming tokens at once so the main model verifies them in a single parallel pass.
> - **SJ-KVaRN (4-bit KV cache):** Our 4-bit conversation-memory compression that shrinks prompt memory roughly 4× so 100K–1M contexts fit cleanly in consumer VRAM.
> - **Dynamic Tiered KV Cache:** Starts conversation memory in fast GPU VRAM and expands seamlessly into host-backed virtual memory only when context exceeds GPU headroom.
> - **Sparse MQA (Multi-Query Attention):** Attends selectively to the top-ranked past context blocks chosen by the model's sparse indexer rather than scanning every historical token.
> - **CUDA graph:** Captures a repeating sequence of GPU work once and replays it with minimal CPU overhead.
> - **KLD / Top-1 / EAR:** Measures how closely a compressed model matches the full-precision model — lower KLD (KL divergence) is closer, Top-1 measures exact top-token agreement, and EAR (Expected Agreement Rate) measures full probability distribution overlap.

---

### Bottom Line: What's New in v0.9.2.1

- **Ampere Prefill Breakthrough (3,003 tok/s at 96K on RTX 3090):**
  - **Ampere K=128 MXFP4-to-INT8 Prefill GEMM (Default-ON):** Folds MXFP4 exponent shifts directly into INT8 Tensor Core math for fast prompt processing (`3,003 tok/s` 96K cold prefill and `3,170 tok/s` pure prefill on Mistral 5 Nano 41.3 GiB with 4-bit SJ-KVaRN KV).
  - **Sparse-MQA & Linear-Attention Prefill Kernels:** Adds Ampere FP16 Tensor-Core sparse-MQA prefill, adaptive sparse-indexer tiling, TF32 chunk-parallel WY linear-attention prefill, fused 3-stream hyper-connections across prefill widths, and fused softcap+ReLU² activation (`+23.2%` 96K cold prefill on top of the `v0.9.2` stack).
- **Single-Card Decode, Default 4% Cache-Prior & Single-User CPU-Split:**
  - **Balanced Default Cache-Prior (`--moe-cache-prior 0.04`):** Mistral 5 Nano now defaults to a **4% flat** decode-only VRAM cache-prior bias (**109.2 tok/s** at 96K, 2-seed interim pending 6-seed confirmation), cutting expert cache misses nearly in half while keeping prompt processing 100% unbiased. Pass `--moe-cache-prior 0.10` for the fast opt-in tier (**117.4 tok/s**, 6-seed), `--moe-cache-prior 0` for exact unbiased decoding, or `--moe-cache-prior-protect-top N` to keep top-N unbiased router picks protected.
  - **Native Single-Graph Host CPU-Split (`-np 1` Only):** Computes selected missed Nano experts on host AVX2+FMA threads in parallel with GPU attention and PCIe transfers without splitting CUDA graphs; automatically scoped strictly to single-user (`-np 1`) single-card runs.
  - **Speculative Decoding & Multi-Stream Sparse MQA:** Calibrated Nano draft shortlists, multi-stream sparse-MQA decode (`n_stream >= 2`), unblocked exact-probability GPU draft-ahead under 4-bit SJ-KVaRN KV, and in-place hybrid n-gram relay caps eliminating wide-round miss stalls.
- **2× RTX 3090 Hybrid P2P Scaling (129.7 tok/s 1-User / 251.6 tok/s 4-User at 100K):**
  - Adds hybrid tensor-split MoE and linear-attention execution with alternating-card sparse attention, 1-card local MTP drafting, whole-graph hyper-connection fixes, and 100K/4-user OOM prevention (default zero-scratch radix top-k selection, lean prompt planning, and CUDA graph OOM eviction) — reaching **129.7 tok/s** (1-user) and **251.6 tok/s** (4-user with `--spec-type none`) at 100K context on 2× RTX 3090 with 0% cache-prior bias.
- **Mistral 5 Nano Runtime `--decensor`, On-Demand KV-to-MoE Lending & 512K+ Stability:**
  - Adds runtime `--decensor` support for Mistral 5 Nano (stream-first hyper-connection projection + `[THINK]` extraction, compatible with the `794 KiB` map published in the Hugging Face repo), introduces on-demand KV-to-MoE expert-cache lending alongside trimmed high-context auto-cache reservations (reclaiming unused KV VRAM for hot experts at 512K–1M context), and fixes a single-card host-carry pinning crash when reserving 512K+ context by aligning pinned host-carry chunks to whole slots.

---

### `v0.9.2` Highlights (Included in v0.9.2.1)

- **Mistral 5 (NemoChonk) Architecture Support & Lossless Ampere Acceleration:**
  - Full inference support for hybrid recurrent + sparse-attention MoE models with built-in MTP speculation, with **4-bit SJ-KVaRN KV cache** and **sparse MQA decode** enabled automatically by default.
  - **Single-Pass Layer-Major Prefill with In-Pass Checkpoint Capture:** Delivers up to **+190% faster** long-context (~98K) prompt processing on offloaded models by streaming experts once per layer and capturing near-end prompt checkpoints inside the same pass instead of forcing a second pass.
  - **Prefill Indexer Acceleration:** Adds causal range skipping, sub-tiled sparse indexing, packed masks, and batched radix top-2048 selection scoped cleanly to prompt prefill (`0.00` numerical error).
  - **Lossless Decode Kernels (Default-ON):** Fused sigmoid-MoE router epilogue (**+2.0% to +3.2%** decode, `0.000000` KLD drift) and a dedicated Ampere large-K MXFP4 MoE down-projection kernel (**+1.5% to +1.6%** decode, bit-exact on 1–7 token steps).
  - **Opt-In Experimental Acceleration Foundations:** Includes opt-in decode-only Cache-Prior MoE routing, GPU tail speculative draft-ahead with exact probability verification, confidence-gated 2-child hybrid tree speculation, and scan-resistant ARC MoE cache eviction for future preset tuning.
- **Cross-Model Lossless Kernel Defaults & Memory Efficiency:**
  - Flips proven bit-exact Ampere optimizations ON by default across architectures: parallel MoE reduction, warp-redux top-k routing, fast small-K Ampere MoE up-projection, automatic early-demand MoE prefetch on single-GPU host-offloaded models, narrow 1-slot MTP catch-up (now unblocked with 4-bit SJ-KVaRN KV), shared grammar rule tables, and single-slot speculative CUDA graph reuse on >= 16 GB GPUs.
  - **Unified Single-GPU MoE Boot Cache Cap:** Caps permanent boot scratch reservations cleanly so dynamic micro-batching scales up to 2,048 / 4,096 tokens without permanently shrinking the GPU decode expert cache.
  - **New Low-Bit Formats & MoE Split Support:** Adds a native **3.5625 bpw** zero-shared-memory format, extends shared-header 2/3/4-bit formats to 3D MoE expert stacks, and adds static 2-bucket fixed-stride hot/cold MoE expert split support.
  - **Model-Specific Polish:** Inkling 2 Mini DSpark drafter now keeps recurrent state on GPU automatically based on drafter file metadata (not folder path); Qwen 3.8 27B / Qwen 3.5 linear-attention gates preserve their optimal plain layout on single-card 24 GB; adds opt-in Gemma 4 device-side assistant feedback and 4-bit SJ-KVaRN seal-keep attention improvements.
- **Server Reliability, Agent Failure-Loop Guard & Async Prompt-Cache Disk Tier:**
  - **Opt-In Agent Failure-Loop Guard:** Inspects multi-turn agent tool-call history to detect repeating failing tool calls (even inside changing multi-tool batches), warns first, and blocks stuck tool calls while allowing working calls to continue.
  - **Opt-In Async Prompt-Cache Disk Tier:** Moves prompt-cache disk spill writes and deletion of replaced cache files onto a background thread with non-blocking full-queue handling so disk writes do not stall token generation.
- **Stability, EXL3-KFC & Community Bug Fixes (Rolling `v0.9.1.1` + `v0.9.1.2` into `main`):**
  - **#245 (Slot Restore Abort Fix):** Fixed a `llama-server` abort (`pos_min == -1, but n_past > 0`) when a second request landed on an idle slot whose prompt-cache restore had failed — cache entries missing target state are treated as misses, failed restores drop the bad entry, and empty-KV slots clear stale cached prompts cleanly.
  - **#242 (`EXL3-KFC` Safetensors & CPU-Offloaded Mixed Experts):** Combines the `v0.9.1.2` padded n-gram table sizing fix with host CPU execution and streaming for half-bit (`2.5` / `3.5` bpw) and `EXL3_MIX` (`EXL3-KFC`) expert tensors.
  - **#237, #203, #243, #229 & Platform Fixes:** Includes Dynamic Tiered KV host-RAM floor scaling for deep contexts (#237), `llama-app` build fix (#203), Docker build context fix keeping chat templates (#243), embedded Web UI in the Linux package (`http://localhost:8080`), Windows/MSVC shims for test targets (#229) and LSA `far` macro fix, clean warning + disable fallback when an LSA map file is missing, and a Mamba-family recurrent replay guard.

---

### `v0.9` – `v0.9.1` Core Engine & Consumer Card Rollup (Included in v0.9.2)

- **Qwen 3.8 27B & Dual-Card P2P / Two-Way Transport (`v0.9.1`):** Lossless single-card speedups lift 1-card `14.4 GB` Qwen 3.8 27B (`--preset 24dense`, unlocked RTX 3090) to **111.7 tok/s** at 100K (`+10.8%` vs. `v0.9.0.5`, `153.0 tok/s` at 3K, `188.8 tok/s` 2-user 100K, `0.0078` KLD / `97.7%` Top-1). Default 2-card direct PCIe P2P (`6/6` byte-exact) reaches **196.9 tok/s** 1-user / **313.3 tok/s** 4-user Replica (`+16.4%` prefill); non-P2P tensor-split two-way host copies lift 100K prompt processing **+11.5%**.
- **One-Flag Runtime Decensoring (`--decensor`):** Self-contained C++17 refusal projection with **0 extra VRAM**, `< 10 ms` cached loads (`6.2–22.2 s` one-time extract), `0/15` Thinking-ON refusals across Qwen 3.8 27B, Qwen 4 35B-A3B, and Inkling 2 Mini, and `--decensor pull` shared map support.
- **DeepSeek-V4.1-Flash 552B & Bounded Host RAM Tier (`#196`, `#123`):** Disjoint 2-card Expert Parallelism over P2P, `--moe-ram-mib` bounded pinned RAM tier (`-82.0%` peak host RAM, `0` swap, up to `5.86 GiB/s` direct SSD streaming), `--moe-mirror-dir` dual-NVMe cold-expert striping, per-expert 2-bucket split support, and `4 × 250K` (`1M` tokens) in `1.80 GiB` KV.
- **Native `.safetensors` Directory Loading & `EXL3-KFC` (`spiritbuun`, MIT):** Load `.safetensors` folders directly via `-m <dir>` alongside llamAmpere's `EXL3` kernels ([Turboderp's `exllamav3`](https://github.com/turboderp-org/exllamav3), MIT) with 4-bit `SJ-KVaRN` KV, dynamic micro-batching, `--decensor`, and speculative decoding.
- **Dynamic Tiered KV, Dynamic Vision Borrowing (`--mmproj`) & Small Cards (`v0.9`–`v0.9.1`):** Automatic host-RAM KV expansion across **8 / 10 / 12 / 16 / 24 GB** cards (`0` out-of-memory errors, `100.0%` Top-1 match), `1.27 GB` idle vision VRAM release, adaptive LSA + CUDA graph reuse, dynamic `--loop-effort-map` loop scaling (#182), safe `-np 2..4` on `12/16dense` and `12/16qwen4`, and `#236` 2-card layer-split / small-card MTP window fixes.

### Optional: unlock full tensor speed on GeForce cards

NVIDIA limits FP16/BF16 tensor math on many GeForce cards. These third-party projects remove that limit. They mainly help prompt processing; expect little change in reply speed. We did not write them, and you use them at your own risk. Our published speeds come from unlocked cards.

- **Windows or Linux:** [nv-uefi-unlocker](https://github.com/physicsdolphin/nv-uefi-unlocker) runs from a USB stick before the OS starts. Its authors list GTX 16 and RTX 20/30/40 support. Nothing is flashed and powering off clears it. Read its FAQ on Secure Boot and sleep first. We have not tested it.
- **Linux:** [gpu-unlock](https://github.com/Zagitta/gpu-unlock) is a kernel module. This is what our RTX 3090 and 3090 Ti use.
- **Two cards on Linux:** direct card-to-card transfers, see [docs/p2p-unlock.md](docs/p2p-unlock.md).

Use only one tensor unlock at a time.

### Quick-Start Examples

```bash
# 1. Qwen4-35B-A3B, 24 GB (zero-flag defaults; sibling DFlash 2 auto-enabled at -np 1)
./llama-server -m models/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf --ple models/qwen4_ple_q8_0.gguf -c 500224

# 2. 8 / 10 / 12 / 16 GB consumer card (--preset auto detects VRAM; -np 2..4 on 12/16 GB)
./llama-server --preset auto -m models/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4_ple_q8_0.gguf

# 3. One-flag zero-VRAM runtime decensoring (<10 ms cached startup)
./llama-server -m models/Qwen3.8-27B-UD-Q4_K_XL.gguf --decensor -fa on --jinja

# 4. Load a native EXL3 / EXL3-KFC .safetensors folder directly with 4-bit SJ-KVaRN KV cache
./llama-server -m models/my-exl3-safetensors-folder/ -fa on --jinja -ctk sjkvarn4 -ctv sjkvarn4

# 5. Giant MoE exceeding system RAM with bounded pinned host RAM + direct NVMe streaming
./llama-server -m models/huge-moe.gguf --cpu-moe --moe-ram-mib 16384 --moe-cache auto -c 131072
```

Open `http://localhost:8080` in a browser for the built-in chat UI.

### Downloads

- **Linux (x86_64, CUDA 12.4, `sm_86`):** `llamampere-v0.9.2.1-linux-x86_64-cuda12-server.tar` (+ `.sha256`). Ubuntu 22.04+ (`glibc 2.35+`), NVIDIA driver R550+, includes built-in chat UI and vision (`mmproj`).
- **Windows (x86_64, CUDA 12.4, `sm_86`):** `llamampere-v0.9.2.1-windows-x86_64-cuda12-server.zip` (+ `.sha256`). NVIDIA driver R550+, includes built-in chat UI and vision (`mmproj`).

### Thanks

Thank you to `@intoblue00` (#245), `@jumpymonk` (#242), `@Pickman711` (#243), `@PVDgojko` (#237), and `@michalwlasiuk-eng` (#125, #229, Windows confirmation of #203) for bug reports and verification that directly shaped `v0.9.2`, to `@spiritbuun` ([buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp), MIT License) for `EXL3-KFC` support, native `.safetensors` directory loading, and repack cache, and to our community contributors and bug reporters across the `v0.9` and `v0.8` series: `@DesignsByRay` (#123, #150, multi-GPU split expert tables, shipped in v0.8.1), `@NMBR5sgit` (#182), `@nextime` (#195, #196), `@TeNoRek` (#230, #236), `@cristian-matei-git` (#233), `@LancelotChanrsw` (#143), `@voiceagentscc` (#187, #188, #190, #191, #200–#205, #209–#210, #216–#226), `@hardwarebob` (#183, #184, #186), `@ApatheticMioz` (#193), `@slydetector` (#175), `@Hash512` (#50, #51, #109, #157, #158, #176, #177), `@lstolcman` (#127), `@Megh-Rana` (#146, Blackwell build diagnosis, shipped in v0.8), `@mlalewicz` (#80, `--mmproj-host-weights`, shipped in v0.8), `@xr1140` (#14, `/experts` endpoint, shipped in v0.8), `@thm-s` (#228), `@Krasen007` (#228), `@frederikhors` (#214), `u/Bitter_Juggernaut655`, `Chromix_`, `@Aqas` (#168), `@renan-auer` (#180), and `@rosset` (#171).
