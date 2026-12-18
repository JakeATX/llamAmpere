# llamAmpere v0.9.1

Engine-wide lossless performance, native `.safetensors` directory loading with `EXL3-KFC` support (`spiritbuun`, MIT) alongside `EXL3`, one-flag runtime decensoring (`--decensor`), bounded multi-tier MoE memory, DeepSeek-V4.1-Flash 552B Expert-Parallelism over PCIe P2P, and multi-user scaling release for **NVIDIA RTX 30-series (Ampere, `sm_86`)** GPUs from 8 GB to 24+ GB across Linux, Windows, and Docker — building cleanly on the `v0.9` through `v0.9.0.5` Dynamic Tiered KV and kernel foundation.

> **Plain-English Guide to Terms Used Below:**
> - **MoE (Mixture-of-Experts):** A model architecture that activates only a small subset of specialized sub-networks per word instead of running every weight on every token.
> - **Drafter / MTP (Multi-Token Prediction) / DFlash 2 / DSpark:** A lightweight helper head or companion model that guesses several upcoming tokens at once so the main model verifies them in a single parallel pass.
> - **SJ-KVaRN (4-bit KV cache):** Our 4-bit conversation-memory compression that shrinks prompt memory roughly 4× so 100K–1M contexts fit cleanly in consumer VRAM.
> - **Dynamic Tiered KV Cache:** Starts conversation memory in fast GPU VRAM and expands seamlessly into host-backed virtual memory only when context exceeds GPU headroom.
> - **P2P (Peer-to-Peer) & Expert Parallelism:** Direct card-to-card transfers over PCIe (without bouncing through CPU RAM) paired with splitting distinct MoE experts across GPUs so both cards and PCIe links stream in parallel.
> - **Perplexity:** Measures how natural and fluent generated text remains (lower change means cleaner, less degraded prose).
> - **Latent Sparse Attention (LSA):** Selects only the most relevant past conversation blocks at deep context so long chats stay fast on smaller cards.
> - **CUDA graph:** Captures a repeating sequence of GPU work once and replays it with minimal CPU overhead.
> - **KLD / Top-1 / EAR:** Measures how closely a compressed model matches the full-precision model — lower KLD (KL divergence) is closer, Top-1 measures exact top-token agreement, and EAR (Expected Agreement Rate) measures full probability distribution overlap.
> - **Replica vs. Tensor Split:** Replica mode runs one full copy per GPU for peak multi-user throughput; tensor split divides each layer across GPUs for faster single-user generation or larger models.

---

### Bottom Line: What's New in v0.9.1

- **Qwen 3.8 27B Lossless Single-Card Speedups (Unlocked Cards, Zero Quality Drift):** Fused activation, normalization, and linear-attention prep kernels, device-side speculative feedback, zero-copy draft windows, and KV-tier steady-state headroom caching lift 1-card `14.4 GB` Qwen 3.8 27B (`--preset 24dense`, unlocked RTX 3090) to **111.7 tok/s** at 100K on fresh prompts (**+10.8%** vs. `v0.9.0.5`, `6/6` seeds, `0.0000` KLD drift), alongside **+15.0% at 3K (`153.0 tok/s`)**, **+7.2% at 2-user 100K (`188.8 tok/s`)**, and **+3.9% at 4-user 3K** — plus `144.6 tok/s` vs. QEngine `142.1` *(repetitive agent-style prompts, 4 seeds)* with **2.18× lower KLD** (`0.0078` vs. `0.017`) in `5.0 GB` less disk/VRAM, and **+4.5%** on short-prompt Qwen 4 35B-A3B (`299.2 tok/s` at 3K).
- **Default 2-Card P2P & Non-P2P Two-Way Copy Transport:** Bit-identical (`6/6` seeds byte-exact) direct card-to-card AllReduce with compact inline-tagged pushes and zero-copy `32 MiB` pipelined prefill copies turn ON by default on verified full-ReBAR Linux setups — lifting dual-RTX 3090 Qwen 3.8 27B by **+16.4% prefill / +3.7% decode** at 1-user 100K (`196.9 tok/s`), **+22.6% prefill / +6.4% decode** at 4-user 100K tensor split (`313.3 tok/s` 2-card 4-user Replica), and Qwen 4 4-user tensor split by **+12.5% prefill / +2.5% decode**. When P2P is unavailable on two cards (`--split-mode tensor`), **default two-way host-staged copies** put receives on a dedicated second stream so both directions run concurrently, reading 100K prompts **+11.5% faster** (`1,664 -> 1,855 tok/s` on `2× RTX 3090`, decode neutral `-0.1%`, `6/6` identical replies).
- **One-Flag Runtime Decensoring (`--decensor`):** Self-contained C++17 refusal-direction projection with **zero extra VRAM**, **6.2–22.2 s** one-time extraction (`200 KiB – 1.3 MiB` cached map by model hash, **`0.001–0.010 s` warm loads**), **0/15 Thinking-ON refusals** across Qwen 3.8 27B, Qwen 4 35B-A3B, and Inkling 2 Mini, and **-0.66% to +0.94% prose perplexity delta** via running-prose principal-component protection (plus `--decensor pull` and cross-quant map sharing).
- **DeepSeek-V4.1-Flash 552B on 48 GB VRAM + 56–96 GB RAM + Gen5 / Dual NVMe:** Disjoint per-GPU expert banks (GPU 0 even / GPU 1 odd experts, `~17 GiB` combined unique cache) + concurrent dual-PCIe streaming (`26.7 GiB/s` aggregate) + 4-bit `IQ4_NL` NVMe Engram warm-row caching deliver **9.5× faster prefill** (`19.97` vs. `2.10 tok/s`), **4.7× lossless / 5.2× opt-in cold-SSD-skip 4-user wall throughput** (`6.80 / 7.53` vs. `1.45 tok/s`), and **100.0% Top-1 (`0.0` KLD)** parity vs. layer-split — holding **4 × 250K users (`1M` live tokens)** in `1.80 GiB` of 8-bit KV. Also adds **dual-NVMe mirrored cold-expert striping (`--moe-mirror-dir`)**, full **per-expert 2-bucket MoE split support** across host RAM, GPU expert caching, 2-card Expert Parallelism, and `--split-mode layer` with masked-route and looped-layer safety, zero-eviction prefill stream-bypass (`5.59 -> 10.49 tok/s` single-user 100K decode, `71.81 tok/s` cold prefill on `2× RTX 3090`), direct NVMe RAM-tier streaming under `--split-mode layer`, per-device drafter VRAM reserves, and balanced multi-GPU layer splitting for large multi-layer DSpark drafters — and verified on a **164.3 GiB** (`11`-split) `80/20` per-expert `Q8_0`-embedding model with cold-SSD skipping ON at **0.022 KLD / 95.5% Top-1 vs. native FP4** (`12.6–12.8 tok/s` 1-user, `15.6 tok/s` 4-user aggregate, `135–190 tok/s` prefill on `12.6K` prompt screens with `56 GB` RAM + Gen5 / Dual NVMe).
- **Bounded Hot-Expert RAM Tier (`#196`), Multi-GPU MoE Split (`#123`), Dynamic Loop-Adapter Scaling (`#182`) & 12–16 GB Multi-User:**
  - `--moe-ram-mib` & `--moe-mirror-dir` (`#196`): Hard-bounded CUDA-pinned host pools + parallel OS-bypassing direct I/O across primary and optional mirrored NVMe shards (`--moe-mirror-dir`, dynamic live-bandwidth striping with shard handle deduplication, circuit-breaker failover, and primary-only fallback; up to `5.86 GiB/s` single-drive NVMe streaming) + zero-eviction prefill bypass + 2-bit CLOCK eviction cuts peak host RAM by **-82.0% (`44.5 -> 8.0 GiB`)** with **0 swap** and bit-identical greedy parity.
  - Multi-GPU MoE Expert Cache Splitting (`#123`): Per-GPU VRAM cache sizing, water-filling budget allocation, per-card decode workers, and balanced multi-GPU layer splits.
  - Dynamic Loop-Adapter Scaling (`#182`): Per-request `reasoning_effort` or `loop_passes` scaling via `--loop-effort-map` with isolated prompt cache and recurrent state.
  - Explicit `-np 2..4` / `--slot-ctx` on `12dense`, `16dense`, `12qwen4`, and `16qwen4` (`0` out-of-memory errors; `-np 1` stays default), plus `8qwen4` boot-fit fix, `--moe-cache off` CLI precedence fix, startup `[features]` status summary, and an agentic multi-user trace replay tool (`scripts/agentic-trace-replay.py`).
- **Native `.safetensors` Directory Loading & `EXL3-KFC` Support (Ported from [`spiritbuun/buun-llama-cpp`](https://github.com/spiritbuun/buun-llama-cpp), MIT License):** Load standard Hugging Face `.safetensors` directories directly via `-m <dir>` with zero GGUF conversion — adding `EXL3-KFC` mixed-bit MoE expert stacks, half-integer `2.5` / `3.5` bpw rates, n-gram embeddings, and opt-in Linux `--repack-cache` persistence alongside llamAmpere's `EXL3` support ([Turboderp's `exllamav3`](https://github.com/turboderp-org/exllamav3), MIT) across Qwen 3, Qwen 3.5, Qwen 4 (`Qwen4-35B-A3B`), Inkling 2 Mini, DeepSeek-V4/4.1, and GLM5Next. Automatically pairs with llamAmpere's 4-bit **SJ-KVaRN** KV cache, dynamic micro-batching, `--decensor`, and MTP/DFlash speculative decoding across single-card and 2-GPU tensor split.
- **2-Card Layer-Split & Small-Card MTP Speculative Fix (`#236`):** Makes `pipeline_parallel` (`4×` scheduler compute buffers) opt-in and caps default 1-layer MTP draft windows on `< 16 GB` GPUs to `16,384` tokens (`4K–12K` multi-user) while preserving calibrated dense presets — restoring single-copy CUDA graph plan reuse, verify reuse, and output-row trimming on multi-card `-sm layer` (`+53%` recovery from the `v0.9.0.5` regression on 2-card 12 GB layer-split verification while saving `~240 MiB` VRAM and preserving `>= 0.77` draft acceptance) plus Windows non-ASCII UTF-8 `--decensor-dir` and cache-dir handling.

---

### `v0.9` – `v0.9.0.5` Core Engine & Consumer Card Rollup (Included in v0.9.1)

- **Dynamic Tiered KV Cache (`--kv-tier auto|on|off`):** Default `auto` keeps all-VRAM KV untouched when full context fits and expands smoothly into host-backed virtual memory across **8 / 10 / 12 / 16 / 24 GB** cards and 6 model families (`0` out-of-memory errors, `<= 0.000001` KLD delta, `100.0%` Top-1 match), including Windows 11 `12 GB + 32 GB RAM` `>32K / >128K` fixes (#233), native MSVC attention dispatch, and headless Linux detection (#230).
- **Dynamic Vision VRAM Borrowing (`--mmproj`):** Releases `1.27 GB` of idle vision workspace between image turns across Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 27B, and Gemma 4 31B, plus `--mmproj-rotate`.
- **Adaptive LSA + CUDA Graph Reuse & 4-Pass 4-Bit `SJ-KVaRN` Sealer:** `+25.3%` bit-identical sparse decode, `50–64%` lower deep-context KLD, whole-window CUDA graphs, `+18.5%` Gemma 4 31B 50K prefill (`934.1 -> 1,107.0 tok/s`), and `8/10/12/16qwen4` (`--preset auto` with `768 MiB` class margins) verified on physical RTX 3070 (`106.7 tok/s`), RTX 3080 (`166.1 tok/s`), RTX 3060 (`101.0 tok/s`), and RTX 3080 Ti (`191.8 tok/s`).
- **Disk Prompt Cache & Asymmetric Multi-Card Replica:** `< 25%` shared-prefix hits via saved checkpoints (#143), media prompt disk caching (#209), LRU disk eviction with `--cache-disk-max-age` (#210), asymmetric `--slot-ctx` auto-replica `1+3` balancing with tightest-fit routing (`893.0 tok/s` headless / `728.5` desktop on `2× RTX 3090` Qwen4), `19.99 GB` Qwen 3.8 27B 5-bit v2 (`0.0015` KLD / `99.1%` Top-1 / `99.15%` EAR@100), restored 256K DSpark on Inkling 2 Mini (`178.6 tok/s`), and Nanbeige 4.3 3B (`79.3 tok/s`, `5.31×` vs. stock 8-bit KV).
- **Upgrade Notes:** Plain block-quantized KV caches (`q8_0`, `q4_0`, etc.) rotate keys to match mainline `llama.cpp`; old plain-KV slot files from `v0.8.2.3` or earlier are refused and re-read while `f16` and `SJ-KVaRN` restore normally. Looped models are not supported under `--split-mode tensor`. DeepSeek-V4.1 per-expert 2-bucket split models and mixed quant groups are supported under both 2-card Expert Parallelism and `--split-mode layer`.

### Optional: unlock full tensor speed on GeForce cards

NVIDIA limits FP16/BF16 tensor math on many GeForce cards. These third-party projects remove that limit. They mainly help prompt processing; expect little change in reply speed. We did not write them, and you use them at your own risk. Our published speeds come from unlocked cards.

- **Windows or Linux:** [nv-uefi-unlocker](https://github.com/physicsdolphin/nv-uefi-unlocker) runs from a USB stick before the OS starts. Its authors list GTX 16 and RTX 20/30/40 support. Nothing is flashed and powering off clears it. Read its FAQ on Secure Boot and sleep first. We have not tested it.
- **Linux:** [gpu-unlock](https://github.com/Zagitta/gpu-unlock) is a kernel module. This is what our RTX 3090 and 3090 Ti use.
- **Two cards on Linux:** direct card-to-card transfers, see [docs/p2p-unlock.md](docs/p2p-unlock.md).

Use only one tensor unlock at a time.

### Quick-Start v0.9.1 Examples

```bash
# 1. Runtime decensoring on any model (0 extra VRAM, caches locally for <10 ms repeat boots)
./llama-server -m models/Qwen3.8-27B-UD-Q4_K_XL.gguf --decensor -fa on --jinja

# 2. Or pull a shared family decensor map from a configured repo (automatic local fallback if omitted/offline)
./llama-server -m models/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4_ple_q8_0.gguf --decensor pull --decensor-repo JakeATX/decensor-maps

# 3. 12 GB or 16 GB consumer card serving multiple users safely (-np 2..4)
./llama-server --preset auto -np 2 -m models/Qwen4-35B-A3B-ATX-12GB-3.5bpw.gguf --ple models/qwen4_ple_q8_0.gguf

# 4. Giant MoE exceeding system RAM with bounded pinned host RAM + direct NVMe streaming
./llama-server -m models/huge-moe.gguf --cpu-moe --moe-ram-mib 16384 --moe-cache auto -c 131072

# 5. Dynamic per-request loop-adapter scaling mapped from OpenAI reasoning_effort
./llama-server --preset 24ink -m models/Inkling-2-Mini-ATX-NVFP4Q8-5.4bpw.gguf --loop-effort-map default=2,low=1,medium=2,high=3,xhigh=4

# 6. Load a native EXL3 / EXL3-KFC .safetensors folder directly with 4-bit SJ-KVaRN KV cache (optional --repack-cache on Linux)
./llama-server -m models/my-exl3-safetensors-folder/ -fa on --jinja -ctk sjkvarn4 -ctv sjkvarn4
```

### Downloads

- **Linux (x86_64, CUDA 12.4, `sm_86`):** `llamampere-v0.9.1-linux-x86_64-cuda12-server.tar` (+ `.sha256`). Ubuntu 22.04+ (`glibc 2.35+`), NVIDIA driver R550+.
- **Windows (x86_64, CUDA 12.4, `sm_86`):** `llamampere-v0.9.1-windows-x86_64-cuda12-server.zip` (+ `.sha256`). NVIDIA driver R550+.
- **Docker:** `ghcr.io/jakeatx/llamampere:server-cuda12-v0.9.1` (`avx2` default and `-ivybridge` variant).

### Thanks

Thank you to `@spiritbuun` ([buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp), MIT License) for `EXL3-KFC` support, native `.safetensors` directory loading, and repack cache ported into `v0.9.1`, and to our community contributors and bug reporters whose PRs, feedback, and bug reports shaped `v0.9.1` and the `v0.9` series: `@DesignsByRay` (#123, #150, multi-GPU split expert tables, shipped in v0.8.1), `@NMBR5sgit` (#182), `@nextime` (#195, #196), `@TeNoRek` (#230, #236), `@cristian-matei-git` (#233), `@LancelotChanrsw` (#143), `@voiceagentscc` (#187, #188, #190, #191, #200–#202, #203, #204–#205, #209–#210, #216–#224, #226), `@hardwarebob` (#183, #184, #186), `@ApatheticMioz` (#193), `@slydetector` (#175), `@Hash512` (#50, #51, #109, #157, #158, #176, #177), `@michalwlasiuk-eng` (#125, #229, Windows confirmation of #203), `@lstolcman` (#127), `@Megh-Rana` (#146, Blackwell build diagnosis, shipped in v0.8), `@mlalewicz` (#80, `--mmproj-host-weights`, shipped in v0.8), `@xr1140` (#14, `/experts` endpoint, shipped in v0.8), `@thm-s` (#228), `@Krasen007` (#228), `@frederikhors` (#214), `u/Bitter_Juggernaut655`, `Chromix_`, `@Aqas` (#168), `@renan-auer` (#180), and `@rosset` (#171).
