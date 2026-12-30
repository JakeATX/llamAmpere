# llamAmpere changelog

The "What's new" sections of earlier releases, moved here from the README as they were written. The newest release is in the [README](../README.md) and [WHATS_NEW.md](../WHATS_NEW.md); full notes for each version are on the [releases page](https://github.com/JakeATX/llamAmpere/releases).

## What's new in v0.9.6.2

Bug fix for **Muse Glimmer 1.5 30B on two cards** with `-sm tensor`. Without `-sm tensor` nothing changes for you.

- **Glimmer 5.0 bpw with `-sm tensor`:** replies failed with "the model produced non-finite logits", or came out as garbage at temperature 0. One tensor type was cut in the wrong place when the file was split over two cards. Present since `v0.9.5`.
- **Glimmer INT4-Q4_K with `-sm tensor`:** the server stopped while loading the model. Present since `v0.9.6`.
- **Files in formats that can't be split by tensor** now stop with a clear message before loading and point to `-sm layer`.
- **Wrong hint in three messages:** `v0.9.6.1` suggested `--no-mmap`, which the server doesn't accept. The messages now name the right option, `--load-mode none`.

## What's new in v0.9.6 & v0.9.6.1

- **Unified `2.5 / 3.0 / 3.5`-bit `IH4_ALT` Codecs:** Unified `IH4_ALT` trellis layouts (`91.5%` / `91.5%` / `90.9%` of math ceiling, `-29 W` to `-49 W` power headroom on RTX 3090) with fast shared-memory activation verify kernels (`bench_aitvl` `AIT25V2` FP32 scale init fixed).
- **On-the-Fly Integer Tensor-Core Prefill Default:** Auto mode covers `N <= 256` and `N <= 512 && K >= 16384` (`+4.4%` to `+16.0%` at `N=512`, avoiding the 48 MiB DRAM decode strip).
- **35% Long-Context Coding Polish Default & Calibration Guard:** Defaults `deep_frac` / `kl_deep_frac` to `0.35` (`4,608`-tok cap, preserving explicit `0` opt-out) and warns explicitly on `stderr` when a custom calibration file contains no documents meeting the long-context threshold.
- **5 Accuracy & Server Bugfixes:** F32 accumulation default for int8 prompt attention; prompt-cache keys include control-vector layer ranges; requests without LoRA scales no longer reuse cells from other requests; single-user tree-or-chain selection counts branch tokens accurately; server shutdown finishes any in-flight background checkpoint copy before freeing its buffer (fixing a crash after a client disconnects mid-prompt).
- **CLI Warning Fix:** Replaced stale `--load-mode none` messages with `--no-mmap`.
- **Prebuilt Linux Encoder Package:** `llamampere-v0.9.6.1-linux-x86_64-cuda12-encoder.tar` bundles `llama-amp-cal`, `llama-amp-quantize`, `llama-kl-polish`, the Sizing Wizard, and the Agent Setup Guide so Linux users do not need to build from source.

## What's new in v0.9.5

- **4-Bit (`AIT4V`) Ampere Kernel Speedups (isolated single-tensor):** Tuned small-batch (`N=1..16`) kernels and `/256` scale cadence (`N>=257`) on integer-GEMM prefill (`801–837 GB/s` at `N=1`, `+44.7%` to `+72.8%` at `N=8`, `+66.9%` to `+109.2%` at `N=16`, `+19.9%` to `+20.9%` at `N=2048` on RTX 3090, bit-identical, `0` spills).
- **Multi-User Memory Safety & CUDA Stability:** Linux `cgroup` v2 limits for tiered KV sizing, bounded `F16` attention-cache copies across streams, per-context CUDA counter slot cleanup, and sliding-window dry-run cell restore.
- **Resilient Streaming Chat & Upstream Sync (`b13209`–`b13741`):** Responses/Messages API stream block fix, graceful plain-text fallback on malformed chat replies, upstream fixes, and embedded Web UI pinned to `b13741`.

## What's new in v0.9.4 & v0.9.4.1

- **Exact Structured-Output Drafting & Tiered Memory (`v0.9.4.1`):** Exact probabilistic draft verification under grammars/tool calls, 2–4 user recurrent rollback fixes, 4-bit `SJ-KVaRN` checkpoint trailer fix (`#297`), Muse Glimmer 1.5 default 4-bit `SJ-KVaRN` global KV, and hardened aux-stream overlap on Mistral 5 Nano (`+7.4%` mean decode at 100K, `0 B` spills).
- **10 GB Dynamic Tiered Memory + LSA (`v0.9.4`):** Muse Glimmer 1.5 on 10 GB RTX 3080 (`45.4 / 41.5 / 38.6 tok/s` decode across `50K / 100K / 250K`), bit-exact MoE/Nano/Glimmer speedups, 540×–600× faster incremental PEG parser, on-demand vision projector, `AmpInteger+` encoder/polish stack, and 12 community PRs (`#259, #261, #269, #272, #284, #285, #286, #288, #290, #291, #292, #293`).

## What's new in v0.9.0.2 – v0.9.0.5

- **`v0.9.0.5` Reliability Rollup:** Added `--kv-tier auto|on|off` (keeping standard all-VRAM KV untouched whenever the requested context fits comfortably and engaging Dynamic Tiered KV spillover only when context exceeds VRAM or a sub-context GPU ceiling is active), fixed Windows 11 12 GB + 32 GB RAM >32K / >128K spillover (#233), auto-detected headless Linux GPUs and honored explicit full-context `--kv-gpu-tokens` (#230), enabled disk prompt-cache `< 25%` shared-prefix hits via saved checkpoints (#143), media prompt disk caching (#209), LRU disk eviction with `--cache-disk-max-age` (#210), and 17 community CUDA kernel, test-suite, and CI fixes (#200–#202, #204–#205, #211, #216–#224, #226, #229).
- **`v0.9.0.4` Windows Native Tiered KV & 4-Bit `SJ-KVaRN`:** Eliminated MSVC release-linker COMDAT-folding collisions in `ggml-cuda.dll` so `Qwen4-35B-A3B` 4-bit `SJ-KVaRN` attention and Dynamic Tiered KV run natively on GPU on Windows alongside Linux (plus `CACHELOAN` reserve accounting and `>24 GB` cap scaling).
- **`v0.9.0.2` – `v0.9.0.3` Qwen4, Qwen3.8 27B & `--preset auto`:** Delivered physical 8/10/12 GB small-card RTX 30-series benchmarks (`0` OOM, 100% GPU prefill), added `--preset 16qwen4`, widened `--preset auto` VRAM class floors by `768 MiB` for NVIDIA driver/context reserves (`7,424 / 9,472 / 11,520 / 15,616 MiB`), added asymmetric `--slot-ctx` auto-replica `1+3` balancing and tightest-fit routing, lifted 2-card 6-bit XL Qwen4 tensor split `+58.8%` (`314.1 tok/s` 4u), added `19.99 GB` 5-bit v2 Qwen 3.8 27B (`0.0015` KLD / `99.1%` Top-1), restored full 256K DSpark drafter context on `24ink` (`178.6 tok/s`, `2,632 tok/s` prefill), and closed Qwen4 9–32-token verify cliffs (`370.0 tok/s` 1u / `413.6 tok/s` 4u on 1× RTX 3090; `893.0 tok/s` headless / `728.5` desktop on 2× RTX 3090 4-user Replica).

## What's new in v0.9.0.1

Focused hotfix on top of **v0.9** fixing a 24 GB long-context regression when Dynamic Tiered KV and optional prompt micro-batch promotion interacted on tight-VRAM models (`Inkling 2 Mini 5.4-bit` at 262K context: `95.55 → 154.54 tok/s`, `+61.7%`, 0 host-RAM KV spill, `-1,984 MiB` peak VRAM on RTX 3090 Ti 350 W, 3 seeds). Boot fit headroom now accounts for unmapped Stage 1 KV growth before promoting optional prompt micro-batch sizes. [Release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9.0.1).

## What's new in v0.9

Major Ampere (`sm_86`) milestone across Linux, Windows, and Docker:
- **Dynamic Tiered KV Cache (default ON):** Automatically starts KV in fast GPU VRAM and expands into host-backed virtual memory across 8 / 10 / 12 / 16 / 24 GB cards and 6 model families (`0 OOM`, `<= 0.000001` KLD difference, `100.0%` Top-1 agreement).
- **LSA CUDA Graph Reuse, Adaptive 51K LSA Selection & 2-Card Split-Head LSA:** `+25.3%` bit-identical decode on sparse-attention graphs and `50–64%` lower long-context KLD.
- **Dynamic Vision VRAM (default ON):** Releases `-1.27 GB` of idle vision workspace between image turns.
- **Qwen4-35B-A3B & Nanbeige4.3-3B Speedups:** Qwen4 reaches `228.34 tok/s` live coding decode vs stock `llama.cpp` `108.19 tok/s` (`2.11×`, RTX 3090 300 W); Nanbeige4.3-3B reaches `78.32 tok/s` (`5.22×` vs stock `q8_0` at matching 13.8 GiB VRAM).
- **2-Card Qwen3.8 27B & Gemma 4 31B:** Auto `-sm tensor` + head-split SJ-KVaRN (`+30.4%` decode, `+26.1%` prompt reading at 100K on 2× RTX 3090 300 W); Gemma 4 31B 512-wide `q8_0` fast attention (`+16.4%` decode on 2× RTX 3090 300 W).
- **Community PRs:** `#175`, `#176`, `#177`, `#183`, `#184`, `#186`, `#190`, `#191`, `#193`, `#195`. [Release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9).

## What's new in v0.8.1 – v0.8.1.2

- **Qwen4-35B-A3B acceleration & auto DFlash 2 (`v0.8.1`):** Faster `sm_86` kernels across MoE gating, grouped down-projections, attention output preparation, flash-attention fixup, and 4-bit SJ-KVaRN gather stores. When a `Qwen4-35B-A3B-Dflash2-*.gguf` companion is next to the model on a single 24 GB+ GPU (`-np 1`) and fits without spilling experts to system RAM, DFlash 2 (5-layer drafter + hot-head shortlisting + JSON-aware copy-speculation) auto-enables cleanly; falls back automatically to built-in MTP when tight.
- **Zero-flag defaults & desktop VRAM protection (`v0.8.1.1` – `v0.8.1.2`):** Qwen4 auto-enables Flash Attention, SJ-KVaRN 4/4, and `-np 1`; automatic host-RAM paged-attention failover protects desktop VRAM caps across 256K–1M contexts and multi-user sessions.
- **Community PRs:** Multi-GPU split expert device tables (`#150` by `@DesignsByRay`), image-prompt MTP option (`#157` by `@Hash512`), and Windows `test-mtp-state` build fix (`#158` by `@Hash512`). [v0.8.1 release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.1).

## What's new in v0.8.0.6

- **Qwen4-35B-A3B multi-user:** Fixed multi-slot boot failures (`-np 2` and up), split context cleanly across slots unless `--kv-unified` is passed, kept as many MoE layers resident on the GPU as fit instead of falling back all-or-nothing, kept 1,024 MiB free margin for multi-slot safety, fixed SJ-KVaRN post-image continuation (`--mmproj` HTTP 500), and parallelized n-gram table loading.

## What's new in v0.8.0.5

- **Qwen4-35B-A3B support:** Initial `qwen4exp` support with built-in MTP drafting, GPU-resident SJ-KVaRN 4/4 KV cache when all experts fit, and faster Ampere decode/prefill.
- **Inkling 2 Mini multi-user:** `24ink-mu4` / `24ink -np 2..4` now keeps the DSpark drafter on by default whenever it fits within VRAM alongside the slot context.

## What's new in v0.8.0.4

- Several requests at once: every card preset serves one request at a time unless you add `-np`; the server now says
  so at start and logs when a request waits for a free slot. `--preset 24ink -np 2` to `-np 4` now starts (with the
  24ink-mu4 settings) instead of refusing.
- Inkling 2 Mini with several users runs without its drafter, as before. `LLAMA_MU4_DRAFTER=1` (experimental) keeps
  it when a memory estimate says it fits; some replies fell into repetition in testing, so it is off by default.
- New "Several requests at once" section in docs/SETUP.md and a quick-start line in the README.
  Nothing else changed (same tokens and one-user speed as v0.8.0.3).

## What's new in v0.8.0.3

- Fix: the server could crash when context shift (`--context-shift`) or cache reuse (`--cache-reuse` above 0) was on.
  Every v0.8 release had this bug; nothing else changed (same tokens and speed as v0.8.0.2).

## What's new in v0.8.0.2

- Looped Qwen3.8 27B files need no extra setting on `8dense`, `10dense` and `12dense`: the loop passes use LSA by
  default whenever the preset runs LSA with its map, so 3 passes fit the preset's context. On 8 GB, 3 passes write about
  33 tokens/s at a ~96K-token prompt (below 40; `LLAMA_LOOP_PASSES=1` or `2` is faster). `16dense` keeps the KV cache on
  the card and does not start with a looped file at 3 passes; use `12dense` on 16 GB cards for looped files. `LLAMA_LOOP_LSA=0` turns it
  off; files that are not looped, and `24dense`, are unchanged (same tokens as v0.8.0.1).
- 12 GB looped file, corrected context: on a 12 GB card with no display (`--preset 12dense-headless`), 3 passes fit
  180,224 tokens (about 38-40 tokens/s, at or below our 40 tokens/s bar) and 2 passes fit 262,144 (about 54 tokens/s).
  With a display on the card, 3 passes do not fit; use the stock 12 GB file. The v0.8.0.1 notes (262,144 at 3 passes)
  understated the peak memory. RTX 3090 at 300 W limited to 12,288 MiB, ~96K-token agentic chat, one run per row.
- Inkling 2 Mini, `24ink`: prompts are read 7-9% faster with the 4.4 bpw file (chunk size 2048 where memory allows;
  32K +7.3%, 100K +8.8%, decode unchanged), slightly lower KLD (0.004621 -> 0.004334). The 5.4 bpw file has no room for
  2048 and keeps 1024 (unchanged). RTX 3090 Ti at 350 W, chat template, temperature 1, 5,120-token replies, 6 runs per
  arm in A-B-B-A order. `LLAMA_INK_UBAUTO=0` keeps the fixed chunk size 1024.

## What's new in v0.8.0.1

- Looped Qwen3.8 27B files work with LSA on small cards: `LLAMA_LOOP_LSA=1` keeps the stock file's context on
  `8dense`, `10dense` and `12dense` (up to 262,144 on 12 GB with no display) with 2 or 3 loop passes (without it,
  3 passes do not fit). Decode cost per pass
  count at a ~100K-token prompt: 2 passes about 0.77x of 1 pass, 3 passes about 0.58x (RTX 3090, 300 W, memory capped
  to the card). Opt-in; default behavior unchanged. Loop design by Jason Titus.

## What's new in v0.8

Small-card rows: 100K-token prompts (agentic, coding and document Q&A chats), chat template, temperature 1, replies of 5,120
tokens or more, 6 runs per arm in A-B-B-A order on one card, drafter off (the small-card default), usable memory capped
at 8,192 / 10,240 / 11,264 MiB for 8 / 10 / 12 GB cards, x16 PCIe link. Each row is its own A/B; the gains were not measured together.

- **12 GB Inkling 2 Mini vs v0.7.5.1** (RTX 3090 Ti, 350 W; each release with its own 12 GB file): decode 61.3 -> 66.9
  tokens/s (+9.1%, 6 of 6 runs), prompt reading +91%. From the new 12 GB file and one large prompt batch per pass
  (`LLAMA_INK_B1=1` with `-b 16384`; turn off with `LLAMA_INK_B1=0 -b 4096`). The v0.8 12 GB file
  ([`Inkling-2-Mini-ATX-12GB-4.1bpw.gguf`](https://huggingface.co/jakeatx/Inkling-2-Mini-ATX-v0.8-12GB-GGUF),
  13.47 GB) needs v0.8; the v0.7.5 4.2 bpw file still works.
- **Experts in page-locked host RAM with direct uploads** on `8ink`, `10ink` and `12ink`: decode +25.4% on 8 GB and +13.7% on 10 GB
  (RTX 3090 Ti, 350 W), +17.8% on 12 GB (rented RTX 3090, 300 W, 5 valid runs per arm); prompt reading
  +25% on 8 and 10 GB, about the same on 12 GB.
  Linux only, and only when free RAM covers the experts plus max(4 GiB, 10%) (about 9.7 GiB is locked on `8ink`).
  `LLAMA_PINHOST=0` turns it off.
- **Two-card tensor split** (`--split-mode tensor`) on Qwen3.8 27B: KLD 0.000445 against one card (near-lossless; rounding
  in the cross-card sums). `LLAMA_SM_TENSOR_EXACT=1` mirrors the reduce-side weights and gives KLD 0.000000, at 7 to 14%
  slower decode at a 100K-token prompt and 27% slower prompt reading (2x RTX 3090, 300 W). Off by default.
- **Looped models, opt-in:** Qwen3.8 27B looped-core files run their core layers several times (`LLAMA_LOOP_PASSES`;
  1 = the stock model, same tokens). Loop design by Jason Titus. Flash-Next takes a looped-core adapter
  (`LLAMA_LOOP_ADAPTER=adapter.gguf`), ported from alesha-pro's looped-qwen4exp (MIT,
  [adapter](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)). Inkling 2 Mini files are natively looped; a
  scheduler bug that reused stale experts on later loop visits with `--cpu-moe --op-offload` is fixed (the shipped presets
  did not use that path).
- **MTP drafter placement:** with two cards and `--split-mode layer`, a separate MTP drafter (e.g. Gemma 4's) was split
  across both cards and each draft step waited on the other card. It now sits whole on the card that holds the model's
  last layer. `LLAMA_MTP_DRAFT_PIN=0` restores the old placement.
- **Quicker 27B follow-up turns:** the pinned host buffer is kept between requests instead of re-allocated: follow-up
  turns about 0.2 s faster than v0.7.5.2 (1,360 -> 1,148 ms; RTX 3090 Ti, 350 W, `24dense`, 3K-token chats).
  `GGML_CUDA_HOST_REUSE=0` turns the reuse off.
- **8 GB Qwen3.8 27B** at 200K context peaks at about 7.8 GB of VRAM; headless 8 GB cards need about 100 MiB free beyond
  the desktop's share.
- **New `16dense` preset** for 16 GB cards: Qwen3.8 27B with the whole KV cache on the card, 262,144 context headless.
- **Thinking loops:** the server closes a thinking block that repeats one token 256 times (`LLAMA_SERVER_THINK_LOOP_CLOSE`).
- **Upstream:** caught up with mainline llama.cpp (12-02).
- **Builds:** Linux tar and Windows zip; image input with `--mmproj` as before.
- **Blackwell (RTX 50-series, sm_120), best-effort, source build only:** the CUDA backend builds with CUDA 13.4 for `120a-real` (#145). We
  have no Blackwell card, so it is untuned and not run on a GPU by us.

## What's new in v0.7.5.3

- Gemma 4 can use the SJ-KVaRN cache (`-ctk sjkvarn4 -ctv sjkvarn4`, needs `-fa on`), including its MTP drafter: on
  Gemma 4 31B IQ4_XS at 40,960 context, 738 MiB less peak memory than a q8_0 cache (18,425 vs 19,163 MiB, one RTX 3090
  at 300 W). Qwen3.8 27B and Inkling 2 Mini are unchanged. [Release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.7.5.3).

## What's new in v0.7.5.2

- Faster Qwen3.8 27B on two cards with tensor split (`--split-mode tensor`, #143): the MTP drafter samples on the GPU
  and scores a short list of likely tokens, and `--preset 24dense --split-mode tensor` starts again. One card and layer
  split are unchanged. [Release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.7.5.2).

## What's new in v0.7.5.1

- **Fix: Inkling 2 Mini with two or more requests at once** (#140). v0.7.5 could return an HTTP 500 ("non-finite
  logits") or a wrong reply when requests were decoded together. Treat v0.7.5 multi-request Inkling output as suspect.
- Checked with 2, 3 and 4 parallel requests: 0 failed. The same 3-request test failed 3 of 3 on v0.7.5
  (`Inkling-2-Mini-ATX-AI4-4.4bpw.gguf`, 28.5K-token prompts, RTX 3090 Ti at 350 W).
- One request at a time is unchanged: same tokens as v0.7.5 and the same speed (144.81 → 144.89 tokens/s, 5.4 bpw +
  drafter, 100K-token prompt, RTX 3090 Ti at 350 W, 6 seeds per build).
- Staying on v0.7.5? Set `LLAMA_NK_DEV_MASK=0` in the server's environment for correct multi-request output.
- Models, commands, images and Windows are the same as v0.7.5. Qwen3.8 27B was not affected.
  [Release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.7.5.1).

## What's new in v0.7.5

- Inkling 2 Mini is faster on 24 GB cards: prompts are read about 40% faster at 100K tokens and decode is 4 to 12%
  faster, with the same files and commands; 8, 10 and 12 GB cards are the same speed or up to 4% faster. Long reasoning
  is no longer cut off at 3/4 of `max_tokens`, `--preset 24ink` finds the published drafter on its own, and images work
  on every preset, including `--preset 24dense`. [Release notes](https://github.com/JakeATX/llamAmpere/releases/tag/v0.7.5).

## What's new in v0.7.2

- Small MoE models stay on the card: Mellum2.1-12B-A2.5B-Thinking IQ3_XS writes 155.1 tokens/s with default flags (v0.7.1: 10.8, RTX 3090, 8,072-token prompt). Flash-Next no longer drops to 0.63 tokens/s when there is too little RAM to pin its experts (89.82 in the same state). [Release notes](llamampere-v0.7.2/RELEASE_NOTES.md).
- Thinking replies keep room for the answer, a second user no longer forces a full prompt re-read (`-np 2`, 28,301-token follow-up: 0.6 s instead of 17.9 s), and earlier requests no longer change later replies. 27B and Flash-Next speed is the same as v0.7.1.

## What's new in v0.7.1

- Faster for one user on 24 GB cards: `--preset 24dense` with one slot writes 115.6 tokens/s at a 98,766-token prompt (v0.7.0.1: 99.8, RTX 3090, 4.2 bpw model, +15.8%) and 138.8 at 8,000 (v0.7.0.1: 123.1).
- The 8 GB model: `--preset 8dense` runs [the 8 GB file](https://huggingface.co/jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2-8GB) with the small `mtp-dm.gguf` MTP drafter and mb-MTP on, at a 204,800-token default context: 41.4 tokens/s at a 99,984-token prompt on an RTX 3070 (v0.7.0.1 with the same settings: 39.6). Prompt reading and writing are faster on the small-card weight types. [Release notes](llamampere-v0.7.1/RELEASE_NOTES.md).
- Claude Code works with Qwen3.8 (before, every request failed with HTTP 500). A Linux build for Ubuntu 22.04 and newer comes with the release; a Windows build (made by CI, not yet run on a GPU by us) follows on the release page.

## What's new in v0.7.0.1

- Fix: the 10 GB headed preset (`--preset 10dense`) failed to start on RTX 3080 cards. [Release notes](llamampere-v0.7.0.1/RELEASE_NOTES.md).

## What's new in v0.7

- Built on mainline llama.cpp v1.0, with card presets for Swift 1.5 Qwen3.8-27B: `--preset 24dense`, `12dense`, `10dense` and `8dense` pick the context length, memory settings and sampling for each card size. The 24 GB, 12 GB and 10 GB models ship with this release; the 8 GB model file comes in v0.7.1. [Release notes](llamampere-v0.7/RELEASE_NOTES.md).

## What's new in v0.6.4

- Fix: Flash-Next ran out of memory or stalled on machines with two or more NVIDIA cards, or on a card that another program was already using (#96). v0.6.4 runs Flash-Next on one card, the one with the most free memory (`--device` picks another); splitting it across two cards is not supported yet. On a busy card with less than 8 GiB free, the launcher uses the memory planner, which runs but is slow. One idle card: unchanged. [Release notes](llamampere-v0.6.4/RELEASE_NOTES.md).

## What's new in v0.6.3.11

- Fix: faster first token on short follow-up messages (up to 256 new tokens) after a long first message, on Flash-Next. Longer follow-ups are unchanged. [Release notes](llamampere-v0.6.3.11/RELEASE_NOTES.md).

## What's new in v0.6.3.10

- Fix: slow first token on short follow-up messages after a long conversation. [Release notes](llamampere-v0.6.3.10/RELEASE_NOTES.md).

## What's new in v0.6.3.9

- Flash-Next on native Windows builds (MSVC + CUDA) can use the fast card-side expert tables, which were Linux-only. The contributor measured 0.26 -> 60 tokens/s on code on an RTX 3090 with 64 GB RAM. Thanks to huhichao (#98). We have no Windows machine: built and tested under MinGW/Wine, a CPU-only build that cannot compile the CUDA and MSVC parts; Windows speed figures are from the contributor. Linux is unchanged. [Release notes](llamampere-v0.6.3.9/RELEASE_NOTES.md).

## What's new in v0.6.3.8

- The DFlash2 drafter on dense Swift 1.5 27B writes about 3.4 times faster (27 -> 93 tokens/s at temperature 1.0 on an RTX 3090 Ti, 100K prompt). A mixing step in the drafter ran twice per layer; it now runs once. The big model still checks every guess, so output quality is unchanged. MTP and Flash-Next are not affected. [Release notes](llamampere-v0.6.3.8/RELEASE_NOTES.md).

## What's new in v0.6.3.6

- Flash-Next runs AI4, a four-bit AI+ model file, [qwen3.8-flash-next-Swift1.5-ATX-AI4](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI4) (84.97 GiB, closer to the Swift-Q8 reference than UD-IQ4_XS). Not recommended on 64 GB RAM machines unless you pin a large share of experts on the GPU and move the backup copies out of VRAM to cut RAM use.
- Fixes the Linux build failure with Clang and some other compilers (#98). Saved prompt caches are keyed by expert-routing and GGML_ settings. [Release notes](llamampere-v0.6.3.6/RELEASE_NOTES.md).

## What's new in v0.6.3.5

- Flash-Next leaves more temporary card memory for long prompts on small cards. Explicit memory settings still win. [Release notes and hardware limits](llamampere-v0.6.3.5/RELEASE_NOTES.md).

## What's new in v0.6.3.3

- Small cards use memory-bounded prompt passes and shorter prompt-tail chunks by default. Normally free 24 GB cards keep their previous plan.
- Fixes Windows private model mappings and MSVC atomics (#94, #93, #82). Linux launchers count physical performance cores on hybrid Intel CPUs.
- Adds CPU expert-split diagnostics and `--moe-cpu-share` for troubleshooting (#88). [Release notes and hardware limits](llamampere-v0.6.3.3/RELEASE_NOTES.md).

## What's new in v0.6.3.2

- Fixes a Flash-Next crash when a follow-up request reuses a cached prompt with shared experts on a side stream (#88).
- Fixes Windows model loading, Windows build errors, and reads from large expert overlays (#82). [Release notes](llamampere-v0.6.3.2/RELEASE_NOTES.md).

## What's new in v0.6.3.1

- Flash-Next leaves more temporary card memory on 24 GB cards and handles `--parallel` startup. Unsupported Flash-Next tensor split now gives a clear error.
- Small cards keep 32K prompt passes, with a 4096-token microbatch to avoid a measured prompt fallback. Adaptive prompt passes remain opt-in. [Release notes](llamampere-v0.6.3.1/RELEASE_NOTES.md).

## What's new in v0.6.3

- **New Flash-Next model file, [qwen3.8-flash-next-Swift1.5-ATX-AI3](https://huggingface.co/jakeatx/qwen3.8-flash-next-Swift1.5-ATX-AI3):** 80.11 GB (74.61 GiB), compared with 75.97 GB for IQ3_XXS. On an RTX 3090 with ample system RAM, this file wrote 121–125 tokens/s across coding, agentic and RAG tasks. These are observations on the new file, not a same-engine comparison with the standard file. [Measured results and limits](llamampere-v0.6.3/RELEASE_NOTES.md).
- The expert kernels our speed tests use are now on by default; whole-file page read-ahead when the model fits in RAM.

## What's new in v0.6.1

- **Faster Flash-Next:** about 3% faster writing and prompt reading than v0.6 on an RTX 3090 Ti (113.15 vs 109.65 writing tokens/s, 2,751 vs 2,672 prompt tokens/s, 100K prompt; one-seed observation), and room for more experts on the card. Fixes the 12 GB startup crash. [v0.6.1 release notes](llamampere-v0.6.1/RELEASE_NOTES.md).

## What's new in v0.6

- **mb-MTP is on by default** with the MTP draft head: more guessed words are kept, so writing is faster (`--no-spec-mb-mtp` gives exact sampling).
- **Faster prompt reading on Swift 1.5 27B** (+5.3% at 100K tokens) with the same output.
- **AI+ model file for Swift 1.5 27B**, our own weight format for Ampere and newer cards: 14.4 GB, 10.4% lower KL (a measure of drift from the full-precision model) than IQ4_XS-M. Older AI+ files no longer load.
- **Qwen3.8 Flash-Next** support: experts split between the card and RAM, with `--kv-gpu-tokens N` to keep only part of the context memory on the card.

Details, speed tables and everything older: [v0.6 release notes](llamampere-v0.6/RELEASE_NOTES.md).

## Older release notes

[v0.7.0.1](llamampere-v0.7.0.1/RELEASE_NOTES.md), [v0.7](llamampere-v0.7/RELEASE_NOTES.md), [v0.6.4](llamampere-v0.6.4/RELEASE_NOTES.md), [v0.6.3.11](llamampere-v0.6.3.11/RELEASE_NOTES.md), [v0.6.3.10](llamampere-v0.6.3.10/RELEASE_NOTES.md), [v0.6.3.9](llamampere-v0.6.3.9/RELEASE_NOTES.md), [v0.6.3.8](llamampere-v0.6.3.8/RELEASE_NOTES.md), [v0.6.3.6](llamampere-v0.6.3.6/RELEASE_NOTES.md), [v0.6.3.5](llamampere-v0.6.3.5/RELEASE_NOTES.md), [v0.6.3.3](llamampere-v0.6.3.3/RELEASE_NOTES.md), [v0.6.3.2](llamampere-v0.6.3.2/RELEASE_NOTES.md), [v0.6.3.1](llamampere-v0.6.3.1/RELEASE_NOTES.md), [v0.6.3](llamampere-v0.6.3/RELEASE_NOTES.md), [v0.6.2](llamampere-v0.6.2/RELEASE_NOTES.md), [v0.6.1](llamampere-v0.6.1/RELEASE_NOTES.md), [v0.6](llamampere-v0.6/RELEASE_NOTES.md), [v0.5](llamampere-v0.5/RELEASE_NOTES.md), [v0.4](llamampere-v0.4/RELEASE_NOTES.md), [v0.3.1](llamampere-v0.3.1/RELEASE_NOTES.md); recommended settings for each card size: [v0.5 RECOMMENDED.md](llamampere-v0.5/RECOMMENDED.md)
