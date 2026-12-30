# AmpInteger+ setup guide for coding agents

Use this guide to size, calibrate, encode and verify an AmpInteger+ model. A user can start it with one sentence:

> Read `tools/amp-quant/AGENT_SETUP_GUIDE.md` and walk me through quantizing `<model>` for my `<GPU>`.

For how the encoder works, see [docs/amperinteger-encoder.md](../../docs/amperinteger-encoder.md). For every tool flag, see [README.md](README.md).

## Start here

Never estimate VRAM in your head. Run the calculator first. It needs only Python 3.10 or newer, reads no tensor data, does not use the GPU and writes no files.

```bash
# Best: exact parameter counts from the source GGUF header
python3 tools/amp-quant/amp_plan_wizard.py --inspect-gguf model-bf16.gguf --vram 24g --ctx 256k --json

# No GGUF yet: estimate from the Hugging Face config
python3 tools/amp-quant/amp_plan_wizard.py --inspect-config config.json --vram 24g --ctx 256k --json

# For people: guided questions, readable output
python3 tools/amp-quant/amp_plan_wizard.py --interactive
```

Read `status` first:

| Status | Meaning | What to do |
|---|---|---|
| `OK` | The model fits at a useful bit-rate | Go to the commands |
| `TIGHT` | It fits, but below 3.5 bpw or with under 256 MiB to spare | Show the user `suggestions`, then test a sketch |
| `MOE_STREAMING` | Cold experts live in host RAM and stream to the GPU | Check host RAM, explain that decode is slower |
| `OOM_REFUSAL` (exit code 3) | Nothing usable fits | Do not run anything. Offer the options in `suggestions` |

`warnings` lists risks, `commands` lists the exact steps, and `budget` shows where every MiB goes. The result is an estimate. The encoder's `--dry-run` prints the exact file size, and only a live run proves the fit.

`--list-presets`, `--list-kv-formats`, `--list-drafters`, `--list-cal-packs` and `--list-cal-methods` print the built-in tables.

## (a) Six questions to ask the user

Skip any question the user has already answered. "Use defaults" is a valid answer to all of them.

| # | Question | Default | Calculator flags |
|---|---|---|---|
| 1 | Which model, and which file do you have (BF16, Q8_0, MXFP4)? | BF16 GGUF | `--inspect-gguf`, `--inspect-config`, `--source-format` |
| 2 | Which GPU will run it, how many, and is a display connected? | one 24 GB card, display connected | `--vram`, `--gpu-count`, `--headed`, `--headless` |
| 3 | How much context per user, and how many users at once? | 256K, one user | `--ctx`, `--users` |
| 4 | Do you prefer quality or speed, and do you want speculative decoding? | quality, no drafter | `--drafter`, `--bpw`, `--target-file-gib` |
| 5 | Which language and subject matter most? | English, balanced mix | `--cal-preset`, `--calib-file`, `--workload` |
| 6 | Which GPUs can do the encoding, and how much time do you have? | one 24 GB card | `--encode-vram`, `--encode-gpu-count`, `--encode-machines` |

For a MoE model on a small card, also ask how much free host RAM there is (`--host-ram-gib`).

## (b) Starter recipes

These rows come from the calculator's built-in reference shapes, with a display connected, one user, SJ-KVaRN 4/4 and no drafter. All rows except the 8B ones use `--host-embd`. Your model will differ, so run the calculator on it.

| Card | Usable VRAM | Dense model | MoE model (35B-A3B shape) |
|---|---:|---|---|
| 8 GB | 7,168 MiB | 8B, 64K: `small35` | 128K, streaming: `--bpw 3.02`, about 8 GiB of host RAM |
| 10 GB | 9,216 MiB | 8B, 32K: `hq65`<br>27B hybrid, 32K: `--bpw 2.51` (tight) | 128K, streaming: `--bpw 3.13`, about 7 GiB of host RAM |
| 12 GB | 11,264 MiB | 8B, 64K: `hq65`<br>27B hybrid, 64K: `--bpw 3.00` (tight) | 128K, all in VRAM: `--bpw 2.43` (tight), or use `--moe-mode streaming` |
| 16 GB | 15,360 MiB | 8B, 128K: `hq65`<br>27B hybrid, 64K: `--bpw 4.25` | 128K, all in VRAM: `--bpw 3.38` (tight) |
| 24 GB | 23,552 MiB | 27B hybrid, 128K: `hq65`<br>27B hybrid, 256K: `--bpw 5.86` | 256K, all in VRAM: `--bpw 5.22` |

Without a display, usable VRAM is the card size minus 500 MiB: 7,692 / 9,740 / 11,788 / 15,884 / 24,076 MiB.

| Preset | bpw | Use it for |
|---|---:|---|
| `small35` | 3.5 | Tight cards |
| `balanced46` | 4.6 | The normal starting point |
| `agentic` | 4.6 | Tool calling and coding agents |
| `dense55` | 5.5 | More quality on a dense model |
| `hq65` | 6.5 | The highest-quality preset |

When no preset is close, use the exact `--bpw` from the calculator. `--bpw` is the average over the model trunk, the experts and the output head. The token embedding is not part of it.

## (c) Sizing rules

Usable VRAM pays for these parts, and the core weights get what is left:

```text
usable VRAM - KV cache - compute scratch - drafter - token embedding - norms and routers = core weights
```

If the bit-rate comes out too low, try these in order:

1. **Keep the token embedding in host RAM** (`--host-embd`). It frees about 0.5-1.3 GiB on the reference shapes, with little speed cost. It does nothing if the embedding is tied to the output head.
2. **Cut context you do not need.** This frees a lot on models with many full-attention layers and very little on sliding-window models.
3. **Drop or shrink the drafter.** An external DFlash-2 drafter costs more VRAM than many embeddings.
4. **Run without a display** on that GPU (`--headless`). It frees 524 MiB.
5. **Move part of the KV cache to host RAM** (`--tiered-kv`, `--kv-tier on` at run time). Long-context decode gets slower.
6. **Stream MoE experts** (`--moe-mode streaming`) instead of going below about 3 bpw.
7. **Add a GPU** or pick a smaller model.

A dense model below 2.0 bpw is refused. Between 2.0 and 3.5 bpw, test before you commit.

**MoE hot and cold experts.** In streaming mode, the often-used (hot) experts get about 4.0-4.5 bpw and stay on the GPU. The cold ones get `AIF25_V3` at 2.56 bpw, live in host RAM and are cached on the GPU as needed. `--expert-cache-target` tells the encoder to plan for this. The encoder picks the hot experts from the calibration's routing counts, and it uses two tiers only where the runtime supports them. If the non-expert weights and KV cache alone exceed VRAM, streaming cannot help.

**`--target-vram` or `--bpw`?** The encoder's own `--target-vram` reserves space for one user with SJ-KVaRN 4/4. It does not know about your drafter, extra users, other KV formats or a second GPU. The calculator does, so its commands use a preset, `--bpw` or `--target-bytes`.

**Explore in minutes, not hours.** Run `llama-amp-cal --coarse-cal`, then `llama-amp-quantize --scalar-sketch` at two or three bit-rates, and compare KLD. The calculator prints both commands as stage 0. Sketches are drafts for comparing recipes.

## (d) KV cache

| Format | Run-time flags | When |
|---|---|---|
| **SJ-KVaRN 4/4** (default) | `-ctk sjkvarn4 -ctv sjkvarn4` | Almost always |
| SJ-KVaRN 5/4 | `-ctk sjkvarn5 -ctv sjkvarn4` | More key precision for about 11% more KV memory at 256K. See the note below |
| Q8_0 | `-ctk q8_0 -ctv q8_0` | Short context, or plenty of spare VRAM |
| F16 | `-ctk f16 -ctv f16` | Reference runs |

SJ-KVaRN 4/4 is the default because it takes about half the memory of Q8_0 at long context, and that memory buys weight precision. It keeps the newest tokens in Q8_0 and seals older ones at 4 bits. That buffer has a fixed size, so below about 8K tokens Q8_0 is just as small.

> **5/4 needs runtime support.** At the time of writing, the runtime in this source tree accepts the 5/4 flags but refuses the pair when it creates the context. The calculator plans the memory for 5/4, warns, and prints a 4/4 launch command that fits in the same space. Use the 5/4 command once your build supports it.

SJ-KVaRN also needs key and value heads of equal width: 128 (with an even number of KV heads), 256 or 512. It does not support MLA models. In those cases the calculator switches to Q8_0 and says so.

The layer types matter more than the parameter count:

| Layer type | Memory grows with | Example at 256K, SJ-KVaRN 4/4 |
|---|---|---|
| Full attention | context x users | 8B with 36 full-attention layers: 10,164 MiB |
| Sliding window | window x users, then flat | 30B with 13 full and 39 window layers: 969 MiB |
| Recurrent | users only, about 2-4 MiB per layer | 27B with 16 full and 48 recurrent layers: 4,667 MiB |

So an 8B model can need ten times the KV memory of a 30B model. Always read the real layer layout.

## (e) Speculative decoding

| Choice | Weights | Extra KV | Good for |
|---|---:|---|---|
| None | 0 | none | Tight cards, simplest setup |
| Built-in MTP head or Compact Partial MoE Drafter | about 350-450 MiB, more for a large dense model | small | Default choice if the model has one |
| External DFlash-2 drafter | about 1.8-2.8 GiB | grows with context | 24 GB cards with room to spare |
| Self-draft LoRA | about 225-770 MiB | none | Models that are fully in VRAM |

**Never pair self-draft with CPU-spilled MoE.** Decode is then limited by moving experts over PCIe. LoRA self-drafting adds more expert traffic without a net speedup, and it can lower throughput.

The drafter sizes are estimates. If you know the real ones, pass `--draft-weights-mib` and `--draft-kv-mib`. Compare speed with and without the drafter on real prompts, because the VRAM it takes could have gone to weights or the expert cache.

## (f) Calibration text

**Look for a ready-made map first:** [jakeatx/AmpInteger-Plus-Calibration](https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration). A map works for every bit-rate of the same model, so you can skip stage 1.

**Calibration text packs (20 non-English presets).** Each comes as `1m` (1,048,576 tokens, the dense default) and `4m` (4,194,304 tokens, the MoE default, because rare experts need more text). All 20 packs and `SHA256SUMS.txt` are hosted at [jakeatx/AmpInteger-Plus-Calibration (`corpora/multilingual`)](https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration/tree/main/corpora/multilingual). For English-centric calibration, pass `-f <calib.txt>` directly (or omit `-f` for the built-in corpus).

| Preset | Language | Also accepted |
|---|---|---|
| `zh-hans-1m`, `zh-hans-4m` | Mandarin, Simplified Chinese | `zh`, `zh-cn`, `mandarin`, `cmn` |
| `yue-1m`, `yue-4m` | Cantonese, Traditional Chinese | `zh-yue`, `zh-hk`, `cantonese` |
| `es-1m`, `es-4m` | Spanish | `spanish` |
| `ru-1m`, `ru-4m` | Russian | `russian` |
| `ja-1m`, `ja-4m` | Japanese | `japanese`, `jp` |
| `ko-1m`, `ko-4m` | Korean | `korean`, `kr` |
| `fr-1m`, `fr-4m` | French | `french` |
| `de-1m`, `de-4m` | German | `german` |
| `it-1m`, `it-4m` | Italian | `italian` |
| `ar-1m`, `ar-4m` | Arabic | `arabic`, `arb` |

- **Recommended default English/balanced mix (`tools/amp-quant/build_balanced_cal_corpus.py`):** 35% coding / agentic / RAG, 30% Wikipedia / fiction / web / STEM prose, 20% model-native chat-template / reasoning turns (kept off the raw Pass-2 probe tail), 15% multilingual (pulled from clean 10-language packs). Built-in overlap checker verifies 0% document/n-gram overlap against E21, 7-Domain, and LiveCodeBench v6.
- **Built-in native chat-template mix in `llama-amp-cal`:** When calibrating from an external raw-text corpus on a chat-templated model, `llama-amp-cal` automatically interleaves a ~20% share of model-native chat/reasoning turns rendered via the model's own `chat_template` — capped at **262,144 tokens on dense models (1M default)** and **524,288 tokens on routed MoE models (4M default)**. Set `AMP_CAL_NO_CHAT_MIX=1` to disable. Synthetic chat docs stay off the raw `tokens` tail so Pass-2 probes always score held-out user text.
- **All 10 non-English presets:** 54% primary language, 28% coding and tools, 18% English technical text. The 54% is 16% tech and wiki, 11% STEM and math, 9% long-document RAG, 9% JSON and tool calling, 9% general prose.

```bash
llama-amp-cal -m model-bf16.gguf --cal-preset de-1m --cal-pack-dir ~/ampint_cal_packs -o model.ampcal

# Works in every build, even without --cal-preset
llama-amp-cal -m model-bf16.gguf -f ~/ampint_cal_packs/de/calib_de_1m.txt --cal-tier standard -o model.ampcal
```

Without `--cal-pack-dir`, the tools look in `AMP_CAL_PACK_DIR`, then `~/ampint_cal_packs`, then `./ampint_cal_packs`.

**Your own mix**, for example medical + German + C++:

| Share | Content | Example |
|---:|---|---|
| 50-55% | Target language and subject | German medical papers, guidelines, patient questions |
| 25-30% | Coding, tools, structured reasoning | C++ source, diffs, debugging, JSON tool calls |
| 15-20% | General text with an English anchor | English reference text and technical papers |

- Separate documents with `<|endoftext|>`. Include some documents of 16K tokens or more.
- **Keep evaluation text out.** Remove every document that overlaps your test prompts. Otherwise the score improves and the model does not.
- **Never calibrate only on chain-of-thought or benchmark text.** Calibration decides which weights matter. If it sees one style, the encoder spends its precision there and other uses get worse. A balanced corpus without heavy weighting keeps general ability.
- Use separate files for calibration, polish guard and evaluation.

### Calibration method trade-offs & starter recommendations

The calculator outputs `calibration_methods` and `recommended_calibration` so you can pick the right depth of calibration for your hardware and bit-rate without guessing:

| Method | Map size & cost | What it does | Trade-off / when to use |
|---|---|---|---|
| **Stage-1 Diagonal + Probes** (`--coarse-cal`) | ~5-200 MiB, minutes (64K tokens) | Measures per-channel importance (diagonal only) and per-tensor sensitivity probes | Great for quick initial bit allocation and `--scalar-sketch` recipe sweeps, but lacks cross-channel covariance for final trellis encoding |
| **Full Input Hessians 1M** (`.ampcal`, `--cal-tier standard`) | ~1-25 GiB, moderate (run once, reuse) | Records full input covariance (how input channels move together) so rounding error cancels across channels | Standard default for dense models and fast turnaround; can under-sample rare experts on big MoE models |
| **Full Input Hessians 4M** (`.ampcal`, `--cal-tier moe4m`) | ~5-45 GiB, ~4x 1M pass (run once, reuse) | Gives rare MoE experts 4x more tokens for reliable routing counts and input covariance | Default for large MoE and flagship models (`llama-amp-quantize` auto-selects `moe4m` = 4M cal / 1M YAQA for routed MoE unless `--cal-tier`, `--cal-tokens`, or `--yaqa-tokens` is set; standalone `llama-amp-cal` still takes `--cal-tier moe4m`); unnecessary overhead for small dense models |
| **Two-Sided Output Curvature** (`.ampyaqa`, `--yaqa`) | Extra cal-class VRAM & time | Adds output-side sensitivity (which weights move next-token predictions most) on top of input Hessians | Biggest quality jump on tight 2-5 bit dense and MoE quants; required for release-eligible builds |
| **Full-Depth KL Quality Polish** (`llama-kl-polish` / `--kl-polish`) | 0 extra bytes in GGUF; runs on 1x 24 GB GPU | Fine-tunes 1D norms and existing FP16 row scales directly against teacher outputs with monotonic validation rollback | **Always score the unpolished encode first** on held-out text; keep polish only if held-out KLD improves |

**Starting recommendations by model size and hardware:**

| Model size | Typical calibration hardware | Recommended starting recipe |
|---|---|---|
| **3B-14B dense** | 1x RTX 3090 (24 GB; BF16 up to ~10B, Q8_0 copy for 12B-14B) | Full 1M `.ampcal` (full double-sided Hessian + 20% native chat mix up to 262K) + `--yaqa` + balanced 35/30/20/15 corpus + score unpolished first -> KL polish |
| **27B-35B dense or MoE** | 2x RTX 3090 (Q8_0 copy + `--allow-cross-precision-cal`) or 1x 48-80 GB GPU (BF16) | Dense: 1M `.ampcal` + `--yaqa` (20% chat up to 262K); MoE: 4M `.ampcal` + shared full-A `--yaqa` (20% chat up to 524K) + balanced 35/30/20/15 corpus + score unpolished first -> KL polish; encode across 1-4x RTX 3090 |
| **70B-95B+ MoE** | 1-2x 80-96 GB GPU or 4-6x RTX 3090 (Q8_0 copy; routed experts must stay in VRAM) | Reuse a published Hugging Face map first if available; otherwise full 4M `.ampcal` + shared full-A `--yaqa` (20% chat up to 524K) + balanced 35/30/20/15 corpus + score unpolished first -> KL polish; encode on multi-3090 (`--gpus`) |

## (g) Encode in three stages

Run the commands the calculator prints. This section explains them.

### Stage 1: calibrate

This is the step that needs VRAM, because it runs the whole model. Do it once and reuse the `.ampcal` file.

- **Large GPU, or 2-4 RTX 3090s:** calibrate from the BF16 file.
- **BF16 does not fit:** calibrate from a Q8_0 copy, which needs about half the VRAM. Encode from BF16 and add `--allow-cross-precision-cal`.
- **MoE:** the routed experts must be in VRAM during calibration.
- Checkpoints are on by default. If the run stops, start the same command again and it resumes.

### Stage 2: encode an unpolished draft

This step needs compute, not memory: about 0.5-4 GiB of VRAM per card. RTX 3090s are a good fit, and more cards make it faster.

- **One machine:** `--gpus 0,1,2,3` or `--auto-multi-gpu` starts one worker per card and merges the result.
- **Several machines:** `--shard-worker M R`, where `M` is the total number of GPUs and `R` is a different number from 0 to `M-1` on each. Give each worker its own `--work-dir`, copy the contents into one, then run a normal pass to assemble. With YAQA, all workers need the same `--yaqa-file`. Set `--encode-machines` in the calculator to get the full command list.
- `--gpus`, `--auto-multi-gpu` and the `--cal-preset` flags need an encoder build that includes them. Check `llama-amp-quantize --help`.

The draft uses `--yaqa --no-kl-polish --draft-encode --keep-work`. `--keep-work` saves the encoded pieces for the release pass.

### Stage 3: score, polish, release

1. **Score the unpolished draft first.** Without this number you cannot tell whether polish helped.
2. **Polish a copy.** `llama-kl-polish` edits the file in place. Give it `--guard-text` with text that is in no other file, and `--calib-chat` if you have chat or tool-call traces. It streams weights and stays under `--vram-cap-gib 20.0`.
3. **Score the copy.** Continue with polish only if the held-out KLD improves.
4. **Run the release pass.** A file made with `--draft-encode` can never pass `--check-release`, even after polishing. Run the same encode again with `--yaqa --kl-polish`, without the draft flags, and with the same `--work-dir`. It reuses the finished pieces, so most of the time goes to the polish.

If polish does not help, you can still use the unpolished file, but it stays marked as a draft.

## (h) Checks before you call it done

All four are required.

1. **Release check.** Exit code 0 means the full pipeline ran and the file is not a draft.

   ```bash
   llama-amp-quantize --check-release model-ampint.gguf
   ```

2. **Quality against the original.** Score the unpolished and the final file on held-out coding, agentic, RAG and general or target-language text.

   ```bash
   llama-perplexity -m model-bf16.gguf -f eval.txt --kl-divergence-base base.kld
   llama-perplexity -m model-ampint.gguf -f eval.txt --kl-divergence-base base.kld --kl-divergence
   ```

   Report KLD to 2 significant figures and top-1 agreement to 0.1%. Describe changes as % error reduction. If a result looks surprisingly good, look for overlap between the evaluation and calibration text first.

3. **Memory at full context.** Start the server on the target GPU, fill the context to its target length and watch `nvidia-smi`. Peak memory must stay at or below the usable VRAM. The GPU should be busy during prefill, and no layers should land in host RAM that the plan did not put there.

4. **A real conversation.** Hold several turns. Replies must stop on their own, formatting and tool calls must be valid, and the target language must read naturally.

Tell the user what you ran, what it showed and what you skipped.
