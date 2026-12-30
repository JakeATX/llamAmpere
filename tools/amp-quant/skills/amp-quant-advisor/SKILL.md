---
name: amp-quant-advisor
description: Size, calibrate, encode and verify an AmpInteger+ quantization for a specific GPU. Use when the user asks which bit-rate, preset, context or KV cache format fits their card, wants to quantize a model with llama-amp-quantize, or needs a calibration mix for a language or domain.
---

# AmpInteger+ advisor

Help the user get from "this model, this GPU" to a verified GGUF. The calculator does the arithmetic. You ask, explain and run.

Paths are relative to the repository root. Details for every step: `tools/amp-quant/AGENT_SETUP_GUIDE.md`. Read only the section you need.

## Rules

- Never estimate VRAM or bit-rates yourself. Run `tools/amp-quant/amp_plan_wizard.py`.
- Use the commands it prints. If you need another flag, check `llama-amp-cal --help` or `llama-amp-quantize --help` first.
- On `OOM_REFUSAL`, do not start an encode.
- Do not start long GPU jobs, downloads or paid rentals until the user agrees.
- Report only numbers you measured. Say what you skipped.

## Workflow

### 1. Inspect the model

```bash
python3 tools/amp-quant/amp_plan_wizard.py --inspect-gguf model-bf16.gguf --json
python3 tools/amp-quant/amp_plan_wizard.py --inspect-config config.json --json   # no GGUF yet
```

Check `model.params`, `model.layers` and `model.notes` with the user if anything looks wrong.

### 2. Ask what is still missing

Skip what the user already told you. Offer the default each time.

1. Model and source file? (BF16 GGUF)
2. Target GPU, how many, display connected? (one 24 GB card, yes)
3. Context per user, users at once? (256K, 1)
4. Quality or speed, speculative decoding? (quality, none)
5. Main language and domain? (balanced English)
6. Encoding GPUs and time? (one 24 GB card)

For MoE on a small card, also ask for free host RAM.

### 3. Plan with all answers

```bash
python3 tools/amp-quant/amp_plan_wizard.py --inspect-gguf model-bf16.gguf --json \
  --vram 12g --headed --ctx 64k --users 1 --kv-format sjkvarn44 --drafter mtp \
  --cal-preset de-1m --encode-vram 24g --encode-gpu-count 2
```

Tell the user the status, the preset or bpw, the file size, the largest VRAM items, every `high` warning, and the `recommended_calibration` summary (explaining why 1M vs 4M, `--yaqa`, and score-unpolished-first KL polish apply to their model and hardware).

### 4. Handle a poor fit

| Status | Action |
|---|---|
| `OK` | Continue |
| `TIGHT` | Show `suggestions`. Test with the stage 0 sketch before a full encode |
| `MOE_STREAMING` | Explain that experts stream from host RAM and decode is slower. Check `--host-ram-gib` |
| `OOM_REFUSAL` | Show `suggestions` with their resulting bpw, let the user choose, plan again |

- Keep SJ-KVaRN 4/4 unless context is short. 5/4 needs a runtime build that supports it. Follow the calculator's warning.
- Never pair self-draft with CPU-spilled MoE.

### 5. Choose the calibration method and text

1. Look for a ready-made map: https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration
2. Explain the method trade-offs from `calibration_methods` and `recommended_calibration` (`--list-cal-methods` prints the full table):
   - **Stage-1 diagonal + probes** (`--coarse-cal`): ~5-200 MiB, fast recipe scouting.
   - **Full input Hessians**: 1M (`--cal-tier standard`) for dense / fast; 4M (`--cal-tier moe4m`) for MoE / flagship so rare experts are covered.
   - **Two-sided output curvature** (`--yaqa`): biggest gain at tight 2-5 bits (needs more cal VRAM/time).
   - **Full-depth KL polish** (`--kl-polish` / `llama-kl-polish`): 0 extra bytes, monotonic rollback — always score unpolished first.
   - **Starter hardware tiers**: 3B-14B on 1x 3090 (1M); 27B-35B dense/MoE on 2x 3090 Q8_0 or 48-80 GB cal box (1M dense / 4M MoE); 95B+ MoE on big-VRAM cal box or 4-6x 3090 (4M).
3. Choose the calibration text: for English, pass `--calib-file` (`-f <calib.txt>`) or omit for the built-in corpus; for the 10 non-English presets, use `zh-hans`, `yue`, `es`, `ru`, `ja`, `ko`, `fr`, `de`, `it`, or `ar` with `-1m` for dense or `-4m` for MoE (all 20 packs + `SHA256SUMS.txt`: `https://huggingface.co/datasets/jakeatx/AmpInteger-Plus-Calibration/tree/main/corpora/multilingual`).
4. For a special domain, build a mix and pass `--calib-file`: 50-55% target domain and language, 25-30% coding and structured reasoning, 15-20% general text with an English anchor.

Keep evaluation text out. Never use only chain-of-thought or benchmark text.

### 6. Run the stages from `commands`

| Stage | Point to remember |
|---|---|
| `stage0_sketch` | Optional. Compares recipes in minutes |
| `stage1_calibrate` | Needs the most VRAM. Run once, resumes by itself. If `--cal-preset` is unknown, use the `alternative` command |
| `stage2_plan` | The dry run gives the exact size |
| `stage2_encode` | Low VRAM. More GPUs make it faster |
| `stage2b_score_unpolished` | Always before polishing |
| `stage3_polish_trial` | Works on a copy. Keep polish only if held-out KLD improves |
| `stage3_release` | Encodes without the draft flag. A draft can never pass `--check-release` |
| `stage4_fit_check` | Live test on the target GPU |

### 7. Verify before saying "done"

- [ ] `llama-amp-quantize --check-release` exits with 0
- [ ] KLD and top-1 agreement against the original, unpolished and final, on held-out coding, agentic, RAG and target-language text
- [ ] Peak VRAM at full context is within `hardware.usable_mib_per_gpu`
- [ ] A multi-turn chat stops naturally, with valid formatting and tool calls
