#!/bin/bash
# TESTQ row MTPQ4-27B-SCR (backlog MEGAK3-MTPQ4): MTP block matrices re-quantized to Q4_0 at load, draft only (LLAMA_MTP_Q4=1, default off).
# 27B P76 24dense one slot, MTP drafter (the default), A = defaults, B = LLAMA_MTP_Q4=1, same bin. Chat, temp 1, s100 (~100K fill), 5,200 tok.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/surge/nanobest/s100.txt
# EST_GPUH: 0.3  TIMEOUT_S: 2700  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data): visits A B B A, seeds 1,2 (screen, not a gate). ENGAGE: '[MTPQ4] LLAMA_MTP_Q4: 8 MTP block matrices' in every B log
#   (P76 blk.64: attn_q/k/v/output, ffn_gate/up/down, nextn.eh_proj; any count >= 1 engages), never in A.
#   PASS = mean draft acceptance B >= A - 0.01 (1 point) AND decode GAIN or FLAT; ACC-DROP or LOSS = MEASURED-NEGATIVE (re-test: imatrix-free
#   Q4_K / IQ4_NL instead of Q4_0). Expected from bytes: MTP block 282.3 -> 227.9 MiB per draft step (-54.4 MiB, -19%), estimated
#   -0.3 .. -0.5 ms per round (3..7 draft steps) = +1 .. +2% decode at most; |delta| > 10% = INVALID-SUSPECT. Also report VRAM (peak) A vs B.
source /home/jakek/v093surge/wt-mtpq4/scripts/burndown/jobs/_common.sh; BIN=${MTPQ4_BIN:-/home/jakek/v093surge/build-int/bin}; WANT_SHA=${MTPQ4_SHA:?set MTPQ4_SHA to the int commit with feat/v093s-mtpq4}; bd_sha
srvab TAG=MTPQ4-27B-SCR OUT=$OUTB/MTPQ4-27B-SCR MODE=speed VISITS='A B B A' SEEDS=1,2 BIN=$BIN MODEL=$Q27 ARGS="--preset 24dense -lv 4" PROMPT=$S100 \
  DEC_RANGE=60,140 ACC_TOL=0.01 AENV_A='' AENV_B='LLAMA_MTP_Q4=1' ENGAGE_B='\[MTPQ4\] LLAMA_MTP_Q4: [0-9]+ MTP block matrices' SHOW='MTPQ4|CUDA0 model buffer'
