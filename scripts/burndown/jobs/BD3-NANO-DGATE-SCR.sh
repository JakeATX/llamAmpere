#!/bin/bash
# TESTQ row BD3-NANO-DGATE-SCR (BL:MEGAK3-DGATE; BURNDOWN-TESTS 12-21): Nano 1 user ~100K speed screen, DGATE off (A) vs g7sd (B). Only after BD3-NANO-DGATE-IDENT = IDENTICAL.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/nanobest/s100.txt
# EST_GPUH: 0.6  TIMEOUT_S: 4800  KIND: G-SCR  RAM_GIB: 48
# RULE (written before data): visits A B B A, seeds 1,2 per visit, s100 (~100K tokens, chat template), temp 1, 5,200-token reply, cache_prompt off.
#   ENGAGE as the IDENT row. Plausible decode on the Taichi 3090 300 W with the 3.4 stand-in: 35..120 tok/s (ref box 3.4 plain ~56-64 at 100K);
#   outside, copy8 > 0.30 or |delta| > 10% = INVALID-SUSPECT (raw rows first). GAIN = B > A by > 1% on both seeds -> 6-seed gate row;
#   FLAT / LOSS -> keep off, MEASURED with the numbers (second look before any MEASURED-NEGATIVE).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; bd_ram 48
srvab TAG=BD3-NANO-DGATE-SCR OUT=$OUTB/BD3-NANO-DGATE-SCR MODE=speed BIN=$BIN MODEL=$NANO ARGS="$NANOARGS -np 1 -c 104448" PROMPT=$S100 \
  SEEDS=1,2 VISITS='A B B A' DEC_RANGE=35,120 AENV_A='' AENV_B='LLAMA_SPEC_DGATE=g7sd' ENGAGE_B='spec: LLAMA_SPEC_DGATE enabled' SHOW='dgate_stops'
