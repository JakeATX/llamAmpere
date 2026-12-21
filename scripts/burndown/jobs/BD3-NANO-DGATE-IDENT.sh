#!/bin/bash
# TESTQ row BD3-NANO-DGATE-IDENT (BL:MEGAK3-DGATE; BURNDOWN-TESTS 12-21): Nano greedy identity, LLAMA_SPEC_DGATE unset (A) vs g7sd (B), same bin.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/nanobest/s32.txt
# EST_GPUH: 0.15  TIMEOUT_S: 2400  KIND: G-SCR  RAM_GIB: 48
# RULE (written before data): visits A1 B A2, cells = s32 (~32K-token prefill, 256 greedy tokens) + a fixed short chat, temp 0 top_k 1.
#   ENGAGE: 'spec: LLAMA_SPEC_DGATE enabled' in every B server log, in no A log (the dgate_stops stats line is echoed if printed).
#   IDENTICAL = PASS (the gate only stops drafting early; the verify law is unchanged) -> run BD3-NANO-DGATE-SCR.
#   IDENT-DIFFER = not a FAIL: next is a KLD row (lossless only at KLD delta < 0.0001). INVALID-NONDET (A1 != A2) = fix the test.
# RUN 1 (12-21 23:24Z) INVALID SMOKEFAIL HTTP 400 = harness: n_parallel auto split -c 40960 into 4 slots x 10,240 and the s32 turn is 30,739 tokens ("exceeds the available context size"). Fixed: -np 1 (one user, the whole 40,960).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; bd_ram 48
srvab TAG=BD3-NANO-DGATE-IDENT OUT=$OUTB/BD3-NANO-DGATE-IDENT MODE=greedy BIN=$BIN MODEL=$NANO ARGS="$NANOARGS -np 1 -c 40960" PROMPT=$S32 \
  AENV_A='' AENV_B='LLAMA_SPEC_DGATE=g7sd' ENGAGE_B='spec: LLAMA_SPEC_DGATE enabled' SHOW='dgate_stops|draft acceptance'
