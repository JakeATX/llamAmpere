#!/bin/bash
# TESTQ row BD3-NANO-DGATE-6S (BL:MEGAK3-DGATE; run 2, restaged 12-22): Nano, one user, ~90-96K prompts, DGATE off (A) vs LLAMA_SPEC_DGATE=g7sd (B).
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/wq/freshprof/fresh/code.txt /mnt/data/surge/wq/freshprof/fresh/docs.txt
# EST_GPUH: 0.6 (0.8 with 2 replaced seeds)  TIMEOUT_S: 5400  KIND: G-SCR  RAM_GIB: 48
# BLOCKED until build-int is a build of int/v093-surge WITH int/v0921-rc (921cc89fe) merged: it stops before any boot otherwise. DGATE g7sd exists only
#   in v093-surge, the native CPU expert split only in v0921-rc.
# RUN 1 (12-22 01:29Z) +7.9% NOT ACCEPTED: arm A 72-78 tok/s vs ~100 for v0.9.2.1 on this card, and A slowed 26.9 -> 30.3 ms/round inside the code block.
# CONFIG (_common.sh NANOSHIP = nanoprof/T.sh): 512K context, 4% cache prior, CPU split, 48K Q4_0 draft head, SMQA, top_k 20 / top_p 0.95 / temp 1.
#   Both arms must log the CPU split, the prior and the draft head, or the row is INVALID.
# SETUP: 6 seeds, one boot per row, 1,500 untimed tokens first (fills the expert cache), then 5,120+ timed tokens. Order: code AB, docs BA, docs AB,
#   code BA, code AB, docs BA, so drift hits both arms and both prompt types.
# RULE (written before data; pair6.py dgate), on tok/s only: GAIN = 95% CI of the paired change above 0 and both types faster on average.
#   LOSS = CI below 0. UNRESOLVED = CI holds 0 (not a negative). |mean| > 10% = INVALID-SUSPECT. A mean outside 85..125 tok/s = INVALID-BASELINE.
#   A's ms/round spreads > 10% within one prompt type = HOLD-DRIFT (run 1 code block: 12.9%). tok/round and ms/round are printed, no gate.
#   Suspect row (< 5,120 tokens, repeats itself, copies > 30%, decode outside 60..140, prompt outside 85-104K) = seed replaced in BOTH arms, at most 2.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; [ "${DRY:-0}" = 1 ] || { bd_ship 921cc89fe 8ad4bc9a8; bd_ram 48; }; T=/mnt/data/surge/wq/freshprof/fresh
for f in $NANO $T/{code,docs}.txt $W/prompts/deep_{code,docs}_prompt.txt; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
exec env TAG=BD3-NANO-DGATE-6S OUT=$OUTB/BD3-NANO-DGATE-6S-run2 BIN=$BIN WANT_SHA=$WANT_SHA MODEL=$NANO ARGS="$NANOSHIP -np 1 -c 524288" ALT=1 WARM_TOK=1500 FOLLOW=1 \
  REQ_EXTRA='{"top_k":20,"top_p":0.95,"min_p":0.0}' NPROMPT=85000,104000 DEC_OK=60,140 A_DEC=85,125 \
  COMBOS="code:-:$W/prompts/deep_code_prompt.txt:$T/code.txt,docs:-:$W/prompts/deep_docs_prompt.txt:$T/docs.txt" \
  REQUIRE='(?s)\A(?=.*llama_moe_og_cpu_split: ENGAGED)(?=.*\[CACHE-PRIOR\] ENGAGED)(?=.*compact draft head: type q4_0, n_sel 49152)' \
  AENV_A="$NANOSHIP_ENV" AENV_B="$NANOSHIP_ENV LLAMA_SPEC_DGATE=g7sd" ENGAGE_B='spec: LLAMA_SPEC_DGATE enabled' SHOW='dgate_stops|round cost by draft width' $PY $W/pair6.py dgate
