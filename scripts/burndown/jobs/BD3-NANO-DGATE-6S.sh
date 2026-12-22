#!/bin/bash
# TESTQ row BD3-NANO-DGATE-6S (BL:MEGAK3-DGATE; 12-22): Nano, one user, ~90-96K prompts, DGATE off (A) vs LLAMA_SPEC_DGATE=g7sd (B), 6 paired seeds.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/wq/freshprof/fresh/code.txt /mnt/data/surge/wq/freshprof/fresh/docs.txt
# EST_GPUH: 0.5 (0.65 with 2 replaced seeds)  TIMEOUT_S: 4800  KIND: G-SCR  RAM_GIB: 48
# WHY NOT s100: s100.txt is cut off in the middle of code and holds no task. In the 2-seed screen (+3.07%) Nano only asked what to do with it, so the
#   replies were 305-888 tokens, not 5,120. That screen is not usable as evidence. Here: fresh2 code (~95.7K Nano tokens) and docs (~90.4K), each with
#   a long writing task; a reply that stops early gets "go on" turns until 5,120 tokens (tok/s = all tokens / all decode time).
# SETUP: 2 prompt types x 3 seeds in BOTH arms, order A B B A, temp 1.
# RULE (written before data; pair6.py dgate), on tok/s only: GAIN = 95% CI of the paired change above 0 and both types faster on average.
#   LOSS = CI below 0. UNRESOLVED = CI holds 0 (not a negative). |mean| > 10% = INVALID-SUSPECT. tok/round and ms/round are printed apart, no gate:
#   DGATE drafts fewer tokens, so both should fall; it wins only if ms/round falls more. Acceptance rises by design and is not a result.
#   Suspect row (< 5,120 tokens, repeats itself, copies > 30%, decode outside 35..120, prompt outside 85-104K) = seed replaced in BOTH arms, at most 2.
#   GAIN = default-on ask. IDENT row: rounding-class (WIDTHCTL 12-22).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; [ "${DRY:-0}" = 1 ] || bd_ram 48; T=/mnt/data/surge/wq/freshprof/fresh
for f in $NANO $T/{code,docs}.txt $W/prompts/deep_{code,docs}_prompt.txt; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
exec env TAG=BD3-NANO-DGATE-6S OUT=$OUTB/BD3-NANO-DGATE-6S BIN=$BIN WANT_SHA=$WANT_SHA MODEL=$NANO ARGS="$NANOARGS -np 1 -c 114688" FOLLOW=1 NPROMPT=85000,104000 DEC_OK=35,120 \
  COMBOS="code:-:$W/prompts/deep_code_prompt.txt:$T/code.txt,docs:-:$W/prompts/deep_docs_prompt.txt:$T/docs.txt" \
  AENV_A='' AENV_B='LLAMA_SPEC_DGATE=g7sd' ENGAGE_B='spec: LLAMA_SPEC_DGATE enabled' SHOW='dgate_stops|round cost by draft width' $PY $W/pair6.py dgate
