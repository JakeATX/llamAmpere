#!/bin/bash
# TESTQ row MTPQ4-27B-SCR (BL:MEGAK3-MTPQ4; restaged 12-22 with real tasks): 27B 24dense, MTP block matrices re-quantized to Q4_0 at load (B, LLAMA_MTP_Q4=1) vs file types (A).
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/surge/wq/freshprof/fresh/code.txt /mnt/data/surge/wq/freshprof/fresh/docs.txt
# EST_GPUH: 0.35 (0.45 with a replaced seed)  TIMEOUT_S: 3600  KIND: G-SCR  RAM_GIB: 20
# SETUP: ~96K tokens of code or docs + a long writing task, 2 types x 2 seeds in both arms, order A B B A, temp 1, 5,120+ tokens. (The first version used
#   s100.txt, which holds no task, and ran the same 2 seeds twice per arm; 4 different seeds cost the same.)
# RULE (written before data; pair6.py mtpq4): PASS = mean acceptance not more than 1 point lower and mean decode not lower -> 6-seed gate next.
#   LOSS = proven slower (95% CI) or proven more than 1 point lower acceptance. UNRESOLVED = otherwise. |mean| > 10% = INVALID-SUSPECT.
#   Expected from bytes: block 282.3 -> 227.9 MiB per draft step, about +1..+2% at most, VRAM about -54 MiB. Acceptance moves several points per seed
#   on its own, so 4 pairs can only show a large loss: PASS here means "worth the gate", not "no loss".
#   Suspect row (short, repeats itself, copies > 30%, acceptance > 0.85, decode outside 70..135) = seed replaced in BOTH arms, at most 1.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; T=/mnt/data/surge/wq/freshprof/fresh
for f in $T/{code,docs}.txt $W/prompts/deep_{code,docs}_prompt.txt; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
exec env TAG=MTPQ4-27B-SCR OUT=$OUTB/MTPQ4-27B-SCR BIN=$BIN WANT_SHA=$WANT_SHA MODEL=$Q27 ARGS="--preset 24dense -lv 4" FOLLOW=1 CTX_TOK=96000 NPROMPT=90000,104000 DEC_OK=70,135 \
  COMBOS="code:-:$W/prompts/deep_code_prompt.txt:$T/code.txt,docs:-:$W/prompts/deep_docs_prompt.txt:$T/docs.txt" \
  AENV_A='LLAMA_DSPINE_DEFAULT=0' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_MTP_Q4=1' ENGAGE_B='\[MTPQ4\] LLAMA_MTP_Q4: [0-9]+ MTP block matrices' SHOW='MTPQ4|CUDA0 model buffer' $PY $W/pair6.py mtpq4
