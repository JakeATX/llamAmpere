#!/bin/bash
# TESTQ row BD3-24dense-VISSPEC-6S (BL:VISSPEC-DRAFT; 12-22): 6 paired seeds, drafter off (A, today) vs on (B, LLAMA_VISSPEC_DRAFT=1) on image turns.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf /mnt/data/inkvis/fixtures/chart.png /mnt/data/inkvis/fixtures/code.png /mnt/data/inkvis/fixtures/photo.jpg
# EST_GPUH: 0.35 (0.5 with 2 replaced seeds)  TIMEOUT_S: 3600  KIND: G-SCR  RAM_GIB: 20
# SETUP: 3 images, each with its own prompt, 2 seeds each: chart (report), code (library + tests), photo (guidebook chapter). Order A B B A A B.
#   Chat, temp 1, 5,200 tokens, one user, short context (~600 tokens), so this is image-turn speed, not the 100K headline.
# RULE (written before data; pair6.py): PASS = the 95% CI of the paired decode gain is above +1%, >= 5/6 pairs faster and no image slower on average.
#   FAIL = mean or any image below 0. HOLD = otherwise. Suspect row (< 5,120 tokens, > 15% repeated 8-word runs, acceptance > 0.85, decode outside
#   15..170) = that seed is run again in BOTH arms with a new seed; more than 2 = INVALID-SUSPECT. Peak <= 23,552 MiB.
#   Seen in the 2-seed screen: 40.8 vs 99.3 tok/s (3090 300 W, chart only), acceptance 0.38, below the usual 0.55-0.75: report acceptance per image.
#   PASS here plus IDENTICAL / ROUNDING-CLASS in BD3-24dense-VISSPEC-IDENT = default-on ask.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; F=/mnt/data/inkvis/fixtures; P=$W/prompts
for f in $F/{chart.png,code.png,photo.jpg} $P/{visspec,viscode,visphoto}_prompt.txt; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
exec env TAG=BD3-24dense-VISSPEC-6S OUT=$OUTB/BD3-24dense-VISSPEC-6S BIN=$BIN WANT_SHA=$WANT_SHA MODEL=$Q27 \
  ARGS="--preset 24dense --mmproj /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf -lv 4" \
  COMBOS="chart:$F/chart.png:$P/visspec_prompt.txt,code:$F/code.png:$P/viscode_prompt.txt,photo:$F/photo.jpg:$P/visphoto_prompt.txt" \
  AENV_A='LLAMA_DSPINE_DEFAULT=0' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_VISSPEC_DRAFT=1' ENGAGE_B='VISSPEC-DRAFT engaged' $PY $W/pair6.py vis
