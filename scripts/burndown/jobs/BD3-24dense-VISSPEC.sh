#!/bin/bash
# TESTQ row BD3-24dense-VISSPEC (BL:VISSPEC-DRAFT; BURNDOWN-TESTS 12-21): draft on image turns, LLAMA_VISSPEC_DRAFT unset (A: drafter off on media prompts) vs 1 (B).
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf /mnt/data/inkvis/fixtures/chart.png
# EST_GPUH: 0.3  TIMEOUT_S: 3000  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data): 27B 24dense + mmproj F16, one image (inkvis chart.png) + prompts/visspec_prompt.txt (long report), temp 1, up to 5,200 tokens,
#   seeds 1,2, visits A B B A, 3090 300 W. ENGAGE 'VISSPEC-DRAFT engaged' in every B log, none in A. Mechanism named (the MTP drafter runs on image
#   turns at all; A decodes without it, ref image turn 38.83 tok/s in V08 gate 10), so the suspect bound is raised to 150% and decode range 15..170.
#   Peak card <= 23,552 MiB both arms. GAIN (both seeds > 1%) -> greedy identity row on an image turn (the verify law must hold) then default-on ask;
#   B decode below A = FAIL (drafting must never lose on image turns). A reply under 5,120 tokens is printed as NOTE (an image report may end early).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha
srvab TAG=BD3-24dense-VISSPEC OUT=$OUTB/BD3-24dense-VISSPEC MODE=speed BIN=$BIN MODEL=$Q27 \
  ARGS="--preset 24dense --mmproj /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf -lv 4" IMG=/mnt/data/inkvis/fixtures/chart.png \
  PROMPT=$W/prompts/visspec_prompt.txt SEEDS=1,2 VISITS='A B B A' DEC_RANGE=15,170 SUSPECT_PCT=150 \
  AENV_A='LLAMA_DSPINE_DEFAULT=0' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_VISSPEC_DRAFT=1' ENGAGE_B='VISSPEC-DRAFT engaged' SHOW='VISSPEC|mmproj'
