#!/bin/bash
# TESTQ row BD3-24dense-VISSPEC-100K (BL:VISSPEC-DRAFT; 12-22): one image turn after ~96K tokens of text, drafter off (A, today) vs on (B, LLAMA_VISSPEC_DRAFT=1).
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf /mnt/data/inkvis/fixtures/chart.png /mnt/data/inkvis/fixtures/photo.jpg /mnt/data/surge/wq/freshprof/fresh/docs.txt /mnt/data/surge/wq/freshprof/fresh/code.txt
# EST_GPUH: 0.45 (0.55 with a replaced seed)  TIMEOUT_S: 3600  KIND: G-SCR  RAM_GIB: 20
# SETUP: message = text (96,000 tokens, fresh2 docs or code), then the image, then the image task. chart.png + docs, photo.jpg + code (photo was the
#   weakest image at ~600 tokens: +98.8%). 2 seeds per image, order A B B A, temp 1, 5,200 tokens, one user, no prompt cache between seeds.
# PROBE FIRST (B, 16 tokens, untimed): used cells per cache (LLAMA_KV_CACHE_DEBUG=1) show whether the drafter's KV holds all text rows. In the code
#   it should: the MTP head skips only image batches (common/speculative.cpp process_range) and prompt skipping (LLAMA_MTP_PROMPT_KEEP) is off.
# RULE (written before data; pair6.py visdeep): PASS = 4/4 pairs faster in decode and in turn time (prefill + 5,200 tokens), prefill loss <= 10%,
#   KVCOVER YES. FAIL = mean decode or turn time worse. HOLD = otherwise (KVCOVER NO or UNKNOWN, or a larger prefill loss).
#   Prefill is expected to drop a little: B runs the MTP head over the text, A does not. Peak > 23,552 MiB = INVALID. Prompt must be 90-104K tokens.
#   Suspect row (short, repeats itself, copies > 30%, acceptance > 0.85, decode outside 15..130) = seed replaced in BOTH arms, at most 1.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; F=/mnt/data/inkvis/fixtures; T=/mnt/data/surge/wq/freshprof/fresh
MP=/mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf; O=$OUTB/BD3-24dense-VISSPEC-100K; D=LLAMA_DSPINE_DEFAULT=0; mkdir -p $O
for f in $MP $F/{chart.png,photo.jpg} $T/{docs,code}.txt $W/prompts/{visspec,visphoto}_prompt.txt; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
export CTX_TOK=96000
srvab TAG=BD3-24dense-VISSPEC-100K-probe OUT=$O/probe MODE=boot VISITS=B NTOK=16 BIN=$BIN MODEL=$Q27 WANT_SHA=$WANT_SHA ARGS="--preset 24dense --mmproj $MP -lv 5" \
  IMG=$F/chart.png CTX_FILE=$T/docs.txt PROMPT=$W/prompts/visspec_prompt.txt BOOT_MSG='What does this image show? Answer in one sentence.' \
  AENV_B="$D LLAMA_VISSPEC_DRAFT=1 LLAMA_KV_CACHE_DEBUG=1" ENGAGE_B='VISSPEC-DRAFT engaged' > $O/probe.log 2>&1
sed 's/^VERDICT/INNER/' $O/probe.log | cut -c1-300
if [ "${DRY:-0}" != 1 ]; then
  grep -q '^VERDICT PASS' $O/probe.log || { echo "VERDICT INVALID probe: $(grep '^VERDICT' $O/probe.log | tail -1 | cut -c9-200)"; exit 0; }
  k=$($PY $W/kv_cover.py $O/probe/v1.B 2>&1); echo "$k"; KV=$(echo "$k" | sed -n 's/^KVCOVER //p'); gzip -f $O/probe/v1.B/server.log
fi
exec env TAG=BD3-24dense-VISSPEC-100K OUT=$O BIN=$BIN WANT_SHA=$WANT_SHA MODEL=$Q27 ARGS="--preset 24dense --mmproj $MP -lv 4" KVCOVER=${KV:-UNKNOWN} NPROMPT=90000,104000 DEC_OK=15,130 \
  COMBOS="chart:$F/chart.png:$W/prompts/visspec_prompt.txt:$T/docs.txt,photo:$F/photo.jpg:$W/prompts/visphoto_prompt.txt:$T/code.txt" \
  AENV_A=$D AENV_B="$D LLAMA_VISSPEC_DRAFT=1" ENGAGE_B='VISSPEC-DRAFT engaged' $PY $W/pair6.py visdeep
