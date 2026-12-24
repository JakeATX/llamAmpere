#!/bin/bash
# TESTQ row BD3-24dense-VISSPEC-2U (VISSPEC default on, int/v093-surge 5d89788e9; 12-22): 27B, 2 users each sending an image at the same time.
# NEEDS: /home/jakek/v093surge/build-int2/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf
# EST_GPUH: 0.05  TIMEOUT_S: 1500  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data; vis_users.py): no flag set. 2 image rounds (2 user(s), a different image each, greedy, up to 3,000 tokens), then a text turn. PASS = all
#   replies arrive and state the known fact (7 circles / prints 12 / the headline), every reply has accepted drafts, 'VISSPEC-DRAFT engaged' for every
#   image request in every slot, no NaN / assert / CUDA error, peak <= 23,552 MiB. MUTED = all correct but the server kept the drafter off on images (old behaviour). FAIL = otherwise. Not a speed test.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; BIN=${BIN2:-/home/jakek/v093surge/build-int2/bin}; WANT_SHA=5d89788e9; bd_sha
for f in /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
exec env TAG=BD3-24dense-VISSPEC-2U OUT=$OUTB/BD3-24dense-VISSPEC-2U BIN=$BIN USERS=2 MODEL=/home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf ARGS="--preset 24dense --mmproj /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf -np 2 -lv 4" $PY $W/vis_users.py
