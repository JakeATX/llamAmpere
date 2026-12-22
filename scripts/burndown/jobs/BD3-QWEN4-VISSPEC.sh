#!/bin/bash
# TESTQ row BD3-QWEN4-VISSPEC (VISSPEC default on, int/v093-surge 5d89788e9; 12-22): Qwen4-35B-A3B (M-RoPE, its own drafter), one user.
# NEEDS: /home/jakek/v093surge/build-int2/bin/llama-server /home/jakek/models/qwen4-35b-a3b/hq/Qwen4-35B-A3B-24gb_hq.gguf /mnt/data/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf /mnt/data/models/qwen4-35b-a3b/qwen4_ple_iq4_nl.gguf
# EST_GPUH: 0.05  TIMEOUT_S: 1500  KIND: G-SCR  RAM_GIB: 24
# RULE (written before data; vis_users.py): no flag set. 2 image rounds (1 user(s), a different image each, greedy, up to 3,000 tokens), then a text turn. PASS = all
#   replies arrive and state the known fact (7 circles / prints 12 / the headline), every reply has accepted drafts, 'VISSPEC-DRAFT engaged' for every
#   image request in every slot, no NaN / assert / CUDA error, peak <= 23,552 MiB. MUTED = all correct but the server kept the drafter off on images (old behaviour). FAIL = otherwise. Not a speed test.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; BIN=${BIN2:-/home/jakek/v093surge/build-int2/bin}; WANT_SHA=5d89788e9; bd_sha
for f in /home/jakek/models/qwen4-35b-a3b/hq/Qwen4-35B-A3B-24gb_hq.gguf /mnt/data/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf /mnt/data/models/qwen4-35b-a3b/qwen4_ple_iq4_nl.gguf; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
exec env TAG=BD3-QWEN4-VISSPEC OUT=$OUTB/BD3-QWEN4-VISSPEC BIN=$BIN USERS=1 MODEL=/home/jakek/models/qwen4-35b-a3b/hq/Qwen4-35B-A3B-24gb_hq.gguf ARGS="--mmproj /mnt/data/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf --ple /mnt/data/models/qwen4-35b-a3b/qwen4_ple_iq4_nl.gguf -c 32768 -np 1 -ngl 99 -fa on -ctk sjkvarn4 -ctv sjkvarn4 -lv 4" $PY $W/vis_users.py
