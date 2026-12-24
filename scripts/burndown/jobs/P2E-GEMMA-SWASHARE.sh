#!/bin/bash
# TESTQ row P2E-GEMMA-SWASHARE (UPSYNC-P2e, upstream #32309 / issue 32258): shared-prefix SWA slot leak in a unified KV cache.
# Gemma 4 31B (interleaved SWA layers) -np 4 --kv-unified (SWA cache sized n_swa x n_seq + ubatch, not --swa-full), one ~5.6K-token prompt
# answered 4 times with n_cmpl 4 (the prompt cells are seq_cp'd = shared by 4 sequences), 3,072 greedy tokens each (past the SWA window).
# NEEDS: /home/jakek/v093surge/build-p2e/bin/llama-server /mnt/data/models/gemma4/gemma-4-31B-it-IQ4_XS.gguf
# EST_GPUH: 0.25  TIMEOUT_S: 2400  KIND: G-SCR  RAM_GIB: 24
# RULE (written before data):
#   B (defaults): must boot, return 4 choices that all stop on 'length' (3,072 tokens each), no CUDA error, and log '[SWASHARE] ENGAGED' (shared cell reused).
#   A (LLAMA_KV_SWA_SHARED_REUSE=0, the old code): expected to fail to find a KV slot / stop early once generation passes the padding
#     (proves the test reaches the bug). A completes normally = NO-REPRO: the leak does not show with this config (then no claim on the fix).
#   VERDICT PASS = B ok + A reproduces; FAIL = B fails; NO-REPRO = both complete; NOT-ENGAGED = B completes without [SWASHARE].
source /home/jakek/v093surge/wt-upsync-p2e/scripts/burndown/jobs/_common.sh; BIN=${P2E_BIN:-/home/jakek/v093surge/build-p2e/bin}; WANT_SHA=${P2E_SHA:?set P2E_SHA}; bd_sha
M=/mnt/data/models/gemma4/gemma-4-31B-it-IQ4_XS.gguf; GA="-ngl 99 -fa on -np 4 --kv-unified -c 32768 -lv 4"; PM="$(head -c 20000 $S32; printf "\n\nSummarize the design of this code in detail, file by file, then list every function and what it does.\n")"
rb=$(srvab TAG=P2E-GEMMA-SWASHARE-B OUT=$OUTB/P2E-GEMMA-SWASHARE/B MODE=boot VISITS=B NTOK=3072 BIN=$BIN MODEL=$M ARGS="$GA" PROMPT=$S32 BOOT_MSG="$PM" \
     REQ_EXTRA='{"n_cmpl":4}' AENV_B='' SHOW='SWASHARE|n_swa|failed to find|no free|kv cache' 2>&1); echo "$rb" | sed 's/^/B /'
ra=$(srvab TAG=P2E-GEMMA-SWASHARE-A OUT=$OUTB/P2E-GEMMA-SWASHARE/A MODE=boot VISITS=B NTOK=3072 BIN=$BIN MODEL=$M ARGS="$GA" PROMPT=$S32 BOOT_MSG="$PM" \
     REQ_EXTRA='{"n_cmpl":4}' AENV_B='LLAMA_KV_SWA_SHARED_REUSE=0' SHOW='SWASHARE|failed to find|no free|kv cache' 2>&1); echo "$ra" | sed 's/^/A /'
full='finish=\[.length., .length., .length., .length.\]'
bok=0; echo "$rb" | grep -E '^ROW ' | grep -qE "n_choices=4 $full" && echo "$rb" | grep -q '^VERDICT PASS' && bok=1
beng=0; grep -aq '\[SWASHARE\] ENGAGED' $OUTB/P2E-GEMMA-SWASHARE/B/v1.B/server.log 2>/dev/null && beng=1
aok=0; echo "$ra" | grep -E '^ROW ' | grep -qE "n_choices=4 $full" && echo "$ra" | grep -q '^VERDICT PASS' && aok=1
if [ $bok = 0 ]; then echo "VERDICT FAIL B (defaults) did not finish 4 x 3,072 tokens cleanly"
elif [ $beng = 0 ]; then echo "VERDICT NOT-ENGAGED B finished but never reused a shared SWA cell (A ok=$aok)"
elif [ $aok = 1 ]; then echo "VERDICT NO-REPRO both arms finish: the leak does not show with this config (B engaged)"
else echo "VERDICT PASS B finishes 4 x 3,072 with [SWASHARE] ENGAGED; A (kill switch) fails as the old code did"; fi
