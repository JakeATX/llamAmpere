#!/bin/bash
# TESTQ row P2E-NANO-IDENT (UPSYNC-P2e, upstream #32380 + #32309): Nano greedy identity, both kill switches set (A) vs defaults (B), same bin.
# NEEDS: /home/jakek/v093surge/build-p2e/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/nanobest/s32.txt
# EST_GPUH: 0.2  TIMEOUT_S: 2400  KIND: G-SCR  RAM_GIB: 48
# RULE (written before data): A = LLAMA_BOOKKEEP_KV=0 LLAMA_KV_SWA_SHARED_REUSE=0 (old O(n_cells) seq_rm scan, no shared SWA reuse), B = defaults.
#   -np 4 -c 262144, s32 (~32K) + short chat, n_cmpl 2 (seq_cp to a child slot = shared cells), greedy 256 tokens, visits A1 B A2.
#   ENGAGE: '[BOOKKEEP] seq_rm: seq_pos index walk' in every B log ('O(n_cells) scan' in A). [SWASHARE] is echoed if a SWA cache (MTP draft window) reuses a shared cell.
#   PASS = IDENTICAL (bookkeeping is identical by construction + unit test; any diff = audit first). INVALID-NONDET = fix the test.
source /home/jakek/v093surge/wt-upsync-p2e/scripts/burndown/jobs/_common.sh; BIN=${P2E_BIN:-/home/jakek/v093surge/build-p2e/bin}; WANT_SHA=${P2E_SHA:?set P2E_SHA}; bd_sha; bd_ram 48
srvab TAG=P2E-NANO-IDENT OUT=$OUTB/P2E-NANO-IDENT MODE=greedy BIN=$BIN MODEL=$NANO ARGS="$NANOARGS -np 4 -c 262144" PROMPT=$S32 REQ_EXTRA='{"n_cmpl":2}' \
  AENV_A='LLAMA_BOOKKEEP_KV=0 LLAMA_KV_SWA_SHARED_REUSE=0' AENV_B='' ENGAGE_B='\[BOOKKEEP\] seq_rm: seq_pos index walk' SHOW='BOOKKEEP|SWASHARE'
