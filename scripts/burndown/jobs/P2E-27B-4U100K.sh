#!/bin/bash
# TESTQ row P2E-27B-4U100K (UPSYNC-P2e, upstream #32380): 4 users x ~100K on one server, seq_rm-heavy (MTP drafts: every rejected draft = seq_rm per user),
# old O(n_cells) scan (A: LLAMA_BOOKKEEP_KV=0 LLAMA_KV_SWA_SHARED_REUSE=0) vs the seq_pos index walk (B: defaults), same bin.
# NEEDS: /home/jakek/v093surge/build-p2e/bin/llama-server /mnt/data/surge/nanobest/s100.txt /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.7  TIMEOUT_S: 6000  KIND: G-SCR  RAM_GIB: 24
# RULE (written before data): -np 4, every user a different ~100K prompt (s100 rotated), temp 1, 5,200 tokens each, all 4 at once; visits A B B A,
#   1 seed per visit. Headline = total generated tokens / wall (warm server: one 4-user round per visit after boot). Per-user decode printed.
#   ENGAGE '[BOOKKEEP] seq_rm: seq_pos index walk' every B log. Mechanism: the scan visits ~425K cells per seq_rm; expected effect small (<= a few %).
#   PASS = B not slower (GAIN or FLAT); LOSS = audit; abs delta > 10% = INVALID-SUSPECT. Boot failure at -c 425984 = INVALID (fit), not a verdict.
source /home/jakek/v093surge/wt-upsync-p2e/scripts/burndown/jobs/_common.sh; BIN=${P2E_BIN:-/home/jakek/v093surge/build-p2e/bin}; WANT_SHA=${P2E_SHA:?set P2E_SHA}; bd_sha; 
srvab TAG=P2E-27B-4U100K OUT=$OUTB/P2E-27B-4U100K MODE=mu USERS=4 SEEDS=1 VISITS='A B B A' BIN=$BIN MODEL=$Q27 ARGS="--preset 24dense -np 4 -c 425984" PROMPT=$S100 DEC_RANGE=20,800 \
  AENV_A='LLAMA_BOOKKEEP_KV=0 LLAMA_KV_SWA_SHARED_REUSE=0' AENV_B='' ENGAGE_B='\[BOOKKEEP\] seq_rm: seq_pos index walk' SHOW='BOOKKEEP|n_ctx_slot'
