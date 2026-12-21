#!/bin/bash
# TESTQ row P2E-27B-IDENT (UPSYNC-P2e): 27B 24dense greedy identity (tqident), both kill switches set (A) vs defaults (B), same bin.
# NEEDS: /home/jakek/v093surge/build-p2e/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.2  TIMEOUT_S: 1800  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data): tqident A1 B A2 (100K docs + 60-token chat, greedy 256, MTP drafter: every rejected draft is a seq_rm).
#   ENGAGE '[BOOKKEEP] seq_rm: seq_pos index walk' every B log. PASS = IDENTICAL; IDENT-DIFFER = implementation audit (the change is bookkeeping only).
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-}"
exec env TAG=P2E-27B-IDENT P=24dense ABIN=${P2E_BIN:-/home/jakek/v093surge/build-p2e/bin} WANT_SHA=${P2E_SHA:?set P2E_SHA} AENV_A='LLAMA_DSPINE_DEFAULT=0 LLAMA_BOOKKEEP_KV=0 LLAMA_KV_SWA_SHARED_REUSE=0' AENV_B='LLAMA_DSPINE_DEFAULT=0' ENGAGE_B='\[BOOKKEEP\] seq_rm: seq_pos index walk' bash /mnt/data/surge/wq/tq/h/tqident.sh
