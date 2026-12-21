#!/bin/bash
# TESTQ row BD3-24dense-CPYNODE-IDENT (BL:CPYNODE; BURNDOWN-TESTS 12-21; candidate int/v093-surge 7a958488c, flag off A / on B, same bin)
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.2  TIMEOUT_S: 1800  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data): tqident A1 B A2 greedy. ENGAGE '[GDNSTATEDST] engaged' (delta-net-base.cpp: the gdn op stores the final state in place).
#   The 11-30 RC-CPYNODE row FAILED rc=2 before any cell (smoke); this row re-runs it on the v0.9.3 candidate. IDENTICAL = PASS -> BD3-24dense-CPYNODE-SCR.
#   A storage-only change must be bit-identical: IDENT-DIFFER here = implementation audit first (AGENTS.md 2), then KLD.
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-}"
exec env TAG=BD3-24dense-CPYNODE-IDENT P=24dense ABIN=/home/jakek/v093surge/build-int/bin WANT_SHA=7a958488c AENV_A='LLAMA_DSPINE_DEFAULT=0' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_GDN_STATE_DST=1' ENGAGE_B='\[GDNSTATEDST\] engaged' bash /mnt/data/surge/wq/tq/h/tqident.sh
