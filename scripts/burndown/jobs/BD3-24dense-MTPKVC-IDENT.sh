#!/bin/bash
# TESTQ row BD3-24dense-MTPKVC-IDENT (BL:MEGAK3-MTPKVC; BURNDOWN-TESTS 12-21; candidate int/v093-surge 7a958488c, flag off A / on B, same bin)
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.2  TIMEOUT_S: 1800  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data): tqident A1 B A2 greedy (100K docs + 60-token chat, 256 tokens). Both arms LLAMA_SPEC_DEFER_CATCHUP=1 (the only path that
#   reaches the mixed batch, 1 user, MTP head drafter). ENGAGE '[MTPKVC] mixed MTP graph' in every B log. The 12-16 CYCLE1B run was engaged but
#   not bit-identical (+3.7% / -15.5%, HOLD): IDENTICAL here = PASS -> BD3-24dense-MTPKVC-SCR; IDENT-DIFFER = KLD row next, not a FAIL.
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-}"
exec env TAG=BD3-24dense-MTPKVC-IDENT P=24dense ABIN=/home/jakek/v093surge/build-int/bin WANT_SHA=7a958488c AENV_A='LLAMA_DSPINE_DEFAULT=0 LLAMA_SPEC_DEFER_CATCHUP=1' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_SPEC_DEFER_CATCHUP=1 LLAMA_MTP_MIXED_KVONLY=1' ENGAGE_B='\[MTPKVC\] mixed MTP graph' bash /mnt/data/surge/wq/tq/h/tqident.sh
