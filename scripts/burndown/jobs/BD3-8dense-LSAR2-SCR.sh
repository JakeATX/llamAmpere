#!/bin/bash
# TESTQ row BD3-8dense-LSAR2-SCR (BL:LSA-PICKER; BURNDOWN-TESTS 12-21; candidate int/v093-surge 7a958488c, flag off A / on B, same bin)
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/hfpub/m/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI2M10-iw-healed.gguf
# EST_GPUH: 0.4  TIMEOUT_S: 3600  KIND: S  RAM_GIB: 20
# RULE (written before data): 27B 8dense (2.3 bpw, 8 GB cap env, LSA on), 1 user, q88 100K, A B B A, 2 seeds/arm. ENGAGE 'LSA R2 fused active'
#   in every B log ('LSA R2 fused: inactive (why)' instead = NOT-ENGAGED, read the reason). Plausible 8dense f100 ~40-90 tok/s (8 GB file history).
#   GAIN -> KLD512 row (the fused picker may pick other blocks; quality before any default) then a 6-seed gate. FLAT/LOSS -> MEASURED.
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-}"
exec env VISITS='A B B A' SPV=1 WANT_SHA_A=7a958488c WANT_SHA_B=7a958488c ENGAGE_B='LSA R2 fused active' TAG=BD3-8dense-LSAR2-SCR P=8dense ABIN_A=/home/jakek/v093surge/build-int/bin ABIN_B=/home/jakek/v093surge/build-int/bin AENV_A='LLAMA_ARG_LOG_VERBOSITY=4' AENV_B='LLAMA_LSA_R2_FUSED=1 LLAMA_ARG_LOG_VERBOSITY=4' bash /mnt/data/surge/wq/tq/h/tqab.sh
