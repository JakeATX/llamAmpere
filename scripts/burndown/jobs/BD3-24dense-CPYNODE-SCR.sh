#!/bin/bash
# TESTQ row BD3-24dense-CPYNODE-SCR (BL:CPYNODE; BURNDOWN-TESTS 12-21; candidate int/v093-surge 4d5f8f73f, flag off A / on B, same bin)
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.35  TIMEOUT_S: 3000  KIND: S  RAM_GIB: 20
# RULE (written before data): only after the IDENT row = IDENTICAL. tqab q88 100K, A B B A, 2 seeds/arm. Mechanism: one GDN state copy node fewer per
#   layer per step (expect <= +1-2%). GAIN (both seeds > 1%) -> 6-seed gate + default-on (lossless, Jake 11-14 auto-default rule); FLAT -> MEASURED.
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-}"
# 12-21: both arms force gdn-replay on (LLAMA_ARG_GDN_REPLAY=1): the state-in-place path exists only there, and 24dense turns it off at one slot. The speed delta is therefore for the gdn-replay config (multi-user default), not the one-slot default.
exec env VISITS='A B B A' SPV=1 WANT_SHA_A=4d5f8f73f WANT_SHA_B=4d5f8f73f ENGAGE_B='\[GDNSTATEDST\] engaged' TAG=BD3-24dense-CPYNODE-SCR P=24dense ABIN_A=/home/jakek/v093surge/build-int/bin ABIN_B=/home/jakek/v093surge/build-int/bin AENV_A='LLAMA_DSPINE_DEFAULT=0 LLAMA_ARG_GDN_REPLAY=1 LLAMA_ARG_LOG_VERBOSITY=4' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_ARG_GDN_REPLAY=1 LLAMA_GDN_STATE_DST=1 LLAMA_ARG_LOG_VERBOSITY=4' bash /mnt/data/surge/wq/tq/h/tqab.sh
