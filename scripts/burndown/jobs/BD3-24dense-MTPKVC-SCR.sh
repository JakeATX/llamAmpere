#!/bin/bash
# TESTQ row BD3-24dense-MTPKVC-SCR (BL:MEGAK3-MTPKVC; BURNDOWN-TESTS 12-21; candidate int/v093-surge 7a958488c, flag off A / on B, same bin)
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.35  TIMEOUT_S: 3000  KIND: S  RAM_GIB: 20
# RULE (written before data): only after BD3-24dense-MTPKVC-IDENT = IDENTICAL. tqab q88 100K, visits A B B A, 1 seed/visit (2 per arm), 3090 300 W.
#   Plausible: 27B 1u 100K ~110-124 tok/s (DEFER_CATCHUP both arms, so the base is not the shipped default; a GAIN here still needs DEFER_CATCHUP
#   vs default). GAIN (both seeds, > 1%) -> 6-seed gate; FLAT/LOSS -> MEASURED. |delta| > 10% = suspect (CYCLE1B -15.5% was one such).
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-}"
exec env VISITS='A B B A' SPV=1 WANT_SHA_A=7a958488c WANT_SHA_B=7a958488c ENGAGE_B='\[MTPKVC\] mixed MTP graph' TAG=BD3-24dense-MTPKVC-SCR P=24dense ABIN_A=/home/jakek/v093surge/build-int/bin ABIN_B=/home/jakek/v093surge/build-int/bin AENV_A='LLAMA_DSPINE_DEFAULT=0 LLAMA_SPEC_DEFER_CATCHUP=1 LLAMA_ARG_LOG_VERBOSITY=4' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_SPEC_DEFER_CATCHUP=1 LLAMA_MTP_MIXED_KVONLY=1 LLAMA_ARG_LOG_VERBOSITY=4' bash /mnt/data/surge/wq/tq/h/tqab.sh
