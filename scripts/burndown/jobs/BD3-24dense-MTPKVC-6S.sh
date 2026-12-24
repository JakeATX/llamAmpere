#!/bin/bash
# TESTQ row BD3-24dense-MTPKVC-6S (BL:MEGAK3-MTPKVC; 12-22): 6 paired seeds, q88v2 at ~100K, LLAMA_MTP_MIXED_KVONLY off (A) vs on (B), same bin.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.45 (0.65 with 2 replaced seeds)  TIMEOUT_S: 4200  KIND: G-SCR  RAM_GIB: 20
# SETUP: tqab.sh, seeds 1-6 = coding, rag, agentic x 2 in BOTH arms, order A B B A A B, 2 seeds per boot, chat temp 1, 5,120 tokens, one user.
#   Both arms set LLAMA_SPEC_DEFER_CATCHUP=1 (the path the flag works on), which is not the shipped default: a GAIN still needs B vs the default.
# WHY ms/round: the flag saves work inside a round, but sampled replies differ, so tok/round (and tok/s) swings about 10% per seed: the 2-seed run
#   gave tok/s -14.5% / +2.8% while ms/round was +0.5% / -2.7%. The other engine reports about +0.7% at 100K for this idea.
# RULE (written before data; pair6.py): GAIN = 95% CI of paired ms/round below 0 and decode not proven slower. LOSS = ms/round CI above 0, or decode
#   CI below 0. UNRESOLVED = neither: the effect is smaller than this test can see (not a negative). |decode delta| > 10% = INVALID-SUSPECT.
#   A suspect row (guard, range, text reuse, short) = that seed is run again in BOTH arms with seed + 6 (same type); more than 2 = INVALID-SUSPECT.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha
exec env TAG=BD3-24dense-MTPKVC-6S BIN=$BIN WANT_SHA=$WANT_SHA ENGAGE_B='\[MTPKVC\] mixed MTP graph' \
  AENV_A='LLAMA_DSPINE_DEFAULT=0 LLAMA_SPEC_DEFER_CATCHUP=1 LLAMA_ARG_LOG_VERBOSITY=4' \
  AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_SPEC_DEFER_CATCHUP=1 LLAMA_MTP_MIXED_KVONLY=1 LLAMA_ARG_LOG_VERBOSITY=4' $PY $W/pair6.py mtpkvc
