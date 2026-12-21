#!/bin/bash
# TESTQ row BD3-24dense-CPYNODE-IDENT (BL:CPYNODE; BURNDOWN-TESTS 12-21; restaged 12-21 for int/v093-surge 4d5f8f73f, flag off A / on B, same bin)
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
# EST_GPUH: 0.2  TIMEOUT_S: 1800  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data): tqident A1 B A2 greedy. ENGAGE '[GDNSTATEDST] engaged' = src/models/delta-net-base.cpp:1207, logged once on the first
#   real graph build that stores the state in place. That code sits on the gdn-replay path only (build_recurrent_attn, DRC phase 2), and the
#   24dense preset turns gdn-replay OFF at one slot (common/arg.cpp:1438; on only with -np > 1 or explicit). Run 1 (21:15Z) was therefore
#   NOT-ENGAGED by config, not by the regex. Both arms now set LLAMA_ARG_GDN_REPLAY=1 (= --gdn-replay), so A and B differ only in LLAMA_GDN_STATE_DST.
#   IDENTICAL = PASS -> BD3-24dense-CPYNODE-SCR (multi-user, where gdn-replay is the preset default). A storage-only change must be bit-identical:
#   IDENT-DIFFER = implementation audit first (AGENTS.md 2), then KLD. NOT-ENGAGED again with no '[GDNSTATEDST] disabled' line = the state cache
#   is not F32 or not on the GPU (see the state_dst condition in delta-net-base.cpp), report to the lane, no verdict on the feature.
# Run 2 (21:25Z, gdn-replay on, confirmed by the boot line 'gdn-replay on') was NOT-ENGAGED too: the engage line is a library LLAMA_LOG_INFO, and
#   llama-server at default verbosity drops library INFO (the run-2 B log has no 'llama_context:' / 'load_tensors:' line at all; only W and common I).
#   No '[GDNSTATEDST] disabled' WARN either. State cache: 24dense sets no --cache-type-s -> F32 (common.h default), -ngl 99 + offload_kqv -> GPU.
#   Run 3: both arms add LLAMA_ARG_LOG_VERBOSITY=4 (= -lv 4, log only). Last attempt (COORD cap): NOT-ENGAGED again = INVALID-HARNESS.
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-}"
exec env TAG=BD3-24dense-CPYNODE-IDENT P=24dense ABIN=/home/jakek/v093surge/build-int/bin WANT_SHA=4d5f8f73f AENV_A='LLAMA_DSPINE_DEFAULT=0 LLAMA_ARG_GDN_REPLAY=1 LLAMA_ARG_LOG_VERBOSITY=4' AENV_B='LLAMA_DSPINE_DEFAULT=0 LLAMA_ARG_GDN_REPLAY=1 LLAMA_ARG_LOG_VERBOSITY=4 LLAMA_GDN_STATE_DST=1' ENGAGE_B='\[GDNSTATEDST\] engaged' bash /mnt/data/surge/wq/tq/h/tqident.sh
