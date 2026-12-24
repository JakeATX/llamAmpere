#!/bin/bash
# TESTQ row BD3-NANO-DGATE-WIDTHCTL (BL:MEGAK3-DGATE; control for BD3-NANO-DGATE-IDENT = IDENT-DIFFER, 12-21: A1 == A2, B short differs at char 522/977).
# Audit (common/speculative-dgate.h:9-47, common/speculative.cpp:5596-5601 and 6932-6940): DGATE only ends drafting early (pre-draw gates, break/return
#   in the draft loop); verification is untouched, so under greedy the target still picks argmax. The only path to a different greedy text is the
#   verify batch width (fewer drafts -> a different ubatch shape -> rounding in batch-shape-dependent kernels).
# A whole-model KLD row (llama-perplexity) cannot engage DGATE (no drafting there), so it would say nothing. This row tests the mechanism instead:
#   DGATE OFF in both arms, B changes only the draft cap (Nano runs n_max=3; B = LLAMA_ARG_SPEC_DRAFT_N_MAX=2), same bin, same cells as DGATE-IDENT.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/nanobest/s32.txt
# EST_GPUH: 0.15  TIMEOUT_S: 1800  KIND: G-SCR  RAM_GIB: 48
# RULE (written before data): visits A1 B A2, greedy 256. ENGAGE 'n_max=2' in the B spec line.
#   IDENT-DIFFER (A1 == A2, B != A) = verify width alone moves Nano greedy text -> the DGATE diff is the same rounding class -> DGATE-SCR decides.
#   IDENTICAL = width alone does NOT move it -> the DGATE diff is unexplained -> implementation audit with a logit dump at the divergence (no SCR).
#   INVALID-NONDET = fix the test.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; bd_ram 48
srvab TAG=BD3-NANO-DGATE-WIDTHCTL OUT=$OUTB/BD3-NANO-DGATE-WIDTHCTL MODE=greedy BIN=$BIN MODEL=$NANO ARGS="$NANOARGS -np 1 -c 40960" PROMPT=$S32 \
  AENV_A='' AENV_B='LLAMA_ARG_SPEC_DRAFT_N_MAX=2' ENGAGE_B='n_max=2,' SHOW='n_max=|draft acceptance'
