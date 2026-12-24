#!/bin/bash
# TESTQ row BD3-24dense-VISSPEC-IDENT (BL:VISSPEC-DRAFT; 12-22): greedy image turn, drafter off (A, today) / on (B, LLAMA_VISSPEC_DRAFT=1) / off (A).
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf /mnt/data/inkvis/fixtures/chart.png
# EST_GPUH: 0.1  TIMEOUT_S: 1800  KIND: G-SCR  RAM_GIB: 20
# WHY 3 RUNS: B verifies several rows per step, A decodes 1, so width rounding alone can change greedy text (seen on Nano: DGATE-WIDTHCTL).
#   1 plain  A B A, image turn, 768 tokens: identity.   2 probs  A B, same turn with the top 10 logprobs: how close the call was at the difference.
#   3 control A B, two TEXT turns, drafter off (--spec-type none) / on, with logprobs: size of the same width rounding on the path that ships today.
# RULE (written before data; vis_ident.py): IDENTICAL = PASS. ROUNDING-CLASS = PASS (margin at the first difference <= 0.5 nats and <= the largest
#   control shift, and the median image shift <= 3 x control). BUG-SUSPECT = implementation audit, no default-on ask. INCONCLUSIVE = no verdict.
#   The 0.5 and 3 x limits are a judgement, not measured. The class says the first difference is a near-tie; it is not a KLD.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha
O=$OUTB/BD3-24dense-VISSPEC-IDENT; LP='{"logprobs":true,"top_logprobs":10}'; D=LLAMA_DSPINE_DEFAULT=0
V=(MODE=greedy BIN=$BIN MODEL=$Q27 WANT_SHA=$WANT_SHA NTOK=768 ARGS="--preset 24dense --mmproj /mnt/data/ghtriage-20261119/vision/mmproj-qwen3.8-27b-F16.gguf -lv 4")
I=(IMG=/mnt/data/inkvis/fixtures/chart.png PROMPT=$W/prompts/visspec_prompt.txt SHORT=0 AENV_A=$D "AENV_B=$D LLAMA_VISSPEC_DRAFT=1" "ENGAGE_B=VISSPEC-DRAFT engaged")
one() { local t=$1; shift; srvab TAG=BD3-24dense-VISSPEC-IDENT-$t OUT=$O/$t "${V[@]}" "$@" > $O/$t.log 2>&1; sed "s/^VERDICT/INNER/; s/^/$t /" $O/$t.log
  grep -qE '^VERDICT (IDENT|DRY)' $O/$t.log || { echo "VERDICT INVALID run $t: $(grep '^VERDICT' $O/$t.log | tail -1 | cut -c9-200)"; exit 0; }; }
mkdir -p $O
one plain VISITS='A B A' "${I[@]}"
one probs VISITS='A B' REQ_EXTRA="$LP" "${I[@]}"
one ctrl  VISITS='A B' REQ_EXTRA="$LP" PROMPT=$W/prompts/widthctl_prompt.txt SHORT=1 "AENV_A=$D LLAMA_ARG_SPEC_TYPE=none" AENV_B=$D
[ "${DRY:-0}" = 1 ] && { echo 'VERDICT DRY ok'; exit 0; }
$PY $W/vis_ident.py $O/plain $O/probs $O/ctrl
