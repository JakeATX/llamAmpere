#!/bin/bash
# TESTQ row P2E-NANO-4U100K (UPSYNC-P2e, upstream #32380; restaged 12-22 with real tasks): 4 users at ~96K each on one server, many seq_rm (every rejected draft),
#   old O(n_cells) scan (A: LLAMA_BOOKKEEP_KV=0 LLAMA_KV_SWA_SHARED_REUSE=0) vs the seq_pos index walk (B: defaults), same bin.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/wq/freshprof/fresh/code.txt
# EST_GPUH: 0.65  TIMEOUT_S: 6000  KIND: G-SCR  RAM_GIB: 52
# SETUP: code text (up to 96,000 tokens), rotated by a quarter per user so no prefix is shared, + a long design-review task. Each user's prompt is first read
#   untimed into its own slot (FILL=1); the timed round is 4 x 5,120+ tokens, temp 1, go-on turns when a reply stops early. Visits A B B A, 1 seed.
#   The first version used s100.txt (no task, replies of a few hundred tokens) and counted ~390K tokens of prefill in the headline.
# CONFIG: v0.9.2.1 reference flags (_common.sh NANOSHIP); the CPU expert split is one-user only. Needs int/v093-surge with int/v0921-rc merged.
# RULE (written before data): headline = generated tokens / wall of the timed round. The scan touches ~426K cells per seq_rm, expected gain <= a few %.
#   GAIN or FLAT = not slower = PASS. LOSS = audit. |delta| > 10% = INVALID-SUSPECT. Any user under 5,120 tokens = INVALID-SHORT.
#   No fit at -c 425984, or a slot smaller than the prompt = INVALID (fit), not a verdict on the feature. Same seed in both arms, so this is one pair: a screen.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; [ "${DRY:-0}" = 1 ] || { bd_ship 921cc89fe 654c8e519; bd_ram 52; }
srvab TAG=P2E-NANO-4U100K OUT=$OUTB/P2E-NANO-4U100K MODE=mu USERS=4 SEEDS=1 VISITS='A B B A' WANT_SHA=$WANT_SHA BIN=$BIN MODEL=$NANO ARGS="$NANOSHIP -np 4 -c 425984" FILL=1 FOLLOW=1 \
  CTX_FILE=/mnt/data/surge/wq/freshprof/fresh/code.txt CTX_TOK=96000 PROMPT=$W/prompts/deep_code_prompt.txt DEC_RANGE=20,600 \
  AENV_A="$NANOSHIP_ENV"' LLAMA_BOOKKEEP_KV=0 LLAMA_KV_SWA_SHARED_REUSE=0' AENV_B="$NANOSHIP_ENV" ENGAGE_B='\[BOOKKEEP\] seq_rm: seq_pos index walk' SHOW='BOOKKEEP|n_ctx_slot|round cost'
