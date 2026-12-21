#!/bin/bash
# TESTQ row BD3-24dense-THINKGUARD (BL:THINKGUARD-PERIOD; BURNDOWN-TESTS 12-21): short-period think-loop guard, LLAMA_SERVER_THINK_LOOP_PERIOD unset (A) vs 4 (B).
# Runs on the 27B (24dense, a model that always opens a think block) so the guard is reachable; the guard is server code shared by Nano.
# Earlier TQF18 / TW rows were NOT-EXERCISED because their prompts never looped: part 1 forces loops with repeat_penalty 0.7 (< 1 rewards repeats).
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf /mnt/data/surge/nanobest/s32.txt
# EST_GPUH: 0.3  TIMEOUT_S: 3000  KIND: G-SCR  RAM_GIB: 20
# RULE (written before data):
#   part 1 (fire): prompts/loop_prompt.txt, seeds 1-4, temp 1, repeat_penalty 0.7, repeat_last_n 64, 3,072 tokens, visits A B.
#     ENGAGE = timings.think_loop_closed with think_loop_period >= 2 (server log 'think loop guard: period N'). PASS if B closes >= 1 cell at period >= 2
#     and A closes none at period >= 2; NOT-EXERCISED if B closes none (then the prompt did not loop: check A n_gen, fix the prompt, no verdict).
#   part 2 (false fire): s32 (~32K), seeds 1-2, normal sampling, 2,048 tokens, visits A B: B must log no period >= 2 close.
#   VERDICT PASS = part 1 PASS and part 2 PASS. A period guard close in part 2 = FAIL (false fire on a normal prompt).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha
P27="--preset 24dense -lv 4"; FB='think loop guard: period ([2-9]|1[0-6]) '
r1=$(srvab TAG=BD3-24dense-THINKGUARD-fire OUT=$OUTB/BD3-24dense-THINKGUARD/fire MODE=loop VISITS='A B' SEEDS=1,2,3,4 NTOK=3072 BIN=$BIN MODEL=$Q27 ARGS="$P27" \
     PROMPT=$W/prompts/loop_prompt.txt REQ_EXTRA='{"repeat_penalty":0.7,"repeat_last_n":64}' AENV_A='' AENV_B='LLAMA_SERVER_THINK_LOOP_PERIOD=4' SHOW='think loop guard' 2>&1)
echo "$r1" | sed 's/^/fire /'
r2=$(srvab TAG=BD3-24dense-THINKGUARD-nofire OUT=$OUTB/BD3-24dense-THINKGUARD/nofire MODE=loop LOOP_EXPECT=nofire VISITS='A B' SEEDS=1,2 NTOK=2048 BIN=$BIN MODEL=$Q27 ARGS="$P27" \
     PROMPT=$S32 AENV_A='' AENV_B='LLAMA_SERVER_THINK_LOOP_PERIOD=4' FORBID_B="$FB" SHOW='think loop guard' 2>&1)
echo "$r2" | sed 's/^/nofire /'
v1=$(echo "$r1" | grep '^VERDICT' | tail -1 | cut -d' ' -f2-); v2=$(echo "$r2" | grep '^VERDICT' | tail -1 | cut -d' ' -f2-)
case "$v1|$v2" in PASS*"|PASS"*) echo "VERDICT PASS fire: $v1 | nofire: $v2";; *"|FAIL"*) echo "VERDICT FAIL fire: $v1 | nofire: $v2";;
  NOT-EXERCISED*) echo "VERDICT NOT-EXERCISED fire: $v1 | nofire: $v2";; *) echo "VERDICT INVALID fire: $v1 | nofire: $v2";; esac
