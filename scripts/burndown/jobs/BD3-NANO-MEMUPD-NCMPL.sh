#!/bin/bash
# TESTQ row BD3-NANO-MEMUPD-NCMPL (BL:BUGHUNT-GATE d174; BURNDOWN-TESTS 12-21): memory-update re-reserve at the ub-ladder ceiling, LLAMA_MEMUPD_LADDER_RESERVE unset (A) vs 1 (B).
# The 12-01 24ink mu4 row was NOT-ENGAGED: no memory update ran and the ceiling equalled the boot rows. Here n_cmpl 2 copies the prompt to a
# child slot (seq_cp = memory update) on a 4-slot server whose ladder ceiling (1,024 at -np 4) is above the fit rows.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/nanobest/s32.txt
# EST_GPUH: 0.2  TIMEOUT_S: 2400  KIND: G-SCR  RAM_GIB: 48
# RULE (written before data): visits A1 B A2, -np 4 -c 262144, s32 (~32K) + short chat, n_cmpl 2, greedy 256 tokens (both choices compared).
#   ENGAGE: '[MEMUPD] ENGAGED' in every B log, none in A (missing in B = NOT-ENGAGED: the n_cmpl copy did not reach the re-reserve; no verdict).
#   PASS = IDENTICAL and no OOM / graph_reserve failure in any visit, and the B VISIT peak <= the A peak + 64 MiB (read the VISIT lines).
#   A fails (OOM / reserve error) while B passes = the d174 bug reproduced and fixed by the flag -> default-on candidate.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; bd_ram 48
r=$(srvab TAG=BD3-NANO-MEMUPD-NCMPL OUT=$OUTB/BD3-NANO-MEMUPD-NCMPL MODE=greedy BIN=$BIN MODEL=$NANO ARGS="$NANOARGS -np 4 -c 262144" PROMPT=$S32 \
    REQ_EXTRA='{"n_cmpl":2}' AENV_A='' AENV_B='LLAMA_MEMUPD_LADDER_RESERVE=1' ENGAGE_B='\[MEMUPD\] ENGAGED' SHOW='MEMUPD|ub ceiling|ladder' 2>&1); echo "$r"
pa=$(echo "$r" | grep -E '^VISIT v[0-9]+\.A' | grep -oE 'peak=[0-9]+' | cut -d= -f2 | sort -n | tail -1)
pb=$(echo "$r" | grep -E '^VISIT v[0-9]+\.B' | grep -oE 'peak=[0-9]+' | cut -d= -f2 | sort -n | tail -1)
v=$(echo "$r" | grep '^VERDICT' | tail -1)
if echo "$v" | grep -q 'SMOKEFAIL' && echo "$r" | grep -qE '^SMOKEFAIL A v1'; then echo "VERDICT A-FAIL flag-off visit failed (d174 reproduced?): $v"
elif echo "$v" | grep -q 'VERDICT IDENTICAL' && [ -n "$pa" ] && [ -n "$pb" ] && [ "$pb" -le $((pa + 64)) ]; then echo "VERDICT PASS identical, peak A $pa B $pb MiB"
elif echo "$v" | grep -q 'VERDICT IDENTICAL'; then echo "VERDICT FAIL identical but B peak $pb MiB > A $pa + 64"
else echo "$v (peak A $pa B $pb)"; fi
