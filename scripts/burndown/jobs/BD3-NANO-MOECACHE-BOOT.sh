#!/bin/bash
# TESTQ row BD3-NANO-MOECACHE-BOOT (BL:CAND-MOECACHE-AUTOOOM; BURNDOWN-TESTS 12-21; = rows M1 M2 M3 of V093SURGE-MOECACHE-FIT.md): Nano --cpu-moe default boots.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/nanobest/s32.txt
# EST_GPUH: 0.25  TIMEOUT_S: 2400  KIND: G-SCR  RAM_GIB: 48
# RULE (written before data), three boots of the default bin (no flag): M1 -c 8192, M2 -c 104448, M3 -np 4 -c 262144; one short greedy completion each.
#   ENGAGE / proof the new code ran: '[MOEOOM] boot retry' (armed or NOT armed + why) in every log; the 'MoE cache auto-size' line is echoed.
#   PASS = all three boot and answer, no CUDA error / OOM line, card free after the completion (total - 1 Hz peak) >= 1,024 MiB, peak <= 23,552.
#   FAIL = a boot OOM or free < 1,024 MiB (the default v0.9.3 Nano path would crash or squeeze the desktop). INVALID = no MOEOOM line (code not in the bin).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; bd_ram 48
RFORBID='CUDA error|GGML_ASSERT|Segmentation fault|NaN detected'   # a failed reserve the retry recovers from may log an alloc failure first
v=""; for m in "M1 -c 8192" "M2 -c 104448" "M3 -np 4 -c 262144"; do set -- $m; id=$1; shift
  r=$(srvab TAG=BD3-NANO-MOECACHE-BOOT-$id OUT=$OUTB/BD3-NANO-MOECACHE-BOOT/$id MODE=boot VISITS=B BIN=$BIN MODEL=$NANO ARGS="$NANOARGS $*" PROMPT=$S32 \
      AENV_B='' FORBID="$RFORBID" REQUIRE='\[MOEOOM\] boot retry' SHOW='MoE cache auto-size|MOEOOM' MIN_FREE_MIB=1024 2>&1); echo "$r" | sed "s/^/$id /"
  v="$v $id:$(echo "$r" | grep '^VERDICT' | tail -1 | awk '{print $2}')"; done
n=$(echo "$v" | grep -o ':PASS' | wc -l)
if [ "$n" = 3 ]; then w=PASS; elif echo "$v" | grep -q ':FAIL'; then w=FAIL; else w=INVALID; fi
echo "VERDICT $w$v"
