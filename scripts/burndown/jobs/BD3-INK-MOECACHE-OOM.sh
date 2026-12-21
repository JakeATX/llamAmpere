#!/bin/bash
# TESTQ row BD3-INK-MOECACHE-OOM (BL:CAND-MOECACHE-AUTOOOM; BURNDOWN-TESTS 12-21; = rows N1 N2 of V093SURGE-MOECACHE-FIT.md): the 11-27 boot OOM, fixed vs kill switch.
# Boot-correctness row (not an Inkling kernel/speed row): the 11-27 bug (GHSWEEP #135) was found on this file and this command line.
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/inkling2/Inkling-2-Mini-IQ4_NL.gguf /mnt/data/surge/nanobest/s32.txt
# EST_GPUH: 0.1  TIMEOUT_S: 1500  KIND: G-SCR  RAM_GIB: 24
# RULE (written before data): Inkling IQ4_NL --cpu-moe -c 8192 --op-offload, SJ-KVaRN 4/4.
#   N2 first (LLAMA_MOE_CACHE_BOOT_RETRY=0, old path): must reproduce the boot OOM, else the row cannot decide (NO-REPRO, no verdict on the fix).
#   N1 (default): must boot, answer, '[MOEOOM] ENGAGED' (or 'boot retry armed' with no cut needed), free after the completion >= 1,024 MiB.
#   PASS = N2 OOM reproduced AND N1 PASS. FAIL = N1 OOM / free < 1,024. NO-REPRO = N2 boots (fix unproven on this card).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha; bd_ram 24
M=/mnt/data/inkling2/Inkling-2-Mini-IQ4_NL.gguf; A="-ngl 99 -fa on -ctk sjkvarn4 -ctv sjkvarn4 --cpu-moe -c 8192 --op-offload -t 8 -lv 4"
r2=$(srvab TAG=BD3-INK-MOECACHE-OOM-N2 OUT=$OUTB/BD3-INK-MOECACHE-OOM/N2 MODE=boot VISITS=A BIN=$BIN MODEL=$M ARGS="$A" PROMPT=$S32 BOOT_S=600 \
     AENV_A='LLAMA_MOE_CACHE_BOOT_RETRY=0' SHOW='MoE cache auto-size|MOEOOM|out of memory' 2>&1); echo "$r2" | sed 's/^/N2 /'
r1=$(srvab TAG=BD3-INK-MOECACHE-OOM-N1 OUT=$OUTB/BD3-INK-MOECACHE-OOM/N1 MODE=boot VISITS=B BIN=$BIN MODEL=$M ARGS="$A" PROMPT=$S32 BOOT_S=600 \
     AENV_B='' FORBID='CUDA error|GGML_ASSERT|Segmentation fault|NaN detected' REQUIRE='\[MOEOOM\] (ENGAGED|boot retry armed)' SHOW='MoE cache auto-size|MOEOOM' MIN_FREE_MIB=1024 2>&1); echo "$r1" | sed 's/^/N1 /'
v1=$(echo "$r1" | grep '^VERDICT' | tail -1 | awk '{print $2}')
if ! echo "$r2" | grep -qiE 'out of memory|boot failed|CUDA error'; then echo "VERDICT NO-REPRO N2 booted without the old OOM (N1 $v1): the fix is not decided on this card"
elif [ "$v1" = PASS ]; then echo "VERDICT PASS N2 OOM reproduced, N1 boots with >= 1,024 MiB free"
else echo "VERDICT FAIL N2 OOM reproduced, N1 $v1"; fi
