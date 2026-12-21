#!/bin/bash
# TESTQ row BD3-SMALLINK-FITHEAD (BL:FIT-HEADROOM; BURNDOWN-TESTS 12-21; = row M4 of V093SURGE-MOECACHE-FIT.md): small-card presets keep >= 1,024 MiB free
# after startup + one image turn with --mmproj. Boot/VRAM row only (no Inkling speed claim; Inkling speed rows stay deferred per Jake 12-10).
# NEEDS: /home/jakek/v093surge/build-int/bin/llama-server /mnt/data/inksmall/enc/Inkling-2-Mini-S34d-fold.gguf /home/jakek/nvfp4-workstreams/overnight-v4-models/Inkling-2-Mini-12ink-v08-1mldlq-fold.gguf /mnt/data/inkvis/mmproj/mmproj-Inkling-2-Mini-Q8_0.gguf /mnt/data/inkvis/fixtures/count.png
# EST_GPUH: 0.3  TIMEOUT_S: 2700  KIND: G-SCR  RAM_GIB: 24
# RULE (written before data), per preset 8ink / 10ink / 12ink (S34d file; 12ink its v08 file), VRAM-cap emulation at the FULL card size
#   (GGML_CUDA_VRAM_CAP_MIB 8192 / 10240 / 12288, ceiling 23552), preset context (no -c), --mmproj Inkling Q8_0, one greedy image turn (count.png).
#   ENGAGE: the fit's mmproj reserve line ('mmproj' in the fit / MoE cache log, echoed) and the 'MoE cache auto-size' line per boot.
#   PASS = all three boot and answer, card free after the image turn (cap - 1 Hz whole-card peak) >= 1,024 MiB (8ink peak <= 7,168, 10ink <= 9,216,
#   12ink <= 11,264 = the headed lines). Old RC28: 8ink 745 / 10ink 919 MiB free = FAIL. Peak above the cap = INVALID (emulation leak, not a verdict).
#   CTX lines are printed: ctx below the floor (8ink 200K, 10/12ink 250K) = FAIL too (Jake 11-23: ctx fixed, the expert cache shrinks).
# RUN 1 (12-21 23:14Z, int 4d5f8f73f) INVALID on all three = harness: srvab compared the raw nvidia-smi peak (20,699 / 20,071 / 20,177 MiB)
#   with the cap, but the cap emulation holds a (23,552 - cap) MiB ballast that nvidia-smi counts (ggml-cuda.cu fit rule: card-wide use - ballast).
#   Minus the ballast run 1 was 5,339 / 6,759 / 8,913 MiB = 2,853 / 3,481 / 3,375 MiB free, but after a 192-token turn only: the elastic SJ-KVaRN
#   pool and the cache loan (MoE cache grows into free memory after a streamed prompt) had not moved, so that free figure is not the worst case.
# RUN 2: BALLAST_MIB = 23,552 - cap subtracted from every sample, and BOOT_LONG=1 = the image turn carries the s32 text (~28K tokens) first,
#   so the streamed prompt + cache loan happen before the peak is read. Pass rule unchanged. The mmproj is host-weighted on these presets
#   (--mmproj-host-weights, log line echoed); its compute (estimated 494 MiB worst case) is on the card. If the loan fills to the fit line the
#   free figure is ~1,024-1,152 MiB by design (LLAMA_FIT_PRESET_MIN_FREE_MIB=1152).
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh; bd_sha
MP=/mnt/data/inkvis/mmproj/mmproj-Inkling-2-Mini-Q8_0.gguf; S34=/mnt/data/inksmall/enc/Inkling-2-Mini-S34d-fold.gguf
I12=/home/jakek/nvfp4-workstreams/overnight-v4-models/Inkling-2-Mini-12ink-v08-1mldlq-fold.gguf; v=""
for c in "8ink 8192 $S34 200000" "10ink 10240 $S34 250000" "12ink 12288 $I12 250000"; do set -- $c
  r=$(srvab TAG=BD3-SMALLINK-FITHEAD-$1 OUT=$OUTB/BD3-SMALLINK-FITHEAD/$1 MODE=boot VISITS=B BIN=$BIN MODEL=$3 ARGS="--preset $1 --mmproj $MP -lv 4" \
      IMG=/mnt/data/inkvis/fixtures/count.png BOOT_MSG='How many red circles are in this image? Answer with one number.' PROMPT=$S32 \
      AENV_B="GGML_CUDA_VRAM_CAP_MIB=$2 GGML_CUDA_VRAM_CAP_CEIL_MIB=23552" CARD_MIB=$2 VRAM_CAP_MIB=$2 MIN_FREE_MIB=1024 BALLAST_MIB=$((23552 - $2)) BOOT_LONG=1 \
      SHOW='MoE cache auto-size|estimated worst-case memory usage of mmproj|mmproj-host-weights|CACHELOAN|n_ctx_slot|n_ctx *=' 2>&1); echo "$r" | sed "s/^/$1 /"
  ctx=$(grep -aohE 'n_ctx_slot *= *[0-9]+' $OUTB/BD3-SMALLINK-FITHEAD/$1/v1.B/server.log 2>/dev/null | tail -1 | grep -oE '[0-9]+$')
  w=$(echo "$r" | grep '^VERDICT' | tail -1 | awk '{print $2}'); [ -n "$ctx" ] && [ "$ctx" -lt "$4" ] && w=FAIL-CTX
  echo "CTX $1 ${ctx:-?} (floor $4)"; v="$v $1:$w"; done
n=$(echo "$v" | grep -o ':PASS' | wc -l)
if [ "$n" = 3 ]; then w=PASS; elif echo "$v" | grep -q ':FAIL'; then w=FAIL; else w=INVALID; fi
echo "VERDICT $w$v"
