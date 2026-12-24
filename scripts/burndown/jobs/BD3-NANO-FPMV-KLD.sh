#!/bin/bash
# TESTQ row BD3-NANO-FPMV-KLD (NANOSPD-FPMV; 12-22): GGML_CUDA_NANO_FPMV off (A) vs on (B), whole-model KLD delta at 3 tokens per decode, same reference.
# NEEDS: /home/jakek/v093surge/build-int2/bin/llama-perplexity /mnt/data/surge/pfprior/model/nano-3.4.gguf /mnt/data/surge/m5_nano/native/nano-native-mxfp4.gguf /home/jakek/nano_e21/text/coding_full.txt
# EST_GPUH: 0.6  TIMEOUT_S: 5400  KIND: G-SCR  RAM_GIB: 70
# WHY A SECOND MODEL: nano-3.4 stores ffn_latent_down / ffn_latent_up of all 28 trunk MoE layers quantized, so those calls (the largest FPMV shapes) never
#   use the new kernels there. The native MXFP4 file has them in BF16, as the shipped S4a file (HOME only) does.
# REFERENCE: native model, flag off, 512 tokens per decode, written here once (the nano_e21 reference logits exist on HOME only, another file format).
#   Text = nano_e21 coding + agentic + rag, 4 pieces of 4,096 tokens, last 3,584 of each scored = 14,336 tokens. 4,096 so the sparse indexer runs.
# SETS, each at -b 3 -ub 3 (typical verify width; the kernels give the same bits for 1-4 columns):
#   34k  nano-3.4, prior 0, CPU split off, 13,000 MiB expert cache: A, B, A2, and W4 = flag off at 4 columns (rounding that ships today).
#   natk native, same settings, 9,000 MiB: A, B.      34s  nano-3.4 as shipped (prior 0.04, CPU split on), 13,000 MiB: A, B, A2 (information: with the
#   prior the experts chosen depend on what is cached, so flag off twice may differ).
# ENGAGE BY COUNT: GGML_CUDA_PATH_LOG=3 lists each weight tensor by kernel route and exact column count (host-side log, no kernel change).
# RULE (written before data; flag_kld.py): PASS = the upper 95% limit of the delta is < 0.0001 in 34k and natk. FAIL-KLD = a delta >= 0.0001 that is
#   clearly above 0 (a trade for Jake, not a skip). UNRESOLVED = otherwise. INVALID = flag not engaged in B only, or 34k flag-off repeat moves > 0.00001.
source /home/jakek/v093surge/wt-burndown-tests/scripts/burndown/jobs/_common.sh
BIN=${BIN2:-/home/jakek/v093surge/build-int2/bin}; WANT_SHA=5d89788e9; bd_sha; NAT=/mnt/data/surge/m5_nano/native/nano-native-mxfp4.gguf; T=/home/jakek/nano_e21/text
for f in $BIN/llama-perplexity $NANO $NAT $T/{coding,agentic,rag}_full.txt; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID missing input'; exit 3; }; done
[ "${DRY:-0}" = 1 ] && { echo 'VERDICT DRY ok'; exit 0; }
[ "${PARENT_HOLDS_GPU_LOCK:-0}" = 1 ] || { echo 'VERDICT INVALID no GPU lock'; exit 9; }
bd_ram 70; O=$OUTB/BD3-NANO-FPMV-KLD; mkdir -p $O; rm -f $O/*.kld $O/*.log $O/ref.bin
[ "$(df -BG --output=avail $O | tail -1 | tr -dc 0-9)" -ge 55 ] || { echo 'VERDICT INVALID less than 55 GiB free for the 7.5 GB reference'; exit 5; }
for v in $(env | grep -oE '^(GGML|LLAMA|TURBO|KLD)_[A-Z0-9_]*'); do unset $v; done
{ head -c 27000 $T/coding_full.txt; head -c 27000 $T/agentic_full.txt; head -c 24000 $T/rag_full.txt; } > $O/text.txt
trap 'rm -f $O/ref.bin' EXIT
run() {  # name model cache-MiB width env... ; the reference pass has width 512 and writes ref.bin
  local n=$1 m=$2 c=$3 b=$4 k="--kl-divergence"; shift 4; [ $n = ref ] && k="-f $O/text.txt --chunks 4"; local t0=$(date +%s)
  env LD_LIBRARY_PATH=$BIN LLAMA_PPL_SCORE_TAIL=3584 GGML_CUDA_PATH_LOG=3 "$@" $([ $n = ref ] || echo LLAMA_KLD_DUMP=$O/$n.kld) $BIN/llama-perplexity -m $m $k --kl-divergence-base $O/ref.bin \
    -c 4096 -b $b -ub $b -ngl 99 --cpu-moe --moe-cache-mib $c -fa on -ctk sjkvarn4 -ctv sjkvarn4 -t 8 -lv 4 --no-warmup > $O/$n.log 2>&1 < /dev/null; local rc=$?
  echo "RUN $n rc=$rc $(( $(date +%s) - t0 ))s $(grep -aE '^Mean +KLD|^Same top|prior configured|MoE cache size' $O/$n.log | sed 's/^.* I //' | cut -c1-150 | tr '\n' '|')"
  local e=$(grep -aE 'CUDA error|out of memory|GGML_ASSERT|failed to decode|NaN detected' $O/$n.log | head -1 | cut -c1-160)
  [ $rc = 0 ] && [ -z "$e" ] && { [ $n = ref ] && [ -s $O/ref.bin ] || [ -s $O/$n.kld ]; } || { echo "VERDICT INVALID run $n rc=$rc $e"; exit 0; }; }
K="LLAMA_MOE_CACHE_PRIOR_BONUS=0 GGML_MOE_CPU_SPLIT=0"; S="LLAMA_MOE_CACHE_PRIOR_BONUS=0.04 LLAMA_MOE_CACHE_PRIOR_EVAL=1 GGML_MOE_CPU_SPLIT=1"; F=GGML_CUDA_NANO_FPMV
run ref $NAT 9000 512 $K $F=0
run 34k.A $NANO 13000 3 $K $F=0;  run 34k.B $NANO 13000 3 $K $F=1;  run 34k.A2 $NANO 13000 3 $K $F=0;  run 34k.W4 $NANO 13000 4 $K $F=0
run natk.A $NAT 9000 3 $K $F=0;   run natk.B $NAT 9000 3 $K $F=1
run 34s.A $NANO 13000 3 $S $F=0;  run 34s.B $NANO 13000 3 $S $F=1;  run 34s.A2 $NANO 13000 3 $S $F=0
for n in 34s.A 34s.B 34s.A2; do grep -aq '\[CACHE-PRIOR\] ENGAGED' $O/$n.log || { echo "VERDICT INVALID $n: cache prior not engaged"; exit 0; }; done
$PY $W/flag_kld.py $O
