#!/bin/bash
# Model-level check of the NemoChonk sparse MQA wiring (M5-WIRE-ATTN). Needs a Nano GGUF and a GPU.
#   usage: m5-wire-attn-engage.sh <bin dir> <model.gguf> <prompt file, >= 2,500 tokens>
# Asserts: switch on + SJ-KVaRN cache -> the graph selects the sparse op; switch off -> no selection line and no fallback line;
# switch on + plain f16 cache -> a NOT ENGAGED line that names the reason (fallback). Exit 1 on any miss.
B=$1; M=$2; P=$3; rc=0
run() { LD_LIBRARY_PATH=$B "$@" 2>&1 | grep -a "M5-WIRE-ATTN" | sed 's/^[^[]*//' | cut -c1-120; }
COMMON="-m $M -ngl 99 --cpu-moe -c 4096 -n 2 --temp 0 -st --simple-io --no-warmup --no-display-prompt -f $P"
on=$(LLAMA_M5_SMQA=1 run $B/llama-cli $COMMON -ctk sjkvarn4 -ctv sjkvarn4)
off=$(LLAMA_M5_SMQA=0 run $B/llama-cli $COMMON -ctk sjkvarn4 -ctv sjkvarn4)
nosj=$(LLAMA_M5_SMQA=1 run $B/llama-cli $COMMON)
echo "$on" | grep -q "graph SELECTED sparse MQA" && echo "PASS on+SJ selects sparse op" || { echo "FAIL on+SJ: $on"; rc=1; }
[ -z "$off" ] && echo "PASS off: no wiring lines" || { echo "FAIL off: $off"; rc=1; }
echo "$nosj" | grep -q "NOT ENGAGED.*no SJ-KVaRN body" && echo "PASS on+f16 cache falls back with a reason" || { echo "FAIL fallback: $nosj"; rc=1; }
exit $rc
