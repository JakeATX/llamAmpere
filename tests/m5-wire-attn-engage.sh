#!/bin/bash
# Model-level check of the NemoChonk sparse MQA wiring (M5-WIRE-ATTN). Needs a Nano GGUF and a GPU.
#   usage: m5-wire-attn-engage.sh <bin dir> <model.gguf> <prompt file, about 4k tokens>
# Every run must finish with exit status 0 and produce text (a crash after the graph was selected fails the test).
# Asserts, on the sparse MQA lines only (GDP fusion is switched off for these runs):
#   switch on + SJ-KVaRN cache      -> "graph SELECTED sparse MQA" (graph selection, not proof of a launch)
#   switch off                      -> no sparse MQA line at all
#   switch on + f16 cache           -> "NOT ENGAGED ... no SJ-KVaRN body" (fallback with a reason)
#   switch on + SJ + --kv-tier on   -> "NOT ENGAGED ... tiered KV" (tiered storage is refused)
# Also prints (information, not asserted: the paths differ in summation order) whether greedy output equals the masked path.
B=$1; M=$2; P=$3; rc=0; D=$(mktemp -d)
COMMON="-m $M -ngl 99 --cpu-moe -c 8192 -n 64 --temp 0 --top-k 1 -s 1 -st --simple-io --no-warmup --no-display-prompt -f $P"
SJ="-ctk sjkvarn4 -ctv sjkvarn4"
run() { # name, env switch, extra args...
  n=$1; sw=$2; shift 2
  LD_LIBRARY_PATH=$B LLAMA_M5_GDP_FUSED=0 LLAMA_M5_SMQA=$sw $B/llama-cli $COMMON "$@" > $D/$n.out 2> $D/$n.err; echo $? > $D/$n.rc
  grep -a "M5-WIRE-ATTN.*\(sparse MQA\|SMQA\|NOT ENGAGED\)" $D/$n.err | sed 's/^[^[]*//' | cut -c1-140 > $D/$n.lines
}
ok() { [ "$(cat $D/$1.rc)" = 0 ] && [ -s $D/$1.out ]; }
run on 1 $SJ; run off 0 $SJ; run nosj 1; run tier 1 $SJ --kv-tier on
for n in on off nosj tier; do ok $n && echo "PASS $n: exit 0 with text" || { echo "FAIL $n: exit $(cat $D/$n.rc) or no text"; rc=1; }; done
grep -q "graph SELECTED sparse MQA" $D/on.lines && echo "PASS on+SJ selects sparse op" || { echo "FAIL on+SJ: $(cat $D/on.lines)"; rc=1; }
[ ! -s $D/off.lines ] && echo "PASS off: no sparse MQA lines" || { echo "FAIL off: $(cat $D/off.lines)"; rc=1; }
grep -q "NOT ENGAGED.*no SJ-KVaRN body" $D/nosj.lines && echo "PASS on+f16 cache falls back with a reason" || { echo "FAIL fallback: $(cat $D/nosj.lines)"; rc=1; }
grep -q "NOT ENGAGED.*tiered KV" $D/tier.lines && echo "PASS tiered KV refused" || { echo "FAIL tier: $(cat $D/tier.lines)"; rc=1; }
cmp -s <(grep -av "^\[ Prompt\|build  *:" $D/on.out) <(grep -av "^\[ Prompt\|build  *:" $D/off.out) && echo "INFO greedy text identical, sparse vs masked" || echo "INFO greedy text differs, sparse vs masked (summation order; see the KLD numbers)"
cp -r $D ${TMPDIR:-/tmp}/m5-wire-attn-engage-last 2>/dev/null; exit $rc
