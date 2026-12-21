#!/bin/bash
# Model-level check of the NemoChonk sparse MQA wiring (M5-WIRE-ATTN / SMQA-NANO). Needs a Nano GGUF and a GPU.
#   usage: m5-wire-attn-engage.sh <bin dir> <model.gguf> <text file, >= 6,144 tokens>
# Runs llama-kld-depth at decode width (KLD_SCORE_BATCH=1) past the SJ-KVaRN seal boundary (~4,864) so the sparse op
# executes on real decode steps reading both ring rows and sealed body records (not just the startup reserve graph).
# Every run must finish with exit status 0; sparse MQA is scored against the SMQA=0 reference at identical batch width.
# Asserts, on the sparse MQA lines only (GDP fusion is switched off for these runs):
#   switch on + SJ-KVaRN cache      -> "graph SELECTED sparse MQA", non-empty 4864-6144 post-seal bin, and 0 <= KLD < 0.005 vs off (catches zeros/bad rot)
#   switch off                      -> no sparse MQA line at all
#   switch invalid ("off")          -> warning ignored, stays off (no graph SELECTED)
#   switch on + f16 cache           -> "NOT ENGAGED ... no SJ-KVaRN body" (fallback with a reason)
#   switch on + SJ + --kv-tier on   -> "NOT ENGAGED ... tiered KV" (tiered storage is refused)
set -u
if [ "$#" -lt 3 ]; then
  echo "usage: $0 <bin dir> <model.gguf> <text file, >= 6,144 tokens>" >&2
  exit 2
fi
B=$1; M=$2; P=$3; rc=0; D=$(mktemp -d)
LAST="${TMPDIR:-/tmp}/m5-wire-attn-engage-last"
trap 'rm -rf "$LAST"; cp -r "$D" "$LAST" 2>/dev/null || true; rm -rf "$D"' EXIT
SJ="-ctk sjkvarn4 -ctv sjkvarn4"
run_write() { # name, env switch, extra args...
  n=$1; sw=$2; shift 2
  LD_LIBRARY_PATH=$B LLAMA_M5_GDP_FUSED=0 LLAMA_M5_SMQA=$sw KLD_SCORE_BATCH=1 KLD_FULL_VOCAB=1 \
      KLD_MODE=write KLD_BASE=$D/$n.bin KLD_STRIDE=64 KLD_MAX_TOKENS=6144 \
      $B/llama-kld-depth -m $M -f $P -c 8192 -b 512 -ub 512 -ngl 99 --cpu-moe "$@" > $D/$n.out 2> $D/$n.err; echo $? > $D/$n.rc
  grep -a "M5-WIRE-ATTN.*\(sparse MQA\|SMQA\|NOT ENGAGED\)" $D/$n.out $D/$n.err | sed 's/^[^[]*\[/[/' | cut -c1-180 > $D/$n.lines
}
run_read() { # name, env switch, base bin, extra args...
  n=$1; sw=$2; base=$3; shift 3
  LD_LIBRARY_PATH=$B LLAMA_M5_GDP_FUSED=0 LLAMA_M5_SMQA=$sw KLD_SCORE_BATCH=1 KLD_FULL_VOCAB=1 \
      KLD_MODE=read KLD_BASE=$base KLD_STRIDE=64 KLD_MAX_TOKENS=6144 KLD_BINS=2048,4864,6144 \
      $B/llama-kld-depth -m $M -f $P -c 8192 -b 512 -ub 512 -ngl 99 --cpu-moe "$@" > $D/$n.out 2> $D/$n.err; echo $? > $D/$n.rc
  grep -a "M5-WIRE-ATTN.*\(sparse MQA\|SMQA\|NOT ENGAGED\)" $D/$n.out $D/$n.err | sed 's/^[^[]*\[/[/' | cut -c1-180 > $D/$n.lines
}
run_fast() { # name, env switch, extra args... (graph-selection/fallback checks only)
  n=$1; sw=$2; shift 2
  LD_LIBRARY_PATH=$B LLAMA_M5_GDP_FUSED=0 LLAMA_M5_SMQA=$sw \
      KLD_MODE=write KLD_BASE=$D/$n.bin KLD_STRIDE=64 KLD_MAX_TOKENS=3000 \
      $B/llama-kld-depth -m $M -f $P -c 4096 -b 512 -ub 512 -ngl 99 --cpu-moe "$@" > $D/$n.out 2> $D/$n.err; echo $? > $D/$n.rc
  grep -a "M5-WIRE-ATTN.*\(sparse MQA\|SMQA\|NOT ENGAGED\)" $D/$n.out $D/$n.err | sed 's/^[^[]*\[/[/' | cut -c1-180 > $D/$n.lines
}
ok_bin() { [ "$(cat $D/$1.rc)" = 0 ] && [ -s $D/$1.bin ]; }
run_write off 0 $SJ
run_read on 1 $D/off.bin $SJ
run_fast bad off $SJ
run_fast nosj 1 -ctk f16 -ctv f16
run_fast tier 1 $SJ --kv-tier on
for n in off bad nosj tier; do ok_bin $n && echo "PASS $n: exit 0 with a record file" || { echo "FAIL $n: exit $(cat $D/$n.rc) or no record file"; rc=1; }; done
[ "$(cat $D/on.rc)" = 0 ] && echo "PASS on: exit 0" || { echo "FAIL on: exit $(cat $D/on.rc)"; rc=1; }
grep -q "graph SELECTED sparse MQA.*width=decode-1" $D/on.lines && echo "PASS on+SJ selects decode-1 sparse op" || { echo "FAIL on+SJ: $(cat $D/on.lines)"; rc=1; }
bad_fb=$(grep "NOT ENGAGED" $D/on.lines | grep -vE "prefill gather is opt-in|masked tiled pass preferred" || true)
[ -z "$bad_fb" ] && echo "PASS on+SJ: no unexpected fallback reason" || { echo "FAIL on+SJ unexpected fallback: $bad_fb"; rc=1; }
[ ! -s $D/off.lines ] && echo "PASS off: no sparse MQA lines" || { echo "FAIL off: $(cat $D/off.lines)"; rc=1; }
grep -q "ignoring invalid LLAMA_M5_SMQA='off'" $D/bad.lines && ! grep -q "graph SELECTED" $D/bad.lines && echo "PASS invalid switch ignored" || { echo "FAIL bad: $(cat $D/bad.lines)"; rc=1; }
grep -q "NOT ENGAGED.*no SJ-KVaRN body" $D/nosj.lines && echo "PASS on+f16 cache falls back with a reason" || { echo "FAIL fallback: $(cat $D/nosj.lines)"; rc=1; }
grep -q "NOT ENGAGED.*tiered KV" $D/tier.lines && echo "PASS tiered KV refused" || { echo "FAIL tier: $(cat $D/tier.lines)"; rc=1; }
all_kld=$(grep -ah "^ALL " $D/on.out $D/on.err | head -n 1 | awk '{print $3}')
if [ -n "$all_kld" ] && awk -v v="$all_kld" 'BEGIN{exit !(v ~ /^[0-9.eE+-]+$/ && v >= 0 && v < 0.005)}'; then
  echo "PASS on KLD sanity vs off (0 <= ALL mean_kld=$all_kld < 0.005; note: >= 0.0001 means lossless parity is NOT proven)"
else
  echo "FAIL on KLD sanity vs off (ALL mean_kld=${all_kld:-missing})"; rc=1
fi
seal_row=$(grep -ah "^4864-6144 " $D/on.out $D/on.err | head -n 1 || true)
seal_n=$(printf '%s\n' "$seal_row" | awk '{print $2}')
seal_kld=$(printf '%s\n' "$seal_row" | awk '{print $3}')
if [ -n "$seal_n" ] && [ -n "$seal_kld" ] && awk -v n="$seal_n" -v v="$seal_kld" 'BEGIN{exit !(n ~ /^[0-9]+$/ && n > 0 && v ~ /^[0-9.eE+-]+$/ && v >= 0 && v < 0.005)}'; then
  echo "PASS post-seal bin 4864-6144 executed (n=$seal_n, 0 <= mean_kld=$seal_kld < 0.005)"
else
  echo "FAIL post-seal bin 4864-6144 missing or out of bounds (n=${seal_n:-missing}, mean_kld=${seal_kld:-missing}; ensure prompt >= 6,144 tokens)"; rc=1
fi
exit $rc
