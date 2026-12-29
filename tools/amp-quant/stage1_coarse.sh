#!/usr/bin/env bash
# stage1_coarse.sh - Stage 1 of the default encode workflow (coarse calibration -> sensitivity map -> scalar sketch).
#
#   Stage 1 (minutes): 32K-64K balanced tokens, diagonal statistics only, measured per-tensor KLD probes
#                      -> <out>/stage1.ampcal (< 50 MB) + stage1.ampcal.sens.txt + scalar sketch GGUF + exact trellis plan.
#   Stage 2 (hours, only for the final file): full 1M calibration + trellis encode of the plan Stage 1 picked
#                      (llama-amp-quantize ... --plan-file <out>/sketch.gguf.trellis-plan.txt, no --scalar-sketch).
#
# Usage: stage1_coarse.sh -m MODEL.gguf -o OUTDIR -c CORPUS_DIR (--bpw X | --target-bytes N) [--bin DIR] [--tokens N]
#                         [--ngl N] [--cal-args "..."] [--q-args "..."] [--skip-sketch]
#   CORPUS_DIR holds stage1_cal.txt + stage1_probe.txt from stage1_corpus.py.
#   Runs are bit-reproducible only with the same GPU/host layer split: auto placement follows free VRAM, so pin it
#   with --ngl N to repeat a run; the split each run used is saved to <out>/stage1.placement.txt.
set -euo pipefail
BIN=""; MODEL=""; OUT=""; CORPUS=""; BPW=""; TB=""; TOKENS=65536; CAL_ARGS=""; Q_ARGS=""; SKIP_SKETCH=0; NGL=""
while [ $# -gt 0 ]; do
  case "$1" in
    -m) MODEL=$2; shift 2;; -o) OUT=$2; shift 2;; -c) CORPUS=$2; shift 2;; --bin) BIN=$2; shift 2;;
    --bpw) BPW=$2; shift 2;; --target-bytes) TB=$2; shift 2;; --tokens) TOKENS=$2; shift 2;;
    --cal-args) CAL_ARGS=$2; shift 2;; --q-args) Q_ARGS=$2; shift 2;; --skip-sketch) SKIP_SKETCH=1; shift;; --ngl) NGL=$2; shift 2;;
    -h|--help) sed -n 2,13p "$0"; exit 0;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$MODEL" ] && [ -n "$OUT" ] && [ -n "$CORPUS" ] || { sed -n 2,13p "$0"; exit 2; }
[ "$SKIP_SKETCH" = 1 ] || [ -n "$BPW$TB" ] || { echo "need --bpw or --target-bytes" >&2; exit 2; }
BIN=${BIN:-$(dirname "$(command -v llama-amp-cal || echo ./llama-amp-cal)")}
for f in "$CORPUS/stage1_cal.txt" "$CORPUS/stage1_probe.txt" "$BIN/llama-amp-cal" "$BIN/llama-amp-quantize"; do
  [ -e "$f" ] || { echo "missing $f" >&2; exit 2; }
done
mkdir -p "$OUT"
ts() { date -u +%FT%TZ; }
t0=$(date +%s)
echo "[stage1] $(ts) cal: $MODEL tokens=$TOKENS"
# shellcheck disable=SC2086
"$BIN/llama-amp-cal" -m "$MODEL" -o "$OUT/stage1.ampcal" --coarse-cal --tokens "$TOKENS" \
  -f "$CORPUS/stage1_cal.txt" --probe-file "$CORPUS/stage1_probe.txt" ${NGL:+-ngl "$NGL"} $CAL_ARGS 2>&1 | tee "$OUT/stage1_cal.log"
t1=$(date +%s)
grep -E 'offloaded [0-9]+/[0-9]+ layers to GPU' "$OUT/stage1_cal.log" > "$OUT/stage1.placement.txt" || true
echo "[stage1] placement: $(tr '\n' ' ' < "$OUT/stage1.placement.txt")"
echo "[stage1] $(ts) cal done in $((t1 - t0)) s, $(stat -c %s "$OUT/stage1.ampcal") bytes"
# A partial sensitivity map (probes skipped or failed) would silently steer the plan: stop here instead.
if grep -aq 'PROBE INCOMPLETE' "$OUT/stage1_cal.log"; then
  echo "[stage1] ERROR: $(grep -a -m1 'PROBE INCOMPLETE' "$OUT/stage1_cal.log" | sed 's/^.*PROBE INCOMPLETE: //')" >&2
  echo "[stage1] the map is partial; fix the cause (e.g. host RAM, see the log) and rerun: the probe journal resumes it" >&2
  exit 3
fi
[ "$SKIP_SKETCH" = 1 ] && exit 0
SIZE=(); [ -n "$BPW" ] && SIZE=(--bpw "$BPW"); [ -n "$TB" ] && SIZE=(--target-bytes "$TB")
# shellcheck disable=SC2086
"$BIN/llama-amp-quantize" -m "$MODEL" --cal "$OUT/stage1.ampcal" "${SIZE[@]}" --scalar-sketch --no-yaqa \
  --floor-meter-tensors -o "$OUT/sketch.gguf" --work-dir "$OUT/wd" $Q_ARGS 2>&1 | tee "$OUT/stage1_sketch.log"
t2=$(date +%s)
echo "[stage1] $(ts) sketch done in $((t2 - t1)) s: $OUT/sketch.gguf ($(stat -c %s "$OUT/sketch.gguf") bytes)," \
     "trellis plan $OUT/sketch.gguf.trellis-plan.txt; total $((t2 - t0)) s"
