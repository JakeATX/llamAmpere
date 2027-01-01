#!/usr/bin/env bash
# Opt-in Vernier two-sided tile-size (br=16 vs br=256) encode speedup & parity harness.
# Usage:
#   verify_vernier_br_parity.sh <quantize_bin> <model_bf16.gguf> <cal.ampcal> <plan.txt> <out_dir> [yaqa.ampyaqa]
# Optional env:
#   BR_BASE=16   BR_FAST=256   EXTRA_ARGS="--layers 0:0"   ALLOW_UNWEIGHTED=0
set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "Usage: $0 <llama-amp-quantize> <model_bf16.gguf> <cal.ampcal> <plan.txt> <out_dir> [yaqa.ampyaqa]" >&2
  exit 2
fi

QBIN="$1"
MODEL="$2"
CAL="$3"
PLAN="$4"
OUTDIR="$5"
YAQA="${6:-}"
BR_BASE="${BR_BASE:-16}"
BR_FAST="${BR_FAST:-256}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$OUTDIR"
COMMON_ARGS=( -m "$MODEL" --plan-file "$PLAN" --force-plan --no-resume )
if [ -n "$CAL" ] && [ "$CAL" != "NONE" ]; then
  COMMON_ARGS+=( --cal "$CAL" )
else
  COMMON_ARGS+=( --no-cal --allow-unweighted --draft-encode )
fi
if [ -n "$YAQA" ]; then
  COMMON_ARGS+=( --yaqa-file "$YAQA" )
fi

run_arm() {
  local label="$1"
  local br="$2"
  local out_gguf="$OUTDIR/${label}.gguf"
  local log="$OUTDIR/${label}.log"
  local wd="$OUTDIR/${label}.work"
  rm -rf "$wd" "$out_gguf"
  echo "=== [$label] --vernier-br $br ==="
  local t0 t1
  t0=$(date +%s.%N)
  # shellcheck disable=SC2086
  local extra_br=()
  if [ "$br" -gt 16 ]; then
    extra_br+=( --allow-coarse-vernier-br )
  fi
  AMP_AITVL_DEBUG=1 "$QBIN" "${COMMON_ARGS[@]}" "${extra_br[@]}" $EXTRA_ARGS --vernier-br "$br" --work-dir "$wd" -o "$out_gguf" > "$log" 2>&1
  t1=$(date +%s.%N)
  local wall
  wall=$(python3 -c "print(f'{float($t1) - float($t0):.2f}')")
  local ppl
  ppl=$(grep -oE 'sanity PPL=[0-9.]+' "$log" | tail -n 1 || echo "sanity PPL=n/a")
  local min_cos
  min_cos=$(grep -oE 'cos=[0-9.]+' "$log" | awk -F= 'BEGIN{m=9}{if($2+0<m)m=$2+0}END{if(m<9)printf "%.4f",m;else print "n/a"}')
  local sz
  sz=$(stat -c%s "$out_gguf")
  echo "  wall=${wall}s | bytes=${sz} | ${ppl} | min_cos=${min_cos} | log=${log}"
  echo "${label},${br},${wall},${sz},${ppl},${min_cos}" >> "$OUTDIR/summary.csv"
}

echo "arm,vernier_br,wall_sec,bytes,ppl,min_cos" > "$OUTDIR/summary.csv"
run_arm "base_br${BR_BASE}" "$BR_BASE"
run_arm "fast_br${BR_FAST}" "$BR_FAST"

python3 - "$OUTDIR/summary.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if len(rows) == 2:
    t0, t1 = float(rows[0]["wall_sec"]), float(rows[1]["wall_sec"])
    s0, s1 = int(rows[0]["bytes"]), int(rows[1]["bytes"])
    print(f"=== PARITY SUMMARY ===")
    print(f"  speedup: {t0 / t1:.2f}x ({t0:.2f}s -> {t1:.2f}s)" if t1 > 0 else "  speedup: n/a")
    print(f"  size match: {s0 == s1} ({s0} vs {s1} bytes)")
    if s0 != s1:
        sys.exit(1)
PY
echo "DONE: run full E21 KLD parity gate before flipping default vernier_br."
