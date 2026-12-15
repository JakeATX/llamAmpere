#!/bin/bash
# KLM-SELFNOISE shared helper for the KLD gates (source it: . "$(dirname "$0")/selfnoise-lib.sh").
# One implementation for gate-pplkld / gate-ubloan-kld / gate-lgtc-kld (-selfnoise copies). Logic lives in selfnoise.py.
#   SELFNOISE=0   switches the control cells off (default ON in the -selfnoise copies). Off = no extra cells, no extra output line.
#   SN_BAR        the gate bar. The -selfnoise gates SET it from their own bar variable (GATEBAR, the number they judge with), an env SN_BAR is ignored there; INVALID when self-noise > 0.1 x SN_BAR, unless B-vs-A is
#                 more than 10 x self-noise above the bar (then the FAIL stands: FAIL-STANDS, COORD call 12-15)
#   SNUB          override the other-ub width of the A3 cell
# Cells: A2 = arm A again (same bin, same env, same args); A3 = arm A at another ubatch width. Both are scored exactly like the B arm.
# Cost: every control cell is one more arm-A-sized run; sn_cost_end prints wall seconds and GPU-h.
SN_LIBDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SN_PYFILE=${SN_PYFILE:-$SN_LIBDIR/selfnoise.py}
SN_BAR=${SN_BAR:-0.0001}
SN_T_START=$(date +%s); SN_C0=; SN_CELLS=0
sn_on() { [ "${SELFNOISE:-1}" != 0 ]; }
sn_py() { python3 -I "$SN_PYFILE" "$@"; }
# sn_check: call once at the top; INVALID (exit 4) when SELFNOISE is on but the python helper is missing (never silently skip)
sn_check() { sn_on || return 0; [ -s "$SN_PYFILE" ] || { echo "VERDICT INVALID selfnoise helper missing: $SN_PYFILE (set SELFNOISE=0 to run without the control cells)"; exit 4; }; }
# sn_ub_of "<args>" -> the LAST ubatch value in the arg string (llama takes the last one; forms: -ub N, --ubatch-size N, -ub=N, --ubatch-size=N); empty when none
sn_ub_of() { echo "$1" | awk '{ for (i = 1; i <= NF; i++) { if (($i == "-ub" || $i == "--ubatch-size") && $(i+1) ~ /^[0-9]+$/) { v = $(i+1); i++ } else if ($i ~ /^(-ub|--ubatch-size)=[0-9]+$/) { split($i, p, "="); v = p[2] } } if (v != "") print v }'; }
# sn_args_with_ub "<args>" <ub> -> the arg string with EVERY ubatch flag (incl. adjacent duplicates and the =N forms) dropped and one "-ub <ub>" appended (last wins in llama)
sn_args_with_ub() { printf '%s -ub %s' "$(echo "$1" | awk '{ o = ""; for (i = 1; i <= NF; i++) { if ($i == "-ub" || $i == "--ubatch-size") { i++; continue } if ($i ~ /^(-ub|--ubatch-size)=/) continue; o = o (o == "" ? "" : " ") $i } print o }')" "$2" | sed 's/^ *//'; }
# sn_pick_ub <current-ub> <primary> <secondary> -> $SNUB, else <primary> unless it equals the current ub (then <secondary>)
sn_pick_ub() { if [ -n "${SNUB:-}" ]; then echo "$SNUB"; elif [ "${1:-}" = "$2" ]; then echo "$3"; else echo "$2"; fi; }
sn_cost_begin() { SN_C0=$(date +%s); }
sn_cell_done() { SN_CELLS=$((SN_CELLS+1)); }
# sn_cost_end: SELFNOISE_COST line (control cells vs the main cells before them)
sn_cost_end() { local now main sn; now=$(date +%s); main=$((SN_C0-SN_T_START)); sn=$((now-SN_C0)); [ $main -gt 0 ] || main=1
  echo "SELFNOISE_COST control_cells=$SN_CELLS control_secs=$sn main_secs_before=$main extra=$(python3 -I -c "import sys; print('%.1f' % (100.0*float(sys.argv[1])/float(sys.argv[2])))" $sn $main)% control_gpu_h=$(python3 -I -c "import sys; print('%.3f' % (float(sys.argv[1])/3600.0))" $sn) (SELFNOISE=0 skips them)"; }
# sn_judge <mode ppl|kld> <ub> "<key=value line from selfnoise.py, plus bvsa=<B-vs-A number> [want=N]>"
#   prints SELFNOISE_VERDICT <status> ..., sets SN_STATUS (first word), SN_OUT (full text) and SN_TXT (text for a verdict line:
#   OK word dropped, WARN-X written WARN X), returns 4 on INVALID-*, 0 otherwise (incl. FAIL-STANDS)
sn_judge() { local mode=$1 ub=$2 kv=$3 args=() w out rc
  read -ra words <<< "$kv"; for w in "${words[@]}"; do args+=("--${w%%=*}" "${w#*=}"); done   # read -ra: no globbing of the values
  out=$(sn_py verdict --bar "$SN_BAR" --mode "$mode" --ubn "$ub" "${args[@]}" 2>&1); rc=$?
  [ -n "$out" ] || { out="INVALID-SELFNOISE verdict helper produced no output (rc $rc)"; rc=4; }
  case "$out" in INVALID*) rc=4;; esac
  SN_STATUS=${out%% *}; SN_OUT=$out; SN_TXT=$out; [ "$SN_STATUS" = OK ] && SN_TXT=${out#OK }; SN_TXT=${SN_TXT/WARN-UBNOISE/WARN UBNOISE}; SN_TXT=${SN_TXT/WARN-NONDET/WARN NONDET}; echo "SELFNOISE_VERDICT $out"; return $rc; }
