#!/bin/bash
# TQFEED6 12-01 LG_TC quality gate (COORD-taichi: TQF9-LGTC-IDENT-24ink = IDENT-DIFFER, non-exact kernel -> whole-model KLD).
# Same harness as gate-elkv-kld.sh (E21 teacher-referenced KLD, chat trajectories coding / agentic / rag, KLD_STUDENT_UB_ANY), student = 24ink NQ q8d
# with the gate-q8tcpt-kld.sh 24ink shape (-c 12288 -b 512 -ub 5 -ngl 99 -fa on, SJ-KVaRN 4/4). ub 5 = a DSpark verify width (LG_TC runs at T 1..LGTC_MAX_T).
# One binary, env arms: A = default, B = GGML_CUDA_INK_LG_TC=1.
# PASS (written before data; lossless bar Jake 11-20 = whole-model KLD delta < 0.0001): KPAIR B-A on traj=3 "UNDER 1e-4" -> VERDICT PASS (-> default-on
# proposal, 24ink full was +3.26% 6/8); "OVER 1e-4" -> VERDICT FAIL-KLD = a speed-for-quality trade for Jake with numbers (Jake 11-29), not a SKIP.
# INVALID (exit 4): a cell rc != 0, harness mismatch, 'ENGAGED GGML_CUDA_INK_LG_TC:' (inklg-tc.cu:335 INFO, --verbosity 4) missing from a B log or in an A log, Xid.
# KLM-SELFNOISE (B2 12-15, shared helper selfnoise-lib.sh + selfnoise.py): A-vs-A control cells, DEFAULT ON here, SELFNOISE=0 = exactly the old gate.
#   A2 = arm A again (same bin, env, args) per trajectory; A3 = arm A at ub SNUB (default 32, or 64 when KARGS already uses 32) = batch-width noise (info).
#   Reported as the gate's own metric: |mean KLD(arm) - mean KLD(A)| vs the teacher, pooled over the trajectories (+ row-level SE, mean |row diff|, same_top flips).
#   Rule (written before data): self-noise = max(|mean delta|, 2 x row SE, worst trajectory) > 0.1 x SN_BAR (0.00001 for the 0.0001 bar) -> VERDICT INVALID-SELFNOISE (numbers on the line),
#   EXCEPT B-A more than 10 x self-noise above the bar: FAIL-KLD stands with a self-noise note (COORD 12-15). nan/empty/partial control output -> INVALID. A3 above the limit -> WARN (info).
#   Control csvs go to $O/sn (kpanel never sees them).
set -u; [[ ${PARENT_HOLDS_GPU_LOCK:-0} = 1 ]] || { echo "cardq only"; echo 'VERDICT INVALID no GPU lock'; exit 9; }
for v in $(env | grep -oE '^(GGML|LLAMA|TURBO|IK2|KLD)_[A-Z0-9_]*' || true); do unset "$v"; done
GATEBAR=0.0001   # = the 1e-4 that kpanel.py judges UNDER/OVER with (hard-coded there); SN_BAR is tied to it
SNLIB=${SELFNOISE_LIB:-$(dirname "$(readlink -f "$0")")/selfnoise-lib.sh}; if [ "${SELFNOISE:-1}" != 0 ]; then [ -s "$SNLIB" ] || { echo "VERDICT INVALID selfnoise-lib.sh missing: $SNLIB (SELFNOISE=0 runs without control cells)"; exit 4; }; . "$SNLIB"; sn_check; SN_BAR=$GATEBAR; fi
WANT_SHA=${WANT_SHA:-68cfdaa03}; BIN=${BIN:-/mnt/data/surge/wq/bins/GATEPPFLIP-68cfdaa03}; K=$BIN/llama-kld-depth; TRAJS=${TRAJS:-coding agentic rag}
[ -x $K ] || { echo "FAIL MISSING $K"; echo 'VERDICT INVALID'; exit 4; }
grep -aqs "commit=$WANT_SHA" $BIN/.rbuild2 || { echo "FAIL WRONGBIN $(head -1 $BIN/.rbuild2 2>/dev/null)"; echo 'VERDICT INVALID wrong binary'; exit 4; }
grep -aqs KLD_STUDENT_UB_ANY $K || { echo "FAIL BINCHECK: llama-kld-depth without KLD_STUDENT_UB_ANY"; echo 'VERDICT INVALID'; exit 4; }
# TQFEED6 12-01: KMODEL / EVB / ENGRE env for other files and flags (defaults = LG_TC 24ink row unchanged)
D=${KD:-/home/jakek/inke21}; M=${KMODEL:-/mnt/data/inkling2/Inkling-2-Mini-NVFP4-native-q8d.gguf}; ICT='inke21 inkling2-mini nvfp4-exact t1.0 traj'
PY=${PY:-/mnt/data/inkflags/venv/bin/python}; KPANEL=${KPANEL:-/mnt/data/surge/merge/jobs/kpanel.py}; O=${O:-/mnt/data/surge/wq/tq/out/LGTC-KLD/run-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p $O
GPU=${CUDA_VISIBLE_DEVICES:-0}; nvidia-smi --id=$GPU --query-gpu=name,power.limit,memory.used --format=csv,noheader
[ -s $M ] || { echo "FAIL MISSING $M"; echo 'VERDICT INVALID'; exit 4; }
for d in $TRAJS; do for f in $D/teacher/teacher_$d.bin $D/traj/$d.i32 $D/traj/$d.u8; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID'; exit 4; }; done; done
ARGS=${KARGS:-"-c 12288 -b 512 -ub 5 -ngl 99 -fa on -ctk sjkvarn4 -ctv sjkvarn4 -t 8"}  # TQFEED6 12-02: KARGS overrides (default unchanged)
declare -A EV=([A]='' [B]="${EVB:-GGML_CUDA_INK_LG_TC=1}"); ENGRE=${ENGRE:-'ENGAGED GGML_CUDA_INK_LG_TC:'}; echo "MODEL $M EVB ${EV[B]} ENGRE $ENGRE"
kcell() {  # <file-prefix> <env-assignments> <args> <traj>: one llama-kld-depth cell -> $1.csv.tmp + $1.log (shared by the A/B arms and the KLM-SELFNOISE control cells)
  local f=$1 ev=$2 args=$3 t=$4
  env $ev LLAMA_ARG_NO_CACHE_DISK=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$BIN KLD_MODE=read KLD_STUDENT_UB_ANY=1 \
    KLD_FULL_VOCAB=1 KLD_STRIDE=1 KLD_CONTRACT="$ICT" KLD_INPUT_IDS=$D/traj/$t.i32 KLD_SCORE_MASK=$D/traj/$t.u8 KLD_BASE=$D/teacher/teacher_$t.bin \
    KLD_OUT=$f.csv.tmp timeout -k 10 ${CELL_TMO:-1800} $K --verbosity 4 -m $M $args > $f.log 2>&1
}
XT0=$(date "+%F %T"); nbad=0; neng=0
for t in $TRAJS; do for a in A B; do
  f=$O/$a.ub5.$t; s=$(date +%s)
  kcell $f "${EV[$a]}" "$ARGS" $t
  rc=$?; [ $rc = 0 ] && mv $f.csv.tmp $f.csv || { rm -f $f.csv.tmp; nbad=$((nbad+1)); }
  e=$(grep -acE "$ENGRE" $f.log); { [ $a = B ] && [ $e -ge 1 ]; } || { [ $a = A ] && [ $e = 0 ]; } || neng=$((neng+1))
  echo "KLD $a $t rc=$rc $(( $(date +%s)-s ))s rows=$( [ -s $f.csv ] && wc -l < $f.csv) engage=$e $(grep -m1 -aE 'out of memory|failed to|abort|mismatch' $f.log)"
done; done
SNKV=""; SNUBV=""; SNSUF=""
if [ "${SELFNOISE:-1}" != 0 ] && [ $nbad = 0 ] && [ $neng = 0 ]; then   # KLM-SELFNOISE control cells (only when every main cell ran and engaged right: no spend on an INVALID row); files go to $O/sn so a malformed control csv can never reach kpanel
  sn_cost_begin; SNUBV=$(sn_pick_ub "$(sn_ub_of "$ARGS")" 32 64); ARGS3=$(sn_args_with_ub "$ARGS" $SNUBV); mkdir -p $O/sn
  for t in $TRAJS; do for c in A2 A3; do
    a3=$ARGS; ub=$(sn_ub_of "$ARGS"); [ $c = A3 ] && { a3=$ARGS3; ub=$SNUBV; }; f=$O/sn/$c.ub${ub:-x}.$t; s=$(date +%s)
    kcell $f "${EV[A]}" "$a3" $t; rc=$?; [ $rc = 0 ] && mv $f.csv.tmp $f.csv || rm -f $f.csv.tmp; sn_cell_done
    u=$(grep -m1 -aoE 'n_ubatch += [0-9]+' $f.log | grep -oE '[0-9]+$')
    echo "SELFNOISE_CELL $c $t rc=$rc $(( $(date +%s)-s ))s rows=$( [ -s $f.csv ] && wc -l < $f.csv) n_ubatch=${u:-?} engage=$(grep -acE "$ENGRE" $f.log) args='$a3'"
    [ $rc = 0 ] && [ "$(grep -acE "$ENGRE" $f.log)" = 0 ] || { echo "VERDICT INVALID selfnoise cell $c $t (rc $rc, or the lever engaged in an arm-A cell)"; echo JOB_DONE; exit 4; }
    [ -z "$ub" ] || [ "${u:-0}" = "$ub" ] || { echo "VERDICT INVALID-ENGAGE selfnoise cell $c $t (n_ubatch ${u:-?}, want $ub: the ub ladder or a clamp changed it)"; echo JOB_DONE; exit 4; }   # review minor 7
  done; done
  SNKV=$(sn_py kld $O A A2 A3 $(echo $TRAJS | wc -w)); echo "SELFNOISE $SNKV"; sn_cost_end
  [ -n "$SNKV" ] || { echo "VERDICT INVALID selfnoise score parse failed (empty helper output)"; echo JOB_DONE; exit 4; }   # never fall back silently (review MAJOR 1)
fi
$PY -I $KPANEL $O A B | tee $O/kpanel.txt
nmis=$(cat $O/*.log $O/sn/*.log 2>/dev/null | grep -ac 'mismatch')   # control-cell logs ($O/sn) included
BUS=$(nvidia-smi --id=$GPU --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | sed 's/^0000//; s/\.0$//'); nx=$(journalctl -k --since "$XT0" --no-pager 2>/dev/null | grep -i xid | grep -ci -- "$BUS"); echo "XIDCHECK: $nx"
inv=""; [ $nbad = 0 ] || inv="$inv cells_rc!=0:$nbad"; [ "$nmis" = 0 ] || inv="$inv harness_mismatch:$nmis"; [ $neng = 0 ] || inv="$inv engagement:$neng"; [ "$nx" = 0 ] || inv="$inv xid:$nx"
[ -n "$inv" ] && { echo "VERDICT INVALID$inv"; echo JOB_DONE; exit 4; }
l=$(grep 'KPAIR B-A' $O/kpanel.txt); echo "PAIR B vs A: ${l:-no rows}"; nt=$(echo $TRAJS | wc -w)
if [ -n "$SNKV" ]; then sn_judge kld $SNUBV "$SNKV bvsa=$(sn_py kpair $O/kpanel.txt)"; [ $? = 0 ] || { echo "VERDICT $SN_OUT"; echo JOB_DONE; exit 4; }; SNSUF=" ; SELFNOISE $SN_TXT"; fi   # INVALID-SELFNOISE carries self-noise, B-vs-A and bar; FAIL-STANDS (B-A > bar + 10 x self-noise) falls through to FAIL-KLD with the note
case "$l" in *traj=$nt*"UNDER 1e-4"*) echo "VERDICT PASS$SNSUF"; echo JOB_DONE; exit 0;; *traj=$nt*"OVER 1e-4"*) echo "VERDICT FAIL-KLD (trade for Jake with speed numbers, not a SKIP)$SNSUF"; echo JOB_DONE; exit 1;; esac
echo "VERDICT INVALID no complete KPAIR"; echo JOB_DONE; exit 4
