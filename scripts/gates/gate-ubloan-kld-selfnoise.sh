#!/bin/bash
# TQFEED6 12-01 UBLOAN quality gate (COORD-taichi: identity rows expected IDENT-DIFFER since the checkpoint grid moves, so whole-model KLD decides).
# Pattern = gate-elkv-kld.sh (E21 teacher-referenced KLD, chat trajectories coding / agentic / rag, KLD_STUDENT_UB_ANY), student = 10ink S34d.
# What UBLOAN changes numerically: prompt rows run at -ub 2048 instead of the 10ink preset's -ub 1024 (the KV ring/window loan only moves memory).
# Arms (one binary, UBLOAN fixed bin c474db4d2 + llama-kld-depth built from the same tree):
#   A = 10ink default: -ub 1024                 B = LLAMA_UBLOAN=1 + -ub 2048 (= LLAMA_PRESET_UB_CEILING=2048 + LLAMA_UBLOAN=1 in the server)
#   Both: -b 2048, --cpu-moe, MoE cache pinned to the same size (placement held equal, so only the ubatch shape differs), SJ-KVaRN 4/4.
# ADVFIX2 2026-12-01T23:00Z: + KLD_STUDENT_BATCH_ANY=1 (teacher refs are b512/ub512/ctx 12288; -b 2048 was refused as "batch/ubatch/context/contract length mismatch"; the waiver is in the bin since 62b809891, context + contract + exact token stream stay checked)
# LIMIT: the E21 teacher fixes n_ctx 12,288 (no 100K Inkling teacher exists), so this scores ~12K-token trajectories, each prompt split into
# 1024- vs 2048-row ubatches. It does not score a 100K prompt.
# PASS (written before data; lossless bar Jake 11-20 = whole-model KLD delta < 0.0001): KPAIR B-A on traj=3 "UNDER 1e-4" -> VERDICT PASS;
# "OVER 1e-4" -> VERDICT FAIL-KLD (a trade for Jake with the speed numbers, not an automatic SKIP: Jake 11-29).
# INVALID (exit 4): a cell rc != 0, harness mismatch, n_ubatch not 1024 in every A log / 2048 in every B log, Xid on the card.
# ADVFIX2 12-02 (COORD-taichi): ENGAGE = '[UBLOAN] on:' in the B log, nothing else (the 'KV a -> b ubatch rows' set line only shows the setting was read; llama-kld-depth has no CACHELOAN, so these rows can NOT engage UBLOAN: use the server gate ubloan-srv-kld). Old note: '[UBLOAN] on:' presence in B is logged as info (the loan is a server prompt-path feature; the numeric change is the ubatch shape).
# KLM-SELFNOISE (B2 12-15, shared helper selfnoise-lib.sh + selfnoise.py): A-vs-A control cells, DEFAULT ON here, SELFNOISE=0 = exactly the old gate.
#   A2 = arm A again (same bin, env, args, ub) per trajectory; A3 = arm A at ub SNUB (default = arm B's ub, so A3-A is the pure batch-width effect of the lever).
#   Reported as the gate's own metric: |mean KLD(arm) - mean KLD(A)| vs the teacher, pooled over the trajectories (+ row-level SE, mean |row diff|, same_top flips).
#   Rule (written before data): self-noise = max(|mean delta|, 2 x row SE, worst trajectory) > 0.1 x SN_BAR (0.00001 for the 0.0001 bar) -> VERDICT INVALID-SELFNOISE (numbers on the line),
#   EXCEPT B-A more than 10 x self-noise above the bar: FAIL-KLD stands with a self-noise note (COORD 12-15). nan/empty/partial control output -> INVALID. A3 above the limit -> WARN (info).
#   Control csvs go to $O/sn (kpanel never sees them).
set -u; [[ ${PARENT_HOLDS_GPU_LOCK:-0} = 1 ]] || { echo "cardq only"; echo 'VERDICT INVALID no GPU lock'; exit 9; }
for v in $(env | grep -oE '^(GGML|LLAMA|TURBO|IK2|KLD)_[A-Z0-9_]*' || true); do unset "$v"; done
GATEBAR=0.0001   # = the 1e-4 that kpanel.py judges UNDER/OVER with (hard-coded there); SN_BAR is tied to it
SNLIB=${SELFNOISE_LIB:-$(dirname "$(readlink -f "$0")")/selfnoise-lib.sh}; if [ "${SELFNOISE:-1}" != 0 ]; then [ -s "$SNLIB" ] || { echo "VERDICT INVALID selfnoise-lib.sh missing: $SNLIB (SELFNOISE=0 runs without control cells)"; exit 4; }; . "$SNLIB"; sn_check; SN_BAR=$GATEBAR; fi
WANT_SHA=${WANT_SHA:-c474db4d2}; BIN=${BIN:-/mnt/data/surge/wq/bins/UBLOAN-KLD-c474db4d2}; K=$BIN/llama-kld-depth; TRAJS=${TRAJS:-coding agentic rag}
[ -x $K ] || { echo "FAIL MISSING $K"; echo 'VERDICT INVALID'; exit 4; }
grep -aqs "commit=$WANT_SHA" $BIN/.rbuild2 || { echo "FAIL WRONGBIN $(head -1 $BIN/.rbuild2 2>/dev/null)"; echo 'VERDICT INVALID wrong binary'; exit 4; }
D=${KD:-/home/jakek/inke21}; M=${KMODEL:-/mnt/data/inksmall/enc/Inkling-2-Mini-S34d-fold.gguf};  # TQFEED6 12-01: KMODEL/UBA/UBB/MOEMIB env for the 12ink row (default = 10ink row unchanged)
 ICT='inke21 inkling2-mini nvfp4-exact t1.0 traj'
PY=${PY:-/mnt/data/inkflags/venv/bin/python}; KPANEL=${KPANEL:-/mnt/data/surge/merge/jobs/kpanel.py}; O=${O:-/mnt/data/surge/wq/tq/out/UBLOAN-KLD/run-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p $O
GPU=${CUDA_VISIBLE_DEVICES:-0}; nvidia-smi --id=$GPU --query-gpu=name,power.limit,memory.used --format=csv,noheader
[ -s $M ] || { echo "FAIL MISSING $M"; echo 'VERDICT INVALID'; exit 4; }
for d in $TRAJS; do for f in $D/teacher/teacher_$d.bin $D/traj/$d.i32 $D/traj/$d.u8; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID'; exit 4; }; done; done
# TQFEED6 12-02 (COORD-taichi): LLAMA_INK_CACHE_LOAN=0 disabled UBLOAN ("LLAMA_UBLOAN=1 but not used" in all 6 B cells of the 12-02 03:4xZ runs).
# Cache loan stays ON (preset default) in both arms; the MoE cache size is held equal by --moe-cache-mib only.
PRE="LLAMA_DEEPCTX_LADDER=1 GGML_CUDA_VRAM_CAP_CEIL_MIB=23552"
ARGS="-c 12288 -b 2048 --cpu-moe --op-offload -ngl 99 -fa on -ctk sjkvarn4 -ctv sjkvarn4 -t 8 --moe-cache-mib ${MOEMIB:-3072}"
# TQFEED6 12-01 NANTRI: KARGS replaces ARGS, ARMS limits the arms (default A B), NANTRI=1 = finite/non-finite triage only (no KLD verdict).
[ -n "${KARGS:-}" ] && ARGS="$KARGS"; ARMS=${ARMS:-A B}; echo "ARGS $ARGS ARMS $ARMS NANTRI ${NANTRI:-0}"
declare -A EV=([A]='' [B]='LLAMA_UBLOAN=1') UB=([A]=${UBA:-1024} [B]=${UBB:-2048})
kcell() {  # <file-prefix> <env-assignments> <ub> <traj>: one llama-kld-depth cell -> $1.csv.tmp + $1.log (shared by the A/B arms and the KLM-SELFNOISE control cells)
  local f=$1 ev=$2 ub=$3 t=$4
  env $PRE $ev LLAMA_ARG_NO_CACHE_DISK=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$BIN KLD_MODE=read KLD_STUDENT_UB_ANY=1 KLD_STUDENT_BATCH_ANY=1 \
    KLD_FULL_VOCAB=1 KLD_STRIDE=1 KLD_CONTRACT="$ICT" KLD_INPUT_IDS=$D/traj/$t.i32 KLD_SCORE_MASK=$D/traj/$t.u8 KLD_BASE=$D/teacher/teacher_$t.bin \
    KLD_OUT=$f.csv.tmp timeout -k 10 ${CELL_TMO:-1200} $K --verbosity 4 -m $M $ARGS -ub $ub > $f.log 2>&1
}
XT0=$(date "+%F %T"); nbad=0; nub=0; neB=0; neA=0  # TQFEED6 12-02 engage rule (ADVFIX2 12-02 replaces it: engage line = '[UBLOAN] on:' ONLY; the ubloan_set 'KV a -> b' line alone is NOT engagement. llama-kld-depth has no CACHELOAN, so these rows cannot engage UBLOAN; the server gate advfix2/ubsrv decides): every B cell ubloan_on>=1 and no "not used" line, else INVALID-ENGAGE; any A cell ubloan_on>=1 -> NOT-ENGAGED (no contrast)
for t in $TRAJS; do for a in $ARMS; do
  f=$O/$a.ub${UB[$a]}.$t; s=$(date +%s)  # TQFEED6 12-02: kpanel.py parses <arm>.<ub>.<traj>.csv (was $a.$t = no KPAIR)
  kcell $f "${EV[$a]}" ${UB[$a]} $t
  rc=$?; [ $rc = 0 ] && mv $f.csv.tmp $f.csv || { rm -f $f.csv.tmp; nbad=$((nbad+1)); }
  u=$(grep -m1 -aoE 'n_ubatch += [0-9]+' $f.log | grep -oE '[0-9]+$'); [ "${u:-0}" = "${UB[$a]}" ] || nub=$((nub+1))
  echo "KLD $a $t rc=$rc $(( $(date +%s)-s ))s rows=$( [ -s $f.csv ] && wc -l < $f.csv) n_ubatch=${u:-?} ubloan_on=$(grep -ac '\[UBLOAN\] on:' $f.log) ubloan_unused=$(grep -aci 'UBLOAN.*not used\|UBLOAN.*unused' $f.log) $(grep -m1 -aE 'out of memory|out of VRAM|failed to|abort|mismatch' $f.log)"
  [ $rc = 0 ] && [ "${u:-0}" = "${UB[$a]}" ] || { echo "FAILFAST $a $t (rc $rc, n_ubatch ${u:-?}): $(grep -m2 -aE 'out of memory|out of VRAM|failed to|abort|mismatch|error' $f.log | tr '\n' ' ' | cut -c1-240)"; if [ "${NANTRI:-0}" = 1 ] && grep -aq "non-finite" $f.log; then echo "NANTRI $a $t NONFINITE: $(grep -m1 -a non-finite $f.log | cut -c1-160)"; echo "VERDICT NONFINITE"; else echo "VERDICT INVALID cell $a $t"; fi; echo JOB_DONE; exit 4; }
  eo=$(grep -ac '\[UBLOAN\] on:' $f.log); eu=$(grep -aci 'UBLOAN.*not used\|UBLOAN.*unused' $f.log)
  if [ $a = B ]; then { [ "$eo" -ge 1 ] && [ "$eu" = 0 ]; } || { neB=$((neB+1)); echo "ENGAGE-FAIL B $t ubloan_on=$eo unused=$eu"; }; else [ "$eo" -ge 1 ] && { neA=$((neA+1)); echo "ENGAGE-A $t ubloan_on=$eo (A must not engage)"; }; fi
  [ "${SMOKE:-0}" = 1 ] && [ $a = B ] && { echo "SMOKE engage B=$([ $neB = 0 ] && echo YES || echo NO) A_engaged=$neA"; }
  [ "${SMOKE:-0}" = 1 ] && [ $a = B ] && { echo "SMOKE stop after the first A+B pair"; exit 0; }
done; done
[ "${NANTRI:-0}" = 1 ] && { echo "NANTRI all cells finite ($TRAJS x $ARMS)"; echo "VERDICT FINITE"; echo JOB_DONE; exit 0; }
SNKV=""; SNUBV=""; SNSUF=""
if [ "${SELFNOISE:-1}" != 0 ] && [[ " $ARMS " == *" A "* ]] && [ $nbad = 0 ] && [ $nub = 0 ] && [ $neB = 0 ] && [ $neA = 0 ]; then   # KLM-SELFNOISE control cells (only when every main cell ran and engaged right: no spend on an INVALID row); files go to $O/sn so a malformed control csv can never reach kpanel
  sn_cost_begin; SNUBV=$(sn_pick_ub "${UB[A]}" "${UB[B]}" 512); mkdir -p $O/sn   # NOTE: llama-kld-depth cannot engage UBLOAN, so A3 (arm A at B's ub) is numerically ~B: WARN-UBNOISE then mostly restates B-A
  for t in $TRAJS; do for c in A2 A3; do
    ub=${UB[A]}; [ $c = A3 ] && ub=$SNUBV; f=$O/sn/$c.ub$ub.$t; s=$(date +%s)
    kcell $f "${EV[A]}" $ub $t; rc=$?; [ $rc = 0 ] && mv $f.csv.tmp $f.csv || rm -f $f.csv.tmp; sn_cell_done
    u=$(grep -m1 -aoE 'n_ubatch += [0-9]+' $f.log | grep -oE '[0-9]+$')
    echo "SELFNOISE_CELL $c $t rc=$rc $(( $(date +%s)-s ))s rows=$( [ -s $f.csv ] && wc -l < $f.csv) n_ubatch=${u:-?} ubloan_on=$(grep -ac '\[UBLOAN\] on:' $f.log)"
    [ $rc = 0 ] && [ "${u:-0}" = "$ub" ] || { echo "VERDICT INVALID-ENGAGE selfnoise cell $c $t (rc $rc, n_ubatch ${u:-?}, want $ub)"; echo JOB_DONE; exit 4; }
  done; done
  SNKV=$(sn_py kld $O A A2 A3 $(echo $TRAJS | wc -w)); echo "SELFNOISE $SNKV"; sn_cost_end
  [ -n "$SNKV" ] || { echo "VERDICT INVALID selfnoise score parse failed (empty helper output)"; echo JOB_DONE; exit 4; }   # never fall back silently (review MAJOR 1)
fi
$PY -I $KPANEL $O A B | tee $O/kpanel.txt
nmis=$(cat $O/*.log $O/sn/*.log 2>/dev/null | grep -ac 'mismatch')   # control-cell logs ($O/sn) included
BUS=$(nvidia-smi --id=$GPU --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | sed 's/^0000//; s/\.0$//'); nx=$(journalctl -k --since "$XT0" --no-pager 2>/dev/null | grep -i xid | grep -ci -- "$BUS"); echo "XIDCHECK: $nx"
inv=""; [ $nbad = 0 ] || inv="$inv cells_rc!=0:$nbad"; [ "$nmis" = 0 ] || inv="$inv harness_mismatch:$nmis"; [ $nub = 0 ] || inv="$inv n_ubatch:$nub"; [ "$nx" = 0 ] || inv="$inv xid:$nx"
[ $neB = 0 ] || inv="$inv engage_B_missing:$neB"
[ $neA = 0 ] || { echo "VERDICT NOT-ENGAGED (A arm engaged UBLOAN in $neA cells: no contrast)"; echo JOB_DONE; exit 4; }
[ -n "$inv" ] && { echo "VERDICT INVALID$inv"; echo JOB_DONE; exit 4; }
l=$(grep 'KPAIR B-A' $O/kpanel.txt); echo "PAIR B vs A: ${l:-no rows}"; nt=$(echo $TRAJS | wc -w)
if [ -n "$SNKV" ]; then sn_judge kld $SNUBV "$SNKV bvsa=$(sn_py kpair $O/kpanel.txt)"; [ $? = 0 ] || { echo "VERDICT $SN_OUT"; echo JOB_DONE; exit 4; }; SNSUF=" ; SELFNOISE $SN_TXT"; fi   # INVALID-SELFNOISE carries self-noise, B-vs-A and bar; FAIL-STANDS (B-A > bar + 10 x self-noise) falls through to FAIL-KLD with the note
case "$l" in *traj=$nt*"UNDER 1e-4"*) echo "VERDICT PASS$SNSUF"; echo JOB_DONE; exit 0;; *traj=$nt*"OVER 1e-4"*) echo "VERDICT FAIL-KLD (trade for Jake with speed numbers, not a SKIP)$SNSUF"; echo JOB_DONE; exit 1;; esac
echo "VERDICT INVALID no complete KPAIR"; echo JOB_DONE; exit 4
