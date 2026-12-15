#!/bin/bash
# TQFEED6 12-02 (COORD-taichi GO): short flag-off vs flag-on KLD for a lever whose A/B reply text diverges (PERROUND rows), any model llama-perplexity loads.
# Same binary, env arms: A = EVA (default ''), B = EVB. A writes its logits (--kl-divergence-base), B is scored against them (--kl-divergence).
# KLD(B || A) directly, so it bounds the whole-model KLD delta vs a teacher (Jake 11-20: lossless = delta < 0.0001; rounding is not loss).
# PASS = Mean KLD < 0.0001 and the engage regex ENGRE in the B log and not in the A log. OVER = FAIL-KLD (a trade for Jake with numbers, not a SKIP).
# INVALID: rc != 0, no 'Mean    KLD' line, engage mismatch, wrong binary.
# SCOPE (TESTABLE88 12-03, COORD-taichi): this is a one-sided SCREEN. PASS (KLD(B||A) < 0.0001) is enough for lossless. FAIL-KLD is NOT a
#   lossless verdict and not by itself a trade: batch-width rounding alone gives KLD(B||A) ~0.0005 here (24dense ub256 vs ub1 = 0.000529),
#   so a lever that only moves rounding fails this screen. On FAIL-KLD the decision row is h/t88-teacher27-kld2.sh: delta vs the 27B BF16
#   teacher with a block-bootstrap error bar (Jake 11-20/11-24 rule). ub 1 and ub 2 giving byte-identical logits is real (decode mmv is
#   column-independent there; ub 2 ran 2.2x faster), not a harness fault.
# KLM-SELFNOISE (B2 12-15, shared helper selfnoise-lib.sh + selfnoise.py; supersedes the inline T88-KLM block of gate-pplkld.sh): A-vs-A control cells
#   before the verdict, DEFAULT ON here, SELFNOISE=0 = exactly the old two-arm gate (no control cells). Same rule as T88-KLM, written before data:
#   A2 = arm A again (same bin, same EVA, same KARGS) scored against A's logits -> self KLD + same-top-1 = the gate's own run-to-run noise.
#   A3 = arm A at another ubatch (SNUB, default 256, or 512 when KARGS already uses 256) -> batch-width KLD + top-1 (printed as info).
#   self KLD(A2||A) > 0.1 x SN_BAR (0.00001 for the 0.0001 bar) -> VERDICT INVALID-SELFNOISE (numbers on the line), EXCEPT when mean KLD(B||A) is more than
#   10 x self-noise above the bar: then FAIL-KLD stands with a self-noise note (COORD 12-15: a clear FAIL is never hidden). A3 above the limit -> WARN UBNOISE.
set -u; [[ ${PARENT_HOLDS_GPU_LOCK:-0} = 1 ]] || { echo "cardq only"; echo 'VERDICT INVALID no GPU lock'; exit 9; }
GATEBAR=0.0001   # the bar this gate judges with (PASS = mean KLD < GATEBAR); SN_BAR is tied to it
SNLIB=${SELFNOISE_LIB:-$(dirname "$(readlink -f "$0")")/selfnoise-lib.sh}; if [ "${SELFNOISE:-1}" != 0 ]; then [ -s "$SNLIB" ] || { echo "VERDICT INVALID selfnoise-lib.sh missing: $SNLIB (SELFNOISE=0 runs without control cells)"; exit 4; }; . "$SNLIB"; sn_check; SN_BAR=$GATEBAR; fi
EVA=${EVA:-}; EVB=${EVB:?EVB}; ENGRE=${ENGRE:?ENGRE}
for v in $(env | grep -oE '^(GGML|LLAMA|TURBO|IK2|KLD)_[A-Z0-9_]*' || true); do unset "$v"; done
BIN=${BIN:?BIN}; WANT_SHA=${WANT_SHA:?WANT_SHA}; M=${KMODEL:?KMODEL}; P=$BIN/llama-perplexity
TXT=${TXT:-/mnt/data/inkflags/data/wiki.test.raw}; CHUNKS=${CHUNKS:-16}
ARGS=${KARGS:-"-c 4096 -b 4096 -ub 512 -ngl 99 -fa on --fit off -t 8"}
O=${O:-/mnt/data/surge/wq/tq/out/pplkld-$(date -u +%Y%m%dT%H%M%SZ)}; rm -rf $O; mkdir -p $O
[ -x $P ] || { echo "FAIL MISSING $P"; echo 'VERDICT INVALID'; exit 4; }
grep -aqs "commit=$WANT_SHA" $BIN/.rbuild2 || { echo "FAIL WRONGBIN $(head -1 $BIN/.rbuild2 2>/dev/null)"; echo 'VERDICT INVALID wrong binary'; exit 4; }
for f in $M $TXT; do [ -s $f ] || { echo "FAIL MISSING $f"; echo 'VERDICT INVALID'; exit 4; }; done
nvidia-smi --id=${CUDA_VISIBLE_DEVICES:-0} --query-gpu=name,power.limit,memory.used --format=csv,noheader
echo "CFG BIN=$BIN MODEL=$M CHUNKS=$CHUNKS ARGS=$ARGS EVA='$EVA' EVB='$EVB' ENGRE='$ENGRE'"
s=$(date +%s); env $EVA LD_LIBRARY_PATH=$BIN timeout -k 10 ${CELL_TMO:-1200} $P -m $M -f $TXT $ARGS --chunks $CHUNKS -lv 4 --kl-divergence-base $O/A.kld > $O/A.log 2>&1; ra=$?
echo "ARM A rc=$ra $(( $(date +%s) - s ))s engage=$(grep -acE "$ENGRE" $O/A.log) $(grep -aE 'Final estimate' $O/A.log | tail -1)"
[ $ra = 0 ] && [ -s $O/A.kld ] || { tail -5 $O/A.log; echo 'VERDICT INVALID arm A failed'; exit 4; }
s=$(date +%s); env $EVB LD_LIBRARY_PATH=$BIN timeout -k 10 ${CELL_TMO:-1200} $P -m $M $ARGS --chunks $CHUNKS -lv 4 --kl-divergence-base $O/A.kld --kl-divergence > $O/B.log 2>&1; rb=$?
echo "ARM B rc=$rb $(( $(date +%s) - s ))s engage=$(grep -acE "$ENGRE" $O/B.log)"
grep -aE 'Mean +KLD|Maximum KLD|99\.9% +KLD|Same top p|Mean +PPL\(Q\)' $O/B.log | sed 's/^/KLDSTAT /'
SN=""
if [ "${SELFNOISE:-1}" != 0 ] && [ $rb = 0 ] && [ "$(grep -acE "$ENGRE" $O/A.log)" = 0 ] && [ "$(grep -acE "$ENGRE" $O/B.log)" -ge 1 ]; then   # KLM-SELFNOISE: control cells (only when the B-vs-A cell is valid), run while A.kld still exists
  sn_cost_begin; SNUB=$(sn_pick_ub "$(sn_ub_of "$ARGS")" 256 512); ARGS3=$(sn_args_with_ub "$ARGS" $SNUB)
  for c in A2 A3; do a=$ARGS; [ $c = A3 ] && a=$ARGS3
    s=$(date +%s); env $EVA LD_LIBRARY_PATH=$BIN timeout -k 10 ${CELL_TMO:-1200} $P -m $M $a --chunks $CHUNKS -lv 4 --kl-divergence-base $O/A.kld --kl-divergence > $O/$c.log 2>&1; rc=$?
    echo "ARM $c rc=$rc $(( $(date +%s) - s ))s args='$a'"; sn_cell_done
    [ $rc = 0 ] || { tail -5 $O/$c.log; rm -f $O/A.kld; echo "VERDICT INVALID selfnoise arm $c failed"; exit 4; }
    u=$(grep -m1 -aoE 'n_ubatch += [0-9]+' $O/$c.log | grep -oE '[0-9]+$'); want=$(sn_ub_of "$a"); echo "SELFNOISE_CELL $c n_ubatch=${u:-?} want=${want:-?}"
    [ -z "$want" ] || [ "${u:-0}" = "$want" ] || { rm -f $O/A.kld; echo "VERDICT INVALID-ENGAGE selfnoise cell $c (n_ubatch ${u:-?}, want $want: the ub ladder or a clamp changed it)"; exit 4; }
    grep -aE 'Mean +KLD|Same top p' $O/$c.log | sed "s/^/SELFNOISE $c /"
  done
  SN=$(sn_py ppl $O/A2.log $O/A3.log)
  [ -n "$SN" ] || { rm -f $O/A.kld; echo "VERDICT INVALID selfnoise score parse failed"; exit 4; }   # never fall back silently
  echo "SELFNOISE $SN"; sn_cost_end
fi
rm -f $O/A.kld
[ $rb = 0 ] || { tail -5 $O/B.log; echo 'VERDICT INVALID arm B failed'; exit 4; }
[ "$(grep -acE "$ENGRE" $O/A.log)" = 0 ] || { echo 'VERDICT INVALID engage line in the A log (flag-off arm ran the lever)'; exit 4; }
[ "$(grep -acE "$ENGRE" $O/B.log)" -ge 1 ] || { echo 'VERDICT NOT-ENGAGED engage line missing from the B log'; exit 4; }
k=$(grep -aE 'Mean +KLD' $O/B.log | tail -1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
[ -n "$k" ] || { echo 'VERDICT INVALID no Mean KLD line'; exit 4; }
if [ -n "$SN" ]; then   # KLM-SELFNOISE verdict via the shared helper
  sn_judge ppl $SNUB "$SN bvsa=$k"; snrc=$?
  [ $snrc = 0 ] || { echo "VERDICT $SN_OUT"; exit 4; }   # INVALID-SELFNOISE carries self-noise, B-vs-A and bar; a FAIL more than 10 x self-noise over the bar is FAIL-STANDS (rc 0) and falls through to FAIL-KLD below
  python3 -I -c "import sys; k=float(sys.argv[1]); print('VERDICT', 'PASS' if k < $GATEBAR else 'FAIL-KLD', f'mean KLD(B||A) {k:.6f}', '< $GATEBAR lossless' if k < $GATEBAR else '>= $GATEBAR: screen only, NOT a lossless verdict - decide with h/t88-teacher27-kld2.sh (delta vs BF16 teacher, error bar)', '(chunks $CHUNKS x ctx, wiki.test.raw);', sys.argv[2])" "$k" "$SN_TXT"; exit $?
fi
python3 -I -c "import sys; k=float(sys.argv[1]); print('VERDICT', 'PASS' if k < $GATEBAR else 'FAIL-KLD', f'mean KLD(B||A) {k:.6f}', '< $GATEBAR lossless' if k < $GATEBAR else '>= $GATEBAR: screen only, NOT a lossless verdict - decide with h/t88-teacher27-kld2.sh (delta vs BF16 teacher, error bar)', '(chunks $CHUNKS x ctx, wiki.test.raw)')" "$k"
