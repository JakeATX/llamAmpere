#!/bin/bash
# KLM-SELFNOISE selftest (CPU only, no GPU, no model): fake KLD outputs through selfnoise.py, then the three -selfnoise gates end to end
# against stub llama-perplexity / llama-kld-depth / nvidia-smi binaries. Exit 0 = all pass.
#   bash scripts/gates/selfnoise-selftest.sh            (TMPDIR honoured; ~10 s)
#   REAL_LOG=/path/to/real-gate.log bash ...             also parse a real gate log (a KLM-SELFNOISE-SMOKE-ppl style log)
# Optional env: KPANEL (default /mnt/data/surge/merge/jobs/kpanel.py; the kld-depth gate checks are skipped when it is absent).
set -u
HERE=$(cd "$(dirname "$0")" && pwd); PY=$HERE/selfnoise.py
T=$(mktemp -d "${TMPDIR:-/tmp}/selfnoise-selftest.XXXXXX"); [ -n "${KEEP:-}" ] || trap 'rm -rf "$T"' EXIT
pass=0; fail=0
ok() { pass=$((pass+1)); echo "  ok   $1"; }
bad() { fail=$((fail+1)); echo "  FAIL $1"; [ -n "${2:-}" ] && echo "$2" | sed 's/^/       | /' | head -12; }
# expect <name> <file> <egrep> [absent]: the regex must (or with 'absent' must not) match the file
expect() { if [ "${4:-}" = absent ]; then grep -qE "$3" "$2" && bad "$1 (found: $3)" "$(cat "$2")" || ok "$1"; else grep -qE "$3" "$2" && ok "$1" || bad "$1 (missing: $3)" "$(cat "$2")"; fi; }
sci() { grep -E '[0-9]e-?[0-9]' "$1" | grep -vE 'UNDER 1e-4|OVER 1e-4|KPAIR|delta=|block_mean|PAIR B vs A' | head -3; }

echo "== 1. selfnoise.py verdict (fake numbers)"
v() { python3 -I $PY verdict "$@" 2>&1; echo "rc=$?"; }
v --bar 0.0001 --self-kld 0.0 --self-top1 99.994 --ub-kld 0.0 --ub-top1 99.994 --ubn 256 > $T/v1; expect "zero self noise -> OK rc 0" $T/v1 '^OK .*rc=0|^OK'; expect "rc 0" $T/v1 '^rc=0'
v --bar 0.0001 --self-kld 0.0000100 --ubn 256 > $T/v2; expect "self noise exactly 0.1 x bar is still OK (strict >)" $T/v2 '^OK'
v --bar 0.0001 --self-kld 0.0000101 --ubn 256 > $T/v3; expect "self noise 0.0000101 -> INVALID-SELFNOISE" $T/v3 '^INVALID-SELFNOISE'; expect "INVALID rc 4" $T/v3 '^rc=4'
v --bar 0.0001 --self-kld 0.0 --ub-kld 0.0004 --ubn 256 > $T/v4; expect "ub noise only -> WARN-UBNOISE rc 0" $T/v4 '^WARN-UBNOISE'; expect "WARN is not INVALID" $T/v4 '^rc=0'
v --bar 0.001 --self-kld 0.00005 --ubn 256 > $T/v5; expect "bar scales: self 0.00005 under bar 0.001 -> OK" $T/v5 '^OK'
v --bar 0.0001 --ubn 256 > $T/v6; expect "no self KLD parsed -> INVALID (never silent)" $T/v6 '^INVALID-SELFNOISE no self KLD'
v --nonsense 1 > $T/v7; expect "unknown option -> INVALID-PARSE" $T/v7 'INVALID-PARSE'
cat $T/v1 $T/v3 $T/v4 > $T/vall; expect "no scientific notation in verdict text" $T/vall '[0-9]e-[0-9]' absent

echo "== 2. parsers (fake perplexity logs + fake kld-depth csv)"
mk_ppl() { printf 'KL Divergence   Same top p\nMean    KLD:   %s ±   0.000000\nSame top p: %s ± 0.004 %%\n' "$2" "$3" > $1; }
mk_ppl $T/a2.log -0.000000 99.994; mk_ppl $T/a3.log 0.000300 99.900
python3 -I $PY ppl $T/a2.log $T/a3.log > $T/p1; expect "ppl parse: negative zero clamps to 0, ub cell read" $T/p1 '^self_kld=0.000000 self_top1=99.994 ub_kld=0.000300 ub_top1=99.900'
echo "no kld here" > $T/a2.log; python3 -I $PY ppl $T/a2.log $T/a3.log > $T/p2; expect "ppl parse: missing Mean KLD -> NA" $T/p2 '^self_kld=NA'
mkdir -p $T/c; python3 -I - $T/c <<'PY'
import sys, math
d = sys.argv[1]
def w(arm, ub, traj, off=0.0, flips=0):
    with open('%s/%s.ub%s.%s.csv' % (d, arm, ub, traj), 'w') as f:
        f.write('pos,tok,kld,p_diff,nll_q,nll_base,same_top,kl10,ear10,ear\n')
        for i in range(400):
            f.write('%d,1,%.7f,0,0,0,%d,0,0,0\n' % (i, 0.01 + 0.002 * (i % 5) + off, 0 if i < flips else 1))
for t in ('coding', 'agentic'):
    w('A', 1024, t); w('A2', 1024, t); w('A3', 2048, t, off=0.00004, flips=2)
PY
python3 -I $PY kld $T/c A A2 A3 > $T/k1; expect "kld parse: identical A2 -> self 0, A3 offset 0.00004" $T/k1 '^self_kld=0.000000 self_top1=100.000 ub_kld=0.0000(40|39) ub_top1=99.500'
echo "== 3. real logs"
RL=${REAL_LOG:-/mnt/data/surge/wq/tq/out/KLM-SELFNOISE-SMOKE-ppl.d}
if [ -d "$RL" ] && [ -s $RL/A2.log ] && [ -s $RL/A3.log ]; then
  python3 -I $PY ppl $RL/A2.log $RL/A3.log > $T/r1; expect "real gate-pplkld logs ($RL) parse: self KLD 0.000000, top1 99.994" $T/r1 '^self_kld=0.000000 self_top1=99.994 ub_kld=0.000000 ub_top1=99.994'
  python3 -I $PY verdict --bar 0.0001 --mode ppl --ubn 256 $(sed -E 's/ n=NA//; s/([a-z_0-9]+)=/--\1 /g' $T/r1) > $T/r2; expect "real logs -> OK verdict" $T/r2 '^OK'
else echo "  skip real logs ($RL not found)"; fi
RK=/mnt/data/surge/wq/tq/out/TQU-UBLOAN-NANTRI-cpumoe-12ink.d
if [ -s $RK/A.ub2048.coding.csv ]; then   # a real llama-kld-depth csv: the same file twice must give self-noise exactly 0, and the columns must parse
  mkdir -p $T/rk; cp $RK/A.ub2048.coding.csv $T/rk/A.ub2048.coding.csv; cp $RK/A.ub2048.coding.csv $T/rk/A2.ub2048.coding.csv; cp $RK/A.ub2048.coding.csv $T/rk/A3.ub512.coding.csv
  python3 -I $PY kld $T/rk A A2 A3 > $T/r3; expect "real kld-depth csv x2 parses; self KLD 0.000000 top1 100" $T/r3 '^self_kld=0.000000 self_top1=100.000 ub_kld=0.000000'
fi

echo "== 4. gates end to end on stub binaries"
S=$T/stub; mkdir -p $S/bin $S/state $S/KD/teacher $S/KD/traj $S/binroot
cat > $S/bin/nvidia-smi <<'EOF'
#!/bin/bash
case "$*" in *pci.bus_id*) echo "00000000:01:00.0";; *) echo "NVIDIA GeForce RTX 3090 (stub), 300.00 W, 15 MiB";; esac
EOF
printf '#!/bin/bash\nexit 0\n' > $S/bin/journalctl; chmod +x $S/bin/*
cat > $S/binroot/llama-perplexity <<'EOF'
#!/bin/bash
# stub: KLD = B lever + other-ub shift + noise on the second same-signature call (A2). STUB_* come from the test.
args="$*"; ub=512; base=""; score=0
while [ $# -gt 0 ]; do case "$1" in -ub) ub=$2; shift;; --kl-divergence-base) base=$2; shift;; --kl-divergence) score=1;; esac; shift; done
sig=$( { echo "$args" | sed 's/--kl-divergence-base [^ ]*//; s/--kl-divergence//; s/-f [^ ]*//' | tr -s ' ' | sed 's/ *$//'; echo "|${STUB_B:-0}"; } | md5sum | cut -c1-12); n=$(cat $STUB_STATE/$sig 2>/dev/null || echo 0); echo $((n+1)) > $STUB_STATE/$sig
if [ $score = 0 ]; then echo "x" > "$base"; echo "I Final estimate: PPL = 6.3932 +/- 0.08955"; exit 0; fi
k=0; [ "${STUB_B:-0}" = 1 ] && { k=${STUB_BKLD:-0.000020}; echo "AI+ fuse: device 0: norm_q 5"; }
[ "$ub" != 512 ] && k=$(python3 -c "print($k+${STUB_UBKLD:-0})")
[ $n -ge 1 ] && [ "${STUB_B:-0}" != 1 ] && k=$(python3 -c "print($k+${STUB_SELFKLD:-0})")
printf 'Mean    KLD:   %10.6f ±   0.000000\nMaximum KLD:   0.000071\nSame top p: 99.994 ± 0.004 %%\n' $k
EOF
cat > $S/binroot/llama-kld-depth <<'EOF'
#!/bin/bash
# stub (greps for KLD_STUDENT_UB_ANY pass the gate's binary check): writes <KLD_OUT> rows; B lever from env; other-ub shift; noise on a repeated signature
ub=0; while [ $# -gt 0 ]; do [ "$1" = -ub ] && ub=$2; shift; done
t=$(basename "$KLD_INPUT_IDS" .i32); b=0; [ -n "${LLAMA_UBLOAN:-}${GGML_CUDA_INK_LG_TC:-}" ] && b=1
sig=$(echo "$t|$b|$ub|$KLD_OUT" | sed 's/KLD_OUT.*//; s/|[^|]*$//' | md5sum | cut -c1-12); sig=$(echo "$t|$b|$ub" | md5sum | cut -c1-12)
n=$(cat $STUB_STATE/$sig 2>/dev/null || echo 0); echo $((n+1)) > $STUB_STATE/$sig
off=0; [ $b = 1 ] && off=${STUB_BKLD:-0.000020}; [ "$ub" != "${STUB_BASEUB}" ] && [ $b = 0 ] && off=$(python3 -c "print($off+${STUB_UBKLD:-0})")
noisy=0; [ $n -ge 1 ] && [ $b = 0 ] && noisy=1 && off=$(python3 -c "print($off+${STUB_SELFKLD:-0})")
python3 - "$KLD_OUT" "$off" "$noisy" <<'PY'
import sys
f, off, noisy = sys.argv[1], float(sys.argv[2]), sys.argv[3] == '1'
with open(f, 'w') as o:
    o.write('pos,tok,kld,p_diff,nll_q,nll_base,same_top,kl10,ear10,ear\n')
    for i in range(512):
        o.write('%d,1,%.8f,0,0,0,%d,0,0,0\n' % (i, 0.01 + 0.002 * (i % 5) + off, 0 if (noisy and float(sys.argv[2]) > 0 and i % 128 == 0) else 1))
PY
echo "n_ubatch     = $ub"
[ $b = 1 ] && [ -n "${LLAMA_UBLOAN:-}" ] && echo "[UBLOAN] on: stub"
[ $b = 1 ] && [ -n "${GGML_CUDA_INK_LG_TC:-}" ] && echo "ENGAGED GGML_CUDA_INK_LG_TC: stub"
exit 0
EOF
chmod +x $S/binroot/*; echo "commit=abc1234 stub" > $S/binroot/.rbuild2
for d in coding agentic rag; do echo 1 > $S/KD/teacher/teacher_$d.bin; echo 1 > $S/KD/traj/$d.i32; echo 1 > $S/KD/traj/$d.u8; done
echo model > $S/model.gguf; echo text > $S/wiki.txt
KPANEL=${KPANEL:-/mnt/data/surge/merge/jobs/kpanel.py}
run() { # <name> <script> <env...>: run a gate on the stubs; output in $T/<name>.out, exit code in $T/<name>.rc
  local name=$1 sc=$2; shift 2; rm -rf $S/state/*
  ( cd $T; env PATH=$S/bin:$PATH STUB_STATE=$S/state PARENT_HOLDS_GPU_LOCK=1 BIN=$S/binroot WANT_SHA=abc1234 KMODEL=$S/model.gguf KD=$S/KD \
      PY=python3 KPANEL=$KPANEL O=$T/o-$name CELL_TMO=60 TRAJS="coding agentic" "$@" bash $HERE/$sc > $T/$name.out 2>&1; echo $? > $T/$name.rc ); }
rc() { cat $T/$1.rc; }
# 4a. perplexity gate
P="gate-pplkld-selfnoise.sh"; PE="TXT=$S/wiki.txt CHUNKS=2 EVA= EVB=STUB_B=1 ENGRE=norm_q STUB_BASEUB=512"
run p1 $P $PE; expect "ppl default ON: VERDICT PASS" $T/p1.out '^VERDICT PASS mean KLD\(B\|\|A\) 0.000020'; expect "ppl: SELFNOISE line + cost line printed" $T/p1.out '^SELFNOISE_COST control_cells=2 '; expect "ppl: self line" $T/p1.out '^SELFNOISE self_kld=0.000000 self_top1=99.994 ub_kld=0.000000'; expect "ppl: verdict carries the self-noise text" $T/p1.out '^VERDICT PASS .*self KLD\(A2\|\|A\) 0.0000000'
[ "$(rc p1)" = 0 ] && ok "ppl pass rc 0" || bad "ppl pass rc $(rc p1)"
run p0 $P $PE SELFNOISE=0; expect "ppl SELFNOISE=0: PASS, no control cells" $T/p0.out '^VERDICT PASS mean KLD\(B\|\|A\) 0.000020'; expect "ppl SELFNOISE=0: no SELFNOISE/A2 lines" $T/p0.out 'SELFNOISE|ARM A2|ARM A3' absent; [ -e $T/o-p0/A2.log ] && bad "ppl SELFNOISE=0 ran A2" || ok "ppl SELFNOISE=0: A2.log not created"
if [ -s /mnt/data/surge/wq/tq/h/gate-pplkld.sh ]; then   # SELFNOISE=0 must behave like the original live gate (SELFNOISE unset there)
  rm -rf $S/state/*; ( cd $T; env PATH=$S/bin:$PATH STUB_STATE=$S/state PARENT_HOLDS_GPU_LOCK=1 BIN=$S/binroot WANT_SHA=abc1234 KMODEL=$S/model.gguf TXT=$S/wiki.txt CHUNKS=2 EVA= EVB=STUB_B=1 ENGRE=norm_q STUB_BASEUB=512 O=$T/o-orig bash /mnt/data/surge/wq/tq/h/gate-pplkld.sh > $T/orig.out 2>&1 )
  norm() { sed -E 's/ [0-9]+s / Ns /; s/o-(orig|p0)/O/' "$1" | grep -vE '^(CFG|NVIDIA)'; }
  [ "$(norm $T/orig.out)" = "$(norm $T/p0.out)" ] && ok "ppl SELFNOISE=0 output == original live gate output (normalised)" || bad "ppl SELFNOISE=0 differs from the original" "$(diff <(norm $T/orig.out) <(norm $T/p0.out))"
fi
run p2 $P $PE STUB_SELFKLD=0.00005; expect "ppl self noise 0.00005: INVALID-SELFNOISE" $T/p2.out '^VERDICT INVALID-SELFNOISE'; [ "$(rc p2)" = 4 ] && ok "ppl invalid rc 4" || bad "ppl invalid rc $(rc p2)"
run p3 $P $PE STUB_UBKLD=0.00005; expect "ppl ub noise only: PASS + WARN UBNOISE" $T/p3.out '^VERDICT PASS .*WARN UBNOISE'
run p4 $P $PE STUB_BKLD=0.000300; expect "ppl B over the bar: FAIL-KLD (self noise ok)" $T/p4.out '^VERDICT FAIL-KLD mean KLD\(B\|\|A\) 0.000300'
run p5 $P $PE SELFNOISE_LIB=/nonexistent/lib.sh; expect "ppl missing helper: INVALID, never silent" $T/p5.out '^VERDICT INVALID selfnoise-lib.sh missing'
run p6 $P $PE SN_BAR=0.001 STUB_SELFKLD=0.00005; expect "ppl SN_BAR=0.001 widens the limit: PASS" $T/p6.out '^VERDICT PASS'
cat $T/p1.out $T/p2.out $T/p3.out > $T/pall; [ -z "$(sci $T/pall)" ] && ok "ppl: no scientific notation in printed numbers" || bad "ppl sci notation" "$(sci $T/pall)"
# 4b. kld-depth gates
if [ -s "$KPANEL" ]; then
  for g in ubloan lgtc; do
    sc=gate-$g-kld-selfnoise.sh
    if [ $g = ubloan ]; then GE="UBA=1024 UBB=2048 STUB_BASEUB=1024"; else GE="STUB_BASEUB=5"; fi
    run ${g}1 $sc $GE; expect "$g default ON: VERDICT PASS" $T/${g}1.out '^VERDICT PASS'; expect "$g: SELFNOISE line with self_kld 0.000000" $T/${g}1.out '^SELFNOISE self_kld=0.000000 self_top1=100.000'; expect "$g: cost line, 4 control cells" $T/${g}1.out '^SELFNOISE_COST control_cells=4 '; expect "$g: OK verdict line" $T/${g}1.out '^SELFNOISE_VERDICT OK'
    run ${g}0 $sc $GE SELFNOISE=0; expect "$g SELFNOISE=0: PASS" $T/${g}0.out '^VERDICT PASS'; expect "$g SELFNOISE=0: no control output" $T/${g}0.out 'SELFNOISE' absent; ls $T/o-${g}0 | grep -q '^A2' && bad "$g SELFNOISE=0 wrote A2 cells" || ok "$g SELFNOISE=0: no A2 cells"
    og=/mnt/data/surge/wq/tq/h/gate-$g-kld.sh   # SELFNOISE=0 must equal the original live gate (made runnable on the stubs by 3 path substitutions only)
    if [ -s $og ]; then
      sed -E "s|D=/home/jakek/inke21|D=$S/KD|; s|PY=/mnt/data/inkflags/venv/bin/python|PY=python3|; s|/mnt/data/surge/merge/jobs/kpanel.py|$KPANEL|" $og > $T/orig-$g.sh
      rm -rf $S/state/*; ( cd $T; env PATH=$S/bin:$PATH STUB_STATE=$S/state PARENT_HOLDS_GPU_LOCK=1 BIN=$S/binroot WANT_SHA=abc1234 KMODEL=$S/model.gguf O=$T/o-orig$g CELL_TMO=60 TRAJS="coding agentic" $GE bash $T/orig-$g.sh > $T/orig$g.out 2>&1 )
      normk() { sed -E 's/ [0-9]+s / Ns /; s/o-(orig)?'$g'[0-9]*/O/; s/rows=[0-9]+/rows=N/' "$1" | grep -vE '^(NVIDIA)'; }
      [ "$(normk $T/orig$g.out)" = "$(normk $T/${g}0.out)" ] && ok "$g SELFNOISE=0 output == original live gate output (normalised)" || bad "$g SELFNOISE=0 differs from the original" "$(diff <(normk $T/orig$g.out) <(normk $T/${g}0.out))"
    fi
    run ${g}2 $sc $GE STUB_SELFKLD=0.00005; expect "$g self noise 0.00005: INVALID-SELFNOISE" $T/${g}2.out '^VERDICT INVALID-SELFNOISE'; [ "$(rc ${g}2)" = 4 ] && ok "$g invalid rc 4" || bad "$g invalid rc $(rc ${g}2)"
    run ${g}3 $sc $GE STUB_UBKLD=0.00004; expect "$g ub-only noise: WARN-UBNOISE line, verdict still PASS" $T/${g}3.out '^SELFNOISE_VERDICT WARN-UBNOISE'; expect "$g ub-only: PASS" $T/${g}3.out '^VERDICT PASS'
    run ${g}4 $sc $GE STUB_BKLD=0.000300; expect "$g B over bar: FAIL-KLD" $T/${g}4.out '^VERDICT FAIL-KLD'
    cat $T/${g}1.out $T/${g}2.out $T/${g}3.out > $T/gall; [ -z "$(sci $T/gall)" ] && ok "$g: no scientific notation in printed SELFNOISE numbers" || bad "$g sci notation" "$(sci $T/gall)"
  done
else echo "  skip kld-depth gates (no kpanel at $KPANEL)"; fi
echo "== $pass passed, $fail failed"; [ $fail = 0 ]
