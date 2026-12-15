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
v --bar 0.0001 --self-kld 0.0 --self-top1 99.994 --ub-kld 0.0 --ub-top1 99.994 --ubn 256 > $T/v1; expect "zero self noise -> OK" $T/v1 '^OK '; expect "rc 0" $T/v1 '^rc=0'
v --bar 0.0001 --self-kld 0.0000100 --ub-kld 0 --ubn 256 > $T/v2; expect "self noise exactly 0.1 x bar is still OK (strict >)" $T/v2 '^OK'
v --bar 0.0001 --self-kld 0.0000101 --ubn 256 > $T/v3; expect "self noise 0.0000101 -> INVALID-SELFNOISE" $T/v3 '^INVALID-SELFNOISE'; expect "INVALID rc 4" $T/v3 '^rc=4'
v --bar 0.0001 --self-kld 0.00001004 --ubn 256 > $T/v3b; expect "unrounded compare: 0.00001004 > 0.00001 -> INVALID (no 6-decimal rounding slack)" $T/v3b '^INVALID-SELFNOISE'
expect "INVALID line carries self-noise, B-vs-A and bar as decimals" $T/v3 'self-noise 0.0000101, B-vs-A NA, bar 0.0001000'
v --bar 0.0001 --self-kld 0.0000200 --bvsa 0.0004 --ubn 256 > $T/v3c; expect "clear FAIL (B-A 0.0004 > bar + 10 x noise) stays: FAIL-STANDS rc 0" $T/v3c '^FAIL-STANDS'; expect "FAIL-STANDS rc 0" $T/v3c '^rc=0'
v --bar 0.0001 --self-kld 0.0000200 --bvsa 0.0002 --ubn 256 > $T/v3d; expect "B-A 0.0002 is NOT > bar + 10 x noise (0.0003): INVALID" $T/v3d '^INVALID-SELFNOISE'
v --bar 0.0001 --self-kld 0.0000200 --bvsa 0.00005 --ubn 256 > $T/v3e; expect "noisy and B-vs-A under the bar: INVALID (a PASS would be unresolvable)" $T/v3e '^INVALID-SELFNOISE'
expect "FAIL-STANDS line carries the three numbers" $T/v3c 'self-noise 0.0000200, B-vs-A 0.0004000, bar 0.0001000'
v --bar 0.0001 --self-kld 0.0 --ub-kld 0.0004 --ubn 256 > $T/v4; expect "ub noise only -> WARN-UBNOISE rc 0" $T/v4 '^WARN-UBNOISE'; expect "WARN is not INVALID" $T/v4 '^rc=0'
v --bar 0.001 --self-kld 0.00005 --ub-kld 0 --ubn 256 > $T/v5; expect "bar scales: self 0.00005 under bar 0.001 -> OK" $T/v5 '^OK'
v --bar 0.0001 --ubn 256 > $T/v6; expect "no self KLD parsed -> INVALID (never silent)" $T/v6 '^INVALID-SELFNOISE .*no finite self-noise'
v --self-kld nan > $T/v6b; expect "self KLD nan -> INVALID, not OK" $T/v6b '^INVALID-SELFNOISE'
v --self-kld inf > $T/v6c; expect "self KLD inf -> INVALID" $T/v6c '^INVALID-SELFNOISE'
v --nonsense 1 > $T/v7; expect "unknown option -> INVALID-PARSE" $T/v7 'INVALID-PARSE'
v --bar > $T/v7b; expect "odd argument count -> INVALID-PARSE (no traceback)" $T/v7b '^INVALID-PARSE'
v --bar '' --self-kld 0 > $T/v7c; expect "empty --bar -> INVALID-PARSE" $T/v7c '^INVALID-PARSE'
v --mode kld --self-kld 0.0 --ntraj 2 --want 3 --dropped rag --self-rowdiff 0 > $T/v8; expect "partial trajectories (2 of 3) -> INVALID-SELFNOISE" $T/v8 '^INVALID-SELFNOISE .*partial control cell'
v --mode kld --self-kld 0.0 --ntraj 3 --want 3 --err A2_coding_unusable_csv --self-rowdiff 0 > $T/v9; expect "control csv error -> INVALID-SELFNOISE with the reason" $T/v9 '^INVALID-SELFNOISE .*A2_coding_unusable_csv'
v --mode kld --self-kld 0.0 --ntraj 3 --want 3 --dropped none --self-rowdiff 0.0000300 --ub-kld 0 > $T/v10; expect "kld mode: zero-mean but not bit-identical A2 -> WARN-NONDET" $T/v10 '^WARN-NONDET'
cat $T/v1 $T/v3 $T/v4 $T/v3c > $T/vall; expect "no scientific notation in verdict text" $T/vall '[0-9]e-[0-9]' absent

echo "== 2. parsers (fake perplexity logs + fake kld-depth csv)"
mk_ppl() { printf 'KL Divergence   Same top p\nMean    KLD:   %s ±   0.000000\nSame top p: %s ± 0.004 %%\n' "$2" "$3" > $1; }
mk_ppl $T/a2.log -0.000000 99.994; mk_ppl $T/a3.log 0.000300 99.900
python3 -I $PY ppl $T/a2.log $T/a3.log > $T/p1; expect "ppl parse: negative zero clamps to 0, ub cell read" $T/p1 '^self_kld=0.000000000 self_top1=99.994 ub_kld=0.000300000 ub_top1=99.900'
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
python3 -I $PY kld $T/c A A2 A3 > $T/k1; expect "kld parse: identical A2 -> self 0, A3 offset 0.00004, ntraj 2" $T/k1 '^self_kld=0.000000000 self_top1=100.000 ub_kld=0.0000(40000|39999) ub_top1=99.500 .*ntraj=2 want=NA dropped=none err=none ub_err=none'
# review MAJOR 1/2: nan, empty field, partial trajectory, cancelling +-0.001 noise, missing same_top column, control csv in DIR/sn
mkcsv() { python3 -I - "$@" <<'PY'
import sys
path, mode = sys.argv[1], sys.argv[2]
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 400
with open(path, 'w') as f:
    f.write('pos,tok,kld,p_diff,nll_q,nll_base,same_top,kl10,ear10,ear\n' if mode != 'nostop' else 'pos,tok,kld\n')
    for i in range(rows):
        k = 0.01 + 0.002 * (i % 5)
        if mode == 'alt': k += 0.001 if i % 2 == 0 else -0.001
        if mode == 'nan' and i == 7: k = 'nan'
        if mode == 'empty' and i == 7: k = ''
        if mode == 'nostop': f.write('%d,1,%s\n' % (i, k if isinstance(k, str) else '%.7f' % k))
        else: f.write('%d,1,%s,0,0,0,1,0,0,0\n' % (i, k if isinstance(k, str) else '%.7f' % k))
PY
}
case_dir() { rm -rf $T/cd; mkdir -p $T/cd/sn; for t in coding agentic rag; do mkcsv $T/cd/A.ub1024.$t.csv ok; mkcsv $T/cd/sn/A2.ub1024.$t.csv ok; mkcsv $T/cd/sn/A3.ub2048.$t.csv ok; done; }
case_dir; python3 -I $PY kld $T/cd A A2 A3 3 > $T/k2; expect "kld: A2/A3 read from DIR/sn, 3 of 3 trajectories, self 0" $T/k2 '^self_kld=0.000000000 .*ntraj=3 want=3 dropped=none err=none'
case_dir; mkcsv $T/cd/sn/A2.ub1024.coding.csv nan; python3 -I $PY kld $T/cd A A2 A3 3 > $T/k3; expect "kld: nan row in A2 -> err (no traceback, never empty output)" $T/k3 '^self_kld=NA .*err=A2_coding_unusable_csv'
python3 -I $PY verdict --mode kld $(sed -E 's/ n=[^ ]*//; s/([a-z_0-9]+)=/--\1 /g' $T/k3) > $T/k3v; expect "kld: nan row -> INVALID-SELFNOISE with the reason" $T/k3v '^INVALID-SELFNOISE .*unusable'
case_dir; mkcsv $T/cd/sn/A2.ub1024.rag.csv empty; python3 -I $PY kld $T/cd A A2 A3 3 > $T/k4; expect "kld: empty kld field in A2 -> err" $T/k4 '^self_kld=NA .*err=A2_rag_unusable_csv'
case_dir; mkcsv $T/cd/sn/A2.ub1024.rag.csv ok 300; python3 -I $PY kld $T/cd A A2 A3 3 > $T/k5; expect "kld: partial A2 trajectory reported (dropped=rag, ntraj=2 of 3)" $T/k5 'ntraj=2 want=3 dropped=rag err=none'
python3 -I $PY verdict --mode kld $(sed -E 's/ n=[^ ]*//; s/([a-z_0-9]+)=/--\1 /g' $T/k5) > $T/k5v; expect "kld: partial trajectory -> INVALID-SELFNOISE" $T/k5v '^INVALID-SELFNOISE .*partial control cell'
case_dir; for t in coding agentic rag; do mkcsv $T/cd/sn/A2.ub1024.$t.csv alt; done; python3 -I $PY kld $T/cd A A2 A3 3 > $T/k6; expect "kld: alternating +-0.001 noise: mean cancels (delta 0) but the statistic does not" $T/k6 '^self_kld=0.0000[5-9][0-9]* .*self_delta=0.0000000'
python3 -I $PY verdict --mode kld --bar 0.0001 $(sed -E 's/ n=[^ ]*//; s/([a-z_0-9]+)=/--\1 /g' $T/k6) > $T/k6v; expect "kld: cancelling +-0.001 noise (100x the limit) -> INVALID-SELFNOISE" $T/k6v '^INVALID-SELFNOISE self-noise 0.00[0-9]+'
case_dir; for t in coding agentic rag; do mkcsv $T/cd/sn/A2.ub1024.$t.csv nostop; done; python3 -I $PY kld $T/cd A A2 A3 3 > $T/k7; expect "kld: csv without same_top -> top1 NA (not a silent 100%)" $T/k7 '^self_kld=0.000000000 self_top1=NA '
python3 -I $PY kpair /nonexistent > $T/kp0; expect "kpair: missing file -> NA" $T/kp0 '^NA$'
printf 'KPAIR B-A: traj=3 n=16200 ref=0.010911 arm=0.010843 delta=-6.824e-05 block_mean=-9.0e-05 +/- 1.2e-04 -> UNDER 1e-4\n' > $T/kp.txt; python3 -I $PY kpair $T/kp.txt > $T/kp1; expect "kpair: reads |delta| as a decimal" $T/kp1 '^0.000068240$'
echo "== 2b. selfnoise-lib.sh ub helpers"
ubt() { bash -c '. "$1"; shift; sn_args_with_ub "$@"' _ $HERE/selfnoise-lib.sh "$@"; }
ubo() { bash -c '. "$1"; shift; sn_ub_of "$@"' _ $HERE/selfnoise-lib.sh "$@"; }
[ "$(ubt "-c 1 -ub 512 -ub 256 -t 8" 1024)" = "-c 1 -t 8 -ub 1024" ] && ok "adjacent duplicate -ub flags are all replaced (review new item 1)" || bad "adjacent -ub: $(ubt "-c 1 -ub 512 -ub 256 -t 8" 1024)"
[ "$(ubt "-c 1 --ubatch-size 64 -ub=8 -fa on" 32)" = "-c 1 -fa on -ub 32" ] && ok "--ubatch-size N and -ub=N forms replaced" || bad "forms: $(ubt "-c 1 --ubatch-size 64 -ub=8 -fa on" 32)"
[ "$(ubt "-c 1 -fa on" 32)" = "-c 1 -fa on -ub 32" ] && ok "no -ub: appended" || bad "append: $(ubt "-c 1 -fa on" 32)"
[ "$(ubt "-ub 512" 256)" = "-ub 256" ] && ok "only flag replaced" || bad "only: $(ubt "-ub 512" 256)"
[ "$(ubo "-c 1 -ub 512 -ub 256")" = 256 ] && ok "sn_ub_of takes the last ub" || bad "ub_of: $(ubo "-c 1 -ub 512 -ub 256")"
[ "$(ubo "-c 1 -ub 512 --ubatch-size=64")" = 64 ] && ok "sn_ub_of reads --ubatch-size=N" || bad "ub_of =: $(ubo "-c 1 -ub 512 --ubatch-size=64")"
[ -z "$(ubo "-c 1")" ] && ok "sn_ub_of empty without -ub" || bad "ub_of none"
bash -c '. "$1"; sn_judge ppl 256 "self_kld=0.000000000 self_top1=99.9 ub_kld=0.0 ub_top1=99.9 err=*" ' _ $HERE/selfnoise-lib.sh > $T/glob.out 2>&1; expect "sn_judge: a * in a value is not glob-expanded (no crash, INVALID with the reason)" $T/glob.out 'SELFNOISE_VERDICT INVALID-SELFNOISE .*unusable \(\*\)'
echo "== 3. real logs"
RL=${REAL_LOG:-/mnt/data/surge/wq/tq/out/KLM-SELFNOISE-SMOKE-ppl.d}
if [ -d "$RL" ] && [ -s $RL/A2.log ] && [ -s $RL/A3.log ]; then
  python3 -I $PY ppl $RL/A2.log $RL/A3.log > $T/r1; expect "real gate-pplkld logs ($RL) parse: self KLD 0.000000, top1 99.994" $T/r1 '^self_kld=0.000000000 self_top1=99.994 ub_kld=0.000000000 ub_top1=99.994'
  python3 -I $PY verdict --bar 0.0001 --mode ppl --ubn 256 $(sed -E 's/ n=NA//; s/([a-z_0-9]+)=/--\1 /g' $T/r1) > $T/r2; expect "real logs -> OK verdict" $T/r2 '^OK'
else echo "  skip real logs ($RL not found)"; fi
RK=/mnt/data/surge/wq/tq/out/TQU-UBLOAN-NANTRI-cpumoe-12ink.d
if [ -s $RK/A.ub2048.coding.csv ]; then   # a real llama-kld-depth csv: the same file twice must give self-noise exactly 0, and the columns must parse
  mkdir -p $T/rk; cp $RK/A.ub2048.coding.csv $T/rk/A.ub2048.coding.csv; cp $RK/A.ub2048.coding.csv $T/rk/A2.ub2048.coding.csv; cp $RK/A.ub2048.coding.csv $T/rk/A3.ub512.coding.csv
  python3 -I $PY kld $T/rk A A2 A3 > $T/r3; expect "real kld-depth csv x2 parses; self KLD 0.000000 top1 100" $T/r3 '^self_kld=0.000000000 self_top1=100.000 ub_kld=0.000000000'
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
args="$*"; ub=512; base=""; score=0; realub=512
while [ $# -gt 0 ]; do case "$1" in -ub) ub=$2; realub=$2; shift;; --kl-divergence-base) base=$2; shift;; --kl-divergence) score=1;; esac; shift; done
sig=$( { echo "$args" | sed 's/--kl-divergence-base [^ ]*//; s/--kl-divergence//; s/-f [^ ]*//' | tr -s ' ' | sed 's/ *$//'; echo "|${STUB_B:-0}"; } | md5sum | cut -c1-12); n=$(cat $STUB_STATE/$sig 2>/dev/null || echo 0); echo $((n+1)) > $STUB_STATE/$sig
echo "llama_context: n_ubatch              = $([ -n "${STUB_CLAMP:-}" ] && echo 512 || echo $ub)"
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
import os, sys
f, off, noisy = sys.argv[1], float(sys.argv[2]), sys.argv[3] == '1'
alt = float(os.environ.get('STUB_ALT', '0')); nrows = 512
if noisy and os.environ.get('STUB_SHORT') == '1': nrows = 300
with open(f, 'w') as o:
    o.write('pos,tok,kld,p_diff,nll_q,nll_base,same_top,kl10,ear10,ear\n')
    for i in range(nrows):
        k = 0.01 + 0.002 * (i % 5) + off
        if noisy and alt: k += alt if i % 2 == 0 else -alt
        ks = '%.8f' % k
        if noisy and os.environ.get('STUB_NAN') == '1' and i == 9: ks = 'nan'
        o.write('%d,1,%s,0,0,0,%d,0,0,0\n' % (i, ks, 0 if (noisy and float(sys.argv[2]) > 0 and i % 128 == 0) else 1))
PY
[ -n "${STUB_CLAMP:-}" ] && [ "$ub" != "${STUB_BASEUB}" ] && ub=${STUB_BASEUB}; [ -n "${STUB_MISMATCH:-}" ] && [ $noisy = 1 -o "$ub" != "${STUB_BASEUB}" ] && echo "W: contract mismatch (stub)"; echo "n_ubatch     = $ub"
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
run p1 $P $PE; expect "ppl default ON: VERDICT PASS" $T/p1.out '^VERDICT PASS mean KLD\(B\|\|A\) 0.000020'; expect "ppl: SELFNOISE line + cost line printed" $T/p1.out '^SELFNOISE_COST control_cells=2 '; expect "ppl: self line" $T/p1.out '^SELFNOISE self_kld=0.000000000 self_top1=99.994 ub_kld=0.000000000'; expect "ppl: verdict carries the self-noise text" $T/p1.out '^VERDICT PASS .*self KLD\(A2\|\|A\) 0.0000000'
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
run p7 $P $PE STUB_SELFKLD=0.00002 STUB_BKLD=0.000500; expect "ppl clear FAIL (B 0.0005 >> bar + 10 x noise) is NOT hidden: FAIL-KLD + self-noise note" $T/p7.out '^VERDICT FAIL-KLD mean KLD\(B\|\|A\) 0.000500.*FAIL-STANDS self-noise 0.0000200, B-vs-A 0.0005000, bar 0.0001000'; [ "$(rc p7)" = 0 ] && ok "ppl FAIL-KLD rc 0 (the live gate's own exit code for FAIL-KLD)" || bad "ppl clear FAIL rc $(rc p7)"
run p8 $P $PE STUB_SELFKLD=0.00002 STUB_BKLD=0.000130; expect "ppl marginal FAIL under noise -> INVALID-SELFNOISE with numbers" $T/p8.out '^VERDICT INVALID-SELFNOISE self-noise 0.0000200, B-vs-A 0.0001300, bar 0.0001000'
run p5 $P $PE SELFNOISE_LIB=/nonexistent/lib.sh; expect "ppl missing helper: INVALID, never silent" $T/p5.out '^VERDICT INVALID selfnoise-lib.sh missing'
run p6 $P $PE SN_BAR=0.001 STUB_SELFKLD=0.00005; expect "ppl: env SN_BAR is ignored (tied to the gate's own bar 0.0001): still INVALID" $T/p6.out '^VERDICT INVALID-SELFNOISE'
run p9 $P $PE STUB_CLAMP=1; expect "ppl: A3 not at the intended ub -> INVALID-ENGAGE" $T/p9.out '^VERDICT INVALID-ENGAGE selfnoise cell A3'
run p10 $P $PE STUB_BASEUB=512; expect "ppl: A2/A3 cell lines show n_ubatch" $T/p10.out '^SELFNOISE_CELL A3 n_ubatch=256 want=256'
cat $T/p1.out $T/p2.out $T/p3.out > $T/pall; [ -z "$(sci $T/pall)" ] && ok "ppl: no scientific notation in printed numbers" || bad "ppl sci notation" "$(sci $T/pall)"
# 4b. kld-depth gates
if [ -s "$KPANEL" ]; then
  for g in ubloan lgtc; do
    sc=gate-$g-kld-selfnoise.sh
    if [ $g = ubloan ]; then GE="UBA=1024 UBB=2048 STUB_BASEUB=1024"; else GE="STUB_BASEUB=5"; fi
    run ${g}1 $sc $GE; expect "$g default ON: VERDICT PASS" $T/${g}1.out '^VERDICT PASS'; expect "$g: SELFNOISE line with self_kld 0.000000" $T/${g}1.out '^SELFNOISE self_kld=0.000000000 self_top1=100.000'; expect "$g: cost line, 4 control cells" $T/${g}1.out '^SELFNOISE_COST control_cells=4 '; expect "$g: OK verdict line" $T/${g}1.out '^SELFNOISE_VERDICT OK'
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
    expect "$g INVALID line carries self-noise, B-vs-A and bar (decimals)" $T/${g}2.out '^VERDICT INVALID-SELFNOISE self-noise 0.0000[0-9]+, B-vs-A 0.0000[0-9]+, bar 0.0001000'
    run ${g}5 $sc $GE STUB_SELFKLD=0.00002 STUB_BKLD=0.000500; expect "$g clear FAIL (B-A 0.0005 >> bar + 10 x noise) is NOT hidden: FAIL-KLD with the self-noise note" $T/${g}5.out '^VERDICT FAIL-KLD .*SELFNOISE FAIL-STANDS self-noise 0.0000[0-9]+, B-vs-A 0.0005[0-9]+, bar 0.0001000'; [ "$(rc ${g}5)" = 1 ] && ok "$g clear FAIL rc 1" || bad "$g clear FAIL rc $(rc ${g}5)"
    run ${g}6 $sc $GE STUB_SELFKLD=0.00002 STUB_BKLD=0.000130; expect "$g marginal FAIL under noise (B-A 0.00013) -> INVALID-SELFNOISE" $T/${g}6.out '^VERDICT INVALID-SELFNOISE'
    run ${g}7 $sc $GE STUB_NAN=1; expect "$g nan row in the A2 cell -> INVALID, never PASS" $T/${g}7.out '^VERDICT INVALID'; expect "$g nan: not a PASS line" $T/${g}7.out '^VERDICT PASS' absent; [ "$(rc ${g}7)" = 4 ] && ok "$g nan rc 4" || bad "$g nan rc $(rc ${g}7)"
    run ${g}8 $sc $GE STUB_SHORT=1; expect "$g partial A2 csv (300 of 512 rows) -> INVALID" $T/${g}8.out '^VERDICT INVALID'; expect "$g partial: not a PASS line" $T/${g}8.out '^VERDICT PASS' absent
    run ${g}9 $sc $GE STUB_ALT=0.001; expect "$g cancelling +-0.001 noise in A2 -> INVALID-SELFNOISE (single mean would say 0)" $T/${g}9.out '^VERDICT INVALID-SELFNOISE'
    run ${g}10 $sc $GE STUB_MISMATCH=1; expect "$g: 'mismatch' in a control-cell log (rc 0) is counted -> INVALID harness_mismatch" $T/${g}10.out '^VERDICT INVALID.*harness_mismatch'
    ls $T/o-${g}1/sn/A2.* > /dev/null 2>&1 && ok "$g control csvs live in \$O/sn (kpanel never reads them)" || bad "$g no \$O/sn/A2 files"
    cat $T/${g}1.out $T/${g}2.out $T/${g}3.out > $T/gall; [ -z "$(sci $T/gall)" ] && ok "$g: no scientific notation in printed SELFNOISE numbers" || bad "$g sci notation" "$(sci $T/gall)"
  done
else echo "  skip kld-depth gates (no kpanel at $KPANEL)"; fi
if [ -s "$KPANEL" ]; then   # lgtc: A3 must really run at the other ub (review minor 7)
  run lg_cl gate-lgtc-kld-selfnoise.sh STUB_BASEUB=5 STUB_CLAMP=1; expect "lgtc: A3 clamped back to the base ub -> INVALID-ENGAGE" $T/lg_cl.out '^VERDICT INVALID-ENGAGE selfnoise cell A3'
fi
echo "== $pass passed, $fail failed"; [ $fail = 0 ]
