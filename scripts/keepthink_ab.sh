#!/usr/bin/env bash
# KEEPTHINK A/B row runner (one card; all arms in one job). Rule: scripts/keepthink_report.py header (pre-registered).
# usage: keepthink_ab.sh <bin dir> <out dir> -- <llama-server model/preset args...>
# Several runs (e.g. one per project) may share <out dir>: files are <arm>-<mode>-<tag>-s<seed>.{jsonl,server.log}.
# Other env (LLAMA_CKPT_*, presets) passes through to every arm alike.
# env:
#   ARMS="A B"          A = LLAMA_SERVER_KEEP_THINKING unset + client dropall, B = flag 1 + dropall,
#                       K = flag unset + client keep (reference), O = $BASE_BIN (base binary) + dropall (identity)
#   SEEDS="1 2"         arm order alternates per seed index (s1: A B, s2: B A, ...)
#   MODE=speed|tasks    PROJECTS="inventory"  (tasks: seed index i runs project i mod n; use one project per run for a paired screen)
#   TURNS=10 MAX_CALLS=3 MAX_TOKENS=1024 START_TOKENS=50000 RESULT_CHARS=4800 SRC='<repo>/src/*.cpp'
#   PORT=18790 BOOT_TMO=900 BASE_BIN=<dir with llama-server for arm O>
# Fail fast: exits 6 (SMOKEFAIL) when the server does not boot, a FORBID pattern shows in a log, or arm B has no
# "[KEEPTHINK] ENGAGED" line after its first session.
set -uo pipefail
BIN=${1:?bin dir}; OUT=${2:?out dir}; shift 2; [ "${1:-}" = "--" ] && shift
SRV_ARGS=("$@")
HERE=$(cd "$(dirname "$0")" && pwd)
ARMS=${ARMS:-A B}; SEEDS=${SEEDS:-1 2}; MODE=${MODE:-speed}; PROJECTS=(${PROJECTS:-inventory})
TURNS=${TURNS:-10}; MAX_CALLS=${MAX_CALLS:-3}; MAX_TOKENS=${MAX_TOKENS:-1024}; START_TOKENS=${START_TOKENS:-50000}
RESULT_CHARS=${RESULT_CHARS:-4800}; SRC=${SRC:-$HERE/../src/*.cpp}; PORT=${PORT:-18790}; BOOT_TMO=${BOOT_TMO:-900}
FORBID='CUDA error|out of memory|Segmentation fault|GGML_ASSERT|terminate called|Xid'
mkdir -p "$OUT"
SPID=""
stop() { [ -n "$SPID" ] && kill "$SPID" 2>/dev/null; [ -n "$SPID" ] && wait "$SPID" 2>/dev/null; SPID=""; }
trap stop EXIT
smokefail() { echo "SMOKEFAIL $*"; stop; exit 6; }

run_arm() { # arm seed idx
  local arm=$1 seed=$2 idx=$3 bin=$BIN scen=dropall log
  local -a env=(env -u LLAMA_SERVER_KEEP_THINKING)
  case $arm in
    B) env=(env LLAMA_SERVER_KEEP_THINKING=1);;
    K) scen=keep;;
    O) bin=${BASE_BIN:?arm O needs BASE_BIN};;
    A) ;;
    *) echo "unknown arm $arm"; exit 2;;
  esac
  local tag=speed extra=()
  if [ "$MODE" = tasks ]; then
    tag=${PROJECTS[$(( idx % ${#PROJECTS[@]} ))]}; extra=(--project "$tag")
  fi
  log=$OUT/$arm-$MODE-$tag-s$seed.server.log
  "${env[@]}" "$bin/llama-server" "${SRV_ARGS[@]}" --port "$PORT" > "$log" 2>&1 &
  SPID=$!
  local t=0
  until curl -sf "localhost:$PORT/health" 2>/dev/null | grep -q ok; do
    sleep 2; t=$((t + 2))
    kill -0 "$SPID" 2>/dev/null || smokefail "arm $arm seed $seed: server exited during boot ($log)"
    [ $t -ge "$BOOT_TMO" ] && smokefail "arm $arm seed $seed: no health after $BOOT_TMO s"
  done
  python3 -I "$HERE/keepthink_session.py" --url "http://127.0.0.1:$PORT" --mode "$MODE" --scenario "$scen" \
      --turns "$TURNS" --max-calls "$MAX_CALLS" --max-tokens "$MAX_TOKENS" --start-tokens "$START_TOKENS" \
      --result-chars "$RESULT_CHARS" --seed "$seed" --src "$SRC" "${extra[@]}" > "$OUT/$arm-$MODE-$tag-s$seed.jsonl" \
    || smokefail "arm $arm seed $seed: driver failed"
  grep -Eq "$FORBID" "$log" && smokefail "arm $arm seed $seed: FORBID line in $log: $(grep -Em1 "$FORBID" "$log")"
  if [ "$arm" = B ] && ! grep -q '\[KEEPTHINK\] ENGAGED' "$log"; then
    smokefail "arm B seed $seed: no [KEEPTHINK] ENGAGED line (flag did not reach the process or nothing matched)"
  fi
  echo "$(date -u +%FT%TZ) arm $arm seed $seed done: $(tail -1 "$OUT/$arm-$MODE-$tag-s$seed.jsonl" | cut -c1-300)"
  stop
}

i=0
for seed in $SEEDS; do
  read -r -a order <<< "$ARMS"
  if (( i % 2 == 1 )); then # alternate the arm order per seed
    rev=(); for (( j=${#order[@]}-1; j>=0; j-- )); do rev+=("${order[$j]}"); done; order=("${rev[@]}")
  fi
  for arm in "${order[@]}"; do run_arm "$arm" "$seed" "$i"; done
  i=$((i + 1))
done
python3 -I "$HERE/keepthink_report.py" "$OUT" | tee "$OUT/REPORT.txt"
