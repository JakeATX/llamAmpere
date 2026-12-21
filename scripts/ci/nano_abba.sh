#!/bin/bash
# Nano 1-user decode ABBA for llamampere-ci (row kind nanospeed). Runs inside a CI job (run_row), one card, both binaries.
# Visits: A code, B code, B docs, A docs (A = previous release, B = candidate). Each visit = one fresh server boot, then
# Gemini's client (client_pf_dec.py dec): seed 0 = 64-token warm-up that prefills the ~96K prompt, then 3 timed seeds,
# temp 1 top_k 20 top_p 0.95 min_p 0, max 5,200 tokens, natural EOS (no ignore_eos).
# Server command = Gemini's v0.9.3 HOME headline command (v093_stack_integration.md section 5 step B, HOME run_pf_dec.sh)
# with shipped defaults only: the CI job has already cleared every GGML_/LLAMA_ override.
# Env: BASEBIN CANDBIN O NANO_MODEL NANO_CLIENT NANO_ARGS [NANO_PORT].
set -euo pipefail
: "${BASEBIN:?}" "${CANDBIN:?}" "${O:?}" "${NANO_MODEL:?}" "${NANO_CLIENT:?}" "${NANO_ARGS:?}"
PORT=${NANO_PORT:-19951}
mkdir -p "$O/visits"
# UNLOCK-GATE-LABEL: the CI job writes $O/unlock.txt per row; a hand run reads it here (nvidia-smi index in G, else every card)
[[ -s "$O/unlock.txt" ]] || bash "$(dirname "$0")/unlock-state.sh" "${G:-}" > "$O/unlock.txt" 2>/dev/null || echo "unlock=unknown" > "$O/unlock.txt"
echo "LABEL $(head -n 1 "$O/unlock.txt")"
pid=
stop() {
  if [[ -n $pid ]]; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=
  fi
}
trap stop EXIT
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "port $PORT busy"; exit 3; fi
visit() {
  local arm=$1 kind=$2 bin seeds ok=0
  if [[ $arm = A ]]; then bin=$BASEBIN; else bin=$CANDBIN; fi
  if [[ $kind = code ]]; then seeds=0,201,202,203; else seeds=0,204,205,206; fi
  echo "VISIT $arm $kind $(date -u +%T) bin $bin"
  # shellcheck disable=SC2086
  env LD_LIBRARY_PATH="$bin" LLAMA_ARG_NO_CACHE_DISK=1 "$bin/llama-server" -m "$NANO_MODEL" -c 106496 -np 1 \
    --host 127.0.0.1 --port "$PORT" -lv 4 $NANO_ARGS > "$O/visits/$arm.$kind.server.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok; then ok=1; break; fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  if ((!ok)); then echo "BOOTFAIL $arm $kind"; tail -n 30 "$O/visits/$arm.$kind.server.log"; exit 4; fi
  /usr/bin/python3 -I "$NANO_CLIENT" dec "$PORT" "ci-$arm-$kind" "$O/visits/$arm.$kind.json" "$kind" "$seeds" 5200 64
  stop
}
visit A code
visit B code
visit B docs
visit A docs
echo NANO_ABBA_DONE
