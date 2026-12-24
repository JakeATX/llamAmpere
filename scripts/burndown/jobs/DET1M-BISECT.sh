#!/bin/bash
# DET1M bisect (v0.9.3 surge, backlog row DET1M, Neon triage row 3). One card, ~0.27 GPU-h worst case, RAM ask 24 GiB.
# Qwen4-35B-A3B greedy output at -c 1048576 differs run to run (GHBUG2 planctx2: 5 of 6 replies differ RC vs RC), identical at -c 102400.
# Same setup as /home/jakek/surge-scratch/ghbug2/jobpc2.sh (24gb_1m_fs file, PLE, MTP draft, sjkvarn4, -np 1), 3 prompts x 320 tok.
# Each arm = 3 fresh server boots; an arm is DET when every prompt's reply md5 is equal across the 3 boots.
# RULE (written before data):
#   - A0 (base 1M) must be NONDET, else VERDICT NOT-REPRODUCED (stop; the remaining arms would prove nothing).
#   - C0 (base 100K) must be DET, else VERDICT INVALID-CONTROL.
#   - ALL (every switch below at once) must be DET, else VERDICT OUTSIDE-SET (cause is not in this list; stop).
#   - Each single-switch arm that turns DET names a cause (several may). C1 (100K + Q8 pools forced on) NONDET also
#     points at the Q8 pool path independently of n_ctx.
# Usage: BIN=<cuda build>/bin CUDA_VISIBLE_DEVICES=1 bash scripts/burndown/jobs/DET1M-BISECT.sh   (BOOTS=6 for a stronger A0)
set -u
BIN=${BIN:-}   # REQUIRED: a CUDA build dir of int/v093-surge (contains llama-server + libggml-cuda.so)
[ -n "$BIN" ] && [ -f "$BIN/libggml-cuda.so" ] || { echo "FAIL BIN must be a CUDA build of the candidate (got '$BIN')"; echo "VERDICT INVALID no binary"; exit 5; }
M=${M:-/home/jakek/models/qwen4-35b-a3b/Qwen4-35B-A3B-24gb_1m_fs.gguf}
PLE=${PLE:-/mnt/data/models/qwen4-35b-a3b/qwen4_ple_iq4_nl.gguf}
TEXT=${TEXT:-/home/jakek/surge-scratch/ghbug/r171/text.txt}
O0=${OUT:-/home/jakek/v093surge/burndown/out/DET1M-BISECT-$(date -u +%Y%m%dT%H%MZ)}
BOOTS=${BOOTS:-3}
G=${CUDA_VISIBLE_DEVICES:-0}; PORT=$((19930 + 10*${G%%,*}))
mkdir -p "$O0"
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=$G bin=$BIN commit=$(grep -oE 'commit=[0-9a-f]+' $BIN/.rbuild2 2>/dev/null | head -1)"
for f in "$BIN/llama-server" "$M" "$PLE" "$TEXT"; do [ -e "$f" ] || { echo "FAIL missing $f"; echo "VERDICT INVALID missing input"; exit 5; }; done
a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 24 ] || { echo "FAIL MemAvailable ${a} GiB < 24"; echo "VERDICT INVALID low RAM"; exit 7; }

cat > "$O0/drive.py" <<'PY'
import json, sys, hashlib, urllib.request
port, text_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(text_path).read()
res = []
for i in range(3):
    m = [{'role': 'user', 'content': text[i * 6000:(i + 1) * 6000] + '\nRewrite the first function above with comments.'}]
    body = {'messages': m, 'max_tokens': 320, 'temperature': 0.0, 'seed': 1}
    r = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % port, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        j = json.load(urllib.request.urlopen(r, timeout=300)); c = j['choices'][0]['message'].get('content') or ''
        rc = j['choices'][0]['message'].get('reasoning_content') or ''
        res.append(hashlib.md5((rc + '\x00' + c).encode()).hexdigest()[:12])
    except Exception as e:
        res.append('ERR')
json.dump(res, open(out, 'w')); print(' '.join(res))
PY

# boot <dir> <env...> -- <extra args...>; prints the 3 reply hashes
boot() { local D=$1; shift; local envs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  mkdir -p "$D"
  env "${envs[@]}" LD_LIBRARY_PATH=$BIN $BIN/llama-server -m $M --ple $PLE -np 1 --spec-type draft-mtp --spec-draft-n-max 3 -fa on \
      -ctk sjkvarn4 -ctv sjkvarn4 -t 8 --host 127.0.0.1 --port $PORT "$@" > "$D/server.log" 2>&1 & local SP=$!
  for i in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  local h="DEAD DEAD DEAD"
  kill -0 $SP 2>/dev/null && h=$(timeout 300 python3 -I "$O0/drive.py" $PORT "$TEXT" "$D/res.json")
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  # shapes that could differ run to run: prompt chunking, ub loan, PLE warm state
  grep -aoE 'normal prefill: [0-9]+ tokens in [0-9]+ chunks \(largest [0-9]+\)|KV loan engaged: prompt ubatch [0-9]+ rows|PLEWARM\] (table already resident|non-blocking table warm-up started)' "$D/server.log" | sort | uniq -c | tr -s ' ' > "$D/shapes.txt"
  echo "$h"
}

declare -A ARMRES
# arm <name> <env...> -- <extra args...>
arm() { local N=$1; shift; local hs=() b
  for b in $(seq $BOOTS); do hs+=("$(boot "$O0/$N/b$b" "$@")"); done
  local det=DET; for b in $(seq 2 $BOOTS); do [ "${hs[$((b-1))]}" = "${hs[0]}" ] || det=NONDET; done
  case "${hs[*]}" in *DEAD*|*ERR*) det=BROKEN;; esac
  local sh=DIFF; [ "$(md5sum "$O0/$N"/b*/shapes.txt | awk '{print $1}' | sort -u | wc -l)" = 1 ] && sh=SAME
  echo "ARM $N $det shapes=$sh | $(printf '%s | ' "${hs[@]}")"
  ARMRES[$N]=$det; }

C1M="-c 1048576 --spec-draft-ubatch 512"; C100="-c 102400"
arm A0 X=1 -- $C1M
if [ "${ARMRES[A0]}" = DET ]; then echo "VERDICT NOT-REPRODUCED (base 1M identical over $BOOTS boots; rerun BOOTS=6 before closing)"; exit 0; fi
arm C0 X=1 -- $C100
[ "${ARMRES[C0]}" = DET ] || { echo "VERDICT INVALID-CONTROL (100K not deterministic either: the cause is not 1M-specific)"; }
ALL=(LLAMA_QSA_POOL_Q8=0 GGML_CUDA_FA_DET=1 GGML_CUDA_Q4_FA_FIXUP_FAST=0 LLAMA_DEEPCTX_LADDER=0 LLAMA_UB_KV_LOAN=0
     LLAMA_PLE_ASYNC_WARM=0 LLAMA_PLE_HINT=0 LLAMA_DRAFT_WINDOW_CAP=off GGML_CUDA_GDN_SIDE=0 GGML_CUDA_Q4_AUX_STREAM=0
     LLAMA_SELFCOMMIT=0 GGML_CUDA_DISABLE_GRAPHS=1)
arm ALL "${ALL[@]}" -- $C1M
if [ "${ARMRES[ALL]}" != DET ]; then
  arm NOSPEC X=1 -- $C1M --spec-type none
  echo "VERDICT OUTSIDE-SET (all switches on is still ${ARMRES[ALL]}; NOSPEC=${ARMRES[NOSPEC]}: DET there = the cause is in the draft/verify path)"; exit 0
fi
arm C1     LLAMA_QSA_POOL_Q8=1 -- $C100
arm Q8OFF  LLAMA_QSA_POOL_Q8=0 -- $C1M
arm FADET  GGML_CUDA_FA_DET=1 GGML_CUDA_Q4_FA_FIXUP_FAST=0 -- $C1M
arm LADDER LLAMA_DEEPCTX_LADDER=0 LLAMA_UB_KV_LOAN=0 -- $C1M
arm PLE    LLAMA_PLE_ASYNC_WARM=0 LLAMA_PLE_HINT=0 -- $C1M
arm DWIN   LLAMA_DRAFT_WINDOW_CAP=off -- $C1M
arm STREAM GGML_CUDA_GDN_SIDE=0 GGML_CUDA_Q4_AUX_STREAM=0 -- $C1M
arm SELFC  LLAMA_SELFCOMMIT=0 -- $C1M
arm GRAPHS GGML_CUDA_DISABLE_GRAPHS=1 -- $C1M
causes=""; for n in Q8OFF FADET LADDER PLE DWIN STREAM SELFC GRAPHS; do [ "${ARMRES[$n]}" = DET ] && causes="$causes $n"; done
echo "VERDICT CAUSE-ARMS:${causes:- none-single (interaction: bisect ALL by halves)} C1=${ARMRES[C1]}"
echo "TESTQ END $(date -u +%FT%TZ) out=$O0"
