# BURNDOWN-TESTS (v0.9.3 surge) shared settings, sourced by the BD3-*.sh job scripts. Override BIN / NANO / WANT_SHA from the submit env.
W=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # the scripts/burndown dir of the worktree this file is in
BIN=${BIN:-/home/jakek/v093surge/build-int/bin}          # int/v093-surge build (rbuild2 stamp .rbuild2 commit=4d5f8f73f...)
WANT_SHA=${WANT_SHA:-4d5f8f73f}
NANO=${NANO:-/mnt/data/surge/pfprior/model/nano-3.4.gguf} # Taichi Nano stand-in; HOME: NANO=/mnt/models/nano-v092rc/nano-3.6-S4a.gguf
Q27=/home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
NANOARGS="-ngl 99 -fa on -ctk sjkvarn4 -ctv sjkvarn4 --cpu-moe -t 8 -lv 4"
# Nano config of the v0.9.2.1 reference run (/mnt/data/surge/wq/nanoprof/T.sh; ~100 tok/s warm at 96K on a Taichi 3090, 300 W). Use it for every Nano SPEED row.
# It needs int/v0921-rc code: the CPU expert split and the 4% prior default are not in int/v093-surge before that merge (bd_ship checks the build).
NANOSHIP="-ngl 99 -ctk sjkvarn4 -ctv sjkvarn4 --no-warmup -lv 4 --cache-ram 0 --cpu-moe --moe-cache-prior 0.04 --spec-draft-vocab-map auto:nano48h"
NANOSHIP_ENV="LLAMA_NANO_IDX_ADAPT_TILE=1 LLAMA_M5_SMQA=1 LLAMA_M5_DRAFT_SHORTLIST=1 LLAMA_DRAFT_HEAD_Q4=1 LLAMA_DRAFT_HOT_AI=1 LLAMA_B1_CARRY_PIN_CHUNKED=0"
S100=/mnt/data/surge/nanobest/s100.txt; S32=/mnt/data/surge/nanobest/s32.txt
OUTB=${OUTB:-/home/jakek/v093surge/burndown/out}
PY=/usr/bin/python3
echo "TESTQ START $(date -u +%FT%TZ) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} bin=$BIN"
bd_sha() {  # the bin must be the candidate build
  local c; c=$(grep -oE 'commit=[0-9a-f]+' $BIN/.rbuild2 2>/dev/null | head -1 | cut -d= -f2)
  case "$c" in ${WANT_SHA}*) ;; *) echo "FAIL WANT_SHA $WANT_SHA but $BIN/.rbuild2 commit=${c:-none}"; echo "VERDICT INVALID wrong binary"; exit 5;; esac; }
bd_ram() {  # host RAM floor for a Nano --cpu-moe engine (~35 GiB experts + page cache); never two Nano jobs at once
  local a; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$a" -ge "$1" ] || { echo "FAIL MemAvailable ${a} GiB < $1 GiB (another Nano / big job on this host?)"; echo "VERDICT INVALID low RAM"; exit 7; }; }
srvab() { env "$@" $PY $W/srvab.py; }   # srvab K=V ... ; prints ROW / VISIT / VERDICT lines
bd_ship() {  # the build must hold every commit named (v0.9.2.1 code + the lane under test); sets WANT_SHA to the build's commit
  local c r=/home/jakek/v093surge/wt-int; c=$(grep -oE 'commit=[0-9a-f]+' $BIN/.rbuild2 2>/dev/null | head -1 | cut -d= -f2)
  for x in "$@"; do git -C $r merge-base --is-ancestor $x "${c:-none}" 2>/dev/null || { echo "FAIL build ${c:-none} in $BIN does not contain $x"; echo "VERDICT INVALID wrong binary: needs a build of int/v093-surge with int/v0921-rc merged"; exit 5; }; done
  WANT_SHA=$c; echo "SHIP build $c contains $*"; }
