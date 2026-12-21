# BURNDOWN-TESTS (v0.9.3 surge) shared settings, sourced by the BD3-*.sh job scripts. Override BIN / NANO / WANT_SHA from the submit env.
W=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # the scripts/burndown dir of the worktree this file is in
BIN=${BIN:-/home/jakek/v093surge/build-int/bin}          # int/v093-surge build (rbuild2 stamp .rbuild2 commit=4d5f8f73f...)
WANT_SHA=${WANT_SHA:-4d5f8f73f}
NANO=${NANO:-/mnt/data/surge/pfprior/model/nano-3.4.gguf} # Taichi Nano stand-in; HOME: NANO=/mnt/models/nano-v092rc/nano-3.6-S4a.gguf
Q27=/home/jakek/qwen38-bench/models/mixbase-p76/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI4.gguf
NANOARGS="-ngl 99 -fa on -ctk sjkvarn4 -ctv sjkvarn4 --cpu-moe -t 8 -lv 4"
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
