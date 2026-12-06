#!/usr/bin/env bash
# Phase 1.5: DSpark QAT fine-tune runner on Colab G4/H100 for NQ-AI658-H8-InkMod.
# Pure offline QAT at exact ship precision (Q8_0 + fp16 fold STE from step 1),
# calibrated directly against llama-server on NQ-AI658-H8-InkMod (SJ-KVaRN 4/4,
# native SWA-4K + dynamic INKLSA-SJ, AI6.5NL + AI8H).
#
# Phases (resumable via $R/P15.<phase>.done):
#   check      : verify GPU, binaries, torch, w0 SHA256, model & drafter files, disk
#   selrep     : fresh on-policy NQ-AI658-H8-InkMod sel (100K x2 + 32K x2) + rep (100K/32K/3K)
#   parity     : step-0 server vs PyTorch DSpark parity check on NQ-AI658-H8-InkMod
#   dump       : exact NQ-AI658-H8-InkMod features [5,23,41,48] + top-64 logits for sel/rep/strain/ltrain
#   base       : step-0 shipped drafter eval + server calibration (CAL rep100/32/3)
#   profile    : 3-step memory/speed verification on sel
#   train      : QAT (Q8_0 + fold STE from step 1), mixed 65% long (95-99K) + 35% short
#   rep        : best.pt vs step-0 shipped on held-out rep100, rep32, rep3
#   export     : export Q8_0-fold GGUF (453,522,464 B) with byte-exact round-trip check
#   postcheck  : live llama-server rep100 verification with exported drafter vs step-0
#
# Usage: run_dspark_inkmod_colab.sh [phase ...]
set -uo pipefail

R=${R:-/root/dst}
T=$R/wt/tools/dsparktrain
D=$R/data
O=$R/out
PY=${PY:-/mnt/data/inkflags/venv/bin/python}
M=${M:-$R/model/NQ-AI658-H8-InkMod.gguf}
DQ=$R/model/Inkling-2-Mini-DSpark-Q8_0.gguf
DF=$R/model/Inkling-2-Mini-DSpark-Q8_0-fold.gguf
DB=$R/model/Inkling-2-Mini-DSpark-BF16.gguf

KVF="-ctk sjkvarn4 -ctv sjkvarn4"
UBF=${UBF:-"-b 2048 -ub 1024"}
PORT=${PORT:-18480}

STEPS=${STEPS:-300}
LR=${LR:-2e-5}
WARMUP=${WARMUP:-20}
LOSS=${LOSS:-e4}
KL=${KL:-0.1}
SPS=${SPS:-2}
APS=${APS:-1024}
FRAC2=${FRAC2:-0.65}
EVAL_EVERY=${EVAL_EVERY:-25}
EVAL_STRIDE=${EVAL_STRIDE:-8}
STOPNG=${STOPNG:-100}
CALTOL=${CALTOL:-5.0}
CL=${CL:-32}
export DSPARK_EVAL_CHUNK=${DSPARK_EVAL_CHUNK:-64}
export PYTHONPATH=$R/wt/gguf-py
export LLAMA_ARG_NO_CACHE_DISK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$D" "$O" "$R/run"

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$R/run.log"; }
done_or() { [ -e "$R/P15.$1.done" ] && { log "skip $1"; return 0; }; return 1; }

TRAINARGS="--w0 $R/w0 --drafter $DF --bf16 $DB"
DUMPS="$R/bin/llama-dspark-dump -m $M -ngl 99 -fa on -t 8 -c 12288 -b 2048 -ub 1024 $KVF"
DUMPL="$R/bin/llama-dspark-dump -m $M -ngl 99 -fa on -t 8 -c 110592 $UBF $KVF"
SPEC="--env LLAMA_DEEPCTX_LADDER=1 --timeout 3600"

ph_check() {
  done_or check && return
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader | tee -a "$R/run.log"
  "$R/bin/llama-server" --version >> "$R/run.log" 2>&1 || { log 'llama-server failed to start'; return 1; }
  ("$R/bin/llama-dspark-dump" 2>&1 || true) | grep -q 'usage:' || { log 'llama-dspark-dump failed to start'; return 1; }
  "$PY" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30, 1), 'GiB')" | tee -a "$R/run.log" \
    || { log 'torch CUDA unusable'; return 1; }
  ( cd "$R/w0" && sha256sum -c SHA256SUMS ) >> "$R/run.log" 2>&1 || { log 'w0 checksum mismatch'; return 1; }
  for f in "$M" "$DQ" "$DF" "$DB" "$D/short_train.seq" "$D/lseq/train.seq" "$D/wiki.test.raw"; do
    [ -s "$f" ] || { log "missing $f"; return 1; }
  done
  df -h "$R" | tail -1 | tee -a "$R/run.log"
  local free
  free=$(df -BG --output=avail "$R" | tail -1 | tr -dc 0-9)
  (( free >= 80 )) || { log "only ${free} GB free, need >= 80"; return 1; }
  touch "$R/P15.check.done"
  log 'check ok'
}

ph_selrep() {
  done_or selrep && return
  # Fresh on-policy NQ-AI658-H8-InkMod replies with shipped drafter (seeds 101-103, disjoint from Taichi gate seeds 1-6)
  for row in "sel100 100000 110592 101,102 3072" "sel32 32000 40960 101,102 3072" "rep100 100000 110592 103 5120" "rep32 32000 40960 103 5120" "rep3 3000 16384 101,102 5120"; do
    set -- $row
    local c="$O/sr_$1"
    [ -e "$c/result.json" ] && continue
    local ru=""
    [[ $1 == sel* ]] && ru=--reuse
    "$PY" "$T/spec_check.py" --bin "$R/bin" --model "$M" --drafter "$DF" --out "$c" \
      --seeds "$4" --plen "$2" --ctx "$3" --npred "$5" --wiki "$D/wiki.test.raw" \
      --port $((PORT + 2)) $SPEC $ru --extra="$KVF $UBF" > "$c.log" 2>&1 \
      || { log "selrep $1 failed: $(tail -5 "$c.log" | tr '\n' ' ')"; return 1; }
    log "selrep $1 $(grep DONE "$c.log" | cut -c1-300)"
  done
  "$PY" - "$O" "$D" <<'PY' || { log 'selrep concat failed'; return 1; }
import struct, sys
O, D = sys.argv[1:]
def rd(p):
    b = open(p, 'rb').read(); n = struct.unpack_from('<i', b, 0)[0]; o = 4; out = []
    for _ in range(n):
        L, npr = struct.unpack_from('<ii', b, o); o += 8; out.append((npr, list(struct.unpack_from(f'<{L}i', b, o)))); o += 4 * L
    return out
def wr(p, seqs):
    with open(p, 'wb') as f:
        f.write(struct.pack('<i', len(seqs)))
        for npr, s in seqs:
            f.write(struct.pack('<ii', len(s), npr)); f.write(struct.pack(f'<{len(s)}i', *s))
wr(f'{D}/sel.seq', rd(f'{O}/sr_sel100/calib.seq') + rd(f'{O}/sr_sel32/calib.seq'))
for r in ('rep100', 'rep32', 'rep3'):
    wr(f'{D}/{r}.seq', rd(f'{O}/sr_{r}/calib.seq'))
PY
  touch "$R/P15.selrep.done"
}

ph_parity() {
  done_or parity && return
  $DUMPS -md "$DF" --ds-in "$D/rep3.seq" --ds-out "$O/par_rep3" --ds-parity 8 --ds-walk 4 --ds-sample-k 20 --ds-seed 1 \
    > "$R/parity_dump.log" 2>&1 || { log "parity dump failed: $(tail -3 "$R/parity_dump.log" | tr '\n' ' ')"; return 1; }
  "$PY" "$T/parity.py" --w0 "$R/w0" --drafter "$DF" --bf16 "$DB" --seq "$D/rep3.seq" --par "$O/par_rep3" --refold --out "$O/parity.json" \
    > "$R/parity_check.log" 2>&1 || { log "parity check failed: $(tail -5 "$R/parity_check.log" | tr '\n' ' ')"; return 1; }
  log "parity $(tail -3 "$R/parity_check.log" | tr '\n' ' ' | cut -c1-400)"
  rm -f "$O/par_rep3.par.bin" "$O/par_rep3.par.feat"
  touch "$R/P15.parity.done"
}

ph_dump() {
  done_or dump && return
  for s in "sel $D/sel.seq f32 L" "rep100 $D/rep100.seq f32 L" "rep32 $D/rep32.seq f32 L" "rep3 $D/rep3.seq f32 S" "strain $D/short_train.seq bf16 S" "ltrain $D/lseq/train.seq bf16 L"; do
    set -- $s
    [ -e "$D/$1.dump.done" ] && continue
    local cmd="$DUMPL"
    [ "$4" = "S" ] && cmd="$DUMPS"
    $cmd --ds-in "$2" --ds-out "$D/$1" --ds-dtype "$3" > "$R/dump_$1.log" 2>&1 \
      || { log "dump $1 failed: $(tail -3 "$R/dump_$1.log" | tr '\n' ' ')"; return 1; }
    touch "$D/$1.dump.done"
    log "dump $1 $(grep -E 'seqs,' "$R/dump_$1.log" | tail -1)"
  done
  touch "$R/P15.dump.done"
}

ph_base() {
  done_or base && return
  "$PY" "$T/train.py" $TRAINARGS --out "$O/base" --eval-only --shipped-fold --sel "$D/sel:$D/sel.seq" \
    > "$R/base_sel.log" 2>&1 || { log 'base sel failed'; return 1; }
  for r in rep100 rep32 rep3; do
    "$PY" "$T/train.py" $TRAINARGS --out "$O/base" --eval-only --shipped-fold --rep "$D/$r:$D/$r.seq" \
      > "$R/base_$r.log" 2>&1 || { log "base $r failed"; return 1; }
  done
  "$PY" - "$O" "$R" "$CALTOL" <<'PY' > "$R/cal.txt" || { log 'cal compare failed'; return 1; }
import json, sys
O, R, tol = sys.argv[1], sys.argv[2], float(sys.argv[3])
def ev(f):
    return json.loads([l for l in open(f) if '"eval"' in l][-1])
for r, f in (('rep100', 'base_rep100.log'), ('rep32', 'base_rep32.log'), ('rep3', 'base_rep3.log')):
    e = ev(f'{R}/{f}'); s = json.load(open(f'{O}/sr_{r}/result.json'))
    srv = sum(s['mean_len']) / len(s['mean_len']); off = e['tok_round_sim_mb']
    diff = 100 * (off / srv - 1)
    print(f"CAL {r} prompt {s['prompt_tokens']} server_tok_round {srv:.3f} (per request {s['mean_len']}) offline_mb {off:.3f} diff {diff:+.2f}% "
          f"srv_acc_pos {s['acc_per_pos']} BAD {int(abs(diff) > tol)}")
e = ev(f'{R}/base_sel.log')
print('BASE sel E_mb', e['E_mb'], 'E_exact', e['E'], 'round_sim_mb', e['tok_round_sim_mb'], 'alpha_mb', e['alpha_mb'])
PY
  cat "$R/cal.txt" | tee -a "$R/run.log"
  grep -q 'rep100 .*BAD 1' "$R/cal.txt" && { log "CAL_STOP: offline vs server differ > ${CALTOL}% at 100K"; return 1; }
  touch "$R/P15.base.done"
}

ph_profile() {
  done_or profile && return
  if ! "$PY" "$T/train.py" $TRAINARGS --train "$D/sel:$D/sel.seq" --sel "$D/sel:$D/sel.seq" \
      --lr "$LR" --loss "$LOSS" --kl "$KL" --seqs-per-step "$SPS" --anchors-per-seq "$APS" \
      --chunk-long "$CL" --eval-stride "$EVAL_STRIDE" --out "$R/prof" --profile 3 > "$R/profile.log" 2>&1; then
    log "profile CL=$CL failed, retrying CL=16"
    CL=16
    "$PY" "$T/train.py" $TRAINARGS --train "$D/sel:$D/sel.seq" --sel "$D/sel:$D/sel.seq" \
      --lr "$LR" --loss "$LOSS" --kl "$KL" --seqs-per-step "$SPS" --anchors-per-seq "$APS" \
      --chunk-long "$CL" --eval-stride "$EVAL_STRIDE" --out "$R/prof" --profile 3 > "$R/profile.log" 2>&1 \
      || { log "profile failed: $(tail -5 "$R/profile.log" | tr '\n' ' ')"; return 1; }
  fi
  echo "$CL" > "$R/cl_selected.txt"
  log "profile CL=$CL $(grep -E 'mem_gib|mean_step' "$R/profile.log" | tail -2 | tr '\n' ' ' | cut -c1-400)"
  touch "$R/P15.profile.done"
}

ph_train() {
  done_or train && return
  [ -f "$R/cl_selected.txt" ] && CL=$(cat "$R/cl_selected.txt")
  rm -f "$R/run/log.jsonl" "$R/run/best.pt"
  "$PY" "$T/train.py" $TRAINARGS \
    --train "$D/strain:$D/short_train.seq" --train2 "$D/ltrain:$D/lseq/train.seq" --frac2 "$FRAC2" \
    --sel "$D/sel:$D/sel.seq" \
    --lr "$LR" --warmup "$WARMUP" --loss "$LOSS" --kl "$KL" \
    --seqs-per-step "$SPS" --anchors-per-seq "$APS" --chunk-long "$CL" \
    --steps "$STEPS" --eval-every "$EVAL_EVERY" --ckpt-every 50 \
    --stop-no-gain "$STOPNG" --eval-stride "$EVAL_STRIDE" --out "$R/run" \
    > "$R/train.log" 2>&1 || { log "train failed: $(tail -5 "$R/train.log" | tr '\n' ' ')"; return 1; }
  grep -q '"stop": "no_gain"' "$R/run/log.jsonl" && { log "NO_GAIN: sel never beat step 0 by step ${STOPNG}"; return 1; }
  touch "$R/P15.train.done"
  log "train ok $(grep saved "$R/run/log.jsonl" | tail -1)"
}

ph_rep() {
  done_or rep && return
  grep -q '"saved": "best.pt"' "$R/run/log.jsonl" || { log 'NO_IMPROVEMENT: best.pt never beat step 0'; return 1; }
  for r in rep100 rep32 rep3; do
    "$PY" "$T/train.py" $TRAINARGS --out "$O/best" --eval-only --init "$R/run/best.pt" --rep "$D/$r:$D/$r.seq" \
      > "$R/rep_$r.log" 2>&1 || { log "rep $r failed"; return 1; }
    log "rep $r best $(tail -1 "$R/rep_$r.log" | cut -c1-500)"
    log "rep $r base $(grep '"eval"' "$R/base_$r.log" | tail -1 | cut -c1-500)"
  done
  touch "$R/P15.rep.done"
}

ph_export() {
  done_or export && return
  [ -e "$R/run/best.pt" ] && grep -q '"saved": "best.pt"' "$R/run/log.jsonl" || { log 'nothing to export'; return 1; }
  "$PY" "$T/export.py" "$R/run/best.pt" "$DQ" "$DB" "$R/w0" "$O/Inkling-2-Mini-DSpark-InkMod" \
    --fold-script "$R/wt/ink_dspark_fold.py" > "$R/export.log" 2>&1 \
    || { log "export failed: $(tail -5 "$R/export.log" | tr '\n' ' ')"; return 1; }
  touch "$R/P15.export.done"
  log "export $(tail -1 "$R/export.log" | cut -c1-400)"
}

ph_postcheck() {
  done_or postcheck && return
  local new_df="$O/Inkling-2-Mini-DSpark-InkMod-Q8_0-fold.gguf"
  [ -s "$new_df" ] || { log "missing exported drafter $new_df"; return 1; }
  for row in "post_rep100 100000 110592 103 5120" "post_rep32 32000 40960 103 5120"; do
    set -- $row
    local c="$O/$1"
    [ -e "$c/result.json" ] && continue
    "$PY" "$T/spec_check.py" --bin "$R/bin" --model "$M" --drafter "$new_df" --out "$c" \
      --seeds "$4" --plen "$2" --ctx "$3" --npred "$5" --wiki "$D/wiki.test.raw" \
      --port $((PORT + 4)) $SPEC --extra="$KVF $UBF" > "$c.log" 2>&1 \
      || { log "postcheck $1 failed: $(tail -5 "$c.log" | tr '\n' ' ')"; return 1; }
    log "postcheck $1 $(grep DONE "$c.log" | cut -c1-300)"
  done
  touch "$R/P15.postcheck.done"
}

PHASES=${*:-check selrep parity dump base profile train rep export postcheck}
for p in $PHASES; do
  log "PHASE $p"
  ph_$p || { log "PHASE $p FAILED"; exit 1; }
done
log ALL_DONE
