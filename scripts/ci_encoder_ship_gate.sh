#!/usr/bin/env bash
# Deterministic, self-contained local GPU encoder ship gate for llamAmpere (v0.9.6.4+).
# Runs entirely inside a fresh temp directory, generates its own fresh .ampcal, wraps every
# command in `timeout ${GATE_CMD_TIMEOUT:-120}s`, and tests both negative fail-closed guards
# and positive end-to-end cal -> YAQA -> Vernier quantize -> CUDA polish.
#
# Usage:
#   scripts/ci_encoder_ship_gate.sh [bin_dir]
# Env overrides:
#   BIN_DIR           Directory containing encoder binaries (auto-detected if omitted)
#   MODEL             Input tiny MoE GGUF fixture (default: /mnt/data/surge/encqual-tmp/test_amp_sprint1_remed/tiny_moe_a.gguf)
#   CAL_TEXT          Calibration text fixture (default: /mnt/data/surge/encqual-tmp/test_amp_sprint1_remed/tiny_cal.txt)
#   GATE_CMD_TIMEOUT  Per-command timeout in seconds (default: 120)
#   YAQA_TOKENS       YAQA calibration tokens for gate run (default: 256)
#   KEEP_WORK         Set to 1 to keep the temp directory after exit
set -euo pipefail

BIN_DIR="${1:-${BIN_DIR:-}}"
if [ -z "$BIN_DIR" ]; then
    for cand in "./build/bin" "./build-tools-cuda/bin" "/home/jakek/build-v0964-int/bin"; do
        if [ -x "${cand}/llama-amp-quantize" ]; then
            BIN_DIR="$cand"
            break
        fi
    done
fi

MODEL="${MODEL:-/mnt/data/surge/encqual-tmp/test_amp_sprint1_remed/tiny_moe_a.gguf}"
CAL_TEXT="${CAL_TEXT:-/mnt/data/surge/encqual-tmp/test_amp_sprint1_remed/tiny_cal.txt}"
GATE_CMD_TIMEOUT="${GATE_CMD_TIMEOUT:-120}"
YAQA_TOKENS="${YAQA_TOKENS:-256}"
KEEP_WORK="${KEEP_WORK:-0}"

for req_bin in test-amp-quant llama-amp-cal llama-amp-quantize llama-kl-polish; do
    if [ -z "$BIN_DIR" ] || [ ! -x "${BIN_DIR}/${req_bin}" ]; then
        echo "ERROR: missing executable '${BIN_DIR:-<unset>}/${req_bin}'" >&2
        exit 2
    fi
done
[ -f "$MODEL" ] || { echo "ERROR: missing MODEL fixture '$MODEL'" >&2; exit 2; }
[ -f "$CAL_TEXT" ] || { echo "ERROR: missing CAL_TEXT fixture '$CAL_TEXT'" >&2; exit 2; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/llamampere_enc_gate.XXXXXX")"
cleanup() {
    if [ "$KEEP_WORK" = "1" ]; then
        echo "KEEP_WORK=1: preserving $TMP"
    else
        rm -rf "$TMP"
    fi
}
trap cleanup EXIT

export LD_LIBRARY_PATH="${BIN_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
T_ALL=$(date +%s)

run_timed() {
    timeout "${GATE_CMD_TIMEOUT}s" "$@"
}

step_ok() {
    local name="$1" t0="$2"
    echo "PASS [${name}] ($(( $(date +%s) - t0 ))s)"
}

echo "=== llamAmpere Encoder Ship Gate ==="
echo "BIN_DIR=${BIN_DIR}"
echo "MODEL=${MODEL}"
echo "TMP=${TMP}"
echo "GATE_CMD_TIMEOUT=${GATE_CMD_TIMEOUT}s YAQA_TOKENS=${YAQA_TOKENS}"

# ------------------------------------------------------------------------------
# 1. Fast elementwise polish contract test (CPU + CUDA parity & arena reuse)
# ------------------------------------------------------------------------------
t0=$(date +%s)
run_timed "${BIN_DIR}/test-amp-quant" --only-polish-elem > "${TMP}/polish_elem.log" 2>&1 || {
    cat "${TMP}/polish_elem.log" >&2
    exit 1
}
grep -q "POLISH-ELEM TESTS PASSED" "${TMP}/polish_elem.log" || {
    cat "${TMP}/polish_elem.log" >&2
    exit 1
}
step_ok "polish-elem" "$t0"

# ------------------------------------------------------------------------------
# 2. Positive: generate fresh self-contained .ampcal
# ------------------------------------------------------------------------------
t0=$(date +%s)
run_timed "${BIN_DIR}/llama-amp-cal" \
    -m "$MODEL" \
    -f "$CAL_TEXT" \
    --tokens 4096 --deep-frac 0 --allow-degraded-cal --allow-incomplete-routed-cal \
    -o "${TMP}/fresh.ampcal" \
    > "${TMP}/cal_fresh.log" 2>&1 || {
    cat "${TMP}/cal_fresh.log" >&2
    exit 1
}
[ -s "${TMP}/fresh.ampcal" ] || { echo "FAIL: fresh.ampcal missing or empty" >&2; exit 1; }
step_ok "fresh-cal" "$t0"

cat > "${TMP}/plan_ait2v.txt" <<'EOF'
blk.0.attn_q.weight ait2v
blk.0.attn_output.weight ait3v2
blk.0.ffn_gate_exps.weight ait2v
blk.0.ffn_up_exps.weight ait2v
blk.0.ffn_down_exps.weight ait2v
EOF

cat > "${TMP}/plan_ait3v2.txt" <<'EOF'
blk.0.attn_q.weight ait3v2
blk.0.attn_output.weight ait3v2
blk.0.ffn_gate_exps.weight ait3v2
blk.0.ffn_up_exps.weight ait3v2
blk.0.ffn_down_exps.weight ait3v2
EOF

# ------------------------------------------------------------------------------
# 3. Negative guard: stale/mismatched .ampcal must be refused
# ------------------------------------------------------------------------------
t0=$(date +%s)
python3 - "${TMP}/fresh.ampcal" "${TMP}/stale.ampcal" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
b = bytearray(open(src, "rb").read())
# Flip bytes inside header fingerprint/metadata region to simulate a mismatched calibration file.
off = min(64, len(b) - 1)
b[off] ^= 0xFF
open(dst, "wb").write(b)
PY
if run_timed "${BIN_DIR}/llama-amp-quantize" \
    -m "$MODEL" \
    --cal "${TMP}/stale.ampcal" \
    --plan-file "${TMP}/plan_ait3v2.txt" --force-plan \
    --work-dir "${TMP}/shards_stale_cal" --keep-work \
    --no-yaqa --no-kl-polish --draft-encode --smoke-tokens 0 \
    -o "${TMP}/stale_cal.gguf" \
    > "${TMP}/guard_stale_cal.log" 2>&1; then
    echo "FAIL [guard-stale-cal]: stale .ampcal was unexpectedly accepted" >&2
    cat "${TMP}/guard_stale_cal.log" >&2
    exit 1
fi
grep -qiE "fingerprint mismatch|checksum mismatch|corrupt|invalid|mismatch" "${TMP}/guard_stale_cal.log" || {
    echo "FAIL [guard-stale-cal]: unexpected error message" >&2
    cat "${TMP}/guard_stale_cal.log" >&2
    exit 1
}
step_ok "guard-stale-cal" "$t0"

# ------------------------------------------------------------------------------
# 4. Negative guard: YAQA A-factor row-plan drop fails closed without --allow-yaqa-a-drop
# ------------------------------------------------------------------------------
t0=$(date +%s)
if run_timed env AMP_VERIFY_TRACE=1 "${BIN_DIR}/llama-amp-quantize" \
    -m "$MODEL" \
    --cal "${TMP}/fresh.ampcal" \
    --yaqa --yaqa-tokens "$YAQA_TOKENS" \
    --allow-degraded-cal --allow-incomplete-routed-cal --allow-yaqa-noop --allow-unranked-experts --allow-low-confidence-ranking \
    --plan-file "${TMP}/plan_ait2v.txt" --force-plan \
    --work-dir "${TMP}/shards_yaqa_strict" --keep-work \
    --no-kl-polish --draft-encode --smoke-tokens 0 \
    -o "${TMP}/strict_ait2v.gguf" \
    > "${TMP}/guard_yaqa_drop.log" 2>&1; then
    echo "FAIL [guard-yaqa-drop]: expected strict ait2v without --allow-yaqa-a-drop to fail closed" >&2
    cat "${TMP}/guard_yaqa_drop.log" >&2
    exit 1
fi
grep -q "pass --allow-yaqa-a-drop to override" "${TMP}/guard_yaqa_drop.log" || {
    echo "FAIL [guard-yaqa-drop]: missing fail-closed override message" >&2
    cat "${TMP}/guard_yaqa_drop.log" >&2
    exit 1
}
grep -q "br=512" "${TMP}/guard_yaqa_drop.log" && {
    echo "FAIL [guard-yaqa-drop]: unexpected br=512 on Vernier" >&2
    exit 1
} || true
step_ok "guard-yaqa-drop" "$t0"

# ------------------------------------------------------------------------------
# 5. Positive: fresh cal -> YAQA -> Vernier quantize (ait3v2, br=16)
# ------------------------------------------------------------------------------
t0=$(date +%s)
run_timed env AMP_VERIFY_TRACE=1 "${BIN_DIR}/llama-amp-quantize" \
    -m "$MODEL" \
    --cal "${TMP}/fresh.ampcal" \
    --yaqa --yaqa-tokens "$YAQA_TOKENS" \
    --allow-degraded-cal --allow-incomplete-routed-cal --allow-yaqa-noop --allow-unranked-experts --allow-low-confidence-ranking \
    --plan-file "${TMP}/plan_ait3v2.txt" --force-plan \
    --work-dir "${TMP}/shards_ok" --keep-work \
    --no-kl-polish --draft-encode --smoke-tokens 0 \
    -o "${TMP}/tiny_vernier.gguf" \
    > "${TMP}/quant_ok.log" 2>&1 || {
    cat "${TMP}/quant_ok.log" >&2
    exit 1
}
[ -s "${TMP}/tiny_vernier.gguf" ] || { echo "FAIL: tiny_vernier.gguf missing" >&2; exit 1; }
grep -q "DONE in " "${TMP}/quant_ok.log" || { tail -n 30 "${TMP}/quant_ok.log" >&2; exit 1; }
grep -q "br=512" "${TMP}/quant_ok.log" && { echo "FAIL: unexpected br=512 on Vernier" >&2; exit 1; } || true
step_ok "quant-vernier-yaqa" "$t0"

# ------------------------------------------------------------------------------
# 6. Negative guard: stale shard magic/version must be refused on resume (resumed=0)
# ------------------------------------------------------------------------------
t0=$(date +%s)
cp -a "${TMP}/shards_ok" "${TMP}/shards_stale_ver"
python3 - "${TMP}/shards_stale_ver" <<'PY'
import glob, sys
d = sys.argv[1]
files = sorted(glob.glob(d + "/**/*.shard", recursive=True))
assert files, f"no .shard files found in {d}"
for f in files:
    b = bytearray(open(f, "rb").read())
    assert len(b) >= 96, f"truncated shard {f}: {len(b)} bytes"
    # Mutate header magic version byte (e.g. AMPSHD03 -> AMPSHD02) to simulate older shard version.
    b[7] = ord("2") if b[7] != ord("2") else ord("1")
    open(f, "wb").write(b)
PY
run_timed "${BIN_DIR}/llama-amp-quantize" \
    -m "$MODEL" \
    --cal "${TMP}/fresh.ampcal" \
    --yaqa --yaqa-tokens "$YAQA_TOKENS" \
    --allow-degraded-cal --allow-incomplete-routed-cal --allow-yaqa-noop --allow-unranked-experts --allow-low-confidence-ranking \
    --plan-file "${TMP}/plan_ait3v2.txt" --force-plan \
    --work-dir "${TMP}/shards_stale_ver" --keep-work \
    --no-kl-polish --draft-encode --smoke-tokens 0 \
    -o "${TMP}/tiny_vernier_stale_resume.gguf" \
    > "${TMP}/guard_stale_shard.log" 2>&1 || {
    cat "${TMP}/guard_stale_shard.log" >&2
    exit 1
}
RESUMED=$(grep -oE "resumed=[0-9]+" "${TMP}/guard_stale_shard.log" | tail -n 1 | cut -d= -f2 || echo "")
if [ "$RESUMED" != "0" ]; then
    echo "FAIL [guard-stale-shard]: expected resumed=0, got resumed=${RESUMED:-MISSING}" >&2
    tail -n 30 "${TMP}/guard_stale_shard.log" >&2
    exit 1
fi
step_ok "guard-stale-shard" "$t0"

# ------------------------------------------------------------------------------
# 7. Positive: CUDA row-scale polish smoke on Vernier student
# ------------------------------------------------------------------------------
t0=$(date +%s)
cat > "${TMP}/two_chat_docs.txt" <<'EOF'
<|im_start|>user
Explain why row scaling preserves cosine direction on quantized matrices with a short example.
<|im_end|>
<|im_start|>assistant
Multiplying each output row by a positive scalar adjusts magnitude without changing relative column ratios.
<|im_end|>
<|amp_doc|>
<|im_start|>user
Describe the difference between diagonal curvature and full Hessian feedback during block quantization.
<|im_end|>
<|im_start|>assistant
Diagonal curvature weights each coordinate independently, while full Hessian feedback propagates rounding error forward.
<|im_end|>
EOF
run_timed "${BIN_DIR}/llama-kl-polish" \
    --teacher "$MODEL" \
    --student "${TMP}/tiny_vernier.gguf" \
    --calib "${TMP}/two_chat_docs.txt" \
    --polish-recipe nov \
    --steps 2 --seqs-per-step 1 --val-every 1 \
    --seq-len 64 --deep-ctx 128 --loss-start 0 \
    --train-tokens 512 --val-tokens 256 --guard-val-kl \
    > "${TMP}/polish_ok.log" 2>&1 || {
    cat "${TMP}/polish_ok.log" >&2
    exit 1
}
grep -qE "scales=|gpu_tape=|val_loss=" "${TMP}/polish_ok.log" || {
    tail -n 40 "${TMP}/polish_ok.log" >&2
    exit 1
}
step_ok "cuda-polish-smoke" "$t0"

# ------------------------------------------------------------------------------
# 8. Negative guard: stale .patch.journal must be refused at startup
# ------------------------------------------------------------------------------
t0=$(date +%s)
touch "${TMP}/tiny_vernier.gguf.patch.journal"
if run_timed "${BIN_DIR}/llama-kl-polish" \
    --teacher "$MODEL" \
    --student "${TMP}/tiny_vernier.gguf" \
    --calib "${TMP}/two_chat_docs.txt" \
    --steps 1 --seq-len 64 --train-tokens 256 --val-tokens 128 \
    > "${TMP}/guard_stale_journal.log" 2>&1; then
    rm -f "${TMP}/tiny_vernier.gguf.patch.journal"
    echo "FAIL [guard-stale-journal]: stale rollback journal was unexpectedly ignored" >&2
    cat "${TMP}/guard_stale_journal.log" >&2
    exit 1
fi
rm -f "${TMP}/tiny_vernier.gguf.patch.journal"
grep -q "stale rollback journal exists" "${TMP}/guard_stale_journal.log" || {
    echo "FAIL [guard-stale-journal]: missing expected journal refusal message" >&2
    cat "${TMP}/guard_stale_journal.log" >&2
    exit 1
}
step_ok "guard-stale-journal" "$t0"

echo "=== ALL ENCODER SHIP GATE CHECKS PASSED ($(( $(date +%s) - T_ALL ))s) ==="
