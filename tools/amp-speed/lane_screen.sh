#!/usr/bin/env bash
# Gate G1 screen: run concurrent single-tensor encodes as separate processes
# under CUDA MPS to measure SM-idleness headroom before building in-process lanes.
#
# Usage:
#   lane_screen.sh --bin <llama-amp-quantize> --model <single_tensor.gguf> \
#                  --plan-file <plan.txt> (--cal <cal.ampcal> | --no-cal) [options]
#
# Options:
#   --lanes <list>          Comma/space list of unique lane counts (default: "4,8")
#   --gpu <id>              Physical GPU index for CUDA_VISIBLE_DEVICES (default: 0)
#   --threads <N>           Fixed -t thread count per multi-lane worker (default: max(1, nproc/max_lanes))
#   --serial-threads <N>    Optional -t thread count for warmup/serial baseline (default: encoder default)
#   --out-dir <dir>         Output directory for logs, temp outputs, summary.tsv
#   --no-serial             Skip 1-lane serial baseline (no PASS_G1 verdict without baseline)
#   --no-warmup             Skip discarded 1-lane warm-up before serial baseline
#   --allow-partial-cal     Pass --allow-partial-cal to llama-amp-quantize
#   --force-plan            Pass --force-plan to llama-amp-quantize
#   --extra-args "<args>"   Additional raw flags passed to llama-amp-quantize
#   --mps-active-pct <N>    Optional CUDA_MPS_ACTIVE_THREAD_PERCENTAGE (default: unset)
#   --use-existing-mps      Do not start/stop a private MPS control daemon
#   --keep-outputs          Keep encoded out.gguf files (default: deleted after each wave)
#   --dry-run               Print exact commands without starting MPS or encoding
#   -h, --help              Show this help
set -euo pipefail

BIN="${AMP_QUANT_BIN:-}"
MODEL="${MODEL:-}"
PLAN_FILE="${PLAN_FILE:-}"
CAL_FILE="${CAL_FILE:-}"
NO_CAL=0
LANES_SPEC="4,8"
GPU_ID="${GPU_ID:-0}"
THREADS=""
SERIAL_THREADS=""
OUT_DIR=""
RUN_SERIAL=1
RUN_WARMUP=1
ALLOW_PARTIAL_CAL=0
FORCE_PLAN=0
EXTRA_ARGS="${EXTRA_ARGS:-}"
MPS_ACTIVE_PCT=""
USE_EXISTING_MPS=0
KEEP_OUTPUTS=0
DRY_RUN=0

usage() {
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --bin)               BIN="$2"; shift 2 ;;
        --model)             MODEL="$2"; shift 2 ;;
        --plan-file)         PLAN_FILE="$2"; shift 2 ;;
        --cal)               CAL_FILE="$2"; shift 2 ;;
        --no-cal)            NO_CAL=1; shift ;;
        --lanes)             LANES_SPEC="$2"; shift 2 ;;
        --gpu)               GPU_ID="$2"; shift 2 ;;
        --threads)           THREADS="$2"; shift 2 ;;
        --serial-threads)    SERIAL_THREADS="$2"; shift 2 ;;
        --out-dir)           OUT_DIR="$2"; shift 2 ;;
        --no-serial)         RUN_SERIAL=0; shift ;;
        --no-warmup)         RUN_WARMUP=0; shift ;;
        --allow-partial-cal) ALLOW_PARTIAL_CAL=1; shift ;;
        --force-plan)        FORCE_PLAN=1; shift ;;
        --extra-args)        EXTRA_ARGS="$2"; shift 2 ;;
        --mps-active-pct)    MPS_ACTIVE_PCT="$2"; shift 2 ;;
        --use-existing-mps)  USE_EXISTING_MPS=1; shift ;;
        --keep-outputs)      KEEP_OUTPUTS=1; shift ;;
        --dry-run)           DRY_RUN=1; shift ;;
        -h|--help)           usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -z "$BIN" ] || [ -z "$MODEL" ] || [ -z "$PLAN_FILE" ]; then
    echo "ERROR: --bin, --model, and --plan-file are required." >&2
    usage >&2
    exit 2
fi

if [ "$NO_CAL" -eq 0 ] && [ -z "$CAL_FILE" ]; then
    echo "ERROR: specify --cal <file.ampcal> or --no-cal." >&2
    exit 2
fi

if [ "$NO_CAL" -eq 1 ] && [ -n "$CAL_FILE" ]; then
    echo "ERROR: --cal and --no-cal are mutually exclusive." >&2
    exit 2
fi

if [ "$DRY_RUN" -eq 0 ]; then
    [ -x "$BIN" ] || { echo "ERROR: --bin is not executable: $BIN" >&2; exit 2; }
    [ -f "$MODEL" ] || { echo "ERROR: --model not found: $MODEL" >&2; exit 2; }
    [ -f "$PLAN_FILE" ] || { echo "ERROR: --plan-file not found: $PLAN_FILE" >&2; exit 2; }
    if [ "$NO_CAL" -eq 0 ] && [ ! -f "$CAL_FILE" ]; then
        echo "ERROR: --cal not found: $CAL_FILE" >&2
        exit 2
    fi
    if [ "$USE_EXISTING_MPS" -eq 0 ]; then
        command -v nvidia-cuda-mps-control >/dev/null 2>&1 || {
            echo "ERROR: nvidia-cuda-mps-control not found in PATH" >&2
            exit 2
        }
    fi
fi

# Parse lane list (accept commas and/or spaces) and reject duplicates.
read -r -a LANES <<< "${LANES_SPEC//,/ }"
if [ "${#LANES[@]}" -eq 0 ]; then
    echo "ERROR: --lanes must contain at least one positive integer" >&2
    exit 2
fi
MAX_LANES=1
declare -A SEEN_LANES=()
for n in "${LANES[@]}"; do
    if ! [[ "$n" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: invalid lane count '$n' (must be positive integer)" >&2
        exit 2
    fi
    if [ -n "${SEEN_LANES[$n]:-}" ]; then
        echo "ERROR: duplicate lane count '$n' in --lanes '$LANES_SPEC'" >&2
        exit 2
    fi
    SEEN_LANES[$n]=1
    if [ "$RUN_SERIAL" -eq 1 ] && [ "$n" -eq 1 ]; then
        echo "ERROR: lane count 1 is already run as the serial baseline (pass --no-serial to run it explicitly)" >&2
        exit 2
    fi
    if [ "$n" -gt "$MAX_LANES" ]; then
        MAX_LANES="$n"
    fi
done

if [ -z "$THREADS" ]; then
    NPROC="$(nproc 2>/dev/null || echo 1)"
    THREADS=$(( NPROC / MAX_LANES ))
    if [ "$THREADS" -lt 1 ]; then
        THREADS=1
    fi
fi
if ! [[ "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: invalid --threads '$THREADS' (must be positive integer)" >&2
    exit 2
fi
if [ -n "$SERIAL_THREADS" ] && ! [[ "$SERIAL_THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: invalid --serial-threads '$SERIAL_THREADS' (must be positive integer)" >&2
    exit 2
fi

WAVE_LIST=()
if [ "$RUN_SERIAL" -eq 1 ]; then
    WAVE_LIST+=(1)
fi
WAVE_LIST+=("${LANES[@]}")

if [ -z "$OUT_DIR" ]; then
    OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/amp-lane-screen.XXXXXX")"
else
    mkdir -p "$OUT_DIR"
    OUT_DIR="$(cd "$OUT_DIR" && pwd)"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
MPS_PIPE_DIR="$OUT_DIR/mps/pipe"
MPS_LOG_DIR="$OUT_DIR/mps/log"
# Private MPS daemon exposes its selected GPU as logical device 0 to clients.
if [ "$USE_EXISTING_MPS" -eq 0 ]; then
    if [ "${#MPS_PIPE_DIR}" -gt 85 ]; then
        echo "ERROR: MPS pipe path too long (${#MPS_PIPE_DIR} bytes > 85): $MPS_PIPE_DIR (use shorter --out-dir like /tmp/g1)" >&2
        exit 2
    fi
    CLIENT_GPU_ID="0"
    export CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR"
    export CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR"
else
    CLIENT_GPU_ID="$GPU_ID"
fi

MPS_STARTED=0
ACTIVE_PIDS=()

cleanup() {
    local pid
    local waited=0
    local all_pids=()
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        [ -n "$pid" ] && all_pids+=("$pid")
    done
    while read -r pid; do
        [ -n "$pid" ] && all_pids+=("$pid")
    done < <(jobs -pr 2>/dev/null || true)
    for pid in "${all_pids[@]:-}"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
            waited=1
        fi
    done
    if [ "$waited" -eq 1 ]; then
        sleep 0.5
        for pid in "${all_pids[@]:-}"; do
            if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
                kill -KILL "$pid" 2>/dev/null || true
            fi
        done
    fi
    if [ "$MPS_STARTED" -eq 1 ]; then
        if command -v timeout >/dev/null 2>&1; then
            printf 'quit\n' | timeout 10s env CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" nvidia-cuda-mps-control >/dev/null 2>&1 || true
        else
            printf 'quit\n' | CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" nvidia-cuda-mps-control >/dev/null 2>&1 || true
        fi
        MPS_STARTED=0
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

now_ns() {
    python3 -c 'import time; print(time.monotonic_ns())'
}

COMMON_ARGS=(
    -m "$MODEL"
    --plan-file "$PLAN_FILE"
    --draft-encode
    --no-resume
    --no-verify
    --no-floor-meter
)
if [ "$NO_CAL" -eq 1 ]; then
    COMMON_ARGS+=(--no-cal --allow-unweighted)
else
    COMMON_ARGS+=(--cal "$CAL_FILE")
fi
if [ "$ALLOW_PARTIAL_CAL" -eq 1 ]; then
    COMMON_ARGS+=(--allow-partial-cal)
fi
if [ "$FORCE_PLAN" -eq 1 ]; then
    COMMON_ARGS+=(--force-plan)
fi
if [ -n "$EXTRA_ARGS" ]; then
    read -r -a EXTRA_ARR <<< "$EXTRA_ARGS"
    COMMON_ARGS+=("${EXTRA_ARR[@]}")
fi

SUMMARY="$OUT_DIR/summary.tsv"
printf "lanes\tthreads\twall_s\tmean_lane_s\tmin_lane_s\tmax_lane_s\tthroughput_per_s\tspeedup_vs_serial\tverdict\n" > "$SUMMARY"

echo "=== Gate G1 Lane Screen ==="
echo "out_dir=$OUT_DIR daemon_gpu=$GPU_ID client_gpu=$CLIENT_GPU_ID serial_threads=${SERIAL_THREADS:-default} lane_threads=$THREADS waves=${WAVE_LIST[*]} warmup=$RUN_WARMUP dry_run=$DRY_RUN"

if [ "$DRY_RUN" -eq 0 ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.total,power.limit --format=csv,noheader \
            | sed 's/^/gpu_info: /'
    fi
    if [ "$USE_EXISTING_MPS" -eq 0 ]; then
        mkdir -p "$MPS_PIPE_DIR" "$MPS_LOG_DIR"
        MPS_STARTED=1
        CUDA_VISIBLE_DEVICES="$GPU_ID" nvidia-cuda-mps-control -d
        echo "mps: started private daemon for physical GPU $GPU_ID (clients see device $CLIENT_GPU_ID) at $MPS_PIPE_DIR"
    else
        echo "mps: using existing daemon (CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-default}, clients see device $CLIENT_GPU_ID)"
    fi
fi

# Discarded warm-up run prevents cold page-cache from inflating speedup vs serial.
if [ "$RUN_SERIAL" -eq 1 ] && [ "$RUN_WARMUP" -eq 1 ]; then
    warm_dir="$OUT_DIR/warmup"
    mkdir -p "$warm_dir/work"
    warm_args=("${COMMON_ARGS[@]}")
    if [ -n "$SERIAL_THREADS" ]; then
        warm_args+=(-t "$SERIAL_THREADS")
    fi
    warm_cmd=("$BIN" "${warm_args[@]}" --work-dir "$warm_dir/work" -o "$warm_dir/out.gguf")
    if [ "$DRY_RUN" -eq 1 ]; then
        printf "[dry-run warmup] CUDA_VISIBLE_DEVICES=%s %s\n" "$CLIENT_GPU_ID" "${warm_cmd[*]}"
    else
        echo "warmup: running discarded 1-lane pass..."
        ACTIVE_PIDS=()
        (
            export CUDA_VISIBLE_DEVICES="$CLIENT_GPU_ID"
            if [ -n "$MPS_ACTIVE_PCT" ]; then
                export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$MPS_ACTIVE_PCT"
            fi
            exec "${warm_cmd[@]}" > "$warm_dir/run.log" 2>&1
        ) &
        ACTIVE_PIDS+=("$!")
        if ! wait "${ACTIVE_PIDS[0]}"; then
            echo "ERROR: warmup lane failed; tail of $warm_dir/run.log:" >&2
            tail -n 20 "$warm_dir/run.log" >&2 || true
            exit 1
        fi
        ACTIVE_PIDS=()
        if [ "$KEEP_OUTPUTS" -eq 0 ]; then
            rm -f "$warm_dir/out.gguf"
        fi
    fi
fi

SERIAL_WALL_S=""

for n_lanes in "${WAVE_LIST[@]}"; do
    wave_dir="$OUT_DIR/lanes_${n_lanes}"
    mkdir -p "$wave_dir"
    ACTIVE_PIDS=()
    lane_logs=()

    wave_args=("${COMMON_ARGS[@]}")
    if [ "$n_lanes" -eq 1 ]; then
        if [ -n "$SERIAL_THREADS" ]; then
            wave_threads="$SERIAL_THREADS"
            wave_args+=(-t "$SERIAL_THREADS")
        else
            wave_threads="default"
        fi
    else
        wave_threads="$THREADS"
        wave_args+=(-t "$THREADS")
    fi

    t0_ns="$(now_ns)"
    for ((i = 0; i < n_lanes; i++)); do
        ldir="$wave_dir/lane_${i}"
        wdir="$ldir/work"
        out_gguf="$ldir/out.gguf"
        log_file="$ldir/run.log"
        mkdir -p "$wdir"
        lane_logs+=("$log_file")

        cmd=("$BIN" "${wave_args[@]}" --work-dir "$wdir" -o "$out_gguf")
        if [ "$DRY_RUN" -eq 1 ]; then
            printf "[dry-run wave=%d lane=%d] CUDA_VISIBLE_DEVICES=%s %s\n" \
                "$n_lanes" "$i" "$CLIENT_GPU_ID" "${cmd[*]}"
        else
            (
                export CUDA_VISIBLE_DEVICES="$CLIENT_GPU_ID"
                if [ -n "$MPS_ACTIVE_PCT" ]; then
                    export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$MPS_ACTIVE_PCT"
                fi
                exec "${cmd[@]}" > "$log_file" 2>&1
            ) &
            ACTIVE_PIDS+=("$!")
        fi
    done

    if [ "$DRY_RUN" -eq 1 ]; then
        printf "%d\t%s\tdry_run\tn/a\tn/a\tn/a\tn/a\tn/a\tDRY_RUN\n" "$n_lanes" "$wave_threads" >> "$SUMMARY"
        continue
    fi

    wave_fail=0
    for ((i = 0; i < n_lanes; i++)); do
        pid="${ACTIVE_PIDS[$i]}"
        if ! wait "$pid"; then
            echo "ERROR: wave=$n_lanes lane=$i (pid=$pid) failed; tail of ${lane_logs[$i]}:" >&2
            tail -n 20 "${lane_logs[$i]}" >&2 || true
            wave_fail=1
        fi
    done
    ACTIVE_PIDS=()

    t1_ns="$(now_ns)"
    if [ "$wave_fail" -ne 0 ]; then
        echo "ERROR: wave=$n_lanes aborted due to lane failure" >&2
        exit 1
    fi

    wall_s="$(python3 -c 'import sys; print(f"{(int(sys.argv[2])-int(sys.argv[1]))/1e9:.3f}")' "$t0_ns" "$t1_ns")"
    if [ "$RUN_SERIAL" -eq 1 ] && [ "$n_lanes" -eq 1 ]; then
        SERIAL_WALL_S="$wall_s"
    fi

    if ! stats="$(python3 - "$wall_s" "$n_lanes" "${SERIAL_WALL_S:-}" "${lane_logs[@]}" <<'PY'
import re, sys
wall_s = float(sys.argv[1])
n_lanes = int(sys.argv[2])
serial_s = float(sys.argv[3]) if sys.argv[3] else None
logs = sys.argv[4:]
vals = []
for p in logs:
    done = None
    encoded = None
    resumed = None
    with open(p, errors="replace") as fh:
        for line in fh:
            m = re.search(r"DONE in\s+(\d+(?:\.\d+)?)\s*s\s*\|\s*encoded=(\d+)\s+resumed=(\d+)", line)
            if m:
                done = float(m.group(1))
                encoded = int(m.group(2))
                resumed = int(m.group(3))
    if done is None or encoded is None or resumed is None:
        print(f"ERROR: missing '[llama-amp-quantize] DONE in ... | encoded=... resumed=...' in {p}", file=sys.stderr)
        sys.exit(1)
    if encoded < 1 or resumed != 0:
        print(f"ERROR: invalid encode counts in {p}: encoded={encoded} resumed={resumed} (require encoded>=1, resumed==0)", file=sys.stderr)
        sys.exit(1)
    vals.append(done)
mean_s = sum(vals) / len(vals)
min_s = min(vals)
max_s = max(vals)
tput = n_lanes / wall_s if wall_s > 0 else 0.0
if serial_s is not None and wall_s > 0:
    speedup = (serial_s * n_lanes) / wall_s
    sp_str = f"{speedup:.2f}x"
else:
    speedup = None
    sp_str = "n/a"
if n_lanes == 8:
    if speedup is None:
        verdict = "NO_BASELINE"
    elif speedup >= 5.3:
        verdict = "PASS_G1"
    else:
        verdict = "INVESTIGATE"
elif n_lanes == 4 and wall_s > 120.0:
    verdict = "INVESTIGATE"
else:
    verdict = "OK"
print(f"{mean_s:.3f}\t{min_s:.3f}\t{max_s:.3f}\t{tput:.4f}\t{sp_str}\t{verdict}")
PY
)"; then
        echo "ERROR: wave=$n_lanes failed DONE/encode verification" >&2
        exit 1
    fi
    printf "%d\t%s\t%s\t%s\n" "$n_lanes" "$wave_threads" "$wall_s" "$stats" >> "$SUMMARY"
    printf "wave lanes=%d threads=%s wall=%ss %s\n" "$n_lanes" "$wave_threads" "$wall_s" "$stats"

    if [ "$KEEP_OUTPUTS" -eq 0 ]; then
        for ((i = 0; i < n_lanes; i++)); do
            rm -f "$wave_dir/lane_${i}/out.gguf"
        done
    fi
done

echo "=== Summary ($SUMMARY) ==="
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
