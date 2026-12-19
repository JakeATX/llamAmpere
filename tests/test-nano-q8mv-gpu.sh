#!/usr/bin/env bash
# Run one qualification stage from a clean environment. BIN selects the build under test.
set -euo pipefail
bin=${BIN:-./build/bin}
ops=("$bin/test-backend-ops" test -b CUDA0)
nano=("${ops[@]}" -o NANO_Q8MV)
export LLAMA_NANO_FUSE_TAIL=0 LLAMA_NANO_EXACT_PF=0 LLAMA_NANO_Q8MV_SPLITK=0
export GGML_CUDA_GRAPH_WARMUP=2
export GGML_CUDA_Q8P=0 GGML_CUDA_GRAPH_OPT=0 GGML_CUDA_BF16_DET=0
export GGML_CUDA_Q8A16=1 GGML_CUDA_Q8A16_MAXT=8 GGML_CUDA_Q8TC=0
export GGML_CUDA_Q8TC_MINT=4 GGML_CUDA_Q8TC_DB=0 GGML_CUDA_Q8TC_IA=0
export GGML_CUDA_Q8TC_MU=0 GGML_CUDA_Q8TC_W32=0 GGML_CUDA_Q8TC_PIPE=0
export GGML_CUDA_MU_GROUPS=0 GGML_CUDA_MU_GROUPS_DRAFT=0 GGML_CUDA_WSTABLE=0
unset GGML_CUDA_GRAPH_UID_FAST GGML_CUDA_GRAPH_FAST_RECAPTURE GGML_CUDA_NK_DENSE_TC_HEAD_PATH \
      GGML_CUDA_Q8TC_M1 GGML_CUDA_Q8TC_DB_HEAD GGML_CUDA_Q8TC_DB_IA LLAMA_PPL_SCORE_TAIL LLAMA_KLD_DUMP
unset GGML_CUDA_DISABLE_GRAPHS GGML_CUDA_DISABLE_FUSION GGML_CUDA_INKGLUE \
      GGML_CUDA_INKGLUE_MMG GGML_CUDA_INKGLUE_NORMQ GGML_CUDA_INKGLUE_DEPS \
      GGML_CUDA_RMS_NORM_VEC GGML_CUDA_NK_DENSE_TC GGML_CUDA_NK_DENSE_TC_MIN_ROWS \
      GGML_CUDA_NK_DENSE_TC_MAX_ROWS GGML_CUDA_NK_DENSE_TC_MINT GGML_MMVQ_NMAX \
      GGML_CUDA_Q8TC_SK GGML_CUDA_MMQ_FEW GGML_CUDA_MMQ_EXACT GGML_CUDA_WHOLE_GRAPH

check_count() {
    local count=$1
    shift
    "$@" 2>&1 | awk -v count="$count" '
        { print }
        /not supported \[|NO_DEVICE_CODE/ { bad = 1 }
        $1 == count "/" count && $2 == "tests" && $3 == "passed" { ok = 1 }
        END { if (!ok || bad) exit 1 }
    '
}

case "${1:-}" in
    routes)
        for a in 0 1; do
            check_count 5 env LLAMA_NANO_Q8MV=$a "${nano[@]}" -p 'case=(neg_q8p_view272|neg_q8p_incompat_exec|three_way_discriminator|graph_replay_provenance|persistent_cold_vs_warm_and_raw_align),'
        done
        export LLAMA_NANO_Q8MV=1
        check_count 1 env GGML_CUDA_DISABLE_FUSION=1 "${nano[@]}" -p 'case=neg_q8p_view272,'
        check_count 1 env GGML_CUDA_NK_DENSE_TC_MIN_ROWS=1 GGML_CUDA_NK_DENSE_TC_MINT=1 "${nano[@]}" -p 'case=neg_q8p_view272,'
        widths='case=neg_(head|batch)_t[2-8],'
        check_count 14 "${nano[@]}" -p "$widths"
        check_count 14 env GGML_CUDA_Q8TC=2 "${nano[@]}" -p "$widths"
        check_count 14 env GGML_CUDA_Q8A16=0 GGML_CUDA_NK_DENSE_TC=0 "${nano[@]}" -p "$widths"
        check_count 1 env GGML_MMVQ_NMAX=q8_0=3 "${nano[@]}" -p 'case=neg_batch_t4,'
        check_count 1 env GGML_CUDA_Q8TC=2 GGML_CUDA_Q8TC_DB=1 "${nano[@]}" -p 'case=neg_batch_t4,'
        check_count 1 env GGML_CUDA_Q8A16=0 GGML_CUDA_Q8TC=2 GGML_CUDA_Q8TC_MU=1 "${nano[@]}" -p 'case=neg_batch_t16,'
        for toggle in 0 1; do
            check_count 1 env GGML_CUDA_Q8TC=1 GGML_CUDA_Q8TC_SK=1 GGML_CUDA_Q8TC_IA=$toggle "${nano[@]}" -p 'case=neg_batch_t4,'
            check_count 1 env GGML_CUDA_Q8A16=0 GGML_CUDA_Q8TC=2 GGML_CUDA_Q8TC_W32=$toggle "${nano[@]}" -p 'case=neg_batch_t16,'
            for key in GGML_CUDA_MU_GROUPS GGML_CUDA_MU_GROUPS_DRAFT; do
                check_count 2 env "$key=$((2*toggle))" "${nano[@]}" -p 'case=neg_(batch|draft)_t16,'
            done
        done
        ;;
    matrix)
        for a in 0 1; do
            export LLAMA_NANO_Q8MV=$a
            check_count 63 "${nano[@]}"
            check_count 63 env GGML_CUDA_DISABLE_GRAPHS=1 "${nano[@]}"
            check_count 109 "${ops[@]}" -o Q8P_PLANAR
            "${ops[@]}" -o MUL_MAT -p 'type_a=q8_0'
        done
        for setting in LLAMA_NANO_Q8MV_SPLITK=1 GGML_CUDA_INKGLUE_NORMQ=0 GGML_CUDA_INKGLUE=0 \
            GGML_CUDA_INKGLUE_MMG=0 GGML_CUDA_INKGLUE_DEPS=0 GGML_CUDA_DISABLE_FUSION=1 \
            GGML_CUDA_GRAPH_OPT=1 GGML_CUDA_GRAPH_UID_FAST=0 GGML_CUDA_GRAPH_FAST_RECAPTURE=0 GGML_CUDA_Q8P=1; do
            check_count 63 env LLAMA_NANO_Q8MV=1 "$setting" "${nano[@]}"
        done
        check_count 109 env GGML_CUDA_Q8P=1 "${ops[@]}" -o Q8P_PLANAR
        ;;
    sanitize)
        pattern='m=769,n=1,k=3328,|m=17,n=1,k=256,|kind=graph_replay_chained|kind=concurrent_two_ctx_alt_inputs|kind=normq_alias_gallocr|kind=borrowed_scratch|kind=graph_opt_concurrent_vs_linear|case=graph_replay_provenance|case=three_way_discriminator|case=persistent_cold_vs_warm_and_raw_align|m=66565,n=1,k=3072,|m=3072,n=1,k=12288,'
        for split in 0 1; do
            for tool in memcheck synccheck racecheck initcheck; do
                check_count 12 env LLAMA_NANO_Q8MV=1 LLAMA_NANO_Q8MV_SPLITK=$split compute-sanitizer --tool "$tool" --error-exitcode 99 "${nano[@]}" -p "$pattern"
            done
        done
        ;;
    split)
        for whole in 0 1; do
            LLAMA_NANO_Q8MV=1 GGML_CUDA_WHOLE_GRAPH=$whole GGML_CUDA_WHOLE_GRAPH_LOG=1 GGML_CUDA_AR_MAPPED=1 "$bin/test-nano-q8mv-cpu" --split-gpu
        done
        ;;
    quality)
        work=$(mktemp -d ./nano-quality.XXXXXXXX)
        trap 'rm -f "$work"/*.kld "$work"/*.log "$work"/*.f32 && rmdir "$work"' EXIT
        for corpus in s32.txt prose.txt; do
            ref="$work/$corpus.kld"
            p=("$bin/llama-perplexity" -m "${Q8:?set Q8 to the model path}" --cpu-moe -ngl 99 -fa on -b 1 -ub 1 -c 2048 --chunks 8 -f "$corpus")
            LLAMA_NANO_Q8MV=0 "${p[@]}" --kl-divergence-base "$ref" 2>&1 | tee "$ref.log"
            test -s "$ref"
            for mode in off on split; do
                active=1 split=0
                if [[ $mode == off ]]; then active=0; fi
                if [[ $mode == split ]]; then split=1; fi
                LLAMA_NANO_Q8MV=$active LLAMA_NANO_Q8MV_SPLITK=$split LLAMA_KLD_DUMP="$ref.$mode.f32" \
                    "${p[@]}" --kl-divergence --kl-divergence-base "$ref" 2>&1 | tee "$ref.$mode.log"
                python3 - "$ref" "$mode" <<'PYTHON'
import math, pathlib, re, struct, sys

ref, mode = sys.argv[1:]
def mean(label):
    data = pathlib.Path(f"{ref}.{label}.f32").read_bytes()
    values = struct.unpack("=8184f", data)  # 8 chunks of 2048 - 1 - 1024 scored tokens
    if not all(map(math.isfinite, values)):
        sys.exit(f"{label} has non-finite KLD")
    return math.fsum(values) / len(values)

log = pathlib.Path(f"{ref}.{mode}.log").read_text(errors="replace")
if "ENGAGED LLAMA_NANO_Q8MV" in pathlib.Path(ref + ".log").read_text(errors="replace"):
    sys.exit("Nano engaged while writing the disabled reference")
roles = set(re.findall(r"ENGAGED LLAMA_NANO_Q8MV:.*?role=(trunk|head)", log))
if roles != (set() if mode == "off" else {"trunk", "head"}):
    sys.exit(f"{mode} has unexpected Nano roles {roles}")
if ("ENGAGED LLAMA_NANO_Q8MV_SPLITK" in log) != (mode == "split"):
    sys.exit(f"{mode} has unexpected split-K engagement")
for metric in (r"Mean +PPL\(Q\)", r"Mean +KLD", r"RMS [^:\n]+", r"Same top p"):
    match = re.search(metric + r" *: +([^\s]+)", log)
    if not match or not math.isfinite(float(match[1])):
        sys.exit(f"{mode} has missing or invalid {metric}")
floor, actual = mean("off"), mean(mode)
print(f"{ref} {mode} mean KLD {actual:.9g}, delta {actual - floor:.9g}")
if abs(floor) >= 1e-4 or abs(actual - floor) >= 1e-4:
    sys.exit("KLD threshold exceeded")
PYTHON
            done
            rm -f "$ref"
        done
        ;;
    *)
        echo "usage: bash $0 {routes|matrix|sanitize|split|quality}" >&2
        exit 2
        ;;
esac
