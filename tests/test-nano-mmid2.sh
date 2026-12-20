#!/usr/bin/env bash
# Run one gate per invocation with a fresh log directory. The mixed build uses 75-virtual and 89-real on sm_86.
set -euo pipefail
bin=${1:?expected path to bin directory}
gate=${2:?expected identity, mixed, sanitize, onegraph or perf}
out=${3:?expected new output directory}
mkdir "$out"
export LC_ALL=C GGML_TEST_SEED=17 LLAMA_NANO_MMID2=1 LLAMA_NANO_MMID_DOWN=0 GGML_TEST_NANO_MMID2_EXPECT=1
unset GGML_CUDA_DISABLE_GRAPHS GGML_TEST_REQUIRE_GRAPH_REPLAY GGML_TEST_DUMP_HASH
unset GGML_CUDA_PATH_LOG GGML_CUDA_GRAPH_LOG LLAMA_NANO_MMID2_MXFP4 LLAMA_NANO_MMID2_AIF25 LLAMA_NANO_MMID2_LARGE LLAMA_NANO_MMID2_AIF25_MAX_N LLAMA_NANO_MMID_DOWN_MAX_TOK LLAMA_NANO_MMID_DOWN_BCAST_X
suite=("$bin/test-backend-ops" test -b CUDA0 -o NANO_MMID2)

case "$gate" in
identity)
    "$bin/test-nano-mmid2-cpu"
    export LLAMA_NANO_MMID2_LARGE=1 LLAMA_NANO_MMID2_AIF25_MAX_N=8
    export GGML_TEST_DUMP_HASH=1 GGML_CUDA_GRAPH_LOG=1 GGML_CUDA_GRAPH_WARMUP=2 GGML_TEST_REQUIRE_GRAPH_REPLAY=1
    for seed in 1 17 1234; do
        for cfg in 011 111 110 101 100; do
            file="$out/$seed-$cfg"
            GGML_TEST_SEED="$seed" LLAMA_NANO_MMID2="${cfg:0:1}" LLAMA_NANO_MMID2_MXFP4="${cfg:1:1}" LLAMA_NANO_MMID2_AIF25="${cfg:2:1}" \
                "${suite[@]}" -j 1 > "$file.log" 2> "$file.err"
            grep -o 'TBOHASH.*' "$file.log" | sort -u > "$file.hash"
            test "$(wc -l < "$file.hash")" -eq 118
            test "$(grep -c 'NM2CHECK .* replay=1 ' "$file.log")" -eq 118
            case "$cfg" in
                111) fires=36 ;;
                110) fires=16 ;;
                101) fires=20 ;;
                *)   fires=0 ;;
            esac
            test "$(awk '/NM2CHECK env=1 forced=1 / { n++ } END { print n+0 }' "$file.log")" -eq "$fires"
            cmp "$out/$seed-011.hash" "$file.hash"
        done
        for idx in {0..7}; do
            grep -q "NM2CHECK env=1 forced=1 idx=$idx replay=1 " "$out/$seed-111.log"
        done
    done
    env -u LLAMA_NANO_MMID2 "${suite[@]}" -j 1 > "$out/default.log" 2> "$out/default.err"
    grep -o 'TBOHASH.*' "$out/default.log" | sort -u > "$out/default.hash"
    cmp "$out/17-011.hash" "$out/default.hash"
    test "$(grep -c 'NM2CHECK env=0 ' "$out/default.log")" -eq 118
    "${suite[@]}" -j 2 > "$out/parallel.log" 2> "$out/parallel.err"
    test "$(grep -c 'NM2CHECK .* replay=1 ' "$out/parallel.log")" -eq 118
    export GGML_CUDA_DISABLE_GRAPHS=1
    if "${suite[@]}" -j 1 -p 'type_a=mxfp4,.*n_mats=512,.*n=1,' > "$out/control.log" 2>&1; then
        exit 1
    fi
    grep -q 'unexpected replay or launch count (replays=0)' "$out/control.log"
    unset GGML_TEST_REQUIRE_GRAPH_REPLAY
    "${suite[@]}" -j 1 > "$out/eager.log" 2> "$out/eager.err"
    test "$(grep -c 'NM2CHECK .* replay=0 ' "$out/eager.log")" -eq 118
    ;;
mixed)
    GGML_TEST_NANO_MMID2_EXPECT=0 GGML_TEST_DUMP_HASH=1 "${suite[@]}" -j 1 -p type_a=mxfp4 > "$out/mixed.log" 2> "$out/mixed.err"
    test "$(grep -o 'TBOHASH.*' "$out/mixed.log" | sort -u | wc -l)" -eq 54
    test "$(grep -c 'NM2CHECK env=0 forced=0 unsupported=1 ' "$out/mixed.log")" -eq 54
    ;;
sanitize)
    export LLAMA_NANO_MMID2_LARGE=1 LLAMA_NANO_MMID2_AIF25_MAX_N=8
    export GGML_TEST_DUMP_HASH=1 GGML_CUDA_GRAPH_WARMUP=2
    for tool in memcheck racecheck synccheck initcheck; do
        GGML_CUDA_DISABLE_GRAPHS=1 compute-sanitizer --tool "$tool" --error-exitcode 99 "${suite[@]}" -j 1 > "$out/$tool.log" 2>&1
        test "$(grep -c 'NM2CHECK .* replay=0 ' "$out/$tool.log")" -eq 118
    done
    GGML_TEST_REQUIRE_GRAPH_REPLAY=1 compute-sanitizer --tool memcheck --error-exitcode 99 "${suite[@]}" -j 1 > "$out/graphs.log" 2>&1
    test "$(grep -c 'NM2CHECK .* replay=1 ' "$out/graphs.log")" -eq 118
    ;;
onegraph)
    # BASE_BIN must contain the same test driver linked to the unmodified baseline libraries.
    export LLAMA_MOE_ONEGRAPH=1 LLAMA_M5_MOE_FUSED=0 LLAMA_M5_GDP_FUSED=0 LLAMA_M5_SMQA=0 NEMOCHONK_FP8_ROUND=1
    export GGML_CUDA_PATH_LOG=3 GGML_CUDA_PATH_LOG_MMID_ONLY=1
    export GGML_CUDA_GRAPH_LOG=1 GGML_CUDA_GRAPH_WARMUP=2 GGML_TEST_REQUIRE_GRAPH_REPLAY=1
    for run in base off on; do
        dir=$bin
        flag=0
        case "$run" in
            base) dir=${BASE_BIN:?} ;;
            on) flag=1 ;;
        esac
        LLAMA_NANO_MMID2="$flag" "$dir/test-kaifuse-logits" "${MODEL:?}" "$out/$run.rows" --onegraph "${TOKENS:?}" > "$out/$run.log" 2>&1
        grep -Fq '[ONEGRAPH] on:' "$out/$run.log"
        test -s "$out/$run.rows"
        cmp "$out/base.rows" "$out/$run.rows"
    done
    if grep -q 'PATHFAM fam=nano-mmid2 ' "$out/base.log" "$out/off.log"; then exit 1; fi
    for type in mxfp4 aif25_v3; do
        for dims in 768,4096 4096,768; do
            for n in {1..8}; do
                family=nano-mmid2
                if [[ $dims == 4096,768 ]]; then
                    family=aif25-v3
                    if [[ $type == mxfp4 ]]; then family=mmvq-id; fi
                    if [[ $type == mxfp4 && $n == 8 ]]; then family=mmq-id; fi
                elif [[ $type == mxfp4 && $n == 8 ]]; then
                    family=mmq-id
                elif [[ $type == aif25_v3 && $n -ge 6 ]]; then
                    family=aif25-v3
                fi
                grep -Eq "PATHFAM fam=$family op=mul_mat_id type=$type .* nx=$n tensor=moe_cache[.].* ne=$dims," "$out/on.log"
            done
        done
    done
    if grep -q 'PATHFAM fam=nano-mmid2 .*type=mxfp4 .* nx=8 ' "$out/on.log"; then exit 1; fi
    if grep -q 'PATHFAM fam=nano-mmid2 .*type=aif25_v3 .* nx=[678] ' "$out/on.log"; then exit 1; fi
    if grep -q 'PATHFAM fam=nano-mmid2 .* ne=4096,768,' "$out/on.log"; then exit 1; fi
    ;;
perf)
    # Repeated nodes share one input pointer. Charge stock for preparing each independent activation.
    export GGML_TEST_AIV2_PERF=nano_mmid GGML_CUDA_AI_PREP_CACHE=0
    unset TBO_PERF_COLD_MIB
    for block in {1..5}; do
        step=0
        for flag in 0 1 1 0; do
            file="$out/$block-$((++step))-$flag"
            LLAMA_NANO_MMID2="$flag" "$bin/test-backend-ops" perf -b CUDA0 -o MUL_MAT_ID > "$file.log" 2> "$file.err"
            grep -o 'NM2ROUTES.*' "$file.err" | sort > "$file.routes"
            test "$(wc -l < "$file.routes")" -eq 32
            test "$(grep -Ec 'MUL_MAT_ID\(.* [1-9][0-9]* runs - +[0-9]+[.][0-9]+ us/run' "$file.log")" -eq 32
            test "$(grep -c '^NM2PERF ' "$file.err")" -eq 32
            test "$(awk '/^NM2PERF engaged=1 / { n++ } END { print n+0 }' "$file.err")" -eq "$((12 * flag))"
            cmp "$out/1-1-0.routes" "$file.routes"
        done
    done
    ;;
*) exit 2 ;;
esac
