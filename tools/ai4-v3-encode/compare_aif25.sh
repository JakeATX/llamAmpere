#!/usr/bin/env bash
# Compare two CUDA encoders with the same host driver, Hessians and FP flags as amp-quant-core.
# Run from the repository root. Pass GGUF, calibration, tensor name and optionally two expert indices.
set -euo pipefail
if [[ ${1:-} == --build-only && $# != 1 || ${1:-} != --build-only && ( $# -lt 3 || $# -gt 5 ) ]]; then
    echo "usage: $0 GGUF CAL TENSOR [0,1] [auto_blk8|mm|sub16] | --build-only" >&2
    exit 2
fi

slices=${4-0,1}
# Limit significant digits before Bash arithmetic and compare decimal values even with leading zeros.
if [[ ! $slices =~ ^0*([0-9]{1,10}),0*([0-9]{1,10})$ ]] ||
   (( 10#${BASH_REMATCH[1]} > 2147483647 || 10#${BASH_REMATCH[2]} > 2147483647 || 10#${BASH_REMATCH[1]} == 10#${BASH_REMATCH[2]} )); then
    echo "expected two distinct nonnegative decimal expert IDs (e.g. 0,1)" >&2
    exit 2
fi

src=tools/ai4-v3-encode
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git show "19096e77e1ae862e99a9ab6318c51e97c9f15a33:$src/ai4_v3_encode.cu" > "$tmp/reference.cu"
cmake -S . -B "$tmp/build" -DGGML_CUDA=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build "$tmp/build" --target ggml-base -j8
lib="$tmp/build/bin"
build_encoder() {
    nvcc -O3 -arch=sm_86 -std=c++17 -DGGML_USE_CUDA -I"$src" -Iggml/include -Iggml/src \
        "$src/ai4_v3_slice_bench.cpp" "$src/ai4_v3_encode_cpu.cpp" tools/amp-quant/amp_cal_format.cpp "$1" \
        -L"$lib" -Xlinker -rpath -Xlinker "$lib" -lggml-base -lcublas -o "$tmp/$2"
}
build_encoder "$tmp/reference.cu" old
build_encoder "$src/ai4_v3_encode.cu" new
if [[ $1 == --build-only ]]; then exit 0; fi

args=(--gguf "$1" --cal "$2" --tensor "$3" --slices "$slices" --fmt aif25_v3 --mode "${5:-auto_blk8}" --warmup 0 --verify 0)
for version in old new; do
    echo "$version"
    "$tmp/$version" "${args[@]}" --out "$tmp/$version.bin"
    test -s "$tmp/$version.bin"
done
cmp "$tmp/old.bin" "$tmp/new.bin"
echo "AIF25 encoded bytes match"
