#pragma once
// Standalone FP32 -> row-scaled FP16 activation prep for Ampere NVFP4 HMMA.16816.F16.F16.
// Scales each row to max |X_f16| = 32.0 and folds * 128.0f / 32.0f = * 4.0f into x_sc[row]
// to undo the base 2^-7 weight exponent shift with zero extra epilogue operations.

#include "common.cuh"
#include <cstdint>

void ggml_cuda_nvfp4_x_to_f16(
        const float * x, int64_t n_rows, int K,
        uint16_t * x_f16, float * x_sc, cudaStream_t stream);
