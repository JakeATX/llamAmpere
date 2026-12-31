#pragma once

#include "ggml-cpu.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

// AVX2 MUL_MAT / MUL_MAT_ID for the coarse+fine vernier trellis weights (ggml-ait5v.h) in host memory (default on,
// GGML_CPU_AITV_AVX2=0 = reference path). Valid-math change (rotated basis, float summation order), not bit-exact.

// true when the path is on, compiled in and the op's weight type and shape are covered; work_size is then the op's wsize
bool   ggml_cpu_aitv_avx2_use(const struct ggml_tensor * dst);
size_t ggml_cpu_aitv_avx2_work_size(const struct ggml_tensor * dst, int nth);
// false (nothing written) when the op is not covered or params->wsize is short: the caller runs the reference path
bool   ggml_cpu_aitv_avx2_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool   ggml_cpu_aitv_avx2_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
