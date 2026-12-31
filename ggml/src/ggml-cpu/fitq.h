// CPU MUL_MAT, MUL_MAT_ID and GET_ROWS for FITQ tensors (reference product, correct before fast).
#pragma once

#include "ggml-cpu-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t ggml_cpu_fitq_work_size(const struct ggml_tensor * node, int n_tasks);
void ggml_cpu_fitq_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_cpu_fitq_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_cpu_fitq_get_rows(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
