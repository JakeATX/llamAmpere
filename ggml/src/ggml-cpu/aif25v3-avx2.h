#pragma once

#include "ggml-cpu-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t ggml_cpu_aif25v3_work_size(const struct ggml_tensor * dst, int nth);
void   ggml_cpu_aif25v3_mul_mat   (const struct ggml_compute_params * params, struct ggml_tensor * dst);
void   ggml_cpu_aif25v3_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
