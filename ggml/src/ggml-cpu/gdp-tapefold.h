#pragma once

// CPU reference implementation for GGML_OP_GDP_NET (mode == GGML_GDP_MODE_TAPEFOLD).
#include "ggml-cpu.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

bool   ggml_cpu_gdp_tapefold_supports (const struct ggml_tensor * dst);
size_t ggml_cpu_gdp_tapefold_work_size(const struct ggml_tensor * dst, int n_threads);
void   ggml_cpu_gdp_tapefold_compute  (const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
