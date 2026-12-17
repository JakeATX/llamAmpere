#pragma once
// GGML_OP_GDP_NET CPU reference (M5-GDP): R delta-rule updates per token on one D x Dv state per head.
// Plain sequential maths in the same operation order as the unfused op sequence; the CUDA kernel is checked against it.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

bool   ggml_cpu_gdp_net_supports (const struct ggml_tensor * dst);
size_t ggml_cpu_gdp_net_work_size(const struct ggml_tensor * dst, int n_threads);
void   ggml_cpu_gdp_net_compute  (const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
