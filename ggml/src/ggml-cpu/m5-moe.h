#pragma once
// GGML_OP_M5_MOE CPU reference (M5-MOE): Mistral 5 Nano routed experts, up -> clamped squared ReLU -> down, plus the ACT
// and REDUCE helper modes. Plain F32 maths on dequantised weights (no activation quantisation): this is the exact
// reference the CUDA kernels are compared against; it is not a fast CPU path (the CPU cache-miss share keeps the plain ops).

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

bool   ggml_cpu_m5_moe_supports (const struct ggml_tensor * dst);
size_t ggml_cpu_m5_moe_work_size(const struct ggml_tensor * dst, int n_threads);
void   ggml_cpu_m5_moe_compute  (const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
