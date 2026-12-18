#pragma once
// GGML_OP_M5_RES CPU reference ([M5-RES]): the write of one Mistral 5 Nano sublayer into the three residual streams and the
// read + RMS norm of the next sublayer(s), in the operation order of the unfused graph (sequential float adds, the sum of
// squares in double like ggml_compute_forward_rms_norm). The CUDA kernel is checked against it.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

bool ggml_cpu_m5_res_supports(const struct ggml_tensor * dst);
void ggml_cpu_m5_res_compute (const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
