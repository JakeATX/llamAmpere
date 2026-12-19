#pragma once
// GGML_OP_GUMBEL_SAMPLE CPU reference: argmax_i (logit_i + Gumbel(key_row, i)), one row per task.
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

bool ggml_cpu_gumbel_sample_supports(const struct ggml_tensor * dst);
void ggml_cpu_gumbel_sample_compute (const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
