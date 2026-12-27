#pragma once
// GGML_OP_MUL_MAT_HILO / GGML_OP_MUL_MAT_HILO_ID CPU reference: one logical weight stored as two row tiers (.hi, .lo)
// in their own types plus a packed -> logical row map. Each tier is read with its own row source (16-row slabs decoded
// to f32 for the AI+ slab formats, the CPU vec_dot of the type for row formats) and every result row is stored straight
// at its logical row. Works for any pair of supported types.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

bool   ggml_cpu_hilo_supports (const struct ggml_tensor * dst);
size_t ggml_cpu_hilo_work_size(const struct ggml_tensor * dst, int n_threads);
void   ggml_cpu_hilo_compute  (const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
