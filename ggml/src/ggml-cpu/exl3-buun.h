#pragma once
// Native safetensors EXL3 (n-tile-major) CPU executor.
// Ported from spiritbuun/buun-llama-cpp (MIT License).

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;
bool   ggml_cpu_exl3_nt_supports (const struct ggml_tensor * dst);
size_t ggml_cpu_exl3_nt_work_size(const struct ggml_tensor * dst, int threads);
void   ggml_cpu_exl3_nt_compute  (const struct ggml_compute_params * params, struct ggml_tensor * dst);

// int8-activation kernel for cb 2 matrices of up to 4 bits (AVX-512 VNNI + VBMI),
// the accuracy class of the GPU int8 GEMV.
GGML_BACKEND_API bool ggml_cpu_exl3_int8_supports(enum ggml_type type, int64_t k);
GGML_BACKEND_API int  ggml_cpu_exl3_int8_prepare(const float * x, const ggml_fp16_t * suh, int64_t k,
        float * work, int32_t * splat, float * q, int32_t * sum);
GGML_BACKEND_API void ggml_cpu_exl3_int8_dot(enum ggml_type type, const void * w, int64_t k, int rows,
        const int32_t * splat, int64_t block, int64_t kt0, int64_t kt1, int32_t * raw);
GGML_BACKEND_API void ggml_cpu_exl3_int8_dot_rows(enum ggml_type type, const void * w, int64_t k, int nx,
        const int32_t * const * xs, int64_t block, int64_t kt0, int64_t kt1, int32_t * raw);
GGML_BACKEND_API void ggml_cpu_exl3_int8_finish(const int32_t * raw, int rows, const float * q,
        const int32_t * sum, const ggml_fp16_t * svh, float * out);

#ifdef __cplusplus
}
#endif
