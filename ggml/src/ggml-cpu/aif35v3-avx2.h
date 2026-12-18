#pragma once

#include "ggml-cpu-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t ggml_cpu_aif35v3_work_size(const struct ggml_tensor * dst, int nth);
void   ggml_cpu_aif35v3_mul_mat   (const struct ggml_compute_params * params, struct ggml_tensor * dst);
void   ggml_cpu_aif35v3_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);

int32_t ggml_aif35_v3_dot_128_q8_scalar(const uint32_t rp[14], const int8_t x128_packed[128]);
int32_t ggml_aif35_v3_dot_128_q8_avx2  (const uint32_t rp[14], const int8_t x128_packed[128]);
bool    ggml_aif35_v3_vec_dot_slab_q8_scalar(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const int8_t * x_q8_packed, const float * x_d, const float * x_s, float * y16);
bool    ggml_aif35_v3_vec_dot_slab_q8_avx2(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const int8_t * x_q8_packed, const float * x_d, const float * x_s, float * y16);
bool    ggml_aif35_v3_vec_dot_slab_f32_scalar(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const float * x_rot_packed, float * y16);

#ifdef __cplusplus
}
#endif
