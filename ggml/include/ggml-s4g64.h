#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Bytes of one 16-row slab of GGML_TYPE_S4G64 with row length K (ggml_row_size(GGML_TYPE_S4G64, K) * 16),
// or 0 if K <= 0 or K % 64 != 0.
GGML_API size_t ggml_s4g64_slab_nbytes(int64_t K);

// Quantize one 16-row original-basis FP32 slab [16, K] into dst_slab (nbytes == ggml_s4g64_slab_nbytes(K))
// using the default D*H64 rotation (seed=0), tensor_scale=1.0f, and two's-complement range [-8, 7].
GGML_API bool ggml_s4g64_quantize_slab(const float * x, int64_t K, void * dst_slab, size_t nbytes);

// Extended quantizer supporting explicit Rademacher seed, column group offset (K/64), FP32 per-tensor scale,
// and [-8, 7] vs [-7, 7] quantization bounds.
GGML_API bool ggml_s4g64_quantize_slab_ex(
        const float * x,
        int64_t       K,
        void *        dst_slab,
        size_t        nbytes,
        uint64_t      seed,
        int64_t       g64_offset,
        float         tensor_scale,
        bool          allow_neg8);

// Dequantize slab g (rows 16*g .. 16*g + 15) of GGML_TYPE_S4G64 data into y[16, K] in the ORIGINAL basis.
GGML_API bool ggml_s4g64_dequantize_slab(const void * data, int64_t K, int64_t g, float * y);

GGML_API bool ggml_s4g64_dequantize_slab_ex(
        const void * data,
        int64_t      K,
        int64_t      g,
        float *      y,
        uint64_t     seed,
        int64_t      g64_offset,
        float        tensor_scale);

// Dequantize slab g (rows 16*g .. 16*g + 15) of GGML_TYPE_S4G64 data into y_rot[16, K] in the ROTATED basis.
GGML_API bool ggml_s4g64_dequantize_slab_rotated(const void * data, int64_t K, int64_t g, float * y_rot);

// Direct dot product of slab g against rotated FP32 activation vector x_rot[K] -> y16[0..15].
GGML_API bool ggml_s4g64_vec_dot_slab_rot(const void * data, int64_t K, int64_t g, const float * x_rot, float * y16);

// Direct dot product of slab g against original-basis x[K] using scratch x_rot_scratch[K] -> y16[0..15].
GGML_API bool ggml_s4g64_vec_dot_slab_f32(const void * data, int64_t K, int64_t g, const float * x, float * x_rot_scratch, float * y16);

#ifdef __cplusplus
}
#endif
