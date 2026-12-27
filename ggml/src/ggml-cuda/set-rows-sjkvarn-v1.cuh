#pragma once

#include "common.cuh"

// SJ-KVaRN v1 fused write rotation & 3-tier mixed Q8_0/F16 staging writer:
// - Fused WHT (ROT256 plain / ROT128 signed) + Q8_0 / F16 store
// - Unrotated mixed Q8_0 + appended F16 sink/hot store (for GGML_SJKVARN_FUSED_ROT=0 & KUNROT)
// - Row index encoding (constant op_params for 100% CUDA Graph UID reuse):
//     op_params[1]: 0 (unrotated), GGML_SET_ROWS_SJKVARN_ROT256, or GGML_SET_ROWS_SJKVARN_ROT128
//     op_params[2]: S (F16 sink row count when sink_type == F16, else 0)
//     op_params[3]: S + cap (staging-row offset in nb1 units of appended F16 sink)
//     op_params[4]: kv_rows per stream for 2D merged multi-stream view (0 = single stream)
//     op_params[5]: rows_per_stream for 3D padded multi-stream view (0 = 2D)
//     op_params[6]: H_cap (F16 hot ring capacity in rows; 0 = 2-tier mode)
//     op_params[7]: H_base_row (staging-row offset in nb1 units of appended F16 hot ring)

static inline bool ggml_cuda_set_rows_is_sj_kvarn_v1(const ggml_tensor * dst) {
    const int32_t mode = ggml_get_op_params_i32(dst, 1);
    const bool is_rot = (mode == GGML_SET_ROWS_SJKVARN_ROT256 || mode == GGML_SET_ROWS_SJKVARN_ROT128);
    if (is_rot && (dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_F16)) {
        return true;
    }
    if (dst->type == GGML_TYPE_Q8_0 &&
            (ggml_get_op_params_i32(dst, 2) > 0 || ggml_get_op_params_i32(dst, 6) > 0)) {
        return true;
    }
    return false;
}

void ggml_cuda_set_rows_sj_kvarn_v1(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
