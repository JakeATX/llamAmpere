#pragma once

#include "common.cuh"

// Fused D=128 SJ-KVaRN 4/4 (basis128) -> INT8 K + F16 V prefill expand + I8QKPP attention.
// Eliminates the intermediate F16 K write + K-mean + K-quant passes on Muse Glimmer 1.5 global layers.
// Default ON for basis128 nodes when I8QK is enabled; kill switch: GGML_CUDA_INK_SJ_D128_I8QK=0.
bool ggml_cuda_ink_sj_d128_i8qk_enabled();

// Expand Gc packed SJ-KVaRN 4/4 basis128 heads starting at head0 directly into:
//   Kq_out : int8_t[2*Gc][n_kv][128]
//   Ksc_out: float[2*Gc][n_kv]
//   Vs_out : half[2*Gc][n_kv][128]
void ggml_cuda_ink_sj_d128_expand_i8qk(
        const char * K, const char * V, const char * body, const int32_t * desc,
        size_t k_row_stride, size_t k_head_stride,
        size_t v_row_stride, size_t v_head_stride,
        int8_t * Kq_out, float * Ksc_out, half2 * Vs_out,
        int n_kv, int head0, int Gc,
        const char * mask, size_t mask_pitch, int mask_queries,
        cudaStream_t stream);
