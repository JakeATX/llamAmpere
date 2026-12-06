#pragma once

#include "common.cuh"

// Opt-in warp-pair cp.async SMEM ring kernel for AIT3/AIT4 at NT = 7..8 (GGML_CUDA_AIT_V8=1).
bool ggml_cuda_ait_v8_enabled();
bool ggml_cuda_ait_v8_log_enabled();
void ggml_cuda_ait_v8_log_stock(int M, int K, int k, int NT, int det);
int  ggml_cuda_ait_v8_kern_abba_iters(cudaStream_t stream);

bool ggml_cuda_ait_v8_try(
        ggml_backend_cuda_context & ctx,
        const char * w,
        const int8_t * xq,
        const float * sa,
        float * Y,
        int M,
        int K,
        int k,
        int NT,
        float * partial,
        int det);

bool ggml_cuda_ait_v8_kern_abba(
        ggml_backend_cuda_context & ctx,
        const char * w,
        const int8_t * xq,
        const float * sa,
        float * Y,
        int M,
        int K,
        int k,
        int NT,
        float * partial,
        int det,
        int iters,
        void (*launch_stock)(void *),
        void * stock_arg);
