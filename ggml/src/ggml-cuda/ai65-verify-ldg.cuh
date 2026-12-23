#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// GGML_CUDA_AI65NL_VLDG=1 (default off): dense AI65NL verify widths N=2..8 on the LDG-streaming kernel
// (ai65-verify-ldg-kern.cuh) instead of the SMEM-staged IMMA kernel. GGML_CUDA_AI65NL_VLDG_CFG=<nw*100+nmt*10+unr>
// forces a launch shape. Reads the shared S128 activation prep unchanged.
bool ggml_cuda_ai65nl_vldg_enabled();

bool ggml_cuda_ai65nl_vldg_try(
        const void *   w_data,
        const int8_t * x_q,
        const float *  xs,
        float *        y,
        int            M,
        int            K,
        int            N,
        bool           s256,
        int            nsm,
        cudaStream_t   stream);
