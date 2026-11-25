#pragma once

#include "common.cuh"
#include <cstdint>

namespace ai4k {
struct idmap;
}

// Opt-in fused AI+ gate_up MUL_MAT_ID -> SwiGLU -> act128 epilogue (GGML_CUDA_AI4_SWIGLU_EPI=1, default off).
bool    ggml_cuda_ai4_swiglu_epi_enabled();
int64_t ggml_cuda_ai4_swiglu_epi_count();

// Launches the fused AIT4_U2 gate_up ID GEMM with SwiGLU + quantize_act128 epilogue.
// Writes both Y_glu [n_pairs][F] (f32) and the cached int8 activation xq_out/xs_out (act128 PLAIN layout).
// Returns false (nothing launched) if the layout or tile width is not instantiated.
bool ggml_cuda_ai4_swiglu_epi_launch(
        int lay, int bn, int xsh_in,
        const uint8_t * W, const int8_t * Xq, const float * Xs,
        float * Y_glu, int8_t * xq_out, float * xs_out,
        int M, int K, const ai4k::idmap & idm, int max_tiles,
        bool zero_skipped, const void * ids_data, int64_t ids_nb0, int64_t ids_nb1,
        int n_used, int n_tok, int n_expert,
        cudaStream_t stream);
