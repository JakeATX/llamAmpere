#pragma once

#include "common.cuh"
#include "ai4-kern.cuh"

// [B1] 3D MoE MUL_MAT_ID kernels for 512-K shared-scale layouts (AIT2_U2_512, AIT3_U2_512, AIT4_U2_512).
// Compiled in a standalone translation unit (ai4-u2-512-moe.cu) to keep ai4.cu compile time flat.

// Fast Ampere SM 8.0+ direct-grouped 4-warp decode kernel (N = 1..8, n_pairs <= 64, K % 512 == 0, XSH = 1).
// Maps 4 warps 1:1 onto the 4 chunks of each 512-K block so all 4 warps share one 32-byte FP16 scale header.
// Returns true if handled, false to fall through to general MUL_MAT_ID dispatch.
bool ggml_cuda_ai4_u2_512_decode_id_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * ids,
        const int8_t              * xq,
        const float               * xs,
        float                     * y_out,
        int M, int K, int n_tok, int n_used, int ne11, int n_expert,
        bool has_y_into);

// General MUL_MAT_ID dispatch (bn in {MMV_ID_BN, 32, 64, 128}) for AIT{2,3,4}_U2_512 (XSH = 1).
void ggml_cuda_ai4_u2_512_mm_id(
        ggml_type type,
        const uint8_t * W, const int8_t * q, const float * s, float * Y,
        int M, int K, int bn, const ai4k::idmap & idm, int max_tiles,
        cudaStream_t stream);
