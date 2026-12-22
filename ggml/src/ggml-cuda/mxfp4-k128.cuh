#pragma once

#include "mmq.cuh"

// Fast Ampere (sm_80/86/89) K=128 exponent-shift-folded MXFP4 -> INT8 MMQ prefill kernel.
// Kill switch: GGML_CUDA_MXFP4_K128=0 (default ON).
// Supports both dense MUL_MAT and routed MoE MUL_MAT_ID (tile_spec / ids_dst).

bool ggml_cuda_mxfp4_k128_enabled();

bool ggml_cuda_mxfp4_k128_wants_d128(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        bool convrot, const ggml_tensor * paired_src0, const ggml_cuda_mm_fusion_args_host * fusion,
        int cc, size_t smpbo, ggml_prec prec_src1);

void ggml_cuda_mul_mat_q_mxfp4_k128(
        ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
