#pragma once
#include "common.cuh"

// Prompt mat-muls of mixture-of-experts layers with Q4_K, Q5_K, Q6_K and Q8_0 weights on Ampere, with the tensor-core kernels of the dense prompt (amp-mm-kernel.cuh,
// amp-mm2-kernel.cuh) on the columns of one expert per block. Gate, up and SwiGLU run in one launch, which writes the 8-bit activation of the down
// projection where that follows here too. GGML_CUDA_AMP_MX=0 (or LLAMA_DEFAULTS=legacy): off, the paths before it.

using amp_mx_is_local_fn = bool (*)(const ggml_backend_cuda_context & ctx, const ggml_tensor * t);

// MUL_MAT_ID gate, MUL_MAT_ID up (either order), SwiGLU and, if it fits, the MUL_MAT_ID after it: number of nodes run after node i, 0: not taken
int  ggml_cuda_try_fuse_amp_mx(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, amp_mx_is_local_fn is_local);
// Will a gate or up MUL_MAT_ID read the 8-bit activation an earlier launch left for its rows (prefill-glue.cu)
bool ggml_cuda_amp_mx_reads_q8(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, amp_mx_is_local_fn is_local);
// A single MUL_MAT_ID
bool ggml_cuda_amp_mx_try(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, amp_mx_is_local_fn is_local);
