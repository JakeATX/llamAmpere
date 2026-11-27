#pragma once
// Width-stable verify (GGML_CUDA_WSTABLE bit 16): slices 9..64-row SJ-KVaRN 4/4 far-attention
// nodes into balanced <= 8-row decode launches of the width-5 path.

#include "common.cuh"

// Fused-rotation check of one slice (fattn.cu: ggml_cuda_fattn_sj_kvarn_rot_in_kernel).
typedef bool (*ggml_cuda_wstable_slice_pred)(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

// Also takes the INKKV v2 far node (LSE output, fused rotation); logs the reason once when it refuses a 9..64-row node.
bool ggml_cuda_wstable_farattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_wstable_slice_pred rot_slice_ok);
