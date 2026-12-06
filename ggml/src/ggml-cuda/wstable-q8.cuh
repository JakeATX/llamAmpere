#pragma once
// Width-stable verify bit 1 (GGML_CUDA_WSTABLE & 1): dense Q8_0 matvec (rows <= 16384, T = 9..64).

#include "common.cuh"

bool ggml_cuda_wstable_q8_try(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Width-stable verify bit 256 (GGML_CUDA_WSTABLE & 256): n (2..8) Q8_0 MUL_MAT nodes sharing one f32 src1 of T = 9..64
// columns (an ink_mmgroup run) as <= 8-column slices, each slice one grouped launch of the same kernel the <= 8-token
// verify picks (NK_DENSE_TC group, else Q8A16 / Q8TC group = Q8TC_M1 'g' mode), so every column gets the reduction order
// and tiling of a <= 8-column verify. All slices are checked before any launch; false = nothing launched.
bool ggml_cuda_wstable_group_try(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int n);
