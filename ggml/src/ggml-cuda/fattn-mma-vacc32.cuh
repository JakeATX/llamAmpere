// [VACC32] instantiations of the F16 K/V prompt kernel with FP32 value sums (GGML_CUDA_FA_VACC32=1, fattn-mma-f16.cuh).
// Kept in their own translation units (template-instances/fattn-mma-vacc32-d*.cu), one per head size.
#pragma once

#include "fattn-mma-f16.cuh"

#define GGML_CUDA_VACC32_KERNEL(sparse, rows) \
    flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, false, sparse, GGML_TYPE_F16, GGML_TYPE_F16, output_partial, false, false, false, false, rows, false, true>

template <int DKQ, int DV, int ncols1, int ncols2, bool output_partial>
fattn_kernel_t ggml_cuda_fattn_vacc32_kernel(bool use_sparse, bool use_kv_rows) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2)) {
        if (use_sparse) {
            return GGML_CUDA_VACC32_KERNEL(true, false);
        }
    }
    GGML_ASSERT(!use_sparse);
    if constexpr (!output_partial) {
        if (use_kv_rows) {
            return GGML_CUDA_VACC32_KERNEL(false, true);
        }
    }
    GGML_ASSERT(!use_kv_rows);
    return GGML_CUDA_VACC32_KERNEL(false, false);
#else
    GGML_UNUSED(use_sparse); GGML_UNUSED(use_kv_rows);
    return nullptr;
#endif
}

#define DECL_VACC32(DKQ, ncols1, ncols2) \
    template fattn_kernel_t ggml_cuda_fattn_vacc32_kernel<DKQ, DKQ, ncols1, ncols2, false>(bool, bool)

#define DECL_VACC32_ALL(DKQ) \
    DECL_VACC32(DKQ,  8,  1); DECL_VACC32(DKQ,  4,  2); DECL_VACC32(DKQ,  2,  4); DECL_VACC32(DKQ,  1,  8); \
    DECL_VACC32(DKQ, 16,  1); DECL_VACC32(DKQ,  8,  2); DECL_VACC32(DKQ,  4,  4); DECL_VACC32(DKQ,  2,  8); DECL_VACC32(DKQ, 1, 16); \
    DECL_VACC32(DKQ, 32,  1); DECL_VACC32(DKQ, 16,  2); DECL_VACC32(DKQ,  8,  4); DECL_VACC32(DKQ,  4,  8); DECL_VACC32(DKQ, 2, 16); \
    DECL_VACC32(DKQ, 64,  1); DECL_VACC32(DKQ, 32,  2); DECL_VACC32(DKQ, 16,  4); DECL_VACC32(DKQ,  8,  8); DECL_VACC32(DKQ, 4, 16)
