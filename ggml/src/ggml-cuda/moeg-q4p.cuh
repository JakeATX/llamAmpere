#pragma once

#include "common.cuh"

// [Q4P-MOEG] Device-hit-list grouped MoE GEMV + combine for UD-IQ4_XS (IQ4_XS gate/up + Q4_K down)
// at T = 1..8 on Ampere (sm_86+).
// Controlled by GGML_CUDA_Q4P_MOEG: 0/unset = off (default), 1 = on, check = on + on-GPU 0-ULP bit-trap verify.
// Optional ablation toggle: GGML_CUDA_Q4P_MOEG_FUSE_Q8=0 disables fused act_q8 epilogue (4 launches vs 3).

int ggml_cuda_q4p_moeg_mode();

int64_t ggml_cuda_q4p_moeg_count();
int64_t ggml_cuda_q4p_moeg_chain_count();
int64_t ggml_cuda_q4p_moeg_mmid_count();
int64_t ggml_cuda_q4p_moeg_shexp_count();

// Standalone MUL_MAT_ID grouped dispatch hook (called from ggml_cuda_mul_mat_vec_q before quantize_row_q8_1_cuda).
// Handles IQ4_XS (fused gate+up+GLU and unfused) and unfused Q4_K (down projection) at T = 1..8.
// Returns true when launched (in =check mode returns false after running into check_out so the caller can
// execute the exact base CUDA path and call ggml_cuda_q4p_moeg_bits_check).
bool ggml_cuda_q4p_moeg_try_mmid(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        float * check_out = nullptr);

void ggml_cuda_q4p_moeg_bits_check(
        const float * ref,
        const float * actual,
        int64_t nrows,
        int64_t nchannels,
        int64_t ncols,
        int64_t stride_channel_dst,
        int64_t stride_col_dst,
        cudaStream_t stream);

using q4p_moeg_is_view_fn       = bool (*)(const ggml_tensor *);
using q4p_moeg_is_local_fn      = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);
using q4p_moeg_moe_cache_fn     = bool (*)(const ggml_tensor *, int);
using q4p_moeg_add_alloc_dep_fn = void (*)(void *, ggml_tensor *, ggml_tensor *);

// Full routed-expert chain fusion (IQ4_XS gate+up + GLU + Q4_K down [+ weighted combine] [+ optional shexp_gate])
// sharing one device-memory hit list across the layer. Returns nodes to skip after node_idx (>= 0), or -1 if declined.
int ggml_cuda_try_fuse_q4p_moeg(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int node_idx,
        q4p_moeg_is_view_fn is_view_or_noop,
        q4p_moeg_is_local_fn is_local,
        q4p_moeg_moe_cache_fn moe_cache_supports);

// Register allocator lifetime deps strictly for T = 1..8 routed-expert chains (0 impact on T > 8 prefill).
void ggml_cuda_q4p_moeg_add_alloc_deps(
        const ggml_cgraph * cgraph,
        void * user_data,
        q4p_moeg_add_alloc_dep_fn add_alloc_dep,
        q4p_moeg_is_view_fn is_view_or_noop);
