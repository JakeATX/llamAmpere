#pragma once

#include "gated_delta_net.cuh"

// [Q4P-GDNR] Opt-in Ampere GDN recurrence (+ optional fused output gated-RMS-norm) for T = 1..8
// (GGML_CUDA_Q4P_GDNR=1|check, default off; 0-ULP bit-identical to gated_delta_net_cuda + rms_norm_rows_f32).

struct ggml_cuda_q4p_gdn_norm_epilogue {
    const float *               mul                 = nullptr;
    const float *               gate                = nullptr;
    float *                     dst                 = nullptr;
    int64_t                     gate_stride_row     = 0;
    int64_t                     gate_stride_channel = 0;
    int64_t                     gate_stride_sample  = 0;
    float                       eps                 = 0.0f;
    bool                        is_silu             = false;
    int                         cnt_slot            = -1;
    // Check-mode only (GGML_CUDA_Q4P_GDNR=check): exact base rms_norm_rows_f32 reference verification.
    ggml_backend_cuda_context * ctx                 = nullptr;
    const ggml_tensor *         norm_tensor         = nullptr;
    const ggml_tensor *         weight_tensor       = nullptr;
    const ggml_tensor *         gate_tensor         = nullptr;
};

// 0 = off (default), 1 = active, 2 = check (on-GPU 0-ULP bit-trap verification)
int ggml_cuda_q4p_gdnr_mode();

int64_t ggml_cuda_q4p_gdnr_count();
int64_t ggml_cuda_q4p_gdnr_norm_count();

// Reserve or look up a per-context atomic arrival counter slot for fused gated-norm epilogue (-1 if exhausted).
int ggml_cuda_q4p_gdnr_cnt_slot(const ggml_backend_cuda_context & ctx);

// Launch the Q4P-GDNR kernel for a single GATED_DELTA_NET op (with optional fused gated-norm epilogue).
// Returns true when launched; false falls back to the existing dispatch chain.
bool ggml_cuda_q4p_gdnr_try(
    ggml_type state_type,
    bool keep_rs, bool emit_ingr, bool record_ingr,
    const float * q_d, const float * k_d, const float * v_d,
    const float * g_d, const float * b_d, const float * s_d,
    float * dst_d, void * state_d,
    int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
    int64_t sq1, int64_t sq2, int64_t sq3,
    int64_t sv1, int64_t sv2, int64_t sv3,
    int64_t sb1, int64_t sb2, int64_t sb3,
    int64_t neqk1, int64_t rq3,
    float scale, int64_t state_slot_stride, int K, const int32_t * slot_rows,
    int ingr_w, int64_t ingr_region,
    const ggml_cuda_gated_delta_net_state_src & state_src,
    const ggml_cuda_q4p_gdn_norm_epilogue * norm_epi,
    ggml_cuda_pool * pool, cudaStream_t stream);

using q4p_gdnr_is_view_fn = bool (*)(const ggml_tensor *);
using q4p_gdnr_is_local_fn = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);
using q4p_gdnr_add_alloc_dep_fn = void (*)(void *, const ggml_tensor *, const ggml_tensor *);

// Try to fuse GATED_DELTA_NET (+ optional cache SET_ROWS/CPY) + VIEWs + RMS_NORM + MUL + SILU/SIGMOID + MUL
// at T = 1..8 into a single launch. Returns total nodes to skip after node_idx (>= 0), or -1 if declined.
int ggml_cuda_try_fuse_q4p_gdnr(
    ggml_backend_cuda_context & ctx,
    const ggml_cgraph * cgraph,
    int node_idx,
    int cache_skip,
    const ggml_cuda_gated_delta_net_fused_cache * fused_cache,
    q4p_gdnr_is_view_fn is_view_or_noop,
    q4p_gdnr_is_local_fn is_local);

// Register allocator lifetime dependencies strictly for T = 1..8 GDN + gated-norm patterns (0 impact on T > 8 prefill).
void ggml_cuda_q4p_gdnr_add_alloc_deps(
    const ggml_cgraph * cgraph,
    void * user_data,
    q4p_gdnr_add_alloc_dep_fn add_alloc_dep,
    q4p_gdnr_is_view_fn is_view_or_noop);
