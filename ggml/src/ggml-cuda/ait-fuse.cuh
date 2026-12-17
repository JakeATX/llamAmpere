#pragma once
// Fused activation-prep kernels for AIT2/AIT3/AIT4 (k_ait_actq) and AIT5_U (rq4::quantize_act):
//   1. {UNARY(SILU), MUL} + k_ait_actq(W_down) + optional Y_down zeroing (zero-ULP bit-exact)
//   2. {ADD, RMS_NORM, MUL} / {RMS_NORM, MUL} + 1..2 k_ait_actq(W0[, W1]) + optional AIT5_U ai_prep_cache
// Opt-in / kill switch: GGML_CUDA_AIT_FUSE_ACT=0|1|2, 2 = only the 0-ULP SwiGLU fusion (stats: GGML_CUDA_AIT_FUSE_STATS=1).

#include "common.cuh"
#include <stdint.h>

bool ggml_cuda_ait_fuse_act_enabled();

// Look up a pre-quantized AIT activation buffer written earlier in the same graph eval.
// Returns true iff an entry matches (device, graph_epoch, stream, X, W, NT, K, k) AND
// satisfies Y_zero (if Y_zero != nullptr, entry must have zeroed [0, NT * M) of Y_zero).
bool ggml_cuda_ait_fuse_lookup(
        ggml_backend_cuda_context & ctx,
        const float               * X,
        const uint8_t             * W,
        const float               * Y_zero,
        int                         NT,
        int                         M,
        int                         K,
        int                         k,
        const int8_t             ** xq_out,
        const float              ** sa_out);

// Match {GGML_OP_UNARY(SILU), GGML_OP_MUL} at cgraph->nodes[i..i+1] followed by an AIT2/3/4 MUL_MAT.
// Returns true if launched (caller should skip 1 extra node, i.e. return 1 from ggml_cuda_try_fuse).
bool ggml_cuda_try_swiglu_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph = nullptr,
        int                         look_skip_begin = -1,
        int                         look_skip_end = -1);

// Match standalone GGML_OP_GLU (GGML_GLU_OP_SWIGLU, split gate/up) at cgraph->nodes[i] feeding an AIT2/3/4 MUL_MAT.
// Returns true if launched (caller skips node i).
bool ggml_cuda_try_glu_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph = nullptr,
        int                         look_skip_begin = -1,
        int                         look_skip_end = -1);

// Match {GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL} at cgraph->nodes[i..i+2] feeding AIT2/3/4 and/or AIT5_U.
// Returns 2 (nodes to skip) if launched, else 0.
int ggml_cuda_try_add_rms_norm_mul_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph = nullptr,
        int                         look_skip_begin = -1,
        int                         look_skip_end = -1);

// Match {GGML_OP_RMS_NORM, GGML_OP_MUL} at cgraph->nodes[i..i+1] feeding AIT2/3/4 (and optional AIT5_U).
// Returns true if launched (caller should skip 1 extra node), else false.
bool ggml_cuda_try_rms_norm_mul_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph = nullptr,
        int                         look_skip_begin = -1,
        int                         look_skip_end = -1);

// Match GDN output gated RMSNorm: {RMS_NORM(x [128,H,NT]), MUL(w [128]), [RESHAPE/VIEW?], UNARY(SILU, z), MUL}
// + optional downstream AIT5_U ai_prep_cache write in a single 1-warp-per-2-heads kernel.
// Returns number of extra nodes to skip (3 or 4) if launched, else 0.
int ggml_cuda_try_gdn_norm_gate_ait(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph               * cgraph,
        int                         i,
        const ggml_cgraph         * look_graph = nullptr,
        int                         look_skip_begin = -1,
        int                         look_skip_end = -1);

// Direct launch helpers for unit testing (tests/test-ait-fuse.cpp).
void ggml_cuda_ait_fuse_launch_swiglu_for_test(
        const float   * gate,
        const float   * up,
        const uint8_t * W,
        float         * dst_f32,
        int8_t        * XQ,
        float         * SA,
        float         * Y_zero,
        int             M,
        int             K,
        int             k,
        int             NT,
        cudaStream_t    stream);

void ggml_cuda_ait_fuse_launch_add_rms_for_test(
        const float   * a,
        const float   * b,
        float         * sum_out,
        const float   * gamma,
        float         * norm_out,
        float           eps,
        const uint8_t * W0, int k0, int8_t * XQ0, float * SA0, float * Y0, int M0,
        const uint8_t * W1, int k1, int8_t * XQ1, float * SA1, float * Y1, int M1,
        int             K,
        int             NT,
        cudaStream_t    stream);
