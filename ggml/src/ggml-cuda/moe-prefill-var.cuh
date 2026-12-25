#pragma once

#include "common.cuh"

// Clean-room Ampere (sm_86) variable-tile {128, 64, 32} grouped MoE prefill kernels:
//   - Fused separate gate + up + SwiGLU (+ H256 int8 / block-32 Q8_1 epilogue) for AIT3_U, AIT4_U, IQ4_XS
//   - Variable-tile {128, 64, 32} grouped down_exps reusing cached routing + pre-quantized activation
//     for AIT3_U, AIT4_U, Q4_K (exact block-32 Q8_1 / H256 rotated int8 precision, 0.0000 KLD drift).
// Kill switch: GGML_CUDA_MOE_PREFILL_VAR=0 (default ON).

using moe_prefill_var_is_local_fn = bool (*)(const ggml_backend_cuda_context & ctx, const ggml_tensor * t);

bool ggml_cuda_moe_prefill_var_enabled();

// Free per-context persistent buffers (called on context reset / teardown).
void ggml_cuda_moe_prefill_var_free(ggml_backend_cuda_context * ctx);

// Try to fuse separate (up_mm_id, gate_mm_id, swiglu) in either order for prefill (n_tok >= 64).
// When ctx == nullptr, performs structural dry-run match for graph_optimize alloc-dep registration
// and returns 2 (number of extra nodes consumed after index i), or 0 if not matched.
int ggml_cuda_try_fuse_moe_prefill_var_gu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        moe_prefill_var_is_local_fn is_local = nullptr);

// Try to execute a prefill MUL_MAT_ID (e.g. ffn_down_exps) using variable-tile {128, 64, 32}
// grouped kernels, reusing the cached variable-tile routing and pre-quantized activation if present.
// Returns true if executed; false falls through to existing MUL_MAT_ID dispatch untouched.
bool ggml_cuda_try_moe_prefill_var_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * dst,
        moe_prefill_var_is_local_fn is_local = nullptr);

// The routing map of a batch by experts, for kernels in other files (amp-mx.cu). Tiles of 65 to 128, 33 to 64 and 1 to 32 columns; the counts are only
// known on the device: hdr[0] active experts, hdr[1..3] tiles per width, hdr[4] ids out of range.
struct ggml_cuda_moe_route {
    const int * hdr;
    const int * exps;     // number of an active expert
    const int * off;      // [active + 1] first entry in rows and cols
    const int * rows;     // row of the activation, ne11 = 1: the token, else the same as cols
    const int * cols;     // token*n_used + position in ids
    const int * tiles[3]; // [][2]: active expert, first column
    int         max_tiles[3];
};
// ne11: rows of the activation per token, 1 or n_used. The map of ne11 = 1 is kept for one later call with n_used on the same ids.
bool ggml_cuda_moe_route_get(ggml_backend_cuda_context & ctx, const ggml_tensor * ids, int ne11, int n_expert, ggml_cuda_moe_route & route);
// Clears the rows of y [n_tok*n_used][m] whose id is out of range
void ggml_cuda_moe_route_zero_skipped(const ggml_cuda_moe_route & route, const ggml_tensor * ids, int n_expert, int m, float * y, cudaStream_t stream);
