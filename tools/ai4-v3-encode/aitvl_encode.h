#pragma once

#include "ai4_v3_encode.h"
#include "ggml-aitvl.h"

#include <cstddef>
#include <cstdint>

// CPU + Ampere CUDA encoders for the Vernier low-bit formats:
//   GGML_TYPE_AIT175V, GGML_TYPE_AIT2V (134), GGML_TYPE_AIT25V (135), GGML_TYPE_AIT3V (136),
//   GGML_TYPE_AIT35V (137), and v2 ring formats (AIT25V2 / AIT3V2 / AIT35V2).
// All formats consume:
//   - col_plan (S_ch diagonal curvature weights + rotated block Hessians H_b)
//   - row_plan (U_O two-sided row-block LDLQ feedback)
//   - pis (column pre-scaling W / pis)
// Independent per-row scales cancel positive opts.row_w[r]; cross-row weighting enters strictly via row_plan->U_O.

// Monotonic revision identifier for Vernier encoder output semantics (for shard cache keying by the driver).
const char * aitvl_encoder_revision(void);

bool aitvl_extract_col_weights(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        std::vector<float> & col_w_out);

// Reconstruct exact per-block SPD Hessians H_b [n_blk, B, B] in rotated H256 order
// from plan->S_ch plus plan->U_rot (when !is_diag_only) or plan->G01_diag (when is_diag_only && rb==256).
// Returns false if plan lacks Hessian curvature matrices.
bool aitvl_build_h_blocks(
        const ai4_v3_hess_plan * plan,
        int64_t K,
        int B,
        std::vector<float> & h_blocks_out);

bool aitvl_cpu_encode_tensor_ex(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes);

bool aitvl_cpu_encode_twosided(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes);

#ifdef GGML_USE_CUDA
// Opaque caller-owned re-entrant CUDA encoder context.
// Holds a dedicated non-blocking CUDA stream, cuBLAS handle, grow-only persistent device arena,
// and handles for content-hashed read-only plan/U_O caches. One context per thread/lane is safe
// for concurrent multi-threaded encoding with zero steady-state cudaMalloc/cudaFree calls.
struct AitvlEncCtx;

struct AitvlEncCtxStats {
    uint64_t arena_alloc_count; // total cudaMalloc calls performed by this ctx's arena
    uint64_t arena_free_count;  // total cudaFree calls performed by this ctx's arena
    uint64_t sync_count;        // total cudaStreamSynchronize calls performed by this ctx
    size_t   arena_bytes;       // current total capacity of ctx-owned device arena slots
    size_t   arena_hwm_bytes;   // high-water mark of ctx-owned arena bytes
    uint64_t plan_cache_hits;   // content-hashed col_plan cache hits
    uint64_t plan_cache_misses; // content-hashed col_plan cache misses
    uint64_t uo_cache_hits;     // content-hashed row_plan U_O cache hits
    uint64_t uo_cache_misses;   // content-hashed row_plan U_O cache misses
};

AitvlEncCtx * aitvl_enc_ctx_create(void);
void          aitvl_enc_ctx_destroy(AitvlEncCtx * ctx);
void          aitvl_enc_ctx_trim(AitvlEncCtx * ctx);
void          aitvl_enc_ctx_get_stats(const AitvlEncCtx * ctx, AitvlEncCtxStats * out);
void          aitvl_enc_ctx_reset_stats(AitvlEncCtx * ctx);
void          aitvl_enc_plan_cache_clear(void);
// Release the calling thread's default TLS encoder context buffers and clear unused global plan caches
// (frees VRAM before in-process KL polish, matching ait5v_cuda_release_caches()).
void          aitvl_cuda_release_caches(void);

int aitvl_cuda_encode_tensor_ex_ctx(
        AitvlEncCtx * ctx,
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

int aitvl_cuda_encode_twosided_ctx(
        AitvlEncCtx * ctx,
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

// Diagnostic helper: runs GPU k_aitvl_rot256 (with optional pis) and k_aitvl_init_scales on ctx stream.
int aitvl_cuda_test_rot_and_init_scales(
        AitvlEncCtx * ctx,
        const float * W_host, int64_t M, int64_t K,
        const float * pis_host, const float * col_w_host,
        bool is_ait25v, float def_unit,
        float * x_rot_gpu_out, float * d_init_gpu_out);

int aitvl_cuda_encode_tensor_ex(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

int aitvl_cuda_encode_twosided(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms = nullptr);

// Batched multi-expert encoding (full structs & AIT4V/AIT5V B=16 helper in aitvl_encode_batch.h).
struct AitvlBatchExpert;
struct AitvlBatchStats;

int aitvl_cuda_encode_batch(
        AitvlEncCtx * ctx,
        int B,
        ggml_type type,
        int64_t M, int64_t K,
        AitvlBatchExpert * experts,
        int n_experts,
        AitvlBatchStats * stats_out = nullptr);
#endif
