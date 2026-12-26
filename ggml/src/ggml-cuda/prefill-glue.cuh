#pragma once

#include "common.cuh"
#include "inkglue.cuh"
#include "prefill-glue-math.h"

// [PREFILL-GLUE] Default-on switches. With both set to 0 no hook below changes anything: dispatch and numerics are
// those of rc/v0.7.4-small @ a0360f2e3. A fused producer always writes its normal f32 output; the quantized copy it
// adds is a cache a consumer matmul takes only on an exact match. One exception: a GLU whose only reader is the prompt
// mat-mul after it runs together with that mat-mul and leaves the f32 output out (GGML_CUDA_PREFILL_GLU_MM=0 turns it off).
bool ggml_cuda_prefill_fuse_glu_actq_on();   // GGML_CUDA_PREFILL_FUSE_GLU_ACTQ=0 turns it off (default 1)
bool ggml_cuda_prefill_fuse_norm_actq_on();  // GGML_CUDA_PREFILL_FUSE_NORM_ACTQ=0 turns it off (default 1)
bool ggml_cuda_prefill_any_on();

// Context lifecycle / invalidation. invalidate drops every entry whose source memory overlaps [ptr, ptr + nbytes), except
// entries created after tick keep_after (the output of the fused launch that just ran).
void ggml_cuda_prefill_glue_free(ggml_backend_cuda_context * ctx);
void ggml_cuda_prefill_glue_reset(ggml_backend_cuda_context * ctx);
void ggml_cuda_prefill_invalidate_ptr(ggml_backend_cuda_context & ctx, const void * ptr, size_t nbytes,
        uint64_t keep_after = UINT64_MAX);

// Cached quantized activations (AI+, NVFP4PF, MMQ q8_1). take: true only when src1 (or a contiguous same-data view of
// it), its data pointer, the row count, K and the layout all match an entry of this graph eval.
bool ggml_cuda_prefill_ai4_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int64_t n_rows, int K,
        int xsh, int variant, const int8_t * & q, const float * & s, int consume_uses = 1);
// the kernels behind ggml_cuda_mul_mat_q, which look for the 8-bit activation of a prompt before they make one, take this mat-mul (ggml-cuda.cu)
bool ggml_cuda_prefill_mm_reads_act(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
// behind the last node of a graph: aborts if a norm left its F32 rows out and a reader did not take the 8-bit ones
void ggml_cuda_prefill_graph_end(ggml_backend_cuda_context & ctx);
void ggml_cuda_prefill_assert_not_skipped(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1);
bool ggml_cuda_prefill_nvfp4_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int64_t n_rows, int K,
        int kf, const int8_t * & xq, const float * & xs);
bool ggml_cuda_prefill_mmq_take(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int64_t n_rows, int K,
        int64_t k_padded, int ds_layout, bool swizzle_iq4, const char * & q8, int consume_uses = 1);

// An entry for the activation that the dense MMQ mat-mul mm reads. The caller fills act.y (the bytes of quantize_mmq_q8_1) before it runs mm, or drops the
// entry with ggml_cuda_prefill_invalidate_ptr
struct amp_fa_act;
bool ggml_cuda_prefill_reserve_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, amp_fa_act & act);

// Graph-level matchers & launchers called from ggml-cuda.cu
bool ggml_cuda_prefill_situ_launch(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int last,
        const ggml_tensor * g, const ggml_tensor * u, ggml_tensor * out, const ink_situ_params & p);
// q8_only: only for a dense MMQ consumer, the F32 output is not written. The caller must run that consumer right after it.
bool ggml_cuda_try_fuse_prefill_glu(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i, bool q8_only = false);
int  ggml_cuda_try_fuse_prefill_norm(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i,
        const ggml_cgraph * look_graph = nullptr, int look_skip_begin = -1, int look_skip_end = -1);
// depth mix + norm: true = an entry for mul was created; quantize into q / s (kf = 0: AI+ H256, 32 / 64: NVFP4PF)
bool ggml_cuda_prefill_try_mix_norm_actq(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int last,
        const ggml_tensor * mul, int & kf, int8_t ** q, float ** s);
// Fused gate_up MUL_MAT_ID -> SwiGLU -> act128 epilogue: reserves an act128 PLAIN (xsh=0, variant=0) entry for glu.
bool ggml_cuda_prefill_ai4_swiglu_epi_reserve(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int prod_idx,
        const ggml_tensor * glu, int8_t * & q, float * & s);
// Extended reserve supporting both xsh=0 (K % 128 == 0, K % 256 != 0) and xsh=1 (H256, K % 256 == 0).
bool ggml_cuda_prefill_ai4_swiglu_epi_reserve_ex(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int prod_idx,
        const ggml_tensor * glu, int xsh, int8_t * & q, float * & s);

// Direct kernel launchers (also used by bench-prefill-glue). All write the f32 output and the quantized activation.
GGML_BACKEND_API void ggml_cuda_prefill_launch_glu_ai4(
        int glu_kind, const void * g, const void * u, float * out,
        int8_t * q, float * s, int K, int64_t rows, int64_t ne1,
        int64_t g_nb1, int64_t g_nb2, int64_t u_nb1, int64_t u_nb2, int xsh, int variant,
        const ink_situ_params & situ, float glu_limit, float oai_alpha, float oai_limit, cudaStream_t stream);

GGML_BACKEND_API void ggml_cuda_prefill_launch_glu_nvfp4pf(
        int glu_kind, const void * g, const void * u, float * out,
        int8_t * xq, float * xs, int K, int64_t rows, int64_t ne1,
        int64_t g_nb1, int64_t g_nb2, int64_t u_nb1, int64_t u_nb2, int kf,
        const ink_situ_params & situ, float glu_limit, float oai_alpha, float oai_limit, cudaStream_t stream);

// out == nullptr: only the quantized activation
GGML_BACKEND_API void ggml_cuda_prefill_launch_glu_mmq(
        int glu_kind, const void * g, const void * u, float * out,
        void * vy, int ds_layout, bool swizzle_iq4,
        int K, int K_padded, int64_t rows, int64_t ne1,
        int64_t g_nb1, int64_t g_nb2, int64_t u_nb1, int64_t u_nb2,
        const ink_situ_params & situ, float glu_limit, float oai_alpha, float oai_limit, cudaStream_t stream);

// x / r rows are contiguous (row stride K); add_dst (with r) and mul_dst are always written
GGML_BACKEND_API void ggml_cuda_prefill_launch_norm_ai4(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        int8_t * q, float * s, int64_t n_rows, int K, float eps, int xsh, int variant, cudaStream_t stream);

GGML_BACKEND_API void ggml_cuda_prefill_launch_norm_nvfp4pf(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        int8_t * xq, float * xs, int64_t n_rows, int K, float eps, int kf, cudaStream_t stream);

GGML_BACKEND_API void ggml_cuda_prefill_launch_norm_mmq(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        void * vy, int ds_layout, bool swizzle_iq4, int64_t n_rows, int K, int K_padded, float eps, cudaStream_t stream);
