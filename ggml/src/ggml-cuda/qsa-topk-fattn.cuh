#pragma once

#include "common.cuh"

// [Q4P_QSATOPK] Opt-in block-level radix top-k + pool-level union + direct Split-K pool-indexed attention
// for QSA decode/verify (T = 1..8), covering F16 KV and SJ-KVaRN 4/4. Default OFF (GGML_CUDA_Q4P_QSATOPK=1).

bool ggml_cuda_q4p_qsatopk_enabled();

bool ggml_cuda_q4p_qsa_topk_rows_packed_no_glob(const ggml_tensor * dst);

bool ggml_cuda_try_q4p_qsa_topk_rows_packed(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         node_idx);

bool ggml_cuda_q4p_qsa_fattn_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_q4p_qsa_fattn_alloc_size(int device, const ggml_tensor * dst);

bool ggml_cuda_q4p_qsa_fattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Multi-CTA exact radix split for wide rows (ncols > 32768, 1 <= k <= 64, e.g. 248K/65K vocab logits)
// that otherwise fall into 1-CTA/row topk_ampere_stream_kernel. Bit-identical to topk_ampere_stream_kernel.
bool ggml_cuda_q4p_top_k_split_try(
        ggml_cuda_pool & pool,
        const float    * src,
        int            * dst,
        int64_t          ncols,
        int64_t          nrows,
        int64_t          k,
        cudaStream_t     stream,
        bool             force = false);
