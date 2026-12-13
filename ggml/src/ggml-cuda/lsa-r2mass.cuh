#pragma once

#include "common.cuh"

// GGML_OP_LSA_R2_MASS (opt-in LLAMA_LSA_R2_FUSED): single-pass K-read tensor-core shortlist rerank.
bool ggml_cuda_lsa_r2_mass_supported(const ggml_tensor * op, int device);
void ggml_cuda_lsa_r2_mass(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Shared deterministic LSE + head-sum finish passes (reused by the SJ-KVaRN 4/4 scorer).
void ggml_cuda_lsa_r2m_finish(
        ggml_backend_cuda_context & ctx,
        const float2 * part,
        const half   * p_ch,
        const float  * msk,
        float        * out,
        int            n_kv,
        int            n_chunk,
        int            chunk_sz,
        int            H,
        int            T,
        float          masked_val = -1e30f);
