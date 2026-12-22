#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

// Fast bit-exact Ampere (sm_80+) kernels for GGML_OP_SPARSE_MQA (Mistral 5 Nano).
// All levers are default OFF and flag-off byte-identical to stock sparse-mqa.cu:
//   GGML_CUDA_NANO_SMQA_MERGE=1 : head-parallel merge kernel (grid (16, T, ns), warp-0 SMEM weights, 0-ULP).
//   GGML_CUDA_NANO_SMQA_SORT=1  : sorted-prefix fast path + warp-bitonic fallback + zero-atomic count (exact).
//   GGML_CUDA_NANO_SMQA_ATTN=1  : hoisted descriptor, uint4/__ldg KV + record-meta cache, in-warp parallel softmax (0-ULP).

struct ggml_cuda_nano_smqa_params {
    const char * q;    size_t nbq1, nbq2, nbq3;
    const char * k;    size_t nbk1, nbk3;
    const char * v;    size_t nbv1, nbv3;
    const char * body;
    const char * idx;  size_t nbi1, nbi3;
    const char * desc; size_t nbd1;
    char       * dst;  size_t nbo1, nbo2, nbo3;
    float scale;
    int   T, topk, type_kv;
    int   desc_len;
    int   n_rec;
    int   k_rows;
    int64_t k_span, v_span;
    int   group;
    int   rec_bytes;
};

bool ggml_cuda_nano_smqa_sort_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        int32_t * out,
        int32_t * counts,
        int P,
        int ns,
        cudaStream_t stream);

bool ggml_cuda_nano_smqa_attn_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        const int32_t * sorted,
        const int32_t * counts,
        int P,
        int nsplit,
        int ns,
        float * part,
        cudaStream_t stream);

bool ggml_cuda_nano_smqa_merge_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nano_smqa_params & prm,
        const float * part,
        int nsplit,
        int ns,
        cudaStream_t stream);
