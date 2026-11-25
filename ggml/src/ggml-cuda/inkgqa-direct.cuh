#pragma once

#include "common.cuh"

// [INKGQA-4] GGML_CUDA_INKGQA_DIRECT=1 (default OFF; acts only with GGML_CUDA_INKGQA_FAR=1): full-visit prefill of the
// packed D128 SJ-KVaRN route (inksjd128.cu) without the f16 expand scratch. Today that route expands every packed
// head's 4/4 K/V rows over the whole n_kv to f16 (k_ink_sj_d128_expand: decode, rotate back, split into the two
// 128-wide KV heads), and the attention kernel reads the scratch again. The direct form decodes a key tile from its
// 4/4 records straight into the attention kernel's shared-memory tile, so the scratch write + read (about
// n_kv * 1 KiB per packed head per ubatch) and its reserve go away. Same decode, same rotation: results equal the
// expand route with the same attention kernel.
//
// This file is the host side: the job the packed route hands over and the dispatch hook. The tile-loader kernel is
// not in the tree yet, so ggml_cuda_inkgqa_direct_supported() declines every shape and the expand route runs (the
// flag changes nothing until the kernel lands).

struct ink_gqa_direct_job {
    // packed 4/4 SJ-KVaRN source, as k_ink_sj_d128_expand reads it (fattn_sj_kvarn_make_ctx(body, desc, head, 256, 4, 4, ..))
    const char *    K;
    const char *    V;
    const char *    body;
    const int32_t * desc;
    size_t k_row_stride, k_head_stride;
    size_t v_row_stride, v_head_stride;
    int n_kv;       // keys, a multiple of 256
    int head0;      // first packed head of the group
    int n_packed;   // packed heads in the group: 2 * n_packed KV heads of 128, plane 2*i + half as the expand writes them
    int g;          // q heads per 128-wide KV head (3)
    int T;          // query rows
    // q head 2*g*i + half*g + c reads KV plane 2*i + half
    const float * Q;            // [2*g*n_packed][T][128] f32, head basis (already rotated back), unscaled
    float         scale;        // softmax scale
    const ggml_tensor * mask;   // F16 broadcast mask or the one-bit packed mask (ggml_flash_attn_ext_mask_packed)
    const float * sinks;        // [2*g*n_packed] per q head, or nullptr
    float *       O;            // [T][2*g*n_packed][128] f32, head basis
    float *       lse;          // [T][2*g*n_packed] natural-log row log-sum-exp, or nullptr
};

// whether the direct kernel is built in and covers the shape; false = the caller keeps the expand route
bool ggml_cuda_inkgqa_direct_supported(int device, int g, int T, int n_kv, bool mask_packed, bool has_lse, bool has_sinks);

// one group of packed heads; only after ggml_cuda_inkgqa_direct_supported() said yes
void ggml_cuda_inkgqa_direct_run(ggml_backend_cuda_context & ctx, const ink_gqa_direct_job & job);
