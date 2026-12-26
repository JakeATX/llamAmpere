#pragma once
// Both ends of a prompt batch's attention on an SJ-KVaRN 4/4 cache of paired 128-wide heads (inksjd128.cu does the middle). In front of the attention the
// graph adds the bias, rotates the queries by position, pads each head to its half of a pair, copies, applies the Hadamard rotation of the cache and drops
// the padding again; behind it the padding comes back, then the rotation back and the join of the halves. One launch for each end instead.
// GGML_CUDA_AMP_SJP=0 (or GGML_CUDA_AMP_SJ=0, LLAMA_DEFAULTS=legacy): the nodes one by one.
#include "common.cuh"
#include "amp-fa.cuh"

struct ggml_cuda_amp_sjp_run {
    const ggml_tensor * fa;   // the attention node of the 256-wide pairs; its queries and its result are never written
    const ggml_tensor * x;    // [128*H, T] or [128, H, T] F32, rows without a gap: queries ahead of bias and rope
    const ggml_tensor * bias; // [128*H] F32, or nullptr
    const ggml_tensor * rope; // ROPE node (its input is not read), or nullptr
    ggml_tensor *       dst;  // [128, H, T] F32
    int                 H, T;
    const ggml_tensor * gamma = nullptr; // [128] F32: RMS norm over each head and its weights, between bias and rope
    float               eps   = 0.0f;
};

// Keys or values on their way into such a cache: bias, norm, rotation by position, rotation of the cache and the write of the rows in one launch, for 2 to 127
// tokens both together if one stands behind the other. A single token has them written by the launch of Q, K, V (amp-qkv.cu).
// GGML_CUDA_AMP_SJP_ROWS: 1 = prompt batches of 128 tokens and more, 2 = fewer, 4 = with 2: bias, norm and rotation by position of the queries of these tokens
// too; default 0: the nodes one by one.
struct ggml_cuda_amp_sjp_rows {
    const ggml_tensor * x;     // as above
    const ggml_tensor * bias;
    const ggml_tensor * rope;
    const ggml_tensor * store; // SET_ROWS of [128*H, T], F16 or Q8_0 rows; of queries their ROPE node
    int                 H, T;
    const ggml_tensor * gamma = nullptr;
    float               eps   = 0.0f;
    int                 D     = 128; // 256: a cache of 256-wide heads, H is the number of these
    bool                normed = false; // an RMS norm over each head, with or without gamma
};
bool ggml_cuda_amp_sjp_rows_on(int device, int64_t T);
bool ggml_cuda_amp_sjp_norm_on(int device, int64_t T); // both ends take the norms of Q and K as well; GGML_CUDA_AMP_SJP_NORM=0: they stay with amp-qkp.cuh
bool ggml_cuda_amp_sjp_rows_query();
// n = 1 or 2; false: nothing launched
bool ggml_cuda_amp_sjp_rows_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_rows * run, int n, const ggml_cuda_amp_sjp_rows * query = nullptr);

// Caches of 256-wide heads (plain 256-point rotation), prompts and decode steps, a bias stays outside: keys and values together in one launch (amp-sjp-wide.cu).
// GGML_CUDA_AMP_SJP_WIDE=1 turns it on, default 0.
bool ggml_cuda_amp_sjp_wide_on(int device);
bool ggml_cuda_amp_sjp_wide_try(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_rows * run, int n); // n = 1 or 2; false: nothing launched

bool ggml_cuda_amp_sjp_on(int device);
bool ggml_cuda_amp_sj_many_pairs(); // amp-sj-many.cuh
int  ggml_cuda_amp_sjp_fuse();
// Batches of T tokens that go this way, gqa query heads per KV head, pairs of KV heads: 128 and more, with GGML_CUDA_AMP_FA_FEW (amp-fa.cuh) also fewer if one read of the
// records (amp-sj-many.cuh) does not take them. That one takes up to 128 query rows per KV head, but up to 64 only if the prompt attention gets its keys out of the
// records as well (GGML_CUDA_AMP_FA_REC): from there on its tiles are 2 to 28% faster. With a single pair they would leave most of the card idle
static inline bool ggml_cuda_amp_sjp_prompt(const int device, const int64_t T, const int64_t gqa, const int64_t pairs) {
    if (T >= 128 || T <= 8 || !ggml_cuda_amp_fa_few_takes(T, gqa)) {
        return T >= 128;
    }
    const int64_t one_read = !ggml_cuda_amp_sj_many_pairs() ? 0 : pairs > 1 && ggml_cuda_amp_sjp_fuse() > 0 && ggml_cuda_amp_fa_rec_on(device, T) ? 64 : 128;
    return T*gqa > one_read;
}
bool ggml_cuda_amp_sjp_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run);

// Prompts, both ends inside the attention launch (amp-fa.cuh) instead of launches of their own. GGML_CUDA_AMP_SJP_FUSE: 1 = the result is rotated back there,
// 2 = the queries get their bias, norm and rotations there as well; default 0
struct amp_sjp_row;
amp_sjp_row ggml_cuda_amp_sjp_queries(const ggml_cuda_amp_sjp_run & run, int h0); // of the heads from h0 on
void ggml_cuda_amp_sjp_in (ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run, float * q);                          // q: [128, T, H]
void ggml_cuda_amp_sjp_out(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sjp_run & run, const float * o, int h0, int n_h); // o: [128, n_h, T]
