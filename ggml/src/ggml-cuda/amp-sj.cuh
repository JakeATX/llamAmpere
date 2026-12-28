#pragma once
// Decode attention on an SJ-KVaRN 4/4 cache whose 128-wide KV heads are stored as pairs of 256 (llama-graph.cpp: SJKV128), in one launch:
// padding of the queries to their half of the pair, their rotation into the basis of the cache, the two half attentions, the rotation back, the join of
// the halves and, if the next product wants it, its 8-bit activation. The graph has about a dozen nodes for that; here nothing but the raw queries is
// read from memory besides the cache. Up to 8 query rows per KV head (query heads per KV head x tokens). Several users, each with a cache, records and a
// descriptor of his own, share the launch.
// Sealed records keep the arithmetic of fattn-sjkvarn-fast.cu (mode 1), cells that are not sealed yet that of amp-attn-kernel.cuh.
// GGML_CUDA_AMP_SJ=0 or LLAMA_DEFAULTS=legacy: node order and launches as before. GGML_CUDA_AMP_DEC=0: the earlier kernels (amp-attn-old.cu).
#include "amp-mv.cuh"

static constexpr int GGML_CUDA_AMP_SJ_USERS = 8;

struct ggml_cuda_amp_sj_run {
    const ggml_tensor * q;    // [128, 1, H, T*users] F32, not padded, not rotated
    const ggml_tensor * fa[GGML_CUDA_AMP_SJ_USERS]; // per user the attention node of both halves, or the first of two: all but the queries is the same in both
    ggml_tensor *       dst;  // [128, H, T*users] F32 in the order of q
    int64_t             H, T, users;
};

bool ggml_cuda_amp_sj_balanced(); // v_ch of the records is a factor (see ggml_sj_kvarn_vcenter_flags), the only form that the readers and the sealer of these files know
bool ggml_cuda_amp_sj_on(int device);
// whether the kernel takes this run (shapes, types and layouts; the caller has checked how the nodes hang together)
bool ggml_cuda_amp_sj_fits(const ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run);
// Heads of 256 or 512 (a record holds one KV head, the attention node rotates by itself): the same launch for a node with one query per head, up to 8 query
// heads per KV head (one user: up to 16 with the bits 8 and 16); heads of 512 also with up to 8 tokens. GGML_CUDA_AMP_SJ_WIDE, default 27 (and 32 in amp-sj-many.cu): 1 = heads of 256, 2 = heads of 512, 4 = 512 with several tokens;
// several tokens with one read of the cache (amp-sj-many.cu): 8 = heads of 512, 16 = heads of 256, 32 = heads of 128 with more than 8 query rows per KV head (through
// ggml_cuda_amp_sj). false: not taken
bool ggml_cuda_amp_sj_wide_on(int device);
bool ggml_cuda_amp_sj_wide_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// The nodes of up to 8 users in one launch; out: the values of fa[0], those of fa[1] behind them and so on
bool ggml_cuda_amp_sj_wide_fits(const ggml_backend_cuda_context & ctx, const ggml_tensor * const * fa, int users);
void ggml_cuda_amp_sj_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * const * fa, int users, ggml_tensor * out, char * act, size_t act_stride,
        const ggml_cuda_amp_pf & pf);
// act: where the 8-bit activation of dst goes, one per token act_stride bytes apart, or nullptr
void ggml_cuda_amp_sj(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_sj_run & run, char * act, size_t act_stride, const ggml_cuda_amp_pf & pf);
