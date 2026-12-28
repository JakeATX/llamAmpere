#pragma once
// One-user decode path for Ampere: one-column mat-vecs of plain GGUF weights (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2, IQ3, IQ4, Q8_0, Q4_0, MXFP4).
//  - weights and activation are read with aligned 8 and 16-byte loads (the table kernel uses 2 and 4-byte ones)
//  - the activation is quantized into a layout that matches the weight lanes (amp-act.cu): the values and the per-32
//    scales of q8_1, with the scale kept as F32
//  - the kernels carry only what the shape needs (48 registers, the table kernel's fused form 63), so more warps fit on an SM
//  - MUL_MATs that read one activation run in one launch, with or without a bias
// Dispatch is by weight type, shape and card (sm_8x). GGML_CUDA_AMP_MV=0 or LLAMA_DEFAULTS=legacy: the old path.
#include "common.cuh"
#include "amp-pf.cuh"

#define GGML_CUDA_AMP_MV_MAX 8

// activation layouts of one row of K values
enum ggml_cuda_amp_fmt {
    GGML_CUDA_AMP_FMT_NONE = 0,
    // per 64 values 4 x 16 bytes: { values 8t..8t+7, values 32+8t..32+8t+7 }, t = 0..3
    // then per 64 values a float4: { d0, d1, 0.5*d0*sum0, 0.5*d1*sum1 }
    GGML_CUDA_AMP_FMT_K64  = 1,
    // per 32 values a 40-byte window: the 8-byte words around the 34-byte Q8_0 block, zero outside the 32 values
    // then per 32 values a float d
    GGML_CUDA_AMP_FMT_B34  = 2,
    // per 32 values: byte 2*(j % 16) + j/16 = value j; then per 32 values a float d
    GGML_CUDA_AMP_FMT_IQ32 = 3,
    // for the 18-byte blocks { half d, 32 nibbles } of Q4_0 and IQ4_NL, per 32 values: the three 8-byte words around the block, value by value.
    // N18_LH: 24 bytes for the low nibbles (values 0..15), 24 bytes for the high ones; then per 32 values { float d, int bias - 8*sum }
    // N18_IL: byte 2*p + h for nibble h of weight byte p; then per 32 values a float d
    GGML_CUDA_AMP_FMT_N18_LH = 4,
    GGML_CUDA_AMP_FMT_N18_IL = 5,
    // K values as F16, times a power of two per 256 values that brings the largest to 2^10 .. 2^11; then per 256 values a float with the
    // inverse, padded to 16 bytes (amp-mq8.cu, not for the norm launch)
    GGML_CUDA_AMP_FMT_F16 = 6,
    // per 256 values 8 x 32 bytes: lane t = 4h + e holds values 8e..8e+7 of the 32-value groups 4h..4h+3
    // then per 256 values float4 d[2] (d of the 32-value groups) and short4 s[8]: the sums of the 32 runs of 8 values, in lane order
    GGML_CUDA_AMP_FMT_K128 = 7,
    // K values in order; then per 32 values { float d, int sum } (IQ2 and IQ3 types)
    GGML_CUDA_AMP_FMT_B32 = 8,
    // K values as they are: a second copy for a launch whose result lies on the first (amp-q8v.cu)
    GGML_CUDA_AMP_FMT_F32 = 9,
};
#define GGML_CUDA_AMP_FMT_COUNT 10
#define GGML_CUDA_AMP_I2F_BIAS 0x4B400000 // the bits of 1.5*2^23, see amp-mv-types.cuh

bool              ggml_cuda_amp_mv_on(int device);
ggml_cuda_amp_fmt ggml_cuda_amp_mv_fmt(ggml_type type, int64_t K);
size_t            ggml_cuda_amp_act_bytes(ggml_cuda_amp_fmt fmt, int64_t K);
int64_t           ggml_cuda_amp_mv_unit(ggml_type type); // the row lengths of this weight type are a multiple of
// Q4_1, Q5_0, Q5_1, and Q4_0 and Q8_0 rows of any number of 32 values. GGML_CUDA_AMP_N32: 1 one-token kernels (amp-n32-types.cuh), 2 prompts of experts
// (amp-mm2-kernel.cuh), 4 prompts of MXFP4 experts, with their biases if they have any, 7 all, default 0
bool              ggml_cuda_amp_n32_on(int part = 1);
// one matrix with the rows of gate and up. GGML_CUDA_AMP_HALVES: 1 one-token kernels, 2 prompts of experts, 3 both, default 0
bool              ggml_cuda_amp_halves_on(int part);
void              ggml_cuda_amp_n32_log(ggml_type type, int64_t K, const char * what); // once

// amp-act.cu: quantize n consecutive F32 rows, one activation of amp_act_bytes(fmt, K) per row; with norm: dst = x * rsqrt(mean(x^2) + eps) * mul
// is computed, stored and quantized in the same launch (fmt NONE: norm only)
bool ggml_cuda_amp_norm_fits(int64_t K, ggml_cuda_amp_fmt fmt); // row length the norm launch takes for this layout
void ggml_cuda_amp_quantize(const float * x, char * act, ggml_cuda_amp_fmt fmt, int64_t K, int64_t n, cudaStream_t stream);
void ggml_cuda_amp_norm_quantize(const float * x, const float * mul, float eps, float * dst, char * act, ggml_cuda_amp_fmt fmt,
                                 int64_t K, int64_t n, cudaStream_t stream);

// the activation of x in layout fmt for this graph eval: from the shared-quantize cache, else quantized now
// (local holds it when the cache cannot be used). pf: what the product behind it reads first
char * ggml_cuda_amp_act(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_cuda_amp_fmt fmt,
                         ggml_cuda_pool_alloc<char> & local, const ggml_cuda_amp_pf & pf = {});
// claim the cache buffer for x (the caller fills it), or nullptr when the cache cannot be used
char * ggml_cuda_amp_act_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_cuda_amp_fmt fmt);

// whether weight w times the one-column activation x takes this path on ctx's device
bool ggml_cuda_amp_mv_can(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x);

// one MUL_MAT, optionally with bias / GLU gate (fused); false: not taken, nothing launched
bool ggml_cuda_amp_mv_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion);

// Mat-vecs that read one activation, one launch per weight type. Every weight must pass amp_mv_can.
struct ggml_cuda_amp_rope {
    int             n_dims;       // head size, 0 = no member is rotated
    const int32_t * pos;
    const float *   freq_factors; // or nullptr
    float           freq_base, freq_scale, ext_factor, attn_factor, corr_low, corr_high;
};
struct ggml_cuda_amp_qkv_item {
    const ggml_tensor * w;
    const ggml_tensor * bias; // F32, one value per row, or nullptr
    const ggml_tensor * dst;  // F32 result row, or the SET_ROWS node (F16) when idx is set
    const ggml_tensor * idx;  // I64 row index of the SET_ROWS, or nullptr
    int                 rope; // 0 none, 1 GGML_ROPE_TYPE_NORMAL, 2 GGML_ROPE_TYPE_NEOX
    const ggml_tensor * gamma; // weights of an RMS norm over each head ahead of the rotation (needs one), or nullptr
    float               eps;
    int                 norm; // with gamma: 1 the launch applies the norm (cache rows), 2 dst holds rotated gamma*x and amp-attn, the only reader, applies 1/rms,
                              // 3 the launch applies the norm (F32 row)
    bool                hadamard; // heads of 128: the 128-point rotation of the SJ-KVaRN cache behind the rest; dst is a SET_ROWS node in F16 or Q8_0
    bool                f32 = false; // a Q8_0 weight whose product takes x itself (amp-qkv-f32.cu)
    bool                plain_norm = false; // an RMS norm over each head without weights, no rotation, stored in the cache
};
// scratch of one context, kept: a later launch reads it. sq: sums of the squares of each pair of rows (Q, then K), raw: Q and K ahead of 1/rms, K and V
// ahead of the Hadamard rotation, count: finished pairs per head of these, zero between launches
struct ggml_cuda_amp_qk_scratch {
    float *    sq;
    float *    raw;
    uint32_t * count;
};
static constexpr int GGML_CUDA_AMP_QK_ROWS  = 16384; // most rows of Q and K together
static constexpr int GGML_CUDA_AMP_QK_HEADS = 256;
ggml_cuda_amp_qk_scratch ggml_cuda_amp_qk_buffers(ggml_backend_cuda_context & ctx);
void ggml_cuda_amp_qk_free(const ggml_backend_cuda_context * ctx);
// amp-mv.cu: plain F32 results; amp-qkv.cu: also rotation and the F16 cache write
void ggml_cuda_amp_mv_group(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_cuda_amp_qkv_item * it, int n);

void ggml_cuda_amp_qkv(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_cuda_amp_qkv_item * it, int n, const ggml_cuda_amp_rope & rope);

// The type of a second set of matrices that shares the launch of it[first]: two K-quants read the same activation layout (files that pick a type
// per tensor, V of the K_M files). COUNT: none. done[k]: launched already. GGML_CUDA_AMP_GROUP_MIX=0: one launch per type
ggml_type ggml_cuda_amp_group_second(const ggml_cuda_amp_qkv_item * it, const bool * done, int first, int n);

// Whether one GLU launch takes this pair of weight types: equal types, or two K-quants (files that pick a type per tensor)
bool ggml_cuda_amp_glu_types(ggml_type up, ggml_type gate, ggml_glu_op glu_op);
