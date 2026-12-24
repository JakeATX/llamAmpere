#pragma once

#include "common.cuh"
#include "mmq.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

// One q8_1 element: the source float x[src] (src < 0: padding, 0) goes to flat destination index i_cont. Each warp
// holds whole 32-element blocks. Shared by quantize_q8_1 and kernels that quantize q8_1 in part of their grid.
template <bool swizzle_iq4>
static __device__ __forceinline__ void quantize_q8_1_elem(
        const float * GGML_CUDA_RESTRICT x, void * GGML_CUDA_RESTRICT vy, const int64_t i_cont, const int64_t src) {
    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    const float xi = src >= 0 ? x[src] : 0.0f;
    float amax = fabsf(xi);
    float sum = 0.0f;

    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    // fork: the direct MMQ kernel consumes K pairs from both nibble planes.
    if constexpr (swizzle_iq4) {
        y[ib].qs[2*(iqs % 16) + iqs/16] = q;
    } else {
        y[ib].qs[iqs] = q;
    }
    sum = warp_reduce_sum<QK8_1>((float) q);

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
}

// [MMQ_QSUM] MMQ q8_1 activation blocks (DS4 / D2S6 layouts: Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, Q2_K, IQ1_S) carry the sum of the
// QUANTIZED values, as upstream #31247 does, so the min/offset term matches the quantized activations the dot product uses
// (Qwen2.5-7B Q4_K_M at -ub 512: KLD vs the F16-weight model 0.020755 -> 0.019780, = upstream). Default on;
// GGML_CUDA_MMQ_QSUM=0 restores the old unquantized sum (bit-identical to v0.8.2.3 on those formats).
static inline bool ggml_cuda_mmq_qsum() {
    static const bool v = [] { const char * e = getenv("GGML_CUDA_MMQ_QSUM"); return e == nullptr || *e == '\0' || atoi(e) != 0; }();
    return v;
}

GGML_BACKEND_API void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream, bool swizzle_iq4 = false);

// src1 of the few-row MMQ in the layout of the MMA fragments. Per channel, 256 values and group of MMQ_FEW_NCOLS columns:
//   qs: int4[4][32], [j][lane] holds the B fragments of sub-blocks 2j and 2j+1 of lane (g, t): the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of column g.
//   ds: int4[4][4], [t][j] holds d (D4, float) or (d, sum/16) (DS4, half2; the sum is stored scaled by 2^-4) of the columns 2t and 2t+1 for sub-block 2j, then 2j+1.
// The column groups of a unit are adjacent, columns beyond ne1 are zero.
static constexpr int MMQ_FEW_NCOLS     = 8; // src1 columns per column group
static constexpr int MMQ_FEW_Q8_1_INT4 = 4*WARP_SIZE + 4*4; // int4 per 256 values and column group

void quantize_mmq_few_q8_1_cuda(
        const float * x, void * vy, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_fp4_cuda(const float *   x,
                             const int32_t * ids,
                             void *          vy,
                             float *         scale,
                             ggml_type       type_src0,
                             bool            use_aligned_float8,
                             int64_t         ne00,
                             int64_t         s01,
                             int64_t         s02,
                             int64_t         s03,
                             int64_t         ne0,
                             int64_t         ne1,
                             int64_t         ne2,
                             int64_t         ne3,
                             cudaStream_t    stream);

// quantize each token once and scatter the block to its compact rows (via the inverse map)
void quantize_scatter_mmq_fp4_cuda(const float *   x,
                                   const int32_t * ids_src1_inv,
                                   void *          vy,
                                   float *         scale,
                                   ggml_type       type_src0,
                                   bool            use_aligned_float8,
                                   int64_t         ne00,
                                   int64_t         stride_token,
                                   int64_t         ne0,
                                   int64_t         n_tokens,
                                   int64_t         nrows_dst,
                                   int             n_expert_used,
                                   cudaStream_t    stream);

void quantize_scatter_mmq_q8_1_cuda(const float *   x,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    cudaStream_t    stream);

// Block-128 Q8 activation quantizer for Ampere NVFP4 BP-1B (1 fp32 scale per 128 values, stored in block_q8_1_mmq).
void quantize_mmq_q8_1_d128_cuda(
        const float * x, const int32_t * ids, void * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_scatter_mmq_q8_1_d128_cuda(
        const float * x, const int32_t * ids_src1_inv, void * vy,
        int64_t ne00, int64_t stride_token, int64_t ne0,
        int64_t n_tokens, int64_t nrows_dst, int n_expert_used, cudaStream_t stream);

// BF16 activation converter for Ampere NVFP4 BP-1A bit-exact HMMA (block_bf16_mmq: 64 BF16 values + 16B pad).
void quantize_mmq_bf16_cuda(
        const float * x, const int32_t * ids, void * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_scatter_mmq_bf16_cuda(
        const float * x, const int32_t * ids_src1_inv, void * vy,
        int64_t ne00, int64_t stride_token, int64_t ne0,
        int64_t n_tokens, int64_t nrows_dst, int n_expert_used, cudaStream_t stream);
