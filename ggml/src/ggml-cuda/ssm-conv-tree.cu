#include "ssm-conv-tree.cuh"
#include "ssm-conv-tree-dilated.cuh"
#include "ggml-tree1seq.h"
#include "unary.cuh"

#include <cstdint>

// TREE1SEQ N2 (kernel 4): parent-indexed short-conv for tree verify ubatches.
// One CTA of 128 threads handles 128 channels for one sequence; the first n_cols
// threads precompute the [n_cols][4] tap table in shared memory (1.25 KiB total,
// 0 local-memory spills, ~24-28 regs/thread on sm_86).
template <bool apply_silu>
static __global__ void ssm_conv_tree_k4_f32(
        const float   * __restrict__ src0,
        const float   * __restrict__ src1,
        const float   * __restrict__ bias,
        const int32_t * __restrict__ parent,
        float         * __restrict__ dst,
        const int64_t src0_s1,
        const int64_t src0_s2,
        const int64_t src1_s1,
        const int64_t dst_s1,
        const int64_t dst_s2,
        const int64_t nr,
        const int64_t n_t,
        const int32_t n_cols) {
    constexpr int d_conv = 4;
    constexpr int n_keep = d_conv - 1;

    __shared__ int32_t smem_parent[GGML_TREE1SEQ_MAX_COLS];
    __shared__ int32_t smem_taps[GGML_TREE1SEQ_MAX_COLS][d_conv];

    const int tid = (int) threadIdx.x;
    const int64_t t_tree0 = n_t - (int64_t) n_cols;

    if (tid < n_cols) {
        smem_parent[tid] = parent[tid];
    }
    __syncthreads();

    if (tid < n_cols) {
        const int32_t base = (int32_t) (n_keep + t_tree0);
        smem_taps[tid][3] = base + tid;
        int32_t cur   = tid;
        int32_t above = 0;
#pragma unroll
        for (int k = 1; k < d_conv; ++k) {
            if (cur >= 0) {
                const int32_t p = smem_parent[cur];
                cur = (p >= 0 && p < cur) ? p : -1;
            }
            if (cur >= 0) {
                smem_taps[tid][3 - k] = base + cur;
            } else {
                above++;
                smem_taps[tid][3 - k] = base - above;
            }
        }
    }
    __syncthreads();

    const int64_t ch = (int64_t) blockIdx.y * (int64_t) blockDim.x + (int64_t) tid;
    if (ch >= nr) {
        return;
    }

    const int64_t seq = (int64_t) blockIdx.x;
    const float * x_row = src0 + seq * src0_s2 + ch * src0_s1;
    float       * y_row = dst  + seq * dst_s2  + ch;

    float w0, w1, w2, w3;
    if (src1_s1 == 4 && (((uintptr_t) src1) & 15) == 0) {
        const float4 wv = *reinterpret_cast<const float4 *>(src1 + ch * 4);
        w0 = wv.x;
        w1 = wv.y;
        w2 = wv.z;
        w3 = wv.w;
    } else {
        const float * w_row = src1 + ch * src1_s1;
        w0 = w_row[0];
        w1 = w_row[1];
        w2 = w_row[2];
        w3 = w_row[3];
    }
    const float b = bias != nullptr ? bias[ch] : 0.0f;

    // Optional chain prefix before tree column 0
    for (int64_t t = 0; t < t_tree0; ++t) {
        float sumf = 0.0f;
        sumf += x_row[t + 0] * w0;
        sumf += x_row[t + 1] * w1;
        sumf += x_row[t + 2] * w2;
        sumf += x_row[t + 3] * w3;
        sumf += b;
        y_row[t * dst_s1] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }

    // Tree columns: parent-indexed 4-tap convolution (exact term-for-term order)
    for (int32_t c = 0; c < n_cols; ++c) {
        const int32_t t0 = smem_taps[c][0];
        const int32_t t1 = smem_taps[c][1];
        const int32_t t2 = smem_taps[c][2];
        const int32_t t3 = smem_taps[c][3];
        float sumf = 0.0f;
        sumf += x_row[t0] * w0;
        sumf += x_row[t1] * w1;
        sumf += x_row[t2] * w2;
        sumf += x_row[t3] * w3;
        sumf += b;
        y_row[(t_tree0 + (int64_t) c) * dst_s1] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// General d_conv fallback when nc != 4
template <bool apply_silu>
static __global__ void ssm_conv_tree_gen_f32(
        const float   * __restrict__ src0,
        const float   * __restrict__ src1,
        const float   * __restrict__ bias,
        const int32_t * __restrict__ parent,
        float         * __restrict__ dst,
        const int64_t src0_s1,
        const int64_t src0_s2,
        const int64_t src1_s1,
        const int64_t dst_s1,
        const int64_t dst_s2,
        const int32_t nc,
        const int64_t nr,
        const int64_t n_t,
        const int32_t n_cols) {
    __shared__ int32_t smem_parent[GGML_TREE1SEQ_MAX_COLS];
    const int tid = (int) threadIdx.x;
    if (tid < n_cols) {
        smem_parent[tid] = parent[tid];
    }
    __syncthreads();

    const int64_t ch = (int64_t) blockIdx.y * (int64_t) blockDim.x + (int64_t) tid;
    if (ch >= nr) {
        return;
    }

    const int64_t seq     = (int64_t) blockIdx.x;
    const int64_t t_tree0 = n_t - (int64_t) n_cols;
    const int32_t n_keep  = nc - 1;
    const float * x_row   = src0 + seq * src0_s2 + ch * src0_s1;
    const float * w_row   = src1 + ch * src1_s1;
    float       * y_row   = dst  + seq * dst_s2  + ch;
    const float   b       = bias != nullptr ? bias[ch] : 0.0f;

    for (int64_t t = 0; t < t_tree0; ++t) {
        float sumf = 0.0f;
        for (int32_t j = 0; j < nc; ++j) {
            sumf += x_row[t + j] * w_row[j];
        }
        sumf += b;
        y_row[t * dst_s1] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }

    const int32_t base = (int32_t) ((int64_t) n_keep + t_tree0);
    for (int32_t c = 0; c < n_cols; ++c) {
        // Accumulate from oldest tap j = 0 to newest tap j = nc - 1
        float sumf = 0.0f;
        for (int32_t j = 0; j < nc; ++j) {
            const int32_t hops = n_keep - j;
            int32_t cur   = c;
            int32_t above = 0;
            for (int32_t h = 0; h < hops; ++h) {
                if (cur >= 0) {
                    const int32_t p = smem_parent[cur];
                    cur = (p >= 0 && p < cur) ? p : -1;
                }
                if (cur < 0) {
                    above++;
                }
            }
            const int32_t tap = cur >= 0 ? (base + cur) : (base - above);
            sumf += x_row[tap] * w_row[j];
        }
        sumf += b;
        y_row[(t_tree0 + (int64_t) c) * dst_s1] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

void ggml_cuda_op_ssm_conv_tree(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * bias_add_node,
        ggml_tensor * silu_dst) {
    if (ggml_ssm_conv_get_tree_dilation(dst) > 1) {
        ggml_cuda_op_ssm_conv_tree_dilated(ctx, dst, bias_add_node, silu_dst);
        return;
    }
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * src1       = dst->src[1];
    const ggml_tensor * src_parent = ggml_ssm_conv_get_tree_parent(dst);
    GGML_ASSERT(src_parent != nullptr && src_parent->data != nullptr);
    GGML_ASSERT(src_parent->type == GGML_TYPE_I32 && ggml_is_contiguous(src_parent));

    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;
    GGML_ASSERT(!fuse_bias || fuse_silu);

    const ggml_tensor * bias = fuse_bias
        ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0])
        : nullptr;
    const ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc     = src1->ne[0];
    const int64_t nr     = src0->ne[1];
    const int64_t n_t    = out->ne[1];
    const int64_t n_s    = out->ne[2];
    const int32_t n_cols = (int32_t) src_parent->ne[0];

    GGML_ASSERT(nc >= 1 && nr >= 1 && n_t >= n_cols && n_s >= 1);
    GGML_ASSERT(n_cols >= 1 && n_cols <= GGML_TREE1SEQ_MAX_COLS);
    GGML_ASSERT(src0->ne[0] == nc - 1 + n_t);
    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && out->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));
    GGML_ASSERT(src0->nb[2] % sizeof(float) == 0 && src1->nb[1] % sizeof(float) == 0);
    GGML_ASSERT(out->nb[1] % sizeof(float) == 0 && out->nb[2] % sizeof(float) == 0);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias) == nr);
    }

    const float   * src0_d   = (const float *) src0->data;
    const float   * src1_d   = (const float *) src1->data;
    const float   * bias_d   = fuse_bias ? (const float *) bias->data : nullptr;
    const int32_t * parent_d = (const int32_t *) src_parent->data;
    float         * dst_d    = (float *) out->data;

    const int64_t src0_s1 = (int64_t) (src0->nb[1] / sizeof(float));
    const int64_t src0_s2 = (int64_t) (src0->nb[2] / sizeof(float));
    const int64_t src1_s1 = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t dst_s1  = (int64_t) (out->nb[1]  / sizeof(float));
    const int64_t dst_s2  = (int64_t) (out->nb[2]  / sizeof(float));

    const int threads = 128;
    const dim3 blocks((unsigned int) n_s, (unsigned int) ((nr + threads - 1) / threads), 1u);
    cudaStream_t stream = ctx.stream();

    if (nc == 4) {
        if (fuse_silu) {
            ssm_conv_tree_k4_f32<true><<<blocks, threads, 0, stream>>>(
                    src0_d, src1_d, bias_d, parent_d, dst_d,
                    src0_s1, src0_s2, src1_s1, dst_s1, dst_s2, nr, n_t, n_cols);
        } else {
            ssm_conv_tree_k4_f32<false><<<blocks, threads, 0, stream>>>(
                    src0_d, src1_d, bias_d, parent_d, dst_d,
                    src0_s1, src0_s2, src1_s1, dst_s1, dst_s2, nr, n_t, n_cols);
        }
    } else {
        if (fuse_silu) {
            ssm_conv_tree_gen_f32<true><<<blocks, threads, 0, stream>>>(
                    src0_d, src1_d, bias_d, parent_d, dst_d,
                    src0_s1, src0_s2, src1_s1, dst_s1, dst_s2, (int32_t) nc, nr, n_t, n_cols);
        } else {
            ssm_conv_tree_gen_f32<false><<<blocks, threads, 0, stream>>>(
                    src0_d, src1_d, bias_d, parent_d, dst_d,
                    src0_s1, src0_s2, src1_s1, dst_s1, dst_s2, (int32_t) nc, nr, n_t, n_cols);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
