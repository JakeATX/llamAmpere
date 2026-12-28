#include "lsa-idx-q4-dot.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>

static constexpr int LSA_IDX_Q4_ROWS   = 256;
static constexpr int LSA_IDX_Q4_ROW_W  = 2*sizeof(block_q4_0)/sizeof(uint32_t); // 9 words, odd stride keeps smem conflict-free
static constexpr int LSA_IDX_Q4_Y_W    = 2*sizeof(block_q8_1)/sizeof(uint32_t); // 18 words per column

static_assert(sizeof(block_q4_0) == 18 && sizeof(block_q8_1) == 36, "unexpected block layout");

// Row words: [d0 | q0 b0..b1] [q0 b2..b5] ... [q0 b14..b15 | d1] [q1 b0..b3] ... [q1 b12..b15]
template <int ncols>
static __global__ void __launch_bounds__(LSA_IDX_Q4_ROWS, 1) k_lsa_idx_q4_dot(
        const uint32_t * __restrict__ vx, const uint32_t * __restrict__ vy, float * __restrict__ dst,
        const int nrows, const int stride_col_y_w, const int stride_col_dst) {
    __shared__ uint32_t xs[LSA_IDX_Q4_ROWS*LSA_IDX_Q4_ROW_W];
    __shared__ uint32_t ys[ncols*LSA_IDX_Q4_Y_W];

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x*LSA_IDX_Q4_ROWS;
    const int nr   = min(LSA_IDX_Q4_ROWS, nrows - row0);

    if (tid < ncols*LSA_IDX_Q4_Y_W) {
        const int c = tid / LSA_IDX_Q4_Y_W;
        ys[tid] = vy[c*stride_col_y_w + tid % LSA_IDX_Q4_Y_W];
    }
    const uint32_t * src = vx + (size_t) row0*LSA_IDX_Q4_ROW_W;
    for (int w = tid; w < nr*LSA_IDX_Q4_ROW_W; w += LSA_IDX_Q4_ROWS) {
        xs[w] = src[w];
    }
    __syncthreads();

    if (tid >= nr) {
        return;
    }

    const uint32_t * r = xs + tid*LSA_IDX_Q4_ROW_W;
    int q0[4];
    int q1[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        q0[k] = __byte_perm(r[k], r[k + 1], 0x5432);
        q1[k] = r[5 + k];
    }
    const float d0 = __half2float(__ushort_as_half((unsigned short) (r[0] & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half((unsigned short) (r[4] >> 16)));

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        const uint32_t * yb = ys + j*LSA_IDX_Q4_Y_W;
        float t[4];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t * y = yb + b*(LSA_IDX_Q4_Y_W/2);
            const half2 ds = *(const half2 *) y;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int iqs = VDR_Q4_0_Q8_1_MMVQ*h;
                int v[VDR_Q4_0_Q8_1_MMVQ];
                int u[2*VDR_Q4_0_Q8_1_MMVQ];
#pragma unroll
                for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
                    v[i]     = b == 0 ? q0[iqs + i] : q1[iqs + i];
                    u[2*i+0] = (int) y[1 + iqs + i];
                    u[2*i+1] = (int) y[1 + iqs + i + QI4_0];
                }
                // mul_mat_vec_q: lane 2*b + h holds 0.0f + dot, its warp reduction adds (t0 + t2) + (t1 + t3)
                t[2*b + h] = 0.0f + vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMVQ>(v, u, b == 0 ? d0 : d1, ds);
            }
        }
        dst[j*stride_col_dst + row0 + tid] = (t[0] + t[2]) + (t[1] + t[3]);
    }
}

bool ggml_cuda_lsa_idx_q4_dot_try(
        const ggml_tensor * src0, const void * src1_q8_1, float * dst,
        int64_t ncols_dst, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_LSA_IDX_Q4_FAST");
        return env && atoi(env) != 0;
    }();
    if (!enabled) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_0 || src0->ne[0] != 64 || src0->nb[1] != 2*sizeof(block_q4_0) ||
            src0->ne[1] < 4096 || src0->ne[1] > INT_MAX / LSA_IDX_Q4_ROW_W ||
            ncols_dst < 1 || ncols_dst > 8 || stride_col_dst > INT_MAX / 8 || stride_col_y > INT_MAX / 64 ||
            ((uintptr_t) src0->data | (uintptr_t) src1_q8_1) % sizeof(uint32_t) != 0) {
        return false;
    }
    const int nrows = (int) src0->ne[1];

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("LSA_IDX_Q4 ENGAGED: Q4_0 K=64 %s rows=%d ncols=%d\n", src0->name, nrows, (int) ncols_dst);
    }

    const dim3 grid((nrows + LSA_IDX_Q4_ROWS - 1) / LSA_IDX_Q4_ROWS);
    const uint32_t * vx = (const uint32_t *) src0->data;
    const uint32_t * vy = (const uint32_t *) src1_q8_1;
    const int sy = (int) stride_col_y*(int) (sizeof(block_q8_1)/sizeof(uint32_t));
    const int sd = (int) stride_col_dst;
    switch (ncols_dst) {
        case 1: k_lsa_idx_q4_dot<1><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        case 2: k_lsa_idx_q4_dot<2><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        case 3: k_lsa_idx_q4_dot<3><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        case 4: k_lsa_idx_q4_dot<4><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        case 5: k_lsa_idx_q4_dot<5><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        case 6: k_lsa_idx_q4_dot<6><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        case 7: k_lsa_idx_q4_dot<7><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        case 8: k_lsa_idx_q4_dot<8><<<grid, LSA_IDX_Q4_ROWS, 0, stream>>>(vx, vy, dst, nrows, sy, sd); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
