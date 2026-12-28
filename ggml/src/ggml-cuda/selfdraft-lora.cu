// self-draft suffix LoRA and draft pick, see selfdraft-lora.cuh

#include "selfdraft-lora.cuh"

#include "ggml-impl.h"
#include "ggml-selfdraft.h"

#include <algorithm>
#include <climits>
#include <cstdint>

#define SELFDRAFT_CTA_THREADS 128
#define SELFDRAFT_CHUNK       512 // K range of one partial sum
#define SELFDRAFT_COLS_MAX    16  // draft rows per launch

struct __align__(8) selfdraft_half4 {
    __half2 lo;
    __half2 hi;
};

// L lanes sum one output over one K chunk for up to G activation rows. The outputs are numbered r = chunk*M + m.
// acc: Y += scale*sum, else Y = sum
template <int L, int G>
static __global__ void selfdraft_mul_mat_f16_small_n(
        const __half * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int M, const int K, const int n_cols, const int64_t ldx, const int64_t ldy, const int n_chunks,
        const bool acc, const float scale) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int sub  = lane % L;
    const int r    = (blockIdx.x*blockDim.x + threadIdx.x)/L;

    if (r >= M*n_chunks) {
        return;
    }

    const int chunk = r/M;
    const int m     = r - chunk*M;
    const int k0    = chunk*SELFDRAFT_CHUNK;
    const int k1    = n_chunks == 1 ? K : min(K, k0 + SELFDRAFT_CHUNK);

    const __half * w = W + (int64_t) m*K;

    float sum[G];
#pragma unroll
    for (int d = 0; d < G; ++d) {
        sum[d] = 0.0f;
    }

    for (int k = k0 + 4*sub; k < k1; k += 4*L) {
        const selfdraft_half4 h = *(const selfdraft_half4 *) (w + k);
        const float2 a = __half22float2(h.lo);
        const float2 b = __half22float2(h.hi);
#pragma unroll
        for (int d = 0; d < G; ++d) {
            if (d < n_cols) {
                const float4 x = *(const float4 *) (X + d*ldx + k);
                sum[d] = fmaf(a.x, x.x, sum[d]);
                sum[d] = fmaf(a.y, x.y, sum[d]);
                sum[d] = fmaf(b.x, x.z, sum[d]);
                sum[d] = fmaf(b.y, x.w, sum[d]);
            }
        }
    }

#pragma unroll
    for (int d = 0; d < G; ++d) {
        if (d < n_cols) {
            float s = sum[d];
#pragma unroll
            for (int off = L/2; off > 0; off /= 2) {
                s += __shfl_xor_sync(0xFFFFFFFF, s, off, WARP_SIZE);
            }
            if (sub == 0) {
                float * y = Y + d*ldy + r;
                *y = acc ? fmaf(scale, s, *y) : s;
            }
        }
    }
}

// sums the K chunks of one output in a fixed order
static __global__ void selfdraft_reduce_chunks(
        const float * __restrict__ P, float * __restrict__ Y, const int M, const int n_cols, const int64_t ldy, const int n_chunks,
        const bool acc, const float scale) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= M*n_cols) {
        return;
    }
    const int d = i/M;
    const int m = i - d*M;

    const float * p = P + (int64_t) d*M*n_chunks + m;
    float s = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        s += p[(int64_t) c*M];
    }
    float * y = Y + d*ldy + m;
    *y = acc ? fmaf(scale, s, *y) : s;
}

static __global__ void selfdraft_acc_suffix_f32(
        const float * __restrict__ x, float * __restrict__ y, const int nc, const int nr, const int64_t ldx, const int64_t ldy,
        const float scale) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nc*nr) {
        return;
    }
    const int r = i/nc;
    const int c = i - r*nc;
    float * p = y + r*ldy + c;
    *p = fmaf(scale, x[r*ldx + c], *p);
}

// floats as integers of the same order, -0 == +0, NaN = INT_MIN (below -inf). Integers survive -use_fast_math
static __device__ __forceinline__ int selfdraft_order_key(const float v) {
    int b = __float_as_int(v);
    if ((b & 0x7FFFFFFF) > 0x7F800000) {
        return INT_MIN;
    }
    if (b == INT_MIN) {
        b = 0;
    }
    return b ^ ((b >> 31) & 0x7FFFFFFF);
}

static __device__ __forceinline__ void selfdraft_take_better(int & key, int & id, const int key2, const int id2) {
    if (key2 > key || (key2 == key && id2 < id)) {
        key = key2;
        id  = id2;
    }
}

// one CTA per row
static __global__ void selfdraft_draft_argmax(const float * __restrict__ x, int32_t * __restrict__ dst, const int n, const int64_t ldx, const int skip) {
    constexpr int max_warps = 1024/WARP_SIZE;
    __shared__ int s_key[max_warps];
    __shared__ int s_id [max_warps];

    const float * row = x + blockIdx.x*ldx;

    int key = INT_MIN;
    int id  = INT_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int k = i == skip ? INT_MIN : selfdraft_order_key(row[i]);
        if (k > key) {
            key = k;
            id  = i;
        }
    }

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
#pragma unroll
    for (int off = WARP_SIZE/2; off > 0; off /= 2) {
        selfdraft_take_better(key, id, __shfl_xor_sync(0xFFFFFFFF, key, off, WARP_SIZE), __shfl_xor_sync(0xFFFFFFFF, id, off, WARP_SIZE));
    }
    if (lane == 0) {
        s_key[warp] = key;
        s_id [warp] = id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int n_warps = blockDim.x/WARP_SIZE;
        for (int w = 1; w < n_warps; ++w) {
            selfdraft_take_better(key, id, s_key[w], s_id[w]);
        }
        dst[blockIdx.x] = key == INT_MIN ? -1 : id;
    }
}

template <int L>
static void selfdraft_launch_gemm(
        const __half * W, const float * X, float * Y, int M, int K, int n_cols, int64_t ldx, int64_t ldy, int n_chunks,
        bool acc, float scale, cudaStream_t stream) {
    const int n_blocks = (int) (((int64_t) M*n_chunks*L + SELFDRAFT_CTA_THREADS - 1)/SELFDRAFT_CTA_THREADS);
    if (n_cols <= 4) {
        selfdraft_mul_mat_f16_small_n<L,  4><<<n_blocks, SELFDRAFT_CTA_THREADS, 0, stream>>>(W, X, Y, M, K, n_cols, ldx, ldy, n_chunks, acc, scale);
    } else if (n_cols <= 8) {
        selfdraft_mul_mat_f16_small_n<L,  8><<<n_blocks, SELFDRAFT_CTA_THREADS, 0, stream>>>(W, X, Y, M, K, n_cols, ldx, ldy, n_chunks, acc, scale);
    } else if (n_cols <= 12) {
        selfdraft_mul_mat_f16_small_n<L, 12><<<n_blocks, SELFDRAFT_CTA_THREADS, 0, stream>>>(W, X, Y, M, K, n_cols, ldx, ldy, n_chunks, acc, scale);
    } else {
        selfdraft_mul_mat_f16_small_n<L, 16><<<n_blocks, SELFDRAFT_CTA_THREADS, 0, stream>>>(W, X, Y, M, K, n_cols, ldx, ldy, n_chunks, acc, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool selfdraft_gemm_supported(const ggml_tensor * w, const ggml_tensor * x) {
    const int64_t K = w->ne[0];
    return w->type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_is_matrix(w) && ggml_is_matrix(x) &&
        x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && (uintptr_t) x->data % 16 == 0 && (uintptr_t) w->data % 8 == 0 &&
        K > 0 && K % 16 == 0 && K <= (1 << 20) && w->ne[1] <= (1 << 20) && x->ne[1] >= 1 && x->ne[1] <= 64;
}

// Y[d*ldy + m] = (or += scale*) sum_k W[m][k]*X[d][k]
static void selfdraft_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, float * Y, int64_t ldy, bool acc, float scale) {
    cudaStream_t   stream = ctx.stream();
    const __half * W      = (const __half *) w->data;
    const int      K      = (int) w->ne[0];
    const int      M      = (int) w->ne[1];
    const int64_t  ldx    = x->nb[1]/sizeof(float);

    for (int64_t d0 = 0; d0 < x->ne[1]; d0 += SELFDRAFT_COLS_MAX) {
        const int     n_cols = (int) std::min<int64_t>(x->ne[1] - d0, SELFDRAFT_COLS_MAX);
        const float * Xd     = (const float *) x->data + d0*ldx;
        float *       Yd     = Y + d0*ldy;

        if (K > 128 && K % 128 == 0) {
            const int n_chunks = (K + SELFDRAFT_CHUNK - 1)/SELFDRAFT_CHUNK;
            if (n_chunks == 1) {
                selfdraft_launch_gemm<32>(W, Xd, Yd, M, K, n_cols, ldx, ldy, 1, acc, scale, stream);
                continue;
            }
            ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) M*n_chunks*n_cols);
            selfdraft_launch_gemm<32>(W, Xd, part.get(), M, K, n_cols, ldx, (int64_t) M*n_chunks, n_chunks, false, 1.0f, stream);
            selfdraft_reduce_chunks<<<(M*n_cols + SELFDRAFT_CTA_THREADS - 1)/SELFDRAFT_CTA_THREADS, SELFDRAFT_CTA_THREADS, 0, stream>>>(
                    part.get(), Yd, M, n_cols, ldy, n_chunks, acc, scale);
            CUDA_CHECK(cudaGetLastError());
        } else if (K % 64 == 0 && M <= 1024) {
            selfdraft_launch_gemm<16>(W, Xd, Yd, M, K, n_cols, ldx, ldy, 1, acc, scale, stream);
        } else {
            selfdraft_launch_gemm<4>(W, Xd, Yd, M, K, n_cols, ldx, ldy, 1, acc, scale, stream);
        }
    }
}

static bool selfdraft_tagged(const ggml_tensor * t, uint32_t slot) {
    return ggml_get_op_params_i32(t, slot) == GGML_SELFDRAFT_TAG;
}

bool ggml_cuda_selfdraft_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!selfdraft_tagged(dst, GGML_SELFDRAFT_MM_TAG) || !selfdraft_gemm_supported(src0, src1) ||
            dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    selfdraft_gemm(ctx, src0, src1, (float *) dst->data, dst->nb[1]/sizeof(float), false, 1.0f);
    return true;
}

// the rows of an ACC node that src1 covers
static float * selfdraft_acc_rows(const ggml_tensor * dst, int64_t & ldy) {
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    GGML_ASSERT(a->data == dst->data && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_matrix(b) && b->nb[0] == sizeof(float) && ggml_nelements(b) <= INT_MAX);
    ldy = ggml_get_op_params_i32(dst, 0)/(int64_t) sizeof(float);
    return (float *) ((char *) dst->data + ggml_get_op_params_i32(dst, 3));
}

bool ggml_cuda_selfdraft_acc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!selfdraft_tagged(dst, GGML_SELFDRAFT_ACC_TAG)) {
        return false;
    }
    const ggml_tensor * b = dst->src[1];
    int64_t ldy = 0;
    float * y   = selfdraft_acc_rows(dst, ldy);
    const int nc = (int) b->ne[0];
    const int nr = (int) b->ne[1];
    selfdraft_acc_suffix_f32<<<(nc*nr + 255)/256, 256, 0, ctx.stream()>>>(
            (const float *) b->data, y, nc, nr, b->nb[1]/sizeof(float), ldy, ggml_get_op_params_f32(dst, GGML_SELFDRAFT_ACC_SCALE));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_selfdraft_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!selfdraft_tagged(dst, GGML_SELFDRAFT_ARGMAX_TAG)) {
        return false;
    }
    const ggml_tensor * x = dst->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32 && ggml_is_matrix(x) && x->nb[0] == sizeof(float) && x->ne[0] < INT_MAX - 1024);
    selfdraft_draft_argmax<<<(int) x->ne[1], 1024, 0, ctx.stream()>>>(
            (const float *) x->data, (int32_t *) dst->data, (int) x->ne[0], x->nb[1]/sizeof(float), ggml_get_op_params_i32(dst, GGML_SELFDRAFT_ARGMAX_SKIP));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int ggml_cuda_selfdraft_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || !selfdraft_tagged(cgraph->nodes[i], GGML_SELFDRAFT_MM_TAG) || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * mm  = cgraph->nodes[i];
    const ggml_tensor * acc = cgraph->nodes[i + 1];
    if (acc->op != GGML_OP_ACC || !selfdraft_tagged(acc, GGML_SELFDRAFT_ACC_TAG) || acc->src[1] != mm ||
            !ggml_node_has_n_uses(cgraph, i, 1) || !ctx.stream_context().concurrent_events.empty() ||
            !selfdraft_gemm_supported(mm->src[0], mm->src[1])) {
        return 0;
    }
    int64_t ldy = 0;
    float * y   = selfdraft_acc_rows(acc, ldy);
    selfdraft_gemm(ctx, mm->src[0], mm->src[1], y, ldy, true, ggml_get_op_params_f32(acc, GGML_SELFDRAFT_ACC_SCALE));
    return 1;
}
