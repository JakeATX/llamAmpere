// [UBKLD2] Batch-invariant small-M BF16 / Q8_0 x F32 matmul (GDN alpha / beta projections, [K, M <= 256] weights;
// BF16 in the 12 GB L0 file, Q8_0 in the 24 GB P76 file, where the generic route is MMQ with q8_1 activations and a
// stream-k split whose shape depends on the ubatch size).
//
// The generic route converts the activations to BF16 and calls cuBLAS. cuBLAS picks its algorithm (tile shape, split-K)
// from the problem shape, so the same token row gives a result that differs in the last bits between a 512-token and a
// 2048-token ubatch. Those last-bit differences are the first thing that differs between -ub 512 and -ub 2048 runs of the
// qwen35 hybrid models (node "alpha" of layer 0), and the int8 activation quantizers of the following matmuls turn them
// into whole quantization steps.
//
// This kernel computes every output y[t][m] = sum_k W[m][k] * x[t][k] with F32 activations. K is cut into S fixed segments
// (S = 8, 4 or 1, chosen from K alone); each segment is one F32 accumulator over its k in order, and the S partial sums are
// added in segment order. Nothing depends on N or on a row's position in the batch, so a token row gets the same bits at any
// batch size. Opt-in: GGML_CUDA_BF16_DET=1 (default off). GGML_CUDA_BF16_DET_MIN_N (default 9) is the smallest token count it
// takes; decode keeps its own routes. Planar Q8_0 (Q8P) weights are unpacked first at 9+ tokens and then come here too; at
// decode sizes they stay on the planar matvec. The opt-in WSTABLE grouped Q8_0 route keeps its path.

#include "bf16-det.cuh"

#include <cstdlib>
#include <cstdio>

static constexpr int BF16DET_TN      = 16;    // tokens per block
static constexpr int BF16DET_MB      = 64;    // weight rows per block
static constexpr int BF16DET_TK      = 128;   // K chunk staged in shared memory
static constexpr int BF16DET_THREADS = 256;
static constexpr int BF16DET_TPT     = BF16DET_TN*BF16DET_MB/BF16DET_THREADS;   // outputs per thread (4)

// weight element (m, k) as f32: BF16 directly, Q8_0 as d * q (exact in f32)
template <ggml_type WT>
static __device__ __forceinline__ float bf16det_w(const void * __restrict__ W, const int64_t m, const int K, const int k) {
    if constexpr (WT == GGML_TYPE_BF16) {
        return __bfloat162float(((const nv_bfloat16 *) W)[m*K + k]);
    } else {
        const block_q8_0 * b = (const block_q8_0 *) W + m*(K/QK8_0) + k/QK8_0;
        return __half2float(b->d) * (float) b->qs[k % QK8_0];
    }
}

template <ggml_type WT>
static __global__ void __launch_bounds__(BF16DET_THREADS) k_bf16_det_mm(
        const void * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int M, const int N, const int K, const int kseg, const int64_t sx, const int64_t sy) {
    // blockIdx.z = K segment [kb, ke): its partial sum goes to Y + z*N*M (row stride M) when gridDim.z > 1
    __shared__ float xs[BF16DET_TN][BF16DET_TK + 1];
    __shared__ float ws[BF16DET_MB][BF16DET_TK + 1];

    const int tid = threadIdx.x;
    const int t0  = blockIdx.x*BF16DET_TN;
    const int m0  = blockIdx.y*BF16DET_MB;
    const int ml  = tid % BF16DET_MB;          // weight row inside the block
    const int tq  = tid / BF16DET_MB;          // token phase: tokens tq, tq + 4, tq + 8, tq + 12

    float acc[BF16DET_TPT];
#pragma unroll
    for (int i = 0; i < BF16DET_TPT; ++i) {
        acc[i] = 0.0f;
    }

    const int kb = blockIdx.z*kseg;
    const int ke = min(K, kb + kseg);
    for (int k0 = kb; k0 < ke; k0 += BF16DET_TK) {
        const int kn = min(BF16DET_TK, ke - k0);
        for (int e = tid; e < BF16DET_TN*BF16DET_TK; e += BF16DET_THREADS) {
            const int r = e / BF16DET_TK;
            const int c = e % BF16DET_TK;
            const int t = t0 + r;
            xs[r][c] = (t < N && c < kn) ? X[(int64_t) t*sx + k0 + c] : 0.0f;
        }
        for (int e = tid; e < BF16DET_MB*BF16DET_TK; e += BF16DET_THREADS) {
            const int r = e / BF16DET_TK;
            const int c = e % BF16DET_TK;
            const int m = m0 + r;
            ws[r][c] = (m < M && c < kn) ? bf16det_w<WT>(W, m, K, k0 + c) : 0.0f;
        }
        __syncthreads();
        // fixed order over k: the padded tail adds exact zeros only past K, never inside it
        for (int c = 0; c < kn; ++c) {
            const float w = ws[ml][c];
#pragma unroll
            for (int i = 0; i < BF16DET_TPT; ++i) {
                acc[i] = fmaf(w, xs[tq + i*(BF16DET_THREADS/BF16DET_MB)][c], acc[i]);
            }
        }
        __syncthreads();
    }

    const int m = m0 + ml;
    if (m < M) {
#pragma unroll
        for (int i = 0; i < BF16DET_TPT; ++i) {
            const int t = t0 + tq + i*(BF16DET_THREADS/BF16DET_MB);
            if (t < N) {
                if (gridDim.z == 1) {
                    Y[(int64_t) t*sy + m] = acc[i];
                } else {
                    Y[((int64_t) blockIdx.z*N + t)*M + m] = acc[i];
                }
            }
        }
    }
}

// fixed-order sum of the K-segment partials: ((p0 + p1) + p2) + ...
static __global__ void k_bf16_det_reduce(const float * __restrict__ P, float * __restrict__ Y, const int M, const int N,
        const int S, const int64_t sy) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) N*M) {
        return;
    }
    const int t = (int) (i / M);
    const int m = (int) (i % M);
    float v = P[i];
    for (int z = 1; z < S; ++z) {
        v += P[(int64_t) z*N*M + i];
    }
    Y[(int64_t) t*sy + m] = v;
}

static int bf16_det_env(const char * name, int def) {
    const char * e = getenv(name);
    return e != nullptr ? atoi(e) : def;
}

bool ggml_cuda_bf16_det_enabled() {
    static const bool v = bf16_det_env("GGML_CUDA_BF16_DET", 0) != 0;
    return v;
}

bool ggml_cuda_bf16_det_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst) {
    static const int min_n = bf16_det_env("GGML_CUDA_BF16_DET_MIN_N", 9);
    if (!ggml_cuda_bf16_det_enabled()) {
        return false;
    }
    if ((src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_Q8_0) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q8_0 && src0->ne[0] % QK8_0 != 0) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (M < 1 || M > 256 || K < 1 || K > (1 << 20) || N < min_n || N > 65535*(int64_t) BF16DET_TN ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(src0) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    const int64_t sx = src1->nb[1]/sizeof(float);
    const int64_t sy = dst->nb[1]/sizeof(float);
    // K split into S fixed segments: S depends only on K (never on N), so every token row is summed in the same order at
    // any batch size; it gives the small-M products enough blocks to fill the GPU at 512-token ubatches.
    const int S    = K % (8*BF16DET_TK) == 0 ? 8 : (K % (4*BF16DET_TK) == 0 ? 4 : 1);
    const int kseg = (int) (K / S);
    const dim3 grid((unsigned) ((N + BF16DET_TN - 1)/BF16DET_TN), (unsigned) ((M + BF16DET_MB - 1)/BF16DET_MB), (unsigned) S);
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    float * out = (float *) dst->data;
    if (S > 1) {
        out = part.alloc((size_t) S*N*M);
    }
    if (src0->type == GGML_TYPE_BF16) {
        k_bf16_det_mm<GGML_TYPE_BF16><<<grid, BF16DET_THREADS, 0, ctx.stream()>>>(src0->data, (const float *) src1->data,
            out, (int) M, (int) N, (int) K, kseg, sx, sy);
    } else {
        k_bf16_det_mm<GGML_TYPE_Q8_0><<<grid, BF16DET_THREADS, 0, ctx.stream()>>>(src0->data, (const float *) src1->data,
            out, (int) M, (int) N, (int) K, kseg, sx, sy);
    }
    if (S > 1) {
        const int64_t n = N*M;
        k_bf16_det_reduce<<<(unsigned) ((n + 255)/256), 256, 0, ctx.stream()>>>(out, (float *) dst->data, (int) M, (int) N, S, sy);
    }
    CUDA_CHECK(cudaGetLastError());
    static bool printed = false;
    if (!printed) {
        printed = true;
        fprintf(stderr, "[bf16-det] ENGAGED first launch: %s M=%lld K=%lld N=%lld\n", src0->name, (long long) M,
                (long long) K, (long long) N);
    }
    return true;
}
