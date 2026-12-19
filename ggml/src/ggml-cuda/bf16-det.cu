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
// The F32 kernel below computes every output y[t][m] = sum_k W[m][k] * x[t][k] with F32 activations. K is cut into S fixed
// segments (S = 8, 4 or 1, chosen from K alone; the tensor-core version further down rounds activations to BF16 and uses
// S = 8, 4, 2 or 1); each segment is one F32 accumulator over its k in order, and the S partial sums are
// added in segment order. Nothing depends on N or on a row's position in the batch, so a token row gets the same bits at any
// batch size. Default OFF (MERGESWEEP7 12-04: vs the f32-activation reference, P76 KLD 0.002607 on vs 0.002258 off, +0.000349,
// over the 0.0001 not-worse bar; L0 and AI2M10 better). GGML_CUDA_BF16_DET=1 / 2 / 3 / on / true / yes = the gated scope (tensor-core version
// below, Ampere+, GDN alpha / beta weights only); =9 / =8 = ungated expert scopes (every small-M BF16 / Q8_0 weight, tensor-core
// or this F32 CUDA-core kernel; never gated). See bf16_det_mode.
// GGML_CUDA_BF16_DET_MIN_N (default 9) is the smallest token count it takes; decode keeps its own routes. Planar Q8_0 (Q8P)
// weights are unpacked first at 9+ tokens and then come here too; at decode sizes they stay on the planar matvec. The
// opt-in WSTABLE grouped Q8_0 route keeps its path.

#include <string>
#include <cctype>
#include "bf16-det.cuh"
#include "q8p.cuh"

#include <cstdlib>
#include <cstdio>
#include <cstring>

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

// ---- tensor-core version (GGML_CUDA_BF16_DET=1/3/on: gated alpha/beta scope; =9: ungated every weight; Ampere+) ----
// Activations are rounded to BF16 (round to nearest even) as on the default cuBLAS route; BF16 weights are used as stored,
// Q8_0 weights enter the MMA as their int8 values (exact in BF16) and each 32-wide block sum is scaled by its f32 d.
// Every output (t, m) is one mma accumulator over its K segment in fixed k order; the MMA result of a (row, column) pair
// depends only on that token row, that weight row and the accumulator, so it does not change with N or the token's place.
static constexpr int BF16TC_TN      = 32;                 // tokens per block: 2 warps x 16
static constexpr int BF16TC_MB      = 64;                 // weight rows per block: 2 warps x 32 (4 n-tiles of 8)
static constexpr int BF16TC_TK      = 64;                 // K per shared-memory stage
static constexpr int BF16TC_THREADS = 128;
static constexpr int BF16TC_LD      = BF16TC_TK + 8;      // padded row stride (bf16): conflict-free fragment loads

static __device__ __forceinline__ void bf16tc_mma(float * c, const uint32_t a0, const uint32_t a1, const uint32_t a2,
        const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED(c); GGML_UNUSED(a0); GGML_UNUSED(a1); GGML_UNUSED(a2); GGML_UNUSED(a3); GGML_UNUSED(b0); GGML_UNUSED(b1);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type WT>
static __global__ void __launch_bounds__(BF16TC_THREADS) k_bf16_det_mma(
        const void * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
        const int M, const int N, const int K, const int kseg, const int64_t sx, const int64_t sy) {
#ifdef AMPERE_MMA_AVAILABLE
    __shared__ __align__(16) nv_bfloat16 xs[BF16TC_TN][BF16TC_LD];
    __shared__ __align__(16) nv_bfloat16 ws[BF16TC_MB][BF16TC_LD];
    __shared__ float ds[BF16TC_MB][BF16TC_TK/QK8_0];

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    const int wt   = (warp & 1)*16;    // warp's first token row in the block
    const int wm   = (warp >> 1)*32;   // warp's first weight row in the block
    const int t0   = blockIdx.x*BF16TC_TN;
    const int m0   = blockIdx.y*BF16TC_MB;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int kb = blockIdx.z*kseg;
    const int ke = kb + kseg;          // kseg is a multiple of BF16TC_TK and ke <= K (checked on the host)
    for (int k0 = kb; k0 < ke; k0 += BF16TC_TK) {
        for (int e = tid; e < BF16TC_TN*BF16TC_TK/2; e += BF16TC_THREADS) {
            const int r = e / (BF16TC_TK/2);
            const int c = 2*(e % (BF16TC_TK/2));
            const int t = t0 + r;
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (t < N) {
                const float * x = X + (int64_t) t*sx + k0 + c;   // scalar loads: no alignment condition on the activations
                v0 = x[0];
                v1 = x[1];
            }
            *(nv_bfloat162 *) &xs[r][c] = __floats2bfloat162_rn(v0, v1);
        }
        if constexpr (WT == GGML_TYPE_BF16) {
            for (int e = tid; e < BF16TC_MB*BF16TC_TK/2; e += BF16TC_THREADS) {
                const int r = e / (BF16TC_TK/2);
                const int c = 2*(e % (BF16TC_TK/2));
                const int m = m0 + r;
                *(uint32_t *) &ws[r][c] = m < M ? *(const uint32_t *) ((const nv_bfloat16 *) W + (int64_t) m*K + k0 + c) : 0u;
            }
        } else {
            for (int e = tid; e < BF16TC_MB*BF16TC_TK; e += BF16TC_THREADS) {
                const int r = e / BF16TC_TK;
                const int c = e % BF16TC_TK;
                const int m = m0 + r;
                float q = 0.0f;
                if (m < M) {
                    q = (float) ((const block_q8_0 *) W)[(int64_t) m*(K/QK8_0) + (k0 + c)/QK8_0].qs[c % QK8_0];
                }
                ws[r][c] = __float2bfloat16(q);
            }
            for (int e = tid; e < BF16TC_MB*(BF16TC_TK/QK8_0); e += BF16TC_THREADS) {
                const int r = e / (BF16TC_TK/QK8_0);
                const int j = e % (BF16TC_TK/QK8_0);
                const int m = m0 + r;
                ds[r][j] = m < M ? __half2float(((const block_q8_0 *) W)[(int64_t) m*(K/QK8_0) + k0/QK8_0 + j].d) : 0.0f;
            }
        }
        __syncthreads();

        if constexpr (WT == GGML_TYPE_BF16) {
#pragma unroll
            for (int kk = 0; kk < BF16TC_TK; kk += 16) {
                const uint32_t a0 = *(const uint32_t *) &xs[wt + g    ][kk + 2*q];
                const uint32_t a1 = *(const uint32_t *) &xs[wt + g + 8][kk + 2*q];
                const uint32_t a2 = *(const uint32_t *) &xs[wt + g    ][kk + 2*q + 8];
                const uint32_t a3 = *(const uint32_t *) &xs[wt + g + 8][kk + 2*q + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t b0 = *(const uint32_t *) &ws[wm + nt*8 + g][kk + 2*q];
                    const uint32_t b1 = *(const uint32_t *) &ws[wm + nt*8 + g][kk + 2*q + 8];
                    bf16tc_mma(acc[nt], a0, a1, a2, a3, b0, b1);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < BF16TC_TK/QK8_0; ++j) {
                float tmp[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    tmp[nt][0] = tmp[nt][1] = tmp[nt][2] = tmp[nt][3] = 0.0f;
                }
#pragma unroll
                for (int kk = j*QK8_0; kk < (j + 1)*QK8_0; kk += 16) {
                    const uint32_t a0 = *(const uint32_t *) &xs[wt + g    ][kk + 2*q];
                    const uint32_t a1 = *(const uint32_t *) &xs[wt + g + 8][kk + 2*q];
                    const uint32_t a2 = *(const uint32_t *) &xs[wt + g    ][kk + 2*q + 8];
                    const uint32_t a3 = *(const uint32_t *) &xs[wt + g + 8][kk + 2*q + 8];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const uint32_t b0 = *(const uint32_t *) &ws[wm + nt*8 + g][kk + 2*q];
                        const uint32_t b1 = *(const uint32_t *) &ws[wm + nt*8 + g][kk + 2*q + 8];
                        bf16tc_mma(tmp[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float d0 = ds[wm + nt*8 + 2*q    ][j];
                    const float d1 = ds[wm + nt*8 + 2*q + 1][j];
                    acc[nt][0] = fmaf(d0, tmp[nt][0], acc[nt][0]);
                    acc[nt][1] = fmaf(d1, tmp[nt][1], acc[nt][1]);
                    acc[nt][2] = fmaf(d0, tmp[nt][2], acc[nt][2]);
                    acc[nt][3] = fmaf(d1, tmp[nt][3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // accumulator layout of m16n8: c0, c1 = (row g, cols 2q, 2q+1), c2, c3 = (row g + 8, same cols); rows = tokens, cols = weight rows
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = t0 + wt + g + (i >> 1)*8;
            const int m = m0 + wm + nt*8 + 2*q + (i & 1);
            if (t < N && m < M) {
                if (gridDim.z == 1) {
                    Y[(int64_t) t*sy + m] = acc[nt][i];
                } else {
                    Y[((int64_t) blockIdx.z*N + t)*M + m] = acc[nt][i];
                }
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(X); GGML_UNUSED(Y); GGML_UNUSED(M); GGML_UNUSED(N); GGML_UNUSED(K); GGML_UNUSED(kseg);
    GGML_UNUSED(sx); GGML_UNUSED(sy);
    NO_DEVICE_CODE;
#endif
}

static int bf16_det_env(const char * name, int def) {
    const char * e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def;
    }
    std::string v = e;
    for (char & c : v) { c = (char) std::tolower((unsigned char) c); }
    if (v == "off" || v == "false" || v == "no") {
        return 0;
    }
    return atoi(e);
}

// GGML_CUDA_BF16_DET values (COORD 12-04: no plain value may reach an ungated scope):
//   unset / 0 / off / false / no = off (default since MERGESWEEP7, see the header)
//   1 / 2 / 3 / on / true / yes  = the gated scope: tensor-core kernel for the GDN alpha / beta weights only, Ampere+ only
//                                  (UBKLD2 12-03: ub 512/2048/4096 bit-identical, prefill within 0.3%)
//   9 = EXPERT, UNGATED: tensor-core kernel for every small-M BF16 / Q8_0 weight (F32 kernel before Ampere); never gated
//   8 = EXPERT, UNGATED: F32 CUDA-core kernel for every small-M BF16 / Q8_0 weight; never gated
//   anything else = off, with a warning.
// Internal modes: 0 off, 3 gated, 9 / 8 ungated as above.
static int bf16_det_mode() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_BF16_DET");
        std::string w = e ? e : "";
        for (char & c : w) { c = (char) std::tolower((unsigned char) c); }
        if (w.empty() || w == "0" || w == "off" || w == "false" || w == "no") {
            return 0;
        }
        if (w == "1" || w == "2" || w == "3" || w == "on" || w == "true" || w == "yes") {
            return 3;
        }
        if (w == "9" || w == "8") {
            GGML_LOG_WARN("[BF16-DET] GGML_CUDA_BF16_DET=%s: UNGATED expert scope (every small-M BF16 / Q8_0 weight%s)\n",
                    e, w == "8" ? ", F32 CUDA-core kernel" : "");
            return w == "9" ? 9 : 8;
        }
        GGML_LOG_WARN("[BF16-DET] ignoring invalid GGML_CUDA_BF16_DET='%s' (expected 0/off or 1/3/on; 9/8 = ungated expert scopes): off\n", e);
        return 0;
    }();
    return v;
}

bool ggml_cuda_bf16_det_enabled() {
    return bf16_det_mode() != 0;
}

bool ggml_cuda_bf16_det_takes(const ggml_tensor * w) {
    if (!ggml_cuda_bf16_det_enabled() || w == nullptr || w->ne[1] > 256 ||
            !(w->type == GGML_TYPE_BF16 || (w->type == GGML_TYPE_Q8_0 && !ggml_cuda_q8p_touches(w)))) {
        return false;
    }
    if (bf16_det_mode() == 3) {
        // gated scope: the gated GDN gate projections (ssm_alpha, ssm_beta, and the fused ssm_beta_alpha of the same
        // family), and only where the tensor-core kernel runs (the F32 kernel costs 2.6-7.6% prefill)
        if (strstr(w->name, "ssm_alpha") == nullptr && strstr(w->name, "ssm_beta") == nullptr) {
            return false;
        }
        return ampere_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    }
    return true;
}

bool ggml_cuda_bf16_det_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst) {
    static const int min_n = bf16_det_env("GGML_CUDA_BF16_DET_MIN_N", 9);
    if (!ggml_cuda_bf16_det_takes(src0) || ggml_cuda_q8p_touches(src1) || ggml_cuda_q8p_touches(dst)) {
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
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // the choice depends only on the mode, the device and the weight shape (never on N or on activation addresses), so one
    // product always takes the same kernel at every batch size; BF16 weight rows are read as bf16 pairs (K even, tensor data
    // is at least 32-byte aligned)
    const bool tc = bf16_det_mode() != 8 && ampere_mma_available(cc) && K % BF16TC_TK == 0;
    if (tc) {
        // fixed K segments: the count depends on K only (8, 4, 2 or 1 stages of BF16TC_TK each)
        const int S    = K % (8*BF16TC_TK) == 0 ? 8 : (K % (4*BF16TC_TK) == 0 ? 4 : (K % (2*BF16TC_TK) == 0 ? 2 : 1));
        const int kseg = (int) (K / S);
        const dim3 grid((unsigned) ((N + BF16TC_TN - 1)/BF16TC_TN), (unsigned) ((M + BF16TC_MB - 1)/BF16TC_MB), (unsigned) S);
        ggml_cuda_pool_alloc<float> part(ctx.pool());
        float * out = (float *) dst->data;
        if (S > 1) {
            out = part.alloc((size_t) S*N*M);
        }
        if (src0->type == GGML_TYPE_BF16) {
            k_bf16_det_mma<GGML_TYPE_BF16><<<grid, BF16TC_THREADS, 0, ctx.stream()>>>(src0->data, (const float *) src1->data,
                out, (int) M, (int) N, (int) K, kseg, sx, sy);
        } else {
            k_bf16_det_mma<GGML_TYPE_Q8_0><<<grid, BF16TC_THREADS, 0, ctx.stream()>>>(src0->data, (const float *) src1->data,
                out, (int) M, (int) N, (int) K, kseg, sx, sy);
        }
        if (S > 1) {
            const int64_t n = N*M;
            k_bf16_det_reduce<<<(unsigned) ((n + 255)/256), 256, 0, ctx.stream()>>>(out, (float *) dst->data, (int) M, (int) N, S, sy);
        }
        CUDA_CHECK(cudaGetLastError());
        static bool printed_tc = false;
        if (!printed_tc) {
            printed_tc = true;
            fprintf(stderr, "[bf16-det] ENGAGED first launch (tensor core): %s M=%lld K=%lld N=%lld S=%d\n", src0->name,
                    (long long) M, (long long) K, (long long) N, S);
        }
        return true;
    }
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
