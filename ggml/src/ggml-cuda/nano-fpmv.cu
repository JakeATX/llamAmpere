// [NANO-FPMV] Dedicated Ampere+ FP32/BF16 matvec kernels for Mistral 5 Nano decode/verify shapes (N = 1..4).
#include "nano-fpmv.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>

int64_t ggml_cuda_nano_fpmv_count = 0;

namespace {

struct nano_fpmv_cfg {
    bool enabled  = false;
    int  force_r  = 0;
    int  force_nt = 0;
    int  force_rw = 0;
};

static const nano_fpmv_cfg & nano_fpmv_get_cfg() {
    static const nano_fpmv_cfg cfg = [] {
        nano_fpmv_cfg c;
        const char * e = getenv("GGML_CUDA_NANO_FPMV");
        c.enabled = e != nullptr && atoi(e) != 0;
        if (const char * r = getenv("GGML_CUDA_NANO_FPMV_R")) {
            const int v = atoi(r);
            c.force_r = (v == 1 || v == 2 || v == 4) ? v : 0;
        }
        if (const char * nt = getenv("GGML_CUDA_NANO_FPMV_NT")) {
            const int v = atoi(nt);
            c.force_nt = (v == 128 || v == 256) ? v : 0;
        }
        if (const char * rw = getenv("GGML_CUDA_NANO_FPMV_RW")) {
            const int v = atoi(rw);
            c.force_rw = (v == 1 || v == 2 || v == 4) ? v : 0;
        }
        return c;
    }();
    return cfg;
}

static void nano_fpmv_log_once() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        const auto & c = nano_fpmv_get_cfg();
        GGML_LOG_INFO("[NANO-FPMV] engaged (GGML_CUDA_NANO_FPMV=1): dedicated FP32/BF16 matvec for K=3072/768, N=1..4 (force_r=%d force_nt=%d force_rw=%d)\n",
                c.force_r, c.force_nt, c.force_rw);
    }
}

static inline bool nano_fpmv_aligned16(const void * p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Exact IEEE-754 BF16 -> FP32 widening via 16-bit shift/mask (zero FP pipe latency) + 4x FMA.
static __device__ __forceinline__ void fpmv_bf16_u2_fma(
        float & acc, const uint32_t wx, const uint32_t wy, const float4 y) {
    acc = fmaf(__uint_as_float(wx << 16),          y.x, acc);
    acc = fmaf(__uint_as_float(wx & 0xFFFF0000u),  y.y, acc);
    acc = fmaf(__uint_as_float(wy << 16),          y.z, acc);
    acc = fmaf(__uint_as_float(wy & 0xFFFF0000u),  y.w, acc);
}

static __device__ __forceinline__ void fpmv_bf16_u4_fma(
        float & acc, const uint4 w, const float4 y0, const float4 y1) {
    fpmv_bf16_u2_fma(acc, w.x, w.y, y0);
    fpmv_bf16_u2_fma(acc, w.z, w.w, y1);
}

static __device__ __forceinline__ void fpmv_f32_f4_fma(
        float & acc, const float4 w, const float4 y) {
    acc = fmaf(w.x, y.x, acc);
    acc = fmaf(w.y, y.y, acc);
    acc = fmaf(w.z, y.z, acc);
    acc = fmaf(w.w, y.w, acc);
}

// ============================================================================
// Kernel 1: BF16 weights, K = 3072 (384 uint4 chunks/row), N = 1..4, NT = 128
// 3 constant-trip steps per thread (c = tid, tid+128, tid+256), 1 barrier.
// ============================================================================
template <int N, int R>
static __global__ void __launch_bounds__(128, R == 4 ? 5 : 8) k_nano_fpmv_bf16_k3072(
        const uint4 * __restrict__ x4,
        const float4 * __restrict__ y4,
        float * __restrict__ dst,
        const int nrows,
        const int64_t stride_row_u4,
        const int64_t stride_col_y4,
        const int64_t stride_col_dst) {
    constexpr int NT    = 128;
    constexpr int NW    = NT / 32;
    constexpr int STEPS = 3; // 3072 / 8 / 128

    ggml_cuda_pdl_sync();

    const int row0 = blockIdx.x * R;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[R][N];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    if constexpr (R == 1) {
        const uint4 * xr = x4 + int64_t(row0) * stride_row_u4;
        // Hoist all 3 weight LDG.E.128 loads before the first FMA to maximize DRAM MLP.
        uint4 w[STEPS];
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            w[s] = __ldg(xr + tid + s * NT);
        }
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const int c2 = (tid + s * NT) * 2;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 y0 = __ldg(y4 + int64_t(j) * stride_col_y4 + c2);
                const float4 y1 = __ldg(y4 + int64_t(j) * stride_col_y4 + c2 + 1);
                fpmv_bf16_u4_fma(acc[0][j], w[s], y0, y1);
            }
        }
    } else {
        const int max_row = nrows - 1;
#pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            const int c  = tid + s * NT;
            const int c2 = c * 2;
            uint4 w[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = row0 + r;
                const int rc = rr < nrows ? rr : max_row;
                w[r] = __ldg(x4 + int64_t(rc) * stride_row_u4 + c);
            }
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 y0 = __ldg(y4 + int64_t(j) * stride_col_y4 + c2);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    fpmv_bf16_u2_fma(acc[r][j], w[r].x, w[r].y, y0);
                }
                const float4 y1 = __ldg(y4 + int64_t(j) * stride_col_y4 + c2 + 1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    fpmv_bf16_u2_fma(acc[r][j], w[r].z, w[r].w, y1);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], off, 32);
            }
        }
    }

    __shared__ float smem[NW][R * N];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                smem[warp][r * N + j] = acc[r][j];
            }
        }
    }
    __syncthreads();

    if (tid < R * N) {
        const int r = tid / N;
        const int j = tid % N;
        float sum = smem[0][tid];
#pragma unroll
        for (int k = 1; k < NW; ++k) {
            sum += smem[k][tid];
        }
        if (row0 + r < nrows) {
            dst[int64_t(j) * stride_col_dst + row0 + r] = sum;
        }
    }
}

// ============================================================================
// Kernel 2: F32 weights, K = 3072 (768 float4 chunks/row), N = 1..4, NT = 128 or 256
// NT=256: 3 constant-trip float4 steps; NT=128: 6 constant-trip float4 steps.
// 100% coalesced 128-bit LDG for both weights and activations, 1 barrier.
// ============================================================================
template <int N, int R, int NT>
static __global__ void __launch_bounds__(NT, NT == 256 ? 4 : 8) k_nano_fpmv_f32_k3072(
        const float4 * __restrict__ x4,
        const float4 * __restrict__ y4,
        float * __restrict__ dst,
        const int nrows,
        const int64_t stride_row_f4,
        const int64_t stride_col_y4,
        const int64_t stride_col_dst) {
    constexpr int NW    = NT / 32;
    constexpr int STEPS = 768 / NT; // 3 for NT=256, 6 for NT=128

    ggml_cuda_pdl_sync();

    const int row0 = blockIdx.x * R;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[R][N];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    if constexpr (R == 1 && STEPS == 3) {
        const float4 * xr = x4 + int64_t(row0) * stride_row_f4;
        float4 w[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            w[s] = __ldg(xr + tid + s * NT);
        }
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int c = tid + s * NT;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 yv = __ldg(y4 + int64_t(j) * stride_col_y4 + c);
                fpmv_f32_f4_fma(acc[0][j], w[s], yv);
            }
        }
    } else {
        int r_clamped[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = row0 + r;
            r_clamped[r] = rr < nrows ? rr : (nrows - 1);
        }

#pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            const int c = tid + s * NT;
            float4 w[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                w[r] = __ldg(x4 + int64_t(r_clamped[r]) * stride_row_f4 + c);
            }
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 yv = __ldg(y4 + int64_t(j) * stride_col_y4 + c);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    fpmv_f32_f4_fma(acc[r][j], w[r], yv);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], off, 32);
            }
        }
    }

    __shared__ float smem[NW][R * N];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                smem[warp][r * N + j] = acc[r][j];
            }
        }
    }
    __syncthreads();

    if (tid < R * N) {
        const int r = tid / N;
        const int j = tid % N;
        float sum = smem[0][tid];
#pragma unroll
        for (int k = 1; k < NW; ++k) {
            sum += smem[k][tid];
        }
        if (row0 + r < nrows) {
            dst[int64_t(j) * stride_col_dst + row0 + r] = sum;
        }
    }
}

// ============================================================================
// Kernel 3: BF16 weights, K = 768 (96 uint4 chunks/row = 32 * 3), N = 1..4
// Zero-SMEM, zero-barrier warp-per-row: each 32-lane warp owns RW consecutive rows.
// ============================================================================
template <int N, int RW, int NW>
static __global__ void __launch_bounds__(NW * 32, RW == 4 ? 4 : ((RW == 2 && N == 4) ? 6 : 8)) k_nano_fpmv_bf16_k768(
        const uint4 * __restrict__ x4,
        const float4 * __restrict__ y4,
        float * __restrict__ dst,
        const int nrows,
        const int64_t stride_row_u4,
        const int64_t stride_col_y4,
        const int64_t stride_col_dst) {
    constexpr int STEPS = 3; // 768 / 8 / 32

    ggml_cuda_pdl_sync();

    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + (threadIdx.x >> 5)) * RW;
    if (row0 >= nrows) {
        return;
    }

    float acc[RW][N];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    const float4 * y4_lane = y4 + lane * 2;

    if constexpr (RW == 1) {
        const uint4 * xr = x4 + int64_t(row0) * stride_row_u4 + lane;
        uint4 w[STEPS];
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            w[s] = __ldg(xr + s * 32);
        }
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const float4 * ys = y4_lane + s * 64;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 y0 = __ldg(ys + int64_t(j) * stride_col_y4);
                const float4 y1 = __ldg(ys + int64_t(j) * stride_col_y4 + 1);
                fpmv_bf16_u4_fma(acc[0][j], w[s], y0, y1);
            }
        }
    } else {
        const int max_row = nrows - 1;
        const uint4 * x4_lane = x4 + lane;
#pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            uint4 w[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int rr = row0 + r;
                const int rc = rr < nrows ? rr : max_row;
                w[r] = __ldg(x4_lane + int64_t(rc) * stride_row_u4 + s * 32);
            }
            const float4 * ys = y4_lane + s * 64;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 * yj = ys + int64_t(j) * stride_col_y4;
                const float4 y0 = __ldg(yj);
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    fpmv_bf16_u2_fma(acc[r][j], w[r].x, w[r].y, y0);
                }
                const float4 y1 = __ldg(yj + 1);
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    fpmv_bf16_u2_fma(acc[r][j], w[r].z, w[r].w, y1);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], off, 32);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < nrows) {
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    dst[int64_t(j) * stride_col_dst + row0 + r] = acc[r][j];
                }
            }
        }
    }
}

template <int N>
static void launch_bf16_k3072_r(
        int R, const uint4 * x4, const float4 * y4, float * dst,
        int nrows, int64_t s_row4, int64_t s_y4, int64_t s_dst, cudaStream_t stream) {
    const dim3 grid((unsigned int) ((nrows + R - 1) / R), 1, 1);
    const dim3 block(128, 1, 1);
    switch (R) {
        case 1: k_nano_fpmv_bf16_k3072<N, 1><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        case 2: k_nano_fpmv_bf16_k3072<N, 2><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        case 4: k_nano_fpmv_bf16_k3072<N, 4><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        default: GGML_ABORT("nano-fpmv bf16_k3072: unsupported R=%d", R);
    }
}

template <int N, int NT>
static void launch_f32_k3072_r(
        int R, const float4 * x4, const float4 * y4, float * dst,
        int nrows, int64_t s_row4, int64_t s_y4, int64_t s_dst, cudaStream_t stream) {
    const dim3 grid((unsigned int) ((nrows + R - 1) / R), 1, 1);
    const dim3 block((unsigned int) NT, 1, 1);
    switch (R) {
        case 1: k_nano_fpmv_f32_k3072<N, 1, NT><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        case 2: k_nano_fpmv_f32_k3072<N, 2, NT><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        case 4: k_nano_fpmv_f32_k3072<N, 4, NT><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        default: GGML_ABORT("nano-fpmv f32_k3072: unsupported R=%d", R);
    }
}

template <int N>
static void launch_bf16_k768_rw(
        int RW, const uint4 * x4, const float4 * y4, float * dst,
        int nrows, int64_t s_row4, int64_t s_y4, int64_t s_dst, cudaStream_t stream) {
    constexpr int NW = 4;
    const int rows_per_cta = NW * RW;
    const dim3 grid((unsigned int) ((nrows + rows_per_cta - 1) / rows_per_cta), 1, 1);
    const dim3 block(NW * 32, 1, 1);
    switch (RW) {
        case 1: k_nano_fpmv_bf16_k768<N, 1, NW><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        case 2: k_nano_fpmv_bf16_k768<N, 2, NW><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        case 4: k_nano_fpmv_bf16_k768<N, 4, NW><<<grid, block, 0, stream>>>(x4, y4, dst, nrows, s_row4, s_y4, s_dst); break;
        default: GGML_ABORT("nano-fpmv bf16_k768: unsupported RW=%d", RW);
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

bool ggml_cuda_nano_fpmv_enabled() {
    return nano_fpmv_get_cfg().enabled;
}

bool ggml_cuda_nano_fpmv_wants(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#else
    if (!nano_fpmv_get_cfg().enabled) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_type t0 = src0->type;
    if (t0 != GGML_TYPE_BF16 && t0 != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (M < 1 || M > INT32_MAX || N < 1 || N > 4) {
        return false;
    }
    if (t0 == GGML_TYPE_BF16) {
        if (K != 3072 && K != 768) {
            return false;
        }
    } else { // GGML_TYPE_F32
        if (K != 3072) {
            return false;
        }
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return false;
    }
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) {
        return false;
    }
    const size_t ts0 = ggml_type_size(t0);
    if (src0->nb[0] != ts0 || (src0->nb[1] & 15u) != 0u || !nano_fpmv_aligned16(src0->data)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] & 15u) != 0u || !nano_fpmv_aligned16(src1->data)) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0u) {
        return false;
    }
    return true;
#endif
}

void ggml_cuda_nano_fpmv_launch_bf16_k3072(
        const nv_bfloat16 * x, const float * y, float * dst,
        int nrows, int ncols_dst,
        int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst,
        cudaStream_t stream, int force_r) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(x, y, dst, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, stream, force_r);
    GGML_ABORT("nano-fpmv: unsupported backend");
#else
    // Policy depends only on M (independent of N) so outputs are bit-identical across N = 1..4:
    //   M >= 512 (ffn_latent_down M=768, indexer.attn_q_b M=512): R=2 -> 384 / 256 CTAs (3.0-4.6 CTAs/SM, 2x activation reuse)
    //   M <  512 (attn_k/v M=256, indexer.attn_k M=128, ssm_beta M=72, ssm_alpha M=24): R=1 -> full SM fan-out + hoisted 3x LDG.E.128
    const int R = (force_r == 1 || force_r == 2 || force_r == 4) ? force_r : (nrows >= 512 ? 2 : 1);
    const uint4 *  x4 = (const uint4 *) x;
    const float4 * y4 = (const float4 *) y;
    const int64_t s_row4 = stride_row / 8;
    const int64_t s_y4   = stride_col_y / 4;
    switch (ncols_dst) {
        case 1: launch_bf16_k3072_r<1>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        case 2: launch_bf16_k3072_r<2>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        case 3: launch_bf16_k3072_r<3>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        case 4: launch_bf16_k3072_r<4>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        default: GGML_ABORT("nano-fpmv bf16_k3072: unsupported N=%d", ncols_dst);
    }
#endif
}

void ggml_cuda_nano_fpmv_launch_f32_k3072(
        const float * x, const float * y, float * dst,
        int nrows, int ncols_dst,
        int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst,
        cudaStream_t stream, int force_r, int force_nt) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(x, y, dst, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, stream, force_r, force_nt);
    GGML_ABORT("nano-fpmv: unsupported backend");
#else
    // Policy depends only on M (independent of N) so outputs are bit-identical across N = 1..4:
    //   M >= 256 (ffn_gate_inp M=512): R=2, NT=256 -> 256 CTAs (3.05 CTAs/SM, 24 warps/SM, 3 float4 steps, 2x activation reuse)
    //   M <  256 (indexer.proj M=4):   R=1, NT=256 -> 4 CTAs, hoisted 3x float4 loads, single barrier
    const int R  = (force_r == 1 || force_r == 2 || force_r == 4) ? force_r : (nrows >= 256 ? 2 : 1);
    const int NT = (force_nt == 128 || force_nt == 256) ? force_nt : 256;
    const float4 * x4 = (const float4 *) x;
    const float4 * y4 = (const float4 *) y;
    const int64_t s_row4 = stride_row / 4;
    const int64_t s_y4   = stride_col_y / 4;
    if (NT == 128) {
        switch (ncols_dst) {
            case 1: launch_f32_k3072_r<1, 128>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            case 2: launch_f32_k3072_r<2, 128>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            case 3: launch_f32_k3072_r<3, 128>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            case 4: launch_f32_k3072_r<4, 128>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            default: GGML_ABORT("nano-fpmv f32_k3072: unsupported N=%d", ncols_dst);
        }
    } else {
        switch (ncols_dst) {
            case 1: launch_f32_k3072_r<1, 256>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            case 2: launch_f32_k3072_r<2, 256>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            case 3: launch_f32_k3072_r<3, 256>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            case 4: launch_f32_k3072_r<4, 256>(R, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
            default: GGML_ABORT("nano-fpmv f32_k3072: unsupported N=%d", ncols_dst);
        }
    }
#endif
}

void ggml_cuda_nano_fpmv_launch_bf16_k768(
        const nv_bfloat16 * x, const float * y, float * dst,
        int nrows, int ncols_dst,
        int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst,
        cudaStream_t stream, int force_rw) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(x, y, dst, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, stream, force_rw);
    GGML_ABORT("nano-fpmv: unsupported backend");
#else
    // Policy depends only on M (independent of N) so outputs are bit-identical across N = 1..4:
    //   M >= 512 (ffn_latent_up M=3072): RW=2, NW=4 -> 8 rows/CTA, 384 CTAs (4.57 CTAs/SM, 0 smem, 0 barriers)
    //   M <  512:                        RW=1, NW=4 -> 4 rows/CTA, hoisted 3x uint4 loads
    const int RW = (force_rw == 1 || force_rw == 2 || force_rw == 4) ? force_rw : (nrows >= 512 ? 2 : 1);
    const uint4 *  x4 = (const uint4 *) x;
    const float4 * y4 = (const float4 *) y;
    const int64_t s_row4 = stride_row / 8;
    const int64_t s_y4   = stride_col_y / 4;
    switch (ncols_dst) {
        case 1: launch_bf16_k768_rw<1>(RW, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        case 2: launch_bf16_k768_rw<2>(RW, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        case 3: launch_bf16_k768_rw<3>(RW, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        case 4: launch_bf16_k768_rw<4>(RW, x4, y4, dst, nrows, s_row4, s_y4, stride_col_dst, stream); break;
        default: GGML_ABORT("nano-fpmv bf16_k768: unsupported N=%d", ncols_dst);
    }
#endif
}

void ggml_cuda_nano_fpmv_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    nano_fpmv_log_once();
    const auto & cfg = nano_fpmv_get_cfg();

    const int     nrows          = (int) src0->ne[1];
    const int     ncols_dst      = (int) src1->ne[1];
    const int64_t stride_row     = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t stride_col_y   = src1->nb[1] / sizeof(float);
    const int64_t stride_col_dst = dst->nb[1]  / sizeof(float);
    const float * y              = (const float *) src1->data;
    float *       d              = (float *) dst->data;
    cudaStream_t  stream         = ctx.stream();

    if (src0->type == GGML_TYPE_BF16) {
        const nv_bfloat16 * x = (const nv_bfloat16 *) src0->data;
        if (src0->ne[0] == 3072) {
            ggml_cuda_nano_fpmv_launch_bf16_k3072(x, y, d, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, stream, cfg.force_r);
        } else {
            GGML_ASSERT(src0->ne[0] == 768);
            ggml_cuda_nano_fpmv_launch_bf16_k768(x, y, d, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, stream, cfg.force_rw);
        }
    } else {
        GGML_ASSERT(src0->type == GGML_TYPE_F32 && src0->ne[0] == 3072);
        ggml_cuda_nano_fpmv_launch_f32_k3072((const float *) src0->data, y, d, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst, stream, cfg.force_r, cfg.force_nt);
    }

    CUDA_CHECK(cudaGetLastError());
    ++ggml_cuda_nano_fpmv_count;
}
