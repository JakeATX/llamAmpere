// [SMALLGEMV] Constant-trip-count K=2048 small GEMV kernels for decode/verify T <= 4 (GGML_CUDA_SMALLGEMV=1, default off).
//
// Targets on Qwen4 (n_embd = 2048, 256-expert router + 1-row shared-expert gate):
//   1. small_gemv_mmvf_k2048<WType, T>: bit-identical to mul_mat_vec_f<WType, float, T, 256, false, false> at K = 2048.
//      Hoists all 4 weight loads and all 4*T activation loads into registers before the FMA chain, removes 2 of 3
//      __syncthreads() barriers and 4D/fastdiv setup, and keeps exact ggml_cuda_mad + warp_reduce_sum<32> order.
//   2. small_gemv_frows_k2048<WType, T>: bit-identical to frows_kernel<WType, T, R=4, NT=128> at K = 2048.
//      Uses 1 row per CTA (grid = nrows: 256 CTAs vs 64 CTAs on 84 SMs) with compile-time 4-step trip count and all
//      weight + activation loads issued before the FMA chain. Keeps exact V=4, NT=128 fmaf + butterfly + 4-warp order.
//   3. small_shexp_gate_k2048<T>: bit-identical to shexp_gate_kernel at K = 2048, T <= 4.
//      Reads the 2048-element gate weight once across all T tokens per CTA, uses compile-time 8-step trip count, and
//      overlaps the x/other epilogue loads with the dot product before the single __syncthreads().

#include "small-gemv.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace {

std::atomic<int64_t> g_small_gemv_router_count{0};
std::atomic<int64_t> g_small_gemv_shexp_count{0};

struct small_gemv_cfg {
    bool enabled        = false;
    bool bf16_f32_order = false;
    int  frows_nt       = 0;
};

static const small_gemv_cfg & small_gemv_get_cfg() {
    static const small_gemv_cfg cfg = [] {
        small_gemv_cfg c;
        const char * on = getenv("GGML_CUDA_SMALLGEMV");
        c.enabled = on != nullptr && atoi(on) != 0;
        const char * order = getenv("GGML_CUDA_FROWS_BF16_F32_ORDER");
        c.bf16_f32_order = order != nullptr && atoi(order) != 0;
        if (const char * nt = getenv("GGML_CUDA_FROWS_NT")) {
            const int v = atoi(nt);
            c.frows_nt = (v == 128 || v == 256) ? v : 0;
        }
        return c;
    }();
    return cfg;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int SG_K        = 2048;
static constexpr int SG_MAX_ROWS = 512;
static constexpr int SG_MAX_T    = 4;

static void small_gemv_log_once() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[SMALLGEMV] router/shexp-gate K=2048 T<=4\n");
    }
}

static bool small_gemv_aligned(const void * p, size_t a) {
    return (reinterpret_cast<uintptr_t>(p) % a) == 0;
}

// Pair loaders for mul_mat_vec_f-order kernel (V = 2, NT = 256, Q = 4).
template <typename WType> struct sg_pair_io;

template <> struct sg_pair_io<uint16_t> {
    using load_t = uint32_t;
    static __device__ __forceinline__ void unpack(const uint32_t v, float & w0, float & w1) {
        w0 = __uint_as_float(v << 16);
        w1 = __uint_as_float(v & 0xFFFF0000u);
    }
};

template <> struct sg_pair_io<float> {
    using load_t = float2;
    static __device__ __forceinline__ void unpack(const float2 v, float & w0, float & w1) {
        w0 = v.x;
        w1 = v.y;
    }
};

// Quad loaders for frows-order kernel (V = 4, NT = 128, S = 4).
template <typename WType> struct sg_quad_io;

template <> struct sg_quad_io<uint16_t> {
    using load_t = uint2;
    static __device__ __forceinline__ void unpack(const uint2 v, float (&w)[4]) {
        w[0] = __uint_as_float(v.x << 16);
        w[1] = __uint_as_float(v.x & 0xFFFF0000u);
        w[2] = __uint_as_float(v.y << 16);
        w[3] = __uint_as_float(v.y & 0xFFFF0000u);
    }
};

template <> struct sg_quad_io<float> {
    using load_t = uint4;
    static __device__ __forceinline__ void unpack(const uint4 v, float (&w)[4]) {
        w[0] = __uint_as_float(v.x);
        w[1] = __uint_as_float(v.y);
        w[2] = __uint_as_float(v.z);
        w[3] = __uint_as_float(v.w);
    }
};

// Kernel 1: constant-trip K=2048 replacement for mul_mat_vec_f<WType, float, T, 256, false, false>.
// Exact per-output arithmetic: col2 = tid + 256*q (q=0..3), ggml_cuda_mad(even) then ggml_cuda_mad(odd),
// warp_reduce_sum<32>, single barrier into smem[T][32] (slots 8..31 zero), warp-0 warp_reduce_sum<32>.
template <typename WType, int T>
static __global__ void __launch_bounds__(256, 2) small_gemv_mmvf_k2048(
        const WType * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int64_t stride_row, const int64_t stride_col_y2, const int64_t stride_col_dst) {
    using IO     = sg_pair_io<WType>;
    using load_t = typename IO::load_t;

    ggml_cuda_pdl_sync();

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const load_t * x2 = (const load_t *) (x + int64_t(row) * stride_row);
    const float2 * y2 = (const float2 *) y;

    // Issue all 4 weight pair loads and all 4*T activation pair loads before any FMA.
    load_t wv[4];
    float2 yv[4][T];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        wv[q] = __ldg(x2 + tid + q * 256);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            yv[q][j] = __ldg(y2 + int64_t(j) * stride_col_y2 + tid + q * 256);
        }
    }

    float sumf[T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        sumf[j] = 0.0f;
    }

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float w0, w1;
        IO::unpack(wv[q], w0, w1);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            ggml_cuda_mad(sumf[j], w0, yv[q][j].x);
            ggml_cuda_mad(sumf[j], w1, yv[q][j].y);
        }
    }

    ggml_cuda_pdl_lc();

    __shared__ float smem[T][32];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        sumf[j] = warp_reduce_sum<32>(sumf[j]);
        if (lane == 0) {
            smem[j][warp] = sumf[j];
        } else if (warp == 0 && lane >= 8) {
            smem[j][lane] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < 32) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            sumf[j] = warp_reduce_sum<32>(smem[j][tid]);
        }
        if (tid == 0) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                dst[int64_t(j) * stride_col_dst + row] = sumf[j];
            }
        }
    }
}

// Kernel 2: constant-trip K=2048 replacement for frows_kernel<WType, T, R=4, NT=128> (T = 2..4).
// Uses 1 row per CTA (grid = nrows) so 256 rows fill all 84 SMs in 1 wave (12-16 warps/SM vs 4 warps/SM)
// and 1-row shapes avoid 4x redundant compute. Keeps exact NT=128, V=4 fmaf + butterfly + 4-warp sum order.
template <typename WType, int T>
static __global__ void __launch_bounds__(128, 4) small_gemv_frows_k2048(
        const WType * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int64_t stride_row, const int64_t stride_col_y4, const int64_t stride_col_dst) {
    using IO     = sg_quad_io<WType>;
    using load_t = typename IO::load_t;

    ggml_cuda_pdl_sync();

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const load_t * xr = (const load_t *) (x + int64_t(row) * stride_row);
    const float4 * y4 = (const float4 *) y;

    // Issue all 4 weight quad loads and all 4*T activation quad loads before the FMA chain.
    load_t wv[4];
    float4 yv[4][T];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        wv[s] = __ldg(xr + tid + s * 128);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            yv[s][j] = __ldg(y4 + int64_t(j) * stride_col_y4 + tid + s * 128);
        }
    }

    float acc[T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        acc[j] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float wf[4];
        IO::unpack(wv[s], wf);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            acc[j] = fmaf(wf[0], yv[s][j].x, acc[j]);
            acc[j] = fmaf(wf[1], yv[s][j].y, acc[j]);
            acc[j] = fmaf(wf[2], yv[s][j].z, acc[j]);
            acc[j] = fmaf(wf[3], yv[s][j].w, acc[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < T; ++j) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[j] += __shfl_xor_sync(0xFFFFFFFFu, acc[j], off, 32);
        }
    }

    __shared__ float part[4][T];
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            part[warp][j] = acc[j];
        }
    }
    __syncthreads();

    if (tid < T) {
        float sum = part[0][tid];
        sum += part[1][tid];
        sum += part[2][tid];
        sum += part[3][tid];
        dst[int64_t(tid) * stride_col_dst + row] = sum;
    }
}

// Kernel 3: constant-trip K=2048 multi-token replacement for shexp_gate_kernel (T = 1..4).
// Each CTA handles 512 output elements across all T tokens (grid = (ceil(E/512), 1)), reading w once for all T
// columns and issuing all w, y, x, and other loads before the dot-product FMA chain and single __syncthreads().
// Note: dst may alias x or other (in-place add), so x/other/dst are not __restrict__ and x/other use plain loads
// strictly before any store to dst.
template <int T>
static __global__ void __launch_bounds__(256, 2) small_shexp_gate_k2048(
        const float * __restrict__ w, const float * __restrict__ y, const int64_t s_y,
        const float * x, const int64_t s_x, const float * other, const int64_t s_o,
        float * dst, const int64_t s_d, const int E) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i0   = blockIdx.x * 512 + tid;
    const int i1   = i0 + 256;
    const bool ok0 = i0 < E;
    const bool ok1 = i1 < E;

    // Hoist all 8 weight loads (shared across all T tokens), all 8*T activation loads, and x/other epilogue loads.
    float wv[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        wv[q] = __ldg(w + tid + q * 256);
    }

    float yv[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float * yt = y + int64_t(t) * s_y;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            yv[t][q] = __ldg(yt + tid + q * 256);
        }
    }

    float xv0[T], ov0[T], xv1[T], ov1[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        xv0[t] = ok0 ? x[int64_t(t) * s_x + i0]     : 0.0f;
        ov0[t] = ok0 ? other[int64_t(t) * s_o + i0] : 0.0f;
        xv1[t] = ok1 ? x[int64_t(t) * s_x + i1]     : 0.0f;
        ov1[t] = ok1 ? other[int64_t(t) * s_o + i1] : 0.0f;
    }

    __shared__ float buf[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            s += wv[q] * yv[t][q];
        }
        s = warp_reduce_sum<32>(s);
        if (lane == 0) {
            buf[t][warp] = s;
        }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
#pragma unroll
        for (int w_idx = 0; w_idx < 8; ++w_idx) {
            s += buf[t][w_idx];
        }
        const float sg = 1.0f / (1.0f + expf(-s));
        if (ok0) {
            dst[int64_t(t) * s_d + i0] = __fadd_rn(ov0[t], __fmul_rn(xv0[t], sg));
        }
        if (ok1) {
            dst[int64_t(t) * s_d + i1] = __fadd_rn(ov1[t], __fmul_rn(xv1[t], sg));
        }
    }
}

template <typename WType>
static void launch_small_gemv_mmvf_k2048(
        const WType * x, const float * y, float * dst,
        const int nrows, const int ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y2, const int64_t stride_col_dst,
        cudaStream_t stream) {
    const dim3 grid((unsigned int) nrows, 1, 1);
    const dim3 block(256, 1, 1);
    switch (ncols_dst) {
        case 1: small_gemv_mmvf_k2048<WType, 1><<<grid, block, 0, stream>>>(x, y, dst, stride_row, stride_col_y2, stride_col_dst); break;
        case 2: small_gemv_mmvf_k2048<WType, 2><<<grid, block, 0, stream>>>(x, y, dst, stride_row, stride_col_y2, stride_col_dst); break;
        case 3: small_gemv_mmvf_k2048<WType, 3><<<grid, block, 0, stream>>>(x, y, dst, stride_row, stride_col_y2, stride_col_dst); break;
        case 4: small_gemv_mmvf_k2048<WType, 4><<<grid, block, 0, stream>>>(x, y, dst, stride_row, stride_col_y2, stride_col_dst); break;
        default: GGML_ABORT("small-gemv mmvf: unsupported T=%d", ncols_dst);
    }
}

template <typename WType>
static void launch_small_gemv_frows_k2048(
        const WType * x, const float * y, float * dst,
        const int nrows, const int ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y4, const int64_t stride_col_dst,
        cudaStream_t stream) {
    const dim3 grid((unsigned int) nrows, 1, 1);
    const dim3 block(128, 1, 1);
    switch (ncols_dst) {
        case 2: small_gemv_frows_k2048<WType, 2><<<grid, block, 0, stream>>>(x, y, dst, stride_row, stride_col_y4, stride_col_dst); break;
        case 3: small_gemv_frows_k2048<WType, 3><<<grid, block, 0, stream>>>(x, y, dst, stride_row, stride_col_y4, stride_col_dst); break;
        case 4: small_gemv_frows_k2048<WType, 4><<<grid, block, 0, stream>>>(x, y, dst, stride_row, stride_col_y4, stride_col_dst); break;
        default: GGML_ABORT("small-gemv frows: unsupported T=%d", ncols_dst);
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

bool ggml_cuda_small_gemv_try_frows(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const small_gemv_cfg & cfg = small_gemv_get_cfg();
    if (!cfg.enabled) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32 || cfg.frows_nt == 256) {
        return false;
    }
    if (src0->ne[0] != SG_K || src1->ne[0] != SG_K || src0->ne[1] < 1 || src0->ne[1] > SG_MAX_ROWS) {
        return false;
    }
    const int64_t T = src1->ne[1];
    if (T < 2 || T > SG_MAX_T) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] || dst->ne[1] != T) {
        return false;
    }
    const bool is_bf16_f32_order = src0->type == GGML_TYPE_BF16 && cfg.bf16_f32_order &&
            ggml_get_op_params_i32(dst, 0) == GGML_PREC_F32;
    const bool is_f32 = src0->type == GGML_TYPE_F32;
    if (!is_bf16_f32_order && !is_f32) {
        return false;
    }
    const size_t ts = ggml_type_size(src0->type);
    if (src0->nb[0] != ts || src0->nb[1] % 16 != 0 || !small_gemv_aligned(src0->data, 16)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || !small_gemv_aligned(src1->data, 16)) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const int     nrows          = (int) src0->ne[1];
    const int64_t stride_row     = (int64_t) (src0->nb[1] / ts);
    const int64_t stride_col_y4  = (int64_t) (src1->nb[1] / (4 * sizeof(float)));
    const int64_t stride_col_dst = (int64_t) (dst->nb[1] / sizeof(float));
    const float * y              = (const float *) src1->data;
    float *       d              = (float *) dst->data;
    cudaStream_t  stream         = ctx.stream();

    small_gemv_log_once();
    if (is_bf16_f32_order) {
        launch_small_gemv_frows_k2048<uint16_t>((const uint16_t *) src0->data, y, d, nrows, (int) T,
                stride_row, stride_col_y4, stride_col_dst, stream);
    } else {
        launch_small_gemv_frows_k2048<float>((const float *) src0->data, y, d, nrows, (int) T,
                stride_row, stride_col_y4, stride_col_dst, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    g_small_gemv_router_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}

bool ggml_cuda_small_gemv_try_mmvf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const small_gemv_cfg & cfg = small_gemv_get_cfg();
    if (!cfg.enabled) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] != SG_K || src1->ne[0] != SG_K || src0->ne[1] < 1 || src0->ne[1] > SG_MAX_ROWS) {
        return false;
    }
    const int64_t T = src1->ne[1];
    if (T < 1 || T > SG_MAX_T) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (dst->ne[0] != src0->ne[1] || dst->ne[1] != T) {
        return false;
    }
    const size_t ts = ggml_type_size(src0->type);
    if (src0->nb[0] != ts || src0->nb[1] % (2 * ts) != 0 || !small_gemv_aligned(src0->data, 2 * ts)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % (2 * sizeof(float)) != 0 || !small_gemv_aligned(src1->data, 2 * sizeof(float))) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const int     nrows          = (int) src0->ne[1];
    const int64_t stride_row     = (int64_t) (src0->nb[1] / ts);
    const int64_t stride_col_y2  = (int64_t) (src1->nb[1] / (2 * sizeof(float)));
    const int64_t stride_col_dst = (int64_t) (dst->nb[1] / sizeof(float));
    const float * y              = (const float *) src1->data;
    float *       d              = (float *) dst->data;
    cudaStream_t  stream         = ctx.stream();

    small_gemv_log_once();
    if (src0->type == GGML_TYPE_BF16) {
        launch_small_gemv_mmvf_k2048<uint16_t>((const uint16_t *) src0->data, y, d, nrows, (int) T,
                stride_row, stride_col_y2, stride_col_dst, stream);
    } else {
        launch_small_gemv_mmvf_k2048<float>((const float *) src0->data, y, d, nrows, (int) T,
                stride_row, stride_col_y2, stride_col_dst, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    g_small_gemv_router_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}

bool ggml_cuda_small_gemv_try_shexp_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * y,
        const ggml_tensor * x, const ggml_tensor * other, ggml_tensor * dst) {
    const small_gemv_cfg & cfg = small_gemv_get_cfg();
    if (!cfg.enabled) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }
    if (w->ne[0] != SG_K || y->ne[0] != SG_K) {
        return false;
    }
    if (y->nb[1] % sizeof(float) != 0 || x->nb[1] % sizeof(float) != 0 ||
            other->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    const int64_t T = y->ne[1];
    if (T < 1 || T > SG_MAX_T) {
        return false;
    }
    const int     E      = (int) x->ne[0];
    const int64_t s_y    = (int64_t) (y->nb[1] / sizeof(float));
    const int64_t s_x    = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t s_o    = (int64_t) (other->nb[1] / sizeof(float));
    const int64_t s_d    = (int64_t) (dst->nb[1] / sizeof(float));
    const dim3    grid((unsigned int) ((E + 511) / 512), 1, 1);
    const dim3    block(256, 1, 1);
    cudaStream_t  stream = ctx.stream();

    small_gemv_log_once();
    switch ((int) T) {
        case 1:
            small_shexp_gate_k2048<1><<<grid, block, 0, stream>>>(
                (const float *) w->data, (const float *) y->data, s_y,
                (const float *) x->data, s_x, (const float *) other->data, s_o,
                (float *) dst->data, s_d, E);
            break;
        case 2:
            small_shexp_gate_k2048<2><<<grid, block, 0, stream>>>(
                (const float *) w->data, (const float *) y->data, s_y,
                (const float *) x->data, s_x, (const float *) other->data, s_o,
                (float *) dst->data, s_d, E);
            break;
        case 3:
            small_shexp_gate_k2048<3><<<grid, block, 0, stream>>>(
                (const float *) w->data, (const float *) y->data, s_y,
                (const float *) x->data, s_x, (const float *) other->data, s_o,
                (float *) dst->data, s_d, E);
            break;
        case 4:
            small_shexp_gate_k2048<4><<<grid, block, 0, stream>>>(
                (const float *) w->data, (const float *) y->data, s_y,
                (const float *) x->data, s_x, (const float *) other->data, s_o,
                (float *) dst->data, s_d, E);
            break;
        default:
            return false;
    }
    CUDA_CHECK(cudaGetLastError());
    g_small_gemv_shexp_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, w, y, x, other, dst);
    return false;
#endif
}

int64_t ggml_cuda_small_gemv_count() {
    return g_small_gemv_router_count.load(std::memory_order_relaxed) +
           g_small_gemv_shexp_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_small_gemv_router_count() {
    return g_small_gemv_router_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_small_gemv_shexp_count() {
    return g_small_gemv_shexp_count.load(std::memory_order_relaxed);
}
