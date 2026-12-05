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
#include <mutex>
#include <unordered_map>

namespace {

std::atomic<int64_t> g_small_gemv_router_count{0};
std::atomic<int64_t> g_small_gemv_shexp_count{0};
std::atomic<int64_t> g_rg_launch_count{0};
std::atomic<int64_t> g_rg_shexp_apply_count{0};
std::atomic<int64_t> g_rg_skip_count{0};

struct small_gemv_cfg {
    bool enabled        = false;
    bool routergate     = false;
    bool bf16_f32_order = false;
    int  frows_nt       = 0;
};

static const small_gemv_cfg & small_gemv_get_cfg() {
    static const small_gemv_cfg cfg = [] {
        small_gemv_cfg c;
        const char * on = getenv("GGML_CUDA_SMALLGEMV");
        c.enabled = on != nullptr && atoi(on) != 0;
        const char * rg = getenv("GGML_CUDA_ROUTERGATE");
        c.routergate = rg != nullptr && atoi(rg) != 0;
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

static constexpr int SG_K         = 2048;
static constexpr int SG_MAX_ROWS  = 512;
static constexpr int SG_MAX_T     = 4;
static constexpr int RG_MAX_SLOTS = 256;

struct rg_pending_entry {
    const float * sg_ptr   = nullptr;
    int           T        = 0;
    int           device   = -1;
    bool          is_shexp = false;
};

struct rg_eval_state {
    std::unordered_map<const ggml_tensor *, rg_pending_entry> pending;
    int next_slot[GGML_CUDA_MAX_DEVICES] = {};
};

struct rg_ctx_buf {
    float * ptr = nullptr;
    int     dev = -1;
};

static thread_local rg_eval_state                                      tl_rg;
static std::mutex                                                      g_rg_buf_mtx;
static std::unordered_map<const ggml_backend_cuda_context *, rg_ctx_buf> g_rg_ctx_buf;

static float * routergate_get_dev_buf(ggml_backend_cuda_context & ctx, bool allow_alloc) {
    const int dev = ctx.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_rg_buf_mtx);
    auto it = g_rg_ctx_buf.find(&ctx);
    if (it != g_rg_ctx_buf.end() && it->second.ptr != nullptr) {
        return it->second.ptr;
    }
    if (!allow_alloc) {
        return nullptr;
    }
#ifdef USE_CUDA_GRAPH
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return nullptr;
    }
#endif
    ggml_cuda_set_device(dev);
    float * ptr = nullptr;
    const size_t bytes = (size_t) RG_MAX_SLOTS * (size_t) SG_MAX_T * sizeof(float);
    if (cudaMalloc((void **) &ptr, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    g_rg_ctx_buf[&ctx] = { ptr, dev };
    return ptr;
}

static void small_gemv_log_once() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[SMALLGEMV] router/shexp-gate K=2048 T<=4\n");
    }
}

static void routergate_log_once() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[ROUTERGATE] fused router+shexp-gate K=2048 T<=4\n");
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

// [ROUTERGATE] Combined router GEMV + shared-expert gate row in one launch (grid = nrows + 1).
// Blocks 0..nrows-1 execute the exact router kernel arithmetic; block nrows executes the exact gate kernel:
//   RG_GATE_SHEXP: exact 256-thread shexp_gate_kernel dot + sigmoid -> gate_dst[t] (consumed at shexp_gate node).
//   RG_GATE_EXACT: exact mmvf / frows F32 dot -> gate_dst[t * stride_col_gate] (standalone gate MUL_MAT).
enum rg_gate_mode {
    RG_GATE_SHEXP = 0,
    RG_GATE_EXACT = 1,
};

template <typename WType, int T, rg_gate_mode GATE_MODE>
static __global__ void __launch_bounds__(256, 2) small_gemv_mmvf_rg_k2048(
        const WType * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const float * __restrict__ w_gate, float * __restrict__ gate_dst,
        const int nrows, const int64_t stride_row, const int64_t stride_col_y2,
        const int64_t stride_col_dst, const int64_t stride_col_gate) {
    ggml_cuda_pdl_sync();

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem[T][32];

    if (row < nrows) {
        using IO     = sg_pair_io<WType>;
        using load_t = typename IO::load_t;

        const load_t * x2 = (const load_t *) (x + int64_t(row) * stride_row);
        const float2 * y2 = (const float2 *) y;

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
        return;
    }

    if constexpr (GATE_MODE == RG_GATE_SHEXP) {
        const int64_t s_y = stride_col_y2 * 2;
        float wv[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            wv[q] = __ldg(w_gate + tid + q * 256);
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

        float s_tok[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                s += wv[q] * yv[t][q];
            }
            s_tok[t] = s;
        }

        ggml_cuda_pdl_lc();

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float wr = warp_reduce_sum<32>(s_tok[t]);
            if (lane == 0) {
                smem[t][warp] = wr;
            }
        }
        __syncthreads();

        if (tid < T) {
            float s = 0.0f;
#pragma unroll
            for (int w_idx = 0; w_idx < 8; ++w_idx) {
                s += smem[tid][w_idx];
            }
            gate_dst[int64_t(tid) * stride_col_gate] = 1.0f / (1.0f + expf(-s));
        }
    } else {
        const float2 * wg2 = (const float2 *) w_gate;
        const float2 * y2  = (const float2 *) y;

        float2 wv[4];
        float2 yv[4][T];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            wv[q] = __ldg(wg2 + tid + q * 256);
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
#pragma unroll
            for (int j = 0; j < T; ++j) {
                ggml_cuda_mad(sumf[j], wv[q].x, yv[q][j].x);
                ggml_cuda_mad(sumf[j], wv[q].y, yv[q][j].y);
            }
        }

        ggml_cuda_pdl_lc();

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
                    gate_dst[int64_t(j) * stride_col_gate] = sumf[j];
                }
            }
        }
    }
}

template <typename WType, int T, rg_gate_mode GATE_MODE>
static __global__ void __launch_bounds__(128, 4) small_gemv_frows_rg_k2048(
        const WType * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const float * __restrict__ w_gate, float * __restrict__ gate_dst,
        const int nrows, const int64_t stride_row, const int64_t stride_col_y4,
        const int64_t stride_col_dst, const int64_t stride_col_gate) {
    ggml_cuda_pdl_sync();

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem[T][8];

    if (row < nrows) {
        using IO     = sg_quad_io<WType>;
        using load_t = typename IO::load_t;

        const load_t * xr = (const load_t *) (x + int64_t(row) * stride_row);
        const float4 * y4 = (const float4 *) y;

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

        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                smem[j][warp] = acc[j];
            }
        }
        __syncthreads();

        if (tid < T) {
            float sum = smem[tid][0];
            sum += smem[tid][1];
            sum += smem[tid][2];
            sum += smem[tid][3];
            dst[int64_t(tid) * stride_col_dst + row] = sum;
        }
        return;
    }

    if constexpr (GATE_MODE == RG_GATE_SHEXP) {
        // Exact 256-thread shexp_gate_kernel order in 128 threads:
        // thread tid emulates virtual threads tid (warps 0..3) and tid + 128 (warps 4..7).
        const int64_t s_y = stride_col_y4 * 4;
        float w_lo[8];
        float w_hi[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            w_lo[q] = __ldg(w_gate + tid + q * 256);
            w_hi[q] = __ldg(w_gate + tid + 128 + q * 256);
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * yt = y + int64_t(t) * s_y;
            float y_lo[8];
            float y_hi[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                y_lo[q] = __ldg(yt + tid + q * 256);
                y_hi[q] = __ldg(yt + tid + 128 + q * 256);
            }
            float s_lo = 0.0f;
            float s_hi = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                s_lo += w_lo[q] * y_lo[q];
                s_hi += w_hi[q] * y_hi[q];
            }
            s_lo = warp_reduce_sum<32>(s_lo);
            s_hi = warp_reduce_sum<32>(s_hi);
            if (lane == 0) {
                smem[t][warp]     = s_lo;
                smem[t][warp + 4] = s_hi;
            }
        }
        __syncthreads();

        if (tid < T) {
            float s = 0.0f;
#pragma unroll
            for (int w_idx = 0; w_idx < 8; ++w_idx) {
                s += smem[tid][w_idx];
            }
            gate_dst[int64_t(tid) * stride_col_gate] = 1.0f / (1.0f + expf(-s));
        }
    } else {
        const uint4 *  xr = (const uint4 *) w_gate;
        const float4 * y4 = (const float4 *) y;

        uint4  wv[4];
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
            sg_quad_io<float>::unpack(wv[s], wf);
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

        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                smem[j][warp] = acc[j];
            }
        }
        __syncthreads();

        if (tid < T) {
            float sum = smem[tid][0];
            sum += smem[tid][1];
            sum += smem[tid][2];
            sum += smem[tid][3];
            gate_dst[int64_t(tid) * stride_col_gate] = sum;
        }
    }
}

// Pure elementwise epilogue consuming precomputed sg[t] = sigmoid(dot(w_gate, y_t)).
// Exact __fadd_rn(other, __fmul_rn(x, sg)) rounding (0 ULP vs shexp_gate_kernel).
// No __restrict__ on x/other/dst: dst may alias x or other in-place (each element read strictly before write).
static __global__ void __launch_bounds__(64, 8) small_shexp_apply_vec4(
        const float * __restrict__ sg_ptr,
        const float * x, const int64_t s_x4,
        const float * other, const int64_t s_o4,
        float * dst, const int64_t s_d4,
        const int E4) {
    const int idx = blockIdx.x * 64 + threadIdx.x;
    if (idx >= E4) {
        return;
    }
    const int   t  = blockIdx.y;
    const float sg = __ldg(sg_ptr + t);

    const float4 xv = ((const float4 *) x)[int64_t(t) * s_x4 + idx];
    const float4 ov = ((const float4 *) other)[int64_t(t) * s_o4 + idx];

    float4 r;
    r.x = __fadd_rn(ov.x, __fmul_rn(xv.x, sg));
    r.y = __fadd_rn(ov.y, __fmul_rn(xv.y, sg));
    r.z = __fadd_rn(ov.z, __fmul_rn(xv.z, sg));
    r.w = __fadd_rn(ov.w, __fmul_rn(xv.w, sg));

    ((float4 *) dst)[int64_t(t) * s_d4 + idx] = r;
}

static __global__ void __launch_bounds__(256, 2) small_shexp_apply_f32(
        const float * __restrict__ sg_ptr,
        const float * x, const int64_t s_x,
        const float * other, const int64_t s_o,
        float * dst, const int64_t s_d,
        const int E) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) {
        return;
    }
    const int   t  = blockIdx.y;
    const float sg = __ldg(sg_ptr + t);

    const float xv = x[int64_t(t) * s_x + i];
    const float ov = other[int64_t(t) * s_o + i];
    dst[int64_t(t) * s_d + i] = __fadd_rn(ov, __fmul_rn(xv, sg));
}

template <typename WType, rg_gate_mode GATE_MODE>
static void launch_small_gemv_mmvf_rg_k2048(
        const WType * x, const float * y, float * dst,
        const float * w_gate, float * gate_dst,
        const int nrows, const int ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y2,
        const int64_t stride_col_dst, const int64_t stride_col_gate,
        cudaStream_t stream) {
    const dim3 grid((unsigned int) (nrows + 1), 1, 1);
    const dim3 block(256, 1, 1);
    switch (ncols_dst) {
        case 1: small_gemv_mmvf_rg_k2048<WType, 1, GATE_MODE><<<grid, block, 0, stream>>>(x, y, dst, w_gate, gate_dst, nrows, stride_row, stride_col_y2, stride_col_dst, stride_col_gate); break;
        case 2: small_gemv_mmvf_rg_k2048<WType, 2, GATE_MODE><<<grid, block, 0, stream>>>(x, y, dst, w_gate, gate_dst, nrows, stride_row, stride_col_y2, stride_col_dst, stride_col_gate); break;
        case 3: small_gemv_mmvf_rg_k2048<WType, 3, GATE_MODE><<<grid, block, 0, stream>>>(x, y, dst, w_gate, gate_dst, nrows, stride_row, stride_col_y2, stride_col_dst, stride_col_gate); break;
        case 4: small_gemv_mmvf_rg_k2048<WType, 4, GATE_MODE><<<grid, block, 0, stream>>>(x, y, dst, w_gate, gate_dst, nrows, stride_row, stride_col_y2, stride_col_dst, stride_col_gate); break;
        default: GGML_ABORT("small-gemv routergate mmvf: unsupported T=%d", ncols_dst);
    }
}

template <typename WType, rg_gate_mode GATE_MODE>
static void launch_small_gemv_frows_rg_k2048(
        const WType * x, const float * y, float * dst,
        const float * w_gate, float * gate_dst,
        const int nrows, const int ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y4,
        const int64_t stride_col_dst, const int64_t stride_col_gate,
        cudaStream_t stream) {
    const dim3 grid((unsigned int) (nrows + 1), 1, 1);
    const dim3 block(128, 1, 1);
    switch (ncols_dst) {
        case 2: small_gemv_frows_rg_k2048<WType, 2, GATE_MODE><<<grid, block, 0, stream>>>(x, y, dst, w_gate, gate_dst, nrows, stride_row, stride_col_y4, stride_col_dst, stride_col_gate); break;
        case 3: small_gemv_frows_rg_k2048<WType, 3, GATE_MODE><<<grid, block, 0, stream>>>(x, y, dst, w_gate, gate_dst, nrows, stride_row, stride_col_y4, stride_col_dst, stride_col_gate); break;
        case 4: small_gemv_frows_rg_k2048<WType, 4, GATE_MODE><<<grid, block, 0, stream>>>(x, y, dst, w_gate, gate_dst, nrows, stride_row, stride_col_y4, stride_col_dst, stride_col_gate); break;
        default: GGML_ABORT("small-gemv routergate frows: unsupported T=%d", ncols_dst);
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

bool ggml_cuda_routergate_enabled() {
    return small_gemv_get_cfg().routergate;
}

bool ggml_cuda_frows_bf16_native_128(int prec) {
    const small_gemv_cfg & cfg = small_gemv_get_cfg();
    if (cfg.frows_nt == 256) {
        return false;
    }
    if (prec == GGML_PREC_F32 && cfg.bf16_f32_order) {
        return false;
    }
    return true;
}

void ggml_cuda_routergate_eval_begin(ggml_backend_cuda_context & ctx) {
    if (!small_gemv_get_cfg().routergate) {
        return;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int dev = ctx.device;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        tl_rg.next_slot[dev] = 0;
        for (auto it = tl_rg.pending.begin(); it != tl_rg.pending.end(); ) {
            if (it->second.device == dev) {
                it = tl_rg.pending.erase(it);
            } else {
                ++it;
            }
        }
        (void) routergate_get_dev_buf(ctx, /*allow_alloc=*/true);
    }
#else
    GGML_UNUSED(ctx);
#endif
}

void ggml_cuda_routergate_eval_end(ggml_backend_cuda_context & ctx, bool graph_failed) {
    if (!small_gemv_get_cfg().routergate) {
        return;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int dev = ctx.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    int leftover = 0;
    for (auto it = tl_rg.pending.begin(); it != tl_rg.pending.end(); ) {
        if (it->second.device == dev) {
            ++leftover;
            it = tl_rg.pending.erase(it);
        } else {
            ++it;
        }
    }
    tl_rg.next_slot[dev] = 0;
    if (!graph_failed) {
        GGML_ASSERT(leftover == 0 && "GGML_CUDA_ROUTERGATE: a queued gate node was not consumed");
    }
#else
    GGML_UNUSED_VARS(ctx, graph_failed);
#endif
}

bool ggml_cuda_routergate_is_pending(const ggml_tensor * gate_mm) {
    if (!small_gemv_get_cfg().routergate) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return tl_rg.pending.find(gate_mm) != tl_rg.pending.end();
#else
    GGML_UNUSED(gate_mm);
    return false;
#endif
}

bool ggml_cuda_routergate_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * router_w, const ggml_tensor * y, ggml_tensor * router_dst,
        const ggml_tensor * gate_w, ggml_tensor * gate_mm,
        ggml_cuda_rg_route route, bool use_shexp_mode) {
    const small_gemv_cfg & cfg = small_gemv_get_cfg();
    if (!cfg.routergate) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }
    if (router_w->ne[0] != SG_K || y->ne[0] != SG_K || gate_w->ne[0] != SG_K || gate_w->ne[1] != 1) {
        return false;
    }
    if (router_w->ne[1] < 2 || router_w->ne[1] > SG_MAX_ROWS) {
        return false;
    }
    const int64_t T = y->ne[1];
    if (T < 1 || T > SG_MAX_T) {
        return false;
    }
    if (router_w->ne[2] != 1 || router_w->ne[3] != 1 || y->ne[2] != 1 || y->ne[3] != 1 ||
            router_dst->ne[2] != 1 || router_dst->ne[3] != 1 ||
            gate_w->ne[2] != 1 || gate_w->ne[3] != 1 || gate_mm->ne[2] != 1 || gate_mm->ne[3] != 1) {
        return false;
    }
    if (y->type != GGML_TYPE_F32 || router_dst->type != GGML_TYPE_F32 ||
            gate_w->type != GGML_TYPE_F32 || gate_mm->type != GGML_TYPE_F32) {
        return false;
    }
    if (router_dst->ne[0] != router_w->ne[1] || router_dst->ne[1] != T ||
            gate_mm->ne[0] != 1 || gate_mm->ne[1] != T || !ggml_is_contiguous(gate_w)) {
        return false;
    }
    if (router_dst->nb[0] != sizeof(float) || router_dst->nb[1] % sizeof(float) != 0 ||
            gate_mm->nb[0] != sizeof(float) || gate_mm->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const int dev = ctx.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }

    float * gate_dst        = nullptr;
    int64_t stride_col_gate = 1;
    if (use_shexp_mode) {
        float * dev_buf = routergate_get_dev_buf(ctx, /*allow_alloc=*/false);
        if (dev_buf == nullptr || tl_rg.next_slot[dev] >= RG_MAX_SLOTS) {
            return false;
        }
        gate_dst        = dev_buf + tl_rg.next_slot[dev] * SG_MAX_T;
        stride_col_gate = 1;
    } else {
        gate_dst        = (float *) gate_mm->data;
        stride_col_gate = (int64_t) (gate_mm->nb[1] / sizeof(float));
    }

    const int     nrows          = (int) router_w->ne[1];
    const int64_t stride_col_dst = (int64_t) (router_dst->nb[1] / sizeof(float));
    const float * y_ptr          = (const float *) y->data;
    float *       d_ptr          = (float *) router_dst->data;
    const float * wg_ptr         = (const float *) gate_w->data;
    cudaStream_t  stream         = ctx.stream();

    if (route == GGML_CUDA_RG_ROUTE_FROWS) {
        if (T < 2 || cfg.frows_nt == 256) {
            return false;
        }
        const bool is_bf16_f32_order = router_w->type == GGML_TYPE_BF16 && cfg.bf16_f32_order &&
                ggml_get_op_params_i32(router_dst, 0) == GGML_PREC_F32;
        const bool is_f32 = router_w->type == GGML_TYPE_F32;
        if (!is_bf16_f32_order && !is_f32) {
            return false;
        }
        const size_t ts = ggml_type_size(router_w->type);
        if (router_w->nb[0] != ts || router_w->nb[1] % 16 != 0 || !small_gemv_aligned(router_w->data, 16)) {
            return false;
        }
        if (y->nb[0] != sizeof(float) || y->nb[1] % 16 != 0 || !small_gemv_aligned(y->data, 16)) {
            return false;
        }
        if (!use_shexp_mode && !small_gemv_aligned(gate_w->data, 16)) {
            return false;
        }
        const int64_t stride_row    = (int64_t) (router_w->nb[1] / ts);
        const int64_t stride_col_y4 = (int64_t) (y->nb[1] / (4 * sizeof(float)));

        routergate_log_once();
        if (is_bf16_f32_order) {
            if (use_shexp_mode) {
                launch_small_gemv_frows_rg_k2048<uint16_t, RG_GATE_SHEXP>(
                        (const uint16_t *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y4, stride_col_dst, stride_col_gate, stream);
            } else {
                launch_small_gemv_frows_rg_k2048<uint16_t, RG_GATE_EXACT>(
                        (const uint16_t *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y4, stride_col_dst, stride_col_gate, stream);
            }
        } else {
            if (use_shexp_mode) {
                launch_small_gemv_frows_rg_k2048<float, RG_GATE_SHEXP>(
                        (const float *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y4, stride_col_dst, stride_col_gate, stream);
            } else {
                launch_small_gemv_frows_rg_k2048<float, RG_GATE_EXACT>(
                        (const float *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y4, stride_col_dst, stride_col_gate, stream);
            }
        }
    } else {
        if (router_w->type != GGML_TYPE_BF16 && router_w->type != GGML_TYPE_F32) {
            return false;
        }
        const size_t ts = ggml_type_size(router_w->type);
        if (router_w->nb[0] != ts || router_w->nb[1] % (2 * ts) != 0 || !small_gemv_aligned(router_w->data, 2 * ts)) {
            return false;
        }
        if (y->nb[0] != sizeof(float) || y->nb[1] % (2 * sizeof(float)) != 0 || !small_gemv_aligned(y->data, 2 * sizeof(float))) {
            return false;
        }
        if (!use_shexp_mode && !small_gemv_aligned(gate_w->data, 2 * sizeof(float))) {
            return false;
        }
        const int64_t stride_row    = (int64_t) (router_w->nb[1] / ts);
        const int64_t stride_col_y2 = (int64_t) (y->nb[1] / (2 * sizeof(float)));

        routergate_log_once();
        if (router_w->type == GGML_TYPE_BF16) {
            if (use_shexp_mode) {
                launch_small_gemv_mmvf_rg_k2048<uint16_t, RG_GATE_SHEXP>(
                        (const uint16_t *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y2, stride_col_dst, stride_col_gate, stream);
            } else {
                launch_small_gemv_mmvf_rg_k2048<uint16_t, RG_GATE_EXACT>(
                        (const uint16_t *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y2, stride_col_dst, stride_col_gate, stream);
            }
        } else {
            if (use_shexp_mode) {
                launch_small_gemv_mmvf_rg_k2048<float, RG_GATE_SHEXP>(
                        (const float *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y2, stride_col_dst, stride_col_gate, stream);
            } else {
                launch_small_gemv_mmvf_rg_k2048<float, RG_GATE_EXACT>(
                        (const float *) router_w->data, y_ptr, d_ptr, wg_ptr, gate_dst,
                        nrows, (int) T, stride_row, stride_col_y2, stride_col_dst, stride_col_gate, stream);
            }
        }
    }

    CUDA_CHECK(cudaGetLastError());
    if (use_shexp_mode) {
        tl_rg.next_slot[dev]++;
    }
    tl_rg.pending[gate_mm] = rg_pending_entry{ use_shexp_mode ? gate_dst : nullptr, (int) T, dev, use_shexp_mode };
    g_rg_launch_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, router_w, y, router_dst, gate_w, gate_mm, route, use_shexp_mode);
    return false;
#endif
}

bool ggml_cuda_routergate_try_skip(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (!small_gemv_get_cfg().routergate) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    auto it = tl_rg.pending.find(node);
    if (it == tl_rg.pending.end() || it->second.device != ctx.device || it->second.is_shexp) {
        return false;
    }
    tl_rg.pending.erase(it);
    g_rg_skip_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

bool ggml_cuda_routergate_try_consume_shexp(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate_mm,
        const ggml_tensor * x, const ggml_tensor * other, ggml_tensor * dst) {
    if (!small_gemv_get_cfg().routergate) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    auto it = tl_rg.pending.find(gate_mm);
    if (it == tl_rg.pending.end() || it->second.device != ctx.device || !it->second.is_shexp) {
        return false;
    }
    const rg_pending_entry entry = it->second;
    tl_rg.pending.erase(it);

    const int     E   = (int) x->ne[0];
    const int     T   = entry.T;
    const int64_t s_x = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t s_o = (int64_t) (other->nb[1] / sizeof(float));
    const int64_t s_d = (int64_t) (dst->nb[1] / sizeof(float));
    cudaStream_t  st  = ctx.stream();

    const bool can_vec4 = (E % 4 == 0) &&
            (T == 1 || (s_x % 4 == 0 && s_o % 4 == 0 && s_d % 4 == 0)) &&
            small_gemv_aligned(x->data, 16) &&
            small_gemv_aligned(other->data, 16) &&
            small_gemv_aligned(dst->data, 16);

    if (can_vec4) {
        const int     E4   = E / 4;
        const int64_t s_x4 = T == 1 ? 0 : s_x / 4;
        const int64_t s_o4 = T == 1 ? 0 : s_o / 4;
        const int64_t s_d4 = T == 1 ? 0 : s_d / 4;
        const dim3    grid((unsigned int) ((E4 + 63) / 64), (unsigned int) T, 1);
        const dim3    block(64, 1, 1);
        small_shexp_apply_vec4<<<grid, block, 0, st>>>(
                entry.sg_ptr,
                (const float *) x->data, s_x4,
                (const float *) other->data, s_o4,
                (float *) dst->data, s_d4, E4);
    } else {
        const dim3 grid((unsigned int) ((E + 255) / 256), (unsigned int) T, 1);
        const dim3 block(256, 1, 1);
        small_shexp_apply_f32<<<grid, block, 0, st>>>(
                entry.sg_ptr,
                (const float *) x->data, s_x,
                (const float *) other->data, s_o,
                (float *) dst->data, s_d, E);
    }
    CUDA_CHECK(cudaGetLastError());
    g_rg_shexp_apply_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, gate_mm, x, other, dst);
    return false;
#endif
}

int64_t ggml_cuda_routergate_count() {
    return g_rg_launch_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_routergate_shexp_count() {
    return g_rg_shexp_apply_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_routergate_skip_count() {
    return g_rg_skip_count.load(std::memory_order_relaxed);
}

void ggml_cuda_routergate_ctx_free(const ggml_backend_cuda_context * ctx) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    std::lock_guard<std::mutex> lock(g_rg_buf_mtx);
    auto it = g_rg_ctx_buf.find(ctx);
    if (it == g_rg_ctx_buf.end()) {
        return;
    }
    if (it->second.ptr != nullptr) {
        ggml_cuda_set_device(it->second.dev);
        CUDA_CHECK(cudaFree(it->second.ptr));
    }
    g_rg_ctx_buf.erase(it);
#else
    GGML_UNUSED(ctx);
#endif
}
