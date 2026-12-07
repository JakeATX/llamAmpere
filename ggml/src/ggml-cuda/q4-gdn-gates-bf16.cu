// [Q4-GDNG-BF16] Ampere fused BF16 gated-delta-net gate controls (GGML_CUDA_Q4_GDNG_BF16=0|1|2, default off).
//
// Replaces 5 serial kernels per GDN layer at T = 1..8 tokens:
//   frows_kernel<nv_bfloat16> -> ADD(dt) -> SOFTPLUS -> MUL(a) + SIGMOID
// with one 2*nrows-block launch (128 threads = 4 warps per row).
// Replays frows_kernel<nv_bfloat16, T, *, 128> (V=8, uint4 loads, exact fmaf order 0..7, warp butterfly,
// 4-warp sum) and unary.cu op_softplus/op_sigmoid with opaque barriers so T >= 2 is 0-ULP bit-identical.

#include "q4-gdn-gates-bf16.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

static constexpr int Q4_GDNG_BF16_MAX_T      = 8;
static constexpr int Q4_GDNG_BF16_MAX_T_WIDE = 32;
static constexpr int Q4_GDNG_BF16_NT         = 128;
static constexpr int Q4_GDNG_BF16_NW         = Q4_GDNG_BF16_NT / WARP_SIZE;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool q4_gdng_mu_wide_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_MU_WIDE");
        if (e == nullptr || e[0] == '\0') {
            return true;
        }
        return std::atoi(e) != 0;
    }();
    return on;
}
#endif

static __device__ __forceinline__ float q4_gdng_bf16_opaque(float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(v));
#endif
    return v;
}

template <int T>
static __global__ void __launch_bounds__(Q4_GDNG_BF16_NT, 4) q4_gdn_gates_bf16_kernel(
        const nv_bfloat16 * __restrict__ w_alpha,
        const nv_bfloat16 * __restrict__ w_beta,
        const float       * __restrict__ y,
        const float       * __restrict__ dt,
        const float       * __restrict__ a,
        float             * __restrict__ gate,
        float             * __restrict__ beta,
        const int                        nchunks,
        const int                        nrows,
        const int64_t                    stride_row_alpha,
        const int64_t                    stride_row_beta,
        const int64_t                    stride_col_y4) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    NO_DEVICE_CODE;
#else
    ggml_cuda_pdl_sync();

    const int  bidx    = (int) blockIdx.x;
    const bool is_beta = bidx >= nrows;
    const int  row     = is_beta ? (bidx - nrows) : bidx;
    const int  tid     = (int) threadIdx.x;
    const int  warp    = tid / WARP_SIZE;
    const int  lane    = tid % WARP_SIZE;

    const uint4 * xr = (const uint4 *) (is_beta
        ? (w_beta  + (int64_t) row * stride_row_beta)
        : (w_alpha + (int64_t) row * stride_row_alpha));
    const float4 * y4 = (const float4 *) y;

    float acc[T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        acc[j] = 0.0f;
    }

#pragma unroll 2
    for (int c = tid; c < nchunks; c += Q4_GDNG_BF16_NT) {
        const uint4 w = __ldg(xr + c);
        float4 yv[T][2];
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const int64_t base = (int64_t) j * stride_col_y4 + (int64_t) c * 2;
            yv[j][0] = __ldg(y4 + base + 0);
            yv[j][1] = __ldg(y4 + base + 1);
        }

        const uint32_t wu[4] = { w.x, w.y, w.z, w.w };
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i + 0] = __uint_as_float(wu[i] << 16);
            wf[2 * i + 1] = __uint_as_float(wu[i] & 0xFFFF0000u);
        }

#pragma unroll
        for (int j = 0; j < T; ++j) {
            acc[j] = fmaf(wf[0], yv[j][0].x, acc[j]);
            acc[j] = fmaf(wf[1], yv[j][0].y, acc[j]);
            acc[j] = fmaf(wf[2], yv[j][0].z, acc[j]);
            acc[j] = fmaf(wf[3], yv[j][0].w, acc[j]);
            acc[j] = fmaf(wf[4], yv[j][1].x, acc[j]);
            acc[j] = fmaf(wf[5], yv[j][1].y, acc[j]);
            acc[j] = fmaf(wf[6], yv[j][1].z, acc[j]);
            acc[j] = fmaf(wf[7], yv[j][1].w, acc[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < T; ++j) {
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            acc[j] += __shfl_xor_sync(0xFFFFFFFFu, acc[j], off, WARP_SIZE);
        }
    }

    __shared__ float part[Q4_GDNG_BF16_NW][T];
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            part[warp][j] = acc[j];
        }
    }
    __syncthreads();

    if (tid < T) {
        float val = part[0][tid];
#pragma unroll
        for (int k = 1; k < Q4_GDNG_BF16_NW; ++k) {
            val += part[k][tid];
        }
        val = q4_gdng_bf16_opaque(val);
        if (is_beta) {
            beta[(int64_t) tid * nrows + row] = 1.0f / (1.0f + expf(-val));
        } else {
            const float x  = q4_gdng_bf16_opaque(val + dt[row]);
            const float sp = q4_gdng_bf16_opaque((x > 20.0f) ? x : logf(1.0f + expf(x)));
            gate[(int64_t) tid * nrows + row] = sp * a[row];
        }
    }
#endif
}

static __global__ void __launch_bounds__(Q4_GDNG_BF16_NT, 4) q4_gdn_gates_bf16_wide_kernel(
        const nv_bfloat16 * __restrict__ w_alpha,
        const nv_bfloat16 * __restrict__ w_beta,
        const float       * __restrict__ y,
        const float       * __restrict__ dt,
        const float       * __restrict__ a,
        float             * __restrict__ gate,
        float             * __restrict__ beta,
        const int                        nchunks,
        const int                        nrows,
        const int                        T_total,
        const int64_t                    stride_row_alpha,
        const int64_t                    stride_row_beta,
        const int64_t                    stride_col_y4) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    NO_DEVICE_CODE;
#else
    ggml_cuda_pdl_sync();

    const int  bidx    = (int) blockIdx.x;
    const int  t0      = (int) blockIdx.y * 8;
    const int  t_cnt   = (T_total - t0 < 8) ? (T_total - t0) : 8;
    const bool is_beta = bidx >= nrows;
    const int  row     = is_beta ? (bidx - nrows) : bidx;
    const int  tid     = (int) threadIdx.x;
    const int  warp    = tid / WARP_SIZE;
    const int  lane    = tid % WARP_SIZE;

    const uint4 * xr = (const uint4 *) (is_beta
        ? (w_beta  + (int64_t) row * stride_row_beta)
        : (w_alpha + (int64_t) row * stride_row_alpha));
    const float4 * y4 = (const float4 *) y + (int64_t) t0 * stride_col_y4;

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = 0.0f;
    }

#pragma unroll 2
    for (int c = tid; c < nchunks; c += Q4_GDNG_BF16_NT) {
        const uint4 w = __ldg(xr + c);
        const uint32_t wu[4] = { w.x, w.y, w.z, w.w };
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i + 0] = __uint_as_float(wu[i] << 16);
            wf[2 * i + 1] = __uint_as_float(wu[i] & 0xFFFF0000u);
        }

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < t_cnt) {
                const int64_t base = (int64_t) j * stride_col_y4 + (int64_t) c * 2;
                const float4 y0 = __ldg(y4 + base + 0);
                const float4 y1 = __ldg(y4 + base + 1);
                acc[j] = fmaf(wf[0], y0.x, acc[j]);
                acc[j] = fmaf(wf[1], y0.y, acc[j]);
                acc[j] = fmaf(wf[2], y0.z, acc[j]);
                acc[j] = fmaf(wf[3], y0.w, acc[j]);
                acc[j] = fmaf(wf[4], y1.x, acc[j]);
                acc[j] = fmaf(wf[5], y1.y, acc[j]);
                acc[j] = fmaf(wf[6], y1.z, acc[j]);
                acc[j] = fmaf(wf[7], y1.w, acc[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            acc[j] += __shfl_xor_sync(0xFFFFFFFFu, acc[j], off, WARP_SIZE);
        }
    }

    __shared__ float part[Q4_GDNG_BF16_NW][8];
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            part[warp][j] = acc[j];
        }
    }
    __syncthreads();

    if (tid < t_cnt) {
        float val = part[0][tid];
#pragma unroll
        for (int k = 1; k < Q4_GDNG_BF16_NW; ++k) {
            val += part[k][tid];
        }
        val = q4_gdng_bf16_opaque(val);
        const int64_t out_idx = (int64_t) (t0 + tid) * nrows + row;
        if (is_beta) {
            beta[out_idx] = 1.0f / (1.0f + expf(-val));
        } else {
            const float x  = q4_gdng_bf16_opaque(val + dt[row]);
            const float sp = q4_gdng_bf16_opaque((x > 20.0f) ? x : logf(1.0f + expf(x)));
            gate[out_idx] = sp * a[row];
        }
    }
#endif
}

template <int T>
static void q4_gdn_gates_bf16_launch(
        const nv_bfloat16 * w_alpha,
        const nv_bfloat16 * w_beta,
        const float       * y,
        const float       * dt,
        const float       * a,
        float             * gate,
        float             * beta,
        int                 nchunks,
        int                 nrows,
        int64_t             stride_row_alpha,
        int64_t             stride_row_beta,
        int64_t             stride_col_y4,
        cudaStream_t        stream) {
    q4_gdn_gates_bf16_kernel<T><<<(unsigned) (2 * nrows), Q4_GDNG_BF16_NT, 0, stream>>>(
        w_alpha, w_beta, y, dt, a, gate, beta,
        nchunks, nrows, stride_row_alpha, stride_row_beta, stride_col_y4);
}

static bool q4_ptr_aligned(const void * p, size_t a) {
    return (reinterpret_cast<uintptr_t>(p) % a) == 0;
}

} // namespace

int ggml_cuda_q4_gdng_bf16_mode() {
    static const int mode = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_GDNG_BF16");
        if (e == nullptr || e[0] == '\0') {
            return 0; // default off until silicon gate passes
        }
        if (std::strcmp(e, "check") == 0 || std::strcmp(e, "2") == 0) {
            return 2;
        }
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

bool ggml_cuda_q4_gdn_gates_bf16_supported(
        int                 device,
        const ggml_tensor * w_alpha,
        int64_t             row_off_alpha,
        const ggml_tensor * w_beta,
        int64_t             row_off_beta,
        int64_t             nrows,
        const ggml_tensor * y,
        const ggml_tensor * dt,
        const ggml_tensor * a,
        const ggml_tensor * gate,
        const ggml_tensor * beta,
        bool                any_width) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, w_alpha, row_off_alpha, w_beta, row_off_beta, nrows, y, dt, a, gate, beta, any_width);
    return false;
#else
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }
    if (!w_alpha || !w_beta || !y || !dt || !a || !gate || !beta) {
        return false;
    }
    if (w_alpha->type != GGML_TYPE_BF16 || w_beta->type != GGML_TYPE_BF16 ||
            y->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 ||
            gate->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = w_alpha->ne[0];
    const int64_t T = y->ne[1];
    const int64_t max_t = q4_gdng_mu_wide_enabled() ? Q4_GDNG_BF16_MAX_T_WIDE : Q4_GDNG_BF16_MAX_T;
    if (nrows < 1 || nrows > 1024 || K < 8 || (K % 8) != 0 || y->ne[0] != K ||
            T < 1 || (!any_width && T > max_t) ||
            w_beta->ne[0] != K ||
            row_off_alpha < 0 || row_off_alpha + nrows > w_alpha->ne[1] ||
            row_off_beta  < 0 || row_off_beta  + nrows > w_beta->ne[1] ||
            w_alpha->ne[2] != 1 || w_alpha->ne[3] != 1 ||
            w_beta->ne[2]  != 1 || w_beta->ne[3]  != 1 ||
            y->ne[2]       != 1 || y->ne[3]       != 1) {
        return false;
    }
    if (w_alpha->nb[0] != sizeof(nv_bfloat16) || w_beta->nb[0] != sizeof(nv_bfloat16) ||
            (w_alpha->nb[1] % 16) != 0 || (w_beta->nb[1] % 16) != 0 ||
            y->nb[0] != sizeof(float) || (y->nb[1] % 16) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(dt) || !ggml_is_contiguous(a) ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(beta)) {
        return false;
    }
    if (dt->ne[0] != nrows || dt->ne[1] != 1 || dt->ne[2] != 1 || dt->ne[3] != 1 ||
            a->ne[0] != nrows || a->ne[1] != 1 || a->ne[2] != 1 || a->ne[3] != 1) {
        return false;
    }
    if (ggml_nelements(gate) != nrows * T || ggml_nelements(beta) != nrows * T) {
        return false;
    }
    if (w_alpha->data != nullptr && !q4_ptr_aligned(w_alpha->data, 16)) {
        return false;
    }
    if (w_beta->data != nullptr && !q4_ptr_aligned(w_beta->data, 16)) {
        return false;
    }
    if (y->data != nullptr && !q4_ptr_aligned(y->data, 16)) {
        return false;
    }
    return true;
#endif
}

void ggml_cuda_q4_gdn_gates_bf16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_alpha,
        int64_t             row_off_alpha,
        const ggml_tensor * w_beta,
        int64_t             row_off_beta,
        int64_t             nrows,
        const ggml_tensor * y,
        const ggml_tensor * dt,
        const ggml_tensor * a,
        ggml_tensor       * gate,
        ggml_tensor       * beta) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, w_alpha, row_off_alpha, w_beta, row_off_beta, nrows, y, dt, a, gate, beta);
    GGML_ABORT("ggml_cuda_q4_gdn_gates_bf16: unsupported backend");
#else
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q4_GDNG_BF16] engaged (K=%lld, nrows=%lld, T=%lld)\n",
            (long long) w_alpha->ne[0], (long long) nrows, (long long) y->ne[1]);
    }
    const int nchunks = (int) (w_alpha->ne[0] / 8);
    const int64_t stride_row_alpha = (int64_t) (w_alpha->nb[1] / sizeof(nv_bfloat16));
    const int64_t stride_row_beta  = (int64_t) (w_beta->nb[1]  / sizeof(nv_bfloat16));
    const int64_t stride_col_y4    = (int64_t) (y->nb[1]       / (4 * sizeof(float)));

    const nv_bfloat16 * wa_ptr = (const nv_bfloat16 *) w_alpha->data + row_off_alpha * stride_row_alpha;
    const nv_bfloat16 * wb_ptr = (const nv_bfloat16 *) w_beta->data  + row_off_beta  * stride_row_beta;
    const float       * y_ptr  = (const float *) y->data;
    const float       * dt_ptr = (const float *) dt->data;
    const float       * a_ptr  = (const float *) a->data;
    float             * g_ptr  = (float *) gate->data;
    float             * b_ptr  = (float *) beta->data;
    cudaStream_t        stream = ctx.stream();

    const int T = (int) y->ne[1];
    if (T >= 9 && T <= Q4_GDNG_BF16_MAX_T_WIDE) {
        static std::atomic<bool> logged_wide{false};
        if (!logged_wide.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("[Q4_MU_WIDE] GDNG_BF16 engaged (K=%lld, nrows=%lld, T=%d)\n",
                (long long) w_alpha->ne[0], (long long) nrows, T);
        }
        const dim3 grid((unsigned) (2 * nrows), (unsigned) ((T + 7) / 8), 1);
        q4_gdn_gates_bf16_wide_kernel<<<grid, Q4_GDNG_BF16_NT, 0, stream>>>(
            wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr,
            nchunks, (int) nrows, T, stride_row_alpha, stride_row_beta, stride_col_y4);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    switch (T) {
        case 1: q4_gdn_gates_bf16_launch<1>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        case 2: q4_gdn_gates_bf16_launch<2>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        case 3: q4_gdn_gates_bf16_launch<3>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        case 4: q4_gdn_gates_bf16_launch<4>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        case 5: q4_gdn_gates_bf16_launch<5>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        case 6: q4_gdn_gates_bf16_launch<6>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        case 7: q4_gdn_gates_bf16_launch<7>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        case 8: q4_gdn_gates_bf16_launch<8>(wa_ptr, wb_ptr, y_ptr, dt_ptr, a_ptr, g_ptr, b_ptr, nchunks, (int) nrows, stride_row_alpha, stride_row_beta, stride_col_y4, stream); break;
        default: GGML_ABORT("ggml_cuda_q4_gdn_gates_bf16: unsupported T=%lld", (long long) y->ne[1]);
    }
    CUDA_CHECK(cudaGetLastError());
#endif
}
