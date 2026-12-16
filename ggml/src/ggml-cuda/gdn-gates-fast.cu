// Coalesced multi-warp Ampere (SM >= 8.0) Q8_0 GDN gate projection + epilogue (T = 1..32).
//
// Each warp processes one full block_q8_0 (32 contiguous int8 weights across 32 lanes + 1 uniform fp16 scale)
// against coalesced 128-byte f32 activation loads, pre-multiplying wf = d * (float)q once per block and
// reusing it across TB tokens. Eliminates unaligned 2-byte get_int_b2 loads, drops register count from ~110
// to ~32-44, saturates all SMs via multi-warp CTAs + token tiling, and extends fused Q8_0 GDN gates from
// T <= 8 up to T <= 32 (covering 4-user speculative verify batches).

#include "gdn-gates-fast.cuh"
#include "q8a16.cuh"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static_assert(sizeof(block_q8_0) == 34, "gdn-gates-fast: unexpected block_q8_0 size");
static_assert(QK8_0 == 32, "gdn-gates-fast: unexpected QK8_0");

static constexpr int GDNG_FAST_MAX_T = 32;
static std::atomic<int64_t> g_gdng_fast_launches{0};

static int gdng_fast_parse_env() {
    const char * e = std::getenv("GGML_CUDA_GDNG_FAST");
    if (e == nullptr || e[0] == '\0') {
        return 1; // default ON on Ampere+
    }
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 ||
            std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0) {
        return 0;
    }
    const int v = std::atoi(e);
    if (v <= 0) {
        return 0;
    }
    return (v >= 1 && v <= 5) ? v : 1;
}

int ggml_cuda_gdng_fast_mode() {
    static const int mode = gdng_fast_parse_env();
    return mode;
}

bool ggml_cuda_gdng_fast_enabled() {
    return ggml_cuda_gdng_fast_mode() != 0;
}

bool ggml_cuda_gdng_fast_wide_enabled() {
    if (!ggml_cuda_gdng_fast_enabled() || !ggml_cuda_q8a16_enabled()) {
        return false;
    }
    static const bool wide_on = [] {
        const char * e = std::getenv("GGML_CUDA_GDNG_FAST_WIDE");
        if (e == nullptr || e[0] == '\0') {
            return true;
        }
        return std::atoi(e) != 0;
    }();
    return wide_on;
}

int64_t ggml_cuda_gdng_fast_count() {
    return g_gdng_fast_launches.load(std::memory_order_relaxed);
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_gdng_fast_can_use(
        const ggml_backend_cuda_context &,
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_gdng_fast_try(
        ggml_backend_cuda_context &,
        const ggml_tensor *, int64_t, const ggml_tensor *, int64_t, int64_t,
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        float *, float *) {
    return false;
}

#else

namespace gdng_fast {

static __device__ __forceinline__ float opaque_f32(float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(v));
#endif
    return v;
}

static __device__ __forceinline__ void write_epilogue(
        const bool                 is_beta,
        const int                  row,
        const int                  tok,
        const int                  nrows,
        float                      val,
        const float * __restrict__ dt,
        const float * __restrict__ a,
        float       * __restrict__ gate,
        float       * __restrict__ beta) {
    val = opaque_f32(val);
    if (is_beta) {
        beta[(int64_t) tok * nrows + row] = 1.0f / (1.0f + expf(-val));
    } else {
        const float x  = opaque_f32(val + dt[row]);
        const float sp = opaque_f32((x > 20.0f) ? x : logf(1.0f + expf(x)));
        gate[(int64_t) tok * nrows + row] = sp * a[row];
    }
}

// Single-row-per-CTA coalesced Q8_0 GDN gates kernel (1 block_q8_0 per warp per step).
// Grid: (2 * nrows, ceil(T / TB), 1), Block: (32, NWARPS, 1).
template <int NWARPS, int TB, int MINB>
static __global__ void __launch_bounds__(NWARPS * WARP_SIZE, MINB) k_gdng_fast_row(
        const block_q8_0 * __restrict__ w_alpha,
        const block_q8_0 * __restrict__ w_beta,
        const float      * __restrict__ y_f32,
        const float      * __restrict__ dt,
        const float      * __restrict__ a,
        float            * __restrict__ gate,
        float            * __restrict__ beta,
        const int                       nb,
        const int64_t                   stride_row_alpha,
        const int64_t                   stride_row_beta,
        const int64_t                   stride_col_y_f32,
        const int                       nrows,
        const int                       T_total) {
    static_assert(WARP_SIZE == 32, "gdn-gates-fast requires 32-lane warps");
    static_assert(NWARPS == 4 || NWARPS == 8, "unsupported NWARPS");
    static_assert(TB >= 1 && TB <= 8, "unsupported TB");

    const int  bidx    = (int) blockIdx.x;
    const bool is_beta = bidx >= nrows;
    const int  row     = is_beta ? (bidx - nrows) : bidx;
    const int  t0      = (int) blockIdx.y * TB;
    const int  t_cnt   = (T_total - t0 < TB) ? (T_total - t0) : TB;
    const int  lane    = (int) threadIdx.x;
    const int  warp    = (int) threadIdx.y;

    const block_q8_0 * w_row = is_beta
        ? (w_beta  + (int64_t) row * stride_row_beta)
        : (w_alpha + (int64_t) row * stride_row_alpha);
    const float * y_base = y_f32 + (int64_t) t0 * stride_col_y_f32 + lane;

    float acc[TB];
#pragma unroll
    for (int j = 0; j < TB; ++j) {
        acc[j] = 0.0f;
    }

    if (t_cnt == TB) {
        int ib = warp;
        for (; ib + NWARPS < nb; ib += 2 * NWARPS) {
            const block_q8_0 * bw0 = w_row + ib;
            const block_q8_0 * bw1 = w_row + ib + NWARPS;
            const int8_t q0 = __ldg(&bw0->qs[lane]);
            const half   d0 = __ldg(&bw0->d);
            const int8_t q1 = __ldg(&bw1->qs[lane]);
            const half   d1 = __ldg(&bw1->d);
            const float  w0 = __half2float(d0) * (float) q0;
            const float  w1 = __half2float(d1) * (float) q1;
            const float * yp0 = y_base + (int64_t) ib * QK8_0;
            const float * yp1 = y_base + (int64_t) (ib + NWARPS) * QK8_0;
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                const float x0 = __ldg(yp0 + (int64_t) j * stride_col_y_f32);
                const float x1 = __ldg(yp1 + (int64_t) j * stride_col_y_f32);
                acc[j] = fmaf(w0, x0, acc[j]);
                acc[j] = fmaf(w1, x1, acc[j]);
            }
        }
        if (ib < nb) {
            const block_q8_0 * bw0 = w_row + ib;
            const float w0 = __half2float(__ldg(&bw0->d)) * (float) __ldg(&bw0->qs[lane]);
            const float * yp0 = y_base + (int64_t) ib * QK8_0;
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                const float x0 = __ldg(yp0 + (int64_t) j * stride_col_y_f32);
                acc[j] = fmaf(w0, x0, acc[j]);
            }
        }
    } else {
        for (int ib = warp; ib < nb; ib += NWARPS) {
            const block_q8_0 * bw0 = w_row + ib;
            const float w0 = __half2float(__ldg(&bw0->d)) * (float) __ldg(&bw0->qs[lane]);
            const float * yp0 = y_base + (int64_t) ib * QK8_0;
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                if (j < t_cnt) {
                    const float x0 = __ldg(yp0 + (int64_t) j * stride_col_y_f32);
                    acc[j] = fmaf(w0, x0, acc[j]);
                }
            }
        }
    }

    __shared__ float smem[NWARPS][TB];
#pragma unroll
    for (int j = 0; j < TB; ++j) {
        if (j < t_cnt) {
            const float s = warp_reduce_sum<WARP_SIZE>(acc[j]);
            if (lane == 0) {
                smem[warp][j] = s;
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < t_cnt) {
        float val = smem[0][lane];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            val += smem[w][lane];
        }
        write_epilogue(is_beta, row, t0 + lane, nrows, val, dt, a, gate, beta);
    }
}

// Paired alpha+beta per CTA: loads y_f32 ONCE and applies both w_alpha[row] and w_beta[row].
// Grid: (nrows, ceil(T / TB), 1), Block: (32, NWARPS, 1).
template <int NWARPS, int TB, int MINB>
static __global__ void __launch_bounds__(NWARPS * WARP_SIZE, MINB) k_gdng_fast_paired(
        const block_q8_0 * __restrict__ w_alpha,
        const block_q8_0 * __restrict__ w_beta,
        const float      * __restrict__ y_f32,
        const float      * __restrict__ dt,
        const float      * __restrict__ a,
        float            * __restrict__ gate,
        float            * __restrict__ beta,
        const int                       nb,
        const int64_t                   stride_row_alpha,
        const int64_t                   stride_row_beta,
        const int64_t                   stride_col_y_f32,
        const int                       nrows,
        const int                       T_total) {
    static_assert(WARP_SIZE == 32, "gdn-gates-fast requires 32-lane warps");
    static_assert(NWARPS == 4 || NWARPS == 8, "unsupported NWARPS");
    static_assert(TB >= 1 && TB <= 4, "paired kernel supports TB <= 4");

    const int row   = (int) blockIdx.x;
    const int t0    = (int) blockIdx.y * TB;
    const int t_cnt = (T_total - t0 < TB) ? (T_total - t0) : TB;
    const int lane  = (int) threadIdx.x;
    const int warp  = (int) threadIdx.y;

    const block_q8_0 * wa_row = w_alpha + (int64_t) row * stride_row_alpha;
    const block_q8_0 * wb_row = w_beta  + (int64_t) row * stride_row_beta;
    const float      * y_base = y_f32   + (int64_t) t0 * stride_col_y_f32 + lane;

    float acc_a[TB];
    float acc_b[TB];
#pragma unroll
    for (int j = 0; j < TB; ++j) {
        acc_a[j] = 0.0f;
        acc_b[j] = 0.0f;
    }

    if (t_cnt == TB) {
        for (int ib = warp; ib < nb; ib += NWARPS) {
            const block_q8_0 * bwa = wa_row + ib;
            const block_q8_0 * bwb = wb_row + ib;
            const int8_t qa = __ldg(&bwa->qs[lane]);
            const half   da = __ldg(&bwa->d);
            const int8_t qb = __ldg(&bwb->qs[lane]);
            const half   db = __ldg(&bwb->d);
            const float  wa = __half2float(da) * (float) qa;
            const float  wb = __half2float(db) * (float) qb;
            const float * yp = y_base + (int64_t) ib * QK8_0;
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                const float x = __ldg(yp + (int64_t) j * stride_col_y_f32);
                acc_a[j] = fmaf(wa, x, acc_a[j]);
                acc_b[j] = fmaf(wb, x, acc_b[j]);
            }
        }
    } else {
        for (int ib = warp; ib < nb; ib += NWARPS) {
            const block_q8_0 * bwa = wa_row + ib;
            const block_q8_0 * bwb = wb_row + ib;
            const float wa = __half2float(__ldg(&bwa->d)) * (float) __ldg(&bwa->qs[lane]);
            const float wb = __half2float(__ldg(&bwb->d)) * (float) __ldg(&bwb->qs[lane]);
            const float * yp = y_base + (int64_t) ib * QK8_0;
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                if (j < t_cnt) {
                    const float x = __ldg(yp + (int64_t) j * stride_col_y_f32);
                    acc_a[j] = fmaf(wa, x, acc_a[j]);
                    acc_b[j] = fmaf(wb, x, acc_b[j]);
                }
            }
        }
    }

    __shared__ float smem_a[NWARPS][TB];
    __shared__ float smem_b[NWARPS][TB];
#pragma unroll
    for (int j = 0; j < TB; ++j) {
        if (j < t_cnt) {
            const float sa = warp_reduce_sum<WARP_SIZE>(acc_a[j]);
            const float sb = warp_reduce_sum<WARP_SIZE>(acc_b[j]);
            if (lane == 0) {
                smem_a[warp][j] = sa;
                smem_b[warp][j] = sb;
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < t_cnt) {
        float va = smem_a[0][lane];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            va += smem_a[w][lane];
        }
        write_epilogue(false, row, t0 + lane, nrows, va, dt, a, gate, beta);
    } else if (warp == 1 && lane < t_cnt) {
        float vb = smem_b[0][lane];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            vb += smem_b[w][lane];
        }
        write_epilogue(true, row, t0 + lane, nrows, vb, dt, a, gate, beta);
    }
}

static bool weight_eligible(const ggml_tensor * w, const ggml_tensor * y) {
    if (w == nullptr || y == nullptr) {
        return false;
    }
    if (w->type != GGML_TYPE_Q8_0 || w->buffer == nullptr ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            w->nb[0] != sizeof(block_q8_0) || w->ne[0] < QK8_0 || (w->ne[0] % QK8_0) != 0 ||
            w->ne[1] <= 0 || w->ne[1] > INT_MAX || w->ne[2] != 1 || w->ne[3] != 1 ||
            (w->nb[1] % sizeof(block_q8_0)) != 0 || ((uintptr_t) w->data & 1u) != 0) {
        return false;
    }
    const int64_t T = y->ne[1];
    if (y->type != GGML_TYPE_F32 || y->ne[0] != w->ne[0] || T < 1 || T > GDNG_FAST_MAX_T ||
            y->ne[2] != 1 || y->ne[3] != 1 || y->nb[0] != sizeof(float) ||
            (y->nb[1] % sizeof(float)) != 0 || ((uintptr_t) y->data & 3u) != 0) {
        return false;
    }
    return true;
}

template <int NWARPS, int TB, int MINB>
static void launch_row(
        cudaStream_t       stream,
        const block_q8_0 * w_alpha,
        const block_q8_0 * w_beta,
        const float      * y_f32,
        const float      * dt,
        const float      * a,
        float            * gate,
        float            * beta,
        int                nb,
        int64_t            stride_row_alpha,
        int64_t            stride_row_beta,
        int64_t            stride_col_y_f32,
        int                nrows,
        int                T) {
    const dim3 grid((unsigned) (2 * nrows), (unsigned) ((T + TB - 1) / TB), 1);
    const dim3 block(WARP_SIZE, NWARPS, 1);
    k_gdng_fast_row<NWARPS, TB, MINB><<<grid, block, 0, stream>>>(
        w_alpha, w_beta, y_f32, dt, a, gate, beta,
        nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, nrows, T);
}

template <int NWARPS, int TB, int MINB>
static void launch_paired(
        cudaStream_t       stream,
        const block_q8_0 * w_alpha,
        const block_q8_0 * w_beta,
        const float      * y_f32,
        const float      * dt,
        const float      * a,
        float            * gate,
        float            * beta,
        int                nb,
        int64_t            stride_row_alpha,
        int64_t            stride_row_beta,
        int64_t            stride_col_y_f32,
        int                nrows,
        int                T) {
    const dim3 grid((unsigned) nrows, (unsigned) ((T + TB - 1) / TB), 1);
    const dim3 block(WARP_SIZE, NWARPS, 1);
    k_gdng_fast_paired<NWARPS, TB, MINB><<<grid, block, 0, stream>>>(
        w_alpha, w_beta, y_f32, dt, a, gate, beta,
        nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, nrows, T);
}

} // namespace gdng_fast

bool ggml_cuda_gdng_fast_can_use(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor *               w_alpha,
        const ggml_tensor *               w_beta,
        const ggml_tensor *               y) {
    if (!ggml_cuda_gdng_fast_enabled() || !ggml_cuda_q8a16_enabled()) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_AMPERE || dev.warp_size != 32) {
        return false;
    }
    return gdng_fast::weight_eligible(w_alpha, y) && gdng_fast::weight_eligible(w_beta, y);
}

bool ggml_cuda_gdng_fast_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         w_alpha,
        int64_t                     row_off_alpha,
        const ggml_tensor *         w_beta,
        int64_t                     row_off_beta,
        int64_t                     nrows,
        const ggml_tensor *         y,
        const ggml_tensor *         dt,
        const ggml_tensor *         a,
        float *                     gate_dst,
        float *                     beta_dst) {
    if (!ggml_cuda_gdng_fast_can_use(ctx, w_alpha, w_beta, y)) {
        return false;
    }
    const int64_t K  = w_alpha->ne[0];
    const int     T  = (int) y->ne[1];
    const int     nb = (int) (K / QK8_0);
    if (nrows < 1 || nrows > 1024 || T < 1 || T > GDNG_FAST_MAX_T || nb < 1) {
        return false;
    }
    if (row_off_alpha < 0 || row_off_alpha + nrows > w_alpha->ne[1] ||
            row_off_beta < 0 || row_off_beta + nrows > w_beta->ne[1]) {
        return false;
    }

    const int64_t stride_row_alpha = (int64_t) (w_alpha->nb[1] / sizeof(block_q8_0));
    const int64_t stride_row_beta  = (int64_t) (w_beta->nb[1]  / sizeof(block_q8_0));
    const int64_t stride_col_y_f32 = (int64_t) (y->nb[1] / sizeof(float));

    const block_q8_0 * wa_ptr = (const block_q8_0 *) w_alpha->data + row_off_alpha * stride_row_alpha;
    const block_q8_0 * wb_ptr = (const block_q8_0 *) w_beta->data  + row_off_beta  * stride_row_beta;
    if (((uintptr_t) wa_ptr & 1u) != 0 || ((uintptr_t) wb_ptr & 1u) != 0) {
        return false;
    }

    const float * y_f32  = (const float *) y->data;
    const float * dt_ptr = (const float *) dt->data;
    const float * a_ptr  = (const float *) a->data;
    cudaStream_t  stream = ctx.stream();

    const int mode = ggml_cuda_gdng_fast_mode();

    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[GDNG-FAST] engaged (mode=%d, K=%lld, nrows=%lld, T=%d, wide=%d)\n",
                      mode, (long long) K, (long long) nrows, T, ggml_cuda_gdng_fast_wide_enabled() ? 1 : 0);
    }
    g_gdng_fast_launches.fetch_add(1, std::memory_order_relaxed);

    if (mode == 2) {
        switch (T) {
            case 1:  gdng_fast::launch_row<8, 1, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 2:  gdng_fast::launch_row<8, 2, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 3:  gdng_fast::launch_row<8, 3, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 4:  gdng_fast::launch_row<8, 4, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            default: gdng_fast::launch_row<8, 8, 3>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
        }
    } else if (mode == 3) {
        switch (T) {
            case 1:  gdng_fast::launch_paired<8, 1, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 2:  gdng_fast::launch_paired<8, 2, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 3:  gdng_fast::launch_paired<8, 3, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            default: gdng_fast::launch_paired<8, 4, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
        }
    } else if (mode == 4) {
        switch (T) {
            case 1:  gdng_fast::launch_row<4, 1, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 2:  gdng_fast::launch_row<4, 2, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 3:  gdng_fast::launch_row<4, 3, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 4:  gdng_fast::launch_row<4, 4, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            default: gdng_fast::launch_row<4, 8, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
        }
    } else if (mode == 5) {
        switch (T) {
            case 1:  gdng_fast::launch_row<4, 1, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 2:  gdng_fast::launch_row<4, 2, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 3:  gdng_fast::launch_row<4, 3, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            default: gdng_fast::launch_row<4, 4, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
        }
    } else {
        // Auto-tuned default (mode == 1): 4-warp TB=4 for T <= 4 and T > 8, 4-warp TB=4 for T = 5..8 (192 CTAs on 27B)
        switch (T) {
            case 1:  gdng_fast::launch_row<4, 1, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 2:  gdng_fast::launch_row<4, 2, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            case 3:  gdng_fast::launch_row<4, 3, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
            default: gdng_fast::launch_row<4, 4, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y_f32, (int) nrows, T); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
