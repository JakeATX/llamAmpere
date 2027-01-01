// Coalesced float4 multi-row multi-warp Ampere (SM >= 8.0) Q8_0 GDN gate projection + epilogue (T = 1..32).
//
// Each warp loads 4 contiguous block_q8_0 blocks (128 elements) against 128-bit float4 activation loads
// (y_f32 loaded ONCE per step and reused across R output rows), cutting y_f32 L1/L2 traffic by R*x
// and LDG issue count by 4*R*x while keeping exact FP32 activation arithmetic and extending fused
// Q8_0 GDN gates from T <= 8 up to T <= 32 (covering 4-user speculative verify batches).
//
// Switch: GGML_CUDA_GDNG_FAST=0|1|2|3|4|5 (default 1 = auto-tuned; 0 = the legacy gate kernel, also with LLAMA_DEFAULTS=legacy; 2..5 force a variant).
// The kernel reads plain Q8_0 gate weights, so it needs the Q8P repack to leave the GDN gates alone: GGML_CUDA_GDNG_FAST on
// therefore also turns that exclusion on (see ggml_cuda_q8p_gdng_keep_plain in q8p.cu).

#include "gdn-gates-fast.cuh"
#include "q8a16.cuh"
#include "ggml-defaults.h"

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
        return ggml_defaults_legacy() ? 0 : 1; // FP32 activations at every batch size, same speed as the legacy path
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

static __device__ __forceinline__ void cvt4_s8_f32(const uint32_t q, float (&f)[4]) {
    const uint32_t u = q ^ 0x80808080u;
    f[0] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f;
    f[1] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f;
    f[2] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - 8388736.0f;
    f[3] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - 8388736.0f;
}

static __device__ __forceinline__ uint32_t ldg_u32_b2(const int8_t * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    const uint32_t lo = (uint32_t) __ldg(p16);
    const uint32_t hi = (uint32_t) __ldg(p16 + 1);
    return lo | (hi << 16);
}

// Multi-row float4-activation Q8_0 GDN gates kernel.
// Grid: (ceil(2*nrows / R), ceil(T / TB), 1), Block: (32, NWARPS, 1).
// Each warp loads 4 block_q8_0 (128 elements) per K-step via 128-bit float4 y_f32 loads,
// reusing y_f32 across R output rows.
template <int R, int NWARPS, int TB, int MINB>
static __global__ void __launch_bounds__(NWARPS * WARP_SIZE, MINB) k_gdng_fast_f4(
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
        const int64_t                   stride_col_y4,
        const int                       nrows,
        const int                       T_total) {
    static_assert(WARP_SIZE == 32, "gdn-gates-fast requires 32-lane warps");
    static_assert(R == 1 || R == 2 || R == 4, "unsupported R");
    static_assert(NWARPS == 4 || NWARPS == 8, "unsupported NWARPS");
    static_assert(TB >= 1 && TB <= 4, "unsupported TB");

    const int total_rows = 2 * nrows;
    const int row0       = (int) blockIdx.x * R;
    const int t0         = (int) blockIdx.y * TB;
    const int t_cnt      = (T_total - t0 < TB) ? (T_total - t0) : TB;
    const int lane       = (int) threadIdx.x;
    const int warp       = (int) threadIdx.y;
    const int b_in_4     = lane >> 3;       // 0..3: which block_q8_0 inside the 4-block group
    const int iq4        = (lane & 7) * 4;  // 0, 4, ..., 28: byte offset inside qs[32]

    const block_q8_0 * w_rows[R];
    bool row_live[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int gidx = row0 + r;
        row_live[r] = (gidx < total_rows);
        const int safe_g = row_live[r] ? gidx : 0;
        const bool is_b  = safe_g >= nrows;
        const int  lr    = is_b ? (safe_g - nrows) : safe_g;
        w_rows[r] = is_b ? (w_beta + (int64_t) lr * stride_row_beta)
                         : (w_alpha + (int64_t) lr * stride_row_alpha);
    }

    const float4 * y4_base = (const float4 *) y_f32 + (int64_t) t0 * stride_col_y4 + lane;

    float acc[R][TB];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < TB; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    const int nb4 = nb >> 2;
    if (t_cnt == TB) {
        for (int ib4 = warp; ib4 < nb4; ib4 += NWARPS) {
            const float4 * yp = y4_base + (int64_t) ib4 * 32;
            float4 xv[TB];
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                xv[j] = __ldg(yp + (int64_t) j * stride_col_y4);
            }
            const int ib = (ib4 << 2) + b_in_4;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row_live[r]) {
                    const block_q8_0 * bw = w_rows[r] + ib;
                    const uint32_t q32 = ldg_u32_b2(bw->qs + iq4);
                    const float    d   = __half2float(__ldg(&bw->d));
                    float wf[4];
                    cvt4_s8_f32(q32, wf);
#pragma unroll
                    for (int j = 0; j < TB; ++j) {
                        float p = wf[0] * xv[j].x;
                        p = fmaf(wf[1], xv[j].y, p);
                        p = fmaf(wf[2], xv[j].z, p);
                        p = fmaf(wf[3], xv[j].w, p);
                        acc[r][j] = fmaf(d, p, acc[r][j]);
                    }
                }
            }
        }
        // Tail when nb % 4 != 0
        if (warp == 0 && (nb & 3) != 0) {
            const int ib = (nb4 << 2) + b_in_4;
            if (ib < nb) {
                const float4 * yp = y4_base + (int64_t) nb4 * 32;
                float4 xv[TB];
#pragma unroll
                for (int j = 0; j < TB; ++j) {
                    xv[j] = __ldg(yp + (int64_t) j * stride_col_y4);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (row_live[r]) {
                        const block_q8_0 * bw = w_rows[r] + ib;
                        const uint32_t q32 = ldg_u32_b2(bw->qs + iq4);
                        const float    d   = __half2float(__ldg(&bw->d));
                        float wf[4];
                        cvt4_s8_f32(q32, wf);
#pragma unroll
                        for (int j = 0; j < TB; ++j) {
                            float p = wf[0] * xv[j].x;
                            p = fmaf(wf[1], xv[j].y, p);
                            p = fmaf(wf[2], xv[j].z, p);
                            p = fmaf(wf[3], xv[j].w, p);
                            acc[r][j] = fmaf(d, p, acc[r][j]);
                        }
                    }
                }
            }
        }
    } else {
        for (int ib4 = warp; ib4 < nb4; ib4 += NWARPS) {
            const float4 * yp = y4_base + (int64_t) ib4 * 32;
            float4 xv[TB];
#pragma unroll
            for (int j = 0; j < TB; ++j) {
                if (j < t_cnt) {
                    xv[j] = __ldg(yp + (int64_t) j * stride_col_y4);
                }
            }
            const int ib = (ib4 << 2) + b_in_4;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row_live[r]) {
                    const block_q8_0 * bw = w_rows[r] + ib;
                    const uint32_t q32 = ldg_u32_b2(bw->qs + iq4);
                    const float    d   = __half2float(__ldg(&bw->d));
                    float wf[4];
                    cvt4_s8_f32(q32, wf);
#pragma unroll
                    for (int j = 0; j < TB; ++j) {
                        if (j < t_cnt) {
                            float p = wf[0] * xv[j].x;
                            p = fmaf(wf[1], xv[j].y, p);
                            p = fmaf(wf[2], xv[j].z, p);
                            p = fmaf(wf[3], xv[j].w, p);
                            acc[r][j] = fmaf(d, p, acc[r][j]);
                        }
                    }
                }
            }
        }
        if (warp == 0 && (nb & 3) != 0) {
            const int ib = (nb4 << 2) + b_in_4;
            if (ib < nb) {
                const float4 * yp = y4_base + (int64_t) nb4 * 32;
                float4 xv[TB];
#pragma unroll
                for (int j = 0; j < TB; ++j) {
                    if (j < t_cnt) {
                        xv[j] = __ldg(yp + (int64_t) j * stride_col_y4);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (row_live[r]) {
                        const block_q8_0 * bw = w_rows[r] + ib;
                        const uint32_t q32 = ldg_u32_b2(bw->qs + iq4);
                        const float    d   = __half2float(__ldg(&bw->d));
                        float wf[4];
                        cvt4_s8_f32(q32, wf);
#pragma unroll
                        for (int j = 0; j < TB; ++j) {
                            if (j < t_cnt) {
                                float p = wf[0] * xv[j].x;
                                p = fmaf(wf[1], xv[j].y, p);
                                p = fmaf(wf[2], xv[j].z, p);
                                p = fmaf(wf[3], xv[j].w, p);
                                acc[r][j] = fmaf(d, p, acc[r][j]);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ float smem[NWARPS][R][TB];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < TB; ++j) {
            if (j < t_cnt) {
                const float s = warp_reduce_sum<WARP_SIZE>(acc[r][j]);
                if (lane == 0) {
                    smem[warp][r][j] = s;
                }
            }
        }
    }
    __syncthreads();

    if (warp < R && lane < t_cnt) {
        const int gidx = row0 + warp;
        if (gidx < total_rows) {
            float val = smem[0][warp][lane];
#pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                val += smem[w][warp][lane];
            }
            const bool is_b = gidx >= nrows;
            const int  lr   = is_b ? (gidx - nrows) : gidx;
            write_epilogue(is_b, lr, t0 + lane, nrows, val, dt, a, gate, beta);
        }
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
            (y->nb[1] % 16) != 0 || ((uintptr_t) y->data & 15u) != 0) {
        return false;
    }
    return true;
}

template <int R, int NWARPS, int TB, int MINB>
static void launch_f4(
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
        int64_t            stride_col_y4,
        int                nrows,
        int                T) {
    const dim3 grid((unsigned) ((2 * nrows + R - 1) / R), (unsigned) ((T + TB - 1) / TB), 1);
    const dim3 block(WARP_SIZE, NWARPS, 1);
    k_gdng_fast_f4<R, NWARPS, TB, MINB><<<grid, block, 0, stream>>>(
        w_alpha, w_beta, y_f32, dt, a, gate, beta,
        nb, stride_row_alpha, stride_row_beta, stride_col_y4, nrows, T);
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
    const int64_t stride_col_y4    = (int64_t) (y->nb[1] / sizeof(float4));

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
        GGML_LOG_INFO("[GDNG-FAST] engaged (v2-f4 mode=%d, K=%lld, nrows=%lld, T=%d, wide=%d)\n",
                      mode, (long long) K, (long long) nrows, T, ggml_cuda_gdng_fast_wide_enabled() ? 1 : 0);
    }
    g_gdng_fast_launches.fetch_add(1, std::memory_order_relaxed);

    if (mode == 2) {
        // R=2, NWARPS=8, TB=4 (MINB=2 -> 0 spills)
        switch (T) {
            case 1:  gdng_fast::launch_f4<2, 8, 1, 3>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            case 2:  gdng_fast::launch_f4<2, 8, 2, 3>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            case 3:  gdng_fast::launch_f4<2, 8, 3, 2>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            default: gdng_fast::launch_f4<2, 8, 4, 2>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
        }
    } else if (mode == 3) {
        // R=4, NWARPS=4, TB=4 (4x y_f32 reuse)
        switch (T) {
            case 1:  gdng_fast::launch_f4<4, 4, 1, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            case 2:  gdng_fast::launch_f4<4, 4, 2, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            case 3:  gdng_fast::launch_f4<4, 4, 3, 3>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            default: gdng_fast::launch_f4<4, 4, 4, 3>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
        }
    } else if (mode == 4) {
        // R=4, NWARPS=8, TB=2 (4x y_f32 reuse, 96 CTAs at T=8)
        switch (T) {
            case 1:  gdng_fast::launch_f4<4, 8, 1, 2>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            default: gdng_fast::launch_f4<4, 8, 2, 2>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
        }
    } else if (mode == 5) {
        // R=1, NWARPS=4, TB=4 control (float4 loads, 1 row/CTA)
        switch (T) {
            case 1:  gdng_fast::launch_f4<1, 4, 1, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            case 2:  gdng_fast::launch_f4<1, 4, 2, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            case 3:  gdng_fast::launch_f4<1, 4, 3, 6>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            default: gdng_fast::launch_f4<1, 4, 4, 4>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
        }
    } else {
        // mode == 1 (auto default): measured Ampere sm_86 winner at every token width T=1..32
        //   T <= 8 : R=2, NWARPS=8, TB=min(T,4)  (-10% at T=1, -19% at T=4, -27% at T=6, -33% at T=8)
        //   T >  8 : R=4, NWARPS=8, TB=2         (-39% at T=16, -40% at T=24 vs merged, plus avoids 240+ unfused launches)
        if (T <= 8) {
            switch (T) {
                case 1:  gdng_fast::launch_f4<2, 8, 1, 3>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
                case 2:  gdng_fast::launch_f4<2, 8, 2, 3>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
                case 3:  gdng_fast::launch_f4<2, 8, 3, 2>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
                default: gdng_fast::launch_f4<2, 8, 4, 2>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T); break;
            }
        } else {
            gdng_fast::launch_f4<4, 8, 2, 2>(stream, wa_ptr, wb_ptr, y_f32, dt_ptr, a_ptr, gate_dst, beta_dst, nb, stride_row_alpha, stride_row_beta, stride_col_y4, (int) nrows, T);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
