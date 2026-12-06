// BF16 Tensor Core HILO loop-gate kernels (down + apply) for G=1..4 gates on sm_86.
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with HILO activation split (~FP32 precision).
// See inklg-tc.cuh for interface.

#include "inklg-tc.cuh"
#include "inklg-tc-exact.cuh"
#include "inkglue.cuh"

#include <atomic>
#include <cstdlib>
#include <cuda_bf16.h>

namespace {

constexpr int LGTC_CHUNKS = 16;
constexpr int LGTC_MAX_T  = 8;
constexpr int LGTC_MAX_R  = 128;

struct lgtc_args {
    const char * x[INK_MULTI_MAX];
    const char * m[INK_MULTI_MAX];
    int64_t      x_nb1[INK_MULTI_MAX];
    int64_t      m_nb1[INK_MULTI_MAX];
    const void * down[INK_MULTI_MAX];
    const void * gain[INK_MULTI_MAX];
    const void * forget[INK_MULTI_MAX];
    float      * dst[INK_MULTI_MAX];
    float        eps[INK_MULTI_MAX];
};

static bool lgtc_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_INK_LG_TC");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

static __device__ __forceinline__ void lgtc_mma_bf16(float (&c)[4],
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void lgtc_f2_hilo(const float2 v, uint32_t & hi, uint32_t & lo) {
#ifdef AMPERE_MMA_AVAILABLE
    const __nv_bfloat162 bh = __float22bfloat162_rn(v);
    const float2 fh = __bfloat1622float2(bh);
    const __nv_bfloat162 bl = __floats2bfloat162_rn(v.x - fh.x, v.y - fh.y);
    hi = *reinterpret_cast<const uint32_t *>(&bh);
    lo = *reinterpret_cast<const uint32_t *>(&bl);
#else
    GGML_UNUSED_VARS(v);
    hi = 0u;
    lo = 0u;
    NO_DEVICE_CODE;
#endif
}

// Grid: (R / 16, 2 * LGTC_CHUNKS / DWARPS, G), Block: 32 * DWARPS.
// DWARPS=2 for G=1 (64 CTAs on 82 SMs), DWARPS=4 for G>=2 (96 CTAs).
template <int DWARPS>
static __global__ void __launch_bounds__(DWARPS * WARP_SIZE, 4)
k_ink_lg_tc_down(const lgtc_args a, float * __restrict__ part_all, const int n, const int R, const int T) {
#ifdef AMPERE_MMA_AVAILABLE
    const int g     = blockIdx.z;
    const int r0    = blockIdx.x * 16;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int ln    = lane >> 2; // 0..7
    const int c     = lane & 3;  // 0..3
    const int ch    = blockIdx.y * DWARPS + warp; // 0 .. 2*LGTC_CHUNKS - 1
    const int half  = ch / LGTC_CHUNKS;
    const int cl    = n / LGTC_CHUNKS; // multiple of 16
    const int col0  = (ch % LGTC_CHUNKS) * cl;

    const char * src    = half ? a.m[g] : a.x[g];
    const int64_t nb1   = half ? a.m_nb1[g] : a.x_nb1[g];
    const uint32_t * w0 = reinterpret_cast<const uint32_t *>(
        reinterpret_cast<const __nv_bfloat16 *>(a.down[g]) + (int64_t) (r0 + ln) * 2 * n + (int64_t) half * n + col0);
    const uint32_t * w1 = reinterpret_cast<const uint32_t *>(
        reinterpret_cast<const __nv_bfloat16 *>(a.down[g]) + (int64_t) (r0 + ln + 8) * 2 * n + (int64_t) half * n + col0);

    const bool tok_ok = ln < T;
    const float * xp  = tok_ok ? reinterpret_cast<const float *>(src + (int64_t) ln * nb1) + col0 : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ss     = 0.0f;
    const int nk = cl >> 4; // cl / 16

    for (int ks = 0; ks < nk; ++ks) {
        const int off2 = 8 * ks + c; // in uint32_t (bf16x2) units
        const uint32_t a0 = w0[off2];
        const uint32_t a1 = w1[off2];
        const uint32_t a2 = w0[off2 + 4];
        const uint32_t a3 = w1[off2 + 4];

        uint32_t bhi0 = 0, blo0 = 0, bhi1 = 0, blo1 = 0;
        if (tok_ok) {
            const float2 v0 = *reinterpret_cast<const float2 *>(xp + 16 * ks + 2 * c);
            const float2 v1 = *reinterpret_cast<const float2 *>(xp + 16 * ks + 8 + 2 * c);
            if (r0 == 0) {
                ss = fmaf(v0.x, v0.x, ss);
                ss = fmaf(v0.y, v0.y, ss);
                ss = fmaf(v1.x, v1.x, ss);
                ss = fmaf(v1.y, v1.y, ss);
            }
            lgtc_f2_hilo(v0, bhi0, blo0);
            lgtc_f2_hilo(v1, bhi1, blo1);
        }
        lgtc_mma_bf16(acc, a0, a1, a2, a3, bhi0, bhi1);
        lgtc_mma_bf16(acc, a0, a1, a2, a3, blo0, blo1);
    }

    float * part = part_all + (int64_t) g * T * 2 * LGTC_CHUNKS * (R + 1);
    const int t0 = 2 * c;
    const int t1 = 2 * c + 1;
    if (t0 < T) {
        float * p0 = part + ((int64_t) t0 * 2 * LGTC_CHUNKS + ch) * (R + 1);
        p0[r0 + ln]     = acc[0];
        p0[r0 + ln + 8] = acc[2];
    }
    if (t1 < T) {
        float * p1 = part + ((int64_t) t1 * 2 * LGTC_CHUNKS + ch) * (R + 1);
        p1[r0 + ln]     = acc[1];
        p1[r0 + ln + 8] = acc[3];
    }
    if (r0 == 0) {
        ss += __shfl_xor_sync(0xFFFFFFFF, ss, 1);
        ss += __shfl_xor_sync(0xFFFFFFFF, ss, 2);
        if (c == 0 && tok_ok) {
            part[((int64_t) ln * 2 * LGTC_CHUNKS + ch) * (R + 1) + R] = ss;
        }
    }
#else
    GGML_UNUSED_VARS(a, part_all, n, R, T);
    NO_DEVICE_CODE;
#endif
}

// Grid: ((n + 16*AWARPS - 1) / (16*AWARPS), G, 1), Block: 32 * AWARPS.
// AWARPS=2 for G=1 (72 CTAs on 82 SMs), AWARPS=4 for G>=2 (108 CTAs).
template <int AWARPS>
static __global__ void __launch_bounds__(AWARPS * WARP_SIZE, 4)
k_ink_lg_tc_apply(const lgtc_args a, const float * __restrict__ part_all, const int n, const int R, const int T) {
#ifdef AMPERE_MMA_AVAILABLE
    const int g = blockIdx.y;
    const float * __restrict__ part = part_all + (int64_t) g * T * 2 * LGTC_CHUNKS * (R + 1);
    const float eps = a.eps[g];

    __shared__ float    s_rs[2 * LGTC_MAX_T];
    __shared__ uint32_t s_ghi[LGTC_MAX_T][LGTC_MAX_R / 2];
    __shared__ uint32_t s_glo[LGTC_MAX_T][LGTC_MAX_R / 2];
    __shared__ float    s_ag[AWARPS][LGTC_MAX_T][17];
    __shared__ float    s_af[AWARPS][LGTC_MAX_T][17];

    // 1. Reduce RMS inverse norms
    for (int j = threadIdx.x; j < 2 * T; j += blockDim.x) {
        const float * p = part + ((int64_t) (j >> 1) * 2 * LGTC_CHUNKS + (j & 1) * LGTC_CHUNKS) * (R + 1);
        float s = 0.0f;
#pragma unroll
        for (int ch = 0; ch < LGTC_CHUNKS; ++ch) {
            s += p[ch * (R + 1) + R];
        }
        s_rs[j] = rsqrtf(s / n + eps);
    }
    __syncthreads();

    // 2. Reduce g[t, r] in pairs and store BF16 HILO directly in SMEM
    const int half_R = R >> 1;
    for (int j = threadIdx.x; j < T * half_R; j += blockDim.x) {
        const int t  = j / half_R;
        const int rp = j - t * half_R;
        const int r  = 2 * rp;
        const float * p = part + (int64_t) t * 2 * LGTC_CHUNKS * (R + 1) + r;
        float gx0 = 0.0f, gm0 = 0.0f, gx1 = 0.0f, gm1 = 0.0f;
#pragma unroll
        for (int ch = 0; ch < LGTC_CHUNKS; ++ch) {
            const float * px = p + ch * (R + 1);
            const float * pm = p + (LGTC_CHUNKS + ch) * (R + 1);
            gx0 += px[0]; gx1 += px[1];
            gm0 += pm[0]; gm1 += pm[1];
        }
        const float rx = s_rs[2 * t], rm = s_rs[2 * t + 1];
        uint32_t hi, lo;
        lgtc_f2_hilo(make_float2(rx * gx0 + rm * gm0, rx * gx1 + rm * gm1), hi, lo);
        s_ghi[t][rp] = hi;
        s_glo[t][rp] = lo;
    }
    __syncthreads();

    // 3. Per-warp BF16 HILO Tensor Core GEMM for 16 output rows x T tokens (gain + forget)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ln   = lane >> 2;
    const int c    = lane & 3;
    const int i0   = (blockIdx.x * AWARPS + warp) * 16;
    if (i0 >= n) {
        return;
    }
    const int r_lo = min(i0 + ln,     n - 1);
    const int r_hi = min(i0 + ln + 8, n - 1);

    const uint32_t * wg0 = reinterpret_cast<const uint32_t *>(reinterpret_cast<const __nv_bfloat16 *>(a.gain[g])   + (int64_t) r_lo * R);
    const uint32_t * wg1 = reinterpret_cast<const uint32_t *>(reinterpret_cast<const __nv_bfloat16 *>(a.gain[g])   + (int64_t) r_hi * R);
    const uint32_t * wf0 = reinterpret_cast<const uint32_t *>(reinterpret_cast<const __nv_bfloat16 *>(a.forget[g]) + (int64_t) r_lo * R);
    const uint32_t * wf1 = reinterpret_cast<const uint32_t *>(reinterpret_cast<const __nv_bfloat16 *>(a.forget[g]) + (int64_t) r_hi * R);

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float af[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nk = R >> 4;
    const bool tok_ok = ln < T;

    for (int ks = 0; ks < nk; ++ks) {
        const int off2 = 8 * ks + c;
        const uint32_t bhi0 = tok_ok ? s_ghi[ln][off2]     : 0u;
        const uint32_t bhi1 = tok_ok ? s_ghi[ln][off2 + 4] : 0u;
        const uint32_t blo0 = tok_ok ? s_glo[ln][off2]     : 0u;
        const uint32_t blo1 = tok_ok ? s_glo[ln][off2 + 4] : 0u;

        const uint32_t ga0 = wg0[off2], ga1 = wg1[off2], ga2 = wg0[off2 + 4], ga3 = wg1[off2 + 4];
        lgtc_mma_bf16(ag, ga0, ga1, ga2, ga3, bhi0, bhi1);
        lgtc_mma_bf16(ag, ga0, ga1, ga2, ga3, blo0, blo1);

        const uint32_t fa0 = wf0[off2], fa1 = wf1[off2], fa2 = wf0[off2 + 4], fa3 = wf1[off2 + 4];
        lgtc_mma_bf16(af, fa0, fa1, fa2, fa3, bhi0, bhi1);
        lgtc_mma_bf16(af, fa0, fa1, fa2, fa3, blo0, blo1);
    }

    // 4. Coalesced epilogue via per-warp SMEM transpose (16 consecutive rows x 2 tokens per step = 32 lanes active!)
    const int t0 = 2 * c, t1 = 2 * c + 1;
    if (t0 < T) {
        s_ag[warp][t0][ln]     = ag[0]; s_ag[warp][t0][ln + 8] = ag[2];
        s_af[warp][t0][ln]     = af[0]; s_af[warp][t0][ln + 8] = af[2];
    }
    if (t1 < T) {
        s_ag[warp][t1][ln]     = ag[1]; s_ag[warp][t1][ln + 8] = ag[3];
        s_af[warp][t1][ln]     = af[1]; s_af[warp][t1][ln + 8] = af[3];
    }
    __syncwarp();

    const int half_w = lane >> 4; // 0 or 1
    const int row_l  = lane & 15; // 0..15
    const int row    = i0 + row_l;
    if (row < n) {
        const char * x_base = a.x[g];
        const char * m_base = a.m[g];
        const int64_t x_nb1 = a.x_nb1[g];
        const int64_t m_nb1 = a.m_nb1[g];
        float * dst = a.dst[g];
        for (int t = half_w; t < T; t += 2) {
            const float xi = reinterpret_cast<const float *>(x_base + (int64_t) t * x_nb1)[row];
            const float mi = reinterpret_cast<const float *>(m_base + (int64_t) t * m_nb1)[row];
            const float fv = s_af[warp][t][row_l];
            const float gv = s_ag[warp][t][row_l];
            dst[(int64_t) t * n + row] = (xi - tanhf(fv) * xi) + tanhf(gv) * mi;
        }
    }
#else
    GGML_UNUSED_VARS(a, part_all, n, R, T);
    NO_DEVICE_CODE;
#endif
}

static bool lgtc_launch_common(ggml_backend_cuda_context & ctx, ggml_tensor * const * gates, int G) {
    if (!lgtc_enabled() || G < 1 || G > INK_MULTI_MAX) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false;
    }
    const ggml_tensor * g0 = gates[0];
    const ggml_type wt = g0->src[2]->type;
    if (wt != GGML_TYPE_BF16) {
        return false;
    }
    const int n = (int) g0->src[0]->ne[0];
    const int T = (int) g0->src[0]->ne[1];
    const int R = (int) g0->src[2]->ne[1];
    if (T < 1 || T > LGTC_MAX_T || R < 16 || R > LGTC_MAX_R || (R % 16) != 0 ||
            n < 16 * LGTC_CHUNKS || (n % (16 * LGTC_CHUNKS)) != 0) {
        return false;
    }

    lgtc_args a{};
    for (int k = 0; k < G; ++k) {
        const ggml_tensor * d = gates[k];
        if (d->op != GGML_OP_LOOP_GATE || d->type != GGML_TYPE_F32 || !ggml_is_contiguous(d) ||
                d->src[0]->type != GGML_TYPE_F32 || d->src[1]->type != GGML_TYPE_F32 ||
                d->src[0]->ne[0] != n || d->src[0]->ne[1] != T || d->src[2]->ne[1] != R ||
                d->src[2]->type != GGML_TYPE_BF16 || d->src[3]->type != GGML_TYPE_BF16 || d->src[4]->type != GGML_TYPE_BF16) {
            return false;
        }
        if (((uintptr_t) d->src[0]->data & 7) != 0 || (d->src[0]->nb[1] & 7) != 0 ||
            ((uintptr_t) d->src[1]->data & 7) != 0 || (d->src[1]->nb[1] & 7) != 0 ||
            ((uintptr_t) d->src[2]->data & 3) != 0 || ((uintptr_t) d->src[3]->data & 3) != 0 ||
            ((uintptr_t) d->src[4]->data & 3) != 0) {
            return false;
        }
        a.x[k]      = (const char *) d->src[0]->data;
        a.m[k]      = (const char *) d->src[1]->data;
        a.x_nb1[k]  = d->src[0]->nb[1];
        a.m_nb1[k]  = d->src[1]->nb[1];
        a.down[k]   = d->src[2]->data;
        a.gain[k]   = d->src[3]->data;
        a.forget[k] = d->src[4]->data;
        a.dst[k]    = (float *) d->data;
        a.eps[k]    = ggml_get_op_params_f32(d, 0);
    }

    if (inklg_tc_exact::enabled()) {
        inklg_tc_exact::lgtc_exact_args ea{};
        for (int k = 0; k < G; ++k) {
            ea.x[k] = a.x[k]; ea.m[k] = a.m[k]; ea.x_nb1[k] = a.x_nb1[k]; ea.m_nb1[k] = a.m_nb1[k];
            ea.down[k] = a.down[k]; ea.gain[k] = a.gain[k]; ea.forget[k] = a.forget[k];
            ea.dst[k] = a.dst[k]; ea.eps[k] = a.eps[k];
        }
        inklg_tc_exact::launch(ctx, ea, G, n, R, T);
        return true;
    }
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) G * T * 2 * LGTC_CHUNKS * (R + 1));
    cudaStream_t stream = ctx.stream();
    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("ENGAGED GGML_CUDA_INK_LG_TC: k_ink_lg_tc first launch T=%d G=%d n=%d R=%d\n",
            T, G, n, R);
    }
    if (G == 1) {
        k_ink_lg_tc_down<2><<<dim3(R / 16, 2 * LGTC_CHUNKS / 2, 1), 2 * WARP_SIZE, 0, stream>>>(a, part.get(), n, R, T);
        k_ink_lg_tc_apply<2><<<dim3((n + 31) / 32, 1, 1), 2 * WARP_SIZE, 0, stream>>>(a, part.get(), n, R, T);
    } else {
        k_ink_lg_tc_down<4><<<dim3(R / 16, 2 * LGTC_CHUNKS / 4, G), 4 * WARP_SIZE, 0, stream>>>(a, part.get(), n, R, T);
        k_ink_lg_tc_apply<4><<<dim3((n + 63) / 64, G, 1), 4 * WARP_SIZE, 0, stream>>>(a, part.get(), n, R, T);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace

bool ggml_cuda_ink_lg_tc_try_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * arr[1] = { dst };
    return lgtc_launch_common(ctx, arr, 1);
}

bool ggml_cuda_ink_lg_tc_try_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * gates, int G) {
    return lgtc_launch_common(ctx, gates, G);
}
