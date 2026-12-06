// [Q4-HC-Q8-EXACT] 0-ULP bit-exact Ampere Q8_0 hyper-connection fusion for T = 1..8 tokens.
//
// 0-ULP Contract vs unfused CUDA baseline (dsv4_hc_post + scalar rms_norm_f32 + mul + k_q8a16 + scale/silu/sigmoid +
// dsv4_hc_pre_gated) across T = 1..8:
//   - Requires scalar rms_norm_f32 order (GGML_CUDA_RMS_NORM_VEC=0, default) and k_q8a16 matvec order
//     (GGML_CUDA_Q8A16=1, T <= GGML_CUDA_Q8A16_MAXT, default 8, with GGML_CUDA_Q8TC=0 as in qwen4exp defaults).
//   - Eligibility cleanly declines (so caller falls back to unfused) when GGML_CUDA_Q8A16=0,
//     T > GGML_CUDA_Q8A16_MAXT, or GGML_CUDA_RMS_NORM_VEC=1.
//   - hc_down: Stage 1 computes full-row rms_norm (identical block_reduce<SUM, 256/1024> order and optional
//              folded identity-comb hc_post) writing L2-resident xn [4*n_embd, T] and r [4, T];
//              Stage 2 runs 1 warp/row with k_q8a16's exact stride-8 Q8_0 dot order and isolated
//              scale -> silu / scale -> sigmoid -> scale epilogue.
//   - hc_up:   16 warps/CTA (4 embedding columns/CTA, 1 warp per (col, stream)), executing k_q8a16's exact
//              32-lane instruction & warp_reduce_sum<32> order, sequential s=0..3 accumulation, and optional
//              q8_1 or Q4_HC_AIPREP H256 rotated int8 epilogue using per-stream pool-allocated arrival counters.

#include "hc-q8-exact.cuh"
#include "q8a16.cuh"
#include "q8p.cuh"
#include "rq4.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <type_traits>

static_assert(sizeof(block_q8_0) == 34, "hc-q8-exact: unexpected block_q8_0 size");
static_assert(QK8_0 == 32 && QK8_1 == 32, "hc-q8-exact: unexpected quant block size");

static constexpr int Q8E_MAX_T       = 8;
static constexpr int Q8E_MIN_EMBD    = 512;
static constexpr int Q8E_UP_MAX_R    = 1024;
static constexpr int Q8E_UP_SMEM_CAP = 44 * 1024; // reserves headroom for static SMEM under 48 KiB default cap
static constexpr int Q8E_UP_COLS     = 4;
static constexpr int Q8E_UP_WARPS    = 4 * Q8E_UP_COLS; // 16 warps = 512 threads/CTA

static std::atomic<int64_t> g_q8e_down_count{0};
static std::atomic<int64_t> g_q8e_up_count{0};

bool ggml_cuda_q4_hc_q8_exact_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool enabled = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_HC_Q8_EXACT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return enabled;
#endif
}

int64_t ggml_cuda_q4_hc_q8_exact_down_count() {
    return g_q8e_down_count.load(std::memory_order_relaxed);
}

int64_t ggml_cuda_q4_hc_q8_exact_up_count() {
    return g_q8e_up_count.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static bool q8e_rms_norm_vec_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_RMS_NORM_VEC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static int q8e_max_t() {
    if (!ggml_cuda_q8a16_enabled()) {
        return 0;
    }
    return std::min(Q8E_MAX_T, ggml_cuda_q8a16_max_t());
}

static bool q8e_device_ok() {
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[dev];
    return GGML_CUDA_CC_IS_NVIDIA(info.cc) && info.warp_size == 32;
}

static void q8e_log_down_once(int T, int n_embd, int R, int hc_inj, bool folded) {
    static std::atomic<bool> logged{false};
    if (!logged.load(std::memory_order_relaxed) && !logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4-HC-Q8-EXACT] engaged dsv4_hc_down Q8_0 (T=%d, n_embd=%d, R=%d, inject=%d, folded=%d)\n",
                T, n_embd, R, hc_inj != 0 ? 1 : 0, folded ? 1 : 0);
    }
}

static void q8e_log_up_once(int T, int n_embd, int R, int epilogue) {
    static std::atomic<bool> logged{false};
    if (!logged.load(std::memory_order_relaxed) && !logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4-HC-Q8-EXACT] engaged dsv4_hc_up Q8_0 (T=%d, n_embd=%d, R=%d, epilogue=%d)\n",
                T, n_embd, R, epilogue);
    }
}

// 0-cycle compiler barrier preventing nvcc -use_fast_math from contracting/reassociating across op boundaries.
static __device__ __forceinline__ float q8e_opaque(float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(v));
#endif
    return v;
}

// Exact int8x4 -> f32x4 matching q8a16_cvt4 (q8a16-kern.cuh).
static __device__ __forceinline__ void q8e_cvt4(const int q, float * f) {
    const uint32_t u = (uint32_t) q ^ 0x80808080u;
    f[0] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f;
    f[1] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f;
    f[2] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - 8388736.0f;
    f[3] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - 8388736.0f;
}

struct q8e_post_fold {
    const float * blk;
    const float * post;
    const float * res;
    float *       h;
    int64_t       sb1;
    int64_t       sp0;
    int64_t       sp1;
};

// ============================================================================
// 1. hc_down Stage 1: Full-row rms_norm (+ optional folded hc_post) -> xn, r
// ============================================================================

template <bool FOLD, int OLD_BS, int R_VIRT>
static __global__ void __launch_bounds__(OLD_BS / R_VIRT)
hc_q8_exact_down_stage(
        const float * __restrict__ x,
        const float * __restrict__ wn,
        const int                  n_embd,
        const float                eps,
        float * __restrict__       xn,
        float * __restrict__       r_out,
        const q8e_post_fold        pf) {
    constexpr int NB = OLD_BS / R_VIRT;
    constexpr int NW = NB / WARP_SIZE;
    constexpr int K_ITER = 4; // covers up to 4 * 1024 = 4096 columns in registers
    static_assert(OLD_BS % R_VIRT == 0 && NB % WARP_SIZE == 0 && (OLD_BS == 256 || OLD_BS == 1024), "bad norm layout");

    const int s      = blockIdx.x; // 0..3
    const int t      = blockIdx.y; // 0..T-1
    const int tid    = threadIdx.x;
    const int hc_dim = 4 * n_embd;

    float v[R_VIRT][K_ITER];
    float tmp[R_VIRT];

#pragma unroll
    for (int r = 0; r < R_VIRT; ++r) {
        tmp[r] = 0.0f;
#pragma unroll
        for (int k = 0; k < K_ITER; ++k) {
            const int col = tid + r * NB + k * OLD_BS;
            v[r][k] = 0.0f;
            if (col < n_embd) {
                float xi;
                if constexpr (FOLD) {
                    const float bv = pf.blk[(int64_t) t * pf.sb1 + col];
                    const float pv = pf.post[s * pf.sp0 + t * pf.sp1];
                    const float rv = pf.res[(int64_t) t * hc_dim + s * n_embd + col];
                    xi = __fmaf_rn(bv, pv, rv);
                    pf.h[(int64_t) t * hc_dim + s * n_embd + col] = xi;
                } else {
                    xi = x[(int64_t) t * hc_dim + s * n_embd + col];
                }
                v[r][k] = xi;
                tmp[r] += xi * xi;
            }
        }
    }

    __shared__ float s_sum[32];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
#pragma unroll
    for (int r = 0; r < R_VIRT; ++r) {
        tmp[r] = warp_reduce_sum<WARP_SIZE>(tmp[r]);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int r = 0; r < R_VIRT; ++r) {
            s_sum[warp_id + r * NW] = tmp[r];
        }
    }
    __syncthreads();

    float total = 0.0f;
    if (lane_id < OLD_BS / WARP_SIZE) {
        total = s_sum[lane_id];
    }
    total = warp_reduce_sum<WARP_SIZE>(total);

    const float mean  = total / n_embd;
    const float scale = rsqrtf(mean + eps);
    if (tid == 0) {
        r_out[(int64_t) t * 4 + s] = scale;
    }

    const int64_t row_off = (int64_t) t * hc_dim + (int64_t) s * n_embd;
    const float * wns = wn + (int64_t) s * n_embd;
#pragma unroll
    for (int r = 0; r < R_VIRT; ++r) {
#pragma unroll
        for (int k = 0; k < K_ITER; ++k) {
            const int col = tid + r * NB + k * OLD_BS;
            if (col < n_embd) {
                const float nrm = q8e_opaque(scale * v[r][k]);
                xn[row_off + col] = nrm * wns[col];
            }
        }
    }
}

// Fallback Stage 1 for n_embd > 4096 (matches rms_norm_f32<1024, 1, false, true>).
template <bool FOLD>
static __global__ void __launch_bounds__(1024)
hc_q8_exact_down_stage_big(
        const float * __restrict__ x,
        const float * __restrict__ wn,
        const int                  n_embd,
        const float                eps,
        float * __restrict__       xn,
        float * __restrict__       r_out,
        const q8e_post_fold        pf) {
    const int s      = blockIdx.x;
    const int t      = blockIdx.y;
    const int tid    = threadIdx.x;
    const int hc_dim = 4 * n_embd;
    const int64_t row_off = (int64_t) t * hc_dim + (int64_t) s * n_embd;

    float tmp = 0.0f;
    for (int col = tid; col < n_embd; col += 1024) {
        float xi;
        if constexpr (FOLD) {
            const float bv = pf.blk[(int64_t) t * pf.sb1 + col];
            const float pv = pf.post[s * pf.sp0 + t * pf.sp1];
            const float rv = pf.res[row_off + col];
            xi = __fmaf_rn(bv, pv, rv);
            pf.h[row_off + col] = xi;
        } else {
            xi = x[row_off + col];
        }
        tmp += xi * xi;
    }

    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
    const float mean  = tmp / n_embd;
    const float scale = rsqrtf(mean + eps);
    if (tid == 0) {
        r_out[(int64_t) t * 4 + s] = scale;
    }

    const float * src_x = FOLD ? (const float *) pf.h : x;
    const float * wns   = wn + (int64_t) s * n_embd;
    for (int col = tid; col < n_embd; col += 1024) {
        const float nrm = q8e_opaque(scale * src_x[row_off + col]);
        xn[row_off + col] = nrm * wns[col];
    }
}

// ============================================================================
// 2. hc_down Stage 2: 1 warp/row matching k_q8a16 stride-8 order + epilogue
// ============================================================================

template <int T>
static __global__ void __launch_bounds__(WARP_SIZE)
hc_q8_exact_down_rows(
        const float * __restrict__ xn,
        const char * __restrict__  wd, const int64_t sd,
        const char * __restrict__  wi, const int64_t si,
        const int                  R,
        const int                  hc_inj,
        const int                  nb,
        const int                  hc_dim,
        const float                lo_scale,
        const float                inj_scale,
        float * __restrict__       dst) {
    const int k    = (int) blockIdx.x;
    const int lane = threadIdx.x;
    const int iq   = lane & 3;

    const char * row_bytes = k < R ? (wd + (int64_t) k * sd) : (wi + (int64_t) (k - R) * si);
    const block_q8_0 * w_row = (const block_q8_0 *) row_bytes;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

#pragma unroll 2
    for (int ib = lane >> 2; ib < nb; ib += 8) {
        float4 x0[T], x1[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * xp = (const float4 *) (xn + (int64_t) t * hc_dim + (int64_t) ib * QK8_0 + iq * 8);
            x0[t] = xp[0];
            x1[t] = xp[1];
        }
        const block_q8_0 * bw = w_row + ib;
        const int   q0 = get_int_b2(bw->qs, 2 * iq + 0);
        const int   q1 = get_int_b2(bw->qs, 2 * iq + 1);
        const float d  = __half2float(bw->d);
        float f[8];
        q8e_cvt4(q0, f + 0);
        q8e_cvt4(q1, f + 4);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float p = f[0] * x0[t].x;
            p = fmaf(f[1], x0[t].y, p);
            p = fmaf(f[2], x0[t].z, p);
            p = fmaf(f[3], x0[t].w, p);
            p = fmaf(f[4], x1[t].x, p);
            p = fmaf(f[5], x1[t].y, p);
            p = fmaf(f[6], x1[t].z, p);
            p = fmaf(f[7], x1[t].w, p);
            acc[t] = fmaf(d, p, acc[t]);
        }
    }

    float out = 0.0f;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_reduce_sum<WARP_SIZE>(acc[t]);
        if (lane == t) {
            out = s;
        }
    }
    if (lane >= T) {
        return;
    }

    const float v = q8e_opaque(out);
    if (k < R) {
        const float a = q8e_opaque(__fmaf_rn(lo_scale, v, 0.0f));
        dst[(int64_t) lane * R + k] = a / (1.0f + expf(-a));
    } else {
        const float b   = q8e_opaque(__fmaf_rn(inj_scale, v, 0.0f));
        const float sig = q8e_opaque(1.0f / (1.0f + expf(-b)));
        dst[(int64_t) R * T + (int64_t) lane * hc_inj + (k - R)] = __fmaf_rn(2.0f, sig, 0.0f);
    }
}

// ============================================================================
// 3. hc_up: 1 warp/(col, stream) k_q8a16 exact + seq s=0..3 + q8_1 / AIPrep
// ============================================================================

template <bool swizzle_iq4>
static __device__ __forceinline__ void q8e_up_q8_block(const float xi, block_q8_1 * y, const int iqs) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);

    if constexpr (swizzle_iq4) {
        y->qs[2 * (iqs % 16) + iqs / 16] = q;
    } else {
        y->qs[iqs] = q;
    }
    const float sum = warp_reduce_sum<QK8_1>((float) q);
    if (iqs == 0) {
        y->ds = make_half2(d, d * sum);
    }
}

template <int T, int Q = 0>
static __global__ void __launch_bounds__(Q8E_UP_WARPS * WARP_SIZE, 2)
hc_q8_exact_up_gate(
        const float * __restrict__ x,
        const float * __restrict__ wn,
        const float * __restrict__ act,
        const float * __restrict__ r,
        const char  * __restrict__ wu,
        const int64_t              su,
        const int                  n_embd,
        const int                  R,
        const float                out_scale,
        float * __restrict__        dst,
        void * __restrict__         q_out = nullptr,
        float * __restrict__        ai_s = nullptr,
        unsigned int * __restrict__ cnt = nullptr) {
    extern __shared__ float act_s[]; // [T][R]
    __shared__ float        r_s[Q8E_MAX_T * 4];
    __shared__ float        sm_xnv[Q8E_UP_COLS][4][Q8E_MAX_T];
    __shared__ float        sm_wv[Q8E_UP_COLS][4][Q8E_MAX_T];
    __shared__ unsigned int last_s;
    GGML_UNUSED(last_s);

    const int warp      = threadIdx.x / WARP_SIZE;
    const int lane      = threadIdx.x % WARP_SIZE;
    const int col_local = warp >> 2; // 0 .. Q8E_UP_COLS - 1
    const int s         = warp & 3;  // 0 .. 3
    const int i         = blockIdx.x * Q8E_UP_COLS + col_local;
    const bool live     = i < n_embd;

    for (int idx = threadIdx.x; idx < T * R / 4; idx += blockDim.x) {
        ((float4 *) act_s)[idx] = ((const float4 *) act)[idx];
    }
    if (threadIdx.x < T * 4) {
        r_s[threadIdx.x] = r[threadIdx.x];
    }
    __syncthreads();

    if (live) {
        const int j  = s * n_embd + i;
        const int nb = R / QK8_0;
        const int iq = lane & 3;
        const block_q8_0 * w_row = (const block_q8_0 *) (wu + (int64_t) j * su);

        float g[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            g[t] = 0.0f;
        }

#pragma unroll 2
        for (int ib = lane >> 2; ib < nb; ib += 8) {
            const block_q8_0 * bw = w_row + ib;
            const int   q0 = get_int_b2(bw->qs, 2 * iq + 0);
            const int   q1 = get_int_b2(bw->qs, 2 * iq + 1);
            const float d  = __half2float(bw->d);
            float f[8];
            q8e_cvt4(q0, f + 0);
            q8e_cvt4(q1, f + 4);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                // Stage SMEM loads per token to stay spill-free at T=8 while keeping exact k_q8a16 FMA order.
                const float4 * xp = (const float4 *) (act_s + t * R + ib * QK8_0 + iq * 8);
                const float4 x0t = xp[0];
                const float4 x1t = xp[1];
                float p = f[0] * x0t.x;
                p = fmaf(f[1], x0t.y, p);
                p = fmaf(f[2], x0t.z, p);
                p = fmaf(f[3], x0t.w, p);
                p = fmaf(f[4], x1t.x, p);
                p = fmaf(f[5], x1t.y, p);
                p = fmaf(f[6], x1t.z, p);
                p = fmaf(f[7], x1t.w, p);
                g[t] = fmaf(d, p, g[t]);
            }
        }

        float gt_lane = 0.0f;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float gs = warp_reduce_sum<WARP_SIZE>(g[t]);
            if (lane == t) {
                gt_lane = gs;
            }
        }
        if (lane < T) {
            const int   t   = lane;
            const float xv  = x[(int64_t) t * 4 * n_embd + j];
            const float rv  = r_s[t * 4 + s];
            const float wnj = wn[j];
            const float xnv = q8e_opaque(q8e_opaque(rv * xv) * wnj);
            const float wv  = 1.0f / (1.0f + expf(-q8e_opaque(gt_lane)));
            sm_xnv[col_local][s][t] = xnv;
            sm_wv[col_local][s][t]  = wv;
        }
    }
    __syncthreads();

    if (threadIdx.x < Q8E_UP_COLS * T) {
        const int c_loc = threadIdx.x / T;
        const int t     = threadIdx.x % T;
        const int col   = blockIdx.x * Q8E_UP_COLS + c_loc;
        if (col < n_embd) {
            float sum = 0.0f;
            sum += sm_xnv[c_loc][0][t] * sm_wv[c_loc][0][t];
            sum += sm_xnv[c_loc][1][t] * sm_wv[c_loc][1][t];
            sum += sm_xnv[c_loc][2][t] * sm_wv[c_loc][2][t];
            sum += sm_xnv[c_loc][3][t] * sm_wv[c_loc][3][t];
            dst[(int64_t) t * n_embd + col] = out_scale * q8e_opaque(sum);
        }
    }

    if constexpr (Q == 1 || Q == 2) {
        static_assert(QK8_1 % Q8E_UP_COLS == 0, "CTAs per q8_1 block");
        constexpr unsigned int n_cta = QK8_1 / Q8E_UP_COLS;
        const int blk = (blockIdx.x * Q8E_UP_COLS) / QK8_1;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned int old = atomicAdd(&cnt[blk], 1u);
            last_s = old == n_cta - 1;
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            block_q8_1 * q8 = (block_q8_1 *) q_out;
            for (int t = warp; t < T; t += Q8E_UP_WARPS) {
                const float xi = __ldcg(dst + (int64_t) t * n_embd + blk * QK8_1 + lane);
                q8e_up_q8_block<Q == 2>(xi, q8 + (int64_t) t * (n_embd / QK8_1) + blk, lane);
            }
        }
    } else if constexpr (Q == 3 || Q == 4) {
        static_assert(RQ4_HB % Q8E_UP_COLS == 0, "CTAs per H256 block");
        constexpr unsigned int n_cta = RQ4_HB / Q8E_UP_COLS;
        const int hb = (blockIdx.x * Q8E_UP_COLS) / RQ4_HB;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned int old = atomicAdd(&cnt[hb], 1u);
            last_s = old == n_cta - 1;
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            int8_t * ai_q = (int8_t *) q_out;
            for (int t = warp; t < T; t += Q8E_UP_WARPS) {
                const float * row = dst + (int64_t) t * n_embd + hb * RQ4_HB;
                const float4 a0 = __ldcg((const float4 *) (row + lane * 8 + 0));
                const float4 a1 = __ldcg((const float4 *) (row + lane * 8 + 4));
                float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                rq4::quantize_act_regs<false, false, Q == 4>(v, hb, ai_q, ai_s, n_embd, t);
            }
        }
    }
}

// ============================================================================
// Host support checks and launchers
// ============================================================================

static bool q8e_common_supported(const ggml_tensor * x, const ggml_tensor * wn) {
    const int max_t = q8e_max_t();
    return !q8e_rms_norm_vec_enabled() && max_t > 0 && x != nullptr && wn != nullptr &&
        x->type == GGML_TYPE_F32 && wn->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(wn) &&
        x->view_offs % 16 == 0 && wn->view_offs % 16 == 0 &&
        ((uintptr_t) x->data) % 16 == 0 && ((uintptr_t) wn->data) % 16 == 0 &&
        x->ne[1] == 4 && x->ne[2] >= 1 && x->ne[2] <= max_t && x->ne[3] == 1 &&
        x->ne[0] >= Q8E_MIN_EMBD && x->ne[0] % Q8E_MIN_EMBD == 0 &&
        wn->ne[0] == x->ne[0] && wn->ne[1] == 4 && wn->ne[2] == 1 && wn->ne[3] == 1;
}

static bool q8e_weight_ok(const ggml_tensor * w, int64_t expected_cols) {
    return w != nullptr && w->type == GGML_TYPE_Q8_0 &&
        w->nb[0] == sizeof(block_q8_0) && w->ne[0] == expected_cols && w->ne[0] % QK8_0 == 0 &&
        w->ne[1] >= 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[1] % 2 == 0 && w->view_offs % 2 == 0 && ((uintptr_t) w->data) % 2 == 0;
}

bool ggml_cuda_q8_exact_hc_down_supported(const ggml_tensor * op) {
    if (!ggml_cuda_q4_hc_q8_exact_enabled() || !q8e_device_ok() || op == nullptr) {
        return false;
    }
    const ggml_tensor * x  = op->src[0];
    const ggml_tensor * wn = op->src[1];
    const ggml_tensor * wd = op->src[2];
    const ggml_tensor * wi = op->src[3];
    if (!q8e_common_supported(x, wn)) {
        return false;
    }
    const int64_t hc_dim = 4 * x->ne[0];
    if (!q8e_weight_ok(wd, hc_dim)) {
        return false;
    }
    if (wi != nullptr && (!q8e_weight_ok(wi, hc_dim) || wi->ne[1] != 4)) {
        return false;
    }
    const int32_t hc_inj = ggml_get_op_params_i32(op, 1);
    if (hc_inj != (wi != nullptr ? 4 : 0)) {
        return false;
    }
    return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        op->ne[0] == (wd->ne[1] + hc_inj + 4) * x->ne[2];
}

bool ggml_cuda_q8_exact_hc_up_supported(const ggml_tensor * op) {
    if (!ggml_cuda_q4_hc_q8_exact_enabled() || !q8e_device_ok() || op == nullptr) {
        return false;
    }
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * wn   = op->src[1];
    const ggml_tensor * down = op->src[2];
    const ggml_tensor * wu   = op->src[3];
    if (!q8e_common_supported(x, wn) || down == nullptr || wu == nullptr) {
        return false;
    }
    if (down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) ||
            down->view_offs % 16 != 0 || ((uintptr_t) down->data) % 16 != 0) {
        return false;
    }
    if (wu->type != GGML_TYPE_Q8_0 || wu->nb[0] != sizeof(block_q8_0) ||
            wu->ne[0] < QK8_0 || wu->ne[0] > Q8E_UP_MAX_R || wu->ne[0] % QK8_0 != 0 ||
            wu->ne[1] != 4 * x->ne[0] || wu->ne[2] != 1 || wu->ne[3] != 1 ||
            wu->nb[1] % 2 != 0 || wu->view_offs % 2 != 0 || ((uintptr_t) wu->data) % 2 != 0) {
        return false;
    }
    const int64_t R = wu->ne[0];
    const int64_t T = x->ne[2];
    const int32_t hc_inj = ggml_get_op_params_i32(op, 1);
    if (hc_inj < 0 || down->ne[0] != (R + hc_inj + 4) * T) {
        return false;
    }
    if ((size_t) R * (size_t) T * sizeof(float) > (size_t) Q8E_UP_SMEM_CAP) {
        return false;
    }
    return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        op->ne[0] == x->ne[0] && op->ne[1] == T && op->ne[2] == 1 && op->ne[3] == 1;
}

bool ggml_cuda_q8_exact_hc_up_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    if (!ggml_cuda_q8_exact_hc_up_supported(dst)) {
        return false;
    }
    const int64_t n_embd = dst->src[0]->ne[0];
    return n_embd % QK8_1 == 0;
}

bool ggml_cuda_q8_exact_hc_up_aiprep_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    if (!ggml_cuda_q8_exact_hc_up_supported(dst)) {
        return false;
    }
    const int64_t n_embd = dst->src[0]->ne[0];
    return n_embd % RQ4_HB == 0 && ((uintptr_t) dst->data & 15) == 0;
}

template <int T>
static void q8e_down_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost) {
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * wn = dst->src[1];
    const ggml_tensor * wd = dst->src[2];
    const ggml_tensor * wi = dst->src[3];

    if (ggml_cuda_q8p_touches(wd) || (wi != nullptr && ggml_cuda_q8p_touches(wi))) {
        GGML_ABORT("q8p: hc_q8_exact_down reads planar Q8_0 weight ('%s' / '%s')",
                wd->name, wi ? wi->name : "");
    }

    const float   eps       = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);
    const float   lo_scale  = ggml_get_op_params_f32(dst, 2);
    const float   inj_scale = ggml_get_op_params_f32(dst, 3);

    const int n_embd = (int) x->ne[0];
    const int hc     = (int) x->ne[1];
    const int hc_dim = hc * n_embd;
    const int R      = (int) wd->ne[1];
    const int n_rows = R + hc_inj;
    const int nb     = hc_dim / QK8_0;

    GGML_ASSERT(hc == 4);
    GGML_ASSERT(((uintptr_t) x->data) % 16 == 0 && ((uintptr_t) wn->data) % 16 == 0);
    GGML_ASSERT(wd->type == GGML_TYPE_Q8_0 && ((uintptr_t) wd->data) % 2 == 0 && wd->nb[1] % 2 == 0);
    GGML_ASSERT(wi == nullptr || (wi->type == GGML_TYPE_Q8_0 && ((uintptr_t) wi->data) % 2 == 0 && wi->nb[1] % 2 == 0));

    q8e_post_fold pf = {};
    if (hpost != nullptr) {
        pf.blk  = (const float *) hpost->src[0]->data;
        pf.res  = (const float *) hpost->src[1]->data;
        pf.post = (const float *) hpost->src[2]->data;
        pf.h    = (float *) hpost->data;
        pf.sb1  = hpost->src[0]->nb[1] / sizeof(float);
        pf.sp0  = hpost->src[2]->nb[0] / sizeof(float);
        pf.sp1  = hpost->src[2]->nb[1] / sizeof(float);
        GGML_ASSERT(pf.h == x->data);
    }

    q8e_log_down_once(T, n_embd, R, hc_inj, hpost != nullptr);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> xn(ctx.pool(), (size_t) T * (size_t) hc_dim);
    float * r_out = (float *) dst->data + (int64_t) n_rows * T;

    const dim3 stage_grid(hc, T, 1);
    if (n_embd < 1024) {
        if (hpost != nullptr) {
            hc_q8_exact_down_stage<true, 256, 1><<<stage_grid, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, eps, xn.get(), r_out, pf);
        } else {
            hc_q8_exact_down_stage<false, 256, 1><<<stage_grid, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, eps, xn.get(), r_out, pf);
        }
    } else if (n_embd <= 4096) {
        if (hpost != nullptr) {
            hc_q8_exact_down_stage<true, 1024, 4><<<stage_grid, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, eps, xn.get(), r_out, pf);
        } else {
            hc_q8_exact_down_stage<false, 1024, 4><<<stage_grid, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, eps, xn.get(), r_out, pf);
        }
    } else {
        if (hpost != nullptr) {
            hc_q8_exact_down_stage_big<true><<<stage_grid, 1024, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, eps, xn.get(), r_out, pf);
        } else {
            hc_q8_exact_down_stage_big<false><<<stage_grid, 1024, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, eps, xn.get(), r_out, pf);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    hc_q8_exact_down_rows<T><<<(uint32_t) n_rows, WARP_SIZE, 0, stream>>>(
        xn.get(),
        (const char *) wd->data, (int64_t) wd->nb[1],
        wi != nullptr ? (const char *) wi->data : nullptr, wi != nullptr ? (int64_t) wi->nb[1] : 0,
        R, hc_inj, nb, hc_dim, lo_scale, inj_scale, (float *) dst->data);
    CUDA_CHECK(cudaGetLastError());
    g_q8e_down_count.fetch_add(1, std::memory_order_relaxed);
}

template <int T>
static void q8e_up_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q_out, float * ai_s, int epilogue) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * wn   = dst->src[1];
    const ggml_tensor * down = dst->src[2];
    const ggml_tensor * wu   = dst->src[3];

    if (ggml_cuda_q8p_touches(wu)) {
        GGML_ABORT("q8p: hc_q8_exact_up reads planar Q8_0 weight '%s'", wu->name);
    }

    const float   out_scale = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);

    const int n_embd = (int) x->ne[0];
    const int R      = (int) wu->ne[0];

    const float * act = (const float *) down->data;
    const float * r   = act + (int64_t) (R + hc_inj) * T;

    GGML_ASSERT(((uintptr_t) act) % 16 == 0);
    GGML_ASSERT(wu->type == GGML_TYPE_Q8_0 && ((uintptr_t) wu->data) % 2 == 0 && wu->nb[1] % 2 == 0);
    GGML_ASSERT(R >= QK8_0 && R <= Q8E_UP_MAX_R && R % QK8_0 == 0);
    GGML_ASSERT(n_embd % Q8E_UP_COLS == 0);

    const size_t smem = (size_t) R * (size_t) T * sizeof(float);
    GGML_ASSERT(smem <= (size_t) Q8E_UP_SMEM_CAP);

    q8e_log_up_once(T, n_embd, R, epilogue);

    const dim3 grid((uint32_t) (n_embd / Q8E_UP_COLS));
    const dim3 block(Q8E_UP_WARPS * WARP_SIZE);
    ggml_cuda_pool_alloc<unsigned int> cnt_buf(ctx.pool());
    unsigned int * cnt_ptr = nullptr;
    if (epilogue != 0) {
        const int blk_div = (epilogue == 1 || epilogue == 2) ? QK8_1 : RQ4_HB;
        if (epilogue == 3 || epilogue == 4) {
            GGML_ASSERT(((uintptr_t) dst->data & 15) == 0);
        }
        GGML_ASSERT(n_embd % blk_div == 0);
        const size_t n_cnt = (size_t) (n_embd / blk_div);
        cnt_ptr = cnt_buf.alloc(n_cnt);
        CUDA_CHECK(cudaMemsetAsync(cnt_ptr, 0, n_cnt * sizeof(unsigned int), ctx.stream()));
    }

    auto run = [&](auto q_tag) {
        constexpr int Q = decltype(q_tag)::value;
        hc_q8_exact_up_gate<T, Q><<<grid, block, smem, ctx.stream()>>>(
            (const float *) x->data, (const float *) wn->data, act, r,
            (const char *) wu->data, (int64_t) wu->nb[1],
            n_embd, R, out_scale, (float *) dst->data, q_out, ai_s, cnt_ptr);
    };
    switch (epilogue) {
        case 0: run(std::integral_constant<int, 0>{}); break;
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        default: GGML_ABORT("hc-q8-exact: unsupported epilogue %d", epilogue);
    }
    CUDA_CHECK(cudaGetLastError());
    g_q8e_up_count.fetch_add(1, std::memory_order_relaxed);
}

#define Q8E_DISPATCH(fn, T_, ...)                                              \
    switch (T_) {                                                              \
        case 1: fn<1>(__VA_ARGS__); break;                                     \
        case 2: fn<2>(__VA_ARGS__); break;                                     \
        case 3: fn<3>(__VA_ARGS__); break;                                     \
        case 4: fn<4>(__VA_ARGS__); break;                                     \
        case 5: fn<5>(__VA_ARGS__); break;                                     \
        case 6: fn<6>(__VA_ARGS__); break;                                     \
        case 7: fn<7>(__VA_ARGS__); break;                                     \
        case 8: fn<8>(__VA_ARGS__); break;                                     \
        default: GGML_ABORT("hc-q8-exact: unsupported token count %d", T_);    \
    }

void ggml_cuda_q8_exact_hc_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost) {
    Q8E_DISPATCH(q8e_down_launch, (int) dst->src[0]->ne[2], ctx, dst, hpost);
}

void ggml_cuda_q8_exact_hc_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle) {
    const int epilogue = q8 == nullptr ? 0 : (swizzle ? 2 : 1);
    Q8E_DISPATCH(q8e_up_launch, (int) dst->src[0]->ne[2], ctx, dst, q8, nullptr, epilogue);
}

void ggml_cuda_q8_exact_hc_up_aiprep(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int8_t * ai_q, float * ai_s, bool linear) {
    const int epilogue = linear ? 4 : 3;
    Q8E_DISPATCH(q8e_up_launch, (int) dst->src[0]->ne[2], ctx, dst, (void *) ai_q, ai_s, epilogue);
}

#else // HIP / MUSA stubs

bool ggml_cuda_q8_exact_hc_down_supported(const ggml_tensor *) { return false; }
bool ggml_cuda_q8_exact_hc_up_supported(const ggml_tensor *) { return false; }
bool ggml_cuda_q8_exact_hc_up_q8_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_q8_exact_hc_up_aiprep_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
void ggml_cuda_q8_exact_hc_down(ggml_backend_cuda_context &, ggml_tensor *, const ggml_tensor *) {
    GGML_ABORT("hc-q8-exact: unsupported on HIP/MUSA");
}
void ggml_cuda_q8_exact_hc_up(ggml_backend_cuda_context &, ggml_tensor *, void *, bool) {
    GGML_ABORT("hc-q8-exact: unsupported on HIP/MUSA");
}
void ggml_cuda_q8_exact_hc_up_aiprep(ggml_backend_cuda_context &, ggml_tensor *, int8_t *, float *, bool) {
    GGML_ABORT("hc-q8-exact: unsupported on HIP/MUSA");
}

#endif
