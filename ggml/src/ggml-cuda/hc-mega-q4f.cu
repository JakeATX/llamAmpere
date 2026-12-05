// [Q4F-MTP-HC] Opt-in Ampere Q5_K 4-Stream Hyper-Connection Fusion for MTP draft (blk.40)
// (GGML_CUDA_Q4F_MTP_HC=1, default off; zero trunk touch):
//   - Q5_K HC down (+ optional folded identity-comb hc_post) with fused atomic-arrival finish
//   - Q5_K HC up + sigmoid gate + stream mean (+ optional fused q8_1 epilogue when GGML_CUDA_HC_UP_Q8=1)

#include "hc-mega-q4f.cuh"

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

static_assert(sizeof(block_q5_K) == 176, "hc-mega-q4f: unexpected block_q5_K size");
static_assert(QK_K == 256 && QK8_1 == 32, "hc-mega-q4f: unexpected quant block sizes");

static constexpr int Q4F_HC_CHUNK      = 512;  // 2 block_q5_K super-blocks per split-K chunk
static constexpr int Q4F_HC_DOWN_WARPS = 8;
static constexpr int Q4F_HC_DOWN_ROWS  = 4;
static constexpr int Q4F_HC_UP_WARPS   = 8;
static constexpr int Q4F_HC_UP_MAX_R   = 1024;
static constexpr int Q4F_HC_MAX_T      = 8;
static constexpr int Q4F_HC_CNT_SLOTS  = 16;
static constexpr int Q4F_HC_CNT_RB     = 64;   // max row blocks: n_rows <= 64*32 = 2048
static constexpr int Q4F_HC_UP_CNT     = 256;  // max q8_1 blocks: n_embd <= 8192

static __device__ unsigned int q4f_hc_down_arrive[Q4F_HC_CNT_SLOTS * Q4F_HC_CNT_RB];
static __device__ unsigned int q4f_hc_up_arrive  [Q4F_HC_CNT_SLOTS * Q4F_HC_UP_CNT];

static std::atomic<int64_t> g_q4f_mtp_hc_down_count{0};
static std::atomic<int64_t> g_q4f_mtp_hc_up_count{0};

bool ggml_cuda_q4f_mtp_hc_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("GGML_CUDA_Q4F_MTP_HC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return enabled;
}

int64_t ggml_cuda_q4f_mtp_hc_down_count() { return g_q4f_mtp_hc_down_count.load(std::memory_order_relaxed); }
int64_t ggml_cuda_q4f_mtp_hc_up_count()   { return g_q4f_mtp_hc_up_count.load(std::memory_order_relaxed); }

static bool q4f_hc_fused_finish_enabled() {
    static const bool fuse = [] {
        const char * e = std::getenv("GGML_CUDA_HC_FUSED_FINISH");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return fuse;
}

static int q4f_hc_down_cnt_slot(const ggml_backend_cuda_context & ctx) {
    if (!q4f_hc_fused_finish_enabled()) {
        return -1;
    }
    static std::mutex mtx;
    static std::unordered_map<const void *, int> slots;
    static int next = 0;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = slots.find(&ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int slot = next < Q4F_HC_CNT_SLOTS ? next++ : -1;
    slots[&ctx] = slot;
    return slot;
}

static int q4f_hc_up_cnt_slot(const ggml_backend_cuda_context & ctx) {
    static std::mutex mtx;
    static std::unordered_map<const void *, int> slots;
    static int next = 0;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = slots.find(&ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int slot = next < Q4F_HC_CNT_SLOTS ? next++ : -1;
    slots[&ctx] = slot;
    return slot;
}

// ============================================================================
// Shared device helpers
// ============================================================================

struct q4f_hc_post_fold {
    const float * blk;
    const float * post;
    const float * res;
    float *       h;
    int64_t       sb1;
    int64_t       sp0;
    int64_t       sp1;
};

static __device__ __forceinline__ float4 q4f_hc_post_val4(
        const q4f_hc_post_fold & pf, const int t, const int s, const int i0, const int j, const int hc_dim) {
    const float4 bv = *(const float4 *) (pf.blk + (int64_t) t * pf.sb1 + i0);
    const float  pv = pf.post[s * pf.sp0 + t * pf.sp1];
    const float4 rv = *(const float4 *) (pf.res + (int64_t) t * hc_dim + j);
    return make_float4(
        __fmaf_rn(bv.x, pv, rv.x),
        __fmaf_rn(bv.y, pv, rv.y),
        __fmaf_rn(bv.z, pv, rv.z),
        __fmaf_rn(bv.w, pv, rv.w));
}

// Exact unsigned 4-byte [0..255] -> float4 via 2^23 mantissa trick.
static __device__ __forceinline__ float4 q4f_u8x4_to_f32x4(const uint32_t u) {
    const float f0 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)), -8388608.0f);
    const float f1 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)), -8388608.0f);
    const float f2 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)), -8388608.0f);
    const float f3 = __fadd_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)), -8388608.0f);
    return make_float4(f0, f1, f2, f3);
}

// Exact get_scale_min_k4 from packed 12-byte scales[0..11] held in three uint32_t words (s0, s1, s2).
static __device__ __forceinline__ void q4f_q5k_sc_min(
        const uint32_t s0, const uint32_t s1, const uint32_t s2,
        const int is, float & sc_out, float & m_out) {
    uint32_t sc, mn;
    if (is < 4) {
        const int sh = 8 * is;
        sc = (s0 >> sh) & 63u;
        mn = (s1 >> sh) & 63u;
    } else {
        const int j  = is - 4;
        const int sh = 8 * j;
        const uint32_t b_hi = (s2 >> sh) & 0xFFu;
        const uint32_t b_s0 = (s0 >> sh) & 0xFFu;
        const uint32_t b_s1 = (s1 >> sh) & 0xFFu;
        sc = (b_hi & 0x0Fu) | ((b_s0 >> 6) << 4);
        mn = (b_hi >> 4)    | ((b_s1 >> 6) << 4);
    }
    sc_out = (float) sc;
    m_out  = (float) mn;
}

// Bit-identical to quantize_row_q8_1_cuda (plain or IQ4_XS-swizzled).
template <bool swizzle_iq4>
static __device__ __forceinline__ void q4f_hc_up_q8_block(const float xi, block_q8_1 * y, const int iqs) {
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

// ============================================================================
// 1. Q5_K HC Down + Inject (+ optional folded hc_post) with Fused Finish
// Grid: (ceil(n_rows/32), hc_dim/512), Block: 256 (8 warps, 4 rows/warp).
// ============================================================================

template <int T, bool FOLD>
static __global__ void __launch_bounds__(Q4F_HC_DOWN_WARPS * WARP_SIZE, 2)
q4f_down_partial_q5k(
        const float * __restrict__ x, const float * __restrict__ wn,
        const char * __restrict__ wd, const int64_t sd,
        const char * __restrict__ wi, const int64_t si,
        const int R, const int n_rows, const int hc_dim,
        float * __restrict__ P, float * __restrict__ ssq,
        const int cnt_off, const int n_embd, const float eps, const float lo_scale, const float inj_scale,
        float * __restrict__ dst, const q4f_hc_post_fold pf) {
    constexpr int NG = Q4F_HC_CHUNK / QK_K; // 2 block_q5_K per 512-col chunk
    __shared__ float4 xs[T][Q4F_HC_CHUNK / 4];
    __shared__ float  rr[4][T];
    __shared__ int    last_s;

    const int c        = blockIdx.y;
    const int j0       = c * Q4F_HC_CHUNK;
    const int warp     = threadIdx.x / WARP_SIZE;
    const int lane     = threadIdx.x % WARP_SIZE;
    const int n_chunks = gridDim.y;
    const int k_base   = blockIdx.x * (Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS) + warp * Q4F_HC_DOWN_ROWS;
    const int blk_c    = j0 / QK_K;

    const int p  = lane >> 3; // 0..3 (which 64-elem pair)
    const int l8 = lane & 7;  // 0..7 (which 4-elem group in 32-elem half)

    // Preload all 2 block_q5_K x 4 rows BEFORE staging activations so DRAM latency hides behind SMEM staging.
    uint32_t qs_r[Q4F_HC_DOWN_ROWS][NG];
    uint32_t qh_r[Q4F_HC_DOWN_ROWS][NG];
    uint32_t hd_r[Q4F_HC_DOWN_ROWS][NG];
#pragma unroll
    for (int q = 0; q < Q4F_HC_DOWN_ROWS; ++q) {
        const int k = k_base + q;
        if (k < n_rows) {
            const char * row = k < R ? wd + (int64_t) k * sd : wi + (int64_t) (k - R) * si;
            const block_q5_K * rp = (const block_q5_K *) row + blk_c;
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                const block_q5_K * bp = rp + g;
                qs_r[q][g] = __ldg((const uint32_t *) bp->qs + lane);
                qh_r[q][g] = __ldg((const uint32_t *) bp->qh + l8);
                hd_r[q][g] = lane < 4 ? __ldg((const uint32_t *) bp + lane) : 0u;
            }
        } else {
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                qs_r[q][g] = 0u;
                qh_r[q][g] = 0u;
                hd_r[q][g] = 0u;
            }
        }
    }

    // Stage x * wn into SMEM + compute chunk sum-of-squares (1 warp per token for T <= 8).
    const int s_c  = j0 / n_embd;
    const int i0_c = j0 - s_c * n_embd;
    if (warp < T) {
        const int t = warp;
        float s = 0.0f;
#pragma unroll
        for (int it = 0; it < Q4F_HC_CHUNK / 4 / WARP_SIZE; ++it) {
            const int e = it * WARP_SIZE + lane;
            float4 xv;
            if constexpr (FOLD) {
                xv = q4f_hc_post_val4(pf, t, s_c, i0_c + 4 * e, j0 + 4 * e, hc_dim);
                if (blockIdx.x == 0) {
                    *((float4 *) (pf.h + (int64_t) t * hc_dim + j0) + e) = xv;
                }
            } else {
                xv = *((const float4 *) (x + (int64_t) t * hc_dim + j0) + e);
            }
            const float4 gv = *((const float4 *) (wn + j0) + e);
            xs[t][e] = make_float4(xv.x * gv.x, xv.y * gv.y, xv.z * gv.z, xv.w * gv.w);
            s += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        s = warp_reduce_sum(s);
        if (lane == 0) {
            ssq[((int64_t) blockIdx.x * n_chunks + c) * T + t] = s;
        }
    }
    __syncthreads();

    float acc[Q4F_HC_DOWN_ROWS][T];
#pragma unroll
    for (int q = 0; q < Q4F_HC_DOWN_ROWS; ++q) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[q][t] = 0.0f;
        }
    }

#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int xs_lo = g * 64 + 16 * p + l8;
        const int xs_hi = xs_lo + 8;

#pragma unroll
        for (int q = 0; q < Q4F_HC_DOWN_ROWS; ++q) {
            const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, hd_r[q][g], 0);
            const uint32_t s0   = __shfl_sync(0xFFFFFFFFu, hd_r[q][g], 1);
            const uint32_t s1   = __shfl_sync(0xFFFFFFFFu, hd_r[q][g], 2);
            const uint32_t s2   = __shfl_sync(0xFFFFFFFFu, hd_r[q][g], 3);
            const half2    dm   = *reinterpret_cast<const half2 *>(&dm_u);
            const float    d    = __low2float(dm);
            const float    dmin = __high2float(dm);

            float sc_lo, mn_lo, sc_hi, mn_hi;
            q4f_q5k_sc_min(s0, s1, s2, 2 * p + 0, sc_lo, mn_lo);
            q4f_q5k_sc_min(s0, s1, s2, 2 * p + 1, sc_hi, mn_hi);
            const float d1 = d * sc_lo, m1 = dmin * mn_lo;
            const float d2 = d * sc_hi, m2 = dmin * mn_hi;

            const uint32_t qsv = qs_r[q][g];
            const uint32_t qhv = qh_r[q][g];
            const uint32_t u_lo =  (qsv       & 0x0F0F0F0Fu) | (((qhv >> (2 * p + 0)) & 0x01010101u) << 4);
            const uint32_t u_hi = ((qsv >> 4) & 0x0F0F0F0Fu) | (((qhv >> (2 * p + 1)) & 0x01010101u) << 4);
            const float4   f_lo = q4f_u8x4_to_f32x4(u_lo);
            const float4   f_hi = q4f_u8x4_to_f32x4(u_hi);

            const float wlo0 = d1 * f_lo.x - m1, wlo1 = d1 * f_lo.y - m1, wlo2 = d1 * f_lo.z - m1, wlo3 = d1 * f_lo.w - m1;
            const float whi0 = d2 * f_hi.x - m2, whi1 = d2 * f_hi.y - m2, whi2 = d2 * f_hi.z - m2, whi3 = d2 * f_hi.w - m2;

#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xlo = xs[t][xs_lo];
                const float4 xhi = xs[t][xs_hi];
                acc[q][t] += wlo0 * xlo.x + wlo1 * xlo.y + wlo2 * xlo.z + wlo3 * xlo.w
                           + whi0 * xhi.x + whi1 * xhi.y + whi2 * xhi.z + whi3 * xhi.w;
            }
        }
    }

#pragma unroll
    for (int q = 0; q < Q4F_HC_DOWN_ROWS; ++q) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[q][t] = warp_reduce_sum(acc[q][t]);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int q = 0; q < Q4F_HC_DOWN_ROWS; ++q) {
            const int k = k_base + q;
            if (k < n_rows) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    P[((int64_t) c * n_rows + k) * T + t] = acc[q][t];
                }
            }
        }
    }

    if (cnt_off < 0) {
        return;
    }

    // Fused atomic arrival finish (identical contract to q4p_down_partial_q8).
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int prev = atomicAdd(&q4f_hc_down_arrive[cnt_off + blockIdx.x], 1u);
        last_s = (prev == (unsigned int) (n_chunks - 1));
    }
    __syncthreads();
    if (!last_s) {
        return;
    }
    __threadfence();

    constexpr int hc = 4;
    const int cps = n_embd / Q4F_HC_CHUNK;
    const float * ssq_rb = ssq + (int64_t) blockIdx.x * n_chunks * T;
    if (threadIdx.x < hc * T) {
        const int s = threadIdx.x / T;
        const int t = threadIdx.x % T;
        float sq = 0.0f;
        for (int cc = 0; cc < cps; ++cc) {
            sq += __ldcg(ssq_rb + (s * cps + cc) * T + t);
        }
        const float rv = rsqrtf(sq / n_embd + eps);
        rr[s][t] = rv;
        if (blockIdx.x == 0) {
            dst[n_rows * T + t * hc + s] = rv;
        }
    }
    __syncthreads();

    for (int base = 0; base < (Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS) * T; base += blockDim.x) {
        const int o = base + threadIdx.x;
        const int k = blockIdx.x * (Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS) + o / T;
        const int t = o % T;
        if (o >= (Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS) * T || k >= n_rows) {
            continue;
        }
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) {
            float part = 0.0f;
#pragma unroll 8
            for (int cc = 0; cc < cps; ++cc) {
                part += __ldcg(P + ((int64_t) (s * cps + cc) * n_rows + k) * T + t);
            }
            v += rr[s][t] * part;
        }
        if (k < R) {
            const float a = lo_scale * v;
            dst[t * R + k] = a / (1.0f + expf(-a));
        } else {
            dst[R * T + t * (n_rows - R) + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
        }
    }

    if (threadIdx.x == 0) {
        atomicExch(&q4f_hc_down_arrive[cnt_off + blockIdx.x], 0u);
    }
}

// Separate finish fallback when GGML_CUDA_HC_FUSED_FINISH=0 or counter slots are exhausted.
static __global__ void q4f_down_finish(
        const float * __restrict__ P, const float * __restrict__ ssq,
        const int T, const int R, const int hc_inj, const int n_embd,
        const float eps, const float lo_scale, const float inj_scale,
        float * __restrict__ dst) {
    constexpr int hc = 4;
    const int n_rows = R + hc_inj;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (n_rows + hc) * T) {
        return;
    }
    const int cps = n_embd / Q4F_HC_CHUNK;
    if (idx >= n_rows * T) {
        const int off = idx - n_rows * T;
        const int t   = off / hc;
        const int s   = off % hc;
        float sq = 0.0f;
        for (int cc = 0; cc < cps; ++cc) {
            sq += ssq[(s * cps + cc) * T + t];
        }
        dst[idx] = rsqrtf(sq / n_embd + eps);
        return;
    }
    const int k = idx / T;
    const int t = idx % T;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < hc; ++s) {
        float sq = 0.0f;
        float part = 0.0f;
        for (int cc = 0; cc < cps; ++cc) {
            sq   += ssq[(s * cps + cc) * T + t];
            part += P[((int64_t) (s * cps + cc) * n_rows + k) * T + t];
        }
        v += rsqrtf(sq / n_embd + eps) * part;
    }
    if (k < R) {
        const float a = lo_scale * v;
        dst[t * R + k] = a / (1.0f + expf(-a));
    } else {
        dst[R * T + t * hc_inj + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
    }
}

// ============================================================================
// 2. Q5_K HC Up + Sigmoid Gate + Stream Mean (+ optional fused q8_1 epilogue)
// Grid: (n_embd / 8), Block: 256 (8 warps, 1 warp/col, 8 lanes/stream).
// ============================================================================

struct q4f_q5k_raw {
    uint32_t hdr, qh, qs0, qs1, qs2, qs3;
};

static __device__ __forceinline__ q4f_q5k_raw q4f_q5k_issue_load(const block_q5_K * bp, const int l8) {
    q4f_q5k_raw r;
    r.hdr = l8 < 4 ? __ldg((const uint32_t *) bp + l8) : 0u;
    r.qh  = __ldg((const uint32_t *) bp->qh + l8);
    r.qs0 = __ldg((const uint32_t *) bp->qs +  0 + l8);
    r.qs1 = __ldg((const uint32_t *) bp->qs +  8 + l8);
    r.qs2 = __ldg((const uint32_t *) bp->qs + 16 + l8);
    r.qs3 = __ldg((const uint32_t *) bp->qs + 24 + l8);
    return r;
}

template <int T>
static __device__ __forceinline__ void q4f_q5k_dot_block(
        const q4f_q5k_raw & r, const int l8, const float * __restrict__ act_s,
        const int R, const int blk_idx, float (&g)[T]) {
    const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, r.hdr, 0, 8);
    const uint32_t s0   = __shfl_sync(0xFFFFFFFFu, r.hdr, 1, 8);
    const uint32_t s1   = __shfl_sync(0xFFFFFFFFu, r.hdr, 2, 8);
    const uint32_t s2   = __shfl_sync(0xFFFFFFFFu, r.hdr, 3, 8);
    const half2    dm   = *reinterpret_cast<const half2 *>(&dm_u);
    const float    d    = __low2float(dm);
    const float    dmin = __high2float(dm);

    const uint32_t qsa[4] = { r.qs0, r.qs1, r.qs2, r.qs3 };
    const int k0 = blk_idx * QK_K;

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float sc_lo, mn_lo, sc_hi, mn_hi;
        q4f_q5k_sc_min(s0, s1, s2, 2 * p + 0, sc_lo, mn_lo);
        q4f_q5k_sc_min(s0, s1, s2, 2 * p + 1, sc_hi, mn_hi);
        const float d1 = d * sc_lo, m1 = dmin * mn_lo;
        const float d2 = d * sc_hi, m2 = dmin * mn_hi;

        const uint32_t qsv = qsa[p];
        const uint32_t u_lo =  (qsv       & 0x0F0F0F0Fu) | (((r.qh >> (2 * p + 0)) & 0x01010101u) << 4);
        const uint32_t u_hi = ((qsv >> 4) & 0x0F0F0F0Fu) | (((r.qh >> (2 * p + 1)) & 0x01010101u) << 4);
        const float4   f_lo = q4f_u8x4_to_f32x4(u_lo);
        const float4   f_hi = q4f_u8x4_to_f32x4(u_hi);

        const float wlo0 = d1 * f_lo.x - m1, wlo1 = d1 * f_lo.y - m1, wlo2 = d1 * f_lo.z - m1, wlo3 = d1 * f_lo.w - m1;
        const float whi0 = d2 * f_hi.x - m2, whi1 = d2 * f_hi.y - m2, whi2 = d2 * f_hi.z - m2, whi3 = d2 * f_hi.w - m2;

        const int k_lo = k0 + 64 * p + 4 * l8;
        const int k_hi = k_lo + 32;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 alo = *(const float4 *) (act_s + t * R + k_lo);
            const float4 ahi = *(const float4 *) (act_s + t * R + k_hi);
            g[t] += wlo0 * alo.x + wlo1 * alo.y + wlo2 * alo.z + wlo3 * alo.w
                  + whi0 * ahi.x + whi1 * ahi.y + whi2 * ahi.z + whi3 * ahi.w;
        }
    }
}

template <int T, int Q = 0>
static __global__ void __launch_bounds__(Q4F_HC_UP_WARPS * WARP_SIZE, T <= 4 ? 3 : 2)
q4f_up_gate_q5k(
        const float * __restrict__ x, const float * __restrict__ wn,
        const float * __restrict__ act, const float * __restrict__ r,
        const char * __restrict__ wu, const int64_t su,
        const int n_embd, const int R, const float out_scale,
        float * __restrict__ dst, block_q8_1 * __restrict__ q8 = nullptr, const int cnt_off = 0) {
    extern __shared__ float act_s[]; // [T][R]
    constexpr int hc = 4;
    __shared__ float r_s[Q4F_HC_MAX_T * hc];

    const int  warp = threadIdx.x / WARP_SIZE;
    const int  lane = threadIdx.x % WARP_SIZE;
    const int  i    = blockIdx.x * Q4F_HC_UP_WARPS + warp;
    const bool live = i < n_embd;

    const int s  = lane / 8;
    const int l8 = lane % 8;
    const int j  = s * n_embd + (live ? i : 0);

    const block_q5_K * rp = (const block_q5_K *) (wu + (int64_t) j * su);
    const int n_blk = R / QK_K;

    // Preload block 0 (the entire row for R == 256) before staging act_s into SMEM.
    q4f_q5k_raw raw0 = {};
    if (live) {
        raw0 = q4f_q5k_issue_load(rp, l8);
    }

    for (int idx = threadIdx.x; idx < T * R / 4; idx += blockDim.x) {
        ((float4 *) act_s)[idx] = ((const float4 *) act)[idx];
    }
    if (threadIdx.x < T * hc) {
        r_s[threadIdx.x] = r[threadIdx.x];
    }
    __syncthreads();

    if (!live) {
        return;
    }

    float g[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        g[t] = 0.0f;
    }

    q4f_q5k_dot_block<T>(raw0, l8, act_s, R, 0, g);
#pragma unroll 1
    for (int b = 1; b < n_blk; ++b) {
        const q4f_q5k_raw raw = q4f_q5k_issue_load(rp + b, l8);
        q4f_q5k_dot_block<T>(raw, l8, act_s, R, b, g);
    }

    const float wnj = wn[j];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float gt = g[t];
        gt += __shfl_xor_sync(0xFFFFFFFFu, gt, 4);
        gt += __shfl_xor_sync(0xFFFFFFFFu, gt, 2);
        gt += __shfl_xor_sync(0xFFFFFFFFu, gt, 1);
        const float xnv = (x[(int64_t) t * hc * n_embd + j] * r_s[t * hc + s]) * wnj;
        float v = xnv * (1.0f / (1.0f + expf(-gt)));
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        if (lane == t) {
            dst[(int64_t) t * n_embd + i] = out_scale * v;
        }
    }

    if constexpr (Q != 0) {
        static_assert(32 % Q4F_HC_UP_WARPS == 0, "Q4F_HC_UP_WARPS must divide 32");
        constexpr unsigned int n_cta = 32 / Q4F_HC_UP_WARPS;
        __shared__ unsigned int last_s;
        const int blk = blockIdx.x * Q4F_HC_UP_WARPS / 32;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned int * cnt = q4f_hc_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[blk], 1u);
            last_s = (old == n_cta - 1);
            if (old == n_cta - 1) {
                atomicExch(&cnt[blk], 0u);
            }
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            for (int t = warp; t < T; t += Q4F_HC_UP_WARPS) {
                const float xi = __ldcg(dst + (int64_t) t * n_embd + blk * 32 + lane);
                q4f_hc_up_q8_block<Q == 2>(xi, q8 + (int64_t) t * (n_embd / QK8_1) + blk, lane);
            }
        }
    }
}

// ============================================================================
// Support predicates & host dispatch
// ============================================================================

bool ggml_cuda_q4f_hc_down_q5k_supported(const ggml_tensor * op) {
    if (!ggml_cuda_q4f_mtp_hc_enabled() || op == nullptr) {
        return false;
    }
    const ggml_tensor * x  = op->src[0];
    const ggml_tensor * wn = op->src[1];
    const ggml_tensor * wd = op->src[2];
    const ggml_tensor * wi = op->src[3];
    if (x == nullptr || wn == nullptr || wd == nullptr) {
        return false;
    }
    const int64_t hc_inj = ggml_get_op_params_i32(op, 1);
    if (hc_inj < 0 || (wi == nullptr && hc_inj != 0) || (wi != nullptr && hc_inj == 0)) {
        return false;
    }
    const int64_t n_rows = wd->ne[1] + hc_inj;
    const int64_t n_rb   = (n_rows + Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS - 1) / (Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS);
    return x->type == GGML_TYPE_F32 && wn->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(wn) && ggml_is_contiguous(op) &&
        x->view_offs % 16 == 0 && wn->view_offs % 16 == 0 &&
        ((uintptr_t) x->data) % 16 == 0 && ((uintptr_t) wn->data) % 16 == 0 &&
        x->ne[0] >= Q4F_HC_CHUNK && x->ne[0] % Q4F_HC_CHUNK == 0 &&
        x->ne[1] == 4 && x->ne[2] >= 1 && x->ne[2] <= Q4F_HC_MAX_T && x->ne[3] == 1 &&
        wn->ne[0] == x->ne[0] && wn->ne[1] == 4 && wn->ne[2] == 1 && wn->ne[3] == 1 &&
        ggml_nelements(op) == (n_rows + 4) * x->ne[2] &&
        n_rb <= Q4F_HC_CNT_RB &&
        wd->type == GGML_TYPE_Q5_K && wd->nb[0] == sizeof(block_q5_K) &&
        wd->ne[0] == 4 * x->ne[0] && wd->ne[1] > 0 && wd->ne[2] == 1 && wd->ne[3] == 1 &&
        wd->nb[1] % 4 == 0 && wd->view_offs % 4 == 0 && ((uintptr_t) wd->data) % 4 == 0 &&
        (wi == nullptr || (wi->type == GGML_TYPE_Q5_K && wi->nb[0] == sizeof(block_q5_K) &&
            wi->ne[0] == 4 * x->ne[0] && wi->ne[1] == hc_inj && wi->ne[2] == 1 && wi->ne[3] == 1 &&
            wi->nb[1] % 4 == 0 && wi->view_offs % 4 == 0 && ((uintptr_t) wi->data) % 4 == 0));
}

bool ggml_cuda_q4f_hc_up_q5k_supported(const ggml_tensor * op) {
    if (!ggml_cuda_q4f_mtp_hc_enabled() || op == nullptr) {
        return false;
    }
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * wn   = op->src[1];
    const ggml_tensor * down = op->src[2];
    const ggml_tensor * wu   = op->src[3];
    if (x == nullptr || wn == nullptr || down == nullptr || wu == nullptr) {
        return false;
    }
    const int64_t hc_inj = ggml_get_op_params_i32(op, 1);
    return hc_inj >= 0 &&
        x->type == GGML_TYPE_F32 && wn->type == GGML_TYPE_F32 && down->type == GGML_TYPE_F32 &&
        op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(wn) && ggml_is_contiguous(down) && ggml_is_contiguous(op) &&
        x->view_offs % 16 == 0 && wn->view_offs % 16 == 0 && down->view_offs % 16 == 0 &&
        ((uintptr_t) x->data) % 16 == 0 && ((uintptr_t) wn->data) % 16 == 0 && ((uintptr_t) down->data) % 16 == 0 &&
        x->ne[0] >= Q4F_HC_CHUNK && x->ne[0] % Q4F_HC_CHUNK == 0 &&
        x->ne[1] == 4 && x->ne[2] >= 1 && x->ne[2] <= Q4F_HC_MAX_T && x->ne[3] == 1 &&
        wn->ne[0] == x->ne[0] && wn->ne[1] == 4 && wn->ne[2] == 1 && wn->ne[3] == 1 &&
        op->ne[0] == x->ne[0] && op->ne[1] == x->ne[2] && op->ne[2] == 1 && op->ne[3] == 1 &&
        ggml_nelements(down) == (wu->ne[0] + hc_inj + 4) * x->ne[2] &&
        wu->type == GGML_TYPE_Q5_K && wu->nb[0] == sizeof(block_q5_K) &&
        wu->ne[0] >= QK_K && wu->ne[0] <= Q4F_HC_UP_MAX_R && wu->ne[0] % QK_K == 0 &&
        wu->ne[1] == 4 * x->ne[0] && wu->ne[2] == 1 && wu->ne[3] == 1 &&
        wu->nb[1] % 4 == 0 && wu->view_offs % 4 == 0 && ((uintptr_t) wu->data) % 4 == 0;
}

bool ggml_cuda_q4f_hc_up_q5k_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const int64_t n_embd = dst->src[0]->ne[0];
    return n_embd % QK8_1 == 0 && n_embd / QK8_1 <= Q4F_HC_UP_CNT && q4f_hc_up_cnt_slot(ctx) >= 0 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && ggml_nelements(dst) == n_embd * dst->src[0]->ne[2];
}

template <int T>
static void q4f_down_q5k_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost) {
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * wn = dst->src[1];
    const ggml_tensor * wd = dst->src[2];
    const ggml_tensor * wi = dst->src[3];

    const float   eps       = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);
    const float   lo_scale  = ggml_get_op_params_f32(dst, 2);
    const float   inj_scale = ggml_get_op_params_f32(dst, 3);

    const int n_embd = (int) x->ne[0];
    const int hc     = (int) x->ne[1];
    const int hc_dim = hc * n_embd;
    const int R      = (int) wd->ne[1];
    const int n_rows = R + hc_inj;

    GGML_ASSERT(hc == 4 && n_embd % Q4F_HC_CHUNK == 0);
    GGML_ASSERT(wd->type == GGML_TYPE_Q5_K && ((uintptr_t) wd->data) % 4 == 0 && wd->nb[1] % 4 == 0);
    GGML_ASSERT(wi == nullptr || (wi->type == GGML_TYPE_Q5_K && ((uintptr_t) wi->data) % 4 == 0 && wi->nb[1] % 4 == 0));

    q4f_hc_post_fold pf = {};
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

    const int n_chunks = hc_dim / Q4F_HC_CHUNK;
    const int n_rb     = (n_rows + Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS - 1) / (Q4F_HC_DOWN_WARPS * Q4F_HC_DOWN_ROWS);
    const int slot     = (n_rb <= Q4F_HC_CNT_RB) ? q4f_hc_down_cnt_slot(ctx) : -1;
    const int cnt_off  = slot >= 0 ? slot * Q4F_HC_CNT_RB : -1;

    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[Q4F-MTP-HC] dsv4_hc_down Q5_K active (T=%d, n_embd=%d, R=%d, inject=%d, folded=%d)\n",
                      T, n_embd, R, hc_inj != 0 ? 1 : 0, hpost != nullptr ? 1 : 0);
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> P(ctx.pool(), (size_t) n_chunks * n_rows * T);
    ggml_cuda_pool_alloc<float> ssq(ctx.pool(), (size_t) n_rb * n_chunks * T);
    const dim3 grid(n_rb, n_chunks, 1);

    if (hpost != nullptr) {
        q4f_down_partial_q5k<T, true><<<grid, Q4F_HC_DOWN_WARPS * WARP_SIZE, 0, stream>>>(
            (const float *) x->data, (const float *) wn->data,
            (const char *) wd->data, wd->nb[1],
            wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
            R, n_rows, hc_dim, P.get(), ssq.get(),
            cnt_off, n_embd, eps, lo_scale, inj_scale, (float *) dst->data, pf);
    } else {
        q4f_down_partial_q5k<T, false><<<grid, Q4F_HC_DOWN_WARPS * WARP_SIZE, 0, stream>>>(
            (const float *) x->data, (const float *) wn->data,
            (const char *) wd->data, wd->nb[1],
            wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
            R, n_rows, hc_dim, P.get(), ssq.get(),
            cnt_off, n_embd, eps, lo_scale, inj_scale, (float *) dst->data, pf);
    }
    CUDA_CHECK(cudaGetLastError());

    if (cnt_off < 0) {
        const int n_out = (n_rows + hc) * T;
        q4f_down_finish<<<(n_out + 255) / 256, 256, 0, stream>>>(
            P.get(), ssq.get(), T, R, hc_inj, n_embd, eps, lo_scale, inj_scale, (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
    }
    g_q4f_mtp_hc_down_count.fetch_add(1, std::memory_order_relaxed);
}

template <int T>
static void q4f_up_q5k_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * wn   = dst->src[1];
    const ggml_tensor * down = dst->src[2];
    const ggml_tensor * wu   = dst->src[3];

    const float   out_scale = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);

    const int n_embd = (int) x->ne[0];
    const int R      = (int) wu->ne[0];

    const float * act = (const float *) down->data;
    const float * r   = act + (int64_t) (R + hc_inj) * T;
    const size_t  smem = (size_t) R * T * sizeof(float);

    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[Q4F-MTP-HC] dsv4_hc_up Q5_K active (T=%d, n_embd=%d, R=%d, q8_out=%d)\n",
                      T, n_embd, R, q8 != nullptr ? 1 : 0);
    }

    const dim3 grid((n_embd + Q4F_HC_UP_WARPS - 1) / Q4F_HC_UP_WARPS);
    const dim3 block(Q4F_HC_UP_WARPS * WARP_SIZE);

    if (q8 == nullptr) {
        q4f_up_gate_q5k<T, 0><<<grid, block, smem, ctx.stream()>>>(
            (const float *) x->data, (const float *) wn->data, act, r,
            (const char *) wu->data, wu->nb[1], n_embd, R, out_scale, (float *) dst->data, nullptr, 0);
    } else {
        const int slot = q4f_hc_up_cnt_slot(ctx);
        GGML_ASSERT(slot >= 0 && n_embd % QK8_1 == 0 && n_embd / QK8_1 <= Q4F_HC_UP_CNT);
        auto kernel = swizzle ? q4f_up_gate_q5k<T, 2> : q4f_up_gate_q5k<T, 1>;
        kernel<<<grid, block, smem, ctx.stream()>>>(
            (const float *) x->data, (const float *) wn->data, act, r,
            (const char *) wu->data, wu->nb[1], n_embd, R, out_scale, (float *) dst->data,
            (block_q8_1 *) q8, slot * Q4F_HC_UP_CNT);
    }
    CUDA_CHECK(cudaGetLastError());
    g_q4f_mtp_hc_up_count.fetch_add(1, std::memory_order_relaxed);
}

#define Q4F_HC_DISPATCH(fn, T_, ...)                                     \
    switch (T_) {                                                        \
        case 1: fn<1>(__VA_ARGS__); break;                               \
        case 2: fn<2>(__VA_ARGS__); break;                               \
        case 3: fn<3>(__VA_ARGS__); break;                               \
        case 4: fn<4>(__VA_ARGS__); break;                               \
        case 5: fn<5>(__VA_ARGS__); break;                               \
        case 6: fn<6>(__VA_ARGS__); break;                               \
        case 7: fn<7>(__VA_ARGS__); break;                               \
        case 8: fn<8>(__VA_ARGS__); break;                               \
        default: GGML_ABORT("hc-mega-q4f: unsupported token count");     \
    }

void ggml_cuda_q4f_hc_down_q5k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost) {
    Q4F_HC_DISPATCH(q4f_down_q5k_launch, (int) dst->src[0]->ne[2], ctx, dst, hpost);
}

void ggml_cuda_q4f_hc_up_q5k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle) {
    Q4F_HC_DISPATCH(q4f_up_q5k_launch, (int) dst->src[0]->ne[2], ctx, dst, q8, swizzle);
}
