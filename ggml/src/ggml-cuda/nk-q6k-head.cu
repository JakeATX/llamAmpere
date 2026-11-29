// NEONKERN NK_Q6K_HEAD: opt-in Ampere 0-SMEM streaming DP4A kernel for Q6_K verify heads.
//
// Targets large Q6_K LM heads (e.g. 248320x5120 at T=4..8, ~1.04 GB weights) where MMQ runs
// at 1 CTA/SM (8 warps/SM) with 4 barriers/superblock and uncoalesced 2-byte weight loads.
// Pre-quantizes [K, T] f32 activations once into L1-resident lane-matched int8 + fp32 scales,
// then streams 2 consecutive block_q6_K (420 B = 105 uint32) per iteration with coalesced
// LDG.E.NA.32 + L2::evict_first, 0 B SMEM, 0 barriers, and native dp4a + fp32 accumulation.

#include "nk-q6k-head.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>

static_assert(sizeof(block_q6_K) == 210, "nk-q6k-head: unexpected block_q6_K size");
static_assert(QK_K == 256, "nk-q6k-head: unexpected QK_K");

#define NK_Q6K_HEAD_MIN_ROWS_DEF 16385
#define NK_Q6K_HEAD_MINT_DEF     4

static std::atomic<int64_t> g_nk_q6k_head_fires{0};
static thread_local bool    g_nk_q6k_head_suppress = false;

static int nk_q6k_parse_nonneg_env(const char * name, const int def_val) {
    const char * e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def_val;
    }
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end == e || *end != '\0') {
        return def_val;
    }
    if (v < 0) {
        return 0;
    }
    return v > INT_MAX ? INT_MAX : (int) v;
}

bool ggml_cuda_nk_q6k_head_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NK_Q6K_HEAD");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static int nk_q6k_head_min_rows() {
    static const int v = nk_q6k_parse_nonneg_env("GGML_CUDA_NK_Q6K_HEAD_MIN_ROWS", NK_Q6K_HEAD_MIN_ROWS_DEF);
    return v;
}

bool ggml_cuda_nk_q6k_head_takes_rows(int64_t nrows) {
    return ggml_cuda_nk_q6k_head_enabled() && !g_nk_q6k_head_suppress && nrows >= nk_q6k_head_min_rows();
}

int64_t ggml_cuda_nk_q6k_head_count() {
    return g_nk_q6k_head_fires.load(std::memory_order_relaxed);
}

void ggml_cuda_nk_q6k_head_set_suppress(bool suppress) {
    g_nk_q6k_head_suppress = suppress;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static int nk_q6k_head_min_t() {
    static const int v = [] {
        const int x = nk_q6k_parse_nonneg_env("GGML_CUDA_NK_Q6K_HEAD_MINT", NK_Q6K_HEAD_MINT_DEF);
        return x < 1 ? 1 : x > 8 ? 8 : x;
    }();
    return v;
}

static bool nk_q6k_head_l2_evict_first_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NK_Q6K_HEAD_L2");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool nk_q6k_head_trace() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NK_TRACE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static __device__ __forceinline__ uint64_t nk_q6k_l2_evict_first() {
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint64_t p = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0;
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ uint32_t nk_q6k_ldg_na_u32(const uint32_t * p, uint64_t l2_pol) {
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint32_t v;
    if constexpr (L2_EF) {
        asm("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;\n"
            : "=r"(v) : "l"(p), "l"(l2_pol));
    } else {
        asm("ld.global.L1::no_allocate.u32 %0, [%1];\n"
            : "=r"(v) : "l"(p));
    }
    return v;
#else
    GGML_UNUSED_VARS(l2_pol);
    return *p;
#endif
}

static __device__ __forceinline__ uint32_t nk_q6k_pack4_i8(const float4 v, const float inv_dx) {
    const uint32_t i0  = __float_as_uint(fmaf(v.x, inv_dx, 12582912.0f));
    const uint32_t i1  = __float_as_uint(fmaf(v.y, inv_dx, 12582912.0f));
    const uint32_t i2  = __float_as_uint(fmaf(v.z, inv_dx, 12582912.0f));
    const uint32_t i3  = __float_as_uint(fmaf(v.w, inv_dx, 12582912.0f));
    const uint32_t p01 = __byte_perm(i0, i1, 0x0040);
    const uint32_t p23 = __byte_perm(i2, i3, 0x0040);
    return __byte_perm(p01, p23, 0x5410);
}

// Step 1: quantize [K, T] f32 activation into per-32 int8 + fp32 scales arranged directly
// for the Q6_K lane map. 1 warp per (superblock, token), 4 warps per 128-thread CTA.
static __global__ void __launch_bounds__(128) k_nk_q6k_quant_x(
        const float * __restrict__ x,
        int2        * __restrict__ qx_q,
        float2      * __restrict__ qx_d,
        const int64_t sx,
        const int     nsb,
        const int     T) {
    const int warp  = (int) threadIdx.x >> 5;
    const int lane  = (int) threadIdx.x & 31;
    const int idx   = (int) blockIdx.x * 4 + warp;
    const int total = nsb * T;
    if (idx >= total) {
        return;
    }

    const int sb  = idx / T;
    const int t   = idx - sb * T;
    const int ip  = lane >> 4;
    const int q32 = (lane >> 3) & 1;
    const int g4  = lane >> 3;
    const int j4  = lane & 7;
    const int ib0 = 4 * ip + q32;
    const int ib1 = ib0 + 2;

    const float * x_sb = x + (int64_t) t * sx + (int64_t) sb * QK_K;
    const float4 v0 = __ldg((const float4 *) (x_sb + ib0 * 32 + j4 * 4));
    const float4 v1 = __ldg((const float4 *) (x_sb + ib1 * 32 + j4 * 4));

    float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));

    float m1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));

    const float dx0     = __fmul_rn(m0, 1.0f / 127.0f);
    const float inv_dx0 = (m0 > 1e-30f) ? __fdiv_rn(127.0f, m0) : 0.0f;
    const float dx1     = __fmul_rn(m1, 1.0f / 127.0f);
    const float inv_dx1 = (m1 > 1e-30f) ? __fdiv_rn(127.0f, m1) : 0.0f;

    const uint32_t q0 = nk_q6k_pack4_i8(v0, inv_dx0);
    const uint32_t q1 = nk_q6k_pack4_i8(v1, inv_dx1);

    qx_q[(int64_t) idx * 32 + lane] = make_int2((int) q0, (int) q1);
    if (j4 == 0) {
        qx_d[(int64_t) (sb * 4 + g4) * T + t] = make_float2(dx0, dx1);
    }
}

// Step 2: 0-SMEM, 0-barrier streaming DP4A kernel for Q6_K with nsb % 2 == 0 (K % 512 == 0).
// Each iteration processes 2 consecutive block_q6_K (420 B = 105 uint32):
//   sb0 (bytes 0..209) is 4-byte aligned in W[0..52];
//   sb1 (bytes 210..419) is shifted by 2 bytes in W[52..104] and realigned via __byte_perm(0x5432).
template <int T, int RW, int NW, int MINB, bool L2_EF>
static __global__ void __launch_bounds__(32 * NW, MINB) k_nk_q6k_head_dp4a(
        const char   * __restrict__ vx,
        const int2   * __restrict__ qx_q,
        const float2 * __restrict__ qx_d,
        float        * __restrict__ dst,
        const int64_t srow,
        const int64_t sd,
        const int     nr,
        const int     nsb) {
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(T >= 1 && T <= 8 && RW * T <= 32, "nk_q6k_head_dp4a shape");
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row0 = ((int) blockIdx.x * NW + warp) * RW;
    if (row0 >= nr) {
        return;
    }

    const int ip           = lane >> 4;
    const int q32          = (lane >> 3) & 1;
    const int g4           = lane >> 3;
    const int j4           = lane & 7;
    const int qh_shift     = 2 * q32;
    const int qh_src_lane  = (ip << 3) | j4;
    const int sc0_src_lane = 16 + 2 * ip;
    const int sc1_src_lane = 17 + 2 * ip;
    const int sc_shift     = (2 * q32 + (j4 >> 2)) * 8;
    const int sc_w3_base   = 4 + 2 * ip;

    const int ql_a1_lane = (lane < 12) ? (20 + lane) : 0;
    const int ql_a2_lane = (lane >= 12) ? (lane - 12) : 0;
    const int ql_b1_lane = (lane < 11) ? (21 + lane) : 0;
    const int ql_b2_lane = (lane >= 11) ? (lane - 11) : 0;

    const int qh_a1_lane = (qh_src_lane < 12) ? (20 + qh_src_lane) : 0;
    const int qh_a2_lane = (qh_src_lane >= 12) ? (qh_src_lane - 12) : 0;
    const int qh_b1_lane = (qh_src_lane < 11) ? (21 + qh_src_lane) : 0;
    const int qh_b2_lane = (qh_src_lane >= 11) ? (qh_src_lane - 11) : 0;

    const char * wp0 = vx + (int64_t) row0 * srow;
    int64_t row_off[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        row_off[r] = (row0 + r < nr) ? (int64_t) r * srow : 0;
    }

    const int2   * pq = qx_q + lane;
    const float2 * pd = qx_d + g4 * T;
    const uint64_t l2_pol = L2_EF ? nk_q6k_l2_evict_first() : 0ull;

    float acc[RW][T];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        // Superblock 0 (bytes 0..209, 4-byte aligned)
        int2   xq[T];
        float2 xd[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            xq[t] = __ldg(pq + t * 32);
            xd[t] = __ldg(pd + t);
        }
        pq += T * 32;
        pd += 4 * T;

        uint32_t w0[RW], w1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint32_t * rp = (const uint32_t *) (wp0 + row_off[r]);
            w0[r] = nk_q6k_ldg_na_u32<L2_EF>(rp + lane, l2_pol);
            w1[r] = nk_q6k_ldg_na_u32<L2_EF>(rp + 32 + lane, l2_pol);
        }

#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint32_t ql_w  = w0[r];
            const uint32_t qh_w  = __shfl_sync(0xffffffffu, w1[r], qh_src_lane);
            const uint32_t sc0_w = __shfl_sync(0xffffffffu, w1[r], sc0_src_lane);
            const uint32_t sc1_w = __shfl_sync(0xffffffffu, w1[r], sc1_src_lane);
            const uint32_t d_w   = __shfl_sync(0xffffffffu, w1[r], 20);

            const uint32_t qh_s = qh_w >> qh_shift;
            const int q0 = (int) __vsub4(((ql_w >> 0) & 0x0F0F0F0Fu) | ((qh_s << 4) & 0x30303030u), 0x20202020u);
            const int q1 = (int) __vsub4(((ql_w >> 4) & 0x0F0F0F0Fu) | ( qh_s       & 0x30303030u), 0x20202020u);
            const int sc0 = (int) (int8_t) ((sc0_w >> sc_shift) & 0xFFu);
            const int sc1 = (int) (int8_t) ((sc1_w >> sc_shift) & 0xFFu);
            const float d   = __half2float(__ushort_as_half((uint16_t) (d_w & 0xFFFFu)));
            const float ds0 = d * (float) sc0;
            const float ds1 = d * (float) sc1;

#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int dot0 = __dp4a(q0, xq[t].x, 0);
                const int dot1 = __dp4a(q1, xq[t].y, 0);
                acc[r][t] = fmaf(__int2float_rn(dot0), ds0 * xd[t].x, acc[r][t]);
                acc[r][t] = fmaf(__int2float_rn(dot1), ds1 * xd[t].y, acc[r][t]);
            }
        }

        // Superblock 1 (bytes 210..419, shifted by 2 bytes; reuses w1[r] lanes 20..31)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            xq[t] = __ldg(pq + t * 32);
            xd[t] = __ldg(pd + t);
        }
        pq += T * 32;
        pd += 4 * T;

        uint32_t w2[RW], w3[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint32_t * rp = (const uint32_t *) (wp0 + row_off[r]);
            w2[r] = nk_q6k_ldg_na_u32<L2_EF>(rp + 64 + lane, l2_pol);
            w3[r] = (lane < 9) ? nk_q6k_ldg_na_u32<L2_EF>(rp + 96 + lane, l2_pol) : 0u;
        }
        wp0 += 420;

#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint32_t ql_a1 = __shfl_sync(0xffffffffu, w1[r], ql_a1_lane);
            const uint32_t ql_a2 = __shfl_sync(0xffffffffu, w2[r], ql_a2_lane);
            const uint32_t ql_b1 = __shfl_sync(0xffffffffu, w1[r], ql_b1_lane);
            const uint32_t ql_b2 = __shfl_sync(0xffffffffu, w2[r], ql_b2_lane);
            const uint32_t ql_a  = (lane < 12) ? ql_a1 : ql_a2;
            const uint32_t ql_b  = (lane < 11) ? ql_b1 : ql_b2;
            const uint32_t ql_w  = __byte_perm(ql_a, ql_b, 0x5432);

            const uint32_t qh_a1 = __shfl_sync(0xffffffffu, w2[r], qh_a1_lane);
            const uint32_t qh_a2 = __shfl_sync(0xffffffffu, w3[r], qh_a2_lane);
            const uint32_t qh_b1 = __shfl_sync(0xffffffffu, w2[r], qh_b1_lane);
            const uint32_t qh_b2 = __shfl_sync(0xffffffffu, w3[r], qh_b2_lane);
            const uint32_t qh_a  = (qh_src_lane < 12) ? qh_a1 : qh_a2;
            const uint32_t qh_b  = (qh_src_lane < 11) ? qh_b1 : qh_b2;
            const uint32_t qh_w  = __byte_perm(qh_a, qh_b, 0x5432);

            const uint32_t s_a   = __shfl_sync(0xffffffffu, w3[r], sc_w3_base + 0);
            const uint32_t s_b   = __shfl_sync(0xffffffffu, w3[r], sc_w3_base + 1);
            const uint32_t s_c   = __shfl_sync(0xffffffffu, w3[r], sc_w3_base + 2);
            const uint32_t sc0_w = __byte_perm(s_a, s_b, 0x5432);
            const uint32_t sc1_w = __byte_perm(s_b, s_c, 0x5432);
            const uint32_t d_w   = __shfl_sync(0xffffffffu, w3[r], 8);

            const uint32_t qh_s = qh_w >> qh_shift;
            const int q0 = (int) __vsub4(((ql_w >> 0) & 0x0F0F0F0Fu) | ((qh_s << 4) & 0x30303030u), 0x20202020u);
            const int q1 = (int) __vsub4(((ql_w >> 4) & 0x0F0F0F0Fu) | ( qh_s       & 0x30303030u), 0x20202020u);
            const int sc0 = (int) (int8_t) ((sc0_w >> sc_shift) & 0xFFu);
            const int sc1 = (int) (int8_t) ((sc1_w >> sc_shift) & 0xFFu);
            const float d   = __half2float(__ushort_as_half((uint16_t) (d_w >> 16)));
            const float ds0 = d * (float) sc0;
            const float ds1 = d * (float) sc1;

#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int dot0 = __dp4a(q0, xq[t].x, 0);
                const int dot1 = __dp4a(q1, xq[t].y, 0);
                acc[r][t] = fmaf(__int2float_rn(dot0), ds0 * xd[t].x, acc[r][t]);
                acc[r][t] = fmaf(__int2float_rn(dot1), ds1 * xd[t].y, acc[r][t]);
            }
        }
    }

    float out = 0.0f;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, off);
            }
            if (lane == r * T + t) {
                out = s;
            }
        }
    }
    if (lane < RW * T) {
        const int r = lane / T;
        const int t = lane - r * T;
        if (row0 + r < nr) {
            dst[(int64_t) t * sd + row0 + r] = out;
        }
    }
#else
    GGML_UNUSED_VARS(vx, qx_q, qx_d, dst, srow, sd, nr, nsb);
    NO_DEVICE_CODE;
#endif
}

template <int T, int RW, int NW, int MINB, bool L2_EF>
static void nk_q6k_head_launch_t(
        const char * vx, const int2 * qx_q, const float2 * qx_d, float * dst,
        const int64_t srow, const int64_t sd, const int nr, const int nsb, cudaStream_t stream) {
    const uint32_t grid = (uint32_t) (((int64_t) nr + RW * NW - 1) / (RW * NW));
    k_nk_q6k_head_dp4a<T, RW, NW, MINB, L2_EF><<<grid, 32 * NW, 0, stream>>>(
        vx, qx_q, qx_d, dst, srow, sd, nr, nsb);
}

template <bool L2_EF>
static void nk_q6k_head_dispatch(
        const char * vx, const int2 * qx_q, const float2 * qx_d, float * dst,
        const int64_t srow, const int64_t sd, const int nr, const int nsb, const int T, cudaStream_t stream) {
    switch (T) {
        case 1: nk_q6k_head_launch_t<1, 4, 4, 8, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        case 2: nk_q6k_head_launch_t<2, 4, 4, 8, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        case 3: nk_q6k_head_launch_t<3, 4, 4, 8, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        case 4: nk_q6k_head_launch_t<4, 4, 4, 8, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        case 5: nk_q6k_head_launch_t<5, 3, 4, 8, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        case 6: nk_q6k_head_launch_t<6, 2, 4, 6, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        case 7: nk_q6k_head_launch_t<7, 2, 4, 6, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        case 8: nk_q6k_head_launch_t<8, 2, 4, 6, L2_EF>(vx, qx_q, qx_d, dst, srow, sd, nr, nsb, stream); break;
        default: GGML_ABORT("nk_q6k_head_dp4a: invalid T");
    }
}

static bool nk_q6k_head_device_ok(const ggml_backend_cuda_context & ctx) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) &&
        ggml_cuda_info().devices[ctx.device].warp_size == 32;
}

static void nk_q6k_head_log_active() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[NK_Q6K_HEAD] active (l2_ef=%d, min_rows=%d, min_t=%d)\n",
            (int) nk_q6k_head_l2_evict_first_enabled(), nk_q6k_head_min_rows(), nk_q6k_head_min_t());
    }
}

bool ggml_cuda_nk_q6k_head_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst,
        bool                force_enable,
        bool                respect_mint) {
    if ((g_nk_q6k_head_suppress && !force_enable) ||
            (!force_enable && !ggml_cuda_nk_q6k_head_enabled()) ||
            !nk_q6k_head_device_ok(ctx)) {
        return false;
    }
    if (!src0 || !src1 || !dst || !src0->data || !src1->data || !dst->data ||
            src0->type != GGML_TYPE_Q6_K || !src0->buffer ||
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }

    const int64_t ne10 = src0->ne[0];
    const int64_t T    = src1->ne[1];
    const int min_t    = respect_mint ? nk_q6k_head_min_t() : 1;
    const int min_rows = nk_q6k_head_min_rows();
    if (T < min_t || T > 8 || ne10 < 2 * QK_K || ne10 % (2 * QK_K) != 0 ||
            ne10 / QK_K > INT_MAX / 256) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q6_K) || src0->ne[1] <= 0 || src0->ne[1] < min_rows || src0->ne[1] > INT_MAX ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src0->nb[1] != (size_t) (ne10 / QK_K) * sizeof(block_q6_K) ||
            (uintptr_t) src0->data % 16 != 0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || src1->ne[0] != ne10 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] || dst->ne[1] != T ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != sizeof(float) ||
            dst->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const int nr  = (int) src0->ne[1];
    const int nsb = (int) (ne10 / QK_K);
    const int Ti  = (int) T;

    const size_t q_bytes   = (size_t) nsb * (size_t) Ti * 32u * sizeof(int2);
    const size_t d_bytes   = (size_t) nsb * 4u * (size_t) Ti * sizeof(float2);
    const size_t tot_bytes = (q_bytes + d_bytes + 15u) & ~size_t(15u);
    ggml_cuda_pool_alloc<char> qx_buf(ctx.pool(), tot_bytes);

    int2   * qx_q = (int2 *)   qx_buf.get();
    float2 * qx_d = (float2 *) (qx_buf.get() + q_bytes);

    nk_q6k_head_log_active();

    cudaStream_t stream = ctx.stream();
    const char  * vx   = (const char *)  src0->data;
    const float * x    = (const float *) src1->data;
    float       * out  = (float *)       dst->data;
    const int64_t srow = (int64_t) src0->nb[1];
    const int64_t sx   = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t sd   = (int64_t) (dst->nb[1] / sizeof(float));

    const uint32_t q_grid = (uint32_t) (((int64_t) nsb * Ti + 3) / 4);
    k_nk_q6k_quant_x<<<q_grid, 128, 0, stream>>>(x, qx_q, qx_d, sx, nsb, Ti);

    const bool l2_ef = nk_q6k_head_l2_evict_first_enabled();
    if (l2_ef) {
        nk_q6k_head_dispatch<true>(vx, qx_q, qx_d, out, srow, sd, nr, nsb, Ti, stream);
    } else {
        nk_q6k_head_dispatch<false>(vx, qx_q, qx_d, out, srow, sd, nr, nsb, Ti, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const int64_t fire = g_nk_q6k_head_fires.fetch_add(1, std::memory_order_relaxed) + 1;
    if (nk_q6k_head_trace() && fire <= 16) {
        GGML_LOG_WARN("[NK_Q6K_HEAD] trace #%lld (l2_ef=%d): rows=%d K=%d T=%d qx=%zu B\n",
            (long long) fire, (int) l2_ef, nr, nsb * QK_K, Ti, tot_bytes);
    }
    return true;
}

#else

bool ggml_cuda_nk_q6k_head_mul_mat(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool, bool) {
    return false;
}

#endif
