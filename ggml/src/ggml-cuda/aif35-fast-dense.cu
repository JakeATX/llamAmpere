// =================================================================================================
// Fast dense single-token (N=1) and small-batch (N<=8) IMMA kernels for
// GGML_TYPE_AIF35_V3 (SPAN=256) and GGML_TYPE_AIF35_V3_128 (SPAN=128) on NVIDIA Ampere (SM >= 8.0).
//
// Key optimizations (bit-exact vs k_aif35v3_decode_t1 / k_aif35v3_decode_t8_imma):
//   1. Exact nibble-sum SWAR identity:
//        (ab & 0x0F0F0F0Fu) + ((ab >> 4) & 0x0F0F0F0Fu) == ab - 15u * ((ab >> 4) & 0x0F0F0F0Fu)
//      Since every byte satisfies 16*h + l >= 15*h and 15*h <= 225 < 256, zero inter-byte
//      borrow/carry occurs for any 32-bit input. Lowers to 1 SHF + 1 LOP3 + 1 IMAD (3 ops vs 4).
//   2. 0x0101 byte-pair folding:
//        m0 = n0 * 0x0101u; m1 = n1 * 0x0101u; return prmt(m0, m1, 0x7531u);
//      Each summed byte is <= 60 < 256 (zero carry). Cuts PRMT count by 25% (4 -> 3 per quad)
//      and removes 1 IADD per quad.
//   3. Strict <= 64-register launch bounds (128x8 / 256x4) with zero stack/spills:
//      Eliminates the 78-register cap on N<=8 IMMA (24 -> 32 warps/SM on sm_86).
//   4. L2::evict_first + L2::256B streaming cp.async.cg weight loads for dense decode.
//
// Kill switch: GGML_CUDA_AIF35_FAST_DENSE=0 (default ON = 1).
// =================================================================================================

#include "aif35-fast-dense.cuh"
#include "ampere-opt.cuh"
#include "ggml-aif35v3.h"

#include <cstdlib>

namespace {

static inline bool aif35_fast_env_on(const char * name, bool default_on) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return default_on;
    }
    return std::atoi(v) != 0;
}

} // namespace

bool ggml_cuda_aif35_fast_dense_enabled() {
    static const bool on = aif35_fast_env_on("GGML_CUDA_AIF35_FAST_DENSE", false);
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_aif35_fast_dense_t1_try(
        int, const uint8_t *, const int8_t *, const float2 *, float *,
        int, int, bool, bool, cudaStream_t) {
    return false;
}

bool ggml_cuda_aif35_fast_dense_t8_try(
        int, const uint8_t *, const int8_t *, const float2 *, float *,
        int, int, int, bool, cudaStream_t) {
    return false;
}

#else // NVIDIA CUDA

namespace aif35_fast {

static constexpr uint32_t MUL_A     = AIF35_V3_IH4_MUL_A;
static constexpr uint32_t MUL_B     = AIF35_V3_IH4_MUL_B;
static constexpr float    NEG_BIAS  = -AIF35_V3_IH4_BIAS;
static constexpr int      CH_BYTES  = AIF35_V3_CHUNK_BYTES;
static constexpr int      SC_BYTES  = AIF35_V3_SCALE_BYTES;
static constexpr uint32_t ROW8_OFF  = 8u * AIF35_V3_ROW_CHUNK_BYTES;

template <int SPAN> constexpr __host__ __device__ int chunks_per_span() { return SPAN / 128; }
template <int SPAN> constexpr __host__ __device__ int span_bytes()      { return SC_BYTES + chunks_per_span<SPAN>() * CH_BYTES; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ void warpsync_all() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

static __device__ __forceinline__ uint32_t lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void cp_chunk896_ef256(
        uint32_t sm_cp0, uint32_t sm_cp1, const uint8_t * pp, int lane, bool is_lane24, uint64_t l2_pol) {
    amp_cp_async_cg16_ef256_u32(sm_cp0, pp + lane * 16, l2_pol);
    if (is_lane24) {
        amp_cp_async_cg16_ef256_u32(sm_cp1, pp + 512 + lane * 16, l2_pol);
    }
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
        : "memory");
}

static __device__ __forceinline__ uint32_t sum_nibbles_sub15(uint32_t ab) {
    return ab - 15u * ((ab >> 4) & 0x0F0F0F0Fu);
}

// Bit-exact reduced-PRMT quad decoder: 2 states (s0, s1) -> 4 unsigned bytes [0..60].
static __device__ __forceinline__ uint32_t decode_quad_fast(uint32_t s0, uint32_t s1) {
    const uint32_t a0 = s0 * MUL_A;
    const uint32_t b0 = s0 * MUL_B;
    const uint32_t a1 = s1 * MUL_A;
    const uint32_t b1 = s1 * MUL_B;
    const uint32_t m0 = sum_nibbles_sub15(prmt_u32(a0, b0, 0x7632u)) * 0x0101u;
    const uint32_t m1 = sum_nibbles_sub15(prmt_u32(a1, b1, 0x7632u)) * 0x0101u;
    return prmt_u32(m0, m1, 0x7531u);
}

static __device__ __forceinline__ uint32_t decode_window_fast(uint32_t f) {
    return decode_quad_fast(f & 0xFFFFu, (f >> 7) & 0xFFFFu);
}

template <int SPAN, int WARPS>
struct SpanStepper {
    static constexpr int SC_N       = chunks_per_span<SPAN>();
    static constexpr int BLK_B      = span_bytes<SPAN>();
    static constexpr bool CONST_SUB = (WARPS % SC_N == 0);
    const uint8_t * blk_ptr;
    const uint8_t * pay_cur;
    int sub;

    __device__ __forceinline__ void init(const uint8_t * slab_base, int ch_start) {
        if constexpr (CONST_SUB) {
            const int sp_i = ch_start / SC_N;
            const int sub0 = ch_start % SC_N;
            blk_ptr = slab_base + (int64_t) sp_i * BLK_B;
            pay_cur = blk_ptr + SC_BYTES + sub0 * CH_BYTES;
            sub = 0;
        } else {
            blk_ptr = slab_base + (int64_t) (ch_start / SC_N) * BLK_B;
            sub = ch_start % SC_N;
            pay_cur = blk_ptr + SC_BYTES + sub * CH_BYTES;
        }
    }

    __device__ __forceinline__ const uint8_t * pay_ptr() const {
        if constexpr (CONST_SUB) return pay_cur;
        else return blk_ptr + SC_BYTES + sub * CH_BYTES;
    }

    __device__ __forceinline__ const half * sc_ptr() const {
        return reinterpret_cast<const half *>(blk_ptr);
    }

    __device__ __forceinline__ void advance() {
        if constexpr (CONST_SUB) {
            constexpr int64_t STEP_B = (int64_t) (WARPS / SC_N) * BLK_B;
            blk_ptr += STEP_B;
            pay_cur += STEP_B;
        } else {
            sub += WARPS;
#pragma unroll
            for (int k = 0; k < (WARPS + SC_N - 1) / SC_N; ++k) {
                if (sub >= SC_N) {
                    sub -= SC_N;
                    blk_ptr += BLK_B;
                }
            }
        }
    }
};

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// Fast Dense N = 1 Direct Decode (dp4a, reduced-PRMT SWAR decode, L2::evict_first.L2::256B)
// =================================================================================================
template <int SPAN, int WARPS, int MIN_BLK, bool SPLIT_K = false>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
k_aif35_fast_t1(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y,
        int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int mbase = (int) blockIdx.x * 16;
    if (mbase >= M) return;

    const int nch  = K >> 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = W_slab + (int64_t) blockIdx.x * slab_stride;

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][14];
        float    red[WARPS][16][4];
    } smem;

    constexpr uint32_t SB = (uint32_t) CH_BYTES;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 7) >> 1;
    const int w4_idx      = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_we  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w4_idx]);

    int ch_beg = 0, ch_end = nch;
    if constexpr (SPLIT_K) {
        const int half_ch = nch >> 1;
        ch_beg = (blockIdx.y == 0) ? 0 : half_ch;
        ch_end = (blockIdx.y == 0) ? half_ch : nch;
    }
    const int ch_me = ch_beg + warp;
    const int nmy   = (ch_end > ch_me) ? ((ch_end - ch_me + WARPS - 1) / WARPS) : 0;

    SpanStepper<SPAN, WARPS> st_cp, st_sc;
    st_cp.init(my_slab, ch_me);
    st_sc.init(my_slab, ch_me);

    const int8_t * xq_cur  = X_q8 + (int64_t) ch_me * 128 + t * 32;
    const float2 * xds_cur = X_ds + ch_me;
    const bool is_lane24   = (lane < 24);
    const float bias_t     = (t == 0) ? NEG_BIAS : 0.0f;
    const uint64_t l2_pol  = amp_l2_policy_evict_first();

    if (nmy > 0) {
        cp_chunk896_ef256(sm_cp0, sm_cp1, st_cp.pay_ptr(), lane, is_lane24, l2_pol);
        cp_async_commit();
        st_cp.advance();
    }

    float acc0 = 0.0f, acc1 = 0.0f;

    auto eval_row = [&](uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, uint32_t we, int4 x_lo, int4 x_hi) -> int {
        const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
        const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
        const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
        const uint32_t u3 = __funnelshift_r(wd, we, sh0);
        int dp = 0;
        dp = __dp4a((int) decode_window_fast(u0),                           x_lo.x, dp);
        dp = __dp4a((int) decode_window_fast(__funnelshift_r(u0, u1, 14u)), x_lo.y, dp);
        dp = __dp4a((int) decode_window_fast(__funnelshift_r(u0, u1, 28u)), x_lo.z, dp);
        dp = __dp4a((int) decode_window_fast(__funnelshift_r(u1, u2, 10u)), x_lo.w, dp);
        dp = __dp4a((int) decode_window_fast(__funnelshift_r(u1, u2, 24u)), x_hi.x, dp);
        dp = __dp4a((int) decode_window_fast(__funnelshift_r(u2, u3,  6u)), x_hi.y, dp);
        dp = __dp4a((int) decode_window_fast(__funnelshift_r(u2, u3, 20u)), x_hi.z, dp);
        dp = __dp4a((int) decode_window_fast(u3 >> 2u),                     x_hi.w, dp);
        return dp;
    };

    auto step = [&](int slot, bool issue_next) {
        const uint32_t off = (uint32_t) slot * SB;
        const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

        const int4   x_lo = __ldg(reinterpret_cast<const int4 *>(xq_cur +  0));
        const int4   x_hi = __ldg(reinterpret_cast<const int4 *>(xq_cur + 16));
        const float2 ds   = __ldg(xds_cur);
        const half * sp   = st_sc.sc_ptr();
        const float  wsc0 = __half2float(__ldg(&sp[g]));
        const float  wsc1 = __half2float(__ldg(&sp[g + 8]));

        cp_async_wait<0>();
        warpsync_all();

        if (issue_next) {
            cp_chunk896_ef256(sm_cp0 + nxt, sm_cp1 + nxt, st_cp.pay_ptr(), lane, is_lane24, l2_pol);
            cp_async_commit();
            st_cp.advance();
        }

        xq_cur  += (int64_t) WARPS * 128;
        xds_cur += WARPS;
        st_sc.advance();

        const int dp0 = eval_row(lds_u32(sm_wa + off), lds_u32(sm_wa + off + 4u),
                                 lds_u32(sm_wa + off + 8u), lds_u32(sm_wa + off + 12u),
                                 lds_u32(sm_we + off), x_lo, x_hi);
        const int dp1 = eval_row(lds_u32(sm_wa + off + ROW8_OFF), lds_u32(sm_wa + off + ROW8_OFF + 4u),
                                 lds_u32(sm_wa + off + ROW8_OFF + 8u), lds_u32(sm_wa + off + ROW8_OFF + 12u),
                                 lds_u32(sm_we + off + ROW8_OFF), x_lo, x_hi);

        acc0 += wsc0 * __fmaf_rn(ds.y, bias_t, (float) dp0 * ds.x);
        acc1 += wsc1 * __fmaf_rn(ds.y, bias_t, (float) dp1 * ds.x);
    };

    int i = 0;
#pragma unroll 1
    for (; i + 1 < nmy; i += 2) {
        step(0, true);
        step(1, (i + 2) < nmy);
    }
    if (i < nmy) {
        step(0, false);
    }

    __syncthreads();
    smem.red[warp][g][t]     = acc0;
    smem.red[warp][g + 8][t] = acc1;
    __syncthreads();

    if (tid < 16 && (mbase + tid) < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += smem.red[w][tid][0] + smem.red[w][tid][1] + smem.red[w][tid][2] + smem.red[w][tid][3];
        }
        if constexpr (SPLIT_K) {
            atomicAdd(&Y[mbase + tid], sum);
        } else {
            Y[mbase + tid] = sum;
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) Y; (void) M; (void) K;
#endif
}

// =================================================================================================
// Fast Dense N = 2..8 (and small-M N <= 16) IMMA.16832.S8
//   Drops register usage from 78 -> <= 64 (24 -> 32 warps/SM on sm_86) with reduced-PRMT decode.
// =================================================================================================
template <int SPAN, int WARPS, int MIN_BLK, bool SPLIT_K = false>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
k_aif35_fast_t8_imma(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y,
        int M, int K, int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int mbase = (int) blockIdx.x * 16;
    if (mbase >= M) return;

    const int nbase = SPLIT_K ? 0 : ((int) blockIdx.y * 8);
    if (nbase >= N) return;
    const int n_tok = min(8, N - nbase);

    const int nch  = K >> 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = W_slab + (int64_t) blockIdx.x * slab_stride;

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][14];
        float    out[WARPS][8][16];
    } smem;

    constexpr uint32_t SB = (uint32_t) CH_BYTES;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 7) >> 1;
    const int w4_idx      = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_we  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w4_idx]);

    int ch_beg = 0, ch_end = nch;
    if constexpr (SPLIT_K) {
        const int half_ch = nch >> 1;
        ch_beg = (blockIdx.y == 0) ? 0 : half_ch;
        ch_end = (blockIdx.y == 0) ? half_ch : nch;
    }
    const int ch_me = ch_beg + warp;
    const int nmy   = (ch_end > ch_me) ? ((ch_end - ch_me + WARPS - 1) / WARPS) : 0;

    SpanStepper<SPAN, WARPS> st_cp, st_sc;
    st_cp.init(my_slab, ch_me);
    st_sc.init(my_slab, ch_me);

    const bool has_row = (g < n_tok);
    const bool live_r0 = (t * 2 < n_tok);
    const bool live_r1 = (t * 2 + 1 < n_tok);
    const int tok_b    = has_row ? (nbase + g) : 0;
    const int tok_c0   = live_r0 ? (nbase + t * 2) : 0;
    const int tok_c1   = live_r1 ? (nbase + t * 2 + 1) : 0;
    const int8_t * xb_cur   = X_q8 + (int64_t) tok_b * K + (int64_t) ch_me * 128 + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) tok_c0 * nch + ch_me;
    const float2 * xds1_cur = X_ds + (int64_t) tok_c1 * nch + ch_me;
    const bool is_lane24    = (lane < 24);
    const uint64_t l2_pol   = amp_l2_policy_evict_first();

    if (nmy > 0) {
        cp_chunk896_ef256(sm_cp0, sm_cp1, st_cp.pay_ptr(), lane, is_lane24, l2_pol);
        cp_async_commit();
        st_cp.advance();
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto step = [&](int slot, bool issue_next) {
        const uint32_t off = (uint32_t) slot * SB;
        const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

        const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0   = live_r0 ? __ldg(xds0_cur) : make_float2(0.0f, 0.0f);
        const float2 ds1   = live_r1 ? __ldg(xds1_cur) : make_float2(0.0f, 0.0f);
        const half * sp    = st_sc.sc_ptr();
        const float  wsc0  = __half2float(__ldg(&sp[g]));
        const float  wsc1  = __half2float(__ldg(&sp[g + 8]));

        cp_async_wait<0>();
        warpsync_all();

        if (issue_next) {
            cp_chunk896_ef256(sm_cp0 + nxt, sm_cp1 + nxt, st_cp.pay_ptr(), lane, is_lane24, l2_pol);
            cp_async_commit();
            st_cp.advance();
        }

        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;
        st_sc.advance();

        const uint32_t a0 = lds_u32(sm_wa + off),       b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u),  d0 = lds_u32(sm_wa + off + 12u);
        const uint32_t e0 = lds_u32(sm_we + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);
        const uint32_t u3_0 = __funnelshift_r(d0, e0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + ROW8_OFF),       b1 = lds_u32(sm_wa + off + ROW8_OFF + 4u);
        const uint32_t c1 = lds_u32(sm_wa + off + ROW8_OFF + 8u),  d1 = lds_u32(sm_wa + off + ROW8_OFF + 12u);
        const uint32_t e1 = lds_u32(sm_we + off + ROW8_OFF);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);
        const uint32_t u3_1 = __funnelshift_r(d1, e1, sh0);

        int c[4] = { 0, 0, 0, 0 };
        uint32_t fa[4];

        fa[0] = decode_window_fast(u0_0);
        fa[2] = decode_window_fast(__funnelshift_r(u0_0, u1_0, 14u));
        fa[1] = decode_window_fast(u0_1);
        fa[3] = decode_window_fast(__funnelshift_r(u0_1, u1_1, 14u));
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        fa[0] = decode_window_fast(__funnelshift_r(u0_0, u1_0, 28u));
        fa[2] = decode_window_fast(__funnelshift_r(u1_0, u2_0, 10u));
        fa[1] = decode_window_fast(__funnelshift_r(u0_1, u1_1, 28u));
        fa[3] = decode_window_fast(__funnelshift_r(u1_1, u2_1, 10u));
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        fa[0] = decode_window_fast(__funnelshift_r(u1_0, u2_0, 24u));
        fa[2] = decode_window_fast(__funnelshift_r(u2_0, u3_0,  6u));
        fa[1] = decode_window_fast(__funnelshift_r(u1_1, u2_1, 24u));
        fa[3] = decode_window_fast(__funnelshift_r(u2_1, u3_1,  6u));
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        fa[0] = decode_window_fast(__funnelshift_r(u2_0, u3_0, 20u));
        fa[2] = decode_window_fast(u3_0 >> 2u);
        fa[1] = decode_window_fast(__funnelshift_r(u2_1, u3_1, 20u));
        fa[3] = decode_window_fast(u3_1 >> 2u);
        mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

        acc[0] += wsc0 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[0] * ds0.x);
        acc[1] += wsc0 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[1] * ds1.x);
        acc[2] += wsc1 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[2] * ds0.x);
        acc[3] += wsc1 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[3] * ds1.x);
    };

    int i = 0;
#pragma unroll 1
    for (; i + 1 < nmy; i += 2) {
        step(0, true);
        step(1, (i + 2) < nmy);
    }
    if (i < nmy) {
        step(0, false);
    }

    __syncthreads();
    smem.out[warp][t * 2 + 0][g]     = acc[0];
    smem.out[warp][t * 2 + 1][g]     = acc[1];
    smem.out[warp][t * 2 + 0][g + 8] = acc[2];
    smem.out[warp][t * 2 + 1][g + 8] = acc[3];
    __syncthreads();

    if (tid < n_tok * 16) {
        const int n_loc = tid >> 4;
        const int row   = tid & 15;
        if (mbase + row < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                sum += smem.out[w][n_loc][row];
            }
            float * yp = &Y[(int64_t) (nbase + n_loc) * M + mbase + row];
            if constexpr (SPLIT_K) atomicAdd(yp, sum);
            else                   *yp = sum;
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) Y; (void) M; (void) K; (void) N;
#endif
}

template <int SPAN>
static void launch_t1(
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, bool use_splitk, cudaStream_t stream) {
    const int nch = K >> 7;
    const int ng  = M >> 4;
    if (use_splitk) {
        if (M > 2560 && nch >= 16) {
            k_aif35_fast_t1<SPAN, 8, 4, false><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, Y, M, K);
        } else if (M > 1024 && nch >= 32) {
            k_aif35_fast_t1<SPAN, 16, 2, false><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, Y, M, K);
        } else {
            CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) M * sizeof(float), stream));
            k_aif35_fast_t1<SPAN, 4, 8, true><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K);
        }
    } else {
        k_aif35_fast_t1<SPAN, 4, 8, false><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K);
    }
}

template <int SPAN>
static void launch_t8(
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, int N, bool use_splitk, cudaStream_t stream) {
    const int nch = K >> 7;
    const int ng  = M >> 4;
    if (N <= 8) {
        if (use_splitk) {
            if (M > 2560 && nch >= 16) {
                k_aif35_fast_t8_imma<SPAN, 8, 4, false><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N);
            } else if (M > 1024 && nch >= 32) {
                k_aif35_fast_t8_imma<SPAN, 16, 2, false><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N);
            } else {
                CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
                k_aif35_fast_t8_imma<SPAN, 4, 8, true><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N);
            }
        } else {
            k_aif35_fast_t8_imma<SPAN, 4, 8, false><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N);
        }
    } else {
        const int ny = (N + 7) >> 3;
        k_aif35_fast_t8_imma<SPAN, 4, 8, false><<<dim3(ng, ny), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N);
    }
}

} // namespace aif35_fast

bool ggml_cuda_aif35_fast_dense_t1_try(
        int span,
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, bool allow_splitk, bool use_splitk, cudaStream_t stream) {
    (void) allow_splitk;
    if (!ggml_cuda_aif35_fast_dense_enabled()) {
        return false;
    }
    if (span == 256) {
        aif35_fast::launch_t1<256>(W, X_q8, X_ds, Y, M, K, use_splitk, stream);
    } else if (span == 128) {
        aif35_fast::launch_t1<128>(W, X_q8, X_ds, Y, M, K, use_splitk, stream);
    } else {
        return false;
    }
    return true;
}

bool ggml_cuda_aif35_fast_dense_t8_try(
        int span,
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, int N, bool use_splitk, cudaStream_t stream) {
    if (!ggml_cuda_aif35_fast_dense_enabled()) {
        return false;
    }
    if (span == 256) {
        aif35_fast::launch_t8<256>(W, X_q8, X_ds, Y, M, K, N, use_splitk, stream);
    } else if (span == 128) {
        aif35_fast::launch_t8<128>(W, X_q8, X_ds, Y, M, K, N, use_splitk, stream);
    } else {
        return false;
    }
    return true;
}

#endif // NVIDIA CUDA
