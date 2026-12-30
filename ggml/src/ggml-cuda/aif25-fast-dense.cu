// =================================================================================================
// GGML_TYPE_AIF25_V3 (SPAN=256) & GGML_TYPE_AIF25_V3_128 (SPAN=128)
// Fast Balanced-Wave (Stream-K) Dense N=1..8 Kernels for NVIDIA Ampere (SM >= 8.0)
//
// When ng = M / 16 produces an uneven wave across the GPU's SMs (e.g. ng=416 on 82 SMs -> 6/5
// imbalance = +18.6% tail cost, or ng=256 on 82 SMs -> 4/3 imbalance = +28% tail cost),
// splitting the flat (slab, span) space evenly across nsm * 8 CTAs (32 warps/SM, zero tail wave)
// with overlapped cp.async.ca double-buffering (wait<1>()) keeps every SM saturated.
//
// GGML_CUDA_AIF25_FAST_DENSE=1 turns it on (off by default).
// =================================================================================================

#include "aif25-fast-dense.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

static inline bool aif25_fast_dense_enabled() {
    static const bool on = []() {
        const char * v = std::getenv("GGML_CUDA_AIF25_FAST_DENSE");
        if (!v || !*v) {
            return false; // off until measured in 1.0
        }
        return std::atoi(v) != 0;
    }();
    return on;
}

} // namespace

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_aif25_fast_dense_try(
        ggml_backend_cuda_context &, int,
        const uint8_t *, const int8_t *, const float2 *, float *,
        int, int, int, cudaStream_t) {
    return false;
}

#else // NVIDIA CUDA

namespace aif25_fast_dense {

static constexpr uint32_t AIF_MUL  = 0x87D8D12Du;
static constexpr float    NEG_BIAS = -22.5f;
static constexpr int      CH_BYTES = 640;
static constexpr int      SC_BYTES = 32;

template <int SPAN> constexpr __host__ __device__ int chunks_per_span() { return SPAN / 128; }
template <int SPAN> constexpr __host__ __device__ int span_bytes()      { return SC_BYTES + chunks_per_span<SPAN>() * CH_BYTES; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t fd_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ uint32_t fd_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ uint32_t fd_lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ void fd_cp_async_ca16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}

static __device__ __forceinline__ void fd_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void fd_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void fd_warpsync() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

static __device__ __forceinline__ void fd_mma_m16n8k32_s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
        : "memory");
}

static __device__ __forceinline__ uint32_t fd_decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * AIF_MUL;
    const uint32_t p1 = s1 * AIF_MUL;
    const uint32_t X  = fd_prmt(p0, p1, 0x6723u);
    const uint32_t B1 = fd_prmt(p0, p1, 0x5511u);
    const uint32_t g0 = B1 & 0x000F000Fu;
    const uint32_t g  = fd_lop3_or_and(g0, B1 >> 4, 0x0F000F00u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    return f0 + f1 + g;
}

static __device__ __forceinline__ void fd_decode_window_2q(uint32_t f, uint32_t & q01, uint32_t & q23) {
    q01 = fd_decode_quad_ih3( f        & 0xFFFFu, (f >>  5) & 0xFFFFu);
    q23 = fd_decode_quad_ih3((f >> 10) & 0xFFFFu, (f >> 15) & 0xFFFFu);
}

static __device__ __forceinline__ int fd_eval_row_dp4a(
        uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, uint32_t sh0, int4 x_lo, int4 x_hi) {
    const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
    const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
    const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
    uint32_t q01, q23;
    int dp = 0;

    fd_decode_window_2q(u0, q01, q23);
    dp = __dp4a((int) q01, x_lo.x, dp);
    dp = __dp4a((int) q23, x_lo.y, dp);

    fd_decode_window_2q(__funnelshift_r(u0, u1, 20u), q01, q23);
    dp = __dp4a((int) q01, x_lo.z, dp);
    dp = __dp4a((int) q23, x_lo.w, dp);

    fd_decode_window_2q(__funnelshift_r(u1, u2, 8u), q01, q23);
    dp = __dp4a((int) q01, x_hi.x, dp);
    dp = __dp4a((int) q23, x_hi.y, dp);

    fd_decode_window_2q(__funnelshift_r(u1, u2, 28u), q01, q23);
    dp = __dp4a((int) q01, x_hi.z, dp);
    dp = __dp4a((int) q23, x_hi.w, dp);

    return dp;
}

template <int SPAN, int WARPS>
struct FdStepper {
    static constexpr int SC_N       = chunks_per_span<SPAN>();
    static constexpr int BLK_B      = span_bytes<SPAN>();
    static constexpr int64_t STEP_B = (int64_t) (WARPS / SC_N) * BLK_B;

    const uint8_t * blk_ptr;
    const uint8_t * pay_ptr;

    __device__ __forceinline__ void init(const uint8_t * slab_base, int ch_start) {
        const int sp_i = ch_start / SC_N;
        const int sub0 = ch_start % SC_N;
        blk_ptr = slab_base + (int64_t) sp_i * BLK_B;
        pay_ptr = blk_ptr + SC_BYTES + sub0 * CH_BYTES;
    }

    __device__ __forceinline__ const half * sc_ptr() const {
        return reinterpret_cast<const half *>(blk_ptr);
    }

    __device__ __forceinline__ void advance() {
        blk_ptr += STEP_B;
        pay_ptr += STEP_B;
    }
};

#endif // __CUDA_ARCH__ >= 800

// Balanced-wave Stream-K dense N=1 kernel (4 warps/CTA, 8 CTAs/SM = 32 warps/SM, 5120 B SMEM).
// Overlapped cp.async.ca double-buffering (wait<1>()) eliminates both DRAM stalls and SM tail waves.
template <int SPAN>
__global__ void __launch_bounds__(128, 8)
k_aif25_fast_dense_t1(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y,
        int M, int K, int n_ctas) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4;
    constexpr int SC_N  = chunks_per_span<SPAN>();
    constexpr int BLK_B = span_bytes<SPAN>();
    static_assert(WARPS % SC_N == 0, "WARPS must be a multiple of SC_N");

    const int nch   = K >> 7;
    const int ng    = M >> 4;
    const int nsp   = nch / SC_N;
    const int total = ng * nsp;
    const int64_t slab_stride = (int64_t) nsp * BLK_B;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 5,120 B
        float    red[WARPS][16][4];     // 1,024 B
    } smem;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]));
    const bool is_lane8   = (lane < 8);
    const float bias_t    = (t == 0) ? NEG_BIAS : 0.0f;

    const int cta_id        = (int) blockIdx.x;
    const int base_q        = total / n_ctas;
    const int rem_q         = total % n_ctas;
    const int sp_global_beg = cta_id * base_q + min(cta_id, rem_q);
    const int sp_global_end = sp_global_beg + base_q + (cta_id < rem_q ? 1 : 0);

    int cur = sp_global_beg;
    while (cur < sp_global_end) {
        const int slab     = cur / nsp;
        const int sp0      = cur - slab * nsp;
        const int slab_end = min(sp_global_end, (slab + 1) * nsp);
        const int sp1      = slab_end - slab * nsp;
        const int ch0      = sp0 * SC_N;
        const int ch1      = sp1 * SC_N;
        const int cnt      = ch1 - ch0;

        const int my_ch0 = ch0 + warp;
        const int nmy    = (cnt > warp) ? ((cnt - warp + WARPS - 1) / WARPS) : 0;

        const uint8_t * slab_base = W_slab + (int64_t) slab * slab_stride;
        FdStepper<SPAN, WARPS> st_cp, st_sc;
        st_cp.init(slab_base, my_ch0);
        st_sc.init(slab_base, my_ch0);

        const int8_t * xq_cur  = X_q8 + (int64_t) my_ch0 * 128 + t * 32;
        const float2 * xds_cur = X_ds + my_ch0;

        if (nmy > 0) {
            const uint8_t * pp = st_cp.pay_ptr;
            fd_cp_async_ca16(sm_cp0, pp + lane * 16);
            if (is_lane8) fd_cp_async_ca16(sm_cp1, pp + 512 + lane * 16);
            fd_cp_async_commit();
            st_cp.advance();
        }

        float acc0 = 0.0f, acc1 = 0.0f;
        auto step = [&](int slot, bool issue_next) {
            const uint32_t off = (uint32_t) slot * SB;
            const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

            const int4   x_lo = __ldg(reinterpret_cast<const int4 *>(xq_cur +  0));
            const int4   x_hi = __ldg(reinterpret_cast<const int4 *>(xq_cur + 16));
            const float2 ds   = __ldg(xds_cur);
            const half * sp   = st_sc.sc_ptr();
            const float  wsc0 = __half2float(__ldg(&sp[g]));
            const float  wsc1 = __half2float(__ldg(&sp[g + 8]));

            if (issue_next) {
                fd_warpsync(); // every lane has read the slot that is filled now
                const uint8_t * pp = st_cp.pay_ptr;
                fd_cp_async_ca16(sm_cp0 + nxt, pp + lane * 16);
                if (is_lane8) fd_cp_async_ca16(sm_cp1 + nxt, pp + 512 + lane * 16);
                fd_cp_async_commit();
                st_cp.advance();
                fd_cp_async_wait<1>();
            } else {
                fd_cp_async_wait<0>();
            }
            fd_warpsync();

            xq_cur  += (int64_t) WARPS * 128;
            xds_cur += WARPS;
            st_sc.advance();

            const int dp0 = fd_eval_row_dp4a(
                fd_lds_u32(sm_wa + off), fd_lds_u32(sm_wa + off + 4u),
                fd_lds_u32(sm_wa + off + 8u), fd_lds_u32(sm_wd + off), sh0, x_lo, x_hi);
            const int dp1 = fd_eval_row_dp4a(
                fd_lds_u32(sm_wa + off + 320u), fd_lds_u32(sm_wa + off + 324u),
                fd_lds_u32(sm_wa + off + 328u), fd_lds_u32(sm_wd + off + 320u), sh0, x_lo, x_hi);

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

        const int mbase = slab * 16;
        if (tid < 16 && (mbase + tid) < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                sum += smem.red[w][tid][0] + smem.red[w][tid][1] + smem.red[w][tid][2] + smem.red[w][tid][3];
            }
            if (sp0 == 0 && sp1 == nsp) {
                Y[mbase + tid] = sum;
            } else {
                atomicAdd(&Y[mbase + tid], sum);
            }
        }
        cur = slab_end;
        if (cur < sp_global_end) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) Y; (void) M; (void) K; (void) n_ctas;
#endif
}

// Balanced-wave Stream-K dense N=2..8 IMMA kernel (4 warps/CTA, 8 CTAs/SM = 32 warps/SM, 5120 B SMEM).
template <int SPAN>
__global__ void __launch_bounds__(128, 8)
k_aif25_fast_dense_t8_imma(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y,
        int M, int K, int N, int n_ctas) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4;
    constexpr int SC_N  = chunks_per_span<SPAN>();
    constexpr int BLK_B = span_bytes<SPAN>();
    static_assert(WARPS % SC_N == 0, "WARPS must be a multiple of SC_N");

    const int nch   = K >> 7;
    const int ng    = M >> 4;
    const int nsp   = nch / SC_N;
    const int total = ng * nsp;
    const int64_t slab_stride = (int64_t) nsp * BLK_B;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 5,120 B
        float    out[WARPS][8][16];     // 2,048 B
    } smem;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]));
    const bool is_lane8   = (lane < 8);
    const bool has_row    = (g < N);
    const bool live_r0    = (t * 2 < N);
    const bool live_r1    = (t * 2 + 1 < N);

    const int cta_id        = (int) blockIdx.x;
    const int base_q        = total / n_ctas;
    const int rem_q         = total % n_ctas;
    const int sp_global_beg = cta_id * base_q + min(cta_id, rem_q);
    const int sp_global_end = sp_global_beg + base_q + (cta_id < rem_q ? 1 : 0);

    int cur = sp_global_beg;
    while (cur < sp_global_end) {
        const int slab     = cur / nsp;
        const int sp0      = cur - slab * nsp;
        const int slab_end = min(sp_global_end, (slab + 1) * nsp);
        const int sp1      = slab_end - slab * nsp;
        const int ch0      = sp0 * SC_N;
        const int ch1      = sp1 * SC_N;
        const int cnt      = ch1 - ch0;

        const int my_ch0 = ch0 + warp;
        const int nmy    = (cnt > warp) ? ((cnt - warp + WARPS - 1) / WARPS) : 0;

        const uint8_t * slab_base = W_slab + (int64_t) slab * slab_stride;
        FdStepper<SPAN, WARPS> st_cp, st_sc;
        st_cp.init(slab_base, my_ch0);
        st_sc.init(slab_base, my_ch0);

        const int8_t * xb_cur   = X_q8 + (int64_t) (has_row ? g : 0) * K + (int64_t) my_ch0 * 128 + t * 32;
        const float2 * xds0_cur = X_ds + (int64_t) (live_r0 ? t * 2 : 0) * nch + my_ch0;
        const float2 * xds1_cur = X_ds + (int64_t) (live_r1 ? t * 2 + 1 : 0) * nch + my_ch0;

        if (nmy > 0) {
            const uint8_t * pp = st_cp.pay_ptr;
            fd_cp_async_ca16(sm_cp0, pp + lane * 16);
            if (is_lane8) fd_cp_async_ca16(sm_cp1, pp + 512 + lane * 16);
            fd_cp_async_commit();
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

            if (issue_next) {
                const uint8_t * pp = st_cp.pay_ptr;
                fd_cp_async_ca16(sm_cp0 + nxt, pp + lane * 16);
                if (is_lane8) fd_cp_async_ca16(sm_cp1 + nxt, pp + 512 + lane * 16);
                fd_cp_async_commit();
                st_cp.advance();
                fd_cp_async_wait<1>();
            } else {
                fd_cp_async_wait<0>();
            }
            fd_warpsync();

            xb_cur   += (int64_t) WARPS * 128;
            xds0_cur += WARPS;
            xds1_cur += WARPS;
            st_sc.advance();

            const uint32_t a0 = fd_lds_u32(sm_wa + off),        b0 = fd_lds_u32(sm_wa + off + 4u);
            const uint32_t c0 = fd_lds_u32(sm_wa + off + 8u),   d0 = fd_lds_u32(sm_wd + off);
            const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
            const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
            const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

            const uint32_t a1 = fd_lds_u32(sm_wa + off + 320u), b1 = fd_lds_u32(sm_wa + off + 324u);
            const uint32_t c1 = fd_lds_u32(sm_wa + off + 328u), d1 = fd_lds_u32(sm_wd + off + 320u);
            const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
            const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
            const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

            int c[4] = { 0, 0, 0, 0 };
            uint32_t fa[4];

            fd_decode_window_2q(u0_0, fa[0], fa[2]);
            fd_decode_window_2q(u0_1, fa[1], fa[3]);
            fd_mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

            fd_decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
            fd_decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
            fd_mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

            fd_decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
            fd_decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
            fd_mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

            fd_decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
            fd_decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
            fd_mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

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

        const int mbase = slab * 16;
        if (tid < N * 16) {
            const int n_loc = tid >> 4;
            const int row   = tid & 15;
            if (mbase + row < M) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    sum += smem.out[w][n_loc][row];
                }
                float * yp = &Y[(int64_t) n_loc * M + mbase + row];
                if (sp0 == 0 && sp1 == nsp) {
                    *yp = sum;
                } else {
                    atomicAdd(yp, sum);
                }
            }
        }
        cur = slab_end;
        if (cur < sp_global_end) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) Y; (void) M; (void) K; (void) N; (void) n_ctas;
#endif
}

template <int SPAN>
static bool launch_fast_dense(
        int nsm,
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, int N, cudaStream_t stream) {
    const int nch   = K >> 7;
    const int ng    = M >> 4;
    const int nsp   = nch / chunks_per_span<SPAN>();
    const int total = ng * nsp;
    if (nsm <= 0 || ng <= 0 || nsp <= 0) {
        return false;
    }

    const int n_ctas = nsm * 8; // 8 CTAs/SM * 4 warps = 32 warps/SM (exact 1-wave balance)
    if (total < n_ctas || n_ctas > 65535) {
        return false;
    }
    // With fewer slabs than CTAs a row gets three or more partial sums, added in the order the CTAs finish: the last bits
    // would change from run to run. Two parts give the same sum in either order.
    if (ng < n_ctas) {
        return false;
    }

    // Engage Stream-K when slab count under-fills or unevenly fills SMs (>8% tail waste).
    const int max_per_sm = (ng + nsm - 1) / nsm;
    const bool bad_wave  = ((int64_t) max_per_sm * nsm * 100 > (int64_t) ng * 108);
    if (!bad_wave) {
        return false;
    }

    CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
    if (N == 1) {
        k_aif25_fast_dense_t1<SPAN><<<n_ctas, 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, n_ctas);
    } else {
        k_aif25_fast_dense_t8_imma<SPAN><<<n_ctas, 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, n_ctas);
    }
    return true;
}

} // namespace aif25_fast_dense

bool ggml_cuda_aif25_fast_dense_try(
        ggml_backend_cuda_context & ctx,
        int span,
        const uint8_t * W,
        const int8_t  * X_q8,
        const float2  * X_ds,
        float         * Y,
        int M, int K, int N,
        cudaStream_t stream) {
    if (!aif25_fast_dense_enabled()) {
        return false;
    }
    if (N < 1 || N > 8 || (span != 128 && span != 256)) {
        return false;
    }
    if (M <= 0 || (M & 15) != 0 || K < span || (K % span) != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    if (span == 256) {
        return aif25_fast_dense::launch_fast_dense<256>(nsm, W, X_q8, X_ds, Y, M, K, N, stream);
    }
    return aif25_fast_dense::launch_fast_dense<128>(nsm, W, X_q8, X_ds, Y, M, K, N, stream);
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
