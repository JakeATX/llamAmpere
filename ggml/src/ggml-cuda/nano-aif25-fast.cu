#include "nano-aif25-fast.cuh"
#include "ampere-opt.cuh"
#include "common.cuh"
#include "ggml-aif25v3.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static bool nano_aif25_is_legacy() {
    const char * d = std::getenv("LLAMA_DEFAULTS");
    return d != nullptr && std::strcmp(d, "legacy") == 0;
}

static bool nano_aif25_env_on(const char * name, bool def) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::atoi(v) != 0;
}

static bool nano_aif25_w8_enabled() {
    static const bool on = !nano_aif25_is_legacy() && nano_aif25_env_on("GGML_CUDA_NANO_AIF25_W8", false);
    return on;
}

static bool nano_aif25_up_preq_enabled() {
    static const bool on = !nano_aif25_is_legacy() && nano_aif25_env_on("GGML_CUDA_NANO_AIF25_UP_PREQ", true);
    return on;
}

static std::atomic<uint64_t> g_naif_down_runs{0};
static std::atomic<uint64_t> g_naif_up_runs{0};
static std::atomic<bool>     g_naif_atexit_reg{false};

static void nano_aif25_print_stats() {
    const uint64_t dn = g_naif_down_runs.load(std::memory_order_relaxed);
    const uint64_t up = g_naif_up_runs.load(std::memory_order_relaxed);
    if (dn > 0 || up > 0) {
        std::fprintf(stderr, "[NANO-AIF25-FAST] STATS down_w8=%llu up_preq=%llu\n",
                (unsigned long long) dn, (unsigned long long) up);
    }
}

static void nano_aif25_reg_atexit() {
    if (!g_naif_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(nano_aif25_print_stats);
    }
}

} // namespace

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_nano_aif25_down_try(
        ggml_backend_cuda_context &, const ggml_tensor *,
        const int8_t *, const float2 *, const ggml_tensor *, ggml_tensor *,
        int, int, int, int, int, int) {
    return false;
}

bool ggml_cuda_nano_aif25_up_preq_try(
        ggml_backend_cuda_context &, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

#else // NVIDIA CUDA

namespace naif25 {

static constexpr int      MAX_ROUTES  = 128;

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static constexpr uint32_t AIF_MUL     = 0x87D8D12Du;
static constexpr float    NEG_BIAS    = -22.5f;
static constexpr int      CH_BYTES    = 640;
static constexpr int      SC_BYTES    = 32;
static constexpr int      SPAN256_B   = SC_BYTES + 2 * CH_BYTES; // 1312 B

static __device__ __forceinline__ uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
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

static __device__ __forceinline__ void cp_async_ca16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

template <bool EF>
static __device__ __forceinline__ void cp_chunk640(
        uint32_t sm_cp0, uint32_t sm_cp1, const uint8_t * pp, int lane, bool is_lane8,
        uint64_t l2_pol, bool ef256) {
    if constexpr (EF) {
        if (ef256) {
            amp_cp_async_cg16_ef256_u32(sm_cp0, pp + lane * 16, l2_pol);
        } else {
            amp_cp_async_cg16_ef_u32(sm_cp0, pp + lane * 16, l2_pol);
        }
        if (is_lane8) {
            amp_cp_async_cg16_ef_u32(sm_cp1, pp + 512 + lane * 16, l2_pol);
        }
    } else {
        (void) l2_pol;
        (void) ef256;
        cp_async_ca16(sm_cp0, pp + lane * 16);
        if (is_lane8) {
            cp_async_ca16(sm_cp1, pp + 512 + lane * 16);
        }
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

static __device__ __forceinline__ uint32_t decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * AIF_MUL;
    const uint32_t p1 = s1 * AIF_MUL;
    const uint32_t X  = prmt_u32(p0, p1, 0x6723u);
    const uint32_t B1 = prmt_u32(p0, p1, 0x5511u);
    const uint32_t g0 = B1 & 0x000F000Fu;
    const uint32_t g  = lop3_or_and(g0, B1 >> 4, 0x0F000F00u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    return f0 + f1 + g;
}

static __device__ __forceinline__ void decode_window_2q(uint32_t f, uint32_t & q01, uint32_t & q23) {
    q01 = decode_quad_ih3( f        & 0xFFFFu, (f >>  5) & 0xFFFFu);
    q23 = decode_quad_ih3((f >> 10) & 0xFFFFu, (f >> 15) & 0xFFFFu);
}

static __device__ __forceinline__ int8_t quant_i8_clamp(float x) {
    int q = __float2int_rn(x);
    q = max(-127, min(127, q));
    return (int8_t) q;
}

static __device__ __forceinline__ int32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (int32_t) (
        ((uint32_t) (uint8_t) a) |
        ((uint32_t) (uint8_t) b << 8) |
        ((uint32_t) (uint8_t) c << 16) |
        ((uint32_t) (uint8_t) d << 24));
}

static __device__ __forceinline__ void warp_fwht256(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i]     = a + b;
        v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0;
        v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1;
        v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i]     = a + b;
        v[i + 4] = a - b;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = other + (hi ? -v[i] : v[i]);
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// KERNEL 1: 8-Warp AIF25_V3 SPAN=256 Routed-Expert Down-Proj (T = 1..8, K % 1024 == 0, routes <= 64)
// =================================================================================================
template <bool EF>
__global__ void __launch_bounds__(256, 4)
k_nano_aif25_down_w8(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        const char    * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t expert_stride_bytes, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1, int64_t y_nb2,
        bool ef256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 8;
    const int mbase    = (int) blockIdx.x * 16;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (mbase >= M || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool ids_contig   = (ids_nb0 == (int64_t) sizeof(int32_t)) &&
                              (ids_nb1 == (int64_t) n_ids * (int64_t) sizeof(int32_t));
    const int32_t * ids_i32 = reinterpret_cast<const int32_t *>(ids);

    auto read_exp = [&](int route_idx) -> int32_t {
        if (ids_contig) {
            return __ldg(&ids_i32[route_idx]);
        }
        const int ss = route_idx % n_ids;
        const int tt = route_idx / n_ids;
        return *reinterpret_cast<const int32_t *>(ids + (int64_t) ss * ids_nb0 + (int64_t) tt * ids_nb1);
    };

    const int32_t exp = read_exp(r0);
    if (exp < 0 || exp >= n_exp) {
        if (tid < 16 && (mbase + tid) < M) {
            const int s0 = r0 % n_ids;
            const int t0 = r0 / n_ids;
            Y[(int64_t) s0 * y_nb1 + (int64_t) t0 * y_nb2 + mbase + tid] = 0.0f;
        }
        return;
    }

    // Fast ballot leader check: exit immediately if an earlier route selected this exact expert
    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(j) == exp);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 10,240 B
        float    out[WARPS][8][16];     //  4,096 B
    } smem;
    __shared__ int32_t s_act[MAX_ROUTES];
    __shared__ int64_t s_y[MAX_ROUTES];
    __shared__ int32_t s_cnt;

    if (warp == 0) {
        int acc_m = 0;
        for (int scan_base = r0; scan_base < n_routes; scan_base += 32) {
            const int j = scan_base + lane;
            const bool hit = (j < n_routes) && (read_exp(j) == exp);
            const uint32_t mask = __ballot_sync(0xffffffffu, hit);
            if (hit) {
                const int pos = acc_m + __popc(mask & ((1u << lane) - 1u));
                const int ss  = j % n_ids;
                const int tt  = j / n_ids;
                s_act[pos] = tt * ne11 + (ss % ne11);
                s_y[pos]   = (int64_t) ss * y_nb1 + (int64_t) tt * y_nb2;
            }
            acc_m += __popc(mask);
        }
        if (lane == 0) {
            s_cnt = acc_m;
        }
    }
    __syncthreads();

    const int nch = K >> 7;        // e.g. 32 for K=4096
    const int nmy = nch >> 3;      // exact: K % 1024 == 0 -> nch % 8 == 0 (4 for K=4096)
    const int64_t slab_stride = (int64_t) (nch >> 1) * SPAN256_B;
    const uint8_t * my_slab   = W_slab + (int64_t) exp * expert_stride_bytes + (int64_t) blockIdx.x * slab_stride;

    const int g = lane >> 2;
    const int t = lane & 3;
    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);
    const bool is_lane8   = (lane < 8);

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]));

    // Constant-stride span stepper: WARPS=8, SC_N=2 -> advance = +4 spans = +5248 B
    const int sp0  = warp >> 1;
    const int sub0 = warp & 1;
    constexpr int64_t STEP_B = (int64_t) 4 * SPAN256_B;

    const uint64_t l2_pol = EF ? amp_l2_policy_evict_first() : 0ull;
    const int total_m     = s_cnt;

    for (int done = 0; done < total_m; done += 8) {
        const int cnt = min(8, total_m - done);

        const uint8_t * blk_cp = my_slab + (int64_t) sp0 * SPAN256_B;
        const uint8_t * pay_cp = blk_cp + SC_BYTES + sub0 * CH_BYTES;
        const uint8_t * blk_sc = blk_cp;

        const bool has_row   = (g < cnt);
        const bool live_r0   = (t * 2 < cnt);
        const bool live_r1   = (t * 2 + 1 < cnt);
        const int32_t act_b  = has_row ? s_act[done + g] : 0;
        const int32_t act_c0 = live_r0 ? s_act[done + t * 2] : 0;
        const int32_t act_c1 = live_r1 ? s_act[done + t * 2 + 1] : 0;

        const int8_t * xb_cur   = X_q8 + (int64_t) act_b * K + (int64_t) warp * 128 + t * 32;
        const float2 * xds0_cur = X_ds + (int64_t) act_c0 * nch + warp;
        const float2 * xds1_cur = X_ds + (int64_t) act_c1 * nch + warp;

        if (nmy > 0) {
            cp_chunk640<EF>(sm_cp0, sm_cp1, pay_cp, lane, is_lane8, l2_pol, ef256);
            cp_async_commit();
            pay_cp += STEP_B;
        }

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        auto step = [&](int slot, bool issue_next) {
            const uint32_t off = (uint32_t) slot * SB;
            const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

            const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur +  0)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + 16)) : make_uint4(0u, 0u, 0u, 0u);
            const float2 ds0   = live_r0 ? __ldg(xds0_cur) : make_float2(0.0f, 0.0f);
            const float2 ds1   = live_r1 ? __ldg(xds1_cur) : make_float2(0.0f, 0.0f);
            const half * sp    = reinterpret_cast<const half *>(blk_sc);
            const float  wsc0  = __half2float(__ldg(&sp[g]));
            const float  wsc1  = __half2float(__ldg(&sp[g + 8]));

            cp_async_wait<0>();
            warpsync_all();

            if (issue_next) {
                cp_chunk640<EF>(sm_cp0 + nxt, sm_cp1 + nxt, pay_cp, lane, is_lane8, l2_pol, ef256);
                cp_async_commit();
                pay_cp += STEP_B;
            }

            xb_cur   += (int64_t) WARPS * 128;
            xds0_cur += WARPS;
            xds1_cur += WARPS;
            blk_sc   += STEP_B;

            const uint32_t a0 = lds_u32(sm_wa + off), b0 = lds_u32(sm_wa + off + 4u);
            const uint32_t c0 = lds_u32(sm_wa + off + 8u), d0 = lds_u32(sm_wd + off);
            const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
            const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
            const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

            const uint32_t a1 = lds_u32(sm_wa + off + 320u), b1 = lds_u32(sm_wa + off + 324u);
            const uint32_t c1 = lds_u32(sm_wa + off + 328u), d1 = lds_u32(sm_wd + off + 320u);
            const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
            const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
            const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

            // Bounded range: 128 * 45 * 127 = 731,520 << 2^22 -> bit-exact IEEE-754 float-bias I2F.
            int c[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };
            uint32_t fa[4];

            decode_window_2q(u0_0, fa[0], fa[2]);
            decode_window_2q(u0_1, fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

            decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
            decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

            decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
            decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

            decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
            decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

            acc[0] += wsc0 * __fmaf_rn(ds0.y, NEG_BIAS, __fsub_rn(__int_as_float(c[0]), 12582912.0f) * ds0.x);
            acc[1] += wsc0 * __fmaf_rn(ds1.y, NEG_BIAS, __fsub_rn(__int_as_float(c[1]), 12582912.0f) * ds1.x);
            acc[2] += wsc1 * __fmaf_rn(ds0.y, NEG_BIAS, __fsub_rn(__int_as_float(c[2]), 12582912.0f) * ds0.x);
            acc[3] += wsc1 * __fmaf_rn(ds1.y, NEG_BIAS, __fsub_rn(__int_as_float(c[3]), 12582912.0f) * ds1.x);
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

        const int total_out = cnt * 16;
        if (tid < total_out) {
            const int n_loc = tid >> 4;
            const int row   = tid & 15;
            if (mbase + row < M) {
                float s0 = smem.out[0][n_loc][row] + smem.out[1][n_loc][row];
                float s1 = smem.out[2][n_loc][row] + smem.out[3][n_loc][row];
                float s2 = smem.out[4][n_loc][row] + smem.out[5][n_loc][row];
                float s3 = smem.out[6][n_loc][row] + smem.out[7][n_loc][row];
                Y[s_y[done + n_loc] + mbase + row] = (s0 + s1) + (s2 + s3);
            }
        }
        if (done + 8 < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) ids; (void) Y;
    (void) M; (void) K; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) expert_stride_bytes; (void) ids_nb0; (void) ids_nb1; (void) y_nb1; (void) y_nb2; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 2A: Pre-Quantize T*ne11 Rows of K=768 (3 x 256-spans) Once per Layer (bit-exact WHT256+Q8_1)
// =================================================================================================
__global__ void __launch_bounds__(96, 8)
k_nano_aif25_preq_768(
        const float * __restrict__ X,
        int8_t      * __restrict__ X_q8,
        float2      * __restrict__ X_ds,
        int ne11,
        int64_t x_s1,
        int64_t x_s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int row  = (int) blockIdx.x; // 0 .. ne11*n_tok - 1
    const int warp = threadIdx.x >> 5; // 0, 1, 2 (span index)
    const int lane = threadIdx.x & 31;

    const int i_tok = row / ne11;
    const int i_sl  = row - i_tok * ne11;
    const float * xp = X + (int64_t) i_sl * x_s1 + (int64_t) i_tok * x_s2 + (int64_t) warp * 256;
    const bool aligned16 = ((((uintptr_t) xp) & 15u) == 0u);

    const uint32_t sw = c_sign_bits[lane >> 2] >> ((lane & 3) * 8);
    const float4 f4a = aligned16
        ? __ldg(reinterpret_cast<const float4 *>(xp + 8 * lane + 0))
        : make_float4(__ldg(xp + 8 * lane + 0), __ldg(xp + 8 * lane + 1),
                      __ldg(xp + 8 * lane + 2), __ldg(xp + 8 * lane + 3));
    const float4 f4b = aligned16
        ? __ldg(reinterpret_cast<const float4 *>(xp + 8 * lane + 4))
        : make_float4(__ldg(xp + 8 * lane + 4), __ldg(xp + 8 * lane + 5),
                      __ldg(xp + 8 * lane + 6), __ldg(xp + 8 * lane + 7));
    float v[8];
    v[0] = (sw &   1u) ? -f4a.x : f4a.x;
    v[1] = (sw &   2u) ? -f4a.y : f4a.y;
    v[2] = (sw &   4u) ? -f4a.z : f4a.z;
    v[3] = (sw &   8u) ? -f4a.w : f4a.w;
    v[4] = (sw &  16u) ? -f4b.x : f4b.x;
    v[5] = (sw &  32u) ? -f4b.y : f4b.y;
    v[6] = (sw &  64u) ? -f4b.z : f4b.z;
    v[7] = (sw & 128u) ? -f4b.w : f4b.w;

    warp_fwht256(v, lane);
    constexpr float norm = 0.0625f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= norm;
    }

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    }
    const float dx = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t q[8];
    int32_t sum_q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = quant_i8_clamp(v[i] * id);
        sum_q += (int32_t) q[i];
    }

    const int ch = lane >> 4;
    const int kh = (lane & 15) >> 1;
    const int t0 = (lane & 1) << 1;
    int32_t * dst_ch = reinterpret_cast<int32_t *>(X_q8 + (int64_t) row * 768 + (int64_t) warp * 256 + ch * 128);
    dst_ch[(t0 << 3) | kh]       = pack4_i8(q[0], q[1], q[2], q[3]);
    dst_ch[((t0 | 1) << 3) | kh] = pack4_i8(q[4], q[5], q[6], q[7]);

#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o, 16);
    }
    if (lane == 0) {
        X_ds[(int64_t) row * 6 + warp * 2 + 0] = make_float2(dx, (float) sum_q * dx);
    } else if (lane == 16) {
        X_ds[(int64_t) row * 6 + warp * 2 + 1] = make_float2(dx, (float) sum_q * dx);
    }
#else
    (void) X; (void) X_q8; (void) X_ds; (void) ne11; (void) x_s1; (void) x_s2;
#endif
}

// =================================================================================================
// KERNEL 2B: Pre-Quantized 6-Warp AIF25_V3 SPAN=256 Up-Proj (K=768, SLABS=2, 0 inline WHTs, 0-ULP!)
// =================================================================================================
template <bool EF>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(192, 6)
#else
__global__ void __launch_bounds__(192, 4)
#endif
k_nano_aif25_up_preq_tn(
        const uint8_t * __restrict__ W_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t y_s1, int64_t y_s2, int ids_stride,
        bool ef256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS   = 6;
    constexpr int SLABS   = 2;
    constexpr int N_SPANS = 3;

    const int ng       = M >> 4;
    const int slab0    = (int) blockIdx.x * SLABS;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (slab0 >= ng || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int slabs_eff   = min(SLABS, ng - slab0);
    const bool ids_contig = (ids_stride == n_ids);

    auto read_exp = [&](int route_idx) -> int32_t {
        if (ids_contig) {
            return __ldg(&ids[route_idx]);
        }
        const int ss = route_idx % n_ids;
        const int tt = route_idx / n_ids;
        return __ldg(&ids[tt * ids_stride + ss]);
    };

    const int32_t eid = read_exp(r0);
    if (eid < 0 || eid >= n_exp) {
        const int s0 = r0 % n_ids;
        const int t0 = r0 / n_ids;
        float * y_dst = Y + (int64_t) s0 * y_s1 + (int64_t) t0 * y_s2 + (int64_t) slab0 * 16;
        if (tid < slabs_eff * 16) {
            y_dst[tid] = 0.0f;
        }
        return;
    }

    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(j) == eid);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 7,680 B
        struct {
            float out[WARPS][2][8][16]; // 6,144 B
            float wsc[N_SPANS][2][16];  //   384 B (total 6,528 B < 7,680 B!)
        } r;
    } u;
    __shared__ int32_t s_act[MAX_ROUTES];
    __shared__ int64_t s_yoff[MAX_ROUTES];
    __shared__ int32_t s_total_m;

    if (warp == 0) {
        int acc_m = 0;
        for (int scan_base = r0; scan_base < n_routes; scan_base += 32) {
            const int j = scan_base + lane;
            const bool hit = (j < n_routes) && (read_exp(j) == eid);
            const uint32_t mask = __ballot_sync(0xffffffffu, hit);
            if (hit) {
                const int pos = acc_m + __popc(mask & ((1u << lane) - 1u));
                const int ss  = j % n_ids;
                const int tt  = j / n_ids;
                s_act[pos]  = tt * ne11 + (ss % ne11);
                s_yoff[pos] = (int64_t) ss * y_s1 + (int64_t) tt * y_s2;
            }
            acc_m += __popc(mask);
        }
        if (lane == 0) {
            s_total_m = acc_m;
        }
    }
    __syncthreads();

    const int total_m     = s_total_m;
    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);
    const bool is_lane8   = (lane < 8);
    const uint64_t l2_pol = EF ? amp_l2_policy_evict_first() : 0ull;

    const uint32_t sm_cp0 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + lane * 16u;
    const uint32_t sm_cp1 = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][0][0])) + 512u + lane * 16u;
    const uint32_t sm_wa  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w_base]));
    const uint32_t sm_wd  = static_cast<uint32_t>(__cvta_generic_to_shared(&u.pay[warp][0][g][w3_idx]));

    const int sp_idx          = warp >> 1;
    const int sub_idx         = warp & 1;
    const int64_t slab_stride = (int64_t) N_SPANS * SPAN256_B;
    const uint8_t * slab_base = W_slab + (int64_t) eid * w_nb2 + (int64_t) slab0 * slab_stride;
    const int64_t pay_off     = (int64_t) sp_idx * SPAN256_B + SC_BYTES + (int64_t) sub_idx * CH_BYTES;

    for (int done = 0; done < total_m; done += 8) {
        const int cnt = min(8, total_m - done);

        // Issue slab 0 weight payload IMMEDIATELY (overlaps with L2 X_q8 loads — 0 WHT barriers!)
        cp_chunk640<EF>(sm_cp0, sm_cp1, slab_base + pay_off, lane, is_lane8, l2_pol, ef256);
        cp_async_commit();

        const bool has_row   = (g < cnt);
        const bool live_r0   = (t * 2 < cnt);
        const bool live_r1   = (t * 2 + 1 < cnt);
        const int32_t act_b  = has_row ? s_act[done + g] : 0;
        const int32_t act_c0 = live_r0 ? s_act[done + t * 2] : 0;
        const int32_t act_c1 = live_r1 ? s_act[done + t * 2 + 1] : 0;

        const int8_t * xp_b = X_q8 + (int64_t) act_b * 768 + (int64_t) warp * 128 + t * 32;
        const uint4  xb_lo  = has_row ? __ldg(reinterpret_cast<const uint4 *>(xp_b +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi  = has_row ? __ldg(reinterpret_cast<const uint4 *>(xp_b + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0    = live_r0 ? __ldg(&X_ds[(int64_t) act_c0 * 6 + warp]) : make_float2(0.0f, 0.0f);
        const float2 ds1    = live_r1 ? __ldg(&X_ds[(int64_t) act_c1 * 6 + warp]) : make_float2(0.0f, 0.0f);

        float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        auto eval_slab = [&](int loc, float (&acc)[4]) {
            const uint32_t off = (uint32_t) (loc & 1) * SB;
            const uint32_t nxt = (uint32_t) ((loc ^ 1) & 1) * SB;

            cp_async_wait<0>();
            warpsync_all();

            if (loc + 1 < slabs_eff) {
                cp_chunk640<EF>(sm_cp0 + nxt, sm_cp1 + nxt,
                        slab_base + (int64_t) (loc + 1) * slab_stride + pay_off, lane, is_lane8, l2_pol, ef256);
                cp_async_commit();
            }

            const uint32_t a0 = lds_u32(sm_wa + off),        b0 = lds_u32(sm_wa + off + 4u);
            const uint32_t c0 = lds_u32(sm_wa + off + 8u),   d0 = lds_u32(sm_wd + off);
            const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
            const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
            const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

            const uint32_t a1 = lds_u32(sm_wa + off + 320u), b1 = lds_u32(sm_wa + off + 324u);
            const uint32_t c1 = lds_u32(sm_wa + off + 328u), d1 = lds_u32(sm_wd + off + 320u);
            const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
            const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
            const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

            // Bounded range: 128 * 45 * 127 = 731,520 << 2^22 -> bit-exact IEEE-754 float-bias I2F.
            int c[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };
            uint32_t fa[4];

            decode_window_2q(u0_0, fa[0], fa[2]);
            decode_window_2q(u0_1, fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

            decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
            decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

            decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
            decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

            decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
            decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
            mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

            acc[0] = __fmaf_rn(ds0.y, NEG_BIAS, __fsub_rn(__int_as_float(c[0]), 12582912.0f) * ds0.x);
            acc[1] = __fmaf_rn(ds1.y, NEG_BIAS, __fsub_rn(__int_as_float(c[1]), 12582912.0f) * ds1.x);
            acc[2] = __fmaf_rn(ds0.y, NEG_BIAS, __fsub_rn(__int_as_float(c[2]), 12582912.0f) * ds0.x);
            acc[3] = __fmaf_rn(ds1.y, NEG_BIAS, __fsub_rn(__int_as_float(c[3]), 12582912.0f) * ds1.x);
        };

        eval_slab(0, acc0);
        if (slabs_eff > 1) {
            eval_slab(1, acc1);
        }

        __syncthreads();
        u.r.out[warp][0][t * 2 + 0][g]     = acc0[0];
        u.r.out[warp][0][t * 2 + 1][g]     = acc0[1];
        u.r.out[warp][0][t * 2 + 0][g + 8] = acc0[2];
        u.r.out[warp][0][t * 2 + 1][g + 8] = acc0[3];
        if (slabs_eff > 1) {
            u.r.out[warp][1][t * 2 + 0][g]     = acc1[0];
            u.r.out[warp][1][t * 2 + 1][g]     = acc1[1];
            u.r.out[warp][1][t * 2 + 0][g + 8] = acc1[2];
            u.r.out[warp][1][t * 2 + 1][g + 8] = acc1[3];
        }
        for (int wi = tid; wi < N_SPANS * slabs_eff * 16; wi += WARPS * 32) {
            const int row  = wi & 15;
            const int tmpi = wi >> 4;
            const int loc  = tmpi % slabs_eff;
            const int sp_i = tmpi / slabs_eff;
            const half * sp = reinterpret_cast<const half *>(slab_base + (int64_t) loc * slab_stride + (int64_t) sp_i * SPAN256_B);
            u.r.wsc[sp_i][loc][row] = __half2float(__ldg(&sp[row]));
        }
        __syncthreads();

        // Exact FFMA 3-chain reduction matching k_nano_aif25_small_tn (0-ULP bit-exact!)
        const int total_out = slabs_eff * cnt * 16;
        for (int idx = tid; idx < total_out; idx += WARPS * 32) {
            const int row   = idx & 15;
            const int tmp_i = idx >> 4;
            const int n_loc = tmp_i % cnt;
            const int loc   = tmp_i / cnt;
            float tot = 0.0f;
#pragma unroll
            for (int vw = 0; vw < 3; ++vw) {
                float chain = 0.0f;
#pragma unroll
                for (int ch = vw; ch < WARPS; ch += 3) {
                    chain = __fmaf_rn(u.r.wsc[ch >> 1][loc][row], u.r.out[ch][loc][n_loc][row], chain);
                }
                tot += chain;
            }
            Y[s_yoff[done + n_loc] + (int64_t) (slab0 + loc) * 16 + row] = tot;
        }

        if (done + 8 < total_m) {
            __syncthreads();
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) ids; (void) Y;
    (void) M; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) y_s1; (void) y_s2; (void) ids_stride; (void) ef256;
#endif
}

static bool sm80_ok(const ggml_backend_cuda_context & ctx) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return cc >= GGML_CUDA_CC_AMPERE && ampere_mma_available(cc);
}

} // namespace naif25

bool ggml_cuda_nano_aif25_down_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const int8_t              * x_q8,
        const float2              * x_ds,
        const ggml_tensor         * ids,
        ggml_tensor               * dst,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11) {
    if (!nano_aif25_w8_enabled() || !naif25::sm80_ok(ctx)) {
        return false;
    }
    if (src0->type != GGML_TYPE_AIF25_V3) {
        return false;
    }
    const int64_t routes64 = (int64_t) n_ids * (int64_t) n_tok;
    if (M <= 0 || (M % 16) != 0 || K < 2048 || (K % 1024) != 0 || n_exp <= 0 ||
            n_tok < 1 || n_tok > 8 || n_ids <= 0 || routes64 <= 0 || routes64 > naif25::MAX_ROUTES ||
            (ne11 != n_ids && ne11 != 1)) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->type != GGML_TYPE_F32 ||
            dst->ne[0] != M || dst->ne[1] != n_ids || dst->ne[2] != n_tok || dst->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            (((uintptr_t) src0->data | (uintptr_t) src0->nb[2]) & 15u) != 0u) {
        return false;
    }

    const int ng       = M >> 4;
    const int n_routes = (int) routes64;
    const int64_t exp_stride = (int64_t) src0->nb[2];
    const int64_t y_nb1      = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_nb2      = (int64_t) (dst->nb[2] / sizeof(float));
    const int amp_ef_mode    = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef        = (amp_ef_mode != 0);
    const bool amp_ef256     = (amp_ef_mode == 1);
    cudaStream_t stream      = ctx.stream();

    if (amp_ef) {
        naif25::k_nano_aif25_down_w8<true><<<dim3(ng, n_routes), 256, 0, stream>>>(
            (const uint8_t *) src0->data, x_q8, x_ds, (const char *) ids->data, (float *) dst->data,
            M, K, n_exp, n_ids, n_tok, ne11, exp_stride, ids->nb[0], ids->nb[1], y_nb1, y_nb2, amp_ef256);
    } else {
        naif25::k_nano_aif25_down_w8<false><<<dim3(ng, n_routes), 256, 0, stream>>>(
            (const uint8_t *) src0->data, x_q8, x_ds, (const char *) ids->data, (float *) dst->data,
            M, K, n_exp, n_ids, n_tok, ne11, exp_stride, ids->nb[0], ids->nb[1], y_nb1, y_nb2, false);
    }
    CUDA_CHECK(cudaGetLastError());

    if (g_naif_down_runs.fetch_add(1, std::memory_order_relaxed) == 0) {
        nano_aif25_reg_atexit();
        GGML_LOG_INFO("[NANO-AIF25-FAST] down_w8 ENGAGED (M=%d K=%d n_ids=%d n_tok=%d ef=%d)\n",
                M, K, n_ids, n_tok, amp_ef_mode);
    }
    return true;
}

bool ggml_cuda_nano_aif25_up_preq_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        const ggml_tensor         * ids,
        ggml_tensor               * dst) {
    if (!nano_aif25_up_preq_enabled() || !naif25::sm80_ok(ctx)) {
        return false;
    }
    if (src0->type != GGML_TYPE_AIF25_V3 || src1->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int64_t routes64 = (int64_t) n_ids * (int64_t) n_tok;

    if (K != 768 || M <= 0 || (M % 32) != 0 || n_exp <= 0 ||
            n_tok < 2 || n_tok > 8 || n_ids <= 0 || routes64 <= 0 || routes64 > naif25::MAX_ROUTES ||
            (ne11 != 1 && ne11 != n_ids) || src1->ne[0] != K || src1->ne[2] != n_tok ||
            ids->nb[0] != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 || (src1->nb[2] % sizeof(float)) != 0 ||
            dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0 || (dst->nb[2] % sizeof(float)) != 0 ||
            (((uintptr_t) src0->data | (uintptr_t) src0->nb[2]) & 15u) != 0u) {
        return false;
    }

    const int act_rows    = ne11 * n_tok;
    const int ng          = M >> 4;
    const int n_routes    = (int) routes64;
    const int64_t w_nb2   = (int64_t) src0->nb[2];
    const int64_t x_s1    = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t x_s2    = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t y_s1    = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_s2    = (int64_t) (dst->nb[2] / sizeof(float));
    const int ids_stride  = (int) (ids->nb[1] / sizeof(int32_t));
    const int amp_ef_mode = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef     = (amp_ef_mode != 0);
    const bool amp_ef256  = (amp_ef_mode == 1);
    cudaStream_t stream   = ctx.stream();

    ggml_cuda_pool_alloc<int8_t> xq_alloc(ctx.pool(), (size_t) act_rows * 768u);
    ggml_cuda_pool_alloc<float2> xds_alloc(ctx.pool(), (size_t) act_rows * 6u);

    naif25::k_nano_aif25_preq_768<<<(unsigned) act_rows, 96, 0, stream>>>(
        (const float *) src1->data, xq_alloc.get(), xds_alloc.get(), ne11, x_s1, x_s2);

    const dim3 grid((unsigned) ((ng + 1) / 2), (unsigned) n_routes);
    if (amp_ef) {
        naif25::k_nano_aif25_up_preq_tn<true><<<grid, 192, 0, stream>>>(
            (const uint8_t *) src0->data, xq_alloc.get(), xds_alloc.get(),
            (const int32_t *) ids->data, (float *) dst->data,
            M, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride, amp_ef256);
    } else {
        naif25::k_nano_aif25_up_preq_tn<false><<<grid, 192, 0, stream>>>(
            (const uint8_t *) src0->data, xq_alloc.get(), xds_alloc.get(),
            (const int32_t *) ids->data, (float *) dst->data,
            M, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride, false);
    }
    CUDA_CHECK(cudaGetLastError());

    if (g_naif_up_runs.fetch_add(1, std::memory_order_relaxed) == 0) {
        nano_aif25_reg_atexit();
        GGML_LOG_INFO("[NANO-AIF25-FAST] up_preq ENGAGED (M=%d K=%d n_ids=%d n_tok=%d act_rows=%d ef=%d)\n",
                M, K, n_ids, n_tok, act_rows, amp_ef_mode);
    }
    return true;
}

#endif // NVIDIA CUDA
