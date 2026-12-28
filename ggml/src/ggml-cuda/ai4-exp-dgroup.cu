// [MOEGROUP] SM 8.0+ (Ampere RTX 3090/Ti) direct-grouped MoE expert kernel for verify widths 2..8
// (n_pairs = n_used * n_tok <= 64). Standalone translation unit for fast incremental builds and SASS audits.
#include "ai4-exp-dgroup.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <cstdlib>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_ai4_exp_dgroup_dispatch(
        ggml_type, int, int, const uint8_t *, const int8_t *, const float *,
        float *, int, int, int, int, const ai4k::idmap &, cudaStream_t) {}

bool ggml_cuda_ai4_exp_dgroup_nosplit_try(
        ggml_type, int, int, const uint8_t *, const int8_t *, const float *,
        float *, int, int, int, int, const ai4k::idmap &, cudaStream_t) {
    return false;
}

#else

namespace ai4_exp_dgroup {

using rq4::cp_async16;
using rq4::cp_async_commit;
using rq4::cp_async_wait;
using rq4::mma_s8;
using rq4::magic_i2f;

enum DirectCfg {
    DCFG_AUTO = 0,
    DCFG_3x2  = 1,
    DCFG_3x3  = 2,
    DCFG_4x2  = 3,
};

template <int LAY>
constexpr __host__ __device__ int dgroup_stage_bytes() {
    // CHB tiles (16-B aligned) + 32 B weight scales (16 fp16) + 32 B act scales (8 fp32)
    return ai4k::ch_bytes<LAY>() + 64;
}

template <int LAY, int WARPS, int STAGES>
constexpr __host__ __device__ int dgroup_smem_bytes() {
    constexpr int ring_b = WARPS * STAGES * dgroup_stage_bytes<LAY>();
    constexpr int red_b  = (WARPS - 1) * 4 * 32 * 4;
    return ring_b > red_b ? ring_b : red_b;
}

// Whole-row 8-weight trellis decoders (half the tile LDS reads vs 4-weight decode, bit-exact int8 levels)
template <uint32_t MULT>
static __device__ __forceinline__ uint32_t lv1_u(const uint32_t s) {
    return ai4k::dp4a_u32(s * MULT, 0x40404040u, 128u - 32768u);
}

static __device__ __forceinline__ uint32_t pack4_b1(
        const uint32_t r0, const uint32_t r1, const uint32_t r2, const uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

// AIT4_U: decode all 8 weights of one tile row from words w = tile[R] and wp = tile[(R + 15) & 15]
template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k4(
        const uint32_t w, const uint32_t wp, uint32_t & lo, uint32_t & hi) {
    const uint32_t f20 = __funnelshift_r(w, wp, 20);
    const uint32_t w4  = w >> 4;
    const uint32_t s0  = __byte_perm(f20, 0u, 0x4421);
    const uint32_t s1  = __byte_perm(w, wp, 0x0043) & 0xFFFFu;
    const uint32_t s2  = f20 & 0xFFFFu;
    const uint32_t s3  = w >> 16;
    const uint32_t s4  = __byte_perm(w4, 0u, 0x4421);
    const uint32_t s5  = __byte_perm(w,  0u, 0x4421);
    const uint32_t s6  = w4 & 0xFFFFu;
    const uint32_t s7  = w  & 0xFFFFu;
    lo = pack4_b1(lv1_u<MULT>(s0), lv1_u<MULT>(s1), lv1_u<MULT>(s2), lv1_u<MULT>(s3));
    hi = pack4_b1(lv1_u<MULT>(s4), lv1_u<MULT>(s5), lv1_u<MULT>(s6), lv1_u<MULT>(s7));
}

// AIT3_U: 8 symbols span 37 bits starting at (24 * R - 13) mod 384 (sh in {3, 11, 19, 27} -> always 2 words)
static __device__ __forceinline__ ai4k::k5win k3_row_win(int R) {
    int s = 24 * R - 13;
    if (s < 0) {
        s += 384;
    }
    ai4k::k5win r;
    r.w0 = s >> 5;
    r.sh = s & 31;
    r.w1 = (r.w0 + 1 == 12) ? 0 : (r.w0 + 1);
    return r;
}

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k3(
        const uint32_t * __restrict__ tile, int w0_idx, int w1_idx, int sh,
        uint32_t & lo, uint32_t & hi) {
    const uint32_t w0    = tile[w0_idx];
    const uint32_t w1    = tile[w1_idx];
    const uint32_t f_top = __funnelshift_l(w1, w0, sh);
    const uint32_t f_bot = (sh == 27) ? w1 : __funnelshift_l(w1, w0, sh + 5);
    lo = ai4k::levels4_kr<3, MULT>(f_top >> 7);
    hi = ai4k::levels4_kr<3, MULT>(f_bot);
}

// AIT2_U: all 8 symbols of row R fit inside the 32-bit window kr_win<2>(R, 1) (2 words, 1 funnelshift)
template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k2(
        const uint32_t * __restrict__ tile, int w0_idx, int w1_idx, int sh,
        uint32_t & lo, uint32_t & hi) {
    const uint32_t w0 = tile[w0_idx];
    const uint32_t w1 = tile[w1_idx];
    const uint32_t f  = __funnelshift_l(w1, w0, sh);
    lo = ai4k::levels4_kr<2, MULT>(f >> 8);
    hi = ai4k::levels4_kr<2, MULT>(f);
}

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k5(
        const uint32_t * __restrict__ tile, int w0_idx, int w1_idx, int w2_idx, int sh0, int sh1,
        uint32_t & lo, uint32_t & hi) {
    const uint32_t u0 = tile[w0_idx];
    const uint32_t u1 = tile[w1_idx];
    const uint32_t u2 = tile[w2_idx];
    const uint32_t f0 = __funnelshift_l(u1, u0, sh0);
    const uint32_t v0 = (sh0 < 12) ? u0 : u1;
    const uint32_t v1 = (sh0 < 12) ? u1 : u2;
    const uint32_t f1 = __funnelshift_l(v1, v0, sh1);
    lo = ai4k::levels4_k5<MULT>(f0);
    hi = ai4k::levels4_k5<MULT>(f1);
}

// Direct-grouped Split-K expert kernel for verify widths 2..8 (n_pairs <= 64).
// Grid = (M / 16 slabs, n_used * n_tok). Block own = blockIdx.y builds a 64-route register ballot;
// only the lowest route of each group of 8 for the same expert executes the K loop (bit-exact to direct_s8).
template <int LAY, int XSH, int WARPS, int STAGES, int MINB, int KT = 0, int MAX_WORDS = 2>
static __global__ void __launch_bounds__(WARPS * 32, MINB) exp_turbo_dgroup_s8(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy, int M, int Kr, const ai4k::idmap idm) {
    static_assert(LAY == ai4k::LAY_AIT4_U || LAY == ai4k::LAY_AIT3_U || LAY == ai4k::LAY_AIT2_U, "unit layout");
    static_assert(!ai4k::lay_v2<LAY>(), "unit layout only");
    static_assert(WARPS == 3 || WARPS == 4, "warps");
    static_assert(STAGES == 2 || STAGES == 3, "stages");

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int slab   = (int) blockIdx.x;
    const int own    = (int) blockIdx.y;
    const int routes = (int) gridDim.y; // n_used * n_tok <= 64
    const int n_used = idm.direct_n_used;

    const bool pow2_used = (n_used & (n_used - 1)) == 0;
    const int  used_sh   = __ffs(n_used) - 1;
    const int  used_mask = n_used - 1;

    const bool contig_ids = (idm.direct_nb0 == (int64_t) sizeof(int32_t)) &&
                            (idm.direct_nb1 == (int64_t) n_used * (int64_t) sizeof(int32_t));
    auto read_id = [&](int r) -> int {
        if (contig_ids) {
            return ((const int32_t *) idm.direct_ids)[r];
        }
        const int tok_r = pow2_used ? (r >> used_sh) : (r / n_used);
        const int u_r   = pow2_used ? (r & used_mask) : (r - tok_r * n_used);
        return *(const int32_t *) (idm.direct_ids + u_r * idm.direct_nb0 + tok_r * idm.direct_nb1);
    };

    const int e = read_id(own);
    if (e < 0 || e >= idm.direct_n_expert) {
        if (idm.direct_zero && threadIdx.x < 16) {
            Y[(int64_t) own * ldy + slab * 16 + threadIdx.x] = 0.0f;
        }
        return;
    }

    // Register-only warp ballot (no SMEM, no __syncthreads); supports up to 32 * MAX_WORDS routes.
    uint32_t m[MAX_WORDS];
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r = w * 32 + lane;
        const int id_w = (r < routes) ? read_id(r) : -1;
        m[w] = __ballot_sync(0xffffffffu, (r < routes) && (id_w == e));
    }

    const int own_w         = own >> 5;
    const uint32_t own_mask = (1u << (own & 31)) - 1u;
    int before = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t prior_w = (w < own_w) ? m[w] : ((w == own_w) ? (m[w] & own_mask) : 0u);
        before += __popc(prior_w);
    }
    // Non-leader blocks exit immediately without touching SMEM or barriers
    if ((before & 7) != 0) {
        return;
    }

    // Warp-private 32-byte scatter of up to 8 owned routes into ring[0..31]
    constexpr int CHB = ai4k::ch_bytes<LAY>();
    constexpr int UB  = ai4k::u_bytes<LAY>();
    constexpr int ST  = dgroup_stage_bytes<LAY>();
    constexpr int CHP = CHB / 16;
    constexpr int TW  = 4 * ai4k::lay_rate<LAY>();
    constexpr uint32_t MULT = ai4k::lay_mul<LAY>();

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * STAGES * ST;
    int * wcols = (int *) ring;
    const uint32_t lower = (1u << lane) - 1u;
    int N = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t fw = (w < own_w) ? 0u : ((w == own_w) ? (m[w] & ~own_mask) : m[w]);
        if (N < 8 && fw != 0u) {
            if (fw & (1u << lane)) {
                const int idx = N + __popc(fw & lower);
                if (idx < 8) {
                    wcols[idx] = w * 32 + lane;
                }
            }
            N += __popc(fw);
        }
    }
    if (N > 8) {
        N = 8;
    }
    __syncwarp();

    const int K    = KT > 0 ? KT : Kr;
    const int nk   = K / 128;
    const int xsn  = K >> (7 + XSH);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int hi_t = t >> 1;
    const int ne11 = idm.direct_ne11;

    auto route_to_xrow = [&](int r) -> int {
        if (ne11 == n_used) {
            return r;
        }
        if (ne11 == 1) {
            return pow2_used ? (r >> used_sh) : (r / n_used);
        }
        const int tok_r = pow2_used ? (r >> used_sh) : (r / n_used);
        const int u_r   = pow2_used ? (r & used_mask) : (r - tok_r * n_used);
        return tok_r * ne11 + (u_r % ne11);
    };

    const bool has_n  = (g < N);
    const int xrow_g  = has_n ? route_to_xrow(wcols[g]) : 0;
    // Load 2x uint4 at permuted lane offset so 4x shfl_xor(2) yields exact whole-row PERM B fragments
    const int tl      = (t & 1) * 2 + hi_t;
    const int8_t * xr_pf = Xq + (int64_t) xrow_g * K + (int64_t) warp * 128 + tl * 32;

    const int sn      = lane - 8;
    const bool s_live = (lane >= 8 && lane < 16 && sn < N);
    const int xrow_s  = s_live ? route_to_xrow(wcols[sn]) : 0;
    const float * xsr = s_live ? (Xs + (int64_t) xrow_s * xsn) : Xs;

    // Pack epilogue metadata (col0, col1, N) into 1 register to keep register pressure <= 64
    const int c_out = 2 * t;
    const int col0_i = (warp == 0 && c_out < N)     ? wcols[c_out]     : 0;
    const int col1_i = (warp == 0 && c_out + 1 < N) ? wcols[c_out + 1] : 0;
    const uint32_t ep = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const uint8_t * ws = W + (int64_t) e * idm.nb02 + (int64_t) slab * ai4k::slab_bytes_l<LAY>(K);
    constexpr bool EXACT_NMY = (KT > 0) && ((KT / 128) % WARPS == 0);
    const int nmy = EXACT_NMY ? (KT / (128 * WARPS)) : ((nk - warp + WARPS - 1) / WARPS);

    // Precompute per-lane row window indices (rows g and g + 8 share shift sh for AIT3_U and AIT2_U)
    const int gp = (g + 15) & 15;
    int w_a0 = 0, w_a1 = 0, w_b0 = 0, w_b1 = 0, w_sh = 0;
    if constexpr (LAY == ai4k::LAY_AIT3_U) {
        const ai4k::k5win wa = k3_row_win(g);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 6 >= 12) ? (wa.w0 - 6) : (wa.w0 + 6);
        w_b1 = (wa.w1 + 6 >= 12) ? (wa.w1 - 6) : (wa.w1 + 6);
        w_sh = wa.sh;
    } else if constexpr (LAY == ai4k::LAY_AIT2_U) {
        const ai4k::k5win wa = ai4k::kr_win<2>(g, 1);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 4) & 7;
        w_b1 = (wa.w1 + 4) & 7;
        w_sh = wa.sh;
    }
    (void) gp; (void) w_a0; (void) w_a1; (void) w_b0; (void) w_b1; (void) w_sh;

    auto load_chunk = [&](const uint8_t * uptr, int kc, int slot) {
        uint8_t * st = ring + slot * ST;
        const uint8_t * tiles = uptr + ai4k::U_SC;
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (CHP % 32 == 0 || lane + 32 * r < CHP) {
                cp_async16(st + r * 512 + lane * 16, tiles + r * 512 + lane * 16, true);
            }
        }
        const bool is_wsc = (lane < 8);
        const bool is_xsc = (lane >= 8 && lane < 16);
        const void * src  = is_wsc ? (const void *) (uptr + lane * 4)
                                   : (s_live ? (const void *) (xsr + (kc >> XSH)) : (const void *) xsr);
        ai4k::cp_async4_guard(st + CHB + lane * 4, src, is_wsc || s_live, is_wsc || is_xsc);
    };

    auto ldx = [&](const int8_t * xp, uint4 & v0, uint4 & v1) {
        if (has_n) {
            const uint4 * src = (const uint4 *) xp;
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0, 0, 0, 0);
            v1 = make_uint4(0, 0, 0, 0);
        }
    };

    // Prologue: prefill STAGES - 1 weight chunks and first activation chunk
    const uint8_t * wp_pf = ws + (int64_t) warp * UB;
    int kc_pf = warp;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (EXACT_NMY ? (s < KT / (128 * WARPS)) : (s < nmy)) {
            load_chunk(wp_pf, kc_pf, s);
            wp_pf += (int64_t) WARPS * UB;
            kc_pf += WARPS;
        }
        cp_async_commit();
    }

    uint4 nx0 = make_uint4(0, 0, 0, 0);
    uint4 nx1 = make_uint4(0, 0, 0, 0);
    if (EXACT_NMY || nmy > 0) {
        ldx(xr_pf, nx0, nx1);
        xr_pf += (int64_t) WARPS * 128;
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto body = [&](int i, int slot) {
        cp_async_wait<STAGES - 2>();
        __syncwarp();
        if (i + STAGES - 1 < nmy) {
            load_chunk(wp_pf, kc_pf, (slot + STAGES - 1) % STAGES);
            wp_pf += (int64_t) WARPS * UB;
            kc_pf += WARPS;
        }
        cp_async_commit();

        const uint8_t * st = ring + slot * ST;
        const uint32_t * tw_base = (const uint32_t *) st + t * TW;

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        if (i + 1 < nmy) {
            ldx(xr_pf, nx0, nx1);
            xr_pf += (int64_t) WARPS * 128;
        }

        const half  * sdw = (const half *) (st + CHB);
        const float * sdx = (const float *) (st + CHB + 32);
        const float d0  = __half2float(sdw[g]);
        const float d1  = __half2float(sdw[g + 8]);
        const float dx0 = sdx[2 * t];
        const float dx1 = sdx[2 * t + 1];

        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * tile = tw_base + (4 * j) * TW;
            uint32_t a[4];
            if constexpr (LAY == ai4k::LAY_AIT4_U) {
                levels8_k4<MULT>(tile[g],     tile[gp],    a[0], a[2]);
                levels8_k4<MULT>(tile[g + 8], tile[g + 7], a[1], a[3]);
            } else if constexpr (LAY == ai4k::LAY_AIT3_U) {
                levels8_k3<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k3<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            } else {
                levels8_k2<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k2<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            }

            const uint32_t ev = (j == 0) ? x0.x : (j == 1) ? x0.z : (j == 2) ? x1.x : x1.z;
            const uint32_t od = (j == 0) ? x0.y : (j == 1) ? x0.w : (j == 2) ? x1.y : x1.w;
            const uint32_t sj = __shfl_xor_sync(0xffffffffu, hi_t ? ev : od, 2);
            const uint32_t b0 = hi_t ? sj : ev;
            const uint32_t b1 = hi_t ? od : sj;
            if (j < 2) {
                mma_s8(p, a, b0, b1);
            } else {
                mma_s8(q, a, b0, b1);
            }
        }

        acc[0] += magic_i2f(p[0] + q[0]) * (d0 * dx0);
        acc[1] += magic_i2f(p[1] + q[1]) * (d0 * dx1);
        acc[2] += magic_i2f(p[2] + q[2]) * (d1 * dx0);
        acc[3] += magic_i2f(p[3] + q[3]) * (d1 * dx1);
    };

#pragma unroll 1
    for (int i0 = 0; i0 < nmy; i0 += STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            if (i0 + s < nmy) {
                body(i0 + s, s);
            }
        }
    }

    cp_async_wait<0>();
    // Alias dead cp.async ring for split-K reduction (exact warp 1..WARPS-1 ascending sum order)
    __syncthreads();
    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    float * red = (float *) smem;
    if (warp > 0 && c_out < N_ep) {
        red[((warp - 1) * 4 + 0) * 32 + lane] = acc[0];
        red[((warp - 1) * 4 + 2) * 32 + lane] = acc[2];
        if (c_out + 1 < N_ep) {
            red[((warp - 1) * 4 + 1) * 32 + lane] = acc[1];
            red[((warp - 1) * 4 + 3) * 32 + lane] = acc[3];
        }
    }
    __syncthreads();
    if (warp == 0 && c_out < N_ep) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
            acc[0] += red[(w * 4 + 0) * 32 + lane];
            acc[2] += red[(w * 4 + 2) * 32 + lane];
            if (c_out + 1 < N_ep) {
                acc[1] += red[(w * 4 + 1) * 32 + lane];
                acc[3] += red[(w * 4 + 3) * 32 + lane];
            }
        }
        const int col0 = (int) (ep & 0xFFu);
        const int col1 = (int) ((ep >> 8) & 0xFFu);
        const int r = slab * 16 + g;
        Y[(int64_t) col0 * ldy + r]     = acc[0];
        Y[(int64_t) col0 * ldy + r + 8] = acc[2];
        if (c_out + 1 < N_ep) {
            Y[(int64_t) col1 * ldy + r]     = acc[1];
            Y[(int64_t) col1 * ldy + r + 8] = acc[3];
        }
    }
    (void) M;
}

template <int LAY, int XSH, int WARPS, int STAGES, int MINB, int KT = 0>
static void launch_dgroup(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int M, int K, int n_used, int n_tok, const ai4k::idmap & idm, cudaStream_t stream) {
    constexpr int smem = dgroup_smem_bytes<LAY, WARPS, STAGES>();
    const int routes = n_used * n_tok;
    const dim3 grid(M / 16, routes);
    if (routes <= 64) {
        exp_turbo_dgroup_s8<LAY, XSH, WARPS, STAGES, MINB, KT, 2><<<grid, WARPS * 32, smem, stream>>>(
                W, Xq, Xs, Y, M, M, K, idm);
    } else if (routes <= 128) {
        exp_turbo_dgroup_s8<LAY, XSH, WARPS, STAGES, MINB, KT, 4><<<grid, WARPS * 32, smem, stream>>>(
                W, Xq, Xs, Y, M, M, K, idm);
    } else {
        exp_turbo_dgroup_s8<LAY, XSH, WARPS, STAGES, MINB, KT, 8><<<grid, WARPS * 32, smem, stream>>>(
                W, Xq, Xs, Y, M, M, K, idm);
    }
}

template <int LAY, int XSH>
static bool try_launch_dgroup_nosplit(
        int cfg, const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int M, int K, int n_used, int n_tok, const ai4k::idmap & idm, cudaStream_t stream);

template <int LAY, int XSH>
static void dispatch_dgroup_lay(
        int cfg, const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int M, int K, int n_used, int n_tok, const ai4k::idmap & idm, cudaStream_t stream) {
    if (try_launch_dgroup_nosplit<LAY, XSH>(cfg, W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream)) {
        return;
    }
    const bool div3    = ((K / 128) % 3) == 0;
    const bool use_3x3 = (cfg == DCFG_3x3);
    const bool use_4x2 = (cfg == DCFG_4x2) || (cfg == DCFG_AUTO && !div3);

    if constexpr (LAY == ai4k::LAY_AIT4_U && XSH == 1) {
        if (K == 2304) {
            if (use_4x2)      launch_dgroup<LAY, 1, 4, 2, 8,  2304>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            else if (use_3x3) launch_dgroup<LAY, 1, 3, 3, 8,  2304>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            else              launch_dgroup<LAY, 1, 3, 2, 10, 2304>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            return;
        }
        if (use_4x2 && K == 2048) { launch_dgroup<LAY, 1, 4, 2, 8, 2048>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
        if (use_4x2 && K ==  512) { launch_dgroup<LAY, 1, 4, 2, 8,  512>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
    }
    if constexpr (LAY == ai4k::LAY_AIT4_U && XSH == 0) {
        if (K == 1152) {
            if (use_4x2)      launch_dgroup<LAY, 0, 4, 2, 8,  1152>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            else if (use_3x3) launch_dgroup<LAY, 0, 3, 3, 8,  1152>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            else              launch_dgroup<LAY, 0, 3, 2, 10, 1152>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            return;
        }
        if (use_4x2 && K == 2048) { launch_dgroup<LAY, 0, 4, 2, 8, 2048>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
        if (use_4x2 && K ==  512) { launch_dgroup<LAY, 0, 4, 2, 8,  512>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
    }
    if constexpr (LAY == ai4k::LAY_AIT3_U && XSH == 1) {
        if (K == 2304) {
            if (use_4x2) launch_dgroup<LAY, 1, 4, 2, 8,  2304>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            else         launch_dgroup<LAY, 1, 3, 2, 10, 2304>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            return;
        }
        if (use_4x2 && K == 2048) { launch_dgroup<LAY, 1, 4, 2, 8, 2048>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
        if (use_4x2 && K ==  512) { launch_dgroup<LAY, 1, 4, 2, 8,  512>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
    }
    if constexpr (LAY == ai4k::LAY_AIT3_U && XSH == 0) {
        if (K == 1152) {
            if (use_4x2) launch_dgroup<LAY, 0, 4, 2, 8,  1152>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            else         launch_dgroup<LAY, 0, 3, 2, 10, 1152>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
            return;
        }
        if (use_4x2 && K == 2048) { launch_dgroup<LAY, 0, 4, 2, 8, 2048>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
        if (use_4x2 && K ==  512) { launch_dgroup<LAY, 0, 4, 2, 8,  512>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream); return; }
    }
    if (use_4x2) {
        launch_dgroup<LAY, XSH, 4, 2, 8>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
    } else {
        launch_dgroup<LAY, XSH, 3, 2, 10>(W, Xq, Xs, Y, M, K, n_used, n_tok, idm, stream);
    }
}

// [Q4F-DGROUP-M4] Opt-in no-split-K direct-grouped kernel for K=512 (GGML_CUDA_Q4F_DGROUP_M4=1|2, default off):
// Each warp owns a full 16-row slab across all nk = K / 128 = 4 chunks (no Split-K, zero __syncthreads,
// 2 chunks in flight via cp.async from cycle 1, host-specialized strided/contiguous-id fast prologue, 0-ULP bit-exact
// to WARPS=4 Split-K via __fmul_rn + ascending __fadd_rn).
static int q4f_dgroup_m4_env() {
    static const int mode = []() -> int {
        const char * e = std::getenv("GGML_CUDA_Q4F_DGROUP_M4");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        const int v = std::atoi(e);
        return (v == 1 || v == 2) ? v : 0;
    }();
    return mode;
}

template <int LAY, int WARPS>
constexpr __host__ __device__ int dgroup_nosplit_smem_bytes() {
    return WARPS * 2 * dgroup_stage_bytes<LAY>();
}

template <int LAY, int XSH, int WARPS, int MINB, int KT, int FAST_MODE, int MAX_WORDS = 2>
static __global__ void __launch_bounds__(WARPS * 32, MINB) exp_turbo_dgroup_nosplit_s8(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy, int ids_s1, const ai4k::idmap idm) {
    static_assert(LAY == ai4k::LAY_AIT5_U || LAY == ai4k::LAY_AIT4_U || LAY == ai4k::LAY_AIT3_U || LAY == ai4k::LAY_AIT2_U, "unit layout");
    static_assert(!ai4k::lay_v2<LAY>(), "unit layout only");
    static_assert(WARPS == 2 || WARPS == 4, "warps");
    static_assert(KT == 512, "KT=512 specialization");
    static_assert(FAST_MODE == 1 || FAST_MODE == 2, "fast route mode");

    const int lane      = threadIdx.x & 31;
    const int warp      = threadIdx.x >> 5;
    const int slab      = (int) blockIdx.x * WARPS + warp;
    const int own       = (int) blockIdx.y;
    const int routes    = (int) gridDim.y; // n_used * n_tok <= 64
    const int n_used    = idm.direct_n_used;
    const int used_sh   = __ffs(n_used) - 1;
    const int used_mask = n_used - 1;
    const int32_t * __restrict__ ids = (const int32_t *) idm.direct_ids;
    auto read_id = [&](int r) -> int {
        return ids[(int64_t) (r >> used_sh) * ids_s1 + (r & used_mask)];
    };

    const int e = read_id(own);
    if (e < 0 || e >= idm.direct_n_expert) {
        if (idm.direct_zero && lane < 16) {
            Y[(int64_t) own * ldy + slab * 16 + lane] = 0.0f;
        }
        return;
    }

    uint32_t m[MAX_WORDS];
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r = w * 32 + lane;
        const int id_w = (r < routes) ? read_id(r) : -1;
        m[w] = __ballot_sync(0xffffffffu, (r < routes) && (id_w == e));
    }

    const int own_w         = own >> 5;
    const uint32_t own_mask = (1u << (own & 31)) - 1u;
    int before = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t prior_w = (w < own_w) ? m[w] : ((w == own_w) ? (m[w] & own_mask) : 0u);
        before += __popc(prior_w);
    }
    if ((before & 7) != 0) {
        return;
    }

    constexpr int CHB = ai4k::ch_bytes<LAY>();
    constexpr int UB  = ai4k::u_bytes<LAY>();
    constexpr int ST  = dgroup_stage_bytes<LAY>();
    constexpr int CHP = CHB / 16;
    constexpr int TW  = 4 * ai4k::lay_rate<LAY>();
    constexpr uint32_t MULT = ai4k::lay_mul<LAY>();
    constexpr int nk  = KT / 128; // 4
    constexpr int xsn = KT >> (7 + XSH);

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * 2 * ST;
    int * wcols = (int *) ring;
    const uint32_t lower = (1u << lane) - 1u;
    int N = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const uint32_t fw = (w < own_w) ? 0u : ((w == own_w) ? (m[w] & ~own_mask) : m[w]);
        if (N < 8 && fw != 0u) {
            if (fw & (1u << lane)) {
                const int idx = N + __popc(fw & lower);
                if (idx < 8) {
                    wcols[idx] = w * 32 + lane;
                }
            }
            N += __popc(fw);
        }
    }
    if (N > 8) {
        N = 8;
    }
    __syncwarp();

    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int hi_t = t >> 1;

    auto route_to_xrow = [&](int r) -> int {
        if constexpr (FAST_MODE == 1) {
            return r;
        } else {
            return r >> used_sh;
        }
    };

    const bool has_n  = (g < N);
    const int xrow_g  = has_n ? route_to_xrow(wcols[g]) : 0;
    const int tl      = (t & 1) * 2 + hi_t;
    const int8_t * xr_pf = Xq + (int64_t) xrow_g * KT + tl * 32;

    const int sn      = lane - 8;
    const bool s_live = (lane >= 8 && lane < 16 && sn < N);
    const int xrow_s  = s_live ? route_to_xrow(wcols[sn]) : 0;
    const float * xsr = s_live ? (Xs + (int64_t) xrow_s * xsn) : Xs;

    const int c_out = 2 * t;
    const int col0_i = (c_out < N)     ? wcols[c_out]     : 0;
    const int col1_i = (c_out + 1 < N) ? wcols[c_out + 1] : 0;
    const uint32_t ep = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const int gp = (g + 15) & 15;
    uint32_t w_pack = 0u;
    int w_a0 = 0, w_a1 = 0, w_b0 = 0, w_b1 = 0, w_sh = 0;
    if constexpr (LAY == ai4k::LAY_AIT5_U) {
        const ai4k::k5win wa0 = ai4k::k5_win(g, 0);
        const ai4k::k5win wa1 = ai4k::k5_win(g, 1);
        w_pack = (uint32_t) wa0.w0 | ((uint32_t) wa0.w1 << 8) | ((uint32_t) wa1.w1 << 16) | ((uint32_t) wa0.sh << 24);
        asm("" : "+r"(w_pack));
    } else if constexpr (LAY == ai4k::LAY_AIT3_U) {
        const ai4k::k5win wa = k3_row_win(g);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 6 >= 12) ? (wa.w0 - 6) : (wa.w0 + 6);
        w_b1 = (wa.w1 + 6 >= 12) ? (wa.w1 - 6) : (wa.w1 + 6);
        w_sh = wa.sh;
    } else if constexpr (LAY == ai4k::LAY_AIT2_U) {
        const ai4k::k5win wa = ai4k::kr_win<2>(g, 1);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 4) & 7;
        w_b1 = (wa.w1 + 4) & 7;
        w_sh = wa.sh;
    }
    (void) gp; (void) w_pack; (void) w_a0; (void) w_a1; (void) w_b0; (void) w_b1; (void) w_sh;

    auto load_chunk = [&](const uint8_t * uptr, int kc, int slot) {
        uint8_t * st = ring + slot * ST;
        const uint8_t * tiles = uptr + ai4k::U_SC;
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (CHP % 32 == 0 || lane + 32 * r < CHP) {
                cp_async16(st + r * 512 + lane * 16, tiles + r * 512 + lane * 16, true);
            }
        }
        const bool is_wsc = (lane < 8);
        const bool is_xsc = (lane >= 8 && lane < 16);
        const void * src  = is_wsc ? (const void *) (uptr + lane * 4)
                                   : (s_live ? (const void *) (xsr + (kc >> XSH)) : (const void *) xsr);
        ai4k::cp_async4_guard(st + CHB + lane * 4, src, is_wsc || s_live, is_wsc || is_xsc);
    };

    auto ldx = [&](const int8_t * xp, uint4 & v0, uint4 & v1) {
        if (has_n) {
            const uint4 * src = (const uint4 *) xp;
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0, 0, 0, 0);
            v1 = make_uint4(0, 0, 0, 0);
        }
    };

    const uint8_t * wp_pf = W + (int64_t) e * idm.nb02 + (int64_t) slab * ai4k::slab_bytes_l<LAY>(KT);
    // Keep 2 K-chunks in flight from cycle 1 with 0 extra SMEM
    load_chunk(wp_pf, 0, 0);
    wp_pf += UB;
    cp_async_commit();

    load_chunk(wp_pf, 1, 1);
    wp_pf += UB;
    cp_async_commit();

    uint4 nx0, nx1;
    ldx(xr_pf, nx0, nx1);
    xr_pf += 128;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto compute_slot = [&](int i, int slot) {
        const uint8_t * st = ring + slot * ST;
        const uint32_t * tw_base = (const uint32_t *) st + t * TW;

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        if (i + 1 < nk) {
            ldx(xr_pf, nx0, nx1);
            xr_pf += 128;
        }

        const half  * sdw = (const half *) (st + CHB);
        const float * sdx = (const float *) (st + CHB + 32);
        const float d0  = __half2float(sdw[g]);
        const float d1  = __half2float(sdw[g + 8]);
        const float dx0 = sdx[2 * t];
        const float dx1 = sdx[2 * t + 1];

        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * tile = tw_base + (4 * j) * TW;
            uint32_t a[4];
            if constexpr (LAY == ai4k::LAY_AIT5_U) {
                const int wa0 = (int) (w_pack & 0xFFu);
                const int wa1 = (int) ((w_pack >> 8) & 0xFFu);
                const int wa2 = (int) ((w_pack >> 16) & 0xFFu);
                const int sh0 = (int) (w_pack >> 24);
                const int sh1 = (sh0 + 20) & 31;
                const int wb0 = (wa0 >= 10) ? (wa0 - 10) : (wa0 + 10);
                const int wb1 = (wa1 >= 10) ? (wa1 - 10) : (wa1 + 10);
                const int wb2 = (wa2 >= 10) ? (wa2 - 10) : (wa2 + 10);
                levels8_k5<MULT>(tile, wa0, wa1, wa2, sh0, sh1, a[0], a[2]);
                levels8_k5<MULT>(tile, wb0, wb1, wb2, sh0, sh1, a[1], a[3]);
            } else if constexpr (LAY == ai4k::LAY_AIT4_U) {
                levels8_k4<MULT>(tile[g],     tile[gp],    a[0], a[2]);
                levels8_k4<MULT>(tile[g + 8], tile[g + 7], a[1], a[3]);
            } else if constexpr (LAY == ai4k::LAY_AIT3_U) {
                levels8_k3<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k3<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            } else {
                levels8_k2<MULT>(tile, w_a0, w_a1, w_sh, a[0], a[2]);
                levels8_k2<MULT>(tile, w_b0, w_b1, w_sh, a[1], a[3]);
            }

            const uint32_t ev = (j == 0) ? x0.x : (j == 1) ? x0.z : (j == 2) ? x1.x : x1.z;
            const uint32_t od = (j == 0) ? x0.y : (j == 1) ? x0.w : (j == 2) ? x1.y : x1.w;
            const uint32_t sj = __shfl_xor_sync(0xffffffffu, hi_t ? ev : od, 2);
            const uint32_t b0 = hi_t ? sj : ev;
            const uint32_t b1 = hi_t ? od : sj;
            if (j < 2) {
                mma_s8(p, a, b0, b1);
            } else {
                mma_s8(q, a, b0, b1);
            }
        }

        // Exact 0-ULP match to WARPS=4 Split-K at K=512 (FMUL + ascending FADD, no FMA contraction)
        const float s00 = __fmul_rn(d0, dx0);
        const float s01 = __fmul_rn(d0, dx1);
        const float s10 = __fmul_rn(d1, dx0);
        const float s11 = __fmul_rn(d1, dx1);
        acc[0] = __fadd_rn(acc[0], __fmul_rn(magic_i2f(p[0] + q[0]), s00));
        acc[1] = __fadd_rn(acc[1], __fmul_rn(magic_i2f(p[1] + q[1]), s01));
        acc[2] = __fadd_rn(acc[2], __fmul_rn(magic_i2f(p[2] + q[2]), s10));
        acc[3] = __fadd_rn(acc[3], __fmul_rn(magic_i2f(p[3] + q[3]), s11));
    };

#pragma unroll 1
    for (int i0 = 0; i0 < nk; i0 += 2) {
        cp_async_wait<1>();
        __syncwarp();
        compute_slot(i0, 0);
        if (i0 + 2 < nk) {
            __syncwarp();
            load_chunk(wp_pf, i0 + 2, 0);
            wp_pf += UB;
            cp_async_commit();
        }

        if (i0 + 2 < nk) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        compute_slot(i0 + 1, 1);
        if (i0 + 3 < nk) {
            __syncwarp();
            load_chunk(wp_pf, i0 + 3, 1);
            wp_pf += UB;
            cp_async_commit();
        }
    }

    const int N_ep = (int) ((ep >> 16) & 0xFFu);
    if (c_out < N_ep) {
        const int col0 = (int) (ep & 0xFFu);
        const int r = slab * 16 + g;
        Y[(int64_t) col0 * ldy + r]     = acc[0];
        Y[(int64_t) col0 * ldy + r + 8] = acc[2];
        if (c_out + 1 < N_ep) {
            const int col1 = (int) ((ep >> 8) & 0xFFu);
            Y[(int64_t) col1 * ldy + r]     = acc[1];
            Y[(int64_t) col1 * ldy + r + 8] = acc[3];
        }
    }
}

template <int LAY, int XSH, int WARPS, int MINB, int FAST_MODE>
static void launch_dgroup_nosplit(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int M, int n_used, int n_tok, int ids_s1, const ai4k::idmap & idm, cudaStream_t stream) {
    constexpr int smem = dgroup_nosplit_smem_bytes<LAY, WARPS>();
    const int routes = n_used * n_tok;
    const dim3 grid(M / (16 * WARPS), routes);
    if (routes <= 64) {
        exp_turbo_dgroup_nosplit_s8<LAY, XSH, WARPS, MINB, 512, FAST_MODE, 2><<<grid, WARPS * 32, smem, stream>>>(
                W, Xq, Xs, Y, M, ids_s1, idm);
    } else if (routes <= 128) {
        exp_turbo_dgroup_nosplit_s8<LAY, XSH, WARPS, MINB, 512, FAST_MODE, 4><<<grid, WARPS * 32, smem, stream>>>(
                W, Xq, Xs, Y, M, ids_s1, idm);
    } else {
        exp_turbo_dgroup_nosplit_s8<LAY, XSH, WARPS, MINB, 512, FAST_MODE, 8><<<grid, WARPS * 32, smem, stream>>>(
                W, Xq, Xs, Y, M, ids_s1, idm);
    }
}

template <int LAY, int XSH>
static bool try_launch_dgroup_nosplit(
        int cfg, const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int M, int K, int n_used, int n_tok, const ai4k::idmap & idm, cudaStream_t stream) {
    const int mode = q4f_dgroup_m4_env();
    if (mode == 0 || K != 512 || (cfg != DCFG_AUTO && cfg != DCFG_4x2)) {
        return false;
    }
    const int warps = (mode == 2) ? 2 : 4;
    if (M <= 0 || (M % (16 * warps)) != 0 || n_used <= 0 || n_tok <= 0 || n_used * n_tok > 256) {
        return false;
    }
    const bool pow2_used = (n_used & (n_used - 1)) == 0;
    if (!pow2_used || idm.direct_nb0 != (int64_t) sizeof(int32_t) ||
            idm.direct_nb1 < 0 || (idm.direct_nb1 % (int64_t) sizeof(int32_t)) != 0) {
        return false;
    }
    const int64_t ids_s1_64 = idm.direct_nb1 / (int64_t) sizeof(int32_t);
    if (ids_s1_64 > INT32_MAX) {
        return false;
    }
    const int ids_s1 = (int) ids_s1_64;
    const auto log_engage = [&](int fast_mode) {
        static std::atomic<int> logged{-1};
        if (ggml_log_once(logged)) {
            GGML_LOG_WARN("[Q4F-DGROUP-M4] engaged: no-split-K K=512 (mode=%d warps=%d fast=%d M=%d n_used=%d n_tok=%d ids_s1=%d)\n",
                          mode, warps, fast_mode, M, n_used, n_tok, ids_s1);
        }
    };
    if (idm.direct_ne11 == n_used) {
        log_engage(1);
        if (warps == 4) launch_dgroup_nosplit<LAY, XSH, 4, 8,  1>(W, Xq, Xs, Y, M, n_used, n_tok, ids_s1, idm, stream);
        else            launch_dgroup_nosplit<LAY, XSH, 2, 16, 1>(W, Xq, Xs, Y, M, n_used, n_tok, ids_s1, idm, stream);
        return true;
    }
    if (idm.direct_ne11 == 1) {
        log_engage(2);
        if (warps == 4) launch_dgroup_nosplit<LAY, XSH, 4, 8,  2>(W, Xq, Xs, Y, M, n_used, n_tok, ids_s1, idm, stream);
        else            launch_dgroup_nosplit<LAY, XSH, 2, 16, 2>(W, Xq, Xs, Y, M, n_used, n_tok, ids_s1, idm, stream);
        return true;
    }
    return false;
}

} // namespace ai4_exp_dgroup

void ggml_cuda_ai4_exp_dgroup_dispatch(
        ggml_type t,
        int xsh,
        int direct_cfg,
        const uint8_t * W,
        const int8_t * xq,
        const float * xs,
        float * Y,
        int M,
        int K,
        int n_used,
        int n_tok,
        const ai4k::idmap & idm,
        cudaStream_t stream) {
    if (t == GGML_TYPE_AIT4_U) {
        if (xsh) ai4_exp_dgroup::dispatch_dgroup_lay<ai4k::LAY_AIT4_U, 1>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
        else     ai4_exp_dgroup::dispatch_dgroup_lay<ai4k::LAY_AIT4_U, 0>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
    } else if (t == GGML_TYPE_AIT3_U) {
        if (xsh) ai4_exp_dgroup::dispatch_dgroup_lay<ai4k::LAY_AIT3_U, 1>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
        else     ai4_exp_dgroup::dispatch_dgroup_lay<ai4k::LAY_AIT3_U, 0>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
    } else {
        if (xsh) ai4_exp_dgroup::dispatch_dgroup_lay<ai4k::LAY_AIT2_U, 1>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
        else     ai4_exp_dgroup::dispatch_dgroup_lay<ai4k::LAY_AIT2_U, 0>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
    }
}

bool ggml_cuda_ai4_exp_dgroup_nosplit_try(
        ggml_type t,
        int xsh,
        int direct_cfg,
        const uint8_t * W,
        const int8_t * xq,
        const float * xs,
        float * Y,
        int M,
        int K,
        int n_used,
        int n_tok,
        const ai4k::idmap & idm,
        cudaStream_t stream) {
    if (t == GGML_TYPE_AIT5_U) {
        if (xsh) return ai4_exp_dgroup::try_launch_dgroup_nosplit<ai4k::LAY_AIT5_U, 1>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
        else     return ai4_exp_dgroup::try_launch_dgroup_nosplit<ai4k::LAY_AIT5_U, 0>(direct_cfg, W, xq, xs, Y, M, K, n_used, n_tok, idm, stream);
    }
    return false;
}

#endif
