// [B1] Standalone SM 8.0+ (Ampere) 3D MoE MUL_MAT_ID kernels for AIT{2,3,4}_U2_512 (512-K shared row scales).
// Zero edits to common.cuh; minimal dispatch hooks in ai4.cu.
#include "ai4-u2-512-moe.cuh"
#include "ai4-kern.cuh"
#include "q4fast-v10-moe.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <cstdlib>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ai4_u2_512_decode_id_try(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *,
        const int8_t *, const float *, float *,
        int, int, int, int, int, int, bool) {
    return false;
}

void ggml_cuda_ai4_u2_512_mm_id(
        ggml_type, const uint8_t *, const int8_t *, const float *, float *,
        int, int, int, const ai4k::idmap &, int, cudaStream_t) {
    GGML_ABORT("AIT*_U2_512 3D MoE kernels require NVIDIA Ampere SM >= 8.0");
}

#else

namespace ai4_u2_512_moe {

using rq4::cp_async16;
using rq4::cp_async_commit;
using rq4::cp_async_wait;
using rq4::mma_s8;
using rq4::magic_i2f;

static bool decode_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_AI4_U2_512_MOE_FAST");
        return !e || !*e || std::atoi(e) != 0;
    }();
    return on;
}

template <int LAY>
constexpr __host__ __device__ int stage_bytes() {
    // CHB tiles (16-B aligned) + 32 B weight scales (16 fp16) + 32 B act scales (8 fp32)
    return ai4k::ch_bytes<LAY>() + 64;
}

template <int LAY, int WARPS>
constexpr __host__ __device__ int smem_bytes() {
    constexpr int ring_b = WARPS * 2 * stage_bytes<LAY>();
    constexpr int red_b  = (WARPS - 1) * 4 * 32 * 4;
    return ring_b > red_b ? ring_b : red_b;
}

template <uint32_t MULT>
static __device__ __forceinline__ uint32_t lv1_u(const uint32_t s) {
    return ai4k::dp4a_u32(s * MULT, 0x40404040u, 128u - 32768u);
}

static __device__ __forceinline__ uint32_t pack4_b1(
        const uint32_t r0, const uint32_t r1, const uint32_t r2, const uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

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

// Fast 4-warp direct-grouped U2_512 MoE decode kernel (N = 1..8, n_pairs <= 64, K % 512 == 0, XSH = 1).
// Each 512-K block holds [d[16] (32 B)][chunk0][chunk1][chunk2][chunk3].
// Warp w in {0,1,2,3} owns chunk w of every 512-K block -> zero divisions, 4x fewer scale loads!
template <int LAY, int KT = 0>
static __global__ void __launch_bounds__(128, 4) k_ai4_u2_512_decode_id(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int M, int Kr,
        int64_t nb02,
        const char * __restrict__ ids_ptr,
        int64_t ids_nb0, int64_t ids_nb1,
        int n_used, int n_expert, int ne11, bool direct_zero) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(LAY == ai4k::LAY_AIT2_U2_512 || LAY == ai4k::LAY_AIT3_U2_512 || LAY == ai4k::LAY_AIT4_U2_512,
                  "U2_512 layout");
    constexpr int WARPS = 4;
    constexpr int KR    = ai4k::lay_rate<LAY>();
    constexpr int CHB   = ai4k::ch_bytes<LAY>();
    constexpr int V2B   = ai4k::v2_block_bytes<LAY>();
    constexpr int ST    = stage_bytes<LAY>();
    constexpr int CHP   = CHB / 16;
    constexpr int TW    = 4 * KR;
    constexpr uint32_t MULT = ai4k::lay_mul<LAY>();

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int slab   = (int) blockIdx.x;
    const int own    = (int) blockIdx.y;
    const int routes = (int) gridDim.y; // n_used * n_tok <= 64

    const bool pow2_used = (n_used & (n_used - 1)) == 0;
    const int  used_sh   = __ffs(n_used) - 1;
    const int  used_mask = n_used - 1;
    const bool contig_ids = (ids_nb0 == (int64_t) sizeof(int32_t)) &&
                            (ids_nb1 == (int64_t) n_used * (int64_t) sizeof(int32_t));
    auto read_id = [&](int r) -> int {
        if (contig_ids) {
            return ((const int32_t *) ids_ptr)[r];
        }
        const int tok_r = pow2_used ? (r >> used_sh) : (r / n_used);
        const int u_r   = pow2_used ? (r & used_mask) : (r - tok_r * n_used);
        return *(const int32_t *) (ids_ptr + u_r * ids_nb0 + tok_r * ids_nb1);
    };

    const int e = read_id(own);
    if (e < 0 || e >= n_expert) {
        if (direct_zero && threadIdx.x < 16) {
            Y[(int64_t) own * M + slab * 16 + threadIdx.x] = 0.0f;
        }
        return;
    }

    uint32_t m0 = __ballot_sync(0xffffffffu, (lane < routes) && (read_id(lane) == e));
    uint32_t m1 = __ballot_sync(0xffffffffu, (lane + 32 < routes) && (read_id(lane + 32) == e));

    const uint32_t own_mask = (1u << (own & 31)) - 1u;
    const int before = (own < 32) ? __popc(m0 & own_mask) : (__popc(m0) + __popc(m1 & own_mask));
    if ((before & 7) != 0) {
        return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * ring = smem + warp * 2 * ST;
    int * wcols = (int *) ring;
    const uint32_t lower = (1u << lane) - 1u;
    int N = 0;
    {
        const uint32_t f0 = (own < 32) ? (m0 & ~own_mask) : 0u;
        if (f0 != 0u) {
            if (f0 & (1u << lane)) {
                const int idx = __popc(f0 & lower);
                if (idx < 8) {
                    wcols[idx] = lane;
                }
            }
            N += __popc(f0);
        }
        const uint32_t f1 = (own < 32) ? m1 : (m1 & ~own_mask);
        if (N < 8 && f1 != 0u) {
            if (f1 & (1u << lane)) {
                const int idx = N + __popc(f1 & lower);
                if (idx < 8) {
                    wcols[idx] = 32 + lane;
                }
            }
            N += __popc(f1);
        }
        if (N > 8) {
            N = 8;
        }
    }
    __syncwarp();

    const int K   = KT > 0 ? KT : Kr;
    const int nbl = K >> 9; // exact K / 512 (each warp processes 1 chunk per 512-K block!)
    const int xsn = K >> 8; // XSH = 1 -> 1 scale per 256 K
    const int g   = lane >> 2;
    const int t   = lane & 3;
    const int hi_t = t >> 1;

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
    const int tl      = (t & 1) * 2 + hi_t;
    const int8_t * xr_pf = Xq + (int64_t) xrow_g * K + (int64_t) warp * 128 + tl * 32;

    const int sn      = lane - 8;
    const bool s_live = (lane >= 8 && lane < 16 && sn < N);
    const int xrow_s  = s_live ? route_to_xrow(wcols[sn]) : 0;
    const float * xsr = s_live ? (Xs + (int64_t) xrow_s * xsn + (warp >> 1)) : Xs;

    const int c_out = 2 * t;
    const int col0_i = (warp == 0 && c_out < N)     ? wcols[c_out]     : 0;
    const int col1_i = (warp == 0 && c_out + 1 < N) ? wcols[c_out + 1] : 0;
    const uint32_t ep = (uint32_t) col0_i | ((uint32_t) col1_i << 8) | ((uint32_t) N << 16);
    __syncwarp();

    const int64_t slab_off = (int64_t) e * nb02 + (int64_t) slab * ai4k::slab_bytes_l<LAY>(K);
    const uint8_t * w_blk  = W + slab_off;

    const int gp = (g + 15) & 15;
    int w_a0 = 0, w_a1 = 0, w_b0 = 0, w_b1 = 0, w_sh = 0;
    if constexpr (KR == 3) {
        const ai4k::k5win wa = k3_row_win(g);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 6 >= 12) ? (wa.w0 - 6) : (wa.w0 + 6);
        w_b1 = (wa.w1 + 6 >= 12) ? (wa.w1 - 6) : (wa.w1 + 6);
        w_sh = wa.sh;
    } else if constexpr (KR == 2) {
        const ai4k::k5win wa = ai4k::kr_win<2>(g, 1);
        w_a0 = wa.w0;
        w_a1 = wa.w1;
        w_b0 = (wa.w0 + 4) & 7;
        w_b1 = (wa.w1 + 4) & 7;
        w_sh = wa.sh;
    }
    (void) gp; (void) w_a0; (void) w_a1; (void) w_b0; (void) w_b1; (void) w_sh;

    auto load_blk = [&](const uint8_t * bptr, int b_idx, int slot) {
        uint8_t * st = ring + slot * ST;
        const uint8_t * tiles = bptr + ai4k::U_SC + (int64_t) warp * CHB;
#pragma unroll
        for (int r = 0; r < (CHP + 31) / 32; ++r) {
            if (CHP % 32 == 0 || lane + 32 * r < CHP) {
                cp_async16(st + r * 512 + lane * 16, tiles + r * 512 + lane * 16, true);
            }
        }
        const bool is_wsc = (lane < 8);
        const bool is_xsc = (lane >= 8 && lane < 16);
        const void * src  = is_wsc ? (const void *) (bptr + lane * 4)
                                   : (s_live ? (const void *) (xsr + b_idx * 2) : (const void *) xsr);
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

    auto mma_chunk = [&](const uint8_t * st, const uint4 & x0, const uint4 & x1, float (&acc)[4]) {
        const uint32_t * tw_base = (const uint32_t *) st + t * TW;
        const half * sdw  = (const half *)  (st + CHB);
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
            if constexpr (KR == 4) {
                levels8_k4<MULT>(tile[g],     tile[gp],    a[0], a[2]);
                levels8_k4<MULT>(tile[g + 8], tile[g + 7], a[1], a[3]);
            } else if constexpr (KR == 3) {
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

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    load_blk(w_blk, 0, 0);
    cp_async_commit();
    w_blk += V2B;

    uint4 nx0, nx1;
    ldx(xr_pf, nx0, nx1);
    xr_pf += 512;

#pragma unroll 1
    for (int b = 0; b < nbl; ++b) {
        const int cur_slot = b & 1;
        const int nxt_slot = cur_slot ^ 1;
        if (b + 1 < nbl) {
            load_blk(w_blk, b + 1, nxt_slot);
            cp_async_commit();
            w_blk += V2B;
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        if (b + 1 < nbl) {
            ldx(xr_pf, nx0, nx1);
            xr_pf += 512;
        }
        mma_chunk(ring + cur_slot * ST, x0, x1, acc);
        __syncwarp();
    }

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
        const int r    = slab * 16 + g;
        Y[(int64_t) col0 * M + r]     = acc[0];
        Y[(int64_t) col0 * M + r + 8] = acc[2];
        if (c_out + 1 < N_ep) {
            Y[(int64_t) col1 * M + r]     = acc[1];
            Y[(int64_t) col1 * M + r + 8] = acc[3];
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(Xq); GGML_UNUSED(Xs); GGML_UNUSED(Y);
    GGML_UNUSED(M); GGML_UNUSED(Kr); GGML_UNUSED(nb02);
    GGML_UNUSED(ids_ptr); GGML_UNUSED(ids_nb0); GGML_UNUSED(ids_nb1);
    GGML_UNUSED(n_used); GGML_UNUSED(n_expert); GGML_UNUSED(ne11); GGML_UNUSED(direct_zero);
#endif
}

template <int LAY>
static void launch_decode_id(
        const uint8_t * W, const int8_t * xq, const float * xs, float * Y,
        int M, int K, int64_t nb02,
        const char * ids_ptr, int64_t ids_nb0, int64_t ids_nb1,
        int n_used, int n_tok, int n_expert, int ne11, bool direct_zero,
        cudaStream_t stream) {
    const dim3 grid((unsigned) (M / 16), (unsigned) (n_used * n_tok));
    const size_t smem = (size_t) smem_bytes<LAY, 4>();
    if (K == 512) {
        k_ai4_u2_512_decode_id<LAY, 512><<<grid, 128, smem, stream>>>(
            W, xq, xs, Y, M, K, nb02, ids_ptr, ids_nb0, ids_nb1, n_used, n_expert, ne11, direct_zero);
    } else if (K == 2048) {
        k_ai4_u2_512_decode_id<LAY, 2048><<<grid, 128, smem, stream>>>(
            W, xq, xs, Y, M, K, nb02, ids_ptr, ids_nb0, ids_nb1, n_used, n_expert, ne11, direct_zero);
    } else {
        k_ai4_u2_512_decode_id<LAY, 0><<<grid, 128, smem, stream>>>(
            W, xq, xs, Y, M, K, nb02, ids_ptr, ids_nb0, ids_nb1, n_used, n_expert, ne11, direct_zero);
    }
}

template <int LAY>
static void dispatch_mm_id_lay(
        const uint8_t * W, const int8_t * q, const float * s, float * Y,
        int M, int K, int bn, const ai4k::idmap & idm, int max_tiles,
        cudaStream_t stream) {
    if (bn == ai4k::MMV_ID_BN) {
        ai4k::launch_mmv<2, 6, true, LAY, 1, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
    } else if (bn == 32) {
        ai4k::launch_gemm<32, 3, 2, LAY, 1, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
    } else if (bn == 128) {
        ai4k::launch_gemm<128, 3, 2, LAY, 1, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
    } else {
        GGML_ASSERT(bn == 64);
        ai4k::launch_gemm<64, 3, 2, LAY, 1, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
    }
}

} // namespace ai4_u2_512_moe

bool ggml_cuda_ai4_u2_512_decode_id_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * ids,
        const int8_t              * xq,
        const float               * xs,
        float                     * y_out,
        int M, int K, int n_tok, int n_used, int ne11, int n_expert,
        bool has_y_into) {
    if (ggml_cuda_q4_v10_u2_512_dgroup_try(
            ctx, src0, ids, xq, xs, y_out, M, K, n_tok, n_used, ne11, n_expert, has_y_into)) {
        return true;
    }
    if (!ai4_u2_512_moe::decode_enabled()) {
        return false;
    }
    const ggml_type t = src0->type;
    if (t != GGML_TYPE_AIT2_U2_512 && t != GGML_TYPE_AIT3_U2_512 && t != GGML_TYPE_AIT4_U2_512) {
        return false;
    }
    if (n_tok < 1 || n_tok > 8 || n_used <= 0 || (int64_t) n_used * n_tok > 64 ||
        M <= 0 || (M % 16) != 0 || K <= 0 || (K % 512) != 0 || n_expert <= 0) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || !ampere_mma_available(dev.cc)) {
        return false;
    }
    const uint8_t * W = (const uint8_t *) src0->data;
    const char * ids_ptr = (const char *) ids->data;
    cudaStream_t stream = ctx.stream();
    if (t == GGML_TYPE_AIT4_U2_512) {
        ai4_u2_512_moe::launch_decode_id<ai4k::LAY_AIT4_U2_512>(
            W, xq, xs, y_out, M, K, src0->nb[2], ids_ptr, ids->nb[0], ids->nb[1],
            n_used, n_tok, n_expert, ne11, !has_y_into, stream);
    } else if (t == GGML_TYPE_AIT3_U2_512) {
        ai4_u2_512_moe::launch_decode_id<ai4k::LAY_AIT3_U2_512>(
            W, xq, xs, y_out, M, K, src0->nb[2], ids_ptr, ids->nb[0], ids->nb[1],
            n_used, n_tok, n_expert, ne11, !has_y_into, stream);
    } else {
        ai4_u2_512_moe::launch_decode_id<ai4k::LAY_AIT2_U2_512>(
            W, xq, xs, y_out, M, K, src0->nb[2], ids_ptr, ids->nb[0], ids->nb[1],
            n_used, n_tok, n_expert, ne11, !has_y_into, stream);
    }
    return true;
}

void ggml_cuda_ai4_u2_512_mm_id(
        ggml_type type,
        const uint8_t * W, const int8_t * q, const float * s, float * Y,
        int M, int K, int bn, const ai4k::idmap & idm, int max_tiles,
        cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_AIT2_U2_512:
            ai4_u2_512_moe::dispatch_mm_id_lay<ai4k::LAY_AIT2_U2_512>(W, q, s, Y, M, K, bn, idm, max_tiles, stream);
            break;
        case GGML_TYPE_AIT3_U2_512:
            ai4_u2_512_moe::dispatch_mm_id_lay<ai4k::LAY_AIT3_U2_512>(W, q, s, Y, M, K, bn, idm, max_tiles, stream);
            break;
        case GGML_TYPE_AIT4_U2_512:
            ai4_u2_512_moe::dispatch_mm_id_lay<ai4k::LAY_AIT4_U2_512>(W, q, s, Y, M, K, bn, idm, max_tiles, stream);
            break;
        default:
            GGML_ABORT("ggml_cuda_ai4_u2_512_mm_id: unsupported type %s", ggml_type_name(type));
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
