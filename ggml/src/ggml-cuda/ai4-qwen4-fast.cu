// [Q4_AI4_FAST] SM 8.6 (RTX 3090 / 3090 Ti) native AmpInt+ fast decode for 512-K row-scale
// layouts (AIT4_U2_512, AIT3_U2_512, AIT2_U2_512) at decode/verify widths N = 1..8.
//
// Each 512-K weight block holds one 32-byte fp16 scale header d[16] followed by 4 x 128-K chunks.
// With WARPS = 4, warp w in 0..3 maps 1:1 onto chunk w of every block (zero division/modulo),
// streams payloads via a 2-stage cp.async.ca.16 warp ring with hoisted SMEM word pointers, and
// accumulates in exact ascending warp order (100% bit-exact to ai4k::launch_mmv).
//
// Switch: GGML_CUDA_Q4_AI4_FAST=1 (default OFF).

#include "ai4-qwen4-fast.cuh"
#include "l2-hints.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_q4_ai4_fast_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_AI4_FAST");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ai4_qwen4_fast_try(
        ggml_backend_cuda_context &, ggml_type, const uint8_t *, const int8_t *,
        const float *, float *, int, int, int, int) {
    return false;
}

#else

namespace ai4_q4_fast {

using rq4::cp_async16;
using rq4::cp_async_commit;
using rq4::cp_async_wait;
using rq4::mma_s8;
using rq4::magic_i2f;

template <uint32_t MULT>
static __device__ __forceinline__ uint32_t lv1_u(const uint32_t s) {
    return ai4k::dp4a_u32(s * MULT, 0x40404040u, 128u - 32768u);
}

static __device__ __forceinline__ uint32_t pack4_b1(
        const uint32_t r0, const uint32_t r1, const uint32_t r2, const uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

template <uint32_t MULT>
static __device__ __forceinline__ void levels8_k4(const uint32_t w, const uint32_t wp, uint32_t & lo, uint32_t & hi) {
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

template <int LAY>
constexpr __host__ __device__ bool lay_use_perm() {
    return LAY == ai4k::LAY_AIT4_U2_512 || LAY == ai4k::LAY_AIT2_U2_512;
}

template <int LAY>
constexpr __host__ __device__ int stage_bytes() {
    return ai4k::ch_bytes<LAY>() + 64;
}

template <int LAY, int RING_ST>
constexpr __host__ __device__ int smem_bytes_u2_512() {
    constexpr int ring_b = 4 * RING_ST * stage_bytes<LAY>();
    constexpr int red_b  = 3 * 4 * 32 * 4; // 1,536 B
    return ring_b > red_b ? ring_b : red_b;
}

template <int LAY, int KT, int MINB>
static __global__ void __launch_bounds__(128, MINB) k_ai4_q4_u2_512_decode(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy, int M, int N, int Kr) {
    static_assert(LAY == ai4k::LAY_AIT4_U2_512 || LAY == ai4k::LAY_AIT3_U2_512 || LAY == ai4k::LAY_AIT2_U2_512,
                  "512-K row-scale layout required");
    constexpr int  WARPS   = 4;
    constexpr int  KR      = ai4k::lay_rate<LAY>();
    constexpr bool PERM    = lay_use_perm<LAY>();
    constexpr int  CHB     = ai4k::ch_bytes<LAY>();
    constexpr int  V2B     = ai4k::v2_block_bytes<LAY>();
    constexpr int  ST      = stage_bytes<LAY>();
    constexpr int  CHP     = CHB / 16;
    constexpr int  TW      = 4 * KR;
    constexpr int  RING_ST = (KT == 512) ? 1 : 2;

    extern __shared__ __align__(16) uint8_t smem[];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int slab = (int) blockIdx.x;

    const bool has_n  = (g < N);
    const int  xrow_g = has_n ? g : 0;
    const int  sn     = lane - 8;
    const bool s_live = (lane >= 8 && lane < 16 && sn < N);
    const int  xrow_s = s_live ? sn : 0;

    const int K   = KT > 0 ? KT : Kr;
    const int nmy = (KT > 0) ? (KT / 512) : (K / 512);
    const int xsn = K >> 8; // K % 512 == 0 -> H256 (xsh == 1)

    const uint8_t * blk_cur = W + (int64_t) slab * ai4k::slab_bytes_l<LAY>(K);
    const int8_t  * xr_cur  = Xq + (int64_t) xrow_g * K + (int64_t) warp * 128 +
                              (PERM ? (64 * (t & 1) + 4 * (t >> 1)) : (t * 32));
    const float   * xsr     = Xs + (int64_t) xrow_s * xsn;
    uint8_t * ring          = smem + warp * RING_ST * ST;

    // Hoisted SMEM word base pointers (ZERO per-j IMADs inside inner loop).
    const uint32_t * tl0 = (const uint32_t *) ring + (PERM ? (t * TW) : ((t >> 1) * TW));
    const ai4k::k5win wa = (KR == 4) ? ai4k::k5win{g, (g + 15) & 15, 0}
                         : (KR == 2) ? ai4k::kr_win<2>(g, 1)
                                     : ai4k::kr_win<3>(g, t & 1);
    const ai4k::k5win wb = (KR == 4) ? ai4k::k5win{g + 8, g + 7, 0}
                         : (KR == 2) ? ai4k::kr_win<2>(g + 8, 1)
                                     : ai4k::kr_win<3>(g + 8, t & 1);
    const uint32_t * pa0_s0 = tl0 + wa.w0;
    const uint32_t * pa1_s0 = tl0 + wa.w1;
    const uint32_t * pb0_s0 = tl0 + wb.w0;
    const uint32_t * pb1_s0 = tl0 + wb.w1;

    auto load_block = [&](const uint8_t * bptr, int b_idx, int slot) {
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
        const int  xs_idx = (b_idx << 1) + (warp >> 1); // (4*b_idx + warp) >> 1
        const void * src  = is_wsc ? (const void *) (bptr + lane * 4)
                                   : (s_live ? (const void *) (xsr + xs_idx) : (const void *) Xs);
        ai4k::cp_async4_guard(st + CHB + lane * 4, src, is_wsc || s_live, is_wsc || is_xsc);
    };

    auto ldx = [&](const int8_t * xp, uint32_t (&xv)[8]) {
        if (has_n) {
            if constexpr (PERM) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xv[j]     = __ldg((const uint32_t *) (xp + 8 * j));
                    xv[4 + j] = __ldg((const uint32_t *) (xp + 32 + 8 * j));
                }
            } else {
                const uint4 v0 = __ldg((const uint4 *) xp);
                const uint4 v1 = __ldg((const uint4 *) xp + 1);
                xv[0] = v0.x; xv[1] = v0.y; xv[2] = v0.z; xv[3] = v0.w;
                xv[4] = v1.x; xv[5] = v1.y; xv[6] = v1.z; xv[7] = v1.w;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                xv[j] = 0u;
            }
        }
    };

    // Prologue: prefill first block weights + activations.
    uint32_t xa[8], xb[8];
    load_block(blk_cur, 0, 0);
    cp_async_commit();
    ldx(xr_cur, xa);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto body = [&](int b, int slot, uint32_t (&xcur)[8], uint32_t (&xnxt)[8]) {
        cp_async_wait<0>();
        __syncwarp();
        if constexpr (RING_ST > 1) {
            if (b + 1 < nmy) {
                load_block(blk_cur + V2B, b + 1, slot ^ 1);
            }
            cp_async_commit();
            if (b + 1 < nmy) {
                ldx(xr_cur + 512, xnxt);
            }
            blk_cur += V2B;
            xr_cur  += 512;
        }

        const uint8_t * st   = ring + slot * ST;
        const int       soff = slot * (ST / 4);
        const half    * sdw  = (const half *)  (st + CHB);
        const float   * sdx  = (const float *) (st + CHB + 32);
        const float d0  = __half2float(sdw[g]);
        const float d1  = __half2float(sdw[g + 8]);
        const float dx0 = sdx[2 * t];
        const float dx1 = sdx[2 * t + 1];

        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int joff = soff + 4 * j * TW;
            uint32_t a[4];
            uint32_t b0, b1;
            if constexpr (LAY == ai4k::LAY_AIT4_U2_512) {
                levels8_k4<ai4k::lay_mul<LAY>()>(pa0_s0[joff], pa1_s0[joff], a[0], a[2]);
                levels8_k4<ai4k::lay_mul<LAY>()>(pb0_s0[joff], pb1_s0[joff], a[1], a[3]);
                b0 = xcur[j]; b1 = xcur[4 + j];
            } else if constexpr (LAY == ai4k::LAY_AIT2_U2_512) {
                ai4k::levels8_k2<ai4k::lay_mul<LAY>()>(__funnelshift_l(pa1_s0[joff], pa0_s0[joff], wa.sh), a[0], a[2]);
                ai4k::levels8_k2<ai4k::lay_mul<LAY>()>(__funnelshift_l(pb1_s0[joff], pb0_s0[joff], wb.sh), a[1], a[3]);
                b0 = xcur[j]; b1 = xcur[4 + j];
            } else {
                const int boff = joff + 2 * TW;
                a[0] = ai4k::levels4_kr<3, ai4k::lay_mul<LAY>()>(__funnelshift_l(pa1_s0[joff], pa0_s0[joff], wa.sh));
                a[1] = ai4k::levels4_kr<3, ai4k::lay_mul<LAY>()>(__funnelshift_l(pb1_s0[joff], pb0_s0[joff], wb.sh));
                a[2] = ai4k::levels4_kr<3, ai4k::lay_mul<LAY>()>(__funnelshift_l(pa1_s0[boff], pa0_s0[boff], wa.sh));
                a[3] = ai4k::levels4_kr<3, ai4k::lay_mul<LAY>()>(__funnelshift_l(pb1_s0[boff], pb0_s0[boff], wb.sh));
                b0 = xcur[2 * j]; b1 = xcur[2 * j + 1];
            }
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

    if constexpr (RING_ST == 1) {
        body(0, 0, xa, xb);
    } else {
#pragma unroll 1
        for (int b0 = 0; b0 < nmy; b0 += 2) {
            if (b0 < nmy)     body(b0,     0, xa, xb);
            if (b0 + 1 < nmy) body(b0 + 1, 1, xb, xa);
        }
        cp_async_wait<0>();
    }

    __syncthreads();
    float * red = (float *) smem;
    const int c_out = 2 * t;
    if (warp > 0 && c_out < N) {
        red[((warp - 1) * 4 + 0) * 32 + lane] = acc[0];
        red[((warp - 1) * 4 + 2) * 32 + lane] = acc[2];
        if (c_out + 1 < N) {
            red[((warp - 1) * 4 + 1) * 32 + lane] = acc[1];
            red[((warp - 1) * 4 + 3) * 32 + lane] = acc[3];
        }
    }
    __syncthreads();
    if (warp == 0 && c_out < N) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
            acc[0] += red[(w * 4 + 0) * 32 + lane];
            acc[2] += red[(w * 4 + 2) * 32 + lane];
            if (c_out + 1 < N) {
                acc[1] += red[(w * 4 + 1) * 32 + lane];
                acc[3] += red[(w * 4 + 3) * 32 + lane];
            }
        }
        const int r = slab * 16 + g;
        Y[(int64_t) c_out * ldy + r]     = acc[0];
        Y[(int64_t) c_out * ldy + r + 8] = acc[2];
        if (c_out + 1 < N) {
            Y[(int64_t) (c_out + 1) * ldy + r]     = acc[1];
            Y[(int64_t) (c_out + 1) * ldy + r + 8] = acc[3];
        }
    }
    (void) M;
}

template <int LAY, int KT, int MINB>
static void launch_u2_512(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int M, int N, int K, cudaStream_t stream) {
    constexpr int RING_ST = (KT == 512) ? 1 : 2;
    constexpr int smem    = smem_bytes_u2_512<LAY, RING_ST>();
    const dim3 grid(M / 16, 1, 1);
    k_ai4_q4_u2_512_decode<LAY, KT, MINB><<<grid, 128, smem, stream>>>(W, Xq, Xs, Y, M, M, N, K);
}

template <int LAY>
static void dispatch_u2_512_kt(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int M, int N, int K, cudaStream_t stream) {
    switch (K) {
        case  512: launch_u2_512<LAY,  512, 8>(W, Xq, Xs, Y, M, N, K, stream); return;
        case 1024: launch_u2_512<LAY, 1024, 6>(W, Xq, Xs, Y, M, N, K, stream); return;
        case 2048: launch_u2_512<LAY, 2048, 6>(W, Xq, Xs, Y, M, N, K, stream); return;
        case 4096: launch_u2_512<LAY, 4096, 6>(W, Xq, Xs, Y, M, N, K, stream); return;
        default:   launch_u2_512<LAY,    0, 6>(W, Xq, Xs, Y, M, N, K, stream); return;
    }
}

} // namespace ai4_q4_fast

bool ggml_cuda_ai4_qwen4_fast_try(
        ggml_backend_cuda_context & ctx,
        ggml_type t,
        const uint8_t * W,
        const int8_t  * xq,
        const float   * xs,
        float         * y_out,
        int M, int N, int K,
        int xsh) {
    if (!ggml_cuda_q4_ai4_fast_enabled()) {
        return false;
    }
    if (N < 1 || N > 8 || M <= 0 || (M % 16) != 0 || K <= 0 || (K % 512) != 0 || xsh != 1 ||
            (((uintptr_t) W) & 15u) != 0u || (((uintptr_t) xq) & 15u) != 0u) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (t != GGML_TYPE_AIT4_U2_512 && t != GGML_TYPE_AIT3_U2_512 && t != GGML_TYPE_AIT2_U2_512) {
        return false;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q4_AI4_FAST] engaged (type=%s, M=%d, N=%d, K=%d)\n",
                      ggml_type_name(t), M, N, K);
    }

    cudaStream_t stream = ctx.stream();
    switch (t) {
        case GGML_TYPE_AIT4_U2_512: ai4_q4_fast::dispatch_u2_512_kt<ai4k::LAY_AIT4_U2_512>(W, xq, xs, y_out, M, N, K, stream); break;
        case GGML_TYPE_AIT3_U2_512: ai4_q4_fast::dispatch_u2_512_kt<ai4k::LAY_AIT3_U2_512>(W, xq, xs, y_out, M, N, K, stream); break;
        case GGML_TYPE_AIT2_U2_512: ai4_q4_fast::dispatch_u2_512_kt<ai4k::LAY_AIT2_U2_512>(W, xq, xs, y_out, M, N, K, stream); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_l2_count(GGML_CUDA_L2S_DECODE_FAST, N);
    return true;
}

#endif
