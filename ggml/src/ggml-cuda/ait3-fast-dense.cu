// Fast dense decode/verify kernels for GGML_TYPE_AIT3_U2_512 (3.03125 bpw) on NVIDIA Ampere+.
//
// Each 16x512 weight block is 3104 bytes: [32 B fp16 row scales d[16]] followed by
// four 768 B chunks (16 tiles x 48 B per chunk, 12 uint32_t words per tail-biting tile).
//
// Design:
//   - All 4 warps collaboratively load each 3104 B block once via a 2-stage cp.async.cg.16
//     shared-memory ring, eliminating 4x redundant scale header fetches per 512-K block.
//   - N == 1 uses pure __dp4a with two coalesced uint4 activation loads per half-row
//     (even tiles then odd tiles to keep live register pressure low) and exact float-bias
//     int-to-float conversion.
//   - N = 2..8 uses m16n8k32.s32.s8.s8.s32 with a relaxed launch bound (4 blocks/SM) so
//     the compiler can pipeline tile loads, 3-bit state decode, and tensor-core ops.
//
// GGML_CUDA_AIT3_FAST_DENSE=1 turns it on (off by default).

#include "ait3-fast-dense.cuh"

#include <cstdlib>
#include <cstring>

bool ggml_cuda_ait3_fast_dense_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_AIT3_FAST_DENSE");
        if (e == nullptr || e[0] == '\0') {
            return false; // off until measured in 1.0
        }
        return std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 &&
               std::strcmp(e, "false") != 0 &&
               std::strcmp(e, "no") != 0;
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ait3_fast_dense_try(
        ggml_backend_cuda_context &, ggml_type, const uint8_t *, const int8_t *,
        const float *, float *, int, int, int, int) {
    return false;
}

#else

namespace ait3_fast_dense {

static constexpr int LAY     = ai4k::LAY_AIT3_U2_512;
static constexpr int BLK_B   = ai4k::v2_block_bytes<LAY>(); // 3104 B
static constexpr int CH_B    = ai4k::ch_bytes<LAY>();       // 768 B
static constexpr int U_SC    = ai4k::U_SC;                  // 32 B
static constexpr int STAGE_B = BLK_B + 16;                  // 3120 B (16 B aligned)
static constexpr uint32_t MULT = ai4k::lay_mul<LAY>();      // 0x87D8D12Du

static_assert(BLK_B == 3104 && CH_B == 768 && U_SC == 32, "unexpected AIT3_U2_512 block geometry");
static_assert(BLK_B == 194 * 16, "block bytes must be an exact multiple of 16");

static __device__ __forceinline__ uint32_t ait3_lv1(uint32_t s) {
    return ai4k::dp4a_u32(s * MULT, 0x40404040u, 128u - 32768u);
}

static __device__ __forceinline__ uint32_t ait3_levels4(uint32_t f) {
    const uint32_t r0 = ait3_lv1((f >> 9) & 0xFFFFu);
    const uint32_t r1 = ait3_lv1((f >> 6) & 0xFFFFu);
    const uint32_t r2 = ait3_lv1((f >> 3) & 0xFFFFu);
    const uint32_t r3 = ait3_lv1( f       & 0xFFFFu);
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

static __device__ __forceinline__ void stage_block_128(
        uint8_t * dst, const uint8_t * src, int tid) {
    // 3104 B = 194 x 16 B chunks: 128 threads load chunks [0..127], threads [0..65] load [128..193].
    rq4::cp_async16(dst + tid * 16, src + tid * 16, true);
    if (tid < 66) {
        rq4::cp_async16(dst + 2048 + tid * 16, src + 2048 + tid * 16, true);
    }
}

static __global__ void __launch_bounds__(128, 6) k_ait3_fast_n1_dp4a(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int M,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[2 * STAGE_B];
    __shared__ float red[4][16];

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int r     = lane & 15;
    const int hh    = lane >> 4;
    const int slab  = blockIdx.x;
    const int n_blk = K / 512;
    const uint8_t * ws = W + (int64_t) slab * n_blk * BLK_B;

    const ai4k::k5win win = ai4k::kr_win<3>(r, hh);
    const uint4 * xbase = reinterpret_cast<const uint4 *>(Xq + hh * 32);

    if (n_blk > 0) {
        stage_block_128(smem, ws, tid);
    }
    rq4::cp_async_commit();

    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        rq4::cp_async_wait<0>();
        __syncthreads();
        if (b + 1 < n_blk) {
            stage_block_128(smem + ((b + 1) & 1) * STAGE_B, ws + (int64_t) (b + 1) * BLK_B, tid);
        }
        rq4::cp_async_commit();

        const uint8_t * st = smem + (b & 1) * STAGE_B;
        const float dr = __half2float(reinterpret_cast<const half *>(st)[r]);
        const float dx = __ldg(Xs + b * 2 + (warp >> 1));
        const float d  = dr * dx;

        const uint32_t * tw = reinterpret_cast<const uint32_t *>(st + U_SC + warp * CH_B);
        const uint32_t * p0 = tw + win.w0;
        const uint32_t * p1 = tw + win.w1;
        const uint4 * xp = xbase + (b * 4 + warp) * 8;

        int32_t isum = 0;
        // Even tiles (ti = 0: 0,2,4,6,8,10,12,14) occupy bytes [hh*32 .. hh*32+32).
        {
            const uint4 e0 = __ldg(xp + 0);
            const uint4 e1 = __ldg(xp + 1);
            const uint32_t ex[8] = { e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t f = __funnelshift_l(p1[k * 24], p0[k * 24], win.sh);
                isum = __dp4a((int) ait3_levels4(f), (int) ex[k], isum);
            }
        }
        // Odd tiles (ti = 1: 1,3,5,7,9,11,13,15) occupy bytes [64+hh*32 .. 64+hh*32+32).
        {
            const uint4 o0 = __ldg(xp + 4);
            const uint4 o1 = __ldg(xp + 5);
            const uint32_t ox[8] = { o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t f = __funnelshift_l(p1[(2 * k + 1) * 12], p0[(2 * k + 1) * 12], win.sh);
                isum = __dp4a((int) ait3_levels4(f), (int) ox[k], isum);
            }
        }
        acc = fmaf(rq4::magic_i2f(isum), d, acc);
    }
    rq4::cp_async_wait<0>();

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (hh == 0) {
        red[warp][r] = acc;
    }
    __syncthreads();
    if (warp == 0 && hh == 0) {
        Y[slab * 16 + r] = red[0][r] + red[1][r] + red[2][r] + red[3][r];
    }
    (void) M;
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) M; (void) K;
#endif
}

static __global__ void __launch_bounds__(128, 4) k_ait3_fast_n8_mma(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int M,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[2 * STAGE_B];
    __shared__ float red[3][4][32];

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int slab  = blockIdx.x;
    const int n_blk = K / 512;
    const int xsn   = K >> 8;
    const uint8_t * ws = W + (int64_t) slab * n_blk * BLK_B;

    const ai4k::k5win wa = ai4k::kr_win<3>(g, t & 1);
    const ai4k::k5win wb = ai4k::kr_win<3>(g + 8, t & 1);
    const bool has_n = g < N;
    const int8_t * xr = Xq + (has_n ? (int64_t) g * K : 0) + t * 32;

    if (n_blk > 0) {
        stage_block_128(smem, ws, tid);
    }
    rq4::cp_async_commit();

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = 0; b < n_blk; ++b) {
        rq4::cp_async_wait<0>();
        __syncthreads();
        if (b + 1 < n_blk) {
            stage_block_128(smem + ((b + 1) & 1) * STAGE_B, ws + (int64_t) (b + 1) * BLK_B, tid);
        }
        rq4::cp_async_commit();

        const uint8_t * st = smem + (b & 1) * STAGE_B;
        const half * sdw = reinterpret_cast<const half *>(st);
        const float d0 = __half2float(sdw[g]);
        const float d1 = __half2float(sdw[g + 8]);
        const int kc = b * 4 + warp;
        const float dx0 = (2 * t < N)     ? __ldg(Xs + (int64_t) (2 * t) * xsn + (kc >> 1))     : 0.0f;
        const float dx1 = (2 * t + 1 < N) ? __ldg(Xs + (int64_t) (2 * t + 1) * xsn + (kc >> 1)) : 0.0f;

        const uint32_t * tw = reinterpret_cast<const uint32_t *>(st + U_SC + warp * CH_B);
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_n) {
            const uint4 * src = reinterpret_cast<const uint4 *>(xr + (int64_t) kc * 128);
            x0 = __ldg(src);
            x1 = __ldg(src + 1);
        }

        int p[4] = { 0, 0, 0, 0 };
        int q[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * ta = tw + (4 * j + (t >> 1)) * 12;
            const uint32_t * tb = ta + 24;
            uint32_t a[4];
            a[0] = ait3_levels4(__funnelshift_l(ta[wa.w1], ta[wa.w0], wa.sh));
            a[1] = ait3_levels4(__funnelshift_l(ta[wb.w1], ta[wb.w0], wb.sh));
            a[2] = ait3_levels4(__funnelshift_l(tb[wa.w1], tb[wa.w0], wa.sh));
            a[3] = ait3_levels4(__funnelshift_l(tb[wb.w1], tb[wb.w0], wb.sh));
            const uint4 & xv = (j < 2) ? x0 : x1;
            if (j < 2) {
                rq4::mma_s8(p, a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
            } else {
                rq4::mma_s8(q, a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
            }
        }
        acc[0] = fmaf(rq4::magic_i2f(p[0] + q[0]), d0 * dx0, acc[0]);
        acc[1] = fmaf(rq4::magic_i2f(p[1] + q[1]), d0 * dx1, acc[1]);
        acc[2] = fmaf(rq4::magic_i2f(p[2] + q[2]), d1 * dx0, acc[2]);
        acc[3] = fmaf(rq4::magic_i2f(p[3] + q[3]), d1 * dx1, acc[3]);
    }
    rq4::cp_async_wait<0>();

    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            red[warp - 1][i][lane] = acc[i];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 3; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] += red[w][i][lane];
            }
        }
        const int r = slab * 16 + g;
        const int c = 2 * t;
        if (c < N) {
            Y[(int64_t) c * M + r]     = acc[0];
            Y[(int64_t) c * M + r + 8] = acc[2];
        }
        if (c + 1 < N) {
            Y[(int64_t) (c + 1) * M + r]     = acc[1];
            Y[(int64_t) (c + 1) * M + r + 8] = acc[3];
        }
    }
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) M; (void) N; (void) K;
#endif
}

} // namespace ait3_fast_dense

bool ggml_cuda_ait3_fast_dense_try(
        ggml_backend_cuda_context & ctx,
        ggml_type t,
        const uint8_t * W,
        const int8_t  * xq,
        const float   * xs,
        float         * y_out,
        int M, int N, int K,
        int xsh) {
    if (!ggml_cuda_ait3_fast_dense_enabled()) {
        return false;
    }
    if (t != GGML_TYPE_AIT3_U2_512 || N < 1 || N > 8 ||
            M <= 0 || (M % 16) != 0 || K <= 0 || (K % 512) != 0 || xsh != 1 ||
            (((uintptr_t) W) & 15u) != 0u || (((uintptr_t) xq) & 15u) != 0u) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const dim3 grid(M / 16, 1, 1);
    const dim3 block(128, 1, 1);
    cudaStream_t stream = ctx.stream();
    if (N == 1) {
        ait3_fast_dense::k_ait3_fast_n1_dp4a<<<grid, block, 0, stream>>>(W, xq, xs, y_out, M, K);
    } else {
        ait3_fast_dense::k_ait3_fast_n8_mma<<<grid, block, 0, stream>>>(W, xq, xs, y_out, M, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif
