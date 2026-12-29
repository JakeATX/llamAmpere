// =================================================================================================
// Fast 2-tile N=9..16 IMMA kernels for GGML_TYPE_AIT4V_U2_512 (F_BITS=2) and
// GGML_TYPE_AIT5V_U2_512 (F_BITS=3) on NVIDIA Ampere (SM >= 8.0).
//
// Why this is much faster than the previous N=9..16 path:
//   - Hoists both uint4 Xq N-tile loads ahead of cp.async.wait_group<0>() so activation loads
//     overlap global weight streaming.
//   - Decodes each 16x512 weight block once and feeds both mma.sync.aligned.m16n8k32.u8.s8.s32
//     N-tiles in registers with zero register spills (0 B stack, 0 B local).
//   - Wave- & L1-aware occupancy selection:
//       * AIT4V: __launch_bounds__(128, 4) -> 79 regs, 6 CTAs/SM, 58% SMEM carveout
//         (keeps 64 KiB L1 cache instead of jumping to 100 KiB SMEM / 28 KiB L1 at 7 CTAs/SM).
//       * AIT5V: __launch_bounds__(128, 5) when n_slabs > 5*n_sms -> 75 regs, 6 CTAs/SM
//         (eliminates the 6-CTA Wave-2 tail at M=6656 on 82-SM cards: 416 vs 5*82=410).
//         __launch_bounds__(128, 4) when n_slabs <= 5*n_sms -> 84 regs, 5 CTAs/SM,
//         58% SMEM carveout (keeps 64 KiB L1 cache on smaller matrices like M=4096).
//   - Zero-risk scope: N <= 8 and N > 16 are untouched.
//   - Kill switch: GGML_CUDA_AIT45_N16_2TILE=0 (respects LLAMA_DEFAULTS=legacy).
// =================================================================================================

#include "ait45-n16-2tile.cuh"
#include "ggml-ait5v.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_ait45_n16_2tile_enabled() {
    static const bool on = []() {
        const char * v = std::getenv("GGML_CUDA_AIT45_N16_2TILE");
        if (v != nullptr && v[0] != '\0') {
            return std::atoi(v) != 0;
        }
        const char * d = std::getenv("LLAMA_DEFAULTS");
        return !(d != nullptr && std::strcmp(d, "legacy") == 0);
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_ait45_n16_2tile_launch(
        int, const uint8_t *, float *, int64_t, int64_t, int64_t, int64_t,
        const int8_t *, const float *, const float *, cudaStream_t) {
    GGML_ABORT("ait45-n16-2tile CUDA kernels require NVIDIA SM >= 8.0");
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"

namespace ait45_n16 {

using namespace ait5v_kern;

template <int F_BITS>
static __host__ __device__ constexpr int blk_bytes() {
    return F_BITS == 2 ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES; // 4128 or 5152
}

template <int F_BITS>
static __host__ __device__ constexpr int fw_row_words() {
    return F_BITS == 2 ? AIT4V_FINE_ROW_WORDS : AIT5V_FINE_ROW_WORDS; // 32 or 48
}

template <int F_BITS>
static __host__ __device__ constexpr int smem_fw_row() {
    return fw_row_words<F_BITS>() + 4; // 36 or 52 (bank-conflict-free)
}

template <int F_BITS>
static __host__ __device__ constexpr int smem_blk_b() {
    return FW_OFF + AIT5V_SLAB_ROWS * smem_fw_row<F_BITS>() * 4; // 4384 or 5408
}

template <int F_BITS>
static __host__ __device__ constexpr float neg_centre() {
    return F_BITS == 2 ? -AIT4V_CENTRE : -AIT5V_CENTRE; // -114.0f or -118.0f
}

template <int F_BITS>
static __host__ __device__ constexpr int smem_fw_word_t(int row, int w) {
    return FW_OFF / 4 + row * smem_fw_row<F_BITS>() + w;
}

static __host__ __device__ constexpr int smem_cw_chunk_off(int i) {
    return smem_cw_word(i >> 3, (i & 7) << 2) * 4;
}

template <int F_BITS>
static __host__ __device__ constexpr int smem_fw_chunk_off(int i) {
    if constexpr (F_BITS == 2) {
        return smem_fw_word_t<2>(i >> 3, (i & 7) << 2) * 4;
    } else {
        return smem_fw_word_t<3>(i / 12, (i % 12) << 2) * 4;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <int F_BITS>
static __device__ __forceinline__ void stage_blk_n16(uint32_t sm, const uint8_t * src, int tid, uint64_t pol) {
    cp_async_cg16_ef(sm + (uint32_t) smem_cw_chunk_off(tid), src + CW_OFF + tid * 16, pol);
    cp_async_cg16_ef(sm + (uint32_t) smem_fw_chunk_off<F_BITS>(tid), src + FW_OFF + tid * 16, pol);
    if constexpr (F_BITS == 3) {
        if (tid < 64) {
            cp_async_cg16_ef(sm + (uint32_t) smem_fw_chunk_off<3>(128 + tid), src + FW_OFF + 2048 + tid * 16, pol);
        }
    }
    if (tid < CW_OFF / 16) {
        cp_async_cg16_ef(sm + (uint32_t) (tid * 16), src + tid * 16, pol);
    }
}

static __device__ __forceinline__ uint32_t decode_step_4v(
        int m, uint32_t wp, uint32_t w0, uint32_t w1, uint32_t p0, uint32_t p1) {
    const int ph = m & 3;
    const uint32_t k0 = ph == 0 ? AIT5V_K0_0 : ph == 1 ? AIT5V_K0_1 : ph == 2 ? AIT5V_K0_2 : AIT5V_K0_3;
    const uint32_t k1 = ph == 0 ? AIT5V_K1_0 : ph == 1 ? AIT5V_K1_1 : ph == 2 ? AIT5V_K1_2 : AIT5V_K1_3;
    const uint32_t st = ptx_prmt(m < 4 ? wp : w0, m < 4 ? w0 : w1, 0x1234u + 0x1111u * (uint32_t) ph);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    const uint32_t fine = (((m < 4 ? p0 : p1) >> (ph << 1)) & 0x03030303u) << 4;
    return (qa + qb) * 3u + fine;
}

static __device__ __forceinline__ uint32_t decode_step_5v(
        int m, uint32_t wp, uint32_t w0, uint32_t w1, uint32_t p0, uint32_t p1, uint32_t p2) {
    const int ph = m & 3;
    const uint32_t k0 = ph == 0 ? AIT5V_K0_0 : ph == 1 ? AIT5V_K0_1 : ph == 2 ? AIT5V_K0_2 : AIT5V_K0_3;
    const uint32_t k1 = ph == 0 ? AIT5V_K1_0 : ph == 1 ? AIT5V_K1_1 : ph == 2 ? AIT5V_K1_2 : AIT5V_K1_3;
    const uint32_t st = ptx_prmt(m < 4 ? wp : w0, m < 4 ? w0 : w1, 0x1234u + 0x1111u * (uint32_t) ph);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    const uint32_t lo_w = (m < 4) ? p0 : p1;
    const uint32_t fine = (((lo_w >> (ph << 1)) & 0x03030303u) << 3) | (((p2 >> m) & 0x01010101u) << 5);
    return (qa + qb) * 3u + fine;
}

#endif // __CUDA_ARCH__ >= 800

template <int F_BITS, int MIN_CTAS>
static __global__ void __launch_bounds__(128, MIN_CTAS) k_ait45_n16_2tile(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = 2;
    constexpr int BLK_B  = blk_bytes<F_BITS>();
    constexpr int SMEM_B = smem_blk_b<F_BITS>();
    constexpr int FW_ROW = smem_fw_row<F_BITS>();
    constexpr int CW_HI  = 8 * AIT5V_COARSE_ROW_WORDS;
    constexpr int FW_HI  = 8 * FW_ROW;
    constexpr float neg_c = neg_centre<F_BITS>();
    static_assert(2 * SMEM_B >= 3 * 16 * NTILES * 8 * (int) sizeof(float), "s_ring must hold reduction scratch");

    const int slab = blockIdx.x;
    if (slab * 16 >= M) {
        return;
    }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_blk  = K >> 9;
    const int n_h256 = K >> 8;
    const int64_t slab_bytes = (int64_t) n_blk * BLK_B;

    __shared__ __align__(16) uint8_t s_ring[2][SMEM_B];

    const int gq    = warp * 4 + t;
    const int o_cwp = smem_cw_word(g, (gq * 2 - 1) & 31);
    const int o_cw  = smem_cw_word(g, gq * 2);
    const int o_fw  = smem_fw_word_t<F_BITS>(g, gq * (F_BITS == 2 ? 2 : 3));
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
        stage_blk_n16<F_BITS>((uint32_t) __cvta_generic_to_shared(s_ring[buf]),
                              W + (int64_t) slab * slab_bytes + (int64_t) blk * BLK_B, tid, pol);
    };

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int h256 = warp >> 1;
    const int sub  = warp & 1;

    int buf = 0;
    if (n_blk > 0) {
        stage(0, 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        uint4 xlo[NTILES], xhi[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt * 8 + g;
            xlo[nt] = make_uint4(0u, 0u, 0u, 0u);
            xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
            if (tok < N) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok * K + blk * 512 + gq * 32);
                xlo[nt] = __ldg(xp);
                xhi[nt] = __ldg(xp + 1);
            }
        }

        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage(buf ^ 1, blk + 1);
            cp_async_commit();
        }

        const uint8_t  * cur = s_ring[buf];
        const uint32_t * img = reinterpret_cast<const uint32_t *>(cur);
        const __half   * sd  = reinterpret_cast<const __half *>(cur + SC_OFF);
        const float d_lo = __half2float(sd[g]);
        const float d_hi = __half2float(sd[g + 8]);

        const uint32_t wp0 = img[o_cwp];
        const uint32_t wp1 = img[o_cwp + CW_HI];
        const uint2    w0  = *reinterpret_cast<const uint2 *>(img + o_cw);
        const uint2    w1  = *reinterpret_cast<const uint2 *>(img + o_cw + CW_HI);
        uint32_t p00, p01, p02, p10, p11, p12;
        if constexpr (F_BITS == 2) {
            const uint2 pp0 = *reinterpret_cast<const uint2 *>(img + o_fw);
            const uint2 pp1 = *reinterpret_cast<const uint2 *>(img + o_fw + FW_HI);
            p00 = pp0.x; p01 = pp0.y; p02 = 0u;
            p10 = pp1.x; p11 = pp1.y; p12 = 0u;
        } else {
            p00 = img[o_fw + 0];         p01 = img[o_fw + 1];         p02 = img[o_fw + 2];
            p10 = img[o_fw + FW_HI + 0]; p11 = img[o_fw + FW_HI + 1]; p12 = img[o_fw + FW_HI + 2];
        }

        int c_int[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            c_int[nt][0] = 0; c_int[nt][1] = 0; c_int[nt][2] = 0; c_int[nt][3] = 0;
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a[4];
            if constexpr (F_BITS == 2) {
                a[0] = decode_step_4v(2 * j,     wp0, w0.x, w0.y, p00, p01);
                a[1] = decode_step_4v(2 * j,     wp1, w1.x, w1.y, p10, p11);
                a[2] = decode_step_4v(2 * j + 1, wp0, w0.x, w0.y, p00, p01);
                a[3] = decode_step_4v(2 * j + 1, wp1, w1.x, w1.y, p10, p11);
            } else {
                a[0] = decode_step_5v(2 * j,     wp0, w0.x, w0.y, p00, p01, p02);
                a[1] = decode_step_5v(2 * j,     wp1, w1.x, w1.y, p10, p11, p12);
                a[2] = decode_step_5v(2 * j + 1, wp0, w0.x, w0.y, p00, p01, p02);
                a[3] = decode_step_5v(2 * j + 1, wp1, w1.x, w1.y, p10, p11, p12);
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const uint4 & xv = (j < 2) ? xlo[nt] : xhi[nt];
                mma_m16n8k32<true>(c_int[nt], a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
            }
        }

        const int h_idx = blk * 2 + h256;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h_idx);
                const float c0  = (sub == 0) ? (__ldg(Xs + (int64_t) col0 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][0] = fmaf(d_lo, fmaf((float) c_int[nt][0], xd0, c0), acc[nt][0]);
                acc[nt][2] = fmaf(d_hi, fmaf((float) c_int[nt][2], xd0, c0), acc[nt][2]);
            }
            if (col1 < N) {
                const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h_idx);
                const float c1  = (sub == 0) ? (__ldg(Xs + (int64_t) col1 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][1] = fmaf(d_lo, fmaf((float) c_int[nt][1], xd1, c1), acc[nt][1]);
                acc[nt][3] = fmaf(d_hi, fmaf((float) c_int[nt][3], xd1, c1), acc[nt][3]);
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    constexpr int LD_RED = NTILES * 8;
    float * s_red = reinterpret_cast<float *>(s_ring);
    if (warp > 0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            s_red[((warp - 1) * 16 + g) * LD_RED + c0 + 0]     = acc[nt][0];
            s_red[((warp - 1) * 16 + g) * LD_RED + c0 + 1]     = acc[nt][1];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0 + 0] = acc[nt][2];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                const float s0 = acc[nt][0] + s_red[g * LD_RED + col0] + s_red[(16 + g) * LD_RED + col0] + s_red[(32 + g) * LD_RED + col0];
                const float s2 = acc[nt][2] + s_red[(g + 8) * LD_RED + col0] + s_red[(16 + g + 8) * LD_RED + col0] + s_red[(32 + g + 8) * LD_RED + col0];
                Y[(int64_t) col0 * ldy + slab * 16 + g]     = s0;
                Y[(int64_t) col0 * ldy + slab * 16 + g + 8] = s2;
            }
            if (col1 < N) {
                const float s1 = acc[nt][1] + s_red[g * LD_RED + col1] + s_red[(16 + g) * LD_RED + col1] + s_red[(32 + g) * LD_RED + col1];
                const float s3 = acc[nt][3] + s_red[(g + 8) * LD_RED + col1] + s_red[(16 + g + 8) * LD_RED + col1] + s_red[(32 + g + 8) * LD_RED + col1];
                Y[(int64_t) col1 * ldy + slab * 16 + g]     = s1;
                Y[(int64_t) col1 * ldy + slab * 16 + g + 8] = s3;
            }
        }
    }
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
#endif
}

static int get_sm_count() {
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES];
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return 82;
    }
    int n = cached[dev].load(std::memory_order_relaxed);
    if (n <= 0) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && val > 0) {
            n = val;
        } else {
            n = 82;
        }
        cached[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

} // namespace ait45_n16

void ggml_cuda_ait45_n16_2tile_launch(
        int f_bits,
        const uint8_t * W,
        float * Y,
        int64_t ldy,
        int64_t M,
        int64_t N,
        int64_t K,
        const int8_t * Xq,
        const float * Xd,
        const float * Xs,
        cudaStream_t stream) {
    using namespace ait45_n16;
    GGML_ASSERT((f_bits == 2 || f_bits == 3) && N >= 9 && N <= 16 && M > 0 && (M % 16) == 0 && K > 0 && (K % 512) == 0);
    const int n_slabs = (int) (M / 16);
    if (f_bits == 2) {
        static std::atomic<uint32_t> c_4v{0};
        set_l1_preserving_carveout(k_ait45_n16_2tile<2, 4>, 128, c_4v);
        k_ait45_n16_2tile<2, 4><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
    } else {
        const int n_sms = get_sm_count();
        if (n_slabs > 5 * n_sms) {
            static std::atomic<uint32_t> c_5v_m5{0};
            set_l1_preserving_carveout(k_ait45_n16_2tile<3, 5>, 128, c_5v_m5);
            k_ait45_n16_2tile<3, 5><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        } else {
            static std::atomic<uint32_t> c_5v_m4{0};
            set_l1_preserving_carveout(k_ait45_n16_2tile<3, 4>, 128, c_5v_m4);
            k_ait45_n16_2tile<3, 4><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // NVIDIA CUDA
