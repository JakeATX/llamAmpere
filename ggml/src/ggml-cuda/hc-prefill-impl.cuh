#pragma once

// Shared pieces of the hyper-connection prompt kernels: layout constants, tensor-core and cp.async helpers and the gated
// DSV4_HC_PRE epilogue. Used by hc-prefill-fast.cu (8-bit activations) and hc-prefill-q15.cu (15-bit activations).

#include "common.cuh"

#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace hcpf {

static constexpr int HC       = 4;
static constexpr int QK_SB    = 128;   // 4 x 32-element Q8_1 sub-blocks per superblock
static constexpr int BM_DOWN  = 64;    // 64 rows = half Q8SuperBlock -> 256 CTAs @ T=4096, 2 CTAs/SM
static constexpr int BN_DOWN  = 64;
static constexpr int X_ROW_B  = 144;   // 4 x 34 B (block_q8_0) + 8 B pad
static constexpr int E_TILE   = 32;    // embedding cols per up_pre CTA -> 4 * 32 = 128 rows
static constexpr int BM_UP    = HC * E_TILE;
static constexpr int BN_UP    = 64;    // 2 CTAs/SM within 64 KB SMEM -> preserves 64 KB L1!
static constexpr int GROUP_E  = 8;
static constexpr int NTHREADS = 256;
static constexpr int MAGIC_I  = 0x4B400000;
static constexpr float MAGIC_F = 12582912.0f;

struct __align__(16) Q8SuperBlock {
    float  d[4];
    int8_t qs[128];
};
static_assert(sizeof(Q8SuperBlock) == 144, "hcpf: Q8SuperBlock must be 144 bytes");
static_assert(sizeof(block_q8_0) == 34,    "hcpf: unexpected block_q8_0 size");
static_assert(sizeof(block_q6_K) == 210,   "hcpf: unexpected block_q6_K size");

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ void cp_async8(void * dst, const void * src, bool valid) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint32_t addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(addr), "l"(src), "r"(valid ? 8 : 0) : "memory");
#else
    GGML_UNUSED_VARS(dst, src, valid);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void cp_async16(void * dst, const void * src, bool valid) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint32_t addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
    GGML_UNUSED_VARS(dst, src, valid);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_wait() {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

template <bool aligned>
static __device__ __forceinline__ int ld_qs_s8(const char * p) {
    if constexpr (aligned) {
        return *(const int *) p;
    } else {
        const int * w = (const int *) (p - 2);
        return __byte_perm(w[0], w[1], 0x5432);
    }
}

static __device__ __forceinline__ void mma_m16n8k32_s8_magic(int (&d)[4], const int (&a)[4], int b0, int b1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC_I));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// Shared direct zero-barrier gated DSV4_HC_PRE epilogue for Stage 3A (Q8_0) & Stage 3B (Q6_K)
//   Rebuilds xn on the fly from x_in, row_scale, and gamma without extra SMEM or sync barriers,
//   preserving the full 64 KB L1 cache @ 2 CTAs/SM.
// =================================================================================================
static __device__ __forceinline__ void up_pre_direct_epilogue(
        const float (&acc)[HC][BN_UP / 32][4],
        const float * __restrict__ x_in,
        const float * __restrict__ row_scale,
        const float * __restrict__ gamma,
        float       * __restrict__ mixed,
        const int e0, const int t0, const int T,
        const int64_t sx1, const int64_t sx2,
        const int64_t sg1, const int64_t sd1,
        const float pre_scale,
        const int warp, const int lane) {
    const int wm = warp & 1;
    const int wn = warp >> 1;
    const int g  = lane >> 2;
    const int q  = lane & 3;
    constexpr int nb = BN_UP / 32; // 2

    const int e_h0 = e0 + wm * 16 + g;
    const int e_h1 = e_h0 + 8;
    float gam0[HC], gam1[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        gam0[c] = gamma[e_h0 + c * sg1];
        gam1[c] = gamma[e_h1 + c * sg1];
    }

#pragma unroll
    for (int j = 0; j < nb; ++j) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int t = t0 + wn * (BN_UP / 4) + j * 8 + 2 * q + cc;
            if (t >= T) {
                continue;
            }
            const float * x_t  = x_in + (int64_t) t * sx2;
            const float * rs_t = row_scale + (int64_t) t * HC;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float rsc = rs_t[c];
                const float xv0 = (rsc * x_t[e_h0 + c * sx1]) * gam0[c];
                const float xv1 = (rsc * x_t[e_h1 + c * sx1]) * gam1[c];
                const float wv0 = 1.0f / (1.0f + expf(-acc[c][j][0 + cc]));
                const float wv1 = 1.0f / (1.0f + expf(-acc[c][j][2 + cc]));
                sum0 += xv0 * wv0;
                sum1 += xv1 * wv1;
            }
            mixed[e_h0 + (int64_t) t * sd1] = pre_scale * sum0;
            mixed[e_h1 + (int64_t) t * sd1] = pre_scale * sum1;
        }
    }
}

} // namespace hcpf

#endif
