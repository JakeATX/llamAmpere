#pragma once

#include "common.cuh"
#include "rq4.cuh"
#include "ggml-ai8h-impl.h"

#include <stdint.h>

// SMEM unit geometry matching GGML_TYPE_AI8H (s32i4) bit-for-bit: 2,112 B = 132 x 16 B = 33 x 64 B.
struct __align__(16) Ai8hSmemUnit {
    uint32_t ds[16];  // 64 B: low 16b = fp16 d_top, high 16b = 4x4b (m_j - 1) for j=0..3
    uint4    q[8][16];// 2048 B: q[k16][row][k_in], zero bank conflict on LDS.128 & LDSM
};
static_assert(sizeof(Ai8hSmemUnit) == AI8H_UNIT_BYTES, "Ai8hSmemUnit must be 2112 bytes");

// Cooperative single-warp cp.async.cg.16 loader for one 2,112 B unit (132 x 16 B chunks).
// src_unit must be 16-byte aligned.
static __device__ __forceinline__ void ai8h_warp_cp_async_unit(Ai8hSmemUnit * dst_smem, const void * src_unit, int lane) {
    const uint4 * src16 = (const uint4 *) src_unit;
    uint4 *       dst16 = (uint4 *) dst_smem;
    rq4::cp_async16(dst16 + lane, src16 + lane, lane < 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = 4 + j * 32 + lane;
        rq4::cp_async16(dst16 + idx, src16 + idx, true);
    }
}

// Convert 4-bit unsigned nibble v in 0..15 -> exact float (v + 1) in 1.0f..16.0f without XU I2FP.
static __device__ __forceinline__ float ai8h_u4_p1_to_f32(uint32_t v) {
    return __uint_as_float(0x4B000001u + (v & 0xFu)) - 8388608.0f;
}

// Extract d_top * m_j (with m_j in 1..16, sh = 16 + 4*j) from packed uint32_t ds header.
// Caller folds the constant 1/16 into decode NORM or prefill Xs at 0 extra instructions.
static __device__ __forceinline__ float ai8h_decode_d_mul_m(uint32_t ds, int sh) {
    const float d_top = __half2float(__ushort_as_half((uint16_t) (ds & 0xFFFFu)));
    return d_top * ai8h_u4_p1_to_f32(ds >> sh);
}

// Convert packed 4 x int8 bytes in q -> 4 x float without XU I2FP (PRMT + FADD).
static __device__ __forceinline__ void ai8h_cvt4(uint32_t q, float (&out)[4]) {
    const uint32_t u = q ^ 0x80808080u;
    out[0] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)) - 8388736.0f;
    out[1] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)) - 8388736.0f;
    out[2] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)) - 8388736.0f;
    out[3] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)) - 8388736.0f;
}

static __device__ __forceinline__ float ai8h_sign_mult(int idx) {
    return ((rq4::d_sign_bits[(idx >> 5) & 7] >> (idx & 31)) & 1u) ? -1.0f : 1.0f;
}

// Loop-invariant packed sign bits for one lane (4 bits for RB=128, 8 bits for RB=256).
template <int RB>
static __device__ __forceinline__ uint32_t ai8h_lane_sign_word(int lane) {
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    if constexpr (RB == 128) {
        return rq4::d_sign_bits[lane >> 3] >> ((lane & 7) * 4);
    } else {
        return rq4::d_sign_bits[lane >> 2] >> ((lane & 3) * 8);
    }
}

template <int RB>
static __device__ __forceinline__ void ai8h_warp_fwht(float * v, int lane) {
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    constexpr int VPT = RB / 32; // 4 or 8

    // 1. In-register butterflies (h = 1, 2 [, 4])
#pragma unroll
    for (int i = 0; i < VPT; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i]     = a + b;
        v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < VPT; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0;
        v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1;
        v[i + 3] = a1 - b1;
    }
    if constexpr (VPT == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = v[i], b = v[i + 4];
            v[i]     = a + b;
            v[i + 4] = a - b;
        }
    }

    // 2. Inter-lane warp butterflies (5 stages for 32 lanes)
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < VPT; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = other + (hi ? -v[i] : v[i]);
        }
    }
}

// Load RB floats from xp[0..RB-1], apply sign diagonal (preloaded sw), and run unnormalized FWHT in-register.
// Caller multiplies final accumulated outputs by (RB == 256 ? 0.0625f : 0.08838834764831844f) once after K-loop.
template <int RB>
static __device__ __forceinline__ void ai8h_load_sign_fwht(
        const float * __restrict__ xp,
        uint32_t sw,
        float (&v)[RB / 32],
        int lane) {
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    const bool aligned16 = ((((uintptr_t) xp) & 15u) == 0u);
    if constexpr (RB == 128) {
        const float4 f4 = aligned16
            ? __ldg((const float4 *) (xp + 4 * lane))
            : make_float4(__ldg(xp + 4 * lane + 0), __ldg(xp + 4 * lane + 1),
                          __ldg(xp + 4 * lane + 2), __ldg(xp + 4 * lane + 3));
        v[0] = (sw & 1u) ? -f4.x : f4.x;
        v[1] = (sw & 2u) ? -f4.y : f4.y;
        v[2] = (sw & 4u) ? -f4.z : f4.z;
        v[3] = (sw & 8u) ? -f4.w : f4.w;
    } else {
        const float4 f4a = aligned16
            ? __ldg((const float4 *) (xp + 8 * lane + 0))
            : make_float4(__ldg(xp + 8 * lane + 0), __ldg(xp + 8 * lane + 1),
                          __ldg(xp + 8 * lane + 2), __ldg(xp + 8 * lane + 3));
        const float4 f4b = aligned16
            ? __ldg((const float4 *) (xp + 8 * lane + 4))
            : make_float4(__ldg(xp + 8 * lane + 4), __ldg(xp + 8 * lane + 5),
                          __ldg(xp + 8 * lane + 6), __ldg(xp + 8 * lane + 7));
        v[0] = (sw &  1u) ? -f4a.x : f4a.x;
        v[1] = (sw &  2u) ? -f4a.y : f4a.y;
        v[2] = (sw &  4u) ? -f4a.z : f4a.z;
        v[3] = (sw &  8u) ? -f4a.w : f4a.w;
        v[4] = (sw & 16u) ? -f4b.x : f4b.x;
        v[5] = (sw & 32u) ? -f4b.y : f4b.y;
        v[6] = (sw & 64u) ? -f4b.z : f4b.z;
        v[7] = (sw & 128u) ? -f4b.w : f4b.w;
    }
    ai8h_warp_fwht<RB>(v, lane);
}

// Fetch float4 sub-quad p (0..3) of k16 chunk (0..7) for sub-unit su (0 for RB=128; 0 or 1 for RB=256)
// directly from warp-distributed FWHT output v[RB/32] using warp shuffles (zero SMEM).
template <int RB, int SU, int P>
static __device__ __forceinline__ float4 ai8h_shfl_xrot_quad(const float (&v)[RB / 32], int k16) {
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    static_assert(P >= 0 && P < 4, "P must be 0..3");
    float4 xf;
    if constexpr (RB == 128) {
        static_assert(SU == 0, "SU must be 0 for RB=128");
        (void) k16;
        xf.x = __shfl_sync(0xffffffffu, v[0], P, 4);
        xf.y = __shfl_sync(0xffffffffu, v[1], P, 4);
        xf.z = __shfl_sync(0xffffffffu, v[2], P, 4);
        xf.w = __shfl_sync(0xffffffffu, v[3], P, 4);
    } else {
        static_assert(SU == 0 || SU == 1, "SU must be 0 or 1 for RB=256");
        const int src_lane = SU * 16 + 2 * k16 + (P >> 1);
        constexpr int BV = (P & 1) * 4;
        xf.x = __shfl_sync(0xffffffffu, v[BV + 0], src_lane);
        xf.y = __shfl_sync(0xffffffffu, v[BV + 1], src_lane);
        xf.z = __shfl_sync(0xffffffffu, v[BV + 2], src_lane);
        xf.w = __shfl_sync(0xffffffffu, v[BV + 3], src_lane);
    }
    return xf;
}

// Rotate N activation vectors of length K using RB = 256 (if K % 256 == 0) or 128 (if K % 128 == 0).
// Supports arbitrary 3D/4D source column strides via (ne11, ne12, s11, s12, s13) -> tightly packed dst[t * K].
template <int RB>
__global__ void k_ai8h_rotate_fp32(
        const float * __restrict__ src,
        float *       __restrict__ dst,
        int K,
        int ne11,
        int ne12,
        int N_tot,
        int64_t s11,
        int64_t s12,
        int64_t s13) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int b0      = warp_id * RB;
    const int t       = blockIdx.y;
    if (b0 >= K || t >= N_tot) {
        return;
    }

    int64_t src_off;
    if ((N_tot <= ne11 && s11 == (int64_t) K) ||
        (s11 == (int64_t) K && s12 == (int64_t) ne11 * K && s13 == (int64_t) ne11 * ne12 * K)) {
        src_off = (int64_t) t * K;
    } else {
        const int i11 = t % ne11;
        const int rem = t / ne11;
        const int i12 = rem % ne12;
        const int i13 = rem / ne12;
        src_off = (int64_t) i11 * s11 + (int64_t) i12 * s12 + (int64_t) i13 * s13;
    }

    const float * xp = src + src_off + b0;
    float *       yp = dst + (int64_t) t * K + b0;

    constexpr int VPT  = RB / 32;
    constexpr float NORM = (RB == 256) ? 0.0625f : 0.08838834764831844f;

    float v[VPT];
    const bool aligned16 = ((((uintptr_t) xp) & 15u) == 0u);
    if constexpr (VPT == 4) {
        const float4 f4 = aligned16
            ? *((const float4 *) (xp + 4 * lane))
            : make_float4(xp[4 * lane + 0], xp[4 * lane + 1], xp[4 * lane + 2], xp[4 * lane + 3]);
        v[0] = f4.x * ai8h_sign_mult(4 * lane + 0);
        v[1] = f4.y * ai8h_sign_mult(4 * lane + 1);
        v[2] = f4.z * ai8h_sign_mult(4 * lane + 2);
        v[3] = f4.w * ai8h_sign_mult(4 * lane + 3);
    } else {
        const float4 f4a = aligned16
            ? *((const float4 *) (xp + 8 * lane + 0))
            : make_float4(xp[8 * lane + 0], xp[8 * lane + 1], xp[8 * lane + 2], xp[8 * lane + 3]);
        const float4 f4b = aligned16
            ? *((const float4 *) (xp + 8 * lane + 4))
            : make_float4(xp[8 * lane + 4], xp[8 * lane + 5], xp[8 * lane + 6], xp[8 * lane + 7]);
        v[0] = f4a.x * ai8h_sign_mult(8 * lane + 0);
        v[1] = f4a.y * ai8h_sign_mult(8 * lane + 1);
        v[2] = f4a.z * ai8h_sign_mult(8 * lane + 2);
        v[3] = f4a.w * ai8h_sign_mult(8 * lane + 3);
        v[4] = f4b.x * ai8h_sign_mult(8 * lane + 4);
        v[5] = f4b.y * ai8h_sign_mult(8 * lane + 5);
        v[6] = f4b.z * ai8h_sign_mult(8 * lane + 6);
        v[7] = f4b.w * ai8h_sign_mult(8 * lane + 7);
    }

    ai8h_warp_fwht<RB>(v, lane);

    if constexpr (VPT == 4) {
        *((float4 *) (yp + 4 * lane)) = make_float4(v[0] * NORM, v[1] * NORM, v[2] * NORM, v[3] * NORM);
    } else {
        *((float4 *) (yp + 8 * lane + 0)) = make_float4(v[0] * NORM, v[1] * NORM, v[2] * NORM, v[3] * NORM);
        *((float4 *) (yp + 8 * lane + 4)) = make_float4(v[4] * NORM, v[5] * NORM, v[6] * NORM, v[7] * NORM);
    }
}

static inline void ai8h_launch_rotate_fp32(
        const float * src,
        float *       dst,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        cudaStream_t  stream) {
    if (N_tot <= 0 || K <= 0) {
        return;
    }
    const int rb = (K % 256 == 0) ? 256 : 128;
    const int n_blocks_k = K / rb;
    constexpr int WARPS = 4;
    const dim3 grid((n_blocks_k + WARPS - 1) / WARPS, N_tot);
    const dim3 block(32 * WARPS);
    if (rb == 256) {
        k_ai8h_rotate_fp32<256><<<grid, block, 0, stream>>>(src, dst, K, ne11, ne12, N_tot, s11, s12, s13);
    } else {
        k_ai8h_rotate_fp32<128><<<grid, block, 0, stream>>>(src, dst, K, ne11, ne12, N_tot, s11, s12, s13);
    }
}
