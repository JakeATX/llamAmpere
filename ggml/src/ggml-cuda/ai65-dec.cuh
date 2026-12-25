#pragma once
// AI6.5NL (GGML_TYPE_AI65NL) A-fragment decoder shared by the IMMA GEMMs (ai65-coop128.cu) and the predecoded-fragment
// prefill IGEMM (ai65-igemm.cu). Moved unchanged from ai65-coop128.cu (fork G15PF).

#include <cuda_fp16.h>
#include <cstdint>

#include "../ggml-ai65nl.h"

// -----------------------------------------------------------------------------
// Static device LUTs (4 KB pair LUT + 64-byte warp-shuffle magnitude table)
// -----------------------------------------------------------------------------

static __device__ __align__(16) const uint16_t d_ai65_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

// Lane l holds byte 0 = MAG45[l], byte 1 = [MAG45[32..44], BONUS11[0..10], 127 x 8].
static __device__ __align__(16) const uint16_t d_ai65_rmag_s8[32] = {
    (uint16_t)(  1u | ( 70u << 8)), (uint16_t)(  3u | ( 73u << 8)),
    (uint16_t)(  5u | ( 76u << 8)), (uint16_t)(  7u | ( 79u << 8)),
    (uint16_t)(  8u | ( 82u << 8)), (uint16_t)( 10u | ( 86u << 8)),
    (uint16_t)( 12u | ( 90u << 8)), (uint16_t)( 14u | ( 94u << 8)),
    (uint16_t)( 16u | ( 98u << 8)), (uint16_t)( 18u | (103u << 8)),
    (uint16_t)( 20u | (108u << 8)), (uint16_t)( 22u | (114u << 8)),
    (uint16_t)( 24u | (121u << 8)), (uint16_t)( 26u | (  4u << 8)),
    (uint16_t)( 28u | ( 11u << 8)), (uint16_t)( 30u | ( 19u << 8)),
    (uint16_t)( 32u | ( 27u << 8)), (uint16_t)( 34u | ( 35u << 8)),
    (uint16_t)( 36u | ( 43u << 8)), (uint16_t)( 38u | ( 55u << 8)),
    (uint16_t)( 40u | ( 62u << 8)), (uint16_t)( 42u | ( 75u << 8)),
    (uint16_t)( 44u | ( 88u << 8)), (uint16_t)( 47u | (105u << 8)),
    (uint16_t)( 49u | (127u << 8)), (uint16_t)( 51u | (127u << 8)),
    (uint16_t)( 54u | (127u << 8)), (uint16_t)( 56u | (127u << 8)),
    (uint16_t)( 59u | (127u << 8)), (uint16_t)( 61u | (127u << 8)),
    (uint16_t)( 64u | (127u << 8)), (uint16_t)( 67u | (127u << 8)),
};

// -----------------------------------------------------------------------------
// Shared AI6.5NL INT8 fragment decoder + IMMA.16832.S8.S8 helpers
// -----------------------------------------------------------------------------

static __device__ __forceinline__ uint32_t ai65_apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4    = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4  = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask4 = add4 * 255u;
    return (p0123 ^ mask4) + add4;
}

template <int LUT_MODE>
static __device__ __forceinline__ uint32_t ai65_decode_2pairs(
        const uint32_t * __restrict__ sw,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        int idx0,
        int idx1,
        int bo) {
    const uint32_t w0 = sw[idx0];
    const uint32_t w1 = sw[idx1];
    const uint32_t bits26 = __funnelshift_r(w0, w1, bo);
    const uint32_t u0 = bits26 & 0x7FFu;
    const uint32_t u1 = (bits26 >> 13) & 0x7FFu;

    uint32_t p0123;
    if constexpr (LUT_MODE == 0) {
        // Zero-SMEM, zero-L1 in-register div45 + SHFL.IDX (0 bank conflicts ever)
        const uint32_t q0 = (u0 * 1457u) >> 16;
        const uint32_t r0 = u0 - q0 * 45u;
        const uint32_t q1 = (u1 * 1457u) >> 16;
        const uint32_t r1 = u1 - q1 * 45u;
        uint32_t i0 = r0, i1 = q0, i2 = r1, i3 = q1;
        if (__any_sync(0xffffffffu, (q0 == 45u) | (q1 == 45u))) {
            if (q0 == 45u) {
                i0 = ((r0 < 11u) | (r0 == 22u)) ? 56u : (34u + r0);
                i1 = (r0 < 11u) ? (45u + r0) : 56u;
            }
            if (q1 == 45u) {
                i2 = ((r1 < 11u) | (r1 == 22u)) ? 56u : (34u + r1);
                i3 = (r1 < 11u) ? (45u + r1) : 56u;
            }
        }
        const uint32_t m0 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i0)) >> ((i0 >> 2) & 8u);
        const uint32_t m1 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i1)) >> ((i1 >> 2) & 8u);
        const uint32_t m2 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i2)) >> ((i2 >> 2) & 8u);
        const uint32_t m3 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i3)) >> ((i3 >> 2) & 8u);
        const uint32_t p01 = __byte_perm(m0, m1, 0x0040u);
        const uint32_t p23 = __byte_perm(m2, m3, 0x0040u);
        p0123 = __byte_perm(p01, p23, 0x5410u);
    } else if constexpr (LUT_MODE == 1) {
        // Zero-SMEM 4 KB read-only L1/TEX __ldg (0 SMEM bank conflicts, 2 insns/4w)
        const uint32_t p01 = static_cast<uint32_t>(__ldg(d_ai65_pair_lut_u16 + u0));
        const uint32_t p23 = static_cast<uint32_t>(__ldg(d_ai65_pair_lut_u16 + u1));
        p0123 = __byte_perm(p01, p23, 0x5410u);
    } else {
        // Legacy SMEM LUT (A/B comparison only)
        const uint32_t p01 = static_cast<uint32_t>(s_lut[u0]);
        const uint32_t p23 = static_cast<uint32_t>(s_lut[u1]);
        p0123 = __byte_perm(p01, p23, 0x5410u);
    }
    return ai65_apply_sign_4x_s8(p0123, bits26);
}

struct ai65_j_offs {
    int sw_i0, sw_i1, bo0;
    int sw_i2, sw_i3, bo2;
};

static __device__ __forceinline__ ai65_j_offs ai65_make_j_offs(int jh, int g, int t) {
    const int p0   = jh * 16 + 2 * t;
    const int p2   = p0 + 8;
    const int bit0 = p0 * 13;
    const int wi0  = bit0 >> 5;
    const int bo0  = bit0 & 31;
    const int wi1  = (wi0 < 12) ? (wi0 + 1) : 12;
    const int bit2 = p2 * 13;
    const int wi2  = bit2 >> 5;
    const int bo2  = bit2 & 31;
    const int wi3  = (wi2 < 12) ? (wi2 + 1) : 12;
    return { wi0 * 16 + g, wi1 * 16 + g, bo0, wi2 * 16 + g, wi3 * 16 + g, bo2 };
}

template <int LUT_MODE>
static __device__ __forceinline__ void ai65_decode_a_frag(
        const uint32_t * __restrict__ sw_half,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        const ai65_j_offs & jo,
        uint32_t (&a)[4]) {
    a[0] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0,     jo.sw_i1,     jo.bo0);
    a[1] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0 + 8, jo.sw_i1 + 8, jo.bo0);
    a[2] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2,     jo.sw_i3,     jo.bo2);
    a[3] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2 + 8, jo.sw_i3 + 8, jo.bo2);
}

