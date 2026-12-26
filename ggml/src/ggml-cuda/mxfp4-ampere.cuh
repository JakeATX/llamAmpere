#pragma once

// MXFP4 (E2M1) nibble decode for sm_80+ and the exact biased-float int32 -> float conversion.
// Plain C++17 on the host (bit-exact emulation of PTX prmt.b32), inline PTX on the device, so the
// CPU unit test checks the same arithmetic the kernels run.
//
// Decode: kvalues_mxfp4 is {0,1,2,3,4,6,8,12} for nibbles 0..7 and their negatives for 8..15.
// prmt.b32 with a 4-bit selector nibble copies byte (s & 7) when bit 3 is clear and replicates that
// byte's msb when bit 3 is set. Every byte of the magnitude table has msb 0, so:
//   pos = prmt(T, q)          -> magnitude for positive nibbles, 0x00 for negative ones
//   neg = prmt(T, q ^ 0x8888) -> magnitude for negative nibbles, 0x00 for positive ones
//   out = ((pos | 0x80) - neg) ^ 0x80 per byte -> +m, -m, or 0 (nibble 8 is -0 -> 0)
// Every byte stays in [116, 140] before the final xor, so the subtract never borrows across bytes.
// Per 4 nibbles: 2 PRMT + 1 IADD3 + 1 LOP3, one table pair shared by both lookups.
//
// Zero-I2F: seed the dp4a accumulator with 0x4B400000 (1.5 * 2^23). For any integer s with
// |s| < 2^22 the float with bits 0x4B400000 + s is exactly 12582912 + s (ulp 1), so
// float_bits(acc) - 12582912.0f == (float) s exactly. An MXFP4 x Q8_1 block sum is bounded by
// 32 * 12 * 127 = 48768, far inside that range.

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define MXFP4_AMP_HD __host__ __device__ __forceinline__
typedef int2 mxfp4_amp_i2;
#else
#define MXFP4_AMP_HD inline
struct mxfp4_amp_i2 {
    int x;
    int y;
};
#endif

static constexpr uint32_t MXFP4_AMP_MAG_LO = 0x03020100u; // nibbles 0..3 -> 0 1 2 3
static constexpr uint32_t MXFP4_AMP_MAG_HI = 0x0c080604u; // nibbles 4..7 -> 4 6 8 12
static constexpr uint32_t MXFP4_AMP_BYTE_MSB = 0x80808080u;

static constexpr int32_t MXFP4_ZERO_I2F_BIAS_I32 = 0x4B400000;
static constexpr float   MXFP4_ZERO_I2F_BIAS_F32 = 12582912.0f;
static constexpr int32_t MXFP4_ZERO_I2F_MAX_ABS  = 4194303; // exact for |s| <= 2^22 - 1

MXFP4_AMP_HD uint32_t mxfp4_amp_prmt(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
#else
    const uint64_t src = ((uint64_t) b << 32) | a;
    uint32_t d = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (4 * i)) & 0xFu;
        uint32_t byte = (uint32_t) (src >> (8 * (s & 7u))) & 0xFFu;
        if (s & 8u) {
            byte = (byte & 0x80u) ? 0xFFu : 0x00u;
        }
        d |= byte << (8 * i);
    }
    return d;
#endif
}

// Nibbles 0..3 of q (bits 0..15) -> 4 signed bytes, byte i = kvalues_mxfp4[nibble i].
MXFP4_AMP_HD uint32_t mxfp4_unpack_4nibbles(uint32_t q) {
    const uint32_t pos = mxfp4_amp_prmt(MXFP4_AMP_MAG_LO, MXFP4_AMP_MAG_HI, q);
    const uint32_t neg = mxfp4_amp_prmt(MXFP4_AMP_MAG_LO, MXFP4_AMP_MAG_HI, q ^ 0x8888u);
    return ((pos | MXFP4_AMP_BYTE_MSB) - neg) ^ MXFP4_AMP_BYTE_MSB;
}

// One packed u32 of 8 nibbles (4 bytes b0..b3) in nibble order:
//   .x = [lo(b0), hi(b0), lo(b1), hi(b1)], .y = [lo(b2), hi(b2), lo(b3), hi(b3)]
// This is the order of the swizzled Q8_1 activations used by the MXFP4 MoE kernels.
MXFP4_AMP_HD mxfp4_amp_i2 mxfp4_decode_swizzled_pair(uint32_t q4) {
    mxfp4_amp_i2 r;
    r.x = (int) mxfp4_unpack_4nibbles(q4);
    r.y = (int) mxfp4_unpack_4nibbles(q4 >> 16);
    return r;
}

// ggml block_mxfp4 order (same result as get_int_from_table_16(q4, kvalues_mxfp4)):
//   .x = [lo(b0), lo(b1), lo(b2), lo(b3)], .y = [hi(b0), hi(b1), hi(b2), hi(b3)]
MXFP4_AMP_HD mxfp4_amp_i2 mxfp4_decode_planar_pair(uint32_t q4) {
    const mxfp4_amp_i2 s = mxfp4_decode_swizzled_pair(q4);
    mxfp4_amp_i2 r;
    r.x = (int) mxfp4_amp_prmt((uint32_t) s.x, (uint32_t) s.y, 0x6420u);
    r.y = (int) mxfp4_amp_prmt((uint32_t) s.x, (uint32_t) s.y, 0x7531u);
    return r;
}

// acc_biased = MXFP4_ZERO_I2F_BIAS_I32 + s with |s| <= MXFP4_ZERO_I2F_MAX_ABS -> (float) s, bit-exact.
MXFP4_AMP_HD float mxfp4_zero_i2f(int acc_biased) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(__int_as_float(acc_biased), MXFP4_ZERO_I2F_BIAS_F32);
#else
    float f;
    std::memcpy(&f, &acc_biased, sizeof(f));
    return f - MXFP4_ZERO_I2F_BIAS_F32;
#endif
}
