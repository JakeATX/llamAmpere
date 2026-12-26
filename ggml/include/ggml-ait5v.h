#pragma once

// =================================================================================================
// GGML_TYPE_AIT5V_U2_512 (type 132): Ampere-Native 5.0-Bit Coarse+Fine Vernier Trellis
//   - 16 rows x 512 K-columns per block = 5,152 bytes (322 B/row, 5.03125 bpw), K % 512 == 0, M % 16 == 0
//   - H256 Walsh-Hadamard rotation (same sign vector and normalization as AIT4_U2_512 / AIF35_V3)
//   - Single 512-weight tail-biting ring per row per block (L=32, V=4, k_c=8, f_bits=3, 128 steps/ring)
//   - 4-lane packed IH4 coarse generator (c in [0..60]) + uniform 2+1 planar vernier fine (f in [0..7]):
//       q[v] = 3 * c[v] + 8 * f[v]    in [0..236]  (unsigned u8, gcd(3,8)=1, centre = 118.0 exact)
//       w_rot = fp32(d[r]) * (fp32(q[v]) - 118.0f)
//   - Zero-table, zero-sign-flip Ampere mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 and
//     dp4a.u32.s32 inner loop with exact FP32-scale factored-centre epilogue (zero FP16 Q8_1 rounding):
//       y[r] = sum_blk d[r,blk] * sum_{h=0..1} fmaf(x_s[2*blk+h], -118.0f, (float)dp_u8_s8 * x_d[2*blk+h])
// =================================================================================================

// =================================================================================================
// GGML_TYPE_AIT4V_U2_512 (type 133): 4.0-Bit Coarse+Fine Vernier Trellis (same coarse ring as AIT5V_U2_512)
//   - 16 rows x 512 K-columns per block = 4,128 bytes (258 B/row, 4.03125 bpw), K % 512 == 0, M % 16 == 0
//   - Offset 0: 32 B FP16 row scales d[16] (same header as AIT4_U2_512 / AIT5V_U2_512)
//   - Offset 32: 2,048 B coarse 2-bit trellis (16 rows x 32 u32, identical to AIT5V_U2_512)
//   - Offset 2,080: 2,048 B planar 2-bit fine (16 rows x 16 groups x 2 u32: p0 = steps 0..3, p1 = steps 4..7)
//       q[v] = 3 * c[v] + 16 * f[v]   in [0..228]  (unsigned u8, gcd(3,16)=1, centre = 114.0 exact)
//       w_rot = fp32(d[r]) * (fp32(q[v]) - 114.0f)
// =================================================================================================

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define AIT5V_SLAB_ROWS        16
#define AIT5V_BLOCK_K          512
#define AIT5V_STEPS_PER_BLOCK  128   // 512 / 4 (single circular 512-weight ring per row per block)
#define AIT5V_GROUPS_PER_BLOCK 16    // 128 / 8 (each group = 8 steps = 32 weights = 1 IMMA k=32 step)
#define AIT5V_SCALE_BYTES      32    // 16 x uint16_t FP16 row scales
#define AIT5V_COARSE_ROW_WORDS 32    // 128 steps x 8 bits / 32
#define AIT5V_FINE_ROW_WORDS   48    // 16 groups x 3 u32 planar words (p0=lo2[0..3], p1=lo2[4..7], p2=hi1[0..7])
#define AIT5V_COARSE_BYTES     2048  // 16 rows x 32 u32 (128 x 16 B, 16-B aligned)
#define AIT5V_FINE_BYTES       3072  // 16 rows x 48 u32 (192 x 16 B, 16-B aligned)
#define AIT5V_BLOCK_BYTES      5152  // 32 + 2048 + 3072 (322 x 16 B, 16-B aligned)
#define AIT5V_ROW_BLOCK_BYTES  322   // 5152 / 16 (5.03125 bpw)

#define AIT5V_SC               3
#define AIT5V_DELTA            8     // 1 << 3 (coprime with 3; shift-only fine scale)
#define AIT5V_MAX_C            60    // IH4: sum of 4 uniform 4-bit nibbles
#define AIT5V_MAX_Q            236   // 3*60 + 8*7 = 236 <= 255
#define AIT5V_CENTRE           118.0f
#define AIT5V_DEFAULT_UNIT     0.03320f // optimal Gaussian unit for r512 N(0,1)

#define AIT4V_SLAB_ROWS        16
#define AIT4V_BLOCK_K          512
#define AIT4V_STEPS_PER_BLOCK  128   // same single circular 512-weight ring as AIT5V_U2_512
#define AIT4V_GROUPS_PER_BLOCK 16
#define AIT4V_SCALE_BYTES      32
#define AIT4V_COARSE_ROW_WORDS 32
#define AIT4V_FINE_ROW_WORDS   32    // 16 groups x 2 u32 planar words (p0=f[0..3], p1=f[4..7])
#define AIT4V_COARSE_BYTES     2048  // 16 rows x 32 u32
#define AIT4V_FINE_BYTES       2048  // 16 rows x 32 u32
#define AIT4V_BLOCK_BYTES      4128  // 32 + 2048 + 2048 (258 x 16 B, 16-B aligned)
#define AIT4V_ROW_BLOCK_BYTES  258   // 4128 / 16 (4.03125 bpw)

#define AIT4V_SC               3
#define AIT4V_DELTA            16    // 1 << 4 (coprime with 3; shift-only fine scale)
#define AIT4V_MAX_C            60
#define AIT4V_MAX_Q            228   // 3*60 + 16*3 = 228 <= 255
#define AIT4V_CENTRE           114.0f
#define AIT4V_DEFAULT_UNIT     0.03246f

// Independent odd 32-bit mixing multipliers for the 4 ring step phases (ph = step & 3)
#define AIT5V_K0_0 0x84C93B9Bu
#define AIT5V_K0_1 0xDF0F4D51u
#define AIT5V_K0_2 0xBFAD3181u
#define AIT5V_K0_3 0x502C00EDu

#define AIT5V_K1_0 0xABC250A3u
#define AIT5V_K1_1 0xAD595C69u
#define AIT5V_K1_2 0x8B61C719u
#define AIT5V_K1_3 0x753B4975u

#ifdef __cplusplus
extern "C" {
#endif

static const uint32_t ait5v_k0[4] = { AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3 };
static const uint32_t ait5v_k1[4] = { AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3 };

static inline bool ggml_is_ait5v(enum ggml_type type) {
    return type == GGML_TYPE_AIT5V_U2_512;
}

static inline bool ggml_is_ait4v(enum ggml_type type) {
    return type == GGML_TYPE_AIT4V_U2_512;
}

// Both coarse+fine vernier trellis types (shared coarse ring, header layout and kernels).
static inline bool ggml_is_aitv(enum ggml_type type) {
    return type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AIT5V_U2_512;
}

// Packed 4-byte IH4 coarse evaluator: returns 4 unsigned bytes in [0..60] packed in u32.
static inline uint32_t ait5v_coarse_u32(uint32_t state, int ph) {
    const uint32_t a  = state * ait5v_k0[ph & 3];
    const uint32_t b  = state * ait5v_k1[ph & 3];
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return qa + qb;
}

// Combine packed 4-byte coarse c (bytes in 0..60) and packed 4-byte fine f (bytes in 0..7)
// into 4 unsigned u8 weights q = 3*c + 8*f in [0..236] with zero cross-byte carry.
static inline uint32_t ait5v_combine_u32(uint32_t c_u32, uint32_t f_u32) {
    return c_u32 * 3u + ((f_u32 & 0x07070707u) << 3);
}

// Extract circular 32-bit coarse state for step s in [0..127] from row's 32 coarse LE u32 words.
// Byte s of the 128-byte row stream is sym[s]; state(s) = (sym[s-3]<<24)|(sym[s-2]<<16)|(sym[s-1]<<8)|sym[s].
static inline uint32_t ait5v_get_state(const uint32_t * row_coarse_w, int step) {
    const uint8_t * sb = (const uint8_t *) row_coarse_w;
    const uint32_t b3 = (uint32_t) sb[(step - 3) & 127];
    const uint32_t b2 = (uint32_t) sb[(step - 2) & 127];
    const uint32_t b1 = (uint32_t) sb[(step - 1) & 127];
    const uint32_t b0 = (uint32_t) sb[step & 127];
    return (b3 << 24) | (b2 << 16) | (b1 << 8) | b0;
}

// Uniform 2+1 planar fine packing for 8 steps (f_steps[0..7], each u32 with 4 bytes in 0..7):
//   - p0: low 2 bits of steps 0..3 (2 bits/step x 4 steps = 8 bits/byte lane)
//   - p1: low 2 bits of steps 4..7 (2 bits/step x 4 steps = 8 bits/byte lane)
//   - p2: high 1 bit (bit 2) of steps 0..7 (1 bit/step x 8 steps = 8 bits/byte lane)
// 100% uniform across all 4 IMMA lanes t in 0..3 (zero lane divergence, extends cleanly to f_bits in {2,3,4}).
static inline void ait5v_pack_fine8(const uint32_t f_steps[8], uint32_t out_w[3]) {
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
    for (int m = 0; m < 4; ++m) {
        p0 |= ((f_steps[m]     & 0x03030303u) << (2 * m));
        p1 |= ((f_steps[m + 4] & 0x03030303u) << (2 * m));
    }
    for (int m = 0; m < 8; ++m) {
        p2 |= (((f_steps[m] >> 2) & 0x01010101u) << m);
    }
    out_w[0] = p0;
    out_w[1] = p1;
    out_w[2] = p2;
}

// Unpack fine values (already shifted left by 3: f << 3 in bits 3..5, mask 0x38383838) for step m in [0..7].
static inline uint32_t ait5v_unpack_fine_sh3(const uint32_t w[3], int m) {
    const int t = m & 3;
    const uint32_t lo_w = (m < 4) ? w[0] : w[1];
    const uint32_t lo2  = (lo_w >> (2 * t)) & 0x03030303u;
    const uint32_t hi1  = (w[2] >> (m & 7)) & 0x01010101u;
    return (lo2 << 3) | (hi1 << 5);
}

// AIT4V: combine packed coarse c (bytes in 0..60) and packed fine f (bytes in 0..3) into q = 3*c + 16*f in [0..228].
static inline uint32_t ait4v_combine_u32(uint32_t c_u32, uint32_t f_u32) {
    return c_u32 * 3u + ((f_u32 & 0x03030303u) << 4);
}

// AIT4V planar fine packing for 8 steps (f_steps[0..7], each u32 with 4 bytes in 0..3):
//   - p0: 2 bits of steps 0..3, p1: 2 bits of steps 4..7 (same lane layout as AIT5V p0/p1, no p2 word)
static inline void ait4v_pack_fine8(const uint32_t f_steps[8], uint32_t out_w[2]) {
    uint32_t p0 = 0u, p1 = 0u;
    for (int m = 0; m < 4; ++m) {
        p0 |= ((f_steps[m]     & 0x03030303u) << (2 * m));
        p1 |= ((f_steps[m + 4] & 0x03030303u) << (2 * m));
    }
    out_w[0] = p0;
    out_w[1] = p1;
}

// AIT4V: unpack fine values already shifted left by 4 (f << 4 in bits 4..5, mask 0x30303030) for step m in [0..7].
static inline uint32_t ait4v_unpack_fine_sh4(const uint32_t w[2], int m) {
    return (((m < 4 ? w[0] : w[1]) >> (2 * (m & 3))) & 0x03030303u) << 4;
}

// Bytes of one 16-row slab with row length K (K % 512 == 0), or 0 if invalid.
GGML_API size_t ggml_ait5v_slab_nbytes(int64_t K);

// Validate raw AIT5V_U2_512 buffer (size multiple of 5152 B and finite FP16 scales).
GGML_API bool ggml_ait5v_validate_data(const void * data, size_t nbytes);

// Dequantize slab g (rows 16*g .. 16*g+15) into y_rot[16, K] in the ROTATED H256 basis.
GGML_API bool ggml_ait5v_dequantize_slab_rotated(const void * data, int64_t K, int64_t g, float * y_rot);

// Dequantize slab g (rows 16*g .. 16*g+15) into y[16, K] in the ORIGINAL basis (inverse H256 applied).
GGML_API bool ggml_ait5v_dequantize_slab(const void * data, int64_t K, int64_t g, float * y);

// Quantize one 16-row original-basis FP32 slab [16, K] into dst_slab using midpoint-rolled 2-pass beam Viterbi.
// keep = beam width (default 1024 if <= 0), starts = cyclic multi-start count in {1, 2, 4} (default 1 if <= 0).
GGML_API bool ggml_ait5v_quantize_slab_ex(
        const float * x, int64_t K, void * dst_slab, size_t nbytes, int keep, int starts);

// Convenience default quantizer (keep = 1024, starts = 1).
GGML_API bool ggml_ait5v_quantize_slab(const float * x, int64_t K, void * dst_slab, size_t nbytes);

// Encode a single already-rotated 512-weight ring with fixed scale d_f32 (used by CPU & test harnesses).
GGML_API float ggml_ait5v_encode_ring512_rotated(
        const float * x_rot512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine48, float * out_q512);

// Weighted variant: col_w512 (nullable; nullptr = uniform 1.0f) weights squared errors per rotated coordinate.
GGML_API float ggml_ait5v_encode_ring512_rotated_w(
        const float * x_rot512, const float * col_w512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine48, float * out_q512);

// Rotate original-basis FP32 vector x[K] with H256 and quantize per 256-col block to exact FP32-scale Q8:
//   x_q8[K] in [-127..127], x_d[K/256] (FP32), x_s[K/256] = (float)sum(x_q8) * x_d (exact FP32, never FP16).
GGML_API bool ggml_ait5v_rotate_quantize_x_q8(
        const float * x, int64_t K, int8_t * x_q8, float * x_d, float * x_s);

// Chunk quantizer registered in ggml_quantize_chunk (nrows % 16 == 0, n_per_row % 512 == 0).
GGML_API size_t quantize_ait5v_u2_512(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

// ---- GGML_TYPE_AIT4V_U2_512 (same semantics as the AIT5V entry points above, 4,128 B blocks) ----

GGML_API size_t ggml_ait4v_slab_nbytes(int64_t K);

GGML_API bool ggml_ait4v_validate_data(const void * data, size_t nbytes);

GGML_API bool ggml_ait4v_dequantize_slab_rotated(const void * data, int64_t K, int64_t g, float * y_rot);

GGML_API bool ggml_ait4v_dequantize_slab(const void * data, int64_t K, int64_t g, float * y);

GGML_API bool ggml_ait4v_quantize_slab_ex(
        const float * x, int64_t K, void * dst_slab, size_t nbytes, int keep, int starts);

GGML_API bool ggml_ait4v_quantize_slab(const float * x, int64_t K, void * dst_slab, size_t nbytes);

// out_fine32 receives 16 groups x 2 u32 (p0, p1).
GGML_API float ggml_ait4v_encode_ring512_rotated(
        const float * x_rot512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine32, float * out_q512);

GGML_API float ggml_ait4v_encode_ring512_rotated_w(
        const float * x_rot512, const float * col_w512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine32, float * out_q512);

GGML_API size_t quantize_ait4v_u2_512(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

#ifdef __cplusplus
}
#endif
