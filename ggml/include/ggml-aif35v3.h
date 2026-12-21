#pragma once

// AIF35_V3 (IH4-4b): Zero-SMEM, Zero-Table Packed 4-Way SIMD Irwin-Hall 3.5-Bit Format (7 bits/pair)
//   - GGML_TYPE_AIF35_V3     (SPAN=256, H256): 1,824 B per 16x256 slab (114 B/row, 3.5625 bpw), K % 256 == 0
//   - GGML_TYPE_AIF35_V3_128 (SPAN=128, H128):   928 B per 16x128 slab ( 58 B/row, 3.6250 bpw), K % 128 == 0
//
// Wire layout per 16 x SPAN block (SC_N = SPAN / 128 in {2, 1}):
//   [0 .. 31]                  uint16_t d[16]               : IEEE FP16 row scales for rows 0..15 (LE)
//   [32 .. 32 + SC_N*896 - 1]  SC_N chunks of 16 x 56 B     : per-row circular 448-bit (14 x u32 LE) 7-bit/pair stream
//
// Zero-table packed 4-way SIMD Irwin-Hall-4 decoder (exact across GPU IMMA/dp4a, AVX2 VPMADDUBSW, scalar):
//   p0 = s * 0xAA73876Bu,  p1 = s * 0xC3CCD12Du   (uses exclusively upper 16 bits [31:16])
//   u0 = nibble7(p0) + nibble6(p0) + nibble5(p0) + nibble4(p0)   in [0..60]
//   u1 = nibble7(p1) + nibble6(p1) + nibble5(p1) + nibble4(p1)   in [0..60]
//   w0 = d * ((float)u0 - 30.0f),  w1 = d * ((float)u1 - 30.0f)
//   Bias (-30.0f) cancels once per 128-col chunk in 1 FMA using Q8_1's s_x: fmaf(s_x, -30.0f, (float)dp * d_x).

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define AIF35_V3_SLAB_ROWS       16
#define AIF35_V3_CHUNK_K         128
#define AIF35_V3_SCALE_BYTES     32
#define AIF35_V3_CHUNK_BYTES     896
#define AIF35_V3_ROW_CHUNK_BYTES 56
#define AIF35_V3_ROW_CHUNK_WORDS 14
#define AIF35_V3_SPAN256_BYTES   1824
#define AIF35_V3_SPAN128_BYTES   928
#define AIF35_V3_IH4_MUL_A       0xAA73876Bu
#define AIF35_V3_IH4_MUL_B       0xC3CCD12Du
#define AIF35_V3_IH4_LEVELS      61
#define AIF35_V3_IH4_BIAS        30.0f
#define AIF35_V3_ROLL            31

#ifdef __cplusplus
extern "C" {
#endif

static inline bool ggml_is_aif35_v3(enum ggml_type type) {
    return type == GGML_TYPE_AIF35_V3 || type == GGML_TYPE_AIF35_V3_128;
}

static inline int ggml_aif35_v3_span(enum ggml_type type) {
    if (type == GGML_TYPE_AIF35_V3)     return 256;
    if (type == GGML_TYPE_AIF35_V3_128) return 128;
    return 0;
}

// Column pair permutation within a 128-col chunk: bitstream pair p in [0..63] -> logical colpair in [0..63].
// Identical to AIF25_V3 so rotated Q8_1 activation layouts are 100% shared.
static inline int ggml_aif35_v3_pair_to_colpair(int p) {
    const int t  = p >> 4;
    const int kg = (p >> 2) & 3;
    const int h  = (p >> 1) & 1;
    const int q  = p & 1;
    return kg * 16 + h * 8 + t * 2 + q;
}

// Decode a single 16-bit trellis state into two unsigned [0..60] Irwin-Hall-4 levels.
static inline void ggml_aif35_v3_decode_state_u8(uint32_t s, uint8_t * u0, uint8_t * u1) {
    const uint32_t s16 = s & 0xFFFFu;
    const uint32_t p0  = s16 * AIF35_V3_IH4_MUL_A;
    const uint32_t p1  = s16 * AIF35_V3_IH4_MUL_B;
    *u0 = (uint8_t) (((p0 >> 28) & 15u) + ((p0 >> 24) & 15u) + ((p0 >> 20) & 15u) + ((p0 >> 16) & 15u));
    *u1 = (uint8_t) (((p1 >> 28) & 15u) + ((p1 >> 24) & 15u) + ((p1 >> 20) & 15u) + ((p1 >> 16) & 15u));
}

// Bytes of one 16-row slab with row length K (ggml_row_size(type, K) * 16), or 0 if invalid.
GGML_API size_t ggml_aif35_v3_slab_nbytes(enum ggml_type type, int64_t K);

// Validate raw AIF35_V3 / AIF35_V3_128 slab bytes (size multiple and finite FP16 scales; rejects NaN/Inf).
GGML_API bool ggml_aif35_v3_validate_data(enum ggml_type type, const void * data, size_t nbytes);

// Quantize one 16-row original-basis FP32 slab [16, K] into dst_slab using ROLL=31 circular tail-biting Viterbi.
GGML_API bool ggml_aif35_v3_quantize_slab(enum ggml_type type, const float * x, int64_t K, void * dst_slab, size_t nbytes);

// Dequantize slab g (rows 16*g .. 16*g+15) into y_rot[16, K] in the ROTATED basis.
GGML_API bool ggml_aif35_v3_dequantize_slab_rotated(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y_rot);

// Dequantize slab g (rows 16*g .. 16*g+15) into y[16, K] in the ORIGINAL basis (inverse H256/H128 applied).
GGML_API bool ggml_aif35_v3_dequantize_slab(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y);

// Rotate original-basis FP32 vector x[K] with H256 (AIF35_V3) or H128 (AIF35_V3_128) and pack into AVX2 order.
GGML_API bool ggml_aif35_v3_rotate_pack_x_f32(enum ggml_type type, const float * x, int64_t K, float * x_rot_packed);

// Rotate original-basis FP32 vector x[K] with H256/H128, quantize each 128-element chunk to Q8_1, and pack int8_t.
GGML_API bool ggml_aif35_v3_rotate_pack_x_q8_1(
        enum ggml_type type, const float * x, int64_t K,
        int8_t * x_q8_packed, float * x_d, float * x_s);

// Chunk quantizers registered in ggml_quantize_chunk (nrows must be a multiple of 16).
GGML_API size_t quantize_aif35_v3    (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_aif35_v3_128(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

#ifdef __cplusplus
}
#endif
