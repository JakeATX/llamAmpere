#pragma once

// AIF25_V3 (IH3-4b): Zero-SMEM, Zero-Table Packed 4-Way SIMD Irwin-Hall 2.5-Bit Format
//   - GGML_TYPE_AIF25_V3     (SPAN=256, H256): 1,312 B per 16x256 slab (82 B/row, 2.5625 bpw), K % 256 == 0
//   - GGML_TYPE_AIF25_V3_128 (SPAN=128, H128):   672 B per 16x128 slab (42 B/row, 2.6250 bpw), K % 128 == 0
//
// Wire layout per 16 x SPAN block (SC_N = SPAN / 128 in {2, 1}):
//   [0 .. 31]                  uint16_t d[16]               : IEEE FP16 row scales for rows 0..15 (LE)
//   [32 .. 32 + SC_N*640 - 1]  SC_N chunks of 16 x 40 B     : per-row circular 320-bit (10 x u32 LE) 5-bit/pair stream
//
// Zero-table 12-op packed 4-way SIMD Irwin-Hall decoder (exact across GPU dp4a/IMMA, AVX2 VPMADDUBSW, scalar):
//   s  = (f >> (5*j)) & 0xFFFFu
//   p  = s * 0x87D8D12Du   (uses exclusively p[31:8]; zero use of weak low byte p[7:0])
//   b3 = (p >> 24) & 0xFFu, b2 = (p >> 16) & 0xFFu, b1 = (p >> 8) & 0xFFu
//   u0 = (b3 & 15) + (b3 >> 4) + (b1 & 15)   in [0..45]
//   u1 = (b2 & 15) + (b2 >> 4) + (b1 >> 4)   in [0..45]
//   w0 = d * ((float)u0 - 22.5f),  w1 = d * ((float)u1 - 22.5f)
//   Bias (-22.5f) cancels once per 128-col chunk in 1 FMA using Q8_1's s_x: fmaf(s_x, -22.5f, (float)dp * d_x).

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define AIF25_V3_SLAB_ROWS       16
#define AIF25_V3_CHUNK_K         128
#define AIF25_V3_SCALE_BYTES     32
#define AIF25_V3_CHUNK_BYTES     640
#define AIF25_V3_ROW_CHUNK_BYTES 40
#define AIF25_V3_SPAN256_BYTES   1312
#define AIF25_V3_SPAN128_BYTES   672
#define AIF25_V3_IH3_MUL         0x87D8D12Du
#define AIF25_V3_IH3_LEVELS      46
#define AIF25_V3_IH3_BIAS        22.5f
#define AIF25_V3_ROLL            31

#ifdef __cplusplus
extern "C" {
#endif

static inline bool ggml_is_aif25_v3(enum ggml_type type) {
    return type == GGML_TYPE_AIF25_V3 || type == GGML_TYPE_AIF25_V3_128;
}

static inline int ggml_aif25_v3_span(enum ggml_type type) {
    if (type == GGML_TYPE_AIF25_V3)     return 256;
    if (type == GGML_TYPE_AIF25_V3_128) return 128;
    return 0;
}

// Column pair permutation within a 128-col chunk: bitstream pair p in [0..63] -> logical colpair in [0..63].
static inline int ggml_aif25_v3_pair_to_colpair(int p) {
    const int t  = p >> 4;
    const int kg = (p >> 2) & 3;
    const int h  = (p >> 1) & 1;
    const int q  = p & 1;
    return kg * 16 + h * 8 + t * 2 + q;
}

// Decode a single 16-bit trellis state into two unsigned [0..45] Irwin-Hall levels.
static inline void ggml_aif25_v3_decode_state_u8(uint32_t s, uint8_t * u0, uint8_t * u1) {
    const uint32_t p  = (s & 0xFFFFu) * AIF25_V3_IH3_MUL;
    const uint32_t b3 = (p >> 24) & 0xFFu;
    const uint32_t b2 = (p >> 16) & 0xFFu;
    const uint32_t b1 = (p >>  8) & 0xFFu;
    *u0 = (uint8_t) ((b3 & 15u) + (b3 >> 4) + (b1 & 15u));
    *u1 = (uint8_t) ((b2 & 15u) + (b2 >> 4) + (b1 >> 4));
}

// Bytes of one 16-row slab with row length K (ggml_row_size(type, K) * 16), or 0 if invalid.
GGML_API size_t ggml_aif25_v3_slab_nbytes(enum ggml_type type, int64_t K);

// Validate raw AIF25_V3 / AIF25_V3_128 slab bytes (size multiple and finite FP16 scales; rejects NaN/Inf).
GGML_API bool ggml_aif25_v3_validate_data(enum ggml_type type, const void * data, size_t nbytes);

// Quantize one 16-row original-basis FP32 slab [16, K] into dst_slab using ROLL=31 circular tail-biting Viterbi.
GGML_API bool ggml_aif25_v3_quantize_slab(enum ggml_type type, const float * x, int64_t K, void * dst_slab, size_t nbytes);

// Dequantize slab g (rows 16*g .. 16*g+15) into y_rot[16, K] in the ROTATED basis.
GGML_API bool ggml_aif25_v3_dequantize_slab_rotated(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y_rot);

// Dequantize slab g (rows 16*g .. 16*g+15) into y[16, K] in the ORIGINAL basis (inverse H256/H128 applied).
GGML_API bool ggml_aif25_v3_dequantize_slab(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y);

// Rotate original-basis FP32 vector x[K] with H256 (AIF25_V3) or H128 (AIF25_V3_128) and pack each
// 128-element chunk into AVX2 VPMADDUBSW order (t, {kg=0,2,1,3}, j=0..3) in FP32.
GGML_API bool ggml_aif25_v3_rotate_pack_x_f32(enum ggml_type type, const float * x, int64_t K, float * x_rot_packed);

// Rotate original-basis FP32 vector x[K] with H256/H128, quantize each 128-element chunk to Q8_1
// (exact match to GPU k_aif25v3_prep_q8_1), and pack int8_t in AVX2 VPMADDUBSW order.
GGML_API bool ggml_aif25_v3_rotate_pack_x_q8_1(
        enum ggml_type type, const float * x, int64_t K,
        int8_t * x_q8_packed, float * x_d, float * x_s);

// Chunk quantizers registered in ggml_quantize_chunk (nrows must be a multiple of 16).
GGML_API size_t quantize_aif25_v3    (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_aif25_v3_128(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

// CPU dot-product functions (implemented in ggml-cpu/aif25v3-avx2.cpp):
//   - dot_128_q8_scalar and dot_128_q8_avx2 produce BIT-EXACT identical int32_t sums (diff == 0).
//   - vec_dot_slab_q8_scalar and vec_dot_slab_q8_avx2 produce BIT-EXACT identical float outputs (max_diff == 0.0f).
//   - ggml_aif25_v3_vec_dot_slab_f32_scalar is the exact FP32 rotated-basis reference.
GGML_API int32_t ggml_aif25_v3_dot_128_q8_scalar(const uint32_t rp[10], const int8_t x128_packed[128]);
GGML_API int32_t ggml_aif25_v3_dot_128_q8_avx2  (const uint32_t rp[10], const int8_t x128_packed[128]);

GGML_API bool ggml_aif25_v3_vec_dot_slab_q8_scalar(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const int8_t * x_q8_packed, const float * x_d, const float * x_s, float * y16);
GGML_API bool ggml_aif25_v3_vec_dot_slab_q8_avx2(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const int8_t * x_q8_packed, const float * x_d, const float * x_s, float * y16);
GGML_API bool ggml_aif25_v3_vec_dot_slab_f32_scalar(
        enum ggml_type type, const void * data, int64_t K, int64_t g,
        const float * x_rot_packed, float * y16);

#ifdef __cplusplus
}
#endif
