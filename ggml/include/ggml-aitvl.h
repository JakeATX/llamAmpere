#pragma once

// =================================================================================================
// Next-Gen Vernier Low-Bit Weight Formats (Ampere sm_86 native, H256 Walsh-Hadamard basis):
//
//   GGML_TYPE_AIT2V  (type 134): 2.002 bpw linear row-stream IH4_ROT_0C (K % 256 == 0, M % 16 == 0)
//     Per 16-row slab: [W_pay: 16*(K/4) B][W_tail: 16*u32][D_row: 16*f16]  (row_size = K/4 + 6 B)
//
//   GGML_TYPE_AIT25V (type 135): 2.508 bpw tail-biting V=2,k=5 IH4 trellis (K % 256 == 0, M % 16 == 0)
//     R = 512 if K % 512 == 0 else 256. L = 16 bits, K_SEG = 2048, n_seg = ceil(K / 2048).
//     Per 16-row slab: [n_blk * ((R/256)*1280) B SOA-16 words][scales: 16*n_seg*f16]
//     (row_size = (K*5)/16 + n_seg*2 B)
//
//   GGML_TYPE_AIT3V  (type 136): 3.001 bpw 2+1 Vernier IH4 + 1b planar fine (K % 256 == 0, M % 16 == 0)
//     R = 512 if K % 512 == 0 else 256. SC=1, DELTA=10, q in [0..70], centre=35.0f.
//     Per 16-row slab: [n_blk * ((R/256)*1536) B: coarse then fine][D_row: 16*f16]
//     (row_size = (K*3)/8 + 2 B)
//
//   GGML_TYPE_AIT35V (type 137): 3.502 bpw exact V=2,k=7 IH4_4b trellis (K % 256 == 0, M % 16 == 0)
//     R = 512 if K % 512 == 0 else 256. L = 18 bits, q in [0..60], centre=30.0f.
//     Per 16-row slab: [n_blk * ((R/256)*1792) B][D_row: 16*f32]
//     (row_size = (K*7)/16 + 4 B)
//
//   GGML_TYPE_AIT175V (type 138): 1.752 bpw linear-stream IH3_4BIT_D16 (gen_id=0, L=20, K % 256 == 0, M % 16 == 0)
//     Single canonical default profile: 92.81% N(0,1) / 92.35% t5+H256 @ 1.75241 bpw.
//     Per 16-row slab: [n_blk * 896 B: 384 B cw[6][16] + 512 B fw[8][16]][W_tail: 16*u32][D_row: 16*f16]
//     (row_size = (K*7)/32 + 6 B)
//
//   GGML_TYPE_AIT3V2  (type 139): 3.001 bpw tail-biting V=2,k=6 IH4_ALT trellis (K % 256 == 0, M % 16 == 0)
//     R = 512 if K % 512 == 0 else 256. L = 21 bits (S = 32,768), SOA-16 words, zero LUT, q0=b0+b2, q1=b1+b3.
//     Per 16-row slab: [n_blk * ((R/256)*1536) B: 48/24 u32/row SOA-16][D_row: 16*f16]
//     (row_size = (K*3)/8 + 2 B)
//
//   GGML_TYPE_AIT35V2 (type 140): 3.502 bpw tail-biting V=2,k=7 IH4_ALT trellis (K % 256 == 0, M % 16 == 0)
//     R = 512 if K % 512 == 0 else 256. L = 22 bits (S = 32,768), SOA-16 words, zero LUT, q0=b0+b2, q1=b1+b3.
//     Per 16-row slab: [n_blk * ((R/256)*1792) B: 56/28 u32/row SOA-16][D_row: 16*f32]
//     (row_size = (K*7)/16 + 4 B)
//
//   GGML_TYPE_AIT25V2 (type 141): 2.502 bpw tail-biting V=2,k=5 IH4_ALT trellis (K % 256 == 0, M % 16 == 0)
//     R = 512 if K % 512 == 0 else 256. L = 20 bits (S = 32,768), SOA-16 words, zero LUT, q0=b0+b2, q1=b1+b3.
//     Per 16-row slab: [n_blk * ((R/256)*1280) B SOA-16 words][D_row: 16*f32]
//     (row_size = (K*5)/16 + 4 B)
//
//   GGML_TYPE_AIT1V     (type 144): LEGACY/RETIRED type (may hold IH4_ROT_0C [0..60] or pre-split TRI-2B;
//     refused on load; re-encode as GGML_TYPE_AIT1V_T2B, type 145). Not returned by ggml_is_aitvl().
//
//   GGML_TYPE_AIT1V_T2B (type 145): 1.004 bpw tail-biting V=4,k=4 TRI-2B trellis (K % 256 == 0, M % 16 == 0)
//     R = 512 if K % 512 == 0 else 256. L = 18 bits (S = 16,384, 16 branches/step), SOA-16 words, zero LUT.
//     Each decoded code is the sum of two unsigned bytes (a_byte + b_byte), range [0..510], centre=255.0f.
//     Per 16-row slab: [n_blk * ((R/256)*512) B SOA-16 words][D_row: 16*f16]
//     (row_size = K/8 + 2 B)
//
// Every slab size is a multiple of 32 bytes (>= 16 B aligned for uint4 / cp.async.cg).
// =================================================================================================

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define AITVL_SLAB_ROWS 16

// ---- AIT2V (type 134) ----
#define AIT2V_K0            0x84C93B9Bu
#define AIT2V_K1            0xABC250A3u
#define AIT2V_CENTRE        30.0f
#define AIT2V_DEFAULT_UNIT  0.114f
#define AIT2V_ROW_META_B    6u      // 4 B tail + 2 B FP16 row scale

// ---- AIT25V (type 135) ----
#define AIT25V_L_BITS       16
#define AIT25V_MASK         ((1u << AIT25V_L_BITS) - 1u)
#define AIT25V_K_MULT       0x84C93B9Bu
#define AIT25V_K_SEG        2048
#define AIT25V_CENTRE       30.0f
#define AIT25V_DEFAULT_UNIT 0.11404f

// ---- AIT3V (type 136) ----
#define AIT3V_SC            1
#define AIT3V_DELTA         10
#define AIT3V_CENTRE        35.0f
#define AIT3V_DEFAULT_UNIT  0.0970f
#define AIT3V_K0_0          0x84C93B9Bu
#define AIT3V_K0_1          0xDF0F4D51u
#define AIT3V_K0_2          0xBFAD3181u
#define AIT3V_K0_3          0x502C00EDu
#define AIT3V_K1_0          0xABC250A3u
#define AIT3V_K1_1          0xAD595C69u
#define AIT3V_K1_2          0x8B61C719u
#define AIT3V_K1_3          0x753B4975u

// ---- AIT35V (type 137) ----
#define AIT35V_L_BITS       18
#define AIT35V_MASK         ((1u << AIT35V_L_BITS) - 1u)
#define AIT35V_CENTRE       30.0f
#define AIT35V_DEFAULT_UNIT 0.11404f
#define AIT35V_KA_0         0x9E3779B1u
#define AIT35V_KA_1         0x85EBCA77u
#define AIT35V_KA_2         0xC2B2AE3Du
#define AIT35V_KA_3         0x27D4EB2Fu
#define AIT35V_KB_0         0x165667B1u
#define AIT35V_KB_1         0xD3A2646Du
#define AIT35V_KB_2         0xFD7046C5u
#define AIT35V_KB_3         0xB55A4F09u

// ---- AIT175V (type 138, single default IH3_4BIT_D16, gen_id=0, L=20) ----
#define AIT175V_GEN_ID       0
#define AIT175V_L_BITS       20
#define AIT175V_MASK         ((1u << AIT175V_L_BITS) - 1u)
#define AIT175V_K0           0x84C93B9Bu
#define AIT175V_K1           0xABC250A3u
#define AIT175V_DELTA        16u
#define AIT175V_CENTRE       30.5f
#define AIT175V_COARSE_CTR   22.5f
#define AIT175V_DEFAULT_UNIT 0.088f
#define AIT175V_COARSE_BYTES 384u
#define AIT175V_FINE_BYTES   512u
#define AIT175V_BLOCK_BYTES  896u
#define AIT175V_ROW_META_B   6u      // 4 B tail + 2 B FP16 row scale

// ---- AIT3V2 (type 139, V=2, k=6, L=21, S=32768, IH4_ALT [0..60], 0.5 mul/wt, q0=b0+b2, q1=b1+b3) ----
#define AIT3V2_L_BITS       21
#define AIT3V2_MASK         ((1u << AIT3V2_L_BITS) - 1u)
#define AIT3V2_K_MULT       0x9E3779B9u
#define AIT3V2_CENTRE       30.0f
#define AIT3V2_SIG          9.219544f
#define AIT3V2_DEFAULT_UNIT (1.0f / (9.219544f * 0.94f))

// ---- AIT35V2 (type 140, V=2, k=7, L=22, S=32768, IH4_ALT [0..60], 0.5 mul/wt, q0=b0+b2, q1=b1+b3) ----
#define AIT35V2_L_BITS       22
#define AIT35V2_MASK         ((1u << AIT35V2_L_BITS) - 1u)
#define AIT35V2_K_MULT       0x9E3779B9u
#define AIT35V2_CENTRE       30.0f
#define AIT35V2_SIG          9.219544f
#define AIT35V2_DEFAULT_UNIT (1.0f / (9.219544f * 0.93f))

// ---- AIT25V2 (type 141, V=2, k=5, L=20, S=32768, IH4_ALT [0..60], 1-mul, q0=b0+b2, q1=b1+b3) ----
#define AIT25V2_L_BITS       20
#define AIT25V2_MASK         ((1u << AIT25V2_L_BITS) - 1u)
#define AIT25V2_K_MULT       0x9E3779B9u
#define AIT25V2_CENTRE       30.0f
#define AIT25V2_SIG          9.219544f
#define AIT25V2_DEFAULT_UNIT (1.0f / 9.219544f)

// ---- AIT1V_T2B (type 145, V=4, k=4, L=18, S=16384, TRI-2B sum of two u8 bytes [0..510], centre 255.0, 0.5 mul/wt, 1.004 bpw) ----
// Legacy GGML_TYPE_AIT1V (type 144) may hold an incompatible IH4_ROT_0C [0..60] or pre-split TRI-2B layout and is refused on load.
#define AIT1V_T2B_L_BITS       18
#define AIT1V_T2B_MASK         ((1u << AIT1V_T2B_L_BITS) - 1u)
#define AIT1V_T2B_K0           0x84C93B9Bu
#define AIT1V_T2B_K1           0xABC250A3u
#define AIT1V_T2B_CENTRE       255.0f
#define AIT1V_T2B_SIG          104.510765f
#define AIT1V_T2B_DEFAULT_UNIT (1.0f / 104.510765f)

#ifdef __cplusplus
extern "C" {
#endif

static inline bool ggml_is_aitvl(enum ggml_type type) {
    return type == GGML_TYPE_AIT2V   ||
           type == GGML_TYPE_AIT25V  ||
           type == GGML_TYPE_AIT3V   ||
           type == GGML_TYPE_AIT35V  ||
           type == GGML_TYPE_AIT175V ||
           type == GGML_TYPE_AIT3V2  ||
           type == GGML_TYPE_AIT35V2 ||
           type == GGML_TYPE_AIT25V2 ||
           type == GGML_TYPE_AIT1V_T2B;
}

static inline int ggml_aitvl_ring_k(int64_t K) {
    return (K % 512 == 0) ? 512 : 256;
}

static inline int ggml_ait25v_n_seg(int64_t K) {
    return (int) ((K + AIT25V_K_SEG - 1) / AIT25V_K_SEG);
}

// Exact byte size of one logical row (used by ggml_row_size and gguf loader).
static inline size_t ggml_aitvl_row_size(enum ggml_type type, int64_t K) {
    if (K <= 0 || (K % 256) != 0) return 0;
    switch (type) {
        case GGML_TYPE_AIT2V:  return (size_t) (K / 4) + 6u;
        case GGML_TYPE_AIT25V: return (size_t) ((K * 5) / 16) + (size_t) ggml_ait25v_n_seg(K) * 2u;
        case GGML_TYPE_AIT3V:  return (size_t) ((K * 3) / 8) + 2u;
        case GGML_TYPE_AIT35V:  return (size_t) ((K * 7) / 16) + 4u;
        case GGML_TYPE_AIT175V: return (size_t) ((K * 7) / 32) + 6u;
        case GGML_TYPE_AIT3V2:  return (size_t) ((K * 3) / 8) + 2u;
        case GGML_TYPE_AIT35V2: return (size_t) ((K * 7) / 16) + 4u;
        case GGML_TYPE_AIT25V2:   return (size_t) ((K * 5) / 16) + 4u;
        case GGML_TYPE_AIT1V_T2B: return (size_t) (K / 8) + 2u;
        default: return 0;
    }
}

// Exact byte size of one 16-row slab (multiple of 32 B for all valid K).
static inline size_t ggml_aitvl_slab_nbytes(enum ggml_type type, int64_t K) {
    return ggml_aitvl_row_size(type, K) * (size_t) AITVL_SLAB_ROWS;
}

// ---- Inline scalar decoders (shared by CPU ref and CUDA kernels) ----

static inline uint32_t ait2v_decode_q4_c(uint32_t st) {
    const uint32_t a  = st * AIT2V_K0;
    const uint32_t r  = (a >> 16) | (a << 16);
    const uint32_t b  = r * AIT2V_K1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return qa + qb;
}

static inline uint32_t ait25v_ring_state_r(const uint32_t * w_row, int step, int L, int R) {
    const int n_bits  = (R == 512) ? 1280 : 640;
    const int n_words = (R == 512) ? 40 : 20;
    const int start   = (step * 5 - (L - 5) + n_bits) % n_bits;
    const int wi      = start >> 5;
    const int sh      = start & 31;
    const uint32_t mask = (1u << L) - 1u;
    const uint32_t lo = w_row[wi];
    if (sh == 0) return lo & mask;
    const uint32_t hi = w_row[(wi + 1 == n_words) ? 0 : (wi + 1)];
    return ((lo >> sh) | (hi << (32 - sh))) & mask;
}

static inline void ait25v_decode_pair_c(uint32_t st_masked, int * w0, int * w1) {
    const uint32_t p = st_masked * AIT25V_K_MULT;
    const uint32_t s = p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
    *w0 = (int) (s & 0xFFu) + (int) ((s >> 8) & 0xFFu);
    *w1 = (int) ((s >> 16) & 0xFFu) + (int) (s >> 24);
}

static inline uint32_t ait3v_coarse_u32_c(uint32_t st, int ph) {
    static const uint32_t k0[4] = { AIT3V_K0_0, AIT3V_K0_1, AIT3V_K0_2, AIT3V_K0_3 };
    static const uint32_t k1[4] = { AIT3V_K1_0, AIT3V_K1_1, AIT3V_K1_2, AIT3V_K1_3 };
    const uint32_t a = st * k0[ph & 3];
    const uint32_t b = st * k1[ph & 3];
    return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
}

static inline void ait35v_decode_pair_c(const uint32_t * rw, int p, int L, int R, uint8_t * q0, uint8_t * q1) {
    static const uint32_t ka[4] = { AIT35V_KA_0, AIT35V_KA_1, AIT35V_KA_2, AIT35V_KA_3 };
    static const uint32_t kb[4] = { AIT35V_KB_0, AIT35V_KB_1, AIT35V_KB_2, AIT35V_KB_3 };
    const int n_words = (R == 512) ? 56 : 28;
    const int n_pairs = R / 2;
    const uint32_t mask = (1u << L) - 1u;
    const int bit = p * 7;
    const int wi  = bit >> 5;
    const int sh  = bit & 31;
    const uint32_t lo = rw[wi];
    const uint32_t hi = rw[(wi + 1 == n_words) ? 0 : (wi + 1)];
    const uint32_t f  = (sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)));
    const uint32_t s  = f & mask;
    const int ph = ((n_pairs - 1) - p) & 3;
    const uint32_t a = s * ka[ph];
    const uint32_t b = s * kb[ph];
    const uint32_t q = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
    *q0 = (uint8_t) ((q >> 16) & 0xFFu);
    *q1 = (uint8_t) ((q >> 24) & 0xFFu);
}

static inline uint32_t ait175v_umulhi_c(uint32_t a, uint32_t b) {
    return (uint32_t) (((uint64_t) a * (uint64_t) b) >> 32);
}

static inline uint32_t ait175v_coarse_q4_c(uint32_t st_masked) {
    const uint32_t a = (st_masked & AIT175V_MASK) * AIT175V_K0;
    return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (ait175v_umulhi_c(a, AIT175V_K1) & 0x0F0F0F0Fu);
}

static inline uint32_t ait175v_lin_state_c(const uint32_t * cw6, uint32_t cw_nxt0, int s) {
    const int bit = s * 3, wi = bit >> 5, sh = bit & 31;
    const uint32_t lo = cw6[wi];
    if (sh == 0) return lo & AIT175V_MASK;
    const uint32_t hi = (wi + 1 < 6) ? cw6[wi + 1] : cw_nxt0;
    return ((lo >> sh) | (hi << (32 - sh))) & AIT175V_MASK;
}

static inline uint32_t ait175v_decode_q4_c(const uint32_t * cw6, uint32_t cw_nxt0, const uint32_t * fw8, int s) {
    const uint32_t st = ait175v_lin_state_c(cw6, cw_nxt0, s);
    const uint32_t c  = ait175v_coarse_q4_c(st);
    const uint32_t fb = (fw8[s >> 3] >> (s & 7)) & 0x01010101u;
    return c + fb * AIT175V_DELTA;
}

static inline void ait3v2_decode_state_c(uint32_t st_masked, uint8_t * q0, uint8_t * q1) {
    const uint32_t p = (st_masked & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t d = p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
    *q0 = (uint8_t) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
    *q1 = (uint8_t) (((d >> 8) & 0xFFu) + (d >> 24));
}

static inline void ait3v2_decode_pair_soa_c(const uint32_t * bw_soa, int row, int p, int R, uint8_t * q0, uint8_t * q1) {
    const int n_words = (R == 512) ? 48 : 24;
    const int bit = p * 6;
    const int wi  = bit >> 5;
    const int sh  = bit & 31;
    const uint32_t lo = bw_soa[wi * AITVL_SLAB_ROWS + row];
    const uint32_t hi = bw_soa[((wi + 1 == n_words) ? 0 : (wi + 1)) * AITVL_SLAB_ROWS + row];
    const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT3V2_MASK;
    ait3v2_decode_state_c(s, q0, q1);
}

static inline void ait3v2_decode_pair_row_c(const uint32_t * rw, int p, int R, uint8_t * q0, uint8_t * q1) {
    const int n_words = (R == 512) ? 48 : 24;
    const int bit = p * 6;
    const int wi  = bit >> 5;
    const int sh  = bit & 31;
    const uint32_t lo = rw[wi];
    const uint32_t hi = rw[(wi + 1 == n_words) ? 0 : (wi + 1)];
    const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT3V2_MASK;
    ait3v2_decode_state_c(s, q0, q1);
}

static inline void ait35v2_decode_state_c(uint32_t st_masked, uint8_t * q0, uint8_t * q1) {
    const uint32_t p = (st_masked & AIT35V2_MASK) * AIT35V2_K_MULT;
    const uint32_t d = p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
    *q0 = (uint8_t) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
    *q1 = (uint8_t) (((d >> 8) & 0xFFu) + (d >> 24));
}

static inline void ait35v2_decode_pair_soa_c(const uint32_t * bw_soa, int row, int p, int R, uint8_t * q0, uint8_t * q1) {
    const int n_words = (R == 512) ? 56 : 28;
    const int bit = p * 7;
    const int wi  = bit >> 5;
    const int sh  = bit & 31;
    const uint32_t lo = bw_soa[wi * AITVL_SLAB_ROWS + row];
    const uint32_t hi = bw_soa[((wi + 1 == n_words) ? 0 : (wi + 1)) * AITVL_SLAB_ROWS + row];
    const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V2_MASK;
    ait35v2_decode_state_c(s, q0, q1);
}

static inline void ait35v2_decode_pair_row_c(const uint32_t * rw, int p, int R, uint8_t * q0, uint8_t * q1) {
    const int n_words = (R == 512) ? 56 : 28;
    const int bit = p * 7;
    const int wi  = bit >> 5;
    const int sh  = bit & 31;
    const uint32_t lo = rw[wi];
    const uint32_t hi = rw[(wi + 1 == n_words) ? 0 : (wi + 1)];
    const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V2_MASK;
    ait35v2_decode_state_c(s, q0, q1);
}

static inline void ait25v2_decode_state_c(uint32_t st_masked, uint8_t * q0, uint8_t * q1) {
    const uint32_t p = (st_masked & AIT25V2_MASK) * AIT25V2_K_MULT;
    const uint32_t d = p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
    *q0 = (uint8_t) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
    *q1 = (uint8_t) (((d >> 8) & 0xFFu) + (d >> 24));
}

static inline void ait25v2_decode_pair_soa_c(const uint32_t * bw_soa, int row, int p, int R, uint8_t * q0, uint8_t * q1) {
    const int n_words = (R == 512) ? 40 : 20;
    const int bit = p * 5;
    const int wi  = bit >> 5;
    const int sh  = bit & 31;
    const uint32_t lo = bw_soa[wi * AITVL_SLAB_ROWS + row];
    const uint32_t hi = bw_soa[((wi + 1 == n_words) ? 0 : (wi + 1)) * AITVL_SLAB_ROWS + row];
    const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V2_MASK;
    ait25v2_decode_state_c(s, q0, q1);
}

static inline void ait25v2_decode_pair_row_c(const uint32_t * rw, int p, int R, uint8_t * q0, uint8_t * q1) {
    const int n_words = (R == 512) ? 40 : 20;
    const int bit = p * 5;
    const int wi  = bit >> 5;
    const int sh  = bit & 31;
    const uint32_t lo = rw[wi];
    const uint32_t hi = rw[(wi + 1 == n_words) ? 0 : (wi + 1)];
    const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V2_MASK;
    ait25v2_decode_state_c(s, q0, q1);
}

static inline void ait1v_t2b_decode_ab_c(uint32_t st_masked, uint32_t * a_out, uint32_t * b_out) {
    const uint32_t a = (st_masked & AIT1V_T2B_MASK) * AIT1V_T2B_K0;
    const uint32_t r = (a >> 16) | (a << 16);
    const uint32_t b = r * AIT1V_T2B_K1;
    *a_out = a;
    *b_out = b;
}

static inline void ait1v_t2b_decode_i32x4_c(uint32_t st_masked, int q[4]) {
    uint32_t a, b;
    ait1v_t2b_decode_ab_c(st_masked, &a, &b);
    q[0] = (int) ( a        & 0xFFu) + (int) ( b        & 0xFFu);
    q[1] = (int) ((a >>  8) & 0xFFu) + (int) ((b >>  8) & 0xFFu);
    q[2] = (int) ((a >> 16) & 0xFFu) + (int) ((b >> 16) & 0xFFu);
    q[3] = (int) ((a >> 24) & 0xFFu) + (int) ((b >> 24) & 0xFFu);
}

static inline uint32_t ait1v_t2b_ring_state_soa_c(const uint32_t * bw_soa, int row, int step, int R) {
    const int n_words = (R == 512) ? 16 : 8;
    const int wi = step >> 3;
    const int sh = (step & 7) << 2;
    const uint32_t lo = bw_soa[wi * AITVL_SLAB_ROWS + row];
    if (sh <= 12) return (lo >> sh) & AIT1V_T2B_MASK;
    const uint32_t hi = bw_soa[((wi + 1 == n_words) ? 0 : (wi + 1)) * AITVL_SLAB_ROWS + row];
    return ((lo >> sh) | (hi << (32 - sh))) & AIT1V_T2B_MASK;
}

static inline uint32_t ait1v_t2b_ring_state_row_c(const uint32_t * rw, int step, int R) {
    const int n_words = (R == 512) ? 16 : 8;
    const int wi = step >> 3;
    const int sh = (step & 7) << 2;
    const uint32_t lo = rw[wi];
    if (sh <= 12) return (lo >> sh) & AIT1V_T2B_MASK;
    const uint32_t hi = rw[(wi + 1 == n_words) ? 0 : (wi + 1)];
    return ((lo >> sh) | (hi << (32 - sh))) & AIT1V_T2B_MASK;
}

// ---- Validation & Dequantization ----

GGML_API bool ggml_aitvl_validate_data(enum ggml_type type, const void * data, size_t nbytes, int64_t K);
GGML_API bool ggml_aitvl_dequantize_slab_rotated(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y_rot);
GGML_API bool ggml_aitvl_dequantize_slab(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y);

// ---- Reference CPU slab/chunk quantizers (used by ggml_quantize_chunk and CPU fallback) ----

GGML_API bool ggml_aitvl_quantize_slab_cpu(
        enum ggml_type type, const float * x, int64_t K, void * dst_slab, size_t nbytes);

GGML_API size_t quantize_ait2v (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait25v(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait3v (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait35v (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait175v(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait3v2 (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait35v2(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait25v2(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
GGML_API size_t quantize_ait1v_t2b(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

// Helper used by CUDA/CPU encoders to quantize a single rotated row with fast greedy/beam search.
GGML_API bool ggml_ait2v_encode_row_rotated_cpu(
        const float * x_rot, int64_t K, const float * col_w, float d_f32, int keep,
        uint8_t * out_pay, uint32_t * out_tail, float * out_q);

GGML_API bool ggml_ait25v_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q);

GGML_API bool ggml_ait3v_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32, int keep,
        uint32_t * out_cw, uint32_t * out_fw, float * out_q);

GGML_API bool ggml_ait35v_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q);

GGML_API bool ggml_ait175v_encode_row_rotated_cpu(
        const float * x_rot, int64_t K, const float * col_w, float d_f32, int keep,
        uint8_t * out_w_pay_base, int r_in, uint32_t * out_tail, float * out_q);

GGML_API bool ggml_ait3v2_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q);

GGML_API bool ggml_ait35v2_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q);

GGML_API bool ggml_ait25v2_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q);

GGML_API bool ggml_ait1v_t2b_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q);

#ifdef __cplusplus
}
#endif
