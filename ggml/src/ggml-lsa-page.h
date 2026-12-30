#pragma once

// LSA compact page summaries (LLAMA_LSA_PAGE_SUM): one quantized centroid of the index keys per page of B cells,
// 2/4/8 bits per channel (16/32/64 B per page at d = 64). Shared by the CPU op, the CUDA kernels, llama and the tests.
//
// Code of channel i of a page: c = q(mu_i), mu_i = (sum of the page's B index rows)/B, with
//   2 bits: levels {-3,-1,1,3} x 0.25 (uniform step 0.5), stored u = (c + 3)/2
//   4 bits: -7..7 x 0.25, stored u = c + 8
//   8 bits: -127..127 x 1/32, stored as int8
// Word layout per group of 16 channels (one dp4a operand is 4 consecutive channels of the int8 query):
//   2 bits: 1 word, field m (bits 2m..2m+1) of byte b = channel 4m + b
//   4 bits: 2 words, word j: low nibble of byte b = channel 8j + b, high nibble = channel 8j + 4 + b
//   8 bits: 4 words, byte b of word j = channel 4j + b
// Page score of a query row q: amax = max|q|, q8 = rint(q*127/amax), score = sum(q8*c) * (amax/127) * unit * tau.
// Every float step below is one correctly rounded operation, so the CPU and CUDA results are bit-identical.

#include "ggml.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__CUDACC__)
#define GGML_LSA_PAGE_HD __host__ __device__
#else
#define GGML_LSA_PAGE_HD
#endif

// GGML_OP_LSA_BLOCK_SELECT op params for the page-summary modes (see ggml_lsa_block_select_sum for the shared slots)
enum {
    GGML_LSA_PAGE_MODE_SCORE = 3, // param 5: dst F32 [nbs, T] = page scores of q (src 0) against the summary (src 5)
    GGML_LSA_PAGE_MODE_WRITE = 4, // param 5: dst = view of the summary; rebuild the pages listed in src 1 (I32) or, without
                                  // src 1, the first param 1 pages, from the index rows in src 0
    GGML_LSA_PAGE_SUM_MODE   = 3, // param 8 with param 5 = 2 (summary select): src 5 holds packed page summaries
    GGML_LSA_PAGE_P_BITS     = 9, // param 9: bits per channel (2, 4, 8)
    GGML_LSA_PAGE_P_NFULL    = 1, // param 1 of the writer: page count of a full rebuild
    GGML_LSA_PAGE_WARPS      = 4, // rows r = w, w + 4, ... of a page are summed by lane group w (fixed sum order)
    GGML_LSA_PAGE_MODE_RERANK = 5, // param 5: sub-page candidates (param 7 = multiple of kb), final pick by exact Q8 logsumexp
    GGML_LSA_PAGE_P_SUB      = 14, // param 14: sub-page summary format (GGML_LSA_SUB8_N = 8 sub-page centroids per page,
                                   // GGML_LSA_PAGE_FMT_BOX4 / _HYB below), 0 = one centroid per page. Params 10..13 of
                                   // select nodes belong to the resident bonus (10 bonus, 11 cells, 12 test table) and the
                                   // slice quota (13), so the format keeps its own slot.
};

// LLAMA_LSA_PAGE_SUM=256: 8 sub-pages of 16 cells per 128-cell page, d = 64 INT4 channels each (the 4-bit code and
// nibble layout above) = 8 words per sub-page, 64 words (256 B) per page; tensor I32 [64, n_pages, n_head]. Channel sum
// of a sub-page: one fmaf chain over its 16 rows in order, x = sum*0.25 (exact). Page score = the best sub-page's score.
enum {
    GGML_LSA_SUB8_N    = 8,
    GGML_LSA_SUB8_ROWS = 16,
    GGML_LSA_SUB8_D    = 64,
    GGML_LSA_SUB8_W    = 8,  // words per sub-page
};

// LLAMA_LSA_PAGE_SUM=272: 4 sub-pages of 32 cells per 128-cell page, each an outward-rounded INT4 box of its d = 64
// channels on its own fp16 scale s (rounded up, then raised until 7*s >= max |x| over the sub-page): lo = floor(min/s),
// hi = ceil(max/s), clamped to -7..7, one step further out when the product misses the bound; stored u = c + 8 in the
// 4-bit nibble layout. Words 0..1: the 4 fp16 scales (sub-page s in half s of word s/2), words 2..3 zero; sub-page s:
// lo in words 4 + 16 s .. 11 + 16 s, hi in words 12 + 16 s .. 19 + 16 s. 68 words (272 B) per page.
// Box score of a query row (q8, f of ggml_lsa_page_quant_q with bits 4) per sub-page:
//   ub  = (sum(q8 > 0 ? q8*hi : q8*lo) * s) * 4f,  mid = (sum(q8*(lo + hi)) * s) * 2f
// page ub / mid = max over the sub-pages. Select score: z-max fusion of the page ub and mid (ggml_lsa_zmax_ref).
// LLAMA_LSA_PAGE_SUM=528: the 256 B sub-page centroids (words 0..63) then the 272 B box (words 64..131); select score:
// z-max fusion of the page ub and the best sub-page centroid score.
enum {
    GGML_LSA_BOX4_N    = 4,
    GGML_LSA_BOX4_ROWS = 32,
    GGML_LSA_BOX4_W    = 68,  // words per page
    GGML_LSA_HYB_W     = GGML_LSA_SUB8_N*GGML_LSA_SUB8_W + GGML_LSA_BOX4_W,
    GGML_LSA_PAGE_FMT_BOX4 = 4,  // GGML_LSA_PAGE_P_SUB value of the box summary nodes
    GGML_LSA_PAGE_FMT_HYB  = 12, // GGML_LSA_PAGE_P_SUB value of the hybrid summary nodes (GGML_LSA_SUB8_N = sub-page centroids only)
    GGML_LSA_Z_LANES   = 1024,   // z-max statistics: fixed lane count of the sum order
};

GGML_LSA_PAGE_HD static inline bool ggml_lsa_page_bits_ok(int bits) {
    return bits == 2 || bits == 4 || bits == 8;
}

// channels must fill whole 16-byte groups: d % 64 == 0 for 2 bits; d <= 256 keeps the CUDA kernels in registers
GGML_LSA_PAGE_HD static inline bool ggml_lsa_page_dim_ok(int64_t d, int bits) {
    return ggml_lsa_page_bits_ok(bits) && d > 0 && d <= 256 && (d*bits) % 128 == 0;
}

GGML_LSA_PAGE_HD static inline int ggml_lsa_page_words(int64_t d, int bits) {
    return (int) (d*bits/32);
}

// step of the code grid in units of mu (2 bits: the code is the floor of mu/0.5)
GGML_LSA_PAGE_HD static inline float ggml_lsa_page_inv_step(int bits) {
    return bits == 2 ? 2.0f : bits == 4 ? 4.0f : 32.0f;
}

// value of one code unit: c*unit is the dequantized centroid channel
GGML_LSA_PAGE_HD static inline float ggml_lsa_page_unit(int bits) {
    return bits == 8 ? 1.0f/32.0f : 0.25f;
}

// offset between the stored field u and the signed code: c = mul*u - off
GGML_LSA_PAGE_HD static inline int ggml_lsa_page_off(int bits) {
    return bits == 2 ? 3 : bits == 4 ? 8 : 0;
}

GGML_LSA_PAGE_HD static inline int ggml_lsa_page_mul(int bits) {
    return bits == 2 ? 2 : 1;
}

// stored field of one channel; x = (channel sum over the page) * (inv_step/B), one rounded multiply
GGML_LSA_PAGE_HD static inline uint32_t ggml_lsa_page_field(float x, int bits) {
    if (bits == 2) {
        const float f = floorf(x);
        return f < -2.0f ? 0u : f > 1.0f ? 3u : (uint32_t) ((int) f + 2);
    }
    const float r = rintf(x);
    if (bits == 4) {
        return (uint32_t) ((r < -7.0f ? -7 : r > 7.0f ? 7 : (int) r) + 8);
    }
    return (uint32_t) (uint8_t) (int8_t) (r < -127.0f ? -127 : r > 127.0f ? 127 : (int) r);
}

// word and bit offset of channel i
GGML_LSA_PAGE_HD static inline void ggml_lsa_page_pos(int i, int bits, int * word, int * shift) {
    const int g = i/16, k = i%16;
    if (bits == 2) {
        *word  = g;
        *shift = 8*(k%4) + 2*(k/4);
    } else if (bits == 4) {
        *word  = 2*g + k/8;
        *shift = 8*(k%4) + 4*((k%8)/4);
    } else {
        *word  = 4*g + k/4;
        *shift = 8*(k%4);
    }
}

// signed code of channel i
GGML_LSA_PAGE_HD static inline int ggml_lsa_page_code(const uint32_t * words, int i, int bits) {
    int w = 0, s = 0;
    ggml_lsa_page_pos(i, bits, &w, &s);
    const uint32_t m = (1u << bits) - 1u;
    const uint32_t u = (words[w] >> s) & m;
    return bits == 8 ? (int) (int8_t) (uint8_t) u : ggml_lsa_page_mul(bits)*(int) u - ggml_lsa_page_off(bits);
}

GGML_LSA_PAGE_HD static inline float ggml_lsa_page_h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    float v;
    if (e == 0) {
        v = (float) m * (1.0f/16777216.0f); // subnormal: m * 2^-24, exact
    } else if (e == 31) {
        v = m ? NAN : INFINITY;
    } else {
        union { uint32_t u; float f; } c;
        c.u = ((e + 112u) << 23) | (m << 13);
        v = c.f;
    }
    return s ? -v : v;
}

// channel i of one index row as (scale, value): the row value is scale*value, exactly as the row type defines it
GGML_LSA_PAGE_HD static inline void ggml_lsa_page_row_val(const uint8_t * row, int type, int i, float * scale, float * val) {
    if (type == GGML_TYPE_F32) {
        *scale = 1.0f;
        *val   = ((const float *) row)[i];
    } else if (type == GGML_TYPE_F16) {
        *scale = 1.0f;
        *val   = ggml_lsa_page_h2f(((const uint16_t *) row)[i]);
    } else if (type == GGML_TYPE_Q8_0) {
        const uint8_t * b = row + (i/32)*34;
        *scale = ggml_lsa_page_h2f((uint16_t) (b[0] | (b[1] << 8)));
        *val   = (float) (int8_t) b[2 + i%32];
    } else { // GGML_TYPE_Q4_0
        const uint8_t * b = row + (i/32)*18;
        const int j = i%32;
        *scale = ggml_lsa_page_h2f((uint16_t) (b[0] | (b[1] << 8)));
        *val   = (float) ((j < 16 ? (b[2 + j] & 0x0f) : (b[2 + j - 16] >> 4)) - 8);
    }
}

GGML_LSA_PAGE_HD static inline bool ggml_lsa_page_row_type_ok(int type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0;
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define GGML_LSA_FDIV(a, b) __fdiv_rn((a), (b))
#define GGML_LSA_FMUL(a, b) __fmul_rn((a), (b))
#else
#define GGML_LSA_FDIV(a, b) ((a)/(b))
#define GGML_LSA_FMUL(a, b) ((a)*(b))
#endif

// box codes of one channel (min x, max y) on scale s, stored fields u = c + 8: c*s <= x and c*s >= y exactly (the
// products are exact: 4-bit code times an 11-bit fp16 scale)
GGML_LSA_PAGE_HD static inline uint32_t ggml_lsa_box_lo(float x, float s) {
    const float f = floorf(GGML_LSA_FDIV(x, s));
    int c = f < -7.0f ? -7 : f > 7.0f ? 7 : (int) f;
    if (c > -7 && GGML_LSA_FMUL((float) c, s) > x) {
        --c;
    }
    return (uint32_t) (c + 8);
}

GGML_LSA_PAGE_HD static inline uint32_t ggml_lsa_box_hi(float y, float s) {
    const float f = ceilf(GGML_LSA_FDIV(y, s));
    int c = f < -7.0f ? -7 : f > 7.0f ? 7 : (int) f;
    if (c < 7 && GGML_LSA_FMUL((float) c, s) < y) {
        ++c;
    }
    return (uint32_t) (c + 8);
}

// eligibility of a page for a query row (the block select rule: outside the dense window and the sinks)
GGML_LSA_PAGE_HD static inline bool ggml_lsa_page_elig(float p, float qp, int B, int window, int sinks) {
    const bool inwin = (p - qp) + ((float) window - 0.5f) > 0.0f;
    const bool insnk = -p + ((float) (sinks - B) + 0.5f) > 0.0f;
    return !inwin && !insnk;
}

// host only: reference build and scoring (CPU op, state restore, tests) and the node builders

// reference page build: rows base + (page*B + r)*nb1, r < B; out = ggml_lsa_page_words(d, bits) words
static inline void ggml_lsa_page_build_ref(const uint8_t * base, size_t nb1, int type, int64_t d, int64_t B, int64_t page,
        int bits, uint32_t * out) {
    const int nw = ggml_lsa_page_words(d, bits);
    memset(out, 0, (size_t) nw*sizeof(uint32_t));
    const float f = ggml_lsa_page_inv_step(bits)/(float) B;
    for (int64_t i = 0; i < d; ++i) {
        float tot = 0.0f;
        for (int w = 0; w < GGML_LSA_PAGE_WARPS; ++w) {
            float p = 0.0f;
            for (int64_t r = w; r < B; r += GGML_LSA_PAGE_WARPS) {
                float sc, v;
                ggml_lsa_page_row_val(base + (size_t) (page*B + r)*nb1, type, (int) i, &sc, &v);
                p = fmaf(sc, v, p);
            }
            tot = w == 0 ? p : tot + p;
        }
        int wd = 0, sh = 0;
        ggml_lsa_page_pos((int) i, bits, &wd, &sh);
        out[wd] |= ggml_lsa_page_field(tot*f, bits) << sh;
    }
}

// reference sub-page build of one page: out = GGML_LSA_SUB8_N*GGML_LSA_SUB8_W words
static inline void ggml_lsa_sub8_build_ref(const uint8_t * base, size_t nb1, int type, int64_t page, uint32_t * out) {
    memset(out, 0, (size_t) GGML_LSA_SUB8_N*GGML_LSA_SUB8_W*sizeof(uint32_t));
    const float f = ggml_lsa_page_inv_step(4)/(float) GGML_LSA_SUB8_ROWS;
    for (int s = 0; s < GGML_LSA_SUB8_N; ++s) {
        for (int i = 0; i < GGML_LSA_SUB8_D; ++i) {
            float p = 0.0f;
            for (int r = 0; r < GGML_LSA_SUB8_ROWS; ++r) {
                float sc, v;
                ggml_lsa_page_row_val(base + (size_t) (page*GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS + s*GGML_LSA_SUB8_ROWS + r)*nb1,
                        type, i, &sc, &v);
                p = fmaf(sc, v, p);
            }
            int wd = 0, sh = 0;
            ggml_lsa_page_pos(i, 4, &wd, &sh);
            out[s*GGML_LSA_SUB8_W + wd] |= ggml_lsa_page_field(p*f, 4) << sh;
        }
    }
}

// fp16 bits of x rounded toward +inf (x >= 0; the CUDA writer uses __float2half_ru, both are exact roundings)
static inline uint16_t ggml_lsa_f32_to_f16_ru(float x) {
    if (!(x > 0.0f)) {
        return 0;
    }
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const int e = (int) ((u >> 23) & 0xffu) - 127;
    if (e > 15) {
        return 0x7c00u;
    }
    if (e >= -14) {
        const uint32_t m = u & 0x7fffffu;
        uint32_t h = ((uint32_t) (e + 15) << 10) | (m >> 13);
        h += (m & 0x1fffu) != 0; // a carry into the exponent is the next fp16 up
        return (uint16_t) h;
    }
    return (uint16_t) ceilf(x*16777216.0f); // subnormal fp16: units of 2^-24 (exact scaling)
}

// fp16 scale of a box with max |x| = amax: amax/7 rounded up, raised until 7*s >= amax, at most the largest finite fp16
static inline uint16_t ggml_lsa_box_scale(float amax) {
    uint16_t h = ggml_lsa_f32_to_f16_ru(fmaxf(amax/7.0f, 1e-7f));
    h = h > 0x7bffu ? (uint16_t) 0x7bffu : h;
    while (h < 0x7bffu && 7.0f*ggml_lsa_page_h2f(h) < amax) {
        ++h;
    }
    return h;
}

// reference box of one page: out = GGML_LSA_BOX4_W words
static inline void ggml_lsa_box4_build_ref(const uint8_t * base, size_t nb1, int type, int64_t page, uint32_t * out) {
    memset(out, 0, (size_t) GGML_LSA_BOX4_W*sizeof(uint32_t));
    for (int s = 0; s < GGML_LSA_BOX4_N; ++s) {
        float mn[GGML_LSA_SUB8_D], mx[GGML_LSA_SUB8_D], amax = 0.0f;
        for (int i = 0; i < GGML_LSA_SUB8_D; ++i) {
            for (int r = 0; r < GGML_LSA_BOX4_ROWS; ++r) {
                float sc, v;
                ggml_lsa_page_row_val(base + (size_t) (page*GGML_LSA_BOX4_N*GGML_LSA_BOX4_ROWS + s*GGML_LSA_BOX4_ROWS + r)*nb1,
                        type, i, &sc, &v);
                const float x = sc*v; // exact (fp16 scale times a small integer, or scale 1)
                mn[i] = r == 0 ? x : fminf(mn[i], x);
                mx[i] = r == 0 ? x : fmaxf(mx[i], x);
            }
            amax = fmaxf(amax, fmaxf(fabsf(mn[i]), fabsf(mx[i])));
        }
        const uint16_t h  = ggml_lsa_box_scale(amax);
        const float    sb = ggml_lsa_page_h2f(h);
        out[s/2] |= (uint32_t) h << (16*(s%2));
        for (int i = 0; i < GGML_LSA_SUB8_D; ++i) {
            int wd = 0, sh = 0;
            ggml_lsa_page_pos(i, 4, &wd, &sh);
            out[4 + 16*s + wd]  |= ggml_lsa_box_lo(mn[i], sb) << sh;
            out[12 + 16*s + wd] |= ggml_lsa_box_hi(mx[i], sb) << sh;
        }
    }
}

// summary words per page of a sub-page format (param GGML_LSA_PAGE_P_SUB): GGML_LSA_SUB8_N, GGML_LSA_PAGE_FMT_BOX4, GGML_LSA_PAGE_FMT_HYB
GGML_LSA_PAGE_HD static inline int ggml_lsa_sub_words(int fmt) {
    return fmt == GGML_LSA_SUB8_N ? GGML_LSA_SUB8_N*GGML_LSA_SUB8_W : fmt == GGML_LSA_PAGE_FMT_BOX4 ? GGML_LSA_BOX4_W :
        fmt == GGML_LSA_PAGE_FMT_HYB ? GGML_LSA_HYB_W : 0;
}

GGML_LSA_PAGE_HD static inline bool ggml_lsa_sub_box(int fmt) {
    return fmt == GGML_LSA_PAGE_FMT_BOX4 || fmt == GGML_LSA_PAGE_FMT_HYB;
}

// sub-page format of LLAMA_LSA_PAGE_SUM=bytes (256, 272, 528), 0 = page centroids
static inline int ggml_lsa_page_sum_fmt(int bytes) {
    return bytes == 256 ? GGML_LSA_SUB8_N : bytes == 272 ? GGML_LSA_PAGE_FMT_BOX4 : bytes == 528 ? GGML_LSA_PAGE_FMT_HYB : 0;
}

static inline const char * ggml_lsa_page_fmt_name(int fmt) {
    return fmt == GGML_LSA_SUB8_N ? "sub-page 256 B" : fmt == GGML_LSA_PAGE_FMT_BOX4 ? "dual-box 272 B" :
        fmt == GGML_LSA_PAGE_FMT_HYB ? "hybrid 528 B" : "page";
}

static inline void ggml_lsa_sub_build_ref(const uint8_t * base, size_t nb1, int type, int64_t page, int fmt, uint32_t * out) {
    if (fmt != GGML_LSA_PAGE_FMT_BOX4) {
        ggml_lsa_sub8_build_ref(base, nb1, type, page, out);
    }
    if (ggml_lsa_sub_box(fmt)) {
        ggml_lsa_box4_build_ref(base, nb1, type, page, out + (fmt == GGML_LSA_PAGE_FMT_HYB ? GGML_LSA_SUB8_N*GGML_LSA_SUB8_W : 0));
    }
}

// int8 query row and its score factor (amax/127 * unit * tau); q8 has d entries
static inline float ggml_lsa_page_quant_q(const float * q, int64_t d, int bits, float tau, int8_t * q8) {
    float amax = 0.0f;
    for (int64_t i = 0; i < d; ++i) {
        amax = fmaxf(amax, fabsf(q[i]));
    }
    if (!(amax > 0.0f)) {
        memset(q8, 0, (size_t) d);
        return 0.0f;
    }
    const float inv = 127.0f/amax;
    for (int64_t i = 0; i < d; ++i) {
        const float x = rintf(q[i]*inv);
        q8[i] = (int8_t) (x < -127.0f ? -127 : x > 127.0f ? 127 : (int) x);
    }
    const float qs = amax/127.0f;
    const float qu = qs*ggml_lsa_page_unit(bits);
    return qu*tau;
}

static inline int32_t ggml_lsa_page_dot_ref(const uint32_t * words, const int8_t * q8, int64_t d, int bits) {
    int32_t s = 0;
    for (int64_t i = 0; i < d; ++i) {
        s += (int32_t) q8[i]*ggml_lsa_page_code(words, (int) i, bits);
    }
    return s;
}

// best sub-page dot of one page (score = dot * the factor of ggml_lsa_page_quant_q with bits = 4)
static inline int32_t ggml_lsa_sub8_dot_ref(const uint32_t * words, const int8_t * q8) {
    int32_t best = 0;
    for (int s = 0; s < GGML_LSA_SUB8_N; ++s) {
        const int32_t v = ggml_lsa_page_dot_ref(words + s*GGML_LSA_SUB8_W, q8, GGML_LSA_SUB8_D, 4);
        best = s == 0 || v > best ? v : best;
    }
    return best;
}

// page ub and mid of a box (GGML_LSA_BOX4_W words) against one int8 query row; f = factor of ggml_lsa_page_quant_q, bits 4
static inline void ggml_lsa_box4_score_ref(const uint32_t * w, const int8_t * q8, float f, float * ub, float * mid) {
    const float f4 = f*4.0f, f2 = f*2.0f;
    float bu = 0.0f, bm = 0.0f;
    for (int s = 0; s < GGML_LSA_BOX4_N; ++s) {
        int32_t iu = 0, im = 0;
        for (int i = 0; i < GGML_LSA_SUB8_D; ++i) {
            const int32_t lo = ggml_lsa_page_code(w + 4 + 16*s, i, 4);
            const int32_t hi = ggml_lsa_page_code(w + 12 + 16*s, i, 4);
            const int32_t q  = q8[i];
            iu += q > 0 ? q*hi : q*lo;
            im += q*(lo + hi);
        }
        const float sb = ggml_lsa_page_h2f((uint16_t) (w[s/2] >> (16*(s%2))));
        const float u  = ((float) iu*sb)*f4;
        const float m  = ((float) im*sb)*f2;
        bu = s == 0 ? u : fmaxf(bu, u);
        bm = s == 0 ? m : fmaxf(bm, m);
    }
    *ub  = bu;
    *mid = bm;
}

// the two select-score channels of a box (ub, mid) or hybrid (ub, best sub-page centroid score) page
static inline void ggml_lsa_sub_channels_ref(const uint32_t * w, const int8_t * q8, float f, int fmt, float * c0, float * c1) {
    if (fmt == GGML_LSA_PAGE_FMT_BOX4) {
        ggml_lsa_box4_score_ref(w, q8, f, c0, c1);
        return;
    }
    float mid;
    ggml_lsa_box4_score_ref(w + GGML_LSA_SUB8_N*GGML_LSA_SUB8_W, q8, f, c0, &mid);
    *c1 = (float) ggml_lsa_sub8_dot_ref(w, q8)*f;
}

// sum of the GGML_LSA_Z_LANES lane sums p (overwritten): 32-lane groups at offsets 16..1, then the group sums at 4..1
static inline float ggml_lsa_z_tree(float * p) {
    for (int g = 0; g < GGML_LSA_Z_LANES; g += 32) {
        for (int off = 16; off >= 1; off >>= 1) {
            for (int i = 0; i < off; ++i) {
                p[g + i] = p[g + i] + p[g + i + off];
            }
        }
    }
    float w[GGML_LSA_Z_LANES/32];
    for (int g = 0; g < GGML_LSA_Z_LANES/32; ++g) {
        w[g] = p[32*g];
    }
    for (int off = GGML_LSA_Z_LANES/64; off >= 1; off >>= 1) {
        for (int i = 0; i < off; ++i) {
            w[i] = w[i] + w[i + off];
        }
    }
    return w[0];
}

// mean and population sd of x over the pages with el set: lane l adds pages l, l + GGML_LSA_Z_LANES, ... in order from
// 0 (squares of x - mean by fmaf), lane sums by ggml_lsa_z_tree; no page: 0, 0
static inline void ggml_lsa_z_stat(const float * x, const uint8_t * el, int64_t n, float * mean, float * sd) {
    float p[GGML_LSA_Z_LANES] = { 0.0f };
    int64_t cnt = 0;
    for (int64_t b = 0; b < n; ++b) {
        if (el[b]) {
            p[b % GGML_LSA_Z_LANES] = p[b % GGML_LSA_Z_LANES] + x[b];
            ++cnt;
        }
    }
    if (cnt == 0) {
        *mean = *sd = 0.0f;
        return;
    }
    const float m = ggml_lsa_z_tree(p)/(float) cnt;
    memset(p, 0, sizeof(p));
    for (int64_t b = 0; b < n; ++b) {
        if (el[b]) {
            const float d = x[b] - m;
            p[b % GGML_LSA_Z_LANES] = fmaf(d, d, p[b % GGML_LSA_Z_LANES]);
        }
    }
    *mean = m;
    *sd   = sqrtf(ggml_lsa_z_tree(p)/(float) cnt);
}

// z-max fusion of two page score channels a, b (F32 [nbs, T]): out = max((a - mean_a)*(1/(sd_a + 1e-12)), (b - mean_b)*
// (1/(sd_b + 1e-12))) + 0 (no -0), the statistics over the pages eligible for the row (cpos == NULL: every page). shared == 1
// with T > 1: one score from the row sums (in row order, from 0) over the pages eligible for any row, in row 0 and the
// other rows 0, so the select's row sum is that score. cpos: one position per page (cps = 1) or per cell (cps = B).
// Non-finite values: a page with a NaN or Inf channel value is left out of the statistics, and that channel's term is
// -Inf (both channels non-finite: the page scores -Inf, below every finite page).
static inline float ggml_lsa_z_term(float x, float m, float inv) {
    return isfinite(x) ? (x - m)*inv : -INFINITY;
}

static inline void ggml_lsa_zmax_ref(const float * a, const float * b, int64_t nbs, int64_t T, const float * cpos, int64_t cps,
        const float * qpos, int B, int window, int sinks, int shared, float * out) {
    const bool sum = shared == 1 && T > 1;
    if (nbs <= 0 || T <= 0) {
        return;
    }
    float * va = (float *) malloc((size_t) nbs*(2*sizeof(float) + 1));
    GGML_ASSERT(va != NULL);
    float   * vb = va + nbs;
    uint8_t * el = (uint8_t *) (vb + nbs);
    for (int64_t t = 0; t < (sum ? 1 : T); ++t) {
        for (int64_t p = 0; p < nbs; ++p) {
            float xa = 0.0f, xb = 0.0f;
            bool  e  = cpos == NULL;
            for (int64_t r = sum ? 0 : t; r < (sum ? T : t + 1); ++r) {
                xa = sum ? xa + a[r*nbs + p] : a[r*nbs + p];
                xb = sum ? xb + b[r*nbs + p] : b[r*nbs + p];
                e  = e || ggml_lsa_page_elig(cpos[p*cps], qpos[r], B, window, sinks);
            }
            va[p] = xa;
            vb[p] = xb;
            el[p] = e && isfinite(xa) && isfinite(xb);
        }
        float ma, sa, mb, sb;
        ggml_lsa_z_stat(va, el, nbs, &ma, &sa);
        ggml_lsa_z_stat(vb, el, nbs, &mb, &sb);
        const float ia = 1.0f/(sa + 1e-12f), ib = 1.0f/(sb + 1e-12f);
        for (int64_t p = 0; p < nbs; ++p) {
            out[t*nbs + p] = fmaxf(ggml_lsa_z_term(va[p], ma, ia), ggml_lsa_z_term(vb[p], mb, ib)) + 0.0f;
        }
    }
    if (sum) {
        memset(out + nbs, 0, (size_t) (T - 1)*nbs*sizeof(float));
    }
    free(va);
}

static inline void ggml_lsa_page_set_params(struct ggml_tensor * t, const int32_t * p, size_t n) {
    memset(t->op_params, 0, sizeof(t->op_params));
    memcpy(t->op_params, p, n*sizeof(int32_t));
    t->op = GGML_OP_LSA_BLOCK_SELECT;
}

// summary tensor: I32 [words, n_pages, n_head]
static inline struct ggml_tensor * ggml_lsa_page_new(struct ggml_context * ctx, int64_t d, int bits, int64_t n_pages, int64_t n_head) {
    return ggml_new_tensor_3d(ctx, GGML_TYPE_I32, ggml_lsa_page_words(d, bits), n_pages, n_head);
}

// writer: recompute the pages listed in ids (I32 [n], duplicates written once) or, with ids == NULL, pages [0, nfull),
// from the index rows (F32/F16/Q8_0/Q4_0 [d, >= pages*B]). Returns a view of ps ordered after the write.
static inline struct ggml_tensor * ggml_lsa_page_write(struct ggml_context * ctx, struct ggml_tensor * ps,
        struct ggml_tensor * rows, struct ggml_tensor * ids, int64_t nfull, int B, int bits) {
    struct ggml_tensor * r = ggml_view_tensor(ctx, ps);
    int32_t p[GGML_LSA_PAGE_P_BITS + 1] = { 0 };
    p[0] = B;
    p[GGML_LSA_PAGE_P_NFULL] = (int32_t) nfull;
    p[5] = GGML_LSA_PAGE_MODE_WRITE;
    p[GGML_LSA_PAGE_P_BITS] = bits;
    ggml_lsa_page_set_params(r, p, GGML_LSA_PAGE_P_BITS + 1);
    r->src[0] = rows;
    r->src[1] = ids;
    return r;
}

// page scores F32 [nbs, T] of q (F32 [d, T] contiguous)
static inline struct ggml_tensor * ggml_lsa_page_score(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, int64_t nbs, int B, int bits, float tau) {
    struct ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nbs, q->ne[1]);
    int32_t p[GGML_LSA_PAGE_P_BITS + 1] = { 0 };
    p[0] = B;
    p[5] = GGML_LSA_PAGE_MODE_SCORE;
    memcpy(&p[6], &tau, sizeof(float));
    p[GGML_LSA_PAGE_P_BITS] = bits;
    ggml_lsa_page_set_params(r, p, GGML_LSA_PAGE_P_BITS + 1);
    r->src[0] = q;
    r->src[5] = ps;
    return r;
}

// block pick from page scores (ggml_lsa_block_select_sum with the packed summary): F32 [nbs, T] 0/1
static inline struct ggml_tensor * ggml_lsa_page_select(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, struct ggml_tensor * cell_pos, struct ggml_tensor * q_pos, int64_t nbs, int B, int bits,
        float tau, int window, int sinks, int kb, int shared) {
    struct ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nbs, q->ne[1]);
    int32_t p[GGML_LSA_PAGE_P_BITS + 1] = { 0 };
    p[0] = B;
    p[1] = window;
    p[2] = sinks;
    p[3] = kb;
    p[4] = shared < 0 ? 0 : shared > 2 ? 2 : shared;
    p[5] = 2;
    memcpy(&p[6], &tau, sizeof(float));
    p[7] = 1;
    p[8] = GGML_LSA_PAGE_SUM_MODE;
    p[GGML_LSA_PAGE_P_BITS] = bits;
    ggml_lsa_page_set_params(r, p, GGML_LSA_PAGE_P_BITS + 1);
    r->src[0] = q;
    r->src[1] = cell_pos;
    r->src[2] = q_pos;
    r->src[5] = ps;
    return r;
}

// sub-page summary tensor (fmt: GGML_LSA_SUB8_N, GGML_LSA_PAGE_FMT_BOX4, GGML_LSA_PAGE_FMT_HYB) and its writer / score /
// select nodes (the page builders with param GGML_LSA_PAGE_P_SUB = fmt)
static inline struct ggml_tensor * ggml_lsa_sub_new(struct ggml_context * ctx, int fmt, int64_t n_pages, int64_t n_head) {
    return ggml_new_tensor_3d(ctx, GGML_TYPE_I32, ggml_lsa_sub_words(fmt), n_pages, n_head);
}

static inline struct ggml_tensor * ggml_lsa_sub_mark(struct ggml_tensor * t, int fmt) {
    t->op_params[GGML_LSA_PAGE_P_SUB] = fmt;
    return t;
}

static inline struct ggml_tensor * ggml_lsa_sub_write(struct ggml_context * ctx, struct ggml_tensor * ps,
        struct ggml_tensor * rows, struct ggml_tensor * ids, int64_t nfull, int fmt) {
    return ggml_lsa_sub_mark(ggml_lsa_page_write(ctx, ps, rows, ids, nfull, GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS, 4), fmt);
}

// box / hybrid: F32 [nbs, T] z-max scores per row over the pages eligible under cell_pos / q_pos (window, sinks) or, with
// cell_pos == NULL, over every page; shared = 1 (T > 1): one z-max score of the row sums of the channels in row 0 and 0 in
// the other rows (the score a shared = 1 select ranks), else per row. Sub-page centroids: the best sub-page score.
static inline struct ggml_tensor * ggml_lsa_sub_score(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, int64_t nbs, float tau, int fmt, struct ggml_tensor * cell_pos, struct ggml_tensor * q_pos,
        int window, int sinks, int shared) {
    struct ggml_tensor * r = ggml_lsa_sub_mark(ggml_lsa_page_score(ctx, q, ps, nbs, GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS, 4, tau), fmt);
    if (ggml_lsa_sub_box(fmt)) {
        r->op_params[4] = shared == 1 ? 1 : 0;
    }
    if (cell_pos && q_pos && ggml_lsa_sub_box(fmt)) {
        r->op_params[1] = window;
        r->op_params[2] = sinks;
        r->src[1] = cell_pos;
        r->src[2] = q_pos;
    }
    return r;
}

static inline struct ggml_tensor * ggml_lsa_sub_select(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, struct ggml_tensor * cell_pos, struct ggml_tensor * q_pos, int64_t nbs, float tau,
        int window, int sinks, int kb, int shared, int fmt) {
    return ggml_lsa_sub_mark(ggml_lsa_page_select(ctx, q, ps, cell_pos, q_pos, nbs, GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS, 4,
            tau, window, sinks, kb, shared), fmt);
}

// rerank pick: stage 1 keeps the mult*kb best pages per row by the summary score (select rules of the op), stage 2 scores
// the union of the rows' candidates by the logsumexp of tau*(q . index row) + mask over the page's 128 cells (index
// Q8_0 [64, >= nbs*128], mask F16/F32 [n_kv, T] or NULL) and keeps the kb best candidates of each row (gate = stage 1)
static inline struct ggml_tensor * ggml_lsa_sub_rerank(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, struct ggml_tensor * idx, struct ggml_tensor * cell_pos, struct ggml_tensor * q_pos,
        struct ggml_tensor * mask, int64_t nbs, float tau, int window, int sinks, int kb, int shared, int mult, int fmt) {
    struct ggml_tensor * r = ggml_lsa_sub_select(ctx, q, ps, cell_pos, q_pos, nbs, tau, window, sinks, kb, shared, fmt);
    r->op_params[5] = GGML_LSA_PAGE_MODE_RERANK;
    r->op_params[7] = mult < 1 ? 1 : mult;
    r->src[3] = mask;
    r->src[6] = idx;
    return r;
}

// LLAMA_LSA_PAGE_SUM=256 nodes
static inline struct ggml_tensor * ggml_lsa_sub8_new(struct ggml_context * ctx, int64_t n_pages, int64_t n_head) {
    return ggml_lsa_sub_new(ctx, GGML_LSA_SUB8_N, n_pages, n_head);
}

static inline struct ggml_tensor * ggml_lsa_sub8_write(struct ggml_context * ctx, struct ggml_tensor * ps,
        struct ggml_tensor * rows, struct ggml_tensor * ids, int64_t nfull) {
    return ggml_lsa_sub_write(ctx, ps, rows, ids, nfull, GGML_LSA_SUB8_N);
}

static inline struct ggml_tensor * ggml_lsa_sub8_score(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, int64_t nbs, float tau) {
    return ggml_lsa_sub_score(ctx, q, ps, nbs, tau, GGML_LSA_SUB8_N, NULL, NULL, 0, 0, 0);
}

static inline struct ggml_tensor * ggml_lsa_sub8_select(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, struct ggml_tensor * cell_pos, struct ggml_tensor * q_pos, int64_t nbs, float tau,
        int window, int sinks, int kb, int shared) {
    return ggml_lsa_sub_select(ctx, q, ps, cell_pos, q_pos, nbs, tau, window, sinks, kb, shared, GGML_LSA_SUB8_N);
}

static inline struct ggml_tensor * ggml_lsa_sub8_rerank(struct ggml_context * ctx, struct ggml_tensor * q,
        struct ggml_tensor * ps, struct ggml_tensor * idx, struct ggml_tensor * cell_pos, struct ggml_tensor * q_pos,
        struct ggml_tensor * mask, int64_t nbs, float tau, int window, int sinks, int kb, int shared, int mult) {
    return ggml_lsa_sub_rerank(ctx, q, ps, idx, cell_pos, q_pos, mask, nbs, tau, window, sinks, kb, shared, mult, GGML_LSA_SUB8_N);
}
