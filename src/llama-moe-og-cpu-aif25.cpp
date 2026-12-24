#include "llama-moe-og-cpu-aif25.h"

#include "ggml-aif25v3.h"

#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define CSA_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define CSA_T2
#define CSA_T5
#define CSA_INL __forceinline
#else
#define CSA_T2  __attribute__((target("avx2,fma")))
#define CSA_T5  __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")))
#define CSA_INL inline __attribute__((always_inline))
#endif
#else
#define CSA_X86 0
#endif

// A 128-column row chunk is 40 bytes = 320 bits. State p (0..63) is the 16 bits starting at bit 5p
// (circular) and holds two weights. Both kernels decode states in natural order into one 16-bit
// lane each (byte 0 = second weight, byte 1 = first weight), and reorder the packed activations
// once per chunk to match, so the weight decode needs no shuffles afterwards.

bool llama_moe_og_cs_aif25_has(llama_moe_og_cs_isa isa) {
    if (isa == LLAMA_MOE_OG_CS_ISA_REF) {
        return true;
    }
#if CSA_X86
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 1);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool fma     = (r[2] & (1 << 12)) != 0;
    const unsigned long long xcr0 = osxsave ? _xgetbv(0) : 0;
    __cpuidex(r, 7, 0);
    const bool avx2 = fma && (r[1] & (1 << 5)) != 0 && (xcr0 & 0x6) == 0x6;
    if (isa == LLAMA_MOE_OG_CS_ISA_AVX2) {
        return avx2;
    }
    const unsigned need_b = (1u << 16) | (1u << 30) | (1u << 31); // F, BW, VL
    return avx2 && (xcr0 & 0xE6) == 0xE6 && ((unsigned) r[1] & need_b) == need_b &&
           (r[2] & (1 << 1)) != 0 /* VBMI */ && (r[2] & (1 << 11)) != 0 /* VNNI */;
#else
    __builtin_cpu_init();
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (isa == LLAMA_MOE_OG_CS_ISA_AVX2) {
        return avx2;
    }
    return avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512vnni");
#endif
#else
    return false;
#endif
}

llama_moe_og_cs_isa llama_moe_og_cs_aif25_pick() {
    // Off unless asked for: the kernels are bit-identical, but a cheaper probe makes the pool take more
    // experts, and the effect of that on the real model is not settled.
    int cap = LLAMA_MOE_OG_CS_ISA_REF;
    if (const char * v = std::getenv("GGML_MOE_CPU_SPLIT_AIF25_ISA"); v && *v) {
        if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "avx512") == 0) { cap = LLAMA_MOE_OG_CS_ISA_AVX512; }
        else if (std::strcmp(v, "avx2") == 0) { cap = LLAMA_MOE_OG_CS_ISA_AVX2; }
    }
    while (cap > LLAMA_MOE_OG_CS_ISA_REF && !llama_moe_og_cs_aif25_has((llama_moe_og_cs_isa) cap)) {
        --cap;
    }
    return (llama_moe_og_cs_isa) cap;
}

const char * llama_moe_og_cs_aif25_isa_name(llama_moe_og_cs_isa isa) {
    return isa == LLAMA_MOE_OG_CS_ISA_AVX512 ? "avx512-vbmi-vnni" : isa == LLAMA_MOE_OG_CS_ISA_AVX2 ? "avx2" : "ref";
}

#if CSA_X86
namespace {

// Spans stream contiguously; an up pass has only a few per slab, so look ahead in bytes, across slabs.
constexpr size_t PREFETCH_AHEAD = 2048;

// Fold the integer dots of rows r..r+3 for one chunk into acc. Rows with a zero scale are left untouched.
CSA_T2 CSA_INL void fold4(__m128i dp, __m128 d, float xd, float xs, float * acc) {
    const __m128 val = _mm_fmadd_ps(_mm_set1_ps(xs), _mm_set1_ps(-AIF25_V3_IH3_BIAS),
                                    _mm_mul_ps(_mm_cvtepi32_ps(dp), _mm_set1_ps(xd)));
    const __m128 a  = _mm_loadu_ps(acc);
    const __m128 nz = _mm_cmp_ps(d, _mm_setzero_ps(), _CMP_NEQ_UQ);
    _mm_storeu_ps(acc, _mm_blendv_ps(a, _mm_fmadd_ps(d, val, a), nz));
}

CSA_INL void load_scales(const uint8_t * blk, float (&d)[AIF25_V3_SLAB_ROWS]) {
    for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
        uint16_t h;
        std::memcpy(&h, blk + 2 * r, sizeof(h));
        const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
        const uint32_t exp  = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x3FFu;
        float f;
        if (exp == 0) {
            f = (float) mant * 0x1.0p-24f;
            if (sign) { f = -f; }
        } else {
            const uint32_t u = sign | (exp == 31 ? 0x7F800000u : (exp + 112u) << 23) | (mant << 13);
            std::memcpy(&f, &u, sizeof(f));
        }
        d[r] = f;
    }
}

template <int NT>
CSA_INL bool any_scale(const float * const * xd, int64_t first, int n) {
    for (int64_t c = first; c < first + n; ++c) {
        for (int t = 0; t < NT; ++t) {
            if (xd[t][c] != 0.0f) { return true; }
        }
    }
    return false;
}

CSA_INL void prefetch_span(const uint8_t * p, size_t n) {
    for (size_t off = 0; off < n; off += 64) {
        _mm_prefetch((const char *) p + off, _MM_HINT_T0);
    }
}

// ---------------------------------------------------------------------------------- AVX2

// 16 states (two 10-byte groups, one per 128-bit lane) -> 32 weights.
CSA_T2 CSA_INL __m256i decode32_avx2(__m128i lo10, __m128i hi10) {
    const __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(lo10), hi10, 1);
    // 8 states span 5 bytes; state j starts at byte {0,0,1,1,2,3,3,4}, bit {0,5,2,7,4,1,6,3}
    const __m256i sel0 = _mm256_setr_epi8(
        0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5,
        0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5);
    const __m256i sel1 = _mm256_add_epi8(sel0, _mm256_set1_epi8(1));
    const __m256i mul  = _mm256_setr_epi16(256, 8, 64, 2, 16, 128, 4, 32, 256, 8, 64, 2, 16, 128, 4, 32);
    const __m256i s = _mm256_or_si256(
        _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, sel0), mul), 8),
        _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, sel1), mul), _mm256_set1_epi16((short) 0xFF00)));
    // 32-bit product s * MUL as two 16-bit halves
    const __m256i ml = _mm256_set1_epi16((short) (AIF25_V3_IH3_MUL & 0xFFFFu));
    const __m256i mh = _mm256_set1_epi16((short) (AIF25_V3_IH3_MUL >> 16));
    const __m256i lo = _mm256_mullo_epi16(s, ml);
    const __m256i hi = _mm256_add_epi16(_mm256_mulhi_epu16(s, ml), _mm256_mullo_epi16(s, mh));
    const __m256i f  = _mm256_set1_epi8(0x0F);
    const __m256i nb = _mm256_add_epi8(_mm256_and_si256(hi, f), _mm256_and_si256(_mm256_srli_epi16(hi, 4), f));
    const __m256i b1 = _mm256_or_si256(_mm256_srli_epi16(lo, 12), _mm256_and_si256(lo, _mm256_set1_epi16(0x0F00)));
    return _mm256_add_epi8(nb, b1);
}

// One 40-byte row chunk -> 128 weights. Never reads outside the 40 bytes.
CSA_T2 CSA_INL void decode_row_avx2(const uint8_t * rp, __m256i (&w)[4]) {
    const __m128i head = _mm_loadu_si128((const __m128i *) rp);
    const __m128i tail = _mm_loadu_si128((const __m128i *) (rp + 24));
    w[0] = decode32_avx2(head, _mm_loadu_si128((const __m128i *) (rp + 5)));
    w[1] = decode32_avx2(_mm_loadu_si128((const __m128i *) (rp + 10)), _mm_loadu_si128((const __m128i *) (rp + 15)));
    w[2] = decode32_avx2(_mm_loadu_si128((const __m128i *) (rp + 20)), _mm_bsrli_si128(tail, 1));
    // last group: bytes 35..39 followed by the row's first bytes (the stream is circular)
    w[3] = decode32_avx2(_mm_bsrli_si128(tail, 6), _mm_alignr_epi8(head, tail, 11));
}

template <int NT>
CSA_T2 void slab_avx2(int span, const uint8_t * slab, int64_t K, const int8_t * const * xq,
        const float * const * xd, const float * const * xs, float * const * os, bool skip_zero) {
    const int     sc_n   = span / AIF25_V3_CHUNK_K;
    const size_t  blk_b  = span == 256 ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const __m256i swap = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    const __m256i ones = _mm256_set1_epi16(1);
    float acc[NT][AIF25_V3_SLAB_ROWS] = {};

    for (int64_t sp = 0; sp < n_span; ++sp) {
        if (skip_zero && !any_scale<NT>(xd, sp * sc_n, sc_n)) { continue; }
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        prefetch_span(blk + PREFETCH_AHEAD, blk_b); // may point past the tensor: a hint, never a fault
        float d[AIF25_V3_SLAB_ROWS];
        load_scales(blk, d);
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ci = sp * sc_n + ch;
            if (skip_zero && !any_scale<NT>(xd, ci, 1)) { continue; }
            __m256i x[NT][4];
            for (int t = 0; t < NT; ++t) {
                for (int q = 0; q < 4; ++q) {
                    const __m256i v = _mm256_loadu_si256((const __m256i *) (xq[t] + ci * 128 + q * 32));
                    x[t][q] = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(v, 0xD8), swap);
                }
            }
            const uint8_t * cp = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            for (int r0 = 0; r0 < AIF25_V3_SLAB_ROWS; r0 += 4) {
                __m256i p[NT][4];
                for (int i = 0; i < 4; ++i) {
                    __m256i w[4];
                    decode_row_avx2(cp + (size_t) (r0 + i) * AIF25_V3_ROW_CHUNK_BYTES, w);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i a = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], x[t][0]), _mm256_maddubs_epi16(w[1], x[t][1]));
                        const __m256i b = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], x[t][2]), _mm256_maddubs_epi16(w[3], x[t][3]));
                        p[t][i] = _mm256_add_epi32(_mm256_madd_epi16(a, ones), _mm256_madd_epi16(b, ones));
                    }
                }
                const __m128 dv = _mm_loadu_ps(d + r0);
                for (int t = 0; t < NT; ++t) {
                    const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[t][0], p[t][1]), _mm256_hadd_epi32(p[t][2], p[t][3]));
                    fold4(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)), dv, xd[t][ci], xs[t][ci], acc[t] + r0);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) { std::memcpy(os[t], acc[t], sizeof(acc[t])); }
}

// ---------------------------------------------------------------------------------- AVX-512

struct tables512 {
    alignas(64) uint8_t gather[2][64]; // 8 source bytes per group of 4 states
    alignas(64) uint8_t shift[2][64];  // multishift bit offsets
    alignas(64) uint8_t order[2][64];  // packed activations -> natural state order
    tables512() {
        static const int slot_of[4] = { 0, 2, 1, 3 }; // self-inverse
        for (int h = 0; h < 2; ++h) {
            for (int g = 0; g < 8; ++g) {
                const int bit = (h * 32 + g * 4) * 5;
                for (int m = 0; m < 8; ++m) { gather[h][g * 8 + m] = (uint8_t) (((bit >> 3) + m) % AIF25_V3_ROW_CHUNK_BYTES); }
                for (int j = 0; j < 4; ++j) {
                    shift[h][g * 8 + 2 * j + 0] = (uint8_t) ((bit & 7) + 5 * j);
                    shift[h][g * 8 + 2 * j + 1] = (uint8_t) ((bit & 7) + 5 * j + 8);
                }
            }
            for (int i = 0; i < 64; ++i) {
                const int block = i / 32, slot = (i / 8) % 4, byte = i % 8;
                order[h][i] = (uint8_t) (h * 64 + block * 32 + slot_of[slot] * 8 + (byte ^ 1));
            }
        }
    }
};

CSA_T5 CSA_INL __m512i decode64_512(__m512i raw, __m512i gather, __m512i shift) {
    const __m512i s  = _mm512_multishift_epi64_epi8(shift, _mm512_permutexvar_epi8(gather, raw));
    const __m512i ml = _mm512_set1_epi16((short) (AIF25_V3_IH3_MUL & 0xFFFFu));
    const __m512i mh = _mm512_set1_epi16((short) (AIF25_V3_IH3_MUL >> 16));
    const __m512i lo = _mm512_mullo_epi16(s, ml);
    const __m512i hi = _mm512_add_epi16(_mm512_mulhi_epu16(s, ml), _mm512_mullo_epi16(s, mh));
    const __m512i f  = _mm512_set1_epi8(0x0F);
    const __m512i nb = _mm512_add_epi8(_mm512_and_si512(hi, f), _mm512_and_si512(_mm512_srli_epi16(hi, 4), f));
    const __m512i b1 = _mm512_or_si512(_mm512_srli_epi16(lo, 12), _mm512_and_si512(lo, _mm512_set1_epi16(0x0F00)));
    return _mm512_add_epi8(nb, b1);
}

// [sum(a), sum(b), sum(c), sum(d)]
CSA_T5 CSA_INL __m128i hsum4_512(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    const __m512i q  = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
    const __m256i y  = _mm256_add_epi32(_mm512_castsi512_si256(q), _mm512_extracti64x4_epi64(q, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
}

template <int NT>
CSA_T5 void slab_avx512(int span, const uint8_t * slab, int64_t K, const int8_t * const * xq,
        const float * const * xd, const float * const * xs, float * const * os, bool skip_zero) {
    static const tables512 T;
    const int     sc_n   = span / AIF25_V3_CHUNK_K;
    const size_t  blk_b  = span == 256 ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const __mmask64 m40  = (1ULL << AIF25_V3_ROW_CHUNK_BYTES) - 1;
    const __m512i g0 = _mm512_load_si512(T.gather[0]), g1 = _mm512_load_si512(T.gather[1]);
    const __m512i s0 = _mm512_load_si512(T.shift[0]),  s1 = _mm512_load_si512(T.shift[1]);
    const __m512i o0 = _mm512_load_si512(T.order[0]),  o1 = _mm512_load_si512(T.order[1]);
    float acc[NT][AIF25_V3_SLAB_ROWS] = {};

    for (int64_t sp = 0; sp < n_span; ++sp) {
        if (skip_zero && !any_scale<NT>(xd, sp * sc_n, sc_n)) { continue; }
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        prefetch_span(blk + PREFETCH_AHEAD, blk_b); // may point past the tensor: a hint, never a fault
        float d[AIF25_V3_SLAB_ROWS];
        load_scales(blk, d);
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ci = sp * sc_n + ch;
            if (skip_zero && !any_scale<NT>(xd, ci, 1)) { continue; }
            __m512i x0[NT], x1[NT];
            for (int t = 0; t < NT; ++t) {
                const __m512i a = _mm512_loadu_si512(xq[t] + ci * 128);
                const __m512i b = _mm512_loadu_si512(xq[t] + ci * 128 + 64);
                x0[t] = _mm512_permutex2var_epi8(a, o0, b);
                x1[t] = _mm512_permutex2var_epi8(a, o1, b);
            }
            const uint8_t * cp = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            for (int r0 = 0; r0 < AIF25_V3_SLAB_ROWS; r0 += 4) {
                __m512i p[NT][4];
                for (int i = 0; i < 4; ++i) {
                    const __m512i raw = _mm512_maskz_loadu_epi8(m40, cp + (size_t) (r0 + i) * AIF25_V3_ROW_CHUNK_BYTES);
                    const __m512i w0 = decode64_512(raw, g0, s0);
                    const __m512i w1 = decode64_512(raw, g1, s1);
                    for (int t = 0; t < NT; ++t) {
                        p[t][i] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, x0[t]), w1, x1[t]);
                    }
                }
                const __m128 dv = _mm_loadu_ps(d + r0);
                for (int t = 0; t < NT; ++t) {
                    fold4(hsum4_512(p[t][0], p[t][1], p[t][2], p[t][3]), dv, xd[t][ci], xs[t][ci], acc[t] + r0);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) { std::memcpy(os[t], acc[t], sizeof(acc[t])); }
}

} // namespace
#endif // CSA_X86

void llama_moe_og_cs_aif25_dot(
        llama_moe_og_cs_isa isa, int span, const uint8_t * slab, int64_t K, int nt,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * os, bool skip_zero) {
#if CSA_X86
    using fn = void (*)(int, const uint8_t *, int64_t, const int8_t * const *,
                        const float * const *, const float * const *, float * const *, bool);
    static const fn f2[4] = { slab_avx2<1>, slab_avx2<2>, slab_avx2<3>, slab_avx2<4> };
    static const fn f5[4] = { slab_avx512<1>, slab_avx512<2>, slab_avx512<3>, slab_avx512<4> };
    if (nt >= 1 && nt <= 4) {
        (isa == LLAMA_MOE_OG_CS_ISA_AVX512 ? f5 : f2)[nt - 1](span, slab, K, xq, xd, xs, os, skip_zero);
    }
#else
    (void) isa; (void) span; (void) slab; (void) K; (void) nt; (void) xq; (void) xd; (void) xs; (void) os; (void) skip_zero;
#endif
}
