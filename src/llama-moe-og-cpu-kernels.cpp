#include "llama-moe-og-cpu-kernels.h"

#include "ggml-aif25v3.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define CSK_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define CSK_TGT_AVX2   __declspec(noinline)
#define CSK_TGT_AVX512 __declspec(noinline)
#define CSK_INL_AVX2   __forceinline
#define CSK_INL_AVX512 __forceinline
#define CSK_FINL       __forceinline
#define CSK_RESTRICT   __restrict
#else
#define CSK_TGT_AVX2   __attribute__((target("avx2,fma"), noinline))
#define CSK_TGT_AVX512 __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni"), noinline))
#define CSK_INL_AVX2   __attribute__((target("avx2,fma"), always_inline)) inline
#define CSK_INL_AVX512 __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni"), always_inline)) inline
#define CSK_FINL       inline __attribute__((always_inline))
#define CSK_RESTRICT   __restrict__
#endif
#else
#define CSK_X86 0
#define CSK_FINL       inline
#define CSK_RESTRICT
#endif

// =================================================================================================
// Runtime CPUID + OS XCR0 ISA detection
// =================================================================================================

bool llama_moe_cs_isa_supported(llama_moe_cs_isa isa) {
    if (isa == LLAMA_MOE_CS_ISA_SCALAR) {
        return true;
    }
#if CSK_X86
#if defined(_MSC_VER) && !defined(__clang__)
    int regs[4] = {};
    __cpuid(regs, 1);
    const bool has_osxsave = (regs[2] & (1 << 27)) != 0;
    const bool has_fma     = (regs[2] & (1 << 12)) != 0;
    const unsigned long long xcr0 = has_osxsave ? _xgetbv(0) : 0ULL;
    __cpuidex(regs, 7, 0);
    const bool ok_avx2 = has_fma && ((regs[1] & (1 << 5)) != 0) && ((xcr0 & 0x6ULL) == 0x6ULL);
    if (isa == LLAMA_MOE_CS_ISA_AVX2) {
        return ok_avx2;
    }
    const unsigned req_ebx = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31); // F, DQ, BW, VL
    const bool ok_avx512 = ok_avx2 && ((xcr0 & 0xE6ULL) == 0xE6ULL) &&
                           (((unsigned) regs[1] & req_ebx) == req_ebx) &&
                           ((regs[2] & (1 << 1)) != 0) &&  // VBMI
                           ((regs[2] & (1 << 11)) != 0);   // VNNI
    return ok_avx512;
#else
    __builtin_cpu_init();
    const bool ok_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (isa == LLAMA_MOE_CS_ISA_AVX2) {
        return ok_avx2;
    }
    return ok_avx2 &&
           __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512vnni");
#endif
#else
    return false;
#endif
}

llama_moe_cs_isa llama_moe_cs_isa_select(const char * env_name) {
    int cap = (int) LLAMA_MOE_CS_ISA_AVX512;
    if (env_name && *env_name) {
        if (const char * v = std::getenv(env_name); v && *v) {
            if (std::strcmp(v, "scalar") == 0 || std::strcmp(v, "ref") == 0 || std::strcmp(v, "0") == 0) {
                cap = (int) LLAMA_MOE_CS_ISA_SCALAR;
            } else if (std::strcmp(v, "avx2") == 0) {
                cap = (int) LLAMA_MOE_CS_ISA_AVX2;
            } else if (std::strcmp(v, "avx512") == 0 || std::strcmp(v, "auto") == 0) {
                cap = (int) LLAMA_MOE_CS_ISA_AVX512;
            }
        }
    }
    while (cap > (int) LLAMA_MOE_CS_ISA_SCALAR && !llama_moe_cs_isa_supported((llama_moe_cs_isa) cap)) {
        --cap;
    }
    return (llama_moe_cs_isa) cap;
}

const char * llama_moe_cs_isa_label(llama_moe_cs_isa isa) {
    switch (isa) {
        case LLAMA_MOE_CS_ISA_AVX512: return "avx512-vbmi-vnni";
        case LLAMA_MOE_CS_ISA_AVX2:   return "avx2-fma";
        default:                      return "scalar";
    }
}

const float * llama_moe_cs_e8m0_half_lut() {
    static float lut[256];
    static const bool ready = [] {
        for (int e = 0; e < 256; ++e) {
            const uint32_t bits = (e < 2) ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
            std::memcpy(&lut[e], &bits, sizeof(float));
        }
        return true;
    }();
    (void) ready;
    return lut;
}

namespace {

// =================================================================================================
// Shared FP16 conversion and constant lookup tables (register-resident in SIMD kernels)
// =================================================================================================

CSK_FINL float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    float out;
    if (exp == 0) {
        out = (float) mant * 0x1.0p-24f;
        if (sign) { out = -out; }
    } else {
        const uint32_t u = sign | (exp == 31u ? 0x7F800000u : (exp + 112u) << 23) | (mant << 13);
        std::memcpy(&out, &u, sizeof(out));
    }
    return out;
}

CSK_FINL uint16_t f32_to_f16(float f) {
    uint32_t w;
    std::memcpy(&w, &f, 4);
    const uint32_t shl1 = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1 & 0xFF000000u;
    if (bias < 0x71000000u) { bias = 0x71000000u; }
    uint32_t b_bits = (bias >> 1) + 0x07800000u;
    float base;
    std::memcpy(&base, &b_bits, 4);
    base += (std::fabs(f) * 0x1.0p+112f) * 0x1.0p-110f;
    uint32_t bits;
    std::memcpy(&bits, &base, 4);
    const uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
    return (uint16_t) ((sign >> 16) | (shl1 > 0xFF000000u ? 0x7E00u : nonsign));
}

// Doubled E2M1 FP4 codepoints matching ggml kvalues_fp4.
alignas(16) static const int8_t k_e2m1_signed[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// Unsigned |E2M1| magnitudes for AVX-512 VNNI vpdpbusd (sign bit is nibble bit 3).
alignas(16) static const uint8_t k_e2m1_mag_u8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12
};

// Non-linear IQ4 codepoints matching ggml kvalues_iq4nl.
alignas(16) static const int8_t k_iq4nl_signed[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static const uint32_t k_hrot_sign_words[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

static const float * hrot_sign_vec() {
    alignas(64) static float sg[256];
    static const bool ready = [] {
        for (int i = 0; i < 256; ++i) {
            sg[i] = ((k_hrot_sign_words[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
        }
        return true;
    }();
    (void) ready;
    return sg;
}

// Per-thread scratch for the active block lists built once per kernel call.
static uint16_t * cs_scratch_u16(size_t n) {
    thread_local std::vector<uint16_t> buf;
    if (buf.size() < n) {
        buf.resize(n);
    }
    return buf.data();
}

static uint8_t * cs_scratch_u8(size_t n) {
    thread_local std::vector<uint8_t> buf;
    if (buf.size() < n) {
        buf.resize(n);
    }
    return buf.data();
}

// Blocks whose Q8 scale is non-zero for at least one token (all blocks when skip_zero is off).
static int cs_active_blocks_f32(int nb, int nt, const float * const * ydf, bool skip_zero, uint16_t * act) {
    int n = 0;
    for (int ib = 0; ib < nb; ++ib) {
        bool nz = !skip_zero;
        for (int t = 0; t < nt && !nz; ++t) { nz = ydf[t][ib] != 0.0f; }
        if (nz) { act[n++] = (uint16_t) ib; }
    }
    return n;
}

// Q8_K blocks with a non-zero scale for at least one token, plus an 8-bit mask of the 32-element
// sub-blocks holding a non-zero quant for at least one token (all ones when skip_zero is off).
static int cs_active_q8k_blocks(int nb, int nt, const llama_moe_cs_q8k_blk * const * y, bool skip_zero,
                                uint16_t * act, uint8_t * sub) {
    int n = 0;
    for (int ib = 0; ib < nb; ++ib) {
        if (!skip_zero) {
            act[n] = (uint16_t) ib;
            sub[n++] = 0xFF;
            continue;
        }
        uint8_t m = 0;
        for (int t = 0; t < nt; ++t) {
            if (y[t][ib].d == 0.0f) { continue; }
            const int8_t * q = y[t][ib].qs;
            for (int s = 0; s < 8; ++s) {
                if (m & (1u << s)) { continue; }
                uint64_t w[4];
                std::memcpy(w, q + s * 32, sizeof(w));
                if ((w[0] | w[1] | w[2] | w[3]) != 0) { m |= (uint8_t) (1u << s); }
            }
        }
        if (m) {
            act[n] = (uint16_t) ib;
            sub[n++] = m;
        }
    }
    return n;
}

// AIF25 spans holding at least one 128-chunk with a non-zero Q8 scale for some token, plus the
// chunk bit mask of each listed span (all spans and chunks when skip_zero is off).
static int cs_active_aif25_spans(int64_t n_span, int sc_n, int nt, const float * const * xd, bool skip_zero,
                                 uint16_t * act, uint8_t * chm) {
    int n = 0;
    for (int64_t sp = 0; sp < n_span; ++sp) {
        uint8_t m = 0;
        for (int c = 0; c < sc_n; ++c) {
            bool nz = !skip_zero;
            for (int t = 0; t < nt && !nz; ++t) { nz = xd[t][sp * sc_n + c] != 0.0f; }
            m |= (uint8_t) ((nz ? 1u : 0u) << c);
        }
        if (m) {
            act[n] = (uint16_t) sp;
            chm[n++] = m;
        }
    }
    return n;
}

CSK_FINL void unpack_q4k_scales_mins(const uint8_t raw[12], uint8_t sc[8], uint8_t mn[8]) {
    for (int i = 0; i < 4; ++i) {
        sc[i]     = raw[i]     & 63u;
        mn[i]     = raw[i + 4] & 63u;
        sc[i + 4] = (uint8_t) ((raw[i + 8] & 0x0Fu) | ((raw[i]     >> 6) << 4));
        mn[i + 4] = (uint8_t) ((raw[i + 8] >> 4)    | ((raw[i + 4] >> 6) << 4));
    }
}

CSK_FINL void unpack_iq4xs_scales(uint16_t sh, const uint8_t sl[4], int32_t sc[8]) {
    for (int s = 0; s < 8; ++s) {
        const uint8_t lo = (s & 1) ? (sl[s >> 1] >> 4) : (sl[s >> 1] & 0x0Fu);
        const uint8_t hi = (uint8_t) (((sh >> (2 * s)) & 3u) << 4);
        sc[s] = (int32_t) (lo | hi) - 32;
    }
}

// =================================================================================================
// Scalar reference kernels
// =================================================================================================

static void quant_q8_0_scalar(const float * CSK_RESTRICT x, int8_t * CSK_RESTRICT qs, float * CSK_RESTRICT df, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        int8_t *      qb = qs + ib * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(xb[j])); }
        if (amax == 0.0f) {
            df[ib] = 0.0f;
            std::memset(qb, 0, 32);
            continue;
        }
        const float id = 127.0f / amax;
        df[ib] = f16_to_f32(f32_to_f16(amax / 127.0f));
        for (int j = 0; j < 32; ++j) {
            int v = (int) std::lrintf(xb[j] * id);
            qb[j] = (int8_t) std::max(-127, std::min(127, v));
        }
    }
}

static void quant_q8_k_scalar(const float * CSK_RESTRICT x, llama_moe_cs_q8k_blk * CSK_RESTRICT y, int64_t n) {
    const int64_t nb = n / 256;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 256;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) { amax = ax; maxv = xb[j]; }
        }
        if (amax == 0.0f) {
            y[ib].d = 0.0f;
            std::memset(y[ib].qs, 0, 256);
            std::memset(y[ib].bsums, 0, sizeof(y[ib].bsums));
            continue;
        }
        const float iscale = -127.0f / maxv;
        for (int j = 0; j < 256; ++j) {
            int v = (int) std::lrintf(xb[j] * iscale);
            y[ib].qs[j] = (int8_t) std::max(-127, std::min(127, v));
        }
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int l = 0; l < 16; ++l) { s += y[ib].qs[g * 16 + l]; }
            y[ib].bsums[g] = (int16_t) s;
        }
        y[ib].d = 1.0f / iscale;
    }
}

static void dot_mxfp4_scalar(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb, int nt,
        const int8_t * const * yq, const float * const * ydf, const float * CSK_RESTRICT e8m0,
        float * const * out, bool skip_zero) {
    uint16_t * act = cs_scratch_u16((size_t) nb);
    const int n_act = cs_active_blocks_f32(nb, nt, ydf, skip_zero, act);
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_mxfp4_blk *) (w_base + (size_t) r * row_bytes);
        float acc[LLAMA_MOE_CS_MAX_NT] = {};
        for (int ia = 0; ia < n_act; ++ia) {
            const int ib = act[ia];
            const float we = e8m0[xr[ib].e];
            for (int t = 0; t < nt; ++t) {
                const float sc = we * ydf[t][ib];
                if (sc == 0.0f) { continue; }
                const int8_t * q8 = yq[t] + (size_t) ib * 32u;
                int32_t isum = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = xr[ib].qs[j];
                    isum += (int32_t) k_e2m1_signed[b & 0x0Fu] * (int32_t) q8[j] +
                            (int32_t) k_e2m1_signed[b >> 4]    * (int32_t) q8[j + 16];
                }
                acc[t] += sc * (float) isum;
            }
        }
        for (int t = 0; t < nt; ++t) { out[t][r - r0] = acc[t]; }
    }
}

static inline void aif25_extract_group_scalar(int g, const uint32_t rp[10], uint32_t f[4]) {
    const int wb = (g * 5) >> 1;
    const uint32_t wa = rp[wb];
    const uint32_t wb1 = rp[wb + 1];
    const uint32_t wc = rp[wb + 2];
    const uint32_t wd = rp[(wb + 3 == 10) ? 0 : (wb + 3)];
    if ((g & 1) == 0) {
        f[0] = wa;
        f[1] = (wa >> 20) | (wb1 << 12);
        f[2] = (wb1 >>  8) | (wc << 24);
        f[3] = (wb1 >> 28) | (wc <<  4);
    } else {
        f[0] = (wa >> 16) | (wb1 << 16);
        f[1] = (wb1 >>  4) | (wc << 28);
        f[2] = (wb1 >> 24) | (wc <<  8);
        f[3] = (wc >> 12) | (wd << 20);
    }
}

static void dot_aif25_scalar(
        int span, const uint8_t * CSK_RESTRICT slab, int64_t K, int nt,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * out, bool skip_zero) {
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    float acc[LLAMA_MOE_CS_MAX_NT][AIF25_V3_SLAB_ROWS] = {};
    uint16_t * act = cs_scratch_u16((size_t) n_span);
    uint8_t *  chm = cs_scratch_u8((size_t) n_span);
    const int n_act = cs_active_aif25_spans(n_span, sc_n, nt, xd, skip_zero, act, chm);

    for (int ia = 0; ia < n_act; ++ia) {
        const int64_t sp = act[ia];
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        float d_row[AIF25_V3_SLAB_ROWS];
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            uint16_t hf;
            std::memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            d_row[r] = f16_to_f32(hf);
        }
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ci = sp * sc_n + ch;
            if (!((chm[ia] >> ch) & 1u)) { continue; }
            const uint8_t * cp = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                const float d = d_row[r];
                if (d == 0.0f) { continue; }
                uint32_t rp[10];
                std::memcpy(rp, cp + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES, sizeof(rp));
                uint8_t w128[128];
                for (int g = 0; g < 4; ++g) {
                    uint32_t f[4];
                    aif25_extract_group_scalar(g, rp, f);
                    for (int sl = 0; sl < 4; ++sl) {
                        const uint32_t fw = f[kg_ord[sl]];
                        uint8_t * wp = w128 + g * 32 + sl * 8;
                        for (int j = 0; j < 4; ++j) {
                            ggml_aif25_v3_decode_state_u8((fw >> (5 * j)) & 0xFFFFu, &wp[2 * j], &wp[2 * j + 1]);
                        }
                    }
                }
                for (int t = 0; t < nt; ++t) {
                    const int8_t * xp = xq[t] + (size_t) ci * 128u;
                    int32_t dp = 0;
                    for (int k = 0; k < 128; ++k) { dp += (int32_t) w128[k] * (int32_t) xp[k]; }
                    acc[t][r] = std::fmaf(d, std::fmaf(xs[t][ci], -AIF25_V3_IH3_BIAS, (float) dp * xd[t][ci]), acc[t][r]);
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) { std::memcpy(out[t], acc[t], sizeof(acc[t])); }
}

static void dot_q4_k_scalar(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb, int nt,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    uint16_t * act = cs_scratch_u16((size_t) nb);
    uint8_t *  sub = cs_scratch_u8((size_t) nb);
    const int n_act = cs_active_q8k_blocks(nb, nt, y, skip_zero, act, sub);
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_q4k_blk *) (w_base + (size_t) r * row_bytes);
        float acc[LLAMA_MOE_CS_MAX_NT] = {};
        for (int ia = 0; ia < n_act; ++ia) {
            const int ib     = act[ia];
            const uint8_t sm8 = sub[ia];
            const float dw    = f16_to_f32(xr[ib].d);
            const float dminw = f16_to_f32(xr[ib].dmin);
            uint8_t sc[8], mn[8];
            unpack_q4k_scales_mins(xr[ib].scales, sc, mn);
            const uint8_t * qs = xr[ib].qs;
            for (int t = 0; t < nt; ++t) {
                const float yd = y[t][ib].d;
                if (yd == 0.0f) { continue; }
                const int8_t * q8 = y[t][ib].qs;
                int32_t sumi = 0;
                for (int j = 0; j < 4; ++j) {
                    const uint8_t * q4 = qs + j * 32;
                    const int8_t *  a0 = q8 + j * 64;
                    const int8_t *  a1 = a0 + 32;
                    int32_t s0 = 0, s1 = 0;
                    if (sm8 & (1u << (2 * j))) {
                        for (int l = 0; l < 32; ++l) { s0 += (int32_t) (q4[l] & 0x0Fu) * (int32_t) a0[l]; }
                    }
                    if (sm8 & (2u << (2 * j))) {
                        for (int l = 0; l < 32; ++l) { s1 += (int32_t) (q4[l] >> 4) * (int32_t) a1[l]; }
                    }
                    sumi += (int32_t) sc[2 * j + 0] * s0 + (int32_t) sc[2 * j + 1] * s1;
                }
                int32_t sum_m = 0;
                for (int s = 0; s < 8; ++s) {
                    sum_m += (int32_t) mn[s] * ((int32_t) y[t][ib].bsums[2 * s] + (int32_t) y[t][ib].bsums[2 * s + 1]);
                }
                acc[t] += (dw * yd) * (float) sumi - (dminw * yd) * (float) sum_m;
            }
        }
        for (int t = 0; t < nt; ++t) { out[t][r - r0] = acc[t]; }
    }
}

static void dot_iq4_xs_scalar(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb, int nt,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    uint16_t * act = cs_scratch_u16((size_t) nb);
    uint8_t *  sub = cs_scratch_u8((size_t) nb);
    const int n_act = cs_active_q8k_blocks(nb, nt, y, skip_zero, act, sub);
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_iq4xs_blk *) (w_base + (size_t) r * row_bytes);
        float acc[LLAMA_MOE_CS_MAX_NT] = {};
        for (int ia = 0; ia < n_act; ++ia) {
            const int ib     = act[ia];
            const uint8_t sm8 = sub[ia];
            const float dw = f16_to_f32(xr[ib].d);
            int32_t sc[8];
            unpack_iq4xs_scales(xr[ib].scales_h, xr[ib].scales_l, sc);
            const uint8_t * qs = xr[ib].qs;
            for (int t = 0; t < nt; ++t) {
                const float yd = y[t][ib].d;
                if (yd == 0.0f) { continue; }
                const int8_t * q8 = y[t][ib].qs;
                int32_t sumi = 0;
                for (int s = 0; s < 8; ++s) {
                    if (!(sm8 & (1u << s))) { continue; }
                    const uint8_t * q4 = qs + s * 16;
                    const int8_t *  a  = q8 + s * 32;
                    int32_t sub = 0;
                    for (int l = 0; l < 16; ++l) {
                        sub += (int32_t) k_iq4nl_signed[q4[l] & 0x0Fu] * (int32_t) a[l] +
                               (int32_t) k_iq4nl_signed[q4[l] >> 4]    * (int32_t) a[l + 16];
                    }
                    sumi += sc[s] * sub;
                }
                acc[t] += (dw * yd) * (float) sumi;
            }
        }
        for (int t = 0; t < nt; ++t) { out[t][r - r0] = acc[t]; }
    }
}

// =================================================================================================
// x86-64 Runtime-Dispatched AVX2+FMA and AVX-512 VBMI+VNNI Kernels
// =================================================================================================

#if CSK_X86

CSK_FINL void prefetch_bytes_t0(const void * p, size_t nbytes) {
    const char * cp = (const char *) p;
    for (size_t off = 0; off < nbytes; off += 64) {
        _mm_prefetch(cp + off, _MM_HINT_T0);
    }
}

CSK_FINL void load_slab_f16_scales(const uint8_t * blk, float d[AIF25_V3_SLAB_ROWS]) {
    for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
        uint16_t h;
        std::memcpy(&h, blk + (size_t) r * 2u, sizeof(h));
        d[r] = f16_to_f32(h);
    }
}

// ------------------------------------------------------------------------- AVX2+FMA and AVX-512 inline helpers

CSK_INL_AVX2 float hsum_f32_avx2(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

CSK_INL_AVX2 int32_t hsum_i32_avx2(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}

CSK_INL_AVX512 int32_t hsum_i32_256_avx512(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}

CSK_INL_AVX2 float hmax_f32_avx2(__m256 v) {
    __m128 lo = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

CSK_INL_AVX2 void fold4_aif25_avx2(__m128i dp, __m128 d, float xd, float xs, float * acc) {
    const __m128 inner = _mm_fmadd_ps(_mm_set1_ps(xs), _mm_set1_ps(-AIF25_V3_IH3_BIAS),
                                      _mm_mul_ps(_mm_cvtepi32_ps(dp), _mm_set1_ps(xd)));
    const __m128 cur   = _mm_loadu_ps(acc);
    const __m128 nz    = _mm_cmp_ps(d, _mm_setzero_ps(), _CMP_NEQ_UQ);
    _mm_storeu_ps(acc, _mm_blendv_ps(cur, _mm_fmadd_ps(d, inner, cur), nz));
}

CSK_INL_AVX512 void fold4_aif25_avx512(__m128i dp, __m128 d, float xd, float xs, float * acc) {
    const __m128 inner = _mm_fmadd_ps(_mm_set1_ps(xs), _mm_set1_ps(-AIF25_V3_IH3_BIAS),
                                      _mm_mul_ps(_mm_cvtepi32_ps(dp), _mm_set1_ps(xd)));
    const __m128 cur   = _mm_loadu_ps(acc);
    const __m128 nz    = _mm_cmp_ps(d, _mm_setzero_ps(), _CMP_NEQ_UQ);
    _mm_storeu_ps(acc, _mm_blendv_ps(cur, _mm_fmadd_ps(d, inner, cur), nz));
}

// ------------------------------------------------------------------------- Quantizers (AVX2 + AVX-512)

CSK_TGT_AVX2 static void quant_q8_0_avx2(
        const float * CSK_RESTRICT x, int8_t * CSK_RESTRICT qs, float * CSK_RESTRICT df, int64_t n) {
    const int64_t nb = n / 32;
    const __m256 absm  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        int8_t *      qb = qs + ib * 32;
        const __m256 v0 = _mm256_loadu_ps(xb +  0);
        const __m256 v1 = _mm256_loadu_ps(xb +  8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);
        const __m256 vm = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v0, absm), _mm256_and_ps(v1, absm)),
            _mm256_max_ps(_mm256_and_ps(v2, absm), _mm256_and_ps(v3, absm)));
        const float amax = hmax_f32_avx2(vm);
        if (amax == 0.0f) {
            df[ib] = 0.0f;
            _mm256_storeu_si256((__m256i *) qb, _mm256_setzero_si256());
            continue;
        }
        df[ib] = f16_to_f32(f32_to_f16(amax / 127.0f));
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        const __m256i i0 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi,
            _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        const __m256i i1 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi,
            _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        const __m256i i2 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi,
            _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        const __m256i i3 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi,
            _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i *) qb, b03);
    }
}

CSK_TGT_AVX512 static void quant_q8_0_avx512(
        const float * CSK_RESTRICT x, int8_t * CSK_RESTRICT qs, float * CSK_RESTRICT df, int64_t n) {
    const int64_t nb = n / 32;
    const __m512i v_absm = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_lo   = _mm512_set1_epi32(-127);
    const __m512i v_hi   = _mm512_set1_epi32(127);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        int8_t *      qb = qs + ib * 32;
        const __m512 v0 = _mm512_loadu_ps(xb +  0);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        const __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), v_absm));
        const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), v_absm));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        if (amax == 0.0f) {
            df[ib] = 0.0f;
            _mm256_storeu_si256((__m256i *) qb, _mm256_setzero_si256());
            continue;
        }
        df[ib] = f16_to_f32(f32_to_f16(amax / 127.0f));
        const __m512 vid = _mm512_set1_ps(127.0f / amax);
        const __m512i i0 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi,
            _mm512_cvt_roundps_epi32(_mm512_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        const __m512i i1 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi,
            _mm512_cvt_roundps_epi32(_mm512_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        _mm_storeu_si128((__m128i *) (qb +  0), _mm512_cvtepi32_epi8(i0));
        _mm_storeu_si128((__m128i *) (qb + 16), _mm512_cvtepi32_epi8(i1));
    }
}

CSK_TGT_AVX2 static void quant_q8_k_avx2(
        const float * CSK_RESTRICT x, llama_moe_cs_q8k_blk * CSK_RESTRICT y, int64_t n) {
    const int64_t nb = n / 256;
    const __m256 absm  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 256;
        __m256 vmax = _mm256_setzero_ps();
        __m256 vmin = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 8) {
            const __m256 v = _mm256_loadu_ps(xb + j);
            vmax = _mm256_max_ps(vmax, v);
            vmin = _mm256_min_ps(vmin, v);
        }
        const float pmax = hmax_f32_avx2(vmax);
        const float nmax = hmax_f32_avx2(_mm256_and_ps(vmin, absm));
        const float amax = std::max(pmax, nmax);
        if (amax == 0.0f) {
            y[ib].d = 0.0f;
            std::memset(y[ib].qs, 0, 256);
            std::memset(y[ib].bsums, 0, sizeof(y[ib].bsums));
            continue;
        }
        const float maxv   = (pmax >= nmax) ? pmax : -nmax;
        const float iscale = -127.0f / maxv;
        const __m256 vis   = _mm256_set1_ps(iscale);
        for (int g = 0; g < 16; ++g) {
            const float * xg = xb + g * 16;
            const __m256i i0 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi,
                _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + 0), vis),
                                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            const __m256i i1 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi,
                _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + 8), vis),
                                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            y[ib].bsums[g] = (int16_t) hsum_i32_avx2(_mm256_add_epi32(i0, i1));
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            const __m128i lo8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
            _mm_storeu_si128((__m128i *) (y[ib].qs + g * 16), lo8);
        }
        y[ib].d = 1.0f / iscale;
    }
}

CSK_TGT_AVX512 static void quant_q8_k_avx512(
        const float * CSK_RESTRICT x, llama_moe_cs_q8k_blk * CSK_RESTRICT y, int64_t n) {
    const int64_t nb = n / 256;
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 256;
        __m512 vmax = _mm512_setzero_ps();
        __m512 vmin = _mm512_setzero_ps();
        for (int j = 0; j < 256; j += 16) {
            const __m512 v = _mm512_loadu_ps(xb + j);
            vmax = _mm512_max_ps(vmax, v);
            vmin = _mm512_min_ps(vmin, v);
        }
        const float pmax = _mm512_reduce_max_ps(vmax);
        const float nmin = _mm512_reduce_min_ps(vmin);
        const float nmax = -nmin;
        const float amax = std::max(pmax, nmax);
        if (amax == 0.0f) {
            y[ib].d = 0.0f;
            std::memset(y[ib].qs, 0, 256);
            std::memset(y[ib].bsums, 0, sizeof(y[ib].bsums));
            continue;
        }
        const float maxv   = (pmax >= nmax) ? pmax : nmin;
        const float iscale = -127.0f / maxv;
        const __m512 vis   = _mm512_set1_ps(iscale);
        for (int g = 0; g < 16; ++g) {
            const __m512i q = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi,
                _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xb + g * 16), vis),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            y[ib].bsums[g] = (int16_t) _mm512_reduce_add_epi32(q);
            _mm_storeu_si128((__m128i *) (y[ib].qs + g * 16), _mm512_cvtepi32_epi8(q));
        }
        y[ib].d = 1.0f / iscale;
    }
}

// ------------------------------------------------------------------------- AIF25_V3 rotate+pack (AVX2 + AVX-512)

CSK_INL_AVX2 __m256 fwht8_avx2(__m256 v) {
    __m256 s = _mm256_permute_ps(v, 0xB1);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xAA);
    s = _mm256_permute_ps(v, 0x4E);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xCC);
    s = _mm256_permute2f128_ps(v, v, 1);
    return _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xF0);
}

CSK_TGT_AVX2 static void aif25_prep_avx2(
        int span, const float * CSK_RESTRICT x, int64_t K,
        int8_t * CSK_RESTRICT xq, float * CSK_RESTRICT xd, float * CSK_RESTRICT xs) {
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const float * sg = hrot_sign_vec();
    const float norm = (span == 256) ? 0.0625f : 0.08838834764831845f;
    const __m256 vnorm = _mm256_set1_ps(norm);
    const __m256 absm  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    const int sc_n     = span / 128;

    for (int64_t sp = 0; sp < K / span; ++sp) {
        const float * x_sp = x  + sp * span;
        int8_t * xq_sp     = xq + sp * span;
        float * xd_sp      = xd + sp * sc_n;
        float * xs_sp      = xs + sp * sc_n;
        __m256i nzv = _mm256_setzero_si256();
        for (int i = 0; i < span; i += 8) {
            nzv = _mm256_or_si256(nzv, _mm256_slli_epi32(_mm256_castps_si256(_mm256_loadu_ps(x_sp + i)), 1));
        }
        if (_mm256_testz_si256(nzv, nzv)) {
            // every input is +-0: the rotated span quantizes to all-zero codes with zero scales
            std::memset(xq_sp, 0, span == 256 ? 256u : 128u);
            for (int ch = 0; ch < sc_n; ++ch) { xd_sp[ch] = 0.0f; xs_sp[ch] = 0.0f; }
            continue;
        }
        alignas(32) float rot[256];
        for (int i = 0; i < span; i += 8) {
            _mm256_store_ps(rot + i, fwht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(x_sp + i), _mm256_load_ps(sg + i))));
        }
        for (int h = 8; h < span; h <<= 1) {
            for (int i = 0; i < span; i += 2 * h) {
                for (int j = i; j < i + h; j += 8) {
                    const __m256 a = _mm256_load_ps(rot + j);
                    const __m256 b = _mm256_load_ps(rot + j + h);
                    _mm256_store_ps(rot + j,     _mm256_add_ps(a, b));
                    _mm256_store_ps(rot + j + h, _mm256_sub_ps(a, b));
                }
            }
        }
        for (int ch = 0; ch < sc_n; ++ch) {
            float * rch = rot + ch * 128;
            __m256 vm = _mm256_setzero_ps();
            for (int i = 0; i < 128; i += 8) {
                const __m256 v = _mm256_mul_ps(_mm256_load_ps(rch + i), vnorm);
                _mm256_store_ps(rch + i, v);
                vm = _mm256_max_ps(vm, _mm256_and_ps(v, absm));
            }
            const float amax = hmax_f32_avx2(vm);
            int8_t * dst_ch  = xq_sp + ch * 128;
            if (amax == 0.0f) {
                xd_sp[ch] = 0.0f;
                xs_sp[ch] = 0.0f;
                std::memset(dst_ch, 0, 128);
                continue;
            }
            const float dx = amax * (1.0f / 127.0f);
            const __m256 vid = _mm256_set1_ps(127.0f / amax);
            alignas(32) int8_t q_lin[128];
            __m256i vsum = _mm256_setzero_si256();
            for (int i = 0; i < 128; i += 32) {
                const __m256i i0 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i +  0), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
                const __m256i i1 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i +  8), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
                const __m256i i2 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i + 16), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
                const __m256i i3 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(rch + i + 24), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
                vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
                const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                const __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                _mm256_store_si256((__m256i *) (q_lin + i), b03);
            }
            xd_sp[ch] = dx;
            xs_sp[ch] = (float) hsum_i32_avx2(vsum) * dx;
            for (int t = 0; t < 4; ++t) {
                for (int sl = 0; sl < 4; ++sl) {
                    const int kg = kg_ord[sl];
                    const int bo = t * 32 + sl * 8;
                    std::memcpy(dst_ch + bo + 0, q_lin + kg * 32 + t * 4,      4);
                    std::memcpy(dst_ch + bo + 4, q_lin + kg * 32 + 16 + t * 4, 4);
                }
            }
        }
    }
}

CSK_INL_AVX512 __m512 fwht16_avx512(__m512 v) {
    // Stage 1 (stride 1): permute pairs (1,0,3,2,...)
    __m512 s = _mm512_permute_ps(v, 0xB1);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, s), 0xAAAAu, s, v);
    // Stage 2 (stride 2): permute quads (2,3,0,1,...)
    s = _mm512_permute_ps(v, 0x4E);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, s), 0xCCCCu, s, v);
    // Stage 3 (stride 4): swap 128-bit halves inside each 256-bit lane
    s = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, s), 0xF0F0u, s, v);
    // Stage 4 (stride 8): swap 256-bit halves
    s = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(1, 0, 3, 2));
    return _mm512_mask_sub_ps(_mm512_add_ps(v, s), 0xFF00u, s, v);
}

CSK_TGT_AVX512 static void aif25_prep_avx512(
        int span, const float * CSK_RESTRICT x, int64_t K,
        int8_t * CSK_RESTRICT xq, float * CSK_RESTRICT xd, float * CSK_RESTRICT xs) {
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const float * sg   = hrot_sign_vec();
    const float norm   = (span == 256) ? 0.0625f : 0.08838834764831845f;
    const __m512 vnorm = _mm512_set1_ps(norm);
    const __m512i absm = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    const int sc_n     = span / 128;

    for (int64_t sp = 0; sp < K / span; ++sp) {
        const float * x_sp = x  + sp * span;
        int8_t * xq_sp     = xq + sp * span;
        float * xd_sp      = xd + sp * sc_n;
        float * xs_sp      = xs + sp * sc_n;
        __mmask16 nzm = 0;
        for (int i = 0; i < span; i += 16) {
            nzm |= _mm512_test_epi32_mask(_mm512_castps_si512(_mm512_loadu_ps(x_sp + i)), absm);
        }
        if (nzm == 0) {
            // every input is +-0: the rotated span quantizes to all-zero codes with zero scales
            std::memset(xq_sp, 0, span == 256 ? 256u : 128u);
            for (int ch = 0; ch < sc_n; ++ch) { xd_sp[ch] = 0.0f; xs_sp[ch] = 0.0f; }
            continue;
        }
        alignas(64) float rot[256];
        for (int i = 0; i < span; i += 16) {
            _mm512_store_ps(rot + i, fwht16_avx512(_mm512_mul_ps(_mm512_loadu_ps(x_sp + i), _mm512_load_ps(sg + i))));
        }
        for (int h = 16; h < span; h <<= 1) {
            for (int i = 0; i < span; i += 2 * h) {
                for (int j = i; j < i + h; j += 16) {
                    const __m512 a = _mm512_load_ps(rot + j);
                    const __m512 b = _mm512_load_ps(rot + j + h);
                    _mm512_store_ps(rot + j,     _mm512_add_ps(a, b));
                    _mm512_store_ps(rot + j + h, _mm512_sub_ps(a, b));
                }
            }
        }
        for (int ch = 0; ch < sc_n; ++ch) {
            float * rch = rot + ch * 128;
            __m512 vm = _mm512_setzero_ps();
            for (int i = 0; i < 128; i += 16) {
                const __m512 v = _mm512_mul_ps(_mm512_load_ps(rch + i), vnorm);
                _mm512_store_ps(rch + i, v);
                vm = _mm512_max_ps(vm, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), absm)));
            }
            const float amax = _mm512_reduce_max_ps(vm);
            int8_t * dst_ch  = xq_sp + ch * 128;
            if (amax == 0.0f) {
                xd_sp[ch] = 0.0f;
                xs_sp[ch] = 0.0f;
                std::memset(dst_ch, 0, 128);
                continue;
            }
            const float dx   = amax * (1.0f / 127.0f);
            const __m512 vid = _mm512_set1_ps(127.0f / amax);
            alignas(64) int8_t q_lin[128];
            __m512i vsum = _mm512_setzero_si512();
            for (int i = 0; i < 128; i += 16) {
                const __m512i qi = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi,
                    _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_load_ps(rch + i), vid),
                                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                vsum = _mm512_add_epi32(vsum, qi);
                _mm_storeu_si128((__m128i *) (q_lin + i), _mm512_cvtepi32_epi8(qi));
            }
            xd_sp[ch] = dx;
            xs_sp[ch] = (float) _mm512_reduce_add_epi32(vsum) * dx;
            for (int t = 0; t < 4; ++t) {
                for (int sl = 0; sl < 4; ++sl) {
                    const int kg = kg_ord[sl];
                    const int bo = t * 32 + sl * 8;
                    std::memcpy(dst_ch + bo + 0, q_lin + kg * 32 + t * 4,      4);
                    std::memcpy(dst_ch + bo + 4, q_lin + kg * 32 + 16 + t * 4, 4);
                }
            }
        }
    }
}

// ------------------------------------------------------------------------- MXFP4 (AVX2 + AVX-512 VNNI, NT = 1..8)

template <int NT>
CSK_TGT_AVX2 static void dot_mxfp4_avx2(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb,
        const int8_t * const * yq, const float * const * ydf, const float * CSK_RESTRICT e8m0,
        float * const * out, bool skip_zero) {
    const __m128i v_lut = _mm_load_si128((const __m128i *) k_e2m1_signed);
    const __m128i v_m4  = _mm_set1_epi8(0x0F);
    const __m256i v_one = _mm256_set1_epi16(1);
    uint16_t * act = cs_scratch_u16((size_t) nb);
    const int n_act = cs_active_blocks_f32(nb, NT, ydf, skip_zero, act);

    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_mxfp4_blk *) (w_base + (size_t) r * row_bytes);
        if (r + 2 < r1) {
            _mm_prefetch(w_base + (size_t) (r + 2) * row_bytes, _MM_HINT_T0);
        }
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); }
        for (int ia = 0; ia < n_act; ++ia) {
            const int ib = act[ia];
            const __m128i raw = _mm_loadu_si128((const __m128i *) xr[ib].qs);
            const __m128i lo  = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_m4));
            const __m128i hi  = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_m4));
            const __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const float we    = e8m0[xr[ib].e];
            for (int t = 0; t < NT; ++t) {
                const float sc    = we * ydf[t][ib];
                const __m256i q8  = _mm256_loadu_si256((const __m256i *) (yq[t] + (size_t) ib * 32u));
                const __m256i aq8 = _mm256_abs_epi8(q8);
                const __m256i sw  = _mm256_sign_epi8(w32, q8);
                const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aq8, sw), v_one);
                acc[t]            = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { out[t][r - r0] = hsum_f32_avx2(acc[t]); }
    }
}

// Even blocks accumulate in lanes 0..7 and odd blocks in lanes 8..15, in ascending order, exactly as
// the dense pairing (0,1), (2,3), ... does; the trailing block of an odd nb uses mul + add as before.
// Active even and odd blocks are paired independently, so a zero block never drags in its neighbor
// and every lane sees the same FMA sequence as the dense loop minus exact +0 additions.
template <int NT>
CSK_TGT_AVX512 static void dot_mxfp4_avx512(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb,
        const int8_t * const * yq, const float * const * ydf, const float * CSK_RESTRICT e8m0,
        float * const * out, bool skip_zero) {
    const __m512i v_abs  = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *) k_e2m1_mag_u8));
    const __m128i v_m4   = _mm_set1_epi8(0x0F);
    const __m256i v_m4y  = _mm256_set1_epi8(0x0F);
    const __m512i v_bit3 = _mm512_set1_epi8(0x08);
    const __m512i v_zero = _mm512_setzero_si512();

    const int  n_pair_blk = nb & ~1;
    const bool has_tail   = (nb & 1) != 0 && (!skip_zero || [&] {
        for (int t = 0; t < NT; ++t) { if (ydf[t][nb - 1] != 0.0f) { return true; } }
        return false;
    }());
    uint16_t * lst = cs_scratch_u16((size_t) nb + 2);
    uint16_t * ev  = lst;
    int n_ev = 0;
    int n_od = 0;
    for (int ib = 0; ib < n_pair_blk; ib += 2) {
        bool nz = !skip_zero;
        for (int t = 0; t < NT && !nz; ++t) { nz = ydf[t][ib] != 0.0f; }
        if (nz) { ev[n_ev++] = (uint16_t) ib; }
    }
    uint16_t * od = lst + n_ev;
    for (int ib = 1; ib < n_pair_blk; ib += 2) {
        bool nz = !skip_zero;
        for (int t = 0; t < NT && !nz; ++t) { nz = ydf[t][ib] != 0.0f; }
        if (nz) { od[n_od++] = (uint16_t) ib; }
    }
    const int n_both = std::min(n_ev, n_od);

    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_mxfp4_blk *) (w_base + (size_t) r * row_bytes);
        if (r + 2 < r1) {
            _mm_prefetch(w_base + (size_t) (r + 2) * row_bytes, _MM_HINT_T0);
        }
        __m512 acc[NT];
        for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_ps(); }
        const int n_slot = std::max(n_ev, n_od);
        for (int k = 0; k < n_slot; ++k) {
            const bool use_e = k < n_ev;
            const bool use_o = k < n_od;
            const int  ie    = use_e ? ev[k] : od[k] - 1;
            const int  io    = use_o ? od[k] : ev[k] + 1;
            if (k + 4 < n_both) {
                _mm_prefetch((const char *) (xr + ev[k + 4]), _MM_HINT_T0);
                _mm_prefetch((const char *) (xr + od[k + 4]), _MM_HINT_T0);
            }
            const __m128i b0    = _mm_loadu_si128((const __m128i *) xr[ie].qs);
            const __m128i b1    = _mm_loadu_si128((const __m128i *) xr[io].qs);
            const __m256i raw2  = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
            const __m256i lo2   = _mm256_and_si256(raw2, v_m4y);
            const __m256i hi2   = _mm256_and_si256(_mm256_srli_epi16(raw2, 4), v_m4y);
            // Interleave 128-bit lanes: (lo0, lo1) and (hi0, hi1) -> (lo0, hi0, lo1, hi1)
            const __m512i nib   = _mm512_inserti64x4(_mm512_castsi256_si512(lo2), hi2, 1);
            const __m512i nib_o = _mm512_shuffle_i32x4(nib, nib, 0xD8);
            const __m512i aw    = _mm512_shuffle_epi8(v_abs, nib_o);
            const __mmask64 neg = _mm512_test_epi8_mask(nib_o, v_bit3);
            const float we0 = e8m0[xr[ie].e];
            const float we1 = e8m0[xr[io].e];
            const __mmask16 lanes = (__mmask16) ((use_e ? 0x00FFu : 0u) | (use_o ? 0xFF00u : 0u));
            for (int t = 0; t < NT; ++t) {
                const __m512i q8  = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (yq[t] + (size_t) ie * 32u))),
                    _mm256_loadu_si256((const __m256i *) (yq[t] + (size_t) io * 32u)), 1);
                const __m512i sy  = _mm512_mask_sub_epi8(q8, neg, v_zero, q8);
                const __m512i p32 = _mm512_dpbusd_epi32(v_zero, aw, sy);
                const __m512  vsc = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(we0 * ydf[t][ie])),
                    _mm256_set1_ps(we1 * ydf[t][io]), 1);
                acc[t] = _mm512_mask3_fmadd_ps(vsc, _mm512_cvtepi32_ps(p32), acc[t], lanes);
            }
        }
        if (has_tail) {
            const int ib = nb - 1;
            const __m256i v_abs256 = _mm512_castsi512_si256(v_abs);
            const __m128i raw      = _mm_loadu_si128((const __m128i *) xr[ib].qs);
            const __m256i nib      = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(raw, v_m4)),
                                                             _mm_and_si128(_mm_srli_epi16(raw, 4), v_m4), 1);
            const __m256i aw       = _mm256_shuffle_epi8(v_abs256, nib);
            const __mmask32 neg    = _mm256_test_epi8_mask(nib, _mm256_set1_epi8(0x08));
            const float we         = e8m0[xr[ib].e];
            for (int t = 0; t < NT; ++t) {
                const __m256i q8  = _mm256_loadu_si256((const __m256i *) (yq[t] + (size_t) ib * 32u));
                const __m256i sy  = _mm256_mask_sub_epi8(q8, neg, _mm256_setzero_si256(), q8);
                const __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, sy);
                const __m256  add = _mm256_mul_ps(_mm256_set1_ps(we * ydf[t][ib]), _mm256_cvtepi32_ps(p32));
                acc[t] = _mm512_add_ps(acc[t], _mm512_insertf32x8(_mm512_castps256_ps512(add), _mm256_setzero_ps(), 1));
            }
        }
        for (int t = 0; t < NT; ++t) {
            out[t][r - r0] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

// ------------------------------------------------------------------------- AIF25_V3 (AVX2 + AVX-512 VBMI+VNNI, NT = 1..8)

// Spans stream contiguously; an up pass (K = 768) has only three per slab, so look ahead in bytes, across slabs.
constexpr size_t AIF25_PREFETCH_AHEAD = 2048;

CSK_INL_AVX2 __m256i aif25_dec32_avx2(__m128i lo5, __m128i hi5) {
    const __m256i raw  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo5), hi5, 1);
    const __m256i sel0 = _mm256_setr_epi8(
        0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5,
        0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5);
    const __m256i sel1 = _mm256_add_epi8(sel0, _mm256_set1_epi8(1));
    const __m256i mul  = _mm256_setr_epi16(256, 8, 64, 2, 16, 128, 4, 32, 256, 8, 64, 2, 16, 128, 4, 32);
    const __m256i st   = _mm256_or_si256(
        _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, sel0), mul), 8),
        _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, sel1), mul), _mm256_set1_epi16((short) 0xFF00)));
    const __m256i ml = _mm256_set1_epi16((short) (AIF25_V3_IH3_MUL & 0xFFFFu));
    const __m256i mh = _mm256_set1_epi16((short) (AIF25_V3_IH3_MUL >> 16));
    const __m256i lo = _mm256_mullo_epi16(st, ml);
    const __m256i hi = _mm256_add_epi16(_mm256_mulhi_epu16(st, ml), _mm256_mullo_epi16(st, mh));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i nb = _mm256_add_epi8(_mm256_and_si256(hi, m4), _mm256_and_si256(_mm256_srli_epi16(hi, 4), m4));
    const __m256i b1 = _mm256_or_si256(_mm256_srli_epi16(lo, 12), _mm256_and_si256(lo, _mm256_set1_epi16(0x0F00)));
    return _mm256_add_epi8(nb, b1);
}

CSK_INL_AVX2 void aif25_dec128_avx2(const uint8_t * rp, __m256i w[4]) {
    const __m128i head = _mm_loadu_si128((const __m128i *) rp);
    const __m128i tail = _mm_loadu_si128((const __m128i *) (rp + 24));
    w[0] = aif25_dec32_avx2(head, _mm_loadu_si128((const __m128i *) (rp + 5)));
    w[1] = aif25_dec32_avx2(_mm_loadu_si128((const __m128i *) (rp + 10)), _mm_loadu_si128((const __m128i *) (rp + 15)));
    w[2] = aif25_dec32_avx2(_mm_loadu_si128((const __m128i *) (rp + 20)), _mm_bsrli_si128(tail, 1));
    w[3] = aif25_dec32_avx2(_mm_bsrli_si128(tail, 6), _mm_alignr_epi8(head, tail, 11));
}

template <int NT>
CSK_TGT_AVX2 static void dot_aif25_avx2(
        int span, const uint8_t * CSK_RESTRICT slab, int64_t K,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * out, bool skip_zero) {
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const __m256i swap   = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    const __m256i ones = _mm256_set1_epi16(1);
    float acc[NT][AIF25_V3_SLAB_ROWS] = {};

    uint16_t * act = cs_scratch_u16((size_t) n_span);
    uint8_t *  chm = cs_scratch_u8((size_t) n_span);
    const int n_act = cs_active_aif25_spans(n_span, sc_n, NT, xd, skip_zero, act, chm);

    for (int ia = 0; ia < n_act; ++ia) {
        const int64_t sp = act[ia];
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        if (n_act == n_span) {
            prefetch_bytes_t0(blk + AIF25_PREFETCH_AHEAD, blk_b); // may point past the tensor: a hint, never a fault
        } else if (ia + 2 < n_act) {
            prefetch_bytes_t0(slab + (size_t) act[ia + 2] * blk_b, blk_b);
        }
        float d[AIF25_V3_SLAB_ROWS];
        load_slab_f16_scales(blk, d);
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ci = sp * sc_n + ch;
            if (!((chm[ia] >> ch) & 1u)) { continue; }
            alignas(32) __m256i x[NT][4];
            for (int t = 0; t < NT; ++t) {
                for (int q = 0; q < 4; ++q) {
                    const __m256i v = _mm256_loadu_si256((const __m256i *) (xq[t] + (size_t) ci * 128u + (size_t) q * 32u));
                    x[t][q] = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(v, 0xD8), swap);
                }
            }
            const uint8_t * cp = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            if constexpr (NT <= 4) {
                for (int r0 = 0; r0 < AIF25_V3_SLAB_ROWS; r0 += 4) {
                    __m256i p[NT][4];
                    for (int i = 0; i < 4; ++i) {
                        __m256i w[4];
                        aif25_dec128_avx2(cp + (size_t) (r0 + i) * AIF25_V3_ROW_CHUNK_BYTES, w);
                        for (int t = 0; t < NT; ++t) {
                            const __m256i a = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], x[t][0]),
                                                               _mm256_maddubs_epi16(w[1], x[t][1]));
                            const __m256i b = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], x[t][2]),
                                                               _mm256_maddubs_epi16(w[3], x[t][3]));
                            p[t][i] = _mm256_add_epi32(_mm256_madd_epi16(a, ones), _mm256_madd_epi16(b, ones));
                        }
                    }
                    const __m128 dv = _mm_loadu_ps(d + r0);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[t][0], p[t][1]),
                                                            _mm256_hadd_epi32(p[t][2], p[t][3]));
                        fold4_aif25_avx2(_mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)),
                                         dv, xd[t][ci], xs[t][ci], acc[t] + r0);
                    }
                }
            } else {
                // NT = 5..8: decode each 40B row ONCE for all NT tokens while avoiding YMM spills.
                for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                    const float dr = d[r];
                    if (dr == 0.0f) { continue; }
                    __m256i w[4];
                    aif25_dec128_avx2(cp + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES, w);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i a = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], x[t][0]),
                                                           _mm256_maddubs_epi16(w[1], x[t][1]));
                        const __m256i b = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], x[t][2]),
                                                           _mm256_maddubs_epi16(w[3], x[t][3]));
                        const int32_t dp = hsum_i32_avx2(_mm256_add_epi32(_mm256_madd_epi16(a, ones),
                                                                          _mm256_madd_epi16(b, ones)));
                        acc[t][r] = std::fmaf(dr, std::fmaf(xs[t][ci], -AIF25_V3_IH3_BIAS, (float) dp * xd[t][ci]), acc[t][r]);
                    }
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) { std::memcpy(out[t], acc[t], sizeof(acc[t])); }
}

struct aif25_vbmi_tables {
    alignas(64) uint8_t gather[2][64];
    alignas(64) uint8_t shift[2][64];
    alignas(64) uint8_t xperm[64];
    aif25_vbmi_tables() {
        static const int inv_kg[4] = { 0, 2, 1, 3 };
        for (int h = 0; h < 2; ++h) {
            for (int g = 0; g < 8; ++g) {
                const int bit = (h * 32 + g * 4) * 5;
                for (int m = 0; m < 8; ++m) {
                    gather[h][g * 8 + m] = (uint8_t) (((bit >> 3) + m) % AIF25_V3_ROW_CHUNK_BYTES);
                }
                for (int j = 0; j < 4; ++j) {
                    shift[h][g * 8 + 2 * j + 0] = (uint8_t) ((bit & 7) + 5 * j);
                    shift[h][g * 8 + 2 * j + 1] = (uint8_t) ((bit & 7) + 5 * j + 8);
                }
            }
        }
        // Single 64-byte permutation reused for both halves (h=0 maps [0..63], h=1 maps [64..127] identically).
        for (int i = 0; i < 64; ++i) {
            const int blk  = i / 32;
            const int kg   = (i / 8) % 4;
            const int byte = i % 8;
            xperm[i] = (uint8_t) (blk * 32 + inv_kg[kg] * 8 + (byte ^ 1));
        }
    }
};

CSK_INL_AVX512 __m512i aif25_dec64_avx512(__m512i raw, __m512i gidx, __m512i sidx) {
    const __m512i st = _mm512_multishift_epi64_epi8(sidx, _mm512_permutexvar_epi8(gidx, raw));
    const __m512i ml = _mm512_set1_epi16((short) (AIF25_V3_IH3_MUL & 0xFFFFu));
    const __m512i mh = _mm512_set1_epi16((short) (AIF25_V3_IH3_MUL >> 16));
    const __m512i lo = _mm512_mullo_epi16(st, ml);
    const __m512i hi = _mm512_add_epi16(_mm512_mulhi_epu16(st, ml), _mm512_mullo_epi16(st, mh));
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i nb = _mm512_add_epi8(_mm512_and_si512(hi, m4), _mm512_and_si512(_mm512_srli_epi16(hi, 4), m4));
    const __m512i b1 = _mm512_or_si512(_mm512_srli_epi16(lo, 12), _mm512_and_si512(lo, _mm512_set1_epi16(0x0F00)));
    return _mm512_add_epi8(nb, b1);
}

CSK_INL_AVX512 __m128i hsum4_i32_avx512(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    const __m512i q  = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
    const __m256i y  = _mm256_add_epi32(_mm512_castsi512_si256(q), _mm512_extracti64x4_epi64(q, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
}

template <int NT>
CSK_TGT_AVX512 static void dot_aif25_avx512(
        int span, const uint8_t * CSK_RESTRICT slab, int64_t K,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * out, bool skip_zero) {
    static const aif25_vbmi_tables T;
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const __mmask64 m40  = (1ULL << AIF25_V3_ROW_CHUNK_BYTES) - 1ULL;
    const __m512i g0 = _mm512_load_si512(T.gather[0]);
    const __m512i g1 = _mm512_load_si512(T.gather[1]);
    const __m512i s0 = _mm512_load_si512(T.shift[0]);
    const __m512i s1 = _mm512_load_si512(T.shift[1]);
    const __m512i xp = _mm512_load_si512(T.xperm);
    float acc[NT][AIF25_V3_SLAB_ROWS] = {};

    uint16_t * act = cs_scratch_u16((size_t) n_span);
    uint8_t *  chm = cs_scratch_u8((size_t) n_span);
    const int n_act = cs_active_aif25_spans(n_span, sc_n, NT, xd, skip_zero, act, chm);

    for (int ia = 0; ia < n_act; ++ia) {
        const int64_t sp = act[ia];
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        if (n_act == n_span) {
            prefetch_bytes_t0(blk + AIF25_PREFETCH_AHEAD, blk_b); // may point past the tensor: a hint, never a fault
        } else if (ia + 2 < n_act) {
            prefetch_bytes_t0(slab + (size_t) act[ia + 2] * blk_b, blk_b);
        }
        float d[AIF25_V3_SLAB_ROWS];
        load_slab_f16_scales(blk, d);
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ci = sp * sc_n + ch;
            if (!((chm[ia] >> ch) & 1u)) { continue; }
            alignas(64) __m512i x0[NT], x1[NT];
            for (int t = 0; t < NT; ++t) {
                x0[t] = _mm512_permutexvar_epi8(xp, _mm512_loadu_si512(xq[t] + (size_t) ci * 128u));
                x1[t] = _mm512_permutexvar_epi8(xp, _mm512_loadu_si512(xq[t] + (size_t) ci * 128u + 64u));
            }
            const uint8_t * cp = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            // Decode 4 rows (8 ZMMs) once, then sweep all NT tokens with 4-way SIMD hsum4 + fold4 (zero spills for NT=1..8!).
            for (int r0 = 0; r0 < AIF25_V3_SLAB_ROWS; r0 += 4) {
                __m512i w0[4], w1[4];
                for (int i = 0; i < 4; ++i) {
                    const __m512i raw = _mm512_maskz_loadu_epi8(m40, cp + (size_t) (r0 + i) * AIF25_V3_ROW_CHUNK_BYTES);
                    w0[i] = aif25_dec64_avx512(raw, g0, s0);
                    w1[i] = aif25_dec64_avx512(raw, g1, s1);
                }
                const __m128 dv = _mm_loadu_ps(d + r0);
                const __m512i z = _mm512_setzero_si512();
                for (int t = 0; t < NT; ++t) {
                    const __m512i xt0 = x0[t];
                    const __m512i xt1 = x1[t];
                    const __m512i p0  = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(z, w0[0], xt0), w1[0], xt1);
                    const __m512i p1  = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(z, w0[1], xt0), w1[1], xt1);
                    const __m512i p2  = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(z, w0[2], xt0), w1[2], xt1);
                    const __m512i p3  = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(z, w0[3], xt0), w1[3], xt1);
                    fold4_aif25_avx512(hsum4_i32_avx512(p0, p1, p2, p3), dv, xd[t][ci], xs[t][ci], acc[t] + r0);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) { std::memcpy(out[t], acc[t], sizeof(acc[t])); }
}

// ------------------------------------------------------------------------- Q4_K (AVX2 + AVX-512 VNNI, NT = 1..8)

template <int NT>
CSK_TGT_AVX2 static void dot_q4_k_avx2(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    const __m256i v_m4 = _mm256_set1_epi8(0x0F);

    uint16_t * act = cs_scratch_u16((size_t) nb);
    uint8_t *  sub = cs_scratch_u8((size_t) nb);
    const int n_act = cs_active_q8k_blocks(nb, NT, y, skip_zero, act, sub);
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_q4k_blk *) (w_base + (size_t) r * row_bytes);
        if (r + 2 < r1) {
            _mm_prefetch(w_base + (size_t) (r + 2) * row_bytes, _MM_HINT_T0);
        }
        __m256 acc[NT];
        float  min_acc[NT] = {};
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); }

        for (int ia = 0; ia < n_act; ++ia) {
            const int ib     = act[ia];
            const uint8_t sm8 = sub[ia];
            const float dw    = f16_to_f32(xr[ib].d);
            const float dminw = f16_to_f32(xr[ib].dmin);
            uint8_t sc[8], mn[8];
            unpack_q4k_scales_mins(xr[ib].scales, sc, mn);
            uint64_t mn_u64;
            std::memcpy(&mn_u64, mn, 8);
            const __m128i mn8  = _mm_cvtsi64_si128((long long) mn_u64);
            const __m256i v_mn = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn8, mn8));

            __m256i isum[NT];
            for (int t = 0; t < NT; ++t) { isum[t] = _mm256_setzero_si256(); }

            const uint8_t * qs = xr[ib].qs;
            for (int j = 0; j < 4; ++j) {
                const uint32_t jm = (sm8 >> (2 * j)) & 3u;
                if (!jm) { continue; }
                const __m256i raw = _mm256_loadu_si256((const __m256i *) (qs + j * 32));
                if (jm & 1u) {
                    const __m256i lo  = _mm256_and_si256(raw, v_m4);
                    const __m256i sc0 = _mm256_set1_epi16((int16_t) sc[2 * j + 0]);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i q0 = _mm256_loadu_si256((const __m256i *) (y[t][ib].qs + j * 64 +  0));
                        isum[t] = _mm256_add_epi32(isum[t], _mm256_madd_epi16(_mm256_maddubs_epi16(lo, q0), sc0));
                    }
                }
                if (jm & 2u) {
                    const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), v_m4);
                    const __m256i sc1 = _mm256_set1_epi16((int16_t) sc[2 * j + 1]);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i q1 = _mm256_loadu_si256((const __m256i *) (y[t][ib].qs + j * 64 + 32));
                        isum[t] = _mm256_add_epi32(isum[t], _mm256_madd_epi16(_mm256_maddubs_epi16(hi, q1), sc1));
                    }
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][ib].d;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yd), _mm256_cvtepi32_ps(isum[t]), acc[t]);
                const __m256i bs = _mm256_loadu_si256((const __m256i *) y[t][ib].bsums);
                const int32_t sm = hsum_i32_avx2(_mm256_madd_epi16(bs, v_mn));
                min_acc[t] = std::fmaf(-(dminw * yd), (float) sm, min_acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            out[t][r - r0] = hsum_f32_avx2(acc[t]) + min_acc[t];
        }
    }
}

template <int NT>
CSK_TGT_AVX512 static void dot_q4_k_avx512(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    const __m256i v_m4 = _mm256_set1_epi8(0x0F);

    uint16_t * act = cs_scratch_u16((size_t) nb);
    uint8_t *  sub = cs_scratch_u8((size_t) nb);
    const int n_act = cs_active_q8k_blocks(nb, NT, y, skip_zero, act, sub);
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_q4k_blk *) (w_base + (size_t) r * row_bytes);
        if (r + 2 < r1) {
            _mm_prefetch(w_base + (size_t) (r + 2) * row_bytes, _MM_HINT_T0);
        }
        __m512 acc[NT];
        float  min_acc[NT] = {};
        for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_ps(); }

        for (int ia = 0; ia < n_act; ++ia) {
            const int ib     = act[ia];
            const uint8_t sm8 = sub[ia];
            if (ib + 4 < nb) {
                _mm_prefetch((const char *) (xr + ib + 4), _MM_HINT_T0);
            }
            const float dw    = f16_to_f32(xr[ib].d);
            const float dminw = f16_to_f32(xr[ib].dmin);
            uint8_t sc[8], mn[8];
            unpack_q4k_scales_mins(xr[ib].scales, sc, mn);
            uint64_t mn_u64;
            std::memcpy(&mn_u64, mn, 8);
            const __m128i mn8  = _mm_cvtsi64_si128((long long) mn_u64);
            const __m256i v_mn = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn8, mn8));

            __m512i isum[NT];
            for (int t = 0; t < NT; ++t) { isum[t] = _mm512_setzero_si512(); }

            const uint8_t * qs = xr[ib].qs;
            for (int j = 0; j < 4; ++j) {
                if (!((sm8 >> (2 * j)) & 3u)) { continue; }
                const __m256i raw = _mm256_loadu_si256((const __m256i *) (qs + j * 32));
                const __m256i lo  = _mm256_and_si256(raw, v_m4);
                const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), v_m4);
                const __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                const __m512i vsc = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16((int16_t) sc[2 * j + 0])),
                    _mm256_set1_epi16((int16_t) sc[2 * j + 1]), 1);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8  = _mm512_loadu_si512(y[t][ib].qs + j * 64);
                    const __m512i p16 = _mm512_maddubs_epi16(w64, q8);
                    isum[t] = _mm512_dpwssd_epi32(isum[t], p16, vsc);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][ib].d;
                acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(dw * yd), _mm512_cvtepi32_ps(isum[t]), acc[t]);
                const __m256i bs = _mm256_loadu_si256((const __m256i *) y[t][ib].bsums);
                const int32_t sm = hsum_i32_256_avx512(_mm256_madd_epi16(bs, v_mn));
                min_acc[t] = std::fmaf(-(dminw * yd), (float) sm, min_acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            out[t][r - r0] = _mm512_reduce_add_ps(acc[t]) + min_acc[t];
        }
    }
}

// ------------------------------------------------------------------------- IQ4_XS (AVX2 + AVX-512 VNNI, NT = 1..8)

template <int NT>
CSK_TGT_AVX2 static void dot_iq4_xs_avx2(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    const __m128i v_lut = _mm_load_si128((const __m128i *) k_iq4nl_signed);
    const __m128i v_m4  = _mm_set1_epi8(0x0F);

    uint16_t * act = cs_scratch_u16((size_t) nb);
    uint8_t *  sub = cs_scratch_u8((size_t) nb);
    const int n_act = cs_active_q8k_blocks(nb, NT, y, skip_zero, act, sub);
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_iq4xs_blk *) (w_base + (size_t) r * row_bytes);
        if (r + 2 < r1) {
            _mm_prefetch(w_base + (size_t) (r + 2) * row_bytes, _MM_HINT_T0);
        }
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); }

        for (int ia = 0; ia < n_act; ++ia) {
            const int ib     = act[ia];
            const uint8_t sm8 = sub[ia];
            const float dw = f16_to_f32(xr[ib].d);
            int32_t sc[8];
            unpack_iq4xs_scales(xr[ib].scales_h, xr[ib].scales_l, sc);

            __m256i isum[NT];
            for (int t = 0; t < NT; ++t) { isum[t] = _mm256_setzero_si256(); }

            const uint8_t * qs = xr[ib].qs;
            for (int s = 0; s < 8; ++s) {
                if (!(sm8 & (1u << s))) { continue; }
                const __m128i raw = _mm_loadu_si128((const __m128i *) (qs + s * 16));
                const __m128i lo  = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_m4));
                const __m128i hi  = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_m4));
                const __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const __m256i vsc = _mm256_set1_epi16((int16_t) sc[s]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8  = _mm256_loadu_si256((const __m256i *) (y[t][ib].qs + s * 32));
                    const __m256i aq8 = _mm256_abs_epi8(q8);
                    const __m256i sw  = _mm256_sign_epi8(w32, q8);
                    const __m256i p16 = _mm256_maddubs_epi16(aq8, sw);
                    isum[t] = _mm256_add_epi32(isum[t], _mm256_madd_epi16(p16, vsc));
                }
            }
            for (int t = 0; t < NT; ++t) {
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][ib].d), _mm256_cvtepi32_ps(isum[t]), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { out[t][r - r0] = hsum_f32_avx2(acc[t]); }
    }
}

template <int NT>
CSK_TGT_AVX512 static void dot_iq4_xs_avx512(
        const char * CSK_RESTRICT w_base, size_t row_bytes, int64_t r0, int64_t r1, int nb,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    // Register-resident signed IQ4NL table + native AVX-512 VNNI vpdpwssd:
    // abs(q8) is unsigned [0..128], sign-flipped w is [-127..127] -> exact for ALL int8 including -128, zero bsums overhead!
    const __m512i v_lut  = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *) k_iq4nl_signed));
    const __m256i v_m4   = _mm256_set1_epi8(0x0F);
    const __m512i v_zero = _mm512_setzero_si512();

    uint16_t * act = cs_scratch_u16((size_t) nb);
    uint8_t *  sub = cs_scratch_u8((size_t) nb);
    const int n_act = cs_active_q8k_blocks(nb, NT, y, skip_zero, act, sub);
    for (int64_t r = r0; r < r1; ++r) {
        const auto * xr = (const llama_moe_cs_iq4xs_blk *) (w_base + (size_t) r * row_bytes);
        if (r + 2 < r1) {
            _mm_prefetch(w_base + (size_t) (r + 2) * row_bytes, _MM_HINT_T0);
        }
        __m512 acc[NT];
        for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_ps(); }

        for (int ia = 0; ia < n_act; ++ia) {
            const int ib     = act[ia];
            const uint8_t sm8 = sub[ia];
            if (ib + 4 < nb) {
                _mm_prefetch((const char *) (xr + ib + 4), _MM_HINT_T0);
            }
            const float dw = f16_to_f32(xr[ib].d);
            int32_t sc[8];
            unpack_iq4xs_scales(xr[ib].scales_h, xr[ib].scales_l, sc);

            __m512i isum[NT];
            for (int t = 0; t < NT; ++t) { isum[t] = _mm512_setzero_si512(); }

            const uint8_t * qs = xr[ib].qs;
            for (int j = 0; j < 4; ++j) {
                if (!((sm8 >> (2 * j)) & 3u)) { continue; }
                const __m256i raw2 = _mm256_loadu_si256((const __m256i *) (qs + j * 32));
                const __m256i lo2  = _mm256_and_si256(raw2, v_m4);
                const __m256i hi2  = _mm256_and_si256(_mm256_srli_epi16(raw2, 4), v_m4);
                // Reorder 128-bit lanes (lo0, lo1) + (hi0, hi1) -> (lo0, hi0, lo1, hi1)
                const __m512i nib  = _mm512_inserti64x4(_mm512_castsi256_si512(lo2), hi2, 1);
                const __m512i nibo = _mm512_shuffle_i32x4(nib, nib, 0xD8);
                const __m512i w64  = _mm512_shuffle_epi8(v_lut, nibo);
                const __m512i vsc  = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi16((int16_t) sc[2 * j + 0])),
                    _mm256_set1_epi16((int16_t) sc[2 * j + 1]), 1);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8     = _mm512_loadu_si512(y[t][ib].qs + j * 64);
                    const __mmask64 qneg = _mm512_movepi8_mask(q8);
                    const __m512i aq8    = _mm512_abs_epi8(q8);
                    const __m512i sw     = _mm512_mask_sub_epi8(w64, qneg, v_zero, w64);
                    const __m512i p16    = _mm512_maddubs_epi16(aq8, sw);
                    isum[t] = _mm512_dpwssd_epi32(isum[t], p16, vsc);
                }
            }
            for (int t = 0; t < NT; ++t) {
                acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(dw * y[t][ib].d), _mm512_cvtepi32_ps(isum[t]), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            out[t][r - r0] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

#endif // CSK_X86

} // namespace

// =================================================================================================
// Public Runtime Dispatch Entry Points
// =================================================================================================

void llama_moe_cs_quant_q8_0(
        llama_moe_cs_isa isa, const float * x, int8_t * qs_out, float * df_out, int64_t n) {
#if CSK_X86
    if (isa == LLAMA_MOE_CS_ISA_AVX512) {
        quant_q8_0_avx512(x, qs_out, df_out, n);
        return;
    }
    if (isa == LLAMA_MOE_CS_ISA_AVX2) {
        quant_q8_0_avx2(x, qs_out, df_out, n);
        return;
    }
#else
    (void) isa;
#endif
    quant_q8_0_scalar(x, qs_out, df_out, n);
}

void llama_moe_cs_quant_q8_k(
        llama_moe_cs_isa isa, const float * x, llama_moe_cs_q8k_blk * y_out, int64_t n) {
#if CSK_X86
    if (isa == LLAMA_MOE_CS_ISA_AVX512) {
        quant_q8_k_avx512(x, y_out, n);
        return;
    }
    if (isa == LLAMA_MOE_CS_ISA_AVX2) {
        quant_q8_k_avx2(x, y_out, n);
        return;
    }
#else
    (void) isa;
#endif
    quant_q8_k_scalar(x, y_out, n);
}

void llama_moe_cs_aif25_prep(
        llama_moe_cs_isa isa, int span, const float * x, int64_t K,
        int8_t * xq_out, float * xd_out, float * xs_out) {
#if CSK_X86
    if (isa == LLAMA_MOE_CS_ISA_AVX512) {
        aif25_prep_avx512(span, x, K, xq_out, xd_out, xs_out);
        return;
    }
    if (isa == LLAMA_MOE_CS_ISA_AVX2) {
        aif25_prep_avx2(span, x, K, xq_out, xd_out, xs_out);
        return;
    }
#else
    (void) isa;
#endif
    const ggml_type t = (span == 128) ? GGML_TYPE_AIF25_V3_128 : GGML_TYPE_AIF25_V3;
    const int sc_n    = span / AIF25_V3_CHUNK_K;
    for (int64_t sp = 0; sp < K / span; ++sp) {
        const float * x_sp = x + sp * span;
        bool nz = false;
        for (int i = 0; i < span && !nz; ++i) {
            uint32_t u;
            std::memcpy(&u, x_sp + i, sizeof(u));
            nz = (u << 1) != 0;
        }
        if (!nz) {
            std::memset(xq_out + sp * span, 0, span == 256 ? 256u : 128u);
            for (int ch = 0; ch < sc_n; ++ch) { xd_out[sp * sc_n + ch] = 0.0f; xs_out[sp * sc_n + ch] = 0.0f; }
            continue;
        }
        ggml_aif25_v3_rotate_pack_x_q8_1(t, x_sp, span, xq_out + sp * span, xd_out + sp * sc_n, xs_out + sp * sc_n);
    }
}

void llama_moe_cs_act_relu2_clamp(float * y, int64_t n, float limit) {
    if (limit > 0.0f) {
        const float inv = 1.0f / limit;
        for (int64_t i = 0; i < n; ++i) {
            const float z = y[i];
            if (z <= 0.0f) {
                y[i] = 0.0f;
            } else {
                const float v = std::tanh(z * inv) * limit;
                y[i] = v * v;
            }
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const float z = y[i];
            y[i] = (z > 0.0f) ? (z * z) : 0.0f;
        }
    }
}

void llama_moe_cs_act_swiglu(const float * gate, const float * up, float * out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void llama_moe_cs_dot_mxfp4(
        llama_moe_cs_isa isa, const char * w_base, size_t row_bytes,
        int64_t r0, int64_t r1, int64_t K, int nt,
        const int8_t * const * yq, const float * const * ydf,
        const float * e8m0_lut, float * const * out, bool skip_zero) {
    const int nb = (int) (K / 32);
    if (nt < 1 || nt > LLAMA_MOE_CS_MAX_NT) { return; }
#if CSK_X86
    if (isa != LLAMA_MOE_CS_ISA_SCALAR) {
        using fn_t = void (*)(const char *, size_t, int64_t, int64_t, int,
                              const int8_t * const *, const float * const *,
                              const float *, float * const *, bool);
        static const fn_t tbl_avx2[LLAMA_MOE_CS_MAX_NT] = {
            dot_mxfp4_avx2<1>, dot_mxfp4_avx2<2>, dot_mxfp4_avx2<3>, dot_mxfp4_avx2<4>,
            dot_mxfp4_avx2<5>, dot_mxfp4_avx2<6>, dot_mxfp4_avx2<7>, dot_mxfp4_avx2<8>,
        };
        static const fn_t tbl_avx512[LLAMA_MOE_CS_MAX_NT] = {
            dot_mxfp4_avx512<1>, dot_mxfp4_avx512<2>, dot_mxfp4_avx512<3>, dot_mxfp4_avx512<4>,
            dot_mxfp4_avx512<5>, dot_mxfp4_avx512<6>, dot_mxfp4_avx512<7>, dot_mxfp4_avx512<8>,
        };
        (isa == LLAMA_MOE_CS_ISA_AVX512 ? tbl_avx512 : tbl_avx2)[nt - 1](
            w_base, row_bytes, r0, r1, nb, yq, ydf, e8m0_lut, out, skip_zero);
        return;
    }
#else
    (void) isa;
#endif
    dot_mxfp4_scalar(w_base, row_bytes, r0, r1, nb, nt, yq, ydf, e8m0_lut, out, skip_zero);
}

void llama_moe_cs_dot_aif25(
        llama_moe_cs_isa isa, int span, const uint8_t * slab, int64_t K, int nt,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * out, bool skip_zero) {
    if (nt < 1 || nt > LLAMA_MOE_CS_MAX_NT) { return; }
#if CSK_X86
    if (isa != LLAMA_MOE_CS_ISA_SCALAR) {
        using fn_t = void (*)(int, const uint8_t *, int64_t, const int8_t * const *,
                              const float * const *, const float * const *, float * const *, bool);
        static const fn_t tbl_avx2[LLAMA_MOE_CS_MAX_NT] = {
            dot_aif25_avx2<1>, dot_aif25_avx2<2>, dot_aif25_avx2<3>, dot_aif25_avx2<4>,
            dot_aif25_avx2<5>, dot_aif25_avx2<6>, dot_aif25_avx2<7>, dot_aif25_avx2<8>,
        };
        static const fn_t tbl_avx512[LLAMA_MOE_CS_MAX_NT] = {
            dot_aif25_avx512<1>, dot_aif25_avx512<2>, dot_aif25_avx512<3>, dot_aif25_avx512<4>,
            dot_aif25_avx512<5>, dot_aif25_avx512<6>, dot_aif25_avx512<7>, dot_aif25_avx512<8>,
        };
        (isa == LLAMA_MOE_CS_ISA_AVX512 ? tbl_avx512 : tbl_avx2)[nt - 1](
            span, slab, K, xq, xd, xs, out, skip_zero);
        return;
    }
#else
    (void) isa;
#endif
    dot_aif25_scalar(span, slab, K, nt, xq, xd, xs, out, skip_zero);
}

void llama_moe_cs_dot_q4_k(
        llama_moe_cs_isa isa, const char * w_base, size_t row_bytes,
        int64_t r0, int64_t r1, int64_t K, int nt,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    const int nb = (int) (K / 256);
    if (nt < 1 || nt > LLAMA_MOE_CS_MAX_NT) { return; }
#if CSK_X86
    if (isa != LLAMA_MOE_CS_ISA_SCALAR) {
        using fn_t = void (*)(const char *, size_t, int64_t, int64_t, int,
                              const llama_moe_cs_q8k_blk * const *, float * const *, bool);
        static const fn_t tbl_avx2[LLAMA_MOE_CS_MAX_NT] = {
            dot_q4_k_avx2<1>, dot_q4_k_avx2<2>, dot_q4_k_avx2<3>, dot_q4_k_avx2<4>,
            dot_q4_k_avx2<5>, dot_q4_k_avx2<6>, dot_q4_k_avx2<7>, dot_q4_k_avx2<8>,
        };
        static const fn_t tbl_avx512[LLAMA_MOE_CS_MAX_NT] = {
            dot_q4_k_avx512<1>, dot_q4_k_avx512<2>, dot_q4_k_avx512<3>, dot_q4_k_avx512<4>,
            dot_q4_k_avx512<5>, dot_q4_k_avx512<6>, dot_q4_k_avx512<7>, dot_q4_k_avx512<8>,
        };
        (isa == LLAMA_MOE_CS_ISA_AVX512 ? tbl_avx512 : tbl_avx2)[nt - 1](
            w_base, row_bytes, r0, r1, nb, y, out, skip_zero);
        return;
    }
#else
    (void) isa;
#endif
    dot_q4_k_scalar(w_base, row_bytes, r0, r1, nb, nt, y, out, skip_zero);
}

void llama_moe_cs_dot_iq4_xs(
        llama_moe_cs_isa isa, const char * w_base, size_t row_bytes,
        int64_t r0, int64_t r1, int64_t K, int nt,
        const llama_moe_cs_q8k_blk * const * y, float * const * out, bool skip_zero) {
    const int nb = (int) (K / 256);
    if (nt < 1 || nt > LLAMA_MOE_CS_MAX_NT) { return; }
#if CSK_X86
    if (isa != LLAMA_MOE_CS_ISA_SCALAR) {
        using fn_t = void (*)(const char *, size_t, int64_t, int64_t, int,
                              const llama_moe_cs_q8k_blk * const *, float * const *, bool);
        static const fn_t tbl_avx2[LLAMA_MOE_CS_MAX_NT] = {
            dot_iq4_xs_avx2<1>, dot_iq4_xs_avx2<2>, dot_iq4_xs_avx2<3>, dot_iq4_xs_avx2<4>,
            dot_iq4_xs_avx2<5>, dot_iq4_xs_avx2<6>, dot_iq4_xs_avx2<7>, dot_iq4_xs_avx2<8>,
        };
        static const fn_t tbl_avx512[LLAMA_MOE_CS_MAX_NT] = {
            dot_iq4_xs_avx512<1>, dot_iq4_xs_avx512<2>, dot_iq4_xs_avx512<3>, dot_iq4_xs_avx512<4>,
            dot_iq4_xs_avx512<5>, dot_iq4_xs_avx512<6>, dot_iq4_xs_avx512<7>, dot_iq4_xs_avx512<8>,
        };
        (isa == LLAMA_MOE_CS_ISA_AVX512 ? tbl_avx512 : tbl_avx2)[nt - 1](
            w_base, row_bytes, r0, r1, nb, y, out, skip_zero);
        return;
    }
#else
    (void) isa;
#endif
    dot_iq4_xs_scalar(w_base, row_bytes, r0, r1, nb, nt, y, out, skip_zero);
}

// =================================================================================================
// Channel-major plane view: build, active-pair scan, and sparse FP32 dot products
// =================================================================================================

namespace {

// Doubled E2M1 values (kvalues_mxfp4) and Q4_0 offsets (q - 8) as FP32 lookup tables.
alignas(64) static const float k_pv_mxfp4_f32[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};
alignas(64) static const float k_pv_q4_0_f32[16] = {
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f
};

CSK_FINL int pv_ctz32(uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i;
    _BitScanForward(&i, x);
    return (int) i;
#else
    return __builtin_ctz(x);
#endif
}

CSK_FINL size_t pv_group_bytes(bool q4_0, int64_t n_out) {
    return (q4_0 ? LLAMA_MOE_CS_PV_Q4_0_GROUP : LLAMA_MOE_CS_PV_MXFP4_GROUP) * (size_t) n_out;
}

CSK_FINL size_t pv_scale_bytes(bool q4_0) {
    return q4_0 ? 2u : 1u;
}

static void plane_view_build_rows_scalar(
        bool q4_0, const char * w_rows, size_t row_bytes, int64_t n_out, int64_t n_in,
        int64_t ra, int64_t rb, uint8_t * view) {
    const int64_t G   = n_in / 32;
    const size_t  gs  = pv_group_bytes(q4_0, n_out);
    const size_t  sb  = pv_scale_bytes(q4_0);
    const size_t  blk = sb + 16;
    for (int64_t r = ra; r < rb; ++r) {
        const uint8_t * row = (const uint8_t *) w_rows + (size_t) r * row_bytes;
        for (int64_t g = 0; g < G; ++g) {
            const uint8_t * b = row + (size_t) g * blk;
            uint8_t * grp     = view + (size_t) g * gs;
            std::memcpy(grp + (size_t) r * sb, b, sb);
            uint8_t * planes  = grp + sb * (size_t) n_out;
            for (int p = 0; p < 16; ++p) {
                planes[(size_t) p * (size_t) n_out + (size_t) r] = b[sb + (size_t) p];
            }
        }
    }
}

template <bool Q4>
static void dot_sparse_planes_scalar(
        const uint8_t * view, int64_t n_out, int64_t ra, int64_t rb, int nt,
        const float * const * h, const uint16_t * pairs, int n_pairs, const float * e8m0,
        float * const * out, int64_t out_off) {
    const float * tbl  = Q4 ? k_pv_q4_0_f32 : k_pv_mxfp4_f32;
    const size_t  gs   = pv_group_bytes(Q4, n_out);
    const size_t  poff = pv_scale_bytes(Q4) * (size_t) n_out;
    for (int64_t r = ra; r < rb; ++r) {
        float acc[LLAMA_MOE_CS_MAX_NT] = {};
        int i = 0;
        while (i < n_pairs) {
            const int g = pairs[i] >> 4;
            const uint8_t * grp = view + (size_t) g * gs;
            float s[LLAMA_MOE_CS_MAX_NT] = {};
            do {
                const int p     = pairs[i] & 15;
                const uint8_t b = grp[poff + (size_t) p * (size_t) n_out + (size_t) r];
                const float wl  = tbl[b & 15];
                const float wh  = tbl[b >> 4];
                for (int t = 0; t < nt; ++t) {
                    const float * hb = h[t] + (size_t) g * 32u;
                    s[t] = std::fmaf(wl, hb[p], s[t]);
                    s[t] = std::fmaf(wh, hb[p + 16], s[t]);
                }
                ++i;
            } while (i < n_pairs && (pairs[i] >> 4) == g);
            float sc;
            if (Q4) {
                uint16_t d;
                std::memcpy(&d, grp + 2 * (size_t) r, sizeof(d));
                sc = f16_to_f32(d);
            } else {
                sc = e8m0[grp[r]];
            }
            for (int t = 0; t < nt; ++t) {
                acc[t] = std::fmaf(sc, s[t], acc[t]);
            }
        }
        // + 0.0f maps -0 to +0: a skipped group may leave an underflowed -0 where the dense sum adds +0
        for (int t = 0; t < nt; ++t) {
            out[t][out_off + (r - ra)] = acc[t] + 0.0f;
        }
    }
}

static int scan_active_pairs_scalar(int nt, const float * const * h, int64_t n_in, uint16_t * pairs) {
    int n = 0;
    for (int64_t g = 0; g < n_in / 32; ++g) {
        uint32_t nz = 0;
        for (int t = 0; t < nt; ++t) {
            const float * hb = h[t] + (size_t) g * 32u;
            for (int j = 0; j < 32; ++j) {
                nz |= (uint32_t) (hb[j] != 0.0f) << j;
            }
        }
        uint32_t m = (nz | (nz >> 16)) & 0xFFFFu;
        while (m) {
            pairs[n++] = (uint16_t) (g * 16 + pv_ctz32(m));
            m &= m - 1;
        }
    }
    return n;
}

#if CSK_X86

// out[c] = column c of the 16x16 byte matrix whose rows are in[0..15].
CSK_INL_AVX2 void pv_transpose16x16_u8(const __m128i in[16], __m128i out[16]) {
    __m128i t[16], u[16], v[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i + 0] = _mm_unpacklo_epi8(in[2 * i], in[2 * i + 1]);
        t[2 * i + 1] = _mm_unpackhi_epi8(in[2 * i], in[2 * i + 1]);
    }
    for (int j = 0; j < 4; ++j) {
        u[4 * j + 0] = _mm_unpacklo_epi16(t[4 * j + 0], t[4 * j + 2]);
        u[4 * j + 1] = _mm_unpackhi_epi16(t[4 * j + 0], t[4 * j + 2]);
        u[4 * j + 2] = _mm_unpacklo_epi16(t[4 * j + 1], t[4 * j + 3]);
        u[4 * j + 3] = _mm_unpackhi_epi16(t[4 * j + 1], t[4 * j + 3]);
    }
    for (int hh = 0; hh < 2; ++hh) {
        for (int k = 0; k < 4; ++k) {
            v[8 * hh + 2 * k + 0] = _mm_unpacklo_epi32(u[8 * hh + k], u[8 * hh + 4 + k]);
            v[8 * hh + 2 * k + 1] = _mm_unpackhi_epi32(u[8 * hh + k], u[8 * hh + 4 + k]);
        }
    }
    for (int k = 0; k < 4; ++k) {
        for (int m = 0; m < 2; ++m) {
            out[4 * k + 2 * m + 0] = _mm_unpacklo_epi64(v[2 * k + m], v[8 + 2 * k + m]);
            out[4 * k + 2 * m + 1] = _mm_unpackhi_epi64(v[2 * k + m], v[8 + 2 * k + m]);
        }
    }
}

CSK_TGT_AVX2 static void plane_view_build_avx2(
        bool q4_0, const char * w_rows, size_t row_bytes, int64_t n_out, int64_t n_in, uint8_t * view) {
    const int64_t G   = n_in / 32;
    const size_t  gs  = pv_group_bytes(q4_0, n_out);
    const size_t  sb  = pv_scale_bytes(q4_0);
    const size_t  blk = sb + 16;
    const int64_t r16 = n_out & ~(int64_t) 15;
    for (int64_t r = 0; r < r16; r += 16) {
        const uint8_t * rows = (const uint8_t *) w_rows + (size_t) r * row_bytes;
        for (int64_t g = 0; g < G; ++g) {
            const size_t boff = (size_t) g * blk;
            uint8_t * grp     = view + (size_t) g * gs;
            uint8_t * planes  = grp + sb * (size_t) n_out + (size_t) r;
            __m128i in[16], col[16];
            for (int i = 0; i < 16; ++i) {
                const uint8_t * b = rows + (size_t) i * row_bytes + boff;
                std::memcpy(grp + (size_t) (r + i) * sb, b, sb);
                in[i] = _mm_loadu_si128((const __m128i *) (b + sb));
            }
            pv_transpose16x16_u8(in, col);
            for (int p = 0; p < 16; ++p) {
                _mm_storeu_si128((__m128i *) (planes + (size_t) p * (size_t) n_out), col[p]);
            }
        }
    }
    plane_view_build_rows_scalar(q4_0, w_rows, row_bytes, n_out, n_in, r16, n_out, view);
}

CSK_TGT_AVX2 static int scan_active_pairs_avx2(int nt, const float * const * h, int64_t n_in, uint16_t * pairs) {
    int n = 0;
    const __m256 z = _mm256_setzero_ps();
    for (int64_t g = 0; g < n_in / 32; ++g) {
        uint32_t nz = 0;
        for (int t = 0; t < nt; ++t) {
            const float * hb = h[t] + (size_t) g * 32u;
            for (int q = 0; q < 4; ++q) {
                const __m256 c = _mm256_cmp_ps(_mm256_loadu_ps(hb + 8 * q), z, _CMP_NEQ_UQ);
                nz |= (uint32_t) _mm256_movemask_ps(c) << (8 * q);
            }
        }
        uint32_t m = (nz | (nz >> 16)) & 0xFFFFu;
        while (m) {
            pairs[n++] = (uint16_t) (g * 16 + pv_ctz32(m));
            m &= m - 1;
        }
    }
    return n;
}

CSK_TGT_AVX512 static int scan_active_pairs_avx512(int nt, const float * const * h, int64_t n_in, uint16_t * pairs) {
    int n = 0;
    const __m512 z = _mm512_setzero_ps();
    for (int64_t g = 0; g < n_in / 32; ++g) {
        uint32_t nz = 0;
        for (int t = 0; t < nt; ++t) {
            const float * hb = h[t] + (size_t) g * 32u;
            const uint32_t m0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(hb +  0), z, _CMP_NEQ_UQ);
            const uint32_t m1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(hb + 16), z, _CMP_NEQ_UQ);
            nz |= m0 | (m1 << 16);
        }
        uint32_t m = (nz | (nz >> 16)) & 0xFFFFu;
        while (m) {
            pairs[n++] = (uint16_t) (g * 16 + pv_ctz32(m));
            m &= m - 1;
        }
    }
    return n;
}

// 16-entry FP32 table lookup on the low 4 bits of each 32-bit lane (AVX2 has 8-entry permutes only).
CSK_INL_AVX2 __m256 pv_lut16_avx2(__m256 lo, __m256 hi, __m256i idx) {
    const __m256 a = _mm256_permutevar8x32_ps(lo, idx);
    const __m256 b = _mm256_permutevar8x32_ps(hi, idx);
    return _mm256_blendv_ps(a, b, _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
}

// ggml_e8m0_to_fp32_half for 8 exponent bytes.
CSK_INL_AVX2 __m256 pv_e8m0_half_avx2(const uint8_t * e8) {
    const __m256i e    = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) e8));
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub  = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    const __m256i lt2  = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(norm, sub, lt2));
}

template <bool Q4, int NT, int RV>
CSK_TGT_AVX2 static void dot_sparse_planes_avx2(
        const uint8_t * CSK_RESTRICT view, int64_t n_out, int64_t ra, int64_t rb,
        const float * const * h, const uint16_t * CSK_RESTRICT pairs, int n_pairs,
        float * const * out, int64_t out_off) {
    const float * tbl  = Q4 ? k_pv_q4_0_f32 : k_pv_mxfp4_f32;
    const __m256 lut_l = _mm256_load_ps(tbl);
    const __m256 lut_h = _mm256_load_ps(tbl + 8);
    const size_t gs    = pv_group_bytes(Q4, n_out);
    const size_t poff  = pv_scale_bytes(Q4) * (size_t) n_out;
    constexpr int PF   = 8;
    for (int64_t r = ra; r < rb; r += 8 * RV) {
        __m256 acc[NT][RV];
        for (int t = 0; t < NT; ++t) { for (int v = 0; v < RV; ++v) { acc[t][v] = _mm256_setzero_ps(); } }
        int i = 0;
        while (i < n_pairs) {
            const int g = pairs[i] >> 4;
            const uint8_t * grp = view + (size_t) g * gs;
            __m256 s[NT][RV];
            for (int t = 0; t < NT; ++t) { for (int v = 0; v < RV; ++v) { s[t][v] = _mm256_setzero_ps(); } }
            do {
                if (i + PF < n_pairs) {
                    const int pg = pairs[i + PF] >> 4;
                    _mm_prefetch((const char *) (view + (size_t) pg * gs + poff + (size_t) (pairs[i + PF] & 15) * (size_t) n_out + (size_t) r), _MM_HINT_T0);
                }
                const int p = pairs[i] & 15;
                const uint8_t * pl = grp + poff + (size_t) p * (size_t) n_out + (size_t) r;
                for (int v = 0; v < RV; ++v) {
                    const __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (pl + 8 * v)));
                    const __m256 wl   = pv_lut16_avx2(lut_l, lut_h, idx);
                    const __m256 wh   = pv_lut16_avx2(lut_l, lut_h, _mm256_srli_epi32(idx, 4));
                    for (int t = 0; t < NT; ++t) {
                        const float * hb = h[t] + (size_t) g * 32u;
                        s[t][v] = _mm256_fmadd_ps(wl, _mm256_broadcast_ss(hb + p), s[t][v]);
                        s[t][v] = _mm256_fmadd_ps(wh, _mm256_broadcast_ss(hb + p + 16), s[t][v]);
                    }
                }
                ++i;
            } while (i < n_pairs && (pairs[i] >> 4) == g);
            for (int v = 0; v < RV; ++v) {
                __m256 sc;
                if (Q4) {
                    alignas(32) float d[8];
                    for (int j = 0; j < 8; ++j) {
                        uint16_t hv;
                        std::memcpy(&hv, grp + 2 * (size_t) (r + 8 * v + j), sizeof(hv));
                        d[j] = f16_to_f32(hv);
                    }
                    sc = _mm256_load_ps(d);
                } else {
                    sc = pv_e8m0_half_avx2(grp + r + 8 * v);
                }
                for (int t = 0; t < NT; ++t) { acc[t][v] = _mm256_fmadd_ps(sc, s[t][v], acc[t][v]); }
            }
        }
        for (int t = 0; t < NT; ++t) {
            for (int v = 0; v < RV; ++v) {
                _mm256_storeu_ps(out[t] + out_off + (r - ra) + 8 * v, _mm256_add_ps(acc[t][v], _mm256_setzero_ps()));
            }
        }
    }
}

// ggml_e8m0_to_fp32_half for 16 exponent bytes.
CSK_INL_AVX512 __m512 pv_e8m0_half_avx512(const uint8_t * e8) {
    const __m512i e    = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) e8));
    const __m512i norm = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __m512i sub  = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    const __mmask16 lt2 = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(norm, lt2, sub));
}

template <bool Q4, int NT, int RV>
CSK_TGT_AVX512 static void dot_sparse_planes_avx512(
        const uint8_t * CSK_RESTRICT view, int64_t n_out, int64_t ra, int64_t rb,
        const float * const * h, const uint16_t * CSK_RESTRICT pairs, int n_pairs,
        float * const * out, int64_t out_off) {
    const __m512 lut  = _mm512_load_ps(Q4 ? k_pv_q4_0_f32 : k_pv_mxfp4_f32);
    const size_t gs   = pv_group_bytes(Q4, n_out);
    const size_t poff = pv_scale_bytes(Q4) * (size_t) n_out;
    constexpr int PF  = 8;
    for (int64_t r = ra; r < rb; r += 16 * RV) {
        __m512 acc[NT][RV];
        for (int t = 0; t < NT; ++t) { for (int v = 0; v < RV; ++v) { acc[t][v] = _mm512_setzero_ps(); } }
        int i = 0;
        while (i < n_pairs) {
            const int g = pairs[i] >> 4;
            const uint8_t * grp = view + (size_t) g * gs;
            __m512 s[NT][RV];
            for (int t = 0; t < NT; ++t) { for (int v = 0; v < RV; ++v) { s[t][v] = _mm512_setzero_ps(); } }
            do {
                if (i + PF < n_pairs) {
                    const int pg = pairs[i + PF] >> 4;
                    _mm_prefetch((const char *) (view + (size_t) pg * gs + poff + (size_t) (pairs[i + PF] & 15) * (size_t) n_out + (size_t) r), _MM_HINT_T0);
                }
                const int p = pairs[i] & 15;
                const uint8_t * pl = grp + poff + (size_t) p * (size_t) n_out + (size_t) r;
                for (int v = 0; v < RV; ++v) {
                    const __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (pl + 16 * v)));
                    const __m512 wl   = _mm512_permutexvar_ps(idx, lut);
                    const __m512 wh   = _mm512_permutexvar_ps(_mm512_srli_epi32(idx, 4), lut);
                    for (int t = 0; t < NT; ++t) {
                        const float * hb = h[t] + (size_t) g * 32u;
                        s[t][v] = _mm512_fmadd_ps(wl, _mm512_set1_ps(hb[p]), s[t][v]);
                        s[t][v] = _mm512_fmadd_ps(wh, _mm512_set1_ps(hb[p + 16]), s[t][v]);
                    }
                }
                ++i;
            } while (i < n_pairs && (pairs[i] >> 4) == g);
            for (int v = 0; v < RV; ++v) {
                const __m512 sc = Q4
                    ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (grp + 2 * (size_t) (r + 16 * v))))
                    : pv_e8m0_half_avx512(grp + r + 16 * v);
                for (int t = 0; t < NT; ++t) { acc[t][v] = _mm512_fmadd_ps(sc, s[t][v], acc[t][v]); }
            }
        }
        for (int t = 0; t < NT; ++t) {
            for (int v = 0; v < RV; ++v) {
                _mm512_storeu_ps(out[t] + out_off + (r - ra) + 16 * v, _mm512_add_ps(acc[t][v], _mm512_setzero_ps()));
            }
        }
    }
}

#endif // CSK_X86

using pv_tile_fn = void (*)(const uint8_t *, int64_t, int64_t, int64_t, const float * const *,
                            const uint16_t *, int, float * const *, int64_t);

struct pv_tile_sel {
    pv_tile_fn wide   = nullptr; // RV vectors per row tile
    pv_tile_fn narrow = nullptr; // one vector per row tile
    int        vl     = 1;       // rows per vector
    int        rv     = 1;
};

#if CSK_X86
template <bool Q4, int NT>
static pv_tile_sel pv_pick_avx512() {
    constexpr int RV = NT <= 2 ? 4 : (NT <= 4 ? 2 : 1);
    return { dot_sparse_planes_avx512<Q4, NT, RV>, dot_sparse_planes_avx512<Q4, NT, 1>, 16, RV };
}

template <bool Q4, int NT>
static pv_tile_sel pv_pick_avx2() {
    constexpr int RV = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
    return { dot_sparse_planes_avx2<Q4, NT, RV>, dot_sparse_planes_avx2<Q4, NT, 1>, 8, RV };
}

template <bool Q4>
static pv_tile_sel pv_pick(llama_moe_cs_isa isa, int nt) {
    if (isa == LLAMA_MOE_CS_ISA_AVX512) {
        switch (nt) {
            case 1: return pv_pick_avx512<Q4, 1>();
            case 2: return pv_pick_avx512<Q4, 2>();
            case 3: return pv_pick_avx512<Q4, 3>();
            case 4: return pv_pick_avx512<Q4, 4>();
            case 5: return pv_pick_avx512<Q4, 5>();
            case 6: return pv_pick_avx512<Q4, 6>();
            case 7: return pv_pick_avx512<Q4, 7>();
            default: return pv_pick_avx512<Q4, 8>();
        }
    }
    switch (nt) {
        case 1: return pv_pick_avx2<Q4, 1>();
        case 2: return pv_pick_avx2<Q4, 2>();
        case 3: return pv_pick_avx2<Q4, 3>();
        default: return pv_pick_avx2<Q4, 4>();
    }
}
#endif

template <bool Q4>
static void dot_sparse_planes_dispatch(
        llama_moe_cs_isa isa, const uint8_t * view, int64_t n_out, int64_t r0, int64_t r1, int nt,
        const float * const * h, const uint16_t * pairs, int n_pairs, const float * e8m0,
        float * const * out) {
    if (nt < 1 || nt > LLAMA_MOE_CS_MAX_NT || r1 <= r0) {
        return;
    }
    if (n_pairs <= 0) {
        for (int t = 0; t < nt; ++t) {
            std::fill(out[t], out[t] + (r1 - r0), 0.0f);
        }
        return;
    }
    int64_t r = r0;
#if CSK_X86
    if (isa != LLAMA_MOE_CS_ISA_SCALAR) {
        // AVX2 has 16 YMM registers: run more than 4 tokens as chunks of at most 4 (tokens are independent).
        const int chunk = isa == LLAMA_MOE_CS_ISA_AVX512 ? nt : 4;
        int64_t r_done = r0;
        for (int t0 = 0; t0 < nt; t0 += chunk) {
            const int ntc = std::min(chunk, nt - t0);
            const pv_tile_sel sel = pv_pick<Q4>(isa, ntc);
            const int64_t wide = (int64_t) sel.vl * sel.rv;
            const int64_t rw   = r0 + (r1 - r0) / wide * wide;
            const int64_t rn   = rw + (r1 - rw) / sel.vl * sel.vl;
            if (rw > r0) {
                sel.wide(view, n_out, r0, rw, h + t0, pairs, n_pairs, out + t0, 0);
            }
            if (rn > rw) {
                sel.narrow(view, n_out, rw, rn, h + t0, pairs, n_pairs, out + t0, rw - r0);
            }
            r_done = rn;
        }
        r = r_done;
    }
#else
    (void) isa;
#endif
    if (r < r1) {
        dot_sparse_planes_scalar<Q4>(view, n_out, r, r1, nt, h, pairs, n_pairs, e8m0, out, r - r0);
    }
}

} // namespace

size_t llama_moe_cs_plane_view_nbytes(bool q4_0, int64_t n_out, int64_t n_in) {
    return pv_group_bytes(q4_0, n_out) * (size_t) (n_in / 32);
}

void llama_moe_cs_plane_view_build_mxfp4(
        llama_moe_cs_isa isa, const char * w_rows, size_t row_bytes, int64_t n_out, int64_t n_in, uint8_t * view_out) {
#if CSK_X86
    if (isa != LLAMA_MOE_CS_ISA_SCALAR) {
        plane_view_build_avx2(false, w_rows, row_bytes, n_out, n_in, view_out);
        return;
    }
#else
    (void) isa;
#endif
    plane_view_build_rows_scalar(false, w_rows, row_bytes, n_out, n_in, 0, n_out, view_out);
}

void llama_moe_cs_plane_view_build_q4_0(
        llama_moe_cs_isa isa, const char * w_rows, size_t row_bytes, int64_t n_out, int64_t n_in, uint8_t * view_out) {
#if CSK_X86
    if (isa != LLAMA_MOE_CS_ISA_SCALAR) {
        plane_view_build_avx2(true, w_rows, row_bytes, n_out, n_in, view_out);
        return;
    }
#else
    (void) isa;
#endif
    plane_view_build_rows_scalar(true, w_rows, row_bytes, n_out, n_in, 0, n_out, view_out);
}

void llama_moe_cs_plane_view_unpack(
        bool q4_0, const uint8_t * view, int64_t n_out, int64_t n_in, char * w_rows_out, size_t row_bytes) {
    const int64_t G   = n_in / 32;
    const size_t  gs  = pv_group_bytes(q4_0, n_out);
    const size_t  sb  = pv_scale_bytes(q4_0);
    const size_t  blk = sb + 16;
    for (int64_t r = 0; r < n_out; ++r) {
        uint8_t * row = (uint8_t *) w_rows_out + (size_t) r * row_bytes;
        for (int64_t g = 0; g < G; ++g) {
            const uint8_t * grp = view + (size_t) g * gs;
            uint8_t * b = row + (size_t) g * blk;
            std::memcpy(b, grp + (size_t) r * sb, sb);
            for (int p = 0; p < 16; ++p) {
                b[sb + (size_t) p] = grp[sb * (size_t) n_out + (size_t) p * (size_t) n_out + (size_t) r];
            }
        }
    }
}

int llama_moe_cs_scan_active_pairs(
        llama_moe_cs_isa isa, int nt, const float * const * h, int64_t n_in, uint16_t * pairs_out) {
    if (nt < 1 || nt > LLAMA_MOE_CS_MAX_NT) {
        return 0;
    }
#if CSK_X86
    if (isa == LLAMA_MOE_CS_ISA_AVX512) {
        return scan_active_pairs_avx512(nt, h, n_in, pairs_out);
    }
    if (isa == LLAMA_MOE_CS_ISA_AVX2) {
        return scan_active_pairs_avx2(nt, h, n_in, pairs_out);
    }
#else
    (void) isa;
#endif
    return scan_active_pairs_scalar(nt, h, n_in, pairs_out);
}

void llama_moe_cs_dot_mxfp4_sparse_planes(
        llama_moe_cs_isa isa, const uint8_t * view, int64_t n_out, int64_t r0, int64_t r1, int nt,
        const float * const * h, const uint16_t * pairs, int n_pairs, const float * e8m0_lut, float * const * out) {
    dot_sparse_planes_dispatch<false>(isa, view, n_out, r0, r1, nt, h, pairs, n_pairs,
                                      e8m0_lut ? e8m0_lut : llama_moe_cs_e8m0_half_lut(), out);
}

void llama_moe_cs_dot_q4_0_sparse_planes(
        llama_moe_cs_isa isa, const uint8_t * view, int64_t n_out, int64_t r0, int64_t r1, int nt,
        const float * const * h, const uint16_t * pairs, int n_pairs, float * const * out) {
    dot_sparse_planes_dispatch<true>(isa, view, n_out, r0, r1, nt, h, pairs, n_pairs, nullptr, out);
}
