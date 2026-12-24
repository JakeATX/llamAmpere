#include "ggml-aif25v3.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t aif25_v3_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

static inline int aif25_v3_sign_neg(int i) {
    return (int) ((aif25_v3_sign_bits[i >> 5] >> (i & 31)) & 1u);
}

static inline void aif25_v3_fwht_inplace(float * x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + h];
                x[i + j]     = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
}

static inline void aif25_v3_rotate_block(const float * src, float * dst, int n) {
    const float norm = (n == 256) ? 0.0625f : 0.08838834764831845f;
    for (int i = 0; i < n; ++i) {
        dst[i] = aif25_v3_sign_neg(i) ? -src[i] : src[i];
    }
    aif25_v3_fwht_inplace(dst, n);
    for (int i = 0; i < n; ++i) {
        dst[i] *= norm;
    }
}

static inline void aif25_v3_unrotate_block_inplace(float * x, int n) {
    const float norm = (n == 256) ? 0.0625f : 0.08838834764831845f;
    aif25_v3_fwht_inplace(x, n);
    for (int i = 0; i < n; ++i) {
        x[i] *= aif25_v3_sign_neg(i) ? -norm : norm;
    }
}

static inline uint16_t aif25_v3_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t) sign;
        }
        mant |= 0x800000u;
        const int sh = 14 - exp;
        const uint32_t rem  = mant & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        uint32_t q = mant >> sh;
        if (rem > half || (rem == half && (q & 1u))) {
            q++;
        }
        return (uint16_t) (sign | q);
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7BFFu);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    int e = exp;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) {
            q = 0;
            e++;
            if (e >= 31) {
                return (uint16_t) (sign | 0x7BFFu);
            }
        }
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | q);
}

static inline float aif25_v3_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -1;
            do {
                e++;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            u = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}

static inline uint32_t aif25_v3_funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    if (sh == 0u) {
        return lo;
    }
    return (lo >> sh) | (hi << (32u - sh));
}

static inline void aif25_v3_extract_t_windows(int t, const uint32_t rp[10], uint32_t f[4]) {
    const uint32_t sh0 = (t & 1) ? 16u : 0u;
    const int w_base   = (t * 5) >> 1;
    const uint32_t wa  = rp[w_base];
    const uint32_t wb  = rp[w_base + 1];
    const uint32_t wc  = rp[w_base + 2];
    const uint32_t wd  = rp[(w_base + 3 == 10) ? 0 : (w_base + 3)];
    const uint32_t u0  = aif25_v3_funnel_r(wa, wb, sh0);
    const uint32_t u1  = aif25_v3_funnel_r(wb, wc, sh0);
    const uint32_t u2  = aif25_v3_funnel_r(wc, wd, sh0);
    f[0] = u0;
    f[1] = aif25_v3_funnel_r(u0, u1, 20u);
    f[2] = aif25_v3_funnel_r(u1, u2,  8u);
    f[3] = aif25_v3_funnel_r(u1, u2, 28u);
}

static inline void aif25_v3_pack_row_states_10w(const uint16_t st[64], uint32_t w10[10]) {
    memset(w10, 0, 10 * sizeof(uint32_t));
    for (int k = 0; k < 64; ++k) {
        const uint32_t b5 = ((uint32_t) st[k] >> 11) & 31u;
        const int bit0 = (5 * k + 11) % 320;
        for (int b = 0; b < 5; ++b) {
            const int pos = (bit0 + b) % 320;
            if ((b5 >> b) & 1u) {
                w10[pos >> 5] |= (1u << (pos & 31));
            }
        }
    }
}

size_t ggml_aif25_v3_slab_nbytes(enum ggml_type type, int64_t K) {
    const int span = ggml_aif25_v3_span(type);
    if (span == 0 || K <= 0 || (K % span) != 0) {
        return 0;
    }
    const size_t blk_bytes = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const size_t n_spans   = (size_t) (K / span);
    if (n_spans > SIZE_MAX / blk_bytes) {
        return 0;
    }
    return n_spans * blk_bytes;
}

bool ggml_aif25_v3_validate_data(enum ggml_type type, const void * data, size_t nbytes) {
    const int span = ggml_aif25_v3_span(type);
    if (span == 0 || data == NULL) {
        return false;
    }
    const size_t blk_bytes = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    if ((nbytes % blk_bytes) != 0) {
        return false;
    }
    const size_t n_blks = nbytes / blk_bytes;
    const uint8_t * u8  = (const uint8_t *) data;
    for (size_t b = 0; b < n_blks; ++b) {
        const uint8_t * blk = u8 + b * blk_bytes;
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            uint16_t hf;
            memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            // Reject FP16 NaN and +/-Inf (exponent == 31)
            if ((hf & 0x7FFFu) >= 0x7C00u) {
                return false;
            }
        }
    }
    return true;
}

// Per-call 1D 46-level Irwin-Hall Viterbi encoder workspace (thread-safe, zero global mutable state)
typedef struct {
    float   lev_v[AIF25_V3_IH3_LEVELS];
    float   rms_q;
    uint8_t idx0[65536];
    uint8_t idx1[65536];
    float   cur[65536];
    float   nxt[65536];
    float   mscr[2048];
    float   em0[64 * 64];
    float   em1[64 * 64];
    uint8_t arg[64 * 2048];
} aif25_v3_enc_ws;

static aif25_v3_enc_ws * aif25_v3_enc_ws_create(void) {
    aif25_v3_enc_ws * ws = (aif25_v3_enc_ws *) malloc(sizeof(aif25_v3_enc_ws));
    if (!ws) {
        return NULL;
    }
    double sq = 0.0;
    for (uint32_t s = 0; s < 65536u; ++s) {
        uint8_t u0, u1;
        ggml_aif25_v3_decode_state_u8(s, &u0, &u1);
        ws->idx0[s] = u0;
        ws->idx1[s] = u1;
        const double q0 = (double) u0 - (double) AIF25_V3_IH3_BIAS;
        const double q1 = (double) u1 - (double) AIF25_V3_IH3_BIAS;
        sq += q0 * q0 + q1 * q1;
    }
    ws->rms_q = (float) sqrt(sq / (2.0 * 65536.0));
    for (int i = 0; i < AIF25_V3_IH3_LEVELS; ++i) {
        ws->lev_v[i] = ((float) i - AIF25_V3_IH3_BIAS) / ws->rms_q;
    }
    return ws;
}

static void aif25_v3_viterbi_pass(aif25_v3_enc_ws * ws, int r_off, int start, uint16_t out_st[64]) {
    const int S     = 65536;
    const int tails = 2048;
    const uint8_t * i0 = ws->idx0;
    const uint8_t * i1 = ws->idx1;
    float * cur = ws->cur;
    float * nxt = ws->nxt;

    const int p0 = r_off & 63;
    const float * e0 = ws->em0 + (size_t) p0 * 64u;
    const float * e1 = ws->em1 + (size_t) p0 * 64u;
    for (int s = 0; s < S; ++s) {
        cur[s] = (start >= 0 && (s & 2047) != start) ? 1e30f : (e0[i0[s]] + e1[i1[s]]);
    }

    for (int step = 1; step < 64; ++step) {
        const int p = (step + r_off) & 63;
        uint8_t * choice = ws->arg + (size_t) step * (size_t) tails;
        for (int t = 0; t < tails; ++t) {
            const float * cp = cur + ((size_t) t << 5);
            float bc = cp[0];
            uint8_t blo = 0;
            for (int lo = 1; lo < 32; ++lo) {
                if (cp[lo] < bc) {
                    bc  = cp[lo];
                    blo = (uint8_t) lo;
                }
            }
            ws->mscr[t] = bc;
            choice[t]   = blo;
        }
        const float * ep0 = ws->em0 + (size_t) p * 64u;
        const float * ep1 = ws->em1 + (size_t) p * 64u;
        for (int s = 0; s < S; ++s) {
            nxt[s] = ws->mscr[s & 2047] + ep0[i0[s]] + ep1[i1[s]];
        }
        float * tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    int best = 0;
    float bc = 1e30f;
    for (int s = 0; s < S; ++s) {
        if ((start < 0 || (s >> 5) == start) && cur[s] < bc) {
            bc   = cur[s];
            best = s;
        }
    }
    for (int step = 63; step >= 0; --step) {
        out_st[step] = (uint16_t) best;
        if (step > 0) {
            const int t = best & 2047;
            best = (t << 5) | (int) ws->arg[(size_t) step * (size_t) tails + (size_t) t];
        }
    }
}

static void aif25_v3_encode_p64(aif25_v3_enc_ws * ws, const float target128[128], uint16_t out_states[64]) {
    for (int p = 0; p < 64; ++p) {
        const float y0 = target128[2 * p + 0];
        const float y1 = target128[2 * p + 1];
        float * ep0 = ws->em0 + (size_t) p * 64u;
        float * ep1 = ws->em1 + (size_t) p * 64u;
        for (int i = 0; i < AIF25_V3_IH3_LEVELS; ++i) {
            const float d0 = ws->lev_v[i] - y0;
            const float d1 = ws->lev_v[i] - y1;
            ep0[i] = d0 * d0;
            ep1[i] = d1 * d1;
        }
    }

    uint16_t st_roll[64];
    aif25_v3_viterbi_pass(ws, AIF25_V3_ROLL, -1, st_roll);
    const int start = (int) (st_roll[63 - AIF25_V3_ROLL] >> 5);
    aif25_v3_viterbi_pass(ws, 0, start, out_states);
}

static bool aif25_v3_quantize_slab_with_ws(
        aif25_v3_enc_ws * ws,
        enum ggml_type type,
        const float * x,
        int64_t K,
        void * dst_slab,
        size_t nbytes) {
    const int span    = ggml_aif25_v3_span(type);
    const size_t need = ggml_aif25_v3_slab_nbytes(type, K);
    if (span == 0 || need == 0 || nbytes < need || !x || !dst_slab) {
        return false;
    }

    const int sc_n       = span / AIF25_V3_CHUNK_K; // 2 or 1
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    uint8_t * dst_u8     = (uint8_t *) dst_slab;
    memset(dst_u8, 0, need);

    static const float smul_cands[] = { 1.00f, 1.05f, 1.10f };
    static const int   n_smul_cands = (int) (sizeof(smul_cands) / sizeof(smul_cands[0]));
    float rot_span[256];
    float qspan[256];
    float tgt[128];
    uint16_t st[64];

    for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
        const float * row_src = x + (size_t) r * (size_t) K;
        for (int64_t sp = 0; sp < n_span; ++sp) {
            aif25_v3_rotate_block(row_src + (size_t) sp * (size_t) span, rot_span, span);
            uint8_t * blk = dst_u8 + (size_t) sp * blk_b;

            double e2 = 0.0;
            for (int c = 0; c < span; ++c) {
                e2 += (double) rot_span[c] * (double) rot_span[c];
            }
            const float rrms = (float) sqrt(e2 / (double) span);
            if (!(rrms > 0.0f) || !isfinite(rrms)) {
                const uint16_t zero_h = 0u;
                memcpy(blk + (size_t) r * 2u, &zero_h, sizeof(zero_h));
                continue;
            }

            double best_mse = INFINITY;
            uint32_t best_w10[2][10];
            memset(best_w10, 0, sizeof(best_w10));
            uint16_t best_dh = 0u;
            bool have_best = false;

            for (int ci = 0; ci < n_smul_cands; ++ci) {
                const float inv = 1.0f / fmaxf(rrms * smul_cands[ci], 1e-12f);
                uint32_t cur_w10[2][10];
                for (int ch = 0; ch < sc_n; ++ch) {
                    const float * rch = rot_span + (size_t) ch * 128u;
                    for (int p = 0; p < 64; ++p) {
                        const int cp = ggml_aif25_v3_pair_to_colpair(p);
                        tgt[2 * p + 0] = rch[2 * cp + 0] * inv;
                        tgt[2 * p + 1] = rch[2 * cp + 1] * inv;
                    }
                    aif25_v3_encode_p64(ws, tgt, st);
                    aif25_v3_pack_row_states_10w(st, cur_w10[ch]);

                    for (int p = 0; p < 64; ++p) {
                        const int cp = ggml_aif25_v3_pair_to_colpair(p);
                        qspan[ch * 128 + 2 * cp + 0] = (float) ws->idx0[st[p]] - AIF25_V3_IH3_BIAS;
                        qspan[ch * 128 + 2 * cp + 1] = (float) ws->idx1[st[p]] - AIF25_V3_IH3_BIAS;
                    }
                }

                double xw = 0.0;
                double ww = 0.0;
                for (int c = 0; c < span; ++c) {
                    xw += (double) rot_span[c] * (double) qspan[c];
                    ww += (double) qspan[c] * (double) qspan[c];
                }
                float d_f = (ww > 1e-18) ? (float) (xw / ww) : 0.0f;
                if (!isfinite(d_f)) {
                    d_f = 0.0f;
                }
                uint16_t d_h = aif25_v3_f32_to_f16(d_f);
                if ((d_h & 0x7FFFu) >= 0x7C00u) {
                    d_h = (uint16_t) ((d_h & 0x8000u) | 0x7BFFu);
                }
                const float d_q = aif25_v3_f16_to_f32(d_h);
                double mse = 0.0;
                for (int c = 0; c < span; ++c) {
                    const double diff = (double) rot_span[c] - (double) d_q * (double) qspan[c];
                    mse += diff * diff;
                }
                if (isfinite(mse) && (!have_best || mse < best_mse)) {
                    best_mse  = mse;
                    best_dh   = d_h;
                    have_best = true;
                    for (int ch = 0; ch < sc_n; ++ch) {
                        memcpy(best_w10[ch], cur_w10[ch], sizeof(cur_w10[ch]));
                    }
                }
            }
            if (!have_best) {
                return false;
            }

            memcpy(blk + (size_t) r * 2u, &best_dh, sizeof(best_dh));
            for (int ch = 0; ch < sc_n; ++ch) {
                memcpy(blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES,
                       best_w10[ch], sizeof(best_w10[ch]));
            }
        }
    }
    return true;
}

bool ggml_aif25_v3_quantize_slab(enum ggml_type type, const float * x, int64_t K, void * dst_slab, size_t nbytes) {
    aif25_v3_enc_ws * ws = aif25_v3_enc_ws_create();
    if (!ws) {
        return false;
    }
    const bool ok = aif25_v3_quantize_slab_with_ws(ws, type, x, K, dst_slab, nbytes);
    free(ws);
    return ok;
}

static size_t quantize_aif25_v3_impl(enum ggml_type type, const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const size_t slab_b = ggml_aif25_v3_slab_nbytes(type, n_per_row);
    if (slab_b == 0 || nrows <= 0 || (nrows % AIF25_V3_SLAB_ROWS) != 0 || !src || !dst) {
        return 0;
    }
    aif25_v3_enc_ws * ws = aif25_v3_enc_ws_create();
    if (!ws) {
        return 0;
    }
    const int64_t n_slabs = nrows / AIF25_V3_SLAB_ROWS;
    uint8_t * dst_u8 = (uint8_t *) dst;
    for (int64_t g = 0; g < n_slabs; ++g) {
        const float * x_slab = src + (size_t) g * (size_t) AIF25_V3_SLAB_ROWS * (size_t) n_per_row;
        if (!aif25_v3_quantize_slab_with_ws(ws, type, x_slab, n_per_row, dst_u8 + (size_t) g * slab_b, slab_b)) {
            free(ws);
            return 0;
        }
    }
    free(ws);
    return (size_t) n_slabs * slab_b;
}

size_t quantize_aif25_v3(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    (void) imatrix;
    return quantize_aif25_v3_impl(GGML_TYPE_AIF25_V3, src, dst, nrows, n_per_row);
}

size_t quantize_aif25_v3_128(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    (void) imatrix;
    return quantize_aif25_v3_impl(GGML_TYPE_AIF25_V3_128, src, dst, nrows, n_per_row);
}

bool ggml_aif25_v3_dequantize_slab_rotated(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y_rot) {
    const int span      = ggml_aif25_v3_span(type);
    const size_t slab_b = ggml_aif25_v3_slab_nbytes(type, K);
    if (span == 0 || slab_b == 0 || !data || !y_rot || g < 0) {
        return false;
    }
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const uint8_t * slab = (const uint8_t *) data + (size_t) g * slab_b;

    for (int64_t sp = 0; sp < n_span; ++sp) {
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            uint16_t hf;
            memcpy(&hf, blk + (size_t) r * 2u, sizeof(hf));
            const float d = aif25_v3_f16_to_f32(hf);
            float * out_r = y_rot + (size_t) r * (size_t) K + (size_t) sp * (size_t) span;
            if (d == 0.0f) {
                memset(out_r, 0, (size_t) span * sizeof(float));
                continue;
            }
            for (int ch = 0; ch < sc_n; ++ch) {
                uint32_t rp[10];
                memcpy(rp,
                       blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES,
                       sizeof(rp));
                float * out_ch = out_r + (size_t) ch * 128u;
                for (int t = 0; t < 4; ++t) {
                    uint32_t f[4];
                    aif25_v3_extract_t_windows(t, rp, f);
                    for (int kg = 0; kg < 4; ++kg) {
                        const uint32_t fw = f[kg];
                        for (int j = 0; j < 4; ++j) {
                            uint8_t u0, u1;
                            ggml_aif25_v3_decode_state_u8((fw >> (5 * j)) & 0xFFFFu, &u0, &u1);
                            const int h  = j >> 1;
                            const int q  = j & 1;
                            const int c0 = kg * 32 + h * 16 + t * 4 + q * 2;
                            out_ch[c0 + 0] = d * ((float) u0 - AIF25_V3_IH3_BIAS);
                            out_ch[c0 + 1] = d * ((float) u1 - AIF25_V3_IH3_BIAS);
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool ggml_aif25_v3_dequantize_slab(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y) {
    if (!ggml_aif25_v3_dequantize_slab_rotated(type, data, K, g, y)) {
        return false;
    }
    const int span       = ggml_aif25_v3_span(type);
    const int64_t n_span = K / span;
    for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
        float * row_p = y + (size_t) r * (size_t) K;
        for (int64_t sp = 0; sp < n_span; ++sp) {
            aif25_v3_unrotate_block_inplace(row_p + (size_t) sp * (size_t) span, span);
        }
    }
    return true;
}

bool ggml_aif25_v3_rotate_pack_x_f32(enum ggml_type type, const float * x, int64_t K, float * x_rot_packed) {
    const int span = ggml_aif25_v3_span(type);
    if (span == 0 || K <= 0 || (K % span) != 0 || !x || !x_rot_packed) {
        return false;
    }
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const int64_t n_span = K / span;
    float rot_buf[256];

    for (int64_t sp = 0; sp < n_span; ++sp) {
        aif25_v3_rotate_block(x + (size_t) sp * (size_t) span, rot_buf, span);
        for (int ch = 0; ch < sc_n; ++ch) {
            const float * rch = rot_buf + (size_t) ch * 128u;
            float * dst_ch    = x_rot_packed + (size_t) (sp * sc_n + ch) * 128u;
            for (int t = 0; t < 4; ++t) {
                for (int sl = 0; sl < 4; ++sl) {
                    const int kg = kg_ord[sl];
                    for (int j = 0; j < 4; ++j) {
                        const int h  = j >> 1;
                        const int q  = j & 1;
                        const int c0 = kg * 32 + h * 16 + t * 4 + q * 2;
                        const int o0 = t * 32 + sl * 8 + j * 2;
                        dst_ch[o0 + 0] = rch[c0 + 0];
                        dst_ch[o0 + 1] = rch[c0 + 1];
                    }
                }
            }
        }
    }
    return true;
}

bool ggml_aif25_v3_rotate_pack_x_q8_1(
        enum ggml_type type, const float * x, int64_t K,
        int8_t * x_q8_packed, float * x_d, float * x_s) {
    const int span = ggml_aif25_v3_span(type);
    if (span == 0 || K <= 0 || (K % span) != 0 || !x || !x_q8_packed || !x_d || !x_s) {
        return false;
    }
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const int64_t n_span = K / span;
    float rot_buf[256];
    int8_t q_lin[128];

    for (int64_t sp = 0; sp < n_span; ++sp) {
        aif25_v3_rotate_block(x + (size_t) sp * (size_t) span, rot_buf, span);
        for (int ch = 0; ch < sc_n; ++ch) {
            const float * rch = rot_buf + (size_t) ch * 128u;
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) {
                const float a = fabsf(rch[i]);
                if (a > amax) {
                    amax = a;
                }
            }
            const float dx = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t sum_q = 0;
            for (int i = 0; i < 128; ++i) {
                long q = lrintf(rch[i] * id);
                if (q >  127L) q =  127L;
                if (q < -127L) q = -127L;
                q_lin[i] = (int8_t) q;
                sum_q += (int32_t) q;
            }
            const int64_t ch_idx = sp * sc_n + ch;
            x_d[ch_idx] = dx;
            x_s[ch_idx] = (float) sum_q * dx;

            int8_t * dst_ch = x_q8_packed + (size_t) ch_idx * 128u;
            for (int t = 0; t < 4; ++t) {
                for (int sl = 0; sl < 4; ++sl) {
                    const int kg = kg_ord[sl];
                    for (int j = 0; j < 4; ++j) {
                        const int h  = j >> 1;
                        const int q  = j & 1;
                        const int c0 = kg * 32 + h * 16 + t * 4 + q * 2;
                        const int o0 = t * 32 + sl * 8 + j * 2;
                        dst_ch[o0 + 0] = q_lin[c0 + 0];
                        dst_ch[o0 + 1] = q_lin[c0 + 1];
                    }
                }
            }
        }
    }
    return true;
}
