#include "ggml-ait5v.h"
#include "ggml-ai4.h"
#include "ggml-impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t ait5v_f32_to_f16(float f) {
    return GGML_FP32_TO_FP16(f);
}

static inline float ait5v_f16_to_f32(uint16_t h) {
    return GGML_FP16_TO_FP32(h);
}

static inline void ait5v_rotate256(const float * src, float * dst) {
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) {
        dst[i] = src[i] * (ai4_sign_neg(i) ? -nrm : nrm);
    }
    ai4_fwht256(dst);
}

// Shared coarse ring, header and search for both vernier formats; only the fine field differs.
typedef struct {
    int   f_bits;         // 3 = AIT5V_U2_512, 2 = AIT4V_U2_512
    int   n_fine;         // 1 << f_bits
    int   delta;          // fine step in q units (8 or 16)
    int   fine_grp_words; // planar u32 words per 8-step group (3 or 2)
    int   fine_row_words; // 16 * fine_grp_words
    int   block_bytes;    // 5152 or 4128
    float centre;
    float default_unit;
} aitv_fmt_t;

static const aitv_fmt_t aitv_fmt_5v = {
    3, 8, AIT5V_DELTA, 3, AIT5V_FINE_ROW_WORDS, AIT5V_BLOCK_BYTES, AIT5V_CENTRE, AIT5V_DEFAULT_UNIT,
};

static const aitv_fmt_t aitv_fmt_4v = {
    2, 4, AIT4V_DELTA, 2, AIT4V_FINE_ROW_WORDS, AIT4V_BLOCK_BYTES, AIT4V_CENTRE, AIT4V_DEFAULT_UNIT,
};

// Returns delta * f for the 4 byte lanes of step m in [0..7] of one 8-step group.
static inline uint32_t aitv_unpack_fine(const aitv_fmt_t * fmt, const uint32_t * grp_w, int m) {
    return fmt->f_bits == 3 ? ait5v_unpack_fine_sh3(grp_w, m) : ait4v_unpack_fine_sh4(grp_w, m);
}

static inline void aitv_pack_fine8(const aitv_fmt_t * fmt, const uint32_t f_steps[8], uint32_t * grp_w) {
    if (fmt->f_bits == 3) {
        ait5v_pack_fine8(f_steps, grp_w);
    } else {
        ait4v_pack_fine8(f_steps, grp_w);
    }
}

static size_t aitv_slab_nbytes(const aitv_fmt_t * fmt, int64_t K) {
    if (K <= 0 || (K % AIT5V_BLOCK_K) != 0) {
        return 0;
    }
    return (size_t) (K / AIT5V_BLOCK_K) * (size_t) fmt->block_bytes;
}

static bool aitv_validate_data(const aitv_fmt_t * fmt, const void * data, size_t nbytes) {
    const size_t blk_b = (size_t) fmt->block_bytes;
    if (!data || nbytes == 0 || (nbytes % blk_b) != 0) {
        return false;
    }
    const size_t n_blk = nbytes / blk_b;
    const uint8_t * p  = (const uint8_t *) data;
    for (size_t b = 0; b < n_blk; ++b) {
        const uint16_t * dh = (const uint16_t *) (p + b * blk_b);
        for (int r = 0; r < AIT5V_SLAB_ROWS; ++r) {
            if ((dh[r] & 0x7C00u) == 0x7C00u) {
                return false; // NaN or Inf scale
            }
        }
    }
    return true;
}

static bool aitv_dequantize_slab_rotated(const aitv_fmt_t * fmt, const void * data, int64_t K, int64_t g, float * y_rot) {
    if (!data || !y_rot || g < 0 || K <= 0 || (K % AIT5V_BLOCK_K) != 0) {
        return false;
    }
    const size_t slab_b  = aitv_slab_nbytes(fmt, K);
    const uint8_t * base = (const uint8_t *) data + (size_t) g * slab_b;
    const int64_t n_blk  = K / AIT5V_BLOCK_K;
    const float centre   = fmt->centre;

    for (int64_t bi = 0; bi < n_blk; ++bi) {
        const uint8_t * blk = base + (size_t) bi * (size_t) fmt->block_bytes;
        const uint16_t * dh = (const uint16_t *) blk;
        const uint32_t * coarse_base = (const uint32_t *) (blk + AIT5V_SCALE_BYTES);
        const uint32_t * fine_base   = (const uint32_t *) (blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES);
        for (int r = 0; r < AIT5V_SLAB_ROWS; ++r) {
            const float d = ait5v_f16_to_f32(dh[r]);
            const uint32_t * cw_row = coarse_base + (size_t) r * AIT5V_COARSE_ROW_WORDS;
            const uint32_t * fw_row = fine_base   + (size_t) r * (size_t) fmt->fine_row_words;
            float * out = y_rot + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
            for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
                const uint32_t st    = ait5v_get_state(cw_row, s);
                const uint32_t c_u32 = ait5v_coarse_u32(st, s & 3);
                const uint32_t f_sh  = aitv_unpack_fine(fmt, fw_row + (size_t) (s >> 3) * (size_t) fmt->fine_grp_words, s & 7);
                const uint32_t q_u32 = c_u32 * 3u + f_sh;
                out[4 * s + 0] = d * ((float) ( q_u32        & 0xFFu) - centre);
                out[4 * s + 1] = d * ((float) ((q_u32 >>  8) & 0xFFu) - centre);
                out[4 * s + 2] = d * ((float) ((q_u32 >> 16) & 0xFFu) - centre);
                out[4 * s + 3] = d * ((float) ((q_u32 >> 24) & 0xFFu) - centre);
            }
        }
    }
    return true;
}

static bool aitv_dequantize_slab(const aitv_fmt_t * fmt, const void * data, int64_t K, int64_t g, float * y) {
    if (!aitv_dequantize_slab_rotated(fmt, data, K, g, y)) {
        return false;
    }
    for (int r = 0; r < AIT5V_SLAB_ROWS; ++r) {
        for (int64_t b = 0; b < K / 256; ++b) {
            ai4_unrotate256(y + (size_t) r * (size_t) K + (size_t) b * 256u);
        }
    }
    return true;
}

size_t ggml_ait5v_slab_nbytes(int64_t K) {
    return aitv_slab_nbytes(&aitv_fmt_5v, K);
}

size_t ggml_ait4v_slab_nbytes(int64_t K) {
    return aitv_slab_nbytes(&aitv_fmt_4v, K);
}

bool ggml_ait5v_validate_data(const void * data, size_t nbytes) {
    return aitv_validate_data(&aitv_fmt_5v, data, nbytes);
}

bool ggml_ait4v_validate_data(const void * data, size_t nbytes) {
    return aitv_validate_data(&aitv_fmt_4v, data, nbytes);
}

bool ggml_ait5v_dequantize_slab_rotated(const void * data, int64_t K, int64_t g, float * y_rot) {
    return aitv_dequantize_slab_rotated(&aitv_fmt_5v, data, K, g, y_rot);
}

bool ggml_ait4v_dequantize_slab_rotated(const void * data, int64_t K, int64_t g, float * y_rot) {
    return aitv_dequantize_slab_rotated(&aitv_fmt_4v, data, K, g, y_rot);
}

bool ggml_ait5v_dequantize_slab(const void * data, int64_t K, int64_t g, float * y) {
    return aitv_dequantize_slab(&aitv_fmt_5v, data, K, g, y);
}

bool ggml_ait4v_dequantize_slab(const void * data, int64_t K, int64_t g, float * y) {
    return aitv_dequantize_slab(&aitv_fmt_4v, data, K, g, y);
}

bool ggml_ait5v_rotate_quantize_x_q8(
        const float * x, int64_t K, int8_t * x_q8, float * x_d, float * x_s) {
    if (!x || !x_q8 || !x_d || !x_s || K <= 0 || (K % 256) != 0) {
        return false;
    }
    float rot[256];
    const int64_t n_b = K / 256;
    for (int64_t b = 0; b < n_b; ++b) {
        ait5v_rotate256(x + b * 256, rot);
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = fabsf(rot[i]);
            if (a > amax) amax = a;
        }
        const float d     = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t sum_q = 0;
        int8_t * dst = x_q8 + b * 256;
        for (int i = 0; i < 256; ++i) {
            int q = (int) lrintf(rot[i] * inv_d);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            dst[i] = (int8_t) q;
            sum_q += q;
        }
        x_d[b] = d;
        x_s[b] = (float) sum_q * d; // exact FP32 product using the exact same FP32 scale d
    }
    return true;
}

// =================================================================================================
// Pure-C Reference Midpoint-Rolled 2-Pass Tail-Biting Beam Viterbi Encoder (r512, L=32, V=4, f in {2,3})
// =================================================================================================

typedef struct {
    float    cost;
    uint32_t s;
    uint32_t g;
    int32_t  prev;
} ait5v_cand_t;

typedef struct {
    float    cost;
    uint32_t g;
} ait5v_slot_t;

static int ait5v_cmp_cost(const void * pa, const void * pb) {
    const ait5v_cand_t * a = (const ait5v_cand_t *) pa;
    const ait5v_cand_t * b = (const ait5v_cand_t *) pb;
    if (a->cost < b->cost) return -1;
    if (a->cost > b->cost) return  1;
    return (a->s < b->s) ? -1 : (a->s > b->s ? 1 : 0);
}

static int ait5v_cmp_g_cost(const void * pa, const void * pb) {
    const ait5v_cand_t * a = (const ait5v_cand_t *) pa;
    const ait5v_cand_t * b = (const ait5v_cand_t *) pb;
    if (a->g < b->g) return -1;
    if (a->g > b->g) return  1;
    if (a->cost < b->cost) return -1;
    if (a->cost > b->cost) return  1;
    return (a->s < b->s) ? -1 : (a->s > b->s ? 1 : 0);
}

static float aitv_run_beam_pass512(
        const aitv_fmt_t * fmt,
        const float * x_rot512, const float * col_w512, float d_f32, int roll_steps,
        uint32_t start_g, bool has_end, uint32_t end_g, int keep,
        uint32_t * out_mid_g, uint8_t out_syms[AIT5V_STEPS_PER_BLOCK]) {
    const int n_steps = AIT5V_STEPS_PER_BLOCK;
    const uint32_t mask_g = 0x00FFFFFFu;

    ait5v_slot_t * beam  = (ait5v_slot_t *) malloc((size_t) keep * sizeof(ait5v_slot_t));
    ait5v_cand_t * cands = (ait5v_cand_t *) malloc((size_t) keep * 256u * sizeof(ait5v_cand_t));
    uint32_t * hist_s    = (uint32_t *) malloc((size_t) n_steps * (size_t) keep * sizeof(uint32_t));
    int32_t  * hist_p    = (int32_t  *) malloc((size_t) n_steps * (size_t) keep * sizeof(int32_t));
    if (!beam || !cands || !hist_s || !hist_p) {
        free(beam); free(cands); free(hist_s); free(hist_p);
        return INFINITY;
    }

    int n_beam = 1;
    beam[0].cost = 0.0f;
    beam[0].g    = start_g & mask_g;

    float tab_err[4][AIT5V_MAX_C + 1];

    for (int t = 0; t < n_steps; ++t) {
        const int tx = (t + roll_steps) & 127;
        const int ph = tx & 3;
        for (int v = 0; v < 4; ++v) {
            const float xv = x_rot512[4 * tx + v];
            const float wv = col_w512 ? col_w512[4 * tx + v] : 1.0f;
            for (int c = 0; c <= AIT5V_MAX_C; ++c) {
                float best = 1e30f;
                const int bq = AIT5V_SC * c;
                for (int f = 0; f < fmt->n_fine; ++f) {
                    const float qv = ((float) (bq + fmt->delta * f) - fmt->centre) * d_f32;
                    const float df = xv - qv;
                    const float e  = wv * df * df;
                    if (e < best) best = e;
                }
                tab_err[v][c] = best;
            }
        }

        int c_bits = 0;
        uint32_t forced_low = 0u;
        if (has_end) {
            const int rem_bits = ((n_steps - 1) - t) * 8;
            if (rem_bits < 24) {
                c_bits = 24 - rem_bits;
                if (c_bits > 8) c_bits = 8;
                forced_low = (end_g >> rem_bits) & ((1u << c_bits) - 1u);
            }
        }
        const int ns_bits = 8 - c_bits;
        const int ns      = 1 << ns_bits;

        int n_cand = 0;
        for (int bi = 0; bi < n_beam; ++bi) {
            const float base     = beam[bi].cost;
            const uint32_t st_sh = beam[bi].g << 8;
            for (int si = 0; si < ns; ++si) {
                const uint32_t sym = ((uint32_t) si << c_bits) | forced_low;
                const uint32_t s   = st_sh | sym;
                const uint32_t cw  = ait5v_coarse_u32(s, ph);
                const float e = tab_err[0][ cw        & 0xFFu]
                              + tab_err[1][(cw >>  8) & 0xFFu]
                              + tab_err[2][(cw >> 16) & 0xFFu]
                              + tab_err[3][(cw >> 24) & 0xFFu];
                cands[n_cand].cost = base + e;
                cands[n_cand].s    = s;
                cands[n_cand].g    = s & mask_g;
                cands[n_cand].prev = bi;
                ++n_cand;
            }
        }

        const int over = (keep * 4 > 4096) ? (keep * 4) : 4096;
        if (n_cand > over) {
            qsort(cands, (size_t) n_cand, sizeof(ait5v_cand_t), ait5v_cmp_cost);
            n_cand = over;
        }
        qsort(cands, (size_t) n_cand, sizeof(ait5v_cand_t), ait5v_cmp_g_cost);
        int w = 0;
        for (int i = 0; i < n_cand; ++i) {
            if (w == 0 || cands[i].g != cands[w - 1].g) {
                cands[w++] = cands[i];
            }
        }
        qsort(cands, (size_t) w, sizeof(ait5v_cand_t), ait5v_cmp_cost);
        const int take = (w < keep) ? w : keep;

        n_beam = take;
        for (int i = 0; i < take; ++i) {
            beam[i].cost = cands[i].cost;
            beam[i].g    = cands[i].g;
            hist_s[(size_t) t * (size_t) keep + (size_t) i] = cands[i].s;
            hist_p[(size_t) t * (size_t) keep + (size_t) i] = cands[i].prev;
        }
    }

    const float final_cost = (n_beam > 0) ? beam[0].cost : INFINITY;
    int cur = 0;
    const int mid_step = (n_steps / 2) - 1;
    uint32_t st_rev[AIT5V_STEPS_PER_BLOCK];
    for (int t = n_steps - 1; t >= 0; --t) {
        const uint32_t s = hist_s[(size_t) t * (size_t) keep + (size_t) cur];
        st_rev[t] = s;
        if (t == mid_step && out_mid_g) {
            *out_mid_g = s & mask_g;
        }
        cur = hist_p[(size_t) t * (size_t) keep + (size_t) cur];
    }
    if (out_syms) {
        for (int t = 0; t < n_steps; ++t) {
            const int tx = (t + roll_steps) & 127;
            out_syms[tx] = (uint8_t) (st_rev[t] & 0xFFu);
        }
    }

    free(beam); free(cands); free(hist_s); free(hist_p);
    return final_cost;
}

static float aitv_encode_ring512_rotated_w(
        const aitv_fmt_t * fmt,
        const float * x_rot512, const float * col_w512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine, float * out_q512) {
    if (keep <= 0) keep = 1024;
    if (starts <= 0) starts = 1;
    if (starts > 4) starts = 4;

    float best_cost = INFINITY;
    uint8_t best_syms[AIT5V_STEPS_PER_BLOCK];
    memset(best_syms, 0, sizeof(best_syms));

    for (int st = 0; st < starts; ++st) {
        const int roll0 = ((st * AIT5V_STEPS_PER_BLOCK) / starts) & ~3;
        const int roll1 = (roll0 + AIT5V_STEPS_PER_BLOCK / 2) & 127;
        uint32_t mid_g = 0u;
        uint8_t cand_syms[AIT5V_STEPS_PER_BLOCK];
        (void) aitv_run_beam_pass512(fmt, x_rot512, col_w512, d_f32, roll1, 0u, false, 0u, keep, &mid_g, NULL);
        const float c = aitv_run_beam_pass512(fmt, x_rot512, col_w512, d_f32, roll0, mid_g, true, mid_g, keep, NULL, cand_syms);
        if (c < best_cost) {
            best_cost = c;
            memcpy(best_syms, cand_syms, sizeof(best_syms));
        }
    }

    memcpy(out_coarse32, best_syms, AIT5V_STEPS_PER_BLOCK);

    float exact_err = 0.0f;
    for (int grp = 0; grp < AIT5V_GROUPS_PER_BLOCK; ++grp) {
        uint32_t f_steps[8];
        for (int m = 0; m < 8; ++m) {
            const int s = grp * 8 + m;
            const uint32_t st = ait5v_get_state(out_coarse32, s);
            const uint32_t cw = ait5v_coarse_u32(st, s & 3);
            uint32_t f_pack = 0u;
            for (int e = 0; e < 4; ++e) {
                const int c = (int) ((cw >> (8 * e)) & 0xFFu);
                const float xv = x_rot512[4 * s + e];
                const float wv = col_w512 ? col_w512[4 * s + e] : 1.0f;
                int best_f = 0;
                float best_e = 1e30f;
                float best_q = 0.0f;
                for (int f = 0; f < fmt->n_fine; ++f) {
                    const float qf = (float) (AIT5V_SC * c + fmt->delta * f) - fmt->centre;
                    const float df = xv - qf * d_f32;
                    const float er = df * df;
                    if (er < best_e) {
                        best_e = er;
                        best_f = f;
                        best_q = qf;
                    }
                }
                f_pack |= ((uint32_t) best_f << (8 * e));
                exact_err += wv * best_e;
                if (out_q512) {
                    out_q512[4 * s + e] = best_q;
                }
            }
            f_steps[m] = f_pack;
        }
        aitv_pack_fine8(fmt, f_steps, out_fine + grp * fmt->fine_grp_words);
    }
    return exact_err;
}

float ggml_ait5v_encode_ring512_rotated_w(
        const float * x_rot512, const float * col_w512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine48, float * out_q512) {
    return aitv_encode_ring512_rotated_w(&aitv_fmt_5v, x_rot512, col_w512, d_f32, keep, starts, out_coarse32, out_fine48, out_q512);
}

float ggml_ait4v_encode_ring512_rotated_w(
        const float * x_rot512, const float * col_w512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine32, float * out_q512) {
    return aitv_encode_ring512_rotated_w(&aitv_fmt_4v, x_rot512, col_w512, d_f32, keep, starts, out_coarse32, out_fine32, out_q512);
}

float ggml_ait5v_encode_ring512_rotated(
        const float * x_rot512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine48, float * out_q512) {
    return ggml_ait5v_encode_ring512_rotated_w(x_rot512, NULL, d_f32, keep, starts, out_coarse32, out_fine48, out_q512);
}

float ggml_ait4v_encode_ring512_rotated(
        const float * x_rot512, float d_f32, int keep, int starts,
        uint32_t * out_coarse32, uint32_t * out_fine32, float * out_q512) {
    return ggml_ait4v_encode_ring512_rotated_w(x_rot512, NULL, d_f32, keep, starts, out_coarse32, out_fine32, out_q512);
}

static bool aitv_quantize_slab_ex(
        const aitv_fmt_t * fmt,
        const float * x, int64_t K, void * dst_slab, size_t nbytes, int keep, int starts) {
    const size_t want = aitv_slab_nbytes(fmt, K);
    if (!x || !dst_slab || want == 0 || nbytes < want) {
        return false;
    }
    if (keep <= 0) keep = 1024;
    if (starts <= 0) starts = 1;

    uint8_t * out = (uint8_t *) dst_slab;
    memset(out, 0, want);

    const int64_t n_blk = K / AIT5V_BLOCK_K;
    float rot512[AIT5V_BLOCK_K];
    float q512[AIT5V_BLOCK_K];

    for (int64_t bi = 0; bi < n_blk; ++bi) {
        uint8_t * blk = out + (size_t) bi * (size_t) fmt->block_bytes;
        uint16_t * dh = (uint16_t *) blk;
        uint32_t * coarse_base = (uint32_t *) (blk + AIT5V_SCALE_BYTES);
        uint32_t * fine_base   = (uint32_t *) (blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES);

        for (int r = 0; r < AIT5V_SLAB_ROWS; ++r) {
            const float * src_row = x + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K;
            ait5v_rotate256(src_row +   0, rot512 +   0);
            ait5v_rotate256(src_row + 256, rot512 + 256);

            double sum_sq = 0.0;
            for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
                sum_sq += (double) rot512[i] * (double) rot512[i];
            }
            const double rms = sqrt(sum_sq / (double) AIT5V_BLOCK_K);
            if (rms <= 1e-12) {
                dh[r] = ait5v_f32_to_f16(0.0f);
                continue;
            }
            uint16_t d_u16 = ait5v_f32_to_f16((float) (rms * (double) fmt->default_unit));
            float d_cur    = ait5v_f16_to_f32(d_u16);
            if (d_cur <= 0.0f) {
                d_u16 = 0x0001u;
                d_cur = ait5v_f16_to_f32(d_u16);
            }

            uint32_t * cw = coarse_base + (size_t) r * AIT5V_COARSE_ROW_WORDS;
            uint32_t * fw = fine_base   + (size_t) r * (size_t) fmt->fine_row_words;
            (void) aitv_encode_ring512_rotated_w(fmt, rot512, NULL, d_cur, keep, starts, cw, fw, q512);

            // Exact optimal FP16 row-scale refit minimizing ||rot512 - d*q512||_2^2
            double num = 0.0, den = 0.0;
            for (int i = 0; i < AIT5V_BLOCK_K; ++i) {
                num += (double) q512[i] * (double) rot512[i];
                den += (double) q512[i] * (double) q512[i];
            }
            if (den > 1e-18 && num > 0.0) {
                const uint16_t d_refit = ait5v_f32_to_f16((float) (num / den));
                if ((d_refit & 0x7C00u) != 0x7C00u && ait5v_f16_to_f32(d_refit) > 0.0f) {
                    d_u16 = d_refit;
                }
            }
            dh[r] = d_u16;
        }
    }
    return true;
}

bool ggml_ait5v_quantize_slab_ex(
        const float * x, int64_t K, void * dst_slab, size_t nbytes, int keep, int starts) {
    return aitv_quantize_slab_ex(&aitv_fmt_5v, x, K, dst_slab, nbytes, keep, starts);
}

bool ggml_ait4v_quantize_slab_ex(
        const float * x, int64_t K, void * dst_slab, size_t nbytes, int keep, int starts) {
    return aitv_quantize_slab_ex(&aitv_fmt_4v, x, K, dst_slab, nbytes, keep, starts);
}

bool ggml_ait5v_quantize_slab(const float * x, int64_t K, void * dst_slab, size_t nbytes) {
    return ggml_ait5v_quantize_slab_ex(x, K, dst_slab, nbytes, 1024, 1);
}

bool ggml_ait4v_quantize_slab(const float * x, int64_t K, void * dst_slab, size_t nbytes) {
    return ggml_ait4v_quantize_slab_ex(x, K, dst_slab, nbytes, 1024, 1);
}

static size_t aitv_quantize_chunk(
        const aitv_fmt_t * fmt, const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const size_t slab_b = aitv_slab_nbytes(fmt, n_per_row);
    if (slab_b == 0 || nrows <= 0 || (nrows % AIT5V_SLAB_ROWS) != 0 || !src || !dst) {
        return 0;
    }
    const int64_t n_slabs = nrows / AIT5V_SLAB_ROWS;
    for (int64_t g = 0; g < n_slabs; ++g) {
        if (!aitv_quantize_slab_ex(
                fmt,
                src + (size_t) g * AIT5V_SLAB_ROWS * (size_t) n_per_row,
                n_per_row,
                (uint8_t *) dst + (size_t) g * slab_b,
                slab_b, 1024, 1)) {
            return 0;
        }
    }
    return (size_t) n_slabs * slab_b;
}

size_t quantize_ait5v_u2_512(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    (void) imatrix;
    return aitv_quantize_chunk(&aitv_fmt_5v, src, dst, nrows, n_per_row);
}

size_t quantize_ait4v_u2_512(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    (void) imatrix;
    return aitv_quantize_chunk(&aitv_fmt_4v, src, dst, nrows, n_per_row);
}
