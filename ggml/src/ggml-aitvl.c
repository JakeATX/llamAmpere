#include "ggml-aitvl.h"
#include "ggml-ai4.h"
#include "ggml-impl.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t aitvl_f32_to_f16(float f) { return GGML_FP32_TO_FP16(f); }
static inline float    aitvl_f16_to_f32(uint16_t h) { return GGML_FP16_TO_FP32(h); }

static inline void aitvl_rotate256(const float * src, float * dst) {
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) {
        dst[i] = src[i] * (ai4_sign_neg(i) ? -nrm : nrm);
    }
    ai4_fwht256(dst);
}

static inline void aitvl_unrotate_row(float * y, int64_t K) {
    for (int64_t b = 0; b < K / 256; ++b) {
        ai4_unrotate256(y + b * 256);
    }
}

static inline bool aitvl_f16_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

// =================================================================================================
// Validation
// =================================================================================================

bool ggml_aitvl_validate_data(enum ggml_type type, const void * data, size_t nbytes, int64_t K) {
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!data || sb == 0 || nbytes == 0 || (nbytes % sb) != 0) {
        return false;
    }
    const size_t n_slabs = nbytes / sb;
    const uint8_t * p = (const uint8_t *) data;
    for (size_t g = 0; g < n_slabs; ++g) {
        const uint8_t * slab = p + g * sb;
        if (type == GGML_TYPE_AIT2V) {
            const size_t pay_b = (size_t) AITVL_SLAB_ROWS * (size_t) (K / 4);
            const uint16_t * dh = (const uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
            for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                if (!aitvl_f16_finite(dh[r])) return false;
            }
        } else if (type == GGML_TYPE_AIT25V) {
            const int n_seg = ggml_ait25v_n_seg(K);
            const int R     = ggml_aitvl_ring_k(K);
            const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            const uint16_t * dh = (const uint16_t *) (slab + pay_b);
            for (int i = 0; i < AITVL_SLAB_ROWS * n_seg; ++i) {
                if (!aitvl_f16_finite(dh[i])) return false;
            }
        } else if (type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT3V2) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1536);
            const uint16_t * dh = (const uint16_t *) (slab + pay_b);
            for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                if (!aitvl_f16_finite(dh[r])) return false;
            }
        } else if (type == GGML_TYPE_AIT35V || type == GGML_TYPE_AIT35V2) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1792);
            const float * df = (const float *) (slab + pay_b);
            for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                if (!isfinite(df[r])) return false;
            }
        } else if (type == GGML_TYPE_AIT25V2) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            const float * df = (const float *) (slab + pay_b);
            for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                if (!isfinite(df[r])) return false;
            }
        } else if (type == GGML_TYPE_AIT175V) {
            const size_t pay_b = (size_t) (K / 256) * AIT175V_BLOCK_BYTES;
            const uint16_t * dh = (const uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
            for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                if (!aitvl_f16_finite(dh[r])) return false;
            }
        } else if (type == GGML_TYPE_AIT1V_T2B) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 512);
            const uint16_t * dh = (const uint16_t *) (slab + pay_b);
            for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                if (!aitvl_f16_finite(dh[r])) return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

// =================================================================================================
// Dequantization (Rotated & Original Basis)
// =================================================================================================

bool ggml_aitvl_dequantize_slab_rotated(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y_rot) {
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!data || !y_rot || g < 0 || sb == 0) {
        return false;
    }
    const uint8_t * slab = (const uint8_t *) data + (size_t) g * sb;

    if (type == GGML_TYPE_AIT2V) {
        const int64_t n_steps = K / 4;
        const size_t pay_b    = (size_t) AITVL_SLAB_ROWS * (size_t) n_steps;
        const uint32_t * tails = (const uint32_t *) (slab + pay_b);
        const uint16_t * d_row = (const uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const uint8_t * wr = slab + (size_t) r * (size_t) n_steps;
            const uint32_t tl  = tails[r];
            const uint8_t tb[3] = {
                (uint8_t) (tl & 0xFFu),
                (uint8_t) ((tl >> 8) & 0xFFu),
                (uint8_t) ((tl >> 16) & 0xFFu)
            };
            const float d = aitvl_f16_to_f32(d_row[r]);
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int64_t s = 0; s < n_steps; ++s) {
                const uint32_t b0 = wr[s];
                const uint32_t b1 = (s + 1 < n_steps) ? wr[s + 1] : tb[s + 1 - n_steps];
                const uint32_t b2 = (s + 2 < n_steps) ? wr[s + 2] : tb[s + 2 - n_steps];
                const uint32_t b3 = (s + 3 < n_steps) ? wr[s + 3] : tb[s + 3 - n_steps];
                const uint32_t q  = ait2v_decode_q4_c(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                out[4 * s + 0] = d * ((float) ( q        & 0xFFu) - AIT2V_CENTRE);
                out[4 * s + 1] = d * ((float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE);
                out[4 * s + 2] = d * ((float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE);
                out[4 * s + 3] = d * ((float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE);
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT25V) {
        const int R       = ggml_aitvl_ring_k(K);
        const int n_blk   = (int) (K / R);
        const int n_steps = R / 2;
        const int n_words = (R == 512) ? 40 : 20;
        const int blk_w   = n_words * AITVL_SLAB_ROWS;
        const int n_seg   = ggml_ait25v_n_seg(K);
        const uint32_t * W = (const uint32_t *) slab;
        const uint16_t * scales = (const uint16_t *) (slab + (size_t) n_blk * (size_t) blk_w * 4u);
        uint32_t w_row[40];
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint32_t * base = W + (size_t) blk * (size_t) blk_w;
                for (int w = 0; w < n_words; ++w) {
                    w_row[w] = base[w * AITVL_SLAB_ROWS + r];
                }
                const int seg = (blk * R) / AIT25V_K_SEG;
                const float rs = aitvl_f16_to_f32(scales[(size_t) r * (size_t) n_seg + (size_t) seg]);
                for (int st = 0; st < n_steps; ++st) {
                    int w0 = 0, w1 = 0;
                    ait25v_decode_pair_c(ait25v_ring_state_r(w_row, st, AIT25V_L_BITS, R), &w0, &w1);
                    out[blk * R + 2 * st + 0] = rs * ((float) w0 - AIT25V_CENTRE);
                    out[blk * R + 2 * st + 1] = rs * ((float) w1 - AIT25V_CENTRE);
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT3V) {
        const int R        = ggml_aitvl_ring_k(K);
        const int n_blk    = (int) (K / R);
        const int n_steps  = R / 4;
        const int cw_words = R / 16;          // 32 (R=512) or 16 (R=256)
        const int fw_words = R / 32;          // 16 (R=512) or  8 (R=256)
        const int cw_bytes = AITVL_SLAB_ROWS * cw_words * 4;
        const int blk_b    = (R / 256) * 1536;
        const int mask_s   = n_steps - 1;     // 127 or 63
        const uint16_t * d_row = (const uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float d = aitvl_f16_to_f32(d_row[r]);
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint8_t * bp  = slab + (size_t) blk * (size_t) blk_b;
                const uint32_t * cw = (const uint32_t *) bp + (size_t) r * (size_t) cw_words;
                const uint32_t * fw = (const uint32_t *) (bp + cw_bytes) + (size_t) r * (size_t) fw_words;
                const uint8_t * sbytes = (const uint8_t *) cw;
                for (int step = 0; step < n_steps; ++step) {
                    const uint32_t st = ((uint32_t) sbytes[(step - 3) & mask_s] << 24)
                                      | ((uint32_t) sbytes[(step - 2) & mask_s] << 16)
                                      | ((uint32_t) sbytes[(step - 1) & mask_s] << 8)
                                      |  (uint32_t) sbytes[step];
                    const uint32_t c_u32 = ait3v_coarse_u32_c(st, step & 3);
                    const uint32_t f_u32 = (fw[step >> 3] >> (step & 7)) & 0x01010101u;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t c = (c_u32 >> (8 * l)) & 0xFFu;
                        const uint32_t f = (f_u32 >> (8 * l)) & 0x01u;
                        out[blk * R + step * 4 + l] = d * ((float) (AIT3V_SC * c + AIT3V_DELTA * f) - AIT3V_CENTRE);
                    }
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT35V) {
        const int R         = ggml_aitvl_ring_k(K);
        const int n_blk     = (int) (K / R);
        const int n_pairs   = R / 2;
        const int row_bytes = (R == 512) ? 224 : 112;
        const int blk_b     = AITVL_SLAB_ROWS * row_bytes;
        const float * d_row = (const float *) (slab + (size_t) n_blk * (size_t) blk_b);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float d = d_row[r];
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint32_t * rw = (const uint32_t *) (slab + (size_t) blk * (size_t) blk_b + (size_t) r * (size_t) row_bytes);
                for (int p = 0; p < n_pairs; ++p) {
                    uint8_t q0 = 0, q1 = 0;
                    ait35v_decode_pair_c(rw, p, AIT35V_L_BITS, R, &q0, &q1);
                    out[blk * R + 2 * p + 0] = d * ((float) q0 - AIT35V_CENTRE);
                    out[blk * R + 2 * p + 1] = d * ((float) q1 - AIT35V_CENTRE);
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT175V) {
        const int n_blk = (int) (K / 256);
        const size_t pay_b = (size_t) n_blk * AIT175V_BLOCK_BYTES;
        const uint32_t * tails = (const uint32_t *) (slab + pay_b);
        const uint16_t * d_row = (const uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float d = aitvl_f16_to_f32(d_row[r]);
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint8_t  * bp = slab + (size_t) blk * AIT175V_BLOCK_BYTES;
                const uint32_t * cw = (const uint32_t *) bp;
                const uint32_t * fw = (const uint32_t *) (bp + AIT175V_COARSE_BYTES);
                uint32_t cw6[6], fw8[8];
                for (int w = 0; w < 6; ++w) cw6[w] = cw[w * AITVL_SLAB_ROWS + r];
                for (int w = 0; w < 8; ++w) fw8[w] = fw[w * AITVL_SLAB_ROWS + r];
                const uint32_t nxt = (blk + 1 < n_blk)
                    ? ((const uint32_t *) (bp + AIT175V_BLOCK_BYTES))[r]
                    : tails[r];
                for (int s = 0; s < 64; ++s) {
                    const uint32_t q4 = ait175v_decode_q4_c(cw6, nxt, fw8, s);
                    for (int l = 0; l < 4; ++l) {
                        out[blk * 256 + s * 4 + l] = d * ((float) ((q4 >> (8 * l)) & 0xFFu) - AIT175V_CENTRE);
                    }
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT3V2) {
        const int R       = ggml_aitvl_ring_k(K);
        const int n_blk   = (int) (K / R);
        const int n_pairs = R / 2;
        const int n_words = (R == 512) ? 48 : 24;
        const int blk_b   = AITVL_SLAB_ROWS * n_words * 4;
        const uint16_t * d_row = (const uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float d = aitvl_f16_to_f32(d_row[r]);
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint32_t * bw_soa = (const uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                for (int p = 0; p < n_pairs; ++p) {
                    uint8_t q0 = 0, q1 = 0;
                    ait3v2_decode_pair_soa_c(bw_soa, r, p, R, &q0, &q1);
                    out[blk * R + 2 * p + 0] = d * ((float) q0 - AIT3V2_CENTRE);
                    out[blk * R + 2 * p + 1] = d * ((float) q1 - AIT3V2_CENTRE);
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT35V2) {
        const int R       = ggml_aitvl_ring_k(K);
        const int n_blk   = (int) (K / R);
        const int n_pairs = R / 2;
        const int n_words = (R == 512) ? 56 : 28;
        const int blk_b   = AITVL_SLAB_ROWS * n_words * 4;
        const float * d_row = (const float *) (slab + (size_t) n_blk * (size_t) blk_b);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float d = d_row[r];
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint32_t * bw_soa = (const uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                for (int p = 0; p < n_pairs; ++p) {
                    uint8_t q0 = 0, q1 = 0;
                    ait35v2_decode_pair_soa_c(bw_soa, r, p, R, &q0, &q1);
                    out[blk * R + 2 * p + 0] = d * ((float) q0 - AIT35V2_CENTRE);
                    out[blk * R + 2 * p + 1] = d * ((float) q1 - AIT35V2_CENTRE);
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT25V2) {
        const int R       = ggml_aitvl_ring_k(K);
        const int n_blk   = (int) (K / R);
        const int n_pairs = R / 2;
        const int n_words = (R == 512) ? 40 : 20;
        const int blk_b   = AITVL_SLAB_ROWS * n_words * 4;
        const float * d_row = (const float *) (slab + (size_t) n_blk * (size_t) blk_b);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float d = d_row[r];
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint32_t * bw_soa = (const uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                for (int p = 0; p < n_pairs; ++p) {
                    uint8_t q0 = 0, q1 = 0;
                    ait25v2_decode_pair_soa_c(bw_soa, r, p, R, &q0, &q1);
                    out[blk * R + 2 * p + 0] = d * ((float) q0 - AIT25V2_CENTRE);
                    out[blk * R + 2 * p + 1] = d * ((float) q1 - AIT25V2_CENTRE);
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AIT1V_T2B) {
        const int R       = ggml_aitvl_ring_k(K);
        const int n_blk   = (int) (K / R);
        const int n_steps = R / 4;
        const int n_words = (R == 512) ? 16 : 8;
        const int blk_b   = AITVL_SLAB_ROWS * n_words * 4;
        const uint16_t * d_row = (const uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float d = aitvl_f16_to_f32(d_row[r]);
            float * out = y_rot + (size_t) r * (size_t) K;
            for (int blk = 0; blk < n_blk; ++blk) {
                const uint32_t * bw_soa = (const uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                for (int s = 0; s < n_steps; ++s) {
                    const uint32_t st = ait1v_t2b_ring_state_soa_c(bw_soa, r, s, R);
                    int q[4];
                    ait1v_t2b_decode_i32x4_c(st, q);
                    out[blk * R + 4 * s + 0] = d * ((float) q[0] - AIT1V_T2B_CENTRE);
                    out[blk * R + 4 * s + 1] = d * ((float) q[1] - AIT1V_T2B_CENTRE);
                    out[blk * R + 4 * s + 2] = d * ((float) q[2] - AIT1V_T2B_CENTRE);
                    out[blk * R + 4 * s + 3] = d * ((float) q[3] - AIT1V_T2B_CENTRE);
                }
            }
        }
        return true;
    }

    return false;
}

bool ggml_aitvl_dequantize_slab(enum ggml_type type, const void * data, int64_t K, int64_t g, float * y) {
    if (!ggml_aitvl_dequantize_slab_rotated(type, data, K, g, y)) {
        return false;
    }
    for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
        aitvl_unrotate_row(y + (size_t) r * (size_t) K, K);
    }
    return true;
}

// =================================================================================================
// Reference CPU Beam / Exact Viterbi Encoders
// =================================================================================================

typedef struct {
    float    cost;
    uint32_t s;
    uint32_t g;
    int32_t  prev;
} aitvl_cand_t;

typedef struct {
    float    cost;
    uint32_t g;
} aitvl_slot_t;

static int aitvl_cmp_cost(const void * pa, const void * pb) {
    const aitvl_cand_t * a = (const aitvl_cand_t *) pa;
    const aitvl_cand_t * b = (const aitvl_cand_t *) pb;
    if (a->cost < b->cost) return -1;
    if (a->cost > b->cost) return  1;
    return (a->s < b->s) ? -1 : (a->s > b->s ? 1 : 0);
}

static int aitvl_cmp_g_cost(const void * pa, const void * pb) {
    const aitvl_cand_t * a = (const aitvl_cand_t *) pa;
    const aitvl_cand_t * b = (const aitvl_cand_t *) pb;
    if (a->g < b->g) return -1;
    if (a->g > b->g) return  1;
    if (a->cost < b->cost) return -1;
    if (a->cost > b->cost) return  1;
    return (a->s < b->s) ? -1 : (a->s > b->s ? 1 : 0);
}

// AIT2V backward-stepping linear row-stream beam Viterbi.
bool ggml_ait2v_encode_row_rotated_cpu(
        const float * x_rot, int64_t K, const float * col_w, float d_f32, int keep,
        uint8_t * out_pay, uint32_t * out_tail, float * out_q) {
    if (!x_rot || !out_pay || !out_tail || K <= 0 || (K % 256) != 0) return false;
    if (keep <= 0) keep = 128;
    const int n_steps = (int) (K / 4);
    const uint32_t mask_g = 0x00FFFFFFu;

    // 3-byte linear tail is zero-initialized (or seeded via lookahead); backward step pushes fresh byte into LSB.
    aitvl_slot_t * beam  = (aitvl_slot_t *) malloc((size_t) keep * sizeof(aitvl_slot_t));
    aitvl_cand_t * cands = (aitvl_cand_t *) malloc((size_t) keep * 256u * sizeof(aitvl_cand_t));
    uint32_t * hist_s    = (uint32_t *) malloc((size_t) n_steps * (size_t) keep * sizeof(uint32_t));
    int32_t  * hist_p    = (int32_t  *) malloc((size_t) n_steps * (size_t) keep * sizeof(int32_t));
    if (!beam || !cands || !hist_s || !hist_p) {
        free(beam); free(cands); free(hist_s); free(hist_p);
        return false;
    }

    // Seed beam with 16 evenly spaced 24-bit tail prefixes for fast linear tail start.
    const int n_seed = (keep < 16) ? keep : 16;
    for (int i = 0; i < n_seed; ++i) {
        beam[i].cost = 0.0f;
        beam[i].g    = (uint32_t) (i * 0x111111u) & mask_g;
    }
    int n_beam = n_seed;
    uint32_t init_g[16];
    for (int i = 0; i < n_seed; ++i) init_g[i] = beam[i].g;

    // Encode backward: step s = n_steps-1 .. 0; st = (ps << 8) | b, where ps = [rb(s+1), rb(s+2), rb(s+3)]!
    // Decoding reads b0=wr[s], b1=wr[s+1], b2=wr[s+2], b3=wr[s+3] -> st = b0 | (b1<<8) | (b2<<16) | (b3<<24).
    // So pushing b into the LSB of (ps << 8) matches the decode byte order EXACTLY.
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int s = (n_steps - 1) - step_idx;
        const float x0 = x_rot[4 * s + 0], x1 = x_rot[4 * s + 1], x2 = x_rot[4 * s + 2], x3 = x_rot[4 * s + 3];
        const float w0 = col_w ? col_w[4 * s + 0] : 1.0f;
        const float w1 = col_w ? col_w[4 * s + 1] : 1.0f;
        const float w2 = col_w ? col_w[4 * s + 2] : 1.0f;
        const float w3 = col_w ? col_w[4 * s + 3] : 1.0f;

        // Precompute LUT of squared error for q in [0..60]
        float err_q[4][61];
        for (int q = 0; q <= 60; ++q) {
            const float qv = ((float) q - AIT2V_CENTRE) * d_f32;
            const float d0 = x0 - qv, d1 = x1 - qv, d2 = x2 - qv, d3 = x3 - qv;
            err_q[0][q] = w0 * d0 * d0;
            err_q[1][q] = w1 * d1 * d1;
            err_q[2][q] = w2 * d2 * d2;
            err_q[3][q] = w3 * d3 * d3;
        }

        int n_cand = 0;
        for (int bi = 0; bi < n_beam; ++bi) {
            const float base = beam[bi].cost;
            const uint32_t st_sh = beam[bi].g << 8;
            for (int sym = 0; sym < 256; ++sym) {
                const uint32_t st = st_sh | (uint32_t) sym;
                const uint32_t q  = ait2v_decode_q4_c(st);
                const float e = err_q[0][ q        & 0xFFu]
                              + err_q[1][(q >>  8) & 0xFFu]
                              + err_q[2][(q >> 16) & 0xFFu]
                              + err_q[3][(q >> 24) & 0xFFu];
                cands[n_cand].cost = base + e;
                cands[n_cand].s    = st;
                cands[n_cand].g    = st & mask_g;
                cands[n_cand].prev = bi;
                ++n_cand;
            }
        }
        const int over = (keep * 4 > 1024) ? (keep * 4) : 1024;
        if (n_cand > over) {
            qsort(cands, (size_t) n_cand, sizeof(aitvl_cand_t), aitvl_cmp_cost);
            n_cand = over;
        }
        qsort(cands, (size_t) n_cand, sizeof(aitvl_cand_t), aitvl_cmp_g_cost);
        int w = 0;
        for (int i = 0; i < n_cand; ++i) {
            if (w == 0 || cands[i].g != cands[w - 1].g) cands[w++] = cands[i];
        }
        qsort(cands, (size_t) w, sizeof(aitvl_cand_t), aitvl_cmp_cost);
        const int take = (w < keep) ? w : keep;
        n_beam = take;
        for (int i = 0; i < take; ++i) {
            beam[i].cost = cands[i].cost;
            beam[i].g    = cands[i].g;
            hist_s[(size_t) step_idx * (size_t) keep + (size_t) i] = cands[i].s;
            hist_p[(size_t) step_idx * (size_t) keep + (size_t) i] = cands[i].prev;
        }
    }

    int cur = 0;
    for (int step_idx = n_steps - 1; step_idx >= 0; --step_idx) {
        const int s = (n_steps - 1) - step_idx;
        const uint32_t st = hist_s[(size_t) step_idx * (size_t) keep + (size_t) cur];
        out_pay[s] = (uint8_t) (st & 0xFFu);
        cur = hist_p[(size_t) step_idx * (size_t) keep + (size_t) cur];
    }
    // cur at step_idx==0 indexes into the initial seed array; tail bytes match (ps << 8) decode order: b1|b2<<8|b3<<16.
    const uint32_t tail_g = init_g[cur % n_seed];
    *out_tail = tail_g & 0x00FFFFFFu;

    if (out_q) {
        const uint32_t tl = *out_tail;
        const uint8_t tb[3] = { (uint8_t) (tl & 0xFFu), (uint8_t) ((tl >> 8) & 0xFFu), (uint8_t) ((tl >> 16) & 0xFFu) };
        for (int s = 0; s < n_steps; ++s) {
            const uint32_t b0 = out_pay[s];
            const uint32_t b1 = (s + 1 < n_steps) ? out_pay[s + 1] : tb[s + 1 - n_steps];
            const uint32_t b2 = (s + 2 < n_steps) ? out_pay[s + 2] : tb[s + 2 - n_steps];
            const uint32_t b3 = (s + 3 < n_steps) ? out_pay[s + 3] : tb[s + 3 - n_steps];
            const uint32_t q  = ait2v_decode_q4_c(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            out_q[4 * s + 0] = (float) ( q        & 0xFFu) - AIT2V_CENTRE;
            out_q[4 * s + 1] = (float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE;
            out_q[4 * s + 2] = (float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE;
            out_q[4 * s + 3] = (float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE;
        }
    }

    free(beam); free(cands); free(hist_s); free(hist_p);
    return true;
}

// AIT25V 2-pass exact tail-biting Viterbi (V=2, k_c=5, L=16 -> 2048 states) for R in {256, 512}.
bool ggml_ait25v_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q) {
    if (!x_rot || !out_w_row || (R != 256 && R != 512)) return false;
    enum { L = AIT25V_L_BITS, S = 1 << (L - 5) }; // 2048 states
    const uint32_t MASK = AIT25V_MASK;
    const int n_steps = R / 2;
    const int n_words = (R == 512) ? 40 : 20;

    float * dp_cur  = (float *) malloc((size_t) S * sizeof(float));
    float * dp_nxt  = (float *) malloc((size_t) S * sizeof(float));
    uint8_t * bt    = (uint8_t *) malloc((size_t) n_steps * (size_t) S);
    if (!dp_cur || !dp_nxt || !bt) {
        free(dp_cur); free(dp_nxt); free(bt);
        return false;
    }

    // Pass 1: free start -> extract midpoint state anchor; Pass 2: midpoint-locked tail-biting ring.
    uint32_t anchor = 0u;
    uint8_t syms[256];
    memset(syms, 0, sizeof(syms));
    const int mid = n_steps / 2;

    for (int pass = 0; pass < 2; ++pass) {
        const int roll = mid;
        for (int s = 0; s < S; ++s) dp_cur[s] = (pass == 0 || s == (int) anchor) ? 0.0f : 1e30f;

        for (int t = 0; t < n_steps; ++t) {
            const int st = (t + roll) % n_steps;
            const float x0 = x_rot[2 * st + 0], x1 = x_rot[2 * st + 1];
            const float w0 = col_w ? col_w[2 * st + 0] : 1.0f;
            const float w1 = col_w ? col_w[2 * st + 1] : 1.0f;
            float e0[61], e1[61];
            for (int q = 0; q <= 60; ++q) {
                const float qv = ((float) q - AIT25V_CENTRE) * d_f32;
                const float d0 = x0 - qv, d1 = x1 - qv;
                e0[q] = w0 * d0 * d0;
                e1[q] = w1 * d1 * d1;
            }
            uint8_t * btr = bt + (size_t) t * (size_t) S;
            for (int ns = 0; ns < S; ++ns) {
                const int base = (ns << 5) & (S - 1);
                const uint32_t edge_hi = (uint32_t) ns << 5;
                float best = 1e30f;
                int best_p = 0;
                for (int p = 0; p < 32; ++p) {
                    const float prev_c = dp_cur[base | p];
                    if (prev_c >= 1e29f) continue;
                    const uint32_t full = (edge_hi | (uint32_t) p) & MASK;
                    const uint32_t prod = full * AIT25V_K_MULT;
                    const uint32_t s4 = prod - 15u * ((prod >> 4) & 0x0F0F0F0Fu);
                    const int q0 = (int) (s4 & 0xFFu) + (int) ((s4 >> 8) & 0xFFu);
                    const int q1 = (int) ((s4 >> 16) & 0xFFu) + (int) (s4 >> 24);
                    const float c = prev_c + e0[q0] + e1[q1];
                    if (c < best) {
                        best = c;
                        best_p = p;
                    }
                }
                dp_nxt[ns] = best;
                btr[ns] = (uint8_t) best_p;
            }
            float * tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }

        // Backtrack: state s holds bits [st*5-6 .. st*5+4], so sym[st] = (s >> 6) & 31 and
        // prev_state = ((s << 5) & (S-1)) | bt[t*S + s].
        int best_s = (pass == 0) ? 0 : (int) anchor;
        if (pass == 0) {
            for (int s = 1; s < S; ++s) if (dp_cur[s] < dp_cur[best_s]) best_s = s;
        }
        int cur = best_s;
        for (int t = n_steps - 1; t >= 0; --t) {
            const int st = (t + roll) % n_steps;
            if (pass == 0 && t == n_steps - 1) anchor = (uint32_t) cur;
            const uint8_t p = bt[(size_t) t * (size_t) S + (size_t) cur];
            syms[st] = (uint8_t) ((cur >> 6) & 31);
            cur = ((cur << 5) & (S - 1)) | (int) p;
        }
    }

    // Pack 5-bit symbols LSB-first into n_words u32 words.
    memset(out_w_row, 0, (size_t) n_words * 4u);
    for (int st = 0; st < n_steps; ++st) {
        const uint32_t sym = syms[st] & 31u;
        const int bit = st * 5;
        const int wi  = bit >> 5;
        const int sh  = bit & 31;
        out_w_row[wi] |= sym << sh;
        if (sh > 27) out_w_row[(wi + 1 == n_words) ? 0 : (wi + 1)] |= sym >> (32 - sh);
    }

    if (out_q) {
        for (int st = 0; st < n_steps; ++st) {
            int w0 = 0, w1 = 0;
            ait25v_decode_pair_c(ait25v_ring_state_r(out_w_row, st, L, R), &w0, &w1);
            out_q[2 * st + 0] = (float) w0 - AIT25V_CENTRE;
            out_q[2 * st + 1] = (float) w1 - AIT25V_CENTRE;
        }
    }

    free(dp_cur); free(dp_nxt); free(bt);
    return true;
}

// AIT3V midpoint-rolled 2-pass tail-biting beam Viterbi for R in {256, 512}.
static float ait3v_beam_pass_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32, int roll_steps,
        uint32_t start_g, bool has_end, uint32_t end_g, int keep,
        uint32_t * out_mid_g, uint8_t * out_syms) {
    const int n_steps = R / 4;
    const int mask_s  = n_steps - 1;
    const uint32_t mask_g = 0x00FFFFFFu;
    aitvl_slot_t * beam  = (aitvl_slot_t *) malloc((size_t) keep * sizeof(aitvl_slot_t));
    aitvl_cand_t * cands = (aitvl_cand_t *) malloc((size_t) keep * 256u * sizeof(aitvl_cand_t));
    uint32_t * hist_s    = (uint32_t *) malloc((size_t) n_steps * (size_t) keep * sizeof(uint32_t));
    int32_t  * hist_p    = (int32_t  *) malloc((size_t) n_steps * (size_t) keep * sizeof(int32_t));
    if (!beam || !cands || !hist_s || !hist_p) {
        free(beam); free(cands); free(hist_s); free(hist_p);
        return INFINITY;
    }

    int n_beam = 1;
    beam[0].cost = 0.0f;
    beam[0].g    = start_g & mask_g;
    float tab_err[4][61];

    for (int t = 0; t < n_steps; ++t) {
        const int tx = (t + roll_steps) & mask_s;
        const int ph = tx & 3;
        for (int v = 0; v < 4; ++v) {
            const float xv = x_rot[4 * tx + v];
            const float wv = col_w ? col_w[4 * tx + v] : 1.0f;
            for (int c = 0; c <= 60; ++c) {
                const float q0 = ((float) c - AIT3V_CENTRE) * d_f32;
                const float q1 = ((float) (c + AIT3V_DELTA) - AIT3V_CENTRE) * d_f32;
                const float e0 = (xv - q0) * (xv - q0);
                const float e1 = (xv - q1) * (xv - q1);
                tab_err[v][c] = wv * (e0 < e1 ? e0 : e1);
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
        const int ns = 1 << (8 - c_bits);
        int n_cand = 0;
        for (int bi = 0; bi < n_beam; ++bi) {
            const float base = beam[bi].cost;
            const uint32_t st_sh = beam[bi].g << 8;
            for (int si = 0; si < ns; ++si) {
                const uint32_t s = st_sh | ((uint32_t) si << c_bits) | forced_low;
                const uint32_t cw = ait3v_coarse_u32_c(s, ph);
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
        const int over = (keep * 4 > 1024) ? (keep * 4) : 1024;
        if (n_cand > over) {
            qsort(cands, (size_t) n_cand, sizeof(aitvl_cand_t), aitvl_cmp_cost);
            n_cand = over;
        }
        qsort(cands, (size_t) n_cand, sizeof(aitvl_cand_t), aitvl_cmp_g_cost);
        int w = 0;
        for (int i = 0; i < n_cand; ++i) {
            if (w == 0 || cands[i].g != cands[w - 1].g) cands[w++] = cands[i];
        }
        qsort(cands, (size_t) w, sizeof(aitvl_cand_t), aitvl_cmp_cost);
        const int take = (w < keep) ? w : keep;
        n_beam = take;
        for (int i = 0; i < take; ++i) {
            beam[i].cost = cands[i].cost;
            beam[i].g    = cands[i].g;
            hist_s[(size_t) t * (size_t) keep + (size_t) i] = cands[i].s;
            hist_p[(size_t) t * (size_t) keep + (size_t) i] = cands[i].prev;
        }
    }
    const float fc = (n_beam > 0) ? beam[0].cost : INFINITY;
    int cur = 0;
    const int mid_step = (n_steps / 2) - 1;
    for (int t = n_steps - 1; t >= 0; --t) {
        const uint32_t s = hist_s[(size_t) t * (size_t) keep + (size_t) cur];
        if (t == mid_step && out_mid_g) *out_mid_g = s & mask_g;
        if (out_syms) out_syms[(t + roll_steps) & mask_s] = (uint8_t) (s & 0xFFu);
        cur = hist_p[(size_t) t * (size_t) keep + (size_t) cur];
    }
    free(beam); free(cands); free(hist_s); free(hist_p);
    return fc;
}

bool ggml_ait3v_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32, int keep,
        uint32_t * out_cw, uint32_t * out_fw, float * out_q) {
    if (!x_rot || !out_cw || !out_fw || (R != 256 && R != 512)) return false;
    if (keep <= 0) keep = 128;
    const int n_steps = R / 4;
    const int n_grp   = n_steps / 8;
    const int mask_s  = n_steps - 1;
    uint32_t mid_g = 0u;
    uint8_t syms[128];
    memset(syms, 0, sizeof(syms));
    (void) ait3v_beam_pass_cpu(x_rot, R, col_w, d_f32, n_steps / 2, 0u, false, 0u, keep, &mid_g, NULL);
    (void) ait3v_beam_pass_cpu(x_rot, R, col_w, d_f32, 0, mid_g, true, mid_g, keep, NULL, syms);
    memcpy(out_cw, syms, (size_t) n_steps);
    const uint8_t * sb = (const uint8_t *) out_cw;
    for (int grp = 0; grp < n_grp; ++grp) {
        uint32_t fw = 0u;
        for (int m = 0; m < 8; ++m) {
            const int s = grp * 8 + m;
            const uint32_t st = ((uint32_t) sb[(s - 3) & mask_s] << 24)
                              | ((uint32_t) sb[(s - 2) & mask_s] << 16)
                              | ((uint32_t) sb[(s - 1) & mask_s] << 8)
                              |  (uint32_t) sb[s];
            const uint32_t cw = ait3v_coarse_u32_c(st, s & 3);
            for (int l = 0; l < 4; ++l) {
                const float c = (float) ((cw >> (8 * l)) & 0xFFu);
                const float xv = x_rot[4 * s + l];
                const float q0 = c - AIT3V_CENTRE;
                const float q1 = c + (float) AIT3V_DELTA - AIT3V_CENTRE;
                const float e0 = (xv - q0 * d_f32) * (xv - q0 * d_f32);
                const float e1 = (xv - q1 * d_f32) * (xv - q1 * d_f32);
                const uint32_t f = (e1 < e0) ? 1u : 0u;
                fw |= (f << (8 * l + m));
                if (out_q) out_q[4 * s + l] = f ? q1 : q0;
            }
        }
        out_fw[grp] = fw;
    }
    return true;
}

// AIT35V 2-pass exact tail-biting Viterbi (IH4_4b, V=2, k_c=7, L=18 -> 2048 states) for R in {256, 512}.
bool ggml_ait35v_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q) {
    if (!x_rot || !out_w_row || (R != 256 && R != 512)) return false;
    static const uint32_t ka[4] = { AIT35V_KA_0, AIT35V_KA_1, AIT35V_KA_2, AIT35V_KA_3 };
    static const uint32_t kb[4] = { AIT35V_KB_0, AIT35V_KB_1, AIT35V_KB_2, AIT35V_KB_3 };
    enum { L = AIT35V_L_BITS, S = 1 << (L - 7) }; // 2048 states
    const uint32_t MASK = AIT35V_MASK;
    const int n_pairs = R / 2;
    const int n_words = (R == 512) ? 56 : 28;

    float * dp_cur = (float *) malloc((size_t) S * sizeof(float));
    float * dp_nxt = (float *) malloc((size_t) S * sizeof(float));
    uint8_t * bt   = (uint8_t *) malloc((size_t) n_pairs * (size_t) S);
    if (!dp_cur || !dp_nxt || !bt) {
        free(dp_cur); free(dp_nxt); free(bt);
        return false;
    }

    // In AIT35V decoding, pair p reads bits [7*p .. 7*p+L-1] (so transitioning p+1 -> p shifts old high bits up by 7
    // and puts the new 7-bit symbol of pair p into the LSBs). Therefore we encode BACKWARD: p = n_pairs-1 .. 0.
    // State s(p) = (sym[p+1..p+k] << 7) | sym[p]. Low 11 bits of s(p) are (sym[p+1]_lo4 << 7) | sym[p], and high 7 bits
    // are popped off from sym[p+2] (wait: L-7 = 11 bits!).
    // So when going p -> p-1: new_state = ((prev_state << 7) | sym[p-1]) & MASK, where survivor index = new_state & 0x7FF,
    // and recovering prev_state from new_state needs the high 7 bits of prev_state (stored in bt[t][ns])!
    uint32_t anchor = 0u;
    uint8_t syms[256];
    memset(syms, 0, sizeof(syms));
    const int mid = n_pairs / 2;

    for (int pass = 0; pass < 2; ++pass) {
        const int roll = (pass == 0) ? mid : 0;
        for (int s = 0; s < S; ++s) dp_cur[s] = (pass == 0 || s == (int) anchor) ? 0.0f : 1e30f;

        for (int t = 0; t < n_pairs; ++t) {
            const int p = ((n_pairs - 1) - t + roll) % n_pairs;
            const int ph = ((n_pairs - 1) - p) & 3;
            const uint32_t kap = ka[ph], kbp = kb[ph];
            const float x0 = x_rot[2 * p + 0], x1 = x_rot[2 * p + 1];
            const float w0 = col_w ? col_w[2 * p + 0] : 1.0f;
            const float w1 = col_w ? col_w[2 * p + 1] : 1.0f;
            float e0[61], e1[61];
            for (int q = 0; q <= 60; ++q) {
                const float qv = ((float) q - AIT35V_CENTRE) * d_f32;
                const float d0 = x0 - qv, d1 = x1 - qv;
                e0[q] = w0 * d0 * d0;
                e1[q] = w1 * d1 * d1;
            }
            for (int ns = 0; ns < S; ++ns) dp_nxt[ns] = 1e30f;
            uint8_t * btr = bt + (size_t) t * (size_t) S;
            for (int ps = 0; ps < S; ++ps) {
                const float base = dp_cur[ps];
                if (base >= 1e29f) continue;
                const uint32_t st_sh = ((uint32_t) ps << 7) & MASK;
                for (int sym = 0; sym < 128; ++sym) {
                    const uint32_t full = st_sh | (uint32_t) sym;
                    const uint32_t a = full * kap, b = full * kbp;
                    const uint32_t q = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
                    const float c = base + e0[(q >> 16) & 0xFFu] + e1[(q >> 24) & 0xFFu];
                    const int ns = (int) (full & (uint32_t) (S - 1));
                    if (c < dp_nxt[ns]) {
                        dp_nxt[ns] = c;
                        btr[ns] = (uint8_t) (ps >> (L - 14)); // high 7 bits of ps (L-14 == 4 bits since L=18, S=2048=2^11!)
                    }
                }
            }
            float * tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }

        int best_s = (pass == 0) ? 0 : (int) anchor;
        if (pass == 0) {
            for (int s = 1; s < S; ++s) if (dp_cur[s] < dp_cur[best_s]) best_s = s;
        }
        int cur = best_s;
        for (int t = n_pairs - 1; t >= 0; --t) {
            const int p = ((n_pairs - 1) - t + roll) % n_pairs;
            const uint8_t hi7 = bt[(size_t) t * (size_t) S + (size_t) cur];
            if (pass == 0 && t == mid - 1) anchor = (uint32_t) cur;
            syms[p] = (uint8_t) (cur & 127);
            cur = ((int) hi7 << (L - 14)) | (cur >> 7);
        }
    }

    memset(out_w_row, 0, (size_t) n_words * 4u);
    for (int p = 0; p < n_pairs; ++p) {
        const uint32_t sym = syms[p] & 127u;
        const int bit = p * 7;
        const int wi  = bit >> 5;
        const int sh  = bit & 31;
        out_w_row[wi] |= sym << sh;
        if (sh > 25) out_w_row[(wi + 1 == n_words) ? 0 : (wi + 1)] |= sym >> (32 - sh);
    }

    if (out_q) {
        for (int p = 0; p < n_pairs; ++p) {
            uint8_t q0 = 0, q1 = 0;
            ait35v_decode_pair_c(out_w_row, p, L, R, &q0, &q1);
            out_q[2 * p + 0] = (float) q0 - AIT35V_CENTRE;
            out_q[2 * p + 1] = (float) q1 - AIT35V_CENTRE;
        }
    }

    free(dp_cur); free(dp_nxt); free(bt);
    return true;
}

// AIT1.75V (IH3_4BIT_D16, gen_id=0, L=20) backward-stepping linear-stream beam Viterbi.
// Shared packed layout matches GPU exact-Viterbi encoder identically (bit 0..16 in W_tail).
bool ggml_ait175v_encode_row_rotated_cpu(
        const float * x_rot, int64_t K, const float * col_w, float d_f32, int keep,
        uint8_t * out_w_pay_base, int r_in, uint32_t * out_tail, float * out_q) {
    if (!x_rot || !out_w_pay_base || !out_tail || K <= 0 || (K % 256) != 0 || r_in < 0 || r_in >= AITVL_SLAB_ROWS) {
        return false;
    }
    if (keep <= 0) keep = 128;
    const int n_blk   = (int) (K / 256);
    const int n_steps = (int) (K / 4);
    const uint32_t mask_g = (1u << (AIT175V_L_BITS - 3)) - 1u; // 17 bits
    const float hd = 0.5f * (float) AIT175V_DELTA * d_f32;

    aitvl_slot_t * beam  = (aitvl_slot_t *) malloc((size_t) keep * sizeof(aitvl_slot_t));
    aitvl_cand_t * cands = (aitvl_cand_t *) malloc((size_t) keep * 8u * sizeof(aitvl_cand_t));
    uint32_t * hist_s    = (uint32_t *) malloc((size_t) n_steps * (size_t) keep * sizeof(uint32_t));
    int32_t  * hist_p    = (int32_t  *) malloc((size_t) n_steps * (size_t) keep * sizeof(int32_t));
    if (!beam || !cands || !hist_s || !hist_p) {
        free(beam); free(cands); free(hist_s); free(hist_p);
        return false;
    }

    const int n_seed = (keep < 16) ? keep : 16;
    uint32_t init_g[16];
    for (int i = 0; i < n_seed; ++i) {
        beam[i].cost = 0.0f;
        beam[i].g    = (uint32_t) (i * 0x1111u) & mask_g;
        init_g[i]    = beam[i].g;
    }
    int n_beam = n_seed;

    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int s = (n_steps - 1) - step_idx;
        const float y0 = x_rot[4 * s + 0], y1 = x_rot[4 * s + 1], y2 = x_rot[4 * s + 2], y3 = x_rot[4 * s + 3];
        const float w0 = col_w ? col_w[4 * s + 0] : 1.0f;
        const float w1 = col_w ? col_w[4 * s + 1] : 1.0f;
        const float w2 = col_w ? col_w[4 * s + 2] : 1.0f;
        const float w3 = col_w ? col_w[4 * s + 3] : 1.0f;

        int n_cand = 0;
        for (int bi = 0; bi < n_beam; ++bi) {
            const float base = beam[bi].cost;
            const uint32_t st_sh = beam[bi].g << 3;
            for (int sym = 0; sym < 8; ++sym) {
                const uint32_t st = (st_sh | (uint32_t) sym) & AIT175V_MASK;
                const uint32_t q4 = ait175v_coarse_q4_c(st);
                const float e0 = fabsf(y0 - ((float) ( q4        & 0xFFu) - AIT175V_COARSE_CTR) * d_f32) - hd;
                const float e1 = fabsf(y1 - ((float) ((q4 >>  8) & 0xFFu) - AIT175V_COARSE_CTR) * d_f32) - hd;
                const float e2 = fabsf(y2 - ((float) ((q4 >> 16) & 0xFFu) - AIT175V_COARSE_CTR) * d_f32) - hd;
                const float e3 = fabsf(y3 - ((float) ((q4 >> 24) & 0xFFu) - AIT175V_COARSE_CTR) * d_f32) - hd;
                cands[n_cand].cost = base + w0 * e0 * e0 + w1 * e1 * e1 + w2 * e2 * e2 + w3 * e3 * e3;
                cands[n_cand].s    = (uint32_t) sym;
                cands[n_cand].g    = st & mask_g;
                cands[n_cand].prev = bi;
                ++n_cand;
            }
        }
        qsort(cands, (size_t) n_cand, sizeof(aitvl_cand_t), aitvl_cmp_g_cost);
        int n_uniq = 0;
        for (int i = 0; i < n_cand; ++i) {
            if (n_uniq > 0 && cands[i].g == cands[n_uniq - 1].g) continue;
            cands[n_uniq++] = cands[i];
        }
        qsort(cands, (size_t) n_uniq, sizeof(aitvl_cand_t), aitvl_cmp_cost);
        const int new_beam = (n_uniq < keep) ? n_uniq : keep;
        for (int i = 0; i < new_beam; ++i) {
            beam[i].cost = cands[i].cost;
            beam[i].g    = cands[i].g;
            hist_s[(size_t) step_idx * (size_t) keep + (size_t) i] = cands[i].s;
            hist_p[(size_t) step_idx * (size_t) keep + (size_t) i] = cands[i].prev;
        }
        n_beam = new_beam;
    }

    int cur = 0;
    uint32_t cw[6] = { 0, 0, 0, 0, 0, 0 };
    for (int s = 0; s < n_steps; ++s) {
        const int step_idx = (n_steps - 1) - s;
        const uint32_t sym = hist_s[(size_t) step_idx * (size_t) keep + (size_t) cur] & 7u;
        cur = hist_p[(size_t) step_idx * (size_t) keep + (size_t) cur];
        const int blk = s >> 6, ls = s & 63, bit = ls * 3, wi = bit >> 5, sh = bit & 31;
        cw[wi] |= (sym << sh);
        if (sh > 29 && wi + 1 < 6) cw[wi + 1] |= (sym >> (32 - sh));
        if (ls == 63) {
            uint32_t * cw_out = (uint32_t *) (out_w_pay_base + (size_t) blk * AIT175V_BLOCK_BYTES);
            for (int w = 0; w < 6; ++w) {
                cw_out[w * AITVL_SLAB_ROWS + r_in] = cw[w];
                cw[w] = 0u;
            }
        }
    }
    *out_tail = init_g[(cur >= 0 && cur < n_seed) ? cur : 0] & mask_g;

    for (int blk = 0; blk < n_blk; ++blk) {
        uint8_t * bp = out_w_pay_base + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw_in = (const uint32_t *) bp;
        uint32_t * fw_out = (uint32_t *) (bp + AIT175V_COARSE_BYTES);
        uint32_t cw6[6];
        for (int w = 0; w < 6; ++w) cw6[w] = cw_in[w * AITVL_SLAB_ROWS + r_in];
        const uint32_t nxt = (blk + 1 < n_blk)
            ? ((const uint32_t *) (bp + AIT175V_BLOCK_BYTES))[r_in]
            : *out_tail;
        uint32_t fw8[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int ls = 0; ls < 64; ++ls) {
            const uint32_t st = ait175v_lin_state_c(cw6, nxt, ls);
            const uint32_t c4 = ait175v_coarse_q4_c(st);
            const int m = ls & 7, fi = ls >> 3, base_k = blk * 256 + ls * 4;
            uint32_t fm = 0u;
            for (int l = 0; l < 4; ++l) {
                const float cq = ((float) ((c4 >> (8 * l)) & 0xFFu) - AIT175V_COARSE_CTR) * d_f32;
                const int fbit = (x_rot[base_k + l] >= cq) ? 1 : 0;
                if (fbit) fm |= (1u << (8 * l));
                if (out_q) {
                    const float qv = (float) (((c4 >> (8 * l)) & 0xFFu) + (uint32_t) fbit * AIT175V_DELTA) - AIT175V_CENTRE;
                    out_q[base_k + l] = qv;
                }
            }
            fw8[fi] |= (fm << m);
        }
        for (int w = 0; w < 8; ++w) fw_out[w * AITVL_SLAB_ROWS + r_in] = fw8[w];
    }

    free(beam); free(cands); free(hist_s); free(hist_p);
    return true;
}

// AIT3V2 seam-free 2-pass exact tail-biting Viterbi (V=2, k=6, L=21 -> 32768 states, IH4_ALT) for R in {256, 512}.
bool ggml_ait3v2_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q) {
    if (!x_rot || !out_w_row || (R != 256 && R != 512)) return false;
    enum { L = AIT3V2_L_BITS, KBITS = 6, O = L - KBITS, S = 1 << O };
    const int n_steps = R / 2;
    const int mid     = n_steps / 2;
    const int n_words = (R == 512) ? 48 : 24;
    const uint32_t p_step = AIT3V2_K_MULT << O;
    const float inv_u = (d_f32 > 0.0f) ? (1.0f / d_f32) : 0.0f;
    const float u2    = d_f32 * d_f32;

    float   * dp_cur = (float   *) malloc((size_t) S * sizeof(float));
    float   * dp_nxt = (float   *) malloc((size_t) S * sizeof(float));
    uint8_t * bt     = (uint8_t *) malloc((size_t) n_steps * (size_t) S);
    if (!dp_cur || !dp_nxt || !bt) {
        free(dp_cur); free(dp_nxt); free(bt);
        return false;
    }

    int anchor = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const int roll = (pass == 0) ? mid : 0;
        for (int step = 0; step < n_steps; ++step) {
            const int ri = (step + roll) & (n_steps - 1);
            const int p  = (n_steps - 1) - ri;
            const float tx0 = x_rot[2 * p + 0] * inv_u + AIT3V2_CENTRE;
            const float tx1 = x_rot[2 * p + 1] * inv_u + AIT3V2_CENTRE;
            const float w0  = col_w ? col_w[2 * p + 0] : 1.0f;
            const float w1  = col_w ? col_w[2 * p + 1] : 1.0f;
            uint8_t * btr   = bt + (size_t) ri * (size_t) S;
            for (int nxt = 0; nxt < S; ++nxt) {
                const int base = nxt >> KBITS;
                uint32_t prod = (uint32_t) nxt * AIT3V2_K_MULT;
                float best = 1e30f;
                int   bhi  = 0;
                for (int hi = 0; hi < 64; ++hi) {
                    const int prev = (hi << (O - KBITS)) | base;
                    const uint32_t d = prod - 15u * ((prod >> 4) & 0x0F0F0F0Fu);
                    prod += p_step;
                    const float q0 = (float) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
                    const float q1 = (float) (((d >> 8) & 0xFFu) + (d >> 24));
                    const float d0 = tx0 - q0;
                    const float d1 = tx1 - q1;
                    const float ec = (w0 * d0 * d0 + w1 * d1 * d1) * u2;
                    float m;
                    if (step == 0) {
                        m = (pass == 0 || prev == anchor) ? ec : 1e30f;
                    } else {
                        m = dp_cur[prev] + ec;
                    }
                    if (m < best) { best = m; bhi = hi; }
                }
                dp_nxt[nxt] = best;
                if (pass == 1 || ri < mid) btr[nxt] = (uint8_t) bhi;
            }
            float * tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }
        if (pass == 0) {
            int bs = 0; float bv = dp_cur[0];
            for (int s = 1; s < S; ++s) if (dp_cur[s] < bv) { bv = dp_cur[s]; bs = s; }
            int st = bs;
            for (int step = n_steps - 1; step >= 0; --step) {
                const int ri = (step + mid) & (n_steps - 1);
                const int hi = (int) bt[(size_t) ri * (size_t) S + (size_t) st];
                st = (hi << (O - KBITS)) | (st >> KBITS);
                if (ri == 0) break;
            }
            anchor = st;
        }
    }

    uint8_t syms[256];
    int st = anchor;
    for (int step = n_steps - 1; step >= 0; --step) {
        const int p = (n_steps - 1) - step;
        syms[p] = (uint8_t) (st & 63);
        const int hi = (int) bt[(size_t) step * (size_t) S + (size_t) st];
        st = (hi << (O - KBITS)) | (st >> KBITS);
    }
    memset(out_w_row, 0, (size_t) n_words * sizeof(uint32_t));
    for (int p = 0; p < n_steps; ++p) {
        const uint32_t sym = syms[p];
        const int bit = p * 6, wi = bit >> 5, sh = bit & 31;
        out_w_row[wi] |= sym << sh;
        if (sh > 26) out_w_row[(wi + 1 == n_words) ? 0 : (wi + 1)] |= sym >> (32 - sh);
    }
    if (out_q) {
        for (int p = 0; p < n_steps; ++p) {
            uint8_t q0 = 0, q1 = 0;
            ait3v2_decode_pair_row_c(out_w_row, p, R, &q0, &q1);
            out_q[2 * p + 0] = (float) q0 - AIT3V2_CENTRE;
            out_q[2 * p + 1] = (float) q1 - AIT3V2_CENTRE;
        }
    }
    free(dp_cur); free(dp_nxt); free(bt);
    return true;
}

// AIT35V2 seam-free 2-pass exact tail-biting Viterbi (V=2, k=7, L=22 -> 32768 states, IH4_ALT) for R in {256, 512}.
bool ggml_ait35v2_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q) {
    if (!x_rot || !out_w_row || (R != 256 && R != 512)) return false;
    enum { L = AIT35V2_L_BITS, KBITS = 7, O = L - KBITS, S = 1 << O };
    const int n_steps = R / 2;
    const int mid     = n_steps / 2;
    const int n_words = (R == 512) ? 56 : 28;
    const uint32_t p_step = AIT35V2_K_MULT << O;
    const float inv_u = (d_f32 > 0.0f) ? (1.0f / d_f32) : 0.0f;
    const float u2    = d_f32 * d_f32;

    float   * dp_cur = (float   *) malloc((size_t) S * sizeof(float));
    float   * dp_nxt = (float   *) malloc((size_t) S * sizeof(float));
    uint8_t * bt     = (uint8_t *) malloc((size_t) n_steps * (size_t) S);
    if (!dp_cur || !dp_nxt || !bt) {
        free(dp_cur); free(dp_nxt); free(bt);
        return false;
    }

    int anchor = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const int roll = (pass == 0) ? mid : 0;
        for (int step = 0; step < n_steps; ++step) {
            const int ri = (step + roll) & (n_steps - 1);
            const int p  = (n_steps - 1) - ri;
            const float tx0 = x_rot[2 * p + 0] * inv_u + AIT35V2_CENTRE;
            const float tx1 = x_rot[2 * p + 1] * inv_u + AIT35V2_CENTRE;
            const float w0  = col_w ? col_w[2 * p + 0] : 1.0f;
            const float w1  = col_w ? col_w[2 * p + 1] : 1.0f;
            uint8_t * btr   = bt + (size_t) ri * (size_t) S;
            for (int nxt = 0; nxt < S; ++nxt) {
                const int base = nxt >> KBITS;
                uint32_t prod = (uint32_t) nxt * AIT35V2_K_MULT;
                float best = 1e30f;
                int   bhi  = 0;
                for (int hi = 0; hi < 128; ++hi) {
                    const int prev = (hi << (O - KBITS)) | base;
                    const uint32_t d = prod - 15u * ((prod >> 4) & 0x0F0F0F0Fu);
                    prod += p_step;
                    const float q0 = (float) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
                    const float q1 = (float) (((d >> 8) & 0xFFu) + (d >> 24));
                    const float d0 = tx0 - q0;
                    const float d1 = tx1 - q1;
                    const float ec = (w0 * d0 * d0 + w1 * d1 * d1) * u2;
                    float m;
                    if (step == 0) {
                        m = (pass == 0 || prev == anchor) ? ec : 1e30f;
                    } else {
                        m = dp_cur[prev] + ec;
                    }
                    if (m < best) { best = m; bhi = hi; }
                }
                dp_nxt[nxt] = best;
                if (pass == 1 || ri < mid) btr[nxt] = (uint8_t) bhi;
            }
            float * tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }
        if (pass == 0) {
            int bs = 0; float bv = dp_cur[0];
            for (int s = 1; s < S; ++s) if (dp_cur[s] < bv) { bv = dp_cur[s]; bs = s; }
            int st = bs;
            for (int step = n_steps - 1; step >= 0; --step) {
                const int ri = (step + mid) & (n_steps - 1);
                const int hi = (int) bt[(size_t) ri * (size_t) S + (size_t) st];
                st = (hi << (O - KBITS)) | (st >> KBITS);
                if (ri == 0) break;
            }
            anchor = st;
        }
    }

    uint8_t syms[256];
    int st = anchor;
    for (int step = n_steps - 1; step >= 0; --step) {
        const int p = (n_steps - 1) - step;
        syms[p] = (uint8_t) (st & 127);
        const int hi = (int) bt[(size_t) step * (size_t) S + (size_t) st];
        st = (hi << (O - KBITS)) | (st >> KBITS);
    }
    memset(out_w_row, 0, (size_t) n_words * sizeof(uint32_t));
    for (int p = 0; p < n_steps; ++p) {
        const uint32_t sym = syms[p];
        const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
        out_w_row[wi] |= sym << sh;
        if (sh > 25) out_w_row[(wi + 1 == n_words) ? 0 : (wi + 1)] |= sym >> (32 - sh);
    }
    if (out_q) {
        for (int p = 0; p < n_steps; ++p) {
            uint8_t q0 = 0, q1 = 0;
            ait35v2_decode_pair_row_c(out_w_row, p, R, &q0, &q1);
            out_q[2 * p + 0] = (float) q0 - AIT35V2_CENTRE;
            out_q[2 * p + 1] = (float) q1 - AIT35V2_CENTRE;
        }
    }
    free(dp_cur); free(dp_nxt); free(bt);
    return true;
}

// AIT25V2 seam-free 2-pass exact tail-biting Viterbi (V=2, k=5, L=20 -> 32768 states, IH4_ALT) for R in {256, 512}.
bool ggml_ait25v2_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q) {
    if (!x_rot || !out_w_row || (R != 256 && R != 512)) return false;
    enum { L = AIT25V2_L_BITS, KBITS = 5, O = L - KBITS, S = 1 << O };
    const int n_steps = R / 2;
    const int mid     = n_steps / 2;
    const int n_words = (R == 512) ? 40 : 20;
    const uint32_t p_step = AIT25V2_K_MULT << O;
    const float inv_u = (d_f32 > 0.0f) ? (1.0f / d_f32) : 0.0f;
    const float u2    = d_f32 * d_f32;

    float   * dp_cur = (float   *) malloc((size_t) S * sizeof(float));
    float   * dp_nxt = (float   *) malloc((size_t) S * sizeof(float));
    uint8_t * bt     = (uint8_t *) malloc((size_t) n_steps * (size_t) S);
    if (!dp_cur || !dp_nxt || !bt) {
        free(dp_cur); free(dp_nxt); free(bt);
        return false;
    }

    int anchor = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const int roll = (pass == 0) ? mid : 0;
        for (int step = 0; step < n_steps; ++step) {
            const int ri = (step + roll) & (n_steps - 1);
            const int p  = (n_steps - 1) - ri;
            const float tx0 = x_rot[2 * p + 0] * inv_u + AIT25V2_CENTRE;
            const float tx1 = x_rot[2 * p + 1] * inv_u + AIT25V2_CENTRE;
            const float w0  = col_w ? col_w[2 * p + 0] : 1.0f;
            const float w1  = col_w ? col_w[2 * p + 1] : 1.0f;
            uint8_t * btr   = bt + (size_t) ri * (size_t) S;
            for (int nxt = 0; nxt < S; ++nxt) {
                const int base = nxt >> KBITS;
                uint32_t prod = (uint32_t) nxt * AIT25V2_K_MULT;
                float best = 1e30f;
                int   bhi  = 0;
                for (int hi = 0; hi < 32; ++hi) {
                    const int prev = (hi << (O - KBITS)) | base;
                    const uint32_t d = prod - 15u * ((prod >> 4) & 0x0F0F0F0Fu);
                    prod += p_step;
                    const float q0 = (float) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
                    const float q1 = (float) (((d >> 8) & 0xFFu) + (d >> 24));
                    const float d0 = tx0 - q0;
                    const float d1 = tx1 - q1;
                    const float ec = (w0 * d0 * d0 + w1 * d1 * d1) * u2;
                    float m;
                    if (step == 0) {
                        m = (pass == 0 || prev == anchor) ? ec : 1e30f;
                    } else {
                        m = dp_cur[prev] + ec;
                    }
                    if (m < best) { best = m; bhi = hi; }
                }
                dp_nxt[nxt] = best;
                if (pass == 1 || ri < mid) btr[nxt] = (uint8_t) bhi;
            }
            float * tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }
        if (pass == 0) {
            int bs = 0; float bv = dp_cur[0];
            for (int s = 1; s < S; ++s) if (dp_cur[s] < bv) { bv = dp_cur[s]; bs = s; }
            int st = bs;
            for (int step = n_steps - 1; step >= 0; --step) {
                const int ri = (step + mid) & (n_steps - 1);
                const int hi = (int) bt[(size_t) ri * (size_t) S + (size_t) st];
                st = (hi << (O - KBITS)) | (st >> KBITS);
                if (ri == 0) break;
            }
            anchor = st;
        }
    }

    uint8_t syms[256];
    int st = anchor;
    for (int step = n_steps - 1; step >= 0; --step) {
        const int p = (n_steps - 1) - step;
        syms[p] = (uint8_t) (st & 31);
        const int hi = (int) bt[(size_t) step * (size_t) S + (size_t) st];
        st = (hi << (O - KBITS)) | (st >> KBITS);
    }
    memset(out_w_row, 0, (size_t) n_words * sizeof(uint32_t));
    for (int p = 0; p < n_steps; ++p) {
        const uint32_t sym = syms[p];
        const int bit = p * 5, wi = bit >> 5, sh = bit & 31;
        out_w_row[wi] |= sym << sh;
        if (sh > 27) out_w_row[(wi + 1 == n_words) ? 0 : (wi + 1)] |= sym >> (32 - sh);
    }
    if (out_q) {
        for (int p = 0; p < n_steps; ++p) {
            uint8_t q0 = 0, q1 = 0;
            ait25v2_decode_pair_row_c(out_w_row, p, R, &q0, &q1);
            out_q[2 * p + 0] = (float) q0 - AIT25V2_CENTRE;
            out_q[2 * p + 1] = (float) q1 - AIT25V2_CENTRE;
        }
    }
    free(dp_cur); free(dp_nxt); free(bt);
    return true;
}

bool ggml_ait1v_t2b_encode_ring_rotated_cpu(
        const float * x_rot, int R, const float * col_w, float d_f32,
        uint32_t * out_w_row, float * out_q) {
    if (!x_rot || !out_w_row || (R != 256 && R != 512)) return false;
    const int n_steps = R / 4;
    const int n_words = (R == 512) ? 16 : 8;
    const int L       = AIT1V_T2B_L_BITS; // 18
    const int KBITS   = 4;
    const int O       = L - KBITS;    // 14
    const int S       = 1 << O;       // 16384
    const int mid     = n_steps / 2;

    if (fabsf(d_f32) < 1e-12f) {
        memset(out_w_row, 0, (size_t) n_words * sizeof(uint32_t));
        if (out_q) {
            for (int s = 0; s < n_steps; ++s) {
                int q[4];
                ait1v_t2b_decode_i32x4_c(0u, q);
                out_q[4 * s + 0] = (float) q[0] - AIT1V_T2B_CENTRE;
                out_q[4 * s + 1] = (float) q[1] - AIT1V_T2B_CENTRE;
                out_q[4 * s + 2] = (float) q[2] - AIT1V_T2B_CENTRE;
                out_q[4 * s + 3] = (float) q[3] - AIT1V_T2B_CENTRE;
            }
        }
        return true;
    }

    float * dp_cur = (float *) malloc((size_t) S * sizeof(float));
    float * dp_nxt = (float *) malloc((size_t) S * sizeof(float));
    uint8_t * bt   = (uint8_t *) malloc((size_t) n_steps * (size_t) S);
    if (!dp_cur || !dp_nxt || !bt) {
        free(dp_cur); free(dp_nxt); free(bt);
        return false;
    }

    const float inv_d = 1.0f / d_f32;
    int anchor = 0;

    // 2-pass exact tail-biting Viterbi (forward in step order 0..n_steps-1).
    // State s (14 bits) = bits [4*step .. 4*step+13].
    // Edge e = prev_state | (u << 14) = bits [4*step .. 4*step+17], next_state = (prev_state >> 4) | (u << 10).
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 0) {
            for (int s = 0; s < S; ++s) dp_cur[s] = 0.0f;
        } else {
            for (int s = 0; s < S; ++s) dp_cur[s] = (s == anchor) ? 0.0f : 1e30f;
        }
        for (int iter = 0; iter < n_steps; ++iter) {
            const int step = (pass == 0) ? ((iter + mid) & (n_steps - 1)) : iter;
            const float t0 = x_rot[4 * step + 0] * inv_d + AIT1V_T2B_CENTRE;
            const float t1 = x_rot[4 * step + 1] * inv_d + AIT1V_T2B_CENTRE;
            const float t2 = x_rot[4 * step + 2] * inv_d + AIT1V_T2B_CENTRE;
            const float t3 = x_rot[4 * step + 3] * inv_d + AIT1V_T2B_CENTRE;
            const float w0 = col_w ? col_w[4 * step + 0] : 1.0f;
            const float w1 = col_w ? col_w[4 * step + 1] : 1.0f;
            const float w2 = col_w ? col_w[4 * step + 2] : 1.0f;
            const float w3 = col_w ? col_w[4 * step + 3] : 1.0f;
            uint8_t * btr = bt + (size_t) step * (size_t) S;

            for (int nxt = 0; nxt < S; ++nxt) {
                const uint32_t u    = (uint32_t) (nxt >> 10); // top 4 bits of nxt
                const uint32_t hi10 = (uint32_t) (nxt & 0x3FFu);
                float best = 1e30f;
                int blo = 0;
                for (int lo = 0; lo < 16; ++lo) {
                    const uint32_t prev = (hi10 << 4) | (uint32_t) lo;
                    const float c0 = dp_cur[prev];
                    if (c0 >= 1e29f) continue;
                    const uint32_t edge = prev | (u << 14);
                    int q[4];
                    ait1v_t2b_decode_i32x4_c(edge, q);
                    const float e0 = (float) q[0] - t0;
                    const float e1 = (float) q[1] - t1;
                    const float e2 = (float) q[2] - t2;
                    const float e3 = (float) q[3] - t3;
                    const float m  = c0 + w0 * e0 * e0 + w1 * e1 * e1 + w2 * e2 * e2 + w3 * e3 * e3;
                    if (m < best) { best = m; blo = lo; }
                }
                dp_nxt[nxt] = best;
                if (pass == 1 || step >= mid || iter >= n_steps - mid) {
                    btr[nxt] = (uint8_t) blo;
                }
            }
            float * tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }
        if (pass == 0) {
            int bs = 0; float bv = dp_cur[0];
            for (int s = 1; s < S; ++s) if (dp_cur[s] < bv) { bv = dp_cur[s]; bs = s; }
            int st = bs;
            for (int iter = n_steps - 1; iter >= 0; --iter) {
                const int step = (iter + mid) & (n_steps - 1);
                const int lo = (int) bt[(size_t) step * (size_t) S + (size_t) st];
                st = ((st & 0x3FF) << 4) | lo;
                if (step == 0) break;
            }
            anchor = st;
        }
    }

    uint8_t syms[128];
    int st = anchor;
    for (int step = n_steps - 1; step >= 0; --step) {
        syms[step] = (uint8_t) (st >> 10);
        const int lo = (int) bt[(size_t) step * (size_t) S + (size_t) st];
        st = ((st & 0x3FF) << 4) | lo;
    }

    memset(out_w_row, 0, (size_t) n_words * sizeof(uint32_t));
    for (int step = 0; step < n_steps; ++step) {
        const uint32_t sym = syms[step];
        const int bit = (step * 4 + 14) % R;
        const int wi  = bit >> 5;
        const int sh  = bit & 31;
        out_w_row[wi] |= sym << sh;
        if (sh > 28) {
            out_w_row[(wi + 1 == n_words) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
    }
    if (out_q) {
        for (int step = 0; step < n_steps; ++step) {
            int q[4];
            ait1v_t2b_decode_i32x4_c(ait1v_t2b_ring_state_row_c(out_w_row, step, R), q);
            out_q[4 * step + 0] = (float) q[0] - AIT1V_T2B_CENTRE;
            out_q[4 * step + 1] = (float) q[1] - AIT1V_T2B_CENTRE;
            out_q[4 * step + 2] = (float) q[2] - AIT1V_T2B_CENTRE;
            out_q[4 * step + 3] = (float) q[3] - AIT1V_T2B_CENTRE;
        }
    }
    free(dp_cur); free(dp_nxt); free(bt);
    return true;
}

// =================================================================================================
// Slab & Chunk Reference Quantizers (ggml_quantize_chunk hooks)
// =================================================================================================

static float aitvl_refit_scale_f32(const float * q, const float * x, int64_t n, float fallback) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        num += (double) q[i] * (double) x[i];
        den += (double) q[i] * (double) q[i];
    }
    return (den > 1e-18 && num > 0.0) ? (float) (num / den) : fallback;
}

static uint16_t aitvl_refit_scale_f16(const float * q, const float * x, int64_t n, uint16_t fallback) {
    const float f = aitvl_refit_scale_f32(q, x, n, aitvl_f16_to_f32(fallback));
    const uint16_t h = aitvl_f32_to_f16(f);
    return (aitvl_f16_finite(h) && aitvl_f16_to_f32(h) > 0.0f) ? h : fallback;
}

static float aitvl_row_rms(const float * x, int64_t n) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    return (float) sqrt(ss / (double) n);
}

bool ggml_aitvl_quantize_slab_cpu(
        enum ggml_type type, const float * x, int64_t K, void * dst_slab, size_t nbytes) {
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!x || !dst_slab || sb == 0 || nbytes < sb) return false;
    uint8_t * slab = (uint8_t *) dst_slab;
    memset(slab, 0, sb);

    float * x_rot = (float *) malloc((size_t) K * sizeof(float));
    float * q_rot = (float *) malloc((size_t) K * sizeof(float));
    if (!x_rot || !q_rot) { free(x_rot); free(q_rot); return false; }

    bool ok = true;
    for (int r = 0; r < AITVL_SLAB_ROWS && ok; ++r) {
        const float * sr = x + (size_t) r * (size_t) K;
        for (int64_t b = 0; b < K / 256; ++b) {
            aitvl_rotate256(sr + b * 256, x_rot + b * 256);
        }

        if (type == GGML_TYPE_AIT2V) {
            const int64_t n_steps = K / 4;
            const size_t pay_b = (size_t) AITVL_SLAB_ROWS * (size_t) n_steps;
            uint32_t * tails = (uint32_t *) (slab + pay_b);
            uint16_t * d_row = (uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = 0; continue; }
            uint16_t dh = aitvl_f32_to_f16(rms * AIT2V_DEFAULT_UNIT);
            if (!aitvl_f16_finite(dh) || aitvl_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
            ok = ggml_ait2v_encode_row_rotated_cpu(x_rot, K, NULL, aitvl_f16_to_f32(dh), 64,
                                                    slab + (size_t) r * (size_t) n_steps, &tails[r], q_rot);
            d_row[r] = aitvl_refit_scale_f16(q_rot, x_rot, K, dh);
        } else if (type == GGML_TYPE_AIT25V) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_blk = (int) (K / R);
            const int n_words = (R == 512) ? 40 : 20;
            const int blk_w = n_words * AITVL_SLAB_ROWS;
            const int n_seg = ggml_ait25v_n_seg(K);
            uint32_t * W = (uint32_t *) slab;
            uint16_t * scales = (uint16_t *) (slab + (size_t) n_blk * (size_t) blk_w * 4u);
            uint32_t w_row[40];
            for (int seg = 0; seg < n_seg && ok; ++seg) {
                const int64_t k0 = (int64_t) seg * AIT25V_K_SEG;
                const int64_t k1 = (k0 + AIT25V_K_SEG < K) ? (k0 + AIT25V_K_SEG) : K;
                const float rms = aitvl_row_rms(x_rot + k0, k1 - k0);
                if (rms <= 1e-12f) { scales[(size_t) r * n_seg + seg] = 0; continue; }
                uint16_t dh = aitvl_f32_to_f16(rms * AIT25V_DEFAULT_UNIT);
                if (!aitvl_f16_finite(dh) || aitvl_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
                const float df = aitvl_f16_to_f32(dh);
                for (int blk = (int) (k0 / R); blk * R < k1 && ok; ++blk) {
                    ok = ggml_ait25v_encode_ring_rotated_cpu(x_rot + blk * R, R, NULL, df, w_row, q_rot + blk * R);
                    uint32_t * dst_b = W + (size_t) blk * (size_t) blk_w;
                    for (int w = 0; w < n_words; ++w) dst_b[w * AITVL_SLAB_ROWS + r] = w_row[w];
                }
                scales[(size_t) r * n_seg + seg] = aitvl_refit_scale_f16(q_rot + k0, x_rot + k0, k1 - k0, dh);
            }
        } else if (type == GGML_TYPE_AIT3V) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_blk = (int) (K / R);
            const int cw_words = R / 16, fw_words = R / 32;
            const int cw_bytes = AITVL_SLAB_ROWS * cw_words * 4;
            const int blk_b = (R / 256) * 1536;
            uint16_t * d_row = (uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = 0; continue; }
            uint16_t dh = aitvl_f32_to_f16(rms * AIT3V_DEFAULT_UNIT);
            if (!aitvl_f16_finite(dh) || aitvl_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
            const float df = aitvl_f16_to_f32(dh);
            for (int blk = 0; blk < n_blk && ok; ++blk) {
                uint8_t * bp = slab + (size_t) blk * (size_t) blk_b;
                uint32_t * cw = (uint32_t *) bp + (size_t) r * (size_t) cw_words;
                uint32_t * fw = (uint32_t *) (bp + cw_bytes) + (size_t) r * (size_t) fw_words;
                ok = ggml_ait3v_encode_ring_rotated_cpu(x_rot + blk * R, R, NULL, df, 64, cw, fw, q_rot + blk * R);
            }
            d_row[r] = aitvl_refit_scale_f16(q_rot, x_rot, K, dh);
        } else if (type == GGML_TYPE_AIT35V) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_blk = (int) (K / R);
            const int row_bytes = (R == 512) ? 224 : 112;
            const int blk_b = AITVL_SLAB_ROWS * row_bytes;
            float * d_row = (float *) (slab + (size_t) n_blk * (size_t) blk_b);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = 0.0f; continue; }
            const float df = rms * AIT35V_DEFAULT_UNIT;
            for (int blk = 0; blk < n_blk && ok; ++blk) {
                uint32_t * rw = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b + (size_t) r * (size_t) row_bytes);
                ok = ggml_ait35v_encode_ring_rotated_cpu(x_rot + blk * R, R, NULL, df, rw, q_rot + blk * R);
            }
            d_row[r] = aitvl_refit_scale_f32(q_rot, x_rot, K, df);
        } else if (type == GGML_TYPE_AIT175V) {
            const int n_blk = (int) (K / 256);
            const size_t pay_b = (size_t) n_blk * AIT175V_BLOCK_BYTES;
            uint32_t * tails = (uint32_t *) (slab + pay_b);
            uint16_t * d_row = (uint16_t *) (slab + pay_b + AITVL_SLAB_ROWS * 4u);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = 0; tails[r] = 0; continue; }
            uint16_t dh = aitvl_f32_to_f16(rms * AIT175V_DEFAULT_UNIT);
            if (!aitvl_f16_finite(dh) || aitvl_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
            ok = ggml_ait175v_encode_row_rotated_cpu(x_rot, K, NULL, aitvl_f16_to_f32(dh), 64, slab, r, &tails[r], q_rot);
            d_row[r] = aitvl_refit_scale_f16(q_rot, x_rot, K, dh);
        } else if (type == GGML_TYPE_AIT3V2) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_blk = (int) (K / R);
            const int n_words = (R == 512) ? 48 : 24;
            const int blk_b = AITVL_SLAB_ROWS * n_words * 4;
            uint16_t * d_row = (uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = 0; continue; }
            uint16_t dh = aitvl_f32_to_f16(rms * AIT3V2_DEFAULT_UNIT);
            if (!aitvl_f16_finite(dh) || aitvl_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
            const float df = aitvl_f16_to_f32(dh);
            uint32_t tmp_w[48];
            for (int blk = 0; blk < n_blk && ok; ++blk) {
                ok = ggml_ait3v2_encode_ring_rotated_cpu(x_rot + blk * R, R, NULL, df, tmp_w, q_rot + blk * R);
                if (ok) {
                    uint32_t * bw_soa = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                    for (int wi = 0; wi < n_words; ++wi) bw_soa[wi * AITVL_SLAB_ROWS + r] = tmp_w[wi];
                }
            }
            d_row[r] = aitvl_refit_scale_f16(q_rot, x_rot, K, dh);
        } else if (type == GGML_TYPE_AIT35V2) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_blk = (int) (K / R);
            const int n_words = (R == 512) ? 56 : 28;
            const int blk_b = AITVL_SLAB_ROWS * n_words * 4;
            float * d_row = (float *) (slab + (size_t) n_blk * (size_t) blk_b);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = 0.0f; continue; }
            const float df = rms * AIT35V2_DEFAULT_UNIT;
            uint32_t tmp_w[56];
            for (int blk = 0; blk < n_blk && ok; ++blk) {
                ok = ggml_ait35v2_encode_ring_rotated_cpu(x_rot + blk * R, R, NULL, df, tmp_w, q_rot + blk * R);
                if (ok) {
                    uint32_t * bw_soa = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                    for (int wi = 0; wi < n_words; ++wi) bw_soa[wi * AITVL_SLAB_ROWS + r] = tmp_w[wi];
                }
            }
            d_row[r] = aitvl_refit_scale_f32(q_rot, x_rot, K, df);
        } else if (type == GGML_TYPE_AIT25V2) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_blk = (int) (K / R);
            const int n_words = (R == 512) ? 40 : 20;
            const int blk_b = AITVL_SLAB_ROWS * n_words * 4;
            float * d_row = (float *) (slab + (size_t) n_blk * (size_t) blk_b);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = 0.0f; continue; }
            const float df = rms * AIT25V2_DEFAULT_UNIT;
            uint32_t tmp_w[40];
            for (int blk = 0; blk < n_blk && ok; ++blk) {
                ok = ggml_ait25v2_encode_ring_rotated_cpu(x_rot + blk * R, R, NULL, df, tmp_w, q_rot + blk * R);
                if (ok) {
                    uint32_t * bw_soa = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                    for (int wi = 0; wi < n_words; ++wi) bw_soa[wi * AITVL_SLAB_ROWS + r] = tmp_w[wi];
                }
            }
            d_row[r] = aitvl_refit_scale_f32(q_rot, x_rot, K, df);
        } else if (type == GGML_TYPE_AIT1V_T2B) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_blk = (int) (K / R);
            const int n_words = (R == 512) ? 16 : 8;
            const int blk_b = AITVL_SLAB_ROWS * n_words * 4;
            uint16_t * d_row = (uint16_t *) (slab + (size_t) n_blk * (size_t) blk_b);
            const float rms = aitvl_row_rms(x_rot, K);
            if (rms <= 1e-12f) { d_row[r] = aitvl_f32_to_f16(0.0f); continue; }
            uint16_t dh = aitvl_f32_to_f16(rms * AIT1V_T2B_DEFAULT_UNIT);
            if (!aitvl_f16_finite(dh) || aitvl_f16_to_f32(dh) <= 0.0f) dh = 0x0001u;
            const float df = aitvl_f16_to_f32(dh);
            uint32_t tmp_w[16];
            for (int blk = 0; blk < n_blk && ok; ++blk) {
                ok = ggml_ait1v_t2b_encode_ring_rotated_cpu(x_rot + blk * R, R, NULL, df, tmp_w, q_rot + blk * R);
                if (ok) {
                    uint32_t * bw_soa = (uint32_t *) (slab + (size_t) blk * (size_t) blk_b);
                    for (int wi = 0; wi < n_words; ++wi) bw_soa[wi * AITVL_SLAB_ROWS + r] = tmp_w[wi];
                }
            }
            d_row[r] = aitvl_refit_scale_f16(q_rot, x_rot, K, dh);
        } else {
            ok = false;
        }
    }

    free(x_rot); free(q_rot);
    return ok;
}

static size_t aitvl_quantize_chunk(enum ggml_type type, const float * src, void * dst, int64_t nrows, int64_t n_per_row) {
    const size_t sb = ggml_aitvl_slab_nbytes(type, n_per_row);
    if (!src || !dst || sb == 0 || nrows <= 0 || (nrows % AITVL_SLAB_ROWS) != 0) return 0;
    const int64_t n_slabs = nrows / AITVL_SLAB_ROWS;
    for (int64_t g = 0; g < n_slabs; ++g) {
        if (!ggml_aitvl_quantize_slab_cpu(
                type,
                src + (size_t) g * AITVL_SLAB_ROWS * (size_t) n_per_row,
                n_per_row,
                (uint8_t *) dst + (size_t) g * sb,
                sb)) {
            return 0;
        }
    }
    return (size_t) n_slabs * sb;
}

size_t quantize_ait2v (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT2V,  src, dst, nrows, n_per_row); }
size_t quantize_ait25v(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT25V, src, dst, nrows, n_per_row); }
size_t quantize_ait3v (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT3V,  src, dst, nrows, n_per_row); }
size_t quantize_ait35v (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT35V,  src, dst, nrows, n_per_row); }
size_t quantize_ait175v(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT175V, src, dst, nrows, n_per_row); }
size_t quantize_ait3v2 (const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT3V2,  src, dst, nrows, n_per_row); }
size_t quantize_ait35v2(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT35V2, src, dst, nrows, n_per_row); }
size_t quantize_ait25v2(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT25V2, src, dst, nrows, n_per_row); }
size_t quantize_ait1v_t2b(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) { (void) imatrix; return aitvl_quantize_chunk(GGML_TYPE_AIT1V_T2B, src, dst, nrows, n_per_row); }
