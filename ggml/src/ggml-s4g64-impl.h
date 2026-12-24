#pragma once

// S4G64: Signed INT4 tensor-core native weight format (group=64, D*H64 rotation, 16-row units, 4.250 bpw).
//
// Canonical 16 rows x 64 K unit geometry (544 bytes = 34 x 16 B = 17 x 32 B, 32-byte aligned):
//   [0  ..  31]  uint16_t d[16]    : IEEE-754 binary16 scale for row r = 0..15 in this K64 group.
//   [32 .. 543]  uint32_t q[4][32] : Packed signed INT4 two's complement weights in [-8, 7]
//                                    stored in exact IMMA.16864.S4 A-fragment order [a0][a1][a2][a3]:
//                                      plane = 2 * h + (r >> 3)  (h = kp >> 5 in {0, 1})
//                                      lane  = ((r & 7) << 2) | ((kp >> 3) & 3)
//                                      nib   = kp & 7            (bits [4*nib + 3 : 4*nib])
//                                    with intra-block K bijection pi:
//                                      kp = s4g64_pi(k_log) = (k_log & 32) | ((k_log & 15) << 1) | ((k_log & 16) >> 4).
//                                    This single byte layout directly feeds S4 (native), S8 (even/odd nibble unpack,
//                                    linear activations), and F16 (0x6400 magic-bias unpack, linear activations).
//
// Forward orthogonal transform R = (1 / 8) * H64 * diag(D):
//   - Applied identically to weights and activations: sign flip by D first, then normalized 64-pt FWHT.
//   - Inverse transform R^T = (1 / 8) * diag(D) * H64: normalized 64-pt FWHT first, then sign flip by D.
//   - Default seed=0 uses a flat-Walsh Bent Rademacher vector (0xb81d1d478421de84ULL; max|H64*d| = min|H64*d| = 8)
//     repeated per K64 block so -sm tensor K-splits require zero block-offset state. Nonzero seeds derive per-group
//     Rademacher words via SplitMix64(seed, g64).

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define S4G64_SPAN          64
#define S4G64_SLAB_ROWS     16
#define S4G64_SCALE_BYTES   32
#define S4G64_Q_BYTES       512
#define S4G64_UNIT_BYTES    544
#define S4G64_ROW_UNIT_B    34
#define S4G64_ROT_NORM      0.125f
#define S4G64_DEFAULT_D64   UINT64_C(0xb81d1d478421de84)

static inline size_t s4g64_slab_nbytes(int64_t K) {
    if (K <= 0 || (K % S4G64_SPAN) != 0) {
        return 0;
    }
    return (size_t) (K / S4G64_SPAN) * (size_t) S4G64_UNIT_BYTES;
}

static inline int s4g64_pi(int k_log) {
    return (k_log & 32) | ((k_log & 15) << 1) | ((k_log & 16) >> 4);
}

static inline int s4g64_pi_inv(int k_phys) {
    return (k_phys & 32) | ((k_phys & 1) << 4) | ((k_phys & 31) >> 1);
}

static inline void s4g64_pack_slot(int r, int k_log, int * out_plane, int * out_lane, int * out_nib) {
    const int kp = s4g64_pi(k_log);
    *out_plane = ((kp >> 5) << 1) | (r >> 3);
    *out_lane  = ((r & 7) << 2) | ((kp >> 3) & 3);
    *out_nib   = kp & 7;
}

static inline void s4g64_unpack_slot(int plane, int lane, int nib, int * out_r, int * out_k_log) {
    const int r_hi = plane & 1;
    const int h    = plane >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    *out_r     = (r_hi << 3) | g;
    *out_k_log = s4g64_pi_inv((h << 5) | (t << 3) | nib);
}

static inline int s4g64_sign_extend4(uint32_t nib) {
    const int v = (int) (nib & 0xFu);
    return (v & 8) ? (v - 16) : v;
}

static inline uint64_t s4g64_splitmix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static inline uint64_t s4g64_d64_bits(uint64_t seed, int64_t g64_global) {
    if (seed == 0u) {
        return S4G64_DEFAULT_D64;
    }
    return s4g64_splitmix64(seed ^ ((uint64_t) g64_global * UINT64_C(0x9e3779b97f4a7c15)));
}

static inline float s4g64_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            int e = -1;
            do {
                e++;
                mant <<= 1;
            } while ((mant & 0x400u) == 0u);
            u = sign | ((uint32_t) (127 - 15 - e) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t s4g64_fp32_to_fp16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) {
            return (uint16_t) (sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t) (sign | 0x7C00u);
    }
    const int32_t unbiased = (int32_t) exp - 127;
    if (unbiased > 15) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (unbiased >= -14) {
        const uint32_t h_exp  = (uint32_t) (unbiased + 15);
        const uint32_t h_mant = mant >> 13;
        const uint32_t rem    = mant & 0x1FFFu;
        uint16_t res = (uint16_t) (sign | (h_exp << 10) | h_mant);
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
            res = (uint16_t) (res + 1u);
        }
        return res;
    }
    if (unbiased >= -25) {
        const uint32_t full   = 0x800000u | mant;
        const int      shift  = -unbiased - 1; // 13..24
        const uint32_t h_mant = full >> shift;
        const uint32_t mask   = (UINT32_C(1) << shift) - 1u;
        const uint32_t half_b = UINT32_C(1) << (shift - 1);
        const uint32_t rem    = full & mask;
        uint16_t res = (uint16_t) (sign | h_mant);
        if (rem > half_b || (rem == half_b && (h_mant & 1u))) {
            res = (uint16_t) (res + 1u);
        }
        return res;
    }
    return (uint16_t) sign;
}

static inline uint16_t s4g64_fp32_to_fp16_finite_pos(float x) {
    if (!(x > 0.0f) || !isfinite(x)) {
        return 0u;
    }
    uint16_t h = s4g64_fp32_to_fp16(x);
    if ((h & 0x7FFFu) >= 0x7C00u) {
        return 0x7BFFu; // max finite positive IEEE FP16 (65504.0)
    }
    return h;
}

static inline void s4g64_fwht64_f32_inplace(float * x) {
    for (int h = 1; h < S4G64_SPAN; h <<= 1) {
        for (int i = 0; i < S4G64_SPAN; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
}

static inline void s4g64_fwht64_f64_inplace(double * x) {
    for (int h = 1; h < S4G64_SPAN; h <<= 1) {
        for (int i = 0; i < S4G64_SPAN; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const double a = x[j];
                const double b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
}

static inline void s4g64_rotate64_f32(const float * src, uint64_t d_bits, float * dst_rot) {
    bool all_zero = true;
    for (int i = 0; i < S4G64_SPAN; ++i) {
        const float v = src[i];
        if (v != 0.0f) {
            all_zero = false;
        }
        dst_rot[i] = ((d_bits >> i) & UINT64_C(1)) ? -v : v;
    }
    if (all_zero) {
        memset(dst_rot, 0, (size_t) S4G64_SPAN * sizeof(float));
        return;
    }
    s4g64_fwht64_f32_inplace(dst_rot);
    for (int i = 0; i < S4G64_SPAN; ++i) {
        dst_rot[i] *= S4G64_ROT_NORM;
    }
}

static inline void s4g64_unrotate64_f32(const float * src_rot, uint64_t d_bits, float * dst) {
    bool all_zero = true;
    for (int i = 0; i < S4G64_SPAN; ++i) {
        const float v = src_rot[i];
        if (v != 0.0f) {
            all_zero = false;
        }
        dst[i] = v;
    }
    if (all_zero) {
        memset(dst, 0, (size_t) S4G64_SPAN * sizeof(float));
        return;
    }
    s4g64_fwht64_f32_inplace(dst);
    for (int i = 0; i < S4G64_SPAN; ++i) {
        const float s = ((d_bits >> i) & UINT64_C(1)) ? -S4G64_ROT_NORM : S4G64_ROT_NORM;
        dst[i] *= s;
    }
}

static inline void s4g64_rotate64_f64(const float * src, uint64_t d_bits, double * dst_rot) {
    bool all_zero = true;
    for (int i = 0; i < S4G64_SPAN; ++i) {
        const double v = (double) src[i];
        if (v != 0.0) {
            all_zero = false;
        }
        dst_rot[i] = ((d_bits >> i) & UINT64_C(1)) ? -v : v;
    }
    if (all_zero) {
        memset(dst_rot, 0, (size_t) S4G64_SPAN * sizeof(double));
        return;
    }
    s4g64_fwht64_f64_inplace(dst_rot);
    for (int i = 0; i < S4G64_SPAN; ++i) {
        dst_rot[i] *= 0.125;
    }
}

static inline int8_t s4g64_round_clamp_s4(float v, bool allow_neg8) {
    const float q_min_f = allow_neg8 ? -8.0f : -7.0f;
    const float vc = v < q_min_f ? q_min_f : (v > 7.0f ? 7.0f : v);
    long q = lrintf(vc);
    const long q_min = allow_neg8 ? -8L : -7L;
    if (q >  7L)    q =  7L;
    if (q <  q_min) q = q_min;
    return (int8_t) q;
}

static inline int8_t s4g64_round_clamp_s8_sym(float v) {
    const float vc = v < -127.0f ? -127.0f : (v > 127.0f ? 127.0f : v);
    long q = lrintf(vc);
    if (q >  127L) q =  127L;
    if (q < -127L) q = -127L;
    return (int8_t) q;
}

// Quantize one rotated 64-weight group into stored IEEE FP16 scale + signed INT4 codes ([-8,7] or [-7,7]).
static inline void s4g64_quantize_group64(
        const float * w_rot,
        bool          allow_neg8,
        uint16_t *    out_dh,
        int8_t        out_q[S4G64_SPAN]) {
    float amax = 0.0f;
    for (int i = 0; i < S4G64_SPAN; ++i) {
        if (!isfinite(w_rot[i])) {
            *out_dh = 0u;
            memset(out_q, 0, S4G64_SPAN);
            return;
        }
        const float a = fabsf(w_rot[i]);
        if (a > amax) {
            amax = a;
        }
    }
    if (!(amax > 0.0f)) {
        *out_dh = 0u;
        memset(out_q, 0, S4G64_SPAN);
        return;
    }

    static const float clips[7] = { 1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f };
    double   best_sse = 1e300;
    uint16_t best_dh  = 0u;
    int8_t   best_q[S4G64_SPAN];
    memset(best_q, 0, sizeof(best_q));

    for (int c = 0; c < 7; ++c) {
        const float d0 = (amax * clips[c]) / 7.0f;
        const uint16_t dh_candidates[2] = {
            s4g64_fp32_to_fp16_finite_pos(d0),
            0u // filled below with LS refinement
        };
        float d_ref = d0;
        if (dh_candidates[0] != 0u) {
            const float inv0 = 1.0f / s4g64_fp16_to_fp32(dh_candidates[0]);
            double sum_wq = 0.0;
            double sum_qq = 0.0;
            for (int i = 0; i < S4G64_SPAN; ++i) {
                const int8_t q = s4g64_round_clamp_s4(w_rot[i] * inv0, allow_neg8);
                sum_wq += (double) w_rot[i] * (double) q;
                sum_qq += (double) q * (double) q;
            }
            if (sum_qq > 0.0 && sum_wq > 0.0) {
                d_ref = (float) (sum_wq / sum_qq);
            }
        }
        const uint16_t dh_ls = s4g64_fp32_to_fp16_finite_pos(d_ref);
        const uint16_t cands[2] = { dh_candidates[0], dh_ls };

        for (int k = 0; k < 2; ++k) {
            const uint16_t dh = cands[k];
            if (dh == 0u || (k == 1 && dh == cands[0])) {
                continue;
            }
            const float ds = s4g64_fp16_to_fp32(dh);
            if (!(ds > 0.0f)) {
                continue;
            }
            const float inv = 1.0f / ds;
            int8_t cand_q[S4G64_SPAN];
            double sse = 0.0;
            for (int i = 0; i < S4G64_SPAN; ++i) {
                const int8_t q = s4g64_round_clamp_s4(w_rot[i] * inv, allow_neg8);
                cand_q[i] = q;
                const double diff = (double) w_rot[i] - (double) ds * (double) q;
                sse += diff * diff;
            }
            if (sse < best_sse) {
                best_sse = sse;
                best_dh  = dh;
                memcpy(best_q, cand_q, sizeof(best_q));
            }
        }
    }

    if (best_dh == 0u) {
        const uint16_t dh = s4g64_fp32_to_fp16_finite_pos(amax / 7.0f);
        if (dh == 0u) {
            *out_dh = 0u;
            memset(out_q, 0, S4G64_SPAN);
            return;
        }
        const float ds = s4g64_fp16_to_fp32(dh);
        const float inv = 1.0f / ds;
        for (int i = 0; i < S4G64_SPAN; ++i) {
            best_q[i] = s4g64_round_clamp_s4(w_rot[i] * inv, allow_neg8);
        }
        best_dh = dh;
    }

    *out_dh = best_dh;
    memcpy(out_q, best_q, S4G64_SPAN);
}

// Pack 16 rows x 64 logical-K signed INT4 codes and 16 FP16 scales into one 544 B S4G64 unit.
static inline void s4g64_pack_unit(
        const uint16_t dh[S4G64_SLAB_ROWS],
        const int8_t   q_log[S4G64_SLAB_ROWS][S4G64_SPAN],
        void *         dst_unit) {
    uint16_t * d_out = (uint16_t *) dst_unit;
    uint32_t * q_out = (uint32_t *) ((uint8_t *) dst_unit + S4G64_SCALE_BYTES);
    memset(dst_unit, 0, S4G64_UNIT_BYTES);
    for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
        d_out[r] = dh[r];
        for (int k = 0; k < S4G64_SPAN; ++k) {
            int plane, lane, nib;
            s4g64_pack_slot(r, k, &plane, &lane, &nib);
            const uint32_t u4 = (uint32_t) q_log[r][k] & 0xFu;
            q_out[plane * 32 + lane] |= (u4 << (4 * nib));
        }
    }
}

static inline void s4g64_unpack_unit(
        const void * src_unit,
        uint16_t     dh[S4G64_SLAB_ROWS],
        int8_t       q_log[S4G64_SLAB_ROWS][S4G64_SPAN]) {
    const uint16_t * d_in = (const uint16_t *) src_unit;
    const uint32_t * q_in = (const uint32_t *) ((const uint8_t *) src_unit + S4G64_SCALE_BYTES);
    for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
        dh[r] = d_in[r];
    }
    for (int plane = 0; plane < 4; ++plane) {
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t word = q_in[plane * 32 + lane];
            for (int nib = 0; nib < 8; ++nib) {
                int r, k_log;
                s4g64_unpack_slot(plane, lane, nib, &r, &k_log);
                q_log[r][k_log] = (int8_t) s4g64_sign_extend4(word >> (4 * nib));
            }
        }
    }
}

static inline bool s4g64_quantize_slab_ex(
        const float * src,
        int64_t       K,
        void *        dst_slab,
        uint64_t      seed,
        int64_t       g64_offset,
        float         tensor_scale,
        bool          allow_neg8) {
    if (!src || !dst_slab || K <= 0 || (K % S4G64_SPAN) != 0 || !(tensor_scale > 0.0f) || !isfinite(tensor_scale)) {
        return false;
    }
    const int64_t nu    = K / S4G64_SPAN;
    const float   inv_t = 1.0f / tensor_scale;
    uint8_t *     dst8  = (uint8_t *) dst_slab;

    for (int64_t u = 0; u < nu; ++u) {
        const uint64_t d_bits = s4g64_d64_bits(seed, g64_offset + u);
        uint16_t dh[S4G64_SLAB_ROWS];
        int8_t   q_log[S4G64_SLAB_ROWS][S4G64_SPAN];
        float    w_in[S4G64_SPAN];
        float    w_rot[S4G64_SPAN];

        for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
            const float * rp = src + (size_t) r * (size_t) K + (size_t) u * S4G64_SPAN;
            if (tensor_scale == 1.0f) {
                s4g64_rotate64_f32(rp, d_bits, w_rot);
            } else {
                for (int i = 0; i < S4G64_SPAN; ++i) {
                    w_in[i] = rp[i] * inv_t;
                }
                s4g64_rotate64_f32(w_in, d_bits, w_rot);
            }
            s4g64_quantize_group64(w_rot, allow_neg8, &dh[r], q_log[r]);
        }
        s4g64_pack_unit(dh, (const int8_t (*)[S4G64_SPAN]) q_log, dst8 + (size_t) u * S4G64_UNIT_BYTES);
    }
    return true;
}

static inline bool s4g64_quantize_slab_f32(const float * src, int64_t K, void * dst_slab) {
    return s4g64_quantize_slab_ex(src, K, dst_slab, 0u, 0, 1.0f, true);
}

static inline bool s4g64_dequantize_slab_rotated_ex(
        const void * src_slab,
        int64_t      K,
        float *      dst_rot,
        float        tensor_scale) {
    if (!src_slab || !dst_rot || K <= 0 || (K % S4G64_SPAN) != 0 || !isfinite(tensor_scale)) {
        return false;
    }
    const int64_t   nu   = K / S4G64_SPAN;
    const uint8_t * u8   = (const uint8_t *) src_slab;

    for (int64_t u = 0; u < nu; ++u) {
        uint16_t dh[S4G64_SLAB_ROWS];
        int8_t   q_log[S4G64_SLAB_ROWS][S4G64_SPAN];
        s4g64_unpack_unit(u8 + (size_t) u * S4G64_UNIT_BYTES, dh, q_log);
        for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
            float * out = dst_rot + (size_t) r * (size_t) K + (size_t) u * S4G64_SPAN;
            if ((dh[r] & 0x7FFFu) == 0u) {
                memset(out, 0, (size_t) S4G64_SPAN * sizeof(float));
                continue;
            }
            const float d = s4g64_fp16_to_fp32(dh[r]) * tensor_scale;
            if (d == 0.0f) {
                memset(out, 0, (size_t) S4G64_SPAN * sizeof(float));
                continue;
            }
            for (int k = 0; k < S4G64_SPAN; ++k) {
                out[k] = d * (float) q_log[r][k];
            }
        }
    }
    return true;
}

static inline bool s4g64_dequantize_slab_f32_ex(
        const void * src_slab,
        int64_t      K,
        float *      dst_orig,
        uint64_t     seed,
        int64_t      g64_offset,
        float        tensor_scale) {
    if (!s4g64_dequantize_slab_rotated_ex(src_slab, K, dst_orig, tensor_scale)) {
        return false;
    }
    const int64_t   nu = K / S4G64_SPAN;
    const uint8_t * u8 = (const uint8_t *) src_slab;
    float           tmp[S4G64_SPAN];
    for (int64_t u = 0; u < nu; ++u) {
        const uint16_t * dh = (const uint16_t *) (u8 + (size_t) u * S4G64_UNIT_BYTES);
        const uint64_t d_bits = s4g64_d64_bits(seed, g64_offset + u);
        for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
            if ((dh[r] & 0x7FFFu) == 0u) {
                continue;
            }
            float * p = dst_orig + (size_t) r * (size_t) K + (size_t) u * S4G64_SPAN;
            s4g64_unrotate64_f32(p, d_bits, tmp);
            memcpy(p, tmp, sizeof(tmp));
        }
    }
    return true;
}

static inline bool s4g64_dequantize_slab_f32(const void * src_slab, int64_t K, float * dst_orig) {
    return s4g64_dequantize_slab_f32_ex(src_slab, K, dst_orig, 0u, 0, 1.0f);
}

static inline bool s4g64_rotate_vec_f32_ex(
        int64_t       K,
        const float * x,
        float *       x_rot,
        uint64_t      seed,
        int64_t       g64_offset) {
    if (!x || !x_rot || K <= 0 || (K % S4G64_SPAN) != 0) {
        return false;
    }
    const int64_t nu = K / S4G64_SPAN;
    for (int64_t u = 0; u < nu; ++u) {
        s4g64_rotate64_f32(x + (size_t) u * S4G64_SPAN, s4g64_d64_bits(seed, g64_offset + u), x_rot + (size_t) u * S4G64_SPAN);
    }
    return true;
}

// Quantize rotated activation vector x_rot[K] into A8 linear [-127, 127] + FP32 scale/64.
static inline bool s4g64_quantize_act_a8_rot(
        int64_t       K,
        const float * x_rot,
        int8_t *      out_q,
        float *       out_xs) {
    if (!x_rot || !out_q || !out_xs || K <= 0 || (K % S4G64_SPAN) != 0) {
        return false;
    }
    const int64_t nu = K / S4G64_SPAN;
    for (int64_t u = 0; u < nu; ++u) {
        const float * xr = x_rot + (size_t) u * S4G64_SPAN;
        int8_t *      oq = out_q + (size_t) u * S4G64_SPAN;
        float amax = 0.0f;
        bool bad = false;
        for (int i = 0; i < S4G64_SPAN; ++i) {
            if (!isfinite(xr[i])) {
                bad = true;
                break;
            }
            const float a = fabsf(xr[i]);
            if (a > amax) amax = a;
        }
        if (bad || !(amax > 0.0f)) {
            out_xs[u] = 0.0f;
            memset(oq, 0, S4G64_SPAN);
            continue;
        }
        const float d   = amax / 127.0f;
        const float inv = 127.0f / amax;
        out_xs[u] = d;
        for (int i = 0; i < S4G64_SPAN; ++i) {
            oq[i] = s4g64_round_clamp_s8_sym(xr[i] * inv);
        }
    }
    return true;
}

// Quantize rotated activation vector x_rot[K] into A4 Guard-A {1.00, 0.95, 0.90, 0.85} MSE-selected signed INT4
// packed in physical pi order (32 bytes / 8 uint32_t per K64 group) + FP32 (or FP16-rounded) scale.
static inline void s4g64_quantize_act_a4_group64_guard_a(
        const float * x_rot,
        bool          allow_neg8,
        bool          fp16_scale,
        float *       out_xs,
        int8_t        out_q_log[S4G64_SPAN]) {
    float amax = 0.0f;
    for (int i = 0; i < S4G64_SPAN; ++i) {
        if (!isfinite(x_rot[i])) {
            *out_xs = 0.0f;
            memset(out_q_log, 0, S4G64_SPAN);
            return;
        }
        const float a = fabsf(x_rot[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        *out_xs = 0.0f;
        memset(out_q_log, 0, S4G64_SPAN);
        return;
    }

    static const float alphas[4] = { 1.00f, 0.95f, 0.90f, 0.85f };
    double best_sse = 1e300;
    float  best_d   = amax / 7.0f;
    int8_t best_q[S4G64_SPAN];
    memset(best_q, 0, sizeof(best_q));

    for (int c = 0; c < 4; ++c) {
        float d = (amax * alphas[c]) / 7.0f;
        if (fp16_scale) {
            const uint16_t dh = s4g64_fp32_to_fp16_finite_pos(d);
            d = (dh != 0u) ? s4g64_fp16_to_fp32(dh) : 0.0f;
        }
        if (!(d > 0.0f)) {
            continue;
        }
        const float inv = 1.0f / d;
        int8_t cand_q[S4G64_SPAN];
        double sse = 0.0;
        for (int i = 0; i < S4G64_SPAN; ++i) {
            const int8_t q = s4g64_round_clamp_s4(x_rot[i] * inv, allow_neg8);
            cand_q[i] = q;
            const double diff = (double) x_rot[i] - (double) d * (double) q;
            sse += diff * diff;
        }
        if (sse < best_sse) {
            best_sse = sse;
            best_d   = d;
            memcpy(best_q, cand_q, sizeof(best_q));
        }
    }

    *out_xs = best_d;
    memcpy(out_q_log, best_q, S4G64_SPAN);
}

static inline void s4g64_pack_act_a4_group_pi(const int8_t q_log[S4G64_SPAN], uint32_t out_w[8]) {
    memset(out_w, 0, 8u * sizeof(uint32_t));
    for (int k_log = 0; k_log < S4G64_SPAN; ++k_log) {
        const int kp   = s4g64_pi(k_log);
        const int h    = kp >> 5;
        const int t    = (kp >> 3) & 3;
        const int nib  = kp & 7;
        const uint32_t u4 = (uint32_t) q_log[k_log] & 0xFu;
        out_w[h * 4 + t] |= (u4 << (4 * nib));
    }
}

// Exact CPU FP32 dot product of one 16-row S4G64 slab against rotated FP32 x_rot[K].
static inline bool s4g64_vec_dot_slab_rot_ex(
        int64_t       K,
        const void *  src_slab,
        const float * x_rot,
        float *       y16,
        float         tensor_scale) {
    if (!src_slab || !x_rot || !y16 || K <= 0 || (K % S4G64_SPAN) != 0 || !isfinite(tensor_scale)) {
        return false;
    }
    const int64_t   nu = K / S4G64_SPAN;
    const uint8_t * u8 = (const uint8_t *) src_slab;
    float acc[S4G64_SLAB_ROWS];
    for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (int64_t u = 0; u < nu; ++u) {
        uint16_t dh[S4G64_SLAB_ROWS];
        int8_t   q_log[S4G64_SLAB_ROWS][S4G64_SPAN];
        s4g64_unpack_unit(u8 + (size_t) u * S4G64_UNIT_BYTES, dh, q_log);
        const float * xu = x_rot + (size_t) u * S4G64_SPAN;
        for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
            if ((dh[r] & 0x7FFFu) == 0u) {
                continue;
            }
            const float d = s4g64_fp16_to_fp32(dh[r]);
            if (d == 0.0f) {
                continue;
            }
            float gacc = 0.0f;
            for (int k = 0; k < S4G64_SPAN; ++k) {
                gacc += (float) q_log[r][k] * xu[k];
            }
            acc[r] += d * gacc;
        }
    }

    for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
        y16[r] = (tensor_scale == 1.0f) ? acc[r] : (acc[r] * tensor_scale);
    }
    return true;
}

// Exact integer-group reference dot product (W4A8 / W4A4 quantized activations in logical K order):
// Computes sum_u (d_w[r] * xs[u]) * (sum_{k=0..63} wq[r][k] * xq[u][k]) -> FP32 (and optionally double).
static inline bool s4g64_vec_dot_slab_i32_ref(
        int64_t        K,
        const void *   src_slab,
        const int8_t * xq_log,
        const float *  xs,
        float *        y16_f32,
        double *       y16_f64,
        int32_t *      out_group_dots,
        float          tensor_scale) {
    if (!src_slab || !xq_log || !xs || K <= 0 || (K % S4G64_SPAN) != 0) {
        return false;
    }
    const int64_t   nu = K / S4G64_SPAN;
    const uint8_t * u8 = (const uint8_t *) src_slab;
    float  acc_f32[S4G64_SLAB_ROWS];
    double acc_f64[S4G64_SLAB_ROWS];
    for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
        acc_f32[r] = 0.0f;
        acc_f64[r] = 0.0;
    }

    for (int64_t u = 0; u < nu; ++u) {
        uint16_t dh[S4G64_SLAB_ROWS];
        int8_t   wq[S4G64_SLAB_ROWS][S4G64_SPAN];
        s4g64_unpack_unit(u8 + (size_t) u * S4G64_UNIT_BYTES, dh, wq);
        const int8_t * xg = xq_log + (size_t) u * S4G64_SPAN;
        const float    sx = xs[u];

        for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
            int32_t idot = 0;
            for (int k = 0; k < S4G64_SPAN; ++k) {
                idot += (int32_t) wq[r][k] * (int32_t) xg[k];
            }
            if (out_group_dots) {
                out_group_dots[u * S4G64_SLAB_ROWS + r] = idot;
            }
            if ((dh[r] & 0x7FFFu) == 0u || sx == 0.0f) {
                continue;
            }
            const float sw = s4g64_fp16_to_fp32(dh[r]);
            if (sw == 0.0f) {
                continue;
            }
            acc_f32[r] += (float) idot * (sw * sx);
            acc_f64[r] += (double) idot * ((double) sw * (double) sx);
        }
    }

    for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
        if (y16_f32) y16_f32[r] = (tensor_scale == 1.0f) ? acc_f32[r] : (acc_f32[r] * tensor_scale);
        if (y16_f64) y16_f64[r] = (tensor_scale == 1.0f) ? acc_f64[r] : (acc_f64[r] * (double) tensor_scale);
    }
    return true;
}

static inline bool s4g64_vec_dot_slab_f32_ex(
        int64_t       K,
        const void *  src_slab,
        const float * x,
        float *       x_rot_scratch,
        float *       y16,
        uint64_t      seed,
        int64_t       g64_offset,
        float         tensor_scale) {
    if (!x || !x_rot_scratch) {
        return false;
    }
    if (!s4g64_rotate_vec_f32_ex(K, x, x_rot_scratch, seed, g64_offset)) {
        return false;
    }
    return s4g64_vec_dot_slab_rot_ex(K, src_slab, x_rot_scratch, y16, tensor_scale);
}

static inline bool s4g64_validate_data(const void * data, size_t nbytes) {
    if ((nbytes % S4G64_UNIT_BYTES) != 0u) {
        return false;
    }
    if (nbytes > 0u && !data) {
        return false;
    }
    const size_t n_units = nbytes / S4G64_UNIT_BYTES;
    const uint8_t * u8   = (const uint8_t *) data;
    for (size_t u = 0; u < n_units; ++u) {
        const uint16_t * dh = (const uint16_t *) (u8 + u * S4G64_UNIT_BYTES);
        for (int r = 0; r < S4G64_SLAB_ROWS; ++r) {
            if ((dh[r] & 0x7FFFu) >= 0x7C00u) {
                return false;
            }
        }
    }
    return true;
}

#ifdef __cplusplus
}
#endif
