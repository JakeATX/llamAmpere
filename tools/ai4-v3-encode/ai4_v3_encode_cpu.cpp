#include "ai4_v3_encode.h"

#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "../../ggml/src/ggml-ai4.h"
#include "../../ggml/src/ggml-ai65nl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#define strcasecmp _stricmp
#else
#include <strings.h>
#endif
#include <vector>

ggml_type ai4_v3_parse_type(const char * name) {
    if (!name) return GGML_TYPE_COUNT;
    if (strcasecmp(name, "ait2_u2") == 0 || strcasecmp(name, "ait2u2") == 0)           return GGML_TYPE_AIT2_U2;
    if (strcasecmp(name, "ait2_u2_512") == 0 || strcasecmp(name, "ait2u2_512") == 0)   return GGML_TYPE_AIT2_U2_512;
    if (strcasecmp(name, "ait2_u") == 0 || strcasecmp(name, "ait2u") == 0)             return GGML_TYPE_AIT2_U;
    if (strcasecmp(name, "aif25_v3") == 0 || strcasecmp(name, "aif25_v3_ih3") == 0 ||
        strcasecmp(name, "aif25v3") == 0)                                             return GGML_TYPE_AIF25_V3;
    if (strcasecmp(name, "aif25_v3_128") == 0 || strcasecmp(name, "aif25_v3_ih3_128") == 0 ||
        strcasecmp(name, "aif25v3_128") == 0)                                         return GGML_TYPE_AIF25_V3_128;
    if (strcasecmp(name, "aif35_v3") == 0 || strcasecmp(name, "aif35_v3_ih4") == 0 ||
        strcasecmp(name, "aif35v3") == 0)                                             return GGML_TYPE_AIF35_V3;
    if (strcasecmp(name, "aif35_v3_128") == 0 || strcasecmp(name, "aif35_v3_ih4_128") == 0 ||
        strcasecmp(name, "aif35v3_128") == 0)                                         return GGML_TYPE_AIF35_V3_128;
    if (strcasecmp(name, "ait3_u2") == 0 || strcasecmp(name, "ait3u2") == 0)           return GGML_TYPE_AIT3_U2;
    if (strcasecmp(name, "ait3_u2_512") == 0 || strcasecmp(name, "ait3u2_512") == 0)   return GGML_TYPE_AIT3_U2_512;
    if (strcasecmp(name, "ait3_u") == 0 || strcasecmp(name, "ait3u") == 0)             return GGML_TYPE_AIT3_U;
    if (strcasecmp(name, "ait4_u2") == 0 || strcasecmp(name, "ait4u2") == 0)           return GGML_TYPE_AIT4_U2;
    if (strcasecmp(name, "ait4_u2_512") == 0 || strcasecmp(name, "ait4u2_512") == 0)   return GGML_TYPE_AIT4_U2_512;
    if (strcasecmp(name, "ait4_u") == 0 || strcasecmp(name, "ait4u") == 0)             return GGML_TYPE_AIT4_U;
    if (strcasecmp(name, "ait5_u") == 0 || strcasecmp(name, "ait5u") == 0)             return GGML_TYPE_AIT5_U;
    if (strcasecmp(name, "ai65nl") == 0 || strcasecmp(name, "ai6.5nl") == 0)          return GGML_TYPE_AI65NL;
    if (strcasecmp(name, "q8_0") == 0)                                                return GGML_TYPE_Q8_0;
    if (strcasecmp(name, "q6_k") == 0)                                                return GGML_TYPE_Q6_K;
    return GGML_TYPE_COUNT;
}

bool ai4_v3_is_aitk_type(ggml_type type) {
    return type == GGML_TYPE_AIT2_U2 || type == GGML_TYPE_AIT2_U2_512 || type == GGML_TYPE_AIT2_U ||
           type == GGML_TYPE_AIT3_U2 || type == GGML_TYPE_AIT3_U2_512 || type == GGML_TYPE_AIT3_U ||
           type == GGML_TYPE_AIT4_U2 || type == GGML_TYPE_AIT4_U2_512 || type == GGML_TYPE_AIT4_U ||
           type == GGML_TYPE_AIT5_U;
}

int ai4_v3_aitk_k(ggml_type type) {
    if (type == GGML_TYPE_AIT2_U2 || type == GGML_TYPE_AIT2_U2_512 || type == GGML_TYPE_AIT2_U) return 2;
    if (type == GGML_TYPE_AIT3_U2 || type == GGML_TYPE_AIT3_U2_512 || type == GGML_TYPE_AIT3_U) return 3;
    if (type == GGML_TYPE_AIT4_U2 || type == GGML_TYPE_AIT4_U2_512 || type == GGML_TYPE_AIT4_U) return 4;
    if (type == GGML_TYPE_AIT5_U) return 5;
    return 0;
}

int ai4_v3_aitk_units(ggml_type type) {
    if (type == GGML_TYPE_AIT2_U2     || type == GGML_TYPE_AIT3_U2     || type == GGML_TYPE_AIT4_U2)     return 5;
    if (type == GGML_TYPE_AIT2_U2_512 || type == GGML_TYPE_AIT3_U2_512 || type == GGML_TYPE_AIT4_U2_512) return 4;
    if (type == GGML_TYPE_AIT2_U || type == GGML_TYPE_AIT3_U || type == GGML_TYPE_AIT4_U || type == GGML_TYPE_AIT5_U) return 1;
    return 0;
}

uint32_t ai4_v3_aitk_mul(ggml_type type) {
    const int k = ai4_v3_aitk_k(type);
    if (k == 2) return 0xC3CCD12Du;
    if (k == 3) return 0x87D8D12Du;
    if (k == 4 || k == 5) return 0xAA73876Bu;
    return 0u;
}

bool ai4_v3_is_v3_type(ggml_type type) {
    return type == GGML_TYPE_AIF25_V3 ||
           type == GGML_TYPE_AIF25_V3_128 ||
           type == GGML_TYPE_AIF35_V3 ||
           type == GGML_TYPE_AIF35_V3_128 ||
           ai4_v3_is_aitk_type(type) ||
           type == GGML_TYPE_AI65NL;
}

int ai4_v3_rot_size(ggml_type type, int64_t K) {
    if (type == GGML_TYPE_AIF25_V3_128 || type == GGML_TYPE_AIF35_V3_128) return 128;
    if (type == GGML_TYPE_AIF25_V3     || type == GGML_TYPE_AIF35_V3)     return 256;
    return (K % 256 == 0) ? 256 : 128;
}

size_t ai4_v3_tensor_nbytes(ggml_type type, int64_t M, int64_t K) {
    if (M <= 0 || K <= 0) return 0;
    if (ai4_v3_is_v3_type(type)) {
        if (M % 16 != 0) return 0;
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        return (sb == 0) ? 0 : (size_t) (M / 16) * sb;
    }
    const int64_t bs = ggml_blck_size(type);
    if (bs <= 0 || (K % bs) != 0) return 0;
    return (size_t) M * ggml_row_size(type, K);
}

void ai4_v3_rotate_matrix_cpu(const float * W, float * Y, int64_t M, int64_t K, int rb, const float * pis_inv) {
    const float norm = ai4_rot_norm(rb);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W + (size_t) r * (size_t) K;
        float *       yr = Y + (size_t) r * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) {
                float v = wr[b + j];
                if (pis_inv) v *= pis_inv[b + j];
                yr[b + j] = ai4_sign_neg(j) ? -v : v;
            }
            ai4_fwht_n(yr + b, rb);
            for (int j = 0; j < rb; ++j) {
                yr[b + j] *= norm;
            }
        }
    }
}

void ai4_v3_unrotate_matrix_cpu(const float * Y, float * W, int64_t M, int64_t K, int rb) {
    const float norm = ai4_rot_norm(rb);
    for (int64_t r = 0; r < M; ++r) {
        const float * yr = Y + (size_t) r * (size_t) K;
        float *       wr = W + (size_t) r * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            memcpy(wr + b, yr + b, (size_t) rb * sizeof(float));
            ai4_fwht_n(wr + b, rb);
            for (int j = 0; j < rb; ++j) {
                wr[b + j] *= ai4_sign_neg(j) ? -norm : norm;
            }
        }
    }
}

bool ai4_v3_compute_pis(
        const float * W, int64_t M, int64_t K,
        const float * h_I_diag, const float * h_O_diag,
        float * pis_out) {
    if (!W || !pis_out || M <= 0 || K <= 0 || (K % 128) != 0) {
        return false;
    }
    const int rb = (K % 256 == 0) ? 256 : 128;
    std::vector<double> A((size_t) K, 0.0);
    for (int64_t r = 0; r < M; ++r) {
        const double ho = h_O_diag ? std::max(0.0, (double) h_O_diag[r]) : 1.0;
        const float * wr = W + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            const double wv = (double) wr[c];
            A[(size_t) c] += ho * wv * wv;
        }
    }
    double mean_A = 0.0;
    for (int64_t c = 0; c < K; ++c) mean_A += A[(size_t) c];
    mean_A /= (double) K;
    const double inv_mean_A = (mean_A > 1e-30) ? (1.0 / mean_A) : 1.0;

    double mean_h = 0.0;
    if (h_I_diag) {
        for (int64_t c = 0; c < K; ++c) mean_h += std::max(0.0, (double) h_I_diag[c]);
        mean_h /= (double) K;
    } else {
        mean_h = 1.0;
    }
    const double inv_mean_h = (mean_h > 1e-30) ? (1.0 / mean_h) : 1.0;
    const double eps = 1e-6;

    for (int64_t c = 0; c < K; ++c) {
        const double a_norm  = A[(size_t) c] * inv_mean_A;
        const double hi_norm = h_I_diag ? (std::max(0.0, (double) h_I_diag[c]) * inv_mean_h) : 1.0;
        const double ratio   = (a_norm + 1e-18) / (hi_norm + eps);
        double s = std::pow(ratio, 0.25);
        if (s < 0.1)  s = 0.1;
        if (s > 10.0) s = 10.0;
        pis_out[c] = (float) s;
    }
    for (int64_t b = 0; b < K; b += rb) {
        double log_sum = 0.0;
        for (int j = 0; j < rb; ++j) log_sum += std::log((double) pis_out[b + j]);
        const double inv_gmean = std::exp(-log_sum / (double) rb);
        for (int j = 0; j < rb; ++j) {
            double v = (double) pis_out[b + j] * inv_gmean;
            if (v < 0.1)  v = 0.1;
            if (v > 10.0) v = 10.0;
            pis_out[b + j] = (float) v;
        }
    }
    return true;
}

static void fwht_f64_inplace(double * a, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const double u = a[i + j];
                const double v = a[i + j + h];
                a[i + j]     = u + v;
                a[i + j + h] = u - v;
            }
        }
    }
}

static inline int aif25_pair_to_colpair_cpu(int p) {
    const int t  = p >> 4;
    const int kg = (p >> 2) & 3;
    const int h  = (p >> 1) & 1;
    const int q  = p & 1;
    return kg * 16 + h * 8 + t * 2 + q;
}

// Solve S * X = B in-place (S is n x n SPD, B is n x m) via FP64 Cholesky (LL^T).
static bool cholesky_solve_spd_f64(const std::vector<double> & S, int64_t n, std::vector<double> & B, int64_t m) {
    std::vector<double> L((size_t) n * (size_t) n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            double sum = S[(size_t) i * (size_t) n + (size_t) j];
            for (int64_t k = 0; k < j; ++k) {
                sum -= L[(size_t) i * (size_t) n + (size_t) k] * L[(size_t) j * (size_t) n + (size_t) k];
            }
            if (i == j) {
                if (!(sum > 0.0)) return false;
                L[(size_t) i * (size_t) n + (size_t) j] = std::sqrt(sum);
            } else {
                L[(size_t) i * (size_t) n + (size_t) j] = sum / L[(size_t) j * (size_t) n + (size_t) j];
            }
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        const double inv_lii = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int64_t col = 0; col < m; ++col) {
            double s = B[(size_t) i * (size_t) m + (size_t) col];
            for (int64_t k = 0; k < i; ++k) {
                s -= L[(size_t) i * (size_t) n + (size_t) k] * B[(size_t) k * (size_t) m + (size_t) col];
            }
            B[(size_t) i * (size_t) m + (size_t) col] = s * inv_lii;
        }
    }
    for (int64_t i = n - 1; i >= 0; --i) {
        const double inv_lii = 1.0 / L[(size_t) i * (size_t) n + (size_t) i];
        for (int64_t col = 0; col < m; ++col) {
            double s = B[(size_t) i * (size_t) m + (size_t) col];
            for (int64_t k = i + 1; k < n; ++k) {
                s -= L[(size_t) k * (size_t) n + (size_t) i] * B[(size_t) k * (size_t) m + (size_t) col];
            }
            B[(size_t) i * (size_t) m + (size_t) col] = s * inv_lii;
        }
    }
    return true;
}

static double max_eig_spd_128(const double * S) {
    double v[128], w[128];
    const double init = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] = init;
    double lam = 1e-12;
    for (int it = 0; it < 25; ++it) {
        double nrm = 0.0;
        for (int i = 0; i < 128; ++i) {
            double s = 0.0;
            const double * Si = S + (size_t) i * 128u;
            for (int j = 0; j < 128; ++j) s += Si[j] * v[j];
            w[i] = s;
            nrm += s * s;
        }
        lam = std::sqrt(nrm);
        if (lam < 1e-30) break;
        const double inv = 1.0 / lam;
        for (int i = 0; i < 128; ++i) v[i] = w[i] * inv;
    }
    return std::max(lam, 1e-12);
}

// Compute exact intra-128 block reverse Cholesky G_sub (for bw = 16 or 32) on 128x128 SPD Schur complement S_ch,
// permuted into Viterbi step order if perm != nullptr. Returns theoretical intra-128 gain in dB: 10*log10(tr(S)/sum tr(S_b)).
static double build_intra128_subblock_g(
        const double * S_ch, const int * perm, int bw, double lam_fallback, float * G_out) {
    std::vector<double> A(128u * 128u);
    double tr_orig = 0.0;
    for (int i = 0; i < 128; ++i) {
        const int ci = perm ? perm[i] : i;
        for (int j = 0; j < 128; ++j) {
            const int cj = perm ? perm[j] : j;
            A[(size_t) i * 128u + (size_t) j] = 0.5 * (S_ch[(size_t) ci * 128u + (size_t) cj] +
                                                       S_ch[(size_t) cj * 128u + (size_t) ci]);
        }
        tr_orig += A[(size_t) i * 128u + (size_t) i];
    }

    const int B = 128 / bw;
    std::vector<double> G(128u * 128u, 0.0);
    for (int i = 0; i < 128; ++i) G[(size_t) i * 128u + (size_t) i] = 1.0;

    std::vector<double> Sk((size_t) bw * (size_t) bw);
    double tr_schur = 0.0;
    for (int bk = B - 1; bk >= 0; --bk) {
        const int k0 = bk * bw;
        for (int r = 0; r < bw; ++r) {
            tr_schur += std::max(1e-18, A[(size_t) (k0 + r) * 128u + (size_t) (k0 + r)]);
            for (int c = 0; c < bw; ++c) {
                Sk[(size_t) r * (size_t) bw + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * 128u + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * 128u + (size_t) (k0 + r)]);
            }
        }
        if (k0 == 0) break;
        std::vector<double> RHS((size_t) bw * (size_t) k0);
        for (int r = 0; r < bw; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   A.data() + (size_t) (k0 + r) * 128u,
                   (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_spd_f64(Sk, bw, RHS, k0)) {
            for (int r = 0; r < bw; ++r) Sk[(size_t) r * (size_t) bw + (size_t) r] += lam_fallback;
            if (!cholesky_solve_spd_f64(Sk, bw, RHS, k0)) {
                std::fill(RHS.begin(), RHS.end(), 0.0);
            }
        }
        for (int i = 0; i < k0; ++i) {
            for (int r = 0; r < bw; ++r) {
                G[(size_t) i * 128u + (size_t) (k0 + r)] = RHS[(size_t) r * (size_t) k0 + (size_t) i];
            }
        }
        for (int i = 0; i < k0; ++i) {
            for (int r = 0; r < bw; ++r) {
                const double gir = G[(size_t) i * 128u + (size_t) (k0 + r)];
                for (int j = i; j < k0; ++j) {
                    A[(size_t) i * 128u + (size_t) j] -= gir * A[(size_t) (k0 + r) * 128u + (size_t) j];
                }
            }
        }
        for (int i = 0; i < k0; ++i) {
            for (int j = i + 1; j < k0; ++j) {
                A[(size_t) j * 128u + (size_t) i] = A[(size_t) i * 128u + (size_t) j];
            }
        }
    }
    for (size_t idx = 0; idx < 128u * 128u; ++idx) G_out[idx] = (float) G[idx];
    return (tr_schur > 1e-30 && tr_orig > 0.0) ? (10.0 * std::log10(tr_orig / tr_schur)) : 0.0;
}

// Exact 2x2 block reverse Cholesky on 128x128 SPD Sk_f64 for AI65NL intra-128 pairwise LDLQ:
//   Sk = G_pair2 * S_2x2 * G_pair2^T, where G_pair2 is upper-block-triangular with 2x2 identity on diag.
//   Forward pass (p = 0..63): after quantizing pair p = (2p, 2p+1), propagate error to c >= 2p+2 via G_pair2!
static void build_intra128_pair2_g(
        const double * Sk_f64, double lam_fallback, float * G_out, float * D_out) {
    std::vector<double> A(128u * 128u);
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            A[(size_t) i * 128u + (size_t) j] =
                0.5 * (Sk_f64[(size_t) i * 128u + (size_t) j] + Sk_f64[(size_t) j * 128u + (size_t) i]);
        }
    }
    std::vector<double> G(128u * 128u, 0.0);
    for (int i = 0; i < 128; ++i) G[(size_t) i * 128u + (size_t) i] = 1.0;

    for (int p = 63; p >= 0; --p) {
        const int k0 = 2 * p;
        double a00 = std::max(1e-18, A[(size_t) (k0 + 0) * 128u + (size_t) (k0 + 0)]);
        double a01 = A[(size_t) (k0 + 0) * 128u + (size_t) (k0 + 1)];
        double a11 = std::max(1e-18, A[(size_t) (k0 + 1) * 128u + (size_t) (k0 + 1)]);
        double det = a00 * a11 - a01 * a01;
        if (det <= 1e-18 * a00 * a11) {
            a00 += lam_fallback;
            a11 += lam_fallback;
            det = std::max(1e-30, a00 * a11 - a01 * a01);
        }
        D_out[k0 + 0] = (float) a00;
        D_out[k0 + 1] = (float) a11;
        if (k0 == 0) break;

        const double inv_det = 1.0 / det;
        const double s00 =  a11 * inv_det;
        const double s01 = -a01 * inv_det;
        const double s11 =  a00 * inv_det;

        for (int i = 0; i < k0; ++i) {
            const double b0 = A[(size_t) i * 128u + (size_t) (k0 + 0)];
            const double b1 = A[(size_t) i * 128u + (size_t) (k0 + 1)];
            G[(size_t) i * 128u + (size_t) (k0 + 0)] = b0 * s00 + b1 * s01;
            G[(size_t) i * 128u + (size_t) (k0 + 1)] = b0 * s01 + b1 * s11;
        }
        for (int i = 0; i < k0; ++i) {
            const double g0 = G[(size_t) i * 128u + (size_t) (k0 + 0)];
            const double g1 = G[(size_t) i * 128u + (size_t) (k0 + 1)];
            const double * r0 = A.data() + (size_t) (k0 + 0) * 128u;
            const double * r1 = A.data() + (size_t) (k0 + 1) * 128u;
            double * Ai = A.data() + (size_t) i * 128u;
            for (int j = i; j < k0; ++j) {
                Ai[j] -= g0 * r0[j] + g1 * r1[j];
            }
        }
        for (int i = 0; i < k0; ++i) {
            for (int j = i + 1; j < k0; ++j) {
                A[(size_t) j * 128u + (size_t) i] = A[(size_t) i * 128u + (size_t) j];
            }
        }
    }
    for (size_t idx = 0; idx < 128u * 128u; ++idx) G_out[idx] = (float) G[idx];
}

static double compute_diag_max_over_med_f64(const double * diag, int64_t K) {
    if (!diag || K <= 0) return 1.0;
    std::vector<double> pos;
    pos.reserve((size_t) K);
    double mx = 0.0;
    for (int64_t i = 0; i < K; ++i) {
        const double v = diag[i];
        if (std::isfinite(v) && v > 0.0) {
            pos.push_back(v);
            if (v > mx) mx = v;
        }
    }
    if (pos.empty()) return 1.0;
    std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end());
    const double med = pos[pos.size() / 2];
    return (med > 1e-30) ? (mx / med) : 1.0;
}

bool ai4_v3_plan_prefers_aitk_blk8(const ai4_v3_hess_plan * plan, const ai4_v3_encode_opts & opts) {
    if (!plan || !plan->for_aitk || plan->G_sub8.empty()) return false;
    if (opts.ldlq_mode == AI4_V3_LDLQ_BLK8) return true;
    if (opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8) {
        if (plan->h_diag_max_over_med > 500.0) return true;
        for (float g8 : plan->intra_gain_blk8_db) {
            if (g8 > 1.5f) return true;
        }
    }
    return false;
}

// Helper: populate per-chunk S_ch, S_lam_max, intra_gain_db, G_sub8/16/32 (+ G_pair2/D_pair2 for AI65NL) from S_ch_f64.
void ai4_v3_finalize_chunk_schur_cpu(
        int64_t bk, const double * Sk_f64, double lam_fallback,
        ai4_v3_hess_plan & plan) {
    int perm128[128];
    const int * use_perm = nullptr;
    if (plan.for_aif25) {
        for (int p = 0; p < 64; ++p) {
            const int cp = aif25_pair_to_colpair_cpu(p);
            perm128[2 * p + 0] = 2 * cp + 0;
            perm128[2 * p + 1] = 2 * cp + 1;
        }
        use_perm = perm128;
    }
    float * s_dst = plan.S_ch.data() + (size_t) bk * 128u * 128u;
    for (size_t i = 0; i < 128u * 128u; ++i) s_dst[i] = (float) Sk_f64[i];
    plan.S_lam_max[(size_t) bk] = (float) max_eig_spd_128(Sk_f64);
    const double g16 = build_intra128_subblock_g(
        Sk_f64, use_perm, 16, lam_fallback, plan.G_sub16.data() + (size_t) bk * 128u * 128u);
    (void) build_intra128_subblock_g(
        Sk_f64, use_perm, 32, lam_fallback, plan.G_sub32.data() + (size_t) bk * 128u * 128u);
    plan.intra_gain_db[(size_t) bk] = (float) g16;
    if (plan.for_aitk && !plan.G_sub8.empty()) {
        const double g8 = build_intra128_subblock_g(
            Sk_f64, nullptr, 8, lam_fallback, plan.G_sub8.data() + (size_t) bk * 128u * 128u);
        if ((size_t) bk < plan.intra_gain_blk8_db.size()) {
            plan.intra_gain_blk8_db[(size_t) bk] = (float) g8;
        }
    }
    if (plan.for_ai65nl && !plan.G_pair2.empty() && !plan.D_pair2.empty()) {
        build_intra128_pair2_g(
            Sk_f64, lam_fallback,
            plan.G_pair2.data() + (size_t) bk * 128u * 128u,
            plan.D_pair2.data() + (size_t) bk * 128u);
    }
}

bool ai4_v3_build_hess_plan_diag_fp64(
        const double * h_I_diag, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out) {
    if (!h_I_diag || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0 || (K % 128) != 0) {
        return false;
    }
    plan_out = ai4_v3_hess_plan{};
    plan_out.K = K;
    plan_out.rb = rb;
    plan_out.blk_w = 128;
    plan_out.damp_used = damp;
    plan_out.is_diag_only = true;
    plan_out.for_aif25 = ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type);
    plan_out.for_aitk = ai4_v3_is_aitk_type(type);
    plan_out.for_ai65nl = (type == GGML_TYPE_AI65NL);
    {
        std::vector<double> d_eff((size_t) K);
        for (int64_t i = 0; i < K; ++i) {
            const double p = pis ? (double) pis[i] : 1.0;
            d_eff[(size_t) i] = p * p * std::max(0.0, h_I_diag[i]);
        }
        plan_out.h_diag_max_over_med = compute_diag_max_over_med_f64(d_eff.data(), K);
    }

    const int64_t nch = K / 128;
    const int64_t nblk = K / rb;
    plan_out.S_ch.resize((size_t) nch * 128u * 128u);
    plan_out.S_lam_max.resize((size_t) nch);
    plan_out.intra_gain_db.resize((size_t) nch);
    plan_out.G_sub16.resize((size_t) nch * 128u * 128u);
    plan_out.G_sub32.resize((size_t) nch * 128u * 128u);
    if (plan_out.for_aitk) {
        plan_out.G_sub8.resize((size_t) nch * 128u * 128u);
        plan_out.intra_gain_blk8_db.resize((size_t) nch, 0.0f);
    }
    if (plan_out.for_ai65nl) {
        plan_out.G_pair2.resize((size_t) nch * 128u * 128u);
        plan_out.D_pair2.resize((size_t) nch * 128u);
    }
    plan_out.H_rot_blk.resize((size_t) nblk * (size_t) rb * (size_t) rb);
    if (rb == 256) {
        plan_out.G01_diag.resize((size_t) nblk * 128u * 128u);
    }

    // Global mean diag for safe relative trace damping (prevents quiet blocks from under-damping)
    double global_mean = 0.0;
    std::vector<double> h_sc((size_t) K);
    for (int64_t c = 0; c < K; ++c) {
        const double p = pis ? (double) pis[c] : 1.0;
        h_sc[(size_t) c] = std::max(0.0, h_I_diag[c]) * p * p;
        global_mean += h_sc[(size_t) c];
    }
    global_mean /= (double) K;

    std::vector<double> fh((size_t) rb);
    std::vector<double> A((size_t) rb * (size_t) rb);
    for (int64_t b = 0; b < nblk; ++b) {
        for (int j = 0; j < rb; ++j) fh[(size_t) j] = h_sc[(size_t) b * (size_t) rb + (size_t) j];
        fwht_f64_inplace(fh.data(), rb);
        const double inv_rb = 1.0 / (double) rb;
        for (int j = 0; j < rb; ++j) fh[(size_t) j] *= inv_rb;

        float * hdst = plan_out.H_rot_blk.data() + (size_t) b * (size_t) rb * (size_t) rb;
        for (int i = 0; i < rb; ++i) {
            for (int j = 0; j < rb; ++j) {
                const double v = fh[(size_t) (i ^ j)];
                A[(size_t) i * (size_t) rb + (size_t) j] = v;
                hdst[(size_t) i * (size_t) rb + (size_t) j] = (float) v;
            }
        }
        const double block_mean = fh[0];
        const double lam = std::max(1e-12, damp * std::max(block_mean, 0.01 * global_mean));
        for (int i = 0; i < rb; ++i) A[(size_t) i * (size_t) rb + (size_t) i] += lam;

        if (rb == 128) {
            ai4_v3_finalize_chunk_schur_cpu(b, A.data(), lam, plan_out);
        } else {
            // Exact 2-block (128 + 128) reverse Cholesky inside this 256-block
            std::vector<double> S1(128u * 128u), RHS(128u * 128u);
            for (int r = 0; r < 128; ++r) {
                for (int c = 0; c < 128; ++c) {
                    S1[(size_t) r * 128u + (size_t) c]  = A[(size_t) (128 + r) * 256u + (size_t) (128 + c)];
                    RHS[(size_t) r * 128u + (size_t) c] = A[(size_t) (128 + r) * 256u + (size_t) c];
                }
            }
            if (!cholesky_solve_spd_f64(S1, 128, RHS, 128)) {
                for (int r = 0; r < 128; ++r) S1[(size_t) r * 128u + (size_t) r] += lam;
                if (!cholesky_solve_spd_f64(S1, 128, RHS, 128)) return false;
            }
            float * g01 = plan_out.G01_diag.data() + (size_t) b * 128u * 128u;
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) {
                    g01[(size_t) i * 128u + (size_t) j] = (float) RHS[(size_t) j * 128u + (size_t) i];
                }
            }
            std::vector<double> S0(128u * 128u);
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) {
                    double s = A[(size_t) i * 256u + (size_t) j];
                    for (int k = 0; k < 128; ++k) {
                        s -= (double) g01[(size_t) i * 128u + (size_t) k] * A[(size_t) (128 + k) * 256u + (size_t) j];
                    }
                    S0[(size_t) i * 128u + (size_t) j] = s;
                }
            }
            for (int i = 0; i < 128; ++i) {
                for (int j = i + 1; j < 128; ++j) {
                    const double m = 0.5 * (S0[(size_t) i * 128u + (size_t) j] + S0[(size_t) j * 128u + (size_t) i]);
                    S0[(size_t) i * 128u + (size_t) j] = S0[(size_t) j * 128u + (size_t) i] = m;
                }
            }
            ai4_v3_finalize_chunk_schur_cpu(b * 2 + 0, S0.data(), lam, plan_out);
            ai4_v3_finalize_chunk_schur_cpu(b * 2 + 1, S1.data(), lam, plan_out);
        }
    }
    return true;
}

bool ai4_v3_build_hess_plan_fp64(
        const double * H_orig, int64_t K, int rb, ggml_type type, double damp,
        const float * pis, ai4_v3_hess_plan & plan_out) {
    if (!H_orig || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0 || (K % 128) != 0) {
        return false;
    }
    const double norm = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));

    // Step 1: Copy H_orig (symmetrized) with optional pis scaling & compute pre-rotation H_diag anisotropy
    std::vector<double> A((size_t) K * (size_t) K);
    std::vector<double> h_diag_pre((size_t) K);
    for (int64_t i = 0; i < K; ++i) {
        const double pi = pis ? (double) pis[i] : 1.0;
        for (int64_t j = 0; j < K; ++j) {
            const double pj = pis ? (double) pis[j] : 1.0;
            const double hij = 0.5 * (H_orig[(size_t) i * (size_t) K + (size_t) j] +
                                      H_orig[(size_t) j * (size_t) K + (size_t) i]);
            A[(size_t) i * (size_t) K + (size_t) j] = pi * hij * pj;
        }
        h_diag_pre[(size_t) i] = A[(size_t) i * (size_t) K + (size_t) i];
    }
    const double h_diag_ratio = compute_diag_max_over_med_f64(h_diag_pre.data(), K);

    // Step 2: Rotate columns: A <- A * diag(su) * R_in
    for (int64_t i = 0; i < K; ++i) {
        double * row = A.data() + (size_t) i * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) if (ai4_sign_neg(j)) row[b + j] = -row[b + j];
            fwht_f64_inplace(row + b, rb);
            for (int j = 0; j < rb; ++j) row[b + j] *= norm;
        }
    }
    // Step 3: Rotate rows: A <- R_in^T * diag(su) * A
    std::vector<double> col_buf((size_t) rb);
    for (int64_t j = 0; j < K; ++j) {
        for (int64_t b = 0; b < K; b += rb) {
            for (int i = 0; i < rb; ++i) {
                const double v = A[(size_t) (b + i) * (size_t) K + (size_t) j];
                col_buf[(size_t) i] = ai4_sign_neg(i) ? -v : v;
            }
            fwht_f64_inplace(col_buf.data(), rb);
            for (int i = 0; i < rb; ++i) {
                A[(size_t) (b + i) * (size_t) K + (size_t) j] = col_buf[(size_t) i] * norm;
            }
        }
    }

    plan_out = ai4_v3_hess_plan{};
    plan_out.K = K;
    plan_out.rb = rb;
    plan_out.blk_w = 128;
    plan_out.damp_used = damp;
    plan_out.is_diag_only = false;
    plan_out.for_aif25 = ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type);
    plan_out.for_aitk = ai4_v3_is_aitk_type(type);
    plan_out.for_ai65nl = (type == GGML_TYPE_AI65NL);
    plan_out.h_diag_max_over_med = h_diag_ratio;

    const int64_t nch = K / 128;
    const int64_t nblk = K / rb;
    plan_out.H_rot_full.resize((size_t) K * (size_t) K);
    for (size_t i = 0; i < (size_t) K * (size_t) K; ++i) plan_out.H_rot_full[i] = (float) A[i];
    plan_out.H_rot_blk.resize((size_t) nblk * (size_t) rb * (size_t) rb);
    for (int64_t b = 0; b < nblk; ++b) {
        float * hdst = plan_out.H_rot_blk.data() + (size_t) b * (size_t) rb * (size_t) rb;
        for (int r = 0; r < rb; ++r) {
            for (int c = 0; c < rb; ++c) {
                hdst[(size_t) r * (size_t) rb + (size_t) c] = (float) A[(size_t) (b * rb + r) * (size_t) K + (size_t) (b * rb + c)];
            }
        }
    }

    // Step 4: Relative-trace + eigenvalue-floor damping in FP64
    double mean_diag = 0.0;
    for (int64_t i = 0; i < K; ++i) mean_diag += std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
    mean_diag /= (double) K;
    const double lambda = std::max(1e-12, damp * std::max(mean_diag, 1e-12));
    for (int64_t i = 0; i < K; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
        A[(size_t) i * (size_t) K + (size_t) i] += std::max(lambda, 0.01 * damp * d_i);
    }

    // Step 5: Exact FP64 Block Reverse Cholesky at blk_w = 128
    plan_out.U_rot.assign((size_t) K * (size_t) K, 0.0f);
    for (int64_t i = 0; i < K; ++i) plan_out.U_rot[(size_t) i * (size_t) K + (size_t) i] = 1.0f;
    plan_out.S_ch.resize((size_t) nch * 128u * 128u);
    plan_out.S_lam_max.resize((size_t) nch);
    plan_out.intra_gain_db.resize((size_t) nch);
    plan_out.G_sub16.resize((size_t) nch * 128u * 128u);
    plan_out.G_sub32.resize((size_t) nch * 128u * 128u);
    if (plan_out.for_aitk) {
        plan_out.G_sub8.resize((size_t) nch * 128u * 128u);
        plan_out.intra_gain_blk8_db.resize((size_t) nch, 0.0f);
    }
    if (plan_out.for_ai65nl) {
        plan_out.G_pair2.resize((size_t) nch * 128u * 128u);
        plan_out.D_pair2.resize((size_t) nch * 128u);
    }

    std::vector<double> Sk(128u * 128u);
    for (int64_t bk = nch - 1; bk >= 0; --bk) {
        const int64_t k0 = bk * 128;
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                Sk[(size_t) r * 128u + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * (size_t) K + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * (size_t) K + (size_t) (k0 + r)]);
            }
        }
        ai4_v3_finalize_chunk_schur_cpu(bk, Sk.data(), lambda, plan_out);
        if (k0 == 0) break;

        std::vector<double> RHS(128u * (size_t) k0);
        for (int r = 0; r < 128; ++r) {
            memcpy(RHS.data() + (size_t) r * (size_t) k0,
                   A.data() + (size_t) (k0 + r) * (size_t) K,
                   (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_spd_f64(Sk, 128, RHS, k0)) {
            for (int r = 0; r < 128; ++r) Sk[(size_t) r * 128u + (size_t) r] += lambda;
            if (!cholesky_solve_spd_f64(Sk, 128, RHS, k0)) return false;
        }
        std::vector<double> G_panel((size_t) k0 * 128u);
        for (int64_t i = 0; i < k0; ++i) {
            for (int r = 0; r < 128; ++r) {
                const double v = RHS[(size_t) r * (size_t) k0 + (size_t) i];
                G_panel[(size_t) i * 128u + (size_t) r] = v;
                plan_out.U_rot[(size_t) i * (size_t) K + (size_t) (k0 + r)] = (float) v;
            }
        }
        for (int64_t i = 0; i < k0; ++i) {
            const double * Gi = G_panel.data() + (size_t) i * 128u;
            double * Ai = A.data() + (size_t) i * (size_t) K;
            for (int r = 0; r < 128; ++r) {
                const double gir = Gi[r];
                const double * Akr = A.data() + (size_t) (k0 + r) * (size_t) K;
                for (int64_t j = i; j < k0; ++j) Ai[j] -= gir * Akr[j];
            }
        }
        for (int64_t i = 0; i < k0; ++i) {
            for (int64_t j = i + 1; j < k0; ++j) {
                A[(size_t) j * (size_t) K + (size_t) i] = A[(size_t) i * (size_t) K + (size_t) j];
            }
        }
    }
    return true;
}

bool ai4_v3_compute_ldlq_u_fp64(
        const double * H_orig, int64_t K, int rb, int64_t blk_w, double damp,
        const float * pis, float * U_rot_out) {
    if (!H_orig || !U_rot_out || K <= 0 || (rb != 128 && rb != 256) || blk_w <= 0 || (K % blk_w) != 0 || (K % rb) != 0) {
        return false;
    }
    if (blk_w == 128) {
        ai4_v3_hess_plan plan;
        if (!ai4_v3_build_hess_plan_fp64(H_orig, K, rb, GGML_TYPE_AIT4_U, damp, pis, plan)) return false;
        memcpy(U_rot_out, plan.U_rot.data(), (size_t) K * (size_t) K * sizeof(float));
        return true;
    }
    // General blk_w fallback
    const double norm = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));
    std::vector<double> A((size_t) K * (size_t) K);
    for (int64_t i = 0; i < K; ++i) {
        const double pi = pis ? (double) pis[i] : 1.0;
        for (int64_t j = 0; j < K; ++j) {
            const double pj = pis ? (double) pis[j] : 1.0;
            const double hij = 0.5 * (H_orig[(size_t) i * (size_t) K + (size_t) j] +
                                      H_orig[(size_t) j * (size_t) K + (size_t) i]);
            A[(size_t) i * (size_t) K + (size_t) j] = pi * hij * pj;
        }
    }
    for (int64_t i = 0; i < K; ++i) {
        double * row = A.data() + (size_t) i * (size_t) K;
        for (int64_t b = 0; b < K; b += rb) {
            for (int j = 0; j < rb; ++j) if (ai4_sign_neg(j)) row[b + j] = -row[b + j];
            fwht_f64_inplace(row + b, rb);
            for (int j = 0; j < rb; ++j) row[b + j] *= norm;
        }
    }
    std::vector<double> col_buf((size_t) rb);
    for (int64_t j = 0; j < K; ++j) {
        for (int64_t b = 0; b < K; b += rb) {
            for (int i = 0; i < rb; ++i) {
                const double v = A[(size_t) (b + i) * (size_t) K + (size_t) j];
                col_buf[(size_t) i] = ai4_sign_neg(i) ? -v : v;
            }
            fwht_f64_inplace(col_buf.data(), rb);
            for (int i = 0; i < rb; ++i) A[(size_t) (b + i) * (size_t) K + (size_t) j] = col_buf[(size_t) i] * norm;
        }
    }
    double mean_diag = 0.0;
    for (int64_t i = 0; i < K; ++i) mean_diag += A[(size_t) i * (size_t) K + (size_t) i];
    mean_diag /= (double) K;
    const double lambda = std::max(1e-12, damp * std::max(mean_diag, 1e-12));
    for (int64_t i = 0; i < K; ++i) A[(size_t) i * (size_t) K + (size_t) i] += lambda;

    const int64_t B = K / blk_w;
    std::vector<double> G((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) G[(size_t) i * (size_t) K + (size_t) i] = 1.0;
    std::vector<double> Sk((size_t) blk_w * (size_t) blk_w);
    for (int64_t bk = B - 1; bk >= 0; --bk) {
        const int64_t k0 = bk * blk_w;
        if (k0 == 0) break;
        for (int64_t r = 0; r < blk_w; ++r)
            for (int64_t c = 0; c < blk_w; ++c)
                Sk[(size_t) r * (size_t) blk_w + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * (size_t) K + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * (size_t) K + (size_t) (k0 + r)]);
        std::vector<double> RHS((size_t) blk_w * (size_t) k0);
        for (int64_t r = 0; r < blk_w; ++r)
            memcpy(RHS.data() + (size_t) r * (size_t) k0, A.data() + (size_t) (k0 + r) * (size_t) K, (size_t) k0 * sizeof(double));
        if (!cholesky_solve_spd_f64(Sk, blk_w, RHS, k0)) {
            for (int64_t r = 0; r < blk_w; ++r) Sk[(size_t) r * (size_t) blk_w + (size_t) r] += lambda;
            if (!cholesky_solve_spd_f64(Sk, blk_w, RHS, k0)) return false;
        }
        for (int64_t i = 0; i < k0; ++i)
            for (int64_t r = 0; r < blk_w; ++r)
                G[(size_t) i * (size_t) K + (size_t) (k0 + r)] = RHS[(size_t) r * (size_t) k0 + (size_t) i];
        for (int64_t i = 0; i < k0; ++i) {
            const double * Gi = G.data() + (size_t) i * (size_t) K + (size_t) k0;
            double * Ai = A.data() + (size_t) i * (size_t) K;
            for (int64_t r = 0; r < blk_w; ++r) {
                const double gir = Gi[r];
                const double * Akr = A.data() + (size_t) (k0 + r) * (size_t) K;
                for (int64_t j = i; j < k0; ++j) Ai[j] -= gir * Akr[j];
            }
        }
        for (int64_t i = 0; i < k0; ++i)
            for (int64_t j = i + 1; j < k0; ++j)
                A[(size_t) j * (size_t) K + (size_t) i] = A[(size_t) i * (size_t) K + (size_t) j];
    }
    for (size_t idx = 0; idx < (size_t) K * (size_t) K; ++idx) U_rot_out[idx] = (float) G[idx];
    return true;
}

static bool ends_with_str(const char * s, const char * suffix) {
    if (!s || !suffix) return false;
    const size_t ls = strlen(s);
    const size_t lf = strlen(suffix);
    return ls >= lf && strcmp(s + ls - lf, suffix) == 0;
}

bool ai4_v3_permute_qwen35_gdn_f32(const char * tensor_name, const float * src, float * dst, int64_t M, int64_t K) {
    if (!tensor_name || !src || !dst || M <= 0 || K <= 0) return false;
    std::vector<float> tmp;
    const float * in = src;
    if (src == dst) {
        tmp.assign(src, src + (size_t) M * (size_t) K);
        in = tmp.data();
    }
    if (ends_with_str(tensor_name, "ssm_out.weight")) {
        if (K != 6144) return false;
        for (int64_t r = 0; r < M; ++r) {
            const float * sr = in  + (size_t) r * 6144u;
            float *       dr = dst + (size_t) r * 6144u;
            for (int h = 0; h < 3; ++h)
                for (int g = 0; g < 16; ++g)
                    memcpy(dr + (size_t) (h * 16 + g) * 128u, sr + (size_t) (g * 3 + h) * 128u, 128u * sizeof(float));
        }
        return true;
    }
    if (ends_with_str(tensor_name, "attn_gate.weight")) {
        if (M != 6144) return false;
        for (int h = 0; h < 3; ++h)
            for (int g = 0; g < 16; ++g)
                memcpy(dst + (size_t) (h * 16 + g) * 128u * (size_t) K,
                       in  + (size_t) (g * 3 + h) * 128u * (size_t) K,
                       128u * (size_t) K * sizeof(float));
        return true;
    }
    if (ends_with_str(tensor_name, "attn_qkv.weight")) {
        if (M != 10240) return false;
        if (dst != in) memcpy(dst, in, 4096u * (size_t) K * sizeof(float));
        const float * v_in  = in  + 4096u * (size_t) K;
        float *       v_dst = dst + 4096u * (size_t) K;
        for (int h = 0; h < 3; ++h)
            for (int g = 0; g < 16; ++g)
                memcpy(v_dst + (size_t) (h * 16 + g) * 128u * (size_t) K,
                       v_in  + (size_t) (g * 3 + h) * 128u * (size_t) K,
                       128u * (size_t) K * sizeof(float));
        return true;
    }
    if (dst != in) memcpy(dst, in, (size_t) M * (size_t) K * sizeof(float));
    return true;
}

// =================================================================================================
// Pure-CPU Windowed / MM-Viterbi Helpers for AIF25_V3
// =================================================================================================
static constexpr float CPU_IH3_RMS_Q = 7.984359711335656f;

struct cpu_aif25_ws {
    uint8_t idx0[65536];
    uint8_t idx1[65536];
    float   lev_q[46];
    float   mscr0[2048];
    float   mscr1[2048];
    uint8_t arg[64 * 2048];

    cpu_aif25_ws() {
        for (uint32_t s = 0; s < 65536u; ++s) {
            uint8_t u0, u1;
            ggml_aif25_v3_decode_state_u8(s, &u0, &u1);
            idx0[s] = u0;
            idx1[s] = u1;
        }
        for (int i = 0; i < 46; ++i) lev_q[i] = (float) i - 22.5f;
    }
};

static inline uint16_t cpu_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const int sh = 14 - exp;
        const uint32_t rem  = mant & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        uint32_t q = mant >> sh;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t) (sign | q);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    int e = exp;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) { q = 0; e++; if (e >= 31) return (uint16_t) (sign | 0x7BFFu); }
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | q);
}

static inline void cpu_aif25_pack_10w(const uint16_t st[64], uint8_t * dst40) {
    uint32_t w10[10] = {0};
    for (int k = 0; k < 64; ++k) {
        const uint32_t b5 = ((uint32_t) st[k] >> 11) & 31u;
        const int bit0 = (5 * k + 11) % 320;
        for (int b = 0; b < 5; ++b) {
            const int pos = (bit0 + b) % 320;
            if ((b5 >> b) & 1u) w10[pos >> 5] |= (1u << (pos & 31));
        }
    }
    memcpy(dst40, w10, 40u);
}

static void cpu_aif25_viterbi_window(
        cpu_aif25_ws & ws, const float * y_pair128, float d_scale,
        int p_lo, int p_end, int st_in, int st_out, uint16_t * out_st) {
    const int L = p_end - p_lo;
    const float INF = 1e30f;
    float * cur = ws.mscr0;
    float * nxt = ws.mscr1;
    for (int t = 0; t < 2048; ++t) cur[t] = (st_in >= 0 && t != st_in) ? INF : 0.0f;

    float em0[46], em1[46];
    for (int s = 0; s < L - 1; ++s) {
        const int p = (p_lo + s) & 63;
        const float y0 = y_pair128[2 * p + 0], y1 = y_pair128[2 * p + 1];
        for (int i = 0; i < 46; ++i) {
            const float e0 = d_scale * ws.lev_q[i] - y0;
            const float e1 = d_scale * ws.lev_q[i] - y1;
            em0[i] = e0 * e0;
            em1[i] = e1 * e1;
        }
        uint8_t * as = ws.arg + (size_t) s * 2048u;
        for (int t = 0; t < 2048; ++t) {
            float bc = INF;
            uint8_t blo = 0;
            const uint32_t base = (uint32_t) t << 5;
            const int mbase = (t & 63) << 5;
            for (int lo = 0; lo < 32; ++lo) {
                const uint32_t st = base | (uint32_t) lo;
                const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
                if (c < bc) { bc = c; blo = (uint8_t) lo; }
            }
            nxt[t] = bc;
            as[t]  = blo;
        }
        std::swap(cur, nxt);
    }

    const int p_last = (p_lo + L - 1) & 63;
    const float y0 = y_pair128[2 * p_last + 0], y1 = y_pair128[2 * p_last + 1];
    for (int i = 0; i < 46; ++i) {
        const float e0 = d_scale * ws.lev_q[i] - y0;
        const float e1 = d_scale * ws.lev_q[i] - y1;
        em0[i] = e0 * e0;
        em1[i] = e1 * e1;
    }
    float bc = INF;
    int bs = 0;
    const int t0 = (st_out >= 0) ? st_out : 0;
    const int t1 = (st_out >= 0) ? (st_out + 1) : 2048;
    for (int t = t0; t < t1; ++t) {
        const uint32_t base = (uint32_t) t << 5;
        const int mbase = (t & 63) << 5;
        for (int lo = 0; lo < 32; ++lo) {
            const uint32_t st = base | (uint32_t) lo;
            const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
            if (c < bc) { bc = c; bs = (int) st; }
        }
    }
    int cs = bs;
    for (int s = L - 1; s >= 0; --s) {
        out_st[s] = (uint16_t) cs;
        if (s > 0) {
            const int t = cs & 2047;
            cs = (t << 5) | (int) ws.arg[(size_t) (s - 1) * 2048u + (size_t) t];
        }
    }
}

static inline double quad_loss_128_f32(const float * e, const float * S128) {
    double tot = 0.0;
    for (int i = 0; i < 128; ++i) {
        double s = 0.0;
        const float * Si = S128 + (size_t) i * 128u;
        for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) e[j];
        tot += (double) e[i] * s;
    }
    return tot;
}

static void cpu_aif25_encode_chunk128(
        cpu_aif25_ws & ws,
        const float * y_rot128,
        float d_scale,
        const ai4_v3_hess_plan * plan,
        int64_t ch,
        const ai4_v3_encode_opts & opts,
        uint16_t st_out[64],
        float q_rot128_out[128]) {
    // Convert y_rot128 to Viterbi pair order
    float yp[128];
    for (int p = 0; p < 64; ++p) {
        const int cp = aif25_pair_to_colpair_cpu(p);
        yp[2 * p + 0] = y_rot128[2 * cp + 0];
        yp[2 * p + 1] = y_rot128[2 * cp + 1];
    }

    int use_subblk = 0;
    if (plan) {
        if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16) use_subblk = 16;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) use_subblk = 32;
        else if ((opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8) && plan->intra_gain_db[(size_t) ch] > 0.45f) use_subblk = 16;
    }

    uint16_t st_roll[64];
    cpu_aif25_viterbi_window(ws, yp, d_scale, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, st_roll);
    const int ring = (int) (st_roll[63 - AIF25_V3_ROLL] >> 5);

    if (use_subblk > 0 && plan) {
        const float * G_sub = (use_subblk == 16)
            ? (plan->G_sub16.data() + (size_t) ch * 128u * 128u)
            : (plan->G_sub32.data() + (size_t) ch * 128u * 128u);
        float y_work[128];
        memcpy(y_work, yp, sizeof(yp));
        const int spb = use_subblk / 2;
        const int nsb = 128 / use_subblk;
        int cur_in = ring;
        uint16_t win[64];
        float q_p[128];
        for (int sb = 0; sb < nsb; ++sb) {
            const int p_lo  = sb * spb;
            const int p_hi  = p_lo + spb;
            const int p_end = std::min(64, p_hi + 16);
            const int s_out = (p_end == 64) ? ring : -1;
            cpu_aif25_viterbi_window(ws, y_work, d_scale, p_lo, p_end, cur_in, s_out, win);
            for (int s = 0; s < spb; ++s) {
                const int p = p_lo + s;
                st_out[p] = win[s];
                q_p[2 * p + 0] = ws.lev_q[ws.idx0[win[s]]];
                q_p[2 * p + 1] = ws.lev_q[ws.idx1[win[s]]];
            }
            cur_in = (int) (win[spb - 1] >> 5);
            const int c_lo = sb * use_subblk;
            const int c_hi = c_lo + use_subblk;
            if (c_hi < 128) {
                for (int b = c_lo; b < c_hi; ++b) {
                    const float err = yp[b] - d_scale * q_p[b];
                    const float * gb = G_sub + (size_t) b * 128u;
                    for (int c = c_hi; c < 128; ++c) y_work[c] += err * gb[c];
                }
            }
        }
        for (int p = 0; p < 64; ++p) {
            const int cp = aif25_pair_to_colpair_cpu(p);
            q_rot128_out[2 * cp + 0] = q_p[2 * p + 0];
            q_rot128_out[2 * cp + 1] = q_p[2 * p + 1];
        }
        return;
    }

    // Unbroken circular ring pass
    cpu_aif25_viterbi_window(ws, yp, d_scale, 0, 64, ring, ring, st_out);
    for (int p = 0; p < 64; ++p) {
        const int cp = aif25_pair_to_colpair_cpu(p);
        q_rot128_out[2 * cp + 0] = ws.lev_q[ws.idx0[st_out[p]]];
        q_rot128_out[2 * cp + 1] = ws.lev_q[ws.idx1[st_out[p]]];
    }

    // Optional MM-Viterbi proximal polish on exact S_ch (ZERO broken boundaries, strictly monotonic!)
    if (plan && opts.mm_iters > 0 &&
        (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8)) {
        const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
        const double lam_max = (double) plan->S_lam_max[(size_t) ch];
        float e[128], g[128], z[128], zp[128], qc[128], ec[128];
        for (int i = 0; i < 128; ++i) e[i] = d_scale * q_rot128_out[i] - y_rot128[i];
        double best_loss = quad_loss_128_f32(e, S128);

        for (int it = 0; it < opts.mm_iters; ++it) {
            double gg = 0.0, gSg = 0.0;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) e[j];
                g[i] = (float) s;
                gg += s * s;
            }
            if (gg < 1e-30) break;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) g[j];
                gSg += (double) g[i] * s;
            }
            double alpha = (gSg > 1e-30) ? (gg / gSg) : (1.0 / lam_max);
            if (it == 0) alpha = std::min(alpha, 1.0 / (0.85 * lam_max));

            for (int i = 0; i < 128; ++i) z[i] = d_scale * q_rot128_out[i] - (float) alpha * g[i];
            for (int p = 0; p < 64; ++p) {
                const int cp = aif25_pair_to_colpair_cpu(p);
                zp[2 * p + 0] = z[2 * cp + 0];
                zp[2 * p + 1] = z[2 * cp + 1];
            }
            uint16_t st_r2[64], st_c[64];
            cpu_aif25_viterbi_window(ws, zp, d_scale, AIF25_V3_ROLL, AIF25_V3_ROLL + 64, -1, -1, st_r2);
            const int r2 = (int) (st_r2[63 - AIF25_V3_ROLL] >> 5);
            cpu_aif25_viterbi_window(ws, zp, d_scale, 0, 64, r2, r2, st_c);
            for (int p = 0; p < 64; ++p) {
                const int cp = aif25_pair_to_colpair_cpu(p);
                qc[2 * cp + 0] = ws.lev_q[ws.idx0[st_c[p]]];
                qc[2 * cp + 1] = ws.lev_q[ws.idx1[st_c[p]]];
            }
            for (int i = 0; i < 128; ++i) ec[i] = d_scale * qc[i] - y_rot128[i];
            const double cand_loss = quad_loss_128_f32(ec, S128);
            if (cand_loss < best_loss) {
                best_loss = cand_loss;
                memcpy(st_out, st_c, sizeof(st_c));
                memcpy(q_rot128_out, qc, sizeof(qc));
                memcpy(e, ec, sizeof(ec));
            } else if (it > 0) {
                break;
            }
        }
    }
}

// =================================================================================================
// Pure-CPU Windowed / MM-Viterbi Helpers for AIF35_V3 (7-bit/pair, 512 tails x 128 branches, IH4-4b)
// =================================================================================================
static constexpr float CPU_IH4_RMS_Q = 9.218779793384060f;

struct cpu_aif35_ws {
    uint8_t idx0[65536];
    uint8_t idx1[65536];
    float   lev_q[AIF35_V3_IH4_LEVELS];
    float   mscr0[512];
    float   mscr1[512];
    uint8_t arg[64 * 512];

    cpu_aif35_ws() {
        for (uint32_t s = 0; s < 65536u; ++s) {
            uint8_t u0, u1;
            ggml_aif35_v3_decode_state_u8(s, &u0, &u1);
            idx0[s] = u0;
            idx1[s] = u1;
        }
        for (int i = 0; i < AIF35_V3_IH4_LEVELS; ++i) lev_q[i] = (float) i - AIF35_V3_IH4_BIAS;
    }
};

static inline void cpu_aif35_pack_14w(const uint16_t st[64], uint8_t * dst56) {
    uint32_t w14[14] = {0};
    for (int k = 0; k < 64; ++k) {
        const uint32_t b7 = ((uint32_t) st[k] >> 9) & 127u;
        const int bit0 = (7 * k + 9) % 448;
        for (int b = 0; b < 7; ++b) {
            const int pos = (bit0 + b) % 448;
            if ((b7 >> b) & 1u) w14[pos >> 5] |= (1u << (pos & 31));
        }
    }
    memcpy(dst56, w14, 56u);
}

static void cpu_aif35_viterbi_window(
        cpu_aif35_ws & ws, const float * y_pair128, float d_scale,
        int p_lo, int p_end, int st_in, int st_out, uint16_t * out_st) {
    const int L = p_end - p_lo;
    const float INF = 1e30f;
    float * cur = ws.mscr0;
    float * nxt = ws.mscr1;
    for (int t = 0; t < 512; ++t) cur[t] = (st_in >= 0 && t != st_in) ? INF : 0.0f;

    float em0[AIF35_V3_IH4_LEVELS], em1[AIF35_V3_IH4_LEVELS];
    for (int s = 0; s < L - 1; ++s) {
        const int p = (p_lo + s) & 63;
        const float y0 = y_pair128[2 * p + 0], y1 = y_pair128[2 * p + 1];
        for (int i = 0; i < AIF35_V3_IH4_LEVELS; ++i) {
            const float e0 = d_scale * ws.lev_q[i] - y0;
            const float e1 = d_scale * ws.lev_q[i] - y1;
            em0[i] = e0 * e0;
            em1[i] = e1 * e1;
        }
        uint8_t * as = ws.arg + (size_t) s * 512u;
        for (int t = 0; t < 512; ++t) {
            float bc = INF;
            uint8_t blo = 0;
            const uint32_t base = (uint32_t) t << 7;
            const int mbase = (t & 3) << 7;
            for (int lo = 0; lo < 128; ++lo) {
                const uint32_t st = base | (uint32_t) lo;
                const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
                if (c < bc) { bc = c; blo = (uint8_t) lo; }
            }
            nxt[t] = bc;
            as[t]  = blo;
        }
        std::swap(cur, nxt);
    }

    const int p_last = (p_lo + L - 1) & 63;
    const float y0 = y_pair128[2 * p_last + 0], y1 = y_pair128[2 * p_last + 1];
    for (int i = 0; i < AIF35_V3_IH4_LEVELS; ++i) {
        const float e0 = d_scale * ws.lev_q[i] - y0;
        const float e1 = d_scale * ws.lev_q[i] - y1;
        em0[i] = e0 * e0;
        em1[i] = e1 * e1;
    }
    float bc = INF;
    int bs = 0;
    const int t0 = (st_out >= 0) ? st_out : 0;
    const int t1 = (st_out >= 0) ? (st_out + 1) : 512;
    for (int t = t0; t < t1; ++t) {
        const uint32_t base = (uint32_t) t << 7;
        const int mbase = (t & 3) << 7;
        for (int lo = 0; lo < 128; ++lo) {
            const uint32_t st = base | (uint32_t) lo;
            const float c = cur[mbase + lo] + em0[ws.idx0[st]] + em1[ws.idx1[st]];
            if (c < bc) { bc = c; bs = (int) st; }
        }
    }
    int cs = bs;
    for (int s = L - 1; s >= 0; --s) {
        out_st[s] = (uint16_t) cs;
        if (s > 0) {
            const int t = cs & 511;
            cs = (t << 7) | (int) ws.arg[(size_t) (s - 1) * 512u + (size_t) t];
        }
    }
}

static void cpu_aif35_encode_chunk128(
        cpu_aif35_ws & ws,
        const float * y_rot128,
        float d_scale,
        const ai4_v3_hess_plan * plan,
        int64_t ch,
        const ai4_v3_encode_opts & opts,
        uint16_t st_out[64],
        float q_rot128_out[128]) {
    float yp[128];
    for (int p = 0; p < 64; ++p) {
        const int cp = ggml_aif35_v3_pair_to_colpair(p);
        yp[2 * p + 0] = y_rot128[2 * cp + 0];
        yp[2 * p + 1] = y_rot128[2 * cp + 1];
    }

    int use_subblk = 0;
    if (plan) {
        if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16) use_subblk = 16;
        else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) use_subblk = 32;
        else if ((opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8) && plan->intra_gain_db[(size_t) ch] > 0.45f) use_subblk = 16;
    }

    uint16_t st_roll[64];
    cpu_aif35_viterbi_window(ws, yp, d_scale, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, st_roll);
    const int ring = (int) (st_roll[63 - AIF35_V3_ROLL] >> 7);

    if (use_subblk > 0 && plan) {
        const float * G_sub = (use_subblk == 16)
            ? (plan->G_sub16.data() + (size_t) ch * 128u * 128u)
            : (plan->G_sub32.data() + (size_t) ch * 128u * 128u);
        float y_work[128];
        memcpy(y_work, yp, sizeof(yp));
        const int spb = use_subblk / 2;
        const int nsb = 128 / use_subblk;
        int cur_in = ring;
        uint16_t win[64];
        float q_p[128];
        for (int sb = 0; sb < nsb; ++sb) {
            const int p_lo  = sb * spb;
            const int p_hi  = p_lo + spb;
            const int p_end = std::min(64, p_hi + 16);
            const int s_out = (p_end == 64) ? ring : -1;
            cpu_aif35_viterbi_window(ws, y_work, d_scale, p_lo, p_end, cur_in, s_out, win);
            for (int s = 0; s < spb; ++s) {
                const int p = p_lo + s;
                st_out[p] = win[s];
                q_p[2 * p + 0] = ws.lev_q[ws.idx0[win[s]]];
                q_p[2 * p + 1] = ws.lev_q[ws.idx1[win[s]]];
            }
            cur_in = (int) (win[spb - 1] >> 7);
            const int c_lo = sb * use_subblk;
            const int c_hi = c_lo + use_subblk;
            if (c_hi < 128) {
                for (int b = c_lo; b < c_hi; ++b) {
                    const float err = yp[b] - d_scale * q_p[b];
                    const float * gb = G_sub + (size_t) b * 128u;
                    for (int c = c_hi; c < 128; ++c) y_work[c] += err * gb[c];
                }
            }
        }
        for (int p = 0; p < 64; ++p) {
            const int cp = ggml_aif35_v3_pair_to_colpair(p);
            q_rot128_out[2 * cp + 0] = q_p[2 * p + 0];
            q_rot128_out[2 * cp + 1] = q_p[2 * p + 1];
        }
        return;
    }

    cpu_aif35_viterbi_window(ws, yp, d_scale, 0, 64, ring, ring, st_out);
    for (int p = 0; p < 64; ++p) {
        const int cp = ggml_aif35_v3_pair_to_colpair(p);
        q_rot128_out[2 * cp + 0] = ws.lev_q[ws.idx0[st_out[p]]];
        q_rot128_out[2 * cp + 1] = ws.lev_q[ws.idx1[st_out[p]]];
    }

    if (plan && opts.mm_iters > 0 &&
        (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8)) {
        const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
        const double lam_max = (double) plan->S_lam_max[(size_t) ch];
        float e[128], g[128], z[128], zp[128], qc[128], ec[128];
        for (int i = 0; i < 128; ++i) e[i] = d_scale * q_rot128_out[i] - y_rot128[i];
        double best_loss = quad_loss_128_f32(e, S128);

        for (int it = 0; it < opts.mm_iters; ++it) {
            double gg = 0.0, gSg = 0.0;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) e[j];
                g[i] = (float) s;
                gg += s * s;
            }
            if (gg < 1e-30) break;
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                const float * Si = S128 + (size_t) i * 128u;
                for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) g[j];
                gSg += (double) g[i] * s;
            }
            double alpha = (gSg > 1e-30) ? (gg / gSg) : (1.0 / lam_max);
            if (it == 0) alpha = std::min(alpha, 1.0 / (0.85 * lam_max));

            for (int i = 0; i < 128; ++i) z[i] = d_scale * q_rot128_out[i] - (float) alpha * g[i];
            for (int p = 0; p < 64; ++p) {
                const int cp = ggml_aif35_v3_pair_to_colpair(p);
                zp[2 * p + 0] = z[2 * cp + 0];
                zp[2 * p + 1] = z[2 * cp + 1];
            }
            uint16_t st_r2[64], st_c[64];
            cpu_aif35_viterbi_window(ws, zp, d_scale, AIF35_V3_ROLL, AIF35_V3_ROLL + 64, -1, -1, st_r2);
            const int r2 = (int) (st_r2[63 - AIF35_V3_ROLL] >> 7);
            cpu_aif35_viterbi_window(ws, zp, d_scale, 0, 64, r2, r2, st_c);
            for (int p = 0; p < 64; ++p) {
                const int cp = ggml_aif35_v3_pair_to_colpair(p);
                qc[2 * cp + 0] = ws.lev_q[ws.idx0[st_c[p]]];
                qc[2 * cp + 1] = ws.lev_q[ws.idx1[st_c[p]]];
            }
            for (int i = 0; i < 128; ++i) ec[i] = d_scale * qc[i] - y_rot128[i];
            const double cand_loss = quad_loss_128_f32(ec, S128);
            if (cand_loss < best_loss) {
                best_loss = cand_loss;
                memcpy(st_out, st_c, sizeof(st_c));
                memcpy(q_rot128_out, qc, sizeof(qc));
                memcpy(e, ec, sizeof(ec));
            } else if (it > 0) {
                break;
            }
        }
    }
}

static bool cpu_encode_rotated_ex(
        ggml_type type,
        const float * W_rot, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * U_rot_legacy,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    const size_t sb = ggml_ai4_slab_nbytes(type, K);
    const int64_t n_slabs = M / 16;
    if (sb == 0 || dst_nbytes != (size_t) n_slabs * sb) return false;
    memset(dst, 0, dst_nbytes);

    std::vector<float> Y(W_rot, W_rot + (size_t) M * (size_t) K);

    auto propagate_ldlq_128_range = [&](int64_t ch, int64_t dst_col0, int64_t dst_col_limit, const std::vector<float> & W_hat_blk) {
        const int64_t col0      = ch * 128;
        const int64_t col_next  = col0 + 128;
        const int64_t dst_start = std::max(col_next, dst_col0);
        const int64_t lim       = std::min(K, dst_col_limit);
        if (dst_start >= lim) return;

        if (plan && plan->is_diag_only) {
            if (plan->rb == 256 && (ch & 1) == 0 && col_next >= dst_start && col_next + 128 <= lim) {
                const float * G01 = plan->G01_diag.data() + (size_t) (ch / 2) * 128u * 128u;
                for (int64_t r = 0; r < M; ++r) {
                    const float * wr = W_rot + (size_t) r * (size_t) K + (size_t) col0;
                    const float * wh = W_hat_blk.data() + (size_t) r * 128u;
                    float *       yr = Y.data() + (size_t) r * (size_t) K + (size_t) col_next;
                    for (int b = 0; b < 128; ++b) {
                        const float err = wr[b] - wh[b];
                        if (err == 0.0f) continue;
                        const float * gb = G01 + (size_t) b * 128u;
                        for (int c = 0; c < 128; ++c) yr[c] += err * gb[c];
                    }
                }
            }
            return;
        }

        const float * U = (plan && !plan->U_rot.empty()) ? plan->U_rot.data() : U_rot_legacy;
        if (!U) return;
        const int64_t rem = lim - dst_start;
        for (int64_t r = 0; r < M; ++r) {
            const float * wr = W_rot + (size_t) r * (size_t) K + (size_t) col0;
            const float * wh = W_hat_blk.data() + (size_t) r * 128u;
            float *       yr = Y.data() + (size_t) r * (size_t) K + (size_t) dst_start;
            for (int b = 0; b < 128; ++b) {
                const float err = wr[b] - wh[b];
                if (err == 0.0f) continue;
                const float * ub = U + (size_t) (col0 + b) * (size_t) K + (size_t) dst_start;
                for (int64_t c = 0; c < rem; ++c) yr[c] += err * ub[c];
            }
        }
    };

    auto propagate_ldlq_128 = [&](int64_t ch, const std::vector<float> & W_hat_blk) {
        propagate_ldlq_128_range(ch, ch * 128 + 128, K, W_hat_blk);
    };

    // Exact AI65NL intra-128 pairwise LDLQ encoder (matches GPU k_v3_ai65nl_encode_chunk_ldlq bit-for-bit!)
    auto cpu_ai65nl_encode_row128_ldlq = [&](
            const float * y_in, const float * G_pair, const float * D_pair,
            uint32_t * w_lo, uint32_t * w_hi, int stride, float * wh_out) -> uint16_t {
        float y[128], y0[128];
        float sum2 = 0.0f, amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            y[i] = y0[i] = y_in[i];
            const float a = std::fabs(y[i]);
            sum2 += a * a;
            if (a > amax) amax = a;
        }
        if (!(sum2 > 0.0f)) {
            for (int wi = 0; wi < AI65NL_WORDS_PER_HALF; ++wi) {
                w_lo[wi * stride] = 0u;
                w_hi[wi * stride] = 0u;
            }
            for (int i = 0; i < 128; ++i) wh_out[i] = 0.0f;
            return 0u;
        }
        auto quant_pair_w = [&](float v0, float v1, float inv_d, float wt0, float wt1, int & q0_s, int & q1_s) -> uint32_t {
            const uint32_t s0 = (v0 < 0.0f) ? 1u : 0u;
            const uint32_t s1 = (v1 < 0.0f) ? 1u : 0u;
            const float x0 = std::fabs(v0) * inv_d, x1 = std::fabs(v1) * inv_d;
            const int i0 = std::max(0, std::min(255, (int) (x0 * 2.0f)));
            const int i1 = std::max(0, std::min(255, (int) (x1 * 2.0f)));
            const int m0 = (int) ai65nl_nearest_lut256[i0];
            const int m1 = (int) ai65nl_nearest_lut256[i1];
            int q0 = (int) ai65nl_mag45[m0], q1 = (int) ai65nl_mag45[m1];
            uint32_t u11 = (uint32_t) (m1 * 45 + m0);
            if (x0 >= 124.0f || x1 >= 124.0f) {
                float best_e = wt0 * (x0 - (float) q0) * (x0 - (float) q0) + wt1 * (x1 - (float) q1) * (x1 - (float) q1);
                if (x0 >= 124.0f) {
                    int bj = 0; float bd = std::fabs(x1 - (float) ai65nl_bonus11[0]);
                    for (int j = 1; j < 11; ++j) { float d = std::fabs(x1 - (float) ai65nl_bonus11[j]); if (d < bd) { bd = d; bj = j; } }
                    const int c1 = (int) ai65nl_bonus11[bj];
                    const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - (float) c1) * (x1 - (float) c1);
                    if (e < best_e) { best_e = e; q0 = 127; q1 = c1; u11 = 2025u + (uint32_t) bj; }
                }
                if (x1 >= 124.0f) {
                    int bj = 0; float bd = std::fabs(x0 - (float) ai65nl_bonus11[0]);
                    for (int j = 1; j < 11; ++j) { float d = std::fabs(x0 - (float) ai65nl_bonus11[j]); if (d < bd) { bd = d; bj = j; } }
                    const int c0 = (int) ai65nl_bonus11[bj];
                    const float e = wt0 * (x0 - (float) c0) * (x0 - (float) c0) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
                    if (e < best_e) { best_e = e; q0 = c0; q1 = 127; u11 = 2036u + (uint32_t) bj; }
                }
                if (x0 >= 124.0f && x1 >= 124.0f) {
                    const float e = wt0 * (x0 - 127.0f) * (x0 - 127.0f) + wt1 * (x1 - 127.0f) * (x1 - 127.0f);
                    if (e < best_e) { q0 = 127; q1 = 127; u11 = 2047u; }
                }
            }
            q0_s = s0 ? -q0 : q0;
            q1_s = s1 ? -q1 : q1;
            return (s1 << 12) | (s0 << 11) | u11;
        };

        // Weighted 21-step + +-4 FP16 scale search on D_pair
        const float rms = std::sqrt(sum2 * (1.0f / 128.0f));
        const float s_init = rms / 42.3610f, s_max = amax / 127.0f;
        const float lo = std::min(s_init * 0.72f, s_max * 0.85f);
        const float hi = std::max(s_init * 1.32f, s_max * 1.05f);
        uint16_t best_dh = 0u;
        float best_df = 0.0f;
        double best_err = 1e38;
        auto eval_scale = [&](uint16_t dh, double & num_out, double & den_out) -> double {
            const float d = ai4_fp16_to_fp32(dh);
            if (!(d > 0.0f)) { num_out = den_out = 0.0; return 1e38; }
            const float inv_d = 1.0f / d;
            double err = 0.0, num = 0.0, den = 0.0;
            for (int p = 0; p < 64; ++p) {
                const float wt0 = D_pair ? D_pair[2 * p + 0] : 1.0f;
                const float wt1 = D_pair ? D_pair[2 * p + 1] : 1.0f;
                int q0, q1;
                (void) quant_pair_w(y0[2 * p + 0], y0[2 * p + 1], inv_d, wt0, wt1, q0, q1);
                const double e0 = (double) y0[2 * p + 0] - (double) q0 * (double) d;
                const double e1 = (double) y0[2 * p + 1] - (double) q1 * (double) d;
                err += (double) wt0 * e0 * e0 + (double) wt1 * e1 * e1;
                num += (double) wt0 * (double) y0[2 * p + 0] * (double) q0 + (double) wt1 * (double) y0[2 * p + 1] * (double) q1;
                den += (double) wt0 * (double) q0 * (double) q0 + (double) wt1 * (double) q1 * (double) q1;
            }
            num_out = num; den_out = den;
            return err;
        };
        for (int step = 0; step < 21; ++step) {
            uint16_t dh = cpu_f32_to_f16(lo + (hi - lo) * ((float) step * (1.0f / 20.0f)));
            if ((dh & 0x7FFFu) >= 0x7C00u) dh = 0x7BFFu;
            for (int it = 0; it < 2; ++it) {
                double num = 0.0, den = 0.0;
                const double err = eval_scale(dh, num, den);
                if (err < best_err) { best_err = err; best_dh = dh; best_df = ai4_fp16_to_fp32(dh); }
                if (!(den > 0.0) || !(num > 0.0)) break;
                uint16_t dh2 = cpu_f32_to_f16((float) (num / den));
                if ((dh2 & 0x7FFFu) >= 0x7C00u) dh2 = 0x7BFFu;
                if (dh2 == dh) break;
                dh = dh2;
            }
        }
        const int center = (int) best_dh;
        for (int delta = -4; delta <= 4; ++delta) {
            if (delta == 0) continue;
            const int ci = center + delta;
            if (ci <= 0 || ci >= 0x7BFF) continue;
            double n0, d0;
            const double err = eval_scale((uint16_t) ci, n0, d0);
            if (err < best_err) { best_err = err; best_dh = (uint16_t) ci; best_df = ai4_fp16_to_fp32(best_dh); }
        }
        if (!(best_df > 0.0f)) {
            best_dh = cpu_f32_to_f16(amax / 127.0f);
            if ((best_dh & 0x7FFFu) >= 0x7C00u) best_dh = 0x7BFFu;
            best_df = ai4_fp16_to_fp32(best_dh);
        }

        // Exact 64-step forward pairwise LDLQ inside the 128-col chunk!
        uint32_t codes[64];
        const float inv_d = (best_df > 0.0f) ? (1.0f / best_df) : 0.0f;
        for (int p = 0; p < 64; ++p) {
            const int c0 = 2 * p, c1 = 2 * p + 1;
            const float wt0 = D_pair ? D_pair[c0] : 1.0f;
            const float wt1 = D_pair ? D_pair[c1] : 1.0f;
            int q0, q1;
            codes[p] = quant_pair_w(y[c0], y[c1], inv_d, wt0, wt1, q0, q1);
            const float wh0 = (float) q0 * best_df;
            const float wh1 = (float) q1 * best_df;
            wh_out[c0] = wh0;
            wh_out[c1] = wh1;
            if (G_pair && c1 + 1 < 128) {
                const float e0 = y0[c0] - wh0;
                const float e1 = y0[c1] - wh1;
                const float * g0 = G_pair + (size_t) c0 * 128u;
                const float * g1 = G_pair + (size_t) c1 * 128u;
                for (int c = c1 + 1; c < 128; ++c) {
                    y[c] += e0 * g0[c] + e1 * g1[c];
                }
            }
        }
        for (int h = 0; h < 2; ++h) {
            uint32_t * hw = (h == 0) ? w_lo : w_hi;
            for (int wi = 0; wi < AI65NL_WORDS_PER_HALF; ++wi) hw[wi * stride] = 0u;
            for (int p = 0; p < 32; ++p) {
                const uint32_t code = codes[h * 32 + p];
                const int bpos = p * 13, wi = bpos >> 5, sh = bpos & 31;
                hw[wi * stride] |= (code << sh);
                if (sh + 13 > 32) hw[(wi + 1) * stride] |= (code >> (32 - sh));
            }
        }
        return best_dh;
    };

    if (type == GGML_TYPE_AI65NL) {
        const int64_t nch = K / 128;
        std::vector<float> wh_blk((size_t) M * 128u);
        const bool use_intra_pair = (plan != nullptr) && plan->for_ai65nl && !plan->G_pair2.empty() && !plan->D_pair2.empty();
        for (int64_t ch = 0; ch < nch; ++ch) {
            const float * G_pair = use_intra_pair ? (plan->G_pair2.data() + (size_t) ch * 128u * 128u) : nullptr;
            const float * D_pair = use_intra_pair ? (plan->D_pair2.data() + (size_t) ch * 128u) : nullptr;
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * unit = dst + (size_t) g * sb + (size_t) ch * AI65NL_UNIT_BYTES;
                uint16_t * dh = (uint16_t *) (unit + ai65nl_unit_d_off(ch));
                uint32_t * words = (uint32_t *) (unit + ai65nl_unit_words_off(ch));
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                    float * wh = wh_blk.data() + (size_t) row * 128u;
                    if (use_intra_pair) {
                        dh[r] = cpu_ai65nl_encode_row128_ldlq(
                            y128, G_pair, D_pair,
                            words + r, words + AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r, AI65NL_SLAB_ROWS, wh);
                    } else {
                        dh[r] = ai65nl_quantize_block128(
                            y128, words + r, words + AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r, AI65NL_SLAB_ROWS);
                        const float dr = ai4_fp16_to_fp32(dh[r]);
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t * hw = words + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;
                            for (int p = 0; p < 32; ++p) {
                                const int bpos = p * 13, wi = bpos >> 5, sh = bpos & 31;
                                uint32_t code = hw[wi * AI65NL_SLAB_ROWS] >> sh;
                                if (sh + 13 > 32) code |= hw[(wi + 1) * AI65NL_SLAB_ROWS] << (32 - sh);
                                code &= 0x1FFFu;
                                int v0, v1;
                                ai65nl_decode_pair_i(code, &v0, &v1);
                                wh[h * 64 + 2 * p + 0] = (float) v0 * dr;
                                wh[h * 64 + 2 * p + 1] = (float) v1 * dr;
                            }
                        }
                    }
                }
            }
            propagate_ldlq_128(ch, wh_blk);
        }
        return true;
    }

    // Exact within-span Schur-weighted scale refit (accounting for ch0 -> ch1 coupling G01 when sc_n == 2,
    // FP16 rounding, and monotone weighted-objective acceptance). Shared by AIF25_V3 and AIF35_V3!
    auto refit_span_scale_joint = [&](int64_t sp, int sc_n,
                                      const std::vector<float> & q_all,
                                      std::vector<float> & d_row,
                                      std::vector<uint16_t> & d_all,
                                      int64_t n_span) {
        const int64_t ch0  = sp * sc_n;
        const int64_t col0 = ch0 * 128;
        const int64_t col1 = col0 + 128;
        const float * G_loc = nullptr;
        int64_t G_stride = 128;
        if (sc_n == 2) {
            if (plan && plan->is_diag_only && plan->rb == 256 && !plan->G01_diag.empty()) {
                G_loc    = plan->G01_diag.data() + (size_t) sp * 128u * 128u;
                G_stride = 128;
            } else if (plan && !plan->U_rot.empty()) {
                G_loc    = plan->U_rot.data() + (size_t) col0 * (size_t) K + (size_t) col1;
                G_stride = K;
            } else if (U_rot_legacy) {
                G_loc    = U_rot_legacy + (size_t) col0 * (size_t) K + (size_t) col1;
                G_stride = K;
            }
        }
        double qg[128], q1_eff[128], y1_eff[128];
        for (int64_t r = 0; r < M; ++r) {
            const float d_old_f = d_row[(size_t) r];
            if (!(d_old_f > 0.0f) || !std::isfinite(d_old_f)) {
                d_all[(size_t) r * (size_t) n_span + (size_t) sp] = 0u;
                d_row[(size_t) r] = 0.0f;
                continue;
            }
            uint16_t old_u16 = cpu_f32_to_f16(d_old_f);
            if ((old_u16 & 0x7FFFu) >= 0x7C00u) old_u16 = (uint16_t) ((old_u16 & 0x8000u) | 0x7BFFu);
            const double d_old_q = (double) ai4_fp16_to_fp32(old_u16);

            const float * q0 = q_all.data() + (size_t) r * (size_t) K + (size_t) col0;
            const float * y0 = Y.data()     + (size_t) r * (size_t) K + (size_t) col0;

            if (sc_n == 2) {
                const float * q1 = q0 + 128;
                const float * y1 = y0 + 128;
                if (G_loc) {
                    for (int c = 0; c < 128; ++c) qg[c] = 0.0;
                    for (int b = 0; b < 128; ++b) {
                        const double qb = (double) q0[b];
                        const float * gb = G_loc + (size_t) b * (size_t) G_stride;
                        for (int c = 0; c < 128; ++c) qg[c] += qb * (double) gb[c];
                    }
                    for (int c = 0; c < 128; ++c) {
                        q1_eff[c] = (double) q1[c] + qg[c];
                        y1_eff[c] = (double) y1[c] + (double) d_old_f * qg[c];
                    }
                } else {
                    for (int c = 0; c < 128; ++c) {
                        q1_eff[c] = (double) q1[c];
                        y1_eff[c] = (double) y1[c];
                    }
                }
            }

            double num = 0.0, den = 0.0;
            if (plan && opts.hess_scale) {
                const float * S0 = plan->S_ch.data() + (size_t) ch0 * 128u * 128u;
                for (int i = 0; i < 128; ++i) {
                    double sy = 0.0, sq = 0.0;
                    const float * Si = S0 + (size_t) i * 128u;
                    for (int j = 0; j < 128; ++j) {
                        sy += (double) Si[j] * (double) y0[j];
                        sq += (double) Si[j] * (double) q0[j];
                    }
                    num += (double) q0[i] * sy;
                    den += (double) q0[i] * sq;
                }
                if (sc_n == 2) {
                    const float * S1 = plan->S_ch.data() + (size_t) (ch0 + 1) * 128u * 128u;
                    for (int i = 0; i < 128; ++i) {
                        double sy = 0.0, sq = 0.0;
                        const float * Si = S1 + (size_t) i * 128u;
                        for (int j = 0; j < 128; ++j) {
                            sy += (double) Si[j] * y1_eff[j];
                            sq += (double) Si[j] * q1_eff[j];
                        }
                        num += q1_eff[i] * sy;
                        den += q1_eff[i] * sq;
                    }
                }
            } else {
                for (int i = 0; i < 128; ++i) {
                    num += (double) y0[i] * (double) q0[i];
                    den += (double) q0[i] * (double) q0[i];
                }
                if (sc_n == 2) {
                    for (int i = 0; i < 128; ++i) {
                        num += y1_eff[i] * q1_eff[i];
                        den += q1_eff[i] * q1_eff[i];
                    }
                }
            }

            double df = (den > 1e-18 && num > 0.0) ? (num / den) : d_old_q;
            if (!std::isfinite(df) || df < 0.0) df = 0.0;
            uint16_t cand_u16 = cpu_f32_to_f16((float) df);
            if ((cand_u16 & 0x7FFFu) >= 0x7C00u) cand_u16 = (uint16_t) ((cand_u16 & 0x8000u) | 0x7BFFu);
            const double d_cand_q = (double) ai4_fp16_to_fp32(cand_u16);

            // Evaluate exact weighted objective delta J(d) - const = d*(d*den - 2*num) on FP16 scales!
            const double obj_old  = d_old_q  * (d_old_q  * den - 2.0 * num);
            const double obj_cand = d_cand_q * (d_cand_q * den - 2.0 * num);
            const uint16_t chosen_u16 = (d_cand_q > 0.0 && obj_cand <= obj_old) ? cand_u16 : old_u16;
            d_all[(size_t) r * (size_t) n_span + (size_t) sp] = chosen_u16;
            d_row[(size_t) r] = ai4_fp16_to_fp32(chosen_u16);
        }
    };

    if (ggml_is_aif25_v3(type)) {
        const int span = ggml_aif25_v3_span(type);
        const int sc_n = span / 128; // 2 for AIF25_V3, 1 for AIF25_V3_128
        const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
        const int64_t n_span = K / span;

        cpu_aif25_ws ws;
        std::vector<float>    q_all((size_t) M * (size_t) K, 0.0f);
        std::vector<uint16_t> d_all((size_t) M * (size_t) n_span, 0u);
        std::vector<float>    wh_blk((size_t) M * 128u, 0.0f);

        const int n_passes = std::max(1, std::min(2, opts.refine_passes));

        for (int64_t sp = 0; sp < n_span; ++sp) {
            // Save Y[:, sp*span .. (sp+1)*span] entering this span (for clean 2-pass scale refinement!)
            std::vector<float> Y_span_in((size_t) M * (size_t) span);
            for (int64_t r = 0; r < M; ++r) {
                memcpy(Y_span_in.data() + (size_t) r * (size_t) span,
                       Y.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span,
                       (size_t) span * sizeof(float));
            }

            // Initialize per-row scale d_cur from RMS of Y_span_in
            std::vector<float> d_row((size_t) M, 0.0f);
            for (int64_t r = 0; r < M; ++r) {
                const float * ys = Y_span_in.data() + (size_t) r * (size_t) span;
                double e2 = 0.0;
                for (int i = 0; i < span; ++i) e2 += (double) ys[i] * (double) ys[i];
                const float rrms = (float) std::sqrt(e2 / (double) span);
                d_row[(size_t) r] = (rrms > 1e-18f && std::isfinite(rrms)) ? ((rrms * 1.05f) / CPU_IH3_RMS_Q) : 0.0f;
            }

            for (int pass = 0; pass < n_passes; ++pass) {
                // Restore Y[:, sp*span .. (sp+1)*span] for this span pass
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Y.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span,
                           Y_span_in.data() + (size_t) r * (size_t) span,
                           (size_t) span * sizeof(float));
                }

                for (int c_in = 0; c_in < sc_n; ++c_in) {
                    const int64_t ch = sp * sc_n + c_in;
                    for (int64_t g = 0; g < n_slabs; ++g) {
                        uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                        for (int r = 0; r < 16; ++r) {
                            const int64_t row = g * 16 + r;
                            const float dc = d_row[(size_t) row];
                            float * q_dst = q_all.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            float * wh = wh_blk.data() + (size_t) row * 128u;
                            if (dc <= 0.0f) {
                                memset(q_dst, 0, 128 * sizeof(float));
                                memset(wh, 0, 128 * sizeof(float));
                                memset(blk + 32u + (size_t) c_in * 640u + (size_t) r * 40u, 0, 40u);
                                continue;
                            }
                            const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            uint16_t st64[64];
                            cpu_aif25_encode_chunk128(ws, y128, dc, plan, ch, opts, st64, q_dst);
                            cpu_aif25_pack_10w(st64, blk + 32u + (size_t) c_in * 640u + (size_t) r * 40u);
                            for (int i = 0; i < 128; ++i) wh[i] = dc * q_dst[i];
                        }
                    }

                    // Propagate intra-span error (ch0 -> ch1 ONLY) during span passes; defer cross-span
                    // feedback until after the span's final FP16 scale refit so future spans see exact error.
                    if (c_in == 0 && sc_n == 2) {
                        propagate_ldlq_128_range(ch, sp * span + 128, (sp + 1) * span, wh_blk);
                    }
                }

                // Exact coupled Schur-weighted span scale refit (accounts for ch0 -> ch1 G01 coupling)!
                refit_span_scale_joint(sp, sc_n, q_all, d_row, d_all, n_span);
            }

            // Write final FP16 span scales and propagate ALL chunks in this span to future spans [(sp+1)*span .. K)
            // using the exact final FP16 scale!
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    dh[r] = d_all[(size_t) row * (size_t) n_span + (size_t) sp];
                }
            }
            const int64_t next_span_col = (sp + 1) * span;
            if (next_span_col < K) {
                for (int c_in = 0; c_in < sc_n; ++c_in) {
                    const int64_t ch = sp * sc_n + c_in;
                    for (int64_t r = 0; r < M; ++r) {
                        const float df = ai4_fp16_to_fp32(d_all[(size_t) r * (size_t) n_span + (size_t) sp]);
                        const float * qc = q_all.data() + (size_t) r * (size_t) K + (size_t) ch * 128u;
                        float * wh = wh_blk.data() + (size_t) r * 128u;
                        for (int i = 0; i < 128; ++i) wh[i] = df * qc[i];
                    }
                    propagate_ldlq_128_range(ch, next_span_col, K, wh_blk);
                }
            }
        }
        return true;
    }

    if (ggml_is_aif35_v3(type)) {
        const int span = ggml_aif35_v3_span(type);
        const int sc_n = span / 128; // 2 for AIF35_V3, 1 for AIF35_V3_128
        const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        const int64_t n_span = K / span;

        cpu_aif35_ws ws;
        std::vector<float>    q_all((size_t) M * (size_t) K, 0.0f);
        std::vector<uint16_t> d_all((size_t) M * (size_t) n_span, 0u);
        std::vector<float>    wh_blk((size_t) M * 128u, 0.0f);

        const int n_passes = std::max(1, std::min(2, opts.refine_passes));

        for (int64_t sp = 0; sp < n_span; ++sp) {
            std::vector<float> Y_span_in((size_t) M * (size_t) span);
            for (int64_t r = 0; r < M; ++r) {
                memcpy(Y_span_in.data() + (size_t) r * (size_t) span,
                       Y.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span,
                       (size_t) span * sizeof(float));
            }

            std::vector<float> d_row((size_t) M, 0.0f);
            for (int64_t r = 0; r < M; ++r) {
                const float * ys = Y_span_in.data() + (size_t) r * (size_t) span;
                double e2 = 0.0;
                for (int i = 0; i < span; ++i) e2 += (double) ys[i] * (double) ys[i];
                const float rrms = (float) std::sqrt(e2 / (double) span);
                d_row[(size_t) r] = (rrms > 1e-18f && std::isfinite(rrms)) ? ((rrms * 1.05f) / CPU_IH4_RMS_Q) : 0.0f;
            }

            for (int pass = 0; pass < n_passes; ++pass) {
                for (int64_t r = 0; r < M; ++r) {
                    memcpy(Y.data() + (size_t) r * (size_t) K + (size_t) sp * (size_t) span,
                           Y_span_in.data() + (size_t) r * (size_t) span,
                           (size_t) span * sizeof(float));
                }

                for (int c_in = 0; c_in < sc_n; ++c_in) {
                    const int64_t ch = sp * sc_n + c_in;
                    for (int64_t g = 0; g < n_slabs; ++g) {
                        uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                        for (int r = 0; r < 16; ++r) {
                            const int64_t row = g * 16 + r;
                            const float dc = d_row[(size_t) row];
                            float * q_dst = q_all.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            float * wh = wh_blk.data() + (size_t) row * 128u;
                            if (dc <= 0.0f) {
                                memset(q_dst, 0, 128 * sizeof(float));
                                memset(wh, 0, 128 * sizeof(float));
                                memset(blk + 32u + (size_t) c_in * 896u + (size_t) r * 56u, 0, 56u);
                                continue;
                            }
                            const float * y128 = Y.data() + (size_t) row * (size_t) K + (size_t) ch * 128u;
                            uint16_t st64[64];
                            cpu_aif35_encode_chunk128(ws, y128, dc, plan, ch, opts, st64, q_dst);
                            cpu_aif35_pack_14w(st64, blk + 32u + (size_t) c_in * 896u + (size_t) r * 56u);
                            for (int i = 0; i < 128; ++i) wh[i] = dc * q_dst[i];
                        }
                    }

                    // Propagate intra-span error (ch0 -> ch1 ONLY) during span passes; defer cross-span
                    // feedback until after the span's final FP16 scale refit so future spans see exact error.
                    if (c_in == 0 && sc_n == 2) {
                        propagate_ldlq_128_range(ch, sp * span + 128, (sp + 1) * span, wh_blk);
                    }
                }

                // Exact coupled Schur-weighted span scale refit (accounts for ch0 -> ch1 G01 coupling)!
                refit_span_scale_joint(sp, sc_n, q_all, d_row, d_all, n_span);
            }

            // Write final FP16 span scales and propagate ALL chunks in this span to future spans [(sp+1)*span .. K)
            // using the exact final FP16 scale!
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                for (int r = 0; r < 16; ++r) {
                    const int64_t row = g * 16 + r;
                    dh[r] = d_all[(size_t) row * (size_t) n_span + (size_t) sp];
                }
            }
            const int64_t next_span_col = (sp + 1) * span;
            if (next_span_col < K) {
                for (int c_in = 0; c_in < sc_n; ++c_in) {
                    const int64_t ch = sp * sc_n + c_in;
                    for (int64_t r = 0; r < M; ++r) {
                        const float df = ai4_fp16_to_fp32(d_all[(size_t) r * (size_t) n_span + (size_t) sp]);
                        const float * qc = q_all.data() + (size_t) r * (size_t) K + (size_t) ch * 128u;
                        float * wh = wh_blk.data() + (size_t) r * 128u;
                        for (int i = 0; i < 128; ++i) wh[i] = df * qc[i];
                    }
                    propagate_ldlq_128_range(ch, next_span_col, K, wh_blk);
                }
            }
        }
        return true;
    }

    if (ai4_v3_is_aitk_type(type)) {
        const int kbits = ai4_v3_aitk_k(type);
        const int units = ai4_v3_aitk_units(type);
        const uint32_t C_mul = ai4_v3_aitk_mul(type);
        const int span = units * 128;
        if (kbits == 0 || units == 0 || (K % span) != 0) return false;

        const int64_t n_span = K / span;
        const size_t blk_b = (size_t) AI4V2_BLOCK_BYTES_N(kbits, units);
        const int tw = AIK_TILE_WORDS(kbits);
        const int G = 1 << (16 - kbits);
        const int n_trans = 1 << kbits;
        const uint32_t sym_mask = (uint32_t) (n_trans - 1);
        const float rms_1mad = 37.018f;

        // Precompute aik_level_u8[65536] (in 0..255, value = lv - 128) for fast CPU encode!
        std::vector<uint8_t> lv_u8(65536u);
        for (uint32_t s = 0; s < 65536u; ++s) {
            lv_u8[s] = (uint8_t) (aik_level_c(s, C_mul) + 128);
        }

        std::vector<float> cur((size_t) G), nxt((size_t) G);
        std::vector<uint8_t> arg(128u * (size_t) G);

        // Exact ROLL=64 2-pass circular pinned Viterbi for one 16x8 tile (128 weights, matches GPU bit-for-bit!)
        auto encode_tile128 = [&](const float tgt128[128], const float d16[16], float q128_out[128], uint32_t wd_out[20]) {
            const float INF = 1e30f;
            auto run_step = [&](int n, uint8_t * arg_row) {
                const int r = n >> 3;
                const float dr = d16[r];
                const float tv = tgt128[n];
                float em[256];
                for (int lv = 0; lv < 256; ++lv) {
                    const float diff = dr * (float) (lv - 128) - tv;
                    em[lv] = diff * diff;
                }
                for (int gn = 0; gn < G; ++gn) {
                    float best = INF;
                    uint8_t b_hi = 0;
                    for (int hi = 0; hi < n_trans; ++hi) {
                        const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) gn;
                        const float c = cur[s >> kbits] + em[lv_u8[s]];
                        if (c < best) { best = c; b_hi = (uint8_t) hi; }
                    }
                    nxt[(size_t) gn] = best;
                    if (arg_row) arg_row[(size_t) gn] = b_hi;
                }
                cur.swap(nxt);
                // Deterministic rebase every 16 steps (identical on CPU & GPU!)
                if ((n & 15) == 15) {
                    const float ref = cur[0];
                    if (ref < 1e20f && ref > -1e20f) {
                        for (int gn = 0; gn < G; ++gn) cur[(size_t) gn] -= ref;
                    }
                }
            };

            // Pass 1: 192 steps (128 + ROLL=64 lookahead), store arg for t in [128..191] -> backtrack to exact bnd_g at n=0
            std::fill(cur.begin(), cur.end(), 0.0f);
            for (int t = 0; t < 192; ++t) {
                uint8_t * arow = (t >= 128) ? (arg.data() + (size_t) (t - 128) * (size_t) G) : nullptr;
                run_step(t & 127, arow);
            }
            int g_best = 0;
            float best_v = cur[0];
            for (int gn = 1; gn < G; ++gn) {
                if (cur[(size_t) gn] < best_v) { best_v = cur[(size_t) gn]; g_best = gn; }
            }
            int g_cur = g_best;
            for (int t = 63; t >= 0; --t) {
                const uint8_t hi = arg[(size_t) t * (size_t) G + (size_t) g_cur];
                const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) g_cur;
                g_cur = (int) (s >> kbits);
            }
            const int bnd_g = g_cur;

            // Pass 2: 128 steps pinned at st_in = bnd_g and st_out = bnd_g (100% exact circular wrap!)
            std::fill(cur.begin(), cur.end(), INF);
            cur[(size_t) bnd_g] = 0.0f;
            for (int t = 0; t < 128; ++t) {
                run_step(t, arg.data() + (size_t) t * (size_t) G);
            }
            uint8_t sym[128];
            g_cur = bnd_g;
            for (int t = 127; t >= 0; --t) {
                const uint8_t hi = arg[(size_t) t * (size_t) G + (size_t) g_cur];
                const uint32_t s = ((uint32_t) hi << (16 - kbits)) | (uint32_t) g_cur;
                sym[t] = (uint8_t) (s & sym_mask);
                q128_out[t] = (float) ((int) lv_u8[s] - 128);
                g_cur = (int) (s >> kbits);
            }
            // Pack MSB-first into wd_out[0..tw-1] matching aik_get_state() bit-for-bit!
            memset(wd_out, 0, (size_t) tw * sizeof(uint32_t));
            for (int n = 0; n < 128; ++n) {
                const uint32_t sy = (uint32_t) sym[n];
                for (int b = 0; b < kbits; ++b) {
                    if ((sy >> (kbits - 1 - b)) & 1u) {
                        const int pos = n * kbits + b;
                        wd_out[pos >> 5] |= (1u << (31 - (pos & 31)));
                    }
                }
            }
        };

        auto encode_chunk_slabs = [&](const float * src_mat, int64_t src_stride, int64_t src_col0,
                                      const std::vector<float> & d_row,
                                      const float * G_sub8_ch,
                                      std::vector<float> & q_out, std::vector<uint32_t> & wd_out) {
            q_out.assign((size_t) M * 128u, 0.0f);
            wd_out.assign((size_t) n_slabs * 16u * (size_t) tw, 0u);
            for (int64_t g = 0; g < n_slabs; ++g) {
                float d16[16];
                for (int r = 0; r < 16; ++r) d16[r] = d_row[(size_t) (g * 16 + r)];
                if (G_sub8_ch) {
                    // Intra-128 8-column tile-to-tile LDLQ (exact FMTFREEZE 16x8 tile granularity, 0 broken tiles!)
                    float y_work[16 * 128];
                    float w_orig[16 * 128];
                    for (int r = 0; r < 16; ++r) {
                        const float * srow = src_mat + (size_t) (g * 16 + r) * (size_t) src_stride + (size_t) src_col0;
                        memcpy(y_work + r * 128, srow, 128u * sizeof(float));
                        memcpy(w_orig + r * 128, srow, 128u * sizeof(float));
                    }
                    for (int ct = 0; ct < 16; ++ct) {
                        float tgt128[128], q128[128];
                        for (int n = 0; n < 128; ++n) {
                            const int r = n >> 3, c = ct * 8 + (n & 7);
                            tgt128[n] = y_work[r * 128 + c];
                        }
                        uint32_t wtmp[20];
                        encode_tile128(tgt128, d16, q128, wtmp);
                        memcpy(wd_out.data() + ((size_t) g * 16u + (size_t) ct) * (size_t) tw, wtmp, (size_t) tw * sizeof(uint32_t));
                        for (int n = 0; n < 128; ++n) {
                            const int r = n >> 3, c = ct * 8 + (n & 7);
                            q_out[(size_t) (g * 16 + r) * 128u + (size_t) c] = q128[n];
                        }
                        if (ct < 15) {
                            const int c_next = (ct + 1) * 8;
                            for (int r = 0; r < 16; ++r) {
                                const float dr = d16[r];
                                float e8[8];
                                for (int a = 0; a < 8; ++a) {
                                    e8[a] = w_orig[r * 128 + ct * 8 + a] - dr * q128[r * 8 + a];
                                }
                                float * yr = y_work + r * 128;
                                for (int c = c_next; c < 128; ++c) {
                                    float acc = yr[c];
                                    for (int a = 0; a < 8; ++a) {
                                        acc = std::fma(e8[a], G_sub8_ch[(size_t) (ct * 8 + a) * 128u + (size_t) c], acc);
                                    }
                                    yr[c] = acc;
                                }
                            }
                        }
                    }
                } else {
                    for (int ct = 0; ct < 16; ++ct) {
                        float tgt128[128], q128[128];
                        for (int n = 0; n < 128; ++n) {
                            const int r = n >> 3, c = ct * 8 + (n & 7);
                            tgt128[n] = src_mat[(size_t) (g * 16 + r) * (size_t) src_stride + (size_t) (src_col0 + c)];
                        }
                        uint32_t wtmp[20];
                        encode_tile128(tgt128, d16, q128, wtmp);
                        memcpy(wd_out.data() + ((size_t) g * 16u + (size_t) ct) * (size_t) tw, wtmp, (size_t) tw * sizeof(uint32_t));
                        for (int n = 0; n < 128; ++n) {
                            const int r = n >> 3, c = ct * 8 + (n & 7);
                            q_out[(size_t) (g * 16 + r) * 128u + (size_t) c] = q128[n];
                        }
                    }
                }
            }
        };

        auto propagate_ldlq_128_range = [&](int64_t ch, const std::vector<float> & wh_cur, int64_t dst_col0, int64_t dst_col_end) {
            const int64_t col0 = ch * 128;
            const int64_t col_next = col0 + 128;
            const int64_t dst_start = std::max(col_next, dst_col0);
            const int64_t dst_lim = std::min(K, dst_col_end);
            if (dst_start >= dst_lim) return;
            if (plan && plan->is_diag_only) {
                if (plan->rb == 256 && (ch & 1) == 0 && col_next >= dst_start && col_next + 128 <= dst_lim) {
                    const float * G01 = plan->G01_diag.data() + (size_t) (ch / 2) * 128u * 128u;
                    for (int64_t r = 0; r < M; ++r) {
                        const float * wr = W_rot + (size_t) r * (size_t) K + (size_t) col0;
                        const float * wh = wh_cur.data() + (size_t) r * 128u;
                        float * yr = Y.data() + (size_t) r * (size_t) K + (size_t) col_next;
                        for (int b = 0; b < 128; ++b) {
                            const float err = wr[b] - wh[b];
                            const float * gb = G01 + (size_t) b * 128u;
                            for (int c = 0; c < 128; ++c) yr[c] += err * gb[c];
                        }
                    }
                }
            } else {
                const float * U = (plan && !plan->U_rot.empty()) ? plan->U_rot.data() : U_rot_legacy;
                if (U) {
                    const int64_t rem = dst_lim - dst_start;
                    for (int64_t r = 0; r < M; ++r) {
                        const float * wr = W_rot + (size_t) r * (size_t) K + (size_t) col0;
                        const float * wh = wh_cur.data() + (size_t) r * 128u;
                        float * yr = Y.data() + (size_t) r * (size_t) K + (size_t) dst_start;
                        for (int b = 0; b < 128; ++b) {
                            const float err = wr[b] - wh[b];
                            if (err == 0.0f) continue;
                            const float * ub = U + (size_t) (col0 + b) * (size_t) K + (size_t) dst_start;
                            for (int64_t c = 0; c < rem; ++c) yr[c] += err * ub[c];
                        }
                    }
                }
            }
        };

        std::vector<float> q_all((size_t) M * (size_t) K, 0.0f);
        std::vector<uint16_t> d_all((size_t) M * (size_t) n_span, 0u);
        std::vector<float> d_row((size_t) M, 0.0f);
        std::vector<float> wh_blk((size_t) M * 128u, 0.0f);
        std::vector<float> Y_span_save((size_t) M * (size_t) span, 0.0f);
        std::vector<float> q_best, q_cand;
        std::vector<uint32_t> wd_best, wd_cand;

        const bool has_hess = (plan != nullptr) || (U_rot_legacy != nullptr);
        const bool use_blk8 = ai4_v3_plan_prefers_aitk_blk8(plan, opts);
        const int n_passes = std::max(1, std::min(2, opts.refine_passes));

        for (int64_t sp = 0; sp < n_span; ++sp) {
            const int64_t sp_col0 = sp * span;
            const int64_t sp_col_end = sp_col0 + span;
            for (int64_t r = 0; r < M; ++r) {
                memcpy(Y_span_save.data() + (size_t) r * (size_t) span,
                       Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                       (size_t) span * sizeof(float));
                double s2 = 0.0;
                for (int i = 0; i < span; ++i) {
                    const double v = (double) Y_span_save[(size_t) r * (size_t) span + (size_t) i];
                    s2 += v * v;
                }
                const float rms = (float) std::sqrt(s2 / (double) span);
                const float smul_init = (kbits == 5) ? 1.12f : 1.0f;
                const uint16_t du = (rms > 1e-12f) ? cpu_f32_to_f16((rms * smul_init) / rms_1mad) : 0u;
                d_row[(size_t) r] = ai4_fp16_to_fp32(du);
            }

            for (int pass = 0; pass < n_passes; ++pass) {
                if (pass > 0) {
                    for (int64_t r = 0; r < M; ++r) {
                        memcpy(Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0,
                               Y_span_save.data() + (size_t) r * (size_t) span,
                               (size_t) span * sizeof(float));
                    }
                }

                for (int c_in = 0; c_in < units; ++c_in) {
                    const int64_t ch = sp * units + c_in;
                    const float * G_sub8_ch = use_blk8 ? (plan->G_sub8.data() + (size_t) ch * 128u * 128u) : nullptr;
                    encode_chunk_slabs(Y.data(), K, ch * 128, d_row, G_sub8_ch, q_best, wd_best);

                    // Optional intra-128 MM-Viterbi proximal polish on exact S_ch (only when blk8 is NOT active)
                    if (!use_blk8 && plan && !plan->S_ch.empty() && opts.mm_iters > 0 &&
                        (opts.ldlq_mode == AI4_V3_LDLQ_MM_VITERBI || opts.ldlq_mode == AI4_V3_LDLQ_AUTO || opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8)) {
                        const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
                        const float inv_lam = 1.0f / std::max(1e-12f, plan->S_lam_max[(size_t) ch]);
                        std::vector<float> E_best((size_t) M * 128u), G_best((size_t) M * 128u), Z((size_t) M * 128u);
                        for (int it = 0; it < opts.mm_iters; ++it) {
                            const float cap = (it == 0) ? (inv_lam / 0.85f) : (inv_lam * 4.0f);
                            for (int64_t r = 0; r < M; ++r) {
                                const float dr = d_row[(size_t) r];
                                const float * yr = Y.data() + (size_t) r * (size_t) K + (size_t) ch * 128u;
                                const float * qb = q_best.data() + (size_t) r * 128u;
                                float * er = E_best.data() + (size_t) r * 128u;
                                for (int i = 0; i < 128; ++i) er[i] = dr * qb[i] - yr[i];
                                float * gr = G_best.data() + (size_t) r * 128u;
                                for (int i = 0; i < 128; ++i) {
                                    double s = 0.0;
                                    const float * Si = S128 + (size_t) i * 128u;
                                    for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) er[j];
                                    gr[i] = (float) s;
                                }
                                double gg = 0.0, gsg = 0.0;
                                for (int i = 0; i < 128; ++i) {
                                    double s = 0.0;
                                    const float * Si = S128 + (size_t) i * 128u;
                                    for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) gr[j];
                                    gg += (double) gr[i] * (double) gr[i];
                                    gsg += (double) gr[i] * s;
                                }
                                float eta = (gsg > 1e-24 && gg > 0.0) ? (float) (gg / gsg) : inv_lam;
                                if (eta > cap) eta = cap;
                                float * zr = Z.data() + (size_t) r * 128u;
                                for (int i = 0; i < 128; ++i) zr[i] = dr * qb[i] - eta * gr[i];
                            }
                            encode_chunk_slabs(Z.data(), 128, 0, d_row, nullptr, q_cand, wd_cand);
                            // Accept per 16-row slab strictly if quadratic Schur error decreases!
                            for (int64_t g = 0; g < n_slabs; ++g) {
                                double loss_b = 0.0, loss_c = 0.0;
                                for (int rr = 0; rr < 16; ++rr) {
                                    const int64_t r = g * 16 + rr;
                                    const float dr = d_row[(size_t) r];
                                    const float * yr = Y.data() + (size_t) r * (size_t) K + (size_t) ch * 128u;
                                    const float * er = E_best.data() + (size_t) r * 128u;
                                    const float * gr = G_best.data() + (size_t) r * 128u;
                                    const float * qc = q_cand.data() + (size_t) r * 128u;
                                    float ec[128];
                                    for (int i = 0; i < 128; ++i) {
                                        loss_b += (double) er[i] * (double) gr[i];
                                        ec[i] = dr * qc[i] - yr[i];
                                    }
                                    for (int i = 0; i < 128; ++i) {
                                        double s = 0.0;
                                        const float * Si = S128 + (size_t) i * 128u;
                                        for (int j = 0; j < 128; ++j) s += (double) Si[j] * (double) ec[j];
                                        loss_c += (double) ec[i] * s;
                                    }
                                }
                                if (loss_c < loss_b) {
                                    memcpy(q_best.data() + (size_t) g * 16u * 128u,
                                           q_cand.data() + (size_t) g * 16u * 128u,
                                           16u * 128u * sizeof(float));
                                    memcpy(wd_best.data() + (size_t) g * 16u * (size_t) tw,
                                           wd_cand.data() + (size_t) g * 16u * (size_t) tw,
                                           16u * (size_t) tw * sizeof(uint32_t));
                                }
                            }
                        }
                    }

                    // Store q_best into q_all and wd_best into dst
                    for (int64_t g = 0; g < n_slabs; ++g) {
                        uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                        uint32_t * wdst = reinterpret_cast<uint32_t *>(blk + AI4U_SCALE_BYTES + (size_t) c_in * 16u * (size_t) AI4U_TILE_BYTES(kbits));
                        memcpy(wdst, wd_best.data() + (size_t) g * 16u * (size_t) tw, 16u * (size_t) tw * sizeof(uint32_t));
                        for (int rr = 0; rr < 16; ++rr) {
                            const int64_t row = g * 16 + rr;
                            const float * qb = q_best.data() + (size_t) row * 128u;
                            memcpy(q_all.data() + (size_t) row * (size_t) K + (size_t) ch * 128u, qb, 128u * sizeof(float));
                            const float df = d_row[(size_t) row];
                            float * wh = wh_blk.data() + (size_t) row * 128u;
                            for (int i = 0; i < 128; ++i) wh[i] = df * qb[i];
                        }
                    }

                    // Propagate inter-128 LDLQ strictly WITHIN the current span [ch*128+128 .. sp_col_end) during passes!
                    // (Cross-span propagation to [sp_col_end .. K) runs for ALL units after the final scale refit!)
                    if (has_hess && c_in < units - 1) {
                        propagate_ldlq_128_range(ch, wh_blk, (ch + 1) * 128, sp_col_end);
                    }
                }

                // Refit span scale dh[r] across all `units` chunks using exact Schur/Hessian-weighted formula!
                for (int64_t r = 0; r < M; ++r) {
                    if (d_row[(size_t) r] <= 0.0f) {
                        d_all[(size_t) r * (size_t) n_span + (size_t) sp] = 0u;
                        continue;
                    }
                    const float * qsp = q_all.data() + (size_t) r * (size_t) K + (size_t) sp_col0;
                    const float * ysp = Y.data() + (size_t) r * (size_t) K + (size_t) sp_col0;
                    double num = 0.0, den = 0.0;
                    if (plan && opts.hess_scale && !plan->S_ch.empty()) {
                        for (int c_in = 0; c_in < units; ++c_in) {
                            const int64_t ch = sp * units + c_in;
                            const float * S128 = plan->S_ch.data() + (size_t) ch * 128u * 128u;
                            const float * qc = qsp + c_in * 128;
                            const float * yc = ysp + c_in * 128;
                            for (int i = 0; i < 128; ++i) {
                                double sy = 0.0, sq = 0.0;
                                const float * Si = S128 + (size_t) i * 128u;
                                for (int j = 0; j < 128; ++j) {
                                    sy += (double) Si[j] * (double) yc[j];
                                    sq += (double) Si[j] * (double) qc[j];
                                }
                                num += (double) qc[i] * sy;
                                den += (double) qc[i] * sq;
                            }
                        }
                    } else {
                        for (int i = 0; i < span; ++i) {
                            num += (double) ysp[i] * (double) qsp[i];
                            den += (double) qsp[i] * (double) qsp[i];
                        }
                    }
                    float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : d_row[(size_t) r];
                    if (!std::isfinite(df)) df = 0.0f;
                    uint16_t du = cpu_f32_to_f16(df);
                    if ((du & 0x7FFFu) >= 0x7C00u) du = (uint16_t) ((du & 0x8000u) | 0x7BFFu);
                    d_all[(size_t) r * (size_t) n_span + (size_t) sp] = du;
                    d_row[(size_t) r] = ai4_fp16_to_fp32(du);
                }
            }

            // Write final FP16 span scales & propagate ALL `units` chunks of this span using the FINAL scale to [sp_col_end .. K)!
            for (int64_t g = 0; g < n_slabs; ++g) {
                uint8_t * blk = dst + (size_t) g * sb + (size_t) sp * blk_b;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                for (int rr = 0; rr < 16; ++rr) {
                    const int64_t row = g * 16 + rr;
                    dh[rr] = d_all[(size_t) row * (size_t) n_span + (size_t) sp];
                }
            }
            if (has_hess && sp_col_end < K) {
                for (int u = 0; u < units; ++u) {
                    const int64_t ch_u = sp * units + u;
                    for (int64_t row = 0; row < M; ++row) {
                        const float df = d_row[(size_t) row];
                        const float * qu = q_all.data() + (size_t) row * (size_t) K + (size_t) ch_u * 128u;
                        float * wh = wh_blk.data() + (size_t) row * 128u;
                        for (int i = 0; i < 128; ++i) wh[i] = df * qu[i];
                    }
                    propagate_ldlq_128_range(ch_u, wh_blk, sp_col_end, K);
                }
            }
        }
        return true;
    }
    return false;
}

bool ai4_v3_cpu_encode_tensor_ex(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst, size_t dst_nbytes) {
    if (!W || !dst || M <= 0 || K <= 0) return false;
    const size_t need = ai4_v3_tensor_nbytes(type, M, K);
    if (need == 0 || dst_nbytes != need) return false;

    if (!ai4_v3_is_v3_type(type)) {
        std::vector<float> W_scaled;
        const float * src = W;
        if (pis) {
            W_scaled.resize((size_t) M * (size_t) K);
            for (int64_t r = 0; r < M; ++r)
                for (int64_t c = 0; c < K; ++c)
                    W_scaled[(size_t) r * (size_t) K + (size_t) c] = W[(size_t) r * (size_t) K + (size_t) c] / pis[c];
            src = W_scaled.data();
        }
        return ggml_quantize_chunk(type, src, dst, 0, M, K, nullptr) == dst_nbytes;
    }

    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }

    if (!plan && !ai4_v3_is_aitk_type(type)) {
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        const int64_t n_slabs = M / 16;
        std::vector<float> slab_buf((size_t) 16 * (size_t) K);
        for (int64_t g = 0; g < n_slabs; ++g) {
            const float * wslab = W + (size_t) g * 16u * (size_t) K;
            const float * use_w = wslab;
            if (pis) {
                for (int r = 0; r < 16; ++r)
                    for (int64_t c = 0; c < K; ++c)
                        slab_buf[(size_t) r * (size_t) K + (size_t) c] = wslab[(size_t) r * (size_t) K + (size_t) c] * pis_inv[(size_t) c];
                use_w = slab_buf.data();
            }
            uint8_t * dslab = dst + (size_t) g * sb;
            bool ok = false;
            if (ggml_is_aif25_v3(type))            ok = ggml_aif25_v3_quantize_slab(type, use_w, K, dslab, sb);
            else if (ggml_is_aif35_v3(type))       ok = ggml_aif35_v3_quantize_slab(type, use_w, K, dslab, sb);
            else if (type == GGML_TYPE_AI65NL)     ok = ggml_ai65nl_quantize_slab(use_w, K, dslab, sb);
            if (!ok) return false;
        }
        return true;
    }

    std::vector<float> W_rot((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, ai4_v3_rot_size(type, K), pis ? pis_inv.data() : nullptr);
    return cpu_encode_rotated_ex(type, W_rot.data(), M, K, plan, nullptr, opts, dst, dst_nbytes);
}

bool ai4_v3_cpu_encode_tensor(
        ggml_type type,
        const float * W, int64_t M, int64_t K,
        const float * U_rot,
        const float * pis,
        uint8_t * dst, size_t dst_nbytes) {
    if (!U_rot) {
        ai4_v3_encode_opts opts;
        return ai4_v3_cpu_encode_tensor_ex(type, W, M, K, nullptr, pis, opts, dst, dst_nbytes);
    }
    if (!W || !dst || M <= 0 || K <= 0 || !ai4_v3_is_v3_type(type)) return false;
    std::vector<float> pis_inv;
    if (pis) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis[c] != 0.0f) ? (1.0f / pis[c]) : 1.0f;
    }
    std::vector<float> W_rot((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W, W_rot.data(), M, K, ai4_v3_rot_size(type, K), pis ? pis_inv.data() : nullptr);
    ai4_v3_encode_opts opts;
    opts.ldlq_mode = AI4_V3_LDLQ_BLK128;
    opts.mm_iters = 0;
    opts.hess_scale = false;
    opts.refine_passes = 1;
    return cpu_encode_rotated_ex(type, W_rot.data(), M, K, nullptr, U_rot, opts, dst, dst_nbytes);
}

ai4_v3_verify_stats ai4_v3_verify_dequant_cpu(
        ggml_type type,
        const float * W_ref,
        const uint8_t * encoded, size_t encoded_nbytes,
        int64_t M, int64_t K,
        double min_cos_thresh,
        bool check_all_slabs) {
    ai4_v3_verify_stats st;
    st.nbytes = encoded_nbytes;
    const size_t expected = ai4_v3_tensor_nbytes(type, M, K);
    if (!W_ref || !encoded || expected == 0 || encoded_nbytes != expected) return st;

    const double max_rel_rmse = std::min(
        0.90,
        std::max(0.55, 1.6 * std::sqrt(std::max(0.0, 1.0 - std::max(0.0, min_cos_thresh) * std::max(0.0, min_cos_thresh)))));

    if (ai4_v3_is_v3_type(type)) {
        if (ggml_is_aif25_v3(type)) {
            if (!ggml_aif25_v3_validate_data(type, encoded, encoded_nbytes)) return st;
        } else if (ggml_is_aif35_v3(type)) {
            if (!ggml_aif35_v3_validate_data(type, encoded, encoded_nbytes)) return st;
        } else {
            if (!ggml_validate_row_data(type, encoded, encoded_nbytes)) return st;
        }

        const int64_t n_slabs = M / 16;
        std::vector<int64_t> slabs;
        if (check_all_slabs || n_slabs <= 6) {
            for (int64_t g = 0; g < n_slabs; ++g) slabs.push_back(g);
        } else {
            slabs.push_back(0);
            slabs.push_back(n_slabs / 2);
            slabs.push_back(n_slabs - 1);
        }

        std::vector<float> deq((size_t) 16 * (size_t) K);
        double total_sig = 0.0, total_err = 0.0;
        double worst_cos = 1.0;
        bool has_asym_zero = false;

        for (int64_t g : slabs) {
            if (!ggml_ai4_dequantize_slab(type, encoded, K, g, deq.data())) return st;
            const float * ref = W_ref + (size_t) g * 16u * (size_t) K;
            double s_sig = 0.0, s_err = 0.0, s_dot = 0.0, s_deq = 0.0;
            for (size_t i = 0; i < (size_t) 16 * (size_t) K; ++i) {
                if (!std::isfinite(ref[i]) || !std::isfinite(deq[i])) { ++st.nan_count; continue; }
                const double r = (double) ref[i];
                const double d = (double) deq[i];
                const double e = r - d;
                s_sig += r * r; s_deq += d * d; s_dot += r * d; s_err += e * e;
            }
            total_sig += s_sig;
            total_err += s_err;
            double cos_s = 0.0;
            if (s_sig == 0.0 && s_deq == 0.0) {
                cos_s = 1.0;
            } else if (s_sig > 0.0 && s_deq > 0.0) {
                cos_s = s_dot / std::sqrt(s_sig * s_deq);
            } else {
                // Exactly one of reference/decoded slab energy is zero -> unconditional hard failure!
                cos_s = 0.0;
                has_asym_zero = true;
            }
            if (!std::isfinite(cos_s)) { ++st.nan_count; cos_s = 0.0; }
            if (cos_s < worst_cos) worst_cos = cos_s;
        }
        st.min_cos  = worst_cos;
        st.rel_rmse = (total_sig > 0.0) ? std::sqrt(total_err / total_sig) : ((total_err > 0.0) ? INFINITY : 0.0);
        st.sqnr_db  = (total_err > 1e-30 && total_sig > 0.0) ? 10.0 * std::log10(total_sig / total_err) : ((total_err == 0.0) ? 99.0 : -99.0);
        st.ok       = (st.nan_count == 0) && !has_asym_zero &&
                      std::isfinite(st.min_cos) && std::isfinite(st.rel_rmse) &&
                      (st.min_cos >= min_cos_thresh) && (st.rel_rmse <= max_rel_rmse);
        return st;
    }

    const ggml_type_traits * tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) return st;
    const size_t row_b = ggml_row_size(type, K);
    std::vector<float> deq((size_t) K);
    double total_sig = 0.0, total_err = 0.0, total_dot = 0.0, total_deq = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        tr->to_float(encoded + (size_t) r * row_b, deq.data(), K);
        const float * ref = W_ref + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            if (!std::isfinite(ref[c]) || !std::isfinite(deq[(size_t) c])) { ++st.nan_count; continue; }
            const double rv = (double) ref[c], dv = (double) deq[(size_t) c];
            total_sig += rv * rv; total_deq += dv * dv; total_dot += rv * dv; total_err += (rv - dv) * (rv - dv);
        }
    }
    bool has_asym_zero = false;
    if (total_sig == 0.0 && total_deq == 0.0) {
        st.min_cos = 1.0;
    } else if (total_sig > 0.0 && total_deq > 0.0) {
        st.min_cos = total_dot / std::sqrt(total_sig * total_deq);
    } else {
        st.min_cos = 0.0;
        has_asym_zero = true;
    }
    st.rel_rmse = (total_sig > 0.0) ? std::sqrt(total_err / total_sig) : ((total_err > 0.0) ? INFINITY : 0.0);
    st.sqnr_db  = (total_err > 1e-30 && total_sig > 0.0) ? 10.0 * std::log10(total_sig / total_err) : ((total_err == 0.0) ? 99.0 : -99.0);
    st.ok       = (st.nan_count == 0) && !has_asym_zero &&
                  std::isfinite(st.min_cos) && std::isfinite(st.rel_rmse) &&
                  (st.min_cos >= min_cos_thresh) && (st.rel_rmse <= max_rel_rmse);
    return st;
}
