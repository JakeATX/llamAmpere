#include "amp_tape_hc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(expr) do {                                                                 \
    cudaError_t err__ = (expr);                                                               \
    if (err__ != cudaSuccess) {                                                               \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                     cudaGetErrorString(err__));                                              \
        std::exit(1);                                                                         \
    }                                                                                         \
} while (0)

#define CHECK_STATUS(expr, expected, msg) do {                                                \
    amp_tape_hc_status st__ = (expr);                                                         \
    if (st__ != (expected)) {                                                                 \
        std::fprintf(stderr, "FAIL [%s] status=%s expected=%s\n",                             \
                     (msg), amp_tape_hc_status_str(st__), amp_tape_hc_status_str(expected));  \
        g_failures++;                                                                         \
    }                                                                                         \
} while (0)

static int g_failures      = 0;
static int g_checks        = 0;
static int g_parity_checks = 0;
static int g_adj_checks    = 0;
static int g_zero_checks   = 0;
static double g_op_max_parity  = 0.0;
static double g_op_max_adjoint = 0.0;
static std::string g_op_max_parity_tag;
static std::string g_op_max_adjoint_tag;

static void reset_op_stats() {
    g_op_max_parity  = 0.0;
    g_op_max_adjoint = 0.0;
    g_op_max_parity_tag.clear();
    g_op_max_adjoint_tag.clear();
}

static constexpr double PARITY_TOL  = 1e-4;
static constexpr double ADJOINT_TOL = 1e-4;

template <typename T>
struct DevBuf {
    T * p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t count) : n(count) {
        if (n > 0) CHECK_CUDA(cudaMalloc(&p, n * sizeof(T)));
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;

    void upload(const std::vector<T> & h) {
        if (h.size() != n) {
            std::fprintf(stderr, "upload size mismatch %zu vs %zu\n", h.size(), n);
            std::exit(1);
        }
        if (n > 0) CHECK_CUDA(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void fill_poison() {
        if (n > 0) CHECK_CUDA(cudaMemset(p, 0x7D, n * sizeof(T)));
    }
    std::vector<T> download() const {
        std::vector<T> h(n);
        if (n > 0) CHECK_CUDA(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

static double rel_l2(const std::vector<float> & got, const std::vector<float> & ref) {
    if (got.size() != ref.size()) return std::numeric_limits<double>::infinity();
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return std::numeric_limits<double>::infinity();
        const double d = (double) got[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

static void check_parity(const std::string & name, const std::vector<float> & got, const std::vector<float> & ref) {
    ++g_checks; ++g_parity_checks;
    const double e = rel_l2(got, ref);
    if (e > g_op_max_parity) { g_op_max_parity = e; g_op_max_parity_tag = name; }
    if (!(e <= PARITY_TOL)) {
        std::fprintf(stderr, "FAIL parity %s: rel_l2=%.3e (tol=%.1e)\n", name.c_str(), e, PARITY_TOL);
        ++g_failures;
    }
}

static void check_exact_zero(const std::string & name, const float * data, size_t offset, size_t count) {
    ++g_checks; ++g_zero_checks;
    for (size_t i = 0; i < count; ++i) {
        if (data[offset + i] != 0.0f) {
            std::fprintf(stderr, "FAIL zero %s idx=%zu val=%g\n", name.c_str(), offset + i, data[offset + i]);
            ++g_failures;
            return;
        }
    }
}

static void check_immutable(const std::string & name, const std::vector<float> & after, const std::vector<float> & before) {
    ++g_checks;
    if (after.size() != before.size() || std::memcmp(after.data(), before.data(), before.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL immutable %s: input buffer modified\n", name.c_str());
        ++g_failures;
    }
}

static void check_adjoint(const std::string & name, double lhs, double rhs) {
    ++g_checks; ++g_adj_checks;
    const double denom = std::max({ std::fabs(lhs), std::fabs(rhs), 1e-12 });
    const double err   = std::fabs(lhs - rhs) / denom;
    if (err > g_op_max_adjoint) { g_op_max_adjoint = err; g_op_max_adjoint_tag = name; }
    if (!(err <= ADJOINT_TOL)) {
        std::fprintf(stderr, "FAIL adjoint %s: <g,Jv>=%.8e <J^Tg,v>=%.8e rel=%.3e (tol=%.1e)\n",
                     name.c_str(), lhs, rhs, err, ADJOINT_TOL);
        ++g_failures;
    }
}

static std::vector<float> rand_vec(std::mt19937 & rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float & x : v) x = dist(rng);
    return v;
}

static double dot_fd(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (double) a[i] * (double) b[i];
    return s;
}

static double dot_d(const std::vector<double> & a, const std::vector<double> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

static float silu_deriv_cpu(float x) {
    const float s = 1.0f / (1.0f + std::exp(-std::clamp(x, -40.0f, 40.0f)));
    return s * (1.0f + x * (1.0f - s));
}

// ============================================================================
// Verbatim CPU references from tools/amp-quant/amp_yaqa.cpp:5537-6031
// ============================================================================

static void pre_bwd_cpu(
        const std::vector<float> & x, const std::vector<float> & w, const std::vector<float> & g_out,
        int64_t n_embd, int64_t hc, int64_t T, float scale, bool gated,
        std::vector<float> & gx, std::vector<float> & gw) {
    gx.assign((size_t) (n_embd * hc * T), 0.0f);
    gw.assign(w.size(), 0.0f);
    if (gated) {
        for (int64_t it = 0; it < T; ++it) {
            for (int64_t ih = 0; ih < hc; ++ih) {
                const size_t x_off = (size_t) ((it * hc + ih) * n_embd);
                const size_t d_off = (size_t) (it * n_embd);
                for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                    const float gos = g_out[d_off + (size_t) i0] * scale;
                    const float gv  = std::clamp(w[x_off + (size_t) i0], -40.0f, 40.0f);
                    const float s   = 1.0f / (1.0f + std::exp(-gv));
                    gx[x_off + (size_t) i0] = gos * s;
                    gw[x_off + (size_t) i0] = gos * x[x_off + (size_t) i0] * s * (1.0f - s);
                }
            }
        }
    } else {
        for (int64_t it = 0; it < T; ++it) {
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float w_val = w[(size_t) (it * hc + ih)];
                const size_t x_off = (size_t) ((it * hc + ih) * n_embd);
                const size_t d_off = (size_t) (it * n_embd);
                float dw_acc = 0.0f;
                for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                    const float gos = g_out[d_off + (size_t) i0] * scale;
                    gx[x_off + (size_t) i0] = gos * w_val;
                    dw_acc += gos * x[x_off + (size_t) i0];
                }
                gw[(size_t) (it * hc + ih)] = dw_acc;
            }
        }
    }
}

static std::vector<double> pre_fwd_d(
        const std::vector<double> & x, const std::vector<double> & w,
        int64_t n_embd, int64_t hc, int64_t T, double scale, bool gated) {
    std::vector<double> y((size_t) (n_embd * T), 0.0);
    for (int64_t it = 0; it < T; ++it) {
        for (int64_t i0 = 0; i0 < n_embd; ++i0) {
            double s = 0.0;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const size_t xo = (size_t) ((it * hc + ih) * n_embd + i0);
                double wv = gated ? (1.0 / (1.0 + std::exp(-std::clamp(w[xo], -40.0, 40.0))))
                                  : w[(size_t) (it * hc + ih)];
                s += x[xo] * wv;
            }
            y[(size_t) (it * n_embd + i0)] = scale * s;
        }
    }
    return y;
}

static void post_bwd_cpu(
        const std::vector<float> & x, const std::vector<float> & residual,
        const std::vector<float> & post, const std::vector<float> * comb,
        const std::vector<float> & g_out,
        int64_t n_embd, int64_t hc, int64_t T,
        std::vector<float> & gx, std::vector<float> & gres,
        std::vector<float> & gpost, std::vector<float> & gcomb) {
    gx.assign((size_t) (n_embd * T), 0.0f);
    gpost.assign((size_t) (hc * T), 0.0f);
    gres.assign((size_t) (n_embd * hc * T), 0.0f);
    if (comb) gcomb.assign((size_t) (hc * hc * T), 0.0f);
    for (int64_t it = 0; it < T; ++it) {
        for (int64_t idst = 0; idst < hc; ++idst) {
            const float post_val = post[(size_t) (it * hc + idst)];
            const size_t go_off  = (size_t) ((it * hc + idst) * n_embd);
            const size_t x_off   = (size_t) (it * n_embd);
            float dp = 0.0f;
            for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                const float go = g_out[go_off + (size_t) i0];
                gx[x_off + (size_t) i0] += go * post_val;
                dp += go * x[x_off + (size_t) i0];
            }
            gpost[(size_t) (it * hc + idst)] = dp;
            if (!comb) {
                for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                    gres[go_off + (size_t) i0] += g_out[go_off + (size_t) i0];
                }
            } else {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    const float cv_val = (*comb)[(size_t) ((it * hc + isrc) * hc + idst)];
                    const size_t r_off = (size_t) ((it * hc + isrc) * n_embd);
                    float dc = 0.0f;
                    for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                        const float go = g_out[go_off + (size_t) i0];
                        gres[r_off + (size_t) i0] += go * cv_val;
                        dc += go * residual[r_off + (size_t) i0];
                    }
                    gcomb[(size_t) ((it * hc + isrc) * hc + idst)] += dc;
                }
            }
        }
    }
}

static std::vector<double> post_fwd_d(
        const std::vector<double> & x, const std::vector<double> & residual,
        const std::vector<double> & post, const std::vector<double> * comb,
        int64_t n_embd, int64_t hc, int64_t T) {
    std::vector<double> y((size_t) (n_embd * hc * T), 0.0);
    for (int64_t it = 0; it < T; ++it) {
        for (int64_t idst = 0; idst < hc; ++idst) {
            const double pv = post[(size_t) (it * hc + idst)];
            for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                double s = x[(size_t) (it * n_embd + i0)] * pv;
                if (!comb) {
                    s += residual[(size_t) ((it * hc + idst) * n_embd + i0)];
                } else {
                    for (int64_t isrc = 0; isrc < hc; ++isrc) {
                        s += residual[(size_t) ((it * hc + isrc) * n_embd + i0)] *
                             (*comb)[(size_t) ((it * hc + isrc) * hc + idst)];
                    }
                }
                y[(size_t) ((it * hc + idst) * n_embd + i0)] = s;
            }
        }
    }
    return y;
}

static void comb_bwd_cpu(
        const std::vector<float> & mixes, const std::vector<float> & scale,
        const std::vector<float> & base, const std::vector<float> & g_out,
        int64_t T, float eps, int32_t n_iter,
        std::vector<float> & gmix, std::vector<float> & gscale, std::vector<float> & gbase) {
    constexpr int64_t hc = 4;
    constexpr int64_t comb_offset = 2 * hc;
    constexpr int64_t hc_mix_dim  = (2 + hc) * hc;
    const float scale_comb = scale[2];
    gmix.assign(mixes.size(), 0.0f);
    gscale.assign(scale.size(), 0.0f);
    gbase.assign(base.size(), 0.0f);

    auto norm_cols_bwd = [&](const float * prev, const float * post_m, float * g_mat) {
        for (int64_t idst = 0; idst < hc; ++idst) {
            double sum = (double) eps, dot = 0.0;
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const int64_t k = idst + hc * isrc;
                sum += (double) prev[k];
                dot += (double) g_mat[k] * (double) post_m[k];
            }
            const double inv_s = 1.0 / sum;
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const int64_t k = idst + hc * isrc;
                g_mat[k] = (float) (((double) g_mat[k] - dot) * inv_s);
            }
        }
    };
    auto norm_rows_bwd = [&](const float * prev, const float * post_m, float * g_mat) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            double sum = (double) eps, dot = 0.0;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t k = idst + hc * isrc;
                sum += (double) prev[k];
                dot += (double) g_mat[k] * (double) post_m[k];
            }
            const double inv_s = 1.0 / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t k = idst + hc * isrc;
                g_mat[k] = (float) (((double) g_mat[k] - dot) * inv_s);
            }
        }
    };

    const int n_stages = 2 * n_iter;
    std::vector<float> hist((size_t) n_stages * 16u);
    for (int64_t it = 0; it < T; ++it) {
        float * st0 = hist.data();
        float p_sm[16];
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float mx = -1e30f;
            float vtmp[4];
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t k = idst + hc * isrc;
                const float xv   = mixes[(size_t) (it * hc_mix_dim + comb_offset + k)];
                const float bval = base[(size_t) (comb_offset + k)];
                vtmp[idst] = xv * scale_comb + bval;
                if (vtmp[idst] > mx) mx = vtmp[idst];
            }
            double se = 0.0;
            for (int64_t idst = 0; idst < hc; ++idst) {
                vtmp[idst] = std::exp(vtmp[idst] - mx);
                se += (double) vtmp[idst];
            }
            const float inv_se = (float) (1.0 / se);
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t k = idst + hc * isrc;
                const float pk = vtmp[idst] * inv_se;
                p_sm[k] = pk;
                st0[k]  = pk + eps;
            }
        }
        int st_idx = 1;
        std::memcpy(hist.data() + (size_t) st_idx * 16u, st0, 16u * sizeof(float));
        {
            float * m = hist.data() + (size_t) st_idx * 16u;
            for (int64_t idst = 0; idst < hc; ++idst) {
                float s = eps;
                for (int64_t isrc = 0; isrc < hc; ++isrc) s += m[idst + hc * isrc];
                const float inv_s = 1.0f / s;
                for (int64_t isrc = 0; isrc < hc; ++isrc) m[idst + hc * isrc] *= inv_s;
            }
        }
        for (int32_t i = 1; i < n_iter; ++i) {
            ++st_idx;
            std::memcpy(hist.data() + (size_t) st_idx * 16u, hist.data() + (size_t) (st_idx - 1) * 16u, 16u * sizeof(float));
            float * mr = hist.data() + (size_t) st_idx * 16u;
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                float s = eps;
                for (int64_t idst = 0; idst < hc; ++idst) s += mr[idst + hc * isrc];
                const float inv_s = 1.0f / s;
                for (int64_t idst = 0; idst < hc; ++idst) mr[idst + hc * isrc] *= inv_s;
            }
            ++st_idx;
            std::memcpy(hist.data() + (size_t) st_idx * 16u, mr, 16u * sizeof(float));
            float * mc = hist.data() + (size_t) st_idx * 16u;
            for (int64_t idst = 0; idst < hc; ++idst) {
                float s = eps;
                for (int64_t isrc = 0; isrc < hc; ++isrc) s += mc[idst + hc * isrc];
                const float inv_s = 1.0f / s;
                for (int64_t isrc = 0; isrc < hc; ++isrc) mc[idst + hc * isrc] *= inv_s;
            }
        }
        float g_mat[16];
        std::memcpy(g_mat, g_out.data() + (size_t) it * 16u, 16u * sizeof(float));
        int cur = n_stages - 1;
        for (int32_t i = n_iter - 1; i >= 1; --i) {
            norm_cols_bwd(hist.data() + (size_t) (cur - 1) * 16u, hist.data() + (size_t) cur * 16u, g_mat);
            --cur;
            norm_rows_bwd(hist.data() + (size_t) (cur - 1) * 16u, hist.data() + (size_t) cur * 16u, g_mat);
            --cur;
        }
        norm_cols_bwd(hist.data(), hist.data() + 16u, g_mat);

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            double dot = 0.0;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t k = idst + hc * isrc;
                dot += (double) p_sm[k] * (double) g_mat[k];
            }
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t k = idst + hc * isrc;
                const float dv = (float) ((double) p_sm[k] * ((double) g_mat[k] - dot));
                const size_t m_idx = (size_t) (it * hc_mix_dim + comb_offset + k);
                gmix[m_idx] = dv * scale_comb;
                gscale[2]  += dv * mixes[m_idx];
                gbase[(size_t) (comb_offset + k)] += dv;
            }
        }
    }
}

static std::vector<double> comb_fwd_d(
        const std::vector<double> & mixes, const std::vector<double> & scale,
        const std::vector<double> & base, int64_t T, double eps, int32_t n_iter) {
    constexpr int64_t hc = 4, off = 8, dim = 24;
    std::vector<double> y((size_t) (T * 16), 0.0);
    for (int64_t it = 0; it < T; ++it) {
        double m[16];
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            double mx = -1e300;
            double v[4];
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t k = idst + hc * isrc;
                v[idst] = mixes[(size_t) (it * dim + off + k)] * scale[2] + base[(size_t) (off + k)];
                if (v[idst] > mx) mx = v[idst];
            }
            double se = 0.0;
            for (int64_t idst = 0; idst < hc; ++idst) { v[idst] = std::exp(v[idst] - mx); se += v[idst]; }
            for (int64_t idst = 0; idst < hc; ++idst) m[idst + hc * isrc] = v[idst] / se + eps;
        }
        auto col_norm = [&]() {
            for (int64_t idst = 0; idst < hc; ++idst) {
                double s = eps;
                for (int64_t isrc = 0; isrc < hc; ++isrc) s += m[idst + hc * isrc];
                for (int64_t isrc = 0; isrc < hc; ++isrc) m[idst + hc * isrc] /= s;
            }
        };
        auto row_norm = [&]() {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                double s = eps;
                for (int64_t idst = 0; idst < hc; ++idst) s += m[idst + hc * isrc];
                for (int64_t idst = 0; idst < hc; ++idst) m[idst + hc * isrc] /= s;
            }
        };
        col_norm();
        for (int32_t i = 1; i < n_iter; ++i) { row_norm(); col_norm(); }
        for (int k = 0; k < 16; ++k) y[(size_t) (it * 16 + k)] = m[k];
    }
    return y;
}

static void down_bwd_cpu(
        const std::vector<float> & x, const std::vector<float> & wn,
        const std::vector<float> & wd, const std::vector<float> * wi,
        const std::vector<float> & g_out,
        int64_t n_embd, int64_t hc, int64_t T, int64_t R, int32_t hc_inj,
        float eps, float lo_scale, float inj_scale,
        std::vector<float> & gx, std::vector<float> & gwn,
        std::vector<float> & gwd, std::vector<float> & gwi,
        std::vector<float> & x_norm_hook, std::vector<float> & gz_d_hook, std::vector<float> & gz_i_hook) {
    const int64_t hc_dim = hc * n_embd;
    gx.assign((size_t) (hc_dim * T), 0.0f);
    gwn.assign((size_t) hc_dim, 0.0f);
    gwd.assign((size_t) (R * hc_dim), 0.0f);
    gwi.assign(wi ? (size_t) (hc_inj * hc_dim) : 0u, 0.0f);
    x_norm_hook.assign((size_t) (hc_dim * T), 0.0f);
    gz_d_hook.assign((size_t) (R * T), 0.0f);
    gz_i_hook.assign((size_t) (hc_inj * T), 0.0f);

    std::vector<float> r_s((size_t) hc), u_s((size_t) hc_dim);
    std::vector<float> z_ds((size_t) (R * hc)), z_is((size_t) (hc_inj * hc));
    std::vector<float> gz_d((size_t) R), gz_i((size_t) hc_inj);

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            const float * xr = x.data() + (size_t) ((t * hc + s) * n_embd);
            const float * gr = wn.data() + (size_t) (s * n_embd);
            double s2 = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                s2 += (double) xr[i] * (double) xr[i];
                u_s[(size_t) (s * n_embd + i)] = xr[i] * gr[i];
            }
            r_s[(size_t) s] = 1.0f / std::sqrt((float) (s2 / (double) n_embd) + eps);
            float * xh = x_norm_hook.data() + (size_t) ((t * hc + s) * n_embd);
            for (int64_t i = 0; i < n_embd; ++i) xh[i] = r_s[(size_t) s] * u_s[(size_t) (s * n_embd + i)];
        }
        for (int64_t k = 0; k < R; ++k) {
            const float * wr = wd.data() + (size_t) k * (size_t) hc_dim;
            float total = 0.0f;
            for (int64_t s = 0; s < hc; ++s) {
                double acc = 0.0;
                const float * ws = wr + (size_t) (s * n_embd);
                const float * us = u_s.data() + (size_t) (s * n_embd);
                for (int64_t i = 0; i < n_embd; ++i) acc += (double) ws[i] * (double) us[i];
                z_ds[(size_t) (k * hc + s)] = (float) acc;
                total += r_s[(size_t) s] * (float) acc;
            }
            const float gd = g_out[(size_t) (t * R + k)] * silu_deriv_cpu(lo_scale * total) * lo_scale;
            gz_d[(size_t) k] = gd;
            gz_d_hook[(size_t) (t * R + k)] = gd;
        }
        for (int64_t kr = 0; kr < hc_inj; ++kr) {
            const float * wr = wi->data() + (size_t) kr * (size_t) hc_dim;
            float total = 0.0f;
            for (int64_t s = 0; s < hc; ++s) {
                double acc = 0.0;
                const float * ws = wr + (size_t) (s * n_embd);
                const float * us = u_s.data() + (size_t) (s * n_embd);
                for (int64_t i = 0; i < n_embd; ++i) acc += (double) ws[i] * (double) us[i];
                z_is[(size_t) (kr * hc + s)] = (float) acc;
                total += r_s[(size_t) s] * (float) acc;
            }
            const float v = std::clamp(inj_scale * total, -40.0f, 40.0f);
            const float sig = 1.0f / (1.0f + std::exp(-v));
            const float gi = g_out[(size_t) (R * T + t * hc_inj + kr)] * (2.0f * sig * (1.0f - sig)) * inj_scale;
            gz_i[(size_t) kr] = gi;
            gz_i_hook[(size_t) (t * hc_inj + kr)] = gi;
        }
        for (int64_t s = 0; s < hc; ++s) {
            double d_r = (double) g_out[(size_t) ((R + hc_inj) * T + t * hc + s)];
            for (int64_t k = 0; k < R; ++k)       d_r += (double) gz_d[(size_t) k] * (double) z_ds[(size_t) (k * hc + s)];
            for (int64_t kr = 0; kr < hc_inj; ++kr) d_r += (double) gz_i[(size_t) kr] * (double) z_is[(size_t) (kr * hc + s)];
            const float rval = r_s[(size_t) s];
            const double coef_r = -d_r * (double) rval * (double) rval * (double) rval / (double) n_embd;
            const float * xr  = x.data() + (size_t) ((t * hc + s) * n_embd);
            const float * gnr = wn.data() + (size_t) (s * n_embd);
            float * dx_r  = gx.data() + (size_t) ((t * hc + s) * n_embd);
            float * dwn_r = gwn.data() + (size_t) (s * n_embd);
            for (int64_t i = 0; i < n_embd; ++i) {
                double du = 0.0;
                for (int64_t k = 0; k < R; ++k) {
                    const double gzd = (double) gz_d[(size_t) k];
                    du += gzd * (double) wd[(size_t) k * (size_t) hc_dim + (size_t) (s * n_embd + i)];
                    gwd[(size_t) k * (size_t) hc_dim + (size_t) (s * n_embd + i)] += (float) (gzd * (double) rval * (double) u_s[(size_t) (s * n_embd + i)]);
                }
                for (int64_t kr = 0; kr < hc_inj; ++kr) {
                    const double gzi = (double) gz_i[(size_t) kr];
                    du += gzi * (double) (*wi)[(size_t) kr * (size_t) hc_dim + (size_t) (s * n_embd + i)];
                    gwi[(size_t) kr * (size_t) hc_dim + (size_t) (s * n_embd + i)] += (float) (gzi * (double) rval * (double) u_s[(size_t) (s * n_embd + i)]);
                }
                du *= (double) rval;
                dx_r[i]  += (float) (coef_r * (double) xr[i] + du * (double) gnr[i]);
                dwn_r[i] += (float) (du * (double) xr[i]);
            }
        }
    }
}

static std::vector<double> down_fwd_d(
        const std::vector<double> & x, const std::vector<double> & wn,
        const std::vector<double> & wd, const std::vector<double> * wi,
        int64_t n_embd, int64_t hc, int64_t T, int64_t R, int32_t hc_inj,
        double eps, double lo_scale, double inj_scale) {
    const int64_t hc_dim = hc * n_embd;
    std::vector<double> y((size_t) ((R + hc_inj + hc) * T), 0.0);
    std::vector<double> r_s((size_t) hc), xn((size_t) hc_dim);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            double s2 = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                const double xv = x[(size_t) ((t * hc + s) * n_embd + i)];
                s2 += xv * xv;
            }
            const double rs = 1.0 / std::sqrt(s2 / (double) n_embd + eps);
            r_s[(size_t) s] = rs;
            y[(size_t) ((R + hc_inj) * T + t * hc + s)] = rs;
            for (int64_t i = 0; i < n_embd; ++i) {
                xn[(size_t) (s * n_embd + i)] = x[(size_t) ((t * hc + s) * n_embd + i)] * rs * wn[(size_t) (s * n_embd + i)];
            }
        }
        for (int64_t k = 0; k < R; ++k) {
            double acc = 0.0;
            for (int64_t j = 0; j < hc_dim; ++j) acc += wd[(size_t) (k * hc_dim + j)] * xn[(size_t) j];
            const double v = lo_scale * acc;
            const double s = 1.0 / (1.0 + std::exp(-std::clamp(v, -40.0, 40.0)));
            y[(size_t) (t * R + k)] = v * s;
        }
        for (int64_t kr = 0; kr < hc_inj; ++kr) {
            double acc = 0.0;
            for (int64_t j = 0; j < hc_dim; ++j) acc += (*wi)[(size_t) (kr * hc_dim + j)] * xn[(size_t) j];
            const double v = std::clamp(inj_scale * acc, -40.0, 40.0);
            const double s = 1.0 / (1.0 + std::exp(-v));
            y[(size_t) (R * T + t * hc_inj + kr)] = 2.0 * s;
        }
    }
    return y;
}

static void up_bwd_cpu(
        const std::vector<float> & x, const std::vector<float> & wn,
        const std::vector<float> & dn, const std::vector<float> & wup,
        const std::vector<float> & g_out,
        int64_t n_embd, int64_t hc, int64_t T, int64_t R, int32_t hc_inj, float out_scale,
        std::vector<float> & gx, std::vector<float> & gwn,
        std::vector<float> & gdn, std::vector<float> & gwup, std::vector<float> & g_up_hook) {
    const int64_t hc_dim = hc * n_embd;
    const float * act = dn.data();
    const float * r   = dn.data() + (size_t) ((R + hc_inj) * T);
    gx.assign((size_t) (hc_dim * T), 0.0f);
    gwn.assign((size_t) hc_dim, 0.0f);
    gdn.assign(dn.size(), 0.0f);
    gwup.assign((size_t) (hc_dim * R), 0.0f);
    g_up_hook.assign((size_t) (T * hc_dim), 0.0f);

    for (int64_t t = 0; t < T; ++t) {
        const float * at = act + (size_t) (t * R);
        const float * got = g_out.data() + (size_t) (t * n_embd);
        float * g_at = gdn.data() + (size_t) (t * R);
        for (int64_t s = 0; s < hc; ++s) {
            const float rs = r[(size_t) (t * hc + s)];
            const float * xr  = x.data() + (size_t) ((t * hc + s) * n_embd);
            const float * gnr = wn.data() + (size_t) (s * n_embd);
            float * dx_r  = gx.data() + (size_t) ((t * hc + s) * n_embd);
            float * dwn_r = gwn.data() + (size_t) (s * n_embd);
            double dr_acc = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                const size_t row_idx = (size_t) (s * n_embd + i);
                const float * wr = wup.data() + row_idx * (size_t) R;
                double g = 0.0;
                for (int64_t k = 0; k < R; ++k) g += (double) wr[k] * (double) at[k];
                const float gc = std::clamp((float) g, -40.0f, 40.0f);
                const float sig = 1.0f / (1.0f + std::exp(-gc));
                const float go = got[i] * out_scale;
                const float xn_val = xr[i] * rs * gnr[i];
                const float dxn = go * sig;
                dx_r[i]  += dxn * rs * gnr[i];
                dwn_r[i] += dxn * xr[i] * rs;
                dr_acc   += (double) dxn * (double) xr[i] * (double) gnr[i];
                const float dg = go * xn_val * sig * (1.0f - sig);
                g_up_hook[(size_t) t * (size_t) hc_dim + row_idx] = dg;
                for (int64_t k = 0; k < R; ++k) {
                    g_at[k] += dg * wr[k];
                    gwup[row_idx * (size_t) R + (size_t) k] += dg * at[k];
                }
            }
            gdn[(size_t) ((R + hc_inj) * T + t * hc + s)] += (float) dr_acc;
        }
    }
}

static std::vector<double> up_fwd_d(
        const std::vector<double> & x, const std::vector<double> & wn,
        const std::vector<double> & dn, const std::vector<double> & wup,
        int64_t n_embd, int64_t hc, int64_t T, int64_t R, int32_t hc_inj, double out_scale) {
    const double * act = dn.data();
    const double * r   = dn.data() + (size_t) ((R + hc_inj) * T);
    std::vector<double> y((size_t) (n_embd * T), 0.0);
    for (int64_t t = 0; t < T; ++t) {
        const double * at = act + (size_t) (t * R);
        for (int64_t s = 0; s < hc; ++s) {
            const double rs = r[(size_t) (t * hc + s)];
            for (int64_t i = 0; i < n_embd; ++i) {
                const size_t row_idx = (size_t) (s * n_embd + i);
                double g = 0.0;
                for (int64_t k = 0; k < R; ++k) g += wup[row_idx * (size_t) R + (size_t) k] * at[k];
                const double sig = 1.0 / (1.0 + std::exp(-std::clamp(g, -40.0, 40.0)));
                const double xn  = x[(size_t) ((t * hc + s) * n_embd + i)] * rs * wn[row_idx];
                y[(size_t) (t * n_embd + i)] += out_scale * xn * sig;
            }
        }
    }
    return y;
}

static std::vector<double> to_d(const std::vector<float> & v) {
    return std::vector<double>(v.begin(), v.end());
}

// ============================================================================
// Test suites
// ============================================================================

static void test_pre(std::mt19937 & rng) {
    struct Cfg { int64_t n_embd, hc, T; float scale; bool gated; bool extreme; };
    const Cfg cfgs[] = {
        { 1,    4,  1,  0.25f, true,  false },
        { 31,   3,  7, -0.50f, false, false },
        { 64,   4, 16,  0.25f, true,  false },
        { 64,   4, 16,  1.00f, false, false },
        { 512,  4,  8,  0.25f, true,  false },
        { 512,  8,  5,  0.75f, false, false },
        { 2048, 4,  4,  0.25f, true,  false },
        { 2048, 4,  4,  1.00f, false, false },
        { 64,   4,  4,  0.25f, true,  true  }, // extreme w in [-50, 50]
    };

    for (const auto & c : cfgs) {
        const std::string tag = "PRE(E=" + std::to_string(c.n_embd) + ",hc=" + std::to_string(c.hc) +
                                ",T=" + std::to_string(c.T) + ",g=" + std::to_string(c.gated) +
                                (c.extreme ? ",ext)" : ")");
        const size_t x_nel   = (size_t) (c.n_embd * c.hc * c.T);
        const size_t w_nel   = c.gated ? x_nel : (size_t) (c.hc * c.T);
        const size_t out_nel = (size_t) (c.n_embd * c.T);

        auto x = rand_vec(rng, x_nel, -1.5f, 1.5f);
        auto w = rand_vec(rng, w_nel, c.extreme ? -50.0f : -2.0f, c.extreme ? 50.0f : 2.0f);
        auto go = rand_vec(rng, out_nel, -1.5f, 1.5f);

        std::vector<float> gx_ref, gw_ref;
        pre_bwd_cpu(x, w, go, c.n_embd, c.hc, c.T, c.scale, c.gated, gx_ref, gw_ref);

        DevBuf<float> dx(x_nel), dw(w_nel), dgo(out_nel), dgx(x_nel), dgw(w_nel);
        dx.upload(x); dw.upload(w); dgo.upload(go);
        dgx.fill_poison(); dgw.fill_poison();

        amp_hc_pre_args a{};
        a.x = dx.p; a.w = dw.p; a.g_out = dgo.p; a.gx = dgx.p; a.gw = dgw.p;
        a.n_embd = c.n_embd; a.hc = c.hc; a.T = c.T;
        if (c.gated) { a.w_ne[0] = c.n_embd; a.w_ne[1] = c.hc; a.w_ne[2] = c.T; a.w_ne[3] = 1; }
        else         { a.w_ne[0] = c.hc;     a.w_ne[1] = c.T;  a.w_ne[2] = 1;   a.w_ne[3] = 1; }
        a.x_ne3 = 1;
        a.out_ne[0] = c.n_embd; a.out_ne[1] = c.T; a.out_ne[2] = 1; a.out_ne[3] = 1;
        a.scale = c.scale; a.gated = c.gated ? 1 : 0;

        CHECK_STATUS(amp_hc_pre_bwd_cuda(a, 0), AMP_TAPE_HC_OK, tag.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());

        auto gx_got = dgx.download();
        auto gw_got = dgw.download();
        check_parity(tag + ".gx", gx_got, gx_ref);
        check_parity(tag + ".gw", gw_got, gw_ref);
        check_immutable(tag + ".x", dx.download(), x);
        check_immutable(tag + ".w", dw.download(), w);

        if (!c.extreme && c.n_embd <= 512) {
            auto vx = rand_vec(rng, x_nel, -1.0f, 1.0f);
            auto vw = rand_vec(rng, w_nel, -1.0f, 1.0f);
            auto xd = to_d(x), wd = to_d(w), vxd = to_d(vx), vwd = to_d(vw);
            const double h = 1e-5;
            std::vector<double> xp(x_nel), xm(x_nel), wp(w_nel), wm(w_nel);
            for (size_t i = 0; i < x_nel; ++i) { xp[i] = xd[i] + h * vxd[i]; xm[i] = xd[i] - h * vxd[i]; }
            for (size_t i = 0; i < w_nel; ++i) { wp[i] = wd[i] + h * vwd[i]; wm[i] = wd[i] - h * vwd[i]; }
            auto yp = pre_fwd_d(xp, wp, c.n_embd, c.hc, c.T, c.scale, c.gated);
            auto ym = pre_fwd_d(xm, wm, c.n_embd, c.hc, c.T, c.scale, c.gated);
            std::vector<double> jv(out_nel);
            for (size_t i = 0; i < out_nel; ++i) jv[i] = (yp[i] - ym[i]) / (2.0 * h);
            const double lhs = dot_d(to_d(go), jv);
            const double rhs = dot_fd(gx_got, vx) + dot_fd(gw_got, vw);
            check_adjoint(tag, lhs, rhs);
        }
    }
    std::printf("  PRE  done: max_rel_l2=%.3e (%s) max_adj=%.3e (%s)\n",
                g_op_max_parity, g_op_max_parity_tag.c_str(),
                g_op_max_adjoint, g_op_max_adjoint_tag.c_str());
    reset_op_stats();
}

static void test_post(std::mt19937 & rng) {
    struct Cfg { int64_t n_embd, hc, T; bool has_comb; };
    const Cfg cfgs[] = {
        { 1,    4,  1, false },
        { 1,    4,  1, true  },
        { 31,   3,  7, false },
        { 31,   3,  7, true  },
        { 64,   4, 16, false },
        { 64,   4, 16, true  },
        { 512,  4,  8, false },
        { 512,  4,  8, true  },
        { 512,  8,  5, true  },
        { 2048, 4,  4, false },
        { 2048, 4,  4, true  },
        { 32,  12,  3, true  },
        { 32,  20,  2, false }, // > 16 allowed when comb == nullptr
    };

    for (const auto & c : cfgs) {
        const std::string tag = "POST(E=" + std::to_string(c.n_embd) + ",hc=" + std::to_string(c.hc) +
                                ",T=" + std::to_string(c.T) + ",comb=" + std::to_string(c.has_comb) + ")";
        const size_t x_nel = (size_t) (c.n_embd * c.T);
        const size_t r_nel = (size_t) (c.n_embd * c.hc * c.T);
        const size_t p_nel = (size_t) (c.hc * c.T);
        const size_t c_nel = c.has_comb ? (size_t) (c.hc * c.hc * c.T) : 0u;

        auto x = rand_vec(rng, x_nel, -1.5f, 1.5f);
        auto res = rand_vec(rng, r_nel, -1.5f, 1.5f);
        auto post = rand_vec(rng, p_nel, -1.5f, 1.5f);
        auto comb = rand_vec(rng, c_nel, -1.0f, 1.0f);
        auto go = rand_vec(rng, r_nel, -1.5f, 1.5f);

        std::vector<float> gx_ref, gres_ref, gpost_ref, gcomb_ref;
        post_bwd_cpu(x, res, post, c.has_comb ? &comb : nullptr, go,
                     c.n_embd, c.hc, c.T, gx_ref, gres_ref, gpost_ref, gcomb_ref);

        DevBuf<float> dx(x_nel), dr(r_nel), dp(p_nel), dc(c_nel), dgo(r_nel);
        DevBuf<float> dgx(x_nel), dgr(r_nel), dgp(p_nel), dgc(c_nel);
        dx.upload(x); dr.upload(res); dp.upload(post); if (c.has_comb) dc.upload(comb); dgo.upload(go);
        dgx.fill_poison(); dgr.fill_poison(); dgp.fill_poison(); dgc.fill_poison();

        amp_hc_post_args a{};
        a.x = dx.p; a.residual = dr.p; a.post = dp.p; a.comb = c.has_comb ? dc.p : nullptr; a.g_out = dgo.p;
        a.gx = dgx.p; a.gres = dgr.p; a.gpost = dgp.p; a.gcomb = c.has_comb ? dgc.p : nullptr;
        a.n_embd = c.n_embd; a.hc = c.hc; a.T = c.T;
        a.x_ne[0] = c.n_embd; a.x_ne[1] = c.T; a.x_ne[2] = 1; a.x_ne[3] = 1;
        a.res_ne[0] = c.n_embd; a.res_ne[1] = c.hc; a.res_ne[2] = c.T; a.res_ne[3] = 1;
        a.post_ne[0] = c.hc; a.post_ne[1] = c.T; a.post_ne[2] = 1; a.post_ne[3] = 1;
        if (c.has_comb) { a.comb_ne[0] = c.hc; a.comb_ne[1] = c.hc; a.comb_ne[2] = c.T; a.comb_ne[3] = 1; }
        a.out_ne[0] = c.n_embd; a.out_ne[1] = c.hc; a.out_ne[2] = c.T; a.out_ne[3] = 1;
        a.op_param0 = 0;

        CHECK_STATUS(amp_hc_post_bwd_cuda(a, 0), AMP_TAPE_HC_OK, tag.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());

        auto gx_got = dgx.download(), gr_got = dgr.download(), gp_got = dgp.download();
        std::vector<float> gc_got;
        check_parity(tag + ".gx", gx_got, gx_ref);
        check_parity(tag + ".gres", gr_got, gres_ref);
        check_parity(tag + ".gpost", gp_got, gpost_ref);
        check_immutable(tag + ".x", dx.download(), x);
        check_immutable(tag + ".post", dp.download(), post);
        if (c.has_comb) {
            gc_got = dgc.download();
            check_parity(tag + ".gcomb", gc_got, gcomb_ref);
            check_immutable(tag + ".res", dr.download(), res);
            check_immutable(tag + ".comb", dc.download(), comb);
        }

        if (c.n_embd <= 512) {
            auto vx = rand_vec(rng, x_nel, -1.0f, 1.0f);
            auto vr = rand_vec(rng, r_nel, -1.0f, 1.0f);
            auto vp = rand_vec(rng, p_nel, -1.0f, 1.0f);
            auto vc = rand_vec(rng, c_nel, -1.0f, 1.0f);
            auto xd = to_d(x), rd = to_d(res), pd = to_d(post), cd = to_d(comb);
            auto vxd = to_d(vx), vrd = to_d(vr), vpd = to_d(vp), vcd = to_d(vc);
            const double h = 1e-5;
            std::vector<double> xp(x_nel), xm(x_nel), rp(r_nel), rm(r_nel), pp(p_nel), pm(p_nel), cp(c_nel), cm(c_nel);
            for (size_t i = 0; i < x_nel; ++i) { xp[i] = xd[i] + h * vxd[i]; xm[i] = xd[i] - h * vxd[i]; }
            for (size_t i = 0; i < r_nel; ++i) { rp[i] = rd[i] + h * vrd[i]; rm[i] = rd[i] - h * vrd[i]; }
            for (size_t i = 0; i < p_nel; ++i) { pp[i] = pd[i] + h * vpd[i]; pm[i] = pd[i] - h * vpd[i]; }
            for (size_t i = 0; i < c_nel; ++i) { cp[i] = cd[i] + h * vcd[i]; cm[i] = cd[i] - h * vcd[i]; }
            auto yp = post_fwd_d(xp, rp, pp, c.has_comb ? &cp : nullptr, c.n_embd, c.hc, c.T);
            auto ym = post_fwd_d(xm, rm, pm, c.has_comb ? &cm : nullptr, c.n_embd, c.hc, c.T);
            std::vector<double> jv(r_nel);
            for (size_t i = 0; i < r_nel; ++i) jv[i] = (yp[i] - ym[i]) / (2.0 * h);
            const double lhs = dot_d(to_d(go), jv);
            double rhs = dot_fd(gx_got, vx) + dot_fd(gr_got, vr) + dot_fd(gp_got, vp);
            if (c.has_comb) rhs += dot_fd(gc_got, vc);
            check_adjoint(tag, lhs, rhs);
        }
    }
    std::printf("  POST done: max_rel_l2=%.3e (%s) max_adj=%.3e (%s)\n",
                g_op_max_parity, g_op_max_parity_tag.c_str(),
                g_op_max_adjoint, g_op_max_adjoint_tag.c_str());
    reset_op_stats();
}

static void test_comb(std::mt19937 & rng) {
    struct Cfg { int64_t T; int32_t n_iter; float eps; int64_t sc_len, b_len; bool want_sb; };
    const Cfg cfgs[] = {
        {   1,  1, 1e-6f, 3, 24, true  },
        {   2,  4, 1e-4f, 4, 24, true  },
        {  15,  4, 1e-5f, 4, 32, true  },
        {  16, 20, 1e-6f, 4, 24, true  },
        {  17, 20, 1e-6f, 4, 24, false },
        {  65, 20, 1e-6f, 3, 24, true  },
        {  33, 32, 1e-5f, 4, 24, true  }, // reduced active warps/CTA
        {  19, 64, 1e-4f, 4, 24, true  }, // even fewer active warps/CTA
        {   5,160, 1e-4f, 4, 24, true  }, // max supported n_iter
        {   4,160, 1e-4f, 4, 24, true  }, // adjoint at n_iter=160
        { 256, 20, 1e-6f, 4, 24, true  },
    };

    for (const auto & c : cfgs) {
        const std::string tag = "COMB(T=" + std::to_string(c.T) + ",it=" + std::to_string(c.n_iter) +
                                ",eps=" + std::to_string(c.eps) + ",sb=" + std::to_string(c.want_sb) + ")";
        const size_t mix_nel = (size_t) (24 * c.T);
        const size_t out_nel = (size_t) (16 * c.T);

        auto mixes = rand_vec(rng, mix_nel, -1.5f, 1.5f);
        auto scale = rand_vec(rng, (size_t) c.sc_len, 0.2f, 1.2f);
        auto base  = rand_vec(rng, (size_t) c.b_len, -1.0f, 1.0f);
        auto go    = rand_vec(rng, out_nel, -1.5f, 1.5f);

        std::vector<float> gm_ref, gs_ref, gb_ref;
        comb_bwd_cpu(mixes, scale, base, go, c.T, c.eps, c.n_iter, gm_ref, gs_ref, gb_ref);

        DevBuf<float> dm(mix_nel), ds((size_t) c.sc_len), db((size_t) c.b_len), dgo(out_nel);
        DevBuf<float> dgm(mix_nel), dgs((size_t) c.sc_len), dgb((size_t) c.b_len);
        dm.upload(mixes); ds.upload(scale); db.upload(base); dgo.upload(go);
        dgm.fill_poison(); dgs.fill_poison(); dgb.fill_poison();

        amp_hc_comb_args a{};
        a.mixes = dm.p; a.scale = ds.p; a.base = db.p; a.g_out = dgo.p;
        a.gmix = dgm.p;
        a.gscale = c.want_sb ? dgs.p : nullptr;
        a.gbase  = c.want_sb ? dgb.p : nullptr;
        a.hc = 4; a.mix_dim = 24; a.T = c.T;
        a.mix_ne2 = 1; a.mix_ne3 = 1;
        a.scale_len = c.sc_len; a.base_len = c.b_len;
        a.out_ne[0] = 4; a.out_ne[1] = 4; a.out_ne[2] = c.T; a.out_ne[3] = 1;
        a.eps = c.eps; a.n_iter = c.n_iter;

        CHECK_STATUS(amp_hc_comb_bwd_cuda(a, 0), AMP_TAPE_HC_OK, tag.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());

        auto gm_got = dgm.download();
        check_parity(tag + ".gmix", gm_got, gm_ref);
        for (int64_t t = 0; t < c.T; ++t) check_exact_zero(tag + ".gmix_pad", gm_got.data(), (size_t) (t * 24), 8);

        std::vector<float> gs_got, gb_got;
        if (c.want_sb) {
            gs_got = dgs.download();
            gb_got = dgb.download();
            check_parity(tag + ".gscale", gs_got, gs_ref);
            check_parity(tag + ".gbase", gb_got, gb_ref);
            check_exact_zero(tag + ".gscale_lo", gs_got.data(), 0, 2);
            if (c.sc_len > 3) check_exact_zero(tag + ".gscale_hi", gs_got.data(), 3, (size_t) (c.sc_len - 3));
            check_exact_zero(tag + ".gbase_lo", gb_got.data(), 0, 8);
            if (c.b_len > 24) check_exact_zero(tag + ".gbase_hi", gb_got.data(), 24, (size_t) (c.b_len - 24));
        }
        check_immutable(tag + ".mixes", dm.download(), mixes);

        if (c.want_sb && c.T <= 65 && (c.n_iter <= 64 || c.T <= 4)) {
            auto vm = rand_vec(rng, mix_nel, -1.0f, 1.0f);
            auto vs = rand_vec(rng, (size_t) c.sc_len, -1.0f, 1.0f);
            auto vb = rand_vec(rng, (size_t) c.b_len, -1.0f, 1.0f);
            auto md = to_d(mixes), sd = to_d(scale), bd = to_d(base);
            auto vmd = to_d(vm), vsd = to_d(vs), vbd = to_d(vb);
            const double h = 1e-6;
            std::vector<double> mp(mix_nel), mm(mix_nel), sp((size_t) c.sc_len), sm((size_t) c.sc_len),
                                bp((size_t) c.b_len), bm((size_t) c.b_len);
            for (size_t i = 0; i < mix_nel; ++i) { mp[i] = md[i] + h * vmd[i]; mm[i] = md[i] - h * vmd[i]; }
            for (size_t i = 0; i < (size_t) c.sc_len; ++i) { sp[i] = sd[i] + h * vsd[i]; sm[i] = sd[i] - h * vsd[i]; }
            for (size_t i = 0; i < (size_t) c.b_len; ++i) { bp[i] = bd[i] + h * vbd[i]; bm[i] = bd[i] - h * vbd[i]; }
            auto yp = comb_fwd_d(mp, sp, bp, c.T, c.eps, c.n_iter);
            auto ym = comb_fwd_d(mm, sm, bm, c.T, c.eps, c.n_iter);
            std::vector<double> jv(out_nel);
            for (size_t i = 0; i < out_nel; ++i) jv[i] = (yp[i] - ym[i]) / (2.0 * h);
            const double lhs = dot_d(to_d(go), jv);
            const double rhs = dot_fd(gm_got, vm) + dot_fd(gs_got, vs) + dot_fd(gb_got, vb);
            check_adjoint(tag, lhs, rhs);
        }
    }
    std::printf("  COMB done: max_rel_l2=%.3e (%s) max_adj=%.3e (%s)\n",
                g_op_max_parity, g_op_max_parity_tag.c_str(),
                g_op_max_adjoint, g_op_max_adjoint_tag.c_str());
    reset_op_stats();
}

static void test_down(std::mt19937 & rng) {
    struct Cfg { int64_t n_embd, hc, T, R; int32_t hc_inj; bool need_wgrad; bool need_hooks; float eps; };
    const Cfg cfgs[] = {
        {   8, 4,  2,   4, 4, true,  true,  1e-5f },
        {   8, 4,  2,   4, 0, true,  false, 1e-5f },
        {  31, 3,  5,  12, 3, true,  true,  1e-6f },
        {  31, 4,  5,  12, 2, true,  true,  1e-6f }, // hc_inj != hc
        {  64, 4,  8,  64, 4, true,  true,  1e-5f },
        {  64, 4,  8,  64, 0, false, false, 1e-6f },
        {  64, 8,  4,  32, 8, true,  true,  1e-5f },
        { 512, 4,  4,  64, 4, false, true,  1e-6f },
        {2048, 4,  2,  64, 4, false, false, 1e-6f },
        { 512, 4,  2, 256, 4, false, false, 1e-6f }, // R=256
        {4096, 4,  1, 256, 4, false, false, 1e-6f }, // Full width E=4096, R=256
        {  16, 4,  1, 256, 4, true,  true,  1e-6f }, // R=256 adjoint
    };

    for (const auto & c : cfgs) {
        const std::string tag = "DOWN(E=" + std::to_string(c.n_embd) + ",hc=" + std::to_string(c.hc) +
                                ",T=" + std::to_string(c.T) + ",R=" + std::to_string(c.R) +
                                ",inj=" + std::to_string(c.hc_inj) + ",wg=" + std::to_string(c.need_wgrad) +
                                ",hk=" + std::to_string(c.need_hooks) + ")";
        const size_t hc_dim  = (size_t) (c.hc * c.n_embd);
        const size_t x_nel   = hc_dim * (size_t) c.T;
        const size_t wd_nel  = (size_t) c.R * hc_dim;
        const size_t wi_nel  = (size_t) c.hc_inj * hc_dim;
        const size_t out_nel = (size_t) (c.R + c.hc_inj + c.hc) * (size_t) c.T;
        const float lo_scale = 0.25f, inj_scale = 0.25f;

        auto x  = rand_vec(rng, x_nel, -1.2f, 1.2f);
        auto wn = rand_vec(rng, hc_dim, 0.5f, 1.3f);
        auto wd = rand_vec(rng, wd_nel, -0.25f, 0.25f);
        auto wi = rand_vec(rng, wi_nel, -0.25f, 0.25f);
        auto go = rand_vec(rng, out_nel, -1.0f, 1.0f);

        std::vector<float> gx_ref, gwn_ref, gwd_ref, gwi_ref, xnh_ref, gzdh_ref, gzih_ref;
        down_bwd_cpu(x, wn, wd, c.hc_inj > 0 ? &wi : nullptr, go,
                     c.n_embd, c.hc, c.T, c.R, c.hc_inj, c.eps, lo_scale, inj_scale,
                     gx_ref, gwn_ref, gwd_ref, gwi_ref, xnh_ref, gzdh_ref, gzih_ref);

        DevBuf<float> dx(x_nel), dwn(hc_dim), dwd(wd_nel), dwi(wi_nel), dgo(out_nel);
        DevBuf<float> dgx(x_nel), dgwn(hc_dim), dgwd(wd_nel), dgwi(wi_nel);
        DevBuf<float> dxnh(x_nel), dgzdh((size_t) (c.R * c.T)), dgzih((size_t) (c.hc_inj * c.T));
        dx.upload(x); dwn.upload(wn); dwd.upload(wd); if (c.hc_inj > 0) dwi.upload(wi); dgo.upload(go);
        dgx.fill_poison(); dgwn.fill_poison(); dgwd.fill_poison(); dgwi.fill_poison();
        dxnh.fill_poison(); dgzdh.fill_poison(); dgzih.fill_poison();

        amp_hc_down_args a{};
        a.x = dx.p; a.w_norm = dwn.p; a.w_down = dwd.p;
        a.w_inject = (c.hc_inj > 0) ? dwi.p : nullptr;
        a.g_out = dgo.p; a.gx = dgx.p; a.gwn = dgwn.p;
        a.gwd = c.need_wgrad ? dgwd.p : nullptr;
        a.gwi = (c.need_wgrad && c.hc_inj > 0) ? dgwi.p : nullptr;
        a.x_norm_hook = c.need_hooks ? dxnh.p : nullptr;
        a.gz_d_hook   = c.need_hooks ? dgzdh.p : nullptr;
        a.gz_i_hook   = (c.need_hooks && c.hc_inj > 0) ? dgzih.p : nullptr;
        a.n_embd = c.n_embd; a.hc = c.hc; a.T = c.T; a.R = c.R; a.hc_inj = c.hc_inj;
        a.g_out_nel = (int64_t) out_nel; a.x_ne3 = 1;
        a.w_down_ne0 = (int64_t) hc_dim; a.w_inj_ne0 = (int64_t) hc_dim; a.w_inj_ne1 = (int64_t) c.hc_inj;
        a.eps = c.eps; a.lo_scale = lo_scale; a.inj_scale = inj_scale;

        CHECK_STATUS(amp_hc_down_bwd_cuda(a, 0), AMP_TAPE_HC_OK, tag.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());

        auto gx_got = dgx.download(), gwn_got = dgwn.download();
        check_parity(tag + ".gx", gx_got, gx_ref);
        check_parity(tag + ".gwn", gwn_got, gwn_ref);
        std::vector<float> gwd_got, gwi_got;
        if (c.need_wgrad) {
            gwd_got = dgwd.download();
            check_parity(tag + ".gwd", gwd_got, gwd_ref);
            if (c.hc_inj > 0) {
                gwi_got = dgwi.download();
                check_parity(tag + ".gwi", gwi_got, gwi_ref);
            }
        }
        if (c.need_hooks) {
            check_parity(tag + ".x_norm_hook", dxnh.download(), xnh_ref);
            check_parity(tag + ".gz_d_hook", dgzdh.download(), gzdh_ref);
            if (c.hc_inj > 0) check_parity(tag + ".gz_i_hook", dgzih.download(), gzih_ref);
        }
        check_immutable(tag + ".x", dx.download(), x);
        check_immutable(tag + ".wn", dwn.download(), wn);
        check_immutable(tag + ".wd", dwd.download(), wd);
        if (c.hc_inj > 0) check_immutable(tag + ".wi", dwi.download(), wi);

        if (c.need_wgrad && ((c.n_embd <= 64 && c.R <= 64) || (c.n_embd == 16 && c.R == 256))) {
            auto vx  = rand_vec(rng, x_nel, -1.0f, 1.0f);
            auto vwn = rand_vec(rng, hc_dim, -1.0f, 1.0f);
            auto vwd = rand_vec(rng, wd_nel, -1.0f, 1.0f);
            auto vwi = rand_vec(rng, wi_nel, -1.0f, 1.0f);
            auto xd = to_d(x), wnd = to_d(wn), wdd = to_d(wd), wid = to_d(wi);
            auto vxd = to_d(vx), vwnd = to_d(vwn), vwdd = to_d(vwd), vwid = to_d(vwi);
            const double h = 1e-6;
            std::vector<double> xp(x_nel), xm(x_nel), wnp(hc_dim), wnm(hc_dim),
                                wdp(wd_nel), wdm(wd_nel), wip(wi_nel), wim(wi_nel);
            for (size_t i = 0; i < x_nel; ++i)  { xp[i] = xd[i] + h * vxd[i]; xm[i] = xd[i] - h * vxd[i]; }
            for (size_t i = 0; i < hc_dim; ++i) { wnp[i] = wnd[i] + h * vwnd[i]; wnm[i] = wnd[i] - h * vwnd[i]; }
            for (size_t i = 0; i < wd_nel; ++i) { wdp[i] = wdd[i] + h * vwdd[i]; wdm[i] = wdd[i] - h * vwdd[i]; }
            for (size_t i = 0; i < wi_nel; ++i) { wip[i] = wid[i] + h * vwid[i]; wim[i] = wid[i] - h * vwid[i]; }
            auto yp = down_fwd_d(xp, wnp, wdp, c.hc_inj > 0 ? &wip : nullptr,
                                 c.n_embd, c.hc, c.T, c.R, c.hc_inj, c.eps, lo_scale, inj_scale);
            auto ym = down_fwd_d(xm, wnm, wdm, c.hc_inj > 0 ? &wim : nullptr,
                                 c.n_embd, c.hc, c.T, c.R, c.hc_inj, c.eps, lo_scale, inj_scale);
            std::vector<double> jv(out_nel);
            for (size_t i = 0; i < out_nel; ++i) jv[i] = (yp[i] - ym[i]) / (2.0 * h);
            const double lhs = dot_d(to_d(go), jv);
            double rhs = dot_fd(gx_got, vx) + dot_fd(gwn_got, vwn) + dot_fd(gwd_got, vwd);
            if (c.hc_inj > 0) rhs += dot_fd(gwi_got, vwi);
            check_adjoint(tag, lhs, rhs);
        }
    }
    std::printf("  DOWN done: max_rel_l2=%.3e (%s) max_adj=%.3e (%s)\n",
                g_op_max_parity, g_op_max_parity_tag.c_str(),
                g_op_max_adjoint, g_op_max_adjoint_tag.c_str());
    reset_op_stats();
}

static void test_up(std::mt19937 & rng) {
    struct Cfg { int64_t n_embd, hc, T, R; int32_t hc_inj; bool need_wgrad; bool need_hook; float out_scale; };
    const Cfg cfgs[] = {
        {   8, 4,  2,   4, 4, true,  true,  0.25f },
        {   8, 4,  2,   4, 0, true,  false, 1.00f },
        {  31, 3,  5,  12, 3, true,  true,  0.25f },
        {  64, 4,  8,  64, 4, true,  true,  0.25f },
        {  64, 4,  8,  64, 0, false, false, 0.50f },
        {  64, 8,  4,  32, 8, true,  true,  0.25f },
        { 512, 4,  4,  64, 4, false, true,  0.25f },
        {2048, 4,  2,  64, 4, false, false, 0.25f },
        { 512, 4,  2, 256, 4, false, false, 0.25f }, // R=256
        {4096, 4,  1, 256, 4, false, false, 0.25f }, // Full width E=4096, R=256
        {  16, 4,  1, 256, 4, true,  true,  0.25f }, // R=256 adjoint
    };

    for (const auto & c : cfgs) {
        const std::string tag = "UP(E=" + std::to_string(c.n_embd) + ",hc=" + std::to_string(c.hc) +
                                ",T=" + std::to_string(c.T) + ",R=" + std::to_string(c.R) +
                                ",inj=" + std::to_string(c.hc_inj) + ",wg=" + std::to_string(c.need_wgrad) +
                                ",hk=" + std::to_string(c.need_hook) + ")";
        const size_t hc_dim  = (size_t) (c.hc * c.n_embd);
        const size_t x_nel   = hc_dim * (size_t) c.T;
        const size_t dn_nel  = (size_t) (c.R + c.hc_inj + c.hc) * (size_t) c.T;
        const size_t wup_nel = hc_dim * (size_t) c.R;
        const size_t out_nel = (size_t) (c.n_embd * c.T);

        auto x   = rand_vec(rng, x_nel, -1.2f, 1.2f);
        auto wn  = rand_vec(rng, hc_dim, 0.5f, 1.3f);
        auto dn  = rand_vec(rng, dn_nel, 0.1f, 1.2f);
        auto wup = rand_vec(rng, wup_nel, -0.3f, 0.3f);
        auto go  = rand_vec(rng, out_nel, -1.0f, 1.0f);

        std::vector<float> gx_ref, gwn_ref, gdn_ref, gwup_ref, guh_ref;
        up_bwd_cpu(x, wn, dn, wup, go, c.n_embd, c.hc, c.T, c.R, c.hc_inj, c.out_scale,
                   gx_ref, gwn_ref, gdn_ref, gwup_ref, guh_ref);

        DevBuf<float> dx(x_nel), dwn(hc_dim), ddn(dn_nel), dwup(wup_nel), dgo(out_nel);
        DevBuf<float> dgx(x_nel), dgwn(hc_dim), dgdn(dn_nel), dgwup(wup_nel), dguh(x_nel);
        dx.upload(x); dwn.upload(wn); ddn.upload(dn); dwup.upload(wup); dgo.upload(go);
        dgx.fill_poison(); dgwn.fill_poison(); dgdn.fill_poison(); dgwup.fill_poison(); dguh.fill_poison();

        amp_hc_up_args a{};
        a.x = dx.p; a.w_norm = dwn.p; a.dn = ddn.p; a.w_up = dwup.p; a.g_out = dgo.p;
        a.gx = dgx.p; a.gwn = dgwn.p; a.gdn = dgdn.p;
        a.gwup      = c.need_wgrad ? dgwup.p : nullptr;
        a.g_up_hook = c.need_hook  ? dguh.p  : nullptr;
        a.n_embd = c.n_embd; a.hc = c.hc; a.T = c.T; a.R = c.R; a.hc_inj = c.hc_inj;
        a.dn_nel = (int64_t) dn_nel; a.x_ne3 = 1; a.w_up_ne1 = (int64_t) hc_dim;
        a.out_ne[0] = c.n_embd; a.out_ne[1] = c.T; a.out_ne[2] = 1; a.out_ne[3] = 1;
        a.out_scale = c.out_scale;

        CHECK_STATUS(amp_hc_up_bwd_cuda(a, 0), AMP_TAPE_HC_OK, tag.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());

        auto gx_got = dgx.download(), gwn_got = dgwn.download(), gdn_got = dgdn.download();
        check_parity(tag + ".gx", gx_got, gx_ref);
        check_parity(tag + ".gwn", gwn_got, gwn_ref);
        check_parity(tag + ".gdn", gdn_got, gdn_ref);
        if (c.hc_inj > 0) {
            check_exact_zero(tag + ".gdn_inj", gdn_got.data(), (size_t) (c.R * c.T), (size_t) (c.hc_inj * c.T));
        }
        std::vector<float> gwup_got;
        if (c.need_wgrad) {
            gwup_got = dgwup.download();
            check_parity(tag + ".gwup", gwup_got, gwup_ref);
        }
        if (c.need_hook) {
            check_parity(tag + ".g_up_hook", dguh.download(), guh_ref);
        }
        check_immutable(tag + ".x", dx.download(), x);
        check_immutable(tag + ".wn", dwn.download(), wn);
        check_immutable(tag + ".dn", ddn.download(), dn);
        check_immutable(tag + ".wup", dwup.download(), wup);

        if (c.need_wgrad && ((c.n_embd <= 64 && c.R <= 64) || (c.n_embd == 16 && c.R == 256))) {
            auto vx   = rand_vec(rng, x_nel, -1.0f, 1.0f);
            auto vwn  = rand_vec(rng, hc_dim, -1.0f, 1.0f);
            auto vdn  = rand_vec(rng, dn_nel, -1.0f, 1.0f);
            auto vwup = rand_vec(rng, wup_nel, -1.0f, 1.0f);
            auto xd = to_d(x), wnd = to_d(wn), dnd = to_d(dn), wupd = to_d(wup);
            auto vxd = to_d(vx), vwnd = to_d(vwn), vdnd = to_d(vdn), vwupd = to_d(vwup);
            const double h = 1e-6;
            std::vector<double> xp(x_nel), xm(x_nel), wnp(hc_dim), wnm(hc_dim),
                                dnp(dn_nel), dnm(dn_nel), wupp(wup_nel), wupm(wup_nel);
            for (size_t i = 0; i < x_nel; ++i)   { xp[i] = xd[i] + h * vxd[i]; xm[i] = xd[i] - h * vxd[i]; }
            for (size_t i = 0; i < hc_dim; ++i)  { wnp[i] = wnd[i] + h * vwnd[i]; wnm[i] = wnd[i] - h * vwnd[i]; }
            for (size_t i = 0; i < dn_nel; ++i)  { dnp[i] = dnd[i] + h * vdnd[i]; dnm[i] = dnd[i] - h * vdnd[i]; }
            for (size_t i = 0; i < wup_nel; ++i) { wupp[i] = wupd[i] + h * vwupd[i]; wupm[i] = wupd[i] - h * vwupd[i]; }
            auto yp = up_fwd_d(xp, wnp, dnp, wupp, c.n_embd, c.hc, c.T, c.R, c.hc_inj, c.out_scale);
            auto ym = up_fwd_d(xm, wnm, dnm, wupm, c.n_embd, c.hc, c.T, c.R, c.hc_inj, c.out_scale);
            std::vector<double> jv(out_nel);
            for (size_t i = 0; i < out_nel; ++i) jv[i] = (yp[i] - ym[i]) / (2.0 * h);
            const double lhs = dot_d(to_d(go), jv);
            const double rhs = dot_fd(gx_got, vx) + dot_fd(gwn_got, vwn) + dot_fd(gdn_got, vdn) + dot_fd(gwup_got, vwup);
            check_adjoint(tag, lhs, rhs);
        }
    }
    std::printf("  UP   done: max_rel_l2=%.3e (%s) max_adj=%.3e (%s)\n",
                g_op_max_parity, g_op_max_parity_tag.c_str(),
                g_op_max_adjoint, g_op_max_adjoint_tag.c_str());
    reset_op_stats();
}

static void test_unsupported_and_aliasing() {
    DevBuf<float> buf(4096);
    float * p = buf.p;
    float * q = buf.p + 1024;
    float * r = buf.p + 2048;
    float * s = buf.p + 3072;

    // PRE unsupported + aliasing
    {
        amp_hc_pre_args a{};
        a.x = p; a.w = q; a.g_out = r; a.gx = s; a.gw = s + 256;
        a.n_embd = 16; a.hc = 4; a.T = 2;
        a.w_ne[0] = 4; a.w_ne[1] = 2; a.w_ne[2] = 1; a.w_ne[3] = 1;
        a.x_ne3 = 1; a.out_ne[0] = 16; a.out_ne[1] = 2; a.out_ne[2] = 1; a.out_ne[3] = 1;
        a.scale = 1.0f; a.gated = 0;
        CHECK_STATUS(amp_hc_pre_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "PRE valid");

        auto b = a; b.w_ne[0] = 5;
        CHECK_STATUS(amp_hc_pre_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "PRE bad w_ne");
        b = a; b.x_ne3 = 2;
        CHECK_STATUS(amp_hc_pre_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "PRE x_ne3!=1");
        b = a; b.scale = std::numeric_limits<float>::quiet_NaN();
        CHECK_STATUS(amp_hc_pre_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "PRE NaN scale");
        b = a; b.gx = const_cast<float *>(b.x);
        CHECK_STATUS(amp_hc_pre_bwd_cuda(b, 0), AMP_TAPE_HC_INVALID_ARG, "PRE gx==x alias");
        b = a; b.gw = b.gx;
        CHECK_STATUS(amp_hc_pre_bwd_cuda(b, 0), AMP_TAPE_HC_INVALID_ARG, "PRE gw==gx overlap");
    }

    // POST unsupported + aliasing
    {
        amp_hc_post_args a{};
        a.x = p; a.residual = q; a.post = r; a.comb = nullptr; a.g_out = r + 128;
        a.gx = s; a.gres = s + 128; a.gpost = s + 512; a.gcomb = nullptr;
        a.n_embd = 8; a.hc = 4; a.T = 2;
        a.x_ne[0] = 8; a.x_ne[1] = 2; a.x_ne[2] = 1; a.x_ne[3] = 1;
        a.res_ne[0] = 8; a.res_ne[1] = 4; a.res_ne[2] = 2; a.res_ne[3] = 1;
        a.post_ne[0] = 4; a.post_ne[1] = 2; a.post_ne[2] = 1; a.post_ne[3] = 1;
        a.out_ne[0] = 8; a.out_ne[1] = 4; a.out_ne[2] = 2; a.out_ne[3] = 1;
        CHECK_STATUS(amp_hc_post_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "POST valid");

        auto b = a; b.op_param0 = 1;
        CHECK_STATUS(amp_hc_post_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "POST op_param0!=0");
        b = a; b.hc = 17; b.res_ne[1] = 17; b.post_ne[0] = 17; b.out_ne[1] = 17;
        b.comb = p + 512; b.gcomb = s + 768; b.comb_ne[0] = 17; b.comb_ne[1] = 17; b.comb_ne[2] = 2; b.comb_ne[3] = 1;
        CHECK_STATUS(amp_hc_post_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "POST comb hc=17");
        b = a; b.gres = const_cast<float *>(b.g_out);
        CHECK_STATUS(amp_hc_post_bwd_cuda(b, 0), AMP_TAPE_HC_INVALID_ARG, "POST gres==g_out alias");
    }

    // COMB unsupported + aliasing
    {
        amp_hc_comb_args a{};
        a.mixes = p; a.scale = q; a.base = q + 16; a.g_out = r;
        a.gmix = s; a.gscale = s + 256; a.gbase = s + 272;
        a.hc = 4; a.mix_dim = 24; a.T = 2; a.mix_ne2 = 1; a.mix_ne3 = 1; a.scale_len = 4; a.base_len = 24;
        a.out_ne[0] = 4; a.out_ne[1] = 4; a.out_ne[2] = 2; a.out_ne[3] = 1;
        a.eps = 1e-6f; a.n_iter = 20;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "COMB valid");

        auto b = a; b.hc = 3;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "COMB hc!=4");
        b = a; b.mix_ne2 = 2;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "COMB mix_ne2!=1");
        b = a; b.n_iter = 0;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "COMB n_iter=0");
        b = a; b.n_iter = 161;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "COMB n_iter=161");
        b = a; b.eps = -1e-6f;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "COMB eps<0");
        b = a; b.scale_len = 2;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "COMB scale_len<3");
        b = a; b.gmix = const_cast<float *>(b.mixes);
        CHECK_STATUS(amp_hc_comb_bwd_cuda(b, 0), AMP_TAPE_HC_INVALID_ARG, "COMB gmix==mixes alias");
    }

    // DOWN unsupported + aliasing
    {
        amp_hc_down_args a{};
        a.x = p; a.w_norm = p + 256; a.w_down = q; a.w_inject = nullptr; a.g_out = r;
        a.gx = s; a.gwn = s + 256;
        a.n_embd = 8; a.hc = 4; a.T = 2; a.R = 4; a.hc_inj = 0;
        a.g_out_nel = (4 + 0 + 4) * 2; a.x_ne3 = 1; a.w_down_ne0 = 32;
        a.eps = 1e-6f; a.lo_scale = 0.25f; a.inj_scale = 0.25f;
        CHECK_STATUS(amp_hc_down_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "DOWN valid");

        auto b = a; b.hc_inj = 4; b.g_out_nel = (4 + 4 + 4) * 2;
        CHECK_STATUS(amp_hc_down_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "DOWN inj mismatch");
        b = a; b.w_inject = p + 512; b.hc_inj = 4; b.w_inj_ne0 = 32; b.w_inj_ne1 = 3; b.g_out_nel = (4 + 4 + 4) * 2;
        CHECK_STATUS(amp_hc_down_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "DOWN w_inj_ne1 mismatch");
        b = a; b.R = 13000; b.g_out_nel = (13000 + 4) * 2;
        CHECK_STATUS(amp_hc_down_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "DOWN smem overflow");
        b = a; b.hc = 17; b.w_down_ne0 = 17 * 8; b.g_out_nel = (4 + 17) * 2;
        CHECK_STATUS(amp_hc_down_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "DOWN hc=17");
        b = a; b.gx = const_cast<float *>(b.x);
        CHECK_STATUS(amp_hc_down_bwd_cuda(b, 0), AMP_TAPE_HC_INVALID_ARG, "DOWN gx==x alias");
    }

    // UP unsupported + aliasing
    {
        amp_hc_up_args a{};
        a.x = p; a.w_norm = p + 256; a.dn = q; a.w_up = q + 256; a.g_out = r;
        a.gx = s; a.gwn = s + 256; a.gdn = s + 512;
        a.n_embd = 8; a.hc = 4; a.T = 2; a.R = 4; a.hc_inj = 4;
        a.dn_nel = (4 + 4 + 4) * 2; a.x_ne3 = 1; a.w_up_ne1 = 32;
        a.out_ne[0] = 8; a.out_ne[1] = 2; a.out_ne[2] = 1; a.out_ne[3] = 1;
        a.out_scale = 0.25f;
        CHECK_STATUS(amp_hc_up_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "UP valid");

        auto b = a; b.R = 7000; b.dn_nel = (7000 + 4 + 4) * 2;
        CHECK_STATUS(amp_hc_up_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "UP smem overflow");
        b = a; b.hc_inj = 17; b.dn_nel = (4 + 17 + 4) * 2;
        CHECK_STATUS(amp_hc_up_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "UP hc_inj=17");
        b = a; b.out_scale = std::numeric_limits<float>::infinity();
        CHECK_STATUS(amp_hc_up_bwd_cuda(b, 0), AMP_TAPE_HC_UNSUPPORTED, "UP inf scale");
        b = a; b.gdn = const_cast<float *>(b.dn);
        CHECK_STATUS(amp_hc_up_bwd_cuda(b, 0), AMP_TAPE_HC_INVALID_ARG, "UP gdn==dn alias");
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("  UNSUPPORTED/ALIAS tests done.\n");
}

static void test_p1_edge_cases(std::mt19937 & rng) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    auto check_nan = [](const std::string & name, float v) {
        ++g_checks;
        if (!std::isnan(v)) {
            std::fprintf(stderr, "FAIL nan_prop %s: got=%g expected=NaN\n", name.c_str(), v);
            ++g_failures;
        }
    };

    // P1-1: NaN propagation in gated PRE
    {
        const int64_t E = 8, hc = 4, T = 2;
        const size_t x_nel = (size_t) (E * hc * T), o_nel = (size_t) (E * T);
        auto x = rand_vec(rng, x_nel, -1.0f, 1.0f);
        auto w = rand_vec(rng, x_nel, -1.0f, 1.0f);
        auto go = rand_vec(rng, o_nel, -1.0f, 1.0f);
        w[11] = qnan;
        DevBuf<float> dx(x_nel), dw(x_nel), dgo(o_nel), dgx(x_nel), dgw(x_nel);
        dx.upload(x); dw.upload(w); dgo.upload(go); dgx.fill_poison(); dgw.fill_poison();
        amp_hc_pre_args a{};
        a.x = dx.p; a.w = dw.p; a.g_out = dgo.p; a.gx = dgx.p; a.gw = dgw.p;
        a.n_embd = E; a.hc = hc; a.T = T;
        a.w_ne[0] = E; a.w_ne[1] = hc; a.w_ne[2] = T; a.w_ne[3] = 1;
        a.x_ne3 = 1; a.out_ne[0] = E; a.out_ne[1] = T; a.out_ne[2] = 1; a.out_ne[3] = 1;
        a.scale = 0.25f; a.gated = 1;
        CHECK_STATUS(amp_hc_pre_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "PRE nan");
        CHECK_CUDA(cudaDeviceSynchronize());
        auto gx = dgx.download(), gw = dgw.download();
        check_nan("PRE_nan.gx[11]", gx[11]);
        check_nan("PRE_nan.gw[11]", gw[11]);
        ++g_checks;
        if (!std::isfinite(gx[10]) || !std::isfinite(gw[10])) {
            std::fprintf(stderr, "FAIL nan_prop PRE_nan leaked to index 10\n");
            ++g_failures;
        }
    }

    // P1-1: NaN propagation + +/-40 clamping parity in DOWN
    {
        const int64_t E = 8, hc = 4, T = 2, R = 4;
        const int32_t hc_inj = 4;
        const size_t hc_dim = (size_t) (hc * E), x_nel = hc_dim * (size_t) T;
        const size_t wd_nel = (size_t) R * hc_dim, wi_nel = (size_t) hc_inj * hc_dim;
        const size_t o_nel = (size_t) (R + hc_inj + hc) * (size_t) T;
        auto x = rand_vec(rng, x_nel, -1.0f, 1.0f);
        auto wn = rand_vec(rng, hc_dim, 0.8f, 1.2f);
        auto wd = rand_vec(rng, wd_nel, -12.0f, 12.0f); // pushes lo_scale*total past +/-40
        auto wi = rand_vec(rng, wi_nel, -12.0f, 12.0f); // pushes inj_scale*total past +/-40
        auto go = rand_vec(rng, o_nel, -1.0f, 1.0f);

        std::vector<float> gx_r, gwn_r, gwd_r, gwi_r, xnh_r, gzdh_r, gzih_r;
        down_bwd_cpu(x, wn, wd, &wi, go, E, hc, T, R, hc_inj, 1e-5f, 1.0f, 1.0f,
                     gx_r, gwn_r, gwd_r, gwi_r, xnh_r, gzdh_r, gzih_r);

        DevBuf<float> dx(x_nel), dwn(hc_dim), dwd(wd_nel), dwi(wi_nel), dgo(o_nel);
        DevBuf<float> dgx(x_nel), dgwn(hc_dim), dgwd(wd_nel), dgwi(wi_nel);
        DevBuf<float> dgzdh((size_t) (R * T)), dgzih((size_t) (hc_inj * T));
        dx.upload(x); dwn.upload(wn); dwd.upload(wd); dwi.upload(wi); dgo.upload(go);
        dgx.fill_poison(); dgwn.fill_poison(); dgwd.fill_poison(); dgwi.fill_poison();
        dgzdh.fill_poison(); dgzih.fill_poison();

        amp_hc_down_args a{};
        a.x = dx.p; a.w_norm = dwn.p; a.w_down = dwd.p; a.w_inject = dwi.p; a.g_out = dgo.p;
        a.gx = dgx.p; a.gwn = dgwn.p; a.gwd = dgwd.p; a.gwi = dgwi.p;
        a.gz_d_hook = dgzdh.p; a.gz_i_hook = dgzih.p;
        a.n_embd = E; a.hc = hc; a.T = T; a.R = R; a.hc_inj = hc_inj;
        a.g_out_nel = (int64_t) o_nel; a.x_ne3 = 1;
        a.w_down_ne0 = (int64_t) hc_dim; a.w_inj_ne0 = (int64_t) hc_dim; a.w_inj_ne1 = hc_inj;
        a.eps = 1e-5f; a.lo_scale = 1.0f; a.inj_scale = 1.0f;
        CHECK_STATUS(amp_hc_down_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "DOWN clamp40");
        CHECK_CUDA(cudaDeviceSynchronize());
        check_parity("DOWN_clamp40.gx", dgx.download(), gx_r);
        check_parity("DOWN_clamp40.gz_d_hook", dgzdh.download(), gzdh_r);
        check_parity("DOWN_clamp40.gz_i_hook", dgzih.download(), gzih_r);

        // Now inject NaN in w_inject row 0 -> gz_i_hook[0] must be NaN
        wi[0] = qnan;
        dwi.upload(wi);
        CHECK_STATUS(amp_hc_down_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "DOWN nan");
        CHECK_CUDA(cudaDeviceSynchronize());
        auto gzi = dgzih.download();
        check_nan("DOWN_nan.gz_i_hook[0]", gzi[0]);
        check_nan("DOWN_nan.gx[0]", dgx.download()[0]);
    }

    // P1-1: NaN propagation + +/-40 clamping parity in UP
    {
        const int64_t E = 8, hc = 4, T = 2, R = 4;
        const int32_t hc_inj = 4;
        const size_t hc_dim = (size_t) (hc * E), x_nel = hc_dim * (size_t) T;
        const size_t dn_nel = (size_t) (R + hc_inj + hc) * (size_t) T;
        const size_t wup_nel = hc_dim * (size_t) R, o_nel = (size_t) (E * T);
        auto x = rand_vec(rng, x_nel, -1.0f, 1.0f);
        auto wn = rand_vec(rng, hc_dim, 0.8f, 1.2f);
        auto dn = rand_vec(rng, dn_nel, 1.0f, 3.0f);
        auto wup = rand_vec(rng, wup_nel, -15.0f, 15.0f); // pushes gate past +/-40
        auto go = rand_vec(rng, o_nel, -1.0f, 1.0f);

        std::vector<float> gx_r, gwn_r, gdn_r, gwup_r, guh_r;
        up_bwd_cpu(x, wn, dn, wup, go, E, hc, T, R, hc_inj, 0.25f, gx_r, gwn_r, gdn_r, gwup_r, guh_r);

        DevBuf<float> dx(x_nel), dwn(hc_dim), ddn(dn_nel), dwup(wup_nel), dgo(o_nel);
        DevBuf<float> dgx(x_nel), dgwn(hc_dim), dgdn(dn_nel), dgwup(wup_nel), dguh(x_nel);
        dx.upload(x); dwn.upload(wn); ddn.upload(dn); dwup.upload(wup); dgo.upload(go);
        dgx.fill_poison(); dgwn.fill_poison(); dgdn.fill_poison(); dgwup.fill_poison(); dguh.fill_poison();

        amp_hc_up_args a{};
        a.x = dx.p; a.w_norm = dwn.p; a.dn = ddn.p; a.w_up = dwup.p; a.g_out = dgo.p;
        a.gx = dgx.p; a.gwn = dgwn.p; a.gdn = dgdn.p; a.gwup = dgwup.p; a.g_up_hook = dguh.p;
        a.n_embd = E; a.hc = hc; a.T = T; a.R = R; a.hc_inj = hc_inj;
        a.dn_nel = (int64_t) dn_nel; a.x_ne3 = 1; a.w_up_ne1 = (int64_t) hc_dim;
        a.out_ne[0] = E; a.out_ne[1] = T; a.out_ne[2] = 1; a.out_ne[3] = 1;
        a.out_scale = 0.25f;
        CHECK_STATUS(amp_hc_up_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "UP clamp40");
        CHECK_CUDA(cudaDeviceSynchronize());
        check_parity("UP_clamp40.gx", dgx.download(), gx_r);
        check_parity("UP_clamp40.gdn", dgdn.download(), gdn_r);
        check_parity("UP_clamp40.g_up_hook", dguh.download(), guh_r);

        // Now inject NaN in dn activation slice for token 0 -> gx/gwn/gdn/hook must be NaN
        dn[0] = qnan;
        ddn.upload(dn);
        CHECK_STATUS(amp_hc_up_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "UP nan");
        CHECK_CUDA(cudaDeviceSynchronize());
        check_nan("UP_nan.gx[0]", dgx.download()[0]);
        check_nan("UP_nan.gwn[0]", dgwn.download()[0]);
        check_nan("UP_nan.gdn[0]", dgdn.download()[0]);
        check_nan("UP_nan.g_up_hook[0]", dguh.download()[0]);
    }

    // P1-3: POST without comb and residual == nullptr
    {
        const int64_t E = 64, hc = 4, T = 5;
        const size_t x_nel = (size_t) (E * T), r_nel = (size_t) (E * hc * T), p_nel = (size_t) (hc * T);
        auto x = rand_vec(rng, x_nel, -1.5f, 1.5f);
        auto dummy_res = std::vector<float>(r_nel, 0.0f);
        auto post = rand_vec(rng, p_nel, -1.5f, 1.5f);
        auto go = rand_vec(rng, r_nel, -1.5f, 1.5f);
        std::vector<float> gx_r, gr_r, gp_r, gc_r;
        post_bwd_cpu(x, dummy_res, post, nullptr, go, E, hc, T, gx_r, gr_r, gp_r, gc_r);

        DevBuf<float> dx(x_nel), dp(p_nel), dgo(r_nel), dgx(x_nel), dgr(r_nel), dgp(p_nel);
        dx.upload(x); dp.upload(post); dgo.upload(go);
        dgx.fill_poison(); dgr.fill_poison(); dgp.fill_poison();

        amp_hc_post_args a{};
        a.x = dx.p; a.residual = nullptr; a.post = dp.p; a.comb = nullptr; a.g_out = dgo.p;
        a.gx = dgx.p; a.gres = dgr.p; a.gpost = dgp.p; a.gcomb = nullptr;
        a.n_embd = E; a.hc = hc; a.T = T;
        a.x_ne[0] = E; a.x_ne[1] = T; a.x_ne[2] = 1; a.x_ne[3] = 1;
        a.res_ne[0] = E; a.res_ne[1] = hc; a.res_ne[2] = T; a.res_ne[3] = 1;
        a.post_ne[0] = hc; a.post_ne[1] = T; a.post_ne[2] = 1; a.post_ne[3] = 1;
        a.out_ne[0] = E; a.out_ne[1] = hc; a.out_ne[2] = T; a.out_ne[3] = 1;
        CHECK_STATUS(amp_hc_post_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "POST nocomb residual=null");
        CHECK_CUDA(cudaDeviceSynchronize());
        check_parity("POST_nullres.gx", dgx.download(), gx_r);
        check_parity("POST_nullres.gres", dgr.download(), gr_r);
        check_parity("POST_nullres.gpost", dgp.download(), gp_r);
    }

    // P2-7/8: COMB peaked softmax + gscale-only + gbase-only
    {
        const int64_t T = 17, sc_len = 4, b_len = 24;
        const size_t m_nel = (size_t) (24 * T), o_nel = (size_t) (16 * T);
        auto mixes = rand_vec(rng, m_nel, -6.0f, 6.0f);
        auto scale = std::vector<float>{ 0.3f, 0.4f, 1.0f, 0.1f };
        auto base = rand_vec(rng, (size_t) b_len, -1.0f, 1.0f);
        auto go = rand_vec(rng, o_nel, -1.0f, 1.0f);

        std::vector<float> gm_r, gs_r, gb_r;
        comb_bwd_cpu(mixes, scale, base, go, T, 1e-6f, 20, gm_r, gs_r, gb_r);

        DevBuf<float> dm(m_nel), ds((size_t) sc_len), db((size_t) b_len), dgo(o_nel);
        DevBuf<float> dgm(m_nel), dgs((size_t) sc_len), dgb((size_t) b_len);
        dm.upload(mixes); ds.upload(scale); db.upload(base); dgo.upload(go);

        // gscale only
        dgm.fill_poison(); dgs.fill_poison();
        amp_hc_comb_args a{};
        a.mixes = dm.p; a.scale = ds.p; a.base = db.p; a.g_out = dgo.p;
        a.gmix = dgm.p; a.gscale = dgs.p; a.gbase = nullptr;
        a.hc = 4; a.mix_dim = 24; a.T = T; a.mix_ne2 = 1; a.mix_ne3 = 1;
        a.scale_len = sc_len; a.base_len = b_len;
        a.out_ne[0] = 4; a.out_ne[1] = 4; a.out_ne[2] = T; a.out_ne[3] = 1;
        a.eps = 1e-6f; a.n_iter = 20;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "COMB peaked gscale-only");
        CHECK_CUDA(cudaDeviceSynchronize());
        check_parity("COMB_peaked.gmix", dgm.download(), gm_r);
        check_parity("COMB_peaked.gscale", dgs.download(), gs_r);

        // gbase only
        dgm.fill_poison(); dgb.fill_poison();
        a.gscale = nullptr; a.gbase = dgb.p;
        CHECK_STATUS(amp_hc_comb_bwd_cuda(a, 0), AMP_TAPE_HC_OK, "COMB peaked gbase-only");
        CHECK_CUDA(cudaDeviceSynchronize());
        check_parity("COMB_peaked.gbase", dgb.download(), gb_r);
    }

    std::printf("  EDGE done: max_rel_l2=%.3e (%s)\n", g_op_max_parity, g_op_max_parity_tag.c_str());
    reset_op_stats();
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("test_hc running on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    std::mt19937 rng(20261231u);
    test_pre(rng);
    test_post(rng);
    test_comb(rng);
    test_down(rng);
    test_up(rng);
    test_p1_edge_cases(rng);
    test_unsupported_and_aliasing();

    std::printf("SUMMARY: checks=%d (parity=%d adjoint=%d zero=%d other=%d) failures=%d\n",
                g_checks, g_parity_checks, g_adj_checks, g_zero_checks,
                g_checks - g_parity_checks - g_adj_checks - g_zero_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
