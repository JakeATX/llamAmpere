#include "amp_tape_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(_WIN32) && !defined(__MINGW32__)
static inline int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static inline int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

// Verbatim CPU reference copies from tools/amp-quant/amp_yaqa.cpp for standalone GPU testing.
namespace ref_cpu {

static bool ssm_conv_bwd_cpu(
        const float * g_out,
        const float * conv_kernel,
        int64_t nc, int64_t ncs, int64_t nr, int64_t n_t, int64_t n_s,
        float * g_src0_out) {
    if (!g_out || !conv_kernel || !g_src0_out) return false;
    if (nc <= 0 || nr <= 0 || n_t <= 0 || n_s <= 0 || ncs != nc - 1 + n_t) return false;

    const size_t total_out = (size_t) ncs * (size_t) nr * (size_t) n_s;
    std::memset(g_src0_out, 0, total_out * sizeof(float));

    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        for (int64_t i1 = 0; i1 < nr; ++i1) {
            const float * c_row = conv_kernel + (size_t) i1 * (size_t) nc;
            float *       dst_r = g_src0_out + (size_t) (i3 * nr + i1) * (size_t) ncs;
            for (int64_t i2 = 0; i2 < n_t; ++i2) {
                const float go = g_out[(size_t) ((i3 * n_t + i2) * nr + i1)];
                if (go == 0.0f) continue;
                for (int64_t i0 = 0; i0 < nc; ++i0) {
                    dst_r[(size_t) (i2 + i0)] += go * c_row[(size_t) i0];
                }
            }
        }
    }
    return true;
}

static bool ssm_conv_fwd_f64(
        const double * x,
        const float * conv_kernel,
        int64_t nc, int64_t ncs, int64_t nr, int64_t n_t, int64_t n_s,
        double * y_out) {
    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        for (int64_t i2 = 0; i2 < n_t; ++i2) {
            for (int64_t i1 = 0; i1 < nr; ++i1) {
                double acc = 0.0;
                for (int64_t i0 = 0; i0 < nc; ++i0) {
                    acc += x[(size_t) ((i3 * nr + i1) * ncs + (i2 + i0))] *
                           (double) conv_kernel[(size_t) (i1 * nc + i0)];
                }
                y_out[(size_t) ((i3 * n_t + i2) * nr + i1)] = acc;
            }
        }
    }
    return true;
}

static bool gdn_bwd_cpu(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * state_init,
        const float * g_attn_out,
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        float * gq_out,
        float * gk_out,
        float * gv_out,
        float * gg_out,
        float * gbeta_out,
        float * gstate_out) {
    if (!q || !k || !v || !g || !beta || !g_attn_out || !gq_out || !gk_out || !gv_out || !gg_out || !gbeta_out) {
        return false;
    }
    const size_t q_nel = (size_t) S_v * (size_t) H_q * (size_t) T * (size_t) B_q;
    const size_t k_nel = (size_t) S_v * (size_t) H_k * (size_t) T * (size_t) B_k;
    const size_t v_nel = (size_t) S_v * (size_t) H   * (size_t) T * (size_t) B;
    const size_t g_nel = (size_t) G_d * (size_t) H   * (size_t) T * (size_t) B;
    const size_t b_nel = (size_t) H   * (size_t) T   * (size_t) B;
    std::memset(gq_out,    0, q_nel * sizeof(float));
    std::memset(gk_out,    0, k_nel * sizeof(float));
    std::memset(gv_out,    0, v_nel * sizeof(float));
    std::memset(gg_out,    0, g_nel * sizeof(float));
    std::memset(gbeta_out, 0, b_nel * sizeof(float));
    if (gstate_out) {
        std::memset(gstate_out, 0, (size_t) S_v * (size_t) S_v * (size_t) H * (size_t) B * sizeof(float));
    }

    const bool    kda     = (G_d == S_v);
    const float   scale   = 1.0f / std::sqrt((float) S_v);
    const int64_t rq3     = B / B_q;
    const int64_t rk3     = B / B_k;
    const size_t  ss      = (size_t) S_v * (size_t) S_v;

    std::vector<float> M_hist((size_t) (T + 1) * ss);
    std::vector<float> diff_hist((size_t) T * (size_t) S_v);
    std::vector<float> delta_hist((size_t) T * (size_t) S_v);
    std::vector<float> dM(ss);
    std::vector<float> d_pred((size_t) S_v), decay((size_t) S_v);

    for (int64_t ir = 0; ir < B * H; ++ir) {
        const int64_t h   = ir % H;
        const int64_t b   = ir / H;
        const int64_t iq1 = h % H_q;
        const int64_t ik1 = h % H_k;
        const int64_t iq3 = b / rq3;
        const int64_t ik3 = b / rk3;

        if (state_init) {
            std::memcpy(M_hist.data(), state_init + (size_t) (b * H + h) * ss, ss * sizeof(float));
        } else {
            std::memset(M_hist.data(), 0, ss * sizeof(float));
        }

        for (int64_t t = 0; t < T; ++t) {
            const float * k_t    = k + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
            const float * v_t    = v + (size_t) (((b   * T + t) * H   + h  ) * S_v);
            const float * g_t    = g + (size_t) (((b   * T + t) * H   + h  ) * G_d);
            const float   beta_t = beta[(size_t) ((b * T + t) * H + h)];
            const float * M_prev = M_hist.data() + (size_t) t * ss;
            float *       M_cur  = M_hist.data() + (size_t) (t + 1) * ss;
            float *       df_t   = diff_hist.data()  + (size_t) t * (size_t) S_v;
            float *       dl_t   = delta_hist.data() + (size_t) t * (size_t) S_v;

            if (kda) {
                for (int64_t i = 0; i < S_v; ++i) decay[(size_t) i] = std::exp(std::clamp(g_t[i], -60.0f, 20.0f));
                for (int64_t j = 0; j < S_v; ++j) {
                    const float * mp = M_prev + (size_t) j * (size_t) S_v;
                    float *       mc = M_cur  + (size_t) j * (size_t) S_v;
                    float pred = 0.0f;
                    for (int64_t i = 0; i < S_v; ++i) {
                        const float mt = mp[i] * decay[(size_t) i];
                        mc[i] = mt;
                        pred += mt * k_t[i];
                    }
                    const float diff = v_t[j] - pred;
                    const float del  = diff * beta_t;
                    df_t[j] = diff;
                    dl_t[j] = del;
                    for (int64_t i = 0; i < S_v; ++i) mc[i] += del * k_t[i];
                }
            } else {
                const float a = std::exp(std::clamp(g_t[0], -60.0f, 20.0f));
                for (int64_t j = 0; j < S_v; ++j) {
                    const float * mp = M_prev + (size_t) j * (size_t) S_v;
                    float *       mc = M_cur  + (size_t) j * (size_t) S_v;
                    float pred = 0.0f;
                    for (int64_t i = 0; i < S_v; ++i) {
                        const float mt = mp[i] * a;
                        mc[i] = mt;
                        pred += mt * k_t[i];
                    }
                    const float diff = v_t[j] - pred;
                    const float del  = diff * beta_t;
                    df_t[j] = diff;
                    dl_t[j] = del;
                    for (int64_t i = 0; i < S_v; ++i) mc[i] += del * k_t[i];
                }
            }
        }

        std::memset(dM.data(), 0, ss * sizeof(float));
        for (int64_t t = T - 1; t >= 0; --t) {
            const float * q_t    = q          + (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
            const float * k_t    = k          + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
            const float * g_t    = g          + (size_t) (((b   * T + t) * H   + h  ) * G_d);
            const float   beta_t = beta[(size_t) ((b * T + t) * H + h)];
            const float * dy_t   = g_attn_out + (size_t) (((b   * T + t) * H   + h  ) * S_v);
            const float * M_prev = M_hist.data() + (size_t) t * ss;
            const float * M_cur  = M_hist.data() + (size_t) (t + 1) * ss;
            const float * df_t   = diff_hist.data()  + (size_t) t * (size_t) S_v;
            const float * dl_t   = delta_hist.data() + (size_t) t * (size_t) S_v;

            float * dq_t = gq_out + (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
            float * dk_t = gk_out + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
            float * dv_t = gv_out + (size_t) (((b   * T + t) * H   + h  ) * S_v);
            float * dg_t = gg_out + (size_t) (((b   * T + t) * H   + h  ) * G_d);

            for (int64_t j = 0; j < S_v; ++j) {
                const float   dys = scale * dy_t[j];
                const float * mc  = M_cur + (size_t) j * (size_t) S_v;
                float *       dm  = dM.data() + (size_t) j * (size_t) S_v;
                for (int64_t i = 0; i < S_v; ++i) {
                    dq_t[i] += dys * mc[i];
                    dm[i]   += dys * q_t[i];
                }
            }

            float dbeta = 0.0f;
            for (int64_t j = 0; j < S_v; ++j) {
                const float * dm  = dM.data() + (size_t) j * (size_t) S_v;
                const float   del = dl_t[j];
                float dd = 0.0f;
                for (int64_t i = 0; i < S_v; ++i) {
                    dd      += dm[i] * k_t[i];
                    dk_t[i] += dm[i] * del;
                }
                dbeta += dd * df_t[j];
                const float ddiff = beta_t * dd;
                dv_t[j] = ddiff;
                d_pred[(size_t) j] = -ddiff;
            }
            gbeta_out[(size_t) ((b * T + t) * H + h)] = dbeta;

            if (kda) {
                for (int64_t i = 0; i < S_v; ++i) decay[(size_t) i] = std::exp(std::clamp(g_t[i], -60.0f, 20.0f));
                for (int64_t j = 0; j < S_v; ++j) {
                    const float   dp = d_pred[(size_t) j];
                    const float * mp = M_prev + (size_t) j * (size_t) S_v;
                    float *       dm = dM.data() + (size_t) j * (size_t) S_v;
                    for (int64_t i = 0; i < S_v; ++i) {
                        const float a   = decay[(size_t) i];
                        const float mt  = mp[i] * a;
                        dk_t[i]        += dp * mt;
                        const float dmt = dm[i] + dp * k_t[i];
                        dg_t[i]        += dmt * mt;
                        dm[i]           = dmt * a;
                    }
                }
            } else {
                const float a = std::exp(std::clamp(g_t[0], -60.0f, 20.0f));
                double dg_sum = 0.0;
                for (int64_t j = 0; j < S_v; ++j) {
                    const float   dp = d_pred[(size_t) j];
                    const float * mp = M_prev + (size_t) j * (size_t) S_v;
                    float *       dm = dM.data() + (size_t) j * (size_t) S_v;
                    for (int64_t i = 0; i < S_v; ++i) {
                        const float mt  = mp[i] * a;
                        dk_t[i]        += dp * mt;
                        const float dmt = dm[i] + dp * k_t[i];
                        dg_sum         += (double) dmt * (double) mt;
                        dm[i]           = dmt * a;
                    }
                }
                dg_t[0] = (float) dg_sum;
            }
        }

        if (gstate_out) {
            std::memcpy(gstate_out + (size_t) (b * H + h) * ss, dM.data(), ss * sizeof(float));
        }
    }
    return true;
}

// Forward Jacobian-vector product J*v for the exact GDN recurrence in FP64.
static void gdn_jvp_f64(
        const float * q, const float * k, const float * v, const float * g,
        const float * beta, const float * s0,
        const float * dq, const float * dk, const float * dv, const float * dg,
        const float * dbeta, const float * ds0,
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        std::vector<double> & dy_out) {
    const bool kda = (G_d == S_v);
    const double scale = 1.0 / std::sqrt((double) S_v);
    const int64_t rq3 = B / B_q, rk3 = B / B_k;
    const size_t ss = (size_t) S_v * (size_t) S_v;
    dy_out.assign((size_t) S_v * (size_t) H * (size_t) T * (size_t) B, 0.0);

    std::vector<double> M(ss), dM(ss), a(S_v), da(S_v);
    for (int64_t ir = 0; ir < B * H; ++ir) {
        const int64_t h = ir % H, b = ir / H;
        const int64_t iq1 = h % H_q, ik1 = h % H_k;
        const int64_t iq3 = b / rq3, ik3 = b / rk3;

        for (size_t idx = 0; idx < ss; ++idx) {
            M[idx]  = s0  ? (double) s0[(size_t) ir * ss + idx]  : 0.0;
            dM[idx] = ds0 ? (double) ds0[(size_t) ir * ss + idx] : 0.0;
        }

        for (int64_t t = 0; t < T; ++t) {
            const float * q_t  = q  + (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
            const float * k_t  = k  + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
            const float * v_t  = v  + (size_t) (((b   * T + t) * H   + h  ) * S_v);
            const float * g_t  = g  + (size_t) (((b   * T + t) * H   + h  ) * G_d);
            const double  bt   = (double) beta[(size_t) ((b * T + t) * H + h)];

            const float * dq_t = dq + (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
            const float * dk_t = dk + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
            const float * dv_t = dv + (size_t) (((b   * T + t) * H   + h  ) * S_v);
            const float * dg_t = dg + (size_t) (((b   * T + t) * H   + h  ) * G_d);
            const double  dbt  = (double) dbeta[(size_t) ((b * T + t) * H + h)];

            double * y_t = dy_out.data() + (size_t) (((b * T + t) * H + h) * S_v);

            if (kda) {
                for (int64_t i = 0; i < S_v; ++i) {
                    const double gv = (double) std::clamp(g_t[i], -60.0f, 20.0f);
                    a[i]  = std::exp(gv);
                    da[i] = a[i] * (double) dg_t[i];
                }
            } else {
                const double gv = (double) std::clamp(g_t[0], -60.0f, 20.0f);
                const double av = std::exp(gv);
                const double dav = av * (double) dg_t[0];
                for (int64_t i = 0; i < S_v; ++i) { a[i] = av; da[i] = dav; }
            }

            for (int64_t j = 0; j < S_v; ++j) {
                const size_t ro = (size_t) j * (size_t) S_v;
                double pred = 0.0, dpred = 0.0;
                for (int64_t i = 0; i < S_v; ++i) {
                    const double mt  = M[ro + i] * a[i];
                    const double dmt = dM[ro + i] * a[i] + M[ro + i] * da[i];
                    M[ro + i]  = mt;
                    dM[ro + i] = dmt;
                    pred  += mt * (double) k_t[i];
                    dpred += dmt * (double) k_t[i] + mt * (double) dk_t[i];
                }
                const double diff  = (double) v_t[j] - pred;
                const double ddiff = (double) dv_t[j] - dpred;
                const double del   = diff * bt;
                const double ddel  = ddiff * bt + diff * dbt;

                double dyj = 0.0;
                for (int64_t i = 0; i < S_v; ++i) {
                    const double mc  = M[ro + i] + del * (double) k_t[i];
                    const double dmc = dM[ro + i] + ddel * (double) k_t[i] + del * (double) dk_t[i];
                    M[ro + i]  = mc;
                    dM[ro + i] = dmc;
                    dyj += dmc * (double) q_t[i] + mc * (double) dq_t[i];
                }
                y_t[j] = scale * dyj;
            }
        }
    }
}

} // namespace ref_cpu

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL: " msg "\n", ##__VA_ARGS__);              \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CUDA_CHECK(expr)                                                         \
    do {                                                                         \
        cudaError_t _e = (expr);                                                 \
        if (_e != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,    \
                         cudaGetErrorString(_e));                                \
            std::exit(2);                                                        \
        }                                                                        \
    } while (0)

template <typename T>
static T * dev_alloc_copy(const std::vector<T> & h) {
    T * d = nullptr;
    if (h.empty()) return nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static std::vector<T> dev_copy_back(const T * d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static double rel_l2(const std::vector<float> & a, const std::vector<float> & b) {
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        e2 += d * d;
        r2 += (double) b[i] * (double) b[i];
    }
    return std::sqrt(e2 / std::max(r2, 1e-30));
}

static void test_kill_switches() {
    std::printf("[test] kill switches (AMP_TAPE_OPS_GPU)\n");
    unsetenv("AMP_TAPE_OPS_GPU");
    CHECK(amp_tape_ops::amp_tape_ops_gpu_mask() == amp_tape_ops::AMP_TAPE_OPS_GPU_ALL,
          "unset env defaults to ALL");

    setenv("AMP_TAPE_OPS_GPU", "0", 1);
    CHECK(amp_tape_ops::amp_tape_ops_gpu_mask() == 0u, "env=0 disables all");
    auto st = amp_tape_ops::amp_ssm_conv_bwd_cuda(nullptr, nullptr, 4, 7, 1, 4, 1, nullptr, 0);
    CHECK(st == amp_tape_ops::AMP_TAPE_OPS_DISABLED, "ssm disabled when mask=0");
    st = amp_tape_ops::amp_gdn_bwd_cuda(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        4, 1, 1, 1, 4, 1, 1, 1, 1,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        16, nullptr, 0, 0);
    CHECK(st == amp_tape_ops::AMP_TAPE_OPS_DISABLED, "gdn disabled when mask=0");

    setenv("AMP_TAPE_OPS_GPU", "1", 1);
    st = amp_tape_ops::amp_ssm_conv_bwd_cuda(nullptr, nullptr, 4, 7, 1, 4, 1, nullptr, 0);
    CHECK(st == amp_tape_ops::AMP_TAPE_OPS_DISABLED, "ssm disabled when mask=1");

    setenv("AMP_TAPE_OPS_GPU", "0x2", 1);
    st = amp_tape_ops::amp_gdn_bwd_cuda(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        4, 1, 1, 1, 4, 1, 1, 1, 1,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        16, nullptr, 0, 0);
    CHECK(st == amp_tape_ops::AMP_TAPE_OPS_DISABLED, "gdn disabled when mask=0x2");

    unsetenv("AMP_TAPE_OPS_GPU");
}

static void test_ssm_conv() {
    std::printf("[test] SSM_CONV backward (CPU parity + adjoint)\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct Case { int64_t nc, nr, n_t, n_s; const char * label; };
    const Case cases[] = {
        { 4, 17,   11, 2, "nc4_odd_nr" },
        { 4, 1024, 64, 3, "nc4_large" },
        { 3, 257,  19, 2, "nc3_gen" },
        { 7, 300,  31, 1, "nc7_gen" },
        { 1, 128,  16, 2, "nc1_gen" },
        { 4, 64,    1, 2, "nc4_t1" },
    };

    for (const auto & tc : cases) {
        const int64_t ncs = tc.nc - 1 + tc.n_t;
        std::vector<float> go((size_t) (tc.nr * tc.n_t * tc.n_s));
        std::vector<float> ck((size_t) (tc.nc * tc.nr));
        std::vector<float> vx((size_t) (ncs * tc.nr * tc.n_s));
        for (float & x : go) x = nd(rng);
        for (float & x : ck) x = nd(rng);
        for (float & x : vx) x = nd(rng);

        std::vector<float> gx_cpu(vx.size(), 0.0f), gx_gpu(vx.size(), 0.0f);
        CHECK(ref_cpu::ssm_conv_bwd_cpu(go.data(), ck.data(), tc.nc, ncs, tc.nr, tc.n_t, tc.n_s, gx_cpu.data()),
              "cpu ssm %s", tc.label);

        float * d_go = dev_alloc_copy(go);
        float * d_ck = dev_alloc_copy(ck);
        float * d_gx = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gx, vx.size() * sizeof(float)));

        auto st = amp_tape_ops::amp_ssm_conv_bwd_cuda(
            d_go, d_ck, tc.nc, ncs, tc.nr, tc.n_t, tc.n_s, d_gx, 0);
        CHECK(st == amp_tape_ops::AMP_TAPE_OPS_OK, "gpu ssm %s status=%s", tc.label, amp_tape_ops::amp_tape_ops_status_str(st));
        CUDA_CHECK(cudaDeviceSynchronize());
        gx_gpu = dev_copy_back(d_gx, vx.size());

        const double rl2 = rel_l2(gx_gpu, gx_cpu);

        // Adjoint test: <g_out, J*vx> == <J^T g_out, vx>
        std::vector<double> vx_d(vx.begin(), vx.end());
        std::vector<double> jv(go.size(), 0.0);
        ref_cpu::ssm_conv_fwd_f64(vx_d.data(), ck.data(), tc.nc, ncs, tc.nr, tc.n_t, tc.n_s, jv.data());
        double lhs = 0.0, rhs = 0.0;
        for (size_t i = 0; i < go.size(); ++i) lhs += (double) go[i] * jv[i];
        for (size_t i = 0; i < vx.size(); ++i) rhs += (double) gx_gpu[i] * (double) vx[i];
        const double adj = std::fabs(lhs - rhs) / std::max({ std::fabs(lhs), std::fabs(rhs), 1e-12 });

        std::printf("  %-14s rel_l2=%.3e adj=%.3e\n", tc.label, rl2, adj);
        CHECK(rl2 <= 1e-4, "ssm %s rel_l2=%.3e > 1e-4", tc.label, rl2);
        CHECK(adj <= 1e-4, "ssm %s adj=%.3e > 1e-4", tc.label, adj);

        cudaFree(d_go); cudaFree(d_ck); cudaFree(d_gx);
    }
}

struct GdnCase {
    int64_t S_v, H, H_q, H_k, T, B, B_q, B_k, G_d;
    bool use_state_init;
    bool use_gstate_out;
    bool run_adjoint;
    const char * label;
};

static void run_gdn_case(const GdnCase & tc, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const size_t q_nel = (size_t) tc.S_v * tc.H_q * tc.T * tc.B_q;
    const size_t k_nel = (size_t) tc.S_v * tc.H_k * tc.T * tc.B_k;
    const size_t v_nel = (size_t) tc.S_v * tc.H   * tc.T * tc.B;
    const size_t g_nel = (size_t) tc.G_d * tc.H   * tc.T * tc.B;
    const size_t b_nel = (size_t) tc.H   * tc.T   * tc.B;
    const size_t s_nel = (size_t) tc.S_v * tc.S_v * tc.H * tc.B;

    std::vector<float> q(q_nel), k(k_nel), v(v_nel), g(g_nel), beta(b_nel), s0(s_nel), dy(v_nel);
    for (float & x : q)    x = nd(rng);
    for (float & x : k)    x = nd(rng) * (1.0f / std::sqrt((float) tc.S_v));
    for (float & x : v)    x = nd(rng);
    for (float & x : g)    x = -0.05f - std::fabs(nd(rng)) * 0.5f;
    for (float & x : beta) x = 0.2f + 0.6f * (1.0f / (1.0f + std::exp(-nd(rng))));
    for (float & x : s0)   x = 0.1f * nd(rng);
    for (float & x : dy)   x = nd(rng);

    // CPU reference
    std::vector<float> gq_cpu(q_nel), gk_cpu(k_nel), gv_cpu(v_nel), gg_cpu(g_nel), gb_cpu(b_nel), gs_cpu(s_nel);
    const bool cpu_ok = ref_cpu::gdn_bwd_cpu(
        q.data(), k.data(), v.data(), g.data(), beta.data(),
        tc.use_state_init ? s0.data() : nullptr,
        dy.data(),
        tc.S_v, tc.H, tc.H_q, tc.H_k, tc.T, tc.B, tc.B_q, tc.B_k, tc.G_d,
        gq_cpu.data(), gk_cpu.data(), gv_cpu.data(), gg_cpu.data(), gb_cpu.data(),
        tc.use_gstate_out ? gs_cpu.data() : nullptr);
    CHECK(cpu_ok, "cpu gdn %s", tc.label);

    float * d_q  = dev_alloc_copy(q);
    float * d_k  = dev_alloc_copy(k);
    float * d_v  = dev_alloc_copy(v);
    float * d_g  = dev_alloc_copy(g);
    float * d_b  = dev_alloc_copy(beta);
    float * d_s0 = tc.use_state_init ? dev_alloc_copy(s0) : nullptr;
    float * d_dy = dev_alloc_copy(dy);

    float * d_gq = nullptr, * d_gk = nullptr, * d_gv = nullptr, * d_gg = nullptr, * d_gb = nullptr, * d_gs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gq, q_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gk, k_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gv, v_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gg, g_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, b_nel * sizeof(float)));
    if (tc.use_gstate_out) CUDA_CHECK(cudaMalloc(&d_gs, s_nel * sizeof(float)));

    auto run_stride = [&](int stride,
                          std::vector<float> & oq, std::vector<float> & ok,
                          std::vector<float> & ov, std::vector<float> & og,
                          std::vector<float> & ob, std::vector<float> & os) {
        size_t ws_bytes = 0;
        CHECK(amp_tape_ops::amp_gdn_bwd_workspace_bytes(
                  tc.S_v, tc.H, tc.H_q, tc.H_k, tc.T, tc.B, tc.B_q, tc.B_k, tc.G_d, stride, &ws_bytes),
              "ws bytes %s C=%d", tc.label, stride);
        void * d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        // Poison outputs first so we verify complete overwrite.
        CUDA_CHECK(cudaMemset(d_gq, 0x7f, q_nel * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gk, 0x7f, k_nel * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gv, 0x7f, v_nel * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gg, 0x7f, g_nel * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gb, 0x7f, b_nel * sizeof(float)));
        if (tc.use_gstate_out) CUDA_CHECK(cudaMemset(d_gs, 0x7f, s_nel * sizeof(float)));

        auto st = amp_tape_ops::amp_gdn_bwd_cuda(
            d_q, d_k, d_v, d_g, d_b, d_s0, d_dy,
            tc.S_v, tc.H, tc.H_q, tc.H_k, tc.T, tc.B, tc.B_q, tc.B_k, tc.G_d,
            d_gq, d_gk, d_gv, d_gg, d_gb, d_gs,
            stride, d_ws, ws_bytes, 0);
        CHECK(st == amp_tape_ops::AMP_TAPE_OPS_OK, "gpu gdn %s C=%d status=%s",
              tc.label, stride, amp_tape_ops::amp_tape_ops_status_str(st));
        CUDA_CHECK(cudaDeviceSynchronize());
        oq = dev_copy_back(d_gq, q_nel);
        ok = dev_copy_back(d_gk, k_nel);
        ov = dev_copy_back(d_gv, v_nel);
        og = dev_copy_back(d_gg, g_nel);
        ob = dev_copy_back(d_gb, b_nel);
        if (tc.use_gstate_out) os = dev_copy_back(d_gs, s_nel);
        cudaFree(d_ws);
    };

    std::vector<float> oq1, ok1, ov1, og1, ob1, os1;
    std::vector<float> oq16, ok16, ov16, og16, ob16, os16;
    run_stride(1,  oq1,  ok1,  ov1,  og1,  ob1,  os1);
    run_stride(16, oq16, ok16, ov16, og16, ob16, os16);

    // Exact memcmp equality between C=1 and C=16!
    CHECK(std::memcmp(oq1.data(), oq16.data(), q_nel * sizeof(float)) == 0, "C=1 vs C=16 memcmp gq %s", tc.label);
    CHECK(std::memcmp(ok1.data(), ok16.data(), k_nel * sizeof(float)) == 0, "C=1 vs C=16 memcmp gk %s", tc.label);
    CHECK(std::memcmp(ov1.data(), ov16.data(), v_nel * sizeof(float)) == 0, "C=1 vs C=16 memcmp gv %s", tc.label);
    CHECK(std::memcmp(og1.data(), og16.data(), g_nel * sizeof(float)) == 0, "C=1 vs C=16 memcmp gg %s", tc.label);
    CHECK(std::memcmp(ob1.data(), ob16.data(), b_nel * sizeof(float)) == 0, "C=1 vs C=16 memcmp gb %s", tc.label);
    if (tc.use_gstate_out) {
        CHECK(std::memcmp(os1.data(), os16.data(), s_nel * sizeof(float)) == 0, "C=1 vs C=16 memcmp gs %s", tc.label);
    }

    const double eq = rel_l2(oq16, gq_cpu);
    const double ek = rel_l2(ok16, gk_cpu);
    const double ev = rel_l2(ov16, gv_cpu);
    const double eg = rel_l2(og16, gg_cpu);
    const double eb = rel_l2(ob16, gb_cpu);
    const double es = tc.use_gstate_out ? rel_l2(os16, gs_cpu) : 0.0;

    double adj = 0.0;
    if (tc.run_adjoint) {
        std::vector<float> dq(q_nel), dk(k_nel), dv(v_nel), dg(g_nel), db(b_nel), ds(s_nel);
        for (float & x : dq) x = nd(rng);
        for (float & x : dk) x = nd(rng);
        for (float & x : dv) x = nd(rng);
        for (float & x : dg) x = nd(rng) * 0.25f;
        for (float & x : db) x = nd(rng) * 0.25f;
        for (float & x : ds) x = nd(rng) * 0.25f;

        std::vector<double> jv;
        ref_cpu::gdn_jvp_f64(
            q.data(), k.data(), v.data(), g.data(), beta.data(),
            tc.use_state_init ? s0.data() : nullptr,
            dq.data(), dk.data(), dv.data(), dg.data(), db.data(),
            (tc.use_state_init && tc.use_gstate_out) ? ds.data() : nullptr,
            tc.S_v, tc.H, tc.H_q, tc.H_k, tc.T, tc.B, tc.B_q, tc.B_k, tc.G_d, jv);

        double lhs = 0.0, rhs = 0.0;
        for (size_t i = 0; i < v_nel; ++i) lhs += (double) dy[i] * jv[i];
        for (size_t i = 0; i < q_nel; ++i) rhs += (double) oq16[i] * (double) dq[i];
        for (size_t i = 0; i < k_nel; ++i) rhs += (double) ok16[i] * (double) dk[i];
        for (size_t i = 0; i < v_nel; ++i) rhs += (double) ov16[i] * (double) dv[i];
        for (size_t i = 0; i < g_nel; ++i) rhs += (double) og16[i] * (double) dg[i];
        for (size_t i = 0; i < b_nel; ++i) rhs += (double) ob16[i] * (double) db[i];
        if (tc.use_state_init && tc.use_gstate_out) {
            for (size_t i = 0; i < s_nel; ++i) rhs += (double) os16[i] * (double) ds[i];
        }
        adj = std::fabs(lhs - rhs) / std::max({ std::fabs(lhs), std::fabs(rhs), 1e-12 });
    }

    std::printf("  %-26s q=%.2e k=%.2e v=%.2e g=%.2e b=%.2e s=%.2e adj=%.2e C1==C16\n",
                tc.label, eq, ek, ev, eg, eb, es, adj);
    CHECK(eq <= 1e-4 && ek <= 1e-4 && ev <= 1e-4 && eg <= 1e-4 && eb <= 1e-4 && es <= 1e-4,
          "gdn %s rel_l2 exceeded 1e-4", tc.label);
    if (tc.run_adjoint) {
        CHECK(adj <= 1e-4, "gdn %s adj=%.3e > 1e-4", tc.label, adj);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_b);
    if (d_s0) cudaFree(d_s0);
    cudaFree(d_dy);
    cudaFree(d_gq); cudaFree(d_gk); cudaFree(d_gv); cudaFree(d_gg); cudaFree(d_gb);
    if (d_gs) cudaFree(d_gs);
}

static void test_gdn() {
    std::printf("[test] GDN backward (CPU parity, adjoint, C=1 vs C=16 memcmp)\n");
    const GdnCase cases[] = {
        // S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, s0, gs, adj, label
        {   6, 4, 2, 2,  5, 1, 1, 1,   1, true,  true,  true,  "sv6_scalar_gqa" },
        {   6, 2, 2, 2,  4, 2, 2, 2,   6, true,  true,  true,  "sv6_kda_b2" },
        {   4, 4, 2, 1, 19, 2, 1, 2,   1, true,  true,  true,  "sv4_hq_ne_hk_bcast" },
        {  32, 4, 2, 2, 33, 1, 1, 1,  32, false, true,  true,  "sv32_kda_null_s0" },
        {  64, 4, 2, 1, 37, 2, 1, 2,   1, true,  true,  true,  "sv64_scalar_gqa_t37" },
        { 128, 4, 2, 2, 35, 1, 1, 1,   1, true,  true,  true,  "sv128_scalar_smem_t35" },
        { 128, 2, 2, 2, 33, 1, 1, 1, 128, true,  true,  true,  "sv128_kda_smem_t33" },
        { 128, 2, 2, 2,  1, 1, 1, 1,   1, true,  false, true,  "sv128_t1_nogs" },
        { 128, 2, 2, 2, 16, 1, 1, 1,   1, true,  true,  true,  "sv128_t16_exact_ckpt" },
        { 160, 1, 1, 1, 19, 1, 1, 1,   1, true,  true,  true,  "sv160_global_fallback" },
        { 192, 1, 1, 1, 18, 1, 1, 1, 192, true,  true,  true,  "sv192_kda_global_fb" },
        { 128, 4, 2, 2, 65, 1, 1, 1,   1, true,  true,  false, "sv128_t65_multickpt" },
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        run_gdn_case(cases[i], (uint32_t) (1000 + i));
    }

    // Also test owned-workspace path (workspace == nullptr) and clamp-edge g values.
    {
        const int64_t S_v = 128, H = 2, T = 20, B = 1, G_d = 1;
        std::vector<float> q((size_t) (S_v * H * T * B), 0.1f);
        std::vector<float> k((size_t) (S_v * H * T * B), 0.05f);
        std::vector<float> v((size_t) (S_v * H * T * B), 0.2f);
        std::vector<float> g((size_t) (G_d * H * T * B), -80.0f); // below -60 clamp
        std::vector<float> beta((size_t) (H * T * B), 0.5f);
        std::vector<float> dy((size_t) (S_v * H * T * B), 0.3f);
        g[0] = 25.0f; // above +20 clamp

        std::vector<float> gq_c(q.size()), gk_c(k.size()), gv_c(v.size()), gg_c(g.size()), gb_c(beta.size());
        CHECK(ref_cpu::gdn_bwd_cpu(
                  q.data(), k.data(), v.data(), g.data(), beta.data(), nullptr, dy.data(),
                  S_v, H, H, H, T, B, B, B, G_d,
                  gq_c.data(), gk_c.data(), gv_c.data(), gg_c.data(), gb_c.data(), nullptr),
              "cpu clamp edge");

        float * dq = dev_alloc_copy(q), * dk = dev_alloc_copy(k), * dv = dev_alloc_copy(v);
        float * dg = dev_alloc_copy(g), * db = dev_alloc_copy(beta), * ddy = dev_alloc_copy(dy);
        float * ogq = nullptr, * ogk = nullptr, * ogv = nullptr, * ogg = nullptr, * ogb = nullptr;
        CUDA_CHECK(cudaMalloc(&ogq, q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ogk, k.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ogv, v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ogg, g.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ogb, beta.size() * sizeof(float)));

        auto st = amp_tape_ops::amp_gdn_bwd_cuda(
            dq, dk, dv, dg, db, nullptr, ddy,
            S_v, H, H, H, T, B, B, B, G_d,
            ogq, ogk, ogv, ogg, ogb, nullptr,
            0, nullptr, 0, 0);
        CHECK(st == amp_tape_ops::AMP_TAPE_OPS_OK, "gpu clamp/auto-ws status=%s",
              amp_tape_ops::amp_tape_ops_status_str(st));
        const auto hq = dev_copy_back(ogq, q.size());
        const auto hk = dev_copy_back(ogk, k.size());
        const auto hv = dev_copy_back(ogv, v.size());
        const auto hg = dev_copy_back(ogg, g.size());
        const auto hb = dev_copy_back(ogb, beta.size());
        CHECK(rel_l2(hq, gq_c) <= 1e-4 && rel_l2(hk, gk_c) <= 1e-4 && rel_l2(hv, gv_c) <= 1e-4 &&
              rel_l2(hg, gg_c) <= 1e-4 && rel_l2(hb, gb_c) <= 1e-4,
              "clamp edge rel_l2 mismatch (q=%.2e k=%.2e v=%.2e g=%.2e b=%.2e)",
              rel_l2(hq, gq_c), rel_l2(hk, gk_c), rel_l2(hv, gv_c), rel_l2(hg, gg_c), rel_l2(hb, gb_c));
        std::printf("  %-26s q=%.2e k=%.2e v=%.2e g=%.2e b=%.2e (auto ws + clamp)\n",
                    "sv128_clamp_auto_ws",
                    rel_l2(hq, gq_c), rel_l2(hk, gk_c), rel_l2(hv, gv_c), rel_l2(hg, gg_c), rel_l2(hb, gb_c));

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db); cudaFree(ddy);
        cudaFree(ogq); cudaFree(ogk); cudaFree(ogv); cudaFree(ogg); cudaFree(ogb);
    }
}

static void bench_realistic() {
    std::printf("[bench] realistic single-sequence timing (S_v=128, H=32, T=256, B=1)\n");
    const int64_t S_v = 128, H = 32, T = 256, B = 1, G_d = 1;
    const size_t v_nel = (size_t) S_v * H * T * B;
    const size_t g_nel = (size_t) G_d * H * T * B;
    const size_t b_nel = (size_t) H * T * B;

    std::vector<float> q(v_nel, 0.05f), k(v_nel, 0.05f), v(v_nel, 0.1f), g(g_nel, -0.1f), beta(b_nel, 0.5f), dy(v_nel, 0.1f);
    float * dq = dev_alloc_copy(q), * dk = dev_alloc_copy(k), * dv = dev_alloc_copy(v);
    float * dg = dev_alloc_copy(g), * db = dev_alloc_copy(beta), * ddy = dev_alloc_copy(dy);
    float * ogq = nullptr, * ogk = nullptr, * ogv = nullptr, * ogg = nullptr, * ogb = nullptr;
    CUDA_CHECK(cudaMalloc(&ogq, v_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ogk, v_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ogv, v_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ogg, g_nel * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ogb, b_nel * sizeof(float)));

    for (int stride : { 1, 16 }) {
        size_t ws_bytes = 0;
        CHECK(amp_tape_ops::amp_gdn_bwd_workspace_bytes(S_v, H, H, H, T, B, B, B, G_d, stride, &ws_bytes), "bench ws");
        void * d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        // warmup
        auto st = amp_tape_ops::amp_gdn_bwd_cuda(
            dq, dk, dv, dg, db, nullptr, ddy, S_v, H, H, H, T, B, B, B, G_d,
            ogq, ogk, ogv, ogg, ogb, nullptr, stride, d_ws, ws_bytes, 0);
        CHECK(st == amp_tape_ops::AMP_TAPE_OPS_OK, "bench gdn warmup");
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        const int iters = 5;
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) {
            amp_tape_ops::amp_gdn_bwd_cuda(
                dq, dk, dv, dg, db, nullptr, ddy, S_v, H, H, H, T, B, B, B, G_d,
                ogq, ogk, ogv, ogg, ogb, nullptr, stride, d_ws, ws_bytes, 0);
        }
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("  GDN C=%-2d ws=%.1f MiB: %.3f ms/call\n", stride, (double) ws_bytes / (1024.0 * 1024.0), ms / iters);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_ws);
    }

    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db); cudaFree(ddy);
    cudaFree(ogq); cudaFree(ogk); cudaFree(ogv); cudaFree(ogg); cudaFree(ogb);

    // SSM_CONV realistic benchmark: nc=4, nr=8192, n_t=256, n_s=1
    const int64_t nc = 4, nr = 8192, n_t = 256, n_s = 1, ncs = nc - 1 + n_t;
    std::vector<float> go((size_t) (nr * n_t * n_s), 0.1f), ck((size_t) (nc * nr), 0.25f);
    float * dgo = dev_alloc_copy(go), * dck = dev_alloc_copy(ck), * dgx = nullptr;
    CUDA_CHECK(cudaMalloc(&dgx, (size_t) (ncs * nr * n_s) * sizeof(float)));
    amp_tape_ops::amp_ssm_conv_bwd_cuda(dgo, dck, nc, ncs, nr, n_t, n_s, dgx, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 20; ++i) {
        amp_tape_ops::amp_ssm_conv_bwd_cuda(dgo, dck, nc, ncs, nr, n_t, n_s, dgx, 0);
    }
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("  SSM_CONV nc=4 nr=8192 T=256: %.3f ms/call\n", ms / 20.0f);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dgo); cudaFree(dck); cudaFree(dgx);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs, optin_smem=%zu B)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (size_t) prop.sharedMemPerBlockOptin);

    test_kill_switches();
    test_ssm_conv();
    test_gdn();
    bench_realistic();

    if (g_failures == 0) {
        std::printf("ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
    return 1;
}
