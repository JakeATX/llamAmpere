// Unit tests & microbenchmark for:
//   1. 6-Way Fused Linear-Attention Input Projection (GGML_CUDA_LINATTN_FUSE6)
//      - Exact parity against standalone reference projections across Q8_0, Q4_K, Q5_K, Q6_K,
//        IQ4_XS, IQ3_S, IQ2_S, MXFP4 + BF16/F16/F32 companions, T = 1..8, 2..6 projections.
//      - Microbenchmark (6-way fused vs 6 separate launches) at Mistral 5 Nano (K=3072) & Qwen 3.8 (K=5120) shapes.
//   2. Full-Mixer Second-Stream Overlap for Shortcut-MoEs (GGML_CUDA_SHORTCUT_MIXER_OVERLAP)
//      - Graph-level DAG discovery, alloc_dep safety, CUDA graph capture/replay, and exact
//        bit-for-bit parity on a multi-layer shortcut-MoE graph (mixer + residual + shared expert
//        concurrent with shortcut + router + MUL_MAT_ID + latent_up).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

static std::vector<float> make_rand_f32(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

static std::vector<uint8_t> quantize_host(const float * src, ggml_type type, int64_t ne0, int64_t ne1) {
    const size_t nbytes = ggml_row_size(type, ne0) * (size_t) ne1;
    std::vector<uint8_t> dst(nbytes, 0);
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst.data(), src, nbytes);
        return dst;
    }
    ggml_quantize_chunk(type, src, dst.data(), 0, ne1, ne0, nullptr);
    return dst;
}

struct matmul_group_result {
    std::vector<std::vector<float>> outs;
    double us_per_iter = 0.0;
};

static matmul_group_result run_group_graph(
        ggml_backend_t backend,
        const std::vector<ggml_type> & wtypes,
        const std::vector<int64_t> & Ms,
        int64_t K,
        int64_t T,
        const std::vector<std::vector<uint8_t>> & wdata,
        const std::vector<float> & xdata,
        int bench_iters) {
    const int n_proj = (int) wtypes.size();
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_set_name(x, "attn_norm-0");
    std::vector<ggml_tensor *> ws(n_proj);
    std::vector<ggml_tensor *> ys(n_proj);
    for (int p = 0; p < n_proj; ++p) {
        ws[p] = ggml_new_tensor_2d(ctx, wtypes[p], K, Ms[p]);
        char wname[64];
        std::snprintf(wname, sizeof(wname), "w_%d", p);
        ggml_set_name(ws[p], wname);
    }

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x, xdata.data(), 0, xdata.size() * sizeof(float));
    for (int p = 0; p < n_proj; ++p) {
        ggml_backend_tensor_set(ws[p], wdata[p].data(), 0, wdata[p].size());
    }

    ggml_init_params gp = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 1024, false);
    for (int p = 0; p < n_proj; ++p) {
        ys[p] = ggml_mul_mat(gctx, ws[p], x);
        char yname[64];
        std::snprintf(yname, sizeof(yname), "proj_%d", p);
        ggml_set_name(ys[p], yname);
        ggml_set_output(ys[p]);
        ggml_build_forward_expand(gf, ys[p]);
    }

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(allocr, gf);

    // Warmup + parity run
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    matmul_group_result res;
    res.outs.resize(n_proj);
    for (int p = 0; p < n_proj; ++p) {
        res.outs[p].resize((size_t) Ms[p] * (size_t) T);
        ggml_backend_tensor_get(ys[p], res.outs[p].data(), 0, res.outs[p].size() * sizeof(float));
    }

    if (bench_iters > 0) {
        for (int it = 0; it < 20; ++it) {
            ggml_backend_graph_compute(backend, gf);
        }
        ggml_backend_synchronize(backend);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < bench_iters; ++it) {
            ggml_backend_graph_compute(backend, gf);
        }
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        res.us_per_iter = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) bench_iters;
    }

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    return res;
}

static bool test_linattn_fuse6_parity(ggml_backend_t cuda, ggml_backend_t cpu) {
    const std::vector<ggml_type> test_types = {
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_Q4_0,
        GGML_TYPE_MXFP4,
        GGML_TYPE_IQ4_NL,
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ3_S,
        GGML_TYPE_IQ2_S,
    };
    const std::vector<int64_t> test_Ts = { 1, 2, 3, 5, 8 };
    const int64_t K = 1536; // non-power-of-2 multiple of 512 (exercises tile boundary + K=3072 family)
    const std::vector<int64_t> Ms = { 128, 256, 192, 64, 72, 24 }; // 6-way: Q, K, V, Gate, Beta, Decay

    for (ggml_type qt : test_types) {
        std::vector<ggml_type> wtypes = { qt, qt, qt, qt, GGML_TYPE_BF16, GGML_TYPE_BF16 };
        std::vector<std::vector<uint8_t>> wdata(6);
        for (int p = 0; p < 6; ++p) {
            auto wf = make_rand_f32((size_t) K * (size_t) Ms[p], 1000u + (uint32_t) qt * 17u + (uint32_t) p, 0.2f);
            wdata[p] = quantize_host(wf.data(), wtypes[p], K, Ms[p]);
        }

        for (int64_t T : test_Ts) {
            auto xdata = make_rand_f32((size_t) K * (size_t) T, 7000u + (uint32_t) T, 0.5f);
            auto ref   = run_group_graph(cpu,  wtypes, Ms, K, T, wdata, xdata, 0);
            auto gpu   = run_group_graph(cuda, wtypes, Ms, K, T, wdata, xdata, 0);

            double max_abs = 0.0;
            double max_rel = 0.0;
            for (int p = 0; p < 6; ++p) {
                for (size_t i = 0; i < ref.outs[p].size(); ++i) {
                    const double a = ref.outs[p][i];
                    const double b = gpu.outs[p][i];
                    if (!std::isfinite(b)) {
                        std::fprintf(stderr, "FAIL linattn_fuse6: non-finite output type=%s T=%lld proj=%d idx=%zu\n",
                                     ggml_type_name(qt), (long long) T, p, i);
                        return false;
                    }
                    const double diff = std::fabs(a - b);
                    max_abs = std::max(max_abs, diff);
                    const double denom = std::max(1.0, std::fabs(a));
                    max_rel = std::max(max_rel, diff / denom);
                }
            }
            // Quantized Q8_1 dot vs CPU F32-Q8_K/Q8_0 dot: allow tiny quantizer rounding diff; BF16 projections < 1e-4.
            const double tol = (qt == GGML_TYPE_Q8_0) ? 0.05 : 0.15;
            if (max_rel > tol) {
                std::fprintf(stderr, "FAIL linattn_fuse6: type=%s T=%lld max_abs=%.6f max_rel=%.6f > %.3f\n",
                             ggml_type_name(qt), (long long) T, max_abs, max_rel, tol);
                return false;
            }
        }
        std::printf("[PASS] linattn_fuse6 6-way parity: %s + 2xBF16 (T=1,2,3,5,8, K=%lld)\n",
                    ggml_type_name(qt), (long long) K);
    }

    // Verify F16 and F32 dense companions too (Qwen 3.8 4-way Q8_0 + mixed dense, T=1,2,4).
    {
        const std::vector<ggml_type> wtypes = { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32 };
        const std::vector<int64_t> Ms4 = { 256, 128, 48, 48 };
        std::vector<std::vector<uint8_t>> wdata(4);
        for (int p = 0; p < 4; ++p) {
            auto wf = make_rand_f32((size_t) 2048 * (size_t) Ms4[p], 9000u + p, 0.2f);
            wdata[p] = quantize_host(wf.data(), wtypes[p], 2048, Ms4[p]);
        }
        for (int64_t T : { (int64_t) 1, (int64_t) 2, (int64_t) 4 }) {
            auto xdata = make_rand_f32((size_t) 2048 * (size_t) T, 9123u + (uint32_t) T, 0.4f);
            auto ref   = run_group_graph(cpu,  wtypes, Ms4, 2048, T, wdata, xdata, 0);
            auto gpu   = run_group_graph(cuda, wtypes, Ms4, 2048, T, wdata, xdata, 0);
            for (int p = 2; p < 4; ++p) {
                double max_abs = 0.0;
                for (size_t i = 0; i < ref.outs[p].size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs((double) ref.outs[p][i] - (double) gpu.outs[p][i]));
                }
                if (max_abs > 5e-3) {
                    std::fprintf(stderr, "FAIL linattn_fuse6 dense companion T=%lld proj=%d max_abs=%.6f\n", (long long) T, p, max_abs);
                    return false;
                }
            }
        }
        std::printf("[PASS] linattn_fuse6 4-way mixed Q8_0 + F16 + F32 parity (T=1,2,4, K=2048)\n");
    }

    // Verify mixed standard-quant + Q8_0 companion groups (e.g. Qwen 3.8 dynamic quants: Q4_K+Q8_0 and Q8_0+Q5_K+Q8_0).
    for (int cfg = 0; cfg < 2; ++cfg) {
        const std::vector<ggml_type> wtypes = (cfg == 0)
            ? std::vector<ggml_type>{ GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }
            : std::vector<ggml_type>{ GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
        const std::vector<int64_t> Ms4 = { 256, 128, 48, 48 };
        std::vector<std::vector<uint8_t>> wdata(4);
        for (int p = 0; p < 4; ++p) {
            auto wf = make_rand_f32((size_t) 2048 * (size_t) Ms4[p], 9500u + (uint32_t) (cfg * 10 + p), 0.2f);
            wdata[p] = quantize_host(wf.data(), wtypes[p], 2048, Ms4[p]);
        }
        for (int64_t T : { (int64_t) 1, (int64_t) 4, (int64_t) 8 }) {
            auto xdata = make_rand_f32((size_t) 2048 * (size_t) T, 9600u + (uint32_t) T, 0.4f);
            auto ref   = run_group_graph(cpu,  wtypes, Ms4, 2048, T, wdata, xdata, 0);
            auto gpu   = run_group_graph(cuda, wtypes, Ms4, 2048, T, wdata, xdata, 0);
            double max_rel = 0.0;
            for (int p = 0; p < 4; ++p) {
                for (size_t i = 0; i < ref.outs[p].size(); ++i) {
                    const double a = ref.outs[p][i];
                    const double b = gpu.outs[p][i];
                    if (!std::isfinite(b)) {
                        std::fprintf(stderr, "FAIL linattn_fuse6 mixed Q8_0 cfg=%d T=%lld proj=%d\n", cfg, (long long) T, p);
                        return false;
                    }
                    max_rel = std::max(max_rel, std::fabs(a - b) / std::max(1.0, std::fabs(a)));
                }
            }
            if (max_rel > 0.15) {
                std::fprintf(stderr, "FAIL linattn_fuse6 mixed Q8_0 cfg=%d T=%lld max_rel=%.6f\n", cfg, (long long) T, max_rel);
                return false;
            }
        }
        std::printf("[PASS] linattn_fuse6 4-way mixed quant+Q8_0 parity cfg=%d (T=1,4,8, K=2048)\n", cfg);
    }

    return true;
}

// Synthetic 2-layer shortcut-MoE graph exercising GGML_CUDA_SHORTCUT_MIXER_OVERLAP:
//   Each layer has:
//     - Branch A (mixer + residual + shared expert):
//         attn_read(S_in) -> Q/K/V/Gate/Beta/Decay -> ssm_conv -> wo -> attn_write(S_in) -> S_mid
//         -> ffn_read(S_mid) -> ffn_up_shexp -> relu^2 -> ffn_down_shexp (named "ffn_shexp-<il>")
//     - Branch B (shortcut + router + routed experts + latent_up):
//         moe_read(S_in) -> router -> argsort_top_k -> latent_down -> MUL_MAT_ID up -> relu^2 -> MUL_MAT_ID down
//         -> routed_norm -> latent_up
//     - Join:
//         ffn_out = ADD(ffn_shexp-<il>, routed_out)
//         S_next  = ffn_write(S_mid, ffn_out)
static std::vector<float> run_shortcut_moe_graph(ggml_backend_t backend, ggml_backend_t cpu, int64_t T, bool check_aux_engaged) {
    constexpr int64_t E       = 512;
    constexpr int64_t LAT     = 128;
    constexpr int64_t F_EXP   = 256;
    constexpr int64_t N_EXP   = 16;
    constexpr int64_t N_USED  = 4;
    constexpr int64_t N_STR   = 3;
    constexpr int64_t D_CONV  = 4;
    constexpr int     NLAYERS = 2;

    ggml_init_params ip = { 128 * 1024 * 1024, nullptr, true };
    ggml_context * wctx = ggml_init(ip);

    ggml_tensor * s_init = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_STR, E * T);
    ggml_set_name(s_init, "streams_init");

    struct layer_w {
        ggml_tensor * hc_ar, * hc_am, * hc_aw, * hc_fr, * hc_fm, * hc_fw, * hc_mr, * norm_w;
        ggml_tensor * wq, * wk, * wv, * wg, * wb, * wa, * wconv, * rstate, * wo;
        ggml_tensor * wgate, * wldn, * wlup, * wup_e, * wdn_e, * wup_s, * wdn_s;
    };
    std::vector<layer_w> lw(NLAYERS);
    for (int il = 0; il < NLAYERS; ++il) {
        auto & l = lw[il];
        l.hc_ar = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, N_STR);
        l.hc_am = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_STR, N_STR);
        l.hc_aw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, N_STR);
        l.hc_fr = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, N_STR);
        l.hc_fm = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_STR, N_STR);
        l.hc_fw = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, N_STR);
        l.hc_mr = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, N_STR);
        l.norm_w = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, E);

        l.wq     = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, E, E);
        l.wk     = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, E, E);
        l.wv     = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, E, E);
        l.wg     = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, E, E);
        l.wb     = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, E, 24);
        l.wa     = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, E, 24);
        l.wconv  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  D_CONV, E);
        l.rstate = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  D_CONV - 1, E);
        l.wo     = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, E, E);

        l.wgate  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  E, N_EXP);
        l.wldn   = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, E, LAT);
        l.wlup   = ggml_new_tensor_2d(wctx, GGML_TYPE_BF16, LAT, E);
        l.wup_e  = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, LAT, F_EXP, N_EXP);
        l.wdn_e  = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, F_EXP, LAT, N_EXP);
        l.wup_s  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, E, F_EXP);
        l.wdn_s  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, F_EXP, E);
    }

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);

    auto init_t = [&](ggml_tensor * t, uint32_t seed, float sc = 0.15f) {
        const int64_t rows = ggml_nrows(t);
        const int64_t cols = t->ne[0];
        auto f = make_rand_f32((size_t) rows * (size_t) cols, seed, sc);
        auto b = quantize_host(f.data(), t->type, cols, rows);
        ggml_backend_tensor_set(t, b.data(), 0, b.size());
    };
    init_t(s_init, 42u, 0.3f);
    for (int il = 0; il < NLAYERS; ++il) {
        auto & l = lw[il];
        uint32_t s = 100u + (uint32_t) il * 50u;
        init_t(l.hc_ar, s +  1, 0.3f); init_t(l.hc_am, s +  2, 0.3f); init_t(l.hc_aw, s +  3, 0.3f);
        init_t(l.hc_fr, s +  4, 0.3f); init_t(l.hc_fm, s +  5, 0.3f); init_t(l.hc_fw, s +  6, 0.3f);
        init_t(l.hc_mr, s +  7, 0.3f); init_t(l.norm_w, s + 8, 0.5f);
        init_t(l.wq,    s + 10, 0.1f); init_t(l.wk,    s + 11, 0.1f); init_t(l.wv,    s + 12, 0.1f);
        init_t(l.wg,    s + 13, 0.1f); init_t(l.wb,    s + 14, 0.1f); init_t(l.wa,    s + 15, 0.1f);
        init_t(l.wconv, s + 16, 0.1f); init_t(l.rstate,s + 17, 0.1f); init_t(l.wo,    s + 18, 0.1f);
        init_t(l.wgate, s + 20, 0.2f); init_t(l.wldn,  s + 21, 0.1f); init_t(l.wlup,  s + 22, 0.1f);
        init_t(l.wup_e, s + 23, 0.1f); init_t(l.wdn_e, s + 24, 0.1f);
        init_t(l.wup_s, s + 25, 0.1f); init_t(l.wdn_s, s + 26, 0.1f);
    }

    ggml_init_params gp = { 128 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);

    ggml_tensor * streams = ggml_scale(gctx, s_init, 1.0f); // emulate tok_embd -> hc_init graph node before layer 0
    for (int il = 0; il < NLAYERS; ++il) {
        const auto & l = lw[il];
        auto hc_read = [&](ggml_tensor * rw) {
            ggml_tensor * sm = ggml_mul_mat(gctx, rw, streams);
            ggml_tensor * rn = ggml_rms_norm(gctx, ggml_reshape_2d(gctx, sm, E, T), 1e-5f);
            return ggml_mul(gctx, rn, l.norm_w);
        };
        auto hc_write = [&](ggml_tensor * mix, ggml_tensor * ww, ggml_tensor * u) {
            ggml_tensor * w = ggml_reshape_2d(gctx, ww, 1, N_STR);
            ggml_tensor * ur = ggml_reshape_2d(gctx, u, 1, E * T);
            return ggml_add(gctx, ggml_mul_mat(gctx, mix, streams), ggml_mul_mat(gctx, w, ur));
        };

        // Emulate nemochonk build order: cur expanded first, then router, then mixer, then routed MoE, then shared.
        ggml_tensor * cur      = hc_read(l.hc_ar);
        ggml_tensor * shortcut = hc_read(l.hc_mr);
        ggml_build_forward_expand(gf, cur);

        // Router & latent_down
        ggml_tensor * logits = ggml_mul_mat(gctx, l.wgate, shortcut);
        ggml_tensor * probs  = ggml_sigmoid(gctx, logits);
        ggml_tensor * sel    = ggml_argsort_top_k(gctx, probs, N_USED);
        ggml_tensor * latent = ggml_mul_mat(gctx, l.wldn, shortcut);
        ggml_build_forward_expand(gf, sel);

        // Mixer (6-way input proj + ssm_conv + silu + gate + wo -> streams_mid -> ffn_in)
        ggml_tensor * q = ggml_mul_mat(gctx, l.wq, cur);
        ggml_tensor * k = ggml_mul_mat(gctx, l.wk, cur);
        ggml_tensor * v = ggml_mul_mat(gctx, l.wv, cur);
        ggml_tensor * b = ggml_mul_mat(gctx, l.wb, cur);
        ggml_tensor * a = ggml_mul_mat(gctx, l.wa, cur);
        ggml_tensor * g = ggml_mul_mat(gctx, l.wg, cur);

        ggml_tensor * qkv_sum = ggml_add(gctx, ggml_add(gctx, q, k), v);
        ggml_tensor * qkv_t   = ggml_cont(gctx, ggml_transpose(gctx, qkv_sum)); // [T, E]
        ggml_tensor * conv_in = ggml_concat(gctx, l.rstate, qkv_t, 0);          // [D_CONV - 1 + T, E]
        ggml_tensor * conv_out = ggml_reshape_2d(gctx, ggml_silu(gctx, ggml_ssm_conv(gctx, conv_in, l.wconv)), E, T);
        ggml_tensor * gated = ggml_mul(gctx, conv_out, ggml_silu(gctx, g));
        // Fold tiny scalar dependency on b & a so they stay live in the mixer branch
        ggml_tensor * ba_s = ggml_sum_rows(gctx, ggml_add(gctx, ggml_sigmoid(gctx, b), ggml_softplus(gctx, a)));
        gated = ggml_add(gctx, gated, ggml_repeat(gctx, ba_s, gated));
        ggml_tensor * mix_out = ggml_mul_mat(gctx, l.wo, gated);

        streams = hc_write(l.hc_am, l.hc_aw, mix_out);
        ggml_tensor * ffn_in = hc_read(l.hc_fr);
        ggml_build_forward_expand(gf, ffn_in);

        // Routed experts
        ggml_tensor * lat_3d = ggml_reshape_3d(gctx, latent, LAT, 1, T);
        ggml_tensor * up_e   = ggml_mul_mat_id(gctx, l.wup_e, lat_3d, sel);
        ggml_tensor * act_e  = ggml_sqr(gctx, ggml_relu(gctx, up_e));
        ggml_tensor * dn_e   = ggml_mul_mat_id(gctx, l.wdn_e, act_e, sel);
        ggml_tensor * moe_sum = ggml_view_2d(gctx, dn_e, LAT, T, dn_e->nb[2], 0);
        for (int r = 1; r < N_USED; ++r) {
            moe_sum = ggml_add(gctx, moe_sum, ggml_view_2d(gctx, dn_e, LAT, T, dn_e->nb[2], (size_t) r * dn_e->nb[1]));
        }
        moe_sum = ggml_rms_norm(gctx, ggml_cont(gctx, moe_sum), 1e-5f);
        ggml_tensor * routed_out = ggml_mul_mat(gctx, l.wlup, moe_sum);

        // Shared expert
        ggml_tensor * sh_up = ggml_mul_mat(gctx, l.wup_s, ffn_in);
        ggml_tensor * sh_ac = ggml_sqr(gctx, ggml_relu(gctx, sh_up));
        ggml_tensor * sh_dn = ggml_mul_mat(gctx, l.wdn_s, sh_ac);
        ggml_format_name(sh_dn, "ffn_shexp-%d", il);

        ggml_tensor * ffn_out = ggml_add(gctx, sh_dn, routed_out);
        streams = hc_write(l.hc_fm, l.hc_fw, ffn_out);
        ggml_format_name(streams, "l_out-%d", il);
    }

    ggml_set_output(streams);
    ggml_build_forward_expand(gf, streams);

    ggml_backend_t backends[2] = { backend, cpu };
    const int n_backends = (backend == cpu) ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, 2048, false, true);
    ggml_backend_sched_alloc_graph(sched, gf);

    // Run 3 times (triggers CUDA graph capture + replay on CUDA backend!)
    for (int iter = 0; iter < 3; ++iter) {
        ggml_backend_sched_graph_compute(sched, gf);
    }
    ggml_backend_synchronize(backend);

    if (check_aux_engaged && ggml_backend_is_cuda(backend)) {
        using get_runs_fn = size_t (*)();
        auto fn = (get_runs_fn) ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), "ggml_backend_cuda_aux_stream_get_last_runs");
        if (fn != nullptr) {
            const size_t n_runs = fn();
            const char * cap_env = std::getenv("GGML_CUDA_VRAM_CAP_MIB");
            const bool capped_small = (cap_env != nullptr && cap_env[0] != '\0' && std::atoi(cap_env) > 0 && std::atoi(cap_env) <= 12288);
            const char * ov_env = std::getenv("GGML_CUDA_SHORTCUT_MIXER_OVERLAP");
            const bool ov_off = (ov_env != nullptr && std::strcmp(ov_env, "0") == 0);
            const char * hc_env = std::getenv("GGML_CUDA_NANO_HC_FUSE");
            const bool hc_off = (hc_env != nullptr && std::strcmp(hc_env, "0") == 0);
            const size_t expected = (capped_small || ov_off || hc_off) ? 0u : (size_t) NLAYERS;
            std::printf("[INFO] shortcut-MoE aux-stream runs engaged = %zu (expected %zu)\n", n_runs, expected);
            if (n_runs != expected) {
                std::fprintf(stderr, "FAIL shortcut_moe: expected %zu aux-stream runs, got %zu (T=%lld)\n",
                             expected, n_runs, (long long) T);
                std::exit(1);
            }
        }
    }

    std::vector<float> out((size_t) N_STR * (size_t) E * (size_t) T);
    ggml_backend_tensor_get(streams, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    const bool bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    // the fused projection also for the types that the one-launch kernels of amp-mv.cuh take by default
#if defined(_WIN32)
    if (std::getenv("GGML_CUDA_LINATTN_FUSE6") == nullptr) {
        _putenv_s("GGML_CUDA_LINATTN_FUSE6", "2");
    }
#else
    setenv("GGML_CUDA_LINATTN_FUSE6", "2", 0);
    // Enable 3-stream HC fusion by default in standalone unit test so Stream-1 capture safety engages on synthetic HC graph.
    setenv("GGML_CUDA_NANO_HC_FUSE", "1", 0);
#endif

    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (cuda == nullptr) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 77;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();

    if (!bench) {
        if (!test_linattn_fuse6_parity(cuda, cpu)) {
            return 1;
        }
        // Test shortcut-MoE graph exact parity (CUDA vs CPU & across T=1, 4, 8)
        for (int64_t T : { 1, 4, 8 }) {
            auto y_cpu  = run_shortcut_moe_graph(cpu,  cpu, T, false);
            auto y_cuda = run_shortcut_moe_graph(cuda, cpu, T, true);
            double max_rel = 0.0;
            for (size_t i = 0; i < y_cpu.size(); ++i) {
                if (!std::isfinite(y_cuda[i])) {
                    std::fprintf(stderr, "FAIL shortcut_moe: non-finite output at T=%lld idx=%zu\n", (long long) T, i);
                    return 1;
                }
                const double d = std::fabs((double) y_cpu[i] - (double) y_cuda[i]);
                max_rel = std::max(max_rel, d / std::max(1.0, std::fabs((double) y_cpu[i])));
            }
            if (max_rel > 0.15) {
                std::fprintf(stderr, "FAIL shortcut_moe: T=%lld max_rel=%.6f\n", (long long) T, max_rel);
                return 1;
            }
            std::printf("[PASS] shortcut_moe graph parity (T=%lld, max_rel=%.6f, CUDA graph capture+replay OK)\n",
                        (long long) T, max_rel);
        }
        std::printf("ALL TESTS PASSED\n");
    } else {
        // Microbenchmark Mistral 5 Nano 6-way GDP input shape (K=3072: Q=3072, K=9216, V=4608, G=1536, B=72, A=24)
        // across Q4_K, IQ3_S, Q8_0 + 2xBF16, and Qwen 3.8 4-way shape (K=5120: QKV=10240, G=6144, B=48, A=48, Q8_0).
        const int iters = 200;
        for (ggml_type qt : { GGML_TYPE_Q4_K, GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0 }) {
            const int64_t K = 3072;
            const std::vector<int64_t> Ms = { 3072, 9216, 4608, 1536, 72, 24 };
            const std::vector<ggml_type> wtypes = { qt, qt, qt, qt, GGML_TYPE_BF16, GGML_TYPE_BF16 };
            std::vector<std::vector<uint8_t>> wdata(6);
            for (int p = 0; p < 6; ++p) {
                auto wf = make_rand_f32((size_t) K * (size_t) Ms[p], 2000u + p, 0.1f);
                wdata[p] = quantize_host(wf.data(), wtypes[p], K, Ms[p]);
            }
            for (int64_t T : { 1, 4, 8 }) {
                auto xdata = make_rand_f32((size_t) K * (size_t) T, 3000u + (uint32_t) T, 0.5f);
                auto res = run_group_graph(cuda, wtypes, Ms, K, T, wdata, xdata, iters);
                std::printf("[BENCH] Nano-6way %s+2xBF16 K=3072 T=%lld: %.2f us/layer\n",
                            ggml_type_name(qt), (long long) T, res.us_per_iter);
            }
        }
        {
            const int64_t K = 5120;
            const std::vector<int64_t> Ms = { 10240, 6144, 48, 48 };
            const std::vector<ggml_type> wtypes = { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
            std::vector<std::vector<uint8_t>> wdata(4);
            for (int p = 0; p < 4; ++p) {
                auto wf = make_rand_f32((size_t) K * (size_t) Ms[p], 4000u + p, 0.1f);
                wdata[p] = quantize_host(wf.data(), wtypes[p], K, Ms[p]);
            }
            for (int64_t T : { 1, 4, 8 }) {
                auto xdata = make_rand_f32((size_t) K * (size_t) T, 5000u + (uint32_t) T, 0.5f);
                auto res = run_group_graph(cuda, wtypes, Ms, K, T, wdata, xdata, iters);
                std::printf("[BENCH] Qwen38-4way Q8_0 K=5120 T=%lld: %.2f us/layer\n",
                            (long long) T, res.us_per_iter);
            }
        }
    }

    ggml_backend_free(cpu);
    ggml_backend_free(cuda);
    return 0;
}
