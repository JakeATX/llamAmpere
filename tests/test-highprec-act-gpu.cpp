// GPU parity, accuracy (KLD + flip_p90), policy-isolation, and latency benchmark for
// residual-corrected 2-pass INT8 high-precision activations on AI8H and AI65NL.
//
// Modes:
//   --mode parity   : FP64 CPU reference parity across AI8H/AI65NL, RB=256/128, N=1..256,
//                     split-K, non-contiguous 3D src1, zero/subnormal/outlier inputs,
//                     grouped projections, and 2-run bit-exact determinism.
//   --mode policy   : verify HEAD/DENSE/LLAMA_DEFAULTS=legacy routing via rel_L2 accuracy.
//   --mode quality  : measure logit KLD, top-1, and flip_p90 vs exact FP64 W_deq*X on
//                     realistic skewed lm_head shapes (AI8H and AI65NL).
//   --mode bench    : steady_clock synchronized median latency benchmark on lm_head &
//                     dense GEMM shapes across decode/verify (N=1..16) and prefill (N=512..2048).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-defaults.h"
#include "ggml-ai8h-impl.h"
#include "ggml-ai65nl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        g_failures++; \
    } \
} while (0)

static ggml_backend_t init_cuda_backend() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        std::fprintf(stderr, "[FAIL] No CUDA backend/device available\n");
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    return ggml_backend_dev_init(dev, nullptr);
}

static void quantize_matrix(
        ggml_type type, const std::vector<float> & wf, int M, int K,
        std::vector<uint8_t> & W_out, std::vector<float> * W_deq_out) {
    const int nslabs = M / 16;
    if (type == GGML_TYPE_AI8H) {
        const size_t sb = ai8h_slab_nbytes(K);
        W_out.resize(sb * static_cast<size_t>(nslabs));
        if (W_deq_out) W_deq_out->resize(static_cast<size_t>(M) * K);
        for (int s = 0; s < nslabs; ++s) {
            ai8h_quantize_slab_f32(wf.data() + static_cast<size_t>(s) * 16 * K, K,
                                   W_out.data() + static_cast<size_t>(s) * sb);
            if (W_deq_out) {
                ai8h_dequantize_slab_f32(W_out.data() + static_cast<size_t>(s) * sb, K,
                                         W_deq_out->data() + static_cast<size_t>(s) * 16 * K);
            }
        }
    } else {
        const size_t sb = ai65nl_slab_bytes(K);
        W_out.resize(sb * static_cast<size_t>(nslabs));
        if (W_deq_out) W_deq_out->resize(static_cast<size_t>(M) * K);
        for (int s = 0; s < nslabs; ++s) {
            ai65nl_quantize_slab(wf.data() + static_cast<size_t>(s) * 16 * K, K,
                                 W_out.data() + static_cast<size_t>(s) * sb);
            if (W_deq_out) {
                ai65nl_dequantize_slab(W_out.data() + static_cast<size_t>(s) * sb,
                                       W_deq_out->data() + static_cast<size_t>(s) * 16 * K, K);
            }
        }
    }
}

static std::vector<double> cpu_ref_fp64(
        const std::vector<float> & W_deq, const std::vector<float> & X, int M, int K, int N) {
    std::vector<double> Y(static_cast<size_t>(N) * M, 0.0);
    for (int t = 0; t < N; ++t) {
        const float * xt = X.data() + static_cast<size_t>(t) * K;
        for (int m = 0; m < M; ++m) {
            const float * wm = W_deq.data() + static_cast<size_t>(m) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(wm[k]) * static_cast<double>(xt[k]);
            }
            Y[static_cast<size_t>(t) * M + m] = acc;
        }
    }
    return Y;
}

struct ErrStats {
    double rel_l2  = 0.0;
    double max_abs = 0.0;
    int    non_fin = 0;
};

static ErrStats compute_err(const std::vector<float> & got, const std::vector<double> & ref) {
    ErrStats s{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            s.non_fin++;
            continue;
        }
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        s.max_abs = std::max(s.max_abs, std::abs(d));
    }
    s.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

static std::vector<float> run_single_mm(
        ggml_backend_t cuda, ggml_type wtype, const char * wname,
        const std::vector<uint8_t> & W, const std::vector<float> & X,
        int M, int K, int N, bool non_contig_3d = false) {
    ggml_init_params ip{ 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph  * gf  = ggml_new_graph(ctx);

    ggml_tensor * tw = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_set_name(tw, wname);

    ggml_tensor * tx_raw = nullptr;
    ggml_tensor * tx     = nullptr;
    std::vector<float> X_padded;
    if (non_contig_3d && N >= 2) {
        const int ne11 = 2;
        const int ne12 = (N + 1) / 2;
        const int K_pad = K + 16; // non-contiguous stride along ne[1]
        X_padded.assign(static_cast<size_t>(ne11) * ne12 * K_pad, 0.0f);
        for (int t = 0; t < N; ++t) {
            std::memcpy(X_padded.data() + static_cast<size_t>(t) * K_pad,
                        X.data() + static_cast<size_t>(t) * K,
                        static_cast<size_t>(K) * sizeof(float));
        }
        tx_raw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K_pad, ne11, ne12);
        tx = ggml_view_3d(ctx, tx_raw, K, ne11, ne12,
                          static_cast<size_t>(K_pad) * sizeof(float),
                          static_cast<size_t>(K_pad) * ne11 * sizeof(float), 0);
    } else {
        tx_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        tx     = tx_raw;
    }

    ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
    ggml_build_forward_expand(gf, ty);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    ggml_backend_tensor_set(tw, W.data(), 0, W.size());
    if (non_contig_3d && N >= 2) {
        ggml_backend_tensor_set(tx_raw, X_padded.data(), 0, X_padded.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(tx_raw, X.data(), 0, X.size() * sizeof(float));
    }

    ggml_backend_graph_compute(cuda, gf);
    ggml_backend_synchronize(cuda);

    const size_t n_out = static_cast<size_t>(ty->ne[0]) * ty->ne[1] * ty->ne[2] * ty->ne[3];
    std::vector<float> Y(n_out);
    ggml_backend_tensor_get(ty, Y.data(), 0, Y.size() * sizeof(float));
    Y.resize(static_cast<size_t>(N) * M);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return Y;
}

static bool env_head_expected_on() {
    const char * v = std::getenv("GGML_CUDA_HIGHPREC_HEAD_ACT");
    if (v == nullptr || v[0] == '\0') {
        return !ggml_defaults_legacy();
    }
    return std::atoi(v) != 0;
}

static int64_t env_head_max_n() {
    const char * v = std::getenv("GGML_CUDA_HIGHPREC_HEAD_MAX_N");
    if (v == nullptr || v[0] == '\0') {
        return 16;
    }
    char * end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || parsed < 0) {
        return 16;
    }
    return static_cast<int64_t>(parsed);
}

static bool env_dense_expected_on() {
    const char * v = std::getenv("GGML_CUDA_HIGHPREC_DENSE_ACT");
    return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0) : false;
}

static void run_parity_suite(ggml_backend_t cuda) {
    std::mt19937 rng(20261231);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const bool hp_head  = env_head_expected_on();
    const bool hp_dense = env_dense_expected_on();
    std::printf("=== Parity Suite (HEAD=%d DENSE=%d legacy=%d) ===\n",
                hp_head ? 1 : 0, hp_dense ? 1 : 0, ggml_defaults_legacy() ? 1 : 0);

    struct Case {
        ggml_type type;
        const char * name;
        int M;
        int K;
        int N;
        bool non_contig;
        int special; // 0=normal, 1=zero/subnormal, 2=outliers(50x)
    };
    const std::vector<Case> cases = {
        // AI8H RB=256 across all tile regimes + split-K + tail M
        { GGML_TYPE_AI8H,   "output.weight",       64,  256,   1, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  512,   2, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      208,  512,   4, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  512,   5, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  512,   8, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  512,   9, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  512,  16, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  512,  17, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      256,  512,  33, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      256,  512,  65, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  512, 129, false, 0 },
        // AI8H RB=128 (K % 256 == 128)
        { GGML_TYPE_AI8H,   "output.weight",       64,  128,   4, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144,  384,  16, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",      144, 1152,  64, false, 0 },
        // AI8H split-K, non-contiguous 3D, zero/subnormal, outlier
        { GGML_TYPE_AI8H,   "output.weight",       32, 2560,   4, false, 0 },
        { GGML_TYPE_AI8H,   "output.weight",       64,  512,   6, true,  0 },
        { GGML_TYPE_AI8H,   "output.weight",       64,  512,   4, false, 1 },
        { GGML_TYPE_AI8H,   "output.weight",      128,  512,   8, false, 2 },
        // AI65NL RB=256 across all tile regimes (incl. N=1!)
        { GGML_TYPE_AI65NL, "output.weight",       64,  256,   1, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  512,   2, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      208,  512,   4, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  512,   5, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  512,   8, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  512,   9, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  512,  16, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  512,  17, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      256,  512,  33, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      256,  512,  65, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  512, 129, false, 0 },
        // AI65NL RB=128
        { GGML_TYPE_AI65NL, "output.weight",       64,  128,   1, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144,  384,  16, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",      144, 1152,  64, false, 0 },
        // AI65NL split-K, zero/subnormal, outlier
        { GGML_TYPE_AI65NL, "output.weight",       32, 2560,   1, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",       32, 2560,   4, false, 0 },
        { GGML_TYPE_AI65NL, "output.weight",       64,  512,   4, false, 1 },
        { GGML_TYPE_AI65NL, "output.weight",      128,  512,   8, false, 2 },
    };

    for (const auto & c : cases) {
        std::vector<float> wf(static_cast<size_t>(c.M) * c.K);
        for (float & v : wf) v = nd(rng) * 0.05f;
        std::vector<uint8_t> W;
        std::vector<float> W_deq;
        quantize_matrix(c.type, wf, c.M, c.K, W, &W_deq);

        std::vector<float> X(static_cast<size_t>(c.N) * c.K);
        for (size_t i = 0; i < X.size(); ++i) X[i] = nd(rng) * 0.5f;
        if (c.special == 1) {
            // Token 0 all zeros, token 1 subnormal 1e-38, token 2 mixed zero-block + normal
            std::fill(X.begin(), X.begin() + c.K, 0.0f);
            std::fill(X.begin() + c.K, X.begin() + 2 * c.K, 1e-38f);
            std::fill(X.begin() + 2 * c.K, X.begin() + 2 * c.K + 128, 0.0f);
        } else if (c.special == 2) {
            for (int t = 0; t < c.N; ++t) {
                X[static_cast<size_t>(t) * c.K + (t * 17) % c.K] = 50.0f * ((t & 1) ? -1.0f : 1.0f);
            }
        }

        const auto Y_ref = cpu_ref_fp64(W_deq, X, c.M, c.K, c.N);
        const auto Y_gpu = run_single_mm(cuda, c.type, c.name, W, X, c.M, c.K, c.N, c.non_contig);
        const auto st    = compute_err(Y_gpu, Y_ref);

        const int64_t head_cap = env_head_max_n();
        const bool expect_hp = hp_head && (head_cap <= 0 || c.N <= head_cap);
        const double tol = expect_hp ? 1.5e-4 : 2.0e-2;
        std::printf("  %-6s M=%-3d K=%-4d N=%-3d nc=%d sp=%d | rel_L2=%.7f max_abs=%.7f nonfin=%d\n",
                    c.type == GGML_TYPE_AI8H ? "AI8H" : "AI65NL",
                    c.M, c.K, c.N, c.non_contig ? 1 : 0, c.special, st.rel_l2, st.max_abs, st.non_fin);
        CHECK(st.non_fin == 0, "non-finite output on %s M=%d K=%d N=%d",
              c.type == GGML_TYPE_AI8H ? "AI8H" : "AI65NL", c.M, c.K, c.N);
        CHECK(st.rel_l2 <= tol, "rel_L2=%.7f > tol=%.7f on %s M=%d K=%d N=%d",
              st.rel_l2, tol, c.type == GGML_TYPE_AI8H ? "AI8H" : "AI65NL", c.M, c.K, c.N);

        // 2-run bit-exact determinism check on representative split-K & prefill cases
        if ((c.M == 32 && c.K == 2560) || c.N == 129) {
            const auto Y_gpu2 = run_single_mm(cuda, c.type, c.name, W, X, c.M, c.K, c.N, c.non_contig);
            CHECK(std::memcmp(Y_gpu.data(), Y_gpu2.data(), Y_gpu.size() * sizeof(float)) == 0,
                  "non-deterministic output on %s M=%d K=%d N=%d",
                  c.type == GGML_TYPE_AI8H ? "AI8H" : "AI65NL", c.M, c.K, c.N);
        }
    }

    // Grouped 3-projection dense graph check (Q/K/V sharing src1)
    if (hp_dense) {
        for (ggml_type wtype : { GGML_TYPE_AI8H, GGML_TYPE_AI65NL }) {
            const int M0 = 128, M1 = 64, M2 = 64, K = 512, N = 8;
            std::vector<float> wf0(M0 * K), wf1(M1 * K), wf2(M2 * K), X(N * K);
            for (float & v : wf0) v = nd(rng) * 0.05f;
            for (float & v : wf1) v = nd(rng) * 0.05f;
            for (float & v : wf2) v = nd(rng) * 0.05f;
            for (float & v : X)   v = nd(rng) * 0.5f;
            std::vector<uint8_t> W0, W1, W2;
            std::vector<float> D0, D1, D2;
            quantize_matrix(wtype, wf0, M0, K, W0, &D0);
            quantize_matrix(wtype, wf1, M1, K, W1, &D1);
            quantize_matrix(wtype, wf2, M2, K, W2, &D2);

            ggml_init_params ip{ 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph  * gf  = ggml_new_graph(ctx);
            ggml_tensor * tw0 = ggml_new_tensor_2d(ctx, wtype, K, M0); ggml_set_name(tw0, "blk.0.attn_q.weight");
            ggml_tensor * tw1 = ggml_new_tensor_2d(ctx, wtype, K, M1); ggml_set_name(tw1, "blk.0.attn_k.weight");
            ggml_tensor * tw2 = ggml_new_tensor_2d(ctx, wtype, K, M2); ggml_set_name(tw2, "blk.0.attn_v.weight");
            ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
            ggml_tensor * y0  = ggml_mul_mat(ctx, tw0, tx);
            ggml_tensor * y1  = ggml_mul_mat(ctx, tw1, tx);
            ggml_tensor * y2  = ggml_mul_mat(ctx, tw2, tx);
            ggml_build_forward_expand(gf, y0);
            ggml_build_forward_expand(gf, y1);
            ggml_build_forward_expand(gf, y2);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
            ggml_backend_tensor_set(tw0, W0.data(), 0, W0.size());
            ggml_backend_tensor_set(tw1, W1.data(), 0, W1.size());
            ggml_backend_tensor_set(tw2, W2.data(), 0, W2.size());
            ggml_backend_tensor_set(tx,  X.data(),  0, X.size() * sizeof(float));
            ggml_backend_graph_compute(cuda, gf);
            ggml_backend_synchronize(cuda);

            std::vector<float> g0(N * M0), g1(N * M1), g2(N * M2);
            ggml_backend_tensor_get(y0, g0.data(), 0, g0.size() * sizeof(float));
            ggml_backend_tensor_get(y1, g1.data(), 0, g1.size() * sizeof(float));
            ggml_backend_tensor_get(y2, g2.data(), 0, g2.size() * sizeof(float));

            const auto e0 = compute_err(g0, cpu_ref_fp64(D0, X, M0, K, N));
            const auto e1 = compute_err(g1, cpu_ref_fp64(D1, X, M1, K, N));
            const auto e2 = compute_err(g2, cpu_ref_fp64(D2, X, M2, K, N));
            std::printf("  GROUP %-6s N=%d | rel_L2=(%.7f, %.7f, %.7f)\n",
                        wtype == GGML_TYPE_AI8H ? "AI8H" : "AI65NL", N, e0.rel_l2, e1.rel_l2, e2.rel_l2);
            CHECK(e0.rel_l2 <= 1.5e-4 && e1.rel_l2 <= 1.5e-4 && e2.rel_l2 <= 1.5e-4,
                  "grouped highprec parity failed");

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
}

static void run_policy_check(ggml_backend_t cuda) {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int M = 128, K = 512, N = 8;
    std::vector<float> wf(M * K), X(N * K);
    for (float & v : wf) v = nd(rng) * 0.05f;
    for (float & v : X)  v = nd(rng) * 0.5f;

    const bool want_head  = env_head_expected_on();
    const bool want_dense = env_dense_expected_on();

    struct NameCase {
        const char * name;
        bool is_head;
    };
    const std::vector<NameCase> names = {
        { "output.weight",                true  },
        { "output.weight.draft_mirrored", true  },
        { "blk.0.nextn.shared_head_head", true  },
        { "draft_vocab_prefix_head",      true  },
        { "blk.0.attn_q.weight",          false },
        { "blk.0.attn_output.weight",     false },
    };

    for (ggml_type wtype : { GGML_TYPE_AI8H, GGML_TYPE_AI65NL }) {
        const char * tname = (wtype == GGML_TYPE_AI8H) ? "AI8H" : "AI65NL";
        std::vector<uint8_t> W;
        std::vector<float> W_deq;
        quantize_matrix(wtype, wf, M, K, W, &W_deq);
        const auto Y_ref = cpu_ref_fp64(W_deq, X, M, K, N);

        for (const auto & nc : names) {
            const auto Y = run_single_mm(cuda, wtype, nc.name, W, X, M, K, N);
            const auto e = compute_err(Y, Y_ref);
            const bool expect_hp = nc.is_head ? want_head : want_dense;
            std::printf("POLICY %-6s %-28s expect_hp=%d | rel_L2=%.7f\n",
                        tname, nc.name, expect_hp ? 1 : 0, e.rel_l2);
            CHECK(e.non_fin == 0, "policy %s %s non-finite", tname, nc.name);
            if (expect_hp) {
                CHECK(e.rel_l2 <= 1.5e-4, "policy %s %s expected highprec (<=1.5e-4), got %.7f",
                      tname, nc.name, e.rel_l2);
            } else {
                CHECK(e.rel_l2 >= 1.0e-3, "policy %s %s expected plain INT8 (>=1.0e-3), got %.7f",
                      tname, nc.name, e.rel_l2);
            }
        }
    }

    // Head batch-width cap check: N=16 must take highprec when HEAD_ACT=1, N=32 must fall back
    // to plain INT8 when default cap (16) is active so bulk all-logits never regress.
    const int64_t head_cap = env_head_max_n();
    if (want_head && head_cap == 16) {
        for (ggml_type wtype : { GGML_TYPE_AI8H, GGML_TYPE_AI65NL }) {
            const char * tname = (wtype == GGML_TYPE_AI8H) ? "AI8H" : "AI65NL";
            std::vector<uint8_t> W;
            std::vector<float> W_deq;
            quantize_matrix(wtype, wf, M, K, W, &W_deq);
            for (int test_n : { 16, 32 }) {
                std::vector<float> Xn(static_cast<size_t>(test_n) * K);
                for (float & v : Xn) v = nd(rng) * 0.5f;
                const auto Yn_ref = cpu_ref_fp64(W_deq, Xn, M, K, test_n);
                const auto Yn_gpu = run_single_mm(cuda, wtype, "output.weight", W, Xn, M, K, test_n);
                const auto en     = compute_err(Yn_gpu, Yn_ref);
                std::printf("POLICY %-6s head_cap_N=%-2d (cap=%lld) | rel_L2=%.7f\n",
                            tname, test_n, (long long) head_cap, en.rel_l2);
                CHECK(en.non_fin == 0, "head_cap %s N=%d non-finite", tname, test_n);
                if (test_n <= head_cap) {
                    CHECK(en.rel_l2 <= 1.5e-4, "head_cap %s N=%d expected highprec (<=1.5e-4), got %.7f",
                          tname, test_n, en.rel_l2);
                } else {
                    CHECK(en.rel_l2 >= 1.0e-3, "head_cap %s N=%d expected plain INT8 fallback (>=1.0e-3), got %.7f",
                          tname, test_n, en.rel_l2);
                }
            }
        }
    }

    // Verify view_src head propagation: a ggml_view_2d of output.weight must inherit head policy
    for (ggml_type wtype : { GGML_TYPE_AI8H, GGML_TYPE_AI65NL }) {
        const char * tname = (wtype == GGML_TYPE_AI8H) ? "AI8H" : "AI65NL";
        std::vector<uint8_t> W;
        std::vector<float> W_deq;
        quantize_matrix(wtype, wf, M, K, W, &W_deq);
        const auto Y_ref = cpu_ref_fp64(W_deq, X, M, K, N);

        ggml_init_params ip{ 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph(ctx);
        ggml_tensor * tw_base = ggml_new_tensor_2d(ctx, wtype, K, M);
        ggml_set_name(tw_base, "output.weight");
        ggml_tensor * tw_view = ggml_view_2d(ctx, tw_base, K, M, tw_base->nb[1], 0);
        ggml_set_name(tw_view, "view_of_head");
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * ty = ggml_mul_mat(ctx, tw_view, tx);
        ggml_build_forward_expand(gf, ty);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        ggml_backend_tensor_set(tw_base, W.data(), 0, W.size());
        ggml_backend_tensor_set(tx, X.data(), 0, X.size() * sizeof(float));
        ggml_backend_graph_compute(cuda, gf);
        ggml_backend_synchronize(cuda);

        std::vector<float> Y(static_cast<size_t>(N) * M);
        ggml_backend_tensor_get(ty, Y.data(), 0, Y.size() * sizeof(float));
        const auto e = compute_err(Y, Y_ref);
        std::printf("POLICY %-6s %-28s expect_hp=%d | rel_L2=%.7f\n",
                    tname, "view_src(output.weight)", want_head ? 1 : 0, e.rel_l2);
        CHECK(e.non_fin == 0, "policy view_src %s non-finite", tname);
        if (want_head) {
            CHECK(e.rel_l2 <= 1.5e-4, "policy view_src %s expected highprec, got %.7f", tname, e.rel_l2);
        } else {
            CHECK(e.rel_l2 >= 1.0e-3, "policy view_src %s expected plain INT8, got %.7f", tname, e.rel_l2);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        // Mixed-group check: dense tensor first + output.weight second sharing the same src1.
        // Under HEAD=1 DENSE=0, the group hook must NOT route output.weight through the A8 group path.
        ggml_context * gctx = ggml_init(ip);
        ggml_cgraph  * ggf  = ggml_new_graph(gctx);
        ggml_tensor * tw_d = ggml_new_tensor_2d(gctx, wtype, K, M); ggml_set_name(tw_d, "blk.0.attn_q.weight");
        ggml_tensor * tw_h = ggml_new_tensor_2d(gctx, wtype, K, M); ggml_set_name(tw_h, "output.weight");
        ggml_tensor * gtx  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, N);
        ggml_tensor * gy_d = ggml_mul_mat(gctx, tw_d, gtx);
        ggml_tensor * gy_h = ggml_mul_mat(gctx, tw_h, gtx);
        ggml_build_forward_expand(ggf, gy_d);
        ggml_build_forward_expand(ggf, gy_h);

        ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, cuda);
        ggml_backend_tensor_set(tw_d, W.data(), 0, W.size());
        ggml_backend_tensor_set(tw_h, W.data(), 0, W.size());
        ggml_backend_tensor_set(gtx, X.data(), 0, X.size() * sizeof(float));
        ggml_backend_graph_compute(cuda, ggf);
        ggml_backend_synchronize(cuda);

        std::vector<float> Yd(static_cast<size_t>(N) * M), Yh(static_cast<size_t>(N) * M);
        ggml_backend_tensor_get(gy_d, Yd.data(), 0, Yd.size() * sizeof(float));
        ggml_backend_tensor_get(gy_h, Yh.data(), 0, Yh.size() * sizeof(float));
        const auto ed = compute_err(Yd, Y_ref);
        const auto eh = compute_err(Yh, Y_ref);
        std::printf("POLICY %-6s %-28s expect=(%d,%d) | rel_L2=(%.7f, %.7f)\n",
                    tname, "mixed_group(dense,head)", want_dense ? 1 : 0, want_head ? 1 : 0, ed.rel_l2, eh.rel_l2);
        CHECK(ed.non_fin == 0 && eh.non_fin == 0, "mixed_group %s non-finite", tname);
        if (want_dense) {
            CHECK(ed.rel_l2 <= 1.5e-4, "mixed_group %s dense expected highprec, got %.7f", tname, ed.rel_l2);
        } else {
            CHECK(ed.rel_l2 >= 1.0e-3, "mixed_group %s dense expected plain INT8, got %.7f", tname, ed.rel_l2);
        }
        if (want_head) {
            CHECK(eh.rel_l2 <= 1.5e-4, "mixed_group %s head expected highprec, got %.7f", tname, eh.rel_l2);
        } else {
            CHECK(eh.rel_l2 >= 1.0e-3, "mixed_group %s head expected plain INT8, got %.7f", tname, eh.rel_l2);
        }
        ggml_backend_buffer_free(gbuf);
        ggml_free(gctx);
    }
}

static void run_quality_suite(ggml_backend_t cuda) {
    std::mt19937 rng(20261231);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Realistic lm_head logit distribution: V=32,768, K=4,096, N=256 tokens with sharp
    // teacher confidence (large subset with p_top1 >= 0.90) so KLD and flip_p90 directly
    // measure activation-quantization-induced logit error vs exact FP64 W_deq * X.
    const int V = 32768, K = 4096, N = 256;
    const bool want_head = env_head_expected_on();
    std::vector<float> wf(static_cast<size_t>(V) * K);
    for (float & v : wf) v = nd(rng) * (1.0f / std::sqrt(static_cast<float>(K)));

    // Construct hidden states that align strongly with a random target vocab row plus a
    // runner-up row, producing a realistic mix of confident (p>=0.90) and ambiguous tokens.
    std::vector<float> X(static_cast<size_t>(N) * K);
    for (int t = 0; t < N; ++t) {
        const int target = (t * 997 + 13) % V;
        const int runner = (t * 997 + 79) % V;
        const float alpha = (t % 3 == 0) ? 16.5f : ((t % 3 == 1) ? 13.8f : 11.5f);
        const float beta  = (t % 3 == 0) ? 14.3f : ((t % 3 == 1) ? 11.8f : 10.6f);
        for (int k = 0; k < K; ++k) {
            X[static_cast<size_t>(t) * K + k] =
                alpha * wf[static_cast<size_t>(target) * K + k] +
                beta  * wf[static_cast<size_t>(runner) * K + k] +
                nd(rng) * 0.04f;
        }
    }

    for (ggml_type wtype : { GGML_TYPE_AI8H, GGML_TYPE_AI65NL }) {
        std::vector<uint8_t> W;
        std::vector<float> W_deq;
        quantize_matrix(wtype, wf, V, K, W, &W_deq);

        // Run in decode/speculative-verify chunks <= head_max_n (default 16) when capped
        const int64_t cap = env_head_max_n();
        const int chunk = (cap > 0 && cap < N) ? static_cast<int>(cap) : N;
        std::vector<float> Y_gpu(static_cast<size_t>(N) * V);
        for (int t0 = 0; t0 < N; t0 += chunk) {
            const int nt = std::min(chunk, N - t0);
            std::vector<float> Xc(X.begin() + static_cast<size_t>(t0) * K,
                                  X.begin() + static_cast<size_t>(t0 + nt) * K);
            const auto Yc = run_single_mm(cuda, wtype, "output.weight", W, Xc, V, K, nt);
            std::copy(Yc.begin(), Yc.end(), Y_gpu.begin() + static_cast<size_t>(t0) * V);
        }
        const auto Y_ref = cpu_ref_fp64(W_deq, X, V, K, N);
        const auto err   = compute_err(Y_gpu, Y_ref);

        double sum_kld = 0.0, max_kld = 0.0;
        std::vector<double> klds(N);
        int top1_match = 0, n_p90 = 0, flip_p90 = 0;

        for (int t = 0; t < N; ++t) {
            const double * r = Y_ref.data() + static_cast<size_t>(t) * V;
            const float  * g = Y_gpu.data() + static_cast<size_t>(t) * V;

            double rmax = -1e300, gmax = -1e300;
            int rarg = 0, garg = 0;
            for (int v = 0; v < V; ++v) {
                if (r[v] > rmax) { rmax = r[v]; rarg = v; }
                if (static_cast<double>(g[v]) > gmax) { gmax = static_cast<double>(g[v]); garg = v; }
            }
            double rsum = 0.0, gsum = 0.0;
            for (int v = 0; v < V; ++v) {
                rsum += std::exp(r[v] - rmax);
                gsum += std::exp(static_cast<double>(g[v]) - gmax);
            }
            const double log_rsum = std::log(rsum);
            const double log_gsum = std::log(gsum);
            const double p_top1   = std::exp(r[rarg] - rmax - log_rsum);

            double kld = 0.0;
            for (int v = 0; v < V; ++v) {
                const double log_p = (r[v] - rmax) - log_rsum;
                const double log_q = (static_cast<double>(g[v]) - gmax) - log_gsum;
                const double p     = std::exp(log_p);
                if (p > 1e-18) {
                    kld += p * (log_p - log_q);
                }
            }
            if (kld < 0.0) kld = 0.0;
            klds[t] = kld;
            sum_kld += kld;
            max_kld = std::max(max_kld, kld);
            if (rarg == garg) top1_match++;
            if (p_top1 >= 0.90) {
                n_p90++;
                if (rarg != garg) flip_p90++;
            }
        }
        std::sort(klds.begin(), klds.end());
        const double med_kld = klds[N / 2];
        const double mean_kld = sum_kld / N;
        std::printf("QUALITY %-6s V=%d K=%d N=%d | rel_L2=%.7f | mean_KLD=%.8f med_KLD=%.8f max_KLD=%.8f | top1=%.2f%% (%d/%d) | flip_p90=%d/%d (%.3f%%)\n",
                    wtype == GGML_TYPE_AI8H ? "AI8H" : "AI65NL", V, K, N,
                    err.rel_l2, mean_kld, med_kld, max_kld,
                    100.0 * top1_match / N, top1_match, N,
                    flip_p90, n_p90, n_p90 > 0 ? (100.0 * flip_p90 / n_p90) : 0.0);
        CHECK(err.non_fin == 0 && std::isfinite(mean_kld), "quality non-finite output");
        if (want_head) {
            CHECK(err.rel_l2 <= 1.5e-4, "quality highprec rel_L2=%.7f > 1.5e-4", err.rel_l2);
            CHECK(mean_kld <= 1.0e-5, "quality highprec mean_KLD=%.8f > 1e-5", mean_kld);
            CHECK(flip_p90 == 0, "quality highprec flip_p90=%d > 0", flip_p90);
        }
    }
}

static void run_bench_suite(ggml_backend_t cuda) {
    struct BenchShape {
        const char * label;
        const char * tensor_name;
        int M;
        int K;
    };
    const std::vector<BenchShape> shapes = {
        { "lm_head_200k", "output.weight",        200704, 6656 },
        { "lm_head_152k", "output.weight",        151936, 4096 },
        { "dense_6656",   "blk.0.attn_q.weight",    6656, 6656 },
        { "dense_2560",   "blk.0.attn_o.weight",    2560, 6656 },
        { "dense_8192",   "blk.0.ffn_up.weight",    8192, 4096 },
    };
    const std::vector<int> ns = { 1, 2, 4, 8, 16, 512, 2048 };

    std::printf("=== Latency Bench (steady_clock synchronized median ms: 30 iters for N<=16, 15 for N>=512) ===\n");
    for (ggml_type wtype : { GGML_TYPE_AI8H, GGML_TYPE_AI65NL }) {
        const char * tname = (wtype == GGML_TYPE_AI8H) ? "AI8H" : "AI65NL";
        for (const auto & sh : shapes) {
            const size_t sb = (wtype == GGML_TYPE_AI8H) ? ai8h_slab_nbytes(sh.K) : ai65nl_slab_bytes(sh.K);
            const size_t wbytes = sb * static_cast<size_t>(sh.M / 16);
            // Fill deterministic valid packed weight bytes (fast without slow CPU quantize of 200K rows)
            std::vector<uint8_t> W(wbytes, 0x25);

            for (int N : ns) {
                ggml_init_params ip{ 8 * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_cgraph  * gf  = ggml_new_graph(ctx);

                ggml_tensor * tw = ggml_new_tensor_2d(ctx, wtype, sh.K, sh.M);
                ggml_set_name(tw, sh.tensor_name);
                ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sh.K, N);
                ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
                ggml_build_forward_expand(gf, ty);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
                ggml_backend_tensor_set(tw, W.data(), 0, W.size());
                std::vector<float> X(static_cast<size_t>(N) * sh.K, 0.125f);
                ggml_backend_tensor_set(tx, X.data(), 0, X.size() * sizeof(float));

                const int warmup = (N >= 512) ? 4 : 10;
                const int iters  = (N >= 512) ? 15 : 30;
                for (int w = 0; w < warmup; ++w) {
                    ggml_backend_graph_compute(cuda, gf);
                }
                ggml_backend_synchronize(cuda);

                std::vector<double> times_ms;
                times_ms.reserve(iters);
                for (int it = 0; it < iters; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    ggml_backend_graph_compute(cuda, gf);
                    ggml_backend_synchronize(cuda);
                    const auto t1 = std::chrono::steady_clock::now();
                    times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                std::sort(times_ms.begin(), times_ms.end());
                const double med_ms = times_ms[iters / 2];
                const double gbps   = (static_cast<double>(wbytes) / 1e9) / (med_ms / 1e3);
                const double tflops = (2.0 * static_cast<double>(sh.M) * sh.K * N / 1e12) / (med_ms / 1e3);
                std::printf("BENCH %-6s %-12s M=%-6d K=%-4d N=%-4d | med_ms=%8.4f | W_GBps=%6.1f | eff_TFLOPS=%6.2f\n",
                            tname, sh.label, sh.M, sh.K, N, med_ms, gbps, tflops);

                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
}

int main(int argc, char ** argv) {
    std::string mode = "parity";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        }
    }

    ggml_backend_t cuda = init_cuda_backend();
    if (!cuda) {
        return 1;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(cuda);
    std::printf("[INFO] mode=%s device=%s (%s) HEAD_ACT=%s DENSE_ACT=%s LLAMA_DEFAULTS=%s\n",
                mode.c_str(),
                dev ? ggml_backend_dev_name(dev) : "unknown",
                dev ? ggml_backend_dev_description(dev) : "unknown",
                std::getenv("GGML_CUDA_HIGHPREC_HEAD_ACT") ? std::getenv("GGML_CUDA_HIGHPREC_HEAD_ACT") : "<unset>",
                std::getenv("GGML_CUDA_HIGHPREC_DENSE_ACT") ? std::getenv("GGML_CUDA_HIGHPREC_DENSE_ACT") : "<unset>",
                std::getenv("LLAMA_DEFAULTS") ? std::getenv("LLAMA_DEFAULTS") : "<unset>");

    if (mode == "parity") {
        run_parity_suite(cuda);
    } else if (mode == "policy") {
        run_policy_check(cuda);
    } else if (mode == "quality") {
        run_quality_suite(cuda);
    } else if (mode == "bench") {
        run_bench_suite(cuda);
    } else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        g_failures++;
    }

    ggml_backend_free(cuda);
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED (%s)\n", mode.c_str());
    return 0;
}
