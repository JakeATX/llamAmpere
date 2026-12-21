// Pure-CPU verification harness for [ROUTER_EPILOGUE_FUSE] (moe-router-epilogue.cuh / .cu):
//   1. Structural matcher tests on real ggml_cgraphs (positive + adversarial rejection cases).
//   2. Exact float32 parity tests (T=1..8, E<=512, K<=16, with/without exp_probs_b, bias_on_logits,
//      cache_prior, clamp/eps norm, w_scale, exact ties, -0/+0 ties, +/-INF, NaN) comparing:
//        - sm_80 order-key warp-reduction emulation
//        - portable shuffle-butterfly warp emulation
//        - scalar float32 reference
//        - live ggml CPU backend execution of the exact same unfused graph.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "moe-router-epilogue.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            fprintf(stderr, "FAIL [%s:%d]: " #cond " -- ", __FILE__, __LINE__);                 \
            fprintf(stderr, __VA_ARGS__);                                                       \
            fprintf(stderr, "\n");                                                              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

static uint32_t float_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static uint32_t host_order_key(float v) {
    const uint32_t u = (v == 0.0f) ? 0u : float_bits(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct router_cfg {
    int   E              = 512;
    int   K              = 10;
    int   T              = 4;
    bool  has_bias       = true;
    bool  bias_on_logits = false;
    bool  has_prior      = true;
    bool  with_norm      = true;
    bool  norm_eps       = false;
    bool  has_scale      = true;
    float clamp_min      = 6.103515625e-5f;
    float clamp_max      = INFINITY;
    float scale_val      = 2.5f;
};

// Exact host emulation of k_moe_router_epilogue (both sm_80 redux and butterfly paths)
static void run_kernel_emu(
        const router_cfg &   cfg,
        const float *        logits,
        const float *        bias,
        const float *        prior_b,
        const float          prior_scale,
        const bool           use_redux,
        std::vector<int32_t> & ids_out,     // strided [T * E], writes first K per row
        std::vector<float> &   weights_out) // contiguous [T * K]
{
    constexpr int W = 32;
    const int E = cfg.E;
    const int K = cfg.K;
    const int T = cfg.T;
    const int EPT = (E + W - 1) / W;

    ids_out.assign((size_t) T * (size_t) E, -1);
    weights_out.assign((size_t) T * (size_t) K, 0.0f);

    for (int row = 0; row < T; ++row) {
        const float * row_logits = logits + (size_t) row * (size_t) E;

        std::vector<std::vector<float>> prob(W, std::vector<float>(EPT, 0.0f));
        std::vector<std::vector<float>> sel(W, std::vector<float>(EPT, -INFINITY));
        uint32_t alive[W] = {};

        for (int lane = 0; lane < W; ++lane) {
            for (int i = 0; i < EPT; ++i) {
                const int e = lane + i * W;
                if (e < E) {
                    alive[lane] |= (1u << i);
                    const float lg = row_logits[e];
                    const float pr = 1.0f / (1.0f + std::exp(-lg));
                    prob[lane][i] = pr;

                    float sc = (cfg.has_bias && cfg.bias_on_logits) ? lg : pr;
                    if (cfg.has_bias) {
                        sc = sc + bias[e];
                    }
                    if (cfg.has_prior) {
                        const float bonus = prior_b[e] * prior_scale;
                        sc = sc + bonus;
                    }
                    if (std::isnan(sc)) {
                        sc = -FLT_MAX;
                    }
                    sel[lane][i] = sc;
                }
            }
        }

        int32_t lane_id[W] = {};
        float   lane_w[W]  = {};

        for (int k = 0; k < K; ++k) {
            bool  has_cand[W];
            float best_s[W];
            float best_w[W];
            int   best_e[W];

            for (int lane = 0; lane < W; ++lane) {
                has_cand[lane] = false;
                best_s[lane]   = -INFINITY;
                best_w[lane]   = 0.0f;
                best_e[lane]   = 0x7FFFFFFF;
                for (int i = 0; i < EPT; ++i) {
                    if (alive[lane] & (1u << i)) {
                        const float sc = sel[lane][i];
                        if (!has_cand[lane] || sc > best_s[lane]) {
                            has_cand[lane] = true;
                            best_s[lane]   = sc;
                            best_w[lane]   = prob[lane][i];
                            best_e[lane]   = lane + i * W;
                        }
                    }
                }
            }

            int   win_e = -1;
            float win_w = 0.0f;
            if (use_redux) {
                uint32_t keys[W];
                uint32_t kmax = 0u;
                for (int lane = 0; lane < W; ++lane) {
                    keys[lane] = has_cand[lane] ? host_order_key(best_s[lane]) : 0u;
                    if (keys[lane] > kmax) {
                        kmax = keys[lane];
                    }
                }
                uint32_t min_e = 0xFFFFFFFFu;
                for (int lane = 0; lane < W; ++lane) {
                    if (keys[lane] == kmax && (uint32_t) best_e[lane] < min_e) {
                        min_e = (uint32_t) best_e[lane];
                    }
                }
                win_e = (int) min_e;
                win_w = best_w[win_e & (W - 1)];
            } else {
                int   cur_a[W];
                float cur_s[W];
                float cur_w[W];
                int   cur_e[W];
                for (int lane = 0; lane < W; ++lane) {
                    cur_a[lane] = has_cand[lane] ? 1 : 0;
                    cur_s[lane] = best_s[lane];
                    cur_w[lane] = best_w[lane];
                    cur_e[lane] = best_e[lane];
                }
                for (int mask = W / 2; mask > 0; mask >>= 1) {
                    int   na[W];
                    float ns[W];
                    float nw[W];
                    int   ne[W];
                    for (int lane = 0; lane < W; ++lane) {
                        const int o = lane ^ mask;
                        if (cur_a[o] && (!cur_a[lane] || cur_s[o] > cur_s[lane] ||
                                (cur_s[o] == cur_s[lane] && cur_e[o] < cur_e[lane]))) {
                            na[lane] = cur_a[o];
                            ns[lane] = cur_s[o];
                            nw[lane] = cur_w[o];
                            ne[lane] = cur_e[o];
                        } else {
                            na[lane] = cur_a[lane];
                            ns[lane] = cur_s[lane];
                            nw[lane] = cur_w[lane];
                            ne[lane] = cur_e[lane];
                        }
                    }
                    for (int lane = 0; lane < W; ++lane) {
                        cur_a[lane] = na[lane];
                        cur_s[lane] = ns[lane];
                        cur_w[lane] = nw[lane];
                        cur_e[lane] = ne[lane];
                    }
                }
                win_e = cur_e[0];
                win_w = cur_w[0];
            }

            alive[win_e & (W - 1)] &= ~(1u << (win_e / W));
            lane_id[k] = win_e;
            lane_w[k]  = win_w;
        }

        if (cfg.with_norm) {
            float sum[W];
            for (int lane = 0; lane < W; ++lane) {
                sum[lane] = 0.0f + (lane < K ? lane_w[lane] : 0.0f);
            }
            for (int off = W / 2; off > 0; off >>= 1) {
                float nxt[W];
                for (int lane = 0; lane < W; ++lane) {
                    nxt[lane] = sum[lane] + sum[lane ^ off];
                }
                for (int lane = 0; lane < W; ++lane) {
                    sum[lane] = nxt[lane];
                }
            }
            const float denom = cfg.norm_eps
                ? (sum[0] + cfg.clamp_min)
                : std::fmin(std::fmax(sum[0], cfg.clamp_min), cfg.clamp_max);
            for (int k = 0; k < K; ++k) {
                lane_w[k] = lane_w[k] / denom;
            }
        }
        if (cfg.has_scale) {
            for (int k = 0; k < K; ++k) {
                lane_w[k] = lane_w[k] * cfg.scale_val;
            }
        }
        for (int k = 0; k < K; ++k) {
            ids_out[(size_t) row * (size_t) E + (size_t) k]     = lane_id[k];
            weights_out[(size_t) row * (size_t) K + (size_t) k] = lane_w[k];
        }
    }
}

struct built_graph {
    ggml_context * ctx    = nullptr;
    ggml_cgraph *  gf     = nullptr;
    ggml_tensor *  logits = nullptr;
    ggml_tensor *  bias   = nullptr;
    ggml_tensor *  prior  = nullptr;
    ggml_tensor *  pscale = nullptr;
    ggml_tensor *  probs  = nullptr;
    ggml_tensor *  biased = nullptr;
    ggml_tensor *  cprior = nullptr;
    ggml_tensor *  ids    = nullptr;
    ggml_tensor *  w_sum  = nullptr;
    ggml_tensor *  w_r3d  = nullptr;
    ggml_tensor *  weights = nullptr;
    int            sigmoid_idx = -1;

    ~built_graph() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

static built_graph build_router_graph(const router_cfg & cfg, bool no_alloc = true, bool asc_sort = false, bool use_softmax = false) {
    built_graph g;
    const size_t mem = 16u * 1024u * 1024u;
    struct ggml_init_params p = { mem, nullptr, no_alloc };
    g.ctx = ggml_init(p);
    g.gf  = ggml_new_graph(g.ctx);

    g.logits = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, cfg.E, cfg.T);
    ggml_tensor * probs = use_softmax ? ggml_soft_max(g.ctx, g.logits) : ggml_sigmoid(g.ctx, g.logits);
    g.probs = probs;

    ggml_tensor * sel = probs;
    if (cfg.has_bias) {
        g.bias = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, cfg.E);
        sel = ggml_add(g.ctx, cfg.bias_on_logits ? g.logits : probs, g.bias);
        g.biased = sel;
    }
    if (cfg.has_prior) {
        g.prior  = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, cfg.E);
        g.pscale = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 1);
        sel = ggml_add(g.ctx, sel, ggml_mul(g.ctx, g.prior, g.pscale));
        g.cprior = sel;
    }

    ggml_tensor * argsort = ggml_argsort(g.ctx, sel, asc_sort ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC);
    g.ids = ggml_view_2d(g.ctx, argsort, cfg.K, cfg.T, argsort->nb[1], 0);

    ggml_tensor * probs_3d = ggml_reshape_3d(g.ctx, probs, 1, cfg.E, cfg.T);
    ggml_tensor * w = ggml_get_rows(g.ctx, probs_3d, g.ids);

    if (cfg.with_norm) {
        w = ggml_reshape_2d(g.ctx, w, cfg.K, cfg.T);
        g.w_sum = ggml_sum_rows(g.ctx, w);
        ggml_tensor * den = cfg.norm_eps
            ? ggml_scale_bias(g.ctx, g.w_sum, 1.0f, cfg.clamp_min)
            : ggml_clamp(g.ctx, g.w_sum, cfg.clamp_min, cfg.clamp_max);
        w = ggml_div(g.ctx, w, den);
        w = ggml_reshape_3d(g.ctx, w, 1, cfg.K, cfg.T);
        g.w_r3d = w;
    }
    if (cfg.has_scale) {
        w = ggml_scale(g.ctx, w, cfg.scale_val);
    }
    g.weights = w;

    ggml_build_forward_expand(g.gf, g.weights);
    for (int i = 0; i < g.gf->n_nodes; ++i) {
        if (g.gf->nodes[i] == g.probs) {
            g.sigmoid_idx = i;
            break;
        }
    }
    return g;
}

static void test_matcher() {
    // 1. Positive matrix across Nano (E=512, K=10), non-pow2, bias_on_logits, cache_prior, norm_eps, no-norm, scale
    for (int T : { 1, 2, 4, 8 }) {
        for (int E : { 1, 17, 64, 160, 288, 384, 512 }) {
            const int K = std::min(E, E == 512 ? 10 : (E >= 16 ? 16 : E));
            for (int mask = 0; mask < 16; ++mask) {
                router_cfg cfg;
                cfg.E              = E;
                cfg.K              = K;
                cfg.T              = T;
                cfg.has_bias       = (mask & 1) != 0;
                cfg.bias_on_logits = cfg.has_bias && ((mask & 2) != 0);
                cfg.has_prior      = (mask & 4) != 0;
                cfg.with_norm      = (mask & 8) != 0;
                cfg.norm_eps       = cfg.with_norm && ((E + T + mask) % 2 == 0);
                cfg.clamp_min      = cfg.norm_eps ? 1e-20f : 6.103515625e-5f;
                cfg.has_scale      = ((E + mask) % 2 == 0);
                cfg.scale_val      = 2.5f;

                built_graph g = build_router_graph(cfg);
                CHECK(g.sigmoid_idx >= 0, "sigmoid node missing E=%d K=%d T=%d", E, K, T);
                ggml_cuda_router_epilogue_match m;
                const int n = ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m);
                const int expected_n = 5 + (cfg.has_bias ? 1 : 0) + (cfg.has_prior ? 2 : 0) +
                                       (cfg.with_norm ? 5 : 0) + (cfg.has_scale ? 1 : 0);
                CHECK(n == expected_n, "expected n=%d got %d (E=%d K=%d T=%d mask=%d)", expected_n, n, E, K, T, mask);
                CHECK(m.logits == g.logits && m.ids == g.ids && m.weights == g.weights,
                      "tensor mismatch E=%d K=%d T=%d", E, K, T);
                CHECK((m.bias != nullptr) == cfg.has_bias && m.bias_on_logits == cfg.bias_on_logits,
                      "bias mismatch E=%d mask=%d", E, mask);
                CHECK((m.prior_b != nullptr) == cfg.has_prior && (m.prior_scale != nullptr) == cfg.has_prior,
                      "prior mismatch E=%d mask=%d", E, mask);
                CHECK(m.with_norm == cfg.with_norm && m.norm_eps == cfg.norm_eps && m.has_scale == cfg.has_scale,
                      "norm/scale mismatch E=%d mask=%d", E, mask);
            }
        }
    }

    // 2. Negative / adversarial rejections
    {
        router_cfg cfg;
        cfg.T = 9;
        built_graph g = build_router_graph(cfg);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m) == 0, "T=9 must reject");
    }
    {
        router_cfg cfg;
        cfg.E = 513;
        built_graph g = build_router_graph(cfg);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m) == 0, "E=513 must reject");
    }
    {
        router_cfg cfg;
        cfg.K = 17;
        built_graph g = build_router_graph(cfg);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m) == 0, "K=17 must reject");
    }
    {
        router_cfg cfg;
        built_graph g = build_router_graph(cfg, true, /*asc_sort=*/true, false);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m) == 0, "ASC sort must reject");
    }
    {
        router_cfg cfg;
        built_graph g = build_router_graph(cfg, true, false, /*use_softmax=*/true);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m) == 0, "softmax must reject");
    }
    // External consumer on intermediate probs -> must reject
    {
        router_cfg cfg;
        built_graph g = build_router_graph(cfg);
        ggml_tensor * leak = ggml_scale(g.ctx, g.probs, 2.0f);
        ggml_build_forward_expand(g.gf, leak);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m) == 0, "external probs consumer must reject");
    }
    // External consumer on intermediate cache_prior -> must reject
    {
        router_cfg cfg;
        built_graph g = build_router_graph(cfg);
        ggml_tensor * leak = ggml_scale(g.ctx, g.cprior, 2.0f);
        ggml_build_forward_expand(g.gf, leak);
        ggml_cuda_router_epilogue_match m;
        CHECK(ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m) == 0, "external cache_prior consumer must reject");
    }
    // Output flag on interior weights_sum -> falls back to base (without norm)
    {
        router_cfg cfg;
        built_graph g = build_router_graph(cfg);
        ggml_set_output(g.w_sum);
        ggml_cuda_router_epilogue_match m;
        const int n = ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m);
        CHECK(n == 8 && !m.with_norm && !m.has_scale, "output flag on w_sum must fall back to pre-norm (got n=%d)", n);
    }
    // External consumer on r3d before final SCALE -> falls back to pre-scale fusion
    {
        router_cfg cfg;
        built_graph g = build_router_graph(cfg);
        ggml_tensor * leak = ggml_scale(g.ctx, g.w_r3d, 3.0f);
        ggml_build_forward_expand(g.gf, leak);
        ggml_cuda_router_epilogue_match m;
        const int n = ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m);
        CHECK(n == 13 && m.with_norm && !m.has_scale && m.weights == g.w_r3d,
              "external consumer on r3d must fall back to pre-scale (got n=%d)", n);
    }
    // External consumer on ids + weights (the normal production case!) -> MUST still match full 14 nodes!
    {
        router_cfg cfg;
        built_graph g = build_router_graph(cfg);
        ggml_tensor * use_ids = ggml_cont(g.ctx, g.ids);
        ggml_tensor * use_w   = ggml_scale(g.ctx, g.weights, 1.0f);
        ggml_build_forward_expand(g.gf, use_ids);
        ggml_build_forward_expand(g.gf, use_w);
        ggml_cuda_router_epilogue_match m;
        const int n = ggml_cuda_match_router_epilogue(g.gf, g.sigmoid_idx, m);
        CHECK(n == 14 && m.has_scale && m.with_norm && m.prior_b != nullptr,
              "normal external uses of ids+weights must still match 14 nodes (got n=%d)", n);
    }
}

// Run live ggml CPU backend on the exact unfused graph and compare against both redux & butterfly kernel emulations
static void check_case_vs_ggml_cpu(
        const router_cfg &           cfg,
        const std::vector<float> &   logits_v,
        const std::vector<float> &   bias_v,
        const std::vector<float> &   prior_v,
        const float                  prior_scale,
        const char *                 label,
        const bool                   check_vs_cpu_backend = true,
        const bool                   allow_tie_perm = false) {
    std::vector<int32_t> ids_redux, ids_bfly;
    std::vector<float>   w_redux, w_bfly;

    run_kernel_emu(cfg, logits_v.data(),
                   cfg.has_bias  ? bias_v.data()  : nullptr,
                   cfg.has_prior ? prior_v.data() : nullptr,
                   prior_scale, /*use_redux=*/true, ids_redux, w_redux);
    run_kernel_emu(cfg, logits_v.data(),
                   cfg.has_bias  ? bias_v.data()  : nullptr,
                   cfg.has_prior ? prior_v.data() : nullptr,
                   prior_scale, /*use_redux=*/false, ids_bfly, w_bfly);

    // 1. Redux and butterfly MUST be 100% bit-for-bit identical on every row/expert!
    for (int r = 0; r < cfg.T; ++r) {
        std::vector<uint8_t> seen((size_t) cfg.E, 0);
        for (int k = 0; k < cfg.K; ++k) {
            const int32_t id_r = ids_redux[(size_t) r * cfg.E + k];
            const int32_t id_b = ids_bfly [(size_t) r * cfg.E + k];
            CHECK(id_r == id_b, "%s row=%d k=%d redux id=%d != bfly id=%d", label, r, k, id_r, id_b);
            CHECK(id_r >= 0 && id_r < cfg.E, "%s row=%d k=%d id OOB=%d", label, r, k, id_r);
            if (id_r >= 0 && id_r < cfg.E) {
                CHECK(!seen[id_r], "%s row=%d duplicate id=%d", label, r, id_r);
                seen[id_r] = 1;
            }
            const float wr = w_redux[(size_t) r * cfg.K + k];
            const float wb = w_bfly [(size_t) r * cfg.K + k];
            const bool both_nan = std::isnan(wr) && std::isnan(wb);
            CHECK(both_nan || float_bits(wr) == float_bits(wb),
                  "%s row=%d k=%d redux w=%.9g != bfly w=%.9g", label, r, k, wr, wb);
        }
    }

    if (!check_vs_cpu_backend) {
        return;
    }

    // 2. Compare against live ggml CPU backend execution of the exact same unfused graph
    built_graph g = build_router_graph(cfg, /*no_alloc=*/false);
    memcpy(g.logits->data, logits_v.data(), logits_v.size() * sizeof(float));
    if (cfg.has_bias) {
        memcpy(g.bias->data, bias_v.data(), bias_v.size() * sizeof(float));
    }
    if (cfg.has_prior) {
        memcpy(g.prior->data, prior_v.data(), prior_v.size() * sizeof(float));
        memcpy(g.pscale->data, &prior_scale, sizeof(float));
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    ggml_backend_graph_compute(cpu, g.gf);

    const int32_t * cpu_ids = (const int32_t *) g.ids->data;
    const float *   cpu_w   = (const float *)   g.weights->data;

    for (int r = 0; r < cfg.T; ++r) {
        for (int k = 0; k < cfg.K; ++k) {
            const int32_t cid = cpu_ids[(size_t) r * cfg.E + k];
            const int32_t rid = ids_redux[(size_t) r * cfg.E + k];
            if (!allow_tie_perm) {
                CHECK(cid == rid, "%s row=%d k=%d cpu id=%d != kernel id=%d", label, r, k, cid, rid);
            }
            const float cw = cpu_w[(size_t) r * cfg.K + k];
            const float rw = w_redux[(size_t) r * cfg.K + k];
            const float diff = std::fabs(cw - rw);
            CHECK(diff <= 2e-6f * std::max(1.0f, std::fabs(cw)),
                  "%s row=%d k=%d cpu w=%.9g kernel w=%.9g diff=%.3e", label, r, k, cw, rw, diff);
        }
    }

    ggml_backend_free(cpu);
}

static void test_parity_and_edges() {
    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> dist_l(-4.0f, 4.0f);
    std::uniform_real_distribution<float> dist_b(-0.25f, 0.25f);

    // 1. Nano shape E=512, K=10, T=1..8 with and without cache_prior (scale=0 and scale=1), bias_on_logits=false/true
    for (int T : { 1, 2, 3, 4, 7, 8 }) {
        for (bool has_prior : { false, true }) {
            for (float pscale : { 0.0f, 1.0f }) {
                if (!has_prior && pscale != 0.0f) {
                    continue;
                }
                for (bool b_on_l : { false, true }) {
                    router_cfg cfg;
                    cfg.E              = 512;
                    cfg.K              = 10;
                    cfg.T              = T;
                    cfg.has_bias       = true;
                    cfg.bias_on_logits = b_on_l;
                    cfg.has_prior      = has_prior;
                    cfg.with_norm      = true;
                    cfg.norm_eps       = false;
                    cfg.has_scale      = true;
                    cfg.scale_val      = 2.5f;

                    std::vector<float> logits(cfg.E * cfg.T), bias(cfg.E), prior(cfg.E);
                    for (float & v : logits) { v = dist_l(rng); }
                    for (float & v : bias)   { v = dist_b(rng); }
                    for (int e = 0; e < cfg.E; ++e) {
                        prior[e] = (e % 7 == 0) ? 0.10f : (e % 11 == 0 ? 0.04f : 0.0f);
                    }
                    char lbl[128];
                    snprintf(lbl, sizeof(lbl), "nano512 T=%d prior=%d pscale=%.1f bol=%d", T, (int) has_prior, pscale, (int) b_on_l);
                    check_case_vs_ggml_cpu(cfg, logits, bias, prior, pscale, lbl);
                }
            }
        }
    }

    // 2. Verify cache_prior scale=0.0f produces bit-identical output to has_prior=false
    {
        router_cfg c0, c1;
        c0.E = 512; c0.K = 10; c0.T = 4; c0.has_prior = false;
        c1 = c0; c1.has_prior = true;
        std::vector<float> logits(512 * 4), bias(512), prior(512, 0.15f);
        for (float & v : logits) { v = dist_l(rng); }
        for (float & v : bias)   { v = dist_b(rng); }
        std::vector<int32_t> id0, id1;
        std::vector<float>   w0, w1;
        run_kernel_emu(c0, logits.data(), bias.data(), nullptr, 0.0f, true, id0, w0);
        run_kernel_emu(c1, logits.data(), bias.data(), prior.data(), 0.0f, true, id1, w1);
        CHECK(id0 == id1 && w0 == w1, "cache_prior with scale=0.0f must be bit-identical to no-prior");
    }

    // 3. Step 1 biased selection vs Step 2 unbiased sigmoid mixing weights check!
    {
        router_cfg cfg;
        cfg.E = 64; cfg.K = 4; cfg.T = 2;
        cfg.has_bias = true; cfg.has_prior = true; cfg.with_norm = false; cfg.has_scale = false;
        std::vector<float> logits(64 * 2, 2.0f);
        std::vector<float> bias(64, 0.0f);
        std::vector<float> prior(64, 0.0f);
        // Make experts 50..53 have LOW logits (-2.0 -> sigmoid ~0.1192) but huge cache_prior (+5.0)
        for (int r = 0; r < 2; ++r) {
            for (int e = 50; e < 54; ++e) {
                logits[r * 64 + e] = -2.0f;
            }
        }
        for (int e = 50; e < 54; ++e) {
            prior[e] = 5.0f;
        }
        std::vector<int32_t> ids;
        std::vector<float>   w;
        run_kernel_emu(cfg, logits.data(), bias.data(), prior.data(), 1.0f, true, ids, w);
        const float expected_unbiased = 1.0f / (1.0f + std::exp(2.0f));
        for (int r = 0; r < 2; ++r) {
            for (int k = 0; k < 4; ++k) {
                CHECK(ids[r * 64 + k] == 50 + k, "cache_prior must pick biased expert %d, got %d", 50 + k, ids[r * 64 + k]);
                CHECK(std::fabs(w[r * 4 + k] - expected_unbiased) < 1e-6f,
                      "weight must stay unbiased sigmoid(%.6f), got %.6f", expected_unbiased, w[r * 4 + k]);
            }
        }
        check_case_vs_ggml_cpu(cfg, logits, bias, prior, 1.0f, "step1-vs-step2");
    }

    // 4. Exact ties (both within-lane i*32 and cross-lane) + -0.0f/+0.0f ties -> lower expert ID wins!
    {
        router_cfg cfg;
        cfg.E = 512; cfg.K = 10; cfg.T = 2;
        cfg.has_bias = true; cfg.bias_on_logits = true; cfg.has_prior = false;
        cfg.with_norm = true; cfg.has_scale = false;
        std::vector<float> logits(512 * 2, -10.0f);
        std::vector<float> bias(512, 0.0f);
        // Row 0: 12 experts all tied at exactly +0.0f / -0.0f in bias_on_logits space
        const int tied[12] = { 3, 35, 67, 99, 100, 131, 200, 255, 300, 400, 480, 511 };
        for (int idx = 0; idx < 12; ++idx) {
            logits[tied[idx]] = (idx % 2 == 0) ? -0.0f : +0.0f;
            // Row 1: exact positive tie 1.5f
            logits[512 + tied[idx]] = 1.5f;
        }
        std::vector<int32_t> ids;
        std::vector<float>   w;
        run_kernel_emu(cfg, logits.data(), bias.data(), nullptr, 0.0f, true, ids, w);
        for (int k = 0; k < 10; ++k) {
            CHECK(ids[k] == tied[k], "row 0 +/-0 tie k=%d expected %d got %d", k, tied[k], ids[k]);
            CHECK(ids[512 + k] == tied[k], "row 1 exact tie k=%d expected %d got %d", k, tied[k], ids[512 + k]);
        }
        // ggml-cpu argsort uses unstable std::sort, so exact ties check weight parity while kernel checks lower-id-wins above
        check_case_vs_ggml_cpu(cfg, logits, bias, {}, 0.0f, "exact-ties", /*check_vs_cpu_backend=*/true, /*allow_tie_perm=*/true);
    }

    // 5. Clamp floor hit (all huge negative logits -> sigmoid == 0 -> sum == 0 -> clamped to 6.103515625e-5)
    {
        router_cfg cfg;
        cfg.E = 160; cfg.K = 8; cfg.T = 3;
        cfg.has_bias = false; cfg.has_prior = false; cfg.with_norm = true; cfg.norm_eps = false; cfg.has_scale = true;
        std::vector<float> logits(160 * 3, -100.0f);
        check_case_vs_ggml_cpu(cfg, logits, {}, {}, 0.0f, "clamp-floor", /*check_vs_cpu_backend=*/true, /*allow_tie_perm=*/true);
    }

    // 6. norm_eps = 1e-20f (Inkling/DeepSeek-4.1 style) + non-pow2 E=288, E=384, E=1
    for (int E : { 1, 17, 288, 384 }) {
        router_cfg cfg;
        cfg.E = E; cfg.K = std::min(E, 8); cfg.T = 3;
        cfg.has_bias = true; cfg.has_prior = true; cfg.with_norm = true; cfg.norm_eps = true;
        cfg.clamp_min = 1e-20f; cfg.has_scale = true; cfg.scale_val = 1.75f;
        std::vector<float> logits(E * 3), bias(E), prior(E);
        for (float & v : logits) { v = dist_l(rng); }
        for (float & v : bias)   { v = dist_b(rng); }
        for (float & v : prior)  { v = 0.05f; }
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "norm_eps E=%d", E);
        check_case_vs_ggml_cpu(cfg, logits, bias, prior, 1.0f, lbl);
    }

    // 7. Extreme edge values: -INFINITY, +INFINITY, NaN (must produce strictly unique IDs and redux == bfly bit-exact)
    {
        router_cfg cfg;
        cfg.E = 64; cfg.K = 16; cfg.T = 2;
        cfg.has_bias = true; cfg.bias_on_logits = true; cfg.has_prior = false;
        cfg.with_norm = false; cfg.has_scale = false;
        std::vector<float> logits(64 * 2, -INFINITY);
        std::vector<float> bias(64, 0.0f);
        logits[5]  = std::numeric_limits<float>::quiet_NaN();
        logits[12] = INFINITY;
        logits[44] = INFINITY;
        logits[64 + 7] = std::numeric_limits<float>::quiet_NaN();
        check_case_vs_ggml_cpu(cfg, logits, bias, {}, 0.0f, "inf-nan-unique", /*check_vs_cpu_backend=*/false);
    }
}

static void test_env_defaults() {
    CHECK(ggml_cuda_router_epilogue_fuse_parse_env(nullptr, false), "router epilogue must default ON");
    CHECK(ggml_cuda_router_epilogue_fuse_parse_env("",      false), "empty env must default ON");
    CHECK(!ggml_cuda_router_epilogue_fuse_parse_env("0",    false), "=0 kill switch must disable");
    CHECK(ggml_cuda_router_epilogue_fuse_parse_env("1",     false), "=1 must enable");
    CHECK(!ggml_cuda_router_epilogue_fuse_parse_env(nullptr, ggml_defaults_legacy_str("legacy")),
          "LLAMA_DEFAULTS=legacy must disable default");
    CHECK(!ggml_cuda_router_epilogue_fuse_parse_env("",      ggml_defaults_legacy_str("LEGACY")),
          "LLAMA_DEFAULTS=LEGACY must disable default");
    CHECK(ggml_cuda_router_epilogue_fuse_parse_env("1",      ggml_defaults_legacy_str("legacy")),
          "explicit =1 must override LLAMA_DEFAULTS=legacy");
}

int main() {
    test_env_defaults();
    test_matcher();
    test_parity_and_edges();
    if (g_failures == 0) {
        printf("PASS: test-moe-router-epilogue-cpu (all structural matcher + float32 parity + edge cases passed)\n");
        return 0;
    }
    fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
    return 1;
}
