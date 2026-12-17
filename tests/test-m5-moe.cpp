// [M5-MOE] CPU test: the fused Nano expert op against the plain op chain it replaces.
//
// Plain chain (what the graph builds with LLAMA_M5_MOE_FUSED unset, per group of experts):
//     u = mul_mat_id(up, x, ids);  a = relu(16 * tanh(u / 16))^2 as scale, tanh, scale, relu, sqr;  d = mul_mat_id(down, a, ids)
//     out = rms_norm(sum_r w_r * d_r) * norm_w
// against ggml_m5_moe_experts + ggml_m5_moe_reduce (CPU reference) and against llama_m5_moe_build (the graph builder, with
// LLAMA_M5_MOE_FUSED=1: MXFP4 groups take the EXPERTS node, other formats mul_mat_id + ACT, REDUCE adds the groups).
// The plain chain cannot skip a route on the CPU (ids must be valid), so a route owned by no group gets expert 0 and weight 0
// there; the op chain gets id -1 (and the same weight).
// Checks: hot only, cold only (second group only), mixed formats, repeated experts across tokens, skipped routes, per-route
// scales, norm off, clamp reached; F32 weights compare to 1e-5, quantised weights to the Q8 activation noise of the CPU
// mul_mat_id. A hard clamp instead of tanh must FAIL the same comparison (the test has teeth).
//
// UNCOMPILED beyond g++ -fsyntax-only (the coordinator builds it: target test-m5-moe).

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "llama-m5-moe.h"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

struct m5_case {
    const char * name;
    ggml_type    type[2];   // GGML_TYPE_COUNT: group absent
    int          n_e[2];
    int          n_used, n_tok;
    int64_t      K1, F;
    bool         skip, scaled, norm, repeat, cold_only; // cold_only: every route goes to the second group
    bool         maps;      // one logical id tensor + the two F32 bucket maps instead of bucket-local ids (needs two groups)
    float        amp;
};

struct m5_group_data {
    ggml_tensor * ids = nullptr, * map = nullptr, * up = nullptr, * dn = nullptr, * rs = nullptr;
    std::vector<int32_t> id_v;      // bucket-local ids, -1 = not this group's route
};

static ggml_tensor * make_weights(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int n_e, std::mt19937 & rng) {
    ggml_tensor * w = ggml_new_tensor_3d(ctx, type, ne0, ne1, n_e);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float) ne0));
    std::vector<float> v((size_t) ggml_nelements(w));
    for (float & f : v) { f = nd(rng); }
    if (type == GGML_TYPE_F32) {
        memcpy(w->data, v.data(), v.size() * sizeof(float));
    } else {
        ggml_quantize_chunk(type, v.data(), w->data, 0, ne1 * n_e, ne0, nullptr);
    }
    return w;
}

static void compute(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 2) == GGML_STATUS_SUCCESS);
}

// rms_norm(sum_r w_r y_r) * nw from the plain ops: weights, route sum through views and adds, rms_norm, mul
static ggml_tensor * plain_tail(ggml_context * ctx, const std::vector<ggml_tensor *> & ys,
        const std::vector<ggml_tensor *> & ws, ggml_tensor * nw, float eps, int n_used) {
    ggml_tensor * acc = nullptr;
    for (size_t g = 0; g < ys.size(); ++g) {
        ggml_tensor * weighted = ggml_mul(ctx, ys[g], ws[g]);                        // [K1, R, T] * [1, R, T]
        for (int r = 0; r < n_used; ++r) {
            ggml_tensor * v = ggml_view_2d(ctx, weighted, weighted->ne[0], weighted->ne[2], weighted->nb[2], (size_t) r * weighted->nb[1]);
            acc = acc ? ggml_add(ctx, acc, v) : v;
        }
    }
    if (nw) {
        acc = ggml_mul(ctx, ggml_rms_norm(ctx, acc, eps), nw);
    }
    return acc;
}

static std::vector<float> run_case(const m5_case & c, bool hard_clamp, int variant, std::vector<float> * plain_out) {
    // variant 0: plain chain; 1: ggml_m5_moe_experts + reduce; 2: llama_m5_moe_build
    const size_t mem = 256u << 20;
    ggml_context * ctx = ggml_init({ mem, nullptr, false });
    CHECK(ctx != nullptr);
    std::mt19937 rng(2026);
    const int n_groups = c.type[1] == GGML_TYPE_COUNT ? 1 : 2;

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K1, c.n_tok);
    {
        std::uniform_real_distribution<float> ud(-c.amp, c.amp);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) { ((float *) x->data)[i] = ud(rng); }
    }

    m5_group_data g[2];
    const int n_all = c.n_e[0] + (n_groups > 1 ? c.n_e[1] : 0);
    std::vector<float> w_v((size_t) c.n_used * c.n_tok);
    {
        std::uniform_real_distribution<float> ud(0.1f, 0.6f);
        for (float & f : w_v) { f = ud(rng); }
    }
    for (int gi = 0; gi < n_groups; ++gi) {
        g[gi].id_v.assign((size_t) c.n_used * c.n_tok, -1);
    }
    std::vector<int> first;
    for (int t = 0; t < c.n_tok; ++t) {
        std::vector<int> pool(n_all);
        for (int i = 0; i < n_all; ++i) { pool[i] = i; }
        if (c.cold_only) { pool.erase(pool.begin(), pool.begin() + c.n_e[0]); }
        std::shuffle(pool.begin(), pool.end(), rng);
        if (c.repeat) {
            if (t == 0) { first = pool; } else { pool = first; std::swap(pool[c.n_used - 1], pool[(t * 5) % pool.size()]); }
        }
        for (int r = 0; r < c.n_used; ++r) {
            const size_t k = (size_t) t * c.n_used + r;
            if (c.skip && r == c.n_used - 1 && t % 2 == 0) { w_v[k] = 0.0f; continue; }
            const int e = pool[r];
            if (e < c.n_e[0]) { g[0].id_v[k] = e; } else { g[1].id_v[k] = e - c.n_e[0]; }
        }
    }
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, c.n_used, c.n_tok);
    memcpy(w->data, w_v.data(), w_v.size() * sizeof(float));
    ggml_tensor * nw = nullptr;
    if (c.norm) {
        nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.K1);
        std::uniform_real_distribution<float> ud(0.5f, 1.5f);
        for (int64_t i = 0; i < c.K1; ++i) { ((float *) nw->data)[i] = ud(rng); }
    }
    ggml_tensor * ids_logical = nullptr;
    if (c.maps) {
        ids_logical = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, c.n_tok);
        for (size_t k = 0; k < w_v.size(); ++k) {
            const int32_t a = g[0].id_v[k], b = g[1].id_v[k];
            ((int32_t *) ids_logical->data)[k] = a >= 0 ? a : (b >= 0 ? c.n_e[0] + b : -1);
        }
    }
    for (int gi = 0; gi < n_groups; ++gi) {
        g[gi].ids = ids_logical ? ids_logical : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, c.n_tok);
        if (c.maps) {
            g[gi].map = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_all + 1);
            for (int e = 0; e <= n_all; ++e) {
                const bool mine = e < n_all && ((e < c.n_e[0]) == (gi == 0));
                ((float *) g[gi].map->data)[e] = mine ? (float) (gi == 0 ? e : e - c.n_e[0]) : -1.0f;
            }
        } else {
            memcpy(g[gi].ids->data, g[gi].id_v.data(), g[gi].id_v.size() * sizeof(int32_t));
        }
        g[gi].up = make_weights(ctx, c.type[gi], c.K1, c.F, c.n_e[gi], rng);
        g[gi].dn = make_weights(ctx, c.type[gi], c.F, c.K1, c.n_e[gi], rng);
        if (c.scaled) {
            g[gi].rs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.n_used, c.n_tok, 2);
            std::uniform_real_distribution<float> ud(0.5f, 2.0f);
            for (int64_t i = 0; i < ggml_nelements(g[gi].rs); ++i) { ((float *) g[gi].rs->data)[i] = ud(rng); }
        }
    }
    const float eps = 1e-5f, limit = 16.0f;
    ggml_tensor * out = nullptr;

    if (variant == 0) {
        std::vector<ggml_tensor *> ys, ws;
        ggml_tensor * x3 = ggml_reshape_3d(ctx, x, c.K1, 1, c.n_tok);
        for (int gi = 0; gi < n_groups; ++gi) {
            // placeholder expert 0 for routes of the other group / skipped routes, weight 0 there
            ggml_tensor * ids_p = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, c.n_tok);
            ggml_tensor * w_g   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, c.n_used, c.n_tok);
            for (size_t k = 0; k < w_v.size(); ++k) {
                const bool mine = g[gi].id_v[k] >= 0;
                ((int32_t *) ids_p->data)[k] = mine ? g[gi].id_v[k] : 0;
                ((float *) w_g->data)[k] = mine ? w_v[k] : 0.0f;
            }
            ggml_tensor * u = ggml_mul_mat_id(ctx, g[gi].up, x3, ids_p);
            if (g[gi].rs) {
                u = ggml_mul(ctx, u, ggml_view_3d(ctx, g[gi].rs, 1, c.n_used, c.n_tok, g[gi].rs->nb[0], g[gi].rs->nb[1], 0));
            }
            ggml_tensor * a;
            if (hard_clamp) {
                a = ggml_sqr(ctx, ggml_relu(ctx, ggml_clamp(ctx, u, -limit, limit)));              // the wrong clamp
            } else {
                a = ggml_sqr(ctx, ggml_relu(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 1.0f / limit)), limit)));
            }
            ggml_tensor * d = ggml_mul_mat_id(ctx, g[gi].dn, a, ids_p);
            if (g[gi].rs) {
                d = ggml_mul(ctx, d, ggml_view_3d(ctx, g[gi].rs, 1, c.n_used, c.n_tok, g[gi].rs->nb[0], g[gi].rs->nb[1], g[gi].rs->nb[2]));
            }
            ys.push_back(d);
            ws.push_back(w_g);
        }
        out = plain_tail(ctx, ys, ws, nw, eps, c.n_used);
    } else if (variant == 1) {
        const ggml_m5_moe_group a = { g[0].ids, g[0].map, g[0].up, g[0].dn, g[0].rs };
        const ggml_m5_moe_group b = n_groups > 1 ? ggml_m5_moe_group{ g[1].ids, g[1].map, g[1].up, g[1].dn, g[1].rs } : ggml_m5_moe_group{};
        ggml_tensor * y = ggml_m5_moe_experts(ctx, x, &a, n_groups > 1 ? &b : nullptr, limit);
        out = ggml_m5_moe_reduce(ctx, y, nullptr, w, nw, eps);
    } else {
        llama_m5_moe_group lg[2];
        for (int gi = 0; gi < n_groups; ++gi) { lg[gi] = { g[gi].ids, g[gi].map, g[gi].up, g[gi].dn, g[gi].rs, false }; } // CPU mul_mat_id skips id < 0 for every type
        out = llama_m5_moe_build(ctx, x, lg, n_groups, w, nw, eps, limit);
        CHECK(out != nullptr);
    }
    compute(ctx, out);
    std::vector<float> r((const float *) out->data, (const float *) out->data + ggml_nelements(out));
    GGML_UNUSED(plain_out);
    ggml_free(ctx);
    return r;
}

static double max_rel(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double mx = 0.0, d = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { // std::max would drop a NaN and report zero error
            fprintf(stderr, "non-finite value at %zu: %g vs %g\n", i, (double) a[i], (double) b[i]);
            return INFINITY;
        }
        mx = std::max(mx, (double) std::fabs(b[i]));
        d  = std::max(d, (double) std::fabs(a[i] - b[i]));
    }
    return d / (mx > 0.0 ? mx : 1.0);
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// OFF: the builder returns nullptr and builds no node; a native TQ group on the plain path (its mul_mat_id kernel does not
// skip id < 0) is refused when masked. Run in its own process (the switch is read once): `test-m5-moe --off`.
static void test_off() {
    ggml_context * ctx = ggml_init({ 16u << 20, nullptr, true });
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 3, 2);
    llama_m5_moe_group g;
    g.ids = ids; g.up = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 64, 128, 4); g.down = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 128, 64, 4);
    CHECK(llama_m5_moe_build(ctx, x, &g, 1, w, nullptr, 1e-5f, 16.0f) == nullptr);
    ggml_free(ctx);
}

static void test_tq_refused() {
    ggml_context * ctx = ggml_init({ 16u << 20, nullptr, true });
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 3, 2);
    llama_m5_moe_group g;
    g.ids = ids; g.up = ggml_new_tensor_3d(ctx, GGML_TYPE_TQ4_1S, 256, 256, 4); g.down = ggml_new_tensor_3d(ctx, GGML_TYPE_TQ4_1S, 256, 256, 4);
    CHECK(llama_m5_moe_build(ctx, x, &g, 1, w, nullptr, 1e-5f, 16.0f) == nullptr);   // masked (default): refused
    g.masked = false;
    CHECK(llama_m5_moe_build(ctx, x, &g, 1, w, nullptr, 1e-5f, 16.0f) != nullptr);   // the caller vouches for no -1: plain chain
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--off") == 0) {
        set_env("LLAMA_M5_MOE_FUSED", "0");
        test_off();
        printf(failures == 0 ? "OFF PASS\n" : "%d FAILED\n", failures);
        return failures == 0 ? 0 : 1;
    }
    set_env("LLAMA_M5_MOE_FUSED", "1"); // read once, on the first llama_m5_moe_fused_enabled()
    test_tq_refused();
    const ggml_type CNT = GGML_TYPE_COUNT, F32 = GGML_TYPE_F32, MX = GGML_TYPE_MXFP4, Q8 = GGML_TYPE_Q8_0;
    const m5_case cases[] = {
        // name                       types         n_e      R  T   K1   F    skip   scaled norm   repeat cold   maps  amp
        { "hot only f32",             { F32, CNT }, { 6, 0 }, 3, 2,  64, 128, false, false, true,  false, false, false, 1.0f },
        { "cold only (2nd group)",    { F32, F32 }, { 3, 6 }, 3, 2,  64, 128, false, false, true,  false, true,  false, 1.0f },
        { "two groups f32",           { F32, F32 }, { 4, 4 }, 4, 3,  64, 128, false, false, true,  false, false, false, 1.0f },
        { "repeated experts",         { F32, F32 }, { 3, 2 }, 3, 6,  64, 128, false, false, true,  true,  false, false, 1.0f },
        { "skipped routes",           { F32, F32 }, { 4, 4 }, 4, 4,  64, 128, true,  false, true,  false, false, false, 1.0f },
        { "per-route scales",         { F32, F32 }, { 4, 4 }, 3, 3,  64, 128, false, true,  true,  false, false, false, 1.0f },
        { "no norm",                  { F32, F32 }, { 4, 4 }, 3, 2,  64, 128, false, false, false, false, false, false, 1.0f },
        { "clamp reached",            { F32, F32 }, { 4, 4 }, 3, 2,  64, 128, false, false, true,  false, false, false, 40.0f },
        { "prefill size",             { F32, F32 }, { 5, 5 }, 4, 24, 64, 128, true,  true,  true,  true,  false, false, 3.0f },
        { "mxfp4 + q8_0 mixed",       { MX,  Q8  }, { 4, 4 }, 3, 3,  64, 128, false, false, true,  false, false, false, 1.0f },
        { "bucket maps in the op",    { F32, F32 }, { 4, 4 }, 3, 3,  64, 128, true,  true,  true,  true,  false, true,  1.0f },
        { "24 tokens on one expert",  { F32, CNT }, { 1, 0 }, 1, 24, 64, 128, false, false, true,  true,  false, false, 1.0f },
        { "mxfp4 only",               { MX,  CNT }, { 8, 0 }, 4, 5,  64, 128, true,  true,  true,  true,  false, false, 4.0f },
    };
    for (const m5_case & c : cases) {
        const bool exact = c.type[0] == F32 && (c.type[1] == F32 || c.type[1] == CNT);
        const double tol = exact ? 1e-5 : 6e-2;
        const std::vector<float> plain = run_case(c, false, 0, nullptr);
        const std::vector<float> op    = run_case(c, false, 1, nullptr);
        const std::vector<float> built = run_case(c, false, 2, nullptr);
        const double e1 = max_rel(op, plain), e2 = max_rel(built, plain);
        printf("%-28s op vs plain %.3e   builder vs plain %.3e   (tol %.0e)\n", c.name, e1, e2, tol);
        CHECK(e1 < tol);
        CHECK(e2 < tol);
        if (c.amp >= 40.0f && exact) {
            // teeth: a hard clamp in the plain chain must NOT match the op chain once the clamp is reached
            const std::vector<float> bad = run_case(c, true, 0, nullptr);
            const double e3 = max_rel(op, bad);
            printf("%-28s op vs HARD-CLAMP plain %.3e (must be far above %.0e)\n", c.name, e3, tol);
            CHECK(e3 > 100.0 * tol);
        }
    }
    printf(failures == 0 ? "ALL PASS\n" : "%d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
