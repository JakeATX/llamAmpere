// [M5-WIRE-MOE] CPU test of the graph-side helpers behind LLAMA_M5_RES_FUSED / LLAMA_M5_MOE_FUSED.
//  1. a multi-token read of the fused residual is a strided view of the op result; llama_m5_res_rows must make it contiguous and
//     the rows copied one after the other (what the NextN host extraction does) must equal the plain graph's normalized reads
//  2. the fused MoE needs an F32 contiguous norm of the exact width (F16 / BF16 / views / wrong width keep the plain graph)
//  3. both switches default off: the builders return the plain path (nullptr) without the environment variables
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "llama-m5-moe.h"
#include "models/m5-res-graph.h"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

static void fill(ggml_tensor * t, std::mt19937 & g, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(ggml_nelements(t));
    for (auto & x : v) { x = d(g); }
    memcpy(t->data, v.data(), v.size() * sizeof(float));
}

int main() {
    // 3: switches off by default (this process has neither variable set)
    CHECK(!llama_m5_moe_fused_enabled());
    CHECK(!llama_m5_res_fused_enabled());

    const int64_t E = 96, T = 3;
    ggml_init_params ip = { 256u * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::mt19937 g(7);

    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_tensor * upd   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    ggml_tensor * mix   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 3);
    ggml_tensor * ws    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    ggml_tensor * rd    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    ggml_tensor * gam   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
    fill(x, g, -1, 1); fill(upd, g, -1, 1); fill(mix, g, 0.2f, 1.0f); fill(ws, g, 0.1f, 1.5f); fill(rd, g, 0.1f, 1.0f); fill(gam, g, 0.5f, 1.5f);

    // fused: write the update, read once (head-style read)
    llama_m5_res_fused res(ctx, x, 1e-5f);
    ggml_tensor * r0 = nullptr, * r1 = nullptr;
    res.write_read(mix, ws, upd, { rd, gam }, nullptr, &r0, &r1);
    CHECK(!ggml_is_contiguous(r0));                       // the view of a multi-token result is strided
    ggml_tensor * rows = llama_m5_res_rows(ctx, r0);
    CHECK(ggml_is_contiguous(rows) && rows != r0);
    CHECK(llama_m5_res_rows(ctx, rows) == rows);          // contiguous input: no copy
    CHECK(llama_m5_res_rows(ctx, nullptr) == nullptr);

    // plain chain written from the reference: S'[o] = sum_i mix[o][i] S[i] + w[o] u ; read = rms_norm(sum_s rd[s] S'[s]) * gamma
    ggml_tensor * st  = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, x, 1, E * T), 3, E * T, 1, 1);
    ggml_tensor * st2 = ggml_add(ctx, ggml_mul_mat(ctx, mix, st), ggml_mul_mat(ctx, ggml_reshape_2d(ctx, ws, 1, 3), ggml_reshape_2d(ctx, upd, 1, E * T)));
    ggml_tensor * sum = ggml_mul_mat(ctx, rd, st2);
    ggml_tensor * ref = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, sum, E, T), 1e-5f), gam);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, rows);
    ggml_build_forward_expand(gf, ref);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 2) == GGML_STATUS_SUCCESS);

    // the NextN host extraction copies consecutive rows of a contiguous tensor: emulate exactly that
    std::vector<float> got(E * T), want(E * T);
    memcpy(got.data(), rows->data, got.size() * sizeof(float));
    memcpy(want.data(), ref->data, want.size() * sizeof(float));
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK(std::isfinite(got[i]) && std::isfinite(want[i])); // a NaN must fail, not be skipped by max()
        worst = std::max(worst, (double) std::fabs(got[i] - want[i]));
    }
    printf("rows copied one after the other vs plain reads: max abs diff %.3g\n", worst);
    CHECK(worst < 1e-4);
    // the strided view read as consecutive bytes (the bug) must differ for rows >= 1: the test has teeth
    std::vector<float> raw(E * T);
    memcpy(raw.data(), r0->data, raw.size() * sizeof(float)); // reads the first E*T floats of the parent
    double bad = 0;
    for (int64_t i = E; i < E * T; ++i) { bad = std::max(bad, (double) std::fabs(raw[i] - want[i])); }
    CHECK(bad > 1e-2);

    // 2: norm validator
    ggml_tensor * n32  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 768);
    ggml_tensor * n16  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 768);
    ggml_tensor * nbf  = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, 768);
    ggml_tensor * nbig = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1536);
    ggml_tensor * nvw  = ggml_view_1d(ctx, nbig, 768, 0);
    ggml_tensor * nstr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 768, 2);
    CHECK(llama_m5_moe_norm_ok(n32, 768));
    CHECK(!llama_m5_moe_norm_ok(n16, 768));
    CHECK(!llama_m5_moe_norm_ok(nbf, 768));
    CHECK(!llama_m5_moe_norm_ok(n32, 769));
    CHECK(!llama_m5_moe_norm_ok(nullptr, 768));
    CHECK(llama_m5_moe_norm_ok(nvw, 768));                // a contiguous F32 view of the right width is fine
    CHECK(!llama_m5_moe_norm_ok(nstr, 768));              // two rows

    // eps validator (the constructors assert; the loader rejects bad metadata): finite and non-negative only
    CHECK(llama_m5_eps_ok(0.0f) && llama_m5_eps_ok(1e-5f));
    CHECK(!llama_m5_eps_ok(-1.0f) && !llama_m5_eps_ok(NAN) && !llama_m5_eps_ok(INFINITY));
    // buffer types: a tensor without a buffer, or a CPU buffer, is never a fused-expert candidate
    const ggml_tensor * hosts[2] = { n32, n32 };
    CHECK(!llama_m5_moe_same_cuda_buft(hosts, 2));
    CHECK(!llama_m5_moe_same_cuda_buft(hosts, 0));

    ggml_free(ctx);
    if (failures) { fprintf(stderr, "test-m5-wire: %d failure(s)\n", failures); return 1; }
    printf("test-m5-wire: OK\n");
    return 0;
}
