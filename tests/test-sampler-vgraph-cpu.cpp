// Pure-CPU regression test verifying per-graph backend sampler input isolation
// when multiple allocated graphs (VGRAPH slots) share one stateful sampler instance.

#include "llama.h"
#include "llama-sampler.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

struct test_graph {
    ggml_context *        ctx = nullptr;
    ggml_cgraph *         gf  = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         logits = nullptr;

    ~test_graph() {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

static bool init_test_graph(test_graph & g, int64_t n_vocab, int64_t n_rows) {
    const size_t max_nodes = 256;
    ggml_init_params params = {
        /*.mem_size   =*/ max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    g.ctx = ggml_init(params);
    if (!g.ctx) {
        return false;
    }
    g.gf = ggml_new_graph_custom(g.ctx, max_nodes, false);
    g.logits = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, n_vocab, n_rows);
    ggml_set_name(g.logits, "logits");
    return g.gf != nullptr && g.logits != nullptr;
}

static bool alloc_test_graph(test_graph & g) {
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    g.buf = ggml_backend_alloc_ctx_tensors_from_buft(g.ctx, buft);
    return g.buf != nullptr;
}

static int test_dist_multi_graph() {
    const uint32_t seed = 42;
    llama_sampler * smpl = llama_sampler_init_dist(seed);
    CHECK(smpl != nullptr);

    test_graph g3, g4;
    CHECK(init_test_graph(g3, 16, 3));
    CHECK(init_test_graph(g4, 16, 4));

    // Apply to g4 first, then g3 (matches VGRAPH building slot 35 then slot 2, or vice versa).
    {
        llama_sampler_backend_graph_scope scope(g4.gf);
        smpl->iface->backend_reset(smpl);
        llama_sampler_data d4 = { g4.logits, nullptr, nullptr, nullptr };
        smpl->iface->backend_apply(smpl, g4.ctx, g4.gf, &d4);
        CHECK(d4.sampled != nullptr);
    }
    {
        llama_sampler_backend_graph_scope scope(g3.gf);
        smpl->iface->backend_reset(smpl);
        llama_sampler_data d3 = { g3.logits, nullptr, nullptr, nullptr };
        smpl->iface->backend_apply(smpl, g3.ctx, g3.gf, &d3);
        CHECK(d3.sampled != nullptr);
    }

    CHECK(alloc_test_graph(g4));
    CHECK(alloc_test_graph(g3));

    ggml_tensor * u3 = ggml_get_tensor(g3.ctx, "uniform");
    ggml_tensor * u4 = ggml_get_tensor(g4.ctx, "uniform");
    CHECK(u3 != nullptr && u4 != nullptr);
    CHECK(ggml_nelements(u3) == 3);
    CHECK(ggml_nelements(u4) == 4);

    const float canary = -999.0f;
    std::vector<float> init3(3, canary), init4(4, canary);
    ggml_backend_tensor_set(u3, init3.data(), 0, init3.size() * sizeof(float));
    ggml_backend_tensor_set(u4, init4.data(), 0, init4.size() * sizeof(float));

    std::mt19937 ref_rng(seed);
    std::uniform_real_distribution<double> ref_dist(0.0, 1.0);

    // 1. Set input for g4 while g3 was built last -> must update u4 (4 draws) and NOT touch u3!
    {
        llama_sampler_backend_graph_scope scope(g4.gf);
        smpl->iface->backend_set_input(smpl);
    }
    std::vector<float> got3(3), got4(4);
    ggml_backend_tensor_get(u3, got3.data(), 0, got3.size() * sizeof(float));
    ggml_backend_tensor_get(u4, got4.data(), 0, got4.size() * sizeof(float));
    for (int i = 0; i < 3; ++i) {
        CHECK(got3[i] == canary);
    }
    for (int i = 0; i < 4; ++i) {
        const float exp = (float) ref_dist(ref_rng);
        CHECK(got4[i] == exp);
    }

    // 2. Switch to g3 -> must update u3 (3 draws) and NOT touch u4!
    ggml_backend_tensor_set(u4, init4.data(), 0, init4.size() * sizeof(float));
    {
        llama_sampler_backend_graph_scope scope(g3.gf);
        smpl->iface->backend_set_input(smpl);
    }
    ggml_backend_tensor_get(u3, got3.data(), 0, got3.size() * sizeof(float));
    ggml_backend_tensor_get(u4, got4.data(), 0, got4.size() * sizeof(float));
    for (int i = 0; i < 4; ++i) {
        CHECK(got4[i] == canary);
    }
    for (int i = 0; i < 3; ++i) {
        const float exp = (float) ref_dist(ref_rng);
        CHECK(got3[i] == exp);
    }

    // 3. Scoped backend_reset on g4 must NOT evict g3!
    {
        llama_sampler_backend_graph_scope scope(g4.gf);
        smpl->iface->backend_reset(smpl);
    }
    ggml_backend_tensor_set(u3, init3.data(), 0, init3.size() * sizeof(float));
    {
        llama_sampler_backend_graph_scope scope(g3.gf);
        smpl->iface->backend_set_input(smpl);
    }
    ggml_backend_tensor_get(u3, got3.data(), 0, got3.size() * sizeof(float));
    for (int i = 0; i < 3; ++i) {
        const float exp = (float) ref_dist(ref_rng);
        CHECK(got3[i] == exp);
    }

    llama_sampler_free(smpl);
    return 0;
}

static int test_logit_bias_multi_graph() {
    const llama_logit_bias biases[2] = { { 3, -1.5f }, { 11, 2.25f } };
    llama_sampler * smpl = llama_sampler_init_logit_bias(16, 2, biases);
    CHECK(smpl != nullptr);

    test_graph g3, g4;
    CHECK(init_test_graph(g3, 16, 3));
    CHECK(init_test_graph(g4, 16, 4));

    // Do not call backend_init so dev_* stays null and graph-input fallback tensors are exercised.
    {
        llama_sampler_backend_graph_scope scope(g4.gf);
        smpl->iface->backend_reset(smpl);
        llama_sampler_data d4 = { g4.logits, nullptr, nullptr, nullptr };
        smpl->iface->backend_apply(smpl, g4.ctx, g4.gf, &d4);
    }
    {
        llama_sampler_backend_graph_scope scope(g3.gf);
        smpl->iface->backend_reset(smpl);
        llama_sampler_data d3 = { g3.logits, nullptr, nullptr, nullptr };
        smpl->iface->backend_apply(smpl, g3.ctx, g3.gf, &d3);
    }

    CHECK(alloc_test_graph(g4));
    CHECK(alloc_test_graph(g3));

    ggml_tensor * b3 = ggml_get_tensor(g3.ctx, "logit_bias");
    ggml_tensor * i3 = ggml_get_tensor(g3.ctx, "logit_idxs");
    ggml_tensor * b4 = ggml_get_tensor(g4.ctx, "logit_bias");
    ggml_tensor * i4 = ggml_get_tensor(g4.ctx, "logit_idxs");
    CHECK(b3 && i3 && b4 && i4);

    const float b_canary[2]   = { -777.0f, -777.0f };
    const int32_t i_canary[2] = { -1, -1 };
    ggml_backend_tensor_set(b3, b_canary, 0, sizeof(b_canary));
    ggml_backend_tensor_set(i3, i_canary, 0, sizeof(i_canary));
    ggml_backend_tensor_set(b4, b_canary, 0, sizeof(b_canary));
    ggml_backend_tensor_set(i4, i_canary, 0, sizeof(i_canary));

    {
        llama_sampler_backend_graph_scope scope(g4.gf);
        smpl->iface->backend_set_input(smpl);
    }
    float got_b3[2], got_b4[2];
    int32_t got_i3[2], got_i4[2];
    ggml_backend_tensor_get(b3, got_b3, 0, sizeof(got_b3));
    ggml_backend_tensor_get(i3, got_i3, 0, sizeof(got_i3));
    ggml_backend_tensor_get(b4, got_b4, 0, sizeof(got_b4));
    ggml_backend_tensor_get(i4, got_i4, 0, sizeof(got_i4));
    CHECK(got_b3[0] == -777.0f && got_b3[1] == -777.0f);
    CHECK(got_i3[0] == -1 && got_i3[1] == -1);
    CHECK(got_b4[0] == -1.5f && got_b4[1] == 2.25f);
    CHECK(got_i4[0] == 3 && got_i4[1] == 11);

    // Scoped reset of g4 leaves g3 working
    {
        llama_sampler_backend_graph_scope scope(g4.gf);
        smpl->iface->backend_reset(smpl);
    }
    {
        llama_sampler_backend_graph_scope scope(g3.gf);
        smpl->iface->backend_set_input(smpl);
    }
    ggml_backend_tensor_get(b3, got_b3, 0, sizeof(got_b3));
    ggml_backend_tensor_get(i3, got_i3, 0, sizeof(got_i3));
    CHECK(got_b3[0] == -1.5f && got_b3[1] == 2.25f);
    CHECK(got_i3[0] == 3 && got_i3[1] == 11);

    llama_sampler_free(smpl);
    return 0;
}

static int test_penalties_multi_graph() {
    llama_sampler * smpl = llama_sampler_init_penalties(16, 4, 1.1f, 0.2f, 0.1f);
    CHECK(smpl != nullptr);
    llama_sampler_accept(smpl, 5);
    llama_sampler_accept(smpl, 7);
    llama_sampler_accept(smpl, 5);

    test_graph g1, g2;
    CHECK(init_test_graph(g1, 16, 1));
    CHECK(init_test_graph(g2, 16, 1));

    // Provide candidates to exercise the non-rows inp_token_ids/inp_counts path deterministically.
    ggml_tensor * c1 = ggml_new_tensor_1d(g1.ctx, GGML_TYPE_I32, 16);
    ggml_tensor * c2 = ggml_new_tensor_1d(g2.ctx, GGML_TYPE_I32, 16);
    CHECK(c1 != nullptr && c2 != nullptr);

    {
        llama_sampler_backend_graph_scope scope(g2.gf);
        smpl->iface->backend_reset(smpl);
        llama_sampler_data d2 = { g2.logits, nullptr, nullptr, c2 };
        smpl->iface->backend_apply(smpl, g2.ctx, g2.gf, &d2);
    }
    {
        llama_sampler_backend_graph_scope scope(g1.gf);
        smpl->iface->backend_reset(smpl);
        llama_sampler_data d1 = { g1.logits, nullptr, nullptr, c1 };
        smpl->iface->backend_apply(smpl, g1.ctx, g1.gf, &d1);
    }

    CHECK(alloc_test_graph(g2));
    CHECK(alloc_test_graph(g1));

    ggml_tensor * t1 = ggml_get_tensor(g1.ctx, "penalties_token_ids");
    ggml_tensor * k1 = ggml_get_tensor(g1.ctx, "penalties_counts");
    ggml_tensor * t2 = ggml_get_tensor(g2.ctx, "penalties_token_ids");
    ggml_tensor * k2 = ggml_get_tensor(g2.ctx, "penalties_counts");
    CHECK(t1 && k1 && t2 && k2);

    const int32_t canary[4] = { -42, -42, -42, -42 };
    ggml_backend_tensor_set(t1, canary, 0, sizeof(canary));
    ggml_backend_tensor_set(k1, canary, 0, sizeof(canary));
    ggml_backend_tensor_set(t2, canary, 0, sizeof(canary));
    ggml_backend_tensor_set(k2, canary, 0, sizeof(canary));

    {
        llama_sampler_backend_graph_scope scope(g2.gf);
        smpl->iface->backend_set_input(smpl);
    }
    int32_t got_t1[4], got_k1[4], got_t2[4], got_k2[4];
    ggml_backend_tensor_get(t1, got_t1, 0, sizeof(got_t1));
    ggml_backend_tensor_get(k1, got_k1, 0, sizeof(got_k1));
    ggml_backend_tensor_get(t2, got_t2, 0, sizeof(got_t2));
    ggml_backend_tensor_get(k2, got_k2, 0, sizeof(got_k2));
    for (int i = 0; i < 4; ++i) {
        CHECK(got_t1[i] == -42 && got_k1[i] == -42);
    }
    // Sorted active entries: (5, count=2), (7, count=1), then filler (0, count=0), (0, count=0)
    CHECK(got_t2[0] == 5 && got_k2[0] == 2);
    CHECK(got_t2[1] == 7 && got_k2[1] == 1);
    CHECK(got_k2[2] == 0 && got_k2[3] == 0);

    // Scoped reset of g2 leaves g1 working
    {
        llama_sampler_backend_graph_scope scope(g2.gf);
        smpl->iface->backend_reset(smpl);
    }
    {
        llama_sampler_backend_graph_scope scope(g1.gf);
        smpl->iface->backend_set_input(smpl);
    }
    ggml_backend_tensor_get(t1, got_t1, 0, sizeof(got_t1));
    ggml_backend_tensor_get(k1, got_k1, 0, sizeof(got_k1));
    CHECK(got_t1[0] == 5 && got_k1[0] == 2);
    CHECK(got_t1[1] == 7 && got_k1[1] == 1);
    CHECK(got_k1[2] == 0 && got_k1[3] == 0);

    llama_sampler_free(smpl);
    return 0;
}

int main() {
    if (test_dist_multi_graph() != 0) {
        return 1;
    }
    if (test_logit_bias_multi_graph() != 0) {
        return 1;
    }
    if (test_penalties_multi_graph() != 0) {
        return 1;
    }
    std::printf("test-sampler-vgraph-cpu: ALL PASSED\n");
    return 0;
}
