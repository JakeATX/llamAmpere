// CPU unit test for LLAMA_MOE_ROUTE_LOG: the custom op copies the weights through unchanged and accumulates
// hits / sum(w) / sum(w^2) per layer and expert (strided ids, skipped negative ids), and the JSON dump round-trips.
#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/llama-moe-routelog.h"

#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, m); return 1; } } while (0)

int main() {
    const int64_t E = 8, K = 3, T = 5;
    const char * path = "test-moe-routelog.json";
    remove(path);
    setenv("LLAMA_MOE_ROUTE_LOG", path, 1);
    CHECK(llama_moe_routelog_enabled(), "env enables log");

    ggml_init_params ip = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    // ids come from a wider [E, T] i32 tensor viewed as [K, T] (row stride E*4), like argsort_top_k output
    ggml_tensor * ids_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, E, T);
    ggml_tensor * ids = ggml_view_2d(ctx, ids_full, K, T, ids_full->nb[1], 0);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, T);
    std::vector<int32_t> id_ref(K * T); std::vector<float> w_ref(K * T);
    for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) {
        int32_t id = (int32_t) ((t * 3 + k * 2) % E);
        if (t == 4 && k == 2) id = -1;                      // masked route must be skipped
        ((int32_t *) ids_full->data)[t * E + k] = id;
        float wv = 0.1f + 0.05f * (float) (k + t);
        ((float *) w->data)[t * K + k] = wv;
        id_ref[t * K + k] = id; w_ref[t * K + k] = wv;
    }
    ggml_tensor * out = ggml_map_custom2(ctx, w, ids, llama_moe_routelog_op, 1, llama_moe_routelog_pack(7, E));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute");
    for (int64_t i = 0; i < K * T; ++i) CHECK(((float *) out->data)[i] == w_ref[i], "weights copied through unchanged");

    // run a second time (accumulation) and compare with a reference
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute 2");
    std::vector<uint64_t> hits(E, 0); std::vector<double> ws(E, 0), w2(E, 0);
    for (int rep = 0; rep < 2; ++rep) for (int64_t i = 0; i < K * T; ++i) {
        if (id_ref[i] < 0) continue;
        hits[id_ref[i]]++; ws[id_ref[i]] += w_ref[i]; w2[id_ref[i]] += (double) w_ref[i] * w_ref[i];
    }
    auto & L = llama_moe_routelog::get().layers.at(7);
    CHECK(L.n_expert == E && L.tokens == (uint64_t) (2 * T), "dims / tokens");
    for (int64_t e = 0; e < E; ++e) {
        CHECK(L.hits[e] == hits[e], "hits");
        CHECK(std::fabs(L.wsum[e] - ws[e]) < 1e-9 && std::fabs(L.w2sum[e] - w2[e]) < 1e-9, "weight sums");
    }
    uint64_t tot = 0; for (auto h : L.hits) tot += h;
    CHECK(tot == (uint64_t) (2 * (K * T - 1)), "total hits excludes the masked route");

    llama_moe_routelog::get().dump();
    FILE * f = fopen(path, "r");
    CHECK(f != nullptr, "dump file exists");
    char buf[4096]; size_t n = fread(buf, 1, sizeof(buf) - 1, f); buf[n] = 0; fclose(f);
    CHECK(strstr(buf, "\"7\":{\"n_expert\":8,\"tokens\":10,\"hits\":[") != nullptr, "json header for layer 7");
    ggml_free(ctx);
    remove(path);
    printf("test-moe-routelog OK\n");
    return 0;
}
