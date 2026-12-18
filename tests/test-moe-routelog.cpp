// CPU unit test for LLAMA_MOE_ROUTE_LOG: the production hook function adds a pass-through node only for the primary DeepSeek 4.1
// router call when logging is on; the op accumulates hits / sum(w) / sum(w^2) per layer and expert (strided ids, masked ids
// skipped); reset() forgets counts; the serialized arrays are parsed back and compared with independently computed values;
// llama-graph.cpp still contains the production hook call.
#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/llama-moe-routelog.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, m); return 1; } } while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// numbers of the array `key` inside the object of layer `il` in the dump text
static std::vector<double> parse_arr(const std::string & txt, int il, const char * key) {
    const size_t l = txt.find("\"" + std::to_string(il) + "\":{");
    std::vector<double> v;
    if (l == std::string::npos) return v;
    size_t p = txt.find(std::string("\"") + key + "\":[", l);
    if (p == std::string::npos) return v;
    p = txt.find('[', p) + 1;
    const size_t e = txt.find(']', p);
    std::stringstream ss(txt.substr(p, e - p));
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(atof(tok.c_str()));
    return v;
}

int main() {
    const int64_t E = 8, K = 3, T = 5;
    const char * path = "test-moe-routelog.json";
    remove(path);
    set_env("LLAMA_MOE_ROUTE_LOG", path);
    CHECK(llama_moe_routelog::get().enabled(), "env enables the log");

    ggml_init_params ip = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * ids_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, E, T);
    ggml_tensor * ids = ggml_view_2d(ctx, ids_full, K, T, ids_full->nb[1], 0);   // like argsort_top_k output (row stride E*4)
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, T);
    std::vector<int32_t> id_ref(K * T); std::vector<float> w_ref(K * T);
    for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) {
        int32_t id = (int32_t) ((t * 3 + k * 2) % E);
        if (t == 4 && k == 2) id = -1;                      // masked route must be skipped
        ((int32_t *) ids_full->data)[t * E + k] = id;
        const float wv = 0.1f + 0.05f * (float) (k + t);
        ((float *) w->data)[t * K + k] = wv;
        id_ref[t * K + k] = id; w_ref[t * K + k] = wv;
    }

    llama_moe_routelog_ctx rcA, rcB;   // two contexts
    int extra_reps = 0;
    // production hook: off for non-primary / non-deepseek41 calls and when the logger is off, on otherwise
    llama_moe_routelog off;   // empty path = disabled
    CHECK(llama_moe_routelog_hook(ctx, w, ids, 7, E, true, &rcA, off) == w, "disabled logger: no node");
    CHECK(llama_moe_routelog_hook(ctx, w, ids, 7, E, false, &rcA) == w, "not eligible: no node");
    // eligibility truth table (arch is deepseek41, ids not supplied, no defer-reduce, no weight override)
    CHECK(llama_moe_routelog_primary_call(true, true, false, true), "primary deepseek41 call is eligible");
    CHECK(!llama_moe_routelog_primary_call(false, true, false, true), "other arch not eligible");
    CHECK(!llama_moe_routelog_primary_call(true, false, false, true), "supplied ids (bucket/bank inner call) not eligible");
    CHECK(!llama_moe_routelog_primary_call(true, true, true, true), "deferred-reduce call not eligible");
    CHECK(!llama_moe_routelog_primary_call(true, true, false, false), "weight override not eligible");
    ggml_tensor * out = llama_moe_routelog_hook(ctx, w, ids, 7, E, true, &rcA);
    CHECK(out != w && out->op == GGML_OP_MAP_CUSTOM2 && strcmp(out->name, "moe_routelog-7") == 0, "primary call: custom node");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute");
    for (int64_t i = 0; i < K * T; ++i) CHECK(((float *) out->data)[i] == w_ref[i], "weights copied through unchanged");

    // suppression is per context: B warming up does not drop A's routes; A suppressed (nested) counts nothing and clears nothing
    const uint64_t t_before = llama_moe_routelog::get().layers.at(7).tokens;
    rcB.suppress(true);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute while ANOTHER context warms up");
    CHECK(llama_moe_routelog::get().layers.at(7).tokens == t_before + T, "other context's warmup does not drop this context's routes");
    rcB.suppress(false);
    // account for that extra counted run in the expected totals below
    extra_reps = 1;
    const uint64_t t_before2 = llama_moe_routelog::get().layers.at(7).tokens;
    rcA.suppress(true); rcA.suppress(true);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute suppressed");
    rcA.suppress(false);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute still suppressed (nested)");
    CHECK(llama_moe_routelog::get().layers.at(7).tokens == t_before2, "suppressed runs add nothing and clear nothing");
    rcA.suppress(false);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute 2");
    std::vector<double> hits(E, 0), ws(E, 0), w2(E, 0);
    for (int rep = 0; rep < 2 + extra_reps; ++rep) for (int64_t i = 0; i < K * T; ++i) {
        if (id_ref[i] < 0) continue;
        hits[id_ref[i]] += 1; ws[id_ref[i]] += w_ref[i]; w2[id_ref[i]] += (double) w_ref[i] * w_ref[i];
    }
    CHECK(llama_moe_routelog::get().dump(), "dump ok");
    std::ifstream f(path); std::stringstream ss; ss << f.rdbuf(); const std::string txt = ss.str();
    CHECK(txt.find("\"n_expert\":8,\"tokens\":15,\"nonfinite\":0,") != std::string::npos, "dims and tokens in the file");
    const auto H = parse_arr(txt, 7, "hits"), W = parse_arr(txt, 7, "wsum"), W2 = parse_arr(txt, 7, "w2sum");
    CHECK(H.size() == (size_t) E && W.size() == (size_t) E && W2.size() == (size_t) E, "array lengths");
    double tot = 0;
    for (int64_t e = 0; e < E; ++e) {
        CHECK(H[e] == hits[e], "serialized hits");
        CHECK(std::fabs(W[e] - ws[e]) < 1e-6 && std::fabs(W2[e] - w2[e]) < 1e-6, "serialized weight sums");
        tot += H[e];
    }
    CHECK(tot == (2.0 + extra_reps) * (K * T - 1), "total hits excludes the masked route");

    // "0" and "off" switch the log off
    set_env("LLAMA_MOE_ROUTE_LOG", "0");
    llama_moe_routelog z; z.init_from_env(); CHECK(!z.enabled(), "0 = off");
    set_env("LLAMA_MOE_ROUTE_LOG", "off");
    llama_moe_routelog z2; z2.init_from_env(); CHECK(!z2.enabled(), "off = off");

    // a non-finite weight is skipped (not a hit) and counted; numbers are locale independent
    {
        llama_moe_routelog lg; lg.path = "unused";
        int32_t id1[2] = { 1, 2 }; float w1[2] = { NAN, 0.25f };
        lg.add(3, 8, 2, 1, (const char *) id1, 4, 8, (const char *) w1, 4, 8);
        CHECK(lg.layers.at(3).nonfinite == 1 && lg.layers.at(3).hits[1] == 0 && lg.layers.at(3).hits[2] == 1, "nonfinite weight skipped and counted");
        CHECK(llama_moe_routelog::num(0.25) == "0.25", "locale-independent number text");
        lg.path.clear();
    }
    // a failed export must not look like success
    {
        llama_moe_routelog lg; lg.path = "/nonexistent-dir-xyz/routelog.json";
        int32_t id1[1] = { 1 }; float w1[1] = { 0.5f };
        lg.add(0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        CHECK(!lg.dump(), "dump into a missing directory reports failure");
        lg.path.clear();
    }
    // the production source still calls the hook with the eligibility helper (source dir supplied by CMake)
    std::ifstream g(std::string(LLAMA_SRC_DIR) + "/src/llama-graph.cpp");
    std::stringstream gs; gs << g.rdbuf();
    CHECK(gs.str().find("llama_moe_routelog_hook(ctx0, weights, selected_experts, il, n_expert,") != std::string::npos &&
          gs.str().find("llama_moe_routelog_primary_call(arch == LLM_ARCH_DEEPSEEK41, selected_experts_in == nullptr, moe_defer_reduce, moe_weights_override == nullptr)") != std::string::npos,
          "llama-graph.cpp calls the hook with the eligibility helper");
    ggml_free(ctx);
    remove(path);
    printf("test-moe-routelog OK\n");
    return 0;
}
