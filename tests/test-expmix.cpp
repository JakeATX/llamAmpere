// fork (EXPMIX): hot/cold expert banks on a toy expert product (CPU). The routes split between two banks (two
// MUL_MAT_ID calls on bank ids with fillers, then the per-route select) must give the bits of the one-bank product,
// for banks that are views of it (the selftest) and for banks copied out by a non-contiguous hot list with maps;
// F32, Q8_0 and Q4_0 experts; decode and batch sizes.

#include "ggml.h"
#include "ggml-cpu.h"

#include "../src/llama-expmix.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static const int64_t K = 64, M = 24, E = 16, U = 3;

static std::vector<float> run(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 2);
    GGML_ASSERT(ggml_is_contiguous(out) && out->type == GGML_TYPE_F32);
    std::vector<float> v(ggml_nelements(out));
    memcpy(v.data(), out->data, v.size()*sizeof(float));
    return v;
}

// one case: n_hot hot experts; maps = false: selftest views (hot = [0, n_hot)), true: a random hot list and copied banks
static bool run_case(std::mt19937 & rng, ggml_type wt, int64_t T, int64_t n_hot, bool maps) {
    ggml_init_params ip = { 256*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);

    std::vector<float> wf(K*M*E);
    for (float & v : wf) v = d(rng);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, wt, K, M, E);
    if (wt == GGML_TYPE_F32) {
        memcpy(w->data, wf.data(), wf.size()*sizeof(float));
    } else {
        ggml_quantize_chunk(wt, wf.data(), w->data, 0, M*E, K, nullptr);
    }
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = d(rng);
    ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int32_t> p(E);
        std::iota(p.begin(), p.end(), 0);
        std::shuffle(p.begin(), p.end(), rng);
        for (int64_t u = 0; u < U; ++u) ((int32_t *) sel->data)[t*U + u] = p[u];
    }
    const auto ref = run(ctx, ggml_mul_mat_id(ctx, w, x, sel));

    llama_expmix_bank b;
    if (!maps) {
        b = llama_expmix_self_bank(ctx, w, w, nullptr, nullptr, n_hot);
    } else {
        std::vector<int32_t> p(E);
        std::iota(p.begin(), p.end(), 0);
        std::shuffle(p.begin(), p.end(), rng);
        std::vector<int32_t> bank_of[2] = { std::vector<int32_t>(p.begin(), p.begin() + n_hot), std::vector<int32_t>(p.begin() + n_hot, p.end()) };
        for (int s = 0; s < 2; ++s) {
            const int64_t n = bank_of[s].size();
            b.gate_up[s] = ggml_new_tensor_3d(ctx, wt, K, M, n);
            b.down[s]    = b.gate_up[s];
            b.map[s]     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            for (int64_t e = 0; e < E; ++e) ((float *) b.map[s]->data)[e] = -1.0f;
            for (int64_t k = 0; k < n; ++k) {
                memcpy((char *) b.gate_up[s]->data + k*w->nb[2], (char *) w->data + bank_of[s][k]*w->nb[2], w->nb[2]);
                ((float *) b.map[s]->data)[bank_of[s][k]] = (float) k;
            }
        }
    }
    ggml_tensor * slot[2] = {};
    llama_expmix_slots(ctx, b, sel, E, &slot[0], &slot[1]);
    ggml_tensor * mask = llama_expmix_hot_mask(ctx, slot[0]);
    ggml_tensor * out[2];
    for (int s = 0; s < 2; ++s) {
        ggml_tensor * ids = llama_expmix_bank_ids(ctx, slot[s], s == 0 ? mask : ggml_scale_bias(ctx, mask, -1.0f, 1.0f), b.down[s]->ne[2]);
        out[s] = ggml_mul_mat_id(ctx, b.gate_up[s], x, ids);
    }
    const auto got = run(ctx, llama_expmix_merge(ctx, out[0], out[1], mask));
    const bool ok = ref.size() == got.size() && memcmp(ref.data(), got.data(), ref.size()*sizeof(float)) == 0;
    if (!ok) {
        printf("FAIL %s T=%lld n_hot=%lld maps=%d\n", ggml_type_name(wt), (long long) T, (long long) n_hot, maps);
    }
    ggml_free(ctx);
    return ok;
}

int main() {
    std::mt19937 rng(55);
    bool ok = true;
    int n = 0;
    for (ggml_type wt : { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        for (int64_t T : { 1, 4, 33 }) {
            for (int64_t n_hot : { 6, 8, 10 }) {
                for (bool maps : { false, true }) {
                    ok = run_case(rng, wt, T, n_hot, maps) && ok;
                    n++;
                }
            }
        }
    }
    printf("%d cases: %s\n", n, ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
