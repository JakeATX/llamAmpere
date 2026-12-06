// fork (LOOPSCALE): the per-pass expert row scale of a looped MoE layer on a toy expert product (CPU).
// absent scale = the same graph node and the same bits; an all-ones scale = the same bits; a scale = the product
// times row ids[u, t] of plane p, bit for bit (one F32 multiply per value), for F32 and F16 scales and
// contiguous and strided ids.

#include "ggml.h"
#include "ggml-cpu.h"

#include "../src/llama-pass-scale.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

static const int64_t K = 16, M = 12, E = 5, U = 3, T = 4, P = 3;

struct toy {
    ggml_context * ctx = nullptr;
    ggml_tensor * w = nullptr, * x = nullptr, * ids = nullptr, * ids_view = nullptr, * scale = nullptr;
    std::vector<int32_t> id;
};

static toy make(std::mt19937 & rng, ggml_type st, bool ones, bool strided) {
    toy t;
    ggml_init_params ip = { 64*1024*1024, nullptr, false };
    t.ctx = ggml_init(ip);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    t.w = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, K, M, E);
    t.x = ggml_new_tensor_3d(t.ctx, GGML_TYPE_F32, K, 1, T);
    for (int64_t i = 0; i < ggml_nelements(t.w); ++i) ((float *) t.w->data)[i] = d(rng);
    for (int64_t i = 0; i < ggml_nelements(t.x); ++i) ((float *) t.x->data)[i] = d(rng);
    // ids: distinct experts per token; the strided variant views the first U of U + 2 rows
    const int64_t R = strided ? U + 2 : U;
    t.ids = ggml_new_tensor_2d(t.ctx, GGML_TYPE_I32, R, T);
    t.id.assign(U*T, 0);
    for (int64_t tt = 0; tt < T; ++tt) {
        std::vector<int32_t> perm(E);
        for (int e = 0; e < E; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t r = 0; r < R; ++r) ((int32_t *) t.ids->data)[tt*R + r] = perm[r % E];
        for (int64_t u = 0; u < U; ++u) t.id[tt*U + u] = perm[u];
    }
    t.ids_view = strided ? ggml_view_2d(t.ctx, t.ids, U, T, t.ids->nb[1], 0) : t.ids;
    t.scale = ggml_new_tensor_3d(t.ctx, st, M, E, P);
    std::uniform_real_distribution<float> sd(0.5f, 1.5f);
    for (int64_t i = 0; i < ggml_nelements(t.scale); ++i) {
        const float v = ones ? 1.0f : sd(rng);
        if (st == GGML_TYPE_F16) ((ggml_fp16_t *) t.scale->data)[i] = ggml_fp32_to_fp16(v);
        else                     ((float *) t.scale->data)[i] = v;
    }
    return t;
}

static float scale_at(const toy & t, int64_t m, int64_t e, int64_t p) {
    const size_t i = (size_t) (p*E + e)*M + m;
    return t.scale->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((ggml_fp16_t *) t.scale->data)[i]) : ((float *) t.scale->data)[i];
}

static std::vector<float> run(ggml_context * ctx, ggml_tensor * out, int * n_nodes) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 2);
    if (n_nodes) *n_nodes = ggml_graph_n_nodes(gf);
    std::vector<float> v(ggml_nelements(out));
    GGML_ASSERT(ggml_is_contiguous(out));
    memcpy(v.data(), out->data, v.size()*sizeof(float));
    return v;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

int main() {
    std::mt19937 rng(77);
    bool ok = true;
    int n = 0;
    for (ggml_type st : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (bool strided : { false, true }) {
            for (int p = 0; p < P; ++p) {
                // absent: the same node, the same graph, the same bits
                {
                    toy t = make(rng, st, false, strided);
                    ggml_tensor * y = ggml_mul_mat_id(t.ctx, t.w, t.x, t.ids_view);
                    int n0 = 0, n1 = 0;
                    const auto ref = run(t.ctx, y, &n0);
                    ggml_tensor * z = llama_pass_scale_apply(t.ctx, y, llama_pass_scale_plane(t.ctx, nullptr, p), t.ids_view);
                    const auto got = run(t.ctx, z, &n1);
                    if (z != y || n0 != n1 || !same_bits(ref, got)) {
                        printf("FAIL absent st=%s strided=%d p=%d\n", ggml_type_name(st), strided, p);
                        ok = false;
                    }
                    ggml_free(t.ctx);
                    n++;
                }
                // all-ones: the same bits
                {
                    toy t = make(rng, st, true, strided);
                    ggml_tensor * y = ggml_mul_mat_id(t.ctx, t.w, t.x, t.ids_view);
                    const auto ref = run(t.ctx, y, nullptr);
                    ggml_tensor * z = llama_pass_scale_apply(t.ctx, y, llama_pass_scale_plane(t.ctx, t.scale, p), t.ids_view);
                    if (!same_bits(ref, run(t.ctx, z, nullptr))) {
                        printf("FAIL ones st=%s strided=%d p=%d\n", ggml_type_name(st), strided, p);
                        ok = false;
                    }
                    ggml_free(t.ctx);
                    n++;
                }
                // a scale: y[m, u, t] * S[m, ids[u, t], p], bit for bit
                {
                    toy t = make(rng, st, false, strided);
                    ggml_tensor * y = ggml_mul_mat_id(t.ctx, t.w, t.x, t.ids_view);
                    const auto ref = run(t.ctx, y, nullptr);
                    ggml_tensor * z = llama_pass_scale_apply(t.ctx, y, llama_pass_scale_plane(t.ctx, t.scale, p), t.ids_view);
                    const auto got = run(t.ctx, z, nullptr);
                    int bad = 0;
                    for (int64_t tt = 0; tt < T; ++tt) {
                        for (int64_t u = 0; u < U; ++u) {
                            for (int64_t m = 0; m < M; ++m) {
                                const size_t i = (size_t) (tt*U + u)*M + m;
                                const float want = ref[i]*scale_at(t, m, t.id[tt*U + u], p);
                                bad += memcmp(&want, &got[i], sizeof(float)) != 0;
                            }
                        }
                    }
                    // and the scale changed something
                    if (bad || same_bits(ref, got)) {
                        printf("FAIL scale st=%s strided=%d p=%d bad=%d\n", ggml_type_name(st), strided, p, bad);
                        ok = false;
                    }
                    ggml_free(t.ctx);
                    n++;
                }
            }
        }
    }
    printf("%d cases: %s\n", n, ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
