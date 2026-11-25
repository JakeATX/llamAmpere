// TREELITE-b: CPU checks of the light tree verify pieces that need no model:
//   1. the leaf layout arithmetic (src/llama-spec-leaf.h),
//   2. the leaf's conv window graph: the node sequence of llama_model_inkling2::graph::convolve_leaf, rebuilt here on
//      the CPU backend, gives the leaf the value a chain [.., parent, leaf] gets from the plain conv graph, and
//      leaves every other row alone,
//   3. the leaf pick (common/spec-tree-light.h).

#include "../src/llama-spec-leaf.h"
#include "spec-tree-light.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

// the chain conv of models/inkling2.cpp (convolve, without the state store): cur [C, T], history [n_keep, C_all, 1]
static ggml_tensor * conv_chain(ggml_context * ctx0, ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic,
                                ggml_tensor * history, int64_t offset, int64_t n_conv, ggml_tensor ** dyn3 = nullptr) {
    const int64_t n_channels = cur->ne[0];
    const int64_t n_tokens   = cur->ne[1];
    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, 1, history->nb[1], history->nb[2], offset*history->nb[1]);
    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_tokens, 1));
    x = ggml_concat(ctx0, past, x, 0);
    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);
    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;
        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_tokens, n_channels, 1, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);
            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);
            out = ggml_add(ctx0, out, ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens));
        }
    }
    if (dyn3) {
        *dyn3 = dynamic;
    }
    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
}

// the node sequence of llama_model_inkling2::graph::convolve_leaf (keep in step with models/inkling2.cpp)
static ggml_tensor * conv_leaf(ggml_context * ctx0, ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic,
                               ggml_tensor * history, int64_t offset, ggml_tensor * res, int64_t n_conv, int32_t n_skip) {
    const int64_t n_keep     = n_conv - 1;
    const int64_t n_channels = cur->ne[0];
    const int64_t n_tokens   = cur->ne[1];
    const llama_spec_leaf_layout lay = { (int32_t) n_tokens, n_skip };

    const int64_t n_hist = lay.conv_n_hist((int32_t) n_keep);
    const int64_t row0   = lay.conv_row0((int32_t) n_keep);
    const int64_t n_rows = n_keep - n_hist;
    ggml_tensor * xl = nullptr;
    if (n_hist > 0) {
        xl = ggml_cont(ctx0, ggml_view_3d(ctx0, history, n_hist, n_channels, 1, history->nb[1], history->nb[2],
                offset*history->nb[1] + (n_keep - n_hist)*history->nb[0]));
    }
    if (n_rows > 0) {
        ggml_tensor * rows = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_2d(ctx0, cur, n_channels, n_rows, cur->nb[1], row0*cur->nb[1])));
        xl = xl ? ggml_concat(ctx0, xl, rows, 0) : rows;
    }
    ggml_tensor * cur_leaf = ggml_view_2d(ctx0, cur, n_channels, 1, cur->nb[1], lay.leaf()*cur->nb[1]);
    xl = ggml_concat(ctx0, xl, ggml_cont(ctx0, ggml_transpose(ctx0, cur_leaf)), 0);
    xl = ggml_reshape_2d(ctx0, xl, n_conv, n_channels);

    ggml_tensor * w = weight->type == GGML_TYPE_F32 ? weight : ggml_cast(ctx0, weight, GGML_TYPE_F32);
    ggml_tensor * out = ggml_sum_rows(ctx0, ggml_mul(ctx0, xl, ggml_reshape_2d(ctx0, w, n_conv, n_channels)));
    out = ggml_reshape_2d(ctx0, out, n_channels, 1);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[1];
        ggml_tensor * taps = ggml_view_3d(ctx0, dynamic, n_conv, n_heads, 1, dynamic->nb[1], dynamic->nb[2], lay.leaf()*dynamic->nb[2]);
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, taps, 1, n_heads, 1, taps->nb[1], taps->nb[2], lag*taps->nb[0]);
            ggml_tensor * window = ggml_view_2d(ctx0, xl, 1, n_channels, xl->nb[1], (n_conv - 1 - lag)*xl->nb[0]);
            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, 1);
            out = ggml_add(ctx0, out, ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, 1));
        }
    }

    ggml_tensor * leaf = ggml_scale(ctx0, ggml_add(ctx0, cur_leaf, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    ggml_tensor * head = ggml_view_2d(ctx0, res, n_channels, n_tokens - 1, res->nb[1], 0);
    return ggml_concat(ctx0, head, leaf, 1);
}

static float frand() { return (float) rand() / (float) RAND_MAX - 0.5f; }

static void test_conv(bool with_dynamic) {
    const int64_t n_conv = 4, n_keep = 3, C = 6, C_all = 14, offset = 5, n_heads = 3;
    for (int32_t T = 3; T <= 8; ++T) {
        for (int32_t skip = 1; skip <= T - 2; ++skip) {
            const llama_spec_leaf_layout lay = { T, skip };
            const int32_t Tc = lay.parent() + 2; // the chain the leaf belongs to: rows [0, parent], leaf

            ggml_init_params ip = { 64u*1024*1024, nullptr, false };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * history = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_keep, C_all, 1);
            ggml_tensor * weight  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv, C);
            ggml_tensor * cur     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
            ggml_tensor * dyn     = with_dynamic ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv*n_heads, T) : nullptr;
            ggml_tensor * cur_c   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, Tc);
            ggml_tensor * dyn_c   = with_dynamic ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv*n_heads, Tc) : nullptr;
            for (ggml_tensor * t : { history, weight, cur, dyn }) {
                for (int64_t i = 0; t && i < ggml_nelements(t); ++i) {
                    ((float *) t->data)[i] = frand();
                }
            }
            // the reference chain: the rows up to the parent, then the leaf
            for (int32_t r = 0; r < Tc; ++r) {
                const int32_t src = r < Tc - 1 ? r : lay.leaf();
                memcpy((float *) cur_c->data + r*C, (float *) cur->data + src*C, C*sizeof(float));
                if (with_dynamic) {
                    memcpy((float *) dyn_c->data + r*n_conv*n_heads, (float *) dyn->data + src*n_conv*n_heads, n_conv*n_heads*sizeof(float));
                }
            }

            ggml_tensor * dyn3  = nullptr;
            ggml_tensor * plain = conv_chain(ctx, cur, weight, dyn, history, offset, n_conv, &dyn3);
            ggml_tensor * got   = conv_leaf(ctx, cur, weight, dyn3, history, offset, plain, n_conv, skip);
            ggml_tensor * ref   = conv_chain(ctx, cur_c, weight, dyn_c, history, offset, n_conv);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, got);
            ggml_build_forward_expand(gf, ref);
            ggml_graph_compute_with_ctx(ctx, gf, 1);

            CHECK(got->ne[0] == C && got->ne[1] == T);
            float d_rows = 0.0f, d_leaf = 0.0f, d_wrong = 0.0f;
            for (int64_t c = 0; c < C; ++c) {
                for (int32_t r = 0; r < T - 1; ++r) {
                    d_rows = std::max(d_rows, std::fabs(((float *) got->data)[r*C + c] - ((float *) plain->data)[r*C + c]));
                }
                d_leaf  = std::max(d_leaf,  std::fabs(((float *) got->data)[(T - 1)*C + c] - ((float *) ref->data)[(Tc - 1)*C + c]));
                d_wrong = std::max(d_wrong, std::fabs(((float *) plain->data)[(T - 1)*C + c] - ((float *) ref->data)[(Tc - 1)*C + c]));
            }
            CHECK(d_rows == 0.0f);  // the chain rows are the plain graph's
            CHECK(d_leaf < 1e-5f);  // the leaf is its own chain's (summation order differs: rounding only)
            CHECK(d_wrong > 1e-3f); // and the plain graph's last row is not (the test would pass on nothing otherwise)
            ggml_free(ctx);
        }
    }
}

static void test_layout() {
    CHECK(!llama_spec_leaf_layout::valid(8, 0));
    CHECK(!llama_spec_leaf_layout::valid(2, 1));
    CHECK( llama_spec_leaf_layout::valid(3, 1));
    CHECK(!llama_spec_leaf_layout::valid(3, 2));
    // [anchor, d0, d1, d2, d3, leaf], the leaf replaces d1: parent d0, skipped d1..d3
    const llama_spec_leaf_layout a = { 6, 3 };
    CHECK(a.leaf() == 5 && a.parent() == 1);
    CHECK(!a.skipped(1) && a.skipped(2) && a.skipped(4) && !a.skipped(5));
    CHECK(a.conv_src(3, 1) == 4 && a.conv_src(3, 3) == 2); // time axis [3 history | 6 rows]: d0 = 3 + 1, history[2]
    CHECK(a.conv_n_hist(3) == 1 && a.conv_row0(3) == 0);
    // the leaf replaces the last draft: parent d2
    const llama_spec_leaf_layout b = { 6, 1 };
    CHECK(b.parent() == 3 && b.conv_n_hist(3) == 0 && b.conv_row0(3) == 1);
    // the leaf replaces the first draft: the parent is the anchor
    const llama_spec_leaf_layout c = { 6, 4 };
    CHECK(c.parent() == 0 && c.conv_n_hist(3) == 2 && c.conv_row0(3) == 0);
}

static void test_pick() {
    common_spec_tree_marg m;
    m.chain = { 10, 20, 30 };
    m.cand  = { // llama_token_data = { id, logit, p }
        { { 10, 0.0f, 0.90f }, { 11, 0.0f, 0.05f }, { 12, 0.0f, 0.02f } },
        { { 21, 0.0f, 0.35f }, { 20, 0.0f, 0.50f }, { 22, 0.0f, 0.10f } },
        { { 30, 0.0f, 0.60f }, { 31, 0.0f, 0.30f } },
    };
    // depth 0: 1*0.2*0.05/0.10 = 0.100; depth 1: 0.8*0.2*0.35/0.50 = 0.112; depth 2: 0.64*0.2*0.30/0.40 = 0.096
    common_spec_tree_leaf l = common_spec_tree_light_pick(m, 3, 0.8f, 0.02f);
    CHECK(l.depth == 1 && l.token == 21 && std::fabs(l.gain - 0.112f) < 1e-4f);
    l = common_spec_tree_light_pick(m, 1, 0.8f, 0.02f);
    CHECK(l.depth == 0 && l.token == 11);
    l = common_spec_tree_light_pick(m, 3, 0.8f, 0.5f);
    CHECK(l.depth == -1 && l.token == LLAMA_TOKEN_NULL); // under the gain floor
    l = common_spec_tree_light_pick(m, 4, 0.8f, 0.0f);
    CHECK(l.depth == -1);                                // deeper than the marginals
    m.cand[1] = { { 21, 0.0f, 0.35f } };                       // the chain's token is not a candidate: that depth is skipped
    l = common_spec_tree_light_pick(m, 3, 0.8f, 0.02f);
    CHECK(l.depth == 0 && l.token == 11);
}

int main() {
    srand(1234);
    test_layout();
    test_conv(false);
    test_conv(true);
    test_pick();
    if (n_fail) {
        printf("test-spec-tree-light: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-spec-tree-light: OK\n");
    return 0;
}
