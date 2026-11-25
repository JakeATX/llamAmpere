// TREELITE-b: CPU checks of the light tree verify pieces that need no model:
//   1. the leaf layout arithmetic (src/llama-spec-leaf.h),
//   2. the leaf's conv window graph: llama_spec_leaf_conv, the function llama_model_inkling2::graph::convolve_leaf
//      calls, gives the leaf on the CPU backend the value a chain [.., parent, leaf] gets from the plain conv graph,
//      and leaves every other row alone,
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
                                ggml_tensor * history, int64_t offset, int64_t n_conv, ggml_tensor ** dyn3 = nullptr,
                                int32_t leaf_p1 = 0) {
    const int64_t n_channels = cur->ne[0];
    const int64_t n_tokens   = cur->ne[1];
    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, 1, history->nb[1], history->nb[2], offset*history->nb[1]);
    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_tokens, 1));
    x = ggml_concat(ctx0, past, x, 0);
    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    if (leaf_p1 > 0) {
        ggml_set_op_params_i32(out, 0, leaf_p1);
    }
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
            ggml_tensor * got   = llama_spec_leaf_conv(ctx, cur, weight, dyn3, history, offset, plain, n_conv, lay);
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

// GGML_CUDA_CONV_RING_LEAF=1 vs 0: SSM_CONV op_params[0] = parent + 1 (no convolve_leaf) against llama_spec_leaf_conv
static void test_conv_ring_leaf() {
    // guard parity checks
    CHECK( llama_spec_leaf_conv_ring_eligible(4,  256, 5, 1, 2, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    CHECK( llama_spec_leaf_conv_ring_eligible(4, 2304, 8, 1, 6, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    CHECK(!llama_spec_leaf_conv_ring_eligible(4,  256, 5, 1, 2, true,  GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)); // dynamic taps
    CHECK(!llama_spec_leaf_conv_ring_eligible(4,  256, 5, 1, 0, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)); // leaf_skip == 0
    CHECK(!llama_spec_leaf_conv_ring_eligible(4,  256, 9, 1, 2, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)); // T > 8
    CHECK(!llama_spec_leaf_conv_ring_eligible(4,  256, 2, 1, 1, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)); // invalid layout
    CHECK(!llama_spec_leaf_conv_ring_eligible(4,  256, 5, 2, 2, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)); // n_seqs != 1
    CHECK(!llama_spec_leaf_conv_ring_eligible(3,  256, 5, 1, 2, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)); // d_conv != 4
    CHECK(!llama_spec_leaf_conv_ring_eligible(4,    6, 5, 1, 2, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)); // C % 128 != 0
    CHECK(!llama_spec_leaf_conv_ring_eligible(4,  256, 5, 1, 2, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F16)); // non-F32 weight

    const int64_t n_conv = 4, n_keep = 3, C = 256, C_all = 512, offset = 128;
    struct cfg { int32_t T; int32_t skip; };
    const cfg cfgs[] = { { 3, 1 }, { 5, 1 }, { 5, 2 }, { 5, 3 }, { 8, 1 }, { 8, 5 }, { 8, 6 } };
    for (const auto & k : cfgs) {
        const llama_spec_leaf_layout lay = { k.T, k.skip };
        CHECK(llama_spec_leaf_conv_ring_eligible(n_conv, C, k.T, 1, k.skip, false, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
        const int32_t Tc = lay.parent() + 2;

        ggml_init_params ip = { 64u*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * history = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_keep, C_all, 1);
        ggml_tensor * weight  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv, C);
        ggml_tensor * cur     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, k.T);
        ggml_tensor * cur_c   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, Tc);
        for (ggml_tensor * t : { history, weight, cur }) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                ((float *) t->data)[i] = frand();
            }
        }
        for (int32_t r = 0; r < Tc; ++r) {
            const int32_t src = r < Tc - 1 ? r : lay.leaf();
            memcpy((float *) cur_c->data + r*C, (float *) cur->data + src*C, C*sizeof(float));
        }

        // flag off: plain SSM_CONV + llama_spec_leaf_conv
        ggml_tensor * plain = conv_chain(ctx, cur, weight, nullptr, history, offset, n_conv, nullptr, 0);
        ggml_tensor * off   = llama_spec_leaf_conv(ctx, cur, weight, nullptr, history, offset, plain, n_conv, lay);
        // flag on: SSM_CONV with op_params[0] = parent + 1, no convolve_leaf
        ggml_tensor * on    = conv_chain(ctx, cur, weight, nullptr, history, offset, n_conv, nullptr, llama_spec_leaf_conv_param(lay));
        // exact chain [0..parent, leaf]
        ggml_tensor * ref   = conv_chain(ctx, cur_c, weight, nullptr, history, offset, n_conv, nullptr, 0);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, off);
        ggml_build_forward_expand(gf, on);
        ggml_build_forward_expand(gf, ref);
        ggml_graph_compute_with_ctx(ctx, gf, 1);

        const float * p_plain = (const float *) plain->data;
        const float * p_off   = (const float *) off->data;
        const float * p_on    = (const float *) on->data;
        const float * p_ref   = (const float *) ref->data;

        float d_rows = 0.0f, d_leaf = 0.0f, d_wrong = 0.0f;
        double diff_sq = 0.0, ref_sq = 0.0;
        size_t n_bit_diff = 0;
        for (int64_t c = 0; c < C; ++c) {
            for (int32_t r = 0; r < k.T - 1; ++r) {
                d_rows = std::max(d_rows, std::fabs(p_on[r*C + c] - p_off[r*C + c]));
            }
            const float vo = p_on[(k.T - 1)*C + c];
            const float vf = p_off[(k.T - 1)*C + c];
            const float vr = p_ref[(Tc - 1)*C + c];
            const float vp = p_plain[(k.T - 1)*C + c];
            if (memcmp(&vo, &vr, sizeof(float)) != 0) {
                n_bit_diff++;
            }
            const float da = std::fabs(vo - vf);
            d_leaf = std::max(d_leaf, da);
            diff_sq += (double) da * (double) da;
            ref_sq  += (double) vf * (double) vf;
            d_wrong = std::max(d_wrong, std::fabs(vp - vr));
        }
        const double l2_rel = ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
        CHECK(d_rows == 0.0f);     // chain rows unchanged
        CHECK(n_bit_diff == 0);    // flag-on leaf column is bit-identical to chain [0..parent, leaf]
        CHECK(l2_rel < 1e-6);      // flag-on vs llama_spec_leaf_conv within 1e-6 relative (rounding only)
        CHECK(d_leaf < 1e-5f);     // no per-element outlier
        CHECK(d_wrong > 1e-3f);    // plain last row differs (non-trivial check)
        ggml_free(ctx);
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

static void test_kld() {
    const float a[4] = { 1.0f, 2.0f, 3.0f, -INFINITY };
    const float b[4] = { 2.0f, 3.0f, 4.0f, -INFINITY }; // a shift of every logit is the same distribution
    const float c[4] = { 1.0f, 2.0f, 3.5f, -INFINITY };
    CHECK(common_spec_tree_light_kld(a, a, 4) == 0.0);
    CHECK(common_spec_tree_light_kld(a, b, 4) < 1e-12);
    // p = softmax(1, 2, 3), q = softmax(1, 2, 3.5): sum p*log(p/q) = 0.0261415 nats
    CHECK(std::fabs(common_spec_tree_light_kld(a, c, 4) - 0.0261415) < 1e-5);

    // clean all-finite row
    const float clean0[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float clean1[4] = { 1.0f, 2.0f, 3.25f, 4.0f };
    const float clean_diff_arg[4] = { 5.0f, 2.0f, 3.0f, 4.0f };
    const auto r_clean = common_spec_tree_light_compare(clean0, clean1, 4);
    CHECK(r_clean.n_nonfinite == 0 && r_clean.n_finite == 4 && r_clean.argmax_same);
    CHECK(std::isfinite(r_clean.kld) && r_clean.kld > 0.0 && r_clean.kld < 1e-1);
    CHECK(std::fabs(r_clean.dmax - 0.25f) < 1e-6f);
    CHECK(common_spec_tree_light_logits_finite(clean0, 4));
    const auto r_arg = common_spec_tree_light_compare(clean0, clean_diff_arg, 4);
    CHECK(r_arg.n_nonfinite == 0 && !r_arg.argmax_same);

    // all-NaN leaf row: must NEVER score KLD 0 or diff 0 or argmax same
    const float all_nan[4] = { NAN, NAN, NAN, NAN };
    const auto r_nan = common_spec_tree_light_compare(clean0, all_nan, 4);
    CHECK(r_nan.n_nonfinite == 4 && r_nan.n_finite == 0 && !r_nan.argmax_same);
    CHECK(!std::isfinite(r_nan.kld) && r_nan.kld > 0.0);
    CHECK(!std::isfinite(r_nan.dmax) && r_nan.dmax > 0.0f);
    CHECK(!std::isfinite(common_spec_tree_light_kld(clean0, all_nan, 4)));
    CHECK(!common_spec_tree_light_logits_finite(all_nan, 4));

    // partly -inf row (finite in one row, -inf in the other): counted and flagged non-finite
    const float part_ninf[4] = { 1.0f, 2.0f, 3.0f, -INFINITY };
    const auto r_pn0 = common_spec_tree_light_compare(clean0, part_ninf, 4);
    CHECK(r_pn0.n_nonfinite == 1 && r_pn0.n_finite == 3 && !r_pn0.argmax_same);
    CHECK(!std::isfinite(r_pn0.kld) && !std::isfinite(r_pn0.dmax));
    const auto r_pn1 = common_spec_tree_light_compare(part_ninf, clean0, 4);
    CHECK(r_pn1.n_nonfinite == 1 && r_pn1.n_finite == 3 && !r_pn1.argmax_same);
    CHECK(!std::isfinite(r_pn1.kld) && !std::isfinite(r_pn1.dmax));
    CHECK(!common_spec_tree_light_logits_finite(part_ninf, 4));

    // partly NaN, +inf, all -inf, and null/empty guards
    const float part_nan[4] = { 1.0f, NAN, 3.0f, 4.0f };
    const auto r_pnan = common_spec_tree_light_compare(clean0, part_nan, 4);
    CHECK(r_pnan.n_nonfinite == 1 && r_pnan.n_finite == 3 && !r_pnan.argmax_same && !std::isfinite(r_pnan.kld));
    CHECK(!common_spec_tree_light_logits_finite(part_nan, 4));

    const float pinf[4] = { 1.0f, INFINITY, 3.0f, 4.0f };
    const auto r_pinf = common_spec_tree_light_compare(pinf, pinf, 4);
    CHECK(r_pinf.n_nonfinite == 1 && !std::isfinite(r_pinf.kld));
    CHECK(!common_spec_tree_light_logits_finite(pinf, 4));

    const float all_ninf[2] = { -INFINITY, -INFINITY };
    const auto r_aninf = common_spec_tree_light_compare(all_ninf, all_ninf, 2);
    CHECK(r_aninf.n_nonfinite == 2 && r_aninf.n_finite == 0 && !r_aninf.argmax_same && !std::isfinite(r_aninf.kld));

    CHECK(!common_spec_tree_light_logits_finite(nullptr, 4));
    CHECK(!common_spec_tree_light_logits_finite(clean0, 0));
}

int main() {
    srand(1234);
    test_kld();
    test_layout();
    test_conv(false);
    test_conv(true);
    test_conv_ring_leaf();
    test_pick();
    if (n_fail) {
        printf("test-spec-tree-light: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-spec-tree-light: OK\n");
    return 0;
}
