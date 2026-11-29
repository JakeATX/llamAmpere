// [HEADTOPK] the LM-head -> top-k graph matcher (ggml/src/ggml-cuda/head-topk.h) on graphs shaped like llama-graph's
// build_sampling output (CPU only, no compute: tensors are not allocated).

#include "ggml.h"
#include "head-topk.h"

#include <cstdio>
#include <cstring>

static int g_fail = 0;

static void expect(const char * name, const ggml_head_topk_scan & r, bool fusable, const char * why) {
    const bool ok = r.fusable == fusable && (why == nullptr || std::strcmp(r.why, why) == 0);
    std::printf("%s %-34s fusable=%d topk=%d vals=%d K=%lld rows=%lld why=%s\n", ok ? "ok  " : "FAIL", name, r.fusable, r.n_topk,
                r.n_vals, (long long) r.k_max, (long long) r.n_rows, r.why);
    g_fail += !ok;
}

// the top-k sampler's backend graph: K ids of the rows, then the kept logits gathered by those ids
static ggml_tensor * topk_chain(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * rows, int k) {
    ggml_tensor * r2 = ggml_reshape_2d(ctx, rows, rows->ne[0], ggml_nrows(rows));
    ggml_tensor * tk = ggml_top_k(ctx, r2, k);
    ggml_tensor * r3 = ggml_reshape_3d(ctx, r2, 1, r2->ne[0], r2->ne[1]);
    ggml_tensor * v  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, r3, tk), k, r2->ne[1]);
    ggml_set_output(tk);
    ggml_set_output(v);
    ggml_build_forward_expand(gf, tk);
    ggml_build_forward_expand(gf, v);
    return tk;
}

struct graph {
    ggml_context * ctx;
    ggml_cgraph  * gf;
    ggml_tensor  * logits;
};

static graph make(int n_rows) {
    ggml_init_params ip = { 64u << 20, nullptr, true };
    graph g;
    g.ctx = ggml_init(ip);
    g.gf  = ggml_new_graph_custom(g.ctx, 1024, false);
    ggml_tensor * w = ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, 256, 16384);
    ggml_tensor * h = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, n_rows);
    g.logits = ggml_mul_mat(g.ctx, w, h);
    ggml_build_forward_expand(g.gf, g.logits);
    return g;
}

int main() {
    {   // 1 row, single-row path: a view of the logits row
        graph g = make(1);
        topk_chain(g.ctx, g.gf, ggml_view_1d(g.ctx, g.logits, g.logits->ne[0], 0), 20);
        expect("single row view", ggml_head_topk_scan_graph(g.gf, 64), true, "fusable");
        ggml_free(g.ctx);
    }
    {   // 4 users x 5 verify rows: one GET_ROWS block per sequence
        graph g = make(20);
        for (int s = 0; s < 4; ++s) {
            ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 5);
            ggml_set_input(idx);
            topk_chain(g.ctx, g.gf, ggml_get_rows(g.ctx, g.logits, idx), 20);
        }
        expect("4 seq x 5 rows", ggml_head_topk_scan_graph(g.gf, 64), true, "fusable");
        ggml_free(g.ctx);
    }
    {   // an earlier TOP_K (MoE routing) on another tensor is ignored
        graph g = make(2);
        ggml_tensor * router = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 64, 2);
        ggml_build_forward_expand(g.gf, ggml_top_k(g.ctx, router, 8));
        g.logits = ggml_mul_mat(g.ctx, ggml_new_tensor_2d(g.ctx, GGML_TYPE_Q8_0, 256, 16384), ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, 2));
        ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 2);
        topk_chain(g.ctx, g.gf, ggml_get_rows(g.ctx, g.logits, idx), 20);
        const ggml_head_topk_scan r = ggml_head_topk_scan_graph(g.gf, 64);
        expect("router top_k before the head", r, true, "fusable");
        if (r.n_topk != 1) {
            std::printf("FAIL router top_k counted: topk=%d\n", r.n_topk);
            g_fail++;
        }
        ggml_free(g.ctx);
    }
    {
        graph g = make(20);
        for (int s = 0; s < 4; ++s) {
            ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 5);
            topk_chain(g.ctx, g.gf, ggml_get_rows(g.ctx, g.logits, idx), 20);
        }
        expect("4 seq x 5 rows, K limit 16", ggml_head_topk_scan_graph(g.gf, 16), false, "K above the fused limit");
        ggml_free(g.ctx);
    }
    {   // logits still a graph output (flag off: llm_graph_result::set_outputs marks them)
        graph g = make(2);
        ggml_set_output(g.logits);
        ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 2);
        topk_chain(g.ctx, g.gf, ggml_get_rows(g.ctx, g.logits, idx), 20);
        expect("logits output", ggml_head_topk_scan_graph(g.gf, 64), false, "logits are a graph output");
        ggml_free(g.ctx);
    }
    {   // a greedy row shares the logits (argmax reads the full rows)
        graph g = make(3);
        ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 2);
        topk_chain(g.ctx, g.gf, ggml_get_rows(g.ctx, g.logits, idx), 20);
        ggml_build_forward_expand(g.gf, ggml_argmax(g.ctx, g.logits));
        expect("argmax reader", ggml_head_topk_scan_graph(g.gf, 64), false, "ARGMAX");
        ggml_free(g.ctx);
    }
    {   // a bias added before the top-k (finite logit bias) needs the full rows
        graph g = make(1);
        ggml_tensor * b = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 16384);
        topk_chain(g.ctx, g.gf, ggml_add(g.ctx, g.logits, b), 20);
        expect("bias add", ggml_head_topk_scan_graph(g.gf, 64), false, "top_k input is not the head matmul");
        ggml_free(g.ctx);
    }
    {   // the Inkling head tail: softcap 30 (scale, tanh, scale) and the padded-vocabulary trim (cont of a column view)
        graph g = make(5);
        ggml_tensor * c = ggml_scale(g.ctx, ggml_tanh(g.ctx, ggml_scale(g.ctx, g.logits, 1.0f/30.0f)), 30.0f);
        ggml_tensor * l = ggml_cont(g.ctx, ggml_view_2d(g.ctx, c, 16000, c->ne[1], c->nb[1], 0));
        ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 5);
        topk_chain(g.ctx, g.gf, ggml_get_rows(g.ctx, l, idx), 20);
        const ggml_head_topk_scan r = ggml_head_topk_scan_graph(g.gf, 64);
        expect("softcap + trim tail", r, true, "fusable");
        if (r.softcap != 30.0f || r.n_cols != 16000 || r.head != g.logits) {
            std::printf("FAIL softcap %.3f n_cols %lld head ok %d\n", r.softcap, (long long) r.n_cols, r.head == g.logits);
            g_fail++;
        }
        ggml_build_forward_expand(g.gf, ggml_argmax(g.ctx, c));   // a second reader of the softcapped rows
        expect("softcap tail with another reader", ggml_head_topk_scan_graph(g.gf, 64), false, "a head tail tensor has another reader");
        ggml_free(g.ctx);
    }
    {   // a router top_k AFTER the head (drafter / MTP block in the same graph) is refused
        graph g = make(2);
        ggml_tensor * idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, 2);
        topk_chain(g.ctx, g.gf, ggml_get_rows(g.ctx, g.logits, idx), 20);
        ggml_tensor * router = ggml_mul_mat(g.ctx, ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, 64), ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, 2));
        ggml_build_forward_expand(g.gf, ggml_top_k(g.ctx, router, 8));
        expect("router top_k after the head", ggml_head_topk_scan_graph(g.gf, 64), false, "a top_k after the head reads another tensor");
        ggml_free(g.ctx);
    }
    {   // a router-sized top_k alone is never taken as a head
        graph g = make(1);
        ggml_tensor * router = ggml_mul_mat(g.ctx, ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, 64), ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 256, 2));
        ggml_tensor * tk = ggml_top_k(g.ctx, router, 8);
        ggml_build_forward_expand(g.gf, ggml_get_rows(g.ctx, ggml_reshape_3d(g.ctx, router, 1, 64, 2), tk));
        expect("router-sized top_k only", ggml_head_topk_scan_graph(g.gf, 64), false, "no top_k");
        ggml_free(g.ctx);
    }
    {   // no top-k at all
        graph g = make(1);
        expect("no top_k", ggml_head_topk_scan_graph(g.gf, 64), false, "no top_k");
        ggml_free(g.ctx);
    }
    {   // earlier non-head TOP_K (e.g. sparse attention block pick) before a fusable LM head
        ggml_init_params ip = { 64u << 20, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 1024, false);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4);
        ggml_tensor * attn_tk = ggml_top_k(ctx, ggml_add(ctx, a, b), 16);
        ggml_build_forward_expand(gf, attn_tk);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 16384);
        ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
        ggml_tensor * logits = ggml_mul_mat(ctx, w, h);
        topk_chain(ctx, gf, ggml_view_1d(ctx, logits, logits->ne[0], 0), 20);
        expect("earlier attn top_k + fusable head", ggml_head_topk_scan_graph(gf, 64), true, "fusable");
        ggml_free(ctx);
    }
    {   // column-sliced view (vocab narrower than L) must not match
        graph g = make(1);
        topk_chain(g.ctx, g.gf, ggml_view_1d(g.ctx, g.logits, g.logits->ne[0] - 16, 0), 20);
        expect("vocab-sliced view", ggml_head_topk_scan_graph(g.gf, 64), false, "a view slices the vocab axis");
        ggml_free(g.ctx);
    }
    {   // two TOP_K nodes where one has two value gathers and the other has none
        graph g = make(2);
        ggml_tensor * r0 = ggml_view_1d(g.ctx, g.logits, g.logits->ne[0], 0);
        ggml_tensor * r1 = ggml_view_1d(g.ctx, g.logits, g.logits->ne[0], g.logits->nb[1]);
        ggml_tensor * tk0 = topk_chain(g.ctx, g.gf, r0, 20);
        ggml_tensor * r0_3 = ggml_reshape_3d(g.ctx, r0, 1, g.logits->ne[0], 1);
        ggml_tensor * v0_dup = ggml_get_rows(g.ctx, r0_3, tk0);
        ggml_set_output(v0_dup);
        ggml_build_forward_expand(g.gf, v0_dup);
        ggml_tensor * tk1 = ggml_top_k(g.ctx, ggml_reshape_2d(g.ctx, r1, r1->ne[0], 1), 20);
        ggml_set_output(tk1);
        ggml_build_forward_expand(g.gf, tk1);
        expect("unpaired value gathers", ggml_head_topk_scan_graph(g.gf, 64), false, "a top_k without its value gather");
        ggml_free(g.ctx);
    }
    std::printf("%s\n", g_fail ? "HEADTOPK MATCH FAIL" : "HEADTOPK MATCH OK");
    return g_fail ? 1 : 0;
}
