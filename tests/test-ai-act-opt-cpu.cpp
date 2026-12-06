// Pure-CPU verification harness for clean-room runtime activation & prefill optimizations:
//   1. Graph-safe dead FP32 store elimination analyzer (ai-prefill-fuse-graph.h)
//      using real ggml_cgraph visited_hash_set + use_counts, ggml_graph_view slices,
//      and a real AI65NL-only consumer matcher.
//   2. Online 6-sigma INT8 activation outlier splitting + AI65NL sparse FP32 epilogue
//      (ai-act-outlier-ref.h), including genuine sigma=3.5 10-spike tightening verification.
// Zero CUDA runtime calls — runs strictly on CPU.

#include "ggml.h"
#include "ai-prefill-fuse-graph.h"
#include "ai-act-outlier-ref.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

// Mirrors pf_can_skip_f32_for_target's real consumer guarantee: strictly AI65NL dense prefill (T > 8).
static bool real_ai65nl_consumer_matches(const ggml_tensor * mm) {
    if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t n_rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
    return src0->type == GGML_TYPE_AI65NL &&
           src0->ne[0] >= 128 && (src0->ne[0] % 128) == 0 &&
           src0->ne[1] > 0 && (src0->ne[1] % 16) == 0 &&
           src0->ne[2] == 1 && src0->ne[3] == 1 &&
           n_rows > 8 && n_rows <= 65535;
}

// Helper to create a ggml_context with real tensor metadata & real backing buffers,
// plus real ggml_build_forward_expand (populates visited_hash_set + use_counts).
struct GraphFixture {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * cg  = nullptr;
    std::vector<std::vector<uint8_t>> bufs;

    GraphFixture() {
        ggml_init_params p{};
        p.mem_size   = 8 * 1024 * 1024;
        p.mem_buffer = nullptr;
        p.no_alloc   = true;
        ctx = ggml_init(p);
        cg  = ggml_new_graph_custom(ctx, 256, false);
    }

    ~GraphFixture() {
        if (ctx) {
            ggml_free(ctx);
        }
    }

    void alloc_tensor(ggml_tensor * t) {
        if (t->view_src != nullptr) {
            t->data = static_cast<uint8_t *>(t->view_src->data) + t->view_offs;
            return;
        }
        bufs.emplace_back(std::max<size_t>(ggml_nbytes(t), 64), 0);
        t->data = bufs.back().data();
    }

    int find_node(const ggml_cgraph * g, const ggml_tensor * t) const {
        for (int i = 0; i < g->n_nodes; ++i) {
            if (g->nodes[i] == t) {
                return i;
            }
        }
        return -1;
    }
};

static void test_prefill_f32_skip_graph_safety() {
    std::printf("[test-ai-act-opt-cpu] 1. Graph-safe dead FP32 store elimination analyzer (real ggml_cgraph)...\n");

    // Case 1: Safe single AI65NL consumer GLU -> MUL_MAT(W_ai65nl, glu) -> trailing ADD
    {
        GraphFixture fx;
        ggml_tensor * gate  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * up    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * w     = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * res   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 64, 32);
        ggml_tensor * glu   = ggml_swiglu_split(fx.ctx, gate, up);
        ggml_tensor * down  = ggml_mul_mat(fx.ctx, w, glu);
        ggml_tensor * out   = ggml_add(fx.ctx, down, res);
        for (ggml_tensor * t : { gate, up, w, res, glu, down, out }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, glu);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, glu, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(r.can_skip && r.matched_uses == 1, "Case 1 safe single AI65NL consumer");
    }

    // Case 2: Safe multi-consumer RMSNorm*w -> Q, K, V (all AI65NL, T=32) -> trailing ADD
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wk  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wv  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q   = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * k   = ggml_mul_mat(fx.ctx, wk, mul);
        ggml_tensor * v   = ggml_mul_mat(fx.ctx, wv, mul);
        ggml_tensor * s1  = ggml_add(fx.ctx, q, k);
        ggml_tensor * s2  = ggml_add(fx.ctx, s1, v);
        for (ggml_tensor * t : { x, gw, wq, wk, wv, nrm, mul, q, k, v, s1, s2 }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, k);
        ggml_build_forward_expand(fx.cg, v);
        ggml_build_forward_expand(fx.cg, s2);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 3, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(r.can_skip && r.matched_uses == 3, "Case 2 safe AI65NL T=32 QKV multi-consumer");
    }

    // Case 3: Safe contiguous zero-offset RESHAPE into AI65NL MUL_MAT -> trailing ADD
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * w   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * res = ggml_new_tensor_3d(fx.ctx, GGML_TYPE_F32, 64, 16, 2);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * rsh = ggml_reshape_3d(fx.ctx, mul, 128, 16, 2);
        ggml_tensor * mm  = ggml_mul_mat(fx.ctx, w, rsh);
        ggml_tensor * out = ggml_add(fx.ctx, mm, res);
        for (ggml_tensor * t : { x, gw, w, res, nrm, mul, rsh, mm, out }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(r.can_skip && r.matched_uses == 1, "Case 3 safe zero-offset reshape -> AI65NL MUL_MAT");
    }

    // Case 4: Safe full-buffer reuse AFTER all consumers finish
    {
        GraphFixture fx;
        ggml_tensor * x     = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw    = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * w     = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * other = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * nrm   = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul   = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q     = ggml_mul_mat(fx.ctx, w, mul);
        ggml_tensor * reuse = ggml_scale(fx.ctx, other, 2.0f);
        ggml_tensor * out   = ggml_add(fx.ctx, reuse, other);
        for (ggml_tensor * t : { x, gw, w, other, nrm, mul, q, reuse, out }) fx.alloc_tensor(t);
        // Simulate gallocr reusing mul->data for reuse AFTER q completes
        reuse->data = mul->data;
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(r.can_skip && r.matched_uses == 1, "Case 4 safe full-buffer reuse after all uses");
    }

    // Case 5 (B1): eval_cb_active == true MUST reject
    {
        GraphFixture fx;
        ggml_tensor * gate = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * up   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * w    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * res  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 64, 32);
        ggml_tensor * glu  = ggml_swiglu_split(fx.ctx, gate, up);
        ggml_tensor * down = ggml_mul_mat(fx.ctx, w, glu);
        ggml_tensor * out  = ggml_add(fx.ctx, down, res);
        for (ggml_tensor * t : { gate, up, w, res, glu, down, out }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, glu);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, glu, 1, /*eval_cb_active=*/true, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "eval_cb_active") == 0,
              "Case 5 (B1) rejects when eval_cb_active is true");
    }

    // Case 6 (B1): Out-of-slice consumer via ggml_graph_view MUST reject!
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wk  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * aux = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 64, 32);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q   = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * q2  = ggml_add(fx.ctx, q, aux);
        ggml_tensor * k   = ggml_mul_mat(fx.ctx, wk, mul); // lives in next backend slice!
        for (ggml_tensor * t : { x, gw, wq, wk, aux, nrm, mul, q, q2, k }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, q2);
        ggml_build_forward_expand(fx.cg, k);

        // Slice ends right after q2, BEFORE k (so mul has 2 total uses in full graph, only 1 in slice!)
        const int k_idx = fx.find_node(fx.cg, k);
        ggml_cgraph slice = ggml_graph_view(fx.cg, 0, k_idx);
        const int pidx = fx.find_node(&slice, mul);
        const auto r = ai_analyze_skip_f32_store(&slice, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "external_slice_consumer") == 0,
              "Case 6 (B1) rejects out-of-slice consumer via use_count check");
    }

    // Case 7 (B1): Out-of-slice consumer of a trivial VIEW/RESHAPE MUST reject!
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wk  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * aux = ggml_new_tensor_3d(fx.ctx, GGML_TYPE_F32, 64, 16, 2);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * rsh = ggml_reshape_3d(fx.ctx, mul, 128, 16, 2);
        ggml_tensor * q   = ggml_mul_mat(fx.ctx, wq, rsh);
        ggml_tensor * q2  = ggml_add(fx.ctx, q, aux);
        ggml_tensor * k   = ggml_mul_mat(fx.ctx, wk, rsh); // external consumer of view rsh!
        for (ggml_tensor * t : { x, gw, wq, wk, aux, nrm, mul, rsh, q, q2, k }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, q2);
        ggml_build_forward_expand(fx.cg, k);

        const int k_idx = fx.find_node(fx.cg, k);
        ggml_cgraph slice = ggml_graph_view(fx.cg, 0, k_idx);
        const int pidx = fx.find_node(&slice, mul);
        const auto r = ai_analyze_skip_f32_store(&slice, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "external_slice_consumer") == 0,
              "Case 7 (B1) rejects out-of-slice consumer of trivial view");
    }

    // Case 8 (B1): Slice ending right on last consumer (last_use_idx == n_nodes - 1) MUST reject
    {
        GraphFixture fx;
        ggml_tensor * gate = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * up   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * w    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * glu  = ggml_swiglu_split(fx.ctx, gate, up);
        ggml_tensor * down = ggml_mul_mat(fx.ctx, w, glu);
        for (ggml_tensor * t : { gate, up, w, glu, down }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, down);

        const int pidx = fx.find_node(fx.cg, glu);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, glu, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "consumer_at_slice_end") == 0,
              "Case 8 (B1) rejects consumer at slice end");
    }

    // Case 9 (B2): MMQ / Q4_K consumer (e.g. fused gate/up/GLU) MUST reject!
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 256, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 256);
        ggml_tensor * wg  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_Q4_K, 256, 256);
        ggml_tensor * wu  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_Q4_K, 256, 256);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * g   = ggml_mul_mat(fx.ctx, wg, mul);
        ggml_tensor * u   = ggml_mul_mat(fx.ctx, wu, mul);
        ggml_tensor * glu = ggml_swiglu_split(fx.ctx, g, u);
        for (ggml_tensor * t : { x, gw, wg, wu, nrm, mul, g, u, glu }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, glu);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 2, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "consumer_not_guaranteed") == 0,
              "Case 9 (B2) rejects MMQ/Q4_K fused gate/up/GLU consumer");
    }

    // Case 10 (B2): T = 8 AI65NL consumer (runs a16/verify_fast decode path) MUST reject!
    {
        GraphFixture fx;
        ggml_tensor * gate = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 8);
        ggml_tensor * up   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 8);
        ggml_tensor * w    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * res  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 64, 8);
        ggml_tensor * glu  = ggml_swiglu_split(fx.ctx, gate, up);
        ggml_tensor * down = ggml_mul_mat(fx.ctx, w, glu);
        ggml_tensor * out  = ggml_add(fx.ctx, down, res);
        for (ggml_tensor * t : { gate, up, w, res, glu, down, out }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, glu);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, glu, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "consumer_not_guaranteed") == 0,
              "Case 10 (B2) rejects T <= 8 AI65NL consumer");
    }

    // Case 11 (M1): Intervening unrelated MUL_MAT between Q and K MUST reject!
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wk  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wo  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * z   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q   = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * mid = ggml_mul_mat(fx.ctx, wo, z); // intervening unrelated MUL_MAT
        ggml_tensor * k   = ggml_mul_mat(fx.ctx, wk, mul);
        ggml_tensor * s1  = ggml_add(fx.ctx, q, mid);
        ggml_tensor * s2  = ggml_add(fx.ctx, s1, k);
        for (ggml_tensor * t : { x, gw, wq, wk, wo, z, nrm, mul, q, mid, k, s1, s2 }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, mid);
        ggml_build_forward_expand(fx.cg, k);
        ggml_build_forward_expand(fx.cg, s2);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 2, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "intervening_op") == 0,
              "Case 11 (M1) rejects intervening unrelated MUL_MAT between consumers");
    }

    // Case 12 (M1): Intervening RMS_NORM between Q and K MUST reject!
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wk  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * z   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q   = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * mid = ggml_rms_norm(fx.ctx, z, 1e-5f);
        ggml_tensor * k   = ggml_mul_mat(fx.ctx, wk, mul);
        ggml_tensor * out = ggml_add(fx.ctx, q, k);
        for (ggml_tensor * t : { x, gw, wq, wk, z, nrm, mul, q, mid, k, out }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, mid);
        ggml_build_forward_expand(fx.cg, k);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 2, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "intervening_op") == 0,
              "Case 12 (M1) rejects intervening RMS_NORM between consumers");
    }

    // Case 13: Unsafe GGML_TENSOR_FLAG_OUTPUT on producer
    {
        GraphFixture fx;
        ggml_tensor * gate = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * up   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * w    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * res  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 64, 32);
        ggml_tensor * glu  = ggml_swiglu_split(fx.ctx, gate, up);
        glu->flags |= GGML_TENSOR_FLAG_OUTPUT;
        ggml_tensor * down = ggml_mul_mat(fx.ctx, w, glu);
        ggml_tensor * out  = ggml_add(fx.ctx, down, res);
        for (ggml_tensor * t : { gate, up, w, res, glu, down, out }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, glu);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, glu, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "prod_flagged") == 0,
              "Case 13 rejects GGML_TENSOR_FLAG_OUTPUT");
    }

    // Case 14: Unsafe residual ADD reading prod_out alongside MUL_MAT
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q   = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * add = ggml_add(fx.ctx, mul, x);
        for (ggml_tensor * t : { x, gw, wq, nrm, mul, q, add }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, add);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "non_matching_reader") == 0,
              "Case 14 rejects residual ADD reader");
    }

    // Case 15: Unsafe VIEW feeding ADD
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq  = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * vw  = ggml_view_2d(fx.ctx, mul, 128, 32, mul->nb[1], 0);
        ggml_tensor * q   = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * add = ggml_add(fx.ctx, vw, x);
        for (ggml_tensor * t : { x, gw, wq, nrm, mul, vw, q, add }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, add);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "non_matching_reader") == 0,
              "Case 15 rejects VIEW feeding ADD");
    }

    // Case 16 (MR2-1): Safe partial buffer reuse AFTER all readers finish (normal gallocr reuse!)
    {
        GraphFixture fx;
        ggml_tensor * x     = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw    = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * other = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 8);
        ggml_tensor * nrm   = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul   = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q     = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * part  = ggml_scale(fx.ctx, other, 1.5f);
        for (ggml_tensor * t : { x, gw, wq, other, nrm, mul, q, part }) fx.alloc_tensor(t);
        // Simulate gallocr reusing a subrange of mul->data strictly AFTER q has consumed mul
        part->data = static_cast<uint8_t *>(mul->data) + 128 * sizeof(float);
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, part);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(r.can_skip && r.matched_uses == 1,
              "Case 16 (MR2-1) allows harmless post-last-read partial buffer reuse");
    }

    // Case 17: Unsafe prod_out passed as src[0] of MUL_MAT
    {
        GraphFixture fx;
        ggml_tensor * x   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw  = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * y   = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 16);
        ggml_tensor * res = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 32, 16);
        ggml_tensor * nrm = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * mm  = ggml_mul_mat(fx.ctx, mul, y);
        ggml_tensor * out = ggml_add(fx.ctx, mm, res);
        for (ggml_tensor * t : { x, gw, y, res, nrm, mul, mm, out }) fx.alloc_tensor(t);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "non_matching_reader") == 0,
              "Case 17 rejects prod_out used as src[0]");
    }

    // Case 18: Graph without visited_hash_set / use_counts MUST reject
    {
        ggml_cgraph empty_cg{};
        ggml_tensor dummy{};
        ggml_tensor * nodes[1] = { &dummy };
        empty_cg.nodes   = nodes;
        empty_cg.n_nodes = 1;
        dummy.data = nodes;
        const auto r = ai_analyze_skip_f32_store(&empty_cg, 0, &dummy, 1, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "no_use_counts") == 0,
              "Case 18 rejects graph without use_counts");
    }

    // Case 19 (MR2-1): Unsafe partial buffer overwrite BEFORE last read MUST reject!
    {
        GraphFixture fx;
        ggml_tensor * x     = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 32);
        ggml_tensor * gw    = ggml_new_tensor_1d(fx.ctx, GGML_TYPE_F32, 128);
        ggml_tensor * wq    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * wk    = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_AI65NL, 128, 64);
        ggml_tensor * other = ggml_new_tensor_2d(fx.ctx, GGML_TYPE_F32, 128, 8);
        ggml_tensor * nrm   = ggml_rms_norm(fx.ctx, x, 1e-5f);
        ggml_tensor * mul   = ggml_mul(fx.ctx, nrm, gw);
        ggml_tensor * q     = ggml_mul_mat(fx.ctx, wq, mul);
        ggml_tensor * part  = ggml_scale(fx.ctx, other, 1.5f);
        ggml_tensor * k     = ggml_mul_mat(fx.ctx, wk, mul);
        ggml_tensor * out   = ggml_add(fx.ctx, q, k);
        for (ggml_tensor * t : { x, gw, wq, wk, other, nrm, mul, q, part, k, out }) fx.alloc_tensor(t);
        // Partial overwrite happens BETWEEN q and k (before all readers of mul have run!)
        part->data = static_cast<uint8_t *>(mul->data) + 128 * sizeof(float);
        ggml_build_forward_expand(fx.cg, q);
        ggml_build_forward_expand(fx.cg, part);
        ggml_build_forward_expand(fx.cg, k);
        ggml_build_forward_expand(fx.cg, out);

        const int pidx = fx.find_node(fx.cg, mul);
        const auto r = ai_analyze_skip_f32_store(fx.cg, pidx, mul, 2, /*eval_cb_active=*/false, real_ai65nl_consumer_matches);
        CHECK(!r.can_skip && std::strcmp(r.reject_reason, "buffer_overwrite_hazard") == 0,
              "Case 19 (MR2-1) rejects partial buffer overwrite BEFORE last read");
    }

    std::printf("  19/19 real-cgraph safety cases checked.\n");
}

static void eval_ai65nl_matvec_both(
        const uint8_t * W,
        const float   * W_rot_ref,
        const float   * x_rot,
        int M, int K,
        float sigma,
        double & mse_std_out,
        double & mse_split_out,
        size_t & n_outliers_out) {
    std::vector<float> y_ref(M, 0.0f);
    for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            acc += (double) W_rot_ref[(size_t) m * K + k] * (double) x_rot[k];
        }
        y_ref[m] = (float) acc;
    }

    auto run_mode = [&](bool split, size_t & n_out) -> std::vector<float> {
        std::vector<int8_t> q(K);
        std::vector<float>  s(K >> 7);
        std::vector<ai_act_outlier_entry> outliers;
        ai_act_s128_split_row_cpu(x_rot, K, sigma, split, q.data(), s.data(), outliers);
        n_out = outliers.size();

        std::vector<float> y(M, 0.0f);
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (int u = 0; u < (K >> 7); ++u) {
                float u_acc = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    const int k = u * 128 + i;
                    u_acc += W_rot_ref[(size_t) m * K + k] * (float) q[k];
                }
                acc = std::fmaf(u_acc, s[u], acc);
            }
            y[m] = acc;
        }
        if (split) {
            ai_act_ai65nl_sparse_epilogue_row_cpu(W, M, K, outliers, y.data());
        }
        return y;
    };

    size_t dummy = 0;
    const std::vector<float> y_std   = run_mode(false, dummy);
    const std::vector<float> y_split = run_mode(true, n_outliers_out);

    double err_std = 0.0, err_split = 0.0;
    for (int m = 0; m < M; ++m) {
        CHECK(std::isfinite(y_split[m]), "finite split output");
        const double d_std   = (double) y_std[m]   - (double) y_ref[m];
        const double d_split = (double) y_split[m] - (double) y_ref[m];
        err_std   += d_std * d_std;
        err_split += d_split * d_split;
    }
    mse_std_out   = err_std / M;
    mse_split_out = err_split / M;
}

static void test_outlier_split_accuracy() {
    std::printf("[test-ai-act-opt-cpu] 2. Online 6-sigma INT8 activation outlier split + AI65NL sparse epilogue...\n");

    std::mt19937 rng(20261129);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 2a. Bit-exact single-element AI65NL decode vs full slab dequant across K = 128, 256, 384, 512
    for (int K : { 128, 256, 384, 512 }) {
        const int M = 32;
        std::vector<float> wf((size_t) M * K);
        for (float & v : wf) {
            v = norm(rng) * 0.04f;
        }
        std::vector<uint8_t> W(ai65nl_slab_bytes(K) * (M / 16));
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_quantize_slab(wf.data() + (size_t) s * 16 * K, K, W.data() + (size_t) s * ai65nl_slab_bytes(K));
        }
        std::vector<float> W_rot((size_t) M * K);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_dequantize_slab_rotated(
                W.data() + (size_t) s * ai65nl_slab_bytes(K),
                W_rot.data() + (size_t) s * 16 * K,
                K);
        }
        float max_diff = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                const float single = ai_act_ai65nl_decode_single_cpu(W.data(), M, K, m, (uint32_t) k);
                max_diff = std::max(max_diff, std::fabs(single - W_rot[(size_t) m * K + k]));
            }
        }
        CHECK(max_diff == 0.0f, "bit-exact AI65NL single-element decode vs full slab dequant");
    }
    std::printf("  AI65NL single-element decode parity (K=128/256/384/512): max_diff=0.0 (BIT-EXACT)\n");

    // 2b. Quantize real-shaped AI65NL weights (M=64, K=512 and K=5120) and evaluate spike error reduction
    for (int K : { 512, 5120 }) {
        const int M = 64;
        std::vector<float> wf((size_t) M * K);
        for (float & v : wf) {
            v = norm(rng) * 0.03f;
        }
        std::vector<uint8_t> W(ai65nl_slab_bytes(K) * (M / 16));
        std::vector<float>   W_rot((size_t) M * K);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_quantize_slab(wf.data() + (size_t) s * 16 * K, K, W.data() + (size_t) s * ai65nl_slab_bytes(K));
            ai65nl_dequantize_slab_rotated(
                W.data() + (size_t) s * ai65nl_slab_bytes(K),
                W_rot.data() + (size_t) s * 16 * K,
                K);
        }

        // Normal Gaussian activations (no spikes)
        std::vector<float> x_raw(K), x_rot(K);
        for (float & v : x_raw) {
            v = norm(rng);
        }
        ai_act_rotate_row_cpu(x_raw.data(), x_rot.data(), K);
        double mse_std = 0.0, mse_split = 0.0;
        size_t n_out = 0;
        eval_ai65nl_matvec_both(W.data(), W_rot.data(), x_rot.data(), M, K, 6.0f, mse_std, mse_split, n_out);
        CHECK(n_out == 0, "Gaussian activations trigger 0 false 6-sigma splits");
        CHECK(mse_split == mse_std, "0-split path matches standard INT8 bit-for-bit");

        // Spike magnitudes: 50x, 100x, 500x in rotated basis (1 spike per 512 cols)
        for (float spike : { 50.0f, 100.0f, 500.0f }) {
            std::vector<float> xr = x_rot;
            for (int k = 17; k < K; k += 512) {
                xr[k] = ((k & 512) ? -spike : spike);
            }
            eval_ai65nl_matvec_both(W.data(), W_rot.data(), xr.data(), M, K, 6.0f, mse_std, mse_split, n_out);
            const double err_red_pct = (mse_std > 0.0) ? (100.0 * (mse_split - mse_std) / mse_std) : 0.0;
            std::printf("  K=%4d spike=%3.0fx | outliers=%2zu | MSE std=%.3e -> split=%.3e (error reduction = %.2f%%)\n",
                K, spike, n_out, mse_std, mse_split, err_red_pct);
            CHECK(n_out == (size_t) (K / 512), "exact spike count captured");
            CHECK(err_red_pct < -95.0, "at least -95% MSE error reduction on 50x..500x spikes");
        }

        // Coherent Walsh-Hadamard mode in original basis (creates a 200x spike after H256 rotation!)
        if (K == 512) {
            std::vector<float> x_mode(K);
            for (int k = 0; k < K; ++k) {
                x_mode[k] = norm(rng);
            }
            for (int i = 0; i < 256; ++i) {
                const uint32_t sw = ai4_sign_bits[i >> 5];
                const bool neg = ((sw >> (i & 31)) & 1u) != 0;
                x_mode[i] += (neg ? -1.0f : 1.0f) * (200.0f / 16.0f);
            }
            std::vector<float> xr_mode(K);
            ai_act_rotate_row_cpu(x_mode.data(), xr_mode.data(), K);
            eval_ai65nl_matvec_both(W.data(), W_rot.data(), xr_mode.data(), M, K, 6.0f, mse_std, mse_split, n_out);
            const double err_red_pct = (mse_std > 0.0) ? (100.0 * (mse_split - mse_std) / mse_std) : 0.0;
            std::printf("  K=%4d coherent-H256 200x mode | outliers=%2zu | MSE std=%.3e -> split=%.3e (error reduction = %.2f%%)\n",
                K, n_out, mse_std, mse_split, err_red_pct);
            CHECK(n_out >= 1, "coherent original-basis mode detected post-rotation");
            CHECK(err_red_pct < -98.0, "at least -98% MSE error reduction on 200x coherent mode");
        }
    }

    // 2c (M3). Genuine sigma=3.5 stress test where raw_cnt == 10 > AI_ACT_OUTLIER_MAX_PER_128 (4)!
    // 7 elements at 10.0 + 3 graded top spikes at {10.5, 10.6, 10.7} + 118 zeros:
    // rms = sqrt(1037.1 / 128) = 2.8465 -> 3.5*rms = 9.963 < 10.0 -> raw_cnt = 10 > 4!
    // 1 step of thr *= 1.05f -> 10.461 -> tightens cleanly to final_cnt = 3 in [1..4]!
    {
        const int K = 128;
        std::vector<float> xr(K, 0.0f);
        for (int i = 0; i < 7; ++i) {
            xr[i * 3] = 10.0f;
        }
        xr[50]  = 10.5f;
        xr[80]  = -10.6f;
        xr[110] = 10.7f;

        float sum_sq = 0.0f;
        for (float v : xr) sum_sq += v * v;
        const float rms = std::sqrt(sum_sq * (1.0f / 128.0f));
        const float raw_thr = 3.5f * rms;
        int raw_cnt = 0;
        for (float v : xr) {
            if (std::fabs(v) > raw_thr) raw_cnt++;
        }
        CHECK(raw_cnt == 10 && raw_cnt > AI_ACT_OUTLIER_MAX_PER_128,
              "2c precondition: genuine 10 raw outliers exceed 3.5*rms > MAX_PER_128=4");

        std::vector<int8_t> q(K);
        std::vector<float>  s(1);
        std::vector<ai_act_outlier_entry> out;
        ai_act_s128_split_row_cpu(xr.data(), K, 3.5f, true, q.data(), s.data(), out);
        CHECK(out.size() == 3 && out.size() <= (size_t) AI_ACT_OUTLIER_MAX_PER_128,
              "2c adaptive tightening isolates top 3 spikes (1 <= final <= 4)");
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(q[out[i].k_col] == 0, "2c marked outlier lane zeroed in INT8 vector");
            CHECK(out[i].val == xr[out[i].k_col], "2c outlier value preserved exactly");
            if (i > 0) {
                CHECK(out[i - 1].k_col < out[i].k_col, "2c strict ascending k_col deterministic ordering");
            }
        }
        // Verify non-extracted spikes (at 10.0) were NOT zeroed!
        CHECK(q[0] == 127, "2c unextracted 10.0 lane preserved at full INT8 range (0 dropped outliers)");
        std::printf("  sigma=3.5 tightening stress: raw_cnt=%d -> final_cnt=%zu (MAX_PER_128=%d, ascending k_col)\n",
            raw_cnt, out.size(), AI_ACT_OUTLIER_MAX_PER_128);
    }

    // 2d. 10 equal spikes at sigma=3.5 -> tightens past all 10 cleanly with 0 dropped lanes
    {
        const int K = 128;
        std::vector<float> xr(K, 0.0f);
        for (int i = 0; i < 10; ++i) {
            xr[i] = 10.0f;
        }
        std::vector<int8_t> q(K);
        std::vector<float>  s(1);
        std::vector<ai_act_outlier_entry> out;
        ai_act_s128_split_row_cpu(xr.data(), K, 3.5f, true, q.data(), s.data(), out);
        CHECK(out.empty(), "2d 10 equal spikes tighten cleanly to 0 extracted");
        for (int i = 0; i < 10; ++i) {
            CHECK(q[i] == 127, "2d all 10 equal lanes intact in INT8 when none extracted");
        }
    }

    // 2e. Zero & tiny subnormal vectors -> 0 outliers, 0 NaNs
    {
        const int K = 256;
        for (float val : { 0.0f, 1e-20f }) {
            std::vector<float> xr(K, val);
            std::vector<int8_t> q(K);
            std::vector<float>  s(K >> 7);
            std::vector<ai_act_outlier_entry> out;
            ai_act_s128_split_row_cpu(xr.data(), K, 6.0f, true, q.data(), s.data(), out);
            CHECK(out.empty(), "zero/tiny vector emits 0 outliers");
            for (float sv : s) {
                CHECK(std::isfinite(sv), "finite scale on zero/tiny vector");
            }
        }
    }
}

int main() {
    test_prefill_f32_skip_graph_safety();
    test_outlier_split_accuracy();
    if (g_failures == 0) {
        std::printf("[test-ai-act-opt-cpu] ALL CPU TESTS PASSED (failures=0)\n");
        return 0;
    }
    std::fprintf(stderr, "[test-ai-act-opt-cpu] FAILED (%d failures)\n", g_failures);
    return 1;
}
