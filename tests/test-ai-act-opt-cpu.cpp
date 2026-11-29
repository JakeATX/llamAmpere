// Pure-CPU verification harness for clean-room runtime activation & prefill optimizations:
//   1. Graph-safe dead FP32 store elimination analyzer (ai-prefill-fuse-graph.h)
//   2. Online 6-sigma INT8 activation outlier splitting + AI65NL sparse FP32 epilogue (ai-act-outlier-ref.h)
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

// Helper to construct a minimal fake tensor on the stack with backing address & shape
static ggml_tensor make_fake_tensor(
        enum ggml_op op,
        void * data,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2 = 1,
        enum ggml_type type = GGML_TYPE_F32) {
    ggml_tensor t{};
    t.type = type;
    t.op   = op;
    t.data = data;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = 1;
    const size_t ts = ggml_type_size(type);
    const int64_t blck = ggml_blck_size(type);
    t.nb[0] = ts;
    t.nb[1] = (size_t) (ne0 / blck) * ts;
    t.nb[2] = t.nb[1] * (size_t) ne1;
    t.nb[3] = t.nb[2] * (size_t) ne2;
    return t;
}

static void test_prefill_f32_skip_graph_safety() {
    std::printf("[test-ai-act-opt-cpu] 1. Graph-safe dead FP32 store elimination analyzer...\n");

    alignas(64) uint8_t buf_a[4096 * 4];
    alignas(64) uint8_t buf_b[4096 * 4];
    alignas(64) uint8_t buf_c[4096 * 4];
    alignas(64) uint8_t buf_w[4096 * 4];
    alignas(64) uint8_t buf_o1[4096 * 4];
    alignas(64) uint8_t buf_o2[4096 * 4];
    alignas(64) uint8_t buf_o3[4096 * 4];

    // Case 1: Safe single consumer GLU -> MUL_MAT(W_down, glu)
    {
        ggml_tensor glu  = make_fake_tensor(GGML_OP_GLU, buf_a, 128, 32);
        ggml_tensor w    = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor down = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        down.src[0] = &w;
        down.src[1] = &glu;

        ggml_tensor * nodes[2] = { &glu, &down };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 2;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &glu, 1, [](const ggml_tensor *) { return true; });
        CHECK(r.can_skip && r.matched_uses == 1 && r.last_use_idx == 1, "Case 1 safe single consumer");
    }

    // Case 2: Safe multi-consumer RMSNorm*w -> Q, K, V
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor wq  = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        ggml_tensor k   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o2, 64, 32);
        ggml_tensor v   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o3, 64, 32);
        q.src[0] = &wq; q.src[1] = &mul;
        k.src[0] = &wq; k.src[1] = &mul;
        v.src[0] = &wq; v.src[1] = &mul;

        ggml_tensor * nodes[4] = { &mul, &q, &k, &v };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 4;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 3, [](const ggml_tensor *) { return true; });
        CHECK(r.can_skip && r.matched_uses == 3 && r.last_use_idx == 3, "Case 2 safe QKV multi-consumer");
    }

    // Case 3: Safe contiguous zero-offset RESHAPE into MUL_MAT_ID
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor rsh = make_fake_tensor(GGML_OP_RESHAPE, buf_a, 128, 1, 32);
        rsh.src[0]   = &mul;
        rsh.view_src = &mul;
        ggml_tensor w  = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor mm = make_fake_tensor(GGML_OP_MUL_MAT_ID, buf_o1, 64, 1, 32);
        mm.src[0] = &w;
        mm.src[1] = &rsh;

        ggml_tensor * nodes[3] = { &mul, &rsh, &mm };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 3;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 1, [](const ggml_tensor *) { return true; });
        CHECK(r.can_skip && r.matched_uses == 1, "Case 3 safe zero-offset reshape -> MUL_MAT_ID");
    }

    // Case 4: Safe full-buffer overwrite AFTER all consumers finish
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor w   = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        q.src[0] = &w; q.src[1] = &mul;
        ggml_tensor k   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o2, 64, 32);
        k.src[0] = &w; k.src[1] = &mul;
        // Later unrelated node reuses buf_a completely, then another op reads buf_a
        ggml_tensor other_in = make_fake_tensor(GGML_OP_NONE, buf_b, 128, 32);
        ggml_tensor reuse    = make_fake_tensor(GGML_OP_SCALE, buf_a, 128, 32);
        reuse.src[0] = &other_in;
        ggml_tensor later_rd = make_fake_tensor(GGML_OP_ADD, buf_c, 128, 32);
        later_rd.src[0] = &reuse;
        later_rd.src[1] = &other_in;

        ggml_tensor * nodes[5] = { &mul, &q, &k, &reuse, &later_rd };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 5;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 2, [](const ggml_tensor *) { return true; });
        CHECK(r.can_skip && r.matched_uses == 2, "Case 4 safe full-buffer reuse after last use");
    }

    // Case 5: Unsafe GGML_TENSOR_FLAG_OUTPUT
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        mul.flags |= GGML_TENSOR_FLAG_OUTPUT;
        ggml_tensor w   = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        q.src[0] = &w; q.src[1] = &mul;

        ggml_tensor * nodes[2] = { &mul, &q };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 2;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 1, [](const ggml_tensor *) { return true; });
        CHECK(!r.can_skip, "Case 5 rejects GGML_TENSOR_FLAG_OUTPUT");
    }

    // Case 6: Unsafe residual ADD reading prod_out alongside MUL_MAT
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor w   = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        q.src[0] = &w; q.src[1] = &mul;
        ggml_tensor add = make_fake_tensor(GGML_OP_ADD, buf_c, 128, 32);
        add.src[0] = &mul;
        add.src[1] = &mul;

        ggml_tensor * nodes[3] = { &mul, &q, &add };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 3;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 1, [](const ggml_tensor *) { return true; });
        CHECK(!r.can_skip, "Case 6 rejects residual ADD reader");
    }

    // Case 7: Unsafe non-matching consumer (e.g. one of Q/K/V uses a different format / FP32 path)
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor w   = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        ggml_tensor k   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o2, 64, 32);
        q.src[0] = &w; q.src[1] = &mul;
        k.src[0] = &w; k.src[1] = &mul;

        ggml_tensor * nodes[3] = { &mul, &q, &k };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 3;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 1, [&](const ggml_tensor * n) { return n == &q; });
        CHECK(!r.can_skip, "Case 7 rejects non-guaranteed sibling consumer");
    }

    // Case 8: Unsafe VIEW into ADD reader
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor vw  = make_fake_tensor(GGML_OP_VIEW, buf_a, 128, 32);
        vw.src[0]   = &mul;
        vw.view_src = &mul;
        ggml_tensor w   = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        q.src[0] = &w; q.src[1] = &mul;
        ggml_tensor add = make_fake_tensor(GGML_OP_ADD, buf_c, 128, 32);
        add.src[0] = &vw;
        add.src[1] = &vw;

        ggml_tensor * nodes[4] = { &mul, &vw, &q, &add };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 4;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 1, [](const ggml_tensor *) { return true; });
        CHECK(!r.can_skip, "Case 8 rejects VIEW feeding ADD");
    }

    // Case 9: Unsafe partial buffer overwrite hazard
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor w   = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q   = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        q.src[0] = &w; q.src[1] = &mul;
        ggml_tensor other = make_fake_tensor(GGML_OP_NONE, buf_b, 128, 8);
        ggml_tensor part  = make_fake_tensor(GGML_OP_SCALE, buf_a + 128 * 4, 128, 8);
        part.src[0] = &other;

        ggml_tensor * nodes[3] = { &mul, &q, &part };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 3;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 1, [](const ggml_tensor *) { return true; });
        CHECK(!r.can_skip, "Case 9 rejects partial buffer overwrite");
    }

    // Case 10: Unsafe intervening RMS_NORM producer between Q and K (eviction hazard)
    {
        ggml_tensor mul   = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor w     = make_fake_tensor(GGML_OP_NONE, buf_w, 128, 64);
        ggml_tensor q     = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 64, 32);
        ggml_tensor other = make_fake_tensor(GGML_OP_NONE, buf_b, 128, 32);
        ggml_tensor mid   = make_fake_tensor(GGML_OP_RMS_NORM, buf_c, 128, 32);
        mid.src[0] = &other;
        ggml_tensor k     = make_fake_tensor(GGML_OP_MUL_MAT, buf_o2, 64, 32);
        q.src[0] = &w; q.src[1] = &mul;
        k.src[0] = &w; k.src[1] = &mul;

        ggml_tensor * nodes[4] = { &mul, &q, &mid, &k };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 4;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 2, [](const ggml_tensor *) { return true; });
        CHECK(!r.can_skip, "Case 10 rejects intervening producer between consumers");
    }

    // Case 11: Unsafe prod_out passed as src[0] instead of src[1]
    {
        ggml_tensor mul = make_fake_tensor(GGML_OP_MUL, buf_a, 128, 32);
        ggml_tensor x   = make_fake_tensor(GGML_OP_NONE, buf_b, 128, 16);
        ggml_tensor mm  = make_fake_tensor(GGML_OP_MUL_MAT, buf_o1, 32, 16);
        mm.src[0] = &mul;
        mm.src[1] = &x;

        ggml_tensor * nodes[2] = { &mul, &mm };
        ggml_cgraph cg{};
        cg.nodes   = nodes;
        cg.n_nodes = 2;

        const auto r = ai_analyze_skip_f32_store(&cg, 0, &mul, 1, [](const ggml_tensor *) { return true; });
        CHECK(!r.can_skip, "Case 11 rejects prod_out used as src[0]");
    }

    std::printf("  11/11 graph safety cases checked.\n");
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
            // Add a coherent mode aligned with sign_bits[0..255] so rotated index 0 gets +200.0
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

    // 2c. Stress test: sigma=3.5 with 10 equal spikes (exceeding MAX_PER_128=8) -> adaptive tightening
    {
        const int K = 128;
        std::vector<float> xr(K, 0.01f);
        for (int i = 0; i < 10; ++i) {
            xr[i] = 10.0f + (float) i * 1.5f; // 10 large elements, graded so tightening isolates top <= 8
        }
        std::vector<int8_t> q(K);
        std::vector<float>  s(1);
        std::vector<ai_act_outlier_entry> out;
        ai_act_s128_split_row_cpu(xr.data(), K, 3.5f, true, q.data(), s.data(), out);
        CHECK(out.size() <= (size_t) AI_ACT_OUTLIER_MAX_PER_128, "adaptive tightening respects MAX_PER_128=8");
        // Verify zero marked lanes left non-zero in q
        for (const auto & e : out) {
            CHECK(q[e.k_col] == 0, "marked outlier lane zeroed in INT8 vector");
        }
    }

    // 2d. Zero & tiny subnormal vectors -> 0 outliers, 0 NaNs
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
