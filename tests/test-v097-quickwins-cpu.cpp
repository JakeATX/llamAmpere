// Unit tests for v0.9.7 quick-wins bundle (CPU):
//   1. Opt-in dflash.tap_mode=hc_mean (build_hc_mean math + env/cparams resolution + null API safety)
//   2. Opt-in universal remaining-budget </think> safety net (env + legacy + threshold + boundary logic)
//   3. Opt-in 4+ user causal-drafter depth cap guard (env + legacy + concurrency cap + cost_depth integration)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "models/models.h"
#include "speculative.h"
#include "speculative-cost-depth.h"
#include "server-think-safety.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

static void test_qwen4exp_hc_mean_math(int64_t n_embd, int64_t hc, int64_t n_tokens) {
    const size_t ctx_size = 16 * 1024 * 1024;
    ggml_init_params ip = { ctx_size, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        return;
    }

    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
    float * x_data = (float *) x->data;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            for (int64_t e = 0; e < n_embd; ++e) {
                const int64_t idx = (t * hc + s) * n_embd + e;
                x_data[idx] = std::sinf((float) (idx + 1) * 0.37f) * (float) (s + 1) - 0.25f * (float) t;
            }
        }
    }

    ggml_tensor * y = llama_model_qwen4exp::graph::build_hc_mean(ctx, x);
    CHECK(y != nullptr, "build_hc_mean returned null");
    CHECK(y->ne[0] == n_embd && y->ne[1] == n_tokens && y->ne[2] == 1 && y->ne[3] == 1,
            "build_hc_mean output shape mismatch");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_cplan plan = ggml_graph_plan(gf, 1, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    const ggml_status st = ggml_graph_compute(gf, &plan);
    CHECK(st == GGML_STATUS_SUCCESS, "ggml_graph_compute failed");

    const float * y_data = (const float *) y->data;
    float max_abs = 0.0f;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_embd; ++e) {
            double ref = 0.0;
            for (int64_t s = 0; s < hc; ++s) {
                ref += (double) x_data[(t * hc + s) * n_embd + e];
            }
            ref /= (double) hc;
            const float got = y_data[t * n_embd + e];
            const float diff = std::fabs(got - (float) ref);
            if (diff > max_abs) {
                max_abs = diff;
            }
        }
    }
    CHECK(max_abs < 1e-5f, "build_hc_mean numerical mismatch vs FP64 reference");
    ggml_free(ctx);
}

static void test_dflash_tap_hc_mean() {
    // 1. Tap mode resolution (strictly opt-in; default OFF)
    CHECK(!llama_model_qwen4exp::graph::resolve_tap_hc_mean(false, nullptr), "default must be false");
    CHECK(!llama_model_qwen4exp::graph::resolve_tap_hc_mean(false, ""), "empty env must keep cparams false");
    CHECK( llama_model_qwen4exp::graph::resolve_tap_hc_mean(true,  nullptr), "cparams true must enable hc_mean");
    CHECK( llama_model_qwen4exp::graph::resolve_tap_hc_mean(false, "hc_mean"), "env hc_mean must opt in");
    CHECK( llama_model_qwen4exp::graph::resolve_tap_hc_mean(false, "1"), "env 1 must opt in");
    CHECK(!llama_model_qwen4exp::graph::resolve_tap_hc_mean(true,  "default"), "env default must override cparams");
    CHECK(!llama_model_qwen4exp::graph::resolve_tap_hc_mean(true,  "0"), "env 0 must override cparams");
    CHECK(!llama_model_qwen4exp::graph::resolve_tap_hc_mean(false, "block_readout"), "unrelated tap_mode keeps cparams");
    CHECK( llama_model_qwen4exp::graph::resolve_tap_hc_mean(true,  "block_readout"), "unrelated tap_mode preserves true cparams");

    // 2. Null-context API safety
    llama_set_embeddings_layer_inp_hc_mean(nullptr, true);
    CHECK(!llama_get_embeddings_layer_inp_hc_mean(nullptr), "null ctx getter must return false");

    // 3. Exact tensor math across multiple HC stream widths
    test_qwen4exp_hc_mean_math(16, 2, 3);
    test_qwen4exp_hc_mean_math(32, 4, 5);
    test_qwen4exp_hc_mean_math(24, 8, 4);
}

static void test_think_safety_net() {
    // 1. Opt-in gating & LLAMA_DEFAULTS=legacy respect
    CHECK(!server_think_safety::enabled_from(nullptr, false), "unset must default OFF");
    CHECK(!server_think_safety::enabled_from("",      false), "empty must default OFF");
    CHECK(!server_think_safety::enabled_from("0",     false), "0 must be OFF");
    CHECK( server_think_safety::enabled_from("1",     false), "1 must enable when non-legacy");
    CHECK(!server_think_safety::enabled_from("1",     true),  "LLAMA_DEFAULTS=legacy must disable");
    CHECK(!server_think_safety::enabled_from(nullptr, true),  "unset + legacy must be OFF");

    // 2. Threshold curve: max_tokens >= 1024 ? min(2048, floor(0.15 * max_tokens)) : -1
    CHECK(server_think_safety::threshold(-1)     == -1, "negative max_tokens inactive");
    CHECK(server_think_safety::threshold(0)      == -1, "0 max_tokens inactive");
    CHECK(server_think_safety::threshold(512)    == -1, "512 max_tokens inactive");
    CHECK(server_think_safety::threshold(1023)   == -1, "1023 max_tokens inactive");
    CHECK(server_think_safety::threshold(1024)   == 153, "1024 threshold == 153");
    CHECK(server_think_safety::threshold(2048)   == 307, "2048 threshold == 307");
    CHECK(server_think_safety::threshold(4096)   == 614, "4096 threshold == 614");
    CHECK(server_think_safety::threshold(13653)  == 2047, "13653 threshold == 2047");
    CHECK(server_think_safety::threshold(13654)  == 2048, "13654 threshold == 2048");
    CHECK(server_think_safety::threshold(32768)  == 2048, "32768 capped at 2048");
    CHECK(server_think_safety::threshold(131072) == 2048, "131072 capped at 2048");

    // 3. Trigger boundaries
    CHECK(!server_think_safety::should_close(1023, 1,   0), "below min max_tokens never closes");
    CHECK(!server_think_safety::should_close(4096, 0,   0), "remaining == 0 does not fire");
    CHECK(!server_think_safety::should_close(4096, -5,  0), "negative remaining does not fire");
    CHECK( server_think_safety::should_close(1024, 153, 0), "exact boundary at 1024 fires");
    CHECK(!server_think_safety::should_close(1024, 154, 0), "one above boundary at 1024 does not fire");
    CHECK( server_think_safety::should_close(4096, 614, 0), "exact boundary at 4096 fires");
    CHECK(!server_think_safety::should_close(4096, 615, 0), "one above boundary at 4096 does not fire");
    CHECK( server_think_safety::should_close(4096, 616, 2), "n_forced=2 shifts boundary by +2");
    CHECK(!server_think_safety::should_close(4096, 617, 2), "one above boundary with n_forced=2 does not fire");
    CHECK( server_think_safety::should_close(4096, 614, -4), "negative n_forced clamped to 0");
    CHECK(!server_think_safety::should_close(4096, 615, -4), "negative n_forced does not lower threshold");
    CHECK( server_think_safety::should_close(65536, 2048, 0), "large budget caps at 2048");
    CHECK(!server_think_safety::should_close(65536, 2049, 0), "large budget 2049 does not fire");
}

static void test_causal_mu_depth_cap() {
    // 1. Opt-in gating & LLAMA_DEFAULTS=legacy respect
    CHECK(!rtb::causal_mu_depth_cap_enabled_from(nullptr, false), "unset must default OFF");
    CHECK(!rtb::causal_mu_depth_cap_enabled_from("",      false), "empty must default OFF");
    CHECK(!rtb::causal_mu_depth_cap_enabled_from("0",     false), "0 must be OFF");
    CHECK( rtb::causal_mu_depth_cap_enabled_from("1",     false), "1 must enable when non-legacy");
    CHECK(!rtb::causal_mu_depth_cap_enabled_from("1",     true),  "LLAMA_DEFAULTS=legacy must disable");

    // 2. Cap semantics
    CHECK(rtb::causal_mu_depth_cap(7, 4, true,  false) == 7, "disabled leaves depth unchanged");
    CHECK(rtb::causal_mu_depth_cap(7, 8, false, true)  == 7, "non-causal drafter leaves depth unchanged");
    CHECK(rtb::causal_mu_depth_cap(7, 1, true,  true)  == 7, "c=1 uncapped");
    CHECK(rtb::causal_mu_depth_cap(7, 2, true,  true)  == 7, "c=2 uncapped");
    CHECK(rtb::causal_mu_depth_cap(7, 3, true,  true)  == 7, "c=3 uncapped");
    CHECK(rtb::causal_mu_depth_cap(7, 4, true,  true)  == 3, "c=4 causal capped to 3");
    CHECK(rtb::causal_mu_depth_cap(15, 8, true, true)  == 3, "c=8 causal capped to 3");
    CHECK(rtb::causal_mu_depth_cap(2, 4, true,  true)  == 2, "depth below cap preserved");
    CHECK(rtb::causal_mu_depth_cap(0, 4, true,  true)  == 0, "zero depth preserved");
    CHECK(rtb::causal_mu_depth_cap(7, 4, true,  true, 4) == 4, "custom cap_4u=4 respected");

    // 3. Integration with rtb::cost_depth and common_speculative_is_causal null safety
    CHECK(!common_speculative_is_causal(nullptr), "null speculative must not report causal");
    rtb::cost_depth cd;
    cd.reset(7);
    const int picked = cd.pick(4096.0);
    CHECK(picked == 7, "cost_depth initial pick == 7");
    CHECK(rtb::causal_mu_depth_cap(picked, 1, true,  true)  == 7, "cost_depth c=1 uncapped");
    CHECK(rtb::causal_mu_depth_cap(picked, 4, true,  false) == 7, "cost_depth disabled uncapped");
    CHECK(rtb::causal_mu_depth_cap(picked, 4, false, true)  == 7, "cost_depth non-causal uncapped");
    CHECK(rtb::causal_mu_depth_cap(picked, 4, true,  true)  == 3, "cost_depth c=4 causal capped to 3");
}

int main() {
    test_dflash_tap_hc_mean();
    test_think_safety_net();
    test_causal_mu_depth_cap();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test-v097-quickwins-cpu (all checks passed)\n");
    return 0;
}
