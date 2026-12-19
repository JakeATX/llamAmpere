// Pure-CPU unit & regression tests for NANO-CLIMB unit A (LLAMA_NANO_Q8MV).
// Runs without a GPU device.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "ggml-nano-q8mv.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>

static int g_pass = 0;
static int g_fail = 0;

#define NANO_CHECK(cond) do {                                                        \
    if (cond) {                                                                      \
        ++g_pass;                                                                    \
    } else {                                                                         \
        ++g_fail;                                                                    \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
    }                                                                                \
} while (0)

static bool tensor_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// BLOCKER 1 reproduction: direct ggml_gallocr allocation of two RMS_NORM+MUL pairs followed by
// y0 = W0 * n0, y1 = W1 * n1, concat(y0, y1) legally reuses n0's buffer for y1.
static void test_normq_gallocr_alias_repro() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    NANO_CHECK(cpu != nullptr);
    if (!cpu) {
        return;
    }

    const int64_t K = 3072;
    const int64_t M = 3072;

    ggml_init_params wp = { ggml_tensor_overhead() * 8,  nullptr, true };
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context_ptr wctx(ggml_init(wp));
    ggml_context_ptr ictx(ggml_init(ip));
    ggml_context_ptr gctx(ggml_init(gp));
    NANO_CHECK(wctx && ictx && gctx);

    ggml_tensor * w0 = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, K, M);
    ggml_tensor * w1 = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, K, M);
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), cpu));
    NANO_CHECK(wbuf != nullptr);
    if (wbuf) {
        ggml_backend_buffer_set_usage(wbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    ggml_tensor * x0 = ggml_new_tensor_2d(ictx.get(), GGML_TYPE_F32, K, 1);
    ggml_tensor * g0 = ggml_new_tensor_1d(ictx.get(), GGML_TYPE_F32, K);
    ggml_tensor * x1 = ggml_new_tensor_2d(ictx.get(), GGML_TYPE_F32, K, 1);
    ggml_tensor * g1 = ggml_new_tensor_1d(ictx.get(), GGML_TYPE_F32, K);
    ggml_backend_buffer_ptr ibuf(ggml_backend_alloc_ctx_tensors(ictx.get(), cpu));
    NANO_CHECK(ibuf != nullptr);

    ggml_tensor * r0  = ggml_rms_norm(gctx.get(), x0, 1e-5f);
    ggml_tensor * n0  = ggml_mul(gctx.get(), r0, g0);
    ggml_tensor * r1  = ggml_rms_norm(gctx.get(), x1, 1e-5f);
    ggml_tensor * n1  = ggml_mul(gctx.get(), r1, g1);
    ggml_tensor * y0  = ggml_mul_mat(gctx.get(), w0, n0);
    ggml_tensor * y1  = ggml_mul_mat(gctx.get(), w1, n1);
    ggml_tensor * out = ggml_concat(gctx.get(), y0, y1, 0);

    ggml_cgraph * cg = ggml_new_graph_custom(gctx.get(), 32, false);
    ggml_build_forward_expand(cg, n0);
    ggml_build_forward_expand(cg, n1);
    ggml_build_forward_expand(cg, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    NANO_CHECK(galloc != nullptr);
    if (galloc) {
        NANO_CHECK(ggml_gallocr_alloc_graph(galloc, cg));
        // Confirm exact NORMQ node ordering and legal gallocr storage reuse (y1 overlaps n0).
        NANO_CHECK(ggml_graph_n_nodes(cg) == 7);
        NANO_CHECK(ggml_graph_node(cg, 0) == r0 && ggml_graph_node(cg, 1) == n0);
        NANO_CHECK(ggml_graph_node(cg, 2) == r1 && ggml_graph_node(cg, 3) == n1);
        NANO_CHECK(ggml_graph_node(cg, 4) == y0 && ggml_graph_node(cg, 5) == y1 && ggml_graph_node(cg, 6) == out);
        NANO_CHECK(tensor_ranges_overlap(y1, n0) || tensor_ranges_overlap(y0, n1));
        ggml_gallocr_free(galloc);
    }

    ggml_backend_free(cpu);
}

// SHOULD-FIX 2: verify the lock-free [lo, hi) envelope invariant used by ggml_cuda_q8p_classify
// so non-planar compute buffers outside the Q8P weight span skip mutex acquisition while every
// live entry (including views whose root is inside the span) is always covered across inserts/erases.
static void test_q8p_envelope_invariants() {
    std::map<uintptr_t, size_t> reg;
    uintptr_t lo = 0;
    uintptr_t hi = 0;

    auto update_bounds = [&]() {
        if (reg.empty()) {
            hi = 0;
            lo = 0;
            return;
        }
        lo = reg.begin()->first;
        hi = 0;
        for (const auto & kv : reg) {
            const uintptr_t end = kv.first + kv.second;
            if (end > hi) {
                hi = end;
            }
        }
    };
    auto maybe_in_range = [&](uintptr_t ptr) -> bool {
        return ptr != 0 && hi != 0 && ptr >= lo && ptr < hi;
    };

    // Empty registry: never hits.
    NANO_CHECK(!maybe_in_range(0x10000));

    // Insert middle range [0x20000, 0x24000).
    reg[0x20000] = 0x4000;
    update_bounds();
    NANO_CHECK(!maybe_in_range(0x1FFFF));
    NANO_CHECK( maybe_in_range(0x20000));
    NANO_CHECK( maybe_in_range(0x20110)); // +272 B incompatible view inside planar range
    NANO_CHECK( maybe_in_range(0x23FFF));
    NANO_CHECK(!maybe_in_range(0x24000));
    NANO_CHECK(!maybe_in_range(0x80000)); // compute buffer above weight allocation skips lock

    // Expand downward [0x10000, 0x12000) and upward [0x40000, 0x48000).
    reg[0x10000] = 0x2000;
    update_bounds();
    NANO_CHECK(lo == 0x10000 && hi == 0x24000);
    NANO_CHECK(maybe_in_range(0x10000) && maybe_in_range(0x20000));
    reg[0x40000] = 0x8000;
    update_bounds();
    NANO_CHECK(lo == 0x10000 && hi == 0x48000);
    NANO_CHECK(!maybe_in_range(0x0FFFF) && !maybe_in_range(0x48000));

    // Erase lower and upper entries: remaining middle entry stays covered.
    reg.erase(0x10000);
    update_bounds();
    NANO_CHECK(lo == 0x20000 && hi == 0x48000);
    NANO_CHECK(!maybe_in_range(0x10000) && maybe_in_range(0x20000) && maybe_in_range(0x47FFF));
    reg.erase(0x40000);
    update_bounds();
    NANO_CHECK(lo == 0x20000 && hi == 0x24000);
    NANO_CHECK(maybe_in_range(0x20000) && !maybe_in_range(0x40000));

    // Erase last entry: returns to empty (0 locks).
    reg.erase(0x20000);
    update_bounds();
    NANO_CHECK(lo == 0 && hi == 0 && !maybe_in_range(0x20000));
}

int main() {
    test_normq_gallocr_alias_repro();
    test_q8p_envelope_invariants();

    if (g_fail > 0) {
        std::fprintf(stderr, "test-nano-q8mv-cpu: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::printf("test-nano-q8mv-cpu: %d passed, 0 failed\n", g_pass);
    return 0;
}
