// CPU test of the measured blocking/async swap planner choice (ggml/src/ggml-cuda/moe-swap-async-gate.h).
#include "../ggml/src/ggml-cuda/moe-swap-async-gate.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

using phase = moe_swap_async_gate_phase;

int main() {
    {   // planner share below 5%: stays blocking after the first window, never tries async
        moe_swap_async_gate g;
        for (int i = 0; i < 63; ++i) { CHECK(!g.on_scope(10.0, 0.4)); }
        CHECK(!g.use_async());
        CHECK(g.on_scope(10.0, 0.4));
        CHECK(g.phase == phase::keep_blocking && !g.use_async());
        for (int i = 0; i < 200; ++i) { CHECK(!g.on_scope(5.0, 0.0)); }
        CHECK(g.phase == phase::keep_blocking);
    }
    {   // share >= 5%: async trial; async faster -> keep async
        moe_swap_async_gate g;
        for (int i = 0; i < 64; ++i) { g.on_scope(10.0, 1.0); }
        CHECK(g.phase == phase::trial_async && g.use_async());
        CHECK(g.blocking_mean_ms == 10.0 && g.plan_share > 0.099 && g.plan_share < 0.101);
        for (int i = 0; i < 64; ++i) { g.on_scope(9.2, 0.0); }
        CHECK(g.phase == phase::keep_async && g.use_async());
    }
    {   // async within 2%: kept; more than 2% slower: back to blocking
        moe_swap_async_gate a, b;
        for (int i = 0; i < 64; ++i) { a.on_scope(10.0, 1.0); b.on_scope(10.0, 1.0); }
        for (int i = 0; i < 64; ++i) { a.on_scope(10.19, 0.0); b.on_scope(10.25, 0.0); }
        CHECK(a.phase == phase::keep_async);
        CHECK(b.phase == phase::keep_blocking && !b.use_async());
    }
    {   // idle gaps and non-positive times are not counted
        moe_swap_async_gate g;
        for (int i = 0; i < 64; ++i) { CHECK(!g.on_scope(5000.0, 0.0)); CHECK(!g.on_scope(0.0, 0.0)); }
        CHECK(g.phase == phase::measure_blocking && g.n == 0);
    }
    std::printf("test-moe-swap-async-gate: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
