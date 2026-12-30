// fork (INKCACHEUX): pure checks of the expert-cache policy pieces (no model, no GPU)
//   GS1 layer / MiB list parsing, GS4 heat save + reload + blend + mismatch, #249 fit and minimax choice, GS9 schedule
#include "../src/llama-moe-cache-policy.h"
#include "../src/llama-moe-cache.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

static void test_slot_floor() {
    CHECK(llama_moe_cache_floor_slots(4, 10, 135) == 40);
    CHECK(llama_moe_cache_floor_slots(16, 10, 135) == 135);
    using group = llama_moe_cache_floor_group; // slots, floor, experts
    const auto one = [](size_t, int32_t n) { return (size_t) n; };
    { // two short of the floor: they come from the group with the largest share
        std::vector<group> g = { { 38, 40, 100 }, { 60, 40, 100 }, { 60, 40, 200 } };
        CHECK(llama_moe_cache_slot_floor(g, one));
        CHECK(g[0].slots == 40 && g[1].slots == 58 && g[2].slots == 60);
    }
    { // nobody is short
        std::vector<group> g = { { 40, 40, 100 }, { 60, 40, 100 } };
        CHECK(!llama_moe_cache_slot_floor(g, one) && g[0].slots == 40 && g[1].slots == 60);
    }
    { // one slot too few for every floor: nothing changes; with that slot all are at the floor
        std::vector<group> g = { { 20, 40, 100 }, { 59, 40, 100 } };
        CHECK(!llama_moe_cache_slot_floor(g, one) && g[0].slots == 20 && g[1].slots == 59);
        g[1].slots = 60;
        CHECK(llama_moe_cache_slot_floor(g, one) && g[0].slots == 40 && g[1].slots == 40);
    }
    { // a floor above the experts there are
        std::vector<group> g = { { 20, 21, 20 }, { 90, 40, 100 } };
        CHECK(!llama_moe_cache_slot_floor(g, one) && g[0].slots == 20 && g[1].slots == 90);
    }
    { // slots of different size: the bytes are the limit, not the count
        std::vector<group> g = { { 39, 40, 100 }, { 60, 40, 100 } };
        const auto size = [](size_t ig, int32_t n) { return (size_t) n*(ig == 0 ? 5 : 2); };
        CHECK(llama_moe_cache_slot_floor(g, size) && g[0].slots == 40 && g[1].slots == 57);
    }
    // Mistral 5 Nano 3.56 bpw on 16 GB, 8,226 MiB of cache: layers of the group, experts of one, slots, bytes of a slot
    struct geom { int32_t layers, n_expert, slots; size_t slot_bytes; };
    const std::vector<geom> nano = {
        { 1, 135, 30, 3342336 }, { 1, 140, 31, 3342336 }, { 1, 162, 36, 3342336 }, { 3, 196, 134, 3342336 }, { 1, 161, 36, 3342336 },
        { 1, 167, 37, 3342336 }, { 1, 341, 77, 3342336 }, { 1, 359, 81, 3342336 }, { 1, 305, 69, 3342336 }, { 1, 343, 77, 3342336 },
        { 1, 342, 77, 3342336 }, { 1, 328, 74, 3342336 }, { 1, 331, 75, 3342336 }, { 2, 268, 122, 3342336 }, { 1, 214, 48, 3342336 },
        { 1, 263, 59, 3342336 }, { 1, 261, 59, 3342336 }, { 1, 280, 63, 3342336 }, { 1, 275, 62, 3342336 }, { 1, 186, 41, 3342336 },
        { 2, 188, 85, 3342336 }, { 1, 190, 42, 3342336 }, { 1, 191, 42, 3342336 }, { 1, 185, 41, 3342336 }, { 1, 377, 85, 2015232 },
        { 1, 372, 84, 2015232 }, { 1, 350, 79, 2015232 }, { 3, 316, 217, 2015232 }, { 1, 351, 79, 2015232 }, { 1, 345, 78, 2015232 },
        { 1, 171, 38, 2015232 }, { 1, 153, 34, 2015232 }, { 1, 207, 46, 2015232 }, { 1, 169, 37, 2015232 }, { 1, 170, 38, 2015232 },
        { 1, 184, 41, 2015232 }, { 1, 181, 40, 2015232 }, { 2, 244, 111, 2015232 }, { 1, 298, 67, 2015232 }, { 1, 249, 56, 2015232 },
        { 1, 251, 56, 2015232 }, { 1, 232, 52, 2015232 }, { 1, 237, 53, 2015232 }, { 1, 326, 74, 2015232 }, { 2, 324, 148, 2015232 },
        { 1, 322, 73, 2015232 }, { 1, 321, 72, 2015232 }, { 1, 327, 74, 2015232 }
    };
    for (const int32_t tokens : { 3, 4, 5, 8, 16 }) {
        std::vector<group> g;
        size_t before = 0;
        for (const auto & n : nano) {
            g.push_back({ n.slots, llama_moe_cache_floor_slots(tokens, 10, n.n_expert), n.layers*n.n_expert });
            before += n.slots*n.slot_bytes;
        }
        const bool changed = llama_moe_cache_slot_floor(g, [&](size_t ig, int32_t n) { return n*(nano[ig].slot_bytes); });
        CHECK(changed == (tokens == 4 || tokens == 5)); // 3: nobody short, 8 and 16: too small for all
        size_t  after = 0;
        int32_t low = 0, raised = 0, given = 0;
        for (size_t ig = 0; ig < g.size(); ++ig) {
            after  += g[ig].slots*nano[ig].slot_bytes;
            low    += g[ig].slots < g[ig].floor;
            raised += std::max(0, g[ig].slots - nano[ig].slots);
            given  += std::max(0, nano[ig].slots - g[ig].slots);
            CHECK(changed || g[ig].slots == nano[ig].slots);
        }
        CHECK(after <= before && before - after < 2*1671168);
        CHECK(!changed || low == 0);
        if (tokens == 4) {
            CHECK(raised == 43);
            printf("slot floor, Nano 16 GB, 4 tokens: %d slots more, %d fewer:", raised, given);
            for (size_t ig = 0; ig < g.size(); ++ig) {
                if (g[ig].slots != nano[ig].slots) {
                    printf(" %dx%d:%d>%d", nano[ig].layers, nano[ig].n_expert, nano[ig].slots, g[ig].slots);
                }
            }
            printf("\n");
        }
    }
    // the switch
    set_env("LLAMA_MOE_CACHE_ROUND_TOKENS", "4");
    { llama_moe_cache_controls c; c.from_env(4); CHECK(c.floor_tokens == 0); }
    set_env("LLAMA_MOE_CACHE_SLOT_FLOOR", "1");
    { llama_moe_cache_controls c; c.from_env(4); CHECK(c.floor_tokens == 4); }
    set_env("LLAMA_MOE_CACHE_SLOTS", "64");
    { llama_moe_cache_controls c; c.from_env(4); CHECK(c.floor_tokens == 0); }
    set_env("LLAMA_MOE_CACHE_SLOTS", nullptr);
    set_env("LLAMA_MOE_CACHE_SLOT_FLOOR", nullptr);
    set_env("LLAMA_MOE_CACHE_ROUND_TOKENS", nullptr);
}

static void test_parse() {
    std::vector<uint8_t> m;
    std::string err;
    CHECK(llama_moe_cache_parse_layers("0,4-6,9", 10, m, err));
    CHECK(m.size() == 10 && m[0] && !m[1] && m[4] && m[5] && m[6] && !m[7] && m[9]);
    CHECK(!llama_moe_cache_parse_layers("0,4-20", 10, m, err));
    CHECK(!llama_moe_cache_parse_layers("3-1", 10, m, err));
    CHECK(!llama_moe_cache_parse_layers("1,,2", 10, m, err));
    CHECK(!llama_moe_cache_parse_layers("a", 10, m, err));
    CHECK(!llama_moe_cache_parse_layers("", 10, m, err));

    std::vector<double> mib;
    CHECK(llama_moe_cache_parse_mib_list("4096,2048.5", mib) && mib.size() == 2 && mib[1] == 2048.5);
    CHECK(!llama_moe_cache_parse_mib_list("4096,-1", mib));
    CHECK(!llama_moe_cache_parse_mib_list("x", mib));

    llama_moe_cache_controls c;
    set_env("LLAMA_MOE_CACHE_DEV_MIB", "1000");
    set_env("LLAMA_MOE_CACHE_LAYERS", "2-3");
    c.from_env(8);
    CHECK(c.dev_budget_mib(0) == 1000 && c.dev_budget_mib(3) == 1000);
    CHECK(!c.layer_selected(1) && c.layer_selected(2) && c.layer_selected(3) && !c.layer_selected(4));
    llama_moe_cache_controls c2;
    set_env("LLAMA_MOE_CACHE_DEV_MIB", "1000,500");
    set_env("LLAMA_MOE_CACHE_SLOTS", "64");
    c2.from_env(8);
    CHECK(c2.slots == 64 && c2.dev_mib.empty()); // the slot count wins
    set_env("LLAMA_MOE_CACHE_DEV_MIB", nullptr);
    set_env("LLAMA_MOE_CACHE_SLOTS", nullptr);
    set_env("LLAMA_MOE_CACHE_LAYERS", nullptr);
    llama_moe_cache_controls c3;
    c3.from_env(8);
    CHECK(!c3.any() && c3.dev_budget_mib(0) < 0 && c3.layer_selected(7) && !c3.req_stats && !c3.boundary);
}

static void test_prior() {
    int32_t il, e;
    double count;
    CHECK(llama_moe_cache_parse_prior("  41\t511 3.25e2  # last expert\r", il, e, count) && il == 41 && e == 511 && count == 325);
    CHECK(llama_moe_cache_parse_prior("1 2 3", il, e, count) && count == 3);
    CHECK(llama_moe_cache_parse_prior("  #" + std::string(512, 'x'), il, e, count) && count == 0);
    CHECK(llama_moe_cache_parse_prior("  \r", il, e, count) && count == 0);
    for (const char * line : { "-1 1 2", "0 -2 1", "0 1 -2", "1 2", "0 0 3e999", "0 0 nan", "0 0 inf", "1 2 3junk",
                              "1 2 3 4", "0+1 2", "1 2.5 3", "99999999999999999999999 1 3" }) {
        CHECK(!llama_moe_cache_parse_prior(line, il, e, count));
    }
}

static void test_heat() {
    char path[256];
    snprintf(path, sizeof(path), "test-moe-heat-%d.bin", (int) std::rand());
    std::remove(path);
    set_env("LLAMA_MOE_CACHE_HEAT", path);
    set_env("LLAMA_MOE_CACHE_HEAT_WEIGHT", "0.25");
    set_env("LLAMA_MOE_CACHE_HEAT_SAVE_S", "0");

    llama_moe_cache_heat h;
    h.init(2, 4, 1234);
    CHECK(h.on());
    CHECK(!h.load()); // no file yet
    CHECK(!h.save()); // nothing learned
    const int32_t ids0[] = { 1, 2, 1, 3 }; // 2 rows x 2 used in layer 0
    h.observe(0, ids0, 4);
    h.add_rows(0, 2);
    CHECK(h.save());
    auto r = h.rates();
    CHECK(r[0] == 0.0f && r[1] == 1.0f && r[2] == 0.5f && r[3] == 0.5f && r[4] == 0.0f);

    llama_moe_cache_heat h2;
    h2.init(2, 4, 1234);
    CHECK(h2.load());
    CHECK(h2.rate_old.size() == 8 && h2.rate_old[1] == 1.0f);
    const int32_t ids1[] = { 0, 2 }; // 1 row
    h2.observe(0, ids1, 2);
    h2.add_rows(0, 1);
    r = h2.rates(); // old*(0.75) + new*(0.25)
    CHECK(std::fabs(r[0] - 0.25f) < 1e-6f && std::fabs(r[1] - 0.75f) < 1e-6f && std::fabs(r[2] - 0.625f) < 1e-6f);
    CHECK(r[5] == 0.0f); // layer 1 saw no rows: old rate (0) kept
    h2.maybe_save();     // save_s = 0 and new rows: saves
    llama_moe_cache_heat h3;
    h3.init(2, 4, 1234);
    CHECK(h3.load() && std::fabs(h3.rate_old[2] - 0.625f) < 1e-6f);

    llama_moe_cache_heat h4;
    h4.init(2, 4, 999); // other layout
    CHECK(!h4.load());
    llama_moe_cache_heat h5;
    h5.init(3, 4, 1234);
    CHECK(!h5.load());

    std::remove(path);
    set_env("LLAMA_MOE_CACHE_HEAT", nullptr);
    llama_moe_cache_heat off;
    off.init(2, 4, 1);
    CHECK(!off.on());
}

// synthetic layer: CPU a + c*k + d*m, GPU g0 + g*m, the layer takes the max, plus noise
static double layer_ms(size_t n, size_t m, std::mt19937 & rng) {
    const double a = 0.20, c = 0.08, d = 0.02, g0 = 0.15, g = 0.12;
    const size_t k = n - m;
    const double cpu = k > 0 ? a + c*k + d*m : 0.0;
    const double gpu = g0 + g*m;
    std::normal_distribution<double> noise(0.0, 0.005);
    return std::max(cpu, gpu) + noise(rng);
}

static void test_fit_minimax() {
    // feed the fitter directly (no clocks): samples at mixed splits
    llama_moe_split_policy p;
    set_env("LLAMA_MOE_CACHE_SPLIT", "minimax");
    p.init(0.5f);
    CHECK(p.mode == llama_moe_split_policy::MINIMAX);
    std::mt19937 rng(42);
    for (int it = 0; it < 400; ++it) {
        const size_t n = 4 + it % 9;
        const size_t m = (it*7) % (n + 1);
        const size_t k = n - m;
        const double y = layer_ms(n, m, rng);
        const double xc[3] = { 1.0, (double) k, (double) m };
        const double xg[2] = { 1.0, (double) m };
        // label by the true bounding branch (the online path labels by the fitted one)
        const double cpu = k > 0 ? 0.20 + 0.08*k + 0.02*m : 0.0, gpu = 0.15 + 0.12*m;
        if (k > 0 && cpu >= gpu) { p.cpu.add(xc, y); p.cpu.solve(true); }
        else { p.gpu.add(xg, y); p.gpu.solve(false); p.n_gpu_pcie += m > 0; }
    }
    CHECK(p.ready());
    fprintf(stderr, "fit: CPU %.4f %.4f %.4f GPU %.4f %.4f\n", p.cpu.theta[0], p.cpu.theta[1], p.cpu.theta[2], p.gpu.theta[0], p.gpu.theta[1]);
    CHECK(std::fabs(p.cpu.theta[1] - 0.08) < 0.01 && std::fabs(p.gpu.theta[1] - 0.12) < 0.01);
    CHECK(p.cpu.theta[2] <= p.cpu.theta[1]);
    // n = 10, true max(CPU, GPU) by PCIe count m: m=4 0.76, m=5 0.75 (best), m=6 0.87; extremes m=0 1.00, m=10 1.35
    uint32_t carry = 0;
    p.n_lookups = 1;
    const size_t n_cpu = p.n_cpu(10, carry);
    fprintf(stderr, "minimax: n 10 -> %zu on the CPU\n", n_cpu);
    CHECK(n_cpu == 5 || n_cpu == 6);
    set_env("LLAMA_MOE_CACHE_SPLIT", nullptr);
}

static void test_online_and_sched() {
    // online path through on_ids/record with real (sleep-free) timestamps: just check bookkeeping and windows
    set_env("LLAMA_MOE_CACHE_SPLIT", "sched");
    llama_moe_split_policy p;
    p.init(0.83f);
    CHECK(p.mode == llama_moe_split_policy::SCHED && std::fabs(p.frac - 0.17) < 1e-6);
    uint32_t carry = 0;
    size_t tot_cpu = 0, tot = 0;
    for (int i = 0; i < 1000; ++i) { tot_cpu += p.n_cpu(7, carry); tot += 7; }
    CHECK(std::fabs((double) tot_cpu/tot - 0.83) < 0.01); // the carry keeps the share right on average
    // fake a ready fit, then run windows: updates at 48, 144, 240 only
    p.cpu.n = 100; p.gpu.n = 100; p.n_gpu_pcie = 50;
    p.cpu.theta[1] = 0.08; p.gpu.theta[1] = 0.12;
    for (int w = 0; w < 300; ++w) {
        for (int il = 0; il < 4; ++il) { p.on_ids(il, 1); } // no record(): no samples, the fake fit stays
        p.window_end();
    }
    CHECK(p.n_windows == 300);
    CHECK(p.n_updates == 3);
    // 0.08/(0.08 + 1.85*0.12) = 0.265 -> 0.25 on the 0.05 grid
    CHECK(std::fabs(p.frac - 0.25) < 1e-9);
    CHECK(p.frac_hist.size() == 4);
    // prompt windows do not count
    const int64_t nw = p.n_windows;
    for (int il = 0; il < 4; ++il) { p.on_ids(il, 512); }
    p.window_end();
    CHECK(p.n_windows == nw);

    set_env("LLAMA_MOE_CACHE_SPLIT", nullptr);
    set_env("LLAMA_MOE_CACHE_SPLIT_Q256", "64");
    llama_moe_split_policy f;
    f.init(0.5f);
    CHECK(f.mode == llama_moe_split_policy::FIXED && f.frac == 0.25);
    set_env("LLAMA_MOE_CACHE_SPLIT_Q256", nullptr);

    set_env("LLAMA_MOE_CACHE_SPLIT", "minimax");
    llama_moe_split_policy z;
    z.init(0.0f); // no CPU share: no CPU part, policy off
    CHECK(!z.active());
    set_env("LLAMA_MOE_CACHE_SPLIT", nullptr);
    llama_moe_split_policy o;
    o.init(0.5f);
    CHECK(!o.active());
}

static void test_multigpu_budgets() {
    constexpr size_t MiB = 1024ull * 1024ull;
    constexpr size_t GiB = 1024ull * MiB;
    constexpr size_t MIN_DEV = 256 * MiB;
    constexpr size_t SLACK   = 64 * MiB;

    // 1. Single GPU exact parity
    {
        auto b = llama_moe_cache_plan_auto_budgets({ { 10 * GiB, 2 * GiB, 12 * GiB } }, MIN_DEV, SLACK);
        CHECK(b.size() == 1 && b[0] == 8 * GiB);
        auto capped = llama_moe_cache_plan_auto_budgets({ { 10 * GiB, 2 * GiB, 4 * GiB } }, MIN_DEV, SLACK);
        CHECK(capped.size() == 1 && capped[0] == 4 * GiB + SLACK);
        auto small = llama_moe_cache_plan_auto_budgets({ { 2 * GiB + 200 * MiB, 2 * GiB, 4 * GiB } }, MIN_DEV, SLACK);
        CHECK(small.size() == 1 && small[0] == 0);
    }

    // 2. Asymmetric 2-GPU (8 GB + 12 GB): tight GPU0 must NOT throttle roomier GPU1
    {
        auto b = llama_moe_cache_plan_auto_budgets({
            { 5 * GiB, 2 * GiB, 8 * GiB },
            { 10 * GiB, 2 * GiB, 8 * GiB },
        }, MIN_DEV, SLACK);
        CHECK(b.size() == 2 && b[0] == 3 * GiB && b[1] == 8 * GiB);
    }

    // 3. One GPU VRAM-tight (< 256 MiB spare) must NOT disable the other GPU's cache
    {
        auto b = llama_moe_cache_plan_auto_budgets({
            { 2 * GiB + 128 * MiB, 2 * GiB, 8 * GiB },
            { 9 * GiB, 2 * GiB, 8 * GiB },
        }, MIN_DEV, SLACK);
        CHECK(b.size() == 2 && b[0] == 0 && b[1] == 7 * GiB);
    }

    // 4. GPU with 0 host experts gets 0; reserve >= free gets 0; overflow-safe slack
    {
        auto b = llama_moe_cache_plan_auto_budgets({
            { 10 * GiB, 2 * GiB, 0 },
            { 1 * GiB, 2 * GiB, 4 * GiB },
            { 10 * GiB, 2 * GiB, SIZE_MAX - 16 },
        }, MIN_DEV, SLACK);
        CHECK(b.size() == 3 && b[0] == 0 && b[1] == 0 && b[2] == 8 * GiB);
    }

    // 5. Explicit --moe-cache-mib water-filling with surplus redistribution
    {
        // Symmetric uncapped: exact proportional split
        auto sym = llama_moe_cache_plan_explicit_budgets({
            { 1.0, 10 * GiB, 10 * GiB },
            { 1.0, 10 * GiB, 10 * GiB },
        }, 12 * GiB, SLACK);
        CHECK(sym.size() == 2 && sym[0] == 6 * GiB && sym[1] == 6 * GiB);

        // GPU0 only has 3 GiB host experts (+ 64 MiB slack); surplus flows to GPU1 (up to GPU1's free/host cap)
        auto asym = llama_moe_cache_plan_explicit_budgets({
            { 1.0, 3 * GiB, 12 * GiB },
            { 1.0, 12 * GiB, 12 * GiB },
        }, 12 * GiB, SLACK);
        CHECK(asym.size() == 2 && asym[0] == 3 * GiB + SLACK && asym[1] == 9 * GiB - SLACK);

        // Respects GPU1 free VRAM cap during redistribution
        auto fcap = llama_moe_cache_plan_explicit_budgets({
            { 1.0, 2 * GiB, 12 * GiB },
            { 1.0, 12 * GiB, 6 * GiB },
        }, 12 * GiB, SLACK);
        CHECK(fcap.size() == 2 && fcap[0] == 2 * GiB + SLACK && fcap[1] == 6 * GiB);

        // Zero split weights fall back to uniform across active GPUs
        auto zero_w = llama_moe_cache_plan_explicit_budgets({
            { 0.0, 8 * GiB, 0 },
            { 0.0, 8 * GiB, 0 },
        }, 10 * GiB, SLACK);
        CHECK(zero_w.size() == 2 && zero_w[0] == 5 * GiB && zero_w[1] == 5 * GiB);
    }
}

static void test_ssd_skip() {
    // 1. DeepSeek-V4.1 6-expert decode: top-4 protected even when unsorted, ranks 5-6 cold SSD misses within bottom 15% dropped
    {
        // Unsorted weights summing to 1.0:
        // Sorted descending: idx2 (0.30), idx0 (0.25), idx4 (0.20), idx1 (0.13) [top-4 protected]
        //                    idx5 (0.07), idx3 (0.05) [ranks 4 & 5, sum = 0.12 <= 0.15]
        const int32_t ids[6]   = { 10, 20, 30, 40, 50, 60 };
        const float   w[6]     = { 0.25f, 0.13f, 0.30f, 0.05f, 0.20f, 0.07f };
        const uint8_t fast[6]  = { 0, 0, 0, 0, 0, 0 }; // all cold SSD misses
        uint8_t drop[6]        = {};
        float   out_un[6]      = {};
        float   out_re[6]      = {};

        // Unscaled (renorm=false): idx3 and idx5 dropped, top-4 kept unchanged
        int nd = llama_moe_ssd_skip_reconcile_and_weights(ids, w, fast, 1, 6, 0.15f, 4, false, drop, out_un);
        CHECK(nd == 2 && drop[3] == 1 && drop[5] == 1 && drop[0] == 0 && drop[1] == 0 && drop[2] == 0 && drop[4] == 0);
        CHECK(out_un[3] == 0.0f && out_un[5] == 0.0f && std::fabs(out_un[2] - 0.30f) < 1e-6f);

        // Rescaled (renorm=true): kept weights scaled by 1.0 / 0.88 so sum == 1.0
        nd = llama_moe_ssd_skip_reconcile_and_weights(ids, w, fast, 1, 6, 0.15f, 4, true, drop, out_re);
        CHECK(nd == 2);
        float s = 0.0f;
        for (int i = 0; i < 6; ++i) { s += out_re[i]; }
        CHECK(std::fabs(s - 1.0f) < 1e-5f && out_re[3] == 0.0f && out_re[5] == 0.0f);
    }

    // 2. Fast experts (VRAM or 74 GiB RAM tier hits) are NEVER skipped even in ranks 5-6
    {
        const int32_t ids[6]  = { 1, 2, 3, 4, 5, 6 };
        const float   w[6]    = { 0.30f, 0.25f, 0.20f, 0.13f, 0.07f, 0.05f };
        const uint8_t fast[6] = { 0, 0, 0, 0, 1, 0 }; // idx4 is RAM-tier hit, idx5 is cold SSD miss
        uint8_t drop[6]       = {};
        float   out[6]        = {};
        const int nd = llama_moe_ssd_skip_reconcile_and_weights(ids, w, fast, 1, 6, 0.15f, 4, false, drop, out);
        CHECK(nd == 1 && drop[4] == 0 && drop[5] == 1);
    }

    // 3. Budget cap respected: rank 5 (0.09) dropped, rank 4 (0.10) kept because 0.09 + 0.10 = 0.19 > 0.15
    {
        const int32_t ids[6]  = { 1, 2, 3, 4, 5, 6 };
        const float   w[6]    = { 0.28f, 0.22f, 0.17f, 0.14f, 0.10f, 0.09f };
        const uint8_t fast[6] = { 0, 0, 0, 0, 0, 0 };
        uint8_t drop[6]       = {};
        float   out[6]        = {};
        const int nd = llama_moe_ssd_skip_reconcile_and_weights(ids, w, fast, 1, 6, 0.15f, 4, false, drop, out);
        CHECK(nd == 1 && drop[5] == 1 && drop[4] == 0);
    }

    // 4. Multi-token reconciliation (4-user decode): expert 99 dropped by tok0 (rank 5) is KEPT by tok1 (rank 0) -> un-dropped for tok0!
    {
        const int32_t ids[12]  = { 1, 2, 3, 4, 5, 99,   99, 10, 11, 12, 13, 14 };
        const float   w[12]    = { 0.30f, 0.25f, 0.20f, 0.13f, 0.07f, 0.05f,
                                   0.35f, 0.25f, 0.18f, 0.12f, 0.06f, 0.04f };
        const uint8_t fast[12] = { 0,0,0,0,0,0,  0,0,0,0,0,0 };
        uint8_t drop[12]       = {};
        float   out[12]        = {};
        const int nd = llama_moe_ssd_skip_reconcile_and_weights(ids, w, fast, 2, 6, 0.15f, 4, false, drop, out);
        // tok0: expert 5 dropped, expert 99 un-dropped (kept by tok1); tok1: experts 13 & 14 dropped -> 3 dropped routes total
        CHECK(nd == 3 && drop[4] == 1 && drop[5] == 0 && drop[6] == 0 && drop[10] == 1 && drop[11] == 1);
    }
}

// MOECACHE-OFF-IGNORED: the context auto-sizes only when no size was given and the mode is not an explicit OFF
static void test_auto_allowed() {
    const size_t MAXS = (size_t) -1;
    CHECK( llama_moe_cache_auto_allowed(0, LLAMA_MOE_CACHE_MODE_UNSPECIFIED));      // unset size, unspecified mode: auto-size (default, unchanged)
    CHECK( llama_moe_cache_auto_allowed(0, LLAMA_MOE_CACHE_MODE_AUTO));       // auto
    CHECK( llama_moe_cache_auto_allowed(0, LLAMA_MOE_CACHE_MODE_ON));       // on
    CHECK(!llama_moe_cache_auto_allowed(0, LLAMA_MOE_CACHE_MODE_OFF));       // explicit off: never
    CHECK(!llama_moe_cache_auto_allowed(MAXS, LLAMA_MOE_CACHE_MODE_UNSPECIFIED));   // --moe-cache-mib 0 (SIZE_MAX): off
    CHECK(!llama_moe_cache_auto_allowed(MAXS, LLAMA_MOE_CACHE_MODE_OFF));
    CHECK(!llama_moe_cache_auto_allowed(4096ull << 20, LLAMA_MOE_CACHE_MODE_AUTO)); // explicit size: no auto-size
}
static void test_verify_routes() {
    // The root already counted, one fully masked row, a repeated expert, and a rejected suffix.
    const llama_moe_cache_verify_routes routes = { 7, 3, { 0, 1, -1,   1, 1, 2,   -1, 4, -1,   2, 3, -1 }, { -1, 1, 2, 3 } };
    for (int kept = 1; kept <= 4; ++kept) {
        int clock = 1;
        int hits[4] = { 1, 1, 0, 0 };
        routes.accept(0, kept, 4, [&](int e) { hits[e]++; }, [&] { clock++; });
        CHECK(clock == kept);
        CHECK(hits[0] == 1 && hits[1] == 1 + (kept >= 2));
        CHECK(hits[2] == (kept >= 2) + (kept == 4) && hits[3] == (kept == 4));
    }
    routes.accept(0, 9, 4, [](int) { CHECK(false); }, [] { CHECK(false); });

    // Two slots in reverse order and a continuation in a separate ubatch.
    const llama_moe_cache_verify_routes mixed = { 7, 1, { 0, 1, 2, 3, 4 }, { -1, 4, 5, -1, 1 } };
    const llama_moe_cache_verify_routes tail  = { 7, 1, { 5 }, { 2 } };
    std::vector<int> promoted;
    int ticks = 0;
    for (const auto * r : { &mixed, &tail }) {
        auto promote = [&](int e) { promoted.push_back(e); };
        auto tick = [&] { ++ticks; };
        r->accept(0, 3, 6, promote, tick);
        r->accept(3, 2, 6, promote, tick);
    }
    CHECK(ticks == 3 && promoted == std::vector<int>({ 4, 1, 5 }));
}

int main() {
    CHECK(llama_moe_cache::test_rejected_resize());
    test_verify_routes();
    test_auto_allowed();
    test_parse();
    test_slot_floor();
    test_prior();
    test_heat();
    test_fit_minimax();
    test_online_and_sched();
    test_multigpu_budgets();
    test_ssd_skip();
    if (n_fail) {
        fprintf(stderr, "test-moe-cache-policy: %d FAILED\n", n_fail);
        return 1;
    }
    fprintf(stderr, "test-moe-cache-policy: OK\n");
    return 0;
}
