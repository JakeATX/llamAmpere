// Host expert pin planner: strict env parsing, RAM floors and caps, layer ranking and rollback (pure, no model).

#include "llama-moe-host-pin-plan.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static const size_t GiB = (size_t) 1 << 30;

static llama_moe_host_pin_config parse(const std::map<std::string, std::string> & env) {
    return llama_moe_host_pin_config::parse([&](const char * name) -> const char * {
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

static llama_moe_host_pin_config linux_cfg(const std::map<std::string, std::string> & env = {}) {
    auto cfg = parse(env);
    cfg.is_windows = false;
    return cfg;
}

static void test_parse() {
    const auto none = parse({});
    CHECK(!none.explicitly_requested() && !none.any_invalid() && !none.windows_opt_in);
    CHECK(none.order == llama_moe_pin_order::hot);

    for (const char * bad : { "-1", "nan", "NaN", "inf", "Inf", "4x", "4 ", " 4", "0x10", "+4", "1e999", "abc", "." }) {
        const auto cfg = parse({ { "LLAMA_MOE_HOST_PIN_BUDGET_GIB", bad } });
        CHECK(cfg.budget_invalid && !cfg.has_budget && !cfg.explicitly_requested());
    }
    for (const char * bad : { "-1", "nan", "inf", "3.5", "12q", "99999999999999999999999" }) {
        const auto cfg = parse({ { "LLAMA_MOE_HOST_PIN_LAYERS", bad }, { "LLAMA_MOE_HOST_PIN_RESERVE_MIB", bad } });
        CHECK(cfg.layers_invalid && cfg.reserve_invalid && !cfg.explicitly_requested());
    }
    CHECK(parse({ { "LLAMA_MOE_HOST_PIN_ORDER", "middle" } }).order_invalid);
    CHECK(parse({ { "LLAMA_MOE_HOST_PIN_WINDOWS", "yes" } }).windows_invalid);
    CHECK(!parse({ { "LLAMA_MOE_HOST_PIN_WINDOWS", "yes" } }).windows_opt_in);

    const auto ok = parse({ { "LLAMA_MOE_HOST_PIN_BUDGET_GIB", "2.5" }, { "LLAMA_MOE_HOST_PIN_LAYERS", "7" },
            { "LLAMA_MOE_HOST_PIN_RESERVE_MIB", "100" }, { "LLAMA_MOE_HOST_PIN_ORDER", "back" },
            { "LLAMA_MOE_HOST_PIN_WINDOWS", "1" } });
    CHECK(ok.explicitly_requested() && !ok.any_invalid() && ok.windows_opt_in);
    CHECK(ok.budget_gib == 2.5 && ok.max_layers == 7 && ok.reserve_mib == 100 && ok.order == llama_moe_pin_order::back);
}

static void test_budget() {
    const auto cfg = linux_cfg();

    CHECK(compute_safe_pin_budget_bytes(cfg, 32 * GiB, 5 * GiB, 0).budget == 0);
    auto r = compute_safe_pin_budget_bytes(cfg, 32 * GiB, 30 * GiB, 0);
    CHECK(r.effective_reserve >= 8 * GiB && r.budget == 16 * GiB);
    r = compute_safe_pin_budget_bytes(cfg, 32 * GiB, 20 * GiB, 0);
    CHECK(r.budget == 12 * GiB);

    r = compute_safe_pin_budget_bytes(cfg, 64 * GiB, 60 * GiB, 0);
    CHECK(r.effective_reserve >= 8 * GiB && r.effective_reserve > 11 * GiB && r.budget == 32 * GiB);

    r = compute_safe_pin_budget_bytes(linux_cfg({ { "LLAMA_MOE_HOST_PIN_BUDGET_GIB", "4" } }), 128 * GiB, 120 * GiB, 0);
    CHECK(r.budget == 4 * GiB);
    r = compute_safe_pin_budget_bytes(linux_cfg({ { "LLAMA_MOE_HOST_PIN_BUDGET_GIB", "1000" } }), 128 * GiB, 20 * GiB, 0);
    CHECK(r.budget == 20 * GiB - r.effective_reserve);
    // a smaller user reserve cannot lower the floor, a larger one raises it
    r = compute_safe_pin_budget_bytes(linux_cfg({ { "LLAMA_MOE_HOST_PIN_RESERVE_MIB", "1" } }), 128 * GiB, 20 * GiB, 0);
    CHECK(r.effective_reserve >= 12 * GiB);
    r = compute_safe_pin_budget_bytes(linux_cfg({ { "LLAMA_MOE_HOST_PIN_RESERVE_MIB", "18446744073709551615" } }),
            128 * GiB, 120 * GiB, 0);
    CHECK(r.budget == 0);

    CHECK(compute_safe_pin_budget_bytes(cfg, 128 * GiB, 0, 0).budget == 0);
    CHECK(compute_safe_pin_budget_bytes(cfg, 0, 100 * GiB, 0).budget == 0);
    CHECK(compute_safe_pin_budget_bytes(cfg, 64 * GiB, 60 * GiB, 40 * GiB).budget == 0);

    const size_t one = compute_safe_pin_budget_bytes(cfg, 128 * GiB, 120 * GiB, 0).budget;
    for (size_t n : { 2, 4 }) {
        auto multi = cfg;
        multi.n_devices = n;
        CHECK(compute_safe_pin_budget_bytes(multi, 128 * GiB, 120 * GiB, 0).budget == one / n);
    }

    auto off = cfg;
    off.no_host = true;
    CHECK(compute_safe_pin_budget_bytes(off, 128 * GiB, 120 * GiB, 0).budget == 0);

    auto win = parse({});
    win.is_windows = true;
    r = compute_safe_pin_budget_bytes(win, 64 * GiB, 60 * GiB, 0);
    CHECK(r.windows_blocked && r.budget == 0);
    CHECK(plan_moe_host_pinning({ { 0, GiB, 1.0 } }, r.budget, SIZE_MAX, llama_moe_pin_order::hot).selected_layers.empty());

    win.windows_opt_in = true;
    r = compute_safe_pin_budget_bytes(win, 64 * GiB, 62 * GiB, 0);
    CHECK(!r.windows_blocked && r.budget == 64 * GiB / 10 * 4);
    r = compute_safe_pin_budget_bytes(win, 64 * GiB, 30 * GiB, 10 * GiB);
    CHECK(r.budget == 30 * GiB - 10 * GiB - r.effective_reserve);
}

using layers_t = std::vector<int32_t>;

static void test_plan() {
    const auto hot = llama_moe_pin_order::hot;

    // density: layer 1 has the same heat in half the bytes
    CHECK(plan_moe_host_pinning({ { 0, 200, 1.0 }, { 1, 100, 1.0 }, { 2, 100, 0.5 } }, 1000, SIZE_MAX, hot)
            .selected_layers == layers_t({ 1, 0, 2 }));
    // looped layers visited twice come first; ties by layer
    const std::vector<llama_moe_pin_layer_cand> loop = { { 0, 100, 1.0 }, { 1, 100, 2.0 }, { 2, 100, 2.0 }, { 3, 100, 1.0 } };
    CHECK(plan_moe_host_pinning(loop, 200, SIZE_MAX, hot).selected_layers == layers_t({ 1, 2 }));
    CHECK(plan_moe_host_pinning(loop, 400, SIZE_MAX, llama_moe_pin_order::front).selected_layers == layers_t({ 1, 2, 0, 3 }));
    CHECK(plan_moe_host_pinning(loop, 400, SIZE_MAX, llama_moe_pin_order::back).selected_layers == layers_t({ 2, 1, 3, 0 }));

    auto capped = plan_moe_host_pinning(loop, 400, 3, hot);
    CHECK(capped.selected_layers == layers_t({ 1, 2, 0 }) && capped.skipped_layers == layers_t({ 3 }));
    CHECK(plan_moe_host_pinning(loop, 400, 0, hot).selected_layers.empty());

    auto packed = plan_moe_host_pinning({ { 0, 60, 3.0 }, { 1, 50, 2.0 }, { 2, 30, 1.0 }, { 3, 0, 9.0 }, { -1, 1, 9.0 },
            { 4, 10, std::nan("") } }, 100, SIZE_MAX, llama_moe_pin_order::front);
    CHECK(packed.selected_layers == layers_t({ 0, 2, 4 }) && packed.skipped_layers == layers_t({ 1 }));
    CHECK(packed.planned_bytes == 100);
}

static void test_alloc() {
    const std::vector<llama_moe_pin_layer_cand> cands = { { 0, 10, 4.0 }, { 1, 20, 3.0 }, { 2, 30, 2.0 }, { 3, 40, 1.0 } };
    for (size_t fail_at = 0; fail_at <= cands.size(); ++fail_at) {
        auto plan = plan_moe_host_pinning(cands, 1000, SIZE_MAX, llama_moe_pin_order::front);
        const layers_t original = plan.selected_layers;
        size_t calls = 0;
        size_t sum = 0;
        const size_t done = plan.execute_alloc([&](int32_t, size_t bytes) {
            if (calls++ == fail_at) {
                return false;
            }
            sum += bytes;
            return true;
        });
        CHECK(calls == (std::min)(fail_at + 1, cands.size()));
        CHECK(done == sum && plan.planned_bytes == sum);
        CHECK(plan.fallback_triggered == (fail_at < cands.size()));
        CHECK(plan.selected_layers.size() == fail_at && plan.selected_bytes.size() == fail_at);
        layers_t joined = plan.selected_layers;
        joined.insert(joined.end(), plan.reverted_layers.begin(), plan.reverted_layers.end());
        CHECK(joined == original);
    }
}

static void test_wddm_auto_pin_cap() {
    const size_t MiB = (size_t) 1 << 20;

    // Unknown or <= 3 GiB physical RAM -> cap is 0
    CHECK(llama_ink_host_wddm_pin_cap(0) == 0);
    CHECK(llama_ink_host_wddm_pin_cap(2 * GiB) == 0);
    CHECK(llama_ink_host_wddm_pin_cap(3 * GiB) == 0);

    // 8 / 16 / 24 / 32 GiB: fixed 1.5 GiB floor below 50% dominates 4%
    CHECK(llama_ink_host_wddm_pin_cap(8 * GiB)  == 2560 * MiB);   // 2.50 GiB
    CHECK(llama_ink_host_wddm_pin_cap(16 * GiB) == 6656 * MiB);   // 6.50 GiB
    CHECK(llama_ink_host_wddm_pin_cap(24 * GiB) == 10752 * MiB);  // 10.50 GiB
    CHECK(llama_ink_host_wddm_pin_cap(32 * GiB) == 14848 * MiB);  // 14.50 GiB

    // Realistic 32 GB Windows 10 host (32,696 MiB = 31.93 GiB)
    const size_t win32_real = 32696 * MiB;
    const size_t win32_cap  = llama_ink_host_wddm_pin_cap(win32_real);
    CHECK(win32_cap == 14812 * MiB); // 16,348 MiB - 1,536 MiB = 14,812 MiB (~14.465 GiB)

    // 48 / 64 / 128 GiB: 4% margin below 50% (= 46% of physical RAM)
    CHECK(llama_ink_host_wddm_pin_cap(48 * GiB)  == 24 * GiB - (48 * GiB * 4) / 100);
    CHECK(llama_ink_host_wddm_pin_cap(64 * GiB)  == 32 * GiB - (64 * GiB * 4) / 100);
    CHECK(llama_ink_host_wddm_pin_cap(128 * GiB) == 64 * GiB - (128 * GiB * 4) / 100);

    // Overflow safety at SIZE_MAX
    const size_t max_cap = llama_ink_host_wddm_pin_cap(SIZE_MAX);
    CHECK(max_cap > 0 && max_cap < SIZE_MAX / 2);

    // Issue #289 scenario on 32,696 MiB Windows WDDM host with 27.0 GiB free and 4.0 GiB headroom:
    // nc37 = 15.09 GiB (15,452 MiB) -> capped on Windows (both mmap and post-load prepare), allowed on Linux.
    const size_t nc37_bytes = 15452 * MiB;
    const size_t nc36_bytes = 15053 * MiB; // 14.70 GiB (still within 1.5 GiB of 50% WDDM cliff)
    const size_t nc35_bytes = 14643 * MiB; // 14.30 GiB (safely below 14.465 GiB cap)
    const size_t avail_27g  = 27 * GiB;
    const double hr_4g      = (double) (4 * GiB);

    auto f = llama_ink_host_auto_fit(nc37_bytes, avail_27g, win32_real, hr_4g, true, true);
    CHECK(!f.ok && f.avail_ok && f.wddm_capped && f.wddm_cap == win32_cap);

    // Post-load (--load-mode none) prepare path also enforces WDDM cap on Windows
    f = llama_ink_host_auto_fit(nc37_bytes, 12 * GiB, win32_real, hr_4g, false, true);
    CHECK(!f.ok && f.avail_ok && f.wddm_capped && f.wddm_cap == win32_cap);

    // nc36 (14.70 GiB) is also blocked on 32,696 MiB Windows to preserve >= 1.5 GiB WDDM headroom
    f = llama_ink_host_auto_fit(nc36_bytes, avail_27g, win32_real, hr_4g, true, true);
    CHECK(!f.ok && f.avail_ok && f.wddm_capped);

    // nc35 (14.30 GiB) fits cleanly on Windows
    f = llama_ink_host_auto_fit(nc35_bytes, avail_27g, win32_real, hr_4g, true, true);
    CHECK(f.ok && f.avail_ok && !f.wddm_capped && f.wddm_cap == win32_cap);

    // Exact boundary check on Windows
    f = llama_ink_host_auto_fit(win32_cap, avail_27g, win32_real, hr_4g, true, true);
    CHECK(f.ok && !f.wddm_capped);
    f = llama_ink_host_auto_fit(win32_cap + 1, avail_27g, win32_real, hr_4g, true, true);
    CHECK(!f.ok && f.wddm_capped);

    // Linux behavior is untouched for the exact same 32 GB / 15.09 GiB scenario
    f = llama_ink_host_auto_fit(nc37_bytes, avail_27g, win32_real, hr_4g, true, false);
    CHECK(f.ok && f.avail_ok && !f.wddm_capped && f.wddm_cap == 0);
    f = llama_ink_host_auto_fit(nc37_bytes, 12 * GiB, win32_real, hr_4g, false, false);
    CHECK(f.ok && f.avail_ok && !f.wddm_capped && f.wddm_cap == 0);

    // Windows 16 GB / 64 GB / 128 GB checks
    f = llama_ink_host_auto_fit(7 * GiB, 13 * GiB, 16 * GiB, hr_4g, true, true);
    CHECK(!f.ok && f.avail_ok && f.wddm_capped && f.wddm_cap == 6656 * MiB);
    f = llama_ink_host_auto_fit(6656 * MiB, 13 * GiB, 16 * GiB, hr_4g, true, true);
    CHECK(f.ok && f.avail_ok && !f.wddm_capped);

    f = llama_ink_host_auto_fit(30 * GiB, 55 * GiB, 64 * GiB, 6.4 * (double) GiB, true, true);
    CHECK(!f.ok && f.avail_ok && f.wddm_capped);
    f = llama_ink_host_auto_fit(29 * GiB, 55 * GiB, 64 * GiB, 6.4 * (double) GiB, true, true);
    CHECK(f.ok && f.avail_ok && !f.wddm_capped);

    f = llama_ink_host_auto_fit(60 * GiB, 115 * GiB, 128 * GiB, 12.8 * (double) GiB, true, true);
    CHECK(!f.ok && f.avail_ok && f.wddm_capped);
    f = llama_ink_host_auto_fit(58 * GiB, 115 * GiB, 128 * GiB, 12.8 * (double) GiB, true, true);
    CHECK(f.ok && f.avail_ok && !f.wddm_capped);

    // Unknown total_ram (0) on Windows does not falsely trigger wddm_capped
    f = llama_ink_host_auto_fit(nc37_bytes, avail_27g, 0, hr_4g, true, true);
    CHECK(f.ok && !f.wddm_capped && f.wddm_cap == 0);

    // Tiny Windows host (2 GiB): cap is 0 -> any positive bytes triggers wddm_capped
    f = llama_ink_host_auto_fit(1 * MiB, 2 * GiB, 2 * GiB, 0.0, true, true);
    CHECK(!f.ok && f.wddm_capped && f.wddm_cap == 0);

    // Both low free RAM and WDDM cap exceeded
    f = llama_ink_host_auto_fit(nc37_bytes, 16 * GiB, win32_real, hr_4g, true, true);
    CHECK(!f.ok && !f.avail_ok && f.wddm_capped);

    // Only low free RAM (within WDDM cap)
    f = llama_ink_host_auto_fit(10 * GiB, 12 * GiB, win32_real, hr_4g, true, true);
    CHECK(!f.ok && !f.avail_ok && !f.wddm_capped);
}

int main() {
    test_parse();
    test_budget();
    test_plan();
    test_alloc();
    test_wddm_auto_pin_cap();
    CHECK(llama_moe_host_total_ram_bytes() > 0);
    printf("test-moe-host-pin-plan: OK\n");
    return 0;
}
