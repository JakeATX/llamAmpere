// fork (MOEOOM): pure checks of the automatic MoE cache size and its boot retry (no model, no GPU).
//
// The context sizes the cache from free VRAM minus an estimate of the compute buffer; when the real prompt buffer is
// larger than the estimate the boot reserve fails. llama_context::sched_reserve_boot() then measures the buffer, asks
// llama_moe_cache_boot_fit() for the smaller cache, rebuilds it and reserves again. These tests pin
//   (1) the sizing arithmetic to lines the server really logged (the 11-27 OOM and shipped small-card presets),
//   (2) the reported OOM: old code fails, new code boots with the cache cut to what the measured buffer allows,
//   (3) every preset row that boots today keeps its cache byte for byte (the retry is only entered on a failed reserve),
//   (4) boundaries, rounding, cache-off, and a retry whose second attempt still fails.
// run_sim() drives the production controller llama_moe_boot_run() (the loop llama_context::sched_reserve_boot() runs) on a simulated card;
// the GPU boot plan in the handoff checks the real reserve / rebuild steps.
#include "../src/llama-moe-cache-policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static const size_t MiB = (size_t) 1 << 20;

// the prompt scratch headroom of llama-context.cpp (llama_prompt_scratch_headroom_bytes, default mode)
static size_t headroom_for(size_t total_mib) {
    const size_t limit = 23552;
    return std::max<size_t>(256, total_mib > limit ? total_mib - limit + 128 : 0) * MiB;
}

// swa_extra of the auto-size: one f32 score copy per extra ubatch row, 512 rows x n_head x 4 B (n_head 24 reproduces the logs)
static double swa_extra_for(uint32_t ub) {
    return (double) (ub - 512) * 512.0 * 24 * 4.0 / (1024.0 * 1024.0);
}

// a simulated card driven through the production controller llama_moe_boot_run(): the same loop llama_context runs
struct sim_card {
    size_t free_before = 0, total = 0, cache = 0, need = 0, later = 0, margin = 0;
    size_t growth_per_reserve = 0;   // the buffer needs this much more than measured on every reserve after the first
    bool   cumulative = false;       // ... and this much more again on each further reserve (a buffer that keeps growing)
    bool   rebuild_fails = false;    // a rebuild that cannot allocate less
    bool   enabled = true;
    size_t keep = 0;                 // MOECACHE-FIT floor (production: max(1,024 MiB, LLAMA_MOE_CACHE_KEEP_FREE_MIB))
    bool   check_first = false;      // MOECACHE-FIT: LLAMA_MOE_CACHE_KEEP_FREE_MIB set (judges a boot that fits)
    size_t first_keep = 0;           // MOECACHE-FIT fix: the check_first floor (production: KEEP_FREE_MIB itself; 0 = keep)
    int    reserves = 0, rebuilds = 0, free_calls = 0, cache_calls = 0, engaged = 0;
    size_t free_after_buffer = 0;    // free VRAM beside the buffer after the last good reserve
    size_t last_engaged_actual = 0;
};
static llama_moe_boot_result run_sim(sim_card & c) {
    llama_moe_boot_cfg cfg;
    cfg.enabled = c.enabled; cfg.later_bytes = c.later; cfg.margin_bytes = c.margin;
    cfg.min_cache_bytes = 256 * MiB; cfg.step_bytes = MiB; cfg.force_min_bytes = 128 * MiB;
    cfg.keep_bytes = c.keep; cfg.check_first = c.check_first; cfg.first_keep_bytes = c.first_keep;
    llama_moe_boot_ops ops;
    ops.reserve = [&](llama_moe_boot_fail & f) {
        c.reserves++;
        const size_t need = c.need + c.growth_per_reserve * (size_t) (c.cumulative ? c.reserves - 1 : (c.reserves > 1 ? 1 : 0));
        const size_t free_now = c.free_before - c.cache;
        if (need <= free_now) { c.free_after_buffer = free_now - need; return true; }
        f.need_bytes = need; f.free_bytes = free_now; f.headroom_bytes = headroom_for(c.total / MiB);
        return false;
    };
    ops.cache_bytes = [&]() { c.cache_calls++; return c.cache; };
    ops.free_bytes  = [&]() { c.free_calls++; return c.free_after_buffer; };
    ops.rebuild     = [&](size_t b) { c.rebuilds++; if (!c.rebuild_fails) { c.cache = b; } return c.cache; };
    ops.on_shrunk   = [&](size_t before, size_t, size_t actual, const llama_moe_boot_fail &) {
        c.engaged++; c.last_engaged_actual = actual; CHECK(actual < before); // only after a confirmed smaller allocation
    };
    return llama_moe_boot_run(cfg, ops);
}

static void test_sizing_matches_logs() {
    // [auto-size line from a real server log]: ctx, boot rows (512 = streamer cap), extra, host experts, free, logged reserve, logged size
    struct row { const char * what; uint32_t ctx, rows, ub; double extra, host, free, reserve, size; bool ep2; bool swa; };
    const row rows[] = {
        { "11-27 reported OOM: Inkling Mini IQ4_NL --cpu-moe -c 8192 (24 GB, op-offload staging)", 8192, 1024, 1024, 0, 15066, 22152, 2145, 15130, false, false },
        { "8ink  ctx 204800 ub 1024", 204800, 512, 1024, 0, 9963, 4642, 1580, 3062, false, true },
        { "8ink  ctx 212992 ub 1024", 212992, 512, 1024, 0, 9963, 4574, 1596, 2978, false, true },
        { "10ink ctx 262144 ub 1024", 262144, 512, 1024, 0, 9963, 6210, 1692, 4518, false, true },
        { "12ink ctx 262144 ub 2048", 262144, 512, 2048, 0, 9963, 8042, 1740, 6302, false, true },
        { "ctx 32768 ub 1024 (streamer rows cap)", 32768, 512, 1024, 0, 9963, 8128, 1244, 6884, false, true },
        { "ctx 32768 ub 4096 (24 GB, no streamer)", 32768, 4096, 4096, 0, 5237, 23080, 8030, 5301, false, false },
        { "ctx 131072 ub 4096 (24 GB, no streamer)", 131072, 4096, 4096, 0, 20400, 18106, 8222, 9884, false, false },
        { "DeepSeek V4.1 EP2 ctx 1000448 ub 4096", 1000448, 4096, 4096, 0, 149614, 15844, 7330, 8514, true, false },
    };
    for (const auto & r : rows) {
        llama_moe_cache_auto_reserve_in in;
        in.n_ctx = r.ctx; in.boot_rows = r.rows; in.extra_mib = r.extra; in.ep2 = r.ep2;
        in.swa_extra_mib = r.swa ? swa_extra_for(r.ub) : 0.0;
        const double reserve = llama_moe_cache_auto_reserve_mib(in);
        const double host_cap = (r.ep2 ? 0.5 : 1.0) * r.host + 64.0;
        const double size = llama_moe_cache_auto_size_mib(r.free, reserve, 0.0, host_cap);
        const bool ok = (size_t) std::lround(reserve) == (size_t) r.reserve && (size_t) size == (size_t) r.size;
        fprintf(stderr, "  sizing  %-86s reserve %6.1f (log %5.0f)  size %6.0f (log %5.0f) %s\n", r.what, reserve, r.reserve, size, r.size, ok ? "ok" : "MISMATCH");
        CHECK(ok);
    }
}

static void test_reported_case() {
    // 24126 MiB card (3090 Ti), free 22152 MiB before the cache, cache 15130 MiB, measured pp buffer 7250.74 MiB, nothing allocated later
    sim_card c; c.total = 24126 * MiB; c.free_before = 22152 * MiB; c.cache = 15130 * MiB; c.need = (size_t) (7250.74 * (double) MiB);
    const size_t cache = c.cache, need = c.need;
    CHECK(c.free_before - cache < need);          // the first reserve cannot succeed: 7,022 MiB free < 7,250.74 MiB
    sim_card old_c = c; old_c.enabled = false;
    const auto old_r = run_sim(old_c);
    CHECK(!old_r.ok && old_c.reserves == 1 && old_c.rebuilds == 0 && old_c.cache_calls == 0 && old_c.free_calls == 0); // 4 of 4 runs failed this way on 11-27
    const auto r = run_sim(c);
    CHECK(r.ok && r.shrinks == 1 && r.reserves == 2 && c.engaged == 1);
    CHECK(c.cache < cache && c.last_engaged_actual == c.cache);
    CHECK(c.free_after_buffer >= headroom_for(24126));                          // the 702 MiB headroom is really left
    CHECK(c.free_after_buffer - headroom_for(24126) < 2 * MiB);                 // not over-reserved: within 2 MiB of the line
    CHECK(c.cache > 14000 * MiB);                                               // 94% of the 15,066 MiB host experts stay cached
    fprintf(stderr, "  reported OOM: old boot %s; new boot cache %.0f -> %.0f MiB (%.1f%% of the 15,066 MiB experts) after %d reserves (free beside the buffer %.0f MiB, buffer %.2f + headroom %.0f)\n",
            old_r.ok ? "ok" : "FAILS", cache / 1048576.0, c.cache / 1048576.0, 100.0 * (double) c.cache / MiB / 15066.0, r.reserves,
            c.free_after_buffer / 1048576.0, need / 1048576.0, headroom_for(24126) / 1048576.0);
}

static void test_presets_unchanged() {
    // real rows from boot logs of shipped presets: cache, free before the cache, measured CUDA0 compute buffer (log max, so an upper bound), total card MiB.
    // Every one of them booted, i.e. buffer <= free - cache (the reserve left 6 .. 1,500 MiB over the buffer): the controller does nothing.
    struct preset { const char * name; size_t cache, free, need_mib10; size_t total; size_t later; };
    const preset p[] = {
        { "10ink P-16k  (ub 1024, ctx 17920)",   7013, 8228, 12090, 10240, 0 },   // slack 6 MiB: a margin-first design would have cut this
        { "8ink  P-16k  (ub 1024, ctx 17920)",   4851, 6066, 12090,  8192, 0 },
        { "8ink  ctx 204800",                    3062, 4642, 12370,  8192, 0 },
        { "8ink  ctx 212992 + vision",           2837, 4579,  6950,  8192, 146 },
        { "10ink ctx 262144",                    4523, 6215, 12440, 10240, 0 },
        { "10ink ctx 262144 + vision",           4349, 6187,  6220, 10240, 146 },
        { "10ink ctx 262144 (ub 1024, 2nd cfg)", 4483, 6175,  6220, 10240, 0 },
        { "ub 1024 ctx 32768 (24 GB class)",     6884, 8128, 12090, 24126, 0 },
    };
    fprintf(stderr, "  %-38s %10s %10s %10s %10s\n", "preset (boots today)", "old cache", "new cache", "buffer", "free-cache");
    for (const auto & r : p) {
        sim_card c; c.cache = r.cache * MiB; c.need = r.need_mib10 * MiB / 10; c.free_before = r.free * MiB; c.total = r.total * MiB; c.later = r.later * MiB;
        c.margin = 2048 * MiB; // even with a big fit margin configured: a good first reserve is never second-guessed
        c.keep = 1024 * MiB;   // MOECACHE-FIT: the production floor, inactive on a boot that fits (KEEP_FREE_MIB unset)
        CHECK(c.need <= c.free_before - c.cache);                              // it boots today (the log says so)
        const size_t old_cache = c.cache;
        const auto nr = run_sim(c);
        CHECK(nr.ok && nr.reserves == 1 && nr.shrinks == 0);
        CHECK(c.rebuilds == 0 && c.free_calls == 0 && c.cache_calls == 0 && c.engaged == 0); // no retry step ran, no log line
        CHECK(c.cache == old_cache);                                           // byte for byte the old size
        fprintf(stderr, "  %-38s %7.0f MiB %7.0f MiB %7.1f MiB %7.1f MiB\n", r.name, old_cache / 1048576.0, c.cache / 1048576.0,
                c.need / 1048576.0, (c.free_before - c.cache) / 1048576.0);
    }
}

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

static void test_env_sizes_explicit() {
    set_env("LLAMA_MOE_CACHE_DEV_MIB", nullptr); set_env("LLAMA_MOE_CACHE_SLOTS", nullptr);
    CHECK(!llama_moe_cache_env_sizes_explicit(40));                    // nothing set: automatic
    set_env("LLAMA_MOE_CACHE_DEV_MIB", "15130");
    CHECK(llama_moe_cache_env_sizes_explicit(40));                     // a fixed MiB budget: explicit, never retried
    set_env("LLAMA_MOE_CACHE_DEV_MIB", "x");
    CHECK(!llama_moe_cache_env_sizes_explicit(40));                    // does not parse: the cache ignores it too
    set_env("LLAMA_MOE_CACHE_DEV_MIB", nullptr);
    set_env("LLAMA_MOE_CACHE_SLOTS", "64");
    CHECK(llama_moe_cache_env_sizes_explicit(40));                     // a slot count: explicit
    set_env("LLAMA_MOE_CACHE_SLOTS", "0");
    CHECK(!llama_moe_cache_env_sizes_explicit(40));
    set_env("LLAMA_MOE_CACHE_SLOTS", nullptr);
}

static void test_boundaries() {
    llama_moe_cache_boot_fit_in in;
    in.cache_bytes = 4096 * MiB; in.free_bytes = 1000 * MiB; in.need_bytes = 600 * MiB; in.headroom_bytes = 256 * MiB;
    in.later_bytes = 100 * MiB; in.min_cache_bytes = 256 * MiB; in.step_bytes = MiB;

    // exactly the line: need + headroom + later == free -> fits, cache untouched (plain question, nothing failed yet)
    auto o = llama_moe_cache_boot_fit(in);
    CHECK(o.fits && o.shortfall_bytes == 0 && o.new_cache_bytes == in.cache_bytes);
    // one byte short: not fits, shortfall 1, cache cut by 1 byte -> rounded DOWN to the MiB step, so it cuts a whole MiB
    in.free_bytes = 956 * MiB - 1;
    o = llama_moe_cache_boot_fit(in);
    CHECK(!o.fits && o.shortfall_bytes == 1 && o.new_cache_bytes == 4095 * MiB);
    // 100 MiB short: cut exactly 100 MiB
    in.free_bytes = 856 * MiB;
    o = llama_moe_cache_boot_fit(in);
    CHECK(!o.fits && o.shortfall_bytes == 100 * MiB && o.new_cache_bytes == 3996 * MiB);
    // failed reserve even though the numbers say it fits: cut at least force_min
    in.free_bytes = 5000 * MiB; in.force_min_bytes = 128 * MiB;
    o = llama_moe_cache_boot_fit(in);
    CHECK(o.fits && o.new_cache_bytes == 4096 * MiB - 128 * MiB);
    in.force_min_bytes = 0;
    // the cache that remains is exactly the minimum: kept; one MiB below: off
    in.free_bytes = 856 * MiB;
    in.cache_bytes = 356 * MiB;   // cut 100 -> 256 MiB left == min
    o = llama_moe_cache_boot_fit(in);
    CHECK(o.new_cache_bytes == 256 * MiB);
    in.cache_bytes = 355 * MiB;   // cut 100 -> 255 MiB left < min
    o = llama_moe_cache_boot_fit(in);
    CHECK(o.new_cache_bytes == 0 && !o.fits);
    // the shortfall is larger than the whole cache: off, not an underflow
    in.cache_bytes = 4096 * MiB; in.free_bytes = 0; in.need_bytes = 9000 * MiB;
    o = llama_moe_cache_boot_fit(in);
    CHECK(o.new_cache_bytes == 0 && o.shortfall_bytes == 9356 * MiB);
    // drafter + vision projector after this context move the line by exactly their bytes
    in = {};
    in.cache_bytes = 4096 * MiB; in.free_bytes = 1000 * MiB; in.need_bytes = 600 * MiB; in.headroom_bytes = 256 * MiB; in.min_cache_bytes = 256 * MiB; in.step_bytes = MiB;
    const auto no_later = llama_moe_cache_boot_fit(in);
    in.later_bytes = 1400 * MiB;  // a drafter (AUTO_RESERVE_MIB 1400)
    const auto with_later = llama_moe_cache_boot_fit(in);
    CHECK(no_later.fits && !with_later.fits && with_later.new_cache_bytes == no_later.new_cache_bytes - (1400 - 144) * MiB);
    // headroom 0 and step 0 are legal
    in = {};
    in.cache_bytes = 2000 * MiB; in.free_bytes = 100 * MiB; in.need_bytes = 150 * MiB; in.min_cache_bytes = 0;
    o = llama_moe_cache_boot_fit(in);
    CHECK(o.shortfall_bytes == 50 * MiB && o.new_cache_bytes == 1950 * MiB);
    // 3 MiB step rounds down: 2000 - 50 = 1950 -> 1950 is a multiple of 3 (650 * 3)
    in.step_bytes = 3 * MiB;
    o = llama_moe_cache_boot_fit(in);
    CHECK(o.new_cache_bytes % (3 * MiB) == 0 && o.new_cache_bytes <= 1950 * MiB && o.new_cache_bytes > 1946 * MiB);
}

static void test_retry() {
    const size_t total = 24126 * MiB, free_before = 22152 * MiB, cache = 15130 * MiB, need = (size_t) (7250.74 * (double) MiB);
    auto make = [&]() { sim_card c; c.total = total; c.free_before = free_before; c.cache = cache; c.need = need; return c; };

    // (a) the second reserve needs 300 MiB more than measured: it fits inside the 702 MiB headroom, but only 402 MiB would stay free,
    //     so the controller must not accept it: it cuts again until the full headroom is really free
    sim_card c = make(); c.growth_per_reserve = 300 * MiB;
    auto r = run_sim(c);
    CHECK(r.ok && r.shrinks == 2 && c.free_after_buffer >= headroom_for(24126));
    fprintf(stderr, "  retry (growth 300 MiB < headroom): ok %d after %d reserves, cache %.0f MiB, free beside buffer %.0f MiB (>= 702)\n",
            (int) r.ok, r.reserves, c.cache / 1048576.0, c.free_after_buffer / 1048576.0);

    // (b) growth larger than the headroom (900 MiB): the second reserve fails outright, a second cut, third reserve is good
    c = make(); c.growth_per_reserve = 900 * MiB;
    r = run_sim(c);
    CHECK(r.shrinks >= 2 && r.reserves >= 3 && c.engaged == r.shrinks);
    fprintf(stderr, "  retry (growth 900 MiB > headroom): ok %d after %d reserves, %d cuts, cache %.0f MiB\n", (int) r.ok, r.reserves, r.shrinks, c.cache / 1048576.0);

    // (c) the reserve limit is one shared number: never more than LLAMA_MOE_BOOT_MAX_RESERVES reserves, however the buffer grows
    c = make(); c.growth_per_reserve = 2000 * MiB; c.cumulative = true;
    r = run_sim(c);
    CHECK(!r.ok && r.reserves == LLAMA_MOE_BOOT_MAX_RESERVES && c.reserves == LLAMA_MOE_BOOT_MAX_RESERVES);
    // a buffer that never fits: bounded as well
    c = make(); c.need = 30000 * MiB;
    r = run_sim(c);
    CHECK(!r.ok && c.reserves <= LLAMA_MOE_BOOT_MAX_RESERVES);

    // (d) a rebuild that holds no fewer bytes ends the retry with no ENGAGED line (no announced cut that never happened)
    c = make(); c.rebuild_fails = true;
    r = run_sim(c);
    CHECK(!r.ok && c.engaged == 0 && c.rebuilds == 1 && c.reserves == 1);

    // (e) the kill switch: one reserve, then nothing is measured, rebuilt or logged (the old throw)
    c = make(); c.enabled = false;
    r = run_sim(c);
    CHECK(!r.ok && c.reserves == 1 && c.rebuilds == 0 && c.free_calls == 0 && c.cache_calls == 0 && c.engaged == 0 && c.cache == cache);

    // (f) the fit / SMALLFIT margin: a 12 GB card with a 2,048 MiB margin must keep it, not the 256 MiB scratch headroom
    sim_card m; m.total = 12288 * MiB; m.free_before = 11000 * MiB; m.cache = 8000 * MiB; m.need = 4000 * MiB; m.margin = 2048 * MiB;
    r = run_sim(m);
    CHECK(r.ok && m.free_after_buffer >= 2048 * MiB && m.free_after_buffer < 2048 * MiB + 2 * MiB);
    sim_card m0 = m; m0.cache = 8000 * MiB; m0.margin = 0;
    r = run_sim(m0);
    CHECK(r.ok && m0.free_after_buffer >= 256 * MiB && m0.free_after_buffer < 256 * MiB + 2 * MiB); // without the margin only the scratch headroom
    fprintf(stderr, "  margin: 2,048 MiB fit margin keeps %.0f MiB free (cache %.0f MiB); no margin keeps %.0f MiB (cache %.0f MiB)\n",
            m.free_after_buffer / 1048576.0, m.cache / 1048576.0, m0.free_after_buffer / 1048576.0, m0.cache / 1048576.0);

    // (g) later allocations (drafter / vision) must stay free beside the buffer after a successful retry
    sim_card l = make(); l.later = 1400 * MiB;
    r = run_sim(l);
    CHECK(r.ok && l.free_after_buffer >= headroom_for(24126) + 1400 * MiB);
}

// fork (MOECACHE-FIT): the 1,024 MiB floor of a cut, and the opt-in check of a boot that fits (LLAMA_MOE_CACHE_KEEP_FREE_MIB)
static void test_keep_floor() {
    const size_t total = 24126 * MiB, free_before = 22152 * MiB, cache = 15130 * MiB, need = (size_t) (7250.74 * (double) MiB);
    auto make = [&]() { sim_card c; c.total = total; c.free_before = free_before; c.cache = cache; c.need = need; c.keep = 1024 * MiB; return c; };

    // (a) the reported OOM with the production floor: >= 1,024 MiB stays free beside the buffer (not just the 702 MiB headroom)
    sim_card c = make();
    auto r = run_sim(c);
    CHECK(r.ok && r.shrinks == 1 && r.reserves == 2 && !r.short_keep);
    CHECK(c.free_after_buffer >= 1024 * MiB && c.free_after_buffer < 1026 * MiB);
    CHECK(c.cache > 13800 * MiB);  // 22,152 - 7,250.74 - 1,024 = 13,877 MiB, 92% of the 15,066 MiB experts
    fprintf(stderr, "  floor: reported OOM -> cache %.0f MiB (%.1f%% of experts), free beside buffer %.0f MiB (>= 1,024), %d reserves\n",
            c.cache / 1048576.0, 100.0 * (double) c.cache / MiB / 15066.0, c.free_after_buffer / 1048576.0, r.reserves);

    // (b) + 1,400 MiB drafter / vision allocated later: floor + later both stay free
    c = make(); c.later = 1400 * MiB;
    r = run_sim(c);
    CHECK(r.ok && c.free_after_buffer >= (1024 + 1400) * MiB && c.free_after_buffer < (1024 + 1400 + 2) * MiB);

    // (c) a floor above the scratch headroom and the fit margin wins; a fit margin above the floor still wins over it
    c = make(); c.margin = 2048 * MiB;
    r = run_sim(c);
    CHECK(r.ok && c.free_after_buffer >= 2048 * MiB && c.free_after_buffer < 2050 * MiB);

    // (d) KEEP_FREE_MIB unset (check_first off): boots that fit with < 1,024 MiB free are NOT touched (presets keep their cache)
    sim_card t; t.total = 10240 * MiB; t.free_before = 8228 * MiB; t.cache = 7013 * MiB; t.need = 1209 * MiB; t.keep = 1024 * MiB; // 10ink P-16k, 6 MiB slack
    r = run_sim(t);
    CHECK(r.ok && r.reserves == 1 && t.cache == 7013 * MiB && t.free_calls == 0 && t.engaged == 0);

    // (e) KEEP_FREE_MIB=1024: the same boot is cut so 1,024 MiB stay free; one cut, two reserves, never a failed boot
    t.cache = 7013 * MiB; t.check_first = true; t.reserves = t.free_calls = t.engaged = t.rebuilds = 0;
    r = run_sim(t);
    CHECK(r.ok && !r.short_keep && r.shrinks == 1 && r.reserves == 2 && t.engaged == 1);
    CHECK(t.free_after_buffer >= 1024 * MiB && t.free_after_buffer < 1026 * MiB);
    fprintf(stderr, "  KEEP_FREE_MIB=1024 on 10ink P-16k (boots with 6 MiB slack): cache 7013 -> %.0f MiB, free %.0f MiB\n",
            t.cache / 1048576.0, t.free_after_buffer / 1048576.0);

    // (f) KEEP_FREE_MIB on a boot that already leaves enough: unchanged, one reserve, one free-memory read
    sim_card u; u.total = total; u.free_before = 22152 * MiB; u.cache = 12000 * MiB; u.need = 7000 * MiB; u.keep = 1024 * MiB; u.check_first = true;
    r = run_sim(u);
    CHECK(r.ok && r.reserves == 1 && r.shrinks == 0 && u.cache == 12000 * MiB && u.free_calls == 1 && u.engaged == 0);

    // (g) KEEP_FREE_MIB where no cut is possible (the rebuild cannot hold less): the boot that fit is kept (short_keep), never failed
    sim_card v = t; v.cache = 7013 * MiB; v.rebuild_fails = true; v.reserves = v.free_calls = v.engaged = v.rebuilds = 0;
    r = run_sim(v);
    CHECK(r.ok && r.short_keep && v.engaged == 0 && v.reserves == 2); // the extra reserve rebuilds the scheduler the rebuild freed

    // (h) KEEP_FREE_MIB with a small cache: cut to off (below 256 MiB) still boots
    sim_card w; w.total = 8192 * MiB; w.free_before = 2000 * MiB; w.cache = 600 * MiB; w.need = 900 * MiB; w.keep = 1024 * MiB; w.check_first = true;
    r = run_sim(w);
    CHECK(r.ok && w.cache == 0);

    // (i) kill switch with KEEP_FREE_MIB set: one reserve, nothing else
    sim_card k = t; k.cache = 7013 * MiB; k.enabled = false; k.reserves = k.free_calls = k.engaged = k.rebuilds = 0;
    r = run_sim(k);
    CHECK(r.ok && k.reserves == 1 && k.free_calls == 0 && k.cache == 7013 * MiB);

    // env parser
    set_env("LLAMA_MOE_CACHE_KEEP_FREE_MIB", nullptr);  CHECK(llama_moe_cache_keep_free_mib() == 0);
    set_env("LLAMA_MOE_CACHE_KEEP_FREE_MIB", "1024");   CHECK(llama_moe_cache_keep_free_mib() == 1024);
    set_env("LLAMA_MOE_CACHE_KEEP_FREE_MIB", "0");      CHECK(llama_moe_cache_keep_free_mib() == 0);
    set_env("LLAMA_MOE_CACHE_KEEP_FREE_MIB", "-5");     CHECK(llama_moe_cache_keep_free_mib() == 0);
    set_env("LLAMA_MOE_CACHE_KEEP_FREE_MIB", "12abc");  CHECK(llama_moe_cache_keep_free_mib() == 0);
    set_env("LLAMA_MOE_CACHE_KEEP_FREE_MIB", "999999"); CHECK(llama_moe_cache_keep_free_mib() == 0);
    set_env("LLAMA_MOE_CACHE_KEEP_FREE_MIB", nullptr);
}

// fork (MOECACHE-FIT fix, Neon review 12-21): one case per P0/P1 finding
static void test_review_fixes() {
    // P0 #1: a phase arena allocated in the constructor (not yet `configured`) disarms the retry
    llama_moe_boot_arm_in a; a.has_cache = true; a.auto_sized = true;
    CHECK(llama_moe_boot_armed(a));
    a.phase_arena_exists = true;
    CHECK(!llama_moe_boot_armed(a) && llama_moe_boot_log_arming(a)); // NOT armed, and the line says so
    a.phase_arena_exists = false; a.phase_arena_configured = true;
    CHECK(!llama_moe_boot_armed(a));
    a.phase_arena_configured = false;
    for (int i = 0; i < 7; ++i) { // every other owner disarms as before
        llama_moe_boot_arm_in b = a;
        bool * f[] = { &b.ink_stream, &b.ink_loan, &b.elastic_kv, &b.ub_loan, &b.kv_tier, &b.moe_peer, &b.compute_peer };
        *f[i] = true;
        CHECK(!llama_moe_boot_armed(b));
    }
    llama_moe_boot_arm_in o = a; o.one_keep = true; // ONEKEEP: streamer, loan, elastic KV and tiers do not disarm
    o.ink_stream = o.ink_loan = o.elastic_kv = o.kv_tier = true;
    CHECK(llama_moe_boot_armed(o));
    o.compute_peer = true;
    CHECK(!llama_moe_boot_armed(o));
    llama_moe_boot_arm_in e = a; e.auto_sized = false; CHECK(!llama_moe_boot_armed(e) && !llama_moe_boot_log_arming(e)); // explicit size

    // P1 #5: LLAMA_MOE_CACHE_BOOT_RETRY=0: not armed and no log line at all
    llama_moe_boot_arm_in k = a; k.enabled = false;
    CHECK(!llama_moe_boot_armed(k) && !llama_moe_boot_log_arming(k));

    // P1 #3: a cut to no cache turns the scheduler's own expert cache off; a cache that stays keeps the mode
    CHECK(llama_moe_boot_mode_after_rebuild(false, LLAMA_MOE_CACHE_MODE_AUTO) == LLAMA_MOE_CACHE_MODE_OFF);
    CHECK(llama_moe_boot_mode_after_rebuild(false, LLAMA_MOE_CACHE_MODE_ON) == LLAMA_MOE_CACHE_MODE_OFF);
    CHECK(llama_moe_boot_mode_after_rebuild(false, LLAMA_MOE_CACHE_MODE_UNSPECIFIED) == LLAMA_MOE_CACHE_MODE_OFF);
    CHECK(llama_moe_boot_mode_after_rebuild(true, LLAMA_MOE_CACHE_MODE_AUTO) == LLAMA_MOE_CACHE_MODE_AUTO);

    // P1 #2 (the review's case): 8,200 MiB free, 1,000 MiB cache, buffer 7,300 MiB, floor 1,024. Reserve 1 fails, the cache is cut
    // to 0, reserve 2 works with 900 MiB free: no cache left to cut, so the working boot is kept (short_keep), not failed
    sim_card c; c.total = 24576 * MiB; c.free_before = 8200 * MiB; c.cache = 1000 * MiB; c.need = 7300 * MiB; c.keep = 1024 * MiB;
    auto r = run_sim(c);
    CHECK(r.ok && r.short_keep && c.cache == 0 && r.reserves == 2 && c.free_after_buffer == 900 * MiB);
    // same, but the second reserve fails too (buffer grew): still the old failure
    c = sim_card(); c.total = 24576 * MiB; c.free_before = 8200 * MiB; c.cache = 1000 * MiB; c.need = 7300 * MiB; c.keep = 1024 * MiB;
    c.growth_per_reserve = 1000 * MiB;
    r = run_sim(c);
    CHECK(!r.ok && !r.short_keep);
    // P1 #4: LLAMA_MOE_CACHE_KEEP_FREE_MIB=512 on a boot that fits with 700 MiB free: no cut (700 >= 512), one reserve
    sim_card t; t.total = 8192 * MiB; t.free_before = 7700 * MiB; t.cache = 3000 * MiB; t.need = 4000 * MiB;
    t.keep = 1024 * MiB; t.first_keep = 512 * MiB; t.check_first = true;
    r = run_sim(t);
    CHECK(r.ok && !r.short_keep && r.reserves == 1 && r.shrinks == 0 && t.cache == 3000 * MiB && t.free_after_buffer == 700 * MiB);
    // ... and with 300 MiB free it is cut to leave 512 MiB (not 1,024)
    t.free_before = 7300 * MiB; t.cache = 3000 * MiB; t.reserves = t.free_calls = t.engaged = t.rebuilds = 0;
    r = run_sim(t);
    CHECK(r.ok && r.shrinks == 1 && t.free_after_buffer >= 512 * MiB && t.free_after_buffer < 514 * MiB);
    // a failed reserve still uses the 1,024 MiB cut floor
    t.free_before = 6500 * MiB; t.cache = 3000 * MiB; t.reserves = t.free_calls = t.engaged = t.rebuilds = 0;
    r = run_sim(t);
    CHECK(r.ok && t.free_after_buffer >= 1024 * MiB && t.free_after_buffer < 1026 * MiB);
    fprintf(stderr, "  review fixes: phase arena disarms, =0 silent, cut-to-0 turns sched cache off, post-failure working boot kept, KEEP_FREE_MIB=512 honoured\n");
}

static void test_properties() {
    std::mt19937_64 rng(20261217);
    for (int i = 0; i < 20000; ++i) {
        llama_moe_cache_boot_fit_in in;
        in.cache_bytes = (rng() % 20000) * MiB + (rng() % MiB);
        in.free_bytes = (rng() % 12000) * MiB;
        in.need_bytes = (rng() % 12000) * MiB;
        in.headroom_bytes = (256 + rng() % 800) * MiB;
        in.later_bytes = (rng() % 3) ? 0 : (rng() % 1600) * MiB;
        in.min_cache_bytes = 256 * MiB;
        in.step_bytes = (rng() % 2) ? MiB : 0;
        in.force_min_bytes = (rng() % 2) ? 128 * MiB : 0;
        const auto o = llama_moe_cache_boot_fit(in);
        CHECK(o.new_cache_bytes <= in.cache_bytes);                                    // never grows
        if (o.new_cache_bytes != in.cache_bytes) { CHECK(o.new_cache_bytes == 0 || o.new_cache_bytes >= in.min_cache_bytes); } // a cut never leaves a sliver
        if (o.new_cache_bytes > 0 && o.new_cache_bytes < in.cache_bytes) {
            const size_t freed = in.cache_bytes - o.new_cache_bytes;
            CHECK(in.free_bytes + freed >= in.need_bytes + in.headroom_bytes + in.later_bytes); // the buffer fits afterwards
            CHECK(freed >= in.force_min_bytes);
        }
        if (o.fits && in.force_min_bytes == 0) { CHECK(o.new_cache_bytes == in.cache_bytes); } // fits: unchanged
    }
}

int main() {
    fprintf(stderr, "MOEOOM test-moe-cache-bootfit\n");
    test_sizing_matches_logs();
    test_reported_case();
    test_presets_unchanged();
    test_env_sizes_explicit();
    test_boundaries();
    test_retry();
    test_keep_floor();
    test_review_fixes();
    test_properties();
    if (n_fail) {
        fprintf(stderr, "test-moe-cache-bootfit: %d FAILED\n", n_fail);
        return 1;
    }
    fprintf(stderr, "test-moe-cache-bootfit: OK\n");
    return 0;
}
