// Dynamic Tiered KV Cache (v0.9 Phase 2+3) unit tests:
//   Part A (CPU): Pure-function 3-stage controller llama_kv_tier_step() across 8/12/24 GB cards,
//                 hysteresis, proactive growth, 5 GiB host RAM floor veto (1-card & 2-card),
//                 51,072-cell hard floor, auto shared staging + 2-hit admission, multi-user protect,
//                 VMM fallback, and Stage 3 -> Stage 1 reset.
//   Part B (CUDA): Live VMM 3-stage lifecycle (Stage 1 0 pinned RAM & 0 metadata -> Stage 2
//                 incremental D2H quanta & tail VMM cuMemUnmap -> Stage 3 hybrid), single graph-
//                 generation bump, byte-exact integrity across all 4 codecs (LSA 128-cell low-bit,
//                 LSA 16-cell 4/4 strip, QSA 4-cell page, plain 16-cell block), imp16 K=4 CLOCK
//                 importance-weighted eviction, 2-hit admission + generalized shared staging,
//                 sink & multi-user protect, set/get parity, and Stage 3 -> Stage 1 clear() reset.

#include "ggml-defaults.h"
#include "../src/llama-kv-tier.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cells.h"
#include "../src/llama-arch.h"
#include "../src/llama-model.h"
#include "../src/llama-split-buft.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-backend-moe-cache.h"
#include "../ggml/src/ggml-cuda/win-vram.h"
#include "test-kv-writer.h"
#include "ggml-cuda/kv-tier-meta-plan.h"
#include "ggml-cuda/kv-tier-policy.h"
#include "llama.h"
#include "gguf.h"
#include "ggml-sjkvarn.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

static int g_fail = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

static constexpr int64_t MiB = 1ll << 20;
static constexpr int64_t GiB = 1ll << 30;

// ============================================================================
// Part A: Pure-Function Controller Tests (CPU)
// ============================================================================

static llama_kv_tier_step_in make_base_in(int64_t total_mib, int64_t free_mib, int64_t kv_tokens, bool headless = false) {
    llama_kv_tier_step_in in;
    in.stage                       = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    in.vmm_available               = true;
    in.clear_requested             = false;
    in.headless                    = headless;
    in.total_vram_bytes            = total_mib * MiB;
    in.free_vram_bytes             = free_mib * MiB;
    in.baseline_free_bytes         = (free_mib + 1024) * MiB;
    in.reserve_bytes               = (total_mib >= 20480 ? 1024 : (headless ? 500 : 1024)) * MiB;
    in.pressure_span_bytes         = 1024 * MiB;
    in.hysteresis_bytes            = 256 * MiB;
    in.host_avail_bytes            = 48 * GiB;
    in.host_pinned_committed_bytes = 0;
    in.host_floor_bytes            = 5 * GiB;
    in.kv_size_cells               = kv_tokens;
    in.n_kv_cells                  = kv_tokens / 2;
    in.record_cells                = 128;
    in.unit_cells                  = 16;
    in.total_records               = kv_tokens / 128;
    in.n_sealed_records            = (kv_tokens / 2) / 128;
    // Realistic 27B/Inkling 4/4 SJ-KVaRN sizes: ~0.0166 MiB/tok across all layers (~2.125 MiB/record)
    in.record_bytes_total          = 2 * MiB;
    in.unit_slot_bytes_total       = 256 * 1024; // 8 strips/record * 256 KiB = 2 MiB/record
    in.fixed_meta_bytes_total      = 128 * MiB;
    in.stage_unit_bytes            = 32 * 1024;  // 1 layer strip
    in.stage_copies                = 2;
    in.vmm_mapped_bytes            = in.n_sealed_records * in.record_bytes_total;
    in.sinks_cells                 = 128;
    in.window_cells                = 8192;
    in.keep_floor_cells            = 51072;
    in.keep_cur_cells              = 51072;
    in.n_active_streams            = 1;
    in.quantum_bytes               = 32 * MiB;
    return in;
}

// LLAMA_FIT_COUNT_GROWTH: what a full tiered cache keeps on the card, with the sizes of a 27B file (16 layers, 4 heads, records of 128
// cells, 16-cell units of 1 KiB a cell and layer)
static void test_least_bytes() {
    constexpr size_t MiB = size_t(1) << 20, page = 2 * MiB;
    const size_t full = 3532 * MiB; // 203,008 cells wholly on the card
    auto least = [&](uint32_t records, int64_t cells, size_t f) {
        return llama_kv_tier_least_bytes(records, 128, 16, 16, 4, 4096, 1536, cells, page, f);
    };
    // 1,585 records: 7,040 cells = 4 pages a layer, table 9.29 MiB = 5 pages a layer, the old table of one layer (1,280 records), the small tables
    const size_t base = least(1585, 2048 + 128 + 4864, full);
    CHECK(base == (16 * (8 + 10) + 8) * MiB + 16 * (440 * 28 + 20 * (1585 * 8 + 1585)));
    // 262,144 cells: 2,048 records, 12 MiB a layer
    const size_t big = least(2048, 2048 + 128 + 4864, 4 * full);
    CHECK(big == (16 * (8 + 12) + 8) * MiB + 16 * (440 * 28 + 20 * (2048 * 8 + 2048)));
    CHECK(big > base);
    // the default floor of 51,072 cells: 28 pages a layer
    CHECK(least(1585, 56064, full) >= 16 * (56 + 10) * MiB);
    // a cache smaller than that stays on the card: nothing beyond it is counted
    CHECK(least(64, 7040, 100 * MiB) == 100 * MiB);
    CHECK(least(0, 7040, 5 * MiB) == 5 * MiB);
    // more cells than the context has: the context
    CHECK(least(256, 1000000, full) == least(256, 256 * 128, full));
    // the floor behind it
    CHECK(llama_kv_tier_least_floor(51072, 51072, false, false, false) == 2048);
    CHECK(llama_kv_tier_least_floor(1024,  1024,  false, false, false) == 1024);
    CHECK(llama_kv_tier_least_floor(51072, 51072, true,  false, false) == 51072);
    CHECK(llama_kv_tier_least_floor(51072, 51072, false, true,  false) == 51072);
    CHECK(llama_kv_tier_least_floor(51072, 51072, false, false, true)  == 51072);
    CHECK(llama_kv_tier_least_floor(8192,  51072, false, false, false) == 8192); // QSA
    // what the metadata still takes after a cutover with 512 of 2,048 records: 4 -> 12 MiB a layer, 8 MiB (1,280 records) beside the last growth
    CHECK(llama_kv_tier_meta_later_bytes(2048, 512, 16, 4, 1536, page) == (16 * 8 + 8) * MiB);
    CHECK(llama_kv_tier_meta_later_bytes(2048, 2048, 16, 4, 1536, page) == 0);
    CHECK(llama_kv_tier_meta_later_bytes(2048, 512, 16, 4, 0, page) == 0);
    // the cache begins with its line beside the metadata: 500 + 256 without a screen, 1,024 + 256 with one
    const size_t boot = 32 * MiB, table = llama_kv_tier_meta_later_bytes(2048, 0, 16, 4, 1536, page);
    CHECK(table == (16 * 12 + 8) * MiB);
    for (const size_t line : { 756 * MiB, 1280 * MiB }) {
        for (const size_t left : { 628 * MiB, 928 * MiB, 960 * MiB }) { // the margin and the 128 MiB of a small card; 1,024 - 64 of a larger one
            const size_t fit = llama_kv_tier_fit_bytes(boot, big, table, line, left, 4 * full);
            CHECK(fit >= big && left + fit - boot >= line + table);       // free after the start beside the metadata
            CHECK(fit == big + 64 * MiB || left + fit - boot == line + table); // and no more than that (64 MiB: the start itself)
        }
    }
    CHECK(llama_kv_tier_fit_bytes(boot, big, table, 756 * MiB, 0, 4 * full) == big); // -c: only the cells
    CHECK(llama_kv_tier_fit_bytes(boot, 0, 0, 0, 0, full) == boot);
    CHECK(628 * MiB + llama_kv_tier_fit_bytes(boot, 0, 8 * MiB, 756 * MiB, 628 * MiB, full) - boot == (756 + 192) * MiB); // little metadata: the start and the first prompt
    // --fit-target 2,048 without a screen: the cache never sees the 1,548 MiB beyond its reserve, they are part of its line
    const size_t extra = llama_kv_tier_keep_extra(2048 * MiB, 500 * MiB, 24126 * MiB, true);
    CHECK(extra > 0 && (2048 - 64) * MiB + llama_kv_tier_fit_bytes(boot, 0, table, 756 * MiB + extra, (2048 - 64) * MiB, 4 * full) - boot >= 756 * MiB + extra + table);
    // a small context: the whole cache, no more, so that no layer leaves the card for it; what is left holds the reserve
    for (const size_t line : { 756 * MiB, 1280 * MiB }) {
        for (const size_t left : { 628 * MiB, 960 * MiB }) {
            for (size_t whole = boot; whole <= 512 * MiB; whole += 8 * MiB) {
                const size_t  fit   = llama_kv_tier_fit_bytes(boot, boot, 8 * MiB, line, left, whole);
                const int64_t begin = int64_t(left + fit - boot);
                int64_t res = 0, hyst = 0;
                llama_kv_tier_calibrate_triggers(int64_t(line - 256 * MiB), int64_t(256 * MiB), begin, false, &res, &hyst);
                CHECK(fit <= whole);
                if (begin < int64_t(line)) { // the reserve is scaled down only where the whole cache is counted
                    CHECK(fit == whole && begin - int64_t(whole - boot) == int64_t(left));
                    CHECK(line == 1280 * MiB || res + hyst <= int64_t(left)); // without a screen no cell moves
                }
            }
        }
    }
}

// Stage 2/3 per-record metadata: the estimate must charge the capacity the reserve allocates (same rounding), and
// the transient peak must include the per-record buffer, old and new together during a growth.
static void test_meta_plan_matches_reserve() {
    const size_t   H = 2, MB = 1536;  // heads, bytes per record and head (QSA)
    const uint32_t R = 16318;         // records of a 2 x 1M context
    // initial reserve: 1 record needed -> 256 records allocated
    CHECK(ggml_kv_tier_meta_grow_cap(0, 1, R) == 256);
    // 256 -> 257: x1.5 = 384, rounded up to 512
    CHECK(ggml_kv_tier_meta_grow_cap(256, 257, R) == 512);
    // covered need: unchanged; never above the record count
    CHECK(ggml_kv_tier_meta_grow_cap(512, 400, R) == 512);
    CHECK(ggml_kv_tier_meta_grow_cap(16000, 16318, R) == R);
    CHECK(ggml_kv_tier_meta_grow_cap(0, 100000, R) == R);
    {   // Stage 2/3 growth 256 -> 257: new memory = 512 - 256 records, peak = the whole new buffer
        const auto p = ggml_kv_tier_meta_plan_layer(H, MB, R, false, 256, 0, 257);
        CHECK(p.final_cap == 512);
        CHECK(p.new_bytes == (512 - 256) * H * MB);
        CHECK(p.peak_bytes == 512 * H * MB);
    }
    {   // Stage 2/3, need already covered: nothing allocated
        const auto p = ggml_kv_tier_meta_plan_layer(H, MB, R, false, 512, 0, 300);
        CHECK(p.final_cap == 512 && p.new_bytes == 0 && p.peak_bytes == 0);
    }
    {   // cutover: Stage 1 high-water 1, need 1 -> one 256-record buffer
        const auto p = ggml_kv_tier_meta_plan_layer(H, MB, R, true, 0, 1, 1);
        CHECK(p.final_cap == 256);
        CHECK(p.new_bytes == 256 * H * MB && p.peak_bytes == 256 * H * MB);
    }
    {   // cutover with Stage 1 high-water 256 and a batch needing 300: one 512-record buffer, all of it in the peak
        const auto p = ggml_kv_tier_meta_plan_layer(H, MB, R, true, 0, 256, 300);
        CHECK(p.final_cap == 512);
        CHECK(p.new_bytes == 512 * H * MB);
        CHECK(p.peak_bytes == 512 * H * MB);
    }
    {   // Stage 2/3 growth 512 -> need 900: x1.5 = 768 < 900 -> 1024; peak = the whole new buffer (old still held)
        const auto p = ggml_kv_tier_meta_plan_layer(H, MB, R, false, 512, 0, 900);
        CHECK(p.final_cap == 1024);
        CHECK(p.new_bytes == (1024 - 512) * H * MB);
        CHECK(p.peak_bytes == 1024 * H * MB);
    }
    {   // no per-record metadata on this spec: nothing
        const auto p = ggml_kv_tier_meta_plan_layer(H, 0, R, true, 0, 256, 300);
        CHECK(p.final_cap == 0 && p.new_bytes == 0 && p.peak_bytes == 0);
    }
}

static void test_compact_stage_ladder_and_demand_stats() {
    printf("[A1b] Compact stage ladder, LLAMA_KV_TIER_COMPACT_CUTOVER switch, strip bytes and demand counters\n");
    CHECK(!llama_kv_tier_compact_cutover_on(nullptr));
    CHECK(!llama_kv_tier_compact_cutover_on(""));
    CHECK(llama_kv_tier_compact_cutover_on("1"));
    CHECK(llama_kv_tier_compact_cutover_on("on"));
    CHECK(!llama_kv_tier_compact_cutover_on("0"));
    CHECK(!llama_kv_tier_compact_cutover_on("off"));

    std::vector<uint32_t> tried;
    CHECK(llama_kv_tier_compact_stage(5000, [&](uint32_t u) { tried.push_back(u); return false; }) == 0);
    CHECK((tried == std::vector<uint32_t>{ 4096, 2048, 1024, 512, 256, 128 }));
    // the planned size was refused already, so the search starts below it and stops at the first size that fits
    tried.clear();
    CHECK(llama_kv_tier_compact_stage(4096, [&](uint32_t u) { tried.push_back(u); return u <= 1024; }) == 1024);
    CHECK((tried == std::vector<uint32_t>{ 2048, 1024 }));
    CHECK(llama_kv_tier_compact_stage(3000, [](uint32_t) { return true; }) == 2048);
    CHECK(llama_kv_tier_compact_stage(4096, [](uint32_t u) { return u <= 200; }) == 128);
    CHECK(llama_kv_tier_compact_stage(128, [](uint32_t) { return true; }) == 0);

    const size_t head_rec = 35328; // one 4/4 SJ-KVaRN record of a 256-wide head
    CHECK(llama_kv_tier_strip_bytes(llama_kv_tier_spec_lsa_strip(1, head_rec)) == 4192);
    CHECK(llama_kv_tier_strip_bytes(llama_kv_tier_spec_lsa_strip(4, 4 * head_rec)) == 16768);
    CHECK(llama_kv_tier_strip_bytes(llama_kv_tier_spec_qsa(2, 2 * head_rec)) == 2096);
    CHECK(llama_kv_tier_strip_bytes(llama_kv_tier_spec_lsa_page(2, 2 * head_rec)) == 2 * head_rec);

    // three rows select the same unit of a full stage in epoch 7, one more in epoch 8: two host reads
    uint32_t last = 0, n_overflow = 0;
    for (uint32_t epoch : { 7u, 7u, 7u, 8u }) {
        n_overflow += ggml_kv_tier_overflow_is_new(last, epoch) ? 1 : 0;
        last = epoch;
    }
    CHECK(n_overflow == 2);
    CHECK(ggml_kv_tier_demand_misses(5, 7, 2) == 14);
    CHECK(ggml_kv_tier_demand_misses(0, 0, 0) == 0);
}

// One layer's ring in host memory, driven through the same helpers as the kernels.
struct probation_sim {
    std::vector<int32_t>  map, tag, src;
    std::vector<uint32_t> gen, stamp;
    uint32_t hand = 0, cursor = 0, evictions = 0;
    ggml_kv_tier_probation pb;

    probation_sim(uint32_t n, uint32_t units) : map(units), tag(n), src(n), gen(n), stamp(n) {
        pb.map = map.data(); pb.tag = tag.data(); pb.src = src.data(); pb.gen = gen.data(); pb.stamp = stamp.data();
        pb.hand = &hand;
        pb.n = n;
    }
    int find(int unit, uint32_t rec_gen) const { return ggml_kv_tier_probation_find(pb, unit, rec_gen); }
    int insert(int unit, uint32_t rec_gen, uint32_t epoch) {
        bool ev = false;
        const int s = ggml_kv_tier_probation_insert(pb, &cursor, unit, rec_gen, 1, epoch, &ev);
        evictions += ev ? 1 : 0;
        return s;
    }
    void end_resolve() { hand = (hand + std::min(cursor, pb.n)) % pb.n; cursor = 0; }
};

static void test_probation_ring_and_admit_window() {
    printf("[A1c] Probation ring (insert, hit, overwrite, stale records), VRAM ladder and LLAMA_KV_TIER_ADMIT_WIN\n");
    probation_sim r(4, 64);
    CHECK(r.find(5, 0) == -1);
    CHECK(r.insert(5, 0, 1) == 0 && r.insert(6, 0, 1) == 1 && r.insert(7, 0, 1) == 2);
    r.end_resolve();
    CHECK(r.find(5, 0) == 0 && r.find(6, 0) == 1 && r.find(7, 0) == 2 && r.find(8, 0) == -1);
    // the record of units 5..7 was sealed or written again: rec_gen moved on, the saved bytes must not be used
    CHECK(r.find(5, 1) == -1 && r.find(6, 1) == -1);
    // unit 6 is a source of resolve 2: the inserts of that resolve go around slot 1, the oldest other entry goes
    r.stamp[1] = 2;
    CHECK(r.insert(20, 0, 2) == 3 && r.insert(21, 0, 2) == 0);
    CHECK(r.insert(22, 0, 2) == 2);
    CHECK(r.insert(23, 0, 2) == -1); // one lap per resolve
    r.end_resolve();
    CHECK(r.evictions == 2);
    CHECK(r.find(5, 0) == -1 && r.find(7, 0) == -1);
    CHECK(r.find(6, 0) == 1 && r.find(20, 0) == 3 && r.find(21, 0) == 0 && r.find(22, 0) == 2);
    // a stale entry of a unit is replaced: the old slot no longer belongs to it, and freeing that slot keeps the new entry
    CHECK(r.insert(21, 1, 3) >= 0);
    const int s21 = r.find(21, 1);
    CHECK(s21 >= 0 && r.find(21, 0) == -1);
    for (int u = 40; u < 43; ++u) { r.insert(u, 0, 3); }
    CHECK(r.find(21, 1) == s21);
    // clear: a new cutover starts from zeroed memory
    probation_sim fresh(4, 64);
    CHECK(fresh.find(21, 1) == -1 && fresh.find(0, 0) == -1);
    // off
    ggml_kv_tier_probation off;
    CHECK(ggml_kv_tier_probation_find(off, 5, 0) == -1);
    CHECK(ggml_kv_tier_probation_layer_bytes(0, 1000, 4192) == 0);

    // the planner must never charge less than the backend allocates
    const int64_t strip = 4192, layers = 12, units = 8192;
    for (uint32_t n : { 64u, 100u, 128u, 256u, 4096u }) {
        CHECK(llama_kv_tier_probation_bytes(n, layers, layers * units, strip) >=
              layers * int64_t(ggml_kv_tier_probation_layer_bytes(n, units, strip)));
    }
    CHECK(llama_kv_tier_probation_bytes(0, layers, layers * units, strip) == 0);
    auto fit = [&](uint32_t want, int64_t spare) { return llama_kv_tier_probation_fit(want, spare, layers, layers * units, strip); };
    auto cost = [&](uint32_t n) { return llama_kv_tier_probation_bytes(n, layers, layers * units, strip); };
    CHECK(fit(256, GiB) == 256);
    CHECK(fit(256, cost(256) - 1) == 128);
    CHECK(fit(256, cost(128) - 1) == 64);
    CHECK(fit(256, cost(64) - 1) == 0);
    CHECK(fit(256, 0) == 0 && fit(256, -MiB) == 0);
    CHECK(fit(0, GiB) == 0);
    CHECK(fit(1000, GiB) == 1000 && fit(1000, cost(1000) - 1) == 256);
    CHECK(fit(32, GiB) == 32 && fit(32, cost(32) - 1) == 0);

    CHECK(llama_kv_tier_parse_admit_win(nullptr) == 0 && llama_kv_tier_parse_admit_win("") == 0 && llama_kv_tier_parse_admit_win("x") == 0);
    CHECK(llama_kv_tier_parse_admit_win("0") == 1 && llama_kv_tier_parse_admit_win("-3") == 1);
    CHECK(llama_kv_tier_parse_admit_win("6") == 6);
    CHECK(ggml_kv_tier_admit_window(0, 0) == 2 && ggml_kv_tier_admit_window(1, 0) == 2 && ggml_kv_tier_admit_window(4, 0) == 5);
    CHECK(ggml_kv_tier_admit_window(4, 1) == 1 && ggml_kv_tier_admit_window(1, 6) == 6);
    // protect comes from the active streams only
    auto in = make_base_in(12288, 900, 131072);
    in.n_active_streams = 4;
    const auto out = llama_kv_tier_step(in);
    CHECK(out.protect == 4);
    CHECK(out.slot_budget_bytes >= int64_t(out.target_hot_units) * in.unit_slot_bytes_total);
}

static void test_xlayer_headroom_margin_and_traffic() {
    printf("[A1d] LLAMA_LSA_J3_XLAYER: stage headroom, score margin, PCIe traffic and precision\n");
    // K = min(K_max, stage_n - expected_demand - safety), never below 0
    CHECK(ggml_kv_tier_xlayer_k(64, 4096, 100, 32) == 64);
    CHECK(ggml_kv_tier_xlayer_k(64, 256, 200, 32) == 24);
    CHECK(ggml_kv_tier_xlayer_k(64, 256, 224, 32) == 0);
    CHECK(ggml_kv_tier_xlayer_k(64, 256, 300, 32) == 0);
    CHECK(ggml_kv_tier_xlayer_k(64, 256, UINT32_MAX, UINT32_MAX) == 0);
    CHECK(ggml_kv_tier_xlayer_k(64, 0, 0, 0) == 0);
    CHECK(ggml_kv_tier_xlayer_k(0, 4096, 0, 0) == 0);
    for (uint32_t stage_n : { 128u, 256u, 512u, 4096u }) {
        for (uint32_t demand = 0; demand <= stage_n + 64u; demand += 7u) {
            const uint32_t k = ggml_kv_tier_xlayer_k(256, stage_n, demand, 32);
            CHECK(k == 0 || k + demand + 32 <= stage_n);
        }
    }

    // expected demand: a peak counts at once, then decays, and never below the current demand
    CHECK(ggml_kv_tier_expected_demand(0, false, 256) == 256); // no resolve yet
    CHECK(ggml_kv_tier_expected_demand(0, true, 256) == 0);
    uint32_t ema = ggml_kv_tier_demand_ema(0, 100);
    CHECK(ggml_kv_tier_expected_demand(ema, true, 256) == 100);
    uint32_t prev = ema;
    for (int i = 0; i < 200; ++i) {
        ema = ggml_kv_tier_demand_ema(ema, 20);
        CHECK(ema <= prev && ggml_kv_tier_expected_demand(ema, true, 256) >= 20);
        prev = ema;
    }
    CHECK(ggml_kv_tier_expected_demand(ema, true, 256) == 20);
    CHECK(ggml_kv_tier_expected_demand(ggml_kv_tier_demand_ema(ema, 90), true, 256) == 90);

    // score margin over the 256 bins
    CHECK(ggml_kv_tier_margin_bin(0.0f, true) == 0 && ggml_kv_tier_margin_bin(0.0f, false) == 0);
    CHECK(ggml_kv_tier_margin_bin(0.5f, true) == 128);
    CHECK(ggml_kv_tier_margin_bin(0.25f, true) == 64);
    CHECK(ggml_kv_tier_margin_bin(1.0f, true) == 255);
    CHECK(ggml_kv_tier_margin_bin(0.25f, false) == 256); // all scores equal: nothing stands out

    // 100 misses, 40 prefetched strips (10 of them from probation), 5 probation hits, 25 prefetch hits; 4 heads
    const uint64_t strip = 16768;
    const uint64_t net   = ggml_kv_tier_net_pcie_bytes(100, 40, 10, strip);
    CHECK(net == 130 * strip);
    CHECK(ggml_kv_tier_pcie_delta_bytes(net, 100, 5, 25, strip) == 0);
    CHECK(ggml_kv_tier_pcie_delta_bytes(net, 100, 20, 25, strip) == -int64_t(15 * strip));
    CHECK(ggml_kv_tier_pcie_delta_bytes(net, 100, 0, 0, strip) == int64_t(30 * strip)); // waste costs traffic
    CHECK(ggml_kv_tier_net_pcie_bytes(7, 3, 5, strip) == 7 * strip);
    CHECK(ggml_kv_tier_pf_precision(0, 0) == 0.0);
    CHECK(ggml_kv_tier_pf_precision(30, 10) == 0.75);
}

static void test_vram_band_and_hard_caps() {
    printf("[A1] VRAM band calibration and hard caps (8/10/12/24 GB)\n");
    int64_t eff_r = 0, eff_s = 0;
    // 24 GB card: hard cap = 23,552 MiB => hard floor = 1,024 MiB
    CHECK(llama_kv_tier_hard_reserve(24576 * MiB, false) == 1024 * MiB);
    llama_kv_tier_vram_band(1024 * MiB, 1024 * MiB, 4096 * MiB, 24576 * MiB, false, &eff_r, &eff_s);
    CHECK(eff_r == 1024 * MiB);
    // Small card headed vs headless
    CHECK(llama_kv_tier_hard_reserve(8192 * MiB, false) == 1024 * MiB);
    CHECK(llama_kv_tier_hard_reserve(8192 * MiB, true)  == 500 * MiB);
    CHECK(llama_kv_tier_hard_reserve(12288 * MiB, false) == 1024 * MiB);
    CHECK(llama_kv_tier_hard_reserve(12288 * MiB, true)  == 500 * MiB);
    // >24 GB cards (e.g. 32 GB RTX 5090, 80 GB A100): must NOT apply 24 GB 23,552 MiB cap subtraction!
    CHECK(llama_kv_tier_hard_reserve(32768 * MiB, false) == 1024 * MiB);
    CHECK(llama_kv_tier_hard_reserve(32768 * MiB, true)  == 500 * MiB);
    CHECK(llama_kv_tier_hard_reserve(81920 * MiB, false) == 1024 * MiB);
    CHECK(llama_kv_tier_hard_reserve(81920 * MiB, true)  == 500 * MiB);

    // Pool slack calibration: baseline_free = 1,600 MiB -> slack = 256 MiB -> adj_base = 1,344 MiB;
    // eff_reserve must NEVER drop below hard_floor (1,024 MiB on 24 GB).
    // free memory the user asks for (--fit-target): only what goes beyond the tier's own reserve counts
    CHECK(llama_kv_tier_keep_extra(3072 * MiB, 1024 * MiB, 24576 * MiB, false) == 2048 * MiB);
    CHECK(llama_kv_tier_keep_extra(1024 * MiB, 1024 * MiB, 24576 * MiB, false) == 0);
    CHECK(llama_kv_tier_keep_extra( 300 * MiB,  500 * MiB, 12288 * MiB, true)  == 0);
    CHECK(llama_kv_tier_keep_extra(0, 1024 * MiB, 24576 * MiB, false) == 0);
    // host memory for the moved cells: the floor stays free, what others have reserved counts, unknown memory = no
    int64_t have = 0;
    CHECK( llama_kv_tier_host_room(10 * GiB, 20 * GiB, 0, 5 * GiB, &have) && have == 15 * GiB);
    CHECK( llama_kv_tier_host_room(15 * GiB, 20 * GiB, 0, 5 * GiB, nullptr));
    CHECK(!llama_kv_tier_host_room(15 * GiB, 20 * GiB, 1 * GiB, 5 * GiB, &have) && have == 14 * GiB);
    CHECK(!llama_kv_tier_host_room( 1 * GiB,  4 * GiB, 0, 5 * GiB, &have) && have == 0);
    CHECK(!llama_kv_tier_host_room( 1 * GiB, -1, 0, 5 * GiB, &have) && have < 0);
    llama_kv_tier_vram_band(1024 * MiB, 1024 * MiB, 1600 * MiB, 24576 * MiB, false, &eff_r, &eff_s);
    CHECK(eff_r >= 1024 * MiB);

    // Fixed values for given free memory; the test on the card below reads the reserve from the tier and does not repeat them.
    // A 24 GB card that reports 24,111 MiB: floor 559 MiB. With 3,000 MiB free that is the reserve without a display (500
    // asked), 1,024 with one; with 1,600 free half of the 1,344 MiB behind the slack.
    CHECK(llama_kv_tier_hard_reserve(24111 * MiB, true) == 559 * MiB);
    llama_kv_tier_vram_band(500 * MiB, 1024 * MiB, 3000 * MiB, 24111 * MiB, true, &eff_r, &eff_s);
    CHECK(eff_r == 559 * MiB && eff_s == 1024 * MiB);
    llama_kv_tier_vram_band(1024 * MiB, 1024 * MiB, 3000 * MiB, 24111 * MiB, false, &eff_r, &eff_s);
    CHECK(eff_r == 1024 * MiB && eff_s == 1024 * MiB);
    llama_kv_tier_vram_band(1024 * MiB, 1024 * MiB, 1600 * MiB, 24111 * MiB, false, &eff_r, &eff_s);
    CHECK(eff_r == 672 * MiB && eff_s == 672 * MiB);
    // less free than reserve and hysteresis: 800 MiB free, 400 for the work, 136 of the rest hysteresis
    int64_t eff_h = 0;
    llama_kv_tier_calibrate_triggers(559 * MiB, 256 * MiB, 800 * MiB, false, &eff_r, &eff_h);
    CHECK(eff_r == 264 * MiB && eff_h == 136 * MiB);
}

// LLAMA_FIT_CACHE_MARGIN: the reserve of a cache that starts with little free memory stays at the margin where its cells leave that much
static void test_margin_floor() {
    printf("[A1] reserve of a tight start\n");
    const auto res = [](int64_t base, int64_t keep, int64_t * hyst = nullptr) {
        int64_t r = 0, h = 0;
        llama_kv_tier_calibrate_triggers(500 * MiB, 256 * MiB, base, false, &r, &h, keep);
        if (hyst) { *hyst = h; }
        return r;
    };
    CHECK(res(700 * MiB, 0) < 300 * MiB);               // as before
    for (int64_t base : { 100, 300, 442, 560, 700, 755, 756, 1062, 4000 }) {
        const int64_t keep = llama_kv_tier_margin_floor(500 * MiB, base * MiB, 200 * MiB, 128 * MiB);
        int64_t h = 0;
        CHECK(keep >= 0 && keep <= 500 * MiB);
        CHECK(res(base * MiB, keep, &h) >= res(base * MiB, 0) && res(base * MiB, keep) <= 500 * MiB);
        CHECK(h >= 0 && (keep < 500 * MiB || res(base * MiB, keep) + h < base * MiB)); // no move of cells at the start
    }
    CHECK(res(900 * MiB, llama_kv_tier_margin_floor(500 * MiB, 900 * MiB, 200 * MiB, 128 * MiB)) == 500 * MiB); // room for both
    CHECK(llama_kv_tier_margin_floor(500 * MiB, 442 * MiB, 208 * MiB, 128 * MiB) == 106 * MiB);                 // the cells come first
    CHECK(llama_kv_tier_margin_floor(500 * MiB, -1, 208 * MiB, 128 * MiB) == 0);
}

static void test_stage1_triggers_and_hysteresis() {
    printf("[A2] Stage 1 hysteresis, reactive trigger, and proactive growth trigger\n");
    // Ample headroom: stays in Stage 1 (0 pinned RAM, 0 overhead)
    {
        auto in = make_base_in(24576, 4096, 131072);
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(!out.host_ram_vetoed);
    }
    // Just above trigger line (eff_reserve 1024 + hyst 256 = 1280 MiB): stays Stage 1
    {
        auto in = make_base_in(24576, 1300, 131072);
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
    }
    // Reactive trigger (free 1200 < 1280 MiB): enters Stage 2 cutover
    {
        auto in = make_base_in(24576, 1200, 131072);
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.target_hot_units > 0);
        CHECK(out.evac_quantum_bytes == 32 * MiB);
    }
    // Proactive growth trigger (free 1600 > 1280, but next VMM growth 700 > headroom 576 MiB)
    {
        auto in = make_base_in(24576, 1600, 131072);
        in.next_vmm_growth_bytes = 700 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.urgent_evac);
    }
}

// The tier must not plan with RAM that a memory limit of this process (container, systemd unit) keeps from it.
// To test that part run it under a limit: systemd-run --user --scope -p MemoryMax=4G test-kv-tier
static void test_host_ram_follows_memory_limit() {
#if defined(__linux__)
    for (const char * e : { "LLAMA_TEST_HOST_TOTAL_MIB", "LLAMA_TEST_HOST_AVAIL_MIB" }) {
        const char * v = std::getenv(e);
        if (v != nullptr && *v != '\0') {
            printf("test_host_ram_follows_memory_limit: skipped, %s is set\n", e);
            return;
        }
    }
    int64_t memtotal = -1;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        long long kb = 0;
        if (fscanf(f, "MemTotal: %lld kB", &kb) == 1) { memtotal = int64_t(kb) * 1024; }
        fclose(f);
    }
    const int64_t total = llama_kv_tier_host_mem_total();
    const int64_t avail = llama_kv_tier_host_mem_available();
    uint64_t limit = 0, room = 0;
    if (llama_host_ram_cgroup(&limit, &room) && int64_t(limit) < memtotal) {
        CHECK(total == int64_t(limit));
        CHECK(avail > 0 && avail <= int64_t(limit));
        // a cold tier as large as the limit has to be refused, however much RAM the host has
        CHECK(!llama_kv_tier_try_reserve_host_ram(int64_t(limit), 0));
        printf("test_host_ram_follows_memory_limit: limit %.2f GiB, usable %.2f GiB, host %.2f GiB\n",
                double(limit) / double(GiB), double(avail) / double(GiB), double(memtotal) / double(GiB));
    } else {
        CHECK(total == memtotal);
        CHECK(avail > 0 && avail <= memtotal);
        printf("test_host_ram_follows_memory_limit: no limit, host %.2f GiB\n", double(total) / double(GiB));
    }
#endif
}

static void test_host_ram_5gib_floor_veto() {
    printf("[A3] 5 GiB host RAM floor veto (1-card and 2-card accumulated)\n");
    // 1-card: planned pinned = 1024 records * 2 MiB = 2 GiB; host_avail = 6.5 GiB -> 4.5 GiB < 5 GiB => VETO!
    {
        auto in = make_base_in(24576, 1100, 131072);
        in.host_avail_bytes = int64_t(6.5 * double(GiB));
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(out.host_ram_vetoed);
    }
    // 2-card: Card 0 already committed 2 GiB; Card 1 needs 2 GiB; host_avail = 8.5 GiB -> 4.5 GiB < 5 GiB => VETO!
    {
        auto in = make_base_in(24576, 1100, 131072);
        in.host_avail_bytes            = int64_t(8.5 * double(GiB));
        in.host_pinned_committed_bytes = 2 * GiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(out.host_ram_vetoed);
    }
    // 2-card with sufficient host RAM (12 GiB): proceeds cleanly!
    {
        auto in = make_base_in(24576, 1100, 131072);
        in.host_avail_bytes            = 12 * GiB;
        in.host_pinned_committed_bytes = 2 * GiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.host_ram_vetoed);
    }
    // H4: Unknown / unreadable /proc/meminfo (host_avail_bytes == -1) MUST fail closed!
    {
        auto in = make_base_in(24576, 1100, 131072);
        in.host_avail_bytes = -1;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(out.host_ram_vetoed);
    }
    // H4: Concurrent multi-context host RAM admission race test (8 threads x 4 GiB with 11 GiB avail, 5 GiB floor -> max 1 succeeds!)
    {
        std::atomic<int> admitted{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < 8; ++i) {
            threads.emplace_back([&]() {
                if (llama_kv_tier_try_reserve_host_ram(4 * GiB, 5 * GiB, 11 * GiB)) {
                    admitted.fetch_add(1, std::memory_order_acq_rel);
                }
            });
        }
        for (auto & th : threads) th.join();
        CHECK(admitted.load() == 1);
        if (admitted.load() > 0) {
            llama_kv_tier_release_host_ram(int64_t(admitted.load()) * 4 * GiB);
        }
        // Fail-closed on unknown host avail (-1)
        CHECK(!llama_kv_tier_try_reserve_host_ram(1 * GiB, 5 * GiB, -1));
    }
}

static void test_51072_floor_and_small_card_stage() {
    printf("[A4] 51,072-cell floor clamping (H6), cutover peak (H5), QSA ceiling, and infeasible small-card flagging\n");
    // 24 GB card with exact VRAM for 59,392 cells (3,712 strips * 256 KiB = 928 MiB + 128 MiB meta = 1,056 MiB):
    // H6: Shared staging MUST NOT push s_target below s_min_units (3,712 strips = 59,392 cells)!
    {
        auto in = make_base_in(24576, 1024, 262144);
        in.vmm_mapped_bytes = 1056 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.budget_infeasible);
        CHECK(out.target_hot_cells >= 51072 + 128 + 8192);
        CHECK(out.floor_clamped);
    }
    // R2-H3: Tight 8 GB card where physical VRAM CANNOT fit the 51,072-cell hard floor (+ sinks + window = 59,392):
    // MUST enforce the floor as a hard admission constraint -> reject cutover (budget_infeasible=true, ACT_NONE)!
    {
        auto in = make_base_in(8192, 900, 204800, false);
        in.vmm_mapped_bytes = 700 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out.budget_infeasible);
        CHECK(out.floor_clamped);
        CHECK(out.target_hot_units == 0);
    }
    // The same card: the budget is reported, the next smaller floor fits it, and planning with that floor starts the cutover.
    {
        auto in = make_base_in(8192, 900, 204800, false);
        in.vmm_mapped_bytes = 700 * MiB;
        const auto out = llama_kv_tier_step(in);
        const int64_t need = in.keep_floor_cells + in.sinks_cells + in.window_cells;
        CHECK(out.budget_cells > 0 && out.budget_cells < need);
        const int64_t f = llama_kv_tier_smaller_floor(in.keep_floor_cells, out.budget_cells, in.sinks_cells, in.window_cells, in.record_cells);
        CHECK(f >= 2048 && f < in.keep_floor_cells && f % in.record_cells == 0);
        CHECK(f == 2048 || f + in.sinks_cells + in.window_cells <= out.budget_cells);
        in.keep_floor_cells = f;
        in.keep_cur_cells   = f;
        const auto out2 = llama_kv_tier_step(in);
        CHECK(out2.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out2.budget_infeasible);
        CHECK(llama_kv_tier_smaller_floor(2048, 4096, 128, 4864, 128) == 0);
        CHECK(llama_kv_tier_smaller_floor(51072, 0, 128, 4864, 128) == 2048);
        CHECK(llama_kv_tier_smaller_floor(51072, 16000, 128, 4864, 128) == 6912);
        CHECK(llama_kv_tier_smaller_floor(6912, 16000, 128, 4864, 128) == 2048);
    }
    // 8 GB card with explicit smaller floor (e.g. user set LLAMA_KV_TIER_FLOOR_CELLS=16384):
    // fits floor AND S_target < 1.25 * one_step_read_set => auto-sizes shared stage + enables 2-hit admit!
    {
        auto in = make_base_in(8192, 1024, 204800, false);
        in.keep_floor_cells = 16384;
        in.keep_cur_cells   = 32768;
        in.vmm_mapped_bytes = 640 * MiB; // 640 - 128 meta = 512 MiB = 2,048 strips = 32,768 cells > 24,704 floor!
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.budget_infeasible);
        CHECK(out.target_hot_cells >= 16384 + 128 + 8192);
        CHECK(out.stage_units > 0);
        CHECK(out.enable_admit_2hit);
    }
    // GH #252: Stage 1->2 cutover with stage_units == 0 MUST keep enable_admit_2hit == false even when s_target < safe_read_units!
    {
        auto in = make_base_in(8192, 1024, 204800, false);
        in.keep_floor_cells = 16384;
        in.keep_cur_cells   = 32768;
        in.vmm_mapped_bytes = 640 * MiB;
        in.stage_unit_bytes = 0; // force stage_units == 0
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.stage_units == 0);
        CHECK(!out.enable_admit_2hit);
    }
    // R2-H5: Stage 3 live resize must NEVER double-count already-allocated metadata/staging, and must
    // NOT shrink when headroom >= 0; under external pressure (headroom < 0), shrink only by deficit & obey floor!
    {
        auto in = make_base_in(24576, 1200, 262144);
        in.stage                  = LLAMA_KV_TIER_STAGE3_HYBRID;
        in.vmm_mapped_bytes       = 1400 * MiB;
        in.fixed_meta_bytes_total = 400 * MiB; // already deducted from free_vram_bytes!
        // R3-M1: Stage 3 with headroom >= 0 MUST preserve enable_admit_2hit when live active slots < 1.25 * one_step_read_set!
        in.current_active_slots = 4000; // 4000 * 16 = 64000 < 1.25 * 59392 = 74240 -> 2-hit MUST remain ON!
        auto out_ok = llama_kv_tier_step(in);
        CHECK(out_ok.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(!out_ok.budget_infeasible);
        CHECK(out_ok.target_hot_units == 0); // headroom >= 0 -> keep current slots untouched!
        CHECK(out_ok.enable_admit_2hit);     // R3-M1: 2-hit admission preserved!

        // External VRAM pressure: free drops 200 MiB below eff_reserve (824 < 1024) -> budget = 1400 - 200 = 1200 MiB
        // (4,800 strips = 76,800 cells, NOT 1200 - 400 = 800 MiB!). Match live slots to 1400 MiB (5600 * 256 KiB).
        in.current_active_slots = 5600;
        in.free_vram_bytes = 824 * MiB;
        auto out_press = llama_kv_tier_step(in);
        CHECK(!out_press.budget_infeasible);
        CHECK(out_press.target_hot_units == 4800);
        CHECK(out_press.target_hot_cells == 76800);

        // Severe external pressure pushing below 59,392-cell hard floor (3,712 strips = 928 MiB):
        // R4-H4 partial shrink clamps at the 59,392-cell hard floor AND reports budget_infeasible=true!
        in.free_vram_bytes = 400 * MiB; // headroom = -624 -> 1400 - 624 = 776 MiB < 928 MiB floor
        auto out_floor = llama_kv_tier_step(in);
        CHECK(out_floor.budget_infeasible);
        CHECK(out_floor.floor_clamped);
        CHECK(out_floor.target_hot_units == 3712);
        CHECK(out_floor.target_hot_cells == 59392);
    }
    // Completely infeasible budget (< 1 hot unit fits): cutover MUST be rejected cleanly!
    {
        auto in = make_base_in(8192, 900, 204800, false);
        in.vmm_mapped_bytes       = 64 * MiB;
        in.fixed_meta_bytes_total = 256 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out.budget_infeasible);
        CHECK(out.target_hot_units == 0);
    }
    // H5: Cutover peak proactive trigger (free above hysteresis, but cutover_peak_extra > headroom -> triggers Stage 2 early!)
    {
        auto in = make_base_in(24576, 1400, 131072);
        in.cutover_peak_extra_bytes = 512 * MiB; // headroom = 1400 - 1024 = 376 < 512 => proactive cutover!
        in.in_place_codec           = true;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.urgent_evac); // H7: In-place codec with free > eff_reserve/2 stays bounded, NOT urgent!
    }
    // QSA --kv-gpu-tokens ceiling override (R3-H6: valid ceiling >= floor succeeds; incompatible ceiling < floor is REJECTED!)
    {
        auto in = make_base_in(24576, 1100, 262144);
        in.unit_cells            = 4;
        in.unit_slot_bytes_total = 64 * 1024; // 4 cells * 16 KiB/cell (scaled from 16-cell 256 KiB strips)
        in.vmm_mapped_bytes      = 2400 * MiB;
        in.hot_ceiling_cells     = 65536; // >= 51072 + 128 + 8192 = 59392 -> valid!
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.budget_infeasible);
        CHECK(out.target_hot_cells <= 65536);
        CHECK(out.target_hot_cells >= 51072 + 128 + 8192);

        // Incompatible ceiling (< 59,392 hard floor) MUST be explicitly rejected instead of silently lowering floor!
        in.hot_ceiling_cells = 32768;
        auto out_bad = llama_kv_tier_step(in);
        CHECK(out_bad.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out_bad.budget_infeasible);
        CHECK(out_bad.target_hot_units == 0);
    }
}

static void test_stage2_quanta_stage3_protect_and_reset() {
    printf("[A5] Stage 2 bounded quanta, urgent drain, Stage 3 multi-user protect, clear() reset, VMM fallback\n");
    // Normal Stage 2 step: bounded 32 MiB quantum
    {
        auto in = make_base_in(24576, 1100, 131072);
        in.stage                = LLAMA_KV_TIER_STAGE2_CUTOVER;
        in.evac_remaining_bytes = 256 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER);
        CHECK(!out.urgent_evac);
        CHECK(out.evac_quantum_bytes == 32 * MiB);
    }
    // Urgent Stage 2 step (free < eff_reserve/2): drains full remaining bytes immediately
    {
        auto in = make_base_in(24576, 400, 131072);
        in.stage                = LLAMA_KV_TIER_STAGE2_CUTOVER;
        in.evac_remaining_bytes = 256 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER);
        CHECK(out.urgent_evac);
        CHECK(out.evac_quantum_bytes == 256 * MiB);
    }
    // Stage 2 completion -> Stage 3
    {
        auto in = make_base_in(24576, 1400, 131072);
        in.stage                = LLAMA_KV_TIER_STAGE2_CUTOVER;
        in.evac_remaining_bytes = 0;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE3_HYBRID);
        CHECK(out.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER);
    }
    // Stage 3 multi-user protect = n_active_streams
    {
        auto in = make_base_in(24576, 1400, 131072);
        in.stage            = LLAMA_KV_TIER_STAGE3_HYBRID;
        in.n_active_streams = 4;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE3_HYBRID);
        CHECK(out.protect == 4);
    }
    // Stage 3 -> Stage 1 reset on clear()
    {
        auto in = make_base_in(24576, 1400, 131072);
        in.stage           = LLAMA_KV_TIER_STAGE3_HYBRID;
        in.clear_requested = true;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_RESET_TO_STAGE1);
    }
    // VMM unavailable -> clean fallback to static residency
    {
        auto in = make_base_in(24576, 1100, 131072);
        in.vmm_available = false;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_FALLBACK_STATIC);
    }
    // R4-H2: Exhausted QSA ceiling (has_hot_ceiling=true, hot_ceiling_cells=0) MUST be rejected, never unlimited!
    {
        auto in = make_base_in(24576, 8000, 131072);
        in.unit_cells        = 4;
        in.has_hot_ceiling   = true;
        in.hot_ceiling_cells = 0;
        auto out = llama_kv_tier_step(in);
        CHECK(out.budget_infeasible);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
    }
    // R4-H2: Floor division on ceiling (51071 cells / 4 = 12767 pages < 12768 min pages -> rejected!)
    {
        auto in = make_base_in(24576, 8000, 131072);
        in.unit_cells        = 4;
        in.sinks_cells       = 0;
        in.window_cells      = 0;
        in.keep_floor_cells  = 51072; // 12768 pages
        in.has_hot_ceiling   = true;
        in.hot_ceiling_cells = 51071; // floor(51071/4) = 12767 < 12768!
        auto out = llama_kv_tier_step(in);
        CHECK(out.budget_infeasible);
        CHECK(out.floor_clamped);
    }
    // R4-H2 + B1-R11: Explicit valid ceiling triggers Stage 1 -> Stage 2 cutover on projected logical records even when
    // free VRAM is plentiful, while page-rounded physical VMM bytes below the logical ceiling stay cleanly in Stage 1!
    {
        auto in = make_base_in(24576, 12000, 131072); // plenty of free VRAM (12 GiB >> 1.25 GiB trigger)
        in.sinks_cells           = 0;
        in.window_cells          = 0;
        in.keep_floor_cells      = 51072;
        in.has_hot_ceiling       = true;
        in.hot_ceiling_cells     = 65536; // 512 records of 128 cells
        in.n_sealed_records      = 512;
        in.next_needed_records   = 640;   // 640 * 128 = 81,920 > 65,536 ceiling!
        in.vmm_mapped_bytes      = 512 * in.unit_slot_bytes_total;
        in.next_vmm_growth_bytes = 128 * in.unit_slot_bytes_total;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.target_hot_cells <= 65536);

        // B1-R11 regression: 2-layer, 2-head repacked 16-cell strip with 2 MiB CUDA VMM page rounding!
        // 4 groups = 512 cells == hot_ceiling_cells, yet 2-layer page-rounded vmm_mapped_bytes (4 MiB) >
        // 32 * 2 * 2 * 4192 (536,576 B) -> MUST stay in Stage 1 until projected records cross 4!
        auto b1 = make_base_in(24576, 12000, 4096);
        b1.unit_cells            = 16;
        b1.record_cells          = 128;
        b1.total_records         = 32;
        b1.sinks_cells           = 128;
        b1.window_cells          = 256;
        b1.keep_floor_cells      = 128;
        b1.keep_cur_cells        = 128;
        b1.unit_slot_bytes_total = 2 * 2 * 4192; // 16,768 B/unit -> 32 units = 536,576 B
        b1.record_bytes_total    = 2 * 2 * int64_t(ggml_sj_kvarn_rec_bytes(256, 128, 4, 4));
        b1.vmm_mapped_bytes      = 4 * MiB;      // 2 MiB/layer VMM rounding >> 536 KiB!
        b1.next_vmm_growth_bytes = 0;
        b1.has_hot_ceiling       = true;
        b1.hot_ceiling_cells     = 4 * 128;      // 4 groups = 512 cells
        b1.n_sealed_records      = 0;
        b1.next_needed_records   = 4;            // <= 4 groups -> MUST remain Stage 1!
        auto b1_stay = llama_kv_tier_step(b1);
        CHECK(b1_stay.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(b1_stay.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);

        b1.next_needed_records   = 5;            // 5 > 4 groups -> MUST cut over!
        auto b1_cut = llama_kv_tier_step(b1);
        CHECK(b1_cut.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(b1_cut.target_hot_cells <= 512);
    }
    // R4-H4: Stage 3 small-deficit page-boundary shrink AND large-deficit partial shrink down to floor!
    {
        auto in = make_base_in(24576, 1024, 131072);
        in.stage                 = LLAMA_KV_TIER_STAGE3_HYBRID;
        in.n_layers              = 1;
        in.vmm_page_bytes        = 2ll << 20;
        in.unit_cells            = 128;
        in.unit_slot_bytes_total = 128ll << 10; // 128 KiB/unit -> 16 units per 2 MiB page
        in.sinks_cells           = 0;
        in.window_cells          = 0;
        in.keep_floor_cells      = 32 * 128; // 2 pages (32 units = 4 MiB)
        in.current_active_slots  = 36;       // 4.5 MiB logical -> 3 physical pages (6 MiB)
        in.vmm_mapped_bytes      = 6ll << 20;
        // Case A: 0.1 MiB deficit -> shrinks 36 -> 32 units (3 pages -> 2 pages, reclaiming 2 MiB!)
        in.free_vram_bytes       = (1024ll << 20) - (100ll << 10);
        auto out_small = llama_kv_tier_step(in);
        CHECK(out_small.target_hot_units == 32u);
        CHECK(!out_small.budget_infeasible);
        // Case B: 10 MiB deficit (> 2 MiB reclaimable above floor) -> STILL shrinks 36 -> 32 AND reports budget_infeasible!
        in.free_vram_bytes       = (1024ll << 20) - (10ll << 20);
        auto out_large = llama_kv_tier_step(in);
        CHECK(out_large.target_hot_units == 32u);
        CHECK(out_large.budget_infeasible);
        CHECK(out_large.floor_clamped);
    }
    // GH #252 (supersedes R4-M3): 2-hit admission MUST stay OFF when stage_units == 0 (avoids PCIe host-RAM read cliff)!
    {
        auto in = make_base_in(8192, 900, 262144);
        in.keep_cur_cells   = 98304;
        in.stage_unit_bytes = 0; // no staging
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.stage_units == 0u);
        CHECK(!out.enable_admit_2hit);
    }
    // GH #252: peak-admission trim of stage_units -> 0 MUST also clear enable_admit_2hit!
    {
        llama_kv_tier_step_out dec;
        dec.action            = LLAMA_KV_TIER_ACT_BEGIN_CUTOVER;
        dec.eff_reserve_bytes = 1024 * MiB;
        dec.stage_units       = 64u;
        dec.enable_admit_2hit = true;
        llama_kv_tier_budget_est est{};
        est.cutover_peak_extra_bytes = 512 * MiB;
        est.pinned_host_total_bytes  = 64 * MiB;
        llama_kv_tier_finalize_peak_admission(
                dec, est, /*free_vram_bytes=*/1280 * MiB, /*host_avail_bytes=*/16 * GiB,
                /*host_pinned_inflight_bytes=*/0, /*host_floor_bytes=*/5 * GiB,
                [](llama_kv_tier_budget_est * out_est) {
                    out_est->cutover_peak_extra_bytes = 128 * MiB;
                    out_est->pinned_host_total_bytes  = 32 * MiB;
                });
        CHECK(dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(dec.stage_units == 0u);
        CHECK(!dec.enable_admit_2hit);
    }
    // R5-H5 + R6-H2: Repacked codec rate-coupled proactive runway + dynamic bounded pacing over sustained prefill ramp!
    // Simulates Astra's exact scenario: 6 GiB sealed, 16 MiB/step sustained growth, 32 MiB base quantum (<= 128 MiB cap).
    // Verifies Stage 1 triggers early enough and EVERY SINGLE Stage 2 step stays non-urgent (<= 128 MiB) until Stage 3!
    {
        auto in = make_base_in(24576, 1344, 131072);
        in.in_place_codec           = false;
        in.next_vmm_growth_bytes    = 64 * MiB;
        in.cutover_peak_extra_bytes = 32 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.urgent_evac);

        // Sustained 6 GiB sealed + 16 MiB/step growth ramp simulation!
        auto ramp = make_base_in(24576, 3072, 131072);
        ramp.in_place_codec           = false;
        ramp.record_bytes_total       = 4 * MiB;
        ramp.n_sealed_records         = 1536; // 6 GiB sealed!
        ramp.total_records            = 2048;
        ramp.next_vmm_growth_bytes    = 16 * MiB; // 16 MiB/step sustained growth!
        ramp.cutover_peak_extra_bytes = 64 * MiB;
        ramp.quantum_bytes            = 32 * MiB;
        ramp.baseline_free_bytes      = 12288 * MiB;
        // Start with 2 GiB headroom (3 GiB free vs 1 GiB reserve) and step growth down 16 MiB/step until cutover triggers!
        bool entered_s2 = false;
        bool reached_s3 = false;
        int64_t evac_rem = 0;
        for (int step = 0; step < 256; ++step) {
            auto r = llama_kv_tier_step(ramp);
            if (!entered_s2) {
                if (r.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER) {
                    CHECK(!r.urgent_evac);
                    entered_s2 = true;
                    ramp.stage = LLAMA_KV_TIER_STAGE2_CUTOVER;
                    evac_rem   = ramp.n_sealed_records * ramp.record_bytes_total;
                    ramp.free_vram_bytes -= ramp.cutover_peak_extra_bytes;
                    ramp.evac_remaining_bytes = evac_rem;
                } else {
                    ramp.free_vram_bytes -= ramp.next_vmm_growth_bytes;
                    ramp.n_sealed_records += 4;
                }
            } else {
                if (r.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER) {
                    reached_s3 = true;
                    break;
                }
                CHECK(r.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER);
                CHECK(!r.urgent_evac); // ZERO urgent multi-GiB stalls across the entire 6 GiB ramp!
                CHECK(r.evac_quantum_bytes <= 128 * MiB); // Strictly bounded <= 128 MiB/step!
                CHECK(r.evac_quantum_bytes >= 32 * MiB || r.evac_quantum_bytes == evac_rem);
                // Advance sustained growth (new sealed records + VMM growth) minus evacuated quantum!
                evac_rem = std::max<int64_t>(0, evac_rem - r.evac_quantum_bytes);
                if (evac_rem > 0) {
                    evac_rem += ramp.next_vmm_growth_bytes;
                    ramp.free_vram_bytes -= ramp.next_vmm_growth_bytes;
                }
                ramp.evac_remaining_bytes = evac_rem;
            }
        }
        CHECK(entered_s2);
        CHECK(reached_s3);

        // R7-H1 + R8-M1: Preallocated hot-arena zero-VMM-delta interval test in EXACT CUDA queue-insertion order!
        // Reproduces Astra's exact 54-batch trace: 6 GiB initial backlog, 864 MiB preallocated VMM slack (54 * 16 MiB),
        // 4 MiB physical headroom. On EVERY batch, CUDA enqueues newly sealed records (+16 MiB) BEFORE draining!
        // Verifies completion (pre_evac == 0) WITHIN 54 batches with 0 urgent stalls!
        auto pre = make_base_in(24576, 1028, 131072); // free = 1028 MiB -> headroom = 4 MiB above 1024 MiB reserve
        pre.stage                    = LLAMA_KV_TIER_STAGE2_CUTOVER;
        pre.in_place_codec           = false;
        pre.record_bytes_total       = 4 * MiB;
        pre.n_sealed_records         = 1536;
        pre.total_records            = 2048;
        pre.quantum_bytes            = 32 * MiB;
        pre.baseline_free_bytes      = 12288 * MiB;
        int64_t pre_evac             = 6144 * MiB; // 6 GiB backlog
        int64_t pre_slack            = 864 * MiB;  // 54 batches * 16 MiB preallocated hot arena!
        int batches_used = 0;
        for (int b = 0; b < 54 && pre_evac > 0; ++b) {
            // Exact CUDA queue-insertion order: new seals (+16 MiB) land & consume slack BEFORE draining!
            pre_evac  += 16 * MiB;
            pre_slack -= 16 * MiB;
            pre.evac_remaining_bytes     = pre_evac;
            pre.next_vmm_growth_bytes    = 0; // preallocated VMM covers this batch!
            pre.logical_growth_bytes     = 16 * MiB;
            pre.stage2_free_runway_bytes = 4 * MiB + pre_slack;
            auto r = llama_kv_tier_step(pre);
            CHECK(r.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER);
            CHECK(!r.urgent_evac);
            CHECK(r.evac_quantum_bytes <= 256 * MiB);
            if (b < 10) {
                CHECK(r.evac_quantum_bytes >= 128 * MiB);
            }
            pre_evac = std::max<int64_t>(0, pre_evac - r.evac_quantum_bytes);
            ++batches_used;
        }
        CHECK(pre_evac == 0); // Finished completely within the 54-batch preallocated runway (0 MiB remaining)!
        CHECK(batches_used <= 54);
        pre.evac_remaining_bytes = 0;
        auto r_fin = llama_kv_tier_step(pre);
        CHECK(r_fin.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER);

        // R9-M1: Explicit future_steps == 0 regression (runway < eff_rate) must NOT signed-overflow!
        {
            auto zf = pre;
            zf.evac_remaining_bytes     = 118 * MiB;
            zf.next_vmm_growth_bytes    = 0;
            zf.logical_growth_bytes     = 16 * MiB;
            zf.stage2_free_runway_bytes = 4 * MiB; // 4 / 16 == 0 future steps!
            auto r_zf = llama_kv_tier_step(zf);
            CHECK(r_zf.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER);
            CHECK(!r_zf.urgent_evac);
            CHECK(r_zf.evac_quantum_bytes == 118 * MiB);
        }

        // R8-M2: Oversized LLAMA_KV_TIER_QUANTUM_MIB (e.g., 512 MiB) MUST still clamp non-urgent quanta to <= 256 MiB,
        // while true emergency urgent_evac still drains full backlog!
        {
            auto bigq = make_base_in(24576, 1200, 131072);
            bigq.stage                = LLAMA_KV_TIER_STAGE2_CUTOVER;
            bigq.in_place_codec       = false;
            bigq.quantum_bytes        = 512 * MiB;
            bigq.evac_remaining_bytes = 2048 * MiB;
            bigq.logical_growth_bytes = 16 * MiB;
            auto r_nonurgent = llama_kv_tier_step(bigq);
            CHECK(!r_nonurgent.urgent_evac);
            CHECK(r_nonurgent.evac_quantum_bytes == 256 * MiB);

            // Stage 1 begin also respects the 256 MiB non-urgent cap!
            auto bigq_s1 = make_base_in(24576, 1100, 131072);
            bigq_s1.quantum_bytes = 512 * MiB;
            auto r_s1 = llama_kv_tier_step(bigq_s1);
            CHECK(r_s1.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
            CHECK(!r_s1.urgent_evac);
            CHECK(r_s1.evac_quantum_bytes == 256 * MiB);

            // True emergency (< eff_reserve/2) still triggers full urgent drain!
            bigq.free_vram_bytes = 256 * MiB;
            auto r_urg = llama_kv_tier_step(bigq);
            CHECK(r_urg.urgent_evac);
            CHECK(r_urg.evac_quantum_bytes == 2048 * MiB);
        }
    }

    // R6-M2: Unit test production llama_kv_tier_plan_restore_groups() with fragmented peer physical IDs!
    {
        // Paged pool of 32 records: Peer Stream A holds fragmented physical IDs {2, 17, 29};
        // free list is descending {31, 30, 28, ..., 18, 16, ..., 3, 1, 0}; Stream B restores 10 records!
        std::vector<uint32_t> refs(32, 0u);
        refs[2] = 1u; refs[17] = 1u; refs[29] = 1u;
        std::vector<int32_t> free_desc;
        for (int32_t r = 31; r >= 0; --r) {
            if (refs[size_t(r)] == 0u) {
                free_desc.push_back(r);
            }
        }
        uint32_t groups_needed = 0, live_sealed = 0;
        CHECK(llama_kv_tier_plan_restore_groups(/*paged=*/true, refs, free_desc, {}, 10u, &groups_needed, &live_sealed));
        CHECK(live_sealed   == 30u); // High-water physical ID = 29 + 1 = 30!
        CHECK(groups_needed == 30u); // Preserves ALL peer records up to ID 29 (popped 10 lowest IDs are 0,1,3..10)!

        // Empty pool (no peers) restoring 10 records: live_sealed MUST be 0 (eligible for direct zero-evac restore)!
        std::vector<uint32_t> refs_empty(32, 0u);
        std::vector<int32_t> free_empty;
        for (int32_t r = 31; r >= 0; --r) { free_empty.push_back(r); }
        CHECK(llama_kv_tier_plan_restore_groups(/*paged=*/true, refs_empty, free_empty, {}, 10u, &groups_needed, &live_sealed));
        CHECK(live_sealed   == 0u);
        CHECK(groups_needed == 10u);

        // Insufficient free records MUST fail cleanly!
        CHECK(!llama_kv_tier_plan_restore_groups(/*paged=*/true, refs, free_desc, {}, 30u, &groups_needed, &live_sealed));

        // Non-paged multi-stream: takes max across streams!
        CHECK(llama_kv_tier_plan_restore_groups(/*paged=*/false, {}, {}, { 4u, 22u, 9u }, 12u, &groups_needed, &live_sealed));
        CHECK(live_sealed   == 22u);
        CHECK(groups_needed == 22u);
    }
}

// ============================================================================
// Part B: Real CUDA VMM 3-Stage + GPU CLOCK / Staging Tests
// ============================================================================

using fn_vmm_avail      = bool (*)(ggml_backend_dev_t);
using fn_first_ranges   = void (*)(const size_t *, const size_t *, int);
using fn_buft           = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, const llama_kv_tier_spec *);
using fn_get_stats      = bool (*)(ggml_backend_buffer_t, llama_kv_tier_stats *);
using fn_set_reserve    = bool (*)(ggml_backend_buffer_t, size_t);
using fn_ensure_meta    = bool (*)(ggml_backend_buffer_t, uint32_t);
using fn_estimate_bytes = bool (*)(ggml_backend_buffer_t, uint32_t, uint32_t, uint32_t, llama_kv_tier_budget_est *);
using fn_map_groups     = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using fn_extend_s2_vmm  = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using fn_begin          = bool (*)(ggml_backend_buffer_t, const llama_kv_tier_cutover_params *);
using fn_step           = bool (*)(ggml_backend_buffer_t, size_t, uint32_t, bool, ggml_backend_t);
using fn_update_pol     = bool (*)(ggml_backend_buffer_t, uint32_t, bool, uint32_t);
using fn_shrink_slots   = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using fn_reset          = bool (*)(ggml_backend_buffer_t, uint32_t, ggml_backend_t);
using fn_unbind_scores  = void (*)(const ggml_tensor *);
using fn_test_resolve   = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, const float *, uint32_t, int32_t *, void *, size_t);
using fn_test_capture   = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, uint32_t, bool, uint32_t, int32_t *, int32_t *);
using fn_test_seal      = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, uint32_t, const void *);
using fn_test_async     = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, int32_t *, void *, size_t);
using fn_test_paged_sc  = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, const float *, uint32_t, uint32_t, uint32_t, uint16_t *, uint32_t);
using fn_test_two_ctx   = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, int32_t *, void *, size_t);
using fn_test_ahead_rs  = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const ggml_tensor *, uint32_t, const void *, const void *, int32_t *, void *, size_t);
using fn_test_async_ord = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, uint32_t);
using fn_test_graph_hs  = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const ggml_tensor *, uint32_t);
using fn_test_qsa_prep  = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, bool, const int32_t *, uint32_t, uint32_t *, int32_t *, void *, size_t);
using fn_test_qsa_ms    = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, const int32_t *, uint32_t, uint32_t, uint16_t *, uint16_t *, uint32_t);
using fn_test_read_vmm  = bool (*)(ggml_backend_buffer_t, const ggml_tensor *, uint32_t, void *, size_t);
using fn_body_ptr       = const char * (*)(const ggml_tensor *);
using fn_generation     = uint64_t (*)();
using fn_graph_matches  = bool (*)(const void *, const void *, bool);

struct cuda_tier_procs {
    ggml_backend_dev_t dev = nullptr;
    fn_vmm_avail      vmm_avail      = nullptr;
    fn_first_ranges   first_ranges   = nullptr;
    fn_buft           get_buft       = nullptr;
    fn_get_stats      get_stats      = nullptr;
    fn_set_reserve    set_reserve    = nullptr;
    fn_ensure_meta    ensure_meta    = nullptr;
    fn_estimate_bytes estimate_bytes = nullptr;
    fn_map_groups     map_groups     = nullptr;
    fn_extend_s2_vmm  extend_s2_vmm  = nullptr;
    fn_begin          begin          = nullptr;
    fn_step           step           = nullptr;
    fn_update_pol     update_pol     = nullptr;
    fn_shrink_slots   shrink_slots   = nullptr;
    fn_reset          reset          = nullptr;
    fn_unbind_scores  unbind_scores  = nullptr;
    fn_test_resolve   test_resolve   = nullptr;
    fn_test_capture   test_capture   = nullptr;
    fn_test_seal      test_seal      = nullptr;
    fn_test_async     test_async     = nullptr;
    fn_test_paged_sc  test_paged_sc  = nullptr;
    fn_test_two_ctx   test_two_ctx   = nullptr;
    fn_test_ahead_rs  test_ahead_rs  = nullptr;
    fn_test_async_ord test_async_ord = nullptr;
    fn_test_graph_hs  test_graph_hs  = nullptr;
    fn_test_qsa_prep  test_qsa_prep  = nullptr;
    fn_test_qsa_ms    test_qsa_ms    = nullptr;
    fn_test_read_vmm  test_read_vmm  = nullptr;
    fn_body_ptr       body_ptr       = nullptr;
    fn_generation     generation     = nullptr;
    fn_graph_matches  graph_matches  = nullptr;
};

enum class proc_load_status {
    NO_CUDA_VMM = 0,
    MISSING_PROCS = 1,
    OK = 2,
};

// R3-M3 + R4-M4: Distinguish unavailable CUDA VMM hardware from missing proc registration (never false-skip!).
static proc_load_status load_cuda_tier_procs(cuda_tier_procs & p) {
    ggml_backend_load_all();
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (!reg) continue;
        const char * reg_name = ggml_backend_reg_name(reg);
        const bool is_cuda_reg = reg_name && std::strstr(reg_name, "CUDA") != nullptr;
        auto vmm_fn = reinterpret_cast<fn_vmm_avail>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_vmm_available"));
        if (!vmm_fn) {
            if (is_cuda_reg) {
                p.dev = dev;
                return proc_load_status::MISSING_PROCS;
            }
            continue;
        }
        if (!vmm_fn(dev)) {
            continue; // Genuine lack of CUDA VMM support on this GPU/driver
        }

        p.dev            = dev;
        p.vmm_avail      = vmm_fn;
        p.first_ranges   = reinterpret_cast<fn_first_ranges>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_first_ranges"));
        p.get_buft       = reinterpret_cast<fn_buft>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_buffer_type"));
        p.get_stats      = reinterpret_cast<fn_get_stats>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_get_stats"));
        p.set_reserve    = reinterpret_cast<fn_set_reserve>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_set_hard_reserve"));
        p.estimate_bytes = reinterpret_cast<fn_estimate_bytes>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_estimate_bytes"));
        p.map_groups     = reinterpret_cast<fn_map_groups>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_map_groups"));
        p.extend_s2_vmm  = reinterpret_cast<fn_extend_s2_vmm>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_extend_stage2_vmm"));
        p.begin          = reinterpret_cast<fn_begin>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_begin_cutover"));
        p.step           = reinterpret_cast<fn_step>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_step_cutover"));
        p.update_pol     = reinterpret_cast<fn_update_pol>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_update_policy"));
        p.shrink_slots   = reinterpret_cast<fn_shrink_slots>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_shrink_slots"));
        p.reset          = reinterpret_cast<fn_reset>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_reset_to_stage1"));
        p.ensure_meta    = reinterpret_cast<fn_ensure_meta>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_ensure_meta"));
        p.unbind_scores  = reinterpret_cast<fn_unbind_scores>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_unbind_scores"));
        p.test_resolve   = reinterpret_cast<fn_test_resolve>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_resolve"));
        p.test_capture   = reinterpret_cast<fn_test_capture>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_capture_replay"));
        p.test_seal      = reinterpret_cast<fn_test_seal>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_seal_refresh"));
        p.test_async     = reinterpret_cast<fn_test_async>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_async_stage"));
        p.test_paged_sc  = reinterpret_cast<fn_test_paged_sc>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_paged_scores"));
        p.test_two_ctx   = reinterpret_cast<fn_test_two_ctx>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_two_ctx_join"));
        p.test_ahead_rs  = reinterpret_cast<fn_test_ahead_rs>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_ahead_reseal"));
        p.test_async_ord = reinterpret_cast<fn_test_async_ord>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_async_ahead_order"));
        p.test_graph_hs  = reinterpret_cast<fn_test_graph_hs>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_graph_handshake"));
        p.test_qsa_prep  = reinterpret_cast<fn_test_qsa_prep>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_qsa_prepare"));
        p.test_qsa_ms    = reinterpret_cast<fn_test_qsa_ms>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_qsa_multi_stream_scores"));
        p.test_read_vmm  = reinterpret_cast<fn_test_read_vmm>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_tier_test_read_vmm_record"));
        p.body_ptr       = reinterpret_cast<fn_body_ptr>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_kv_tier_body"));
        p.generation     = reinterpret_cast<fn_generation>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_kv_tier_generation"));
        p.graph_matches  = reinterpret_cast<fn_graph_matches>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_kv_tier_graph_matches"));
        const bool all_present = p.first_ranges && p.get_buft && p.get_stats && p.set_reserve && p.estimate_bytes &&
                                 p.map_groups && p.extend_s2_vmm && p.begin && p.step && p.update_pol &&
                                 p.shrink_slots && p.reset && p.unbind_scores && p.test_resolve && p.test_capture &&
                                 p.test_seal && p.test_async && p.test_paged_sc && p.test_two_ctx && p.test_ahead_rs &&
                                 p.test_async_ord && p.test_graph_hs && p.test_qsa_prep && p.test_qsa_ms &&
                                 p.test_read_vmm && p.body_ptr && p.generation && p.graph_matches;
        return all_present ? proc_load_status::OK : proc_load_status::MISSING_PROCS;
    }
    return proc_load_status::NO_CUDA_VMM;
}

static void fill_deterministic(std::vector<uint8_t> & buf, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        buf[i] = uint8_t(x & 0xFFu);
    }
}

// A failed per-record metadata reserve must roll the cutover back (Stage 1 kept, data intact), and a failed growth in
// Stage 2/3 must report failure (so evaluate() refuses the batch) without changing what is covered.
// QSA tier buffer of n_records records (one layer) with the first `used` records written and mapped in Stage 1.
struct meta_test_buf {
    ggml_context * ctx = nullptr;
    ggml_tensor  * t0  = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<uint8_t> ref;
};
static bool meta_test_buf_make(const cuda_tier_procs & p, const llama_kv_tier_spec & spec, uint32_t n_records,
        size_t stride, uint32_t used, int seed, meta_test_buf & m) {
    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    if (!buft) return false;
    m.ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
    m.t0  = ggml_new_tensor_1d(m.ctx, GGML_TYPE_I8, int64_t(size_t(n_records) * stride));
    m.buf = ggml_backend_alloc_ctx_tensors_from_buft(m.ctx, buft);
    if (!m.buf) { ggml_free(m.ctx); m.ctx = nullptr; return false; }
    if (!p.map_groups(m.buf, used, nullptr)) return false;
    m.ref.resize(size_t(used) * stride);
    fill_deterministic(m.ref, seed);
    ggml_backend_tensor_set(m.t0, m.ref.data(), 0, m.ref.size());
    return true;
}
static void meta_test_buf_free(meta_test_buf & m) {
    if (m.buf) ggml_backend_buffer_free(m.buf);
    if (m.ctx) ggml_free(m.ctx);
    m = {};
}

static void test_setenv(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static void test_unsetenv(const char * k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

// Point 1: begin_cutover must cover the batch's need (meta_records) when it is above the Stage 1 high-water, across
// a capacity step (high-water 8 groups, need 300 records: 256 -> 512), and roll back when that reserve fails.
// Point 2: a per-batch metadata growth failure in Stage 2/3 must make llama_kv_tier_runtime::evaluate() refuse the
// batch. GGML_KV_TIER_TEST_FAIL_META=1 is the test-only switch that makes every metadata growth fail.
static void test_cuda_meta_reserve_failure_rolls_back(const cuda_tier_procs & p) {
    printf("[META] per-record metadata: cutover covers the batch need, failure rolls back, evaluate() refuses\n");
    if (!p.ensure_meta) { CHECK(false); return; }
    const uint32_t n_records = 1024;
    const uint32_t heads     = 2;
    const size_t   stride    = 128 * 1024;
    const uint32_t used      = 8;
    const uint32_t need      = 300;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_qsa(heads, stride);
    const size_t b256 = ggml_kv_tier_meta_buf_bytes(heads, spec.meta_head_bytes, 256);
    const size_t b512 = ggml_kv_tier_meta_buf_bytes(heads, spec.meta_head_bytes, 512);
    CHECK(ggml_kv_tier_meta_grow_cap(0, std::max(used, need), n_records) == 512);

    llama_kv_tier_cutover_params cp{};
    cp.target_hot_units = 64;
    cp.stage_units      = 0;
    cp.sink_units       = 1;
    cp.protect          = 1;
    cp.n_sealed_records = used;

    // (a) need above the high-water, reserve forced to fail -> begin_cutover fails, Stage 1 intact, nothing allocated
    meta_test_buf a;
    CHECK(meta_test_buf_make(p, spec, n_records, stride, used, 303, a));
    if (!a.buf) return;
    llama_kv_tier_stats st{};
    CHECK(p.get_stats(a.buf, &st));
    CHECK(st.mapped_groups < need);
    cp.meta_records = need;
    test_setenv("GGML_KV_TIER_TEST_FAIL_META", "1");
    CHECK(!p.begin(a.buf, &cp));
    test_setenv("GGML_KV_TIER_TEST_FAIL_META", "");
    CHECK(p.get_stats(a.buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    CHECK(!st.use_device_map);
    CHECK(st.meta_vram_bytes == 0);
    {
        std::vector<uint8_t> chk(a.ref.size());
        ggml_backend_tensor_get(a.t0, chk.data(), 0, chk.size());
        CHECK(std::memcmp(chk.data(), a.ref.data(), a.ref.size()) == 0);
    }
    // (b) the same cutover without the failure covers the need: 512 records, 256 more than a cutover whose need
    //     is only the high-water (buffer b, otherwise identical)
    CHECK(p.begin(a.buf, &cp));
    llama_kv_tier_stats st_a{};
    CHECK(p.get_stats(a.buf, &st_a));
    CHECK(st_a.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    meta_test_buf b;
    CHECK(meta_test_buf_make(p, spec, n_records, stride, used, 304, b));
    if (b.buf) {
        llama_kv_tier_cutover_params cpb = cp;
        cpb.meta_records = used;
        CHECK(p.begin(b.buf, &cpb));
        llama_kv_tier_stats st_b{};
        CHECK(p.get_stats(b.buf, &st_b));
        CHECK(st_a.meta_vram_bytes - st_b.meta_vram_bytes == b512 - b256);
    }
    meta_test_buf_free(b);
    meta_test_buf_free(a);

    // (c) runtime level: evaluate() cuts over (explicit hot ceiling below the need), then a later batch whose
    //     metadata growth fails is refused
    meta_test_buf c;
    CHECK(meta_test_buf_make(p, spec, n_records, stride, used, 305, c));
    if (!c.buf) return;
    {
        llama_kv_tier_runtime rt;
        CHECK(rt.attach(p.dev, c.buf, spec, /*n_layers=*/1u, n_records, /*initial_groups=*/used));
        // ceiling 64 records (8,192 cells), plenty of host RAM and VRAM so only the ceiling decides
        rt.set_test_overrides(/*ceiling_cells=*/64 * int64_t(spec.record_cells), /*floor_cells=*/4096,
                /*host_avail=*/int64_t(32) << 30, /*ceiling_explicit=*/true, /*free_vram=*/int64_t(8) << 30);
        const int64_t kv_cells = int64_t(n_records) * spec.record_cells;
        const uint32_t g1 = 100; // above the ceiling -> cutover, metadata 256 records
        CHECK(rt.evaluate(kv_cells, int64_t(g1) * spec.record_cells, used, g1, 1, 0, 0, 0, nullptr));
        CHECK(p.get_stats(c.buf, &st));
        CHECK(st.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        const size_t meta_before = st.meta_vram_bytes;
        // a batch needing 300 records needs a growth 256 -> 512; forced to fail -> evaluate() refuses it
        test_setenv("GGML_KV_TIER_TEST_FAIL_META", "1");
        CHECK(!rt.evaluate(kv_cells, int64_t(need) * spec.record_cells, g1, need, 1, 0, 0, 0, nullptr));
        test_setenv("GGML_KV_TIER_TEST_FAIL_META", "");
        CHECK(p.get_stats(c.buf, &st));
        CHECK(st.meta_vram_bytes == meta_before);
        // without the failure the same batch is accepted and the metadata covers it
        CHECK(rt.evaluate(kv_cells, int64_t(need) * spec.record_cells, g1, need, 1, 0, 0, 0, nullptr));
        CHECK(p.get_stats(c.buf, &st));
        CHECK(st.meta_vram_bytes == meta_before - b256 + b512);
    }
    meta_test_buf_free(c);
}

// Emergency (release_first) cutover: every written record must be byte-exact after Stage 3, after a rollback, while
// parked and after the resume. 512 mapped records of 140,288 bytes take 35 pages, which would hold 523: more than the
// 512 the per-record metadata covers (an overrun there aborts on the assert in step_cutover).
static void test_cuda_release_first_cutover(const cuda_tier_procs & p) {
    printf("[EMERG] release_first cutover: Stage 3, rollback, park + resume; strips and in-place\n");
    const uint32_t n_records = 1024;
    const uint32_t used      = 512;
    const uint32_t heads     = 4;
    const size_t   stride    = 140288;
    const llama_kv_tier_spec specs[2] = {
        llama_kv_tier_spec_lsa_strip(heads, stride), // SJ-KVaRN strips (repacked)
        llama_kv_tier_spec_lsa_page(heads, stride),  // in-place
    };
    const char * scen_name[3] = { "stage3", "rollback", "park+resume" };

    for (int ci = 0; ci < 2; ++ci) {
        for (int sc = 0; sc < 3; ++sc) {
            meta_test_buf m;
            const bool made = meta_test_buf_make(p, specs[ci], n_records, stride, used, 700 + ci * 3 + sc, m);
            CHECK(made);
            if (!made) { meta_test_buf_free(m); continue; }
            llama_kv_tier_stats st{};
            CHECK(p.get_stats(m.buf, &st));
            CHECK(st.mapped_groups == used);

            std::vector<uint8_t> chk(m.ref.size());
            const auto same = [&]() {
                ggml_backend_tensor_get(m.t0, chk.data(), 0, chk.size());
                return std::memcmp(chk.data(), m.ref.data(), m.ref.size()) == 0;
            };

            llama_kv_tier_cutover_params cp{};
            cp.target_hot_units = 64;
            cp.stage_units      = 16;
            cp.sink_units       = 1;
            cp.protect          = 1;
            cp.n_sealed_records = used;
            cp.meta_records     = used;
            cp.release_first    = true;

            if (sc > 0) {
                test_setenv("GGML_KV_TIER_TEST_FAIL_CUTOVER", sc == 1 ? "1" : "2");
                CHECK(!p.begin(m.buf, &cp));
                test_unsetenv("GGML_KV_TIER_TEST_FAIL_CUTOVER");
                CHECK(p.get_stats(m.buf, &st));
                CHECK(st.parked == (sc == 2));
                CHECK(st.stage == (sc == 1 ? LLAMA_KV_TIER_STAGE1_FULL_VRAM : LLAMA_KV_TIER_STAGE2_CUTOVER));
                CHECK(same());
            }
            if (sc == 2) {
                // host-only writes while parked: no card page may be touched
                std::vector<uint8_t> mod(stride, 0x5C);
                ggml_backend_tensor_set(m.t0, mod.data(), 100 * stride, stride);
                std::memcpy(m.ref.data() + 100 * stride, mod.data(), stride);
                ggml_backend_tensor_memset(m.t0, 0xA5, 200 * stride + 7, 1000);
                std::memset(m.ref.data() + 200 * stride + 7, 0xA5, 1000);
                CHECK(same());
            }
            if (sc != 1) {
                if (sc == 0) {
                    CHECK(p.begin(m.buf, &cp));
                }
                int steps = 0;
                bool done = false;
                while (!done && steps++ < 64) {
                    done = p.step(m.buf, SIZE_MAX, used, true, nullptr); // resumes a parked buffer
                }
                CHECK(done);
                CHECK(p.get_stats(m.buf, &st));
                CHECK(!st.parked);
                CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
                CHECK(same());
            }
            printf("    %s %s checked\n", ci == 0 ? "strips" : "in-place", scen_name[sc]);
            meta_test_buf_free(m);
        }
    }
}

// The bytes of one unit as the card holds it, cut from the host records (layouts as kv_tier_extract_unit_host).
static std::vector<uint8_t> emerg_unit_bytes(const llama_kv_tier_spec & s, const std::vector<uint8_t> & ref, int unit) {
    const int    upr  = int(s.record_cells / s.unit_cells);
    const int    sub  = unit % upr;
    const size_t head = s.record_stride / s.heads_local;
    std::vector<uint8_t> out(size_t(s.heads_local) * s.unit_head_bytes);
    for (uint32_t h = 0; h < s.heads_local; ++h) {
        const uint8_t * src = ref.data() + size_t(unit / upr) * s.record_stride + size_t(h) * head;
        uint8_t * d = out.data() + size_t(h) * s.unit_head_bytes;
        if (s.unit_cells == 4) { // QSA page
            for (int i = 0; i < 1024; ++i) {
                const bool is_v  = i >= 512;
                const int  j     = i % 512;
                const int  token = sub * 4 + j / 128;
                const int  dim   = 2 * (j % 128);
                const uint32_t b0 = ggml_sj_kvarn::code_bit(token, dim,     is_v, 256, 128, 4);
                const uint32_t b1 = ggml_sj_kvarn::code_bit(token, dim + 1, is_v, 256, 128, 4);
                const auto * payload = reinterpret_cast<const uint32_t *>(src + (is_v ? 16384 : 0));
                d[i] = uint8_t(((payload[b0 / 32] >> (b0 % 32)) & 15) | (((payload[b1 / 32] >> (b1 % 32)) & 15) << 4));
            }
            for (int i = 0; i < 12; ++i) {
                const int off = i < 4 ? 33792 : i < 8 ? 34560 : 34816;
                std::memcpy(d + 1024 + 2 * i, src + off + 2 * (sub * 4 + i % 4), 2);
            }
        } else if (s.unit_cells == 16) { // LSA strip
            std::memcpy(d,               src + sub * 2048,         2048);
            std::memcpy(d + 2048,        src + 16384 + sub * 2048, 2048);
            std::memcpy(d + 4096,        src + 33792 + sub * 32,   32);
            std::memcpy(d + 4096 + 32,   src + 34560 + sub * 32,   32);
            std::memcpy(d + 4096 + 64,   src + 34816 + sub * 32,   32);
        } else { // page: the unit is the record
            std::memcpy(d, src, head);
        }
    }
    return out;
}

// The emergency move through evaluate(), for the caches that keep the early cutover and for a compute buffer that cannot
// grow. "src" below is src/llama-kv-tier.cpp; each case names what it fails without.
static void test_cuda_emergency_move(const cuda_tier_procs & p) {
    printf("[EMERG] emergency move: LSA, hot ceiling, LATE_CUTOVER=0, compute buffer\n");
    const uint32_t n_records = 1024;
    const uint32_t used      = 512;
    const uint32_t need      = 600; // more than the pages of `used` records hold
    const uint32_t heads     = 4;
    const size_t   stride    = 140288;
    const llama_kv_tier_spec specs[3] = {
        llama_kv_tier_spec_lsa_strip(heads, stride),
        llama_kv_tier_spec_lsa_page(heads, stride),
        llama_kv_tier_spec_qsa(heads, stride),
    };
    enum { LSA, CEILING, LATE_OFF, COMPUTE, COMPUTE_UNFIT, COMPUTE_TIGHT, COMPUTE_STAGE2, CEILING_INSIDE, N_CASES };
    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(p.dev, &dev_free, &dev_total);
    const auto &  cfg     = llama_kv_tier_cfg();
    const int64_t reserve = std::max<int64_t>(cfg.reserve_mib << 20,
            llama_kv_tier_hard_reserve(int64_t(dev_total), cfg.headless));

    for (int ci = 0; ci < 3; ++ci) {
        for (int k = 0; k < N_CASES; ++k) {
            meta_test_buf m;
            const bool made = meta_test_buf_make(p, specs[ci], n_records, stride, used, 900 + ci * N_CASES + k, m);
            CHECK(made);
            if (!made) { meta_test_buf_free(m); continue; }
            {
                llama_kv_tier_runtime rt;
                CHECK(rt.attach(p.dev, m.buf, specs[ci], /*n_layers=*/1u, n_records, /*initial_groups=*/used,
                        0, false, 4096, /*lsa_active=*/k == LSA));
                const int64_t rc = specs[ci].record_cells;
                // free 0: no planned move fits and no growth either. COMPUTE: the controller sees plenty of memory.
                // COMPUTE_TIGHT, COMPUTE_STAGE2: free between the reserve and the reserve + hysteresis, where step() plans
                // a move of its own. CEILING_INSIDE: a floor above the mapped pages, so no move can be planned, and
                // little headroom; the growth stays inside the ceiling and fits.
                const bool    tight   = k == COMPUTE_TIGHT || k == COMPUTE_STAGE2;
                const bool    inside  = k == CEILING_INSIDE;
                const bool    compute = k == COMPUTE || k == COMPUTE_UNFIT || tight;
                const int64_t ceiling = k == CEILING ? 700 * rc : inside ? 1000 * rc : k == COMPUTE_UNFIT ? 1024 : 0;
                const auto set_free = [&](int64_t free_vram) {
                    rt.set_test_overrides(ceiling, inside ? 960 * rc : 4096, /*host_avail=*/int64_t(48) << 30,
                            /*ceiling_explicit=*/true, free_vram);
                };
                rt.set_test_late_cutover(k == LATE_OFF || tight || inside ? 0 : 1);
                const auto eval = [&](uint32_t g) {
                    return rt.evaluate(int64_t(n_records) * rc, int64_t(g) * rc, used, g, 1, 4096, 0, 0, nullptr);
                };
                llama_kv_tier_stats st{};
                if (tight || inside) {
                    // The trigger is scaled to the lowest free memory seen before the cache first grows (what is loaded after
                    // it: kv_tier_reconcile_post_load_baseline). Grow once with plenty free, so that the low value below is
                    // a loss of memory and not this card's normal state.
                    set_free(int64_t(16) << 30);
                    CHECK(eval(used + 1));
                    CHECK(p.get_stats(m.buf, &st));
                    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
                }
                set_free(tight  ? reserve + (int64_t(200) << 20)
                       : inside ? reserve + (int64_t(18) << 20)
                       : compute ? int64_t(16) << 30 : 0);
                // a shortage alone moves nothing (src: `dec.budget_infeasible && growth_fails`)
                if (k == COMPUTE_STAGE2) {
                    // the planned move starts and is left in Stage 2
                    CHECK(eval(used));
                    CHECK(p.get_stats(m.buf, &st));
                    CHECK(st.stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
                } else if (k != COMPUTE_UNFIT && k != COMPUTE_TIGHT) {
                    CHECK(eval(used));
                    CHECK(p.get_stats(m.buf, &st));
                    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
                }
                if (inside) {
                    // src: `!kv_tier_exceeds_explicit_ceiling` -> try_stage1_grow_capped (before: error)
                    CHECK(eval(need));
                } else if (compute) {
                    // src: `forced ||`; COMPUTE_UNFIT: `!ceiling_unfit`; COMPUTE_TIGHT: the planned move is dropped;
                    // COMPUTE_STAGE2: `dec.urgent_evac || forced`
                    rt.set_emergency_move(true);
                    (void) eval(used);
                    rt.set_emergency_move(false);
                } else {
                    // src: llama_kv_tier_emergency_should_cutover called without late_cutover_on(e) (before: error)
                    CHECK(eval(need));
                }
                CHECK(p.get_stats(m.buf, &st));
                const bool stays = k == COMPUTE_UNFIT || inside;
                CHECK(st.stage == (stays ? LLAMA_KV_TIER_STAGE1_FULL_VRAM : LLAMA_KV_TIER_STAGE3_HYBRID) ||
                        (!compute && st.stage == LLAMA_KV_TIER_STAGE2_CUTOVER));
                CHECK(rt.stage1_count() == (stays ? 1u : 0u));
                if (inside) {
                    CHECK(st.mapped_groups >= need);
                }
                if (k == COMPUTE || k == COMPUTE_TIGHT) {
                    // the floor path: most pages come back (a planned move with this much free keeps them)
                    CHECK(st.vmm_mapped < size_t(used) * stride / 2);
                }
                if (st.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
                    // what the card reads through the device table
                    const int upr = int(specs[ci].record_cells / specs[ci].unit_cells);
                    for (const int32_t u : { 0, 100 * upr + 1 % upr, 300 * upr, int(used) * upr - 1 }) {
                        const std::vector<uint8_t> want = emerg_unit_bytes(specs[ci], m.ref, u);
                        std::vector<uint8_t> got(want.size());
                        int32_t tbl = -1;
                        CHECK(p.test_resolve(m.buf, m.t0, &u, nullptr, 1, &tbl, got.data(), got.size()));
                        CHECK(tbl != -1); // -1 = served from the host copy
                        CHECK(got == want);
                    }
                }
                std::vector<uint8_t> chk(m.ref.size());
                ggml_backend_tensor_get(m.t0, chk.data(), 0, chk.size());
                CHECK(std::memcmp(chk.data(), m.ref.data(), m.ref.size()) == 0);
                printf("    spec %d case %d checked\n", ci, k);
            }
            meta_test_buf_free(m);
        }
    }
}

static void test_cuda_inplace_3stage_lifecycle(const cuda_tier_procs & p) {
    printf("[B1] CUDA VMM 3-stage lifecycle (128-cell LSA low-bit in-place, tail cuMemUnmap, 1 gen bump)\n");
    // 2 layers, 32 records/layer, 4 heads, 64 KiB/head => 256 KiB/record => 8 MiB/layer (4 VMM pages/layer)
    const uint32_t n_layers  = 2;
    const uint32_t n_records = 32;
    const uint32_t heads     = 4;
    const size_t   stride    = 256 * 1024;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_page(heads, stride);

    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    if (!buft) return;

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    ggml_tensor * t0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * stride));
    ggml_tensor * t1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * stride));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);
    if (!buf) { ggml_free(ctx); return; }

    // 1. Verify Stage 1 invariants: 0 pinned RAM, 0 metadata VRAM, raw body->data pointer (low 2 bits == 0)
    llama_kv_tier_stats st{};
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    CHECK(st.pinned_host_bytes == 0);
    CHECK(st.meta_vram_bytes == 0);
    CHECK(!st.use_device_map);
    CHECK(st.n_layers == n_layers);
    const char * bp0_s1 = p.body_ptr(t0);
    CHECK(bp0_s1 == static_cast<const char *>(t0->data));
    CHECK((reinterpret_cast<uintptr_t>(bp0_s1) & 3u) == 0u);
    const size_t mapped_s1 = st.vmm_mapped;
    CHECK(mapped_s1 >= 16 * size_t(MiB));

    // Populate deterministic bytes into both layers in Stage 1
    std::vector<uint8_t> ref0(n_records * stride), ref1(n_records * stride);
    fill_deterministic(ref0, 101);
    fill_deterministic(ref1, 202);
    ggml_backend_tensor_set(t0, ref0.data(), 0, ref0.size());
    ggml_backend_tensor_set(t1, ref1.data(), 0, ref1.size());

    std::vector<uint8_t> chk(n_records * stride);
    ggml_backend_tensor_get(t0, chk.data(), 0, chk.size());
    CHECK(std::memcmp(chk.data(), ref0.data(), ref0.size()) == 0);

    // Simulate a captured CUDA graph token across Stage 1 -> Stage 2 -> Stage 3
    int fake_graph = 0, fake_exec = 0;
    CHECK(p.graph_matches(&fake_graph, nullptr, true));       // warmup registers Stage 1 gen
    CHECK(p.graph_matches(&fake_graph, &fake_exec, false));   // steady Stage 1 replay matches

    // 2. Begin Stage 2 cutover: keep 8 hot records/layer (= 2 MiB = 1 VMM page/layer; unmaps 3 tail pages/layer!)
    const uint64_t gen_before = p.generation();
    llama_kv_tier_cutover_params cp{};
    cp.target_hot_units = 8;
    cp.stage_units      = 4;
    cp.sink_units       = 1;
    cp.protect          = 1;
    cp.n_sealed_records = n_records;
    cp.admit_2hit       = true;
    cp.imp_lookahead    = 4;

    CHECK(p.begin(buf, &cp));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
    CHECK(st.pinned_host_bytes >= 2 * n_records * stride);
    CHECK(st.use_device_map);
    const uint64_t gen_after_s2 = p.generation();
    CHECK(gen_after_s2 == gen_before + 1); // Exactly ONE bump!
    // Graph recapture check: UID fast-path misses ONCE, update_required returns mismatch ONCE & updates stamp,
    // then subsequent replays match with ZERO extra recaptures!
    CHECK(!p.graph_matches(&fake_graph, &fake_exec, false));
    CHECK(!p.graph_matches(&fake_graph, &fake_exec, true));
    CHECK(p.graph_matches(&fake_graph, &fake_exec, false));
    const char * bp0_s2 = p.body_ptr(t0);
    CHECK((reinterpret_cast<uintptr_t>(bp0_s2) & 3u) == 2u); // Tag 2 device_map!

    // 3. Step incremental D2H evacuation in 2 MiB quanta; verify mid-Stage-2 set_tensor is NOT clobbered
    //    by stale VMM evacuation, mid-Stage-2 get_tensor parity holds, and tail VMM pages unmap!
    int steps = 0;
    bool done = false;
    while (!done && steps < 64) {
        if (steps == 1) {
            // Overwrite record 3 (still queued in Stage 2!) mid-cutover: must NOT be clobbered by stale VMM!
            std::vector<uint8_t> mid_mod(stride, 0x5C);
            ggml_backend_tensor_set(t0, mid_mod.data(), 3 * stride, stride);
            std::memcpy(ref0.data() + 3 * stride, mid_mod.data(), stride);
        }
        done = p.step(buf, 2 * size_t(MiB), n_records, false, nullptr);
        steps++;
        if (steps == 2) {
            // Mid-Stage-2 data integrity check
            ggml_backend_tensor_get(t0, chk.data(), 0, chk.size());
            CHECK(std::memcmp(chk.data(), ref0.data(), ref0.size()) == 0);
        }
    }
    CHECK(done);
    CHECK(steps > 1); // Confirmed incremental multi-step evacuation!
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
    CHECK(p.generation() == gen_after_s2); // ZERO second graph-generation bump at Stage 2 -> Stage 3!
    CHECK(p.graph_matches(&fake_graph, &fake_exec, false)); // Zero recapture at Stage 2 -> Stage 3!
    CHECK(st.vmm_mapped < mapped_s1);      // Tail 2 MiB VMM pages were unmapped via cuMemUnmap!
    CHECK(st.vmm_mapped == 4 * size_t(MiB)); // 2 layers * 1 head page (2 MiB) = 4 MiB mapped!
    printf("    Stage 1 mapped=%.1f MiB -> Stage 3 mapped=%.1f MiB (%d incremental steps, gen bumps=%llu, chunked_pin=%d)\n",
            double(mapped_s1) / double(MiB), double(st.vmm_mapped) / double(MiB),
            steps, (unsigned long long)(p.generation() - gen_before), st.chunked_pin ? 1 : 0);

    // Verify 100% byte-exact integrity across ALL records (both hot and evicted tail!) in Stage 3
    ggml_backend_tensor_get(t0, chk.data(), 0, chk.size());
    CHECK(std::memcmp(chk.data(), ref0.data(), ref0.size()) == 0);
    ggml_backend_tensor_get(t1, chk.data(), 0, chk.size());
    CHECK(std::memcmp(chk.data(), ref1.data(), ref1.size()) == 0);

    // Verify Stage 3 set_tensor + GPU resolve reads exact updated bytes from both hot slot and shared stage
    std::vector<uint8_t> mod_rec(stride, 0xA5);
    ggml_backend_tensor_set(t0, mod_rec.data(), 20 * stride, stride);
    std::memcpy(ref0.data() + 20 * stride, mod_rec.data(), stride);
    {
        const int32_t ids[2] = { 0, 20 }; // 0 = hot sink, 20 = 1-off cold miss -> goes to shared stage!
        int32_t tbl[2] = { 0, 0 };
        std::vector<uint8_t> out_bytes(2 * stride);
        CHECK(p.test_resolve(buf, t0, ids, nullptr, 2, tbl, out_bytes.data(), stride));
        CHECK(tbl[0] >= 0);    // hot in VRAM
        CHECK(tbl[1] <= -3);   // routed to shared staging buffer by 2-hit filter!
        CHECK(std::memcmp(out_bytes.data(),          ref0.data(),             stride) == 0);
        CHECK(std::memcmp(out_bytes.data() + stride, ref0.data() + 20*stride, stride) == 0);
    }

    // 4. Verify Stage 3 -> Stage 1 clean reset on clear(): 0 pinned RAM, raw pointer restored!
    ggml_backend_buffer_clear(buf, 0);
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    CHECK(st.pinned_host_bytes == 0);
    CHECK(st.meta_vram_bytes == 0);
    CHECK(!st.use_device_map);
    CHECK(p.body_ptr(t0) == static_cast<const char *>(t0->data));
    CHECK((reinterpret_cast<uintptr_t>(p.body_ptr(t0)) & 3u) == 0u);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_cuda_repacked_codecs_and_stage(const cuda_tier_procs & p) {
    printf("[B2] CUDA VMM 3-stage for repacked codecs (LSA 16-cell 4/4 strip, QSA 4-cell page, plain 16-cell)\n");
    // Scalar 4/4 record size per head: 128*256 + 2*(3*256 + 3*128) = 35,072 bytes
    const uint32_t heads = 2;
    const size_t   scalar44_stride = size_t(heads) * (128 * 256 + 2 * (3 * 256 + 3 * 128));
    const size_t   plain_stride    = size_t(heads) * 8 * 4096; // 8 units * 4096 B/head = 64 KiB/record

    const llama_kv_tier_spec specs[3] = {
        llama_kv_tier_spec_lsa_strip(heads, scalar44_stride),
        llama_kv_tier_spec_qsa(heads, scalar44_stride),
        llama_kv_tier_spec_plain(heads, plain_stride, 16),
    };
    const char * names[3] = { "LSA-16cell-strip", "QSA-4cell-page", "Plain-16cell-block" };

    for (int ci = 0; ci < 3; ++ci) {
        const auto & spec = specs[ci];
        const uint32_t n_records = 96; // > 6 MiB so tail VMM pages definitely unmap
        ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
        CHECK(buft != nullptr);
        if (!buft) continue;

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * spec.record_stride));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        CHECK(buf != nullptr);
        if (!buf) { ggml_free(ctx); continue; }

        std::vector<uint8_t> ref(n_records * spec.record_stride);
        fill_deterministic(ref, 500u + uint32_t(ci));
        ggml_backend_tensor_set(t, ref.data(), 0, ref.size());

        llama_kv_tier_stats st{};
        CHECK(p.get_stats(buf, &st));
        const size_t mapped_s1 = st.vmm_mapped;
        const uint64_t gen0 = p.generation();

        llama_kv_tier_cutover_params cp{};
        cp.target_hot_units = 32; // small hot pool (< 2 MiB -> 1 head page mapped!)
        cp.stage_units      = 16;
        cp.sink_units       = 2;
        cp.protect          = 1;
        cp.n_sealed_records = n_records;
        cp.admit_2hit       = false;
        cp.imp_lookahead    = 4;

        CHECK(p.begin(buf, &cp));
        CHECK(p.generation() == gen0); // R4-M7: Repacked Stage 2 bypasses CUDA graphs (0 gen bump until Stage 3)!
        int steps = 0;
        bool done = false;
        while (!done && steps < 128) {
            done = p.step(buf, 2 * size_t(MiB), n_records, false, nullptr);
            steps++;
        }
        CHECK(done);
        CHECK(p.get_stats(buf, &st));
        CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
        CHECK(p.generation() == gen0 + 1); // R4-M7: Single graph-generation bump across repacked Stage 1 -> 2 -> 3!
        CHECK(st.vmm_mapped < mapped_s1);
        CHECK((reinterpret_cast<uintptr_t>(p.body_ptr(t)) & 3u) == spec.ptr_tag);

        // Exact full-tensor parity after cutover
        std::vector<uint8_t> chk(ref.size());
        ggml_backend_tensor_get(t, chk.data(), 0, chk.size());
        CHECK(std::memcmp(chk.data(), ref.data(), ref.size()) == 0);

        // Resolve units into hot slots AND verify byte-for-byte copy for ALL 3 repacked codecs!
        const int32_t ids[4] = { 0, 5, 40, 80 };
        int32_t tbl[4] = { -1, -1, -1, -1 };
        const size_t ub = size_t(spec.heads_local) * spec.unit_head_bytes;
        std::vector<uint8_t> out_u(4 * ub);
        CHECK(p.test_resolve(buf, t, ids, nullptr, 4, tbl, out_u.data(), ub));
        for (int k = 0; k < 4; ++k) {
            CHECK(tbl[k] >= 0);
        }
        const uint32_t upr = spec.record_cells / spec.unit_cells;
        for (int k = 0; k < 4; ++k) {
            const uint32_t rec = uint32_t(ids[k]) / upr;
            const uint32_t sub = uint32_t(ids[k]) % upr;
            for (uint32_t h = 0; h < spec.heads_local; ++h) {
                const uint8_t * hsrc = ref.data() + rec * spec.record_stride +
                                       h * (spec.record_stride / spec.heads_local);
                const uint8_t * got  = out_u.data() + k * ub + h * spec.unit_head_bytes;
                if (ci == 0) {
                    // LSA 16-cell scalar 4/4 strip: K strip (2048), V strip (2048), k_tok (32), v_scale (32), v_zero (32)
                    constexpr size_t STRIP = 2048;
                    constexpr size_t v_payload = 128 * 128; // 16384
                    constexpr size_t k_tok     = v_payload + 16384 + 4 * 256;
                    constexpr size_t v_scale   = k_tok + 2 * 128 + 2 * 256;
                    constexpr size_t v_zero    = v_scale + 2 * 128;
                    CHECK(std::memcmp(got,              hsrc + sub * STRIP,               STRIP) == 0);
                    CHECK(std::memcmp(got + STRIP,      hsrc + v_payload + sub * STRIP,   STRIP) == 0);
                    CHECK(std::memcmp(got + 2 * STRIP,  hsrc + k_tok + sub * 32,          32) == 0);
                    CHECK(std::memcmp(got + 2*STRIP+32, hsrc + v_scale + sub * 32,        32) == 0);
                    CHECK(std::memcmp(got + 2*STRIP+64, hsrc + v_zero + sub * 32,         32) == 0);
                } else if (ci == 1) {
                    // QSA 4-cell scalar 4/4 page: exact nibble-repack (1024 B) + k_tok/v_scale/v_zero (24 B)
                    std::vector<uint8_t> exp(1048, 0);
                    const int first = int(sub) * 4;
                    for (int i = 0; i < 1024; ++i) {
                        const bool is_v  = i >= 512;
                        const int  j     = i % 512;
                        const int  token = first + j / 128;
                        const int  d     = 2 * (j % 128);
                        const uint32_t b0 = ggml_sj_kvarn::code_bit(token, d,     is_v, 256, 128, 4);
                        const uint32_t b1 = ggml_sj_kvarn::code_bit(token, d + 1, is_v, 256, 128, 4);
                        const uint32_t * pay = reinterpret_cast<const uint32_t *>(hsrc + (is_v ? 16384 : 0));
                        exp[i] = uint8_t(((pay[b0 / 32] >> (b0 % 32)) & 15u) |
                                        (((pay[b1 / 32] >> (b1 % 32)) & 15u) << 4));
                    }
                    for (int i = 0; i < 12; ++i) {
                        const size_t off = i < 4 ? 33792 : i < 8 ? 34560 : 34816;
                        reinterpret_cast<uint16_t *>(exp.data() + 1024)[i] =
                                reinterpret_cast<const uint16_t *>(hsrc + off)[first + i % 4];
                    }
                    CHECK(std::memcmp(got, exp.data(), 1048) == 0);
                } else {
                    const uint8_t * exp = hsrc + sub * spec.unit_head_bytes;
                    CHECK(std::memcmp(exp, got, spec.unit_head_bytes) == 0);
                }
            }
        }
        printf("    %-18s: mapped %.1f -> %.1f MiB, tag=%u, gen_bumps=%llu PASS\n",
                names[ci], double(mapped_s1) / double(MiB), double(st.vmm_mapped) / double(MiB),
                unsigned(spec.ptr_tag), (unsigned long long)(p.generation() - gen0));

        ggml_backend_buffer_clear(buf, 0);
        CHECK(p.get_stats(buf, &st));
        CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && st.pinned_host_bytes == 0);

        // Partial Stage 1 VMM cutover check: shrink Stage 1 to 24 mapped groups (out of 96), begin Stage 2
        // with n_sealed_records = 16 (< 24), step non-urgently while extending sealed records 16 -> 20,
        // exercise mid-Stage-2 get_tensor/set_tensor across mapped & unmapped regions, and verify VMM
        // NEVER expands to map untouched tail pages >= 24!
        CHECK(p.map_groups(buf, 24, nullptr));
        CHECK(p.get_stats(buf, &st));
        const size_t mapped_partial = st.vmm_mapped;
        CHECK(mapped_partial < mapped_s1);
        CHECK(st.mapped_groups == 24);
        ggml_backend_tensor_set(t, ref.data(), 0, 20 * spec.record_stride);
        llama_kv_tier_cutover_params cp_part = cp;
        cp_part.n_sealed_records = 16;
        CHECK(p.begin(buf, &cp_part));
        CHECK(p.get_stats(buf, &st));
        CHECK(st.stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(st.vmm_mapped <= mapped_partial); // NEVER maps untouched tail VMM pages >= 24!
        // Non-urgent step extending n_sealed_records from 16 -> 20 (inside mapped Stage 1 window [0, 24))
        CHECK(!p.step(buf, 4 * spec.record_stride, 20, false, nullptr));
        std::vector<uint8_t> mid_chk(24 * spec.record_stride);
        ggml_backend_tensor_get(t, mid_chk.data(), 0, mid_chk.size());
        CHECK(std::memcmp(mid_chk.data(), ref.data(), 20 * spec.record_stride) == 0);
        // Writing to an unmapped tail record >= 24 mid-Stage-2 must write to host_cpu safely without VMM fault
        std::vector<uint8_t> tail_mod(spec.record_stride, 0x3E);
        ggml_backend_tensor_set(t, tail_mod.data(), 40 * spec.record_stride, spec.record_stride);
        CHECK(p.step(buf, 64 * size_t(MiB), 20, true, nullptr));
        CHECK(p.get_stats(buf, &st));
        CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
        std::vector<uint8_t> tail_chk(spec.record_stride);
        ggml_backend_tensor_get(t, tail_chk.data(), 40 * spec.record_stride, spec.record_stride);
        CHECK(std::memcmp(tail_chk.data(), tail_mod.data(), spec.record_stride) == 0);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void test_cuda_importance_clock_2hit_and_protect(const cuda_tier_procs & p) {
    printf("[B3] CUDA Enhanced CLOCK: imp16 K=4 importance eviction, 2-hit admission -> stage, sink & multi-user protect\n");
    const uint32_t n_records = 16;
    const uint32_t heads     = 2;
    const size_t   stride    = 128 * 1024;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_page(heads, stride);

    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    if (!buft) return;

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * stride));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);
    if (!buf) { ggml_free(ctx); return; }

    std::vector<uint8_t> ref(n_records * stride);
    fill_deterministic(ref, 999);
    ggml_backend_tensor_set(t, ref.data(), 0, ref.size());

    // 4 hot slots, sink_units = 1 (unit 0 protected), 2-hit admission ON, K = 4 lookahead, shared stage = 4
    llama_kv_tier_cutover_params cp{};
    cp.target_hot_units = 4;
    cp.stage_units      = 4;
    cp.sink_units       = 1;
    cp.protect          = 1;
    cp.n_sealed_records = n_records;
    cp.admit_2hit       = true;
    cp.imp_lookahead    = 4;

    CHECK(p.begin(buf, &cp));
    CHECK(p.step(buf, 64 * size_t(MiB), n_records, true, nullptr));

    // Step 1: Touch units 0..3 with distinct importance scores (unit 0=sink, unit 1=high, unit 2=VERY LOW, unit 3=high)
    {
        const int32_t ids[4] = { 0, 1, 2, 3 };
        const float   sc[4]  = { 10.0f, 30.0f, -30.0f, 25.0f };
        int32_t tbl[4] = {};
        // Touch 4 times so EMA imp16 converges sharply (high ~65K vs low ~1)
        for (int r = 0; r < 4; ++r) {
            CHECK(p.test_resolve(buf, t, ids, sc, 4, tbl, nullptr, 0));
        }
        for (int i = 0; i < 4; ++i) CHECK(tbl[i] >= 0);
    }

    // Step 2: 1-off cold miss (unit 7) -> 2-hit filter MUST route to shared staging (<= -3), NOT evict 0..3!
    {
        const int32_t ids[1] = { 7 };
        const float   sc[1]  = { 15.0f };
        int32_t tbl[1] = {};
        std::vector<uint8_t> out_u(stride);
        CHECK(p.test_resolve(buf, t, ids, sc, 1, tbl, out_u.data(), stride));
        CHECK(tbl[0] <= -3); // staged, not admitted on first hit!
        CHECK(std::memcmp(out_u.data(), ref.data() + 7 * stride, stride) == 0);
    }

    // Step 3: 2nd consecutive hit on unit 7 -> promoted to hot slot; K=4 lookahead MUST evict lowest-imp16 unit 2!
    {
        const int32_t ids[1] = { 7 };
        const float   sc[1]  = { 15.0f };
        int32_t tbl[1] = {};
        std::vector<uint8_t> out_u(stride);
        CHECK(p.test_resolve(buf, t, ids, sc, 1, tbl, out_u.data(), stride));
        CHECK(tbl[0] >= 0); // promoted to hot slot!
        CHECK(std::memcmp(out_u.data(), ref.data() + 7 * stride, stride) == 0);

        // Probe units 0, 1, 3 -> all hits (>= 0)!
        const int32_t check_hot[3] = { 0, 1, 3 };
        int32_t htbl[3] = {};
        CHECK(p.test_resolve(buf, t, check_hot, nullptr, 3, htbl, nullptr, 0));
        CHECK(htbl[0] >= 0); // sink preserved
        CHECK(htbl[1] >= 0); // high-importance preserved
        CHECK(htbl[2] >= 0); // high-importance preserved

        // Probe unit 2 -> was evicted (not in VRAM), so 1-off probe routes to shared stage (<= -3)!
        const int32_t check_evicted[1] = { 2 };
        int32_t etbl[1] = {};
        CHECK(p.test_resolve(buf, t, check_evicted, nullptr, 1, etbl, nullptr, 0));
        CHECK(etbl[0] <= -3); // confirmed unit 2 was evicted!
    }

    // Step 4: Multi-user protect = 3 (4 active streams, 4 slots): stream A touches 0,1,3,7; stream B asks for 9 (twice):
    // Since all 4 slots are within protect window (epoch - stamp < 3), unit 9 MUST NOT evict stream A's slots -> routes to stage!
    CHECK(p.update_pol(buf, 3, false, 1));
    {
        const int32_t stream_a[4] = { 0, 1, 3, 7 };
        int32_t atbl[4] = {};
        CHECK(p.test_resolve(buf, t, stream_a, nullptr, 4, atbl, nullptr, 0));
        const int32_t stream_b[1] = { 9 };
        int32_t btbl[1] = {};
        CHECK(p.test_resolve(buf, t, stream_b, nullptr, 1, btbl, nullptr, 0));
        CHECK(btbl[0] <= -3); // protected slots not evicted -> routed cleanly to shared stage!
    }

    // Step 5: Verify sink_units >= slots clamping (no CLOCK deadlock!) AND host-fallback (-1) returns real bytes!
    CHECK(p.update_pol(buf, 1, false, 999)); // clamped to slots - 1 = 3
    {
        // Request 10 distinct units on 4 slots + 4 stage entries: 4 hot (>=0), 4 staged (<=-3), 2 host-fallback (-1)
        const int32_t burst[10] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        int32_t btbl[10] = {};
        std::vector<uint8_t> out_all(10 * stride, 0);
        CHECK(p.test_resolve(buf, t, burst, nullptr, 10, btbl, out_all.data(), stride));
        int n_hot = 0, n_stage = 0, n_host = 0;
        for (int i = 0; i < 10; ++i) {
            if (btbl[i] >= 0) n_hot++;
            else if (btbl[i] <= -3) n_stage++;
            else if (btbl[i] == -1) n_host++;
            // M4: Every unit — hot, staged, AND host-fallback (-1) — must match exact reference bytes!
            CHECK(std::memcmp(out_all.data() + size_t(i) * stride, ref.data() + size_t(burst[i]) * stride, stride) == 0);
        }
        CHECK(n_hot >= 1 && n_hot <= 4);
        CHECK(n_stage == 4);
        CHECK(n_host >= 2);

        // every unit twice in one resolve: a unit left on the host is one overflow, not two
        int32_t twice[20], ttbl[20] = {};
        for (int i = 0; i < 20; ++i) twice[i] = i % 10;
        llama_kv_tier_stats st0{}, st1{};
        CHECK(p.get_stats(buf, &st0));
        CHECK(p.test_resolve(buf, t, twice, nullptr, 20, ttbl, nullptr, 0));
        CHECK(p.get_stats(buf, &st1));
        const int left = int(std::count(ttbl, ttbl + 10, -1));
        CHECK(left > 0);
        CHECK(st1.stage_overflow - st0.stage_overflow == uint64_t(left));
        CHECK(st1.demand_misses - st0.demand_misses >= uint64_t(left));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_cuda_probation(const cuda_tier_procs & p) {
    printf("[B3b] CUDA probation: re-selected units come from VRAM, bit-exact, and a rewritten record is read again from the host master\n");
    const uint32_t n_records = 16;
    const uint32_t heads     = 2;
    const size_t   stride    = 128 * 1024;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_page(heads, stride);
    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    if (!buft) return;

    std::vector<uint8_t> ref(n_records * stride);
    fill_deterministic(ref, 4242);

    // while the attention kernels read records in host memory themselves (GGML_CUDA_AMP_SJ_TIER, the default) the tier keeps no such slots;
    // the same steps then have to read every unit from the host. Run with GGML_CUDA_AMP_SJ_TIER=0 for the slots.
    const char * tier  = getenv("GGML_CUDA_AMP_SJ_TIER");
    const bool   reads = !ggml_defaults_legacy() && (tier == nullptr || *tier == '\0' || atoi(tier) != 0);
    for (uint32_t asked : { 0u, 8u }) {
        const uint32_t slots = reads ? 0 : asked;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * stride));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        CHECK(buf != nullptr);
        if (!buf) { ggml_free(ctx); return; }
        ggml_backend_tensor_set(t, ref.data(), 0, ref.size());

        llama_kv_tier_cutover_params cp{};
        cp.target_hot_units = 4;
        cp.stage_units      = 4;
        cp.sink_units       = 1;
        cp.protect          = 1;
        cp.n_sealed_records = n_records;
        cp.admit_2hit       = true;
        cp.imp_lookahead    = 4;
        cp.probation_slots  = asked;
        CHECK(p.begin(buf, &cp));
        CHECK(p.step(buf, 64 * size_t(MiB), n_records, true, nullptr));

        std::vector<uint8_t> cur = ref, out(stride);
        llama_kv_tier_stats st0{}, st1{};
        auto pick = [&](int32_t unit) {
            int32_t tbl = 0;
            CHECK(p.get_stats(buf, &st0));
            CHECK(p.test_resolve(buf, t, &unit, nullptr, 1, &tbl, out.data(), stride));
            CHECK(p.get_stats(buf, &st1));
            CHECK(std::memcmp(out.data(), cur.data() + size_t(unit) * stride, stride) == 0);
            return tbl;
        };
        auto from_probation = [&]() {
            const uint64_t hits = st1.probation_hits - st0.probation_hits;
            CHECK(hits + st1.demand_misses - st0.demand_misses == 1);
            return hits == 1;
        };

        const int32_t hot[4] = { 0, 1, 2, 3 };
        CHECK(p.test_resolve(buf, t, hot, nullptr, 4, nullptr, nullptr, 0));
        CHECK(p.get_stats(buf, &st0));
        CHECK(st0.probation_slots == slots);
        CHECK((st0.probation_bytes > 0) == (slots > 0));
        CHECK(st0.protect == 1 && st0.admit_win == 2);

        // first touch of 7, 8, 9: staged from the host; 7 again outside the admission window: staged, now from probation
        for (int32_t u : { 7, 8, 9 }) {
            CHECK(pick(u) <= -3);
            CHECK(!from_probation());
        }
        CHECK(pick(7) <= -3);
        CHECK(from_probation() == (slots > 0));
        // the repeat takes a hot slot, and the unit that leaves it goes to probation
        const uint64_t prom = st1.probation_promotions;
        CHECK(pick(7) >= 0);
        CHECK(from_probation() == (slots > 0));
        CHECK(st1.probation_promotions - prom == (slots > 0 ? 1u : 0u));
        int32_t left[4] = {};
        for (int i = 1; i < 4; ++i) {
            llama_kv_tier_stats a{}, b{};
            CHECK(p.get_stats(buf, &a));
            CHECK(p.test_resolve(buf, t, hot + i, nullptr, 1, left + i, out.data(), stride));
            CHECK(p.get_stats(buf, &b));
            CHECK(std::memcmp(out.data(), cur.data() + size_t(i) * stride, stride) == 0);
            if (left[i] <= -3) {
                CHECK(b.probation_hits - a.probation_hits == (slots > 0 ? 1u : 0u));
            }
        }
        CHECK(std::count_if(left + 1, left + 4, [](int32_t e) { return e <= -3; }) == 1);

        // rewrite the record of unit 8: its saved bytes are stale and must not be used
        for (size_t i = 0; i < stride; ++i) { cur[8 * stride + i] ^= 0x5a; }
        ggml_backend_tensor_set(t, cur.data() + 8 * stride, 8 * stride, stride);
        CHECK(pick(8) <= -3);
        CHECK(!from_probation());
        CHECK(pick(9) <= -3);
        CHECK(from_probation() == (slots > 0));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void test_cuda_edge_cases_and_real_graph(const cuda_tier_procs & p) {
    printf("[B4] CUDA regression suite: B1 boot-only VMM, H1 rollback, H2 partial write, B4 Stage 2 reseal, B5 low-bit OOO restore, H3 real CUDA graph replay, H6 shrink_slots\n");

    // 1. B1 + H1 + H2 + B5 + H3 + H6 on 128-cell low-bit in-place buffer (2 layers, 32 records, 256 KiB/rec = 8 MiB/layer)
    {
        const uint32_t n_records = 32;
        const uint32_t heads     = 4;
        const size_t   stride    = 256 * 1024;
        const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_page(heads, stride);
        ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
        CHECK(buft != nullptr);
        if (!buft) return;

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
        ggml_tensor * t0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * stride));
        ggml_tensor * t1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * stride));

        // B1: Arm first_ranges to map ONLY 8 records (1 x 2 MiB page per layer = 4 MiB) instead of full 16 MiB!
        const size_t align = ggml_backend_buft_get_alignment(buft);
        const size_t off[2] = { 0, align * 4 }; // tensor 0 at 0, tensor 1 at 8 MiB
        const size_t len[2] = { 8 * stride, 8 * stride };
        p.first_ranges(off, len, 2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        p.first_ranges(nullptr, nullptr, -1);
        CHECK(buf != nullptr);
        if (!buf) { ggml_free(ctx); return; }

        llama_kv_tier_stats st{};
        CHECK(p.get_stats(buf, &st));
        CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(st.vmm_mapped == 4 * size_t(MiB)); // B1: Only boot pages mapped right at startup!
        CHECK(st.vmm_mapped < st.vmm_reserved);
        CHECK(st.mapped_groups == 8);
        CHECK(st.pinned_host_bytes == 0);

        // H5: Verify exact budget estimator reports non-zero growth delta & metadata
        llama_kv_tier_budget_est est{};
        CHECK(p.estimate_bytes(buf, 8, 4, 32, &est));
        CHECK(est.vmm_growth_delta_bytes == 12 * size_t(MiB)); // 6 extra 2 MiB pages across 2 layers!
        CHECK(est.fixed_meta_bytes > 0);
        CHECK(est.per_slot_meta_bytes > 0);

        // Grow to all 32 groups and fill deterministic data on BOTH layers
        CHECK(p.map_groups(buf, n_records, nullptr));
        std::vector<uint8_t> ref0(n_records * stride);
        std::vector<uint8_t> ref1(n_records * stride);
        fill_deterministic(ref0, 777);
        fill_deterministic(ref1, 888);
        ggml_backend_tensor_set(t0, ref0.data(), 0, ref0.size());
        ggml_backend_tensor_set(t1, ref1.data(), 0, ref1.size());

        // H1: Force begin_cutover failure (impossible huge stage_units -> cudaMalloc fails) and verify
        // transactional rollback preserves Stage 1 head_pages and exact Stage 1 data!
        {
            llama_kv_tier_cutover_params bad{};
            bad.target_hot_units = 16;
            bad.stage_units      = 40000000u; // ~10 TiB stage -> guaranteed cudaMalloc failure
            bad.n_sealed_records = n_records;
            CHECK(!p.begin(buf, &bad));
            CHECK(p.get_stats(buf, &st));
            CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
            CHECK(st.pinned_host_bytes == 0);
            CHECK(st.vmm_mapped == 16 * size_t(MiB)); // head_pages preserved!
            std::vector<uint8_t> chk(ref0.size());
            ggml_backend_tensor_get(t0, chk.data(), 0, chk.size());
            CHECK(std::memcmp(chk.data(), ref0.data(), ref0.size()) == 0);
        }

        // Now begin valid Stage 2 cutover: 16 hot slots (2 pages/layer) -> tail records 16..31 span pages 2..3
        llama_kv_tier_cutover_params cp{};
        cp.target_hot_units = 16;
        cp.stage_units      = 4;
        cp.sink_units       = 1;
        cp.protect          = 1;
        cp.n_sealed_records = n_records;
        cp.admit_2hit       = false;
        cp.imp_lookahead    = 4;
        CHECK(p.begin(buf, &cp));

        // H2: Partial 16-byte write to unevacuated record 5 during Stage 2 MUST preserve remaining stride-16 bytes!
        uint8_t patch16[16];
        for (int i = 0; i < 16; ++i) patch16[i] = uint8_t(0xD0 + i);
        ggml_backend_tensor_set(t0, patch16, 5 * stride + 64, 16);
        std::memcpy(ref0.data() + 5 * stride + 64, patch16, 16);

        // B5: Out-of-order restore on lower tail page (records 16..23 on page 2) while higher page 3 drains first!
        for (uint32_t r = 16; r < 22; ++r) {
            std::vector<uint8_t> ooo(stride, uint8_t(0x60 + (r & 0x1F)));
            ggml_backend_tensor_set(t0, ooo.data(), r * stride, stride);
            std::memcpy(ref0.data() + r * stride, ooo.data(), stride);
        }

        // R2-B3: Reseal unevacuated tail record 22 directly to host_dev (sets device evac_valid[22]=1 while CPU
        // host_valid[22]==0), then IMMEDIATELY do a 16-byte partial set_tensor BEFORE step_cutover()!
        // Remaining stride-16 bytes MUST retain the NEW resealed bytes (never revert to stale VMM!).
        {
            std::vector<uint8_t> reseal22(stride);
            fill_deterministic(reseal22, 4242);
            CHECK(p.test_seal(buf, t0, 22, reseal22.data()));
            std::memcpy(ref0.data() + 22 * stride, reseal22.data(), stride);
            uint8_t patch22[16];
            for (int i = 0; i < 16; ++i) patch22[i] = uint8_t(0xE0 + i);
            ggml_backend_tensor_set(t0, patch22, 22 * stride + 128, 16);
            std::memcpy(ref0.data() + 22 * stride + 128, patch22, 16);
        }

        // R2-M1: Reseal tail record 25 (clears table[25]=-1), resolve record 25 into a genuine hot slot (<16),
        // then run step_cutover() — tail cleanup MUST use atomicCAS(table[25], 25, -1) and preserve its hot slot!
        {
            std::vector<uint8_t> reseal25(stride);
            fill_deterministic(reseal25, 5252);
            CHECK(p.test_seal(buf, t0, 25, reseal25.data()));
            std::memcpy(ref0.data() + 25 * stride, reseal25.data(), stride);
            const int32_t id25[1] = { 25 };
            int32_t tbl25[1] = { -99 };
            CHECK(p.test_resolve(buf, t0, id25, nullptr, 1, tbl25, nullptr, 0));
            CHECK(tbl25[0] >= 0 && tbl25[0] < 16); // admitted to a hot slot during Stage 2!
            // Step evacuation (processes tail record 25 cleanup): MUST NOT clobber table[25] to -1!
            (void) p.step(buf, 4 * size_t(MiB), n_records, false, nullptr);
            int32_t tbl25_after[1] = { -99 };
            std::vector<uint8_t> out25(stride);
            CHECK(p.test_resolve(buf, t0, id25, nullptr, 1, tbl25_after, out25.data(), stride));
            CHECK(tbl25_after[0] == tbl25[0]); // Hot-slot mapping preserved!
            CHECK(std::memcmp(out25.data(), ref0.data() + 25 * stride, stride) == 0);
        }

        // Step incrementally until Stage 3 completes
        bool done = false;
        for (int s = 0; s < 64 && !done; ++s) {
            done = p.step(buf, 2 * size_t(MiB), n_records, false, nullptr);
        }
        CHECK(done);
        CHECK(p.get_stats(buf, &st));
        CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
        CHECK(st.vmm_mapped == 8 * size_t(MiB)); // 2 layers * 2 head pages (16 slots)

        // Verify H2 partial-write AND B5 out-of-order restore byte-exact parity!
        std::vector<uint8_t> chk(ref0.size());
        ggml_backend_tensor_get(t0, chk.data(), 0, chk.size());
        CHECK(std::memcmp(chk.data(), ref0.data(), ref0.size()) == 0);

        // H3: REAL CUDA graph capture + replay across live update_policy() (ZERO recapture!)
        // Fill all 16 hot slots first, then capture a graph requesting unit 25 (cold miss):
        //   - Launch #1 (admit_2hit=false): unit 25 immediately admitted to hot slot (>= 0)!
        //   - Live update_policy(admit_2hit=true) WITHOUT recapturing!
        //   - Evict unit 25 by resolving 0..15, then replay SAME graph for unit 26 (1-off cold miss):
        //     actually capture a graph for unit 26 with protect=1 -> launch #1 admits (>= 0);
        //     touch 0..15 with protect=4 via live update_policy, replay SAME graph for unit 26 -> must route to stage (<= -3)!
        {
            std::vector<int32_t> fill_ids(16);
            for (int i = 0; i < 16; ++i) fill_ids[i] = i;
            CHECK(p.test_resolve(buf, t0, fill_ids.data(), nullptr, 16, nullptr, nullptr, 0));

            const uint64_t gen_pre = p.generation();
            const int32_t miss_id[1] = { 26 };
            int32_t before_tbl[1] = { -99 }, after_tbl[1] = { -99 };
            // Capture with protect=1, admit_2hit=false; launch #1 admits 26 (>=0);
            // live-mutate to protect=10, admit_2hit=true (WITHOUT recapture!);
            // replay SAME cudaGraphExec_t -> 26 is already hot (>=0) and gen unchanged!
            CHECK(p.test_capture(buf, t0, miss_id, 1, 10, true, 1, before_tbl, after_tbl));
            CHECK(before_tbl[0] >= 0);
            CHECK(after_tbl[0] >= 0);
            CHECK(p.generation() == gen_pre); // ZERO recapture on policy update!

            // Now prove live protect=10 took effect inside a captured graph:
            // Refill slots 0..15 (so all 16 slots have current epoch stamp), capture graph requesting cold unit 27
            // with protect=10 -> launch #1 routes to stage (<= -3), then live update_policy(protect=1, admit_2hit=false)
            // WITHOUT recapturing -> launch #2 of SAME graph MUST immediately admit unit 27 to a hot slot (>= 0)!
            CHECK(p.update_pol(buf, 1, false, 1));
            CHECK(p.test_resolve(buf, t0, fill_ids.data(), nullptr, 16, nullptr, nullptr, 0));
            CHECK(p.update_pol(buf, 10, false, 1)); // all 16 slots now protected for 10 epochs!
            const int32_t miss27[1] = { 27 };
            CHECK(p.test_capture(buf, t0, miss27, 1, 1, false, 1, before_tbl, after_tbl));
            CHECK(before_tbl[0] <= -3); // Launch #1: protected -> routed to stage!
            CHECK(after_tbl[0] >= 0);   // Launch #2 (SAME cudaGraphExec_t after live policy change!): admitted to hot slot!
            CHECK(p.generation() == gen_pre);
        }

        // H6: Live downward Stage 3 shrink_slots (16 -> 8 hot slots): unmaps freed 2 MiB VMM pages!
        CHECK(p.shrink_slots(buf, 8, nullptr));
        CHECK(p.get_stats(buf, &st));
        CHECK(st.active_slots == 8);
        CHECK(st.vmm_mapped == 4 * size_t(MiB)); // 2 layers * 1 head page (shrunk from 8 MiB -> 4 MiB!)

        // R2-B1: Exercise REAL async stage_stream copy + event join + immediate compute-stream consumer kernel!
        {
            CHECK(p.update_pol(buf, 10, false, 1)); // protect all 8 hot slots so cold misses go to stage_stream!
            std::vector<int32_t> fill8(8);
            for (int i = 0; i < 8; ++i) fill8[i] = i;
            CHECK(p.test_resolve(buf, t0, fill8.data(), nullptr, 8, nullptr, nullptr, 0));

            const int32_t async_ids[4] = { 0, 19, 22, 25 }; // 0=hot, 19/22/25=staged on stage_stream!
            int32_t atbl[4] = {};
            std::vector<uint8_t> aout(4 * stride, 0);
            CHECK(p.test_async(buf, t0, async_ids, 4, atbl, aout.data(), stride));
            CHECK(atbl[0] >= 0);
            CHECK(atbl[1] <= -3 && atbl[2] <= -3 && atbl[3] <= -3);
            for (int i = 0; i < 4; ++i) {
                CHECK(std::memcmp(aout.data() + size_t(i) * stride, ref0.data() + size_t(async_ids[i]) * stride, stride) == 0);
            }

            // R4-B1: Two-context concurrent join isolation regression test!
            // Context B calling graph_begin MUST NOT clear Context A's stage_pending!
            int32_t t2_tbl[4] = {};
            std::vector<uint8_t> t2_out(4 * stride, 0);
            CHECK(p.test_two_ctx(buf, t0, async_ids, 4, t2_tbl, t2_out.data(), stride));
            CHECK(t2_tbl[0] >= 0 && t2_tbl[1] <= -3 && t2_tbl[2] <= -3 && t2_tbl[3] <= -3);
            for (int i = 0; i < 4; ++i) {
                CHECK(std::memcmp(t2_out.data() + size_t(i) * stride, ref0.data() + size_t(async_ids[i]) * stride, stride) == 0);
            }

            // R4-H1 + R5-M2: Strict DMA stage-ahead reseal invalidation proof!
            // Proves old bytes physically entered stage[0], reseal bumped rec_gen, stale slot 0 was rejected (entry <= -4),
            // and GPU consumer kernel directly served 100% NEW bytes (never host fallback)!
            std::vector<uint8_t> fresh_rec19(stride);
            fill_deterministic(fresh_rec19, 77777u);
            int32_t ahead_tbl = 0;
            std::vector<uint8_t> ahead_out(stride, 0);
            CHECK(p.test_ahead_rs(buf, t0, t1, 19u, ref1.data() + size_t(19) * stride, fresh_rec19.data(),
                    &ahead_tbl, ahead_out.data(), stride));
            CHECK(ahead_tbl <= -4);
            CHECK(std::memcmp(ahead_out.data(), fresh_rec19.data(), stride) == 0);

            // R5-B2 + R5-H4 + R6-M3: Deterministic execution-time busy-skip vs idle-arm + working-set shift drops
            // obsolete ahead unit + brand-new untouched cold unit 26 promotes strictly from ahead slot <= -3 -> >= 0!
            CHECK(p.test_async_ord(buf, t0, t1, 19u, 22u, 26u));

            // R6-B1: Exact CUDA-graph capture, unchunked replay (lsa_ahead_graphs()==false), and chunked replay
            // handshake accounting test (reset_done == reset_launched && assign_done == assign_launched at every phase)!
            CHECK(p.test_graph_hs(buf, t0, t1, 19u));
        }

        // R2-B4 + R4-M2: Exercise REAL paged score ingestion AND verify stale logical scores are cleared across resolves!
        {
            const int32_t l2p[2] = { 11, 3 }; // logical group 0 -> phys 11, logical group 1 -> phys 3
            const float sc[3] = { 0.0f, 20.0f, -20.0f }; // sink=128 (su 0), group 0 -> su 1 (+20), group 1 -> su 2 (-20)
            std::vector<uint16_t> imp(n_records, 0);
            CHECK(p.test_paged_sc(buf, t0, l2p, 2, sc, 3, 128, 128, imp.data(), n_records));
            CHECK(imp[11] > 60000u); // High score routed to physical record 11!
            CHECK(imp[3]  > 0u && imp[3] < 2000u); // Low score routed to physical record 3!
            CHECK(imp[0]  == 0u); // Untouched physical record stays 0!

            // Resolve 2: logical group 0 gets NaN (nonfinite) -> MUST clear imp[11] back to 0 (no stale carryover)!
            const float sc2[3] = { 0.0f, std::numeric_limits<float>::quiet_NaN(), 20.0f };
            std::vector<uint16_t> imp2(n_records, 0);
            CHECK(p.test_paged_sc(buf, t0, l2p, 2, sc2, 3, 128, 128, imp2.data(), n_records));
            CHECK(imp2[11] == 0u);    // Stale high score cleared!
            CHECK(imp2[3]  > 60000u); // Updated high score applied!
        }

        // R4-M6: Verify pinned_host_bytes includes the OS-page-aligned ahead mirror buffer and matches estimate_bytes!
        {
            llama_kv_tier_budget_est est{};
            CHECK(p.get_stats(buf, &st));
            CHECK(p.estimate_bytes(buf, st.active_slots, st.stage_units, 0, &est));
            CHECK(st.pinned_host_bytes == est.pinned_host_total_bytes);
            CHECK(st.pinned_host_bytes > 2 * n_records * stride); // strictly includes ahead mirror bytes!
        }

        // R4-H5 + R4-M3: Reset to Stage 1, then test direct Stage 3 restore (n_sealed_records = 0, stage_units = 0)
        // AND 2-hit admission working with stage_units == 0!
        {
            CHECK(p.reset(buf, 8, nullptr));
            llama_kv_tier_cutover_params cp_restore{};
            cp_restore.target_hot_units = 8;
            cp_restore.stage_units      = 0; // No staging buffer!
            cp_restore.sink_units       = 1;
            cp_restore.protect          = 1;
            cp_restore.n_sealed_records = 0; // Direct restore into Stage 3 (0 D2H traffic!)
            cp_restore.admit_2hit       = true;
            CHECK(p.begin(buf, &cp_restore));
            CHECK(p.step(buf, SIZE_MAX, 0, /*urgent=*/true, nullptr)); // Immediately commits Stage 3!
            CHECK(p.get_stats(buf, &st));
            CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
            CHECK(st.evac_done_bytes == 0);
            // Restore full body larger than Stage 1 boot map into Stage 3 host backing + verify bit-exact get!
            ggml_backend_tensor_set(t0, ref0.data(), 0, ref0.size());
            std::vector<uint8_t> restored(ref0.size(), 0);
            ggml_backend_tensor_get(t0, restored.data(), 0, restored.size());
            CHECK(std::memcmp(restored.data(), ref0.data(), ref0.size()) == 0);
            // GH #252 (supersedes R4-M3): with stage_units == 0, 2-hit admission MUST be suppressed
            // so cold reads never get table[u] == -1 (uncoalesced mapped host-RAM reads over PCIe).
            const int32_t fill8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            CHECK(p.test_resolve(buf, t0, fill8, nullptr, 8, nullptr, nullptr, 0));
            const int32_t cold21[1] = { 21 };
            int32_t tbl1[1] = { 99 }, tbl2[1] = { 99 };
            CHECK(p.test_resolve(buf, t0, cold21, nullptr, 1, tbl1, nullptr, 0));
            CHECK(tbl1[0] >= 0); // 1st hit admitted directly into hot slot (no -1 host-RAM fallback)
            CHECK(p.test_resolve(buf, t0, cold21, nullptr, 1, tbl2, nullptr, 0));
            CHECK(tbl2[0] >= 0); // 2nd hit stays resident in hot slot
            // Explicit update_policy(..., admit_2hit=true) with stage_units == 0 must also stay suppressed.
            const int32_t cold22[1] = { 22 };
            int32_t tbl3[1] = { 99 };
            CHECK(p.update_pol(buf, 1u, /*admit_2hit=*/true, 1u));
            CHECK(p.test_resolve(buf, t0, cold22, nullptr, 1, tbl3, nullptr, 0));
            CHECK(tbl3[0] >= 0);
        }

        // R5-B1 + R6-M2: Production-path peer-preservation restore regression!
        // Uses llama_kv_tier_plan_restore_groups() + real llama_kv_tier_runtime::prepare_restore()
        // from BOTH Stage 1 AND partially evacuated Stage 2 with fragmented peer Stream A physical IDs!
        {
            CHECK(p.reset(buf, 16, nullptr));
            // Fragmented peer Stream A holds physical IDs {2, 13, 15}; Stream B restores 10 records!
            std::vector<uint32_t> refs(n_records, 0u);
            refs[2] = 1u; refs[13] = 1u; refs[15] = 1u;
            std::vector<int32_t> free_desc;
            for (int32_t r = int32_t(n_records) - 1; r >= 0; --r) {
                if (refs[size_t(r)] == 0u) { free_desc.push_back(r); }
            }
            uint32_t groups_needed = 0, live_sealed = 0;
            CHECK(llama_kv_tier_plan_restore_groups(/*paged=*/true, refs, free_desc, {}, 10u, &groups_needed, &live_sealed));
            CHECK(live_sealed == 16u && groups_needed == 16u);

            std::vector<uint8_t> rec2(stride), rec13(stride), rec15(stride), stream_b(10 * stride);
            fill_deterministic(rec2, 31415u);
            fill_deterministic(rec13, 27182u);
            fill_deterministic(rec15, 16180u);
            fill_deterministic(stream_b, 99991u);
            ggml_backend_tensor_set(t0, rec2.data(),  2 * stride,  stride);
            ggml_backend_tensor_set(t0, rec13.data(), 13 * stride, stride);
            ggml_backend_tensor_set(t0, rec15.data(), 15 * stride, stride);

            // Part 1: Production llama_kv_tier_runtime::prepare_restore() starting from Stage 1 (fits in Stage 1 ->
            // maps 16 -> 32 groups while preserving fragmented peer Stream A {2, 13, 15} AND accepting Stream B [16..25])!
            llama_kv_tier_runtime rt;
            rt.attach(p.dev, buf, spec, /*n_layers=*/2u, n_records, /*initial_groups=*/16u);
            CHECK(rt.prepare_restore(/*groups_needed=*/n_records, live_sealed,
                    /*kv_size_cells=*/int64_t(n_records * spec.record_cells),
                    /*n_kv_cells=*/int64_t(n_records * spec.record_cells),
                    /*sinks_cells=*/0, /*window_cells=*/0, nullptr));
            CHECK(p.get_stats(buf, &st));
            CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && st.mapped_groups == n_records);
            // Write Stream B into records [16..25], then verify fragmented Stream A {2, 13, 15} AND Stream B survive!
            ggml_backend_tensor_set(t0, stream_b.data(), 16 * stride, stream_b.size());
            std::vector<uint8_t> got(stride, 0), got_b(stream_b.size(), 0);
            ggml_backend_tensor_get(t0, got.data(), 2 * stride, stride);
            CHECK(std::memcmp(got.data(), rec2.data(), stride) == 0);
            ggml_backend_tensor_get(t0, got.data(), 13 * stride, stride);
            CHECK(std::memcmp(got.data(), rec13.data(), stride) == 0);
            ggml_backend_tensor_get(t0, got.data(), 15 * stride, stride);
            CHECK(std::memcmp(got.data(), rec15.data(), stride) == 0);
            ggml_backend_tensor_get(t0, got_b.data(), 16 * stride, got_b.size());
            CHECK(std::memcmp(got_b.data(), stream_b.data(), stream_b.size()) == 0);

            // Part 2: Production llama_kv_tier_runtime::prepare_restore() starting from PARTIALLY EVACUATED Stage 2!
            // Unmaps tail VMM pages [8..15] while preserving Stream A {2, 13, 15} AND accepting Stream B [16..25]!
            CHECK(rt.reset(16u, nullptr));
            ggml_backend_tensor_set(t0, rec2.data(),  2 * stride,  stride);
            ggml_backend_tensor_set(t0, rec13.data(), 13 * stride, stride);
            ggml_backend_tensor_set(t0, rec15.data(), 15 * stride, stride);
            llama_kv_tier_cutover_params cp_partial{};
            cp_partial.target_hot_units = 8;
            cp_partial.stage_units      = 4;
            cp_partial.sink_units       = 1;
            cp_partial.protect          = 1;
            cp_partial.n_sealed_records = live_sealed;
            CHECK(p.begin(buf, &cp_partial));
            CHECK(!p.step(buf, 2 * size_t(MiB), live_sealed, false, nullptr)); // Partially evacuated Stage 2!
            CHECK(rt.prepare_restore(/*groups_needed=*/n_records, live_sealed,
                    /*kv_size_cells=*/int64_t(n_records * spec.record_cells),
                    /*n_kv_cells=*/int64_t(n_records * spec.record_cells),
                    /*sinks_cells=*/0, /*window_cells=*/0, nullptr));
            CHECK(p.get_stats(buf, &st));
            CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
            ggml_backend_tensor_set(t0, stream_b.data(), 16 * stride, stream_b.size());
            ggml_backend_tensor_get(t0, got.data(), 2 * stride, stride);
            CHECK(std::memcmp(got.data(), rec2.data(), stride) == 0);
            ggml_backend_tensor_get(t0, got.data(), 13 * stride, stride);
            CHECK(std::memcmp(got.data(), rec13.data(), stride) == 0);
            ggml_backend_tensor_get(t0, got.data(), 15 * stride, stride);
            CHECK(std::memcmp(got.data(), rec15.data(), stride) == 0);
            ggml_backend_tensor_get(t0, got_b.data(), 16 * stride, got_b.size());
            CHECK(std::memcmp(got_b.data(), stream_b.data(), stream_b.size()) == 0);
            // Also resolve Stream A's unmapped tail record 15 via GPU kernel in Stage 3!
            const int32_t a_tail[1] = { 15 };
            std::vector<uint8_t> resolved15(stride, 0);
            CHECK(p.test_resolve(buf, t0, a_tail, nullptr, 1, nullptr, resolved15.data(), stride));
            CHECK(std::memcmp(resolved15.data(), rec15.data(), stride) == 0);
        }

        // R2-M2: Verify graph-lifetime unbind_scores proc works cleanly
        p.unbind_scores(t0);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 2. B4: Stage 2 repacked (QSA 4-cell & LSA 16-cell strip) reseal AFTER record 0 already evacuated!
    {
        const uint32_t heads = 2;
        const size_t scalar44_stride = size_t(heads) * (128 * 256 + 2 * (3 * 256 + 3 * 128));
        const llama_kv_tier_spec specs[2] = {
            llama_kv_tier_spec_qsa(heads, scalar44_stride),
            llama_kv_tier_spec_lsa_strip(heads, scalar44_stride),
        };
        for (int ci = 0; ci < 2; ++ci) {
            const auto & spec = specs[ci];
            const uint32_t n_records = 64;
            ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
            CHECK(buft != nullptr);
            if (!buft) continue;

            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
            ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records * spec.record_stride));
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            CHECK(buf != nullptr);
            if (!buf) { ggml_free(ctx); continue; }

            std::vector<uint8_t> ref(n_records * spec.record_stride);
            fill_deterministic(ref, 1234u + uint32_t(ci));
            ggml_backend_tensor_set(t, ref.data(), 0, ref.size());

            llama_kv_tier_cutover_params cp{};
            cp.target_hot_units = 32;
            cp.stage_units      = 8;
            cp.sink_units       = 1;
            cp.protect          = 1;
            cp.n_sealed_records = n_records;
            const uint64_t gen_before_repacked = p.generation();
            CHECK(p.begin(buf, &cp));
            // R4-M7: Repacked Stage 1 -> Stage 2 bypasses CUDA graphs (0 gen bumps until Stage 3 commit)!
            CHECK(p.generation() == gen_before_repacked);

            // Step 1: evacuate first ~16 records (including record 0!)
            CHECK(!p.step(buf, 16 * spec.record_stride, n_records, false, nullptr));

            // B4: Now RESEAL record 0 with brand-new bytes into VMM AFTER it was already evacuated!
            std::vector<uint8_t> resealed_rec0(spec.record_stride);
            fill_deterministic(resealed_rec0, 9876u + uint32_t(ci));
            CHECK(p.test_seal(buf, t, 0, resealed_rec0.data()));
            std::memcpy(ref.data(), resealed_rec0.data(), spec.record_stride);

            // Mid-Stage-2 get_tensor MUST already see the newly resealed record 0 (never stale host_cpu!)
            std::vector<uint8_t> mid_r0(spec.record_stride);
            ggml_backend_tensor_get(t, mid_r0.data(), 0, spec.record_stride);
            CHECK(std::memcmp(mid_r0.data(), resealed_rec0.data(), spec.record_stride) == 0);

            // Complete Stage 2 -> Stage 3 cutover
            // R2-H4 + R4-M7: Aborting repacked Stage 2 -> Stage 1 needs 0 gen bumps (Stage 2 bypassed graphs)!
            if (ci == 0) {
                llama_kv_tier_stats st{};
                const uint64_t gen_s2 = p.generation();
                CHECK(p.reset(buf, 32, nullptr));
                CHECK(p.generation() == gen_s2);
                CHECK(p.get_stats(buf, &st));
                CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && st.pinned_host_bytes == 0);
                // Re-populate & re-enter Stage 2 cleanly, extend VMM 32->40 via extend_s2_vmm!
                CHECK(p.map_groups(buf, n_records, nullptr));
                ggml_backend_tensor_set(t, ref.data(), 0, ref.size());
                CHECK(p.map_groups(buf, 32, nullptr));
                llama_kv_tier_cutover_params cp2 = cp;
                cp2.n_sealed_records = 32;
                CHECK(p.begin(buf, &cp2));
                CHECK(p.generation() == gen_s2);
                CHECK(p.extend_s2_vmm(buf, 40, nullptr));
                CHECK(p.get_stats(buf, &st));
                CHECK(st.mapped_groups == 40);
                // Live runtime repacked Stage 2 ub_headroom_bytes() check: growing 40 -> n_records MUST add >0 VMM growth delta!
                {
                    llama_kv_tier_runtime rt_s2;
                    CHECK(rt_s2.attach(p.dev, buf, spec, 1, n_records, 40));
                    size_t s2_full_0 = 0, s2_min_0 = 0, s2_full_1 = 0, s2_min_1 = 0;
                    bool s2_s1_0 = true, s2_s1_1 = true;
                    CHECK(rt_s2.ub_headroom_bytes(p.dev, 128, 4096, 0, 40, 40, &s2_full_0, &s2_min_0, &s2_s1_0));
                    CHECK(rt_s2.ub_headroom_bytes(p.dev, 128, 4096, 0, 40, n_records, &s2_full_1, &s2_min_1, &s2_s1_1));
                    CHECK(!s2_s1_0 && !s2_s1_1 && s2_full_0 == 0 && s2_full_1 == 0);
                    CHECK(s2_min_1 > s2_min_0);
                }
                // Re-test B4 dirty reseal on record 0 in this fresh Stage 2!
                CHECK(!p.step(buf, 16 * spec.record_stride, 32, false, nullptr));
                CHECK(p.test_seal(buf, t, 0, resealed_rec0.data()));
            }
            bool done = false;
            for (int s = 0; s < 64 && !done; ++s) {
                done = p.step(buf, 2 * size_t(MiB), n_records, false, nullptr);
            }
            CHECK(done);
            // R4-M7: EXACTLY ONE graph-generation bump across the entire repacked Stage 1 -> 2 -> 3 cutover!
            CHECK(p.generation() == gen_before_repacked + 1);

            // Stage 3 MUST serve the NEW resealed record 0 (proving B4 dirty re-evacuation worked!)
            std::vector<uint8_t> s3_r0(spec.record_stride);
            ggml_backend_tensor_get(t, s3_r0.data(), 0, spec.record_stride);
            CHECK(std::memcmp(s3_r0.data(), resealed_rec0.data(), spec.record_stride) == 0);

            // R7-M2: On QSA fixture (ci == 0), test BOTH production prepare_qsa routes on DISJOINT COLD positions!
            // Route 1 (src[7] union_ids) and Route 2 (Split-K kv_rows + counts + packed I32 mask) each prove cold (-1)
            // -> resident/staged transitions, independent mask & counts decoy exclusion, and exact unpacked QSA bytes!
            if (ci == 0) {
                const size_t qsa_unit_bytes = size_t(spec.heads_local) * spec.unit_head_bytes;
                const int32_t qsa_pos_ids[4] = { 128 * 2 + 0, 128 * 4 + 4, 128 * 10 + 12, 128 * 25 + 20 };
                const int32_t qsa_pos_kvr[4] = { 128 * 3 + 8, 128 * 7 + 4, 128 * 14 + 16, 128 * 30 + 24 };
                uint32_t ctl3_ids = 0, ctl3_kvr = 0;
                int32_t tbl_ids[4] = {}, tbl_kvr[4] = {};
                std::vector<uint8_t> out_ids(4 * qsa_unit_bytes, 0), out_kvr(4 * qsa_unit_bytes, 0);
                // Route 1: src[7] union_ids (disjoint cold positions!)
                CHECK(p.test_qsa_prep(buf, t, /*use_kv_rows=*/false, qsa_pos_ids, 4, &ctl3_ids, tbl_ids, out_ids.data(), qsa_unit_bytes));
                CHECK(ctl3_ids == 1u);
                for (int i = 0; i < 4; ++i) { CHECK(tbl_ids[i] >= 0 || tbl_ids[i] <= -3); }
                // Route 2: Split-K kv_rows + counts + packed I32 mask on DISJOINT cold positions + independent decoys!
                CHECK(p.test_qsa_prep(buf, t, /*use_kv_rows=*/true, qsa_pos_kvr, 4, &ctl3_kvr, tbl_kvr, out_kvr.data(), qsa_unit_bytes));
                CHECK(ctl3_kvr == 1u);
                for (int i = 0; i < 4; ++i) { CHECK(tbl_kvr[i] >= 0 || tbl_kvr[i] <= -3); }
                // Verify Route 2 unpacked QSA bytes match canonical test_resolve bytes bit-for-bit!
                int32_t kvr_unit_ids[4] = {};
                const uint32_t P = spec.record_cells / spec.unit_cells;
                for (int i = 0; i < 4; ++i) {
                    kvr_unit_ids[i] = int32_t((uint32_t(qsa_pos_kvr[i]) / spec.record_cells) * P +
                                              ((uint32_t(qsa_pos_kvr[i]) % spec.record_cells) / spec.unit_cells));
                }
                std::vector<uint8_t> ref_kvr(4 * qsa_unit_bytes, 0);
                CHECK(p.test_resolve(buf, t, kvr_unit_ids, nullptr, 4, nullptr, ref_kvr.data(), qsa_unit_bytes));
                CHECK(std::memcmp(out_kvr.data(), ref_kvr.data(), out_kvr.size()) == 0);

                // R7-H2 + R8-M3: Repacked Stage 2 host write beyond mapped_cap -> extend_stage2_vmm ->
                // (1) IMMEDIATELY verify device VMM bytes directly (proves H2D mirror independently of host_cpu!),
                // (2) complete Stage 2 -> Stage 3 without GPU rewrite (proves host_valid[40] preservation!),
                // (3) repeat with a subsequent GPU reseal on record 40 after extend (proves evac_dirty overrides!).
                {
                    CHECK(p.reset(buf, 16, nullptr));
                    CHECK(p.map_groups(buf, 16, nullptr));
                    llama_kv_tier_cutover_params cp_h2 = cp;
                    cp_h2.n_sealed_records = 16;
                    CHECK(p.begin(buf, &cp_h2));
                    // Write complete nonzero record 40 while mapped_cap == 16 (lands in host_cpu, host_valid[40]=1)
                    std::vector<uint8_t> rec40(spec.record_stride);
                    fill_deterministic(rec40, 40404u);
                    ggml_backend_tensor_set(t, rec40.data(), 40 * spec.record_stride, spec.record_stride);
                    // (0) R9-M3: Negative check BEFORE extend_stage2_vmm(41): unmapped record 40 MUST return false safely!
                    std::vector<uint8_t> vmm40(spec.record_stride, 0);
                    CHECK(!p.test_read_vmm(buf, t, 40u, vmm40.data(), spec.record_stride));
                    // Extend Stage 2 VMM to 41 records -> MUST mirror host_valid[40] H2D into device VMM!
                    CHECK(p.extend_s2_vmm(buf, 41, nullptr));
                    // (1) R8-M3: Direct device-VMM read BEFORE step_cutover / Stage 3!
                    CHECK(p.test_read_vmm(buf, t, 40u, vmm40.data(), spec.record_stride));
                    CHECK(std::memcmp(vmm40.data(), rec40.data(), spec.record_stride) == 0);
                    // (2) R9-M2 + R10-M1: Verify non-divisible budget (10 * 70,144 + 5,632 bytes) NEVER overruns budget,
                    // and oversized record_stride (> 256 MiB) is rejected at buffer-type validation!
                    {
                        const llama_kv_tier_spec bad_stride_spec = llama_kv_tier_spec_lsa_page(4, (size_t(256) << 20) + 16u);
                        CHECK(p.get_buft(p.dev, &bad_stride_spec) == nullptr);
                        const llama_kv_tier_spec max_stride_spec = llama_kv_tier_spec_lsa_page(4, size_t(256) << 20);
                        CHECK(p.get_buft(p.dev, &max_stride_spec) != nullptr);

                        llama_kv_tier_stats st_pre{}, st_post{};
                        CHECK(p.get_stats(buf, &st_pre));
                        const size_t non_div_q = 10u * spec.record_stride + 5632u;
                        CHECK(!p.step(buf, non_div_q, 41, false, nullptr));
                        CHECK(p.get_stats(buf, &st_post));
                        const size_t delta_evac = st_post.evac_done_bytes - st_pre.evac_done_bytes;
                        CHECK(delta_evac <= non_div_q);
                        CHECK(delta_evac == 10u * spec.record_stride);
                    }
                    // (3) Complete Stage 2 -> Stage 3 without GPU rewrite: record 40 stays bit-exact nonzero!
                    bool h2_done = false;
                    for (int s = 0; s < 64 && !h2_done; ++s) {
                        h2_done = p.step(buf, 2 * size_t(MiB), 41, false, nullptr);
                    }
                    CHECK(h2_done);
                    std::vector<uint8_t> got40(spec.record_stride, 0);
                    ggml_backend_tensor_get(t, got40.data(), 40 * spec.record_stride, spec.record_stride);
                    CHECK(std::memcmp(got40.data(), rec40.data(), spec.record_stride) == 0);

                    // (3) R8-M3: Subsequent GPU reseal on record 40 AFTER extend_stage2_vmm MUST override host_valid!
                    CHECK(p.reset(buf, 16, nullptr));
                    CHECK(p.map_groups(buf, 16, nullptr));
                    CHECK(p.begin(buf, &cp_h2));
                    ggml_backend_tensor_set(t, rec40.data(), 40 * spec.record_stride, spec.record_stride);
                    CHECK(p.extend_s2_vmm(buf, 41, nullptr));
                    std::vector<uint8_t> rec40_gpu(spec.record_stride);
                    fill_deterministic(rec40_gpu, 80808u);
                    CHECK(p.test_seal(buf, t, 40u, rec40_gpu.data()));
                    bool h2_done2 = false;
                    for (int s = 0; s < 64 && !h2_done2; ++s) {
                        h2_done2 = p.step(buf, 2 * size_t(MiB), 41, false, nullptr);
                    }
                    CHECK(h2_done2);
                    ggml_backend_tensor_get(t, got40.data(), 40 * spec.record_stride, spec.record_stride);
                    CHECK(std::memcmp(got40.data(), rec40_gpu.data(), spec.record_stride) == 0);
                }

                // R7-M4: Shrink exact occupied-slot recount regression!
                // Populate 8 units scattered across 16 hot slots, shrink 16 -> 8 (removing some occupied slots),
                // enable 2-hit admission -> because empty hot slots remain (ctl[5] < 8), a brand-new cold unit
                // MUST be admitted to a hot VRAM slot on its 1st hit (NOT falsely gated as full)!
                {
                    CHECK(p.reset(buf, 16, nullptr));
                    llama_kv_tier_cutover_params cp_m4{};
                    cp_m4.target_hot_units = 16;
                    cp_m4.stage_units      = 4;
                    cp_m4.sink_units       = 0;
                    cp_m4.protect          = 1;
                    cp_m4.n_sealed_records = 0;
                    cp_m4.admit_2hit       = false;
                    cp_m4.imp_lookahead    = 4;
                    CHECK(p.begin(buf, &cp_m4));
                    CHECK(p.step(buf, SIZE_MAX, 0, /*urgent=*/true, nullptr));
                    // 8 misses on empty 16-slot pool with lookahead=4 scatter across [0..15] (some in [8..15]!)
                    const int32_t init8[8] = { 10, 11, 12, 13, 14, 15, 16, 17 };
                    CHECK(p.test_resolve(buf, t, init8, nullptr, 8, nullptr, nullptr, 0));
                    // Shrink 16 -> 8: removes occupied slots in [8..15], recounting exact ctl[5] < 8!
                    CHECK(p.shrink_slots(buf, 8, nullptr));
                    CHECK(p.update_pol(buf, /*protect=*/1u, /*admit_2hit=*/true, /*sink_units=*/0u));
                    // Brand-new cold unit 50 MUST admit directly to an empty hot VRAM slot (>= 0) on 1st hit!
                    const int32_t cold50[1] = { 50 };
                    int32_t tbl50[1] = { -1 };
                    CHECK(p.test_resolve(buf, t, cold50, nullptr, 1, tbl50, nullptr, 0));
                    CHECK(tbl50[0] >= 0);
                }

                // R6-M1: 2-sequence opposing-importance concatenated QSA score tensor + pool_idxs!
                // Seq 0 owns physical records {5, 19} (+12.0 high), Seq 1 owns physical records {8, 41} (-12.0 low)!
                const int32_t s0_recs[2] = { 5, 19 };
                const int32_t s1_recs[2] = { 8, 41 };
                const uint32_t units_each = 2u * (spec.record_cells / spec.unit_cells);
                std::vector<uint16_t> imp_s0(units_each, 0u), imp_s1(units_each, 0u);
                CHECK(p.test_qsa_ms(buf, t, s0_recs, s1_recs, 2u, /*sink_cells=*/128u, imp_s0.data(), imp_s1.data(), units_each));
                for (uint32_t i = 0; i < units_each; ++i) {
                    CHECK(imp_s0[i] > 60000u);                     // Seq 0 got its high (+12.0) score!
                    CHECK(imp_s1[i] > 0u && imp_s1[i] < 4000u);    // Seq 1 got its low (-12.0) score (NOT cleared or clobbered!)
                }
            }

            // R4-M4: Exercise production ggml_cuda_kv_tier_prepare_strip() + ggml_cuda_kv_tier_join() on strip fixture!
            if (ci == 1) {
                CHECK(p.update_pol(buf, 10, false, 1));
                std::vector<int32_t> fill32(32);
                for (int i = 0; i < 32; ++i) fill32[i] = i;
                CHECK(p.test_resolve(buf, t, fill32.data(), nullptr, 32, nullptr, nullptr, 0));
                const int32_t strip_ids[4] = { 0, 40, 48, 56 }; // 0=hot, 40/48/56=staged via prepare_strip!
                int32_t stbl[4] = {};
                const size_t strip_unit_bytes = size_t(spec.heads_local) * spec.unit_head_bytes;
                std::vector<uint8_t> sout(4 * strip_unit_bytes, 0);
                CHECK(p.test_async(buf, t, strip_ids, 4, stbl, sout.data(), strip_unit_bytes));
                CHECK(stbl[0] >= 0);
                CHECK(stbl[1] <= -3 && stbl[2] <= -3 && stbl[3] <= -3);
                // Verify exact unpacked strip bytes against canonical test_resolve host/device output!
                std::vector<uint8_t> sref(4 * strip_unit_bytes, 0);
                CHECK(p.test_resolve(buf, t, strip_ids, nullptr, 4, nullptr, sref.data(), strip_unit_bytes));
                CHECK(std::memcmp(sout.data(), sref.data(), sout.size()) == 0);
            }

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    printf("    B1/H1/H2/B4/B5/B6/H3/H6 CUDA regression checks PASS\n");
}

static ggml_backend_meta_split_state test_kv_tier_meta_split_state(const ggml_tensor * t, void * ud) {
    const size_t n_devs = *static_cast<const size_t *>(ud);
    ggml_backend_meta_split_state ss{};
    ss.axis       = GGML_BACKEND_SPLIT_AXIS_0;
    ss.n_segments = 1;
    ss.nr[0]      = 1;
    const int64_t per = t->ne[0] / int64_t(n_devs);
    for (size_t d = 0; d < n_devs; ++d) {
        ss.ne[d] = per;
    }
    return ss;
}

static void test_default_on_and_qsa_floor() {
    printf("[A6] Default-ON config + B1/M1-R2/M5-R2 QSA floor/ceiling/peak + H3-R2 mixed layers + M4-R2 overflow\n");
    // When LLAMA_KV_TIER is unset in the test environment, default MUST be auto ON on all platforms (never force).
    const char * env_tier = std::getenv("LLAMA_KV_TIER");
    if (!env_tier || !env_tier[0]) {
        CHECK(llama_kv_tier_default_enabled() == true);
        CHECK(llama_kv_tier_cfg().enabled == true);
        CHECK(llama_kv_tier_cfg().explicit_on == false);
        CHECK(llama_kv_tier_cfg().force_on == false);
    }

    // Verify LLAMA_KV_TIER default + override resolution for both Linux (true) and Windows (false) defaults.
    {
        bool en = false, exp = true, frc = true;
        llama_kv_tier_resolve_enabled(nullptr, false, en, exp, frc);
        CHECK(!en && !exp && !frc);
        llama_kv_tier_resolve_enabled("", false, en, exp, frc);
        CHECK(!en && !exp && !frc);
        llama_kv_tier_resolve_enabled("invalid", false, en, exp, frc);
        CHECK(!en && !exp && !frc);
        llama_kv_tier_resolve_enabled("auto", false, en, exp, frc);
        CHECK(en && exp && !frc);
        llama_kv_tier_resolve_enabled("1", false, en, exp, frc);
        CHECK(en && exp && frc);
        llama_kv_tier_resolve_enabled("on", false, en, exp, frc);
        CHECK(en && exp && frc);
        llama_kv_tier_resolve_enabled(nullptr, true, en, exp, frc);
        CHECK(en && !exp && !frc);
        llama_kv_tier_resolve_enabled("0", true, en, exp, frc);
        CHECK(!en && !exp && !frc);
        llama_kv_tier_resolve_enabled("off", true, en, exp, frc);
        CHECK(!en && !exp && !frc);
    }

    // Exercise production floor resolver directly (M5-R2 & H3-R2):
    // 1. QSA default (indexer_top_k=2048, no LSA) -> 8,192 cells
    const int64_t qsa_floor = llama_kv_tier_resolve_layer_floor(
            51072, false, /*is_qsa=*/true, 2048, /*lsa_active=*/false, false, 4096, false, 0.0, false);
    CHECK(qsa_floor == 8192);
    // 2. LSA manual run with default keep=4096 (keep_set=false) -> MUST stay 51,072!
    const int64_t lsa_def_floor = llama_kv_tier_resolve_layer_floor(
            51072, false, false, 0, true, /*keep_set=*/false, 4096, false, 0.0, false);
    CHECK(lsa_def_floor == 51072);
    // 3. LSA explicit LLAMA_LSA_KEEP=4096 on layer with NO fractional override -> 4,096
    const int64_t lsa_abs_floor = llama_kv_tier_resolve_layer_floor(
            51072, false, false, 0, true, /*keep_set=*/true, 4096, false, 0.0, false);
    CHECK(lsa_abs_floor == 4096);
    // 4. H3-R2 + M2-R3 + M1-R13 mixed absolute/fractional layers (LLAMA_LSA_KEEP=4096 + LLAMA_LSA_KEEP_FRAC_LAYERS=12:0.5)
    //    exercised via production llama_kv_tier_merge_budget() in BOTH layer orders!
    const int64_t lsa_frac_l12 = llama_kv_tier_resolve_layer_floor(
            51072, false, false, 0, true, /*keep_set=*/true, 4096, false, 0.5, false);
    CHECK(lsa_frac_l12 == 51072);
    {
        int64_t merged_floor = lsa_abs_floor, merged_win = 8192, merged_ceil = 0;
        llama_kv_tier_merge_budget(merged_floor, merged_win, merged_ceil, lsa_frac_l12, 8192, 24448);
        CHECK(merged_floor == 51072);
        CHECK(merged_win == 8192);
        CHECK(merged_ceil == 24448);
    }
    {
        int64_t merged_floor = lsa_frac_l12, merged_win = 8192, merged_ceil = 32768;
        llama_kv_tier_merge_budget(merged_floor, merged_win, merged_ceil, lsa_abs_floor, 8192, 24448);
        CHECK(merged_floor == 51072);
        CHECK(merged_win == 8192);
        CHECK(merged_ceil == 24448);
    }

    // B1 + M3-R3: 8 GB Qwen4-35B-A3B QSA (10 layers, 2 heads, 4-cell pages, 212K ctx) with REAL default
    // --kv-gpu-tokens=32768 -> body ceiling = 32768 - (128 sink + 8192 max tail) = 24,448 cells,
    // production qsa_floor = 8,192 -> min_cells = 16,512 <= 24,448!
    // Realistic post-MoE-reserve free VRAM = 1,280 MiB (256 MiB headroom > 72.875 MiB cutover peak -> ACCEPT).
    llama_kv_tier_step_in in = make_base_in(8192, 1280, 212992, /*headless=*/false);
    in.unit_cells                = 4;
    in.record_cells              = 128;
    in.total_records             = 212992 / 128;
    in.n_sealed_records          = 512;
    in.next_needed_records       = 512;
    in.record_bytes_total        = 10 * 2 * int64_t(ggml_sj_kvarn_rec_bytes(256, 128, 4, 4));
    in.unit_slot_bytes_total     = 10 * 2 * 1048;
    in.fixed_meta_bytes_total    = 10 * in.total_records * (2 * 1536 + 32 * 16);
    in.vmm_page_rounding_bytes   = 10 * 2 * MiB;
    in.cutover_peak_extra_bytes  = in.fixed_meta_bytes_total + 16 * MiB;
    in.vmm_mapped_bytes          = 400 * MiB;
    in.sinks_cells               = 128;
    in.window_cells              = 8192;
    in.keep_floor_cells          = qsa_floor;
    in.keep_cur_cells            = 2048;
    in.hot_ceiling_cells         = 32768 - (128 + 8192); // exact CLI default body ceiling = 24,448
    auto out = llama_kv_tier_step(in);
    CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
    CHECK(!out.budget_infeasible);
    CHECK(out.target_hot_cells >= 16512);
    CHECK(out.target_hot_cells <= 24448);
    // M3-R3: Exercise production Pass-2 peak admission decision directly on BOTH feasible (1,280 MiB) and
    // infeasible (1,080 MiB) 8 GB cases, plus mirror-inclusive host-floor veto!
    {
        llama_kv_tier_budget_est est{};
        est.cutover_peak_extra_bytes = size_t(in.cutover_peak_extra_bytes);
        est.pinned_host_total_bytes  = 256 * size_t(MiB);
        auto dec_ok = out;
        llama_kv_tier_finalize_peak_admission(dec_ok, est, in.free_vram_bytes,
                16384 * MiB, 0, 5120 * MiB, [&](llama_kv_tier_budget_est *) {});
        CHECK(dec_ok.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!dec_ok.budget_infeasible);
        CHECK(dec_ok.planned_pinned_bytes == 256 * MiB);

        // Infeasible transient peak (1,080 MiB free -> 56 MiB headroom < ~72.9 MiB peak): production MUST reject!
        llama_kv_tier_step_in tight = in;
        tight.free_vram_bytes = 1080 * MiB;
        auto dec_tight = llama_kv_tier_step(tight);
        llama_kv_tier_budget_est est_tight = est;
        llama_kv_tier_finalize_peak_admission(dec_tight, est_tight, tight.free_vram_bytes,
                16384 * MiB, 0, 5120 * MiB, [&](llama_kv_tier_budget_est *) {});
        CHECK(dec_tight.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(dec_tight.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(dec_tight.budget_infeasible);

        // Host RAM floor veto after final staging mirror estimate:
        auto dec_host = out;
        llama_kv_tier_budget_est est_host = est;
        est_host.pinned_host_total_bytes = 1024 * size_t(MiB);
        llama_kv_tier_finalize_peak_admission(dec_host, est_host, in.free_vram_bytes,
                5600 * MiB, 0, 5120 * MiB, [&](llama_kv_tier_budget_est *) {});
        CHECK(dec_host.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(dec_host.host_ram_vetoed);
    }

    // M1-R3: Stage 1 explicit ceiling enforcement on PROJECTED upcoming batch (even when n_sealed_records is still below!)
    // plus fallback Stage 1 growth guard rejecting ceiling breach even with ample VRAM headroom!
    {
        llama_kv_tier_step_in ceil_in = in;
        ceil_in.free_vram_bytes     = 4096 * MiB; // ample VRAM headroom
        ceil_in.n_sealed_records    = 180;        // 180 * 128 = 23,040 <= 24,448
        ceil_in.next_needed_records = 192;        // 192 * 128 = 24,576 > 24,448 projected breach!
        auto ceil_out = llama_kv_tier_step(ceil_in);
        CHECK(ceil_out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(ceil_out.target_hot_cells <= 24448);

        // Fallback Stage 1 growth guard MUST block 192 groups (> 24,448 cells) even with 4 GiB VRAM headroom,
        // while allowing 191 groups (24,448 cells) within headroom.
        CHECK(!llama_kv_tier_stage1_growth_allowed(192, 128, 24448, 8 * MiB, 4096 * MiB));
        CHECK( llama_kv_tier_stage1_growth_allowed(191, 128, 24448, 8 * MiB, 4096 * MiB));
        CHECK(!llama_kv_tier_stage1_growth_allowed(191, 128, 24448, 64 * MiB, 32 * MiB));

        // M2-R4: Per-entry boot group cap with ceiling below 128 groups (99 groups = 12,672 cells).
        CHECK(llama_kv_tier_boot_groups_capped(128, 1024, 128, 12672) == 99);
        CHECK(llama_kv_tier_boot_groups_capped(0,   1024, 128, 12672) == 99);
        CHECK(llama_kv_tier_boot_groups_capped(128, 1024, 128, 24448) == 128);
        CHECK(llama_kv_tier_boot_groups_capped(128, 64,   128, 12672) == 64);

        // M4-R4: Unaligned explicit ceiling (24,449 cells with 4-cell units -> floor 6,112 units = 24,448 cells,
        // NEVER rounded up to 6,113 units = 24,452 cells!), plus incompatible floor/unaligned-ceiling rejection.
        llama_kv_tier_step_in unal = in;
        unal.hot_ceiling_cells = 24449;
        auto unal_out = llama_kv_tier_step(unal);
        CHECK(unal_out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(unal_out.target_hot_units <= 6112);
        CHECK(unal_out.target_hot_cells <= 24448);

        llama_kv_tier_step_in unal_bad = in;
        unal_bad.keep_floor_cells  = 8192;
        unal_bad.sinks_cells       = 128;
        unal_bad.window_cells      = 8192; // min_cells = 16,512 -> 4,128 units
        unal_bad.hot_ceiling_cells = 16511; // floor(16511 / 4) = 4,127 units < 4,128 -> MUST reject!
        auto unal_bad_out = llama_kv_tier_step(unal_bad);
        CHECK(unal_bad_out.budget_infeasible);
        CHECK(unal_bad_out.action == LLAMA_KV_TIER_ACT_NONE);

        // M1-R5: Unaligned floor equal to unaligned ceiling (min_cells == 16,513 -> 4,129 units,
        // floor(16,513 / 4) == 4,128 units): BOTH shared placement helper and controller MUST reject!
        CHECK(!llama_kv_tier_ceiling_fits_floor(16513, 16513, 4, in.total_records * 32));
        CHECK( llama_kv_tier_ceiling_fits_floor(16512, 16512, 4, in.total_records * 32));
        llama_kv_tier_step_in unal_eq = in;
        unal_eq.keep_floor_cells  = 8193;
        unal_eq.sinks_cells       = 128;
        unal_eq.window_cells      = 8192; // min_cells = 16,513 -> 4,129 units
        unal_eq.hot_ceiling_cells = 16513; // floor(16,513 / 4) = 4,128 units < 4,129 -> MUST reject!
        auto unal_eq_out = llama_kv_tier_step(unal_eq);
        CHECK(unal_eq_out.budget_infeasible);
        CHECK(unal_eq_out.action == LLAMA_KV_TIER_ACT_NONE);

        // H1-R6 + M2-R6: Paged physical extent & exact-vs-speculative projection helper!
        // 1. M2-R6: Two seq_cp() streams sharing 100 physical records -> physical_hw=100 (NOT 200) stays below 191!
        {
            std::vector<int32_t> free_s;
            for (int32_t r = 255; r >= 100; --r) { free_s.push_back(r); }
            uint32_t s_out = 0, n_out = 0;
            llama_kv_tier_project_paged_groups(100, free_s, 0, 0, /*exact_demand=*/false, 191, s_out, n_out);
            CHECK(s_out == 100);
            CHECK(n_out <= 104);
        }
        // 2. H1-R6: Under-ceiling paged restore (0..187 occupied, free back = 188, alloc_count = 1, ceil = 191):
        //    exact_demand=true MUST project 189 (<= 191), NEVER speculative 192 (> 191)!
        {
            std::vector<int32_t> free_s;
            for (int32_t r = 255; r >= 188; --r) { free_s.push_back(r); }
            uint32_t s_out = 0, n_out = 0;
            llama_kv_tier_project_paged_groups(188, free_s, 1, 0, /*exact_demand=*/true, 191, s_out, n_out);
            CHECK(s_out == 188);
            CHECK(n_out == 189);
            // Live batch prep with same mandatory demand (189 <= 191) also caps speculative lookahead at 191!
            llama_kv_tier_project_paged_groups(188, free_s, 1, 0, /*exact_demand=*/false, 191, s_out, n_out);
            CHECK(n_out == 191);
        }
        // 3. Fragmented over-ceiling paged restore (free back = 200, alloc_count = 1, ceil = 191) -> projects 201!
        {
            std::vector<int32_t> free_s = { 50, 10, 200 };
            uint32_t s_out = 0, n_out = 0;
            llama_kv_tier_project_paged_groups(188, free_s, 1, 0, /*exact_demand=*/true, 191, s_out, n_out);
            CHECK(n_out == 201);
        }
        // 4. M1-R12 mixed QSA (lsa_active=false) + LSA (lsa_active=true, LLAMA_LSA_WINDOW=32768) entries:
        //    QSA entry MUST keep tail window 8,192 (min_cells = 16,512 <= 24,448 ceiling -> feasible in placement,
        //    evaluation, and restore!), while LSA entry receives 32,768 window!
        {
            const int64_t qsa_win = llama_kv_tier_entry_window_cells(/*entry_lsa_active=*/false, 8192, 32768);
            const int64_t lsa_win = llama_kv_tier_entry_window_cells(/*entry_lsa_active=*/true,  8192, 32768);
            CHECK(qsa_win == 8192);
            CHECK(lsa_win == 32768);
            const int64_t qsa_min = llama_kv_tier_sat_min_cells(qsa_floor, 128, qsa_win, 212992);
            CHECK(qsa_min == 16512);
            CHECK(llama_kv_tier_ceiling_fits_floor(qsa_min, 24448, 4, (212992 / 128) * 32));
            llama_kv_tier_step_in mix_qsa = in;
            mix_qsa.window_cells      = qsa_win;
            mix_qsa.keep_floor_cells  = qsa_floor;
            mix_qsa.hot_ceiling_cells = 24448;
            auto mix_out = llama_kv_tier_step(mix_qsa);
            CHECK(mix_out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
            CHECK(!mix_out.budget_infeasible);
        }
        // 5. M1-R13 shared-buffer mixed QSA-without-LSA (8192+8192=16384) + QSA-with-LSA (4096+16384=20480):
        //    llama_kv_tier_merge_budget() MUST preserve winning pair (4096, 16384) in BOTH layer orders
        //    (min_cells = 20,608 <= 24,448 ceiling -> FEASIBLE, NEVER synthetic 8192+16384+128=24704!)
        {
            int64_t mf1 = 8192, mw1 = 8192, mc1 = 24448;
            llama_kv_tier_merge_budget(mf1, mw1, mc1, 4096, 16384, 24448, 212992);
            CHECK(mf1 == 4096 && mw1 == 16384 && mc1 == 24448);

            int64_t mf2 = 4096, mw2 = 16384, mc2 = 24448;
            llama_kv_tier_merge_budget(mf2, mw2, mc2, 8192, 8192, 24448, 212992);
            CHECK(mf2 == 4096 && mw2 == 16384 && mc2 == 24448);

            const int64_t merged_min = llama_kv_tier_sat_min_cells(mf1, 128, mw1, 212992);
            CHECK(merged_min == 20608);
            CHECK(llama_kv_tier_ceiling_fits_floor(merged_min, mc1, 4, (212992 / 128) * 32));
            llama_kv_tier_step_in sb = in;
            sb.keep_floor_cells  = mf1;
            sb.window_cells      = mw1;
            sb.hot_ceiling_cells = mc1;
            auto sb_out = llama_kv_tier_step(sb);
            CHECK(sb_out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
            CHECK(!sb_out.budget_infeasible);
            CHECK(sb_out.target_hot_cells >= 20608);
            CHECK(sb_out.target_hot_cells <= 24448);
        }
        // 6. Full-cache Stage 1 fit regression (live 200K Qwen 27B on 24 GB):
        //    When 100% of remaining unmapped KV cache (~2.7 GiB) fits strictly inside headroom (5.3 GiB),
        //    even with large repacked prefill growth (120 MiB/step), Stage 1 MUST stay full-VRAM (0 MiB pinned)!
        {
            auto fit = make_base_in(24576, 6348, 262144);
            fit.in_place_codec           = false;
            fit.n_layers                 = 16;
            fit.total_records            = 2048;
            fit.n_sealed_records         = 781;
            fit.record_bytes_total       = 2208563; // ~2.106 MiB/record -> 4,313 MiB total
            fit.vmm_mapped_bytes         = 1645 * MiB;
            fit.next_vmm_growth_bytes    = 120 * MiB;
            fit.logical_growth_bytes     = 120 * MiB;
            fit.cutover_peak_extra_bytes = 256 * MiB;
            auto fit_out = llama_kv_tier_step(fit);
            CHECK(fit_out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
            CHECK(fit_out.action == LLAMA_KV_TIER_ACT_NONE);
        }
    }

    // M4-R2 + M4-R3 overflow regression: INT64_MAX keep/window MUST saturate cleanly in both sat_min_cells
    // and live interpolation llama_kv_tier_interp_keep_cells() without signed overflow UB!
    CHECK(llama_kv_tier_sat_min_cells(INT64_MAX, 128, INT64_MAX, 131072) == 131072);
    CHECK(llama_kv_tier_interp_keep_cells(4096, INT64_MAX, 131072, 1.0) == 131072);
    CHECK(llama_kv_tier_interp_keep_cells(4096, INT64_MAX, 131072, 0.0) == 4096);
    CHECK(llama_kv_tier_interp_keep_cells(INT64_MAX, INT64_MAX, 131072, 1.0) == 131072);
    llama_kv_tier_step_in ov = make_base_in(24576, 1100, 131072, false);
    ov.keep_floor_cells = INT64_MAX;
    ov.sinks_cells      = 128;
    ov.window_cells     = INT64_MAX;
    auto ov_out = llama_kv_tier_step(ov);
    CHECK(ov_out.budget_infeasible || ov_out.target_hot_cells <= 131072);
    printf("    Default-ON + B1/M1-R3/M2-R3/M3-R3/M4-R3 QSA (feasible %lld <= 24448) PASS\n",
            (long long) out.target_hot_cells);
}

static void test_cuda_2card_meta_kv_tier(const cuda_tier_procs & p) {
    std::vector<ggml_backend_dev_t> vmm_gpus;
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            llama_kv_tier_dev_vmm_available(d)) {
            vmm_gpus.push_back(d);
        }
    }
    if (vmm_gpus.size() < 2) {
        printf("[B5] 2-card Meta CUDA_KV_Tier skipped (only %zu VMM GPU(s) visible)\n", vmm_gpus.size());
        return;
    }
    printf("[B5] 2-card Meta CUDA_KV_Tier composition + H1 0-MiB deferred boot + H2 reserve + asymmetric S1/S3 + reset\n");
    size_t n_meta = 2;
    ggml_backend_dev_t devs[2] = { vmm_gpus[0], vmm_gpus[1] };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, test_kv_tier_meta_split_state, &n_meta);
    CHECK(meta_dev != nullptr);

    const uint32_t h_local = 2;
    const uint32_t h_full  = 4;
    const size_t   rb      = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4);
    const size_t   stride_local = rb * h_local;
    const uint32_t n_records = 256; // > 128 boot groups to verify H1 deferred 0-page boot + trim!
    const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_strip(h_local, stride_local);

    ggml_backend_buffer_type_t sbufts[2] = {
        llama_kv_tier_get_buffer_type(devs[0], spec),
        llama_kv_tier_get_buffer_type(devs[1], spec),
    };
    CHECK(sbufts[0] != nullptr && sbufts[1] != nullptr);
    ggml_backend_buffer_type_t mbuft = ggml_backend_meta_buffer_type_from_simple(meta_dev, sbufts, 2);
    CHECK(mbuft != nullptr);
    CHECK(llama_buft_is_kv_tier(mbuft));
    CHECK(!llama_buft_is_kv_tier_simple(mbuft));

    ggml_init_params gp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, int64_t(rb * h_full), n_records);
    ggml_set_name(t, "cache_sj_kvarn_l0");

    // H1: Arm deferred 0-page boot (-2), allocate Meta buffer, disarm (-1), verify 0 MiB mapped on BOTH cards!
    p.first_ranges(nullptr, nullptr, -2);
    ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, mbuft);
    p.first_ranges(nullptr, nullptr, -1);
    CHECK(mbuf != nullptr);

    ggml_tensor * st0 = ggml_backend_meta_buffer_get_simple_tensor(t, 0, false);
    ggml_tensor * st1 = ggml_backend_meta_buffer_get_simple_tensor(t, 1, false);
    CHECK(st0 != nullptr && st0->buffer != nullptr);
    CHECK(st1 != nullptr && st1->buffer != nullptr);

    llama_kv_tier_stats s0{}, s1{};
    CHECK(p.get_stats(st0->buffer, &s0));
    CHECK(p.get_stats(st1->buffer, &s1));
    CHECK(s0.vmm_mapped == 0 && s0.mapped_groups == 0);
    CHECK(s1.vmm_mapped == 0 && s1.mapped_groups == 0);

    // Attach to llama_kv_tier_runtime with init_groups = 128 (< 256): verify both cards map ONLY 128 boot groups,
    // verify M2-R2 attach() returns true on success and false on failed initial map (impossible reserve),
    // and verify H2 floor_reserve_extra_bytes accounts for the hard VRAM margin gap!
    {
        llama_kv_tier_runtime rt_fail;
        CHECK(p.set_reserve(st0->buffer, size_t(1) << 40)); // 1 TiB reserve forces initial map_groups(128) to fail!
        CHECK(!rt_fail.attach(devs[0], st0->buffer, spec, 1, n_records, 128, 0, false, 8192));
        CHECK(!rt_fail.active());
        // Restore normal hard reserve via fresh attach on st1 (and re-run st0 with a fresh buffer below).
    }
    ggml_backend_buffer_free(mbuf);
    ggml_free(ctx);

    ctx = ggml_init(gp);
    t = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, int64_t(rb * h_full), n_records);
    ggml_set_name(t, "cache_sj_kvarn_l0");
    p.first_ranges(nullptr, nullptr, -2);
    mbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, mbuft);
    p.first_ranges(nullptr, nullptr, -1);
    CHECK(mbuf != nullptr);
    st0 = ggml_backend_meta_buffer_get_simple_tensor(t, 0, false);
    st1 = ggml_backend_meta_buffer_get_simple_tensor(t, 1, false);
    CHECK(st0 != nullptr && st0->buffer != nullptr);
    CHECK(st1 != nullptr && st1->buffer != nullptr);
    CHECK(p.get_stats(st0->buffer, &s0) && s0.vmm_mapped == 0 && s0.mapped_groups == 0);
    CHECK(p.get_stats(st1->buffer, &s1) && s1.vmm_mapped == 0 && s1.mapped_groups == 0);

    {
        llama_kv_tier_runtime rt;
        CHECK(rt.attach(devs[0], st0->buffer, spec, 1, n_records, 128, 0, false, 8192));
        CHECK(rt.attach(devs[1], st1->buffer, spec, 1, n_records, 128, 0, false, 8192));
        CHECK(p.get_stats(st0->buffer, &s0));
        CHECK(p.get_stats(st1->buffer, &s1));
        CHECK(s0.mapped_groups == 128 && s0.vmm_mapped > 0 && s0.vmm_mapped < s0.vmm_reserved);
        CHECK(s1.mapped_groups == 128 && s1.vmm_mapped > 0 && s1.vmm_mapped < s1.vmm_reserved);
        const size_t res_small_margin = rt.floor_reserve_extra_bytes(devs[0], 128, 8192, 256ll * MiB);
        const size_t res_large_margin = rt.floor_reserve_extra_bytes(devs[0], 128, 8192, 2048ll * MiB);
        CHECK(res_small_margin > res_large_margin);
    }

    // Grow both cards to full n_records and populate Meta tensor with deterministic byte pattern
    CHECK(p.map_groups(st0->buffer, n_records, nullptr));
    CHECK(p.map_groups(st1->buffer, n_records, nullptr));
    std::vector<uint8_t> ref(ggml_nbytes(t));
    for (size_t i = 0; i < ref.size(); ++i) {
        ref[i] = uint8_t((i * 131u + 17u) & 0xFFu);
    }
    ggml_backend_tensor_set(t, ref.data(), 0, ref.size());

    // Asymmetric residency: Card 0 stays Stage 1 full-VRAM, Card 1 cuts over to Stage 3 hybrid!
    llama_kv_tier_cutover_params cp{};
    cp.target_hot_units = 256; // 32 records' strips hot out of 256
    cp.stage_units      = 32;
    cp.sink_units       = 0;
    cp.protect          = 1;
    cp.n_sealed_records = n_records;
    CHECK(p.begin(st1->buffer, &cp));
    bool done = false;
    for (int s = 0; s < 128 && !done; ++s) {
        done = p.step(st1->buffer, 4 * size_t(MiB), n_records, false, nullptr);
    }
    CHECK(done);

    CHECK(p.get_stats(st0->buffer, &s0));
    CHECK(p.get_stats(st1->buffer, &s1));
    CHECK(s0.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && s0.pinned_host_bytes == 0);
    CHECK(s1.stage == LLAMA_KV_TIER_STAGE3_HYBRID && s1.pinned_host_bytes > 0);

    // Byte-exact Meta read-back across asymmetric Stage 1 (Card 0) + Stage 3 (Card 1)
    std::vector<uint8_t> got(ref.size(), 0);
    ggml_backend_tensor_get(t, got.data(), 0, got.size());
    CHECK(std::memcmp(got.data(), ref.data(), ref.size()) == 0);

    // Clean Stage 3 -> Stage 1 reset via Meta buffer clear
    ggml_backend_buffer_clear(mbuf, 0);
    CHECK(p.get_stats(st1->buffer, &s1));
    CHECK(s1.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && s1.pinned_host_bytes == 0);

    ggml_backend_buffer_free(mbuf);
    ggml_free(ctx);
    printf("    PASS: test_cuda_2card_meta_kv_tier\n");
}

static void test_cuda_ceiling_lifecycle(const cuda_tier_procs & p) {
    printf("[B6] M1-R4/M2-R4 CUDA runtime ceiling (<128 groups) across attach(), ensure_groups(), Stage 2/3, and reset()\n");
    const uint32_t h_local = 2;
    const size_t   rb      = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4);
    const size_t   stride  = rb * h_local;
    const uint32_t n_records = 256;
    const int64_t  ceil_cells = 99 * 128; // 12,672 cells = 99 groups (< 128 default boot groups!)
    const llama_kv_tier_spec spec = llama_kv_tier_spec_qsa(h_local, stride);

    ggml_backend_buffer_type_t buft = llama_kv_tier_get_buffer_type(p.dev, spec);
    CHECK(buft != nullptr);
    ggml_init_params gp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, int64_t(stride), n_records);
    ggml_set_name(t, "cache_sj_kvarn_l0");

    // Defer boot pages, allocate, then attach with base init_groups=128 and ceiling=99 groups -> MUST map ONLY 99!
    p.first_ranges(nullptr, nullptr, -2);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    p.first_ranges(nullptr, nullptr, -1);
    CHECK(buf != nullptr);

    llama_kv_tier_runtime rt;
    CHECK(rt.attach(p.dev, buf, spec, 1, n_records, 128, ceil_cells, true, 4096));
    llama_kv_tier_stats st{};
    CHECK(p.get_stats(buf, &st));
    CHECK(st.mapped_groups == 99);

    // M1-R4: Stage 1 ensure_groups(100) MUST reject because 100 groups > 99-group ceiling even with ample VRAM!
    CHECK(!rt.ensure_groups(100, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.mapped_groups == 99);

    // Cut over to Stage 2 -> verify Stage 2 ensure_groups(120) does NOT extend VMM past 99 groups (urgent-drains to Stage 3)!
    llama_kv_tier_cutover_params cp{};
    cp.target_hot_units = 256; // 1,024 cells <= 12,672 ceiling
    cp.stage_units      = 32;
    cp.sink_units       = 0;
    cp.protect          = 1;
    cp.n_sealed_records = 99;
    CHECK(p.begin(buf, &cp));
    CHECK(rt.ensure_groups(120, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);

    // M2-R4: reset(128) MUST re-apply the 99-group per-entry ceiling (NOT remap 128 groups)!
    CHECK(rt.reset(128, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    CHECK(st.mapped_groups == 99);
    CHECK(st.pinned_host_bytes == 0);

    // H1-R5 (non-paged restore crossing explicit ceiling): after reset to Stage 1 (99 groups),
    // evaluate() with projected n_rec=192 (> 99) transitions cleanly to Stage 3 hybrid so ensure_groups(192)
    // and contiguous tensor_set/tensor_get succeed byte-exact!
    const int64_t kv_cells = int64_t(n_records) * 128;
    CHECK(rt.evaluate(kv_cells, kv_cells, /*n_sealed=*/0, /*groups_needed=*/192, 1, 2048, 128, 4096, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
    CHECK(rt.ensure_groups(192, nullptr));
    {
        std::vector<uint8_t> ref(192 * stride), got(192 * stride, 0);
        for (size_t i = 0; i < ref.size(); ++i) {
            ref[i] = uint8_t((i * 73u + 11u) & 0xFFu);
        }
        ggml_backend_tensor_set(t, ref.data(), 0, ref.size());
        ggml_backend_tensor_get(t, got.data(), 0, got.size());
        CHECK(std::memcmp(got.data(), ref.data(), ref.size()) == 0);
    }

    // H1-R5 (paged restore crossing explicit ceiling): reset to Stage 1 (99 groups), then evaluate projected
    // max physical record ID (256 > 99) for scattered paged restore, verify ensure_groups(256) and byte-exact R/W!
    CHECK(rt.reset(128, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && st.mapped_groups == 99);
    CHECK(rt.evaluate(kv_cells, kv_cells, /*n_sealed=*/0, /*groups_needed=*/256, 1, 2048, 128, 4096, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
    CHECK(rt.ensure_groups(256, nullptr));
    {
        std::vector<uint8_t> rec_ref(stride), rec_got(stride, 0);
        const uint32_t scattered[3] = { 0u, 150u, 255u };
        for (uint32_t phys : scattered) {
            for (size_t i = 0; i < stride; ++i) {
                rec_ref[i] = uint8_t(((phys + 1u) * 37u + i * 19u) & 0xFFu);
            }
            ggml_backend_tensor_set(t, rec_ref.data(), size_t(phys) * stride, stride);
            ggml_backend_tensor_get(t, rec_got.data(), size_t(phys) * stride, stride);
            CHECK(std::memcmp(rec_got.data(), rec_ref.data(), stride) == 0);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    printf("    PASS: test_cuda_ceiling_lifecycle\n");
}

static void kv_tier_test_fill_tensor(ggml_tensor * tensor, void *) {
    std::mt19937 gen(std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.05f);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (auto & v : tmp) { v = dis(gen); }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static llama_model * kv_tier_make_tiny_gpu_model() {
    constexpr uint32_t n_vocab = 64, head_dim = 256, n_layer = 2;
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(LLM_ARCH_LLAMA, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(8192));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            2 * head_dim);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(512));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        std::vector<std::string> tokens(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) { tokens[i] = "t" + std::to_string(i); }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_init_from_user(meta, kv_tier_test_fill_tensor, nullptr, mp);
    gguf_free(meta);
    if (model) { // the maker of tensors also gives the optional biases on K: rows of 6-bit values are refused with them
        for (auto & l : model->layers) { l.wk_b = l.bk = nullptr; }
    }
    return model;
}

static bool kv_tier_decode_seq(llama_context * ctx, llama_seq_id seq_id, int n_tokens, int pos0 = 0, int tok_offset = 0) {
    constexpr int chunk = 256;
    for (int p = 0; p < n_tokens; p += chunk) {
        const int cur = std::min(chunk, n_tokens - p);
        llama_batch batch = llama_batch_init(cur, 0, 1);
        for (int i = 0; i < cur; ++i) {
            batch.token[i]     = llama_token((tok_offset + pos0 + p + i) % 64);
            batch.pos[i]       = pos0 + p + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq_id;
            batch.logits[i]    = (p + i + 1 == n_tokens) ? 1 : 0;
        }
        batch.n_tokens = cur;
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return false;
        }
    }
    return true;
}

static bool kv_tier_decode_exact_sealed_groups(
        llama_context * ctx, llama_kv_cache * kv, llama_seq_id seq_id, uint32_t target_groups,
        int & next_pos_out, int tok_offset = 0) {
    // sink=128, tail=256, tail_max=0, group=128: a 1-token microbatch starting at pos = 384 + target_groups * 128
    // seals exact target_groups records (B = 128 + target_groups * 128)!
    const int boundary = 384 + int(target_groups) * 128;
    if (!kv_tier_decode_seq(ctx, seq_id, boundary, 0, tok_offset)) {
        return false;
    }
    if (!kv_tier_decode_seq(ctx, seq_id, 1, boundary, tok_offset)) {
        return false;
    }
    next_pos_out = boundary + 1;
    return kv->get_sj_kvarn_sealed_end(seq_id) == 128u + target_groups * 128u;
}

static bool kv_tier_all_stage1(const llama_kv_tier_runtime & rt) {
    if (rt.get_entries().empty()) {
        return false;
    }
    for (const auto & e : rt.get_entries()) {
        if (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
            return false;
        }
    }
    return true;
}

static bool kv_tier_all_stage3(const llama_kv_tier_runtime & rt) {
    if (rt.get_entries().empty()) {
        return false;
    }
    for (const auto & e : rt.get_entries()) {
        if (e.stage != LLAMA_KV_TIER_STAGE3_HYBRID) {
            return false;
        }
    }
    return true;
}

static std::vector<float> kv_tier_copy_logits(llama_context * ctx, int n_vocab) {
    const float * l = llama_get_logits_ith(ctx, -1);
    if (!l) {
        return {};
    }
    return std::vector<float>(l, l + n_vocab);
}

static float kv_tier_max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return 1e9f;
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 1e9f;
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static void test_cuda_kv_cache_state_restore(const cuda_tier_procs &) {
    printf("[B7] H1-R5/H1-R6/M1-R6/M2-R6/M3-R7/M1-R8 real llama_kv_cache serialized state_read/write, seq_cp(), & idle compress\n");
    constexpr int n_vocab = 64;
    llama_model * model = kv_tier_make_tiny_gpu_model();
    CHECK(model != nullptr);
    if (!model) {
        return;
    }

    auto make_ctx = [&](uint32_t n_ctx, uint32_t n_seq_max, bool unified, uint32_t tail_max = 0, int32_t kv_tier_mode = 1) -> llama_context * {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx                 = n_ctx;
        cp.n_batch               = 256;
        cp.n_ubatch              = 256;
        cp.n_seq_max             = n_seq_max;
        cp.n_parallel            = n_seq_max;
        cp.kv_unified            = unified;
        cp.kv_tier_mode          = kv_tier_mode;
        cp.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.sj_kvarn_bits_k       = 4;
        cp.sj_kvarn_bits_v       = 4;
        cp.sj_kvarn_sink         = 128;
        cp.sj_kvarn_tail         = 256;
        cp.sj_kvarn_tail_max     = tail_max;
        cp.sj_kvarn_staging_type = GGML_TYPE_TQ6_0; // H1-R7: independent F16 sink requires TQ6_0 staging
        cp.sj_kvarn_sink_type    = GGML_TYPE_F16;
        return llama_init_from_model(model, cp);
    };

    // 0. Auto-only-when-needed GPU proof: tiny 4K KV cache fits cleanly in VRAM -> --kv-tier auto & off MUST stay inactive!
    {
        llama_context * auto_ctx = make_ctx(4096, 1, false, 0, /*kv_tier_mode=*/0);
        CHECK(auto_ctx != nullptr);
        if (auto_ctx) {
            auto * kv_auto = dynamic_cast<llama_kv_cache *>(llama_get_memory(auto_ctx));
            CHECK(kv_auto != nullptr && !kv_auto->get_kv_tier().active());
            llama_free(auto_ctx);
        }
        llama_context * off_ctx = make_ctx(4096, 1, false, 0, /*kv_tier_mode=*/2);
        CHECK(off_ctx != nullptr);
        if (off_ctx) {
            auto * kv_off = dynamic_cast<llama_kv_cache *>(llama_get_memory(off_ctx));
            CHECK(kv_off != nullptr && !kv_off->get_kv_tier().active());
            llama_free(off_ctx);
        }
    }

    // 1. Non-paged save/restore crossing explicit ceiling (6 sealed groups restored into 4-group ceiling cache;
    //    floor 128 + sink 128 + tail 256 = 512 == 4*128 ceiling -> feasible!)
    {
        llama_context * src = make_ctx(4096, 1, false);
        CHECK(src != nullptr);
        if (src) {
            auto * kv_src = dynamic_cast<llama_kv_cache *>(llama_get_memory(src));
            int next_pos = 0;
            CHECK(kv_src != nullptr && kv_tier_decode_exact_sealed_groups(src, kv_src, 0, 6, next_pos, /*tok_offset=*/5));
            const size_t sz = llama_state_seq_get_size(src, 0);
            CHECK(sz > 0);
            std::vector<uint8_t> blob(sz);
            CHECK(llama_state_seq_get_data(src, blob.data(), blob.size(), 0) == sz);
            CHECK(kv_tier_decode_seq(src, 0, 1, next_pos, /*tok_offset=*/5));
            CHECK(kv_src != nullptr && kv_tier_all_stage1(kv_src->get_kv_tier()));
            const std::vector<float> ref_logits = kv_tier_copy_logits(src, n_vocab);

            llama_context * dst = make_ctx(4096, 1, false);
            CHECK(dst != nullptr);
            if (dst) {
                auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(dst));
                CHECK(kv != nullptr && kv->get_kv_tier().active());
                if (kv && kv->get_kv_tier().active()) {
                    // Explicit 4-group ceiling (512 cells), floor 128: restoring 6 groups MUST cut over to Stage 3!
                    kv->get_kv_tier().set_test_overrides(4 * 128, 128);
                    CHECK(kv->get_kv_tier().reset(4));
                    const size_t got = llama_state_seq_set_data(dst, blob.data(), blob.size(), 0);
                    CHECK(got == sz);
                    CHECK(kv->get_sj_kvarn_sealed_end(0) == 128u + 6u * 128u);
                    CHECK(kv_tier_all_stage3(kv->get_kv_tier()));
                    CHECK(kv_tier_decode_seq(dst, 0, 1, next_pos, /*tok_offset=*/5));
                    CHECK(kv_tier_max_abs_diff(kv_tier_copy_logits(dst, n_vocab), ref_logits) < 1e-3f);
                }
                llama_free(dst);
            }
            llama_free(src);
        }
    }

    // 2. Paged save/restore: (a) under-ceiling restore with host RAM vetoed (H1-R6),
    //    (b) fragmented over-ceiling restore with distinct token streams & logit parity (H1-R5 + M2-R7 + M1-R8),
    //    and (c) seq_cp() shared physical records (M2-R6)!
    {
        std::vector<uint8_t> blob_1g, blob_4g;
        std::vector<float> ref_logits_4g, ref_logits_surv;
        int pos_1g = 0, pos_4g = 0;
        {
            llama_context * gen = make_ctx(4096, 2, true);
            CHECK(gen != nullptr);
            if (gen) {
                auto * kv_gen = dynamic_cast<llama_kv_cache *>(llama_get_memory(gen));
                CHECK(kv_gen != nullptr && kv_tier_decode_exact_sealed_groups(gen, kv_gen, 0, 1, pos_1g, /*tok_offset=*/11));
                const size_t sz_1g = llama_state_seq_get_size(gen, 0);
                CHECK(sz_1g > 0);
                blob_1g.resize(sz_1g);
                CHECK(sz_1g > 0 && llama_state_seq_get_data(gen, blob_1g.data(), blob_1g.size(), 0) == sz_1g);

                CHECK(kv_tier_decode_exact_sealed_groups(gen, kv_gen, 1, 4, pos_4g, /*tok_offset=*/17));
                const size_t sz_4g = llama_state_seq_get_size(gen, 1);
                CHECK(sz_4g > 0);
                blob_4g.resize(sz_4g);
                CHECK(sz_4g > 0 && llama_state_seq_get_data(gen, blob_4g.data(), blob_4g.size(), 1) == sz_4g);
                // Capture reference post-restore logits for blob_4g (distinct token stream tok_offset=17)
                CHECK(kv_tier_decode_seq(gen, 1, 1, pos_4g, /*tok_offset=*/17));
                CHECK(kv_gen != nullptr && kv_tier_all_stage1(kv_gen->get_kv_tier()));
                ref_logits_4g = kv_tier_copy_logits(gen, n_vocab);
                llama_free(gen);
            }
        }
        // Independent Stage-1 reference context for Case 2b's surviving seq 1 (distinct token stream tok_offset=33)
        {
            llama_context * ref_s = make_ctx(4096, 1, false);
            CHECK(ref_s != nullptr);
            if (ref_s) {
                auto * kv_ref = dynamic_cast<llama_kv_cache *>(llama_get_memory(ref_s));
                int ps = 0;
                CHECK(kv_ref != nullptr && kv_tier_decode_exact_sealed_groups(ref_s, kv_ref, 0, 2, ps, /*tok_offset=*/33));
                CHECK(kv_tier_decode_seq(ref_s, 0, 1, ps, /*tok_offset=*/33));
                CHECK(kv_ref != nullptr && kv_tier_all_stage1(kv_ref->get_kv_tier()));
                ref_logits_surv = kv_tier_copy_logits(ref_s, n_vocab);
                llama_free(ref_s);
            }
        }

        // (a) H1-R6 under-ceiling paged restore with host RAM vetoed:
        //     seq 0 occupies exact 3 groups (0..2), ceiling = 4 groups (512 cells), host_avail = 0 (VETOED!).
        //     Restoring 1-group blob into seq 1 requires physical ID 3 -> 4 groups <= 4 ceiling -> MUST SUCCEED in Stage 1!
        {
            llama_context * dst = make_ctx(4096, 2, true);
            CHECK(dst != nullptr && !blob_1g.empty());
            if (dst && !blob_1g.empty()) {
                auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(dst));
                CHECK(kv != nullptr && kv->sj_kvarn_is_paged() && kv->get_kv_tier().active());
                if (kv && kv->get_kv_tier().active()) {
                    kv->get_kv_tier().set_test_overrides(4 * 128, 128, /*host_avail_override=*/0);
                    CHECK(kv->get_kv_tier().reset(4));
                    int p0 = 0;
                    CHECK(kv_tier_decode_exact_sealed_groups(dst, kv, 0, 3, p0, /*tok_offset=*/3)); // 3 sealed groups (IDs 0, 1, 2)
                    const size_t got = llama_state_seq_set_data(dst, blob_1g.data(), blob_1g.size(), 1);
                    CHECK(got == blob_1g.size());
                    CHECK(kv->get_sj_kvarn_sealed_end(1) == 128u + 1u * 128u);
                    CHECK(!kv->get_kv_tier().any_hybrid());
                    CHECK(kv_tier_decode_seq(dst, 0, 1, p0, /*tok_offset=*/3));
                    CHECK(kv_tier_decode_seq(dst, 1, 1, pos_1g, /*tok_offset=*/11));
                }
                llama_free(dst);
            }
        }

        // (b) H1-R5 + M2-R7 + M1-R8 fragmented paged restore crossing ceiling WITHOUT shrinking beneath live records:
        //     ceiling = 4 groups from start. seq 0 (tok_offset=7) seals 2 groups (0, 1), seq 1 (tok_offset=33) seals 2 groups (2, 3) -> hw = 4 <= 4!
        //     Remove seq 0 so free_stack is fragmented (0, 1 on top of 4, 5, ...) while seq 1 stays live in (2, 3).
        //     Restore 4-group blob (tok_offset=17) into seq 0 -> pops 0, 1, 4, 5 -> projected need = 6 > 4 -> Stage 3!
        //     Verify explicit Stage 3 transition AND logit parity against independent references for BOTH restored seq 0 & surviving seq 1!
        {
            llama_context * dst = make_ctx(4096, 2, true);
            CHECK(dst != nullptr && !blob_4g.empty());
            if (dst && !blob_4g.empty()) {
                auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(dst));
                CHECK(kv != nullptr && kv->sj_kvarn_is_paged() && kv->get_kv_tier().active());
                if (kv && kv->get_kv_tier().active()) {
                    kv->get_kv_tier().set_test_overrides(4 * 128, 128);
                    CHECK(kv->get_kv_tier().reset(4));
                    int p0 = 0, p1 = 0;
                    CHECK(kv_tier_decode_exact_sealed_groups(dst, kv, 0, 2, p0, /*tok_offset=*/7));  // IDs 0, 1
                    CHECK(kv_tier_decode_exact_sealed_groups(dst, kv, 1, 2, p1, /*tok_offset=*/33)); // IDs 2, 3 (hw=4 <= 4!)
                    CHECK(!kv->get_kv_tier().any_hybrid());
                    llama_memory_seq_rm(llama_get_memory(dst), 0, -1, -1); // fragments free list; seq 1 stays live at 2, 3
                    const size_t got = llama_state_seq_set_data(dst, blob_4g.data(), blob_4g.size(), 0);
                    CHECK(got == blob_4g.size());
                    CHECK(kv->get_sj_kvarn_sealed_end(0) == 128u + 4u * 128u);
                    CHECK(kv->get_sj_kvarn_sealed_end(1) == 128u + 2u * 128u);
                    CHECK(kv_tier_all_stage3(kv->get_kv_tier()));
                    CHECK(kv_tier_decode_seq(dst, 0, 1, pos_4g, /*tok_offset=*/17));
                    CHECK(kv_tier_max_abs_diff(kv_tier_copy_logits(dst, n_vocab), ref_logits_4g) < 1e-3f);
                    CHECK(kv_tier_decode_seq(dst, 1, 1, p1, /*tok_offset=*/33));
                    CHECK(kv_tier_max_abs_diff(kv_tier_copy_logits(dst, n_vocab), ref_logits_surv) < 1e-3f);
                }
                llama_free(dst);
            }
        }

        // (c) M2-R6 shared seq_cp() paged records MUST NOT trigger premature cutover:
        //     seq 0 seals exact 3 groups (0..2), ceiling = 4 groups. After seq_cp(0 -> 1), logical sum is 6 > 4
        //     but physical extent is still 3 <= 4 -> kv_tier_evaluate_live(0) MUST keep Stage 1 (no hybrid cutover)!
        {
            llama_context * dst = make_ctx(4096, 2, true);
            CHECK(dst != nullptr);
            if (dst) {
                auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(dst));
                CHECK(kv != nullptr && kv->sj_kvarn_is_paged() && kv->get_kv_tier().active());
                if (kv && kv->get_kv_tier().active()) {
                    kv->get_kv_tier().set_test_overrides(4 * 128, 128);
                    CHECK(kv->get_kv_tier().reset(4));
                    int p0 = 0;
                    CHECK(kv_tier_decode_exact_sealed_groups(dst, kv, 0, 3, p0, /*tok_offset=*/21)); // exact 3 sealed groups (0..2)
                    llama_memory_seq_cp(llama_get_memory(dst), 0, 1, -1, -1);
                    CHECK(kv->get_sj_kvarn_sealed_end(0) == 128u + 3u * 128u);
                    CHECK(kv->get_sj_kvarn_sealed_end(1) == 128u + 3u * 128u);
                    CHECK(kv->kv_tier_evaluate_live(0));
                    CHECK(!kv->get_kv_tier().any_hybrid());
                }
                llama_free(dst);
            }
        }
    }

    // 3. M3-R7 + M1-R8: Idle compression crossing explicit ceiling transitions cleanly to Stage 3 hybrid!
    //    tail=256, tail_max=1024 -> window=1024, floor=128, sink=128 -> min_cells = 1280 (10 groups == ceiling).
    //    Decoding 1920 tokens leaves 7 sealed groups (<= 10, Stage 1); idle compress seals to 12 (> 10 -> Stage 3)!
    {
        llama_context * dst = make_ctx(4096, 1, false, /*tail_max=*/1024);
        CHECK(dst != nullptr);
        if (dst) {
            auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(dst));
            CHECK(kv != nullptr && kv->get_kv_tier().active());
            if (kv && kv->get_kv_tier().active()) {
                kv->get_kv_tier().set_test_overrides(10 * 128, 128);
                CHECK(kv->get_kv_tier().reset(10));
                CHECK(kv_tier_decode_seq(dst, 0, 1920, 0, /*tok_offset=*/29));
                CHECK(kv->get_sj_kvarn_sealed_end(0) <= 128u + 10u * 128u);
                CHECK(!kv->get_kv_tier().any_hybrid());
                const int32_t irc = kv->compress_sj_kvarn_idle(dst, 0, 1920);
                CHECK(irc == 1);
                CHECK(kv->get_sj_kvarn_sealed_end(0) == 128u + 12u * 128u);
                CHECK(kv_tier_all_stage3(kv->get_kv_tier()));
                CHECK(kv_tier_decode_seq(dst, 0, 1, 1920, /*tok_offset=*/29));
            }
            llama_free(dst);
        }
    }

    llama_model_free(model);
    printf("    PASS: test_cuda_kv_cache_state_restore\n");
}

// [B8] >64 MiB multi-chunk cudaHostRegister boundary regression (live 200K Qwen 27B cutover crash):
// Exercises a >70 MiB kv_tier buffer (2x 64 MiB cudaHostRegister chunks when chunked_pin is active)
// with records physically straddling the 64 MiB boundary:
//   Phase 1: Stage 1 -> Stage 2 D2H evacuation across the 64 MiB boundary + Stage 3 readback +
//            real production LSA-strip GPU UVA kernel resolve verifying every head's repacked bytes!
//   Phase 2: Reset -> partial Stage 1 map (< boundary_rec) -> Stage 2 host writes across boundary ->
//            extend_s2_vmm() H2D mirror across the exact 64 MiB boundary + direct device VMM readback!
static void test_cuda_chunked_64m_boundary(const cuda_tier_procs & p) {
    printf("[B8] >64 MiB chunked_pin (2x 64 MiB cudaHostRegister chunks) D2H/H2D/UVA boundary regression\n");
    constexpr uint32_t n_records = 280; // 280 * 140,288 B = 39.28 MiB/layer -> 78.56 MiB total (> 64 MiB chunk!)
    const uint32_t heads = 4;
    const size_t stride = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4) * heads; // 140,288 B production LSA 4/4 stride
    const size_t head_rec = stride / heads;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_strip(heads, stride);

    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    ggml_init_params gip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(gip);
    ggml_tensor * t0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    ggml_tensor * t1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);

    // Layer 1 starts at align_up(n_records * stride, 256) (~39.28 MiB); byte 64 MiB falls inside Layer 1 at boundary_rec!
    const size_t l1_off = (size_t(n_records) * stride + 255u) & ~size_t(255u);
    const uint32_t boundary_rec = uint32_t(((size_t(64) << 20) - l1_off) / stride);
    CHECK(boundary_rec > 2u && boundary_rec + 4u < n_records);

    std::vector<uint8_t> rec_a(stride), rec_b(stride), rec_c(stride);
    fill_deterministic(rec_a, 0x6401u);
    fill_deterministic(rec_b, 0x6402u);
    fill_deterministic(rec_c, 0x6403u);

    // --- Phase 1: Full Stage 1 -> Stage 2 D2H evacuation + Stage 3 LSA-strip GPU UVA resolve ---
    CHECK(p.map_groups(buf, n_records, nullptr));
    ggml_backend_tensor_set(t1, rec_a.data(), size_t(boundary_rec - 1) * stride, stride);
    ggml_backend_tensor_set(t1, rec_b.data(), size_t(boundary_rec)     * stride, stride);
    ggml_backend_tensor_set(t1, rec_a.data(), size_t(boundary_rec + 1) * stride, stride);
    ggml_backend_tensor_set(t0, rec_b.data(), size_t(10)               * stride, stride);

    llama_kv_tier_cutover_params cp{};
    cp.target_hot_units = 64;
    cp.stage_units      = 16;
    cp.sink_units       = 8;
    cp.protect          = 1;
    cp.admit_2hit       = false;
    cp.n_sealed_records = n_records;
    CHECK(p.begin(buf, &cp));

    llama_kv_tier_stats st{};
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
    CHECK(st.pinned_host_bytes > (size_t(64) << 20));
    if (!st.chunked_pin) {
        printf("    NOTE: chunked_pin unavailable on this platform/runtime (fell back to cudaHostAlloc); running boundary checks anyway\n");
    }

    // Drain ALL 78.6 MiB in 32 MiB quanta across the exact 64 MiB cudaHostRegister chunk boundary!
    bool done = false;
    int steps = 0;
    while (!done && steps < 32) {
        done = p.step(buf, size_t(32) << 20, n_records, false, nullptr);
        ++steps;
    }
    CHECK(done);
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);

    // Verify byte-exact host readback on BOTH sides of AND straddling the exact 64 MiB boundary!
    std::vector<uint8_t> got(stride, 0);
    ggml_backend_tensor_get(t1, got.data(), size_t(boundary_rec - 1) * stride, stride);
    CHECK(std::memcmp(got.data(), rec_a.data(), stride) == 0);
    ggml_backend_tensor_get(t1, got.data(), size_t(boundary_rec) * stride, stride);
    CHECK(std::memcmp(got.data(), rec_b.data(), stride) == 0);
    ggml_backend_tensor_get(t1, got.data(), size_t(boundary_rec + 1) * stride, stride);
    CHECK(std::memcmp(got.data(), rec_a.data(), stride) == 0);

    // Verify REAL production LSA-strip GPU UVA kernel resolve across the 64 MiB boundary for EVERY head!
    const int32_t pick_units[3] = {
        int32_t((boundary_rec - 1) * 8u + 1u),
        int32_t(boundary_rec * 8u + 4u),
        int32_t((boundary_rec + 1) * 8u + 7u),
    };
    int32_t tbl[3] = { -1, -1, -1 };
    const size_t unit_bytes = size_t(spec.heads_local) * spec.unit_head_bytes;
    std::vector<uint8_t> uout(3 * unit_bytes, 0);
    CHECK(p.test_resolve(buf, t1, pick_units, nullptr, 3, tbl, uout.data(), unit_bytes));
    const uint8_t * exp_recs[3] = { rec_a.data(), rec_b.data(), rec_a.data() };
    for (int k = 0; k < 3; ++k) {
        CHECK(tbl[k] >= 0); // Must resolve into device hot slot (never CPU fallback)!
        const uint32_t sub = uint32_t(pick_units[k]) % 8u;
        for (uint32_t h = 0; h < heads; ++h) {
            const uint8_t * hsrc = exp_recs[k] + h * head_rec;
            const uint8_t * ugot = uout.data() + size_t(k) * unit_bytes + size_t(h) * spec.unit_head_bytes;
            constexpr size_t STRIP     = 2048;
            constexpr size_t v_payload = 128 * 128; // 16384
            constexpr size_t k_tok     = v_payload + 16384 + 4 * 256;
            constexpr size_t v_scale   = k_tok + 2 * 128 + 2 * 256;
            constexpr size_t v_zero    = v_scale + 2 * 128;
            CHECK(std::memcmp(ugot,              hsrc + sub * STRIP,             STRIP) == 0);
            CHECK(std::memcmp(ugot + STRIP,      hsrc + v_payload + sub * STRIP, STRIP) == 0);
            CHECK(std::memcmp(ugot + 2 * STRIP,  hsrc + k_tok + sub * 32,        32)    == 0);
            CHECK(std::memcmp(ugot + 2*STRIP+32, hsrc + v_scale + sub * 32,      32)    == 0);
            CHECK(std::memcmp(ugot + 2*STRIP+64, hsrc + v_zero + sub * 32,       32)    == 0);
        }
    }

    // --- Phase 2: Stage 2 H2D extend_s2_vmm() boundary splitting + direct device VMM verification ---
    const uint32_t init_g = boundary_rec - 2u;
    CHECK(p.reset(buf, init_g, nullptr));
    llama_kv_tier_cutover_params cp2 = cp;
    cp2.n_sealed_records = init_g;
    CHECK(p.begin(buf, &cp2));
    // Write authoritative host records spanning [boundary_rec - 1 .. boundary_rec + 1] while unmapped in VMM!
    ggml_backend_tensor_set(t1, rec_c.data(), size_t(boundary_rec - 1) * stride, stride);
    ggml_backend_tensor_set(t1, rec_b.data(), size_t(boundary_rec)     * stride, stride);
    ggml_backend_tensor_set(t1, rec_c.data(), size_t(boundary_rec + 1) * stride, stride);
    // Extend Stage 2 VMM across the exact 64 MiB host chunk boundary -> H2D mirror MUST split cleanly!
    CHECK(p.extend_s2_vmm(buf, boundary_rec + 2u, nullptr));
    // Independently read device-VMM directly (bypassing host_cpu!) to prove H2D bytes arrived bit-exact!
    std::vector<uint8_t> vmm_got(stride, 0);
    CHECK(p.test_read_vmm(buf, t1, boundary_rec - 1u, vmm_got.data(), stride));
    CHECK(std::memcmp(vmm_got.data(), rec_c.data(), stride) == 0);
    CHECK(p.test_read_vmm(buf, t1, boundary_rec,      vmm_got.data(), stride));
    CHECK(std::memcmp(vmm_got.data(), rec_b.data(), stride) == 0);
    CHECK(p.test_read_vmm(buf, t1, boundary_rec + 1u, vmm_got.data(), stride));
    CHECK(std::memcmp(vmm_got.data(), rec_c.data(), stride) == 0);

    CHECK(p.reset(buf, 8u, nullptr));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    printf("    PASS: test_cuda_chunked_64m_boundary (host=%.1f MiB, chunked_pin=%d, boundary_rec=%u, steps=%d)\n",
            double(st.pinned_host_bytes) / double(MiB), st.chunked_pin ? 1 : 0, boundary_rec, steps);
}

static void test_ub_headroom_and_stage1_priority() {
    printf("[A7] Dynamic ub headroom protection, fit headroom, revalidation, Meta 2-card, and 8/10/12/16/24 GB caps\n");
    constexpr int64_t total_24g  = 24111ll * MiB;
    constexpr int64_t rec_bytes  = 8ll * 140288ll; // 8 full-attn layers * 4 KV heads * 128-cell SJ-KVaRN 4/4 record
    constexpr int64_t n_recs_262 = 1980;           // ~262K ctx (~2,157 MiB body)
    constexpr int64_t mapped_16k = 144ll * MiB;    // 128 boot groups
    constexpr int64_t peak_extra = 540ll * MiB;
    constexpr size_t  cushion    = size_t(192) << 20;
    constexpr size_t  base_24g   = size_t(751) << 20; // 24111 - 23552 + 192 MiB
    constexpr size_t  comp_512   = size_t(700) << 20;
    constexpr size_t  comp_1024  = size_t(1300) << 20;
    constexpr size_t  comp_2048  = size_t(2650) << 20;

    // 1. Boot-time fit_headroom (llama_kv_tier_fit_headroom):
    //    - 5.4 bpw @ 262K: 4,646 boot free, 1,024 margin, 2,016 unmapped -> 1,606 MiB (< 3,072 => ub 1024)
    //    - 4.4 bpw @ 262K: 7,684 boot free, 1,024 margin, 2,016 unmapped -> 4,644 MiB (>= 3,072 => ub 2048 kept!)
    //    - 4.4 bpw @ 1M (genuinely tiered: unmapped 8,500 > raw 6,660): deducts 1,024 floor reserve -> 5,636 MiB (>= 3,072 => ub 2048 ceiling kept!)
    //    - 5.4 bpw @ 1M (genuinely tiered: unmapped 8,500 > raw 3,622): deducts 1,024 floor reserve -> 2,598 MiB (< 3,072 => ub 1024)
    {
        const size_t margin = size_t(1024) << 20;
        const size_t unmap_262 = size_t(2016) << 20;
        const size_t unmap_1m  = size_t(8500) << 20;
        CHECK(llama_kv_tier_fit_headroom(size_t(4646) << 20, margin, unmap_262) == (size_t(1606) << 20));
        CHECK(llama_kv_tier_fit_headroom(size_t(7684) << 20, margin, unmap_262) == (size_t(4644) << 20));
        CHECK(llama_kv_tier_fit_headroom(size_t(7684) << 20, margin, unmap_1m)  == (size_t(5636) << 20));
        CHECK(llama_kv_tier_fit_headroom(size_t(4646) << 20, margin, unmap_1m)  == (size_t(2598) << 20));
        CHECK(llama_kv_tier_fit_headroom(size_t(4646) << 20, margin, 0)         == (size_t(3622) << 20));
        CHECK(llama_kv_tier_fit_headroom(size_t(1024) << 20, margin, unmap_262) == 0);
    }

    // 2. 24 GB Stage 1 @ 262K: decision-level ub_select_headroom + llama_kv_tier_step consistency
    {
        llama_kv_tier_ub_headroom_in in;
        in.stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        in.total_vram_bytes         = total_24g;
        in.baseline_free_bytes      = 4600ll * MiB;
        in.reserve_bytes            = 1024ll * MiB;
        in.hysteresis_bytes         = 256ll * MiB;
        in.total_records            = n_recs_262;
        in.record_cells             = 128;
        in.record_bytes_total       = rec_bytes;
        in.n_layers                 = 8;
        in.vmm_page_bytes           = 2ll * MiB;
        in.vmm_mapped_bytes         = mapped_16k;
        in.vmm_page_rounding_bytes  = 8ll * MiB;
        in.cutover_peak_extra_bytes = peak_extra;
        in.next_vmm_growth_bytes    = 16ll * MiB;
        in.projected_growth_bytes   = 16ll * MiB;
        in.n_sealed_records         = 128;
        in.in_place_codec           = false;

        const auto out = llama_kv_tier_ub_headroom(in);
        CHECK(out.eff_reserve_bytes == 1024ll * MiB);
        CHECK(out.max_remaining_vmm_bytes > 1950ll * MiB && out.max_remaining_vmm_bytes < 2100ll * MiB);
        // R2-H2: min_headroom MUST include next_vmm_growth (16 MiB) + peak_extra (540 MiB) + repacked_runway (>= 256 MiB)
        // matching llama_kv_tier_step() proactive_growth exact trigger (>= 1,836 MiB)!
        CHECK(out.min_headroom_bytes >= 1024ll * MiB + peak_extra + 16ll * MiB + 256ll * MiB);
        CHECK(out.full_stage1_headroom_bytes == 1024ll * MiB + out.max_remaining_vmm_bytes);

        // R5-H2 regression check: shared Stage 1 logical growth helper parity with evaluate()!
        // With 100 sealed, 100 last_sealed, 128 mapped (clamped_need=128), 0 VMM growth:
        // logical growth MUST equal (128 - 100) * rec_bytes = 28 * rec_bytes (matching evaluate()), NOT 0!
        CHECK(llama_kv_tier_stage1_logical_growth(100u, 100u, 128u, rec_bytes, 0) == 28ll * rec_bytes);
        // With delta_sealed = 32 > pending_recs = 0: logical growth MUST equal 32 * rec_bytes!
        CHECK(llama_kv_tier_stage1_logical_growth(132u, 100u, 132u, rec_bytes, 0) == 32ll * rec_bytes);
        // With 0 sealed, 0 last_sealed, 0 clamped_need, 0 VMM growth: logical growth == 0!
        CHECK(llama_kv_tier_stage1_logical_growth(0u, 0u, 0u, rec_bytes, 0) == 0);

        // R5-H1 regression check: per-stream batch pending token allocator skips inactive streams!
        {
            const std::vector<uint32_t> s2s = { 0u, 1u, 2u, 3u };
            const std::vector<uint32_t> sn  = { 10000u, 50000u, 0u, 0u };
            // Batch targeting ONLY seq 0 (2048 tokens): streams 1..3 MUST receive 0 tokens!
            const uint32_t seq_p[4] = { 2048u, 0u, 0u, 0u };
            const auto sp = llama_kv_tier_stream_pending_tokens(4u, s2s, sn, 2048u, seq_p, 4);
            CHECK(sp.size() == 4 && sp[0] == 2048u && sp[1] == 0u && sp[2] == 0u && sp[3] == 0u);
            // Fallback (seq_pending == nullptr): assigns pending_tokens ONLY to single stream with max N (stream 1), NOT all 4!
            const auto fb = llama_kv_tier_stream_pending_tokens(4u, s2s, sn, 2048u, nullptr, 0);
            CHECK(fb.size() == 4 && fb[0] == 0u && fb[1] == 2048u && fb[2] == 0u && fb[3] == 0u);
        }

        // R3-M1: With 0 sealed records, llama_kv_tier_step() does NOT charge repacked_runway -> neither may ub_headroom!
        auto in_zero_sealed = in;
        in_zero_sealed.n_sealed_records = 0;
        const auto out_z = llama_kv_tier_ub_headroom(in_zero_sealed);
        CHECK(out_z.min_headroom_bytes == 1024ll * MiB + peak_extra + 16ll * MiB);

        // R3-M1: Near-full Stage 1 (max_remaining_vmm = 100 MiB < proactive_slack 812 MiB):
        // when full_stage1 fits at floor, select_headroom & should_revalidate MUST use full_stage1 (~1,280 MiB),
        // NOT min_headroom (~1,836 MiB), matching llama_kv_tier_step() suppressing proactive charges!
        auto in_near_full = in;
        in_near_full.vmm_mapped_bytes = in.total_records * in.record_bytes_total - 80ll * MiB;
        const auto out_nf = llama_kv_tier_ub_headroom(in_near_full);
        CHECK(out_nf.full_stage1_headroom_bytes < out_nf.min_headroom_bytes);
        const auto sel_nf = llama_kv_tier_ub_select_headroom(
                size_t(out_nf.full_stage1_headroom_bytes), size_t(out_nf.min_headroom_bytes), cushion,
                base_24g, comp_512, 0, size_t(2800) << 20, true);
        CHECK(sel_nf.protect_full_stage1);
        CHECK(sel_nf.tier_headroom_bytes == size_t(out_nf.full_stage1_headroom_bytes) + cushion);
        CHECK(!llama_kv_tier_ub_should_revalidate(
                size_t(1600) << 20, size_t(out_nf.full_stage1_headroom_bytes), size_t(out_nf.min_headroom_bytes), true, true, cushion));

        // 5.4 bpw (~5,300 MiB avail): select_headroom protects full Stage 1 -> ub 2048 rejected, ub 1024 accepted!
        constexpr size_t avail_54 = size_t(5300) << 20;
        const auto sel_54 = llama_kv_tier_ub_select_headroom(
                size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), cushion,
                base_24g, comp_512, 0, avail_54, true);
        CHECK(sel_54.protect_full_stage1);
        CHECK(comp_2048 + std::max(base_24g, sel_54.tier_headroom_bytes) >  avail_54);
        CHECK(comp_1024 + std::max(base_24g, sel_54.tier_headroom_bytes) <= avail_54);

        // H3 regression check (floor stays Stage 1 even when avail < comp_512 + full + cushion!):
        // avail = 3,800 MiB, floor = 700 MiB, promoted = 2,000 MiB:
        // floor leaves 3,100 MiB >= full_stage1 (~3,061 MiB) -> protect_full_stage1 MUST be true so promoted 2,000 MiB is REJECTED!
        constexpr size_t avail_tight = size_t(3800) << 20;
        constexpr size_t comp_prom   = size_t(2000) << 20;
        const auto sel_tight = llama_kv_tier_ub_select_headroom(
                size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), cushion,
                base_24g, comp_512, 0, avail_tight, true);
        CHECK(sel_tight.protect_full_stage1);
        CHECK(comp_prom + std::max(base_24g, sel_tight.tier_headroom_bytes) > avail_tight);

        // Confirm llama_kv_tier_step stays in Stage 1 (ACT_NONE) at floor (3,100 MiB free),
        // whereas letting comp_prom through (1,800 MiB free) WOULD have spilled (ACT_BEGIN_CUTOVER)!
        llama_kv_tier_step_in sin;
        sin.stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        sin.total_vram_bytes         = total_24g;
        sin.baseline_free_bytes      = in.baseline_free_bytes;
        sin.reserve_bytes            = in.reserve_bytes;
        sin.hysteresis_bytes         = in.hysteresis_bytes;
        sin.host_avail_bytes         = 32ll * GiB;
        sin.total_records            = n_recs_262;
        sin.n_sealed_records         = 128;
        sin.next_needed_records      = 144;
        sin.record_bytes_total       = rec_bytes;
        sin.unit_cells               = 16;
        sin.unit_slot_bytes_total    = 8ll * 4ll * 4192ll;
        sin.n_layers                 = 8;
        sin.vmm_mapped_bytes         = mapped_16k;
        sin.vmm_page_rounding_bytes  = 8ll * MiB;
        sin.cutover_peak_extra_bytes = peak_extra;
        sin.next_vmm_growth_bytes    = 16ll * MiB;

        sin.free_vram_bytes = int64_t(avail_54 - comp_1024);
        CHECK(llama_kv_tier_step(sin).action == LLAMA_KV_TIER_ACT_NONE);
        sin.free_vram_bytes = int64_t(avail_tight - comp_512);
        CHECK(llama_kv_tier_step(sin).action == LLAMA_KV_TIER_ACT_NONE);
        sin.free_vram_bytes = int64_t(avail_tight - comp_prom);
        CHECK(llama_kv_tier_step(sin).action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        {   // LLAMA_KV_TIER_LATE_CUTOVER: at 1,800 MiB free the next 16 MiB Stage 1 step still fits -> no spill
            auto sl = sin;
            sl.late_cutover = true;
            CHECK(llama_kv_tier_step(sl).action == LLAMA_KV_TIER_ACT_NONE);
        }

        // 4.4 bpw (~8,100 MiB avail): ub 2048 STILL fits full Stage 1 -> zero regression!
        constexpr size_t avail_44 = size_t(8100) << 20;
        const auto sel_44 = llama_kv_tier_ub_select_headroom(
                size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), cushion,
                base_24g, comp_512, 0, avail_44, true);
        CHECK(sel_44.protect_full_stage1);
        CHECK(comp_2048 + std::max(base_24g, sel_44.tier_headroom_bytes) <= avail_44);

        // R2-H1 + R1-H2 regression check: memo reuse + revalidation across floor transitions & external VRAM pressure
        CHECK(!llama_kv_tier_ub_should_revalidate(
                size_t(3600) << 20, size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), true, true, cushion));
        CHECK(llama_kv_tier_ub_should_revalidate(
                size_t(2900) << 20, size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), true, true, cushion));
        // Under protect_full=false (1M ctx), 2,900 MiB > min+cushion (~2,028 MiB) does NOT spuriously revalidate,
        // while dipping to 1,800 MiB < min+cushion (~2,028 MiB) DOES trigger revalidation before Stage 2 cutover!
        CHECK(!llama_kv_tier_ub_should_revalidate(
                size_t(2900) << 20, size_t(9500) << 20, size_t(out.min_headroom_bytes), true, false, cushion));
        CHECK(llama_kv_tier_ub_should_revalidate(
                size_t(1800) << 20, size_t(9500) << 20, size_t(out.min_headroom_bytes), true, false, cushion));
        // Memo transition gate: after returning to floor (sched_reserve_tokens=512), restoring a cached
        // promoted memo (memo_rows=1024) MUST be refused so ub_fit_rows() remeasures against live headroom!
        CHECK(!llama_kv_tier_ub_memo_reuse_ok(/*memo=*/1024, /*floor=*/512, /*sched=*/512,  /*active=*/true, /*pressure=*/false));
        CHECK( llama_kv_tier_ub_memo_reuse_ok(/*memo=*/1024, /*floor=*/512, /*sched=*/1024, /*active=*/true, /*pressure=*/false));
        CHECK(!llama_kv_tier_ub_memo_reuse_ok(/*memo=*/1024, /*floor=*/512, /*sched=*/1024, /*active=*/true, /*pressure=*/true));
        CHECK( llama_kv_tier_ub_memo_reuse_ok(/*memo=*/512,  /*floor=*/512, /*sched=*/1024, /*active=*/true, /*pressure=*/true));
        CHECK( llama_kv_tier_ub_memo_reuse_ok(/*memo=*/1024, /*floor=*/512, /*sched=*/512,  /*active=*/false, /*pressure=*/false));

        // R2-B1 regression check: production KV-tail loan guard MUST reject single-GPU Meta (n_gpu==1, gpu==SIZE_MAX)!
        CHECK(!llama_kv_tier_ub_can_loan_gpu(1, SIZE_MAX));
        CHECK( llama_kv_tier_ub_can_loan_gpu(1, 0));
        CHECK(!llama_kv_tier_ub_can_loan_gpu(2, 0));
        CHECK(!llama_kv_tier_ub_can_loan_gpu(0, 0));

        // R2-M1 + R3-M2 regression check: production per-device pressure evaluator with mixed Meta 2-card list!
        // Card 0 (dev_a) is full-feasible (in protect_full_devs), card 1 (dev_b) is genuinely tiered (NOT in list):
        // card 1 at 3,200 MiB free (> min+cushion ~2,028 MiB, < full 9,500 MiB) MUST NOT trigger pressure!
        int dev_a_tag = 0, dev_b_tag = 1;
        const void * dev_a = &dev_a_tag;
        const void * dev_b = &dev_b_tag;
        const auto sel_card0 = llama_kv_tier_ub_select_headroom(
                size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), cushion,
                base_24g, comp_512, 0, avail_44, true);
        const auto sel_card1 = llama_kv_tier_ub_select_headroom(
                size_t(9500) << 20, size_t(out.min_headroom_bytes), cushion,
                base_24g, comp_512, 0, size_t(5300) << 20, true);
        CHECK(sel_card0.protect_full_stage1 && !sel_card1.protect_full_stage1);
        std::vector<const void *> protect_devs;
        if (sel_card0.protect_full_stage1) { protect_devs.push_back(dev_a); }
        if (sel_card1.protect_full_stage1) { protect_devs.push_back(dev_b); }
        const std::vector<llama_kv_tier_ub_card_state> cards_ok = {
            { dev_a, size_t(5400) << 20, size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), true },
            { dev_b, size_t(3200) << 20, size_t(9500) << 20,                     size_t(out.min_headroom_bytes), true },
        };
        CHECK(!llama_kv_tier_ub_any_card_pressure(cards_ok, protect_devs, cushion));
        // If dev_b were erroneously included in protect_devs (global OR bug), pressure WOULD spuriously fire!
        std::vector<const void *> both_devs = { dev_a, dev_b };
        CHECK(llama_kv_tier_ub_any_card_pressure(cards_ok, both_devs, cushion));
        // If dev_b drops below min_headroom + cushion (~2,028 MiB), pressure MUST fire!
        auto cards_low_b = cards_ok;
        cards_low_b[1].free_vram_bytes = size_t(1800) << 20;
        CHECK(llama_kv_tier_ub_any_card_pressure(cards_low_b, protect_devs, cushion));
    }

    // 3. Huge 1M context on 24 GB: floor cannot hold full Stage 1 -> drops cleanly to min_headroom (with repacked runway!)
    {
        llama_kv_tier_ub_headroom_in in;
        in.stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        in.total_vram_bytes         = total_24g;
        in.baseline_free_bytes      = 7600ll * MiB;
        in.total_records            = 8192;
        in.n_sealed_records         = 128;
        in.record_bytes_total       = rec_bytes;
        in.n_layers                 = 8;
        in.vmm_mapped_bytes         = mapped_16k;
        in.cutover_peak_extra_bytes = peak_extra;
        in.next_vmm_growth_bytes    = 16ll * MiB;
        in.projected_growth_bytes   = 16ll * MiB;
        in.in_place_codec           = false;
        const auto out = llama_kv_tier_ub_headroom(in);
        CHECK(out.full_stage1_headroom_bytes > 8000ll * MiB);
        // R2-H2 + R3-H exact verification: 1,024 + 540 + 16 + 256 = 1,836 MiB minimum -> 1,800 MiB free MUST be rejected!
        CHECK(out.min_headroom_bytes >= 1836ll * MiB);
        // Larger incoming batch (128 MiB VMM growth): min_headroom MUST grow accordingly!
        auto in_big = in;
        in_big.next_vmm_growth_bytes  = 128ll * MiB;
        in_big.projected_growth_bytes = 128ll * MiB;
        const auto out_big = llama_kv_tier_ub_headroom(in_big);
        CHECK(out_big.min_headroom_bytes > out.min_headroom_bytes + 256ll * MiB);
        const auto sel_1m = llama_kv_tier_ub_select_headroom(
                size_t(out.full_stage1_headroom_bytes), size_t(out.min_headroom_bytes), cushion,
                base_24g, comp_512, 0, size_t(8100) << 20, true);
        CHECK(!sel_1m.protect_full_stage1);
        CHECK(sel_1m.tier_headroom_bytes == size_t(out.min_headroom_bytes) + cushion);
        CHECK(comp_2048 + std::max(base_24g, sel_1m.tier_headroom_bytes) <= (size_t(8100) << 20));
        // At avail = 3,800 MiB and promoted compute = 2,000 MiB (leaving 1,800 MiB free < 1,836 MiB), promotion MUST be rejected!
        CHECK((size_t(2000) << 20) + std::max(base_24g, sel_1m.tier_headroom_bytes) > (size_t(3800) << 20));
    }

    // 4. Explicit hot_ceiling_cells + Stage 2 & Stage 3 steady-state hybrid protection
    {
        llama_kv_tier_ub_headroom_in in;
        in.stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        in.total_vram_bytes         = total_24g;
        in.baseline_free_bytes      = 6000ll * MiB;
        in.total_records            = n_recs_262;
        in.record_cells             = 128;
        in.record_bytes_total       = rec_bytes;
        in.has_hot_ceiling          = true;
        in.hot_ceiling_cells        = 32768;
        in.cutover_peak_extra_bytes = 300ll * MiB;
        const auto out_c = llama_kv_tier_ub_headroom(in);
        CHECK(out_c.full_stage1_headroom_bytes == 0);
        CHECK(out_c.min_headroom_bytes == 1024ll * MiB + 300ll * MiB);

        in.has_hot_ceiling   = false;
        in.hot_ceiling_cells = 0;
        in.stage = LLAMA_KV_TIER_STAGE2_CUTOVER;
        in.in_place_codec = true;
        in.next_vmm_growth_bytes = 64ll * MiB;
        const auto out_s2_ip = llama_kv_tier_ub_headroom(in);
        CHECK(out_s2_ip.full_stage1_headroom_bytes == 0);
        CHECK(out_s2_ip.min_headroom_bytes == 1024ll * MiB);

        // Repacked Stage 2 MUST include next_vmm_growth_bytes so promoted ub does not force urgent evacuation!
        in.in_place_codec = false;
        const auto out_s2 = llama_kv_tier_ub_headroom_batch(in, 500u, 564u, 500u, 564u, 0);
        CHECK(out_s2.full_stage1_headroom_bytes == 0);
        CHECK(out_s2.min_headroom_bytes == 1024ll * MiB + 64ll * MiB);

        // Mixed-stage production aggregation (simultaneous Stage 1 + repacked Stage 2 on the same card):
        // Stage 1 entry (in-place, rem_vmm=500 MiB, next_g=100 MiB, peak=0) + repacked Stage 2 entry (64 MiB growth):
        // - post_growth_hyst = 100 + 64 + 256 = 420 MiB -> min_h = 1,024 + 420 = 1,444 MiB (vs 1,380 without s2_growth!)
        // - full_h = 1,024 + max(420, 500 + 64) = 1,588 MiB (vs 1,524 without s2_growth!)
        llama_kv_tier_ub_headroom_in in_m1;
        in_m1.stage                 = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        in_m1.in_place_codec        = true;
        in_m1.total_vram_bytes      = total_24g;
        in_m1.baseline_free_bytes   = 6000ll * MiB;
        in_m1.hysteresis_bytes      = 256ll * MiB;
        in_m1.total_records         = 1000;
        in_m1.record_cells          = 128;
        in_m1.record_bytes_total    = 1ll * MiB;
        in_m1.n_layers              = 1;
        in_m1.vmm_page_bytes        = 2ll * MiB;
        in_m1.vmm_mapped_bytes      = 502ll * MiB; // total_upper = 1,002 -> rem_vmm = 500 MiB
        in_m1.next_vmm_growth_bytes = 100ll * MiB;
        const auto out_m1 = llama_kv_tier_ub_headroom_batch(in_m1, 500u, 600u, 500u, 600u, 0);
        const llama_kv_tier_ub_dev_entry mix[2] = {
            { LLAMA_KV_TIER_STAGE1_FULL_VRAM, true,  100ll * MiB, out_m1 },
            { LLAMA_KV_TIER_STAGE2_CUTOVER,   false,  64ll * MiB, out_s2 },
        };
        size_t mix_full = 0, mix_min = 0;
        bool   mix_s1   = false;
        llama_kv_tier_ub_headroom_aggregate(mix, 2, 256ll * MiB, &mix_full, &mix_min, &mix_s1);
        CHECK(mix_s1);
        CHECK(mix_min  == size_t(1024ll * MiB + 100ll * MiB + 64ll * MiB + 256ll * MiB));
        CHECK(mix_full == size_t(1024ll * MiB + 500ll * MiB + 64ll * MiB));

        // --fit-target 3072 on a card whose reserve is 1,024 MiB: 2,048 MiB more on both values, but a zero stays a zero
        const size_t extra = size_t(llama_kv_tier_keep_extra(3072ll * MiB, 1024ll * MiB, total_24g, false));
        CHECK(extra == size_t(2048ll * MiB));
        size_t add_full = mix_full, add_min = mix_min;
        llama_kv_tier_ub_headroom_add(extra, &add_full, &add_min);
        CHECK(add_full == mix_full + extra && add_min == mix_min + extra);
        llama_kv_tier_ub_headroom_in in_ceil = in_m1; // --kv-gpu-tokens below the context: the cache is not meant to stay whole on the card
        in_ceil.has_hot_ceiling   = true;
        in_ceil.hot_ceiling_cells = 64000;
        const auto out_ceil = llama_kv_tier_ub_headroom_batch(in_ceil, 500u, 600u, 500u, 600u, 0);
        const llama_kv_tier_ub_dev_entry ceil_e = { LLAMA_KV_TIER_STAGE1_FULL_VRAM, true, 100ll * MiB, out_ceil };
        size_t ceil_full = 0, ceil_min = 0;
        bool   ceil_s1   = false;
        llama_kv_tier_ub_headroom_aggregate(&ceil_e, 1, 256ll * MiB, &ceil_full, &ceil_min, &ceil_s1);
        CHECK(ceil_s1 && ceil_full == 0 && ceil_min >= size_t(1024ll * MiB));
        add_full = ceil_full;
        add_min  = ceil_min;
        llama_kv_tier_ub_headroom_add(extra, &add_full, &add_min);
        CHECK(add_full == 0 && add_min == ceil_min + extra);
        // the largest prompt batch leaves the wished 3,072 MiB and the cache's next step; with 2,048 instead of the zero it left 2,048 and the cushion
        const auto sel_ceil = llama_kv_tier_ub_select_headroom(add_full, add_min, cushion, 0, size_t(100ll * MiB), 0, size_t(6000ll * MiB), true);
        CHECK(!sel_ceil.protect_full_stage1 && sel_ceil.tier_headroom_bytes == add_min + cushion);
        CHECK(sel_ceil.tier_headroom_bytes >= size_t(3072ll * MiB));
        CHECK(llama_kv_tier_ub_select_headroom(extra, add_min, cushion, 0, size_t(100ll * MiB), 0, size_t(6000ll * MiB), true).tier_headroom_bytes == extra + cushion);

        in.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
        const auto out_s3 = llama_kv_tier_ub_headroom(in);
        CHECK(out_s3.full_stage1_headroom_bytes == 0);
        CHECK(out_s3.min_headroom_bytes == 1024ll * MiB);
        CHECK(llama_kv_tier_ub_should_revalidate(size_t(1100) << 20, 0, size_t(out_s3.min_headroom_bytes), false, false, cushion));
        CHECK(!llama_kv_tier_ub_should_revalidate(size_t(1400) << 20, 0, size_t(out_s3.min_headroom_bytes), false, false, cushion));
    }

    // 5. Full card-class matrix (8 / 10 / 12 / 16 / 24 GB, headed & headless) with actual rung selection + overflow safety
    {
        const int64_t small_totals[4] = { 8192ll * MiB, 10240ll * MiB, 12288ll * MiB, 16384ll * MiB };
        for (int64_t tot : small_totals) {
            llama_kv_tier_ub_headroom_in in;
            in.stage               = LLAMA_KV_TIER_STAGE3_HYBRID;
            in.total_vram_bytes    = tot;
            in.baseline_free_bytes = 3000ll * MiB;
            in.reserve_bytes       = 500ll * MiB;
            in.headless            = false;
            const auto oh = llama_kv_tier_ub_headroom(in);
            CHECK(oh.min_headroom_bytes == 1024ll * MiB);
            // Headed rung selection: 2,000 MiB avail, 1,000 MiB promoted compute -> 1,000 + 1,024 + 192 > 2,000 (rejected!)
            const auto sh = llama_kv_tier_ub_select_headroom(0, size_t(oh.min_headroom_bytes), cushion, size_t(1024) << 20, comp_512, 0, size_t(2000) << 20, true);
            CHECK((size_t(1000) << 20) + sh.tier_headroom_bytes > (size_t(2000) << 20));
            in.headless            = true;
            const auto ohl = llama_kv_tier_ub_headroom(in);
            CHECK(ohl.min_headroom_bytes == 500ll * MiB);
            // Headless rung selection: 2,000 MiB avail, 1,000 MiB promoted compute -> 1,000 + 500 + 192 <= 2,000 (accepted!)
            const auto shl = llama_kv_tier_ub_select_headroom(0, size_t(ohl.min_headroom_bytes), cushion, size_t(500) << 20, comp_512, 0, size_t(2000) << 20, true);
            CHECK((size_t(1000) << 20) + shl.tier_headroom_bytes <= (size_t(2000) << 20));
        }
        // 24 GB hard cap reserve floor (>= max(512, total - 23552))
        llama_kv_tier_ub_headroom_in in24;
        in24.stage               = LLAMA_KV_TIER_STAGE3_HYBRID;
        in24.total_vram_bytes    = 24576ll * MiB;
        in24.baseline_free_bytes = 3000ll * MiB;
        in24.reserve_bytes       = 500ll * MiB;
        CHECK(llama_kv_tier_ub_headroom(in24).min_headroom_bytes == 1024ll * MiB);

        // Overflow safety on huge synthetic total_records
        in24.stage              = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        in24.total_records      = INT64_MAX / 2;
        in24.record_bytes_total = 4096;
        const auto ov = llama_kv_tier_ub_headroom(in24);
        CHECK(ov.full_stage1_headroom_bytes == 0);
        CHECK(ov.min_headroom_bytes >= 1024ll * MiB);

        // Production llama_kv_tier_max_seal_B() (split-independent upper bound) + paged lookahead!
        {
            const uint32_t sink = 128u, tail = 4096u, tail_max = 6144u, group = 128u;
            // rem == 0 never seals:
            CHECK(llama_kv_tier_max_seal_B(128u, false, 8000u, 0u, sink, tail, tail_max, group, 0u) == 128u);
            // 1-token decode is exact to the cell (last_pos == pos_start):
            // at pos_start=6272 (G - B = 6144 >= tail_max): target = 128 + 128*((6272 - 4224)/128) = 2176!
            CHECK(llama_kv_tier_max_seal_B(128u, false, 6272u, 1u, sink, tail, tail_max, group, 0u) == 2176u);
            CHECK(llama_kv_tier_max_seal_B(128u, false, 6271u, 1u, sink, tail, tail_max, group, 0u) == 128u);
            // draining_in forces flush even when G - B < tail_max:
            CHECK(llama_kv_tier_max_seal_B(128u, true, 5000u, 1u, sink, tail, tail_max, group, 0u) == 896u);
            // Hybrid rollback / keep-tail / interleaved / gap-split domination check:
            // Stream starts at pos_start=5800 with rem=767 (last_pos=6566):
            // Any split (e.g. [256, 256, 255] with final pos0=6311 or [256, 1, 510] with final pos0=6057)
            // satisfies pos0 <= 6566, so llama_kv_tier_max_seal_B(5800, 767) >= target(6311) = 2176!
            const uint32_t b_bound = llama_kv_tier_max_seal_B(128u, false, 5800u, 767u, sink, tail, tail_max, group, 0u);
            const uint32_t b_split_kt = sink + group * ((6311u - (sink + tail)) / group);
            CHECK(b_bound >= b_split_kt);
            // split_grid=1024 caps G_max to grid cell start of last_pos (6566 -> 6144):
            const uint32_t b_grid = llama_kv_tier_max_seal_B(128u, false, 5800u, 767u, sink, tail, tail_max, group, 1024u);
            CHECK(b_grid == 128u); // G_max=6144, 6144 - 128 = 6016 < 6144 -> not due!

            // Production llama_kv_tier_project_paged_groups_batch(): 4 mandatory pops + 4 post-seal lookahead -> 8 records!
            const std::vector<int32_t> free_st = { 7, 6, 5, 4, 3, 2, 1, 0 };
            uint32_t p_sealed = 0, p_need = 0;
            llama_kv_tier_project_paged_groups_batch(0u, free_st, 4u, 0u, p_sealed, p_need);
            CHECK(p_sealed == 0u && p_need == 8u);
            // With explicit ceil_groups = 6: mandatory=4 <= 6, lookahead caps at 6!
            llama_kv_tier_project_paged_groups_batch(0u, free_st, 4u, 6u, p_sealed, p_need);
            CHECK(p_sealed == 0u && p_need == 6u);
        }

        // Production llama_kv_tier_ub_headroom_batch():
        // (a) Intermediate-ubatch non-monotonic 64 MiB knee (endpoints see 80 MiB, intermediate sees 64 MiB -> >= 2,048 MiB runway!)
        // (b) 256 MiB pacing knee (max_g=300 MiB -> endpoint alone yields 3,000 MiB, knee yields remaining-VMM-capped >= 6,500 MiB!)
        // (c) Stale last_sealed_recs > cur_sealed after Stage 1 suffix truncation
        // (d) Post-growth reactive hysteresis (next_vmm_growth + hyst) in BOTH min_headroom and full_stage1_headroom!
        {
            llama_kv_tier_ub_headroom_in in_b;
            in_b.stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
            in_b.in_place_codec           = false;
            in_b.total_vram_bytes         = total_24g;
            in_b.baseline_free_bytes      = 6000ll * MiB;
            in_b.hysteresis_bytes         = 256ll * MiB;
            in_b.total_records            = 8192;
            in_b.record_cells             = 128;
            in_b.record_bytes_total       = 1ll * MiB;
            in_b.vmm_mapped_bytes         = 1984ll * MiB;
            in_b.next_vmm_growth_bytes    = 80ll * MiB;
            in_b.quantum_bytes            = 64ll * MiB;
            // (a) cur_sealed=1984, proj_sealed=2064, last_sealed=1984, clamped_need=2064:
            // Both endpoints see 80 MiB growth (960 MiB runway), but intermediate 64 MiB knee requires >= 2,048 MiB!
            const auto b_knee1 = llama_kv_tier_ub_headroom_batch(in_b, 1984u, 2064u, 1984u, 2064u, 0);
            CHECK(b_knee1.proactive_slack_bytes >= 80ll * MiB + 2048ll * MiB);

            // (b) max_g = 300 MiB crosses 256 MiB knee: endpoint alone yields 300 + 2,700 = 3,000 MiB,
            // while the 256 MiB - 1 knee saturates to full remaining VMM (8,192 + 2 - 1,984 = 6,210 MiB) -> 6,510 MiB!
            in_b.next_vmm_growth_bytes = 300ll * MiB;
            const auto b_knee2 = llama_kv_tier_ub_headroom_batch(in_b, 1984u, 2284u, 1984u, 2284u, 0);
            CHECK(b_knee2.proactive_slack_bytes >= 300ll * MiB + 6210ll * MiB);

            // (c) Suffix truncation: cur_sealed=100 < stale last_sealed=500, clamped_need=164, next_g=0:
            // Must NOT clamp cur_sealed up to 500 -> sees 64 MiB pending logical growth and >= 256 MiB runway!
            in_b.vmm_mapped_bytes      = 200ll * MiB;
            in_b.next_vmm_growth_bytes = 0;
            const auto b_trunc = llama_kv_tier_ub_headroom_batch(in_b, 100u, 164u, 500u, 164u, 0);
            CHECK(b_trunc.proactive_slack_bytes >= 256ll * MiB);

            // (e) Starts whose whole cache does not fit, 128 records mapped and 32 more with each batch. The early cutover
            // counts the mapped records as growth and asks for the rest of the cache, so the prompt batch stays at its floor
            // with most of the card free; the late one asks for the next step and the memory of the move above the reserve,
            // for the hysteresis at least and for the rest of the cache at most.
            struct { int64_t free, rec, layers, records; } starts[] = {
                {  5180ll * MiB, 70144, 48, 1916 }, // four slots of a 48-layer MoE model
                { 19700ll * MiB, 70144 * 2, 44, 4063 }, // one slot of a 3B model with 520,064 cells
            };
            for (const auto & st : starts) {
                llama_kv_tier_ub_headroom_in in_l;
                in_l.stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
                in_l.total_vram_bytes         = total_24g;
                in_l.baseline_free_bytes      = st.free;
                in_l.hysteresis_bytes         = 256ll * MiB;
                in_l.total_records            = st.records;
                in_l.record_cells             = 128;
                in_l.record_bytes_total       = st.layers * st.rec;
                in_l.n_layers                 = uint32_t(st.layers);
                in_l.vmm_mapped_bytes         = 128ll * in_l.record_bytes_total;
                in_l.next_vmm_growth_bytes    = 96ll * MiB;
                in_l.cutover_peak_extra_bytes = 860ll * MiB;
                const auto early = llama_kv_tier_ub_headroom_batch(in_l, 0u, 32u, 0u, 128u, 0);
                in_l.late_cutover = true;
                const auto late  = llama_kv_tier_ub_headroom_batch(in_l, 0u, 32u, 0u, 128u, 0);
                CHECK(early.min_headroom_bytes > st.free);
                CHECK(late.min_headroom_bytes == late.eff_reserve_bytes + (96ll + 860ll) * MiB);
                CHECK(late.full_stage1_headroom_bytes == early.full_stage1_headroom_bytes);
                in_l.cutover_peak_extra_bytes = 115ll * MiB;
                const auto small_move = llama_kv_tier_ub_headroom_batch(in_l, 0u, 32u, 0u, 128u, 0);
                CHECK(small_move.min_headroom_bytes == small_move.eff_reserve_bytes + (96ll + 256ll) * MiB);
                in_l.cutover_peak_extra_bytes = 860ll * MiB;
                in_l.vmm_mapped_bytes         = (in_l.total_records - 100) * in_l.record_bytes_total;
                const auto last_part = llama_kv_tier_ub_headroom_batch(in_l, 0u, 32u, 0u, 128u, 0);
                CHECK(last_part.min_headroom_bytes < last_part.eff_reserve_bytes + (96ll + 860ll) * MiB);
                CHECK(last_part.min_headroom_bytes <= last_part.full_stage1_headroom_bytes);
            }

            // (d) Post-growth reactive hysteresis: in_place_codec=true, next_g=200 MiB, hyst=256 MiB, rem_vmm=210 MiB:
            // Both min_headroom_bytes and full_stage1_headroom_bytes MUST include eff_reserve + 200 + 256 = 1,480 MiB!
            llama_kv_tier_ub_headroom_in in_h;
            in_h.stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
            in_h.in_place_codec           = true;
            in_h.total_vram_bytes         = total_24g;
            in_h.baseline_free_bytes      = 6000ll * MiB;
            in_h.hysteresis_bytes         = 256ll * MiB;
            in_h.total_records            = 1000;
            in_h.record_cells             = 128;
            in_h.record_bytes_total       = 1ll * MiB;
            in_h.n_layers                 = 1;
            in_h.vmm_page_bytes           = 2ll * MiB;
            in_h.vmm_mapped_bytes         = 800ll * MiB; // total_upper = 1002 MiB -> rem_vmm = 202 MiB < 200 + 256!
            in_h.next_vmm_growth_bytes    = 200ll * MiB;
            const auto b_hyst = llama_kv_tier_ub_headroom_batch(in_h, 800u, 1000u, 800u, 1000u, 0);
            CHECK(b_hyst.min_headroom_bytes         >= 1024ll * MiB + 200ll * MiB + 256ll * MiB);
            CHECK(b_hyst.full_stage1_headroom_bytes >= 1024ll * MiB + 200ll * MiB + 256ll * MiB);
        }
    }
    printf("    PASS: test_ub_headroom_and_stage1_priority\n");
}

static void test_issue230_headless_and_explicit_full_gpu_kv() {
    printf("[A8] Issue #230: headless auto-detect, explicit --kv-gpu-tokens >= n_ctx, and tight-margin 12 GB calibration\n");

    // 1. Headless env override vs auto-detection helper
    CHECK(llama_kv_tier_resolve_headless(nullptr, true)  == true);
    CHECK(llama_kv_tier_resolve_headless(nullptr, false) == false);
    CHECK(llama_kv_tier_resolve_headless("",      true)  == true);
    CHECK(llama_kv_tier_resolve_headless("0",     true)  == false);
    CHECK(llama_kv_tier_resolve_headless("1",     false) == true);

    // 2. Exact Issue #230 2x RTX 3060 12 GB headless scenario (11,960 MiB total, 1,202 MiB free/card, 674 MiB full 262K KV):
    {
        auto in = make_base_in(11960, 1202, 262144, /*headless=*/true);
        in.baseline_free_bytes      = 1202 * MiB;
        in.reserve_bytes            = 500 * MiB;
        in.unit_cells               = 4;
        in.record_cells             = 128;
        in.total_records            = 2043;
        in.n_sealed_records         = 0;
        in.record_bytes_total       = 346112;
        in.unit_slot_bytes_total    = 10816;
        in.keep_floor_cells         = 8192;
        in.keep_cur_cells           = 8192;
        in.vmm_mapped_bytes         = 64 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out.eff_reserve_bytes == 500 * MiB);

        in.free_vram_bytes  = 950 * MiB;
        in.n_sealed_records = 496;
        in.vmm_mapped_bytes = 170 * MiB;
        auto out_pf = llama_kv_tier_step(in);
        CHECK(out_pf.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out_pf.action == LLAMA_KV_TIER_ACT_NONE);
    }

    // 3. Explicit --kv-gpu-tokens >= n_ctx (explicit_full_gpu_kv = true), even when headless=false:
    {
        auto in = make_base_in(11960, 1202, 262144, /*headless=*/false);
        in.baseline_free_bytes      = 1202 * MiB;
        in.reserve_bytes            = 1024 * MiB;
        in.explicit_full_gpu_kv     = true;
        in.unit_cells               = 4;
        in.record_cells             = 128;
        in.total_records            = 2043;
        in.n_sealed_records         = 0;
        in.record_bytes_total       = 346112;
        in.unit_slot_bytes_total    = 10816;
        in.keep_floor_cells         = 8192;
        in.keep_cur_cells           = 8192;
        in.vmm_mapped_bytes         = 64 * MiB;
        auto out_boot = llama_kv_tier_step(in);
        CHECK(out_boot.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out_boot.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out_boot.eff_reserve_bytes == 320 * MiB);

        in.free_vram_bytes  = 500 * MiB;
        in.n_sealed_records = 496;
        in.vmm_mapped_bytes = 170 * MiB;
        auto out_mid = llama_kv_tier_step(in);
        CHECK(out_mid.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out_mid.action == LLAMA_KV_TIER_ACT_NONE);

        in.free_vram_bytes  = 300 * MiB;
        in.vmm_mapped_bytes = 512 * MiB;
        auto out_oom = llama_kv_tier_step(in);
        CHECK(out_oom.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out_oom.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
    }

    // 4. Explicit hot_ceiling covering full context:
    {
        auto in = make_base_in(11960, 900, 262144, /*headless=*/false);
        in.baseline_free_bytes      = 1202 * MiB;
        in.reserve_bytes            = 1024 * MiB;
        in.has_hot_ceiling          = true;
        in.hot_ceiling_cells        = 262144;
        in.unit_cells               = 4;
        in.record_cells             = 128;
        in.total_records            = 2043;
        in.n_sealed_records         = 496;
        in.record_bytes_total       = 346112;
        in.unit_slot_bytes_total    = 10816;
        in.keep_floor_cells         = 8192;
        in.keep_cur_cells           = 8192;
        in.vmm_mapped_bytes         = 170 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out.eff_reserve_bytes == 320 * MiB);
    }

    // 5. Tight-margin boot without --kv-gpu-tokens and without headless=true:
    {
        auto in = make_base_in(11960, 1202, 262144, /*headless=*/false);
        in.baseline_free_bytes      = 1202 * MiB;
        in.reserve_bytes            = 1024 * MiB;
        in.hysteresis_bytes         = 256 * MiB;
        in.unit_cells               = 4;
        in.record_cells             = 128;
        in.total_records            = 2043;
        in.n_sealed_records         = 0;
        in.record_bytes_total       = 346112;
        in.unit_slot_bytes_total    = 10816;
        in.keep_floor_cells         = 8192;
        in.keep_cur_cells           = 8192;
        in.vmm_mapped_bytes         = 64 * MiB;
        auto out_boot = llama_kv_tier_step(in);
        CHECK(out_boot.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out_boot.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out_boot.eff_reserve_bytes == 690 * MiB);

        in.stage                = LLAMA_KV_TIER_STAGE3_HYBRID;
        in.free_vram_bytes      = 850 * MiB;
        in.current_active_slots = 16438;
        in.vmm_mapped_bytes     = 200 * MiB;
        auto out_s3 = llama_kv_tier_step(in);
        CHECK(out_s3.target_hot_units == 0);
        CHECK(!out_s3.budget_infeasible);

        llama_kv_tier_ub_headroom_in uin;
        uin.stage               = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        uin.headless            = false;
        uin.total_vram_bytes    = 11960 * MiB;
        uin.baseline_free_bytes = 1202 * MiB;
        uin.reserve_bytes       = 1024 * MiB;
        uin.hysteresis_bytes    = 256 * MiB;
        uin.total_records       = 2043;
        uin.record_cells        = 128;
        uin.record_bytes_total  = 346112;
        const auto uout = llama_kv_tier_ub_headroom(uin);
        CHECK(uout.eff_reserve_bytes == out_boot.eff_reserve_bytes);
    }

    printf("    PASS: test_issue230_headless_and_explicit_full_gpu_kv\n");
}

static void test_gh237_eager_floor() {
    printf("[A10] GH #237: eager resident host floor == Stage 2 floor, Stage 2 veto path (16 GB GPU + 32 GB host)\n");

    // 1. One floor rule for the eager pinned-master paths and Stage 2 (was a hard-coded 5 GiB in the eager path).
    {
        int src = -1;
        CHECK(llama_kv_resident_host_floor_bytes(32 * GiB, -1, &src) == 2048 * MiB && src == 0);
        CHECK(llama_kv_resident_host_floor_bytes(24 * GiB, -1)       == 1536 * MiB);
        CHECK(llama_kv_resident_host_floor_bytes(64 * GiB, -1)       == 5120 * MiB); // 24 GB+ big hosts unchanged
        CHECK(llama_kv_resident_host_floor_bytes(89 * GiB, -1)       == 5120 * MiB);
        CHECK(llama_kv_resident_host_floor_bytes(-1, -1)             == 5120 * MiB); // unknown RAM stays conservative
        CHECK(llama_kv_resident_host_floor_bytes(32 * GiB, 3000, &src) == 3000 * MiB && src == 1); // env override
        CHECK(llama_kv_resident_host_floor_bytes(32 * GiB, 100)      == 1024 * MiB);               // clamp to >= 1 GiB
        for (int64_t g : {16, 24, 32, 47, 64}) {
            CHECK(llama_kv_resident_host_floor_bytes(g * GiB, -1) == llama_kv_tier_default_host_floor_mib(g * GiB) * MiB);
        }
    }

    // 2. Production admission (the function the cache constructor calls for QSA, LSA explicit and LSA auto picks):
    //    scaled floor + process-wide reservation. Fails if the production floor goes back to a fixed 5 GiB or the
    //    reservation is dropped.
    {
        const char * te0 = std::getenv("LLAMA_TEST_HOST_TOTAL_MIB");
        const bool had_te = te0 && te0[0];
        const std::string te_saved = had_te ? te0 : "";
        const char * fe = std::getenv("LLAMA_KV_TIER_HOST_FLOOR_MIB");
        if (!fe || !fe[0]) {
            test_setenv("LLAMA_TEST_HOST_TOTAL_MIB", "32768");
            CHECK(llama_kv_resident_host_floor_now() == 2048 * MiB);
            const int64_t avail = 8842 * MiB, layer = 546 * MiB;
            {
                llama_kv_resident_host_guard ctx_a;
                for (int l = 0; l < 10; ++l) { // the issue's 10 layers: the 7th used to fail on the 5 GiB floor
                    CHECK(llama_kv_resident_host_admit(layer, ctx_a, avail));
                }
                CHECK(ctx_a.reserved == 10 * layer);
                llama_kv_resident_host_guard ctx_b; // a second context built at the same time sees A's reservation
                CHECK(!llama_kv_resident_host_admit(5458 * MiB, ctx_b, avail));
                CHECK(ctx_b.reserved == 0);
            }
            llama_kv_resident_host_guard ctx_c; // A released on scope exit
            CHECK(llama_kv_resident_host_admit(5458 * MiB, ctx_c, avail));
            CHECK(!llama_kv_resident_host_admit(1 * MiB, ctx_c, 6188 * MiB)); // drifted host: refused

            llama_kv_resident_host_release(ctx_c.reserved, ctx_c);
            CHECK(ctx_c.reserved == 0);

            // LSA auto: two picks of 5,458 MiB against one 8,842 MiB budget (two contexts, or two cards of one context)
            {
                llama_kv_resident_host_guard pick1, pick2;
                CHECK( llama_kv_resident_host_admit(5458 * MiB, pick1, avail));
                CHECK(!llama_kv_resident_host_admit(5458 * MiB, pick2, avail)); // refused -> that body stays on the card
                llama_kv_resident_host_release(5458 * MiB, pick1);               // multi-GPU wrap failure path gives it back
                CHECK(pick1.reserved == 0);
                CHECK( llama_kv_resident_host_admit(5458 * MiB, pick2, avail));
            }

            // unknown host RAM does not refuse (old behaviour) but the bytes are still counted for later admissions
            {
                llama_kv_resident_host_guard u;
                CHECK(llama_kv_resident_host_admit(4096 * MiB, u, -1));
                CHECK(u.reserved == 4096 * MiB);
                llama_kv_resident_host_guard v;
                CHECK(!llama_kv_resident_host_admit(4096 * MiB, v, 8192 * MiB)); // 8192 - 4096 (u) - 4096 < floor
            }
        }
        // concurrent admissions: measure + compare + reserve are one critical section, so with 6,000 MiB of room
        // only one of N racing 5,458 MiB requests can win, whatever the timing
        if (!fe || !fe[0]) {
            std::atomic<int> won{0};
            std::vector<llama_kv_resident_host_guard> gs(8);
            std::vector<std::thread> th;
            for (size_t i = 0; i < gs.size(); ++i) {
                th.emplace_back([&, i] { if (llama_kv_resident_host_admit(5458 * MiB, gs[i], 8842 * MiB)) { won++; } });
            }
            for (auto & t : th) { t.join(); }
            CHECK(won.load() == 1);
        }
        test_setenv("LLAMA_TEST_HOST_TOTAL_MIB", had_te ? te_saved.c_str() : ""); // empty = unset (env_i64 ignores empty)
    }

    // 3. Veto path: mid-session host avail 6,188 MiB, 5,458 MiB pin, 2,046 MiB floor -> Stage 2 vetoed (the dead end
    //    a later Stage 2 pin can hit); the same step passes with a clean-boot 8,842 MiB.
    {
        llama_kv_tier_step_in in = make_base_in(16384, 1200, 1048576, /*headless=*/false);
        in.unit_cells                = 4;
        in.record_cells              = 128;
        in.total_records             = 8159;
        in.n_sealed_records          = 5000;
        in.next_needed_records       = 5004;
        in.record_bytes_total        = 10 * 2 * int64_t(ggml_sj_kvarn_rec_bytes(256, 128, 4, 4));
        in.unit_slot_bytes_total     = 10 * 2 * 1048;
        in.fixed_meta_bytes_total    = 10 * in.total_records * (2 * 1536 + 32 * 16);
        in.vmm_page_rounding_bytes   = 10 * 2 * MiB;
        in.cutover_peak_extra_bytes  = in.fixed_meta_bytes_total;
        in.vmm_mapped_bytes          = 1000 * MiB;
        in.sinks_cells               = 128;
        in.window_cells              = 4864;
        in.keep_floor_cells          = 8192;
        in.keep_cur_cells            = 2048;
        in.hot_ceiling_cells         = 27776;
        in.has_hot_ceiling           = true;
        in.hot_ceiling_explicit      = false;
        in.host_floor_bytes          = 2046 * MiB;
        in.host_avail_bytes          = 6188 * MiB;
        in.exact_pinned_host_bytes   = 5458 * MiB;
        auto drifted = llama_kv_tier_step(in);
        CHECK(drifted.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(drifted.host_ram_vetoed);
        in.host_avail_bytes = 8842 * MiB;
        auto clean = llama_kv_tier_step(in);
        CHECK(clean.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(clean.planned_pinned_bytes == in.exact_pinned_host_bytes);
    }

    printf("    PASS: test_gh237_eager_floor\n");
}

static void test_gh237_auto_eager_qsa_and_reject_preservation() {
    printf("[A11] GH #237 v0.9.3.2 retest: --kv-tier auto eager-QSA drift guard, reject reasons, and non-destructive slot preservation\n");

    const int64_t cold_1m   = 5458 * MiB; // Qwen4-35B-A3B 10 QSA layers @ 1M ctx
    const int64_t cold_256k = 1365 * MiB; // Qwen4-35B-A3B 10 QSA layers @ 256K ctx
    const int64_t floor_32g = 2046 * MiB; // 32 GiB host scaled floor
    const int64_t floor_64g = 5120 * MiB; // 64 GiB host floor

    // 1. Clean 32 GB host + 1M ctx + --cpu-moe: avail ~8.8-10.6 GiB at KV init fits eager QSA CLOCK
    //    (post-pin 3.4-5.1 GiB >= 2.05 GiB floor), but surplus (1.3-3.1 GiB) < drift margin (5.46 GiB),
    //    so --kv-tier auto commits eagerly at boot instead of deferring into a guaranteed Stage 2 veto.
    CHECK(llama_kv_tier_auto_defer_drift_margin_bytes(cold_1m)   == cold_1m);
    CHECK(llama_kv_tier_auto_defer_drift_margin_bytes(cold_256k) == 4096 * MiB);
    CHECK( llama_kv_tier_auto_prefer_eager_qsa(cold_1m,  8842 * MiB, 0, floor_32g, /*eager_ok=*/true));
    CHECK( llama_kv_tier_auto_prefer_eager_qsa(cold_1m, 10600 * MiB, 0, floor_32g, /*eager_ok=*/true));
    CHECK( llama_kv_tier_auto_prefer_eager_qsa(cold_1m,  7504 * MiB + 256 * MiB, 0, floor_32g, /*eager_ok=*/true)); // exact floor + 256 MiB boot jitter guard

    // 2. Dirty or razor-edge 32 GB boot: avail < cold (5,458) + floor (2,046) + 256 MiB jitter guard ->
    //    eager QSA would fail or flake at startup, so --kv-tier auto MUST stay on deferred Stage 1 VMM!
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_1m,  6500 * MiB, 0, floor_32g, /*eager_ok=*/true));
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_1m,  7504 * MiB + 255 * MiB, 0, floor_32g, /*eager_ok=*/true));
    // Concurrent in-flight reservation pushing post-pin below floor also keeps Stage 1:
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_1m,  8842 * MiB, 2000 * MiB, floor_32g, /*eager_ok=*/true));

    // 3. Comfortable headroom stays on deferred Stage 1 VMM (0 MiB pinned RAM at boot):
    //    - 32 GB + 256K ctx (avail 10 GiB -> surplus 6.6 GiB >= 4 GiB drift margin)
    //    - 64 GB + 1M ctx (avail 36 GiB -> surplus 25.4 GiB >= 5.46 GiB drift margin)
    //    - Exact boundary: avail == cold + floor + drift_margin -> stays deferred Stage 1
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_256k, 10000 * MiB, 0, floor_32g, /*eager_ok=*/true));
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_1m,   36000 * MiB, 0, floor_64g, /*eager_ok=*/true));
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_1m,   cold_1m + floor_32g + cold_1m, 0, floor_32g, /*eager_ok=*/true));
    CHECK( llama_kv_tier_auto_prefer_eager_qsa(cold_1m,   cold_1m + floor_32g + cold_1m - 1, 0, floor_32g, /*eager_ok=*/true));

    // 4. Non-QSA models / unknown RAM / zero cold bytes never trigger eager QSA fallback:
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_1m,  8842 * MiB, 0, floor_32g, /*eager_ok=*/false));
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(cold_1m,          -1, 0, floor_32g, /*eager_ok=*/true));
    CHECK(!llama_kv_tier_auto_prefer_eager_qsa(0,        8842 * MiB, 0, floor_32g, /*eager_ok=*/true));

    // 5. Reject reason messages distinguish KV-tier capacity from --ctx-size (never "Context size has been exceeded"):
    for (int c = LLAMA_KV_TIER_REJECT_HOST_RAM_VETO_VRAM; c <= LLAMA_KV_TIER_REJECT_CUTOVER_FAILED; ++c) {
        const char * msg = llama_kv_tier_reject_default_message(static_cast<llama_kv_tier_reject_code>(c));
        CHECK(msg != nullptr && std::strlen(msg) > 0);
        CHECK(std::strstr(msg, "Context size has been exceeded") == nullptr);
        CHECK(std::strstr(msg, "KV cache tier capacity exhausted") != nullptr);
    }
    CHECK(std::strlen(llama_kv_tier_reject_default_message(LLAMA_KV_TIER_REJECT_NONE)) == 0);
    {
        llama_kv_tier_runtime rt;
        CHECK(rt.last_reject_code() == LLAMA_KV_TIER_REJECT_NONE);
        CHECK(std::strlen(rt.last_reject_message()) == 0);
        rt.clear_last_reject();
        CHECK(rt.last_reject_code() == LLAMA_KV_TIER_REJECT_NONE);
    }

    // 6. Non-destructive slot preservation predicate (PVDgojko 601,709/601,744 wall + partial progress + generation):
    //    - Prompt phase, off=0: KV has [0..601708], failed batch started at 601709, prompt has 601744 -> preserve 601709
    CHECK( llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 601709, 601708, /*has_draft=*/false, -1, 601709, 601744));
    //    - Prompt phase, off>0: earlier sub-batches advanced KV to 604095, failed batch started at 604096 -> preserve 604096
    CHECK( llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 604096, 604095, /*has_draft=*/false, -1, 604096, 610000));
    //    - Generation phase: KV has [0..601743], next token at 601744 -> preserve all 601744
    CHECK( llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 601744, 601743, /*has_draft=*/false, -1, 601744, 601744));
    //    - With drafter in sync -> preserve; drafter out of sync -> fall back to prompt_clear
    CHECK( llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 601709, 601708, /*has_draft=*/true,  601708, 601709, 601744));
    CHECK(!llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 601709, 601708, /*has_draft=*/true,  601700, 601709, 601744));
    //    - Mismatched KV pos_max, empty slot, ineligible slot (child/stateless/TTS), or invalid n_keep -> fall back to clear
    CHECK(!llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 601709, 601710, /*has_draft=*/false, -1, 601709, 601744));
    CHECK(!llama_kv_tier_slot_preserve_ok(/*eligible=*/true,      0,     -1, /*has_draft=*/false, -1,      0,  10000));
    CHECK(!llama_kv_tier_slot_preserve_ok(/*eligible=*/false,601709, 601708, /*has_draft=*/false, -1, 601709, 601744));
    CHECK(!llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 601709, 601708, /*has_draft=*/false, -1,      0, 601744));
    CHECK(!llama_kv_tier_slot_preserve_ok(/*eligible=*/true, 601709, 601708, /*has_draft=*/false, -1, 601745, 601744));

    printf("    PASS: test_gh237_auto_eager_qsa_and_reject_preservation\n");
}

static void test_gh233_win_ram_floor_and_soft_ceiling() {
    printf("[A9] GH #233: Windows mmap WorkingSet RAM avail, 32 GB scaled floor, auto-needed gate, and soft vs explicit ceiling\n");

    // 1. Windows host RAM availability helper (mirrors Linux MemAvailable semantics):
    {
        const int64_t a_win = llama_kv_tier_win_avail_bytes(
                32ull * GiB, 3ull * GiB, 24ull * GiB, 19ull * GiB, 3ull * GiB, 0ull);
        CHECK(a_win == 19 * GiB);
        const int64_t a_nommap = llama_kv_tier_win_avail_bytes(
                32ull * GiB, 3ull * GiB, 24ull * GiB, 18ull * GiB, 18ull * GiB, 0ull);
        CHECK(a_nommap == 3 * GiB);
        const int64_t a_mlock = llama_kv_tier_win_avail_bytes(
                32ull * GiB, 3ull * GiB, 24ull * GiB, 19ull * GiB, 3ull * GiB, 14ull * GiB);
        CHECK(a_mlock == 5 * GiB);
        const int64_t a_pf = llama_kv_tier_win_avail_bytes(
                32ull * GiB, 3ull * GiB, 4ull * GiB, 19ull * GiB, 3ull * GiB, 0ull);
        CHECK(a_pf == 4 * GiB);
        const int64_t a_pf0 = llama_kv_tier_win_avail_bytes(
                32ull * GiB, 3ull * GiB, 0ull, 19ull * GiB, 3ull * GiB, 0ull);
        CHECK(a_pf0 == 0);
    }

    // 2. Total-RAM-aware default host RAM floor:
    {
        CHECK(llama_kv_tier_default_host_floor_mib(-1)         == 5120);
        CHECK(llama_kv_tier_default_host_floor_mib(89 * GiB)   == 5120);
        CHECK(llama_kv_tier_default_host_floor_mib(64 * GiB)   == 5120);
        CHECK(llama_kv_tier_default_host_floor_mib(47 * GiB)   == 5120);
        CHECK(llama_kv_tier_default_host_floor_mib(32 * GiB)   == 2048);
        CHECK(llama_kv_tier_default_host_floor_mib(24 * GiB)   == 1536);
        CHECK(llama_kv_tier_default_host_floor_mib(16 * GiB)   == 1536);
    }

    // 3. LLAMA_KV_TIER=auto engagement gate:
    {
        CHECK(!llama_kv_tier_auto_needed(2200 * MiB, 9000 * MiB, 0, 24576 * MiB, 1024 * MiB, 256 * MiB, false, false));
        CHECK( llama_kv_tier_auto_needed(16000 * MiB, 9000 * MiB, 0, 24576 * MiB, 1024 * MiB, 256 * MiB, false, false));
        CHECK( llama_kv_tier_auto_needed(12000 * MiB, 23000 * MiB, 15000 * MiB, 24576 * MiB, 1024 * MiB, 256 * MiB, false, false));
        CHECK( llama_kv_tier_auto_needed(1348 * MiB, 7000 * MiB, 0, 12288 * MiB, 1024 * MiB, 256 * MiB, false, true));
        CHECK(!llama_kv_tier_auto_needed(160 * MiB, 6000 * MiB, 0, 12288 * MiB, 1024 * MiB, 256 * MiB, false, false));
        CHECK(!llama_kv_tier_auto_needed(15 * MiB, 1350 * MiB, 0, 12288 * MiB, 1024 * MiB, 256 * MiB, false, false));
    }

    // 4. Exact GH #233 12 GB RTX 3080 + 32 GB DDR5 + Qwen4-35B-A3B -c 262144 scenario:
    {
        const int64_t floor_32g = llama_kv_tier_default_host_floor_mib(32 * GiB) * MiB;
        llama_kv_tier_step_in in = make_base_in(12288, 1326, 262144, /*headless=*/false);
        in.unit_cells                = 4;
        in.record_cells              = 128;
        in.total_records             = 2010;
        in.n_sealed_records          = 217;
        in.next_needed_records       = 219;
        in.record_bytes_total        = 10 * 2 * int64_t(ggml_sj_kvarn_rec_bytes(256, 128, 4, 4));
        in.unit_slot_bytes_total     = 10 * 2 * 1048;
        in.fixed_meta_bytes_total    = 10 * in.total_records * (2 * 1536 + 32 * 16);
        in.vmm_page_rounding_bytes   = 10 * 2 * MiB;
        in.cutover_peak_extra_bytes  = in.fixed_meta_bytes_total;
        in.vmm_mapped_bytes          = 160 * MiB;
        in.sinks_cells               = 128;
        in.window_cells              = 4864;
        in.keep_floor_cells          = 8192;
        in.keep_cur_cells            = 2048;
        in.hot_ceiling_cells         = 27776;
        in.has_hot_ceiling           = true;
        in.hot_ceiling_explicit      = false;
        in.host_floor_bytes          = floor_32g;
        in.host_avail_bytes          = 4096 * MiB;
        auto out_32k = llama_kv_tier_step(in);
        CHECK(out_32k.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out_32k.host_ram_vetoed);
        CHECK(out_32k.target_hot_cells >= 13184 && out_32k.target_hot_cells <= 27776);
        CHECK(out_32k.why.find("auto ceiling") != std::string::npos);

        in.n_sealed_records    = 1024;
        in.next_needed_records = 1028;
        auto out_128k = llama_kv_tier_step(in);
        CHECK(out_128k.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out_128k.host_ram_vetoed);

        in.host_avail_bytes = 2560 * MiB;
        auto out_veto = llama_kv_tier_step(in);
        CHECK(out_veto.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(out_veto.host_ram_vetoed);

        CHECK( llama_kv_tier_stage1_growth_allowed(219, 128, 27776, 20 * MiB, 300 * MiB, /*enforce_ceiling=*/false));
        CHECK(!llama_kv_tier_stage1_growth_allowed(219, 128, 27776, 20 * MiB, 300 * MiB, /*enforce_ceiling=*/true));
        CHECK(!llama_kv_tier_stage1_growth_allowed(219, 128, 27776, 400 * MiB, 300 * MiB, /*enforce_ceiling=*/false));
    }

    printf("    PASS: test_gh233_win_ram_floor_and_soft_ceiling\n");
}

static void test_bugbash_auto_engage_windows_and_debounce() {
    printf("[A10] Bug-bash: auto-engage VRAM rule, --kv-tier mode, WDDM shrink debounce, and overflow guard\n");

    // 1. Per-context --kv-tier mode resolution overrides env cleanly:
    {
        bool en = false, exp_on = false, force = false;
        llama_kv_tier_resolve_mode(/*ctx_mode=*/2, "on", true, en, exp_on, force);
        CHECK(!en && !exp_on && !force);

        llama_kv_tier_resolve_mode(/*ctx_mode=*/1, "off", false, en, exp_on, force);
        CHECK(en && exp_on && force);

        llama_kv_tier_resolve_mode(/*ctx_mode=*/0, "off", false, en, exp_on, force);
        CHECK(en && exp_on && !force);

        llama_kv_tier_resolve_mode(/*ctx_mode=*/-1, "off", true, en, exp_on, force);
        CHECK(!en && !exp_on && !force);

        llama_kv_tier_resolve_mode(/*ctx_mode=*/-1, nullptr, true, en, exp_on, force);
        CHECK(en && !exp_on && !force);
    }

    // 2. Default auto-engage rule:
    {
        CHECK(!llama_kv_tier_auto_needs_tier(1100 * MiB, 7 * GiB, 1 * GiB, 1 * GiB, /*sub_ctx=*/false));
        CHECK( llama_kv_tier_auto_needs_tier(5500 * MiB, 7 * GiB, 1 * GiB, 1 * GiB, /*sub_ctx=*/false));
        CHECK(!llama_kv_tier_auto_needs_tier(1800 * MiB, 7800 * MiB, 1024 * MiB, 768 * MiB, /*sub_ctx=*/false));
        CHECK( llama_kv_tier_auto_needs_tier(6800 * MiB, 7800 * MiB, 1024 * MiB, 768 * MiB, /*sub_ctx=*/false));
        CHECK(!llama_kv_tier_auto_needs_tier(3500 * MiB, 5000 * MiB, 500 * MiB, 768 * MiB, /*sub_ctx=*/false));
        CHECK( llama_kv_tier_auto_needs_tier(500 * MiB, 12 * GiB, 1024 * MiB, 768 * MiB, /*sub_ctx=*/true));
        // 600 MiB beyond this limit, but the fit wants 1,024 MiB free beside 1,600 MiB of compute buffers: 440 short
        CHECK(!llama_kv_tier_auto_needs_tier(8000 * MiB, 10184 * MiB, 560 * MiB, 1024 * MiB, /*sub_ctx=*/false));
        CHECK( llama_kv_tier_auto_needs_tier(8000 * MiB, 10184 * MiB, 560 * MiB, 1024 * MiB, /*sub_ctx=*/false, /*fit_short=*/true));
        CHECK(!llama_kv_tier_auto_needs_tier(0, 10184 * MiB, 560 * MiB, 1024 * MiB, /*sub_ctx=*/false, /*fit_short=*/true));
    }

    // 3. Stage 3 WDDM jitter debounce:
    {
        uint32_t streak = 0;
        const int64_t res = 1024 * MiB;
        CHECK(!llama_kv_tier_stage3_should_shrink(res - 64 * MiB, res, streak));
        CHECK(streak == 1u);
        CHECK(!llama_kv_tier_stage3_should_shrink(res + 32 * MiB, res, streak));
        CHECK(streak == 0u);
        CHECK(!llama_kv_tier_stage3_should_shrink(res - 80 * MiB, res, streak));
        CHECK(streak == 1u);
        CHECK(llama_kv_tier_stage3_should_shrink(res - 80 * MiB, res, streak));
        CHECK(streak == 0u);
        CHECK(llama_kv_tier_stage3_should_shrink(res - 300 * MiB, res, streak));
        CHECK(streak == 0u);
    }

    // 4. Overflow guard on sealed_bytes inside llama_kv_tier_step():
    {
        llama_kv_tier_step_in in{};
        in.stage               = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        in.total_vram_bytes    = 24 * GiB;
        in.free_vram_bytes     = 10 * GiB;
        in.baseline_free_bytes = 10 * GiB;
        in.host_avail_bytes    = 32 * GiB;
        in.record_bytes_total  = INT64_MAX / 4;
        in.n_sealed_records    = 100;
        in.total_records       = 100;
        in.n_layers            = 8;
        const auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE || out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER ||
              out.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
    }

    printf("    PASS: test_bugbash_auto_engage_windows_and_debounce\n");
}

static void test_cuda_gh233_soft_vs_explicit_ceiling(const cuda_tier_procs & p) {
    printf("[B9] GH #233 CUDA runtime: auto soft ceiling relaxes on host RAM veto, explicit ceiling stays hard\n");
    constexpr uint32_t n_records = 320;
    const uint32_t heads = 2;
    const size_t stride = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4) * heads;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_qsa(heads, stride);

    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    ggml_init_params gip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(gip);
    ggml_tensor * t0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    ggml_tensor * t1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    (void) t0; (void) t1;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);

    // Case 1: Auto/soft ceiling = 217 groups (27,776 cells) + injected host RAM veto (1 GiB avail < floor):
    {
        llama_kv_tier_runtime rt;
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128,
                /*hot_ceiling_cells=*/27776, /*has_hot_ceiling=*/true,
                /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                llama_kv_tier_ceiling_kind::auto_soft));
        CHECK(rt.planned_deferred_host_bytes() == size_t(n_records) * stride * 2u);
        rt.set_test_overrides(27776, 8192, /*host_avail_override=*/1 * GiB, /*ceiling_explicit=*/false);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 32322, 217, 219, 1, 2048, 128, 4864));
        CHECK(!rt.any_hybrid());
        CHECK(rt.get_entries()[0].mapped_groups == 219);
        CHECK(rt.ensure_groups(256));
        CHECK(rt.get_entries()[0].mapped_groups == 256);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 36000, 256, 256, 1, 2048, 128, 4864));
        CHECK(rt.last_reject_code() == LLAMA_KV_TIER_REJECT_NONE);
        // GH #237: When VRAM cap is hit under host-RAM veto, reject cleanly with HOST_RAM_VETO_VRAM code.
        rt.set_test_overrides(27776, 8192, /*host_avail_override=*/1 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/0);
        CHECK(!rt.evaluate(int64_t(n_records) * 128, 37000, 256, 280, 1, 2048, 128, 4864));
        CHECK(rt.last_reject_code() == LLAMA_KV_TIER_REJECT_HOST_RAM_VETO_VRAM);
        CHECK(std::strstr(rt.last_reject_message(), "host RAM safety floor") != nullptr);
        CHECK(rt.reset(128));
    }

    // Case 2: Explicit --kv-gpu-tokens ceiling = 217 groups (27,776 cells) + injected host RAM veto:
    {
        llama_kv_tier_runtime rt;
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128,
                /*hot_ceiling_cells=*/27776, /*has_hot_ceiling=*/true,
                /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                llama_kv_tier_ceiling_kind::user_explicit));
        rt.set_test_overrides(27776, 8192, /*host_avail_override=*/1 * GiB, /*ceiling_explicit=*/true);
        CHECK(!rt.evaluate(int64_t(n_records) * 128, 32322, 217, 219, 1, 2048, 128, 4864));
        CHECK(rt.last_reject_code() == LLAMA_KV_TIER_REJECT_HOT_CEILING);
        CHECK(rt.reset(128));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    printf("    PASS: test_cuda_gh233_soft_vs_explicit_ceiling\n");
}

// LLAMA_FIT_CACHE_MARGIN: a prompt that passes without the margin must pass with it
static void test_cuda_margin_gives_way(const cuda_tier_procs & p) {
    printf("[B11] the margin gives way before a prompt fails\n");
    constexpr uint32_t n_records = 320;
    const uint32_t heads = 2;
    const size_t stride = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4) * heads;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_qsa(heads, stride);
    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    ggml_init_params gip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(gip);
    ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);
    for (const int64_t ceil : { 0, 32768 }) // --kv-gpu-tokens
    for (const bool veto : { true, false }) { // host RAM too full for the move, or enough of it
        bool dropped = false;
        int  n_pass[2] = {}, n_same = 0;
        for (int64_t base = 200; base <= 1200; base += 100) {
            for (int64_t now = 100; now <= base; now += 50) { // free after other memory was taken
                bool ok[2] = {}, boot[2] = {}, off = false;
                int64_t res[2] = {}, last[2] = {};
                for (int on = 0; on < 2; on++) { // both start with the same free memory; with the margin 48 MiB of it are for the driver
                    llama_kv_tier_set_test_margin(on);
                    llama_kv_tier_runtime rt;
                    CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128, /*hot_ceiling_cells=*/ceil,
                            /*has_hot_ceiling=*/ceil > 0, /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                            ceil > 0 ? llama_kv_tier_ceiling_kind::user_explicit : llama_kv_tier_ceiling_kind::auto_soft));
                    const int64_t host = veto ? 1 * GiB : 48 * GiB;
                    rt.set_test_overrides(ceil, 8192, host, ceil > 0, base * MiB);
                    CHECK(rt.evaluate(int64_t(n_records) * 128, 16384, 120, 128, 1, 2048, 128, 4864));
                    res[on]  = rt.get_entries()[0].synced_hard_reserve;
                    boot[on] = rt.get_entries()[0].stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && rt.get_entries()[0].mapped_groups <= rt.get_entries()[0].boot_groups;
                    rt.set_test_overrides(ceil, 8192, host, ceil > 0, now * MiB);
                    ok[on] = ceil > 0 ? rt.evaluate(int64_t(n_records) * 128, 33280, 256, 260, 1, 8192, 128, 4864)
                                      : rt.evaluate(int64_t(n_records) * 128, 32322, 217, 256, 1, 2048, 128, 4864);
                    n_pass[on] += ok[on];
                    off      = rt.get_entries()[0].margin_off;
                    last[on] = rt.get_entries()[0].synced_hard_reserve;
                    const int64_t base_off = rt.get_entries()[0].baseline_free;
                    // a cache still at its first pages takes the new free memory as its baseline
                    CHECK(base_off == (boot[on] ? now : base) * MiB - (on && !off ? int64_t(LLAMA_LATE_DRIVER_BYTES) : 0));
                    CHECK(rt.reset(128));
                    CHECK(!rt.get_entries()[0].margin_off);
                    CHECK(!off || rt.get_entries()[0].baseline_free <= base_off - int64_t(LLAMA_LATE_DRIVER_BYTES));
                }
                CHECK(res[1] + int64_t(LLAMA_LATE_DRIVER_BYTES) >= res[0]);
                CHECK(!off || boot[0] != boot[1] || last[1] == last[0]); // given up: the reserve is the one without the margin
                n_same += off && boot[0] == boot[1];
                if (ok[0] && !ok[1]) {
                    printf("  free %lld then %lld MiB, veto %d, ceiling %lld: passes without the margin only\n", (long long) base, (long long) now,
                            veto, (long long) ceil);
                }
                CHECK(ok[1] || !ok[0]);
                dropped |= off;
            }
        }
        printf("  ceiling %lld, veto %d: %d starts pass without the margin, %d with it, given up in some: %d, reserve compared %d times\n", (long long) ceil, veto,
                n_pass[0], n_pass[1], dropped, n_same);
        CHECK(n_same > 0 || !dropped);
        CHECK(n_pass[0] > 0 || veto);
        CHECK(dropped || !veto);
    }
    { // the expert cache leaves the bytes for the driver as well, unless the margin of its own size covers them
        llama_kv_tier_runtime rt;
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128, /*hot_ceiling_cells=*/0,
                /*has_hot_ceiling=*/false, /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864));
        size_t need[2][2] = {};
        for (int on = 0; on < 2; on++) {
            llama_kv_tier_set_test_margin(on);
            need[on][0] = rt.floor_reserve_extra_bytes(p.dev, 128, 8192, 256 * MiB);
            need[on][1] = rt.floor_reserve_extra_bytes(p.dev, 128, 8192, 4096 * MiB);
        }
        printf("  expert reserve %.1f and %.1f MiB without the margin, %.1f and %.1f with it\n", need[0][0] / double(MiB), need[0][1] / double(MiB),
                need[1][0] / double(MiB), need[1][1] / double(MiB));
        CHECK(need[1][0] == need[0][0] + LLAMA_LATE_DRIVER_BYTES);
        CHECK(need[1][1] == need[0][1]);
    }
    llama_kv_tier_set_test_margin(-1);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    printf("    PASS: test_cuda_margin_gives_way\n");
}

static void test_cuda_boot_baseline_reconcile(const cuda_tier_procs & p) {
    printf("[B10] GH #236 boot baseline reconciliation: post-drafter dfree < 1024 MiB & no Stage 1 growth ratchet\n");
    constexpr uint32_t n_records = 320;
    const uint32_t heads = 2;
    const size_t stride = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4) * heads;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_qsa(heads, stride);

    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    ggml_init_params gip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(gip);
    ggml_tensor * t0 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    ggml_tensor * t1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    (void) t0; (void) t1;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);

    // LLAMA_FIT_CACHE_MARGIN takes this off before the cache sees it, so the numbers below are what the cache sees
    const char * margin = std::getenv("LLAMA_FIT_CACHE_MARGIN");
    const int64_t late = margin && std::atoi(margin) != 0 ? int64_t(LLAMA_LATE_DRIVER_BYTES) : 0;

    // 1,024 MiB on a card that reports 24,576 MiB, less on one that reports less: read it once the free memory is known
    // and hang every amount below on it
    const auto reserve_of = [](const llama_kv_tier_runtime & rt) {
        const int64_t r = rt.get_entries()[0].synced_hard_reserve;
        printf("  reserve %.1f MiB of %.1f, %.1f free\n", r / double(MiB), rt.get_entries()[0].total_vram / double(MiB),
                rt.get_entries()[0].baseline_free / double(MiB));
        CHECK(r >= 500 * MiB && r <= 1024 * MiB);
        return r;
    };

    // Case (a): Post-drafter free VRAM drops below the reserve before Stage 1 grows past boot_groups (128).
    // Explicit --kv-gpu-tokens 32768 ceiling must reconcile baseline_free + hard_reserve and enter Stage 2 cleanly.
    {
        llama_kv_tier_runtime rt;
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128,
                /*hot_ceiling_cells=*/32768, /*has_hot_ceiling=*/true,
                /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                llama_kv_tier_ceiling_kind::user_explicit));
        CHECK(rt.get_entries()[0].boot_groups == 128);
        const int64_t reserve = reserve_of(rt);

        rt.set_test_overrides(32768, 8192, 48 * GiB, /*ceiling_explicit=*/true, /*free_vram_override=*/late + reserve - 24 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 33280, 256, 260, 1, 8192, 128, 4864));
        CHECK(rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == reserve - 24 * MiB);
        CHECK(rt.get_entries()[0].synced_hard_reserve >= 128 * MiB);
        CHECK(rt.get_entries()[0].synced_hard_reserve < reserve);
        CHECK(rt.reset(128));
        CHECK(rt.get_entries()[0].boot_groups == 0);
    }

    // Case (b): Once Stage 1 grows past boot_groups (192 > 128), baseline_free & hard_reserve must freeze
    // and never ratchet downward during further Stage 1 growth or VRAM pressure. (b) and (c) are the early rule.
    {
        llama_kv_tier_runtime rt;
        rt.set_test_late_cutover(0);
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128,
                /*hot_ceiling_cells=*/0, /*has_hot_ceiling=*/false,
                /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                llama_kv_tier_ceiling_kind::auto_soft));
        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + 3000 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 16384, 128, 128, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        const int64_t reserve = reserve_of(rt);

        CHECK(rt.ensure_groups(192));
        CHECK(rt.get_entries()[0].mapped_groups == 192);
        CHECK(rt.get_entries()[0].boot_groups == 0);

        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + reserve + 576 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        CHECK(rt.get_entries()[0].synced_hard_reserve == reserve);

        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + reserve + 126 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        CHECK(rt.get_entries()[0].synced_hard_reserve == reserve);
        CHECK(rt.reset(128));
    }

    // Case (c): 576 MiB above the reserve are free, of which the draft model still needs 450: planned like 126 MiB, so
    // Stage 1 ends here. The baseline is what is really free. The reserve depends on the card's size (1024 or 559 MiB).
    {
        llama_kv_tier_runtime rt;
        rt.set_test_late_cutover(0);
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128,
                /*hot_ceiling_cells=*/0, /*has_hot_ceiling=*/false,
                /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                llama_kv_tier_ceiling_kind::auto_soft));
        int64_t room = 0;
        int64_t seen_late = -1;
        rt.set_draft_room([&](ggml_backend_device * dev, bool late) { seen_late = late; return dev == p.dev ? room : 0; });
        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + 3000 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 16384, 128, 128, 1, 8192, 128, 4864));
        CHECK(rt.ensure_groups(192));
        const int64_t reserve = reserve_of(rt);

        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + reserve + 576 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        room = 450 * MiB;
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        CHECK(!rt.get_entries()[0].draft_room_off);
        CHECK(seen_late == int64_t(rt.late_cutover_on(rt.get_entries()[0])));
        CHECK(rt.reset(128));
    }

    // Case (c) with LLAMA_KV_TIER_LATE_CUTOVER: what the draft model still needs is not free for the cache here either. With
    // 450 of 576 MiB kept for it the whole cache fits beside it and Stage 1 stays. With 570 kept, Stage 1 stays while no
    // record is added and ends with the next growth step.
    {
        llama_kv_tier_runtime rt;
        rt.set_test_late_cutover(1);
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128,
                /*hot_ceiling_cells=*/0, /*has_hot_ceiling=*/false,
                /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                llama_kv_tier_ceiling_kind::auto_soft));
        int64_t room = 0;
        rt.set_draft_room([&](ggml_backend_device * dev, bool late) { CHECK(late); return dev == p.dev ? room : 0; });
        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/3000 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 16384, 128, 128, 1, 8192, 128, 4864));
        CHECK(rt.ensure_groups(192));
        const int64_t reserve = reserve_of(rt);

        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/reserve + 576 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        room = 450 * MiB;
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        room = 570 * MiB;
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        CHECK(rt.evaluate(int64_t(n_records) * 128, 32768, 192, 256, 1, 8192, 128, 4864));
        CHECK(rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        CHECK(!rt.get_entries()[0].draft_room_off);
        CHECK(rt.reset(128));
    }

    // Case (b) with LLAMA_KV_TIER_LATE_CUTOVER: the same freeze, and at 126 MiB above the reserve (the
    // whole 320-record cache fits above it, no growth step can fail) the late policy keeps Stage 1
    // and never ratchet downward during further Stage 1 growth or VRAM pressure.
    {
        llama_kv_tier_runtime rt;
        rt.set_test_late_cutover(1);
        CHECK(rt.attach(p.dev, buf, spec, /*n_layers=*/2, n_records, /*initial_groups=*/128,
                /*hot_ceiling_cells=*/0, /*has_hot_ceiling=*/false,
                /*floor_cells=*/8192, /*lsa_active=*/false, /*window_cells=*/4864,
                llama_kv_tier_ceiling_kind::auto_soft));
        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + 3000 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 16384, 128, 128, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        const int64_t reserve = reserve_of(rt);

        CHECK(rt.ensure_groups(192));
        CHECK(rt.get_entries()[0].mapped_groups == 192);
        CHECK(rt.get_entries()[0].boot_groups == 0);

        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + reserve + 576 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        CHECK(rt.get_entries()[0].synced_hard_reserve == reserve);

        rt.set_test_overrides(0, 8192, 48 * GiB, /*ceiling_explicit=*/false, /*free_vram_override=*/late + reserve + 126 * MiB);
        CHECK(rt.evaluate(int64_t(n_records) * 128, 24576, 192, 192, 1, 8192, 128, 4864));
        CHECK(!rt.any_hybrid());
        CHECK(rt.get_entries()[0].baseline_free == 3000 * MiB);
        CHECK(rt.get_entries()[0].synced_hard_reserve == reserve);
        CHECK(rt.reset(128));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    printf("    PASS: test_cuda_boot_baseline_reconcile\n");
}

// The emergency cutover: the decision, the hot size and the admission (llama-kv-tier.h).
static void test_emergency_cutover_decision() {
    const int64_t MiB = 1ll << 20;
    const uint32_t s1 = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    // a failed growth moves; a shortage alone does not (the cache on the card still serves every cell)
    CHECK(llama_kv_tier_emergency_should_cutover(true, s1, true));
    CHECK(!llama_kv_tier_emergency_should_cutover(true, s1, false));
    // the switch and later stages never move
    CHECK(!llama_kv_tier_emergency_should_cutover(false, s1, true));
    CHECK(!llama_kv_tier_emergency_should_cutover(true, LLAMA_KV_TIER_STAGE3_HYBRID, true));

    // guards the host test of llama_kv_tier_emergency_admit: refused or unreadable host memory keeps today's error
    CHECK(llama_kv_tier_emergency_admit(200 * MiB, 99 * MiB, 4096 * MiB, 1500 * MiB, 0, 1000 * MiB, 1024 * MiB) ==
            LLAMA_KV_TIER_EMERGENCY_REFUSED);
    CHECK(llama_kv_tier_emergency_admit(200 * MiB, 99 * MiB, 4096 * MiB, -1, 0, 1000 * MiB, 1024 * MiB) ==
            LLAMA_KV_TIER_EMERGENCY_REFUSED);
    // guards the two card tests: from free memory, else release first, else refused
    CHECK(llama_kv_tier_emergency_admit(50 * MiB, 99 * MiB, 0, 8192 * MiB, 0, 1000 * MiB, 1024 * MiB) ==
            LLAMA_KV_TIER_EMERGENCY_FROM_FREE);
    CHECK(llama_kv_tier_emergency_admit(200 * MiB, 0, 4096 * MiB, 8192 * MiB, 0, 1000 * MiB, 1024 * MiB) ==
            LLAMA_KV_TIER_EMERGENCY_RELEASE_FIRST);
    CHECK(llama_kv_tier_emergency_admit(200 * MiB, 99 * MiB, 64 * MiB, 8192 * MiB, 0, 1000 * MiB, 1024 * MiB) ==
            LLAMA_KV_TIER_EMERGENCY_REFUSED);

    // guards llama_kv_tier_emergency_units: plan, floor as for the shrink, never more than the mapped pages
    const size_t   lu = 64 * 1024;       // bytes of one unit in one layer
    const uint32_t nl = 44;
    const int64_t  mapped = 44 * 400 * MiB; // 6400 units per layer
    CHECK(llama_kv_tier_emergency_units(5000, 3000, mapped, lu, nl) == 5000);
    CHECK(llama_kv_tier_emergency_units(0, 3000, mapped, lu, nl) == 3000);
    CHECK(llama_kv_tier_emergency_units(9000, 3000, mapped, lu, nl) == 6400);
    CHECK(llama_kv_tier_emergency_units(0, 7000, mapped, lu, nl) == 0);
    // guards llama_kv_tier_emergency_releasable: whole pages of each layer stay
    CHECK(llama_kv_tier_emergency_releasable(mapped, 3001, lu, nl) == mapped - 44 * 188 * MiB);
    // back-off after a failed move: 256 MiB more free or 30 s
    CHECK(llama_kv_tier_emergency_retry_ok(0, 0, 5, 0));
    CHECK(!llama_kv_tier_emergency_retry_ok(100, 100ll << 20, 101, 200ll << 20));
    CHECK(llama_kv_tier_emergency_retry_ok(100, 100ll << 20, 101, 356ll << 20));
    CHECK(llama_kv_tier_emergency_retry_ok(100, 100ll << 20, 100 + 30000000, 0));
}

// LLAMA_KV_TIER_LATE_CUTOVER (llama_kv_tier_step_in::late_cutover): the same scenarios as the early-trigger tests above,
// with the late policy. Each check states the decision the late policy takes.
static void test_late_cutover_policy() {
    printf("[LATE] LLAMA_KV_TIER_LATE_CUTOVER: Stage 1 stays while its next step and the move fit above the reserve\n");
    {   // the hot part of a late move gives back at least 128 MiB in whole 2 MiB pages of each layer, never below the minimum
        constexpr size_t page = size_t(2) << 20;
        for (const uint32_t n_layers : { 1u, 13u, 16u, 48u, 61u }) {
            for (const size_t unit : { size_t(2) * 4384, size_t(4) * 4384, size_t(24064) }) {
                for (const uint32_t target : { 1u, 700u, 5734u, 60000u }) {
                    const auto     held = [&](uint32_t u) { return (size_t(u) * unit + page - 1) / page * page * n_layers; };
                    const uint32_t cut  = llama_kv_tier_late_trim(target, 0, unit, n_layers);
                    CHECK(cut == 0 || held(target) - held(cut) >= size_t(LLAMA_KV_TIER_LATE_BEHIND_BYTES));
                    CHECK(cut == 0 || held(target) - held(cut) < size_t(LLAMA_KV_TIER_LATE_BEHIND_BYTES) + page * n_layers);
                    CHECK(llama_kv_tier_late_trim(target, target, unit, n_layers) == target);
                    CHECK(llama_kv_tier_late_trim(target, target / 2, unit, n_layers) >= target / 2);
                }
            }
        }
        CHECK(llama_kv_tier_late_trim(5734, 100, 0, 48) == 5734);
        CHECK(llama_kv_tier_late_trim(5734, 100, 8768, 0) == 5734);
    }
    auto late = [](int64_t total_mib, int64_t free_mib, int64_t kv_tokens, bool headless = false) {
        auto in = make_base_in(total_mib, free_mib, kv_tokens, headless);
        in.late_cutover = true;
        return in;
    };
    // without the late policy: the early trigger (between reserve and trigger line -> cutover)
    {
        auto in = make_base_in(24576, 1200, 131072);
        CHECK(!in.late_cutover);
        CHECK(llama_kv_tier_step(in).action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
    }
    // between the trigger line and the reserve (1200 < 1280, reserve 1024), no growth pending: Stage 1 stays
    {
        auto out = llama_kv_tier_step(late(24576, 1200, 131072));
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
    }
    // same free VRAM, a 64 MiB step pending that fits the 176 MiB headroom: Stage 1 stays
    {
        auto in = late(24576, 1200, 131072);
        in.next_vmm_growth_bytes = 64 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
    }
    // under the hard reserve (1000 < 1024), no growth pending: the cutover starts, bounded (Stage 1 never stays below
    // the reserve); enough Stage 1 KV is mapped to hold the hot floor once it is repacked
    {
        auto in = late(24576, 1000, 131072);
        in.vmm_mapped_bytes = 1200 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.target_hot_units > 0);
        CHECK(!out.urgent_evac);
        CHECK(out.evac_quantum_bytes == 32 * MiB);
    }
    // host RAM veto and admission: a pending 128 MiB step that does not fit the 76 MiB headroom starts the attempt;
    // the veto and admission decisions are the same as with the early trigger
    {
        auto in = late(24576, 1100, 131072);
        in.next_vmm_growth_bytes = 128 * MiB;
        in.host_avail_bytes = int64_t(6.5 * double(GiB));
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(out.host_ram_vetoed);
    }
    {
        auto in = late(24576, 1100, 131072);
        in.next_vmm_growth_bytes       = 128 * MiB;
        in.host_avail_bytes            = int64_t(8.5 * double(GiB));
        in.host_pinned_committed_bytes = 2 * GiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(out.host_ram_vetoed);
    }
    {
        auto in = late(24576, 1100, 131072);
        in.next_vmm_growth_bytes       = 128 * MiB;
        in.host_avail_bytes            = 12 * GiB;
        in.host_pinned_committed_bytes = 2 * GiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.host_ram_vetoed);
    }
    {
        auto in = late(24576, 1100, 131072);
        in.next_vmm_growth_bytes = 128 * MiB;
        in.host_avail_bytes = -1;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO);
        CHECK(out.host_ram_vetoed);
    }
    // floor, 2-hit admission and staging at the reserve: a pending 2 MiB step that does not fit the 0 MiB headroom
    // plans the cutover; the budget decisions are the same as with the early trigger
    {
        auto in = late(24576, 1024, 262144);
        in.vmm_mapped_bytes = 1056 * MiB;
        in.next_vmm_growth_bytes = 2 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.budget_infeasible);
        CHECK(out.target_hot_cells >= 51072 + 128 + 8192);
        CHECK(out.floor_clamped);
    }
    {
        auto in = late(8192, 1024, 204800, false);
        in.keep_floor_cells = 16384;
        in.keep_cur_cells   = 32768;
        in.vmm_mapped_bytes = 640 * MiB;
        in.next_vmm_growth_bytes = 2 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.budget_infeasible);
        CHECK(out.target_hot_cells >= 16384 + 128 + 8192);
        CHECK(out.stage_units > 0);
        CHECK(out.enable_admit_2hit);
    }
    {
        auto in = late(8192, 1024, 204800, false);
        in.keep_floor_cells = 16384;
        in.keep_cur_cells   = 32768;
        in.vmm_mapped_bytes = 640 * MiB;
        in.stage_unit_bytes = 0;
        in.next_vmm_growth_bytes = 2 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.stage_units == 0);
        CHECK(!out.enable_admit_2hit);
    }
    // a cutover peak larger than the headroom no longer starts Stage 2 on its own while the next step fits
    {
        auto in = late(24576, 1400, 131072);
        in.cutover_peak_extra_bytes = 512 * MiB;
        in.in_place_codec           = true;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
    }
    // the same peak with a step that does not fit (400 > 376 MiB): cutover, bounded (in-place codec)
    {
        auto in = late(24576, 1400, 131072);
        in.cutover_peak_extra_bytes = 512 * MiB;
        in.next_vmm_growth_bytes    = 400 * MiB;
        in.in_place_codec           = true;
        auto out = llama_kv_tier_step(in);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE2_CUTOVER);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!out.urgent_evac);
    }
    // repacked codec: Stage 1 stays while its step fits; the 6 GiB ramp starts late, urgent, one drain
    {
        // new policy: the 64 MiB step still fits the 320 MiB headroom, so Stage 1 stays (the old policy started
        // the cutover here, early, to keep a runway for bounded repacked quanta)
        auto in = make_base_in(24576, 1344, 131072);
        in.late_cutover = true;
        in.in_place_codec           = false;
        in.next_vmm_growth_bytes    = 64 * MiB;
        in.cutover_peak_extra_bytes = 32 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_NONE);
        CHECK(out.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);

        // Sustained 6 GiB sealed + 16 MiB/step growth ramp simulation!
        auto ramp = make_base_in(24576, 3072, 131072);
        ramp.late_cutover = true;
        ramp.in_place_codec           = false;
        ramp.record_bytes_total       = 4 * MiB;
        ramp.n_sealed_records         = 1536; // 6 GiB sealed!
        ramp.total_records            = 2048;
        ramp.next_vmm_growth_bytes    = 16 * MiB; // 16 MiB/step sustained growth!
        ramp.cutover_peak_extra_bytes = 64 * MiB;
        ramp.quantum_bytes            = 32 * MiB;
        ramp.baseline_free_bytes      = 12288 * MiB;
        ramp.vmm_mapped_bytes         = ramp.n_sealed_records * ramp.record_bytes_total; // the 6 GiB sealed are mapped
        // Start with 2 GiB headroom (3 GiB free vs 1 GiB reserve) and step growth down 16 MiB/step until cutover triggers.
        // New policy (behaviour change for repacked codecs): Stage 1 keeps growing until its next 16 MiB step no longer
        // fits above the reserve, so the cutover starts late and URGENT, and Stage 2 drains the whole sealed backlog in
        // one larger step instead of the old early start with bounded <= 128 MiB quanta.
        bool entered_s2 = false;
        bool reached_s3 = false;
        int64_t evac_rem = 0;
        int     s2_steps = 0;
        for (int step = 0; step < 256; ++step) {
            auto r = llama_kv_tier_step(ramp);
            if (!entered_s2) {
                if (r.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER) {
                    // entered only once the next step no longer fits above the reserve, and urgent (repacked shortfall)
                    CHECK(ramp.free_vram_bytes - ramp.reserve_bytes < ramp.next_vmm_growth_bytes);
                    CHECK(r.urgent_evac);
                    entered_s2 = true;
                    ramp.stage = LLAMA_KV_TIER_STAGE2_CUTOVER;
                    evac_rem   = ramp.n_sealed_records * ramp.record_bytes_total;
                    ramp.free_vram_bytes -= ramp.cutover_peak_extra_bytes;
                    ramp.evac_remaining_bytes = evac_rem;
                } else {
                    ramp.free_vram_bytes -= ramp.next_vmm_growth_bytes;
                    ramp.vmm_mapped_bytes += ramp.next_vmm_growth_bytes;
                    ramp.n_sealed_records += 4;
                }
            } else {
                if (r.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER) {
                    reached_s3 = true;
                    break;
                }
                CHECK(r.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER);
                // the late cutover drains the whole backlog in one urgent step (the old policy: bounded <= 128 MiB steps)
                CHECK(r.urgent_evac);
                CHECK(r.evac_quantum_bytes == evac_rem);
                ++s2_steps;
                // Advance sustained growth (new sealed records + VMM growth) minus evacuated quantum!
                evac_rem = std::max<int64_t>(0, evac_rem - r.evac_quantum_bytes);
                if (evac_rem > 0) {
                    evac_rem += ramp.next_vmm_growth_bytes;
                    ramp.free_vram_bytes -= ramp.next_vmm_growth_bytes;
                }
                ramp.evac_remaining_bytes = evac_rem;
            }
        }
        CHECK(entered_s2);
        CHECK(reached_s3);
        CHECK(s2_steps == 1); // one larger step at cutover

    }
    // the 256 MiB non-urgent cap at the Stage 1 start (start under the reserve)
    {
        auto in = late(24576, 1000, 131072);
        in.vmm_mapped_bytes = 1200 * MiB;
        in.quantum_bytes    = 512 * MiB;
        auto r = llama_kv_tier_step(in);
        CHECK(r.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(!r.urgent_evac);
        CHECK(r.evac_quantum_bytes == 256 * MiB);
    }
    // The move only uses memory above the reserve, 500 MiB headless and 1,024 MiB with a screen: a cache fills in steps of
    // 32 records until it has to move. The late policy moves later than the early one, and what the move takes (record
    // metadata in steps of 256 records, 40 MiB for slots and staging) leaves the reserve free.
    for (const bool headless : { true, false }) {
        const int64_t total   = 12288 * MiB, reserve = (headless ? 500 : 1024) * MiB, room = 4000 * MiB;
        const int64_t records = 4096, rec_bytes = 48 * 70144, meta_rec = 48 * 8 * 1200;
        auto peak = [&](int64_t need) {
            const auto p = ggml_kv_tier_meta_plan_layer(8, 1200, uint32_t(records), true, 0, uint32_t(need), uint32_t(need));
            CHECK(int64_t(p.peak_bytes) * 48 >= need * meta_rec);
            return int64_t(p.peak_bytes) * 48 + 40 * MiB;
        };
        int64_t moved_at[2] = { 0, 0 };
        for (const bool late_on : { false, true }) {
            llama_kv_tier_step_in in = make_base_in(total / MiB, (reserve + room) / MiB, records * 128, headless);
            in.late_cutover           = late_on;
            in.baseline_free_bytes    = reserve + room;
            in.record_bytes_total     = rec_bytes;
            in.unit_slot_bytes_total  = rec_bytes / 8;
            in.n_layers               = 48;
            in.keep_floor_cells       = 16384;
            in.keep_cur_cells         = 16384;
            in.window_cells           = 0;
            for (int64_t mapped = 0; mapped + 32 <= records; mapped += 32) {
                in.n_sealed_records         = mapped;
                in.next_needed_records      = mapped + 32;
                in.vmm_mapped_bytes         = mapped * rec_bytes;
                in.free_vram_bytes          = reserve + room - mapped * rec_bytes;
                in.next_vmm_growth_bytes    = 32 * rec_bytes;
                in.cutover_peak_extra_bytes = peak(mapped + 32);
                in.late_peak_bytes          = peak(
                        llama_kv_tier_late_ahead(uint32_t(mapped + 32), uint32_t(mapped), uint32_t(records)));
                in.fixed_meta_bytes_total   = in.cutover_peak_extra_bytes;
                auto out = llama_kv_tier_step(in);
                if (late_on) {
                    CHECK(in.free_vram_bytes - in.next_vmm_growth_bytes >= reserve || out.action != LLAMA_KV_TIER_ACT_NONE);
                }
                if (out.action == LLAMA_KV_TIER_ACT_NONE) {
                    if (late_on) { // a saved chat of 256 records (32,768 cells) restored behind this step: the move has room
                        const int64_t rest = in.free_vram_bytes - in.next_vmm_growth_bytes;
                        CHECK(rest - peak(std::min(records, mapped + 32 + 256)) >= reserve);
                    }
                    continue;
                }
                CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
                CHECK(out.eff_reserve_bytes == reserve);
                llama_kv_tier_budget_est est{};
                est.cutover_peak_extra_bytes = size_t(in.cutover_peak_extra_bytes);
                est.pinned_host_total_bytes  = size_t(records * rec_bytes);
                llama_kv_tier_finalize_peak_admission(out, est, in.free_vram_bytes, in.host_avail_bytes, 0,
                        in.host_floor_bytes, [&](llama_kv_tier_budget_est *) {});
                CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
                CHECK(in.free_vram_bytes - in.cutover_peak_extra_bytes >= reserve);
                moved_at[late_on] = mapped;
                break;
            }
        }
        printf("    reserve %lld MiB: the early move at %lld records, the late one at %lld of %lld that the card holds\n",
                (long long) (reserve / MiB), (long long) moved_at[0], (long long) moved_at[1],
                (long long) (room / rec_bytes));
        CHECK(moved_at[1] > moved_at[0]);
        CHECK((moved_at[1] + 32) * rec_bytes + (moved_at[1] + 32 + 512) * meta_rec + 40 * MiB > room);
    }
    // the rest of the cache fits above the reserve, the move would not: nothing moves
    {
        auto in = late(24576, 1400, 131072);
        in.vmm_mapped_bytes      = in.total_records * in.record_bytes_total - 60 * MiB;
        in.next_vmm_growth_bytes = 32 * MiB;
        in.late_peak_bytes       = 500 * MiB;
        CHECK(llama_kv_tier_step(in).action == LLAMA_KV_TIER_ACT_NONE);
        in.vmm_mapped_bytes = in.n_sealed_records * in.record_bytes_total;
        CHECK(llama_kv_tier_step(in).action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        in.next_vmm_growth_bytes = 0; // nothing to grow: the cells stay
        CHECK(llama_kv_tier_step(in).action == LLAMA_KV_TIER_ACT_NONE);
    }
    // the cutover peak may borrow half of the reserve in the final admission when the caller allows it (after a refused
    // cutover only, where the prompt would fail)
    {
        auto in = make_base_in(24576, 1600, 131072, false);
        in.next_vmm_growth_bytes = 700 * MiB;
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        llama_kv_tier_budget_est est{};
        est.pinned_host_total_bytes = 256 * size_t(MiB);
        llama_kv_tier_step_in tight = in;
        tight.free_vram_bytes = 1080 * MiB;
        // The cutover peak may borrow part of the reserve when the caller allows it: the same tight case is admitted
        // when the peak fits above (reserve - borrow), and still rejected when it does not.
        {
            auto dec_borrow = llama_kv_tier_step(tight);
            dec_borrow.action     = LLAMA_KV_TIER_ACT_BEGIN_CUTOVER;
            dec_borrow.next_stage = LLAMA_KV_TIER_STAGE2_CUTOVER;
            dec_borrow.budget_infeasible = false;
            const int64_t res    = dec_borrow.eff_reserve_bytes;
            const int64_t borrow = llama_kv_tier_cutover_peak_borrow(res);
            CHECK(borrow == res / 2);
            llama_kv_tier_budget_est est_b = est;
            est_b.cutover_peak_extra_bytes = size_t(std::max<int64_t>(0, tight.free_vram_bytes - (res - borrow)));
            auto dec_in = dec_borrow;
            llama_kv_tier_finalize_peak_admission(dec_in, est_b, tight.free_vram_bytes,
                    16384 * MiB, 0, 5120 * MiB, [&](llama_kv_tier_budget_est *) {}, borrow);
            CHECK(dec_in.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
            CHECK(!dec_in.budget_infeasible);
            auto dec_nob = dec_borrow;   // without the allowance the same peak is over the headroom
            llama_kv_tier_finalize_peak_admission(dec_nob, est_b, tight.free_vram_bytes,
                    16384 * MiB, 0, 5120 * MiB, [&](llama_kv_tier_budget_est *) {});
            CHECK(est_b.cutover_peak_extra_bytes == 0 || dec_nob.action == LLAMA_KV_TIER_ACT_NONE);
            llama_kv_tier_budget_est est_over = est_b;
            est_over.cutover_peak_extra_bytes += size_t(MiB);
            auto dec_over = dec_borrow;
            llama_kv_tier_finalize_peak_admission(dec_over, est_over, tight.free_vram_bytes,
                    16384 * MiB, 0, 5120 * MiB, [&](llama_kv_tier_budget_est *) {}, borrow);
            CHECK(dec_over.action == LLAMA_KV_TIER_ACT_NONE);
            CHECK(dec_over.budget_infeasible);
        }
    }
}

// GH #252: Windows WDDM device-wide NVML free-VRAM clamp helper & env kill-switch unit tests.
static void test_gh252_win_nvml_vram_clamp() {
    printf("[A12] GH #252 Windows WDDM NVML free-VRAM clamp & env kill switch\n");

    // NVML reports less free VRAM (e.g. DWM/browser holding 2 GiB missed by cudaMemGetInfo) -> clamp down.
    CHECK(ggml_cuda_win_vram_clamp_free(size_t(4096) * MiB, size_t(2048) * MiB) == size_t(2048) * MiB);
    // NVML reports more free VRAM than CUDA per-process estimate -> keep stricter CUDA estimate.
    CHECK(ggml_cuda_win_vram_clamp_free(size_t(1500) * MiB, size_t(2500) * MiB) == size_t(1500) * MiB);
    // Boundary values (0 and equal).
    CHECK(ggml_cuda_win_vram_clamp_free(size_t(1024) * MiB, 0) == 0);
    CHECK(ggml_cuda_win_vram_clamp_free(0, size_t(1024) * MiB) == 0);
    CHECK(ggml_cuda_win_vram_clamp_free(size_t(3000) * MiB, size_t(3000) * MiB) == size_t(3000) * MiB);

    // Env kill switch parsing (default ON; 0/false/off/no disable case-insensitively).
    CHECK(ggml_cuda_win_nvml_enabled_from_env(nullptr));
    CHECK(ggml_cuda_win_nvml_enabled_from_env(""));
    CHECK(ggml_cuda_win_nvml_enabled_from_env("1"));
    CHECK(ggml_cuda_win_nvml_enabled_from_env("true"));
    CHECK(ggml_cuda_win_nvml_enabled_from_env("ON"));
    CHECK(!ggml_cuda_win_nvml_enabled_from_env("0"));
    CHECK(!ggml_cuda_win_nvml_enabled_from_env("false"));
    CHECK(!ggml_cuda_win_nvml_enabled_from_env("FALSE"));
    CHECK(!ggml_cuda_win_nvml_enabled_from_env("off"));
    CHECK(!ggml_cuda_win_nvml_enabled_from_env("Off"));
    CHECK(!ggml_cuda_win_nvml_enabled_from_env("no"));
    CHECK(!ggml_cuda_win_nvml_enabled_from_env("NO"));
    printf("    PASS: test_gh252_win_nvml_vram_clamp\n");
}

// GH #252: llama_kv_cells::seq_n_cells(seq_id, p_min) exact parity & O(min(below, above)) scaling at 250K.
static void test_gh252_swa_seq_n_cells() {
    printf("[A13] GH #252 SWA seq_n_cells(seq_id, p_min) parity & 250K performance guard\n");

    auto ref_count = [](const llama_kv_cells & cells, llama_seq_id s, llama_pos p_min) -> uint32_t {
        const auto & sp = cells.seq_pos_get(s);
        return (uint32_t) std::distance(sp.lower_bound({ p_min, 0 }), sp.end());
    };

    // 1. Small exhaustive check with gaps (sinks + VISSPEC-DRAFT image gaps + wrap).
    {
        llama_kv_cells cells;
        cells.resize(64);
        CHECK(cells.seq_n_cells(0, 0) == 0);
        CHECK(cells.seq_n_cells(0, 10) == 0);

        const std::vector<llama_pos> positions = {
            0, 1, 2, 3,             // sinks
            10, 11, 12,             // gap 4..9
            50, 51, 52, 53, 54,     // gap 13..49
            1000, 1001, 1002        // large gap
        };
        for (uint32_t i = 0; i < positions.size(); ++i) {
            cells.pos_set(i, positions[i]);
            cells.seq_add(i, 0);
        }
        for (llama_pos q : { -5, 0, 1, 3, 4, 9, 10, 11, 12, 13, 49, 50, 52, 54, 55, 999, 1000, 1002, 1003, 5000 }) {
            CHECK(cells.seq_n_cells(0, q) == ref_count(cells, 0, q));
        }
    }

    // 2. 250K-cell windowed SWA scale & latency guard (regression check for the ~11 ms O(N) std::distance cliff).
    {
        constexpr uint32_t N = 250496;
        llama_kv_cells cells;
        cells.resize(N);
        for (uint32_t i = 0; i < 250025; ++i) {
            cells.pos_set(i, (llama_pos) i);
            cells.seq_add(i, 0);
        }
        CHECK(cells.seq_n_cells(0, 0)      == 250025);
        CHECK(cells.seq_n_cells(0, 169)    == 250025 - 169);
        CHECK(cells.seq_n_cells(0, 249900) == 250025 - 249900);
        CHECK(cells.seq_n_cells(0, 250025) == 0);

        const auto t0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        for (int r = 0; r < 20; ++r) {
            acc += cells.seq_n_cells(0, 128 + r);
            acc += cells.seq_n_cells(0, 249900 + r);
        }
        const double ms_per_call = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() / 40.0;
        CHECK(acc > 0);
        CHECK(ms_per_call < 2.0);
        printf("    250K seq_n_cells avg = %.4f ms/call (limit < 2.0 ms) PASS\n", ms_per_call);
    }
}

// GH #264: 2-GPU layer-split (-sm layer) host-resident MUL_MAT_ID routing regression test.
// Verifies 1.moe-layer routes prompt batches (>= offload threshold) to the layer's owning GPU,
// keeps decode batches (< offload threshold) on CPU (avoiding per-token host expert uploads),
// and honors --no-op-offload (op_offload = false).
static void test_gh264_moe_layer_split_routing() {
    printf("[A14] GH #264 2-GPU layer-split host MoE routing (decode CPU, prompt owning GPU, --no-op-offload)\n");

    struct mock_gpu_ctx {
        const char * name;
        int64_t      offload_min_batch;
        ggml_backend_buffer_type_t host_buft;
    };

    static const auto mock_buft_get_name = [](ggml_backend_buffer_type_t buft) -> const char * {
        return static_cast<mock_gpu_ctx *>(buft->context)->name;
    };
    static const auto mock_buft_alloc = [](ggml_backend_buffer_type_t buft, size_t size) -> ggml_backend_buffer_t {
        ggml_backend_buffer_t hb = ggml_backend_buft_alloc_buffer(
                static_cast<mock_gpu_ctx *>(buft->context)->host_buft, size);
        if (hb) {
            hb->buft = buft;
        }
        return hb;
    };
    static const auto mock_buft_align = [](ggml_backend_buffer_type_t) -> size_t { return 32; };
    static const auto mock_buft_is_host = [](ggml_backend_buffer_type_t) -> bool { return false; };

    static const auto mock_dev_name = [](ggml_backend_dev_t dev) -> const char * {
        return static_cast<mock_gpu_ctx *>(dev->context)->name;
    };
    static const auto mock_dev_desc = [](ggml_backend_dev_t dev) -> const char * {
        return static_cast<mock_gpu_ctx *>(dev->context)->name;
    };
    static const auto mock_dev_mem = [](ggml_backend_dev_t, size_t * free, size_t * total) {
        *free = size_t(16) * GiB;
        *total = size_t(24) * GiB;
    };
    static const auto mock_dev_type = [](ggml_backend_dev_t) -> enum ggml_backend_dev_type {
        return GGML_BACKEND_DEVICE_TYPE_GPU;
    };
    static const auto mock_dev_props = [](ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
        std::memset(props, 0, sizeof(*props));
        props->name = static_cast<mock_gpu_ctx *>(dev->context)->name;
        props->description = props->name;
        props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
        props->memory_free = size_t(16) * GiB;
        props->memory_total = size_t(24) * GiB;
    };
    static const auto mock_dev_supports_op = [](ggml_backend_dev_t, const struct ggml_tensor *) -> bool {
        return true;
    };
    static const auto mock_dev_supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) -> bool {
        return buft->device == dev;
    };
    static const auto mock_dev_offload_op = [](ggml_backend_dev_t dev, const struct ggml_tensor * op) -> bool {
        auto * mc = static_cast<mock_gpu_ctx *>(dev->context);
        // Mirror ggml-cuda offload heuristic for MUL_MAT_ID: offload only when batch rows >= threshold.
        if (op->op == GGML_OP_MUL_MAT_ID) {
            return op->ne[2] >= mc->offload_min_batch;
        }
        return ggml_nrows(op) >= mc->offload_min_batch;
    };

    static const auto mock_be_name = [](ggml_backend_t be) -> const char * {
        return static_cast<mock_gpu_ctx *>(be->context)->name;
    };
    static const auto mock_be_free = [](ggml_backend_t) {};
    static const auto mock_be_compute = [](ggml_backend_t, struct ggml_cgraph *) -> enum ggml_status {
        return GGML_STATUS_SUCCESS;
    };

    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    CHECK(cpu_be != nullptr);
    if (!cpu_be) {
        return;
    }
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu_be);

    mock_gpu_ctx gctx[2] = {
        { "MOCK_GPU0", 32, cpu_buft },
        { "MOCK_GPU1", 32, cpu_buft },
    };
    ggml_backend_device devs[2]{};
    ggml_backend_buffer_type bufts[2]{};
    ggml_backend bes[2]{};
    for (int i = 0; i < 2; ++i) {
        bufts[i].iface.get_name      = mock_buft_get_name;
        bufts[i].iface.alloc_buffer  = mock_buft_alloc;
        bufts[i].iface.get_alignment = mock_buft_align;
        bufts[i].iface.is_host       = mock_buft_is_host;
        bufts[i].device              = &devs[i];
        bufts[i].context             = &gctx[i];

        devs[i].iface.get_name        = mock_dev_name;
        devs[i].iface.get_description = mock_dev_desc;
        devs[i].iface.get_memory      = mock_dev_mem;
        devs[i].iface.get_type        = mock_dev_type;
        devs[i].iface.get_props       = mock_dev_props;
        devs[i].iface.supports_op     = mock_dev_supports_op;
        devs[i].iface.supports_buft   = mock_dev_supports_buft;
        devs[i].iface.offload_op      = mock_dev_offload_op;
        devs[i].context               = &gctx[i];

        bes[i].iface.get_name      = mock_be_name;
        bes[i].iface.free          = mock_be_free;
        bes[i].iface.graph_compute = mock_be_compute;
        bes[i].device              = &devs[i];
        bes[i].context             = &gctx[i];
    }

    ggml_backend_t sched_bes[3] = { &bes[0], &bes[1], cpu_be };
    ggml_backend_buffer_type_t sched_bufts[3] = { &bufts[0], &bufts[1], cpu_buft };
    // Layer 0..1 owned by GPU0, Layer 2..3 owned by GPU1.
    ggml_backend_t layer_owners[4] = { &bes[0], &bes[0], &bes[1], &bes[1] };

    auto run_case = [&](int64_t n_tokens, bool op_offload, ggml_backend_t expected_be, const char * label) {
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_bes, sched_bufts, 3, 256, false, op_offload);
        CHECK(sched != nullptr);
        ggml_backend_sched_set_moe_cache_layer_backends(sched, layer_owners, 4);

        ggml_context * wctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
        ggml_tensor * w = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, 16, 16, 4);
        ggml_set_name(w, "blk.3.ffn_up_exps.weight");
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, cpu_buft);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_context * gctx_c = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * x   = ggml_new_tensor_3d(gctx_c, GGML_TYPE_F32, 16, 1, n_tokens);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx_c, GGML_TYPE_I32, 2, n_tokens);
        ggml_set_input(x);
        ggml_set_input(ids);
        ggml_tensor * y = ggml_mul_mat_id(gctx_c, w, x, ids);
        ggml_cgraph * gf = ggml_new_graph(gctx_c);
        ggml_build_forward_expand(gf, y);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_backend_t got = ggml_backend_sched_get_tensor_backend(sched, y);
        if (got != expected_be) {
            fprintf(stderr, "FAIL GH #264 [%s]: got=%s expected=%s\n",
                    label, got ? ggml_backend_name(got) : "null", ggml_backend_name(expected_be));
            g_fail++;
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx_c);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    };

    // Decode (n_tokens=1 < 32): MUST run on CPU even though layer 3 is owned by MOCK_GPU1!
    run_case(1,  /*op_offload=*/true,  cpu_be,  "decode-n1-op_offload_on");
    run_case(8,  /*op_offload=*/true,  cpu_be,  "decode-n8-op_offload_on");
    // Prompt (n_tokens=64 >= 32): routes to layer 3's owning GPU (MOCK_GPU1, not MOCK_GPU0) via 1.moe-layer!
    run_case(64, /*op_offload=*/true,  &bes[1], "prompt-n64-op_offload_on");
    // Prompt with --no-op-offload (op_offload=false): MUST stay on CPU!
    run_case(64, /*op_offload=*/false, cpu_be,  "prompt-n64-no_op_offload");

    ggml_backend_free(cpu_be);
    printf("    PASS: test_gh264_moe_layer_split_routing\n");
}

// D=128 / pair128 (H_kv=2 -> H_kv_eff=1, 13 global layers, SJ-KVaRN 4/4) 10 GB headed lifecycle & scaling test.
static void test_pair128_10gb_lifecycle_and_scaling() {
    printf("[A18] D=128 pair128 (13 global layers, H_kv=2->1) 10 GB headed Stage 1 -> 2 -> 3 lifecycle & pool scaling\n");
    const size_t rb = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4); // 35,072 B per packed (D=128, H_kv=2) pair record
    const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_strip(/*heads_local=*/1, rb);
    CHECK(spec.unit_cells == 16);
    CHECK(spec.record_cells == 128);
    CHECK(spec.unit_head_bytes == 4192);
    CHECK(spec.meta_head_bytes == 1536);
    CHECK(spec.record_stride == rb);

    // 10 GB card headed (9,216 MiB cap -> 1,024 MiB reserve), 13 global layers, 250K context (2,048 records = ~906 MiB body)
    llama_kv_tier_step_in in = make_base_in(/*total_mib=*/10240, /*free_mib=*/1700, /*kv_tokens=*/262144, /*headless=*/false);
    in.n_layers                = 13;
    in.in_place_codec          = false;
    in.unit_cells              = 16;
    in.record_cells            = 128;
    in.total_records           = 2048;
    in.n_sealed_records        = 128;  // 16K tokens sealed so far
    in.next_needed_records     = 136;
    in.record_bytes_total      = int64_t(13u * rb);                  // ~445 KiB / record across 13 layers
    in.unit_slot_bytes_total   = int64_t(13u * 4192u);               // ~53.2 KiB / 16-cell strip across 13 layers
    in.fixed_meta_bytes_total  = int64_t(13u * 2048u * 1536u);       // ~39 MiB per-record meta
    in.stage_unit_bytes        = 4192;
    in.stage_copies            = 2;
    in.vmm_mapped_bytes        = 13 * 6 * MiB; // ~78 MiB mapped in Stage 1
    in.next_vmm_growth_bytes   = 0;
    in.cutover_peak_extra_bytes = 64 * MiB;
    in.sinks_cells             = 128;
    in.window_cells            = 8192;
    in.keep_floor_cells        = 51072;
    in.keep_cur_cells          = 51072;

    // 1. Short context with healthy VRAM headroom (1,700 MiB free vs 1,024 reserve + 256 hyst = 1,280): stays Stage 1!
    auto s1 = llama_kv_tier_step(in);
    CHECK(s1.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    CHECK(s1.action == LLAMA_KV_TIER_ACT_NONE);

    // 2. Context grows toward 100K-250K -> free VRAM dips to 1,180 MiB (< 1,280 trigger): begins Stage 2 cutover!
    in.n_sealed_records     = 780;  // ~100K tokens
    in.next_needed_records  = 800;
    in.vmm_mapped_bytes     = 364 * MiB;
    in.free_vram_bytes      = 1180 * MiB;
    in.baseline_free_bytes  = 1700 * MiB;
    auto s2 = llama_kv_tier_step(in);
    CHECK(s2.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
    CHECK(!s2.budget_infeasible);
    CHECK(s2.target_hot_cells >= 51072 + 128 + 8192);

    // 3. Stage 3 steady state -> reset on clear() returns cleanly to Stage 1!
    in.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
    in.clear_requested = true;
    auto rst = llama_kv_tier_step(in);
    CHECK(rst.action == LLAMA_KV_TIER_ACT_RESET_TO_STAGE1);
    CHECK(rst.next_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    printf("    PASS: test_pair128_10gb_lifecycle_and_scaling (Stage 3 hot=%lld cells)\n",
            (long long) s2.target_hot_cells);
}

// Real CUDA VMM test for D=128/pair128 (13 global layers, H_kv_eff=1, 16-cell strips):
// Stage 1 -> Stage 2 -> Stage 3 cutover, downward pool shrink, REAL GGML_OP_LSA_PREFETCH graph execution
// verifying PROTECT_PREV + pf_calls/pf_assigned/pf_hits + byte-exact strip parity, and Stage 3 -> Stage 1 reset!
static void test_cuda_pair128_lifecycle_and_lsa_prefetch(const cuda_tier_procs & p) {
    printf("[B12] CUDA D=128 pair128 (13 global layers) Stage 1->2->3 + shrink + real GGML_OP_LSA_PREFETCH + PROTECT_PREV\n");
    const size_t rb = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4); // 35,072 B
    const uint32_t n_layers = 13;
    const uint32_t n_records = 32; // 32 * 128 = 4,096 cells -> 256 strips of 16 cells per layer
    const llama_kv_tier_spec spec = llama_kv_tier_spec_lsa_strip(/*heads_local=*/1, rb);
    ggml_backend_buffer_type_t buft = llama_kv_tier_get_buffer_type(p.dev, spec);
    CHECK(buft != nullptr);
    if (!buft) {
        return;
    }

    ggml_init_params gp = { (n_layers + 8) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    std::vector<ggml_tensor *> bodies(n_layers, nullptr);
    for (uint32_t l = 0; l < n_layers; ++l) {
        bodies[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, int64_t(rb), n_records);
        char name[64];
        snprintf(name, sizeof(name), "pair128_body_l%u", l);
        ggml_set_name(bodies[l], name);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    CHECK(buf != nullptr);
    if (!buf) {
        ggml_free(ctx);
        return;
    }

    // 1. Stage 1: 100% on-card VMM, 0 pinned host RAM, 0 meta VRAM, use_device_map == false.
    llama_kv_tier_stats st{};
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    CHECK(st.pinned_host_bytes == 0);
    CHECK(st.meta_vram_bytes == 0);
    CHECK(!st.use_device_map);
    CHECK(st.n_layers == n_layers);

    // Populate deterministic record payloads across all 13 layers in Stage 1.
    std::vector<uint8_t> rec_ref(n_records * rb);
    for (uint32_t r = 0; r < n_records; ++r) {
        for (size_t b = 0; b < rb; ++b) {
            rec_ref[r * rb + b] = uint8_t((r * 73u + b * 17u + 11u) & 0xFFu);
        }
    }
    for (uint32_t l = 0; l < n_layers; ++l) {
        ggml_backend_tensor_set(bodies[l], rec_ref.data(), 0, rec_ref.size());
    }

    // 2. Cutover Stage 1 -> Stage 2 -> Stage 3 with 64 hot strip slots + 32 stage slots per layer.
    const uint64_t gen_before = st.graph_generation;
    llama_kv_tier_cutover_params cp{};
    cp.target_hot_units = 64;
    cp.stage_units      = 32;
    cp.sink_units       = 0;
    cp.protect          = 1;
    cp.n_sealed_records = n_records;
    cp.admit_2hit       = false;
    cp.imp_lookahead    = 4;
    cp.meta_records     = n_records;
    CHECK(p.begin(buf, &cp));
    bool done = false;
    for (int step = 0; step < 32 && !done; ++step) {
        done = p.step(buf, 8u << 20, n_records, false, nullptr);
    }
    CHECK(done);
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE3_HYBRID);
    CHECK(st.use_device_map);
    CHECK(st.pinned_host_bytes > 0);
    CHECK(st.active_slots == 64);
    CHECK(st.graph_generation == gen_before + 1);

    // 3. Test live pool shrink (64 -> 32 slots) cleanly in Stage 3.
    CHECK(p.shrink_slots(buf, 32, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.active_slots == 32);

    // 4. Exercise REAL GGML_OP_LSA_PREFETCH through CUDA backend graph compute on layer 0:
    //    (a) Initial own resolve on strips {0, 1, 2, 3} -> loads into hot slots & stamps prev_unit.
    //    (b) Real CUDA graph executing ggml_lsa_prefetch predicting strips {16, 17, 18, 19} with PROTECT_PREV.
    //    (c) Target layer own resolve on {0, 1, 2, 3, 16, 17, 18, 19} -> verifies PROTECT_PREV kept {0..3}
    //        AND {16..19} hit in VRAM as prefetch hits (pf_hits >= 4) with byte-exact strip data!
    const int32_t init_units[4] = { 0, 1, 2, 3 };
    int32_t tbl_init[4] = { -1, -1, -1, -1 };
    CHECK(p.test_resolve(buf, bodies[0], init_units, nullptr, 4, tbl_init, nullptr, 0));
    for (int i = 0; i < 4; ++i) {
        CHECK(tbl_init[i] >= 0 && tbl_init[i] < 32);
    }

    ggml_backend_t cuda_be = ggml_backend_dev_init(p.dev, nullptr);
    CHECK(cuda_be != nullptr);
    if (cuda_be) {
        const uint32_t n_pred_u = n_records * 8u; // 256 16-cell strips
        ggml_init_params gip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gip);

        ggml_tensor * t_desc  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, GGML_SJKVARN_DESC_N_ENTRIES);
        ggml_tensor * t_units = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_pred_u, 1);
        ggml_tensor * t_pf    = ggml_lsa_prefetch(gctx, t_desc, bodies[0], t_units, 16,
                GGML_LSA_PREFETCH_UNITS | GGML_LSA_PREFETCH_PROTECT_PREV, 0);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, t_pf);

        ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(p.dev);
        ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, dev_buft);
        CHECK(gbuf != nullptr);
        if (gbuf) {
            std::vector<int32_t> h_desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
            h_desc[GGML_SJKVARN_DESC_S]     = 0;
            h_desc[GGML_SJKVARN_DESC_B]     = int32_t(n_records * 128u);
            h_desc[GGML_SJKVARN_DESC_B_OLD] = int32_t(n_records * 128u);
            h_desc[GGML_SJKVARN_DESC_N]     = int32_t(n_records * 128u);
            h_desc[GGML_SJKVARN_DESC_G]     = 128;
            h_desc[GGML_SJKVARN_DESC_TABLE] = 0;
            ggml_backend_tensor_set(t_desc, h_desc.data(), 0, h_desc.size() * sizeof(int32_t));

            std::vector<float> h_units(n_pred_u, 0.0f);
            for (int u : { 16, 17, 18, 19 }) {
                h_units[u] = 1.0f;
            }
            ggml_backend_tensor_set(t_units, h_units.data(), 0, h_units.size() * sizeof(float));

            CHECK(ggml_backend_graph_compute(cuda_be, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cuda_be);

            CHECK(p.get_stats(buf, &st));
            CHECK(st.pf_calls >= 1);
            CHECK(st.pf_assigned >= 4);

            // Now run target layer's own resolve on BOTH prior strips {0..3} and prefetched strips {16..19}!
            const int32_t verify_units[8] = { 0, 1, 2, 3, 16, 17, 18, 19 };
            int32_t tbl_after[8] = {};
            std::vector<uint8_t> got_bytes(8 * spec.unit_head_bytes, 0);
            CHECK(p.test_resolve(buf, bodies[0], verify_units, nullptr, 8, tbl_after, got_bytes.data(), spec.unit_head_bytes));
            for (int i = 0; i < 8; ++i) {
                CHECK(tbl_after[i] >= 0 && tbl_after[i] < 32);
            }
            // Verify {0..3} stayed in their exact slots (PROTECT_PREV!) and pf_hits >= 4!
            for (int i = 0; i < 4; ++i) {
                CHECK(tbl_after[i] == tbl_init[i]);
            }
            CHECK(p.get_stats(buf, &st));
            CHECK(st.pf_hits >= 4);
            const uint64_t pf_c = st.pf_calls, pf_a = st.pf_assigned, pf_h = st.pf_hits;

            // Verify byte-exact strip contents for prefetched strip 16 (record 2, sub 0)
            const uint8_t * rec2 = rec_ref.data() + 2 * rb;
            CHECK(std::memcmp(got_bytes.data() + 4 * spec.unit_head_bytes, rec2, 2048) == 0);
            printf("    [B12] real GGML_OP_LSA_PREFETCH verified: pf_calls=%llu pf_assigned=%llu pf_hits=%llu\n",
                    (unsigned long long) pf_c, (unsigned long long) pf_a, (unsigned long long) pf_h);

            // LLAMA_LSA_J3_XLAYER on another layer: scores of strips 40..47 = 8..1, all others not picked
            std::fill(h_units.begin(), h_units.end(), -1.0e30f);
            for (int i = 0; i < 8; ++i) {
                h_units[40 + i] = float(8 - i);
            }
            ggml_backend_tensor_set(t_units, h_units.data(), 0, h_units.size() * sizeof(float));
            auto xlayer = [&](uint32_t il, int k, int safety, float margin) {
                ggml_init_params xip = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context * xctx = ggml_init(xip);
                ggml_tensor * r = ggml_lsa_prefetch(xctx, t_desc, bodies[il], t_units, 16, GGML_LSA_PREFETCH_UNITS, 0);
                r->op_params[3] = int32_t(n_pred_u);
                r->op_params[4] = k;
                r->op_params[5] = safety;
                std::memcpy(&r->op_params[6], &margin, sizeof(margin));
                ggml_cgraph * xgf = ggml_new_graph(xctx);
                ggml_build_forward_expand(xgf, r);
                ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(xctx, dev_buft);
                CHECK(xbuf != nullptr);
                CHECK(ggml_backend_graph_compute(cuda_be, xgf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(cuda_be);
                ggml_backend_buffer_free(xbuf);
                ggml_free(xctx);
                CHECK(p.get_stats(buf, &st));
                return st.xlayer_pf_issued;
            };
            CHECK(xlayer(1, 4, 8, 0.5f) == 0); // this layer has not resolved yet: its demand is unknown
            CHECK(p.test_resolve(buf, bodies[1], init_units, nullptr, 4, tbl_init, nullptr, 0));
            CHECK(xlayer(1, 16, 8, 0.5f) == 4); // the margin leaves strips 40..43
            const int32_t xl_verify[3] = { 40, 42, 100 };
            int32_t xl_tbl[3] = {};
            std::vector<uint8_t> xl_bytes(3 * spec.unit_head_bytes, 0);
            CHECK(p.test_resolve(buf, bodies[1], xl_verify, nullptr, 3, xl_tbl, xl_bytes.data(), spec.unit_head_bytes));
            CHECK(std::memcmp(xl_bytes.data(), rec_ref.data() + 5 * rb, 2048) == 0);
            CHECK(p.get_stats(buf, &st));
            CHECK(st.xlayer_pf_hits == 2 && st.xlayer_pf_waste == 2);
            CHECK(p.test_resolve(buf, bodies[1], init_units, nullptr, 4, tbl_init, nullptr, 0));
            for (int i = 0; i < 4; ++i) {
                CHECK(tbl_init[i] >= 0); // no hot slot was given away
            }
            CHECK(p.test_resolve(buf, bodies[2], init_units, nullptr, 4, tbl_init, nullptr, 0));
            CHECK(xlayer(2, 16, 30, 0.0f) == 6);  // 32 stage slots - 30 = 2 more
            CHECK(xlayer(2, 16, 32, 0.0f) == 6);  // no headroom, and the two unread strips are waste
            CHECK(st.xlayer_pf_hits == 2 && st.xlayer_pf_waste == 4);

            ggml_backend_buffer_free(gbuf);
        }
        ggml_free(gctx);
        ggml_backend_free(cuda_be);
    }

    // 5. Reset Stage 3 -> Stage 1: frees pinned host RAM and returns cleanly to Stage 1!
    CHECK(p.reset(buf, 8, nullptr));
    CHECK(p.get_stats(buf, &st));
    CHECK(st.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM);
    CHECK(st.pinned_host_bytes == 0);
    CHECK(!st.use_device_map);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    printf("    PASS: test_cuda_pair128_lifecycle_and_lsa_prefetch\n");
}

// llama_kv_tier_runtime::ub_headroom_bytes() on a made-up device, without a card: its values are compared with the free memory of the
// whole card, so with LLAMA_FIT_CACHE_MARGIN they have to hold the bytes for the driver as well, once, and a zero stays a zero.
static void test_margin_in_ub_headroom() {
    printf("[UB] prompt batch headroom: the bytes for the driver are in it with the margin on\n");
    ggml_backend_device dev{};
    dev.iface.get_name        = [](ggml_backend_dev_t) -> const char * { return "MOCK_GPU"; };
    dev.iface.get_description = dev.iface.get_name;
    dev.iface.get_type        = [](ggml_backend_dev_t) -> enum ggml_backend_dev_type { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    dev.iface.get_memory      = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = size_t(16 * GiB); *total = size_t(24 * GiB); };
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64);
    CHECK(buf != nullptr);
    if (!buf) {
        return;
    }
    const llama_kv_tier_spec spec = llama_kv_tier_spec_qsa(/*heads=*/2, /*record_stride=*/128 * 1024);
    for (const int64_t keep_free : { 0, 3072 })  // --fit-target
    for (const bool    ceiling : { false, true }) { // --kv-gpu-tokens below the context: no cache has to stay whole on the card
        llama_kv_tier_set_keep_free(&dev, size_t(keep_free * MiB));
        size_t full[2] = {}, least[2] = {};
        for (int on = 0; on < 2; on++) {
            llama_kv_tier_set_test_margin(on);
            llama_kv_tier_runtime rt;
            CHECK(rt.attach(&dev, buf, spec, /*n_layers=*/8, /*total_records=*/1024, /*initial_groups=*/0, ceiling ? 64 * 128 : 0, ceiling));
            bool s1 = false;
            CHECK(rt.ub_headroom_bytes(&dev, 128, 4096, 0, 40, 60, &full[on], &least[on], &s1));
            CHECK(s1);
        }
        printf("  --fit-target %lld MiB, ceiling %d: whole cache %.1f and %.1f MiB, least %.1f and %.1f MiB\n", (long long) keep_free, ceiling,
                double(full[0]) / MiB, double(full[1]) / MiB, double(least[0]) / MiB, double(least[1]) / MiB);
        CHECK(least[0] >= size_t(std::max<int64_t>(keep_free, 1) * MiB));
        CHECK(least[1] == least[0] + size_t(LLAMA_LATE_DRIVER_BYTES));
        CHECK((full[0] == 0) == ceiling);
        CHECK(full[1] == (ceiling ? 0 : full[0] + size_t(LLAMA_LATE_DRIVER_BYTES)));
    }
    llama_kv_tier_set_test_margin(-1);
    llama_kv_tier_set_keep_free(nullptr, 0);
    ggml_backend_buffer_free(buf);
}

// A cache mapped whole at boot (no first ranges armed) on a card with less than the reserve beside it: the boot
// calibration lets it start, a hand-set LLAMA_KV_TIER_RESERVE_MIB stays strict. The free memory is made with a ballast
static void test_cuda_boot_whole_map_calibrates(const cuda_tier_procs & p) {
    printf("[BOOTWHOLE] a cache mapped whole starts with less than the reserve beside it\n");
    test_unsetenv("LLAMA_KV_TIER_RESERVE_MIB"); // set, also to nothing, is strict
    constexpr uint32_t n_records = 320;
    const uint32_t heads = 2;
    const size_t stride = ggml_sj_kvarn_rec_bytes(256, 128, 4, 4) * heads;
    const llama_kv_tier_spec spec = llama_kv_tier_spec_qsa(heads, stride);
    ggml_backend_buffer_type_t buft = p.get_buft(p.dev, &spec);
    CHECK(buft != nullptr);
    ggml_init_params gip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(gip);
    ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(n_records) * int64_t(stride));
    const size_t size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);

    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(p.dev, &free_b, &total_b);
    const size_t want = size + size_t(500 * MiB); // between size + 128 MiB and size + 1,024 MiB
    CHECK(free_b > want);
    ggml_backend_buffer_t ballast = free_b > want ?
            ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(p.dev), free_b - want) : nullptr;
    CHECK(ballast != nullptr);
    if (ballast) {
        ggml_backend_dev_memory(p.dev, &free_b, &total_b);
        printf("  cache %.1f MiB, %.1f MiB free\n", size / double(MiB), free_b / double(MiB));
        CHECK(free_b >= size + size_t(128 * MiB) && free_b < size + size_t(1024 * MiB));

        test_setenv("LLAMA_KV_TIER_RESERVE_MIB", "1024");
        ggml_backend_buffer_t strict = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        CHECK(strict == nullptr);
        ggml_backend_buffer_free(strict);
        test_unsetenv("LLAMA_KV_TIER_RESERVE_MIB");

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        CHECK(buf != nullptr);
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_buffer_free(ballast);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    test_setenv("LLAMA_KV_TIER_HEADLESS", "0"); // the numbers below hold for a card with a screen, also on a machine without one
    if (argc > 1 && std::strcmp(argv[1], "boot-whole") == 0) { // this card test alone; no card = failure
        cuda_tier_procs procs{};
        if (load_cuda_tier_procs(procs) != proc_load_status::OK) {
            fprintf(stderr, "FAIL: no CUDA VMM device\n");
            return 1;
        }
        test_cuda_boot_whole_map_calibrates(procs);
        printf("boot-whole: %d failure(s)\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "release-first") == 0) { // this card test alone; no card = failure
        cuda_tier_procs procs{};
        if (load_cuda_tier_procs(procs) != proc_load_status::OK) {
            fprintf(stderr, "FAIL: no CUDA VMM device\n");
            return 1;
        }
        test_cuda_release_first_cutover(procs);
        printf("release-first: %d failure(s)\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "emergency-move") == 0) { // this card test alone; no card = failure
        cuda_tier_procs procs{};
        if (load_cuda_tier_procs(procs) != proc_load_status::OK) {
            fprintf(stderr, "FAIL: no CUDA VMM device\n");
            return 1;
        }
        test_cuda_emergency_move(procs);
        printf("emergency-move: %d failure(s)\n", g_fail);
        return g_fail ? 1 : 0;
    }
    test_least_bytes();
    test_meta_plan_matches_reserve();
    test_compact_stage_ladder_and_demand_stats();
    test_probation_ring_and_admit_window();
    test_xlayer_headroom_margin_and_traffic();
    test_vram_band_and_hard_caps();
    test_margin_floor();
    test_stage1_triggers_and_hysteresis();
    test_host_ram_5gib_floor_veto();
    test_host_ram_follows_memory_limit();
    test_51072_floor_and_small_card_stage();
    test_stage2_quanta_stage3_protect_and_reset();
    test_default_on_and_qsa_floor();
    test_ub_headroom_and_stage1_priority();
    test_margin_in_ub_headroom();
    test_late_cutover_policy();
    test_issue230_headless_and_explicit_full_gpu_kv();
    test_gh233_win_ram_floor_and_soft_ceiling();
    test_gh237_eager_floor();
    test_gh237_auto_eager_qsa_and_reject_preservation();
    test_bugbash_auto_engage_windows_and_debounce();
    test_emergency_cutover_decision();
    test_gh252_win_nvml_vram_clamp();
    test_gh252_swa_seq_n_cells();
    test_gh264_moe_layer_split_routing();
    test_pair128_10gb_lifecycle_and_scaling();

    cuda_tier_procs procs{};
    const proc_load_status lstat = load_cuda_tier_procs(procs);
    if (lstat == proc_load_status::OK) {
        printf("CUDA VMM device detected (%s): running GPU 3-stage tests...\n", ggml_backend_dev_name(procs.dev));
        test_cuda_meta_reserve_failure_rolls_back(procs);
        test_cuda_inplace_3stage_lifecycle(procs);
        test_cuda_release_first_cutover(procs);
        test_cuda_emergency_move(procs);
        test_cuda_repacked_codecs_and_stage(procs);
        test_cuda_importance_clock_2hit_and_protect(procs);
        test_cuda_probation(procs);
        test_cuda_edge_cases_and_real_graph(procs);
        test_cuda_2card_meta_kv_tier(procs);
        test_cuda_ceiling_lifecycle(procs);
        test_cuda_kv_cache_state_restore(procs);
        test_cuda_chunked_64m_boundary(procs);
        test_cuda_gh233_soft_vs_explicit_ceiling(procs);
        test_cuda_boot_baseline_reconcile(procs);
        test_cuda_boot_whole_map_calibrates(procs);
        test_cuda_margin_gives_way(procs);
        test_cuda_pair128_lifecycle_and_lsa_prefetch(procs);
    } else if (lstat == proc_load_status::MISSING_PROCS) {
        fprintf(stderr, "FAIL: CUDA VMM device present (%s) but required kv-tier proc registrations are missing!\n",
                procs.dev ? ggml_backend_dev_name(procs.dev) : "unknown");
        g_fail++;
    } else {
        printf("No CUDA VMM device available in this environment: CPU pure-function tests passed, CUDA tests skipped.\n");
    }

    if (g_fail == 0) {
        printf("ALL test-kv-tier CHECKS PASSED\n");
        return 0;
    }
    fprintf(stderr, "test-kv-tier FAILED with %d failure(s)\n", g_fail);
    return 1;
}
