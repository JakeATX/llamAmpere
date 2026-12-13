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

#include "../src/llama-kv-tier.h"
#include "ggml-sjkvarn.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

    // Pool slack calibration: baseline_free = 1,600 MiB -> slack = 256 MiB -> adj_base = 1,344 MiB;
    // eff_reserve must NEVER drop below hard_floor (1,024 MiB on 24 GB).
    llama_kv_tier_vram_band(1024 * MiB, 1024 * MiB, 1600 * MiB, 24576 * MiB, false, &eff_r, &eff_s);
    CHECK(eff_r >= 1024 * MiB);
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
        // (4,800 strips = 76,800 cells, NOT 1200 - 400 = 800 MiB!).
        in.free_vram_bytes = 824 * MiB;
        auto out_press = llama_kv_tier_step(in);
        CHECK(!out_press.budget_infeasible);
        CHECK(out_press.target_hot_units == 4800);
        CHECK(out_press.target_hot_cells == 76800);

        // Severe external pressure pushing below 59,392-cell hard floor -> reject shrink (budget_infeasible=true)!
        in.free_vram_bytes = 400 * MiB; // headroom = -624 -> 1400 - 624 = 776 MiB < 928 MiB floor
        auto out_floor = llama_kv_tier_step(in);
        CHECK(out_floor.budget_infeasible);
        CHECK(out_floor.target_hot_units == 0);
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
        in.unit_cells        = 4;
        in.vmm_mapped_bytes  = 2400 * MiB;
        in.hot_ceiling_cells = 65536; // >= 51072 + 128 + 8192 = 59392 -> valid!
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
    // R4-H2: Explicit valid ceiling triggers Stage 1 -> Stage 2 cutover even when free VRAM is plentiful!
    {
        auto in = make_base_in(24576, 12000, 131072); // plenty of free VRAM (12 GiB >> 1.25 GiB trigger)
        in.sinks_cells           = 0;
        in.window_cells          = 0;
        in.keep_floor_cells      = 51072;
        in.has_hot_ceiling       = true;
        in.hot_ceiling_cells     = 65536; // 512 units of 128 cells
        in.vmm_mapped_bytes      = 512 * in.unit_slot_bytes_total;
        in.next_vmm_growth_bytes = 128 * in.unit_slot_bytes_total; // exceeds 65536-cell ceiling!
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.target_hot_cells <= 65536);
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
    // R4-M3: 2-hit admission enabled when S_target < safe_read_units even with stage_unit_bytes == 0!
    {
        auto in = make_base_in(8192, 900, 262144);
        in.keep_cur_cells   = 98304;
        in.stage_unit_bytes = 0; // no staging
        auto out = llama_kv_tier_step(in);
        CHECK(out.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER);
        CHECK(out.stage_units == 0u);
        CHECK(out.enable_admit_2hit);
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
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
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
            // R4-M3: Fill all 8 hot slots, then verify 2-hit admission works with stage_units == 0!
            const int32_t fill8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            CHECK(p.test_resolve(buf, t0, fill8, nullptr, 8, nullptr, nullptr, 0));
            const int32_t cold21[1] = { 21 };
            int32_t tbl1[1] = { 99 }, tbl2[1] = { 99 };
            CHECK(p.test_resolve(buf, t0, cold21, nullptr, 1, tbl1, nullptr, 0));
            CHECK(tbl1[0] == -1); // 1st hit rejected by 2-hit filter -> host fallback (-1) with stage_units == 0!
            CHECK(p.test_resolve(buf, t0, cold21, nullptr, 1, tbl2, nullptr, 0));
            CHECK(tbl2[0] >= 0);  // 2nd hit admitted to hot slot!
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

int main() {
    test_vram_band_and_hard_caps();
    test_stage1_triggers_and_hysteresis();
    test_host_ram_5gib_floor_veto();
    test_51072_floor_and_small_card_stage();
    test_stage2_quanta_stage3_protect_and_reset();

    cuda_tier_procs procs{};
    const proc_load_status lstat = load_cuda_tier_procs(procs);
    if (lstat == proc_load_status::OK) {
        printf("CUDA VMM device detected (%s): running GPU 3-stage tests...\n", ggml_backend_dev_name(procs.dev));
        test_cuda_inplace_3stage_lifecycle(procs);
        test_cuda_repacked_codecs_and_stage(procs);
        test_cuda_importance_clock_2hit_and_protect(procs);
        test_cuda_edge_cases_and_real_graph(procs);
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
