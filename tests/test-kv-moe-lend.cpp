// Standalone CPU + mock-VMM unit test for on-demand KV -> MoE expert cache lending (v0.9.3).
// Tests the exact production controller (src/llama-kv-moe-lend.h), tail-slot page planner
// (src/llama-moe-kvtail.h), and ARC/LRU/verify slot engine (src/llama-moe-cache-lru.h) with a
// strict page-accurate mock VMM allocator enforcing EVICT-BEFORE-MAP and ZERO LIVE-OVERLAP.

#include "llama-kv-moe-lend.h"
#include "llama-kv-tier.h"
#include "llama-moe-kvtail.h"
#include "llama-moe-cache-lru.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

// ---- Page-accurate mock CUDA VMM allocator with strict ordering & zero-overlap enforcement ----

enum mock_vmm_event_kind {
    EV_MOE_RETIRE = 1,
    EV_MOE_UNMAP  = 2,
    EV_MOE_MAP    = 3,
    EV_MOE_REVIVE = 4,
    EV_KV_BODY_MAP   = 5,
    EV_KV_BODY_UNMAP = 6,
    EV_KV_IDX_MAP    = 7,
    EV_KV_IDX_UNMAP  = 8,
};

struct mock_vmm_event {
    mock_vmm_event_kind kind;
    size_t              bytes_delta = 0;
    size_t              total_mapped_after = 0;
};

struct mock_vmm_buf {
    size_t               page = 0;
    size_t               reserved_bytes = 0;
    std::vector<uint8_t> mapped; // 1 per mapped 2 MiB page
    size_t               n_mapped = 0;

    void init(size_t bytes, size_t page_bytes) {
        page = page_bytes;
        if (page == 0) {
            reserved_bytes = 0;
            mapped.clear();
            n_mapped = 0;
            return;
        }
        const size_t n_pages = std::max<size_t>(1, (bytes + page - 1) / page);
        reserved_bytes = n_pages * page;
        mapped.assign(n_pages, 0);
        n_mapped = 0;
    }

    size_t mapped_bytes() const { return n_mapped * page; }

    bool range_is_mapped(size_t off, size_t len) const {
        if (len == 0) {
            return true;
        }
        if (page == 0 || off + len > reserved_bytes) {
            return false;
        }
        const size_t first = off / page;
        const size_t last  = (off + len - 1) / page;
        for (size_t p = first; p <= last; ++p) {
            if (!mapped[p]) {
                return false;
            }
        }
        return true;
    }

    // Compute page count change for applying ranges (off, len) without mutating yet.
    void diff_ranges(const std::vector<size_t> & off, const std::vector<size_t> & len,
            std::vector<uint8_t> & want, size_t & add_pages, size_t & rem_pages) const {
        want.assign(mapped.size(), 0);
        for (size_t i = 0; i < off.size(); ++i) {
            if (len[i] == 0) {
                continue;
            }
            const size_t first = off[i] / page;
            const size_t last  = std::min(mapped.size() - 1, (off[i] + len[i] - 1) / page);
            for (size_t p = first; p <= last; ++p) {
                want[p] = 1;
            }
        }
        add_pages = 0;
        rem_pages = 0;
        for (size_t p = 0; p < mapped.size(); ++p) {
            if (want[p] && !mapped[p]) {
                add_pages++;
            } else if (!want[p] && mapped[p]) {
                rem_pages++;
            }
        }
    }
};

struct mock_vmm_device {
    size_t page = size_t(2) << 20; // 2 MiB CUDA VMM granularity
    size_t vram_budget = 0;
    size_t peak_mapped = 0;

    mock_vmm_buf moe_buf;
    mock_vmm_buf kv_body_buf;
    mock_vmm_buf kv_idx_buf;

    std::vector<mock_vmm_event> log;

    size_t total_mapped() const {
        return moe_buf.mapped_bytes() + kv_body_buf.mapped_bytes() + kv_idx_buf.mapped_bytes();
    }

    size_t free_bytes() const {
        const size_t used = total_mapped();
        return vram_budget > used ? (vram_budget - used) : 0;
    }

    bool set_ranges(mock_vmm_buf & buf,
            const std::vector<size_t> & off,
            const std::vector<size_t> & len,
            mock_vmm_event_kind map_ev,
            mock_vmm_event_kind unmap_ev) {
        if (buf.page == 0) {
            return false;
        }
        std::vector<uint8_t> want;
        size_t add_p = 0, rem_p = 0;
        buf.diff_ranges(off, len, want, add_p, rem_p);

        // Enforce strict physical VRAM ceiling BEFORE mapping any new page.
        // Note: ggml_cuda_elastic_set_ranges maps new pages before unmapping removed ones,
        // so peak during the call is total_mapped() + add_p * page.
        if (add_p > 0) {
            const size_t add_b = add_p * buf.page;
            if (total_mapped() + add_b > vram_budget) {
                return false;
            }
            for (size_t p = 0; p < buf.mapped.size(); ++p) {
                if (want[p] && !buf.mapped[p]) {
                    buf.mapped[p] = 1;
                    buf.n_mapped++;
                }
            }
            peak_mapped = std::max(peak_mapped, total_mapped());
            log.push_back({ map_ev, add_b, total_mapped() });
        }
        if (rem_p > 0) {
            const size_t rem_b = rem_p * buf.page;
            for (size_t p = 0; p < buf.mapped.size(); ++p) {
                if (!want[p] && buf.mapped[p]) {
                    buf.mapped[p] = 0;
                    buf.n_mapped--;
                }
            }
            log.push_back({ unmap_ev, rem_b, total_mapped() });
        }
        return true;
    }
};

// Helper: verify every live slot [0, n_live) AND every pad slot [n_slots, n_slots + n_pad) is mapped,
// and verify every resident key in slot_map points to a live mapped slot.
static bool check_moe_live_and_pad_mapped(
        const llama_moe_kvtail & tail,
        const mock_vmm_buf     & buf,
        const moe_cache_lru    & lru,
        const std::vector<std::vector<int32_t>> & slot_maps) {
    if (tail.groups.size() != 1) {
        return false;
    }
    const auto & g = tail.groups[0];
    for (size_t ib = 0; ib < g.banks.size(); ++ib) {
        const size_t base_off = g.banks[ib].first;
        const size_t slot_b   = g.banks[ib].second;
        for (int32_t s = 0; s < g.n_live; ++s) {
            if (!buf.range_is_mapped(base_off + (size_t) s * slot_b, slot_b)) {
                return false;
            }
        }
        // ALL pad slots (including ONEGRAPH n_pf verify-staging slots) MUST stay mapped!
        for (int32_t s = g.n_slots; s < g.n_slots + g.n_pad; ++s) {
            if (!buf.range_is_mapped(base_off + (size_t) s * slot_b, slot_b)) {
                return false;
            }
        }
    }
    for (size_t il = 0; il < slot_maps.size(); ++il) {
        for (int32_t e = 0; e < lru.n_expert; ++e) {
            const int32_t s = slot_maps[il][e];
            if (s != lru.empty) {
                if (s < 0 || s >= g.n_live || lru.list_of[s] < 0) {
                    return false;
                }
            }
        }
    }
    return lru.verify_invariants();
}

// ---- Test 1: Kill switch, defaults, and Windows WDDM gate ----

static void test_kill_switch_and_defaults() {
    bool exp = false;
    // Linux default ON when !legacy
    CHECK(llama_kv_moe_lend_enabled_from(nullptr, /*legacy=*/false, /*win=*/false, &exp) == true);
    CHECK(!exp);
    // LLAMA_DEFAULTS=legacy turns it OFF when unset
    CHECK(llama_kv_moe_lend_enabled_from(nullptr, /*legacy=*/true, /*win=*/false, &exp) == false);
    CHECK(!exp);
    // Kill switch LLAMA_KV_MOE_LEND=0 turns it OFF everywhere
    CHECK(llama_kv_moe_lend_enabled_from("0", /*legacy=*/false, /*win=*/false, &exp) == false);
    CHECK(exp);
    CHECK(llama_kv_moe_lend_enabled_from("0", /*legacy=*/false, /*win=*/true, &exp) == false);
    CHECK(exp);
    // Windows default ON (Win11 RTX 5070 s04 passed 6/6 incl. live reclaim); LLAMA_KV_MOE_LEND=0 disables
    CHECK(llama_kv_moe_lend_enabled_from(nullptr, /*legacy=*/false, /*win=*/true, &exp) == true);
    CHECK(!exp);
    CHECK(llama_kv_moe_lend_enabled_from(nullptr, /*legacy=*/true, /*win=*/true, &exp) == false);
    CHECK(!exp);
    CHECK(llama_kv_moe_lend_enabled_from("1", /*legacy=*/false, /*win=*/true, &exp) == true);
    CHECK(exp);
    // Explicit LLAMA_KV_MOE_LEND=1 overrides LLAMA_DEFAULTS=legacy
    CHECK(llama_kv_moe_lend_enabled_from("1", /*legacy=*/true, /*win=*/false, &exp) == true);
    CHECK(exp);

    // Cell quantization checks
    CHECK(llama_kv_moe_lend_quantize_cells(0, 16384, 16384, 1048576) == 16384);
    CHECK(llama_kv_moe_lend_quantize_cells(0, 16384, 0, 1048576) == 0);
    CHECK(llama_kv_moe_lend_quantize_cells(1, 16384, 0, 1048576) == 16384);
    CHECK(llama_kv_moe_lend_quantize_cells(106000, 16384, 16384, 1048576) == 114688);
    CHECK(llama_kv_moe_lend_quantize_cells(1048576, 16384, 16384, 1048576) == 1048576);
    CHECK(llama_kv_moe_lend_quantize_cells(2000000, 16384, 16384, 1048576) == 1048576);
}

// ---- Test 2: Boot borrow & floor computation across 12/16/24 GB scenarios ----

static void test_boot_borrow_and_floor() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t GiB = size_t(1) << 30;

    // 24 GB card, Mistral 5 Nano -c 1M:
    // ~3.2 GiB SJ-KVaRN body + ~1.06 GiB 8-bit indexer = 4.26 GiB total, ~68 MiB mapped at boot -> ~4.19 GiB unmapped.
    // MoE auto-size with lending = 8.0 GiB -> floor = 8.0 GiB - (4.19 GiB + 64 MiB cushion) ~ 3.75 GiB.
    const size_t unmapped_1m = 4290 * MiB;
    const size_t floor_24g   = llama_kv_moe_lend_compute_floor_bytes(8 * GiB, unmapped_1m, 0);
    CHECK(floor_24g < 8 * GiB);
    CHECK(floor_24g == (8 * GiB) - (unmapped_1m + 64 * MiB));

    // 12 GB card, Mistral 5 Nano -c 1M:
    // MoE auto-size with lending = 3.5 GiB < unmapped_1m -> floor clamps cleanly to min_floor (0 -> n_expert_used slots).
    const size_t floor_12g = llama_kv_moe_lend_compute_floor_bytes(3584 * MiB, unmapped_1m, 0);
    CHECK(floor_12g == 0);

    // Explicit minimum floor honored without exceeding moe_auto_bytes
    const size_t floor_min = llama_kv_moe_lend_compute_floor_bytes(3584 * MiB, unmapped_1m, 256 * MiB);
    CHECK(floor_min == 256 * MiB);
    CHECK(llama_kv_moe_lend_compute_floor_bytes(128 * MiB, unmapped_1m, 256 * MiB) == 128 * MiB);

    // No unmapped KV tail -> floor == full cache (no tail armed)
    CHECK(llama_kv_moe_lend_compute_floor_bytes(4 * GiB, 0, 0) == 4 * GiB);
}

// ---- Test 3: 100K -> 250K -> 500K -> 1M grow & reclaim with strict EVICT-BEFORE-MAP ----

static void test_grow_100k_to_1m_evict_before_map() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t page = 2 * MiB;

    // Mistral 5 Nano-like geometry (scaled to exact 2 MiB VMM pages, 1M context):
    // - SJ-KVaRN body: 8 layers, 1M tokens / 16-token groups = 65536 groups, ~50 KiB/group total -> 3200 MiB total.
    //   16K-token step = 1024 groups = 50 MiB/step (64 steps for 1M).
    // - 8-bit Indexer KV: 8 layers x Q8_0 (136 B/row) x 1M rows = 1088 MiB total (~17 MiB per 16K step).
    // - MoE cache banks: 1 group, 3 weight banks (gate, up, down) of ~1 MiB/slot each = 3 MiB/slot.
    //   Boot with lending: 2048 slots (~6144 MiB) + n_pad=17 (16 ONEGRAPH vstage + 1 spare).
    //   Fixed VRAM budget = floor MoE (600 slots = 1851 MiB) + full 1M body (3200 MiB) + full 1M idx (1088 MiB) + 128 MiB margin.
    const uint32_t kv_max_tok    = 1048576;
    const uint32_t step_tok      = 16384;
    const size_t   body_per_step = 50 * MiB;   // 64 steps = 3200 MiB
    const size_t   idx_per_step  = 17 * MiB;   // 64 steps = 1088 MiB
    const size_t   body_total    = 64 * body_per_step;
    const size_t   idx_total     = 64 * idx_per_step;

    const int32_t  n_layers_moe  = 8;
    const int32_t  n_experts     = 128;
    const int32_t  n_used        = 8;
    const int32_t  n_slots       = 2048;
    const int32_t  n_pf          = 16; // ONEGRAPH verify staging slots
    const int32_t  n_pad         = n_pf + 1;
    const size_t   bank_slot_b   = 1 * MiB; // 3 banks x 1 MiB = 3 MiB/slot

    llama_moe_kvtail tail;
    tail.page = page;
    llama_moe_kvtail_group tg;
    tg.n_slots = n_slots;
    tg.n_pad   = n_pad;
    tg.n_live  = n_slots;
    size_t bank_off = 0;
    for (int ib = 0; ib < 3; ++ib) {
        tg.banks.push_back({ bank_off, bank_slot_b });
        bank_off += (size_t) (n_slots + n_pad) * bank_slot_b;
        bank_off  = (bank_off + 255) / 256 * 256;
    }
    const size_t moe_total_bytes = bank_off;
    const size_t kv_unmapped_boot = (body_total - body_per_step) + (idx_total - idx_per_step);
    const size_t floor_bytes = llama_kv_moe_lend_compute_floor_bytes(moe_total_bytes, kv_unmapped_boot, 0);
    // Compute floor slots matching llama-moe-cache.cpp kvtail_arm()
    tg.n_floor = llama_moe_kvtail_count_slots(floor_bytes, moe_total_bytes, n_used, n_slots,
            [&](int32_t n) { return (size_t) (n + n_pad) * 3 * bank_slot_b; });
    tail.groups.push_back(tg);
    CHECK(tail.armed());
    CHECK(tg.n_floor >= n_used && tg.n_floor < n_slots);

    // Budget holds boot MoE + boot KV (and equals floor MoE + full 1M KV + small headroom).
    mock_vmm_device dev;
    dev.page = page;
    dev.moe_buf.init(moe_total_bytes, page);
    dev.kv_body_buf.init(body_total, page);
    dev.kv_idx_buf.init(idx_total, page);
    const size_t boot_need = tail.mapped() + ((body_per_step + page - 1) / page) * page
                           + ((idx_per_step + page - 1) / page) * page + 32 * MiB;
    const size_t full_need = tail.mapped({ tg.n_floor }) + body_total + idx_total + 32 * MiB;
    dev.vram_budget = std::max(boot_need, full_need);

    // Map boot KV (1 step each) and full boot MoE cache (borrowing the unmapped 4.2 GiB KV tail!).
    CHECK(dev.set_ranges(dev.kv_body_buf, { 0 }, { body_per_step }, EV_KV_BODY_MAP, EV_KV_BODY_UNMAP));
    CHECK(dev.set_ranges(dev.kv_idx_buf,  { 0 }, { idx_per_step  }, EV_KV_IDX_MAP,  EV_KV_IDX_UNMAP));
    {
        std::vector<size_t> off, len;
        tail.ranges(tail.live(), off, len);
        CHECK(dev.set_ranges(dev.moe_buf, off, len, EV_MOE_MAP, EV_MOE_UNMAP));
    }
    CHECK(dev.total_mapped() <= dev.vram_budget);

    // Initialize real production ARC moe_cache_lru!
    moe_cache_lru lru;
    lru.init(n_layers_moe, n_experts, n_slots);
    lru.set_arc(true);
    std::vector<std::vector<int32_t>> slot_maps(n_layers_moe, std::vector<int32_t>(n_experts, lru.empty));
    for (int32_t il = 0; il < n_layers_moe; ++il) {
        lru.slot_map[il] = slot_maps[il].data();
    }

    // Fill cache to simulate warm 100K decode state (both T1 and T2 populated!)
    std::mt19937 rng(42);
    std::vector<moe_cache_lru::fill> fills, cpu;
    auto no_cpu = [](size_t) -> size_t { return 0; };
    for (int step = 0; step < 300; ++step) {
        const int32_t il = step % n_layers_moe;
        int32_t ids[8];
        for (int k = 0; k < 8; ++k) {
            ids[k] = (int32_t) (rng() % n_experts);
        }
        size_t n_hit = 0;
        CHECK(lru.plan(il, ids, 8, 1, 8, 0, no_cpu, fills, cpu, n_hit));
    }
    CHECK(lru.verify_invariants());
    CHECK(lru.n_filled > tg.n_floor); // verify experts actually live in the lent tail!

    llama_kv_moe_lender lender;
    lender.init(kv_unmapped_boot, moe_total_bytes, floor_bytes, n_slots, n_slots, tg.n_floor, 2, 8);

    // Helper: grow KV to target_tok, enforcing strict EVICT-BEFORE-MAP ordering.
    uint32_t cur_steps = 1;
    auto grow_to_tokens = [&](uint32_t target_tok) {
        const uint32_t want_tok   = llama_kv_moe_lend_quantize_cells(target_tok, step_tok, step_tok, kv_max_tok);
        const uint32_t want_steps = want_tok / step_tok;
        lender.tick_call(target_tok, dev.kv_body_buf.mapped_bytes() + dev.kv_idx_buf.mapped_bytes());
        if (want_steps <= cur_steps) {
            return;
        }
        const size_t body_want_b = (size_t) want_steps * body_per_step;
        const size_t idx_want_b  = (size_t) want_steps * idx_per_step;
        const size_t body_add_b  = ((body_want_b + page - 1) / page) * page - dev.kv_body_buf.mapped_bytes();
        const size_t idx_add_b   = ((idx_want_b  + page - 1) / page) * page - dev.kv_idx_buf.mapped_bytes();
        const size_t need_total  = body_add_b + idx_add_b;

        const size_t ev_before = dev.log.size();
        bool did_reclaim = false;
        if (dev.free_bytes() < need_total) {
            const size_t short_b = need_total - dev.free_bytes();
            std::vector<int32_t> out;
            CHECK(tail.plan_drop(short_b, out));
            const int32_t old_live = tail.groups[0].n_live;
            // 1. RETIRE tail slots in LRU/ARC & slot_map FIRST
            for (int32_t s = old_live - 1; s >= out[0]; --s) {
                llama_moe_kvtail_retire(lru, s);
            }
            lru.arc_sync_lengths_force();
            dev.log.push_back({ EV_MOE_RETIRE, 0, dev.total_mapped() });

            // 2. UNMAP retired MoE tail VMM pages SECOND
            std::vector<size_t> off, len;
            tail.ranges(out, off, len);
            const size_t moe_before = dev.moe_buf.mapped_bytes();
            CHECK(dev.set_ranges(dev.moe_buf, off, len, EV_MOE_MAP, EV_MOE_UNMAP));
            const size_t freed = moe_before - dev.moe_buf.mapped_bytes();
            CHECK(freed >= short_b);
            tail.set_live(out);
            did_reclaim = true;
            lender.note_reclaim(freed, dev.kv_body_buf.mapped_bytes() + dev.kv_idx_buf.mapped_bytes(), target_tok);
        }

        // 3. ONLY AFTER MoE tail is retired & unmapped, map the new KV pages!
        CHECK(dev.set_ranges(dev.kv_body_buf, { 0 }, { body_want_b }, EV_KV_BODY_MAP, EV_KV_BODY_UNMAP));
        CHECK(dev.set_ranges(dev.kv_idx_buf,  { 0 }, { idx_want_b  }, EV_KV_IDX_MAP,  EV_KV_IDX_UNMAP));
        cur_steps = want_steps;

        // Verify strict EVICT-BEFORE-MAP ordering in event log for this transition!
        if (did_reclaim) {
            size_t idx_retire = SIZE_MAX, idx_unmap = SIZE_MAX, idx_first_kv_map = SIZE_MAX;
            for (size_t i = ev_before; i < dev.log.size(); ++i) {
                if (dev.log[i].kind == EV_MOE_RETIRE && idx_retire == SIZE_MAX) { idx_retire = i; }
                if (dev.log[i].kind == EV_MOE_UNMAP  && idx_unmap  == SIZE_MAX) { idx_unmap  = i; }
                if ((dev.log[i].kind == EV_KV_BODY_MAP || dev.log[i].kind == EV_KV_IDX_MAP) && idx_first_kv_map == SIZE_MAX) {
                    idx_first_kv_map = i;
                }
            }
            CHECK(idx_retire < idx_unmap);
            CHECK(idx_unmap < idx_first_kv_map);
        }

        // Verify zero live-overlap, all active KV pages mapped, all live & pad MoE slots mapped, ARC clean!
        CHECK(dev.total_mapped() <= dev.vram_budget);
        CHECK(dev.kv_body_buf.range_is_mapped(0, body_want_b));
        CHECK(dev.kv_idx_buf.range_is_mapped(0, idx_want_b));
        CHECK(check_moe_live_and_pad_mapped(tail, dev.moe_buf, lru, slot_maps));

        // Run live decode steps at this depth to confirm misses refill only [0, n_live) and never retired slots!
        for (int d = 0; d < 20; ++d) {
            int32_t ids[8];
            for (int k = 0; k < 8; ++k) { ids[k] = (int32_t) (rng() % n_experts); }
            size_t n_hit = 0;
            CHECK(lru.plan(d % n_layers_moe, ids, 8, 1, 8, 0, no_cpu, fills, cpu, n_hit));
            for (const auto & f : fills) {
                CHECK(f.slot >= 0 && f.slot < tail.groups[0].n_live);
            }
        }
        CHECK(check_moe_live_and_pad_mapped(tail, dev.moe_buf, lru, slot_maps));
    };

    // Walk across 100K -> 250K -> 500K -> 750K -> 1M boundaries!
    for (uint32_t depth : { 100000u, 250000u, 500000u, 750000u, 1048576u }) {
        grow_to_tokens(depth);
    }

    CHECK(dev.peak_mapped <= dev.vram_budget);
    CHECK(lender.n_reclaims >= 4);
    CHECK(lender.high_water_tokens == 1048576u);
    CHECK(tail.groups[0].n_live >= tg.n_floor);
    CHECK(tail.retired() > 0);
}

// ---- Test 4: ARC + ONEGRAPH verify staging (n_pf > 0) + pad-slot protection ----

static void test_arc_onegraph_invariants() {
    constexpr size_t page = 65536;
    const int32_t n_layers = 4;
    const int32_t n_expert = 64;
    const int32_t n_used   = 4;
    const int32_t n_slots  = 128;
    const int32_t n_vstage = 16; // ONEGRAPH verify staging slots in n_pad
    const int32_t n_pad    = n_vstage + 1;
    const size_t  slot_b   = 32768;

    llama_moe_kvtail tail;
    tail.page = page;
    llama_moe_kvtail_group tg;
    tg.n_slots = n_slots;
    tg.n_pad   = n_pad;
    tg.n_floor = 24;
    tg.n_live  = n_slots;
    tg.banks   = { { 0, slot_b }, { (size_t) (n_slots + n_pad) * slot_b, slot_b } };
    tail.groups.push_back(tg);

    mock_vmm_buf buf;
    buf.init((size_t) 2 * (n_slots + n_pad) * slot_b, page);
    {
        std::vector<size_t> off, len;
        tail.ranges(tail.live(), off, len);
        std::vector<uint8_t> want;
        size_t a = 0, r = 0;
        buf.diff_ranges(off, len, want, a, r);
        buf.mapped = want;
        buf.n_mapped = a;
    }

    moe_cache_lru lru;
    lru.init(n_layers, n_expert, n_slots);
    lru.set_arc(true);
    std::vector<std::vector<int32_t>> slot_maps(n_layers, std::vector<int32_t>(n_expert, lru.empty));
    for (int32_t il = 0; il < n_layers; ++il) {
        lru.slot_map[il] = slot_maps[il].data();
    }

    // Populate T1 and T2 + ghosts
    std::mt19937 rng(99);
    std::vector<moe_cache_lru::fill> fills, cpu;
    for (int step = 0; step < 250; ++step) {
        int32_t ids[4];
        for (int k = 0; k < 4; ++k) { ids[k] = (int32_t) (rng() % n_expert); }
        size_t n_hit = 0;
        CHECK(lru.plan(step % n_layers, ids, 4, 1, n_used, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit));
    }
    CHECK(lru.verify_invariants());

    // Drop half the slots and verify ARC invariants + pad mapping + plan_verify()!
    std::vector<int32_t> out;
    CHECK(tail.plan_drop(tail.droppable() / 2, out));
    for (int32_t s = tail.groups[0].n_live - 1; s >= out[0]; --s) {
        llama_moe_kvtail_retire(lru, s);
    }
    lru.arc_sync_lengths_force();
    tail.set_live(out);
    {
        std::vector<size_t> off, len;
        tail.ranges(tail.live(), off, len);
        std::vector<uint8_t> want;
        size_t a = 0, r = 0;
        buf.diff_ranges(off, len, want, a, r);
        buf.mapped = want;
        buf.n_mapped = 0;
        for (uint8_t m : buf.mapped) { buf.n_mapped += m; }
    }
    CHECK(check_moe_live_and_pad_mapped(tail, buf, lru, slot_maps));

    // Exercise ONEGRAPH plan_verify() with speculative rows after tail drop!
    // Must only read/write [0, n_live) or vstage pad slots [n_slots, n_slots + n_vstage), NEVER [n_live, n_slots)!
    int32_t verify_ids[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }; // 3 tokens x 4 experts
    int32_t out_slots[12]  = {};
    size_t  n_hit = 0;
    std::vector<std::pair<int32_t, int32_t>> upd;
    CHECK(lru.plan_verify(0, verify_ids, 12, n_used, 1, n_vstage, fills, out_slots, n_hit, &upd, nullptr));
    for (int i = 0; i < 12; ++i) {
        const int32_t s = out_slots[i];
        const bool in_live  = (s >= 0 && s < tail.groups[0].n_live);
        const bool in_stage = (s >= n_slots && s < n_slots + n_vstage);
        CHECK(in_live || in_stage);
    }
    for (const auto & f : fills) {
        const bool in_live  = (f.slot >= 0 && f.slot < tail.groups[0].n_live);
        const bool in_stage = (f.slot >= n_slots && f.slot < n_slots + n_vstage);
        CHECK(in_live || in_stage);
    }
    CHECK(lru.verify_invariants());
}

// ---- Test 5: Shrink-back with hysteresis, cooldown, and immediate full reset ----

static void test_shrink_hysteresis_and_reset() {
    llama_kv_moe_lender lender;
    lender.init(/*unmapped=*/4096, /*moe=*/8192, /*floor=*/4096, 1000, 1000, 500, /*hyst_steps=*/2, /*cooldown=*/8);

    const uint32_t step = 1024;
    const uint32_t boot = 1024;

    // Simulate a reclaim at high water = 20 steps (20 * 1024)
    lender.note_reclaim(1024, 2048, 327680);
    CHECK(lender.calls_since_drop == 0);

    // Dip of 1 step (< hyst_steps=2): NEVER shrink even after cooldown!
    for (int i = 0; i < 10; ++i) {
        lender.tick_call(300000, 2048);
    }
    CHECK(!lender.should_shrink(20 * step, 19 * step, step, boot, false));

    // Reclaim again to reset cooldown
    lender.note_reclaim(512, 2560, 340000);
    // Drop of 5 steps (>= hyst_steps=2), but cooldown NOT met yet (calls_since_drop < 8): MUST NOT shrink!
    for (int i = 0; i < 7; ++i) {
        lender.tick_call(200000, 2560);
        CHECK(!lender.should_shrink(20 * step, 15 * step, step, boot, false));
        CHECK(!lender.can_return_to_moe(false));
    }
    // 8th call meets cooldown -> shrink & return allowed!
    lender.tick_call(200000, 2560);
    CHECK(lender.should_shrink(20 * step, 15 * step, step, boot, false));
    CHECK(lender.can_return_to_moe(false));
    lender.note_return(512);
    CHECK(lender.n_returns == 1 && lender.bytes_returned == 512);

    // Full context reset (seq_rm / clear -> want <= boot): MUST bypass cooldown and shrink immediately!
    lender.note_reclaim(512, 2560, 340000);
    CHECK(lender.calls_since_drop == 0);
    CHECK(lender.should_shrink(20 * step, boot, step, boot, /*full_reset=*/true));
    CHECK(lender.can_return_to_moe(/*full_reset=*/true));
    // Also when want <= boot even with full_reset=false flag
    CHECK(lender.should_shrink(20 * step, boot, step, boot, /*full_reset=*/false));
}

// ---- Test 6: Multi-slot seq_rm (--kv-unified / paged shared record pool) ----

static void test_multislot_seq_rm() {
    constexpr size_t MiB  = size_t(1) << 20;
    constexpr size_t page = 2 * MiB;

    // 4-slot paged shared SJ-KVaRN record pool (1024 total groups, 2 MiB/group = 2048 MiB)
    // Free list maintained descending (lowest ID on top, matching llama-kv-elastic.cpp sj_kvarn_free_put!).
    const uint32_t n_total_g = 1024;
    const uint32_t step_g    = 64;
    const size_t   g_bytes   = 2 * MiB;

    std::vector<int32_t>  free_list(n_total_g);
    std::vector<uint32_t> ref_cnt(n_total_g, 0);
    for (uint32_t i = 0; i < n_total_g; ++i) {
        free_list[i] = (int32_t) (n_total_g - 1 - i); // back() == 0
    }
    auto alloc_g = [&]() -> int32_t {
        const int32_t r = free_list.back();
        free_list.pop_back();
        ref_cnt[(size_t) r] = 1;
        return r;
    };
    auto free_put = [&](int32_t r) {
        ref_cnt[(size_t) r] = 0;
        free_list.insert(std::lower_bound(free_list.begin(), free_list.end(), r, std::greater<int32_t>()), r);
    };
    auto hw_g = [&]() -> uint32_t {
        uint32_t h = n_total_g;
        while (h > 0 && ref_cnt[h - 1] == 0) {
            --h;
        }
        return h;
    };

    // Set up mock VMM device + MoE tail
    llama_moe_kvtail tail;
    tail.page = page;
    llama_moe_kvtail_group tg;
    tg.n_slots = 512;
    tg.n_pad   = 9;
    tg.n_floor = 64;
    tg.n_live  = 512;
    tg.banks   = { { 0, 4 * MiB } };
    tail.groups.push_back(tg);

    mock_vmm_device dev;
    dev.page = page;
    dev.kv_body_buf.init((size_t) n_total_g * g_bytes, page);
    dev.moe_buf.init((size_t) (tg.n_slots + tg.n_pad) * 4 * MiB, page);
    dev.vram_budget = dev.moe_buf.reserved_bytes + step_g * g_bytes + 64 * MiB;
    CHECK(dev.set_ranges(dev.kv_body_buf, { 0 }, { step_g * g_bytes }, EV_KV_BODY_MAP, EV_KV_BODY_UNMAP));
    {
        std::vector<size_t> off, len;
        tail.ranges(tail.live(), off, len);
        CHECK(dev.set_ranges(dev.moe_buf, off, len, EV_MOE_MAP, EV_MOE_UNMAP));
    }

    llama_kv_moe_lender lender;
    lender.init((n_total_g - step_g) * g_bytes, dev.moe_buf.reserved_bytes, 64 * 4 * MiB, 512, 512, 64, 2, 4);

    // 4 sequences allocate 128 groups each (512 groups total -> HW = 512)
    std::vector<int32_t> seq_recs[4];
    for (int s = 0; s < 4; ++s) {
        for (int k = 0; k < 128; ++k) {
            seq_recs[s].push_back(alloc_g());
        }
    }
    CHECK(hw_g() == 512);

    // Map up to HW = 512 (reclaiming from MoE tail first)
    uint32_t mapped_g = step_g;
    {
        const size_t need = (512 - mapped_g) * g_bytes;
        const size_t short_b = need > dev.free_bytes() ? (need - dev.free_bytes()) : 0;
        if (short_b > 0) {
            std::vector<int32_t> out;
            CHECK(tail.plan_drop(short_b, out));
            std::vector<size_t> off, len;
            tail.ranges(out, off, len);
            CHECK(dev.set_ranges(dev.moe_buf, off, len, EV_MOE_MAP, EV_MOE_UNMAP));
            tail.set_live(out);
            lender.note_reclaim(short_b, 512 * g_bytes, 512 * 16);
        }
        CHECK(dev.set_ranges(dev.kv_body_buf, { 0 }, { 512 * g_bytes }, EV_KV_BODY_MAP, EV_KV_BODY_UNMAP));
        mapped_g = 512;
    }
    const int32_t live_after_grow = tail.groups[0].n_live;
    CHECK(live_after_grow < 512);

    // seq_rm on middle sequences 1 and 2 -> leaves holes [128..384), HW stays 512 because seq 3 holds [384..512)!
    for (int s : { 1, 2 }) {
        for (int32_t r : seq_recs[s]) { free_put(r); }
        seq_recs[s].clear();
    }
    CHECK(hw_g() == 512);
    // New allocations for seq 1 reuse lowest holes (< 512), NEVER pushing HW past 512!
    for (int k = 0; k < 64; ++k) {
        const int32_t r = alloc_g();
        CHECK(r >= 128 && r < 256);
        seq_recs[1].push_back(r);
    }
    CHECK(hw_g() == 512);

    // Now seq_rm seq 3 -> HW drops from 512 down to 192!
    for (int32_t r : seq_recs[3]) { free_put(r); }
    seq_recs[3].clear();
    CHECK(hw_g() == 192);

    // Advance cooldown -> hysteresis satisfied (512 - 192 = 320 >= 2 * 64) -> unmap KV tail & return to MoE!
    for (int i = 0; i < 4; ++i) {
        lender.tick_call(192 * 16, mapped_g * g_bytes);
    }
    const uint32_t want_g = llama_kv_moe_lend_quantize_cells(hw_g(), step_g, step_g, n_total_g);
    CHECK(want_g == 192);
    CHECK(lender.should_shrink(mapped_g, want_g, step_g, step_g, false));
    CHECK(dev.set_ranges(dev.kv_body_buf, { 0 }, { want_g * g_bytes }, EV_KV_BODY_MAP, EV_KV_BODY_UNMAP));
    mapped_g = want_g;
    {
        std::vector<int32_t> up;
        tail.plan_grow(dev.free_bytes(), up);
        CHECK(up[0] > live_after_grow);
        std::vector<size_t> off, len;
        tail.ranges(up, off, len);
        CHECK(dev.set_ranges(dev.moe_buf, off, len, EV_MOE_MAP, EV_MOE_UNMAP));
        tail.set_live(up);
        lender.note_return(up[0] - live_after_grow);
    }
    CHECK(tail.groups[0].n_live > live_after_grow);

    // Clear all remaining sequences -> full reset returns ALL 512 slots!
    for (int s : { 0, 1 }) {
        for (int32_t r : seq_recs[s]) { free_put(r); }
        seq_recs[s].clear();
    }
    CHECK(hw_g() == 0);
    CHECK(lender.should_shrink(mapped_g, step_g, step_g, step_g, true));
    CHECK(dev.set_ranges(dev.kv_body_buf, { 0 }, { step_g * g_bytes }, EV_KV_BODY_MAP, EV_KV_BODY_UNMAP));
    {
        std::vector<int32_t> up;
        tail.plan_grow(dev.free_bytes(), up);
        CHECK(up[0] == 512);
        std::vector<size_t> off, len;
        tail.ranges(up, off, len);
        CHECK(dev.set_ranges(dev.moe_buf, off, len, EV_MOE_MAP, EV_MOE_UNMAP));
        tail.set_live(up);
    }
    CHECK(tail.groups[0].n_live == 512);
    CHECK(dev.total_mapped() <= dev.vram_budget);
}

// ---- Test 7: OOM / cap floor fallback (never drops below n_floor, zero corruption) ----

static void test_oom_floor_fallback() {
    constexpr size_t page = 65536;
    const int32_t n_slots = 64;
    const int32_t n_floor = 8; // n_expert_used
    const int32_t n_pad   = 9;
    const size_t  slot_b  = 32768;

    llama_moe_kvtail tail;
    tail.page = page;
    llama_moe_kvtail_group tg;
    tg.n_slots = n_slots;
    tg.n_pad   = n_pad;
    tg.n_floor = n_floor;
    tg.n_live  = n_slots;
    tg.banks   = { { 0, slot_b } };
    tail.groups.push_back(tg);

    moe_cache_lru lru;
    lru.init(2, 32, n_slots);
    lru.set_arc(true);
    std::vector<std::vector<int32_t>> slot_maps(2, std::vector<int32_t>(32, lru.empty));
    lru.slot_map[0] = slot_maps[0].data();
    lru.slot_map[1] = slot_maps[1].data();
    std::vector<moe_cache_lru::fill> fills, cpu;
    for (int e = 0; e < 32; ++e) {
        int32_t id = e;
        size_t nh = 0;
        CHECK(lru.plan(e % 2, &id, 1, 1, 1, 0, [](size_t) { return size_t(0); }, fills, cpu, nh));
    }

    // Request far more than total cache size -> plan_drop returns false, clamps to n_floor!
    std::vector<int32_t> out;
    CHECK(!tail.plan_drop(size_t(100) << 20, out));
    CHECK(out.size() == 1 && out[0] == n_floor);
    for (int32_t s = n_slots - 1; s >= out[0]; --s) {
        llama_moe_kvtail_retire(lru, s);
    }
    lru.arc_sync_lengths_force();
    tail.set_live(out);
    CHECK(tail.groups[0].n_live == n_floor);
    CHECK(tail.droppable() == 0);
    CHECK(lru.verify_invariants());

    // Live slots [0, n_floor) still serve 1-token top-8 cleanly!
    int32_t ids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    size_t nh = 0;
    CHECK(lru.plan(0, ids, 8, 1, 8, 0, [](size_t) { return size_t(0); }, fills, cpu, nh));
    for (const auto & f : fills) {
        CHECK(f.slot >= 0 && f.slot < n_floor);
    }
    CHECK(lru.verify_invariants());
}

// ---- Test 8: Non-VMM fallback (graceful disable, zero crash) ----

static void test_non_vmm_fallback() {
    mock_vmm_device dev;
    dev.page = 0;
    dev.moe_buf.init(1024 * 1024, 0);
    dev.kv_body_buf.init(1024 * 1024, 0);
    CHECK(!dev.set_ranges(dev.kv_body_buf, { 0 }, { 4096 }, EV_KV_BODY_MAP, EV_KV_BODY_UNMAP));

    llama_moe_kvtail tail;
    CHECK(!tail.armed());
    CHECK(tail.droppable() == 0);
    CHECK(tail.retired() == 0);
    std::vector<int32_t> out;
    CHECK(!tail.plan_drop(4096, out) && out.empty());
    tail.plan_grow(4096, out);
    CHECK(out.empty());
}

// ---- Regression Test 9 (P0 #1): Q8_0 multi-stream partial seq_cp via ggml_view_2d ----

static void test_reg_p0_1_q8_view_2d_copy() {
    // Mirrors llama-kv-cache.cpp deferred seq_cp for elastic_idx_on():
    // Q8_0 tensor [128, 64, 2] (row = 136 bytes; 64 rows per stream; 2 streams).
    // Copy only n_copy = 20 rows from stream 0 -> stream 1 using ggml_view_2d and verify:
    //   1) exact quantized byte size (20 * 136 = 2720 B, never elements-vs-bytes overflow),
    //   2) rows [0..20) copied bit-for-bit,
    //   3) rows [20..64) on stream 1 untouched (simulating unmapped tail pages!).
    const int64_t  ne0     = 128;
    const uint32_t kv_rows = 64;
    const uint32_t n_strm  = 2;
    const uint32_t n_copy  = 20;

    ggml_init_params p = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr);
    const size_t row_b = ggml_row_size(GGML_TYPE_Q8_0, ne0);
    CHECK(row_b == 136);
    // Exact production elastic_idx layout: 1D I8 raw_k backing + Q8_0 3D view k + per-stream 2D views!
    ggml_tensor * raw_k = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) ((size_t) kv_rows * n_strm * row_b + 512));
    CHECK(raw_k != nullptr);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, ne0, kv_rows, n_strm);
    CHECK(k != nullptr);
    k->view_src  = raw_k;
    k->view_offs = 0;
    ggml_tensor * k_s0 = ggml_view_2d(ctx, k, ne0, kv_rows, k->nb[1], 0 * k->nb[2]);
    ggml_tensor * k_s1 = ggml_view_2d(ctx, k, ne0, kv_rows, k->nb[1], 1 * k->nb[2]);
    CHECK(k_s0->view_src == raw_k && k_s1->view_src == raw_k);
    CHECK(k->nb[1] == row_b);
    CHECK(k->nb[2] == (size_t) kv_rows * row_b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    CHECK(buf != nullptr);
    CHECK(k->buffer == buf && k_s0->buffer == buf && k_s1->buffer == buf);
    CHECK(k->data == raw_k->data);

    auto * base = (uint8_t *) k->data;
    // Fill stream 0 [0..n_copy) with deterministic pattern, [n_copy..kv_rows) with 0xEE poison
    for (uint32_t r = 0; r < kv_rows; ++r) {
        std::memset(base + (size_t) r * row_b, r < n_copy ? (int) (0x10u + r) : 0xEE, row_b);
    }
    // Fill entire stream 1 with 0x55 sentinel
    std::memset(base + k->nb[2], 0x55, k->nb[2]);

    ggml_tensor * src_v = ggml_view_2d(ctx, k, k->ne[0], n_copy, k->nb[1], 0 * k->nb[2]);
    ggml_tensor * dst_v = ggml_view_2d(ctx, k, k->ne[0], n_copy, k->nb[1], 1 * k->nb[2]);
    ggml_backend_view_init(src_v);
    ggml_backend_view_init(dst_v);
    CHECK(ggml_nbytes(src_v) == (size_t) n_copy * row_b);
    CHECK(ggml_nbytes(dst_v) == (size_t) n_copy * row_b);
    ggml_backend_tensor_copy(src_v, dst_v);

    // Verify rows [0..n_copy) copied accurately and rows [n_copy..kv_rows) untouched!
    for (uint32_t r = 0; r < kv_rows; ++r) {
        const uint8_t want = r < n_copy ? (uint8_t) (0x10u + r) : 0x55u;
        const uint8_t * dst_row = base + k->nb[2] + (size_t) r * row_b;
        for (size_t b = 0; b < row_b; ++b) {
            CHECK(dst_row[b] == want);
            if (dst_row[b] != want) {
                break;
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// ---- Regression Test 10 (P0 #2 + P2 #2): deferred seq_cp retention, pad_step, and [s0..s1] coverage ----

static void test_reg_p0_2_deferred_seq_cp_retention() {
    const uint32_t n_stream = 4;
    const uint32_t kv_rows  = 1048576;
    const uint32_t step     = 16384;
    const uint32_t boot_s0  = 16384;
    const uint32_t pad_step = 256;

    // Stream 0 was seq_rm'd (used_p1[0] == 0) while a chained deferred seq_cp (0 -> 1 -> 2, 40000 cells)
    // is still pending in sc_info! elastic_idx_compute_want MUST retain streams 0 and 1 at >= 49152
    // so elastic_kv_prepare() never unmaps a pending copy source before update() runs.
    const std::vector<uint32_t> used_p1    = { 0, 0, 40000, 0 };
    const std::vector<uint32_t> sc_ssrc    = { 0, 1 };
    const std::vector<uint32_t> sc_sdst    = { 1, 2 };
    const std::vector<uint32_t> sc_n_cells = { 40000, 40000 };
    bool full_reset = true;
    const auto want = llama_kv_moe_lend_compute_idx_want(
            n_stream, kv_rows, pad_step, step, boot_s0,
            used_p1, nullptr, sc_ssrc, sc_sdst, sc_n_cells,
            0, nullptr, 0, 0, false, &full_reset);
    CHECK(want.size() == 4);
    CHECK(want[0] == 49152); // retained despite used_p1[0] == 0!
    CHECK(want[1] == 49152); // retained by reverse-chain propagation!
    CHECK(want[2] == 49152);
    CHECK(want[3] == 0);
    CHECK(!full_reset);      // must NOT trigger full_reset while sc_info retains streams!

    // Also verify P2 #2: active_sinfo [s0..s1] covers interior stream 1 even when strm[] only lists {0, 2}!
    const std::vector<uint32_t> empty_sc;
    const std::vector<uint32_t> used_zero = { 0, 0, 0, 0 };
    const std::vector<uint32_t> strms = { 0, 2 };
    const auto want_sinfo = llama_kv_moe_lend_compute_idx_want(
            n_stream, kv_rows, pad_step, step, boot_s0,
            used_zero, nullptr, empty_sc, empty_sc, empty_sc,
            32768, &strms, /*s0=*/0, /*s1=*/2, /*has_sinfo_range=*/true, &full_reset);
    CHECK(want_sinfo[0] == 32768);
    CHECK(want_sinfo[1] == 32768); // interior stream in [s0..s1] covered!
    CHECK(want_sinfo[2] == 32768);
    CHECK(want_sinfo[3] == 0);
}

// ---- Regression Test 11 (P1 #3): fit_margin_free_mib cap gate on elastic indexer growth ----

static void test_reg_p1_3_fit_margin_cap_gate() {
    constexpr size_t MiB = size_t(1) << 20;
    const size_t fit_floor = 1024 * MiB; // headed 8/10/12 GB cap margin
    const size_t min_keep  = std::max(size_t(128) * MiB, fit_floor);
    const size_t need      = 64 * MiB;

    // Below min_keep + need -> MUST refuse mapping (prevents headed VRAM cap overrun!)
    CHECK(!llama_kv_moe_lend_idx_fits_cap(1050 * MiB, fit_floor, min_keep, need));
    CHECK(!llama_kv_moe_lend_idx_fits_cap(1087 * MiB, fit_floor, min_keep, need));
    // Exactly at min_keep + need -> allowed
    CHECK( llama_kv_moe_lend_idx_fits_cap(1088 * MiB, fit_floor, min_keep, need));
    CHECK( llama_kv_moe_lend_idx_fits_cap(2048 * MiB, fit_floor, min_keep, need));
    // Unset fit_floor (0) -> never artificially blocks
    CHECK( llama_kv_moe_lend_idx_fits_cap(32 * MiB, 0, 128 * MiB, need));
    // With 64 MiB cushion matching pre-map reclaim `req = need + 64 MiB`
    CHECK(!llama_kv_moe_lend_idx_fits_cap(1088 * MiB, fit_floor, min_keep, need, 64 * MiB));
    CHECK(!llama_kv_moe_lend_idx_fits_cap(1151 * MiB, fit_floor, min_keep, need, 64 * MiB));
    CHECK( llama_kv_moe_lend_idx_fits_cap(1152 * MiB, fit_floor, min_keep, need, 64 * MiB));
}

// ---- Regression Test 12 (P1 #4): per-stream shrink evaluation & s > 0 boot floor == 0 ----

static void test_reg_p1_4_per_stream_shrink_and_secondary_floor() {
    const uint32_t step = 16384;
    const uint32_t boot_s0 = 16384;
    llama_kv_moe_lender lender;
    lender.init(4096, 8192, 4096, 1000, 1000, 500, /*hyst_steps=*/2, /*cooldown=*/8);

    // Case A: After cooldown, stream 0 drops by 1 step (< hyst=2, MUST NOT shrink),
    // stream 1 drops by 4 steps (>= hyst=2, MUST shrink), stream 2 stays flat, stream 3 drops to 0 (MUST shrink to 0).
    lender.note_reclaim(1024, 2048, 100000);
    for (int i = 0; i < 8; ++i) { lender.tick_call(65536, 2048); }
    const std::vector<uint32_t> cur_a  = { 4 * step, 6 * step, 3 * step, 1 * step };
    const std::vector<uint32_t> want_a = { 3 * step, 2 * step, 3 * step, 0u       };
    std::vector<uint32_t> target_a;
    CHECK(llama_kv_moe_lend_plan_stream_shrink(lender, cur_a, want_a, step, boot_s0, false, target_a));
    CHECK(target_a[0] == 4 * step); // did NOT shrink (1 step < hyst=2)
    CHECK(target_a[1] == 2 * step); // shrunk (4 steps >= hyst=2)
    CHECK(target_a[2] == 3 * step); // unchanged
    CHECK(target_a[3] == 0u);       // secondary stream (s > 0) shrunk all the way to 0!

    // Case B: During cooldown (calls_since_drop == 0), idle secondary stream s > 0 resetting to 0
    // MUST still unmap cleanly (its own boot floor is 0, NOT boot_s0!), while partial drops wait for cooldown.
    lender.note_reclaim(512, 2560, 100000);
    CHECK(lender.calls_since_drop == 0);
    const std::vector<uint32_t> cur_b  = { 4 * step, 6 * step, 1 * step, 0u };
    const std::vector<uint32_t> want_b = { 2 * step, 2 * step, 0u,       0u };
    std::vector<uint32_t> target_b;
    CHECK(llama_kv_moe_lend_plan_stream_shrink(lender, cur_b, want_b, step, boot_s0, false, target_b));
    CHECK(target_b[0] == 4 * step); // waiting on cooldown
    CHECK(target_b[1] == 6 * step); // waiting on cooldown
    CHECK(target_b[2] == 0u);       // secondary stream reset to its boot floor (0) immediately!
    CHECK(target_b[3] == 0u);
}

// ---- Regression Test 13 (P1 #6): B1 step-down resize() re-arm or clean disarm ----

static void test_reg_p1_6_b1_resize_rearm() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t GiB = size_t(1) << 30;

    // Cache stepped down to 4.5 GiB with 2.0 GiB unmapped KV tail remaining -> re-arm with floor = 4.5 GiB - 2.0 GiB - 64 MiB.
    size_t new_floor = 0;
    CHECK(llama_kv_moe_lend_rearm_floor(4608 * MiB, 2048 * MiB, new_floor));
    CHECK(new_floor == (4608 - 2048 - 64) * MiB);

    // Remaining unmapped KV tail is 0 (KV already 100% mapped) -> disarm cleanly (false).
    CHECK(!llama_kv_moe_lend_rearm_floor(4 * GiB, 0, new_floor));
    CHECK(new_floor == 4 * GiB);

    // Cache is 0 -> disarm cleanly (false).
    CHECK(!llama_kv_moe_lend_rearm_floor(0, 2 * GiB, new_floor));
}

// ---- Regression Test 14 (P1 #7): n_live capacity & graph reset when n_live drops below max_batch * n_used ----

static void test_reg_p1_7_live_cap_and_graph_reset() {
    // Example: max_batch=512, n_expert_used=8, ep_lim=128 -> batch_cap = min(4096, 128) = 128.
    // Dropping 1000 -> 600 stays >= 128 -> NO graph reset needed.
    CHECK(!llama_kv_moe_lend_needs_graph_reset(1000, 600, 512, 8, 128));
    // Dropping 200 -> 128 stays >= 128 -> NO graph reset needed.
    CHECK(!llama_kv_moe_lend_needs_graph_reset(200, 128, 512, 8, 128));
    // Dropping 200 -> 96 crosses below 128 -> MUST reset graphs & gf_res_prev!
    CHECK( llama_kv_moe_lend_needs_graph_reset(200, 96, 512, 8, 128));
    // Dropping 96 -> 64 (still below 128) -> MUST reset graphs & gf_res_prev!
    CHECK( llama_kv_moe_lend_needs_graph_reset(96, 64, 512, 8, 128));
    // No drop (64 -> 64) -> NO graph reset.
    CHECK(!llama_kv_moe_lend_needs_graph_reset(64, 64, 512, 8, 128));

    // Also test case where max_batch * n_used < ep_lim (e.g., max_batch=8, n_used=4, ep_lim=128 -> cap=32).
    CHECK(!llama_kv_moe_lend_needs_graph_reset(64, 32, 8, 4, 128));
    CHECK( llama_kv_moe_lend_needs_graph_reset(64, 24, 8, 4, 128));
}

// ---- Regression Test 15: multi-stream shared batch n_kv alignment prevents idx shrink/remap thrash ----

static void test_reg_idx_shared_batch_no_thrash() {
    const uint32_t step = 16384;
    const uint32_t boot_s0 = 16384;
    llama_kv_moe_lender lender;
    lender.init(4096, 8192, 4096, 1000, 1000, 500, /*hyst_steps=*/2, /*cooldown=*/8);
    lender.note_reclaim(1024, 2048, 100000);
    for (int i = 0; i < 8; ++i) { lender.tick_call(114688, 2048); }

    // 1-step skew (7 vs 6 steps): matches 2u 95.8K/90.5K decode where vmm_preflight_sinfo mapped both to 7 steps.
    std::vector<uint32_t> want_1step = { 7 * step, 6 * step };
    const std::vector<uint8_t> in_both = { 1, 1 };
    llama_kv_moe_lend_align_shared_batch_want(want_1step, in_both, /*full_reset=*/false);
    CHECK(want_1step[0] == 7 * step && want_1step[1] == 7 * step);
    std::vector<uint32_t> target;
    CHECK(!llama_kv_moe_lend_plan_stream_shrink(
            lender, { 7 * step, 7 * step }, want_1step, step, boot_s0, false, target));

    // 2-step skew (8 vs 6 steps >= hyst_steps=2, post-cooldown): must STILL stay aligned and avoid thrashing!
    std::vector<uint32_t> want_2step = { 8 * step, 6 * step };
    llama_kv_moe_lend_align_shared_batch_want(want_2step, in_both, /*full_reset=*/false);
    CHECK(want_2step[0] == 8 * step && want_2step[1] == 8 * step);
    CHECK(!llama_kv_moe_lend_plan_stream_shrink(
            lender, { 8 * step, 8 * step }, want_2step, step, boot_s0, false, target));

    // Interior stream gap [0..2] covered (matches sinfo_s0..sinfo_s1); trailing stream 3 stays 0.
    std::vector<uint32_t> want_gap = { 8 * step, 0u, 6 * step, 0u };
    llama_kv_moe_lend_align_shared_batch_want(want_gap, { 1, 0, 1, 0 }, /*full_reset=*/false);
    CHECK(want_gap[0] == 8 * step && want_gap[1] == 8 * step && want_gap[2] == 8 * step && want_gap[3] == 0u);

    // Single-stream batch leaves idle stream 0 free to shrink to boot/0; full reset leaves all streams untouched.
    std::vector<uint32_t> want_single = { 0u, 6 * step };
    llama_kv_moe_lend_align_shared_batch_want(want_single, { 0, 1 }, /*full_reset=*/false);
    CHECK(want_single[0] == 0u && want_single[1] == 6 * step);

    std::vector<uint32_t> want_reset = { boot_s0, 0u };
    llama_kv_moe_lend_align_shared_batch_want(want_reset, in_both, /*full_reset=*/true);
    CHECK(want_reset[0] == boot_s0 && want_reset[1] == 0u);
}


// ---- KVMU27: dense shared KV pool, a boot share below 100% promises a context the pool never reaches ----
// Numbers of the 2026-12-22 repro (27B AI4, 24dense, -np 4, -c 425984, RTX 3090): weights 13056, recurrent state 1377,
// compute 2150, draft+MTP 443, KV (tail ring + records) 952 + 7053 at 425984 cells, free 23971, margin 1024 MiB.
static void test_kvmu27_dense_pool_ctx() {
    const int64_t MiB = 1;
    const int64_t fixed = 13056 + 1377 + 2150 + 443;
    const double  per_cell = (952.0 + 7053.0) / 425984.0;
    const int64_t free_mib = 23971, margin = 1024;
    auto surplus_full = [&](uint32_t c) -> int64_t { // pool mapped at 100%
        return (free_mib - (fixed + (int64_t) (per_cell * c + 0.5))) - margin;
    };
    auto surplus_share = [&](uint32_t c, int pct) -> int64_t {
        return (free_mib - (fixed + 952 + 1377 * 0 + (int64_t) (7053.0 * c / 425984.0 * pct / 100.0 + 0.5))) - margin;
    };
    (void) MiB;
    // the old fit: the full context does not fit, a 70% boot share does, so the context was kept
    CHECK(surplus_full(425984) < 0);
    CHECK(surplus_share(425984, 70) >= 0);
    // the pool then maps at most the share plus the slack (about 400 MiB at boot): it cannot hold the 385K cells of 4 x 96K
    const int64_t reach_mib = (int64_t) (7053.0 * 0.70) + std::max<int64_t>(0, surplus_share(425984, 70));
    CHECK(reach_mib < (int64_t) (7053.0 * 385000.0 / 425984.0));
    // the new fit: measure at two contexts, take the zero of the line, verify, step down
    const uint32_t align = 256, hi = 425984, lo = (hi / 2 / align) * align;
    uint32_t pick = llama_kv_pool_ctx_from_surplus(lo, surplus_full(lo), hi, surplus_full(hi), align);
    CHECK(pick > lo && pick < hi && pick % align == 0);
    for (int it = 0; it < 12 && surplus_full(pick) < 0 && pick > lo; ++it) {
        pick = llama_kv_pool_ctx_step_down(pick, lo, align);
    }
    CHECK(surplus_full(pick) >= 0);                           // the whole pool fits with the margin
    CHECK(surplus_full(pick + 4 * align) < 0 || pick + 4 * align >= hi); // and it is within a few steps of the largest
    CHECK(pick > (uint32_t) (hi * 0.65) && pick < (uint32_t) (hi * 0.80)); // about 315K cells for this card
    // four users of pick/4 cells each fit by construction (cells map 1:1 to pool bytes at 100% share)
    // edge cases: already fits -> the high context; lo over -> 0 (old path); align 0 safe; step-down stops at lo
    CHECK(llama_kv_pool_ctx_from_surplus(1024, 10, 4096, 5, 256) == 4096);
    CHECK(llama_kv_pool_ctx_from_surplus(1024, -1, 4096, -5, 256) == 0);
    CHECK(llama_kv_pool_ctx_from_surplus(1024, 100, 2048, -100, 0) == 1536);
    CHECK(llama_kv_pool_ctx_step_down(1024, 1024, 256) == 1024);
    CHECK(llama_kv_pool_ctx_step_down(425984, 212992, 256) < 425984);
    // only a model with experts has a lender for the unmapped pool
    CHECK(!llama_kv_pool_share_can_regrow(0));
    CHECK(llama_kv_pool_share_can_regrow(256));
}


// KVMU27 round 2 (COORD numbers, same card): fit target 869 MiB vs runtime keep 1024 (total 24126, free at fit 23971),
// boot free 2011.7 with 4428/5495 MiB of the pool mapped (promise 1067), compute buffer 2113 -> 2529 on the first long prompt.
static void test_kvmu27_keep_line_and_ub_promise() {
    CHECK(llama_kv_pool_margin(869, 24126, 23971, true, 0) == 1024);   // same keep value as the runtime line
    CHECK(llama_kv_pool_margin(869, 24126, 23971, false, 0) == 869);   // not a preset margin: unchanged
    CHECK(llama_kv_pool_margin(869, 24126, 23971, true, 270) == 1294); // + the 270 MiB measured after boot (r2a)
    // r2a: free 2028 after boot, pool 4308 -> 5108 mapped (+800): free should bottom at 1228, it bottomed at 1040 (188 MiB)
    CHECK(2028 - 800 - 1040 == 188);
    CHECK(188 < 270 && 270 - 188 < 128 * 2);                           // default covers it, less than one 128-group step extra
    // the old state: boot free 2011.7, keep 1024 -> room above the line 987 < promise 1067, and the bigger ub took 416 more
    const int64_t free_boot = 2011, keep = 1024, promise = 1067, ub_growth = 2529 - 2113;
    CHECK(free_boot - keep < promise);
    CHECK(free_boot - keep - ub_growth < promise - 400);               // the pool stopped ~400 MiB short (437 observed)
    // ub rung check: avail = free + held; 1024 rows need compute 2529 + headroom (keep 1024) once the promise is held back
    const size_t held = 2113, avail = (size_t) free_boot + held;
    const size_t av = llama_kv_pool_ub_avail(avail, (size_t) promise);
    CHECK(av == 3057);
    CHECK(2529 + 1024 > av);                                           // 1024 rows refused: the pool keeps its room
    CHECK(llama_kv_pool_ub_avail(10000, 1067) == 8933);                // a roomy card keeps its 1024-row rung
    CHECK(2529 + 1024 <= llama_kv_pool_ub_avail(10000, 1067));
    CHECK(llama_kv_pool_ub_avail(500, 1067) == 0);
    // the fit's pick moves down with the larger margin: 155 MiB at 0.0188 MiB per cell
    const double per_cell = (952.0 + 7053.0) / 425984.0;
    const int64_t fixed = 13056 + 1377 + 2150 + 443, free_mib = 23971;
    auto pick_for = [&](int64_t margin) {
        const uint32_t align = 256;
        uint32_t c = (uint32_t) ((free_mib - fixed - margin) / per_cell);
        return (c / align) * align;
    };
    CHECK(pick_for(869) > pick_for(1024) + 7000);
    CHECK(pick_for(1024) < pick_for(869));
}

// ---- Regression Test 16 (GH #282): M-RoPE physical KV cell sizing for Elastic KV VMM steps ----

static void test_reg_gh282_mrope_elastic_body_cells() {
    constexpr uint32_t sink       = 128;
    constexpr uint32_t group      = 128;
    constexpr uint32_t step_g     = 128;  // 16,384 cells/step
    constexpr uint32_t max_groups = 3072; // 393,216 cells

    // 1. Multi-image 2D M-RoPE crossing the first 16,384-token VMM step boundary (Step 1 ceiling = 128 + 128*128 = 16,512)
    //    while 1D temporal pos[0] is still < 16,384 (e.g., 30 images * 576 cells + text = 17,520 cells, pos[0] = 959).
    const uint32_t cells_16k = llama_kv_moe_lend_body_cells_end({ 16936u }, { 584u });
    CHECK(cells_16k == 17520u);
    CHECK(llama_kv_moe_lend_elastic_groups_for(960u, sink, group, step_g, max_groups) == 128u);        // 1D pos under-maps Step 1
    CHECK(llama_kv_moe_lend_elastic_groups_for(cells_16k, sink, group, step_g, max_groups) == 256u);   // physical cells map Step 2

    // Exact boundary check at 16,512 vs 16,513 cells.
    CHECK(llama_kv_moe_lend_elastic_groups_for(16512u, sink, group, step_g, max_groups) == 128u);
    CHECK(llama_kv_moe_lend_elastic_groups_for(16513u, sink, group, step_g, max_groups) == 256u);

    // 2. Exact GH #282 crash boundary: 16 images -> physical cells = 216,110 + 1,592 = 217,702
    //    (crossing Step 13 seal ceiling 1,664*128 + 128 + 4,096 = 217,216) while 1D pos = 209,216 (< 213,120).
    const uint32_t cells_gh282 = llama_kv_moe_lend_body_cells_end({ 216110u }, { 1592u });
    CHECK(cells_gh282 == 217702u);
    CHECK(llama_kv_moe_lend_elastic_groups_for(209216u, sink, group, step_g, max_groups) == 1664u);    // old 1D pos stayed at Step 13
    CHECK(llama_kv_moe_lend_elastic_groups_for(cells_gh282, sink, group, step_g, max_groups) == 1792u); // physical cells map Step 14

    // 3. Multi-stream non-paged sizing takes the maximum per-stream physical cell end.
    const uint32_t multi_end = llama_kv_moe_lend_body_cells_end({ 4000u, 16200u, 500u }, { 128u, 576u, 64u });
    CHECK(multi_end == 16776u);
    CHECK(llama_kv_moe_lend_elastic_groups_for(multi_end, sink, group, step_g, max_groups) == 256u);

    // 4. Anti-false-shrink: when 3D/video M-RoPE leaves 1D pos > 2 steps behind physical cells,
    //    sizing from physical cells keeps want == have and never triggers lender shrink on live records.
    llama_kv_moe_lender lender;
    lender.init(1024ull << 20, 4096ull << 20, 3072ull << 20, 100, 100, 75, /*hyst_steps=*/2, /*cooldown=*/8);
    const uint32_t step_4k_g = 32u; // 4,096 cells/step
    const uint32_t have_g    = llama_kv_moe_lend_elastic_groups_for(17340u, sink, group, step_4k_g, max_groups);
    CHECK(have_g == 160u); // 5 steps
    const uint32_t want_pos_bug = llama_kv_moe_lend_elastic_groups_for(90u, sink, group, step_4k_g, max_groups);
    CHECK(want_pos_bug == 32u);
    CHECK(lender.should_shrink(have_g, want_pos_bug, step_4k_g, step_4k_g, false));   // old 1D pos WOULD falsely shrink live records!
    CHECK(!lender.should_shrink(have_g, have_g, step_4k_g, step_4k_g, false));        // physical cells keep want == have (no shrink)

    // 5. Reset after seq_rm (0 physical cells) cleanly returns to Step 1 and saturates safely near UINT32_MAX.
    CHECK(llama_kv_moe_lend_body_cells_end({ 0u }, { 64u }) == 64u);
    CHECK(llama_kv_moe_lend_elastic_groups_for(64u, sink, group, step_g, max_groups) == 128u);
    CHECK(llama_kv_moe_lend_body_cells_end({ UINT32_MAX - 10u }, { 100u }) == UINT32_MAX);
    CHECK(llama_kv_moe_lend_elastic_groups_for(UINT32_MAX, sink, group, step_g, max_groups) == max_groups);
}

static void test_elastic_soft_floor() {
    const size_t MiB  = size_t(1) << 20;
    const size_t hard = 500*MiB, margin = 128*MiB;
    CHECK(llama_kv_elastic_soft_floor(1024*MiB, 1024*MiB, margin, hard, true)  == hard);       // below the target, down to the hard floor
    CHECK(llama_kv_elastic_soft_floor(1024*MiB, 1024*MiB, margin, hard, false) == 1024*MiB);   // switched off
    CHECK(llama_kv_elastic_soft_floor(500*MiB,  500*MiB,  margin, hard, true)  == 500*MiB);    // target at the hard floor
    CHECK(llama_kv_elastic_soft_floor(300*MiB,  300*MiB,  margin, hard, true)  == 300*MiB);    // and under it
    CHECK(llama_kv_elastic_soft_floor(0,        margin,   margin, hard, true)  == margin);     // no target
    CHECK(llama_kv_elastic_soft_floor(1024*MiB, 1024*MiB, 700*MiB, hard, true) == 700*MiB);    // a larger own margin stays
    CHECK(llama_kv_elastic_soft_floor(1024*MiB, 2048*MiB, 2048*MiB, hard, true) == 2048*MiB);  // never above today's line
}

int main() {
    test_kill_switch_and_defaults();
    test_kvmu27_dense_pool_ctx();
    test_kvmu27_keep_line_and_ub_promise();
    test_boot_borrow_and_floor();
    test_grow_100k_to_1m_evict_before_map();
    test_arc_onegraph_invariants();
    test_shrink_hysteresis_and_reset();
    test_multislot_seq_rm();
    test_oom_floor_fallback();
    test_non_vmm_fallback();
    test_reg_p0_1_q8_view_2d_copy();
    test_reg_p0_2_deferred_seq_cp_retention();
    test_reg_p1_3_fit_margin_cap_gate();
    test_reg_p1_4_per_stream_shrink_and_secondary_floor();
    test_reg_p1_6_b1_resize_rearm();
    test_reg_p1_7_live_cap_and_graph_reset();
    test_reg_idx_shared_batch_no_thrash();
    test_reg_gh282_mrope_elastic_body_cells();
    test_elastic_soft_floor();

    if (g_fail != 0) {
        std::fprintf(stderr, "test-kv-moe-lend: %d FAILED\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "test-kv-moe-lend: ALL 16 SUITES OK\n");
    return 0;
}
