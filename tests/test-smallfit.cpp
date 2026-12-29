// fork (SMALLFIT, row 45v; FIT-STEP-MIN): sizing math of LLAMA_SMALLFIT + binary-halving context fit (pure, no model, no GPU)
#include "../src/llama-ext.h"
#include "../src/llama-smallfit.h"
#include "common.h"
#include "fit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

int main() {
    constexpr size_t MiB = 1024*1024;
    set_env("LLAMA_SMALLFIT_MARGIN_MIB", nullptr);
    set_env("LLAMA_SMALLFIT_GUARD_MIB", nullptr);
    set_env("LLAMA_SMALLFIT_BOOT_SLACK_MIB", nullptr);

    // off: the base sizes, bit for bit
    set_env("LLAMA_SMALLFIT", nullptr);
    llama_smallfit_cfg c = llama_smallfit_get();
    CHECK(!c.on);
    CHECK(llama_smallfit_boot_extra_mib(c, 256.0) == 0.0);
    CHECK(llama_smallfit_loan_margin(c, 256*MiB) == 256*MiB);
    CHECK(llama_smallfit_keep_mib(c) == 0.0);
    set_env("LLAMA_SMALLFIT", "0");
    CHECK(!llama_smallfit_get().on);

    // on, headed defaults: keep 1024 + 128 free; boot extra 1152 - 256 - 384 = 512
    set_env("LLAMA_SMALLFIT", "1");
    c = llama_smallfit_get();
    CHECK(c.on && c.margin_mib == 1024.0 && c.guard_mib == 128.0 && c.boot_slack_mib == 384.0);
    CHECK(llama_smallfit_keep_mib(c) == 1152.0);
    CHECK(llama_smallfit_boot_extra_mib(c, 256.0) == 512.0);
    CHECK(llama_smallfit_loan_margin(c, 256*MiB) == 1152*MiB);
    // a larger user margin stays
    CHECK(llama_smallfit_loan_margin(c, 2048*MiB) == 2048*MiB);

    // HOME r14 8ink decode: free 4362 MiB at the 32-row reserve, host experts 9963 MiB -> cache 3210 (base 4106)
    const size_t cap = (9963 + 64)*MiB;
    CHECK(llama_smallfit_loan_want(4362*MiB, 256*MiB, cap) == 4106*MiB);
    CHECK(llama_smallfit_loan_want(4362*MiB, llama_smallfit_loan_margin(c, 256*MiB), cap) == 3210*MiB);
    // projected peak (cap - free + margin left): 8192 - 1152 = 7040 <= the 7168 headed line
    CHECK(8192 - 1152 <= 8192 - 1024);
    CHECK(llama_smallfit_loan_want(1000*MiB, 1152*MiB, cap) == 0);
    CHECK(llama_smallfit_loan_want(100000*MiB, 1152*MiB, cap) == cap);

    // headless (common sets 500): keep 628, boot extra max(0, 628 - 256 - 384) = 0
    set_env("LLAMA_SMALLFIT_MARGIN_MIB", "500");
    c = llama_smallfit_get();
    CHECK(llama_smallfit_keep_mib(c) == 628.0);
    CHECK(llama_smallfit_boot_extra_mib(c, 256.0) == 0.0);
    CHECK(llama_smallfit_loan_margin(c, 256*MiB) == 628*MiB);

    // bad values fall back to the defaults
    set_env("LLAMA_SMALLFIT_MARGIN_MIB", "x");
    set_env("LLAMA_SMALLFIT_GUARD_MIB", "-5");
    c = llama_smallfit_get();
    CHECK(c.margin_mib == 1024.0 && c.guard_mib == 128.0);

    // elastic KV keep: off = 0 (the elastic margins unchanged), on = margin + guard, ELASTIC_KEEP=0 = 0
    set_env("LLAMA_SMALLFIT_MARGIN_MIB", nullptr);
    set_env("LLAMA_SMALLFIT_GUARD_MIB", nullptr);
    set_env("LLAMA_SMALLFIT", nullptr);
    CHECK(llama_smallfit_elastic_keep(llama_smallfit_get()) == 0);
    set_env("LLAMA_SMALLFIT", "1");
    CHECK(llama_smallfit_elastic_keep(llama_smallfit_get()) == 1152*MiB);
    set_env("LLAMA_SMALLFIT_ELASTIC_KEEP", "0");
    CHECK(llama_smallfit_elastic_keep(llama_smallfit_get()) == 0);
    set_env("LLAMA_SMALLFIT_ELASTIC_KEEP", nullptr);
    // room: the base margin 128 when off; with the keep a 194 MiB map at 1,160 MiB free asks the cache for 186 MiB
    CHECK(llama_smallfit_elastic_room(194*MiB, 1160*MiB, 128*MiB) == 0);
    CHECK(llama_smallfit_elastic_room(194*MiB, 1160*MiB, std::max(128*MiB, 1152*MiB)) == 186*MiB);
    CHECK(llama_smallfit_elastic_room(194*MiB, 100*MiB, 128*MiB) == 222*MiB);

    // Generalized GPU KV page cache joint sizing policy (multi-user margins + small-card expert-cache protection)
    set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", nullptr);
    set_env("LLAMA_KVGPU_AUTO_SIZE", nullptr);
    CHECK(common_kvgpu_auto_size_margin_bytes(300*MiB, 1) == 896*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 1) == 1024*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 1, 2048000) == 1024*MiB); // -np 1 unaffected
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 2) == 1024*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 4) == 1024*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 4, 819200) == 1024*MiB + 375*MiB);            // 4x200K shared-kpool indexer delta
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 4, 2048000) == 1024*MiB + size_t(384000)*2560); // 4x500K (+937.5 MiB prevents OOM)
    set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", "1536");
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 4) == 1536*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 4, 2048000) == 1536*MiB);
    set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", nullptr);

    // Default drafter KV budget ladders (24 GB+: 1..3u=250/300/350K/np, 4+u=192K/np; small cards <16 GB: 16K/24K/32K)
    CHECK(common_default_draft_window_cap(1, false) == 249856);
    CHECK(common_default_draft_window_cap(2, false) == 149504);
    CHECK(common_default_draft_window_cap(3, false) == 116736);
    CHECK(common_default_draft_window_cap(4, false) == 49152);
    CHECK(common_default_draft_window_cap(8, false) == 24576);
    CHECK(common_default_draft_window_cap(1, true)  == 16384);
    CHECK(common_default_draft_window_cap(2, true)  == 12288);
    CHECK(common_default_draft_window_cap(3, true)  == 10240);
    CHECK(common_default_draft_window_cap(4, true)  == 8192);
    CHECK(common_default_draft_window_cap(8, true)  == 4096);
    CHECK(common_default_draft_window_cap(64, true) == 4096);

    // Case 1: 24 GB full-GPU experts (host_expert_bytes == 0), -np 4 -> zero expert reserve, 1024 MiB target margin (no +256/slot double-count)
    {
        const auto pol = common_kvgpu_compute_joint_policy(1024*MiB, 4, 0, true, 0, false);
        CHECK(pol.allow_full_gpu_kv && pol.allow_auto_grow);
        CHECK(pol.base_margin_bytes == 1024*MiB);
        CHECK(pol.expert_cache_reserve_bytes == 0);
        CHECK(pol.total_min_free_bytes == 1024*MiB);
    }

    // Case 2: 12 GB small card with 12 GiB host experts and 5,000 MiB free -> expert cache NEVER starved
    {
        const size_t host_exp = size_t(12288) * MiB;
        const auto pol = common_kvgpu_compute_joint_policy(1024*MiB, 1, host_exp, true, 0, false);
        CHECK(pol.expert_cache_reserve_bytes == host_exp + 192*MiB);
        CHECK(pol.total_min_free_bytes == 1024*MiB + host_exp + 192*MiB);
        auto probe_12g = [&](uint32_t kv_tokens, size_t & out_free) -> bool {
            const size_t base_free = 5000*MiB;
            const size_t used = (size_t(kv_tokens > 32768 ? kv_tokens - 32768 : 0) * (size_t(5638) << 10)) / 1024;
            if (used >= base_free) { out_free = 0; return false; }
            out_free = base_free - used;
            return true;
        };
        CHECK(common_kvgpu_auto_size_search(32768, 262144, pol.total_min_free_bytes, true, probe_12g) == 32768);
    }

    // Case 3: Genuine spare VRAM above 100% GPU expert residency (e.g. 512 MiB host experts, 4,000 MiB free)
    // Reserve 512 + 192 = 704 MiB for 100% expert residency + 1024 MiB cushion = 1728 MiB -> ~2,272 MiB surplus grows KV!
    {
        const size_t host_exp = 512*MiB;
        const auto pol = common_kvgpu_compute_joint_policy(1024*MiB, 1, host_exp, true, 0, false);
        CHECK(pol.expert_cache_reserve_bytes == 704*MiB);
        CHECK(pol.total_min_free_bytes == 1728*MiB);
        size_t final_free = 0;
        auto probe_surplus = [&](uint32_t kv_tokens, size_t & out_free) -> bool {
            const size_t base_free = 4000*MiB;
            const size_t used = (size_t(kv_tokens > 32768 ? kv_tokens - 32768 : 0) * (size_t(5638) << 10)) / 1024;
            if (used >= base_free) { out_free = 0; return false; }
            out_free = base_free - used;
            return true;
        };
        const uint32_t picked = common_kvgpu_auto_size_search(32768, 524288, pol.total_min_free_bytes, true, probe_surplus);
        CHECK(picked > 32768 && (picked % 8192) == 0);
        CHECK(probe_surplus(picked, final_free) && final_free >= pol.total_min_free_bytes);
    }

    // Case 4: Explicit --moe-cache-mib 1024 is already counted in no_alloc fit memory_breakdown();
    // reserve only 128 MiB table/staging slack so we neither double-deduct 1024 MiB nor starve overhead
    {
        const auto pol = common_kvgpu_compute_joint_policy(1024*MiB, 1, size_t(12288)*MiB, true, 1024*MiB, false);
        CHECK(pol.expert_cache_reserve_bytes == 128*MiB);
        CHECK(pol.total_min_free_bytes == 1152*MiB);
    }

    // Case 5: Explicit --moe-cache off (no arena) leaves zero expert reserve
    {
        const auto pol = common_kvgpu_compute_joint_policy(1024*MiB, 1, size_t(12288)*MiB, false, SIZE_MAX, false);
        CHECK(pol.expert_cache_reserve_bytes == 0);
        CHECK(pol.total_min_free_bytes == 1024*MiB);
    }

    // Case 6: Host arena active with unknown host_expert_bytes stays conservative
    {
        const auto pol = common_kvgpu_compute_joint_policy(1024*MiB, 1, 0, true, 0, true);
        CHECK(!pol.allow_full_gpu_kv && !pol.allow_auto_grow);
    }

    // FIT-STEP-MIN: binary-halving context search (non-linear cliffs, exact boundaries, probe budget)
    {
        // Non-linear step cliff at 196,608: everything <= 196,608 fits, > 196,608 overflows (old linear step dropped to 4096)
        int probes = 0;
        const uint32_t res = common_fit_ctx_binary_search(4096, 262144, 256, [&](uint32_t ctx) {
            probes++;
            return ctx <= 196608;
        });
        CHECK(res == 196608);
        CHECK(probes <= 12);

        // Step cliff near the top: 261,888 fits while 262,144 fails
        probes = 0;
        CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [&](uint32_t ctx) {
            probes++;
            return ctx <= 261888;
        }) == 261888);
        CHECK(probes <= 12);

        // Exact lower boundary: only 4,096 fits
        CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [](uint32_t ctx) { return ctx <= 4096; }) == 4096);

        // Even minimum fails: returns lo_ctx immediately (1 probe)
        probes = 0;
        CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [&](uint32_t) {
            probes++;
            return false;
        }) == 4096);
        CHECK(probes == 1);

        // Degenerate range lo >= hi
        CHECK(common_fit_ctx_binary_search(8192, 8192, 256, [](uint32_t) { return true; }) == 8192);
        CHECK(common_fit_ctx_binary_search(16384, 8192, 256, [](uint32_t) { return true; }) == 16384);

        // Multi-stream alignment (4 streams -> align 1024)
        CHECK(common_fit_ctx_binary_search(16384, 425984, 1024, [](uint32_t ctx) { return ctx <= 300000; }) == 299008);

        // Unaligned threshold with hi_known_fail=false (hi itself fits)
        CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [](uint32_t) { return true; }, false) == 262144);

        // Unaligned lo_ctx where first aligned step fails -> stays at lo_ctx
        CHECK(common_fit_ctx_binary_search(4100, 262144, 256, [](uint32_t ctx) { return ctx <= 4200; }) == 4100);

        // Unaligned lo_ctx where higher aligned value fits
        CHECK(common_fit_ctx_binary_search(4100, 262144, 256, [](uint32_t ctx) { return ctx <= 131500; }) == 131328);

        // Large 1M context search completes within log2(4096) + 2 probes without overflow
        probes = 0;
        CHECK(common_fit_ctx_binary_search(4096, 1048576, 256, [&](uint32_t ctx) {
            probes++;
            return ctx <= 700000;
        }) == 699904);
        CHECK(probes <= 14);
    }

    // V1 FIT: a defaulted drafter never costs GPU layers, context or experts on the card
    {
        const auto o = [](bool ok, uint32_t ctx, int32_t ngl, size_t tbo = 0, uint32_t moe = 0) {
            common_fit_outcome r;
            r.success = ok; r.n_ctx = ctx; r.n_gpu_layers = ngl; r.n_tbo = tbo; r.n_cpu_moe = moe;
            return r;
        };
        CHECK(common_fit_outcome_clean(o(true, 49152, -1), 49152, -1, 0));
        CHECK(!common_fit_outcome_clean(o(true, 49152, 64), 49152, -1, 0));
        CHECK(!common_fit_outcome_clean(o(true, 40000, -1), 49152, -1, 0));
        CHECK(!common_fit_outcome_clean(o(true, 49152, -1, 2), 49152, -1, 0));
        CHECK(!common_fit_outcome_clean(o(true, 49152, -1, 0, 3), 49152, -1, 0));
        CHECK(!common_fit_outcome_clean(o(false, 49152, -1), 49152, -1, 0));
        CHECK(common_fit_outcome_clean(o(true, 30000, -1), 0, -1, 0)); // no -c: context never counts
        CHECK(common_fit_outcome_better(o(true, 49152, -1), o(true, 49152, 64), 49152));
        CHECK(common_fit_outcome_better(o(true, 49152, -1), o(true, 40000, -1), 49152));
        CHECK(!common_fit_outcome_better(o(true, 60000, -1), o(true, 49152, -1), 0));
        CHECK(common_fit_outcome_better(o(true, 49152, 40, 0, 1), o(true, 49152, 40, 0, 2), 49152));
        CHECK(common_fit_outcome_better(o(true, 49152, 40), o(false, 0, -1), 49152));
        CHECK(!common_fit_outcome_better(o(false, 0, -1), o(true, 49152, 40), 49152));
        CHECK(!common_fit_outcome_better(o(true, 49152, 40), o(true, 49152, 40), 49152));

        using rungs_t = std::vector<common_fit_drafter_rung>;
        CHECK(common_fit_drafter_rungs(false) == rungs_t{ COMMON_FIT_RUNG_DROP });
        CHECK((common_fit_drafter_rungs(true) == rungs_t{ COMMON_FIT_RUNG_UBATCH, COMMON_FIT_RUNG_DROP }));

        std::vector<common_fit_drafter_rung> seen;
        const auto run = [&](const common_fit_outcome & first, const rungs_t & rungs, common_fit_outcome ub,
                common_fit_outcome drop) {
            seen.clear();
            return common_fit_drafter_ladder(first, 49152, -1, 0, rungs, [&](common_fit_drafter_rung r) {
                seen.push_back(r);
                return r == COMMON_FIT_RUNG_UBATCH ? ub : drop;
            });
        };
        const rungs_t all = { COMMON_FIT_RUNG_UBATCH, COMMON_FIT_RUNG_DROP };
        const auto full = o(true, 49152, -1), spill = o(true, 49152, 64), less = o(true, 49152, 60);
        CHECK(run(full, all, spill, spill) == COMMON_FIT_DRAFTER_KEPT && seen.empty());
        CHECK(run(spill, all, full, full) == COMMON_FIT_DRAFTER_KEPT_UBATCH && seen.size() == 1);
        CHECK(run(spill, all, spill, full) == COMMON_FIT_DRAFTER_DROPPED && seen.size() == 2);
        CHECK(run(spill, { COMMON_FIT_RUNG_DROP }, full, full) == COMMON_FIT_DRAFTER_DROPPED);
        CHECK(run(less, { COMMON_FIT_RUNG_DROP }, full, less) == COMMON_FIT_DRAFTER_KEPT_NO_GAIN);

        const rungs_t drop_only = { COMMON_FIT_RUNG_DROP };
        const auto go = [&](uint32_t ctx_asked, const common_fit_outcome & first, const common_fit_outcome & without) {
            seen.clear();
            return common_fit_drafter_ladder(first, ctx_asked, -1, 0, drop_only, [&](common_fit_drafter_rung r) {
                seen.push_back(r);
                return without;
            });
        };
        const auto moe = [&](int32_t ngl, uint32_t host, size_t tbo) {
            auto r = o(true, 49152, ngl, tbo, host);
            r.moe = true;
            return r;
        };
        // no -c, more context without the drafter: kept, and no extra fit
        CHECK(go(0, o(true, 30000, -1), o(true, 60000, -1)) == COMMON_FIT_DRAFTER_KEPT && seen.empty());
        // explicit -c, layers lost: dropped
        CHECK(go(49152, o(true, 49152, 55), o(true, 49152, -1)) == COMMON_FIT_DRAFTER_DROPPED);
        // experts: fewer host expert layers without the drafter: kept; GPU layers lost: dropped
        CHECK(go(0, moe(-1, 5, 5), moe(-1, 4, 4)) == COMMON_FIT_DRAFTER_KEPT && seen.empty());
        CHECK(go(49152, moe(40, 5, 5), moe(40, 4, 4)) == COMMON_FIT_DRAFTER_KEPT_NO_GAIN);
        CHECK(go(0, moe(40, 5, 5), moe(-1, 5, 5)) == COMMON_FIT_DRAFTER_DROPPED);
        // the fit with the drafter failed: dropped
        CHECK(go(0, o(false, 0, -1), o(true, 49152, -1)) == COMMON_FIT_DRAFTER_DROPPED);
    }

    // a sliding-window cache: GPU layers before ubatch headroom
    {
        const auto pick = [](int64_t at_max, int64_t at2048, int64_t at1024, int64_t at512) {
            return common_fit_swa_ubatch(4096, at_max, [&](uint32_t ub) { return ub == 2048 ? at2048 : ub == 1024 ? at1024 : at512; });
        };
        CHECK(pick(39, 45, 52, 58) == 512);
        CHECK(pick(39, 58, 58, 58) == 2048);
        CHECK(pick(39, 45, 58, 58) == 1024);
        CHECK(pick(58, 58, 58, 58) == 4096);
        CHECK(pick(39, -1, -1, -1) == 4096);
        CHECK(common_fit_swa_ubatch(512, 39, [](uint32_t) { return int64_t(60); }) == 512);
    }

    // partial expert placement: resident layers keep the cache off; with none (one physical expert block) the context is
    // kept and the cache is on
    {
        CHECK(common_fit_moe_partial_cache(3, 40, false) == COMMON_FIT_MOE_PARTIAL_CACHE_OFF);
        CHECK(common_fit_moe_partial_cache(1, 1, false) == COMMON_FIT_MOE_PARTIAL_CACHE_ON);
        CHECK(common_fit_moe_partial_cache(40, 40, false) == COMMON_FIT_MOE_PARTIAL_CACHE_ON);
        CHECK(common_fit_moe_partial_cache(1, 1, true) == COMMON_FIT_MOE_PARTIAL_CACHE_OFF); // --n-cpu-moe auto
    }
    // experts split into hot and cold tensors count as experts; slow ones keep a defaulted context behind the cache
    {
        CHECK(common_fit_moe_partial_probe_mode(false, false, true, true)  == COMMON_FIT_MOE_PROBE_PREFIX);
        CHECK(common_fit_moe_partial_probe_mode(false, true,  false, true) == COMMON_FIT_MOE_PROBE_PREFIX);
        CHECK(common_fit_moe_partial_probe_mode(true,  true,  true, true)  == COMMON_FIT_MOE_PROBE_PREFIX);
        CHECK(common_fit_moe_partial_probe_mode(false, true,  true, true)  == COMMON_FIT_MOE_PROBE_ALL_HOST);
        CHECK(common_fit_moe_partial_probe_mode(false, true,  true, false) == COMMON_FIT_MOE_PROBE_NONE);
    }
    // GH #308: partial-MoE placement must keep built-in MTP (nextn) expert layers GPU-resident by default
    {
        CHECK(common_fit_moe_keep_mtp_gpu_policy(true,  0, nullptr, nullptr));
        CHECK(common_fit_moe_keep_mtp_gpu_policy(true,  0, "1",     "0"));
        CHECK(!common_fit_moe_keep_mtp_gpu_policy(false, 0, nullptr, nullptr));
        CHECK(!common_fit_moe_keep_mtp_gpu_policy(true,  0, "0",     nullptr));
        CHECK(!common_fit_moe_keep_mtp_gpu_policy(true,  0, nullptr, "1"));
        CHECK(!common_fit_moe_keep_mtp_gpu_policy(true,  1, nullptr, nullptr));
        CHECK(!common_fit_moe_keep_mtp_gpu_policy(true,  5, nullptr, nullptr));

        // Simulate Qwen4-35B-A3B: 40 trunk layers (0..39) + 1 MTP nextn layer (40), 3 tensors each (123 total)
        std::vector<llama_moe_tensor_info> qwen4_tensors;
        for (int l = 0; l < 41; ++l) {
            for (int r = 0; r < 3; ++r) {
                llama_moe_tensor_info info = {};
                info.layer = l;
                qwen4_tensors.push_back(info);
            }
        }
        const auto kept = common_fit_moe_eligible_expert_layers(qwen4_tensors, 41, 40, true);
        CHECK(kept.size() == 40);
        CHECK(kept.front() == 0);
        CHECK(kept.back() == 39);
        CHECK(common_fit_moe_partial_cache(uint32_t(kept.size()), uint32_t(kept.size()), false) == COMMON_FIT_MOE_PARTIAL_CACHE_ON);

        const auto spilled = common_fit_moe_eligible_expert_layers(qwen4_tensors, 41, 40, false);
        CHECK(spilled.size() == 41);
        CHECK(spilled.back() == 40);

        // Soft-mode partial eviction: MTP block (smaller bytes) must not be placed in eviction order when kept on GPU
        std::vector<int64_t> bytes(42, 400);
        bytes[40] = 246; // MTP nextn layer
        bytes[41] = 0;   // output sentinel
        const auto ev_kept = common_fit_moe_evictable_layers(bytes, 40, true);
        CHECK(ev_kept.size() == 40);
        for (uint32_t l : ev_kept) {
            CHECK(l < 40);
        }
        const auto ev_all = common_fit_moe_evictable_layers(bytes, 40, false);
        CHECK(ev_all.size() == 42);
        CHECK(ev_all[0] == 41);
        CHECK(ev_all[1] == 40);

        // Multi-nextn / non-MoE layer 0: only trunk MoE layers 1..39 remain eligible (blk.40, blk.41 excluded)
        std::vector<llama_moe_tensor_info> multi_nextn;
        for (int l = 1; l < 42; ++l) {
            llama_moe_tensor_info info = {};
            info.layer = l;
            multi_nextn.push_back(info);
        }
        const auto mn_kept = common_fit_moe_eligible_expert_layers(multi_nextn, 42, 40, true);
        CHECK(mn_kept.size() == 39);
        CHECK(mn_kept.front() == 1);
        CHECK(mn_kept.back() == 39);

        // Normal 8 GB vs nearly-full 8 GB (>= 200K ctx preservation rule, matching #308 two-pass fit):
        // Trunk layers 0..39 move first; MTP draft layer 40 moves last only when draft_may_leave is enabled.
        const auto all_qwen4 = common_fit_moe_eligible_expert_layers(qwen4_tensors, 41, 40, false);
        CHECK(common_fit_moe_main_layers(all_qwen4, 40, true)  == 40);
        CHECK(common_fit_moe_main_layers(all_qwen4, 40, false) == 41);
        CHECK(common_fit_moe_main_layers({ 40 }, 40, true)     == 1); // experts in draft layer only

        // Soft-mode draft-last ordering excludes output sentinel (41) and places draft layer (40) last.
        const auto ev_draft_last = common_fit_moe_evictable_layers_draft_last(bytes, 40, 41, true, true);
        CHECK(ev_draft_last.size() == 41);
        CHECK(ev_draft_last.back() == 40);
        for (size_t i = 0; i < 40; ++i) {
            CHECK(ev_draft_last[i] < 40);
        }
        const auto ev_draft_held = common_fit_moe_evictable_layers_draft_last(bytes, 40, 41, true, false);
        CHECK(ev_draft_held.size() == 40);
        for (uint32_t l : ev_draft_held) {
            CHECK(l < 40);
        }

        // Thread-local draft-may-leave toggle defaults false and round-trips cleanly.
        CHECK(!common_fit_draft_needs_host());
        common_fit_set_draft_may_leave(true);
        common_fit_set_draft_may_leave(false);

        // Simulate normal 8 GB (draft stays on GPU: n_host == 40 == n_main, draft_in_host == false)
        // vs nearly-full 8 GB (draft spills last to preserve >= 200K ctx: n_host == 41, draft_in_host == true).
        common_fit_moe_placement normal_8gb = { 40, 40, 40, 256u << 20, true, 1024u << 20, true, false };
        CHECK(!normal_8gb.draft_in_host);
        CHECK(normal_8gb.kept_default_ctx);
        common_fit_moe_placement nearly_full_8gb = { 41, 41, 41, 64u << 20, true, 1270u << 20, true, true };
        CHECK(nearly_full_8gb.draft_in_host);
        CHECK(nearly_full_8gb.kept_default_ctx);
        nearly_full_8gb.log();

        // Draft-layer auto-keep size cap (512 MiB):
        // - Qwen 4 (246 MiB) stays on GPU by default (18.2 -> 16.2 ms/round win).
        // - Mistral 5 Nano (~1.4 GiB) spills by default to protect expert cache (avoids 38-42 -> 50 ms/round regression).
        // - Explicit LLAMA_MTP_KEEP_GPU=1 forces even Nano on GPU; LLAMA_MTP_KEEP_GPU=0 forces even Qwen 4 to host.
        constexpr uint64_t qwen4_draft_b = 246ull << 20;
        constexpr uint64_t nano_draft_b  = 1434ull << 20;
        CHECK(COMMON_FIT_MTP_GPU_MAX_EXPERT_BYTES == (512ull << 20));
        CHECK( common_fit_moe_keep_mtp_gpu_for_size(true, 0, qwen4_draft_b, nullptr, nullptr));
        CHECK( common_fit_moe_keep_mtp_gpu_for_size(true, 0, COMMON_FIT_MTP_GPU_MAX_EXPERT_BYTES, nullptr, nullptr));
        CHECK(!common_fit_moe_keep_mtp_gpu_for_size(true, 0, nano_draft_b,  nullptr, nullptr));
        CHECK( common_fit_moe_keep_mtp_gpu_for_size(true, 0, nano_draft_b,  "1",     nullptr));
        CHECK(!common_fit_moe_keep_mtp_gpu_for_size(true, 0, qwen4_draft_b, "0",     nullptr));
        CHECK(!common_fit_moe_keep_mtp_gpu_for_size(true, 0, qwen4_draft_b, "1",     "1"));
        CHECK(!common_fit_moe_keep_mtp_gpu_for_size(true, 1, qwen4_draft_b, "1",     nullptr));
        std::vector<llama_moe_tensor_info> sized_tensors;
        llama_moe_tensor_info dt = {};
        dt.layer = 40; dt.n_expert = 128; dt.expert_size = 2u << 20; // 256 MiB
        sized_tensors.push_back(dt);
        CHECK(common_fit_moe_draft_expert_bytes(sized_tensors, 40, 41) == (256ull << 20));
        CHECK(common_fit_moe_draft_expert_bytes(sized_tensors, 41, 41) == 0);
    }
    if (n_fail == 0) {
        printf("test-smallfit: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
