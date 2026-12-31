#include <map>
// fork (SMALLFIT, row 45v; FIT-STEP-MIN): sizing math of LLAMA_SMALLFIT + binary-halving context fit (pure, no model, no GPU)
#include "../src/llama-smallfit.h"
#include "../src/llama-ub-rows.h"
#include "common.h"
#include "fit.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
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

// one user without -c, experts in host memory without a cache: the context of the card's class, the experts behind the cache
static void test_cache_ctx() {
    constexpr size_t G = size_t(1) << 30;
    struct start { size_t total_mib; uint32_t ctx; size_t host; bool cache_on; uint32_t given; bool fails; bool loses = false; bool most_host = false; };
    int calls = 0;
    const auto decide = [&](const start & s, bool on) {
        common_fit_users_opt opt;
        opt.ctx_auto  = s.given == 0;
        opt.cache_ctx = on;
        std::string note;
        calls = 0;
        return common_fit_users_decide(opt, [&](uint32_t c, bool rule) {
            calls++;
            common_fit_users_meas m;
            m.ngl               = rule && s.loses ? 20 : 25;
            m.resident_majority = s.most_host;
            m.gpu_total_mib   = s.total_mib;
            m.n_ctx           = c ? c : s.given ? s.given : s.ctx;
            m.n_ctx_train     = s.ctx;
            m.experts_in_host = s.host > 0;
            m.host_experts    = s.host;
            m.cache_path      = s.host > 0 && (s.cache_on || rule);
            m.cache_allowed   = true;
            m.all_behind      = rule && s.host > 0;
            m.compute         = G/2;
            m.margin          = G;
            m.left            = m.all_behind && !s.fails ? 12*G : G + G/8;
            return m;
        }, note);
    };
    const start big = { 15950, 1048576, 10*G, false, 0, false };
    auto got = decide(big, true); // 16 GB
    CHECK(got.n_ctx == 262144 && got.all_behind && got.cache_path);
    CHECK(decide(big, false).n_ctx == 1048576);                                                 // switched off
    CHECK(decide({ 12288, 1048576, 10*G, false, 0,      false }, true).n_ctx == 250112);
    CHECK(decide({ 15950, 131072,  10*G, false, 0,      false }, true).n_ctx == 131072);        // trained for less
    CHECK(decide({ 24576, 1048576, 10*G, false, 0,      false }, true).n_ctx == 1048576);       // 24 GB
    CHECK(decide({ 15950, 1048576, 0,    false, 0,      false }, true).n_ctx == 1048576);       // dense, or all experts on the card
    CHECK(decide({ 15950, 1048576, 10*G, true,  0,      false }, true).n_ctx == 1048576);       // has its cache already
    CHECK(decide({ 15950, 1048576, 10*G, false, 524288, false }, true).n_ctx == 524288);        // -c
    got = decide({ 15950, 1048576, 10*G, false, 0, true }, true);                               // no cache results: the first fit
    CHECK(got.n_ctx == 1048576 && !got.all_behind);
    got = decide({ 15950, 1048576, 10*G, false, 0, false, true }, true);                        // a layer would leave the card
    CHECK(got.n_ctx == 1048576 && got.ngl == 25 && !got.all_behind);
    got = decide({ 15950, 131072,  10*G, false, 0, false, false, true }, true);                 // short already: one fit
    CHECK(got.n_ctx == 131072 && !got.all_behind && calls == 1);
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

    // guided searches: with the measured bytes the same result as by halving, in fewer probes
    {
        // bytes left over: even fall, a step of 300 MiB in the middle, records of 128 cells, a cap at the top
        const std::function<int64_t(uint32_t)> shapes[] = {
            [](uint32_t c) { return int64_t(9000)*1048576 - int64_t(c)*20480; },
            [](uint32_t c) { return int64_t(9000)*1048576 - int64_t(c)*20480 - (c > 200000 ? 300ll*1048576 : 0); },
            [](uint32_t c) { return int64_t(5000)*1048576 - int64_t((c + 127)/128)*128*40960; },
            [](uint32_t c) { return int64_t(3000)*1048576 - int64_t(std::min(c, 262144u))*11000; },
            [](uint32_t c) { return int64_t(2000)*1048576 - int64_t(double(c)*c/40.0); },
        };
        for (const auto & left_of : shapes) {
            for (uint32_t align : { 256u, 1024u }) {
                for (uint32_t lo : { 4096u, 16384u, 4100u }) {
                    const uint32_t hi = 1048576;
                    int n_old = 0, n_new = 0;
                    std::map<uint32_t, int64_t> seen = {{hi, left_of(hi)}};
                    const uint32_t want = common_fit_ctx_binary_search(lo, hi, align, [&](uint32_t c) { n_old++; return left_of(c) >= 0; });
                    const auto fits = [&](uint32_t c) { n_new++; seen[c] = left_of(c); return seen[c] >= 0; };
                    const auto left = [&](uint32_t c) { return seen.count(c) ? seen[c] : INT64_MIN; };
                    if (left_of(hi) < 0) {
                        CHECK(common_fit_ctx_binary_search(lo, hi, align, fits, true, left) == want);
                        CHECK(n_new <= n_old + 3);
                        n_new = 0;
                        CHECK(common_fit_ctx_binary_search(lo, hi, align, fits, true, left, want) == want); // the right guess: it and its neighbour
                        CHECK(n_new <= 3);
                        for (uint32_t guess : { 8192u, 100000u, 900000u }) {
                            CHECK(common_fit_ctx_binary_search(lo, hi, align, fits, true, left, guess) == want);
                        }
                    }
                }
            }
        }
        int n = 0;
        std::map<uint32_t, int64_t> seen = {{4194304, shapes[0](4194304)}};
        CHECK(common_fit_ctx_binary_search(16384, 4194304, 1024, [&](uint32_t c) { n++; seen[c] = shapes[0](c); return seen[c] >= 0; }, true,
                [&](uint32_t c) { return seen.count(c) ? seen[c] : INT64_MIN; }) == 460800);
        CHECK(n <= 4); // 12 by halving

        for (size_t base_free : { size_t(2100), size_t(1500), size_t(1000), size_t(4000), size_t(9000) }) {
            const auto probe = [&](uint32_t kv, size_t & out) {
                n++;
                const size_t used = size_t(kv > 32768 ? kv - 32768 : 0) * 5638;
                out = used >= base_free*MiB ? 0 : base_free*MiB - used;
                return out >= 300*MiB;
            };
            n = 0;
            const uint32_t want = common_kvgpu_auto_size_search(32768, 1048576, 896*MiB, true, probe);
            const int n_old = n;
            n = 0;
            CHECK(common_kvgpu_auto_size_search(32768, 1048576, 896*MiB, true, probe, base_free*MiB) == want);
            CHECK(n <= n_old + 1);
        }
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
        CHECK((common_fit_drafter_rungs(true, true) == rungs_t{ COMMON_FIT_RUNG_UBATCH, COMMON_FIT_RUNG_REPLAY, COMMON_FIT_RUNG_DROP }));
        CHECK((common_fit_drafter_rungs(false, true) == rungs_t{ COMMON_FIT_RUNG_REPLAY, COMMON_FIT_RUNG_DROP }));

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
        const rungs_t replay = { COMMON_FIT_RUNG_REPLAY, COMMON_FIT_RUNG_DROP }; // here with the outcome of `drop`
        CHECK(run(spill, replay, spill, full) == COMMON_FIT_DRAFTER_KEPT_REPLAY && seen.size() == 1);
        CHECK(run(spill, replay, full, spill) == COMMON_FIT_DRAFTER_KEPT_NO_GAIN && seen.size() == 2);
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
    // the same cache with several slots: the high ubatch ceiling stays only when it costs little context per slot
    {
        const uint32_t full = 262144;
        CHECK(!common_fit_swa_keep_ubatch(3,  4096, 24832, full, false)); // measured, Gemma 4 31B
        CHECK(!common_fit_swa_keep_ubatch(2, 28416, 67584, full, false));
        CHECK( common_fit_swa_keep_ubatch(2, 80000, 100000, full, false)); // a fifth
        CHECK(!common_fit_swa_keep_ubatch(2, 75000, 100000, full, false)); // exactly a quarter
        CHECK( common_fit_swa_keep_ubatch(2, 75001, 100000, full, false));
        CHECK( common_fit_swa_keep_ubatch(3, 24832, 24832, full, false)); // nothing to win
        CHECK( common_fit_swa_keep_ubatch(3,  4096,     0, full, false)); // the low fit failed
        CHECK(!common_fit_swa_keep_ubatch(7, 80000, 100000, full, false)); // eight slots could get 87,500 each
        CHECK( common_fit_swa_keep_ubatch(7, 80000, 100000, full, true));  // one cache for all
        CHECK(!common_fit_swa_keep_ubatch(2, 200000, full, full, false));  // three slots could get the full context, too
        // memory for a slot = context + 5*(window + ubatch) cells: never less per slot than with one slot more
        for (uint32_t mem = 40000; mem <= 3000000; mem += 1777) {
            const auto ctx = [&](uint32_t n, uint32_t ub) -> uint32_t {
                const int64_t c = int64_t(mem/n) - 5*(1024 + int64_t(ub));
                return uint32_t(std::min<int64_t>(std::max<int64_t>(c, 4096), full));
            };
            uint32_t before = UINT32_MAX;
            for (uint32_t n = 2; n <= 12; n++) {
                const uint32_t high = ctx(n, 4096), low = ctx(n, 2048);
                const uint32_t got = common_fit_swa_keep_ubatch(n, high, low, full, false) ? high : low;
                CHECK(got <= before);
                CHECK(uint64_t(got)*4 > uint64_t(low)*3);
                before = got;
            }
        }
    }

    // partial expert placement: resident layers keep the cache off; with none (one physical expert block) the context is
    // kept and the cache is on
    {
        CHECK(common_fit_moe_partial_cache(3, 40, false) == COMMON_FIT_MOE_PARTIAL_CACHE_OFF);
        CHECK(common_fit_moe_partial_cache(1, 1, false) == COMMON_FIT_MOE_PARTIAL_CACHE_ON);
        CHECK(common_fit_moe_partial_cache(40, 40, false) == COMMON_FIT_MOE_PARTIAL_CACHE_ON);
        CHECK(common_fit_moe_partial_cache(1, 1, true) == COMMON_FIT_MOE_PARTIAL_CACHE_OFF); // --n-cpu-moe auto
    }
    { // room for larger prompt batches: on by default, largest size first, the normal reserve always last
        using rows = std::vector<uint32_t>;
        CHECK((common_fit_moe_room_rows(nullptr, nullptr, 4096) == rows{4096, 2048, 1024, 0}));
        CHECK((common_fit_moe_room_rows("",      nullptr, 4096) == rows{4096, 2048, 1024, 0}));
        CHECK((common_fit_moe_room_rows(nullptr, nullptr, 2048) == rows{2048, 1024, 0}));
        CHECK((common_fit_moe_room_rows(nullptr, nullptr, 512)  == rows{0}));
        CHECK((common_fit_moe_room_rows(nullptr, "512",   4096) == rows{0}));
        CHECK((common_fit_moe_room_rows(nullptr, nullptr, 4096, true) == rows{0})); // LLAMA_DEFAULTS=legacy, and a value still counts
        CHECK((common_fit_moe_room_rows("2048",  nullptr, 4096, true) == rows{2048, 1024, 0}));
        CHECK(common_fit_moe_tries({0}, nullptr, true).size() == 1 && common_fit_moe_tries({0}, "1", true).size() == 2);
        CHECK((common_fit_moe_room_rows("0",     nullptr, 4096) == rows{0}));
        CHECK((common_fit_moe_room_rows("512",   nullptr, 4096) == rows{0}));
        CHECK((common_fit_moe_room_rows("4096",  nullptr, 4096) == rows{4096, 2048, 1024, 0}));
        CHECK((common_fit_moe_room_rows("4096",  "",      2048) == rows{2048, 1024, 0}));
        CHECK((common_fit_moe_room_rows("2048",  nullptr, 4096) == rows{2048, 1024, 0}));
        CHECK((common_fit_moe_room_rows("4096",  nullptr, 512)  == rows{0}));
        CHECK((common_fit_moe_room_rows("4096",  "512",   4096) == rows{0})); // the user set the reserve
        CHECK(llama_ub_reserve_rows(0, 0) == 512);
        CHECK(llama_ub_reserve_rows(0, 4096) == 4096);
        CHECK(llama_ub_reserve_rows(1024, 4096) == 1024);
        CHECK(llama_context_default_params().n_ubatch_reserve == 0);
    }
    { // room for the whole context beside the expert layers: which rules, in which order
        const auto off = common_fit_moe_tries({4096, 0}, "0"), on = common_fit_moe_tries({4096, 0}, nullptr);
        CHECK(off.size() == 2 && off[0].room_rows == 4096 && !off[0].full_ctx && off[1].room_rows == 0 && !off[1].full_ctx);
        CHECK(common_fit_moe_tries({0}, "0").size() == 1 && common_fit_moe_tries({0}, "").size() == 2 && common_fit_moe_tries({0}, "1").size() == 2);
        CHECK(on.size() == 4 && on[0].full_ctx && on[0].room_rows == 4096 && on[1].full_ctx && on[1].room_rows == 0);
        CHECK(!on[2].full_ctx && on[2].room_rows == 4096 && !on[3].full_ctx && on[3].room_rows == 0);
        CHECK(common_fit_moe_need(500, 441, 815, false) == 500);
        CHECK(common_fit_moe_need(500, 0,   815, true)  == 500); // the whole cache is counted already
        CHECK(common_fit_moe_need(500, 441, 815, true)  == 815 + 441);
        CHECK(common_fit_moe_need(900, 441, 815, true)  == 900 + 441);
        CHECK(common_fit_moe_need(900, SIZE_MAX, 815, true) == SIZE_MAX);
    }
    { // and the placement it gives, on a card in MiB: `fixed` + the layers on the card + the first part of the KV cache
        struct card { size_t free, fixed, layer, growth; size_t n_layers = 48, margin = 500, line = 815; };
        const auto left = [](const card & c, size_t host) { return int64_t(c.free) - int64_t(c.fixed + (c.n_layers - host) * c.layer); };
        const auto place = [&](const card & c, const char * env) {
            return common_fit_moe_pick_prefix(common_fit_moe_tries({0}, env), 1, c.n_layers, [](const common_fit_moe_try &) {},
                [&](const common_fit_moe_try & rule, size_t host) {
                    return left(c, host) >= int64_t(common_fit_moe_need(c.margin, c.growth, c.line, rule.full_ctx)) ? COMMON_FIT_MOE_FITS : COMMON_FIT_MOE_NO_ROOM;
                }, [&](const common_fit_moe_try &, size_t host) { return host < c.n_layers; });
        };
        // cells the card holds in the end, in MiB of growth
        const auto kept = [&](const card & c, size_t host) { return std::clamp<int64_t>(left(c, host) - int64_t(c.line), 0, int64_t(c.growth)); };

        // Qwen3 30B Q4_K_M with 7,536 MiB free and 40,960 cells: 35 of 48 layers in host RAM leave 738 MiB, the cache still grows by 441
        const card seen = {7536, 784 + 1143 + 217, 358, 441};
        CHECK(place(seen, "0").prefix == 35 && left(seen, 35) == 738 && kept(seen, 35) == 0);
        CHECK(place(seen, nullptr).prefix == 37 && place(seen, nullptr).rule.full_ctx && kept(seen, 37) == 441);

        int same = 0, more = 0, plain = 0;
        for (size_t free = 1000; free <= 24000; free += 97) {
            for (size_t growth : {0, 100, 441, 2000, 6000, 16000}) {
                card c = seen;
                c.free = free;
                c.growth = growth;
                const auto without = place(c, "0"), with = place(c, nullptr);
                CHECK((without.prefix > 0) == (with.prefix > 0));    // it starts wherever it starts without the rule
                CHECK(with.prefix >= without.prefix);                // only expert layers give way
                if (without.prefix == 0) {
                    continue;
                }
                CHECK(kept(c, with.prefix) >= kept(c, without.prefix)); // never less of the context on the card
                if (with.rule.full_ctx) {
                    CHECK(kept(c, with.prefix) == int64_t(growth) || growth == 0);
                    CHECK(with.prefix < c.n_layers);
                } else {
                    CHECK(with.prefix == without.prefix);            // no room for all of it: the plain placement
                    plain++;
                }
                if (growth == 0 || kept(c, without.prefix) == int64_t(growth)) {
                    CHECK(with.prefix == without.prefix);            // it fits already: the same placement
                    same++;
                }
                more += with.prefix > without.prefix;
            }
        }
        CHECK(same > 0 && more > 0 && plain > 0);

        // a probe that cannot be measured ends its rule, not the search
        const auto broken = common_fit_moe_pick_prefix(common_fit_moe_tries({0}, "1"), 1, 48, [](const common_fit_moe_try &) {},
            [&](const common_fit_moe_try & rule, size_t host) { return rule.full_ctx ? COMMON_FIT_MOE_STOP : host >= 35 ? COMMON_FIT_MOE_FITS : COMMON_FIT_MOE_NO_ROOM; },
            [](const common_fit_moe_try &, size_t) { return true; });
        CHECK(broken.prefix == 35 && !broken.rule.full_ctx);
    }
    // experts split into hot and cold tensors count as experts; slow ones keep a defaulted context behind the cache
    {
        CHECK(common_fit_moe_partial_probe_mode(false, false, true, true)  == COMMON_FIT_MOE_PROBE_PREFIX);
        CHECK(common_fit_moe_partial_probe_mode(false, true,  false, true) == COMMON_FIT_MOE_PROBE_PREFIX);
        CHECK(common_fit_moe_partial_probe_mode(true,  true,  true, true)  == COMMON_FIT_MOE_PROBE_PREFIX);
        CHECK(common_fit_moe_partial_probe_mode(false, true,  true, true)  == COMMON_FIT_MOE_PROBE_ALL_HOST);
        CHECK(common_fit_moe_partial_probe_mode(false, true,  true, false) == COMMON_FIT_MOE_PROBE_NONE);
    }
    { // #308: the model's own draft layer stays on the GPU while the experts of the other layers move to host RAM
        CHECK( common_fit_moe_keep_draft_layers(true,  0, 246u << 20, nullptr, nullptr));
        CHECK( common_fit_moe_keep_draft_layers(true,  0, 246u << 20, "",      ""));
        CHECK( common_fit_moe_keep_draft_layers(true,  0, 246u << 20, "1",     "0"));
        CHECK(!common_fit_moe_keep_draft_layers(false, 0, 246u << 20, nullptr, nullptr));
        CHECK(!common_fit_moe_keep_draft_layers(true,  0, 246u << 20, "0",     nullptr));
        CHECK(!common_fit_moe_keep_draft_layers(true,  0, 246u << 20, nullptr, "1"));
        CHECK(!common_fit_moe_keep_draft_layers(true,  1, 246u << 20, nullptr, nullptr));
        CHECK(!common_fit_moe_keep_draft_layers(true,  5, 246u << 20, nullptr, nullptr));
        // a large draft layer moves like any other, unless the user says otherwise
        CHECK( common_fit_moe_keep_draft_layers(true,  0, 512u << 20,       nullptr, nullptr));
        CHECK(!common_fit_moe_keep_draft_layers(true,  0, (512u << 20) + 1, nullptr, nullptr));
        CHECK(!common_fit_moe_keep_draft_layers(true,  0, 1400u << 20,      "",      ""));
        CHECK( common_fit_moe_keep_draft_layers(true,  0, 1400u << 20,      "1",     nullptr));
        CHECK(!common_fit_moe_keep_draft_layers(true,  5, 1400u << 20,      "1",     nullptr));
        const std::vector<llama_moe_tensor_info> experts = { // type, bytes of an expert, rows, columns, experts, layer
            { GGML_TYPE_F16, 1000, 1, 1, 8, 39 }, { GGML_TYPE_F16, 1000, 1, 1, 8, 40 }, { GGML_TYPE_F16, 500, 1, 1, 8, 40 }, { GGML_TYPE_F16, 1000, 1, 1, 8, -1 } };
        CHECK(common_fit_moe_draft_expert_bytes(experts, 40, 41) == 12000);
        CHECK(common_fit_moe_draft_expert_bytes(experts, 41, 41) == 0); // no draft layer
        std::vector<uint32_t> layers; // 40 layers and one draft layer, as Qwen4 35B
        for (uint32_t il = 0; il < 41; il++) {
            layers.push_back(il);
        }
        CHECK(common_fit_moe_main_layers(layers, 40, true)  == 40);
        CHECK(common_fit_moe_main_layers(layers, 40, false) == 41);
        CHECK(common_fit_moe_main_layers(layers, 41, true)  == 41); // no draft layer
        layers.erase(layers.begin()); // a dense first layer
        CHECK(common_fit_moe_main_layers(layers, 40, true)  == 39);
        CHECK(common_fit_moe_main_layers({ 40 }, 40, true)  == 1);  // experts in the draft layer only
    }
    // several slots, the cache kept on the card: the need grows with the context, a step in it (compute buffers) and no fit at all
    {
        int fits = 0;
        const auto need = [&](int64_t per_cell, int64_t fixed, int64_t room, uint32_t none_from) {
            return [=, &fits](uint32_t n) { fits++; return n >= none_from ? INT64_MAX : fixed + per_cell*n + (n > 200000 ? (int64_t) (200*MiB) : 0) - room; };
        };
        const auto pick = [&](const std::function<int64_t(uint32_t)> & over, uint32_t n_had, uint32_t n_min) {
            const int64_t had = 700*MiB + 17000*(int64_t) n_had - 4600*MiB;
            fits = 0;
            const uint32_t n = common_fit_slots_ctx(n_had, had, n_min, 1024, over);
            CHECK(fits <= 5);
            CHECK(n == 0 || (n % 1024 == 0 && n >= n_min && over(n) <= 0));
            return n;
        };
        const auto card = need(17000, 700*MiB, 4600*MiB, UINT32_MAX); // holds 240,551 cells without the step, 228,215 with it
        const uint32_t n = pick(card, 1048576, 65536);
        CHECK(n >= 219136 && n <= 228215);
        CHECK(pick(need(17000, 700*MiB, 1500*MiB, UINT32_MAX), 1048576, 65536) == 0);     // 49,345 cells: under the least context
        CHECK(pick(need(17000, 700*MiB, 4600*MiB, 150000), 1048576, 65536) >= 131072);    // no fit at all from 150,000 on (estimate: 240,551)
        CHECK(common_fit_slots_ctx(163840, -1, 65536, 1024, card) == 0);                  // nothing lacks
        CHECK(common_fit_slots_ctx(65536, 5, 65536, 1024, card) == 0);
    }
    // LLAMA_FIT_CACHE_MARGIN: the newest cells of the cache and the prompt's work memory beside the margin
    {
        common_fit_outcome o;
        CHECK(common_fit_cells_lack(o, 102400) == INT64_MAX); // no fit
        o.success = true;
        o.n_ctx   = 250112;
        o.kv_grow = 832*MiB;
        o.left    = 133*MiB; // Glimmer 30B on 10 GB, 16-bit mask: 340 MiB for 102,400 cells do not fit
        CHECK(common_fit_cells_lack(o, 102400) > 200*MiB && common_fit_cells_lack(o, 102400) < 210*MiB);
        o.left    = 362*MiB; // one-bit mask
        CHECK(common_fit_cells_lack(o, 102400) < 0);
        o.n_ctx   = 32768;   // a context below that number: the whole cache counts
        CHECK(common_fit_cells_lack(o, 102400) == (832 - 362)*MiB);
        // the whole cache is on the card: 48 MiB for the driver beside the margin
        CHECK(common_fit_whole_lack(common_fit_outcome()) == INT64_MAX);
        o.kv_over = -20*MiB;
        CHECK(common_fit_whole_lack(o) == 28*MiB);
        o.kv_over = -48*MiB;
        CHECK(common_fit_whole_lack(o) == 0);
        {
            const auto whole = [&](size_t mib, uint32_t n_had, int64_t free_mib) { // 0.0009375 MiB a token
                return common_fit_cells_ctx(n_had, common_fit_cells_ctx_min(mib, 1048576, 256), n_had, 256, [&](uint32_t c) {
                    common_fit_outcome w; w.success = true; w.n_ctx = c; w.kv_over = (int64_t) c*983 - free_mib*MiB; return common_fit_whole_lack(w); });
            };
            CHECK(whole(24576, 400128, 424) == 400128); // 375 MiB, 49 left
            const uint32_t m = whole(24576, 400128, 380); // 5 left
            CHECK(m >= 340000 && m <= 354147 && m % 256 == 0);
            CHECK(whole(10240, 262144, 247) == 250112); // 0.8 left at 262,144: down to the least context, not below
            CHECK(whole(10240, 250112, 236) == 250112);
            CHECK(whole( 8192, 131072, 124) == 131072);
        }
        CHECK(common_fit_cells_ctx_min( 8192, 1048576,  256) == 204800);
        CHECK(common_fit_cells_ctx_min(10240, 1048576,  256) == 250112);
        CHECK(common_fit_cells_ctx_min(12288, 1048576, 1024) >= 250112);
        CHECK(common_fit_cells_ctx_min(24576, 1048576,  256) == 262144);
        CHECK(common_fit_cells_ctx_min(10240, 32768,    256) == 32768); // trained for less
        int asked = 0;
        const auto lack = [&](int64_t room) { return [=, &asked](uint32_t n) { asked++; return (int64_t) n*1000 - room; }; };
        // no upper limit but the context the fit had: kept if nothing lacks, else as large as fits, else the least
        CHECK(common_fit_cells_ctx(338176, 250112, 338176, 256, lack(338176000)) == 338176);
        const uint32_t n = common_fit_cells_ctx(338176, 250112, 338176, 256, lack(300000000));
        CHECK(n >= 290000 && n <= 300000 && n % 256 == 0);
        CHECK(common_fit_cells_ctx(338176, 250112, 338176, 256, lack(1000)) == 250112);
        CHECK(common_fit_cells_ctx(200192, 250112, 200192, 256, lack(1000)) == 200192); // already below the least
        // the context the fit had is kept as it is, also between two steps
        CHECK(common_fit_cells_ctx(400128, 250880, 400128, 1024, lack(400128000)) == 400128);
        CHECK(common_fit_cells_ctx(300000, 300000, 300000, 256, lack(1000)) == 300000); // --fit-ctx
        // with a sparse attention map up to 12 GB: never above 262,144, also if more would fit, and never below the least
        const auto pick = [&](size_t mib, uint32_t n_had, int64_t room) {
            return common_fit_cells_ctx(n_had, common_fit_cells_ctx_min(mib, 1048576, 256), common_fit_cells_ctx_most(mib, n_had, true), 256, lack(room));
        };
        for (const size_t mib : { 8192, 10240, 12288 }) {
            CHECK(pick(mib, 628992, 900000000) == 262144);
            const uint32_t m = pick(mib, 628992, 259000000);
            CHECK(m >= 250112 && m <= 259000);
        }
        CHECK(pick(10240, 628992, 1000) == 250112);
        CHECK(pick( 8192, 628992, 1000) == 204800);
        CHECK(pick(10240, 131072, 1000) == 131072);
        // ... on 16 and 24 GB the context stays if nothing lacks, else the largest where nothing lacks
        for (const size_t mib : { 16384, 24576 }) {
            CHECK(pick(mib, 628992, 628992000) == 628992);
            CHECK(pick(mib, 628992, 900000000) == 628992);
            const uint32_t m = pick(mib, 628992, 500000000);
            CHECK(m >= 480000 && m <= 500000 && m % 256 == 0);
            CHECK(pick(mib, 628992, 1000) == 262144);
        }
        CHECK(common_fit_cells_ctx_most(10240, 628992, false) == 628992); // no map: no such limit
        CHECK(common_fit_cells_ctx(628992, 204800, 262144, 256, [](uint32_t) { return INT64_MAX; }) == 204800); // no fit at all
        CHECK(asked < 100);
    }
    test_cache_ctx();
    if (n_fail == 0) {
        printf("test-smallfit: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
