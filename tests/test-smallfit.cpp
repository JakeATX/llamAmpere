// fork (SMALLFIT, row 45v; FIT-STEP-MIN): sizing math of LLAMA_SMALLFIT + binary-halving context fit (pure, no model, no GPU)
#include "../src/llama-smallfit.h"
#include "fit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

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

    if (n_fail == 0) {
        printf("test-smallfit: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
