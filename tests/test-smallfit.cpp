// fork (SMALLFIT, row 45v): sizing math of LLAMA_SMALLFIT (pure, no model, no GPU)
#include "../src/llama-smallfit.h"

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

    if (n_fail == 0) {
        printf("test-smallfit: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
