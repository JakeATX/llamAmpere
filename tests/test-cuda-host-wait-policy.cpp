// MEGAK3-SPIN: LLAMA_CUDA_SPIN / LLAMA_CUDA_SPIN_US parsing (pure, no GPU)
#include "host-wait-policy.h"

#include <cstdio>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++n_fail; } } while (0)

using P = ggml_cuda_host_wait_policy;

int main() {
    CHECK(!P::parse(nullptr, nullptr).on() && P::parse(nullptr, nullptr).spin_us == 0);
    CHECK(!P::parse("0", "500").on() && P::parse("0", "500").spin_us == 0); // off: SPIN_US alone does nothing
    CHECK(!P::parse("", nullptr).on());
    CHECK(!P::parse("junk", nullptr).on());
    CHECK(P::parse("1", nullptr).mode == P::SPIN && P::parse("1", nullptr).spin_us == 250);
    CHECK(P::parse("spin", nullptr).mode == P::SPIN);
    CHECK(P::parse("yield", nullptr).mode == P::YIELD);
    CHECK(P::parse("2", nullptr).mode == P::BOUNDED && P::parse("bounded", nullptr).mode == P::BOUNDED);
    CHECK(P::parse("bounded", "0").spin_us == 0);
    CHECK(P::parse("bounded", "100").spin_us == 100);
    CHECK(P::parse("bounded", "-5").spin_us == 250);
    CHECK(P::parse("bounded", "12x").spin_us == 250);
    CHECK(P::parse("bounded", "99999999").spin_us == 1000000);
    if (n_fail) {
        fprintf(stderr, "%d check(s) FAILED\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
