// confidence-tiered deep draft rounds (common/speculative-deep16.h): env parse, deep cap, accepted-count estimate
#include "speculative-deep16.h"

#include <cmath>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    using cfg = common_spec_deep16_cfg;

    // off unless LLAMA_SPEC_DEEP16 is a nonzero integer
    CHECK(!cfg::parse(nullptr, nullptr, nullptr).on);
    CHECK(!cfg::parse("0", "7", "3").on);
    CHECK(!cfg::parse("", nullptr, nullptr).on);

    // defaults: base 7, min 3
    cfg c = cfg::parse("1", nullptr, nullptr);
    CHECK(c.on && !c.bad && c.base == 7 && c.min == 3.0f);
    c = cfg::parse("1", "5", "2.5");
    CHECK(c.on && c.base == 5 && c.min == 2.5f);

    // malformed values keep the feature off
    for (const char * b : { "0", "15", "-1", "7x", "abc" }) {
        const cfg x = cfg::parse("1", b, nullptr);
        CHECK(!x.on && x.bad);
    }
    for (const char * m : { "-0.5", "16", "nan", "3x", "x" }) {
        const cfg x = cfg::parse("1", nullptr, m);
        CHECK(!x.on && x.bad);
    }

    // deep cap: n_max bounded by 15 drafts and the per-call bound; 0 when it cannot pass the base depth
    c = cfg::parse("1", nullptr, nullptr);
    CHECK(c.deep_cap(15, 0) == 15);
    CHECK(c.deep_cap(20, 0) == 15);
    CHECK(c.deep_cap(15, 10) == 10);
    CHECK(c.deep_cap(15, -1) == 15);
    CHECK(c.deep_cap(7, 0) == 0);
    CHECK(c.deep_cap(5, 0) == 0);
    CHECK(c.deep_cap(15, 7) == 0);
    CHECK(c.deep_cap(8, 0) == 8);

    // estimate = sum of running products of the top-1 probabilities
    common_spec_deep16_est e;
    const float q[7] = { 0.9f, 0.8f, 0.9f, 0.7f, 0.95f, 0.6f, 0.9f };
    double prod = 1.0, sum = 0.0;
    for (float v : q) {
        e.add(v);
        prod *= v;
        sum  += prod;
    }
    CHECK(std::fabs(e.est - (float) sum) < 1e-5f);
    CHECK(e.est >= 3.0f);               // ~3.64: a confident block goes deep at the default min
    e.reset();
    for (int k = 0; k < 7; ++k) {
        e.add(0.5f);
    }
    CHECK(e.est < 1.0f);                // ~0.99: a weak block stays at the base depth
    e.reset();
    CHECK(e.est == 0.0f && e.prod == 1.0f);

    if (g_fail) {
        std::fprintf(stderr, "test-spec-deep16: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-spec-deep16: OK\n");
    return 0;
}
