// per-depth draft gates (common/speculative-dgate.h): LLAMA_SPEC_DGATE parser, preset and slot mapping
#include "speculative-dgate.h"

#include <cstdio>
#include <string>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static bool parse(const char * s, common_spec_dgate_config & c) {
    std::string err;
    const bool ok = common_spec_dgate_parse(s, c, err);
    CHECK(ok == err.empty());
    return ok;
}

int main() {
    common_spec_dgate_config c;

    // unset / off: valid, disabled, every slot ungated
    for (const char * s : { (const char *) nullptr, "", "0", "off", "  " }) {
        CHECK(parse(s, c));
        CHECK(!c.enabled && !c.invalid);
        for (int k = 0; k <= 16; ++k) {
            CHECK(c.threshold(k) == 0.0f);
        }
    }

    // preset g7 = s3..s5 0.25, s6..s7 0.3, kept mode; no gate on slot 1/2 or past 7
    CHECK(parse("g7", c));
    CHECK(c.enabled && c.mode == COMMON_SPEC_DGATE_MODE_KEPT);
    CHECK(c.threshold(1) == 0.0f && c.threshold(2) == 0.0f);
    CHECK(c.threshold(3) == 0.25f && c.threshold(4) == 0.25f && c.threshold(5) == 0.25f);
    CHECK(c.threshold(6) == 0.3f && c.threshold(7) == 0.3f);
    CHECK(c.threshold(8) == 0.0f && c.threshold(15) == 0.0f && c.threshold(16) == 0.0f);

    // explicit keys override the preset in order, mode switch
    CHECK(parse("g7, s3=0.1 ,mode=top1,s15=0.5", c));
    CHECK(c.enabled && c.mode == COMMON_SPEC_DGATE_MODE_TOP1);
    CHECK(c.threshold(3) == 0.1f && c.threshold(15) == 0.5f && c.threshold(4) == 0.25f);

    // malformed values: rejected, config left disabled
    for (const char * s : { "s1=0.2", "s16=0.2", "s2=1", "s2=1.5", "s2=-0.1", "s2=+0.1", "s2=0x1", "s2=abc",
                            "s2=0.2x", "mode=all", "mode=top1", "s2=0", "x=0.2", "g8", "s2=0.2,,s3=0.2", "s02=0.2",
                            "s2=", "=0.2", "s2=nan", "s2=inf" }) {
        std::string err;
        CHECK(!common_spec_dgate_parse(s, c, err));
        CHECK(!err.empty());
        CHECK(!c.enabled);
    }

    if (g_fail) {
        std::fprintf(stderr, "test-spec-dgate: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test-spec-dgate: OK\n");
    return 0;
}
