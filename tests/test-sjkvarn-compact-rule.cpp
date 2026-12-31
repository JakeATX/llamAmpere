// the shape rule of the compact sparse SJ-KVaRN switches (ggml/src/ggml-cuda/sjkvarn-compact-rule.h), no GPU
#include "../ggml/src/ggml-cuda/sjkvarn-compact-rule.h"

#include <cstdio>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    CHECK(sj_compact_q16_shape(16, 2));
    CHECK(!sj_compact_q16_shape(24, 2));
    CHECK(!sj_compact_q16_shape(16, 4));
    // unset: by shape, never under legacy
    CHECK(sj_compact_q16_switch(nullptr, true,  false) == 1);
    CHECK(sj_compact_q16_switch(nullptr, false, false) == 0);
    CHECK(sj_compact_q16_switch(nullptr, true,  true)  == 0);
    // a set variable decides, whatever the shape
    CHECK(sj_compact_q16_switch("0",   true,  false) == 0);
    CHECK(sj_compact_q16_switch("off", true,  false) == 0);
    CHECK(sj_compact_q16_switch("",    true,  false) == 0);
    CHECK(sj_compact_q16_switch("1",   false, true)  == 1);
    CHECK(sj_compact_q16_switch("2",   false, false) == 2);
    printf("test-sjkvarn-compact-rule OK\n");
    return 0;
}
