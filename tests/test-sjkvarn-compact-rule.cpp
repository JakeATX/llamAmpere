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
    // the sub-switches follow the shape only while COMPACT is unset: setting one never turns another on
    CHECK(sj_compact_q16_sub_switch(nullptr, nullptr, true,  false) == 1);
    CHECK(sj_compact_q16_sub_switch(nullptr, "1",     true,  false) == 0);
    CHECK(sj_compact_q16_sub_switch(nullptr, "0",     true,  false) == 0);
    CHECK(sj_compact_q16_sub_switch("1",     "1",     false, false) == 1);
    CHECK(sj_compact_q16_sub_switch("0",     nullptr, true,  false) == 0);
    CHECK(sj_compact_q16_coal_switch(nullptr, nullptr, true, false) == 1);
    CHECK(sj_compact_q16_coal_switch(nullptr, "1",     true, false) == 0);
    // COAL keeps its old parse: empty, 0, off = off; 2 = check; anything else = on
    CHECK(sj_compact_q16_coal_switch("on",   nullptr, true, false) == 1);
    CHECK(sj_compact_q16_coal_switch("true", nullptr, true, false) == 1);
    CHECK(sj_compact_q16_coal_switch("yes",  "1",     true, false) == 1);
    CHECK(sj_compact_q16_coal_switch("off",  nullptr, true, false) == 0);
    CHECK(sj_compact_q16_coal_switch("0",    nullptr, true, false) == 0);
    CHECK(sj_compact_q16_coal_switch("",     nullptr, true, false) == 0);
    CHECK(sj_compact_q16_coal_switch("2",    nullptr, true, false) == 2);
    // ROUTERGATE steps aside only when MOEG is on and may take the gate
    CHECK(routergate_yields_to_moeg(1, nullptr));
    CHECK(routergate_yields_to_moeg(2, "1"));
    CHECK(!routergate_yields_to_moeg(0, nullptr));
    CHECK(!routergate_yields_to_moeg(1, "0"));
    printf("test-sjkvarn-compact-rule OK\n");
    return 0;
}
