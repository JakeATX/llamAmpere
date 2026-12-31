// Route selection of the 9..32-row verify switches (ggml/src/ggml-cuda/vwide-rows.h). CPU only:
//   g++ -std=c++17 -I ggml/src/ggml-cuda tests/test-vwide-rows.cpp -o /tmp/test-vwide-rows && /tmp/test-vwide-rows
#include "vwide-rows.h"

#include <cstdio>
#include <initializer_list>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s (T=%d g=%d)\n", __FILE__, __LINE__, #c, T, g); fails++; } } while (0)

static void test_attn() {
    for (int g = 1; g <= 16; ++g) {
        for (int T = 1; T <= 64; ++T) {
            CHECK(ggml_cuda_vwide_rows(T) == (T >= 9 && T <= 32));
            CHECK(ggml_cuda_vwide_attn_wants(g, T) == (T >= 9 && T <= 32 && g*T > 16));
            if (!ggml_cuda_vwide_rows(T)) {
                continue;
            }
            int max_w = 0, min_w = 0, off[64], len[64];
            CHECK(ggml_cuda_vwide_attn_widths(g, max_w, min_w));
            const int n = ggml_cuda_rows_plan(T, max_w, min_w, off, len, 64);
            if (g <= 3) {
                CHECK(n > 0); // the usual GQA factors slice every width of the range
            }
            int cur = 0;
            for (int s = 0; s < n; ++s) {
                CHECK(off[s] == cur && len[s] >= 1 && len[s] <= 8 && g*len[s] <= 16);
                if (g == 3) {
                    CHECK(g*len[s] > 8);
                }
                cur += len[s];
            }
            CHECK(n == 0 || cur == T);
        }
    }
}

static void test_loop_gate() {
    const int g = 0;
    for (int T = 1; T <= 64; ++T) {
        CHECK(ggml_cuda_vwide_lg_group_rows(T, false) == (T <= 8));
        CHECK(ggml_cuda_vwide_lg_group_rows(T, true) == (T <= 32));
        CHECK(ggml_cuda_vwide_lg_split_max_t(0, false) == 0);
        CHECK(ggml_cuda_vwide_lg_split_max_t(0, true) == 32);
        CHECK(ggml_cuda_vwide_lg_split_max_t(64, true) == 64);
    }
}

static void test_gqa() {
    const int g = 3;
    for (int T : {8, 9, 16, 24, 32, 63, 64}) {
        const bool mid = T >= 9 && T <= 63;
        // unset: nothing new, and the floor of the kernel is 64 rows for both forms
        for (bool factor : {false, true}) {
            CHECK(!ggml_cuda_vwide_gqa_wants(factor, T, false));
            CHECK(ggml_cuda_inkgqa_min_t(factor, false) == 64);
        }
        // set: the table form only; the factor form (and its probe in the graph) keeps 64
        CHECK(ggml_cuda_vwide_gqa_wants(false, T, true) == mid);
        CHECK(!ggml_cuda_vwide_gqa_wants(true, T, true));
        CHECK((T >= ggml_cuda_inkgqa_min_t(false, true)) == (T >= 9));
        CHECK((T >= ggml_cuda_inkgqa_min_t(true, true)) == (T >= 64));
    }
}

int main() {
    test_gqa();
    test_attn();
    test_loop_gate();
    const int T = 0, g = 0;
    CHECK(!ggml_cuda_vwide_env_on("VWIDE_TEST_UNSET"));
    setenv("VWIDE_TEST_UNSET", "0", 1);
    CHECK(!ggml_cuda_vwide_env_on("VWIDE_TEST_UNSET"));
    setenv("VWIDE_TEST_UNSET", "1", 1);
    CHECK(ggml_cuda_vwide_env_on("VWIDE_TEST_UNSET"));
    printf("%s\n", fails ? "FAILED" : "PASSED");
    return fails != 0;
}
