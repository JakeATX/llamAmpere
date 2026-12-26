// Row decisions of prompt_buffers_resize(): the start value is the boot reserve's rows, and the rules that used to
// recognise "not changed yet" by the old fixed 512 start keep working with any boot reserve.
#include "../src/llama-ub-rows.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

// the SWA rule as prompt_buffers_resize() applies it after the decode rule left `rows` as it is
static uint32_t swa_decision(uint32_t boot_rows, uint32_t rows_after_decode_rule, uint32_t n_tokens, uint32_t n_ubatch,
        uint32_t sched_reserve_tokens, bool eligible) {
    const uint32_t start = llama_ub_resize_start_rows(boot_rows);
    uint32_t rows = rows_after_decode_rule ? rows_after_decode_rule : start;
    if (llama_ub_swa_full_rows_applies(rows, start, n_tokens, eligible)) {
        rows = llama_ub_swa_full_rows(n_tokens, n_ubatch, sched_reserve_tokens);
    }
    return std::min(rows, n_ubatch);
}

int main() {
    // the start value is the boot reserve's rows; 512 before the first reserve
    const uint32_t boots[] = { 64, 128, 256, 384, 448, 512, 1024, 2048, 4096 };
    for (uint32_t b : boots) {
        CHECK(llama_ub_resize_start_rows(b) == b);
    }
    CHECK(llama_ub_resize_start_rows(0) == 512);

    // (a) LLAMA_LADDER_SWA_ROWS with a 256-row boot reserve (elastic KV boot ub 256), n_ubatch 1024, SWA model,
    //     700-token single-sequence prompt: the full-row SWA prefill still applies -> 1024 rows
    CHECK(swa_decision(256, 0, 700, 1024, 256, true) == 1024);
    // (b) default 512 boot: unchanged -> 1024 rows; a short prompt keeps 512; a decode step lowered to the writing
    //     scratch (16 rows) does not take the SWA rule
    CHECK(swa_decision(512, 0, 700, 1024, 512, true) == 1024);
    CHECK(swa_decision(512, 0, 300, 1024, 512, true) == 512);
    CHECK(swa_decision(512, 16, 700, 1024, 512, true) == 16);
    // (c) LLAMA_UB_FIT_ROWS=256 without the SWA rule: the call starts (and stays) at the 256-row boot reserve
    CHECK(swa_decision(256, 0, 700, 1024, 256, false) == 256);
    CHECK(swa_decision(256, 0, 8, 1024, 256, false) == 256);

    printf("test-ub-rows: all checks passed\n");
    return 0;
}
