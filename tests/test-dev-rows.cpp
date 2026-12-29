// rows of the layer input device buffer between the full batch and 64, and the server's prompt chunk that follows them
#include "dev-rows.h"
#include "../src/llama-dev-rows.h"

#include <cstdio>
#include <initializer_list>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    // off, or no pipeline: never a step in between
    for (int pipe = 0; pipe <= 2; ++pipe) {
        CHECK(llama_dev_rows_ubatch(0, pipe, 2048, 512) == 0);
    }
    CHECK(llama_dev_rows_ubatch(1, 0, 2048, 512) == 0);

    CHECK(llama_dev_rows_ubatch(1, 1, 2048, 512) == 512);
    CHECK(llama_dev_rows_ubatch(1, 2, 4096, 2048) == 2048);
    CHECK(llama_dev_rows_ubatch(1, 1, 512, 512) == 0);  // the full buffer already has these rows
    CHECK(llama_dev_rows_ubatch(1, 1, 2048, 64) == 0);  // the compact buffer already has these rows
    CHECK(llama_dev_rows_ubatch(1, 1, 2048, 65) == 65);
    CHECK(llama_dev_rows_ubatch(1, 1, 2048, 32) == 0);

    // a number of rows of its own, for an ubatch as large as the batch
    CHECK(llama_dev_rows_ubatch(1,    1, 2048, 2048) == 0);
    CHECK(llama_dev_rows_ubatch(512,  1, 2048, 2048) == 512);
    CHECK(llama_dev_rows_ubatch(512,  0, 2048, 2048) == 0);
    CHECK(llama_dev_rows_ubatch(2048, 1, 2048, 512)  == 0);
    CHECK(llama_dev_rows_ubatch(64,   1, 2048, 512)  == 0);
    CHECK(llama_dev_rows_ubatch(-1,   1, 2048, 512)  == 0);

    CHECK(common_dev_rows_chunk(2048, 2048) == 2048);      // the full buffer fits: nothing changes
    CHECK(common_dev_rows_chunk(2048, 0) == 2048);         // no buffer
    CHECK(common_dev_rows_chunk(2048, 64) == 2048);        // decode steps only
    CHECK(common_dev_rows_chunk(2048, 512) == 512);
    CHECK(common_dev_rows_chunk(32, 64) == 32);            // never above the batch

    // whatever step is taken, the chunk fits it, and no step means the whole batch
    for (int32_t n_batch : { 1, 63, 64, 65, 512, 2048, 4096 }) {
        for (int32_t n_ubatch : { 1, 64, 65, 256, 512, 2048, 4096 }) {
            if (n_ubatch > n_batch) {
                continue;
            }
            const int64_t rows = llama_dev_rows_ubatch(1, 1, n_batch, n_ubatch);
            CHECK(common_dev_rows_chunk(n_batch, (int32_t) rows) == (rows > 0 ? n_ubatch : n_batch));
        }
    }
    if (g_fail == 0) {
        std::printf("test-dev-rows: OK\n");
    }
    return g_fail != 0;
}
