// rows of the layer input device buffer between the full batch and 64, and the length of the server's prompt calls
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

    // not set: one ubatch, at most 512 rows
    CHECK(llama_dev_rows_ubatch(-1, 1, 2048, 2048) == 512);
    CHECK(llama_dev_rows_ubatch(-1, 1, 4096, 1024) == 512);
    CHECK(llama_dev_rows_ubatch(-1, 1, 2048, 512)  == 512);
    CHECK(llama_dev_rows_ubatch(-1, 1, 2048, 256)  == 256);
    CHECK(llama_dev_rows_ubatch(-1, 1, 2048, 64)   == 0);
    CHECK(llama_dev_rows_ubatch(-1, 1, 512,  512)  == 0);  // the full buffer already has these rows
    CHECK(llama_dev_rows_ubatch(-1, 0, 2048, 2048) == 0);  // no pipeline
    CHECK(llama_dev_rows_ubatch(-1, 1, 4096, 4096, true) == 0); // experts

    CHECK(llama_dev_rows_ubatch(512,  1, 2048, 2048, true) == 0); // experts: never
    CHECK(llama_dev_rows_ubatch(1,    1, 2048, 512,  true) == 0);

    using ctl = common_dev_rows_ctl;
    CHECK(!ctl::usable(2048, 2048)); // the full buffer fits: nothing changes
    CHECK(!ctl::usable(2048, 0));    // no buffer
    CHECK(!ctl::usable(2048, 64));   // decode steps only
    CHECK(!ctl::usable(32, 64));
    CHECK( ctl::usable(2048, 512));

    // a full card: two whole calls in ubatches of 512, then short ones until the next prompt
    ctl c;
    c.start();
    CHECK(!c.seen(2048, 512, 512) && !c.cut);
    CHECK( c.seen(2048, 512, 512) &&  c.cut);
    CHECK(!c.seen(512,  512, 512) &&  c.cut);
    c.start();
    CHECK(!c.cut);

    // the ladder gets more: calls stay whole, said once
    CHECK( c.seen(2048, 2048, 512) && !c.cut);
    CHECK(!c.seen(2048, 2048, 512) && !c.cut);
    CHECK(!c.seen(2048, 1024, 512) && !c.cut);
    // the borrowed memory is gone deeper in the prompt
    CHECK(!c.seen(2048, 512, 512) && !c.cut);
    CHECK( c.seen(2048, 512, 512) &&  c.cut);

    // one small call between large ones does not count, short calls say nothing
    c.start();
    CHECK(!c.seen(2048, 512, 512) && !c.cut);
    CHECK(!c.seen(300,  300, 512) && !c.cut);
    CHECK( c.seen(2048, 2048, 512) && !c.cut);
    CHECK(!c.seen(2048, 512, 512) && !c.cut);
    CHECK(!c.seen(0, 0, 512) && !c.cut);

    // calls beside a writing user do not count, the ones after it do
    c.start();
    c.mixed = true;
    CHECK(!c.seen(2048, 512, 512) && !c.cut);
    CHECK(!c.seen(2048, 512, 512) && !c.cut);
    c.mixed = false;
    CHECK( c.seen(2048, 2048, 512) && !c.cut);
    c.mixed = true;
    c.start();
    CHECK(!c.mixed);
    if (g_fail == 0) {
        std::printf("test-dev-rows: OK\n");
    }
    return g_fail != 0;
}
