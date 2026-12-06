// [S2-BORROW] host-side rules of the prefix borrow between live slots (LLAMA_CACHE_BORROW, default off)
#include "server-prefix-borrow.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

static server_prefix_borrow_ckpt ckpt(int64_t n_tokens, bool restorable = true) {
    server_prefix_borrow_ckpt c;
    c.n_tokens   = n_tokens;
    c.pos_min    = 0;
    c.pos_max    = n_tokens - 1;
    c.restorable = restorable;
    return c;
}

static void test_pick() {
    // a parent with 100K tokens and checkpoints along it; the sub-agent shares the first 90,000 tokens
    const std::vector<server_prefix_borrow_ckpt> grid = {
        ckpt(1024), ckpt(16384), ckpt(49152), ckpt(81920), ckpt(90000), ckpt(98304), ckpt(100000),
    };
    // newest checkpoint fully inside the common prefix (90000 itself is inside: pos_max 89999 < lcp)
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 0, 256) == 4);
    // one replay token must remain: a checkpoint that ends at the last shared position is not taken
    CHECK(server_prefix_borrow_pick(grid, 100000, 89999, 0, 256) == 3);
    // identical prompt: the checkpoint at the very end still leaves the server's own replay of one token
    CHECK(server_prefix_borrow_pick(grid, 100000, 100000, 0, 256) == 6);
    // the receiving slot already holds as much or more: nothing to borrow
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 90000, 256) == -1);
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 95000, 256) == -1);
    // gain below the minimum is not worth a stream copy
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 89900, 256) == -1);
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 89744, 256) == 4);
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 89745, 256) == -1);
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 89999, 1) == 4);
    CHECK(server_prefix_borrow_pick(grid, 100000, 90000, 89999, 0) == 4); // 0 is read as 1
    // short common prefix: only the early checkpoints qualify
    CHECK(server_prefix_borrow_pick(grid, 100000, 20000, 0, 256) == 1);
    CHECK(server_prefix_borrow_pick(grid, 100000, 1000, 0, 256) == -1);
    CHECK(server_prefix_borrow_pick(grid, 100000, 0, 0, 256) == -1);
    // a donor that holds fewer tokens than a checkpoint claims (cut after the checkpoint was made) skips it
    CHECK(server_prefix_borrow_pick(grid, 85000, 90000, 0, 256) == 3);
    CHECK(server_prefix_borrow_pick({}, 100000, 90000, 0, 256) == -1);
}

static void test_pick_rejects() {
    std::vector<server_prefix_borrow_ckpt> list = { ckpt(4096), ckpt(8192, false), ckpt(1), ckpt(0), ckpt(-5) };
    // not restorable (sealed-exact, missing drafter part, unreachable) and one-token checkpoints are skipped
    CHECK(server_prefix_borrow_pick(list, 10000, 10000, 0, 1) == 0);
    list[0].restorable = false;
    CHECK(server_prefix_borrow_pick(list, 10000, 10000, 0, 1) == -1);
    // broken position ranges (bad sidecar data) are never picked
    std::vector<server_prefix_borrow_ckpt> bad = { ckpt(4096), ckpt(4096), ckpt(4096) };
    bad[0].pos_min = -1;
    bad[1].pos_min = 5000; // pos_max < pos_min
    bad[2].pos_max = 20000; // beyond the common prefix
    CHECK(server_prefix_borrow_pick(bad, 10000, 10000, 0, 1) == -1);
    // equal candidates: the first one stays (strictly more tokens needed to replace it)
    const std::vector<server_prefix_borrow_ckpt> same = { ckpt(4096), ckpt(4096) };
    CHECK(server_prefix_borrow_pick(same, 10000, 10000, 0, 1) == 0);
    // order does not matter: the largest inside the prefix wins
    const std::vector<server_prefix_borrow_ckpt> mixed = { ckpt(8192), ckpt(2048), ckpt(6000), ckpt(9000) };
    CHECK(server_prefix_borrow_pick(mixed, 10000, 8500, 0, 1) == 0);
    CHECK(server_prefix_borrow_pick(mixed, 10000, 9500, 0, 1) == 3);
    // a windowed checkpoint (pos_min > 0) is judged by pos_max and n_tokens only
    server_prefix_borrow_ckpt ring = ckpt(6000);
    ring.pos_min = 5000;
    CHECK(server_prefix_borrow_pick({ ring }, 10000, 7000, 0, 1) == 0);
}

static void test_bytes() {
    size_t need = 1;
    CHECK(server_prefix_borrow_bytes(1000, 96, 100, 4, need) && need == 1000 + 96 + 400);
    CHECK(server_prefix_borrow_bytes(0, 0, 0, 4, need) && need == 0);
    CHECK(!server_prefix_borrow_bytes(SIZE_MAX, 96, 100, 4, need) && need == 0);
    CHECK(!server_prefix_borrow_bytes(SIZE_MAX - 495, 96, 100, 4, need));
    CHECK(server_prefix_borrow_bytes(SIZE_MAX - 496, 96, 100, 4, need) && need == SIZE_MAX);
    CHECK(!server_prefix_borrow_bytes(0, 0, SIZE_MAX / 2, 4, need));
}

static void test_env_defaults() {
    // the test runs without the envs: off, 256 tokens, busy donors allowed once the flag is on
    if (!std::getenv("LLAMA_CACHE_BORROW")) {
        CHECK(!server_prefix_borrow_enabled());
    }
    if (!std::getenv("LLAMA_CACHE_BORROW_MIN")) {
        CHECK(server_prefix_borrow_min_gain() == 256);
    }
    if (!std::getenv("LLAMA_CACHE_BORROW_STARTED")) {
        CHECK(!server_prefix_borrow_started_donor());
    }
    if (!std::getenv("LLAMA_CACHE_BORROW_BUSY")) {
        CHECK(server_prefix_borrow_busy_donor());
    }
    if (!std::getenv("LLAMA_CACHE_BORROW_SWA")) {
        CHECK(!server_prefix_borrow_swa());
    }
    if (!std::getenv("LLAMA_CACHE_BORROW_PART")) {
        CHECK(!server_prefix_borrow_part());
    }
    if (!std::getenv("LLAMA_CACHE_BORROW_ROUTE")) {
        CHECK(!server_prefix_borrow_route());
    }
    auto & counts = server_prefix_borrow_stats();
    CHECK(counts.engaged == 0 && counts.tokens == 0 && counts.failed == 0);
    counts.engaged += 1;
    CHECK(server_prefix_borrow_stats().engaged == 1);
}

// W-REC-2b: no-checkpoint borrow length and the routing rule
static void test_part_and_route() {
    // parent 100K, sub-agent shares 90K of a 95K prompt: take 90K
    CHECK(server_prefix_borrow_part_len(100000, 90000, 95000, 0, 256) == 90000);
    // the whole prompt is the donor's prefix: leave one token to read
    CHECK(server_prefix_borrow_part_len(100000, 95000, 95000, 0, 256) == 94999);
    // donor shorter than the common prefix cannot give more than it holds
    CHECK(server_prefix_borrow_part_len(5000, 5000, 9000, 0, 256) == 5000);
    // gain below the minimum over what the slot has: no borrow
    CHECK(server_prefix_borrow_part_len(100000, 90000, 95000, 89800, 256) == 0);
    CHECK(server_prefix_borrow_part_len(100000, 90000, 95000, 89744, 256) == 90000);
    CHECK(server_prefix_borrow_part_len(100000, 90000, 95000, 90000, 1) == 0);
    CHECK(server_prefix_borrow_part_len(10, 10, 1, 0, 1) == 0);
    CHECK(server_prefix_borrow_part_len(10, 10, 2, 0, 0) == 1);
    // routing: the parent would lose 10K -> away; continuing its own conversation (lcp == its tokens) -> stay
    CHECK( server_prefix_borrow_route_away(100000, 90000, 256));
    CHECK(!server_prefix_borrow_route_away(100000, 100000, 256));
    CHECK(!server_prefix_borrow_route_away(100000, 99900, 256));
    CHECK(!server_prefix_borrow_route_away(1000, 5000, 256));
}

// [XFER] LLAMA_CACHE_XFER_CKPTS: which further checkpoints move with a borrowed or shared prefix
static void test_xfer_pick() {
    const std::vector<server_prefix_borrow_ckpt> grid = {
        ckpt(1024), ckpt(16384), ckpt(49152, false), ckpt(81920), ckpt(90000), ckpt(98304), ckpt(100000),
    };
    typedef std::vector<int> idx;
    // resume at 90,000 (index 4): the newest restorable ones below it, in list order
    CHECK(server_prefix_xfer_pick(grid, 4, 1) == idx({3}));
    CHECK(server_prefix_xfer_pick(grid, 4, 2) == idx({1, 3}));    // 49,152 cannot be restored: skipped
    CHECK(server_prefix_xfer_pick(grid, 4, 8) == idx({0, 1, 3})); // never the picked one, never a later one
    CHECK(server_prefix_xfer_pick(grid, 0, 8).empty());           // nothing below the first
    CHECK(server_prefix_xfer_pick(grid, 4, 0).empty());           // off
    CHECK(server_prefix_xfer_pick(grid, -1, 8).empty());          // no checkpoint (memory that can be cut anywhere)
    CHECK(server_prefix_xfer_pick(grid, 7, 8).empty());           // out of range
    // a checkpoint that covers fewer tokens but ends after the picked one stays behind
    std::vector<server_prefix_borrow_ckpt> odd = { ckpt(500), ckpt(800), ckpt(1000) };
    odd[1].pos_max = 2000;
    CHECK(server_prefix_xfer_pick(odd, 2, 8) == idx({0}));
    if (!std::getenv("LLAMA_CACHE_XFER_CKPTS")) {
        CHECK(server_prefix_xfer_ckpts() == 0); // default off
    }
    if (!std::getenv("LLAMA_CACHE_BORROW_FORK")) {
        CHECK(server_prefix_borrow_fork_tail() == 0); // [PFX-FORK] default off
    }
}

int main() {
    test_xfer_pick();
    test_pick();
    test_part_and_route();
    test_pick_rejects();
    test_bytes();
    test_env_defaults();
    std::printf("PASS prefix borrow pick, byte budget and env defaults\n");
    return 0;
}
