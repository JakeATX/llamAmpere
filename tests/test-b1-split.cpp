// CPU-only tests of the slot-state rules of the layer-major prompt over several GPUs (LLAMA_B1_SPLIT).
#include "llama-b1.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static void test_overwritten() {
    const std::vector<std::pair<uintptr_t, size_t>> used = { { 100, 50 }, { 400, 1 }, { 600, 0 } };
    CHECK( llama_b1::range_overwritten(100, 50, used));
    CHECK( llama_b1::range_overwritten(149, 10, used));
    CHECK( llama_b1::range_overwritten( 50, 51, used));
    CHECK( llama_b1::range_overwritten(  0, 1000, used));
    CHECK( llama_b1::range_overwritten(400, 1, used));
    CHECK(!llama_b1::range_overwritten(150, 50, used));
    CHECK(!llama_b1::range_overwritten( 50, 50, used));
    CHECK(!llama_b1::range_overwritten(401, 10, used));
    CHECK(!llama_b1::range_overwritten(590, 20, used)); // an empty write dirties nothing
    CHECK(!llama_b1::range_overwritten(120, 0, used));
    CHECK(!llama_b1::range_overwritten(120, 10, {}));
}

// part i fits at most cap[i] ubatches; planned[i] ends at the group it last planned
static size_t agree(const std::vector<size_t> & cap, size_t want, std::vector<size_t> & planned) {
    planned.assign(cap.size(), 0);
    return llama_b1::agree_group(cap.size(), want, [&](size_t i, size_t g) {
        planned[i] = std::min(g, cap[i]);
        return planned[i];
    });
}

static void test_agree() {
    std::vector<size_t> planned;
    const std::vector<std::vector<size_t>> cases = {
        { 8, 8 }, { 3, 8 }, { 8, 3 }, { 8, 5, 2 }, { 2, 5, 8 }, { 1, 1 }, { 9, 4, 7, 1 },
    };
    for (const auto & cap : cases) {
        const size_t g = agree(cap, 8, planned);
        size_t least = 8;
        for (size_t c : cap) {
            least = std::min(least, c);
        }
        CHECK(g == least);
        for (size_t p : planned) {
            CHECK(p == g); // every GPU ends with a plan of the same group
        }
    }
    CHECK(agree({ 8, 0 }, 8, planned) == 0);
    CHECK(agree({ 0, 8 }, 8, planned) == 0);
    CHECK(agree({ 4, 4 }, 0, planned) == 0);
}

int main() {
    test_overwritten();
    test_agree();
    printf("test-b1-split: ok\n");
    return 0;
}
