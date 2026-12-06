// [RADIX] token-prefix index of the RAM prompt cache (LLAMA_CACHE_RADIX, default off): the index must give the same
// common-prefix lengths as a token-by-token comparison, through inserts, erases and edge splits / joins
#include "server-prefix-radix.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

typedef std::vector<int32_t> seq;

static size_t lcp(const seq & a, const seq & b) {
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) {
        n++;
    }
    return n;
}

static void check_all(const server_prefix_radix & rx, const std::map<uint64_t, seq> & ref, const seq & q) {
    std::vector<std::pair<uint64_t, size_t>> out;
    const size_t longest = rx.match(q.data(), q.size(), out);
    CHECK(out.size() == ref.size());
    CHECK(rx.size() == ref.size());
    size_t want = 0;
    std::map<uint64_t, size_t> got(out.begin(), out.end());
    CHECK(got.size() == ref.size()); // every id exactly once
    for (const auto & kv : ref) {
        CHECK(got.count(kv.first) == 1);
        CHECK(got[kv.first] == lcp(kv.second, q));
        want = std::max(want, lcp(kv.second, q));
    }
    CHECK(longest == want);
}

static void test_shapes() {
    server_prefix_radix rx;
    std::map<uint64_t, seq> ref;
    const auto add = [&](uint64_t id, const seq & s) { rx.insert(id, s.data(), s.size()); ref[id] = s; };
    const auto del = [&](uint64_t id) { CHECK(rx.erase(id)); ref.erase(id); };

    check_all(rx, ref, {1, 2, 3}); // empty index
    add(1, {1, 2, 3, 4, 5, 6});
    CHECK(rx.n_nodes() == 1);
    add(2, {1, 2, 3, 9, 9});       // splits the edge after 3 tokens: the shared start is stored once
    CHECK(rx.n_nodes() == 3);
    add(3, {1, 2, 3});             // ends on the split node
    CHECK(rx.n_nodes() == 3);
    add(4, {7, 7});                // shares nothing
    add(5, {1, 2, 3, 4, 5, 6, 7}); // continues a stored sequence
    add(6, {});                    // empty prompt
    add(7, {1, 2, 3, 4, 5, 6});    // the same tokens as id 1
    for (const seq & q : std::vector<seq>{{}, {1}, {1, 2, 3}, {1, 2, 3, 4}, {1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 6, 7, 8},
                                         {1, 2, 3, 9}, {1, 2, 8}, {7}, {7, 7, 7}, {2, 2}}) {
        check_all(rx, ref, q);
    }
    CHECK(!rx.erase(99));
    del(3); check_all(rx, ref, {1, 2, 3, 4});
    del(2); check_all(rx, ref, {1, 2, 3, 9}); // the split node has one child left: the edges are joined again
    del(1); check_all(rx, ref, {1, 2, 3, 4, 5, 6});
    del(7); del(5); del(4); del(6);
    CHECK(rx.size() == 0 && rx.n_nodes() == 0);
    add(8, {4, 4});
    add(8, {5, 5}); // same id again: replaced
    CHECK(rx.size() == 1);
    check_all(rx, ref, {4, 4});
    rx.clear();
    CHECK(rx.size() == 0 && rx.n_nodes() == 0 && !rx.contains(8));
}

// chats that share long starts (system prompt, a document) with random tails, inserted and evicted in random order
static void test_random() {
    uint32_t state = 12345;
    const auto rnd = [&](uint32_t n) { state = state * 1664525u + 1013904223u; return (state >> 8) % n; };
    for (int round = 0; round < 40; ++round) {
        server_prefix_radix rx;
        std::map<uint64_t, seq> ref;
        std::vector<seq> pool;
        uint64_t next_id = 1;
        for (int step = 0; step < 300; ++step) {
            const uint32_t op = rnd(10);
            if (op < 6 || ref.empty()) {
                seq s;
                if (!pool.empty() && rnd(4) != 0) {
                    const seq & base = pool[rnd((uint32_t) pool.size())];
                    s.assign(base.begin(), base.begin() + rnd((uint32_t) base.size() + 1));
                }
                for (uint32_t i = 0, n = rnd(40); i < n; ++i) {
                    s.push_back((int32_t) rnd(3)); // tiny vocabulary: many shared starts
                }
                pool.push_back(s);
                rx.insert(next_id, s.data(), s.size());
                ref[next_id++] = s;
            } else {
                auto it = ref.begin();
                std::advance(it, rnd((uint32_t) ref.size()));
                CHECK(rx.erase(it->first));
                ref.erase(it);
            }
            seq q = pool[rnd((uint32_t) pool.size())];
            if (rnd(2)) {
                q.resize(rnd((uint32_t) q.size() + 1));
            }
            for (uint32_t i = 0, n = rnd(5); i < n; ++i) {
                q.push_back((int32_t) rnd(3));
            }
            check_all(rx, ref, q);
            CHECK(rx.n_nodes() <= 2 * ref.size()); // compressed: at most one inner node per sequence
        }
        while (!ref.empty()) {
            CHECK(rx.erase(ref.begin()->first));
            ref.erase(ref.begin());
        }
        CHECK(rx.size() == 0 && rx.n_nodes() == 0);
    }
}

int main() {
    test_shapes();
    test_random();
    std::printf("test-prefix-radix: PASS\n");
    return 0;
}
