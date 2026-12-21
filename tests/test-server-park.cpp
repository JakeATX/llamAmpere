// [PARK] MEGAK3-PARK: the park pool's offset allocator (tools/server/server-park-arena.h).
// Random alloc/release against a byte map: spans never overlap, never leave the arena, release coalesces back to
// one free range, and the LRU make-room loop the server runs (evict oldest until the new state fits) always ends
// with the state placed when it is no larger than the pool.

#include "server-park-arena.h"

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

struct span { size_t off, n; };

static int test_basic() {
    server_park_arena a;
    a.reset(10 * server_park_arena::ALIGN + 123); // capacity rounds down to whole pages
    CHECK(a.capacity() == 10 * server_park_arena::ALIGN);
    size_t o1 = 0, o2 = 0, o3 = 0, o4 = 0;
    CHECK(a.alloc(1, o1) && o1 == 0);
    CHECK(a.alloc(server_park_arena::ALIGN + 1, o2) && o2 == server_park_arena::ALIGN);
    CHECK(a.alloc(7 * server_park_arena::ALIGN, o3) && o3 == 3 * server_park_arena::ALIGN);
    CHECK(a.used() == a.capacity());
    CHECK(!a.alloc(1, o4));
    a.release(o2, server_park_arena::ALIGN + 1);
    CHECK(a.largest_free() == 2 * server_park_arena::ALIGN);
    CHECK(!a.alloc(2 * server_park_arena::ALIGN + 1, o4));
    a.release(o1, 1);
    CHECK(a.n_free_ranges() == 1 && a.largest_free() == 3 * server_park_arena::ALIGN); // coalesced with the left
    a.release(o3, 7 * server_park_arena::ALIGN);
    CHECK(a.n_free_ranges() == 1 && a.used() == 0 && a.largest_free() == a.capacity());
    CHECK(!a.alloc(a.capacity() + 1, o4)); // over capacity: never fits
    CHECK(a.alloc(a.capacity(), o4) && o4 == 0);
    server_park_arena z;
    z.reset(0);
    CHECK(!z.alloc(1, o4));
    return 0;
}

static int test_random(uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t cap = 256 * server_park_arena::ALIGN;
    server_park_arena a;
    a.reset(cap);
    std::vector<int> owner(cap / server_park_arena::ALIGN, -1);
    std::deque<span> live; // front = least recently used
    int next_id = 0;
    std::vector<int> ids;
    for (int step = 0; step < 20000; ++step) {
        const bool do_alloc = live.empty() || (rng() % 100) < 55;
        if (do_alloc) {
            const size_t n = 1 + rng() % (cap / 3);
            size_t off = 0;
            // the server's make-room loop: evict the oldest until it fits
            while (!a.alloc(n, off)) {
                CHECK(!live.empty()); // n <= cap: an empty arena always fits it
                const span s = live.front();
                live.pop_front();
                for (size_t p = s.off / server_park_arena::ALIGN; p < (s.off + server_park_arena::round_up(s.n)) / server_park_arena::ALIGN; ++p) {
                    owner[p] = -1;
                }
                a.release(s.off, s.n);
            }
            CHECK(off % server_park_arena::ALIGN == 0);
            CHECK(off + n <= cap);
            const int id = next_id++;
            for (size_t p = off / server_park_arena::ALIGN; p < (off + server_park_arena::round_up(n)) / server_park_arena::ALIGN; ++p) {
                CHECK(owner[p] == -1); // no overlap
                owner[p] = id;
            }
            live.push_back({off, n});
        } else {
            const size_t i = rng() % live.size();
            const span s = live[i];
            live.erase(live.begin() + i);
            for (size_t p = s.off / server_park_arena::ALIGN; p < (s.off + server_park_arena::round_up(s.n)) / server_park_arena::ALIGN; ++p) {
                owner[p] = -1;
            }
            a.release(s.off, s.n);
        }
        size_t used = 0;
        for (const auto & s : live) {
            used += server_park_arena::round_up(s.n);
        }
        CHECK(a.used() == used);
    }
    while (!live.empty()) {
        a.release(live.front().off, live.front().n);
        live.pop_front();
    }
    CHECK(a.used() == 0 && a.n_free_ranges() == 1 && a.largest_free() == cap);
    return 0;
}

int main() {
    if (test_basic()) {
        return 1;
    }
    for (uint32_t seed = 1; seed <= 8; ++seed) {
        if (test_random(seed)) {
            fprintf(stderr, "seed %u\n", seed);
            return 1;
        }
    }
    printf("test-server-park: OK\n");
    return 0;
}
