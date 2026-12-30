// The rule for a control vector inside the thinking block, checked against a slow second implementation on random token lists

#undef NDEBUG
#include "think-steer.h"

#include <cassert>
#include <cstdio>
#include <random>

using tokens = std::vector<llama_token>;
using ranges = std::vector<std::pair<int32_t, int32_t>>;

static bool ends_with(const tokens & t, size_t first, size_t n, const std::vector<tokens> & tags) {
    for (const auto & tag : tags) {
        if (n >= first + tag.size() && std::equal(tag.begin(), tag.end(), t.begin() + (n - tag.size()))) { return true; }
    }
    return false;
}

// from the beginning for every row
static bool steered_slow(const common_think_steer_params & p, const tokens & t, size_t row) {
    bool think = false;
    size_t first = 0; // behind the last tag
    for (size_t n = 1; n <= row + 1; ++n) {
        if (ends_with(t, first, n, think ? p.end : p.start)) {
            think = !think;
            first = n;
        }
    }
    const int64_t n_think = (int64_t) row + 1 - (int64_t) first;
    return think && n_think > p.n_start && (p.n_deadline < 0 || n_think <= p.n_deadline);
}

int main() {
    common_think_steer_params p;
    assert(!p.valid());
    p.start = {{ 1 }};
    p.end   = {{ 2 }};
    assert(p.valid());

    // token:                                        0  1  2  3  4  5  6  7  8  9
    const tokens t =                               { 9, 1, 5, 5, 5, 5, 2, 5, 1, 5 };
    assert((common_think_steer::ranges(p, t) == ranges{{ 2, 6 }, { 9, 10 }}));
    p.n_start = 2;
    assert((common_think_steer::ranges(p, t) == ranges{{ 4, 6 }}));
    p.n_deadline = 3;
    assert((common_think_steer::ranges(p, t) == ranges{{ 4, 5 }}));
    p.n_start = 4;
    assert(!p.valid()); // a deadline before the start
    p.n_deadline = -1;
    assert(p.valid() && common_think_steer::ranges(p, t).empty());

    p.n_start = 0;
    common_think_steer s(p);
    s.accept(1);
    assert(s.in_think() && !s.steered());
    s.accept(5);
    assert(s.steered());
    s.accept(2);
    assert(!s.in_think() && !s.steered());

    std::mt19937 rng(1);
    int n_steered = 0;
    for (int it = 0; it < 3000; ++it) {
        common_think_steer_params q;
        const auto tag = [&] { tokens r(1 + rng() % 3); for (auto & x : r) { x = 1 + rng() % 3; } return r; };
        for (int i = 1 + rng() % 2; i > 0; --i) { q.start.push_back(tag()); }
        for (int i = 1 + rng() % 2; i > 0; --i) { q.end.push_back(tag()); }
        q.n_start    = rng() % 4;
        q.n_deadline = rng() % 2 ? -1 : q.n_start + 1 + (int32_t) (rng() % 6);
        assert(q.valid());

        tokens list(1 + rng() % 60);
        for (auto & x : list) { x = rng() % 20 == 0 ? LLAMA_TOKEN_NULL : (llama_token) (1 + rng() % 4); }

        const ranges r = common_think_steer::ranges(q, list);
        common_think_steer one(q);
        for (size_t i = 0; i < list.size(); ++i) {
            one.accept(list[i]);
            const bool want = steered_slow(q, list, i);
            bool in = false;
            for (const auto & x : r) { in = in || ((int32_t) i >= x.first && (int32_t) i < x.second); }
            assert(one.steered() == want && in == want);
            n_steered += want;
        }
    }
    assert(n_steered > 1000);
    printf("OK, %d steered rows\n", n_steered);
    return 0;
}
