// llama_kv_cells::seq_n_cells(seq, p_min) counts the cells of a sequence at a position >= p_min through
// llama_set_count_from() (src/llama-kv-cells.h). Pure check, no model, no GPU:
//   test_steps   the count walks the shorter side: a sliding-window cache past its window has the whole window above
//                p_min and only a few cells below it, so std::distance(lower_bound(p_min), end) walked the window
//   test_random  the count equals std::distance(lower_bound(p_min), end) on random sets and bounds
//   test_cells   seq_n_cells() on llama_kv_cells equals the std::distance count, for several sequences and a window ring
#include "../src/llama-kv-cells.h"

#include <cstddef>
#include <cstdio>
#include <iterator>
#include <random>
#include <set>
#include <utility>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

// a std::set whose iterators count their steps
static size_t n_steps = 0;

struct counted_set {
    using inner_t = std::set<std::pair<llama_pos, uint32_t>>;
    inner_t s;

    struct const_iterator {
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type        = inner_t::value_type;
        using difference_type   = std::ptrdiff_t;
        using pointer           = const value_type *;
        using reference         = const value_type &;

        inner_t::const_iterator it;
        reference operator*() const { return *it; }
        const_iterator & operator++() { ++it; ++n_steps; return *this; }
        const_iterator & operator--() { --it; ++n_steps; return *this; }
        bool operator==(const const_iterator & o) const { return it == o.it; }
        bool operator!=(const const_iterator & o) const { return it != o.it; }
    };

    const_iterator begin() const { return { s.begin() }; }
    const_iterator end()   const { return { s.end() }; }
    size_t         size()  const { return s.size(); }
    const_iterator lower_bound(const std::pair<llama_pos, uint32_t> & k) const { return { s.lower_bound(k) }; }
};

// a window ring past its window: n_sink sinks at positions 0.., then the last n_win positions before pos
static counted_set ring(uint32_t n_sink, uint32_t n_win, llama_pos pos) {
    counted_set cs;
    uint32_t cell = 0;
    for (uint32_t i = 0; i < n_sink; ++i) {
        cs.s.insert({ (llama_pos) i, cell++ });
    }
    for (llama_pos p = pos - (llama_pos) n_win; p < pos; ++p) {
        cs.s.insert({ p, cell++ });
    }
    return cs;
}

static void test_steps() {
    // an MTP drafter's ring with a 249856-token window at 300K: 4 sinks, p_min = pos - n_swa + 1
    const uint32_t  n_win = 249856;
    const llama_pos pos   = 300000;
    const counted_set cs  = ring(4, n_win, pos);
    {
        const llama_pos p_min = pos - (llama_pos) n_win + 1;
        n_steps = 0;
        const size_t n = llama_set_count_from(cs, cs.lower_bound({ p_min, 0 }));
        CHECK(n == n_win - 1);
        // 5 cells below p_min (4 sinks + the window's oldest position): both ends walk 5 steps each
        CHECK(n_steps <= 2*(5 + 1));
    }
    {
        // the other way round: p_min near the end, a few cells above it
        const llama_pos p_min = pos - 3;
        n_steps = 0;
        const size_t n = llama_set_count_from(cs, cs.lower_bound({ p_min, 0 }));
        CHECK(n == 3);
        CHECK(n_steps <= 2*(3 + 1));
    }
    {
        // p_min below every position (all cells), above every position (none), empty set
        n_steps = 0;
        CHECK(llama_set_count_from(cs, cs.lower_bound({ -1, 0 })) == cs.size());
        CHECK(llama_set_count_from(cs, cs.lower_bound({ pos, 0 })) == 0);
        CHECK(n_steps <= 2);
        const counted_set empty;
        CHECK(llama_set_count_from(empty, empty.lower_bound({ 0, 0 })) == 0);
    }
}

static void test_random() {
    std::mt19937 rng(42);
    for (int it = 0; it < 20000; ++it) {
        std::set<std::pair<llama_pos, uint32_t>> s;
        const int n   = (int) (rng() % 200);
        const int max = 1 + (int) (rng() % 400);
        for (int i = 0; i < n; ++i) {
            s.insert({ (llama_pos) (rng() % max), (uint32_t) (rng() % 4) });
        }
        const llama_pos p_min = (llama_pos) (rng() % (max + 20)) - 10;
        const auto      lb    = s.lower_bound({ p_min, 0 });
        const size_t    want  = (size_t) std::distance(lb, s.end());
        const size_t    got   = llama_set_count_from(s, lb);
        if (got != want) {
            fprintf(stderr, "random case %d: n %zu p_min %d: got %zu want %zu\n", it, s.size(), p_min, got, want);
        }
        CHECK(got == want);
    }
}

static void test_cells() {
    // three sequences share a pool; seq 0 is a window ring (sinks + the last n_win positions), 1 and 2 random
    const uint32_t  size  = 4096;
    const uint32_t  n_win = 1024;
    const llama_pos pos   = 3000;
    llama_kv_cells cells;
    cells.resize(size);
    uint32_t cell = 0;
    for (llama_pos p = 0; p < 4; ++p) {
        cells.pos_set(cell, p);
        cells.seq_add(cell++, 0);
    }
    for (llama_pos p = pos - (llama_pos) n_win; p < pos; ++p) {
        cells.pos_set(cell, p);
        cells.seq_add(cell++, 0);
    }
    std::mt19937 rng(7);
    for (; cell < size; ++cell) {
        if (rng() % 3 == 0) {
            continue; // leave some cells empty
        }
        cells.pos_set(cell, (llama_pos) (rng() % 5000));
        cells.seq_add(cell, 1 + (llama_seq_id) (rng() % 2));
        if (rng() % 4 == 0) {
            cells.seq_add(cell, 0); // a few cells shared with seq 0
        }
    }
    for (llama_seq_id seq = 0; seq < 3; ++seq) {
        const auto & sp = cells.seq_pos_get(seq);
        for (llama_pos p_min = -2; p_min <= 5002; p_min += 7) {
            const uint32_t want = (uint32_t) std::distance(sp.lower_bound({ p_min, 0 }), sp.end());
            CHECK(cells.seq_n_cells(seq, p_min) == want);
        }
        CHECK(cells.seq_n_cells(seq, pos - (llama_pos) n_win + 1) ==
              (uint32_t) std::distance(sp.lower_bound({ pos - (llama_pos) n_win + 1, 0 }), sp.end()));
    }
}

int main() {
    test_steps();
    test_random();
    test_cells();
    if (n_fail == 0) {
        printf("test-kv-cells-count: OK\n");
        return 0;
    }
    fprintf(stderr, "test-kv-cells-count: %d check(s) failed\n", n_fail);
    return 1;
}
