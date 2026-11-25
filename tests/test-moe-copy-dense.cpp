// fork (GS12): pure checks of the dense penalty table for expert copy coalescing (no model, no GPU)
//   env parsing, the run planner against a brute-force reference, and byte equality of the copied experts: a simulated
//   destination filled by the split copies (table off) and by the dense copies must agree on every used expert and on the
//   512 B after each run, and the dense plan may only add bytes of unused experts.
#include "../src/llama-moe-copy-dense.h"

#include <algorithm>
#include <cstdio>
#include <random>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static void test_parse() {
    llama_moe_copy_dense_table t = llama_moe_copy_dense_parse(nullptr, nullptr);
    CHECK(!t.on && t.gap_bytes[0] == (size_t) 128 << 10 && t.gap_bytes[1] == (size_t) 192 << 10);
    t = llama_moe_copy_dense_parse("0", "64");
    CHECK(!t.on);
    t = llama_moe_copy_dense_parse("1", nullptr);
    CHECK(t.on && t.gap_bytes[0] == (size_t) 128 << 10);
    t = llama_moe_copy_dense_parse("1", "64");
    CHECK(t.on && t.gap_bytes[0] == (size_t) 64 << 10 && t.gap_bytes[1] == (size_t) 64 << 10);
    t = llama_moe_copy_dense_parse("1", "0,4096");
    CHECK(t.gap_bytes[0] == 0 && t.gap_bytes[1] == (size_t) 4096 << 10);
    t = llama_moe_copy_dense_parse("1", "x");
    CHECK(t.gap_bytes[0] == (size_t) 128 << 10 && t.gap_bytes[1] == (size_t) 192 << 10);
    t = llama_moe_copy_dense_parse("1", "-5,7");
    CHECK(t.gap_bytes[0] == (size_t) 128 << 10 && t.gap_bytes[1] == (size_t) 7 << 10);
    t = llama_moe_copy_dense_parse("1", "9,");
    CHECK(t.gap_bytes[0] == (size_t) 9 << 10 && t.gap_bytes[1] == (size_t) 192 << 10);
}

struct copy_op { size_t offs, len; };

// the copies sched_copy_experts issues without a MoE cache: one per run, plus the 512 B pad inside the same call
static std::vector<copy_op> plan(const std::vector<bool> & used, size_t expert_size, size_t max_gap, int64_t * gaps, int64_t * gap_experts) {
    const int64_t n_expert = (int64_t) used.size();
    std::vector<copy_op> ops;
    for (int64_t first = 0; first < n_expert; ) {
        if (!used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && used[last + 1]) {
            last++;
        }
        if (max_gap > 0) {
            const llama_moe_copy_dense_run r = llama_moe_copy_dense_extend(used, n_expert, first, expert_size, max_gap);
            CHECK(r.last >= last && r.last < n_expert && used[r.last]);
            last = r.last;
            *gaps        += r.n_gaps;
            *gap_experts += r.gap_experts;
        }
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        ops.push_back({ first*expert_size, (last + 1 - first)*expert_size + padding });
        first = last + 1;
    }
    return ops;
}

static void test_fixed() {
    //                          0  1  2  3  4  5  6  7  8  9
    const std::vector<bool> u = { 1, 1, 0, 1, 0, 0, 1, 0, 0, 0 };
    const size_t es = 1000;
    llama_moe_copy_dense_run r = llama_moe_copy_dense_extend(u, 10, 0, es, 0);
    CHECK(r.last == 1 && r.n_gaps == 0 && r.gap_experts == 0);
    r = llama_moe_copy_dense_extend(u, 10, 0, es, 999);   // less than one expert: nothing bridged
    CHECK(r.last == 1 && r.n_gaps == 0);
    r = llama_moe_copy_dense_extend(u, 10, 0, es, 1000);  // one-expert gaps only
    CHECK(r.last == 3 && r.n_gaps == 1 && r.gap_experts == 1);
    r = llama_moe_copy_dense_extend(u, 10, 0, es, 2000);  // and the two-expert gap; the trailing gap is never taken
    CHECK(r.last == 6 && r.n_gaps == 2 && r.gap_experts == 3);
    r = llama_moe_copy_dense_extend(u, 10, 6, es, 1 << 30);
    CHECK(r.last == 6 && r.n_gaps == 0);
    r = llama_moe_copy_dense_extend(u, 10, 3, es, 2000);
    CHECK(r.last == 6 && r.n_gaps == 1 && r.gap_experts == 2);
    r = llama_moe_copy_dense_extend(u, 10, 0, 0, 2000);   // degenerate size: plain run
    CHECK(r.last == 1 && r.n_gaps == 0);
}

static void test_random() {
    std::mt19937 rng(12);
    for (int it = 0; it < 4000; ++it) {
        const int64_t n_expert = 1 + rng() % 96;
        const size_t  es       = 600 + rng() % 3000;   // also sizes where the 512 B pad is most of an expert
        const int     dens     = 1 + rng() % 9;
        std::vector<bool> used(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            used[e] = (int) (rng() % 10) < dens;
        }
        const size_t max_gap = (rng() % 5)*es + rng() % es;
        std::vector<unsigned char> src(n_expert*es + 512);
        for (auto & c : src) { c = (unsigned char) (1 + rng() % 255); } // never 0: an unwritten destination byte stays 0

        int64_t g0 = 0, e0 = 0, g1 = 0, e1 = 0;
        const std::vector<copy_op> split = plan(used, es, 0, &g0, &e0);
        const std::vector<copy_op> dense = plan(used, es, max_gap, &g1, &e1);
        CHECK(g0 == 0 && e0 == 0);
        CHECK(dense.size() + (size_t) g1 == split.size()); // one copy saved per bridged gap

        std::vector<unsigned char> a(src.size(), 0), b(src.size(), 0);

        for (const auto & o : split) { CHECK(o.offs + o.len <= src.size()); std::copy_n(src.begin() + o.offs, o.len, a.begin() + o.offs); }
        for (const auto & o : dense) { CHECK(o.offs + o.len <= src.size()); std::copy_n(src.begin() + o.offs, o.len, b.begin() + o.offs); }
        // everything the split plan wrote, the dense plan wrote with the same bytes
        bool same = true, extra_ok = true;
        size_t extra = 0;
        for (size_t i = 0; i < src.size(); ++i) {
            if (a[i] != 0) {
                same = same && a[i] == b[i];
            } else if (b[i] != 0) {
                const int64_t e = (int64_t) (i/es);
                extra_ok = extra_ok && e < n_expert && !used[e]; // only bytes of unused experts are added
                extra++;
            }
        }
        CHECK(same);
        CHECK(extra_ok);
        // the added bytes are the gaps, less the pads the split plan already sent into them
        CHECK(extra <= (size_t) e1*es);
        // no bridged gap is over the table entry: brute-force the gaps inside each dense run
        for (const auto & o : dense) {
            const int64_t first = (int64_t) (o.offs/es);
            const int64_t last  = first + (int64_t) (o.len/es) - 1;
            CHECK(used[first] && used[last]);
            int64_t run_gap = 0;
            for (int64_t e = first; e <= last; ++e) {
                run_gap = used[e] ? 0 : run_gap + 1;
                CHECK((size_t) run_gap*es <= max_gap);
            }
            // and the gap after the run was not bridgeable (or there is no used expert after it)
            int64_t next = last + 1;
            while (next < n_expert && !used[next]) { next++; }
            CHECK(next >= n_expert || (size_t) (next - last - 1)*es > max_gap);
        }
    }
}

// cached-gap run planner against an LRU-like slot map: every expert of the run is placed exactly once (upload or device
// copy), device copies are contiguous slot stretches, every re-uploaded stretch is followed by an uploaded expert, and the
// experts re-uploaded into one pending upload never exceed the row (the review case: scattered single cached experts).
static void test_cached_run() {
    std::mt19937 rng(7);
    const size_t es = 1000;
    for (int it = 0; it < 4000; ++it) {
        const int64_t n_e = 1 + rng() % 24, first = rng() % n_e, last = first + rng() % (n_e - first);
        std::vector<int32_t> slot(n_e, -1);
        int32_t s_next = 0;
        for (int64_t e = 0; e < n_e; ++e) {
            if (rng() % 2) { slot[e] = (rng() % 3 == 0) ? s_next + 5 : s_next; s_next = slot[e] + 1; } // some slots not adjacent
        }
        auto peek = [&](int64_t e) -> int64_t {
            if (slot[e] < 0) { return 0; }
            int64_t n = 1;
            while (e + n <= last && slot[e + n] >= 0 && slot[e + n] == slot[e] + n) { n++; }
            return n;
        };
        const size_t row = (size_t) (rng() % 4) * es;
        std::vector<int> how(n_e, 0); // 1 device, 2 upload, 3 tail
        std::vector<std::pair<int64_t, int64_t>> ups;
        int64_t n_reup = 0;
        const int64_t tail = llama_moe_copy_dense_cached_run(first, last, es, row, peek,
            [&](int64_t e, int64_t) { const int64_t n = peek(e); for (int64_t k = 0; k < n; ++k) { how[e + k] += 1; } return n; },
            [&](int64_t f, int64_t t) { CHECK(t > f); ups.push_back({f, t}); for (int64_t k = f; k < t; ++k) { how[k] += 2; } }, &n_reup);
        for (int64_t k = tail; k <= last; ++k) { how[k] += 3; }
        int64_t n_up_cached = 0;
        for (int64_t k = first; k <= last; ++k) {
            CHECK(how[k] == 1 || how[k] == 2 || how[k] == 3);
            if (how[k] != 1 && slot[k] >= 0) { n_up_cached++; }
        }
        CHECK(n_up_cached == n_reup);
        // every host range (each upload and the tail): ends on an uncached expert when it holds a cached one, and the
        // cached experts in it fit the row
        ups.push_back({tail, last + 1});
        for (const auto & u : ups) {
            int64_t c = 0;
            for (int64_t k = u.first; k < u.second; ++k) { c += slot[k] >= 0; }
            CHECK((size_t) c * es <= row);
            if (c > 0) { CHECK(slot[u.second - 1] < 0); }
        }
        if (row == 0) { CHECK(n_reup == 0); }
    }
    // the review case: 1 uncached expert, then 6 cached experts in scattered slots, row of 2 experts: no cached
    // expert is followed by an uncached one, so all 6 go by device copy and none is re-uploaded
    {
        std::vector<int32_t> slot = { -1, 10, 3, 20, 7, 30, 1, -1 };
        int64_t n_reup = 0, n_dev = 0;
        llama_moe_copy_dense_cached_run(0, 7, es, 2 * es, [&](int64_t e) -> int64_t { return slot[e] < 0 ? 0 : 1; },
            [&](int64_t, int64_t) { n_dev++; return (int64_t) 1; }, [&](int64_t, int64_t) {}, &n_reup);
        CHECK(n_reup == 0 && n_dev == 6);
    }
    // alternating: single cached experts between uncached ones, row of 2 experts: the first 2 go with the pending upload,
    // the 3rd is device-copied (row spent), which ends that upload; the 4th starts a new pending upload and goes with it
    {
        std::vector<int32_t> slot = { -1, 10, -1, 3, -1, 20, -1, 7, -1 };
        int64_t n_reup = 0, n_dev = 0, n_up = 0;
        const int64_t tail = llama_moe_copy_dense_cached_run(0, 8, es, 2 * es, [&](int64_t e) -> int64_t { return slot[e] < 0 ? 0 : 1; },
            [&](int64_t, int64_t) { n_dev++; return (int64_t) 1; }, [&](int64_t, int64_t) { n_up++; }, &n_reup);
        CHECK(n_reup == 3 && n_dev == 1 && n_up == 1 && tail == 6);
    }
}

// cached-gap row (third KIB value) and the calibration math (W-SPEC-c)
static void test_cached_cal() {
    llama_moe_copy_dense_table t = llama_moe_copy_dense_parse("1", nullptr);
    CHECK(!t.cached && !t.cal && t.gap_bytes[2] == (size_t) 128 << 10);
    t = llama_moe_copy_dense_parse("1", "64,96,32");
    CHECK(t.gap_bytes[0] == (size_t) 64 << 10 && t.gap_bytes[1] == (size_t) 96 << 10 && t.gap_bytes[2] == (size_t) 32 << 10);
    t = llama_moe_copy_dense_parse("1", "64");
    CHECK(t.gap_bytes[2] == (size_t) 128 << 10); // one value sets the two host rows only
    t = llama_moe_copy_dense_parse("1", "64,96,-1");
    CHECK(t.gap_bytes[2] == (size_t) 128 << 10);

    // 8 us per call, 4 MiB - 4 KiB in 200 us more: ~20.9 GB/s -> ~163 KiB per call time
    const size_t b = llama_moe_copy_dense_cal_bytes(8.0, 208.0, 4096, (size_t) 4 << 20);
    CHECK(b > ((size_t) 160 << 10) && b < ((size_t) 166 << 10));
    CHECK(llama_moe_copy_dense_cal_bytes(0.0, 100.0, 4096, 1 << 20) == 0);
    CHECK(llama_moe_copy_dense_cal_bytes(10.0, 10.0, 4096, 1 << 20) == 0);
    CHECK(llama_moe_copy_dense_cal_bytes(10.0, 20.0, 4096, 4096) == 0);
    CHECK(llama_moe_copy_dense_cal_bytes(1000.0, 1001.0, 4096, (size_t) 1 << 30) == (size_t) 4 << 20); // capped

    test_cached_run();
}

int main() {
    test_parse();
    test_cached_cal();
    test_fixed();
    test_random();
    if (n_fail) {
        fprintf(stderr, "test-moe-copy-dense: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-moe-copy-dense: OK\n");
    return 0;
}
