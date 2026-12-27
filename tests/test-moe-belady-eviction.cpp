// Lookahead (Belady) victim ordering for the MoE expert caches, CPU only:
//   1. environment config parsing and clamping
//   2. next-use table: min distance, aging, expiry, verify windows, exact future routes
//   3. ClassLRU and ARC victim order, with busy / selected / keep / eviction floor slots
//   4. synthetic trace: fewer misses with exact future routes than without hints
//   5. RAM tier victim order (POSIX only)
#include "llama-moe-cache-lru.h"
#include "llama-moe-lookahead-belady.h"
#include "llama-moe-ram-tier.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static void test_config() {
    CHECK(!llama_moe_belady_config::parse(nullptr).enabled);
    CHECK(llama_moe_belady_config::parse(nullptr).horizon == 8);
    CHECK(llama_moe_belady_config::parse("1").enabled);
    CHECK(!llama_moe_belady_config::parse("0").enabled);
    for (const char * bad : { "", "yes", "1x", "x1", " " }) {
        CHECK(!llama_moe_belady_config::parse(bad).enabled);
        CHECK(llama_moe_belady_config::parse("1", bad).horizon == 8);
    }
    CHECK(llama_moe_belady_config::parse("1", "0").horizon == 1);
    CHECK(llama_moe_belady_config::parse("1", "-5").horizon == 1);
    CHECK(llama_moe_belady_config::parse("1", "1").horizon == 1);
    CHECK(llama_moe_belady_config::parse("1", "254").horizon == 254);
    CHECK(llama_moe_belady_config::parse("1", "999").horizon == 254);
    CHECK(llama_moe_belady_config::parse("1", "99999999999999999999").horizon == 8);
}

static void test_table() {
    constexpr uint8_t U = LLAMA_MOE_BELADY_DIST_UNKNOWN;
    llama_moe_belady_table off;
    off.init(2, 8, false);
    off.set_min_distance(0, 1, 1);
    CHECK(!off.active && off.distance(0, 1) == U && off.hint_updates == 0);

    llama_moe_belady_table t;
    t.init(2, 8, true, 6);
    CHECK(t.distance(0, 0) == U && t.distance(-1, 0) == U && t.distance(2, 0) == U && t.distance(0, 8) == U);
    CHECK(t.distance_by_key(-1) == U && t.distance_by_key(16) == U);
    t.set_min_distance(1, 3, 4);
    CHECK(t.distance(1, 3) == 4 && t.distance_by_key(1 * 8 + 3) == 4 && t.distance(0, 3) == U);
    t.set_min_distance(1, 3, 5);
    CHECK(t.distance(1, 3) == 4);
    t.set_min_distance(1, 3, 2);
    CHECK(t.distance(1, 3) == 2);
    t.set_min_distance(1, 4, 200);
    t.set_min_distance(1, 5, 0);
    CHECK(t.distance(1, 4) == 6 && t.distance(1, 5) == 1);
    t.advance_layer(0);
    CHECK(t.distance(1, 3) == 2);
    t.advance_layer(1);
    CHECK(t.distance(1, 3) == 1 && t.distance(1, 4) == 5 && t.distance(1, 5) == U);
    t.advance_layer(1, 3);
    CHECK(t.distance(1, 3) == U && t.distance(1, 4) == 2);
    t.clear_layer(1);
    CHECK(t.distance(1, 4) == U);

    // tokens: {0,1} {2,1} {3,-1} {4,99}
    const int32_t ids[] = { 0, 1, 2, 1, 3, -1, 4, 99 };
    t.record_verify_window(0, ids, 4, 2, false);
    CHECK(t.distance(0, 1) == 1);
    CHECK(t.distance(0, 0) == 1 && t.distance(0, 2) == 1 && t.distance(0, 3) == 2 && t.distance(0, 4) == 3);
    CHECK(t.distance(0, 5) == U);
    t.clear();
    t.record_verify_window(0, ids, 1, 2, false);
    CHECK(t.distance(0, 0) == U);
    t.record_verify_window(0, ids, 1, 2, true);
    CHECK(t.distance(0, 0) == 1 && t.distance(0, 1) == 1 && t.distance(0, 2) == U);
    t.clear();
    t.record_verify_window(0, ids, 4, 2, true);
    CHECK(t.distance(0, 4) == 1 && t.distance(0, 3) == 1);

    t.clear();
    const int32_t s0[] = { 1, 2 };
    const int32_t s1[] = { 2, 3 };
    std::vector<const int32_t *> steps  = { s0, s1, nullptr, s1, s1, s1, s1, s0 };
    std::vector<int32_t>         counts = { 2,  2,  0,       0,  0,  0,  0,  2 };
    const int32_t s8[] = { 7 };
    steps.push_back(s8);
    counts.push_back(1);
    t.record_exact_future_routes(0, steps.data(), counts.data(), (int32_t) steps.size());
    CHECK(t.distance(0, 1) == 1 && t.distance(0, 2) == 1 && t.distance(0, 3) == 2);
    CHECK(t.distance(0, 7) == 6 && t.distance(0, 0) == U);
}

struct cache {
    moe_cache_lru lru;
    llama_moe_belady_table table;
    std::vector<int32_t> map;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t misses = 0;

    cache(int32_t n_expert, int32_t n_slots, bool arc, bool hints) {
        lru.init(1, n_expert, n_slots);
        map.assign(n_expert, lru.empty);
        lru.slot_map[0] = map.data();
        lru.set_arc(arc);
        if (hints) {
            table.init(1, n_expert, true);
            lru.belady = &table;
        }
    }

    void step(const std::vector<int32_t> & ids, int32_t n_tokens) {
        size_t n_hit = 0;
        lru.clock[0]++;
        CHECK(lru.plan(0, ids.data(), ids.size(), n_tokens, (int32_t) ids.size() / n_tokens, 0,
                       [](size_t) { return size_t(0); }, fills, cpu, n_hit));
        misses += fills.size();
        CHECK(lru.verify_invariants());
        for (int32_t e : ids) {
            CHECK(lru.resident(0, e));
        }
    }
};

static int32_t evicted_expert(cache & c, const std::vector<uint8_t> & before) {
    for (size_t e = 0; e < before.size(); ++e) {
        if (before[e] && !c.lru.resident(0, (int32_t) e)) {
            return (int32_t) e;
        }
    }
    return -1;
}

static void test_victim_order(bool arc) {
    cache c(16, 4, arc, true);
    for (int32_t e = 0; e < 4; ++e) {
        c.step({ e }, 1);
    }
    // expert 0 is the baseline victim; 1 is never predicted
    c.table.set_min_distance(0, 0, 1);
    c.table.set_min_distance(0, 2, 6);
    c.table.set_min_distance(0, 3, 1);
    auto resident = [&]() {
        std::vector<uint8_t> r(16);
        for (int32_t e = 0; e < 16; ++e) {
            r[e] = c.lru.resident(0, e) ? 1 : 0;
        }
        return r;
    };
    auto before = resident();
    c.step({ 4 }, 1);
    CHECK(evicted_expert(c, before) == 1); // unknown before any predicted
    CHECK(c.lru.belady_evicts == 1);
    c.table.set_min_distance(0, 4, 1);
    before = resident();
    c.step({ 5 }, 1);
    CHECK(evicted_expert(c, before) == 2); // d=6 before d=1

    // busy, selected and keep slots are never victims, whatever their distance
    c.table.clear();
    for (int32_t e : { 0, 3, 4 }) {
        c.table.set_min_distance(0, e, 1);
    }
    c.lru.seen_gen++; // nothing selected
    auto slot_of = [&](int32_t e) { return c.map[e]; };
    auto keep5 = [&](int32_t s) { return s == slot_of(5); }; // 5 is unknown, the furthest
    CHECK(c.lru.victim_keep(0, keep5) != slot_of(5) && c.lru.victim_keep(0, keep5) >= 0);
    c.lru.busy.assign(4, 0);
    c.lru.busy_gen = 1;
    c.lru.busy[slot_of(5)] = 1;
    CHECK(c.lru.victim_keep(0, [](int32_t) { return false; }) != slot_of(5));
    c.lru.busy_gen = 0;
    CHECK(c.lru.victim_keep(0, [](int32_t) { return false; }) == slot_of(5));
    CHECK(c.lru.victim_keep(0, [](int32_t) { return true; }) == -1);
    c.lru.seen[5] = c.lru.seen_gen;
    CHECK(c.lru.victim_keep(0, [](int32_t) { return false; }) != slot_of(5));
    // a selected expert stays: ask for 5 again together with a miss
    c.step({ 5, 6 }, 1);
    CHECK(c.lru.resident(0, 5) && c.lru.resident(0, 6));

    // eviction floor: the ranked expert survives although it is never predicted
    cache f(16, 4, arc, true);
    f.lru.prior_rank.assign(16, 0);
    f.lru.prior_rank[0] = 1;
    f.lru.prior_limit = 1;
    f.lru.prior_class = 1;
    for (int32_t e = 0; e < 4; ++e) {
        f.step({ e }, 1);
    }
    for (int32_t e = 4; e < 16; ++e) {
        f.table.clear();
        for (int32_t k = 1; k < 16; ++k) {
            f.table.set_min_distance(0, k, 1);
        }
        f.step({ e }, 1);
        CHECK(f.lru.resident(0, 0));
    }
    // only floor slots left: the baseline choice still works
    CHECK(f.lru.victim_keep(0, [&](int32_t s) { return s != f.map[0]; }) == f.map[0]);
}

// Zipfian decode steps, looped two-cycle stretches and verify windows over 64 experts and 16 slots.
// Only routes of later steps are turned into hints, never those of the step being planned.
static std::vector<std::vector<int32_t>> make_trace(std::vector<int32_t> & n_tokens) {
    std::mt19937 rng(20240);
    std::vector<double> w(64);
    for (int i = 0; i < 64; ++i) {
        w[i] = 1.0 / (i + 1);
    }
    std::vector<std::vector<int32_t>> trace;
    auto pick = [&](std::vector<int32_t> & row) {
        const size_t want = row.size() + 4;
        while (row.size() < want) {
            // std::discrete_distribution differs between standard libraries, sample by hand
            double total = 0.0;
            for (double v : w) {
                total += v;
            }
            double r = total * (rng() / 4294967296.0);
            int32_t e = 0;
            while (e < 63 && r >= w[e]) {
                r -= w[e++];
            }
            bool dup = false;
            for (size_t i = want - 4; i < row.size(); ++i) {
                dup = dup || row[i] == e;
            }
            if (!dup) {
                row.push_back(e);
            }
        }
    };
    while (trace.size() < 2000) {
        const uint32_t kind = rng() % 10;
        if (kind < 6) {
            std::vector<int32_t> row;
            pick(row);
            trace.push_back(row);
            n_tokens.push_back(1);
        } else if (kind < 8) {
            std::vector<std::vector<int32_t>> cycle(3);
            for (auto & row : cycle) {
                pick(row);
            }
            for (int c = 0; c < 2; ++c) {
                for (auto & row : cycle) {
                    trace.push_back(row);
                    n_tokens.push_back(1);
                }
            }
        } else {
            std::vector<int32_t> win;
            for (int t = 0; t < 3; ++t) {
                pick(win);
            }
            trace.push_back(win);
            n_tokens.push_back(3);
        }
    }
    return trace;
}

static void test_trace(bool arc) {
    std::vector<int32_t> n_tokens;
    const auto trace = make_trace(n_tokens);
    cache base(64, 16, arc, false);
    cache hint(64, 16, arc, true);
    size_t n_routes = 0;
    for (size_t i = 0; i < trace.size(); ++i) {
        std::vector<const int32_t *> steps;
        std::vector<int32_t> counts;
        for (size_t j = i + 1; j < trace.size() && steps.size() < 8; ++j) {
            steps.push_back(trace[j].data());
            counts.push_back((int32_t) trace[j].size());
        }
        hint.table.clear();
        hint.table.record_exact_future_routes(0, steps.data(), counts.data(), (int32_t) steps.size());
        base.step(trace[i], n_tokens[i]);
        hint.step(trace[i], n_tokens[i]);
        n_routes += trace[i].size();
    }
    printf("%-8s routes %zu: baseline misses %zu (%.1f%% hit), lookahead misses %zu (%.1f%% hit), changed victims %llu\n",
           arc ? "ARC" : "ClassLRU", n_routes, base.misses, 100.0 - 100.0 * base.misses / n_routes,
           hint.misses, 100.0 - 100.0 * hint.misses / n_routes, (unsigned long long) hint.lru.belady_evicts);
    CHECK(hint.misses < base.misses);
}

#ifndef _WIN32
static void test_ram_tier() {
    const size_t stride = 64 * 1024;
    const int n_expert = 8;
    char name[] = "/tmp/test-moe-belady-XXXXXX";
    const int wfd = mkstemp(name);
    CHECK(wfd >= 0);
    std::vector<char> bytes(stride * n_expert, 1);
    CHECK(write(wfd, bytes.data(), bytes.size()) == (ssize_t) bytes.size());
    close(wfd);
    const int fd = open(name, O_RDONLY);
    char * map = (char *) mmap(nullptr, bytes.size(), PROT_READ, MAP_SHARED, fd, 0);
    CHECK(fd >= 0 && map != MAP_FAILED);
    {
        llama_moe_ram_tier tier(4 * stride, 2);
        CHECK(tier.add(map, fd, 0, stride, n_expert, 0, &tier));
        CHECK(tier.finalize(false));
        CHECK(tier.total_pool_slots() == 4);
        llama_moe_belady_table table;
        table.init(3, n_expert, true);
        tier.set_belady_table(&table, { { map, 2 } });
        auto use = [&](int e) {
            tier.epoch();
            CHECK(tier.ensure(map + e * stride, stride) != nullptr);
        };
        for (int e = 0; e < 4; ++e) {
            use(e);
        }
        table.set_min_distance(2, 0, 1);
        table.set_min_distance(2, 1, 1);
        table.set_min_distance(2, 2, 6);
        table.set_min_distance(2, 3, 1);
        use(4);
        CHECK(!tier.resident(map, 2));
        CHECK(tier.resident(map, 0) && tier.resident(map, 1) && tier.resident(map, 3));
        CHECK(tier.stats().belady_evictions == 1);
        tier.set_belady_table(nullptr);
        use(5);
        CHECK(tier.stats().evictions == 2 && tier.stats().belady_evictions == 1);
        tier.remove(&tier);
    }
    munmap(map, bytes.size());
    close(fd);
    unlink(name);
}
#endif

int main() {
    test_config();
    test_table();
    for (bool arc : { false, true }) {
        test_victim_order(arc);
        test_trace(arc);
    }
#ifndef _WIN32
    test_ram_tier();
#endif
    printf("%s (%d failures)\n", n_fail == 0 ? "OK" : "FAILED", n_fail);
    return n_fail == 0 ? 0 : 1;
}
