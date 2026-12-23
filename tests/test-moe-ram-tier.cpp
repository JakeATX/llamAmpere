// fork (MOE-RAM-TIER, issue #196): CPU-only unit test for the bounded hot-expert RAM tier.
// Verifies:
//   1. Pure budget planner (auto zero-overhead when experts fit, auto engage when exceeding RAM, explicit cap, off).
//   2. Hard bounded RAM ceiling (allocated <= budget, resident <= allocated <= budget) across multiple size classes.
//   3. Bit-exact byte retrieval across unaligned O_DIRECT cold misses, hot hits, and streamed multi-expert reads.
//   4. 2-bit CLOCK eviction retaining frequently-used hot experts over cold ones.
//   5. Epoch protection and saturation bypass (never overflows budget even when one window > pool capacity).
//   6. Ranked (layer, expert) STRP warm-seeding without evictions.
//   7. Multi-thread safety under concurrent ensure / ensure_many / read / epoch stress.
//   8. [PIPE] ensure_many(ranges, ready): the same loads, slots and bytes as ensure_many(ranges), reported as they land.
#include "llama-moe-ram-tier.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static void test_budget_planner() {
    constexpr size_t GiB = 1ull << 30;
    constexpr size_t MiB = 1ull << 20;

    // 1. Explicitly off: never engages
    {
        llama_moe_ram_budget_input in;
        in.mode              = llama_moe_ram_mode::off;
        in.host_expert_bytes = 47 * GiB;
        in.available_bytes   = 32 * GiB;
        in.headroom_bytes    = 7 * GiB;
        const auto p = llama_moe_ram_tier_plan_budget(in);
        CHECK(!p.engage);
        CHECK(p.budget_bytes == 0);
    }

    // 2. Auto mode when all host experts already fit in usable RAM -> zero overhead (inactive)
    {
        llama_moe_ram_budget_input in;
        in.mode              = llama_moe_ram_mode::automatic;
        in.host_expert_bytes = 18 * GiB;
        in.available_bytes   = 80 * GiB;
        in.headroom_bytes    = 7 * GiB;
        const auto p = llama_moe_ram_tier_plan_budget(in);
        CHECK(!p.engage);
        CHECK(p.budget_bytes == 0);
    }

    // 3. Auto mode when host experts exceed usable RAM (Issue #196 scenario: 47 GiB experts on 34 GiB available)
    {
        llama_moe_ram_budget_input in;
        in.mode              = llama_moe_ram_mode::automatic;
        in.host_expert_bytes = 47 * GiB;
        in.available_bytes   = 34 * GiB;
        in.headroom_bytes    = 7 * GiB;
        in.reserve_bytes     = 2 * GiB;
        in.staging_bytes     = 64 * MiB;
        const auto p = llama_moe_ram_tier_plan_budget(in);
        CHECK(p.engage);
        CHECK(p.budget_bytes == 25 * GiB - 64 * MiB);
    }

    // 4. Auto mode when usable RAM is below minimum budget -> stays inactive
    {
        llama_moe_ram_budget_input in;
        in.mode              = llama_moe_ram_mode::automatic;
        in.host_expert_bytes = 47 * GiB;
        in.available_bytes   = 7 * GiB + 32 * MiB;
        in.headroom_bytes    = 7 * GiB;
        in.staging_bytes     = 64 * MiB;
        const auto p = llama_moe_ram_tier_plan_budget(in);
        CHECK(!p.engage);
        CHECK(p.budget_bytes == 0);
    }

    // 5. Explicit MiB cap: clamps to min(explicit, host_expert_bytes)
    {
        llama_moe_ram_budget_input in;
        in.mode              = llama_moe_ram_mode::explicit_mib;
        in.explicit_bytes    = 2048 * MiB;
        in.host_expert_bytes = 18 * GiB;
        in.available_bytes   = 80 * GiB;
        const auto p = llama_moe_ram_tier_plan_budget(in);
        CHECK(p.engage);
        CHECK(p.budget_bytes == 2048 * MiB);

        in.explicit_bytes = 32 * GiB;
        const auto p2 = llama_moe_ram_tier_plan_budget(in);
        CHECK(p2.engage);
        CHECK(p2.budget_bytes == 18 * GiB);
    }
}

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static size_t align_up_64(size_t n) { return (n + 63) & ~(size_t) 63; }
static size_t align_up_4k(size_t n) { return (n + 4095) & ~(size_t) 4095; }

int main() {
    test_budget_planner();

    const char * tmp = getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/test-moe-ram-tier-XXXXXX";
    std::vector<char> name(path.begin(), path.end());
    name.push_back('\0');
    const int wfd = mkstemp(name.data());
    if (wfd < 0) {
        perror("mkstemp");
        return 1;
    }

    // Build a synthetic model file with TWO heterogeneous expert tensors at unaligned offsets.
    const size_t head_a   = 777;
    const size_t stride_a = (1u << 20) + 4100; // ~1 MiB + odd bytes (size class 0)
    const int64_t n_exp   = 24;
    const size_t gap      = 1333;
    const size_t head_b   = head_a + stride_a * (size_t) n_exp + gap;
    const size_t stride_b = (512u << 10) + 777; // ~512 KiB + odd bytes (size class 1)
    const size_t tail     = 3000;
    const size_t size     = head_b + stride_b * (size_t) n_exp + tail;

    std::vector<char> bytes(size);
    std::mt19937_64 rng(1337);
    for (auto & c : bytes) {
        c = (char) rng();
    }
    if (write(wfd, bytes.data(), size) != (ssize_t) size) {
        perror("write");
        close(wfd);
        unlink(name.data());
        return 1;
    }
    fsync(wfd);
    close(wfd);

    const int fd = open(name.data(), O_RDONLY);
    CHECK(fd >= 0);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    char * map = (char *) mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED);

    const char * host_a = map + head_a;
    const char * host_b = map + head_b;
    auto file_a = [&](size_t o) { return bytes.data() + head_a + o; };
    auto file_b = [&](size_t o) { return bytes.data() + head_b + o; };

    // -------------------------------------------------------------------------
    // Test 1: Multi-size-class bounded pool, O_DIRECT cold misses & hot hits
    // -------------------------------------------------------------------------
    {
        const size_t budget = 10u << 20; // 10 MiB hard ceiling for ~36 MiB of experts
        llama_moe_ram_tier tier(budget, 4);
        CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier));
        CHECK(!tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier)); // duplicate refused
        CHECK(tier.add(host_b, fd, head_b, stride_b, n_exp, 0, &tier));
        CHECK(tier.finalize(false)); // CPU-only test: unpinned anonymous pools
        CHECK(tier.pool_count() == 2);

        const llama_moe_ram_stats st0 = tier.stats();
        CHECK(st0.allocated > 0);
        CHECK(st0.allocated <= budget);
        CHECK(st0.resident == 0);
        CHECK(tier.pin_ranges().size() == 2);
        CHECK(tier.ensure(map, 16) == nullptr);                         // before tensor A
        CHECK(tier.ensure(host_b + stride_b * n_exp, 1) == nullptr);    // after tensor B
        CHECK(tier.ensure(host_a, stride_a * 2) == nullptr);            // multi-expert ensure refused
        printf("O_DIRECT: %s (allocated %.2f / %.2f MiB, %zu slots across %zu pools)\n",
               st0.direct_files ? "yes" : "no (buffered + DONTNEED)",
               st0.allocated / 1048576.0, st0.budget / 1048576.0, st0.total_slots, st0.n_pools);

        std::uniform_int_distribution<int> pick(0, (int) n_exp - 1);
        for (int round = 0; round < 200; ++round) {
            tier.epoch();
            std::vector<std::pair<const void *, size_t>> want;
            std::vector<int> es;
            const int k = 1 + (round % 3);
            for (int i = 0; i < k; ++i) {
                const int e = pick(rng);
                es.push_back(e);
                want.emplace_back(host_a + (size_t) e * stride_a, stride_a);
                want.emplace_back(host_b + (size_t) e * stride_b, stride_b);
            }
            tier.ensure_many(want);
            for (int e : es) {
                CHECK(tier.resident(host_a, e));
                CHECK(tier.resident(host_b, e));
                const char * pa = (const char *) tier.lookup_resident(host_a + (size_t) e * stride_a, stride_a);
                const char * pb = (const char *) tier.lookup_resident(host_b + (size_t) e * stride_b, stride_b);
                CHECK(pa != nullptr && pa != host_a + (size_t) e * stride_a);
                CHECK(pb != nullptr && pb != host_b + (size_t) e * stride_b);
                CHECK(memcmp(pa, file_a((size_t) e * stride_a), stride_a) == 0);
                CHECK(memcmp(pb, file_b((size_t) e * stride_b), stride_b) == 0);
            }
            const llama_moe_ram_stats st = tier.stats();
            CHECK(st.allocated <= budget);
            CHECK(st.resident <= st.allocated);
            CHECK(st.resident <= budget);
        }

        const llama_moe_ram_stats st = tier.stats();
        CHECK(st.evictions > 0);
        CHECK(st.bypasses == 0);
        CHECK(st.fallbacks == 0);
        CHECK(st.misses > 0 && st.hits > 0);

        // Streamed read() across arbitrary multi-expert offsets: bit-exact & zero pool misses!
        const uint64_t misses_before = tier.stats().misses;
        const uint64_t evicts_before = tier.stats().evictions;
        for (int i = 0; i < 200; ++i) {
            const bool use_a = (i % 2 == 0);
            const char * h = use_a ? host_a : host_b;
            const size_t s = use_a ? stride_a : stride_b;
            const size_t total_len = s * (size_t) n_exp;
            const size_t o = rng() % (total_len - 1);
            const size_t n = 1 + rng() % std::min<size_t>(3 * s, total_len - o);
            std::vector<char> out(n);
            CHECK(tier.read(h + o, n, out.data()));
            CHECK(memcmp(out.data(), (use_a ? file_a(o) : file_b(o)), n) == 0);
        }
        CHECK(tier.stats().misses == misses_before);
        CHECK(tier.stats().evictions == evicts_before);
        std::vector<char> dummy(8);
        CHECK(!tier.read(map, 8, dummy.data())); // outside registered tensors

        tier.print_stats("test-multi-class");
        tier.remove(&tier);
        CHECK(tier.empty());
        CHECK(tier.stats().resident == 0);
        CHECK(tier.stats().allocated == 0);
    }

    // -------------------------------------------------------------------------
    // Test 1p: [PIPE] ensure_many(ranges, ready) loads exactly what ensure_many(ranges) loads: same residency, same slot of
    // every expert, same counters, byte-exact pool bytes; ready(i) once per range of one resident expert, with the expert
    // already in the pool; ranges of several experts and bypasses are not reported. With and without reader threads,
    // with a pool that saturates (bypasses) and one that does not.
    // -------------------------------------------------------------------------
    for (int threads : { 1, 2, 4 }) {
        for (int small : { 0, 1 }) {
            const size_t budget = small ? align_up_4k(3 * align_up_64(stride_a)) + align_up_4k(3 * align_up_64(stride_b))
                                        : (size_t) (10u << 20);
            llama_moe_ram_tier ta(budget, threads), tb(budget, threads);
            for (llama_moe_ram_tier * t : { &ta, &tb }) {
                CHECK(t->add(host_a, fd, head_a, stride_a, n_exp, 0, t));
                CHECK(t->add(host_b, fd, head_b, stride_b, n_exp, 0, t));
                CHECK(t->finalize(false));
            }
            const auto base_a = ta.pin_ranges(), base_b = tb.pin_ranges();
            CHECK(base_a.size() == base_b.size());
            auto slot_off = [](const std::vector<std::pair<void *, size_t>> & bases, const void * p) -> long long {
                for (size_t k = 0; k < bases.size(); ++k) {
                    const char * b = (const char *) bases[k].first;
                    if ((const char *) p >= b && (const char *) p < b + bases[k].second) {
                        return (long long) (k << 40) + ((const char *) p - b);
                    }
                }
                return -1;
            };
            std::mt19937 r2(1234 + threads * 10 + small);
            std::uniform_int_distribution<int> pick(0, (int) n_exp - 1);
            size_t n_reported = 0, n_unreported = 0;
            for (int round = 0; round < 150; ++round) {
                ta.epoch();
                tb.epoch();
                std::vector<std::pair<const void *, size_t>> want;
                const int k = 1 + (round % 5);
                for (int i = 0; i < k; ++i) {
                    const int e = pick(r2);
                    want.emplace_back(host_a + (size_t) e * stride_a, stride_a);
                    want.emplace_back(host_b + (size_t) e * stride_b, stride_b);
                }
                if (round % 7 == 3) {
                    const int e = pick(r2) % ((int) n_exp - 1);
                    want.emplace_back(host_a + (size_t) e * stride_a, 2 * stride_a); // two experts: never reported
                }
                ta.ensure_many(want);
                std::vector<int> seen(want.size(), 0);
                tb.ensure_many(want, [&](size_t i) {
                    CHECK(i < want.size());
                    seen[i]++;
                    const char * pp = (const char *) tb.lookup_resident(want[i].first, want[i].second);
                    CHECK(pp != nullptr);
                    if (pp != nullptr) {
                        const bool is_a = (const char *) want[i].first < host_b;
                        const size_t o = (size_t) ((const char *) want[i].first - (is_a ? host_a : host_b));
                        CHECK(memcmp(pp, is_a ? file_a(o) : file_b(o), want[i].second) == 0);
                    }
                });
                for (size_t i = 0; i < want.size(); ++i) {
                    CHECK(seen[i] <= 1);
                    const bool one = want[i].second == stride_a || want[i].second == stride_b;
                    const void * pa = ta.lookup_resident(want[i].first, want[i].second);
                    const void * pb = tb.lookup_resident(want[i].first, want[i].second);
                    CHECK((pa == nullptr) == (pb == nullptr));
                    if (pa != nullptr && pb != nullptr) {
                        CHECK(slot_off(base_a, pa) == slot_off(base_b, pb));
                    }
                    if (seen[i]) {
                        CHECK(one);
                        n_reported++;
                    } else {
                        CHECK(!one || pb == nullptr); // a resident one-expert range is reported
                        n_unreported++;
                    }
                }
                for (int e = 0; e < (int) n_exp; ++e) {
                    CHECK(ta.resident(host_a, e) == tb.resident(host_a, e));
                    CHECK(ta.resident(host_b, e) == tb.resident(host_b, e));
                    const void * qa = ta.lookup_resident(host_a + (size_t) e * stride_a, stride_a);
                    const void * qb = tb.lookup_resident(host_a + (size_t) e * stride_a, stride_a);
                    if (qa && qb) {
                        CHECK(slot_off(base_a, qa) == slot_off(base_b, qb));
                        CHECK(memcmp(qb, file_a((size_t) e * stride_a), stride_a) == 0);
                    }
                }
                const llama_moe_ram_stats sa = ta.stats(), sb2 = tb.stats();
                CHECK(sa.hits == sb2.hits && sa.misses == sb2.misses && sa.evictions == sb2.evictions);
                CHECK(sa.bypasses == sb2.bypasses && sa.bytes_read == sb2.bytes_read && sa.resident == sb2.resident);
            }
            const llama_moe_ram_stats sb2 = tb.stats();
            CHECK(sb2.fallbacks == 0);
            CHECK(n_reported > 0);
            CHECK(!small || sb2.bypasses > 0);
            printf("PIPE threads %d %s: %zu ranges reported early, %zu left to the caller, %llu bypasses, %llu evictions\n",
                   threads, small ? "saturated pool" : "roomy pool", n_reported, n_unreported,
                   (unsigned long long) sb2.bypasses, (unsigned long long) sb2.evictions);
            ta.remove(&ta);
            tb.remove(&tb);
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: 2-bit CLOCK hot retention + saturation bypass (never overflows budget)
    // -------------------------------------------------------------------------
    {
        const size_t sb = align_up_64(stride_a);
        const size_t budget = align_up_4k(4 * sb); // exact 4-slot ceiling!
        llama_moe_ram_tier tier(budget, 2);
        CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier));
        CHECK(tier.finalize(false));
        CHECK(tier.stats().total_slots == 4);
        CHECK(tier.stats().allocated <= budget);

        // Fill all 4 slots with experts 0, 1, 2, 3
        tier.epoch();
        for (int e = 0; e < 4; ++e) {
            const void * p = tier.ensure(host_a + (size_t) e * stride_a, stride_a);
            CHECK(p != nullptr && memcmp(p, file_a((size_t) e * stride_a), stride_a) == 0);
        }
        // Boost experts 0 and 2 (hot!) across two hits
        tier.epoch();
        CHECK(tier.ensure(host_a + 0 * stride_a, stride_a) != nullptr);
        CHECK(tier.ensure(host_a + 2 * stride_a, stride_a) != nullptr);
        tier.epoch();
        CHECK(tier.ensure(host_a + 0 * stride_a, stride_a) != nullptr);
        CHECK(tier.ensure(host_a + 2 * stride_a, stride_a) != nullptr);

        // New epoch: insert cold experts 4 and 5 -> must evict cold 1 and 3, keeping hot 0 and 2!
        tier.epoch();
        const void * p4 = tier.ensure(host_a + 4 * stride_a, stride_a);
        const void * p5 = tier.ensure(host_a + 5 * stride_a, stride_a);
        CHECK(p4 != nullptr && memcmp(p4, file_a(4 * stride_a), stride_a) == 0);
        CHECK(p5 != nullptr && memcmp(p5, file_a(5 * stride_a), stride_a) == 0);
        CHECK(tier.resident(host_a, 0));
        CHECK(tier.resident(host_a, 2));
        CHECK(!tier.resident(host_a, 1));
        CHECK(!tier.resident(host_a, 3));

        // Saturation test: request 8 experts in ONE single epoch when pool holds only 4 slots!
        tier.epoch();
        std::vector<std::pair<const void *, size_t>> big;
        for (int e = 10; e < 18; ++e) {
            big.emplace_back(host_a + (size_t) e * stride_a, stride_a);
        }
        tier.ensure_many(big);
        CHECK(tier.stats().allocated <= budget);
        CHECK(tier.stats().resident <= budget);
        CHECK(tier.stats().bypasses >= 4);
        // Even bypassed experts are still served bit-exactly via read()!
        for (int e = 10; e < 18; ++e) {
            std::vector<char> out(stride_a);
            CHECK(tier.read(host_a + (size_t) e * stride_a, stride_a, out.data()));
            CHECK(memcmp(out.data(), file_a((size_t) e * stride_a), stride_a) == 0);
        }
        // After advancing epoch, pool accepts new experts cleanly again!
        tier.epoch();
        const void * p20 = tier.ensure(host_a + 20 * stride_a, stride_a);
        CHECK(p20 != nullptr && memcmp(p20, file_a(20 * stride_a), stride_a) == 0);
        CHECK(tier.stats().resident <= budget);
    }

    // -------------------------------------------------------------------------
    // Test 2c: frequency admission (B1 LLAMA_B1_TIER_ADMIT): read(..., admit) puts whole storage-read experts into the
    // pool from the bytes it read (bit-exact), takes free slots first, then replaces the lowest-scored sampled slot only
    // when the newcomer scores higher; partial experts are not admitted; scores age with scale_scores; ensure() touches
    // add 1
    // -------------------------------------------------------------------------
    {
        const size_t sb = align_up_64(stride_a);
        const size_t budget = align_up_4k(6 * sb); // 6 slots
        llama_moe_ram_tier tier(budget, 2);
        CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier));
        CHECK(tier.finalize(false));
        std::vector<float> w(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            w[e] = (float) e;
        }
        tier.add_scores(0, w.data(), n_exp);
        tier.add_scores(1, w.data(), n_exp); // another layer: no tensor, no effect
        CHECK(tier.score(host_a, 7) == 7.0f);
        tier.epoch();
        // experts 1..4 with unaligned ends: 2 and 3 are whole -> admitted; 1 and 4 partial -> not
        {
            const size_t o = 1 * stride_a + 123, n = 3 * stride_a + 4000;
            std::vector<char> out(n);
            CHECK(tier.read(host_a + o, n, out.data(), true, 32));
            CHECK(memcmp(out.data(), file_a(o), n) == 0);
            CHECK(!tier.resident(host_a, 1) && tier.resident(host_a, 2) && tier.resident(host_a, 3) && !tier.resident(host_a, 4));
            CHECK(tier.stats().admitted == 2);
            CHECK(tier.read(host_a + o, n, out.data(), true, 32)); // pool hits for 2, 3: still exact
            CHECK(memcmp(out.data(), file_a(o), n) == 0);
        }
        // 4 free slots: 10..13 admitted whatever their score
        {
            std::vector<char> out(4 * stride_a);
            CHECK(tier.read(host_a + 10 * stride_a, 4 * stride_a, out.data(), true, 32));
            CHECK(memcmp(out.data(), file_a(10 * stride_a), 4 * stride_a) == 0);
            for (int e = 10; e <= 13; ++e) {
                CHECK(tier.resident(host_a, e));
            }
        }
        // full: expert 5 (score 5) replaces the lowest (2, score 2); expert 1 (score 1) is rejected
        std::vector<char> one(stride_a);
        CHECK(tier.read(host_a + 5 * stride_a, stride_a, one.data(), true, 32));
        CHECK(tier.resident(host_a, 5) && !tier.resident(host_a, 2));
        const uint64_t rej0 = tier.stats().admit_rejected;
        CHECK(tier.read(host_a + 1 * stride_a, stride_a, one.data(), true, 32));
        CHECK(memcmp(one.data(), file_a(1 * stride_a), stride_a) == 0);
        CHECK(!tier.resident(host_a, 1));
        CHECK(tier.stats().admit_rejected == rej0 + 1);
        // plain read() never admits
        CHECK(tier.read(host_a + 20 * stride_a, stride_a, one.data()));
        CHECK(!tier.resident(host_a, 20));
        // aged to 0, expert 20 routed 100 tokens: admitted over the lowest
        tier.scale_scores(0.0f);
        CHECK(tier.score(host_a, 13) == 0.0f);
        std::fill(w.begin(), w.end(), 0.0f);
        w[20] = 100.0f;
        tier.add_scores(0, w.data(), n_exp);
        CHECK(tier.read(host_a + 20 * stride_a, stride_a, one.data(), true, 32));
        CHECK(tier.resident(host_a, 20));
        // the admitted bytes are the file's (pool pointer via ensure); a touch adds 1
        tier.epoch();
        for (int e : { 3, 5, 10, 20 }) {
            const char * pp = (const char *) tier.ensure(host_a + (size_t) e * stride_a, stride_a);
            CHECK(pp != nullptr && memcmp(pp, file_a((size_t) e * stride_a), stride_a) == 0);
        }
        CHECK(tier.score(host_a, 20) == 101.0f);
        CHECK(tier.stats().resident <= budget);
    }

    // Test 2e: set_admit_layer_floor(): admission victims only from layers below the floor
    {
        const size_t sb = align_up_64(stride_a);
        llama_moe_ram_tier tier(align_up_4k(2 * sb), 2);
        const int64_t half = n_exp / 2;
        CHECK(tier.add(host_a, fd, head_a, stride_a, half, 0, &tier));
        CHECK(tier.add(host_a + (size_t) half * stride_a, fd, head_a + (size_t) half * stride_a, stride_a, half, 1, &tier));
        CHECK(tier.finalize(false));
        tier.epoch();
        std::vector<char> one(stride_a);
        for (int64_t e = half; e < half + 2; ++e) { // layer 1, free slots
            CHECK(tier.read(host_a + (size_t) e * stride_a, stride_a, one.data(), true, 32));
        }
        CHECK(tier.resident(host_a + (size_t) half * stride_a, 0) && tier.resident(host_a + (size_t) half * stride_a, 1));
        std::vector<float> w(half, 0.0f);
        w[0] = 50.0f;
        tier.add_scores(0, w.data(), half);
        tier.set_admit_layer_floor(1); // layer 0 is being read: layer-1 residents are protected
        CHECK(tier.read(host_a, stride_a, one.data(), true, 32));
        CHECK(!tier.resident(host_a, 0));
        tier.set_admit_layer_floor(2); // layer 1 passed
        CHECK(tier.read(host_a, stride_a, one.data(), true, 32));
        CHECK(tier.resident(host_a, 0));
        CHECK(memcmp(one.data(), file_a(0), stride_a) == 0);
    }

    // Test 2f: set_admit_estimate() lifts a newcomer of its layer; set_keep() entries are never admission victims;
    // clear_admit_state() drops both
    {
        const size_t sb = align_up_64(stride_a);
        llama_moe_ram_tier tier(align_up_4k(2 * sb), 2);
        CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier));
        CHECK(tier.finalize(false));
        std::vector<float> w(n_exp, 0.0f);
        w[0] = 10.0f; w[1] = 20.0f; w[5] = 5.0f;
        tier.add_scores(0, w.data(), n_exp);
        tier.epoch();
        std::vector<char> one(stride_a);
        CHECK(tier.read(host_a, stride_a, one.data(), true, 32));
        CHECK(tier.read(host_a + stride_a, stride_a, one.data(), true, 32));
        CHECK(tier.read(host_a + 5 * stride_a, stride_a, one.data(), true, 32)); // 5 < 10: rejected
        CHECK(!tier.resident(host_a, 5));
        std::vector<float> est(n_exp, 0.0f);
        est[5] = 30.0f; // 5 + 30 > 20 > 10
        tier.set_admit_estimate(0, est.data(), n_exp);
        tier.set_keep(host_a, 0);                         // expert 0 (score 10) kept: the victim must be expert 1
        CHECK(tier.read(host_a + 5 * stride_a, stride_a, one.data(), true, 32));
        CHECK(tier.resident(host_a, 5) && tier.resident(host_a, 0) && !tier.resident(host_a, 1));
        CHECK(memcmp(one.data(), file_a(5 * stride_a), stride_a) == 0);
        tier.clear_admit_state();
        w.assign(n_exp, 0.0f);
        w[5] = 30.0f; // the layer's true count arrives (route_layer): 35
        w[7] = 12.0f; // 12 > 10 (expert 0, no longer kept) but < 35
        tier.add_scores(0, w.data(), n_exp);
        CHECK(tier.read(host_a + 7 * stride_a, stride_a, one.data(), true, 32));
        CHECK(tier.resident(host_a, 7) && !tier.resident(host_a, 0) && tier.resident(host_a, 5));
    }

    // -------------------------------------------------------------------------
    // Test 3: STRP ranked warm-seeding (gate/down loaded together, 0 evictions)
    // -------------------------------------------------------------------------
    {
        const size_t budget = 6u << 20; // holds ~3-4 (A, B) tuples
        llama_moe_ram_tier tier(budget, 4);
        CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier));
        CHECK(tier.add(host_b, fd, head_b, stride_b, n_exp, 0, &tier));
        CHECK(tier.finalize(false));

        std::vector<std::pair<int32_t, int32_t>> ranked = {
            {0, 5}, {0, 12}, {0, 2}, {0, 19}, {0, 7}, {0, 1}, {0, 9}, {0, 15}
        };
        const size_t n_pre = tier.prefill_ranked(ranked);
        CHECK(n_pre >= 2);
        CHECK(tier.stats().evictions == 0);
        CHECK(tier.stats().resident <= budget);
        CHECK(tier.resident(host_a, 5) && tier.resident(host_b, 5));
        const void * pa5 = tier.lookup_resident(host_a + 5 * stride_a, stride_a);
        const void * pb5 = tier.lookup_resident(host_b + 5 * stride_b, stride_b);
        CHECK(pa5 != nullptr && memcmp(pa5, file_a(5 * stride_a), stride_a) == 0);
        CHECK(pb5 != nullptr && memcmp(pb5, file_b(5 * stride_b), stride_b) == 0);
    }

    // -------------------------------------------------------------------------
    // Test 4: Multi-thread stress (8 threads hammering ensure, ensure_many, read, epoch)
    // -------------------------------------------------------------------------
    {
        const size_t budget = 8u << 20;
        llama_moe_ram_tier tier(budget, 4);
        CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier));
        CHECK(tier.add(host_b, fd, head_b, stride_b, n_exp, 0, &tier));
        CHECK(tier.finalize(false));

        std::atomic<int> bad{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t) {
            th.emplace_back([&, t] {
                std::mt19937_64 r((uint64_t) t * 997 + 17);
                for (int i = 0; i < 120; ++i) {
                    const bool use_a = (r() & 1) == 0;
                    const char * h = use_a ? host_a : host_b;
                    const size_t s = use_a ? stride_a : stride_b;
                    const int e = (int) (r() % (size_t) n_exp);
                    if (t % 3 == 0) {
                        // Reader thread: read() protects slot with pins while copying
                        const size_t o = (size_t) e * s + (r() % s);
                        const size_t n = std::min<size_t>(1 + (r() % (2 * s)), s * (size_t) n_exp - o);
                        std::vector<char> out(n);
                        if (!tier.read(h + o, n, out.data()) ||
                                memcmp(out.data(), use_a ? file_a(o) : file_b(o), n) != 0) {
                            bad++;
                        }
                    } else if (t % 3 == 1) {
                        // Batch ensure + verified read
                        std::vector<std::pair<const void *, size_t>> batch = {
                            { host_a + (size_t) e * stride_a, stride_a },
                            { host_b + (size_t) e * stride_b, stride_b },
                        };
                        tier.ensure_many(batch);
                        std::vector<char> out(s);
                        if (!tier.read(h + (size_t) e * s, s, out.data()) ||
                                memcmp(out.data(), use_a ? file_a((size_t) e * s) : file_b((size_t) e * s), s) != 0) {
                            bad++;
                        }
                    } else {
                        // Periodic epoch advance + ensure + read verification
                        if (i % 4 == 0) {
                            tier.epoch();
                        }
                        (void) tier.ensure(h + (size_t) e * s, s);
                        std::vector<char> out(s);
                        if (!tier.read(h + (size_t) e * s, s, out.data()) ||
                                memcmp(out.data(), use_a ? file_a((size_t) e * s) : file_b((size_t) e * s), s) != 0) {
                            bad++;
                        }
                    }
                }
            });
        }
        for (auto & t : th) {
            t.join();
        }
        CHECK(bad.load() == 0);
        const llama_moe_ram_stats st = tier.stats();
        CHECK(st.allocated <= budget);
        CHECK(st.resident <= budget);
        CHECK(st.fallbacks == 0);
        tier.print_stats("test-mt-stress");
    }

    // -------------------------------------------------------------------------
    // Test 6: Zero-eviction prefill stream_batch() + cold-boot per-region warm-seeding
    // -------------------------------------------------------------------------
    {
        const size_t sb_a = align_up_64(stride_a);
        const size_t budget = align_up_4k(6 * sb_a); // room for 6 slots of A
        llama_moe_ram_tier tier(budget, 4);
        CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier));
        CHECK(tier.finalize(false));
        CHECK(tier.prefill_bypass_enabled());

        // Cold prefill: request all 16 experts, but hint only top-4 (experts 0..3) with region_cap=4
        std::vector<std::pair<const void *, size_t>> batch;
        std::vector<uint8_t> hints;
        for (int e = 0; e < n_exp; ++e) {
            batch.emplace_back(host_a + (size_t) e * stride_a, stride_a);
            hints.push_back(e < 4 ? 1 : 0);
        }
        const uint64_t gen0 = tier.stats().residency_gen;
        auto ptrs = tier.stream_batch(batch, &hints, 4);
        CHECK(ptrs.size() == (size_t) n_exp);
        // [CACHE-PRIOR] the prefill bypass admitted 4 experts into UNUSED slots with zero evictions: the residency
        // generation must still move, or the router prior of the next tagged decode would miss the new warm experts
        CHECK(tier.stats().evictions == 0);
        CHECK(tier.stats().residency_gen > gen0);
        for (int e = 0; e < n_exp; ++e) {
            CHECK(ptrs[e] != nullptr);
            CHECK(memcmp(ptrs[e], file_a((size_t) e * stride_a), stride_a) == 0);
        }
        // Only hinted 0..3 admitted; 4..15 streamed without polluting pool!
        for (int e = 0; e < 4; ++e) {
            CHECK(tier.resident(host_a, e));
        }
        for (int e = 4; e < n_exp; ++e) {
            CHECK(!tier.resident(host_a, e));
        }
        CHECK(tier.stats().evictions == 0);
        CHECK(tier.stats().direct_reads == (uint64_t) (n_exp - 4) * stride_a);

        // Fill remaining 2 decode slots (experts 4, 5) via ensure_many, then re-run full prefill stream_batch:
        // ZERO evictions must occur and experts 0..5 must ALL stay resident!
        tier.epoch();
        const uint64_t gen_pre = tier.stats().residency_gen;
        tier.ensure_many({
            { host_a + 4 * stride_a, stride_a },
            { host_a + 5 * stride_a, stride_a },
        });
        CHECK(tier.stats().residency_gen > gen_pre);
        CHECK(tier.resident(host_a, 4));
        CHECK(tier.resident(host_a, 5));
        const uint64_t ev_before = tier.stats().evictions;
        const uint64_t gen_before = tier.stats().residency_gen;
        tier.epoch();
        ptrs = tier.stream_batch(batch, &hints, 4);
        CHECK(tier.stats().residency_gen == gen_before); // nothing admitted or evicted: the generation stays
        for (int e = 0; e < n_exp; ++e) {
            CHECK(ptrs[e] != nullptr);
            CHECK(memcmp(ptrs[e], file_a((size_t) e * stride_a), stride_a) == 0);
        }
        CHECK(tier.stats().evictions == ev_before);
        for (int e = 0; e < 6; ++e) {
            CHECK(tier.resident(host_a, e));
        }
        tier.print_stats("test-stream-bypass");
    }

    // -------------------------------------------------------------------------
    // Test 7: Dual-NVMe mirror striping (byte-exact reads, faster-drive weighting, fallback)
    // -------------------------------------------------------------------------
    {
        // Create exact mirror copy and a truncated (size-mismatched) copy
        std::string mpath = std::string(tmp && *tmp ? tmp : "/tmp") + "/test-moe-ram-tier-mirror-XXXXXX";
        std::vector<char> mname(mpath.begin(), mpath.end());
        mname.push_back('\0');
        const int mwfd = mkstemp(mname.data());
        CHECK(mwfd >= 0);
        if (mwfd >= 0) {
            CHECK(write(mwfd, bytes.data(), size) == (ssize_t) size);
            fsync(mwfd);
            close(mwfd);
        }

        std::string bpath = std::string(tmp && *tmp ? tmp : "/tmp") + "/test-moe-ram-tier-badsize-XXXXXX";
        std::vector<char> bname(bpath.begin(), bpath.end());
        bname.push_back('\0');
        const int bwfd = mkstemp(bname.data());
        CHECK(bwfd >= 0);
        if (bwfd >= 0) {
            CHECK(write(bwfd, bytes.data(), size - 128) == (ssize_t) (size - 128));
            fsync(bwfd);
            close(bwfd);
        }

        // 7a. Byte-exact dual-drive striping across primary + mirror (live EMA)
        {
            const size_t budget = 6u << 20;
            llama_moe_ram_tier tier(budget, 8);
            CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier, mname.data()));
            CHECK(tier.add(host_b, fd, head_b, stride_b, n_exp, 0, &tier, mname.data()));
            CHECK(tier.finalize(false));
            CHECK(tier.stats().mirror_files == 2);
            // P1 FD deduplication: 2 tensors from the same shard share exactly 1 primary + 1 mirror OS handle!
            CHECK(tier.stats().open_primary_handles == 1);
            CHECK(tier.stats().open_mirror_handles  == 1);

            std::vector<std::pair<const void *, size_t>> batch;
            for (int e = 0; e < n_exp; ++e) {
                batch.emplace_back(host_a + (size_t) e * stride_a, stride_a);
                batch.emplace_back(host_b + (size_t) e * stride_b, stride_b);
            }
            for (int r = 0; r < 3; ++r) {
                auto ptrs = tier.stream_batch(batch, nullptr, 0);
                CHECK(ptrs.size() == batch.size());
                for (int e = 0; e < n_exp; ++e) {
                    CHECK(ptrs[2 * e] != nullptr && memcmp(ptrs[2 * e], file_a((size_t) e * stride_a), stride_a) == 0);
                    CHECK(ptrs[2 * e + 1] != nullptr && memcmp(ptrs[2 * e + 1], file_b((size_t) e * stride_b), stride_b) == 0);
                }
            }
            const llama_moe_ram_stats st = tier.stats();
            CHECK(st.fallbacks == 0);
            CHECK(st.primary_reads > 0);
            CHECK(st.mirror_reads > 0);
            CHECK(st.primary_bytes > 0);
            CHECK(st.mirror_bytes > 0);
            CHECK(st.primary_ema_bw > 0.0);
            CHECK(st.mirror_ema_bw > 0.0);
            tier.print_stats("test-dual-nvme-live");
            // Verify partial remove() keeps shared shard handles alive until last owner detaches
            {
                const size_t budget2 = 4u << 20;
                int owner1 = 1, owner2 = 2;
                llama_moe_ram_tier t2(budget2, 4);
                CHECK(t2.add(host_a, fd, head_a, stride_a, n_exp, 0, &owner1, mname.data()));
                CHECK(t2.add(host_b, fd, head_b, stride_b, n_exp, 0, &owner2, mname.data()));
                CHECK(t2.finalize(false));
                CHECK(t2.stats().open_primary_handles == 1);
                CHECK(t2.stats().open_mirror_handles  == 1);
                t2.remove(&owner1);
                CHECK(t2.stats().open_primary_handles == 1);
                CHECK(t2.stats().open_mirror_handles  == 1);
                std::vector<char> out_b(stride_b);
                CHECK(t2.read(host_b + 2 * stride_b, stride_b, out_b.data()));
                CHECK(memcmp(out_b.data(), file_b(2 * stride_b), stride_b) == 0);
                t2.remove(&owner2);
                CHECK(t2.stats().open_primary_handles == 0);
                CHECK(t2.stats().open_mirror_handles  == 0);
            }
        }

        // 7b. Dynamic faster-drive weighting under (in_flight + req) / ema_bw
        {
            constexpr double GiB = 1073741824.0;
            // Primary 3x faster than mirror -> primary absorbs majority of reads
            {
                const size_t budget = 4u << 20;
                llama_moe_ram_tier tier(budget, 8);
                CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier, mname.data()));
                CHECK(tier.finalize(false));
                tier.set_drive_ema_bw_for_test(9.0 * GiB, 3.0 * GiB, true);

                std::vector<std::pair<const void *, size_t>> batch;
                for (int e = 0; e < n_exp; ++e) {
                    batch.emplace_back(host_a + (size_t) e * stride_a, stride_a);
                }
                for (int r = 0; r < 6; ++r) {
                    auto ptrs = tier.stream_batch(batch, nullptr, 0);
                    for (int e = 0; e < n_exp; ++e) {
                        CHECK(ptrs[e] != nullptr && memcmp(ptrs[e], file_a((size_t) e * stride_a), stride_a) == 0);
                    }
                }
                const llama_moe_ram_stats st = tier.stats();
                CHECK(st.fallbacks == 0);
                CHECK(st.primary_reads > st.mirror_reads);
                CHECK(st.primary_reads * 100 >= (st.primary_reads + st.mirror_reads) * 60);
                tier.print_stats("test-dual-nvme-fast-primary");
            }
            // Mirror 3x faster than primary -> mirror absorbs majority of reads
            {
                const size_t budget = 4u << 20;
                llama_moe_ram_tier tier(budget, 8);
                CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier, mname.data()));
                CHECK(tier.finalize(false));
                tier.set_drive_ema_bw_for_test(3.0 * GiB, 9.0 * GiB, true);

                std::vector<std::pair<const void *, size_t>> batch;
                for (int e = 0; e < n_exp; ++e) {
                    batch.emplace_back(host_a + (size_t) e * stride_a, stride_a);
                }
                for (int r = 0; r < 6; ++r) {
                    auto ptrs = tier.stream_batch(batch, nullptr, 0);
                    for (int e = 0; e < n_exp; ++e) {
                        CHECK(ptrs[e] != nullptr && memcmp(ptrs[e], file_a((size_t) e * stride_a), stride_a) == 0);
                    }
                }
                const llama_moe_ram_stats st = tier.stats();
                CHECK(st.fallbacks == 0);
                CHECK(st.mirror_reads > st.primary_reads);
                CHECK(st.mirror_reads * 100 >= (st.primary_reads + st.mirror_reads) * 60);
                tier.print_stats("test-dual-nvme-fast-mirror");
            }
        }

        // 7c. Graceful fallback: missing mirror, size-mismatched mirror, and same-inode self-alias
        {
            const char * bad_mirrors[3] = {
                "/tmp/test-moe-ram-tier-does-not-exist-999999.gguf",
                bname.data(),
                name.data(), // same inode as primary
            };
            for (const char * bm : bad_mirrors) {
                const size_t budget = 4u << 20;
                llama_moe_ram_tier tier(budget, 4);
                CHECK(tier.add(host_a, fd, head_a, stride_a, n_exp, 0, &tier, bm));
                CHECK(tier.finalize(false));
                CHECK(tier.stats().mirror_files == 0);
                std::vector<char> out(stride_a);
                CHECK(tier.read(host_a + 3 * stride_a, stride_a, out.data()));
                CHECK(memcmp(out.data(), file_a(3 * stride_a), stride_a) == 0);
                const llama_moe_ram_stats st = tier.stats();
                CHECK(st.primary_reads > 0);
                CHECK(st.mirror_reads == 0);
                CHECK(st.fallbacks == 0);
            }
        }

        unlink(mname.data());
        unlink(bname.data());
    }

    munmap(map, size);
    close(fd);
    unlink(name.data());
    printf("test-moe-ram-tier: %s\n", n_fail ? "FAILED" : "OK");
    return n_fail ? 1 : 0;
}
#else
int main() {
    test_budget_planner();
    printf("test-moe-ram-tier (non-Linux planner checks): %s\n", n_fail ? "FAILED" : "OK");
    return n_fail ? 1 : 0;
}
#endif
