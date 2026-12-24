// [VTIER] the victim store on its own and behind the RAM tier.
// VTIER_TEST_DEVICE=host (default: plain RAM) or a Vulkan device (index or part of its name), VTIER_TEST_MIB (default 64).
#include "llama-moe-ram-tier.h"
#include "llama-moe-vtier.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static const char * dev() { const char * d = getenv("VTIER_TEST_DEVICE"); return d && *d ? d : "host"; }
static size_t mib() { const char * m = getenv("VTIER_TEST_MIB"); return (size_t) (m && *m ? atol(m) : 64); }

static void fill(std::vector<char> & b, uint64_t seed) {
    std::mt19937_64 r(seed);
    for (size_t i = 0; i + 8 <= b.size(); i += 8) {
        const uint64_t x = r();
        memcpy(b.data() + i, &x, 8);
    }
    for (size_t i = b.size() & ~(size_t) 7; i < b.size(); ++i) {
        b[i] = (char) r();
    }
}

static void test_store() {
    const size_t s0 = (1u << 20) + 4160, s1 = (512u << 10) + 832;
    auto v = llama_moe_vtier::create(dev(), mib() << 20, { s0, s1 }, { 2, 1 }, false);
    CHECK(v != nullptr);
    if (!v) {
        return;
    }
    const auto st0 = v->stats();
    printf("store: %.1f MiB on %s\n", st0.capacity / 1048576.0, dev());
    CHECK(st0.capacity > 0 && st0.capacity <= (mib() << 20));
    const size_t n0 = (size_t) (st0.capacity * 2 / 3 / s0); // about the slots of class 0
    // more than fits: the oldest go
    std::vector<char> b(s0), o(s0);
    const size_t total = n0 + n0 / 2;
    for (size_t k = 0; k < total; ++k) {
        fill(b, k);
        bool ok = false;
        for (int t = 0; t < 1000 && !ok; ++t) {
            ok = v->put(0, k, b.data(), s0 - 60); // a demotion may find every staging buffer busy: retry
            if (!ok) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
        CHECK(ok);
    }
    auto st1 = v->stats();
    CHECK(st1.evicted > 0);
    CHECK(!v->contains(0));
    CHECK(v->contains(total - 1));
    // the newest come back exact, whole and in part
    for (size_t k = total - 5; k < total; ++k) {
        fill(b, k);
        CHECK(v->get(k, 0, s0 - 60, o.data(), false));
        CHECK(memcmp(o.data(), b.data(), s0 - 60) == 0);
        CHECK(v->get(k, 12345, 4096, o.data(), false));
        CHECK(memcmp(o.data(), b.data() + 12345, 4096) == 0);
    }
    CHECK(!v->get(total - 1, s0 - 100, 100, o.data(), false)); // past what it holds
    // take frees, erase drops
    CHECK(v->get(total - 1, 0, 1000, o.data(), true));
    CHECK(!v->contains(total - 1));
    v->erase(total - 2);
    CHECK(!v->contains(total - 2));
    // the other class keeps its own slots
    std::vector<char> c(s1);
    fill(c, 999);
    CHECK(v->put(1, 1ull << 40, c.data(), s1));
    std::vector<char> co(s1);
    CHECK(v->get(1ull << 40, 0, s1, co.data(), false));
    CHECK(memcmp(c.data(), co.data(), s1) == 0);
    // threads: demote and promote at once, every read checked
    std::atomic<int> bad{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 6; ++t) {
        th.emplace_back([&, t] {
            std::vector<char> x(s0), y(s0);
            for (int i = 0; i < 60; ++i) {
                const uint64_t key = 100000 + (uint64_t) t * 1000 + (uint64_t) i;
                fill(x, key);
                if (v->put(0, key, x.data(), s0)) {
                    if (v->get(key, 0, s0, y.data(), (i & 1) != 0) && memcmp(x.data(), y.data(), s0) != 0) {
                        bad++;
                    }
                }
            }
        });
    }
    for (auto & x : th) {
        x.join();
    }
    CHECK(bad.load() == 0);
    // release: nothing served, nothing kept; reacquire: works again
    v->release();
    CHECK(!v->active());
    CHECK(!v->get(total - 3, 0, 100, o.data(), false));
    CHECK(!v->put(0, 7, b.data(), 100));
    CHECK(v->stats().capacity == 0);
    CHECK(v->reacquire());
    fill(b, 7);
    bool ok = false;
    for (int t = 0; t < 1000 && !ok; ++t) {
        ok = v->put(0, 7, b.data(), s0);
    }
    CHECK(ok);
    CHECK(v->get(7, 0, s0, o.data(), false) && memcmp(o.data(), b.data(), s0) == 0);
    v->print_stats("store test");

}

// copy rates with DeepSeek-sized entries (~3 MiB, one role of one expert): demotions retried until taken (sustained
// rate with the staging ring full), promotions from 1, 4 and 8 threads, and both at once
static void test_rate() {
    if (strcmp(dev(), "host") == 0) {
        return;
    }
    const size_t sb = 3u << 20;
    auto v = llama_moe_vtier::create(dev(), mib() << 20, { sb }, { 1 }, false);
    CHECK(v != nullptr);
    if (!v) {
        return;
    }
    const size_t n = v->stats().capacity / sb;
    std::vector<char> b(sb), o(sb);
    fill(b, 5);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](auto t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto t0 = now();
    size_t retries = 0;
    for (size_t k = 0; k < n; ++k) {
        while (!v->put(0, k, b.data(), sb)) {
            retries++;
            std::this_thread::yield();
        }
    }
    v->get(n - 1, 0, 4096, o.data(), false); // waits for the last demotion
    double dt = secs(t0);
    printf("demote: %zu x 3 MiB = %.0f MiB in %.3f s = %.2f GiB/s (%zu busy retries)\n", n, n * 3.0, dt, n * 3.0 / 1024 / dt, retries);
    for (int nt : { 1, 4, 8 }) {
        std::atomic<size_t> got{0};
        std::atomic<int> bad{0};
        std::vector<std::thread> th;
        t0 = now();
        for (int t = 0; t < nt; ++t) {
            th.emplace_back([&, t] {
                std::vector<char> y(sb);
                for (size_t k = (size_t) t; k < n; k += (size_t) nt) {
                    if (v->get(k, 0, sb, y.data(), false)) {
                        got += sb;
                        bad += memcmp(y.data(), b.data(), sb) != 0;
                    }
                }
            });
        }
        for (auto & x : th) {
            x.join();
        }
        dt = secs(t0);
        CHECK(bad.load() == 0);
        printf("promote, %d thread(s): %.0f MiB in %.3f s = %.2f GiB/s (%.2f ms per 3 MiB entry per thread)\n", nt,
               got.load() / 1048576.0, dt, got.load() / dt / (1u << 30), dt * 1000.0 / ((double) n / nt));
    }
    // both directions at once: 4 threads promote the first half while one thread demotes over the second half
    {
        std::atomic<size_t> got{0}, put{0};
        std::vector<std::thread> th;
        t0 = now();
        th.emplace_back([&] {
            for (size_t k = n / 2; k < n; ++k) {
                while (!v->put(0, 1000000 + k, b.data(), sb)) {
                    std::this_thread::yield();
                }
                put += sb;
            }
        });
        for (int t = 0; t < 4; ++t) {
            th.emplace_back([&, t] {
                std::vector<char> y(sb);
                for (size_t k = (size_t) t; k < n / 2; k += 4) {
                    got += v->get(k, 0, sb, y.data(), false) ? sb : 0;
                }
            });
        }
        for (auto & x : th) {
            x.join();
        }
        dt = secs(t0);
        printf("both: promote %.0f MiB + demote %.0f MiB in %.3f s = %.2f + %.2f GiB/s\n", got.load() / 1048576.0,
               put.load() / 1048576.0, dt, got.load() / dt / (1u << 30), put.load() / dt / (1u << 30));
    }
    v->print_stats("rate test");
}

// the RAM tier with and without the store, same accesses: every byte checked, fewer drive bytes with it
static void test_tier(const char * fname, const std::vector<char> & bytes, size_t head, size_t stride, int64_t n_exp) {
    const int fd = open(fname, O_RDONLY);
    CHECK(fd >= 0);
    char * map = (char *) mmap(nullptr, bytes.size(), PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED);
    const char * host = map + head;
    uint64_t drive[2] = { 0, 0 };
    for (int with = 0; with < 2; ++with) {
        if (with) {
            setenv("LLAMA_MOE_VTIER", dev(), 1);
            setenv("LLAMA_MOE_VTIER_MIB", "24", 1);
            setenv("LLAMA_MOE_VTIER_SIGNALS", "0", 1);
        } else {
            unsetenv("LLAMA_MOE_VTIER");
        }
        llama_moe_ram_tier tier(8u << 20, 4); // ~7 experts of ~1 MiB in RAM, ~22 more in the store
        CHECK(tier.add(host, fd, head, stride, n_exp, 0, &tier));
        CHECK(tier.finalize(false));
        std::mt19937_64 rng(42);
        std::uniform_int_distribution<int> pick(0, 23); // a working set of 24 experts: fits RAM + store, not RAM alone
        std::vector<char> out(stride * 3);
        for (int round = 0; round < 400; ++round) {
            tier.epoch();
            const int e = pick(rng);
            if (round % 4 == 3) {
                // a B1-style read of three experts (admit on odd rounds), checked byte by byte
                const int e0 = std::min<int>(e, (int) n_exp - 3);
                CHECK(tier.read(host + (size_t) e0 * stride + 100, stride * 3 - 200, out.data(), (round & 1) != 0, 8));
                CHECK(memcmp(out.data(), bytes.data() + head + (size_t) e0 * stride + 100, stride * 3 - 200) == 0);
                continue;
            }
            const char * p = (const char *) tier.ensure(host + (size_t) e * stride, stride);
            CHECK(p != nullptr);
            if (p) {
                CHECK(memcmp(p, bytes.data() + head + (size_t) e * stride, stride) == 0);
            }
        }
        drive[with] = tier.stats().bytes_read;
        printf("tier %s the store: %.1f MiB from the drive\n", with ? "with" : "without", drive[with] / 1048576.0);
        tier.print_stats(with ? "with store" : "without store");
    }
    unsetenv("LLAMA_MOE_VTIER");
    CHECK(drive[1] < drive[0] / 2);
    munmap(map, bytes.size());
    close(fd);
}

// LLAMA_MOE_VTIER_TRACE: the records match the tier's and the store's own counters
struct trace_rec {
    uint64_t t_ns;
    uint32_t entry, len, off, dur_us;
    float    score;
    uint8_t  kind, site, evn, flags;
};
static_assert(sizeof(trace_rec) == 32, "trace record layout");

static void test_trace(const char * fname, const std::vector<char> & bytes, size_t head, size_t stride, int64_t n_exp) {
    const int fd = open(fname, O_RDONLY);
    CHECK(fd >= 0);
    char * map = (char *) mmap(nullptr, bytes.size(), PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED);
    const char * host = map + head;
    const char * keep = getenv("VTIER_TEST_KEEP_TRACE"); // keep the traces there (.with / .without) for the replay script
    for (int with = 0; with < 2; ++with) {
        const std::string tpath = keep && *keep ? std::string(keep) + (with ? ".with" : ".without") : std::string(fname) + ".trace";
        if (with) {
            setenv("LLAMA_MOE_VTIER", dev(), 1);
            setenv("LLAMA_MOE_VTIER_MIB", "24", 1);
            setenv("LLAMA_MOE_VTIER_SIGNALS", "0", 1);
        } else {
            unsetenv("LLAMA_MOE_VTIER");
        }
        setenv("LLAMA_MOE_VTIER_TRACE", tpath.c_str(), 1);
        uint64_t evictions = 0, hits = 0, misses = 0, vt_hits = 0, vt_hit_bytes = 0;
        {
            llama_moe_ram_tier tier(8u << 20, 4);
            CHECK(tier.add(host, fd, head, stride, n_exp, 3, &tier));
            CHECK(tier.finalize(false));
            std::mt19937_64 rng(7);
            std::uniform_int_distribution<int> pick(0, 23);
            std::vector<char> out(stride * 3);
            for (int round = 0; round < 300; ++round) {
                tier.epoch();
                const int e = pick(rng);
                if (round % 4 == 3) {
                    const int e0 = std::min<int>(e, (int) n_exp - 3);
                    CHECK(tier.read(host + (size_t) e0 * stride + 100, stride * 3 - 200, out.data(), (round & 1) != 0, 8));
                    continue;
                }
                CHECK(tier.ensure(host + (size_t) e * stride, stride) != nullptr);
            }
            const auto s = tier.stats();
            evictions = s.evictions;
            hits = s.hits;
            misses = s.misses;
        } // the tracer writes its last records here
        FILE * f = fopen(tpath.c_str(), "rb");
        CHECK(f != nullptr);
        std::vector<trace_rec> recs;
        trace_rec r;
        while (f && fread(&r, sizeof(r), 1, f) == 1) {
            recs.push_back(r);
        }
        if (f) {
            fclose(f);
        }
        uint64_t nM = 0, nE = 0, nH = 0, nL = 0, nT = 0;
        for (const auto & x : recs) {
            switch (x.kind) {
                case 'M': nM++; CHECK(x.len == stride && x.off == (uint32_t) n_exp && x.dur_us == 3); break;
                case 'E': nE++; CHECK(x.len == stride && x.evn >= 1); break;
                case 'H': nH++; break;
                case 'L': nL++; CHECK(x.entry < (uint32_t) n_exp && x.off + x.len <= stride);
                          if (x.flags & 2) { vt_hits++; vt_hit_bytes += x.len; } break;
                case 'T': nT++; break;
                default: break;
            }
        }
        printf("trace %s the store: %zu records: M %llu E %llu H %llu L %llu (store hits %llu, %.1f MiB) T %llu | tier "
               "evictions %llu hits %llu\n", with ? "with" : "without", recs.size(), (unsigned long long) nM,
               (unsigned long long) nE, (unsigned long long) nH, (unsigned long long) nL, (unsigned long long) vt_hits,
               vt_hit_bytes / 1048576.0, (unsigned long long) nT, (unsigned long long) evictions, (unsigned long long) hits);
        CHECK(nM == 1);
        CHECK(nE == evictions);
        CHECK(nT == 300);
        CHECK(nH == hits);                 // ensure() hits + read() hits per expert piece
        CHECK(nL >= misses);               // every miss loaded into a slot asks the store; B1 pieces add theirs
        CHECK(with ? vt_hits > 0 : vt_hits == 0);
        if (keep && *keep) {
            printf("trace kept: %s\n", tpath.c_str());
        } else {
            unlink(tpath.c_str());
        }
    }
    unsetenv("LLAMA_MOE_VTIER_TRACE");
    unsetenv("LLAMA_MOE_VTIER");
    munmap(map, bytes.size());
    close(fd);
}

int main() {
    test_store();
    test_rate();

    const char * tmp = getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/test-moe-vtier-XXXXXX";
    std::vector<char> name(path.begin(), path.end());
    name.push_back('\0');
    const int wfd = mkstemp(name.data());
    CHECK(wfd >= 0);
    const size_t head = 777, stride = (1u << 20) + 4100;
    const int64_t n_exp = 40;
    std::vector<char> bytes(head + stride * (size_t) n_exp + 3000);
    fill(bytes, 1337);
    CHECK(write(wfd, bytes.data(), bytes.size()) == (ssize_t) bytes.size());
    close(wfd);
    test_tier(name.data(), bytes, head, stride, n_exp);
    test_trace(name.data(), bytes, head, stride, n_exp);
    unlink(name.data());

    if (n_fail) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("all vtier checks passed\n");
    return 0;
}
