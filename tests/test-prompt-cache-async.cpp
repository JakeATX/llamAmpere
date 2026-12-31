// Unit tests of the asynchronous prompt-cache disk tier (LLAMA_CACHE_DISK_ASYNC), CPU only, no model:
//   part 1: the queue and rate limit of server-prompt-cache-async.h with a fake store
//           (no files): bounded queue, ordering, completion hand-back, read priority, shutdown drain / drop, failure;
//   part 2: the same layer over the real disk tier in a temp directory: atomic rename (no half-written entry is
//           ever indexed or readable), eviction races with the same key, the scan-before-commit race, limit and
//           cache-ram accounting, queue-full fallback, pending-write wait;
//   part 3 (T20-SAVEQ): a full queue does not block the main loop: soft cap, slow writer, stress.

#include "server-prompt-cache-disk.h"
#include "server-prompt-cache-async.h"
#include "server-task.h"

#include "common.h"
#include "ggml.h"
#include "log.h"
#include "mtmd.h"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <iterator>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

static int n_fail = 0;
static int n_pass = 0;

#define CHECK(cond) do { \
    if (cond) { n_pass++; } else { n_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static const uint64_t GiB = 1024ull*1024*1024;
static const uint64_t MiB = 1024ull*1024;

// poll `pred` for up to `ms` milliseconds
template <class F> static bool wait_for(F pred, int ms = 5000) {
    for (int i = 0; i < ms; ++i) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(1ms);
    }
    return pred();
}

//
// part 1: fake store
//

struct fake_payload {
    int  id = 0;
    bool fail = false;
    bool throws = false;
};
struct fake_meta {
    int id = 0;
};

// a one-shot gate the fake writer blocks on
struct gate {
    std::mutex m;
    std::condition_variable cv;
    bool open = false;
    void wait() { std::unique_lock<std::mutex> l(m); cv.wait(l, [&]{ return open; }); }
    void release() { { std::lock_guard<std::mutex> l(m); open = true; } cv.notify_all(); }
};

static void test_rate_limiter() {
    int64_t now = 1000000;
    std::vector<int64_t> sleeps;
    pc_async::rate_limiter rl(1000.0, 0, [&]() { return now; }, [&](int64_t us) { sleeps.push_back(us); now += us; });

    // 500 bytes at 1000 B/s = 0.5 s
    int64_t waited = rl.acquire(500);
    CHECK(waited == 500000);
    // the next 500 bytes right after: the 0.5 s of debt is cleared, 0.5 s more
    waited = rl.acquire(500);
    CHECK(waited == 500000);
    // an idle gap resets the debt: 2 s later nothing is owed
    now += 2000000;
    waited = rl.acquire(100);
    CHECK(waited == 100000);

    // unlimited
    rl.set_rate(0.0);
    CHECK(rl.acquire(1u << 30) == 0);

    // burst: a quarter second of data ahead of the rate is free
    now = 5000000;
    pc_async::rate_limiter rb(1000.0, 250000, [&]() { return now; }, [&](int64_t us) { now += us; });
    CHECK(rb.acquire(200) == 0);      // 0.2 s of data, inside the burst
    CHECK(rb.acquire(300) == 250000); // 0.5 s owed in total, 0.25 s of it free

    // cancel cuts the wait
    int64_t now2 = 0;
    pc_async::rate_limiter rc(100.0, 0, [&]() { return now2; }, [&](int64_t us) { now2 += us; });
    int calls = 0;
    waited = rc.acquire(100000, [&]() { return ++calls > 3; }); // 1000 s owed
    CHECK(waited == 3 * 20000);
}

static void test_writer_queue() {
    gate g, g4;
    std::mutex m;
    std::vector<int> order;
    pc_async::spill_writer<fake_payload, fake_meta> w([&](fake_payload & p, const fake_meta &, decltype(w) &) {
        if (p.id == 1) {
            g.wait(); // the first job holds the thread
        }
        if (p.id == 4) {
            g4.wait();
        }
        if (p.throws) {
            throw std::runtime_error("boom");
        }
        std::lock_guard<std::mutex> l(m);
        order.push_back(p.id);
        return !p.fail;
    }, /*cap*/ 100);

    uint64_t id1 = 0, id2 = 0;
    CHECK(w.submit(fake_payload{1}, fake_meta{1}, 60, &id1));
    CHECK(w.pending_bytes() == 60);
    // 60 + 60 > 100: rejected, payload untouched, nothing queued
    fake_payload rejected{2};
    CHECK(!w.submit(std::move(rejected), fake_meta{2}, 60));
    CHECK(w.n_rejected_full() == 1);
    CHECK(w.pending_jobs() == 1);
    CHECK(w.submit(fake_payload{3}, fake_meta{3}, 30, &id2)); // fits: 90 <= 100
    CHECK(w.pending_bytes() == 90);

    // the running job is still pending (and visible to a lookup)
    size_t seen = 0;
    w.for_each_pending([&](uint64_t, const fake_meta &, uint64_t) { seen++; });
    CHECK(seen == 2);

    std::vector<decltype(w)::result> done;
    w.poll(done);
    CHECK(done.empty());

    g.release();
    w.wait(id2);
    w.poll(done);
    CHECK(done.size() == 2);
    CHECK(done.size() == 2 && done[0].id == id1 && done[1].id == id2); // in submission order
    CHECK(done.size() == 2 && done[0].meta.id == 1 && done[0].ok && done[1].ok);
    CHECK(w.pending_bytes() == 0);

    // an empty queue accepts one job larger than the cap
    CHECK(w.submit(fake_payload{4}, fake_meta{4}, 5000));
    CHECK(!w.submit(fake_payload{5}, fake_meta{5}, 1)); // 5000 + 1 > 100
    g4.release();
    w.drain();
    done.clear();
    w.poll(done);
    CHECK(done.size() == 1);

    // failure and exception come back as ok = false, the thread survives
    CHECK(w.submit(fake_payload{6, true, false}, fake_meta{6}, 1));
    CHECK(w.submit(fake_payload{7, false, true}, fake_meta{7}, 1));
    CHECK(w.submit(fake_payload{8}, fake_meta{8}, 1));
    w.drain();
    done.clear();
    w.poll(done);
    CHECK(done.size() == 3);
    CHECK(done.size() == 3 && !done[0].ok && !done[1].ok && done[2].ok);

    // wait() on an unknown id returns at once
    w.wait(99999);
    CHECK(true);
}

static void test_writer_stop() {
    // stop(false) finishes every queued job
    {
        std::atomic<int> n{0};
        pc_async::spill_writer<fake_payload, fake_meta> w([&](fake_payload &, const fake_meta &, decltype(w) &) {
            std::this_thread::sleep_for(5ms);
            n++;
            return true;
        }, 1000, /*bytes_per_s*/ 1.0 /* absurdly slow: stop must lift the limit */);
        for (int i = 0; i < 5; ++i) {
            CHECK(w.submit(fake_payload{i}, fake_meta{i}, 10));
        }
        w.stop(false);
        CHECK(n == 5);
        std::vector<decltype(w)::result> done;
        w.poll(done);
        CHECK(done.size() == 5);
        // no more submits after stop
        CHECK(!w.submit(fake_payload{9}, fake_meta{9}, 10));
        w.stop(false); // idempotent
    }
    // stop(true) aborts the running job and abandons the queued ones, all reported back
    {
        std::atomic<bool> started{false};
        std::atomic<int>  finished{0};
        pc_async::spill_writer<fake_payload, fake_meta> w([&](fake_payload &, const fake_meta &, decltype(w) & self) {
            started = true;
            while (!self.aborting()) {
                std::this_thread::sleep_for(1ms);
            }
            finished++;
            return false;
        }, 1000);
        CHECK(w.submit(fake_payload{1}, fake_meta{1}, 10));
        CHECK(w.submit(fake_payload{2}, fake_meta{2}, 10));
        CHECK(w.submit(fake_payload{3}, fake_meta{3}, 10));
        CHECK(wait_for([&]() { return started.load(); }));
        w.stop(true);
        CHECK(finished == 1);
        std::vector<decltype(w)::result> done;
        w.poll(done);
        CHECK(done.size() == 3);
        int abandoned = 0;
        for (auto & r : done) {
            abandoned += r.abandoned ? 1 : 0;
            CHECK(!r.ok);
        }
        CHECK(abandoned == 2);
        CHECK(w.pending_bytes() == 0);
    }
    // destroying a writer that never started a thread
    {
        pc_async::spill_writer<fake_payload, fake_meta> w([](fake_payload &, const fake_meta &, decltype(w) &) { return true; }, 10);
        CHECK(w.pending_jobs() == 0);
    }
}

static void test_writer_read_priority() {
    std::atomic<bool> reading{true};
    std::atomic<int64_t> t_paced_us{0};
    pc_async::spill_writer<fake_payload, fake_meta> w([&](fake_payload &, const fake_meta &, decltype(w) & self) {
        const int64_t t0 = pc_async::steady_us();
        self.pace(1);
        t_paced_us = pc_async::steady_us() - t0;
        return true;
    }, 1000);
    w.set_read_busy([&]() { return reading.load(); }, /*cap*/ 60000);
    uint64_t idw = 0;
    CHECK(w.submit(fake_payload{1}, fake_meta{1}, 1, &idw));
    w.wait(idw); // (drain() would lift the pauses)
    // a read in progress holds the write back, but only up to the cap (no starvation)
    CHECK(t_paced_us.load() >= 55000);
    CHECK(t_paced_us.load() < 1000000);

    reading = false;
    CHECK(w.submit(fake_payload{2}, fake_meta{2}, 1, &idw));
    w.wait(idw);
    CHECK(t_paced_us.load() < 30000);
}

static void test_writer_expedite() {
    std::mutex m;
    std::vector<int> order;
    pc_async::spill_writer<fake_payload, fake_meta> w([&](fake_payload & p, const fake_meta &, decltype(w) & self) {
        for (int i = 0; i < 10; ++i) {
            self.pace(1000); // 10 KB per job at 1 KB/s: 10 s each unless the limit is lifted
        }
        std::lock_guard<std::mutex> l(m);
        order.push_back(p.id);
        return true;
    }, 1u << 20, /*bytes_per_s*/ 1000.0);
    uint64_t id1 = 0, id2 = 0, id3 = 0;
    CHECK(w.submit(fake_payload{1}, fake_meta{1}, 10, &id1));
    CHECK(w.submit(fake_payload{2}, fake_meta{2}, 10, &id2));
    CHECK(w.submit(fake_payload{3}, fake_meta{3}, 10, &id3));
    std::this_thread::sleep_for(50ms); // job 1 is running (and rate limited)
    const int64_t t0 = pc_async::steady_us();
    w.wait_expedited(id3);
    CHECK(pc_async::steady_us() - t0 < 3000000);
    {
        std::lock_guard<std::mutex> l(m);
        // the running job finished first, then the expedited one jumped ahead of job 2
        CHECK(order.size() >= 2 && order[0] == 1 && order[1] == 3);
    }
    w.drain(); // drain lifts the limit too
    CHECK(pc_async::steady_us() - t0 < 6000000);
    std::vector<decltype(w)::result> done;
    w.poll(done);
    CHECK(done.size() == 3);
    w.wait_expedited(99999); // unknown id: returns at once
    CHECK(true);
}

// M1: the server's queue never holds more than its cap (an entry above it is not queued)
static void test_writer_strict_cap() {
    pc_async::spill_writer<fake_payload, fake_meta> w([](fake_payload &, const fake_meta &, decltype(w) &) { return true; }, 100, 0.0, /*single_job_max*/ 0);
    CHECK(!w.submit(fake_payload{1}, fake_meta{1}, 101));
    CHECK(w.submit(fake_payload{2}, fake_meta{2}, 100));
    w.drain();
}

// N1: an empty queue takes ONE job above the cap (up to single_job_max); a second one waits / falls back
static void test_writer_single_job() {
    gate g;
    pc_async::spill_writer<fake_payload, fake_meta> w([&](fake_payload &, const fake_meta &, decltype(w) &) { g.wait(); return true; },
            100, 0.0, /*single_job_max*/ 1000);
    CHECK(!w.submit(fake_payload{1}, fake_meta{1}, 1001));   // above single_job_max
    CHECK(w.submit(fake_payload{2}, fake_meta{2}, 900));     // empty queue: above the cap but allowed
    CHECK(!w.submit(fake_payload{3}, fake_meta{3}, 50));     // not empty: 950 > 100
    g.release();
    w.drain();
}

// T20-SAVEQ: the soft cap and the pull of not-yet-started jobs (fake store)
static void test_writer_soft_cap() {
    gate g;
    pc_async::spill_writer<fake_payload, fake_meta> w([&](fake_payload & p, const fake_meta &, decltype(w) &) {
        if (p.id == 1) {
            g.wait();
        }
        return true;
    }, /*cap*/ 100, 0.0, /*single_max*/ 80);
    w.set_soft_overshoot(true);
    uint64_t pend = 0;
    bool over = true;
    CHECK(w.submit(fake_payload{1}, fake_meta{1}, 60, nullptr, &pend, &over));  // empty queue
    CHECK(pend == 60 && !over);
    CHECK(!w.submit(fake_payload{9}, fake_meta{9}, 90)); // below the cap of 100, but above single_max = 80: not taken over it
    CHECK(w.submit(fake_payload{2}, fake_meta{2}, 60, nullptr, &pend, &over));  // 120 > 100 but the queue (60) is below its cap: over by one job
    CHECK(over && pend == 120);                          // the count is taken under the queue's lock
    CHECK(w.pending_bytes() == 120);
    CHECK(!w.submit(fake_payload{3}, fake_meta{3}, 1)); // 120 >= cap: now full
    CHECK(w.n_rejected_full() == 2);
    g.release();
    w.drain();

    // a job above min(single_max, cap) never goes over the cap through the soft rule
    gate g2;
    pc_async::spill_writer<fake_payload, fake_meta> w2([&](fake_payload & p, const fake_meta &, decltype(w2) &) {
        if (p.id == 1) {
            g2.wait();
        }
        return true;
    }, /*cap*/ 100, 0.0, /*single_max*/ 1000);
    w2.set_soft_overshoot(true);
    CHECK(w2.submit(fake_payload{1}, fake_meta{1}, 10));
    CHECK(!w2.submit(fake_payload{2}, fake_meta{2}, 150)); // 150 > cap: not taken by the soft rule
    CHECK(w2.submit(fake_payload{3}, fake_meta{3}, 95));   // 105 > 100, 95 <= cap: taken
    g2.release();
    w2.drain();

    // an empty queue takes one job of more than twice the cap (single_max), then nothing more: the bound is max(single_max, cap + min(cap, single_max))
    gate g5;
    pc_async::spill_writer<fake_payload, fake_meta> w5([&](fake_payload & p, const fake_meta &, decltype(w5) &) {
        if (p.id == 1) {
            g5.wait();
        }
        return true;
    }, /*cap*/ 100, 0.0, /*single_max*/ 1000);
    w5.set_soft_overshoot(true);
    CHECK(w5.submit(fake_payload{1}, fake_meta{1}, 450));   // empty queue, 4.5 x the cap
    CHECK(w5.pending_bytes() == 450);
    CHECK(!w5.submit(fake_payload{2}, fake_meta{2}, 1)); // at or above the cap: nothing more
    g5.release();
    w5.drain();

    // soft cap off (the default): the strict rule, no overshoot
    gate g3;
    pc_async::spill_writer<fake_payload, fake_meta> w3([&](fake_payload & p, const fake_meta &, decltype(w3) &) {
        if (p.id == 1) {
            g3.wait();
        }
        return true;
    }, 100, 0.0, 80);
    CHECK(w3.submit(fake_payload{1}, fake_meta{1}, 60));
    CHECK(!w3.submit(fake_payload{2}, fake_meta{2}, 60));
    g3.release();
    w3.drain();
}

// n4: time skipped by an expedited wait is not paid back by the next job
static void test_rate_forgive() {
    int64_t now = 0;
    pc_async::rate_limiter rl(1000.0, 0, [&]() { return now; }, [&](int64_t us) { now += us; });
    CHECK(rl.acquire(5000, []() { return true; }) == 0); // an expedited wait: nothing slept, but 5 s of debt was booked
    rl.forgive();
    CHECK(rl.acquire(500) == 500000); // forgiven: only this chunk's time (without forgive() this is 5.5 s)
    pc_async::rate_limiter ro(1000.0, 0, [&]() { return now; }, [&](int64_t us) { now += us; });
    CHECK(ro.acquire(5000, []() { return true; }) == 0);
    CHECK(ro.acquire(500) == 5500000);                    // control: the debt IS paid back without forgive()
}

//
// part 2: real disk tier
//

struct entry_data {
    llama_tokens tokens;
    std::vector<uint8_t> main, drft, spec;
    std::list<common_prompt_checkpoint> ckpts;
};

static entry_data make_entry(int id, size_t n_tokens, size_t main_bytes, int n_ckpt = 1) {
    entry_data e;
    for (size_t i = 0; i < n_tokens; ++i) {
        e.tokens.push_back((llama_token) (id * 100000 + i));
    }
    e.main.resize(main_bytes);
    for (size_t i = 0; i < main_bytes; ++i) {
        e.main[i] = (uint8_t) (i * 31 + id);
    }
    e.drft.resize(main_bytes / 8 + 3);
    for (size_t i = 0; i < e.drft.size(); ++i) {
        e.drft[i] = (uint8_t) (i * 7 + id);
    }
    e.spec = std::vector<uint8_t>(31, (uint8_t) id);
    for (int c = 0; c < n_ckpt; ++c) {
        common_prompt_checkpoint ck;
        ck.n_tokens = 10 + c;
        ck.id_task  = c;
        ck.pos_min  = c;
        ck.pos_max  = 100 + c;
        ck.data_tgt = std::vector<uint8_t>(1000 + c, (uint8_t) (id + c));
        ck.data_dft = std::vector<uint8_t>(17, (uint8_t) c);
        ck.data_spec = std::vector<uint8_t>(13 + c, (uint8_t) (id + c));
        e.ckpts.push_back(std::move(ck));
    }
    return e;
}

// a prefix of an entry with the same state bytes (the entry a conversation had earlier)
static entry_data prefix_of(const entry_data & e, size_t n_tokens) {
    entry_data p = e;
    p.tokens.resize(n_tokens);
    return p;
}

static bool same(const server_prompt_disk_record & r, const entry_data & e) {
    if (r.tokens != e.tokens || r.main != e.main || r.drft != e.drft || r.spec != e.spec || r.checkpoints.size() != e.ckpts.size()) {
        return false;
    }
    auto a = r.checkpoints.begin();
    auto b = e.ckpts.begin();
    for (; a != r.checkpoints.end(); ++a, ++b) {
        if (a->n_tokens != b->n_tokens || a->id_task != b->id_task || a->pos_min != b->pos_min || a->pos_max != b->pos_max ||
            a->data_tgt != b->data_tgt || a->data_dft != b->data_dft || a->data_spec != b->data_spec) {
            return false;
        }
    }
    return true;
}

static size_t count_files(const std::string & dir, const char * suffix) {
    size_t n = 0;
    for (const auto & de : fs::directory_iterator(dir)) {
        const std::string name = de.path().filename().string();
        if (name.size() >= strlen(suffix) && name.compare(name.size() - strlen(suffix), strlen(suffix), suffix) == 0) {
            n++;
        }
    }
    return n;
}

static void open_tier(server_prompt_disk_tier & t, const std::string & dir, size_t limit) {
    t.space_fn = [](const std::string &, uint64_t & cap, uint64_t & avail) { cap = 1000*GiB; avail = 900*GiB; return true; };
    std::string err;
    const bool ok = t.open(dir, "model=async;", limit, err);
    if (!ok) {
        fprintf(stderr, "open failed: %s\n", err.c_str());
    }
    CHECK(ok);
}

static std::list<server_prompt_disk_entry>::iterator find_entry(server_prompt_disk_tier & t, const llama_tokens & tokens) {
    for (auto it = t.entries.begin(); it != t.entries.end(); ++it) {
        if (it->match && it->tokens == tokens) {
            return it;
        }
    }
    return t.entries.end();
}

static bool spill(server_prompt_disk_async & a, entry_data e, size_t ram_budget = SIZE_MAX) {
    server_prompt_disk_async::spill_payload p;
    p.main        = std::move(e.main);
    p.drft        = std::move(e.drft);
    p.spec        = std::move(e.spec);
    p.checkpoints = std::move(e.ckpts);
    return a.spill(std::move(e.tokens), 0, std::move(p), ram_budget);
}

static server_prompt_disk_async::config cfg_default() {
    server_prompt_disk_async::config c;
    c.queue_bytes = 1ull << 30;
    return c;
}

// the temp file is visible while a write runs, the final file and the index entry only after it is complete
static void test_atomic_rename(const std::string & root) {
    const std::string dir = root + "/atomic";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);

    auto c = cfg_default();
    c.bytes_per_s = 2.0 * MiB; // 6 MiB takes ~2 s: long enough to look at the directory in the middle
    server_prompt_disk_async a(t, c);

    const entry_data e = make_entry(1, 200, 6 * MiB, 2);
    const entry_data keep = e;
    CHECK(spill(a, e));
    CHECK(a.pending_spill_bytes() > 6 * MiB);

    // mid-write: a temp file, no final file, nothing indexed (so nothing can be read half-written)
    CHECK(wait_for([&]() { return count_files(dir, ".tmp") == 1; }));
    CHECK(count_files(dir, ".bin") == 0);
    a.poll();
    CHECK(t.entries.empty());
    // even a rescan of the directory (another request's make-room) indexes nothing
    t.enforce_limit();
    CHECK(t.entries.empty());
    CHECK(t.inflight_bytes > 6 * MiB);

    CHECK(wait_for([&]() { return a.pending_spill_bytes() == 0; }, 15000)); // at the rate limit (drain() would lift it)
    a.poll();
    CHECK(count_files(dir, ".tmp") == 0);
    CHECK(count_files(dir, ".bin") == 1);
    CHECK(t.entries.size() == 1);
    CHECK(t.inflight_bytes == 0);
    auto it = find_entry(t, keep.tokens);
    CHECK(it != t.entries.end());
    server_prompt_disk_record r;
    CHECK(it != t.entries.end() && t.read(it, r));
    CHECK(same(r, keep)); // bit-exact against the data given at spill time
    CHECK(a.n_spill_async == 1);
    CHECK(a.us_spill_write > 1000000);   // the rate limit really paced the writer thread
    CHECK(a.us_spill_main < 500000);     // while the owner thread only queued it
}

static void test_dedupe_and_supersede(const std::string & root) {
    const std::string dir = root + "/supersede";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    server_prompt_disk_async a(t, cfg_default());

    const entry_data big = make_entry(2, 400, 300000, 2);
    const entry_data small = prefix_of(big, 100);

    // the same prompt twice, then a prefix of it while the first is still pending: queued once
    CHECK(spill(a, big));
    CHECK(spill(a, big));
    CHECK(spill(a, small));
    a.drain();
    CHECK(count_files(dir, ".bin") == 1);
    CHECK(a.n_spill_async == 1);
    // a prefix after it is on disk: nothing written
    CHECK(spill(a, small));
    a.drain();
    CHECK(count_files(dir, ".bin") == 1);

    // shorter first, then longer: the shorter is superseded once the longer is on disk
    const std::string dir2 = root + "/supersede2";
    server_prompt_disk_tier t2;
    open_tier(t2, dir2, 0);
    server_prompt_disk_async a2(t2, cfg_default());
    CHECK(spill(a2, small));
    a2.drain();
    CHECK(t2.entries.size() == 1);
    CHECK(spill(a2, big));
    a2.drain();
    CHECK(t2.entries.size() == 1);
    CHECK(count_files(dir2, ".bin") == 1);
    CHECK(find_entry(t2, big.tokens) != t2.entries.end());

    // both pending at once, the longer finishing first is not possible with one writer thread, but a
    // longer entry written by ANOTHER path (the synchronous tier) before the shorter commits makes the shorter redundant
    const std::string dir3 = root + "/supersede3";
    server_prompt_disk_tier t3;
    open_tier(t3, dir3, 0);
    auto c3 = cfg_default();
    c3.bytes_per_s = 8.0 * MiB;
    server_prompt_disk_async a3(t3, c3);
    const entry_data slow_small = make_entry(3, 100, 5 * MiB);
    CHECK(spill(a3, slow_small));
    const entry_data slow_big = [&]() { entry_data b = slow_small; for (int i = 0; i < 50; ++i) { b.tokens.push_back(300000 + 5000 + i); } return b; }();
    CHECK(t3.write(slow_big.tokens, slow_big.main, slow_big.drft, slow_big.ckpts, slow_big.spec)); // sync write lands first
    a3.drain();
    CHECK(t3.entries.size() == 1);
    CHECK(count_files(dir3, ".bin") == 1);
    CHECK(find_entry(t3, slow_big.tokens) != t3.entries.end());
    CHECK(t3.inflight_bytes == 0);
}

// scan (any make-room / enforce_limit) can index the finished file before the owner polls it: commit must not
// duplicate it nor supersede itself
static void test_scan_before_commit(const std::string & root) {
    const std::string dir = root + "/scanrace";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    server_prompt_disk_async a(t, cfg_default());
    const entry_data e = make_entry(4, 50, 200000);
    CHECK(spill(a, e));
    CHECK(wait_for([&]() { return count_files(dir, ".bin") == 1; }));
    t.enforce_limit(); // rescans: finds the file the writer just renamed in
    CHECK(t.entries.size() == 1);
    a.drain(); // commit: the entry exists already
    CHECK(t.entries.size() == 1);
    CHECK(count_files(dir, ".bin") == 1);
    server_prompt_disk_record r;
    auto it = find_entry(t, e.tokens);
    CHECK(it != t.entries.end() && t.read(it, r) && same(r, e));
    CHECK(t.inflight_bytes == 0);
}

// the evicted entry's disk file is removed (FIFO make-room, another server) while the same key is spilled again
static void test_eviction_race_same_key(const std::string & root) {
    const std::string dir = root + "/evictrace";
    server_prompt_disk_tier t;
    // limit holds one entry of ~600 KB but not two
    open_tier(t, dir, 1000000);
    server_prompt_disk_async a(t, cfg_default());

    const entry_data a1 = make_entry(5, 300, 500000);
    const entry_data b1 = make_entry(6, 300, 500000);
    CHECK(spill(a, a1));
    a.drain();
    CHECK(t.entries.size() == 1);
    // spilling b makes room by removing a (the oldest); same key a is spilled again right after
    CHECK(spill(a, b1));
    CHECK(spill(a, a1)); // a1's own file is being removed or gone: it has to be written again, not skipped as "on disk"
    a.drain();
    CHECK(t.size() <= 1000000);
    CHECK(count_files(dir, ".bin") == t.entries.size());
    t.unlink_wait(); // replaced files are renamed to .tmp and deleted in the background
    CHECK(count_files(dir, ".tmp") == 0);
    CHECK(t.inflight_bytes == 0);
    // the newest write is on disk and readable
    auto it = find_entry(t, a1.tokens);
    server_prompt_disk_record r;
    CHECK(it != t.entries.end() && t.read(it, r) && same(r, a1));
}

// writes in flight together count against the limit: the directory never ends above it
static void test_limit_with_inflight(const std::string & root) {
    const std::string dir = root + "/limit";
    server_prompt_disk_tier t;
    open_tier(t, dir, 2 * MiB + 300000);
    auto c = cfg_default();
    c.bytes_per_s = 8.0 * MiB;
    server_prompt_disk_async a(t, c);
    for (int i = 0; i < 4; ++i) {
        CHECK(spill(a, make_entry(10 + i, 100, 1 * MiB)));
    }
    a.drain();
    CHECK(t.size() <= 2 * MiB + 300000);
    CHECK(count_files(dir, ".bin") == t.entries.size());
    CHECK(t.entries.size() == 2);
    CHECK(t.inflight_bytes == 0);
    // the newest two survived (FIFO)
    CHECK(find_entry(t, make_entry(13, 100, 1).tokens) != t.entries.end());
    CHECK(find_entry(t, make_entry(10, 100, 1).tokens) == t.entries.end());
}

// a restore (touch) of a file an in-flight write marked for removal takes the mark off: the write's commit then removes the
// least recently used entry as it is by then, not the one that was just used (the base tier orders entries by use)
static void test_touch_undooms(const std::string & root) {
    const std::string dir = root + "/touch";
    server_prompt_disk_tier t;
    open_tier(t, dir, 3 * MiB + 600000); // three entries of ~1 MiB fit, a fourth does not
    auto c = cfg_default();
    c.bytes_per_s = 2.0 * MiB; // a 1 MiB write takes half a second: the write is in flight while the restore happens
    server_prompt_disk_async a(t, c);

    const entry_data e1 = make_entry(40, 100, 1 * MiB), e2 = make_entry(41, 100, 1 * MiB), e3 = make_entry(42, 100, 1 * MiB), e4 = make_entry(43, 100, 1 * MiB);
    CHECK(spill(a, e1));
    CHECK(spill(a, e2));
    CHECK(spill(a, e3));
    a.drain();
    CHECK(t.entries.size() == 3);
    CHECK(spill(a, e4)); // e1 (the least recently used) is marked for removal, the write is queued
    CHECK(t.doomed.size() == 1);
    CHECK(find_entry(t, e1.tokens) != t.entries.end()); // still there, still readable
    auto it1 = find_entry(t, e1.tokens);
    server_prompt_disk_record r;
    CHECK(it1 != t.entries.end() && t.read(it1, r) && same(r, e1));
    t.touch(it1); // restored: in use again
    CHECK(t.doomed.empty());
    a.drain();
    // e2 went instead; e1 (used last) survived, the new entry is in, the limit holds
    CHECK(find_entry(t, e1.tokens) != t.entries.end());
    CHECK(find_entry(t, e2.tokens) == t.entries.end());
    CHECK(find_entry(t, e3.tokens) != t.entries.end());
    CHECK(find_entry(t, e4.tokens) != t.entries.end());
    CHECK(t.size() <= 3 * MiB + 600000);
    CHECK(count_files(dir, ".bin") == t.entries.size());
    CHECK(t.doomed.empty() && t.inflight_bytes == 0);
}

// deleting a replaced entry never blocks the caller; the free-space check waits for pending deletes before it skips a write
static void test_background_delete(const std::string & root) {
    const std::string dir = root + "/unlink";
    server_prompt_disk_tier t;
    open_tier(t, dir, 2 * MiB + 600000); // two entries of ~1 MiB fit, a third does not
    {
        server_prompt_disk_async a(t, cfg_default());
        std::atomic<bool> hold{true};
        std::atomic<int>  n_deleted{0};
        a.before_unlink = [&](const std::string &) {
            while (hold.load()) { pc_async::real_sleep_us(1000); }
            n_deleted++;
        };
        const entry_data e1 = make_entry(50, 100, 1 * MiB), e2 = make_entry(51, 100, 1 * MiB), e3 = make_entry(52, 100, 1 * MiB), e4 = make_entry(53, 100, 1 * MiB);
        CHECK(spill(a, e1));
        CHECK(spill(a, e2));
        a.drain();
        CHECK(spill(a, e3));
        a.drain(); // commits e3 and drops e1 while its delete is held: this returns
        CHECK(n_deleted.load() == 0);
        CHECK(find_entry(t, e1.tokens) == t.entries.end());
        CHECK(count_files(dir, ".bin") == 2);
        CHECK(count_files(dir, ".tmp") == 1); // e1, renamed, still there

        // the disk looks full until the held delete finishes
        const auto space0 = t.space_fn;
        t.space_fn = [&](const std::string &, uint64_t & cap, uint64_t & avail) {
            cap   = 1ull << 40;
            avail = n_deleted.load() > 0 ? cap : 0;
            return true;
        };
        std::thread release([&]() { pc_async::real_sleep_us(50000); hold.store(false); });
        const size_t skips0 = t.n_guard_skips;
        CHECK(spill(a, e4));
        release.join();
        CHECK(t.n_guard_skips == skips0);
        CHECK(t.entries.size() == 2);         // the spill rescanned the directory: the renamed file is never indexed again
        t.space_fn = space0;
        a.drain();
        CHECK(find_entry(t, e4.tokens) != t.entries.end());
        a.shutdown();
        CHECK(n_deleted.load() == 2);
        CHECK(count_files(dir, ".tmp") == 0);
        CHECK(count_files(dir, ".bin") == 2);
        CHECK(!t.unlink_later && !t.unlink_wait);
    }
}

// the quota under in-flight writes: the async tier keeps at least what the synchronous tier keeps (the first GPU
// re-test lost three whole sessions to victims removed at submit time instead of at commit)
static void test_committed_matches_sync(const std::string & root) {
    const uint64_t limit = 4 * MiB + 600000; // 4 entries of 1 MiB fit, a 5th does not
    server_prompt_disk_tier ts, ta;
    open_tier(ts, root + "/quota_sync", limit);
    open_tier(ta, root + "/quota_async", limit);
    auto c = cfg_default();
    c.bytes_per_s = 4.0 * MiB; // a 1 MiB write takes a quarter second: every spill is still in flight when the next is queued
    server_prompt_disk_async a(ta, c);

    std::vector<llama_tokens> sent;
    for (int i = 0; i < 9; ++i) {
        entry_data e = make_entry(200 + i, 100, 1 * MiB);
        sent.push_back(e.tokens);
        CHECK(ts.write(e.tokens, e.main, e.drft, e.ckpts, e.spec));
        CHECK(spill(a, e));
        // the async tier has indexed the first n_done spills; the rest are in flight (the latest ones)
        const size_t n_inflight = (size_t) (i + 1) - (size_t) (a.n_spill_async + a.n_spill_sync_fallback);
        for (const auto & se : ts.entries) {
            if (!se.match) { continue; }
            bool committed = find_entry(ta, se.tokens) != ta.entries.end();
            bool in_flight = false;
            for (size_t k = 0; k < n_inflight; ++k) {
                in_flight = in_flight || sent[sent.size() - 1 - k] == se.tokens;
            }
            CHECK(committed || in_flight); // never evicted early: an entry the sync tier keeps is on disk or in flight
        }
        CHECK(ta.size() <= limit + (uint64_t) n_inflight * (1 * MiB + 1000)); // a transient overshoot is only in-flight bytes
    }
    a.drain();
    CHECK(ta.inflight_bytes == 0);
    CHECK(ta.size() <= limit);
    CHECK(ta.entries.size() == ts.entries.size());
    for (const auto & se : ts.entries) {
        CHECK(find_entry(ta, se.tokens) != ta.entries.end());
    }
    CHECK(count_files(root + "/quota_async", ".bin") == ta.entries.size());

    // a longer prompt supersedes its prefix: the async tier then keeps at least what the synchronous tier keeps
    server_prompt_disk_tier ts2, ta2;
    open_tier(ts2, root + "/quota2_sync", limit);
    open_tier(ta2, root + "/quota2_async", limit);
    server_prompt_disk_async a2(ta2, c);
    const entry_data base = make_entry(300, 200, 1 * MiB);
    std::vector<entry_data> seq = { base, make_entry(301, 100, 1 * MiB), make_entry(302, 100, 1 * MiB), make_entry(303, 100, 1 * MiB),
        prefix_of(base, 150), make_entry(304, 100, 1 * MiB), make_entry(305, 100, 1 * MiB) };
    entry_data longer = base;
    for (int i = 0; i < 40; ++i) { longer.tokens.push_back(9000 + i); }
    seq.push_back(longer);
    seq.push_back(make_entry(306, 100, 1 * MiB));
    for (const auto & e : seq) {
        CHECK(ts2.write(e.tokens, e.main, e.drft, e.ckpts, e.spec));
        CHECK(spill(a2, e));
    }
    a2.drain();
    CHECK(ta2.size() <= limit);
    for (const auto & se : ts2.entries) {
        CHECK(find_entry(ta2, se.tokens) != ta2.entries.end()); // everything the flag-off tier kept is kept
    }
    CHECK(ta2.entries.size() >= ts2.entries.size());
}

// the queue holds at most queue_bytes; beyond that the write is synchronous (no data lost, RAM bounded)
static void test_queue_full_fallback(const std::string & root) {
    const std::string dir = root + "/full";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.queue_bytes = 3 * MiB;
    c.bytes_per_s = 4.0 * MiB;
    server_prompt_disk_async a(t, c);
    CHECK(spill(a, make_entry(20, 100, 2 * MiB))); // queued (empty queue)
    CHECK(spill(a, make_entry(21, 100, 2 * MiB))); // 2 + 2 > 3 MiB: written here, synchronously
    CHECK(a.n_spill_sync_fallback == 1);
    CHECK(count_files(dir, ".bin") >= 1);
    a.drain();
    CHECK(t.entries.size() == 2);
    CHECK(t.inflight_bytes == 0);
    CHECK(count_files(dir, ".tmp") == 0);
    CHECK(a.pending_spill_bytes() == 0);
}

// a load whose best hit is a write still in the queue waits for it
static void test_settle_for(const std::string & root) {
    const std::string dir = root + "/settle";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.bytes_per_s = 4.0 * MiB;
    server_prompt_disk_async a(t, c);

    const entry_data e = make_entry(30, 200, 3 * MiB);
    CHECK(spill(a, e));
    CHECK(t.entries.empty());

    // an unrelated prompt does not wait
    llama_tokens other(100, 77);
    const int64_t t0 = ggml_time_us();
    a.settle_for(other, -1.0f, -1.0f, 0, nullptr);
    CHECK(ggml_time_us() - t0 < 200000);
    CHECK(a.n_spill_waited == 0);

    // a prompt that continues the queued one waits and then finds it indexed
    llama_tokens next = e.tokens;
    for (int i = 0; i < 20; ++i) { next.push_back(42); }
    a.settle_for(next, -1.0f, -1.0f, 0, nullptr);
    CHECK(a.n_spill_waited == 1);
    CHECK(find_entry(t, e.tokens) != t.entries.end());

    // a slot that already holds more of the prompt than the queued entry does not wait either
    const entry_data e2 = make_entry(31, 200, 3 * MiB);
    CHECK(spill(a, e2));
    llama_tokens next2 = e2.tokens;
    next2.push_back(1);
    a.settle_for(next2, 1.0f, 1.0f, 0, nullptr);
    CHECK(a.n_spill_waited == 1);
    a.drain();
}

static void test_single_entry_above_cap(const std::string & root) {
    const std::string dir = root + "/single";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.queue_bytes = 1 * MiB;
    c.single_max  = 8 * MiB;
    c.bytes_per_s = 2.0 * MiB;
    server_prompt_disk_async a(t, c);
    CHECK(spill(a, make_entry(95, 100, 3 * MiB)));
    CHECK(a.n_spill_sync_fallback == 0 && a.pending_spill_bytes() > 3 * MiB);
    CHECK(spill(a, make_entry(96, 100, 3 * MiB))); // queue not empty: synchronous
    CHECK(a.n_spill_sync_fallback == 1);
    a.drain();
    CHECK(t.entries.size() == 2);
    CHECK(a.summary().find("1 sync fallback") != std::string::npos);
}

// the queue cap is strict without single_max: an entry above it is written synchronously
static void test_queue_cap_sync(const std::string & root) {
    const std::string dir = root + "/cap";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.queue_bytes = 1 * MiB;
    server_prompt_disk_async a(t, c);
    CHECK(spill(a, make_entry(91, 100, 3 * MiB))); // above the cap even with an empty queue
    CHECK(a.n_spill_sync_fallback == 1);
    CHECK(a.pending_spill_bytes() == 0);
    CHECK(t.entries.size() == 1);
    CHECK(spill(a, make_entry(92, 100, 400000)));  // fits
    CHECK(a.n_spill_sync_fallback == 1);
    a.drain();
    CHECK(t.entries.size() == 2);
}

// M2 at the tier: the main loop waits for ONE queued write, at full speed, although the limit is 0.5 MiB/s
static void test_settle_expedited(const std::string & root) {
    const std::string dir = root + "/settlefast";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.bytes_per_s = 0.5 * MiB; // 6 MiB would take ~12 s
    server_prompt_disk_async a(t, c);
    const entry_data first = make_entry(93, 100, 6 * MiB);
    const entry_data e     = make_entry(94, 200, 6 * MiB);
    CHECK(spill(a, first));
    CHECK(spill(a, e));
    std::this_thread::sleep_for(50ms);
    llama_tokens next = e.tokens;
    next.push_back(5);
    const int64_t t0 = ggml_time_us();
    a.settle_for(next, -1.0f, -1.0f, 0, nullptr);
    CHECK(ggml_time_us() - t0 < 4000000);
    CHECK(find_entry(t, e.tokens) != t.entries.end());
    // flush path: drain lifts the limit
    const int64_t t1 = ggml_time_us();
    a.drain();
    CHECK(ggml_time_us() - t1 < 4000000);
    CHECK(t.entries.size() == 2);
}

static void test_shutdown(const std::string & root) {
    const std::string dir = root + "/shutdown";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    {
        auto c = cfg_default();
        c.bytes_per_s = 1.0 * MiB; // would take 8 s: shutdown has to lift the limit, not wait it out
        server_prompt_disk_async a(t, c);
        CHECK(spill(a, make_entry(60, 100, 4 * MiB)));
        CHECK(spill(a, make_entry(61, 100, 4 * MiB)));
        const int64_t t0 = ggml_time_us();
        a.shutdown();
        CHECK(ggml_time_us() - t0 < 4000000);
        CHECK(t.entries.size() == 2); // both finished and indexed
        a.shutdown();                 // idempotent
    }
    CHECK(count_files(dir, ".tmp") == 0);
    CHECK(count_files(dir, ".bin") == 2);
    CHECK(t.inflight_bytes == 0);

    // destruction drains too
    {
        server_prompt_disk_async a(t, cfg_default());
        CHECK(spill(a, make_entry(63, 100, 2 * MiB)));
    }
    CHECK(count_files(dir, ".tmp") == 0);
    CHECK(count_files(dir, ".bin") == 3);
    CHECK(t.entries.size() == 3);
}

// the synchronous tier is unchanged: write() = prepare + write_file + commit_write, with the same files
static void test_sync_path_unchanged(const std::string & root) {
    const std::string dir = root + "/sync";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    const entry_data e = make_entry(80, 100, 100000, 2);
    CHECK(t.write(e.tokens, e.main, e.drft, e.ckpts, e.spec));
    CHECK(t.write(e.tokens, e.main, e.drft, e.ckpts, e.spec)); // already on disk: true, nothing written
    CHECK(count_files(dir, ".bin") == 1);
    CHECK(t.inflight_bytes == 0);

    // the plan's total matches the file size
    server_prompt_disk_tier::write_plan plan;
    const entry_data f = make_entry(81, 100, 100000, 2);
    CHECK(t.prepare_write(f.tokens, f.main, f.drft, f.ckpts, f.spec, {}, SIZE_MAX, nullptr, 0, false, plan) == server_prompt_disk_tier::write_prep::READY);
    CHECK(server_prompt_disk_tier::write_file(plan, f.main, f.drft, f.ckpts, f.spec, {}));
    CHECK(fs::file_size(plan.file) == plan.total);
    CHECK(t.commit_write(plan, true, 1000));
    CHECK(t.entries.size() == 2);

    // an aborted write leaves nothing behind
    const entry_data g = make_entry(82, 100, 3 * MiB);
    server_prompt_disk_tier::write_plan plan2;
    CHECK(t.prepare_write(g.tokens, g.main, g.drft, g.ckpts, g.spec, {}, SIZE_MAX, nullptr, 0, true, plan2) == server_prompt_disk_tier::write_prep::READY);
    CHECK(t.inflight_bytes == plan2.total);
    int chunks = 0;
    const bool ok = server_prompt_disk_tier::write_file(plan2, g.main, g.drft, g.ckpts, g.spec, {},
            [&](size_t) { chunks++; }, [&]() { return chunks >= 1; });
    CHECK(!ok);
    CHECK(!t.commit_write(plan2, ok, 0));
    CHECK(t.inflight_bytes == 0);
    CHECK(count_files(dir, ".tmp") == 0);
    CHECK(count_files(dir, ".bin") == 2);

    // a paced write produces the same bytes as an unpaced one
    server_prompt_disk_tier::write_plan p3, p4;
    const entry_data h = make_entry(83, 100, 9 * MiB, 2);
    CHECK(t.prepare_write(h.tokens, h.main, h.drft, h.ckpts, h.spec, {}, SIZE_MAX, nullptr, 0, false, p3) == server_prompt_disk_tier::write_prep::READY);
    p4 = p3;
    p4.file += ".copy";
    p4.tmp  += ".copy";
    size_t paced = 0;
    CHECK(server_prompt_disk_tier::write_file(p3, h.main, h.drft, h.ckpts, h.spec, {}));
    CHECK(server_prompt_disk_tier::write_file(p4, h.main, h.drft, h.ckpts, h.spec, {}, [&](size_t n) { paced += n; }));
    CHECK(paced >= 9 * MiB);
    std::ifstream f3(p3.file, std::ios::binary), f4(p4.file, std::ios::binary);
    std::string s3((std::istreambuf_iterator<char>(f3)), std::istreambuf_iterator<char>());
    std::string s4((std::istreambuf_iterator<char>(f4)), std::istreambuf_iterator<char>());
    CHECK(!s3.empty() && s3 == s4);
}

//
// T20-SAVEQ: a full queue must not block the main loop (LLAMA_CACHE_DISK_ASYNC_FULL)
//

// one slow-writer scenario, run with the older rule and the new one: the writer is held, so the queue stays full
struct fullq_result {
    int64_t  us_second = 0;       // main-loop time of the save that meets the full queue
    uint64_t n_sync = 0, n_over = 0;
    bool     second_stored = false;
    bool     restored_ok = false; // every stored entry reads back byte for byte
    size_t   n_entries = 0;
};

static fullq_result run_fullq(const std::string & dir, bool noblock) {
    fullq_result res;
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.queue_bytes = 3 * MiB;
    c.single_max  = 8 * MiB;
    c.noblock     = noblock;
    server_prompt_disk_async a(t, c);
    gate g;
    std::atomic<bool> started{false};
    a.before_write = [&](const server_prompt_disk_tier::write_plan &) { started = true; g.wait(); }; // the slow disk: the first write never ends
    a.before_sync_write = [] { std::this_thread::sleep_for(300ms); };                                     // the same slow disk for a write on the main loop

    const entry_data e1 = make_entry(60, 100, 2 * MiB);
    const entry_data e2 = make_entry(61, 100, 2 * MiB);
    CHECK(spill(a, e1));
    CHECK(wait_for([&]() { return started.load(); }));
    const int64_t t0 = ggml_time_us();
    res.second_stored = spill(a, e2); // 2 + 2 > 3 MiB: the queue is full
    res.us_second = ggml_time_us() - t0;
    res.n_sync = a.n_spill_sync_fallback;
    res.n_over = a.n_spill_overshoot;
    g.release();
    a.drain();
    res.n_entries = t.entries.size();
    res.restored_ok = true;
    for (const auto * e : { &e1, &e2 }) {
        auto it = find_entry(t, e->tokens);
        server_prompt_disk_record r;
        res.restored_ok = res.restored_ok && it != t.entries.end() && t.read(it, r) && same(r, *e);
    }
    CHECK(t.inflight_bytes == 0 && t.doomed.empty());
    CHECK(count_files(dir, ".tmp") == 0);
    return res;
}

static void test_full_queue_noblock(const std::string & root) {
    const fullq_result old_rule = run_fullq(root + "/fullq_old", false);
    const fullq_result new_rule = run_fullq(root + "/fullq_new", true);
    fprintf(stderr, "full queue, slow disk: older rule blocked the main loop %.1f ms (%" PRIu64 " sync write); new rule %.1f ms (%" PRIu64 " sync write, %" PRIu64 " saved over the cap)\n",
            old_rule.us_second / 1000.0, old_rule.n_sync, new_rule.us_second / 1000.0, new_rule.n_sync, new_rule.n_over);
    // the older rule writes on the main loop, so it waits for the (slow) disk; the new one queues over the cap
    CHECK(old_rule.n_sync == 1 && old_rule.us_second >= 250000);
    CHECK(new_rule.n_sync == 0 && new_rule.n_over == 1); // deterministic: no synchronous write, two jobs queued (the time above is informational)
    // nothing lost either way, and the data is the same byte for byte
    CHECK(old_rule.second_stored && new_rule.second_stored);
    CHECK(old_rule.restored_ok && new_rule.restored_ok && old_rule.n_entries == 2 && new_rule.n_entries == 2);
}

// the RAM bound holds: one entry over the cap, the next one is not taken (written synchronously, the last resort)
static void test_full_queue_bound(const std::string & root) {
    const std::string dir = root + "/fullb";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.queue_bytes = 3 * MiB;
    c.single_max  = 8 * MiB;
    c.noblock     = true;
    server_prompt_disk_async a(t, c);
    gate g;
    std::atomic<bool> started{false};
    a.before_write = [&](const server_prompt_disk_tier::write_plan &) { started = true; g.wait(); };
    const entry_data e1 = make_entry(62, 100, 2 * MiB), e2 = make_entry(63, 100, 2 * MiB), e3 = make_entry(64, 100, 2 * MiB);
    CHECK(spill(a, e1));
    CHECK(wait_for([&]() { return started.load(); }));
    CHECK(spill(a, e2));                              // 2 < 3 MiB: over the cap by one entry
    CHECK(a.n_spill_overshoot == 1);
    CHECK(a.pending_spill_bytes() > 4 * MiB && a.pending_spill_bytes() < 3 * MiB + 2 * MiB + 100000); // < cap + one entry
    CHECK(spill(a, e3));                              // queue at 4 MiB >= cap: full, last resort
    CHECK(a.n_spill_sync_fallback == 1 && a.n_spill_overshoot == 1);
    CHECK(a.pending_spill_bytes() < 3 * MiB + 2 * MiB + 100000);
    g.release();
    a.drain();
    for (const auto * e : { &e1, &e2, &e3 }) {
        auto it = find_entry(t, e->tokens);
        server_prompt_disk_record r;
        CHECK(it != t.entries.end() && t.read(it, r) && same(r, *e));
    }
    CHECK(count_files(dir, ".tmp") == 0 && count_files(dir, ".bin") == t.entries.size());
    CHECK(t.inflight_bytes == 0 && t.doomed.empty());
    CHECK(a.summary().find("1 queued over the cap") != std::string::npos);
}

// a producer on the main thread against the real writer thread (ThreadSanitizer target): every save is either on disk
// byte for byte or covered by a longer one on disk (none is left out)
static void test_full_queue_stress(const std::string & root) {
    const std::string dir = root + "/fullstress";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    c.queue_bytes = 3 * MiB;
    c.single_max  = 4 * MiB;
    c.bytes_per_s = 6.0 * MiB; // slow enough that the queue is full most of the time
    c.noblock     = true;
    server_prompt_disk_async a(t, c);
    // the first write is held until the producer has forced one synchronous fallback (queue full for certain), then the writer runs freely
    gate g;
    std::atomic<bool> first{true};
    a.before_write = [&](const server_prompt_disk_tier::write_plan &) { if (first.exchange(false)) { g.wait(); } };
    std::vector<entry_data> sent;
    std::vector<bool> stored_ok;
    for (int round = 0; round < 6; ++round) {
        for (int conv = 0; conv < 5; ++conv) {
            entry_data e = make_entry(400 + conv, 100 + 40 * round, 600 * 1024 + 100000 * conv);
            e.tokens.resize(100 + 40 * round);
            for (size_t i = 0; i < e.tokens.size(); ++i) { e.tokens[i] = (llama_token) (conv * 100000 + i); } // a conversation grows by appending
            sent.push_back(e);
            stored_ok.push_back(spill(a, e));
            if (a.n_spill_sync_fallback >= 1) { g.release(); }
        }
    }
    g.release(); // (already released once a fallback was forced; a no-op then)
    a.drain();
    if (t.unlink_wait) { t.unlink_wait(); } // replaced files go on the delete thread
    CHECK(a.pending_spill_bytes() == 0 && t.inflight_bytes == 0 && t.doomed.empty());
    CHECK(count_files(dir, ".tmp") == 0 && count_files(dir, ".bin") == t.entries.size());
    size_t n_lost = 0;
    for (size_t i = 0; i < sent.size(); ++i) {
        const auto & e = sent[i];
        // on disk exactly, or a prefix of an entry on disk (the longer save of the conversation)
        bool covered = false;
        for (auto & de : t.entries) {
            if (de.tokens.size() >= e.tokens.size() && std::equal(e.tokens.begin(), e.tokens.end(), de.tokens.begin())) {
                covered = true;
            }
        }
        if (!covered) {
            n_lost++;
        }
        CHECK(stored_ok[i]);
    }
    CHECK(n_lost == 0); // no save is left out
    // bytes: every entry that is on disk reads back exactly the longest save of its conversation
    for (int conv = 0; conv < 5; ++conv) {
        for (size_t i = sent.size(); i-- > 0;) {
            if (sent[i].tokens.empty() || sent[i].tokens[0] != (llama_token) (conv * 100000)) { continue; }
            auto it = find_entry(t, sent[i].tokens);
            if (it != t.entries.end()) {
                server_prompt_disk_record r;
                CHECK(t.read(it, r) && same(r, sent[i]));
                break;
            }
        }
    }
    CHECK(a.n_spill_sync_fallback >= 1 && a.n_spill_overshoot >= 1); // the queue really was full (the held first write)
    fprintf(stderr, "stress: %s\n", a.summary().c_str());
}

static void test_full_queue_env() {
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", ""); // the caller's environment must not decide the default
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "1");
    server_prompt_disk_async::config c;
    CHECK(server_prompt_disk_async::config_from_env(c) && c.noblock);
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", "off");
    server_prompt_disk_async::config c0;
    CHECK(server_prompt_disk_async::config_from_env(c0) && !c0.noblock);
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", "0");
    server_prompt_disk_async::config c1;
    CHECK(server_prompt_disk_async::config_from_env(c1) && !c1.noblock);
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", "soft");
    server_prompt_disk_async::config c3;
    CHECK(server_prompt_disk_async::config_from_env(c3) && c3.noblock);
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", "garbage");
    server_prompt_disk_async::config c4;
    CHECK(server_prompt_disk_async::config_from_env(c4) && c4.noblock);
    // the async layer itself off: the new value changes nothing
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", "soft");
    server_prompt_disk_async::config c5;
    CHECK(!server_prompt_disk_async::config_from_env(c5) && !c5.noblock);
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", "");
}

static void test_config_from_env() {
    server_prompt_disk_async::config c;
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");
    CHECK(!server_prompt_disk_async::config_from_env(c));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "0");
    CHECK(!server_prompt_disk_async::config_from_env(c));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "off");
    CHECK(!server_prompt_disk_async::config_from_env(c));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "garbage");
    CHECK(!server_prompt_disk_async::config_from_env(c));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "prefetch"); // prefetch is not built: not a mode
    CHECK(!server_prompt_disk_async::config_from_env(c));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "1");
    common_set_env("LLAMA_CACHE_DISK_ASYNC_MBPS", "250");
    common_set_env("LLAMA_CACHE_DISK_ASYNC_QUEUE_MIB", "512");
    server_prompt_disk_async::config c1;
    CHECK(server_prompt_disk_async::config_from_env(c1));
    CHECK(c1.bytes_per_s == 250.0 * 1024 * 1024);
    CHECK(c1.queue_bytes == 512ull << 20 && c1.queue_explicit);
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "spill");
    server_prompt_disk_async::config c2;
    CHECK(server_prompt_disk_async::config_from_env(c2) && !c2.queue_explicit == false);
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");
    common_set_env("LLAMA_CACHE_DISK_ASYNC_MBPS", "");
    common_set_env("LLAMA_CACHE_DISK_ASYNC_QUEUE_MIB", "");
}

// mtmd's test chunks (5 text tokens, then the image "image_1") with the image renamed to image_id, then n_text tokens
static server_tokens make_media_prompt(const char * image_id, int seed, size_t n_text) {
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    server_tokens st(chunks, true);
    for (size_t i = 0; i < n_text; ++i) {
        st.push_back((llama_token) (seed * 100000 + i));
    }
    std::vector<char> buf = st.serialize();
    std::string bytes(buf.begin(), buf.end());
    const size_t pos = bytes.find("image_1");
    CHECK(pos != std::string::npos && strlen(image_id) == 7);
    memcpy(buf.data() + pos, image_id, 7);
    llama_tokens packed(buf.size() / sizeof(llama_token));
    memcpy(packed.data(), buf.data(), packed.size() * sizeof(llama_token));
    return server_tokens::deserialize(packed, true);
}

static void test_config_default_on(const std::string & root) {
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");
    server_prompt_disk_async::config c_on;
    CHECK(server_prompt_disk_async::config_from_env(c_on, true) && c_on.noblock);
    server_prompt_disk_async::config c_off;
    CHECK(!server_prompt_disk_async::config_from_env(c_off, false));

    common_set_env("LLAMA_CACHE_DISK_ASYNC", "0");
    CHECK(!server_prompt_disk_async::config_from_env(c_off, true));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "off");
    CHECK(!server_prompt_disk_async::config_from_env(c_off, true));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "1");
    CHECK(server_prompt_disk_async::config_from_env(c_on, false));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "on");
    CHECK(server_prompt_disk_async::config_from_env(c_on, false));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "spill");
    CHECK(server_prompt_disk_async::config_from_env(c_on, false));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "garbage");
    CHECK(!server_prompt_disk_async::config_from_env(c_off, true));
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");

    // server_prompt_cache::disk_open defaults async ON, respects async_enabled=false, and lets env override both
    const std::string dir = root + "/default-on";
    std::string err;
    server_prompt_cache pc(64, 0);
    pc.disk.space_fn = [](const std::string &, uint64_t & cap, uint64_t & avail) { cap = 1000*GiB; avail = 900*GiB; return true; };
    CHECK(pc.disk_open(dir, "k-def;", 0, err));
    CHECK(pc.disk_async != nullptr);
    CHECK(pc.disk_open(dir, "k-def;", 0, err, false));
    CHECK(pc.disk_async == nullptr);
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "0");
    CHECK(pc.disk_open(dir, "k-def;", 0, err, true));
    CHECK(pc.disk_async == nullptr);
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "1");
    CHECK(pc.disk_open(dir, "k-def;", 0, err, false));
    CHECK(pc.disk_async != nullptr);
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");
}

static void test_media_async_spill(const std::string & root) {
    const std::string dir = root + "/media-async";
    server_prompt_disk_tier t;
    open_tier(t, dir, 0);
    auto c = cfg_default();
    server_prompt_disk_async a(t, c);

    gate g;
    std::atomic<bool> started{false};
    a.before_write = [&](const server_prompt_disk_tier::write_plan &) { started = true; g.wait(); };

    const server_tokens img1_300 = make_media_prompt("image_1", 31, 300);
    const server_tokens img1_150 = make_media_prompt("image_1", 31, 150);
    const server_tokens img1_400 = make_media_prompt("image_1", 31, 400);
    const server_tokens img2_300 = make_media_prompt("image_2", 31, 300);
    const server_tokens img3_400 = make_media_prompt("image_3", 99, 400);

    auto make_payload = [](int id) {
        entry_data d = make_entry(id, 1, 256 * 1024, 1);
        server_prompt_disk_async::spill_payload p;
        p.main        = std::move(d.main);
        p.drft        = std::move(d.drft);
        p.spec        = std::move(d.spec);
        p.checkpoints = std::move(d.ckpts);
        return p;
    };

    // queue image_1 (300); duplicate and shorter prefix of image_1 must dedupe while pending
    CHECK(a.spill({}, 0, make_payload(1), SIZE_MAX, &img1_300));
    CHECK(wait_for([&]() { return started.load(); }));
    CHECK(a.spill({}, 0, make_payload(2), SIZE_MAX, &img1_300));
    CHECK(a.spill({}, 0, make_payload(3), SIZE_MAX, &img1_150));
    CHECK(a.n_spill_dup == 2);
    CHECK(a.pending_spill_jobs() == 1);

    // different image at same position must NOT dedupe
    CHECK(a.spill({}, 0, make_payload(4), SIZE_MAX, &img2_300));
    CHECK(a.n_spill_dup == 2);
    CHECK(a.pending_spill_jobs() == 2);

    // unrelated media prompt does not wait in settle_for
    a.settle_for(img3_400, -1.0f, -1.0f, 0, nullptr);
    CHECK(a.n_spill_waited == 0);

    // raw llama_tokens carrying LLAMA_TOKEN_NULL at the media cell must not falsely match a pending media prompt
    llama_tokens fake_null(img1_300.size(), LLAMA_TOKEN_NULL);
    for (size_t i = 0; i < 5; ++i) { fake_null[i] = img1_300[i]; }
    a.settle_for(fake_null, -1.0f, -1.0f, 0, nullptr);
    CHECK(a.n_spill_waited == 0);

    // continuing image_1 (400) MUST match the pending image_1 (300) entry and wait for it
    a.on_wait_pending = [&](uint64_t) { g.release(); };
    a.settle_for(img1_400, -1.0f, -1.0f, 0, nullptr);
    a.on_wait_pending = nullptr;
    g.release();
    CHECK(a.n_spill_waited == 1);
    a.drain();
    CHECK(t.n_match() == 2);

    bool found_img1 = false, found_img2 = false;
    for (auto it = t.entries.begin(); it != t.entries.end(); ++it) {
        CHECK(it->media != nullptr);
        if (server_prompt_disk_lcp(*it, img1_400) == img1_300.size()) {
            server_prompt_disk_record rec;
            CHECK(t.read(it, rec));
            server_tokens back = server_tokens::deserialize(rec.tokens, true);
            CHECK(back.has_media() && back.get_common_prefix(img1_300) == img1_300.size());
            found_img1 = true;
        } else if (server_prompt_disk_lcp(*it, img2_300) == img2_300.size()) {
            found_img2 = true;
        }
    }
    CHECK(found_img1 && found_img2);

    // Evicting a media prompt from server_prompt_cache goes through disk_async (no sync bypass)
    const std::string dir2 = root + "/media-async-evict";
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");
    server_prompt_cache pc(64, 0);
    pc.disk.space_fn = [](const std::string &, uint64_t & cap, uint64_t & avail) { cap = 1000*GiB; avail = 900*GiB; return true; };
    std::string err;
    CHECK(pc.disk_open(dir2, "k-media-evict;", 0, err));
    CHECK(pc.disk_async != nullptr);
    server_prompt mp;
    mp.tokens = make_media_prompt("image_4", 44, 200);
    auto * ent = pc.alloc(mp, 256 * 1024, 0);
    CHECK(ent != nullptr);
    auto evict_all = [](server_prompt_cache & c) {
        const size_t saved = c.limit_size;
        c.limit_size = 1;
        c.update();
        c.limit_size = saved;
    };
    evict_all(pc);
    pc.disk_async->drain();
    CHECK(pc.disk_async->n_spill_async == 1);
    CHECK(pc.disk_async->n_spill_sync_fallback == 0);
    CHECK(pc.disk.n_match() == 1 && pc.disk.entries.front().media != nullptr);
}

static void test_fit_ram_async_guard(const std::string & root) {
    common_set_env("LLAMA_CACHE_DISK_ASYNC", "");
    const std::string dir = root + "/fit-ram-async";
    std::unique_ptr<server_prompt_cache> pc;
    server_prompt_cache::configure(pc, 64, 1024, true);
    CHECK(pc && pc->fit_ram);
    // 5 GiB floor + 20 MiB -> live_ram_budget() = 16 MiB; queue_bytes = 64 / 4 = 16 MiB
    uint64_t avail = 5 * GiB + 20 * MiB;
    pc->available_ram = [&]() { return avail; };
    pc->disk.space_fn = [](const std::string &, uint64_t & cap, uint64_t & avail_d) { cap = 1000*GiB; avail_d = 900*GiB; return true; };
    std::string err;
    CHECK(pc->disk_open(dir, "k-fit-async;", 0, err));
    CHECK(pc->disk_async != nullptr);
    CHECK(pc->live_ram_budget() == 16 * MiB);

    auto evict_all = [](server_prompt_cache & c) {
        const size_t saved = c.limit_size;
        c.limit_size = 1;
        c.update();
        c.limit_size = saved;
    };

    // 1. 6 MiB entry fits in 16 MiB live budget (6 + 4 MiB writer overhead <= 16 MiB) -> queued async
    server_prompt p1;
    p1.tokens = server_tokens(make_entry(70, 50, 0).tokens, false);
    CHECK(pc->alloc(p1, 6 * MiB, 0) != nullptr);
    evict_all(*pc);
    pc->disk_async->drain();
    CHECK(pc->disk_async->n_spill_async == 1);
    CHECK(pc->disk_async->n_spill_sync_fallback == 0);

    // 2. 14 MiB entry fits queue_bytes (16 MiB) but exceeds live budget with 4 MiB overhead (18 > 16 MiB)
    //    -> MUST fall back cleanly to synchronous write!
    server_prompt p2;
    p2.tokens = server_tokens(make_entry(71, 50, 0).tokens, false);
    CHECK(pc->alloc(p2, 14 * MiB, 0) != nullptr);
    evict_all(*pc);
    CHECK(pc->disk_async->n_spill_sync_fallback == 1);
    CHECK(pc->disk_async->n_spill_async == 1);
    CHECK(pc->disk.n_match() == 2);

    // 3. Hold one 6 MiB spill in flight; a second 7 MiB spill cannot fit alongside pending + overhead (6+7+4 > 16)
    //    -> MUST fall back cleanly to synchronous write!
    gate g;
    std::atomic<bool> held{false};
    pc->disk_async->before_write = [&](const server_prompt_disk_tier::write_plan &) { held = true; g.wait(); };
    server_prompt p3, p4;
    p3.tokens = server_tokens(make_entry(72, 50, 0).tokens, false);
    p4.tokens = server_tokens(make_entry(73, 50, 0).tokens, false);
    CHECK(pc->alloc(p3, 6 * MiB, 0) != nullptr);
    evict_all(*pc);
    CHECK(wait_for([&]() { return held.load(); }));
    CHECK(pc->alloc(p4, 7 * MiB, 0) != nullptr);
    evict_all(*pc);
    CHECK(pc->disk_async->n_spill_sync_fallback == 2);
    g.release();
    pc->disk_async->drain();
    CHECK(pc->disk_async->n_spill_async == 2);
    CHECK(pc->disk.n_match() == 4);

    // 4. Below 5 GiB host-RAM floor: spill is skipped completely (neither async nor sync write runs)
    server_prompt p5;
    p5.tokens = server_tokens(make_entry(74, 50, 0).tokens, false);
    CHECK(pc->alloc(p5, 2 * MiB, 0) != nullptr);
    avail = 4 * GiB;
    evict_all(*pc);
    pc->disk_async->drain();
    CHECK(pc->disk_async->n_spill_async == 2);
    CHECK(pc->disk_async->n_spill_sync_fallback == 2);
    CHECK(pc->disk.n_match() == 4);
}

int main() {
    ggml_time_init();
    const std::string root = (fs::temp_directory_path() / ("llama.cpp-pcasync-test-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    fs::create_directories(root);

    test_rate_limiter();
    test_writer_queue();
    test_writer_stop();
    test_writer_read_priority();
    test_writer_expedite();
    test_writer_strict_cap();
    test_writer_single_job();
    test_rate_forgive();
    test_writer_soft_cap();

    test_sync_path_unchanged(root);
    test_atomic_rename(root);
    test_dedupe_and_supersede(root);
    test_scan_before_commit(root);
    test_eviction_race_same_key(root);
    test_limit_with_inflight(root);
    test_committed_matches_sync(root);
    test_touch_undooms(root);
    test_background_delete(root);
    test_queue_full_fallback(root);
    test_settle_for(root);
    test_queue_cap_sync(root);
    test_single_entry_above_cap(root);
    test_settle_expedited(root);
    test_shutdown(root);
    test_full_queue_noblock(root);
    test_full_queue_bound(root);
    test_full_queue_stress(root);
    test_full_queue_env();
    test_config_from_env();
    test_config_default_on(root);
    test_media_async_spill(root);
    test_fit_ram_async_guard(root);

    std::error_code ec;
    fs::remove_all(root, ec);

    printf("test-prompt-cache-async: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
