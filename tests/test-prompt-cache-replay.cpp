// Replay of the multi-user prompt-cache traces behind the LLAMA_CACHE_DISK_ASYNC GPU re-test (HOME 3090 Ti, 2026-12-16,
// 24dense -np 2, 6 users, --cache-ram 12288, --cache-disk-limit 24576, 4 turns per user, ~90K..120K tokens per prompt).
// CPU only, no model. It drives the REAL cache code: server_prompt_cache (alloc / update / RAM eviction), the disk tier
// (prepare_write / write_file / commit_write, eviction order, touch), and the async layer (spill, poll, settle_for, a real
// writer thread held by the replay's clock), with the traced token counts and entry sizes (scaled 1 MiB -> 4 KiB).
//
// The schedules (when each request took which slot) are the MEASURED ones, parsed from the server logs of those runs: the
// sync arm (A) and the async + prefetch arm (B). The async writer's jobs finish after the measured durations of arm B.
// Modelled, because they live in server-context.cpp (needs a GPU model): the restore itself (a read of the chosen entry,
// the load() pick rule) and the slot's own prompt. Everything else, what is found, evicted and re-read, is decided by the
// real code.
//
// What it shows (see the asserts):
//   * schedule A, write-order tier (the GPU re-test binary): no follow-up turn misses and 9,223 tokens re-read per follow-up
//     turn: the measured sync arm, reproduced.
//   * the async spill writer on the same schedule: the same entries found, no more tokens re-read.
//   * schedule B (the prefetch arm's: a request whose disk hit was still loading went to the back of the deferred line, so
//     up to three later requests took the free slots first): the overtaken requests (user 1 turn 1, user 3 turn 3) find their
//     disk entry evicted meanwhile and re-read ~100K tokens. They happen with the SYNCHRONOUS tier too: the cause is the
//     reorder + the disk limit, not the async writer.

#include "server-prompt-cache-disk.h"
#include "server-prompt-cache-async.h"
#include "server-task.h"

#include "common.h"
#include "ggml.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <set>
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

// ---------------------------------------------------------------------------------------------------------------------
// the traces: user, turn, prompt tokens, tokens the arm found cached, reply tokens, think time (s), entry size in MiB
// (the "wrote N tokens ... MiB" line of the arm's server.log for the slot's final prompt of that turn)
struct trace_row { int user, turn, prompt, hit, reply; double gap; double mib; };
struct sched_ev  { double t; int slot; int user; int turn; };

// HOME 3090 Ti, diskasync_r2/A_sync: 24dense -np 2 --cache-ram 12288 --cache-disk-limit 24576
static const trace_row TRACE_DEEP[] = {
    {0, 0, 90561, 0, 1840, 0.0, 4966.6},      {0, 1, 100794, 90556, 1765, 0.8, 5336.8},   {0, 2, 110951, 100789, 975, 0.3, 5448.7},   {0, 3, 117965, 110946, 1585, 27.2, 5736.6},
    {1, 0, 90650, 0, 1729, 0.0, 4779.5},      {1, 1, 100756, 90645, 945, 9.4, 5265.3},    {1, 2, 111026, 100751, 674, 8.6, 5434.4},   {1, 3, 118048, 111021, 1989, 4.5, 5725.4},
    {2, 0, 90671, 396, 1598, 0.0, 4975.3},    {2, 1, 100878, 90666, 1366, 3.1, 5355.0},   {2, 2, 111170, 100873, 1477, 30.0, 5479.9}, {2, 3, 118406, 111165, 1445, 3.0, 5780.1},
    {3, 0, 90749, 396, 1936, 0.0, 4793.6},    {3, 1, 101052, 90744, 1614, 30.0, 5312.8},  {3, 2, 111797, 101047, 1882, 12.1, 5490.9}, {3, 3, 119480, 111792, 2048, 30.0, 5763.8},
    {4, 0, 90891, 396, 1734, 0.0, 4800.6},    {4, 1, 101007, 90886, 1143, 0.3, 5275.5},   {4, 2, 111203, 101002, 675, 30.0, 5452.9},  {4, 3, 118139, 111198, 806, 0.3, 5729.6},
    {5, 0, 90680, 396, 1824, 0.0, 4793.8},    {5, 1, 100997, 90675, 809, 0.6, 5280.6},    {5, 2, 111232, 100992, 501, 30.0, 5986.8},  {5, 3, 118094, 111227, 386, 20.4, 5708.8},
};
// the slot choices of the two arms: launch_slot_ lines, arrival order mapped to the trace by task id
static const sched_ev SCHED_DEEP_A[] = {
    {0, 0, 0, 0}, {3.2, 1, 1, 0}, {160.5, 1, 2, 0}, {162, 0, 3, 0}, {306.6, 1, 4, 0}, {378.2, 0, 5, 0}, {461.8, 1, 0, 1}, {485.8, 0, 1, 1},
    {515.3, 0, 2, 1}, {539.5, 1, 3, 1}, {569.4, 0, 4, 1}, {595.8, 1, 5, 1}, {619.7, 0, 1, 2}, {643.1, 1, 0, 2}, {665.4, 0, 2, 2}, {693.1, 1, 3, 2},
    {723, 0, 4, 2}, {749.7, 0, 1, 3}, {776.1, 1, 5, 2}, {801.8, 1, 0, 3}, {830.1, 0, 2, 3}, {859.9, 1, 4, 3}, {888.2, 0, 3, 3}, {912, 1, 5, 3},
};
static const sched_ev SCHED_DEEP_B[] = {
    {0, 0, 0, 0}, {3.2, 1, 1, 0}, {160.4, 1, 2, 0}, {161.8, 0, 3, 0}, {304, 1, 4, 0}, {373.4, 0, 5, 0}, {455.6, 1, 0, 1}, {475.9, 0, 2, 1},
    {507.9, 0, 3, 1}, {525.8, 1, 4, 1}, {554.1, 1, 1, 1}, {636.5, 0, 0, 2}, {664.8, 1, 3, 2}, {687.1, 0, 2, 2}, {709.7, 1, 5, 1}, {737.8, 0, 1, 2},
    {760.2, 1, 4, 2}, {780, 0, 0, 3}, {810.5, 1, 2, 3}, {833.3, 0, 1, 3}, {861.8, 0, 5, 2}, {887, 1, 4, 3}, {912, 1, 3, 3}, {1024.9, 0, 5, 3},
};
// "background write done ... in X ms" of arm B, in job order (seconds)
static const double WRITE_S_DEEP_B[] = {2.0164, 2.1298, 5.0028, 6.6252, 5.1639, 4.9972, 2.5819, 3.469, 2.442, 5.6337, 10.5416, 3.3528, 8.4921, 6.8174, 3.5449, 2.6264, 13.8146, 2.6638, 2.6102, 5.3761};

// HOME 3090 Ti, evictcost_disk_r2/lru_disk_r1: 24dense -np 4 --cache-ram 6144 --cache-disk-limit 16384; 2 deep sessions of
// 92K tokens (3 turns) and 4 shallow ones of 18K..44K (5 turns). An entry size the log does not show (never spilled) is taken
// from its neighbour in depth.
static const trace_row TRACE_MIX[] = {
    {0, 0, 92217, 0, 1203, 0.0, 4759.4},       {0, 1, 94436, 92212, 1212, 26.4, 5357.8},  {0, 2, 96654, 94431, 1233, 18.0, 5373.7},
    {1, 0, 92287, 0, 1157, 0.0, 4549.4},       {1, 1, 94548, 92282, 596, 26.4, 5226.1},   {1, 2, 96826, 94543, 984, 18.0, 5294.8},
    {2, 0, 17668, 0, 1536, 0.0, 2314.8},       {2, 1, 24007, 17663, 1536, 2.5, 3418.9},   {2, 2, 30663, 24002, 1536, 9.6, 3954.9},
    {2, 3, 37199, 30658, 1536, 2.4, 4045.2},   {2, 4, 43487, 37194, 1148, 1.8, 5407.9},
    {3, 0, 17684, 0, 1363, 0.0, 2295.3},       {3, 1, 23834, 17679, 1531, 9.6, 3371.6},   {3, 2, 30118, 23829, 783, 9.6, 3954.9},
    {3, 3, 36172, 30113, 388, 9.6, 4045.2},    {3, 4, 42255, 36167, 925, 1.8, 4152.1},
    {4, 0, 17667, 396, 1331, 0.0, 2295.0},     {4, 1, 23717, 17662, 815, 1.8, 3355.7},    {4, 2, 29935, 23712, 988, 9.6, 3455.1},
    {4, 3, 36021, 29930, 478, 1.8, 4022.8},    {4, 4, 42035, 36016, 799, 1.8, 4130.0},
    {5, 0, 17694, 396, 1221, 0.0, 2284.5},     {5, 1, 23708, 17689, 1384, 1.8, 3363.5},   {5, 2, 30076, 23703, 1533, 9.6, 3954.9},
    {5, 3, 36543, 30071, 1314, 9.6, 4045.2},   {5, 4, 43016, 36538, 1410, 1.8, 5377.9},
};
static const sched_ev SCHED_MIX_LRU[] = {
    {0, 0, 0, 0}, {3.2, 1, 1, 0}, {5.6, 2, 2, 0}, {8, 3, 3, 0}, {177, 3, 4, 0}, {190.1, 1, 5, 0}, {208.2, 0, 3, 1}, {226.3, 2, 1, 1},
    {236.5, 3, 2, 1}, {255, 2, 0, 1}, {265.5, 1, 4, 1}, {280.6, 0, 5, 1}, {296.6, 1, 1, 2}, {312.1, 3, 3, 2}, {324.1, 2, 4, 2}, {346, 1, 2, 2},
    {360.7, 3, 0, 2}, {370.2, 0, 3, 3}, {381.9, 2, 5, 2}, {393.7, 0, 4, 3}, {410, 0, 3, 4}, {426.4, 3, 4, 4}, {438.8, 1, 2, 3}, {457.9, 2, 5, 3},
    {474, 1, 2, 4}, {485.4, 2, 5, 4},
};

struct workload {
    const char *      name;
    const trace_row * rows;
    int               n_rows;
    int               n_slots;
    double            ram_mib, disk_mib, queue_mib;
};
static const workload W_DEEP = {"deep", TRACE_DEEP, 24, 2, 12288, 24576, 8192};
static const workload W_MIX  = {"mix",  TRACE_MIX,  26, 4, 6144,  16384, 2048};
static const workload * W = &W_DEEP;

static const trace_row & ROW(int u, int t) {
    for (int i = 0; i < W->n_rows; ++i) {
        if (W->rows[i].user == u && W->rows[i].turn == t) {
            return W->rows[i];
        }
    }
    fprintf(stderr, "no row for user %d turn %d\n", u, t);
    abort();
}
static int n_users() { int n = 0; for (int i = 0; i < W->n_rows; ++i) { n = std::max(n, W->rows[i].user + 1); } return n; }
static int n_turns(int u) { int n = 0; for (int i = 0; i < W->n_rows; ++i) { if (W->rows[i].user == u) { n = std::max(n, W->rows[i].turn + 1); } } return n; }
static const int SYSTEM_TOKENS = 396; // the prefix every user shares

// scale: 1 MiB of the real run = 4 KiB here (1/256)
static const uint64_t MIB = 1024 * 1024;
static uint64_t scaled_mib(double mib) { return (uint64_t) (mib * 4096.0); }

struct replay_cfg {
    const char * name  = "";
    bool async = false;     // LLAMA_CACHE_DISK_ASYNC=1: the real writer thread, held until the measured write time has passed
    double queue_mib = 0;   // 0 = the measured queue of the run (8192 MiB real); smaller = a queue that fills up
    bool drop = false;      // LLAMA_CACHE_DISK_ASYNC_FULL=drop
    bool noblock = false;   // LLAMA_CACHE_DISK_ASYNC_FULL=soft (T20-SAVEQ: a full queue does not stall the main loop); false = off, the older rule
    bool touch = true;      // a restored disk entry moves to the recently used end (base since #210); false = write order (FIFO)
    const double * write_s = nullptr; // measured job durations (async); default 5 s
    size_t n_write_s = 0;
};

struct replay_result {
    int    n_full_miss = 0;          // follow-up turns that re-read at least half of their prompt
    double reprocessed_followup = 0; // sum over follow-up turns of the tokens that were not cached
    int    n_disk_hits = 0, n_ram_hits = 0, n_waited = 0;
    std::vector<std::pair<int, int>> misses;   // (user, turn)
    uint64_t n_sync_fallback = 0, n_overshoot_or_coalesced = 0, n_dropped = 0; // full-queue handling (async arms)
    uint64_t peak_extra_bytes = 0;             // peak bytes held outside the RAM cache (queued spills)
};

// token streams of a trace: prompt_t = prompt_{t-1}[0 : hit_t] + fresh; the slot holds prompt_t + reply after the turn
struct session {
    std::vector<llama_tokens> prompt;  // per turn
    std::vector<llama_tokens> final_;  // per turn: prompt + reply
};

static std::vector<session> build_sessions() {
    std::vector<session> ss(n_users());
    for (int u = 0; u < n_users(); ++u) {
        ss[u].prompt.resize(n_turns(u));
        ss[u].final_.resize(n_turns(u));
        for (int t = 0; t < n_turns(u); ++t) {
            const trace_row & r = ROW(u, t);
            llama_tokens & p = ss[u].prompt[t];
            if (t == 0) {
                for (int i = 0; i < SYSTEM_TOKENS; ++i) {
                    p.push_back((llama_token) (1000 + i));
                }
            } else {
                p.assign(ss[u].prompt[t - 1].begin(), ss[u].prompt[t - 1].begin() + std::min<size_t>(r.hit, ss[u].prompt[t - 1].size()));
            }
            llama_token next = (llama_token) (1000000 + u * 100000 + t * 20000);
            while ((int) p.size() < r.prompt) {
                p.push_back(next++);
            }
            llama_tokens & f = ss[u].final_[t];
            f = p;
            llama_token rep = (llama_token) (30000000 + u * 1000000 + t * 100000);
            for (int i = 0; i < r.reply; ++i) {
                f.push_back(rep++);
            }
        }
    }
    return ss;
}

static size_t lcp(const llama_tokens & a, const llama_tokens & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

// the hold on the writer thread: job k starts to write when the replay's clock says so
struct writer_gate {
    std::mutex m;
    std::condition_variable cv;
    size_t released = 0;    // jobs allowed to run
    size_t started  = 0;    // hook calls so far
    void on_job() {
        std::unique_lock<std::mutex> l(m);
        const size_t my = started++;
        cv.wait(l, [&]() { return released > my; });
    }
    void release_one() { { std::lock_guard<std::mutex> l(m); released++; } cv.notify_all(); }
    void release_all() { { std::lock_guard<std::mutex> l(m); released = (size_t) -1 / 2; } cv.notify_all(); }
};

static replay_result run_replay(const replay_cfg & rc, const sched_ev * sched, size_t n_sched, const std::string & root) {
    replay_result res;
    const auto ss = build_sessions();
    const std::string dir = root + "/" + rc.name;
    fs::create_directories(dir);

    common_set_env("LLAMA_CACHE_DISK_ASYNC", rc.async ? "1" : "");
    common_set_env("LLAMA_CACHE_DISK_ASYNC_QUEUE_MIB", std::to_string((uint64_t) ((rc.queue_mib > 0 ? rc.queue_mib : W->queue_mib) / 256.0)).c_str());
    common_set_env("LLAMA_CACHE_DISK_ASYNC_MBPS", "");
    common_set_env("LLAMA_CACHE_DISK_ASYNC_FULL", rc.drop ? "drop" : rc.noblock ? "soft" : "off");
    const uint64_t ram_limit = scaled_mib(W->ram_mib), disk_limit = scaled_mib(W->disk_mib);
    server_prompt_cache cache((int32_t) (ram_limit / MIB), 0);
    cache.limit_size = ram_limit;
    cache.disk.space_fn = [](const std::string &, uint64_t & cap, uint64_t & avail) { cap = 1000ull << 30; avail = 900ull << 30; return true; };
    std::string err;
    CHECK(cache.disk_open(dir, "replay;", disk_limit, err));
    CHECK((cache.disk_async != nullptr) == rc.async);

    writer_gate gate;
    std::vector<double> job_done;      // virtual time job k completes
    size_t n_known_jobs = 0;           // jobs seen so far
    double writer_free_at = 0;
    size_t n_released = 0;
    double blocked_until = 0.0;        // virtual time the main loop was held until by a load waiting for a queued write
    if (cache.disk_async) {
        cache.disk_async->before_write = [&](const server_prompt_disk_tier::write_plan &) { gate.on_job(); };
        // a load that waits for a queued write: its virtual completion time passes, the job runs
        cache.disk_async->on_wait_pending = [&](uint64_t id) {
            while (n_released < id && n_released < job_done.size()) {
                gate.release_one();
                n_released++;
            }
            if (id >= 1 && id <= job_done.size()) {
                blocked_until = std::max(blocked_until, job_done[id - 1]);
            }
        };
    }

    // the writer finishes every job whose virtual completion time has passed; the owner indexes them (poll)
    auto advance_writer = [&](double t) {
        if (!cache.disk_async) {
            return;
        }
        while (n_released < job_done.size() && job_done[n_released] <= t) {
            gate.release_one();
            n_released++;
            // wait until the thread finished that job: it leaves the queue after the file is renamed in
            for (int i = 0; i < 20000 && job_done.size() - cache.disk_async->pending_spill_jobs() < n_released; ++i) {
                std::this_thread::sleep_for(1ms);
            }
            cache.disk_async->poll();
        }
    };
    // jobs the last cache operation queued: schedule their virtual completion (one writer, in order)
    auto note_new_jobs = [&](double t) {
        if (!cache.disk_async) {
            return;
        }
        const size_t submitted = cache.disk_async->n_spill_async + cache.disk_async->n_spill_failed + cache.disk_async->pending_spill_jobs();
        while (n_known_jobs < submitted) {
            const double dur = n_known_jobs < rc.n_write_s ? rc.write_s[n_known_jobs] : 5.0;
            const double start = std::max(t, writer_free_at);
            writer_free_at = start + dur;
            job_done.push_back(writer_free_at);
            n_known_jobs++;
        }
        res.peak_extra_bytes = std::max<uint64_t>(res.peak_extra_bytes, cache.disk_async->pending_spill_bytes());
    };

    struct slot_t { llama_tokens tokens; int user = -1, turn = -1; };
    std::vector<slot_t> slots(W->n_slots);

    // the load() pick: the slot's own prompt is the base; a RAM or disk entry wins when it keeps more of its own prompt and more
    // of the new one (f_keep >= 0.25), strictly better on both; the disk entry is then read (and touched when the tier is LRU)
    auto lookup = [&](int user, int turn, llama_tokens & slot_tokens, bool & from_disk, bool & from_ram) {
        const llama_tokens & tokens_new = ss[user].prompt[turn];
        const size_t lcp_slot = lcp(slot_tokens, tokens_new);
        float f_keep_best = slot_tokens.empty() ? -1.0f : float(lcp_slot) / slot_tokens.size();
        float f_sim_best  = float(lcp_slot) / tokens_new.size();
        from_disk = from_ram = false;
        auto ram_best = cache.states.end();
        for (auto it = cache.states.begin(); it != cache.states.end(); ++it) {
            const llama_tokens toks = it->prompt.tokens.get_text_tokens();
            const size_t l = lcp(toks, tokens_new);
            const float fk = float(l) / toks.size(), fs = float(l) / tokens_new.size();
            if (fk >= 0.25f && f_keep_best < fk && f_sim_best < fs) {
                f_keep_best = fk; f_sim_best = fs; ram_best = it;
            }
        }
        if (cache.disk_async) {
            cache.disk_async->settle_for(tokens_new, f_keep_best, f_sim_best, 0, nullptr);
        }
        auto disk_best = cache.disk.entries.end();
        for (auto it = cache.disk.entries.begin(); it != cache.disk.entries.end(); ++it) {
            if (!it->match) { continue; }
            const size_t l = lcp(it->tokens, tokens_new);
            const float fk = float(l) / it->tokens.size(), fs = float(l) / tokens_new.size();
            if (fk >= 0.25f && f_keep_best < fk && f_sim_best < fs) {
                f_keep_best = fk; f_sim_best = fs; disk_best = it; ram_best = cache.states.end();
            }
        }
        size_t cached = lcp_slot;
        if (disk_best != cache.disk.entries.end()) {
            server_prompt_disk_record rec;
            const bool ok = cache.disk.read(disk_best, rec);
            CHECK(ok);
            slot_tokens = rec.tokens;
            cached = lcp(slot_tokens, tokens_new);
            if (rc.touch) {
                cache.disk.touch(disk_best);
            }
            from_disk = true;
        } else if (ram_best != cache.states.end()) {
            slot_tokens = ram_best->prompt.tokens.get_text_tokens();
            cached = lcp(slot_tokens, tokens_new);
            cache.states.erase(ram_best);
            from_ram = true;
        }
        return cached;
    };

    for (size_t k = 0; k < n_sched; ++k) {
        const sched_ev & ev = sched[k];
        const double t = ev.t;
        slot_t & sl = slots[ev.slot];
        const llama_tokens & tokens_new = ss[ev.user].prompt[ev.turn];
        size_t cached = 0;
        bool from_disk = false, from_ram = false;
        advance_writer(t);
        const bool slot_continues = !sl.tokens.empty() && sl.user == ev.user && float(lcp(sl.tokens, tokens_new)) / tokens_new.size() > 0.1f;
        if (slot_continues) {
            cached = lcp(sl.tokens, tokens_new);
        } else {
            if (!sl.tokens.empty()) {
                // prompt_save: the old prompt goes into the RAM cache (evicting to disk as needed): the entry's measured size,
                // less the token array it also carries (4 bytes a token: 2% at this scale, nothing at 1:1)
                server_prompt p;
                p.tokens = server_tokens(sl.tokens, false);
                const uint64_t bytes = scaled_mib(ROW(sl.user, sl.turn).mib) - sl.tokens.size() * sizeof(llama_token);
                if (cache.alloc(p, bytes, 0)) {
                    cache.update();
                }
                note_new_jobs(t);
            }
            advance_writer(t);
            sl.tokens.clear();
            blocked_until = 0.0;
            cached = lookup(ev.user, ev.turn, sl.tokens, from_disk, from_ram);
            if (blocked_until > t) {
                res.n_waited++; // the load waited for a queued write
            }
        }
        const int P = (int) tokens_new.size();
        const double reprocess = (double) (P - (int) cached);
        if (ev.turn > 0) {
            res.reprocessed_followup += reprocess;
            res.n_disk_hits += from_disk ? 1 : 0;
            res.n_ram_hits  += from_ram ? 1 : 0;
            if (reprocess >= 0.5 * P) {
                res.n_full_miss++;
                res.misses.push_back({ev.user, ev.turn});
            }
        }
        if (getenv("REPLAY_DEBUG")) {
            std::string have;
            for (const auto & e : cache.disk.entries) { have += "D" + std::to_string(e.tokens.size()) + " "; }
            for (const auto & st : cache.states) { have += "R" + std::to_string(st.prompt.n_tokens()) + " "; }
            fprintf(stderr, "REPLAY %-24s t=%7.1f slot %d user %d turn %d P=%d cached=%zu%s | %s| pending %zu\n", rc.name, t, ev.slot, ev.user, ev.turn, P, cached,
                    from_disk ? " (disk)" : from_ram ? " (RAM)" : slot_continues ? " (slot)" : " (none)", have.c_str(),
                    cache.disk_async ? cache.disk_async->pending_spill_jobs() : (size_t) 0);
        }
        sl.tokens = ss[ev.user].final_[ev.turn];
        sl.user = ev.user;
        sl.turn = ev.turn;
    }
    // drain: everything queued lands
    if (cache.disk_async) {
        gate.release_all();
        cache.disk_async->drain();
        res.n_sync_fallback = cache.disk_async->n_spill_sync_fallback;
        res.n_overshoot_or_coalesced = cache.disk_async->n_spill_coalesced;
        res.n_dropped = cache.disk_async->n_spill_dropped;
    }
    return res;
}

static void print_result(const char * name, const replay_result & r) {
    std::string miss;
    for (auto & m : r.misses) {
        miss += "(" + std::to_string(m.first) + "," + std::to_string(m.second) + ") ";
    }
    printf("replay %-34s full misses %d %s| follow-up tokens re-read %.0f (mean %.0f per turn) | restores: disk %d RAM %d | queued spill peak %.0f MiB (real size)\n",
           name, r.n_full_miss, miss.c_str(), r.reprocessed_followup, r.reprocessed_followup / (W->n_rows - n_users()),
           r.n_disk_hits, r.n_ram_hits, r.peak_extra_bytes / (double) MIB * 256.0);
}

static replay_cfg cfg_of(const char * name, bool async, bool touch, bool noblock = false) {
    replay_cfg c;
    c.name  = name;
    c.async = async;
    c.noblock = noblock;
    c.touch = touch;
    if (async) {
        c.write_s   = WRITE_S_DEEP_B;
        c.n_write_s = sizeof(WRITE_S_DEEP_B) / sizeof(WRITE_S_DEEP_B[0]);
    }
    return c;
}

int main() {
    ggml_time_init();
    const std::string root = (fs::temp_directory_path() / ("llama.cpp-pcreplay-test-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    fs::create_directories(root);

    // ---- the 6-user deep trace of the async-spill re-test. "write order" = the tier of the GPU re-test binary (a restore does not
    // reorder entries); "LRU" = the base tier (a restore moves the entry to the recently used end).
    W = &W_DEEP;
    const size_t nA = sizeof(SCHED_DEEP_A) / sizeof(SCHED_DEEP_A[0]), nB = sizeof(SCHED_DEEP_B) / sizeof(SCHED_DEEP_B[0]);
    const replay_result sync_A    = run_replay(cfg_of("sync_A_writeorder",  false, false), SCHED_DEEP_A, nA, root);
    const replay_result async_A   = run_replay(cfg_of("async_A_writeorder", true,  false), SCHED_DEEP_A, nA, root);
    const replay_result sync_B    = run_replay(cfg_of("sync_B_writeorder",  false, false), SCHED_DEEP_B, nB, root);
    const replay_result async_B   = run_replay(cfg_of("async_B_writeorder", true,  false), SCHED_DEEP_B, nB, root);
    const replay_result sync_Al   = run_replay(cfg_of("sync_A_lru",         false, true),  SCHED_DEEP_A, nA, root);
    const replay_result async_Al  = run_replay(cfg_of("async_A_lru",        true,  true),  SCHED_DEEP_A, nA, root);
    const replay_result sync_Bl   = run_replay(cfg_of("sync_B_lru",         false, true),  SCHED_DEEP_B, nB, root);
    const replay_result async_Bl  = run_replay(cfg_of("async_B_lru",        true,  true),  SCHED_DEEP_B, nB, root);
    // T20-SAVEQ: the same schedules with the full-queue rule on (default with the async layer): the writer may not be slower than the older rule's
    const replay_result nb_A  = run_replay(cfg_of("noblock_A_writeorder", true, false, true), SCHED_DEEP_A, nA, root);
    const replay_result nb_B  = run_replay(cfg_of("noblock_B_writeorder", true, false, true), SCHED_DEEP_B, nB, root);
    const replay_result nb_Al = run_replay(cfg_of("noblock_A_lru",        true, true,  true), SCHED_DEEP_A, nA, root);
    const replay_result nb_Bl = run_replay(cfg_of("noblock_B_lru",        true, true,  true), SCHED_DEEP_B, nB, root);
    // a queue that is too small for the trace (6000 MiB real: one ~5.7 GiB entry) so the full-queue rule runs for real
    replay_cfg q_old_c = cfg_of("smallq_old_A", true, false, false), q_new_c = cfg_of("smallq_noblock_A", true, false, true);
    replay_cfg q_old_cB = cfg_of("smallq_old_B", true, false, false), q_new_cB = cfg_of("smallq_noblock_B", true, false, true);
    // and a slow disk (every background write takes 90 s of the trace's clock, the measured ones 3 to 12 s)
    static const double SLOW_WRITE_S[64] = {90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90,
                                            90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 90};
    for (replay_cfg * c : {&q_old_c, &q_new_c, &q_old_cB, &q_new_cB}) {
        c->write_s = SLOW_WRITE_S;
        c->n_write_s = 64;
    }
    replay_cfg q_drop_cA = cfg_of("smallq_drop_A", true, false, true), q_drop_cB = cfg_of("smallq_drop_B", true, false, true);
    for (replay_cfg * c : {&q_drop_cA, &q_drop_cB}) {
        c->drop = true;
        c->write_s = SLOW_WRITE_S;
        c->n_write_s = 64;
        c->queue_mib = 6000;
    }
    q_old_c.queue_mib = q_new_c.queue_mib = q_old_cB.queue_mib = q_new_cB.queue_mib = 6000;
    const replay_result q_old_A = run_replay(q_old_c, SCHED_DEEP_A, nA, root), q_new_A = run_replay(q_new_c, SCHED_DEEP_A, nA, root);
    const replay_result q_drop_A = run_replay(q_drop_cA, SCHED_DEEP_A, nA, root), q_drop_B = run_replay(q_drop_cB, SCHED_DEEP_B, nB, root);
    const replay_result q_old_B = run_replay(q_old_cB, SCHED_DEEP_B, nB, root), q_new_B = run_replay(q_new_cB, SCHED_DEEP_B, nB, root);
    printf("-- deep trace, 6 users, 2 slots, schedule A = the sync arm's, B = the prefetch arm's (measured)\n");
    print_result("sync tier, write order, sched A", sync_A);
    print_result("async spill, write order, sched A", async_A);
    print_result("sync tier, write order, sched B", sync_B);
    print_result("async spill, write order, sched B", async_B);
    print_result("sync tier, LRU (base), sched A", sync_Al);
    print_result("async spill, LRU (base), sched A", async_Al);
    print_result("sync tier, LRU (base), sched B", sync_Bl);
    print_result("async spill, LRU (base), sched B", async_Bl);
    print_result("async + noblock, write order, sched A", nb_A);
    print_result("async + noblock, write order, sched B", nb_B);
    print_result("async + noblock, LRU (base), sched A", nb_Al);
    print_result("async + noblock, LRU (base), sched B", nb_Bl);
    printf("full-queue sync writes (the main-loop stalls), older rule vs noblock: A %" PRIu64 " vs %" PRIu64 ", B %" PRIu64 " vs %" PRIu64 ", A-LRU %" PRIu64 " vs %" PRIu64 ", B-LRU %" PRIu64 " vs %" PRIu64 "\n",
           async_A.n_sync_fallback, nb_A.n_sync_fallback, async_B.n_sync_fallback, nb_B.n_sync_fallback,
           async_Al.n_sync_fallback, nb_Al.n_sync_fallback, async_Bl.n_sync_fallback, nb_Bl.n_sync_fallback);

    // 1. the replay reproduces the measured sync arm (0 full misses, 9,223 follow-up tokens re-read per turn) ...
    const double mean_A = sync_A.reprocessed_followup / (W->n_rows - n_users());
    CHECK(sync_A.n_full_miss == 0);
    CHECK(mean_A > 9222.0 && mean_A < 9224.0);
    // 2. ... and the async spill writer finds exactly the same entries, no more tokens re-read, on either tier order
    CHECK(async_A.n_full_miss == 0);
    CHECK(async_A.reprocessed_followup <= sync_A.reprocessed_followup);
    CHECK(async_Al.reprocessed_followup <= sync_Al.reprocessed_followup);
    CHECK(async_B.reprocessed_followup <= sync_B.reprocessed_followup);
    CHECK(async_Bl.reprocessed_followup <= sync_Bl.reprocessed_followup);
    // 3. its extra RAM is the queue (8192 MiB real) plus at most one entry
    for (const replay_result * r : {&async_A, &async_B, &async_Al, &async_Bl}) {
        CHECK(r->peak_extra_bytes <= scaled_mib(8192) + scaled_mib(6000));
    }
    // 3b. noblock: the same entries are found (never more tokens re-read than the older rule), never more synchronous writes, and the
    //     extra RAM stays under the queue cap plus one entry (the largest entry of the trace is ~6.2 GiB)
    CHECK(nb_A.n_full_miss == 0);
    CHECK(nb_A.reprocessed_followup <= async_A.reprocessed_followup);
    CHECK(nb_B.reprocessed_followup <= async_B.reprocessed_followup);
    CHECK(nb_Al.reprocessed_followup <= async_Al.reprocessed_followup);
    CHECK(nb_Bl.reprocessed_followup <= async_Bl.reprocessed_followup);
    CHECK(nb_A.n_sync_fallback <= async_A.n_sync_fallback && nb_B.n_sync_fallback <= async_B.n_sync_fallback);
    CHECK(nb_Al.n_sync_fallback <= async_Al.n_sync_fallback && nb_Bl.n_sync_fallback <= async_Bl.n_sync_fallback);
    for (const replay_result * r : {&nb_A, &nb_B, &nb_Al, &nb_Bl}) {
        CHECK(r->peak_extra_bytes <= scaled_mib(8192) + scaled_mib(6300));
    }
    // 3c. a queue that fills up: the older rule writes on the main loop, noblock queues the entry over the cap (or coalesces) instead,
    //     finds the same entries, and its extra RAM stays under cap + one entry
    print_result("small queue (6000 MiB), 90 s writes, older rule, sched A", q_old_A);
    print_result("small queue (6000 MiB), 90 s writes, noblock,    sched A", q_new_A);
    print_result("small queue (6000 MiB), 90 s writes, older rule, sched B", q_old_B);
    print_result("small queue (6000 MiB), 90 s writes, noblock,    sched B", q_new_B);
    printf("small queue, main-loop sync writes: older rule A %" PRIu64 " B %" PRIu64 " | noblock A %" PRIu64 " B %" PRIu64 "\n",
           q_old_A.n_sync_fallback, q_old_B.n_sync_fallback, q_new_A.n_sync_fallback, q_new_B.n_sync_fallback);
    print_result("small queue (6000 MiB), 90 s writes, DROP,       sched A", q_drop_A);
    print_result("small queue (6000 MiB), 90 s writes, DROP,       sched B", q_drop_B);
    printf("small queue, drop mode: disk copies skipped A %" PRIu64 " B %" PRIu64 ", main-loop sync writes %" PRIu64 " / %" PRIu64 "\n",
           q_drop_A.n_dropped, q_drop_B.n_dropped, q_drop_A.n_sync_fallback, q_drop_B.n_sync_fallback);
    CHECK(q_drop_A.n_sync_fallback == 0 && q_drop_B.n_sync_fallback == 0 && q_drop_A.n_dropped > 0); // never a stall, and every skip is counted
    CHECK(q_drop_A.peak_extra_bytes <= scaled_mib(6000) + scaled_mib(6300));
    CHECK(q_old_A.n_sync_fallback + q_old_B.n_sync_fallback > 0);                      // the test does fill the queue
    CHECK(q_new_A.n_sync_fallback < q_old_A.n_sync_fallback);                          // and the new rule does not stall where the old one did
    CHECK(q_new_A.n_sync_fallback + q_new_B.n_sync_fallback < q_old_A.n_sync_fallback + q_old_B.n_sync_fallback);
    CHECK(q_new_A.n_full_miss <= q_old_A.n_full_miss && q_new_B.n_full_miss <= q_old_B.n_full_miss);
    CHECK(q_new_A.reprocessed_followup <= q_old_A.reprocessed_followup && q_new_B.reprocessed_followup <= q_old_B.reprocessed_followup);
    CHECK(q_new_A.peak_extra_bytes <= scaled_mib(6000) + scaled_mib(6300) && q_new_B.peak_extra_bytes <= scaled_mib(6000) + scaled_mib(6300));
    // 4. the request order of the prefetch arm (the oldest request goes behind the others) loses sessions to the disk limit with
    //    the SYNCHRONOUS tier as well: it is not an async-writer problem. The measured prefetch arm lost user 1 turn 1 and user 3 turn 3.
    CHECK(sync_B.n_full_miss >= 1);
    CHECK(sync_B.reprocessed_followup > sync_A.reprocessed_followup + 50000);
    {
        bool has_11 = false;
        for (auto & m : sync_B.misses) { has_11 = has_11 || (m.first == 1 && m.second == 1); }
        CHECK(has_11);
    }

    // ---- the second trace (the cost-eviction re-test: 4 slots, 6 users, 2 deep + 4 shallow sessions, disk 16 GiB, RAM 6 GiB):
    // the plain least-recently-used tier re-reads 5,458 tokens per follow-up turn in the replay, the measured LRU arm 5,457.8
    // (LS-EVICTCOST experiment, see the handoff: a GreedyDual-Size victim re-reads 7,835..9,918, measured 9,869: it loses live
    // shallow sessions to dead deep ones; nothing to gain, the LRU arm already finds every entry)
    W = &W_MIX;
    const size_t nM = sizeof(SCHED_MIX_LRU) / sizeof(SCHED_MIX_LRU[0]);
    replay_cfg mc; mc.name = "mix_writeorder"; mc.touch = false;
    const replay_result m_wo = run_replay(mc, SCHED_MIX_LRU, nM, root);
    mc.name = "mix_lru"; mc.touch = true;
    const replay_result m_lru = run_replay(mc, SCHED_MIX_LRU, nM, root);
    printf("-- mix trace, 6 users, 4 slots, disk tier 16 GiB, RAM 6 GiB (schedule of the measured LRU arm)\n");
    print_result("sync tier, write order", m_wo);
    print_result("sync tier, LRU (base)", m_lru);
    CHECK(m_wo.n_full_miss == 0 && m_lru.n_full_miss == 0);
    CHECK(m_wo.reprocessed_followup / (W->n_rows - n_users()) > 5457.0 && m_wo.reprocessed_followup / (W->n_rows - n_users()) < 5459.0);

    std::error_code ec;
    fs::remove_all(root, ec);
    printf("test-prompt-cache-replay: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
