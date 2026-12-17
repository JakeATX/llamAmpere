#pragma once

// Building blocks of the asynchronous prompt-cache disk spill (LLAMA_CACHE_DISK_ASYNC, default off).
// Header-only and free of llama / ggml types, so the queue and rate limit are unit tested with a fake store
// (tests/test-prompt-cache-async.cpp).
//
//   rate_limiter  token bucket in bytes per second, used by the writer thread between chunks of one file.
//   spill_writer  bounded queue of whole-file writes executed by one background thread. The caller keeps the
//                 index (what is on disk); the thread only produces files, and finished jobs come back through
//                 poll() so the caller commits them to its index on its own thread.
//   background_unlinker  deletes files on its own thread (freeing a multi-GB file blocks the caller for tens of ms).
//
// Everything here uses std::thread / std::mutex / std::condition_variable only (Windows builds too).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace pc_async {

inline int64_t steady_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void real_sleep_us(int64_t us) {
    if (us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(us));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// token bucket: acquire(n) returns after n bytes may be written at `rate` bytes/s, with `burst_us` of data allowed
// ahead of the rate. rate <= 0 = unlimited.
class rate_limiter {
public:
    rate_limiter(double bytes_per_s = 0.0, int64_t burst_us = 250000,
                 std::function<int64_t()> clock = steady_us, std::function<void(int64_t)> sleep = real_sleep_us)
        : rate(bytes_per_s), burst(burst_us), clock_us(std::move(clock)), sleep_us(std::move(sleep)) {}

    void set_rate(double bytes_per_s) {
        std::lock_guard<std::mutex> lock(mu);
        rate = bytes_per_s;
    }

    // the waits skipped while the owner was blocked are not paid back by the next job
    void forgive() {
        std::lock_guard<std::mutex> lock(mu);
        next_free = 0;
    }

    double get_rate() const {
        std::lock_guard<std::mutex> lock(mu);
        return rate;
    }

    // microseconds the caller waited; the wait is cut short once cancel() returns true (checked every 20 ms)
    int64_t acquire(uint64_t n, const std::function<bool()> & cancel = nullptr) {
        int64_t wait = 0;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (rate <= 0.0 || n == 0) {
                return 0;
            }
            const int64_t now = clock_us();
            if (next_free < now) {
                next_free = now;
            }
            next_free += (int64_t) ((double) n * 1e6 / rate);
            wait = next_free - now - burst;
        }
        int64_t waited = 0;
        while (wait > 0 && !(cancel && cancel())) {
            const int64_t slice = std::min<int64_t>(wait, 20000);
            sleep_us(slice);
            wait   -= slice;
            waited += slice;
        }
        return waited;
    }

private:
    mutable std::mutex mu;
    double   rate;
    int64_t  burst;
    int64_t  next_free = 0;
    std::function<int64_t()>     clock_us;
    std::function<void(int64_t)> sleep_us;
};

// ---------------------------------------------------------------------------------------------------------------
// Payload: the data a job writes (freed by the thread once written). Meta: small data the caller needs back to
// commit the job (file name, sizes, the prompt it holds, so a load can wait for a job that would be its best hit).
template <class Payload, class Meta>
class spill_writer {
public:
    struct result {
        uint64_t id    = 0;
        bool     ok    = false;
        bool     abandoned = false; // dropped at stop(drop) before it was written
        Meta     meta;
        uint64_t bytes = 0;
        int64_t  t_write_us = 0;    // wall time the thread spent on the job (including rate-limit waits)
    };

    // write(payload, meta, writer): returns true when the file is complete and renamed into place. It should call
    // writer.pace(n) between chunks and stop early (cleaning up its temp file) when writer.aborting() turns true.
    using write_fn = std::function<bool(Payload &, const Meta &, spill_writer &)>;

    // single_job_max: an empty queue accepts one job of up to this many bytes even above the cap (the server passes
    // --cache-ram: an evicted entry came from there, and one ~3 GiB entry must still go through a smaller queue);
    // 0 = the cap is strict. Default: any size.
    spill_writer(write_fn fn, uint64_t max_pending_bytes, double bytes_per_s = 0.0, uint64_t single_job_max = UINT64_MAX)
        : write(std::move(fn)), cap_bytes(max_pending_bytes), single_max(single_job_max), limiter(bytes_per_s) {}

    ~spill_writer() { stop(true); }

    spill_writer(const spill_writer &) = delete;
    spill_writer & operator=(const spill_writer &) = delete;

    // true: queued (the payload was moved from). false: queue full, stopped, or not started; payload untouched.
    // An empty queue always accepts one job, so an entry larger than the cap still goes through the thread.
    bool submit(Payload && payload, Meta meta, uint64_t bytes, uint64_t * id_out = nullptr) {
        std::lock_guard<std::mutex> lock(mu);
        if (stopping) {
            return false;
        }
        bool overshoot = false;
        if (!accepts_locked(pending_bytes_locked(), !jobs.empty(), bytes, &overshoot)) {
            n_rejected++;
            return false;
        }
        if (overshoot) {
            n_overshoot_++;
        }
        if (!thread.joinable()) {
            thread = std::thread([this]() { loop(); });
        }
        job j;
        j.id      = next_id++;
        j.payload = std::make_unique<Payload>(std::move(payload));
        j.meta    = std::move(meta);
        j.bytes   = bytes;
        if (id_out) {
            *id_out = j.id;
        }
        jobs.push_back(std::move(j));
        cv_work.notify_one();
        return true;
    }

    // Soft cap (install before the first submit; off = the strict rule above, exactly as before). On: a non-empty queue
    // that is still below its cap accepts one more job that crosses it, if the job is at most min(single_max, cap) bytes. The
    // queue then holds less than cap + min(single_max, cap) bytes, and a full queue is reached later: a save that would have waited for
    // the writer goes in.
    void set_soft_overshoot(bool on) { soft_overshoot = on; }

    // would a job of `bytes` be accepted right now? (the answer can change before the submit; submit() decides)
    bool would_accept(uint64_t bytes) const {
        std::lock_guard<std::mutex> lock(mu);
        return !stopping && accepts_locked(pending_bytes_locked(), !jobs.empty(), bytes, nullptr);
    }

    struct pulled_job {
        uint64_t id = 0;
        Meta     meta;
        Payload  payload;
        uint64_t bytes = 0;
    };

    // Take queued jobs that have NOT started out of the queue (the one being written stays), when removing them makes room
    // for a new job of `new_bytes` (would_accept turns true). pred(meta) picks the candidates. Nothing is removed
    // otherwise. The jobs come back with their payload, so the caller can drop or re-queue them: nothing is lost here.
    template <class Pred> std::vector<pulled_job> extract_if_room(Pred && pred, uint64_t new_bytes) {
        std::vector<pulled_job> out;
        std::lock_guard<std::mutex> lock(mu);
        if (stopping) {
            return out;
        }
        uint64_t freed = 0;
        size_t   n_cand = 0;
        auto first = jobs.begin();
        if (running && first != jobs.end()) {
            ++first; // the running job keeps its place
        }
        for (auto it = first; it != jobs.end(); ++it) {
            if (pred(it->meta)) {
                freed += it->bytes;
                n_cand++;
            }
        }
        if (n_cand == 0) {
            return out;
        }
        const uint64_t left = pending_bytes_locked() - freed;
        if (!accepts_locked(left, jobs.size() > n_cand, new_bytes, nullptr)) {
            return out;
        }
        for (auto it = first; it != jobs.end();) {
            if (pred(it->meta)) {
                pulled_job pj;
                pj.id      = it->id;
                pj.meta    = std::move(it->meta);
                pj.payload = std::move(*it->payload);
                pj.bytes   = it->bytes;
                out.push_back(std::move(pj));
                it = jobs.erase(it);
            } else {
                ++it;
            }
        }
        cv_done.notify_all();
        return out;
    }

    // finished jobs since the last call (in completion order)
    void poll(std::vector<result> & out) {
        std::lock_guard<std::mutex> lock(mu);
        for (auto & r : done) {
            out.push_back(std::move(r));
        }
        done.clear();
    }

    // block until the job `id` has finished (it is then in the next poll()); returns at once for an unknown id
    void wait(uint64_t id) {
        std::unique_lock<std::mutex> lock(mu);
        cv_done.wait(lock, [&]() { return !is_pending_locked(id); });
    }

    // wait(id) for a caller that is blocking its own main loop: the job moves ahead of the other queued ones (the one
    // running now finishes first) and no rate-limit or read-priority pause is applied until it is done
    void wait_expedited(uint64_t id) {
        std::unique_lock<std::mutex> lock(mu);
        auto it = jobs.begin();
        for (; it != jobs.end() && it->id != id; ++it) {}
        if (it == jobs.end()) {
            return;
        }
        expedite++;
        auto first = jobs.begin();
        if (running && first != it) {
            ++first; // the running job keeps its place
        }
        if (first != it) {
            jobs.splice(first, jobs, it);
        }
        cv_done.wait(lock, [&]() { return !is_pending_locked(id); });
        if (--expedite == 0) {
            limiter.forgive();
        }
    }

    // block until the queue is empty and the thread idle (every job finished); poll() then returns them
    // (the caller is waiting with nothing else to do: the rate limit is lifted meanwhile)
    void drain() {
        std::unique_lock<std::mutex> lock(mu);
        expedite++;
        cv_done.wait(lock, [&]() { return jobs.empty() && !running; });
        if (--expedite == 0) {
            limiter.forgive();
        }
    }

    // stop the thread. drop = false: finish every queued job first (unthrottled); drop = true: abandon queued jobs
    // and abort the one being written (its temp file is the write function's to remove). Idempotent.
    void stop(bool drop) {
        {
            std::lock_guard<std::mutex> lock(mu);
            if (stopping && !thread.joinable()) {
                return;
            }
            stopping = true;
            drop_all = drop;
            if (drop) {
                abort_now.store(true);
            }
            hurry.store(true);
            limiter.set_rate(0.0);
            cv_work.notify_all();
        }
        if (thread.joinable()) {
            thread.join();
        }
    }

    // pending work
    uint64_t pending_bytes() const {
        std::lock_guard<std::mutex> lock(mu);
        return pending_bytes_locked();
    }
    size_t pending_jobs() const {
        std::lock_guard<std::mutex> lock(mu);
        return jobs.size();
    }

    // visit every job that has not finished yet: f(id, meta, bytes). Runs under the queue's lock, keep it short.
    template <class F> void for_each_pending(F && f) const {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto & j : jobs) {
            f(j.id, j.meta, j.bytes);
        }
    }

    // --- for the write function (called on the writer thread) ---
    // rate limit + read priority: while the reader is busy (read_busy() true) the write pauses, at most
    // read_wait_cap_us per call, so reads win the disk without starving writes forever
    void pace(uint64_t n) {
        limiter.acquire(n, [this]() { return abort_now.load() || hurry.load() || expedite.load() > 0; });
        if (read_busy) {
            const int64_t t0 = steady_us();
            while (read_busy() && !aborting() && !hurry.load() && expedite.load() == 0 && steady_us() - t0 < read_wait_cap_us) {
                real_sleep_us(1000);
            }
        }
    }
    bool aborting() const { return abort_now.load(); }

    void set_rate(double bytes_per_s) { limiter.set_rate(bytes_per_s); }

    // read priority: install before the first submit
    void set_read_busy(std::function<bool()> fn, int64_t wait_cap_us = 50000) {
        read_busy        = std::move(fn);
        read_wait_cap_us = wait_cap_us;
    }

    // counters
    uint64_t n_submitted() const { std::lock_guard<std::mutex> lock(mu); return next_id; }
    uint64_t n_rejected_full() const { std::lock_guard<std::mutex> lock(mu); return n_rejected; }
    uint64_t n_overshoot() const { std::lock_guard<std::mutex> lock(mu); return n_overshoot_; }

private:
    struct job {
        uint64_t                 id = 0;
        std::unique_ptr<Payload> payload;
        Meta                     meta;
        uint64_t                 bytes = 0;
    };

    uint64_t pending_bytes_locked() const {
        uint64_t n = 0;
        for (const auto & j : jobs) {
            n += j.bytes;
        }
        return n;
    }

    // the one admission rule: below the cap, or the first job of an empty queue (up to single_max), or (soft cap) one job
    // that crosses the cap while the queue is still below it
    bool accepts_locked(uint64_t pending, bool queue_not_empty, uint64_t bytes, bool * overshoot) const {
        if (pending + bytes <= cap_bytes) {
            return true;
        }
        if (!queue_not_empty && bytes <= single_max) {
            return true;
        }
        if (soft_overshoot && queue_not_empty && pending < cap_bytes && bytes <= std::min(single_max, cap_bytes)) {
            if (overshoot) {
                *overshoot = true;
            }
            return true;
        }
        return false;
    }

    bool is_pending_locked(uint64_t id) const {
        for (const auto & j : jobs) {
            if (j.id == id) {
                return true;
            }
        }
        return false;
    }

    void loop() {
        std::unique_lock<std::mutex> lock(mu);
        for (;;) {
            cv_work.wait(lock, [&]() { return !jobs.empty() || stopping; });
            if (jobs.empty()) {
                break; // stopping with nothing left
            }
            if (stopping && drop_all) {
                // abandon the rest; report them so the caller can release its accounting
                while (!jobs.empty()) {
                    result r;
                    r.id        = jobs.front().id;
                    r.meta      = std::move(jobs.front().meta);
                    r.bytes     = jobs.front().bytes;
                    r.abandoned = true;
                    done.push_back(std::move(r));
                    jobs.pop_front();
                }
                cv_done.notify_all();
                break;
            }
            // the job stays in `jobs` while it runs, so pending bytes and prefix lookups still see it
            job & j = jobs.front();
            running = true;
            abort_now.store(stopping && drop_all);
            lock.unlock();
            const int64_t t0 = steady_us();
            bool ok = false;
            try {
                ok = write(*j.payload, j.meta, *this);
            } catch (...) {
                ok = false;
            }
            j.payload.reset(); // free the buffers before the job leaves the pending count
            const int64_t t_write = steady_us() - t0;
            lock.lock();
            result r;
            r.id         = j.id;
            r.ok         = ok;
            r.meta       = std::move(j.meta);
            r.bytes      = j.bytes;
            r.t_write_us = t_write;
            done.push_back(std::move(r));
            jobs.pop_front();
            running = false;
            cv_done.notify_all();
        }
        running = false;
        cv_done.notify_all();
    }

    write_fn write;
    uint64_t cap_bytes;
    uint64_t single_max;
    rate_limiter limiter;
    std::function<bool()> read_busy;
    int64_t read_wait_cap_us = 50000;

    mutable std::mutex      mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::list<job>          jobs; // list: moving a job never invalidates the reference the thread holds to the running one
    std::vector<result>     done;
    std::thread             thread;
    uint64_t next_id    = 1;
    uint64_t n_rejected = 0;
    uint64_t n_overshoot_ = 0;
    bool     soft_overshoot = false;
    bool     running  = false;
    bool     stopping = false;
    bool     drop_all = false;
    std::atomic<bool> abort_now{false};
    std::atomic<int>  expedite{0}; // callers blocked on the queue: no pauses
    std::atomic<bool> hurry{false}; // stopping: no more rate-limit waits
};

// ---------------------------------------------------------------------------------------------------------------
// deletes files in the background, in the order they were pushed. The destructor finishes the queue first.
class background_unlinker {
public:
    explicit background_unlinker(std::function<void(const std::string &)> fn) : unlink(std::move(fn)) {}

    ~background_unlinker() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
        }
        cv_work.notify_all();
        if (thread.joinable()) {
            thread.join();
        }
    }

    background_unlinker(const background_unlinker &) = delete;
    background_unlinker & operator=(const background_unlinker &) = delete;

    void push(const std::string & file) {
        std::lock_guard<std::mutex> lock(mu);
        if (!thread.joinable()) {
            thread = std::thread([this]() { loop(); });
        }
        files.push_back(file);
        cv_work.notify_one();
    }

    // block until every pushed file has been handled
    void wait() {
        std::unique_lock<std::mutex> lock(mu);
        cv_done.wait(lock, [&]() { return files.empty(); });
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lock(mu);
        for (;;) {
            cv_work.wait(lock, [&]() { return !files.empty() || stopping; });
            if (files.empty()) {
                return;
            }
            const std::string file = files.front(); // stays listed while it is deleted, so wait() covers it
            lock.unlock();
            unlink(file);
            lock.lock();
            files.pop_front();
            if (files.empty()) {
                cv_done.notify_all();
            }
        }
    }

    std::function<void(const std::string &)> unlink;
    std::mutex              mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::list<std::string>  files;
    std::thread             thread;
    bool                    stopping = false;
};

} // namespace pc_async
