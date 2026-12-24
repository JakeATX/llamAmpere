#pragma once
// fork (SWP-LOADFAST): background parallel reads of host tensors that the loader used to read one by one with read().
// Opt-in: LLAMA_LOAD_PARALLEL=N (2..32 readers); unset, 0 or 1 = off (the sequential read, byte for byte the old path).
// Each job is one tensor: len bytes at file offset offs of fd into dst. Jobs are split into chunks of chunk_bytes that
// the readers take in job order with pread() (no shared file position, so the caller may keep using the FILE / fd
// sequentially for other tensors). wait(j) blocks until job j is complete and rethrows a read error or short read.
// The destructor cancels what is not started and joins every reader (exceptions and early returns are safe).
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// LLAMA_LOAD_PARALLEL: 0 = off, else the reader count (clamped to 2..32)
int llama_load_parallel_threads();

class llama_load_parallel {
public:
    struct job {
        int      fd   = -1;
        size_t   offs = 0;
        void *   dst  = nullptr;
        size_t   len  = 0;
    };
    llama_load_parallel(std::vector<job> jobs, int n_threads, size_t chunk_bytes = (size_t) 64 << 20);
    ~llama_load_parallel();
    llama_load_parallel(const llama_load_parallel &) = delete;
    llama_load_parallel & operator=(const llama_load_parallel &) = delete;

    void   wait(size_t j);          // throws std::runtime_error on a failed / short read of job j
    void   wait_all();              // throws on the first failed job
    size_t bytes_read() const { return done_bytes; }
    size_t n_jobs() const { return jobs.size(); }

private:
    struct chunk { size_t job, offs, len; };
    void worker();

    std::vector<job>         jobs;
    std::vector<chunk>       chunks;
    std::vector<size_t>      left;    // chunks of a job not finished yet
    std::vector<std::string> err;     // first error of a job
    std::mutex               mtx;
    std::condition_variable  cv;
    size_t                   next = 0;
    bool                     stop = false;
    size_t                   done_bytes = 0;
    std::vector<std::thread> pool;
};
