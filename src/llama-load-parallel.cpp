#include "llama-load-parallel.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
// not used on Windows: llama_load_parallel_threads() returns 0 there, so the class is never constructed
#else
#include <unistd.h>
#endif

int llama_load_parallel_threads() {
#ifdef _WIN32
    return 0;
#else
    const char * e = getenv("LLAMA_LOAD_PARALLEL");
    if (e == nullptr || e[0] == '\0') {
        return 0;
    }
    const int v = atoi(e);
    return v <= 1 ? 0 : std::min(v, 32);
#endif
}

llama_load_parallel::llama_load_parallel(std::vector<job> jobs_in, int n_threads, size_t chunk_bytes)
    : jobs(std::move(jobs_in)) {
    chunk_bytes = std::max<size_t>(chunk_bytes, 1);
    left.assign(jobs.size(), 0);
    err.assign(jobs.size(), std::string());
    for (size_t j = 0; j < jobs.size(); ++j) {
        for (size_t a = 0; a < jobs[j].len; a += chunk_bytes) {
            chunks.push_back({ j, a, std::min(chunk_bytes, jobs[j].len - a) });
            left[j]++;
        }
    }
    const int n = (int) std::min<size_t>((size_t) std::max(n_threads, 1), std::max<size_t>(chunks.size(), 1));
    for (int i = 0; i < n && !chunks.empty(); ++i) {
        pool.emplace_back([this]() { worker(); });
    }
}

llama_load_parallel::~llama_load_parallel() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
    }
    cv.notify_all();
    for (auto & t : pool) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void llama_load_parallel::worker() {
#ifndef _WIN32
    for (;;) {
        size_t k;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (stop || next >= chunks.size()) {
                return;
            }
            k = next++;
        }
        const chunk & c = chunks[k];
        const job & jb = jobs[c.job];
        size_t got = 0;
        std::string e;
        while (got < c.len) {
            const ssize_t n = pread(jb.fd, (char *) jb.dst + c.offs + got, c.len - got, (off_t) (jb.offs + c.offs + got));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n < 0) {
                e = std::string("read error: ") + strerror(errno);
                break;
            }
            if (n == 0) {
                e = "unexpectedly reached end of file";
                break;
            }
            got += (size_t) n;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!e.empty() && err[c.job].empty()) {
                err[c.job] = e;
            }
            done_bytes += got;
            left[c.job]--;
        }
        cv.notify_all();
    }
#endif
}

void llama_load_parallel::wait(size_t j) {
    std::unique_lock<std::mutex> lk(mtx);
    cv.wait(lk, [&]() { return left[j] == 0; });
    if (!err[j].empty()) {
        throw std::runtime_error(err[j]);
    }
}

void llama_load_parallel::wait_all() {
    for (size_t j = 0; j < jobs.size(); ++j) {
        wait(j);
    }
}
