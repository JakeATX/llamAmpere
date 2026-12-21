// fork (SWP-LOADFAST): the background parallel reader of host tensors (src/llama-load-parallel.{h,cpp}).
//   test-load-parallel            correctness: random file, odd offsets / lengths / chunk sizes, 1..8 readers, byte compare
//                                 with a sequential read; short read past EOF throws on wait(); an unwaited reader is
//                                 destroyed cleanly; env parser
//   test-load-parallel BENCH FILE [GiB=3] [threads=1,2,4,8]
//                                 timing on a real file: for each reader count, a cold run (POSIX_FADV_DONTNEED on FILE
//                                 first: drops this file's clean pages without root, only use it on a private copy) and a
//                                 warm run; prints MiB/s and the page-cache residency measured with mincore before each run
#include "../src/llama-load-parallel.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static void test_correct() {
    char path[] = "/tmp/test-load-parallel-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) { return; }
    std::mt19937_64 rng(20261221);
    const size_t size = (size_t) 24 << 20;
    std::vector<uint8_t> src(size);
    for (auto & b : src) { b = (uint8_t) rng(); }
    CHECK(write(fd, src.data(), size) == (ssize_t) size);
    for (int threads : { 1, 2, 3, 8 }) {
        for (size_t chunk : { (size_t) 4096, (size_t) (1 << 20) + 3, (size_t) 64 << 20 }) {
            std::vector<llama_load_parallel::job> jobs;
            std::vector<std::vector<uint8_t>> dst;
            size_t off = 0;
            while (off < size) {
                size_t len = std::min<size_t>(size - off, rng() % (3u << 20));
                if (rng() % 9 == 0) { len = 0; }
                dst.emplace_back(len + 1, 0xAB);
                off += 0;
                jobs.push_back({ fd, off, dst.back().data(), len });
                off += len + (rng() % 7);
            }
            llama_load_parallel par(jobs, threads, chunk);
            // wait in a shuffled order, like the loop waiting on tensors in its own order
            std::vector<size_t> order(jobs.size());
            for (size_t i = 0; i < order.size(); ++i) { order[i] = i; }
            std::shuffle(order.begin(), order.end(), rng);
            bool ok = true;
            for (size_t j : order) {
                par.wait(j);
                ok = ok && (jobs[j].len == 0 || memcmp(dst[j].data(), src.data() + jobs[j].offs, jobs[j].len) == 0);
                ok = ok && dst[j][jobs[j].len] == 0xAB; // nothing written past the tensor
            }
            CHECK(ok);
            size_t want = 0;
            for (const auto & jb : jobs) { want += jb.len; }
            CHECK(par.bytes_read() == want);
        }
    }
    // past the end of the file: a short read must throw, not return half a tensor
    {
        std::vector<uint8_t> d(4096);
        llama_load_parallel par({ { fd, size - 100, d.data(), 4096 } }, 4, 1024);
        bool threw = false;
        try { par.wait(0); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
    }
    // bad fd: read error throws
    {
        std::vector<uint8_t> d(4096);
        llama_load_parallel par({ { -1, 0, d.data(), 4096 } }, 2);
        bool threw = false;
        try { par.wait_all(); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
    }
    // destroyed without waiting (early return / exception in the loader): joins cleanly
    {
        std::vector<uint8_t> d(size);
        llama_load_parallel par({ { fd, 0, d.data(), size } }, 4, 4096);
    }
    close(fd);
    unlink(path);
}

static void set_env(const char * v) { if (v) { setenv("LLAMA_LOAD_PARALLEL", v, 1); } else { unsetenv("LLAMA_LOAD_PARALLEL"); } }
static void test_env() {
    set_env(nullptr); CHECK(llama_load_parallel_threads() == 0);
    set_env("");      CHECK(llama_load_parallel_threads() == 0);
    set_env("0");     CHECK(llama_load_parallel_threads() == 0);
    set_env("1");     CHECK(llama_load_parallel_threads() == 0);
    set_env("4");     CHECK(llama_load_parallel_threads() == 4);
    set_env("999");   CHECK(llama_load_parallel_threads() == 32);
    set_env("-3");    CHECK(llama_load_parallel_threads() == 0);
    set_env(nullptr);
}

static double resident_pct(int fd, size_t len) {
    void * m = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { return -1; }
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    std::vector<unsigned char> v((len + pg - 1) / pg);
    double pct = -1;
    if (mincore(m, len, v.data()) == 0) {
        size_t n = 0;
        for (unsigned char c : v) { n += c & 1; }
        pct = 100.0 * (double) n / (double) v.size();
    }
    munmap(m, len);
    return pct;
}

static int bench(const char * file, double gib, const std::vector<int> & threads) {
    const int fd = open(file, O_RDONLY);
    if (fd < 0) { perror(file); return 1; }
    struct stat st; fstat(fd, &st);
    const size_t len = std::min<size_t>((size_t) st.st_size, (size_t) (gib * 1073741824.0));
    std::vector<uint8_t> dst(len);
    memset(dst.data(), 0, len); // fault the destination in first: the loader's host buffers are allocated before the read
    // jobs shaped like a model: tensors of 1..300 MiB in file order
    std::mt19937_64 rng(7);
    std::vector<llama_load_parallel::job> jobs;
    for (size_t off = 0; off < len; ) {
        const size_t l = std::min<size_t>(len - off, ((size_t) 1 << 20) * (1 + rng() % 300));
        jobs.push_back({ fd, off, dst.data() + off, l });
        off += l;
    }
    fprintf(stderr, "bench %s: %.2f GiB in %zu tensors\n", file, len / 1073741824.0, jobs.size());
    for (int t : threads) {
        for (int warm = 0; warm < 2; ++warm) {
            if (!warm) { posix_fadvise(fd, 0, (off_t) len, POSIX_FADV_DONTNEED); }
            const double res = resident_pct(fd, len);
            const auto t0 = std::chrono::steady_clock::now();
            if (t <= 1) {
                // the old path: one sequential read() per tensor
                for (const auto & jb : jobs) {
                    size_t got = 0;
                    lseek(fd, (off_t) jb.offs, SEEK_SET);
                    while (got < jb.len) { const ssize_t n = read(fd, (char *) jb.dst + got, jb.len - got); if (n <= 0) { break; } got += (size_t) n; }
                }
            } else {
                llama_load_parallel par(jobs, t);
                par.wait_all();
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("BENCH threads=%d %s resident_before=%.1f%% seconds=%.3f MiB/s=%.0f\n", t, warm ? "warm" : "cold", res, s, len / 1048576.0 / s);
            fflush(stdout);
        }
    }
    close(fd);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && strcmp(argv[1], "BENCH") == 0) {
        std::vector<int> th = { 1, 2, 4, 8 };
        if (argc >= 5) {
            th.clear();
            for (const char * p = argv[4]; *p; ) { th.push_back(atoi(p)); while (*p && *p != ',') { ++p; } if (*p) { ++p; } }
        }
        return bench(argv[2], argc >= 4 ? atof(argv[3]) : 3.0, th);
    }
    test_correct();
    test_env();
    if (n_fail) { fprintf(stderr, "test-load-parallel: %d FAILED\n", n_fail); return 1; }
    fprintf(stderr, "test-load-parallel: OK\n");
    return 0;
}
