#include "llama-moe-nvme-stripe.h"

// fork (NVSTRIPE, backlog BC-NV1): see llama-moe-nvme-stripe.h. Linux only; elsewhere nothing is ever opened.

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

const char * llama_moe_nvme_stripe_env_path() {
    const char * v = getenv("LLAMA_MOE_NVME_STRIPE2");
    return v && *v ? v : nullptr;
}

#if defined(__linux__)

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr size_t   stripe_align      = 4096;      // page and O_DIRECT alignment
constexpr size_t   stripe_thread_min = 256*1024;  // below this much on the copy, a request is read on one thread
constexpr int      stripe_fail_max   = 8;         // failures in a row before the copy is dropped
constexpr int      stripe_fp_blocks  = 32;        // sampled blocks of the open-time fingerprint

// process totals, for the engage proof
std::atomic<uint64_t> g_bytes0{0}, g_bytes1{0}, g_requests{0}, g_fallbacks{0}, g_helped{0};

struct aligned_block {
    void * p = nullptr;
    aligned_block() { if (posix_memalign(&p, stripe_align, stripe_align) != 0) { p = nullptr; } }
    ~aligned_block() { free(p); }
};

// read [off, off + len) until `need` bytes are in; returns the bytes read, *err the errno of a failed read
size_t read_full(llama_moe_nvme_stripe::pread_fn fn, int fd, char * p, size_t len, size_t need, off_t off, int * err) {
    size_t got = 0;
    *err = 0;
    while (got < need) {
        const int64_t r = fn ? fn(fd, p + got, len - got, (int64_t) off + (int64_t) got) : pread(fd, p + got, len - got, off + (off_t) got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            *err = errno ? errno : EIO;
            break;
        }
        if (r == 0) {
            break; // end of file
        }
        got += (size_t) r;
        if (got > len) { // a broken reader: never trust it
            *err = EIO;
            got = 0;
            break;
        }
    }
    return got;
}

// one 4 KiB block at an aligned offset; the bytes past the end of the file are zero. false on a read error.
bool read_block(int fd, size_t off, size_t size, char * blk) {
    memset(blk, 0, stripe_align);
    const size_t need = off < size ? (size - off < stripe_align ? size - off : stripe_align) : 0;
    int err = 0;
    return read_full(nullptr, fd, blk, stripe_align, need, (off_t) off, &err) >= need && err == 0;
}

// FNV-1a over the size and the sampled blocks; false on a read error
bool fingerprint_of(int fd, size_t size, uint64_t * out) {
    aligned_block blk;
    if (blk.p == nullptr) {
        return false;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const unsigned char * p, size_t n) {
        for (size_t i = 0; i < n; i++) {
            h = (h ^ p[i]) * 1099511628211ull;
        }
    };
    const uint64_t sz = size;
    mix((const unsigned char *) &sz, sizeof(sz));
    const size_t n_blocks = (size + stripe_align - 1) / stripe_align;
    size_t prev = (size_t) -1;
    for (int i = 0; i < stripe_fp_blocks && n_blocks > 0; i++) {
        const size_t b = stripe_fp_blocks > 1 ? (size_t) ((double) (n_blocks - 1) * i / (stripe_fp_blocks - 1)) : 0;
        if (b == prev) {
            continue;
        }
        prev = b;
        if (!read_block(fd, b*stripe_align, size, (char *) blk.p)) {
            return false;
        }
        mix((const unsigned char *) blk.p, stripe_align);
    }
    *out = h;
    return true;
}

} // namespace

struct llama_moe_nvme_stripe::impl {
    int fd1 = -1;
    bool direct1 = false;
    size_t size = 0;
    size_t stripe = 0;
    uint64_t fp = 0;
    std::string path;
    std::atomic<pread_fn> test_pread{nullptr};
    std::atomic<pread_fn> test_pread0{nullptr};
    std::atomic<uint64_t> helped{0};
    std::atomic<bool> dropped{false};
    std::atomic<int> fails_in_row{0};
    std::atomic<uint64_t> bytes0{0}, bytes1{0}, requests{0}, fallbacks{0}, fallback_bytes{0};

    // LLAMA_MOE_NVME_STRIPE_HELPERS=N (default 0 = one new thread per large request, as before): N persistent threads
    // that read the copy's half of large requests, so no thread is created per request
    std::mutex              hmtx;
    std::condition_variable hcv;
    std::deque<std::function<void()>> hjobs;
    std::vector<std::thread> helpers;
    bool hstop = false;

    void start_helpers(int n) {
        for (int i = 0; i < n; i++) {
            try {
                helpers.emplace_back([this]() {
                    for (;;) {
                        std::function<void()> job;
                        {
                            std::unique_lock<std::mutex> lk(hmtx);
                            hcv.wait(lk, [this]() { return hstop || !hjobs.empty(); });
                            if (hjobs.empty()) {
                                return; // stopping, nothing left
                            }
                            job = std::move(hjobs.front());
                            hjobs.pop_front();
                        }
                        job();
                    }
                });
            } catch (const std::system_error &) {
                break; // fewer helpers; with none the per-request path is used
            }
        }
    }

    // run fn on a helper; false when there is none (the caller then reads it itself or on its own thread)
    bool post(std::function<void()> fn) {
        if (helpers.empty()) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(hmtx);
            hjobs.push_back(std::move(fn));
        }
        hcv.notify_one();
        return true;
    }

    ~impl() {
        {
            std::lock_guard<std::mutex> lk(hmtx);
            hstop = true;
        }
        hcv.notify_all();
        for (auto & t : helpers) {
            t.join();
        }
        if (fd1 >= 0) {
            close(fd1);
        }
    }
};

llama_moe_nvme_stripe::llama_moe_nvme_stripe() : pimpl(std::make_unique<impl>()) {}
llama_moe_nvme_stripe::~llama_moe_nvme_stripe() = default;

std::shared_ptr<llama_moe_nvme_stripe> llama_moe_nvme_stripe::open(int fd0, const char * path, size_t stripe_bytes) {
    auto refuse = [&](const char * why) {
        fprintf(stderr, "llama_moe_nvme_stripe: %s: %s; single-file reads\n", path ? path : "(null)", why);
        return std::shared_ptr<llama_moe_nvme_stripe>();
    };
    if (fd0 < 0 || path == nullptr || *path == '\0') {
        return refuse("no file");
    }
    struct stat st0, st1;
    if (fstat(fd0, &st0) != 0 || !S_ISREG(st0.st_mode)) {
        return refuse("the model file is not a regular file");
    }
    bool direct1 = true;
    int fd1 = ::open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd1 < 0) {
        direct1 = false;
        fd1 = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd1 < 0) {
            return refuse("cannot open the second copy");
        }
    }
    std::shared_ptr<llama_moe_nvme_stripe> s(new llama_moe_nvme_stripe());
    impl & P = *s->pimpl;
    P.fd1 = fd1; // closed by ~impl on every refusal below
    if (fstat(fd1, &st1) != 0 || !S_ISREG(st1.st_mode)) {
        return refuse("the second copy is not a regular file");
    }
    if (st0.st_dev == st1.st_dev && st0.st_ino == st1.st_ino) {
        return refuse("the second copy is the model file itself");
    }
    if (st0.st_size != st1.st_size || st0.st_size <= 0) {
        return refuse("the second copy has another size");
    }
    P.size = (size_t) st0.st_size;
    aligned_block blk;
    if (blk.p == nullptr) {
        return refuse("out of memory");
    }
    if (direct1 && pread(fd1, blk.p, stripe_align, 0) < 0 && errno == EINVAL) {
        // this filesystem refuses O_DIRECT: buffered reads, the page cache dropped behind them
        close(fd1);
        P.fd1 = fd1 = ::open(path, O_RDONLY | O_CLOEXEC);
        direct1 = false;
        if (fd1 < 0) {
            return refuse("cannot open the second copy");
        }
    }
    P.direct1 = direct1;
    // both files are sampled with aligned 4 KiB preads (right for an O_DIRECT fd0 too; no file position is moved)
    uint64_t fp0 = 0, fp1 = 0;
    if (!fingerprint_of(fd0, P.size, &fp0) || !fingerprint_of(fd1, P.size, &fp1)) {
        return refuse("cannot read the fingerprint blocks");
    }
    if (fp0 != fp1) {
        return refuse("the second copy has another content fingerprint");
    }
    P.fp = fp0;
    P.stripe = stripe_bytes / stripe_align * stripe_align;
    if (P.stripe < stripe_align) {
        P.stripe = stripe_align;
    }
    P.path = path;
    if (const char * h = getenv("LLAMA_MOE_NVME_STRIPE_HELPERS")) {
        const long n = atol(h);
        P.start_helpers(n > 0 ? (int) (n < 64 ? n : 64) : 0);
    }
    fprintf(stderr, "llama_moe_nvme_stripe: armed: %s, %.2f MiB, fingerprint %016llx, stripe %zu KiB, %s, %zu helper thread(s)%s\n", path,
            P.size/1048576.0, (unsigned long long) fp0, P.stripe/1024, direct1 ? "O_DIRECT" : "buffered", P.helpers.size(),
            st0.st_dev == st1.st_dev ? " (WARNING: both copies are on one device, no speedup expected)" : "");
    return s;
}

int64_t llama_moe_nvme_stripe::read_at(int fd0, void * buf, size_t n, int64_t off) {
    impl & P = *pimpl;
    const size_t o0 = (size_t) off;
    auto plain0 = [&]() -> int64_t {
        const ssize_t r = pread(fd0, buf, n, (off_t) off);
        if (r > 0) {
            P.bytes0 += (uint64_t) r;
            g_bytes0 += (uint64_t) r;
        }
        return (int64_t) r;
    };
    if (n == 0 || off < 0 || o0 >= P.size || n > SIZE_MAX - o0 || o0 + n > SIZE_MAX - P.stripe || P.dropped.load(std::memory_order_relaxed)) {
        return plain0();
    }
    const size_t end = o0 + n;
    if (o0 / P.stripe == (end - 1) / P.stripe && (o0 / P.stripe) % 2 == 0) {
        return plain0(); // inside one stripe of the model file
    }
    if (P.direct1 && ((((uintptr_t) buf) | o0 | n) & (stripe_align - 1)) != 0) {
        return plain0(); // not an O_DIRECT shaped request: the copy cannot serve it
    }
    struct piece { size_t o, len, need, got; int err; bool d1; };
    std::vector<piece> pieces;
    size_t bytes_d1 = 0;
    bool any_d0 = false;
    for (size_t o = o0; o < end;) {
        const size_t s = o / P.stripe;
        const size_t e = (s + 1)*P.stripe < end ? (s + 1)*P.stripe : end;
        const size_t need = o >= P.size ? 0 : (e < P.size ? e : P.size) - o; // the bytes the file has in [o, e)
        const bool d1 = s % 2 == 1 && need > 0;
        pieces.push_back({ o, e - o, need, 0, 0, d1 });
        bytes_d1 += d1 ? need : 0;
        any_d0 = any_d0 || (!d1 && need > 0);
        o = e;
    }
    char * out = (char *) buf;
    const pread_fn fn1 = P.test_pread.load(std::memory_order_relaxed);
    const pread_fn fn0 = P.test_pread0.load(std::memory_order_relaxed);
    auto run = [&](bool d1) {
        for (piece & p : pieces) {
            if (p.d1 != d1 || p.need == 0) {
                continue;
            }
            p.got = read_full(d1 ? fn1 : fn0, d1 ? P.fd1 : fd0, out + (p.o - o0), p.len, p.need, (off_t) p.o, &p.err);
            if (d1 && !P.direct1 && p.got > 0) {
                posix_fadvise(P.fd1, (off_t) p.o, (off_t) p.got, POSIX_FADV_DONTNEED);
            }
            if (!d1 && p.got < p.need) {
                break; // the model file itself is short here: the caller gets the prefix
            }
        }
    };
    bool threaded = false;
    if (any_d0 && bytes_d1 >= stripe_thread_min && !P.helpers.empty()) {
        // [HELPERS] the copy's half on a persistent helper, the model file's half here
        std::mutex dm;
        std::condition_variable dcv;
        bool done = false;
        threaded = P.post([&]() {
            run(true);
            std::lock_guard<std::mutex> lk(dm);
            done = true;
            dcv.notify_one();
        });
        if (threaded) {
            P.helped++; g_helped++;
            run(false);
            std::unique_lock<std::mutex> lk(dm);
            dcv.wait(lk, [&]() { return done; });
        }
    }
    if (!threaded && any_d0 && bytes_d1 >= stripe_thread_min) {
        try {
            std::thread t(run, true);
            threaded = true;
            run(false);
            t.join();
        } catch (const std::system_error &) {
            threaded = false; // no thread: read the copy's stripes here
        }
    }
    if (!threaded) {
        run(true);
        run(false);
    }
    // every stripe the copy did not deliver in full is read again from the model file
    uint64_t b0 = 0, b1 = 0, nfb = 0, fbb = 0;
    for (piece & p : pieces) {
        if (!p.d1) {
            b0 += p.got;
            continue;
        }
        if (p.got >= p.need && p.err == 0) {
            b1 += p.need;
            continue;
        }
        p.got = read_full(nullptr, fd0, out + (p.o - o0), p.len, p.need, (off_t) p.o, &p.err);
        nfb++;
        fbb += p.got;
        b0 += p.got;
    }
    if (nfb > 0) {
        if (P.fails_in_row.fetch_add((int) nfb) + (int) nfb >= stripe_fail_max && !P.dropped.exchange(true)) {
            fprintf(stderr, "llama_moe_nvme_stripe: %s: %d failed reads in a row, the second copy is dropped; "
                    "single-file reads\n", P.path.c_str(), stripe_fail_max);
        }
    } else if (b1 > 0) {
        P.fails_in_row.store(0, std::memory_order_relaxed);
    }
    P.bytes0 += b0; P.bytes1 += b1; P.fallbacks += nfb; P.fallback_bytes += fbb; P.requests += b1 > 0 ? 1 : 0;
    g_bytes0 += b0; g_bytes1 += b1; g_fallbacks += nfb; g_requests += b1 > 0 ? 1 : 0;
    // the result of the plain call: the bytes in from `off` without a gap
    size_t total = 0;
    for (const piece & p : pieces) {
        if (p.got >= p.need) {
            total += p.need;
            continue;
        }
        total += p.got;
        if (total == 0 && p.err != 0) {
            errno = p.err;
            return -1;
        }
        break;
    }
    return (int64_t) total;
}

bool llama_moe_nvme_stripe::verify_range(int fd0, size_t off, size_t len) {
    impl & P = *pimpl;
    if (len == 0 || off >= P.size || len > P.size - off) {
        return false;
    }
    aligned_block a, b;
    if (a.p == nullptr || b.p == nullptr) {
        return false;
    }
    const size_t first = off / stripe_align, last = (off + len - 1) / stripe_align;
    const size_t blocks[3] = { first, first + (last - first)/2, last };
    for (int i = 0; i < 3; i++) {
        if (i > 0 && blocks[i] == blocks[i - 1]) {
            continue;
        }
        const size_t o = blocks[i]*stripe_align;
        if (!read_block(fd0, o, P.size, (char *) a.p) || !read_block(P.fd1, o, P.size, (char *) b.p) ||
                memcmp(a.p, b.p, stripe_align) != 0) {
            return false;
        }
    }
    return true;
}

llama_moe_nvme_stripe_stats llama_moe_nvme_stripe::stats() const {
    const impl & P = *pimpl;
    llama_moe_nvme_stripe_stats s;
    s.bytes0 = P.bytes0; s.bytes1 = P.bytes1; s.requests = P.requests;
    s.fallbacks = P.fallbacks; s.fallback_bytes = P.fallback_bytes;
    s.direct1 = P.direct1; s.dropped = P.dropped;
    s.helped = P.helped; s.helpers = P.helpers.size();
    return s;
}

size_t llama_moe_nvme_stripe::stripe_bytes() const { return pimpl->stripe; }
uint64_t llama_moe_nvme_stripe::fingerprint() const { return pimpl->fp; }
void llama_moe_nvme_stripe::set_test_pread(pread_fn fn) { pimpl->test_pread = fn; }
void llama_moe_nvme_stripe::set_test_pread0(pread_fn fn) { pimpl->test_pread0 = fn; }

std::shared_ptr<llama_moe_nvme_stripe> llama_moe_nvme_stripe_for_fd(int fd0) {
    const char * path = llama_moe_nvme_stripe_env_path();
    struct stat st;
    if (path == nullptr || fd0 < 0 || fstat(fd0, &st) != 0) {
        return nullptr;
    }
    // one object per model file; a refused file is not opened (or logged) again
    struct slot { std::weak_ptr<llama_moe_nvme_stripe> w; bool refused = false; };
    static std::mutex mtx;
    static std::map<std::pair<uint64_t, uint64_t>, slot> slots;
    std::lock_guard<std::mutex> lk(mtx);
    slot & sl = slots[{ (uint64_t) st.st_dev, (uint64_t) st.st_ino }];
    if (sl.refused) {
        return nullptr;
    }
    if (auto s = sl.w.lock()) {
        return s;
    }
    size_t kib = 1024;
    if (const char * v = getenv("LLAMA_MOE_NVME_STRIPE_KIB")) {
        const long x = atol(v);
        if (x >= 4 && x <= 1048576) {
            kib = (size_t) x;
        }
    }
    auto s = llama_moe_nvme_stripe::open(fd0, path, kib*1024);
    sl.refused = s == nullptr;
    sl.w = s;
    return s;
}

bool llama_moe_nvme_stripe_print_engaged(const char * tag) {
    const uint64_t b0 = g_bytes0, b1 = g_bytes1;
    if (b1 == 0) {
        return false;
    }
    fprintf(stderr, "llama_moe_nvme_stripe: ENGAGED %s: drive0 %llu bytes drive1 %llu bytes (%.1f%% on drive1), "
            "%llu striped requests, %llu fallbacks, %llu helper-served\n", tag ? tag : "", (unsigned long long) b0, (unsigned long long) b1,
            100.0*b1/(double) (b0 + b1), (unsigned long long) g_requests.load(), (unsigned long long) g_fallbacks.load(),
            (unsigned long long) g_helped.load());
    return true;
}

#else // not Linux: never opened

struct llama_moe_nvme_stripe::impl {};
llama_moe_nvme_stripe::llama_moe_nvme_stripe() {}
llama_moe_nvme_stripe::~llama_moe_nvme_stripe() = default;
std::shared_ptr<llama_moe_nvme_stripe> llama_moe_nvme_stripe::open(int, const char *, size_t) { return nullptr; }
int64_t llama_moe_nvme_stripe::read_at(int, void *, size_t, int64_t) { return -1; }
bool llama_moe_nvme_stripe::verify_range(int, size_t, size_t) { return false; }
llama_moe_nvme_stripe_stats llama_moe_nvme_stripe::stats() const { return {}; }
size_t llama_moe_nvme_stripe::stripe_bytes() const { return 0; }
uint64_t llama_moe_nvme_stripe::fingerprint() const { return 0; }
void llama_moe_nvme_stripe::set_test_pread(pread_fn) {}
void llama_moe_nvme_stripe::set_test_pread0(pread_fn) {}
std::shared_ptr<llama_moe_nvme_stripe> llama_moe_nvme_stripe_for_fd(int) { return nullptr; }
bool llama_moe_nvme_stripe_print_engaged(const char *) { return false; }

#endif
