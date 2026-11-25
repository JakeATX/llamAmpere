// fork (NVSTRIPE, backlog BC-NV1): CPU-only test of the two-copy striped reader (src/llama-moe-nvme-stripe.cpp).
// Two temp files stand in for the two drives. Every striped read must return the result and the bytes of the plain
// single-file pread; a wrong copy must be refused at open; every failure of the copy (error, short read, truncated
// file) must be served from the first file; and the NVMe tier must return the file's bytes with the stripe on.
#include "llama-moe-nvme-stripe.h"
#include "llama-moe-nvme.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static std::string make_file(const std::vector<char> & bytes) {
    const char * tmp = getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/test-moe-nvme-stripe-XXXXXX";
    const int fd = mkstemp(&path[0]);
    if (fd < 0 || write(fd, bytes.data(), bytes.size()) != (ssize_t) bytes.size()) {
        perror("temp file");
        exit(1);
    }
    fsync(fd);
    close(fd);
    return path;
}

// fault hooks for the copy
static int64_t pread_eio(int, void *, size_t, int64_t) { errno = EIO; return -1; }
static int64_t pread_gone(int, void *, size_t, int64_t) { errno = EBADF; return -1; }
static int64_t pread_short(int fd, void * buf, size_t n, int64_t off) { // half, then end of file
    static std::atomic<int> calls{0};
    return (calls++ % 2 == 0) ? pread(fd, buf, n/2/4096*4096, (off_t) off) : 0;
}
static int64_t pread_once_eio(int fd, void * buf, size_t n, int64_t off) { // a good first part, then an error
    static std::atomic<int> calls{0};
    if (calls++ % 2 == 0) { return pread(fd, buf, n < 4096 ? n : 4096, (off_t) off); }
    errno = EIO;
    return -1;
}

// one request both ways: same return value, same bytes (the guard bytes past the result untouched)
static void compare(llama_moe_nvme_stripe & s, int fd0, const std::vector<char> & bytes, size_t off, size_t n, void * buf_a, void * buf_b) {
    memset(buf_a, 0x5a, n);
    memset(buf_b, 0x5a, n);
    const ssize_t ra = pread(fd0, buf_a, n, (off_t) off);
    const int64_t rb = s.read_at(fd0, buf_b, n, (int64_t) off);
    CHECK(ra == (ssize_t) rb);
    if (ra > 0 && rb == ra) {
        CHECK(memcmp(buf_a, buf_b, (size_t) ra) == 0);
        CHECK(memcmp(buf_b, bytes.data() + off, (size_t) ra) == 0);
    }
}

int main() {
    const size_t size = 6u*1024*1024 + 1234; // not a multiple of the block or of any stripe
    std::vector<char> bytes(size);
    std::mt19937_64 rng(7);
    for (auto & c : bytes) {
        c = (char) rng();
    }
    const std::string p0 = make_file(bytes), p1 = make_file(bytes);
    std::vector<char> bad = bytes;
    bad[size/2 + 99999] ^= 1; // one bit, not in a fingerprint block: the tensor range check or the tier test finds it
    std::vector<char> bad_fp = bytes;
    bad_fp[size - 1] ^= 1;    // in the last block: the open fingerprint finds it
    std::vector<char> shorter(bytes.begin(), bytes.end() - 1);
    const std::string p_bad = make_file(bad), p_fp = make_file(bad_fp), p_short = make_file(shorter);

    const size_t cap = 3u*1024*1024;
    void * buf_a = nullptr, * buf_b = nullptr;
    CHECK(posix_memalign(&buf_a, 4096, cap) == 0 && posix_memalign(&buf_b, 4096, cap) == 0);

    const int fdb = open(p0.c_str(), O_RDONLY);
    CHECK(fdb >= 0);

    // the tier with the stripe on: same bytes as the file; a copy with one changed expert is refused per tensor
    const std::string p2 = make_file(bytes);
    char * map = (char *) mmap(nullptr, size, PROT_READ, MAP_SHARED, fdb, 0);
    CHECK(map != MAP_FAILED);
    const size_t head = 777, stride = 300000;
    const int64_t n_expert = (int64_t) ((size - head) / stride);
    for (int pass = 0; pass < 3; pass++) {
        // 0: env unset (no stripe), 1: a good copy, 2: a copy that differs inside the tensor's middle block
        std::vector<char> mid = bytes;
        mid[(head/4096 + ((head + stride*n_expert - 1)/4096 - head/4096)/2)*4096 + 5] ^= 1;
        const std::string p_mid = make_file(mid);
        if (pass == 0) { unsetenv("LLAMA_MOE_NVME_STRIPE2"); }
        if (pass == 1) { setenv("LLAMA_MOE_NVME_STRIPE2", p2.c_str(), 1); }
        if (pass == 2) { setenv("LLAMA_MOE_NVME_STRIPE2", p_mid.c_str(), 1); }
        setenv("LLAMA_MOE_NVME_STRIPE_KIB", "64", 1);
        {
            llama_moe_nvme_tier tier(4*(stride + 8192), 4);
            CHECK(tier.add(map + head, fdb, head, stride, n_expert, &tier));
            std::vector<std::pair<const void *, size_t>> ranges;
            for (int64_t e = 0; e < n_expert; e += 3) {
                ranges.push_back({ map + head + e*stride, stride });
            }
            tier.ensure_many(ranges);
            for (int64_t e = 0; e < n_expert; e++) {
                const void * p = tier.ensure(map + head + e*stride, stride);
                CHECK(p != nullptr && memcmp(p, bytes.data() + head + e*stride, stride) == 0);
            }
            std::vector<char> dst(stride*n_expert);
            CHECK(tier.read(map + head, dst.size(), dst.data()));
            CHECK(memcmp(dst.data(), bytes.data() + head, dst.size()) == 0);
            CHECK(tier.stats().fallbacks == 0);
            tier.print_stats(pass == 0 ? "unset" : pass == 1 ? "striped" : "refused");
            // the engage proof (process totals) prints only once the copy was really read: not with the env unset
            if (pass < 2) {
                CHECK(llama_moe_nvme_stripe_print_engaged("check") == (pass == 1));
            }
        }
        unlink(p_mid.c_str());
    }
    unsetenv("LLAMA_MOE_NVME_STRIPE2");
    unsetenv("LLAMA_MOE_NVME_STRIPE_KIB");

    // refusals at open: every one leaves the caller on the single-file reader
    CHECK(llama_moe_nvme_stripe::open(fdb, (p1 + ".missing").c_str(), 1 << 20) == nullptr);
    CHECK(llama_moe_nvme_stripe::open(fdb, p0.c_str(), 1 << 20) == nullptr);       // the same file
    CHECK(llama_moe_nvme_stripe::open(fdb, p_short.c_str(), 1 << 20) == nullptr);  // another size
    CHECK(llama_moe_nvme_stripe::open(fdb, p_fp.c_str(), 1 << 20) == nullptr);     // another fingerprint
    CHECK(llama_moe_nvme_stripe::open(-1, p1.c_str(), 1 << 20) == nullptr);
    {
        auto s = llama_moe_nvme_stripe::open(fdb, p_bad.c_str(), 1 << 20); // same size and sampled blocks...
        if (s) {
            CHECK(!s->verify_range(fdb, size/2 + 99999 - 10, 4096));       // ...the range sample still refuses it
            CHECK(s->verify_range(fdb, 0, 8192));
        }
    }

    // byte identity, buffered and O_DIRECT first file, several stripe sizes; helpers 0 (a thread per request) and 2 (persistent)
    for (int pass = 0; pass < 4; pass++) {
        const int direct = pass % 2;
        if (pass >= 2) { setenv("LLAMA_MOE_NVME_STRIPE_HELPERS", "2", 1); } else { unsetenv("LLAMA_MOE_NVME_STRIPE_HELPERS"); }
        const int fd0 = open(p0.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
        if (fd0 < 0) {
            fprintf(stderr, "note: no O_DIRECT in this directory, the direct pass is skipped\n");
            continue;
        }
        for (size_t stripe : { (size_t) 4096, (size_t) 65536, (size_t) 1 << 20, (size_t) 16 << 20 }) {
            auto s = llama_moe_nvme_stripe::open(fd0, p1.c_str(), stripe);
            CHECK(s != nullptr);
            if (!s) {
                continue;
            }
            CHECK(s->stripe_bytes() == stripe);
            CHECK(s->verify_range(fd0, 777, size - 777));
            compare(*s, fd0, bytes, 0, cap, buf_a, buf_b);
            compare(*s, fd0, bytes, size/4096*4096 - 8*4096, 16*4096, buf_a, buf_b); // across the end of the file
            compare(*s, fd0, bytes, (size + 4095)/4096*4096, 4096, buf_a, buf_b);     // past the end: 0
            for (int i = 0; i < 200; i++) {
                size_t off = rng() % size, n = 1 + rng() % cap;
                if (direct || s->stats().direct1 || i % 2 == 0) { // aligned requests (the tier's); odd ones when both are buffered
                    off = off/4096*4096;
                    n = (n + 4095)/4096*4096;
                    if (n > cap) { n = cap; }
                }
                compare(*s, fd0, bytes, off, n, buf_a, buf_b);
            }
            const auto st = s->stats();
            CHECK(st.fallbacks == 0 && !st.dropped);
            if (stripe <= (1u << 20)) {
                CHECK(st.bytes1 > 0 && st.bytes0 > 0);
            } else {
                CHECK(st.bytes1 == 0); // one stripe holds the file: nothing for the copy
            }
        }
        close(fd0);
    }

    // helpers shared by concurrent callers (the tier's read pool): 4 callers, 1 helper, every byte right
    {
        setenv("LLAMA_MOE_NVME_STRIPE_HELPERS", "1", 1);
        auto s = llama_moe_nvme_stripe::open(fdb, p1.c_str(), 65536);
        CHECK(s != nullptr);
        std::atomic<int> wrong{0};
        std::vector<std::thread> callers;
        for (int t = 0; s && t < 4; t++) {
            callers.emplace_back([&, t]() {
                std::mt19937_64 r(100 + t);
                void * buf = nullptr;
                if (posix_memalign(&buf, 4096, 1u << 20) != 0) { wrong += 1; return; }
                for (int i = 0; i < 50; i++) { // aligned requests (the tier's), so an O_DIRECT copy serves them too
                    const size_t n = (64 + r() % 128)*4096, off = (r() % ((size - n)/4096))*4096;
                    const int64_t got = s->read_at(fdb, buf, n, (int64_t) off);
                    wrong += got != (int64_t) n || memcmp(buf, bytes.data() + off, n) != 0;
                }
                free(buf);
            });
        }
        for (auto & c : callers) {
            c.join();
        }
        CHECK(wrong.load() == 0);
        CHECK(!s || s->stats().bytes1 > 0);
        unsetenv("LLAMA_MOE_NVME_STRIPE_HELPERS");
    }

    // failures of the copy: the bytes come from the first file, nothing wrong is returned
    for (auto hook : { &pread_eio, &pread_gone, &pread_short, &pread_once_eio }) {
        auto s = llama_moe_nvme_stripe::open(fdb, p1.c_str(), 65536);
        CHECK(s != nullptr);
        if (!s) {
            continue;
        }
        s->set_test_pread(hook);
        for (int i = 0; i < 40; i++) {
            const size_t off = (rng() % size)/4096*4096;
            compare(*s, fdb, bytes, off, 4096 + (rng() % (cap - 4096))/4096*4096, buf_a, buf_b);
        }
        const auto st = s->stats();
        CHECK(st.fallbacks > 0);
        if (hook == &pread_eio || hook == &pread_gone) {
            CHECK(st.bytes1 == 0);
            CHECK(st.dropped); // 8 failures in a row: the copy is dropped
            const uint64_t fb = st.fallbacks;
            compare(*s, fdb, bytes, 0, cap, buf_a, buf_b);
            CHECK(s->stats().fallbacks == fb); // dropped: plain reads, no more attempts
        }
    }
    {   // the copy is truncated after open (a short read at the real end of that file), then removed
        auto s = llama_moe_nvme_stripe::open(fdb, p1.c_str(), 65536);
        CHECK(s != nullptr);
        if (s) {
            compare(*s, fdb, bytes, 0, cap, buf_a, buf_b);
            CHECK(s->stats().fallbacks == 0 && s->stats().bytes1 > 0);
            CHECK(truncate(p1.c_str(), (off_t) (size/2)) == 0);
            unlink(p1.c_str());
            compare(*s, fdb, bytes, 0, cap, buf_a, buf_b);          // the first half still stripes
            compare(*s, fdb, bytes, size/2/4096*4096 - 65536, cap, buf_a, buf_b);
            compare(*s, fdb, bytes, size - cap, cap, buf_a, buf_b);
            CHECK(s->stats().fallbacks > 0);
        }
    }

    munmap(map, size);
    close(fdb);
    free(buf_a);
    free(buf_b);
    for (const std::string & p : { p0, p1, p2, p_bad, p_fp, p_short }) {
        unlink(p.c_str());
    }
    if (n_fail) {
        fprintf(stderr, "test-moe-nvme-stripe: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-moe-nvme-stripe: OK\n");
    return 0;
}

#else

int main() {
    printf("test-moe-nvme-stripe: skipped (Linux only)\n");
    return 0;
}

#endif
