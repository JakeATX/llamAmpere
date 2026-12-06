// LLAMA_MOE_ARENA_STRIPE=1: the expert arena's parallel load reading alternate stripes from a second copy of the file.
// Temp file + identical copy (same filesystem is fine for correctness); two expert tensors at unaligned offsets with
// padded destination strides. Every arm must give the arena exactly the file's bytes:
//   off    : stripe flag unset (plain reads), the copy is never touched
//   stripe : LLAMA_MOE_ARENA_STRIPE=1 + LLAMA_MOE_NVME_STRIPE2=<copy>, stripe 64 KiB, 1 MiB chunks: drive1 bytes > 0
//   helper : the same with LLAMA_MOE_NVME_STRIPE_HELPERS=2
//   nocopy : flag on but LLAMA_MOE_NVME_STRIPE2 unset: plain reads
//   retry  : striped, the model file's stripes fail (test hook, EINVAL): every striped read comes back short and the arena
//            reads the item again with plain buffered reads (d695bf76b); still bit-exact
// O_DIRECT: the copy is opened with O_DIRECT when $TMPDIR's filesystem allows it (tmpfs does not: buffered). The mode used is
// printed; LLAMA_TEST_REQUIRE_DIRECT=1 makes a buffered copy a failure (run with TMPDIR on an ext4 / xfs disk).
#include "llama-moe-arena.h"
#include "llama-moe-nvme-stripe.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static std::string make_file(const std::vector<char> & bytes) {
    const char * tmp = getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/test-moe-arena-stripe-XXXXXX";
    const int fd = mkstemp(&path[0]);
    if (fd < 0 || write(fd, bytes.data(), bytes.size()) != (ssize_t) bytes.size()) { perror("temp file"); exit(1); }
    fsync(fd);
    close(fd);
    return path;
}

static int64_t pread_einval(int, void *, size_t, int64_t) { errno = EINVAL; return -1; }

struct tensor_spec { size_t off, expert_bytes; int64_t n_expert; size_t stride; };

int main() {
    const size_t size = 7u*1024*1024 + 333;
    std::vector<char> bytes(size);
    std::mt19937_64 rng(11);
    for (auto & c : bytes) { c = (char) (rng() & 0xff); }
    const std::string p0 = make_file(bytes), p1 = make_file(bytes);
    const tensor_spec specs[] = { { 4096 + 100, 70000, 20, 70016 }, { 2u*1024*1024 + 7, 33333, 30, 33344 } };

    setenv("LLAMA_MOE_ARENA_CHUNK_MIB", "1", 1);
    setenv("LLAMA_MOE_ARENA_THREADS", "4", 1);
    setenv("LLAMA_MOE_NVME_STRIPE_KIB", "64", 1);
    const char * arms[] = { "off", "stripe", "helper", "nocopy", "retry" };
    for (int arm = 0; arm < 5; ++arm) {
        if (arm == 0) { unsetenv("LLAMA_MOE_ARENA_STRIPE"); } else { setenv("LLAMA_MOE_ARENA_STRIPE", "1", 1); }
        if (arm == 1 || arm == 2 || arm == 4) { setenv("LLAMA_MOE_NVME_STRIPE2", p1.c_str(), 1); } else { unsetenv("LLAMA_MOE_NVME_STRIPE2"); }
        if (arm == 2) { setenv("LLAMA_MOE_NVME_STRIPE_HELPERS", "2", 1); } else { unsetenv("LLAMA_MOE_NVME_STRIPE_HELPERS"); }
        const int fd = open(p0.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        // hold the reader the arena will use (one object per file), to read its counters afterwards
        auto st = llama_moe_nvme_stripe_for_fd(fd);
        if (arm == 4 && st) { st->set_test_pread0(pread_einval); }
        std::vector<std::vector<char>> dst;
        std::vector<llama_moe_arena_copy> copies;
        for (const auto & s : specs) {
            dst.emplace_back(s.stride * (size_t) s.n_expert, (char) 0x5a);
            llama_moe_arena_copy c;
            c.fd = fd; c.src_offset = s.off; c.expert_bytes = s.expert_bytes; c.n_expert = s.n_expert;
            c.dst = dst.back().data(); c.dst_stride = s.stride;
            copies.push_back(c);
        }
        llama_moe_arena_load_stats stats;
        bool threw = false;
        try {
            llama_moe_arena_parallel_load(copies, nullptr, nullptr, 0, stats);
        } catch (const std::exception & e) {
            fprintf(stderr, "arm %s: %s\n", arms[arm], e.what());
            threw = true;
        }
        CHECK(!threw);
        bool same = true;
        for (size_t t = 0; t < copies.size(); ++t) {
            const auto & s = specs[t];
            for (int64_t e = 0; e < s.n_expert; ++e) {
                same = same && memcmp(dst[t].data() + e * s.stride, bytes.data() + s.off + e * s.expert_bytes, s.expert_bytes) == 0;
                for (size_t pad = s.expert_bytes; pad < s.stride; ++pad) { same = same && dst[t][e * s.stride + pad] == (char) 0x5a; }
            }
        }
        CHECK(same);
        const auto ss = st ? st->stats() : llama_moe_nvme_stripe_stats{};
        const uint64_t d1 = ss.bytes1;
        if (arm == 1 || arm == 2 || arm == 4) { CHECK(st != nullptr); CHECK(d1 > 0); } else { CHECK(st == nullptr); }
        if (arm == 1) { CHECK(ss.helpers == 0); CHECK(ss.helped == 0); }
        if (arm == 2) { CHECK(ss.helpers == 2); CHECK(ss.helped > 0); }
        if (st && getenv("LLAMA_TEST_REQUIRE_DIRECT") && atoi(getenv("LLAMA_TEST_REQUIRE_DIRECT")) != 0) { CHECK(ss.direct1); }
        printf("  arm %-6s: arena %s, drive1 bytes %llu, helpers %zu, helper-served %llu, copy %s\n", arms[arm], same ? "bit-exact" : "WRONG",
               (unsigned long long) d1, ss.helpers, (unsigned long long) ss.helped, st ? (ss.direct1 ? "O_DIRECT" : "buffered") : "-");
        st.reset();
        close(fd);
    }
    unlink(p0.c_str());
    unlink(p1.c_str());
    printf("test-moe-arena-stripe: %s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}

#else

int main() {
    printf("test-moe-arena-stripe: skipped (Linux only)\n");
    return 0;
}

#endif
