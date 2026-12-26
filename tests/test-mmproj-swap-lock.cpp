// LLAMA_MMPROJ_SWAP_LOCK: the switch parsing, a lock that works, and the fallbacks when the lock cannot be taken
// (RLIMIT_MEMLOCK too small, missing file): acquire() returns false, holds nothing and never aborts.
#include "server-mmproj-lock.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

#if defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>

static std::string write_temp(size_t size) {
    char name[] = "/tmp/mmproj-lock-test-XXXXXX";
    const int fd = mkstemp(name);
    CHECK(fd >= 0);
    std::vector<char> buf(size, 'x');
    CHECK(write(fd, buf.data(), buf.size()) == (ssize_t) buf.size());
    close(fd);
    return name;
}
#endif

int main() {
    // switch: off unless set to a non-zero number
    CHECK(!server_mmproj_swap_lock_requested(nullptr));
    CHECK(!server_mmproj_swap_lock_requested(""));
    CHECK(!server_mmproj_swap_lock_requested("0"));
    CHECK(server_mmproj_swap_lock_requested("1"));
    CHECK(server_mmproj_swap_lock_requested("2"));

#if defined(__linux__)
    // a small file locks within the default limit
    const std::string small = write_temp(16 * 1024);
    {
        server_mmproj_page_lock lk;
        CHECK(lk.acquire(small));
        CHECK(lk.locked() && lk.n == 16 * 1024 && lk.error.empty());
        lk.release();
        CHECK(!lk.locked() && lk.n == 0);
    }

    // missing file: no lock, a reason, nothing held
    {
        server_mmproj_page_lock lk;
        CHECK(!lk.acquire("/nonexistent/mmproj.gguf"));
        CHECK(!lk.locked() && lk.n == 0 && !lk.error.empty());
    }

    // RLIMIT_MEMLOCK below the file size: mlock fails, the mapping is dropped, nothing is held, no abort
    const std::string big = write_temp(4 * 1024 * 1024);
    struct rlimit rl{};
    CHECK(getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
    rl.rlim_cur = 64 * 1024;
    CHECK(setrlimit(RLIMIT_MEMLOCK, &rl) == 0);
    {
        server_mmproj_page_lock lk;
        const bool ok = lk.acquire(big);
        if (ok) {
            // a process with CAP_IPC_LOCK ignores RLIMIT_MEMLOCK: the fallback cannot be exercised here
            printf("note: mlock succeeded despite RLIMIT_MEMLOCK (CAP_IPC_LOCK?): fallback case skipped\n");
        } else {
            CHECK(!lk.locked() && lk.n == 0);
            CHECK(lk.error.find("mlock") != std::string::npos);
            printf("fallback: %s\n", lk.error.c_str());
        }
    }
    unlink(small.c_str());
    unlink(big.c_str());
#else
    // no lock on this platform: acquire() reports why, holds nothing and never aborts
    {
        server_mmproj_page_lock lk;
        CHECK(!lk.acquire("mmproj.gguf"));
        CHECK(!lk.locked() && lk.n == 0 && !lk.error.empty());
    }
#endif
    printf("test-mmproj-swap-lock: all checks passed\n");
    return 0;
}
