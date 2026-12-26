#pragma once

// LLAMA_MMPROJ_SWAP_LOCK=1 (opt-in, default off): with --mmproj-vram-swap the projector is re-read from its file for
// every encode, and the read is fast only while the file's pages are in the page cache. Under memory pressure (a
// memory-limited group, a large background copy) the kernel can evict them between requests, and the next image then
// re-reads the whole projector from the disk. With the switch the file is mapped once and mlock()ed for the server's
// lifetime, so its pages stay resident (costs the file size in locked RAM; the pages are the page cache's own, there is
// no second copy). A lock that cannot be taken (RLIMIT_MEMLOCK, not Linux, file error) leaves the behaviour unchanged.

#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// the switch: set and not "0" (atoi semantics, as the other LLAMA_* integer switches)
static inline bool server_mmproj_swap_lock_requested(const char * env) {
    return env != nullptr && atoi(env) != 0;
}

struct server_mmproj_page_lock {
    void *      p = nullptr;   // locked mapping, nullptr when not locked
    size_t      n = 0;         // its size
    std::string error;         // why the last acquire() did not lock (empty when it did)

    server_mmproj_page_lock() = default;
    server_mmproj_page_lock(const server_mmproj_page_lock &) = delete;
    server_mmproj_page_lock & operator=(const server_mmproj_page_lock &) = delete;
    ~server_mmproj_page_lock() { release(); }

    bool locked() const { return p != nullptr; }

    void release() {
#if defined(__linux__)
        if (p != nullptr) {
            munlock(p, n);
            munmap(p, n);
        }
#endif
        p = nullptr;
        n = 0;
    }

    // true when the file is now locked; false (and nothing held) otherwise, with the reason in `error`
    bool acquire(const std::string & path) {
        release();
        error.clear();
#if defined(__linux__)
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            error = std::string("cannot open ") + path + ": " + strerror(errno);
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            error = std::string("cannot size ") + path;
            close(fd);
            return false;
        }
        const size_t size = (size_t) st.st_size;
        void * m = mmap(nullptr, size, PROT_READ, MAP_SHARED | MAP_POPULATE, fd, 0);
        close(fd);
        if (m == MAP_FAILED) {
            error = std::string("mmap of ") + path + " failed: " + strerror(errno);
            return false;
        }
        if (mlock(m, size) != 0) {
            error = std::string("mlock of ") + std::to_string(size >> 20) + " MiB failed (" + strerror(errno) +
                    "): projector pages stay evictable";
            munmap(m, size);
            return false;
        }
        p = m;
        n = size;
        return true;
#else
        (void) path;
        error = "not supported on this platform";
        return false;
#endif
    }
};
