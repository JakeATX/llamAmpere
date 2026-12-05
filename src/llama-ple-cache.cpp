#include "llama-ple-cache.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef __linux__
#include <exception>
#include <sys/resource.h>
#include <sys/syscall.h>

#if defined(SYS_ioprio_set) && __has_include(<linux/ioprio.h>)
#include <linux/ioprio.h>
#endif

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#endif

std::unique_ptr<llama_ple_cache> llama_ple_cache::load(const ggml_tensor * tensor, const char * profile, bool pin) {
    if (!tensor || !tensor->data || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) ||
            !ggml_is_contiguous(tensor) || tensor->ne[1] <= 0 || tensor->ne[1] > INT32_MAX ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        throw std::runtime_error("PLE RAM cache requires a contiguous host table");
    }
    std::ifstream input(profile);
    std::string magic;
    int64_t type, width, full_rows, row_bytes, n_rows;
    if (!(input >> magic >> type >> width >> full_rows >> row_bytes >> n_rows) || magic != "LLAMA_PLE_ROWS_V1" ||
            type != tensor->type || width != tensor->ne[0] || full_rows != tensor->ne[1] ||
            row_bytes <= 0 || (uint64_t) row_bytes != tensor->nb[1] || n_rows <= 0 || n_rows > full_rows ||
            (uint64_t) n_rows > SIZE_MAX / (uint64_t) row_bytes) {
        throw std::runtime_error("invalid or incompatible PLE row profile");
    }
    std::unique_ptr<llama_ple_cache> cache(new llama_ple_cache());
    const auto rows_start = input.tellg();
    input.seekg(0, std::ios::end);
    const auto profile_end = input.tellg();
    if (rows_start < 0 || profile_end < rows_start || (uint64_t) n_rows > (uint64_t) (profile_end - rows_start) / 2) {
        throw std::runtime_error("truncated PLE profile");
    }
    input.seekg(rows_start);
    const size_t bytes = (size_t) n_rows * (size_t) row_bytes;
    const size_t available = llama_moe_arena::available_memory();
    const size_t reserve = 7ull << 30;
    if (available && (available <= reserve || bytes > available - reserve ||
            (uint64_t) n_rows * sizeof(int32_t) > available - reserve - bytes)) {
        throw std::runtime_error("PLE row cache would cross the seven GiB RAM floor");
    }
    cache->full_rows = full_rows;
    if (const char * path = getenv("LLAMA_PLE_MISS_PROFILE"); path && *path) {
        cache->miss_profile = path;
    }
    cache->rows.reserve(n_rows);
    for (int64_t i = 0; i < n_rows; ++i) {
        int64_t row;
        if (!(input >> row) || row < 0 || row >= full_rows || (!cache->rows.empty() && row <= cache->rows.back())) {
            throw std::runtime_error("PLE profile rows must be sorted, distinct and in range");
        }
        cache->rows.push_back((int32_t) row);
    }
    input >> std::ws;
    if (!input.eof()) {
        throw std::runtime_error("unexpected data after PLE profile rows");
    }
    cache->storage.reset(new llama_moe_arena(bytes));
    const char * source = (const char *) tensor->data;
    for (size_t i = 0; i < cache->rows.size(); ++i) {
        if (i % 4096 == 0) {
            const size_t left = llama_moe_arena::available_memory();
            if (left && left < reserve) {
                throw std::runtime_error("PLE row loading crossed the seven GiB RAM floor");
            }
        }
        memcpy((char *) cache->storage->data + i * row_bytes, source + (size_t) cache->rows[i] * row_bytes, row_bytes);
    }
    if (pin) {
        if (llama_moe_arena::pin_supported()) {
            cache->storage->pin();
        } else {
#ifndef _WIN32
            if (mlock(cache->storage->data, bytes) != 0) {
                throw std::runtime_error("cannot lock PLE row cache in RAM");
            }
#else
            throw std::runtime_error("PLE RAM cache requires host memory locking");
#endif
        }
    }
#ifndef _WIN32
    // Source pages are no longer needed. Keep neighboring tensors' boundary pages intact.
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const uintptr_t start = (uintptr_t) source;
    const size_t source_bytes = ggml_nbytes(tensor);
    const size_t skip = (page - start % page) % page;
    if (source_bytes > skip) {
        madvise((void *) (start + skip), (source_bytes - skip) / page * page, MADV_DONTNEED);
    }
#endif
    cache->context.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    if (!cache->context) { throw std::bad_alloc(); }
    cache->tensor = ggml_new_tensor_2d(cache->context.get(), tensor->type, width, n_rows);
    ggml_set_name(cache->tensor, "ple_ram");
    if (ggml_backend_tensor_alloc(cache->storage->buffer.get(), cache->tensor, cache->storage->data) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("cannot bind compact PLE rows");
    }
    LLAMA_LOG_INFO("%s: PLE RAM rows=%lld/%lld bytes=%zu original_bytes=%llu; startup only, misses stop without disk reads\n",
            __func__, (long long) n_rows, (long long) full_rows, bytes, (unsigned long long) full_rows * row_bytes);
    return cache;
}

void llama_ple_cache::save_miss_profile(const int32_t * indices, size_t count) const {
    if (miss_profile.empty()) { return; }
    std::lock_guard<std::mutex> lock(miss_mutex);
    std::vector<int32_t> additional;
    for (size_t i = 0; i < count; ++i) {
        if (indices[i] >= 0 && indices[i] < full_rows && !std::binary_search(rows.begin(), rows.end(), indices[i])) {
            additional.push_back(indices[i]);
        }
    }
    std::sort(additional.begin(), additional.end());
    additional.erase(std::unique(additional.begin(), additional.end()), additional.end());
    const size_t expanded_count = rows.size() + additional.size();
    std::ofstream output(miss_profile);
    output << "LLAMA_PLE_ROWS_V1 " << int(tensor->type) << ' ' << tensor->ne[0] << ' ' << full_rows << ' '
           << tensor->nb[1] << ' ' << expanded_count << '\n';
    std::merge(rows.begin(), rows.end(), additional.begin(), additional.end(), std::ostream_iterator<int32_t>(output, "\n"));
    output.close();
    if (!output) {
        LLAMA_LOG_ERROR("%s: cannot save PLE miss profile to %s\n", __func__, miss_profile.c_str());
    } else {
        LLAMA_LOG_INFO("%s: saved %zu startup rows to %s; includes this failed batch, not future coverage\n",
                __func__, expanded_count, miss_profile.c_str());
    }
}

bool llama_ple_cache::remap(int32_t * indices, size_t count) const {
    std::vector<int32_t> mapped(count);
    uint64_t missing = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto it = std::lower_bound(rows.begin(), rows.end(), indices[i]);
        if (it == rows.end() || *it != indices[i]) {
            ++missing;
        } else {
            mapped[i] = (int32_t) (it - rows.begin());
        }
    }
    lookups.fetch_add(count, std::memory_order_relaxed);
    misses.fetch_add(missing, std::memory_order_relaxed);
    if (missing) {
        save_miss_profile(indices, count);
        LLAMA_LOG_ERROR("%s: PLE RAM cache misses=%llu/%zu cumulative_misses=%llu; no weight reads attempted\n",
                __func__, (unsigned long long) missing, count, (unsigned long long) misses.load());
        return false;
    }
    LLAMA_LOG_DEBUG("%s: PLE RAM lookups=%zu misses=0 cumulative_lookups=%llu cumulative_misses=%llu\n",
            __func__, count, (unsigned long long) lookups.load(), (unsigned long long) misses.load());
    std::copy(mapped.begin(), mapped.end(), indices);
    return true;
}

#ifdef __linux__
static void llama_ple_lower_io_priority() {
#if defined(SYS_ioprio_set) && defined(IOPRIO_PRIO_VALUE)
    if (syscall(SYS_ioprio_set, IOPRIO_WHO_PROCESS, 0, IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE, 7)) != 0) {
        const int err = errno;
        static std::atomic<int> warned{-1};
        if (llama_log_once(warned)) {
            LLAMA_LOG_WARN("[PLERAM] ioprio_set failed: %s\n", strerror(err));
        }
    }
#endif
}

static bool llama_ple_prefault(uint8_t * base, size_t len, size_t page, int n_threads, bool try_mlock,
        const std::atomic<bool> * stopping) {
    const auto stopped = [stopping]() { return stopping && stopping->load(std::memory_order_relaxed); };
    if (stopped()) {
        return false;
    }

    const size_t pages = len / page;
    const size_t pages_per_thread = pages / n_threads;
    const size_t extra_pages = pages % n_threads;

    if (stopping) {
        // Linux niceness is per thread and inherited by the readers created below.
        errno = 0;
        if (nice(10) == -1 && errno != 0) {
            LLAMA_LOG_WARN("[PLERAM] nice failed: %s\n", strerror(errno));
        }
        llama_ple_lower_io_priority();
    }

    std::atomic<int> populate_error{0};
    auto populate = [&](size_t i) {
        constexpr size_t chunk = 64u << 20; // stop checks between chunks bound the wait when the model is freed
        size_t off = (pages_per_thread * i + std::min(i, extra_pages)) * page;
        const size_t end = off + (pages_per_thread + (i < extra_pages)) * page;
        while (off < end && !stopped()) {
            const size_t n = std::min(chunk, end - off);
            if (madvise(base + off, n, MADV_POPULATE_READ) != 0) {
                const int err = errno;
                if (err == EINVAL) {
                    const volatile uint8_t * p = base;
                    for (; off < end && !stopped(); off += page) {
                        (void) p[off];
                    }
                } else {
                    populate_error.store(err, std::memory_order_relaxed);
                }
                return;
            }
            off += n;
        }
    };

    std::vector<std::thread> workers;
    const int64_t t0 = ggml_time_us();
    if (madvise(base, len, MADV_NORMAL) != 0) { // allow read-ahead on the lazy mapping
        LLAMA_LOG_WARN("[PLERAM] MADV_NORMAL failed: %s\n", strerror(errno));
    }
    for (size_t off = 0; off < len && !stopped(); off += size_t(256) << 20) { // chunked so a stop is seen quickly
        if (madvise(base + off, std::min(size_t(256) << 20, len - off), MADV_WILLNEED) != 0) {
            LLAMA_LOG_WARN("[PLERAM] MADV_WILLNEED failed: %s\n", strerror(errno));
            break;
        }
    }
    int i = 0;
    try {
        workers.reserve(n_threads - 1);
        for (; i < n_threads - 1 && !stopped(); ++i) {
            workers.emplace_back([&, i]() {
                if (stopping) {
                    llama_ple_lower_io_priority();
                }
                populate(i);
            });
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("[PLERAM] cannot start prefault readers (%s); using fewer threads\n", err.what());
    }
    for (; i < n_threads && !stopped(); ++i) {
        populate(i);
    }
    for (auto & worker : workers) {
        worker.join();
    }
    if (madvise(base, len, MADV_RANDOM) != 0) {
        LLAMA_LOG_WARN("[PLERAM] MADV_RANDOM failed: %s\n", strerror(errno));
    }
    if (stopped()) {
        return false;
    }
    if (const int err = populate_error.load(std::memory_order_relaxed)) {
        LLAMA_LOG_WARN("[PLERAM] prefault failed (%s); keeping on-demand prefetch\n", strerror(err));
        return false;
    }

    bool locked = false;
    const char * lock_status = "disabled";
    if (try_mlock) {
        struct rlimit limit;
        lock_status = "skipped (RLIMIT_MEMLOCK)";
        if (getrlimit(RLIMIT_MEMLOCK, &limit) == 0 && (limit.rlim_cur == RLIM_INFINITY || len <= limit.rlim_cur)) {
            // chunked with stop checks; a partial lock is undone so a stopped worker leaves nothing pinned
            constexpr size_t lchunk = size_t(64) << 20;
            size_t done = 0;
            int err = 0;
            while (done < len && !stopped()) {
                const size_t n = std::min(lchunk, len - done);
                if (mlock(base + done, n) != 0) {
                    err = errno;
                    break;
                }
                done += n;
            }
            locked = done == len;
            if (!locked && done > 0) {
                munlock(base, done);
            }
            if (!locked && err == 0) {
                return false; // stopped
            }
            lock_status = locked ? "ok" : "failed";
            static std::atomic<int> warned{-1};
            if (!locked && llama_log_once(warned)) {
                LLAMA_LOG_WARN("[PLERAM] mlock failed (%s); keeping on-demand prefetch\n", strerror(err));
            }
        }
    }
    LLAMA_LOG_INFO("[PLERAM] %zu MiB prefaulted in %.1f s by %d threads, mlock %s\n",
            len >> 20, (ggml_time_us() - t0) / 1e6, (int) workers.size() + 1, lock_status);
    return locked;
}

bool llama_ple_residency::prefault(void * data, size_t bytes, bool background) {
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || bytes == 0) {
        LLAMA_LOG_WARN("[PLERAM] invalid prefault size\n");
        return false;
    }
    const size_t page = (size_t) page_size;
    const uintptr_t start = (uintptr_t) data;
    const uintptr_t mask = page - 1;
    if (start > UINTPTR_MAX - mask || bytes > UINTPTR_MAX - mask - start) {
        LLAMA_LOG_WARN("[PLERAM] invalid prefault address range\n");
        return false;
    }
    const uintptr_t first = start & ~mask;
    const size_t len = ((start + bytes + mask) & ~mask) - first;
    auto * base = (uint8_t *) first;

    int n_threads = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    if (const char * env = getenv("LLAMA_PLE_READ_THREADS")) {
        char * end = nullptr;
        const long value = strtol(env, &end, 10);
        if (end != env && *end == '\0' && value > 0) {
            n_threads = (int) std::min<long>(value, GGML_MAX_N_THREADS);
        }
    }
    n_threads = (int) std::min<size_t>(n_threads, len / page);
    const char * env = getenv("LLAMA_PLE_MLOCK");
    const bool try_mlock = !env || strcmp(env, "0") != 0;
    if (!background) {
        return llama_ple_prefault(base, len, page, n_threads, try_mlock, nullptr);
    }

    LLAMA_LOG_INFO("[PLERAM] background prefault started (%zu MiB, %d threads)\n", len >> 20, n_threads);
    try {
        worker = std::thread(llama_ple_prefault, base, len, page, n_threads, try_mlock, &stopping);
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("[PLERAM] cannot start background prefault (%s); keeping on-demand prefetch\n", err.what());
    }
    return false;
}
#endif

bool llama_ple_residency::load(const ggml_tensor * tensor, mode run_mode) {
    if (!tensor || !tensor->data || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) {
        LLAMA_LOG_WARN("%s: [PLERAM] table is not a host tensor; left as is\n", __func__);
        return false;
    }
    const size_t bytes = ggml_nbytes(tensor);
#ifdef __linux__
    if (run_mode != mode::copy) {
        return prefault(tensor->data, bytes, run_mode == mode::background);
    }
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const uintptr_t start = (uintptr_t) tensor->data;
    const uintptr_t first = (start + page - 1) & ~(uintptr_t) (page - 1);   // whole pages inside the tensor only
    const uintptr_t last  = (start + bytes) & ~(uintptr_t) (page - 1);
    if (last <= first) {
        return false;
    }
    const size_t len = (size_t) (last - first);
    // fill a fresh anonymous region, then move it over the file pages in one mremap; an allocation failure leaves the
    // file mapping untouched (on-demand reads), a failed move is handled below
    void * buf = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) {
        LLAMA_LOG_WARN("%s: [PLERAM] cannot allocate %zu MiB of RAM (%s); table read on demand\n", __func__, len >> 20, strerror(errno));
        return false;
    }
    madvise(buf, len, MADV_HUGEPAGE);
    constexpr size_t chunk = 64ull << 20;
    for (size_t off = 0; off < len; off += chunk) {
        const size_t n = std::min(chunk, len - off);
        if (off + n < len) {   // queue the next chunk's file read while this one is copied
            posix_madvise((void *) (first + off + n), std::min(chunk, len - off - n), POSIX_MADV_WILLNEED);
        }
        memcpy((char *) buf + off, (const void *) (first + off), n);
    }
    mprotect(buf, len, PROT_READ);
    void * moved = mremap(buf, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, (void *) first);
    if (moved == MAP_FAILED) {
        // the kernel may already have dropped the target pages: if they are no longer readable, put the copy there
        // with a plain fixed anonymous mapping (the copy in buf is intact because the move failed)
        const int err = errno;
        unsigned char vec = 0;
        if (mincore((void *) first, page, &vec) != 0 && errno == ENOMEM) {
            void * p = mmap((void *) first, len, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                GGML_ABORT("[PLERAM] n-gram table pages lost after a failed remap (%s)", strerror(errno));
            }
            memcpy(p, buf, len);
            mprotect(p, len, PROT_READ);
            munmap(buf, len);
            LLAMA_LOG_WARN("%s: [PLERAM] remap failed (%s); table copied into place instead\n", __func__, strerror(err));
            return true;
        }
        LLAMA_LOG_WARN("%s: [PLERAM] remap into place failed (%s); table read on demand\n", __func__, strerror(err));
        munmap(buf, len);
        return false;
    }
    LLAMA_LOG_INFO("%s: [PLERAM] %zu of %zu bytes moved to anonymous RAM (edge pages shared with other tensors stay mapped)\n",
            __func__, len, bytes);
    return true;
#else
    if (run_mode == mode::background) {
        return false;
    }
    // no in-place anonymous copy here: read every page once so the table starts in the OS file cache, and keep the
    // on-demand reads (the OS may still evict those pages)
    const volatile uint8_t * p = (const volatile uint8_t *) tensor->data;
    uint64_t sum = 0;
    for (size_t off = 0; off < bytes; off += 4096) { sum += p[off]; }
    (void) sum;
    LLAMA_LOG_INFO("%s: [PLERAM] %zu bytes pre-read into the OS file cache; on-demand reads kept (RAM copy is Linux only)\n", __func__, bytes);
    return false;
#endif
}

void llama_ple_residency::stop() {
    if (worker.joinable()) {
        stopping.store(true, std::memory_order_relaxed);
        worker.join();
    }
}
