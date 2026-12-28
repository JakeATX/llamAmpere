#include "llama-ple-cache.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

#if defined(_WIN32) && !defined(WIN32_LEAN_AND_MEAN)
    #define WIN32_LEAN_AND_MEAN
#endif
#if defined(_WIN32) && !defined(NOMINMAX)
    #define NOMINMAX
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

namespace {
struct ple_thread_join_guard {
    std::vector<std::thread> & threads;
    ~ple_thread_join_guard() {
        for (auto & th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
    }
};

std::atomic<int>     g_ple_warm_active{0};
std::atomic<int64_t> g_ple_warm_last_end_us{0};
} // namespace

llama_ple_warm_activity_guard::llama_ple_warm_activity_guard() {
    g_ple_warm_active.fetch_add(1, std::memory_order_acq_rel);
}

llama_ple_warm_activity_guard::~llama_ple_warm_activity_guard() {
    g_ple_warm_last_end_us.store(ggml_time_us(), std::memory_order_release);
    g_ple_warm_active.fetch_sub(1, std::memory_order_acq_rel);
}

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
struct ple_fd_guard {
    int fd = -1;
    ~ple_fd_guard() {
        if (fd >= 0) {
            close(fd);
        }
    }
};
struct ple_mmap_guard {
    void * ptr = nullptr;
    size_t len = 0;
    void release() { ptr = nullptr; }
    ~ple_mmap_guard() {
        if (ptr && ptr != MAP_FAILED) {
            munmap(ptr, len);
        }
    }
};
#elif !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

static bool ple_warm_env_off(const char * e) {
    if (!e || !*e) {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; e[i] && i + 1 < sizeof(lo); ++i) {
        char c = e[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "off") == 0 || std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return true;
    }
    char * end = nullptr;
    const long val = std::strtol(e, &end, 10);
    return end != e && *end == '\0' && val == 0;
}

static size_t ple_warm_thread_count() {
    const size_t hw = std::thread::hardware_concurrency();
    const size_t def = std::max<size_t>(2, std::min<size_t>(16, hw ? hw : 8));
    const char * v = getenv("LLAMA_PLE_WARM_THREADS");
    if (!v || !*v) {
        return def;
    }
    char * end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || val <= 0) {
        return def;
    }
    return std::max<size_t>(1, std::min<size_t>(64, (size_t) val));
}

static size_t ple_warm_page_size() {
#ifndef _WIN32
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t) p : 4096;
#else
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwPageSize > 0 ? (size_t) info.dwPageSize : 4096;
#endif
}

#if !defined(__linux__)
// [PLEPF] rows per gather before ple_copy_table_rows copies on several threads. Linux decides from the mincore
// residency probe below instead, so this threshold and its helper are non-Linux only.
// A few-hundred-row ubatch of the qwen4exp PLE gather (16 rows per token) faults scattered pages of a cold mapped
// table one at a time on this single thread; at a lower threshold the same bytes fault in parallel and the cold
// gather keeps up with the [PLEPF] readers. The old 2048 was sized for warm pages, where threads only add sync cost.
// LLAMA_PLE_GATHER_PAR_MIN=N overrides the threshold; N=0 disables it, leaving only the count >= 65536 path.
static size_t ple_gather_par_min() {
    static const size_t v = [] {
        const char * e = getenv("LLAMA_PLE_GATHER_PAR_MIN");
        if (!e || !*e) {
            return (size_t) 128;
        }
        char * end = nullptr;
        const long long n = std::strtoll(e, &end, 10);
        return end != e && *end == '\0' && n >= 0 ? (size_t) n : (size_t) 128;
    }();
    return v;
}
#endif

#if defined(__linux__)
static bool ple_warm_sample_resident(const uint8_t * base, size_t bytes, size_t & in_out, size_t & n_samples_out) {
    in_out = 0;
    n_samples_out = 0;
    if (!base || bytes == 0) {
        return false;
    }
    const size_t page = ple_warm_page_size();
    const uintptr_t p0 = ((uintptr_t) base) & ~(uintptr_t) (page - 1);
    const uintptr_t p1 = ((uintptr_t) base + bytes - 1) & ~(uintptr_t) (page - 1);
    if (p1 < p0) {
        return false;
    }
    const size_t n_pages = (size_t) ((p1 - p0) / page) + 1;
    const size_t n_samples = std::min<size_t>(n_pages, 64);
    size_t in = 0;
    for (size_t i = 0; i < n_samples; ++i) {
        const size_t p_idx = n_samples <= 1 ? 0
                : (size_t) (((uint64_t) i * (uint64_t) (n_pages - 1)) / (uint64_t) (n_samples - 1));
        unsigned char v = 0;
        if (mincore((void *) (p0 + p_idx * page), page, &v) == 0 && (v & 1)) {
            ++in;
        }
    }
    in_out = in;
    n_samples_out = n_samples;
    return n_samples > 0 && in * 100 >= n_samples * 95;
}
#endif

bool llama_ple_resolve_backing_file(const void * addr, std::string & path, uint64_t & file_off,
                                    uint64_t * dev_id, uint64_t * ino_id) {
#if defined(__linux__)
    if (!addr) {
        return false;
    }
    FILE * f = fopen("/proc/self/maps", "r");
    if (!f) {
        return false;
    }
    char line[4096];
    bool ok = false;
    const uintptr_t p = (uintptr_t) addr;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long a = 0, b = 0, o = 0, ino = 0;
        unsigned int dmaj = 0, dmin = 0;
        char perms[8] = {0};
        int n = 0;
        if (sscanf(line, "%llx-%llx %7s %llx %x:%x %llu %n", &a, &b, perms, &o, &dmaj, &dmin, &ino, &n) < 7) {
            continue;
        }
        if (p < a || p >= b) {
            continue;
        }
        char * name = line + n;
        name[strcspn(name, "\r\n")] = 0;
        if (name[0] == '/' && ino != 0) {
            path = name;
            file_off = o + (p - a);
            if (dev_id) {
                *dev_id = (uint64_t) makedev(dmaj, dmin);
            }
            if (ino_id) {
                *ino_id = (uint64_t) ino;
            }
            ok = true;
        }
        break;
    }
    fclose(f);
    return ok;
#else
    GGML_UNUSED(addr);
    GGML_UNUSED(path);
    GGML_UNUSED(file_off);
    GGML_UNUSED(dev_id);
    GGML_UNUSED(ino_id);
    return false;
#endif
}

int llama_ple_open_verified_backing_file(const void * addr, uint64_t & file_off) {
#if defined(__linux__)
    std::string path;
    uint64_t expected_dev = 0;
    uint64_t expected_ino = 0;
    if (!llama_ple_resolve_backing_file(addr, path, file_off, &expected_dev, &expected_ino) || expected_ino == 0) {
        return -1;
    }
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -1;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            (uint64_t) st.st_dev != expected_dev || (uint64_t) st.st_ino != expected_ino) {
        LLAMA_LOG_WARN("%s: backing file '%s' changed dev/ino after mmap (expected %llu:%llu, got %llu:%llu); skipping direct fd\n",
                __func__, path.c_str(),
                (unsigned long long) expected_dev, (unsigned long long) expected_ino,
                (unsigned long long) st.st_dev, (unsigned long long) st.st_ino);
        close(fd);
        return -1;
    }
    return fd;
#else
    GGML_UNUSED(addr);
    GGML_UNUSED(file_off);
    return -1;
#endif
}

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
#if defined(_WIN32)
            // [PLEPF] the arena rows are private committed memory, so VirtualLock is the mlock() equivalent. It is
            // quota-limited per process, so a refusal is not fatal: the rows just stay pageable and can be evicted
            // under pressure (a speed loss, never wrong data). Throwing here would fail model load outright.
            if (!VirtualLock(cache->storage->data, bytes)) {
                LLAMA_LOG_WARN("%s: VirtualLock of the PLE row cache failed (%lu); rows stay in pageable RAM\n",
                        __func__, (unsigned long) GetLastError());
            }
#else
            if (mlock(cache->storage->data, bytes) != 0) {
                // as with VirtualLock above: the limit for locked memory is often small, and the rows work without it
                LLAMA_LOG_WARN("%s: mlock of the PLE row cache failed (%s); rows stay in pageable RAM\n", __func__, strerror(errno));
            }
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
#else
    if (llama_mlock::total_locked_bytes() == 0) {
        // Trim unlocked clean file-backed PLE source pages from the process working set to standby.
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        const size_t page = si.dwPageSize > 0 ? (size_t) si.dwPageSize : 4096u;
        const uintptr_t start = (uintptr_t) source;
        const size_t source_bytes = ggml_nbytes(tensor);
        const size_t skip = (page - start % page) % page;
        if (source_bytes > skip) {
            const size_t len = (source_bytes - skip) / page * page;
            if (len > 0) {
                (void) VirtualUnlock((void *) (start + skip), len);
            }
        }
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

bool llama_ple_make_resident(const ggml_tensor * tensor) {
    if (!tensor || !tensor->data || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) {
        LLAMA_LOG_WARN("%s: [PLERAM] table is not a host tensor; left as is\n", __func__);
        return false;
    }
    const size_t bytes = ggml_nbytes(tensor);
    const size_t n_thr = ple_warm_thread_count();
#ifdef __linux__
    const size_t page = ple_warm_page_size();
    const uintptr_t start = (uintptr_t) tensor->data;
    const uintptr_t first = (start + page - 1) & ~(uintptr_t) (page - 1);   // whole pages inside the tensor only
    const uintptr_t last  = (start + bytes) & ~(uintptr_t) (page - 1);
    if (last <= first) {
        return false;
    }
    const size_t len = (size_t) (last - first);
    const int64_t t0 = ggml_time_us();
    // fill a fresh anonymous region, then move it over the file pages in one mremap; an allocation failure leaves the
    // file mapping untouched (on-demand reads), a failed move is handled below
    void * buf = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) {
        LLAMA_LOG_WARN("%s: [PLERAM] cannot allocate %zu MiB of RAM (%s); table read on demand\n", __func__, len >> 20, strerror(errno));
        return false;
    }
    ple_mmap_guard buf_guard{ buf, len };
    // Avoid synchronous THP 2 MiB compaction stalls (150+ s) when free RAM is fragmented or swap is full.
    bool use_hugepage = false;
    if (const char * hp = getenv("LLAMA_PLE_HUGEPAGE"); hp && *hp) {
        use_hugepage = atoi(hp) != 0;
    } else if (FILE * fp = fopen("/proc/meminfo", "r")) {
        size_t mem_free_kb = 0, swap_total_kb = 0, swap_free_kb = 0;
        char line[128];
        while (fgets(line, sizeof(line), fp)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemFree: %llu kB", &kb) == 1) {
                mem_free_kb = (size_t) kb;
            } else if (sscanf(line, "SwapTotal: %llu kB", &kb) == 1) {
                swap_total_kb = (size_t) kb;
            } else if (sscanf(line, "SwapFree: %llu kB", &kb) == 1) {
                swap_free_kb = (size_t) kb;
            }
        }
        fclose(fp);
        const size_t need_kb = (len >> 10) + (2ull << 20); // len + 2 GiB headroom
        use_hugepage = mem_free_kb >= need_kb && (swap_total_kb == 0 || swap_free_kb >= (1ull << 20));
    }
    if (use_hugepage) {
        madvise(buf, len, MADV_HUGEPAGE);
    }

    // Parallel multi-threaded pread into anonymous RAM + POSIX_FADV_DONTNEED so we saturate NVMe
    // bandwidth without double-caching 20+ GiB in the kernel page cache. Per-chunk memcpy fallback.
    uint64_t map_file_off = 0;
    uint64_t file_size = 0;
    ple_fd_guard fd_guard;
    fd_guard.fd = llama_ple_open_verified_backing_file((const void *) start, map_file_off);
    if (fd_guard.fd >= 0) {
        struct stat st{};
        if (fstat(fd_guard.fd, &st) == 0 && st.st_size >= 0) {
            file_size = (uint64_t) st.st_size;
        } else {
            close(fd_guard.fd);
            fd_guard.fd = -1;
        }
    }
    const int fd = fd_guard.fd;
    const size_t file_bias = (size_t) (first - start);
    constexpr size_t chunk = 16ull << 20;
    const size_t n_chunks = (len + chunk - 1) / chunk;
    const size_t active_thr = std::min(n_thr, std::max<size_t>(1, n_chunks));
    std::atomic<size_t> next_chunk{0};
    auto copy_chunk = [&](size_t off, size_t n) {
        if (fd >= 0 && map_file_off <= file_size && file_bias + off <= file_size - map_file_off &&
                n <= file_size - map_file_off - file_bias - off &&
                map_file_off + file_bias + off + n <= (uint64_t) std::numeric_limits<off_t>::max()) {
            const uint64_t foff = map_file_off + file_bias + off;
            size_t done = 0;
            while (done < n) {
                const ssize_t got = pread(fd, (char *) buf + off + done, n - done, (off_t) (foff + done));
                if (got < 0 && errno == EINTR) {
                    continue;
                }
                if (got <= 0) {
                    break;
                }
                done += (size_t) got;
            }
            if (done == n) {
                posix_fadvise(fd, (off_t) foff, (off_t) n, POSIX_FADV_DONTNEED);
                return;
            }
        }
        posix_madvise((void *) (first + off), n, POSIX_MADV_WILLNEED);
        memcpy((char *) buf + off, (const void *) (first + off), n);
    };
    auto worker = [&]() {
        for (size_t c; (c = next_chunk.fetch_add(1, std::memory_order_relaxed)) < n_chunks;) {
            const size_t off = c * chunk;
            copy_chunk(off, std::min(chunk, len - off));
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(active_thr > 0 ? active_thr - 1 : 0);
    {
        ple_thread_join_guard joiner{ workers };
        for (size_t t = 1; t < active_thr; ++t) {
            workers.emplace_back(worker);
        }
        worker();
    }
    if (fd >= 0) {
        close(fd);
        fd_guard.fd = -1;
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
            LLAMA_LOG_WARN("%s: [PLERAM] remap failed (%s); table copied into place instead\n", __func__, strerror(err));
            return true;
        }
        LLAMA_LOG_WARN("%s: [PLERAM] remap into place failed (%s); table read on demand\n", __func__, strerror(err));
        return false;
    }
    buf_guard.release();
    LLAMA_LOG_WARN("%s: [PLERAM] %zu of %zu bytes moved to anonymous RAM in %.1f ms (%zu threads)\n",
            __func__, len, bytes, (ggml_time_us() - t0) / 1e3, active_thr);
    return true;
#elif defined(_WIN32)
    // [PLERAMWIN] Windows: the anonymous-mremap residency trick has no equivalent here, and a bulk page-touch
    // pre-read faults the whole table into the working set at once. Skip it entirely: the on-demand reads
    // plus the [PLEPF] PrefetchVirtualMemory readers (gated on commit headroom, src/llama-ple-prefetch.cpp)
    // are the read-ahead path. LLAMA_PLE_PRERAD=1 restores the page-touch warm-up.
    if (getenv("LLAMA_PLE_PRERAD") && std::atoi(getenv("LLAMA_PLE_PRERAD")) != 0) {
        const size_t page = ple_warm_page_size();
        constexpr size_t chunk = 16ull << 20;
        const size_t n_chunks = (bytes + chunk - 1) / chunk;
        const size_t active_thr = std::min(n_thr, std::max<size_t>(1, n_chunks));
        std::atomic<size_t> next_chunk{0};
        std::atomic<uint64_t> sink{0};
        auto worker = [&]() {
            const uintptr_t base = (uintptr_t) tensor->data;
            uint64_t local_sum = 0;
            for (size_t c; (c = next_chunk.fetch_add(1, std::memory_order_relaxed)) < n_chunks;) {
                const size_t off0 = c * chunk;
                const size_t off1 = std::min(bytes, off0 + chunk);
                const uintptr_t lo = base + off0;
                const uintptr_t hi = base + off1;
                const uintptr_t p_lo = lo & ~(uintptr_t) (page - 1);
                for (uintptr_t addr = p_lo; addr < hi; addr += page) {
                    local_sum += *(const volatile uint8_t *) std::max(lo, addr);
                }
            }
            sink.fetch_add(local_sum, std::memory_order_relaxed);
        };
        std::vector<std::thread> workers;
        workers.reserve(active_thr > 0 ? active_thr - 1 : 0);
        {
            ple_thread_join_guard joiner{ workers };
            for (size_t t = 1; t < active_thr; ++t) {
                workers.emplace_back(worker);
            }
            worker();
        }
        (void) sink.load();
        LLAMA_LOG_WARN("%s: [PLERAM] %zu bytes pre-read into OS file cache across %zu threads\n", __func__, bytes, active_thr);
    } else {
        LLAMA_LOG_INFO("%s: [PLERAM] Windows: skipping the %zu MiB bulk pre-read (on-demand reads + [PLEPF] "
                "read-ahead; LLAMA_PLE_PRERAD=1 restores it)\n", __func__, bytes >> 20);
    }
    return false;
#else
    // Non-Linux fallback: pre-read pages in parallel into the OS file cache.
    const size_t page = ple_warm_page_size();
    constexpr size_t chunk = 16ull << 20;
    const size_t n_chunks = (bytes + chunk - 1) / chunk;
    const size_t active_thr = std::min(n_thr, std::max<size_t>(1, n_chunks));
    std::atomic<size_t> next_chunk{0};
    std::atomic<uint64_t> sink{0};
    auto worker = [&]() {
        const uintptr_t base = (uintptr_t) tensor->data;
        uint64_t local_sum = 0;
        for (size_t c; (c = next_chunk.fetch_add(1, std::memory_order_relaxed)) < n_chunks;) {
            const size_t off0 = c * chunk;
            const size_t off1 = std::min(bytes, off0 + chunk);
            const uintptr_t lo = base + off0;
            const uintptr_t hi = base + off1;
            const uintptr_t p_lo = lo & ~(uintptr_t) (page - 1);
            for (uintptr_t addr = p_lo; addr < hi; addr += page) {
                local_sum += *(const volatile uint8_t *) std::max(lo, addr);
            }
        }
        sink.fetch_add(local_sum, std::memory_order_relaxed);
    };
    std::vector<std::thread> workers;
    workers.reserve(active_thr > 0 ? active_thr - 1 : 0);
    {
        ple_thread_join_guard joiner{ workers };
        for (size_t t = 1; t < active_thr; ++t) {
            workers.emplace_back(worker);
        }
        worker();
    }
    (void) sink.load();
    LLAMA_LOG_WARN("%s: [PLERAM] %zu bytes pre-read into OS file cache across %zu threads\n", __func__, bytes, active_thr);
    return false;
#endif
}

std::unique_ptr<llama_ple_warm> llama_ple_warm::create(const ggml_tensor * tensor, bool hot_only, size_t default_hot_mib) {
    const char * env_warm = getenv("LLAMA_PLE_ASYNC_WARM");
    if (ple_warm_env_off(env_warm)) {
        return nullptr;
    }
    if (!tensor || !tensor->data || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) ||
            !ggml_is_contiguous(tensor) || tensor->ne[1] <= 0 || tensor->nb[1] == 0) {
        return nullptr;
    }
    const size_t bytes = ggml_nbytes(tensor);
    const bool force_hot = (env_warm && std::strcmp(env_warm, "hot") == 0) || (hot_only && !(env_warm && std::strcmp(env_warm, "full") == 0));
    const bool force_full = env_warm && std::strcmp(env_warm, "full") == 0;
    if (bytes < (16ull << 20) && !force_hot && !force_full) {
        return nullptr;
    }

    const size_t avail = llama_moe_arena::available_memory();
    const size_t floor = llama_moe_arena::ram_headroom();
    size_t spare = (avail > floor) ? (avail - floor) : 0;
    if (const char * b = getenv("LLAMA_PLE_WARM_BUDGET_MIB"); b && *b) {
        char * end = nullptr;
        const long long mb = std::strtoll(b, &end, 10);
        if (end != b && *end == '\0' && mb >= 0) {
            const size_t clamped_mb = std::min<size_t>((size_t) mb, SIZE_MAX >> 20);
            const size_t lim = clamped_mb << 20;
            spare = avail > 0 ? std::min(spare, lim) : lim;
        }
    }

    const size_t full_need = bytes <= SIZE_MAX - (1024ull << 20) ? bytes + (1024ull << 20) : SIZE_MAX;
    const bool full_fit = !force_hot && (force_full || (avail > 0 && spare >= full_need));

    std::unique_ptr<llama_ple_warm> w(new llama_ple_warm());
    w->tensor       = tensor;
    w->src_base     = (const uint8_t *) tensor->data;
    w->src_stride   = tensor->nb[1];
    w->row_bytes    = ggml_row_size(tensor->type, tensor->ne[0]);
    w->n_rows       = tensor->ne[1];
    w->tensor_bytes = bytes;
    w->ram_floor    = floor;
    for (size_t i = 0; i < N_STRIPES; ++i) {
        w->locks[i].clear(std::memory_order_relaxed);
    }

#if defined(__linux__)
    // Smart cold-only gate: skip background warm-up threads, bounded hot-row duplication,
    // and periodic mincore polling when the mapped file is already >= 95% resident in OS cache.
    if (!force_full && !force_hot) {
        size_t res_in = 0, res_n = 0;
        if (ple_warm_sample_resident(w->src_base, bytes, res_in, res_n)) {
            w->complete.store(true, std::memory_order_relaxed);
            w->monitor_residency = false;
            LLAMA_LOG_WARN("%s: [PLEWARM] table already resident (%.0f%% of %zu MiB); skipping warm-up threads and periodic checks\n",
                    __func__, 100.0 * (double) res_in / (double) res_n, bytes >> 20);
            return w;
        }
    }
#endif

#if defined(_WIN32)
    // [PLEWARMWIN] the full-table warm-up page-touches the whole table from background threads. On
    // Windows the [PLEPF] PrefetchVirtualMemory readers (commit-headroom gated) are the read-ahead
    // path, so skip the warm-up unless LLAMA_PLE_PRERAD=1 asks for it (same switch as
    // llama_ple_make_resident).
    const bool win_prerad = getenv("LLAMA_PLE_PRERAD") && std::atoi(getenv("LLAMA_PLE_PRERAD")) != 0;
    if (full_fit && !win_prerad) {
        LLAMA_LOG_INFO("%s: [PLEWARM] Windows: skipping the %zu MiB full-table warm-up ([PLEPF] readers cover "
                "read-ahead; LLAMA_PLE_PRERAD=1 restores it)\n", __func__, bytes >> 20);
        return nullptr;
    }
#endif

    if (full_fit) {
        w->monitor_residency = true;
#if defined(__linux__)
        w->warm_fd = llama_ple_open_verified_backing_file((const void *) w->src_base, w->warm_file_off);
        if (w->warm_fd >= 0) {
            struct stat st{};
            if (fstat(w->warm_fd, &st) == 0 && st.st_size >= 0) {
                w->warm_file_size = (uint64_t) st.st_size;
                posix_fadvise(w->warm_fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            } else {
                close(w->warm_fd);
                w->warm_fd = -1;
            }
        }
#endif
        constexpr size_t chunk_bytes = 8ull << 20;
        const size_t n_chunks = (bytes + chunk_bytes - 1) / chunk_bytes;
        const size_t thr_cap = getenv("LLAMA_PLE_WARM_THREADS") ? ple_warm_thread_count()
                                                                : std::min<size_t>(8, ple_warm_thread_count());
        const size_t n_thr = std::min(thr_cap, std::max<size_t>(1, n_chunks));
        w->t_warm_start_us = ggml_time_us();
        w->workers.reserve(n_thr);
        for (size_t t = 0; t < n_thr; ++t) {
            w->workers.emplace_back(&llama_ple_warm::warm_worker, w.get(), n_chunks, chunk_bytes);
        }
        LLAMA_LOG_WARN("%s: [PLEWARM] non-blocking table warm-up started (%zu MiB, %zu threads, avail=%zu MiB, floor=%zu MiB)\n",
                __func__, bytes >> 20, n_thr, avail >> 20, floor >> 20);
        return w;
    }

    // Smaller-RAM host mode: bounded sharded 4-way set-associative hot-row RAM cache.
    size_t hot_mib = default_hot_mib > 0 ? default_hot_mib : 2048;
    if (const char * hm = getenv("LLAMA_PLE_HOT_CACHE_MIB"); hm && *hm) {
        char * end = nullptr;
        const long long v = std::strtoll(hm, &end, 10);
        if (end != hm && *end == '\0' && v >= 0) {
            hot_mib = std::min<size_t>((size_t) v, SIZE_MAX >> 20);
        }
    }
    if (hot_mib == 0 || spare < (128ull << 20) || w->row_bytes == 0 || w->row_bytes > (SIZE_MAX / WAYS) - sizeof(uint64_t)) {
        return nullptr;
    }
    const size_t budget_bytes = std::min<size_t>(hot_mib << 20, spare / 2);
    const size_t slot_cost = w->row_bytes + sizeof(uint64_t);
    const size_t min_sets = (env_warm && std::strcmp(env_warm, "hot") == 0) ? 16 : 1024;
    const size_t table_sets = std::max<size_t>(min_sets, ((size_t) w->n_rows) / WAYS + (((size_t) w->n_rows) % WAYS != 0));
    const size_t max_sets = std::min<size_t>(budget_bytes / (WAYS * slot_cost), table_sets);
    if (max_sets < min_sets) {
        return nullptr;
    }
    size_t n_sets = min_sets;
    while (n_sets <= max_sets / 2) {
        n_sets <<= 1;
    }
    const size_t total_slots = n_sets * WAYS;
    const size_t pbytes = total_slots * w->row_bytes;

    w->tags.assign(total_slots, 0);
#if defined(__linux__)
    // Anonymous mmap lazily commits physical pages only for actually populated ways up to pbytes.
    void * mem = mmap(nullptr, pbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem != MAP_FAILED) {
        w->payload = (uint8_t *) mem;
        w->payload_mmap = true;
    }
#endif
    if (!w->payload) {
        w->payload_vec.resize(pbytes);
        w->payload = w->payload_vec.data();
#if defined(__linux__)
        w->payload_mmap = false;
#endif
    }
    w->hot_cache_on  = true;
    w->n_sets        = n_sets;
    w->set_mask      = n_sets - 1;
    w->payload_bytes = pbytes;
    LLAMA_LOG_WARN("%s: [PLEWARM] bounded hot-row RAM cache ready (%zu MiB max across %zu sets x %zu ways, %zu B/row)\n",
            __func__, (pbytes + total_slots * sizeof(uint64_t)) >> 20, n_sets, WAYS, w->row_bytes);
    return w;
}

llama_ple_warm::~llama_ple_warm() {
    stop.store(true, std::memory_order_release);
    stop_cv.notify_all();
    for (auto & th : workers) {
        if (th.joinable()) {
            th.join();
        }
    }
    workers.clear();
#if defined(__linux__)
    if (warm_fd >= 0) {
        close(warm_fd);
        warm_fd = -1;
    }
#endif
    if (hot_cache_on) {
        const uint64_t h = hits.load(std::memory_order_relaxed);
        const uint64_t m = misses.load(std::memory_order_relaxed);
        const uint64_t tot = h + m;
        if (tot > 0) {
            LLAMA_LOG_WARN("%s: [PLEWARM] hot-row cache summary: hits=%" PRIu64 " misses=%" PRIu64 " (%.1f%% hit rate, max=%zu MiB)\n",
                    __func__, h, m, 100.0 * (double) h / (double) tot, payload_bytes >> 20);
        }
#if defined(__linux__)
        if (payload_mmap && payload) {
            munmap(payload, payload_bytes);
            payload = nullptr;
        }
#endif
    }
}

bool llama_ple_warm::is_complete() const {
    if (!complete.load(std::memory_order_acquire)) {
        return false;
    }
    if (!monitor_residency) {
        return true;
    }
#if defined(__linux__)
    // Unpinned file-backed pages can be reclaimed under later memory pressure; periodically sample
    // residency across the span so PLE prefetch/hints re-enable automatically if pages were evicted.
    constexpr int64_t RES_CHECK_INTERVAL_US = 50000;
    const int64_t now = ggml_time_us();
    int64_t prev = last_residency_check_us.load(std::memory_order_relaxed);
    if (now >= prev && (now - prev) >= RES_CHECK_INTERVAL_US &&
            last_residency_check_us.compare_exchange_strong(prev, now, std::memory_order_acq_rel)) {
        size_t in = 0, n_samples = 0;
        if (!ple_warm_sample_resident(src_base, tensor_bytes, in, n_samples)) {
            bool expected = true;
            if (complete.compare_exchange_strong(expected, false, std::memory_order_acq_rel)) {
                LLAMA_LOG_WARN("%s: [PLEWARM] unpinned backing pages evicted (%.0f%% resident); re-enabling on-demand PLE prefetch\n",
                        __func__, n_samples ? 100.0 * (double) in / (double) n_samples : 0.0);
            }
            return false;
        }
    }
#endif
    return complete.load(std::memory_order_acquire);
}

void llama_ple_warm::warm_worker(size_t n_chunks, size_t chunk_bytes) {
    try {
        const size_t page = ple_warm_page_size();
        const uintptr_t base_addr = (uintptr_t) src_base;
        const uint64_t end_addr   = (uint64_t) base_addr + tensor_bytes;

        const char * yenv = getenv("LLAMA_PLE_WARM_YIELD");
        const bool warm_yield_on = !yenv || !yenv[0] || std::strcmp(yenv, "0") != 0;
        const char * qenv = getenv("LLAMA_PLE_WARM_QUIET_MS");
        const long qms = qenv && qenv[0] ? std::strtol(qenv, nullptr, 10) : 100l;
        const int64_t warm_quiet_us = (int64_t) std::clamp(qms, 0l, 10000l) * 1000;
        auto wait_if_busy = [&]() -> bool {
            if (!warm_yield_on) {
                return !stop.load(std::memory_order_acquire) && !aborted.load(std::memory_order_acquire);
            }
            bool counted = false;
            for (;;) {
                if (stop.load(std::memory_order_acquire) || aborted.load(std::memory_order_acquire)) {
                    return false;
                }
                const bool active = g_ple_warm_active.load(std::memory_order_acquire) > 0;
                const int64_t last_end = g_ple_warm_last_end_us.load(std::memory_order_acquire);
                const bool recent = last_end > 0 && (ggml_time_us() - last_end) < warm_quiet_us;
                if (!active && !recent) {
                    return true;
                }
                if (!counted) {
                    counted = true;
                    yield_pauses.fetch_add(1, std::memory_order_relaxed);
                }
                std::unique_lock<std::mutex> lk(stop_mutex);
                stop_cv.wait_for(lk, std::chrono::milliseconds(15), [&]() {
                    return stop.load(std::memory_order_acquire) || aborted.load(std::memory_order_acquire);
                });
            }
        };

#if defined(__linux__)
        std::vector<uint8_t> scratch;
        if (warm_fd >= 0) {
            try {
                // Keep per-pread bursts small (512 KiB) so workers yield quickly when inference becomes active.
                scratch.resize(std::min<size_t>(chunk_bytes, 512ull << 10));
            } catch (...) {
                // Degrade cleanly to MADV_POPULATE_READ / page-touch fallback under OOM.
                std::vector<uint8_t>().swap(scratch);
            }
        }
#endif

        for (;;) {
            if (!wait_if_busy()) {
                break;
            }
            const size_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= n_chunks) {
                break;
            }
            if ((c & 3) == 0) {
                const size_t avail = llama_moe_arena::available_memory();
                if (avail != 0 && avail < ram_floor) {
                    aborted.store(true, std::memory_order_relaxed);
                    stop_cv.notify_all();
                    LLAMA_LOG_WARN("%s: [PLEWARM] stopping background warm-up early: avail=%zu MiB < floor=%zu MiB\n",
                            __func__, avail >> 20, ram_floor >> 20);
                    break;
                }
            }

            const size_t off0 = c * chunk_bytes;
            const size_t off1 = std::min(tensor_bytes, off0 + chunk_bytes);
            const uintptr_t lo = base_addr + off0;
            const uintptr_t hi = (uintptr_t) std::min<uint64_t>(end_addr, (uint64_t) base_addr + off1);

#if defined(__linux__)
            const size_t clen = off1 - off0;
            const uintptr_t p0 = lo & ~(uintptr_t) (page - 1);
            const uintptr_t p1 = (hi + page - 1) & ~(uintptr_t) (page - 1);
            // Sequential pread into page cache bypasses VMA MADV_RANDOM ([PLEPF]) and saturates SSD bandwidth
            // without allocating an anonymous duplicate of the full table.
            if (warm_fd >= 0 && !scratch.empty() && clen > 0 &&
                    warm_file_off <= warm_file_size && (uint64_t) off1 <= warm_file_size - warm_file_off &&
                    warm_file_off <= (uint64_t) std::numeric_limits<off_t>::max() &&
                    (uint64_t) off1 <= (uint64_t) std::numeric_limits<off_t>::max() - warm_file_off) {
                const uint64_t foff0 = warm_file_off + off0;
                size_t got_tot = 0;
                while (got_tot < clen) {
                    if (!wait_if_busy()) {
                        break;
                    }
                    const size_t want = std::min(scratch.size(), clen - got_tot);
                    const ssize_t got = pread(warm_fd, scratch.data(), want, (off_t) (foff0 + got_tot));
                    if (got < 0 && errno == EINTR) {
                        continue;
                    }
                    if (got <= 0) {
                        break;
                    }
                    got_tot += (size_t) got;
                }
                if (stop.load(std::memory_order_relaxed) || aborted.load(std::memory_order_relaxed)) {
                    break;
                }
            }
#endif

            if (!wait_if_busy()) {
                break;
            }
            bool done = false;
#if defined(__linux__)
#if defined(MADV_POPULATE_READ)
            if (p1 > p0) {
                done = madvise((void *) p0, (size_t) (p1 - p0), MADV_POPULATE_READ) == 0;
            }
#endif
            if (!done && p1 > p0) {
                madvise((void *) p0, (size_t) (p1 - p0), MADV_WILLNEED);
            }
#elif defined(_WIN32) && _WIN32_WINNT >= 0x0602
            using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            static const auto pPrefetchVirtualMemory = []() {
                HMODULE mod = GetModuleHandleW(L"kernel32.dll");
                return mod ? (prefetch_virtual_memory_t) (void *) GetProcAddress(mod, "PrefetchVirtualMemory") : nullptr;
            }();
            if (pPrefetchVirtualMemory && hi > lo) {
                WIN32_MEMORY_RANGE_ENTRY entry{ (PVOID) lo, (SIZE_T) (hi - lo) };
                pPrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
            }
#endif
            if (!done) {
                uint64_t sum = 0;
                const uintptr_t p_lo = lo & ~(uintptr_t) (page - 1);
                for (uintptr_t addr = p_lo; addr < hi && wait_if_busy(); addr += page) {
                    sum += *(const volatile uint8_t *) std::max(lo, addr);
                }
                GGML_UNUSED(sum);
            }
            if (stop.load(std::memory_order_relaxed) || aborted.load(std::memory_order_relaxed)) {
                break;
            }
            const size_t finished = done_chunks.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (finished == n_chunks && !stop.load(std::memory_order_acquire) && !aborted.load(std::memory_order_acquire)) {
                const int64_t now = ggml_time_us();
                const int64_t dt_us = now - t_warm_start_us;
                t_warm_done_us.store(dt_us, std::memory_order_relaxed);
#if defined(__linux__)
                last_residency_check_us.store(now, std::memory_order_release);
#endif
                complete.store(true, std::memory_order_release);
                const uint64_t pauses = yield_pauses.load(std::memory_order_relaxed);
                LLAMA_LOG_WARN("%s: [PLEWARM] table resident in PTEs (%zu MiB in %.1f ms, avail=%zu MiB, pauses=%" PRIu64 ")\n",
                        __func__, tensor_bytes >> 20, dt_us / 1e3, llama_moe_arena::available_memory() >> 20, pauses);
            }
        }
    } catch (const std::exception & e) {
        aborted.store(true, std::memory_order_release);
        stop_cv.notify_all();
        LLAMA_LOG_WARN("%s: [PLEWARM] background warm-up stopped due to error: %s\n", __func__, e.what());
    } catch (...) {
        aborted.store(true, std::memory_order_release);
        stop_cv.notify_all();
        LLAMA_LOG_WARN("%s: [PLEWARM] background warm-up stopped due to unknown error\n", __func__);
    }
}

static inline size_t ple_hot_set_index(uint64_t key, size_t set_mask) {
    // Fibonacci mix across 64 bits so sequential/XOR-hashed rows spread uniformly over 4-way sets.
    const uint64_t h = (key * UINT64_C(11400714819323198485)) ^ (key >> 17);
    return (size_t) (h & (uint64_t) set_mask);
}

static void ple_copy_table_rows(
        const uint8_t * src_base,
        size_t          src_stride,
        size_t          row_bytes,
        int64_t         n_rows,
        bool            table_complete,
        const int32_t * idx,
        size_t          count,
        uint8_t       * dst) {
    bool need_parallel = count >= 65536;
#if defined(__linux__)
    if (!need_parallel && count >= 16 && !table_complete) {
        const size_t page = ple_warm_page_size();
        const size_t probes[4] = { 0, count / 3, (2 * count) / 3, count - 1 };
        for (size_t p : probes) {
            const int32_t r = idx[p];
            if (r >= 0 && r < n_rows) {
                const uintptr_t addr = (uintptr_t) (src_base + (size_t) r * src_stride);
                const uintptr_t pg = addr & ~(uintptr_t) (page - 1);
                unsigned char v = 1;
                if (mincore((void *) pg, page, &v) == 0 && (v & 1) == 0) {
                    need_parallel = true;
                    break;
                }
            }
        }
    }
#else
    // 0 disables the threshold: only the count >= 65536 path above may then go parallel.
    const size_t par_min = ple_gather_par_min();
    if (!table_complete && par_min > 0 && count >= par_min) {
        need_parallel = true;
    }
#endif

    auto copy_range = [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const int32_t r = idx[i];
            GGML_ASSERT(r >= 0 && r < n_rows);
            std::memcpy(dst + i * row_bytes, src_base + (size_t) r * src_stride, row_bytes);
        }
    };

    if (!need_parallel) {
        copy_range(0, count);
        return;
    }
    const size_t n_thr = std::min<size_t>(8, std::max<size_t>(1, count / 4));
    const size_t step = (count + n_thr - 1) / n_thr;
    std::vector<std::thread> th;
    th.reserve(n_thr - 1);
    {
        ple_thread_join_guard joiner{ th };
        for (size_t t = 1; t < n_thr; ++t) {
            const size_t i0 = std::min(count, t * step);
            const size_t i1 = std::min(count, i0 + step);
            if (i0 < i1) {
                th.emplace_back(copy_range, i0, i1);
            }
        }
        copy_range(0, std::min(count, step));
    }
}

bool llama_ple_warm::probe_hot(int32_t row, uint8_t * dst_row) const {
    GGML_ASSERT(row >= 0 && row < n_rows);
    const uint64_t key = (uint64_t) row + 1;
    const size_t set_idx = ple_hot_set_index(key, set_mask);
    const size_t base = set_idx * WAYS;
    auto & lk = locks[set_idx & (N_STRIPES - 1)];

    while (lk.test_and_set(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    bool hit = false;
    for (size_t w = 0; w < WAYS; ++w) {
        const uint64_t tag = tags[base + w];
        if ((tag & TAG_MASK) == key) {
            const uint8_t weight = (uint8_t) (tag >> 56);
            if (weight < 3) {
                tags[base + w] = key | ((uint64_t) (weight + 1) << 56);
            }
            std::memcpy(dst_row, payload + (base + w) * row_bytes, row_bytes);
            hit = true;
            break;
        }
    }
    lk.clear(std::memory_order_release);
    if (hit) {
        hits.fetch_add(1, std::memory_order_relaxed);
    }
    return hit;
}

void llama_ple_warm::fill_hot_miss(int32_t row, uint8_t * dst_row) const {
    GGML_ASSERT(row >= 0 && row < n_rows);
    // Fault OUTSIDE the shard lock so concurrent worker threads overlap NVMe reads cleanly.
    std::memcpy(dst_row, src_base + (size_t) row * src_stride, row_bytes);
    misses.fetch_add(1, std::memory_order_relaxed);

    const uint64_t key = (uint64_t) row + 1;
    const size_t set_idx = ple_hot_set_index(key, set_mask);
    const size_t base = set_idx * WAYS;
    auto & lk = locks[set_idx & (N_STRIPES - 1)];

    while (lk.test_and_set(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    bool already = false;
    size_t victim = 0;
    uint8_t min_weight = 255;
    for (size_t w = 0; w < WAYS; ++w) {
        const uint64_t tag = tags[base + w];
        const uint64_t tkey = tag & TAG_MASK;
        if (tkey == key) {
            already = true;
            break;
        }
        if (tkey == 0) {
            victim = w;
            min_weight = 0;
            break;
        }
        const uint8_t weight = (uint8_t) (tag >> 56);
        if (weight < min_weight) {
            min_weight = weight;
            victim = w;
        } else if (weight > 1) {
            // Age touched entries slightly to avoid permanent stale residency.
            tags[base + w] = tkey | ((uint64_t) (weight - 1) << 56);
        }
    }
    if (!already) {
        std::memcpy(payload + (base + victim) * row_bytes, dst_row, row_bytes);
        tags[base + victim] = key | (UINT64_C(1) << 56);
    }
    lk.clear(std::memory_order_release);
}

void llama_ple_warm::copy_rows(const int32_t * idx, size_t count, uint8_t * dst) const {
    if (count == 0) {
        return;
    }

    const bool complete = is_complete();
    if (!hot_cache_on || (count >= 1024 && complete)) {
        ple_copy_table_rows(src_base, src_stride, row_bytes, n_rows, complete, idx, count, dst);
        return;
    }

    // Phase 1: fast lock-stripe probe without touching the mmap; only misses hit Phase 2.
    std::vector<size_t> miss_pos;
    miss_pos.reserve(std::min<size_t>(count, 256));
    for (size_t i = 0; i < count; ++i) {
        if (!probe_hot(idx[i], dst + i * row_bytes)) {
            miss_pos.push_back(i);
        }
    }
    if (miss_pos.empty()) {
        return;
    }
    if (miss_pos.size() < 4) {
        for (size_t pos : miss_pos) {
            fill_hot_miss(idx[pos], dst + pos * row_bytes);
        }
        return;
    }
    const size_t n_thr = std::min<size_t>(8, std::max<size_t>(1, miss_pos.size() / 2));
    const size_t step = (miss_pos.size() + n_thr - 1) / n_thr;
    auto work = [&](size_t j0, size_t j1) {
        for (size_t j = j0; j < j1; ++j) {
            const size_t pos = miss_pos[j];
            fill_hot_miss(idx[pos], dst + pos * row_bytes);
        }
    };
    std::vector<std::thread> th;
    th.reserve(n_thr - 1);
    {
        ple_thread_join_guard joiner{ th };
        for (size_t t = 1; t < n_thr; ++t) {
            const size_t j0 = std::min(miss_pos.size(), t * step);
            const size_t j1 = std::min(miss_pos.size(), j0 + step);
            if (j0 < j1) {
                th.emplace_back(work, j0, j1);
            }
        }
        work(0, std::min(miss_pos.size(), step));
    }
}

void llama_ple_copy_rows(const llama_ple_warm * warm, const ggml_tensor * table, const int32_t * idx, size_t count, uint8_t * dst) {
    if (count == 0) {
        return;
    }
    if (warm && warm->matches(table)) {
        warm->copy_rows(idx, count, dst);
        return;
    }
    const size_t rb = ggml_row_size(table->type, table->ne[0]);
    ple_copy_table_rows((const uint8_t *) table->data, table->nb[1], rb, table->ne[1], false, idx, count, dst);
}
