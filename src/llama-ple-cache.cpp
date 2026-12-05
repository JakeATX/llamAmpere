#include "llama-ple-cache.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>

#ifdef __linux__
#include <climits>
#include <fcntl.h>
#include <new>
#include <system_error>
#include <thread>
#endif

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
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

bool llama_ple_make_resident(const ggml_tensor * tensor, [[maybe_unused]] int fd, [[maybe_unused]] size_t file_offset) {
    if (!tensor || !tensor->data || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) {
        LLAMA_LOG_WARN("%s: [PLERAM] table is not a host tensor; left as is\n", __func__);
        return false;
    }
    const size_t bytes = ggml_nbytes(tensor);
#ifdef __linux__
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
    constexpr size_t chunk = 64ull << 20;
    const int64_t t_start_us = ggml_time_us();
    int n_threads = 1;
    if (fd >= 0) {
        n_threads = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
        if (const char * env = getenv("LLAMA_PLE_READ_THREADS")) {
            char * end = nullptr;
            const long value = strtol(env, &end, 10);
            if (*end == '\0' && value > 0) {
                n_threads = (int) std::min<long>(value, INT_MAX);
            }
        }
        const size_t n_chunks = 1 + (len - 1) / chunk;
        n_threads = (int) std::min<size_t>(n_threads, n_chunks);
        const size_t file_first = file_offset + (first - start);

        // The read file pages stay in the page cache by default (reclaimable), so the next start copies from RAM instead of
        // the disk; LLAMA_PLE_DROP_CACHE=1 drops them as they are read (no double page-cache footprint, every start reads disk).
        static const bool drop_cache = [] { const char * e = getenv("LLAMA_PLE_DROP_CACHE"); return e && atoi(e) == 1; }();
        // Drop any PTEs left by tensor validation (lets the optional fadvise above reclaim the file pages).
        madvise((void *) first, len, MADV_DONTNEED);
        std::atomic<int> error{0};
        auto read_range = [&](size_t off, size_t end) {
            while (off < end && !error.load(std::memory_order_relaxed)) {
                const size_t n = std::min(chunk, end - off);
                const off_t offset = (off_t) (file_first + off);
                for (size_t done = 0; done < n;) {
                    const ssize_t got = pread(fd, (char *) buf + off + done, n - done, offset + (off_t) done);
                    if (got < 0 && errno == EINTR) { continue; }
                    if (got <= 0) {
                        error.store(got < 0 ? errno : EIO, std::memory_order_relaxed);
                        return;
                    }
                    done += (size_t) got;
                }
                if (drop_cache) {
                    posix_fadvise(fd, offset, (off_t) n, POSIX_FADV_DONTNEED);
                }
                off += n;
            }
        };

        std::vector<std::thread> readers;
        try {
            readers.reserve(n_threads - 1);
            const size_t chunks_per_thread = n_chunks / n_threads;
            const size_t extra_chunks = n_chunks % n_threads;
            size_t off = 0;
            for (int i = 0; i < n_threads - 1; ++i) {
                const size_t end = off + (chunks_per_thread + ((size_t) i < extra_chunks)) * chunk;
                readers.emplace_back(read_range, off, end);
                off = end;
            }
            read_range(off, len);
        } catch (const std::system_error & e) {
            error.store(e.code().value(), std::memory_order_relaxed);
        } catch (const std::bad_alloc &) {
            error.store(ENOMEM, std::memory_order_relaxed);
        }
        for (auto & reader : readers) {
            reader.join();
        }
        if (const int err = error.load(std::memory_order_relaxed)) {
            munmap(buf, len);
            LLAMA_LOG_WARN("%s: [PLERAM] read failed (%s); table read on demand\n", __func__, strerror(err));
            return false;
        }
    } else {
        for (size_t off = 0; off < len; off += chunk) {
            const size_t n = std::min(chunk, len - off);
            if (off + n < len) {   // queue the next chunk's file read while this one is copied
                posix_madvise((void *) (first + off + n), std::min(chunk, len - off - n), POSIX_MADV_WILLNEED);
            }
            memcpy((char *) buf + off, (const void *) (first + off), n);
        }
    }
    const double read_s = (ggml_time_us() - t_start_us) / 1e6;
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
        } else {
            LLAMA_LOG_WARN("%s: [PLERAM] remap into place failed (%s); table read on demand\n", __func__, strerror(err));
            munmap(buf, len);
            return false;
        }
    }
    LLAMA_LOG_INFO("%s: [PLERAM] %zu bytes read in %.1f s by %d threads\n", __func__, len, read_s, n_threads);
    return true;
#else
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
