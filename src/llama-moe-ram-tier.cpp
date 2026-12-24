#include "llama-moe-ram-tier.h"
#include "llama-moe-vtier.h"

#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define LLAMA_MOE_RAM_TIER_LINUX 1
#define LLAMA_MOE_RAM_TIER_ACTIVE 1
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <malloc.h>
#define LLAMA_MOE_RAM_TIER_WIN32 1
#define LLAMA_MOE_RAM_TIER_ACTIVE 1
#endif

static long ram_env_long(const char * name, long def, long lo, long hi) {
    const char * v = getenv(name);
    if (v == nullptr || *v == '\0') {
        return def;
    }
    char * end = nullptr;
    errno = 0;
    const long val = strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0') {
        return def;
    }
    return std::clamp(val, lo, hi);
}

bool llama_moe_ram_tier_is_expert_name(const char * name) {
    if (name == nullptr) {
        return false;
    }
    static const char * suffixes[] = {
        ".ffn_gate_exps.weight",
        ".ffn_up_exps.weight",
        ".ffn_down_exps.weight",
        ".ffn_gate_up_exps.weight",
        ".ffn_gate_exps_hot.weight",
        ".ffn_up_exps_hot.weight",
        ".ffn_down_exps_hot.weight",
        ".ffn_gate_up_exps_hot.weight",
        ".ffn_gate_exps_cold.weight",
        ".ffn_up_exps_cold.weight",
        ".ffn_down_exps_cold.weight",
        ".ffn_gate_up_exps_cold.weight",
    };
    const size_t length = strlen(name);
    for (const char * suffix : suffixes) {
        const size_t n = strlen(suffix);
        if (length >= n && strcmp(name + length - n, suffix) == 0) {
            return true;
        }
    }
    return false;
}

llama_moe_ram_mode llama_moe_ram_tier_env_mode(size_t * explicit_bytes_out) {
    if (explicit_bytes_out) {
        *explicit_bytes_out = 0;
    }
    const char * v = getenv("LLAMA_MOE_RAM_MIB");
    if (v == nullptr || *v == '\0' || strcmp(v, "auto") == 0) {
        return llama_moe_ram_mode::automatic;
    }
    if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) {
        return llama_moe_ram_mode::off;
    }
    char * end = nullptr;
    errno = 0;
    const long long mib = strtoll(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || mib <= 0) {
        return llama_moe_ram_mode::off;
    }
    if (explicit_bytes_out) {
        const uint64_t capped = std::min<uint64_t>((uint64_t) mib, (uint64_t) (SIZE_MAX >> 20));
        *explicit_bytes_out = (size_t) (capped << 20);
    }
    return llama_moe_ram_mode::explicit_mib;
}

bool llama_moe_ram_tier_explicit() {
#ifdef LLAMA_MOE_RAM_TIER_ACTIVE
    size_t bytes = 0;
    return llama_moe_ram_tier_env_mode(&bytes) == llama_moe_ram_mode::explicit_mib && bytes > 0;
#else
    return false;
#endif
}

llama_moe_ram_budget_plan llama_moe_ram_tier_plan_budget(const llama_moe_ram_budget_input & in) {
    llama_moe_ram_budget_plan out;
    if (in.mode == llama_moe_ram_mode::off) {
        out.reason = "disabled (--moe-ram-mib off)";
        return out;
    }
    if (in.host_expert_bytes == 0) {
        out.reason = "no mapped host experts";
        return out;
    }
    if (in.mode == llama_moe_ram_mode::explicit_mib) {
        if (in.explicit_bytes == 0) {
            out.reason = "zero explicit budget";
            return out;
        }
        out.engage = true;
        out.budget_bytes = std::min(in.explicit_bytes, in.host_expert_bytes);
        out.reason = "explicit --moe-ram-mib";
        return out;
    }
    // automatic mode: engage ONLY when total host experts exceed usable RAM headroom
    if (in.available_bytes == 0) {
        out.reason = "available RAM unknown";
        return out;
    }
    size_t overhead = in.headroom_bytes;
    if (in.reserve_bytes > SIZE_MAX - overhead) {
        overhead = SIZE_MAX;
    } else {
        overhead += in.reserve_bytes;
    }
    if (in.staging_bytes > SIZE_MAX - overhead) {
        overhead = SIZE_MAX;
    } else {
        overhead += in.staging_bytes;
    }
    const size_t usable = in.available_bytes > overhead ? (in.available_bytes - overhead) : 0;
    if (in.host_expert_bytes <= usable) {
        out.reason = "all host experts fit in usable RAM";
        return out;
    }
    if (usable < in.min_budget_bytes) {
        out.reason = "usable RAM below minimum tier budget";
        return out;
    }
    out.engage = true;
    out.budget_bytes = usable;
    out.reason = "auto (host experts exceed usable RAM)";
    return out;
}

#ifdef LLAMA_MOE_RAM_TIER_ACTIVE

static constexpr size_t ram_tier_align      = 4096; // page & O_DIRECT / FILE_FLAG_NO_BUFFERING alignment
static constexpr size_t ram_tier_slot_align = 64;   // cache-line / SIMD alignment

static size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

namespace {

#ifdef LLAMA_MOE_RAM_TIER_LINUX
using ram_file_handle = int;
static constexpr ram_file_handle ram_invalid_handle = -1;
static inline bool ram_handle_valid(ram_file_handle h) { return h >= 0; }
static inline void ram_close_handle(ram_file_handle & h) {
    if (h >= 0) {
        close(h);
        h = -1;
    }
}
static inline void * ram_alloc_aligned(size_t align, size_t bytes) {
    void * p = nullptr;
    return (posix_memalign(&p, align, bytes) == 0) ? p : nullptr;
}
static inline void ram_free_aligned(void * p) {
    free(p);
}
static inline void * ram_alloc_pool_mem(size_t bytes) {
    void * m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (m == MAP_FAILED) ? nullptr : m;
}
static inline void ram_free_pool_mem(void * ptr, size_t bytes) {
    if (ptr) {
        munmap(ptr, bytes);
    }
}
#else // LLAMA_MOE_RAM_TIER_WIN32
using ram_file_handle = HANDLE;
static const ram_file_handle ram_invalid_handle = INVALID_HANDLE_VALUE;
static inline bool ram_handle_valid(ram_file_handle h) { return h != INVALID_HANDLE_VALUE && h != nullptr; }
static inline void ram_close_handle(ram_file_handle & h) {
    if (h != INVALID_HANDLE_VALUE && h != nullptr) {
        CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
    }
}
static inline void * ram_alloc_aligned(size_t align, size_t bytes) {
    return _aligned_malloc(bytes, align);
}
static inline void ram_free_aligned(void * p) {
    _aligned_free(p);
}
static inline void * ram_alloc_pool_mem(size_t bytes) {
    return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}
static inline void ram_free_pool_mem(void * ptr, size_t /*bytes*/) {
    if (ptr) {
        VirtualFree(ptr, 0, MEM_RELEASE);
    }
}
#endif

struct ram_entry {
    int32_t  slot    = -1;    // slot index in its pool, or -1 if absent
    uint32_t region  = 0;     // region index
    bool     loading = false; // O_DIRECT read currently in flight
};

struct ram_slot {
    int64_t  entry_id = -1;    // global entry id occupying this slot, or -1 if free
    uint64_t epoch    = 0;     // epoch of last ensure
    uint32_t pins     = 0;     // concurrent read() pin count
    uint8_t  ref_bits = 0;     // 2-bit saturating CLOCK reference counter (0..3)
    bool     loading  = false; // true while initial read into this slot is in flight
};

struct ram_pool {
    size_t slot_bytes  = 0; // aligned byte stride per slot
    size_t n_slots     = 0; // fixed slot count (hard ceiling)
    size_t used_slots  = 0; // occupied slots
    size_t alloc_bytes = 0; // page-aligned mmap size (sum across pools <= budget)
    size_t clock_hand  = 0; // CLOCK victim scan cursor
    size_t next_free   = 0; // bump cursor for never-used slots [0..n_slots)
    char * base        = nullptr;
    bool   pinned      = false;
    std::vector<ram_slot> slots;

    char * slot_ptr(int32_t s) const {
        return base + (size_t) s * slot_bytes;
    }
};

struct ram_region {
    const char *    host            = nullptr;
    size_t          nbytes          = 0; // n_expert * stride
    size_t          stride          = 0;
    int64_t         n_expert        = 0;
    size_t          file_offset     = 0;
    ram_file_handle handle          = ram_invalid_handle;
    bool            direct          = false;
    ram_file_handle mirror_handle   = ram_invalid_handle;
    bool            mirror_direct   = false;
    int             primary_fd_key  = -1;
    std::string     mirror_path_key;
    int32_t         layer           = -1;
    const void *    owner           = nullptr;
    int64_t         first           = 0; // global id of expert 0
    size_t          pool_idx        = 0; // index into pools[]
    size_t          used_slots      = 0; // resident slots belonging to this region
    bool            live            = true;
};

// Fixed worker thread pool: run(jobs) executes all jobs on workers + calling thread.
struct ram_reader_pool {
    std::vector<std::thread> threads;
    std::mutex mtx;
    std::condition_variable cv, cv_done;
    const std::vector<std::function<void()>> * jobs = nullptr;
    std::atomic<size_t> next{0};
    size_t n_done = 0;
    int n_busy = 0;
    uint64_t gen = 0;
    bool stop = false;

    explicit ram_reader_pool(int n) {
        for (int i = 0; i < n - 1; ++i) {
            threads.emplace_back([this] { worker(); });
        }
    }
    ~ram_reader_pool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }
    size_t drain(const std::vector<std::function<void()>> * js) {
        size_t mine = 0;
        for (size_t i = next.fetch_add(1); i < js->size(); i = next.fetch_add(1)) {
            (*js)[i]();
            ++mine;
        }
        return mine;
    }
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            const std::vector<std::function<void()>> * js = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return stop || gen != seen; });
                if (stop) {
                    return;
                }
                seen = gen;
                if (jobs == nullptr) {
                    continue;
                }
                js = jobs;
                n_busy++;
            }
            const size_t mine = drain(js);
            std::lock_guard<std::mutex> lk(mtx);
            n_done += mine;
            n_busy--;
            cv_done.notify_all();
        }
    }
    void run(const std::vector<std::function<void()>> & js) {
        if (js.size() <= 1 || threads.empty()) {
            for (const auto & j : js) {
                j();
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            jobs = &js;
            next.store(0);
            n_done = 0;
            ++gen;
        }
        cv.notify_all();
        const size_t mine = drain(&js);
        std::unique_lock<std::mutex> lk(mtx);
        n_done += mine;
        cv_done.wait(lk, [&] { return n_done == js.size() && n_busy == 0; });
        jobs = nullptr;
    }
};

// Per-thread unpinned 4 KiB-aligned bounce buffer (NEVER cudaHostRegister'd: 100% HMM-safe for O_DIRECT / NO_BUFFERING).
struct unpinned_bounce {
    void * ptr  = nullptr;
    size_t size = 0;

    ~unpinned_bounce() {
        if (ptr) {
            ram_free_aligned(ptr);
        }
    }
    char * ensure(size_t need) {
        if (need <= size && ptr != nullptr) {
            return (char *) ptr;
        }
        const size_t alloc = align_up(std::max<size_t>(need, ram_tier_align), ram_tier_align);
        void * p = ram_alloc_aligned(ram_tier_align, alloc);
        if (p == nullptr) {
            return nullptr;
        }
        if (ptr) {
            ram_free_aligned(ptr);
        }
        ptr = p;
        size = alloc;
        return (char *) ptr;
    }
};

#ifdef LLAMA_MOE_RAM_TIER_WIN32
struct win32_ov_event {
    HANDLE ev = nullptr;
    win32_ov_event() { ev = CreateEventA(nullptr, TRUE, FALSE, nullptr); }
    ~win32_ov_event() { if (ev) { CloseHandle(ev); } }
};

static bool win32_pread_chunk(HANDLE h, void * dst, size_t len, uint64_t offset, size_t & got_out) {
    got_out = 0;
    thread_local win32_ov_event ov_ev;
    if (ov_ev.ev == nullptr) {
        return false;
    }
    ResetEvent(ov_ev.ev);
    OVERLAPPED ov{};
    ov.Offset     = (DWORD) (offset & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD) (offset >> 32);
    ov.hEvent     = ov_ev.ev;
    const DWORD req = (DWORD) std::min<size_t>(len, (size_t) 0x7FFFF000u);
    DWORD got = 0;
    if (!ReadFile(h, dst, req, &got, &ov)) {
        const DWORD err = GetLastError();
        if (err == ERROR_HANDLE_EOF) {
            got_out = 0;
            return true;
        }
        if (err != ERROR_IO_PENDING) {
            return false;
        }
        if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
            if (GetLastError() == ERROR_HANDLE_EOF) {
                got_out = got;
                return true;
            }
            return false;
        }
    }
    got_out = (size_t) got;
    return true;
}

static ram_file_handle ram_open_path_win32(const char * path, size_t probe_offset, bool & direct_out) {
    direct_out = true;
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        direct_out = false;
        h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return INVALID_HANDLE_VALUE;
        }
    }
    if (direct_out) {
        void * probe = ram_alloc_aligned(ram_tier_align, ram_tier_align);
        if (probe != nullptr) {
            const uint64_t fa = (uint64_t) (probe_offset & ~(ram_tier_align - 1));
            size_t got = 0;
            if (!win32_pread_chunk(h, probe, ram_tier_align, fa, got)) {
                CloseHandle(h);
                h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
                direct_out = false;
            }
            ram_free_aligned(probe);
        }
    }
    return h;
}
#endif

static ram_file_handle ram_open_primary(int fd, size_t probe_offset, bool & direct_out) {
#ifdef LLAMA_MOE_RAM_TIER_LINUX
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    direct_out = true;
    int dfd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (dfd < 0) {
        direct_out = false;
        dfd = open(path, O_RDONLY | O_CLOEXEC);
        if (dfd < 0) {
            return -1;
        }
    }
    if (direct_out) {
        void * probe = ram_alloc_aligned(ram_tier_align, ram_tier_align);
        if (probe != nullptr) {
            const size_t fa = probe_offset & ~(ram_tier_align - 1);
            if (pread(dfd, probe, ram_tier_align, (off_t) fa) < 0 && errno == EINVAL) {
                close(dfd);
                dfd = open(path, O_RDONLY | O_CLOEXEC);
                direct_out = false;
            }
            ram_free_aligned(probe);
        }
    }
    return dfd;
#else
    HANDLE h_orig = (HANDLE) _get_osfhandle(fd);
    if (h_orig == INVALID_HANDLE_VALUE || h_orig == nullptr) {
        direct_out = false;
        return INVALID_HANDLE_VALUE;
    }
    char path[4096];
    const DWORD n = GetFinalPathNameByHandleA(h_orig, path, (DWORD) sizeof(path), FILE_NAME_NORMALIZED);
    if (n == 0 || n >= sizeof(path)) {
        direct_out = false;
        return INVALID_HANDLE_VALUE;
    }
    return ram_open_path_win32(path, probe_offset, direct_out);
#endif
}

static ram_file_handle ram_open_mirror(ram_file_handle primary, const char * mirror_path,
                                       size_t probe_offset, bool & direct_out) {
    direct_out = false;
    if (!ram_handle_valid(primary) || mirror_path == nullptr || *mirror_path == '\0') {
        return ram_invalid_handle;
    }
#ifdef LLAMA_MOE_RAM_TIER_LINUX
    struct stat st_pri{};
    if (fstat(primary, &st_pri) != 0 || !S_ISREG(st_pri.st_mode)) {
        return -1;
    }
    bool direct = true;
    int mfd = open(mirror_path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (mfd < 0) {
        direct = false;
        mfd = open(mirror_path, O_RDONLY | O_CLOEXEC);
        if (mfd < 0) {
            return -1;
        }
    }
    struct stat st_mir{};
    if (fstat(mfd, &st_mir) != 0 || !S_ISREG(st_mir.st_mode) || st_mir.st_size != st_pri.st_size ||
            (st_mir.st_dev == st_pri.st_dev && st_mir.st_ino == st_pri.st_ino)) {
        close(mfd);
        return -1;
    }
    if (direct) {
        void * probe = ram_alloc_aligned(ram_tier_align, ram_tier_align);
        if (probe != nullptr) {
            const size_t fa = probe_offset & ~(ram_tier_align - 1);
            if (pread(mfd, probe, ram_tier_align, (off_t) fa) < 0 && errno == EINVAL) {
                close(mfd);
                mfd = open(mirror_path, O_RDONLY | O_CLOEXEC);
                direct = false;
            }
            ram_free_aligned(probe);
        }
    }
    direct_out = (mfd >= 0) && direct;
    return mfd;
#else
    BY_HANDLE_FILE_INFORMATION info_pri{}, info_mir{};
    LARGE_INTEGER sz_pri{}, sz_mir{};
    if (!GetFileSizeEx(primary, &sz_pri) || !GetFileInformationByHandle(primary, &info_pri)) {
        return INVALID_HANDLE_VALUE;
    }
    bool direct = false;
    HANDLE mh = ram_open_path_win32(mirror_path, probe_offset, direct);
    if (!ram_handle_valid(mh)) {
        return INVALID_HANDLE_VALUE;
    }
    if (!GetFileSizeEx(mh, &sz_mir) || !GetFileInformationByHandle(mh, &info_mir) ||
            sz_mir.QuadPart != sz_pri.QuadPart ||
            (info_mir.dwVolumeSerialNumber == info_pri.dwVolumeSerialNumber &&
             info_mir.nFileIndexHigh == info_pri.nFileIndexHigh &&
             info_mir.nFileIndexLow == info_pri.nFileIndexLow)) {
        CloseHandle(mh);
        return INVALID_HANDLE_VALUE;
    }
    direct_out = direct;
    return mh;
#endif
}

static bool pread_handle_into(ram_file_handle h, bool direct, size_t f, size_t len,
                              void * dst, size_t & done_out, const std::function<void()> * before_copy = nullptr) {
    done_out = 0;
    const size_t fa   = f & ~(ram_tier_align - 1);
    const size_t fe   = align_up(f + len, ram_tier_align);
    const size_t span = fe - fa;
    thread_local unpinned_bounce bounce_buf;
    char * bounce = bounce_buf.ensure(span);
    if (bounce == nullptr) {
        return false;
    }
    size_t done = 0;
#ifdef LLAMA_MOE_RAM_TIER_LINUX
    while (fa + done < f + len) {
        const ssize_t n = pread(h, bounce + done, span - done, (off_t) (fa + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            done_out = done;
            return false;
        }
        if (n == 0) {
            break;
        }
        done += (size_t) n;
    }
    done_out = done;
    if (!direct && done > 0) {
        posix_fadvise(h, (off_t) fa, (off_t) done, POSIX_FADV_DONTNEED);
    }
#else
    (void) direct;
    while (fa + done < f + len) {
        size_t n = 0;
        if (!win32_pread_chunk(h, bounce + done, span - done, (uint64_t) (fa + done), n)) {
            done_out = done;
            return false;
        }
        if (n == 0) {
            break;
        }
        done += n;
    }
    done_out = done;
#endif
    if (fa + done < f + len) {
        return false;
    }
    if (before_copy) {
        (*before_copy)(); // [VTIER] dst may be written only now (its old bytes are being demoted)
    }
    memcpy(dst, bounce + (f - fa), len);
    return true;
}

// Per-drive dynamic completion-time tracker for dual-NVMe direct-I/O striping.
// Tracks atomic in_flight_bytes + aggregate-busy EMA bandwidth so faster NVMe drives
// (e.g. Gen5 vs Gen4) automatically absorb proportionally more concurrent cold reads.
struct ram_drive_state {
    static constexpr double k_init_bw = 4.0 * 1073741824.0;   // 4.0 GiB/s neutral initial estimate
    static constexpr double k_min_bw  = 10.0 * 1048576.0;     // 10 MiB/s clamp floor
    static constexpr double k_max_bw  = 100.0 * 1073741824.0; // 100 GiB/s clamp ceiling

    std::atomic<int64_t>  in_flight_bytes{0};
    std::atomic<uint64_t> ema_bw_bits{0};
    std::atomic<uint64_t> reads{0};
    std::atomic<uint64_t> bytes{0};

    // Protected by impl::mtx_sched (tracks aggregate drive-busy throughput across concurrent threads).
    int32_t                               active_reads = 0;
    std::chrono::steady_clock::time_point busy_start{};
    uint64_t                              period_bytes = 0;

    ram_drive_state() { store_bw(k_init_bw); }

    double load_bw() const {
        const uint64_t bits = ema_bw_bits.load(std::memory_order_relaxed);
        double v = k_init_bw;
        memcpy(&v, &bits, sizeof(v));
        return v;
    }
    void store_bw(double v) {
        const double clamped = std::clamp(v, k_min_bw, k_max_bw);
        uint64_t bits = 0;
        memcpy(&bits, &clamped, sizeof(bits));
        ema_bw_bits.store(bits, std::memory_order_relaxed);
    }
    void update_bw(double sample_bps) {
        constexpr double alpha = 0.2;
        const double clamped = std::clamp(sample_bps, k_min_bw, k_max_bw);
        const double cur = load_bw();
        store_bw((1.0 - alpha) * cur + alpha * clamped);
    }
};

} // namespace

struct llama_moe_ram_tier::impl {
    size_t budget = 0;
    bool is_finalized = false;
    mutable std::mutex mtx;
    std::condition_variable cv_loaded;
    std::mutex mtx_pool; // serializes worker thread pool batches; NEVER acquired while holding mtx

    std::vector<ram_region> regions;
    std::map<uintptr_t, size_t> by_host; // host begin -> region index
    std::unordered_map<int32_t, std::vector<size_t>> by_layer; // layer -> region indices
    std::vector<ram_entry> entries;
    int32_t admit_floor = INT32_MAX; // set_admit_layer_floor(): victims only from layers below it
    std::vector<uint8_t> keep; // per entry: set_keep(), never an admission victim
    std::unordered_map<int32_t, std::vector<float>> admit_est; // set_admit_estimate(): layer -> per-expert estimate
    std::vector<float> score; // per entry: frequency score for read(..., admit) (add_scores / ensure touches)
    std::vector<ram_pool> pools;
    // [VTIER] LLAMA_MOE_VTIER: victims go to a store on a second card and are read back from it before the drive
    std::unique_ptr<llama_moe_vtier> vt;
    int64_t last_evicted = -1; // entry the last find_*victim_locked() call evicted (-1: none). Caller holds mtx.

    // [VTIER] the evicted entry's bytes, still in src (its old slot), go to the store. Called before the slot is written.
    std::vector<uint8_t> evict_n; // [VTIER] evictions per entry (LLAMA_MOE_VTIER_DEMOTE_EVICTS), written under mtx

    // [VTIER] LLAMA_MOE_VTIER_TRACE=<file>: the events a store sees (evictions, the reads that could be served from it,
    // RAM hits, admissions), as 32-byte records, so store policies can be replayed offline
    // (scripts/moe-vtier-replay.py). Works with or without a store. Kinds: M region map (entry = first id, len = stride,
    // off = n_expert, dur_us = layer, site = pool), E eviction, L read that asks the store (flags bit0 take, bit1 served
    // by the store, bit2 failed; dur_us = its time), H RAM hit, A admitted by B1 (the pool holds it again), T epoch.
    // Sites: 1 decode miss, 2 prefill, 3 stream into pool, 4 stream scratch, 6 B1 piece, 7 B1 admission.
    struct trace_rec {
        uint64_t t_ns;
        uint32_t entry, len, off, dur_us;
        float    score;
        uint8_t  kind, site, evn, flags;
    };
    static_assert(sizeof(trace_rec) == 32, "trace record layout");
    struct tracer {
        FILE * f = nullptr;
        std::mutex m;
        std::vector<trace_rec> buf;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), t_flush = t0;
        uint64_t n = 0;
        ~tracer() { flush(); if (f) { fclose(f); } }
        void flush() {
            if (f && !buf.empty()) {
                fwrite(buf.data(), sizeof(trace_rec), buf.size(), f);
                fflush(f);
            }
            buf.clear();
            t_flush = std::chrono::steady_clock::now();
        }
        void add(char kind, uint8_t site, uint32_t entry, uint32_t off, uint32_t len, uint32_t dur_us, float score,
                 uint8_t evn, uint8_t flags) {
            std::lock_guard<std::mutex> lk(m);
            trace_rec r;
            r.t_ns   = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            r.entry  = entry;
            r.len    = len;
            r.off    = off;
            r.dur_us = dur_us;
            r.score  = score;
            r.kind   = (uint8_t) kind;
            r.site   = site;
            r.evn    = evn;
            r.flags  = flags;
            buf.push_back(r);
            n++;
            if (buf.size() >= 8192) {
                flush();
            }
        }
        void maybe_flush() {
            std::lock_guard<std::mutex> lk(m);
            if (std::chrono::steady_clock::now() - t_flush > std::chrono::milliseconds(500)) {
                flush();
            }
        }
    };
    std::unique_ptr<tracer> tr;
    uint8_t tr_site = 0; // site of the caller holding mtx, for the evictions it causes
    // caller holds mtx (reads score / evict_n)
    void trace_locked(char kind, uint8_t site, int64_t id, size_t off, size_t len, uint32_t dur_us = 0, uint8_t flags = 0) {
        if (tr && id >= 0) {
            tr->add(kind, site, (uint32_t) id, (uint32_t) off, (uint32_t) len, dur_us,
                    (size_t) id < score.size() ? score[(size_t) id] : 0.0f,
                    (size_t) id < evict_n.size() ? evict_n[(size_t) id] : 0, flags);
        }
    }
    // without mtx: no score / eviction count
    void trace_free(char kind, uint8_t site, int64_t id, size_t off, size_t len, uint32_t dur_us, uint8_t flags) {
        if (tr && id >= 0) {
            tr->add(kind, site, (uint32_t) id, (uint32_t) off, (uint32_t) len, dur_us, -1.0f, 0, flags);
        }
    }
    static uint32_t us_since(std::chrono::steady_clock::time_point t) {
        return (uint32_t) std::min<int64_t>(UINT32_MAX, std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t).count());
    }

    // [VTIER] policy knobs (read once)
    struct vt_policy {
        long     min_ev   = ram_env_long("LLAMA_MOE_VTIER_DEMOTE_EVICTS", 1, 1, 255);
        float    min_sc   = [] { const char * e = getenv("LLAMA_MOE_VTIER_DEMOTE_SCORE"); return e && *e ? (float) atof(e) : 0.0f; }();
        bool     fill     = ram_env_long("LLAMA_MOE_VTIER_FILL", 0, 0, 1) == 1;        // no filter while the store has room
        bool     freq     = ram_env_long("LLAMA_MOE_VTIER_ADMIT_FREQ", 0, 0, 1) == 1;  // newcomer must beat the store's LRU
        bool     keep     = ram_env_long("LLAMA_MOE_VTIER_KEEP", 0, 0, 1) == 1;        // inclusive: hits stay in the store
        uint32_t sites    = (uint32_t) ram_env_long("LLAMA_MOE_VTIER_DEMOTE_SITES", 0xff, 0, 0xff); // bit s: site s demotes
    };
    static const vt_policy & vtp() { static const vt_policy p; return p; }

    // [VTIER] reads per entry that had to ask the store (RAM-tier misses), halved every 8 x entries counts (aging)
    std::unique_ptr<std::atomic<uint16_t>[]> missc;
    std::atomic<uint64_t> miss_total{0};
    void note_miss(int64_t id) {
        if (!missc || id < 0 || (size_t) id >= entries.size()) {
            return;
        }
        std::atomic<uint16_t> & c = missc[(size_t) id];
        const uint16_t v = c.load(std::memory_order_relaxed);
        if (v < UINT16_MAX) {
            c.store((uint16_t) (v + 1), std::memory_order_relaxed);
        }
        if (miss_total.fetch_add(1, std::memory_order_relaxed) + 1 >= 8 * (uint64_t) entries.size()) {
            miss_total.store(0, std::memory_order_relaxed);
            for (size_t i = 0; i < entries.size(); ++i) {
                missc[i].store((uint16_t) (missc[i].load(std::memory_order_relaxed) / 2), std::memory_order_relaxed);
            }
        }
    }
    uint16_t misses_of(uint64_t id) const {
        return missc && id < entries.size() ? missc[(size_t) id].load(std::memory_order_relaxed) : 0;
    }

    void vt_demote(int64_t vic, const char * src, uint8_t site = 0) {
        if (vt && vic >= 0 && (size_t) vic < entries.size()) {
            const vt_policy & P = vtp();
            const ram_region & r = regions[entries[(size_t) vic].region];
            if (site < 8 && !(P.sites & (1u << site))) {
                vt->note_filtered();
                return;
            }
            uint64_t lru = UINT64_MAX;
            const bool full = (P.fill || P.freq) && vt->victim((uint32_t) r.pool_idx, lru);
            if (P.fill && !full) {
                vt->put((uint32_t) r.pool_idx, (uint64_t) vic, src, r.stride); // room left: every victim is welcome
                return;
            }
            // which victims are worth the card: from their Nth eviction on (they come back), or a high enough score
            if ((P.min_ev > 1 && (size_t) vic < evict_n.size() && evict_n[(size_t) vic] < P.min_ev) ||
                    (P.min_sc > 0.0f && (size_t) vic < score.size() && score[(size_t) vic] < P.min_sc) ||
                    (P.freq && full && lru != UINT64_MAX && misses_of((uint64_t) vic) <= misses_of(lru))) {
                vt->note_filtered();
                return;
            }
            vt->put((uint32_t) r.pool_idx, (uint64_t) vic, src, r.stride);
        }
    }
    // [VTIER] one whole expert into dst: from the store when it has it (take: the entry leaves it, dst is a pool slot),
    // else from the drive. false = the drive read failed.
    bool load_expert(const ram_region & r, int64_t e, char * dst, uint64_t & nr, bool take, uint8_t site = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        note_miss(r.first + e);
        take = take && !vtp().keep; // [VTIER] LLAMA_MOE_VTIER_KEEP=1: the store keeps its copy
        if (vt && vt->get((uint64_t) (r.first + e), 0, r.stride, dst, take)) {
            trace_free('L', site, r.first + e, 0, r.stride, us_since(t0), (uint8_t) ((take ? 1 : 0) | 2));
            return true;
        }
        const bool ok = read_region_into(r, (size_t) e * r.stride, r.stride, dst, nr);
        trace_free('L', site, r.first + e, 0, r.stride, us_since(t0), (uint8_t) ((take ? 1 : 0) | (ok ? 0 : 4)));
        return ok;
    }
    // [VTIER] [o, o + n) of region r into out: the experts the store holds from it (they stay there), the runs between
    // them from the drive
    bool read_run(const ram_region & r, size_t o, size_t n, char * out, uint64_t & nr, uint64_t & from_vt) {
        if (missc) {
            for (int64_t e = (int64_t) (o / r.stride); (size_t) e * r.stride < o + n; ++e) {
                note_miss(r.first + e);
            }
        }
        if (tr && !vt) {
            // [VTIER] trace: one record per expert of the run; the drive part is read as one run, so its time is not split
            for (size_t a = o; a < o + n;) {
                const int64_t e = (int64_t) (a / r.stride);
                const size_t b = std::min(o + n, (size_t) (e + 1) * r.stride);
                trace_free('L', 6, r.first + e, a - (size_t) e * r.stride, b - a, 0, 0);
                a = b;
            }
        }
        if (!vt) {
            return read_region_into(r, o, n, out, nr);
        }
        size_t miss_o = o, miss_n = 0;
        for (size_t a = o; a < o + n;) {
            const int64_t e = (int64_t) (a / r.stride);
            const size_t b = std::min(o + n, (size_t) (e + 1) * r.stride);
            const auto t0 = std::chrono::steady_clock::now();
            if (vt->get((uint64_t) (r.first + e), a - (size_t) e * r.stride, b - a, out + (a - o), false)) {
                trace_free('L', 6, r.first + e, a - (size_t) e * r.stride, b - a, us_since(t0), 2);
                from_vt += b - a;
                if (miss_n > 0 && !read_region_into(r, miss_o, miss_n, out + (miss_o - o), nr)) {
                    return false;
                }
                miss_n = 0;
                miss_o = b;
            } else {
                trace_free('L', 6, r.first + e, a - (size_t) e * r.stride, b - a, 0, 0);
                miss_n += b - a;
            }
            a = b;
        }
        return miss_n == 0 || read_region_into(r, miss_o, miss_n, out + (miss_o - o), nr);
    }

    // Deduplicated per-shard OS file handles (O(shards) instead of O(tensors); avoids ulimit -n EMFILE on 552B B2 models).
    struct shared_handle {
        ram_file_handle handle = ram_invalid_handle;
        bool            direct = false;
        size_t          refs   = 0;
    };
    std::unordered_map<int, shared_handle>         primary_handles;
    std::unordered_map<std::string, shared_handle> mirror_handles;

    uint64_t cur_epoch = 2;
    llama_moe_ram_stats st;
    ram_reader_pool reader;

    // Dual-NVMe drive scheduler state (0 = primary, 1 = mirror) + mirror consecutive-error circuit-breaker.
    mutable std::mutex    mtx_sched;
    ram_drive_state       drives[2];
    bool                  freeze_ema = false;
    std::atomic<uint32_t> mirror_consec_errors{0};
    std::atomic<bool>     mirror_disabled{false};
    static constexpr uint32_t k_mirror_err_limit = 8;

    int acquire_drive(bool has_mirror, size_t req_bytes) {
        std::lock_guard<std::mutex> lk(mtx_sched);
        int d = 0;
        if (has_mirror) {
            if (!freeze_ema && drives[1].reads.load(std::memory_order_relaxed) == 0 &&
                    drives[0].reads.load(std::memory_order_relaxed) > 0 && drives[1].active_reads == 0) {
                d = 1; // probe mirror at least once so both drives measure real bandwidth
            } else {
                const double bw0 = drives[0].load_bw();
                const double bw1 = drives[1].load_bw();
                const double q0  = (double) (drives[0].in_flight_bytes.load(std::memory_order_relaxed) + (int64_t) req_bytes) / bw0;
                const double q1  = (double) (drives[1].in_flight_bytes.load(std::memory_order_relaxed) + (int64_t) req_bytes) / bw1;
                d = (q1 < q0) ? 1 : 0;
            }
        }
        drives[d].in_flight_bytes.fetch_add((int64_t) req_bytes, std::memory_order_acq_rel);
        if (drives[d].active_reads++ == 0) {
            drives[d].busy_start   = std::chrono::steady_clock::now();
            drives[d].period_bytes = 0;
        }
        return d;
    }

    void acquire_drive_specific(int d, size_t req_bytes) {
        std::lock_guard<std::mutex> lk(mtx_sched);
        drives[d].in_flight_bytes.fetch_add((int64_t) req_bytes, std::memory_order_acq_rel);
        if (drives[d].active_reads++ == 0) {
            drives[d].busy_start   = std::chrono::steady_clock::now();
            drives[d].period_bytes = 0;
        }
    }

    void release_drive(int d, size_t req_bytes, size_t done_bytes, bool ok) {
        std::lock_guard<std::mutex> lk(mtx_sched);
        drives[d].in_flight_bytes.fetch_sub((int64_t) req_bytes, std::memory_order_acq_rel);
        const auto now = std::chrono::steady_clock::now();
        if (ok) {
            drives[d].reads.fetch_add(1, std::memory_order_relaxed);
            drives[d].bytes.fetch_add((uint64_t) done_bytes, std::memory_order_relaxed);
            drives[d].period_bytes += (uint64_t) done_bytes;
        }
        if (drives[d].active_reads > 0) {
            drives[d].active_reads--;
        }
        if (!freeze_ema && drives[d].period_bytes > 0) {
            const double dt = std::chrono::duration<double>(now - drives[d].busy_start).count();
            if (drives[d].active_reads == 0 || dt >= 0.002) {
                if (dt > 1e-6) {
                    drives[d].update_bw((double) drives[d].period_bytes / dt);
                }
                drives[d].busy_start   = now;
                drives[d].period_bytes = 0;
            }
        }
    }

    void note_mirror_result(bool ok) {
        if (ok) {
            mirror_consec_errors.store(0, std::memory_order_relaxed);
            return;
        }
        const uint32_t n = mirror_consec_errors.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n >= k_mirror_err_limit && !mirror_disabled.exchange(true, std::memory_order_acq_rel)) {
            fprintf(stderr, "llama_moe_ram_tier: [MOE-RAM-TIER] mirror drive disabled after %u consecutive I/O errors; falling back to primary only\n", n);
        }
    }

    bool read_region_into(const ram_region & r, size_t offset_in_region, size_t len, void * dst, uint64_t & bytes_read_out,
                          const std::function<void()> * before_copy = nullptr) {
        const size_t f    = r.file_offset + offset_in_region;
        const size_t fa   = f & ~(ram_tier_align - 1);
        const size_t fe   = align_up(f + len, ram_tier_align);
        const size_t span = fe - fa;
        const bool has_mirror = ram_handle_valid(r.mirror_handle) && !mirror_disabled.load(std::memory_order_acquire);
        const int d0 = acquire_drive(has_mirror, span);
        size_t done = 0;
        bool ok = pread_handle_into(d0 == 1 ? r.mirror_handle : r.handle,
                                    d0 == 1 ? r.mirror_direct : r.direct,
                                    f, len, dst, done, before_copy);
        release_drive(d0, span, done, ok);
        if (d0 == 1) {
            note_mirror_result(ok);
        }
        bytes_read_out += done;
        if (!ok && has_mirror) {
            const int d1 = 1 - d0;
            acquire_drive_specific(d1, span);
            size_t done2 = 0;
            ok = pread_handle_into(d1 == 1 ? r.mirror_handle : r.handle,
                                   d1 == 1 ? r.mirror_direct : r.direct,
                                   f, len, dst, done2, before_copy);
            release_drive(d1, span, done2, ok);
            if (d1 == 1) {
                note_mirror_result(ok);
            }
            bytes_read_out += done2;
        }
        return ok;
    }

    // Reusable CUDA-pinned streaming scratch buffer for zero-eviction prefill bypass (lazy-allocated).
    char * stream_base        = nullptr;
    size_t stream_alloc_bytes = 0;
    size_t stream_slot_bytes  = 0;
    size_t stream_n_slots     = 0;
    bool   stream_pinned      = false;
    bool   prefill_bypass     = true;

    bool (*cuda_pin)(void *, size_t) = nullptr;
    void (*cuda_unpin)(void *) = nullptr;

    impl(size_t budget_bytes, int n_threads)
        : budget(budget_bytes), reader(std::clamp(n_threads, 1, 64)) {
        st.budget = budget_bytes;
        prefill_bypass = ram_env_long("LLAMA_MOE_RAM_PREFILL_BYPASS", 1, 0, 1) == 1;
    }

    ~impl() {
        vt.reset();
        release_pools();
        for (auto & r : regions) {
            release_region_locked(r);
        }
        for (auto & kv : primary_handles) {
            ram_close_handle(kv.second.handle);
        }
        for (auto & kv : mirror_handles) {
            ram_close_handle(kv.second.handle);
        }
        primary_handles.clear();
        mirror_handles.clear();
    }

    void release_region_locked(ram_region & r) {
        if (!r.live) {
            return;
        }
        if (r.primary_fd_key >= 0) {
            auto it = primary_handles.find(r.primary_fd_key);
            if (it != primary_handles.end()) {
                if (it->second.refs > 1) {
                    it->second.refs--;
                } else {
                    ram_close_handle(it->second.handle);
                    primary_handles.erase(it);
                }
            }
            r.primary_fd_key = -1;
        }
        if (!r.mirror_path_key.empty()) {
            auto it = mirror_handles.find(r.mirror_path_key);
            if (it != mirror_handles.end()) {
                if (it->second.refs > 1) {
                    it->second.refs--;
                } else {
                    ram_close_handle(it->second.handle);
                    mirror_handles.erase(it);
                }
            }
            r.mirror_path_key.clear();
        }
        r.handle        = ram_invalid_handle;
        r.mirror_handle = ram_invalid_handle;
        r.live          = false;
    }

    void release_stream_scratch() {
        if (stream_base) {
            if (stream_pinned && cuda_unpin) {
                cuda_unpin(stream_base);
                stream_pinned = false;
            }
            ram_free_pool_mem(stream_base, stream_alloc_bytes);
            stream_base        = nullptr;
            stream_alloc_bytes = 0;
            stream_slot_bytes  = 0;
            stream_n_slots     = 0;
        }
    }

    bool ensure_stream_scratch_locked(size_t need_slots, size_t max_slot_bytes) {
        if (need_slots == 0 || max_slot_bytes == 0) {
            return true;
        }
        if (stream_base && need_slots <= stream_n_slots && max_slot_bytes <= stream_slot_bytes) {
            return true;
        }
        release_stream_scratch();
        const size_t cap_slots = std::max<size_t>(need_slots, 64);
        const size_t sb = align_up(max_slot_bytes, ram_tier_slot_align);
        const size_t bytes = align_up(cap_slots * sb, ram_tier_align);
        void * m = ram_alloc_pool_mem(bytes);
        if (m == nullptr) {
            return false;
        }
        stream_base        = (char *) m;
        stream_alloc_bytes = bytes;
        stream_slot_bytes  = sb;
        stream_n_slots     = cap_slots;
        stream_pinned      = false;
        if (st.pinned && cuda_pin && cuda_unpin) {
            stream_pinned = cuda_pin(stream_base, stream_alloc_bytes);
        }
        return true;
    }

    void release_pools() {
        release_stream_scratch();
        for (auto & p : pools) {
            if (p.base) {
                if (p.pinned && cuda_unpin) {
                    cuda_unpin(p.base);
                    p.pinned = false;
                }
                ram_free_pool_mem(p.base, p.alloc_bytes);
                p.base = nullptr;
                p.alloc_bytes = 0;
            }
            p.slots.clear();
            p.n_slots = 0;
            p.used_slots = 0;
        }
        pools.clear();
        st.allocated = 0;
        st.resident = 0;
        st.total_slots = 0;
        st.used_slots = 0;
        st.n_pools = 0;
        st.pinned = false;
    }

    // Region holding [p, p + len), or nullptr. Caller holds mtx.
    const ram_region * find_locked(const void * p, size_t len) const {
        if (p == nullptr || by_host.empty()) {
            return nullptr;
        }
        const uintptr_t a = (uintptr_t) p;
        if (len > UINTPTR_MAX - a) {
            return nullptr;
        }
        auto it = by_host.upper_bound(a);
        if (it == by_host.begin()) {
            return nullptr;
        }
        --it;
        const ram_region & r = regions[it->second];
        if (!r.live || a < (uintptr_t) r.host || a + len > (uintptr_t) r.host + r.nbytes) {
            return nullptr;
        }
        return &r;
    }

    // [VTIER] an entry left its slot: count it (LLAMA_MOE_VTIER_DEMOTE_EVICTS) and trace it. A CLOCK victim (held
    // layers, decode fallback) counts 2, an admission victim 1: that is how LLAMA_MOE_VTIER_DEMOTE_EVICTS=2 was measured
    // and deployed; LLAMA_MOE_VTIER_EVICTS_COMPAT=0 counts every eviction once. Caller holds mtx.
    void note_evict_locked(int64_t vic_id, uint8_t admit_fn) {
        static const bool compat = ram_env_long("LLAMA_MOE_VTIER_EVICTS_COMPAT", 1, 0, 1) == 1;
        if ((size_t) vic_id < evict_n.size()) {
            const int add = (compat && !admit_fn) ? 2 : 1;
            evict_n[(size_t) vic_id] = (uint8_t) std::min(255, evict_n[(size_t) vic_id] + add);
        }
        trace_locked('E', tr_site, vic_id, 0, regions[entries[(size_t) vic_id].region].stride, 0, admit_fn);
    }

    // 2-bit CLOCK victim selection within pool `p`. Never evicts loading, pinned, or current-epoch slots.
    // Returns slot index >= 0, or -1 if every slot in `p` is currently protected. Caller holds mtx.
    int32_t find_victim_locked(ram_pool & p) {
        last_evicted = -1;
        if (p.n_slots == 0 || p.base == nullptr) {
            return -1;
        }
        if (p.next_free < p.n_slots) {
            const int32_t s = (int32_t) p.next_free++;
            p.used_slots++;
            st.used_slots++;
            st.resident += p.slot_bytes;
            return s;
        }
        const size_t max_steps = p.n_slots * 4;
        for (size_t step = 0; step < max_steps; ++step) {
            const size_t s = p.clock_hand;
            p.clock_hand = (s + 1 < p.n_slots) ? (s + 1) : 0;
            ram_slot & sl = p.slots[s];
            if (sl.loading || sl.pins > 0 || sl.epoch >= cur_epoch) {
                continue;
            }
            if (sl.entry_id < 0) {
                // Slot freed by remove()
                p.used_slots++;
                st.used_slots++;
                st.resident += p.slot_bytes;
                return (int32_t) s;
            }
            if (sl.ref_bits > 0) {
                sl.ref_bits--;
                continue;
            }
            // Evict victim
            const int64_t vic_id = sl.entry_id;
            const uint32_t vic_r = entries[(size_t) vic_id].region;
            if (vic_r < regions.size() && regions[vic_r].used_slots > 0) {
                regions[vic_r].used_slots--;
            }
            entries[(size_t) vic_id].slot = -1;
            sl.entry_id = -1;
            st.evictions++;
            st.residency_gen++; // [CACHE-PRIOR] any residency change (admit, load done, evict)
            last_evicted = vic_id;
            note_evict_locked(vic_id, 0);
            return (int32_t) s;
        }
        return -1;
    }

    // [B1] admission victim: a never-used slot, else the lowest-scored of up to `scan` unprotected slots from the
    // CLOCK hand (loading / pinned / current-epoch slots are skipped, ref bits untouched) when it scores below
    // `s_new`; -1 = rejected. Caller holds mtx.
    int32_t find_admit_victim_locked(ram_pool & p, float s_new, size_t scan) {
        last_evicted = -1;
        if (p.n_slots == 0 || p.base == nullptr) {
            return -1;
        }
        if (p.next_free < p.n_slots) {
            const int32_t s = (int32_t) p.next_free++;
            p.used_slots++;
            st.used_slots++;
            st.resident += p.slot_bytes;
            return s;
        }
        int64_t best = -1;
        float best_score = 0.0f;
        size_t seen = 0;
        size_t s = p.clock_hand;
        for (size_t step = 0; step < p.n_slots && seen < std::max<size_t>(scan, 1); ++step, s = (s + 1 < p.n_slots) ? s + 1 : 0) {
            ram_slot & sl = p.slots[s];
            if (sl.loading || sl.pins > 0 || sl.epoch >= cur_epoch) {
                continue;
            }
            if (sl.entry_id < 0) {
                best = (int64_t) s; // freed by remove()
                best_score = -1.0f;
                break;
            }
            const ram_region & vr = regions[entries[(size_t) sl.entry_id].region];
            if (vr.layer >= admit_floor || keep[(size_t) sl.entry_id]) {
                continue;
            }
            seen++;
            const float sc = score[(size_t) sl.entry_id];
            if (best < 0 || sc < best_score) {
                best = (int64_t) s;
                best_score = sc;
            }
        }
        p.clock_hand = s;
        if (best < 0 || !(best_score < s_new)) {
            return -1;
        }
        ram_slot & sl = p.slots[(size_t) best];
        if (sl.entry_id < 0) {
            p.used_slots++;
            st.used_slots++;
            st.resident += p.slot_bytes;
            return (int32_t) best;
        }
        const int64_t vic_id = sl.entry_id;
        const uint32_t vic_r = entries[(size_t) vic_id].region;
        if (vic_r < regions.size() && regions[vic_r].used_slots > 0) {
            regions[vic_r].used_slots--;
        }
        entries[(size_t) vic_id].slot = -1;
        sl.entry_id = -1;
        st.evictions++;
        last_evicted = vic_id;
        note_evict_locked(vic_id, 1);
        return (int32_t) best;
    }

    struct load_job {
        int64_t entry_id;
        size_t  pool_idx;
        int32_t slot;
        int64_t victim = -1; // [VTIER] entry evicted from the slot: demoted before the slot is loaded
    };

    void execute_loads(const std::vector<load_job> & load, bool count_prefill) {
        if (load.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lp(mtx_pool);
        const uint8_t site = count_prefill ? 2 : 1; // [VTIER] trace
        std::atomic<uint64_t> nread{0}, nfail{0};
        std::vector<std::function<void()>> jobs;
        jobs.reserve(load.size() * 2);
        // [VTIER] LLAMA_MOE_VTIER_DEMOTE_OVERLAP=1: the demotions run as jobs of their own, queued before the loads, and a
        // load from the drive writes its slot only once that slot's demotion is done, so the copy out overlaps the read
        static const bool overlap = ram_env_long("LLAMA_MOE_VTIER_DEMOTE_OVERLAP", 0, 0, 1) == 1;
        std::unique_ptr<std::atomic<bool>[]> demoted;
        std::mutex mtx_dem;
        std::condition_variable cv_dem;
        if (vt && overlap) {
            demoted.reset(new std::atomic<bool>[load.size()]);
            for (size_t i = 0; i < load.size(); ++i) {
                demoted[i] = load[i].victim < 0;
                if (load[i].victim >= 0) {
                    const ram_region * r = &regions[entries[(size_t) load[i].entry_id].region];
                    char * dst = pools[load[i].pool_idx].slot_ptr(load[i].slot);
                    (void) r;
                    const int64_t vic = load[i].victim;
                    std::atomic<bool> * flag = &demoted[i];
                    jobs.emplace_back([this, vic, dst, flag, site, &mtx_dem, &cv_dem] {
                        vt_demote(vic, dst, site);
                        std::lock_guard<std::mutex> lk(mtx_dem);
                        flag->store(true);
                        cv_dem.notify_all();
                    });
                }
            }
        }
        for (size_t li = 0; li < load.size(); ++li) {
            const load_job & lj = load[li];
            const ram_region * r = &regions[entries[(size_t) lj.entry_id].region];
            const int64_t e = lj.entry_id - r->first;
            char * dst = pools[lj.pool_idx].slot_ptr(lj.slot);
            const int64_t vic = lj.victim;
            std::atomic<bool> * flag = demoted ? &demoted[li] : nullptr;
            jobs.emplace_back([this, r, e, dst, vic, flag, site, &mtx_dem, &cv_dem, &nread, &nfail] {
                uint64_t nr = 0;
                if (flag) {
                    const std::function<void()> wait = [&] {
                        std::unique_lock<std::mutex> lk(mtx_dem);
                        cv_dem.wait(lk, [&] { return flag->load(); });
                    };
                    bool ok = false;
                    const auto t0 = std::chrono::steady_clock::now();
                    note_miss(r->first + e);
                    if (vt->contains((uint64_t) (r->first + e))) {
                        wait();
                        ok = vt->get((uint64_t) (r->first + e), 0, r->stride, dst, !vtp().keep);
                    }
                    if (ok) {
                        trace_free('L', site, r->first + e, 0, r->stride, us_since(t0), 3);
                    } else if (!read_region_into(*r, (size_t) e * r->stride, r->stride, dst, nr, &wait)) {
                        wait();
                        memcpy(dst, r->host + (size_t) e * r->stride, r->stride);
                        nfail++;
                        trace_free('L', site, r->first + e, 0, r->stride, us_since(t0), 5);
                    } else {
                        trace_free('L', site, r->first + e, 0, r->stride, us_since(t0), 1);
                    }
                    nread += nr;
                    return;
                }
                vt_demote(vic, dst, site);
                if (!load_expert(*r, e, dst, nr, true, site)) {
                    memcpy(dst, r->host + (size_t) e * r->stride, r->stride);
                    nfail++;
                }
                nread += nr;
            });
        }
        const auto t0 = std::chrono::steady_clock::now();
        reader.run(jobs);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (const load_job & lj : load) {
                entries[(size_t) lj.entry_id].loading = false;
                pools[lj.pool_idx].slots[(size_t) lj.slot].loading = false;
                st.residency_gen++; // [CACHE-PRIOR] any residency change (admit, load done, evict)
            }
            st.bytes_read += nread.load();
            st.fallbacks  += nfail.load();
            st.read_s     += dt;
            if (count_prefill) {
                st.prefilled += load.size();
            }
        }
        cv_loaded.notify_all();
    }

    // Ensure every entry id in `want` is resident (unless its pool is saturated by protected slots).
    // Returns number of bypasses incurred in this call.
    size_t ensure_ids(const std::vector<int64_t> & want) {
        std::vector<load_job> load;
        std::vector<int64_t> wait;
        size_t bypassed = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!is_finalized) {
                return want.size();
            }
            tr_site = 1;
            for (int64_t id : want) {
                if (id < 0 || (size_t) id >= entries.size()) {
                    continue;
                }
                ram_entry & en = entries[(size_t) id];
                const ram_region & r = regions[en.region];
                if (!r.live) {
                    continue;
                }
                ram_pool & p = pools[r.pool_idx];
                score[(size_t) id] += 1.0f; // a decode touch (admission scores)
                if (en.slot >= 0 && !en.loading) {
                    ram_slot & sl = p.slots[(size_t) en.slot];
                    sl.epoch = cur_epoch;
                    if (sl.ref_bits < 3) {
                        sl.ref_bits++;
                    }
                    st.hits++;
                    trace_locked('H', 1, id, 0, r.stride);
                } else if (en.loading) {
                    if (en.slot >= 0) {
                        p.slots[(size_t) en.slot].epoch = cur_epoch;
                    }
                    wait.push_back(id);
                } else {
                    const int32_t s = find_victim_locked(p);
                    if (s < 0) {
                        st.bypasses++;
                        bypassed++;
                        continue;
                    }
                    ram_slot & sl = p.slots[(size_t) s];
                    sl.entry_id = id;
                    sl.epoch    = cur_epoch;
                    sl.ref_bits = 1;
                    sl.loading  = true;
                    en.slot     = s;
                    en.loading  = true;
                    regions[en.region].used_slots++;
                    st.misses++;
                    st.residency_gen++; // [CACHE-PRIOR] any residency change (admit, load done, evict)
                    load.push_back({ id, r.pool_idx, s, last_evicted });
                }
            }
        }
        execute_loads(load, false);
        if (!wait.empty()) {
            std::unique_lock<std::mutex> lk(mtx);
            for (int64_t id : wait) {
                cv_loaded.wait(lk, [&] { return !entries[(size_t) id].loading; });
            }
        }
        return bypassed;
    }

    static void ids_of(const ram_region & r, const void * p, size_t len, std::vector<int64_t> & out) {
        if (len == 0) {
            return;
        }
        const size_t o = (size_t) ((const char *) p - r.host);
        const int64_t e0 = (int64_t) (o / r.stride);
        const int64_t e1 = (int64_t) ((o + len - 1) / r.stride);
        for (int64_t e = e0; e <= e1; ++e) {
            out.push_back(r.first + e);
        }
    }
};

llama_moe_ram_tier::llama_moe_ram_tier(size_t budget_bytes, int n_threads)
    : pimpl(std::make_unique<impl>(budget_bytes, n_threads)) {}

llama_moe_ram_tier::~llama_moe_ram_tier() = default;

bool llama_moe_ram_tier::add(const void * host, int fd, size_t file_offset, size_t stride,
                             int64_t n_expert, int32_t layer, const void * owner, const char * mirror_path) {
    if (host == nullptr || fd < 0 || stride == 0 || n_expert <= 0) {
        return false;
    }
    if ((size_t) n_expert > SIZE_MAX / stride) {
        return false;
    }

    const std::string mkey = (mirror_path != nullptr && *mirror_path != '\0') ? std::string(mirror_path) : std::string();
    ram_file_handle cached_primary    = ram_invalid_handle;
    bool            need_open_primary = true;
    bool            need_open_mirror  = !mkey.empty();
    {
        std::lock_guard<std::mutex> lk(pimpl->mtx);
        if (pimpl->is_finalized) {
            return false; // all tensors must be registered before finalize()
        }
        if (pimpl->find_locked(host, 1) != nullptr) {
            return false;
        }
        auto pit = pimpl->primary_handles.find(fd);
        if (pit != pimpl->primary_handles.end() && ram_handle_valid(pit->second.handle)) {
            cached_primary    = pit->second.handle;
            need_open_primary = false;
        }
        if (need_open_mirror) {
            auto mit = pimpl->mirror_handles.find(mkey);
            if (mit != pimpl->mirror_handles.end() && ram_handle_valid(mit->second.handle)) {
                need_open_mirror = false;
            }
        }
    }

    ram_file_handle new_primary = ram_invalid_handle;
    bool            new_primary_direct = false;
    if (need_open_primary) {
        new_primary = ram_open_primary(fd, file_offset, new_primary_direct);
        if (!ram_handle_valid(new_primary)) {
            return false;
        }
    }
    ram_file_handle new_mirror = ram_invalid_handle;
    bool            new_mirror_direct = false;
    if (need_open_mirror) {
        const ram_file_handle ref_pri = need_open_primary ? new_primary : cached_primary;
        new_mirror = ram_open_mirror(ref_pri, mkey.c_str(), file_offset, new_mirror_direct);
    }

    std::lock_guard<std::mutex> lk(pimpl->mtx);
    auto & P = *pimpl;
    if (P.is_finalized || P.find_locked(host, 1) != nullptr) {
        ram_close_handle(new_primary);
        ram_close_handle(new_mirror);
        return false;
    }

    // Bind or deduplicate primary handle for this shard fd.
    auto pit = P.primary_handles.find(fd);
    if (pit == P.primary_handles.end()) {
        if (!ram_handle_valid(new_primary)) {
            ram_close_handle(new_mirror);
            return false;
        }
        pit = P.primary_handles.emplace(fd, impl::shared_handle{ new_primary, new_primary_direct, 0 }).first;
        new_primary = ram_invalid_handle; // ownership transferred
    } else {
        ram_close_handle(new_primary); // another caller opened it concurrently
    }
    pit->second.refs++;
    const ram_file_handle use_primary        = pit->second.handle;
    const bool            use_primary_direct = pit->second.direct;

    // Bind or deduplicate mirror handle for this mirror shard path.
    ram_file_handle use_mirror        = ram_invalid_handle;
    bool            use_mirror_direct = false;
    std::string     use_mirror_key;
    if (!mkey.empty()) {
        auto mit = P.mirror_handles.find(mkey);
        if (mit == P.mirror_handles.end()) {
            if (ram_handle_valid(new_mirror)) {
                mit = P.mirror_handles.emplace(mkey, impl::shared_handle{ new_mirror, new_mirror_direct, 0 }).first;
                new_mirror = ram_invalid_handle; // ownership transferred
            }
        } else {
            ram_close_handle(new_mirror);
        }
        if (mit != P.mirror_handles.end() && ram_handle_valid(mit->second.handle)) {
            mit->second.refs++;
            use_mirror        = mit->second.handle;
            use_mirror_direct = mit->second.direct;
            use_mirror_key    = mkey;
        }
    } else {
        ram_close_handle(new_mirror);
    }

    ram_region r;
    r.host            = (const char *) host;
    r.stride          = stride;
    r.n_expert        = n_expert;
    r.nbytes          = stride * (size_t) n_expert;
    r.file_offset     = file_offset;
    r.handle          = use_primary;
    r.direct          = use_primary_direct;
    r.mirror_handle   = use_mirror;
    r.mirror_direct   = use_mirror_direct;
    r.primary_fd_key  = fd;
    r.mirror_path_key = std::move(use_mirror_key);
    r.layer           = layer;
    r.owner           = owner;
    r.first           = (int64_t) P.entries.size();

    const size_t ridx = P.regions.size();
    P.entries.resize(P.entries.size() + (size_t) n_expert);
    P.score.resize(P.entries.size(), 0.0f);
    P.keep.resize(P.entries.size(), 0);
    for (int64_t e = 0; e < n_expert; ++e) {
        P.entries[(size_t) (r.first + e)].region = (uint32_t) ridx;
    }
    P.by_host[(uintptr_t) host] = ridx;
    if (layer >= 0) {
        P.by_layer[layer].push_back(ridx);
    }
    P.regions.push_back(std::move(r));
    P.st.direct_files += use_primary_direct ? 1 : 0;
    P.st.mirror_files += ram_handle_valid(use_mirror) ? 1 : 0;
    return true;
}

bool llama_moe_ram_tier::finalize(bool try_pin) {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    auto & P = *pimpl;
    if (P.is_finalized) {
        return true;
    }
    if (P.regions.empty() || P.budget == 0) {
        return false;
    }

    // Group regions by aligned slot byte size (size classes).
    struct class_info {
        size_t slot_bytes  = 0;
        size_t max_slots   = 0;
        size_t host_bytes  = 0;
        size_t n_slots     = 0;
        std::vector<size_t> regions;
    };
    std::map<size_t, size_t> by_size;
    std::vector<class_info> classes;
    size_t total_host_bytes = 0;

    for (size_t i = 0; i < P.regions.size(); ++i) {
        const ram_region & r = P.regions[i];
        if (!r.live) {
            continue;
        }
        const size_t sb = align_up(r.stride, ram_tier_slot_align);
        auto it = by_size.find(sb);
        size_t ci = 0;
        if (it == by_size.end()) {
            ci = classes.size();
            by_size[sb] = ci;
            classes.push_back({ sb, 0, 0, 0, {} });
        } else {
            ci = it->second;
        }
        classes[ci].max_slots  += (size_t) r.n_expert;
        classes[ci].host_bytes += r.nbytes;
        classes[ci].regions.push_back(i);
        total_host_bytes += r.nbytes;
    }
    if (classes.empty() || total_host_bytes == 0) {
        return false;
    }

    auto alloc_for_slots = [](size_t n_slots, size_t slot_bytes) -> size_t {
        return n_slots == 0 ? 0 : align_up(n_slots * slot_bytes, ram_tier_align);
    };

    // Proportional budget split with strict page-rounded ceiling: sum(alloc_bytes) <= P.budget.
    size_t used_bytes = 0;
    for (auto & c : classes) {
        const double share = (double) c.host_bytes / (double) total_host_bytes;
        const size_t target = (size_t) ((double) P.budget * share);
        size_t ns = std::min(c.max_slots, target / c.slot_bytes);
        while (ns > 0 && alloc_for_slots(ns, c.slot_bytes) > P.budget - used_bytes) {
            ns--;
        }
        c.n_slots = ns;
        used_bytes += alloc_for_slots(ns, c.slot_bytes);
    }

    // Pass 2a: give at least 1 slot to any empty size class if remaining budget permits.
    for (auto & c : classes) {
        if (c.n_slots == 0 && c.max_slots > 0) {
            const size_t cost = alloc_for_slots(1, c.slot_bytes);
            if (cost <= P.budget - used_bytes) {
                c.n_slots = 1;
                used_bytes += cost;
            }
        }
    }

    // Pass 2b: distribute rounding slack to the least-filled class without ever exceeding P.budget.
    for (;;) {
        size_t best = SIZE_MAX;
        double best_ratio = 2.0;
        size_t best_delta = 0;
        for (size_t i = 0; i < classes.size(); ++i) {
            const auto & c = classes[i];
            if (c.n_slots >= c.max_slots) {
                continue;
            }
            const size_t cur_a = alloc_for_slots(c.n_slots, c.slot_bytes);
            const size_t nxt_a = alloc_for_slots(c.n_slots + 1, c.slot_bytes);
            const size_t delta = nxt_a - cur_a;
            if (delta > P.budget - used_bytes) {
                continue;
            }
            const double ratio = (double) c.n_slots / (double) c.max_slots;
            if (ratio < best_ratio) {
                best_ratio = ratio;
                best = i;
                best_delta = delta;
            }
        }
        if (best == SIZE_MAX) {
            break;
        }
        classes[best].n_slots++;
        used_bytes += best_delta;
    }

    // Allocate bounded pools.
    P.pools.resize(classes.size());
    size_t total_slots = 0;
    size_t total_alloc = 0;
    for (size_t ci = 0; ci < classes.size(); ++ci) {
        const auto & c = classes[ci];
        ram_pool & pool = P.pools[ci];
        pool.slot_bytes  = c.slot_bytes;
        pool.n_slots     = c.n_slots;
        pool.alloc_bytes = alloc_for_slots(c.n_slots, c.slot_bytes);
        if (pool.n_slots > 0) {
            void * m = ram_alloc_pool_mem(pool.alloc_bytes);
            if (m == nullptr) {
                P.release_pools();
                return false;
            }
            pool.base = (char *) m;
            pool.slots.resize(pool.n_slots);
            total_slots += pool.n_slots;
            total_alloc += pool.alloc_bytes;
        }
        for (size_t ridx : c.regions) {
            P.regions[ridx].pool_idx = ci;
        }
    }
    if (total_slots == 0) {
        P.release_pools();
        return false;
    }

    // Optional one-time CUDA host-pinning of the bounded pools (falls back cleanly to unpinned RAM).
    bool all_pinned = false;
    if (try_pin && ram_env_long("LLAMA_MOE_RAM_PIN", 1, 0, 1) == 1) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        P.cuda_pin   = reg ? (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin") : nullptr;
        P.cuda_unpin = reg ? (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin") : nullptr;
        if (P.cuda_pin && P.cuda_unpin) {
            all_pinned = true;
            for (auto & pool : P.pools) {
                if (pool.base && pool.alloc_bytes > 0) {
                    if (P.cuda_pin(pool.base, pool.alloc_bytes)) {
                        pool.pinned = true;
                    } else {
                        all_pinned = false;
                        break;
                    }
                }
            }
            if (!all_pinned) {
                // Roll back partial pins so state stays clean and consistent.
                for (auto & pool : P.pools) {
                    if (pool.pinned) {
                        P.cuda_unpin(pool.base);
                        pool.pinned = false;
                    }
                }
            }
        }
    }

    P.st.allocated   = total_alloc;
    P.st.total_slots = total_slots;
    P.st.n_pools     = P.pools.size();
    P.st.pinned      = all_pinned;
    P.is_finalized   = true;
    if (!P.vt && getenv("LLAMA_MOE_VTIER") != nullptr) {
        // [VTIER] one store class per pool, sized in proportion to the pool
        std::vector<size_t> slot_bytes, weight;
        for (const auto & pool : P.pools) {
            slot_bytes.push_back(pool.slot_bytes);
            weight.push_back(pool.alloc_bytes);
        }
        P.vt = llama_moe_vtier::from_env(slot_bytes, weight);
        if (P.vt) {
            P.evict_n.assign(P.entries.size(), 0);
            if (impl::vtp().freq) {
                P.missc.reset(new std::atomic<uint16_t>[P.entries.size()]);
                for (size_t i = 0; i < P.entries.size(); ++i) {
                    P.missc[i].store(0, std::memory_order_relaxed);
                }
            }
            const impl::vt_policy & vp = impl::vtp();
            fprintf(stderr, "%s: [VTIER] policy: demote from eviction %ld%s%s%s%s, sites 0x%02x\n", __func__, vp.min_ev,
                    vp.min_sc > 0.0f ? ", score filter" : "", vp.fill ? ", every victim while the store has room" : "",
                    vp.freq ? ", only victims missed more often than the store's LRU" : "",
                    vp.keep ? ", inclusive (hits stay)" : "", (unsigned) vp.sites);
        }
    }
    if (!P.tr) {
        if (const char * path = getenv("LLAMA_MOE_VTIER_TRACE"); path && *path) {
            auto t = std::make_unique<impl::tracer>();
            t->f = fopen(path, "wb");
            if (t->f) {
                P.tr = std::move(t);
                P.evict_n.assign(P.entries.size(), 0);
                for (const auto & r : P.regions) {
                    if (r.live) {
                        P.tr->add('M', (uint8_t) r.pool_idx, (uint32_t) r.first, (uint32_t) r.n_expert, (uint32_t) r.stride,
                                  (uint32_t) r.layer, 0.0f, 0, 0);
                    }
                }
                fprintf(stderr, "%s: [VTIER] tracing the tier's events to %s\n", __func__, path);
            } else {
                fprintf(stderr, "%s: [VTIER] LLAMA_MOE_VTIER_TRACE: cannot open %s\n", __func__, path);
            }
        }
    }
    return true;
}

size_t llama_moe_ram_tier::prefill_ranked(const std::vector<std::pair<int32_t, int32_t>> & ranked) {
    auto & P = *pimpl;
    std::vector<impl::load_job> load;
    {
        std::lock_guard<std::mutex> lk(P.mtx);
        if (!P.is_finalized || ranked.empty()) {
            return 0;
        }
        for (const auto & [layer, e] : ranked) {
            auto it = P.by_layer.find(layer);
            if (it == P.by_layer.end() || e < 0) {
                continue;
            }
            // Check whether every tensor of this (layer, expert) has a free slot available (never evict).
            bool all_fit = true;
            std::map<size_t, size_t> need_per_pool;
            std::vector<std::pair<int64_t, size_t>> cand;
            for (size_t ridx : it->second) {
                const ram_region & r = P.regions[ridx];
                if (!r.live || e >= r.n_expert) {
                    continue;
                }
                const int64_t id = r.first + e;
                const ram_entry & en = P.entries[(size_t) id];
                if (en.slot >= 0 || en.loading) {
                    continue; // already resident
                }
                need_per_pool[r.pool_idx]++;
                cand.emplace_back(id, r.pool_idx);
            }
            if (cand.empty()) {
                continue;
            }
            for (const auto & [pi, need] : need_per_pool) {
                const ram_pool & p = P.pools[pi];
                if (p.next_free + need > p.n_slots) {
                    all_fit = false;
                    break;
                }
            }
            if (!all_fit) {
                continue;
            }
            for (const auto & [id, pi] : cand) {
                ram_pool & p = P.pools[pi];
                const int32_t s = (int32_t) p.next_free++;
                p.used_slots++;
                P.st.used_slots++;
                P.st.resident += p.slot_bytes;
                ram_slot & sl = p.slots[(size_t) s];
                sl.entry_id = id;
                sl.epoch    = 1; // evictable after initial warm if colder than active working set
                sl.ref_bits = 2; // warm priority
                sl.loading  = true;
                P.entries[(size_t) id].slot    = s;
                P.entries[(size_t) id].loading = true;
                P.st.residency_gen++; // [CACHE-PRIOR] any residency change (admit, load done, evict)
                P.regions[P.entries[(size_t) id].region].used_slots++;
                load.push_back({ id, pi, s });
            }
        }
    }
    P.execute_loads(load, true);
    return load.size();
}

void llama_moe_ram_tier::remove(const void * owner) {
    std::lock_guard<std::mutex> lp(pimpl->mtx_pool);
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    auto & P = *pimpl;
    for (size_t i = 0; i < P.regions.size(); ++i) {
        ram_region & r = P.regions[i];
        if (!r.live || r.owner != owner) {
            continue;
        }
        if (r.pool_idx < P.pools.size()) {
            ram_pool & p = P.pools[r.pool_idx];
            for (int64_t e = 0; e < r.n_expert; ++e) {
                const int64_t id = r.first + e;
                const int32_t s = P.entries[(size_t) id].slot;
                if (s >= 0 && (size_t) s < p.slots.size()) {
                    p.slots[(size_t) s].entry_id = -1;
                    p.slots[(size_t) s].epoch    = 0;
                    p.slots[(size_t) s].ref_bits = 0;
                    p.slots[(size_t) s].loading  = false;
                    p.used_slots--;
                    P.st.used_slots--;
                    P.st.resident -= p.slot_bytes;
                }
                P.entries[(size_t) id].slot    = -1;
                P.entries[(size_t) id].loading = false;
                P.st.residency_gen++; // [CACHE-PRIOR] any residency change (admit, load done, evict)
            }
        }
        r.used_slots = 0;
        P.by_host.erase((uintptr_t) r.host);
        P.release_region_locked(r);
    }
    if (P.vt) {
        P.vt->clear(); // its keys are entry ids of the regions just removed
    }
    if (P.by_host.empty()) {
        P.by_layer.clear();
        P.release_pools();
        P.is_finalized = false;
    }
}

bool llama_moe_ram_tier::empty() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->by_host.empty();
}

bool llama_moe_ram_tier::finalized() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->is_finalized;
}

bool llama_moe_ram_tier::contains(const void * host, size_t len) const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->find_locked(host, std::max<size_t>(len, 1)) != nullptr;
}

bool llama_moe_ram_tier::is_pinned() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->st.pinned;
}

bool llama_moe_ram_tier::prefill_bypass_enabled() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->prefill_bypass;
}

size_t llama_moe_ram_tier::min_pool_slots() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    if (pimpl->pools.empty()) {
        return 0;
    }
    size_t m = SIZE_MAX;
    for (const auto & p : pimpl->pools) {
        m = std::min(m, p.n_slots);
    }
    return m == SIZE_MAX ? 0 : m;
}

size_t llama_moe_ram_tier::total_pool_slots() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->st.total_slots;
}

size_t llama_moe_ram_tier::region_count() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->by_host.size();
}

std::vector<std::pair<void *, size_t>> llama_moe_ram_tier::pin_ranges() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    std::vector<std::pair<void *, size_t>> out;
    out.reserve(pimpl->pools.size());
    for (const auto & p : pimpl->pools) {
        if (p.base && p.alloc_bytes > 0) {
            out.emplace_back(p.base, p.alloc_bytes);
        }
    }
    return out;
}

void llama_moe_ram_tier::epoch() {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    pimpl->cur_epoch++;
    if (pimpl->tr) {
        pimpl->tr->add('T', 0, 0, 0, 0, 0, 0.0f, 0, 0);
        pimpl->tr->maybe_flush();
    }
}

void llama_moe_ram_tier::ensure_many(const std::vector<std::pair<const void *, size_t>> & ranges) {
    std::vector<int64_t> ids;
    {
        std::lock_guard<std::mutex> lk(pimpl->mtx);
        if (!pimpl->is_finalized) {
            return;
        }
        ids.reserve(ranges.size());
        for (const auto & [p, len] : ranges) {
            if (const ram_region * r = pimpl->find_locked(p, std::max<size_t>(len, 1))) {
                impl::ids_of(*r, p, len, ids);
            }
        }
    }
    if (ids.empty()) {
        return;
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    pimpl->ensure_ids(ids);
}

std::vector<const void *> llama_moe_ram_tier::stream_batch(
        const std::vector<std::pair<const void *, size_t>> & ranges,
        const std::vector<uint8_t> * admit_hints,
        size_t max_region_cap) {
    auto & P = *pimpl;
    std::vector<const void *> out(ranges.size(), nullptr);
    if (ranges.empty()) {
        return out;
    }

    struct stream_job {
        const ram_region * r;
        int64_t            e;
        char *             dst;
        size_t             nbytes;
    };
    struct resolved_item {
        size_t             idx;
        int64_t            id;
        size_t             ridx;
        int64_t            e;
        size_t             inner_off;
        size_t             len;
        bool               want_admit;
    };

    std::vector<impl::load_job> pool_loads;
    std::vector<stream_job>     stream_loads;
    std::vector<int64_t>        wait_ids;
    std::vector<std::pair<size_t, std::pair<size_t, size_t>>> wait_out; // (out_idx, (id, inner_off))
    uint64_t                    stream_bytes = 0;

    {
        std::lock_guard<std::mutex> lk(P.mtx);
        if (!P.is_finalized) {
            return out;
        }
        size_t max_slot_bytes = 0;
        for (const auto & pool : P.pools) {
            max_slot_bytes = std::max(max_slot_bytes, pool.slot_bytes);
        }

        // First resolve hits, waits, and classify misses (admit into free slot vs stream through scratch).
        std::vector<resolved_item> stream_misses;
        stream_misses.reserve(ranges.size());
        std::unordered_map<int64_t, size_t> scratch_slot_by_id;
        std::unordered_map<int64_t, std::pair<size_t, int32_t>> newly_admitted; // id -> (pool_idx, slot)

        for (size_t i = 0; i < ranges.size(); ++i) {
            const void * host = ranges[i].first;
            const size_t len  = ranges[i].second;
            if (host == nullptr || len == 0) {
                continue;
            }
            const ram_region * r = P.find_locked(host, len);
            if (r == nullptr) {
                continue;
            }
            const size_t o = (size_t) ((const char *) host - r->host);
            const int64_t e0 = (int64_t) (o / r->stride);
            const int64_t e1 = (int64_t) ((o + len - 1) / r->stride);
            if (e0 != e1) {
                continue;
            }
            const int64_t id = r->first + e0;
            const size_t inner_off = o % r->stride;
            ram_entry & en = P.entries[(size_t) id];
            ram_pool & p   = P.pools[r->pool_idx];

            if (en.slot >= 0 && !en.loading) {
                p.slots[(size_t) en.slot].epoch = P.cur_epoch;
                out[i] = p.slot_ptr(en.slot) + inner_off;
                P.st.hits++;
                P.trace_locked('H', 3, id, inner_off, len);
                continue;
            }
            if (en.loading) {
                auto it = newly_admitted.find(id);
                if (it != newly_admitted.end()) {
                    out[i] = P.pools[it->second.first].slot_ptr(it->second.second) + inner_off;
                } else {
                    if (en.slot >= 0) {
                        p.slots[(size_t) en.slot].epoch = P.cur_epoch;
                    }
                    wait_ids.push_back(id);
                    wait_out.push_back({ i, { (size_t) id, inner_off } });
                }
                continue;
            }

            const bool want_admit = admit_hints != nullptr && i < admit_hints->size() && (*admit_hints)[i] != 0;
            const size_t ridx = en.region;
            if (want_admit && p.next_free < p.n_slots &&
                    (max_region_cap == 0 || P.regions[ridx].used_slots < max_region_cap)) {
                const int32_t s = (int32_t) p.next_free++;
                p.used_slots++;
                P.st.used_slots++;
                P.st.resident += p.slot_bytes;
                P.regions[ridx].used_slots++;
                ram_slot & sl = p.slots[(size_t) s];
                sl.entry_id = id;
                sl.epoch    = P.cur_epoch;
                sl.ref_bits = 1;
                sl.loading  = true;
                en.slot     = s;
                en.loading  = true;
                P.st.misses++;
                P.st.residency_gen++; // [CACHE-PRIOR] any residency change (admit, load done, evict)
                pool_loads.push_back({ id, r->pool_idx, s });
                newly_admitted[id] = { r->pool_idx, s };
                out[i] = p.slot_ptr(s) + inner_off;
                continue;
            }

            stream_misses.push_back({ i, id, ridx, e0, inner_off, len, false });
        }

        if (!stream_misses.empty()) {
            // Count unique stream misses so scratch buffer is sized cleanly without ever evicting pool slots.
            size_t uniq_stream = 0;
            for (const auto & m : stream_misses) {
                if (scratch_slot_by_id.emplace(m.id, uniq_stream).second) {
                    uniq_stream++;
                }
            }
            if (P.ensure_stream_scratch_locked(uniq_stream, max_slot_bytes)) {
                std::vector<uint8_t> scheduled(uniq_stream, 0);
                for (const auto & m : stream_misses) {
                    const size_t sc = scratch_slot_by_id[m.id];
                    char * dst = P.stream_base + sc * P.stream_slot_bytes;
                    out[m.idx] = dst + m.inner_off;
                    if (!scheduled[sc]) {
                        scheduled[sc] = 1;
                        const ram_region * r = &P.regions[m.ridx];
                        stream_loads.push_back({ r, m.e, dst, r->stride });
                        stream_bytes += r->stride;
                    }
                }
            }
        }
    }

    // Execute both admitted cold-boot loads and scratch-stream loads in one parallel O_DIRECT batch.
    if (!pool_loads.empty() || !stream_loads.empty()) {
        std::lock_guard<std::mutex> lp(P.mtx_pool);
        std::atomic<uint64_t> nread{0}, nfail{0};
        std::vector<std::function<void()>> jobs;
        jobs.reserve(pool_loads.size() + stream_loads.size());
        for (const auto & lj : pool_loads) {
            const ram_region * r = &P.regions[P.entries[(size_t) lj.entry_id].region];
            const int64_t e = lj.entry_id - r->first;
            char * dst = P.pools[lj.pool_idx].slot_ptr(lj.slot);
            jobs.emplace_back([&P, r, e, dst, &nread, &nfail] {
                uint64_t nr = 0;
                if (!P.load_expert(*r, e, dst, nr, true, 3)) {
                    memcpy(dst, r->host + (size_t) e * r->stride, r->stride);
                    nfail++;
                }
                nread += nr;
            });
        }
        for (const auto & sj : stream_loads) {
            jobs.emplace_back([&P, sj, &nread, &nfail] {
                uint64_t nr = 0;
                if (!P.load_expert(*sj.r, sj.e, sj.dst, nr, false, 4)) {
                    memcpy(sj.dst, sj.r->host + (size_t) sj.e * sj.r->stride, sj.r->stride);
                    nfail++;
                }
                nread += nr;
            });
        }
        const auto t0 = std::chrono::steady_clock::now();
        P.reader.run(jobs);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(P.mtx);
            for (const auto & lj : pool_loads) {
                P.entries[(size_t) lj.entry_id].loading = false;
                P.pools[lj.pool_idx].slots[(size_t) lj.slot].loading = false;
                P.st.residency_gen++; // [CACHE-PRIOR] any residency change (admit, load done, evict)
            }
            P.st.bytes_read   += nread.load();
            P.st.direct_reads += stream_bytes;
            P.st.fallbacks    += nfail.load();
            P.st.read_s       += dt;
        }
        P.cv_loaded.notify_all();
    }

    if (!wait_ids.empty()) {
        std::unique_lock<std::mutex> lk(P.mtx);
        for (int64_t id : wait_ids) {
            P.cv_loaded.wait(lk, [&] { return !P.entries[(size_t) id].loading; });
        }
        for (const auto & w : wait_out) {
            const ram_entry & en = P.entries[w.second.first];
            if (en.slot >= 0) {
                const ram_region & r = P.regions[en.region];
                out[w.first] = P.pools[r.pool_idx].slot_ptr(en.slot) + w.second.second;
            }
        }
    }
    return out;
}

const void * llama_moe_ram_tier::lookup_resident(const void * host, size_t len) const {
    if (len == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    const auto & P = *pimpl;
    if (!P.is_finalized) {
        return nullptr;
    }
    const ram_region * r = P.find_locked(host, len);
    if (r == nullptr) {
        return nullptr;
    }
    const size_t o = (size_t) ((const char *) host - r->host);
    const int64_t e0 = (int64_t) (o / r->stride);
    const int64_t e1 = (int64_t) ((o + len - 1) / r->stride);
    if (e0 != e1) {
        return nullptr; // single-expert lookup only
    }
    const ram_entry & en = P.entries[(size_t) (r->first + e0)];
    if (en.slot < 0 || en.loading) {
        return nullptr;
    }
    const ram_pool & pool = P.pools[r->pool_idx];
    return pool.slot_ptr(en.slot) + (o % r->stride);
}

const void * llama_moe_ram_tier::ensure(const void * host, size_t len) {
    if (len == 0) {
        return nullptr;
    }
    int64_t id = -1;
    size_t inner_off = 0;
    size_t pool_idx = 0;
    {
        std::lock_guard<std::mutex> lk(pimpl->mtx);
        if (!pimpl->is_finalized) {
            return nullptr;
        }
        const ram_region * r = pimpl->find_locked(host, len);
        if (r == nullptr) {
            return nullptr;
        }
        const size_t o = (size_t) ((const char *) host - r->host);
        const int64_t e0 = (int64_t) (o / r->stride);
        const int64_t e1 = (int64_t) ((o + len - 1) / r->stride);
        if (e0 != e1) {
            return nullptr;
        }
        id = r->first + e0;
        inner_off = o % r->stride;
        pool_idx = r->pool_idx;
    }

    const std::vector<int64_t> one = { id };
    for (int attempt = 0; attempt < 4; ++attempt) {
        const size_t bypassed = pimpl->ensure_ids(one);
        std::lock_guard<std::mutex> lk(pimpl->mtx);
        const ram_entry & en = pimpl->entries[(size_t) id];
        if (en.slot >= 0 && !en.loading) {
            pimpl->pools[pool_idx].slots[(size_t) en.slot].epoch = pimpl->cur_epoch;
            return pimpl->pools[pool_idx].slot_ptr(en.slot) + inner_off;
        }
        if (bypassed > 0) {
            return nullptr; // pool saturated by active pins/current epoch: caller uses read()
        }
    }
    return nullptr;
}

bool llama_moe_ram_tier::read(const void * host, size_t len, void * dst) {
    return read(host, len, dst, false, 0);
}

bool llama_moe_ram_tier::read(const void * host, size_t len, void * dst, bool admit, size_t scan) {
    auto & P = *pimpl;
    struct seg {
        size_t       o;
        size_t       n;
        const char * ram_ptr; // non-null if served from pinned RAM pool slot
    };
    std::vector<seg> segs;
    std::vector<std::pair<size_t, int32_t>> pinned;
    const ram_region * r = nullptr;
    {
        std::lock_guard<std::mutex> lk(P.mtx);
        r = P.find_locked(host, std::max<size_t>(len, 1));
        if (r == nullptr) {
            return false;
        }
        if (len == 0) {
            return true;
        }
        const size_t o0 = (size_t) ((const char *) host - r->host);
        for (size_t o = o0; o < o0 + len;) {
            const int64_t e = (int64_t) (o / r->stride);
            const size_t end = std::min(o0 + len, (size_t) (e + 1) * r->stride);
            const ram_entry & en = P.entries[(size_t) (r->first + e)];
            const char * ram_ptr = nullptr;
            if (P.is_finalized && en.slot >= 0 && !en.loading) {
                ram_pool & pool = P.pools[r->pool_idx];
                ram_slot & sl = pool.slots[(size_t) en.slot];
                sl.pins++;
                if (sl.ref_bits < 3) {
                    sl.ref_bits++;
                }
                pinned.emplace_back(r->pool_idx, en.slot);
                ram_ptr = pool.slot_ptr(en.slot) + (o % r->stride);
                P.st.hits++;
                P.trace_locked('H', 6, r->first + e, o % r->stride, end - o);
            }
            if (ram_ptr == nullptr && !segs.empty() && segs.back().ram_ptr == nullptr &&
                    segs.back().o + segs.back().n == o) {
                segs.back().n += end - o;
            } else {
                segs.push_back({ o, end - o, ram_ptr });
            }
            o = end;
        }
    }

    const size_t o0 = (size_t) ((const char *) host - r->host);
    uint64_t nread = 0, ndirect = 0, nfail = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const seg & s : segs) {
        char * out = (char *) dst + (s.o - o0);
        if (s.ram_ptr != nullptr) {
            memcpy(out, s.ram_ptr, s.n);
            continue;
        }
        uint64_t nr = 0, from_vt = 0;
        if (P.read_run(*r, s.o, s.n, out, nr, from_vt)) {
            nread   += nr;
            ndirect += s.n - from_vt; // [VTIER] bytes the store served are not streamed from the drive
        } else {
            memcpy(out, r->host + s.o, s.n);
            nread += nr;
            nfail++;
        }
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (admit && P.is_finalized) {
        // [B1] frequency admission: each whole expert of a storage segment, from the bytes now in dst
        std::vector<std::pair<int64_t, int32_t>> adm; // (expert index in region, slot)
        std::vector<int64_t> adm_vic;                 // [VTIER] the entry each admission evicted (-1: none)
        {
            std::lock_guard<std::mutex> lk(P.mtx);
            ram_pool & pool = P.pools[r->pool_idx];
            const auto est_it = P.admit_est.find(r->layer);
            const std::vector<float> * est = est_it != P.admit_est.end() ? &est_it->second : nullptr;
            for (const seg & s : segs) {
                if (s.ram_ptr != nullptr) {
                    continue;
                }
                for (int64_t e = (int64_t) ((s.o + r->stride - 1) / r->stride); (size_t) (e + 1) * r->stride <= s.o + s.n; ++e) {
                    const int64_t id = r->first + e;
                    ram_entry & en = P.entries[(size_t) id];
                    if (en.slot >= 0 || en.loading) {
                        continue;
                    }
                    const float s_new = P.score[(size_t) id] + (est && (size_t) e < est->size() ? (*est)[(size_t) e] : 0.0f);
                    P.tr_site = 7;
                    const int32_t sidx = P.find_admit_victim_locked(pool, s_new, scan);
                    if (sidx < 0) {
                        P.st.admit_rejected++;
                        continue;
                    }
                    ram_slot & sl = pool.slots[(size_t) sidx];
                    sl.entry_id = id;
                    sl.epoch    = 0;
                    sl.ref_bits = 1;
                    sl.loading  = true;
                    en.slot     = sidx;
                    en.loading  = true;
                    P.regions[en.region].used_slots++;
                    adm.emplace_back(e, sidx);
                    adm_vic.push_back(P.last_evicted);
                    P.trace_locked('A', 7, id, 0, r->stride);
                }
            }
        }
        for (size_t ai = 0; ai < adm.size(); ++ai) {
            const auto & [e, sidx] = adm[ai];
            P.vt_demote(adm_vic[ai], P.pools[r->pool_idx].slot_ptr(sidx), 7);
            memcpy(P.pools[r->pool_idx].slot_ptr(sidx), (const char *) dst + ((size_t) e * r->stride - o0), r->stride);
            if (P.vt && !impl::vtp().keep) {
                P.vt->erase((uint64_t) (r->first + e)); // the pool holds it now
            }
        }
        if (!adm.empty()) {
            {
                std::lock_guard<std::mutex> lk(P.mtx);
                for (const auto & [e, sidx] : adm) {
                    P.entries[(size_t) (r->first + e)].loading = false;
                    P.pools[r->pool_idx].slots[(size_t) sidx].loading = false;
                }
                P.st.admitted += adm.size();
                P.st.admitted_bytes += adm.size() * r->stride;
            }
            P.cv_loaded.notify_all();
        }
    }

    std::lock_guard<std::mutex> lk(P.mtx);
    for (const auto & [pi, s] : pinned) {
        P.pools[pi].slots[(size_t) s].pins--;
    }
    P.st.bytes_read   += nread;
    P.st.direct_reads += ndirect;
    P.st.fallbacks    += nfail;
    P.st.read_s       += dt;
    return true;
}

void llama_moe_ram_tier::add_scores(int32_t layer, const float * w, int64_t n_expert) {
    auto & P = *pimpl;
    std::lock_guard<std::mutex> lk(P.mtx);
    const auto it = P.by_layer.find(layer);
    if (it == P.by_layer.end() || w == nullptr) {
        return;
    }
    for (size_t ri : it->second) {
        const ram_region & r = P.regions[ri];
        if (!r.live) {
            continue;
        }
        for (int64_t e = 0; e < std::min(n_expert, r.n_expert); ++e) {
            P.score[(size_t) (r.first + e)] += w[e];
        }
    }
}

void llama_moe_ram_tier::scale_scores(float f) {
    auto & P = *pimpl;
    std::lock_guard<std::mutex> lk(P.mtx);
    for (float & x : P.score) {
        x *= f;
    }
}

void llama_moe_ram_tier::set_admit_estimate(int32_t layer, const float * est, int64_t n_expert) {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    pimpl->admit_est[layer].assign(est, est + std::max<int64_t>(n_expert, 0));
}

void llama_moe_ram_tier::set_keep(const void * host, int64_t e) {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    const ram_region * r = pimpl->find_locked(host, 1);
    if (r != nullptr && e >= 0 && e < r->n_expert) {
        pimpl->keep[(size_t) (r->first + e)] = 1;
    }
}

void llama_moe_ram_tier::clear_admit_state() {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    pimpl->admit_est.clear();
    std::fill(pimpl->keep.begin(), pimpl->keep.end(), 0);
}

void llama_moe_ram_tier::set_admit_layer_floor(int32_t layer) {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    pimpl->admit_floor = layer;
}

float llama_moe_ram_tier::score(const void * host, int64_t e) const {
    auto & P = *pimpl;
    std::lock_guard<std::mutex> lk(P.mtx);
    const ram_region * r = P.find_locked(host, 1);
    if (r == nullptr || e < 0 || e >= r->n_expert) {
        return 0.0f;
    }
    return P.score[(size_t) (r->first + e)];
}

llama_moe_ram_stats llama_moe_ram_tier::stats() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    llama_moe_ram_stats s = pimpl->st;
    s.primary_reads        = pimpl->drives[0].reads.load(std::memory_order_relaxed);
    s.mirror_reads         = pimpl->drives[1].reads.load(std::memory_order_relaxed);
    s.primary_bytes        = pimpl->drives[0].bytes.load(std::memory_order_relaxed);
    s.mirror_bytes         = pimpl->drives[1].bytes.load(std::memory_order_relaxed);
    s.primary_ema_bw       = pimpl->drives[0].load_bw();
    s.mirror_ema_bw        = pimpl->drives[1].load_bw();
    s.open_primary_handles = pimpl->primary_handles.size();
    s.open_mirror_handles  = pimpl->mirror_handles.size();
    return s;
}

void llama_moe_ram_tier::print_stats(const char * tag) const {
    const llama_moe_ram_stats s = stats();
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double mib = 1024.0 * 1024.0;
    const uint64_t total_req = s.hits + s.misses;
    const double hit_pct = total_req > 0 ? 100.0 * (double) s.hits / (double) total_req : 0.0;
    fprintf(stderr,
            "llama_moe_ram_tier: [MOE-RAM-TIER] %s: hits %llu misses %llu (%.1f%% hit) evictions %llu bypasses %llu "
            "prefilled %llu fallbacks %llu, read %.2f GiB (%.2f GiB streamed) in %.2f s = %.2f GiB/s, "
            "pool %.1f / %.1f MiB (%zu/%zu slots, %zu pools, %s)\n",
            tag,
            (unsigned long long) s.hits, (unsigned long long) s.misses, hit_pct,
            (unsigned long long) s.evictions, (unsigned long long) s.bypasses,
            (unsigned long long) s.prefilled, (unsigned long long) s.fallbacks,
            s.bytes_read / gib, s.direct_reads / gib, s.read_s,
            s.read_s > 0.0 ? (s.bytes_read / gib) / s.read_s : 0.0,
            s.resident / mib, s.budget / mib,
            s.used_slots, s.total_slots, s.n_pools,
            s.pinned ? "CUDA-pinned" : "unpinned");
    if (s.mirror_files > 0) {
        const uint64_t tot_reads = s.primary_reads + s.mirror_reads;
        const double pri_pct = tot_reads > 0 ? 100.0 * (double) s.primary_reads / (double) tot_reads : 0.0;
        const double mir_pct = tot_reads > 0 ? 100.0 * (double) s.mirror_reads  / (double) tot_reads : 0.0;
        fprintf(stderr,
                "llama_moe_ram_tier: [MOE-RAM-TIER] %s dual-NVMe: primary %llu reads (%.1f%%, %.2f GiB, EMA %.2f GiB/s) | "
                "mirror %llu reads (%.1f%%, %.2f GiB, EMA %.2f GiB/s)\n",
                tag,
                (unsigned long long) s.primary_reads, pri_pct, s.primary_bytes / gib, s.primary_ema_bw / gib,
                (unsigned long long) s.mirror_reads,  mir_pct, s.mirror_bytes  / gib, s.mirror_ema_bw  / gib);
    }
    if (pimpl->vt) {
        pimpl->vt->print_stats(tag);
    }
}

bool llama_moe_ram_tier::resident(const void * host, int64_t e) const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    const ram_region * r = pimpl->find_locked(host, 1);
    if (!r || e < 0 || e >= r->n_expert) {
        return false;
    }
    const ram_entry & en = pimpl->entries[(size_t) (r->first + e)];
    return en.slot >= 0 && !en.loading;
}

size_t llama_moe_ram_tier::pool_count() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->pools.size();
}

void llama_moe_ram_tier::set_drive_ema_bw_for_test(double primary_bps, double mirror_bps, bool freeze_ema) {
    std::lock_guard<std::mutex> lk(pimpl->mtx_sched);
    pimpl->drives[0].store_bw(primary_bps);
    pimpl->drives[1].store_bw(mirror_bps);
    pimpl->freeze_ema = freeze_ema;
}

#else // unsupported platform: compile-safe no-op stubs

struct llama_moe_ram_tier::impl {};
llama_moe_ram_tier::llama_moe_ram_tier(size_t, int) {}
llama_moe_ram_tier::~llama_moe_ram_tier() = default;
bool llama_moe_ram_tier::add(const void *, int, size_t, size_t, int64_t, int32_t, const void *, const char *) { return false; }
bool llama_moe_ram_tier::finalize(bool) { return false; }
size_t llama_moe_ram_tier::prefill_ranked(const std::vector<std::pair<int32_t, int32_t>> &) { return 0; }
void llama_moe_ram_tier::remove(const void *) {}
bool llama_moe_ram_tier::empty() const { return true; }
bool llama_moe_ram_tier::finalized() const { return false; }
bool llama_moe_ram_tier::contains(const void *, size_t) const { return false; }
bool llama_moe_ram_tier::is_pinned() const { return false; }
bool llama_moe_ram_tier::prefill_bypass_enabled() const { return false; }
size_t llama_moe_ram_tier::min_pool_slots() const { return 0; }
size_t llama_moe_ram_tier::total_pool_slots() const { return 0; }
size_t llama_moe_ram_tier::region_count() const { return 0; }
std::vector<std::pair<void *, size_t>> llama_moe_ram_tier::pin_ranges() const { return {}; }
void llama_moe_ram_tier::epoch() {}
void llama_moe_ram_tier::ensure_many(const std::vector<std::pair<const void *, size_t>> &) {}
std::vector<const void *> llama_moe_ram_tier::stream_batch(const std::vector<std::pair<const void *, size_t>> & r, const std::vector<uint8_t> *, size_t) {
    return std::vector<const void *>(r.size(), nullptr);
}
const void * llama_moe_ram_tier::ensure(const void *, size_t) { return nullptr; }
const void * llama_moe_ram_tier::lookup_resident(const void *, size_t) const { return nullptr; }
bool llama_moe_ram_tier::read(const void *, size_t, void *) { return false; }
bool llama_moe_ram_tier::read(const void *, size_t, void *, bool, size_t) { return false; }
void llama_moe_ram_tier::add_scores(int32_t, const float *, int64_t) {}
void llama_moe_ram_tier::scale_scores(float) {}
float llama_moe_ram_tier::score(const void *, int64_t) const { return 0.0f; }
void llama_moe_ram_tier::set_admit_layer_floor(int32_t) {}
void llama_moe_ram_tier::set_admit_estimate(int32_t, const float *, int64_t) {}
void llama_moe_ram_tier::set_keep(const void *, int64_t) {}
void llama_moe_ram_tier::clear_admit_state() {}
llama_moe_ram_stats llama_moe_ram_tier::stats() const { return {}; }
void llama_moe_ram_tier::print_stats(const char *) const {}
bool llama_moe_ram_tier::resident(const void *, int64_t) const { return false; }
size_t llama_moe_ram_tier::pool_count() const { return 0; }
void llama_moe_ram_tier::set_drive_ema_bw_for_test(double, double, bool) {}

#endif

static std::mutex g_ram_tier_mtx;
static std::unique_ptr<llama_moe_ram_tier> g_ram_tier;
static std::atomic<llama_moe_ram_tier *> g_ram_tier_fast{nullptr};

llama_moe_ram_tier * llama_moe_ram_tier_global() {
    return g_ram_tier_fast.load(std::memory_order_acquire);
}

void llama_moe_ram_tier_global_set(std::unique_ptr<llama_moe_ram_tier> tier) {
    std::lock_guard<std::mutex> lk(g_ram_tier_mtx);
    g_ram_tier = std::move(tier);
    g_ram_tier_fast.store(g_ram_tier && !g_ram_tier->empty() ? g_ram_tier.get() : nullptr, std::memory_order_release);
}

void llama_moe_ram_tier_global_release(const void * owner) {
    if (g_ram_tier_fast.load(std::memory_order_acquire) == nullptr) {
        return; // zero-overhead fast path when inactive
    }
    std::lock_guard<std::mutex> lk(g_ram_tier_mtx);
    if (!g_ram_tier) {
        g_ram_tier_fast.store(nullptr, std::memory_order_release);
        return;
    }
    g_ram_tier->remove(owner);
    if (g_ram_tier->empty()) {
        const llama_moe_ram_stats st = g_ram_tier->stats();
        if (st.hits + st.misses + st.direct_reads > 0 || ram_env_long("LLAMA_MOE_RAM_STATS", 0, 0, 1) == 1) {
            g_ram_tier->print_stats("exit");
        }
        g_ram_tier_fast.store(nullptr, std::memory_order_release);
        g_ram_tier.reset();
    }
}
