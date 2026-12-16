#include "llama-moe-ram-tier.h"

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
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#define LLAMA_MOE_RAM_TIER_LINUX 1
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
#ifdef LLAMA_MOE_RAM_TIER_LINUX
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

#ifdef LLAMA_MOE_RAM_TIER_LINUX

static constexpr size_t ram_tier_align      = 4096; // page & O_DIRECT alignment
static constexpr size_t ram_tier_slot_align = 64;   // cache-line / SIMD alignment

static size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

namespace {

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
    const char * host        = nullptr;
    size_t       nbytes      = 0; // n_expert * stride
    size_t       stride      = 0;
    int64_t      n_expert    = 0;
    size_t       file_offset = 0;
    int          fd          = -1;
    bool         direct      = false;
    int32_t      layer       = -1;
    const void * owner       = nullptr;
    int64_t      first       = 0; // global id of expert 0
    size_t       pool_idx    = 0; // index into pools[]
    size_t       used_slots  = 0; // resident slots belonging to this region
    bool         live        = true;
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

// Per-thread unpinned 4 KiB-aligned bounce buffer (NEVER cudaHostRegister'd: 100% HMM-safe for O_DIRECT).
struct unpinned_bounce {
    void * ptr  = nullptr;
    size_t size = 0;

    ~unpinned_bounce() {
        if (ptr) {
            free(ptr);
        }
    }
    char * ensure(size_t need) {
        if (need <= size && ptr != nullptr) {
            return (char *) ptr;
        }
        const size_t alloc = align_up(std::max<size_t>(need, ram_tier_align), ram_tier_align);
        void * p = nullptr;
        if (posix_memalign(&p, ram_tier_align, alloc) != 0 || p == nullptr) {
            return nullptr;
        }
        if (ptr) {
            free(ptr);
        }
        ptr = p;
        size = alloc;
        return (char *) ptr;
    }
};

bool pread_aligned_into(const ram_region & r, size_t offset_in_region, size_t len, void * dst, uint64_t & bytes_read_out) {
    const size_t f  = r.file_offset + offset_in_region;
    const size_t fa = f & ~(ram_tier_align - 1);
    const size_t fe = align_up(f + len, ram_tier_align);
    const size_t span = fe - fa;
    thread_local unpinned_bounce bounce_buf;
    char * bounce = bounce_buf.ensure(span);
    if (bounce == nullptr) {
        return false;
    }
    size_t done = 0;
    while (fa + done < f + len) {
        const ssize_t n = pread(r.fd, bounce + done, span - done, (off_t) (fa + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            break;
        }
        done += (size_t) n;
    }
    bytes_read_out += done;
    if (!r.direct && done > 0) {
        posix_fadvise(r.fd, (off_t) fa, (off_t) done, POSIX_FADV_DONTNEED);
    }
    if (fa + done < f + len) {
        return false;
    }
    memcpy(dst, bounce + (f - fa), len);
    return true;
}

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
    std::vector<ram_pool> pools;

    uint64_t cur_epoch = 2;
    llama_moe_ram_stats st;
    ram_reader_pool reader;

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
        release_pools();
        for (auto & r : regions) {
            release_region(r);
        }
    }

    static void release_region(ram_region & r) {
        if (!r.live) {
            return;
        }
        if (r.fd >= 0) {
            close(r.fd);
            r.fd = -1;
        }
        r.live = false;
    }

    void release_stream_scratch() {
        if (stream_base) {
            if (stream_pinned && cuda_unpin) {
                cuda_unpin(stream_base);
                stream_pinned = false;
            }
            munmap(stream_base, stream_alloc_bytes);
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
        void * m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) {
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
                munmap(p.base, p.alloc_bytes);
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

    // 2-bit CLOCK victim selection within pool `p`. Never evicts loading, pinned, or current-epoch slots.
    // Returns slot index >= 0, or -1 if every slot in `p` is currently protected. Caller holds mtx.
    int32_t find_victim_locked(ram_pool & p) {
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
            return (int32_t) s;
        }
        return -1;
    }

    struct load_job {
        int64_t entry_id;
        size_t  pool_idx;
        int32_t slot;
    };

    void execute_loads(const std::vector<load_job> & load, bool count_prefill) {
        if (load.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lp(mtx_pool);
        std::atomic<uint64_t> nread{0}, nfail{0};
        std::vector<std::function<void()>> jobs;
        jobs.reserve(load.size());
        for (const load_job & lj : load) {
            const ram_region * r = &regions[entries[(size_t) lj.entry_id].region];
            const int64_t e = lj.entry_id - r->first;
            char * dst = pools[lj.pool_idx].slot_ptr(lj.slot);
            jobs.emplace_back([r, e, dst, &nread, &nfail] {
                uint64_t nr = 0;
                if (!pread_aligned_into(*r, (size_t) e * r->stride, r->stride, dst, nr)) {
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
                if (en.slot >= 0 && !en.loading) {
                    ram_slot & sl = p.slots[(size_t) en.slot];
                    sl.epoch = cur_epoch;
                    if (sl.ref_bits < 3) {
                        sl.ref_bits++;
                    }
                    st.hits++;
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
                    load.push_back({ id, r.pool_idx, s });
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
                             int64_t n_expert, int32_t layer, const void * owner) {
    if (host == nullptr || fd < 0 || stride == 0 || n_expert <= 0) {
        return false;
    }
    if ((size_t) n_expert > SIZE_MAX / stride) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(pimpl->mtx);
        if (pimpl->is_finalized) {
            return false; // all tensors must be registered before finalize()
        }
        if (pimpl->find_locked(host, 1) != nullptr) {
            return false;
        }
    }

    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    bool direct = true;
    int dfd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (dfd < 0) {
        direct = false;
        dfd = open(path, O_RDONLY | O_CLOEXEC);
        if (dfd < 0) {
            return false;
        }
    }
    // Probe one 4 KiB read into an unpinned aligned buffer to verify O_DIRECT support on this filesystem.
    if (direct) {
        void * probe = nullptr;
        if (posix_memalign(&probe, ram_tier_align, ram_tier_align) == 0 && probe != nullptr) {
            const size_t fa = file_offset & ~(ram_tier_align - 1);
            if (pread(dfd, probe, ram_tier_align, (off_t) fa) < 0 && errno == EINVAL) {
                close(dfd);
                dfd = open(path, O_RDONLY | O_CLOEXEC);
                if (dfd < 0) {
                    free(probe);
                    return false;
                }
                direct = false;
            }
            free(probe);
        }
    }

    std::lock_guard<std::mutex> lk(pimpl->mtx);
    auto & P = *pimpl;
    if (P.is_finalized || P.find_locked(host, 1) != nullptr) {
        close(dfd);
        return false;
    }

    ram_region r;
    r.host        = (const char *) host;
    r.stride      = stride;
    r.n_expert    = n_expert;
    r.nbytes      = stride * (size_t) n_expert;
    r.file_offset = file_offset;
    r.fd          = dfd;
    r.direct      = direct;
    r.layer       = layer;
    r.owner       = owner;
    r.first       = (int64_t) P.entries.size();

    const size_t ridx = P.regions.size();
    P.entries.resize(P.entries.size() + (size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        P.entries[(size_t) (r.first + e)].region = (uint32_t) ridx;
    }
    P.by_host[(uintptr_t) host] = ridx;
    if (layer >= 0) {
        P.by_layer[layer].push_back(ridx);
    }
    P.regions.push_back(r);
    P.st.direct_files += direct ? 1 : 0;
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
            void * m = mmap(nullptr, pool.alloc_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m == MAP_FAILED) {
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
            }
        }
        r.used_slots = 0;
        P.by_host.erase((uintptr_t) r.host);
        impl::release_region(r);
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
            jobs.emplace_back([r, e, dst, &nread, &nfail] {
                uint64_t nr = 0;
                if (!pread_aligned_into(*r, (size_t) e * r->stride, r->stride, dst, nr)) {
                    memcpy(dst, r->host + (size_t) e * r->stride, r->stride);
                    nfail++;
                }
                nread += nr;
            });
        }
        for (const auto & sj : stream_loads) {
            jobs.emplace_back([sj, &nread, &nfail] {
                uint64_t nr = 0;
                if (!pread_aligned_into(*sj.r, (size_t) sj.e * sj.r->stride, sj.r->stride, sj.dst, nr)) {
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
        uint64_t nr = 0;
        if (pread_aligned_into(*r, s.o, s.n, out, nr)) {
            nread   += nr;
            ndirect += s.n;
        } else {
            memcpy(out, r->host + s.o, s.n);
            nread += nr;
            nfail++;
        }
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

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

llama_moe_ram_stats llama_moe_ram_tier::stats() const {
    std::lock_guard<std::mutex> lk(pimpl->mtx);
    return pimpl->st;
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

#else // non-Linux: compile-safe no-op stubs

struct llama_moe_ram_tier::impl {};
llama_moe_ram_tier::llama_moe_ram_tier(size_t, int) {}
llama_moe_ram_tier::~llama_moe_ram_tier() = default;
bool llama_moe_ram_tier::add(const void *, int, size_t, size_t, int64_t, int32_t, const void *) { return false; }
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
llama_moe_ram_stats llama_moe_ram_tier::stats() const { return {}; }
void llama_moe_ram_tier::print_stats(const char *) const {}
bool llama_moe_ram_tier::resident(const void *, int64_t) const { return false; }
size_t llama_moe_ram_tier::pool_count() const { return 0; }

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
