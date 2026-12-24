#include "amp_train_internal.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef AMP_TRAIN_HAS_CUDA
#  include <cuda_runtime.h>
#endif

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace {

#ifdef AMP_TRAIN_HAS_CUDA
struct StreamerDeviceGuard {
    int  prev_dev = -1;
    bool active   = false;
    explicit StreamerDeviceGuard(int dev) {
        if (dev < 0) return;
        if (cudaGetDevice(&prev_dev) == cudaSuccess) {
            if (prev_dev == dev || cudaSetDevice(dev) == cudaSuccess) {
                active = true;
            }
        }
    }
    ~StreamerDeviceGuard() {
        if (prev_dev >= 0) {
            (void) cudaSetDevice(prev_dev);
        }
    }
};
#endif

enum amp_slot_state_t {
    AMP_SLOT_FREE    = 0,
    AMP_SLOT_COPYING = 1,
    AMP_SLOT_READY   = 2,
    AMP_SLOT_IN_USE  = 3,
};

struct amp_slot_desc_t {
    void *           ptr               = nullptr;
    size_t           capacity          = 0;
    int32_t          unit_id           = -1;
    uint64_t         generation        = 0;
    int32_t          refcount          = 0;
    amp_slot_state_t state             = AMP_SLOT_FREE;
    bool             prefetched_unused = false;
    uint64_t         last_use_seq      = 0;
#ifdef AMP_TRAIN_HAS_CUDA
    cudaEvent_t      h2d_done          = nullptr;
    bool             has_h2d_event     = false;
    std::unordered_map<uintptr_t, cudaEvent_t> compute_done_by_stream;
#endif
};

struct amp_unit_desc_t {
    bool         registered   = false;
    bool         is_resident  = false;
    void *       resident_ptr = nullptr;
    const void * host_ptr     = nullptr;
    size_t       nbytes       = 0;
};

} // namespace

struct amp_streamer_handle {
    mutable std::mutex mu;
    int32_t n_units          = 0;
    int32_t n_slots          = 0;
    bool    use_cuda         = false;
    int32_t device_id        = 0;
    bool    poison_on_evict  = false;
    uint64_t seq_counter     = 0;
    uint64_t copies_issued   = 0;
    uint64_t cache_hits      = 0;
    std::vector<amp_slot_desc_t> slots;
    std::vector<amp_unit_desc_t> units;
#ifdef AMP_TRAIN_HAS_CUDA
    cudaStream_t copy_stream = nullptr;
#endif

    ~amp_streamer_handle() {
#ifdef AMP_TRAIN_HAS_CUDA
        if (use_cuda) {
            StreamerDeviceGuard guard(device_id);
            if (guard.active) {
                if (copy_stream) {
                    (void) cudaStreamSynchronize(copy_stream);
                    (void) cudaStreamDestroy(copy_stream);
                }
                for (auto & s : slots) {
                    if (s.h2d_done) (void) cudaEventDestroy(s.h2d_done);
                    for (auto & kv : s.compute_done_by_stream) {
                        if (kv.second) (void) cudaEventDestroy(kv.second);
                    }
                }
            }
        }
#endif
    }
};

namespace {

int32_t find_slot_for_unit_locked(const amp_streamer_handle * h, int32_t unit_id) {
    for (int32_t i = 0; i < h->n_slots; ++i) {
        if (h->slots[i].state != AMP_SLOT_FREE && h->slots[i].unit_id == unit_id) {
            return i;
        }
    }
    return -1;
}

// Pick an evictable slot (refcount == 0): prefer FREE, then LRU among used READY slots.
// When for_prefetch_hint is true, never evict a prefetched_unused slot (prevents prefetch thrash).
int32_t pick_evictable_slot_locked(const amp_streamer_handle * h, bool for_prefetch_hint) {
    for (int32_t i = 0; i < h->n_slots; ++i) {
        if (h->slots[i].state == AMP_SLOT_FREE && h->slots[i].ptr != nullptr) {
            return i;
        }
    }
    int32_t best_used = -1;
    uint64_t best_used_seq = std::numeric_limits<uint64_t>::max();
    int32_t best_prefetched = -1;
    uint64_t best_prefetched_seq = std::numeric_limits<uint64_t>::max();

    for (int32_t i = 0; i < h->n_slots; ++i) {
        const auto & s = h->slots[i];
        if (s.ptr == nullptr || s.refcount != 0) {
            continue;
        }
        if (!s.prefetched_unused) {
            if (s.last_use_seq < best_used_seq) {
                best_used = i;
                best_used_seq = s.last_use_seq;
            }
        } else if (!for_prefetch_hint) {
            if (s.last_use_seq < best_prefetched_seq) {
                best_prefetched = i;
                best_prefetched_seq = s.last_use_seq;
            }
        }
    }
    if (best_used >= 0) {
        return best_used;
    }
    return for_prefetch_hint ? -1 : best_prefetched;
}

amp_status_t start_slot_copy_locked(amp_streamer_handle * h, int32_t slot_idx, int32_t unit_id, bool is_prefetch) {
    auto & s = h->slots[slot_idx];
    const auto & u = h->units[unit_id];
    if (!s.ptr || s.capacity < u.nbytes) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG,
            "streamer slot %d capacity %zu < unit %d size %zu", slot_idx, s.capacity, unit_id, u.nbytes);
    }
    if (!u.host_ptr && u.nbytes > 0) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "streamer unit %d has null host_ptr", unit_id);
    }

    // Invalidate previous label BEFORE overwriting slot bytes so any failure leaves slot FREE.
    s.unit_id           = -1;
    s.state             = AMP_SLOT_FREE;
    s.prefetched_unused = false;

    if (h->use_cuda) {
#ifdef AMP_TRAIN_HAS_CUDA
        StreamerDeviceGuard guard(h->device_id);
        if (!guard.active) {
            return amp_train::set_err(AMP_ERR_CUDA, "failed to select CUDA device %d", h->device_id);
        }
        // Wait for ALL compute streams that previously released this slot.
        for (const auto & kv : s.compute_done_by_stream) {
            const cudaError_t werr = cudaStreamWaitEvent(h->copy_stream, kv.second, 0);
            if (werr != cudaSuccess) {
                return amp_train::set_err(AMP_ERR_CUDA, "cudaStreamWaitEvent(compute_done) failed: %s", cudaGetErrorString(werr));
            }
        }
        if (h->poison_on_evict && s.capacity > 0) {
            const cudaError_t merr = cudaMemsetAsync(s.ptr, 0xDE, s.capacity, h->copy_stream);
            if (merr != cudaSuccess) {
                return amp_train::set_err(AMP_ERR_CUDA, "cudaMemsetAsync(poison) failed: %s", cudaGetErrorString(merr));
            }
        }
        if (u.nbytes > 0) {
            const cudaError_t cerr = cudaMemcpyAsync(s.ptr, u.host_ptr, u.nbytes, cudaMemcpyHostToDevice, h->copy_stream);
            if (cerr != cudaSuccess) {
                return amp_train::set_err(AMP_ERR_CUDA, "cudaMemcpyAsync(H2D) failed: %s", cudaGetErrorString(cerr));
            }
        }
        const cudaError_t rerr = cudaEventRecord(s.h2d_done, h->copy_stream);
        if (rerr != cudaSuccess) {
            return amp_train::set_err(AMP_ERR_CUDA, "cudaEventRecord(h2d_done) failed: %s", cudaGetErrorString(rerr));
        }
        s.has_h2d_event     = true;
        s.unit_id           = unit_id;
        s.generation       += 1;
        s.state             = AMP_SLOT_COPYING;
        s.prefetched_unused = is_prefetch;
        s.last_use_seq      = ++h->seq_counter;
        h->copies_issued   += 1;
        return AMP_OK;
#else
        return amp_train::set_err(AMP_ERR_CUDA, "streamer created with use_cuda=1 on CPU-only build");
#endif
    }

    // CPU simulation / test mode.
    if (h->poison_on_evict && s.capacity > 0) {
        std::memset(s.ptr, 0xDE, s.capacity);
    }
    if (u.nbytes > 0) {
        std::memcpy(s.ptr, u.host_ptr, u.nbytes);
    }
    s.unit_id           = unit_id;
    s.generation       += 1;
    s.state             = AMP_SLOT_READY;
    s.prefetched_unused = is_prefetch;
    s.last_use_seq      = ++h->seq_counter;
    h->copies_issued   += 1;
    return AMP_OK;
}

bool read_first_u64_file(const std::string & path, uint64_t * out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::string tok;
    f >> tok;
    if (!f || tok == "max") {
        return false;
    }
    try {
        *out = std::stoull(tok);
        return true;
    } catch (...) {
        return false;
    }
}

void apply_cgroup_limit(uint64_t * avail) {
    // Parse /proc/self/cgroup to inspect nested cgroup v2 or cgroup v1 memory limits.
    std::ifstream cf("/proc/self/cgroup");
    std::string line;
    std::string v2_rel;
    std::string v1_mem_rel;
    while (std::getline(cf, line)) {
        const size_t p1 = line.find(':');
        if (p1 == std::string::npos) continue;
        const size_t p2 = line.find(':', p1 + 1);
        if (p2 == std::string::npos) continue;
        const std::string ctrl = line.substr(p1 + 1, p2 - p1 - 1);
        const std::string rel  = line.substr(p2 + 1);
        if (ctrl.empty()) {
            v2_rel = rel;
        } else if (ctrl.find("memory") != std::string::npos) {
            v1_mem_rel = rel;
        }
    }

    auto walk_ancestors = [](const std::string & root, const std::string & rel, auto && fn) {
        fn(root);
        if (rel.empty() || rel == "/") return;
        std::string cur = root;
        size_t pos = 0;
        while (pos < rel.size()) {
            while (pos < rel.size() && rel[pos] == '/') ++pos;
            if (pos >= rel.size()) break;
            size_t next = rel.find('/', pos);
            if (next == std::string::npos) next = rel.size();
            cur += "/";
            cur += rel.substr(pos, next - pos);
            fn(cur);
            pos = next;
        }
    };

    walk_ancestors("/sys/fs/cgroup", v2_rel, [&](const std::string & dir) {
        uint64_t cg_max = 0, cg_cur = 0;
        if (read_first_u64_file(dir + "/memory.max", &cg_max) &&
            read_first_u64_file(dir + "/memory.current", &cg_cur)) {
            const uint64_t cg_avail = (cg_max > cg_cur) ? (cg_max - cg_cur) : 0;
            if (cg_avail < *avail) *avail = cg_avail;
        }
    });

    walk_ancestors("/sys/fs/cgroup/memory", v1_mem_rel, [&](const std::string & dir) {
        uint64_t lim = 0, cur = 0;
        if (read_first_u64_file(dir + "/memory.limit_in_bytes", &lim) &&
            read_first_u64_file(dir + "/memory.usage_in_bytes", &cur)) {
            // Ignore sentinel unlimited values near INT64_MAX.
            if (lim < (1ull << 60)) {
                const uint64_t cg_avail = (lim > cur) ? (lim - cur) : 0;
                if (cg_avail < *avail) *avail = cg_avail;
            }
        }
    });
}

} // namespace

extern "C" {

amp_status_t amp_offload_plan(
    const uint64_t *     unit_bytes,
    const int32_t *      unit_priority,
    int32_t              n_units,
    uint64_t             fixed_resident_bytes,
    uint64_t             non_base_vram_bytes,
    uint64_t             vram_budget_bytes,
    amp_offload_plan_t * out_plan,
    int32_t *            out_is_resident) {
    try {
        amp_train::clear_err();
        if (!out_plan || n_units < 0 || (n_units > 0 && (!unit_bytes || !out_is_resident))) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_offload_plan: invalid arguments");
        }
        std::memset(out_plan, 0, sizeof(*out_plan));

        uint64_t sum_units = 0;
        for (int32_t i = 0; i < n_units; ++i) {
            if (unit_bytes[i] > std::numeric_limits<uint64_t>::max() - sum_units) {
                return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_offload_plan: unit_bytes overflow");
            }
            sum_units += unit_bytes[i];
        }
        if (fixed_resident_bytes > std::numeric_limits<uint64_t>::max() - sum_units) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_offload_plan: total_base_bytes overflow");
        }
        const uint64_t total_base = fixed_resident_bytes + sum_units;
        out_plan->total_base_bytes = total_base;

        // Fast path: everything fits in VRAM with zero offloading (no double-buffer needed).
        if (total_base <= vram_budget_bytes && non_base_vram_bytes <= vram_budget_bytes - total_base) {
            for (int32_t i = 0; i < n_units; ++i) {
                out_is_resident[i] = 1;
            }
            out_plan->resident_base_bytes      = total_base;
            out_plan->offloaded_base_bytes     = 0;
            out_plan->double_buffer_bytes      = 0;
            out_plan->max_offloaded_unit_bytes = 0;
            out_plan->peak_vram_bytes          = total_base + non_base_vram_bytes;
            out_plan->n_resident_units         = n_units;
            out_plan->n_offloaded_units        = 0;
            out_plan->fits_budget              = 1;
            return AMP_OK;
        }

        // Order units by priority ascending (stable on unit index).
        std::vector<int32_t> order((size_t) n_units);
        std::iota(order.begin(), order.end(), 0);
        if (unit_priority) {
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                return unit_priority[a] < unit_priority[b];
            });
        }

        // Suffix max of aligned unit sizes so we always reserve exact 2 * max_offloaded_unit_bytes.
        std::vector<uint64_t> suffix_max((size_t) n_units + 1, 0);
        for (int32_t k = n_units - 1; k >= 0; --k) {
            const uint64_t aligned = (uint64_t) amp_train::align_up_256((size_t) unit_bytes[order[k]]);
            suffix_max[k] = std::max(suffix_max[k + 1], aligned);
        }

        // Prefix resident placement: maximize resident units such that
        // fixed + resident + 2*max_offloaded + non_base <= vram_budget.
        int32_t best_k = -1;
        uint64_t prefix_res = 0;
        for (int32_t k = 0; k <= n_units; ++k) {
            const uint64_t max_off = (k < n_units) ? suffix_max[k] : 0;
            const uint64_t db = (k < n_units) ? (2u * max_off) : 0;
            const uint64_t need = fixed_resident_bytes + prefix_res + db + non_base_vram_bytes;
            if (need <= vram_budget_bytes) {
                best_k = k;
            }
            if (k < n_units) {
                prefix_res += unit_bytes[order[k]];
            }
        }

        if (best_k < 0) {
            for (int32_t i = 0; i < n_units; ++i) {
                out_is_resident[i] = 0;
            }
            const uint64_t max_off = n_units > 0 ? suffix_max[0] : 0;
            const uint64_t db = n_units > 0 ? 2u * max_off : 0;
            out_plan->resident_base_bytes      = fixed_resident_bytes;
            out_plan->offloaded_base_bytes     = sum_units;
            out_plan->double_buffer_bytes      = db;
            out_plan->max_offloaded_unit_bytes = max_off;
            out_plan->peak_vram_bytes          = fixed_resident_bytes + db + non_base_vram_bytes;
            out_plan->n_resident_units         = 0;
            out_plan->n_offloaded_units        = n_units;
            out_plan->fits_budget              = 0;
            return AMP_OK;
        }

        // Populate prefix residency flags and exact summary totals.
        std::vector<int32_t> res_flags((size_t) n_units, 0);
        uint64_t res_units_b = 0;
        int32_t n_res = 0;
        for (int32_t k = 0; k < best_k; ++k) {
            res_flags[order[k]] = 1;
            res_units_b += unit_bytes[order[k]];
            ++n_res;
        }

        uint64_t off_b = 0;
        uint64_t max_off = 0;
        for (int32_t i = 0; i < n_units; ++i) {
            out_is_resident[i] = res_flags[i];
            if (!res_flags[i]) {
                off_b += unit_bytes[i];
                const uint64_t aligned = (uint64_t) amp_train::align_up_256((size_t) unit_bytes[i]);
                if (aligned > max_off) {
                    max_off = aligned;
                }
            }
        }
        const uint64_t db = (n_res < n_units) ? 2u * max_off : 0;
        out_plan->resident_base_bytes      = fixed_resident_bytes + res_units_b;
        out_plan->offloaded_base_bytes     = off_b;
        out_plan->double_buffer_bytes      = db;
        out_plan->max_offloaded_unit_bytes = max_off;
        out_plan->peak_vram_bytes          = out_plan->resident_base_bytes + db + non_base_vram_bytes;
        out_plan->n_resident_units         = n_res;
        out_plan->n_offloaded_units        = n_units - n_res;
        out_plan->fits_budget              = (out_plan->peak_vram_bytes <= vram_budget_bytes) ? 1 : 0;
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_offload_plan exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_offload_plan unknown exception");
    }
}

amp_status_t amp_host_mem_available_bytes(uint64_t * out_avail_bytes) {
    try {
        amp_train::clear_err();
        if (!out_avail_bytes) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_host_mem_available_bytes: null out_avail_bytes");
        }
        uint64_t avail = std::numeric_limits<uint64_t>::max();
#ifdef _WIN32
        {
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys > 0) {
                avail = (uint64_t) ms.ullAvailPhys;
            }
        }
#else
        {
            std::ifstream f("/proc/meminfo");
            std::string key;
            uint64_t val_kb = 0;
            std::string unit;
            while (f >> key >> val_kb >> unit) {
                if (key == "MemAvailable:") {
                    avail = val_kb * 1024u;
                    break;
                }
            }
        }
        apply_cgroup_limit(&avail);
#endif
        if (avail == std::numeric_limits<uint64_t>::max()) {
            *out_avail_bytes = 0;
            return amp_train::set_err(AMP_ERR_IO, "could not read the available host memory");
        }
        *out_avail_bytes = avail;
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_host_mem_available_bytes exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_host_mem_available_bytes unknown exception");
    }
}

amp_status_t amp_streamer_create(
    int32_t                n_units,
    int32_t                n_slots,
    int32_t                use_cuda,
    int32_t                device_id,
    int32_t                poison_on_evict,
    amp_streamer_handle ** out_handle) {
    try {
        amp_train::clear_err();
        if (!out_handle || n_units < 0 || n_slots < 0 || (use_cuda && device_id < 0)) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_create: invalid args");
        }
        *out_handle = nullptr;
        if (use_cuda && !amp_has_cuda()) {
            return amp_train::set_err(AMP_ERR_CUDA, "amp_streamer_create: CUDA requested on CPU-only build");
        }
        auto h = std::make_unique<amp_streamer_handle>();
        h->n_units         = n_units;
        h->n_slots         = n_slots;
        h->use_cuda        = (use_cuda != 0);
        h->device_id       = device_id;
        h->poison_on_evict = (poison_on_evict != 0);
        h->units.resize((size_t) n_units);
        h->slots.resize((size_t) n_slots);

#ifdef AMP_TRAIN_HAS_CUDA
        if (h->use_cuda) {
            StreamerDeviceGuard guard(device_id);
            if (!guard.active) {
                return amp_train::set_err(AMP_ERR_CUDA, "amp_streamer_create: cudaSetDevice(%d) failed", device_id);
            }
            const cudaError_t se = cudaStreamCreateWithFlags(&h->copy_stream, cudaStreamNonBlocking);
            if (se != cudaSuccess) {
                return amp_train::set_err(AMP_ERR_CUDA, "cudaStreamCreateWithFlags failed: %s", cudaGetErrorString(se));
            }
            for (int32_t i = 0; i < n_slots; ++i) {
                const cudaError_t e1 = cudaEventCreateWithFlags(&h->slots[i].h2d_done, cudaEventDisableTiming);
                if (e1 != cudaSuccess) {
                    return amp_train::set_err(AMP_ERR_CUDA, "cudaEventCreateWithFlags failed");
                }
            }
        }
#endif
        *out_handle = h.release();
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_create exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_create unknown exception");
    }
}

void amp_streamer_destroy(amp_streamer_handle * handle) {
    delete handle;
}

amp_status_t amp_streamer_register_slot(
    amp_streamer_handle * handle,
    int32_t               slot_idx,
    void *                slot_ptr,
    size_t                slot_bytes) {
    if (!handle || slot_idx < 0 || slot_idx >= handle->n_slots || (!slot_ptr && slot_bytes > 0)) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_register_slot: invalid arg");
    }
    if (((uintptr_t) slot_ptr & 255u) != 0 && slot_bytes > 0) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG,
            "amp_streamer_register_slot: slot %d ptr %p must be 256-byte aligned", slot_idx, slot_ptr);
    }
    std::lock_guard<std::mutex> lock(handle->mu);
    auto & s = handle->slots[slot_idx];
    if (s.refcount > 0) {
        return amp_train::set_err(AMP_ERR_STATE, "amp_streamer_register_slot: slot %d currently in use", slot_idx);
    }
    s.ptr               = slot_ptr;
    s.capacity          = slot_bytes;
    s.unit_id           = -1;
    s.state             = AMP_SLOT_FREE;
    s.prefetched_unused = false;
    return AMP_OK;
}

amp_status_t amp_streamer_register_unit(
    amp_streamer_handle * handle,
    int32_t               unit_id,
    int32_t               is_resident,
    void *                resident_ptr,
    const void *          host_ptr,
    size_t                nbytes) {
    if (!handle || unit_id < 0 || unit_id >= handle->n_units) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_register_unit: invalid unit_id");
    }
    if (is_resident && !resident_ptr && nbytes > 0) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_register_unit: resident unit %d has null ptr", unit_id);
    }
    if (!is_resident && !host_ptr && nbytes > 0) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_register_unit: offloaded unit %d has null host_ptr", unit_id);
    }
    std::lock_guard<std::mutex> lock(handle->mu);
    auto & u = handle->units[unit_id];
    u.registered   = true;
    u.is_resident  = (is_resident != 0);
    u.resident_ptr = resident_ptr;
    u.host_ptr     = host_ptr;
    u.nbytes       = nbytes;
    return AMP_OK;
}

amp_status_t amp_streamer_prefetch_hint(amp_streamer_handle * handle, int32_t unit_id) {
    try {
        amp_train::clear_err();
        if (!handle || unit_id < 0 || unit_id >= handle->n_units) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_prefetch_hint: invalid unit_id");
        }
        std::lock_guard<std::mutex> lock(handle->mu);
        const auto & u = handle->units[unit_id];
        if (!u.registered || u.is_resident || handle->n_slots == 0) {
            return AMP_OK;
        }
        const int32_t existing = find_slot_for_unit_locked(handle, unit_id);
        if (existing >= 0) {
            // Refresh LRU timestamp on cache hit so an upcoming unit is not evicted prematurely.
            handle->slots[existing].last_use_seq = ++handle->seq_counter;
            return AMP_OK;
        }
        const int32_t sidx = pick_evictable_slot_locked(handle, /*for_prefetch_hint=*/true);
        if (sidx < 0) {
            // All slots are either IN_USE or already holding an unused prefetched unit; safe no-op.
            return AMP_OK;
        }
        return start_slot_copy_locked(handle, sidx, unit_id, /*is_prefetch=*/true);
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_prefetch_hint exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_prefetch_hint unknown exception");
    }
}

amp_status_t amp_streamer_acquire(
    amp_streamer_handle * handle,
    int32_t               unit_id,
    void *                compute_stream,
    void **               out_dev_ptr,
    int32_t *             out_slot_idx,
    uint64_t *            out_generation) {
    try {
        amp_train::clear_err();
        if (!handle || !out_dev_ptr || !out_slot_idx || !out_generation || unit_id < 0 || unit_id >= handle->n_units) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_acquire: invalid args");
        }
        std::lock_guard<std::mutex> lock(handle->mu);
        const auto & u = handle->units[unit_id];
        if (!u.registered) {
            return amp_train::set_err(AMP_ERR_STATE, "amp_streamer_acquire: unit %d not registered", unit_id);
        }
        if (u.is_resident) {
            *out_dev_ptr    = u.resident_ptr;
            *out_slot_idx   = -1;
            *out_generation = 0;
            return AMP_OK;
        }

        int32_t sidx = find_slot_for_unit_locked(handle, unit_id);
        if (sidx >= 0) {
            handle->cache_hits += 1;
        } else {
            sidx = pick_evictable_slot_locked(handle, /*for_prefetch_hint=*/false);
            if (sidx < 0) {
                return amp_train::set_err(AMP_ERR_NO_FREE_SLOT,
                    "amp_streamer_acquire: all %d staging slots have active refcount > 0 (unit %d)",
                    handle->n_slots, unit_id);
            }
            const amp_status_t st = start_slot_copy_locked(handle, sidx, unit_id, /*is_prefetch=*/false);
            if (st != AMP_OK) {
                return st;
            }
        }

        auto & s = handle->slots[sidx];
#ifdef AMP_TRAIN_HAS_CUDA
        // Always order compute_stream after h2d_done so secondary streams never read a partial copy.
        if (handle->use_cuda && s.has_h2d_event) {
            StreamerDeviceGuard guard(handle->device_id);
            if (!guard.active) {
                return amp_train::set_err(AMP_ERR_CUDA, "amp_streamer_acquire: cudaSetDevice failed");
            }
            const cudaStream_t cstream = (cudaStream_t) compute_stream;
            const cudaError_t werr = cudaStreamWaitEvent(cstream, s.h2d_done, 0);
            if (werr != cudaSuccess) {
                return amp_train::set_err(AMP_ERR_CUDA, "cudaStreamWaitEvent(h2d_done) failed: %s", cudaGetErrorString(werr));
            }
        }
#else
        (void) compute_stream;
#endif
        s.refcount          += 1;
        s.state              = AMP_SLOT_IN_USE;
        s.prefetched_unused  = false;
        s.last_use_seq       = ++handle->seq_counter;
        *out_dev_ptr         = s.ptr;
        *out_slot_idx        = sidx;
        *out_generation      = s.generation;
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_acquire exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_acquire unknown exception");
    }
}

amp_status_t amp_streamer_release(
    amp_streamer_handle * handle,
    int32_t               slot_idx,
    uint64_t              generation,
    void *                compute_stream) {
    try {
        amp_train::clear_err();
        if (!handle) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_release: null handle");
        }
        if (slot_idx == -1) {
            return AMP_OK;
        }
        std::lock_guard<std::mutex> lock(handle->mu);
        if (slot_idx < 0 || slot_idx >= handle->n_slots) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_release: invalid slot_idx %d", slot_idx);
        }
        auto & s = handle->slots[slot_idx];
        if (s.generation != generation) {
            return amp_train::set_err(AMP_ERR_STATE,
                "amp_streamer_release: generation mismatch on slot %d (expected %llu, got %llu)",
                slot_idx, (unsigned long long) s.generation, (unsigned long long) generation);
        }
        if (s.refcount <= 0) {
            return amp_train::set_err(AMP_ERR_STATE, "amp_streamer_release: double release on slot %d", slot_idx);
        }

        // Decrement refcount unconditionally so a CUDA error cannot permanently leak the slot.
        s.refcount -= 1;
        if (s.refcount == 0) {
            s.state = AMP_SLOT_READY;
        }

#ifdef AMP_TRAIN_HAS_CUDA
        if (handle->use_cuda) {
            StreamerDeviceGuard guard(handle->device_id);
            if (!guard.active) {
                return amp_train::set_err(AMP_ERR_CUDA, "amp_streamer_release: cudaSetDevice failed");
            }
            const cudaStream_t cstream = (cudaStream_t) compute_stream;
            const uintptr_t skey = (uintptr_t) cstream;
            cudaEvent_t ev = nullptr;
            auto it = s.compute_done_by_stream.find(skey);
            if (it == s.compute_done_by_stream.end()) {
                const cudaError_t cerr = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
                if (cerr != cudaSuccess) {
                    (void) cudaStreamSynchronize(cstream);
                    return amp_train::set_err(AMP_ERR_CUDA, "cudaEventCreateWithFlags failed: %s", cudaGetErrorString(cerr));
                }
                s.compute_done_by_stream[skey] = ev;
            } else {
                ev = it->second;
            }
            const cudaError_t rerr = cudaEventRecord(ev, cstream);
            if (rerr != cudaSuccess) {
                (void) cudaStreamSynchronize(cstream);
                return amp_train::set_err(AMP_ERR_CUDA, "cudaEventRecord(compute_done) failed: %s", cudaGetErrorString(rerr));
            }
        }
#else
        (void) compute_stream;
#endif
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_release exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_streamer_release unknown exception");
    }
}

amp_status_t amp_streamer_get_stats(
    const amp_streamer_handle * handle,
    uint64_t *                  out_copies_issued,
    uint64_t *                  out_cache_hits) {
    if (!handle) {
        return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_streamer_get_stats: null handle");
    }
    std::lock_guard<std::mutex> lock(handle->mu);
    if (out_copies_issued) *out_copies_issued = handle->copies_issued;
    if (out_cache_hits)    *out_cache_hits    = handle->cache_hits;
    return AMP_OK;
}

} // extern "C"
