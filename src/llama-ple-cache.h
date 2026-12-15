#pragma once

#include "llama-moe-arena.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct ggml_tensor;

// Compact, startup-only copies of unchanged PLE rows. No request-time disk fallback.
struct llama_ple_cache {
    static std::unique_ptr<llama_ple_cache> load(const ggml_tensor * tensor, const char * profile, bool pin = true);
    bool remap(int32_t * indices, size_t count) const;
    ggml_tensor * tensor = nullptr;
    size_t size() const { return storage->size; }
    size_t count() const { return rows.size(); }
    mutable std::atomic<uint64_t> lookups{0};
    mutable std::atomic<uint64_t> misses{0};

private:
    void save_miss_profile(const int32_t * indices, size_t count) const;
    int64_t full_rows = 0;
    std::string miss_profile;
    mutable std::mutex miss_mutex;
    ggml_context_ptr context;
    std::vector<int32_t> rows;
    std::unique_ptr<llama_moe_arena> storage;
};

// Resolve the backing file path, byte offset, and (optionally) device/inode for a mapped host address (Linux only; false elsewhere).
bool llama_ple_resolve_backing_file(const void * addr, std::string & path, uint64_t & file_off,
                                    uint64_t * dev_id = nullptr, uint64_t * ino_id = nullptr);

// Open and fstat-verify the regular backing file matching the VMA's device and inode (Linux only; -1 elsewhere).
int llama_ple_open_verified_backing_file(const void * addr, uint64_t & file_off);

// fork [PLERAM]: replace the pages of a host-mapped (file-backed) tensor in place with anonymous RAM holding the same
// bytes (same address, same values; the head/tail pages shared with neighbouring tensors stay mapped). Linux only;
// elsewhere pre-reads pages in parallel into the OS file cache. Returns false when it cannot replace the mapping.
bool llama_ple_make_resident(const ggml_tensor * tensor);

// Non-blocking background table warmer (for hosts where the full PLE table fits free RAM) or bounded
// sharded 4-way hot-row RAM cache (for smaller-RAM hosts). Lifetime must stay strictly nested inside the
// owning llama_model so tensor->data remains valid until destructor joins worker threads.
struct llama_ple_warm {
    static std::unique_ptr<llama_ple_warm> create(const ggml_tensor * tensor, bool hot_only = false, size_t default_hot_mib = 0);
    ~llama_ple_warm();

    llama_ple_warm(const llama_ple_warm &) = delete;
    llama_ple_warm & operator=(const llama_ple_warm &) = delete;

    // True once the full backing tensor has finished background PTE warm-up (and pages remain resident).
    bool is_complete() const;

    // True when configured as a bounded hot-row RAM cache instead of full-table async warm-up.
    bool uses_hot_cache() const { return hot_cache_on; }

    // True when this warmer / hot-row cache owns `t`.
    bool matches(const ggml_tensor * t) const { return tensor == t; }

    // Gather `count` rows at `idx[0..count)` (`rb` bytes/row) into `dst`. Uses hot-row RAM cache when enabled,
    // or parallelized cold page faults when the table is still warming.
    void copy_rows(const int32_t * idx, size_t count, uint8_t * dst) const;

    uint64_t cache_hits() const { return hits.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const { return misses.load(std::memory_order_relaxed); }
    size_t   cache_bytes() const { return payload_bytes; }

private:
    llama_ple_warm() = default;

    void warm_worker(size_t n_chunks, size_t chunk_bytes);
    bool probe_hot(int32_t row, uint8_t * dst_row) const;
    void fill_hot_miss(int32_t row, uint8_t * dst_row) const;

    const ggml_tensor * tensor = nullptr;
    const uint8_t * src_base = nullptr;
    size_t src_stride = 0;
    size_t row_bytes = 0;
    int64_t n_rows = 0;
    size_t tensor_bytes = 0;
    size_t ram_floor = 0;

    // Mode 1: non-blocking parallel background MADV_POPULATE_READ warm-up
    mutable std::atomic<bool> complete{false};
    bool monitor_residency = false; // only periodic-check unpinned pages when cold-file warm-up started
    std::atomic<bool> stop{false};
    std::atomic<bool> aborted{false};
    mutable std::mutex stop_mutex;
    mutable std::condition_variable stop_cv;
    std::atomic<size_t> next_chunk{0};
    std::atomic<size_t> done_chunks{0};
    std::atomic<uint64_t> yield_pauses{0};
    int64_t t_warm_start_us = 0;
    std::atomic<int64_t> t_warm_done_us{0};
#if defined(__linux__)
    mutable std::atomic<int64_t> last_residency_check_us{0};
    int warm_fd = -1;
    uint64_t warm_file_off = 0;
    uint64_t warm_file_size = 0;
#endif
    std::vector<std::thread> workers;

    // Mode 2: bounded sharded 4-way set-associative hot-row RAM cache (<= 2 GiB on 16-32 GB hosts)
    static constexpr size_t N_STRIPES = 4096;
    static constexpr size_t WAYS      = 4;
    static constexpr uint64_t TAG_MASK = (UINT64_C(1) << 48) - 1;

    bool hot_cache_on = false;
    size_t n_sets = 0;
    size_t set_mask = 0;
    size_t payload_bytes = 0;
    uint8_t * payload = nullptr;
#if defined(__linux__)
    bool payload_mmap = false;
#endif
    mutable std::vector<uint64_t> tags; // zero-initialized: lower 48b = row+1, upper 8b = clock/hit weight
    mutable std::vector<uint8_t> payload_vec; // fallback storage when not mmap'd
    mutable std::array<std::atomic_flag, N_STRIPES> locks{};
    mutable std::atomic<uint64_t> hits{0};
    mutable std::atomic<uint64_t> misses{0};
};

// Gather raw quantized PLE rows from `table` (routing through `warm` hot-row cache or cold-fault parallelism).
void llama_ple_copy_rows(const llama_ple_warm * warm, const ggml_tensor * table, const int32_t * idx, size_t count, uint8_t * dst);

// RAII guard marking active decode/encode work so background [PLEWARM] yields SSD bandwidth to live requests.
struct llama_ple_warm_activity_guard {
    llama_ple_warm_activity_guard();
    ~llama_ple_warm_activity_guard();
    llama_ple_warm_activity_guard(const llama_ple_warm_activity_guard &) = delete;
    llama_ple_warm_activity_guard & operator=(const llama_ple_warm_activity_guard &) = delete;
};
