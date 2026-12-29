#pragma once

#include "../ggml/src/ggml-host-ram.h"
#include <string>
#include "ggml-cpp.h"
#include "../include/llama.h"
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// Pure copy boundary for tracing only owned output-file refaults, after synchronization.
extern "C" LLAMA_API void llama_copy_moe_output(void * dst, const void * src, size_t bytes);
extern "C" LLAMA_API void llama_write_moe_output(void * dst, const void * src, size_t bytes);
extern "C" LLAMA_API int llama_compare_moe_output(const void * lhs, const void * rhs, size_t bytes);

// fork: reclaimable storage for a large, temporary MTP output, with unchanged floats.
struct llama_moe_output {
    llama_moe_output(size_t bytes, const char * directory);
    ~llama_moe_output();
    llama_moe_output(const llama_moe_output &) = delete;
    llama_moe_output & operator=(const llama_moe_output &) = delete;
    void flush();
    void release(size_t offset, size_t bytes);
    void readahead(size_t offset, size_t bytes); // [PREFILLFAST] async page-cache readahead hint
    void * data = nullptr;
    size_t size = 0;
    bool dirty = true;
private:
    int file = -1;
};

// fork: one expert tensor's copy into the arena: expert e of `expert_bytes` at file offset
// src_offset + e * expert_bytes lands at dst + e * dst_stride.
struct llama_moe_arena_copy {
    int fd = -1;               // buffered descriptor of the model file
    size_t src_offset = 0;
    size_t expert_bytes = 0;
    int64_t n_expert = 0;
    char * dst = nullptr;
    size_t dst_stride = 0;
};

struct llama_moe_arena_load_stats {
    double seconds = 0;
    size_t bytes_read = 0;
    int threads = 0;
    size_t chunk = 0;
    bool direct = false;
};

// fork (LOADFAST): parallel startup copy. Worker threads read aligned chunks straight from the
// file (O_DIRECT when the filesystem allows it, else buffered reads dropped from the page cache
// after use) and scatter each expert's bytes to its arena slot. The calling thread only reports
// progress and enforces the RAM floor. Bytes written are identical to the per-expert memcpy loop.
// progress(fraction of `bytes` done) returns false to cancel. Throws on any failure.
void llama_moe_arena_parallel_load(const std::vector<llama_moe_arena_copy> & copies,
        bool (*progress)(size_t done, void * user), void * user, size_t ram_floor,
        llama_moe_arena_load_stats & stats, size_t (*available)() = nullptr); // null: llama_moe_arena::available_memory

// fork (QWEN4DAY0): Qwen4 (tokenizer pre "qwen4") runtime switches; Flash-Next unaffected.
void llama_qwen4exp_apply_runtime_defaults();

// fork (FNDEF): Flash-Next (arch qwen4exp) with the pinned expert arena on starts with the exact, measured-positive
// expert-cache, prompt-reading, kernel and helper switches already on. A switch the user set (any value, including
// 0) is never overwritten, so `NAME=0` still turns each one off. Called once, from the model loader, before any
// of the switches is read.
void llama_moe_arena_apply_flashnext_defaults();

// fork: one physical allocation, with strided views of unchanged expert blocks.
struct llama_moe_arena {
    static bool is_expert(const char * name);
    static bool is_trunk_expert(const char * name, uint32_t trunk_layers);
    // The projections of one layer's experts. A file holds gate and up as two tensors or merged into one; layers of
    // one file may differ.
    enum expert_role { ROLE_NONE = 0, ROLE_GATE = 1, ROLE_UP = 2, ROLE_DOWN = 4, ROLE_GATE_UP = 8 };
    static expert_role role(const char * name);
    // roles: the layer's roles or-ed together, n_tensors: how many tensors they came from.
    // True for gate + up + down and for gate_up + down, false for every other set (gate-less experts, a mix of both).
    static bool is_complete_layer(uint32_t roles, size_t n_tensors);
    // Sort one layer's tensors into the order they are stored per expert (gate or gate_up, up, down).
    // False when the set is not complete or the expert counts or layouts do not match.
    static bool order_layer(std::vector<ggml_tensor *> & tensors);
    // RAM we can really use, in bytes (0 when unknown; 1 when a group limit is reached). The single reader for
    // every RAM gate: min(MemAvailable, cgroup headroom), where the headroom is the smallest of
    // limit - memory.current + inactive_file + active_file over our group and all its parents
    // (limit = min(memory.max, memory.high); cgroup v1: memory.limit_in_bytes and memory.usage_in_bytes). With no group limit it is MemAvailable, as before.
    // LLAMA_RAM_AVAIL_SOURCE=meminfo skips the group check.
    static size_t available_memory();
    // Windows only: physical RAM minus the current commit charge, in MiB (-1 when unavailable). The budget for
    // private committed memory (VirtualLock, cudaHostAlloc, arenas); read-only file mappings do not consume it.
    static int64_t commit_headroom_mib();
    // Windows only: makes sure `bytes` more can be committed, so that a system-managed page file grows now and not
    // during the next driver call. Waits up to timeout_ms; false = no room. Other systems: always true.
    static bool commit_room(size_t bytes, int timeout_ms);
    typedef ggml_host_ram_view ram_view;
    // Pure reader behind available_memory(): meminfo_path is a /proc/meminfo, cgroup_root a /sys/fs/cgroup and
    // cgroup_rel the "0::" path of /proc/self/cgroup ("" skips the group check). cgroup_v1_rel is the path of the v1
    // memory controller, whose files lie under cgroup_root/memory. Tests pass fake files.
    static ram_view read_ram_view(const std::string & meminfo_path, const std::string & cgroup_root,
            const std::string & cgroup_rel, const std::string & cgroup_v1_rel = "");
    // the group paths in the text of /proc/self/cgroup ("" = none)
    static void parse_cgroup_paths(const std::string & text, std::string & v2, std::string & v1);
    // RAMSAFE: host RAM from the same reader, capped by the tightest cgroup limit; 0 when unknown.
    static size_t total_memory();
    // RAMSAFE (opt-in): RAM left free when page-locked expert storage is admitted (the arena, and the in-place
    // locked mappings behind it). One sixth of RAM, held to 8..16 GiB: 64 GB -> about 10.4 GiB, 96 GB and up ->
    // 16 GiB. The 5 GiB stop is separate and unchanged.
    static size_t ram_headroom_for(uint64_t total) {
        constexpr uint64_t GiB = 1ull << 30;
        if (total == 0) { return size_t(7 * GiB); } // unknown host size: the fixed 7 GiB reserve
        const uint64_t share = total / 6;
        return size_t(share < 8 * GiB ? 8 * GiB : share > 16 * GiB ? 16 * GiB : share);
    }
    // The startup / pinning RAM headroom. Default OFF: a fixed 7 GiB, as before. LLAMA_MOE_RAM_HEADROOM=auto (or
    // =1) uses ram_headroom_for(total_memory()). LLAMA_MOE_RAM_HEADROOM_MIB=<MiB> overrides either (plain MiB,
    // never below the 5 GiB floor; 7168 is the fixed default).
    static size_t ram_headroom();
    // True when either variable above changes the headroom from the fixed 7 GiB path.
    static bool ram_headroom_custom();
    // Automatic expert storage owns half the 80% spare-RAM budget above 5 GiB.
    // Explicit arena settings retain the existing pinning admission checks.
    static size_t fit_memory_budget(uint64_t available) {
        constexpr uint64_t MiB = 1ull << 20;
        if (available <= (5ull << 30)) { return 0; }
        const uint64_t spare = (available - (5ull << 30)) / MiB;
        const uint64_t budget = (spare / 5) * 4 + (spare % 5) * 4 / 5;
        const uint64_t quota = budget / 2;
        return size_t(quota > SIZE_MAX / MiB ? SIZE_MAX / MiB : quota) * size_t(MiB);
    }
    static bool fits_ram_budget(size_t bytes, uint64_t available, bool fit, bool explicit_request) {
        return !fit || explicit_request || bytes <= fit_memory_budget(available);
    }
    // fork: launcher RAM-only fit: the whole arena fits when it leaves a 5 GiB floor plus the reserve free
    static bool fits_full_ram_budget(size_t bytes, uint64_t available, uint64_t reserve) {
        constexpr uint64_t floor = 5ull << 30;
        return available >= floor && reserve <= available - floor && bytes <= available - floor - reserve;
    }
    static bool pin_supported();
    // CUDA can page-lock memory of this process (every system). pin_supported() is false on Windows, where only the
    // experts that a partial placement leaves in host memory are locked
    static bool host_pin_available();

    explicit llama_moe_arena(size_t bytes);
    ~llama_moe_arena();
    void pin();
    size_t discard(const std::vector<std::pair<size_t, size_t>> & ranges);
    void pin_restored();
    void report_thp() const;

    void * data = nullptr;
    size_t size = 0;
    ggml_backend_buffer_ptr buffer;
private:
    bool thp_requested = false;
    std::vector<std::pair<size_t, size_t>> pin_ranges;
    std::vector<std::pair<size_t, size_t>> missing_ranges;
    bool (*pin_range)(void *, size_t) = nullptr;
    void (*unpin)(void *) = nullptr;
    bool (*is_unpinned)(const void *, size_t) = nullptr;
};
