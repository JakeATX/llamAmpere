#pragma once

// fork (MOE-RAM-TIER, issue #196): bounded hot-expert RAM tier for host-resident MoE models whose
// routed experts exceed usable host RAM.
//
// Design:
// - Keeps w->data pointing at the original model file mapping (zero tensor pointer changes,
//   bit-identical weights by construction).
// - Allocates a strictly bounded pool of fixed-size slots grouped by expert byte-size class
//   (sum of all pool buffers <= configured budget, never exceeded).
// - Optionally CUDA host-pins the bounded pool ONCE at startup so GPU MoE cache misses upload via
//   zero-copy PCIe DMA and ONEGRAPH can borrow the pool's device alias without pinning the entire
//   multi-tens-of-GiB file mapping.
// - Cold misses read from the model file via O_DIRECT (on a fixed reader thread pool into unpinned
//   per-thread aligned bounce buffers, then memcpy into the bounded pool slot — 100% HMM-safe and
//   zero OS page-cache pollution). Falls back to buffered pread + POSIX_FADV_DONTNEED if the
//   filesystem rejects O_DIRECT.
// - Eviction uses scan-resistant 2-bit CLOCK with epoch and active-reader pin protection so an
//   in-flight GPU DMA or concurrent read() can never be overwritten.
// - When total host experts already fit within usable RAM headroom (auto mode), the tier stays
//   completely inactive with zero memory and zero runtime overhead.
//
// CLI / Environment:
//   --moe-ram-mib off|auto|N          / LLAMA_MOE_RAM_MIB=off|auto|N (default: auto)
//   --moe-ram-headroom-mib N          / LLAMA_MOE_RAM_TIER_HEADROOM_MIB=N
//   --moe-ram-reserve-mib N           / LLAMA_MOE_RAM_RESERVE_MIB=N
//   --moe-mirror-dir DIR              / LLAMA_MOE_MIRROR_DIR=DIR (second-NVMe mirror for cold-expert striping)
//   LLAMA_MOE_RAM_THREADS=N           reader threads (default 8, 1..64)
//   LLAMA_MOE_RAM_PIN=0|1             CUDA host-pin the bounded pool (default 1)
//   LLAMA_MOE_RAM_DROP=0|1            drop expert file page cache at load (default 1)
//   LLAMA_MOE_RAM_PREFILL=0|1         warm-seed from --moe-profile STRP if present (default 1)
//   LLAMA_MOE_RAM_STATS=0|1           print tier stats at MoE cache stats prints

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

enum class llama_moe_ram_mode {
    off,
    automatic,
    explicit_mib,
};

struct llama_moe_ram_budget_input {
    llama_moe_ram_mode mode = llama_moe_ram_mode::automatic;
    size_t explicit_bytes    = 0;          // requested budget when mode == explicit_mib
    size_t host_expert_bytes = 0;          // total mapped host expert bytes
    size_t available_bytes   = 0;          // cgroup-aware available RAM
    size_t headroom_bytes    = 0;          // OS / process headroom to keep free
    size_t reserve_bytes     = 0;          // extra page-cache reserve (e.g. PLE / non-expert host tensors)
    size_t staging_bytes     = 64ull << 20; // staging + reader bounce allowance
    size_t min_budget_bytes  = 64ull << 20; // minimum useful auto tier size
};

struct llama_moe_ram_budget_plan {
    bool         engage       = false;
    size_t       budget_bytes = 0;
    const char * reason       = "";
};

// Pure budget planner (unit-tested directly).
llama_moe_ram_budget_plan llama_moe_ram_tier_plan_budget(const llama_moe_ram_budget_input & in);

// Parse LLAMA_MOE_RAM_MIB ("off"/"0", "auto"/unset, or positive integer MiB).
llama_moe_ram_mode llama_moe_ram_tier_env_mode(size_t * explicit_bytes_out = nullptr);

// True when LLAMA_MOE_RAM_MIB explicitly requested a fixed MiB cap (bypassing full moe_arena / PINHOST).
bool llama_moe_ram_tier_explicit();

// True when load-time mmap prefetch should skip expert tensors to avoid thrashing the page cache.
bool llama_moe_ram_tier_should_skip_prefetch(size_t total_expert_bytes);

// Expert tensor names eligible for the hot-expert RAM tier.
bool llama_moe_ram_tier_is_expert_name(const char * name);

struct llama_moe_ram_stats {
    uint64_t hits         = 0; // single-expert ensure/read hits served from the bounded RAM pool
    uint64_t misses       = 0; // cold misses loaded from file into the bounded RAM pool
    uint64_t evictions    = 0; // CLOCK victims replaced in the bounded RAM pool
    uint64_t residency_gen = 0; // bumped on every completed residency change (admission, load done, eviction, release)
    uint64_t bypasses     = 0; // misses when every pool slot was actively pinned/in-epoch (never overflows budget)
    uint64_t bytes_read   = 0; // aligned bytes read from storage
    uint64_t direct_reads = 0; // bytes streamed directly from file via read() without polluting the pool
    uint64_t fallbacks    = 0; // storage reads that failed and fell back to the mapping
    uint64_t prefilled    = 0; // experts warm-seeded from STRP profile at startup
    uint64_t admitted       = 0; // [B1] storage-read experts copied into the pool by read(..., admit) (frequency admission)
    uint64_t admitted_bytes = 0; // [B1] bytes of those
    uint64_t admit_rejected = 0; // [B1] storage-read experts not admitted: every sampled victim scored at least as high
    uint64_t direct_files         = 0; // registered tensors reading via O_DIRECT / FILE_FLAG_NO_BUFFERING
    uint64_t mirror_files         = 0; // registered tensors with an active second-drive mirror handle
    size_t   open_primary_handles = 0; // deduplicated open primary OS file handles (O(shards), not O(tensors))
    size_t   open_mirror_handles  = 0; // deduplicated open mirror OS file handles (O(shards), not O(tensors))
    uint64_t primary_reads  = 0; // cold direct-I/O reads dispatched to primary drive
    uint64_t mirror_reads   = 0; // cold direct-I/O reads dispatched to mirror drive
    uint64_t primary_bytes  = 0; // aligned bytes read from primary drive
    uint64_t mirror_bytes   = 0; // aligned bytes read from mirror drive
    double   primary_ema_bw = 0; // measured primary drive EMA bandwidth (bytes/s)
    double   mirror_ema_bw  = 0; // measured mirror drive EMA bandwidth (bytes/s)
    double   read_s         = 0; // cumulative wall time spent waiting on storage reads
    size_t   budget       = 0; // configured hard ceiling in bytes
    size_t   allocated    = 0; // exact bytes allocated across all pools (always <= budget)
    size_t   resident     = 0; // currently populated slot bytes (always <= allocated <= budget)
    size_t   total_slots  = 0; // total fixed slots across all pools
    size_t   used_slots   = 0; // currently occupied slots
    size_t   n_pools      = 0; // number of expert byte-size classes
    bool     pinned       = false; // true if all allocated pools are CUDA host-pinned
};

class llama_moe_ram_tier {
public:
    llama_moe_ram_tier(size_t budget_bytes, int n_threads);
    ~llama_moe_ram_tier();

    llama_moe_ram_tier(const llama_moe_ram_tier &) = delete;
    llama_moe_ram_tier & operator=(const llama_moe_ram_tier &) = delete;

    // Register one mapped host expert tensor before finalize().
    // host: mapped tensor->data; fd: backing file descriptor (reopened with O_DIRECT / FILE_FLAG_NO_BUFFERING);
    // file_offset: byte offset of host[0] in file; stride: tensor->nb[2]; n_expert: tensor->ne[2];
    // layer: physical layer index (-1 if unknown); owner: lifetime tag (e.g. &model);
    // mirror_path: optional mirror shard file path (must match exact primary file size; falls back to primary-only).
    bool add(const void * host, int fd, size_t file_offset, size_t stride, int64_t n_expert,
             int32_t layer, const void * owner, const char * mirror_path = nullptr);

    // Partition budget across size-class pools, allocate bounded buffers (strictly <= budget_bytes),
    // and optionally CUDA host-pin them once for DMA + ONEGRAPH aliasing.
    bool finalize(bool try_pin = true);

    // Warm-seed up to pool capacity from ranked (layer, expert) pairs (gate/up/down loaded together).
    // Never evicts; returns number of (tensor, expert) entries loaded.
    size_t prefill_ranked(const std::vector<std::pair<int32_t, int32_t>> & ranked);

    // Release all tensors owned by `owner`.
    void remove(const void * owner);

    bool empty() const;
    bool finalized() const;
    bool contains(const void * host, size_t len) const;
    bool is_pinned() const;
    bool prefill_bypass_enabled() const;
    size_t min_pool_slots() const;
    size_t total_pool_slots() const;
    size_t region_count() const;

    // Bounded pool memory ranges [base, bytes] for ONEGRAPH device-alias borrowing.
    std::vector<std::pair<void *, size_t>> pin_ranges() const;

    // Advance protection epoch (call once prior GPU DMA / ONEGRAPH copies have completed).
    void epoch();

    // Ensure every single-expert range in `ranges` is loaded into the bounded RAM pool (in parallel).
    void ensure_many(const std::vector<std::pair<const void *, size_t>> & ranges);
    // [PIPE] the same, and ready(i) runs on the calling thread for each range i of one expert as soon as that expert is
    // in the pool: the resident ones right after the drive reads start, each read one as it lands while the others still
    // read. The caller may upload from the pool in ready() (lookup_resident() finds the expert) but must not call
    // anything else of the tier that loads or reads (ensure, ensure_many, read, stream_batch: the reader pool is held).
    // Ranges not reported (several experts, not registered, bypassed, loaded by another thread) are the caller's after
    // the return, as with ensure_many(ranges). Which experts load, into which slots, with which bytes, is the same.
    void ensure_many(const std::vector<std::pair<const void *, size_t>> & ranges,
                     const std::function<void(size_t)> & ready);

    // Stream a batch of single-expert ranges for bulk prefill WITHOUT evicting hot decode slots:
    // - Resident experts return their pinned RAM-pool pointer (0 SSD read, 0 eviction).
    // - Cold misses with admit_hints[i] != 0 whose pool still has never-used free slots (and whose
    //   region has < max_region_cap slots, if > 0) are warm-seeded into the RAM pool in parallel.
    // - All other cold misses are read in parallel via O_DIRECT into a reusable CUDA-pinned scratch
    //   buffer (0 evictions). Caller must synchronize GPU copies before the next stream_batch() call.
    std::vector<const void *> stream_batch(
            const std::vector<std::pair<const void *, size_t>> & ranges,
            const std::vector<uint8_t> * admit_hints = nullptr,
            size_t max_region_cap = 0);

    // Ensure a single-expert range [host, host+len) is in the bounded RAM pool and return its pool
    // pointer, or nullptr if not registered, multi-expert, or all slots in its pool are currently
    // pinned/in-epoch (caller should serve via read() into a staging buffer).
    const void * ensure(const void * host, size_t len);

    // O(1) non-blocking lookup of an already-ensured single-expert range in the bounded RAM pool.
    // Returns pool pointer if resident, else nullptr.
    const void * lookup_resident(const void * host, size_t len) const;

    // Copy [host, host+len) into dst: resident experts copied from the bounded RAM pool under pin
    // protection; cold experts read directly from storage via O_DIRECT without evicting hot slots
    // or polluting OS page cache. Returns false if `host` is not in a registered tensor.
    bool read(const void * host, size_t len, void * dst);

    // [B1] read() that also offers each whole expert it read from storage to the pool (LLAMA_B1_TIER_ADMIT): a
    // missing expert takes the slot of the lowest-scored of up to `scan` unprotected sampled slots (a never-used slot
    // first) when its own score is higher, so the pool keeps the experts prompts route most tokens to instead of the
    // ones the last decode touched. The bytes come from what was read into dst (no second read); dst is unchanged.
    bool read(const void * host, size_t len, void * dst, bool admit, size_t scan = 32);

    // Frequency scores for admission, one per (tensor, expert): add_scores adds w[e] to every registered tensor of
    // `layer` (B1: tokens routed to expert e in this ubatch), ensure() adds 1 per touch (decode), scale_scores
    // multiplies all (aging, once per prompt). score() reads one (tests).
    void  add_scores(int32_t layer, const float * w, int64_t n_expert);
    void  scale_scores(float f);
    float score(const void * host, int64_t e) const;
    // admission victims must belong to a layer below `layer` (B1: the layers this prompt has passed, so an expert a
    // later layer of the same prompt will hit is not evicted first); INT32_MAX = any layer
    void  set_admit_layer_floor(int32_t layer);
    // admission: a newcomer of `layer` competes with score + estimate[e] (B1: this prompt's routed tokens extrapolated
    // from the ubatches seen so far; its true count is added to the score once the layer's routing is final)
    void  set_admit_estimate(int32_t layer, const float * est, int64_t n_expert);
    // admission never evicts a kept entry (B1: experts the lent VRAM cache refills from the tier after the prompt)
    void  set_keep(const void * host, int64_t e);
    void  clear_admit_state(); // drops estimates and keeps

    llama_moe_ram_stats stats() const;
    void print_stats(const char * tag) const;

    // Test / diagnostic hooks
    bool   resident(const void * host, int64_t e) const;
    size_t pool_count() const;
    void   set_drive_ema_bw_for_test(double primary_bps, double mirror_bps, bool freeze_ema = false);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// Process-global active hot-expert RAM tier (nullptr when inactive: zero overhead fast path).
llama_moe_ram_tier * llama_moe_ram_tier_global();
void llama_moe_ram_tier_global_set(std::unique_ptr<llama_moe_ram_tier> tier);
void llama_moe_ram_tier_global_release(const void * owner);

// Model-loader integration (lives in llama-moe-ram-tier-setup.cpp so unit tests link without llama-model).
struct llama_model;
struct llama_model_loader;
void llama_moe_ram_tier_setup(const llama_model & model, llama_model_loader & ml, const char * moe_mirror_dir = nullptr);
